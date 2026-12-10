/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Zero-recapture CUDA VMM GPU sleep and wake across fixed virtual addresses.

use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
    ptr::null_mut,
    sync::{Arc, Mutex, Weak},
};

use super::{
    NativeResources,
    cache_memory::SharedCachePlan,
    driver::{AllocationProperties, Driver, Handle, Location, TensorMap},
    format::{Memory, RelocationKind, invalid},
    payload::{self, DeviceLoadPlan},
    peer_access::grant_mappings,
    persistent_worker::PersistentWorkerRuntime,
};
use crate::{
    AdmissionError, Error, ExecutionError, Result,
    async_transfer::AsyncTransferRuntime,
    execution::{SleepController, SleepLevel, SleepOutcome, SleepStatus, WakeOutcome},
};

/// A device-allocation relocation whose target address is fixed for the life of the context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ResolvedDeviceRelocation {
    pub(super) destination_address: u64,
    pub(super) target_address: u64,
    pub(super) kind: RelocationKind,
}

/// Retained local-core reload metadata for level-2 VMM wake without re-opening or re-verifying.
pub(super) struct DeviceReloadPlan {
    pub(super) source_path: PathBuf,
    pub(super) device_plan: DeviceLoadPlan,
    pub(super) relocations: Vec<ResolvedDeviceRelocation>,
    pub(super) capacity_target: Option<(u64, [u64; 2])>,
    pub(super) tuning_output_spans: Vec<(u64, usize)>,
}

/// One fixed VMM `Memory::Device` allocation (weights, scratch, `DEVICE_POOL`, or RoCE counters).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct FixedVmmAllocation {
    pub(super) name: String,
    pub(super) address: u64,
    pub(super) nbytes: usize,
    /// Kept physically mapped across sleep (for example, RoCE collective sequence counters).
    pub(super) pinned: bool,
    /// Copied to host RAM on level-1 sleep and restored verbatim on level-1 wake.
    pub(super) preserve_in_level1: bool,
    /// Zeroed on level-2 wake before payload reload (matches initial `allocate_device` zeroing).
    pub(super) zero_on_level2_wake: bool,
}

/// Per-rank CUDA VMM backing state shared between `NativeResources` teardown and `SleepController`.
pub(super) struct RankVmmState {
    driver: Arc<Driver>,
    context: Handle,
    device: i32,
    rank: usize,
    peer_readers: HashMap<u64, Vec<(usize, i32)>>,
    persistent_worker: Option<Arc<PersistentWorkerRuntime>>,
    async_transfers: Vec<Arc<AsyncTransferRuntime>>,
    has_non_vmm_device_allocations: bool,
    fixed_allocations: Vec<FixedVmmAllocation>,
    shared_cache: Option<SharedCachePlan>,
    allocation_bases: HashMap<String, u64>,
    reload_plan: Option<DeviceReloadPlan>,
    /// Authoritative set of currently mapped VMM `(address, nbytes)` ranges per allocation name.
    active_mappings: HashMap<String, Vec<(u64, usize)>>,
    sleeping_level: Option<SleepLevel>,
    poisoned: bool,
    reclaimed_bytes: u64,
    kept_mapped_bytes: u64,
    host_backup_bytes: u64,
    host_backups: Vec<(u64, Vec<u8>)>,
    tuning_backups: Vec<(u64, Vec<u8>)>,
}

// SAFETY: Every CUDA operation binds `self.context`, and all state mutations are serialized by
// the enclosing `Mutex<RankVmmState>`.
unsafe impl Send for RankVmmState {}

impl RankVmmState {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_rank(
        rank: &NativeResources,
        pinned_allocations: &HashSet<String>,
        payload_backed_allocations: &HashSet<String>,
        zero_on_level2_allocations: &HashSet<String>,
        reload_plan: Option<DeviceReloadPlan>,
    ) -> Self {
        let shared_names: HashSet<&str> = rank
            .shared_cache_plan
            .as_ref()
            .map(|plan| plan.allocation_names.iter().map(String::as_str).collect())
            .unwrap_or_default();
        let mut has_non_vmm_device_allocations = false;
        let mut fixed_allocations = Vec::new();
        let mut allocation_bases = HashMap::new();
        let mut active_mappings = HashMap::new();
        for (name, storage) in &rank.allocations {
            if !matches!(storage.memory, Memory::Device) || storage.nbytes == 0 {
                continue;
            }
            if !storage.fixed {
                has_non_vmm_device_allocations = true;
                continue;
            }
            allocation_bases.insert(name.clone(), storage.address);
            active_mappings.insert(name.clone(), storage.mappings.clone());
            if shared_names.contains(name.as_str()) {
                continue;
            }
            let pinned = pinned_allocations.contains(name);
            let preserve_in_level1 = !pinned && payload_backed_allocations.contains(name);
            let zero_on_level2_wake = !pinned && zero_on_level2_allocations.contains(name);
            fixed_allocations.push(FixedVmmAllocation {
                name: name.clone(),
                address: storage.address,
                nbytes: storage.nbytes,
                pinned,
                preserve_in_level1,
                zero_on_level2_wake,
            });
        }
        fixed_allocations.sort_by(|a, b| a.name.cmp(&b.name));
        Self {
            driver: Arc::clone(&rank.driver),
            context: rank.context,
            device: rank.device,
            rank: rank.rank,
            peer_readers: rank.peer_readers.clone(),
            persistent_worker: rank.persistent_worker.clone(),
            async_transfers: rank.async_transfers.clone(),
            has_non_vmm_device_allocations,
            fixed_allocations,
            shared_cache: rank.shared_cache_plan.clone(),
            allocation_bases,
            reload_plan,
            active_mappings,
            sleeping_level: None,
            poisoned: false,
            reclaimed_bytes: 0,
            kept_mapped_bytes: 0,
            host_backup_bytes: 0,
            host_backups: Vec::new(),
            tuning_backups: Vec::new(),
        }
    }

    /// Take every currently mapped VMM range and drop host backups during `NativeResources` teardown.
    pub(super) fn take_teardown_mappings(&mut self) -> Vec<(u64, usize)> {
        self.host_backups.clear();
        self.tuning_backups.clear();
        let mut remaining = Vec::new();
        for (_, mappings) in self.active_mappings.drain() {
            remaining.extend(mappings);
        }
        remaining
    }

    fn validate_sleepable(&self, level: SleepLevel) -> Result<()> {
        validate_sleepable_state(
            self.poisoned,
            self.has_non_vmm_device_allocations,
            !self.async_transfers.is_empty(),
            self.sleeping_level,
            self.reload_plan.is_some(),
            level,
        )
    }

    fn pause_workers(&self) -> Result<()> {
        if let Some(worker) = self.persistent_worker.as_ref() {
            worker.pause()?;
        }
        for channel in self.async_transfers.iter().rev() {
            channel.pause()?;
        }
        Ok(())
    }

    fn resume_workers(&self) -> Result<()> {
        for channel in &self.async_transfers {
            channel.start()?;
        }
        if let Some(worker) = self.persistent_worker.as_ref() {
            worker.start()?;
        }
        Ok(())
    }

    fn sync_context(&self) -> Result<()> {
        // SAFETY: `self.context` stays alive for the lifetime of `NativeResources`.
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            self.driver
                .check("cuCtxSynchronize", (self.driver.context_sync)())
        }
    }

    fn backup_before_unmap(&mut self, level: SleepLevel) -> Result<()> {
        // SAFETY: Context is synchronized and current; every backed range is live.
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            if level == SleepLevel::Level1 {
                let mut backups = Vec::new();
                let mut total_backup_bytes = 0u64;
                for alloc in &self.fixed_allocations {
                    if !alloc.preserve_in_level1 || alloc.nbytes == 0 {
                        continue;
                    }
                    let mut bytes = allocate_host_backup(alloc.nbytes)?;
                    self.driver.check(
                        "cuMemcpyDtoH_v2(sleep_backup)",
                        (self.driver.download)(
                            bytes.as_mut_ptr().cast(),
                            alloc.address,
                            alloc.nbytes,
                        ),
                    )?;
                    total_backup_bytes = total_backup_bytes.saturating_add(alloc.nbytes as u64);
                    backups.push((alloc.address, bytes));
                }
                // Only DtoH-copy tuning spans not already covered by `backups` (covered spans are
                // restored directly by `backups` on level-1 wake, or sliced out in host RAM on
                // level-1 -> level-2 downgrade).
                let mut tuning = Vec::new();
                if let Some(reload) = self.reload_plan.as_ref() {
                    for &(address, nbytes) in &reload.tuning_output_spans {
                        if nbytes == 0 || span_covered_by(&backups, address, nbytes) {
                            continue;
                        }
                        let mut bytes = allocate_host_backup(nbytes)?;
                        self.driver.check(
                            "cuMemcpyDtoH_v2(tuning_backup)",
                            (self.driver.download)(bytes.as_mut_ptr().cast(), address, nbytes),
                        )?;
                        tuning.push((address, bytes));
                    }
                }
                self.host_backups = backups;
                self.tuning_backups = tuning;
                self.host_backup_bytes = total_backup_bytes;
            } else if let Some(reload) = self.reload_plan.as_ref() {
                let mut tuning = Vec::with_capacity(reload.tuning_output_spans.len());
                for &(address, nbytes) in &reload.tuning_output_spans {
                    if nbytes == 0 {
                        continue;
                    }
                    let mut bytes = allocate_host_backup(nbytes)?;
                    self.driver.check(
                        "cuMemcpyDtoH_v2(tuning_backup)",
                        (self.driver.download)(bytes.as_mut_ptr().cast(), address, nbytes),
                    )?;
                    tuning.push((address, bytes));
                }
                self.tuning_backups = tuning;
                self.host_backup_bytes = 0;
            }
        }
        Ok(())
    }

    fn discard_pre_unmap_backups(&mut self) {
        self.host_backups.clear();
        self.tuning_backups.clear();
        self.host_backup_bytes = 0;
    }

    fn unmap_vmm(&mut self, level: SleepLevel) -> Result<SleepOutcome> {
        let mut reclaimed_bytes = 0u64;
        let mut kept_mapped_bytes = 0u64;
        let mut unmapped_any = false;
        // SAFETY: All streams and workers on every rank have synchronized; VAs stay reserved.
        let unmap_result = unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            for alloc in &self.fixed_allocations {
                if alloc.pinned {
                    kept_mapped_bytes = kept_mapped_bytes.saturating_add(alloc.nbytes as u64);
                    continue;
                }
                if let Some(mappings) = self.active_mappings.get_mut(&alloc.name) {
                    while let Some((address, nbytes)) = mappings.pop() {
                        self.driver.check(
                            "cuMemUnmap(sleep)",
                            (self.driver.unmap)(address, nbytes),
                        )?;
                        unmapped_any = true;
                        reclaimed_bytes = reclaimed_bytes.saturating_add(nbytes as u64);
                    }
                }
            }
            if let Some(shared) = self.shared_cache.as_ref() {
                for name in &shared.allocation_names {
                    if let Some(mappings) = self.active_mappings.get_mut(name) {
                        while let Some((address, nbytes)) = mappings.pop() {
                            self.driver.check(
                                "cuMemUnmap(sleep_cache)",
                                (self.driver.unmap)(address, nbytes),
                            )?;
                            unmapped_any = true;
                        }
                    }
                }
                for chunk in &shared.chunks {
                    reclaimed_bytes = reclaimed_bytes.saturating_add(chunk.bytes);
                }
            }
            Ok::<(), Error>(())
        };
        if let Err(err) = unmap_result {
            if unmapped_any {
                self.poisoned = true;
            }
            return Err(err);
        }
        self.sleeping_level = Some(level);
        self.reclaimed_bytes = reclaimed_bytes;
        self.kept_mapped_bytes = kept_mapped_bytes;
        Ok(SleepOutcome {
            level: level.as_u8(),
            reclaimed_bytes,
            kept_mapped_bytes,
            host_backup_bytes: self.host_backup_bytes,
        })
    }

    fn prepare_downgrade_to_level2(&self) -> Result<Vec<(u64, Vec<u8>)>> {
        self.validate_sleepable(SleepLevel::Level2)?;
        // Extract any tuning output spans that lived inside `host_backups` into fresh buffers
        // without mutating `self`, so a host OOM on any rank leaves every rank untouched at L1.
        let spans = self
            .reload_plan
            .as_ref()
            .map_or(&[][..], |reload| reload.tuning_output_spans.as_slice());
        prepare_downgrade_tuning_spans(spans, &self.tuning_backups, &self.host_backups)
    }

    fn commit_downgrade_to_level2(&mut self, extracted_tuning: Vec<(u64, Vec<u8>)>) -> SleepOutcome {
        self.tuning_backups.extend(extracted_tuning);
        self.host_backups.clear();
        self.host_backup_bytes = 0;
        self.sleeping_level = Some(SleepLevel::Level2);
        SleepOutcome {
            level: SleepLevel::Level2.as_u8(),
            reclaimed_bytes: self.reclaimed_bytes,
            kept_mapped_bytes: self.kept_mapped_bytes,
            host_backup_bytes: 0,
        }
    }

    fn grant_access_for(&self, name: &str) -> Result<()> {
        let Some(&base) = self.allocation_bases.get(name) else {
            return Ok(());
        };
        let Some(mappings) = self.active_mappings.get(name) else {
            return Ok(());
        };
        let local = [(self.rank, self.device)];
        let readers = self
            .peer_readers
            .get(&base)
            .map_or(local.as_slice(), Vec::as_slice);
        grant_mappings(
            self.rank,
            name,
            mappings,
            readers,
            |operation, address, nbytes, access| unsafe {
                self.driver.check(
                    operation,
                    (self.driver.access)(address, nbytes, access.as_ptr(), access.len()),
                )
            },
        )
    }

    /// Unmap every range recorded in `staged` and remove it from `active_mappings`, returning
    /// `Ok(())` when the rank cleanly returned to its sleeping state (or poisoning if unmap fails).
    fn unmap_staged(&mut self, staged: &[(String, u64, usize)]) -> Result<()> {
        if staged.is_empty() {
            return Ok(());
        }
        let result = unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            for (name, address, nbytes) in staged.iter().rev() {
                self.driver.check(
                    "cuMemUnmap(wake_rollback)",
                    (self.driver.unmap)(*address, *nbytes),
                )?;
                if let Some(mappings) = self.active_mappings.get_mut(name)
                    && let Some(pos) = mappings
                        .iter()
                        .rposition(|&(a, len)| a == *address && len == *nbytes)
                {
                    mappings.remove(pos);
                }
            }
            Ok::<(), Error>(())
        };
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    /// Stage VMM remap and weight restoration without clearing host/tuning backups or
    /// `sleeping_level`. On failure, rolls back every newly mapped VA on this rank so
    /// a subsequent `POST /v1/wake_up` can retry cleanly (especially after CUDA OOM).
    fn wake_remap_and_restore_staged(&mut self) -> Result<(WakeOutcome, Vec<(String, u64, usize)>)> {
        if self.poisoned {
            return Err(invalid(
                "VMM sleep state is poisoned after an incomplete unmap or wake rollback",
            ));
        }
        let Some(level) = self.sleeping_level else {
            return Ok((WakeOutcome { restored_bytes: 0 }, Vec::new()));
        };
        let mut restored_bytes = 0u64;
        let mut staged: Vec<(String, u64, usize)> = Vec::new();
        let properties = AllocationProperties {
            kind: 1,
            handles: 0,
            location: Location {
                kind: 1,
                device: self.device,
            },
            windows: null_mut(),
            flags: [0; 8],
        };
        // SAFETY: Reserved VAs remain valid in `self.context`; we map new physical handles,
        // release the handle immediately after `cuMemMap`, re-grant P2P permissions, and restore
        // contents before synchronizing. Any failure rolls back all newly mapped ranges.
        let result = (|| -> Result<()> {
            unsafe {
                self.driver
                    .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
                let fixed = self.fixed_allocations.clone();
                for alloc in &fixed {
                    if alloc.pinned || alloc.nbytes == 0 {
                        continue;
                    }
                    let mut physical = 0;
                    self.driver.check(
                        "cuMemCreate(wake)",
                        (self.driver.physical_create)(&mut physical, alloc.nbytes, &properties, 0),
                    )?;
                    let mapped = (self.driver.map)(alloc.address, alloc.nbytes, 0, physical, 0);
                    (self.driver.physical_release)(physical);
                    self.driver.check("cuMemMap(wake)", mapped)?;
                    self.active_mappings
                        .entry(alloc.name.clone())
                        .or_default()
                        .push((alloc.address, alloc.nbytes));
                    staged.push((alloc.name.clone(), alloc.address, alloc.nbytes));
                    self.grant_access_for(&alloc.name)?;
                    let should_zero = match level {
                        SleepLevel::Level1 => !alloc.preserve_in_level1,
                        SleepLevel::Level2 => alloc.zero_on_level2_wake,
                    };
                    if should_zero {
                        self.driver.check(
                            "cuMemsetD8_v2(wake)",
                            (self.driver.zero)(alloc.address, 0, alloc.nbytes),
                        )?;
                    }
                    restored_bytes = restored_bytes.saturating_add(alloc.nbytes as u64);
                }

                if let Some(shared) = self.shared_cache.clone() {
                    for chunk in &shared.chunks {
                        let mut physical = 0;
                        self.driver.check(
                            "cuMemCreate(wake_cache)",
                            (self.driver.physical_create)(
                                &mut physical,
                                chunk.bytes as usize,
                                &properties,
                                0,
                            ),
                        )?;
                        let map_result = (|| -> Result<()> {
                            for (name, address, length) in &chunk.mappings {
                                self.driver.check(
                                    "cuMemMap(wake_cache)",
                                    (self.driver.map)(
                                        *address,
                                        *length as usize,
                                        0,
                                        physical,
                                        0,
                                    ),
                                )?;
                                self.active_mappings
                                    .entry(name.clone())
                                    .or_default()
                                    .push((*address, *length as usize));
                                staged.push((name.clone(), *address, *length as usize));
                            }
                            Ok(())
                        })();
                        (self.driver.physical_release)(physical);
                        map_result?;
                        restored_bytes = restored_bytes.saturating_add(chunk.bytes);
                    }
                    for name in &shared.allocation_names {
                        self.grant_access_for(name)?;
                    }
                    for &(address, bytes) in &shared.zero_ranges {
                        self.driver.check(
                            "cuMemsetD8_v2(wake_cache)",
                            (self.driver.zero)(address, 0, bytes),
                        )?;
                    }
                }

                match level {
                    SleepLevel::Level1 => {
                        for (address, bytes) in &self.host_backups {
                            self.driver.check(
                                "cuMemcpyHtoD_v2(wake_restore)",
                                (self.driver.upload)(*address, bytes.as_ptr().cast(), bytes.len()),
                            )?;
                        }
                        for (address, bytes) in &self.tuning_backups {
                            self.driver.check(
                                "cuMemcpyHtoD_v2(wake_tuning)",
                                (self.driver.upload)(*address, bytes.as_ptr().cast(), bytes.len()),
                            )?;
                        }
                    }
                    SleepLevel::Level2 => {
                        let reload = self.reload_plan.as_ref().ok_or_else(|| {
                            invalid("level-2 wake requires retained core reload metadata")
                        })?;
                        payload::load_device_plan_direct(
                            &self.driver,
                            &reload.source_path,
                            &reload.device_plan,
                        )?;
                        for reloc in &reload.relocations {
                            apply_resolved_relocation(&self.driver, *reloc)?;
                        }
                        if let Some((address, values)) = reload.capacity_target {
                            self.driver.check(
                                "cuMemcpyHtoD_v2(wake_capacity)",
                                (self.driver.upload)(address, values.as_ptr().cast(), 16),
                            )?;
                        }
                        for (address, bytes) in &self.tuning_backups {
                            self.driver.check(
                                "cuMemcpyHtoD_v2(wake_tuning)",
                                (self.driver.upload)(*address, bytes.as_ptr().cast(), bytes.len()),
                            )?;
                        }
                    }
                }
                self.driver
                    .check("cuCtxSynchronize(wake)", (self.driver.context_sync)())?;
            }
            Ok(())
        })();
        if let Err(err) = result {
            let rollback = self.unmap_staged(&staged);
            if rollback.is_ok() && is_cuda_oom(&err) {
                return Err(Error::admission(
                    AdmissionError::Capacity,
                    format!("insufficient GPU memory to wake rank {}: {err}", self.rank),
                ));
            }
            return Err(err);
        }
        Ok((WakeOutcome { restored_bytes }, staged))
    }

    fn commit_wake(&mut self) {
        self.host_backups.clear();
        self.tuning_backups.clear();
        self.host_backup_bytes = 0;
        self.sleeping_level = None;
        self.reclaimed_bytes = 0;
        self.kept_mapped_bytes = 0;
    }
}

fn validate_sleepable_state(
    poisoned: bool,
    has_non_vmm_device_allocations: bool,
    has_async_transfers: bool,
    sleeping_level: Option<SleepLevel>,
    has_reload_plan: bool,
    level: SleepLevel,
) -> Result<()> {
    if poisoned {
        return Err(invalid(
            "VMM sleep state is poisoned after an incomplete unmap or wake rollback",
        ));
    }
    if has_non_vmm_device_allocations {
        return Err(Error::admission(
            AdmissionError::Feature,
            "GPU sleep requires fixed-address CUDA VMM device allocations; non-VMM cuMemAlloc_v2 allocations are unsupported",
        ));
    }
    if has_async_transfers {
        return Err(Error::admission(
            AdmissionError::Feature,
            "GPU sleep is unsupported for cores declaring Execution.async_transfers",
        ));
    }
    if matches!(sleeping_level, Some(SleepLevel::Level2)) && level == SleepLevel::Level1 {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "server is already sleeping at level 2; wake before sleeping at level 1",
        ));
    }
    if level == SleepLevel::Level2 && !has_reload_plan {
        return Err(Error::admission(
            AdmissionError::Feature,
            "level-2 GPU sleep requires retained local core reload metadata",
        ));
    }
    Ok(())
}

fn prepare_downgrade_tuning_spans(
    tuning_output_spans: &[(u64, usize)],
    existing_tuning: &[(u64, Vec<u8>)],
    host_backups: &[(u64, Vec<u8>)],
) -> Result<Vec<(u64, Vec<u8>)>> {
    let mut extracted = Vec::new();
    for &(address, nbytes) in tuning_output_spans {
        if nbytes == 0
            || existing_tuning
                .iter()
                .any(|(addr, b)| *addr == address && b.len() == nbytes)
            || extracted
                .iter()
                .any(|(addr, b): &(u64, Vec<u8>)| *addr == address && b.len() == nbytes)
        {
            continue;
        }
        if let Some(slice) = slice_from_backups(host_backups, address, nbytes) {
            let mut copy = allocate_host_backup(nbytes)?;
            copy.copy_from_slice(slice);
            extracted.push((address, copy));
        }
    }
    Ok(extracted)
}

fn aggregate_rank_sleep_status(
    ranks: impl IntoIterator<Item = (Option<SleepLevel>, u64, u64, u64)>,
) -> SleepStatus {
    let mut first_level: Option<Option<SleepLevel>> = None;
    let mut mixed = false;
    let mut any_sleeping = false;
    let mut reclaimed_bytes = 0u64;
    let mut kept_mapped_bytes = 0u64;
    let mut host_backup_bytes = 0u64;
    for (rank_level, reclaimed, kept, backup) in ranks {
        if rank_level.is_some() {
            any_sleeping = true;
        }
        match first_level {
            None => first_level = Some(rank_level),
            Some(expected) if expected != rank_level => mixed = true,
            Some(_) => {}
        }
        reclaimed_bytes = reclaimed_bytes.saturating_add(reclaimed);
        kept_mapped_bytes = kept_mapped_bytes.saturating_add(kept);
        host_backup_bytes = host_backup_bytes.saturating_add(backup);
    }
    let (is_sleeping, level) = if mixed {
        // Fail closed when ranks disagree: never report awake and never fabricate a single level.
        (true, None)
    } else if any_sleeping {
        (true, first_level.flatten().map(SleepLevel::as_u8))
    } else {
        (false, None)
    };
    SleepStatus {
        is_sleeping,
        level,
        reclaimed_bytes,
        kept_mapped_bytes,
        host_backup_bytes,
    }
}

fn is_cuda_oom(err: &Error) -> bool {
    matches!(
        err,
        Error::Execution(ExecutionError::Driver(crate::CudaError { code: 2, .. }))
    )
}

fn span_covered_by(backups: &[(u64, Vec<u8>)], address: u64, nbytes: usize) -> bool {
    slice_from_backups(backups, address, nbytes).is_some()
}

fn slice_from_backups(backups: &[(u64, Vec<u8>)], address: u64, nbytes: usize) -> Option<&[u8]> {
    let end = address.checked_add(nbytes as u64)?;
    for (base, bytes) in backups {
        let backup_end = base.checked_add(bytes.len() as u64)?;
        if address >= *base && end <= backup_end {
            let offset = (address - *base) as usize;
            return Some(&bytes[offset..offset + nbytes]);
        }
    }
    None
}

fn allocate_host_backup(nbytes: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(nbytes).map_err(|_| {
        Error::admission(
            AdmissionError::Capacity,
            format!("cannot allocate {nbytes} host bytes for level-1 GPU sleep backup"),
        )
    })?;
    bytes.resize(nbytes, 0);
    Ok(bytes)
}

unsafe fn apply_resolved_relocation(
    driver: &Driver,
    reloc: ResolvedDeviceRelocation,
) -> Result<()> {
    let width = match reloc.kind {
        RelocationKind::Pointer => 8,
        RelocationKind::TensorMap => 128,
    };
    let mut bytes = vec![0u8; width];
    unsafe {
        driver.check(
            "cuMemcpyDtoH_v2(wake_reloc)",
            (driver.download)(bytes.as_mut_ptr().cast(), reloc.destination_address, width),
        )?;
        match reloc.kind {
            RelocationKind::Pointer => {
                bytes[..8].copy_from_slice(&reloc.target_address.to_le_bytes());
            }
            RelocationKind::TensorMap => {
                let mut descriptor = TensorMap(bytes[..128].try_into().unwrap());
                driver.check(
                    "cuTensorMapReplaceAddress(wake_reloc)",
                    (driver.tensor_map_replace)(&mut descriptor, reloc.target_address as Handle),
                )?;
                bytes[..128].copy_from_slice(&descriptor.0);
            }
        }
        driver.check(
            "cuMemcpyHtoD_v2(wake_reloc)",
            (driver.upload)(reloc.destination_address, bytes.as_ptr().cast(), width),
        )
    }
}

/// Multi-rank coordinator implementing [`SleepController`] over weak references to `NativeModel`'s
/// per-rank VMM state so `DrainGuard` ownership lifetimes remain unchanged.
pub(super) struct ModelSleepController {
    ranks: Vec<Weak<Mutex<RankVmmState>>>,
    transition: Mutex<()>,
}

impl ModelSleepController {
    pub(super) fn new(ranks: Vec<Weak<Mutex<RankVmmState>>>) -> Arc<Self> {
        Arc::new(Self {
            ranks,
            transition: Mutex::new(()),
        })
    }

    fn upgrade_ranks(&self) -> Result<Vec<Arc<Mutex<RankVmmState>>>> {
        if self.ranks.is_empty() {
            return Err(Error::admission(
                AdmissionError::Feature,
                "VMM sleep controller has no managed GPU ranks",
            ));
        }
        self.ranks
            .iter()
            .map(|weak| {
                weak.upgrade().ok_or_else(|| {
                    Error::execution(
                        ExecutionError::Closed,
                        "prepared model resources have already been released",
                    )
                })
            })
            .collect()
    }
}

impl SleepController for ModelSleepController {
    fn validate(&self, level: SleepLevel) -> Result<()> {
        let _guard = self.transition.lock().unwrap_or_else(|e| e.into_inner());
        let ranks = self.upgrade_ranks()?;
        for rank in &ranks {
            let state = rank.lock().unwrap_or_else(|e| e.into_inner());
            state.validate_sleepable(level)?;
        }
        Ok(())
    }

    fn status(&self) -> SleepStatus {
        let Ok(ranks) = self.upgrade_ranks() else {
            return SleepStatus::default();
        };
        aggregate_rank_sleep_status(ranks.iter().map(|rank| {
            let state = rank.lock().unwrap_or_else(|e| e.into_inner());
            (
                state.sleeping_level,
                state.reclaimed_bytes,
                state.kept_mapped_bytes,
                state.host_backup_bytes,
            )
        }))
    }

    fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome> {
        let _guard = self.transition.lock().unwrap_or_else(|e| e.into_inner());
        let ranks = self.upgrade_ranks()?;
        let mut states = Vec::with_capacity(ranks.len());
        for rank in &ranks {
            states.push(rank.lock().unwrap_or_else(|e| e.into_inner()));
        }
        // Phase 0: Validate every rank before pausing any worker or mutating any mapping.
        for state in &states {
            state.validate_sleepable(level)?;
        }
        if states.iter().all(|s| s.sleeping_level == Some(level)) {
            let reclaimed_bytes = states
                .iter()
                .fold(0u64, |acc, s| acc.saturating_add(s.reclaimed_bytes));
            let kept_mapped_bytes = states
                .iter()
                .fold(0u64, |acc, s| acc.saturating_add(s.kept_mapped_bytes));
            let host_backup_bytes = states
                .iter()
                .fold(0u64, |acc, s| acc.saturating_add(s.host_backup_bytes));
            return Ok(SleepOutcome {
                level: level.as_u8(),
                reclaimed_bytes,
                kept_mapped_bytes,
                host_backup_bytes,
            });
        }
        // Level-1 -> Level-2 downgrade while already sleeping: prepare tuning backups across
        // every rank before committing any rank so a host OOM leaves all ranks intact at level 1.
        if level == SleepLevel::Level2
            && states
                .iter()
                .all(|s| s.sleeping_level == Some(SleepLevel::Level1))
        {
            let prepared: Vec<Vec<(u64, Vec<u8>)>> = states
                .iter()
                .map(|state| state.prepare_downgrade_to_level2())
                .collect::<Result<_>>()?;
            let mut reclaimed_bytes = 0u64;
            let mut kept_mapped_bytes = 0u64;
            for (state, extracted) in states.iter_mut().zip(prepared) {
                let outcome = state.commit_downgrade_to_level2(extracted);
                reclaimed_bytes = reclaimed_bytes.saturating_add(outcome.reclaimed_bytes);
                kept_mapped_bytes = kept_mapped_bytes.saturating_add(outcome.kept_mapped_bytes);
            }
            return Ok(SleepOutcome {
                level: level.as_u8(),
                reclaimed_bytes,
                kept_mapped_bytes,
                host_backup_bytes: 0,
            });
        }
        // Guard against falling through into fresh-sleep DtoH backup / unmap if any rank is
        // already sleeping (for example, inconsistent per-rank levels).
        if states.iter().any(|s| s.sleeping_level.is_some()) {
            for state in &mut states {
                state.poisoned = true;
            }
            return Err(invalid(
                "VMM sleep ranks have inconsistent sleep states before entering sleep",
            ));
        }
        // Run all CUDA context transitions on scoped worker threads so the caller's thread-local
        // CUDA context (e.g., rank 0's execution context in same-process TP) is never clobbered,
        // while also parallelizing multi-GPU synchronization, backup, and unmapping across ranks.
        // Phase 1 barrier: pause background workers and synchronize every rank BEFORE any unmap.
        if let Err(err) = run_across_ranks(&mut states, |state| {
            state.pause_workers()?;
            state.sync_context()
        }) {
            for state in &mut states {
                state.poisoned = true;
            }
            return Err(err);
        }
        // Phase 2: copy host backups before unmapping any rank so host OOM rolls back cleanly.
        let backup_results: Vec<Result<()>> = std::thread::scope(|scope| {
            let handles: Vec<_> = states
                .iter_mut()
                .map(|guard| {
                    let state: &mut RankVmmState = &mut **guard;
                    scope.spawn(move || state.backup_before_unmap(level))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(Error::execution(
                            ExecutionError::Worker,
                            "sleep backup thread panicked",
                        ))
                    })
                })
                .collect()
        });
        if let Some(err) = backup_results.into_iter().find_map(Result::err) {
            for state in &mut states {
                state.discard_pre_unmap_backups();
            }
            let resume_result = run_across_ranks(&mut states, |state| state.resume_workers());
            let (final_err, poison) = finalize_backup_rollback(err, resume_result);
            if poison {
                for state in &mut states {
                    state.poisoned = true;
                }
            }
            return Err(final_err);
        }
        // Phase 3: unmap unpinned VMM physical backing across all ranks.
        // Any partial failure across ranks marks every rank poisoned so the caller fails closed.
        let outcomes = match run_across_ranks_collect(&mut states, |state| state.unmap_vmm(level)) {
            Ok(outcomes) => outcomes,
            Err(err) => {
                for state in &mut states {
                    state.poisoned = true;
                }
                return Err(err);
            }
        };
        let mut reclaimed_bytes = 0u64;
        let mut kept_mapped_bytes = 0u64;
        let mut host_backup_bytes = 0u64;
        for outcome in outcomes {
            reclaimed_bytes = reclaimed_bytes.saturating_add(outcome.reclaimed_bytes);
            kept_mapped_bytes = kept_mapped_bytes.saturating_add(outcome.kept_mapped_bytes);
            host_backup_bytes = host_backup_bytes.saturating_add(outcome.host_backup_bytes);
        }
        Ok(SleepOutcome {
            level: level.as_u8(),
            reclaimed_bytes,
            kept_mapped_bytes,
            host_backup_bytes,
        })
    }

    fn wake(&self) -> Result<WakeOutcome> {
        let _guard = self.transition.lock().unwrap_or_else(|e| e.into_inner());
        let ranks = self.upgrade_ranks()?;
        let mut states = Vec::with_capacity(ranks.len());
        for rank in &ranks {
            states.push(rank.lock().unwrap_or_else(|e| e.into_inner()));
        }
        if states.iter().any(|s| s.poisoned) {
            return Err(invalid(
                "VMM sleep state is poisoned after an incomplete unmap or wake rollback",
            ));
        }
        if states.iter().all(|s| s.sleeping_level.is_none()) {
            return Ok(WakeOutcome { restored_bytes: 0 });
        }
        // Phase 1: stage VMM physical backing, multi-VA aliases, P2P grants, and weight restore
        // across every rank on scoped threads. Keep backups and `sleeping_level` intact until
        // every rank succeeds so a CUDA OOM on any rank rolls back cleanly and remains retryable.
        let staged_results: Vec<Result<(WakeOutcome, Vec<(String, u64, usize)>)>> =
            std::thread::scope(|scope| {
                let handles: Vec<_> = states
                    .iter_mut()
                    .map(|guard| {
                        let state: &mut RankVmmState = &mut **guard;
                        scope.spawn(move || state.wake_remap_and_restore_staged())
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            Err(Error::execution(
                                ExecutionError::Worker,
                                "VMM wake rank worker thread panicked",
                            ))
                        })
                    })
                    .collect()
            });
        let mut first_err: Option<Error> = None;
        let mut restored_bytes = 0u64;
        let mut staged_per_rank: Vec<Option<Vec<(String, u64, usize)>>> =
            Vec::with_capacity(states.len());
        for res in staged_results {
            match res {
                Ok((outcome, staged)) => {
                    restored_bytes = restored_bytes.saturating_add(outcome.restored_bytes);
                    staged_per_rank.push(Some(staged));
                }
                Err(err) => {
                    staged_per_rank.push(None);
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        if let Some(err) = first_err {
            // Roll back any rank that succeeded in Phase 1 so the entire model remains cleanly
            // sleeping with all host/tuning backups preserved for a retry.
            let rollback_ok = std::thread::scope(|scope| {
                let handles: Vec<_> = states
                    .iter_mut()
                    .zip(staged_per_rank.iter())
                    .filter_map(|(guard, staged)| {
                        let staged = staged.as_deref()?;
                        let state: &mut RankVmmState = &mut **guard;
                        Some(scope.spawn(move || state.unmap_staged(staged)))
                    })
                    .collect();
                handles
                    .into_iter()
                    .all(|h| h.join().ok().is_some_and(|r| r.is_ok()))
            });
            if !rollback_ok {
                for state in &mut states {
                    state.poisoned = true;
                }
                return Err(invalid(format!(
                    "wake failed ({err}) and partial rollback could not unmap all ranks"
                )));
            }
            return Err(err);
        }
        // Phase 2: restart background workers once every rank's mappings and peer grants are live.
        if let Err(err) = run_across_ranks(&mut states, |state| state.resume_workers()) {
            for state in &mut states {
                state.poisoned = true;
            }
            return Err(err);
        }
        // Commit wake: all ranks are remapped, restored, and workers are running.
        for state in &mut states {
            state.commit_wake();
        }
        Ok(WakeOutcome { restored_bytes })
    }
}

fn run_across_ranks(
    states: &mut [std::sync::MutexGuard<'_, RankVmmState>],
    op: impl Fn(&mut RankVmmState) -> Result<()> + Sync,
) -> Result<()> {
    let _ = run_across_ranks_collect(states, op)?;
    Ok(())
}

fn run_across_ranks_collect<T: Send>(
    states: &mut [std::sync::MutexGuard<'_, RankVmmState>],
    op: impl Fn(&mut RankVmmState) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    std::thread::scope(|scope| {
        let op = &op;
        let handles: Vec<_> = states
            .iter_mut()
            .map(|guard| {
                let state: &mut RankVmmState = &mut **guard;
                scope.spawn(move || op(state))
            })
            .collect();
        let mut results = Vec::with_capacity(handles.len());
        let mut first_err = None;
        for handle in handles {
            let outcome = handle.join().unwrap_or_else(|_| {
                Err(Error::execution(
                    ExecutionError::Worker,
                    "VMM sleep/wake rank worker thread panicked",
                ))
            });
            match outcome {
                Ok(value) => results.push(value),
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(results)
    })
}

fn finalize_backup_rollback(backup_err: Error, resume_result: Result<()>) -> (Error, bool) {
    match resume_result {
        Ok(()) => (backup_err, false),
        Err(resume_err) => (
            invalid(format!(
                "sleep backup failed ({backup_err}) and worker resume rollback failed: {resume_err}"
            )),
            true,
        ),
    }
}

/// Pure helper classifying whether `address..address+nbytes` overlaps `roce_range`.
pub(super) fn range_overlaps(start: u64, nbytes: u64, other_start: u64, other_nbytes: u64) -> bool {
    if nbytes == 0 || other_nbytes == 0 {
        return false;
    }
    let end = start.saturating_add(nbytes);
    let other_end = other_start.saturating_add(other_nbytes);
    start < other_end && other_start < end
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_overlap_identifies_roce_counter_allocations() {
        assert!(range_overlaps(0x1000, 0x2000, 0x1800, 64));
        assert!(range_overlaps(0x1000, 0x2000, 0x1000, 0x2000));
        assert!(!range_overlaps(0x1000, 0x2000, 0x3000, 64));
        assert!(!range_overlaps(0x1000, 0x2000, 0x1800, 0));
        assert!(!range_overlaps(0x1000, 0, 0x1000, 64));
    }

    #[test]
    fn sleep_level_parsing_accepts_only_one_and_two() {
        assert_eq!(SleepLevel::from_u8(1).unwrap(), SleepLevel::Level1);
        assert_eq!(SleepLevel::from_u8(2).unwrap(), SleepLevel::Level2);
        assert!(SleepLevel::from_u8(0).is_err());
        assert!(SleepLevel::from_u8(3).is_err());
    }

    #[test]
    fn slice_from_backups_extracts_covered_tuning_spans_without_duplicate_copy() {
        let backups = vec![(0x1000, vec![10, 11, 12, 13, 14, 15, 16, 17])];
        assert!(span_covered_by(&backups, 0x1002, 4));
        assert_eq!(
            slice_from_backups(&backups, 0x1002, 4),
            Some(&[12, 13, 14, 15][..])
        );
        assert!(!span_covered_by(&backups, 0x1006, 4));
        assert_eq!(slice_from_backups(&backups, 0x2000, 4), None);
    }

    #[test]
    fn host_oom_and_cuda_oom_classify_as_recoverable_capacity() {
        let host_err = allocate_host_backup(usize::MAX).unwrap_err();
        assert!(matches!(
            host_err,
            Error::Admission(AdmissionError::Capacity(_))
        ));
        let cuda_oom = Error::Execution(ExecutionError::Driver(crate::CudaError {
            operation: "cuMemCreate(wake)".into(),
            code: 2,
            name: "CUDA_ERROR_OUT_OF_MEMORY".into(),
            description: "out of memory".into(),
        }));
        assert!(is_cuda_oom(&cuda_oom));
        let cuda_other = Error::Execution(ExecutionError::Driver(crate::CudaError {
            operation: "cuMemCreate(wake)".into(),
            code: 700,
            name: "CUDA_ERROR_ILLEGAL_ADDRESS".into(),
            description: "illegal address".into(),
        }));
        assert!(!is_cuda_oom(&cuda_other));
    }

    #[test]
    fn validate_sleepable_rejects_async_transfers_and_poisoned_states() {
        let err = validate_sleepable_state(false, false, true, None, true, SleepLevel::Level1)
            .unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Feature(_))));
        let err = validate_sleepable_state(false, false, true, None, true, SleepLevel::Level2)
            .unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Feature(_))));
        let err = validate_sleepable_state(true, false, false, None, true, SleepLevel::Level1)
            .unwrap_err();
        assert!(matches!(err, Error::Execution(_)));
        assert!(validate_sleepable_state(false, false, false, None, true, SleepLevel::Level1).is_ok());
        assert!(validate_sleepable_state(false, false, false, None, true, SleepLevel::Level2).is_ok());
    }

    #[test]
    fn prepare_downgrade_tuning_spans_extracts_missing_spans_without_mutating_inputs() {
        let backups = vec![(0x1000, vec![1, 2, 3, 4, 5, 6, 7, 8])];
        let existing = vec![(0x1000, vec![1, 2])];
        let spans = vec![(0x1000, 2), (0x1004, 4), (0x1004, 4), (0x2000, 4)];
        let extracted = prepare_downgrade_tuning_spans(&spans, &existing, &backups).unwrap();
        assert_eq!(extracted, vec![(0x1004, vec![5, 6, 7, 8])]);
        // Original backups and existing tuning slices remain untouched until commit.
        assert_eq!(backups[0].1.len(), 8);
        assert_eq!(existing.len(), 1);
    }

    #[test]
    fn aggregate_rank_sleep_status_fails_closed_on_mixed_rank_levels() {
        let awake = aggregate_rank_sleep_status([(None, 0, 0, 0), (None, 0, 0, 0)]);
        assert!(!awake.is_sleeping);
        assert_eq!(awake.level, None);

        let l1 = aggregate_rank_sleep_status([
            (Some(SleepLevel::Level1), 100, 10, 50),
            (Some(SleepLevel::Level1), 200, 20, 60),
        ]);
        assert!(l1.is_sleeping);
        assert_eq!(l1.level, Some(1));
        assert_eq!(l1.reclaimed_bytes, 300);
        assert_eq!(l1.kept_mapped_bytes, 30);
        assert_eq!(l1.host_backup_bytes, 110);

        let mixed_levels = aggregate_rank_sleep_status([
            (Some(SleepLevel::Level2), 100, 10, 0),
            (Some(SleepLevel::Level1), 200, 20, 60),
        ]);
        assert!(mixed_levels.is_sleeping);
        assert_eq!(mixed_levels.level, None);

        let mixed_awake = aggregate_rank_sleep_status([
            (Some(SleepLevel::Level1), 100, 10, 50),
            (None, 0, 0, 0),
        ]);
        assert!(mixed_awake.is_sleeping);
        assert_eq!(mixed_awake.level, None);
    }

    #[test]
    fn empty_rank_controller_rejects_sleep_and_wake() {
        let controller = ModelSleepController::new(Vec::new());
        assert!(!controller.status().is_sleeping);
        assert!(matches!(
            controller.validate(SleepLevel::Level1),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
        assert!(matches!(
            controller.sleep(SleepLevel::Level1),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
        assert!(matches!(
            controller.wake(),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
    }

    #[test]
    fn backup_rollback_poisons_and_fails_closed_when_worker_resume_fails() {
        let oom = Error::admission(AdmissionError::Capacity, "host backup OOM");
        let (err, poison) = finalize_backup_rollback(oom.clone(), Ok(()));
        assert!(!poison);
        assert!(matches!(err, Error::Admission(AdmissionError::Capacity(_))));

        let resume_err = invalid("cuGraphLaunch(persistent_worker) failed");
        let (err, poison) = finalize_backup_rollback(oom, Err(resume_err));
        assert!(poison);
        assert!(matches!(err, Error::Execution(_)));
        assert!(err.to_string().contains("worker resume rollback failed"));
    }
}
