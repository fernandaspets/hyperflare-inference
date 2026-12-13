/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Choose physical cache capacities within reserved virtual address ranges.

use std::collections::HashMap;
use std::num::NonZeroU64;

use crate::model::contract::CodecLayout;
use flare_selene::{CacheGeometry, Plane, geometry::CodecField};
use super::{
    KvCacheLimit, LoadOptions, MemoryLimit, NativeModel, NativeResources,
    format::{Memory, Core, invalid},
};
use crate::{
    Result,
    startup::StartupProgress,
};

// Graphs are uploaded before sizing caches; leave room for driver bookkeeping
// and the execution streams and events created when the server starts.
pub(super) const HEADROOM_BYTES: u64 = 64 << 20;
/// Preferred shared KV capacity when automatically sizing an expert device pool.
pub const DEFAULT_KV_TARGET: u64 = 128 * 1024;

pub(super) fn preferred_kv_tokens(options: &LoadOptions, has_device_pool: bool) -> Option<u64> {
    match options.kv_cache_limit {
        KvCacheLimit::Tokens(tokens) => Some(tokens.get()),
        _ if has_device_pool && options.pool_vram_limit.is_none() => Some(DEFAULT_KV_TARGET),
        _ => None,
    }
}

/// Conservative allowance for CUDA context creation, module images, and graph runtime structures
/// when estimating pre-context device memory feasibility before `cuCtxCreate`.
pub(super) const PRE_CONTEXT_OVERHEAD_BYTES: u64 = 512 << 20;
/// Additional per-context device memory reserved on SM120 when a rank loads TMA (`CUtensorMap`)
/// kernels (~3.60 GiB, 2 MiB-aligned).
pub(super) const SM120_TMA_RESERVE_BYTES: u64 = 3688 << 20;
// Base per-rank device margin when `Execution.async_transfers` channels are present,
// covering Copy Engine/signal/replay streams, events, and driver bookkeeping beyond
// the 1/512 GPU page-table overhead of CUDA-registered pinned host pools.
const ASYNC_TRANSFER_DEVICE_MARGIN_BYTES: u64 = 256 << 20;

/// Estimated pre-context driver and module overhead on `architecture` before `cuCtxCreate`.
pub(super) fn pre_context_overhead_bytes(architecture: [i32; 2], uses_tma: bool) -> u64 {
    if architecture == [12, 0] && uses_tma {
        PRE_CONTEXT_OVERHEAD_BYTES + SM120_TMA_RESERVE_BYTES
    } else {
        PRE_CONTEXT_OVERHEAD_BYTES
    }
}

/// Bounds and alignment of one runtime-sized `Capacity::KV_PAGES` allocation on one rank.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvPlaneBounds {
    pub name: String,
    pub unit_bytes: u64,
    pub alignment: u64,
    pub maximum: u64,
}

/// Negotiated `[rows, pages]` cache capacities and per-rank `memory_capacity`
/// binding addresses resolved during cache allocation. Callers publish these
/// bytes only after all payload readers have joined and payload relocations
/// have completed so a payload-backed binding cannot be overwritten by a late read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PendingCapacityPublication {
    pub targets: Vec<u64>,
    pub values: [u64; 2],
}

/// Host memory budgets planned during cache sizing so post-sizing setup stages
/// never exceed the device page-table headroom reserved for them.
pub(super) struct PlannedHostBudgets {
    pub offload_host: Option<u64>,
    pub max_sequence_pages: NonZeroU64,
    pub async_transfer_host_caps: Vec<u64>,
    pub capacity_publication: PendingCapacityPublication,
}

#[derive(Clone, Copy)]
pub(super) enum CacheSizingMode {
    Allocate,
    /// A pure budget calculation. An estimate can charge the code still to be uploaded.
    Probe {
        additional_device_bytes: u64,
    },
}

pub(super) enum CacheSizing {
    /// A local feasibility vote or a request to try fewer slots before mapping pools.
    CandidateFits(bool),
    Allocated(PlannedHostBudgets),
}

/// Per-host `(available, total)` host RAM for sizing discrete-GPU pinned `AsyncTransfer` host
/// pools after reserving `host_future` bytes for prefix-cache offload and vision input windows.
/// When `apply_reserve` is false (explicit `--pool-ram`), Selene's implicit service and
/// system reserves are omitted so the caller's reserve or byte ceiling is not double-subtracted.
pub(super) fn async_transfer_host_ram(host_future: u64, apply_reserve: bool) -> (u64, u64) {
    let total_host_ram = crate::async_transfer::worker::total_host_ram_bytes();
    match flare_selene::offload::host_pool_budget_and_total_with_reserve(
        host_future,
        apply_reserve,
    ) {
        Ok((available, total)) => {
            let effective_total = if total_host_ram > 0 {
                total.min(total_host_ram)
            } else {
                total
            };
            (available.min(effective_total), effective_total)
        }
        Err(_) => (0, total_host_ram),
    }
}

/// CUDA registrations are portable across contexts. Bound their shared host budget before
/// dividing it among ranks and reserving each channel's pinned bounce staging.
#[cfg(any(windows, test))]
fn wddm_host_budget(planned: u64, future: u64, non_local: Option<(u64, u64)>) -> u64 {
    match non_local {
        Some((budget, usage)) => planned.min(budget.saturating_sub(usage).saturating_sub(future)),
        None => planned,
    }
}

/// Raw host RAM snapshot in bytes, clamped to Linux cgroup v1 and v2 memory limits when present
/// and excluding Selene's implicit service/system reserves.
pub fn host_ram_bytes() -> Option<MemorySnapshot> {
    flare_selene::offload::host_pool_budget_and_total_with_reserve(0, false)
        .ok()
        .map(|(free, total)| MemorySnapshot { free, total })
}

/// Implicit host service and system reserve subtracted from an integrated GPU's unified DRAM when
/// no explicit `--memory-limit` is configured.
pub fn integrated_host_reserve_bytes(total: u64) -> u64 {
    host_reserve_bytes(total)
}

/// Per-rank memory reservations planned for declared `Execution.async_transfers` channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AsyncTransferBudget {
    /// Bytes deducted from the rank's device (or unified DRAM) cache budget before sizing
    /// `DEVICE_POOL` and KV caches.
    pub(super) device_reserve: u64,
    /// Host RAM (or unified DRAM) bytes reserved for `prepare_async_transfers` so prefix-cache
    /// offload and capture sizing do not double-spend the same physical memory.
    pub(super) host_reserve: u64,
    /// Host-pool ceiling forwarded to `NativeResources::prepare_async_transfers`.
    pub(super) host_cap: u64,
}

/// Compute device and host reservations from `(alignment, max_host_pool_bytes)` pairs.
pub(super) fn async_transfer_device_reserve_from_specs(
    channels: &[(u32, u64)],
    host_ram_available: u64,
    host_ram_total: u64,
    local_ranks: usize,
    pool_ram_limit: Option<super::PoolMemoryLimit>,
    integrated: bool,
) -> AsyncTransferBudget {
    if channels.is_empty() {
        return AsyncTransferBudget {
            device_reserve: 0,
            host_reserve: 0,
            host_cap: 0,
        };
    }
    let total_bounce = channels.iter().fold(0u64, |acc, &(alignment, _)| {
        acc.saturating_add(
            crate::async_transfer::worker::max_bounce_pool_bytes_for_host(
                alignment,
                host_ram_total,
            ),
        )
    });
    let ranks = local_ranks.max(1) as u64;
    let cap = if integrated {
        match pool_ram_limit {
            None => 0,
            Some(limit) => {
                let fixed_cost = total_bounce
                    .saturating_add(total_bounce.div_ceil(512))
                    .saturating_add(ASYNC_TRANSFER_DEVICE_MARGIN_BYTES);
                let max_host_dram = host_ram_available.saturating_sub(fixed_cost);
                let max_host_pool = ((u128::from(max_host_dram) * 512) / 513) as u64;
                limit
                    .cap_bytes(host_ram_available, host_ram_total)
                    .min(max_host_pool)
            }
        }
    } else {
        let host_bounce = total_bounce.saturating_mul(ranks);
        let max_host_pool = (host_ram_available / ranks).saturating_sub(total_bounce);
        match pool_ram_limit {
            Some(limit) => {
                let host_cap = match limit.0 {
                    MemoryLimit::Reserve(reserve) => host_ram_available
                        .saturating_sub(host_bounce)
                        .saturating_sub(reserve),
                    _ => limit.cap_bytes(host_ram_available, host_ram_total),
                };
                (host_cap / ranks).min(max_host_pool)
            }
            None => max_host_pool,
        }
    };
    let mut remaining = cap;
    let mut host_pools = 0u64;
    for &(_, max_host_pool_bytes) in channels {
        let host_pool = crate::async_transfer::resolve_pool_bytes(
            remaining,
            None,
            max_host_pool_bytes,
            2 << 20,
        );
        remaining = remaining.saturating_sub(host_pool);
        host_pools = host_pools.saturating_add(host_pool);
    }
    let pinned = host_pools.saturating_add(total_bounce);
    // On multi-GPU UVA processes with peer access enabled, pinning host memory creates GPU MMU
    // page-table entries across peer contexts; charge the aggregate host-pinned footprint.
    let page_tables = if integrated {
        pinned.div_ceil(512)
    } else {
        pinned.saturating_mul(ranks).div_ceil(512)
    };
    let device_reserve = if integrated {
        pinned
            .saturating_add(page_tables)
            .saturating_add(ASYNC_TRANSFER_DEVICE_MARGIN_BYTES)
    } else {
        page_tables.saturating_add(ASYNC_TRANSFER_DEVICE_MARGIN_BYTES)
    };
    let host_reserve = if integrated { device_reserve } else { pinned };
    AsyncTransferBudget {
        device_reserve,
        host_reserve,
        host_cap: cap,
    }
}

/// Compute device and host reservations for one rank's declared `Execution.async_transfers`
/// channels.
fn async_transfer_device_reserve(
    core: &Core,
    host_ram_available: u64,
    host_ram_total: u64,
    local_ranks: usize,
    pool_ram_limit: Option<super::PoolMemoryLimit>,
    integrated: bool,
) -> AsyncTransferBudget {
    let Some(channels) = core
        .execution
        .as_ref()
        .map(|exec| exec.async_transfers.as_slice())
        .filter(|channels| !channels.is_empty())
    else {
        return AsyncTransferBudget {
            device_reserve: 0,
            host_reserve: 0,
            host_cap: 0,
        };
    };
    let specs: Vec<(u32, u64)> = channels
        .iter()
        .map(|c| (c.alignment, c.max_host_pool_bytes))
        .collect();
    async_transfer_device_reserve_from_specs(
        &specs,
        host_ram_available,
        host_ram_total,
        local_ranks,
        pool_ram_limit,
        integrated,
    )
}

/// Validate cluster-agreed `DEVICE_POOL` byte sizes against local proposals, minimums, and alignments.
fn validate_agreed_device_pools(
    agreed: &[u64],
    local: &[u64],
    minimums: &[u64],
    alignments: &[u64],
) -> Result<()> {
    if agreed.len() != local.len()
        || agreed.len() != minimums.len()
        || agreed.len() != alignments.len()
    {
        return Err(invalid(
            "ranks agreed on a different number of device pools than this rank declared",
        ));
    }
    for (((&chosen, &max_local), &min_local), &align) in
        agreed.iter().zip(local).zip(minimums).zip(alignments)
    {
        if chosen < min_local {
            return Err(invalid(
                "ranks agreed on a device pool size below its required minimum",
            ));
        }
        if chosen > max_local {
            return Err(invalid(
                "ranks agreed on a device pool size this rank cannot back",
            ));
        }
        if align == 0 || chosen % align != 0 {
            return Err(invalid("ranks agreed on an unaligned device pool size"));
        }
    }
    Ok(())
}

/// Aligned minimum byte footprint required by all `Capacity::DEVICE_POOL` allocations on `core`.
pub(super) fn min_device_pool_bytes(core: &Core) -> Result<u64> {
    core.allocations
        .iter()
        .filter_map(|a| a.sizing.as_ref().filter(|s| s.capacity == 2).map(|s| (a, s)))
        .try_fold(0u64, |total, (a, s)| {
            let (min_bytes, _) = crate::core::schema::sizing_bounds_bytes(
                s.unit_bytes,
                s.minimum,
                s.maximum,
                a.alignment as u64,
            )
            .ok_or_else(|| invalid("device pool minimum extent overflow"))?;
            total
                .checked_add(min_bytes)
                .ok_or_else(|| invalid("minimum device pool footprint overflow"))
        })
}
// A GPU that allocates from system memory (GB10, GA10B) shares it with the operating system and
// with the server's host allocations made after sizing: frontend workers, tokenizers and request
// buffers took about 1.4 GiB on a DGX Spark. Caches leave room for both beyond the reserve.
use flare_selene::offload::host_reserve_bytes;

#[cfg(any(unix, test))]
pub(super) fn shared_available(meminfo: &str, total: usize) -> Result<usize> {
    Ok(flare_selene::offload::available_memory(meminfo, total)?)
}

/// Reclaimable page-cache gap (`MemAvailable - MemFree`) above which a memory-limited
/// integrated-GPU `Plan cache` emits a stderr warning. Kept high (10 GiB) to avoid noisy
/// startup warnings when ordinary OS caching is present.
#[cfg(any(target_os = "linux", test))]
pub(super) const PAGE_CACHE_WARN_THRESHOLD: u64 = 10 << 30;
/// Reclaimable page-cache gap above which a failed integrated-GPU context-creation OOM
/// attaches a `drop_caches` hint. Lower than [`PAGE_CACHE_WARN_THRESHOLD`] (4 GiB) because
/// context creation has already failed and even a few GiB of cached pages can block it.
#[cfg(any(target_os = "linux", test))]
pub(super) const CTX_OOM_DROP_CACHES_THRESHOLD: u64 = 4 << 30;

#[cfg(any(target_os = "linux", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LinuxMemInfo {
    pub(super) free: u64,
    pub(super) available: u64,
    pub(super) cached: u64,
}

#[cfg(any(target_os = "linux", test))]
impl LinuxMemInfo {
    pub(super) fn parse(meminfo: &str) -> Option<Self> {
        let mut free = None;
        let mut available = None;
        let mut cached = None;
        for line in meminfo.lines() {
            let mut fields = line.split_whitespace();
            let Some(key) = fields.next() else {
                continue;
            };
            let target = match key {
                "MemFree:" => &mut free,
                "MemAvailable:" => &mut available,
                "Cached:" => &mut cached,
                _ => continue,
            };
            let kib = fields.next()?.parse::<u64>().ok()?;
            if fields.next()? != "kB" || fields.next().is_some() {
                return None;
            }
            *target = Some(kib.checked_mul(1024)?);
        }
        Some(Self {
            free: free?,
            available: available?,
            cached: cached?,
        })
    }

    #[cfg(target_os = "linux")]
    pub(super) fn read() -> Option<Self> {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        Self::parse(&text)
    }

    pub(super) fn reclaimable_gap(&self) -> u64 {
        self.available.saturating_sub(self.free)
    }

    pub(super) fn summary(&self) -> String {
        let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
        format!(
            "MemFree {:.2} GiB / MemAvailable {:.2} GiB / Cached {:.2} GiB",
            gib(self.free),
            gib(self.available),
            gib(self.cached),
        )
    }
}

#[cfg(any(target_os = "linux", test))]
pub(super) fn append_integrated_meminfo(
    summary: &mut String,
    meminfo: LinuxMemInfo,
    limited_by_memory: bool,
) -> Option<String> {
    summary.push_str(&format!(" · {}", meminfo.summary()));
    if limited_by_memory && meminfo.reclaimable_gap() > PAGE_CACHE_WARN_THRESHOLD {
        let gap_gib = meminfo.reclaimable_gap() as f64 / (1u64 << 30) as f64;
        Some(format!(
            "warning: integrated GPU KV cache is limited by memory while {gap_gib:.2} GiB is held in reclaimable Linux page cache; CUDA allocations may observe MemFree rather than MemAvailable",
        ))
    } else {
        None
    }
}

/// Enrich a CUDA context-creation OOM error on a Linux integrated GPU with `/proc/meminfo`
/// details when the caller supplies `Some(meminfo)`.
#[cfg(any(target_os = "linux", test))]
pub(super) fn enrich_integrated_ctx_oom(
    mut error: crate::Error,
    meminfo: Option<LinuxMemInfo>,
) -> crate::Error {
    let Some(info) = meminfo else {
        return error;
    };
    if let crate::Error::Execution(crate::ExecutionError::Driver(ref mut cuda)) = error {
        cuda.description.push_str(&format!(" ({})", info.summary()));
        if info.reclaimable_gap() > CTX_OOM_DROP_CACHES_THRESHOLD {
            cuda.description.push_str(
                "; reclaimable Linux page cache may be blocking unified-memory context creation (try `sync && echo 3 | sudo tee /proc/sys/vm/drop_caches`)",
            );
        }
    }
    error
}

/// Memory this process can commit once every page file reaches its maximum size.
///
/// WDDM charges CUDA allocations on an integrated GPU, including the dedicated carveout,
/// against the system commit limit: CPU-visible RAM plus the page files. Windows grows a
/// system-managed page file on demand, so the current limit understates what serving can
/// commit; each page file's growth to its maximum size is added to the available commit.
#[cfg(windows)]
pub(super) fn commit_available() -> Result<u64> {
    use windows_sys::{
        Wdk::System::SystemInformation::{NtQuerySystemInformation, SYSTEM_INFORMATION_CLASS},
        Win32::System::SystemInformation::{
            GetSystemInfo, GlobalMemoryStatusEx, MEMORYSTATUSEX, SYSTEM_INFO,
        },
    };
    const SYSTEM_PAGE_FILE_INFORMATION_EX: SYSTEM_INFORMATION_CLASS = 144;
    // SAFETY: each structure is zero-initialized with any required length before its call.
    unsafe {
        let mut status: MEMORYSTATUSEX = std::mem::zeroed();
        status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if GlobalMemoryStatusEx(&mut status) == 0 {
            return Err(std::io::Error::last_os_error().to_string().into());
        }
        let mut system: SYSTEM_INFO = std::mem::zeroed();
        GetSystemInfo(&mut system);
        // Windows supports at most 16 page files; their entries and names fit in 16 KiB.
        let mut entries = vec![0u64; 2048];
        let mut returned = 0u32;
        let code = NtQuerySystemInformation(
            SYSTEM_PAGE_FILE_INFORMATION_EX,
            entries.as_mut_ptr().cast(),
            (entries.len() * size_of::<u64>()) as u32,
            &mut returned,
        );
        if code < 0 {
            return Err(format!(
                "NtQuerySystemInformation(SystemPageFileInformationEx) failed with NTSTATUS {:#010x}",
                code as u32
            )
            .into());
        }
        let returned = std::slice::from_raw_parts(
            entries.as_ptr().cast::<u8>(),
            (returned as usize).min(entries.len() * size_of::<u64>()),
        );
        Ok(status
            .ullAvailPageFile
            .saturating_add(page_file_growth(returned, u64::from(system.dwPageSize))))
    }
}

/// ntdll's SYSTEM_PAGEFILE_INFORMATION_EX, which reports sizes in pages.
#[cfg(windows)]
#[repr(C)]
struct PageFile {
    next_entry_offset: u32,
    total_size: u32,
    total_in_use: u32,
    peak_usage: u32,
    name: windows_sys::Win32::Foundation::UNICODE_STRING,
    minimum_size: u32,
    maximum_size: u32,
}

/// Bytes the page files in `entries` can still grow before reaching their maximum sizes.
#[cfg(windows)]
fn page_file_growth(entries: &[u8], page_bytes: u64) -> u64 {
    let (mut growth, mut offset) = (0u64, 0usize);
    while offset.saturating_add(size_of::<PageFile>()) <= entries.len() {
        // SAFETY: the entry lies within `entries`; unaligned reads accept any offset.
        let entry = unsafe { entries.as_ptr().add(offset).cast::<PageFile>().read_unaligned() };
        growth = growth.saturating_add(
            u64::from(entry.maximum_size.saturating_sub(entry.total_size)) * page_bytes,
        );
        if entry.next_entry_offset == 0 {
            break;
        }
        offset = offset.saturating_add(entry.next_entry_offset as usize);
    }
    growth
}

impl NativeResources {
    /// Memory the driver reports in total for the rank's device: on an integrated GPU, the
    /// system's memory.
    pub(super) unsafe fn total_memory(&self) -> Result<usize> {
        let (mut free, mut total) = (0, 0);
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            self.driver.check(
                "cuMemGetInfo_v2",
                (self.driver.memory_info)(&mut free, &mut total),
            )?;
        }
        Ok(total)
    }

    pub(super) unsafe fn available_memory(&self) -> Result<usize> {
        let (mut free, mut total, mut integrated) = (0, 0, 0);
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            self.driver.check(
                "cuMemGetInfo_v2",
                (self.driver.memory_info)(&mut free, &mut total),
            )?;
            self.driver.check(
                "cuDeviceGetAttribute(INTEGRATED)",
                (self.driver.device_attribute)(&mut integrated, 18, self.device),
            )?;
        }
        if integrated == 0 {
            Ok(free)
        } else {
            #[cfg(windows)]
            {
                // CUDA includes both the dedicated carveout and shared system memory, and
                // WDDM charges allocations from either against the system commit limit.
                Ok(free.min(total).min(commit_available()? as usize))
            }
            #[cfg(unix)]
            {
                let meminfo =
                    std::fs::read_to_string("/proc/meminfo").map_err(|e| e.to_string())?;
                shared_available(&meminfo, total)
            }
        }
    }
}

fn headroom(config: &serde_json::Value) -> Result<u64> {
    let reserve = config
        .get("reserve_bytes")
        .map(|value| {
            value
                .as_u64()
                .ok_or_else(|| invalid("memory reserve must be a nonnegative integer"))
        })
        .transpose()?
        .unwrap_or(0);
    reserve
        .checked_add(HEADROOM_BYTES)
        .ok_or_else(|| invalid("memory reserve overflows the device budget"))
}

/// Memory caches may use on one rank: free memory less the headroom, and on an integrated GPU
/// also the server's later host allocations and a twentieth of memory for the system when using
/// the default reserve. An explicit memory limit removes those implicit reserves.
fn budget(free: u64, total: u64, headroom: u64, integrated: bool, explicit_limit: bool) -> u64 {
    let host = if integrated && !explicit_limit {
        host_reserve_bytes(total)
    } else {
        0
    };
    free.saturating_sub(headroom.saturating_add(host))
}

/// Host memory available for prefix-cache offload on an integrated (unified-memory) GPU.
/// Honors an explicit `--memory-limit` directly without subtracting implicit service or
/// system reserves; otherwise applies the same scaled host reserve as [`budget`].
pub(super) fn integrated_offload_host_budget(
    memory: MemorySnapshot,
    loaded: u64,
    limit: Option<MemoryLimit>,
    future: u64,
) -> u64 {
    match limit {
        None => flare_selene::offload::host_pool_budget_from(
            memory.free,
            memory.total,
            future,
            true,
        ),
        Some(MemoryLimit::Reserve(reserve)) => memory
            .free
            .min(memory.total)
            .saturating_sub(reserve)
            .saturating_sub(future),
        Some(limit) => {
            let physical = memory.free.min(memory.total).saturating_sub(future);
            match limit.occupied_bytes(memory.total) {
                Some(cap) => physical.min(cap.saturating_sub(loaded.saturating_add(future))),
                None => physical,
            }
        }
    }
}

/// Account for loaded storage and observed module/graph growth. The device observation is
/// taken before loading model resources; on integrated GPUs it includes host allocations too.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MemorySnapshot {
    pub free: u64,
    pub total: u64,
}

impl NativeResources {
    pub(super) unsafe fn memory_snapshot(&self) -> Result<MemorySnapshot> {
        // Keep raw system availability for consumption deltas. Clamping both observations
        // to CUDA's smaller total can hide driver/graph allocations while RAM is plentiful.
        #[cfg(unix)]
        let free = if self.integrated {
            let info = std::fs::read_to_string("/proc/meminfo").map_err(|e| e.to_string())?;
            shared_available(&info, usize::MAX)? as u64
        } else {
            unsafe { self.available_memory()? as u64 }
        };
        #[cfg(windows)]
        let free = unsafe { self.available_memory()? as u64 };
        Ok(MemorySnapshot {
            free,
            total: unsafe { self.total_memory()? as u64 },
        })
    }
}

fn fixed_bytes(core: &Core, integrated: bool) -> Result<u64> {
    core
        .allocations
        .iter()
        .filter(|a| {
            a.sizing.is_none()
                && (matches!(a.memory, Memory::Device)
                    || integrated && matches!(a.memory, Memory::MappedHost))
        })
        .try_fold(0u64, |total, a| {
            total
                .checked_add(a.nbytes as u64)
                .ok_or_else(|| invalid("fixed model memory overflows the device budget"))
        })
}

pub(super) fn limited_budget(
    memory: MemorySnapshot,
    loaded: u64,
    limit: Option<MemoryLimit>,
    default_headroom: u64,
    integrated: bool,
    future: u64,
) -> Result<u64> {
    let headroom = match limit {
        None => default_headroom,
        Some(MemoryLimit::Reserve(reserve)) => reserve,
        Some(_) => 0,
    };
    let available = budget(
        memory.free.min(memory.total),
        memory.total,
        headroom,
        integrated,
        limit.is_some(),
    )
    .saturating_sub(future);
    let Some(cap) = limit.and_then(|limit| limit.occupied_bytes(memory.total)) else {
        return Ok(available);
    };
    let required = loaded
        .checked_add(future)
        .ok_or_else(|| invalid("loaded memory footprint overflows the device budget"))?;
    let remaining = cap.checked_sub(required).ok_or_else(|| invalid(format!(
        "memory limit is {cap} bytes, but loaded model resources require {required} bytes"
    )))?;
    Ok(available.min(remaining))
}

/// Token limits describe useful history. Draft-page offsets are storage required in addition
/// to that history, and depend on the selected graphs' actual page-table bindings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PageLimit {
    pub(super) minimum: u64,
    pub(super) maximum: u64,
}

pub(super) fn max_sequence_pages(context: NonZeroU64, page_tokens: usize) -> Result<NonZeroU64> {
    let page_tokens = NonZeroU64::new(page_tokens as u64)
        .ok_or_else(|| invalid("model requires a positive cache page size"))?;
    Ok(NonZeroU64::new(context.get().div_ceil(page_tokens.get()))
        .expect("positive context divided by positive page size is non-zero"))
}

pub(super) fn execution_row_count(active: u64, width: u64) -> Result<u64> {
    active
        .checked_mul(width)
        .and_then(|rows| rows.checked_add(1))
        .filter(|&rows| rows < u32::MAX as u64)
        .ok_or_else(|| invalid("cache execution row capacity exceeds state slot IDs"))
}

pub(super) fn page_ceiling_for_draft(
    mode: KvCacheLimit,
    context: u64,
    active: u64,
    page_tokens: u64,
    draft_page_offset: u64,
) -> Result<Option<PageLimit>> {
    if mode == KvCacheLimit::Memory {
        return Ok(None);
    }
    if context == 0 || page_tokens == 0 {
        return Err(invalid(
            "KV cache limit requires a positive context and page size",
        ));
    }
    let minimum = draft_page_offset
        .checked_add(1)
        .and_then(|n| n.checked_mul(active))
        .ok_or_else(|| invalid("minimum KV storage overflows page capacity"))?;
    let maximum = match mode {
        // Reported KV capacity includes private draft pages.
        KvCacheLimit::Tokens(tokens) => tokens.get() / page_tokens,
        _ => {
            let histories = if mode == KvCacheLimit::Concurrency {
                active
            } else {
                1
            };
            context
                .div_ceil(page_tokens)
                .checked_mul(histories)
                .and_then(|n| n.checked_add(draft_page_offset.checked_mul(active)?))
                .ok_or_else(|| invalid("KV cache limit overflows page capacity"))?
        }
    };
    if minimum > maximum {
        return Err(invalid(format!(
            "KV cache limit {mode} allows {maximum} pages, but concurrency {active} requires at least {minimum} pages of {page_tokens} tokens for history and draft storage"
        )));
    }
    Ok(Some(PageLimit { minimum, maximum }))
}

pub(super) fn minimum_kv_pages(
    active: u64,
    page_tokens: u64,
    page_limit: Option<PageLimit>,
) -> Result<u64> {
    if page_tokens == 0 {
        return Err(invalid("model requires a positive cache page size"));
    }
    let pages = match page_limit {
        Some(limit) => limit.minimum,
        None => active
            .checked_mul(8192u64.div_ceil(page_tokens))
            .ok_or_else(|| invalid("minimum KV storage overflows page capacity"))?,
    };
    if pages == 0 {
        return Err(invalid("KV cache limit leaves no physical pages"));
    }
    Ok(pages)
}

pub(super) fn page_ceiling(
    mode: KvCacheLimit,
    context: u64,
    active: u64,
    contract: &crate::model::PreparedContract,
) -> Result<Option<PageLimit>> {
    let draft = contract
        .cache
        .page_tables
        .iter()
        .filter(|view| {
            contract
                .graphs
                .iter()
                .any(|g| g.inputs.iter().any(|b| b.buffer == view.buffer))
        })
        .map(|view| view.page_offset as u64)
        .max()
        .unwrap_or(0);
    page_ceiling_for_draft(mode, context, active, contract.cache.page_tokens as u64, draft)
}

pub(super) fn aligned_plane_bytes(
    units: u64,
    unit_bytes: u64,
    alignment: u64,
    maximum: u64,
) -> Result<u64> {
    if units > maximum {
        return Err(invalid("cache capacity exceeds its virtual extent"));
    }
    let align = alignment.max(1);
    units
        .checked_mul(unit_bytes)
        .and_then(|n| n.checked_add(align - 1))
        .ok_or_else(|| invalid("cache allocation size overflow"))
        .map(|n| n / align * align)
}

pub(super) fn kv_planes_backing_bytes(planes: &[KvPlaneBounds], pages: u64) -> Result<u64> {
    planes.iter().try_fold(0u64, |total, plane| {
        let size = aligned_plane_bytes(pages, plane.unit_bytes, plane.alignment, plane.maximum)?;
        total
            .checked_add(size)
            .ok_or_else(|| invalid("cache allocation size overflow"))
    })
}

pub(super) fn state_row_backing_bytes(
    units: u64,
    unit_bytes: u64,
    alignment: u64,
    maximum: u64,
) -> Result<u64> {
    let span = aligned_plane_bytes(units, unit_bytes, alignment, maximum)?;
    if units == 0 {
        return Ok(span);
    }
    let saved = super::cache_memory::sentinel_saved_bytes(unit_bytes, alignment.max(1));
    Ok(span - saved)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MinCacheRequirement {
    pub(super) execution_rows: u64,
    pub(super) minimum_pages: u64,
    pub(super) state_bytes: u64,
    pub(super) kv_bytes: u64,
}

impl MinCacheRequirement {
    pub(super) fn total_bytes(self) -> Result<u64> {
        self.state_bytes
            .checked_add(self.kv_bytes)
            .ok_or_else(|| invalid("minimum cache footprint overflow"))
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn min_cache_requirement(
    mode: KvCacheLimit,
    context: u64,
    active: u64,
    rows_per_request: u64,
    physical_page_tokens: u64,
    logical_page_tokens: u64,
    draft_page_offset: u64,
    state_row_unit_bytes: u64,
    state_row_alignment: u64,
    state_row_maximum: u64,
    kv_planes: &[KvPlaneBounds],
    preferred_tokens: Option<u64>,
) -> Result<MinCacheRequirement> {
    let execution_rows = execution_row_count(active, rows_per_request)?;
    let ceiling = page_ceiling_for_draft(mode, context, active, logical_page_tokens, draft_page_offset)?;
    let mut minimum_pages = minimum_kv_pages(active, physical_page_tokens, ceiling)?;
    let maximum_pages = kv_planes.iter().map(|plane| plane.maximum)
        .fold(ceiling.map_or(u64::MAX, |limit| limit.maximum), u64::min);
    if let Some(tokens) = preferred_tokens {
        let width = NonZeroU64::new(logical_page_tokens)
            .ok_or_else(|| invalid("model requires a positive logical KV page size"))?;
        let pages = tokens.div_ceil(width.get()).min(maximum_pages);
        minimum_pages = minimum_pages.max(pages);
    }
    let state_bytes = if state_row_unit_bytes > 0 {
        state_row_backing_bytes(
            execution_rows,
            state_row_unit_bytes,
            state_row_alignment,
            state_row_maximum,
        )?
    } else {
        0
    };
    let kv_bytes = if !kv_planes.is_empty() {
        if maximum_pages < minimum_pages {
            return Err(invalid(
                "prepared virtual extent cannot hold minimum KV capacity",
            ));
        }
        kv_planes_backing_bytes(kv_planes, minimum_pages)?
    } else {
        0
    };
    Ok(MinCacheRequirement {
        execution_rows,
        minimum_pages,
        state_bytes,
        kv_bytes,
    })
}

/// Minimum host RAM headroom preserved when automatically promoting embedding weights
/// to shared `MAP_PRIVATE` file-backed host RAM on discrete-GPU Linux hosts.
const AUTO_MAPPED_ENGRAM_MIN_RESERVE_BYTES: u64 = 16 << 30;
/// Minimum host RAM headroom preserved before expanding the default disk-backed Engram
/// row cache above its 4 GiB baseline on discrete-GPU Linux hosts.
const AUTO_DISK_ENGRAM_MIN_RESERVE_BYTES: u64 = 32 << 30;
/// Upper bound for automatically expanded default disk-backed Engram row caches on
/// discrete-GPU Linux hosts when `--embedding-table-cache-size` is not set.
const AUTO_DISK_ENGRAM_CACHE_MAX_BYTES: u64 = 64 << 30;
/// Quantization step (256 MiB) applied when auto-sizing the default disk-backed Engram
/// row cache from remaining free host RAM.
const AUTO_DISK_ENGRAM_CACHE_STEP_BYTES: u64 = 256 << 20;

/// Host memory breakdown planned for a deployment's Engram embedding tables on one host.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct EngramHostPlan {
    pub(super) auto_mapped_weights: bool,
    pub(super) resident_scales: bool,
    pub(super) resident_bytes: u64,
    pub(super) staging_bytes: u64,
    pub(super) cache_bytes: u64,
    pub(super) prefetch_enabled: bool,
    pub(super) prefetch_queue_bytes: u64,
    pub(super) total_bytes: u64,
    /// File-backed weight bytes scheduled for asynchronous background population when
    /// `auto_mapped_weights` is active; deducted from subsequent discrete host-pool sizing
    /// so competing host pools do not double-spend pre-warm `MemAvailable`.
    pub(super) pending_mapped_weight_bytes: u64,
}

/// Returns effective available host RAM in bytes on Linux, clamped to cgroup v1/v2 limits
/// (accounting for reclaimable `inactive_file`) via [`host_ram_bytes`], or `None` on
/// unsupported platforms.
pub(super) fn available_host_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        host_ram_bytes().map(|snapshot| snapshot.free)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Decides whether default (unspecified) embedding-table storage should promote weight
/// planes to shared `MAP_PRIVATE` host mappings with background `MADV_POPULATE_READ`
/// warming instead of `O_DIRECT` disk reads through a bounded row cache.
///
/// Reserves configured `--prefix-cache-memory` (`options.prefix_cache.memory_bytes`) in
/// addition to mapped-host allocations, staging, scales, and the reserve margin so auto-mapping
/// cannot starve an explicit host prefix-cache DRAM budget.
pub(super) fn should_auto_map_engram(
    has_tables: bool,
    weight_bytes: u64,
    scale_bytes: u64,
    other_host_bytes: u64,
    integrated: bool,
    available_host_bytes: Option<u64>,
    options: &LoadOptions,
) -> bool {
    if !cfg!(target_os = "linux")
        || !has_tables
        || weight_bytes == 0
        || integrated
        || options.embedding_table_storage.is_some()
        || options.embedding_table_resident_scales.is_some()
        || options.embedding_table_cache_bytes.is_some()
        || options.embedding_table_workers.is_some()
        || options.memory_limit.is_some()
    {
        return false;
    }
    let Some(available) = available_host_bytes else {
        return false;
    };
    let reserve = (available / 8).max(AUTO_MAPPED_ENGRAM_MIN_RESERVE_BYTES);
    let prefix_cache_memory_bytes = options.prefix_cache.memory_bytes.unwrap_or(0);
    weight_bytes
        .checked_add(scale_bytes)
        .and_then(|tables| tables.checked_add(other_host_bytes))
        .and_then(|total| total.checked_add(prefix_cache_memory_bytes))
        .and_then(|total| total.checked_add(reserve))
        .is_some_and(|needed| available >= needed)
}

/// Computes the disk-backed Engram row-cache budget in bytes when weights remain on disk.
///
/// Honors any explicit `--embedding-table-cache-size` verbatim and preserves the baseline
/// `options.embedding_cache_bytes(true, integrated)` (4 GiB discrete, 1 GiB integrated, 0 for
/// RAM storage) on non-Linux hosts, integrated GPUs, `--memory-limit` boots, or when
/// `available_host_bytes` is unavailable.
///
/// On discrete-GPU Linux hosts where disk storage is active with no explicit cache size or
/// `--memory-limit`, allocates up to half of remaining free host RAM above fixed Engram
/// allocations, mapped-host allocations, configured `--prefix-cache-memory`, and a
/// `max(available / 4, 32 GiB)` host headroom reserve, quantized to 256 MiB steps and clamped
/// to `[base_cache, min(weight_bytes, 64 GiB)]`.
#[allow(clippy::too_many_arguments)]
pub(super) fn auto_disk_engram_cache_bytes(
    weight_bytes: u64,
    resident_bytes: u64,
    staging_bytes: u64,
    prefetch_queue_bytes: u64,
    mapped_host_bytes: u64,
    integrated: bool,
    available_host_bytes: Option<u64>,
    options: &LoadOptions,
) -> u64 {
    let base_cache = options.embedding_cache_bytes(true, integrated);
    if !cfg!(target_os = "linux")
        || weight_bytes == 0
        || integrated
        || options.embedding_table_storage.unwrap_or_default() != crate::engram::Storage::Disk
        || options.embedding_table_cache_bytes.is_some()
        || options.memory_limit.is_some()
    {
        return base_cache;
    }
    let Some(available) = available_host_bytes else {
        return base_cache;
    };
    let ceiling = weight_bytes.min(AUTO_DISK_ENGRAM_CACHE_MAX_BYTES);
    if ceiling <= base_cache {
        return base_cache;
    }
    let reserve = (available / 4).max(AUTO_DISK_ENGRAM_MIN_RESERVE_BYTES);
    let prefix_cache_memory_bytes = options.prefix_cache.memory_bytes.unwrap_or(0);
    let planned_prefetch_queue_bytes = if options.embedding_prefetch(base_cache) {
        prefetch_queue_bytes
    } else {
        0
    };
    let Some(fixed_host_bytes) = resident_bytes
        .checked_add(staging_bytes)
        .and_then(|bytes| bytes.checked_add(mapped_host_bytes))
        .and_then(|bytes| bytes.checked_add(planned_prefetch_queue_bytes))
        .and_then(|bytes| bytes.checked_add(prefix_cache_memory_bytes))
        .and_then(|bytes| bytes.checked_add(reserve))
    else {
        return base_cache;
    };
    let surplus = available.saturating_sub(fixed_host_bytes);
    let target = (surplus / 2) & !(AUTO_DISK_ENGRAM_CACHE_STEP_BYTES - 1);
    target.clamp(base_cache, ceiling)
}

/// Compute total host memory required by Engram embedding tables on one host under `options`,
/// optionally promoting default disk tables to shared mapped host RAM when `available_host_bytes`
/// holds the unique weight, scale, staging, and mapped-host allocations with reserve headroom,
/// and scaling the default disk row cache from remaining free host RAM when weights stay on disk.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_engram_host_memory_for_host(
    has_tables: bool,
    has_scale_planes: bool,
    weight_bytes: u64,
    scale_bytes: u64,
    staging_bytes: u64,
    prefetch_queue_bytes: u64,
    mapped_host_bytes: u64,
    integrated: bool,
    available_host_bytes: Option<u64>,
    options: &LoadOptions,
) -> Result<EngramHostPlan> {
    if !has_tables {
        return Ok(EngramHostPlan::default());
    }
    let other_host_bytes = mapped_host_bytes.saturating_add(staging_bytes);
    let auto_mapped_weights = should_auto_map_engram(
        has_tables,
        weight_bytes,
        scale_bytes,
        other_host_bytes,
        integrated,
        available_host_bytes,
        options,
    );
    let ram = options.embedding_table_storage == Some(crate::engram::Storage::Ram);
    let resident_scales = if auto_mapped_weights {
        has_scale_planes
    } else {
        options.embedding_resident_scales(has_scale_planes, integrated)
    };
    let resident_bytes = if ram {
        weight_bytes
            .checked_add(scale_bytes)
            .ok_or_else(|| invalid("resident embedding tables exceed the memory budget"))?
    } else if resident_scales {
        scale_bytes
    } else {
        0
    };
    let cache_bytes = if auto_mapped_weights {
        0
    } else {
        auto_disk_engram_cache_bytes(
            weight_bytes,
            resident_bytes,
            staging_bytes,
            prefetch_queue_bytes,
            mapped_host_bytes,
            integrated,
            available_host_bytes,
            options,
        )
    };
    let prefetch_enabled = if auto_mapped_weights {
        false
    } else {
        options.embedding_prefetch(cache_bytes)
    };
    let prefetch_queue_bytes = if prefetch_enabled {
        prefetch_queue_bytes
    } else {
        0
    };
    let total_bytes = resident_bytes
        .checked_add(staging_bytes)
        .and_then(|bytes| bytes.checked_add(cache_bytes))
        .and_then(|bytes| bytes.checked_add(prefetch_queue_bytes))
        .ok_or_else(|| {
            invalid("embedding tables, staging, and row cache exceed the memory budget")
        })?;
    let pending_mapped_weight_bytes = if auto_mapped_weights { weight_bytes } else { 0 };
    Ok(EngramHostPlan {
        auto_mapped_weights,
        resident_scales,
        resident_bytes,
        staging_bytes,
        cache_bytes,
        prefetch_enabled,
        prefetch_queue_bytes,
        total_bytes,
        pending_mapped_weight_bytes,
    })
}

/// Pre-KV device and host memory reservations planned for prefix-cache offload, checkpoint
/// compression, and vision input windows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PrefixCachePlan {
    pub(super) codec_profile: Option<[u8; 32]>,
    pub(super) device_bytes: u64,
    pub(super) tier_host: u64,
    pub(super) host_future: u64,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn plan_prefix_cache_overhead(
    cfg: &crate::offload::PrefixCacheOffload,
    geometry: &[CacheGeometry],
    rank_count: usize,
    data_parallel_shared: bool,
    active: usize,
    input_window: u64,
    source_window: u64,
    shard: Option<(usize, usize)>,
    integrated: bool,
    max_sequence_pages: Option<NonZeroU64>,
    minimum_pages: u64,
    initial_host_budget: impl FnOnce(u64) -> Result<u64>,
) -> Result<PrefixCachePlan> {
    cfg.validate_compression()
        .map_err(|error| invalid(error.to_string()))?;
    let capture = cfg.pool_only() && shard.is_none();
    let compression_requested = cfg.compression != crate::offload::KvCompression::Off;
    let codec_profile = if compression_requested {
        Some(flare_selene::codec_copy::checked_profile(geometry).map_err(invalid)?)
    } else {
        None
    };
    let has_pool = cfg.pool.is_some();
    let has_memory = cfg.memory_bytes.unwrap_or(0) != 0 || capture;
    let has_disk = cfg.disk.is_some() && cfg.disk_limit != Some(0);
    let compression_active = compression_requested && (has_pool || has_memory || has_disk);
    let codec_instances =
        (u64::from(has_pool) + u64::from(has_memory) + u64::from(has_disk)).max(1);
    let restore_host = if compression_active {
        let per_tier = geometry
            .iter()
            .try_fold(0u64, |total, g| {
                let [page, row] = flare_selene::shared::codec_layout::plans(g)
                    .map_err(|e| invalid(format!("invalid codec layout: {e}")))?;
                let staging = page.original_bytes().max(row.original_bytes()) as u64;
                let encode = if cfg.compression == crate::offload::KvCompression::Cpu {
                    page.max_packet().max(row.max_packet()) as u64
                } else {
                    // GPU pinned staging holds up to one page batch (or one row) plus metadata.
                    let page_gpu = flare_selene::shared::gpu_codec::GpuPlan::from_plan(&page)
                        .map_err(|e| invalid(format!("invalid GPU page codec plan: {e}")))?;
                    let row_gpu = flare_selene::shared::gpu_codec::GpuPlan::from_plan(&row)
                        .map_err(|e| invalid(format!("invalid GPU row codec plan: {e}")))?;
                    let batch = flare_selene::shared::gpu_codec::GpuPlan::page_batch_cap(
                        &page_gpu, &row_gpu,
                    );
                    (page_gpu.max_packet() * batch).max(row_gpu.max_packet()) as u64 + (1 << 20)
                };
                let share = staging.saturating_add(encode);
                total
                    .checked_add(share)
                    .ok_or_else(|| invalid("codec restore host scratch overflows memory"))
            })?
            .saturating_mul(codec_instances);
        // Bounded async CPU host-compression wave scratch (pages) + one-rank row staging.
        let async_cpu_scratch =
            if has_memory && cfg.compression == crate::offload::KvCompression::Cpu {
                let mut page_max_all_ranks = 0u64;
                let mut row_staging_max = 0u64;
                let mut row_encoded_all_ranks = 0u64;
                for g in geometry {
                    let [page, row] = flare_selene::shared::codec_layout::plans(g)
                        .map_err(|e| invalid(format!("invalid codec layout: {e}")))?;
                    page_max_all_ranks =
                        page_max_all_ranks.saturating_add(page.max_packet() as u64);
                    row_staging_max = row_staging_max
                        .max((row.original_bytes() as u64).saturating_add(row.max_packet() as u64));
                    row_encoded_all_ranks =
                        row_encoded_all_ranks.saturating_add(row.original_bytes() as u64);
                }
                let page_wave = (flare_selene::memory::CPU_COMPRESS_PAGE_SCRATCH_BYTES as u64)
                    .max(page_max_all_ranks);
                page_wave.max(row_staging_max.saturating_add(row_encoded_all_ranks))
            } else {
                0
            };
        per_tier.saturating_add(async_cpu_scratch)
    } else {
        0
    };
    let codec_device = if compression_active && cfg.compression == crate::offload::KvCompression::Gpu
    {
        let mut per_rank_device = 0u64;
        for g in geometry {
            let [page, row] = flare_selene::shared::codec_layout::plans(g)
                .map_err(|e| invalid(format!("invalid GPU codec layout: {e}")))?;
            let page_gpu = flare_selene::shared::gpu_codec::GpuPlan::from_plan(&page)
                .map_err(|e| invalid(format!("invalid GPU page codec plan: {e}")))?;
            let row_gpu = flare_selene::shared::gpu_codec::GpuPlan::from_plan(&row)
                .map_err(|e| invalid(format!("invalid GPU row codec plan: {e}")))?;
            let ws = flare_selene::shared::gpu_codec::GpuPlan::workspace_bytes_estimate_pair(
                &page_gpu, &row_gpu,
            );
            per_rank_device = per_rank_device.max(ws);
        }
        per_rank_device
    } else {
        0
    };
    let (device_bytes, offload_host, tier_host) = if cfg.enabled() {
        let layout_geometry = if data_parallel_shared && !geometry.is_empty() {
            &geometry[..1]
        } else {
            geometry
        };
        let layout = flare_selene::Layout::new(layout_geometry)?;
        let staging = input_window;
        let initial_budget = initial_host_budget(if capture {
            0
        } else {
            cfg.memory_bytes.unwrap_or(0)
        })?;
        let (device, tier_host) = cfg.headroom_with_inputs_for_budget(
            if data_parallel_shared { 1 } else { rank_count },
            &layout,
            crate::offload::PrepareInputs {
                max_active: if data_parallel_shared {
                    active.saturating_mul(rank_count.max(1))
                } else {
                    active
                },
                input_staging: staging,
                shard,
                integrated,
                max_sequence_pages,
            },
            capture.then_some(minimum_pages),
            initial_budget,
        )?;
        let device = device
            .checked_add(codec_device)
            .ok_or_else(|| invalid("GPU codec workspace overflows device memory"))?;
        let index = if staging == 0 {
            0
        } else {
            flare_selene::input::INDEX_HEADROOM_BYTES
        };
        let host = tier_host
            .checked_add(index)
            .and_then(|n| n.checked_add(restore_host))
            .ok_or_else(|| invalid("prepared input staging overflows host memory"))?;
        (device, host, tier_host)
    } else {
        (0, 0, 0)
    };
    let host_future = planned_host_future(offload_host, input_window, source_window)?;
    Ok(PrefixCachePlan {
        codec_profile,
        device_bytes,
        tier_host,
        host_future,
    })
}

/// Size one `Capacity::DEVICE_POOL` allocation against remaining rank budget, returning
/// `Ok(chosen)` when `chosen >= min_pool` or `Err(chosen)` when the pool cannot meet its floor.
#[allow(clippy::too_many_arguments)]
pub(super) fn size_device_pool_step(
    remaining: u64,
    min_cache: u64,
    preferred_cache: u64,
    later_min_pools: u64,
    device_total: u64,
    min_pool: u64,
    max_pool: u64,
    alignment: u64,
    pool_vram_limit: Option<super::PoolMemoryLimit>,
) -> std::result::Result<u64, u64> {
    let reserved = min_cache.saturating_add(later_min_pools);
    let avail_for_pool = remaining.saturating_sub(reserved);
    let cap = pool_vram_limit.map(|limit| limit.cap_bytes(avail_for_pool, device_total));
    // A configured reserve is relative to the budget after mandatory costs. Applying it
    // to the preferred KV remainder would charge the same spare memory twice.
    let after_preference = remaining
        .saturating_sub(preferred_cache)
        .saturating_sub(later_min_pools);
    let budget = avail_for_pool.min(after_preference.max(min_pool));
    let chosen = crate::async_transfer::resolve_pool_bytes(budget, cap, max_pool, alignment);
    if chosen < min_pool {
        Err(chosen)
    } else {
        Ok(chosen)
    }
}

/// Reserve the attainable portion of the shared KV target before growing device pools.
/// All mandatory pool minima have already been deducted from each rank's budget.
#[cfg_attr(not(test), allow(dead_code))]
fn preferred_kv_reserve(
    cores: &[Core],
    budgets: &[u64],
    active: u64,
    width: u64,
    physical_page_tokens: u64,
    target: PageLimit,
    growth: impl Fn(usize, u64) -> Option<u64>,
) -> Result<Vec<u64>> {
    preferred_kv_reserve_with_transfer_rows(
        cores,
        budgets,
        active,
        width,
        physical_page_tokens,
        target,
        None,
        growth,
    )
}

#[allow(clippy::too_many_arguments)]
fn preferred_kv_reserve_with_transfer_rows(
    cores: &[Core],
    budgets: &[u64],
    active: u64,
    width: u64,
    physical_page_tokens: u64,
    target: PageLimit,
    dedicated_transfer_rows: Option<u64>,
    growth: impl Fn(usize, u64) -> Option<u64>,
) -> Result<Vec<u64>> {
    let (_, pages, _) = capacities_with_transfer_rows(
        cores,
        budgets,
        active,
        width,
        physical_page_tokens,
        Some(target),
        dedicated_transfer_rows,
        &growth,
    )?;
    let rows = execution_row_count(active, width)?
        .checked_add(dedicated_transfer_rows.unwrap_or(0))
        .ok_or_else(|| invalid("dedicated transfer row count overflow"))?;
    cores
        .iter()
        .enumerate()
        .map(|(rank, core)| {
            let kv = bytes(core, 1, pages)?;
            row_backing_bytes(core, rows)?
                .checked_add(kv)
                .and_then(|n| n.checked_add(growth(rank, pages)?))
                .ok_or_else(|| invalid("preferred KV footprint exceeds available cache backing"))
        })
        .collect()
}

fn bytes(core: &Core, capacity: i32, units: u64) -> Result<u64> {
    core
        .allocations
        .iter()
        .filter_map(|a| {
            a.sizing
                .as_ref()
                .filter(|s| s.capacity == capacity)
                .map(|s| (a, s))
        })
        .try_fold(0u64, |total, (a, s)| {
            let size = aligned_plane_bytes(units, s.unit_bytes, a.alignment as u64, s.maximum)?;
            total
                .checked_add(size)
                .ok_or_else(|| invalid("cache allocation size overflow"))
        })
}

/// Physical bytes needed to back `units` continuation rows after aliasing null row zero's full
/// granules onto a single shared granule.
fn row_backing_bytes(core: &Core, units: u64) -> Result<u64> {
    let span = bytes(core, 0, units)?;
    if units == 0 {
        return Ok(span);
    }
    let saved: u64 = core
        .allocations
        .iter()
        .filter_map(|a| {
            a.sizing
                .as_ref()
                .filter(|s| s.capacity == 0)
                .map(|s| (a, s))
        })
        .map(|(a, s)| super::cache_memory::sentinel_saved_bytes(s.unit_bytes, a.alignment as u64))
        .sum();
    Ok(span - saved)
}

/// Host memory reserved for post-KV-sizing allocations: offload tiers/index/restore staging plus
/// one prepared-input staging window and one decoded-source retention window.
fn planned_host_future(offload_host: u64, input_window: u64, source_window: u64) -> Result<u64> {
    offload_host
        .checked_add(input_window)
        .and_then(|bytes| bytes.checked_add(source_window))
        .ok_or_else(|| invalid("CPU image input windows overflow host memory"))
}

/// Effective chain page count for pool-only host capture sizing.
fn capture_chain_pages(pages: u64, max_sequence_pages: NonZeroU64) -> u64 {
    pages.min(max_sequence_pages.get())
}

/// Additional per-GPU cost above the capture buffer reserved before pool registration.
fn capture_growth(
    layout: &flare_selene::Layout,
    pages: u64,
    reserved: u64,
    host_free: u64,
    shared_ranks: u64,
) -> Option<u64> {
    let slots = pages.checked_add(layout.row_slots() as u64)?;
    let extra = slots.checked_mul(layout.page_record_bytes)?.saturating_sub(reserved);
    let host_share = if shared_ranks == 0 { 0 } else { extra.div_ceil(shared_ranks) };
    if extra > host_free {
        return None;
    }
    host_share.checked_add(extra.div_ceil(512))
}

/// Validates that a `Snapshot` or `Restore` execution graph inside `core` satisfies the exact
/// input-binding contract required by [`crate::execution::host_snapshot_overflow::HostSnapshotPlan`],
/// delegating to the shared validation helpers in `host_snapshot_overflow`.
fn valid_core_snapshot_graph_binding(
    contract: &crate::model::PreparedContract,
    execution: &super::protobuf::wire::Execution,
    graph: &super::protobuf::wire::ExecutionGraph,
    kind: crate::execution::GraphKind,
) -> Option<u64> {
    use crate::execution::{Dtype, host_snapshot_overflow};
    let semantics = contract.graph(&graph.name).ok()?;
    let (state_row_name, live_rows_name) =
        host_snapshot_overflow::resolve_snapshot_graph_input_names(semantics, kind)?;
    let state_buf = execution
        .buffers
        .iter()
        .find(|b| b.name == state_row_name)?;
    let live_buf = execution
        .buffers
        .iter()
        .find(|b| b.name == live_rows_name)?;
    let state_dtype = Dtype::try_from(state_buf.dtype.as_str()).ok()?;
    let live_dtype = Dtype::try_from(live_buf.dtype.as_str()).ok()?;
    let state_binding = graph
        .input_bindings
        .iter()
        .find(|b| b.buffer_name == state_row_name)?;
    let live_binding = graph
        .input_bindings
        .iter()
        .find(|b| b.buffer_name == live_rows_name)?;
    host_snapshot_overflow::validate_snapshot_binding_geometry(
        state_dtype,
        &state_buf.shape,
        state_binding.nbytes,
        live_dtype,
        &live_buf.shape,
        live_binding.nbytes,
        graph.batch_capacity,
    )?;
    Some(graph.batch_capacity)
}

/// Validated boot-time dedicated host-snapshot transfer-row plan carried forward from
/// [`plan_dedicated_host_snapshot_transfer_rows`] into the post-reserve host-RAM re-check so
/// both stages use the exact `state_pool`-validated `row_bytes` across all ranks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DedicatedHostSnapshotPlan {
    transfer_rows: u64,
    row_bytes: usize,
}

/// Boot-time pairing of the full unretained `PreparedContract` with the `cores[0]`-retained
/// contract and retained execution width.
///
/// Carrying both together lets `size_caches` size cache budgets from `retained` while passing
/// `prepared` into [`plan_boot_dedicated_host_snapshot`] so excluded wider graphs never slip past
/// boot planning and fail later in `HostSnapshotPlan::plan_required`.
struct BootContractSet<'a> {
    prepared: &'a crate::model::PreparedContract,
    retained: crate::model::PreparedContract,
    width: u64,
}

impl<'a> BootContractSet<'a> {
    fn for_cores(cores: &[Core], prepared: &'a crate::model::PreparedContract) -> Result<Self> {
        let mut retained = prepared.clone();
        // The core also declares graphs excluded by runtime reductions. Their storage
        // requirements must not enlarge the selected cache budget.
        retained.graphs.retain(|g| {
            cores[0]
                .execution
                .as_ref()
                .unwrap()
                .graphs
                .iter()
                .any(|graph| graph.name == g.graph)
        });
        let width = cores[0]
            .execution
            .as_ref()
            .unwrap()
            .graphs
            .iter()
            .map(|graph| {
                retained
                    .graph(&graph.name)
                    .map(|g| g.state_rows_per_request as u64)
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .max()
            .unwrap_or(1);
        Ok(Self {
            prepared,
            retained,
            width,
        })
    }
}

/// Runs the `size_caches` dedicated host-snapshot planning stage against `boot_contracts.prepared`
/// (never `boot_contracts.retained`) and checks per-rank VRAM headroom for `execution_rows +
/// transfer_rows` plus `check_pages`.
#[allow(clippy::too_many_arguments)]
fn plan_boot_dedicated_host_snapshot(
    cores: &[Core],
    boot_contracts: &BootContractSet<'_>,
    parallelism: crate::model::ParallelismContract,
    is_clustered: bool,
    any_integrated: bool,
    active: u64,
    execution_rows: u64,
    minimum_pages: u64,
    target_pages: u64,
    automatic: bool,
    available: &[u64],
    min_pool_reserve: &[u64],
    available_host_bytes: Option<u64>,
    memlock_ok: impl FnOnce(usize, usize) -> bool,
) -> Option<DedicatedHostSnapshotPlan> {
    plan_dedicated_host_snapshot_transfer_rows(
        cores,
        boot_contracts.prepared,
        parallelism,
        is_clustered,
        any_integrated,
        active,
        boot_contracts.width,
        minimum_pages,
        available_host_bytes,
        memlock_ok,
    )
    .filter(|plan| {
        let check_pages = if automatic {
            target_pages.max(minimum_pages)
        } else {
            minimum_pages
        };
        let Some(phys_rows) = execution_rows.checked_add(plan.transfer_rows) else {
            return false;
        };
        cores
            .iter()
            .zip(available)
            .enumerate()
            .all(|(idx, (core, &budget))| {
                let pool_min = min_pool_reserve.get(idx).copied().unwrap_or(0);
                let avail = budget.saturating_sub(pool_min);
                row_backing_bytes(core, phys_rows)
                    .and_then(|row_bytes| {
                        Ok(row_bytes.checked_add(bytes(core, 1, check_pages)?))
                    })
                    .ok()
                    .flatten()
                    .is_some_and(|need| need <= avail)
            })
    })
}

/// Determines whether a single-host discrete-GPU DP-EP load should allocate dedicated
/// unaliased GPU transfer scratch rows (`execution + transfer_rows`, `snapshot_pages = [0..0; transfer_rows]`)
/// instead of mapping thousands of VMM-aliased snapshot slots across KV planes.
///
/// Shares [`crate::execution::host_snapshot_overflow`]'s fail-closed validation helpers
/// (DP-EP topology, large row-to-page ratio, valid `state_pool` + `Snapshot`/`Restore` bindings,
/// no other graph binding `PrefixStateRow`/`SnapshotStateRow`, `state_rows_per_request` parity,
/// `minimum_pages >= active`, cgroup-clamped host RAM affordability, and `RLIMIT_MEMLOCK`
/// headroom) so boot-time sizing never trades away VMM-aliased GPU snapshots unless host-DRAM
/// snapshot overflow will activate.
#[allow(clippy::too_many_arguments)]
fn plan_dedicated_host_snapshot_transfer_rows(
    cores: &[Core],
    full_contract: &crate::model::PreparedContract,
    parallelism: crate::model::ParallelismContract,
    is_clustered: bool,
    any_integrated: bool,
    active: u64,
    width: u64,
    minimum_pages: u64,
    available_host_bytes: Option<u64>,
    memlock_ok: impl FnOnce(usize, usize) -> bool,
) -> Option<DedicatedHostSnapshotPlan> {
    use crate::execution::{Dtype, GraphKind, host_snapshot_overflow};

    if is_clustered || any_integrated || !parallelism.is_dp_ep() {
        return None;
    }
    // Match `HostSnapshotPlan::plan`'s `usable_kv_pages >= config.limits.max_active` check.
    if minimum_pages < active {
        return None;
    }
    let world_size = u64::try_from(parallelism.world_size()).ok()?;
    if world_size < 2 || cores.len() != world_size as usize {
        return None;
    }
    let execution = execution_row_count(active, width).ok()?;
    let execution_u32 = u32::try_from(execution).ok()?;
    let active_usize = usize::try_from(active).ok()?;

    // Match `HostSnapshotPlan::plan`'s `expected_execution_rows` check: `scheduler_capabilities`
    // (`model.rs:427-435`) derives `state_rows_per_request` as the max over all unretained
    // `config.contract.graphs`, while boot sizing derives `width` as the max over the retained
    // manifest graphs. Computing `contract_width` from `full_contract` (unretained `prepared`)
    // ensures an excluded wider graph falls back here instead of failing `plan_required` later.
    let contract_width = full_contract
        .graphs
        .iter()
        .map(|g| g.state_rows_per_request as u64)
        .max()
        .unwrap_or(1);
    if contract_width != width {
        return None;
    }

    let mut common_transfer = host_snapshot_overflow::MAX_TRANSFER_ROWS as u64;
    let mut min_required_all = 1u64;
    let mut expected_row_bytes: Option<usize> = None;

    for core in cores {
        let row_allocs: Vec<_> = core
            .allocations
            .iter()
            .filter_map(|a| a.sizing.as_ref().filter(|s| s.capacity == 0))
            .collect();
        let kv_allocs: Vec<_> = core
            .allocations
            .iter()
            .filter_map(|a| a.sizing.as_ref().filter(|s| s.capacity == 1))
            .collect();
        if row_allocs.len() != 1 || kv_allocs.is_empty() {
            return None;
        }
        let row_sizing = row_allocs[0];
        let row_unit_bytes = row_sizing.unit_bytes;
        let page_bytes = kv_allocs
            .iter()
            .try_fold(0u64, |acc, s| acc.checked_add(s.unit_bytes))?;
        if !host_snapshot_overflow::row_exceeds_alias_threshold(row_unit_bytes, page_bytes) {
            return None;
        }
        let max_extent_rows = row_sizing.maximum.checked_sub(execution)?;
        if max_extent_rows == 0 {
            return None;
        }

        let exec = core.execution.as_ref()?;
        let state_pool = exec.buffers.iter().find(|b| b.name == "state_pool")?;
        let state_pool_dtype = Dtype::try_from(state_pool.dtype.as_str()).ok()?;
        let row_bytes = host_snapshot_overflow::validate_state_pool_layout(
            state_pool_dtype,
            &state_pool.shape,
            &state_pool.strides,
            None,
            Some(row_unit_bytes),
        )?;
        match expected_row_bytes {
            Some(prev) if prev != row_bytes => return None,
            None => expected_row_bytes = Some(row_bytes),
            _ => {}
        }

        let core_width = exec
            .graphs
            .iter()
            .map(|g| {
                full_contract
                    .graph(&g.name)
                    .ok()
                    .map(|s| s.state_rows_per_request as u64)
            })
            .collect::<Option<Vec<_>>>()?
            .into_iter()
            .max()
            .unwrap_or(1);
        if core_width != width {
            return None;
        }

        let mut snapshot_batches = Vec::new();
        let mut restore_batches = Vec::new();
        for graph in &exec.graphs {
            let kind = GraphKind::try_from(graph.kind.as_str()).ok()?;
            if !matches!(kind, GraphKind::Snapshot | GraphKind::Restore) {
                let semantics = full_contract.graph(&graph.name).ok()?;
                if host_snapshot_overflow::non_snapshot_graph_uses_state_row_source(semantics) {
                    return None;
                }
                continue;
            }
            let batch = usize::try_from(valid_core_snapshot_graph_binding(
                full_contract,
                exec,
                graph,
                kind,
            )?)
            .ok()?;
            if kind == GraphKind::Snapshot {
                snapshot_batches.push(batch);
            } else {
                restore_batches.push(batch);
            }
        }
        let max_extent_usize = usize::try_from(max_extent_rows).unwrap_or(usize::MAX);
        let (min_req, desired) = host_snapshot_overflow::compute_transfer_row_bounds(
            &snapshot_batches,
            &restore_batches,
            max_extent_usize,
        )?;
        min_required_all = min_required_all.max(min_req as u64);
        common_transfer = common_transfer.min(desired as u64);
    }

    if common_transfer < min_required_all {
        return None;
    }
    let row_bytes = expected_row_bytes?;
    // Verify cgroup-clamped host RAM and process `RLIMIT_MEMLOCK` can afford at least the minimum
    // host snapshot pool on every local rank before dropping VMM-aliased GPU snapshots.
    host_snapshot_overflow::host_snapshot_target_rows(
        active_usize,
        execution_u32,
        row_bytes,
        world_size,
        available_host_bytes?,
    )?;
    if !memlock_ok(cores.len(), row_bytes) {
        return None;
    }
    Some(DedicatedHostSnapshotPlan {
        transfer_rows: common_transfer,
        row_bytes,
    })
}

pub(super) fn capacities(
    cores: &[Core],
    available: &[u64],
    active: u64,
    width: u64,
    page_tokens: u64,
    page_limit: Option<PageLimit>,
    capture_growth: impl Fn(usize, u64) -> Option<u64>,
) -> Result<(u64, u64, u64)> {
    capacities_with_transfer_rows(
        cores,
        available,
        active,
        width,
        page_tokens,
        page_limit,
        None,
        capture_growth,
    )
}

#[allow(clippy::too_many_arguments)]
fn capacities_with_transfer_rows(
    cores: &[Core],
    available: &[u64],
    active: u64,
    width: u64,
    page_tokens: u64,
    page_limit: Option<PageLimit>,
    dedicated_transfer_rows: Option<u64>,
    capture_growth: impl Fn(usize, u64) -> Option<u64>,
) -> Result<(u64, u64, u64)> {
    if cores.len() != available.len()
        || cores.is_empty()
        || !(1..=crate::execution::REQUEST_LANES as u64).contains(&active)
        || width == 0
        || page_tokens == 0
    {
        return Err(invalid("invalid cache planning geometry"));
    }
    let execution = execution_row_count(active, width)?;
    let transfer_rows = dedicated_transfer_rows.unwrap_or(0);
    let physical_rows = execution
        .checked_add(transfer_rows)
        .ok_or_else(|| invalid("dedicated transfer row count overflow"))?;
    let minimum_pages = minimum_kv_pages(active, page_tokens, page_limit)?;
    let mut cached = u32::MAX as u64 - execution;
    let mut maximum_pages = page_limit.map_or(u64::MAX, |limit| limit.maximum);
    for (rank, (core, &budget)) in cores.iter().zip(available).enumerate() {
        let rows: Vec<_> = core
            .allocations
            .iter()
            .filter_map(|a| a.sizing.as_ref().filter(|s| s.capacity == 0))
            .collect();
        let pages: Vec<_> = core
            .allocations
            .iter()
            .filter_map(|a| a.sizing.as_ref().filter(|s| s.capacity == 1))
            .collect();
        if rows.len() != 1 || pages.is_empty() {
            return Err(invalid(
                "model requires continuation-row and KV-page allocations",
            ));
        }
        let fixed = row_backing_bytes(core, physical_rows)?;
        if fixed > budget {
            return Err(invalid(format!(
                "selected concurrency and verification width exceed available memory: \
                 rank {rank} needs {fixed} bytes for {physical_rows} continuation rows, \
                 but only {budget} bytes are available"
            )));
        }
        cached = cached.min((budget - fixed) / rows[0].unit_bytes);
        if rows[0].maximum < physical_rows {
            return Err(invalid(
                "continuation virtual extent cannot hold execution state and prefix cache",
            ));
        }
        cached = cached.min(rows[0].maximum - execution);
        maximum_pages = maximum_pages.min(pages.iter().map(|s| s.maximum).min().unwrap());
    }
    if maximum_pages < minimum_pages {
        return Err(invalid(
            "prepared virtual extent cannot hold minimum KV capacity",
        ));
    }
    let fits = |rows, pages| {
        cores.iter().zip(available).enumerate().all(|(rank, (p, &budget))| {
            row_backing_bytes(p, rows)
                .and_then(|n| {
                    n.checked_add(bytes(p, 1, pages)?)
                        .ok_or_else(|| invalid("cache footprint overflow"))
                })
                .is_ok_and(|device| {
                    capture_growth(rank, pages)
                        .and_then(|extra| device.checked_add(extra))
                        .is_some_and(|total| total <= budget)
                })
        })
    };
    for (rank, (core, &budget)) in cores.iter().zip(available).enumerate() {
        let required = row_backing_bytes(core, physical_rows)?
            .checked_add(bytes(core, 1, minimum_pages)?)
            .ok_or_else(|| invalid("cache footprint overflow"))?;
        if required > budget {
            return Err(invalid(format!(
                "available memory cannot hold execution state and minimum KV capacity: \
                 rank {rank} needs {required} bytes for {physical_rows} continuation rows and \
                 {minimum_pages} KV pages, but only {budget} bytes are available"
            )));
        }
    }
    let (mut low, mut high) = (minimum_pages, maximum_pages);
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        if fits(physical_rows, mid) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    if dedicated_transfer_rows.is_some() {
        // Dedicated unaliased transfer rows are already backed physically in `state_pool`;
        // KV planes stay 100% unaliased with zero VMM-aliased snapshot slots.
        return Ok((physical_rows, low, transfer_rows));
    }
    // Snapshot virtual rows alias KV backing; they do not consume another physical budget.
    for core in cores {
        let row = core
            .allocations
            .iter()
            .find(|a| a.sizing.as_ref().is_some_and(|s| s.capacity == 0))
            .unwrap();
        let unit = row.sizing.as_ref().unwrap().unit_bytes;
        let planes: Vec<_> = core
            .allocations
            .iter()
            .filter_map(|a| {
                a.sizing
                    .as_ref()
                    .filter(|s| s.capacity == 1)
                    .map(|s| (a, s))
            })
            .collect();
        let largest = planes.iter().map(|(_, s)| s.unit_bytes).max().unwrap();
        let largest_count = planes
            .iter()
            .filter(|(_, s)| s.unit_bytes == largest)
            .count() as u64;
        let page: u64 = planes.iter().map(|(_, s)| s.unit_bytes).sum();
        let borrowed: u64 = planes
            .iter()
            .filter(|(a, s)| {
                super::cache_memory::alias_plane(
                    s.unit_bytes,
                    largest,
                    largest_count,
                    unit,
                    page,
                    a.alignment as u64,
                )
            })
            .map(|(a, s)| (low * s.unit_bytes).div_ceil(a.alignment as u64) * a.alignment as u64)
            .sum();
        let mapped = bytes(core, 0, execution)? + borrowed;
        cached = cached.min(mapped / unit - execution);
        while cached > 0 && bytes(core, 0, execution + cached)? > mapped {
            cached -= 1;
        }
    }
    Ok((execution + cached, low, cached))
}

impl NativeModel {
    /// Refuse an occupied limit smaller than the known fixed model storage before loading it.
    pub(super) unsafe fn check_memory_limit(
        &self,
        cores: &[Core],
        options: &LoadOptions,
        initial: &[MemorySnapshot],
        embedding_host_bytes: u64,
    ) -> Result<()> {
        if !matches!(
            options.memory_limit,
            Some(MemoryLimit::Bytes(_) | MemoryLimit::Fraction(_))
        ) {
            return Ok(());
        }
        for ((rank, core), &memory) in self.ranks.iter().zip(cores).zip(initial) {
            let fixed = if rank.integrated {
                cores
                    .iter()
                    .zip(&self.ranks)
                    .filter(|(_, r)| r.integrated)
                    .try_fold(0u64, |total, (p, _)| {
                        fixed_bytes(p, true)
                            .and_then(|n| {
                                n.checked_add(min_device_pool_bytes(p)?)
                                    .ok_or_else(|| invalid("shared fixed memory overflow"))
                            })
                            .and_then(|n| {
                                total
                                    .checked_add(n)
                                    .ok_or_else(|| invalid("shared fixed memory overflow"))
                            })
                    })?
            } else {
                fixed_bytes(core, false)?
                    .checked_add(min_device_pool_bytes(core)?)
                    .ok_or_else(|| invalid("fixed memory and device pool minimum overflow"))?
            };
            let current = unsafe { rank.memory_snapshot()? };
            let loaded = fixed
                .checked_add(if rank.integrated {
                    embedding_host_bytes
                } else {
                    0
                })
                .and_then(|fixed| fixed.checked_add(memory.free.saturating_sub(current.free)))
                .ok_or_else(|| invalid("fixed memory and context footprint overflow"))?;
            limited_budget(
                current,
                loaded,
                options.memory_limit,
                headroom(&self.server_config)?,
                rank.integrated,
                0,
            )?;
        }
        Ok(())
    }

    pub(super) unsafe fn size_caches(
        &mut self,
        cores: &mut [Core],
        prepared: &crate::model::PreparedContract,
        progress: &StartupProgress,
        active: usize,
        mode: CacheSizingMode,
        agree: &mut dyn super::model::CacheAgreement,
        options: &LoadOptions,
        initial: &[MemorySnapshot],
        embedding_host_bytes: u64,
        pending_engram_weight_bytes: u64,
    ) -> Result<CacheSizing> {
        let probe = matches!(mode, CacheSizingMode::Probe { .. });
        let automatic = options.max_concurrency.is_none() && active > 1;
        // Peers check local minima before any host enters a collective that maps resources.
        let can_decline_locally = probe || (automatic && self.cluster().is_none());
        // Local host tiers register after cache backing; pool regions register before sizing.
        let reserve = headroom(&self.server_config)?;
        let page_tokens = self.server_config["page_tokens"]
            .as_u64()
            .filter(|&tokens| tokens != 0)
            .ok_or_else(|| invalid("model requires physical page geometry"))?;
        let boot_contracts = BootContractSet::for_cores(cores, prepared)?;
        let contract = &boot_contracts.retained;
        let width = boot_contracts.width;
        let mut observations = self
            .ranks
            .iter()
            .map(|rank| unsafe { rank.memory_snapshot() })
            .collect::<Result<Vec<_>>>()?;
        if let CacheSizingMode::Probe {
            additional_device_bytes,
        } = mode
        {
            for memory in &mut observations {
                memory.free = memory.free.saturating_sub(additional_device_bytes);
            }
        }
        let integrated = self.ranks.iter().filter(|rank| rank.integrated).count() as u64;
        let integrated_state = (integrated > 0)
            .then(|| -> Result<(MemorySnapshot, u64)> {
                let free = observations
                    .iter()
                    .zip(&self.ranks)
                    .filter(|(_, r)| r.integrated)
                    .map(|(m, _)| m.free)
                    .min()
                    .unwrap();
                let total = observations
                    .iter()
                    .zip(&self.ranks)
                    .filter(|(_, r)| r.integrated)
                    .map(|(m, _)| m.total)
                    .min()
                    .unwrap();
                let fixed = cores
                    .iter()
                    .zip(&self.ranks)
                    .filter(|(_, r)| r.integrated)
                    .try_fold(0u64, |n, (p, _)| {
                        fixed_bytes(p, true).and_then(|bytes| {
                            n.checked_add(bytes)
                                .ok_or_else(|| invalid("shared fixed memory overflow"))
                        })
                    })?
                    .checked_add(embedding_host_bytes)
                    .ok_or_else(|| invalid("resident host memory overflows the shared budget"))?;
                let observed_drop = initial
                    .iter()
                    .zip(&self.ranks)
                    .filter(|(_, r)| r.integrated)
                    .map(|(m, _)| m.free.saturating_sub(free))
                    .max()
                    .unwrap_or(0);
                Ok((MemorySnapshot { free, total }, fixed.max(observed_drop)))
            })
            .transpose()?;
        let host_budget_for = |future: u64| -> Result<u64> {
            match integrated_state {
                Some((memory, loaded)) => Ok(integrated_offload_host_budget(
                    memory,
                    loaded,
                    options.memory_limit,
                    future,
                )),
                None => Ok(flare_selene::offload::host_pool_budget(
                    future.saturating_add(pending_engram_weight_bytes),
                )?),
            }
        };
        let input_window = crate::offload::input_staging_bytes(contract, |name| {
            cores[0]
                .execution
                .as_ref()?
                .buffers
                .iter()
                .find(|buffer| buffer.name == name)
                .map(|buffer| buffer.nbytes)
        })?;
        let context_limit = self.server_config["max_sequence_tokens"]
            .as_u64()
            .and_then(NonZeroU64::new)
            .ok_or_else(|| invalid("model requires a prepared context ceiling"))?;
        let context = context_limit.get();
        let ceiling = match page_ceiling(options.kv_cache_limit, context, active as u64, contract)
        {
            Ok(ceiling) => ceiling,
            Err(_)
                if can_decline_locally
                    && matches!(options.kv_cache_limit, KvCacheLimit::Tokens(_))
                    && page_ceiling(options.kv_cache_limit, context, 1, contract).is_ok() =>
            {
                return Ok(CacheSizing::CandidateFits(false));
            }
            Err(err) => return Err(err),
        };
        let max_sequence_pages = max_sequence_pages(context_limit, contract.cache.page_tokens)?;
        let minimum_pages = minimum_kv_pages(active as u64, page_tokens, ceiling)?;
        let extent = cores
            .iter()
            .flat_map(|core| &core.allocations)
            .filter_map(|a| a.sizing.as_ref().filter(|s| s.capacity == 1))
            .map(|s| s.maximum)
            .min()
            .ok_or_else(|| invalid("missing KV page allocation"))?;
        let page_width = NonZeroU64::new(contract.cache.page_tokens as u64)
            .ok_or_else(|| invalid("model requires a positive logical KV page size"))?
            .get();
        let mut device_pool_names: Vec<String> = cores[0]
            .allocations
            .iter()
            .filter(|a| a.sizing.as_ref().is_some_and(|s| s.capacity == 2))
            .map(|a| a.name.clone())
            .collect();
        device_pool_names.sort();
        let preferred_tokens = preferred_kv_tokens(options, !device_pool_names.is_empty());
        let target_pages = preferred_tokens
            .map_or(minimum_pages, |tokens| tokens.div_ceil(page_width))
            .min(ceiling.map_or(u64::MAX, |limit| limit.maximum))
            .min(extent);
        let execution_rows = execution_row_count(active as u64, width)?;
        if can_decline_locally
            && (minimum_pages > extent
                || cores.iter().any(|core| {
                    core.allocations
                        .iter()
                        .filter_map(|a| a.sizing.as_ref())
                        .any(|s| s.capacity == 0 && s.maximum < execution_rows)
                }))
        {
            return Ok(CacheSizing::CandidateFits(false));
        }
        let capture = options.prefix_cache.pool_only() && self.cluster().is_none();
        let cfg = &options.prefix_cache;
        let compression_requested = cfg.compression != crate::offload::KvCompression::Off;
        let codec_layout = if compression_requested {
            let layout = contract.cache.codec_layout.as_ref().ok_or_else(|| {
                invalid("checkpoint compression requested, but the core was exported without a codec layout")
            })?;
            Some(layout)
        } else {
            None
        };
        let mut geometry = if cfg.enabled() {
            let execution_rows = execution_row_count(active as u64, width)?;
            cores
                .iter()
                .map(|core| {
                    cache_geometry(
                        core,
                        contract.cache.page_tokens as u64,
                        execution_rows,
                        1,
                        codec_layout,
                    )
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        for g in &mut geometry {
            g.placement = cfg.compression;
        }
        #[cfg(feature = "images")]
        let source_window = if input_window == 0 {
            0
        } else if contract.vision.enabled() {
            let context_tokens = usize::try_from(context)
                .map_err(|_| invalid("prepared context ceiling exceeds usize"))?;
            crate::frontend::images::ImageLimits::for_vision(&contract.vision, context_tokens)?
                .source_retention_bytes()?
        } else {
            crate::frontend::images::ImageLimits::default().source_retention_bytes()?
        };
        #[cfg(not(feature = "images"))]
        let source_window = 0;
        let parallelism = self
            .server_config
            .get("parallelism")
            .and_then(|value| {
                serde_json::from_value::<crate::model::ParallelismContract>(value.clone()).ok()
            })
            .unwrap_or(crate::model::ParallelismContract::Tp);
        let data_parallel_shared = parallelism.is_dp_ep();
        let prefix_plan = match plan_prefix_cache_overhead(
            cfg,
            &geometry,
            self.ranks.len(),
            data_parallel_shared,
            active,
            input_window,
            source_window,
            self.cluster().map(|cluster| (cluster.rank, cluster.world)),
            integrated > 0,
            Some(max_sequence_pages),
            minimum_pages,
            &host_budget_for,
        ) {
            Ok(plan) => plan,
            Err(crate::Error::Execution(crate::ExecutionError::Capacity(_))) if can_decline_locally => {
                return Ok(CacheSizing::CandidateFits(false));
            }
            Err(error) => return Err(error),
        };
        let codec_profile = prefix_plan.codec_profile;
        let offload_bytes = prefix_plan.device_bytes;
        let tier_host = prefix_plan.tier_host;
        let host_future = prefix_plan.host_future;
        let mut available = Vec::new();
        let mut loaded_bytes = Vec::new();
        for (index, (rank, core)) in self.ranks.iter().zip(cores.iter()).enumerate() {
            let (memory, loaded, future, share) = if rank.integrated {
                let memory = MemorySnapshot {
                    free: observations
                        .iter()
                        .zip(&self.ranks)
                        .filter(|(_, r)| r.integrated)
                        .map(|(m, _)| m.free)
                        .min()
                        .unwrap(),
                    total: observations[index].total,
                };
                let fixed = cores
                    .iter()
                    .zip(&self.ranks)
                    .filter(|(_, r)| r.integrated)
                    .try_fold(0u64, |n, (p, _)| {
                        fixed_bytes(p, true).and_then(|bytes| {
                            n.checked_add(bytes)
                                .ok_or_else(|| invalid("shared fixed memory overflow"))
                        })
                    })?;
                let fixed = fixed.checked_add(embedding_host_bytes).ok_or_else(|| {
                    invalid("resident host memory overflows the shared budget")
                })?;
                (
                    memory,
                    fixed.max(initial[index].free.saturating_sub(memory.free)),
                    offload_bytes
                        .saturating_mul(integrated)
                        .saturating_add(host_future),
                    integrated,
                )
            } else {
                (
                    observations[index],
                    fixed_bytes(core, false)?
                        .max(initial[index].free.saturating_sub(observations[index].free)),
                    offload_bytes,
                    1,
                )
            };
            if can_decline_locally
                && options
                    .memory_limit
                    .and_then(|limit| limit.occupied_bytes(memory.total))
                    .is_some_and(|limit| loaded.saturating_add(future) > limit)
            {
                return Ok(CacheSizing::CandidateFits(false));
            }
            available.push(
                limited_budget(
                    memory,
                    loaded,
                    options.memory_limit,
                    reserve,
                    rank.integrated,
                    future,
                )? / share,
            );
            loaded_bytes.push(loaded / share);
        }
        let peers = if let Some(cluster) = self.cluster().filter(|_| !probe) {
            agree.pool(crate::offload::shard::PoolOffer {
                enabled: options.prefix_cache.pool.is_some(),
                identity: if options.prefix_cache.pool.is_some() {
                    super::model::offload_identity(&self.server_config)?
                } else {
                    [0; 32]
                },
                layout: if options.prefix_cache.pool.is_none() {
                    [0; 16]
                } else {
                    flare_selene::geometry::fingerprint(&geometry)
                },
                codec_profile,
                rank: cluster.rank,
                world: cluster.world,
                gpu_uuid: if options.prefix_cache.pool.is_some() {
                    crate::cuda::device_uuid(self.ranks[0].device)?
                } else {
                    [0; 16]
                },
            })?
        } else {
            None
        };
        let mut pool_host_charge = 0u64;
        if let Some(pool) = options.prefix_cache.pool.as_ref().filter(|_| !probe) {
            let serving_pages = if automatic && self.cluster().is_none() {
                target_pages.max(minimum_pages)
            } else {
                minimum_pages
            };
            let minimum = cores
                .iter()
                .map(|core| {
                    row_backing_bytes(core, 1 + active as u64 * width)?
                        .checked_add(bytes(core, 1, serving_pages)?)
                        .and_then(|n| n.checked_add(min_device_pool_bytes(core).ok()?))
                        .ok_or_else(|| invalid("minimum cache footprint overflow"))
                })
                .collect::<Result<Vec<_>>>()?;
            // A local memory change between probe and allocation may invalidate this slot count.
            if can_decline_locally && minimum.iter().zip(&available).any(|(need, free)| need > free) {
                return Ok(CacheSizing::CandidateFits(false));
            }
            // Reserve the minimum serving footprint before approving pool registration.
            capacities(
                cores,
                &available,
                active as u64,
                width,
                page_tokens,
                ceiling,
                |_, _| Some(0),
            )?;
            let host = host_budget_for(host_future).map_err(|error| error.to_string());
            let budget = crate::offload::pool::Budget {
                host,
                devices: available
                    .iter()
                    .zip(&minimum)
                    .zip(&self.ranks)
                    .map(|((&available, &minimum), rank)| {
                        (available.saturating_sub(minimum), rank.integrated)
                    })
                    .collect(),
            };
            let uuids = self
                .ranks
                .iter()
                .map(|rank| crate::cuda::device_uuid(rank.device))
                .collect::<Result<Vec<_>>>()?;
            let cluster = self.cluster().map(|cluster| cluster.world);
            let attachment = crate::offload::pool::start(
                &mut self.offload,
                flare_selene::pool::PoolBuilder {
                    options: pool,
                    identity: super::model::offload_identity(&self.server_config)?,
                    geometry: &geometry,
                    gpu_uuids: uuids,
                    registration_context: self.ranks[0].context as usize,
                    budget,
                    peers,
                    disk: options.prefix_cache.disk.is_some()
                        && options.prefix_cache.disk_limit != Some(0),
                },
                progress,
                |approved| match cluster {
                    Some(world) => Ok(agree.pool_approved(approved, world)?),
                    None => Ok(true),
                },
            );
            let charges = match attachment {
                Ok(charges) => charges,
                Err(crate::Error::Execution(crate::ExecutionError::Capacity(_))) if can_decline_locally => {
                    return Ok(CacheSizing::CandidateFits(false));
                }
                Err(error) => return Err(error),
            };
            for ((available, charge), rank) in available.iter_mut().zip(charges).zip(&self.ranks) {
                *available = available.saturating_sub(charge);
                if rank.integrated {
                    pool_host_charge = pool_host_charge.saturating_add(charge);
                }
            }
        }
        // Reserve per-rank memory for `Prepare async transfers` (GPU MMU page tables and streams
        // on discrete GPUs; full `HOST_POOL + bounce_pool + page_tables + margin` on unified-DRAM
        // integrated GPUs, coordinated with `host_future` / prefix-cache offload) before sizing
        // `DEVICE_POOL` and KV caches so `Start server` cannot OOM.
        let has_async_transfers = cores.iter().any(|core| {
            core.execution
                .as_ref()
                .is_some_and(|exec| !exec.async_transfers.is_empty())
        });
        let min_pool_reserve = if has_async_transfers || !device_pool_names.is_empty() {
            cores
                .iter()
                .map(min_device_pool_bytes)
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let snapshot_host_avail_initial = available_host_ram_bytes()
            .map(|avail| avail.saturating_sub(host_future.saturating_add(pending_engram_weight_bytes)));
        let dedicated_plan = plan_boot_dedicated_host_snapshot(
            cores,
            &boot_contracts,
            parallelism,
            self.cluster().is_some(),
            integrated > 0,
            active as u64,
            execution_rows,
            minimum_pages,
            target_pages,
            automatic,
            &available,
            &min_pool_reserve,
            snapshot_host_avail_initial,
            crate::execution::host_snapshot_overflow::memlock_allows_host_snapshots,
        );
        let dedicated_transfer_rows = dedicated_plan.map(|plan| plan.transfer_rows);
        let physical_fixed_rows = execution_rows + dedicated_transfer_rows.unwrap_or(0);
        let min_kv_reserve = if has_async_transfers || !device_pool_names.is_empty() {
            let mut reserve_vec = Vec::with_capacity(cores.len());
            for core in cores.iter() {
                let req = row_backing_bytes(core, physical_fixed_rows)?
                    .checked_add(bytes(core, 1, minimum_pages)?)
                    .ok_or_else(|| invalid("minimum cache footprint overflow"))?;
                reserve_vec.push(req);
            }
            reserve_vec
        } else {
            Vec::new()
        };
        let mut async_transfer_host_total = 0u64;
        let async_transfer_host_caps = if has_async_transfers {
            let total_host_ram = crate::async_transfer::worker::total_host_ram_bytes();
            let discrete_ranks = self.ranks.iter().filter(|r| !r.integrated).count();
            let discrete_future = host_future.saturating_add(pending_engram_weight_bytes);
            let (discrete_avail, discrete_total) = if discrete_ranks > 0 {
                async_transfer_host_ram(discrete_future, options.pool_ram_limit.is_none())
            } else {
                (0, total_host_ram)
            };
            #[cfg(windows)]
            let discrete_avail = {
                let mut available = discrete_avail;
                let physical = host_ram_bytes().map(|s| s.free);
                for (rank, core) in self.ranks.iter().zip(cores.iter()) {
                    if rank.integrated
                        || core
                            .execution
                            .as_ref()
                            .is_none_or(|e| e.async_transfers.is_empty())
                    {
                        continue;
                    }
                    let non_local = rank.wddm_adapter
                        .get_or_init(|| super::wddm::Adapter::open(rank.device))
                        .as_ref()
                        .and_then(|adapter| adapter.non_local_memory());
                    if options.pool_ram_limit.is_none() {
                        available = wddm_host_budget(available, discrete_future, non_local);
                    }
                    let mib = |v: Option<u64>| {
                        v.map_or_else(|| "unavailable".into(), |b| format!("{} MiB", b >> 20))
                    };
                    if !probe { eprintln!(
                        "GPU {} pinned host memory: physical available {}, WDDM non-local budget {}, process usage {}",
                        rank.device,
                        mib(physical),
                        mib(non_local.map(|b| b.0)),
                        mib(non_local.map(|b| b.1))
                    ); }
                }
                available
            };
            let mut caps = Vec::with_capacity(cores.len());
            for (idx, ((avail, rank), core)) in available
                .iter_mut()
                .zip(&self.ranks)
                .zip(cores.iter())
                .enumerate()
            {
                let (ram_avail, ram_total, local_ranks) = if rank.integrated {
                    (
                        avail.saturating_sub(
                            min_kv_reserve[idx].saturating_add(min_pool_reserve[idx]),
                        ),
                        total_host_ram,
                        1,
                    )
                } else {
                    (discrete_avail, discrete_total, discrete_ranks)
                };
                let planned = async_transfer_device_reserve(
                    core,
                    ram_avail,
                    ram_total,
                    local_ranks,
                    options.pool_ram_limit,
                    rank.integrated,
                );
                *avail = avail.saturating_sub(planned.device_reserve);
                async_transfer_host_total =
                    async_transfer_host_total.saturating_add(planned.host_reserve);
                caps.push(planned.host_cap);
            }
            caps
        } else {
            vec![0; cores.len()]
        };
        let capture_layout = capture
            .then(|| flare_selene::Layout::new(&geometry))
            .transpose()?;
        let capture_cost = |is_integrated: bool, pages, host_free| {
            let Some(layout) = &capture_layout else {
                return Some(0);
            };
            let shared = if is_integrated { integrated } else { 0 };
            capture_growth(
                layout,
                capture_chain_pages(pages, max_sequence_pages),
                tier_host,
                host_free,
                shared,
            )
        };
        let capture_host_free = |integrated_pools| {
            if capture {
                host_budget_for(
                    host_future
                        .saturating_add(pool_host_charge)
                        .saturating_add(async_transfer_host_total)
                        .saturating_add(integrated_pools),
                )
            } else {
                Ok(0)
            }
        };
        // Size, agree cluster-wide, and map any `Capacity::DEVICE_POOL` allocations before
        // choosing the final KV page count. Reserve the KV target across local ranks and
        // preserve the mandatory footprint of every pool.
        let mut agreed_pools = Vec::new();
        let mut device_pool_integrated_bytes = 0u64;
        if !device_pool_names.is_empty() {
            let mut per_pool_bounds: Vec<(u64, Vec<(u64, u64)>)> =
                Vec::with_capacity(device_pool_names.len());
            for pool_name in &device_pool_names {
                let mut pool_align = 0u64;
                let mut bounds = Vec::with_capacity(cores.len());
                for core in cores.iter() {
                    let alloc = core
                        .allocations
                        .iter()
                        .find(|a| a.name == *pool_name)
                        .ok_or_else(|| invalid("rank lacks matching device pool allocation"))?;
                    let sizing = alloc.sizing.as_ref().unwrap();
                    let align = alloc.alignment as u64;
                    if pool_align == 0 {
                        pool_align = align;
                    } else if pool_align != align {
                        return Err(invalid(
                            "ranks disagree on device pool allocation alignment",
                        ));
                    }
                    let (min_pool, max_pool) = crate::core::schema::sizing_bounds_bytes(
                        sizing.unit_bytes,
                        sizing.minimum,
                        sizing.maximum,
                        align,
                    )
                    .ok_or_else(|| invalid("device pool extent overflow"))?;
                    bounds.push((min_pool, max_pool));
                }
                per_pool_bounds.push((pool_align, bounds));
            }
            let preferred_reserve = if let Some(tokens) = preferred_tokens {
                let budgets: Vec<_> = available
                    .iter()
                    .zip(&min_pool_reserve)
                    .map(|(avail, pools)| avail.saturating_sub(*pools))
                    .collect();
                let integrated_min = self
                    .ranks
                    .iter()
                    .zip(&min_pool_reserve)
                    .filter(|(rank, _)| rank.integrated)
                    .fold(0u64, |total, (_, &bytes)| total.saturating_add(bytes));
                let host_free = capture_host_free(integrated_min)?;
                let logical_page_tokens = contract.cache.page_tokens as u64;
                let maximum = tokens
                    .div_ceil(logical_page_tokens)
                    .min(ceiling.map_or(u64::MAX, |limit| limit.maximum))
                    .max(minimum_pages);
                // Keep the normal mandatory-footprint error when even the pool minima cannot fit.
                if budgets
                    .iter()
                    .zip(&min_kv_reserve)
                    .all(|(avail, min)| avail >= min)
                {
                    preferred_kv_reserve_with_transfer_rows(
                        cores,
                        &budgets,
                        active as u64,
                        width,
                        page_tokens,
                        PageLimit {
                            minimum: minimum_pages,
                            maximum,
                        },
                        dedicated_transfer_rows,
                        |rank, pages| capture_cost(self.ranks[rank].integrated, pages, host_free),
                    )?
                } else {
                    min_kv_reserve.clone()
                }
            } else {
                min_kv_reserve.clone()
            };
            let mut remaining_for_pools = available.clone();
            let mut local_pools = Vec::with_capacity(device_pool_names.len());
            let mut pool_alignments = Vec::with_capacity(device_pool_names.len());
            let mut pool_minimums = Vec::with_capacity(device_pool_names.len());
            for (pool_idx, (pool_name, (pool_align, bounds))) in
                device_pool_names.iter().zip(&per_pool_bounds).enumerate()
            {
                let mut local_min = u64::MAX;
                let mut pool_min_bytes = 0u64;
                for (idx, &(min_pool, max_pool)) in bounds.iter().enumerate() {
                    let later_min_pools: u64 = per_pool_bounds[pool_idx + 1..]
                        .iter()
                        .try_fold(0u64, |acc, (_, later)| {
                            acc.checked_add(later[idx].0)
                                .ok_or_else(|| invalid("minimum device pool footprint overflow"))
                        })?;
                    pool_min_bytes = pool_min_bytes.max(min_pool);
                    let chosen = match size_device_pool_step(
                        remaining_for_pools[idx],
                        min_kv_reserve[idx],
                        preferred_reserve[idx],
                        later_min_pools,
                        observations[idx].total,
                        min_pool,
                        max_pool,
                        *pool_align,
                        options.pool_vram_limit,
                    ) {
                        Ok(chosen) => chosen,
                        Err(_) if can_decline_locally => {
                            return Ok(CacheSizing::CandidateFits(false));
                        }
                        Err(chosen) => {
                            return Err(invalid(format!(
                                "device pool {pool_name} requires at least {} MiB, but only {} MiB are available",
                                min_pool >> 20,
                                chosen >> 20,
                            )));
                        }
                    };
                    local_min = local_min.min(chosen);
                }
                if local_min == u64::MAX {
                    local_min = 0;
                }
                for rem in &mut remaining_for_pools {
                    *rem = rem.saturating_sub(local_min);
                }
                local_pools.push(local_min);
                pool_alignments.push(*pool_align);
                pool_minimums.push(pool_min_bytes);
            }
            agreed_pools = if probe {
                local_pools.clone()
            } else {
                agree.device_pools(&local_pools)?
            };
            validate_agreed_device_pools(
                &agreed_pools,
                &local_pools,
                &pool_minimums,
                &pool_alignments,
            )?;
            let per_rank = agreed_pools
                .iter()
                .try_fold(0u64, |total, &pool| total.checked_add(pool))
                .ok_or_else(|| invalid("agreed device pool footprint overflow"))?;
            for (budget, rank) in available.iter_mut().zip(&self.ranks) {
                *budget = budget.saturating_sub(per_rank);
                if rank.integrated {
                    device_pool_integrated_bytes =
                        device_pool_integrated_bytes.saturating_add(per_rank);
                }
            }
        }
        let host_growth = capture_host_free(device_pool_integrated_bytes)?;
        // Re-check dedicated transfer-row feasibility (both GPU VRAM and cgroup-clamped host RAM
        // after async-transfer and device-pool reservations) so a borderline budget falls back
        // cleanly to VMM-aliased snapshots before mapping cache allocations.
        let snapshot_host_avail_post_reserve = available_host_ram_bytes().map(|avail| {
            avail.saturating_sub(
                host_future
                    .saturating_add(pool_host_charge)
                    .saturating_add(async_transfer_host_total)
                    .saturating_add(pending_engram_weight_bytes),
            )
        });
        let dedicated_plan = dedicated_plan.filter(|plan| {
            let check_pages = if automatic {
                target_pages.max(minimum_pages)
            } else {
                minimum_pages
            };
            let Some(phys_rows) = execution_rows.checked_add(plan.transfer_rows) else {
                return false;
            };
            let row_bytes_ok = u32::try_from(execution_rows)
                .ok()
                .zip(u64::try_from(parallelism.world_size()).ok())
                .zip(snapshot_host_avail_post_reserve)
                .is_some_and(|((exec_u32, world_size), host_avail)| {
                    crate::execution::host_snapshot_overflow::host_snapshot_target_rows(
                        active,
                        exec_u32,
                        plan.row_bytes,
                        world_size,
                        host_avail,
                    )
                    .is_some()
                });
            if !row_bytes_ok {
                return false;
            }
            cores
                .iter()
                .zip(&available)
                .enumerate()
                .all(|(idx, (core, &budget))| {
                    row_backing_bytes(core, phys_rows)
                        .ok()
                        .and_then(|row_bytes| row_bytes.checked_add(bytes(core, 1, check_pages).ok()?))
                        .and_then(|used| {
                            used.checked_add(capture_cost(
                                self.ranks[idx].integrated,
                                check_pages,
                                host_growth,
                            )?)
                        })
                        .is_some_and(|need| need <= budget)
                })
        });
        let dedicated_transfer_rows = dedicated_plan.map(|plan| plan.transfer_rows);
        let physical_fixed_rows = execution_rows + dedicated_transfer_rows.unwrap_or(0);
        if automatic {
            // Multi-host proposals can shrink through agreement. A local rank checks the
            // mandatory floor first. Single-host probes can check the shared target directly.
            let pages = if probe && self.cluster().is_some() {
                minimum_pages
            } else {
                target_pages.max(minimum_pages)
            };
            let mut fits = true;
            for (idx, (core, &budget)) in cores.iter().zip(&available).enumerate() {
                let required = row_backing_bytes(core, physical_fixed_rows)?
                    .checked_add(bytes(core, 1, pages)?)
                    .and_then(|used| {
                        used.checked_add(capture_cost(
                            self.ranks[idx].integrated,
                            pages,
                            host_growth,
                        )?)
                    });
                fits &= required.is_some_and(|used| used <= budget);
            }
            if probe {
                return Ok(CacheSizing::CandidateFits(fits));
            }
            if let Some(cluster) = self.cluster() {
                fits = agree.all_ranks_accept(fits, cluster.world)?;
            }
            if !fits {
                return Ok(CacheSizing::CandidateFits(false));
            }
        }
        for (pool_name, agreed_bytes) in device_pool_names.iter().zip(agreed_pools) {
            let mapped = usize::try_from(agreed_bytes)
                .map_err(|_| invalid("device pool size exceeds usize"))?;
            for (rank, core) in self.ranks.iter_mut().zip(cores.iter_mut()) {
                let alloc = core
                    .allocations
                    .iter_mut()
                    .find(|a| a.name == *pool_name)
                    .unwrap();
                alloc.nbytes = mapped;
                unsafe {
                    rank.map_device_pool(alloc, mapped)?;
                }
                if let Some(exec) = core.execution.as_mut() {
                    for buf in &mut exec.buffers {
                        if buf
                            .reference
                            .as_ref()
                            .is_some_and(|r| r.allocation == *pool_name && r.offset == 0)
                        {
                            resize_device_pool_buffer(buf, agreed_bytes);
                        }
                    }
                }
            }
        }
        let (local_rows, local_pages, _) = capacities_with_transfer_rows(
            cores,
            &available,
            active as u64,
            width,
            page_tokens,
            ceiling,
            dedicated_transfer_rows,
            |rank, pages| capture_cost(self.ranks[rank].integrated, pages, host_growth),
        )?;
        // Fewer pages only shrink KV, and fewer rows only the snapshot slots aliased into it, so
        // the smallest capacity any rank can back fits every rank. Snapshot rows need no
        // dedicated backing; the alias layout below rejects rows the agreed pages cannot back.
        let (rows, pages) = agree.caches((local_rows, local_pages))?;
        let limiting = if ceiling.is_some_and(|limit| pages == limit.maximum) {
            match options.kv_cache_limit {
                KvCacheLimit::Tokens(_) => "token limit".into(),
                mode => mode.to_string(),
            }
        } else if pages == extent {
            "prepared extent".into()
        } else {
            "memory".into()
        };
        let gib = |values: &[u64]| {
            let format = |n: u64| format!("{:.2}", n as f64 / (1u64 << 30) as f64);
            let low = format(*values.iter().min().unwrap());
            let high = format(*values.iter().max().unwrap());
            if low == high {
                low
            } else {
                format!("{low}–{high}")
            }
        };
        let mut summary = format!(
            "per GPU: {} GiB loaded · {} GiB cache budget",
            gib(&loaded_bytes),
            gib(&available),
        );
        match options
            .memory_limit
            .unwrap_or(MemoryLimit::Reserve(reserve - HEADROOM_BYTES))
        {
            MemoryLimit::Reserve(0) => {}
            MemoryLimit::Reserve(bytes) => {
                summary.push_str(&format!(" · reserve {}", MemoryLimit::Bytes(bytes)));
            }
            MemoryLimit::Bytes(bytes) => {
                summary.push_str(&format!(" · limit {}", MemoryLimit::Bytes(bytes)));
            }
            MemoryLimit::Fraction(fraction) => {
                summary.push_str(&format!(" · limit {}% of GPU memory", fraction * 100.0));
            }
        }
        match options.kv_cache_limit {
            KvCacheLimit::Memory => {}
            KvCacheLimit::Tokens(tokens) => {
                summary.push_str(&format!(" · KV target {tokens} tokens"))
            }
            KvCacheLimit::Context => summary.push_str(" · KV capped at 1 context"),
            KvCacheLimit::Concurrency => {
                summary.push_str(&format!(" · KV capped at {active} contexts"));
            }
        }
        let execution = 1 + active as u64 * width;
        if rows > local_rows || pages > local_pages || rows < execution {
            return Err(invalid(
                "ranks agreed on a cache capacity this rank cannot back",
            ));
        }
        let planned_offload_host = if capture {
            let layout = capture_layout.as_ref().unwrap();
            let chain_bytes = capture_chain_pages(pages, max_sequence_pages)
                .saturating_add(layout.row_slots() as u64)
                .saturating_mul(layout.page_record_bytes);
            Some(tier_host.max(chain_bytes))
        } else if cfg.enabled() {
            Some(tier_host.saturating_sub(cfg.memory_bytes.unwrap_or(0)))
        } else {
            None
        };
        let snapshot_label = if dedicated_transfer_rows.is_some() {
            "dedicated transfer rows"
        } else {
            "shared snapshot slots"
        };
        summary.push_str(&format!(
            " · {pages} KV pages · {} {snapshot_label}",
            rows - execution
        ));
        #[cfg(target_os = "linux")]
        let meminfo_warning = if self.ranks.iter().any(|rank| rank.integrated) {
            LinuxMemInfo::read().and_then(|info| {
                append_integrated_meminfo(&mut summary, info, limiting == "memory")
            })
        } else {
            None
        };
        progress.phase("Plan cache", None).finish(summary);
        #[cfg(target_os = "linux")]
        if let Some(warning) = meminfo_warning {
            eprintln!("{warning}");
        }
        let capacity_publication = unsafe {
            self.allocate_cache_capacity(
                cores,
                progress,
                &contract,
                codec_layout,
                cfg.compression,
                rows,
                pages,
                execution,
                dedicated_transfer_rows.is_some(),
                &limiting,
            )?
        };
        Ok(CacheSizing::Allocated(PlannedHostBudgets {
            offload_host: planned_offload_host,
            max_sequence_pages,
            async_transfer_host_caps,
            capacity_publication,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn allocate_cache_capacity(
        &mut self,
        cores: &mut [Core],
        progress: &StartupProgress,
        contract: &crate::model::PreparedContract,
        codec_layout: Option<&CodecLayout>,
        compression: crate::offload::KvCompression,
        rows: u64,
        pages: u64,
        execution: u64,
        dedicated_transfer_rows: bool,
        limiting: &str,
    ) -> Result<PendingCapacityPublication> {
        let snapshots = rows - execution;
        let fixed_rows = if dedicated_transfer_rows {
            rows
        } else {
            execution
        };
        // Scheduler page ids count the model contract's tokens per page, which
        // exceeds the physical page when pages are sharded across ranks.
        let logical_page_tokens = contract.cache.page_tokens as u64;
        let mut geometry = cores
            .iter()
            .map(|core| cache_geometry(core, logical_page_tokens, rows, pages, codec_layout))
            .collect::<Result<Vec<_>>>()?;
        for g in &mut geometry {
            g.placement = compression;
        }
        let mut layouts = cores
            .iter()
            .zip(&geometry)
            .map(|(core, geometry)| {
                let alignment = |name: &str| {
                    core.allocations
                        .iter()
                        .find(|a| a.name == name)
                        .unwrap()
                        .alignment as u64
                };
                super::cache_memory::Layout::new(
                    geometry,
                    fixed_rows,
                    &geometry
                        .planes
                        .iter()
                        .map(|p| alignment(&p.name))
                        .collect::<Vec<_>>(),
                    alignment(&geometry.row.name),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let (original, planned) = super::cache_memory::compact_cache_layouts(
            &self.ranks,
            &geometry,
            &mut layouts,
            fixed_rows,
            super::cache_memory::local_handle_limit(std::env::consts::OS, self.cluster().is_some()),
        )?;
        if original != planned {
            progress.phase("Place cache backing", None).finish(format!(
                "{original} → {planned} estimated VMM handles across {} local GPUs",
                self.ranks.len(),
            ));
        }
        let aliases = if dedicated_transfer_rows {
            debug_assert!(layouts.iter().all(|layout| layout.aliases.is_empty()));
            vec![0..0; snapshots as usize]
        } else {
            let mut aliases = vec![u32::MAX..0; snapshots as usize];
            for layout in &layouts {
                for (union, range) in aliases.iter_mut().zip(&layout.aliases) {
                    if !range.is_empty() {
                        union.start = union.start.min(range.start);
                        union.end = union.end.max(range.end);
                    }
                }
            }
            for range in &mut aliases {
                if range.start >= range.end {
                    *range = 0..0;
                }
            }
            aliases
        };
        for geometry in &mut geometry {
            geometry.snapshot_pages = aliases.clone();
        }
        let mut gpu_bytes = 0;
        for core in cores.iter_mut() {
            gpu_bytes += row_backing_bytes(core, fixed_rows)? + bytes(core, 1, pages)?;
            for allocation in &mut core.allocations {
                if let Some(sizing) = allocation.sizing.as_ref() {
                    if sizing.capacity == 2 {
                        continue;
                    }
                    let units = if sizing.capacity == 0 { rows } else { pages };
                    allocation.nbytes =
                        (units * sizing.unit_bytes).div_ceil(allocation.alignment as u64) as usize
                            * allocation.alignment;
                }
            }
            for buffer in &mut core.execution.as_mut().unwrap().buffers {
                let Some(reference) = &buffer.reference else {
                    continue;
                };
                let allocation = core
                    .allocations
                    .iter()
                    .find(|a| a.name == reference.allocation)
                    .unwrap();
                if buffer.name == "state_pool" {
                    buffer.shape[0] = rows;
                    buffer.nbytes = rows * buffer.shape[1];
                } else if contract.cache.regions.iter().any(|r| {
                    r.storage.buffer == buffer.name
                        && matches!(
                            r.kind,
                            crate::model::contract::HistoryKind::PagedKeyValue
                                | crate::model::contract::HistoryKind::PagedLatent
                        )
                }) {
                    let unit = buffer.nbytes / buffer.shape[0];
                    if reference.offset != 0
                        || pages
                            .checked_mul(unit)
                            .is_none_or(|end| end > allocation.nbytes as u64)
                    {
                        return Err(invalid("paged history view exceeds physical cache backing"));
                    }
                    buffer.shape[0] = pages;
                    buffer.nbytes = pages * unit;
                }
            }
        }
        let phase = progress.phase("Allocate cache", Some(gpu_bytes));
        for (((rank, core), geometry), layout) in self
            .ranks
            .iter_mut()
            .zip(cores.iter())
            .zip(&geometry)
            .zip(&layouts)
        {
            unsafe {
                rank.allocate_shared_cache(core, geometry, layout)?;
            }
        }
        // Record cache geometry and resolve each rank's `memory_capacity` target;
        // the 16-byte `[rows, pages]` upload runs in `publish_cache_capacities` after
        // payload readers have joined and relocations have completed.
        let mut capacity_targets = Vec::with_capacity(self.ranks.len());
        for ((rank, core), geometry) in self.ranks.iter_mut().zip(cores.iter_mut()).zip(geometry) {
            rank.cache = Some(geometry);
            let binding = core
                .execution
                .as_ref()
                .unwrap()
                .buffers
                .iter()
                .find(|b| b.name == "memory_capacity")
                .filter(|b| b.dtype == "int64" && b.shape == [2] && b.nbytes == 16)
                .ok_or_else(|| invalid("model lacks runtime memory capacity binding"))?;
            let reference = binding
                .reference
                .as_ref()
                .ok_or_else(|| invalid("memory capacity lacks a storage reference"))?;
            let address = rank.allocations[&reference.allocation].address + reference.offset;
            capacity_targets.push(address);
            rank.execution = core.execution.clone();
        }
        for core in cores {
            for allocation in &mut core.allocations {
                allocation.sizing = None;
            }
        }
        self.server_config["state_rows"] = (rows - 1).into();
        self.server_config["snapshots"] = snapshots.into();
        self.server_config["pages"] = pages.into();
        let snapshot_label = if dedicated_transfer_rows {
            "dedicated transfer rows"
        } else {
            "shared snapshot slots"
        };
        phase.finish(format!(
            "{:.1} GiB · {} KV tokens · {snapshots} {snapshot_label} · limited by {limiting}",
            gpu_bytes as f64 / (1u64 << 30) as f64,
            pages * logical_page_tokens,
        ));
        Ok(PendingCapacityPublication {
            targets: capacity_targets,
            values: [rows, pages],
        })
    }

    /// Publish negotiated `[rows, pages]` capacities into every rank's `memory_capacity`
    /// binding after all payload readers have joined and payload relocations have completed.
    pub(super) unsafe fn publish_cache_capacities(
        &self,
        publication: &PendingCapacityPublication,
    ) -> Result<()> {
        for (rank, &address) in self.ranks.iter().zip(&publication.targets) {
            unsafe {
                rank.driver.check(
                    "cuCtxSetCurrent",
                    (rank.driver.context_set)(rank.context),
                )?;
                rank.driver.check(
                    "cuMemcpyHtoD_v2",
                    (rank.driver.upload)(address, publication.values.as_ptr().cast(), 16),
                )?;
            }
        }
        Ok(())
    }
}

/// Codec fields name execution buffers. Each rank binds those views to its own allocations.
fn codec_fields(core: &Core, layout: &CodecLayout) -> Option<Vec<CodecField>> {
    if layout.revision != 1 {
        return None;
    }
    let buffers: HashMap<_, _> = core
        .execution
        .as_ref()?
        .buffers
        .iter()
        .map(|buffer| (buffer.name.as_str(), buffer))
        .collect();
    let units: HashMap<_, _> = core
        .allocations
        .iter()
        .filter_map(|a| Some((a.name.as_str(), a.sizing.as_ref()?.unit_bytes)))
        .collect();
    layout
        .fields
        .iter()
        .map(|field| {
            let view = buffers.get(field.buffer.as_str())?;
            let reference = view.reference.as_ref()?;
            let offset = reference.offset.checked_add(field.offset)?;
            let unit = *units.get(reference.allocation.as_str())?;
            if field.offset.checked_add(field.length)? > view.nbytes
                || offset.checked_add(field.length)? > unit
            {
                return None;
            }
            Some(CodecField {
                buffer: reference.allocation.clone(),
                offset,
                length: field.length,
                encoding: field.encoding,
            })
        })
        .collect()
}

/// Update an execution buffer view whose backing allocation is a runtime-sized `DEVICE_POOL`
/// to match the agreed physical byte count while preserving trailing row dimensions.
fn resize_device_pool_buffer(buf: &mut super::protobuf::wire::Buffer, agreed_bytes: u64) {
    let elem_bytes = match buf.dtype.as_str() {
        "uint8" | "int8" | "bool" | "float8_e4m3fn" | "float8_e5m2" => 1u64,
        "float16" | "bfloat16" | "int16" | "uint16" => 2u64,
        "float32" | "int32" | "uint32" => 4u64,
        "float64" | "int64" | "uint64" => 8u64,
        _ => 1u64,
    };
    let row_elems = buf.shape.get(1..).map_or(1u64, |tail| {
        tail.iter().copied().fold(1u64, u64::saturating_mul)
    });
    let row_bytes = row_elems.saturating_mul(elem_bytes).max(1);
    let units = agreed_bytes / row_bytes;
    buf.nbytes = units.saturating_mul(row_bytes);
    if !buf.shape.is_empty() {
        buf.shape[0] = units;
    }
}

/// The row plane and page planes of one rank in name order, read before
/// the sizing records are consumed. Peer allocations never carry sizing.
pub(super) fn cache_geometry(
    core: &Core,
    page_tokens: u64,
    rows: u64,
    pages: u64,
    layout: Option<&CodecLayout>,
) -> Result<CacheGeometry> {
    let mut row = None;
    let mut planes = Vec::new();
    for allocation in &core.allocations {
        let Some(sizing) = allocation.sizing.as_ref() else {
            continue;
        };
        let plane = Plane {
            name: allocation.name.clone(),
            address: allocation
                .address
                .ok_or_else(|| invalid("runtime-sized allocation lacks an address"))?,
            unit_bytes: sizing.unit_bytes,
        };
        if sizing.capacity == 0 {
            if row.replace(plane).is_some() {
                return Err(invalid(
                    "rank declares more than one continuation-row allocation",
                ));
            }
        } else if sizing.capacity == 1 {
            planes.push(plane);
        }
    }
    planes.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    let codec_fields = match layout {
        Some(l) => codec_fields(core, l).ok_or_else(|| {
            invalid("core codec layout does not match its execution buffer views")
        })?,
        None => Vec::new(),
    };
    let geometry = CacheGeometry {
        placement: Default::default(),
        codec_fields,
        snapshot_pages: Vec::new(),
        page_tokens,
        page_capacity: pages,
        row_capacity: rows,
        row: row.ok_or_else(|| invalid("rank lacks a continuation-row allocation"))?,
        planes,
    };
    geometry.validate()?;
    Ok(geometry)
}

#[cfg(test)]
mod codec_layout_tests;

#[cfg(test)]
mod tests {
    use super::super::{
        format::{Allocation, Context, Memory},
        protobuf::wire::Sizing,
    };
    use super::*;

    #[test]
    fn wddm_host_budget_respects_physical_and_non_local_headroom() {
        let gib = 1 << 30;
        assert_eq!(
            wddm_host_budget(20 * gib, gib, Some((16 * gib, 2 * gib))),
            13 * gib
        );
        assert_eq!(
            wddm_host_budget(7 * gib, gib, Some((16 * gib, 2 * gib))),
            7 * gib
        );
        assert_eq!(wddm_host_budget(20 * gib, gib, Some((gib, 2 * gib))), 0);
        assert_eq!(wddm_host_budget(20 * gib, 2 * gib, Some((gib, 0))), 0);
        assert_eq!(wddm_host_budget(20 * gib, gib, None), 20 * gib);
    }

    #[test]
    fn integrated_memory_includes_reclaimable_ram_but_not_swap() {
        let info = "MemFree: 1024 kB\nMemAvailable: 8388608 kB\nSwapFree: 16777216 kB\n";
        assert_eq!(shared_available(info, 16 << 30).unwrap(), 8 << 30);
        assert_eq!(shared_available(info, 4 << 30).unwrap(), 4 << 30);
        for invalid in [
            "MemFree: 1024 kB\nSwapFree: 16777216 kB\n",
            "MemAvailable: -1 kB",
            "MemAvailable: 1024 MB",
            "MemAvailable: 18446744073709551615 kB",
        ] {
            assert!(shared_available(invalid, usize::MAX).is_err());
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_commit_adds_each_page_file_growth() {
        let entry = |next, total, maximum| PageFile {
            next_entry_offset: next,
            total_size: total,
            total_in_use: 0,
            peak_usage: 0,
            name: unsafe { std::mem::zeroed() },
            minimum_size: 0,
            maximum_size: maximum,
        };
        // Names follow each entry, so the second entry starts beyond the first one's size.
        let mut entries = vec![0u8; 64 + size_of::<PageFile>()];
        unsafe {
            entries.as_mut_ptr().cast::<PageFile>().write_unaligned(entry(64, 100, 300));
            entries.as_mut_ptr().add(64).cast::<PageFile>().write_unaligned(entry(0, 50, 80));
        }
        assert_eq!(page_file_growth(&entries, 4096), (200 + 30) * 4096);
        // A page file larger than its maximum contributes no growth, and the walk stops
        // at the returned length.
        unsafe {
            entries.as_mut_ptr().add(64).cast::<PageFile>().write_unaligned(entry(0, 90, 80));
        }
        assert_eq!(page_file_growth(&entries, 4096), 200 * 4096);
        assert_eq!(page_file_growth(&entries[..64], 4096), 200 * 4096);
        assert_eq!(page_file_growth(&[], 4096), 0);
        assert!(commit_available().unwrap() > 0);
    }

    #[test]
    fn serving_headroom_preserves_the_user_reserve() {
        assert_eq!(headroom(&serde_json::json!({})).unwrap(), 64 << 20);
        assert_eq!(
            headroom(&serde_json::json!({"reserve_bytes": 2u64 << 30})).unwrap(),
            (2 << 30) + (64 << 20)
        );
        for reserve in [
            serde_json::json!(-1),
            serde_json::json!(1.5),
            serde_json::json!("0"),
            serde_json::json!(null),
            serde_json::json!(u64::MAX),
        ] {
            assert!(headroom(&serde_json::json!({"reserve_bytes": reserve})).is_err());
        }
    }

    #[test]
    fn integrated_gpus_keep_host_memory_for_the_server_beyond_the_reserve() {
        let gib = 1u64 << 30;
        assert_eq!(budget(40 * gib, 120 * gib, 5 * gib, false, false), 35 * gib);
        // Two GiB for the server and a twentieth of memory for the system.
        assert_eq!(budget(40 * gib, 120 * gib, 5 * gib, true, false), 27 * gib);
        assert_eq!(budget(40 * gib, 120 * gib, 0, true, false), 32 * gib);
        assert_eq!(budget(6 * gib, 120 * gib, 0, true, false), 0);
        // Explicit memory limit drops both the host server bytes and the 5% system reserve.
        assert_eq!(budget(40 * gib, 120 * gib, 5 * gib, true, true), 35 * gib);
        // Small integrated SoCs (<= 16 GiB) scale host headroom down to 64 MiB.
        assert_eq!(
            budget(4 * gib, 8 * gib, 0, true, false),
            4 * gib - ((64 << 20) + (8 * gib) / 20)
        );
    }

    #[test]
    fn integrated_offload_host_budget_matches_small_soc_scaling_and_explicit_limits() {
        let mib = 1u64 << 20;
        let gib = 1u64 << 30;
        let orin8 = MemorySnapshot {
            free: 3 * gib,
            total: 8 * gib,
        };
        // Default uses scaled 64 MiB + total/20 reserve.
        assert_eq!(
            integrated_offload_host_budget(orin8, 4 * gib, None, 512 * mib),
            3 * gib - 512 * mib - (64 * mib + (8 * gib) / 20)
        );
        // Explicit reserve replaces implicit host/system reserve.
        assert_eq!(
            integrated_offload_host_budget(
                orin8,
                4 * gib,
                Some(MemoryLimit::Reserve(256 * mib)),
                512 * mib
            ),
            3 * gib - 256 * mib - 512 * mib
        );
        // Explicit occupied cap bounds host supply by remaining cap without implicit reserve.
        assert_eq!(
            integrated_offload_host_budget(
                orin8,
                4 * gib,
                Some(MemoryLimit::Bytes(6 * gib)),
                512 * mib
            ),
            2 * gib - 512 * mib
        );

        // Disk-only offload on integrated GPUs stays bounded at two streaming windows
        // (`intake_slots(layout, 1)`) even when an explicit `--memory-limit` unlocks
        // extra unified memory, leaving the difference for GPU KV pages, while warm+disk
        // retains concurrency-scaled intake under the same explicit/SoC budget.
        let geometry = vec![flare_selene::testing::geometry(64, &[("kv", 1 << 20)], 8 << 20)];
        let layout = flare_selene::Layout::new(&geometry).unwrap();
        let active = 16;
        let bounded =
            flare_selene::offload::intake_slots(&layout, 1) as u64 * layout.page_record_bytes;
        let full =
            flare_selene::offload::intake_slots(&layout, active) as u64 * layout.page_record_bytes;
        assert!(bounded < full);
        let inputs = crate::offload::PrepareInputs {
            max_active: active,
            input_staging: 0,
            shard: None,
            integrated: true,
            max_sequence_pages: None,
        };
        let disk_only = crate::offload::PrefixCacheOffload {
            memory_bytes: Some(0),
            disk: Some("records".into()),
            disk_limit: Some(10 * gib),
            ..Default::default()
        };
        let gb10 = MemorySnapshot {
            free: 90 * gib,
            total: 128 * gib,
        };
        let limit = Some(MemoryLimit::Bytes(100 * gib));
        let initial_disk_budget = integrated_offload_host_budget(gb10, 20 * gib, limit, 0);
        assert_eq!(initial_disk_budget, 80 * gib);
        let (disk_dev, disk_host) = disk_only
            .headroom_with_inputs_for_budget(1, &layout, inputs, None, initial_disk_budget)
            .unwrap();
        assert_eq!(disk_host, bounded);
        let kv_budget =
            limited_budget(gb10, 20 * gib, limit, HEADROOM_BYTES, true, disk_dev + disk_host)
                .unwrap();
        assert_eq!(kv_budget, 80 * gib - (disk_dev + bounded));

        let warm_bytes = 64 * mib;
        let warm_and_disk = crate::offload::PrefixCacheOffload {
            memory_bytes: Some(warm_bytes),
            ..disk_only
        };
        let orin_warm_budget = integrated_offload_host_budget(orin8, 4 * gib, None, warm_bytes);
        let (_, warm_host) = warm_and_disk
            .headroom_with_inputs_for_budget(1, &layout, inputs, None, orin_warm_budget)
            .unwrap();
        assert_eq!(warm_host, warm_bytes + bounded);
        let discrete_inputs = crate::offload::PrepareInputs {
            integrated: false,
            ..inputs
        };
        let (_, discrete_warm_host) = warm_and_disk
            .headroom_with_inputs_for_budget(1, &layout, discrete_inputs, None, orin_warm_budget)
            .unwrap();
        assert_eq!(discrete_warm_host, warm_bytes + full);
    }

    #[test]
    fn occupied_limits_include_loaded_resources_and_use_total_capacity() {
        let gib = 1u64 << 30;
        let memory = MemorySnapshot {
            free: 40 * gib,
            total: 100 * gib,
        };
        let legacy = 5 * gib + HEADROOM_BYTES;
        assert_eq!(
            limited_budget(memory, 20 * gib, None, legacy, false, 0).unwrap(),
            35 * gib - HEADROOM_BYTES
        );
        // An explicit limit replaces the default reserve without adding hidden headroom.
        assert_eq!(
            limited_budget(
                memory,
                20 * gib,
                Some(MemoryLimit::Bytes(30 * gib)),
                legacy,
                false,
                gib
            )
            .unwrap(),
            9 * gib
        );
        assert_eq!(
            limited_budget(
                memory,
                20 * gib,
                Some(MemoryLimit::Fraction(0.5)),
                legacy,
                false,
                0
            )
            .unwrap(),
            30 * gib
        );
        assert_eq!(
            limited_budget(
                memory,
                20 * gib,
                Some(MemoryLimit::Reserve(10 * gib)),
                legacy,
                false,
                0
            )
            .unwrap(),
            30 * gib
        );
        // Other processes still bound the physical supply, even when our cap is larger.
        let busy = MemorySnapshot {
            free: gib,
            ..memory
        };
        assert_eq!(
            limited_budget(
                busy,
                20 * gib,
                Some(MemoryLimit::Bytes(80 * gib)),
                legacy,
                false,
                0
            )
            .unwrap(),
            gib
        );
        assert_eq!(
            limited_budget(
                memory,
                30 * gib,
                Some(MemoryLimit::Bytes(30 * gib)),
                legacy,
                false,
                0
            )
            .unwrap(),
            0
        );
        assert!(
            limited_budget(
                memory,
                30 * gib,
                Some(MemoryLimit::Bytes(30 * gib - 1)),
                legacy,
                false,
                0
            )
            .is_err()
        );
        assert!(
            limited_budget(
                memory,
                u64::MAX,
                Some(MemoryLimit::Bytes(u64::MAX)),
                legacy,
                false,
                1
            )
            .is_err()
        );
    }

    #[test]
    fn integrated_budgets_charge_later_host_allocations_only_by_default() {
        let gib = 1u64 << 30;
        let memory = MemorySnapshot {
            free: 60 * gib,
            total: 100 * gib,
        };
        // Explicit limit uses exact loaded + future allocations without hidden reserves.
        assert_eq!(
            limited_budget(
                memory,
                20 * gib,
                Some(MemoryLimit::Bytes(40 * gib)),
                HEADROOM_BYTES,
                true,
                8 * gib
            )
            .unwrap(),
            12 * gib
        );
        // Without an explicit limit, retain default headroom, host allowance, and the 5% system share.
        assert_eq!(
            limited_budget(memory, 20 * gib, None, HEADROOM_BYTES, true, 8 * gib).unwrap(),
            45 * gib - HEADROOM_BYTES
        );
        let plentiful = MemorySnapshot {
            free: 120 * gib,
            ..memory
        };
        assert_eq!(
            limited_budget(plentiful, 0, None, HEADROOM_BYTES, true, 0).unwrap(),
            93 * gib - HEADROOM_BYTES
        );
    }

    #[test]
    fn history_limits_round_each_context_and_use_bound_page_table_offsets() {
        use crate::model::contract::{HistoryKind, PageTableView};
        let mut contract = crate::model::testing::metadata();
        contract.cache.page_tokens = 128;
        contract.cache.page_tables = vec![
            PageTableView {
                buffer: contract.graphs[0].inputs[0].buffer.clone(),
                page_offset: 2,
            },
            PageTableView {
                buffer: "unused-draft-table".into(),
                page_offset: 999,
            },
        ];
        // Cache storage semantics do not select a different sizing policy.
        for kind in [
            HistoryKind::PagedKeyValue,
            HistoryKind::PagedLatent,
            HistoryKind::SlidingWindow,
            HistoryKind::RecurrentState,
        ] {
            for region in &mut contract.cache.regions {
                region.kind = kind;
            }
            assert_eq!(
                page_ceiling(KvCacheLimit::Memory, 1025, 3, &contract).unwrap(),
                None
            );
            assert_eq!(
                page_ceiling(KvCacheLimit::Context, 1025, 3, &contract).unwrap(),
                Some(PageLimit {
                    minimum: 9,
                    maximum: 15
                })
            );
            assert_eq!(
                page_ceiling(KvCacheLimit::Concurrency, 1025, 3, &contract).unwrap(),
                Some(PageLimit {
                    minimum: 9,
                    maximum: 33
                })
            );
        }
        let mut overflow = contract.clone();
        overflow.cache.page_tokens = 1;
        assert!(page_ceiling(KvCacheLimit::Concurrency, u64::MAX, 64, &overflow).is_err());
        assert!(page_ceiling(KvCacheLimit::Context, 0, 3, &contract).is_err());
        assert!(page_ceiling(KvCacheLimit::Context, 1, 64, &contract).is_err());
    }

    fn core(row_bytes: u64, page_bytes: u64, maximum_pages: u64) -> Core {
        Core {
            resources: std::collections::HashMap::new(),
            events: vec![],
            architecture: [12, 0],
            modules: vec![],
            functions: vec![],
            graphs: vec![],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            strided_initializers: vec![],
            external_extents: vec![],
            allocations: [
                ("state", 0, row_bytes, 4096),
                ("kv", 1, page_bytes, maximum_pages),
            ]
            .into_iter()
            .map(|(name, capacity, unit_bytes, maximum)| Allocation {
                name: name.into(),
                nbytes: 0,
                alignment: 65536,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                address: Some(0x200000000000),
                memory: Memory::Device,
                sizing: Some(Sizing {
                    capacity,
                    unit_bytes,
                    minimum: 0,
                    maximum,
                }),
            })
            .collect(),
        }
    }

    #[test]
    fn numeric_kv_counts_whole_logical_pages_across_requests_and_draft_storage() {
        let limit = |tokens: &str| page_ceiling_for_draft(tokens.parse().unwrap(), 4096, 3, 64, 2);
        assert_eq!(
            limit("262145").unwrap(),
            Some(PageLimit {
                minimum: 9,
                maximum: 4096
            })
        );
        assert_eq!(
            limit("576").unwrap(),
            Some(PageLimit {
                minimum: 9,
                maximum: 9
            })
        );
        assert!(limit("575").is_err());
    }

    #[test]
    fn prefix_pool_capture_shortfall_is_a_capacity_error_before_registration() {
        let cfg = crate::offload::PrefixCacheOffload {
            pool: Some(crate::offload::PoolOptions { address: "127.0.0.1:9001".into(), ca: None }),
            ..Default::default()
        };
        let geometry = [flare_selene::testing::geometry(64, &[("kv", 4096)], 4096)];
        let layout = flare_selene::Layout::new(&geometry).unwrap();
        let pages = 128;
        let required = (pages + layout.row_slots() as u64) * layout.page_record_bytes;
        let plan = |budget| plan_prefix_cache_overhead(
            &cfg, &geometry, 1, false, 2, 0, 0, None, true, NonZeroU64::new(pages), pages, |_| Ok(budget),
        );
        assert!(matches!(plan(required - 1), Err(crate::Error::Execution(crate::ExecutionError::Capacity(_)))));
        assert!(plan(required).is_ok());
    }

    #[test]
    fn dp_ep_shared_prefix_cache_overhead_uses_single_rank_layout_and_portable_headroom() {
        let geometry = vec![flare_selene::testing::geometry(64, &[("kv", 32 << 20)], 8 << 20); 4];
        let mem_only = crate::offload::PrefixCacheOffload {
            memory_bytes: Some(128 << 30),
            ..Default::default()
        };
        let tp_plan = plan_prefix_cache_overhead(
            &mem_only,
            &geometry,
            4,
            false,
            64,
            0,
            0,
            None,
            false,
            NonZeroU64::new(2048),
            2048,
            |_| Ok(256 << 30),
        )
        .unwrap();
        let dp_ep_plan = plan_prefix_cache_overhead(
            &mem_only,
            &geometry,
            4,
            true,
            64,
            0,
            0,
            None,
            false,
            NonZeroU64::new(2048),
            2048,
            |_| Ok(256 << 30),
        )
        .unwrap();
        // Memory-only TP splits the 128 GiB slab across 4 ranks (32 GiB / 512 = 64 MiB/GPU),
        // whereas shared DP-EP registers one portable 128 GiB pool across all 4 GPUs
        // (128 GiB / 512 = 256 MiB/GPU).
        assert!(
            dp_ep_plan.device_bytes > tp_plan.device_bytes + (128 << 20),
            "expected portable shared DP-EP page-table headroom > split TP headroom: dp_ep={} tp={}",
            dp_ep_plan.device_bytes,
            tp_plan.device_bytes,
        );

        let with_disk = crate::offload::PrefixCacheOffload {
            memory_bytes: Some(16 << 30),
            disk: Some(std::path::PathBuf::from("/tmp/dp-ep-disk-plan")),
            disk_limit: Some(128 << 30),
            ..Default::default()
        };
        let tp_disk = plan_prefix_cache_overhead(
            &with_disk,
            &geometry,
            4,
            false,
            64,
            0,
            0,
            None,
            false,
            NonZeroU64::new(2048),
            2048,
            |_| Ok(256 << 30),
        )
        .unwrap();
        let dp_ep_disk = plan_prefix_cache_overhead(
            &with_disk,
            &geometry,
            4,
            true,
            64,
            0,
            0,
            None,
            false,
            NonZeroU64::new(2048),
            2048,
            |_| Ok(256 << 30),
        )
        .unwrap();
        let single_rank_disk = plan_prefix_cache_overhead(
            &with_disk,
            &geometry[..1],
            1,
            false,
            64,
            0,
            0,
            None,
            false,
            NonZeroU64::new(2048),
            2048,
            |_| Ok(256 << 30),
        )
        .unwrap();
        // With disk enabled, shared DP-EP sizes intake slots against the 1-rank record layout
        // scaled by fleet concurrency (`rank_count * active`), which exceeds a single-rank store's
        // intake while remaining strictly below a 4-rank TP record layout's intake.
        assert!(
            dp_ep_disk.tier_host > single_rank_disk.tier_host,
            "expected shared DP-EP fleet disk intake > single-rank intake: dp_ep={} single={}",
            dp_ep_disk.tier_host,
            single_rank_disk.tier_host,
        );
        assert!(
            dp_ep_disk.tier_host < tp_disk.tier_host,
            "expected shared DP-EP 1-rank fleet disk intake < 4-rank TP intake: dp_ep={} tp={}",
            dp_ep_disk.tier_host,
            tp_disk.tier_host,
        );
    }

    #[test]
    fn full_expert_residency_preserves_the_memory_mode_cache_allocation() {
        let mib = 1 << 20;
        let cores = [core(mib, mib, 8192)];
        let options = LoadOptions::default();
        let width = 64;
        let minimum = minimum_kv_pages(1, width, None).unwrap();
        let execution = row_backing_bytes(&cores[0], 2).unwrap();
        let pool_min = 216 * mib;
        let pool_max = 1024 * mib;
        let target = PageLimit {
            minimum,
            maximum: preferred_kv_tokens(&options, true).unwrap() / width,
        };
        let budget = execution + pool_max + (target.maximum + 128) * mib;
        let reserve = preferred_kv_reserve(
            &cores, &[budget - pool_min], 1, 1, width, target, |_, _| Some(0),
        ).unwrap()[0];
        let minimum_bytes = execution + minimum * mib;
        let pool = |preferred| size_device_pool_step(
            budget, minimum_bytes, preferred, 0, budget, pool_min, pool_max, mib, None,
        ).unwrap();
        assert_eq!(pool(minimum_bytes), pool_max);
        assert_eq!(pool(reserve), pool_max);
        let (_, pages, _) = capacities(
            &cores, &[budget - pool(reserve)], 1, 1, width, None, |_, _| Some(0),
        ).unwrap();
        assert_eq!(pages, target.maximum + 128);
        assert_eq!(preferred_kv_tokens(&options, false), None);
        let fixed_pool = LoadOptions { pool_vram_limit: Some("1G".parse().unwrap()), ..options };
        assert_eq!(preferred_kv_tokens(&fixed_pool, true), None);
    }

    #[test]
    fn optional_pool_growth_yields_to_attainable_kv_target() {
        let mib = 1 << 20;
        let cores = [core(mib, mib, 4096)];
        let execution = row_backing_bytes(&cores[0], 2).unwrap();
        let pool_min = 216 * mib;
        let minimum_kv = execution + mib;
        let target = PageLimit {
            minimum: 1,
            maximum: 2048,
        };
        for (available_pages, extra_pool, expected_pages) in [(2048, 300, 2048), (1200, 0, 1200)] {
            let budget = execution + pool_min + (available_pages + extra_pool) * mib;
            let reserve =
                preferred_kv_reserve(&cores, &[budget - pool_min], 1, 1, 64, target, |_, _| {
                    Some(0)
                })
                .unwrap()[0];
            let pool = size_device_pool_step(
                budget, minimum_kv, reserve, 0, budget, pool_min, budget, mib, None,
            )
            .unwrap();
            assert_eq!(pool, pool_min + extra_pool * mib);
            let (_, pages, _) =
                capacities(&cores, &[budget - pool], 1, 1, 64, Some(target), |_, _| {
                    Some(0)
                })
                .unwrap();
            assert_eq!(pages, expected_pages);
        }
        // Explicit negative VRAM limits use the original mandatory-cache budget.
        let budget = execution + 4096 * mib;
        let pool = size_device_pool_step(
            budget,
            minimum_kv,
            execution + 2048 * mib,
            0,
            budget,
            pool_min,
            budget,
            mib,
            Some("-512M".parse().unwrap()),
        )
        .unwrap();
        assert_eq!(pool, 2048 * mib);
    }

    #[test]
    fn preferred_kv_reserve_uses_shared_page_count_and_rank_specific_capture_costs() {
        let mib = 1 << 20;
        let cores = [core(mib, mib, 120), core(mib, 2 * mib, 500)];
        let growth = |rank: usize, pages: u64| Some((rank as u64 + 1) * pages * 4096);
        let rows = row_backing_bytes(&cores[0], 2).unwrap();
        let target = PageLimit {
            minimum: 1,
            maximum: 2048,
        };
        for pages in [37, 120] {
            let second_budget = rows + pages * 2 * mib + growth(1, pages).unwrap();
            let budgets = [1 << 30, second_budget];
            let reserves =
                preferred_kv_reserve(&cores, &budgets, 1, 1, 64, target, growth).unwrap();
            assert_eq!(
                reserves,
                [
                    rows + pages * mib + growth(0, pages).unwrap(),
                    second_budget
                ]
            );
        }
    }

    #[test]
    fn cache_geometry_orders_named_planes_independently_of_allocation_traversal() {
        let mut p = core(100 << 20, 2 << 20, 100000);
        p.allocations.push(Allocation {
            name: "kv-draft".into(),
            nbytes: 0,
            alignment: 65536,
            file: None,
            data_spans: vec![],
            sources: vec![],
            relocations: vec![],
            address: Some(0x300000000000),
            memory: Memory::Device,
            sizing: Some(Sizing {
                capacity: 1,
                unit_bytes: 4096,
                minimum: 0,
                maximum: 100000,
            }),
        });
        p.allocations.push(Allocation {
            name: "peer-0".into(),
            nbytes: 1 << 20,
            alignment: 65536,
            file: None,
            data_spans: vec![],
            sources: vec![],
            relocations: vec![],
            address: Some(0x400000000000),
            memory: Memory::Peer,
            sizing: None,
        });
        let geometry = cache_geometry(&p, 256, 40, 5000, None).unwrap();
        assert_eq!(geometry.page_tokens, 256);
        assert_eq!((geometry.row_capacity, geometry.page_capacity), (40, 5000));
        assert_eq!(geometry.row.name, "state");
        assert_eq!(geometry.row.unit_bytes, 100 << 20);
        assert_eq!(
            geometry
                .planes
                .iter()
                .map(|plane| (plane.name.as_str(), plane.unit_bytes))
                .collect::<Vec<_>>(),
            [("kv", 2 << 20), ("kv-draft", 4096)]
        );
        assert_eq!(geometry.planes[1].address, 0x300000000000);
        p.allocations.reverse();
        let reordered = cache_geometry(&p, 256, 40, 5000, None).unwrap();
        assert_eq!(geometry, reordered);
        assert!(geometry.same_layout(&reordered));
        let original_ranks = vec![geometry.clone(); 4];
        let mut reordered_ranks = original_ranks.clone();
        reordered_ranks[3] = reordered;
        assert_eq!(
            flare_selene::geometry::fingerprint(&original_ranks),
            flare_selene::geometry::fingerprint(&reordered_ranks),
        );
        let mut options = core(4096, 4096, 16);
        assert_eq!(
            flare_selene::geometry::fingerprint(&[
                cache_geometry(&options, 64, 8, 16, None).unwrap()
            ]),
            flare_selene::geometry::fingerprint(&[
                cache_geometry(&options, 64, 80, 160, None).unwrap()
            ])
        );
        options.allocations.push(Allocation {
            name: "state-2".into(),
            nbytes: 0,
            alignment: 65536,
            file: None,
            data_spans: vec![],
            sources: vec![],
            relocations: vec![],
            address: Some(0x500000000000),
            memory: Memory::Device,
            sizing: Some(Sizing {
                capacity: 0,
                unit_bytes: 4096,
                minimum: 0,
                maximum: 16,
            }),
        });
        assert!(cache_geometry(&options, 64, 8, 16, None).is_err());
    }

    #[test]
    fn pool_registration_reduces_kv_supply_within_occupied_and_reserve_limits() {
        let gib = 1u64 << 30;
        let cores = [core(4096, 1 << 20, 65536)];
        let memory = MemorySnapshot {
            free: 20 * gib,
            total: 32 * gib,
        };
        for limit in [
            None,
            Some(MemoryLimit::Bytes(16 * gib)),
            Some(MemoryLimit::Reserve(4 * gib)),
            Some(MemoryLimit::Fraction(0.5)),
        ] {
            let available =
                limited_budget(memory, 4 * gib, limit, HEADROOM_BYTES, false, 0).unwrap();
            let before = capacities(&cores, &[available], 1, 1, 64, None, |_, _| Some(0)).unwrap();
            let budget = crate::offload::pool::Budget {
                host: Ok(32 * gib),
                devices: vec![(available, false)],
            };
            let charges = budget.charges(32 * gib, (32 * gib) / 512);
            let after = capacities(&cores, &[available - charges[0]], 1, 1, 64, None, |_, _| Some(0)).unwrap();
            assert!(after.1 < before.1);
            assert!(after.1 >= 8192 / 64);
        }
    }

    #[test]
    fn snapshot_capacity_grows_with_borrowable_kv_backing() {
        let cores = [core(65536, 65536, 100000)];
        let mut previous = 0;
        for budget in [64 << 20, 128 << 20, 512 << 20] {
            let (rows, pages, snapshots) =
                capacities(&cores, &[budget], 4, 1, 64, None, |_, _| Some(0)).unwrap();
            assert_eq!(rows, 5 + snapshots);
            assert_eq!(snapshots, pages.min(4096 - 5));
            assert!(snapshots > previous.max(4 * 8));
            previous = snapshots;
        }
    }

    #[test]
    fn pool_capture_growth_charges_mapping_and_shared_host_memory_and_bounds_pages() {
        let layout = flare_selene::Layout::new(&[flare_selene::testing::geometry(64, &[("kv", 4096)], 4096)]).unwrap();
        let reserved = 131 * 4096;
        assert_eq!(capture_growth(&layout, 130, reserved, 0, 1), Some(0));
        assert_eq!(capture_growth(&layout, 131, reserved, 4096, 0), Some(8));
        assert_eq!(capture_growth(&layout, 131, reserved, 4096, 2), Some(2056));
        assert_eq!(capture_growth(&layout, 132, reserved, 4096, 2), None);
        let cores = [core(4096, 4096, 1024)];
        let (_, pages, _) = capacities(&cores, &[1 << 30], 1, 1, 64, None,
            |_, pages| capture_growth(&layout, pages, reserved, 4096, 1)).unwrap();
        assert_eq!(pages, 131);
    }

    #[test]
    fn pool_capture_growth_caps_at_max_sequence_pages_without_throttling_gpu_pages() {
        assert!(max_sequence_pages(NonZeroU64::new(1024).unwrap(), 0).is_err());
        assert_eq!(
            max_sequence_pages(NonZeroU64::new(1025).unwrap(), 64)
                .unwrap()
                .get(),
            17
        );
        assert_eq!(
            max_sequence_pages(NonZeroU64::new(1_048_576).unwrap(), 64)
                .unwrap()
                .get(),
            16_384
        );
        let layout =
            flare_selene::Layout::new(&[flare_selene::testing::geometry(64, &[("kv", 4096)], 4096)])
                .unwrap();
        let max_pages = NonZeroU64::new(128).unwrap();
        let reserved = (max_pages.get() + layout.row_slots() as u64) * layout.page_record_bytes;
        assert_eq!(capture_growth(&layout, 512, reserved, 0, 1), None);
        assert_eq!(
            capture_growth(&layout, capture_chain_pages(512, max_pages), reserved, 0, 1),
            Some(0)
        );
        let cores = [core(4096, 4096, 1024)];
        let (_, uncapped_pages, _) =
            capacities(&cores, &[1 << 30], 1, 1, 64, None, |_, _| Some(0)).unwrap();
        let (_, pages, _) = capacities(&cores, &[1 << 30], 1, 1, 64, None, |_, pages| {
            capture_growth(&layout, capture_chain_pages(pages, max_pages), reserved, 0, 1)
        })
        .unwrap();
        assert_eq!(pages, uncapped_pages);
        assert!(pages > max_pages.get());
    }

    #[test]
    fn lower_concurrency_and_verification_move_physical_budget_to_kv() {
        let p = [core(100 << 20, 2 << 20, 100000)];
        let budget = [80 << 30];
        let full = capacities(&p, &budget, 32, 6, 64, None, |_, _| Some(0)).unwrap();
        let reduced = capacities(&p, &budget, 4, 6, 64, None, |_, _| Some(0)).unwrap();
        let target_only = capacities(&p, &budget, 4, 1, 64, None, |_, _| Some(0)).unwrap();
        assert!(full.0 - full.2 > reduced.0 - reduced.2);
        assert!(reduced.0 - reduced.2 > target_only.0 - target_only.2);
        assert!(full.1 < reduced.1 && reduced.1 < target_only.1);
        assert_eq!(reduced.0, 1 + 4 * 6 + reduced.2);
        for (rows, pages, snapshots) in [full, reduced, target_only] {
            let used =
                row_backing_bytes(&p[0], rows - snapshots).unwrap() + bytes(&p[0], 1, pages).unwrap();
            assert!(used <= budget[0] && budget[0] - used < 2 << 20);
        }
        // Capture concurrency is deliberately absent from the allocation policy.
        assert_eq!(reduced, capacities(&p, &budget, 4, 6, 64, None, |_, _| Some(0)).unwrap());
    }

    #[test]
    fn ranks_share_capacities_and_respect_alignment_and_virtual_extents() {
        let p = [core(123456, 45678, 1000), core(246912, 91356, 1000)];
        let (rows, pages, snapshots) =
            capacities(&p, &[256 << 20, 80 << 20], 4, 3, 256, None, |_, _| Some(0)).unwrap();
        assert!(pages <= 1000);
        for (p, budget) in p.iter().zip([256 << 20, 80 << 20]) {
            assert!(
                row_backing_bytes(p, rows - snapshots).unwrap() + bytes(p, 1, pages).unwrap()
                    <= budget
            );
        }
        assert!(capacities(&p, &[256 << 20, 1 << 20], 4, 3, 256, None, |_, _| Some(0)).is_err());
        let (_, pages, _) =
            capacities(&[core(1024, 1024, 1024)], &[1 << 30], 1, 1, 64, None, |_, _| Some(0)).unwrap();
        assert_eq!(pages, 1024);
    }

    #[test]
    fn sentinel_row_savings_increase_kv_page_capacity() {
        let align = 2 << 20;
        let row_bytes = 82_143_488;
        let page_bytes = 3_481_600;
        let mut p = core(row_bytes, page_bytes, 2048);
        for a in &mut p.allocations {
            a.alignment = align as usize;
        }
        // Without sentinel aliasing, 2 rows need 158 MiB; with aliasing, 82 MiB (-76 MiB).
        assert_eq!(bytes(&p, 0, 2).unwrap(), 158 << 20);
        assert_eq!(row_backing_bytes(&p, 2).unwrap(), 82 << 20);
        let budget = 900 << 20;
        let (_, pages, _) =
            capacities(&[p], &[budget], 1, 1, 128, None, |_, _| Some(0)).unwrap();
        let expected = (budget - (82 << 20)) / page_bytes;
        assert!(
            pages >= expected - 1 && pages <= expected,
            "pages={pages}, expected≈{expected}"
        );
    }

    #[test]
    fn capped_pools_can_shrink_below_the_default_floor_without_exceeding_the_ceiling() {
        let cores = [
            core(65536, 1 << 20, 10000),
            core(65536, 2 << 20, 10000),
        ];
        let limit = Some(PageLimit {
            minimum: 4,
            maximum: 16,
        });
        for width in [1, 6] {
            let (rows, pages, snapshots) =
                capacities(&cores, &[1 << 30, 1 << 30], 4, width, 64, limit, |_, _| Some(0)).unwrap();
            assert_eq!(pages, 16);
            assert_eq!(rows - snapshots, 1 + 4 * width);
            // A busy TP rank reduces the common pool. Context mode still starts with fewer
            // pages than a full context when the usable memory budget requires it.
            let (_, pages, _) =
                capacities(&cores, &[1 << 30, 20 << 20], 4, width, 64, limit, |_, _| Some(0)).unwrap();
            assert!((4..16).contains(&pages));
        }
        assert!(capacities(&cores, &[1 << 30, 1 << 20], 4, 6, 64, limit, |_, _| Some(0)).is_err());
        assert!(capacities(&cores, &[1 << 30, 20 << 20], 4, 6, 64, None, |_, _| Some(0)).is_err());
    }

    #[test]
    fn capacities_accepts_request_lanes_up_to_512_and_rejects_out_of_range() {
        let single = [core(100 << 20, 2 << 20, 100_000)];
        for active in [64u64, 65, 128] {
            let (rows, pages, snapshots) =
                capacities(&single, &[80 << 30], active, 1, 64, None, |_, _| Some(0))
                    .unwrap_or_else(|err| panic!("expected active={active} to fit 80 GiB: {err}"));
            assert_eq!(rows - snapshots, active + 1);
            assert!(pages >= active * 128);
        }
        for active in [256u64, 512] {
            let err = capacities(&single, &[80 << 30], active, 1, 64, None, |_, _| Some(0))
                .unwrap_err()
                .to_string();
            assert!(
                !err.contains("invalid cache planning geometry"),
                "active={active} must pass geometry validation: {err}"
            );
        }
        for active in [64u64, 65, 128, 256, 512] {
            let (rows, pages, snapshots) =
                capacities(&single, &[256 << 30], active, 1, 64, None, |_, _| Some(0))
                    .unwrap_or_else(|err| panic!("expected active={active} to fit 256 GiB: {err}"));
            assert_eq!(rows - snapshots, active + 1);
            assert!(pages >= active * 128);
        }
        let make_wide_rank = || {
            let mut rank = core(8 << 20, 1 << 20, 100_000);
            rank.allocations[0].sizing.as_mut().unwrap().maximum = 8192;
            rank
        };
        let tp_ranks = [make_wide_rank(), make_wide_rank()];
        for active in [65u64, 128, 256, 512] {
            let (rows, pages, snapshots) = capacities(
                &tp_ranks,
                &[256 << 30, 256 << 30],
                active,
                6,
                64,
                None,
                |_, _| Some(0),
            )
            .unwrap_or_else(|err| panic!("expected TP active={active} width=6 to succeed: {err}"));
            assert_eq!(rows - snapshots, 1 + active * 6);
            assert!(pages >= active * 128);
        }
        for invalid_active in [0u64, crate::execution::REQUEST_LANES as u64 + 1] {
            let err = capacities(&single, &[256 << 30], invalid_active, 1, 64, None, |_, _| Some(0))
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("invalid cache planning geometry"),
                "expected invalid geometry for active={invalid_active}, got: {err}"
            );
        }
    }

    #[test]
    #[ignore = "requires an assigned CUDA_VISIBLE_DEVICES GPU"]
    fn cuda_memory_limits_account_for_context_and_allocations() {
        use super::super::driver::Driver;
        let driver = Driver::load().unwrap();
        unsafe {
            let initial = NativeResources::memory_before_context(0).unwrap();
            let mut device = 0;
            driver
                .check("cuDeviceGet", (driver.device)(&mut device, 0))
                .unwrap();
            let mut p = core(65536, 65536, 1024);
            for (value, attribute) in p.architecture.iter_mut().zip([75, 76]) {
                driver
                    .check(
                        "cuDeviceGetAttribute",
                        (driver.device_attribute)(value, attribute, device),
                    )
                    .unwrap();
            }
            p.allocations.truncate(1);
            p.allocations[0].sizing = None;
            p.allocations[0].address = None;
            p.allocations[0].nbytes = 8 << 20;
            let mut owner = NativeResources::initialize(&p, 0).unwrap();
            let phase = StartupProgress::silent().phase("Test memory", None);
            owner.allocate(&p, &phase).unwrap();
            let memory = owner.memory_snapshot().unwrap();
            assert_eq!(memory.total, initial.total);
            let loaded = fixed_bytes(&p, owner.integrated)
                .unwrap()
                .max(initial.free.saturating_sub(memory.free));
            assert!(
                limited_budget(
                    memory,
                    loaded,
                    Some(MemoryLimit::Bytes(loaded.saturating_sub(1))),
                    0,
                    owner.integrated,
                    0
                )
                .is_err()
            );
            let cap = loaded + (16 << 20);
            assert_eq!(
                limited_budget(
                    memory,
                    loaded,
                    Some(MemoryLimit::Bytes(cap)),
                    0,
                    owner.integrated,
                    0
                )
                .unwrap(),
                16 << 20
            );
        }
    }

    #[test]
    fn planned_host_future_counts_input_window_once() {
        let tier_host = 256u64 << 20;
        let input_window = 64u64 << 20;
        let index_headroom = flare_selene::input::INDEX_HEADROOM_BYTES;
        let restore_host = 32u64 << 20;
        let source_window = 16u64 << 20;
        let offload_host = tier_host + index_headroom + restore_host;
        assert_eq!(
            planned_host_future(offload_host, input_window, source_window).unwrap(),
            tier_host + index_headroom + restore_host + input_window + source_window
        );
        assert_eq!(
            planned_host_future(0, input_window, source_window).unwrap(),
            input_window + source_window
        );
    }

    #[test]
    fn cache_geometry_ignores_device_pool_and_resizes_2d_pool_buffer() {
        let mut p = core(65536, 32768, 1024);
        p.allocations.push(Allocation {
            name: "runtime_device_pool".into(),
            memory: Memory::Device,
            address: Some(0x8900_0000_0000),
            nbytes: 0,
            alignment: 2 << 20,
            file: None,
            data_spans: vec![],
            sources: vec![],
            relocations: vec![],
            sizing: Some(Sizing {
                capacity: 2,
                unit_bytes: 2_764_800,
                minimum: 0,
                maximum: 24576,
            }),
        });
        let geom = cache_geometry(&p, 64, 16, 1024, None).unwrap();
        assert!(
            geom.planes.iter().all(|pl| pl.name != "runtime_device_pool"),
            "DEVICE_POOL allocation must not be included in KV cache planes"
        );
        assert_eq!(geom.planes.len(), 1);

        let mut buf_2d = super::super::protobuf::wire::Buffer {
            name: "runtime_device_pool".into(),
            nbytes: 128 * 2_764_800,
            dtype: "uint8".into(),
            shape: vec![128, 2_764_800],
            strides: vec![2_764_800, 1],
            reference: None,
        };
        let agreed = 12u64 << 30;
        resize_device_pool_buffer(&mut buf_2d, agreed);
        let expected_slots = agreed / 2_764_800;
        assert_eq!(buf_2d.shape, vec![expected_slots, 2_764_800]);
        assert_eq!(buf_2d.nbytes, expected_slots * 2_764_800);

        let mut buf_1d = super::super::protobuf::wire::Buffer {
            name: "flat_pool".into(),
            nbytes: 4096,
            dtype: "uint8".into(),
            shape: vec![4096],
            strides: vec![1],
            reference: None,
        };
        resize_device_pool_buffer(&mut buf_1d, 64 << 20);
        assert_eq!(buf_1d.shape, vec![64 << 20]);
        assert_eq!(buf_1d.nbytes, 64 << 20);
    }

    #[test]
    fn async_transfer_device_reserve_accounts_for_pinned_host_page_tables() {
        use super::super::{
            MemoryLimit, PoolMemoryLimit,
            protobuf::wire::{AsyncTransfer, Execution},
        };

        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        let bounce =
            crate::async_transfer::worker::max_bounce_pool_bytes_for_host(4096, u64::MAX);
        let mut p = core(65536, 32768, 1024);

        // No async transfer channels -> zero device reserve and zero host cap.
        assert_eq!(
            async_transfer_device_reserve(&p, 256 * gib, 512 * gib, 1, None, false),
            AsyncTransferBudget {
                device_reserve: 0,
                host_reserve: 0,
                host_cap: 0,
            }
        );

        let channel = |name: &str, max_host: u64, alignment: u32| AsyncTransfer {
            name: name.into(),
            device_pool: "pool".into(),
            completion_slots: 64,
            ring_capacity: 64,
            alignment,
            max_host_pool_bytes: max_host,
            ..Default::default()
        };
        p.execution = Some(Execution {
            async_transfers: vec![channel("extents", 160 * gib, 4096)],
            ..Default::default()
        });

        // 160 GiB pinned host pool consumes 320 MiB of GPU MMU page tables plus bounce + base margin.
        let b160 = async_transfer_device_reserve(
            &p,
            200 * gib,
            256 * gib,
            1,
            Some(PoolMemoryLimit(MemoryLimit::Bytes(160 * gib))),
            false,
        );
        assert_eq!(b160.host_cap, 160 * gib);
        assert_eq!(b160.host_reserve, 160 * gib + bounce);
        assert_eq!(
            b160.device_reserve,
            (160 * gib + bounce).div_ceil(512) + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES
        );
        assert!(b160.device_reserve > 576 * mib);

        // Zero host pool still reserves bounce-pool page tables plus base stream margin.
        let b0 = async_transfer_device_reserve(
            &p,
            200 * gib,
            256 * gib,
            1,
            Some(PoolMemoryLimit(MemoryLimit::Bytes(0))),
            false,
        );
        assert_eq!(b0.host_cap, 0);
        assert_eq!(b0.host_reserve, bounce);
        assert_eq!(
            b0.device_reserve,
            bounce.div_ceil(512) + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES
        );

        // Negative RAM reserve leaves the full reserve free after accounting for bounce staging.
        let bres = async_transfer_device_reserve(
            &p,
            100 * gib,
            256 * gib,
            1,
            Some(PoolMemoryLimit(MemoryLimit::Reserve(20 * gib))),
            false,
        );
        assert_eq!(bres.host_cap, 80 * gib - bounce);
        assert_eq!(bres.host_reserve, 80 * gib);
        assert_eq!(
            bres.device_reserve,
            (80 * gib).div_ceil(512) + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES
        );

        // Per-host limits divide across local discrete ranks after applying the host-wide limit
        // or reserve, and multi-rank UVA charges page tables for the aggregate host-pinned bytes.
        let b_tp8_res = async_transfer_device_reserve(
            &p,
            224 * gib,
            256 * gib,
            8,
            Some(PoolMemoryLimit(MemoryLimit::Reserve(8 * gib))),
            false,
        );
        assert_eq!(b_tp8_res.host_cap, (224 * gib - 8 * bounce - 8 * gib) / 8);
        assert_eq!(b_tp8_res.host_reserve * 8, 216 * gib);
        assert_eq!(
            b_tp8_res.device_reserve,
            (216 * gib).div_ceil(512) + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES
        );
        let b_tp8_abs = async_transfer_device_reserve(
            &p,
            224 * gib,
            256 * gib,
            8,
            Some(PoolMemoryLimit(MemoryLimit::Bytes(64 * gib))),
            false,
        );
        assert_eq!(b_tp8_abs.host_cap, 8 * gib);
        assert_eq!(b_tp8_abs.host_reserve, 8 * gib + bounce);
        assert_eq!(
            b_tp8_abs.device_reserve,
            ((8 * gib + bounce) * 8).div_ceil(512) + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES
        );

        // Large alignment (> 32 MiB) disables bounce staging, so reserve charges zero bounce bytes.
        p.execution.as_mut().unwrap().async_transfers[0].alignment = 64 << 20;
        let b_align = async_transfer_device_reserve(
            &p,
            200 * gib,
            256 * gib,
            1,
            Some(PoolMemoryLimit(MemoryLimit::Bytes(0))),
            false,
        );
        assert_eq!(b_align.device_reserve, ASYNC_TRANSFER_DEVICE_MARGIN_BYTES);
        assert_eq!(b_align.host_reserve, 0);

        // Large host (512 GiB channel on 1 TiB host) scales GPU page-table reserve linearly
        // and leaves bounce-pool headroom in host RAM.
        p.execution.as_mut().unwrap().async_transfers[0].alignment = 4096;
        p.execution.as_mut().unwrap().async_transfers[0].max_host_pool_bytes = 512 * gib;
        let b512 = async_transfer_device_reserve(&p, 700 * gib, 1024 * gib, 1, None, false);
        assert_eq!(b512.host_cap, 700 * gib - bounce);
        assert_eq!(b512.host_reserve, 512 * gib + bounce);
        assert_eq!(
            b512.device_reserve,
            (512 * gib + bounce).div_ceil(512) + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES
        );

        // Discrete GPU with tight host RAM reserves bounce pool first so host_pool + bounce <= avail.
        let b_tight = async_transfer_device_reserve(&p, 2 * gib, 64 * gib, 1, None, false);
        assert!(b_tight.host_reserve <= 2 * gib);
        assert_eq!(b_tight.host_cap, 2 * gib - bounce);

        // Host with < 16 GiB total RAM caps bounce reserve to 64 MiB instead of 512 MiB.
        let low_bounce = crate::async_transfer::worker::LOW_RAM_MAX_BOUNCE_POOL_BYTES;
        let b_low_ram = async_transfer_device_reserve(
            &p,
            4 * gib,
            8 * gib,
            1,
            Some(PoolMemoryLimit(MemoryLimit::Bytes(0))),
            false,
        );
        assert_eq!(b_low_ram.host_cap, 0);
        assert_eq!(b_low_ram.host_reserve, low_bounce);
        assert_eq!(
            b_low_ram.device_reserve,
            low_bounce.div_ceil(512) + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES
        );
    }

    #[test]
    fn integrated_async_transfer_deducts_full_unified_dram_and_avoids_double_spend() {
        use super::super::{
            MemoryLimit, PoolMemoryLimit,
            protobuf::wire::{AsyncTransfer, Execution},
        };

        let gib = 1u64 << 30;
        let bounce =
            crate::async_transfer::worker::max_bounce_pool_bytes_for_host(4096, u64::MAX);
        let mut p = core(65536, 32768, 1024);
        p.execution = Some(Execution {
            async_transfers: vec![AsyncTransfer {
                name: "experts".into(),
                device_pool: "pool".into(),
                completion_slots: 64,
                ring_capacity: 64,
                alignment: 4096,
                max_host_pool_bytes: 160 * gib,
                ..Default::default()
            }],
            ..Default::default()
        });

        // On GB10/Jetson (integrated == true) with no explicit --pool-ram, HOST_POOL
        // defaults to 0 so unified DRAM goes to direct DEVICE_POOL + KV cache, while full bounce
        // pool + page tables + stream margin is deducted from unified DRAM.
        let avail_above_kv = 76 * gib;
        let default_gb10 =
            async_transfer_device_reserve(&p, avail_above_kv, 128 * gib, 1, None, true);
        assert_eq!(default_gb10.host_cap, 0);
        let expected_bounce_only =
            bounce + bounce.div_ceil(512) + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES;
        assert_eq!(default_gb10.device_reserve, expected_bounce_only);
        assert_eq!(default_gb10.host_reserve, expected_bounce_only);

        // Explicit --pool-ram 16G deducts full 16 GiB + bounce + page tables + margin
        // from unified DRAM so DEVICE_POOL + HOST_POOL + bounce + KV cannot exceed physical DRAM.
        let explicit_16g = async_transfer_device_reserve(
            &p,
            avail_above_kv,
            128 * gib,
            1,
            Some(PoolMemoryLimit(MemoryLimit::Bytes(16 * gib))),
            true,
        );
        assert_eq!(explicit_16g.host_cap, 16 * gib);
        let expected_16g = 16 * gib
            + bounce
            + (16 * gib + bounce).div_ceil(512)
            + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES;
        assert_eq!(explicit_16g.device_reserve, expected_16g);
        assert_eq!(explicit_16g.host_reserve, expected_16g);
        assert!(explicit_16g.device_reserve <= avail_above_kv);

        // Oversized explicit --pool-ram 100G clamps so unified DRAM reserve never eats
        // into min_kv_reserve.
        let oversized = async_transfer_device_reserve(
            &p,
            avail_above_kv,
            128 * gib,
            1,
            Some(PoolMemoryLimit(MemoryLimit::Bytes(100 * gib))),
            true,
        );
        assert!(
            oversized.device_reserve <= avail_above_kv,
            "integrated reserve {} exceeded headroom above min_kv {}",
            oversized.device_reserve,
            avail_above_kv
        );

        // 8 GiB integrated host caps bounce reserve to 64 MiB.
        let low_bounce = crate::async_transfer::worker::LOW_RAM_MAX_BOUNCE_POOL_BYTES;
        let low_integrated = async_transfer_device_reserve(&p, 4 * gib, 8 * gib, 1, None, true);
        assert_eq!(low_integrated.host_cap, 0);
        let expected_low =
            low_bounce + low_bounce.div_ceil(512) + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES;
        assert_eq!(low_integrated.device_reserve, expected_low);
        assert_eq!(low_integrated.host_reserve, expected_low);
        assert!(oversized.host_cap > 70 * gib);
    }

    #[test]
    fn bounce_pool_reservation_and_worker_allocation_share_host_ram_threshold() {
        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        let alignment = 4096u32;

        // Live OS/cgroup host RAM queried by memory.rs and worker.rs must be identical.
        let worker_total = crate::async_transfer::worker::total_host_ram_bytes();
        let (_, memory_total) = async_transfer_host_ram(0, false);
        assert_eq!(
            memory_total, worker_total,
            "memory.rs and worker.rs must observe the exact same host RAM total"
        );
        assert!(worker_total > 0);

        // Across the 16 GiB boundary (below, at, and above) both integrated reservation and
        // worker allocation must agree on the bounce pool ceiling, and allocated bounce bytes
        // must never exceed the reserved ceiling.
        let low_ram = 16 * gib - 4096;
        let at_threshold = 16 * gib;
        let high_ram = 64 * gib;
        for (total_ram, expected_cap) in [
            (low_ram, crate::async_transfer::worker::LOW_RAM_MAX_BOUNCE_POOL_BYTES),
            (at_threshold, crate::async_transfer::worker::MAX_BOUNCE_POOL_BYTES),
            (high_ram, crate::async_transfer::worker::MAX_BOUNCE_POOL_BYTES),
            (worker_total, crate::async_transfer::worker::effective_max_bounce_pool_bytes(worker_total)),
        ] {
            let reserved_bounce =
                crate::async_transfer::worker::max_bounce_pool_bytes_for_host(alignment, total_ram);
            assert_eq!(reserved_bounce, expected_cap);
            let integrated_budget = async_transfer_device_reserve_from_specs(
                &[(alignment, 64 * gib)],
                total_ram / 2,
                total_ram,
                1,
                None,
                true,
            );
            let expected_reserve = reserved_bounce
                + reserved_bounce.div_ceil(512)
                + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES;
            assert_eq!(integrated_budget.device_reserve, expected_reserve);
            for extent_bytes in [1 * mib, 8 * mib, 16 * mib, 32 * mib, 48 * mib] {
                let (slots, slot_bytes) =
                    crate::async_transfer::worker::bounce_pool_geometry_for_host(
                        extent_bytes,
                        alignment,
                        total_ram,
                    );
                assert!(
                    (slots as u64) * slot_bytes <= reserved_bounce,
                    "worker bounce pool {} exceeds reserved {} at total_ram={total_ram}",
                    (slots as u64) * slot_bytes,
                    reserved_bounce
                );
            }
        }
    }

    #[test]
    fn validate_agreed_device_pools_enforces_bounds_count_and_alignment() {
        let align = 2u64 << 20;
        validate_agreed_device_pools(
            &[32 << 20, 0],
            &[64 << 20, 16 << 20],
            &[16 << 20, 0],
            &[align, align],
        )
        .unwrap();
        // Below required minimum fails.
        assert!(
            validate_agreed_device_pools(&[8 << 20], &[64 << 20], &[16 << 20], &[align])
                .unwrap_err()
                .to_string()
                .contains("below its required minimum")
        );
        // Exceeding local proposal fails.
        assert!(
            validate_agreed_device_pools(&[80 << 20], &[64 << 20], &[0], &[align])
                .unwrap_err()
                .to_string()
                .contains("cannot back")
        );
        // Misaligned size fails.
        assert!(
            validate_agreed_device_pools(&[(32 << 20) + 4096], &[64 << 20], &[0], &[align])
                .unwrap_err()
                .to_string()
                .contains("unaligned")
        );
        // Length mismatch fails.
        assert!(
            validate_agreed_device_pools(
                &[32 << 20],
                &[64 << 20, 16 << 20],
                &[0, 0],
                &[align, align],
            )
            .unwrap_err()
            .to_string()
            .contains("different number")
        );
    }

    #[test]
    fn linux_meminfo_parses_valid_and_rejects_missing_or_malformed() {
        let valid = "MemTotal:       131072000 kB
MemFree:          2097152 kB
MemAvailable:    98566144 kB
Buffers:           524288 kB
Cached:          94371840 kB
SwapTotal:              0 kB
";
        assert_eq!(
            LinuxMemInfo::parse(valid),
            Some(LinuxMemInfo {
                free: 2 << 30,
                available: 94 << 30,
                cached: 90 << 30,
            })
        );

        let zeros = "MemFree: 0 kB\nMemAvailable: 0 kB\nCached: 0 kB\n";
        assert_eq!(
            LinuxMemInfo::parse(zeros),
            Some(LinuxMemInfo {
                free: 0,
                available: 0,
                cached: 0,
            })
        );

        for invalid in [
            "",
            "MemFree: 1024 kB\nMemAvailable: 2048 kB\n",
            "MemFree: 1024 kB\nCached: 2048 kB\n",
            "MemAvailable: 1024 kB\nCached: 2048 kB\n",
            "MemFree: -1 kB\nMemAvailable: 2048 kB\nCached: 1024 kB\n",
            "MemFree: 1024 MB\nMemAvailable: 2048 kB\nCached: 1024 kB\n",
            "MemFree: 1024 kB extra\nMemAvailable: 2048 kB\nCached: 1024 kB\n",
            "MemFree: 18446744073709551615 kB\nMemAvailable: 2048 kB\nCached: 1024 kB\n",
            "MemFree: abc kB\nMemAvailable: 2048 kB\nCached: 1024 kB\n",
        ] {
            assert_eq!(LinuxMemInfo::parse(invalid), None, "input={invalid:?}");
        }
    }

    #[test]
    fn integrated_plan_cache_summary_and_page_cache_warning() {
        let polluted = LinuxMemInfo {
            free: 2 << 30,
            available: (12 << 30) + (1 << 20),
            cached: 11 << 30,
        };
        let mut summary = "per GPU: 50.00 GiB loaded · 40.00 GiB cache budget".to_owned();
        let warning = append_integrated_meminfo(&mut summary, polluted, true)
            .expect("expected warning when reclaimable gap exceeds 10 GiB and memory-limited");
        assert!(
            summary.contains("MemFree 2.00 GiB / MemAvailable 12.00 GiB / Cached 11.00 GiB"),
            "{summary}"
        );
        assert!(
            warning.contains("reclaimable Linux page cache"),
            "{warning}"
        );
        assert!(warning.contains("10.00 GiB"), "{warning}");
        assert!(
            !warning.contains("MemFree 2.00 GiB"),
            "warning should not duplicate the MemInfo triple already printed in Plan cache: {warning}"
        );

        // Not memory-limited -> still appends summary, no warning.
        let mut uncapped_summary = "per GPU: 50.00 GiB loaded".to_owned();
        assert_eq!(
            append_integrated_meminfo(&mut uncapped_summary, polluted, false),
            None
        );
        assert!(
            uncapped_summary
                .contains("MemFree 2.00 GiB / MemAvailable 12.00 GiB / Cached 11.00 GiB"),
            "{uncapped_summary}"
        );

        // Exactly 10 GiB reclaimable gap does not cross the >10 GiB threshold.
        let at_threshold = LinuxMemInfo {
            free: 2 << 30,
            available: 12 << 30,
            cached: 10 << 30,
        };
        let mut threshold_summary = "per GPU: 50.00 GiB loaded".to_owned();
        assert_eq!(
            append_integrated_meminfo(&mut threshold_summary, at_threshold, true),
            None
        );
    }

    #[test]
    fn integrated_ctx_oom_enrichment_and_drop_caches_hint() {
        let oom = |op: &str| {
            crate::Error::Execution(crate::ExecutionError::Driver(crate::CudaError {
                operation: op.into(),
                code: super::super::driver::CUDA_ERROR_OUT_OF_MEMORY,
                name: "CUDA_ERROR_OUT_OF_MEMORY".into(),
                description: "out of memory".into(),
            }))
        };
        let polluted = LinuxMemInfo {
            free: 1 << 30,
            available: 16 << 30,
            cached: 14 << 30,
        };

        for op in ["cuCtxCreate_v2", "cuDevicePrimaryCtxRetain"] {
            let enriched = enrich_integrated_ctx_oom(oom(op), Some(polluted));
            assert!(matches!(
                &enriched,
                crate::Error::Execution(crate::ExecutionError::Driver(cuda))
                    if cuda.code == super::super::driver::CUDA_ERROR_OUT_OF_MEMORY
            ));
            let text = enriched.to_string();
            assert!(text.contains(op), "{text}");
            assert!(
                text.contains("MemFree 1.00 GiB / MemAvailable 16.00 GiB / Cached 14.00 GiB"),
                "{text}"
            );
            assert!(text.contains("drop_caches"), "{text}");
        }

        // Gap <= 4 GiB attaches meminfo without the drop_caches hint.
        let clean = LinuxMemInfo {
            free: 4 << 30,
            available: 8 << 30,
            cached: 3 << 30,
        };
        let enriched_clean = enrich_integrated_ctx_oom(oom("cuCtxCreate_v2"), Some(clean));
        let clean_text = enriched_clean.to_string();
        assert!(
            clean_text.contains("MemFree 4.00 GiB / MemAvailable 8.00 GiB / Cached 3.00 GiB"),
            "{clean_text}"
        );
        assert!(!clean_text.contains("drop_caches"), "{clean_text}");

        // Missing meminfo (including discrete GPU / non-OOM caller paths) leaves the error unchanged.
        let no_info = enrich_integrated_ctx_oom(oom("cuCtxCreate_v2"), None);
        assert!(!no_info.to_string().contains("MemFree"), "{no_info}");
    }

    #[test]
    fn min_device_pool_bytes_rounds_up_to_alignment_and_sums_pools() {
        let mut p = core(4096, 4096, 16);
        assert_eq!(min_device_pool_bytes(&p).unwrap(), 0);
        // 128 * 2_764_800 = 353_894_400 B (337.5 MiB) rounds up to 338 MiB at 2 MiB alignment.
        p.allocations.push(Allocation {
            name: "pool_a".into(),
            memory: Memory::Device,
            address: Some(0x8900_0000_0000),
            nbytes: 0,
            alignment: 2 << 20,
            file: None,
            data_spans: vec![],
            sources: vec![],
            relocations: vec![],
            sizing: Some(Sizing {
                capacity: 2,
                unit_bytes: 2_764_800,
                minimum: 128,
                maximum: 24576,
            }),
        });
        assert_eq!(min_device_pool_bytes(&p).unwrap(), 338 << 20);
        p.allocations.push(Allocation {
            name: "pool_b".into(),
            memory: Memory::Device,
            address: Some(0x8A00_0000_0000),
            nbytes: 0,
            alignment: 2 << 20,
            file: None,
            data_spans: vec![],
            sources: vec![],
            relocations: vec![],
            sizing: Some(Sizing {
                capacity: 2,
                unit_bytes: 4096,
                minimum: 1,
                maximum: 1024,
            }),
        });
        assert_eq!(min_device_pool_bytes(&p).unwrap(), 340 << 20);
    }

    #[test]
    fn should_auto_map_engram_and_plan_respect_headroom_and_explicit_overrides() {
        let weights = 183u64 << 30;
        let scales = 6u64 << 30;
        let staging = 128u64 << 20;
        let prefetch_q = 16u64 << 20;
        let ample_host = Some(256u64 << 30); // reserve = 32 GiB; needed = 221 GiB <= 256 GiB
        let tight_host = Some(210u64 << 30); // reserve = 26.25 GiB; needed = 215.25 GiB > 210 GiB

        let defaults = LoadOptions::default();
        assert_eq!(
            should_auto_map_engram(true, weights, scales, staging, false, ample_host, &defaults),
            cfg!(target_os = "linux")
        );
        assert!(!should_auto_map_engram(true, weights, scales, staging, false, tight_host, &defaults));
        // Competing mapped-host allocations + staging are included in admission accounting.
        assert!(!should_auto_map_engram(
            true,
            weights,
            scales,
            40u64 << 30,
            false,
            ample_host,
            &defaults
        ));
        assert!(!should_auto_map_engram(true, weights, scales, staging, true, ample_host, &defaults));
        assert!(!should_auto_map_engram(true, weights, scales, staging, false, None, &defaults));
        assert!(!should_auto_map_engram(false, weights, scales, staging, false, ample_host, &defaults));

        let explicit_disk = LoadOptions {
            embedding_table_storage: Some(crate::engram::Storage::Disk),
            ..Default::default()
        };
        assert!(!should_auto_map_engram(true, weights, scales, staging, false, ample_host, &explicit_disk));

        let explicit_ram = LoadOptions {
            embedding_table_storage: Some(crate::engram::Storage::Ram),
            ..Default::default()
        };
        assert!(!should_auto_map_engram(true, weights, scales, staging, false, ample_host, &explicit_ram));

        let explicit_no_scales = LoadOptions {
            embedding_table_resident_scales: Some(false),
            ..Default::default()
        };
        assert!(!should_auto_map_engram(
            true,
            weights,
            scales,
            staging,
            false,
            ample_host,
            &explicit_no_scales
        ));
        let no_scales_plan = plan_engram_host_memory_for_host(
            true,
            true,
            weights,
            scales,
            staging,
            prefetch_q,
            0,
            false,
            ample_host,
            &explicit_no_scales,
        )
        .unwrap();
        assert!(!no_scales_plan.auto_mapped_weights);
        assert!(!no_scales_plan.resident_scales);
        assert_eq!(no_scales_plan.resident_bytes, 0);
        assert_eq!(no_scales_plan.pending_mapped_weight_bytes, 0);

        let explicit_yes_scales = LoadOptions {
            embedding_table_resident_scales: Some(true),
            ..Default::default()
        };
        assert!(!should_auto_map_engram(
            true,
            weights,
            scales,
            staging,
            false,
            ample_host,
            &explicit_yes_scales
        ));

        let explicit_cache = LoadOptions {
            embedding_table_cache_bytes: Some(8 << 30),
            ..Default::default()
        };
        assert!(!should_auto_map_engram(true, weights, scales, staging, false, ample_host, &explicit_cache));

        let explicit_workers = LoadOptions {
            embedding_table_workers: Some(4),
            ..Default::default()
        };
        assert!(!should_auto_map_engram(true, weights, scales, staging, false, ample_host, &explicit_workers));

        let explicit_mem_limit = LoadOptions {
            memory_limit: Some(MemoryLimit::Bytes(128 << 30)),
            ..Default::default()
        };
        assert!(!should_auto_map_engram(true, weights, scales, staging, false, ample_host, &explicit_mem_limit));

        let plan = plan_engram_host_memory_for_host(
            true,
            true,
            weights,
            scales,
            staging,
            prefetch_q,
            0,
            false,
            ample_host,
            &defaults,
        )
        .unwrap();
        if cfg!(target_os = "linux") {
            assert!(plan.auto_mapped_weights);
            assert!(plan.resident_scales);
            assert_eq!(plan.resident_bytes, scales);
            assert_eq!(plan.cache_bytes, 0);
            assert!(!plan.prefetch_enabled);
            assert_eq!(plan.prefetch_queue_bytes, 0);
            assert_eq!(plan.total_bytes, scales + staging);
            assert_eq!(plan.pending_mapped_weight_bytes, weights);
        }
    }

    #[test]
    fn should_auto_map_engram_reserves_configured_prefix_cache_memory() {
        let gib = 1u64 << 30;
        let weights = 183 * gib;
        let scales = 6 * gib;
        let staging = 128u64 << 20;
        let prefetch_q = 16u64 << 20;
        let host_256 = Some(256 * gib); // reserve = 32 GiB; base needed = 221.125 GiB
        let host_384 = Some(360 * gib); // reserve = 45 GiB; base needed = 234.125 GiB

        // Zero explicit prefix-cache memory behaves identically to unset.
        let mut zero_kv = LoadOptions::default();
        zero_kv.prefix_cache.memory_bytes = Some(0);
        assert_eq!(
            should_auto_map_engram(true, weights, scales, staging, false, host_256, &zero_kv),
            cfg!(target_os = "linux")
        );

        // Modest 16 GiB prefix-cache memory still fits alongside mapped Engram on 256 GiB
        // (183 + 6 + 0.125 + 16 + 32 = 237.125 GiB <= 256 GiB).
        let mut small_kv = LoadOptions::default();
        small_kv.prefix_cache.memory_bytes = Some(16 * gib);
        assert_eq!(
            should_auto_map_engram(true, weights, scales, staging, false, host_256, &small_kv),
            cfg!(target_os = "linux")
        );

        // 64 GiB prefix-cache memory on a 256 GiB host exceeds budget with auto-mapped Engram
        // (183 + 6 + 0.125 + 64 + 32 = 285.125 GiB > 256 GiB), so Engram stays on disk and
        // automatically expands its default row cache from remaining free RAM above fixed
        // reservations (256 - (6 + 0.125 + 0.015625 + 64 + 64) = 121.859375 GiB -> half,
        // quantized to 256 MiB = 60.75 GiB on Linux; 4 GiB fallback on non-Linux).
        let mut large_kv = LoadOptions::default();
        large_kv.prefix_cache.memory_bytes = Some(64 * gib);
        assert!(!should_auto_map_engram(
            true, weights, scales, staging, false, host_256, &large_kv
        ));
        let disk_plan = plan_engram_host_memory_for_host(
            true, true, weights, scales, staging, prefetch_q, 0, false, host_256, &large_kv,
        )
        .unwrap();
        assert!(!disk_plan.auto_mapped_weights);
        assert_eq!(disk_plan.pending_mapped_weight_bytes, 0);
        assert!(disk_plan.resident_scales);
        let expected_large_kv_cache = if cfg!(target_os = "linux") {
            60 * gib + (768 << 20)
        } else {
            4 * gib
        };
        assert_eq!(disk_plan.cache_bytes, expected_large_kv_cache);
        assert_eq!(
            disk_plan.total_bytes,
            scales + staging + expected_large_kv_cache + prefetch_q
        );

        // The same 64 GiB prefix-cache memory fits cleanly alongside auto-mapped Engram on a
        // 384 GiB host (183 + 6 + 0.125 + 64 + 45 = 298.125 GiB <= 360 GiB).
        assert_eq!(
            should_auto_map_engram(true, weights, scales, staging, false, host_384, &large_kv),
            cfg!(target_os = "linux")
        );

        // Overflowing prefix-cache memory fails closed (no auto-map).
        let mut overflow_kv = LoadOptions::default();
        overflow_kv.prefix_cache.memory_bytes = Some(u64::MAX);
        assert!(!should_auto_map_engram(
            true,
            weights,
            scales,
            staging,
            false,
            host_384,
            &overflow_kv
        ));
    }

    #[test]
    fn auto_disk_engram_cache_scales_with_free_host_ram_and_respects_overrides() {
        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        let weights = 183 * gib;
        let scales = 6 * gib;
        let staging = 128 * mib;
        let prefetch_q = 16 * mib;
        let defaults = LoadOptions::default();

        // Sub-216 GiB discrete Linux hosts keep Engram on disk and scale the default row cache
        // monotonically from 4 GiB up to 64 GiB in 256 MiB steps while preserving >= 32 GiB (or
        // 25% of free RAM) headroom plus half the surplus.
        let cases = [
            (32 * gib, 4 * gib),
            (64 * gib, 12 * gib + 768 * mib),
            (96 * gib, 28 * gib + 768 * mib),
            (128 * gib, 44 * gib + 768 * mib),
            (192 * gib, 64 * gib),
        ];
        let mut prev_cache = 0u64;
        for (avail, expected_linux) in cases {
            let plan = plan_engram_host_memory_for_host(
                true,
                true,
                weights,
                scales,
                staging,
                prefetch_q,
                0,
                false,
                Some(avail),
                &defaults,
            )
            .unwrap();
            assert!(!plan.auto_mapped_weights, "avail={avail}");
            assert_eq!(plan.pending_mapped_weight_bytes, 0);
            assert!(plan.resident_scales);
            assert!(plan.prefetch_enabled);
            let expected = if cfg!(target_os = "linux") {
                expected_linux
            } else {
                4 * gib
            };
            assert_eq!(plan.cache_bytes, expected, "avail={avail}");
            assert_eq!(plan.cache_bytes % (256 * mib), 0);
            assert!(plan.cache_bytes >= prev_cache);
            prev_cache = plan.cache_bytes;
            assert_eq!(
                plan.total_bytes,
                scales + staging + plan.cache_bytes + prefetch_q
            );
        }

        // Explicit `--embedding-table-storage disk` (with cache size unset) also scales on
        // ample hosts, while `--embedding-table-storage ram` keeps cache_bytes == 0.
        let explicit_disk = LoadOptions {
            embedding_table_storage: Some(crate::engram::Storage::Disk),
            ..Default::default()
        };
        let disk_on_256 = plan_engram_host_memory_for_host(
            true,
            true,
            weights,
            scales,
            staging,
            prefetch_q,
            0,
            false,
            Some(256 * gib),
            &explicit_disk,
        )
        .unwrap();
        assert!(!disk_on_256.auto_mapped_weights);
        assert_eq!(
            disk_on_256.cache_bytes,
            if cfg!(target_os = "linux") {
                64 * gib
            } else {
                4 * gib
            }
        );

        let explicit_ram = LoadOptions {
            embedding_table_storage: Some(crate::engram::Storage::Ram),
            ..Default::default()
        };
        let ram_plan = plan_engram_host_memory_for_host(
            true,
            true,
            weights,
            scales,
            staging,
            prefetch_q,
            0,
            false,
            Some(256 * gib),
            &explicit_ram,
        )
        .unwrap();
        assert_eq!(ram_plan.cache_bytes, 0);
        assert!(!ram_plan.prefetch_enabled);

        // Explicit `--embedding-table-cache-size` is always honored verbatim (including 0,
        // below-default, and above the 64 GiB auto cap).
        for explicit_bytes in [0u64, 2 * gib, 8 * gib, 96 * gib] {
            let opts = LoadOptions {
                embedding_table_cache_bytes: Some(explicit_bytes),
                ..Default::default()
            };
            let plan = plan_engram_host_memory_for_host(
                true,
                true,
                weights,
                scales,
                staging,
                prefetch_q,
                0,
                false,
                Some(192 * gib),
                &opts,
            )
            .unwrap();
            assert_eq!(plan.cache_bytes, explicit_bytes);
            assert_eq!(plan.prefetch_enabled, explicit_bytes != 0);
        }

        // Tight `--prefix-cache-memory` leaves zero surplus and falls back cleanly to 4 GiB.
        let mut huge_kv = LoadOptions::default();
        huge_kv.prefix_cache.memory_bytes = Some(192 * gib);
        let huge_kv_plan = plan_engram_host_memory_for_host(
            true,
            true,
            weights,
            scales,
            staging,
            prefetch_q,
            0,
            false,
            Some(256 * gib),
            &huge_kv,
        )
        .unwrap();
        assert!(!huge_kv_plan.auto_mapped_weights);
        assert_eq!(huge_kv_plan.cache_bytes, 4 * gib);

        // `--memory-limit`, integrated GPUs, and unknown (`None`) host RAM preserve baselines.
        let mem_limited = LoadOptions {
            memory_limit: Some(MemoryLimit::Bytes(128 * gib)),
            ..Default::default()
        };
        assert_eq!(
            plan_engram_host_memory_for_host(
                true,
                true,
                weights,
                scales,
                staging,
                prefetch_q,
                0,
                false,
                Some(192 * gib),
                &mem_limited,
            )
            .unwrap()
            .cache_bytes,
            4 * gib
        );
        assert_eq!(
            plan_engram_host_memory_for_host(
                true,
                true,
                weights,
                scales,
                staging,
                prefetch_q,
                0,
                true,
                Some(192 * gib),
                &defaults,
            )
            .unwrap()
            .cache_bytes,
            gib
        );
        assert_eq!(
            plan_engram_host_memory_for_host(
                true,
                true,
                weights,
                scales,
                staging,
                prefetch_q,
                0,
                false,
                None,
                &defaults,
            )
            .unwrap()
            .cache_bytes,
            4 * gib
        );

        // Smaller weight tables clamp the auto cache ceiling at `weight_bytes` (never below the
        // 4 GiB discrete floor).
        assert_eq!(
            auto_disk_engram_cache_bytes(
                10 * gib,
                scales,
                staging,
                prefetch_q,
                0,
                false,
                Some(192 * gib),
                &explicit_disk,
            ),
            if cfg!(target_os = "linux") {
                10 * gib
            } else {
                4 * gib
            }
        );
        assert_eq!(
            auto_disk_engram_cache_bytes(
                2 * gib,
                0,
                staging,
                prefetch_q,
                0,
                false,
                Some(192 * gib),
                &explicit_disk,
            ),
            4 * gib
        );

        // Overflowing prefix-cache memory or mapped host bytes fail safe to the 4 GiB baseline.
        let mut overflow_kv = LoadOptions::default();
        overflow_kv.prefix_cache.memory_bytes = Some(u64::MAX);
        assert_eq!(
            auto_disk_engram_cache_bytes(
                weights,
                scales,
                staging,
                prefetch_q,
                0,
                false,
                Some(192 * gib),
                &overflow_kv,
            ),
            4 * gib
        );
        assert_eq!(
            auto_disk_engram_cache_bytes(
                weights,
                scales,
                staging,
                prefetch_q,
                u64::MAX,
                false,
                Some(192 * gib),
                &defaults,
            ),
            4 * gib
        );

        // Disabling prefetch stops subtracting `prefetch_queue_bytes` from surplus.
        let no_prefetch = LoadOptions {
            no_embedding_table_prefetch: true,
            ..Default::default()
        };
        let with_pf = auto_disk_engram_cache_bytes(
            weights,
            scales,
            0,
            512 * mib,
            0,
            false,
            Some(64 * gib),
            &defaults,
        );
        let without_pf = auto_disk_engram_cache_bytes(
            weights,
            scales,
            0,
            512 * mib,
            0,
            false,
            Some(64 * gib),
            &no_prefetch,
        );
        if cfg!(target_os = "linux") {
            assert_eq!(with_pf, 12 * gib + 768 * mib);
            assert_eq!(without_pf, 13 * gib);
        } else {
            assert_eq!(with_pf, 4 * gib);
            assert_eq!(without_pf, 4 * gib);
        }
    }

    #[test]
    fn dedicated_host_snapshot_transfer_rows_reclaims_kv_pages_and_eliminates_vmm_handles() {
        // C1024-like DeepSeek V4.1 8-plane geometry at 2 MiB VMM granularity:
        // 3.04 MiB continuation row (`3_043_840 B`), 8 KV planes summing to `114_688 B/page`,
        // 256 active lanes/rank * width 8 => 2,049 execution rows, ~16.5 GiB total cache budget
        // (~6.0 GiB execution rows + ~10.5 GiB KV budget).
        let align = 2usize << 20;
        let row_bytes = 3_043_840u64;
        let plane_units: [(&str, u64); 8] = [
            ("kv_k_latent", 65_536),
            ("kv_v_latent", 32_768),
            ("kv_k_scale", 8_192),
            ("kv_v_scale", 4_096),
            ("kv_idx_k", 2_048),
            ("kv_idx_s", 1_024),
            ("kv_pe_0", 512),
            ("kv_pe_1", 512),
        ];
        let mut allocations = vec![Allocation {
            name: "state".into(),
            nbytes: 0,
            alignment: align,
            file: None,
            data_spans: vec![],
            sources: vec![],
            relocations: vec![],
            address: Some(0x1000_0000_0000),
            memory: Memory::Device,
            sizing: Some(Sizing {
                capacity: 0,
                unit_bytes: row_bytes,
                minimum: 0,
                maximum: 16_384,
            }),
        }];
        for (idx, (name, unit)) in plane_units.iter().enumerate() {
            allocations.push(Allocation {
                name: (*name).into(),
                nbytes: 0,
                alignment: align,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                address: Some(0x2000_0000_0000 + (idx as u64) * 0x10_0000_0000),
                memory: Memory::Device,
                sizing: Some(Sizing {
                    capacity: 1,
                    unit_bytes: *unit,
                    minimum: 0,
                    maximum: 200_000,
                }),
            });
        }
        let c1024_core = Core {
            resources: std::collections::HashMap::new(),
            events: vec![],
            architecture: [12, 0],
            modules: vec![],
            functions: vec![],
            graphs: vec![],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            strided_initializers: vec![],
            external_extents: vec![],
            allocations,
        };
        let active = 256u64;
        let width = 8u64;
        let execution = execution_row_count(active, width).unwrap();
        let exec_bytes = row_backing_bytes(&c1024_core, execution).unwrap();
        let kv_budget = (10_540u64) << 20; // ~10.29 GiB KV budget -> ~93k pages
        let total_budget = exec_bytes + kv_budget;
        let cores = [c1024_core];
        let budgets = [total_budget];

        // 1. Baseline VMM-aliased sizing: maps thousands of aliased snapshot slots across KV planes;
        //    carving 32 top-of-pool aliased transfer rows excludes `total_pages - min(alias.start)`.
        let (vmm_rows, vmm_pages, vmm_snapshots) =
            capacities(&cores, &budgets, active, width, 128, None, |_, _| Some(0)).unwrap();
        assert_eq!(vmm_rows, execution + vmm_snapshots);
        assert!(vmm_snapshots >= 2_500);
        let geo_vmm = cache_geometry(&cores[0], 128, vmm_rows, vmm_pages, None).unwrap();
        let alignments = vec![align as u64; plane_units.len()];
        let layout_vmm =
            super::super::cache_memory::Layout::new(&geo_vmm, execution, &alignments, align as u64)
                .unwrap();
        let plane_readers = vec![1u64; plane_units.len()];
        let vmm_handles = layout_vmm.handle_charge(1, &plane_readers).unwrap();
        let mut ranked_aliases: Vec<(bool, u32)> = layout_vmm
            .aliases
            .iter()
            .map(|r| (r.is_empty(), r.start))
            .collect();
        ranked_aliases.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        let vmm_usable_pages = ranked_aliases
            [..crate::execution::host_snapshot_overflow::MAX_TRANSFER_ROWS]
            .iter()
            .filter_map(|&(empty, start)| (!empty).then_some(start))
            .min()
            .unwrap_or(vmm_pages as u32) as u64;

        // 2. Dedicated unaliased transfer rows: physically backs `execution + 32` rows with zero
        //    VMM aliases, 1 contiguous chunk per KV plane, and 0 excluded KV pages.
        let transfer_rows = crate::execution::host_snapshot_overflow::MAX_TRANSFER_ROWS as u64;
        let (ded_rows, ded_pages, ded_snapshots) = capacities_with_transfer_rows(
            &cores,
            &budgets,
            active,
            width,
            128,
            None,
            Some(transfer_rows),
            |_, _| Some(0),
        )
        .unwrap();
        assert_eq!(ded_rows, execution + transfer_rows);
        assert_eq!(ded_snapshots, transfer_rows);
        let geo_ded = cache_geometry(&cores[0], 128, ded_rows, ded_pages, None).unwrap();
        let layout_ded =
            super::super::cache_memory::Layout::new(&geo_ded, ded_rows, &alignments, align as u64)
                .unwrap();
        layout_ded.verify_physical_invariants(&geo_ded, ded_rows);
        assert!(
            layout_ded.aliases.is_empty(),
            "dedicated transfer-row layout must create zero VMM aliases"
        );
        let ded_handles = layout_ded.handle_charge(1, &plane_readers).unwrap();
        let plane_nbytes: Vec<(String, usize)> = geo_ded
            .planes
            .iter()
            .map(|p| (p.name.clone(), (p.unit_bytes * ded_pages) as usize))
            .collect();
        let ded_plan = layout_ded.physical_plan(&geo_ded, &plane_nbytes);
        // Zero multi-VA KV aliases: every chunk mapping a KV plane has exactly 1 mapping.
        for chunk in &ded_plan.chunks {
            if chunk.mappings.iter().any(|(name, _, _)| name != "state") {
                assert_eq!(
                    chunk.mappings.len(),
                    1,
                    "dedicated mode must not alias any KV plane chunk into state_pool"
                );
            }
        }
        // Dedicated physical bytes fit strictly within total_budget.
        let ded_used = row_backing_bytes(&cores[0], ded_rows).unwrap()
            + bytes(&cores[0], 1, ded_pages).unwrap();
        assert!(ded_used <= total_budget);
        // Usable KV pages strictly increase over carved VMM aliases, and handle count collapses.
        assert!(
            ded_pages > vmm_usable_pages + 150,
            "expected >150 reclaimed KV pages/GPU, got ded={ded_pages} vs vmm_usable={vmm_usable_pages}"
        );
        assert!(
            vmm_handles >= 500 && ded_handles <= 25,
            "expected >20x VMM handle reduction, got vmm={vmm_handles} -> ded={ded_handles}"
        );
    }

    #[test]
    fn plan_dedicated_host_snapshot_transfer_rows_guards_topology_bindings_ram_and_memlock() {
        use super::super::protobuf::wire::{
            Buffer as WireBuffer, Execution, ExecutionGraph, InputBinding,
        };
        use crate::model::{
            ParallelismContract,
            contract::{GraphContract, GraphOperation, InputIndexing, ValueBinding, ValueSource},
        };

        let row_bytes = 3_043_840u64;
        let page_bytes = 128u64 * 1024;
        let make_core = |max_rows: u64, snap_batch: u64, rest_batch: u64, include_restore: bool| {
            let mut c = core(row_bytes, page_bytes, 100_000);
            c.allocations[0].sizing.as_mut().unwrap().maximum = max_rows;
            let mut graphs = vec![
                ExecutionGraph {
                    name: "decode".into(),
                    kind: "decode".into(),
                    batch_capacity: 64,
                    ..Default::default()
                },
                ExecutionGraph {
                    name: "snapshot".into(),
                    kind: "snapshot".into(),
                    batch_capacity: snap_batch,
                    input_bindings: vec![
                        InputBinding {
                            buffer_name: "state_dest".into(),
                            host_offset: 0,
                            nbytes: snap_batch * 8,
                        },
                        InputBinding {
                            buffer_name: "live_rows".into(),
                            host_offset: 512,
                            nbytes: 4,
                        },
                    ],
                    ..Default::default()
                },
            ];
            if include_restore {
                graphs.push(ExecutionGraph {
                    name: "restore".into(),
                    kind: "restore".into(),
                    batch_capacity: rest_batch,
                    input_bindings: vec![
                        InputBinding {
                            buffer_name: "state_src".into(),
                            host_offset: 0,
                            nbytes: rest_batch * 8,
                        },
                        InputBinding {
                            buffer_name: "live_rows".into(),
                            host_offset: 512,
                            nbytes: 4,
                        },
                    ],
                    ..Default::default()
                });
            }
            c.execution = Some(Execution {
                buffers: vec![
                    WireBuffer {
                        name: "state_pool".into(),
                        dtype: "uint8".into(),
                        shape: vec![1, row_bytes],
                        strides: vec![row_bytes, 1],
                        nbytes: row_bytes,
                        reference: None,
                        ..Default::default()
                    },
                    WireBuffer {
                        name: "state_dest".into(),
                        dtype: "int64".into(),
                        shape: vec![snap_batch.max(64)],
                        strides: vec![1],
                        nbytes: snap_batch.max(64) * 8,
                        ..Default::default()
                    },
                    WireBuffer {
                        name: "state_src".into(),
                        dtype: "int64".into(),
                        shape: vec![rest_batch.max(64)],
                        strides: vec![1],
                        nbytes: rest_batch.max(64) * 8,
                        ..Default::default()
                    },
                    WireBuffer {
                        name: "live_rows".into(),
                        dtype: "int32".into(),
                        shape: vec![1],
                        strides: vec![1],
                        nbytes: 4,
                        ..Default::default()
                    },
                ],
                graphs,
                ..Default::default()
            });
            c
        };

        let make_binding =
            |buffer: &str, source: ValueSource, indexing: InputIndexing| ValueBinding {
                buffer: buffer.into(),
                source,
                indexing,
                value_offset: 0,
                padding: 0,
                tensor: buffer.into(),
                parameter: String::new(),
            };
        let mut contract = crate::model::testing::metadata();
        contract.graphs = vec![
            GraphContract {
                graph: "decode".into(),
                kind: GraphOperation::Decode,
                inputs: vec![],
                state: vec![],
                state_rows_per_request: 1,
                draft_cursor: None,
                embedding_tables: vec![],
                pending_token: None,
                tuned_bindings: vec![],
            },
            GraphContract {
                graph: "snapshot".into(),
                kind: GraphOperation::Snapshot,
                inputs: vec![
                    make_binding(
                        "state_dest",
                        ValueSource::SnapshotStateRow,
                        InputIndexing::SubmissionRow,
                    ),
                    make_binding("live_rows", ValueSource::LiveRows, InputIndexing::Scalar),
                ],
                state: vec![],
                state_rows_per_request: 1,
                draft_cursor: None,
                embedding_tables: vec![],
                pending_token: None,
                tuned_bindings: vec![],
            },
            GraphContract {
                graph: "restore".into(),
                kind: GraphOperation::Restore,
                inputs: vec![
                    make_binding(
                        "state_src",
                        ValueSource::PrefixStateRow,
                        InputIndexing::SubmissionRow,
                    ),
                    make_binding("live_rows", ValueSource::LiveRows, InputIndexing::Scalar),
                ],
                state: vec![],
                state_rows_per_request: 1,
                draft_cursor: None,
                embedding_tables: vec![],
                pending_token: None,
                tuned_bindings: vec![],
            },
        ];

        let dp_ep = ParallelismContract::DpEp {
            world_size: 4,
            ep_hetero_recv_tokens: 8192,
            ep_max_local_tokens: 4096,
            dp_ep_narrow_max_fleet_concurrency: 0,
        };
        let cores: Vec<Core> = (0..4).map(|_| make_core(4096, 64, 64, true)).collect();
        let ample_ram = Some(256u64 << 30);

        // 1. Valid 4-rank discrete DP-EP with 64-wide graphs caps at MAX_TRANSFER_ROWS (32).
        //    Note: since min_required_batch = 64 > MAX_TRANSFER_ROWS (32) when ONLY b64 exists,
        //    verify that first: single b64 without a <=32 graph must fail closed!
        assert_eq!(
            plan_dedicated_host_snapshot_transfer_rows(
                &cores,
                &contract,
                dp_ep,
                false,
                false,
                256,
                1,
                16_384,
                ample_ram,
                |_, _| true,
            ),
            None,
            "min_required_batch (64) > MAX_TRANSFER_ROWS (32) must decline"
        );

        // With 32-wide Snapshot/Restore graphs, activates with 32 dedicated transfer rows and
        // carries the validated `state_pool` row stride forward.
        let cores32: Vec<Core> = (0..4).map(|_| make_core(4096, 32, 32, true)).collect();
        assert_eq!(
            plan_dedicated_host_snapshot_transfer_rows(
                &cores32,
                &contract,
                dp_ep,
                false,
                false,
                256,
                1,
                16_384,
                ample_ram,
                |_, _| true,
            ),
            Some(DedicatedHostSnapshotPlan {
                transfer_rows: 32,
                row_bytes: row_bytes as usize,
            })
        );

        // 2. Rejects TP, cluster, integrated GPU, tight memlock, low RAM, minimum_pages < active,
        //    missing Restore, and small extent.
        assert_eq!(
            plan_dedicated_host_snapshot_transfer_rows(
                &cores32,
                &contract,
                ParallelismContract::Tp,
                false,
                false,
                256,
                1,
                16_384,
                ample_ram,
                |_, _| true,
            ),
            None
        );
        assert_eq!(
            plan_dedicated_host_snapshot_transfer_rows(
                &cores32,
                &contract,
                dp_ep,
                true,
                false,
                256,
                1,
                16_384,
                ample_ram,
                |_, _| true,
            ),
            None
        );
        assert_eq!(
            plan_dedicated_host_snapshot_transfer_rows(
                &cores32,
                &contract,
                dp_ep,
                false,
                true,
                256,
                1,
                16_384,
                ample_ram,
                |_, _| true,
            ),
            None
        );
        assert_eq!(
            plan_dedicated_host_snapshot_transfer_rows(
                &cores32,
                &contract,
                dp_ep,
                false,
                false,
                256,
                1,
                16_384,
                ample_ram,
                |_, _| false,
            ),
            None
        );
        assert_eq!(
            plan_dedicated_host_snapshot_transfer_rows(
                &cores32,
                &contract,
                dp_ep,
                false,
                false,
                256,
                1,
                16_384,
                Some(128u64 << 20),
                |_, _| true,
            ),
            None
        );
        assert_eq!(
            plan_dedicated_host_snapshot_transfer_rows(
                &cores32,
                &contract,
                dp_ep,
                false,
                false,
                256,
                1,
                128,
                ample_ram,
                |_, _| true,
            ),
            None,
            "minimum_pages (128) < active (256) must decline to match HostSnapshotPlan::plan"
        );
        let no_restore: Vec<Core> = (0..4).map(|_| make_core(4096, 32, 32, false)).collect();
        assert_eq!(
            plan_dedicated_host_snapshot_transfer_rows(
                &no_restore,
                &contract,
                dp_ep,
                false,
                false,
                256,
                1,
                16_384,
                ample_ram,
                |_, _| true,
            ),
            None
        );
        let tight_extent: Vec<Core> = (0..4).map(|_| make_core(260, 32, 32, true)).collect();
        assert_eq!(
            plan_dedicated_host_snapshot_transfer_rows(
                &tight_extent,
                &contract,
                dp_ep,
                false,
                false,
                256,
                1,
                16_384,
                ample_ram,
                |_, _| true,
            ),
            None
        );

        // 3. Rejects non-Snapshot/Restore graph binding PrefixStateRow.
        let mut bad_contract = contract.clone();
        bad_contract.graphs[0].inputs.push(make_binding(
            "state_src",
            ValueSource::PrefixStateRow,
            InputIndexing::SubmissionRow,
        ));
        assert_eq!(
            plan_dedicated_host_snapshot_transfer_rows(
                &cores32,
                &bad_contract,
                dp_ep,
                false,
                false,
                256,
                1,
                16_384,
                ample_ram,
                |_, _| true,
            ),
            None
        );

        // 4. Rejects contract-vs-boot `state_rows_per_request` mismatch (width=8 != contract_width=1)
        //    AND rejects an unretained contract graph excluded from `cores[*].execution` with a
        //    larger `state_rows_per_request` (which `HostSnapshotPlan::plan` would reject via
        //    `scheduler_capabilities` over full `config.contract.graphs`).
        assert_eq!(
            plan_dedicated_host_snapshot_transfer_rows(
                &cores32,
                &contract,
                dp_ep,
                false,
                false,
                256,
                8,
                16_384,
                ample_ram,
                |_, _| true,
            ),
            None
        );
        let mut unretained_wider_contract = contract.clone();
        unretained_wider_contract.graphs.push(GraphContract {
            graph: "excluded_wide_verify".into(),
            kind: GraphOperation::Decode,
            inputs: vec![],
            state: vec![],
            state_rows_per_request: 8,
            draft_cursor: None,
            embedding_tables: vec![],
            pending_token: None,
            tuned_bindings: vec![],
        });
        assert_eq!(
            plan_dedicated_host_snapshot_transfer_rows(
                &cores32,
                &unretained_wider_contract,
                dp_ep,
                false,
                false,
                256,
                1,
                16_384,
                ample_ram,
                |_, _| true,
            ),
            None,
            "excluded wider graph in unretained prepared contract must decline dedicated rows"
        );

        // 5. Rejects small row/page ratio (< MIN_ALIAS_PAGES_TO_ACTIVATE = 8).
        let mut small_row_cores: Vec<Core> =
            (0..4).map(|_| make_core(4096, 32, 32, true)).collect();
        for c in &mut small_row_cores {
            c.allocations[0].sizing.as_mut().unwrap().unit_bytes = 4 * page_bytes;
            let sp = c
                .execution
                .as_mut()
                .unwrap()
                .buffers
                .iter_mut()
                .find(|b| b.name == "state_pool")
                .unwrap();
            sp.shape[1] = 4 * page_bytes;
            sp.strides[0] = 4 * page_bytes;
            sp.nbytes = 4 * page_bytes;
        }
        assert_eq!(
            plan_dedicated_host_snapshot_transfer_rows(
                &small_row_cores,
                &contract,
                dp_ep,
                false,
                false,
                256,
                1,
                16_384,
                ample_ram,
                |_, _| true,
            ),
            None
        );

        // 6. Boot/`size_caches`-level contract pruning seam: `BootContractSet::for_cores` prunes
        //    `"excluded_wide_verify"` out of `retained` (`width == 1`), while
        //    `plan_boot_dedicated_host_snapshot` must pass `boot_contracts.prepared` (not
        //    `retained`) to the planner so the excluded wider graph still declines dedicated rows.
        //    Passing `&boot_contracts.retained` instead would return `Some(32)` and fail here.
        let ample_vram = vec![32u64 << 30; 4];
        let exec_rows = execution_row_count(256, 1).unwrap();
        let retained_ok = BootContractSet::for_cores(&cores32, &contract).unwrap();
        assert_eq!(retained_ok.width, 1);
        assert_eq!(
            plan_boot_dedicated_host_snapshot(
                &cores32,
                &retained_ok,
                dp_ep,
                false,
                false,
                256,
                exec_rows,
                16_384,
                16_384,
                false,
                &ample_vram,
                &[],
                ample_ram,
                |_, _| true,
            ),
            Some(DedicatedHostSnapshotPlan {
                transfer_rows: 32,
                row_bytes: row_bytes as usize,
            })
        );
        // Tight VRAM fails the boot-stage VRAM-fit filter cleanly.
        let tight_vram = vec![64u64 << 20; 4];
        assert_eq!(
            plan_boot_dedicated_host_snapshot(
                &cores32,
                &retained_ok,
                dp_ep,
                false,
                false,
                256,
                exec_rows,
                16_384,
                16_384,
                false,
                &tight_vram,
                &[],
                ample_ram,
                |_, _| true,
            ),
            None
        );
        // With an excluded wider graph in `prepared`, `retained` drops it (`width == 1`),
        // yet `plan_boot_dedicated_host_snapshot` must still decline via `prepared`.
        let pruned_wider =
            BootContractSet::for_cores(&cores32, &unretained_wider_contract).unwrap();
        assert_eq!(pruned_wider.width, 1);
        assert!(
            !pruned_wider
                .retained
                .graphs
                .iter()
                .any(|g| g.graph == "excluded_wide_verify")
        );
        assert_eq!(
            plan_boot_dedicated_host_snapshot(
                &cores32,
                &pruned_wider,
                dp_ep,
                false,
                false,
                256,
                exec_rows,
                16_384,
                16_384,
                false,
                &ample_vram,
                &[],
                ample_ram,
                |_, _| true,
            ),
            None,
            "size_caches boot planner must pass unretained prepared contract, not pruned retained contract"
        );
    }

    #[test]
    fn boot_planner_dedicated_geometry_round_trips_through_host_snapshot_plan() {
        use super::super::protobuf::wire::{
            Buffer as WireBuffer, Execution, ExecutionGraph, InputBinding,
        };
        use crate::execution::{
            BufferDescriptor, Dtype, ExecutionManifest, GraphDescriptor, GraphKind,
            InputBinding as ManifestBinding, SamplingMode,
            host_snapshot_overflow::HostSnapshotPlan,
        };
        use crate::model::{
            ModelConfig, ParallelismContract, SamplingParameters,
            contract::{GraphContract, GraphOperation, InputIndexing, ValueBinding, ValueSource},
        };
        use crate::scheduler::SchedulerLimits;
        use flare_selene::{CacheGeometry, Plane};

        let row_bytes = 3_043_840u64;
        let page_bytes = 128u64 * 1024;
        let active = 256u64;
        let width = 1u64;
        let page_tokens = 128u64;
        let minimum_pages = minimum_kv_pages(active, page_tokens, None).unwrap();
        let ample_ram = Some(256u64 << 30);
        let dp_ep = ParallelismContract::DpEp {
            world_size: 4,
            ep_hetero_recv_tokens: 12_288,
            ep_max_local_tokens: 4_096,
            dp_ep_narrow_max_fleet_concurrency: 32,
        };

        let make_binding =
            |buffer: &str, source: ValueSource, indexing: InputIndexing| ValueBinding {
                buffer: buffer.into(),
                source,
                indexing,
                value_offset: 0,
                padding: 0,
                tensor: buffer.into(),
                parameter: String::new(),
            };
        let mut contract = crate::model::testing::metadata();
        contract.graphs = vec![
            GraphContract {
                graph: "decode".into(),
                kind: GraphOperation::Decode,
                inputs: vec![],
                state: vec![],
                state_rows_per_request: 1,
                draft_cursor: None,
                embedding_tables: vec![],
                pending_token: None,
                tuned_bindings: vec![],
            },
            GraphContract {
                graph: "narrow_decode".into(),
                kind: GraphOperation::Decode,
                inputs: vec![],
                state: vec![],
                state_rows_per_request: 1,
                draft_cursor: None,
                embedding_tables: vec![],
                pending_token: None,
                tuned_bindings: vec![],
            },
            GraphContract {
                graph: "snapshot_b32".into(),
                kind: GraphOperation::Snapshot,
                inputs: vec![
                    make_binding(
                        "state_dest",
                        ValueSource::SnapshotStateRow,
                        InputIndexing::SubmissionRow,
                    ),
                    make_binding("live_rows", ValueSource::LiveRows, InputIndexing::Scalar),
                ],
                state: vec![],
                state_rows_per_request: 1,
                draft_cursor: None,
                embedding_tables: vec![],
                pending_token: None,
                tuned_bindings: vec![],
            },
            GraphContract {
                graph: "restore_b32".into(),
                kind: GraphOperation::Restore,
                inputs: vec![
                    make_binding(
                        "state_src",
                        ValueSource::PrefixStateRow,
                        InputIndexing::SubmissionRow,
                    ),
                    make_binding("live_rows", ValueSource::LiveRows, InputIndexing::Scalar),
                ],
                state: vec![],
                state_rows_per_request: 1,
                draft_cursor: None,
                embedding_tables: vec![],
                pending_token: None,
                tuned_bindings: vec![],
            },
        ];

        let wire_graphs = vec![
            ExecutionGraph {
                name: "decode".into(),
                kind: "decode".into(),
                batch_capacity: 64,
                ..Default::default()
            },
            ExecutionGraph {
                name: "narrow_decode".into(),
                kind: "decode".into(),
                batch_capacity: 8,
                ..Default::default()
            },
            ExecutionGraph {
                name: "snapshot_b32".into(),
                kind: "snapshot".into(),
                batch_capacity: 32,
                input_bindings: vec![
                    InputBinding {
                        buffer_name: "state_dest".into(),
                        host_offset: 0,
                        nbytes: 32 * 8,
                    },
                    InputBinding {
                        buffer_name: "live_rows".into(),
                        host_offset: 512,
                        nbytes: 4,
                    },
                ],
                ..Default::default()
            },
            ExecutionGraph {
                name: "restore_b32".into(),
                kind: "restore".into(),
                batch_capacity: 32,
                input_bindings: vec![
                    InputBinding {
                        buffer_name: "state_src".into(),
                        host_offset: 0,
                        nbytes: 32 * 8,
                    },
                    InputBinding {
                        buffer_name: "live_rows".into(),
                        host_offset: 512,
                        nbytes: 4,
                    },
                ],
                ..Default::default()
            },
        ];
        let cores: Vec<Core> = (0..4)
            .map(|_| {
                let mut c = core(row_bytes, page_bytes, 100_000);
                c.allocations[0].sizing.as_mut().unwrap().maximum = 4_096;
                c.execution = Some(Execution {
                    buffers: vec![
                        WireBuffer {
                            name: "state_pool".into(),
                            dtype: "uint8".into(),
                            shape: vec![1, row_bytes],
                            strides: vec![row_bytes, 1],
                            nbytes: row_bytes,
                            ..Default::default()
                        },
                        WireBuffer {
                            name: "state_dest".into(),
                            dtype: "int64".into(),
                            shape: vec![32],
                            strides: vec![1],
                            nbytes: 32 * 8,
                            ..Default::default()
                        },
                        WireBuffer {
                            name: "state_src".into(),
                            dtype: "int64".into(),
                            shape: vec![32],
                            strides: vec![1],
                            nbytes: 32 * 8,
                            ..Default::default()
                        },
                        WireBuffer {
                            name: "live_rows".into(),
                            dtype: "int32".into(),
                            shape: vec![1],
                            strides: vec![1],
                            nbytes: 4,
                            ..Default::default()
                        },
                    ],
                    graphs: wire_graphs.clone(),
                    ..Default::default()
                });
                c
            })
            .collect();

        // 1. Run boot-time dedicated row planning and physical capacity sizing.
        let planned = plan_dedicated_host_snapshot_transfer_rows(
            &cores,
            &contract,
            dp_ep,
            false,
            false,
            active,
            width,
            minimum_pages,
            ample_ram,
            |_, _| true,
        )
        .expect("boot planner must approve dedicated transfer rows");
        let planned_transfer = planned.transfer_rows;
        assert_eq!(planned_transfer, 32);
        assert_eq!(planned.row_bytes, row_bytes as usize);

        let budget_per_gpu = 16u64 << 30;
        let (rows, pages, snapshots) = capacities_with_transfer_rows(
            &cores,
            &[budget_per_gpu; 4],
            active,
            width,
            page_tokens,
            None,
            Some(planned_transfer),
            |_, _| Some(0),
        )
        .expect("dedicated capacity sizing must succeed");
        let execution = 1 + active * width;
        assert_eq!(rows, execution + planned_transfer);
        assert_eq!(snapshots, planned_transfer);
        assert!(pages >= active);

        // 2. Publish exact boot-sized `(ModelConfig, ExecutionManifest)` and drive it directly
        //    through `HostSnapshotPlan::plan` and `HostSnapshotPlan::plan_required`.
        let config = ModelConfig {
            completion_token_capacity: 16,
            max_top_logprobs: 0,
            logprob_token_id_capacity: 0,
            prepared_sequence_tokens: 2048,
            contract: contract.clone(),
            identity: [2; 32],
            model_id: "round-trip-dsv41".into(),
            limits: SchedulerLimits {
                request_slots: active as usize,
                max_active: active as usize,
                max_sequence_tokens: 2048,
                prefill_chunk_size: 512,
                pages: pages as u32,
                snapshots: snapshots as u32,
            },
            eos_token_ids: vec![1],
            sampling_ranges: Default::default(),
            sampling_defaults: SamplingParameters::default(),
            max_new_tokens: 256,
            speculative_widths: Vec::new(),
            speculative_fixed_width: None,
            speculative_token_capacity: 512,
            decode_weight_bytes: 0,
            parallelism: dp_ep,
        };
        let manifest = ExecutionManifest {
            engram: None,
            collectives: None,
            async_transfers: None,
            cache: Some(CacheGeometry {
                placement: Default::default(),
                codec_fields: Vec::new(),
                snapshot_pages: vec![0..0; snapshots as usize],
                page_tokens,
                page_capacity: pages,
                row_capacity: rows,
                row: Plane {
                    name: "state_pool".into(),
                    address: 0x1000_0000,
                    unit_bytes: row_bytes,
                },
                planes: vec![Plane {
                    name: "kv_plane".into(),
                    address: 0x3000_0000,
                    unit_bytes: page_bytes,
                }],
            }),
            offload: None,
            abi_version: 1,
            completion_token_capacity: config.completion_token_capacity,
            context: 0,
            device: 0,
            max_active: active as usize,
            input_frame_bytes: 1024,
            async_transfer_channels: 0,
            queued_upload_module: None,
            buffers: vec![
                BufferDescriptor {
                    name: "state_pool".into(),
                    address: 0x1000_0000,
                    dtype: Dtype::Uint8,
                    shape: vec![rows as usize, row_bytes as usize],
                    strides: vec![row_bytes as usize, 1],
                    nbytes: (rows * row_bytes) as usize,
                },
                BufferDescriptor {
                    name: "state_dest".into(),
                    address: 0x2000_0000,
                    dtype: Dtype::Int64,
                    shape: vec![32],
                    strides: vec![1],
                    nbytes: 32 * 8,
                },
                BufferDescriptor {
                    name: "state_src".into(),
                    address: 0x2000_1000,
                    dtype: Dtype::Int64,
                    shape: vec![32],
                    strides: vec![1],
                    nbytes: 32 * 8,
                },
                BufferDescriptor {
                    name: "live_rows".into(),
                    address: 0x2000_2000,
                    dtype: Dtype::Int32,
                    shape: vec![1],
                    strides: vec![1],
                    nbytes: 4,
                },
            ],
            graphs: wire_graphs
                .iter()
                .map(|g| GraphDescriptor {
                    confidence_width: 0,
                    draft_tokens: 0,
                    name: g.name.clone(),
                    kind: GraphKind::try_from(g.kind.as_str()).unwrap(),
                    sampling_mode: SamplingMode::General,
                    handle: 1,
                    batch_capacity: g.batch_capacity as usize,
                    token_capacity: 1,
                    packed_token_capacity: 0,
                    prefill_capacity: 0,
                    estimated_duration_ns: 0,
                    input_bindings: g
                        .input_bindings
                        .iter()
                        .map(|b| ManifestBinding {
                            buffer_name: b.buffer_name.clone(),
                            host_offset: b.host_offset as usize,
                            nbytes: b.nbytes as usize,
                        })
                        .collect(),
                    tuned_bindings: vec![],
                })
                .collect(),
            peer_copy_graphs: vec![],
            tuning_graphs: vec![],
            persistent_workers: vec![],
        };

        let host_plan = HostSnapshotPlan::plan_required(&config, &manifest, ample_ram)
            .expect("boot-planned dedicated geometry must satisfy HostSnapshotPlan::plan_required")
            .expect("dedicated geometry must produce an active HostSnapshotPlan");
        assert!(host_plan.is_dedicated_unaliased());
        assert_eq!(host_plan.execution_rows, execution as u32);
        assert_eq!(host_plan.physical_rows, rows as u32);
        assert_eq!(host_plan.transfer_state_rows.len(), snapshots as usize);
        assert_eq!(
            host_plan.usable_kv_pages, pages as u32,
            "dedicated transfer rows must leave 100% of boot-sized KV pages usable"
        );
        assert_eq!(
            host_plan.transfer_state_rows,
            (execution as u32..rows as u32).collect::<Vec<_>>()
        );
    }

    #[cfg(all(unix, target_os = "linux"))]
    #[test]
    fn auto_disk_engram_plan_wires_cleanly_into_private_and_shared_row_caches() {
        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        let weights_row = 256usize;
        let scales_row = 32usize;
        let num_rows = 16_384usize;
        let weight_bytes = (num_rows * weights_row) as u64;
        let scale_bytes = (num_rows * scales_row) as u64;

        // Wire `plan_engram_host_memory_for_host` -> `plan_group_row_cache_budgets` ->
        // `CachedReader::{new, new_shared}` across both auto-sized budgets (capped by
        // `weight_bytes` on small tables, or scaling on multi-GiB budgets with explicit
        // caps) and tiny explicit budgets for both 1-group (Private) and 4-group (Shared).
        for (avail_gib, explicit_cache, sim_weight_bytes) in [
            (64u64, Some(2 * mib), weight_bytes),
            (64, Some(8 * mib), weight_bytes),
            (64, None, 100 * gib),
        ] {
            let options = LoadOptions {
                embedding_table_cache_bytes: explicit_cache,
                ..Default::default()
            };
            let plan = plan_engram_host_memory_for_host(
                true,
                true,
                sim_weight_bytes,
                scale_bytes,
                8 * mib,
                64 * mib,
                0,
                false,
                Some(avail_gib * gib),
                &options,
            )
            .unwrap();
            assert!(!plan.auto_mapped_weights);
            assert!(plan.cache_bytes > 0);
            // Cap wired test table allocation to 16 MiB so the CPU unit test stays fast and light
            // while still asserting that `plan.cache_bytes` feeds through both Private and Shared
            // constructors cleanly without under-sizing a 4-way cache set.
            let wired_budget = plan.cache_bytes.min(16 * mib);

            let priv_committed = crate::engram::verify_plan_budget_wiring(
                num_rows,
                weights_row,
                scales_row,
                128,
                1,
                wired_budget,
            )
            .unwrap();
            assert!(
                priv_committed > 0 && priv_committed <= wired_budget,
                "private committed {priv_committed} out of bounds for budget {wired_budget}"
            );

            let shared_committed = crate::engram::verify_plan_budget_wiring(
                num_rows,
                weights_row,
                scales_row,
                128,
                4,
                wired_budget,
            )
            .unwrap();
            assert!(
                shared_committed > 0 && shared_committed <= wired_budget,
                "shared committed {shared_committed} out of bounds for budget {wired_budget}"
            );
        }

        // Verify an explicit budget too small for a 4-way cache set / miss workspace fails cleanly.
        assert!(
            crate::engram::verify_plan_budget_wiring(num_rows, weights_row, scales_row, 128, 4, 1024)
                .is_err()
        );
    }
}
