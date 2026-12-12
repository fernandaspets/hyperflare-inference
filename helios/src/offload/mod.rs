/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Host retention of published prefix checkpoints in registered memory and on disk.
//!
//! A GPU prefix checkpoint owns its tail pages, the complete cache pages since its
//! parent, and one continuation-state row. The host store copies those bytes out
//! at publication and copies them back into free GPU
//! ids when a later request matches a checkpoint the GPU no longer holds. The
//! restored bytes are published as an ordinary GPU checkpoint, so the model
//! worker, the scheduler, and the recipes see no difference between a checkpoint
//! produced by prefill and one restored from the host.
//!
#[cfg(all(test, feature = "runtime-core"))]
mod gpu_tests;
pub mod copy_gate;
#[cfg(feature = "runtime-core")]
pub(crate) mod pool;
mod registrar;
pub mod shard;
pub mod transfer;
#[cfg(test)]
pub(crate) use transfer::GpuRankCodec;

pub use copy_gate::{CopyEngineGate, OffloadPriority, PeerGraphGuard, PeerGraphLeases};

pub use flare_selene::pool::{PoolOptions, parse_pool_address};
use flare_selene::{CacheGeometry, HostStore};

use crate::Result;

pub use flare_selene::offload::{
    KvCompression, PrefixCacheOffload, Preparation, PrepareInputs, PrepareTimings, Prepared,
    Resolved, Shared, input_memory_bytes, parse_drain_on_shutdown, parse_max_age, parse_size,
};

/// Resolves continuation-state row indices to CUDA UVA-accessible addresses when
/// cached snapshot rows live in pinned host-DRAM overflow storage rather than
/// GPU `state_pool`.
pub trait RowAddressResolver: Send + Sync {
    /// Returns `Ok(Some(device_address))` for a virtual host-overflow row index,
    /// `Ok(None)` when the row lives in GPU `state_pool` (`1..execution_rows`),
    /// or `Err` when the row index is out of range.
    fn resolve_row_address(&self, row_index: u64) -> flare_selene::Result<Option<u64>>;
    /// Number of physical execution rows (`1 + max_active * state_rows_per_request`).
    fn execution_rows(&self) -> u32;
    /// Number of allocated virtual host-snapshot rows starting at `execution_rows`.
    fn host_rows(&self) -> u32;
    /// Usable KV page count after excluding any VMM-aliased transfer scratch rows.
    fn usable_kv_pages(&self) -> u32;
    /// Byte stride of one continuation-state row.
    fn row_bytes(&self) -> usize;
}

#[derive(Clone, Debug)]
pub struct Binding {
    inner: flare_selene::offload::Binding,
    gpu_cubins: Vec<std::sync::Arc<Vec<u8>>>,
    copy_gate: Option<std::sync::Arc<CopyEngineGate>>,
}

impl Binding {
    pub(crate) fn new(
        inner: flare_selene::offload::Binding,
        gpu_cubins: Vec<std::sync::Arc<Vec<u8>>>,
        copy_gate: Option<std::sync::Arc<CopyEngineGate>>,
    ) -> Self {
        Self {
            inner,
            gpu_cubins,
            copy_gate,
        }
    }

    pub(crate) fn copy_gate(&self) -> Option<std::sync::Arc<CopyEngineGate>> {
        self.copy_gate.clone()
    }

    pub fn inputs(&self) -> Option<flare_selene::input::InputStore> {
        self.inner.inputs()
    }

    pub fn rank(&self) -> usize {
        self.inner.rank()
    }

    pub fn shares(&self, other: &Self) -> bool {
        self.inner.shares(&other.inner)
    }

    pub fn sharded(&self) -> bool {
        self.inner.sharded()
    }

    pub fn has_pool(&self) -> bool {
        self.inner.has_pool()
    }

    pub fn geometry_ranks(&self) -> Option<usize> {
        self.inner.geometry_ranks()
    }

    pub fn is_data_parallel_shared(&self) -> bool {
        self.inner.is_data_parallel_shared()
    }

    /// Whether this prepared store can serve ranks running in separate processes:
    /// either mirrored disk shards or a joined multi-host pool-only client with
    /// the exact expected number of peer ranks.
    pub fn supports_rank_processes(&self, peer_count: usize) -> bool {
        self.inner.supports_rank_processes(peer_count)
    }

    pub fn take(&self) -> Option<(Prepared, Vec<std::sync::Arc<Vec<u8>>>)> {
        self.inner
            .take()
            .map(|prepared| (prepared, self.gpu_cubins.clone()))
    }
}

pub fn prepare_with_inputs(
    options: &PrefixCacheOffload,
    identity: [u8; 32],
    geometry: Vec<CacheGeometry>,
    contexts: Vec<(usize, i32)>,
    inputs: PrepareInputs,
) -> Result<Preparation> {
    prepare_with_inputs_budget(options, identity, geometry, contexts, inputs, None)
}

pub fn prepare_with_inputs_budget(
    options: &PrefixCacheOffload,
    identity: [u8; 32],
    geometry: Vec<CacheGeometry>,
    contexts: Vec<(usize, i32)>,
    inputs: PrepareInputs,
    host_budget: Option<u64>,
) -> Result<Preparation> {
    prepare_with_inputs_budget_with_progress(
        options,
        identity,
        geometry,
        contexts,
        inputs,
        host_budget,
        |_| {},
    )
}

pub use flare_selene::offload::ScanObserver;

pub fn prepare_with_inputs_budget_with_progress(
    options: &PrefixCacheOffload,
    identity: [u8; 32],
    geometry: Vec<CacheGeometry>,
    contexts: Vec<(usize, i32)>,
    inputs: PrepareInputs,
    host_budget: Option<u64>,
    on_step: impl FnMut(&str),
) -> Result<Preparation> {
    prepare_with_inputs_budget_with_scan_progress(
        options,
        identity,
        geometry,
        contexts,
        inputs,
        host_budget,
        on_step,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn prepare_with_inputs_budget_with_scan_progress(
    options: &PrefixCacheOffload,
    identity: [u8; 32],
    geometry: Vec<CacheGeometry>,
    contexts: Vec<(usize, i32)>,
    inputs: PrepareInputs,
    host_budget: Option<u64>,
    on_step: impl FnMut(&str),
    scan_observer: Option<std::sync::Arc<dyn ScanObserver>>,
) -> Result<Preparation> {
    Ok(flare_selene::offload::prepare_with_inputs_budget_with_scan_progress(
        options,
        identity,
        geometry,
        contexts,
        inputs,
        host_budget,
        &registrar::CudaRegistrar,
        on_step,
        scan_observer,
    )?)
}

#[allow(clippy::too_many_arguments)]
pub fn prepare_shared_dp_ep_with_scan_progress(
    options: &PrefixCacheOffload,
    identity: [u8; 32],
    geometry: Vec<CacheGeometry>,
    contexts: Vec<(usize, i32)>,
    inputs: PrepareInputs,
    host_budget: Option<u64>,
    on_step: impl FnMut(&str),
    scan_observer: Option<std::sync::Arc<dyn ScanObserver>>,
) -> Result<Preparation> {
    Ok(flare_selene::offload::prepare_shared_dp_ep_with_scan_progress(
        options,
        identity,
        geometry,
        contexts,
        inputs,
        host_budget,
        &registrar::CudaRegistrar,
        on_step,
        scan_observer,
    )?)
}

pub fn open(
    prepared: Prepared,
    gpu_cubins: Vec<std::sync::Arc<Vec<u8>>>,
    copy_gate: Option<std::sync::Arc<CopyEngineGate>>,
) -> Result<Box<dyn HostStore>> {
    open_with_row_resolver(prepared, gpu_cubins, copy_gate, None)
}

fn apply_row_resolver_to_geometry(
    geom: &mut CacheGeometry,
    resolver: &dyn RowAddressResolver,
) -> Result<()> {
    let expected_row_bytes = u64::try_from(resolver.row_bytes())
        .map_err(|_| "host snapshot row byte stride exceeds u64")?;
    if geom.row.unit_bytes != expected_row_bytes {
        return Err(format!(
            "host snapshot row stride ({expected_row_bytes} bytes) disagrees with prefix store geometry ({} bytes)",
            geom.row.unit_bytes
        )
        .into());
    }
    geom.page_capacity = geom.page_capacity.min(u64::from(resolver.usable_kv_pages()));
    geom.row_capacity = u64::from(resolver.execution_rows())
        .checked_add(u64::from(resolver.host_rows()))
        .ok_or("host snapshot row capacity overflow")?;
    Ok(())
}

pub fn open_with_row_resolver(
    mut prepared: Prepared,
    gpu_cubins: Vec<std::sync::Arc<Vec<u8>>>,
    copy_gate: Option<std::sync::Arc<CopyEngineGate>>,
    row_resolver: Option<std::sync::Arc<dyn RowAddressResolver>>,
) -> Result<Box<dyn HostStore>> {
    if let Some(resolver) = row_resolver.as_ref() {
        if prepared.geometry.len() != 1 {
            return Err(
                "host snapshot row resolver requires a single-rank host prefix store".into(),
            );
        }
        apply_row_resolver_to_geometry(&mut prepared.geometry[0], resolver.as_ref())?;
    }
    Ok(flare_selene::offload::open(
        prepared,
        &transfer::Copiers::with_gate_and_row_resolver(gpu_cubins, copy_gate, row_resolver),
    )?)
}

/// Opens one shared single-rank-layout local host prefix store for `world_size`
/// DP-EP ranks, wiring each rank's optional host-snapshot `RowAddressResolver`
/// onto that rank's CUDA transfer worker and returning one `Send` handle per rank.
pub fn open_shared_dp_ep(
    mut prepared: Prepared,
    gpu_cubins: Vec<std::sync::Arc<Vec<u8>>>,
    copy_gate: Option<std::sync::Arc<CopyEngineGate>>,
    row_resolvers: Vec<Option<std::sync::Arc<dyn RowAddressResolver>>>,
) -> Result<Vec<flare_selene::offload::SharedDpEpRankStore>> {
    if !prepared.data_parallel_shared {
        return Err("open_shared_dp_ep requires a data-parallel shared preparation".into());
    }
    let world_size = prepared.geometry.len();
    if world_size == 0 || row_resolvers.len() != world_size {
        return Err(format!(
            "open_shared_dp_ep expected {world_size} rank row resolvers, got {}",
            row_resolvers.len()
        )
        .into());
    }
    for (geom, resolver) in prepared.geometry.iter_mut().zip(&row_resolvers) {
        if let Some(resolver) = resolver.as_ref() {
            apply_row_resolver_to_geometry(geom, resolver.as_ref())?;
        }
    }
    Ok(flare_selene::offload::open_shared_dp_ep(
        prepared,
        &transfer::Copiers::with_gate_and_dp_ep_resolvers(gpu_cubins, copy_gate, row_resolvers),
    )?)
}

/// One bounded ordinary-memory window for serialized prepared inputs and disk-read leases.
pub fn input_staging_bytes(
    contract: &crate::model::PreparedContract,
    buffer_bytes: impl Fn(&str) -> Option<u64>,
) -> Result<u64> {
    use crate::model::contract::ValueSource;
    let mut maximum = 0;
    for graph in &contract.graphs {
        let mut bytes = 0u64;
        for binding in graph
            .inputs
            .iter()
            .filter(|binding| binding.source == ValueSource::ImageTensor)
        {
            let input =
                buffer_bytes(&binding.buffer).ok_or("prepared image input buffer is absent")?;
            bytes = bytes
                .checked_add(input)
                .ok_or("prepared image input extent overflows")?;
        }
        maximum = maximum.max(bytes);
    }
    if maximum == 0 {
        Ok(0)
    } else {
        maximum
            .checked_add(4096)
            .ok_or_else(|| "prepared input staging extent overflows".into())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LookupOutcome {
    NoMatch,
    CostRejected,
    CapacityRejected,
    EnqueueRejected,
    Admitted,
}
