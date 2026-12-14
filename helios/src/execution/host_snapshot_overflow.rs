/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Per-rank pinned host-DRAM state-snapshot overflow tier for DP-EP serving.
//!
//! On shared VMM-aliased pools (`manifest.cache.snapshot_pages`), each GPU-resident
//! state-snapshot row aliases a span of KV pages (e.g., 33 pages/row on large MoE models).
//! At high per-rank concurrency (`128`–`512` lanes/rank), holding thousands of cached
//! checkpoints in GPU VMM snapshot rows can displace a large fraction of the KV pool.
//!
//! This module keeps KV pages resident on GPU while backing cached state-snapshot rows
//! in per-rank pinned host DRAM (`cuMemHostAlloc`) and staging stream-ordered `HtoD` /
//! `DtoH` transfers through a small carved set of physical GPU `state_pool` transfer rows
//! (`<= 32` rows, ~1% of VRAM) whose VMM KV aliases are permanently excluded from the
//! rank's scheduler KV page budget. No package re-export or graph-contract change is
//! required: signed `Snapshot` and `Restore` CUDA graphs execute verbatim against valid
//! physical `state_pool` row indices.

use std::sync::Arc;

use crate::{
    Error, ExecutionError, Result,
    cuda::{Event, PinnedHost, Stream},
    execution::{Dtype, ExecutionManifest, GraphKind, Upload},
    model::{
        ModelConfig,
        contract::{InputIndexing, ValueSource},
    },
};

/// Default floor target number of pinned host-DRAM snapshot rows per DP-EP rank.
pub(crate) const DEFAULT_HOST_SNAPSHOT_ROWS_PER_RANK: u32 = 4_096;
/// Target pinned host-DRAM snapshot rows per active request lane so higher-concurrency
/// rungs (e.g. C2048 at 512 lanes/rank -> 8,192 rows/rank) scale above the 4,096 floor
/// when host RAM permits without inflating smaller C256/C512/C1024 rungs.
const HOST_SNAPSHOT_ROWS_PER_ACTIVE_LANE: u32 = 16;
/// Upper bound on automatically targeted pinned host-DRAM snapshot rows per DP-EP rank.
const MAX_HOST_SNAPSHOT_ROWS_PER_RANK: u32 = 16_384;
/// Hard per-rank byte cap for pinned host-DRAM snapshot storage (32 GiB).
const MAX_HOST_SNAPSHOT_BYTES_PER_RANK: u64 = 32 * (1 << 30);
/// Minimum viable host-DRAM snapshot row count per rank before activating overflow.
#[cfg_attr(
    not(any(feature = "runtime-core", feature = "server", test)),
    allow(dead_code)
)]
pub(crate) const MIN_HOST_SNAPSHOT_ROWS_PER_RANK: u32 = 64;
/// Minimum unpinned host RAM headroom preserved across the local host (16 GiB, matching
/// Engram's `MLOCK_MIN_HEADROOM_RESERVE_BYTES`) before allocating pinned host-DRAM
/// state snapshots.
const HOST_SNAPSHOT_MIN_HEADROOM_BYTES: u64 = 16 * (1 << 30);
/// Maximum fraction of uncommitted post-Engram, post-offload available host RAM dedicated
/// across all local DP-EP ranks (`1 / 2`), leaving at least 50% and at least
/// [`HOST_SNAPSHOT_MIN_HEADROOM_BYTES`] unpinned for OS, page cache, and runtime buffers.
const HOST_RAM_BUDGET_DIVISOR: u64 = 2;
/// Upper bound on carved physical GPU transfer scratch rows per rank.
pub(crate) const MAX_TRANSFER_ROWS: usize = 32;
/// Never exclude more than `1 / 8` (12.5%) of a rank's KV pages for carved transfer rows.
const MAX_EXCLUDED_KV_PAGE_DIVISOR: u32 = 8;
/// Minimum VMM alias width (KV pages per snapshot row) required to activate host overflow.
#[cfg_attr(
    not(any(feature = "runtime-core", feature = "server", test)),
    allow(dead_code)
)]
pub(crate) const MIN_ALIAS_PAGES_TO_ACTIVATE: u32 = 8;
/// Allocation chunk size (rows per `cuMemHostAlloc` call) to avoid large contiguous allocations
/// and allow graceful partial-budget fallback.
const HOST_ALLOC_CHUNK_ROWS: usize = 64;

/// Authoritative host-DRAM snapshot chunk geometry produced once by [`allocate_chunks_with`]
/// and shared verbatim between [`HostSnapshotRewriter`] and [`HostSnapshotChunks`], making
/// split-width vs chunk-layout mismatch structurally unrepresentable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HostChunkGeometry {
    host_rows: u32,
    chunk_rows: usize,
}

impl HostChunkGeometry {
    pub(crate) fn new(host_rows: u32, chunk_rows: usize) -> Self {
        assert!(chunk_rows > 0, "host snapshot chunk_rows must be nonzero");
        Self {
            host_rows,
            chunk_rows,
        }
    }

    pub(crate) fn host_rows(self) -> u32 {
        self.host_rows
    }

    pub(crate) fn chunk_rows(self) -> usize {
        self.chunk_rows
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ResolvedGraphBinding {
    kind: GraphKind,
    batch_capacity: usize,
    state_row_buffer: String,
    state_row_host_offset: usize,
    state_row_dtype: Dtype,
    live_rows_buffer: String,
    live_rows_host_offset: usize,
    live_rows_dtype: Dtype,
}

/// Pure-CPU plan describing carved GPU transfer scratch rows and host-DRAM snapshot geometry.
#[derive(Clone, Debug)]
pub(crate) struct HostSnapshotPlan {
    /// Device base address of `state_pool`.
    pub(crate) state_pool_address: usize,
    /// Byte stride of one `state_pool` row (`state_pool.shape[1]`).
    pub(crate) row_bytes: usize,
    /// First snapshot row index in `state_pool` (`1 + max_active * state_rows_per_request`).
    pub(crate) execution_rows: u32,
    /// Total physical rows mapped in GPU `state_pool`.
    pub(crate) physical_rows: u32,
    /// Carved physical `state_pool` row indices (`execution_rows <= row < physical_rows`)
    /// dedicated to stream-ordered transfer staging.
    pub(crate) transfer_state_rows: Vec<u32>,
    /// Upper exclusive bound on KV page IDs safe to hand to `RequestScheduler`; every carved
    /// transfer row's VMM alias range is either empty or starts at `>= usable_kv_pages`.
    pub(crate) usable_kv_pages: u32,
    /// Concurrency-scaled desired host-DRAM snapshot slots per rank before host-RAM,
    /// per-rank byte-cap, and signed `i32` state-row clamping.
    #[cfg_attr(not(any(feature = "server", test)), allow(dead_code))]
    pub(crate) desired_host_rows: u32,
    /// Target number of virtual host-DRAM snapshot slots per rank (`limits.snapshots`).
    pub(crate) target_host_rows: u32,
    /// True when boot-time cache sizing allocated dedicated unaliased GPU transfer rows
    /// (`snapshot_pages = [0..0; <= MAX_TRANSFER_ROWS]`) instead of VMM-aliased GPU snapshots.
    /// In this mode no GPU VMM-aliased fallback exists, so host-snapshot activation is required.
    dedicated_unaliased: bool,
    /// Maximum `Snapshot`/`Restore` graph `batch_capacity` permitted in the scheduler catalog.
    #[cfg(test)]
    pub(crate) max_scheduled_batch: usize,
    /// Per-graph binding metadata indexed directly by `graph_index` (`manifest.graphs` position).
    bindings: Vec<Option<ResolvedGraphBinding>>,
}

/// Direction of a prepared host-snapshot DMA transfer batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HostTransferDirection {
    /// Host DRAM -> carved GPU transfer row (issued on `resources.copy` ahead of
    /// `Restore` and ordered via `restore_ready` on `resources.model`).
    HostToDevice,
    /// Carved GPU transfer row -> Host DRAM (issued on `resources.copy` behind
    /// `frame.produced` after `Snapshot`).
    DeviceToHost,
}

/// One row transfer between a pinned host snapshot slot and a carved physical GPU `state_pool` row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowTransfer {
    pub(crate) host_slot: u32,
    pub(crate) gpu_state_row: u32,
}

/// One coalesced contiguous run of `row_count` rows lying inside a single pinned
/// host chunk and consecutive physical GPU `state_pool` rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowTransferRun {
    pub(crate) host_slot: u32,
    pub(crate) gpu_state_row: u32,
    pub(crate) row_count: usize,
}

/// Prepared DMA batch for a single `Restore` or `Snapshot` submission.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PreparedHostTransfer<'a> {
    pub(crate) direction: HostTransferDirection,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) copies: &'a [RowTransfer],
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) runs: &'a [RowTransferRun],
}

/// Delegates `/proc/meminfo` parsing, cgroup clamping, and reserve-free budget computation
/// directly to `flare_selene::offload::host_pool_budget_and_total_from_meminfo` so tests execute
/// the exact production `selene` pipeline without duplicating `/proc/meminfo` parsing or
/// collapsing parse errors into `None`.
#[cfg(test)]
fn available_host_memory_bytes_from(
    meminfo: &str,
    clamp: impl FnOnce(u64, u64) -> (u64, u64),
) -> std::result::Result<u64, String> {
    flare_selene::offload::host_pool_budget_and_total_from_meminfo(meminfo, 0, false, clamp)
        .map(|(free, _)| free)
        .map_err(|e| e.to_string())
}

/// Sample effective available host RAM in bytes on Linux, clamped to cgroup v1/v2 memory
/// limits (accounting for reclaimable `inactive_file`) via `flare_selene`, matching
/// `runtime_core::memory::available_host_ram_bytes()`.
#[cfg_attr(not(any(feature = "server", test)), allow(dead_code))]
pub(crate) fn available_host_memory_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        flare_selene::offload::host_pool_budget_and_total_with_reserve(0, false)
            .ok()
            .map(|(free, _)| free)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Parses the soft limit from the `Max locked memory` row of Linux `/proc/self/limits`.
///
/// Returns `Some(None)` for `"unlimited"`, `Some(Some(bytes))` for a finite byte limit,
/// and `None` when the row is absent or malformed.
#[cfg_attr(
    not(any(all(target_os = "linux", feature = "runtime-core"), test)),
    allow(dead_code)
)]
fn parse_memlock_limit_bytes(limits: &str) -> Option<Option<u64>> {
    for line in limits.lines() {
        if let Some(rest) = line.strip_prefix("Max locked memory") {
            let soft = rest.split_whitespace().next()?;
            if soft == "unlimited" {
                return Some(None);
            }
            return soft.parse::<u64>().ok().map(Some);
        }
    }
    None
}

/// Returns whether the process's `RLIMIT_MEMLOCK` soft limit can pin at least
/// [`MIN_HOST_SNAPSHOT_ROWS_PER_RANK`] snapshot rows across `local_ranks` ranks.
///
/// Fails closed (`false`) on non-Linux hosts or when `/proc/self/limits` cannot be parsed so
/// boot-time cache sizing never trades away VMM-aliased GPU snapshots inside a memlock-capped
/// container where `cuMemHostAlloc` would fail and fall back.
#[cfg_attr(not(any(feature = "runtime-core", test)), allow(dead_code))]
pub(crate) fn memlock_allows_host_snapshots(local_ranks: usize, row_bytes: usize) -> bool {
    #[cfg(target_os = "linux")]
    {
        let Ok(text) = std::fs::read_to_string("/proc/self/limits") else {
            return false;
        };
        memlock_limit_allows_rows(parse_memlock_limit_bytes(&text), local_ranks, row_bytes)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (local_ranks, row_bytes);
        false
    }
}

#[cfg_attr(
    not(any(all(target_os = "linux", feature = "runtime-core"), test)),
    allow(dead_code)
)]
fn memlock_limit_allows_rows(
    limit: Option<Option<u64>>,
    local_ranks: usize,
    row_bytes: usize,
) -> bool {
    let Some(soft) = limit else {
        return false;
    };
    let Some(min_bytes) = u64::try_from(local_ranks)
        .ok()
        .and_then(|ranks| ranks.checked_mul(u64::from(MIN_HOST_SNAPSHOT_ROWS_PER_RANK)))
        .and_then(|rows| rows.checked_mul(u64::try_from(row_bytes).ok()?))
    else {
        return false;
    };
    min_bytes > 0 && soft.is_none_or(|cap| cap >= min_bytes)
}

/// Returns true when one continuation row is wide enough relative to a KV page
/// (`ceil(row_bytes / page_bytes) >= MIN_ALIAS_PAGES_TO_ACTIVATE`) that host-DRAM
/// snapshot overflow protects the KV pool from snapshot-backing displacement.
#[cfg_attr(
    not(any(feature = "runtime-core", feature = "server", test)),
    allow(dead_code)
)]
pub(crate) fn row_exceeds_alias_threshold(row_bytes: u64, page_bytes: u64) -> bool {
    page_bytes > 0 && row_bytes.div_ceil(page_bytes) >= u64::from(MIN_ALIAS_PAGES_TO_ACTIVATE)
}

/// Validates the contiguous 2D `uint8` `state_pool` layout shared between boot-time cache
/// sizing (`runtime_core::memory`) and [`HostSnapshotPlan::plan`].
#[cfg_attr(
    not(any(feature = "runtime-core", feature = "server", test)),
    allow(dead_code)
)]
pub(crate) fn validate_state_pool_layout(
    dtype: Dtype,
    shape: &[u64],
    strides: &[u64],
    nbytes: Option<u64>,
    expected_row_bytes: Option<u64>,
) -> Option<usize> {
    if dtype != Dtype::Uint8 || shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
        return None;
    }
    if strides != [shape[1], 1] {
        return None;
    }
    if let Some(expected) = expected_row_bytes
        && shape[1] != expected
    {
        return None;
    }
    if let Some(total_bytes) = nbytes
        && shape[0].checked_mul(shape[1]) != Some(total_bytes)
    {
        return None;
    }
    usize::try_from(shape[1]).ok()
}

/// Returns true when a non-`Snapshot`/`Restore` graph binds `PrefixStateRow` or
/// `SnapshotStateRow`, which violates the host-snapshot rewrite contract.
#[cfg_attr(
    not(any(feature = "runtime-core", feature = "server", test)),
    allow(dead_code)
)]
pub(crate) fn non_snapshot_graph_uses_state_row_source(
    semantics: &crate::model::contract::GraphContract,
) -> bool {
    semantics.inputs.iter().any(|input| {
        matches!(
            input.source,
            ValueSource::PrefixStateRow | ValueSource::SnapshotStateRow
        )
    })
}

/// Validates semantic inputs of a `Snapshot` or `Restore` graph and returns
/// `(state_row_buffer_name, live_rows_buffer_name)`. Shared between boot-time planning
/// (`runtime_core::memory`) and [`HostSnapshotPlan::plan`].
#[cfg_attr(
    not(any(feature = "runtime-core", feature = "server", test)),
    allow(dead_code)
)]
pub(crate) fn resolve_snapshot_graph_input_names(
    semantics: &crate::model::contract::GraphContract,
    kind: GraphKind,
) -> Option<(&str, &str)> {
    let (target_source, forbidden_source) = match kind {
        GraphKind::Restore => (ValueSource::PrefixStateRow, ValueSource::SnapshotStateRow),
        GraphKind::Snapshot => (ValueSource::SnapshotStateRow, ValueSource::PrefixStateRow),
        _ => return None,
    };
    let mut state_row = None;
    let mut live_rows = None;
    for input in &semantics.inputs {
        if input.source == forbidden_source {
            return None;
        }
        if input.source == target_source {
            if input.indexing != InputIndexing::SubmissionRow || input.value_offset != 0 {
                return None;
            }
            if state_row.replace(input.buffer.as_str()).is_some() {
                return None;
            }
        } else if input.source == ValueSource::LiveRows
            && input.indexing == InputIndexing::Scalar
            && input.value_offset == 0
            && live_rows.is_none()
        {
            live_rows = Some(input.buffer.as_str());
        }
    }
    Some((state_row?, live_rows?))
}

/// Validates `state_row` and `live_rows` buffer dtypes, shapes, and byte bindings for a
/// `Snapshot` or `Restore` graph. Shared between `runtime_core::memory` and
/// [`HostSnapshotPlan::plan`].
#[cfg_attr(
    not(any(feature = "runtime-core", feature = "server", test)),
    allow(dead_code)
)]
pub(crate) fn validate_snapshot_binding_geometry(
    state_dtype: Dtype,
    state_shape: &[u64],
    state_binding_nbytes: u64,
    live_dtype: Dtype,
    live_shape: &[u64],
    live_binding_nbytes: u64,
    batch_capacity: u64,
) -> Option<()> {
    if !matches!(state_dtype, Dtype::Int32 | Dtype::Int64)
        || !matches!(live_dtype, Dtype::Int32 | Dtype::Int64)
    {
        return None;
    }
    // Enforce unit-width per submission row on `state_row` and scalar 1-element `live_rows`
    // so the rewriter's element stride matches the buffer contract exactly.
    let state_width = match state_shape {
        [rows] if *rows >= batch_capacity => 1,
        [rows, width] if *rows >= batch_capacity => *width,
        _ => return None,
    };
    let live_elements = live_shape
        .iter()
        .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))?;
    if state_width != 1 || live_elements != 1 {
        return None;
    }
    let required_state_bytes = batch_capacity.checked_mul(state_dtype.size() as u64)?;
    if state_binding_nbytes < required_state_bytes || live_binding_nbytes != live_dtype.size() as u64
    {
        return None;
    }
    Some(())
}

/// Computes `(min_required_batch, desired_transfer_rows)` from the declared `Snapshot` and
/// `Restore` batch capacities and available physical snapshot rows (`max_rows`).
///
/// Returns `None` if either graph family is empty or `desired_transfer < min_required_batch`.
/// Shared between boot-time dedicated row planning (`runtime_core::memory`) and
/// [`HostSnapshotPlan::plan`].
#[cfg_attr(
    not(any(feature = "runtime-core", feature = "server", test)),
    allow(dead_code)
)]
pub(crate) fn compute_transfer_row_bounds(
    snapshot_batches: &[usize],
    restore_batches: &[usize],
    max_rows: usize,
) -> Option<(usize, usize)> {
    let min_snap = *snapshot_batches.iter().min()?;
    let min_restore = *restore_batches.iter().min()?;
    let max_snap = *snapshot_batches.iter().max()?;
    let max_restore = *restore_batches.iter().max()?;
    let min_required_batch = min_snap.max(min_restore).max(1);
    let desired_transfer = max_snap
        .max(max_restore)
        .min(MAX_TRANSFER_ROWS)
        .min(max_rows);
    (desired_transfer >= min_required_batch).then_some((min_required_batch, desired_transfer))
}

/// Returns the concurrency-scaled target number of pinned host-DRAM snapshot rows per
/// DP-EP rank before host-RAM, per-rank byte-cap, and `i32` state-row clamping.
#[cfg_attr(
    not(any(feature = "runtime-core", feature = "server", test)),
    allow(dead_code)
)]
fn host_snapshot_scaled_target_rows(max_active: usize) -> u32 {
    u32::try_from(max_active)
        .unwrap_or(u32::MAX)
        .saturating_mul(HOST_SNAPSHOT_ROWS_PER_ACTIVE_LANE)
        .clamp(
            DEFAULT_HOST_SNAPSHOT_ROWS_PER_RANK,
            MAX_HOST_SNAPSHOT_ROWS_PER_RANK,
        )
}

/// Computes the fleet-wide pinned host-DRAM snapshot byte budget from uncommitted
/// post-Engram, post-offload available host RAM, preserving at least 50% and at least
/// [`HOST_SNAPSHOT_MIN_HEADROOM_BYTES`] unpinned.
#[cfg_attr(
    not(any(feature = "runtime-core", feature = "server", test)),
    allow(dead_code)
)]
fn host_snapshot_fleet_budget_bytes(available_host_bytes: u64) -> u64 {
    available_host_bytes
        .saturating_sub(HOST_SNAPSHOT_MIN_HEADROOM_BYTES)
        .min(available_host_bytes / HOST_RAM_BUDGET_DIVISOR)
}

/// Computes the target number of pinned host-DRAM snapshot rows per DP-EP rank from
/// per-rank concurrency, row byte size, world size, and uncommitted available host RAM.
///
/// Callers pass `available_host_bytes` net of already-committed or pending Engram weight
/// locks and host prefix-cache allocations. The budget takes at most `1 / 2` of that
/// uncommitted headroom while keeping at least [`HOST_SNAPSHOT_MIN_HEADROOM_BYTES`] unpinned
/// across the local host, and enforces [`MAX_HOST_SNAPSHOT_BYTES_PER_RANK`] per rank.
///
/// Returns `None` when available host RAM or signed `i32` state-row headroom cannot
/// accommodate [`MIN_HOST_SNAPSHOT_ROWS_PER_RANK`]. Shared between boot-time cache
/// sizing (`runtime_core::memory`) and [`HostSnapshotPlan::plan`].
#[cfg_attr(
    not(any(feature = "runtime-core", feature = "server", test)),
    allow(dead_code)
)]
pub(crate) fn host_snapshot_target_rows(
    max_active: usize,
    execution_rows: u32,
    row_bytes: usize,
    world_size: u64,
    available_host_bytes: u64,
) -> Option<u32> {
    let row_bytes_u64 = u64::try_from(row_bytes).ok().filter(|&n| n > 0)?;
    let fleet_budget = host_snapshot_fleet_budget_bytes(available_host_bytes);
    let per_rank_budget = (fleet_budget / world_size.max(1)).min(MAX_HOST_SNAPSHOT_BYTES_PER_RANK);
    let affordable_rows = (per_rank_budget / row_bytes_u64).min(u64::from(u32::MAX)) as u32;
    let max_id_rows = (i32::MAX as u32).saturating_sub(execution_rows);
    let scaled_target = host_snapshot_scaled_target_rows(max_active);
    let target_host_rows = scaled_target.min(affordable_rows).min(max_id_rows);
    (target_host_rows >= MIN_HOST_SNAPSHOT_ROWS_PER_RANK).then_some(target_host_rows)
}

impl HostSnapshotPlan {
    /// Returns true when this plan targets dedicated unaliased GPU transfer rows allocated by
    /// boot-time cache sizing (no GPU VMM-aliased snapshot fallback exists).
    #[cfg_attr(not(any(feature = "server", test)), allow(dead_code))]
    pub(crate) fn is_dedicated_unaliased(&self) -> bool {
        self.dedicated_unaliased
    }

    /// Returns true when `(config, manifest)` describes a DP-EP manifest published with
    /// dedicated unaliased GPU transfer rows (`<= MAX_TRANSFER_ROWS`, zero KV aliases, wide
    /// continuation rows) for which host-DRAM snapshot overflow is mandatory.
    #[cfg_attr(not(any(feature = "server", test)), allow(dead_code))]
    pub(crate) fn is_dedicated_unaliased_manifest(
        config: &ModelConfig,
        manifest: &ExecutionManifest,
    ) -> bool {
        if !config.parallelism.is_dp_ep() {
            return false;
        }
        let Some(cache) = manifest.cache.as_ref() else {
            return false;
        };
        let physical_snapshots = cache.snapshot_pages.len();
        if physical_snapshots == 0 || physical_snapshots != config.limits.snapshots as usize {
            return false;
        }
        let max_alias_pages = cache
            .snapshot_pages
            .iter()
            .map(|r| r.end.saturating_sub(r.start))
            .max()
            .unwrap_or(0);
        max_alias_pages == 0
            && physical_snapshots <= MAX_TRANSFER_ROWS
            && row_exceeds_alias_threshold(cache.row.unit_bytes, cache.page_bytes())
    }

    /// Plans host-DRAM state-snapshot overflow for DP-EP startup, failing closed with
    /// [`ExecutionError::Capacity`] if the manifest was published with dedicated unaliased GPU
    /// transfer rows (where no GPU VMM-aliased snapshot fallback exists) and planning fails.
    ///
    /// For VMM-aliased or non-dedicated manifests, returns `Ok(None)` so the rank cleanly uses
    /// GPU-resident snapshots.
    #[cfg_attr(not(any(feature = "server", test)), allow(dead_code))]
    pub(crate) fn plan_required(
        config: &ModelConfig,
        manifest: &ExecutionManifest,
        available_host_bytes: Option<u64>,
    ) -> Result<Option<Self>> {
        if let Some(plan) = Self::plan(config, manifest, available_host_bytes) {
            return Ok(Some(plan));
        }
        if Self::is_dedicated_unaliased_manifest(config, manifest) {
            let physical_snapshots = config.limits.snapshots;
            return Err(Error::execution(
                ExecutionError::Capacity,
                format!(
                    "DP-EP manifest allocated {physical_snapshots} dedicated unaliased snapshot \
                     transfer rows (no GPU VMM-aliased snapshot fallback exists), but host-DRAM \
                     snapshot overflow planning failed (available_host_bytes={available_host_bytes:?}); \
                     refusing to silently degrade to {physical_snapshots} GPU snapshot slots"
                ),
            ));
        }
        Ok(None)
    }

    /// Plans a per-rank host-DRAM state-snapshot overflow tier for a DP-EP manifest.
    ///
    /// Accepts both VMM-aliased snapshot pools (alias width `>= MIN_ALIAS_PAGES_TO_ACTIVATE`)
    /// and boot-allocated dedicated unaliased transfer-row manifests
    /// (`snapshot_pages = [0..0; <= MAX_TRANSFER_ROWS]` with wide continuation rows).
    /// Returns `None` whenever the manifest is non-DP-EP, non-dedicated unaliased, lacks valid
    /// `state_pool` / `Snapshot` / `Restore` bindings, cannot carve transfer rows within the
    /// 12.5% KV exclusion bound, or lacks sufficient host RAM for
    /// [`MIN_HOST_SNAPSHOT_ROWS_PER_RANK`]. For VMM-aliased manifests, `None` leaves the GPU VMM
    /// snapshot path active; for dedicated unaliased manifests, [`Self::plan_required`] converts
    /// `None` into fail-closed [`ExecutionError::Capacity`].
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn plan(
        config: &ModelConfig,
        manifest: &ExecutionManifest,
        available_host_bytes: Option<u64>,
    ) -> Option<Self> {
        if !config.parallelism.is_dp_ep() {
            return None;
        }
        let world_size = u64::try_from(config.parallelism.world_size()).ok()?.max(1);
        let cache = manifest.cache.as_ref()?;
        let physical_snapshots = cache.snapshot_pages.len();
        if physical_snapshots == 0 || physical_snapshots != config.limits.snapshots as usize {
            return None;
        }
        let max_alias_pages = cache
            .snapshot_pages
            .iter()
            .map(|r| r.end.saturating_sub(r.start))
            .max()
            .unwrap_or(0);
        // Boot-time DP-EP cache sizing can allocate dedicated unaliased GPU transfer rows
        // (`physical_snapshots <= MAX_TRANSFER_ROWS`, every alias range empty `0..0`) instead
        // of mapping thousands of VMM-aliased snapshot slots across KV planes. Accept those
        // dedicated transfer rows when the row-to-page byte ratio meets the same activation
        // threshold; reject non-aliased pools with tiny rows or full GPU-resident snapshot tables.
        let dedicated_unaliased = max_alias_pages == 0
            && physical_snapshots <= MAX_TRANSFER_ROWS
            && row_exceeds_alias_threshold(cache.row.unit_bytes, cache.page_bytes());
        if max_alias_pages < MIN_ALIAS_PAGES_TO_ACTIVATE && !dedicated_unaliased {
            return None;
        }

        let state_pool = manifest.buffer("state_pool").ok()?;
        let state_shape_u64: Vec<u64> = state_pool
            .shape
            .iter()
            .map(|&d| u64::try_from(d).ok())
            .collect::<Option<_>>()?;
        let state_strides_u64: Vec<u64> = state_pool
            .strides
            .iter()
            .map(|&s| u64::try_from(s).ok())
            .collect::<Option<_>>()?;
        let state_nbytes_u64 = u64::try_from(state_pool.nbytes).ok()?;
        let row_bytes = validate_state_pool_layout(
            state_pool.dtype,
            &state_shape_u64,
            &state_strides_u64,
            Some(state_nbytes_u64),
            None,
        )?;
        let physical_rows = u32::try_from(state_pool.shape[0]).ok()?;
        let physical_snapshots_u32 = u32::try_from(physical_snapshots).ok()?;
        let execution_rows = physical_rows.checked_sub(physical_snapshots_u32)?;
        if execution_rows == 0 {
            return None;
        }

        // Cross-check `execution_rows` against the scheduler's `snapshot_slot(0)` formula
        // (`1 + max_active * execution_rows_per_request`) so host slot indexing can never drift.
        let wide_graphs: Vec<_> = manifest
            .graphs
            .iter()
            .filter(|g| !g.is_narrow())
            .cloned()
            .collect();
        let caps = crate::model::scheduler_capabilities_for_graphs(config, manifest, &wide_graphs)
            .ok()?;
        let rows_per_request = caps.state_rows_per_request.unwrap_or_else(|| {
            config.speculative_widths.last().copied().unwrap_or(1)
        });
        let expected_execution_rows = 1usize
            .checked_add(config.limits.max_active.checked_mul(rows_per_request)?)?;
        if u32::try_from(expected_execution_rows).ok()? != execution_rows {
            return None;
        }

        // Size per-rank pinned host rows from per-rank concurrency and available host RAM.
        let desired_host_rows = host_snapshot_scaled_target_rows(config.limits.max_active);
        let target_host_rows = host_snapshot_target_rows(
            config.limits.max_active,
            execution_rows,
            row_bytes,
            world_size,
            available_host_bytes?,
        )?;

        // Inspect every graph in the manifest:
        // - Resolve input bindings for `Snapshot` and `Restore`.
        // - Fail closed (`None`) if any OTHER graph kind declares `PrefixStateRow` or
        //   `SnapshotStateRow`, because only `Snapshot` and `Restore` rewrite virtual host
        //   snapshot row IDs before `cuGraphLaunch`.
        let mut bindings = vec![None; manifest.graphs.len()];
        let mut snapshot_batches = Vec::new();
        let mut restore_batches = Vec::new();
        for (graph_index, graph) in manifest.graphs.iter().enumerate() {
            if !matches!(graph.kind, GraphKind::Snapshot | GraphKind::Restore) {
                let semantics = config.contract.graph(&graph.name).ok()?;
                if non_snapshot_graph_uses_state_row_source(semantics) {
                    return None;
                }
                continue;
            }
            let resolved = resolve_snapshot_graph_binding(config, manifest, graph)?;
            if graph.kind == GraphKind::Snapshot {
                snapshot_batches.push(graph.batch_capacity);
            } else {
                restore_batches.push(graph.batch_capacity);
            }
            bindings[graph_index] = Some(resolved);
        }
        let (min_required_batch, desired_transfer) =
            compute_transfer_row_bounds(&snapshot_batches, &restore_batches, physical_snapshots)?;

        // Rank physical GPU snapshot slots to prefer unaliased padding rows (`0..0`) first,
        // then top-of-pool aliases (highest `range.start`) so excluding `[usable_kv_pages..pages)`
        // from the scheduler costs the minimum possible tail of KV pages.
        let mut candidates: Vec<(bool, u32, usize)> = cache
            .snapshot_pages
            .iter()
            .enumerate()
            .map(|(idx, r)| (r.is_empty(), r.start, idx))
            .collect();
        candidates.sort_unstable_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
        });

        let total_pages = config.limits.pages;
        let max_excluded = total_pages / MAX_EXCLUDED_KV_PAGE_DIVISOR;
        let mut chosen: Option<(Vec<u32>, u32)> = None;
        for count in (min_required_batch..=desired_transfer).rev() {
            let has_snap = snapshot_batches.iter().any(|&b| b <= count);
            let has_restore = restore_batches.iter().any(|&b| b <= count);
            if !has_snap || !has_restore {
                continue;
            }
            let usable_kv_pages = candidates[..count]
                .iter()
                .filter_map(|&(_, _, idx)| {
                    let r = &cache.snapshot_pages[idx];
                    (!r.is_empty()).then_some(r.start)
                })
                .min()
                .unwrap_or(total_pages);
            if usable_kv_pages > total_pages {
                continue;
            }
            let excluded = total_pages - usable_kv_pages;
            if excluded > max_excluded {
                continue;
            }
            if (usable_kv_pages as usize) < config.limits.max_active {
                continue;
            }
            // Verify the disjointness proof explicitly before accepting.
            let disjoint = candidates[..count].iter().all(|&(_, _, idx)| {
                let r = &cache.snapshot_pages[idx];
                r.is_empty() || r.start >= usable_kv_pages
            });
            if !disjoint {
                continue;
            }
            let transfer_state_rows: Vec<u32> = candidates[..count]
                .iter()
                .map(|&(_, _, idx)| execution_rows + idx as u32)
                .collect();
            if transfer_state_rows
                .iter()
                .any(|&row| row < execution_rows || row >= physical_rows)
            {
                continue;
            }
            chosen = Some((transfer_state_rows, usable_kv_pages));
            break;
        }
        let (transfer_state_rows, usable_kv_pages) = chosen?;
        #[cfg(test)]
        let max_scheduled_batch = transfer_state_rows.len();

        Some(Self {
            state_pool_address: state_pool.address,
            row_bytes,
            execution_rows,
            physical_rows,
            transfer_state_rows,
            usable_kv_pages,
            desired_host_rows,
            target_host_rows,
            dedicated_unaliased,
            #[cfg(test)]
            max_scheduled_batch,
            bindings,
        })
    }

    /// Formats a startup diagnostic warning when `target_host_rows` was clamped below
    /// `desired_host_rows` by available host RAM, the per-rank byte cap, or `i32` row-index
    /// headroom. Returns `None` when the concurrency-scaled target fits uncapped.
    #[cfg_attr(not(any(feature = "server", test)), allow(dead_code))]
    pub(crate) fn format_budget_clamp_warning(
        &self,
        world_size: u64,
        available_host_bytes: Option<u64>,
    ) -> Option<String> {
        if self.target_host_rows >= self.desired_host_rows {
            return None;
        }
        let ranks = world_size.max(1);
        let gib = (1u64 << 30) as f64;
        let target_gib = (self.target_host_rows as f64 * self.row_bytes as f64) / gib;
        let desired_gib = (self.desired_host_rows as f64 * self.row_bytes as f64) / gib;
        let fleet_slots = u64::from(self.target_host_rows).saturating_mul(ranks);
        let max_id_rows = (i32::MAX as u32).saturating_sub(self.execution_rows);
        let cause = if self.target_host_rows == max_id_rows {
            "signed i32 state-row index headroom".to_owned()
        } else if let Some(avail) = available_host_bytes {
            let per_rank_ram = host_snapshot_fleet_budget_bytes(avail) / ranks;
            if per_rank_ram < MAX_HOST_SNAPSHOT_BYTES_PER_RANK {
                format!(
                    "post-reserve available host RAM ({:.1} GiB)",
                    avail as f64 / gib
                )
            } else {
                format!(
                    "the {:.0} GiB/rank host-snapshot byte cap",
                    MAX_HOST_SNAPSHOT_BYTES_PER_RANK as f64 / gib
                )
            }
        } else {
            "host-snapshot capacity bounds".to_owned()
        };
        Some(format!(
            "DP-EP host-DRAM state-snapshot pool clamped to {}/{} rows/rank \
             ({target_gib:.1}/{desired_gib:.1} GiB/rank, {fleet_slots} fleet slots) by {cause}",
            self.target_host_rows, self.desired_host_rows
        ))
    }

    /// Rewrites `config` for this rank's scheduler with the active host-overflow capacities.
    #[cfg(test)]
    pub(crate) fn rank_model_config(&self, base: &ModelConfig, actual_host_rows: u32) -> ModelConfig {
        let mut config = base.clone();
        config.limits.pages = self.usable_kv_pages;
        config.limits.snapshots = actual_host_rows;
        config
    }
}

/// Enforces the activation contract after [`HostSnapshotOverflow::allocate`]: dedicated
/// unaliased transfer-row plans have no GPU VMM-aliased fallback and fail closed with
/// [`ExecutionError::Capacity`], whereas VMM-aliased plans return `Ok(false)` to fall back.
#[cfg_attr(not(any(feature = "server", test)), allow(dead_code))]
pub(crate) fn ensure_overflow_activated(plan: &HostSnapshotPlan, active: bool) -> Result<bool> {
    if !active && plan.is_dedicated_unaliased() {
        return Err(Error::execution(
            ExecutionError::Capacity,
            format!(
                "DP-EP dedicated unaliased transfer rows ({} physical rows) require host-DRAM \
                 snapshot overflow, but pinned host allocation could not meet minimum \
                 {MIN_HOST_SNAPSHOT_ROWS_PER_RANK} rows (no GPU VMM-aliased snapshot fallback exists)",
                plan.transfer_state_rows.len()
            ),
        ));
    }
    Ok(active)
}

fn resolve_snapshot_graph_binding(
    config: &ModelConfig,
    manifest: &ExecutionManifest,
    graph: &crate::execution::GraphDescriptor,
) -> Option<ResolvedGraphBinding> {
    let semantics = config.contract.graph(&graph.name).ok()?;
    let (state_row_name, live_rows_name) = resolve_snapshot_graph_input_names(semantics, graph.kind)?;

    let state_buf = manifest.buffer(state_row_name).ok()?;
    let live_buf = manifest.buffer(live_rows_name).ok()?;
    let state_binding = graph
        .input_bindings
        .iter()
        .find(|b| b.buffer_name == state_row_name)?;
    let live_binding = graph
        .input_bindings
        .iter()
        .find(|b| b.buffer_name == live_rows_name)?;

    let state_shape_u64: Vec<u64> = state_buf
        .shape
        .iter()
        .map(|&d| u64::try_from(d).ok())
        .collect::<Option<_>>()?;
    let live_shape_u64: Vec<u64> = live_buf
        .shape
        .iter()
        .map(|&d| u64::try_from(d).ok())
        .collect::<Option<_>>()?;
    validate_snapshot_binding_geometry(
        state_buf.dtype,
        &state_shape_u64,
        u64::try_from(state_binding.nbytes).ok()?,
        live_buf.dtype,
        &live_shape_u64,
        u64::try_from(live_binding.nbytes).ok()?,
        u64::try_from(graph.batch_capacity).ok()?,
    )?;

    Some(ResolvedGraphBinding {
        kind: graph.kind,
        batch_capacity: graph.batch_capacity,
        state_row_buffer: state_row_name.to_owned(),
        state_row_host_offset: state_binding.host_offset,
        state_row_dtype: state_buf.dtype,
        live_rows_buffer: live_rows_name.to_owned(),
        live_rows_host_offset: live_binding.host_offset,
        live_rows_dtype: live_buf.dtype,
    })
}

/// Maximum `host_rows` serviced by the dense generation-stamped `HostSlotIndex`
/// (covers all production pools up to `MAX_HOST_SNAPSHOT_ROWS_PER_RANK = 16,384`).
const DENSE_HOST_SLOT_INDEX_LIMIT: usize = 65_536;
/// Steady-state retained length of `HostSlotIndex` vectors (`4,096` entries = 16 KiB per Vec)
/// after a sustained streak of small-slot batches.
const DENSE_HOST_SLOT_RETAIN_CAP: usize = 4_096;
/// Number of consecutive successful dense batches with `max_slot < DENSE_HOST_SLOT_RETAIN_CAP`
/// required before shrinking an oversized `HostSlotIndex` back to `DENSE_HOST_SLOT_RETAIN_CAP`.
/// Rejected batches do not advance the shrink streak.
const DENSE_HOST_SLOT_SHRINK_STREAK: u32 = 64;
/// Inline linear dedup threshold below which a scan over `scratch_unique_slots`
/// stays in L1/registers without touching `HostSlotIndex`.
const INLINE_DEDUP_LIMIT: usize = 8;

/// Reusable generation-stamped O(1) lookup table mapping `host_slot -> (seen_gen, sorted_idx)`
/// for `HostSnapshotRewriter::prepare_step`, with bounded hysteresis shrink.
#[derive(Default)]
struct HostSlotIndex {
    epoch: u32,
    gens: Vec<u32>,
    sorted_idx: Vec<u32>,
    small_streak: u32,
}

impl HostSlotIndex {
    #[inline]
    fn next_epoch(&mut self) -> u32 {
        let next = self.epoch.wrapping_add(1);
        if next == 0 {
            self.gens.fill(0);
            self.epoch = 1;
        } else {
            self.epoch = next;
        }
        self.epoch
    }

    #[inline]
    fn ensure_gens(&mut self, slot: usize, limit: usize) {
        if slot >= self.gens.len() {
            let cap = limit.min(DENSE_HOST_SLOT_INDEX_LIMIT);
            let grown = (slot + 1)
                .next_power_of_two()
                .clamp(cap.min(256), cap)
                .max(slot + 1);
            self.gens.resize(grown, 0);
        }
    }

    #[inline]
    fn ensure_sorted_idx(&mut self) {
        if self.sorted_idx.len() < self.gens.len() {
            self.sorted_idx.resize(self.gens.len(), 0);
        }
    }

    #[inline]
    fn finish_batch(&mut self, max_slot: usize) {
        let oversized = self.gens.capacity() > DENSE_HOST_SLOT_RETAIN_CAP
            || self.sorted_idx.capacity() > DENSE_HOST_SLOT_RETAIN_CAP;
        if oversized && max_slot < DENSE_HOST_SLOT_RETAIN_CAP {
            self.small_streak = self.small_streak.saturating_add(1);
            if self.small_streak >= DENSE_HOST_SLOT_SHRINK_STREAK {
                if self.gens.len() > DENSE_HOST_SLOT_RETAIN_CAP {
                    self.gens.truncate(DENSE_HOST_SLOT_RETAIN_CAP);
                }
                if self.gens.capacity() > DENSE_HOST_SLOT_RETAIN_CAP {
                    self.gens.shrink_to(DENSE_HOST_SLOT_RETAIN_CAP);
                }
                if self.sorted_idx.len() > DENSE_HOST_SLOT_RETAIN_CAP {
                    self.sorted_idx.truncate(DENSE_HOST_SLOT_RETAIN_CAP);
                }
                if self.sorted_idx.capacity() > DENSE_HOST_SLOT_RETAIN_CAP {
                    self.sorted_idx.shrink_to(DENSE_HOST_SLOT_RETAIN_CAP);
                }
                self.small_streak = 0;
            }
        } else {
            self.small_streak = 0;
        }
    }
}

/// Pure-CPU upload rewriter and DMA planner shared between the CUDA runtime pool and CPU tests.
pub(crate) struct HostSnapshotRewriter {
    state_pool_address: usize,
    row_bytes: usize,
    execution_rows: u32,
    physical_rows: u32,
    geometry: HostChunkGeometry,
    /// Carved physical `state_pool` row indices sorted ascending so pairing with
    /// ascending `host_slot`s maximizes contiguous `(host_slot, gpu_state_row)` DMA runs.
    transfer_state_rows: Vec<u32>,
    usable_kv_pages: u32,
    /// Dense O(1) lookup table indexed by `graph_index` (avoids per-launch HashMap hashing).
    bindings: Vec<Option<ResolvedGraphBinding>>,
    scratch_lane_slots: Vec<u32>,
    scratch_unique_slots: Vec<u32>,
    scratch_copies: Vec<RowTransfer>,
    scratch_runs: Vec<RowTransferRun>,
    /// Reusable O(1) generation-stamped host-slot dedup and sorted-index table.
    slot_index: HostSlotIndex,
}

impl HostSnapshotRewriter {
    pub(crate) fn from_plan(plan: &HostSnapshotPlan, geometry: HostChunkGeometry) -> Self {
        let cap = plan.transfer_state_rows.len();
        let mut transfer_state_rows = plan.transfer_state_rows.clone();
        transfer_state_rows.sort_unstable();
        Self {
            state_pool_address: plan.state_pool_address,
            row_bytes: plan.row_bytes,
            execution_rows: plan.execution_rows,
            physical_rows: plan.physical_rows,
            geometry,
            transfer_state_rows,
            usable_kv_pages: plan.usable_kv_pages,
            bindings: plan.bindings.clone(),
            scratch_lane_slots: Vec::with_capacity(cap),
            scratch_unique_slots: Vec::with_capacity(cap),
            scratch_copies: Vec::with_capacity(cap),
            scratch_runs: Vec::with_capacity(cap),
            slot_index: HostSlotIndex::default(),
        }
    }

    pub(crate) fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub(crate) fn host_rows(&self) -> u32 {
        self.geometry.host_rows()
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn usable_kv_pages(&self) -> u32 {
        self.usable_kv_pages
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn max_scheduled_batch(&self) -> usize {
        self.transfer_state_rows.len()
    }

    pub(crate) fn device_row_address(&self, gpu_state_row: u32) -> usize {
        debug_assert!(gpu_state_row >= self.execution_rows && gpu_state_row < self.physical_rows);
        self.state_pool_address + (gpu_state_row as usize) * self.row_bytes
    }

    /// Validates and rewrites virtual host-snapshot row IDs in staged `frame_input` bytes
    /// into carved physical GPU transfer rows, returning the stream-ordered DMA copies.
    ///
    /// Runs before `frame.pending` is committed so any validation error fails closed without
    /// altering CUDA stream state.
    pub(crate) fn prepare_step(
        &mut self,
        graph_index: usize,
        kind: GraphKind,
        uploads: &[Upload<'_>],
        frame_input: &mut [u8],
    ) -> Result<PreparedHostTransfer<'_>> {
        let binding = self
            .bindings
            .get(graph_index)
            .and_then(Option::as_ref)
            .ok_or_else(|| {
                Error::execution(
                    ExecutionError::State,
                    "host snapshot overflow lacks resolved graph binding",
                )
            })?;
        if binding.kind != kind {
            return Err(Error::execution(
                ExecutionError::State,
                "host snapshot overflow graph kind mismatch",
            ));
        }

        // Verify the caller explicitly uploaded both `live_rows` and `state_row` at offset 0.
        let live_elem_size = binding.live_rows_dtype.size();
        let state_elem_size = binding.state_row_dtype.size();
        let has_live = uploads.iter().any(|u| {
            u.buffer == binding.live_rows_buffer
                && u.offset == 0
                && u.bytes.len() == live_elem_size
        });
        if !has_live {
            return Err(Error::execution(
                ExecutionError::Upload,
                "host snapshot overflow requires a full scalar live_rows upload",
            ));
        }

        let live_rows_raw = read_int_le(
            frame_input,
            binding.live_rows_host_offset,
            binding.live_rows_dtype,
        )?;
        let live_rows = usize::try_from(live_rows_raw).map_err(|_| {
            Error::execution(ExecutionError::Upload, "negative live_rows in snapshot step")
        })?;
        if live_rows > binding.batch_capacity {
            return Err(Error::execution(
                ExecutionError::Upload,
                "live_rows exceeds graph batch capacity in snapshot step",
            ));
        }
        let required_state_bytes = live_rows
            .checked_mul(state_elem_size)
            .ok_or_else(|| Error::execution(ExecutionError::Upload, "state row byte overflow"))?;
        if live_rows > 0 {
            let has_state = uploads.iter().any(|u| {
                u.buffer == binding.state_row_buffer
                    && u.offset == 0
                    && u.bytes.len() >= required_state_bytes
            });
            if !has_state {
                return Err(Error::execution(
                    ExecutionError::Upload,
                    "host snapshot overflow requires state-row uploads covering all live rows",
                ));
            }
        }

        self.scratch_lane_slots.clear();
        self.scratch_unique_slots.clear();
        self.scratch_copies.clear();
        self.scratch_runs.clear();

        let direction = match kind {
            GraphKind::Restore => HostTransferDirection::HostToDevice,
            GraphKind::Snapshot => HostTransferDirection::DeviceToHost,
            _ => {
                return Err(Error::execution(
                    ExecutionError::State,
                    "host snapshot overflow only handles Snapshot and Restore graphs",
                ));
            }
        };

        if live_rows == 0 {
            return Ok(PreparedHostTransfer {
                direction,
                copies: &self.scratch_copies,
                runs: &self.scratch_runs,
            });
        }

        let state_offset = binding.state_row_host_offset;
        let state_dtype = binding.state_row_dtype;
        let host_rows = self.geometry.host_rows();
        let execution_rows = self.execution_rows;

        // Hoist the full `state_row` frame slice bounds + integer-dtype check once when valid.
        // If the slice is truncated, overflowing, or an unsupported dtype, validate lane-by-lane
        // to preserve exact error precedence before failing closed without mutating `frame_input`.
        let state_end = match state_offset
            .checked_add(required_state_bytes)
            .filter(|&end| {
                end <= frame_input.len() && matches!(state_dtype, Dtype::Int32 | Dtype::Int64)
            }) {
            Some(end) => end,
            None => {
                for lane in 0..live_rows {
                    let offset = state_offset.saturating_add(lane * state_elem_size);
                    let raw_row = read_int_le(frame_input, offset, state_dtype)?;
                    let host_slot = validate_host_slot(raw_row, execution_rows, host_rows)?;
                    match direction {
                        HostTransferDirection::HostToDevice => {
                            if !self.scratch_unique_slots.contains(&host_slot) {
                                self.scratch_unique_slots.push(host_slot);
                            }
                        }
                        HostTransferDirection::DeviceToHost => {
                            if self.scratch_unique_slots.contains(&host_slot) {
                                return Err(Error::execution(
                                    ExecutionError::Upload,
                                    "duplicate destination host snapshot slot in single Snapshot batch",
                                ));
                            }
                            self.scratch_unique_slots.push(host_slot);
                        }
                    }
                }
                return Err(Error::execution(
                    ExecutionError::Upload,
                    "staged input offset out of bounds",
                ));
            }
        };

        // Pass 1: validate every lane's host slot, reject duplicate Snapshot destinations,
        // deduplicate Restore sources in O(1) via `HostSlotIndex` (inline scan for `<= 8` lanes),
        // and track whether the unique stream arrived strictly ascending BEFORE mutating any
        // byte of `frame_input`.
        let state_bytes: &[u8] = &frame_input[state_offset..state_end];
        let use_dense_index =
            live_rows > INLINE_DEDUP_LIMIT && (host_rows as usize) <= DENSE_HOST_SLOT_INDEX_LIMIT;
        let use_sparse_set = live_rows > INLINE_DEDUP_LIMIT && !use_dense_index;
        let dense_gen = if use_dense_index {
            self.slot_index.next_epoch()
        } else {
            0
        };
        let mut sparse_seen = if use_sparse_set {
            std::collections::HashSet::with_capacity(live_rows)
        } else {
            std::collections::HashSet::new()
        };

        let mut unique_ascending = true;
        let mut prev_unique = 0u32;
        let mut max_seen_slot = 0usize;

        for lane in 0..live_rows {
            let raw_row = read_checked_int_le(state_bytes, lane, state_dtype);
            let host_slot = validate_host_slot(raw_row, execution_rows, host_rows)?;
            self.scratch_lane_slots.push(host_slot);

            let is_dup = if use_dense_index {
                let s = host_slot as usize;
                self.slot_index.ensure_gens(s, host_rows as usize);
                if s > max_seen_slot {
                    max_seen_slot = s;
                }
                if self.slot_index.gens[s] == dense_gen {
                    true
                } else {
                    self.slot_index.gens[s] = dense_gen;
                    false
                }
            } else if use_sparse_set {
                !sparse_seen.insert(host_slot)
            } else {
                self.scratch_unique_slots.contains(&host_slot)
            };

            if is_dup {
                if direction == HostTransferDirection::DeviceToHost {
                    return Err(Error::execution(
                        ExecutionError::Upload,
                        "duplicate destination host snapshot slot in single Snapshot batch",
                    ));
                }
            } else {
                if !self.scratch_unique_slots.is_empty() && host_slot <= prev_unique {
                    unique_ascending = false;
                }
                prev_unique = host_slot;
                self.scratch_unique_slots.push(host_slot);
            }
        }

        let unique_len = self.scratch_unique_slots.len();
        if unique_len > self.transfer_state_rows.len() {
            return Err(Error::execution(
                ExecutionError::Capacity,
                match direction {
                    HostTransferDirection::HostToDevice => {
                        "restore batch exceeds carved GPU transfer rows"
                    }
                    HostTransferDirection::DeviceToHost => {
                        "snapshot batch exceeds carved GPU transfer rows"
                    }
                },
            ));
        }

        // Pre-validate `i32` encoding capacity ONCE using the largest carved GPU row in
        // `self.transfer_state_rows[..unique_len]` (sorted ascending) BEFORE mutating any
        // byte of `frame_input`, so Pass 2 is strictly atomic and infallible.
        if state_dtype == Dtype::Int32
            && i32::try_from(self.transfer_state_rows[unique_len - 1]).is_err()
        {
            return Err(Error::execution(
                ExecutionError::Upload,
                "physical state row exceeds i32",
            ));
        }

        // Pair sorted ascending unique `host_slot`s with sorted ascending carved
        // `gpu_state_row`s so sequential host slots coalesce into contiguous
        // multi-row `cuMemcpy{HtoD,DtoH}Async_v2` DMAs even under scrambled lane order.
        if !unique_ascending {
            self.scratch_unique_slots.sort_unstable();
        }
        let ascending_identity = unique_ascending && unique_len == live_rows;
        let populate_dense_map = use_dense_index && !ascending_identity;
        if populate_dense_map {
            self.slot_index.ensure_sorted_idx();
        }
        let mut sparse_map = if use_sparse_set && !ascending_identity {
            std::collections::HashMap::with_capacity(unique_len)
        } else {
            std::collections::HashMap::new()
        };

        let chunk_rows = self.geometry.chunk_rows();
        let mut last_chunk = usize::MAX;
        for (idx, (&host_slot, &gpu_state_row)) in self
            .scratch_unique_slots
            .iter()
            .zip(self.transfer_state_rows.iter())
            .enumerate()
        {
            if populate_dense_map {
                self.slot_index.sorted_idx[host_slot as usize] = idx as u32;
            } else if use_sparse_set && !ascending_identity {
                sparse_map.insert(host_slot, idx);
            }
            self.scratch_copies.push(RowTransfer {
                host_slot,
                gpu_state_row,
            });
            let slot_chunk = (host_slot as usize) / chunk_rows;
            match self.scratch_runs.last_mut() {
                Some(last)
                    if last_chunk == slot_chunk
                        && last.host_slot.checked_add(last.row_count as u32) == Some(host_slot)
                        && last.gpu_state_row.checked_add(last.row_count as u32)
                            == Some(gpu_state_row) =>
                {
                    last.row_count += 1;
                }
                _ => {
                    last_chunk = slot_chunk;
                    self.scratch_runs.push(RowTransferRun {
                        host_slot,
                        gpu_state_row,
                        row_count: 1,
                    });
                }
            }
        }

        // Pass 2 (infallible, bounds & i32 range validated above): rewrite staged lane rows
        // directly into `frame_input[state_offset..state_end]` without intermediate copies.
        let state_out: &mut [u8] = &mut frame_input[state_offset..state_end];
        if ascending_identity {
            for (lane, &gpu_state_row) in self.transfer_state_rows[..live_rows].iter().enumerate() {
                write_checked_int_le(state_out, lane, state_dtype, gpu_state_row);
            }
        } else if populate_dense_map {
            let sorted_idx = &self.slot_index.sorted_idx;
            for (lane, &host_slot) in self.scratch_lane_slots.iter().enumerate() {
                let idx = sorted_idx[host_slot as usize] as usize;
                let gpu_state_row = self.transfer_state_rows[idx];
                write_checked_int_le(state_out, lane, state_dtype, gpu_state_row);
            }
        } else if use_sparse_set {
            for (lane, &host_slot) in self.scratch_lane_slots.iter().enumerate() {
                let idx = sparse_map[&host_slot];
                let gpu_state_row = self.transfer_state_rows[idx];
                write_checked_int_le(state_out, lane, state_dtype, gpu_state_row);
            }
        } else {
            for (lane, &host_slot) in self.scratch_lane_slots.iter().enumerate() {
                let idx = self
                    .scratch_unique_slots
                    .binary_search(&host_slot)
                    .expect("validated host_slot must exist in scratch_unique_slots");
                let gpu_state_row = self.transfer_state_rows[idx];
                write_checked_int_le(state_out, lane, state_dtype, gpu_state_row);
            }
        }

        // Advance/reset the hysteresis shrink streak only on completed dense batches so
        // partial `max_seen_slot` values from rejected batches never trigger premature shrink.
        if use_dense_index {
            self.slot_index.finish_batch(max_seen_slot);
        }

        Ok(PreparedHostTransfer {
            direction,
            copies: &self.scratch_copies,
            runs: &self.scratch_runs,
        })
    }
}

#[inline]
fn validate_host_slot(raw_row: i64, execution_rows: u32, host_rows: u32) -> Result<u32> {
    let virtual_row = u32::try_from(raw_row).map_err(|_| {
        Error::execution(
            ExecutionError::Upload,
            "negative state row in snapshot step",
        )
    })?;
    let host_slot = virtual_row.checked_sub(execution_rows).ok_or_else(|| {
        Error::execution(
            ExecutionError::Upload,
            "snapshot/restore state row points into live execution rows",
        )
    })?;
    if host_slot >= host_rows {
        return Err(Error::execution(
            ExecutionError::Upload,
            "snapshot/restore host slot exceeds allocated host overflow pool",
        ));
    }
    Ok(host_slot)
}

#[inline]
fn read_checked_int_le(state_bytes: &[u8], lane: usize, dtype: Dtype) -> i64 {
    match dtype {
        Dtype::Int32 => {
            let off = lane * 4;
            i64::from(i32::from_le_bytes(
                state_bytes[off..off + 4].try_into().unwrap(),
            ))
        }
        Dtype::Int64 => {
            let off = lane * 8;
            i64::from_le_bytes(state_bytes[off..off + 8].try_into().unwrap())
        }
        _ => unreachable!("dtype validated before entering checked slice path"),
    }
}

#[inline]
fn write_checked_int_le(state_out: &mut [u8], lane: usize, dtype: Dtype, gpu_state_row: u32) {
    match dtype {
        Dtype::Int32 => {
            let off = lane * 4;
            state_out[off..off + 4].copy_from_slice(&(gpu_state_row as i32).to_le_bytes());
        }
        Dtype::Int64 => {
            let off = lane * 8;
            state_out[off..off + 8].copy_from_slice(&i64::from(gpu_state_row).to_le_bytes());
        }
        _ => unreachable!("dtype validated before entering checked slice path"),
    }
}

/// CUDA driver status codes representing pinned host memory or OS memlock exhaustion.
const CUDA_ERROR_OUT_OF_MEMORY: i32 = 2;
const CUDA_ERROR_OPERATING_SYSTEM: i32 = 304;

#[cfg_attr(not(any(feature = "server", test)), allow(dead_code))]
fn is_pinned_alloc_limit_error(error: &Error) -> bool {
    match error {
        Error::Execution(ExecutionError::Capacity(_)) => true,
        Error::Execution(ExecutionError::Driver(cuda)) => {
            cuda.operation == "cuMemHostAlloc"
                && matches!(
                    cuda.code,
                    CUDA_ERROR_OUT_OF_MEMORY | CUDA_ERROR_OPERATING_SYSTEM
                )
        }
        _ => false,
    }
}

/// Allocates up to `target_rows` rows in chunks of `chunk_rows * row_bytes` via `alloc`.
///
/// Stops gracefully on pinned-memory / OS memlock exhaustion (`is_pinned_alloc_limit_error`),
/// returning `Ok(None)` if fewer than [`MIN_HOST_SNAPSHOT_ROWS_PER_RANK`] rows fit. Fatal CUDA
/// driver or context errors propagate immediately as `Err`.
#[cfg_attr(not(any(feature = "server", test)), allow(dead_code))]
fn allocate_chunks_with<B>(
    target_rows: u32,
    row_bytes: usize,
    mut alloc: impl FnMut(usize) -> Result<B>,
) -> Result<Option<(HostChunkGeometry, Vec<B>)>> {
    let target = target_rows as usize;
    let chunk_rows = HOST_ALLOC_CHUNK_ROWS.min(target).max(1);
    let mut chunks = Vec::with_capacity(target.div_ceil(chunk_rows));
    let mut allocated_rows = 0usize;

    while allocated_rows < target {
        let rows_this_chunk = (target - allocated_rows).min(chunk_rows);
        let nbytes = rows_this_chunk
            .checked_mul(row_bytes)
            .ok_or_else(|| Error::execution(ExecutionError::Capacity, "host snapshot byte overflow"))?;
        match alloc(nbytes) {
            Ok(buf) => {
                chunks.push(buf);
                allocated_rows += rows_this_chunk;
            }
            Err(err) if is_pinned_alloc_limit_error(&err) => break,
            Err(err) => return Err(err),
        }
    }

    let actual_host_rows = u32::try_from(allocated_rows).unwrap_or(u32::MAX);
    if actual_host_rows < MIN_HOST_SNAPSHOT_ROWS_PER_RANK {
        return Ok(None);
    }
    Ok(Some((
        HostChunkGeometry::new(actual_host_rows, chunk_rows),
        chunks,
    )))
}

#[inline]
fn chunk_location(host_slot: u32, chunk_rows: usize, row_bytes: usize) -> (usize, usize) {
    let slot = host_slot as usize;
    let chunk_idx = slot / chunk_rows;
    let offset = (slot % chunk_rows) * row_bytes;
    (chunk_idx, offset)
}

/// Resolves a coalesced [`RowTransferRun`] into `(chunk_idx, byte_offset, nbytes)`
/// and enforces in both debug and release builds that the run stays strictly inside
/// one pinned host chunk.
///
/// # Panics
///
/// Deliberately panics fail-closed (rather than returning `Err`) on any invariant violation
/// (`row_count == 0`, `chunk_rows == 0`, slot/byte overflow, or cross-chunk run). Because
/// [`HostSnapshotRewriter::prepare_step`] guarantees chunk-contained runs before DMA enqueue,
/// a violation indicates an internal runtime bug and aborting the executor thread is strictly
/// safer than issuing a corrupt or out-of-bounds CUDA memcpy.
#[inline]
fn host_run_bounds(
    run: RowTransferRun,
    chunk_rows: usize,
    row_bytes: usize,
) -> (usize, usize, usize) {
    assert!(
        run.row_count > 0,
        "coalesced host snapshot run must cover at least one row"
    );
    assert!(chunk_rows > 0, "host snapshot chunk_rows must be nonzero");
    let (chunk_idx, offset) = chunk_location(run.host_slot, chunk_rows, row_bytes);
    let last_slot = (run.host_slot as usize)
        .checked_add(run.row_count - 1)
        .expect("host snapshot run slot overflow");
    assert_eq!(
        last_slot / chunk_rows,
        chunk_idx,
        "coalesced host snapshot run crosses a PinnedHost chunk boundary \
         (slot={}, row_count={}, chunk_rows={chunk_rows})",
        run.host_slot,
        run.row_count,
    );
    let nbytes = run
        .row_count
        .checked_mul(row_bytes)
        .expect("host snapshot run byte size overflow");
    (chunk_idx, offset, nbytes)
}

/// Formats a diagnostic warning when pinned host-snapshot allocation stopped early
/// below `target_host_rows` (e.g. under tight `RLIMIT_MEMLOCK` or host RAM pressure).
#[cfg_attr(not(any(feature = "server", test)), allow(dead_code))]
fn format_partial_allocation_warning(
    actual_host_rows: u32,
    target_host_rows: u32,
    row_bytes: usize,
) -> Option<String> {
    if actual_host_rows >= target_host_rows {
        return None;
    }
    let mib = 1024.0 * 1024.0;
    let actual_mib = (actual_host_rows as f64 * row_bytes as f64) / mib;
    let target_mib = (target_host_rows as f64 * row_bytes as f64) / mib;
    Some(format!(
        "host snapshot overflow allocated {actual_host_rows}/{target_host_rows} rows \
         ({actual_mib:.1}/{target_mib:.1} MiB) due to pinned host memory / RLIMIT_MEMLOCK \
         pressure; continuing with reduced host-snapshot capacity"
    ))
}

fn resolve_host_snapshot_device_address(
    row_index: u64,
    execution_rows: u32,
    host_rows: u32,
    chunk_rows: usize,
    row_bytes: usize,
    chunk_device_addresses: &[Option<u64>],
) -> flare_selene::Result<Option<u64>> {
    if row_index == 0 {
        return Err(flare_selene::geometry::invalid(
            "state slot 0 is reserved and cannot be resolved",
        ));
    }
    if row_index < u64::from(execution_rows) {
        return Ok(None);
    }
    let host_slot = row_index - u64::from(execution_rows);
    if host_slot >= u64::from(host_rows) {
        return Err(flare_selene::geometry::invalid(format!(
            "host snapshot row index {row_index} exceeds allocated host overflow pool ({execution_rows}..{})",
            u64::from(execution_rows) + u64::from(host_rows)
        )));
    }
    let (chunk_idx, offset) = chunk_location(host_slot as u32, chunk_rows, row_bytes);
    let base = chunk_device_addresses
        .get(chunk_idx)
        .copied()
        .flatten()
        .ok_or_else(|| {
            flare_selene::geometry::invalid(format!(
                "host snapshot chunk {chunk_idx} is not device-mapped for offload transfers"
            ))
        })?;
    let addr = base.checked_add(offset as u64).ok_or_else(|| {
        flare_selene::geometry::invalid("host snapshot device address overflow")
    })?;
    Ok(Some(addr))
}

struct HostChunk {
    host: PinnedHost,
    device_address: Option<u64>,
}

struct HostSnapshotChunks {
    geometry: HostChunkGeometry,
    row_bytes: usize,
    execution_rows: u32,
    usable_kv_pages: u32,
    chunks: Vec<HostChunk>,
    device_addresses: Vec<Option<u64>>,
}

impl crate::offload::RowAddressResolver for HostSnapshotChunks {
    fn resolve_row_address(&self, row_index: u64) -> flare_selene::Result<Option<u64>> {
        resolve_host_snapshot_device_address(
            row_index,
            self.execution_rows,
            self.geometry.host_rows(),
            self.geometry.chunk_rows(),
            self.row_bytes,
            &self.device_addresses,
        )
    }

    fn execution_rows(&self) -> u32 {
        self.execution_rows
    }

    fn host_rows(&self) -> u32 {
        self.geometry.host_rows()
    }

    fn usable_kv_pages(&self) -> u32 {
        self.usable_kv_pages
    }

    fn row_bytes(&self) -> usize {
        self.row_bytes
    }
}

/// Pure allocation, event-creation, warning-dispatch, and rewriter-assembly seam backing
/// [`HostSnapshotOverflow::allocate`].
///
/// Builds [`HostSnapshotRewriter`] and returns the single authoritative [`HostChunkGeometry`]
/// from one `allocate_chunks_with` call so rewriter split width and chunk storage cannot diverge,
/// and invokes `on_warning` only after `make_event` succeeds on a partial allocation.
#[cfg_attr(not(any(feature = "server", test)), allow(dead_code))]
fn allocate_overflow_with<B, E>(
    plan: &HostSnapshotPlan,
    alloc_chunk: impl FnMut(usize) -> Result<B>,
    make_event: impl FnOnce() -> Result<E>,
    mut on_warning: impl FnMut(&str),
) -> Result<Option<(HostSnapshotRewriter, HostChunkGeometry, Vec<B>, E)>> {
    let Some((geometry, chunks)) =
        allocate_chunks_with(plan.target_host_rows, plan.row_bytes, alloc_chunk)?
    else {
        return Ok(None);
    };
    let event = make_event()?;
    if let Some(warning) = format_partial_allocation_warning(
        geometry.host_rows(),
        plan.target_host_rows,
        plan.row_bytes,
    ) {
        on_warning(&warning);
    }
    let rewriter = HostSnapshotRewriter::from_plan(plan, geometry);
    Ok(Some((rewriter, geometry, chunks, event)))
}

/// Active per-rank pinned host-DRAM state-snapshot pool owned by [`super::GraphExecutor`].
///
/// Stored inside `GraphExecutor::Resources` so normal `close()` drains all CUDA streams
/// before dropping [`PinnedHost`] chunks, while `abandon()` leaks `Resources` safely if a
/// peer failure strands device work. When host prefix-cache offload is also active on the
/// rank, [`Self::row_backing`] shares an `Arc` to the device-mapped pinned chunks so the
/// offload worker thread can address virtual host-snapshot rows directly via CUDA UVA.
pub(crate) struct HostSnapshotOverflow {
    rewriter: HostSnapshotRewriter,
    chunks: Arc<HostSnapshotChunks>,
    restore_ready: Event,
}

impl HostSnapshotOverflow {
    /// Allocates chunked pinned host-DRAM snapshot storage for `plan` on the current CUDA
    /// context. When `device_mapped` is true, chunks are allocated with portable device-mapped
    /// pinned flags (`CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP`) so host prefix
    /// offload streams can copy virtual snapshot rows directly via CUDA UVA.
    ///
    /// If pinned allocation hits host memory or memlock limits partway through, retains the
    /// completed chunks (or returns `Ok(None)` to fall back to the GPU VMM path if fewer than
    /// [`MIN_HOST_SNAPSHOT_ROWS_PER_RANK`] rows could be allocated). Fatal CUDA driver or
    /// context errors are propagated as `Err`.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn allocate(
        stream: &Stream,
        plan: &HostSnapshotPlan,
        device_mapped: bool,
    ) -> Result<Option<Self>> {
        let Some((rewriter, geometry, chunks, restore_ready)) = allocate_overflow_with(
            plan,
            |nbytes| {
                if device_mapped {
                    let host = stream.mapped_host_buffer(nbytes)?;
                    let device_address = stream.mapped_address(&host)? as u64;
                    Ok(HostChunk {
                        host,
                        device_address: Some(device_address),
                    })
                } else {
                    Ok(HostChunk {
                        host: stream.host_buffer(nbytes)?,
                        device_address: None,
                    })
                }
            },
            || stream.event(),
            |warning| eprintln!("warning: {warning}"),
        )?
        else {
            return Ok(None);
        };
        let device_addresses = chunks.iter().map(|c| c.device_address).collect();

        Ok(Some(Self {
            rewriter,
            chunks: Arc::new(HostSnapshotChunks {
                geometry,
                row_bytes: plan.row_bytes,
                execution_rows: plan.execution_rows,
                usable_kv_pages: plan.usable_kv_pages,
                chunks,
                device_addresses,
            }),
            restore_ready,
        }))
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn row_backing(&self) -> Option<Arc<dyn crate::offload::RowAddressResolver>> {
        (!self.chunks.device_addresses.is_empty()
            && self.chunks.device_addresses.iter().all(Option::is_some))
        .then(|| Arc::clone(&self.chunks) as Arc<dyn crate::offload::RowAddressResolver>)
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn host_rows(&self) -> u32 {
        self.rewriter.host_rows()
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn usable_kv_pages(&self) -> u32 {
        self.rewriter.usable_kv_pages()
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn max_scheduled_batch(&self) -> usize {
        self.rewriter.max_scheduled_batch()
    }

    pub(crate) fn device_row_address(&self, gpu_state_row: u32) -> usize {
        self.rewriter.device_row_address(gpu_state_row)
    }

    pub(crate) fn restore_ready(&self) -> &Event {
        &self.restore_ready
    }

    /// Resolves a coalesced run into `(host_chunk, byte_offset, nbytes)`.
    ///
    /// # Panics
    ///
    /// Panics fail-closed (never returning `Err`) if `run` violates [`host_run_bounds`] or
    /// exceeds the backing [`PinnedHost`] chunk length.
    pub(crate) fn host_run_location(&self, run: RowTransferRun) -> (&PinnedHost, usize, usize) {
        debug_assert_eq!(self.rewriter.geometry, self.chunks.geometry);
        let row_bytes = self.rewriter.row_bytes();
        let (chunk_idx, offset, nbytes) =
            host_run_bounds(run, self.chunks.geometry.chunk_rows(), row_bytes);
        let host = &self.chunks.chunks[chunk_idx].host;
        assert!(
            offset + nbytes <= host.bytes().len(),
            "coalesced host snapshot run exceeds PinnedHost chunk length"
        );
        (host, offset, nbytes)
    }

    pub(crate) fn prepared_runs(&self) -> &[RowTransferRun] {
        &self.rewriter.scratch_runs
    }

    pub(crate) fn prepare_step(
        &mut self,
        graph_index: usize,
        kind: GraphKind,
        uploads: &[Upload<'_>],
        frame_input: &mut [u8],
    ) -> Result<HostTransferDirection> {
        Ok(self
            .rewriter
            .prepare_step(graph_index, kind, uploads, frame_input)?
            .direction)
    }
}

fn read_int_le(bytes: &[u8], offset: usize, dtype: Dtype) -> Result<i64> {
    let size = dtype.size();
    let slice = bytes
        .get(offset..offset.saturating_add(size))
        .ok_or_else(|| Error::execution(ExecutionError::Upload, "staged input offset out of bounds"))?;
    match dtype {
        Dtype::Int32 => Ok(i64::from(i32::from_le_bytes(slice.try_into().unwrap()))),
        Dtype::Int64 => Ok(i64::from_le_bytes(slice.try_into().unwrap())),
        _ => Err(Error::execution(
            ExecutionError::State,
            "unsupported integer dtype for host snapshot rewrite",
        )),
    }
}

#[cfg(test)]
fn encode_int_le(dtype: Dtype, value: i64) -> Result<([u8; 8], usize)> {
    let mut out = [0u8; 8];
    match dtype {
        Dtype::Int32 => {
            let v = i32::try_from(value).map_err(|_| {
                Error::execution(ExecutionError::Upload, "physical state row exceeds i32")
            })?;
            out[..4].copy_from_slice(&v.to_le_bytes());
            Ok((out, 4))
        }
        Dtype::Int64 => {
            out.copy_from_slice(&value.to_le_bytes());
            Ok((out, 8))
        }
        _ => Err(Error::execution(
            ExecutionError::State,
            "unsupported integer dtype for host snapshot rewrite",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use crate::execution::{GraphKind, Upload};
    use crate::model::{ParallelismContract, SamplingParameters, testing};
    use crate::scheduler::SchedulerLimits;
    use flare_selene::{CacheGeometry, Plane};

    fn dp_ep_fixture(
        max_active: usize,
        pages: u32,
        snapshots: u32,
        alias_pages: u32,
        row_bytes: usize,
        add_b64_snap_restore: bool,
    ) -> (ModelConfig, ExecutionManifest) {
        let contract = testing::metadata();
        let mut config = ModelConfig {
            completion_token_capacity: 16,
            max_top_logprobs: 0,
            logprob_token_id_capacity: 0,
            prepared_sequence_tokens: 2048,
            contract,
            identity: [1; 32],
            model_id: "dsv41-test".into(),
            limits: SchedulerLimits {
                request_slots: max_active,
                max_active,
                max_sequence_tokens: 2048,
                prefill_chunk_size: 512,
                pages,
                snapshots,
            },
            eos_token_ids: vec![1],
            sampling_ranges: Default::default(),
            sampling_defaults: SamplingParameters::default(),
            max_new_tokens: 256,
            speculative_widths: Vec::new(),
            speculative_fixed_width: None,
            speculative_token_capacity: 512,
            decode_weight_bytes: 0,
            parallelism: ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        };

        let mut manifest = testing::manifest(&config);
        if add_b64_snap_restore {
            let mut extra_graphs = Vec::new();
            let mut extra_contracts = Vec::new();
            for g in &manifest.graphs {
                if matches!(g.kind, GraphKind::Snapshot | GraphKind::Restore)
                    && g.batch_capacity == 4
                {
                    let mut gc = config.contract.graph(&g.name).unwrap().clone();
                    let new_name = format!("{}_b64", g.name);
                    gc.graph = new_name.clone();
                    extra_contracts.push(gc);

                    let mut gd = g.clone();
                    gd.name = new_name;
                    gd.batch_capacity = 64;
                    for b in &mut gd.input_bindings {
                        if b.buffer_name == "state_destination_slots"
                            || b.buffer_name == "state_source_slots"
                        {
                            b.nbytes = 64 * 8;
                        }
                    }
                    extra_graphs.push(gd);
                }
            }
            config.contract.graphs.extend(extra_contracts);
            manifest.graphs.extend(extra_graphs);
        }
        let execution_rows = 1 + max_active;
        let total_rows = execution_rows + snapshots as usize;
        if let Some(pool) = manifest.buffers.iter_mut().find(|b| b.name == "state_pool") {
            pool.address = 0x1000_0000;
            pool.dtype = Dtype::Uint8;
            pool.shape = vec![total_rows, row_bytes];
            pool.strides = vec![row_bytes, 1];
            pool.nbytes = total_rows * row_bytes;
        }
        // Build descending top-of-pool aliases matching `runtime_core::cache_memory::Layout`.
        let mut snapshot_pages = Vec::with_capacity(snapshots as usize);
        let mut cursor = pages;
        for _ in 0..snapshots {
            let start = cursor.saturating_sub(alias_pages);
            snapshot_pages.push(start..cursor);
            cursor = start;
        }
        manifest.cache = Some(CacheGeometry {
            placement: Default::default(),
            codec_fields: Vec::new(),
            snapshot_pages,
            page_tokens: 128,
            page_capacity: u64::from(pages),
            row_capacity: total_rows as u64,
            row: Plane {
                name: "state_pool".into(),
                address: 0x1000_0000,
                unit_bytes: row_bytes as u64,
            },
            planes: vec![Plane {
                name: "kv_plane".into(),
                address: 0x2000_0000,
                unit_bytes: 128 * 1024,
            }],
        });
        config.limits.snapshots = snapshots;
        (config, manifest)
    }

    #[test]
    fn plan_carves_top_of_pool_transfer_rows_and_excludes_aliased_kv_pages() {
        // C1024-like geometry: 256/rank, 92,387 pages, 2,797 snapshots, 33 pages/snap, 3.04 MiB/row.
        let (config, manifest) = dp_ep_fixture(256, 92_387, 2_797, 33, 3_043_840, true);
        let avail_256gib = 256u64 << 30;
        let plan = HostSnapshotPlan::plan(&config, &manifest, Some(avail_256gib))
            .expect("DP-EP VMM-aliased C1024 geometry should activate host overflow");

        assert_eq!(plan.execution_rows, 257);
        assert_eq!(plan.physical_rows, 257 + 2_797);
        assert_eq!(plan.transfer_state_rows.len(), MAX_TRANSFER_ROWS);
        assert_eq!(plan.max_scheduled_batch, MAX_TRANSFER_ROWS);
        assert_eq!(plan.target_host_rows, DEFAULT_HOST_SNAPSHOT_ROWS_PER_RANK);
        assert_eq!(plan.usable_kv_pages, 92_387 - 32 * 33);

        // Disjointness invariant: no KV page in 0..usable_kv_pages aliases any carved transfer row.
        let aliases = &manifest.cache.as_ref().unwrap().snapshot_pages;
        for &gpu_row in &plan.transfer_state_rows {
            let snap_idx = (gpu_row - plan.execution_rows) as usize;
            let range = &aliases[snap_idx];
            assert!(
                range.is_empty() || range.start >= plan.usable_kv_pages,
                "transfer row {gpu_row} alias {range:?} overlaps usable KV 0..{}",
                plan.usable_kv_pages
            );
        }
    }

    #[test]
    fn plan_declines_non_dp_ep_small_alias_or_low_host_ram() {
        let (mut config, manifest) = dp_ep_fixture(64, 92_387, 2_797, 33, 3_043_840, false);
        config.parallelism = ParallelismContract::Tp;
        assert!(HostSnapshotPlan::plan(&config, &manifest, Some(256u64 << 30)).is_none());

        let (config_small_alias, manifest_small_alias) =
            dp_ep_fixture(64, 4096, 128, 4, 4096, false);
        assert!(
            HostSnapshotPlan::plan(&config_small_alias, &manifest_small_alias, Some(256u64 << 30))
                .is_none()
        );

        let (config_c1024, manifest_c1024) = dp_ep_fixture(256, 92_387, 2_797, 33, 3_043_840, false);
        // Only 128 MiB available host RAM -> < 64 rows per rank -> graceful None.
        assert!(HostSnapshotPlan::plan(&config_c1024, &manifest_c1024, Some(128u64 << 20)).is_none());
    }

    #[test]
    fn snapshot_and_restore_roundtrip_deduplicates_and_preserves_exact_bytes() {
        let row_bytes = 64;
        let (config, manifest) = dp_ep_fixture(8, 4096, 64, 16, row_bytes, false);
        let plan = HostSnapshotPlan::plan(&config, &manifest, Some(64u64 << 30)).unwrap();
        let mut rewriter = HostSnapshotRewriter::from_plan(
            &plan,
            HostChunkGeometry::new(128, HOST_ALLOC_CHUNK_ROWS),
        );

        let snap_idx = manifest
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Snapshot && g.batch_capacity == 4)
            .unwrap();
        let rest_idx = manifest
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Restore && g.batch_capacity == 4)
            .unwrap();
        let snap_live_buf = plan.bindings[snap_idx]
            .as_ref()
            .unwrap()
            .live_rows_buffer
            .as_str();
        let rest_live_buf = plan.bindings[rest_idx]
            .as_ref()
            .unwrap()
            .live_rows_buffer
            .as_str();

        // Simulated GPU state_pool and pinned host DRAM.
        let mut gpu_state_pool = vec![0u8; plan.physical_rows as usize * row_bytes];
        let mut host_pool = vec![0u8; 128 * row_bytes];

        // Seed live execution rows 1 and 2 with distinct byte patterns.
        let live1_pattern: Vec<u8> = (0..row_bytes as u8).map(|i| i.wrapping_mul(3).wrapping_add(7)).collect();
        let live2_pattern: Vec<u8> = (0..row_bytes as u8).map(|i| i.wrapping_mul(5).wrapping_add(11)).collect();
        gpu_state_pool[row_bytes..2 * row_bytes].copy_from_slice(&live1_pattern);
        gpu_state_pool[2 * row_bytes..3 * row_bytes].copy_from_slice(&live2_pattern);

        // Snapshot live rows 1 & 2 into virtual host slots 100 & 101 (beyond physical_rows = 73!).
        let v_slot_100 = i64::from(plan.execution_rows + 100);
        let v_slot_101 = i64::from(plan.execution_rows + 101);
        assert!(v_slot_100 as u32 >= plan.physical_rows);
        let snap_graph = &manifest.graphs[snap_idx];
        let mut snap_frame = vec![0u8; manifest.input_frame_bytes];
        let live_rows_bytes = 2i32.to_le_bytes();
        let dest_bytes: Vec<u8> = [v_slot_100, v_slot_101, 0, 0]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect();
        let live_bind = snap_graph.input_bindings.iter().find(|b| b.buffer_name == snap_live_buf).unwrap();
        let dest_bind = snap_graph.input_bindings.iter().find(|b| b.buffer_name == "state_destination_slots").unwrap();
        snap_frame[live_bind.host_offset..live_bind.host_offset + 4].copy_from_slice(&live_rows_bytes);
        snap_frame[dest_bind.host_offset..dest_bind.host_offset + dest_bytes.len()].copy_from_slice(&dest_bytes);
        let snap_uploads = [
            Upload { buffer: snap_live_buf, offset: 0, bytes: &live_rows_bytes },
            Upload { buffer: "state_destination_slots", offset: 0, bytes: &dest_bytes },
        ];

        let snap_xfer = rewriter
            .prepare_step(snap_idx, GraphKind::Snapshot, &snap_uploads, &mut snap_frame)
            .unwrap();
        assert_eq!(snap_xfer.direction, HostTransferDirection::DeviceToHost);
        assert_eq!(snap_xfer.copies.len(), 2);
        let gpu_dst_0 = i64::from_le_bytes(snap_frame[dest_bind.host_offset..dest_bind.host_offset + 8].try_into().unwrap()) as u32;
        let gpu_dst_1 = i64::from_le_bytes(snap_frame[dest_bind.host_offset + 8..dest_bind.host_offset + 16].try_into().unwrap()) as u32;
        assert!(gpu_dst_0 >= plan.execution_rows && gpu_dst_0 < plan.physical_rows);
        assert!(gpu_dst_1 >= plan.execution_rows && gpu_dst_1 < plan.physical_rows);
        assert_ne!(gpu_dst_0, gpu_dst_1);

        // Simulate signed Snapshot graph copy (live -> carved GPU transfer rows), then DtoH.
        let copy0 = gpu_state_pool[row_bytes..2 * row_bytes].to_vec();
        let copy1 = gpu_state_pool[2 * row_bytes..3 * row_bytes].to_vec();
        gpu_state_pool[gpu_dst_0 as usize * row_bytes..(gpu_dst_0 as usize + 1) * row_bytes]
            .copy_from_slice(&copy0);
        gpu_state_pool[gpu_dst_1 as usize * row_bytes..(gpu_dst_1 as usize + 1) * row_bytes]
            .copy_from_slice(&copy1);
        for c in snap_xfer.copies {
            let src = &gpu_state_pool[c.gpu_state_row as usize * row_bytes..(c.gpu_state_row as usize + 1) * row_bytes];
            host_pool[c.host_slot as usize * row_bytes..(c.host_slot as usize + 1) * row_bytes]
                .copy_from_slice(src);
        }

        // Clobber carved GPU transfer rows to prove Restore actually reloads from host DRAM.
        gpu_state_pool[gpu_dst_0 as usize * row_bytes..(gpu_dst_0 as usize + 1) * row_bytes].fill(0xAA);
        gpu_state_pool[gpu_dst_1 as usize * row_bytes..(gpu_dst_1 as usize + 1) * row_bytes].fill(0xBB);

        // Restore 3 lanes: lanes 0 & 2 share host slot 100 (deduplicated!), lane 1 restores 101.
        let rest_graph = &manifest.graphs[rest_idx];
        let mut rest_frame = vec![0u8; manifest.input_frame_bytes];
        let rest_live_bytes = 3i32.to_le_bytes();
        let src_bytes: Vec<u8> = [v_slot_100, v_slot_101, v_slot_100, 0]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect();
        let r_live_bind = rest_graph.input_bindings.iter().find(|b| b.buffer_name == rest_live_buf).unwrap();
        let r_src_bind = rest_graph.input_bindings.iter().find(|b| b.buffer_name == "state_source_slots").unwrap();
        rest_frame[r_live_bind.host_offset..r_live_bind.host_offset + 4].copy_from_slice(&rest_live_bytes);
        rest_frame[r_src_bind.host_offset..r_src_bind.host_offset + src_bytes.len()].copy_from_slice(&src_bytes);
        let rest_uploads = [
            Upload { buffer: rest_live_buf, offset: 0, bytes: &rest_live_bytes },
            Upload { buffer: "state_source_slots", offset: 0, bytes: &src_bytes },
        ];

        let rest_xfer = rewriter
            .prepare_step(rest_idx, GraphKind::Restore, &rest_uploads, &mut rest_frame)
            .unwrap();
        assert_eq!(rest_xfer.direction, HostTransferDirection::HostToDevice);
        // 3 lanes referencing 2 distinct checkpoints -> only 2 HtoD DMAs!
        assert_eq!(rest_xfer.copies.len(), 2);
        let r_gpu_0 = i64::from_le_bytes(rest_frame[r_src_bind.host_offset..r_src_bind.host_offset + 8].try_into().unwrap()) as u32;
        let r_gpu_1 = i64::from_le_bytes(rest_frame[r_src_bind.host_offset + 8..r_src_bind.host_offset + 16].try_into().unwrap()) as u32;
        let r_gpu_2 = i64::from_le_bytes(rest_frame[r_src_bind.host_offset + 16..r_src_bind.host_offset + 24].try_into().unwrap()) as u32;
        assert_eq!(r_gpu_0, r_gpu_2, "shared prefix restore must reuse the same carved GPU row");
        assert_ne!(r_gpu_0, r_gpu_1);

        // Execute HtoD copies, then verify carved GPU rows hold the exact original bytes.
        for c in rest_xfer.copies {
            let src = &host_pool[c.host_slot as usize * row_bytes..(c.host_slot as usize + 1) * row_bytes];
            gpu_state_pool[c.gpu_state_row as usize * row_bytes..(c.gpu_state_row as usize + 1) * row_bytes]
                .copy_from_slice(src);
        }
        assert_eq!(
            &gpu_state_pool[r_gpu_0 as usize * row_bytes..(r_gpu_0 as usize + 1) * row_bytes],
            live1_pattern.as_slice()
        );
        assert_eq!(
            &gpu_state_pool[r_gpu_1 as usize * row_bytes..(r_gpu_1 as usize + 1) * row_bytes],
            live2_pattern.as_slice()
        );
    }

    #[test]
    fn rewriter_rejects_out_of_range_and_duplicate_snapshot_destinations() {
        let (config, manifest) = dp_ep_fixture(8, 4096, 64, 16, 64, false);
        let plan = HostSnapshotPlan::plan(&config, &manifest, Some(64u64 << 30)).unwrap();
        let mut rewriter = HostSnapshotRewriter::from_plan(
            &plan,
            HostChunkGeometry::new(128, HOST_ALLOC_CHUNK_ROWS),
        );
        let snap_idx = manifest
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Snapshot && g.batch_capacity == 4)
            .unwrap();
        let snap_live_buf = plan.bindings[snap_idx]
            .as_ref()
            .unwrap()
            .live_rows_buffer
            .as_str();
        let snap_graph = &manifest.graphs[snap_idx];
        let live_bind = snap_graph.input_bindings.iter().find(|b| b.buffer_name == snap_live_buf).unwrap();
        let dest_bind = snap_graph.input_bindings.iter().find(|b| b.buffer_name == "state_destination_slots").unwrap();

        // Duplicate destination host slot in one Snapshot batch must be rejected.
        let mut frame = vec![0u8; manifest.input_frame_bytes];
        let live_bytes = 2i32.to_le_bytes();
        let dup_row = i64::from(plan.execution_rows + 5);
        let dest_bytes: Vec<u8> = [dup_row, dup_row, 0, 0]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect();
        frame[live_bind.host_offset..live_bind.host_offset + 4].copy_from_slice(&live_bytes);
        frame[dest_bind.host_offset..dest_bind.host_offset + dest_bytes.len()].copy_from_slice(&dest_bytes);
        let uploads = [
            Upload { buffer: snap_live_buf, offset: 0, bytes: &live_bytes },
            Upload { buffer: "state_destination_slots", offset: 0, bytes: &dest_bytes },
        ];
        assert!(
            rewriter
                .prepare_step(snap_idx, GraphKind::Snapshot, &uploads, &mut frame)
                .is_err()
        );

        // Out-of-bounds host slot (>= 128) must be rejected.
        let oob_row = i64::from(plan.execution_rows + 128);
        let oob_bytes: Vec<u8> = [oob_row, 0, 0, 0]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect();
        let one_live = 1i32.to_le_bytes();
        frame[live_bind.host_offset..live_bind.host_offset + 4].copy_from_slice(&one_live);
        frame[dest_bind.host_offset..dest_bind.host_offset + oob_bytes.len()].copy_from_slice(&oob_bytes);
        let uploads_oob = [
            Upload { buffer: snap_live_buf, offset: 0, bytes: &one_live },
            Upload { buffer: "state_destination_slots", offset: 0, bytes: &oob_bytes },
        ];
        assert!(
            rewriter
                .prepare_step(snap_idx, GraphKind::Snapshot, &uploads_oob, &mut frame)
                .is_err()
        );
    }

    #[test]
    fn available_host_memory_bytes_clamps_fake_cgroup_v1_and_v2_limits_and_bounds_plan() {
        let gib = 1u64 << 30;
        let meminfo = format!(
            "MemTotal:       {} kB\nMemFree:        {} kB\nMemAvailable:   {} kB\n",
            (256 * gib) / 1024,
            (128 * gib) / 1024,
            (200 * gib) / 1024,
        );

        // Cross-platform meminfo + clamp pipeline (exercises non-Linux targets too).
        assert_eq!(
            available_host_memory_bytes_from(&meminfo, |a, t| (a.min(t), t)),
            Ok(200 * gib)
        );
        assert_eq!(
            available_host_memory_bytes_from(&meminfo, |a, t| (a.min(12 * gib), t.min(16 * gib))),
            Ok(12 * gib)
        );
        let missing_avail_err =
            available_host_memory_bytes_from("MemTotal: 1024 kB\n", |a, t| (a, t))
                .expect_err("meminfo without MemAvailable/MemFree must return an explicit error");
        assert!(
            missing_avail_err.contains("MemAvailable") || missing_avail_err.contains("memory"),
            "unexpected error for missing MemAvailable: {missing_avail_err}"
        );
        let missing_total_err =
            available_host_memory_bytes_from("MemAvailable: 1024 kB\n", |a, t| (a, t))
                .expect_err("meminfo without MemTotal must return an explicit error");
        assert!(
            missing_total_err.contains("MemTotal"),
            "unexpected error for missing MemTotal: {missing_total_err}"
        );

        #[cfg(target_os = "linux")]
        {
            use std::fs;
            let selene_avail =
                flare_selene::offload::host_pool_budget_and_total_with_reserve(0, false)
                    .ok()
                    .map(|(free, _)| free);
            assert_eq!(
                available_host_memory_bytes().is_some(),
                selene_avail.is_some(),
                "host snapshot RAM probe must delegate to cgroup-clamped flare_selene budget"
            );

            // Drive real fake cgroup v2 & v1 files through `flare_eos::clamp_linux_cgroup_memory_at`.
            let root = std::env::temp_dir().join(format!(
                "helios-host-snapshot-cgroup-test-{}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&root);

            // 1. cgroup v2: parent limit 32 GiB, current 10 GiB, reclaimable inactive_file 4 GiB
            //    -> effective used = 6 GiB -> clamped available = 26 GiB (not host's 200 GiB).
            let v2_leaf = root.join("slice/leaf");
            fs::create_dir_all(&v2_leaf).unwrap();
            fs::write(root.join("slice/memory.max"), format!("{}\n", 32 * gib)).unwrap();
            fs::write(root.join("slice/memory.current"), format!("{}\n", 10 * gib)).unwrap();
            fs::write(
                root.join("slice/memory.stat"),
                format!("anon {}\ninactive_file {}\n", 6 * gib, 4 * gib),
            )
            .unwrap();
            fs::write(v2_leaf.join("memory.max"), "max\n").unwrap();
            let v2_avail = available_host_memory_bytes_from(&meminfo, |a, t| {
                flare_eos::clamp_linux_cgroup_memory_at(a, t, "0::/slice/leaf\n", &root)
            })
            .expect("cgroup v2 meminfo");
            assert_eq!(v2_avail, 26 * gib);

            // 2. cgroup v2 tight cap (1 GiB limit, 900 MiB non-reclaimable -> 124 MiB free)
            //    must cause `HostSnapshotPlan::plan` to refuse C1024 activation (`None`) instead
            //    of planning against the host's unclamped 200 GiB.
            let mib = 1u64 << 20;
            fs::write(v2_leaf.join("memory.max"), format!("{}\n", gib)).unwrap();
            fs::write(v2_leaf.join("memory.current"), format!("{}\n", 900 * mib)).unwrap();
            fs::write(v2_leaf.join("memory.stat"), "inactive_file 0\n").unwrap();
            let v2_tight = available_host_memory_bytes_from(&meminfo, |a, t| {
                flare_eos::clamp_linux_cgroup_memory_at(a, t, "0::/slice/leaf\n", &root)
            })
            .expect("cgroup v2 tight meminfo");
            assert_eq!(v2_tight, 124 * mib);
            let (config_c1024, manifest_c1024) =
                dp_ep_fixture(256, 92_387, 2_797, 33, 3_043_840, false);
            assert!(
                HostSnapshotPlan::plan(&config_c1024, &manifest_c1024, Some(v2_tight)).is_none(),
                "tight cgroup v2 cap ({v2_tight}) must block host-snapshot activation"
            );
            assert!(
                HostSnapshotPlan::plan(&config_c1024, &manifest_c1024, Some(v2_avail)).is_some(),
                "26 GiB cgroup v2 cap must permit host-snapshot activation"
            );

            // 3. cgroup v1: 16 GiB limit, 6 GiB usage, 2 GiB total_inactive_file -> 12 GiB free.
            let v1_leaf = root.join("memory/job");
            fs::create_dir_all(&v1_leaf).unwrap();
            fs::write(
                v1_leaf.join("memory.limit_in_bytes"),
                format!("{}\n", 16 * gib),
            )
            .unwrap();
            fs::write(
                v1_leaf.join("memory.usage_in_bytes"),
                format!("{}\n", 6 * gib),
            )
            .unwrap();
            fs::write(
                v1_leaf.join("memory.stat"),
                format!("total_inactive_file {}\n", 2 * gib),
            )
            .unwrap();
            let v1_avail = available_host_memory_bytes_from(&meminfo, |a, t| {
                flare_eos::clamp_linux_cgroup_memory_at(a, t, "4:memory:/job\n", &root)
            })
            .expect("cgroup v1 meminfo");
            assert_eq!(v1_avail, 12 * gib);

            let _ = fs::remove_dir_all(&root);
        }
    }

    #[test]
    fn plan_prefers_unaliased_padding_rows_and_caps_excluded_kv_pages() {
        let (config, mut manifest) = dp_ep_fixture(8, 256, 16, 16, 64, false);
        // Make the last two physical snapshot slots unaliased alignment padding (`0..0`).
        let aliases = &mut manifest.cache.as_mut().unwrap().snapshot_pages;
        aliases[14] = 0..0;
        aliases[15] = 0..0;
        // Total KV pages = 256 -> max_excluded = 256 / 8 = 32 pages (= 2 aliased rows of 16 pages).
        // With 2 unaliased rows (0 pages) + 2 top aliased rows (32 pages), plan should pick 4 transfer rows.
        let plan = HostSnapshotPlan::plan(&config, &manifest, Some(64u64 << 30))
            .expect("should fit 4 transfer rows within 1/8 KV exclusion bound");
        assert_eq!(plan.transfer_state_rows.len(), 4);
        assert_eq!(plan.transfer_state_rows[0], plan.execution_rows + 14);
        assert_eq!(plan.transfer_state_rows[1], plan.execution_rows + 15);
        assert!(256 - plan.usable_kv_pages <= 32);

        let rank_cfg = plan.rank_model_config(&config, 256);
        assert_eq!(rank_cfg.limits.pages, plan.usable_kv_pages);
        assert_eq!(rank_cfg.limits.snapshots, 256);
    }

    #[test]
    fn plan_declines_non_snapshot_graph_binding_prefix_or_snapshot_row() {
        let (mut config, manifest) = dp_ep_fixture(8, 4096, 64, 16, 64, false);
        assert!(HostSnapshotPlan::plan(&config, &manifest, Some(64u64 << 30)).is_some());

        // Inject a `PrefixStateRow` input onto a Decode graph -> planner must decline (`None`).
        let decode_contract = config
            .contract
            .graphs
            .iter_mut()
            .find(|g| g.kind == crate::model::contract::GraphOperation::Decode)
            .unwrap();
        decode_contract.inputs.push(testing::binding(
            "state_source_slots",
            ValueSource::PrefixStateRow,
            InputIndexing::SubmissionRow,
            0,
            0,
        ));
        assert!(HostSnapshotPlan::plan(&config, &manifest, Some(64u64 << 30)).is_none());
    }

    #[test]
    fn plan_declines_non_unit_width_state_row_binding() {
        let (config, mut manifest) = dp_ep_fixture(8, 4096, 64, 16, 64, false);
        assert!(HostSnapshotPlan::plan(&config, &manifest, Some(64u64 << 30)).is_some());

        // Widen `state_source_slots` to width 2 -> planner must fail closed (`None`).
        let buf = manifest
            .buffers
            .iter_mut()
            .find(|b| b.name == "state_source_slots")
            .unwrap();
        buf.shape = vec![8, 2];
        buf.strides = vec![2, 1];
        buf.nbytes = 8 * 2 * buf.dtype.size();
        assert!(HostSnapshotPlan::plan(&config, &manifest, Some(64u64 << 30)).is_none());
    }

    #[test]
    fn allocate_chunks_handles_partial_oom_fallback_and_propagates_driver_errors() {
        let row_bytes = 128;

        // 1. Full allocation across multiple chunks + tail chunk, verifying `chunk_location`.
        let (geom, chunks) = allocate_chunks_with(150, row_bytes, |nbytes| Ok(vec![0u8; nbytes]))
            .unwrap()
            .expect("full allocation should succeed");
        let chunk_rows = geom.chunk_rows();
        let actual = geom.host_rows();
        assert_eq!(chunk_rows, HOST_ALLOC_CHUNK_ROWS);
        assert_eq!(actual, 150);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].len(), 64 * row_bytes);
        assert_eq!(chunks[1].len(), 64 * row_bytes);
        assert_eq!(chunks[2].len(), 22 * row_bytes);
        for slot in 0..actual {
            let (c_idx, off) = chunk_location(slot, chunk_rows, row_bytes);
            assert!(off + row_bytes <= chunks[c_idx].len());
        }
        assert_eq!(chunk_location(0, chunk_rows, row_bytes), (0, 0));
        assert_eq!(chunk_location(64, chunk_rows, row_bytes), (1, 0));
        assert_eq!(chunk_location(149, chunk_rows, row_bytes), (2, 21 * row_bytes));

        // 2. Partial OOM after 2 chunks (128 >= MIN 64) retains completed chunks cleanly.
        let mut calls = 0usize;
        let oom_err = || {
            Error::from(ExecutionError::Driver(crate::CudaError {
                operation: "cuMemHostAlloc".into(),
                code: CUDA_ERROR_OUT_OF_MEMORY,
                name: "CUDA_ERROR_OUT_OF_MEMORY".into(),
                description: "out of memory".into(),
            }))
        };
        let (partial_geom, partial_chunks) = allocate_chunks_with(256, row_bytes, |nbytes| {
            calls += 1;
            if calls <= 2 {
                Ok(vec![0u8; nbytes])
            } else {
                Err(oom_err())
            }
        })
        .unwrap()
        .expect("128 allocated rows should stay active");
        assert_eq!(partial_geom.host_rows(), 128);
        assert_eq!(partial_chunks.len(), 2);

        // 3. Immediate OS memlock limit (0 chunks < MIN 64) degrades gracefully to Ok(None).
        let memlock_err = Error::from(ExecutionError::Driver(crate::CudaError {
            operation: "cuMemHostAlloc".into(),
            code: CUDA_ERROR_OPERATING_SYSTEM,
            name: "CUDA_ERROR_OPERATING_SYSTEM".into(),
            description: "memlock limit".into(),
        }));
        assert!(
            allocate_chunks_with::<Vec<u8>>(256, row_bytes, |_| Err(memlock_err.clone()))
                .unwrap()
                .is_none()
        );

        // 4. Fatal non-OOM driver error (e.g. invalid context) propagates as Err (fail-closed).
        let ctx_err = Error::from(ExecutionError::Driver(crate::CudaError {
            operation: "cuCtxGetCurrent".into(),
            code: 201,
            name: "CUDA_ERROR_INVALID_CONTEXT".into(),
            description: "invalid device context".into(),
        }));
        assert!(allocate_chunks_with::<Vec<u8>>(256, row_bytes, |_| Err(ctx_err.clone())).is_err());
    }

    #[test]
    fn resolve_host_snapshot_device_address_maps_virtual_chunks_and_fails_closed() {
        let execution_rows = 257u32;
        let host_rows = 128u32;
        let chunk_rows = 64usize;
        let row_bytes = 4096usize;
        let addrs = [Some(0x10_0000_0000u64), Some(0x20_0000_0000u64)];

        // Slot 0 is reserved.
        assert!(
            resolve_host_snapshot_device_address(
                0,
                execution_rows,
                host_rows,
                chunk_rows,
                row_bytes,
                &addrs,
            )
            .is_err()
        );
        // Live execution rows resolve to None (stay on GPU state_pool).
        assert_eq!(
            resolve_host_snapshot_device_address(
                1,
                execution_rows,
                host_rows,
                chunk_rows,
                row_bytes,
                &addrs,
            )
            .unwrap(),
            None
        );
        assert_eq!(
            resolve_host_snapshot_device_address(
                u64::from(execution_rows - 1),
                execution_rows,
                host_rows,
                chunk_rows,
                row_bytes,
                &addrs,
            )
            .unwrap(),
            None
        );
        // First virtual host slot (chunk 0, offset 0).
        assert_eq!(
            resolve_host_snapshot_device_address(
                u64::from(execution_rows),
                execution_rows,
                host_rows,
                chunk_rows,
                row_bytes,
                &addrs,
            )
            .unwrap(),
            Some(0x10_0000_0000)
        );
        // Last slot of chunk 0 and first slot of chunk 1.
        assert_eq!(
            resolve_host_snapshot_device_address(
                u64::from(execution_rows + 63),
                execution_rows,
                host_rows,
                chunk_rows,
                row_bytes,
                &addrs,
            )
            .unwrap(),
            Some(0x10_0000_0000 + 63 * 4096)
        );
        assert_eq!(
            resolve_host_snapshot_device_address(
                u64::from(execution_rows + 64),
                execution_rows,
                host_rows,
                chunk_rows,
                row_bytes,
                &addrs,
            )
            .unwrap(),
            Some(0x20_0000_0000)
        );
        // Out-of-range virtual slot and unmapped chunks fail closed.
        assert!(
            resolve_host_snapshot_device_address(
                u64::from(execution_rows + host_rows),
                execution_rows,
                host_rows,
                chunk_rows,
                row_bytes,
                &addrs,
            )
            .is_err()
        );
        assert!(
            resolve_host_snapshot_device_address(
                u64::from(execution_rows),
                execution_rows,
                host_rows,
                chunk_rows,
                row_bytes,
                &[None, Some(0x20_0000_0000)],
            )
            .is_err()
        );
    }

    #[test]
    fn plan_scales_host_snapshot_rows_for_c2048_and_caps_at_32gib_per_rank() {
        let row_bytes = 3_043_840;
        // C512 (128/rank): stays at 4,096 floor without bloating host RAM.
        let (cfg_512, man_512) = dp_ep_fixture(128, 92_387, 2_797, 33, row_bytes, true);
        let plan_512 = HostSnapshotPlan::plan(&cfg_512, &man_512, Some(512u64 << 30)).unwrap();
        assert_eq!(plan_512.target_host_rows, DEFAULT_HOST_SNAPSHOT_ROWS_PER_RANK);
        assert_eq!(plan_512.desired_host_rows, DEFAULT_HOST_SNAPSHOT_ROWS_PER_RANK);
        assert!(plan_512.format_budget_clamp_warning(4, Some(512u64 << 30)).is_none());

        // C2048 (512/rank): on 128 GiB uncommitted RAM, 50% budget (16 GiB/rank) yields 5,644 rows
        // with a RAM-clamp warning; on 225 GiB post-Engram RAM (512 GiB host after 188.8 GiB
        // mapped Engram) and on 256 GiB / 512 GiB, reaches the full 8,192 rows/rank target
        // (92.9 GiB fleet) while keeping >50% of uncommitted host RAM unpinned.
        let (cfg_2048, man_2048) = dp_ep_fixture(512, 92_387, 2_797, 33, row_bytes, true);
        let plan_2048_128g =
            HostSnapshotPlan::plan(&cfg_2048, &man_2048, Some(128u64 << 30)).unwrap();
        let expected_16g_rows = ((16u64 << 30) / row_bytes as u64) as u32;
        assert_eq!(plan_2048_128g.target_host_rows, expected_16g_rows);
        assert_eq!(plan_2048_128g.desired_host_rows, 512 * HOST_SNAPSHOT_ROWS_PER_ACTIVE_LANE);
        assert!(plan_2048_128g.target_host_rows > DEFAULT_HOST_SNAPSHOT_ROWS_PER_RANK);
        let clamp_warn = plan_2048_128g
            .format_budget_clamp_warning(4, Some(128u64 << 30))
            .expect("128 GiB post-reserve RAM clamps C2048 below 8,192 rows/rank and must warn");
        assert!(
            clamp_warn.contains("5644/8192 rows/rank") && clamp_warn.contains("post-reserve available host RAM"),
            "unexpected RAM-clamp warning: {clamp_warn}"
        );

        let plan_2048_225g =
            HostSnapshotPlan::plan(&cfg_2048, &man_2048, Some(225u64 << 30)).unwrap();
        assert_eq!(
            plan_2048_225g.target_host_rows,
            512 * HOST_SNAPSHOT_ROWS_PER_ACTIVE_LANE
        );
        assert!(
            plan_2048_225g
                .format_budget_clamp_warning(4, Some(225u64 << 30))
                .is_none(),
            "uncapped C2048 plan must not emit a clamp warning"
        );

        let plan_2048_512g =
            HostSnapshotPlan::plan(&cfg_2048, &man_2048, Some(512u64 << 30)).unwrap();
        assert_eq!(plan_2048_512g.target_host_rows, 512 * HOST_SNAPSHOT_ROWS_PER_ACTIVE_LANE);

        // Tight host RAM at or below the 16 GiB unpinned headroom floor declines overflow cleanly.
        assert!(
            HostSnapshotPlan::plan(&cfg_2048, &man_2048, Some(HOST_SNAPSHOT_MIN_HEADROOM_BYTES))
                .is_none()
        );

        // C4096 (1024/rank) on 512 GiB: bounded cleanly by 32 GiB/rank per-rank byte cap.
        let (cfg_4096, man_4096) = dp_ep_fixture(1024, 92_387, 2_797, 33, row_bytes, true);
        let plan_4096_512g =
            HostSnapshotPlan::plan(&cfg_4096, &man_4096, Some(512u64 << 30)).unwrap();
        let expected_32g_rows = (MAX_HOST_SNAPSHOT_BYTES_PER_RANK / row_bytes as u64) as u32;
        assert_eq!(plan_4096_512g.target_host_rows, expected_32g_rows);
        assert!(plan_4096_512g.target_host_rows <= MAX_HOST_SNAPSHOT_ROWS_PER_RANK);
        let cap_warn = plan_4096_512g
            .format_budget_clamp_warning(4, Some(512u64 << 30))
            .expect("C4096 bounded by 32 GiB/rank cap must report the byte cap");
        assert!(
            cap_warn.contains("32 GiB/rank host-snapshot byte cap"),
            "unexpected byte-cap warning: {cap_warn}"
        );
    }

    #[test]
    fn host_snapshot_budget_headroom_floor_crossover_and_clamp_warnings() {
        let gib = 1u64 << 30;
        let row_bytes = 3_043_840usize;
        let exec_rows = 1 + 512 * 4;

        // At or below the 16 GiB unpinned floor: fleet budget is 0 -> None.
        assert_eq!(host_snapshot_fleet_budget_bytes(16 * gib), 0);
        assert!(host_snapshot_target_rows(512, exec_rows, row_bytes, 4, 16 * gib).is_none());

        // Between 16 GiB and 32 GiB (e.g. 26 GiB): floor dominates, keeping 16 GiB unpinned
        // and yielding 10 GiB fleet (2.5 GiB/rank = 881 rows/rank).
        assert_eq!(host_snapshot_fleet_budget_bytes(26 * gib), 10 * gib);
        let rows_26g = host_snapshot_target_rows(512, exec_rows, row_bytes, 4, 26 * gib).unwrap();
        assert_eq!(rows_26g, (((10 * gib) / 4) / row_bytes as u64) as u32);

        // At 32 GiB: exact 50% crossover (16 GiB fleet, 16 GiB unpinned).
        assert_eq!(host_snapshot_fleet_budget_bytes(32 * gib), 16 * gib);
        let rows_32g = host_snapshot_target_rows(512, exec_rows, row_bytes, 4, 32 * gib).unwrap();
        assert_eq!(rows_32g, (((16 * gib) / 4) / row_bytes as u64) as u32);

        // 186 GiB uncommitted RAM: 50% (93 GiB) meets C2048's 8,192 rows/rank (92.89 GiB)
        // while keeping 93.1 GiB unpinned; 225 GiB (512 GiB host post-Engram) keeps 132.1 GiB.
        assert_eq!(
            host_snapshot_target_rows(512, exec_rows, row_bytes, 4, 186 * gib),
            Some(8_192)
        );
        assert_eq!(
            host_snapshot_target_rows(512, exec_rows, row_bytes, 4, 241_510_440_960),
            Some(8_192)
        );

        // Exercise i32 state-row headroom clamp and None-availability fallback in warning formatter.
        let (cfg, man) = dp_ep_fixture(512, 92_387, 2_797, 33, row_bytes, true);
        let mut plan = HostSnapshotPlan::plan(&cfg, &man, Some(128 * gib)).unwrap();
        let fallback_warn = plan
            .format_budget_clamp_warning(4, None)
            .expect("clamped plan with None availability must still warn");
        assert!(
            fallback_warn.contains("host-snapshot capacity bounds"),
            "unexpected fallback warning: {fallback_warn}"
        );
        plan.execution_rows = (i32::MAX as u32) - 200;
        plan.target_host_rows = 200;
        let i32_warn = plan
            .format_budget_clamp_warning(4, Some(512 * gib))
            .expect("i32-clamped plan must report signed i32 headroom");
        assert!(
            i32_warn.contains("signed i32 state-row index headroom"),
            "unexpected i32 warning: {i32_warn}"
        );
    }

    #[test]
    fn rewriter_coalesces_scrambled_slots_splits_chunk_and_gpu_gaps_and_preserves_frame_on_error() {
        let row_bytes = 64;
        // Build fixture with b64 Snapshot/Restore graphs (carving 32 contiguous transfer rows).
        let (config, manifest) = dp_ep_fixture(64, 4096, 64, 16, row_bytes, true);
        let plan = HostSnapshotPlan::plan(&config, &manifest, Some(64u64 << 30)).unwrap();
        assert_eq!(plan.transfer_state_rows.len(), MAX_TRANSFER_ROWS);
        let mut rewriter = HostSnapshotRewriter::from_plan(
            &plan,
            HostChunkGeometry::new(256, HOST_ALLOC_CHUNK_ROWS),
        );

        let snap_idx = manifest
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Snapshot && g.batch_capacity == 64)
            .unwrap();
        let rest_idx = manifest
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Restore && g.batch_capacity == 64)
            .unwrap();
        let snap_live_buf = plan.bindings[snap_idx]
            .as_ref()
            .unwrap()
            .live_rows_buffer
            .as_str();
        let rest_live_buf = plan.bindings[rest_idx]
            .as_ref()
            .unwrap()
            .live_rows_buffer
            .as_str();
        let snap_graph = &manifest.graphs[snap_idx];
        let rest_graph = &manifest.graphs[rest_idx];
        let s_live_bind = snap_graph
            .input_bindings
            .iter()
            .find(|b| b.buffer_name == snap_live_buf)
            .unwrap();
        let s_dest_bind = snap_graph
            .input_bindings
            .iter()
            .find(|b| b.buffer_name == "state_destination_slots")
            .unwrap();
        let r_live_bind = rest_graph
            .input_bindings
            .iter()
            .find(|b| b.buffer_name == rest_live_buf)
            .unwrap();
        let r_src_bind = rest_graph
            .input_bindings
            .iter()
            .find(|b| b.buffer_name == "state_source_slots")
            .unwrap();

        // 1. Scrambled sequential slots [105, 100, 102, 101, 103, 104] inside chunk 1 (64..128)
        //    must sort and coalesce into 1 single 6-row contiguous `RowTransferRun`.
        let scrambled = [105u32, 100, 102, 101, 103, 104];
        let mut frame = vec![0u8; manifest.input_frame_bytes];
        let live_bytes = (scrambled.len() as i32).to_le_bytes();
        let dest_bytes: Vec<u8> = scrambled
            .iter()
            .flat_map(|&s| i64::from(plan.execution_rows + s).to_le_bytes())
            .collect();
        frame[s_live_bind.host_offset..s_live_bind.host_offset + 4].copy_from_slice(&live_bytes);
        frame[s_dest_bind.host_offset..s_dest_bind.host_offset + dest_bytes.len()]
            .copy_from_slice(&dest_bytes);
        let uploads = [
            Upload { buffer: snap_live_buf, offset: 0, bytes: &live_bytes },
            Upload { buffer: "state_destination_slots", offset: 0, bytes: &dest_bytes },
        ];
        let xfer = rewriter
            .prepare_step(snap_idx, GraphKind::Snapshot, &uploads, &mut frame)
            .unwrap();
        assert_eq!(xfer.copies.len(), 6);
        assert_eq!(
            xfer.runs,
            &[RowTransferRun {
                host_slot: 100,
                gpu_state_row: plan.execution_rows,
                row_count: 6,
            }]
        );
        // Lane 0 requested slot 105 (index 5 in sorted order -> execution_rows + 5).
        let lane0_gpu = i64::from_le_bytes(
            frame[s_dest_bind.host_offset..s_dest_bind.host_offset + 8]
                .try_into()
                .unwrap(),
        ) as u32;
        let lane1_gpu = i64::from_le_bytes(
            frame[s_dest_bind.host_offset + 8..s_dest_bind.host_offset + 16]
                .try_into()
                .unwrap(),
        ) as u32;
        assert_eq!(lane0_gpu, plan.execution_rows + 5);
        assert_eq!(lane1_gpu, plan.execution_rows);

        // 2. Slots crossing HOST_ALLOC_CHUNK_ROWS (64) boundary ([65, 62, 64, 63, 62]) on Restore
        //    deduplicate slot 62 and split strictly at chunk 0/1 boundary into 2 runs of 2 rows.
        let boundary = [65u32, 62, 64, 63, 62];
        let mut rframe = vec![0u8; manifest.input_frame_bytes];
        let rlive_bytes = (boundary.len() as i32).to_le_bytes();
        let src_bytes: Vec<u8> = boundary
            .iter()
            .flat_map(|&s| i64::from(plan.execution_rows + s).to_le_bytes())
            .collect();
        rframe[r_live_bind.host_offset..r_live_bind.host_offset + 4].copy_from_slice(&rlive_bytes);
        rframe[r_src_bind.host_offset..r_src_bind.host_offset + src_bytes.len()]
            .copy_from_slice(&src_bytes);
        let ruploads = [
            Upload { buffer: rest_live_buf, offset: 0, bytes: &rlive_bytes },
            Upload { buffer: "state_source_slots", offset: 0, bytes: &src_bytes },
        ];
        let rxfer = rewriter
            .prepare_step(rest_idx, GraphKind::Restore, &ruploads, &mut rframe)
            .unwrap();
        assert_eq!(rxfer.copies.len(), 4);
        assert_eq!(
            rxfer.runs,
            &[
                RowTransferRun {
                    host_slot: 62,
                    gpu_state_row: plan.execution_rows,
                    row_count: 2,
                },
                RowTransferRun {
                    host_slot: 64,
                    gpu_state_row: plan.execution_rows + 2,
                    row_count: 2,
                },
            ]
        );
        // Lanes 1 and 4 both restored slot 62 -> identical carved GPU row.
        let r_lane1 = i64::from_le_bytes(
            rframe[r_src_bind.host_offset + 8..r_src_bind.host_offset + 16]
                .try_into()
                .unwrap(),
        ) as u32;
        let r_lane4 = i64::from_le_bytes(
            rframe[r_src_bind.host_offset + 32..r_src_bind.host_offset + 40]
                .try_into()
                .unwrap(),
        ) as u32;
        assert_eq!(r_lane1, plan.execution_rows);
        assert_eq!(r_lane4, plan.execution_rows);

        // 3. Non-contiguous carved GPU transfer rows (2 padding + 2 top-of-pool) split runs at the
        //    GPU state_pool gap even when host slots are sequential.
        let (cfg_gap, mut man_gap) = dp_ep_fixture(8, 256, 16, 16, row_bytes, false);
        let aliases = &mut man_gap.cache.as_mut().unwrap().snapshot_pages;
        aliases[14] = 0..0;
        aliases[15] = 0..0;
        let gap_plan = HostSnapshotPlan::plan(&cfg_gap, &man_gap, Some(64u64 << 30)).unwrap();
        let mut gap_rewriter = HostSnapshotRewriter::from_plan(
            &gap_plan,
            HostChunkGeometry::new(128, HOST_ALLOC_CHUNK_ROWS),
        );
        let g_snap_idx = man_gap
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Snapshot && g.batch_capacity == 4)
            .unwrap();
        let g_live_buf = gap_plan.bindings[g_snap_idx]
            .as_ref()
            .unwrap()
            .live_rows_buffer
            .as_str();
        let g_snap = &man_gap.graphs[g_snap_idx];
        let gl_bind = g_snap.input_bindings.iter().find(|b| b.buffer_name == g_live_buf).unwrap();
        let gd_bind = g_snap
            .input_bindings
            .iter()
            .find(|b| b.buffer_name == "state_destination_slots")
            .unwrap();
        let mut gframe = vec![0u8; man_gap.input_frame_bytes];
        let g_live = 4i32.to_le_bytes();
        let g_dest: Vec<u8> = [10u32, 11, 12, 13]
            .iter()
            .flat_map(|&s| i64::from(gap_plan.execution_rows + s).to_le_bytes())
            .collect();
        gframe[gl_bind.host_offset..gl_bind.host_offset + 4].copy_from_slice(&g_live);
        gframe[gd_bind.host_offset..gd_bind.host_offset + g_dest.len()].copy_from_slice(&g_dest);
        let guploads = [
            Upload { buffer: g_live_buf, offset: 0, bytes: &g_live },
            Upload { buffer: "state_destination_slots", offset: 0, bytes: &g_dest },
        ];
        let gxfer = gap_rewriter
            .prepare_step(g_snap_idx, GraphKind::Snapshot, &guploads, &mut gframe)
            .unwrap();
        assert_eq!(
            gxfer.runs,
            &[
                RowTransferRun {
                    host_slot: 10,
                    gpu_state_row: gap_plan.execution_rows,
                    row_count: 2,
                },
                RowTransferRun {
                    host_slot: 12,
                    gpu_state_row: gap_plan.execution_rows + 14,
                    row_count: 2,
                },
            ]
        );

        // 4. Error in lane 1 leaves lane 0 in `frame_input` completely unmodified (fail-closed).
        let mut err_frame = vec![0u8; man_gap.input_frame_bytes];
        let e_live = 2i32.to_le_bytes();
        let v_ok = i64::from(gap_plan.execution_rows + 5);
        let v_oob = i64::from(gap_plan.execution_rows + 128);
        let e_dest: Vec<u8> = [v_ok, v_oob]
            .iter()
            .flat_map(|&v| v.to_le_bytes())
            .collect();
        err_frame[gl_bind.host_offset..gl_bind.host_offset + 4].copy_from_slice(&e_live);
        err_frame[gd_bind.host_offset..gd_bind.host_offset + e_dest.len()].copy_from_slice(&e_dest);
        let before = err_frame.clone();
        let euploads = [
            Upload { buffer: g_live_buf, offset: 0, bytes: &e_live },
            Upload { buffer: "state_destination_slots", offset: 0, bytes: &e_dest },
        ];
        assert!(
            gap_rewriter
                .prepare_step(g_snap_idx, GraphKind::Snapshot, &euploads, &mut err_frame)
                .is_err()
        );
        assert_eq!(
            err_frame, before,
            "failed prepare_step must not partially rewrite earlier lanes in frame_input"
        );
    }

    #[test]
    fn coalesced_runs_roundtrip_preserves_bytes_across_chunk_boundaries_and_custom_chunk_widths() {
        let row_bytes = 64usize;
        let (config, manifest) = dp_ep_fixture(64, 4096, 64, 16, row_bytes, true);
        let plan = HostSnapshotPlan::plan(&config, &manifest, Some(64u64 << 30)).unwrap();

        let snap_idx = manifest
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Snapshot && g.batch_capacity == 64)
            .unwrap();
        let rest_idx = manifest
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Restore && g.batch_capacity == 64)
            .unwrap();
        let snap_live_buf = plan.bindings[snap_idx]
            .as_ref()
            .unwrap()
            .live_rows_buffer
            .as_str();
        let rest_live_buf = plan.bindings[rest_idx]
            .as_ref()
            .unwrap()
            .live_rows_buffer
            .as_str();
        let s_live_bind = manifest.graphs[snap_idx]
            .input_bindings
            .iter()
            .find(|b| b.buffer_name == snap_live_buf)
            .unwrap();
        let s_dest_bind = manifest.graphs[snap_idx]
            .input_bindings
            .iter()
            .find(|b| b.buffer_name == "state_destination_slots")
            .unwrap();
        let r_live_bind = manifest.graphs[rest_idx]
            .input_bindings
            .iter()
            .find(|b| b.buffer_name == rest_live_buf)
            .unwrap();
        let r_src_bind = manifest.graphs[rest_idx]
            .input_bindings
            .iter()
            .find(|b| b.buffer_name == "state_source_slots")
            .unwrap();

        // Allocate real chunked host backing via `allocate_chunks_with` and pass the
        // single authoritative `HostChunkGeometry` directly into `HostSnapshotRewriter::from_plan`.
        let (geom, mut host_chunks) =
            allocate_chunks_with(256, row_bytes, |nbytes| Ok(vec![0u8; nbytes]))
                .unwrap()
                .unwrap();
        let chunk_rows = geom.chunk_rows();
        assert_eq!(chunk_rows, HOST_ALLOC_CHUNK_ROWS);
        assert_eq!(geom.host_rows(), 256);
        let mut rewriter = HostSnapshotRewriter::from_plan(&plan, geom);
        let mut gpu_state_pool = vec![0u8; plan.physical_rows as usize * row_bytes];

        // Snapshot 10 scrambled slots spanning chunk 0/1 boundary (62..66) + chunk 1 run (100..106).
        let snap_slots = [65u32, 105, 62, 100, 64, 102, 63, 101, 103, 104];
        let patterns: HashMap<u32, Vec<u8>> = snap_slots
            .iter()
            .map(|&slot| {
                let bytes: Vec<u8> = (0..row_bytes)
                    .map(|b| ((slot as usize).wrapping_mul(31) ^ b.wrapping_mul(17) ^ 0x5A) as u8)
                    .collect();
                (slot, bytes)
            })
            .collect();

        let mut sframe = vec![0u8; manifest.input_frame_bytes];
        let slive = (snap_slots.len() as i32).to_le_bytes();
        let sdest: Vec<u8> = snap_slots
            .iter()
            .flat_map(|&s| i64::from(plan.execution_rows + s).to_le_bytes())
            .collect();
        sframe[s_live_bind.host_offset..s_live_bind.host_offset + 4].copy_from_slice(&slive);
        sframe[s_dest_bind.host_offset..s_dest_bind.host_offset + sdest.len()]
            .copy_from_slice(&sdest);
        let suploads = [
            Upload {
                buffer: snap_live_buf,
                offset: 0,
                bytes: &slive,
            },
            Upload {
                buffer: "state_destination_slots",
                offset: 0,
                bytes: &sdest,
            },
        ];
        let sxfer = rewriter
            .prepare_step(snap_idx, GraphKind::Snapshot, &suploads, &mut sframe)
            .unwrap();
        let sruns = sxfer.runs.to_vec();
        assert_eq!(
            sruns.len(),
            3,
            "62..64 + 64..66 + 100..106 = 3 coalesced runs"
        );

        // Simulate Snapshot graph writing each lane's pattern into its rewritten carved GPU row.
        for (lane, &slot) in snap_slots.iter().enumerate() {
            let gpu_row = i64::from_le_bytes(
                sframe
                    [s_dest_bind.host_offset + lane * 8..s_dest_bind.host_offset + (lane + 1) * 8]
                    .try_into()
                    .unwrap(),
            ) as u32;
            let dst_off = gpu_row as usize * row_bytes;
            gpu_state_pool[dst_off..dst_off + row_bytes].copy_from_slice(&patterns[&slot]);
        }

        // Execute flattened `row_count * row_bytes` DtoH transfers strictly through `sxfer.runs`
        // + `host_run_bounds` (the exact arithmetic used by `HostSnapshotOverflow::host_run_location`).
        for &run in &sruns {
            let (chunk_idx, host_off, nbytes) = host_run_bounds(run, chunk_rows, row_bytes);
            let gpu_off = rewriter.device_row_address(run.gpu_state_row) - plan.state_pool_address;
            host_chunks[chunk_idx][host_off..host_off + nbytes]
                .copy_from_slice(&gpu_state_pool[gpu_off..gpu_off + nbytes]);
        }

        // Poison GPU state pool so Restore must reconstruct every byte from `host_chunks`.
        gpu_state_pool.fill(0xEE);

        // Restore in a different scrambled order with duplicates across both chunks.
        let rest_slots = [104u32, 64, 62, 100, 65, 62, 102, 63, 105, 101, 103, 100];
        let mut rframe = vec![0u8; manifest.input_frame_bytes];
        let rlive = (rest_slots.len() as i32).to_le_bytes();
        let rsrc: Vec<u8> = rest_slots
            .iter()
            .flat_map(|&s| i64::from(plan.execution_rows + s).to_le_bytes())
            .collect();
        rframe[r_live_bind.host_offset..r_live_bind.host_offset + 4].copy_from_slice(&rlive);
        rframe[r_src_bind.host_offset..r_src_bind.host_offset + rsrc.len()].copy_from_slice(&rsrc);
        let ruploads = [
            Upload {
                buffer: rest_live_buf,
                offset: 0,
                bytes: &rlive,
            },
            Upload {
                buffer: "state_source_slots",
                offset: 0,
                bytes: &rsrc,
            },
        ];
        let rxfer = rewriter
            .prepare_step(rest_idx, GraphKind::Restore, &ruploads, &mut rframe)
            .unwrap();
        let rruns = rxfer.runs.to_vec();
        assert_eq!(rruns.len(), 3);

        for &run in &rruns {
            let (chunk_idx, host_off, nbytes) = host_run_bounds(run, chunk_rows, row_bytes);
            let gpu_off = rewriter.device_row_address(run.gpu_state_row) - plan.state_pool_address;
            gpu_state_pool[gpu_off..gpu_off + nbytes]
                .copy_from_slice(&host_chunks[chunk_idx][host_off..host_off + nbytes]);
        }
        for (lane, &slot) in rest_slots.iter().enumerate() {
            let gpu_row = i64::from_le_bytes(
                rframe[r_src_bind.host_offset + lane * 8..r_src_bind.host_offset + (lane + 1) * 8]
                    .try_into()
                    .unwrap(),
            ) as u32;
            let gpu_off = gpu_row as usize * row_bytes;
            assert_eq!(
                &gpu_state_pool[gpu_off..gpu_off + row_bytes],
                patterns[&slot].as_slice(),
                "coalesced roundtrip corrupted bytes for lane {lane} (host slot {slot})"
            );
        }

        // Non-default authoritative chunk width (chunk_rows = 3) must split runs at multiples of 3
        // and pass `host_run_bounds` with zero boundary crossings.
        let mut custom_rewriter =
            HostSnapshotRewriter::from_plan(&plan, HostChunkGeometry::new(64, 3));
        let custom_slots = [1u32, 2, 3, 4, 5, 6];
        let mut cframe = vec![0u8; manifest.input_frame_bytes];
        let clive = (custom_slots.len() as i32).to_le_bytes();
        let cdest: Vec<u8> = custom_slots
            .iter()
            .flat_map(|&s| i64::from(plan.execution_rows + s).to_le_bytes())
            .collect();
        cframe[s_live_bind.host_offset..s_live_bind.host_offset + 4].copy_from_slice(&clive);
        cframe[s_dest_bind.host_offset..s_dest_bind.host_offset + cdest.len()]
            .copy_from_slice(&cdest);
        let cuploads = [
            Upload {
                buffer: snap_live_buf,
                offset: 0,
                bytes: &clive,
            },
            Upload {
                buffer: "state_destination_slots",
                offset: 0,
                bytes: &cdest,
            },
        ];
        let cxfer = custom_rewriter
            .prepare_step(snap_idx, GraphKind::Snapshot, &cuploads, &mut cframe)
            .unwrap();
        assert_eq!(
            cxfer
                .runs
                .iter()
                .map(|r| (r.host_slot, r.row_count))
                .collect::<Vec<_>>(),
            vec![(1, 2), (3, 3), (6, 1)],
            "rewriter must split strictly on the authoritative chunk_rows boundary"
        );
        for &run in cxfer.runs {
            let _ = host_run_bounds(run, 3, row_bytes);
        }
    }

    #[test]
    fn partial_allocation_warning_and_pass2_i32_overflow_atomicity() {
        // 1. Partial allocation warning stays silent when target is met and reports shortfall
        //    clearly when memlock / pinned allocation stops early.
        let row_bytes = 2_900_000usize;
        assert!(format_partial_allocation_warning(256, 256, row_bytes).is_none());
        let warning = format_partial_allocation_warning(128, 256, row_bytes)
            .expect("partial allocation must produce an actionable warning");
        assert!(warning.contains("128/256"), "{warning}");
        assert!(warning.contains("RLIMIT_MEMLOCK"), "{warning}");

        // 2. Pass-2 encoding failure (i32 overflow in lane 1 after valid lane 0) must fail
        //    before mutating lane 0 in `frame_input`.
        let (config, manifest) = dp_ep_fixture(8, 256, 16, 16, 64, false);
        let mut plan = HostSnapshotPlan::plan(&config, &manifest, Some(64u64 << 30)).unwrap();
        let snap_idx = manifest
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Snapshot && g.batch_capacity == 4)
            .unwrap();
        plan.bindings[snap_idx].as_mut().unwrap().state_row_dtype = Dtype::Int32;
        plan.transfer_state_rows[1] = u32::MAX;
        let mut rewriter = HostSnapshotRewriter::from_plan(
            &plan,
            HostChunkGeometry::new(128, HOST_ALLOC_CHUNK_ROWS),
        );
        let snap_live_buf = plan.bindings[snap_idx]
            .as_ref()
            .unwrap()
            .live_rows_buffer
            .as_str();
        let s_live_bind = manifest.graphs[snap_idx]
            .input_bindings
            .iter()
            .find(|b| b.buffer_name == snap_live_buf)
            .unwrap();
        let s_dest_bind = manifest.graphs[snap_idx]
            .input_bindings
            .iter()
            .find(|b| b.buffer_name == "state_destination_slots")
            .unwrap();

        let mut frame = vec![0u8; manifest.input_frame_bytes];
        let live = 2i32.to_le_bytes();
        let dest: Vec<u8> = [
            i32::try_from(plan.execution_rows + 1).unwrap(),
            i32::try_from(plan.execution_rows + 2).unwrap(),
        ]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
        frame[s_live_bind.host_offset..s_live_bind.host_offset + 4].copy_from_slice(&live);
        frame[s_dest_bind.host_offset..s_dest_bind.host_offset + dest.len()].copy_from_slice(&dest);
        let before = frame.clone();
        let uploads = [
            Upload {
                buffer: snap_live_buf,
                offset: 0,
                bytes: &live,
            },
            Upload {
                buffer: "state_destination_slots",
                offset: 0,
                bytes: &dest,
            },
        ];
        let err = rewriter
            .prepare_step(snap_idx, GraphKind::Snapshot, &uploads, &mut frame)
            .unwrap_err();
        assert!(
            format!("{err}").contains("exceeds i32"),
            "unexpected error: {err}"
        );
        assert_eq!(
            frame, before,
            "pass-2 encoding failure must leave lane 0 in frame_input bit-for-bit unmodified"
        );
    }

    #[test]
    fn allocate_overflow_with_seam_emits_warning_only_on_active_partial_allocation() {
        let (config, manifest) = dp_ep_fixture(8, 512, 16, 16, 128, false);
        let mut plan = HostSnapshotPlan::plan(&config, &manifest, Some(64u64 << 30)).unwrap();
        plan.target_host_rows = 256;

        let oom_err = || {
            Error::from(ExecutionError::Driver(crate::CudaError {
                operation: "cuMemHostAlloc".into(),
                code: CUDA_ERROR_OUT_OF_MEMORY,
                name: "CUDA_ERROR_OUT_OF_MEMORY".into(),
                description: "out of memory".into(),
            }))
        };

        // 1. Full allocation (256/256): succeeds with 0 warnings and matching geometry.
        let mut warnings = Vec::new();
        let (rewriter, geom, chunks, event) = allocate_overflow_with(
            &plan,
            |nbytes| Ok(vec![0u8; nbytes]),
            || Ok("event-ok"),
            |w| warnings.push(w.to_owned()),
        )
        .unwrap()
        .expect("full allocation must succeed");
        assert_eq!(event, "event-ok");
        assert_eq!(geom, HostChunkGeometry::new(256, HOST_ALLOC_CHUNK_ROWS));
        assert_eq!(rewriter.host_rows(), 256);
        assert_eq!(chunks.len(), 4);
        assert!(warnings.is_empty(), "full allocation must emit no warnings");

        // 2. Partial allocation (128/256): retains 2 chunks, binds rewriter to 128 rows,
        //    and invokes the warning callback with the shortfall.
        let mut calls = 0usize;
        let mut partial_warnings = Vec::new();
        let (p_rewriter, p_geom, p_chunks, _) = allocate_overflow_with(
            &plan,
            |nbytes| {
                calls += 1;
                if calls <= 2 {
                    Ok(vec![0u8; nbytes])
                } else {
                    Err(oom_err())
                }
            },
            || Ok(()),
            |w| partial_warnings.push(w.to_owned()),
        )
        .unwrap()
        .expect("128/256 partial allocation must stay active");
        assert_eq!(p_geom, HostChunkGeometry::new(128, HOST_ALLOC_CHUNK_ROWS));
        assert_eq!(p_rewriter.host_rows(), 128);
        assert_eq!(p_chunks.len(), 2);
        assert_eq!(partial_warnings.len(), 1);
        assert!(
            partial_warnings[0].contains("128/256"),
            "{}",
            partial_warnings[0]
        );
        assert!(
            partial_warnings[0].contains("RLIMIT_MEMLOCK"),
            "{}",
            partial_warnings[0]
        );

        // 3. Event creation failure after partial allocation must propagate Err without
        //    emitting a misleading "continuing with reduced capacity" warning.
        let mut calls = 0usize;
        let mut event_err_warnings = Vec::new();
        let event_err = Error::from(ExecutionError::Driver(crate::CudaError {
            operation: "cuEventCreate".into(),
            code: 201,
            name: "CUDA_ERROR_INVALID_CONTEXT".into(),
            description: "invalid context".into(),
        }));
        let res = allocate_overflow_with(
            &plan,
            |nbytes| {
                calls += 1;
                if calls <= 2 {
                    Ok(vec![0u8; nbytes])
                } else {
                    Err(oom_err())
                }
            },
            || Err::<(), _>(event_err.clone()),
            |w| event_err_warnings.push(w.to_owned()),
        );
        assert!(res.is_err());
        assert!(
            event_err_warnings.is_empty(),
            "event failure must suppress partial-allocation warning"
        );

        // 4. Below-minimum allocation (< 64 rows): returns Ok(None) without calling make_event
        //    or emitting a partial-allocation warning.
        let mut event_called = false;
        let mut none_warnings = Vec::new();
        let below_min = allocate_overflow_with::<Vec<u8>, ()>(
            &plan,
            |_| Err(oom_err()),
            || {
                event_called = true;
                Ok(())
            },
            |w| none_warnings.push(w.to_owned()),
        )
        .unwrap();
        assert!(below_min.is_none());
        assert!(!event_called);
        assert!(none_warnings.is_empty());
    }

    #[test]
    fn plan_accepts_dedicated_unaliased_transfer_rows_with_zero_excluded_kv_pages() {
        // Boot-time dedicated unaliased transfer rows: 32 unaliased rows (`0..0`) on C1024-like
        // large-state geometry (3.04 MiB row vs 128 KiB page -> ratio 24 >= 8).
        let (config, mut manifest) = dp_ep_fixture(256, 91_533, 32, 0, 3_043_840, true);
        let aliases = &manifest.cache.as_ref().unwrap().snapshot_pages;
        assert_eq!(aliases.len(), MAX_TRANSFER_ROWS);
        assert!(aliases.iter().all(|r| r.is_empty()));

        let plan = HostSnapshotPlan::plan(&config, &manifest, Some(256u64 << 30))
            .expect("dedicated unaliased transfer rows with large row/page ratio must activate");
        assert_eq!(plan.execution_rows, 257);
        assert_eq!(plan.physical_rows, 257 + 32);
        assert_eq!(plan.transfer_state_rows.len(), MAX_TRANSFER_ROWS);
        assert_eq!(
            plan.usable_kv_pages, 91_533,
            "dedicated unaliased transfer rows must exclude zero KV pages"
        );
        assert_eq!(plan.target_host_rows, DEFAULT_HOST_SNAPSHOT_ROWS_PER_RANK);

        // Small-state unaliased model (4 KiB row vs 128 KiB page -> ratio 1 < 8) must decline.
        let (small_cfg, small_man) = dp_ep_fixture(64, 4096, 32, 0, 4096, false);
        assert!(HostSnapshotPlan::plan(&small_cfg, &small_man, Some(256u64 << 30)).is_none());

        // Large unaliased GPU-resident snapshot pool (> MAX_TRANSFER_ROWS) must decline because
        // GPU snapshots are already unaliased without host overflow.
        let (full_gpu_cfg, full_gpu_man) = dp_ep_fixture(256, 91_533, 128, 0, 3_043_840, true);
        assert!(HostSnapshotPlan::plan(&full_gpu_cfg, &full_gpu_man, Some(256u64 << 30)).is_none());

        // Low host RAM still declines cleanly on dedicated unaliased transfer rows.
        assert!(HostSnapshotPlan::plan(&config, &manifest, Some(128u64 << 20)).is_none());

        // Non-DP-EP declines cleanly on dedicated unaliased transfer rows.
        let mut tp_cfg = config.clone();
        tp_cfg.parallelism = ParallelismContract::Tp;
        assert!(HostSnapshotPlan::plan(&tp_cfg, &manifest, Some(256u64 << 30)).is_none());
        manifest.cache.as_mut().unwrap().planes[0].unit_bytes = 1_000_000; // ratio 4 < 8
        assert!(HostSnapshotPlan::plan(&config, &manifest, Some(256u64 << 30)).is_none());
    }

    #[test]
    fn parses_linux_memlock_limit_and_guards_host_snapshot_floor() {
        let unlimited = "\
Limit                     Soft Limit           Hard Limit           Units
Max locked memory         unlimited            unlimited            bytes
";
        assert_eq!(parse_memlock_limit_bytes(unlimited), Some(None));
        assert!(memlock_limit_allows_rows(
            parse_memlock_limit_bytes(unlimited),
            4,
            3_043_840
        ));

        let tight_64m = "\
Limit                     Soft Limit           Hard Limit           Units
Max locked memory         67108864             67108864             bytes
";
        assert_eq!(parse_memlock_limit_bytes(tight_64m), Some(Some(67_108_864)));
        // 4 ranks * 64 min rows * 3.04 MiB ≈ 743 MiB > 64 MiB -> fail closed.
        assert!(!memlock_limit_allows_rows(
            parse_memlock_limit_bytes(tight_64m),
            4,
            3_043_840
        ));

        let exact_fit = format!(
            "Max locked memory         {}             unlimited            bytes\n",
            4u64 * u64::from(MIN_HOST_SNAPSHOT_ROWS_PER_RANK) * 3_043_840
        );
        assert!(memlock_limit_allows_rows(
            parse_memlock_limit_bytes(&exact_fit),
            4,
            3_043_840
        ));
        assert!(!memlock_limit_allows_rows(
            parse_memlock_limit_bytes("Max open files 1024 1024 files\n"),
            4,
            3_043_840
        ));
        assert!(!memlock_limit_allows_rows(
            parse_memlock_limit_bytes("Max locked memory badval badval bytes\n"),
            4,
            3_043_840
        ));
    }

    #[test]
    fn dedicated_unaliased_manifest_fails_closed_when_planning_or_allocation_fails() {
        // Dedicated unaliased manifest: `plan_required` succeeds with ample RAM and flags
        // `is_dedicated_unaliased() == true`.
        let (ded_cfg, ded_man) = dp_ep_fixture(256, 91_533, 32, 0, 3_043_840, true);
        assert!(HostSnapshotPlan::is_dedicated_unaliased_manifest(&ded_cfg, &ded_man));
        let ded_plan = HostSnapshotPlan::plan_required(&ded_cfg, &ded_man, Some(256u64 << 30))
            .expect("ample RAM dedicated plan must not error")
            .expect("dedicated plan must activate");
        assert!(ded_plan.is_dedicated_unaliased());

        // If host RAM drops below MIN_HOST_SNAPSHOT_ROWS_PER_RANK or becomes unavailable after
        // boot sizing, `plan_required` MUST fail closed (`ExecutionError::Capacity`) instead of
        // silently booting with 32 GPU-resident snapshot slots.
        let low_ram_err = HostSnapshotPlan::plan_required(&ded_cfg, &ded_man, Some(128u64 << 20))
            .expect_err("dedicated manifest with insufficient host RAM must fail closed");
        assert!(
            matches!(low_ram_err, Error::Execution(ExecutionError::Capacity(_))),
            "expected ExecutionError::Capacity, got {low_ram_err:?}"
        );
        let no_ram_err = HostSnapshotPlan::plan_required(&ded_cfg, &ded_man, None)
            .expect_err("dedicated manifest with unknown host RAM must fail closed");
        assert!(matches!(
            no_ram_err,
            Error::Execution(ExecutionError::Capacity(_))
        ));

        // If `cuMemHostAlloc` fails to pin MIN_HOST_SNAPSHOT_ROWS_PER_RANK on a dedicated plan,
        // `ensure_overflow_activated` MUST fail closed rather than silently falling back.
        assert_eq!(ensure_overflow_activated(&ded_plan, true).unwrap(), true);
        let alloc_err = ensure_overflow_activated(&ded_plan, false)
            .expect_err("dedicated plan cannot fall back to GPU VMM snapshots");
        assert!(matches!(
            alloc_err,
            Error::Execution(ExecutionError::Capacity(_))
        ));

        // By contrast, a VMM-aliased manifest still returns `Ok(None)` on low host RAM and
        // `Ok(false)` on pinned allocation failure so GPU VMM snapshots stay active.
        let (vmm_cfg, vmm_man) = dp_ep_fixture(256, 92_387, 2_797, 33, 3_043_840, true);
        assert!(!HostSnapshotPlan::is_dedicated_unaliased_manifest(&vmm_cfg, &vmm_man));
        assert!(
            HostSnapshotPlan::plan_required(&vmm_cfg, &vmm_man, Some(128u64 << 20))
                .expect("VMM-aliased low RAM must not error")
                .is_none()
        );
        let vmm_plan = HostSnapshotPlan::plan_required(&vmm_cfg, &vmm_man, Some(256u64 << 30))
            .unwrap()
            .unwrap();
        assert!(!vmm_plan.is_dedicated_unaliased());
        assert_eq!(ensure_overflow_activated(&vmm_plan, false).unwrap(), false);
        assert_eq!(ensure_overflow_activated(&vmm_plan, true).unwrap(), true);
    }

    /// Verbatim pre-change `prepare_step` oracle for differential parity verification.
    fn legacy_prepare_step(
        rewriter: &HostSnapshotRewriter,
        graph_index: usize,
        kind: GraphKind,
        uploads: &[Upload<'_>],
        frame_input: &mut [u8],
    ) -> Result<(HostTransferDirection, Vec<RowTransfer>, Vec<RowTransferRun>)> {
        let binding = rewriter
            .bindings
            .get(graph_index)
            .and_then(Option::as_ref)
            .ok_or_else(|| {
                Error::execution(
                    ExecutionError::State,
                    "host snapshot overflow lacks resolved graph binding",
                )
            })?;
        if binding.kind != kind {
            return Err(Error::execution(
                ExecutionError::State,
                "host snapshot overflow graph kind mismatch",
            ));
        }
        let live_elem_size = binding.live_rows_dtype.size();
        let state_elem_size = binding.state_row_dtype.size();
        let has_live = uploads.iter().any(|u| {
            u.buffer == binding.live_rows_buffer && u.offset == 0 && u.bytes.len() == live_elem_size
        });
        if !has_live {
            return Err(Error::execution(
                ExecutionError::Upload,
                "host snapshot overflow requires a full scalar live_rows upload",
            ));
        }
        let live_rows_raw = read_int_le(
            frame_input,
            binding.live_rows_host_offset,
            binding.live_rows_dtype,
        )?;
        let live_rows = usize::try_from(live_rows_raw).map_err(|_| {
            Error::execution(
                ExecutionError::Upload,
                "negative live_rows in snapshot step",
            )
        })?;
        if live_rows > binding.batch_capacity {
            return Err(Error::execution(
                ExecutionError::Upload,
                "live_rows exceeds graph batch capacity in snapshot step",
            ));
        }
        let required_state_bytes = live_rows
            .checked_mul(state_elem_size)
            .ok_or_else(|| Error::execution(ExecutionError::Upload, "state row byte overflow"))?;
        if live_rows > 0 {
            let has_state = uploads.iter().any(|u| {
                u.buffer == binding.state_row_buffer
                    && u.offset == 0
                    && u.bytes.len() >= required_state_bytes
            });
            if !has_state {
                return Err(Error::execution(
                    ExecutionError::Upload,
                    "host snapshot overflow requires state-row uploads covering all live rows",
                ));
            }
        }
        let direction = match kind {
            GraphKind::Restore => HostTransferDirection::HostToDevice,
            GraphKind::Snapshot => HostTransferDirection::DeviceToHost,
            _ => {
                return Err(Error::execution(
                    ExecutionError::State,
                    "host snapshot overflow only handles Snapshot and Restore graphs",
                ));
            }
        };
        let mut lane_slots = Vec::new();
        let mut unique_slots = Vec::new();
        for lane in 0..live_rows {
            let offset = binding.state_row_host_offset + lane * state_elem_size;
            let raw_row = read_int_le(frame_input, offset, binding.state_row_dtype)?;
            let virtual_row = u32::try_from(raw_row).map_err(|_| {
                Error::execution(
                    ExecutionError::Upload,
                    "negative state row in snapshot step",
                )
            })?;
            let host_slot = virtual_row
                .checked_sub(rewriter.execution_rows)
                .ok_or_else(|| {
                    Error::execution(
                        ExecutionError::Upload,
                        "snapshot/restore state row points into live execution rows",
                    )
                })?;
            if host_slot >= rewriter.geometry.host_rows() {
                return Err(Error::execution(
                    ExecutionError::Upload,
                    "snapshot/restore host slot exceeds allocated host overflow pool",
                ));
            }
            lane_slots.push(host_slot);
            match direction {
                HostTransferDirection::HostToDevice => {
                    if !unique_slots.contains(&host_slot) {
                        unique_slots.push(host_slot);
                    }
                }
                HostTransferDirection::DeviceToHost => {
                    if unique_slots.contains(&host_slot) {
                        return Err(Error::execution(
                            ExecutionError::Upload,
                            "duplicate destination host snapshot slot in single Snapshot batch",
                        ));
                    }
                    unique_slots.push(host_slot);
                }
            }
        }
        if unique_slots.len() > rewriter.transfer_state_rows.len() {
            return Err(Error::execution(
                ExecutionError::Capacity,
                match direction {
                    HostTransferDirection::HostToDevice => {
                        "restore batch exceeds carved GPU transfer rows"
                    }
                    HostTransferDirection::DeviceToHost => {
                        "snapshot batch exceeds carved GPU transfer rows"
                    }
                },
            ));
        }
        unique_slots.sort_unstable();
        let mut copies = Vec::with_capacity(unique_slots.len());
        let mut runs: Vec<RowTransferRun> = Vec::new();
        for (&host_slot, &gpu_state_row) in
            unique_slots.iter().zip(rewriter.transfer_state_rows.iter())
        {
            copies.push(RowTransfer {
                host_slot,
                gpu_state_row,
            });
            let slot_chunk = (host_slot as usize) / rewriter.geometry.chunk_rows();
            match runs.last_mut() {
                Some(last)
                    if ((last.host_slot as usize) / rewriter.geometry.chunk_rows())
                        == slot_chunk
                        && last.host_slot.checked_add(last.row_count as u32) == Some(host_slot)
                        && last.gpu_state_row.checked_add(last.row_count as u32)
                            == Some(gpu_state_row) =>
                {
                    last.row_count += 1;
                }
                _ => runs.push(RowTransferRun {
                    host_slot,
                    gpu_state_row,
                    row_count: 1,
                }),
            }
        }
        let mut encoded_writes = Vec::with_capacity(lane_slots.len());
        for (lane, &host_slot) in lane_slots.iter().enumerate() {
            let idx = unique_slots
                .binary_search(&host_slot)
                .expect("validated host_slot must exist");
            let gpu_state_row = rewriter.transfer_state_rows[idx];
            let offset = binding.state_row_host_offset + lane * state_elem_size;
            let end = offset.checked_add(state_elem_size).ok_or_else(|| {
                Error::execution(ExecutionError::Upload, "staged input offset overflow")
            })?;
            if end > frame_input.len() {
                return Err(Error::execution(
                    ExecutionError::Upload,
                    "staged input offset out of bounds",
                ));
            }
            let (encoded, encoded_len) =
                encode_int_le(binding.state_row_dtype, i64::from(gpu_state_row))?;
            debug_assert_eq!(encoded_len, state_elem_size);
            encoded_writes.push((offset, encoded));
        }
        for &(offset, ref encoded) in &encoded_writes {
            frame_input[offset..offset + state_elem_size]
                .copy_from_slice(&encoded[..state_elem_size]);
        }
        Ok((direction, copies, runs))
    }

    fn synthetic_rewriter(
        batch_cap: usize,
        transfer_rows: Vec<u32>,
        host_rows: u32,
        chunk_rows: usize,
        state_dtype: Dtype,
    ) -> HostSnapshotRewriter {
        let state_offset = 16usize;
        let plan = HostSnapshotPlan {
            state_pool_address: 0x1000_0000,
            row_bytes: 64,
            execution_rows: 128,
            physical_rows: 128 + transfer_rows.len() as u32 + 4,
            transfer_state_rows: transfer_rows,
            usable_kv_pages: 4096,
            desired_host_rows: host_rows,
            target_host_rows: host_rows,
            dedicated_unaliased: false,
            max_scheduled_batch: batch_cap,
            bindings: vec![
                Some(ResolvedGraphBinding {
                    kind: GraphKind::Snapshot,
                    batch_capacity: batch_cap,
                    state_row_buffer: "dst_rows".to_owned(),
                    state_row_host_offset: state_offset,
                    state_row_dtype: state_dtype,
                    live_rows_buffer: "live_rows".to_owned(),
                    live_rows_host_offset: 0,
                    live_rows_dtype: Dtype::Int32,
                }),
                Some(ResolvedGraphBinding {
                    kind: GraphKind::Restore,
                    batch_capacity: batch_cap,
                    state_row_buffer: "src_rows".to_owned(),
                    state_row_host_offset: state_offset,
                    state_row_dtype: state_dtype,
                    live_rows_buffer: "live_rows".to_owned(),
                    live_rows_host_offset: 0,
                    live_rows_dtype: Dtype::Int32,
                }),
            ],
        };
        HostSnapshotRewriter::from_plan(&plan, HostChunkGeometry::new(host_rows, chunk_rows))
    }

    #[test]
    fn prepare_step_matches_legacy_oracle_across_modes_dtypes_errors_wrap_and_hysteresis() {
        let mut rng = 0xD15E_A5E5_1234_5678u64;
        let mut next_u64 = || {
            rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };

        // 1. Randomized parity across Int32/Int64, sub-256 partial pools (64/128/255),
        //    inline (<=8), dense (<=65536), and sparse (>65536), covering ascending,
        //    scrambled, deduplicated Restore, duplicate Snapshot error, OOB, negative row,
        //    live row, capacity overflow, and truncated frame error precedence.
        for &(host_rows, dtype) in &[
            (64u32, Dtype::Int64),
            (128u32, Dtype::Int64),
            (255u32, Dtype::Int32),
            (256u32, Dtype::Int32),
            (16_384u32, Dtype::Int64),
            ((DENSE_HOST_SLOT_INDEX_LIMIT as u32) + 512, Dtype::Int64),
        ] {
            let transfer_rows: Vec<u32> = (0..128u32)
                .map(|i| 128 + if i >= 64 { i + 3 } else { i })
                .collect();
            let mut rewriter = synthetic_rewriter(256, transfer_rows, host_rows, 64, dtype);
            let elem_sz = dtype.size();

            for case in 0..80usize {
                let kind = if case % 2 == 0 {
                    GraphKind::Snapshot
                } else {
                    GraphKind::Restore
                };
                let gidx = usize::from(kind == GraphKind::Restore);
                let live_rows = match case % 8 {
                    0 => 0,
                    1 => 1,
                    2 => 8,
                    3 => 9,
                    4 => 32,
                    5 => 96,
                    6 => 140, // triggers capacity error on unique Snapshot, deduplicated Ok on Restore
                    _ => (next_u64() as usize) % 128,
                };
                let ascending = case % 5 == 0;
                let inject_err = case % 11 == 0 && live_rows > 0;
                let truncate_frame = case % 17 == 0 && live_rows > 2;

                let mut raw_slots: Vec<i64> = Vec::with_capacity(live_rows);
                if ascending {
                    let base = (next_u64() as u32)
                        % (host_rows.saturating_sub(live_rows as u32 + 4).max(1));
                    for l in 0..live_rows {
                        raw_slots.push(i64::from(128 + base + l as u32));
                    }
                } else {
                    let domain = if kind == GraphKind::Restore && live_rows > 100 {
                        48u32
                    } else {
                        host_rows
                    };
                    for _ in 0..live_rows {
                        raw_slots.push(i64::from(128 + ((next_u64() as u32) % domain)));
                    }
                }
                if inject_err {
                    let pos = (next_u64() as usize) % live_rows;
                    raw_slots[pos] = match (case / 11) % 4 {
                        0 => -1,
                        1 => 127, // live execution row
                        2 => i64::from(128 + host_rows),
                        _ => raw_slots[0], // duplicate for Snapshot
                    };
                }

                let live_bytes = (live_rows as i32).to_le_bytes();
                let mut state_bytes = Vec::with_capacity(live_rows * elem_sz);
                for &v in &raw_slots {
                    if dtype == Dtype::Int32 {
                        state_bytes.extend_from_slice(&(v as i32).to_le_bytes());
                    } else {
                        state_bytes.extend_from_slice(&v.to_le_bytes());
                    }
                }
                let frame_len = if truncate_frame {
                    16 + (live_rows - 1) * elem_sz
                } else {
                    16 + live_rows * elem_sz
                };
                let mut frame_opt = vec![0x5Au8; frame_len];
                frame_opt[0..4].copy_from_slice(&live_bytes);
                let copy_len = state_bytes.len().min(frame_len.saturating_sub(16));
                frame_opt[16..16 + copy_len].copy_from_slice(&state_bytes[..copy_len]);
                let mut frame_leg = frame_opt.clone();
                let orig_frame = frame_opt.clone();

                let buf_name = if kind == GraphKind::Snapshot {
                    "dst_rows"
                } else {
                    "src_rows"
                };
                let uploads = [
                    Upload {
                        buffer: "live_rows",
                        offset: 0,
                        bytes: &live_bytes,
                    },
                    Upload {
                        buffer: buf_name,
                        offset: 0,
                        bytes: &state_bytes,
                    },
                ];

                let leg = legacy_prepare_step(&rewriter, gidx, kind, &uploads, &mut frame_leg);
                let opt = rewriter
                    .prepare_step(gidx, kind, &uploads, &mut frame_opt)
                    .map(|p| (p.direction, p.copies.to_vec(), p.runs.to_vec()));

                match (opt, leg) {
                    (Ok(o), Ok(l)) => {
                        assert_eq!(
                            o, l,
                            "output mismatch host_rows={host_rows} dtype={dtype:?} case={case}"
                        );
                        assert_eq!(frame_opt, frame_leg, "frame bytes mismatch case={case}");
                    }
                    (Err(eo), Err(el)) => {
                        assert_eq!(
                            eo.to_string(),
                            el.to_string(),
                            "error mismatch host_rows={host_rows} dtype={dtype:?} case={case}"
                        );
                        assert_eq!(
                            frame_opt, orig_frame,
                            "error mutated frame_input case={case}"
                        );
                        assert_eq!(frame_leg, orig_frame);
                    }
                    (o, l) => panic!(
                        "result mismatch host_rows={host_rows} case={case}: opt={o:?} leg={l:?}"
                    ),
                }
            }
        }

        // 2. Verify atomic `i32` overflow rejection leaves `frame_input` untouched.
        {
            let mut rewriter =
                synthetic_rewriter(16, vec![u32::MAX - 1, u32::MAX], 256, 64, Dtype::Int32);
            let live_bytes = 2i32.to_le_bytes();
            let state_bytes: Vec<u8> = [128i32, 129i32]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect();
            let mut frame = vec![0x33u8; 32];
            frame[0..4].copy_from_slice(&live_bytes);
            frame[16..24].copy_from_slice(&state_bytes);
            let snapshot_before = frame.clone();
            let uploads = [
                Upload {
                    buffer: "live_rows",
                    offset: 0,
                    bytes: &live_bytes,
                },
                Upload {
                    buffer: "dst_rows",
                    offset: 0,
                    bytes: &state_bytes,
                },
            ];
            let err = rewriter
                .prepare_step(0, GraphKind::Snapshot, &uploads, &mut frame)
                .expect_err("gpu_state_row > i32::MAX must fail closed");
            assert!(err.to_string().contains("exceeds i32"));
            assert_eq!(frame, snapshot_before);
        }

        // 3. Exercise `u32::MAX` generation wrap and bounded hysteresis shrink on `HostSlotIndex`.
        {
            let transfer_rows: Vec<u32> = (128..192).collect();
            let mut rewriter = synthetic_rewriter(64, transfer_rows, 16_384, 64, Dtype::Int64);
            rewriter.slot_index.epoch = u32::MAX;

            let run_batch = |rw: &mut HostSnapshotRewriter, slots: &[u32]| {
                let live_bytes = (slots.len() as i32).to_le_bytes();
                let state_bytes: Vec<u8> = slots
                    .iter()
                    .flat_map(|&s| i64::from(128 + s).to_le_bytes())
                    .collect();
                let mut frame = vec![0u8; 16 + state_bytes.len()];
                frame[0..4].copy_from_slice(&live_bytes);
                frame[16..].copy_from_slice(&state_bytes);
                let uploads = [
                    Upload {
                        buffer: "live_rows",
                        offset: 0,
                        bytes: &live_bytes,
                    },
                    Upload {
                        buffer: "dst_rows",
                        offset: 0,
                        bytes: &state_bytes,
                    },
                ];
                rw.prepare_step(0, GraphKind::Snapshot, &uploads, &mut frame)
                    .unwrap()
                    .copies
                    .len()
            };

            // Scrambled high-slot spike forces BOTH `gens` and `sorted_idx` to grow past 16,000.
            let spike_slots: Vec<u32> = (0..16u32).rev().map(|i| 16_000 + i).collect();
            assert_eq!(run_batch(&mut rewriter, &spike_slots), 16);
            assert_eq!(rewriter.slot_index.epoch, 1, "epoch must wrap cleanly to 1");
            assert!(rewriter.slot_index.gens.capacity() >= 16_016);
            assert!(rewriter.slot_index.sorted_idx.capacity() >= 16_016);

            // Sustained small-slot streak shrinks BOTH vectors back to bounded retention.
            let small_slots: Vec<u32> = (0..16u32).rev().collect();
            for _ in 0..(DENSE_HOST_SLOT_SHRINK_STREAK - 1) {
                assert_eq!(run_batch(&mut rewriter, &small_slots), 16);
            }
            // Rejected dense batches (invalid slot or duplicate Snapshot destination) must
            // neither advance `small_streak` nor trigger shrink early.
            let streak_before_errors = rewriter.slot_index.small_streak;
            assert_eq!(streak_before_errors, DENSE_HOST_SLOT_SHRINK_STREAK - 1);
            for bad_raw in [
                vec![-1i64; 12],
                vec![128i64, 129, 130, 131, 132, 133, 134, 135, 136, 128],
            ] {
                let live_bytes = (bad_raw.len() as i32).to_le_bytes();
                let state_bytes: Vec<u8> = bad_raw.iter().flat_map(|&v| v.to_le_bytes()).collect();
                let mut frame = vec![0u8; 16 + state_bytes.len()];
                frame[0..4].copy_from_slice(&live_bytes);
                frame[16..].copy_from_slice(&state_bytes);
                let uploads = [
                    Upload {
                        buffer: "live_rows",
                        offset: 0,
                        bytes: &live_bytes,
                    },
                    Upload {
                        buffer: "dst_rows",
                        offset: 0,
                        bytes: &state_bytes,
                    },
                ];
                assert!(
                    rewriter
                        .prepare_step(0, GraphKind::Snapshot, &uploads, &mut frame)
                        .is_err()
                );
                assert_eq!(rewriter.slot_index.small_streak, streak_before_errors);
            }
            assert!(
                rewriter.slot_index.gens.capacity() >= 16_016,
                "must stay warm until streak reaches threshold"
            );
            assert_eq!(run_batch(&mut rewriter, &small_slots), 16);
            assert!(
                rewriter.slot_index.gens.capacity() > 0
                    && rewriter.slot_index.gens.capacity() <= DENSE_HOST_SLOT_RETAIN_CAP * 2,
                "gens capacity must shrink into bounded retention range: got {}",
                rewriter.slot_index.gens.capacity()
            );
            assert!(
                rewriter.slot_index.sorted_idx.capacity() > 0
                    && rewriter.slot_index.sorted_idx.capacity() <= DENSE_HOST_SLOT_RETAIN_CAP * 2,
                "sorted_idx capacity must shrink into bounded retention range: got {}",
                rewriter.slot_index.sorted_idx.capacity()
            );
        }
    }

    #[test]
    fn prepare_step_sub_256_partial_pool_and_sparse_inline_boundary_match_legacy_oracle() {
        // 1. Partially allocated sub-256 host pools (`64..=255` rows) with `live_rows > 8`
        //    must size the dense `HostSlotIndex` to `host_rows` without panicking on `Ord::clamp`,
        //    matching `legacy_prepare_step` on real `dp_ep_fixture` Snapshot/Restore graphs.
        let (config, manifest) = dp_ep_fixture(64, 4096, 64, 16, 64, true);
        let plan = HostSnapshotPlan::plan(&config, &manifest, Some(64u64 << 30)).unwrap();
        let snap_idx = manifest
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Snapshot && g.batch_capacity == 64)
            .unwrap();
        let rest_idx = manifest
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Restore && g.batch_capacity == 64)
            .unwrap();
        let snap_binding = plan.bindings[snap_idx].as_ref().unwrap();
        let rest_binding = plan.bindings[rest_idx].as_ref().unwrap();
        let snap_live_buf = snap_binding.live_rows_buffer.as_str();
        let snap_state_buf = snap_binding.state_row_buffer.as_str();
        let rest_live_buf = rest_binding.live_rows_buffer.as_str();
        let rest_state_buf = rest_binding.state_row_buffer.as_str();

        for &host_rows in &[64u32, 128u32, 255u32] {
            let mut rewriter = HostSnapshotRewriter::from_plan(
                &plan,
                HostChunkGeometry::new(host_rows, HOST_ALLOC_CHUNK_ROWS),
            );
            for &live_rows in &[9usize, 16usize, 32usize] {
                for &(is_restore, scrambled) in
                    &[(false, false), (false, true), (true, false), (true, true)]
                {
                    let (gidx, kind, binding, live_buf, state_buf) = if is_restore {
                        (
                            rest_idx,
                            GraphKind::Restore,
                            rest_binding,
                            rest_live_buf,
                            rest_state_buf,
                        )
                    } else {
                        (
                            snap_idx,
                            GraphKind::Snapshot,
                            snap_binding,
                            snap_live_buf,
                            snap_state_buf,
                        )
                    };
                    let slots: Vec<u32> = (0..live_rows)
                        .map(|lane| {
                            let s = if is_restore {
                                // Exercise deduplication on Restore alongside unique Snapshot slots.
                                ((lane * 5) % (live_rows / 2).max(1)) as u32
                            } else if scrambled {
                                (host_rows - 1) - (lane as u32)
                            } else {
                                lane as u32
                            };
                            assert!(s < host_rows);
                            plan.execution_rows + s
                        })
                        .collect();

                    let live_bytes = (live_rows as i32).to_le_bytes();
                    let state_bytes: Vec<u8> = slots
                        .iter()
                        .flat_map(|&v| match binding.state_row_dtype {
                            Dtype::Int32 => (v as i32).to_le_bytes().to_vec(),
                            Dtype::Int64 => i64::from(v).to_le_bytes().to_vec(),
                            other => panic!("unexpected state_row dtype: {other:?}"),
                        })
                        .collect();

                    let mut frame_opt = vec![0x42u8; manifest.input_frame_bytes];
                    frame_opt[binding.live_rows_host_offset..binding.live_rows_host_offset + 4]
                        .copy_from_slice(&live_bytes);
                    frame_opt[binding.state_row_host_offset
                        ..binding.state_row_host_offset + state_bytes.len()]
                        .copy_from_slice(&state_bytes);
                    let mut frame_leg = frame_opt.clone();

                    let uploads = [
                        Upload {
                            buffer: live_buf,
                            offset: 0,
                            bytes: &live_bytes,
                        },
                        Upload {
                            buffer: state_buf,
                            offset: 0,
                            bytes: &state_bytes,
                        },
                    ];

                    let leg = legacy_prepare_step(&rewriter, gidx, kind, &uploads, &mut frame_leg)
                        .expect("legacy oracle must succeed on sub-256 pool");
                    let opt = rewriter
                        .prepare_step(gidx, kind, &uploads, &mut frame_opt)
                        .expect("dense path must succeed on sub-256 pool");
                    let opt_tuple = (opt.direction, opt.copies.to_vec(), opt.runs.to_vec());
                    assert_eq!(
                        opt_tuple, leg,
                        "sub-256 parity mismatch host_rows={host_rows} live_rows={live_rows} restore={is_restore} scrambled={scrambled}"
                    );
                    assert_eq!(frame_opt, frame_leg);
                    assert_eq!(
                        rewriter.slot_index.gens.len(),
                        host_rows as usize,
                        "dense table must size to sub-256 host_rows without over-allocating"
                    );
                }
            }
        }

        // 2. Sparse/inline boundary (`host_rows > DENSE_HOST_SLOT_INDEX_LIMIT` with
        //    `live_rows <= INLINE_DEDUP_LIMIT` vs `live_rows == INLINE_DEDUP_LIMIT + 1`):
        //    both regimes leave the dense `HostSlotIndex` unallocated and match the legacy oracle.
        let sparse_host_rows = (DENSE_HOST_SLOT_INDEX_LIMIT as u32) + 512;
        let transfer_rows: Vec<u32> = (128..160).collect();
        let mut sparse_rw =
            synthetic_rewriter(64, transfer_rows, sparse_host_rows, 64, Dtype::Int64);
        for &live_rows in &[1usize, 4usize, INLINE_DEDUP_LIMIT, INLINE_DEDUP_LIMIT + 1] {
            for &(kind, gidx, buf_name, dup_last) in &[
                (GraphKind::Snapshot, 0usize, "dst_rows", false),
                (GraphKind::Snapshot, 0usize, "dst_rows", true),
                (GraphKind::Restore, 1usize, "src_rows", true),
            ] {
                if dup_last && live_rows < 2 {
                    continue;
                }
                // Place virtual slots strictly above `DENSE_HOST_SLOT_INDEX_LIMIT` in reverse order.
                let mut raw_slots: Vec<i64> = (0..live_rows)
                    .map(|l| {
                        i64::from(128 + (DENSE_HOST_SLOT_INDEX_LIMIT as u32) + 400 - (l as u32) * 3)
                    })
                    .collect();
                if dup_last {
                    raw_slots[live_rows - 1] = raw_slots[0];
                }
                let live_bytes = (live_rows as i32).to_le_bytes();
                let state_bytes: Vec<u8> =
                    raw_slots.iter().flat_map(|&v| v.to_le_bytes()).collect();
                let mut frame_opt = vec![0x77u8; 16 + state_bytes.len()];
                frame_opt[0..4].copy_from_slice(&live_bytes);
                frame_opt[16..].copy_from_slice(&state_bytes);
                let mut frame_leg = frame_opt.clone();
                let orig_frame = frame_opt.clone();
                let uploads = [
                    Upload {
                        buffer: "live_rows",
                        offset: 0,
                        bytes: &live_bytes,
                    },
                    Upload {
                        buffer: buf_name,
                        offset: 0,
                        bytes: &state_bytes,
                    },
                ];

                let leg = legacy_prepare_step(&sparse_rw, gidx, kind, &uploads, &mut frame_leg);
                let opt = sparse_rw
                    .prepare_step(gidx, kind, &uploads, &mut frame_opt)
                    .map(|p| (p.direction, p.copies.to_vec(), p.runs.to_vec()));
                match (opt, leg) {
                    (Ok(o), Ok(l)) => {
                        assert_eq!(o, l);
                        assert_eq!(frame_opt, frame_leg);
                    }
                    (Err(eo), Err(el)) => {
                        assert_eq!(eo.to_string(), el.to_string());
                        assert_eq!(frame_opt, orig_frame);
                        assert_eq!(frame_leg, orig_frame);
                    }
                    (o, l) => {
                        panic!("sparse/inline mismatch live_rows={live_rows}: {o:?} vs {l:?}")
                    }
                }
                assert!(
                    sparse_rw.slot_index.gens.is_empty(),
                    "host_rows > DENSE_HOST_SLOT_INDEX_LIMIT must not allocate dense slot_index"
                );
            }
        }
    }

    /// CPU release microbenchmark for `HostSnapshotRewriter::prepare_step` across `B = 16..512`.
    ///
    /// Single-head invocation:
    /// ```sh
    /// cargo test --offline --locked --release --manifest-path helios/Cargo.toml \
    ///   --features runtime-core,server --lib -- \
    ///   execution::host_snapshot_overflow::tests::bench_host_snapshot_prepare_step_scaling \
    ///   --exact --ignored --nocapture --test-threads=1
    /// ```
    ///
    /// Interleaved copied-binary A/B reproduction against `upstream/main`:
    /// build `--release --lib --no-run` once for base and once for head, copy each compiled
    /// `helios` lib test binary, and execute 3 interleaved pairs (`B1, O1, O2, B2, B3, O3`) with
    /// `execution::host_snapshot_overflow::tests::bench_host_snapshot_prepare_step_scaling --exact --ignored --nocapture --test-threads=1`.
    #[test]
    #[ignore = "CPU release microbenchmark for HostSnapshotRewriter::prepare_step across B=16..512"]
    fn bench_host_snapshot_prepare_step_scaling() {
        use std::hint::black_box;
        use std::time::Instant;

        for &(batch, iters) in &[
            (16usize, 40_000usize),
            (64, 10_000),
            (256, 2_500),
            (512, 1_000),
        ] {
            let transfer_rows: Vec<u32> = (128..(128 + batch as u32)).collect();
            let mut rewriter = synthetic_rewriter(batch, transfer_rows, 16_384, 64, Dtype::Int64);

            // 1. Ascending Snapshot (zero-sort, zero-binary-search fast path)
            let asc_slots: Vec<i64> = (0..batch).map(|i| 128 + (i as i64) * 2).collect();
            let asc_state: Vec<u8> = asc_slots.iter().flat_map(|v| v.to_le_bytes()).collect();
            let live_bytes = (batch as i32).to_le_bytes();
            let mut asc_template = vec![0u8; 16 + asc_state.len()];
            asc_template[0..4].copy_from_slice(&live_bytes);
            asc_template[16..].copy_from_slice(&asc_state);
            let snap_uploads = [
                Upload {
                    buffer: "live_rows",
                    offset: 0,
                    bytes: &live_bytes,
                },
                Upload {
                    buffer: "dst_rows",
                    offset: 0,
                    bytes: &asc_state,
                },
            ];
            let mut frame = asc_template.clone();
            let mut chk_asc = 0u64;
            let t0 = Instant::now();
            for _ in 0..iters {
                frame.copy_from_slice(&asc_template);
                let xfer = rewriter
                    .prepare_step(0, GraphKind::Snapshot, black_box(&snap_uploads), &mut frame)
                    .unwrap();
                chk_asc = chk_asc
                    .wrapping_mul(31)
                    .wrapping_add(
                        xfer.copies.len() as u64 ^ (xfer.runs.len() as u64).rotate_left(16),
                    )
                    .wrapping_add(u64::from_le_bytes(frame[16..24].try_into().unwrap()));
            }
            let snap_asc_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            // 2. Scrambled Snapshot (worst-case O(B^2) dedup + O(B log B) binary_search in base)
            let mut rng = 0xCAFE_1234_5678_9ABCu64 ^ (batch as u64);
            let mut scr_slots: Vec<i64> = (0..batch).map(|i| 128 + (i as i64) * 3 + 7).collect();
            for i in (1..scr_slots.len()).rev() {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let j = ((rng >> 33) as usize) % (i + 1);
                scr_slots.swap(i, j);
            }
            let scr_state: Vec<u8> = scr_slots.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut scr_template = vec![0u8; 16 + scr_state.len()];
            scr_template[0..4].copy_from_slice(&live_bytes);
            scr_template[16..].copy_from_slice(&scr_state);
            let scr_uploads = [
                Upload {
                    buffer: "live_rows",
                    offset: 0,
                    bytes: &live_bytes,
                },
                Upload {
                    buffer: "dst_rows",
                    offset: 0,
                    bytes: &scr_state,
                },
            ];
            let mut chk_scr = 0u64;
            let t1 = Instant::now();
            for _ in 0..iters {
                frame.copy_from_slice(&scr_template);
                let xfer = rewriter
                    .prepare_step(0, GraphKind::Snapshot, black_box(&scr_uploads), &mut frame)
                    .unwrap();
                chk_scr = chk_scr
                    .wrapping_mul(31)
                    .wrapping_add(
                        xfer.copies.len() as u64 ^ (xfer.runs.len() as u64).rotate_left(16),
                    )
                    .wrapping_add(u64::from_le_bytes(frame[16..24].try_into().unwrap()));
            }
            let snap_scr_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

            // 3. Deduplicated Restore (25% unique shared-prefix parents across scrambled lanes)
            let uniq = (batch / 4).max(1);
            let rest_slots: Vec<i64> = (0..batch)
                .map(|i| 128 + (((i * 7 + 3) % uniq) as i64) * 5)
                .collect();
            let rest_state: Vec<u8> = rest_slots.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut rest_template = vec![0u8; 16 + rest_state.len()];
            rest_template[0..4].copy_from_slice(&live_bytes);
            rest_template[16..].copy_from_slice(&rest_state);
            let rest_uploads = [
                Upload {
                    buffer: "live_rows",
                    offset: 0,
                    bytes: &live_bytes,
                },
                Upload {
                    buffer: "src_rows",
                    offset: 0,
                    bytes: &rest_state,
                },
            ];
            let mut chk_rest = 0u64;
            let t2 = Instant::now();
            for _ in 0..iters {
                frame.copy_from_slice(&rest_template);
                let xfer = rewriter
                    .prepare_step(1, GraphKind::Restore, black_box(&rest_uploads), &mut frame)
                    .unwrap();
                chk_rest = chk_rest
                    .wrapping_mul(31)
                    .wrapping_add(
                        xfer.copies.len() as u64 ^ (xfer.runs.len() as u64).rotate_left(16),
                    )
                    .wrapping_add(u64::from_le_bytes(frame[16..24].try_into().unwrap()));
            }
            let rest_dedup_us = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;

            println!(
                "BENCH_HOST_SNAPSHOT_B{batch} snap_asc_us={snap_asc_us:.3} \
                 snap_scr_us={snap_scr_us:.3} rest_dedup_us={rest_dedup_us:.3} \
                 chk=({chk_asc:#x},{chk_scr:#x},{chk_rest:#x})"
            );
        }
    }
}
