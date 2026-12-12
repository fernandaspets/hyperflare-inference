/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native multi-rank DP-EP serving runtime over independent per-rank workers and a
//! lockstep collective wave coordinator.

use std::{
    collections::VecDeque,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use crate::{
    Error, ExecutionError, Result, Shutdown,
    cache::{Fence, SnapshotId},
    execution::{
        ExecutionManifest, FrameCompletion, GraphExecutor, GraphKind, RankPeers, SpeculativeRole,
        Upload,
        dp_ep::{
            CachePadded, DecodeProposal, DpEpCatalog, DpEpCoordinator, DpEpGraphInfo,
            DpEpRankAction, DpEpRankProposal, DpEpSplitLadder, DpEpSplitMidpointBid,
            DpEpSplitRankOutcome, DpEpSplitVerifyAction, DpEpVerifyEntry, DpEpWaveDecision,
            DpRouter, ExecutionMode, NarrowCancelMasks, NarrowCycleDecision, NarrowPressureAction,
            NarrowRankStatus, NarrowReservationPressure, NarrowSplitVerifyAgreement, NarrowStep,
            NarrowSurvivingCounts, PrefillProposal, SplitDecodeProposal,
        },
        split_chain::{DpEpSplitChain, SplitChainRankAssignment},
        host_snapshot_overflow::{HostSnapshotPlan, available_host_memory_bytes},
    },
    model::ModelConfig,
    scheduler::{
        PolicyConfig, RequestScheduler, ScheduledPlan, ScheduledStep, SchedulerCatalog,
        SchedulerStats,
    },
};

use super::{
    ImagePreparation, Incoming, ModelRuntime, NarrowAdmitOutcome, RuntimeIngress, Worker,
    check_async_transfers_health, collect_async_transfer_health, collect_engram_stats,
    configure_scheduler, configure_scheduler_for_graphs_with_options, observe_submission,
    validate_sampling_admissions,
};
use super::super::split_speculative::{
    PackedGrammarScratch, SplitCatalog, SplitLaneInput, SplitLaneOutcome, demanded_verify_tokens,
    merge_phase_timing,
};

/// Minimal rank execution seam allowing production [`GraphExecutor`] execution and
/// deterministic multi-thread CPU tests backed by a blocking cross-rank barrier.
pub(super) trait RankBackend {
    fn manifest(&self) -> &ExecutionManifest;
    fn next_fence(&self) -> Result<Fence>;
    fn outstanding(&self) -> usize;
    fn submit_step(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>>;
    fn submit_step_with_options(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
        _read_grammar_drafts: bool,
    ) -> Result<Option<Fence>> {
        self.submit_step(graph_index, uploads, requires_empty_queue, blocks_following)
    }
    fn submit_chained_split_proposal(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
    ) -> Result<Option<Fence>> {
        self.submit_step_with_options(graph_index, uploads, true, false, false)
    }
    fn submit_chained_split_verify(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
    ) -> Result<Option<Fence>> {
        self.submit_step_with_options(graph_index, uploads, false, true, false)
    }
    fn poll(&mut self) -> Result<Option<FrameCompletion>>;
    fn park(&self) -> bool;
    fn prefers_spin(&self) -> bool {
        false
    }
    fn host_snapshot_overflow_active(&self) -> bool {
        false
    }

    fn copy_gate(&self) -> Option<&crate::offload::CopyEngineGate> {
        None
    }
}

/// Production DP-EP rank executor pairing [`GraphExecutor`] with [`crate::offload::PeerGraphLeases`]
/// so host prefix-cache Copy Engine batches never overlap PCIe peer-access collective graphs.
struct DpEpRankExecutor {
    inner: GraphExecutor,
    leases: crate::offload::PeerGraphLeases,
    copy_gate: Option<Arc<crate::offload::CopyEngineGate>>,
}

impl DpEpRankExecutor {
    fn new(
        inner: GraphExecutor,
        copy_gate: Option<Arc<crate::offload::CopyEngineGate>>,
        peer_copy_graphs: Vec<bool>,
    ) -> Self {
        let leases = crate::offload::PeerGraphLeases::new(copy_gate.clone(), peer_copy_graphs);
        Self {
            inner,
            leases,
            copy_gate,
        }
    }

    fn host_snapshot_overflow_info(&self) -> Option<(u32, u32, usize)> {
        self.inner.host_snapshot_overflow_info()
    }

    fn host_snapshot_row_backing(
        &self,
    ) -> Option<Arc<dyn crate::offload::RowAddressResolver>> {
        self.inner.host_snapshot_row_backing()
    }
}

impl RankBackend for DpEpRankExecutor {
    fn manifest(&self) -> &ExecutionManifest {
        self.inner.manifest()
    }

    fn next_fence(&self) -> Result<Fence> {
        self.inner.next_fence()
    }

    fn outstanding(&self) -> usize {
        self.inner.outstanding()
    }

    fn submit_step(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        let inner = &mut self.inner;
        self.leases.with_submit_lease(
            graph_index,
            inner,
            |inner| {
                inner.submit_step(
                    graph_index,
                    uploads,
                    requires_empty_queue,
                    blocks_following,
                )
            },
            |inner| inner.is_poisoned(),
        )
    }

    fn submit_step_with_options(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
        read_grammar_drafts: bool,
    ) -> Result<Option<Fence>> {
        let inner = &mut self.inner;
        self.leases.with_submit_lease(
            graph_index,
            inner,
            |inner| {
                inner.submit_step_with_options(
                    graph_index,
                    uploads,
                    requires_empty_queue,
                    blocks_following,
                    read_grammar_drafts,
                )
            },
            |inner| inner.is_poisoned(),
        )
    }

    fn submit_chained_split_proposal(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
    ) -> Result<Option<Fence>> {
        let inner = &mut self.inner;
        self.leases.with_submit_lease(
            graph_index,
            inner,
            |inner| inner.submit_chained_split_proposal(graph_index, uploads),
            |inner| inner.is_poisoned(),
        )
    }

    fn submit_chained_split_verify(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
    ) -> Result<Option<Fence>> {
        let inner = &mut self.inner;
        self.leases.with_submit_lease(
            graph_index,
            inner,
            |inner| inner.submit_chained_split_verify(graph_index, uploads),
            |inner| inner.is_poisoned(),
        )
    }

    fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        match self.inner.poll() {
            Ok(completion) => {
                if let Some(ref frame) = completion {
                    self.leases.release_through(frame.fence);
                }
                Ok(completion)
            }
            Err(error) => {
                if self.inner.is_poisoned() && !self.leases.is_empty() {
                    self.leases.poison(error.to_string());
                }
                Err(error)
            }
        }
    }

    fn park(&self) -> bool {
        self.inner.park()
    }

    fn prefers_spin(&self) -> bool {
        self.inner.prefers_spin()
    }

    fn host_snapshot_overflow_active(&self) -> bool {
        self.inner.host_snapshot_overflow_info().is_some()
    }

    fn copy_gate(&self) -> Option<&crate::offload::CopyEngineGate> {
        self.copy_gate.as_deref()
    }
}

impl StartupBackend for DpEpRankExecutor {
    fn referenced_tuning_graphs(&self) -> Vec<usize> {
        self.inner.manifest().referenced_tuning_graphs()
    }

    fn run_tuning_graph(&mut self, index: usize) -> Result<()> {
        self.inner.run_tuning_graph(index)
    }

    fn finish_startup(&mut self) -> Result<()> {
        self.inner.finish_startup()
    }

    fn outstanding(&self) -> usize {
        self.inner.outstanding()
    }

    fn close(&mut self) -> Shutdown {
        let shutdown = self.inner.close();
        self.leases.finish_shutdown(&shutdown);
        shutdown
    }

    fn abandon(&mut self, error: Error) -> Shutdown {
        self.leases.poison(error.to_string());
        self.inner.abandon(error)
    }
}

impl RankBackend for GraphExecutor {
    fn manifest(&self) -> &ExecutionManifest {
        GraphExecutor::manifest(self)
    }

    fn next_fence(&self) -> Result<Fence> {
        GraphExecutor::next_fence(self)
    }

    fn outstanding(&self) -> usize {
        GraphExecutor::outstanding(self)
    }

    fn submit_step(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        GraphExecutor::submit_step(
            self,
            graph_index,
            uploads,
            requires_empty_queue,
            blocks_following,
        )
    }

    fn submit_step_with_options(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
        read_grammar_drafts: bool,
    ) -> Result<Option<Fence>> {
        GraphExecutor::submit_step_with_options(
            self,
            graph_index,
            uploads,
            requires_empty_queue,
            blocks_following,
            read_grammar_drafts,
        )
    }

    fn submit_chained_split_proposal(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
    ) -> Result<Option<Fence>> {
        GraphExecutor::submit_chained_split_proposal(self, graph_index, uploads)
    }

    fn submit_chained_split_verify(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
    ) -> Result<Option<Fence>> {
        GraphExecutor::submit_chained_split_verify(self, graph_index, uploads)
    }

    fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        GraphExecutor::poll(self)
    }

    fn park(&self) -> bool {
        GraphExecutor::park(self)
    }

    fn prefers_spin(&self) -> bool {
        GraphExecutor::prefers_spin(self)
    }

    fn host_snapshot_overflow_active(&self) -> bool {
        GraphExecutor::host_snapshot_overflow_info(self).is_some()
    }
}

fn apply_scheduler_stats_delta(
    total: &mut SchedulerStats,
    old: SchedulerStats,
    new: SchedulerStats,
) {
    macro_rules! delta {
        ($($field:ident),+ $(,)?) => {
            let SchedulerStats { $($field: _),+ } = old;
            $(
                total.$field = total.$field.wrapping_sub(old.$field).wrapping_add(new.$field);
            )+
        };
    }
    delta!(
        cache_lookups,
        cache_hits,
        reused_tokens,
        snapshot_publications,
        snapshot_evictions,
        message_checkpoints,
        prompt_checkpoints,
        active_requests,
        active_decode_lanes,
        active_prefill_lanes,
        free_slots,
        retiring_slots,
        free_pages,
        free_snapshots,
        snapshot_capacity,
        snapshot_backing_pages,
        cached_checkpoints,
        cached_pages,
        host_lookups,
        host_hits,
        host_reused_tokens,
        inbound_waiting,
        preemptions,
        checkpoint_anchor_captures,
        checkpoint_message_captures,
        checkpoint_endpoint_captures,
        checkpoint_skip_unknown_cost,
        checkpoint_skip_work_budget,
        checkpoint_skip_storage,
        checkpoint_extra_work_ns,
        checkpoint_anchor_guards,
    );
}

#[derive(Default)]
struct RankMetricsSlot {
    stats: SchedulerStats,
    active: usize,
    active_decode: usize,
    active_prefill: usize,
    pending: usize,
    last_raw_cache: (u64, u64, u64),
}

struct FleetMetricsState {
    ranks: Vec<RankMetricsSlot>,
    owned_cache: (u64, u64, u64),
    total: SchedulerStats,
    total_pending: usize,
    store_stats: Vec<Option<flare_selene::StoreStats>>,
    offload_urgent: Vec<bool>,
    gate_urgent_published: bool,
}

fn sum_store_stats(ranks: &[Option<flare_selene::StoreStats>]) -> Option<flare_selene::StoreStats> {
    let mut any = false;
    let mut total = flare_selene::StoreStats::default();
    for stats in ranks.iter().flatten() {
        any = true;
        total.decode.original_bytes = total
            .decode
            .original_bytes
            .saturating_add(stats.decode.original_bytes);
        total.decode.stored_bytes = total
            .decode
            .stored_bytes
            .saturating_add(stats.decode.stored_bytes);
        total.decode.transform_ns = total
            .decode
            .transform_ns
            .saturating_add(stats.decode.transform_ns);
        total.decode.failed_windows = total
            .decode
            .failed_windows
            .saturating_add(stats.decode.failed_windows);
        total.decode.stored_failures = total
            .decode
            .stored_failures
            .saturating_add(stats.decode.stored_failures);
        total.decode.original_failures = total
            .decode
            .original_failures
            .saturating_add(stats.decode.original_failures);
        total.retirement_paths = total.retirement_paths.saturating_add(stats.retirement_paths);
        total.retirement_max_depth = total.retirement_max_depth.max(stats.retirement_max_depth);
        total.retirement_ns = total.retirement_ns.saturating_add(stats.retirement_ns);
        total.retirement_max_ns = total.retirement_max_ns.max(stats.retirement_max_ns);
        for (dst, src) in total
            .retirement_latency_buckets
            .iter_mut()
            .zip(stats.retirement_latency_buckets)
        {
            *dst = dst.saturating_add(src);
        }
        total.retirement_pinned_bytes = total
            .retirement_pinned_bytes
            .saturating_add(stats.retirement_pinned_bytes);
        for (dst, src) in total.restores_by_tier.iter_mut().zip(stats.restores_by_tier) {
            *dst = dst.saturating_add(src);
        }
        total.lookups = total.lookups.saturating_add(stats.lookups);
        total.hits = total.hits.saturating_add(stats.hits);
        total.reused_tokens = total.reused_tokens.saturating_add(stats.reused_tokens);
        total.stored = total.stored.saturating_add(stats.stored);
        total.row_refills = total.row_refills.saturating_add(stats.row_refills);
        total.progress = total.progress.saturating_add(stats.progress);
        total.store_skipped = total.store_skipped.saturating_add(stats.store_skipped);
        total.store_failed = total.store_failed.saturating_add(stats.store_failed);
        for (dst, src) in total.held.iter_mut().zip(stats.held) {
            *dst = dst.saturating_add(src);
        }
        for (dst, src) in total.dropped.iter_mut().zip(stats.dropped) {
            *dst = dst.saturating_add(src);
        }
        for (dst, src) in total.refusal_drops.iter_mut().zip(stats.refusal_drops) {
            *dst = dst.saturating_add(src);
        }
        for (dst, src) in total.expired.iter_mut().zip(stats.expired) {
            *dst = dst.saturating_add(src);
        }
        for (dst, src) in total.rows_thinned.iter_mut().zip(stats.rows_thinned) {
            *dst = dst.saturating_add(src);
        }
        for (dst, src) in total.packed_records.iter_mut().zip(stats.packed_records) {
            *dst = dst.saturating_add(src);
        }
        for (dst, src) in total.per_rank_records.iter_mut().zip(stats.per_rank_records) {
            *dst = dst.saturating_add(src);
        }
        total.abandoned_stores = total.abandoned_stores.saturating_add(stats.abandoned_stores);
        for (dst_tier, src_tier) in total.root_records.iter_mut().zip(&stats.root_records) {
            for (dst, &src) in dst_tier.iter_mut().zip(src_tier) {
                *dst = dst.saturating_add(src);
            }
        }
        for (dst_tier, src_tier) in total.root_pages.iter_mut().zip(&stats.root_pages) {
            for (dst, &src) in dst_tier.iter_mut().zip(src_tier) {
                *dst = dst.saturating_add(src);
            }
        }
        for (dst, src) in total
            .deeper_link_records
            .iter_mut()
            .zip(stats.deeper_link_records)
        {
            *dst = dst.saturating_add(src);
        }
        for (dst, src) in total
            .deeper_link_pages
            .iter_mut()
            .zip(stats.deeper_link_pages)
        {
            *dst = dst.saturating_add(src);
        }
        total.fetched = total.fetched.saturating_add(stats.fetched);
        total.fetch_failed = total.fetch_failed.saturating_add(stats.fetch_failed);
        total.bytes_out = total.bytes_out.saturating_add(stats.bytes_out);
        total.bytes_in = total.bytes_in.saturating_add(stats.bytes_in);
        total.outbound_in_flight = total
            .outbound_in_flight
            .saturating_add(stats.outbound_in_flight);
        total.parked_records = total.parked_records.saturating_add(stats.parked_records);
        total.inbound_in_flight = total
            .inbound_in_flight
            .saturating_add(stats.inbound_in_flight);
        total.memory_records = total.memory_records.saturating_add(stats.memory_records);
        total.slots_used = total.slots_used.saturating_add(stats.slots_used);
        total.slots_total = total.slots_total.saturating_add(stats.slots_total);
        total.intake_slots = total.intake_slots.saturating_add(stats.intake_slots);
        total.memory_bytes = total.memory_bytes.saturating_add(stats.memory_bytes);
        total.disk_records = total.disk_records.saturating_add(stats.disk_records);
        total.disk_bytes = total.disk_bytes.saturating_add(stats.disk_bytes);
        total.disk_reserved_records = total
            .disk_reserved_records
            .saturating_add(stats.disk_reserved_records);
        total.disk_reserved_bytes = total
            .disk_reserved_bytes
            .saturating_add(stats.disk_reserved_bytes);
        if stats.outbound_rate.is_finite() && stats.outbound_rate > 0.0 {
            total.outbound_rate += stats.outbound_rate;
        }
        if stats.inbound_rate.is_finite() && stats.inbound_rate > 0.0 {
            total.inbound_rate += stats.inbound_rate;
        }
        if let Some(rates) = stats.pool_inbound_rates {
            let acc = total.pool_inbound_rates.get_or_insert([0.0; 4]);
            for (dst, src) in acc.iter_mut().zip(rates) {
                if src.is_finite() && src > 0.0 {
                    *dst += src;
                }
            }
        }
        for (dst, src) in total
            .spill_skipped_unprofitable
            .iter_mut()
            .zip(stats.spill_skipped_unprofitable)
        {
            *dst = dst.saturating_add(src);
        }
        for (dst, src) in total
            .spill_skipped_unprofitable_bytes
            .iter_mut()
            .zip(stats.spill_skipped_unprofitable_bytes)
        {
            *dst = dst.saturating_add(src);
        }
    }
    any.then_some(total)
}

/// Aggregates per-rank scheduler gauges into the server's fleet-wide [`Metrics`].
///
/// Physical KV pool counters (`free_pages`, `free_slots`, `cached_pages`, snapshots) are
/// summed across all `W` independent rank pools. Logical request ownership counters
/// (`active_requests`, `pending`, `cache_lookups`, `cache_hits`, `reused_tokens`) count
/// each request once on its deterministic owner rank so `W`-way Narrow replication never
/// inflates logical fleet totals by `W`.
pub(super) struct DpEpFleetMetrics {
    metrics: Arc<super::super::metrics::Metrics>,
    shared_host_store: bool,
    state: Mutex<FleetMetricsState>,
}

impl DpEpFleetMetrics {
    #[cfg(test)]
    pub fn new(metrics: Arc<super::super::metrics::Metrics>, world_size: usize) -> Self {
        Self::new_with_shared_store(metrics, world_size, false)
    }

    pub fn new_with_shared_store(
        metrics: Arc<super::super::metrics::Metrics>,
        world_size: usize,
        shared_host_store: bool,
    ) -> Self {
        Self {
            metrics,
            shared_host_store,
            state: Mutex::new(FleetMetricsState {
                ranks: (0..world_size).map(|_| RankMetricsSlot::default()).collect(),
                owned_cache: (0, 0, 0),
                total: SchedulerStats::default(),
                total_pending: 0,
                store_stats: vec![None; world_size],
                offload_urgent: vec![false; world_size],
                gate_urgent_published: false,
            }),
        }
    }

    pub fn update_store_stats(&self, rank: usize, stats: flare_selene::StoreStats) {
        if self.shared_host_store {
            self.metrics.store(stats);
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(slot) = state.store_stats.get_mut(rank) else {
            return;
        };
        *slot = Some(stats);
        if let Some(total) = sum_store_stats(&state.store_stats) {
            self.metrics.store(total);
        }
    }

    pub fn update_offload_urgent(
        &self,
        rank: usize,
        urgent: bool,
        copy_gate: Option<&crate::offload::CopyEngineGate>,
    ) {
        let Some(gate) = copy_gate else {
            return;
        };
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(slot) = state.offload_urgent.get_mut(rank) else {
            return;
        };
        if *slot == urgent {
            return;
        }
        *slot = urgent;
        let any_urgent = state.offload_urgent.iter().any(|&flag| flag);
        if any_urgent != state.gate_urgent_published {
            state.gate_urgent_published = any_urgent;
            gate.set_background_urgent(any_urgent);
        }
    }

    pub fn update(&self, rank: usize, stats: SchedulerStats, pending: usize) {
        self.update_with_ownership(
            rank,
            stats,
            stats.active_requests,
            stats.active_decode_lanes,
            stats.active_prefill_lanes,
            pending,
            false,
        );
    }

    pub(super) fn update_worker(&self, rank: usize, worker: &Worker<'_>, in_narrow: bool) {
        let stats = worker.scheduler.stats();
        let (active, active_decode, active_prefill) = if in_narrow {
            let (decode, prefill) = worker.owned_active_phase_counts();
            (worker.owned_active_count(), decode, prefill)
        } else {
            (
                stats.active_requests,
                stats.active_decode_lanes,
                stats.active_prefill_lanes,
            )
        };
        let pending = if in_narrow {
            worker.owned_pending_count()
        } else {
            worker.pending.len()
        };
        self.update_with_ownership(
            rank,
            stats,
            active,
            active_decode,
            active_prefill,
            pending,
            in_narrow,
        );
    }

    pub(super) fn record_owned_cache(&self, delta: (u64, u64, u64)) {
        if delta == (0, 0, 0) {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.owned_cache.0 = state.owned_cache.0.saturating_add(delta.0);
        state.owned_cache.1 = state.owned_cache.1.saturating_add(delta.1);
        state.owned_cache.2 = state.owned_cache.2.saturating_add(delta.2);
        state.total.cache_lookups = state.owned_cache.0;
        state.total.cache_hits = state.owned_cache.1;
        state.total.reused_tokens = state.owned_cache.2;
        // Keep `state` locked across gauge publication so concurrent rank updates cannot
        // interleave torn or reordered fleet-total writes (callers may still sample rank-local
        // `stats` in arbitrary order before acquiring the lock).
        self.metrics.scheduler(state.total);
        self.metrics
            .pending
            .store(state.total_pending as u64, Ordering::Relaxed);
    }

    fn update_with_ownership(
        &self,
        rank: usize,
        stats: SchedulerStats,
        active: usize,
        active_decode: usize,
        active_prefill: usize,
        pending: usize,
        in_narrow: bool,
    ) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(slot) = state.ranks.get_mut(rank) else {
            return;
        };
        let raw_cache = (stats.cache_lookups, stats.cache_hits, stats.reused_tokens);
        if slot.stats == stats
            && slot.active == active
            && slot.active_decode == active_decode
            && slot.active_prefill == active_prefill
            && slot.pending == pending
            && slot.last_raw_cache == raw_cache
        {
            return;
        }
        let old_stats = slot.stats;
        let old_active = slot.active;
        let old_active_decode = slot.active_decode;
        let old_active_prefill = slot.active_prefill;
        let old_pending = slot.pending;
        let delta = (
            raw_cache.0.saturating_sub(slot.last_raw_cache.0),
            raw_cache.1.saturating_sub(slot.last_raw_cache.1),
            raw_cache.2.saturating_sub(slot.last_raw_cache.2),
        );
        slot.last_raw_cache = raw_cache;
        slot.stats = stats;
        slot.active = active;
        slot.active_decode = active_decode;
        slot.active_prefill = active_prefill;
        slot.pending = pending;
        if !in_narrow {
            state.owned_cache.0 = state.owned_cache.0.saturating_add(delta.0);
            state.owned_cache.1 = state.owned_cache.1.saturating_add(delta.1);
            state.owned_cache.2 = state.owned_cache.2.saturating_add(delta.2);
        }
        let prev_active_total = state.total.active_requests;
        let prev_decode_total = state.total.active_decode_lanes;
        let prev_prefill_total = state.total.active_prefill_lanes;
        apply_scheduler_stats_delta(&mut state.total, old_stats, stats);
        state.total.active_requests = prev_active_total
            .wrapping_sub(old_active)
            .wrapping_add(active);
        state.total.active_decode_lanes = prev_decode_total
            .wrapping_sub(old_active_decode)
            .wrapping_add(active_decode);
        state.total.active_prefill_lanes = prev_prefill_total
            .wrapping_sub(old_active_prefill)
            .wrapping_add(active_prefill);
        state.total.cache_lookups = state.owned_cache.0;
        state.total.cache_hits = state.owned_cache.1;
        state.total.reused_tokens = state.owned_cache.2;
        state.total_pending = state
            .total_pending
            .wrapping_sub(old_pending)
            .wrapping_add(pending);
        // Keep `state` locked across gauge publication so concurrent rank updates cannot
        // interleave torn or reordered fleet-total writes (callers may still sample rank-local
        // `stats` in arbitrary order before acquiring the lock).
        self.metrics.scheduler(state.total);
        self.metrics
            .pending
            .store(state.total_pending as u64, Ordering::Relaxed);
    }

    pub fn clear_pending(&self, rank: usize) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(slot) = state.ranks.get_mut(rank) else {
            return;
        };
        let old_pending = std::mem::take(&mut slot.pending);
        if old_pending == 0 {
            return;
        }
        state.total_pending = state.total_pending.wrapping_sub(old_pending);
        self.metrics
            .pending
            .store(state.total_pending as u64, Ordering::Relaxed);
    }
}

/// Validates every rank manifest for multi-rank DP-EP serving, including cross-rank graph
/// catalog parity, tuning-graph schema and reference-order parity, independent per-rank
/// local host prefix-cache offload bindings, and rejection of unsupported features
/// (remote prefix-cache pools, sharded offload, host-hashed Engram tables, persistent workers).
fn validate_dp_ep_rank_manifests(
    config: &ModelConfig,
    manifests: &[ExecutionManifest],
) -> Result<DpEpCatalog> {
    let any_offload = manifests.iter().any(|m| m.offload.is_some());
    let shared_dp_ep_offload = manifests
        .first()
        .and_then(|m| m.offload.as_ref())
        .is_some_and(|b| b.is_data_parallel_shared());
    for (rank, manifest) in manifests.iter().enumerate() {
        crate::model::catalog::validate(config, manifest)
            .map_err(|err| Error::from(format!("DP-EP rank {rank} catalog validation failed: {err}")))?;
        if manifest.offload.is_some() != any_offload {
            return Err(
                "host prefix offload must be configured uniformly across all DP-EP ranks".into(),
            );
        }
        if let Some(binding) = manifest.offload.as_ref() {
            if binding.has_pool() {
                return Err(
                    "remote prefix-cache pools are not supported with multi-rank DP-EP serving"
                        .into(),
                );
            }
            if binding.sharded() {
                return Err(
                    "sharded multi-host prefix offload is not supported with multi-rank DP-EP serving"
                        .into(),
                );
            }
            if shared_dp_ep_offload {
                if !binding.is_data_parallel_shared() {
                    return Err(
                        "host prefix offload must be uniformly shared across all DP-EP ranks"
                            .into(),
                    );
                }
                if binding.geometry_ranks().is_some_and(|n| n != manifests.len()) {
                    return Err(format!(
                        "shared DP-EP host prefix offload must cover all {} ranks",
                        manifests.len()
                    )
                    .into());
                }
                if let Some(first) = manifests[0].offload.as_ref()
                    && !binding.shares(first)
                {
                    return Err(
                        "shared DP-EP host prefix offload ranks must share one prepared store"
                            .into(),
                    );
                }
            } else {
                if binding.is_data_parallel_shared() {
                    return Err(
                        "host prefix offload must be uniformly shared across all DP-EP ranks"
                            .into(),
                    );
                }
                if binding.geometry_ranks().is_some_and(|n| n != 1) {
                    return Err(
                        "DP-EP host prefix offload requires one independent single-rank store per rank or one shared DP-EP store"
                            .into(),
                    );
                }
                for earlier in &manifests[..rank] {
                    if let Some(other) = earlier.offload.as_ref()
                        && binding.shares(other)
                    {
                        return Err(
                            "DP-EP ranks must own independent host prefix offload stores or a shared DP-EP store"
                                .into(),
                        );
                    }
                }
            }
        }
        if !manifest.persistent_workers.is_empty() {
            return Err(
                "persistent workers are not supported with multi-rank DP-EP serving".into(),
            );
        }
        if manifest.engram.as_ref().is_some_and(|binding| {
            binding
                .shared
                .index
                .tables
                .iter()
                .any(|table| table.request.is_none())
        }) {
            return Err(
                "host-hashed Engram tables are not supported with multi-rank DP-EP serving".into(),
            );
        }
    }
    let catalog = DpEpCatalog::from_manifest(&manifests[0], config.parallelism)?;
    let rank0_tuning_refs = manifests[0].referenced_tuning_graphs();
    for (rank, manifest) in manifests.iter().enumerate().skip(1) {
        let peer_catalog = DpEpCatalog::from_manifest(manifest, config.parallelism)
            .map_err(|err| Error::from(format!("DP-EP rank {rank} catalog build failed: {err}")))?;
        if peer_catalog.graphs != catalog.graphs
            || peer_catalog.split_ladders != catalog.split_ladders
            || !manifests[0]
                .graphs
                .iter()
                .zip(&manifest.graphs)
                .all(|(a, b)| a.name == b.name)
        {
            return Err(Error::from(format!(
                "DP-EP rank {rank} graph catalog differs from rank 0"
            )));
        }
        let tuning_schema_matches = manifests[0].tuning_graphs.len() == manifest.tuning_graphs.len()
            && manifests[0]
                .tuning_graphs
                .iter()
                .zip(&manifest.tuning_graphs)
                .all(|(a, b)| {
                    a.name == b.name && a.outputs == b.outputs && a.status_buffer == b.status_buffer
                });
        if !tuning_schema_matches || manifest.referenced_tuning_graphs() != rank0_tuning_refs {
            return Err(Error::from(format!(
                "DP-EP rank {rank} tuning graphs differ from rank 0"
            )));
        }
        if !manifests[0]
            .graphs
            .iter()
            .zip(&manifest.graphs)
            .all(|(a, b)| a.tuned_bindings == b.tuned_bindings)
        {
            return Err(Error::from(format!(
                "DP-EP rank {rank} tuning graph bindings differ from rank 0"
            )));
        }
    }
    Ok(catalog)
}

struct DualIngressInner {
    closed: bool,
    queued_items: usize,
    next_narrow_request_id: u64,
    queue: VecDeque<Vec<Incoming>>,
    narrow_batches: Vec<VecDeque<Incoming>>,
    wide_queues: Vec<VecDeque<Incoming>>,
}

/// Bounded, closable fleet ingress gate for dual-catalog DP-EP deployments.
///
/// Request groups enqueue atomically into one FIFO queue; wave-boundary barrier leaders
/// inspect queue depth and image-conditioning requirements against
/// `dp_ep_narrow_max_fleet_concurrency`, either replicating each request across all `W` ranks
/// (real HTTP `Incoming` on its deterministic [`DpRouter`] owner, silent shadow replicas on
/// peer ranks) or draining directly into per-rank Wide queues on `Narrow -> Wide` handoff
/// while keeping multi-item groups co-located on one rank.
pub(super) struct DualModeIngress {
    router: Arc<DpRouter>,
    world_size: usize,
    max_queue: usize,
    /// Mirror of `inner.queue.len()` updated under `self.inner` so steady-Wide ranks skip
    /// acquiring `self.inner` when no new requests are queued.
    pending_queue_len: CachePadded<AtomicUsize>,
    /// Per-rank mirror of `inner.wide_queues[rank].len()` updated under `self.inner`.
    wide_queue_lens: Vec<CachePadded<AtomicUsize>>,
    inner: Mutex<DualIngressInner>,
}

impl DualModeIngress {
    pub(super) fn new(router: Arc<DpRouter>, world_size: usize, max_queue: usize) -> Self {
        Self {
            router,
            world_size,
            max_queue: max_queue.max(1),
            pending_queue_len: CachePadded::new(AtomicUsize::new(0)),
            wide_queue_lens: (0..world_size)
                .map(|_| CachePadded::new(AtomicUsize::new(0)))
                .collect(),
            inner: Mutex::new(DualIngressInner {
                closed: false,
                queued_items: 0,
                next_narrow_request_id: 1,
                queue: VecDeque::new(),
                narrow_batches: (0..world_size).map(|_| VecDeque::new()).collect(),
                wide_queues: (0..world_size).map(|_| VecDeque::new()).collect(),
            }),
        }
    }

    #[inline]
    fn publish_queue_len(&self, inner: &DualIngressInner) {
        self.pending_queue_len
            .store(inner.queue.len(), Ordering::Release);
    }

    #[inline]
    fn publish_wide_len(&self, inner: &DualIngressInner, rank: usize) {
        self.wide_queue_lens[rank].store(inner.wide_queues[rank].len(), Ordering::Release);
    }

    #[inline]
    fn publish_all_wide_lens(&self, inner: &DualIngressInner) {
        self.publish_queue_len(inner);
        for rank in 0..self.world_size {
            self.publish_wide_len(inner, rank);
        }
    }

    pub(super) fn try_enqueue(&self, items: Vec<Incoming>) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.closed {
            return Err(Error::admission(
                crate::AdmissionError::Unavailable,
                "native model worker disconnected",
            ));
        }
        Self::purge_cancelled(&mut inner);
        if inner.queued_items.saturating_add(items.len()) > self.max_queue {
            self.publish_queue_len(&inner);
            return Err(Error::admission(
                crate::AdmissionError::Capacity,
                "native request queue is full",
            ));
        }
        inner.queued_items += items.len();
        inner.queue.push_back(items);
        self.publish_queue_len(&inner);
        Ok(())
    }

    fn purge_cancelled(inner: &mut DualIngressInner) {
        let mut remaining = 0usize;
        inner.queue.retain_mut(|group| {
            group.retain(|incoming| {
                let cancelled = incoming.cancelled.load(Ordering::Acquire);
                if cancelled {
                    incoming.record_cancelled();
                }
                !cancelled
            });
            remaining += group.len();
            !group.is_empty()
        });
        inner.queued_items = remaining;
    }

    fn has_image_conditioned(inner: &DualIngressInner) -> bool {
        inner
            .queue
            .iter()
            .flatten()
            .any(|inc| !inc.prompt.conditioned_inputs.is_empty())
    }

    fn assign_wide_group_owner(&self, group: &mut [Incoming]) -> usize {
        if group.len() == 1 {
            let (owner, guard) = self.router.route(&group[0].prompt.tokens);
            group[0]._rank_load = Some(guard);
            owner
        } else {
            let (owner, guards) = self.router.route_group(&group[0].prompt.tokens, group.len());
            for (incoming, guard) in group.iter_mut().zip(guards) {
                incoming._rank_load = Some(guard);
            }
            owner
        }
    }

    fn assign_narrow_group_owner(&self, group: &mut [Incoming]) -> usize {
        if group.len() == 1 {
            let (owner, guard) = self.router.route_narrow(&group[0].prompt.tokens);
            group[0]._rank_load = Some(guard);
            owner
        } else {
            let (owner, guards) = self
                .router
                .route_group_narrow(&group[0].prompt.tokens, group.len());
            for (incoming, guard) in group.iter_mut().zip(guards) {
                incoming._rank_load = Some(guard);
            }
            owner
        }
    }

    fn enqueue_wide_among(&self, candidate_ranks: &[usize], mut incoming: Incoming) {
        // Release the tentative Narrow load guard before reserving the warm Wide target rank.
        incoming._rank_load = None;
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.closed {
            drop(inner);
            incoming.fail(Error::admission(
                crate::AdmissionError::Unavailable,
                "native model worker disconnected",
            ));
            return;
        }
        let (target, guard) = self
            .router
            .reserve_among(candidate_ranks, &incoming.prompt.tokens);
        incoming._rank_load = Some(guard);
        inner.wide_queues[target].push_back(incoming);
        self.publish_wide_len(&inner, target);
    }

    fn requeue_wide_from_narrow(&self, mut items: Vec<Incoming>) {
        if items.is_empty() {
            return;
        }
        for incoming in &mut items {
            incoming._rank_load = None;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.closed {
            drop(inner);
            let err = Error::admission(
                crate::AdmissionError::Unavailable,
                "native model worker disconnected",
            );
            for incoming in items {
                incoming.fail(err.clone());
            }
            return;
        }
        for mut incoming in items {
            let (owner, guard) = self.router.route(&incoming.prompt.tokens);
            incoming._rank_load = Some(guard);
            inner.wide_queues[owner].push_back(incoming);
            self.publish_wide_len(&inner, owner);
        }
    }

    fn record_wide_owner_prefixes(&self, rank: usize, worker: &Worker<'_>) {
        for active in worker.active.iter().flatten() {
            if !active.incoming.shadow_replica {
                self.router
                    .record_rank_prefix(rank, &active.incoming.prompt.tokens);
            }
        }
        for (incoming, _) in &worker.parked {
            if !incoming.shadow_replica {
                self.router.record_rank_prefix(rank, &incoming.prompt.tokens);
            }
        }
        for incoming in &worker.pending {
            if !incoming.shadow_replica {
                self.router.record_rank_prefix(rank, &incoming.prompt.tokens);
            }
        }
    }

    fn record_replicated_prefix(&self, tokens: &[u32]) {
        self.router.record_replicated_prefix(tokens);
    }

    fn route_queue_to_wide(&self, inner: &mut DualIngressInner) {
        Self::purge_cancelled(inner);
        while let Some(mut group) = inner.queue.pop_front() {
            let owner = self.assign_wide_group_owner(&mut group);
            inner.wide_queues[owner].extend(group);
            self.publish_wide_len(inner, owner);
        }
        inner.queued_items = 0;
        self.publish_queue_len(inner);
    }

    fn decide_narrow_leader(
        &self,
        narrow_lanes: usize,
        surviving: NarrowSurvivingCounts,
        cancels: NarrowCancelMasks,
        pressure_action: Option<NarrowPressureAction>,
        retry_deferred: bool,
        rank0_step: NarrowStep,
    ) -> NarrowCycleDecision {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::purge_cancelled(&mut inner);
        self.publish_queue_len(&inner);
        let queued = inner.queued_items;
        let has_wide_only = Self::has_image_conditioned(&inner);
        if has_wide_only
            || surviving.heavy_prefill_burst
            || surviving.total().saturating_add(queued) > narrow_lanes
        {
            self.route_queue_to_wide(&mut inner);
            return NarrowCycleDecision::TransitionToWide { cancels };
        }
        if cancels.any() {
            return NarrowCycleDecision::Step {
                cancels,
                step: NarrowStep::Idle,
            };
        }
        if let Some(action) = pressure_action {
            return NarrowCycleDecision::RelievePressure { action };
        }
        if retry_deferred && (surviving.parked > 0 || surviving.pending > 0) {
            return NarrowCycleDecision::RetryDeferred {
                cancels: NarrowCancelMasks::default(),
            };
        }
        if queued > 0 && surviving.total() < narrow_lanes {
            let mut budget = queued.min(narrow_lanes - surviving.total());
            let mut taken = 0usize;
            while budget > 0 {
                let Some(mut group) = inner.queue.pop_front() else {
                    break;
                };
                if group.len() > budget {
                    let remainder = group.split_off(budget);
                    inner.queue.push_front(remainder);
                }
                // Reserve tentative Narrow owner load without recording fleet-wide residency in
                // `DpRouter` until Narrow checkpoints actually publish; aborted/escalated Narrow
                // admissions or dropped shadow replicas must not poison Wide prefix affinity.
                let owner = self.assign_narrow_group_owner(&mut group);
                let count = group.len();
                for mut incoming in group {
                    let request_id = inner.next_narrow_request_id;
                    inner.next_narrow_request_id = request_id.wrapping_add(1).max(1);
                    incoming.narrow_request_id = request_id;
                    for r in 0..self.world_size {
                        if r != owner {
                            inner.narrow_batches[r].push_back(incoming.clone_shadow_replica());
                        }
                    }
                    inner.narrow_batches[owner].push_back(incoming);
                }
                inner.queued_items = inner.queued_items.saturating_sub(count);
                budget -= count;
                taken += count;
            }
            self.publish_queue_len(&inner);
            return NarrowCycleDecision::Admit {
                cancels: NarrowCancelMasks::default(),
                count: taken,
            };
        }
        NarrowCycleDecision::Step {
            cancels: NarrowCancelMasks::default(),
            step: rank0_step,
        }
    }

    fn take_narrow_batch(&self, rank: usize, count: usize) -> Vec<Incoming> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let batch = &mut inner.narrow_batches[rank];
        let n = count.min(batch.len());
        batch.drain(..n).collect()
    }

    fn drain_wide_for_rank(&self, rank: usize, coordinator: &DpEpCoordinator) -> Vec<Incoming> {
        if self.wide_queue_lens[rank].load(Ordering::Acquire) == 0
            && (self.pending_queue_len.load(Ordering::Acquire) == 0
                || coordinator.mode() != ExecutionMode::Wide)
        {
            return Vec::new();
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if coordinator.mode() == ExecutionMode::Wide {
            self.route_queue_to_wide(&mut inner);
        }
        let drained = inner.wide_queues[rank].drain(..).collect();
        self.publish_wide_len(&inner, rank);
        drained
    }

    fn can_reenter_narrow(&self, narrow_lanes: usize) -> bool {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::purge_cancelled(&mut inner);
        self.publish_queue_len(&inner);
        inner.wide_queues.iter().all(VecDeque::is_empty)
            && !Self::has_image_conditioned(&inner)
            && inner.queued_items <= narrow_lanes
    }

    pub(super) fn close_and_fail_all(&self, error: &Error) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.closed = true;
        inner.queued_items = 0;
        for group in inner.queue.drain(..) {
            for incoming in group {
                incoming.fail(error.clone());
            }
        }
        for q in &mut inner.narrow_batches {
            for incoming in q.drain(..) {
                incoming.fail(error.clone());
            }
        }
        for q in &mut inner.wide_queues {
            for incoming in q.drain(..) {
                incoming.fail(error.clone());
            }
        }
        self.publish_all_wide_lens(&inner);
    }
}

fn build_scheduler_for_graphs(
    config: &ModelConfig,
    manifest: &ExecutionManifest,
    scheduler_graphs: &[crate::execution::GraphDescriptor],
    narrow: bool,
    policy: PolicyConfig,
    max_snapshot_restore_batch: Option<usize>,
    skip_snapshot_aliases: bool,
) -> Result<RequestScheduler> {
    configure_scheduler_for_graphs_with_options(
        config,
        manifest,
        scheduler_graphs,
        narrow,
        policy,
        max_snapshot_restore_batch,
        skip_snapshot_aliases,
    )
}

/// Configures a per-rank [`RequestScheduler`] containing strictly wide (`!is_narrow()`)
/// graphs from `config` and `manifest`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn configure_rank_scheduler(
    config: &ModelConfig,
    manifest: &ExecutionManifest,
    policy: PolicyConfig,
) -> Result<RequestScheduler> {
    configure_scheduler(config, manifest, policy)
}

/// Configures isolated wide and narrow scheduler catalogs sharing one KV pool.
///
/// On pure DP-EP manifests (`dp_ep_narrow_max_fleet_concurrency == 0` or no `narrow-*` graphs), returns
/// the wide scheduler and `None`. On dual-catalog manifests, returns the narrow scheduler
/// active at startup alongside the inactive wide [`SchedulerCatalog`] for mode switches.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn configure_dual_rank_scheduler(
    config: &ModelConfig,
    manifest: &ExecutionManifest,
    policy: PolicyConfig,
) -> Result<(RequestScheduler, Option<(ExecutionMode, SchedulerCatalog)>)> {
    configure_dual_rank_scheduler_with_overflow(config, manifest, policy, None, false)
}

pub(super) fn configure_dual_rank_scheduler_with_overflow(
    config: &ModelConfig,
    manifest: &ExecutionManifest,
    policy: PolicyConfig,
    max_snapshot_restore_batch: Option<usize>,
    skip_snapshot_aliases: bool,
) -> Result<(RequestScheduler, Option<(ExecutionMode, SchedulerCatalog)>)> {
    let wide_graphs: Vec<_> = manifest
        .graphs
        .iter()
        .filter(|graph| !graph.is_narrow())
        .cloned()
        .collect();
    let wide_scheduler = build_scheduler_for_graphs(
        config,
        manifest,
        &wide_graphs,
        false,
        policy,
        max_snapshot_restore_batch,
        skip_snapshot_aliases,
    )?;
    if config.parallelism.dp_ep_narrow_max_fleet_concurrency() == 0
        || !manifest.graphs.iter().any(|g| g.is_narrow())
    {
        return Ok((wide_scheduler, None));
    }
    let narrow_graphs: Vec<_> = manifest
        .graphs
        .iter()
        .filter(|g| {
            g.is_narrow()
                || matches!(
                    g.kind,
                    GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot
                )
        })
        .cloned()
        .collect();
    let narrow_scheduler = build_scheduler_for_graphs(
        config,
        manifest,
        &narrow_graphs,
        true,
        policy,
        max_snapshot_restore_batch,
        skip_snapshot_aliases,
    )?;
    Ok((
        narrow_scheduler,
        Some((ExecutionMode::Narrow, wide_scheduler.into_catalog())),
    ))
}

fn sync_scheduler_mode(worker: &mut Worker<'_>, target: ExecutionMode) -> Result<()> {
    if let Some((active_mode, inactive_catalog)) = worker.dual_catalog.as_mut() {
        if *active_mode != target {
            worker.scheduler.swap_catalog(inactive_catalog)?;
            *active_mode = target;
            worker.split_depth.clear_hetero_prestage();
        }
        worker
            .scheduler
            .set_coordinated_preemption(target == ExecutionMode::Narrow)?;
    }
    Ok(())
}

/// Drains every pending rank-local `Snapshot` capture before calling `worker.publish_narrow()`
/// once so slots that complete or park on the same step append to `worker.parked` in ascending
/// slot order on every rank regardless of rank-local snapshot retention differences.
fn drain_narrow_local_snapshots_and_publish<B: RankBackend>(
    rank: usize,
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    dual: &DualModeIngress,
) -> Result<bool> {
    let mut drained_snapshot = false;
    while let Some(snap_plan) = worker.scheduler.plan_rank_local_snapshot() {
        let graph_index = crate::model::catalog::select_shape_with_drafts(
            worker.config,
            backend.manifest(),
            snap_plan.kind,
            snap_plan.batch_capacity,
            snap_plan.token_capacity,
            snap_plan.prefill_capacity(),
            snap_plan.packed_token_capacity,
            snap_plan.draft_tokens,
            crate::execution::SamplingMode::General,
        )?;
        execute_active_single_phase_with_metrics(
            worker,
            backend,
            coordinator,
            graph_index,
            &snap_plan,
            rank == 0,
        )?;
        if rank == 0 {
            record_narrow_snapshot_prefixes(worker, &snap_plan, dual);
        }
        drained_snapshot = true;
    }
    let published = worker.publish_narrow()?;
    Ok(drained_snapshot || published)
}

fn record_narrow_snapshot_prefixes(
    worker: &Worker<'_>,
    plan: &ScheduledPlan,
    dual: &DualModeIngress,
) {
    if plan.kind != GraphKind::Snapshot {
        return;
    }
    for lane in &plan.lanes {
        if let Ok(live) = worker.scheduler.request(lane.request) {
            let tokens = live.tokens();
            let consumed = (live.consumed_tokens as usize).min(tokens.len());
            if consumed > 0 {
                dual.record_replicated_prefix(&tokens[..consumed]);
            }
        }
    }
}

/// Completes a unanimous Narrow -> Wide escalation triggered during Narrow admission when
/// at least one rank holds a Wide-warmed checkpoint that Narrow consensus would discard.
#[allow(clippy::too_many_arguments)]
fn finish_narrow_escalation_to_wide(
    rank: usize,
    worker: &mut Worker<'_>,
    dual: &DualModeIngress,
    coordinator: &DpEpCoordinator,
    fleet_metrics: &DpEpFleetMetrics,
    deepest_ranks: &[usize],
    escalated: Incoming,
    remaining_batch: Vec<Incoming>,
    prefill_wait_waves: &mut usize,
    decode_wait_waves: &mut usize,
    narrow_want_retry_deferred: &mut bool,
) -> Result<()> {
    if !escalated.shadow_replica {
        dual.enqueue_wide_among(deepest_ranks, escalated);
    }
    let mut owned_remaining = Vec::new();
    for inc in worker.pending.drain(..) {
        if !inc.shadow_replica {
            owned_remaining.push(inc);
        }
    }
    for inc in remaining_batch {
        if !inc.shadow_replica {
            owned_remaining.push(inc);
        }
    }
    dual.requeue_wide_from_narrow(owned_remaining);

    let local_handoff: Result<()> = (|| {
        worker.drop_shadow_replica_slots()?;
        dual.record_wide_owner_prefixes(rank, worker);
        fleet_metrics.update_worker(rank, worker, true);
        sync_scheduler_mode(worker, ExecutionMode::Wide)?;
        let _ = worker.publish()?;
        Ok(())
    })();
    coordinator.agree_narrow_to_wide(rank, local_handoff)?;

    *prefill_wait_waves = 0;
    *decode_wait_waves = 0;
    *narrow_want_retry_deferred = true;
    let wide_items = dual.drain_wide_for_rank(rank, coordinator);
    if !wide_items.is_empty() {
        worker.enqueue(wide_items);
    }
    fleet_metrics.update_worker(rank, worker, false);
    Ok(())
}

/// Builds a DP-EP rank worker with a detached admin command receiver and default awake sleep
/// state. DP-EP runtimes run `run_dp_ep_rank` rather than `Worker::run`, and `ModelRuntime`
/// rejects sleep, wake, and cache-reset admin calls with `AdmissionError::Feature` for DP-EP.
fn new_dp_ep_worker<'a>(
    config: &'a ModelConfig,
    frontend: &'a crate::frontend::Frontend,
    stop: &'a AtomicBool,
    metrics: &'a super::super::metrics::Metrics,
    scheduler: RequestScheduler,
    receiver: mpsc::Receiver<Vec<Incoming>>,
    queue_capacity: usize,
) -> Worker<'a> {
    let (_admin_tx, admin_rx) = mpsc::sync_channel(1);
    Worker::new(
        config,
        frontend,
        stop,
        metrics,
        scheduler,
        receiver,
        admin_rx,
        Arc::new(Mutex::new(None)),
        Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
        queue_capacity,
    )
}

fn disabled_dp_ep_admin_tx() -> mpsc::SyncSender<super::AdminCommand> {
    let (admin_tx, _admin_rx) = mpsc::sync_channel(1);
    admin_tx
}

/// Launches `world_size` independent per-rank worker threads sharing one [`DpEpCoordinator`].
///
/// # Safety
/// Every rank manifest's prepared CUDA resources must remain exclusively owned and
/// retained until [`ModelRuntime::close`] confirms all rank streams have drained.
pub(super) unsafe fn start_dp_ep_runtime(
    rank0_manifest: ExecutionManifest,
    config: ModelConfig,
    queue_capacity: usize,
    event_capacity: usize,
    frontend: Arc<crate::frontend::Frontend>,
    peers: Option<RankPeers>,
    policy: PolicyConfig,
) -> std::result::Result<ModelRuntime, crate::server::StartFailure> {
    let world_size = config.parallelism.world_size();
    let engram_stats = collect_engram_stats(&rank0_manifest, peers.as_ref());
    let async_transfer_health = collect_async_transfer_health(&rank0_manifest, peers.as_ref());
    let peer_manifests = match peers {
        Some(RankPeers::Threads(manifests)) if 1 + manifests.len() == world_size => manifests,
        Some(RankPeers::Processes(_)) => {
            return Err("in-process DP-EP serving requires all ranks in one process".into());
        }
        _ => {
            return Err(Error::from(format!(
                "DP-EP core declares {world_size} ranks but received mismatched rank manifests"
            ))
            .into());
        }
    };
    let mut manifests = Vec::with_capacity(world_size);
    manifests.push(rank0_manifest);
    manifests.extend(peer_manifests);
    let catalog = validate_dp_ep_rank_manifests(&config, &manifests)?;
    let fleet_slots = config
        .limits
        .max_active
        .checked_mul(world_size)
        .ok_or("DP-EP fleet active slot capacity overflow")?;
    let dual_catalog = catalog.is_dual_catalog();
    let wide_decode_buckets = catalog.wide_decode_batch_capacities();
    let coordinator = Arc::new(DpEpCoordinator::new(catalog));
    let router = Arc::new(DpRouter::with_batch_capacities(
        world_size,
        config.limits.max_active,
        wide_decode_buckets,
    ));
    let dual_queue_cap = queue_capacity.saturating_add(fleet_slots);
    let dual_ingress =
        dual_catalog.then(|| Arc::new(DualModeIngress::new(router.clone(), world_size, dual_queue_cap)));
    let fleet_pages = config
        .limits
        .pages
        .checked_mul(world_size as u32)
        .ok_or("DP-EP fleet KV page capacity overflow")?;
    let ingress_capacity = super::super::http_ingress_capacity(
        queue_capacity,
        config.limits.max_active,
        config.parallelism,
    )?;
    let capacity = Arc::new(tokio::sync::Semaphore::new(ingress_capacity));
    let mut metrics = super::super::metrics::Metrics::with_request_capacity(
        fleet_pages,
        config.contract.cache.page_tokens,
        config.decode_weight_bytes,
        config.completion_token_capacity,
        config.limits.request_capacity(),
    );
    metrics.engram = engram_stats;
    metrics.async_transfer_health = async_transfer_health;
    let metrics = Arc::new(metrics);
    metrics.scheduler_trace.configure(&manifests[0].graphs);
    let shared_host_store = manifests
        .first()
        .and_then(|m| m.offload.as_ref())
        .is_some_and(|b| b.is_data_parallel_shared());
    let fleet_metrics = Arc::new(DpEpFleetMetrics::new_with_shared_store(
        metrics.clone(),
        world_size,
        shared_host_store,
    ));
    let shared_offload = shared_host_store.then(|| Arc::new(DpEpSharedOffloadInit::new(world_size)));

    let config = Arc::new(config);
    let stop = Arc::new(AtomicBool::new(false));
    let healthy = Arc::new(AtomicBool::new(false));
    let finished = Arc::new((Mutex::new(false), Condvar::new()));
    let finished_ranks = Arc::new(std::sync::atomic::AtomicUsize::new(0));

    let channel_cap = queue_capacity.saturating_add(config.limits.max_active);
    let (ready_tx, ready_rx) = mpsc::channel::<(usize, Result<()>)>();
    let input_store = manifests
        .first()
        .and_then(|m| m.offload.as_ref())
        .and_then(|b| b.inputs());
    let mut senders = Vec::with_capacity(world_size);
    let mut rank_inputs = Vec::with_capacity(world_size);
    for manifest in manifests {
        let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(channel_cap);
        senders.push(tx);
        rank_inputs.push((manifest, rx, ready_tx.clone()));
    }
    drop(ready_tx);

    let available_host_bytes = available_host_memory_bytes();
    let split_chain = Arc::new(DpEpSplitChain::new(world_size));
    let threads = spawn_rank_threads(rank_inputs, &stop, &coordinator, |rank, (manifest, rx, ready_tx)| {
        let r_config = config.clone();
        let r_frontend = frontend.clone();
        let r_stop = stop.clone();
        let r_health = healthy.clone();
        let r_metrics = metrics.clone();
        let r_fleet = fleet_metrics.clone();
        let r_coord = coordinator.clone();
        let r_chain = split_chain.clone();
        let r_dual = dual_ingress.clone();
        let r_input_store = input_store.clone();
        let r_shared_offload = shared_offload.clone();
        let r_finished = finished.clone();
        let r_finished_ranks = finished_ranks.clone();

        thread::Builder::new()
            .name(format!("flare-dpep-r{rank}"))
            .spawn(move || {
                let shutdown = run_dp_ep_rank_thread(
                    rank,
                    manifest,
                    &r_config,
                    available_host_bytes,
                    &r_frontend,
                    r_input_store,
                    r_shared_offload.as_deref(),
                    &r_stop,
                    &r_health,
                    &r_metrics,
                    &r_fleet,
                    &r_coord,
                    &r_chain,
                    r_dual.as_deref(),
                    rx,
                    queue_capacity,
                    policy,
                    ready_tx,
                );
                r_health.store(false, Ordering::Release);
                if r_finished_ranks.fetch_add(1, Ordering::AcqRel) + 1 == world_size {
                    *r_finished.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
                    r_finished.1.notify_all();
                }
                shutdown
            })
    })?;

    let threads = collect_startup_readiness(world_size, ready_rx, &stop, &coordinator, threads)?;
    // `healthy` was published inside the final readiness `startup_barrier_with_release`
    // before any rank entered `run_dp_ep_rank`; do not overwrite a post-ready exit here.
    Ok(ModelRuntime {
        ingress: RuntimeIngress::DpEp {
            senders,
            router,
            coordinator,
            dual_ingress,
        },
        stop,
        healthy,
        config,
        event_capacity,
        input_store,
        admin_tx: disabled_dp_ep_admin_tx(),
        sleep_controller: Arc::new(Mutex::new(None)),
        sleep_state: Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
        sleep_transitioning: Arc::new(AtomicBool::new(false)),
        capacity,
        threads: Mutex::new(threads),
        shutdown: Mutex::new(None),
        finished,
        metrics,
    })
}

fn abort_and_join_startup(
    stop: &AtomicBool,
    coordinator: &DpEpCoordinator,
    threads: Vec<JoinHandle<Shutdown>>,
    error: Error,
) -> crate::server::StartFailure {
    stop.store(true, Ordering::Release);
    coordinator.abort(error.clone());
    let mut all_drained = true;
    let mut first_err = Some(error);
    for handle in threads {
        let s = handle.join().unwrap_or_else(|_| Shutdown {
            drained: false,
            error: Some(Error::execution(
                ExecutionError::Worker,
                "DP-EP rank thread panicked before readiness",
            )),
        });
        all_drained &= s.drained;
        if first_err.is_none() {
            first_err = s.error;
        }
    }
    crate::server::StartFailure {
        message: first_err.unwrap_or_else(|| "DP-EP startup failed".into()),
        drained: all_drained,
    }
}

fn spawn_rank_threads<T, F>(
    items: Vec<T>,
    stop: &AtomicBool,
    coordinator: &DpEpCoordinator,
    mut spawn_one: F,
) -> std::result::Result<Vec<JoinHandle<Shutdown>>, crate::server::StartFailure>
where
    F: FnMut(usize, T) -> std::io::Result<JoinHandle<Shutdown>>,
{
    let mut threads = Vec::with_capacity(items.len());
    for (rank, item) in items.into_iter().enumerate() {
        match spawn_one(rank, item) {
            Ok(handle) => threads.push(handle),
            Err(error) => {
                let err = Error::Execution(ExecutionError::Worker(crate::Failure::caused_by(
                    format!("cannot start DP-EP rank {rank} thread: {error}"),
                    error,
                )));
                return Err(abort_and_join_startup(stop, coordinator, threads, err));
            }
        }
    }
    Ok(threads)
}

/// Minimal startup seam allowing production [`GraphExecutor`] tuning/startup execution and
/// deterministic multi-thread CPU tests of peer-abort abandonment during startup tuning.
pub(super) trait StartupBackend {
    fn referenced_tuning_graphs(&self) -> Vec<usize>;
    fn run_tuning_graph(&mut self, index: usize) -> Result<()>;
    fn finish_startup(&mut self) -> Result<()>;
    fn outstanding(&self) -> usize;
    fn close(&mut self) -> Shutdown;
    fn abandon(&mut self, error: Error) -> Shutdown;
}

impl StartupBackend for GraphExecutor {
    fn referenced_tuning_graphs(&self) -> Vec<usize> {
        self.manifest().referenced_tuning_graphs()
    }

    fn run_tuning_graph(&mut self, index: usize) -> Result<()> {
        GraphExecutor::run_tuning_graph(self, index)
    }

    fn finish_startup(&mut self) -> Result<()> {
        GraphExecutor::finish_startup(self)
    }

    fn outstanding(&self) -> usize {
        GraphExecutor::outstanding(self)
    }

    fn close(&mut self) -> Shutdown {
        GraphExecutor::close(self)
    }

    fn abandon(&mut self, error: Error) -> Shutdown {
        GraphExecutor::abandon(self, error)
    }
}

/// Runs synchronized startup tuning graphs and startup finalization across DP-EP ranks.
/// Once any tuning graph barrier has released, peer or local failure abandons rather than
/// closing so potentially stranded collective GPU work retains its prepared allocations.
fn run_dp_ep_startup_tuning<S: StartupBackend>(
    rank: usize,
    executor: &mut S,
    coordinator: &DpEpCoordinator,
) -> std::result::Result<(), Shutdown> {
    let tuning_order = executor.referenced_tuning_graphs();
    let has_tuning = !tuning_order.is_empty();
    let abandon_on_tuning_abort = |executor: &mut S, err: Error| -> Shutdown {
        // Once the first tuning barrier has released (`startup_generation > 0`), at least
        // one peer may have entered a collective tuning graph, so every rank must abandon.
        let mut s = if (has_tuning && coordinator.startup_generation() > 0)
            || executor.outstanding() > 0
        {
            executor.abandon(err.clone())
        } else {
            executor.close()
        };
        s.error.get_or_insert(err);
        s
    };
    for graph_idx in tuning_order {
        if let Err(err) = coordinator.startup_barrier(rank) {
            return Err(abandon_on_tuning_abort(executor, err));
        }
        if let Err(err) = executor.run_tuning_graph(graph_idx) {
            coordinator.abort(err.clone());
            let mut s = executor.abandon(err.clone());
            s.error.get_or_insert(err);
            return Err(s);
        }
    }
    if let Err(err) = coordinator.startup_barrier(rank) {
        return Err(abandon_on_tuning_abort(executor, err));
    }
    if let Err(err) = executor.finish_startup() {
        coordinator.abort(err.clone());
        let mut s = if executor.outstanding() > 0 {
            executor.abandon(err.clone())
        } else {
            executor.close()
        };
        s.error.get_or_insert(err);
        return Err(s);
    }
    Ok(())
}

fn collect_startup_readiness(
    world_size: usize,
    ready_rx: mpsc::Receiver<(usize, Result<()>)>,
    stop: &AtomicBool,
    coordinator: &DpEpCoordinator,
    threads: Vec<JoinHandle<Shutdown>>,
) -> std::result::Result<Vec<JoinHandle<Shutdown>>, crate::server::StartFailure> {
    for _ in 0..world_size {
        match ready_rx.recv() {
            Ok((_, Ok(()))) => {}
            Ok((_, Err(error))) => {
                return Err(abort_and_join_startup(stop, coordinator, threads, error));
            }
            Err(_) => {
                let error = Error::execution(
                    ExecutionError::Worker,
                    "DP-EP rank exited before readiness",
                );
                return Err(abort_and_join_startup(stop, coordinator, threads, error));
            }
        }
    }
    Ok(threads)
}

/// Runs one DP-EP rank's full startup sequence (`create_backend`, synchronized startup
/// tuning, worker construction, and final readiness barrier) inside `catch_unwind`.
///
/// Any error or panic prior to passing the final readiness barrier aborts `coordinator`,
/// sends `(rank, Err(..))` on `ready_tx` so `collect_startup_readiness` unwinds immediately,
/// and properly abandons or closes `executor` based on whether collective tuning or device
/// work may remain stranded.
fn run_dp_ep_startup_phase<S, W, FCreate, FSetup>(
    rank: usize,
    coordinator: &DpEpCoordinator,
    healthy: &AtomicBool,
    ready_tx: &mpsc::Sender<(usize, Result<()>)>,
    create_backend: FCreate,
    setup_worker: FSetup,
) -> std::result::Result<(S, W), Shutdown>
where
    S: StartupBackend,
    FCreate: FnOnce() -> Result<S>,
    FSetup: FnOnce(&S) -> Result<W>,
{
    let mut executor: Option<S> = None;
    let mut has_tuning = false;
    let mut tuning_finished = false;
    let mut tuning_shutdown: Option<Shutdown> = None;

    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<W> {
        let exec = create_backend()?;
        has_tuning = !exec.referenced_tuning_graphs().is_empty();
        executor = Some(exec);
        if let Err(shutdown) =
            run_dp_ep_startup_tuning(rank, executor.as_mut().unwrap(), coordinator)
        {
            let err = shutdown
                .error
                .clone()
                .unwrap_or_else(|| "DP-EP startup tuning failed".into());
            tuning_shutdown = Some(shutdown);
            return Err(err);
        }
        tuning_finished = true;
        let worker = setup_worker(executor.as_ref().unwrap())?;
        coordinator.startup_barrier_with_release(rank, || {
            healthy.store(true, Ordering::Release);
        })?;
        Ok(worker)
    }));

    match outcome {
        Ok(Ok(worker)) => {
            let _ = ready_tx.send((rank, Ok(())));
            Ok((
                executor.expect("startup backend initialized before readiness"),
                worker,
            ))
        }
        Ok(Err(err)) => {
            coordinator.abort(err.clone());
            let _ = ready_tx.send((rank, Err(err.clone())));
            if let Some(mut shutdown) = tuning_shutdown {
                shutdown.error.get_or_insert(err);
                return Err(shutdown);
            }
            if let Some(mut exec) = executor.take() {
                let mut s = if exec.outstanding() > 0 {
                    exec.abandon(err.clone())
                } else {
                    exec.close()
                };
                s.error.get_or_insert(err);
                return Err(s);
            }
            Err(Shutdown {
                drained: true,
                error: Some(err),
            })
        }
        Err(_) => {
            let err = Error::execution(
                ExecutionError::Worker,
                format!("DP-EP rank {rank} panicked during startup"),
            );
            coordinator.abort(err.clone());
            let _ = ready_tx.send((rank, Err(err.clone())));
            if let Some(mut shutdown) = tuning_shutdown {
                shutdown.error.get_or_insert(err);
                return Err(shutdown);
            }
            if let Some(mut exec) = executor.take() {
                let may_have_stranded_tuning =
                    !tuning_finished && has_tuning && coordinator.startup_generation() > 0;
                let mut s = if may_have_stranded_tuning || exec.outstanding() > 0 {
                    exec.abandon(err.clone())
                } else {
                    exec.close()
                };
                s.error.get_or_insert(err);
                return Err(s);
            }
            Err(Shutdown {
                drained: true,
                error: Some(err),
            })
        }
    }
}

/// Coordinates startup initialization of one shared DP-EP host prefix store
/// once every rank thread has optionally allocated its host-snapshot overflow
/// chunks (`RowAddressResolver`).
struct DpEpSharedOffloadInit {
    resolvers: Mutex<Vec<Option<Arc<dyn crate::offload::RowAddressResolver>>>>,
    stores: Mutex<Vec<Option<flare_selene::offload::SharedDpEpRankStore>>>,
}

impl DpEpSharedOffloadInit {
    fn new(world_size: usize) -> Self {
        Self {
            resolvers: Mutex::new(vec![None; world_size]),
            stores: Mutex::new((0..world_size).map(|_| None).collect()),
        }
    }

    fn set_resolver(&self, rank: usize, resolver: Option<Arc<dyn crate::offload::RowAddressResolver>>) {
        let mut guard = self.resolvers.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = guard.get_mut(rank) {
            *slot = resolver;
        }
    }

    fn open_from_binding(
        &self,
        binding: crate::offload::Binding,
        metrics: &super::super::metrics::Metrics,
    ) -> Result<()> {
        let gate = binding.copy_gate();
        let Some((prepared, gpu_cubins)) = binding.take() else {
            return Err("shared DP-EP host prefix offload resources already taken".into());
        };
        if let Some(rank_geom) = prepared.geometry.first() {
            metrics.codec_placement(rank_geom.placement);
        }
        if let Some(warning) = prepared.intake_warning() {
            eprintln!("warning: {warning}");
        }
        let resolvers = self
            .resolvers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let handles = crate::offload::open_shared_dp_ep(prepared, gpu_cubins, gate, resolvers)?;
        let mut stores = self.stores.lock().unwrap_or_else(|e| e.into_inner());
        if stores.len() != handles.len() {
            return Err("shared DP-EP host store handle count mismatch".into());
        }
        for (slot, handle) in stores.iter_mut().zip(handles) {
            *slot = Some(handle);
        }
        Ok(())
    }

    fn take_rank_store(&self, rank: usize) -> Result<Box<dyn flare_selene::HostStore>> {
        self.stores
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_mut(rank)
            .and_then(Option::take)
            .map(|handle| Box::new(handle) as Box<dyn flare_selene::HostStore>)
            .ok_or_else(|| format!("shared DP-EP host prefix store handle missing for rank {rank}").into())
    }
}

impl Drop for DpEpSharedOffloadInit {
    fn drop(&mut self) {
        let mut stores = self.stores.lock().unwrap_or_else(|e| e.into_inner());
        for handle in stores.iter_mut().filter_map(Option::take) {
            let mut handle = handle;
            let _ = flare_selene::HostStore::close(&mut handle);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_dp_ep_rank_thread(
    rank: usize,
    mut manifest: ExecutionManifest,
    config: &ModelConfig,
    available_host_bytes: Option<u64>,
    frontend: &crate::frontend::Frontend,
    input_store: Option<flare_selene::input::InputStore>,
    shared_offload: Option<&DpEpSharedOffloadInit>,
    stop: &AtomicBool,
    healthy: &AtomicBool,
    metrics: &super::super::metrics::Metrics,
    fleet_metrics: &DpEpFleetMetrics,
    coordinator: &DpEpCoordinator,
    split_chain: &DpEpSplitChain,
    dual_ingress: Option<&DualModeIngress>,
    receiver: mpsc::Receiver<Vec<Incoming>>,
    queue_capacity: usize,
    policy: PolicyConfig,
    ready_tx: mpsc::Sender<(usize, Result<()>)>,
) -> Shutdown {
    let host_plan = HostSnapshotPlan::plan(config, &manifest, available_host_bytes);
    let copy_gate = manifest.offload.as_ref().and_then(|b| b.copy_gate());
    let peer_copy_graphs = manifest.peer_copy_graphs.clone();
    let offload_binding = manifest.offload.take();
    let has_offload = offload_binding.is_some();
    let opened_store: Mutex<Option<Box<dyn flare_selene::HostStore>>> = Mutex::new(None);
    let rank_config_slot: std::sync::OnceLock<ModelConfig> = std::sync::OnceLock::new();
    let (mut executor, mut worker) = match run_dp_ep_startup_phase(
        rank,
        coordinator,
        healthy,
        &ready_tx,
        || {
            // SAFETY: Caller retains every rank's prepared resources until ModelRuntime::close
            // confirms all rank streams have drained; this rank thread exclusively owns `executor`.
            let mut exec = unsafe { GraphExecutor::new_unstarted(manifest) }?;
            if let Some(plan) = host_plan.as_ref() {
                let enabled = exec.enable_host_snapshot_overflow(plan, has_offload)?;
                if !enabled {
                    eprintln!(
                        "warning: DP-EP rank {rank} host-DRAM state-snapshot overflow fell back to GPU VMM snapshots (insufficient pinned host memory)"
                    );
                }
                debug_assert_eq!(enabled, exec.host_snapshot_overflow_info().is_some());
            }
            if let Some(init) = shared_offload {
                init.set_resolver(rank, exec.host_snapshot_row_backing());
            }
            Ok(DpEpRankExecutor::new(
                exec,
                copy_gate.clone(),
                peer_copy_graphs,
            ))
        },
        |executor| {
            let overflow_info = executor.host_snapshot_overflow_info();
            let effective_config = rank_config_slot.get_or_init(|| {
                if let Some((usable_kv_pages, actual_host_rows, _)) = overflow_info {
                    let mut cfg = config.clone();
                    cfg.limits.pages = usable_kv_pages;
                    cfg.limits.snapshots = actual_host_rows;
                    cfg
                } else {
                    config.clone()
                }
            });
            let (scheduler, dual_catalog_state) = configure_dual_rank_scheduler_with_overflow(
                effective_config,
                executor.manifest(),
                policy,
                overflow_info.map(|(_, _, max_batch)| max_batch),
                overflow_info.is_some(),
            )?;
            if let (Some(plan), Some(_)) = (host_plan.as_ref(), overflow_info)
                && scheduler.snapshot_slot(SnapshotId(0)).0 != plan.execution_rows
            {
                return Err(Error::execution(
                    ExecutionError::State,
                    "host snapshot overflow execution row offset differs from scheduler",
                ));
            }
            let host_store = if let Some(init) = shared_offload {
                // Barrier 1: all ranks have published their optional host-snapshot RowAddressResolver.
                coordinator.startup_barrier_with_release(rank, || {})?;
                if rank == 0 {
                    let binding = offload_binding.ok_or_else(|| {
                        Error::from("shared DP-EP host prefix offload binding missing on rank 0")
                    })?;
                    init.open_from_binding(binding, metrics)?;
                }
                // Barrier 2: rank 0 opened the shared store and populated per-rank handles.
                coordinator.startup_barrier_with_release(rank, || {})?;
                Some(init.take_rank_store(rank)?)
            } else {
                offload_binding
                    .and_then(|binding| {
                        let gate = binding.copy_gate();
                        binding
                            .take()
                            .map(|(prepared, gpu_cubins)| (prepared, gpu_cubins, gate))
                    })
                    .map(|(prepared, gpu_cubins, gate)| {
                        if let Some(rank_geom) = prepared.geometry.first() {
                            metrics.codec_placement(rank_geom.placement);
                        }
                        if rank == 0
                            && let Some(warning) = prepared.intake_warning()
                        {
                            eprintln!("warning: {warning}");
                        }
                        let row_resolver = executor.host_snapshot_row_backing();
                        crate::offload::open_with_row_resolver(
                            prepared,
                            gpu_cubins,
                            gate,
                            row_resolver,
                        )
                    })
                    .transpose()?
            };
            *opened_store.lock().unwrap_or_else(|e| e.into_inner()) = host_store;
            let inputs = crate::model::Inputs::new(effective_config, executor.manifest())?;
            let mut worker = new_dp_ep_worker(
                effective_config,
                frontend,
                stop,
                metrics,
                scheduler,
                receiver,
                queue_capacity,
            );
            worker.inputs = Some(inputs);
            worker.split_catalog = SplitCatalog::from_manifest(executor.manifest());
            worker.dual_catalog = dual_catalog_state;
            if worker.config.contract.vision.enabled() {
                worker.image_preparation = Some(ImagePreparation::new(input_store));
            }
            worker.check_async_transfers()?;
            fleet_metrics.update_worker(rank, &worker, coordinator.mode() == ExecutionMode::Narrow);
            Ok(worker)
        },
    ) {
        Ok(ready) => ready,
        Err(mut shutdown) => {
            let store = opened_store.lock().unwrap_or_else(|e| e.into_inner()).take();
            super::close_store(store, &mut shutdown);
            return shutdown;
        }
    };
    let host_store = opened_store.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(store) = host_store.as_ref() {
        fleet_metrics.update_store_stats(rank, store.stats());
    }
    worker.attach_store(host_store);

    let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_dp_ep_rank_with_chain(
            rank,
            &mut worker,
            &mut executor,
            coordinator,
            fleet_metrics,
            dual_ingress,
            Some(split_chain),
        )
    }));
    let error = match run {
        Ok(Ok(())) => None,
        Ok(Err(err)) => {
            coordinator.abort(err.clone());
            Some(err)
        }
        Err(_) => {
            let err = Error::execution(
                ExecutionError::Worker,
                format!("DP-EP rank {rank} worker panicked"),
            );
            coordinator.abort(err.clone());
            Some(err)
        }
    };
    if let Some(dual) = dual_ingress {
        let final_error = error.clone().unwrap_or_else(|| {
            Error::execution(ExecutionError::Closed, "DP-EP model runtime stopped")
        });
        dual.close_and_fail_all(&final_error);
    }
    fleet_metrics.update_offload_urgent(rank, false, executor.copy_gate());
    finalize_dp_ep_rank_shutdown(rank, &mut worker, &mut executor, coordinator, fleet_metrics, error)
}

fn finalize_dp_ep_rank_shutdown<S: StartupBackend>(
    rank: usize,
    worker: &mut Worker<'_>,
    executor: &mut S,
    coordinator: &DpEpCoordinator,
    fleet_metrics: &DpEpFleetMetrics,
    error: Option<Error>,
) -> Shutdown {
    let final_error = error.clone().unwrap_or_else(|| {
        Error::execution(ExecutionError::Closed, "DP-EP model runtime stopped")
    });
    worker.fail_all(&final_error);
    fleet_metrics.clear_pending(rank);
    let mut shutdown = if let Some(aborted) = coordinator.is_aborted() {
        if executor.outstanding() > 0 {
            executor.abandon(aborted)
        } else {
            let mut s = executor.close();
            s.error.get_or_insert(aborted);
            s
        }
    } else {
        executor.close()
    };
    worker.close_store(&mut shutdown);
    if shutdown.drained {
        let _ = worker.scheduler.release_after_shutdown(&shutdown);
        fleet_metrics.update(rank, worker.scheduler.stats(), 0);
    }
    if shutdown.error.is_none() {
        shutdown.error = error;
    }
    shutdown
}

/// Maximum lightweight rank-local state-maintenance steps (`Snapshot`, `Init`, `Restore`,
/// `Resume`) drained before yielding when a sibling rank is already waiting at the collective
/// wave barrier. Allowing a small bounded burst lets a completed request's `Snapshot` admit,
/// `Restore`, and `Resume` its exact-hit replacement (~1 ms total) into the very next
/// collective decode wave instead of stalling across 3+ full collective waves.
const MAX_LIGHTWEIGHT_LOCAL_STEPS_WHEN_PEER_WAITING: usize = 8;

/// Maximum wall-clock duration (4 ms) spent draining lightweight rank-local steps while a
/// sibling rank is waiting at the collective wave barrier. Heavy `Vision` steps always yield
/// after a single step.
const MAX_LIGHTWEIGHT_LOCAL_WALL_NS_WHEN_PEER_WAITING: u64 = 4_000_000;

#[inline]
fn should_yield_before_next_rank_local(
    peer_waiting: bool,
    next_kind: GraphKind,
    local_steps: usize,
    elapsed_ns: u64,
) -> bool {
    if !peer_waiting || local_steps == 0 {
        return false;
    }
    next_kind == GraphKind::Vision
        || local_steps >= MAX_LIGHTWEIGHT_LOCAL_STEPS_WHEN_PEER_WAITING
        || elapsed_ns >= MAX_LIGHTWEIGHT_LOCAL_WALL_NS_WHEN_PEER_WAITING
}

/// Executes one DP-EP rank's serving loop over any [`RankBackend`] (pure Wide mode).
#[allow(dead_code)]
pub(super) fn run_dp_ep_rank<B: RankBackend>(
    rank: usize,
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    fleet_metrics: &DpEpFleetMetrics,
) -> Result<()> {
    run_dp_ep_rank_with_ingress(rank, worker, backend, coordinator, fleet_metrics, None)
}

/// Executes one DP-EP rank's serving loop over any [`RankBackend`], supporting dual-mode
/// (`Narrow` <-> `Wide`) transitions when `dual_ingress` is present on a dual-catalog core.
pub(super) fn run_dp_ep_rank_with_ingress<B: RankBackend>(
    rank: usize,
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    fleet_metrics: &DpEpFleetMetrics,
    dual_ingress: Option<&DualModeIngress>,
) -> Result<()> {
    run_dp_ep_rank_with_chain(
        rank,
        worker,
        backend,
        coordinator,
        fleet_metrics,
        dual_ingress,
        None,
    )
}

/// Services this rank's local host prefix store, refreshes aggregated fleet store metrics,
/// and updates shared `CopyEngineGate` background urgency across ranks.
fn service_dp_ep_store<B: RankBackend>(
    rank: usize,
    worker: &mut Worker<'_>,
    backend: &B,
    coordinator: &DpEpCoordinator,
    fleet_metrics: &DpEpFleetMetrics,
) -> Result<bool> {
    let (progress, stats) = worker.service_store_for_dp_ep()?;
    if let Some(stats) = stats {
        fleet_metrics.update_store_stats(rank, stats);
    }
    fleet_metrics.update_offload_urgent(
        rank,
        worker.wants_offload_background_urgent(),
        backend.copy_gate(),
    );
    if progress {
        coordinator.wake_all();
    }
    Ok(progress)
}

/// Executes one DP-EP rank's serving loop with optional steady-state unmasked Wide
/// split-speculative stream chaining.
pub(super) fn run_dp_ep_rank_with_chain<B: RankBackend>(
    rank: usize,
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    fleet_metrics: &DpEpFleetMetrics,
    dual_ingress: Option<&DualModeIngress>,
    split_chain: Option<&DpEpSplitChain>,
) -> Result<()> {
    worker.split_catalog = SplitCatalog::from_manifest(backend.manifest());
    let mut prefill_wait_waves = 0usize;
    let mut prefill_bypass_waves = 0usize;
    let mut full_main_bypass_waves = 0usize;
    let mut encoder_bypass_waves = 0usize;
    let mut decode_wait_waves = 0usize;
    let mut wide_wave_seq = 0u64;
    let mut packed_grammar_scratch = PackedGrammarScratch::default();
    // Advisory local hint OR'd across all ranks inside `agree_narrow_cycle`; never branch on it
    // directly to enter an all-rank admission barrier.
    let mut narrow_want_retry_deferred = true;
    loop {
        if !worker.stop.load(Ordering::Acquire) {
            worker.check_async_transfers()?;
        }
        let mode = coordinator.mode();
        sync_scheduler_mode(worker, mode)?;
        if mode == ExecutionMode::Narrow
            && let Some(dual) = dual_ingress
        {
            // Drain all strictly rank-local `Snapshot` captures before publishing once in slot order
            // so uneven snapshot retention cannot desync phase, active counts, or `worker.parked`.
            if drain_narrow_local_snapshots_and_publish(rank, worker, backend, coordinator, dual)? {
                narrow_want_retry_deferred = true;
                fleet_metrics.update_worker(rank, worker, true);
            }
            let local_pressure = worker.scheduler.inspect_reservation_pressure()?;
            let pressure = NarrowReservationPressure {
                finish_early_mask: local_pressure.finish_early_mask,
                starved: local_pressure.starved,
            };
            let newest_decode_slot = worker.scheduler.newest_preemptable_decode_slot();
            let queue_fingerprint = worker.narrow_queue_fingerprint()?;
            let cancels = worker.narrow_cancel_masks();
            let owned_prefill_work = worker.narrow_owned_prefill_work(&cancels)?;
            let active_count = worker.active_count();
            let parked_count = worker.parked.len();
            let pending_count = worker.pending.len();
            let has_deferred = parked_count > 0 || pending_count > 0;
            let retry_deferred = has_deferred
                && (narrow_want_retry_deferred
                    || active_count == 0
                    || worker.has_unblocked_narrow_prefix_waiter());
            let proposed_step = if rank == 0 {
                if !pressure.finish_early_mask.is_empty() || pressure.starved {
                    Some(NarrowStep::Idle)
                } else {
                    Some(plan_narrow_step(
                        worker,
                        backend,
                        coordinator.catalog(),
                        prefill_wait_waves,
                        decode_wait_waves,
                    )?)
                }
            } else {
                None
            };
            let narrow_lanes = coordinator.catalog().dp_ep_narrow_max_fleet_concurrency;
            let (wake_epoch, decision) = coordinator.agree_narrow_cycle(
                rank,
                NarrowRankStatus {
                    active_count,
                    parked_count,
                    pending_count,
                    queue_fingerprint,
                    newest_decode_slot,
                    pressure,
                    cancels,
                    retry_deferred,
                    prefill_chunk_size: worker.config.limits.prefill_chunk_size,
                    owned_prefill_work,
                    proposed_step,
                },
                worker.stop,
                |surviving, c_masks, pressure_action, retry, r0_step| {
                    dual.decide_narrow_leader(
                        narrow_lanes,
                        surviving,
                        c_masks,
                        pressure_action,
                        retry,
                        r0_step,
                    )
                },
            )?;
            match decision {
                NarrowCycleDecision::Stop => return Ok(()),
                NarrowCycleDecision::TransitionToWide { cancels } => {
                    if cancels.any() {
                        worker.cancel_narrow_queues(cancels)?;
                    }
                    worker.drop_shadow_replica_slots()?;
                    dual.record_wide_owner_prefixes(rank, worker);
                    fleet_metrics.update_worker(rank, worker, true);
                    sync_scheduler_mode(worker, ExecutionMode::Wide)?;
                    // Publish or park any owned request immediately finished or preempted when
                    // leaving coordinated Narrow preemption before entering the Wide idle barrier.
                    let _ = worker.publish()?;
                    prefill_wait_waves = 0;
                    prefill_bypass_waves = 0;
                    full_main_bypass_waves = 0;
                    encoder_bypass_waves = 0;
                    decode_wait_waves = 0;
                    narrow_want_retry_deferred = true;
                    let wide_items = dual.drain_wide_for_rank(rank, coordinator);
                    if !wide_items.is_empty() {
                        worker.enqueue(wide_items);
                    }
                    fleet_metrics.update_worker(rank, worker, false);
                }
                NarrowCycleDecision::RelievePressure { action } => {
                    let (finish_early_mask, preempt_slot) = match action {
                        NarrowPressureAction::FinishEarly(mask) => (mask, None),
                        NarrowPressureAction::PreemptSlot(slot) => {
                            (crate::execution::LaneMask::default(), Some(slot))
                        }
                    };
                    worker
                        .scheduler
                        .apply_coordinated_pressure(finish_early_mask, preempt_slot)?;
                    let progressed = drain_narrow_local_snapshots_and_publish(
                        rank,
                        worker,
                        backend,
                        coordinator,
                        dual,
                    )?;
                    if progressed || worker.active_count() < active_count {
                        narrow_want_retry_deferred = true;
                    }
                    fleet_metrics.update_worker(rank, worker, true);
                }
                NarrowCycleDecision::RetryDeferred { cancels } => {
                    if cancels.any() {
                        let _ = worker.cancel_narrow_queues(cancels)?;
                    }
                    // Bounded pass-once FIFO retry executed unanimously by every rank so local
                    // snapshot drain or publication differences cannot split barrier participation.
                    match worker.retry_narrow_deferred_once(rank, coordinator, fleet_metrics)? {
                        super::NarrowRetryOutcome::Completed {
                            hit_capacity,
                            has_blocked_prefix,
                        } => {
                            narrow_want_retry_deferred = !hit_capacity && !has_blocked_prefix;
                            fleet_metrics.update_worker(rank, worker, true);
                        }
                        super::NarrowRetryOutcome::EscalateToWide { deepest_ranks } => {
                            let escalated = worker
                                .pending
                                .pop_front()
                                .expect("escalated Narrow retry item must sit at front of pending");
                            finish_narrow_escalation_to_wide(
                                rank,
                                worker,
                                dual,
                                coordinator,
                                fleet_metrics,
                                &deepest_ranks,
                                escalated,
                                Vec::new(),
                                &mut prefill_wait_waves,
                                &mut decode_wait_waves,
                                &mut narrow_want_retry_deferred,
                            )?;
                        }
                    }
                }
                NarrowCycleDecision::Admit { cancels, count } => {
                    if cancels.any() && worker.cancel_narrow_queues(cancels)? {
                        narrow_want_retry_deferred = true;
                    }
                    let batch = dual.take_narrow_batch(rank, count);
                    let mut defer_tail = worker.has_narrow_capacity_deferred();
                    let mut escalated_to_wide = false;
                    let mut batch_iter = batch.into_iter();
                    while let Some(incoming) = batch_iter.next() {
                        if defer_tail {
                            worker.pending.push_back(incoming);
                            continue;
                        }
                        match worker.admit_narrow_item(rank, incoming, None, coordinator)? {
                            NarrowAdmitOutcome::Admitted { owned_cache_delta } => {
                                fleet_metrics.record_owned_cache(owned_cache_delta);
                            }
                            NarrowAdmitOutcome::Rejected => {}
                            NarrowAdmitOutcome::PrefixDeferred => {
                                narrow_want_retry_deferred = false;
                            }
                            NarrowAdmitOutcome::EscalateToWide { deepest_ranks } => {
                                let escalated = worker
                                    .pending
                                    .pop_front()
                                    .expect("escalated Narrow item must sit at front of pending");
                                let remaining: Vec<Incoming> = batch_iter.collect();
                                finish_narrow_escalation_to_wide(
                                    rank,
                                    worker,
                                    dual,
                                    coordinator,
                                    fleet_metrics,
                                    &deepest_ranks,
                                    escalated,
                                    remaining,
                                    &mut prefill_wait_waves,
                                    &mut decode_wait_waves,
                                    &mut narrow_want_retry_deferred,
                                )?;
                                escalated_to_wide = true;
                                break;
                            }
                            NarrowAdmitOutcome::CapacityDeferred => {
                                if worker.active_count() == 0
                                    && let Some(inc) = worker.pending.pop_front()
                                {
                                    inc.reject_admission(Error::admission(
                                        crate::AdmissionError::Capacity,
                                        "request exceeds per-rank KV cache capacity when fleet is idle",
                                    ));
                                } else {
                                    // `admit_narrow_item` pushed the deferred request to the front
                                    // of `pending` (empty before this call); append any remaining
                                    // batch items behind it to preserve FIFO order.
                                    defer_tail = true;
                                    narrow_want_retry_deferred = false;
                                }
                            }
                        }
                    }
                    if !escalated_to_wide {
                        fleet_metrics.update_worker(rank, worker, true);
                    }
                }
                NarrowCycleDecision::Step { cancels, step } => {
                    if cancels.any() {
                        if worker.cancel_narrow_queues(cancels)? {
                            narrow_want_retry_deferred = true;
                        }
                        fleet_metrics.update_worker(rank, worker, true);
                        continue;
                    }
                    match step {
                        NarrowStep::Idle => {
                            let completely_idle = worker.active_count() == 0
                                && worker.parked.is_empty()
                                && worker.pending.is_empty();
                            if completely_idle {
                                worker.scheduler.assert_idle()?;
                                let _ = service_dp_ep_store(
                                    rank,
                                    worker,
                                    backend,
                                    coordinator,
                                    fleet_metrics,
                                )?;
                            }
                            let wait = if worker.has_store_in_flight() {
                                Duration::from_micros(250)
                            } else {
                                Duration::from_millis(2)
                            };
                            coordinator.wait_idle(wake_epoch, worker.stop, wait)?;
                        }
                        other => {
                            let summary = worker.scheduler.dp_ep_ready_summary();
                            let offered_prefill = summary.ready_prefill_lanes > 0;
                            let offered_decode = summary.ready_decode_lanes > 0;
                            let (did_prefill, did_decode) = execute_narrow_step_with_scratch(
                                rank,
                                worker,
                                backend,
                                coordinator,
                                Some(dual),
                                other,
                                &mut packed_grammar_scratch,
                            )?;
                            if offered_prefill && !did_prefill {
                                prefill_wait_waves = prefill_wait_waves.saturating_add(1);
                            } else {
                                prefill_wait_waves = 0;
                            }
                            if offered_decode && did_prefill {
                                decode_wait_waves = decode_wait_waves.saturating_add(1);
                            } else if did_decode || !offered_decode {
                                decode_wait_waves = 0;
                            }
                            let progressed = drain_narrow_local_snapshots_and_publish(
                                rank,
                                worker,
                                backend,
                                coordinator,
                                dual,
                            )?;
                            worker.drain_narrow_store_notices();
                            if progressed || worker.active_count() < active_count {
                                narrow_want_retry_deferred = true;
                            }
                            fleet_metrics.update_worker(rank, worker, true);
                        }
                    }
                }
            }
            continue;
        }

        let mut progress = service_dp_ep_store(rank, worker, backend, coordinator, fleet_metrics)?;
        if let Some(dual) = dual_ingress {
            let wide_items = dual.drain_wide_for_rank(rank, coordinator);
            if !wide_items.is_empty() {
                worker.enqueue(wide_items);
                progress = true;
            }
        }
        match worker.admit()? {
            std::ops::ControlFlow::Continue(admitted) => progress |= admitted,
            std::ops::ControlFlow::Break(()) => {
                worker.stop.store(true, Ordering::Release);
                coordinator.wake_all();
            }
        }
        // Flush slots retired during admission (such as local cancellation into `Finishing`)
        // and immediately re-admit queued work before proposing a wave or entering `wait_idle`.
        if progress && worker.publish()? {
            match worker.admit()? {
                std::ops::ControlFlow::Continue(admitted) => progress |= admitted,
                std::ops::ControlFlow::Break(()) => {
                    worker.stop.store(true, Ordering::Release);
                    coordinator.wake_all();
                }
            }
        }
        // Drain rank-local work (`Snapshot`, `Init`, `Restore`, `Vision`, `Resume`) without
        // blocking peer ranks. Yield after one heavy `Vision` step whenever a peer is waiting at
        // the collective wave barrier, while allowing a small bounded burst of lightweight state
        // maintenance (`Snapshot` -> `admit` -> `Restore` -> `Resume`, <= 8 steps and <= 4 ms)
        // so finished turns immediately admit and re-hydrate replacements into the next decode
        // wave instead of stalling across multiple collective waves.
        let mut local_steps = 0usize;
        let mut local_drain_start: Option<Instant> = None;
        while let Some(local_plan) = worker.scheduler.plan_rank_local() {
            if local_steps > 0 {
                let elapsed_ns = local_drain_start
                    .map_or(0, |t0| t0.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64);
                if should_yield_before_next_rank_local(
                    coordinator.any_waiting_at_wave(),
                    local_plan.kind,
                    local_steps,
                    elapsed_ns,
                ) {
                    break;
                }
            } else {
                local_drain_start = Some(Instant::now());
            }
            let graph = crate::model::catalog::select_shape_with_drafts(
                worker.config,
                backend.manifest(),
                local_plan.kind,
                local_plan.batch_capacity,
                local_plan.token_capacity,
                local_plan.prefill_capacity(),
                local_plan.packed_token_capacity,
                local_plan.draft_tokens,
                crate::execution::SamplingMode::General,
            )?;
            execute_active_single_phase(worker, backend, coordinator, graph, &local_plan)?;
            let published = worker.publish()?;
            local_steps += 1;
            if worker.stop.load(Ordering::Acquire) {
                break;
            }
            if published || local_plan.kind == GraphKind::Snapshot {
                if let Some(dual) = dual_ingress {
                    let wide_items = dual.drain_wide_for_rank(rank, coordinator);
                    if !wide_items.is_empty() {
                        worker.enqueue(wide_items);
                    }
                }
                match worker.admit()? {
                    std::ops::ControlFlow::Continue(admitted) => {
                        progress |= admitted;
                        if admitted && worker.publish()? {
                            if let Some(dual) = dual_ingress {
                                let wide_items = dual.drain_wide_for_rank(rank, coordinator);
                                if !wide_items.is_empty() {
                                    worker.enqueue(wide_items);
                                }
                            }
                            if matches!(worker.admit()?, std::ops::ControlFlow::Break(())) {
                                worker.stop.store(true, Ordering::Release);
                                coordinator.wake_all();
                                break;
                            }
                        }
                    }
                    std::ops::ControlFlow::Break(()) => {
                        worker.stop.store(true, Ordering::Release);
                        coordinator.wake_all();
                        break;
                    }
                }
            }
            if coordinator.any_waiting_at_wave() && local_plan.kind == GraphKind::Vision {
                break;
            }
        }
        if local_steps > 0 {
            progress |= service_dp_ep_store(rank, worker, backend, coordinator, fleet_metrics)?;
        }
        if progress || local_steps > 0 {
            fleet_metrics.update(rank, worker.scheduler.stats(), worker.pending.len());
        }

        let (summary, proposal, mut cached_prefill_plans) =
            worker.scheduler.with_checkpoint_planning_scope(|| {
                let summary = worker.scheduler.dp_ep_ready_summary();
                let (proposal, cached_prefill_plans) = if summary.ready_scored_prefill_lanes > 0 {
                    (DpEpRankProposal::default(), CachedPrefillPlans::default())
                } else {
                    build_rank_proposal_with_class_bypass(
                        worker,
                        coordinator.catalog(),
                        summary,
                        prefill_wait_waves,
                        prefill_bypass_waves,
                        full_main_bypass_waves,
                        encoder_bypass_waves,
                        decode_wait_waves,
                    )
                };
                (summary, proposal, cached_prefill_plans)
            });
        if summary.ready_scored_prefill_lanes > 0 {
            return Err(Error::admission(
                crate::AdmissionError::Feature,
                "prompt logprobs are not supported with data-parallel expert-parallel serving",
            ));
        }
        let offered_prefill = proposal.has_prefill();
        let offered_full_main_prefill = proposal.prefills().any(|pf| {
            coordinator.catalog().graph(pf.graph_index).collective_class
                == crate::execution::CollectiveClass::FullMainOnly
        });
        let offered_encoder_prefill = proposal.prefills().any(|pf| {
            coordinator.catalog().graph(pf.graph_index).collective_class
                == crate::execution::CollectiveClass::EncoderOnly
        });
        let offered_decode = proposal.split_decode.is_some() || proposal.decode.is_some();
        let offered_multi_token_decode = proposal.split_decode.is_some_and(|s| s.width > 1)
            || proposal
                .decode
                .is_some_and(|d| coordinator.catalog().graph(d.graph_index).token_capacity > 1);
        if local_steps > 0 && (offered_prefill || offered_decode) {
            coordinator.wake_all();
        }
        let rank_idle = worker.active_count() == 0
            && worker.parked.is_empty()
            && worker.pending.is_empty()
            && !worker.has_store_in_flight()
            && worker.scheduler.plan_rank_local().is_none();
        let narrow_lanes = coordinator.catalog().dp_ep_narrow_max_fleet_concurrency;
        if let Some(chain) = split_chain {
            let (active_grammar, active_decode) = pre_wave_split_chain_state(worker);
            chain.record_pre_wave(rank, active_grammar, active_decode);
        }

        let (wake_epoch, decision) = coordinator.agree_wave_with_reentry(
            rank,
            proposal,
            rank_idle,
            worker.stop,
            || dual_ingress.is_some_and(|dual| dual.can_reenter_narrow(narrow_lanes)),
        )?;
        wide_wave_seq = wide_wave_seq.wrapping_add(1);
        let chained_split = split_chain.and_then(|chain| {
            chain.resolve_wave(wide_wave_seq, rank, coordinator.catalog(), &decision)
        });
        let (did_prefill, did_decode, used_width_one_fallback, wave_had_prefill, wave_prefill_class) = match decision {
            DpEpWaveDecision::Stop => return Ok(()),
            DpEpWaveDecision::ReturnToNarrow => {
                if rank == 0
                    && let Some(chain) = split_chain
                {
                    chain.clear_settled();
                }
                // Flush Wide-mode gauges and cache counters before re-entering Narrow mode so
                // idle ranks do not leave stale Wide slot counts in Prometheus metrics.
                fleet_metrics.update(rank, worker.scheduler.stats(), worker.pending.len());
                sync_scheduler_mode(worker, ExecutionMode::Narrow)?;
                prefill_wait_waves = 0;
                prefill_bypass_waves = 0;
                full_main_bypass_waves = 0;
                encoder_bypass_waves = 0;
                decode_wait_waves = 0;
                narrow_want_retry_deferred = true;
                continue;
            }
            DpEpWaveDecision::Idle => {
                worker.scheduler.assert_idle()?;
                if worker.scheduler.plan_rank_local().is_none() {
                    let wait = if worker.has_store_in_flight() {
                        Duration::from_micros(250)
                    } else {
                        Duration::from_millis(2)
                    };
                    coordinator.wait_idle(wake_epoch, worker.stop, wait)?;
                }
                (false, false, false, false, None)
            }
            DpEpWaveDecision::Hetero { class, actions } => {
                let wave_had_prefill = actions
                    .iter()
                    .any(|a| matches!(a, DpEpRankAction::Prefill { .. }));
                let action = actions[rank];
                let observe_cost =
                    hetero_action_should_observe_cost(coordinator.catalog(), &actions, rank);
                let (p, d) = execute_hetero_action_with_cost_observation(
                    worker,
                    backend,
                    coordinator,
                    action,
                    &mut cached_prefill_plans,
                    observe_cost,
                )?;
                // `SpecWidthOne` runs a degraded width=1 fallback alongside peer prefill; do not
                // treat it as satisfying a proposed multi-token speculative decode wave.
                let fallback =
                    matches!(action, DpEpRankAction::SpecWidthOne { .. }) && offered_multi_token_decode;
                (p, d, fallback, wave_had_prefill, wave_had_prefill.then_some(class))
            }
            DpEpWaveDecision::HeteroSplit {
                batch_capacity,
                token_capacity,
                draft_tokens,
                proposal_graph,
                actions,
            } => {
                let wave_had_prefill = actions
                    .iter()
                    .any(|a| matches!(a, DpEpRankAction::Prefill { .. }));
                let action = actions[rank];
                let (p, d) = execute_hetero_split_wave(
                    rank,
                    worker,
                    backend,
                    coordinator,
                    batch_capacity,
                    token_capacity,
                    draft_tokens,
                    proposal_graph,
                    action,
                    &mut cached_prefill_plans,
                    &mut packed_grammar_scratch,
                )?;
                let fallback =
                    matches!(action, DpEpRankAction::SpecWidthOne { .. }) && offered_multi_token_decode;
                (
                    p,
                    d,
                    fallback,
                    wave_had_prefill,
                    wave_had_prefill.then_some(crate::execution::CollectiveClass::FullMainOnly),
                )
            }
            DpEpWaveDecision::Homogeneous { graph_index } => {
                let info = coordinator.catalog().graph(graph_index);
                let wave_had_prefill = info.kind.is_prefill();
                let (p, d) = execute_homogeneous_wave(
                    worker,
                    backend,
                    coordinator,
                    graph_index,
                    &mut cached_prefill_plans,
                )?;
                (
                    p,
                    d,
                    false,
                    wave_had_prefill,
                    wave_had_prefill.then_some(info.collective_class),
                )
            }
            DpEpWaveDecision::SplitSpeculative {
                batch_capacity,
                token_capacity,
                draft_tokens,
                proposal_graph,
                active_ranks,
            } => {
                let did = if let Some(chained) = chained_split {
                    execute_chained_split_speculative_wave(
                        rank,
                        worker,
                        backend,
                        coordinator,
                        split_chain.expect("chained split decision requires coordinator sidecar"),
                        wide_wave_seq,
                        batch_capacity,
                        token_capacity,
                        draft_tokens,
                        proposal_graph,
                        chained,
                        &mut packed_grammar_scratch,
                    )?
                } else {
                    execute_split_speculative_wave(
                        rank,
                        worker,
                        backend,
                        coordinator,
                        split_chain,
                        batch_capacity,
                        token_capacity,
                        draft_tokens,
                        proposal_graph,
                        active_ranks[rank],
                        &mut packed_grammar_scratch,
                    )?
                };
                (false, did, false, false, None)
            }
        };

        if offered_prefill && !did_prefill {
            prefill_wait_waves = prefill_wait_waves.saturating_add(1);
            if wave_had_prefill {
                prefill_bypass_waves = prefill_bypass_waves.saturating_add(1);
            }
        } else {
            prefill_wait_waves = 0;
            prefill_bypass_waves = 0;
        }
        if offered_full_main_prefill
            && !(did_prefill
                && wave_prefill_class == Some(crate::execution::CollectiveClass::FullMainOnly))
        {
            if wave_had_prefill {
                full_main_bypass_waves = full_main_bypass_waves.saturating_add(1);
            }
        } else {
            full_main_bypass_waves = 0;
        }
        if offered_encoder_prefill
            && !(did_prefill
                && wave_prefill_class == Some(crate::execution::CollectiveClass::EncoderOnly))
        {
            if wave_had_prefill {
                encoder_bypass_waves = encoder_bypass_waves.saturating_add(1);
            }
        } else {
            encoder_bypass_waves = 0;
        }
        if offered_decode && (!did_decode || used_width_one_fallback) {
            decode_wait_waves = decode_wait_waves.saturating_add(1);
        } else {
            decode_wait_waves = 0;
        }
        if let Some((graph_index, duration_ns)) = worker.take_last_completed_graph_duration()
            && (did_prefill || did_decode)
        {
            coordinator.record_wave_graph_duration_ns(graph_index, duration_ns);
        }

        let published = worker.publish()?;
        let store_progressed =
            service_dp_ep_store(rank, worker, backend, coordinator, fleet_metrics)?;
        if did_prefill || did_decode || published || store_progressed {
            fleet_metrics.update(rank, worker.scheduler.stats(), worker.pending.len());
        }
    }
}

/// Maximum consecutive Narrow TP4 prefill steps allowed while ready decode lanes
/// wait. Unlike Wide DP4-EP4 partial-fleet prefills (which idle sibling ranks),
/// every GPU participates in Narrow TP4 prefill, so running newly arrived prefills
/// immediately (up to 2 consecutive chunks per decode wave) prevents multi-wave
/// TTFT queue backlogs and keeps narrow decode batches (`b16`/`b32`) filled while
/// bounding worst-case decode ITL.
const NARROW_MAX_PREFILL_STREAK: usize = 2;

#[inline]
fn should_choose_narrow_prefill(decode_wait_waves: usize) -> bool {
    decode_wait_waves < NARROW_MAX_PREFILL_STREAK
}

fn plan_narrow_step<B: RankBackend>(
    worker: &Worker<'_>,
    backend: &B,
    catalog: &DpEpCatalog,
    _prefill_wait_waves: usize,
    decode_wait_waves: usize,
) -> Result<NarrowStep> {
    // 1. Shared state maintenance (`Snapshot`, `Init`, `Restore`), excluding `Resume`.
    if let Some(plan) = worker.scheduler.plan_rank_local_maintenance() {
        let graph_index = crate::model::catalog::select_shape_with_drafts(
            worker.config,
            backend.manifest(),
            plan.kind,
            plan.batch_capacity,
            plan.token_capacity,
            plan.prefill_capacity(),
            plan.packed_token_capacity,
            plan.draft_tokens,
            crate::execution::SamplingMode::General,
        )?;
        return Ok(NarrowStep::Maintenance {
            graph_index,
            plan: worker.scheduler.export_locked_plan(&plan),
        });
    }

    worker.scheduler.with_checkpoint_planning_scope(|| {
        let summary = worker.scheduler.dp_ep_ready_summary();
        if summary.ready_scored_prefill_lanes > 0 {
            return Err(Error::admission(
                crate::AdmissionError::Feature,
                "prompt logprobs are not supported with data-parallel expert-parallel serving",
            ));
        }
        // 2. Exact-prompt cache hit resume runs lockstep `narrow-resume*` across all `W` ranks
        //    (never wide `resume*` on rank 0 alone).
        if summary.ready_resume_lanes > 0 {
            let graph_index = catalog
                .narrow_resume_for(summary.ready_resume_lanes)
                .ok_or("dual-catalog DP-EP deployment lacks covering narrow-resume graph")?;
            let info = catalog.graph(graph_index);
            debug_assert!(info.is_narrow);
            let plan = worker
                .scheduler
                .plan_resume_shape(info.batch_capacity)
                .ok_or("dual-catalog narrow resume shape missing from scheduler catalog")?;
            return Ok(NarrowStep::Resume {
                graph_index,
                plan: worker.scheduler.export_locked_plan(&plan),
            });
        }

        // 3. Narrow compute: strictly `narrow-*` prefill vs. `narrow-*` speculative/decode.
        let prefill = if summary.ready_prefill_lanes > 0 {
            select_best_prefill_proposal_family(worker, catalog, summary, true)
        } else {
            None
        };
        let decode = if summary.ready_decode_lanes > 0 {
            best_decode_choice_family(worker, catalog, summary, true)
        } else {
            None
        };
        let choose_prefill = match (&prefill, &decode) {
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => return Ok(NarrowStep::Idle),
            (Some(_), Some(_)) => should_choose_narrow_prefill(decode_wait_waves),
        };
        if choose_prefill {
            let (pf, plan) = prefill.unwrap();
            let plan = plan.into_scheduled_plan(&worker.scheduler);
            let info = catalog.graph(pf.graph_index);
            debug_assert!(info.is_narrow);
            Ok(NarrowStep::Compute {
                graph_index: pf.graph_index,
                packed_prefill: pf.packed,
                plan: worker.scheduler.export_locked_plan(&plan),
            })
        } else {
            match decode.unwrap() {
                DecodeChoice::Split(ladder) => {
                    debug_assert!(ladder.is_narrow);
                    let max_packed = ladder.max_packed_token_capacity();
                    let plan = worker
                        .scheduler
                        .plan_speculative_shape(
                            ladder.batch_capacity,
                            ladder.token_capacity,
                            ladder.draft_tokens,
                            max_packed,
                        )
                        .ok_or("dual-catalog narrow split speculative shape failed to plan on rank 0")?;
                    Ok(NarrowStep::SplitSpeculative {
                        batch_capacity: ladder.batch_capacity,
                        token_capacity: ladder.token_capacity,
                        draft_tokens: ladder.draft_tokens,
                        proposal_graph: ladder.proposal_graph,
                        plan: worker.scheduler.export_locked_plan(&plan),
                    })
                }
                DecodeChoice::Single(graph_index) => {
                    let info = catalog.graph(graph_index);
                    debug_assert!(info.is_narrow);
                    let plan = if info.kind == GraphKind::Speculative {
                        worker.scheduler.plan_speculative_shape(
                            info.batch_capacity,
                            info.token_capacity,
                            info.draft_tokens,
                            info.packed_token_capacity,
                        )
                    } else if info.kind == GraphKind::Decode {
                        worker.scheduler.plan_decode_shape(info.batch_capacity)
                    } else {
                        None
                    }
                    .ok_or("dual-catalog narrow decode shape failed to plan on rank 0")?;
                    Ok(NarrowStep::Compute {
                        graph_index,
                        packed_prefill: false,
                        plan: worker.scheduler.export_locked_plan(&plan),
                    })
                }
            }
        }
    })
}

#[cfg(test)]
fn execute_narrow_step<B: RankBackend>(
    rank: usize,
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    dual: Option<&DualModeIngress>,
    step: NarrowStep,
) -> Result<(bool, bool)> {
    let mut scratch = PackedGrammarScratch::default();
    execute_narrow_step_with_scratch(rank, worker, backend, coordinator, dual, step, &mut scratch)
}

fn execute_narrow_step_with_scratch<B: RankBackend>(
    rank: usize,
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    dual: Option<&DualModeIngress>,
    step: NarrowStep,
    packed_grammar_scratch: &mut PackedGrammarScratch,
) -> Result<(bool, bool)> {
    let catalog = coordinator.catalog();
    let record_step_metrics = rank == 0;
    let (graph_index, plan, outcome) = match step {
        NarrowStep::Idle => return Ok((false, false)),
        NarrowStep::Maintenance { graph_index, plan } => (graph_index, plan, (false, false)),
        NarrowStep::Resume { graph_index, plan } => {
            debug_assert!(catalog.graph(graph_index).is_narrow);
            (graph_index, plan, (false, false))
        }
        NarrowStep::Compute {
            graph_index,
            packed_prefill: _,
            plan,
        } => {
            let info = catalog.graph(graph_index);
            debug_assert!(info.is_narrow);
            let is_prefill = info.kind.is_prefill();
            (graph_index, plan, (is_prefill, !is_prefill))
        }
        NarrowStep::SplitSpeculative {
            batch_capacity,
            token_capacity,
            draft_tokens,
            proposal_graph,
            plan,
        } => {
            execute_narrow_split_speculative(
                rank,
                worker,
                backend,
                coordinator,
                batch_capacity,
                token_capacity,
                draft_tokens,
                proposal_graph,
                &plan,
                packed_grammar_scratch,
            )?;
            return Ok((false, true));
        }
    };
    let materialized = match worker.scheduler.materialize_locked_plan(&plan) {
        Ok(materialized) => materialized,
        Err(err) => {
            return Err(coordinator
                .agree_narrow_prepare(rank, Err(err.clone()))
                .err()
                .unwrap_or(err));
        }
    };
    execute_active_single_phase_inner(
        worker,
        backend,
        coordinator,
        graph_index,
        &materialized,
        record_step_metrics,
        Some(rank),
    )?;
    if rank == 0
        && materialized.kind == GraphKind::Snapshot
        && let Some(dual) = dual
    {
        record_narrow_snapshot_prefixes(worker, &materialized, dual);
    }
    Ok(outcome)
}

enum DecodeChoice<'a> {
    Split(&'a DpEpSplitLadder),
    Single(usize),
}

fn best_decode_choice_family<'a>(
    worker: &Worker<'_>,
    catalog: &'a DpEpCatalog,
    summary: crate::scheduler::DpEpReadySummary,
    narrow: bool,
) -> Option<DecodeChoice<'a>> {
    if !worker.config.speculative_widths.is_empty() {
        let want_width = summary.max_decode_width.max(1);
        let fixed_width = worker.config.speculative_fixed_width;
        let want_tokens = summary
            .ready_decode_tokens
            .max(summary.ready_decode_lanes);
        if fixed_width.is_none() && want_width <= 1 {
            let w1 = if narrow {
                catalog.narrow_speculative_width_one_for(summary.ready_decode_lanes)
            } else {
                catalog.smallest_width_one_for(summary.ready_decode_lanes)
            };
            if let Some(graph_index) = w1 {
                return Some(DecodeChoice::Single(graph_index));
            }
            if let Some(graph_index) = best_speculative_graph_family(
                catalog,
                summary.ready_decode_lanes,
                want_width,
                want_tokens,
                narrow,
                fixed_width,
            ) {
                return Some(DecodeChoice::Single(graph_index));
            }
            return catalog
                .split_ladder_covering(narrow, summary.ready_decode_lanes, 1)
                .map(DecodeChoice::Split);
        }
        let split_target = fixed_width.unwrap_or(want_width);
        let split = catalog.split_ladder_covering(narrow, summary.ready_decode_lanes, split_target);
        let non_split = best_speculative_graph_family(
            catalog,
            summary.ready_decode_lanes,
            want_width,
            want_tokens,
            narrow,
            fixed_width,
        );
        if let Some(ladder) = split
            && (fixed_width.is_some_and(|fixed| ladder.token_capacity == fixed)
                || (fixed_width.is_none()
                    && (ladder.token_capacity >= want_width
                        || non_split.is_none_or(|idx| {
                            catalog.graph(idx).token_capacity <= ladder.token_capacity
                        }))))
        {
            return Some(DecodeChoice::Split(ladder));
        }
        non_split.map(DecodeChoice::Single)
    } else {
        let indices = if narrow {
            catalog.narrow_indices.as_slice()
        } else {
            catalog.decode_indices.as_slice()
        };
        indices
            .iter()
            .map(|&idx| &catalog.graphs[idx])
            .filter(|g| g.kind == GraphKind::Decode && g.batch_capacity >= summary.ready_decode_lanes)
            .min_by_key(|g| (g.batch_capacity, g.index))
            .or_else(|| {
                indices
                    .iter()
                    .map(|&idx| &catalog.graphs[idx])
                    .filter(|g| g.kind == GraphKind::Decode)
                    .max_by_key(|g| g.batch_capacity)
            })
            .map(|g| DecodeChoice::Single(g.index))
    }
}

#[derive(Default)]
struct CachedPrefillPlans {
    primary: Option<(usize, crate::scheduler::PrefillProposalPlan)>,
    alt: Option<(usize, crate::scheduler::PrefillProposalPlan)>,
}

impl CachedPrefillPlans {
    fn take_for_graph(
        &mut self,
        graph_index: usize,
        scheduler: &crate::scheduler::RequestScheduler,
    ) -> Option<ScheduledPlan> {
        if self
            .primary
            .as_ref()
            .is_some_and(|(idx, _)| *idx == graph_index)
        {
            return self
                .primary
                .take()
                .map(|(_, plan)| plan.into_scheduled_plan(scheduler));
        }
        if self.alt.as_ref().is_some_and(|(idx, _)| *idx == graph_index) {
            return self
                .alt
                .take()
                .map(|(_, plan)| plan.into_scheduled_plan(scheduler));
        }
        None
    }
}

#[cfg(test)]
fn build_rank_proposal(
    worker: &Worker<'_>,
    catalog: &DpEpCatalog,
    summary: crate::scheduler::DpEpReadySummary,
    prefill_wait_waves: usize,
    prefill_bypass_waves: usize,
    decode_wait_waves: usize,
) -> (DpEpRankProposal, CachedPrefillPlans) {
    build_rank_proposal_with_class_bypass(
        worker,
        catalog,
        summary,
        prefill_wait_waves,
        prefill_bypass_waves,
        0,
        0,
        decode_wait_waves,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_rank_proposal_with_class_bypass(
    worker: &Worker<'_>,
    catalog: &DpEpCatalog,
    summary: crate::scheduler::DpEpReadySummary,
    prefill_wait_waves: usize,
    prefill_bypass_waves: usize,
    full_main_bypass_waves: usize,
    encoder_bypass_waves: usize,
    decode_wait_waves: usize,
) -> (DpEpRankProposal, CachedPrefillPlans) {
    let mut proposal = DpEpRankProposal {
        prefill_wait_waves,
        prefill_bypass_waves,
        decode_wait_waves,
        has_prefill_spans: worker.scheduler.has_any_prefill_spans(),
        kv_free_pages: worker.scheduler.free_page_count(),
        kv_capacity_pages: worker.config.limits.pages as usize,
        ..Default::default()
    };

    if summary.ready_decode_lanes > 0 {
        let fixed_width = worker.config.speculative_fixed_width;
        match best_decode_choice_family(worker, catalog, summary, false) {
            Some(DecodeChoice::Split(ladder)) => {
                proposal.split_decode = Some(SplitDecodeProposal {
                    lanes: summary.ready_decode_lanes,
                    width: ladder.token_capacity,
                    drafts: ladder.draft_tokens,
                });
            }
            Some(DecodeChoice::Single(graph_index)) => {
                proposal.decode = Some(DecodeProposal {
                    graph_index,
                    lanes: summary.ready_decode_lanes,
                });
            }
            None => {}
        }
        if !worker.config.speculative_widths.is_empty()
            && let Some(w1) = catalog.smallest_width_one_for(summary.ready_decode_lanes)
            && speculative_graph_allowed_for_fixed(
                catalog,
                catalog.speculative_indices.as_slice(),
                catalog.graph(w1),
                fixed_width,
            )
        {
            proposal.width_one_decode = Some(DecodeProposal {
                graph_index: w1,
                lanes: summary.ready_decode_lanes,
            });
        }
    }

    let mut cached_prefill_plans = CachedPrefillPlans::default();
    if summary.ready_prefill_lanes > 0 {
        let (primary, alt, cached) = select_wide_prefill_proposals(worker, catalog, summary);
        let bypass_for = |pf: Option<PrefillProposal>| -> usize {
            let class_bypass = pf.map_or(0, |p| match catalog.graph(p.graph_index).collective_class {
                crate::execution::CollectiveClass::FullMainOnly => full_main_bypass_waves,
                crate::execution::CollectiveClass::EncoderOnly => encoder_bypass_waves,
                _ => 0,
            });
            prefill_bypass_waves.max(class_bypass)
        };
        proposal.prefill = primary;
        proposal.alt_prefill = alt;
        proposal.prefill_bypass_waves = bypass_for(primary);
        proposal.alt_prefill_bypass_waves = bypass_for(alt);
        proposal.ready_prefill_lanes = summary.ready_prefill_lanes;
        cached_prefill_plans = cached;
    }

    (proposal, cached_prefill_plans)
}

/// Mirrors `RequestScheduler::speculative_graphs`: when `fixed_width` is pinned and a
/// batch capacity within `family_indices` includes that width, suppress alternate widths
/// for that batch.
fn speculative_graph_allowed_for_fixed(
    catalog: &DpEpCatalog,
    family_indices: &[usize],
    graph: &DpEpGraphInfo,
    fixed_width: Option<usize>,
) -> bool {
    match fixed_width {
        Some(fixed) => {
            graph.token_capacity == fixed
                || !family_indices.iter().any(|&idx| {
                    let other = &catalog.graphs[idx];
                    other.kind == GraphKind::Speculative
                        && !matches!(other.role, Some(SpeculativeRole::SplitProposal))
                        && other.batch_capacity == graph.batch_capacity
                        && other.token_capacity == fixed
                })
        }
        None => true,
    }
}

#[cfg(test)]
fn best_speculative_graph(
    catalog: &DpEpCatalog,
    lanes: usize,
    want_width: usize,
    want_tokens: usize,
    fixed_width: Option<usize>,
) -> Option<usize> {
    best_speculative_graph_family(catalog, lanes, want_width, want_tokens, false, fixed_width)
}

fn best_speculative_graph_family(
    catalog: &DpEpCatalog,
    lanes: usize,
    want_width: usize,
    want_tokens: usize,
    narrow: bool,
    fixed_width: Option<usize>,
) -> Option<usize> {
    if fixed_width.is_none() && want_width <= 1 {
        let w1 = if narrow {
            catalog.narrow_speculative_width_one_for(lanes)
        } else {
            catalog.smallest_width_one_for(lanes)
        };
        if w1.is_some() {
            return w1;
        }
    }
    let want_packed = want_tokens.max(lanes);
    let effective_packed = |g: &DpEpGraphInfo| {
        if g.packed_token_capacity > 0 {
            g.packed_token_capacity
        } else {
            g.batch_capacity.saturating_mul(g.token_capacity)
        }
    };
    let family_indices = if narrow {
        catalog.narrow_indices.as_slice()
    } else {
        catalog.speculative_indices.as_slice()
    };
    let family_specs = || {
        family_indices
            .iter()
            .map(|&idx| &catalog.graphs[idx])
            .filter(|g| {
                g.kind == GraphKind::Speculative
                    && !matches!(
                        g.role,
                        Some(SpeculativeRole::SplitProposal | SpeculativeRole::SplitVerify)
                    )
                    && speculative_graph_allowed_for_fixed(catalog, family_indices, g, fixed_width)
            })
    };
    family_specs()
        .filter(|g| {
            g.token_capacity >= want_width
                && g.batch_capacity >= lanes
                && effective_packed(g) >= want_packed
        })
        .min_by_key(|g| (g.batch_capacity, g.token_capacity, effective_packed(g), g.index))
        .or_else(|| {
            family_specs()
                .filter(|g| g.token_capacity >= want_width && g.batch_capacity >= lanes)
                .max_by_key(|g| {
                    (
                        effective_packed(g),
                        std::cmp::Reverse(g.batch_capacity),
                        std::cmp::Reverse(g.token_capacity),
                        std::cmp::Reverse(g.index),
                    )
                })
        })
        .or_else(|| {
            family_specs()
                .filter(|g| g.batch_capacity >= lanes)
                .max_by_key(|g| {
                    (
                        g.token_capacity,
                        effective_packed(g),
                        std::cmp::Reverse(g.batch_capacity),
                        std::cmp::Reverse(g.index),
                    )
                })
        })
        .or_else(|| {
            family_specs().max_by_key(|g| {
                (
                    g.batch_capacity,
                    g.token_capacity,
                    effective_packed(g),
                    std::cmp::Reverse(g.index),
                )
            })
        })
        .map(|g| g.index)
}

/// Cap continuous joiner prefill chunks to 2048 tokens when active decode lanes exist on
/// the rank (when the manifest declares a covering graph <= 2048 tokens) so prefill waves
/// halve decode pause latency and fit multiple prefill ranks alongside sibling decoders
/// inside `ep_hetero_recv_tokens`.
const WIDE_JOINER_PREFILL_CHUNK_CAP: usize = 2048;

/// Minimum queued `EncoderOnly` prefill lanes on a rank at which continuous cold-arrival
/// churn lifts [`WIDE_JOINER_PREFILL_CHUNK_CAP`] back to `prefill_chunk_size`.
///
/// `EncoderOnly` chunks cannot overlap sibling decoders in `HeteroSplit`
/// (`dp_ep::try_decide_hetero_prefill_wave` pass 2 is `FullMainOnly`-only). Keeping a
/// single sporadic `EncoderOnly` joiner capped at 2,048 tokens protects low-concurrency
/// decode inter-token latency, whereas lifting the cap once two or more `EncoderOnly`
/// lanes queue on a rank doubles per-wave `EncoderOnly` token throughput under sustained
/// churn without relaxing the `FullMainOnly` cap used for `HeteroSplit` overlap.
const WIDE_ENCODER_BACKLOG_UNCAP_LANES: usize = 2;

#[derive(Clone, Copy, Debug)]
struct PackedPrefillCandidateScore {
    graph_index: usize,
    batch_capacity: usize,
    packed_token_capacity: usize,
    lanes: usize,
    work_tokens: usize,
    duration_ns: u64,
    freshness: crate::scheduler::CostFreshness,
}

fn is_structurally_dominated(candidates: &[PackedPrefillCandidateScore], idx: usize) -> bool {
    let target = candidates[idx];
    candidates.iter().enumerate().any(|(other_idx, other)| {
        other_idx != idx
            && other.work_tokens >= target.work_tokens
            && other.packed_token_capacity <= target.packed_token_capacity
            && other.batch_capacity <= target.batch_capacity
            && (other.packed_token_capacity < target.packed_token_capacity
                || other.batch_capacity < target.batch_capacity)
    })
}

/// Estimates total GPU nanoseconds to drain `(ready_lanes, ready_tokens)` starting with `cand`,
/// accounting for any leftover orphan wave so smaller buckets do not fragment a 5-7 lane batch
/// into two waves when one wider bucket finishes faster overall.
fn estimated_packed_drain_ns(
    candidates: &[PackedPrefillCandidateScore],
    cand: PackedPrefillCandidateScore,
    ready_lanes: usize,
    ready_tokens: usize,
    single_tail_ns: &impl Fn(usize) -> Option<u64>,
) -> u128 {
    let cand_lanes = cand.lanes.max(1);
    let cand_tokens = cand.work_tokens.max(1);
    let dur = u128::from(cand.duration_ns);
    if ready_lanes <= cand_lanes && ready_tokens <= cand_tokens {
        return dur;
    }
    let min_packed_ns = candidates
        .iter()
        .filter(|c| c.duration_ns > 0)
        .map(|c| c.duration_ns)
        .min()
        .unwrap_or(cand.duration_ns);
    let lane_waves = ready_lanes.div_ceil(cand_lanes);
    let token_waves = ready_tokens.div_ceil(cand_tokens);
    if token_waves > lane_waves {
        let full = (ready_tokens / cand_tokens) as u128;
        let rem_tokens = ready_tokens % cand_tokens;
        let tail_ns = if rem_tokens == 0 {
            0u128
        } else {
            let packed_tail = candidates
                .iter()
                .filter(|c| c.duration_ns > 0 && c.packed_token_capacity >= rem_tokens)
                .map(|c| c.duration_ns)
                .min();
            let single_tail = single_tail_ns(rem_tokens);
            let raw = match (packed_tail, single_tail) {
                (Some(a), Some(b)) => a.min(b),
                (Some(a), None) => a,
                (None, Some(b)) => b,
                (None, None) => (min_packed_ns.saturating_mul(3) / 4).max(1),
            };
            u128::from(raw.min(cand.duration_ns))
        };
        full.saturating_mul(dur).saturating_add(tail_ns)
    } else {
        let full = (ready_lanes / cand_lanes) as u128;
        let rem_lanes = ready_lanes % cand_lanes;
        let tail_ns = if rem_lanes == 0 {
            0u128
        } else {
            let rem_tokens = (ready_tokens.saturating_mul(rem_lanes))
                .div_ceil(ready_lanes.max(1))
                .max(1);
            let raw = if rem_lanes == 1 {
                single_tail_ns(rem_tokens)
                    .unwrap_or_else(|| (min_packed_ns.saturating_mul(3) / 4).max(1))
            } else {
                candidates
                    .iter()
                    .filter(|c| {
                        c.duration_ns > 0
                            && c.batch_capacity >= rem_lanes
                            && c.packed_token_capacity >= rem_tokens
                    })
                    .map(|c| c.duration_ns)
                    .min()
                    .unwrap_or(min_packed_ns)
            };
            u128::from(raw.min(cand.duration_ns))
        };
        full.saturating_mul(dur).saturating_add(tail_ns)
    }
}

fn packed_candidate_better(
    a: PackedPrefillCandidateScore,
    a_drain_ns: u128,
    b: PackedPrefillCandidateScore,
    b_drain_ns: u128,
) -> bool {
    if a_drain_ns != b_drain_ns {
        return a_drain_ns < b_drain_ns;
    }
    if a.work_tokens != b.work_tokens {
        return a.work_tokens > b.work_tokens;
    }
    if a.duration_ns != b.duration_ns {
        return a.duration_ns < b.duration_ns;
    }
    a.graph_index < b.graph_index
}

/// Selects the best planned wide packed prefill candidate minimizing total estimated GPU
/// drain time for `(ready_lanes, ready_tokens)` while preserving capacity-covering cold-start
/// behavior, covering-first Pareto-frontier exploration, and stale-outlier recovery.
fn select_packed_prefill_candidate_index(
    candidates: &[PackedPrefillCandidateScore],
    ready_lanes: usize,
    target_packed: usize,
    ready_tokens: usize,
    single_tail_ns: impl Fn(usize) -> Option<u64>,
) -> Option<usize> {
    if candidates.is_empty() {
        return None;
    }
    let cold_pos = candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            c.batch_capacity >= ready_lanes && c.packed_token_capacity >= target_packed
        })
        .min_by_key(|(_, c)| (c.packed_token_capacity, c.batch_capacity, c.graph_index))
        .or_else(|| {
            candidates
                .iter()
                .enumerate()
                .filter(|(_, c)| c.packed_token_capacity >= target_packed)
                .max_by_key(|(_, c)| (c.batch_capacity, c.packed_token_capacity))
        })
        .or_else(|| {
            candidates
                .iter()
                .enumerate()
                .max_by_key(|(_, c)| (c.packed_token_capacity, c.batch_capacity))
        })
        .map(|(i, _)| i)?;

    if !candidates.iter().any(|c| c.duration_ns > 0) {
        return Some(cold_pos);
    }

    // Prefer probing the natural capacity-covering shape (`cold_pos`) before smaller unmeasured
    // shapes so opening bursts (e.g. 16 lanes on C64 after small warm-up) drain in one wave
    // rather than splitting across probes of intermediate buckets.
    if candidates[cold_pos].duration_ns == 0 && !is_structurally_dominated(candidates, cold_pos) {
        return Some(cold_pos);
    }
    if let Some((probe_idx, _)) = candidates
        .iter()
        .enumerate()
        .filter(|&(i, c)| c.duration_ns == 0 && !is_structurally_dominated(candidates, i))
        .min_by_key(|(_, c)| (c.packed_token_capacity, c.batch_capacity, c.graph_index))
    {
        return Some(probe_idx);
    }

    if let Some((refresh_idx, _)) = candidates
        .iter()
        .enumerate()
        .filter(|&(i, c)| {
            c.duration_ns > 0
                && c.freshness == crate::scheduler::CostFreshness::Stale
                && !is_structurally_dominated(candidates, i)
                && candidates.iter().any(|larger| {
                    larger.duration_ns > 0
                        && larger.packed_token_capacity >= c.packed_token_capacity
                        && larger.batch_capacity >= c.batch_capacity
                        && (larger.packed_token_capacity > c.packed_token_capacity
                            || larger.batch_capacity > c.batch_capacity)
                        && c.duration_ns >= larger.duration_ns
                })
        })
        .min_by_key(|(_, c)| (c.packed_token_capacity, c.batch_capacity, c.graph_index))
    {
        return Some(refresh_idx);
    }

    let mut best: Option<(usize, u128)> = None;
    for (i, &cand) in candidates.iter().enumerate() {
        if cand.duration_ns == 0 {
            continue;
        }
        let drain_ns =
            estimated_packed_drain_ns(candidates, cand, ready_lanes, ready_tokens, &single_tail_ns);
        if best.is_none_or(|(b, b_drain)| {
            packed_candidate_better(cand, drain_ns, candidates[b], b_drain)
        }) {
            best = Some((i, drain_ns));
        }
    }
    best.map(|(i, _)| i).or(Some(cold_pos))
}

#[derive(Clone, Copy, Debug)]
struct PlannedPackedMeta {
    kind: crate::execution::GraphKind,
    score: PackedPrefillCandidateScore,
    lanes: usize,
    completed_lanes: usize,
    max_lane_tokens: usize,
    lane_limit: usize,
    non_terminal: bool,
    packed_non_terminal: bool,
}

#[inline]
fn packed_completion_tier(kind: crate::execution::GraphKind, completed_lanes: usize) -> u8 {
    if kind != crate::execution::GraphKind::TerminalPrefill {
        return 2;
    }
    match completed_lanes {
        0 => 0,
        1 => 1,
        _ => 2,
    }
}

#[derive(Clone, Copy, Debug)]
struct PackedCandidateProbe {
    kind: crate::execution::GraphKind,
    batch_capacity: usize,
    packed_token_capacity: usize,
    duration_ns: u64,
    non_terminal: bool,
    packed_non_terminal: bool,
}

/// Returns `true` when an un-planned packed prefill shape `probe` is mathematically
/// guaranteed to pack `<= prev.score.work_tokens` tokens and cannot alter the winner of
/// `select_packed_prefill_candidate_index`, allowing `select_wide_prefill_for_class` to
/// skip invoking `plan_packed_prefill` (and its per-slot checkpoint quoting) on strictly
/// dominated larger buckets.
#[allow(clippy::too_many_arguments)]
fn is_packed_prefill_candidate_prunable(
    planned: &[PlannedPackedMeta],
    probe: PackedCandidateProbe,
    ready_lanes: usize,
    ready_tokens: usize,
    prefill_chunk_size: usize,
    joiner_cap: Option<usize>,
    max_all_prefill_lanes: usize,
    max_all_prefill_tokens: usize,
    has_any_prefill_spans: bool,
) -> bool {
    // Candidates are visited in ascending `(packed_token_capacity, batch_capacity)` order,
    // so every smaller shape that `probe` could serve as a stale-outlier witness for is
    // already present in `planned`.
    let acts_as_stale_witness = probe.duration_ns > 0
        && planned.iter().any(|p| {
            p.score.freshness == crate::scheduler::CostFreshness::Stale
                && p.score.duration_ns >= probe.duration_ns
                && p.score.packed_token_capacity <= probe.packed_token_capacity
                && p.score.batch_capacity <= probe.batch_capacity
                && (p.score.packed_token_capacity < probe.packed_token_capacity
                    || p.score.batch_capacity < probe.batch_capacity)
        });
    if acts_as_stale_witness {
        return false;
    }

    planned.iter().any(|prev| {
        if prev.kind != probe.kind
            || prev.score.packed_token_capacity > probe.packed_token_capacity
            || prev.score.batch_capacity > probe.batch_capacity
            || (prev.score.packed_token_capacity == probe.packed_token_capacity
                && prev.score.batch_capacity == probe.batch_capacity)
        {
            return false;
        }
        // Guarantee `probe` packs the exact same tokens (`<= prev.score.work_tokens`):
        // (a) `prev` already packed every ready prefill lane and token on this rank, OR
        // (b) `prev` shares the exact same `batch_capacity`, filled all `batch_capacity`
        //     lanes without hitting either `packed_token_capacity` or its per-lane
        //     `lane_limit` (with no atomic `prefill_spans` rounding and matching
        //     non-terminal compatibility flags).
        let covered_all_ready = prev.lanes >= max_all_prefill_lanes
            && prev.score.work_tokens >= max_all_prefill_tokens;
        let batch_limited_exact = !has_any_prefill_spans
            && prev.score.batch_capacity == probe.batch_capacity
            && prev.non_terminal == probe.non_terminal
            && prev.packed_non_terminal == probe.packed_non_terminal
            && prev.lanes == prev.score.batch_capacity
            && prev.score.work_tokens < prev.score.packed_token_capacity
            && prev.max_lane_tokens < prev.lane_limit;
        if !(covered_all_ready || batch_limited_exact) {
            return false;
        }
        let prev_in_capped_tier =
            joiner_cap.is_some_and(|cap| prev.score.work_tokens <= cap);
        let prev_comp_tier = packed_completion_tier(prev.kind, prev.completed_lanes);
        let tier_target_packed = if let Some(cap) = joiner_cap.filter(|_| prev_in_capped_tier) {
            ready_tokens.min(cap)
        } else {
            ready_tokens.min(prefill_chunk_size)
        };
        let any_same_tier_measured = planned.iter().any(|p| {
            p.score.duration_ns > 0
                && packed_completion_tier(p.kind, p.completed_lanes) == prev_comp_tier
                && joiner_cap
                    .is_none_or(|cap| (p.score.work_tokens <= cap) == prev_in_capped_tier)
        });
        if probe.duration_ns == 0 {
            // Unmeasured dominated shapes are never probed once any shape in the same
            // joiner-cap tier is measured; on pure cold start, `prev` also beats `probe`
            // for `cold_pos` once `prev` covers `(ready_lanes, tier_target_packed)`.
            any_same_tier_measured
                || (prev.score.batch_capacity >= ready_lanes
                    && prev.score.packed_token_capacity >= tier_target_packed)
        } else {
            // Measured `probe` with `work_tokens <= prev.work_tokens` and strictly larger
            // duration is strictly slower than `prev` in `work_tokens / duration_ns`.
            prev.score.duration_ns > 0 && probe.duration_ns > prev.score.duration_ns
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn select_wide_packed_prefill_pass(
    worker: &Worker<'_>,
    catalog: &DpEpCatalog,
    class: crate::execution::CollectiveClass,
    packed_indices: &[usize],
    prefill_chunk_size: usize,
    joiner_cap: Option<usize>,
    ready_lanes: usize,
    ready_tokens: usize,
    max_all_prefill_lanes: usize,
    max_all_prefill_tokens: usize,
    has_any_prefill_spans: bool,
) -> (
    Option<(PrefillProposal, crate::scheduler::PrefillProposalPlan)>,
    usize,
) {
    let mut candidates: Vec<&DpEpGraphInfo> = packed_indices
        .iter()
        .map(|&idx| &catalog.graphs[idx])
        .collect();
    candidates.sort_by_key(|g| {
        (
            g.packed_token_capacity,
            g.batch_capacity,
            g.token_capacity,
            g.index,
        )
    });
    let mut planned_entries: Vec<(&DpEpGraphInfo, crate::scheduler::PrefillProposalPlan)> =
        Vec::with_capacity(candidates.len());
    let mut planned_meta: Vec<PlannedPackedMeta> = Vec::with_capacity(candidates.len());
    let mut plan_calls = 0usize;
    worker.scheduler.with_checkpoint_planning_scope(|| {
        for info in candidates {
            let Some((probe_duration_ns, lane_limit, non_terminal, packed_non_terminal)) =
                worker.scheduler.packed_prefill_shape_probe(
                    info.kind,
                    info.batch_capacity,
                    info.token_capacity,
                    info.packed_token_capacity,
                )
            else {
                continue;
            };
            let probe = PackedCandidateProbe {
                kind: info.kind,
                batch_capacity: info.batch_capacity,
                packed_token_capacity: info.packed_token_capacity,
                duration_ns: probe_duration_ns,
                non_terminal,
                packed_non_terminal,
            };
            if is_packed_prefill_candidate_prunable(
                &planned_meta,
                probe,
                ready_lanes,
                ready_tokens,
                prefill_chunk_size,
                joiner_cap,
                max_all_prefill_lanes,
                max_all_prefill_tokens,
                has_any_prefill_spans,
            ) {
                continue;
            }
            plan_calls += 1;
            if let Some(plan) = worker.scheduler.plan_packed_prefill_for_proposal(
                info.kind,
                info.batch_capacity,
                info.token_capacity,
                info.packed_token_capacity,
            ) && plan.lanes().len() >= 2
            {
                let work_tokens: usize = plan.lanes().iter().map(|l| l.tokens).sum();
                if work_tokens > 0 {
                    let max_lane_tokens = plan.lanes().iter().map(|l| l.tokens).max().unwrap_or(0);
                    let lanes = plan.lanes().len();
                    let completed_lanes = worker.scheduler.prefill_plan_completed_lanes(&plan);
                    let score = PackedPrefillCandidateScore {
                        graph_index: info.index,
                        batch_capacity: info.batch_capacity,
                        packed_token_capacity: info.packed_token_capacity,
                        lanes,
                        work_tokens,
                        duration_ns: plan.estimated_duration_ns(),
                        freshness: plan.cost_freshness(),
                    };
                    let meta = PlannedPackedMeta {
                        kind: info.kind,
                        score,
                        lanes,
                        completed_lanes,
                        max_lane_tokens,
                        lane_limit,
                        non_terminal,
                        packed_non_terminal,
                    };
                    planned_entries.push((info, plan));
                    planned_meta.push(meta);
                }
            }
        }
    });
    if planned_meta.is_empty() {
        return (None, plan_calls);
    }
    let single_indices = catalog.single_prefill_indices_for_class(class);
    let single_tail_ns = |tokens: usize| -> Option<u64> {
        let g = single_indices
            .iter()
            .map(|&idx| &catalog.graphs[idx])
            .find(|g| g.token_capacity >= tokens)
            .or_else(|| single_indices.last().map(|&idx| &catalog.graphs[idx]))?;
        worker
            .scheduler
            .single_prefill_duration_ns(g.kind, g.token_capacity)
    };
    // 1. When active decode lanes impose `joiner_cap`, restrict packed selection to planned
    //    candidates whose actual live `work_tokens <= joiner_cap` (allowing wide short-suffix
    //    batches such as 32 x 31 = 992 tokens in `32x4096` while preventing `p=4096` packed
    //    graphs from bypassing `joiner_cap=2048` when a capped single-lane graph exists).
    let has_capped_single = joiner_cap.is_some_and(|cap| {
        single_indices
            .iter()
            .any(|&idx| catalog.graphs[idx].token_capacity <= cap)
    });
    let (tier_indices, tier_target_packed): (Vec<usize>, usize) = if let Some(cap) = joiner_cap {
        let capped_indices: Vec<usize> = planned_meta
            .iter()
            .enumerate()
            .filter(|(_, meta)| meta.score.work_tokens <= cap)
            .map(|(i, _)| i)
            .collect();
        if !capped_indices.is_empty() {
            (capped_indices, ready_tokens.min(cap))
        } else if has_capped_single {
            return (None, plan_calls);
        } else {
            (
                (0..planned_meta.len()).collect(),
                ready_tokens.min(prefill_chunk_size),
            )
        }
    } else {
        (
            (0..planned_meta.len()).collect(),
            ready_tokens.min(prefill_chunk_size),
        )
    };

    // 2. When `EncoderOnly` graphs exist for long non-terminal prompts, stratify packed
    //    `TerminalPrefill` shapes by completion tier (`completed >= 2` > `completed == 1`,
    //    rejecting `completed == 0` whenever a single-lane fallback exists). This lets wide
    //    mid-width packed shapes (`w=256..1024`) complete multi-lane warm bursts instead of
    //    losing to 0-completion compact shapes, while preventing non-completing cold slicing.
    let has_encoder_prefill = !catalog
        .single_prefill_indices_for_class(crate::execution::CollectiveClass::EncoderOnly)
        .is_empty();
    let active_indices: Vec<usize> = if class == crate::execution::CollectiveClass::FullMainOnly
        && has_encoder_prefill
    {
        let comp_ge2: Vec<usize> = tier_indices
            .iter()
            .copied()
            .filter(|&i| {
                planned_meta[i].kind != GraphKind::TerminalPrefill
                    || planned_meta[i].completed_lanes >= 2
            })
            .collect();
        if !comp_ge2.is_empty() {
            comp_ge2
        } else {
            let comp_ge1: Vec<usize> = tier_indices
                .iter()
                .copied()
                .filter(|&i| {
                    planned_meta[i].kind != GraphKind::TerminalPrefill
                        || planned_meta[i].completed_lanes >= 1
                })
                .collect();
            if !comp_ge1.is_empty() {
                comp_ge1
            } else if !single_indices.is_empty() {
                return (None, plan_calls);
            } else {
                tier_indices
            }
        }
    } else {
        tier_indices
    };

    let active_scores: Vec<PackedPrefillCandidateScore> = active_indices
        .iter()
        .map(|&i| planned_meta[i].score)
        .collect();
    let best_pos = select_packed_prefill_candidate_index(
        &active_scores,
        ready_lanes,
        tier_target_packed,
        ready_tokens,
        &single_tail_ns,
    )
    .map(|pos| active_indices[pos]);
    let selected = best_pos.map(|best_pos| {
        let (info, plan) = planned_entries.swap_remove(best_pos);
        let meta = planned_meta[best_pos];
        (
            PrefillProposal {
                graph_index: info.index,
                lanes: plan.lanes().len(),
                work_tokens: meta.score.work_tokens,
                packed: true,
            },
            plan,
        )
    });
    (selected, plan_calls)
}

/// Decides whether a multi-lane packed prefill proposal (`lanes >= 2`) should beat the best
/// single-lane prefill proposal for the same collective class / catalog family.
///
/// Compact short-window packed terminal graphs (for example `packed-terminal-prefill-*-w128-*`)
/// accelerate multi-request short-prompt bursts where several prompts finish in one wave.
/// Comparing packed against single-lane prevents two or more multi-kilotoken prompts from being
/// sliced into 128-token terminal chunks across dozens of waves when a single-lane graph advances
/// thousands of tokens in one launch.
fn should_prefer_packed_prefill_over_single(
    packed_kind: GraphKind,
    packed_work_tokens: usize,
    packed_completed_lanes: usize,
    packed_duration_ns: u64,
    single_work_tokens: usize,
    single_completed_lanes: usize,
    single_duration_ns: u64,
) -> bool {
    if packed_completed_lanes >= 2 && packed_completed_lanes > single_completed_lanes {
        return true;
    }
    if packed_kind == GraphKind::TerminalPrefill && packed_completed_lanes == 0 {
        return false;
    }
    if packed_work_tokens <= single_work_tokens {
        return false;
    }
    if packed_duration_ns > 0 && single_duration_ns > 0 {
        return u128::from(packed_work_tokens as u64) * u128::from(single_duration_ns)
            >= u128::from(single_work_tokens as u64) * u128::from(packed_duration_ns);
    }
    true
}

fn select_packed_or_single_prefill(
    worker: &Worker<'_>,
    catalog: &DpEpCatalog,
    packed: Option<(PrefillProposal, crate::scheduler::PrefillProposalPlan)>,
    packed_completed: usize,
    single: Option<(PrefillProposal, crate::scheduler::PrefillProposalPlan)>,
) -> Option<(PrefillProposal, crate::scheduler::PrefillProposalPlan)> {
    match (packed, single) {
        (Some(p), None) => Some(p),
        (None, Some(s)) => Some(s),
        (None, None) => None,
        (Some((p_prop, p_plan)), Some((s_prop, s_plan))) => {
            let s_completed = worker.scheduler.prefill_plan_completed_lanes(&s_plan);
            let p_kind = catalog.graph(p_prop.graph_index).kind;
            if should_prefer_packed_prefill_over_single(
                p_kind,
                p_prop.work_tokens,
                packed_completed,
                p_plan.estimated_duration_ns(),
                s_prop.work_tokens,
                s_completed,
                s_plan.estimated_duration_ns(),
            ) {
                Some((p_prop, p_plan))
            } else {
                Some((s_prop, s_plan))
            }
        }
    }
}

fn select_wide_prefill_for_class(
    worker: &Worker<'_>,
    catalog: &DpEpCatalog,
    summary: crate::scheduler::DpEpReadySummary,
    class: crate::execution::CollectiveClass,
) -> Option<(PrefillProposal, crate::scheduler::PrefillProposalPlan)> {
    worker.scheduler.with_checkpoint_planning_scope(|| {
        // Apply `WIDE_JOINER_PREFILL_CHUNK_CAP` when active decoders match or exceed
        // queued prefill lanes, protecting decode ITL and preserving `ep_hetero_recv_tokens`
        // headroom for `HeteroSplit` overlap. Lift the cap to full `prefill_chunk_size`
        // when queued prefills outnumber decoders (cold arrival storm) or when >= 2
        // `EncoderOnly` lanes queue on this rank (continuous cold churn, where `EncoderOnly`
        // cannot overlap sibling decoders anyway).
        let encoder_backlog = class == crate::execution::CollectiveClass::EncoderOnly
            && summary.ready_encoder_prefill_lanes >= WIDE_ENCODER_BACKLOG_UNCAP_LANES;
        let joiner_active = summary.ready_decode_lanes > 0
            && summary.ready_decode_lanes >= summary.ready_prefill_lanes
            && !encoder_backlog;
        let joiner_cap = if joiner_active {
            worker
                .config
                .limits
                .prefill_chunk_size
                .min(WIDE_JOINER_PREFILL_CHUNK_CAP)
        } else {
            worker.config.limits.prefill_chunk_size
        };

        // 1. Evaluate multi-lane packed prefill of this collective class when >= 2 compatible
        //    lanes fit a declared packed prefill graph. Short-circuit immediately when packed
        //    completes >= 2 lanes in one wave; otherwise compare against single-lane prefill so
        //    compact short-window packed graphs never slice long prompts into tiny chunks.
        let mut packed_candidate: Option<(PrefillProposal, crate::scheduler::PrefillProposalPlan)> =
            None;
        let mut packed_completed = 0usize;
        let packed_indices = catalog.packed_prefill_indices_for_class(class);
        if !packed_indices.is_empty() && summary.ready_prefill_lanes >= 2 {
            let max_all_prefill_lanes =
                summary.ready_terminal_prefill_lanes + summary.ready_encoder_prefill_lanes;
            let max_all_prefill_tokens =
                summary.ready_terminal_prefill_tokens + summary.ready_encoder_prefill_tokens;
            let (ready_lanes, ready_tokens) = match class {
                crate::execution::CollectiveClass::FullMainOnly => {
                    (max_all_prefill_lanes, max_all_prefill_tokens)
                }
                crate::execution::CollectiveClass::EncoderOnly => (
                    summary.ready_encoder_prefill_lanes,
                    summary.ready_encoder_prefill_tokens,
                ),
                _ => (0, 0),
            };
            if ready_lanes >= 2 {
                let has_any_prefill_spans = worker.scheduler.has_any_prefill_spans();
                let (selected, _) = select_wide_packed_prefill_pass(
                    worker,
                    catalog,
                    class,
                    packed_indices,
                    worker.config.limits.prefill_chunk_size,
                    joiner_active.then_some(joiner_cap),
                    ready_lanes,
                    ready_tokens,
                    max_all_prefill_lanes,
                    max_all_prefill_tokens,
                    has_any_prefill_spans,
                );
                if let Some((prop, plan)) = selected {
                    packed_completed = worker.scheduler.prefill_plan_completed_lanes(&plan);
                    if packed_completed >= 2 {
                        return Some((prop, plan));
                    }
                    packed_candidate = Some((prop, plan));
                }
            }
        }

        // 2. Single-lane prefill within this collective class. When active decode lanes exist
        //    and a graph <= joiner_cap is declared, restrict single-lane selection to capped
        //    graphs first and fall back to uncapped indices only if no capped graph can plan.
        let mut single_candidate: Option<(PrefillProposal, crate::scheduler::PrefillProposalPlan)> =
            None;
        let indices = catalog.single_prefill_indices_for_class(class);
        if !indices.is_empty() {
            let class_target_tokens = match class {
                crate::execution::CollectiveClass::FullMainOnly => {
                    summary.max_terminal_single_prefill_tokens
                }
                crate::execution::CollectiveClass::EncoderOnly => {
                    summary.max_encoder_single_prefill_tokens
                }
                _ => 0,
            };
            let raw_target_tokens = if class_target_tokens > 0 {
                class_target_tokens
            } else {
                summary.max_single_prefill_tokens
            };
            let capped_end = if joiner_active {
                indices.partition_point(|&idx| catalog.graphs[idx].token_capacity <= joiner_cap)
            } else {
                0
            };
            let single_passes: &[(&[usize], usize)] = if capped_end > 0 && capped_end < indices.len()
            {
                &[
                    (&indices[..capped_end], raw_target_tokens.min(joiner_cap)),
                    (indices, raw_target_tokens),
                ]
            } else if capped_end == indices.len() && joiner_active {
                &[(indices, raw_target_tokens.min(joiner_cap))]
            } else {
                &[(indices, raw_target_tokens)]
            };
            for &(pass_indices, target_tokens) in single_passes {
                let raw_pos = pass_indices
                    .partition_point(|&idx| catalog.graphs[idx].token_capacity < target_tokens);
                let probe_pos = if raw_pos < pass_indices.len() {
                    raw_pos
                } else {
                    let max_cap = catalog.graphs[*pass_indices.last().unwrap()].token_capacity;
                    pass_indices.partition_point(|&idx| catalog.graphs[idx].token_capacity < max_cap)
                };
                let probe_info = &catalog.graphs[pass_indices[probe_pos]];
                let mut best: Option<(usize, usize, usize, crate::scheduler::PrefillProposalPlan)> =
                    None;
                if let Some(plan) = worker
                    .scheduler
                    .plan_single_prefill_for_proposal(probe_info.kind, probe_info.token_capacity)
                {
                    let work = plan.lanes()[0].tokens;
                    if work >= target_tokens.min(probe_info.token_capacity) {
                        single_candidate = Some((
                            PrefillProposal {
                                graph_index: probe_info.index,
                                lanes: 1,
                                work_tokens: work,
                                packed: false,
                            },
                            plan,
                        ));
                        break;
                    }
                    best = Some((probe_pos, probe_info.index, work, plan));
                }
                for (pos, &idx) in pass_indices.iter().enumerate() {
                    if pos == probe_pos {
                        continue;
                    }
                    let info = &catalog.graphs[idx];
                    if let Some(plan) = worker
                        .scheduler
                        .plan_single_prefill_for_proposal(info.kind, info.token_capacity)
                    {
                        let work = plan.lanes()[0].tokens;
                        if best.as_ref().is_none_or(|&(best_pos, _, best_work, _)| {
                            work > best_work || (work == best_work && pos < best_pos)
                        }) {
                            best = Some((pos, info.index, work, plan));
                        }
                        if work >= target_tokens {
                            break;
                        }
                    }
                }
                if let Some((_, graph_index, work_tokens, plan)) = best {
                    single_candidate = Some((
                        PrefillProposal {
                            graph_index,
                            lanes: 1,
                            work_tokens,
                            packed: false,
                        },
                        plan,
                    ));
                    break;
                }
            }
        }
        select_packed_or_single_prefill(
            worker,
            catalog,
            packed_candidate,
            packed_completed,
            single_candidate,
        )
    })
}

fn select_wide_prefill_proposals(
    worker: &Worker<'_>,
    catalog: &DpEpCatalog,
    summary: crate::scheduler::DpEpReadySummary,
) -> (
    Option<PrefillProposal>,
    Option<PrefillProposal>,
    CachedPrefillPlans,
) {
    use crate::execution::CollectiveClass;
    let mut cached = CachedPrefillPlans::default();
    if summary.ready_terminal_prefill_lanes > 0 && summary.ready_encoder_prefill_lanes > 0 {
        let full_main =
            select_wide_prefill_for_class(worker, catalog, summary, CollectiveClass::FullMainOnly);
        let encoder =
            select_wide_prefill_for_class(worker, catalog, summary, CollectiveClass::EncoderOnly);
        match (full_main, encoder) {
            (Some((fm_prop, fm_plan)), Some((enc_prop, enc_plan))) => {
                cached.primary = Some((fm_prop.graph_index, fm_plan));
                cached.alt = Some((enc_prop.graph_index, enc_plan));
                (Some(fm_prop), Some(enc_prop), cached)
            }
            (Some((prop, plan)), None) | (None, Some((prop, plan))) => {
                cached.primary = Some((prop.graph_index, plan));
                (Some(prop), None, cached)
            }
            (None, None) => (None, None, cached),
        }
    } else if summary.ready_encoder_prefill_lanes > 0 && summary.ready_terminal_prefill_lanes == 0 {
        let chosen =
            select_wide_prefill_for_class(worker, catalog, summary, CollectiveClass::EncoderOnly)
                .or_else(|| {
                    select_wide_prefill_for_class(
                        worker,
                        catalog,
                        summary,
                        CollectiveClass::FullMainOnly,
                    )
                });
        if let Some((prop, plan)) = chosen {
            cached.primary = Some((prop.graph_index, plan));
            (Some(prop), None, cached)
        } else {
            (None, None, cached)
        }
    } else {
        let chosen =
            select_wide_prefill_for_class(worker, catalog, summary, CollectiveClass::FullMainOnly)
                .or_else(|| {
                    select_wide_prefill_for_class(
                        worker,
                        catalog,
                        summary,
                        CollectiveClass::EncoderOnly,
                    )
                });
        if let Some((prop, plan)) = chosen {
            cached.primary = Some((prop.graph_index, plan));
            (Some(prop), None, cached)
        } else {
            (None, None, cached)
        }
    }
}

fn select_best_prefill_proposal_family(
    worker: &Worker<'_>,
    catalog: &DpEpCatalog,
    summary: crate::scheduler::DpEpReadySummary,
    narrow: bool,
) -> Option<(PrefillProposal, crate::scheduler::PrefillProposalPlan)> {
    // 1. Evaluate multi-lane packed prefill when >= 2 non-scored prefill lanes fit a
    //    declared packed prefill graph. Short-circuit when packed completes >= 2 lanes;
    //    otherwise compare against single-lane prefill so compact short-window packed graphs
    //    (e.g. `narrow-packed-terminal-prefill-*-w128-*`) do not slice multi-kilotoken prompts.
    let mut best_packed: Option<(PrefillProposal, crate::scheduler::PrefillProposalPlan)> = None;
    let mut best_packed_completed = 0usize;
    if summary.ready_prefill_lanes >= 2 {
        for kind in [GraphKind::TerminalPrefill, GraphKind::Prefill] {
            let narrow_packed: Vec<usize> = if narrow {
                catalog
                    .narrow_indices
                    .iter()
                    .copied()
                    .filter(|&idx| {
                        let g = &catalog.graphs[idx];
                        g.packed_prefill && g.kind == kind
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let indices = if narrow {
                narrow_packed.as_slice()
            } else {
                catalog.packed_prefill_indices_for(kind)
            };
            if indices.is_empty() {
                continue;
            }
            let has_standalone_packed_prefill = if narrow {
                kind == GraphKind::Prefill
                    && indices.iter().any(|&idx| {
                        let g = &catalog.graphs[idx];
                        !catalog.narrow_indices.iter().any(|&twin_idx| {
                            let twin = &catalog.graphs[twin_idx];
                            twin.packed_prefill
                                && twin.kind == GraphKind::TerminalPrefill
                                && twin.batch_capacity == g.batch_capacity
                                && twin.token_capacity == g.token_capacity
                                && twin.packed_token_capacity == g.packed_token_capacity
                        })
                    })
            } else {
                catalog.has_standalone_packed_prefill
            };
            let (ready_lanes, ready_tokens) =
                if kind == GraphKind::TerminalPrefill || has_standalone_packed_prefill {
                    (
                        summary.ready_terminal_prefill_lanes + summary.ready_encoder_prefill_lanes,
                        summary.ready_terminal_prefill_tokens
                            + summary.ready_encoder_prefill_tokens,
                    )
                } else {
                    (
                        summary.ready_encoder_prefill_lanes,
                        summary.ready_encoder_prefill_tokens,
                    )
                };
            if ready_lanes < 2 {
                continue;
            }
            let candidates = || indices.iter().map(|&idx| &catalog.graphs[idx]);
            let chosen = candidates()
                .filter(|g| {
                    g.batch_capacity >= ready_lanes && g.packed_token_capacity >= ready_tokens
                })
                .min_by_key(|g| (g.packed_token_capacity, g.batch_capacity, g.index))
                .or_else(|| {
                    candidates()
                        .filter(|g| {
                            g.packed_token_capacity
                                >= ready_tokens.min(worker.config.limits.prefill_chunk_size)
                        })
                        .max_by_key(|g| (g.batch_capacity, g.packed_token_capacity))
                })
                .or_else(|| {
                    candidates().max_by_key(|g| (g.packed_token_capacity, g.batch_capacity))
                });
            if let Some(info) = chosen
                && let Some(plan) = worker.scheduler.plan_packed_prefill_for_proposal(
                    info.kind,
                    info.batch_capacity,
                    info.token_capacity,
                    info.packed_token_capacity,
                )
                && plan.lanes().len() >= 2
            {
                let work_tokens: usize = plan.lanes().iter().map(|l| l.tokens).sum();
                let completed = worker.scheduler.prefill_plan_completed_lanes(&plan);
                let cand = PrefillProposal {
                    graph_index: info.index,
                    lanes: plan.lanes().len(),
                    work_tokens,
                    packed: true,
                };
                if best_packed.as_ref().is_none_or(|(b, _)| {
                    (completed, cand.work_tokens, cand.lanes)
                        > (best_packed_completed, b.work_tokens, b.lanes)
                }) {
                    best_packed_completed = completed;
                    best_packed = Some((cand, plan));
                }
            }
        }
        if best_packed_completed >= 2 {
            return best_packed;
        }
    }

    // 2. Single-lane prefill: partition candidates by collective class (`FullMainOnly`,
    //    which includes both `TerminalPrefill` and standalone `Prefill` shapes with no
    //    terminal twin, versus `EncoderOnly` `Prefill` shapes). ScoredPrefill is rejected
    //    at DP-EP admission because zero-live idle peers do not stage prompt_target_tokens.
    let classes: &[(crate::execution::CollectiveClass, usize)] =
        if summary.ready_encoder_prefill_lanes > 0 && summary.ready_terminal_prefill_lanes == 0 {
            &[
                (
                    crate::execution::CollectiveClass::EncoderOnly,
                    summary.max_encoder_single_prefill_tokens,
                ),
                (
                    crate::execution::CollectiveClass::FullMainOnly,
                    summary.max_terminal_single_prefill_tokens,
                ),
            ]
        } else {
            &[
                (
                    crate::execution::CollectiveClass::FullMainOnly,
                    summary.max_terminal_single_prefill_tokens,
                ),
                (
                    crate::execution::CollectiveClass::EncoderOnly,
                    summary.max_encoder_single_prefill_tokens,
                ),
            ]
        };

    let mut single_candidate: Option<(PrefillProposal, crate::scheduler::PrefillProposalPlan)> =
        None;
    for &(class, class_target_tokens) in classes {
        let target_tokens = if class_target_tokens > 0 {
            class_target_tokens
        } else {
            summary.max_single_prefill_tokens
        };
        let mut narrow_single: Vec<usize> = if narrow {
            catalog
                .narrow_indices
                .iter()
                .copied()
                .filter(|&idx| {
                    let g = &catalog.graphs[idx];
                    g.kind.is_prefill()
                        && g.kind != GraphKind::ScoredPrefill
                        && g.batch_capacity == 1
                        && !g.packed_prefill
                        && g.collective_class == class
                })
                .collect()
        } else {
            Vec::new()
        };
        if narrow {
            narrow_single.sort_by_key(|&idx| (catalog.graphs[idx].token_capacity, idx));
        }
        let indices = if narrow {
            narrow_single.as_slice()
        } else {
            catalog.single_prefill_indices_for_class(class)
        };
        if indices.is_empty() {
            continue;
        }
        // Probe the first sorted bucket covering `target_tokens` (or the first largest bucket
        // when `target_tokens` exceeds the catalog max) so the common case plans once instead
        // of allocating a `ScheduledPlan` and checkpoints for every smaller/larger bucket.
        let raw_pos =
            indices.partition_point(|&idx| catalog.graphs[idx].token_capacity < target_tokens);
        let probe_pos = if raw_pos < indices.len() {
            raw_pos
        } else {
            let max_cap = catalog.graphs[*indices.last().unwrap()].token_capacity;
            indices.partition_point(|&idx| catalog.graphs[idx].token_capacity < max_cap)
        };
        let probe_info = &catalog.graphs[indices[probe_pos]];
        let mut best: Option<(usize, usize, usize, crate::scheduler::PrefillProposalPlan)> = None;
        if let Some(plan) = worker
            .scheduler
            .plan_single_prefill_for_proposal(probe_info.kind, probe_info.token_capacity)
        {
            let work = plan.lanes()[0].tokens;
            if work >= target_tokens.min(probe_info.token_capacity) {
                single_candidate = Some((
                    PrefillProposal {
                        graph_index: probe_info.index,
                        lanes: 1,
                        work_tokens: work,
                        packed: false,
                    },
                    plan,
                ));
                break;
            }
            best = Some((probe_pos, probe_info.index, work, plan));
        }
        for (pos, &idx) in indices.iter().enumerate() {
            if pos == probe_pos {
                continue;
            }
            let info = &catalog.graphs[idx];
            if let Some(plan) = worker
                .scheduler
                .plan_single_prefill_for_proposal(info.kind, info.token_capacity)
            {
                let work = plan.lanes()[0].tokens;
                if best.as_ref().is_none_or(|&(best_pos, _, best_work, _)| {
                    work > best_work || (work == best_work && pos < best_pos)
                }) {
                    best = Some((pos, info.index, work, plan));
                }
                if work >= target_tokens {
                    break;
                }
            }
        }
        if let Some((_, graph_index, work_tokens, plan)) = best {
            single_candidate = Some((
                PrefillProposal {
                    graph_index,
                    lanes: 1,
                    work_tokens,
                    packed: false,
                },
                plan,
            ));
            break;
        }
    }
    select_packed_or_single_prefill(
        worker,
        catalog,
        best_packed,
        best_packed_completed,
        single_candidate,
    )
}

fn hetero_action_compute_tokens(catalog: &DpEpCatalog, action: DpEpRankAction) -> usize {
    match action {
        DpEpRankAction::Prefill { graph_index, .. } => {
            let info = catalog.graph(graph_index);
            if info.packed_prefill {
                info.packed_token_capacity
            } else {
                info.token_capacity
            }
        }
        DpEpRankAction::Decode { graph_index }
        | DpEpRankAction::SpecWidthOne { graph_index } => {
            let info = catalog.graph(graph_index);
            info.packed_token_capacity
                .max(info.batch_capacity.saturating_mul(info.token_capacity))
        }
        DpEpRankAction::SplitVerify { verify_budget } => verify_budget,
        DpEpRankAction::ZeroLive { .. } => 0,
    }
}

/// Returns `true` when `actions[rank]` is not dominated by a strictly larger peer graph in the
/// same heterogeneous collective wave.
///
/// In a heterogeneous DP-EP wave, every MoE all-to-all layer synchronizes all ranks, so a rank
/// running a smaller graph (e.g. `16x2048`, `8x1024`, or `Decode`/`SpecWidthOne`) alongside a
/// peer running `32x4096` or `prefill4096` measures the straggler peer's GPU duration. Feeding
/// that stretched timing into `scheduler.costs` would poison the smaller shape's EMA.
fn hetero_action_should_observe_cost(
    catalog: &DpEpCatalog,
    actions: &[DpEpRankAction],
    rank: usize,
) -> bool {
    let Some(&local_action) = actions.get(rank) else {
        return false;
    };
    let local = hetero_action_compute_tokens(catalog, local_action);
    if local == 0 {
        return false;
    }
    let peer_max = actions
        .iter()
        .enumerate()
        .filter(|&(r, _)| r != rank)
        .map(|(_, &act)| hetero_action_compute_tokens(catalog, act))
        .max()
        .unwrap_or(0);
    local >= peer_max
}

fn execute_active_single_phase_hetero<B: RankBackend>(
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    graph_index: usize,
    plan: &ScheduledPlan,
    observe_cost_timing: bool,
) -> Result<()> {
    worker.suppress_cost_observation = !observe_cost_timing;
    let result = execute_active_single_phase(worker, backend, coordinator, graph_index, plan);
    worker.suppress_cost_observation = false;
    result
}

fn execute_hetero_action<B: RankBackend>(
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    action: DpEpRankAction,
    cached_prefill_plans: &mut CachedPrefillPlans,
) -> Result<(bool, bool)> {
    execute_hetero_action_with_cost_observation(
        worker,
        backend,
        coordinator,
        action,
        cached_prefill_plans,
        true,
    )
}

fn execute_hetero_action_with_cost_observation<B: RankBackend>(
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    action: DpEpRankAction,
    cached_prefill_plans: &mut CachedPrefillPlans,
    observe_cost_timing: bool,
) -> Result<(bool, bool)> {
    let catalog = coordinator.catalog();
    match action {
        DpEpRankAction::Prefill {
            graph_index,
            packed,
        } => {
            let plan = cached_prefill_plans
                .take_for_graph(graph_index, &worker.scheduler)
                .or_else(|| {
                    let info = catalog.graph(graph_index);
                    if packed {
                        worker.scheduler.plan_packed_prefill(
                            info.kind,
                            info.batch_capacity,
                            info.token_capacity,
                            info.packed_token_capacity,
                        )
                    } else {
                        worker
                            .scheduler
                            .plan_single_prefill(info.kind, info.token_capacity)
                    }
                });
            if let Some(plan) = plan {
                execute_active_single_phase_hetero(
                    worker,
                    backend,
                    coordinator,
                    graph_index,
                    &plan,
                    observe_cost_timing,
                )?;
                Ok((true, false))
            } else {
                execute_zero_live(worker, backend, coordinator, graph_index)?;
                Ok((false, false))
            }
        }
        DpEpRankAction::Decode { graph_index } => {
            let info = catalog.graph(graph_index);
            if let Some(plan) = worker.scheduler.plan_decode_shape(info.batch_capacity) {
                execute_active_single_phase_hetero(
                    worker,
                    backend,
                    coordinator,
                    graph_index,
                    &plan,
                    observe_cost_timing,
                )?;
                Ok((false, true))
            } else {
                execute_zero_live(worker, backend, coordinator, graph_index)?;
                Ok((false, false))
            }
        }
        DpEpRankAction::SpecWidthOne { graph_index } => {
            let info = catalog.graph(graph_index);
            if let Some(plan) = worker.scheduler.plan_speculative_shape(
                info.batch_capacity,
                1,
                info.draft_tokens,
                info.packed_token_capacity,
            ) {
                execute_active_single_phase_hetero(
                    worker,
                    backend,
                    coordinator,
                    graph_index,
                    &plan,
                    observe_cost_timing,
                )?;
                Ok((false, true))
            } else {
                execute_zero_live(worker, backend, coordinator, graph_index)?;
                Ok((false, false))
            }
        }
        DpEpRankAction::SplitVerify { .. } => {
            Err("SplitVerify action requires two-phase HeteroSplit wave execution".into())
        }
        DpEpRankAction::ZeroLive { graph_index } => {
            execute_zero_live(worker, backend, coordinator, graph_index)?;
            Ok((false, false))
        }
    }
}

enum PreStagedHeteroPhase2 {
    Active {
        graph_index: usize,
        plan: ScheduledPlan,
        fence: Fence,
        requires_empty_queue: bool,
        blocks_following: bool,
        outcome: (bool, bool),
    },
    ZeroLive {
        graph_index: usize,
    },
}

/// Resolves, commits, and packs a non-`SplitVerify` rank's Phase-2 `HeteroSplit` graph
/// while Phase-1 `ZeroLive(proposal_graph)` executes on the GPU.
///
/// Safety / ordering invariants:
/// - Phase-1 `ZeroLive` does not mutate `worker.scheduler`, so `worker.scheduler.submissions`
///   is empty here.
/// - `submit_staged_backend` already copied Phase-1 zero-live uploads into the backend's
///   frame staging buffer and advanced `backend.next_fence()`, leaving `worker.inputs` free
///   and `backend.next_fence()` equal to the exact fence Phase 2 will submit.
/// - Phase-1 polling runs `poll_until_fence` only, so neither `worker.inputs` nor
///   `worker.scheduler` is touched between pre-staging and Phase-2 submission.
fn prestage_hetero_phase2<B: RankBackend>(
    worker: &mut Worker<'_>,
    backend: &B,
    coordinator: &DpEpCoordinator,
    action: DpEpRankAction,
    cached_prefill_plans: &mut CachedPrefillPlans,
) -> Result<PreStagedHeteroPhase2> {
    let catalog = coordinator.catalog();
    let (graph_index, plan, outcome) = match action {
        DpEpRankAction::Prefill {
            graph_index,
            packed,
        } => {
            let plan = cached_prefill_plans
                .take_for_graph(graph_index, &worker.scheduler)
                .or_else(|| {
                    let info = catalog.graph(graph_index);
                    if packed {
                        worker.scheduler.plan_packed_prefill(
                            info.kind,
                            info.batch_capacity,
                            info.token_capacity,
                            info.packed_token_capacity,
                        )
                    } else {
                        worker
                            .scheduler
                            .plan_single_prefill(info.kind, info.token_capacity)
                    }
                });
            (graph_index, plan, (true, false))
        }
        DpEpRankAction::Decode { graph_index } => {
            let info = catalog.graph(graph_index);
            let plan = worker.scheduler.plan_decode_shape(info.batch_capacity);
            (graph_index, plan, (false, true))
        }
        DpEpRankAction::SpecWidthOne { graph_index } => {
            let info = catalog.graph(graph_index);
            let plan = worker.scheduler.plan_speculative_shape(
                info.batch_capacity,
                1,
                info.draft_tokens,
                info.packed_token_capacity,
            );
            (graph_index, plan, (false, true))
        }
        DpEpRankAction::ZeroLive { graph_index } => (graph_index, None, (false, false)),
        DpEpRankAction::SplitVerify { .. } => {
            return Err("SplitVerify action cannot use non-SplitVerify Phase-2 pre-staging".into());
        }
    };

    if let Some(plan) = plan {
        worker
            .scheduler
            .advance_to(super::super::observation::monotonic_ns())?;
        validate_sampling_admissions(&plan, &worker.admissions)?;
        let fence = backend.next_fence()?;
        worker.scheduler.commit(&plan, fence)?;
        {
            let inputs = worker
                .inputs
                .as_mut()
                .expect("worker inputs initialized before submission");
            crate::model::pack_inputs_for_graph(
                inputs,
                worker.config,
                &worker.scheduler,
                &plan,
                &worker.admissions,
                graph_index,
            )?;
        }
        let requires_empty_queue = worker.scheduler.plan_requires_empty_queue(&plan);
        let blocks_following = worker.scheduler.submitted_step(fence)?.requires_feedback;
        Ok(PreStagedHeteroPhase2::Active {
            graph_index,
            plan,
            fence,
            requires_empty_queue,
            blocks_following,
            outcome,
        })
    } else {
        let inputs = worker
            .inputs
            .as_mut()
            .expect("worker inputs initialized before zero-live submission");
        inputs.pack_zero_live(graph_index, worker.config)?;
        Ok(PreStagedHeteroPhase2::ZeroLive { graph_index })
    }
}

fn execute_prestaged_hetero_phase2<B: RankBackend>(
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    prestaged: PreStagedHeteroPhase2,
) -> Result<(bool, bool)> {
    match prestaged {
        PreStagedHeteroPhase2::Active {
            graph_index,
            plan,
            fence,
            requires_empty_queue,
            blocks_following,
            outcome,
        } => {
            let current_fence = backend.next_fence()?;
            if current_fence != fence {
                return Err(Error::execution(
                    ExecutionError::State,
                    format!(
                        "pre-staged HeteroSplit Phase-2 fence {:?} diverged from backend fence {:?}",
                        fence, current_fence
                    ),
                ));
            }
            submit_staged_backend(
                worker,
                backend,
                coordinator,
                graph_index,
                Some(&plan),
                fence,
                requires_empty_queue,
                blocks_following,
                true,
            )?;
            observe_submission(worker.metrics, &worker.scheduler, &plan, backend.outstanding())?;
            worker.metrics.scheduler_trace.submitted(
                super::super::observation::monotonic_ns(),
                graph_index,
                &plan,
                blocks_following,
            );
            let completion = poll_until_fence(backend, fence, coordinator, worker.metrics)?;
            let kind = backend.manifest().graphs[completion.graph_index].kind;
            worker.complete_with_metrics(kind, completion, true)?;
            Ok(outcome)
        }
        PreStagedHeteroPhase2::ZeroLive { graph_index } => {
            let fence = backend.next_fence()?;
            submit_staged_backend(
                worker,
                backend,
                coordinator,
                graph_index,
                None,
                fence,
                true,
                true,
                false,
            )?;
            let completion = poll_until_fence(backend, fence, coordinator, worker.metrics)?;
            worker.check_async_transfers()?;
            for record in completion.records.iter() {
                if record.status == 3 {
                    return Err(ExecutionError::Device {
                        code: record.error_code,
                    }
                    .into());
                }
            }
            Ok((false, false))
        }
    }
}

struct PreStagedHeteroSplitVerify {
    verify_plan: ScheduledPlan,
    verify_fence: Fence,
    agreed: DpEpVerifyEntry,
    prop_completion: FrameCompletion,
    confidence: Vec<Vec<f32>>,
    requires_empty_queue: bool,
    blocks_following: bool,
    /// When `Some`, runs retrospective causal auditing in Phase-2 GPU shadow (after Phase-2
    /// verify submission and before `poll_until_fence(verify_fence)`):
    /// `(prop_plan, verify_budget, prefill_floor_ns, prefill_wave_ns)`.
    retro_audit: Option<(ScheduledPlan, usize, Option<u64>, Option<u64>)>,
}

#[allow(clippy::too_many_arguments)]
fn execute_hetero_split_wave<B: RankBackend>(
    rank: usize,
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    batch_capacity: usize,
    token_capacity: usize,
    draft_tokens: usize,
    proposal_graph: usize,
    action: DpEpRankAction,
    cached_prefill_plans: &mut CachedPrefillPlans,
    packed_grammar_scratch: &mut PackedGrammarScratch,
) -> Result<(bool, bool)> {
    let ladder = coordinator
        .catalog()
        .split_ladder(false, batch_capacity, token_capacity, draft_tokens)
        .ok_or("elected wide hetero-split speculative ladder is absent from catalog")?;
    let max_packed = ladder.max_packed_token_capacity();

    // Phase 1: Lockstep homogeneous `proposal_graph` (`DraftOnly` collective):
    // `SplitVerify` riders draft live while prefill/decode/idle peers run zero-live and
    // overlap Phase-2 staging (`commit` + `pack_inputs_for_graph`) behind Phase-1 GPU execution.
    let mut prestaged_phase2: Option<PreStagedHeteroPhase2> = None;
    let phase1 = (|| -> Result<Option<PreStagedHeteroSplitVerify>> {
        if let DpEpRankAction::SplitVerify { verify_budget } = action {
            worker
                .scheduler
                .advance_to(super::super::observation::monotonic_ns())?;
            if let Some(mut plan) = worker.scheduler.plan_speculative_shape(
                batch_capacity,
                token_capacity,
                draft_tokens,
                max_packed,
            ) {
                validate_sampling_admissions(&plan, &worker.admissions)?;
                worker.scheduler.prepare_step_pages(&mut plan)?;
                let fence = backend.next_fence()?;
                {
                    let inputs = worker
                        .inputs
                        .as_mut()
                        .expect("worker inputs initialized before submission");
                    crate::model::pack_inputs_for_graph_with_packed_grammar(
                        inputs,
                        worker.config,
                        &worker.scheduler,
                        &plan,
                        &worker.admissions,
                        proposal_graph,
                        &[],
                    )?;
                }
                submit_staged_backend(
                    worker,
                    backend,
                    coordinator,
                    proposal_graph,
                    Some(&plan),
                    fence,
                    true,
                    true,
                    false,
                )?;

                // Predict Phase 2's verifier before Phase 1 completes (single eligible rung /
                // ceiling cap, or settled multi-rung causal election via `predict_hetero_prestage`):
                // - Unmasked or draft-independent waves overlap Phase-2 `retarget + commit + pack`
                //   in Phase-1 GPU shadow (`prestage_hetero_phase2` mirror).
                // - Draft-dependent grammar-masked waves bypass midpoint causal-matrix bidding,
                //   stage `packed_grammar_mask` immediately once Phase 1 returns drafts, and run
                //   retrospective causal auditing in Phase-2 GPU shadow.
                let has_any_constrained_lane = plan.lanes.iter().any(|lane| {
                    worker
                        .admissions
                        .get(lane.request.slot as usize)
                        .and_then(Option::as_ref)
                        .is_some_and(|admission| admission.grammar.mask().is_some())
                });
                let has_draft_dependent_lane = plan
                    .lanes
                    .iter()
                    .any(|lane| lane_has_draft_dependent_grammar_mask(worker, lane));
                let prefill_floor_ns = coordinator.hetero_split_prefill_floor_ns();
                let max_lane_ceiling = draft_tokens
                    .min(super::super::split_speculative::MAX_CALIBRATION_DRAFTS)
                    .saturating_add(1);
                let total_ceiling: usize = plan
                    .lanes
                    .iter()
                    .map(|lane| lane.tokens.clamp(1, max_lane_ceiling))
                    .sum();
                let (has_split_ladder, pre_chosen) = if let Some(split_ladder) = worker
                    .split_catalog
                    .ladder(false, batch_capacity, token_capacity, draft_tokens)
                {
                    let pred = worker
                        .split_depth
                        .predict_hetero_prestage(
                            split_ladder,
                            plan.lanes.len(),
                            total_ceiling,
                            verify_budget,
                            prefill_floor_ns,
                        )
                        .map(|(entry, needs_audit)| {
                            (
                                DpEpVerifyEntry {
                                    graph_index: entry.graph_index,
                                    packed_token_capacity: entry.packed_token_capacity,
                                    binds_packed_grammar_mask: entry.binds_packed_grammar_mask,
                                },
                                needs_audit,
                            )
                        });
                    (true, pred)
                } else {
                    let mut eligible = ladder.verifiers.iter().copied().filter(|entry| {
                        entry.packed_token_capacity >= plan.lanes.len()
                            && entry.packed_token_capacity <= verify_budget
                    });
                    let pred = match (eligible.next(), eligible.next()) {
                        (Some(first), None) => Some((first, false)),
                        (Some(first), Some(_)) if total_ceiling <= first.packed_token_capacity => {
                            Some((first, false))
                        }
                        _ => None,
                    };
                    (false, pred)
                };

                if let Some((agreed, needs_retro_audit)) = pre_chosen {
                    worker.metrics.record_hetero_split_prestage_hit();
                    if !has_draft_dependent_lane {
                        let shadow_staged = (|| -> Result<(ScheduledPlan, Fence, bool, bool)> {
                            let verify_plan = worker.scheduler.retarget_split_verify(
                                &plan,
                                batch_capacity,
                                draft_tokens,
                                agreed.packed_token_capacity,
                            )?;
                            if has_any_constrained_lane {
                                fill_packed_grammar_for_verify(
                                    worker,
                                    agreed.binds_packed_grammar_mask,
                                    &verify_plan,
                                    None,
                                    packed_grammar_scratch,
                                )?;
                            } else {
                                packed_grammar_scratch.clear();
                            }
                            let verify_fence = backend.next_fence()?;
                            worker.scheduler.commit(&verify_plan, verify_fence)?;
                            {
                                let inputs = worker
                                    .inputs
                                    .as_mut()
                                    .expect("worker inputs initialized before submission");
                                let packed_rows = packed_grammar_scratch.borrow_rows();
                                inputs.pack_validated_step_active_grammar(
                                    worker.config,
                                    &worker.scheduler,
                                    &verify_plan,
                                    &worker.admissions,
                                    agreed.graph_index,
                                    &packed_rows,
                                )?;
                            }
                            let requires_empty_queue =
                                worker.scheduler.plan_requires_empty_queue(&verify_plan);
                            let blocks_following = worker
                                .scheduler
                                .submitted_step(verify_fence)?
                                .requires_feedback;
                            Ok((
                                verify_plan,
                                verify_fence,
                                requires_empty_queue,
                                blocks_following,
                            ))
                        })();
                        let prop_completion =
                            poll_until_fence(backend, fence, coordinator, worker.metrics)?;
                        worker.check_async_transfers()?;
                        for lane in &plan.lanes {
                            let record = &prop_completion.records[lane.request.slot as usize];
                            if record.status == 3 {
                                return Err(ExecutionError::Device {
                                    code: record.error_code,
                                }
                                .into());
                            }
                        }
                        let (verify_plan, verify_fence, requires_empty_queue, blocks_following) =
                            shadow_staged?;
                        let confidence = prop_completion
                            .proposal_confidence
                            .clone()
                            .ok_or("DP-EP hetero-split proposal completion lacks proposal_confidence")?;
                        let retro_audit = if needs_retro_audit && has_split_ladder {
                            let prop_ns = prop_completion
                                .timing
                                .gpu_ns
                                .iter()
                                .flatten()
                                .copied()
                                .max()
                                .filter(|&ns| ns > 0)
                                .unwrap_or(prop_completion.timing.wall_ns);
                            let prefill_wave_ns =
                                prefill_floor_ns.map(|ns| prop_ns.saturating_add(ns));
                            Some((plan, verify_budget, prefill_floor_ns, prefill_wave_ns))
                        } else {
                            None
                        };
                        return Ok(Some(PreStagedHeteroSplitVerify {
                            verify_plan,
                            verify_fence,
                            agreed,
                            prop_completion,
                            confidence,
                            requires_empty_queue,
                            blocks_following,
                            retro_audit,
                        }));
                    }

                    // Settled masked `HeteroSplit` midpoint deferral: skip causal-matrix bidding at
                    // midpoint, build `packed_grammar_mask` immediately once Phase 1 returns drafts,
                    // and overlap retrospective causal auditing inside Phase-2 GPU execution.
                    worker.metrics.record_split_masked_midpoint_deferral();
                    let prop_completion =
                        poll_until_fence(backend, fence, coordinator, worker.metrics)?;
                    worker.check_async_transfers()?;
                    for lane in &plan.lanes {
                        let record = &prop_completion.records[lane.request.slot as usize];
                        if record.status == 3 {
                            return Err(ExecutionError::Device {
                                code: record.error_code,
                            }
                            .into());
                        }
                    }
                    let confidence = prop_completion
                        .proposal_confidence
                        .clone()
                        .ok_or("DP-EP hetero-split proposal completion lacks proposal_confidence")?;
                    let verify_plan = worker.scheduler.retarget_split_verify(
                        &plan,
                        batch_capacity,
                        draft_tokens,
                        agreed.packed_token_capacity,
                    )?;
                    fill_packed_grammar_for_verify(
                        worker,
                        agreed.binds_packed_grammar_mask,
                        &verify_plan,
                        prop_completion.packed_grammar_drafts.as_deref(),
                        packed_grammar_scratch,
                    )?;
                    let verify_fence = backend.next_fence()?;
                    worker.scheduler.commit(&verify_plan, verify_fence)?;
                    {
                        let inputs = worker
                            .inputs
                            .as_mut()
                            .expect("worker inputs initialized before submission");
                        let packed_rows = packed_grammar_scratch.borrow_rows();
                        inputs.pack_validated_step_active_grammar(
                            worker.config,
                            &worker.scheduler,
                            &verify_plan,
                            &worker.admissions,
                            agreed.graph_index,
                            &packed_rows,
                        )?;
                    }
                    let requires_empty_queue =
                        worker.scheduler.plan_requires_empty_queue(&verify_plan);
                    let blocks_following = worker
                        .scheduler
                        .submitted_step(verify_fence)?
                        .requires_feedback;
                    let retro_audit = if needs_retro_audit && has_split_ladder {
                        let prop_ns = prop_completion
                            .timing
                            .gpu_ns
                            .iter()
                            .flatten()
                            .copied()
                            .max()
                            .filter(|&ns| ns > 0)
                            .unwrap_or(prop_completion.timing.wall_ns);
                        let prefill_wave_ns =
                            prefill_floor_ns.map(|ns| prop_ns.saturating_add(ns));
                        Some((plan, verify_budget, prefill_floor_ns, prefill_wave_ns))
                    } else {
                        None
                    };
                    return Ok(Some(PreStagedHeteroSplitVerify {
                        verify_plan,
                        verify_fence,
                        agreed,
                        prop_completion,
                        confidence,
                        requires_empty_queue,
                        blocks_following,
                        retro_audit,
                    }));
                }

                let prop_completion =
                    poll_until_fence(backend, fence, coordinator, worker.metrics)?;
                worker.check_async_transfers()?;
                for lane in &plan.lanes {
                    let record = &prop_completion.records[lane.request.slot as usize];
                    if record.status == 3 {
                        return Err(ExecutionError::Device {
                            code: record.error_code,
                        }
                        .into());
                    }
                }
                let confidence = prop_completion
                    .proposal_confidence
                    .clone()
                    .ok_or("DP-EP hetero-split proposal completion lacks proposal_confidence")?;
                let lane_inputs = build_split_lane_inputs(&plan, &confidence);
                let chosen = if let Some(split_ladder) = worker.split_catalog.ladder(
                    false,
                    batch_capacity,
                    token_capacity,
                    draft_tokens,
                ) {
                    // Maximize calibrated causal expected emitted tokens per total `HeteroSplit`
                    // wave makespan `max(T_prop + T_verify(v), T_prop + T_sibling_prefill)`:
                    // rungs hidden behind long sibling prefills upgrade freely, while rungs
                    // stretching past a short sibling suffix prefill must beat the smaller rung's
                    // wave throughput rate under `\mathcal{F}_{P_u}`.
                    let prop_ns = prop_completion
                        .timing
                        .gpu_ns
                        .iter()
                        .flatten()
                        .copied()
                        .max()
                        .filter(|&ns| ns > 0)
                        .unwrap_or(prop_completion.timing.wall_ns);
                    let prefill_wave_ns = prefill_floor_ns
                        .map(|prefill_ns| prop_ns.saturating_add(prefill_ns));
                    let entry = worker.split_depth.choose_hetero_verify_entry_causal(
                        split_ladder,
                        &lane_inputs,
                        verify_budget,
                        prefill_wave_ns,
                        |candidate| {
                            coordinator
                                .graph_duration_ns(candidate.graph_index)
                                .or_else(|| {
                                    worker.scheduler.speculative_duration_ns(
                                        batch_capacity,
                                        token_capacity,
                                        draft_tokens,
                                        candidate.packed_token_capacity,
                                    )
                                })
                        },
                    );
                    if entry.packed_token_capacity >= plan.lanes.len()
                        && entry.packed_token_capacity <= verify_budget
                    {
                        worker.split_depth.observe_hetero_midpoint(
                            split_ladder,
                            verify_budget,
                            prefill_floor_ns,
                            entry.packed_token_capacity,
                        );
                        DpEpVerifyEntry {
                            graph_index: entry.graph_index,
                            packed_token_capacity: entry.packed_token_capacity,
                            binds_packed_grammar_mask: entry.binds_packed_grammar_mask,
                        }
                    } else {
                        worker.split_depth.invalidate_hetero_prestage(
                            split_ladder,
                            verify_budget,
                            prefill_floor_ns,
                        );
                        let ceilings: Vec<usize> = plan.lanes.iter().map(|lane| lane.tokens).collect();
                        let demand = demanded_verify_tokens(&confidence, &ceilings, draft_tokens)
                            .max(plan.lanes.len());
                        ladder
                            .verifier_for_demand_capped(demand, verify_budget)
                            .ok_or("DP-EP hetero-split verify budget cannot cover active lanes")?
                    }
                } else {
                    let ceilings: Vec<usize> = plan.lanes.iter().map(|lane| lane.tokens).collect();
                    let demand = demanded_verify_tokens(&confidence, &ceilings, draft_tokens)
                        .max(plan.lanes.len());
                    ladder
                        .verifier_for_demand_capped(demand, verify_budget)
                        .ok_or("DP-EP hetero-split verify budget cannot cover active lanes")?
                };
                // Stage Phase 2 (`retarget` + active-prefix packed grammar + `commit` + `pack`)
                // before `agree_hetero_split_phase2` so peer drain overlaps staging and every
                // rank enters the Phase-2 `FullMainOnly` collective simultaneously.
                let verify_plan = worker.scheduler.retarget_split_verify(
                    &plan,
                    batch_capacity,
                    draft_tokens,
                    chosen.packed_token_capacity,
                )?;
                fill_packed_grammar_for_verify(
                    worker,
                    chosen.binds_packed_grammar_mask,
                    &verify_plan,
                    prop_completion.packed_grammar_drafts.as_deref(),
                    packed_grammar_scratch,
                )?;
                let verify_fence = backend.next_fence()?;
                worker.scheduler.commit(&verify_plan, verify_fence)?;
                {
                    let inputs = worker
                        .inputs
                        .as_mut()
                        .expect("worker inputs initialized before submission");
                    let packed_rows = packed_grammar_scratch.borrow_rows();
                    inputs.pack_validated_step_active_grammar(
                        worker.config,
                        &worker.scheduler,
                        &verify_plan,
                        &worker.admissions,
                        chosen.graph_index,
                        &packed_rows,
                    )?;
                }
                let requires_empty_queue =
                    worker.scheduler.plan_requires_empty_queue(&verify_plan);
                let blocks_following = worker
                    .scheduler
                    .submitted_step(verify_fence)?
                    .requires_feedback;
                return Ok(Some(PreStagedHeteroSplitVerify {
                    verify_plan,
                    verify_fence,
                    agreed: chosen,
                    prop_completion,
                    confidence,
                    requires_empty_queue,
                    blocks_following,
                    retro_audit: None,
                }));
            }
        }
        if !matches!(action, DpEpRankAction::SplitVerify { .. }) {
            let zero_fence = backend.next_fence()?;
            {
                let inputs = worker
                    .inputs
                    .as_mut()
                    .expect("worker inputs initialized before zero-live submission");
                inputs.pack_zero_live(proposal_graph, worker.config)?;
            }
            submit_staged_backend(
                worker,
                backend,
                coordinator,
                proposal_graph,
                None,
                zero_fence,
                true,
                true,
                false,
            )?;
            // Overlap Phase-2 planning, commit, and host input packing while Phase-1
            // `ZeroLive(proposal_graph)` executes on the GPU; always drain `zero_fence`
            // before propagating any staging error.
            let prestaged_res = prestage_hetero_phase2(
                worker,
                backend,
                coordinator,
                action,
                cached_prefill_plans,
            );
            let zero_completion =
                poll_until_fence(backend, zero_fence, coordinator, worker.metrics)?;
            worker.check_async_transfers()?;
            for record in zero_completion.records.iter() {
                if record.status == 3 {
                    return Err(ExecutionError::Device {
                        code: record.error_code,
                    }
                    .into());
                }
            }
            prestaged_phase2 = Some(prestaged_res?);
            return Ok(None);
        }
        execute_zero_live(worker, backend, coordinator, proposal_graph)?;
        Ok(None)
    })();
    let active_phase1 = match phase1 {
        Ok(state) => state,
        Err(err) => {
            coordinator.abort(err.clone());
            return Err(err);
        }
    };

    // Abort-safe midpoint barrier before entering the Phase-2 `FullMainOnly` collective.
    coordinator.agree_hetero_split_phase2(rank)?;

    // Phase 2: One heterogeneous `FullMainOnly` collective across all W ranks pairing
    // `SplitVerify` riders (capped to their pre-agreed `verify_budget`) with `Prefill`,
    // `Decode`, `SpecWidthOne`, and `ZeroLive` siblings.
    let phase2 = (|| -> Result<(bool, bool)> {
        if matches!(action, DpEpRankAction::SplitVerify { .. }) {
            if let Some(PreStagedHeteroSplitVerify {
                verify_plan,
                verify_fence,
                agreed,
                prop_completion,
                confidence,
                requires_empty_queue,
                blocks_following,
                retro_audit,
            }) = active_phase1
            {
                let current_fence = backend.next_fence()?;
                if current_fence != verify_fence {
                    return Err(Error::execution(
                        ExecutionError::State,
                        format!(
                            "pre-staged HeteroSplit verify fence {:?} diverged from backend fence {:?}",
                            verify_fence, current_fence
                        ),
                    ));
                }
                submit_staged_backend(
                    worker,
                    backend,
                    coordinator,
                    agreed.graph_index,
                    Some(&verify_plan),
                    verify_fence,
                    requires_empty_queue,
                    blocks_following,
                    true,
                )?;
                observe_submission(
                    worker.metrics,
                    &worker.scheduler,
                    &verify_plan,
                    backend.outstanding(),
                )?;
                worker.metrics.scheduler_trace.submitted(
                    super::super::observation::monotonic_ns(),
                    agreed.graph_index,
                    &verify_plan,
                    blocks_following,
                );
                // Overlap multi-rung retrospective causal auditing on CPU while Phase-2
                // `SplitVerify` executes on GPU, keeping the midpoint critical path clean.
                if let Some((prop_plan, audit_budget, audit_floor_ns, audit_wave_ns)) = retro_audit
                    && let Some(split_ladder) = worker.split_catalog.ladder(
                        false,
                        batch_capacity,
                        token_capacity,
                        draft_tokens,
                    )
                {
                    let lane_inputs = build_split_lane_inputs(&prop_plan, &confidence);
                    let scheduler = &worker.scheduler;
                    let audit_agreed = worker.split_depth.observe_hetero_prestage_retrospective(
                        split_ladder,
                        &lane_inputs,
                        audit_budget,
                        audit_floor_ns,
                        audit_wave_ns,
                        agreed.packed_token_capacity,
                        |candidate| {
                            coordinator
                                .graph_duration_ns(candidate.graph_index)
                                .or_else(|| {
                                    scheduler.speculative_duration_ns(
                                        batch_capacity,
                                        token_capacity,
                                        draft_tokens,
                                        candidate.packed_token_capacity,
                                    )
                                })
                        },
                    );
                    worker.metrics.record_hetero_split_prestage_audit(audit_agreed);
                }
                let mut verify_completion =
                    poll_until_fence(backend, verify_fence, coordinator, worker.metrics)?;
                if verify_completion.proposal_confidence.is_none() {
                    verify_completion.proposal_confidence = Some(confidence.clone());
                }
                merge_phase_timing(&mut verify_completion.timing, prop_completion.timing);
                let round_us = (verify_completion
                    .timing
                    .wall_ns
                    .max(verify_completion.timing.gpu_ns[0].unwrap_or(0))
                    / 1_000)
                    .max(1);
                observe_split_round(
                    worker,
                    &verify_plan,
                    &confidence,
                    &verify_completion,
                    false,
                    batch_capacity,
                    token_capacity,
                    draft_tokens,
                    agreed.packed_token_capacity,
                    round_us,
                    false,
                );
                let kind = backend.manifest().graphs[verify_completion.graph_index].kind;
                worker.complete_with_metrics(kind, verify_completion, true)?;
                return Ok((false, true));
            }
            let zero_graph = coordinator
                .catalog()
                .zero_live_full_main
                .ok_or("DP-EP hetero-split missing zero_live_full_main anchor")?;
            execute_zero_live(worker, backend, coordinator, zero_graph)?;
            return Ok((false, false));
        }
        if let Some(prestaged) = prestaged_phase2 {
            execute_prestaged_hetero_phase2(worker, backend, coordinator, prestaged)
        } else {
            execute_hetero_action(worker, backend, coordinator, action, cached_prefill_plans)
        }
    })();
    match phase2 {
        Ok(outcome) => Ok(outcome),
        Err(err) => {
            coordinator.abort(err.clone());
            Err(err)
        }
    }
}

fn execute_homogeneous_wave<B: RankBackend>(
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    graph_index: usize,
    cached_prefill_plans: &mut CachedPrefillPlans,
) -> Result<(bool, bool)> {
    let info = coordinator.catalog().graph(graph_index);
    let plan = cached_prefill_plans
        .take_for_graph(graph_index, &worker.scheduler)
        .or_else(|| {
        if info.packed_prefill {
            worker.scheduler.plan_packed_prefill(
                info.kind,
                info.batch_capacity,
                info.token_capacity,
                info.packed_token_capacity,
            )
        } else if info.kind.is_prefill() {
            worker
                .scheduler
                .plan_single_prefill(info.kind, info.token_capacity)
        } else if info.kind == GraphKind::Speculative {
            worker.scheduler.plan_speculative_shape(
                info.batch_capacity,
                info.token_capacity,
                info.draft_tokens,
                info.packed_token_capacity,
            )
        } else if info.kind == GraphKind::Decode {
            worker.scheduler.plan_decode_shape(info.batch_capacity)
        } else {
            None
        }
    });
    if let Some(plan) = plan {
        let is_prefill = info.kind.is_prefill();
        execute_active_single_phase(worker, backend, coordinator, graph_index, &plan)?;
        Ok((is_prefill, !is_prefill))
    } else {
        execute_zero_live(worker, backend, coordinator, graph_index)?;
        Ok((false, false))
    }
}

fn slot_has_draft_dependent_grammar_mask(
    worker: &Worker<'_>,
    slot: usize,
    token_budget: usize,
) -> bool {
    if token_budget <= 1 {
        return false;
    }
    let has_mask = worker
        .admissions
        .get(slot)
        .and_then(Option::as_ref)
        .is_some_and(|admission| admission.grammar.mask().is_some());
    if !has_mask {
        return false;
    }
    // One-shot admission masks (`prompt.grammar.is_none()`) never inspect phase-1 drafts in
    // `fill_packed_grammar_active_for_lane`; only streaming `RequestGrammar` matchers with
    // `token_budget > 1` depend on phase-1 drafts.
    worker
        .active
        .get(slot)
        .and_then(Option::as_ref)
        .is_some_and(|active| active.incoming.prompt.grammar.is_some())
}

fn lane_has_draft_dependent_grammar_mask(
    worker: &Worker<'_>,
    lane: &crate::scheduler::ScheduledLane,
) -> bool {
    slot_has_draft_dependent_grammar_mask(worker, lane.request.slot as usize, lane.tokens)
}

fn fill_packed_grammar_for_verify(
    worker: &mut Worker<'_>,
    binds_packed_grammar_mask: bool,
    verify_plan: &ScheduledStep,
    drafts: Option<&[Vec<i32>]>,
    scratch: &mut PackedGrammarScratch,
) -> Result<()> {
    scratch.clear();
    if !binds_packed_grammar_mask {
        return Ok(());
    }
    let any_constrained = verify_plan.lanes.iter().any(|lane| {
        worker
            .admissions
            .get(lane.request.slot as usize)
            .and_then(Option::as_ref)
            .is_some_and(|admission| admission.grammar.mask().is_some())
    });
    if !any_constrained {
        return Ok(());
    }
    let layout = worker
        .split_catalog
        .packed_grammar_layout()
        .ok_or("split verifier binds packed_grammar_mask without a validated layout")?;
    let active_slots = &mut worker.active;
    let admissions = &worker.admissions;
    scratch.build_active_with_optional_drafts(
        layout,
        verify_plan,
        drafts,
        admissions,
        active_slots.iter_mut().enumerate().map(|(slot, entry)| {
            (
                slot,
                entry
                    .as_mut()
                    .and_then(|active| active.incoming.prompt.grammar.as_mut()),
            )
        }),
    )
}

fn build_split_lane_inputs<'a>(
    plan: &ScheduledPlan,
    confidence: &'a [Vec<f32>],
) -> Vec<SplitLaneInput<'a>> {
    plan.lanes
        .iter()
        .enumerate()
        .map(|(row, lane)| {
            // Stop/remaining-1 lanes (`lane.tokens <= 1`) can emit at most 1 token and have zero
            // usable drafts; omit confidence so they never scan or steal verify budget.
            let conf = if lane.tokens <= 1 {
                &[]
            } else {
                let raw_conf = confidence.get(row).map(Vec::as_slice).unwrap_or(&[]);
                &raw_conf[..raw_conf.len().min(plan.draft_tokens)]
            };
            SplitLaneInput {
                slot: lane.request.slot as usize,
                generation: lane.request.generation as i64,
                ceiling: lane.tokens,
                confidence: conf,
            }
        })
        .collect()
}

fn split_round_us(round_start: Instant, timing: &crate::execution::ExecutionTiming) -> u64 {
    let elapsed_ns = round_start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
    let timing_ns = elapsed_ns
        .max(timing.wall_ns)
        .max(timing.gpu_ns[0].unwrap_or(0));
    (timing_ns / 1_000).max(1)
}

#[allow(clippy::too_many_arguments)]
fn observe_split_round(
    worker: &mut Worker<'_>,
    verify_plan: &ScheduledPlan,
    confidence: &[Vec<f32>],
    verify_completion: &FrameCompletion,
    is_narrow: bool,
    batch_capacity: usize,
    token_capacity: usize,
    draft_tokens: usize,
    packed_token_capacity: usize,
    round_us: u64,
    steady: bool,
) -> usize {
    let mut emitted_total = 0usize;
    let mut outcomes = Vec::with_capacity(verify_plan.lanes.len());
    for (row, lane) in verify_plan.lanes.iter().enumerate() {
        let slot = lane.request.slot as usize;
        let record = &verify_completion.records[slot];
        let pre_generated = worker
            .scheduler
            .request(lane.request)
            .map_or(0, |live| live.generated_tokens);
        let emitted = if matches!(record.status, 1 | 2) {
            (record.generated_tokens.max(0) as u64).saturating_sub(u64::from(pre_generated))
                as usize
        } else {
            0
        };
        emitted_total = emitted_total.saturating_add(emitted);
        let (offered, accepted) = if matches!(record.status, 1 | 2) {
            match record.vector.as_ref() {
                Some(vector) => {
                    let raw_offered =
                        (vector.offered_drafts.max(0) as usize).min(lane.tokens.saturating_sub(1));
                    let accepted = (vector.accepted_drafts.max(0) as usize).min(raw_offered);
                    // Censor `offered` to `accepted` on mid-chain EOS (`emitted_count <= accepted_drafts`)
                    // so EOS sentinel survival (`-1.0`) is never folded as a `0.0` draft rejection.
                    let offered = if vector.emitted_count > vector.accepted_drafts {
                        raw_offered
                    } else {
                        accepted
                    };
                    (offered, accepted)
                }
                None => (0, 0),
            }
        } else {
            (0, 0)
        };
        let raw_conf = confidence.get(row).map(Vec::as_slice).unwrap_or(&[]);
        let conf = &raw_conf[..raw_conf.len().min(verify_plan.draft_tokens)];
        let survival = verify_completion
            .speculative_survival
            .as_ref()
            .and_then(|rows| rows.get(slot))
            .map(Vec::as_slice);
        outcomes.push(SplitLaneOutcome {
            slot,
            generation: lane.request.generation as i64,
            offered,
            accepted,
            confidence: conf,
            survival,
        });
    }
    worker.split_depth.observe_round(
        is_narrow,
        batch_capacity,
        token_capacity,
        draft_tokens,
        packed_token_capacity,
        round_us,
        steady && !verify_plan.lanes.is_empty(),
        emitted_total,
        &outcomes,
    );
    emitted_total
}

/// Collects `(has_draft_dependent_decode_grammar_mask, active_decode_lanes)` for
/// [`DpEpSplitChain::record_pre_wave`] in a single scan over active decode request slots.
///
/// Checks draft-dependent grammar masking strictly on `Decode`-phase slots so:
/// - tool-calling requests in unconstrained reasoning (`AdmissionGrammar::Disabled`/`UnmaskedEnabled`),
/// - unmasked decode cohorts co-resident with grammar-constrained `Prefill` slots, and
/// - draft-independent masked slots (`remaining <= 1` or one-shot `AdmissionGrammar::Masked`
///   without a streaming `RequestGrammar`)
/// all remain eligible for full zero-midpoint stream chaining, while any draft-dependent masked
/// `Decode` lane signals `masked_midpoint_defer` (or midpoint sync during warmup/audit).
fn pre_wave_split_chain_state(worker: &Worker<'_>) -> (bool, usize) {
    let mut active_decode = 0usize;
    let mut active_grammar = false;
    for active in worker.active.iter().flatten() {
        if let Ok(req) = worker.scheduler.request(active.request)
            && req.phase == crate::scheduler::RequestPhase::Decode
        {
            active_decode += 1;
            if !active_grammar {
                let remaining = active
                    .incoming
                    .prompt
                    .max_new_tokens
                    .saturating_sub(req.generated_tokens) as usize;
                let seq_remaining = worker
                    .config
                    .limits
                    .max_sequence_tokens
                    .saturating_sub(req.prompt_tokens.saturating_add(req.generated_tokens as usize));
                let token_budget = remaining.min(seq_remaining);
                if slot_has_draft_dependent_grammar_mask(
                    worker,
                    active.request.slot as usize,
                    token_budget,
                ) {
                    active_grammar = true;
                }
            }
        }
    }
    (active_grammar, active_decode)
}

#[allow(clippy::too_many_arguments)]
fn execute_split_speculative_wave<B: RankBackend>(
    rank: usize,
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    split_chain: Option<&DpEpSplitChain>,
    batch_capacity: usize,
    token_capacity: usize,
    draft_tokens: usize,
    proposal_graph: usize,
    active: bool,
    packed_grammar_scratch: &mut PackedGrammarScratch,
) -> Result<bool> {
    let ladder = coordinator
        .catalog()
        .split_ladder(false, batch_capacity, token_capacity, draft_tokens)
        .ok_or("elected wide split speculative ladder is absent from catalog")?;
    let max_packed = ladder.max_packed_token_capacity();
    let mut ladder_packeds_buf = [0usize; crate::execution::dp_ep::MAX_DP_EP_SPLIT_RUNGS + 1];
    let ladder_packeds_len = ladder.verifiers.len().min(ladder_packeds_buf.len());
    for (dst, entry) in ladder_packeds_buf[..ladder_packeds_len]
        .iter_mut()
        .zip(&ladder.verifiers)
    {
        *dst = entry.packed_token_capacity;
    }
    let ladder_packeds = &ladder_packeds_buf[..ladder_packeds_len];
    let round_start = Instant::now();

    // Phase 1: Wide SplitProposal across all W ranks in lockstep.
    let phase1 = (|| -> Result<Option<(ScheduledPlan, FrameCompletion, Vec<Vec<f32>>, DpEpSplitMidpointBid)>> {
        if active {
            worker
                .scheduler
                .advance_to(super::super::observation::monotonic_ns())?;
            if let Some(mut plan) = worker.scheduler.plan_speculative_shape(
                batch_capacity,
                token_capacity,
                draft_tokens,
                max_packed,
            ) {
                validate_sampling_admissions(&plan, &worker.admissions)?;
                worker.scheduler.prepare_step_pages(&mut plan)?;
                let fence = backend.next_fence()?;
                {
                    let inputs = worker
                        .inputs
                        .as_mut()
                        .expect("worker inputs initialized before submission");
                    crate::model::pack_inputs_for_graph_with_packed_grammar(
                        inputs,
                        worker.config,
                        &worker.scheduler,
                        &plan,
                        &worker.admissions,
                        proposal_graph,
                        &[],
                    )?;
                }
                submit_staged_backend(
                    worker,
                    backend,
                    coordinator,
                    proposal_graph,
                    Some(&plan),
                    fence,
                    true,
                    true,
                    false,
                )?;
                let prop_completion =
                    poll_until_fence(backend, fence, coordinator, worker.metrics)?;
                worker.check_async_transfers()?;
                for lane in &plan.lanes {
                    let record = &prop_completion.records[lane.request.slot as usize];
                    if record.status == 3 {
                        return Err(ExecutionError::Device {
                            code: record.error_code,
                        }
                        .into());
                    }
                }
                let confidence = prop_completion
                    .proposal_confidence
                    .clone()
                    .ok_or("DP-EP split proposal completion lacks proposal_confidence")?;
                let lane_inputs = build_split_lane_inputs(&plan, &confidence);
                let bid = worker.split_depth.build_dp_ep_bid(
                    batch_capacity,
                    token_capacity,
                    draft_tokens,
                    max_packed,
                    &lane_inputs,
                    &ladder_packeds,
                );
                return Ok(Some((plan, prop_completion, confidence, bid)));
            }
        }
        execute_zero_live(worker, backend, coordinator, proposal_graph)?;
        Ok(None)
    })();
    let active_phase1 = match phase1 {
        Ok(state) => state,
        Err(err) => {
            coordinator.abort(err.clone());
            return Err(err);
        }
    };

    // Midpoint agreement across all W ranks using causal marginal token-gain bids so
    // the world-shared controller elects a lockstep verifier capacity without stalling in
    // cold mode or peeking past each rung's admitted depth.
    let bid = active_phase1
        .as_ref()
        .map(|(_, _, _, bid)| bid.clone())
        .unwrap_or_else(|| {
            DpEpSplitMidpointBid::idle(batch_capacity, token_capacity, draft_tokens, max_packed)
        });
    let (wave_step, agreed_packed, action) =
        coordinator.agree_split_verify_causal(rank, ladder, bid.clone())?;
    if let Some(chain) = split_chain {
        chain.record_midpoint_action(
            rank,
            (false, batch_capacity, token_capacity, draft_tokens),
            agreed_packed,
            action,
            bid,
        );
    }

    // Phase 2: Wide SplitVerify (or zero-live FullMainOnly anchor) across all W ranks in lockstep.
    let phase2 = (|| -> Result<bool> {
        match (active_phase1, action) {
            (
                Some((plan, prop_completion, confidence, _)),
                DpEpSplitVerifyAction::Verify(agreed),
            ) => {
                let verify_plan = worker.scheduler.retarget_split_verify(
                    &plan,
                    batch_capacity,
                    draft_tokens,
                    agreed.packed_token_capacity,
                )?;
                fill_packed_grammar_for_verify(
                    worker,
                    agreed.binds_packed_grammar_mask,
                    &verify_plan,
                    prop_completion.packed_grammar_drafts.as_deref(),
                    packed_grammar_scratch,
                )?;
                let verify_fence = backend.next_fence()?;
                worker.scheduler.commit(&verify_plan, verify_fence)?;
                {
                    let inputs = worker
                        .inputs
                        .as_mut()
                        .expect("worker inputs initialized before submission");
                    let packed_rows = packed_grammar_scratch.borrow_rows();
                    inputs.pack_validated_step_active_grammar(
                        worker.config,
                        &worker.scheduler,
                        &verify_plan,
                        &worker.admissions,
                        agreed.graph_index,
                        &packed_rows,
                    )?;
                }
                let requires_empty_queue =
                    worker.scheduler.plan_requires_empty_queue(&verify_plan);
                let blocks_following =
                    worker.scheduler.submitted_step(verify_fence)?.requires_feedback;
                submit_staged_backend(
                    worker,
                    backend,
                    coordinator,
                    agreed.graph_index,
                    Some(&verify_plan),
                    verify_fence,
                    requires_empty_queue,
                    blocks_following,
                    true,
                )?;
                observe_submission(
                    worker.metrics,
                    &worker.scheduler,
                    &verify_plan,
                    backend.outstanding(),
                )?;
                worker.metrics.scheduler_trace.submitted(
                    super::super::observation::monotonic_ns(),
                    agreed.graph_index,
                    &verify_plan,
                    blocks_following,
                );
                let mut verify_completion =
                    poll_until_fence(backend, verify_fence, coordinator, worker.metrics)?;
                if verify_completion.proposal_confidence.is_none() {
                    verify_completion.proposal_confidence = Some(confidence.clone());
                }
                merge_phase_timing(&mut verify_completion.timing, prop_completion.timing);
                let round_us = split_round_us(round_start, &verify_completion.timing);
                // Wide election uses `DpEpSplitWorldController` exclusively; pass `steady = false`
                // so Wide wall timings never pollute `worker.split_depth`'s Narrow timing maps
                // while online confidence calibration still learns from every Wide wave.
                let emitted_total = observe_split_round(
                    worker,
                    &verify_plan,
                    &confidence,
                    &verify_completion,
                    false,
                    batch_capacity,
                    token_capacity,
                    draft_tokens,
                    agreed.packed_token_capacity,
                    round_us,
                    false,
                );
                coordinator.record_split_outcome(
                    rank,
                    DpEpSplitRankOutcome {
                        wave_step,
                        batch: batch_capacity,
                        token_capacity,
                        draft_tokens,
                        packed: agreed.packed_token_capacity,
                        submitted_lanes: verify_plan.lanes.len(),
                        emitted_tokens: emitted_total,
                        wall_us: round_us,
                        steady: true,
                    },
                );
                let kind = backend.manifest().graphs[verify_completion.graph_index].kind;
                worker.complete_with_metrics(kind, verify_completion, true)?;
                Ok(true)
            }
            (None, DpEpSplitVerifyAction::ZeroLive { graph_index }) => {
                execute_zero_live(worker, backend, coordinator, graph_index)?;
                let round_us =
                    (round_start.elapsed().as_nanos().min(u64::MAX as u128) as u64 / 1_000).max(1);
                coordinator.record_split_outcome(
                    rank,
                    DpEpSplitRankOutcome {
                        wave_step,
                        batch: batch_capacity,
                        token_capacity,
                        draft_tokens,
                        packed: agreed_packed,
                        submitted_lanes: 0,
                        emitted_tokens: 0,
                        wall_us: round_us,
                        steady: true,
                    },
                );
                Ok(false)
            }
            _ => Err("DP-EP split verify midpoint action mismatched rank active state".into()),
        }
    })();
    match phase2 {
        Ok(did) => Ok(did),
        Err(err) => {
            coordinator.abort(err.clone());
            Err(err)
        }
    }
}

/// High-bit tag separating chained split wave step numbers from midpoint `midpoint_generation`
/// sequence numbers inside `DpEpSplitRankOutcome.wave_step`.
const CHAINED_SPLIT_WAVE_STEP_TAG: u64 = 1u64 << 63;

/// Combines Phase-1 (`SplitProposal`) and chained Phase-2 (`SplitVerify`) timings without
/// double-counting the overlapped host `[t_verify_submit, t_prop_done]` interval in `wall_ns`
/// while still summing disjoint CUDA `gpu_ns` intervals.
fn merge_chained_phase_timing(
    verify: &mut crate::execution::ExecutionTiming,
    proposal: crate::execution::ExecutionTiming,
    round_elapsed_ns: u64,
) {
    let prop_wall_ns = proposal.wall_ns;
    let verify_wall_ns = verify.wall_ns;
    merge_phase_timing(verify, proposal);
    verify.wall_ns = round_elapsed_ns.max(verify_wall_ns).max(prop_wall_ns);
}

#[allow(clippy::too_many_arguments)]
fn execute_chained_split_speculative_wave<B: RankBackend>(
    rank: usize,
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    split_chain: &DpEpSplitChain,
    wave_seq: u64,
    batch_capacity: usize,
    token_capacity: usize,
    draft_tokens: usize,
    proposal_graph: usize,
    chained: SplitChainRankAssignment,
    packed_grammar_scratch: &mut PackedGrammarScratch,
) -> Result<bool> {
    let ladder = coordinator
        .catalog()
        .split_ladder(false, batch_capacity, token_capacity, draft_tokens)
        .ok_or("elected wide split speculative ladder is absent from catalog")?;
    let max_packed = ladder.max_packed_token_capacity();
    let mut ladder_packeds_buf = [0usize; crate::execution::dp_ep::MAX_DP_EP_SPLIT_RUNGS + 1];
    let ladder_packeds_len = ladder.verifiers.len().min(ladder_packeds_buf.len());
    for (dst, entry) in ladder_packeds_buf[..ladder_packeds_len]
        .iter_mut()
        .zip(&ladder.verifiers)
    {
        *dst = entry.packed_token_capacity;
    }
    let ladder_packeds = &ladder_packeds_buf[..ladder_packeds_len];
    let round_start = Instant::now();

    let run = (|| -> Result<bool> {
        match chained.action {
            DpEpSplitVerifyAction::Verify(agreed) => {
                worker
                    .scheduler
                    .advance_to(super::super::observation::monotonic_ns())?;
                let Some(mut plan) = worker.scheduler.plan_speculative_shape(
                    batch_capacity,
                    token_capacity,
                    draft_tokens,
                    max_packed,
                ) else {
                    execute_chained_zero_live_pair(
                        worker,
                        backend,
                        coordinator,
                        proposal_graph,
                        agreed.graph_index,
                    )?;
                    split_chain.record_chained_bid(
                        rank,
                        DpEpSplitMidpointBid::fallback(
                            batch_capacity,
                            token_capacity,
                            draft_tokens,
                            max_packed,
                            0,
                        ),
                    );
                    let round_us = (round_start.elapsed().as_nanos().min(u64::MAX as u128) as u64
                        / 1_000)
                        .max(1);
                    coordinator.record_split_outcome(
                        rank,
                        DpEpSplitRankOutcome {
                            wave_step: CHAINED_SPLIT_WAVE_STEP_TAG | wave_seq,
                            batch: batch_capacity,
                            token_capacity,
                            draft_tokens,
                            packed: chained.agreed_packed,
                            submitted_lanes: 0,
                            emitted_tokens: 0,
                            wall_us: round_us,
                            steady: false,
                        },
                    );
                    return Ok(false);
                };
                validate_sampling_admissions(&plan, &worker.admissions)?;
                let mut has_any_mask = false;
                let mut has_draft_dependent_mask = false;
                for lane in &plan.lanes {
                    let phase = worker.scheduler.request(lane.request)?.phase;
                    debug_assert_eq!(
                        phase,
                        crate::scheduler::RequestPhase::Decode,
                        "plan_speculative_shape only schedules Decode-phase lanes"
                    );
                    if worker
                        .admissions
                        .get(lane.request.slot as usize)
                        .and_then(Option::as_ref)
                        .is_some_and(|admission| admission.grammar.mask().is_some())
                    {
                        has_any_mask = true;
                        if lane_has_draft_dependent_grammar_mask(worker, lane) {
                            has_draft_dependent_mask = true;
                        }
                    }
                }
                worker.scheduler.prepare_step_pages(&mut plan)?;
                let verify_plan = worker.scheduler.retarget_split_verify(
                    &plan,
                    batch_capacity,
                    draft_tokens,
                    agreed.packed_token_capacity,
                )?;

                // Settled masked midpoint deferral (and safe non-fatal fallback if a masked lane
                // ever appears unexpectedly): poll Phase 1 for `packed_grammar_drafts`, bypass
                // cross-rank `agree_split_verify_causal` and midpoint causal-matrix bidding,
                // immediately stage `packed_grammar_mask` + submit Phase 2 in lockstep with
                // stream-chained peers, and compute the retrospective bid in Phase-2 GPU shadow.
                if (chained.masked_midpoint_defer || has_draft_dependent_mask)
                    && has_draft_dependent_mask
                    && agreed.binds_packed_grammar_mask
                {
                    let prop_fence = backend.next_fence()?;
                    {
                        let inputs = worker
                            .inputs
                            .as_mut()
                            .expect("worker inputs initialized before deferred proposal submission");
                        crate::model::pack_inputs_for_graph_with_packed_grammar(
                            inputs,
                            worker.config,
                            &worker.scheduler,
                            &plan,
                            &worker.admissions,
                            proposal_graph,
                            &[],
                        )?;
                    }
                    submit_staged_backend_with_grammar_readback(
                        worker,
                        backend,
                        coordinator,
                        proposal_graph,
                        Some(&plan),
                        prop_fence,
                        true,
                        true,
                        false,
                        true,
                    )?;
                    let prop_completion =
                        poll_until_fence(backend, prop_fence, coordinator, worker.metrics)?;
                    let prop_error = plan.lanes.iter().find_map(|lane| {
                        let record = &prop_completion.records[lane.request.slot as usize];
                        (record.status == 3).then_some(ExecutionError::Device {
                            code: record.error_code,
                        })
                    });
                    if let Some(err) = prop_error {
                        // Unmasked peers may already have submitted Phase 2's collective; pair a
                        // clean zero-live Phase 2 before surfacing the Phase-1 device error so
                        // lockstep peers never deadlock waiting on the Phase-2 collective.
                        let _ = execute_zero_live(worker, backend, coordinator, agreed.graph_index);
                        return Err(err.into());
                    }
                    worker.check_async_transfers()?;
                    worker.metrics.record_split_masked_midpoint_deferral();
                    let confidence = prop_completion
                        .proposal_confidence
                        .clone()
                        .ok_or("DP-EP split proposal completion lacks proposal_confidence")?;
                    fill_packed_grammar_for_verify(
                        worker,
                        agreed.binds_packed_grammar_mask,
                        &verify_plan,
                        prop_completion.packed_grammar_drafts.as_deref(),
                        packed_grammar_scratch,
                    )?;
                    let verify_fence = backend.next_fence()?;
                    worker.scheduler.commit(&verify_plan, verify_fence)?;
                    {
                        let inputs = worker
                            .inputs
                            .as_mut()
                            .expect("worker inputs initialized before deferred verify submission");
                        let packed_rows = packed_grammar_scratch.borrow_rows();
                        inputs.pack_validated_step_active_grammar(
                            worker.config,
                            &worker.scheduler,
                            &verify_plan,
                            &worker.admissions,
                            agreed.graph_index,
                            &packed_rows,
                        )?;
                    }
                    let requires_empty_queue =
                        worker.scheduler.plan_requires_empty_queue(&verify_plan);
                    let blocks_following = worker
                        .scheduler
                        .submitted_step(verify_fence)?
                        .requires_feedback;
                    submit_staged_backend(
                        worker,
                        backend,
                        coordinator,
                        agreed.graph_index,
                        Some(&verify_plan),
                        verify_fence,
                        requires_empty_queue,
                        blocks_following,
                        true,
                    )?;
                    observe_submission(
                        worker.metrics,
                        &worker.scheduler,
                        &verify_plan,
                        backend.outstanding(),
                    )?;
                    worker.metrics.scheduler_trace.submitted(
                        super::super::observation::monotonic_ns(),
                        agreed.graph_index,
                        &verify_plan,
                        blocks_following,
                    );
                    // Overlap retrospective causal bid calculation with Phase-2 GPU execution.
                    let lane_inputs = build_split_lane_inputs(&plan, &confidence);
                    let bid = worker.split_depth.build_dp_ep_bid(
                        batch_capacity,
                        token_capacity,
                        draft_tokens,
                        max_packed,
                        &lane_inputs,
                        &ladder_packeds,
                    );
                    split_chain.record_chained_bid(rank, bid);

                    let mut verify_completion =
                        poll_until_fence(backend, verify_fence, coordinator, worker.metrics)?;
                    worker.check_async_transfers()?;
                    if verify_completion.proposal_confidence.is_none() {
                        verify_completion.proposal_confidence = Some(confidence.clone());
                    }
                    merge_phase_timing(&mut verify_completion.timing, prop_completion.timing);
                    let round_us = split_round_us(round_start, &verify_completion.timing);
                    let emitted_total = observe_split_round(
                        worker,
                        &verify_plan,
                        &confidence,
                        &verify_completion,
                        false,
                        batch_capacity,
                        token_capacity,
                        draft_tokens,
                        agreed.packed_token_capacity,
                        round_us,
                        false,
                    );
                    coordinator.record_split_outcome(
                        rank,
                        DpEpSplitRankOutcome {
                            wave_step: CHAINED_SPLIT_WAVE_STEP_TAG | wave_seq,
                            batch: batch_capacity,
                            token_capacity,
                            draft_tokens,
                            packed: agreed.packed_token_capacity,
                            submitted_lanes: verify_plan.lanes.len(),
                            emitted_tokens: emitted_total,
                            wall_us: round_us,
                            steady: true,
                        },
                    );
                    let kind = backend.manifest().graphs[verify_completion.graph_index].kind;
                    worker.complete_with_metrics(kind, verify_completion, true)?;
                    return Ok(true);
                }

                // Draft-independent masked lanes (`remaining <= 1` or one-shot admission masks)
                // stage `packed_grammar_mask` ahead of Phase 1 with `drafts = None` and stay on
                // full zero-midpoint stream chaining.
                if has_any_mask && agreed.binds_packed_grammar_mask {
                    fill_packed_grammar_for_verify(
                        worker,
                        true,
                        &verify_plan,
                        None,
                        packed_grammar_scratch,
                    )?;
                } else {
                    packed_grammar_scratch.clear();
                }

                // Phase 1: submit unmasked or draft-independent SplitProposal into frame[N % 2]
                // without waiting at midpoint so Phase-2 packing and staging overlap with GPU
                // proposal execution.
                let prop_fence = backend.next_fence()?;
                {
                    let inputs = worker
                        .inputs
                        .as_mut()
                        .expect("worker inputs initialized before chained proposal submission");
                    crate::model::pack_inputs_for_graph_with_packed_grammar(
                        inputs,
                        worker.config,
                        &worker.scheduler,
                        &plan,
                        &worker.admissions,
                        proposal_graph,
                        &[],
                    )?;
                }
                submit_staged_chained_split(
                    worker,
                    backend,
                    coordinator,
                    proposal_graph,
                    Some(&plan),
                    prop_fence,
                    true,
                )?;

                // Phase 2: immediately pack and submit SplitVerify into frame[(N + 1) % 2]
                // directly behind Phase 1 on `resources.model`.
                let verify_fence = backend.next_fence()?;
                worker.scheduler.commit(&verify_plan, verify_fence)?;
                {
                    let inputs = worker
                        .inputs
                        .as_mut()
                        .expect("worker inputs initialized before chained verify submission");
                    let packed_rows = packed_grammar_scratch.borrow_rows();
                    inputs.pack_validated_step_active_grammar(
                        worker.config,
                        &worker.scheduler,
                        &verify_plan,
                        &worker.admissions,
                        agreed.graph_index,
                        &packed_rows,
                    )?;
                }
                submit_staged_chained_split(
                    worker,
                    backend,
                    coordinator,
                    agreed.graph_index,
                    Some(&verify_plan),
                    verify_fence,
                    false,
                )?;
                observe_submission(
                    worker.metrics,
                    &worker.scheduler,
                    &verify_plan,
                    backend.outstanding(),
                )?;
                worker.metrics.scheduler_trace.submitted(
                    super::super::observation::monotonic_ns(),
                    agreed.graph_index,
                    &verify_plan,
                    true,
                );

                // Drain Phase 1 (`SplitProposal`) first so lane-input packing, controller
                // bid computation, and cross-rank chained bid publication overlap on the host
                // while GPU `SplitVerify` (`verify_fence`) is still executing.
                let mut prop_completion =
                    poll_until_fence(backend, prop_fence, coordinator, worker.metrics)?;
                let prop_error = plan.lanes.iter().find_map(|lane| {
                    let record = &prop_completion.records[lane.request.slot as usize];
                    (record.status == 3).then_some(ExecutionError::Device {
                        code: record.error_code,
                    })
                });
                let confidence = prop_completion.proposal_confidence.take();
                if prop_error.is_none()
                    && let Some(ref confidence) = confidence
                {
                    let lane_inputs = build_split_lane_inputs(&plan, confidence);
                    let bid = worker.split_depth.build_dp_ep_bid(
                        batch_capacity,
                        token_capacity,
                        draft_tokens,
                        max_packed,
                        &lane_inputs,
                        &ladder_packeds,
                    );
                    split_chain.record_chained_bid(rank, bid);
                }

                // Always drain `verify_fence` before returning so the second in-flight frame
                // does not remain queued on the backend if Phase 1 reported a device error.
                let mut verify_completion =
                    poll_until_fence(backend, verify_fence, coordinator, worker.metrics)?;
                worker.check_async_transfers()?;
                if let Some(err) = prop_error {
                    return Err(err.into());
                }
                let confidence = confidence
                    .ok_or("DP-EP split proposal completion lacks proposal_confidence")?;
                let round_elapsed_ns =
                    round_start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                merge_chained_phase_timing(
                    &mut verify_completion.timing,
                    prop_completion.timing,
                    round_elapsed_ns,
                );
                let round_us = split_round_us(round_start, &verify_completion.timing);
                // Wide election uses `DpEpSplitWorldController` exclusively; pass `steady = false`
                // so Wide chained timings never pollute `worker.split_depth`'s Narrow timing maps
                // while online confidence calibration still learns from every chained Wide wave.
                let emitted_total = observe_split_round(
                    worker,
                    &verify_plan,
                    &confidence,
                    &verify_completion,
                    false,
                    batch_capacity,
                    token_capacity,
                    draft_tokens,
                    agreed.packed_token_capacity,
                    round_us,
                    false,
                );
                if verify_completion.proposal_confidence.is_none() {
                    verify_completion.proposal_confidence = Some(confidence);
                }
                coordinator.record_split_outcome(
                    rank,
                    DpEpSplitRankOutcome {
                        wave_step: CHAINED_SPLIT_WAVE_STEP_TAG | wave_seq,
                        batch: batch_capacity,
                        token_capacity,
                        draft_tokens,
                        packed: agreed.packed_token_capacity,
                        submitted_lanes: verify_plan.lanes.len(),
                        emitted_tokens: emitted_total,
                        wall_us: round_us,
                        steady: true,
                    },
                );
                let kind = backend.manifest().graphs[verify_completion.graph_index].kind;
                worker.complete_with_metrics(kind, verify_completion, true)?;
                Ok(true)
            }
            DpEpSplitVerifyAction::ZeroLive { graph_index } => {
                execute_chained_zero_live_pair(
                    worker,
                    backend,
                    coordinator,
                    proposal_graph,
                    graph_index,
                )?;
                split_chain.record_chained_bid(
                    rank,
                    DpEpSplitMidpointBid::idle(
                        batch_capacity,
                        token_capacity,
                        draft_tokens,
                        max_packed,
                    ),
                );
                let round_us = (round_start.elapsed().as_nanos().min(u64::MAX as u128) as u64
                    / 1_000)
                    .max(1);
                coordinator.record_split_outcome(
                    rank,
                    DpEpSplitRankOutcome {
                        wave_step: CHAINED_SPLIT_WAVE_STEP_TAG | wave_seq,
                        batch: batch_capacity,
                        token_capacity,
                        draft_tokens,
                        packed: chained.agreed_packed,
                        submitted_lanes: 0,
                        emitted_tokens: 0,
                        wall_us: round_us,
                        steady: true,
                    },
                );
                Ok(false)
            }
        }
    })();
    match run {
        Ok(did) => Ok(did),
        Err(err) => {
            coordinator.abort(err.clone());
            Err(err)
        }
    }
}

fn execute_chained_zero_live_pair<B: RankBackend>(
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    proposal_graph: usize,
    verify_graph: usize,
) -> Result<()> {
    let prop_fence = backend.next_fence()?;
    {
        let inputs = worker
            .inputs
            .as_mut()
            .expect("worker inputs initialized before chained zero-live proposal");
        inputs.pack_zero_live(proposal_graph, worker.config)?;
    }
    submit_staged_chained_split(
        worker,
        backend,
        coordinator,
        proposal_graph,
        None,
        prop_fence,
        true,
    )?;

    let verify_fence = backend.next_fence()?;
    {
        let inputs = worker
            .inputs
            .as_mut()
            .expect("worker inputs initialized before chained zero-live verify");
        inputs.pack_zero_live(verify_graph, worker.config)?;
    }
    submit_staged_chained_split(
        worker,
        backend,
        coordinator,
        verify_graph,
        None,
        verify_fence,
        false,
    )?;

    let (prop_completion, verify_completion) =
        poll_chained_split_pair(backend, prop_fence, verify_fence, coordinator, worker.metrics)?;
    worker.check_async_transfers()?;
    for record in prop_completion
        .records
        .iter()
        .chain(verify_completion.records.iter())
    {
        if record.status == 3 {
            return Err(ExecutionError::Device {
                code: record.error_code,
            }
            .into());
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn execute_narrow_split_speculative<B: RankBackend>(
    rank: usize,
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    batch_capacity: usize,
    token_capacity: usize,
    draft_tokens: usize,
    proposal_graph: usize,
    locked_plan: &crate::scheduler::LockedStepPlan,
    packed_grammar_scratch: &mut PackedGrammarScratch,
) -> Result<()> {
    let ladder = coordinator
        .catalog()
        .split_ladder(true, batch_capacity, token_capacity, draft_tokens)
        .ok_or("elected narrow split speculative ladder is absent from catalog")?;
    debug_assert!(coordinator.catalog().graph(proposal_graph).is_narrow);
    let round_start = Instant::now();

    // Phase 1: Lockstep narrow-packed-proposal* across all W ranks, gated by a pre-submit
    // staging barrier so local staging failure never strands a peer inside the collective.
    let phase1_staged = (|| -> Result<(ScheduledPlan, Fence)> {
        worker
            .scheduler
            .advance_to(super::super::observation::monotonic_ns())?;
        let mut plan = worker.scheduler.materialize_locked_plan(locked_plan)?;
        validate_sampling_admissions(&plan, &worker.admissions)?;
        worker.scheduler.prepare_step_pages(&mut plan)?;
        let prop_fence = backend.next_fence()?;
        {
            let inputs = worker
                .inputs
                .as_mut()
                .expect("worker inputs initialized before submission");
            crate::model::pack_inputs_for_graph_with_packed_grammar(
                inputs,
                worker.config,
                &worker.scheduler,
                &plan,
                &worker.admissions,
                proposal_graph,
                &[],
            )?;
        }
        Ok((plan, prop_fence))
    })();
    let (plan, prop_fence) = match phase1_staged {
        Ok(pair) => {
            coordinator.agree_narrow_prepare(rank, Ok(()))?;
            pair
        }
        Err(err) => {
            return Err(coordinator
                .agree_narrow_prepare(rank, Err(err.clone()))
                .err()
                .unwrap_or(err));
        }
    };
    let phase1 = (|| -> Result<(
        crate::execution::ExecutionTiming,
        Option<NarrowSplitVerifyAgreement>,
    )> {
        submit_staged_backend_with_grammar_readback(
            worker,
            backend,
            coordinator,
            proposal_graph,
            Some(&plan),
            prop_fence,
            true,
            true,
            false,
            rank == 0,
        )?;
        let prop_completion =
            poll_until_fence(backend, prop_fence, coordinator, worker.metrics)?;
        worker.check_async_transfers()?;
        for lane in &plan.lanes {
            let record = &prop_completion.records[lane.request.slot as usize];
            if record.status == 3 {
                return Err(ExecutionError::Device {
                    code: record.error_code,
                }
                .into());
            }
        }
        let confidence = prop_completion
            .proposal_confidence
            .ok_or("DP-EP narrow split proposal completion lacks proposal_confidence")?;
        let rank0_agreement = if rank == 0 {
            let chosen = if let Some(split_ladder) = worker.split_catalog.ladder(
                true,
                batch_capacity,
                token_capacity,
                draft_tokens,
            ) {
                let lane_inputs = build_split_lane_inputs(&plan, &confidence);
                let entry = worker.split_depth.choose_verify_entry_causal_scheduled(
                    split_ladder,
                    &lane_inputs,
                    usize::MAX,
                );
                DpEpVerifyEntry {
                    graph_index: entry.graph_index,
                    packed_token_capacity: entry.packed_token_capacity,
                    binds_packed_grammar_mask: entry.binds_packed_grammar_mask,
                }
            } else {
                let ceilings: Vec<usize> = plan.lanes.iter().map(|lane| lane.tokens).collect();
                let demand = demanded_verify_tokens(&confidence, &ceilings, draft_tokens);
                ladder.verifier_for_demand(demand)
            };
            let rank0_verify_plan = worker.scheduler.retarget_split_verify(
                &plan,
                batch_capacity,
                draft_tokens,
                chosen.packed_token_capacity,
            )?;
            let lane_tokens = rank0_verify_plan
                .lanes
                .iter()
                .map(|lane| lane.tokens)
                .collect();
            Some(NarrowSplitVerifyAgreement {
                entry: chosen,
                lane_tokens,
                confidence,
                packed_grammar_drafts: prop_completion.packed_grammar_drafts,
            })
        } else {
            None
        };
        Ok((prop_completion.timing, rank0_agreement))
    })();
    let (prop_timing, rank0_agreement) = match phase1 {
        Ok(state) => state,
        Err(err) => {
            coordinator.abort(err.clone());
            return Err(err);
        }
    };

    // Midpoint broadcast: rank 0's verifier choice, per-lane token lengths, proposal confidence,
    // and optional packed_grammar_drafts are shared identically across all W ranks.
    let agreed = coordinator.agree_narrow_split_verify(rank, ladder, rank0_agreement)?;
    debug_assert!(coordinator.catalog().graph(agreed.entry.graph_index).is_narrow);

    // Phase 2: Lockstep narrow-packed-verify* across all W ranks, gated by a pre-submit
    // staging barrier.
    let phase2_staged = (|| -> Result<(ScheduledPlan, Fence, bool, bool)> {
        let verify_plan = worker.scheduler.retarget_split_verify_locked(
            &plan,
            batch_capacity,
            draft_tokens,
            agreed.entry.packed_token_capacity,
            &agreed.lane_tokens,
        )?;
        fill_packed_grammar_for_verify(
            worker,
            agreed.entry.binds_packed_grammar_mask,
            &verify_plan,
            agreed.packed_grammar_drafts.as_deref(),
            packed_grammar_scratch,
        )?;
        let verify_fence = backend.next_fence()?;
        worker.scheduler.commit(&verify_plan, verify_fence)?;
        {
            let inputs = worker
                .inputs
                .as_mut()
                .expect("worker inputs initialized before submission");
            let packed_rows = packed_grammar_scratch.borrow_rows();
            inputs.pack_validated_step_active_grammar(
                worker.config,
                &worker.scheduler,
                &verify_plan,
                &worker.admissions,
                agreed.entry.graph_index,
                &packed_rows,
            )?;
        }
        let requires_empty_queue = worker.scheduler.plan_requires_empty_queue(&verify_plan);
        let blocks_following = worker.scheduler.submitted_step(verify_fence)?.requires_feedback;
        Ok((
            verify_plan,
            verify_fence,
            requires_empty_queue,
            blocks_following,
        ))
    })();
    let (verify_plan, verify_fence, requires_empty_queue, blocks_following) = match phase2_staged {
        Ok(quad) => {
            coordinator.agree_narrow_prepare(rank, Ok(()))?;
            quad
        }
        Err(err) => {
            return Err(coordinator
                .agree_narrow_prepare(rank, Err(err.clone()))
                .err()
                .unwrap_or(err));
        }
    };
    let phase2 = (|| -> Result<()> {
        submit_staged_backend(
            worker,
            backend,
            coordinator,
            agreed.entry.graph_index,
            Some(&verify_plan),
            verify_fence,
            requires_empty_queue,
            blocks_following,
            true,
        )?;
        if rank == 0 {
            observe_submission(
                worker.metrics,
                &worker.scheduler,
                &verify_plan,
                backend.outstanding(),
            )?;
            worker.metrics.scheduler_trace.submitted(
                super::super::observation::monotonic_ns(),
                agreed.entry.graph_index,
                &verify_plan,
                blocks_following,
            );
        }
        let mut verify_completion =
            poll_until_fence(backend, verify_fence, coordinator, worker.metrics)?;
        if verify_completion.proposal_confidence.is_none() {
            verify_completion.proposal_confidence = Some(agreed.confidence.clone());
        }
        merge_phase_timing(&mut verify_completion.timing, prop_timing);
        if rank == 0 {
            let round_us = split_round_us(round_start, &verify_completion.timing);
            observe_split_round(
                worker,
                &verify_plan,
                &agreed.confidence,
                &verify_completion,
                true,
                batch_capacity,
                token_capacity,
                draft_tokens,
                agreed.entry.packed_token_capacity,
                round_us,
                true,
            );
        }
        let kind = backend.manifest().graphs[verify_completion.graph_index].kind;
        worker.complete_with_metrics(kind, verify_completion, rank == 0)?;
        Ok(())
    })();
    if let Err(err) = phase2 {
        coordinator.abort(err.clone());
        return Err(err);
    }
    Ok(())
}

fn execute_active_single_phase<B: RankBackend>(
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    graph_index: usize,
    plan: &ScheduledPlan,
) -> Result<()> {
    execute_active_single_phase_with_metrics(worker, backend, coordinator, graph_index, plan, true)
}

fn execute_active_single_phase_with_metrics<B: RankBackend>(
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    graph_index: usize,
    plan: &ScheduledPlan,
    record_step_metrics: bool,
) -> Result<()> {
    execute_active_single_phase_inner(
        worker,
        backend,
        coordinator,
        graph_index,
        plan,
        record_step_metrics,
        None,
    )
}

fn execute_active_single_phase_inner<B: RankBackend>(
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    graph_index: usize,
    plan: &ScheduledPlan,
    record_step_metrics: bool,
    narrow_prepare_rank: Option<usize>,
) -> Result<()> {
    let staged = (|| -> Result<(Fence, bool, bool)> {
        worker
            .scheduler
            .advance_to(super::super::observation::monotonic_ns())?;
        validate_sampling_admissions(plan, &worker.admissions)?;
        let fence = backend.next_fence()?;
        worker.scheduler.commit(plan, fence)?;
        {
            let inputs = worker
                .inputs
                .as_mut()
                .expect("worker inputs initialized before submission");
            if plan.kind == GraphKind::Vision {
                let request = worker.active[plan.lanes[0].request.slot as usize]
                    .as_mut()
                    .ok_or("missing active vision request")?;
                inputs.pack_vision(
                    plan,
                    worker.config,
                    request.request,
                    worker
                        .scheduler
                        .request(request.request)?
                        .image_slot
                        .ok_or("vision request lacks an image feature slot")?,
                    request
                        .prepared_image
                        .as_ref()
                        .ok_or("missing selected vision inputs")?,
                    0,
                    usize::try_from(
                        worker.scheduler.request(request.request)?.feature_index(
                            i32::try_from(
                                request.selected_images[request.next_image]
                                    .feature_range
                                    .start,
                            )
                            .map_err(|_| "conditioned feature index exceeds integer range")?,
                        )?,
                    )
                    .map_err(|_| "conditioned feature destination is negative")?,
                )?;
                request.prepared_image = None;
                request.next_image += 1;
                worker.preparing_image = None;
                worker
                    .scheduler
                    .conditioned_inputs_ready(request.request, false)?;
            } else {
                crate::model::pack_inputs_for_graph(
                    inputs,
                    worker.config,
                    &worker.scheduler,
                    plan,
                    &worker.admissions,
                    graph_index,
                )?;
            }
        }
        let requires_empty_queue = worker.scheduler.plan_requires_empty_queue(plan);
        let blocks_following = worker.scheduler.submitted_step(fence)?.requires_feedback;
        Ok((fence, requires_empty_queue, blocks_following))
    })();
    let (fence, requires_empty_queue, blocks_following) = if let Some(rank) = narrow_prepare_rank {
        match staged {
            Ok(triple) => {
                coordinator.agree_narrow_prepare(rank, Ok(()))?;
                triple
            }
            Err(err) => {
                return Err(coordinator
                    .agree_narrow_prepare(rank, Err(err.clone()))
                    .err()
                    .unwrap_or(err));
            }
        }
    } else {
        staged?
    };
    submit_staged_backend(
        worker,
        backend,
        coordinator,
        graph_index,
        Some(plan),
        fence,
        requires_empty_queue,
        blocks_following,
        true,
    )?;
    if record_step_metrics {
        observe_submission(worker.metrics, &worker.scheduler, plan, backend.outstanding())?;
        worker.metrics.scheduler_trace.submitted(
            super::super::observation::monotonic_ns(),
            graph_index,
            plan,
            blocks_following,
        );
    }
    let completion = poll_until_fence(backend, fence, coordinator, worker.metrics)?;
    let kind = backend.manifest().graphs[completion.graph_index].kind;
    let host_restore_lanes =
        if record_step_metrics && kind == GraphKind::Restore && backend.host_snapshot_overflow_active() {
            plan.lanes.len() as u64
        } else {
            0
        };
    worker.complete_with_metrics(kind, completion, record_step_metrics)?;
    if host_restore_lanes != 0 {
        worker.metrics.record_host_dram_restores(host_restore_lanes);
    }
    Ok(())
}

fn execute_zero_live<B: RankBackend>(
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    graph_index: usize,
) -> Result<()> {
    let fence = backend.next_fence()?;
    {
        let inputs = worker
            .inputs
            .as_mut()
            .expect("worker inputs initialized before zero-live submission");
        inputs.pack_zero_live(graph_index, worker.config)?;
    }
    submit_staged_backend(
        worker,
        backend,
        coordinator,
        graph_index,
        None,
        fence,
        true,
        true,
        false,
    )?;
    let completion = poll_until_fence(backend, fence, coordinator, worker.metrics)?;
    worker.check_async_transfers()?;
    for record in completion.records.iter() {
        if record.status == 3 {
            return Err(ExecutionError::Device {
                code: record.error_code,
            }
            .into());
        }
    }
    Ok(())
}

static ZERO_LOGPROB_GATE: [u8; crate::execution::REQUEST_LANES * size_of::<i32>()] =
    [0u8; crate::execution::REQUEST_LANES * size_of::<i32>()];

const POLL_SPIN_LIMIT: Duration = Duration::from_micros(150);
const POLL_SLEEP_INTERVAL: Duration = Duration::from_micros(50);

#[allow(clippy::too_many_arguments)]
fn submit_staged_backend<B: RankBackend>(
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    graph_index: usize,
    step: Option<&ScheduledStep>,
    fence: Fence,
    requires_empty_queue: bool,
    blocks_following: bool,
    include_logprobs: bool,
) -> Result<()> {
    submit_staged_backend_with_grammar_readback(
        worker,
        backend,
        coordinator,
        graph_index,
        step,
        fence,
        requires_empty_queue,
        blocks_following,
        include_logprobs,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn submit_staged_backend_with_grammar_readback<B: RankBackend>(
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    graph_index: usize,
    step: Option<&ScheduledStep>,
    fence: Fence,
    requires_empty_queue: bool,
    blocks_following: bool,
    include_logprobs: bool,
    allow_grammar_readback: bool,
) -> Result<()> {
    let gate_bytes = worker.config.limits.request_capacity() * size_of::<i32>();
    let mut any_flag = false;
    let mut any_count = false;
    if include_logprobs
        && (worker.config.max_top_logprobs != 0 || worker.config.logprob_token_id_capacity != 0)
        && let Some(step) = step
    {
        for lane in &step.lanes {
            let slot = lane.request.slot as usize;
            if let Some(active) = &worker.active[slot] {
                if worker.config.max_top_logprobs != 0 && active.incoming.prompt.logprobs {
                    any_flag = true;
                }
                if worker.config.logprob_token_id_capacity != 0
                    && !active.incoming.prompt.logprob_token_ids.is_empty()
                {
                    any_count = true;
                }
            }
        }
    }
    let mut flags_owned = if any_flag || (worker.config.max_top_logprobs != 0 && gate_bytes > ZERO_LOGPROB_GATE.len()) {
        vec![0u8; gate_bytes]
    } else {
        Vec::new()
    };
    let mut counts_owned = if any_count || (worker.config.logprob_token_id_capacity != 0 && gate_bytes > ZERO_LOGPROB_GATE.len()) {
        vec![0u8; gate_bytes]
    } else {
        Vec::new()
    };
    let mut selections = Vec::new();
    if (any_flag || any_count)
        && let Some(step) = step
    {
        for lane in &step.lanes {
            let slot = lane.request.slot as usize;
            if let Some(active) = &worker.active[slot] {
                let start = slot * size_of::<i32>();
                let end = start + size_of::<i32>();
                if any_flag && active.incoming.prompt.logprobs {
                    flags_owned[start..end].copy_from_slice(&1i32.to_ne_bytes());
                }
                if any_count {
                    let ids = &active.incoming.prompt.logprob_token_ids;
                    counts_owned[start..end].copy_from_slice(&(ids.len() as i32).to_ne_bytes());
                    if !ids.is_empty() {
                        selections.push((
                            slot,
                            ids.iter()
                                .flat_map(|id| id.to_ne_bytes())
                                .collect::<Vec<_>>(),
                        ));
                    }
                }
            }
        }
    }
    if let Some(aborted) = coordinator.is_aborted() {
        if let Some(inputs) = worker.inputs.as_mut() {
            inputs.invalidate_mask_caches();
        }
        return Err(aborted);
    }
    if let Err(err) = worker.check_async_transfers() {
        if let Some(inputs) = worker.inputs.as_mut() {
            inputs.invalidate_mask_caches();
        }
        return Err(err);
    }
    let result = {
        let inputs = worker
            .inputs
            .as_ref()
            .expect("worker inputs initialized before submission");
        let mut uploads = crate::model::Inputs::uploads(inputs);
        let (binds_requested, binds_counts, binds_token_ids) =
            inputs.graph_logprob_bindings(graph_index);
        if worker.config.max_top_logprobs != 0 && binds_requested {
            let bytes = if !flags_owned.is_empty() {
                &flags_owned[..gate_bytes]
            } else {
                &ZERO_LOGPROB_GATE[..gate_bytes]
            };
            uploads.push(Upload {
                buffer: "logprob_requested",
                offset: 0,
                bytes,
            });
        }
        if worker.config.logprob_token_id_capacity != 0 && binds_counts {
            let bytes = if !counts_owned.is_empty() {
                &counts_owned[..gate_bytes]
            } else {
                &ZERO_LOGPROB_GATE[..gate_bytes]
            };
            uploads.push(Upload {
                buffer: "logprob_token_id_counts",
                offset: 0,
                bytes,
            });
            if binds_token_ids {
                for (slot, bytes) in &selections {
                    uploads.push(Upload {
                        buffer: "logprob_token_ids",
                        offset: slot * crate::execution::MAX_LOGPROB_TOKEN_IDS * size_of::<i32>(),
                        bytes,
                    });
                }
            }
        }
        let read_grammar_drafts = allow_grammar_readback
            && step.is_some_and(|step| {
                step.lanes
                    .iter()
                    .any(|lane| lane_has_draft_dependent_grammar_mask(worker, lane))
            });
        backend.submit_step_with_options(
            graph_index,
            &uploads,
            requires_empty_queue,
            blocks_following,
            read_grammar_drafts,
        )
    };
    match result {
        Ok(Some(submitted)) if submitted == fence => Ok(()),
        Ok(_) => {
            if let Some(inputs) = worker.inputs.as_mut() {
                inputs.invalidate_mask_caches();
            }
            Err("DP-EP executor refused a reserved submission".into())
        }
        Err(err) => {
            if let Some(inputs) = worker.inputs.as_mut() {
                inputs.invalidate_mask_caches();
            }
            Err(err)
        }
    }
}

fn poll_until_fence<B: RankBackend>(
    backend: &mut B,
    expected: Fence,
    coordinator: &DpEpCoordinator,
    metrics: &super::super::metrics::Metrics,
) -> Result<FrameCompletion> {
    let started = Instant::now();
    loop {
        if let Some(completion) = backend.poll()? {
            if completion.fence != expected {
                return Err("DP-EP completion fence mismatch".into());
            }
            return Ok(completion);
        }
        if let Some(aborted) = coordinator.is_aborted() {
            return Err(aborted);
        }
        check_async_transfers_health(metrics)?;
        if started.elapsed() < POLL_SPIN_LIMIT {
            std::hint::spin_loop();
        } else if !backend.park() {
            if backend.prefers_spin() {
                thread::yield_now();
            } else {
                thread::sleep(POLL_SLEEP_INTERVAL);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn submit_staged_chained_split<B: RankBackend>(
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    graph_index: usize,
    step: Option<&ScheduledPlan>,
    fence: Fence,
    is_proposal: bool,
) -> Result<()> {
    let gate_bytes = worker.config.limits.request_capacity() * size_of::<i32>();
    let mut any_flag = false;
    let mut any_count = false;
    if !is_proposal
        && (worker.config.max_top_logprobs != 0 || worker.config.logprob_token_id_capacity != 0)
        && let Some(step) = step
    {
        for lane in &step.lanes {
            let slot = lane.request.slot as usize;
            if let Some(active) = &worker.active[slot] {
                if worker.config.max_top_logprobs != 0 && active.incoming.prompt.logprobs {
                    any_flag = true;
                }
                if worker.config.logprob_token_id_capacity != 0
                    && !active.incoming.prompt.logprob_token_ids.is_empty()
                {
                    any_count = true;
                }
            }
        }
    }
    let mut flags_owned = if any_flag
        || (worker.config.max_top_logprobs != 0 && gate_bytes > ZERO_LOGPROB_GATE.len())
    {
        vec![0u8; gate_bytes]
    } else {
        Vec::new()
    };
    let mut counts_owned = if any_count
        || (worker.config.logprob_token_id_capacity != 0 && gate_bytes > ZERO_LOGPROB_GATE.len())
    {
        vec![0u8; gate_bytes]
    } else {
        Vec::new()
    };
    let mut selections = Vec::new();
    if (any_flag || any_count)
        && let Some(step) = step
    {
        for lane in &step.lanes {
            let slot = lane.request.slot as usize;
            if let Some(active) = &worker.active[slot] {
                let start = slot * size_of::<i32>();
                let end = start + size_of::<i32>();
                if any_flag && active.incoming.prompt.logprobs {
                    flags_owned[start..end].copy_from_slice(&1i32.to_ne_bytes());
                }
                if any_count {
                    let ids = &active.incoming.prompt.logprob_token_ids;
                    counts_owned[start..end].copy_from_slice(&(ids.len() as i32).to_ne_bytes());
                    if !ids.is_empty() {
                        selections.push((
                            slot,
                            ids.iter()
                                .flat_map(|id| id.to_ne_bytes())
                                .collect::<Vec<_>>(),
                        ));
                    }
                }
            }
        }
    }
    if let Some(aborted) = coordinator.is_aborted() {
        if let Some(inputs) = worker.inputs.as_mut() {
            inputs.invalidate_mask_caches();
        }
        return Err(aborted);
    }
    if let Err(err) = worker.check_async_transfers() {
        if let Some(inputs) = worker.inputs.as_mut() {
            inputs.invalidate_mask_caches();
        }
        return Err(err);
    }
    let result = {
        let inputs = worker
            .inputs
            .as_ref()
            .expect("worker inputs initialized before chained split submission");
        let mut uploads = crate::model::Inputs::uploads(inputs);
        let (binds_requested, binds_counts, binds_token_ids) =
            inputs.graph_logprob_bindings(graph_index);
        if worker.config.max_top_logprobs != 0 && binds_requested {
            let bytes = if !flags_owned.is_empty() {
                &flags_owned[..gate_bytes]
            } else {
                &ZERO_LOGPROB_GATE[..gate_bytes]
            };
            uploads.push(Upload {
                buffer: "logprob_requested",
                offset: 0,
                bytes,
            });
        }
        if worker.config.logprob_token_id_capacity != 0 && binds_counts {
            let bytes = if !counts_owned.is_empty() {
                &counts_owned[..gate_bytes]
            } else {
                &ZERO_LOGPROB_GATE[..gate_bytes]
            };
            uploads.push(Upload {
                buffer: "logprob_token_id_counts",
                offset: 0,
                bytes,
            });
            if binds_token_ids {
                for (slot, bytes) in &selections {
                    uploads.push(Upload {
                        buffer: "logprob_token_ids",
                        offset: slot * crate::execution::MAX_LOGPROB_TOKEN_IDS * size_of::<i32>(),
                        bytes,
                    });
                }
            }
        }
        if is_proposal {
            backend.submit_chained_split_proposal(graph_index, &uploads)
        } else {
            backend.submit_chained_split_verify(graph_index, &uploads)
        }
    };
    match result {
        Ok(Some(submitted)) if submitted == fence => Ok(()),
        Ok(_) => {
            if let Some(inputs) = worker.inputs.as_mut() {
                inputs.invalidate_mask_caches();
            }
            Err("DP-EP executor refused a chained split submission".into())
        }
        Err(err) => {
            if let Some(inputs) = worker.inputs.as_mut() {
                inputs.invalidate_mask_caches();
            }
            Err(err)
        }
    }
}

fn poll_chained_split_pair<B: RankBackend>(
    backend: &mut B,
    prop_fence: Fence,
    verify_fence: Fence,
    coordinator: &DpEpCoordinator,
    metrics: &super::super::metrics::Metrics,
) -> Result<(FrameCompletion, FrameCompletion)> {
    let prop_completion = poll_until_fence(backend, prop_fence, coordinator, metrics)?;
    let verify_completion = poll_until_fence(backend, verify_fence, coordinator, metrics)?;
    Ok((prop_completion, verify_completion))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        execution::{CollectiveClass, CompletionRecord, ExecutionTiming, TokenVector},
        frontend::{Asset, Frontend, FrontendAssets},
        grammar::GrammarCompiler,
        model::{ParallelismContract, SamplingParameters, SamplingRanges, testing},
        scheduler::SchedulerLimits,
        server::{GenerationEvent, Prompt},
    };
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::collections::HashMap;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;

    /// Shared cross-rank collective barrier checking EP collective invariants on every
    /// collective wave across `W` real worker threads.
    struct MockEpFabric {
        world_size: usize,
        ep_hetero_recv_tokens: usize,
        barrier: Barrier,
        wave_entries: Mutex<Vec<(usize, CollectiveClass, usize, usize, bool)>>,
        observed_waves: Mutex<Vec<Vec<(usize, CollectiveClass, usize, bool)>>>,
        observed_submit_flags: Mutex<Vec<(usize, GraphKind, bool, bool, bool)>>,
        observed_launches: Mutex<Vec<(usize, String, GraphKind, bool, usize)>>,
        observed_split_verify_lengths: Mutex<Vec<(usize, String, Vec<i32>)>>,
        fail_rank_at_wave: Option<(usize, usize)>,
        fail_proposal_rank: Option<(usize, bool)>,
        prefill_gpu_ns_by_rank: Option<Vec<u64>>,
        graph_gpu_ns_by_name: Option<HashMap<String, u64>>,
        emit_forbidden_token_when_unmasked: Option<u32>,
        multi_token_grammar_verifies: AtomicUsize,
        zero_live_packed_verifies: AtomicUsize,
        chained_proposals: AtomicUsize,
        chained_verifies: AtomicUsize,
        read_grammar_drafts_count: AtomicUsize,
        max_outstanding_frames: AtomicUsize,
        confidence_override: Mutex<Option<f32>>,
        confidence_shift_at_chained_proposals: AtomicUsize,
        confidence_shift_at_split_verifies: AtomicUsize,
        confidence_shift_target_bits: std::sync::atomic::AtomicU32,
        total_split_verifies: AtomicUsize,
    }

    impl MockEpFabric {
        fn new(world_size: usize, ep_hetero_recv_tokens: usize) -> Self {
            Self {
                world_size,
                ep_hetero_recv_tokens,
                barrier: Barrier::new(world_size),
                wave_entries: Mutex::new(Vec::with_capacity(world_size)),
                observed_waves: Mutex::new(Vec::new()),
                observed_submit_flags: Mutex::new(Vec::new()),
                observed_launches: Mutex::new(Vec::new()),
                observed_split_verify_lengths: Mutex::new(Vec::new()),
                fail_rank_at_wave: None,
                fail_proposal_rank: None,
                prefill_gpu_ns_by_rank: None,
                graph_gpu_ns_by_name: None,
                emit_forbidden_token_when_unmasked: None,
                multi_token_grammar_verifies: AtomicUsize::new(0),
                zero_live_packed_verifies: AtomicUsize::new(0),
                chained_proposals: AtomicUsize::new(0),
                chained_verifies: AtomicUsize::new(0),
                read_grammar_drafts_count: AtomicUsize::new(0),
                max_outstanding_frames: AtomicUsize::new(0),
                confidence_override: Mutex::new(None),
                confidence_shift_at_chained_proposals: AtomicUsize::new(0),
                confidence_shift_at_split_verifies: AtomicUsize::new(0),
                confidence_shift_target_bits: std::sync::atomic::AtomicU32::new(0),
                total_split_verifies: AtomicUsize::new(0),
            }
        }

        fn set_confidence_override(&self, value: Option<f32>) {
            *self.confidence_override.lock().unwrap() = value;
        }

        fn arm_confidence_shift_at_chained_proposals(&self, after_count: usize, target: f32) {
            self.confidence_shift_target_bits
                .store(target.to_bits(), Ordering::Release);
            self.confidence_shift_at_chained_proposals
                .store(after_count, Ordering::Release);
        }

        fn arm_confidence_shift_at_split_verifies(&self, after_count: usize, target: f32) {
            self.confidence_shift_target_bits
                .store(target.to_bits(), Ordering::Release);
            self.confidence_shift_at_split_verifies
                .store(after_count, Ordering::Release);
        }

        fn with_proposal_failure(mut self, rank: usize, is_narrow: bool) -> Self {
            self.fail_proposal_rank = Some((rank, is_narrow));
            self
        }

        fn with_prefill_gpu_ns_by_rank(mut self, ns: Vec<u64>) -> Self {
            self.prefill_gpu_ns_by_rank = Some(ns);
            self
        }

        fn with_forbidden_probe(mut self, token: u32) -> Self {
            self.emit_forbidden_token_when_unmasked = Some(token);
            self
        }

        fn split_verify_lengths(&self) -> Vec<(usize, String, Vec<i32>)> {
            self.observed_split_verify_lengths.lock().unwrap().clone()
        }

        fn record_launch(
            &self,
            rank: usize,
            name: &str,
            kind: GraphKind,
            is_narrow: bool,
            live_rows: usize,
        ) {
            self.observed_launches.lock().unwrap().push((
                rank,
                name.to_owned(),
                kind,
                is_narrow,
                live_rows,
            ));
        }

        fn clear_launches(&self) {
            self.observed_launches.lock().unwrap().clear();
        }

        fn launches(&self) -> Vec<(usize, String, GraphKind, bool, usize)> {
            self.observed_launches.lock().unwrap().clone()
        }

        fn with_failure(mut self, rank: usize, wave: usize) -> Self {
            self.fail_rank_at_wave = Some((rank, wave));
            self
        }

        fn collective_sync(
            &self,
            rank: usize,
            class: CollectiveClass,
            graph_index: usize,
            effective_tokens: usize,
            live: bool,
        ) -> Result<()> {
            let wave_index = {
                let mut entries = self.wave_entries.lock().unwrap();
                entries.push((rank, class, graph_index, effective_tokens, live));
                self.observed_waves.lock().unwrap().len()
            };
            let leader = self.barrier.wait();
            if leader.is_leader() {
                let mut entries = self.wave_entries.lock().unwrap();
                assert_eq!(entries.len(), self.world_size);
                let first_class = entries[0].1;
                let mut total_tokens = 0usize;
                let mut distinct_graphs = std::collections::HashSet::new();
                for &(_, c, g, t, _) in entries.iter() {
                    assert_eq!(
                        c, first_class,
                        "EP collective violation: mixed {first_class:?} and {c:?} in one wave"
                    );
                    total_tokens += t;
                    distinct_graphs.insert(g);
                }
                if distinct_graphs.len() > 1 {
                    assert!(
                        total_tokens <= self.ep_hetero_recv_tokens,
                        "hetero EP wave total tokens {total_tokens} exceeds budget {}",
                        self.ep_hetero_recv_tokens
                    );
                }
                let snapshot = entries
                    .iter()
                    .map(|&(r, c, g, _, l)| (r, c, g, l))
                    .collect();
                entries.clear();
                self.observed_waves.lock().unwrap().push(snapshot);
            }
            self.barrier.wait();
            if let Some((fail_rank, fail_wave)) = self.fail_rank_at_wave
                && rank == fail_rank
                && wave_index >= fail_wave
            {
                return Err(ExecutionError::Device { code: 7 }.into());
            }
            Ok(())
        }
    }

    struct MockRankBackend {
        rank: usize,
        manifest: ExecutionManifest,
        fabric: Arc<MockEpFabric>,
        next_fence: u64,
        pending: VecDeque<FrameCompletion>,
        chained_proposal_pending: bool,
        /// Simulated per-slot state: (generation, consumed, generated, max_new, eos, is_grammar)
        slots: Vec<(i64, i64, i64, i64, u32, bool)>,
        /// Target token sequence to emit for grammar-constrained lanes.
        grammar_target: Vec<u32>,
        /// Resident `sampling_grammar_mask` words (`[slots * words]`).
        slot_mask: Vec<i32>,
        /// Resident zero-initialized device `packed_grammar_mask` (`[max_batch * width * words]`).
        packed_grammar_mask: Vec<i32>,
        packed_grammar_layout: Option<crate::execution::PackedGrammarLayout>,
        /// Family-isolated SplitProposalStorage hand-off: `(is_narrow, batch, width, drafts, draft_rows)`.
        last_proposal: Option<(bool, usize, usize, usize, Vec<Vec<i32>>)>,
        /// Round counter driving deterministic low/high proposal confidence for verifier selection.
        split_round_counter: usize,
        /// Two-frame completion ring retained across SplitProposal to mirror device ring behavior.
        completion_frames: [Vec<CompletionRecord>; 2],
        words: usize,
        vocab: usize,
    }

    impl MockRankBackend {
        fn new(
            rank: usize,
            manifest: ExecutionManifest,
            config: &ModelConfig,
            fabric: Arc<MockEpFabric>,
            grammar_target: Vec<u32>,
        ) -> Self {
            let slots_cap = config.limits.request_capacity();
            let words = config.contract.vocabulary.div_ceil(32);
            let eos = config.eos_token_ids[0];
            let packed_grammar_layout = manifest.packed_grammar_layout();
            let packed_grammar_mask = packed_grammar_layout.map_or_else(Vec::new, |layout| {
                // Zero-initialized on device (= deny all before upload), matching real CUDA bootstrap.
                vec![0i32; layout.batch_capacity * layout.width * layout.mask_words]
            });
            let cap = manifest.request_capacity();
            Self {
                rank,
                manifest,
                fabric,
                next_fence: 1,
                pending: VecDeque::new(),
                chained_proposal_pending: false,
                slots: vec![(0, 0, 0, 0, eos, false); slots_cap],
                grammar_target,
                slot_mask: vec![-1; slots_cap * words],
                packed_grammar_mask,
                packed_grammar_layout,
                last_proposal: None,
                split_round_counter: 0,
                completion_frames: [
                    vec![CompletionRecord::default(); cap],
                    vec![CompletionRecord::default(); cap],
                ],
                words,
                vocab: config.contract.vocabulary,
            }
        }

        fn mask_allows(slice: &[i32], token: u32) -> bool {
            let idx = (token as usize) / 32;
            let bit = (token as usize) % 32;
            slice
                .get(idx)
                .is_some_and(|&word| ((word as u32) >> bit) & 1 != 0)
        }

        fn first_allowed(slice: &[i32], vocab: usize) -> Option<u32> {
            for t in 0..vocab {
                if Self::mask_allows(slice, t as u32) {
                    return Some(t as u32);
                }
            }
            None
        }
    }

    impl RankBackend for MockRankBackend {
        fn manifest(&self) -> &ExecutionManifest {
            &self.manifest
        }

        fn next_fence(&self) -> Result<Fence> {
            Ok(Fence(self.next_fence))
        }

        fn outstanding(&self) -> usize {
            self.pending.len()
        }

        fn submit_step(
            &mut self,
            graph_index: usize,
            uploads: &[Upload<'_>],
            requires_empty_queue: bool,
            blocks_following: bool,
        ) -> Result<Option<Fence>> {
            self.submit_step_with_options(
                graph_index,
                uploads,
                requires_empty_queue,
                blocks_following,
                true,
            )
        }

        fn submit_step_with_options(
            &mut self,
            graph_index: usize,
            uploads: &[Upload<'_>],
            requires_empty_queue: bool,
            blocks_following: bool,
            read_grammar_drafts: bool,
        ) -> Result<Option<Fence>> {
            if !self.pending.is_empty() {
                return Ok(None);
            }
            self.submit_mock_inner(
                graph_index,
                uploads,
                requires_empty_queue,
                blocks_following,
                !read_grammar_drafts,
            )
        }

        fn submit_chained_split_proposal(
            &mut self,
            graph_index: usize,
            uploads: &[Upload<'_>],
        ) -> Result<Option<Fence>> {
            if !self.pending.is_empty() {
                return Ok(None);
            }
            let graph = &self.manifest.graphs[graph_index];
            assert!(
                self.manifest.is_split_proposal(graph),
                "submit_chained_split_proposal must target a SplitProposal graph"
            );
            let res = self.submit_mock_inner(graph_index, uploads, true, false, true)?;
            if res.is_some() {
                self.chained_proposal_pending = true;
                let count = self.fabric.chained_proposals.fetch_add(1, Ordering::Relaxed) + 1;
                let shift_at = self
                    .fabric
                    .confidence_shift_at_chained_proposals
                    .load(Ordering::Acquire);
                if shift_at != 0 && count == shift_at {
                    let target = f32::from_bits(
                        self.fabric
                            .confidence_shift_target_bits
                            .load(Ordering::Acquire),
                    );
                    self.fabric.set_confidence_override(Some(target));
                }
                self.fabric
                    .max_outstanding_frames
                    .fetch_max(self.pending.len(), Ordering::Relaxed);
            }
            Ok(res)
        }

        fn submit_chained_split_verify(
            &mut self,
            graph_index: usize,
            uploads: &[Upload<'_>],
        ) -> Result<Option<Fence>> {
            assert!(
                self.pending.len() == 1 && self.chained_proposal_pending,
                "submit_chained_split_verify must immediately follow an in-flight chained SplitProposal"
            );
            let graph = &self.manifest.graphs[graph_index];
            assert!(
                !self.manifest.is_split_proposal(graph)
                    && graph.confidence_width == 0
                    && matches!(
                        graph.kind,
                        GraphKind::Speculative
                            | GraphKind::Decode
                            | GraphKind::Prefill
                            | GraphKind::TerminalPrefill
                    ),
                "submit_chained_split_verify must target a zero-confidence SplitVerify or zero-live partner graph"
            );
            let res = self.submit_mock_inner(graph_index, uploads, false, true, false)?;
            if res.is_some() {
                self.chained_proposal_pending = false;
                self.fabric.chained_verifies.fetch_add(1, Ordering::Relaxed);
                self.fabric
                    .max_outstanding_frames
                    .fetch_max(self.pending.len(), Ordering::Relaxed);
            }
            Ok(res)
        }

        fn poll(&mut self) -> Result<Option<FrameCompletion>> {
            let out = self.pending.pop_front();
            if self.pending.is_empty() {
                self.chained_proposal_pending = false;
            }
            Ok(out)
        }

        fn park(&self) -> bool {
            false
        }
    }

    impl MockRankBackend {
        fn submit_mock_inner(
            &mut self,
            graph_index: usize,
            uploads: &[Upload<'_>],
            requires_empty_queue: bool,
            blocks_following: bool,
            skip_grammar_drafts_readback: bool,
        ) -> Result<Option<Fence>> {
            let fence = Fence(self.next_fence);
            self.next_fence += 1;
            let graph = self.manifest.graphs[graph_index].clone();
            if self.manifest.is_split_proposal(&graph) && !skip_grammar_drafts_readback {
                self.fabric
                    .read_grammar_drafts_count
                    .fetch_add(1, Ordering::Relaxed);
            }
            if !self.manifest.is_split_proposal(&graph)
                && graph.kind == GraphKind::Speculative
                && graph.name.contains("packed-verify")
            {
                let vcount = self
                    .fabric
                    .total_split_verifies
                    .fetch_add(1, Ordering::Relaxed)
                    + 1;
                let shift_at = self
                    .fabric
                    .confidence_shift_at_split_verifies
                    .load(Ordering::Acquire);
                if shift_at != 0 && vcount == shift_at {
                    let target = f32::from_bits(
                        self.fabric
                            .confidence_shift_target_bits
                            .load(Ordering::Acquire),
                    );
                    self.fabric.set_confidence_override(Some(target));
                }
            }
            let class = self.manifest.collective_class(&graph);

            let mut by_buf: HashMap<&str, &[u8]> = HashMap::new();
            let mut active_uploads: HashMap<&str, Vec<(usize, &[u8])>> = HashMap::new();
            for u in uploads {
                if u.buffer == "sampling_grammar_mask" {
                    let start_word = u.offset / 4;
                    for (i, chunk) in u.bytes.chunks_exact(4).enumerate() {
                        if start_word + i < self.slot_mask.len() {
                            self.slot_mask[start_word + i] =
                                i32::from_le_bytes(chunk.try_into().unwrap());
                        }
                    }
                } else if u.buffer == "packed_grammar_mask" {
                    let start_word = u.offset / 4;
                    for (i, chunk) in u.bytes.chunks_exact(4).enumerate() {
                        assert!(
                            start_word + i < self.packed_grammar_mask.len(),
                            "packed_grammar_mask upload out of bounds"
                        );
                        self.packed_grammar_mask[start_word + i] =
                            i32::from_le_bytes(chunk.try_into().unwrap());
                    }
                } else {
                    active_uploads
                        .entry(u.buffer)
                        .or_default()
                        .push((u.offset, u.bytes));
                    if u.offset == 0 {
                        by_buf.insert(u.buffer, u.bytes);
                    }
                }
            }
            let live_flag = by_buf
                .get("live_rows")
                .and_then(|b| b.get(..4))
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()) > 0)
                .unwrap_or(false);
            self.fabric.observed_submit_flags.lock().unwrap().push((
                self.rank,
                graph.kind,
                live_flag,
                requires_empty_queue,
                blocks_following,
            ));
            let read_i32s = |name: &str| -> Vec<i32> {
                by_buf
                    .get(name)
                    .map(|b| {
                        b.chunks_exact(4)
                            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                            .collect()
                    })
                    .unwrap_or_default()
            };
            let read_i64s = |name: &str| -> Vec<i64> {
                by_buf
                    .get(name)
                    .map(|b| {
                        b.chunks_exact(8)
                            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                            .collect()
                    })
                    .unwrap_or_default()
            };
            let read_active_i32 = |name: &str, row: usize| -> Option<i32> {
                active_uploads.get(name).and_then(|list| {
                    list.iter()
                        .find(|(off, _)| *off == row * 4)
                        .map(|(_, b)| i32::from_le_bytes(b[..4].try_into().unwrap()))
                })
            };
            let read_active_i64 = |name: &str, row: usize| -> Option<i64> {
                active_uploads.get(name).and_then(|list| {
                    list.iter()
                        .find(|(off, _)| *off == row * 8)
                        .map(|(_, b)| i64::from_le_bytes(b[..8].try_into().unwrap()))
                })
            };

            let live_rows = read_i32s("live_rows")
                .first()
                .copied()
                .or_else(|| read_i32s("admission_count").first().copied())
                .unwrap_or(0)
                .max(0) as usize;
            let qlens = read_i32s("query_lengths");
            let live_tokens = if live_rows == 0 {
                0
            } else if self.manifest.speculative_role(&graph) == Some(SpeculativeRole::SplitVerify) {
                let sum: usize = qlens
                    .iter()
                    .take(live_rows)
                    .map(|&q| q.max(0) as usize)
                    .sum();
                if sum > 0 {
                    sum.min(graph.packed_tokens())
                } else {
                    graph.packed_tokens()
                }
            } else if !qlens.is_empty() {
                qlens
                    .iter()
                    .take(live_rows)
                    .map(|&q| q.max(0) as usize)
                    .sum()
            } else {
                live_rows
            };

            self.fabric.record_launch(
                self.rank,
                &graph.name,
                graph.kind,
                graph.is_narrow(),
                live_rows,
            );
            if class != CollectiveClass::RankLocal {
                self.fabric.collective_sync(
                    self.rank,
                    class,
                    graph_index,
                    live_tokens,
                    live_rows > 0,
                )?;
            }

            let slots = read_i32s("row_slot_ids");
            let gens = read_i64s("row_generations");
            let prefix_limits = read_i32s("speculative_prefix_limits");
            let samples = read_i32s("sample_enabled");
            let cap = self.manifest.request_capacity();
            let mut records = vec![CompletionRecord::default(); cap];
            let mut speculative_survival = None;
            let mut proposal_confidence = None;
            let mut packed_grammar_drafts = None;
            let mut is_split_proposal = false;

            match graph.kind {
                GraphKind::Init | GraphKind::Restore => {
                    let adm_slots = read_i32s("admission_slots");
                    let adm_gens = read_i64s("admission_generations");
                    let adm_consumed = read_i64s("state_expected_consumed");
                    for row in 0..live_rows {
                        let slot = adm_slots[row] as usize;
                        let generation_id = adm_gens[row];
                        let consumed = adm_consumed.get(row).copied().unwrap_or(0).max(0);
                        let max_new = read_active_i64("admission_max_new_tokens", row).unwrap_or(32);
                        let is_gram =
                            read_active_i32("admission_grammar_enabled", row).unwrap_or(0) != 0;
                        if let Some(list) = active_uploads.get("admission_grammar_mask") {
                            let row_byte_off = row * self.words * 4;
                            if let Some((_, bytes)) = list.iter().find(|(off, _)| *off == row_byte_off)
                            {
                                for (w, chunk) in bytes.chunks_exact(4).enumerate() {
                                    self.slot_mask[slot * self.words + w] =
                                        i32::from_le_bytes(chunk.try_into().unwrap());
                                }
                            }
                        }
                        let eos = self.slots[slot].4;
                        self.slots[slot] = (generation_id, consumed, 0, max_new, eos, is_gram);
                        records[slot] = CompletionRecord {
                            generation: generation_id,
                            submission_sequence: fence.0 as i64,
                            consumed_tokens: consumed,
                            generated_tokens: 0,
                            token_id: -1,
                            status: 1,
                            ..Default::default()
                        };
                    }
                }
                GraphKind::Snapshot => {
                    for row in 0..live_rows {
                        let slot = slots[row] as usize;
                        let (generation_id, consumed, generated, _, _, _) = self.slots[slot];
                        records[slot] = CompletionRecord {
                            generation: generation_id,
                            submission_sequence: fence.0 as i64,
                            consumed_tokens: consumed,
                            generated_tokens: generated,
                            token_id: -1,
                            status: 1,
                            ..Default::default()
                        };
                    }
                }
                GraphKind::Resume => {
                    // Device `resume` samples the first token from the restored hidden state
                    // without advancing `consumed_tokens` (`consumed_tokens == start_position`).
                    for row in 0..live_rows {
                        let slot = slots[row] as usize;
                        let (generation_id, consumed, mut generated, max_new, eos, is_gram) =
                            self.slots[slot];
                        let smask =
                            &self.slot_mask[slot * self.words..(slot + 1) * self.words];
                        let want = if is_gram {
                            self.grammar_target
                                .get(generated as usize)
                                .copied()
                                .unwrap_or(eos)
                        } else {
                            b'R' as u32
                        };
                        let tok = if !is_gram || Self::mask_allows(smask, want) {
                            want
                        } else {
                            Self::first_allowed(smask, self.vocab).unwrap_or(eos)
                        };
                        generated += 1;
                        let finished = tok == eos || generated >= max_new;
                        self.slots[slot] = (generation_id, consumed, generated, max_new, eos, is_gram);
                        records[slot] = CompletionRecord {
                            generation: generation_id,
                            submission_sequence: fence.0 as i64,
                            consumed_tokens: consumed,
                            generated_tokens: generated,
                            token_id: tok as i64,
                            status: if finished { 2 } else { 1 },
                            ..Default::default()
                        };
                    }
                }
                GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill => {
                    for row in 0..live_rows {
                        let slot = slots[row] as usize;
                        let q = qlens[row] as i64;
                        let sample = samples.get(row).copied().unwrap_or(0) != 0
                            && (graph.kind != GraphKind::Prefill
                                || self.manifest.collective_class(&graph)
                                    == CollectiveClass::FullMainOnly);
                        let (generation_id, mut consumed, mut generated, max_new, eos, is_gram) =
                            self.slots[slot];
                        consumed += q;
                        let mut tok = -1i64;
                        let mut status = 1i64;
                        if sample {
                            let chosen = if is_gram {
                                let target = self
                                    .grammar_target
                                    .get(generated as usize)
                                    .copied()
                                    .unwrap_or(eos);
                                let smask =
                                    &self.slot_mask[slot * self.words..(slot + 1) * self.words];
                                if Self::mask_allows(smask, target) {
                                    target
                                } else {
                                    Self::first_allowed(smask, self.vocab).unwrap_or(eos)
                                }
                            } else {
                                b'A' as u32
                            };
                            tok = chosen as i64;
                            generated += 1;
                            if chosen == eos || generated >= max_new {
                                status = 2;
                            }
                        }
                        self.slots[slot] = (generation_id, consumed, generated, max_new, eos, is_gram);
                        records[slot] = CompletionRecord {
                            generation: gens[row],
                            submission_sequence: fence.0 as i64,
                            consumed_tokens: consumed,
                            generated_tokens: generated,
                            token_id: tok,
                            status,
                            ..Default::default()
                        };
                    }
                }
                GraphKind::Speculative => {
                    let width = graph.token_capacity;
                    let role = self.manifest.speculative_role(&graph);
                    if role == Some(SpeculativeRole::SplitProposal) {
                        is_split_proposal = true;
                        let drafts = graph.draft_tokens;
                        let round_idx = self.split_round_counter;
                        self.split_round_counter += 1;
                        let high_conf = round_idx % 2 == 1;
                        let mut conf = vec![
                            vec![0.0f32; self.manifest.completion_token_capacity - 1];
                            cap
                        ];
                        let mut draft_rows = vec![vec![0i32; drafts]; graph.batch_capacity];
                        let proposal_binds_packed_mask = self.manifest.graphs.iter().any(|cand| {
                            self.manifest.speculative_role(cand)
                                == Some(SpeculativeRole::SplitVerify)
                                && cand.is_narrow() == graph.is_narrow()
                                && cand.sampling_mode == graph.sampling_mode
                                && cand.batch_capacity == graph.batch_capacity
                                && cand.token_capacity == graph.token_capacity
                                && cand.draft_tokens == graph.draft_tokens
                                && cand.binds_packed_grammar_mask()
                        });
                        for row in 0..live_rows {
                            let slot = slots[row] as usize;
                            let (_gen_id, _consumed, generated, _max_new, eos, is_gram) =
                                self.slots[slot];
                            if is_gram && proposal_binds_packed_mask {
                                let smask =
                                    &self.slot_mask[slot * self.words..(slot + 1) * self.words];
                                assert!(
                                    smask.iter().all(|&w| w == -1),
                                    "SplitProposal with packed_grammar must neutralize 2D sampling_grammar_mask"
                                );
                            }
                            let conf_override = *self.fabric.confidence_override.lock().unwrap();
                            for j in 0..drafts {
                                conf[row][j] = if let Some(val) = conf_override {
                                    val
                                } else if high_conf || is_gram {
                                    0.95
                                } else if j == 0 {
                                    0.9
                                } else {
                                    0.1
                                };
                                let tok = if is_gram {
                                    self.grammar_target
                                        .get(generated as usize + j)
                                        .copied()
                                        .unwrap_or(eos)
                                } else {
                                    b'A' as u32 + ((generated as u32 + j as u32) % 26)
                                };
                                draft_rows[row][j] = tok as i32;
                            }
                        }
                        self.last_proposal = Some((
                            graph.is_narrow(),
                            graph.batch_capacity,
                            graph.token_capacity,
                            drafts,
                            draft_rows.clone(),
                        ));
                        proposal_confidence = Some(conf);
                        if self.packed_grammar_layout.is_some() && !skip_grammar_drafts_readback {
                            packed_grammar_drafts = Some(draft_rows);
                        }
                        if let Some((fail_rank, fail_narrow)) = self.fabric.fail_proposal_rank
                            && self.rank == fail_rank
                            && graph.is_narrow() == fail_narrow
                            && live_rows > 0
                        {
                            records[slots[0] as usize].status = 3;
                            records[slots[0] as usize].error_code = 42;
                        }
                    } else if role == Some(SpeculativeRole::SplitVerify) {
                        let (prop_narrow, prop_b, prop_w, prop_d, prop_drafts) = self
                            .last_proposal
                            .take()
                            .expect("SplitVerify requires matching preceding SplitProposal");
                        assert_eq!(
                            (prop_narrow, prop_b, prop_w, prop_d),
                            (
                                graph.is_narrow(),
                                graph.batch_capacity,
                                graph.token_capacity,
                                graph.draft_tokens,
                            ),
                            "SplitVerify must match same-family SplitProposalStorage"
                        );
                        let binds_packed_mask = graph
                            .input_bindings
                            .iter()
                            .any(|b| b.buffer_name == "packed_grammar_mask");
                        if binds_packed_mask {
                            let layout = self
                                .packed_grammar_layout
                                .expect("SplitVerify binding packed_grammar_mask requires layout");
                            let row_words = layout.width * layout.mask_words;
                            for row in 0..graph.batch_capacity {
                                let slice = &self.packed_grammar_mask
                                    [row * row_words..(row + 1) * row_words];
                                assert!(
                                    slice.iter().any(|&w| w != 0),
                                    "zero-initialized packed_grammar_mask row {row} was never uploaded/neutralized on rank {} (live_rows={live_rows})",
                                    self.rank
                                );
                            }
                            if live_rows == 0 {
                                self.fabric
                                    .zero_live_packed_verifies
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        let mut surv = vec![
                            vec![-1.0f32; self.manifest.completion_token_capacity - 1];
                            cap
                        ];
                        let per_row_budget = if live_rows > 0 {
                            (graph.packed_token_capacity / live_rows).max(1)
                        } else {
                            1
                        };
                        let host_query_lengths = prefix_limits.is_empty() && !qlens.is_empty();
                        if live_rows > 0 {
                            let staged: Vec<i32> = (0..live_rows)
                                .map(|row| {
                                    prefix_limits
                                        .get(row)
                                        .or_else(|| qlens.get(row))
                                        .copied()
                                        .unwrap_or(1)
                                })
                                .collect();
                            if host_query_lengths {
                                let sum: usize = staged.iter().map(|&v| v.max(0) as usize).sum();
                                assert!(
                                    sum <= graph.packed_token_capacity,
                                    "host QueryLength split verify sum {sum} exceeds packed capacity {}",
                                    graph.packed_token_capacity
                                );
                            }
                            self.fabric
                                .observed_split_verify_lengths
                                .lock()
                                .unwrap()
                                .push((self.rank, graph.name.clone(), staged));
                        }
                        for row in 0..live_rows {
                            let slot = slots[row] as usize;
                            let requested = prefix_limits
                                .get(row)
                                .or_else(|| qlens.get(row))
                                .copied()
                                .unwrap_or(1)
                                .max(1)
                                .min(width as i32) as usize;
                            let (generation_id, mut consumed, mut generated, max_new, eos, is_gram) =
                                self.slots[slot];
                            let remaining_budget = (max_new - generated).max(1) as usize;
                            let row_cap = if host_query_lengths {
                                requested.min(remaining_budget)
                            } else {
                                requested.min(remaining_budget).min(per_row_budget)
                            };
                            let smask =
                                &self.slot_mask[slot * self.words..(slot + 1) * self.words];
                            if is_gram {
                                if binds_packed_mask {
                                    assert!(
                                        smask.iter().all(|&w| w == -1),
                                        "SplitVerify with packed_grammar must neutralize 2D sampling_grammar_mask"
                                    );
                                } else {
                                    assert!(
                                        smask.iter().any(|&w| w != -1),
                                        "SplitVerify without packed_grammar_mask must preserve constrained 2D sampling_grammar_mask"
                                    );
                                }
                            }
                            let layout = self.packed_grammar_layout;
                            let mut emitted = Vec::with_capacity(row_cap);
                            let mut finished = false;
                            for pos in 0..row_cap {
                                let tok = if is_gram {
                                    let want = if pos == 0 {
                                        self.grammar_target
                                            .get(generated as usize)
                                            .copied()
                                            .unwrap_or(eos)
                                    } else {
                                        prop_drafts[row]
                                            .get(pos)
                                            .copied()
                                            .map(|t| t as u32)
                                            .or_else(|| {
                                                self.grammar_target
                                                    .get(generated as usize + pos)
                                                    .copied()
                                            })
                                            .unwrap_or(eos)
                                    };
                                    let pos_mask = if binds_packed_mask {
                                        let l = layout.unwrap();
                                        let off = (row * l.width + pos) * l.mask_words;
                                        let slice = &self.packed_grammar_mask[off..off + l.mask_words];
                                        if pos == 0 {
                                            assert!(
                                                slice.iter().any(|&w| w != -1),
                                                "active constrained SplitVerify lane must receive real llguidance packed_grammar_mask"
                                            );
                                        }
                                        slice
                                    } else {
                                        smask
                                    };
                                    assert!(
                                        Self::mask_allows(pos_mask, want),
                                        "packed_grammar_mask rejected expected grammar token {want} at pos={pos} generated={generated}"
                                    );
                                    if let Some(forbidden) =
                                        self.fabric.emit_forbidden_token_when_unmasked
                                        && forbidden != want
                                        && Self::mask_allows(pos_mask, forbidden)
                                    {
                                        forbidden
                                    } else {
                                        want
                                    }
                                } else {
                                    b'A' as u32 + ((generated as u32 + pos as u32) % 26)
                                };
                                emitted.push(tok);
                                if tok == eos || (generated + emitted.len() as i64) >= max_new {
                                    finished = true;
                                    break;
                                }
                            }
                            let offered = emitted.len().saturating_sub(1);
                            for d in 0..offered {
                                surv[slot][d] = 0.9;
                            }
                            if is_gram && binds_packed_mask && emitted.len() > 1 {
                                self.fabric
                                    .multi_token_grammar_verifies
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                            let accepted = emitted.len().saturating_sub(1).min(offered);
                            consumed += emitted.len() as i64;
                            generated += emitted.len() as i64;
                            let mut tokens = vec![-1i64; self.manifest.completion_token_capacity];
                            for (i, &t) in emitted.iter().enumerate() {
                                tokens[i] = t as i64;
                            }
                            let last_tok = emitted.last().map_or(-1, |&t| t as i64);
                            self.slots[slot] =
                                (generation_id, consumed, generated, max_new, eos, is_gram);
                            records[slot] = CompletionRecord {
                                generation: generation_id,
                                submission_sequence: fence.0 as i64,
                                consumed_tokens: consumed,
                                generated_tokens: generated,
                                token_id: last_tok,
                                status: if finished { 2 } else { 1 },
                                vector: Some(TokenVector {
                                    emitted_count: emitted.len() as i64,
                                    offered_drafts: offered as i64,
                                    accepted_drafts: accepted as i64,
                                    copy_offered_mask: 0,
                                    model_reserved: -1,
                                    draft_cache_consumed: consumed - 1,
                                    verification_width: width as i64,
                                    tokens,
                                }),
                                ..Default::default()
                            };
                        }
                        if width > 1 {
                            speculative_survival = Some(surv);
                        }
                    } else {
                        let mut surv = vec![
                            vec![-1.0f32; self.manifest.completion_token_capacity - 1];
                            cap
                        ];
                        for row in 0..live_rows {
                            let slot = slots[row] as usize;
                            let requested = qlens
                                .get(row)
                                .copied()
                                .unwrap_or(1)
                                .max(1)
                                .min(width as i32) as usize;
                            let (generation_id, mut consumed, mut generated, max_new, eos, is_gram) =
                                self.slots[slot];
                            let smask =
                                &self.slot_mask[slot * self.words..(slot + 1) * self.words];
                            if role == Some(SpeculativeRole::WidthOne)
                                && is_gram
                                && self.packed_grammar_layout.is_some()
                            {
                                assert!(
                                    smask.iter().any(|&w| w != -1),
                                    "WidthOne after split rounds must restore constrained 2D sampling_grammar_mask"
                                );
                            }
                            let remaining_budget = (max_new - generated).max(1) as usize;
                            let emit_count = if is_gram {
                                1
                            } else {
                                requested.min(remaining_budget)
                            };
                            let offered = emit_count.saturating_sub(1);
                            let mut emitted = Vec::with_capacity(emit_count);
                            let mut finished = false;
                            for pos in 0..emit_count {
                                let tok = if is_gram {
                                    let want = self
                                        .grammar_target
                                        .get(generated as usize + pos)
                                        .copied()
                                        .unwrap_or(eos);
                                    if Self::mask_allows(smask, want) {
                                        want
                                    } else {
                                        Self::first_allowed(smask, self.vocab).unwrap_or(eos)
                                    }
                                } else {
                                    b'A' as u32 + ((generated as u32 + pos as u32) % 26)
                                };
                                emitted.push(tok);
                                if pos < offered {
                                    surv[slot][pos] = 0.9;
                                }
                                if tok == eos || (generated + emitted.len() as i64) >= max_new {
                                    finished = true;
                                    break;
                                }
                            }
                            let accepted = emitted.len().saturating_sub(1).min(offered);
                            consumed += emitted.len() as i64;
                            generated += emitted.len() as i64;
                            let mut tokens = vec![-1i64; self.manifest.completion_token_capacity];
                            for (i, &t) in emitted.iter().enumerate() {
                                tokens[i] = t as i64;
                            }
                            let last_tok = emitted.last().map_or(-1, |&t| t as i64);
                            self.slots[slot] =
                                (generation_id, consumed, generated, max_new, eos, is_gram);
                            records[slot] = CompletionRecord {
                                generation: generation_id,
                                submission_sequence: fence.0 as i64,
                                consumed_tokens: consumed,
                                generated_tokens: generated,
                                token_id: last_tok,
                                status: if finished { 2 } else { 1 },
                                vector: Some(TokenVector {
                                    emitted_count: emitted.len() as i64,
                                    offered_drafts: offered as i64,
                                    accepted_drafts: accepted as i64,
                                    copy_offered_mask: 0,
                                    model_reserved: -1,
                                    draft_cache_consumed: consumed - 1,
                                    verification_width: width as i64,
                                    tokens,
                                }),
                                ..Default::default()
                            };
                        }
                        if width > 1 {
                            speculative_survival = Some(surv);
                        }
                    }
                }
                GraphKind::Decode => {
                    for row in 0..live_rows {
                        let slot = slots[row] as usize;
                        let (generation_id, mut consumed, mut generated, max_new, eos, is_gram) =
                            self.slots[slot];
                        let smask = &self.slot_mask[slot * self.words..(slot + 1) * self.words];
                        let tok = if is_gram {
                            let want = self
                                .grammar_target
                                .get(generated as usize)
                                .copied()
                                .unwrap_or(eos);
                            if Self::mask_allows(smask, want) {
                                want
                            } else {
                                Self::first_allowed(smask, self.vocab).unwrap_or(eos)
                            }
                        } else {
                            b'A' as u32 + (generated as u32 % 26)
                        };
                        consumed += 1;
                        generated += 1;
                        let finished = tok == eos || generated >= max_new;
                        self.slots[slot] =
                            (generation_id, consumed, generated, max_new, eos, is_gram);
                        records[slot] = CompletionRecord {
                            generation: generation_id,
                            submission_sequence: fence.0 as i64,
                            consumed_tokens: consumed,
                            generated_tokens: generated,
                            token_id: tok as i64,
                            status: if finished { 2 } else { 1 },
                            ..Default::default()
                        };
                    }
                }
                _ => {}
            }

            let token_cap = self.manifest.completion_token_capacity;
            for record in &mut records {
                if record.vector.is_none() {
                    let mut tokens = vec![-1i64; token_cap];
                    let emitted = i64::from(record.status != 0 && record.token_id >= 0);
                    if emitted > 0 {
                        tokens[0] = record.token_id;
                    }
                    record.vector = Some(TokenVector {
                        emitted_count: emitted,
                        offered_drafts: 0,
                        accepted_drafts: 0,
                        copy_offered_mask: 0,
                        model_reserved: -1,
                        draft_cache_consumed: if record.status != 0 {
                            (record.consumed_tokens - 1).max(0)
                        } else {
                            0
                        },
                        verification_width: 1,
                        tokens,
                    });
                }
            }

            if !is_split_proposal {
                let frame = (fence.0 as usize) & 1;
                self.completion_frames[frame] = records.clone();
            }

            let gpu_ns = if graph.kind.is_prefill()
                && let Some(by_rank) = &self.fabric.prefill_gpu_ns_by_rank
            {
                by_rank[self.rank]
            } else if let Some(by_name) = &self.fabric.graph_gpu_ns_by_name
                && let Some(&ns) = by_name.get(&graph.name)
            {
                ns
            } else {
                100_000
            };
            let wall_ns = if graph.kind.is_prefill()
                && let Some(by_rank) = &self.fabric.prefill_gpu_ns_by_rank
            {
                by_rank[self.rank]
            } else if let Some(by_name) = &self.fabric.graph_gpu_ns_by_name
                && let Some(&ns) = by_name.get(&graph.name)
            {
                ns
            } else {
                120_000
            };
            self.pending.push_back(FrameCompletion {
                fence,
                graph_index,
                timing: ExecutionTiming {
                    gpu_ns: [
                        Some(gpu_ns),
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                    ],
                    readiness: None,
                    wall_ns,
                    queued: !self.pending.is_empty(),
                },
                records: records.into(),
                logprobs: None,
                prompt_logprobs: None,
                proposal_confidence,
                speculative_survival,
                packed_grammar_drafts,
            });
            Ok(Some(fence))
        }
    }

    fn dp_ep_test_config_and_manifest() -> (ModelConfig, ExecutionManifest, Frontend) {
        let mut config = ModelConfig {
            completion_token_capacity: 8,
            max_top_logprobs: 0,
            logprob_token_id_capacity: 0,
            prepared_sequence_tokens: 1024,
            contract: testing::metadata(),
            identity: [41; 32],
            model_id: "dpep-test".into(),
            limits: SchedulerLimits {
                request_slots: 4,
                max_active: 4,
                max_sequence_tokens: 1024,
                prefill_chunk_size: 256,
                pages: 64,
                snapshots: 8,
            },
            eos_token_ids: vec![256],
            sampling_ranges: SamplingRanges::default(),
            sampling_defaults: SamplingParameters::default(),
            max_new_tokens: 64,
            speculative_widths: vec![1, 8],
            speculative_fixed_width: None,
            speculative_token_capacity: 32,
            decode_weight_bytes: 0,
            parallelism: ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 1024,
                ep_max_local_tokens: 1024,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        };
        config.contract.vocabulary = 260;

        let mut manifest = testing::manifest(&config);
        manifest.completion_token_capacity = 8;
        let words = config.contract.vocabulary.div_ceil(32);

        if let Some(comp) = manifest.buffers.iter_mut().find(|b| b.name == "completion_records") {
            comp.shape = vec![2, 4, 24];
            comp.strides = vec![96, 24, 1];
            comp.nbytes = 2 * 4 * 24 * 8;
        }
        for b in &mut manifest.buffers {
            if b.name == "sampling_grammar_mask" || b.name == "admission_grammar_mask" {
                b.shape = vec![4, words];
                b.strides = vec![words, 1];
                b.nbytes = 4 * words * 4;
            } else if b.name == "admission_prompt_histogram" {
                b.shape = vec![4, config.contract.vocabulary];
                b.strides = vec![config.contract.vocabulary, 1];
                b.nbytes = 4 * config.contract.vocabulary * 4;
            }
        }

        let base_spec = manifest
            .graphs
            .iter()
            .find(|g| g.kind == GraphKind::Speculative && g.token_capacity == 1)
            .expect("testing::manifest builds speculative graphs")
            .clone();
        let base_spec_sem = config.contract.graph(&base_spec.name).unwrap().clone();

        manifest.graphs.retain(|g| {
            g.kind != GraphKind::Decode && !(g.kind == GraphKind::Prefill && g.batch_capacity > 1)
        });
        config.contract.graphs.retain(|g| {
            manifest.graphs.iter().any(|mg| mg.name == g.graph)
        });

        let prefill_256 = manifest
            .graphs
            .iter()
            .find(|g| g.kind == GraphKind::Prefill && g.token_capacity == 256)
            .unwrap()
            .clone();
        let prefill_256_sem = config.contract.graph(&prefill_256.name).unwrap().clone();

        // Add prefill128 (FullMainOnly, no terminal twin) alongside prefill256 (EncoderOnly).
        let mut p128 = prefill_256.clone();
        p128.name = "prefill128".into();
        p128.token_capacity = 128;
        let mut p128_sem = prefill_256_sem.clone();
        p128_sem.graph = p128.name.clone();
        manifest.graphs.push(p128);
        config.contract.graphs.push(p128_sem);

        // Add terminal_prefill256 (makes prefill256 EncoderOnly while prefill128 stays FullMainOnly).
        let mut tp256 = prefill_256.clone();
        tp256.name = "terminal_prefill256".into();
        tp256.kind = GraphKind::TerminalPrefill;
        let mut tp256_sem = prefill_256_sem.clone();
        tp256_sem.graph = tp256.name.clone();
        tp256_sem.kind = crate::model::contract::GraphOperation::TerminalPrefill;
        manifest.graphs.push(tp256);
        config.contract.graphs.push(tp256_sem);

        // Add packed_prefill4x256 (EncoderOnly) and terminal_packed_prefill4x256 (FullMainOnly).
        for (name, kind, op) in [
            (
                "packed_prefill4x256",
                GraphKind::Prefill,
                crate::model::contract::GraphOperation::Prefill,
            ),
            (
                "terminal_packed_prefill4x256",
                GraphKind::TerminalPrefill,
                crate::model::contract::GraphOperation::TerminalPrefill,
            ),
        ] {
            let mut g = prefill_256.clone();
            g.name = name.into();
            g.kind = kind;
            g.batch_capacity = 4;
            g.token_capacity = 256;
            g.packed_token_capacity = 256;
            g.input_bindings.retain(|b| {
                b.buffer_name != "vision_token_indices" && b.buffer_name != "vision_feature_slot"
            });
            let mut sem = prefill_256_sem.clone();
            sem.graph = name.into();
            sem.kind = op;
            sem.inputs.retain(|inp| {
                inp.buffer != "vision_token_indices" && inp.buffer != "vision_feature_slot"
            });
            manifest.graphs.push(g);
            config.contract.graphs.push(sem);
        }

        manifest.graphs.retain(|g| g.kind != GraphKind::Speculative);
        config
            .contract
            .graphs
            .retain(|g| g.kind != crate::model::contract::GraphOperation::Speculative);

        // Add standard fused speculative graphs (`speculative{1,2,4}x1` and `speculative{1,2,4}x8`).
        for batch in [1usize, 2, 4] {
            for width in [1usize, 8] {
                let mut g = base_spec.clone();
                g.name = format!("speculative{batch}x{width}");
                g.batch_capacity = batch;
                g.token_capacity = width;
                g.packed_token_capacity = batch * width;
                g.draft_tokens = width - 1;
                g.confidence_width = 0;
                let mut sem = base_spec_sem.clone();
                sem.graph = g.name.clone();
                manifest.graphs.push(g);
                config.contract.graphs.push(sem);
            }
        }
        for g in &mut manifest.graphs {
            for b in &mut g.input_bindings {
                if let Some(desc) = manifest.buffers.iter().find(|d| d.name == b.buffer_name) {
                    b.nbytes = desc.nbytes;
                }
            }
        }
        let mut offsets = HashMap::new();
        let mut cursor = 16usize;
        for g in &mut manifest.graphs {
            for b in &mut g.input_bindings {
                let off = *offsets.entry(b.buffer_name.clone()).or_insert_with(|| {
                    let o = cursor;
                    cursor = (cursor + b.nbytes).next_multiple_of(16);
                    o
                });
                b.host_offset = off;
            }
        }
        manifest.input_frame_bytes = cursor;
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        crate::model::catalog::validate(&config, &manifest).unwrap();

        static SERIAL: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "flare-dpep-test-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        let tok_bytes = byte_tokenizer().to_string(false).unwrap().into_bytes();
        let tok_path = dir.join("tokenizer.json");
        std::fs::write(&tok_path, &tok_bytes).unwrap();
        let tmpl_bytes = b"{% mark %}{{ messages[0].content }}";
        let tmpl_path = dir.join("chat.jinja");
        std::fs::write(&tmpl_path, tmpl_bytes).unwrap();
        let frontend = Frontend::load(
            FrontendAssets {
                tokenizer: Asset {
                    range: None,
                    path: tok_path,
                    sha256: format!("{:x}", Sha256::digest(&tok_bytes)),
                },
                tokens: Default::default(),
                chat_template: Some(Asset {
                    range: None,
                    path: tmpl_path,
                    sha256: format!("{:x}", Sha256::digest(tmpl_bytes)),
                }),
            },
            Default::default(),
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        (config, manifest, frontend)
    }

    fn byte_tokenizer() -> tokenizers::Tokenizer {
        let mut vocab = serde_json::Map::new();
        for b in 0u32..256 {
            let s = if (0x20..0x7f).contains(&b) {
                char::from_u32(b).unwrap().to_string()
            } else {
                format!("<0x{b:02X}>")
            };
            vocab.insert(s, json!(b));
        }
        vocab.insert("<eos>".into(), json!(256));
        let raw = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 256, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": {"type": "Sequence", "decoders": [{"type": "ByteFallback"}]},
            "model": {"type": "BPE", "vocab": vocab, "merges": []}
        });
        tokenizers::Tokenizer::from_bytes(raw.to_string().as_bytes()).unwrap()
    }

    fn make_incoming(
        prompt: Prompt,
        metrics: Arc<super::super::super::metrics::Metrics>,
        guard: crate::execution::dp_ep::RankLoadGuard,
    ) -> (Incoming, super::super::Generation) {
        let (events, receiver) = tokio::sync::mpsc::channel(256);
        let (admission, admitted) = tokio::sync::oneshot::channel();
        let (first_token, first_token_ready) = tokio::sync::oneshot::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let failure = Arc::new(Mutex::new(None));
        let outcome = super::super::RequestOutcome::new(metrics.clone(), false);
        let incoming = Incoming {
            _capacity: None,
            _rank_load: Some(guard),
            arrival_ns: 1,
            publications: Default::default(),
            prompt_score_end: 0,
            prompt_scored: 0,
            prompt,
            events,
            admission: Mutex::new(Some(admission)),
            first_token: std::cell::Cell::new(Some(first_token)),
            cancelled: cancelled.clone(),
            failure: failure.clone(),
            outcome: outcome.clone(),
            metrics,
            observation: None,
            host_lookup: false,
            readmitted: false,
            blocked: None,
            pool_lookup: None,
            pool_lookup_started: None,
            pool_lookup_reissued: false,
            host_lookup_outcome: None,
            pool_plan: None,
            restore_wait: super::super::RestoreWait::default(),
            grammar_reasoning_mode: None,
            one_shot_mask: None,
            shadow_replica: false,
            narrow_request_id: 0,
        };
        let generation_id = super::super::Generation {
            events: receiver,
            _capacity: None,
            admission: admitted,
            first_token: Some(first_token_ready),
            cancelled,
            failure,
            outcome,
            enqueue_ns: None,
        };
        (incoming, generation_id)
    }

    fn plain_prompt(
        tokens: Vec<u32>,
        max_new_tokens: u32,
        grammar: Option<crate::grammar::RequestGrammar>,
    ) -> Prompt {
        let len = tokens.len();
        Prompt {
            tokens,
            message_boundaries: vec![],
            data: crate::model::PromptData {
                positions: (0..len as i64).map(|i| [i; 3]).collect(),
                vision_token_indices: vec![-1; len],
                ..Default::default()
            },
            conditioned_inputs: vec![],
            conditioning: vec![],
            sampling: crate::model::SamplingParameters::default(),
            core_parameters: Default::default(),
            max_new_tokens,
            reasoning_cut: None,
            stop_sequences: vec![],
            stop_strings: vec![],
            grammar,
            grammar_reasoning: None,
            tml_guard: None,
            dsml_guard: None,
            ignore_eos: false,
            logprobs: false,
            logprob_token_ids: vec![],
            prompt_logprobs: false,
            preserve_message_anchor: false,
        }
    }

    #[test]
    fn dp4_ep4_c1_plain_fused_speculative_and_grammar_with_blocking_barrier() {
        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));

        let grammar_bytes = br#"{"tool":"bash"}"#;
        let grammar_target: Vec<u32> = grammar_bytes
            .iter()
            .map(|&b| u32::from(b))
            .chain(std::iter::once(256u32))
            .collect();

        let mut senders = Vec::new();
        let mut threads = Vec::new();
        for rank in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(64);
            senders.push(tx);
            let cfg = config.clone();
            let fe = frontend.clone();
            let st = stop.clone();
            let m = metrics.clone();
            let fm = fleet_metrics.clone();
            let coord = coordinator.clone();
            let fab = fabric.clone();
            let man = manifest.clone();
            let target = grammar_target.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_scheduler(&cfg, &man, PolicyConfig::default()).unwrap();
                let mut worker = new_dp_ep_worker(&cfg, &fe, &st, &m, scheduler, rx, 64);
                worker.inputs = Some(crate::model::Inputs::new(&cfg, &man).unwrap());
                let mut backend = MockRankBackend::new(rank, man, &cfg, fab, target);
                let res = run_dp_ep_rank(rank, &mut worker, &mut backend, &coord, &fm);
                if let Err(err) = &res {
                    coord.abort(err.clone());
                }
                res
            }));
        }

        // 1. Send one plain C1 request on a single rank (3 idle peers must participate zero-live).
        let p1 = plain_prompt(vec![65; 80], 12, None);
        let (r1, g1) = router.route(&p1.tokens);
        let (inc1, mut gen1) = make_incoming(p1, metrics.clone(), g1);
        senders[r1].send(vec![inc1]).unwrap();
        coordinator.wake_all();

        let mut plain_tokens = Vec::new();
        while let Some(ev) = gen1.events.blocking_recv() {
            match ev {
                GenerationEvent::Token(t) => plain_tokens.push(t),
                GenerationEvent::Finished { generated_tokens, .. } => {
                    assert_eq!(generated_tokens, 12);
                    break;
                }
                GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => {
                    panic!("unexpected plain request error: {e}");
                }
                _ => {}
            }
        }
        assert_eq!(plain_tokens.len(), 12);
        assert!(metrics.snapshot(true).accepted_drafts > 0);

        // 2. Send one strict JSON-schema request exercising grammar-masked decode across 4 ranks.
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 260, &[256], &[]).unwrap();
        let grammar = compiler
            .compile_json_schema(&json!({"const": {"tool": "bash"}}))
            .unwrap();
        let p2 = plain_prompt(vec![66; 80], 32, Some(grammar));
        let (r2, g2) = router.route(&p2.tokens);
        let (inc2, mut gen2) = make_incoming(p2, metrics.clone(), g2);
        senders[r2].send(vec![inc2]).unwrap();
        coordinator.wake_all();

        let mut gram_tokens = Vec::new();
        while let Some(ev) = gen2.events.blocking_recv() {
            match ev {
                GenerationEvent::Token(t) => gram_tokens.push(t),
                GenerationEvent::Finished { reason, .. } => {
                    assert_eq!(reason, "stop");
                    break;
                }
                GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => {
                    panic!("unexpected grammar request error: {e}");
                }
                _ => {}
            }
        }
        let produced: Vec<u8> = gram_tokens
            .iter()
            .filter(|&&t| t < 256)
            .map(|&t| t as u8)
            .collect();
        assert_eq!(produced.as_slice(), grammar_bytes);

        // 3. Clean shutdown drain across all 4 rank threads.
        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for handle in threads {
            handle.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        assert!(!fabric.observed_waves.lock().unwrap().is_empty());
        let submit_flags = fabric.observed_submit_flags.lock().unwrap();
        // Zero-live submissions always set (requires_empty_queue = true, blocks_following = true).
        assert!(
            submit_flags
                .iter()
                .filter(|(_, _, live, _, _)| !live)
                .all(|(_, _, _, req_empty, blocks)| *req_empty && *blocks),
            "zero-live submissions must pass requires_empty_queue=true and blocks_following=true"
        );
        // Active grammar-constrained / terminal / init steps pass blocks_following=true.
        assert!(
            submit_flags
                .iter()
                .any(|(_, kind, live, req_empty, blocks)| {
                    *live && *kind == GraphKind::Speculative && *req_empty && *blocks
                }),
            "grammar-constrained speculative decode must pass (requires_empty_queue=true, blocks_following=true)"
        );
    }

    #[test]
    fn dp4_ep4_uneven_multi_rank_packed_prefill_hetero_overlap_and_cancel() {
        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));

        let mut senders = Vec::new();
        let mut threads = Vec::new();
        for rank in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(64);
            senders.push(tx);
            let cfg = config.clone();
            let fe = frontend.clone();
            let st = stop.clone();
            let m = metrics.clone();
            let fm = fleet_metrics.clone();
            let coord = coordinator.clone();
            let fab = fabric.clone();
            let man = manifest.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_scheduler(&cfg, &man, PolicyConfig::default()).unwrap();
                let mut worker = new_dp_ep_worker(&cfg, &fe, &st, &m, scheduler, rx, 64);
                worker.inputs = Some(crate::model::Inputs::new(&cfg, &man).unwrap());
                let mut backend = MockRankBackend::new(rank, man, &cfg, fab, vec![]);
                let res = run_dp_ep_rank(rank, &mut worker, &mut backend, &coord, &fm);
                if let Err(err) = &res {
                    coord.abort(err.clone());
                }
                res
            }));
        }

        // Submit 10 uneven requests across all 4 ranks (short prompts for packed terminal
        // prefill, long 320-token prompts triggering EncoderOnly prefill256 + terminal chunk,
        // plus one cancelled mid-flight).
        let mut gens: Vec<super::super::Generation> = Vec::new();
        for i in 0u32..10 {
            let len = if i % 3 == 0 { 320 } else { 64 };
            let mut prompt_tokens = vec![40 + (i % 20); len];
            prompt_tokens[0] = 10 + i;
            let p = plain_prompt(prompt_tokens, 10, None);
            let (r, g) = router.route(&p.tokens);
            let (inc, generation_id) = make_incoming(p, metrics.clone(), g);
            senders[r].send(vec![inc]).unwrap();
            gens.push(generation_id);
        }
        gens.remove(2).cancel();
        coordinator.wake_all();

        for mut generation_id in gens {
            let mut finished = false;
            while let Some(ev) = generation_id.events.blocking_recv() {
                match ev {
                    GenerationEvent::Finished { generated_tokens, .. } => {
                        assert_eq!(generated_tokens, 10);
                        finished = true;
                        break;
                    }
                    GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => {
                        panic!("unexpected uneven workload error: {e}");
                    }
                    _ => {}
                }
            }
            assert!(finished);
        }

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for handle in threads {
            handle.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        let waves = fabric.observed_waves.lock().unwrap();
        let active_ranks: std::collections::HashSet<usize> = waves
            .iter()
            .flatten()
            .filter(|&&(_, _, _, live)| live)
            .map(|&(r, _, _, _)| r)
            .collect();
        assert!(
            active_ranks.len() >= 3,
            "expected multi-rank activity, got {active_ranks:?}"
        );
    }

    #[test]
    fn dp4_ep4_peer_error_aborts_coordinator_without_deadlock() {
        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        // Inject device failure on rank 2 at wave 0.
        let fabric = Arc::new(MockEpFabric::new(4, 1024).with_failure(2, 0));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));

        let mut senders = Vec::new();
        let mut threads = Vec::new();
        for rank in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
            senders.push(tx);
            let cfg = config.clone();
            let fe = frontend.clone();
            let st = stop.clone();
            let m = metrics.clone();
            let fm = fleet_metrics.clone();
            let coord = coordinator.clone();
            let fab = fabric.clone();
            let man = manifest.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_scheduler(&cfg, &man, PolicyConfig::default()).unwrap();
                let mut worker = new_dp_ep_worker(&cfg, &fe, &st, &m, scheduler, rx, 16);
                worker.inputs = Some(crate::model::Inputs::new(&cfg, &man).unwrap());
                let mut backend = MockRankBackend::new(rank, man, &cfg, fab, vec![]);
                let res = run_dp_ep_rank(rank, &mut worker, &mut backend, &coord, &fm);
                if let Err(err) = &res {
                    coord.abort(err.clone());
                }
                res
            }));
        }

        let p = plain_prompt(vec![65; 80], 4, None);
        let (r, g) = router.route(&p.tokens);
        let (inc, mut gen_stream) = make_incoming(p, metrics.clone(), g);
        senders[r].send(vec![inc]).unwrap();
        coordinator.wake_all();

        // Keep `senders` alive so workers process the request and hit the injected
        // rank-2 device failure on wave 0 instead of observing channel disconnect.
        let mut saw_err = 0usize;
        for handle in threads {
            if handle.join().unwrap().is_err() {
                saw_err += 1;
            }
        }
        drop(senders);
        let _ = gen_stream.events.try_recv();
        assert_eq!(saw_err, 4, "all 4 ranks must unwind cleanly on peer error abort");
    }

    #[test]
    fn bounded_local_drain_yield_policy_bounds_lightweight_work_and_guards_vision() {
        // Without a waiting peer, rank-local draining never yields regardless of kind,
        // step count, or elapsed time.
        for kind in [
            GraphKind::Snapshot,
            GraphKind::Init,
            GraphKind::Restore,
            GraphKind::Resume,
            GraphKind::Vision,
        ] {
            assert!(!should_yield_before_next_rank_local(false, kind, 0, 0));
            assert!(!should_yield_before_next_rank_local(
                false,
                kind,
                MAX_LIGHTWEIGHT_LOCAL_STEPS_WHEN_PEER_WAITING * 2,
                MAX_LIGHTWEIGHT_LOCAL_WALL_NS_WHEN_PEER_WAITING * 10,
            ));
            // Always allow the very first local step even when a peer is already waiting.
            assert!(!should_yield_before_next_rank_local(
                true,
                kind,
                0,
                MAX_LIGHTWEIGHT_LOCAL_WALL_NS_WHEN_PEER_WAITING * 10,
            ));
        }

        // Heavy Vision yields immediately once at least 1 local step has already run.
        assert!(should_yield_before_next_rank_local(
            true,
            GraphKind::Vision,
            1,
            0,
        ));

        // Lightweight maintenance drains up to both the step and wall-time caps.
        for kind in [
            GraphKind::Snapshot,
            GraphKind::Init,
            GraphKind::Restore,
            GraphKind::Resume,
        ] {
            assert!(!should_yield_before_next_rank_local(
                true,
                kind,
                1,
                100_000,
            ));
            assert!(!should_yield_before_next_rank_local(
                true,
                kind,
                MAX_LIGHTWEIGHT_LOCAL_STEPS_WHEN_PEER_WAITING - 1,
                MAX_LIGHTWEIGHT_LOCAL_WALL_NS_WHEN_PEER_WAITING - 1,
            ));
            assert!(should_yield_before_next_rank_local(
                true,
                kind,
                MAX_LIGHTWEIGHT_LOCAL_STEPS_WHEN_PEER_WAITING,
                100_000,
            ));
            assert!(should_yield_before_next_rank_local(
                true,
                kind,
                1,
                MAX_LIGHTWEIGHT_LOCAL_WALL_NS_WHEN_PEER_WAITING,
            ));
        }
    }

    #[test]
    fn dp4_ep4_bounded_local_drain_completes_restore_resume_while_peer_waits_at_wave() {
        // Warm an exact-prompt prefix on one rank, then force a peer to hold the collective
        // wave barrier (`any_waiting_at_wave() == true`) while a replacement exact-hit arrives.
        // Bounded lightweight local draining must execute both Restore and Resume in one
        // pre-barrier pass rather than stalling Resume behind an extra collective wave.
        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));
        let target: Vec<u32> = (0..16).map(|i| 70 + i).chain(std::iter::once(256)).collect();

        let mut senders = Vec::new();
        let mut threads = Vec::new();
        for rank in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
            senders.push(tx);
            let cfg = config.clone();
            let fe = frontend.clone();
            let st = stop.clone();
            let m = metrics.clone();
            let fm = fleet_metrics.clone();
            let coord = coordinator.clone();
            let fab = fabric.clone();
            let man = manifest.clone();
            let tgt = target.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_scheduler(&cfg, &man, PolicyConfig::default()).unwrap();
                let mut worker = new_dp_ep_worker(&cfg, &fe, &st, &m, scheduler, rx, 16);
                worker.inputs = Some(crate::model::Inputs::new(&cfg, &man).unwrap());
                let mut backend = MockRankBackend::new(rank, man, &cfg, fab, tgt);
                let res = run_dp_ep_rank(rank, &mut worker, &mut backend, &coord, &fm);
                if let Err(err) = &res {
                    coord.abort(err.clone());
                }
                res
            }));
        }

        let prompt_tokens: Vec<u32> = (0..43).map(|i| 65 + (i % 26)).collect();
        // Round 0: populate the exact-prompt checkpoint on its routed rank.
        let (owner_rank, guard0) = router.route(&prompt_tokens);
        let (inc0, mut stream0) = make_incoming(
            plain_prompt(prompt_tokens.clone(), 4, None),
            metrics.clone(),
            guard0,
        );
        senders[owner_rank].send(vec![inc0]).unwrap();
        coordinator.wake_all();
        while let Some(ev) = stream0.events.blocking_recv() {
            if matches!(ev, GenerationEvent::Finished { .. }) {
                break;
            }
            assert!(!matches!(
                ev,
                GenerationEvent::Error(_) | GenerationEvent::AdmissionRejected(_)
            ));
        }

        // Round 1: launch an exact-prompt hit on `owner_rank` simultaneously with an active
        // peer request on a sibling rank so peers contend at the wave barrier.
        let peer_rank = (owner_rank + 1) % 4;
        let peer_prompt: Vec<u32> = (0..20).map(|i| 97 + (i % 20)).collect();
        let (hit_rank, guard1) = router.route(&prompt_tokens);
        assert_eq!(hit_rank, owner_rank);
        let (inc1, mut stream1) = make_incoming(
            plain_prompt(prompt_tokens.clone(), 4, None),
            metrics.clone(),
            guard1,
        );
        let (_pr, guard_peer) = router.route(&peer_prompt);
        let (inc_peer, mut stream_peer) = make_incoming(
            plain_prompt(peer_prompt, 4, None),
            metrics.clone(),
            guard_peer,
        );
        let launches_before = fabric.launches();
        senders[peer_rank].send(vec![inc_peer]).unwrap();
        senders[owner_rank].send(vec![inc1]).unwrap();
        coordinator.wake_all();

        let mut hit_reused = 0u64;
        let mut hit_finished = false;
        while let Some(ev) = stream1.events.blocking_recv() {
            match ev {
                GenerationEvent::Finished {
                    generated_tokens,
                    reused_prompt_tokens,
                    ..
                } => {
                    assert_eq!(generated_tokens, 4);
                    hit_reused = reused_prompt_tokens;
                    hit_finished = true;
                    break;
                }
                GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => {
                    panic!("exact-hit request failed: {e}");
                }
                _ => {}
            }
        }
        while let Some(ev) = stream_peer.events.blocking_recv() {
            if matches!(ev, GenerationEvent::Finished { .. }) {
                break;
            }
        }
        assert!(hit_finished);
        assert_eq!(hit_reused, prompt_tokens.len() as u64);

        // Verify Restore and Resume ran back-to-back on `owner_rank` without an interleaved
        // collective ZeroLive/Decode wave between them.
        let new_owner_launches: Vec<GraphKind> = fabric.launches()[launches_before.len()..]
            .iter()
            .filter(|l| l.0 == owner_rank)
            .map(|l| l.2)
            .collect();
        let restore_pos = new_owner_launches
            .iter()
            .position(|&k| k == GraphKind::Restore)
            .expect("exact-hit must execute Restore");
        assert_eq!(
            new_owner_launches.get(restore_pos + 1),
            Some(&GraphKind::Resume),
            "bounded local drain must run Resume immediately after Restore (got {new_owner_launches:?})"
        );

        stop.store(true, Ordering::Release);
        drop(senders);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
    }

    #[test]
    fn dp4_ep4_exact_prompt_prefix_cache_hit_runs_restore_resume_and_fused_decode() {
        // Request 1 populates the rank's exact-prompt prefix cache; Request 2 with the same
        // prompt routes to the same rank, hits Restore -> Resume, and continues into decode
        // (covering plain multi-token, single-token, and grammar-constrained hits).
        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));
        let target_bytes = b"{\"tool\":\"ok\"}";
        let grammar_target: Vec<u32> = target_bytes
            .iter()
            .map(|&b| b as u32)
            .chain(std::iter::once(256u32))
            .collect();
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 260, &[256], &[]).unwrap();
        let schema = json!({
            "type": "object",
            "properties": { "tool": { "const": "ok" } },
            "required": ["tool"],
            "additionalProperties": false
        });

        let mut senders = Vec::new();
        let mut threads = Vec::new();
        for rank in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
            senders.push(tx);
            let cfg = config.clone();
            let fe = frontend.clone();
            let st = stop.clone();
            let m = metrics.clone();
            let fm = fleet_metrics.clone();
            let coord = coordinator.clone();
            let fab = fabric.clone();
            let man = manifest.clone();
            let target = grammar_target.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_scheduler(&cfg, &man, PolicyConfig::default()).unwrap();
                let mut worker = new_dp_ep_worker(&cfg, &fe, &st, &m, scheduler, rx, 16);
                worker.inputs = Some(crate::model::Inputs::new(&cfg, &man).unwrap());
                let mut backend = MockRankBackend::new(rank, man, &cfg, fab, target);
                let res = run_dp_ep_rank(rank, &mut worker, &mut backend, &coord, &fm);
                if let Err(err) = &res {
                    coord.abort(err.clone());
                }
                res
            }));
        }

        let plain_tokens: Vec<u32> = (0..43).map(|i| 65 + (i % 26)).collect();
        for round in 0..2 {
            let p = plain_prompt(plain_tokens.clone(), 16, None);
            let (r, g) = router.route(&p.tokens);
            let (inc, mut stream) = make_incoming(p, metrics.clone(), g);
            senders[r].send(vec![inc]).unwrap();
            coordinator.wake_all();

            let mut toks = Vec::new();
            let mut finished = false;
            let mut reused = 0u64;
            while let Some(ev) = stream.events.blocking_recv() {
                match ev {
                    GenerationEvent::Token(t) => toks.push(t),
                    GenerationEvent::Finished {
                        generated_tokens,
                        reused_prompt_tokens,
                        ..
                    } => {
                        finished = true;
                        reused = reused_prompt_tokens;
                        assert_eq!(generated_tokens, 16);
                        break;
                    }
                    GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => {
                        panic!("round {round} failed unexpectedly: {e}");
                    }
                    _ => {}
                }
            }
            if !finished || toks.len() != 16 {
                stop.store(true, Ordering::Release);
                coordinator.wake_all();
                let errs: Vec<String> = threads
                    .into_iter()
                    .enumerate()
                    .filter_map(|(i, h)| h.join().unwrap().err().map(|e| format!("rank {i}: {e}")))
                    .collect();
                panic!(
                    "round {round} did not finish cleanly (finished={finished}, toks={}): {:?}",
                    toks.len(),
                    errs
                );
            }
            if round == 1 {
                assert_eq!(
                    reused, 43,
                    "second identical-prompt request must hit exact prefix cache and exercise Restore -> Resume"
                );
            }
        }

        // Test max_new_tokens == 1 on an exact-prompt hit (Restore -> Resume finishing on token 0).
        {
            let p = plain_prompt(plain_tokens.clone(), 1, None);
            let (r, g) = router.route(&p.tokens);
            let (inc, mut stream) = make_incoming(p, metrics.clone(), g);
            senders[r].send(vec![inc]).unwrap();
            coordinator.wake_all();

            let mut toks = Vec::new();
            let mut finished = false;
            let mut reused = 0u64;
            while let Some(ev) = stream.events.blocking_recv() {
                match ev {
                    GenerationEvent::Token(t) => toks.push(t),
                    GenerationEvent::Finished {
                        generated_tokens,
                        reused_prompt_tokens,
                        ..
                    } => {
                        finished = true;
                        reused = reused_prompt_tokens;
                        assert_eq!(generated_tokens, 1);
                        break;
                    }
                    GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => {
                        panic!("single-token resume failed unexpectedly: {e}");
                    }
                    _ => {}
                }
            }
            assert!(finished && toks.len() == 1);
            assert_eq!(reused, 43);
        }

        // Test grammar-constrained exact-prompt cache hit (Restore -> Resume -> decode).
        let tool_tokens: Vec<u32> = (0..48).map(|i| 97 + (i % 26)).collect();
        for round in 0..2 {
            let matcher = compiler.compile_json_schema(&schema).unwrap();
            let p = plain_prompt(tool_tokens.clone(), 24, Some(matcher));
            let (r, g) = router.route(&p.tokens);
            let (inc, mut stream) = make_incoming(p, metrics.clone(), g);
            senders[r].send(vec![inc]).unwrap();
            coordinator.wake_all();

            let mut toks = Vec::new();
            let mut finished = false;
            let mut reused = 0u64;
            while let Some(ev) = stream.events.blocking_recv() {
                match ev {
                    GenerationEvent::Token(t) => toks.push(t),
                    GenerationEvent::Finished {
                        reused_prompt_tokens,
                        reason,
                        ..
                    } => {
                        assert_eq!(reason, "stop");
                        finished = true;
                        reused = reused_prompt_tokens;
                        break;
                    }
                    GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => {
                        panic!("grammar round {round} failed unexpectedly: {e}");
                    }
                    _ => {}
                }
            }
            assert!(finished);
            let out: String = toks
                .iter()
                .filter(|&&t| t < 256)
                .map(|&t| t as u8 as char)
                .collect();
            assert_eq!(out, "{\"tool\":\"ok\"}");
            assert_eq!(toks.last().copied(), Some(256));
            if round == 1 {
                assert_eq!(reused, 48);
            }
        }

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for handle in threads {
            handle.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    /// Blocking-barrier regression test proving that when one rank fails after `agree_wave`
    /// and before `backend.submit`, peers already launched and blocked inside `poll_until_fence`
    /// observe `coordinator.is_aborted()` and unwind with `outstanding() > 0` so
    /// `run_dp_ep_rank_thread` calls `executor.abandon(aborted)` instead of hanging forever.
    #[test]
    fn dp4_ep4_pre_submit_peer_failure_unwinds_peers_blocked_in_poll_for_abandon() {
        struct PreSubmitFailBackend {
            rank: usize,
            fail_rank: usize,
            manifest: ExecutionManifest,
            next_fence: u64,
            pending_local: Option<FrameCompletion>,
            stranded_collective: bool,
            in_poll_barrier: Arc<Barrier>,
            tripped_barrier: bool,
        }

        impl RankBackend for PreSubmitFailBackend {
            fn manifest(&self) -> &ExecutionManifest {
                &self.manifest
            }

            fn next_fence(&self) -> Result<Fence> {
                if self.rank == self.fail_rank {
                    // Fail after peers have submitted the collective and entered poll().
                    self.in_poll_barrier.wait();
                    return Err(Error::execution(
                        ExecutionError::Worker,
                        "injected pre-submit failure on peer rank",
                    ));
                }
                Ok(Fence(self.next_fence))
            }

            fn outstanding(&self) -> usize {
                usize::from(self.pending_local.is_some() || self.stranded_collective)
            }

            fn submit_step(
                &mut self,
                graph_index: usize,
                uploads: &[Upload<'_>],
                _requires_empty_queue: bool,
                _blocks_following: bool,
            ) -> Result<Option<Fence>> {
                let fence = Fence(self.next_fence);
                self.next_fence += 1;
                let graph = &self.manifest.graphs[graph_index];
                let class = self.manifest.collective_class(graph);
                if class == CollectiveClass::RankLocal {
                    // Complete Init synchronously so the rank reaches the first collective wave.
                    let cap = self.manifest.request_capacity();
                    let mut records = vec![CompletionRecord::default(); cap];
                    let adm_slots: Vec<i32> = uploads
                        .iter()
                        .find(|u| u.buffer == "admission_slots" && u.offset == 0)
                        .map(|u| {
                            u.bytes
                                .chunks_exact(4)
                                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                                .collect()
                        })
                        .unwrap_or_default();
                    let adm_gens: Vec<i64> = uploads
                        .iter()
                        .find(|u| u.buffer == "admission_generations" && u.offset == 0)
                        .map(|u| {
                            u.bytes
                                .chunks_exact(8)
                                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                                .collect()
                        })
                        .unwrap_or_default();
                    let live_rows = uploads
                        .iter()
                        .find(|u| u.buffer == "admission_count" && u.offset == 0)
                        .map(|u| i32::from_le_bytes(u.bytes[..4].try_into().unwrap()).max(0) as usize)
                        .unwrap_or(0);
                    for row in 0..live_rows {
                        let slot = adm_slots[row] as usize;
                        records[slot] = CompletionRecord {
                            generation: adm_gens[row],
                            submission_sequence: fence.0 as i64,
                            consumed_tokens: 0,
                            generated_tokens: 0,
                            token_id: -1,
                            status: 1,
                            ..Default::default()
                        };
                    }
                    self.pending_local = Some(FrameCompletion {
                        fence,
                        graph_index,
                        timing: ExecutionTiming {
                            gpu_ns: [None; 16],
                            readiness: None,
                            wall_ns: 1_000,
                            queued: false,
                        },
                        records: records.into(),
                        logprobs: None,
                        prompt_logprobs: None,
                        proposal_confidence: None,
                        speculative_survival: None,
                        packed_grammar_drafts: None,
                    });
                } else {
                    // Collective launch never completes because `fail_rank` never submits it.
                    self.stranded_collective = true;
                }
                Ok(Some(fence))
            }

            fn poll(&mut self) -> Result<Option<FrameCompletion>> {
                if let Some(local) = self.pending_local.take() {
                    return Ok(Some(local));
                }
                if self.stranded_collective && !self.tripped_barrier {
                    self.tripped_barrier = true;
                    self.in_poll_barrier.wait();
                }
                Ok(None)
            }

            fn park(&self) -> bool {
                false
            }
        }

        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));
        let in_poll_barrier = Arc::new(Barrier::new(4));

        // Pick a prompt whose routed rank != fail_rank (rank 2) so rank 2 fails inside
        // execute_zero_live -> next_fence() while the active rank + 2 idle peers are all
        // blocked inside poll_until_fence on the collective wave.
        let mut prompt_tokens = vec![65u32; 80];
        let fail_rank = 2usize;
        let (active_rank, guard) = loop {
            let (r, g) = router.route(&prompt_tokens);
            if r != fail_rank {
                break (r, g);
            }
            drop(g);
            prompt_tokens[0] += 1;
        };

        let mut senders = Vec::new();
        let mut threads = Vec::new();
        for rank in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
            senders.push(tx);
            let cfg = config.clone();
            let fe = frontend.clone();
            let st = stop.clone();
            let m = metrics.clone();
            let fm = fleet_metrics.clone();
            let coord = coordinator.clone();
            let man = manifest.clone();
            let barrier = in_poll_barrier.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_scheduler(&cfg, &man, PolicyConfig::default()).unwrap();
                let mut worker = new_dp_ep_worker(&cfg, &fe, &st, &m, scheduler, rx, 16);
                worker.inputs = Some(crate::model::Inputs::new(&cfg, &man).unwrap());
                let mut backend = PreSubmitFailBackend {
                    rank,
                    fail_rank,
                    manifest: man,
                    next_fence: 1,
                    pending_local: None,
                    stranded_collective: false,
                    in_poll_barrier: barrier,
                    tripped_barrier: false,
                };
                let res = run_dp_ep_rank(rank, &mut worker, &mut backend, &coord, &fm);
                if let Err(err) = &res {
                    coord.abort(err.clone());
                }
                (rank, res.is_err(), backend.outstanding())
            }));
        }

        let p = plain_prompt(prompt_tokens, 4, None);
        let (inc, _gen_stream) = make_incoming(p, metrics.clone(), guard);
        senders[active_rank].send(vec![inc]).unwrap();
        coordinator.wake_all();

        let mut results = Vec::new();
        for handle in threads {
            results.push(handle.join().unwrap());
        }
        drop(senders);
        assert!(coordinator.is_aborted().is_some());
        for (rank, failed, outstanding) in results {
            assert!(failed, "rank {rank} must unwind with error on peer abort");
            if rank == fail_rank {
                assert_eq!(
                    outstanding, 0,
                    "failing rank must exit before submitting the collective"
                );
            } else {
                assert_eq!(
                    outstanding, 1,
                    "peer rank {rank} blocked in poll() must preserve outstanding > 0 for abandon()"
                );
            }
        }
    }

    #[test]
    fn dp4_ep4_startup_tuning_peer_abort_abandons_and_partial_spawn_joins_threads() {
        struct MockStartup {
            tuning_graphs: Vec<usize>,
            fail_graph: Option<usize>,
            abandoned: bool,
            closed: bool,
        }

        impl StartupBackend for MockStartup {
            fn referenced_tuning_graphs(&self) -> Vec<usize> {
                self.tuning_graphs.clone()
            }

            fn run_tuning_graph(&mut self, index: usize) -> Result<()> {
                if self.fail_graph == Some(index) {
                    return Err("injected startup tuning failure".into());
                }
                Ok(())
            }

            fn finish_startup(&mut self) -> Result<()> {
                Ok(())
            }

            fn outstanding(&self) -> usize {
                0
            }

            fn close(&mut self) -> Shutdown {
                self.closed = true;
                Shutdown {
                    drained: true,
                    error: None,
                }
            }

            fn abandon(&mut self, error: Error) -> Shutdown {
                self.abandoned = true;
                Shutdown {
                    drained: false,
                    error: Some(error),
                }
            }
        }

        let (config, manifest, _frontend) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();

        // 1a. Pre-tuning abort (before barrier 0 releases, e.g. peer failed new_unstarted)
        //     must close cleanly (drained == true) because no GPU tuning work launched.
        let pre_coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
        pre_coord.abort("peer failed before tuning barrier".into());
        let mut pre_exec = MockStartup {
            tuning_graphs: vec![0, 1],
            fail_graph: None,
            abandoned: false,
            closed: false,
        };
        let pre_shutdown = run_dp_ep_startup_tuning(0, &mut pre_exec, &pre_coord).unwrap_err();
        assert!(pre_shutdown.drained);
        assert!(pre_exec.closed && !pre_exec.abandoned);

        // 1b. Startup tuning failure on rank 2 after the pre-tuning barrier must cause every
        //     rank to abandon (drained == false) rather than calling close().
        let tuning_coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
        let mut tuning_threads = Vec::new();
        for rank in 0..4 {
            let coord = tuning_coord.clone();
            tuning_threads.push(thread::spawn(move || {
                let mut exec = MockStartup {
                    tuning_graphs: vec![0, 1],
                    fail_graph: (rank == 2).then_some(0),
                    abandoned: false,
                    closed: false,
                };
                let shutdown = run_dp_ep_startup_tuning(rank, &mut exec, &coord).unwrap_err();
                (rank, shutdown.drained, exec.abandoned, exec.closed)
            }));
        }
        for handle in tuning_threads {
            let (rank, drained, abandoned, closed) = handle.join().unwrap();
            assert!(!drained, "rank {rank} must report drained=false on tuning abort");
            assert!(abandoned, "rank {rank} must abandon on startup tuning peer abort");
            assert!(!closed, "rank {rank} must not close() on startup tuning peer abort");
        }

        // 2. Partial spawn failure at rank 2 must abort, join ranks 0..2, and aggregate
        //    drained = false when any already-spawned thread reports drained = false.
        for rank1_drained in [false, true] {
            let coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
            let stop = Arc::new(AtomicBool::new(false));
            let joined_count = Arc::new(AtomicUsize::new(0));
            let err = spawn_rank_threads(
                vec![0usize, 1, 2, 3],
                &stop,
                &coord,
                |rank, _| {
                    if rank == 2 {
                        return Err(std::io::Error::other("simulated thread spawn exhaustion"));
                    }
                    let c = coord.clone();
                    let s = stop.clone();
                    let joined = joined_count.clone();
                    let drained = if rank == 1 { rank1_drained } else { true };
                    thread::Builder::new()
                        .name(format!("test-dpep-spawn-r{rank}"))
                        .spawn(move || {
                            let abort_err = c.startup_barrier(rank).unwrap_err();
                            assert!(s.load(Ordering::Acquire));
                            joined.fetch_add(1, Ordering::AcqRel);
                            Shutdown {
                                drained,
                                error: Some(abort_err),
                            }
                        })
                },
            )
            .unwrap_err();
            assert_eq!(
                joined_count.load(Ordering::Acquire),
                2,
                "both already-spawned rank threads must be joined before returning StartFailure"
            );
            assert!(stop.load(Ordering::Acquire));
            assert!(coord.is_aborted().is_some());
            assert_eq!(err.drained, rank1_drained);
        }
    }

    #[test]
    fn dp4_ep4_generate_many_is_atomic_on_full_and_disconnected_rank_channel() {
        let (config, manifest, _frontend) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let mut senders = Vec::new();
        let mut receivers = Vec::new();
        for _ in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(1);
            senders.push(tx);
            receivers.push(rx);
        }
        let capacity = Arc::new(tokio::sync::Semaphore::new(16));
        let runtime = ModelRuntime {
            ingress: RuntimeIngress::DpEp {
                senders,
                router: router.clone(),
                coordinator: coordinator.clone(),
                dual_ingress: None,
            },
            stop: Arc::new(AtomicBool::new(false)),
            healthy: Arc::new(AtomicBool::new(true)),
            config: Arc::new(config),
            event_capacity: 16,
            input_store: None,
            admin_tx: disabled_dp_ep_admin_tx(),
            sleep_controller: Arc::new(Mutex::new(None)),
            sleep_state: Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
            sleep_transitioning: Arc::new(AtomicBool::new(false)),
            capacity: capacity.clone(),
            threads: Mutex::new(Vec::new()),
            shutdown: Mutex::new(Some(Shutdown {
                drained: true,
                error: None,
            })),
            finished: Arc::new((Mutex::new(true), Condvar::new())),
            metrics,
        };

        // 1. Atomic multi-choice submit delivers the entire group in one message to one rank.
        let make_group = || {
            vec![
                plain_prompt(vec![65; 16], 4, None),
                plain_prompt(vec![65; 16], 4, None),
                plain_prompt(vec![65; 16], 4, None),
            ]
        };
        let gens = runtime.generate_many(make_group()).unwrap();
        assert_eq!(gens.len(), 3);
        assert_eq!(capacity.available_permits(), 13);
        let loads_after_ok = router.loads();
        let chosen = loads_after_ok
            .iter()
            .position(|&l| l == 3)
            .expect("all 3 choices route atomically to one rank");
        assert_eq!(loads_after_ok.iter().sum::<usize>(), 3);

        // 2. Fill the remaining 3 rank channels with 1 item each so every rank channel is full,
        //    then verify a 3-choice generate_many fails with Capacity and ZERO partial mutation.
        let mut fillers = Vec::new();
        for r in 0..4 {
            if r == chosen {
                continue;
            }
            let mut tok = vec![66 + r as u32; 16];
            while {
                let (cand, g) = router.route(&tok);
                drop(g);
                cand != r
            } {
                tok[0] += 1;
            }
            fillers.push(runtime.generate(plain_prompt(tok, 4, None)).unwrap());
        }
        let loads_before_full = router.loads();
        let permits_before_full = capacity.available_permits();
        let err = runtime
            .generate_many(make_group())
            .err()
            .expect("full rank channel must reject multi-choice submission");
        assert!(
            matches!(err, Error::Admission(crate::AdmissionError::Capacity(_))),
            "unexpected error kind: {err}"
        );
        assert_eq!(
            router.loads(),
            loads_before_full,
            "rejected multi-choice submission must not leak RankLoadGuard occupancy"
        );
        assert_eq!(
            capacity.available_permits(),
            permits_before_full,
            "rejected multi-choice submission must restore all semaphore permits"
        );

        // Drain the 4 queued messages and verify exact expected sizes (3 on chosen, 1 on peers).
        for (r, rx) in receivers.iter().enumerate() {
            let batch = rx.try_recv().unwrap();
            assert_eq!(batch.len(), if r == chosen { 3 } else { 1 });
            assert!(
                rx.try_recv().is_err(),
                "no partial items may leak into rank {r} channel after rejected submit"
            );
        }
        drop(gens);
        drop(fillers);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        assert_eq!(capacity.available_permits(), 16);

        // 3. Disconnecting all rank receivers rejects multi-choice submission atomically with
        //    Unavailable and zero leaked load or permits.
        drop(receivers);
        let disc = runtime
            .generate_many(make_group())
            .err()
            .expect("disconnected rank channel must reject multi-choice submission");
        assert!(
            matches!(
                disc,
                Error::Admission(crate::AdmissionError::Unavailable(_))
            ),
            "unexpected error kind: {disc}"
        );
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        assert_eq!(capacity.available_permits(), 16);
    }

    #[test]
    fn dp4_ep4_rejects_sleep_wake_and_cache_reset_as_unsupported_feature() {
        let (config, manifest, _frontend) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let mut senders = Vec::new();
        let mut _receivers = Vec::new();
        for _ in 0..4 {
            let (tx, rx) = mpsc::sync_channel(1);
            senders.push(tx);
            _receivers.push(rx);
        }
        let runtime = ModelRuntime {
            ingress: RuntimeIngress::DpEp {
                senders,
                router,
                coordinator,
                dual_ingress: None,
            },
            stop: Arc::new(AtomicBool::new(false)),
            healthy: Arc::new(AtomicBool::new(true)),
            config: Arc::new(config),
            event_capacity: 16,
            input_store: None,
            admin_tx: disabled_dp_ep_admin_tx(),
            sleep_controller: Arc::new(Mutex::new(None)),
            sleep_state: Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
            sleep_transitioning: Arc::new(AtomicBool::new(false)),
            capacity: Arc::new(tokio::sync::Semaphore::new(16)),
            threads: Mutex::new(Vec::new()),
            shutdown: Mutex::new(Some(Shutdown {
                drained: true,
                error: None,
            })),
            finished: Arc::new((Mutex::new(true), Condvar::new())),
            metrics,
        };
        assert!(runtime.healthy());
        assert!(!runtime.sleep_status().is_sleeping);
        assert!(matches!(
            runtime.validate_sleep(crate::execution::SleepLevel::Level1),
            Err(Error::Admission(crate::AdmissionError::Feature(_)))
        ));
        assert!(matches!(
            runtime.sleep(crate::execution::SleepLevel::Level1, Duration::from_secs(1)),
            Err(Error::Admission(crate::AdmissionError::Feature(_)))
        ));
        assert!(matches!(
            runtime.wake_up(),
            Err(Error::Admission(crate::AdmissionError::Feature(_)))
        ));
        assert!(matches!(
            runtime.reset_cache(),
            Err(Error::Admission(crate::AdmissionError::Feature(_)))
        ));
        assert!(runtime.healthy());
    }

    #[test]
    fn dp4_ep4_rejects_prompt_logprobs_at_admission_without_partial_mutation() {
        let (config, manifest, _frontend) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let mut senders = Vec::new();
        let mut receivers = Vec::new();
        for _ in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(2);
            senders.push(tx);
            receivers.push(rx);
        }
        let capacity = Arc::new(tokio::sync::Semaphore::new(16));
        let runtime = ModelRuntime {
            ingress: RuntimeIngress::DpEp {
                senders,
                router: router.clone(),
                coordinator,
                dual_ingress: None,
            },
            stop: Arc::new(AtomicBool::new(false)),
            healthy: Arc::new(AtomicBool::new(true)),
            config: Arc::new(config),
            event_capacity: 16,
            input_store: None,
            admin_tx: disabled_dp_ep_admin_tx(),
            sleep_controller: Arc::new(Mutex::new(None)),
            sleep_state: Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
            sleep_transitioning: Arc::new(AtomicBool::new(false)),
            capacity: capacity.clone(),
            threads: Mutex::new(Vec::new()),
            shutdown: Mutex::new(Some(Shutdown {
                drained: true,
                error: None,
            })),
            finished: Arc::new((Mutex::new(true), Condvar::new())),
            metrics,
        };
        let mut scored = plain_prompt(vec![65; 16], 4, None);
        scored.prompt_logprobs = true;
        let err = runtime
            .generate_many(vec![plain_prompt(vec![65; 16], 4, None), scored])
            .err()
            .expect("DP-EP admission must reject prompt_logprobs");
        assert!(
            matches!(err, Error::Admission(crate::AdmissionError::Feature(_))),
            "expected AdmissionError::Feature, got: {err}"
        );
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        assert_eq!(capacity.available_permits(), 16);
        for rx in &receivers {
            assert!(rx.try_recv().is_err());
        }
        // Direct validate_prompt rejects prompt_logprobs on DP-EP configs as well.
        let mut direct_scored = plain_prompt(vec![65; 16], 4, None);
        direct_scored.prompt_logprobs = true;
        assert!(matches!(
            crate::model::admission::validate_prompt(&runtime.config, &direct_scored),
            Err(Error::Admission(crate::AdmissionError::Feature(_)))
        ));
    }

    #[test]
    fn dp4_ep4_startup_readiness_preserves_false_health_on_immediate_post_ready_exit() {
        let (config, manifest, _frontend) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();

        // Case 1: Rank 0 passes the final readiness barrier (which publishes healthy = true
        // under the coordinator lock), sends Ok(()), then immediately exits and clears
        // healthy = false BEFORE collect_startup_readiness finishes reading ready_rxs.
        // healthy must remain false (never overwritten back to true).
        let coordinator = Arc::new(DpEpCoordinator::new(catalog.clone()));
        let stop = Arc::new(AtomicBool::new(false));
        let healthy = Arc::new(AtomicBool::new(false));
        let rank0_exited = Arc::new((Mutex::new(false), Condvar::new()));
        let (ready_tx, ready_rx) = mpsc::channel::<(usize, Result<()>)>();
        let rank_inputs: Vec<_> = (0..4).map(|_| ready_tx.clone()).collect();
        drop(ready_tx);
        let threads = spawn_rank_threads(rank_inputs, &stop, &coordinator, |rank, ready_tx| {
            let c = Arc::clone(&coordinator);
            let h = Arc::clone(&healthy);
            let exited = Arc::clone(&rank0_exited);
            thread::Builder::new()
                .name(format!("test-dpep-health-r{rank}"))
                .spawn(move || {
                    c.startup_barrier_with_release(rank, || {
                        h.store(true, Ordering::Release);
                    })
                    .unwrap();
                    assert!(
                        h.load(Ordering::Acquire) || *exited.0.lock().unwrap(),
                        "healthy must be true before rank 0 exits"
                    );
                    if rank == 0 {
                        let _ = ready_tx.send((rank, Ok(())));
                        h.store(false, Ordering::Release);
                        *exited.0.lock().unwrap() = true;
                        exited.1.notify_all();
                        return Shutdown {
                            drained: true,
                            error: Some("immediate post-ready exit".into()),
                        };
                    }
                    // Delay peer ready_tx until rank 0 has already exited and cleared healthy.
                    let mut done = exited.0.lock().unwrap();
                    while !*done {
                        done = exited.1.wait(done).unwrap();
                    }
                    let _ = ready_tx.send((rank, Ok(())));
                    Shutdown {
                        drained: true,
                        error: None,
                    }
                })
        })
        .unwrap();
        let threads = collect_startup_readiness(4, ready_rx, &stop, &coordinator, threads).unwrap();
        assert!(
            !healthy.load(Ordering::Acquire),
            "collect_startup_readiness must not overwrite false health after immediate rank exit"
        );
        for t in threads {
            let _ = t.join().unwrap();
        }

        // Case 2: All 4 ranks stay alive past readiness -> healthy is true immediately when
        // collect_startup_readiness returns, and clears to false only after ranks exit.
        let coordinator2 = Arc::new(DpEpCoordinator::new(catalog));
        let stop2 = Arc::new(AtomicBool::new(false));
        let healthy2 = Arc::new(AtomicBool::new(false));
        let release_exit = Arc::new(std::sync::Barrier::new(5));
        let (ready_tx2, ready_rx2) = mpsc::channel::<(usize, Result<()>)>();
        let rank_inputs2: Vec<_> = (0..4).map(|_| ready_tx2.clone()).collect();
        drop(ready_tx2);
        let threads2 =
            spawn_rank_threads(rank_inputs2, &stop2, &coordinator2, |rank, ready_tx| {
                let c = Arc::clone(&coordinator2);
                let h = Arc::clone(&healthy2);
                let gate = Arc::clone(&release_exit);
                thread::Builder::new()
                    .name(format!("test-dpep-health-ok-r{rank}"))
                    .spawn(move || {
                        c.startup_barrier_with_release(rank, || {
                            h.store(true, Ordering::Release);
                        })
                        .unwrap();
                        let _ = ready_tx.send((rank, Ok(())));
                        gate.wait();
                        h.store(false, Ordering::Release);
                        Shutdown {
                            drained: true,
                            error: None,
                        }
                    })
            })
            .unwrap();
        let threads2 =
            collect_startup_readiness(4, ready_rx2, &stop2, &coordinator2, threads2).unwrap();
        assert!(healthy2.load(Ordering::Acquire));
        release_exit.wait();
        for t in threads2 {
            let _ = t.join().unwrap();
        }
        assert!(!healthy2.load(Ordering::Acquire));
    }

    #[test]
    fn dp4_ep4_start_rejects_host_hashed_engram_and_pre_submit_checks_abort() {
        let (config, mut manifest, frontend) = dp_ep_test_config_and_manifest();
        let host_hashed = crate::engram::Table {
            planes: crate::engram::Planes::single(crate::engram::Plane::single(0, 0, 64, 64)),
            partition: None,
            heads: 1,
            weights: "engram_w".into(),
            scales: None,
            hashes: "engram_h".into(),
            event: "engram_e".into(),
            request: None,
            prefetch: None,
        };
        let shared = crate::engram::Shared::layout_fixture(
            crate::engram::Index {
                tables: vec![host_hashed],
            },
            1,
        );
        manifest.engram = Some(crate::engram::Binding {
            shared,
            rank: 0,
            events: vec![0],
        });
        let peers = vec![manifest.clone(), manifest.clone(), manifest.clone()];
        let err = unsafe {
            start_dp_ep_runtime(
                manifest,
                config.clone(),
                8,
                8,
                Arc::new(frontend),
                Some(RankPeers::Threads(peers)),
                PolicyConfig::default(),
            )
        }
        .err()
        .expect("host-hashed Engram table must be rejected at DP-EP startup");
        assert!(
            format!("{err:?}").contains("host-hashed Engram"),
            "unexpected error: {err:?}"
        );

        // Pre-submit abort check avoids invoking backend.submit when a peer already aborted.
        let (cfg2, m2, fe2) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&m2, cfg2.parallelism).unwrap();
        let coord = DpEpCoordinator::new(catalog);
        coord.abort("peer aborted before submit".into());
        let metrics = super::super::super::metrics::Metrics::new(
            cfg2.limits.pages,
            cfg2.contract.cache.page_tokens,
            cfg2.decode_weight_bytes,
            cfg2.completion_token_capacity,
        );
        let stop = AtomicBool::new(false);
        let (_tx, rx) = mpsc::sync_channel(4);
        let scheduler = configure_scheduler(&cfg2, &m2, PolicyConfig::default()).unwrap();
        let mut worker = new_dp_ep_worker(&cfg2, &fe2, &stop, &metrics, scheduler, rx, 4);
        let mut inputs = crate::model::Inputs::new(&cfg2, &m2).unwrap();
        let decode_idx = m2
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Speculative || g.kind == GraphKind::Decode)
            .unwrap();
        inputs.pack_zero_live(decode_idx, &cfg2).unwrap();
        worker.inputs = Some(inputs);
        struct CountingBackend {
            manifest: ExecutionManifest,
            submits: usize,
        }
        impl RankBackend for CountingBackend {
            fn manifest(&self) -> &ExecutionManifest {
                &self.manifest
            }
            fn next_fence(&self) -> Result<Fence> {
                Ok(Fence(1))
            }
            fn submit_step(
                &mut self,
                _graph_index: usize,
                _uploads: &[Upload<'_>],
                _requires_empty_queue: bool,
                _blocks_following: bool,
            ) -> Result<Option<Fence>> {
                self.submits += 1;
                Ok(Some(Fence(1)))
            }
            fn poll(&mut self) -> Result<Option<FrameCompletion>> {
                Ok(None)
            }
            fn outstanding(&self) -> usize {
                0
            }
            fn park(&self) -> bool {
                false
            }
        }
        let mut backend = CountingBackend {
            manifest: m2,
            submits: 0,
        };
        let sub_err = submit_staged_backend(
            &mut worker,
            &mut backend,
            &coord,
            decode_idx,
            None,
            Fence(1),
            true,
            true,
            false,
        )
        .unwrap_err();
        assert!(sub_err.to_string().contains("peer aborted before submit"));
        assert_eq!(backend.submits, 0);
    }

    #[test]
    fn dp4_ep4_start_rejects_mismatched_tuning_graphs_and_persistent_workers() {
        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let frontend = Arc::new(frontend);

        let add_tuning = |m: &mut ExecutionManifest| {
            let next_addr = m
                .buffers
                .iter()
                .map(|b| b.address + b.nbytes)
                .max()
                .unwrap_or(0x10000)
                .next_multiple_of(64);
            m.buffers.push(crate::execution::BufferDescriptor {
                name: "tune_out".into(),
                address: next_addr,
                nbytes: 16,
                dtype: crate::execution::Dtype::Uint8,
                shape: vec![16],
                strides: vec![1],
            });
            m.buffers.push(crate::execution::BufferDescriptor {
                name: "tune_status".into(),
                address: next_addr + 64,
                nbytes: 4,
                dtype: crate::execution::Dtype::Int32,
                shape: vec![1],
                strides: vec![1],
            });
            m.tuning_graphs.push(crate::execution::TuningGraphDescriptor {
                name: "tune0".into(),
                handle: 0x9999,
                outputs: vec!["tune_out".into()],
                status_buffer: "tune_status".into(),
            });
        };

        // 1. Mismatched tuning_graphs across ranks must fail before thread launch.
        let mut peer_diff_tuning = manifest.clone();
        add_tuning(&mut peer_diff_tuning);
        let err = unsafe {
            start_dp_ep_runtime(
                manifest.clone(),
                config.clone(),
                8,
                8,
                frontend.clone(),
                Some(RankPeers::Threads(vec![
                    manifest.clone(),
                    peer_diff_tuning,
                    manifest.clone(),
                ])),
                PolicyConfig::default(),
            )
        }
        .err()
        .expect("mismatched tuning_graphs must be rejected");
        assert!(err.drained);
        assert!(
            err.message.to_string().contains("tuning"),
            "expected tuning parity error, got: {}",
            err.message
        );

        // 2. Mismatched tuning graph schema (`status_buffer`) across ranks must fail before thread launch.
        let mut with_tuning = manifest.clone();
        add_tuning(&mut with_tuning);
        let mut peer_diff_status = with_tuning.clone();
        peer_diff_status.buffers.last_mut().unwrap().name = "tune_status_alt".into();
        peer_diff_status.tuning_graphs[0].status_buffer = "tune_status_alt".into();
        let err = unsafe {
            start_dp_ep_runtime(
                with_tuning.clone(),
                config.clone(),
                8,
                8,
                frontend.clone(),
                Some(RankPeers::Threads(vec![
                    with_tuning.clone(),
                    peer_diff_status,
                    with_tuning,
                ])),
                PolicyConfig::default(),
            )
        }
        .err()
        .expect("mismatched tuning graph schema must be rejected");
        assert!(err.drained);
        assert!(
            err.message.to_string().contains("tuning"),
            "expected tuning parity error, got: {}",
            err.message
        );

        // 3. Persistent workers must be rejected on multi-rank DP-EP cores.
        let mut with_pw = manifest.clone();
        with_pw
            .persistent_workers
            .push(crate::execution::PersistentWorkerDescriptor {
                worker_sm_count: 1,
                graph: "pw0".into(),
                handle: 0x8888,
                stop_flag_allocation: "pw_stop".into(),
                stop_flag_offset: 0,
                stop_flag_address: 0x20000,
                metrics_allocation: None,
                metrics_offset: 0,
                metrics_address: 0,
                metrics_count: 0,
                control: None,
            });
        let err = unsafe {
            start_dp_ep_runtime(
                with_pw.clone(),
                config,
                8,
                8,
                frontend,
                Some(RankPeers::Threads(vec![
                    with_pw.clone(),
                    with_pw.clone(),
                    with_pw,
                ])),
                PolicyConfig::default(),
            )
        }
        .err()
        .expect("persistent workers must be rejected on multi-rank DP-EP cores");
        assert!(err.drained);
        assert!(
            err.message.to_string().contains("persistent worker"),
            "expected persistent worker rejection, got: {}",
            err.message
        );
    }

    #[test]
    fn dp4_ep4_startup_readiness_aborts_promptly_when_rank0_or_peer_exits_early() {
        let (config, manifest, _frontend) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();

        // 1. Direct readiness collector test: an error from rank 0 OR peer rank 3 immediately
        //    triggers abort_and_join_startup without blocking on sibling ranks stuck in a barrier.
        for failing_rank in [0usize, 3usize] {
            let coordinator = Arc::new(DpEpCoordinator::new(catalog.clone()));
            let stop = Arc::new(AtomicBool::new(false));
            let (ready_tx, ready_rx) = mpsc::channel::<(usize, Result<()>)>();
            let rank_inputs: Vec<_> = (0..4).map(|_| ready_tx.clone()).collect();
            drop(ready_tx);
            let threads = spawn_rank_threads(rank_inputs, &stop, &coordinator, |rank, ready_tx| {
                let c = Arc::clone(&coordinator);
                thread::Builder::new()
                    .name(format!("test-dpep-early-exit-r{rank}"))
                    .spawn(move || {
                        if rank == failing_rank {
                            let err = Error::execution(
                                ExecutionError::Worker,
                                format!("rank {rank} failed before readiness"),
                            );
                            let _ = ready_tx.send((rank, Err(err.clone())));
                            return Shutdown {
                                drained: true,
                                error: Some(err),
                            };
                        }
                        if let Err(err) = c.startup_barrier(rank) {
                            let _ = ready_tx.send((rank, Err(err.clone())));
                            return Shutdown {
                                drained: true,
                                error: Some(err),
                            };
                        }
                        let _ = ready_tx.send((rank, Ok(())));
                        Shutdown {
                            drained: true,
                            error: None,
                        }
                    })
            })
            .unwrap();

            let (done_tx, done_rx) = mpsc::channel();
            let c_wait = Arc::clone(&coordinator);
            let s_wait = Arc::clone(&stop);
            let collector = thread::spawn(move || {
                let res = collect_startup_readiness(4, ready_rx, &s_wait, &c_wait, threads);
                let _ = done_tx.send(res.err().map(|f| (f.drained, f.message.to_string())));
            });
            match done_rx.recv_timeout(Duration::from_secs(2)) {
                Ok(Some((drained, msg))) => {
                    collector.join().unwrap();
                    assert!(drained);
                    assert!(msg.contains("failed before readiness"), "{msg}");
                }
                other => {
                    stop.store(true, Ordering::Release);
                    coordinator.abort("watchdog timeout".into());
                    let _ = collector.join();
                    panic!(
                        "collect_startup_readiness deadlocked or succeeded when rank {failing_rank} failed: {other:?}"
                    );
                }
            }
        }

        // 2. Full `run_dp_ep_startup_phase` panic tests across all three pre-readiness stages:
        //    - PreCreate: panic before backend exists -> drained == true
        //    - DuringTuning: panic after tuning barrier 0 released -> drained == false (abandoned!)
        //    - DuringSetup: panic after finish_startup (simulating ImagePreparation::new panic) -> drained == true
        #[derive(Clone, Copy)]
        enum PanicStage {
            PreCreate,
            DuringTuning,
            DuringSetup,
        }
        struct PanicMockStartup {
            tuning: Vec<usize>,
            panic_in_tuning: bool,
            closed: Arc<std::sync::atomic::AtomicUsize>,
            abandoned: Arc<std::sync::atomic::AtomicUsize>,
        }
        impl StartupBackend for PanicMockStartup {
            fn referenced_tuning_graphs(&self) -> Vec<usize> {
                self.tuning.clone()
            }
            fn run_tuning_graph(&mut self, _index: usize) -> Result<()> {
                if self.panic_in_tuning {
                    panic!("injected panic during startup tuning graph");
                }
                Ok(())
            }
            fn finish_startup(&mut self) -> Result<()> {
                Ok(())
            }
            fn outstanding(&self) -> usize {
                0
            }
            fn close(&mut self) -> Shutdown {
                self.closed.fetch_add(1, Ordering::AcqRel);
                Shutdown {
                    drained: true,
                    error: None,
                }
            }
            fn abandon(&mut self, error: Error) -> Shutdown {
                self.abandoned.fetch_add(1, Ordering::AcqRel);
                Shutdown {
                    drained: false,
                    error: Some(error),
                }
            }
        }

        for stage in [
            PanicStage::PreCreate,
            PanicStage::DuringTuning,
            PanicStage::DuringSetup,
        ] {
            for panic_rank in [0usize, 3usize] {
                let coordinator = Arc::new(DpEpCoordinator::new(catalog.clone()));
                let stop = Arc::new(AtomicBool::new(false));
                let healthy = Arc::new(AtomicBool::new(false));
                let closed = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let abandoned = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let (ready_tx, ready_rx) = mpsc::channel::<(usize, Result<()>)>();
                let rank_inputs: Vec<_> = (0..4).map(|_| ready_tx.clone()).collect();
                drop(ready_tx);
                let tuning = if matches!(stage, PanicStage::DuringTuning) {
                    vec![0]
                } else {
                    vec![]
                };
                let threads =
                    spawn_rank_threads(rank_inputs, &stop, &coordinator, |rank, ready_tx| {
                        let c = Arc::clone(&coordinator);
                        let h = Arc::clone(&healthy);
                        let cl = Arc::clone(&closed);
                        let ab = Arc::clone(&abandoned);
                        let t = tuning.clone();
                        thread::Builder::new()
                            .name(format!("test-dpep-panic-r{rank}"))
                            .spawn(move || {
                                let res = run_dp_ep_startup_phase(
                                    rank,
                                    &c,
                                    &h,
                                    &ready_tx,
                                    || {
                                        if rank == panic_rank
                                            && matches!(stage, PanicStage::PreCreate)
                                        {
                                            panic!("injected pre-create panic");
                                        }
                                        Ok(PanicMockStartup {
                                            tuning: t,
                                            panic_in_tuning: rank == panic_rank
                                                && matches!(stage, PanicStage::DuringTuning),
                                            closed: cl,
                                            abandoned: ab,
                                        })
                                    },
                                    |_exec| {
                                        if rank == panic_rank
                                            && matches!(stage, PanicStage::DuringSetup)
                                        {
                                            panic!("injected setup_worker panic");
                                        }
                                        Ok(())
                                    },
                                );
                                match res {
                                    Ok((mut exec, ())) => exec.close(),
                                    Err(shutdown) => shutdown,
                                }
                            })
                    })
                    .unwrap();

                let failure = collect_startup_readiness(4, ready_rx, &stop, &coordinator, threads)
                    .err()
                    .expect("startup panic must fail readiness");
                assert!(
                    coordinator.is_aborted().is_some(),
                    "coordinator must be aborted on startup panic"
                );
                assert!(
                    !healthy.load(Ordering::Acquire),
                    "healthy must never become true after pre-readiness panic"
                );
                match stage {
                    PanicStage::DuringTuning => {
                        assert!(
                            !failure.drained,
                            "panic after tuning barrier release must abandon (drained=false)"
                        );
                        assert_eq!(abandoned.load(Ordering::Acquire), 4);
                    }
                    PanicStage::PreCreate => {
                        assert!(failure.drained);
                        assert_eq!(abandoned.load(Ordering::Acquire), 0);
                    }
                    PanicStage::DuringSetup => {
                        assert!(failure.drained);
                        assert_eq!(closed.load(Ordering::Acquire), 4);
                        assert_eq!(abandoned.load(Ordering::Acquire), 0);
                    }
                }
            }
        }
    }

    #[test]
    fn dp4_ep4_cached_prefill_plan_and_fleet_metrics_serialization() {
        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        assert!(
            !catalog.single_full_main_prefill_indices.is_empty(),
            "precomputed single prefill indices must be populated"
        );
        assert!(
            !catalog.packed_prefill_indices.is_empty()
                || !catalog.packed_terminal_prefill_indices.is_empty(),
            "precomputed packed prefill indices must be populated"
        );

        // Verify build_rank_proposal returns a cached ScheduledPlan matching the proposed
        // prefill graph index using a single dp_ep_ready_summary snapshot.
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = AtomicBool::new(false);
        let (tx, rx) = mpsc::sync_channel(8);
        let scheduler = configure_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
        let mut worker = new_dp_ep_worker(&config, &frontend, &stop, &metrics, scheduler, rx, 8);
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let p = plain_prompt(vec![65; 100], 8, None);
        let (_, guard) = router.route(&p.tokens);
        let (inc, _gen) = make_incoming(p, metrics.clone(), guard);
        tx.send(vec![inc]).unwrap();
        assert!(matches!(
            worker.admit().unwrap(),
            std::ops::ControlFlow::Continue(true)
        ));
        // Execute Init locally so request advances to Prefill.
        let init_plan = worker.scheduler.plan_rank_local().unwrap();
        let init_idx = crate::model::catalog::select_shape_with_drafts(
            worker.config,
            &manifest,
            init_plan.kind,
            init_plan.batch_capacity,
            init_plan.token_capacity,
            init_plan.prefill_capacity(),
            init_plan.packed_token_capacity,
            init_plan.draft_tokens,
            crate::execution::SamplingMode::General,
        )
        .unwrap();
        let fabric = Arc::new(MockEpFabric::new(4, 8192));
        let mut backend = MockRankBackend::new(0, manifest.clone(), &config, fabric, vec![]);
        let coordinator = DpEpCoordinator::new(catalog.clone());
        worker.inputs = Some(crate::model::Inputs::new(&config, &manifest).unwrap());
        execute_active_single_phase(&mut worker, &mut backend, &coordinator, init_idx, &init_plan)
            .unwrap();

        let summary = worker.scheduler.dp_ep_ready_summary();
        assert_eq!(summary.ready_prefill_lanes, 1);
        let (proposal, mut cached) = build_rank_proposal(&worker, &catalog, summary, 0, 0, 0);
        let prefill = proposal.prefill.expect("expected prefill proposal");
        let cached_plan = cached
            .take_for_graph(prefill.graph_index, &worker.scheduler)
            .expect("expected cached prefill plan matching proposal");
        assert_eq!(cached_plan.lanes.len(), prefill.lanes);

        // Concurrent fleet_metrics updates publish final consistent totals without losing updates.
        let mut s_active = SchedulerStats::default();
        s_active.active_requests = 2;
        fleet_metrics.update(0, s_active, 3);
        fleet_metrics.update(1, s_active, 1);
        let snap = metrics.snapshot(true);
        assert_eq!(snap.active, 4);
        assert_eq!(snap.pending, 4);
        fleet_metrics.update(0, SchedulerStats::default(), 0);
        fleet_metrics.update(1, SchedulerStats::default(), 0);
        let snap_idle = metrics.snapshot(true);
        assert_eq!(snap_idle.active, 0);
        assert_eq!(snap_idle.pending, 0);
    }

    #[test]
    fn hetero_action_cost_observation_suppresses_peer_stretched_smaller_graphs() {
        let (config, mut manifest, _) = dp_ep_test_config_and_manifest();
        let tpl = manifest
            .graphs
            .iter()
            .find(|g| g.kind == GraphKind::Prefill && g.batch_capacity == 1)
            .unwrap()
            .clone();
        let mut push_packed = |name: &str, kind: GraphKind, batch: usize, packed: usize| -> usize {
            let mut g = tpl.clone();
            g.name = name.into();
            g.kind = kind;
            g.batch_capacity = batch;
            g.token_capacity = packed;
            g.packed_token_capacity = packed;
            g.handle = manifest.graphs.len() + 1;
            let idx = manifest.graphs.len();
            manifest.graphs.push(g);
            idx
        };
        let p8 = push_packed("terminal_packed_prefill8x1024", GraphKind::TerminalPrefill, 8, 1024);
        let p16 = push_packed("terminal_packed_prefill16x2048", GraphKind::TerminalPrefill, 16, 2048);
        let p32 = push_packed("terminal_packed_prefill32x4096", GraphKind::TerminalPrefill, 32, 4096);
        let single_small = manifest
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Prefill && g.batch_capacity == 1)
            .unwrap();
        let spec_w1 = manifest
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Speculative && g.token_capacity == 1)
            .unwrap();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();

        // 32x4096 + 16x2048 + 8x1024 + SpecWidthOne: only the 32x4096 straggler rank observes cost.
        let mixed = [
            DpEpRankAction::Prefill {
                graph_index: p32,
                packed: true,
            },
            DpEpRankAction::Prefill {
                graph_index: p16,
                packed: true,
            },
            DpEpRankAction::Prefill {
                graph_index: p8,
                packed: true,
            },
            DpEpRankAction::SpecWidthOne {
                graph_index: spec_w1,
            },
        ];
        assert!(hetero_action_should_observe_cost(&catalog, &mixed, 0));
        assert!(!hetero_action_should_observe_cost(&catalog, &mixed, 1));
        assert!(!hetero_action_should_observe_cost(&catalog, &mixed, 2));
        assert!(!hetero_action_should_observe_cost(&catalog, &mixed, 3));

        // Equal-capacity peers both observe; ZeroLive peers never observe and never block others.
        let with_zero = [
            DpEpRankAction::Prefill {
                graph_index: single_small,
                packed: false,
            },
            DpEpRankAction::ZeroLive {
                graph_index: single_small,
            },
            DpEpRankAction::Prefill {
                graph_index: single_small,
                packed: false,
            },
            DpEpRankAction::ZeroLive {
                graph_index: single_small,
            },
        ];
        assert!(hetero_action_should_observe_cost(&catalog, &with_zero, 0));
        assert!(!hetero_action_should_observe_cost(&catalog, &with_zero, 1));
        assert!(hetero_action_should_observe_cost(&catalog, &with_zero, 2));
        assert!(!hetero_action_should_observe_cost(&catalog, &with_zero, 3));
    }

    #[test]
    fn hetero_wave_suppresses_peer_stretched_cost_ema_while_preserving_metrics() {
        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let stop = AtomicBool::new(false);
        let (tx, rx) = mpsc::sync_channel(8);
        let scheduler = configure_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
        let mut worker = new_dp_ep_worker(&config, &frontend, &stop, &metrics, scheduler, rx, 8);
        worker.inputs = Some(crate::model::Inputs::new(&config, &manifest).unwrap());

        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let mut fabric_clean = MockEpFabric::new(1, 8192);
        fabric_clean.prefill_gpu_ns_by_rank = Some(vec![150_000_000]);
        let mut backend_clean = MockRankBackend::new(
            0,
            manifest.clone(),
            &config,
            Arc::new(fabric_clean),
            vec![],
        );

        let admit_and_init = |worker: &mut Worker<'_>,
                              backend: &mut MockRankBackend,
                              seed: u32| {
            let p = plain_prompt(vec![seed; 64], 8, None);
            let (_, guard) = router.route(&p.tokens);
            let (inc, _gen) = make_incoming(p, metrics.clone(), guard);
            tx.send(vec![inc]).unwrap();
            assert!(matches!(
                worker.admit().unwrap(),
                std::ops::ControlFlow::Continue(true)
            ));
            while let Some(local_plan) = worker.scheduler.plan_rank_local() {
                let gidx = crate::model::catalog::select_shape_with_drafts(
                    worker.config,
                    &manifest,
                    local_plan.kind,
                    local_plan.batch_capacity,
                    local_plan.token_capacity,
                    local_plan.prefill_capacity(),
                    local_plan.packed_token_capacity,
                    local_plan.draft_tokens,
                    crate::execution::SamplingMode::General,
                )
                .unwrap();
                execute_active_single_phase(worker, backend, &coordinator, gidx, &local_plan)
                    .unwrap();
            }
        };

        // 1. Clean observation (observe_cost = true) records 150 ms in scheduler.costs.
        admit_and_init(&mut worker, &mut backend_clean, 10);
        let summary1 = worker.scheduler.dp_ep_ready_summary();
        let (prop1, mut cache_plans1) =
            build_rank_proposal(&worker, coordinator.catalog(), summary1, 0, 0, 0);
        let pf1 = prop1.prefill.expect("expected prefill proposal");
        let pf_info = coordinator.catalog().graph(pf1.graph_index);
        let probe_step = ScheduledStep {
            draft_tokens: 0,
            kind: pf_info.kind,
            batch_capacity: pf_info.batch_capacity,
            token_capacity: pf_info.token_capacity,
            packed_token_capacity: pf_info.packed_token_capacity,
            mixed: None,
            lanes: Vec::new(),
            requires_feedback: true,
        };
        let action = DpEpRankAction::Prefill {
            graph_index: pf1.graph_index,
            packed: pf1.packed,
        };
        let dur_before_clean = worker.scheduler.estimated_duration_ns(&probe_step);
        let (did_p, did_d) = execute_hetero_action_with_cost_observation(
            &mut worker,
            &mut backend_clean,
            &coordinator,
            action,
            &mut cache_plans1,
            true,
        )
        .unwrap();
        assert!(did_p && !did_d);
        assert!(!worker.suppress_cost_observation);
        let dur_after_clean = worker
            .scheduler
            .estimated_duration_ns(&probe_step)
            .expect("clean hetero wave must observe graph duration");
        assert_ne!(Some(dur_after_clean), dur_before_clean);
        assert!(dur_after_clean > 0 && dur_after_clean < 350_000_000);
        let prom_after_clean = metrics.render();
        assert!(
            prom_after_clean.contains("flare_graph_gpu_nanoseconds_total{kind=\"prefill\"} 150000000\n"),
            "expected 150ms prefill GPU ns in Prometheus: {prom_after_clean}"
        );

        // 2. Peer-stretched hetero wave (350 ms, observe_cost = false) must leave scheduler.costs
        //    untouched at `dur_after_clean` while still accumulating the true 350 ms into metrics.
        let mut fabric_stretched = MockEpFabric::new(1, 8192);
        fabric_stretched.prefill_gpu_ns_by_rank = Some(vec![350_000_000]);
        let mut backend_stretched = MockRankBackend::new(
            0,
            manifest.clone(),
            &config,
            Arc::new(fabric_stretched),
            vec![],
        );
        backend_stretched.next_fence = backend_clean.next_fence;
        backend_stretched.slots = backend_clean.slots.clone();
        admit_and_init(&mut worker, &mut backend_stretched, 20);
        let summary2 = worker.scheduler.dp_ep_ready_summary();
        let (prop2, mut cache_plans2) =
            build_rank_proposal(&worker, coordinator.catalog(), summary2, 0, 0, 0);
        let pf2 = prop2.prefill.expect("expected second prefill proposal");
        assert_eq!(pf2.graph_index, pf1.graph_index);
        let (did_p2, did_d2) = execute_hetero_action_with_cost_observation(
            &mut worker,
            &mut backend_stretched,
            &coordinator,
            action,
            &mut cache_plans2,
            false,
        )
        .unwrap();
        assert!(did_p2 && !did_d2);
        assert!(!worker.suppress_cost_observation);
        assert_eq!(
            worker.scheduler.estimated_duration_ns(&probe_step),
            Some(dur_after_clean),
            "peer-stretched hetero timing must not poison scheduler.costs EMA"
        );
        let prom_after_stretched = metrics.render();
        assert!(
            prom_after_stretched
                .contains("flare_graph_gpu_nanoseconds_total{kind=\"prefill\"} 500000000\n"),
            "Prometheus graph_gpu_nanoseconds must still include the stretched hetero wave: {prom_after_stretched}"
        );
    }

    #[test]
    fn dp4_ep4_responses_match_bounded_lifecycle_invariants() {
        use std::collections::{BTreeSet, VecDeque};
        const CAPACITY: usize = 2;
        const RESPONSES: usize = 3;
        const OUTPUT_EVENTS: u64 = 2;
        const MAX_DEPTH: usize = 8;

        #[derive(Default)]
        struct Row {
            producer: Option<Incoming>,
            reader: Option<crate::server::Generation>,
            group: usize,
            sent: u64,
            received: u64,
            terminal: u64,
        }
        struct DpResponses {
            runtime: ModelRuntime,
            router: Arc<DpRouter>,
            receivers: Vec<mpsc::Receiver<Vec<Incoming>>>,
            rows: [Row; RESPONSES],
            sizes: [u64; RESPONSES],
        }
        impl DpResponses {
            fn new(config: &Arc<ModelConfig>, catalog: &DpEpCatalog) -> Self {
                let router = Arc::new(DpRouter::new(4, config.limits.max_active));
                let coordinator = Arc::new(DpEpCoordinator::new(catalog.clone()));
                let metrics = Arc::new(super::super::super::metrics::Metrics::new(
                    config.limits.pages * 4,
                    config.contract.cache.page_tokens,
                    config.decode_weight_bytes,
                    config.completion_token_capacity,
                ));
                let mut senders = Vec::new();
                let mut receivers = Vec::new();
                for _ in 0..4 {
                    let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(8);
                    senders.push(tx);
                    receivers.push(rx);
                }
                let runtime = ModelRuntime {
                    ingress: RuntimeIngress::DpEp {
                        senders,
                        router: Arc::clone(&router),
                        coordinator,
                        dual_ingress: None,
                    },
                    stop: Arc::new(AtomicBool::new(false)),
                    healthy: Arc::new(AtomicBool::new(true)),
                    config: Arc::clone(config),
                    event_capacity: 2,
                    input_store: None,
                    admin_tx: disabled_dp_ep_admin_tx(),
                    sleep_controller: Arc::new(Mutex::new(None)),
                    sleep_state: Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
                    sleep_transitioning: Arc::new(AtomicBool::new(false)),
                    capacity: Arc::new(tokio::sync::Semaphore::new(CAPACITY)),
                    threads: Mutex::new(Vec::new()),
                    shutdown: Mutex::new(Some(Shutdown {
                        drained: true,
                        error: None,
                    })),
                    finished: Arc::new((Mutex::new(true), Condvar::new())),
                    metrics,
                };
                Self {
                    runtime,
                    router,
                    receivers,
                    rows: std::array::from_fn(|_| Row::default()),
                    sizes: [0; RESPONSES],
                }
            }
            fn projection(&self) -> Vec<u64> {
                let mut st = vec![
                    self.runtime.capacity.available_permits() as u64,
                    self.router.loads().iter().sum::<usize>() as u64,
                ];
                st.extend(self.sizes);
                for row in &self.rows {
                    let cancel = row
                        .producer
                        .as_ref()
                        .map(|p| &p.cancelled)
                        .or_else(|| row.reader.as_ref().map(|r| &r.cancelled));
                    st.extend([
                        row.group as u64,
                        u64::from(row.producer.is_some()),
                        u64::from(row.reader.is_some()),
                        row.sent,
                        row.received,
                        row.reader.as_ref().map_or(0, |r| r.events.len() as u64),
                        row.terminal,
                        u64::from(cancel.is_some_and(|c| c.load(Ordering::Acquire))),
                    ]);
                }
                st
            }
            fn assert_invariants(&self) {
                let held_permits: u64 = self
                    .sizes
                    .iter()
                    .enumerate()
                    .filter_map(|(g, &sz)| {
                        self.rows
                            .iter()
                            .any(|r| {
                                r.group == g + 1 && (r.producer.is_some() || r.reader.is_some())
                            })
                            .then_some(sz)
                    })
                    .sum();
                assert_eq!(
                    self.runtime.capacity.available_permits() as u64 + held_permits,
                    CAPACITY as u64
                );
                let live_producers = self.rows.iter().filter(|r| r.producer.is_some()).count();
                assert_eq!(self.router.loads().iter().sum::<usize>(), live_producers);
                for row in &self.rows {
                    if let Some(p) = &row.producer {
                        if row.reader.is_none() {
                            assert!(p.cancelled.load(Ordering::Acquire));
                        }
                    }
                    if let Some(r) = &row.reader {
                        assert_eq!(row.sent, row.received + r.events.len() as u64);
                    }
                }
            }
            fn apply(&mut self, [kind, arg, value]: [u64; 3]) {
                if kind == 1 || kind == 8 {
                    let slots: Vec<_> = (0..RESPONSES)
                        .filter(|slot| arg & (1 << slot) != 0)
                        .collect();
                    let prompts: Vec<_> = slots
                        .iter()
                        .map(|_| plain_prompt(vec![65 + value as u32; 4], OUTPUT_EVENTS as u32, None))
                        .collect();
                    let res = self.runtime.generate_many(prompts);
                    if kind == 8 {
                        assert!(matches!(
                            res,
                            Err(Error::Admission(crate::AdmissionError::Capacity(_)))
                        ));
                        return;
                    }
                    let readers = res.unwrap();
                    let mut received: Option<Vec<Incoming>> = None;
                    for rx in &self.receivers {
                        if let Ok(batch) = rx.try_recv() {
                            assert!(
                                received.is_none(),
                                "group must land atomically on exactly one rank channel"
                            );
                            received = Some(batch);
                        }
                    }
                    let producers = received.expect("accepted group missing from rank channels");
                    assert_eq!(producers.len(), slots.len());
                    self.sizes[value as usize - 1] = slots.len() as u64;
                    for ((slot, p), r) in slots.into_iter().zip(producers).zip(readers) {
                        self.rows[slot] = Row {
                            producer: Some(p),
                            reader: Some(r),
                            group: value as usize,
                            ..Default::default()
                        };
                    }
                    return;
                }
                let row = &mut self.rows[arg as usize - 1];
                match kind {
                    2 => {
                        row.producer.as_ref().unwrap().emit_token(1);
                        row.sent += 1;
                    }
                    3 => {
                        row.producer
                            .as_ref()
                            .unwrap()
                            .emit_finished(crate::server::GenerationEvent::Finished {
                                prompt_tokens: 4,
                                generated_tokens: row.sent as u32,
                                reused_prompt_tokens: 0,
                                reason: "length",
                                stop_sequence: None,
                                termination: crate::output::Termination::OutputLimit,
                            });
                        row.sent += 1;
                        row.terminal = 1;
                    }
                    4 => {
                        row.reader.as_mut().unwrap().events.try_recv().unwrap();
                        row.received += 1;
                    }
                    5 => drop(row.reader.take()),
                    6 => drop(row.producer.take()),
                    7 => {
                        row.producer.as_ref().unwrap().fail(Error::execution(
                            ExecutionError::Worker,
                            "dp-ep lifecycle fault",
                        ));
                        row.sent += 1;
                        row.terminal = 2;
                    }
                    9 => row.reader.as_ref().unwrap().cancel(),
                    _ => unreachable!(),
                }
                if row.reader.is_none() && row.producer.is_none() {
                    let group = row.group;
                    *row = Row::default();
                    if !self.rows.iter().any(|other| other.group == group) {
                        self.sizes[group - 1] = 0;
                    }
                }
            }
            fn actions(&self) -> Vec<[u64; 3]> {
                let mut acts = Vec::new();
                let free = self.rows.iter().enumerate().fold(0u64, |m, (s, r)| {
                    m | if r.group == 0 { 1 << s } else { 0 }
                });
                for mask in 1u64..(1 << RESPONSES) {
                    if mask & free != mask || mask.count_ones() as usize > CAPACITY {
                        continue;
                    }
                    if mask.count_ones() as usize <= self.runtime.capacity.available_permits() {
                        let group = self.sizes.iter().position(|&sz| sz == 0).unwrap() + 1;
                        acts.push([1, mask, group as u64]);
                    } else {
                        acts.push([8, mask, 0]);
                    }
                }
                for (slot, row) in self.rows.iter().enumerate() {
                    let id = slot as u64 + 1;
                    if row.producer.is_some() {
                        if row.reader.is_none() || row.terminal != 0 {
                            acts.push([6, id, 0]);
                        } else {
                            if row.sent < OUTPUT_EVENTS {
                                acts.push([2, id, 0]);
                            }
                            acts.extend([[3, id, 0], [7, id, 0]]);
                        }
                    }
                    if let Some(r) = &row.reader {
                        if !r.cancelled.load(Ordering::Acquire) {
                            acts.push([9, id, 0]);
                        }
                        acts.push([5, id, 0]);
                        if !r.events.is_empty() {
                            acts.push([4, id, 0]);
                        }
                    }
                }
                acts
            }
        }

        let (config, manifest, _fe) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let config = Arc::new(config);
        let mut queue = VecDeque::from([Vec::<[u64; 3]>::new()]);
        let mut visited = BTreeSet::from([DpResponses::new(&config, &catalog).projection()]);
        let mut checked_edges = 0usize;
        while let Some(path) = queue.pop_front() {
            let mut st = DpResponses::new(&config, &catalog);
            for &act in &path {
                st.apply(act);
            }
            st.assert_invariants();
            if path.len() >= MAX_DEPTH {
                continue;
            }
            for act in st.actions() {
                let mut next = DpResponses::new(&config, &catalog);
                for &p in &path {
                    next.apply(p);
                }
                next.apply(act);
                next.assert_invariants();
                checked_edges += 1;
                if visited.insert(next.projection()) {
                    let mut next_path = path.clone();
                    next_path.push(act);
                    queue.push_back(next_path);
                }
            }
        }
        assert!(visited.len() > 200, "explored states={}", visited.len());
        assert!(checked_edges > 1000, "checked_edges={checked_edges}");
    }

    #[test]
    fn dp4_ep4_build_rank_proposal_honors_speculative_fixed_width_when_want_width_is_smaller() {
        let (mut config, manifest, frontend) = dp_ep_test_config_and_manifest();
        config.speculative_fixed_width = Some(8);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let stop = AtomicBool::new(false);
        let (_tx, rx) = mpsc::sync_channel(8);
        let scheduler = configure_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
        let worker = new_dp_ep_worker(&config, &frontend, &stop, &metrics, scheduler, rx, 8);
        let summary = crate::scheduler::DpEpReadySummary {
            ready_decode_lanes: 1,
            max_decode_width: 1,
            ..Default::default()
        };
        let (proposal, _) = build_rank_proposal(&worker, &catalog, summary, 0, 0, 0);
        let decode = proposal.decode.expect("expected speculative decode proposal");
        assert_eq!(
            catalog.graph(decode.graph_index).token_capacity,
            8,
            "fixed speculative width 8 must not downgrade to width 1 when batch 1 has width 8"
        );
        assert!(
            proposal.width_one_decode.is_none(),
            "width_one_decode must not offer width 1 at a batch where speculative_fixed_width=8 exists"
        );
    }

    #[test]
    fn dp4_ep4_validate_rank_manifests_rejects_name_confidence_and_prefill_capacity_mismatch() {
        let (mut config, mut rank0, _frontend) = dp_ep_test_config_and_manifest();
        let renamed = format!("{}_alt", rank0.graphs[0].name);
        let mut renamed_sem = config.contract.graph(&rank0.graphs[0].name).unwrap().clone();
        renamed_sem.graph = renamed.clone();
        config.contract.graphs.push(renamed_sem);

        // 1. Graph name mismatch across ranks.
        let mut peer_name = rank0.clone();
        peer_name.graphs[0].name = renamed;
        let err = validate_dp_ep_rank_manifests(
            &config,
            &[rank0.clone(), peer_name, rank0.clone(), rank0.clone()],
        )
        .expect_err("mismatched graph name must fail cross-rank parity");
        assert!(
            err.to_string().contains("differs from rank 0"),
            "unexpected name parity error: {err}"
        );

        // 2. confidence_width mismatch across ranks on a speculative graph (both ranks carry
        //    a valid `proposal_confidence` buffer so `catalog::validate` passes and cross-rank
        //    manifest parity itself rejects the mismatch).
        let spec_idx = rank0
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Speculative && g.token_capacity == 8)
            .expect("expected speculative width-8 graph");
        let draft_depth = rank0.graphs[spec_idx].draft_tokens;
        let next_addr = rank0
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap_or(0x10000)
            .next_multiple_of(64);
        rank0.buffers.push(crate::execution::BufferDescriptor {
            name: "proposal_confidence".into(),
            address: next_addr,
            nbytes: 2 * 4 * draft_depth * 4,
            dtype: crate::execution::Dtype::Float32,
            shape: vec![2, 4, draft_depth],
            strides: vec![4 * draft_depth, draft_depth, 1],
        });
        let mut peer_conf = rank0.clone();
        peer_conf.graphs[spec_idx].confidence_width = draft_depth;
        let err = validate_dp_ep_rank_manifests(
            &config,
            &[rank0.clone(), peer_conf, rank0.clone(), rank0.clone()],
        )
        .expect_err("mismatched confidence_width must fail cross-rank parity");
        assert!(
            err.to_string().contains("differs from rank 0"),
            "unexpected confidence_width parity error: {err}"
        );

        // 3. prefill_capacity mismatch across ranks on a Mixed graph.
        let prefill_row_addr = rank0
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap_or(0x10000)
            .next_multiple_of(64);
        rank0.buffers.push(crate::execution::BufferDescriptor {
            name: "prefill_row".into(),
            address: prefill_row_addr,
            nbytes: 4,
            dtype: crate::execution::Dtype::Int32,
            shape: vec![1],
            strides: vec![1],
        });
        let prefill_row_offset = rank0.input_frame_bytes.next_multiple_of(4);
        rank0.input_frame_bytes = prefill_row_offset + 8;
        let mut mixed0 = rank0.graphs[spec_idx].clone();
        mixed0.handle = rank0.graphs.iter().map(|g| g.handle).max().unwrap_or(0) + 1;
        mixed0.name = "mixed_b2_w8_p64".into();
        mixed0.kind = GraphKind::Mixed;
        mixed0.batch_capacity = 2;
        mixed0.token_capacity = 8;
        mixed0.prefill_capacity = 64;
        mixed0.packed_token_capacity = 0;
        mixed0.draft_tokens = 0;
        mixed0.input_bindings.push(crate::execution::InputBinding {
            buffer_name: "prefill_row".into(),
            host_offset: prefill_row_offset,
            nbytes: 4,
        });
        let mut mixed_sem = config.contract.graph(&rank0.graphs[spec_idx].name).unwrap().clone();
        mixed_sem.graph = mixed0.name.clone();
        mixed_sem.kind = crate::model::contract::GraphOperation::Mixed;
        config.contract.graphs.push(mixed_sem);
        let mut peer_prefill = rank0.clone();
        rank0.graphs.push(mixed0.clone());
        mixed0.prefill_capacity = 128;
        peer_prefill.graphs.push(mixed0);
        let err = validate_dp_ep_rank_manifests(
            &config,
            &[rank0.clone(), peer_prefill, rank0.clone(), rank0.clone()],
        )
        .expect_err("mismatched prefill_capacity must fail cross-rank parity");
        assert!(
            err.to_string().contains("differs from rank 0"),
            "unexpected prefill_capacity parity error: {err}"
        );
    }

    #[test]
    fn best_speculative_graph_filters_intermediate_and_falls_back_when_batch_lacks_fixed() {
        let make_spec = |index: usize, batch: usize, width: usize| DpEpGraphInfo {
            index,
            kind: GraphKind::Speculative,
            collective_class: if width > 1 {
                crate::execution::CollectiveClass::DraftAndMain
            } else {
                crate::execution::CollectiveClass::FullMainOnly
            },
            role: Some(if width == 1 {
                SpeculativeRole::WidthOne
            } else {
                SpeculativeRole::Fused
            }),
            binds_packed_grammar_mask: false,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: batch * width,
            prefill_capacity: 0,
            confidence_width: 0,
            draft_tokens: width.saturating_sub(1),
            effective_tokens: batch * width,
            single_strip: true,
            packed_prefill: false,
            is_narrow: false,
        };
        let catalog = DpEpCatalog {
            world_size: 4,
            ep_hetero_recv_tokens: 1024,
            ep_max_local_tokens: 1024,
            effective_ep_max_local_tokens: 1024,
            dp_ep_narrow_max_fleet_concurrency: 0,
            graphs: vec![
                make_spec(0, 1, 1),
                make_spec(1, 1, 2),
                make_spec(2, 1, 4),
                make_spec(3, 8, 1),
            ],
            wide_indices: vec![0, 1, 2, 3],
            narrow_indices: vec![],
            split_ladders: vec![],
            zero_live_full_main: Some(0),
            zero_live_encoder: None,
            has_standalone_packed_prefill: false,
            single_full_main_prefill_indices: vec![],
            single_encoder_prefill_indices: vec![],
            packed_full_main_prefill_indices: vec![],
            packed_encoder_prefill_indices: vec![],
            packed_prefill_indices: vec![],
            packed_terminal_prefill_indices: vec![],
            decode_indices: vec![],
            speculative_indices: vec![0, 1, 2, 3],
            width_one_speculative_indices: vec![0, 3],
        };
        // With fixed_width = Some(4), batch 1 suppresses widths 1 and 2 in favor of width 4.
        assert_eq!(best_speculative_graph(&catalog, 1, 1, 1, Some(4)), Some(2));
        assert_eq!(best_speculative_graph(&catalog, 1, 2, 2, Some(4)), Some(2));
        assert_eq!(best_speculative_graph(&catalog, 1, 4, 4, Some(4)), Some(2));
        // Batch 8 has no width-4 graph, so width 1 remains eligible (matching scheduler.rs:1250).
        assert_eq!(best_speculative_graph(&catalog, 8, 1, 8, Some(4)), Some(3));
        assert_eq!(best_speculative_graph(&catalog, 8, 4, 32, Some(4)), Some(3));
        // Adaptive mode (fixed_width = None) selects the tightest covering width.
        assert_eq!(best_speculative_graph(&catalog, 1, 1, 1, None), Some(0));
        assert_eq!(best_speculative_graph(&catalog, 1, 2, 2, None), Some(1));
    }

    #[test]
    fn measured_packed_prefill_selector_avoids_superlinear_and_half_empty_cliffs() {
        use crate::scheduler::CostFreshness;
        const MS: u64 = 1_000_000;
        let single_49ms = |_: usize| Some(49 * MS);
        let cand = |graph_index,
                    batch_capacity,
                    packed_token_capacity,
                    lanes,
                    work_tokens,
                    duration_ns,
                    freshness| {
            PackedPrefillCandidateScore {
                graph_index,
                batch_capacity,
                packed_token_capacity,
                lanes,
                work_tokens,
                duration_ns,
                freshness,
            }
        };

        // 1. Cold start (all unmeasured): preserves capacity-covering fallback.
        let cold_9_suffixes = [
            cand(0, 4, 512, 4, 124, 0, CostFreshness::Unknown),
            cand(1, 8, 1024, 8, 248, 0, CostFreshness::Unknown),
            cand(2, 16, 2048, 9, 279, 0, CostFreshness::Unknown),
            cand(3, 32, 4096, 9, 279, 0, CostFreshness::Unknown),
        ];
        assert_eq!(
            select_packed_prefill_candidate_index(&cold_9_suffixes, 9, 279, 279, single_49ms),
            Some(2)
        );

        // 1b. Covering-first probe (C64 opening after small warm-up): when 4x512 is measured
        //     and both 8x1024 and covering 16x2048 are unmeasured on 16 lanes, probe 16x2048
        //     first so opening bursts clear in one wave rather than splitting across probes.
        let opening_16_suffixes = [
            cand(0, 4, 512, 4, 124, 63 * MS, CostFreshness::Fresh),
            cand(1, 8, 1024, 8, 248, 0, CostFreshness::Unknown),
            cand(2, 16, 2048, 16, 496, 0, CostFreshness::Unknown),
            cand(3, 32, 4096, 16, 496, 0, CostFreshness::Unknown),
        ];
        assert_eq!(
            select_packed_prefill_candidate_index(&opening_16_suffixes, 16, 496, 496, single_49ms),
            Some(2),
            "must probe unmeasured covering cold_pos (16x2048) before smaller 8x1024"
        );

        // 2. Partial measurement once cold_pos (16x2048) is measured explores smallest unmeasured
        //    non-dominated shape (8x1024) and skips strictly dominated oversized shapes
        //    (4x4096 dominated by 4x512; 32x4096 dominated by 16x2048).
        let partial_9_suffixes = [
            cand(0, 4, 512, 4, 124, 63 * MS, CostFreshness::Fresh),
            cand(1, 8, 1024, 8, 248, 0, CostFreshness::Unknown),
            cand(2, 16, 2048, 9, 279, 165 * MS, CostFreshness::Fresh),
            cand(3, 4, 4096, 4, 124, 0, CostFreshness::Unknown),
            cand(4, 32, 4096, 9, 279, 0, CostFreshness::Unknown),
        ];
        assert_eq!(
            select_packed_prefill_candidate_index(&partial_9_suffixes, 9, 279, 279, single_49ms),
            Some(1),
            "must probe unmeasured non-dominated 8x1024"
        );
        // Once 8x1024 is measured too, dominated unmeasured 4x4096 and 32x4096 are NOT probed,
        // and 8x1024 (95ms + 49ms tail = 144ms) beats half-empty 16x2048 (165ms) and 4x512 (175ms).
        let measured_9_suffixes = [
            cand(0, 4, 512, 4, 124, 63 * MS, CostFreshness::Fresh),
            cand(1, 8, 1024, 8, 248, 95 * MS, CostFreshness::Fresh),
            cand(2, 16, 2048, 9, 279, 165 * MS, CostFreshness::Fresh),
            cand(3, 4, 4096, 4, 124, 0, CostFreshness::Unknown),
            cand(4, 32, 4096, 9, 279, 0, CostFreshness::Unknown),
        ];
        assert_eq!(
            select_packed_prefill_candidate_index(&measured_9_suffixes, 9, 279, 279, single_49ms),
            Some(1)
        );

        // 3a. 5 short suffixes (31 tok each): total drain time picks 8x1024 (95ms in 1 wave)
        //     over 4x512 (63ms + 49ms orphan wave = 112ms across 2 waves).
        let measured_5_suffixes = [
            cand(0, 4, 512, 4, 124, 63 * MS, CostFreshness::Fresh),
            cand(1, 8, 1024, 5, 155, 95 * MS, CostFreshness::Fresh),
            cand(2, 16, 2048, 5, 155, 165 * MS, CostFreshness::Fresh),
        ];
        assert_eq!(
            select_packed_prefill_candidate_index(&measured_5_suffixes, 5, 155, 155, single_49ms),
            Some(1),
            "total drain time must prefer single-wave 8x1024 (95ms) over 4x512 + orphan (112ms)"
        );

        // 3b. 5 short suffixes with a real half-empty cliff (8x1024 = 165ms vs 4x512 = 60ms):
        //     4x512 (60 + 49 = 109ms) still beats 8x1024 (165ms).
        let cliff_5_suffixes = [
            cand(0, 4, 512, 4, 124, 60 * MS, CostFreshness::Fresh),
            cand(1, 8, 1024, 5, 155, 165 * MS, CostFreshness::Fresh),
        ];
        assert_eq!(
            select_packed_prefill_candidate_index(&cliff_5_suffixes, 5, 155, 155, single_49ms),
            Some(0),
            "4x512 + orphan (109ms) must still beat cliffed 8x1024 (165ms)"
        );

        // 4. Full 16 short suffixes: 16x2048 (165ms) beats 8x1024 (190ms) and 4x512 (252ms).
        let measured_16_suffixes = [
            cand(0, 4, 512, 4, 124, 63 * MS, CostFreshness::Fresh),
            cand(1, 8, 1024, 8, 248, 95 * MS, CostFreshness::Fresh),
            cand(2, 16, 2048, 16, 496, 165 * MS, CostFreshness::Fresh),
        ];
        assert_eq!(
            select_packed_prefill_candidate_index(&measured_16_suffixes, 16, 496, 496, single_49ms),
            Some(2)
        );

        // 5. Superlinear 32x4096 (619 ms) vs 16x2048 (165 ms) on 32 x 128 tok burst:
        //    16x2048 (2 * 165 = 330ms) beats 32x4096 (619ms).
        let burst_32 = [
            cand(0, 4, 512, 4, 512, 63 * MS, CostFreshness::Fresh),
            cand(1, 8, 1024, 8, 1024, 95 * MS, CostFreshness::Fresh),
            cand(2, 16, 2048, 16, 2048, 165 * MS, CostFreshness::Fresh),
            cand(3, 4, 4096, 4, 512, 270 * MS, CostFreshness::Fresh),
            cand(4, 32, 4096, 32, 4096, 619 * MS, CostFreshness::Fresh),
        ];
        assert_eq!(
            select_packed_prefill_candidate_index(&burst_32, 32, 4096, 4096, single_49ms),
            Some(2)
        );

        // 6. 4 long cold prompts (4 x 1024 tok): 4x4096 (270ms) beats 16x2048 (330ms) and 32x4096 (619ms).
        let four_long = [
            cand(0, 4, 512, 4, 512, 63 * MS, CostFreshness::Fresh),
            cand(1, 8, 1024, 4, 1024, 95 * MS, CostFreshness::Fresh),
            cand(2, 16, 2048, 4, 2048, 165 * MS, CostFreshness::Fresh),
            cand(3, 4, 4096, 4, 4096, 270 * MS, CostFreshness::Fresh),
            cand(4, 32, 4096, 4, 4096, 619 * MS, CostFreshness::Fresh),
        ];
        assert_eq!(
            select_packed_prefill_candidate_index(&four_long, 4, 4096, 4096, single_49ms),
            Some(3)
        );

        // 7. Package with fast 32x4096 (220 ms): 32x4096 (220ms) beats 16x2048 (330ms).
        let mut fast_32 = burst_32;
        fast_32[4].duration_ns = 220 * MS;
        assert_eq!(
            select_packed_prefill_candidate_index(&fast_32, 32, 4096, 4096, single_49ms),
            Some(4)
        );

        // 8. Stale outlier recovery: a stale smaller graph with inflated duration >= a larger
        //    graph is refreshed once stale, whereas a legitimately slow stale large graph is not.
        let stale_polluted_small = [
            cand(0, 4, 512, 4, 124, 170 * MS, CostFreshness::Stale),
            cand(1, 8, 1024, 8, 248, 95 * MS, CostFreshness::Fresh),
            cand(2, 16, 2048, 9, 279, 165 * MS, CostFreshness::Fresh),
        ];
        assert_eq!(
            select_packed_prefill_candidate_index(
                &stale_polluted_small,
                9,
                279,
                279,
                single_49ms
            ),
            Some(0)
        );

        let mut stale_legit_large = burst_32;
        stale_legit_large[4].freshness = CostFreshness::Stale;
        assert_eq!(
            select_packed_prefill_candidate_index(&stale_legit_large, 32, 4096, 4096, single_49ms),
            Some(2),
            "legitimately slow stale 32x4096 must not trigger unnecessary re-probe"
        );
    }

    #[test]
    fn select_wide_prefill_for_class_uses_scheduler_measured_packed_costs() {
        let (mut config, mut manifest, frontend) = dp_ep_test_config_and_manifest();
        config.limits.request_slots = 32;
        config.limits.max_active = 32;
        config.limits.pages = 512;
        let base_packed = manifest
            .graphs
            .iter()
            .find(|g| g.name == "terminal_packed_prefill4x256")
            .unwrap()
            .clone();
        let base_packed_sem = config
            .contract
            .graphs
            .iter()
            .find(|g| g.graph == "terminal_packed_prefill4x256")
            .unwrap()
            .clone();
        manifest.graphs.retain(|g| {
            !g.name.starts_with("narrow-") && !(g.kind.is_prefill() && g.batch_capacity >= 2)
        });
        config
            .contract
            .graphs
            .retain(|g| manifest.graphs.iter().any(|mg| mg.name == g.graph));
        for (name, batch, packed) in [
            ("terminal_packed_prefill2x64", 2usize, 64usize),
            ("terminal_packed_prefill4x128", 4, 128),
            ("terminal_packed_prefill8x256", 8, 256),
        ] {
            let mut g = base_packed.clone();
            g.name = name.to_string();
            g.batch_capacity = batch;
            g.token_capacity = packed;
            g.packed_token_capacity = packed;
            manifest.graphs.push(g);
            let mut cg = base_packed_sem.clone();
            cg.graph = name.to_string();
            config.contract.graphs.push(cg);
        }
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let idx_2x64 = manifest
            .graphs
            .iter()
            .position(|g| g.name == "terminal_packed_prefill2x64")
            .unwrap();
        let idx_4x128 = manifest
            .graphs
            .iter()
            .position(|g| g.name == "terminal_packed_prefill4x128")
            .unwrap();
        let idx_8x256 = manifest
            .graphs
            .iter()
            .position(|g| g.name == "terminal_packed_prefill8x256")
            .unwrap();

        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let stop = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(32);
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let scheduler = configure_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
        let mut worker = new_dp_ep_worker(&config, &frontend, &stop, &metrics, scheduler, rx, 32);

        let mut gens = Vec::new();
        let mut fence = 1u64;
        let mut next_seed = 1u32;
        let admit_and_init = |worker: &mut Worker<'_>,
                              tx: &mpsc::SyncSender<Vec<Incoming>>,
                              router: &Arc<DpRouter>,
                              metrics: &Arc<super::super::super::metrics::Metrics>,
                              gens: &mut Vec<crate::server::runtime::Generation>,
                              fence: &mut u64,
                              next_seed: &mut u32,
                              count: usize| {
            let mut batch = Vec::with_capacity(count);
            for _ in 0..count {
                let seed = *next_seed;
                *next_seed += 1;
                let prompt: Vec<u32> = (0..16).map(|k| 100 + seed * 32 + k).collect();
                let p = plain_prompt(prompt, 8, None);
                let (_, guard) = router.route(&p.tokens);
                let (inc, gen_rx) = make_incoming(p, metrics.clone(), guard);
                gens.push(gen_rx);
                batch.push(inc);
            }
            tx.send(batch).unwrap();
            let _ = worker.admit().unwrap();
            while let Some(init_plan) = worker.scheduler.plan_rank_local() {
                let f = *fence;
                *fence += 1;
                worker.scheduler.commit(&init_plan, crate::cache::Fence(f)).unwrap();
                let mut records =
                    vec![crate::execution::CompletionRecord::default(); config.limits.request_slots];
                for lane in &init_plan.lanes {
                    let req = worker.scheduler.request(lane.request).unwrap();
                    records[lane.request.slot as usize] = crate::execution::CompletionRecord {
                        generation: lane.request.generation as i64,
                        submission_sequence: f as i64,
                        consumed_tokens: req.consumed_tokens as i64,
                        generated_tokens: req.generated_tokens as i64,
                        token_id: -1,
                        status: 1,
                        ..Default::default()
                    };
                }
                let mut timing = crate::execution::ExecutionTiming::default();
                timing.gpu_ns[0] = Some(100_000);
                worker
                    .scheduler
                    .complete(crate::cache::Fence(f), &records, timing)
                    .unwrap();
            }
        };

        // Admit 5 short-suffix requests (16 tokens each = 80 total).
        admit_and_init(&mut worker, &tx, &router, &metrics, &mut gens, &mut fence, &mut next_seed, 5);

        // Before measurement: cold capacity fallback picks 8x256 covering 5 lanes.
        let summary = worker.scheduler.dp_ep_ready_summary();
        assert_eq!(summary.ready_prefill_lanes, 5);
        let (cold_prop, _) = select_wide_prefill_for_class(
            &worker,
            &catalog,
            summary,
            crate::execution::CollectiveClass::FullMainOnly,
        )
        .unwrap();
        assert_eq!(cold_prop.graph_index, idx_8x256);

        // Observe real GPU durations for all three packed shapes:
        // 2x64 = 50ms (32/50=0.64), 4x128 = 60ms (64/60=1.07), 8x256 = 165ms (80/165=0.48).
        for (batch, packed, dur_ms) in [(2usize, 64usize, 50u64), (4, 128, 60), (8, 256, 165)] {
            let need = batch
                .min(5)
                .saturating_sub(worker.scheduler.dp_ep_ready_summary().ready_prefill_lanes);
            if need > 0 {
                admit_and_init(
                    &mut worker,
                    &tx,
                    &router,
                    &metrics,
                    &mut gens,
                    &mut fence,
                    &mut next_seed,
                    need,
                );
            }
            let plan = worker
                .scheduler
                .plan_packed_prefill(GraphKind::TerminalPrefill, batch, packed, packed)
                .unwrap();
            let f = fence;
            fence += 1;
            worker.scheduler.commit(&plan, crate::cache::Fence(f)).unwrap();
            let mut records =
                vec![crate::execution::CompletionRecord::default(); config.limits.request_slots];
            for lane in &plan.lanes {
                records[lane.request.slot as usize] = crate::execution::CompletionRecord {
                    generation: lane.request.generation as i64,
                    submission_sequence: f as i64,
                    consumed_tokens: (lane.start_position + lane.tokens as u64) as i64,
                    generated_tokens: 1,
                    token_id: 7,
                    status: 1,
                    ..Default::default()
                };
            }
            let mut timing = crate::execution::ExecutionTiming::default();
            timing.gpu_ns[0] = Some(dur_ms * 1_000_000);
            worker
                .scheduler
                .complete(crate::cache::Fence(f), &records, timing)
                .unwrap();
        }

        // Admit 5 fresh 16-token prefill lanes and verify measured costs select 4x256 over 8x512.
        let fresh_needed =
            5usize.saturating_sub(worker.scheduler.dp_ep_ready_summary().ready_prefill_lanes);
        if fresh_needed > 0 {
            admit_and_init(
                &mut worker,
                &tx,
                &router,
                &metrics,
                &mut gens,
                &mut fence,
                &mut next_seed,
                fresh_needed,
            );
        }
        let measured_summary = worker.scheduler.dp_ep_ready_summary();
        assert_eq!(measured_summary.ready_prefill_lanes, 5);
        let (measured_prop, _) = select_wide_prefill_for_class(
            &worker,
            &catalog,
            measured_summary,
            crate::execution::CollectiveClass::FullMainOnly,
        )
        .unwrap();
        assert_eq!(
            measured_prop.graph_index, idx_4x128,
            "measured costs must pick 4x128 (64/60ms=1.07 tok/ms) over half-empty 8x256 (80/165ms=0.48) and 2x64 (32/50ms=0.64)"
        );
        assert_ne!(measured_prop.graph_index, idx_2x64);
    }

    #[test]
    fn packed_prefill_exact_pareto_pruning_cuts_plan_calls_with_identical_selection() {
        let (mut config, mut manifest, frontend) = dp_ep_test_config_and_manifest();
        config.limits.request_slots = 32;
        config.limits.max_active = 32;
        config.limits.pages = 1024;
        let base_packed = manifest
            .graphs
            .iter()
            .find(|g| g.name == "terminal_packed_prefill4x256")
            .unwrap()
            .clone();
        let base_packed_sem = config
            .contract
            .graphs
            .iter()
            .find(|g| g.graph == "terminal_packed_prefill4x256")
            .unwrap()
            .clone();
        manifest.graphs.retain(|g| {
            !g.name.starts_with("narrow-") && !(g.kind.is_prefill() && g.batch_capacity >= 2)
        });
        config
            .contract
            .graphs
            .retain(|g| manifest.graphs.iter().any(|mg| mg.name == g.graph));

        let shapes = [
            ("terminal_packed_prefill2x64", 2usize, 64usize, 40u64),
            ("terminal_packed_prefill2x128", 2, 128, 55),
            ("terminal_packed_prefill4x128", 4, 128, 60),
            ("terminal_packed_prefill4x256", 4, 256, 85),
            ("terminal_packed_prefill8x128", 8, 128, 140),
            ("terminal_packed_prefill8x256", 8, 256, 210),
        ];
        for &(name, batch, packed, _) in &shapes {
            let mut g = base_packed.clone();
            g.name = name.to_string();
            g.batch_capacity = batch;
            g.token_capacity = packed;
            g.packed_token_capacity = packed;
            manifest.graphs.push(g);
            let mut cg = base_packed_sem.clone();
            cg.graph = name.to_string();
            config.contract.graphs.push(cg);
        }
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let packed_indices =
            catalog.packed_prefill_indices_for_class(crate::execution::CollectiveClass::FullMainOnly);
        assert_eq!(packed_indices.len(), 6);

        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let stop = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(64);
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let scheduler = configure_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
        let mut worker = new_dp_ep_worker(&config, &frontend, &stop, &metrics, scheduler, rx, 64);

        let mut gens = Vec::new();
        let mut fence = 1u64;
        let mut next_seed = 1u32;
        let admit_and_init = |worker: &mut Worker<'_>,
                              tx: &mpsc::SyncSender<Vec<Incoming>>,
                              router: &Arc<DpRouter>,
                              metrics: &Arc<super::super::super::metrics::Metrics>,
                              gens: &mut Vec<crate::server::runtime::Generation>,
                              fence: &mut u64,
                              next_seed: &mut u32,
                              count: usize,
                              prompt_len: usize| {
            let mut batch = Vec::with_capacity(count);
            for _ in 0..count {
                let seed = *next_seed;
                *next_seed += 1;
                let prompt: Vec<u32> = (0..prompt_len as u32)
                    .map(|k| 200 + seed * 64 + k)
                    .collect();
                let p = plain_prompt(prompt, 8, None);
                let (_, guard) = router.route(&p.tokens);
                let (inc, gen_rx) = make_incoming(p, metrics.clone(), guard);
                gens.push(gen_rx);
                batch.push(inc);
            }
            tx.send(batch).unwrap();
            let _ = worker.admit().unwrap();
            while let Some(init_plan) = worker.scheduler.plan_rank_local() {
                let f = *fence;
                *fence += 1;
                worker.scheduler.commit(&init_plan, crate::cache::Fence(f)).unwrap();
                let mut records =
                    vec![crate::execution::CompletionRecord::default(); config.limits.request_slots];
                for lane in &init_plan.lanes {
                    let req = worker.scheduler.request(lane.request).unwrap();
                    records[lane.request.slot as usize] = crate::execution::CompletionRecord {
                        generation: lane.request.generation as i64,
                        submission_sequence: f as i64,
                        consumed_tokens: req.consumed_tokens as i64,
                        generated_tokens: req.generated_tokens as i64,
                        token_id: -1,
                        status: 1,
                        ..Default::default()
                    };
                }
                let mut timing = crate::execution::ExecutionTiming::default();
                timing.gpu_ns[0] = Some(100_000);
                worker
                    .scheduler
                    .complete(crate::cache::Fence(f), &records, timing)
                    .unwrap();
            }
        };

        let exhaustive_oracle =
            |worker: &Worker<'_>, ready_lanes: usize, target_packed: usize, ready_tokens: usize| {
                let mut entries = Vec::new();
                let mut scores = Vec::new();
                for &idx in packed_indices {
                    let info = &catalog.graphs[idx];
                    if let Some(plan) = worker.scheduler.plan_packed_prefill(
                        info.kind,
                        info.batch_capacity,
                        info.token_capacity,
                        info.packed_token_capacity,
                    ) && plan.lanes.len() >= 2
                    {
                        let work_tokens: usize = plan.lanes.iter().map(|l| l.tokens).sum();
                        if work_tokens > 0 {
                            scores.push(PackedPrefillCandidateScore {
                                graph_index: info.index,
                                batch_capacity: info.batch_capacity,
                                packed_token_capacity: info.packed_token_capacity,
                                lanes: plan.lanes.len(),
                                work_tokens,
                                duration_ns: plan.estimated_duration_ns(),
                                freshness: plan.cost_freshness(),
                            });
                            entries.push((info.index, plan.lanes.len(), work_tokens));
                        }
                    }
                }
                let single_indices = catalog.single_prefill_indices_for_class(
                    crate::execution::CollectiveClass::FullMainOnly,
                );
                let single_tail_ns = |tokens: usize| -> Option<u64> {
                    let g = single_indices
                        .iter()
                        .map(|&idx| &catalog.graphs[idx])
                        .find(|g| g.token_capacity >= tokens)
                        .or_else(|| single_indices.last().map(|&idx| &catalog.graphs[idx]))?;
                    worker
                        .scheduler
                        .single_prefill_duration_ns(g.kind, g.token_capacity)
                };
                select_packed_prefill_candidate_index(
                    &scores,
                    ready_lanes,
                    target_packed,
                    ready_tokens,
                    single_tail_ns,
                )
                .map(|pos| entries[pos])
            };

        let check_pruned_matches = |worker: &Worker<'_>, max_expected_calls: usize, label: &str| {
            let summary = worker.scheduler.dp_ep_ready_summary();
            let ready_lanes =
                summary.ready_terminal_prefill_lanes + summary.ready_encoder_prefill_lanes;
            let ready_tokens =
                summary.ready_terminal_prefill_tokens + summary.ready_encoder_prefill_tokens;
            let target_packed = ready_tokens.min(worker.config.limits.prefill_chunk_size);
            let (selected, plan_calls) = select_wide_packed_prefill_pass(
                worker,
                &catalog,
                crate::execution::CollectiveClass::FullMainOnly,
                packed_indices,
                worker.config.limits.prefill_chunk_size,
                None,
                ready_lanes,
                ready_tokens,
                ready_lanes,
                ready_tokens,
                worker.scheduler.has_any_prefill_spans(),
            );
            let got = selected.map(|(p, _)| (p.graph_index, p.lanes, p.work_tokens));
            let expected = exhaustive_oracle(worker, ready_lanes, target_packed, ready_tokens);
            assert_eq!(got, expected, "{label}: pruned selection must match exhaustive oracle");
            assert!(
                plan_calls <= max_expected_calls,
                "{label}: expected <= {max_expected_calls} plan_packed_prefill calls, got {plan_calls}"
            );
        };

        // 1. Pure cold start with 2 short requests: 2x32 covers (2, 24), pruning all 5 larger shapes.
        admit_and_init(&mut worker, &tx, &router, &metrics, &mut gens, &mut fence, &mut next_seed, 2, 12);
        check_pruned_matches(&worker, 1, "cold 2 short suffixes");

        // Record real GPU durations for all 6 packed shapes.
        for &(_, batch, packed, dur_ms) in &shapes {
            let need = batch.saturating_sub(worker.scheduler.dp_ep_ready_summary().ready_prefill_lanes);
            if need > 0 {
                admit_and_init(
                    &mut worker,
                    &tx,
                    &router,
                    &metrics,
                    &mut gens,
                    &mut fence,
                    &mut next_seed,
                    need,
                    12,
                );
            }
            let plan = worker
                .scheduler
                .plan_packed_prefill(GraphKind::TerminalPrefill, batch, packed, packed)
                .unwrap();
            let f = fence;
            fence += 1;
            worker.scheduler.commit(&plan, crate::cache::Fence(f)).unwrap();
            let mut records =
                vec![crate::execution::CompletionRecord::default(); config.limits.request_slots];
            for lane in &plan.lanes {
                records[lane.request.slot as usize] = crate::execution::CompletionRecord {
                    generation: lane.request.generation as i64,
                    submission_sequence: f as i64,
                    consumed_tokens: (lane.start_position + lane.tokens as u64) as i64,
                    generated_tokens: 1,
                    token_id: 7,
                    status: 1,
                    ..Default::default()
                };
            }
            let mut timing = crate::execution::ExecutionTiming::default();
            timing.gpu_ns[0] = Some(dur_ms * 1_000_000);
            worker
                .scheduler
                .complete(crate::cache::Fence(f), &records, timing)
                .unwrap();
        }

        // 2. Measured 2 short suffixes: 2x32 covers all ready work -> 1/6 plan calls.
        let need_2 = 2usize.saturating_sub(worker.scheduler.dp_ep_ready_summary().ready_prefill_lanes);
        if need_2 > 0 {
            admit_and_init(&mut worker, &tx, &router, &metrics, &mut gens, &mut fence, &mut next_seed, need_2, 12);
        }
        check_pruned_matches(&worker, 1, "measured 2 short suffixes");

        // 3. Measured 4 short suffixes: plans 2x32, skips 2x64 (batch-limited), plans 4x64
        //    (covers all 4 lanes), skips 4x128/8x128/8x256 -> 2/6 plan calls.
        let need_4 = 4usize.saturating_sub(worker.scheduler.dp_ep_ready_summary().ready_prefill_lanes);
        if need_4 > 0 {
            admit_and_init(&mut worker, &tx, &router, &metrics, &mut gens, &mut fence, &mut next_seed, need_4, 12);
        }
        check_pruned_matches(&worker, 2, "measured 4 short suffixes");

        // 4. Measured 10 short suffixes: plans 2x32, 4x64, 8x128 and skips all 3 duplicate-batch
        //    wider buckets (2x64, 4x128, 8x256) -> 3/6 plan calls.
        let need_10 = 10usize.saturating_sub(worker.scheduler.dp_ep_ready_summary().ready_prefill_lanes);
        if need_10 > 0 {
            admit_and_init(&mut worker, &tx, &router, &metrics, &mut gens, &mut fence, &mut next_seed, need_10, 12);
        }
        check_pruned_matches(&worker, 3, "measured 10 short suffixes");

        // 5. Stale outlier witness preservation: when a smaller shape is stale with duration >=
        //    a larger candidate, the larger candidate is NOT pruned so stale recovery triggers.
        let stale_prev = [PlannedPackedMeta {
            kind: GraphKind::TerminalPrefill,
            score: PackedPrefillCandidateScore {
                graph_index: 0,
                batch_capacity: 4,
                packed_token_capacity: 128,
                lanes: 4,
                work_tokens: 64,
                duration_ns: 150_000_000,
                freshness: crate::scheduler::CostFreshness::Stale,
            },
            lanes: 4,
            completed_lanes: 4,
            max_lane_tokens: 16,
            lane_limit: 128,
            non_terminal: false,
            packed_non_terminal: false,
        }];
        let faster_larger = PackedCandidateProbe {
            kind: GraphKind::TerminalPrefill,
            batch_capacity: 8,
            packed_token_capacity: 256,
            duration_ns: 140_000_000,
            non_terminal: false,
            packed_non_terminal: false,
        };
        assert!(
            !is_packed_prefill_candidate_prunable(
                &stale_prev,
                faster_larger,
                4,
                64,
                256,
                None,
                4,
                64,
                false,
            ),
            "larger faster shape must not be pruned when smaller shape is a stale outlier"
        );
    }

    #[test]
    fn joiner_cap_filters_packed_prefill_by_live_work_tokens_not_static_capacity() {
        let (mut config, mut manifest, frontend) = dp_ep_test_config_and_manifest();
        config.limits.request_slots = 32;
        config.limits.max_active = 32;
        config.limits.pages = 1024;
        let base_packed = manifest
            .graphs
            .iter()
            .find(|g| g.name == "terminal_packed_prefill4x256")
            .unwrap()
            .clone();
        let base_packed_sem = config
            .contract
            .graphs
            .iter()
            .find(|g| g.graph == "terminal_packed_prefill4x256")
            .unwrap()
            .clone();
        manifest.graphs.retain(|g| {
            !g.name.starts_with("narrow-") && !(g.kind.is_prefill() && g.batch_capacity >= 2)
        });
        config
            .contract
            .graphs
            .retain(|g| manifest.graphs.iter().any(|mg| mg.name == g.graph));

        // Catalog mirrors 4x512 / 16x2048 / 32x4096 scaled by 1/16:
        // 4x128 fits static joiner_cap = 128, while 8x256 exceeds static cap (256 > 128)
        // yet carries <= 128 live work tokens for short warm suffixes (8 x 12 = 96 <= 128).
        for (name, batch, packed) in [
            ("terminal_packed_prefill4x128", 4usize, 128usize),
            ("terminal_packed_prefill8x256", 8, 256),
        ] {
            let mut g = base_packed.clone();
            g.name = name.to_string();
            g.batch_capacity = batch;
            g.token_capacity = packed;
            g.packed_token_capacity = packed;
            manifest.graphs.push(g);
            let mut cg = base_packed_sem.clone();
            cg.graph = name.to_string();
            config.contract.graphs.push(cg);
        }
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let packed_indices =
            catalog.packed_prefill_indices_for_class(crate::execution::CollectiveClass::FullMainOnly);
        let idx_4x128 = manifest
            .graphs
            .iter()
            .position(|g| g.name == "terminal_packed_prefill4x128")
            .unwrap();
        let idx_8x256 = manifest
            .graphs
            .iter()
            .position(|g| g.name == "terminal_packed_prefill8x256")
            .unwrap();

        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let stop = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(64);
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let scheduler = configure_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
        let mut worker = new_dp_ep_worker(&config, &frontend, &stop, &metrics, scheduler, rx, 64);

        let mut gens = Vec::new();
        let mut fence = 1u64;
        let mut next_seed = 1u32;
        let admit_and_init = |worker: &mut Worker<'_>,
                              tx: &mpsc::SyncSender<Vec<Incoming>>,
                              router: &Arc<DpRouter>,
                              metrics: &Arc<super::super::super::metrics::Metrics>,
                              gens: &mut Vec<crate::server::runtime::Generation>,
                              fence: &mut u64,
                              next_seed: &mut u32,
                              count: usize,
                              prompt_len: usize| {
            let mut batch = Vec::with_capacity(count);
            for _ in 0..count {
                let seed = *next_seed;
                *next_seed += 1;
                let prompt: Vec<u32> = (0..prompt_len as u32)
                    .map(|k| 300 + seed * 64 + k)
                    .collect();
                let p = plain_prompt(prompt, 8, None);
                let (_, guard) = router.route(&p.tokens);
                let (inc, gen_rx) = make_incoming(p, metrics.clone(), guard);
                gens.push(gen_rx);
                batch.push(inc);
            }
            tx.send(batch).unwrap();
            let _ = worker.admit().unwrap();
            while let Some(init_plan) = worker.scheduler.plan_rank_local() {
                let f = *fence;
                *fence += 1;
                worker.scheduler.commit(&init_plan, crate::cache::Fence(f)).unwrap();
                let mut records =
                    vec![crate::execution::CompletionRecord::default(); config.limits.request_slots];
                for lane in &init_plan.lanes {
                    let req = worker.scheduler.request(lane.request).unwrap();
                    records[lane.request.slot as usize] = crate::execution::CompletionRecord {
                        generation: lane.request.generation as i64,
                        submission_sequence: f as i64,
                        consumed_tokens: req.consumed_tokens as i64,
                        generated_tokens: req.generated_tokens as i64,
                        token_id: -1,
                        status: 1,
                        ..Default::default()
                    };
                }
                let mut timing = crate::execution::ExecutionTiming::default();
                timing.gpu_ns[0] = Some(100_000);
                worker
                    .scheduler
                    .complete(crate::cache::Fence(f), &records, timing)
                    .unwrap();
            }
        };

        // Measure 4x128 = 60ms and 8x256 = 80ms (so 8x256 wins work/dur whenever allowed).
        for (batch, packed, dur_ms) in [(4usize, 128usize, 60u64), (8, 256, 80)] {
            let need = batch.saturating_sub(worker.scheduler.dp_ep_ready_summary().ready_prefill_lanes);
            if need > 0 {
                admit_and_init(&mut worker, &tx, &router, &metrics, &mut gens, &mut fence, &mut next_seed, need, 12);
            }
            let plan = worker
                .scheduler
                .plan_packed_prefill(GraphKind::TerminalPrefill, batch, packed, packed)
                .unwrap();
            let f = fence;
            fence += 1;
            worker.scheduler.commit(&plan, crate::cache::Fence(f)).unwrap();
            let mut records =
                vec![crate::execution::CompletionRecord::default(); config.limits.request_slots];
            for lane in &plan.lanes {
                records[lane.request.slot as usize] = crate::execution::CompletionRecord {
                    generation: lane.request.generation as i64,
                    submission_sequence: f as i64,
                    consumed_tokens: (lane.start_position + lane.tokens as u64) as i64,
                    generated_tokens: 1,
                    token_id: 7,
                    status: 1,
                    ..Default::default()
                };
            }
            let mut timing = crate::execution::ExecutionTiming::default();
            timing.gpu_ns[0] = Some(dur_ms * 1_000_000);
            worker
                .scheduler
                .complete(crate::cache::Fence(f), &records, timing)
                .unwrap();
        }

        // 1. Short warm suffixes (8 x 12 = 96 <= joiner_cap 128): 8x256 passes even though
        //    its static packed_token_capacity (256) exceeds joiner_cap (128).
        admit_and_init(&mut worker, &tx, &router, &metrics, &mut gens, &mut fence, &mut next_seed, 8, 12);
        let summary_short = worker.scheduler.dp_ep_ready_summary();
        let ready_lanes =
            summary_short.ready_terminal_prefill_lanes + summary_short.ready_encoder_prefill_lanes;
        let ready_tokens =
            summary_short.ready_terminal_prefill_tokens + summary_short.ready_encoder_prefill_tokens;
        let (short_sel, _) = select_wide_packed_prefill_pass(
            &worker,
            &catalog,
            crate::execution::CollectiveClass::FullMainOnly,
            packed_indices,
            worker.config.limits.prefill_chunk_size,
            Some(128),
            ready_lanes,
            ready_tokens,
            ready_lanes,
            ready_tokens,
            worker.scheduler.has_any_prefill_spans(),
        );
        let (short_prop, short_plan) = short_sel.unwrap();
        let short_plan = short_plan.into_scheduled_plan(&worker.scheduler);
        assert_eq!(short_prop.graph_index, idx_8x256);
        assert_eq!(short_prop.lanes, 8);
        assert_eq!(short_prop.work_tokens, 96);

        // Drain the 8 short requests so we can admit 8 longer (32-token) requests cleanly.
        let f = fence;
        fence += 1;
        worker.scheduler.commit(&short_plan, crate::cache::Fence(f)).unwrap();
        let mut records =
            vec![crate::execution::CompletionRecord::default(); config.limits.request_slots];
        for lane in &short_plan.lanes {
            records[lane.request.slot as usize] = crate::execution::CompletionRecord {
                generation: lane.request.generation as i64,
                submission_sequence: f as i64,
                consumed_tokens: (lane.start_position + lane.tokens as u64) as i64,
                generated_tokens: 1,
                token_id: 7,
                status: 1,
                ..Default::default()
            };
        }
        let mut timing = crate::execution::ExecutionTiming::default();
        timing.gpu_ns[0] = Some(80_000_000);
        worker
            .scheduler
            .complete(crate::cache::Fence(f), &records, timing)
            .unwrap();

        // 2. Longer burst (8 x 32 = 256 > joiner_cap 128): 8x256 packs 256 > 128 so the
        //    live work-token joiner cap restricts selection to 4x128 (128 <= 128).
        admit_and_init(&mut worker, &tx, &router, &metrics, &mut gens, &mut fence, &mut next_seed, 8, 32);
        let summary_long = worker.scheduler.dp_ep_ready_summary();
        let ready_lanes_l =
            summary_long.ready_terminal_prefill_lanes + summary_long.ready_encoder_prefill_lanes;
        let ready_tokens_l =
            summary_long.ready_terminal_prefill_tokens + summary_long.ready_encoder_prefill_tokens;
        let (long_sel, _) = select_wide_packed_prefill_pass(
            &worker,
            &catalog,
            crate::execution::CollectiveClass::FullMainOnly,
            packed_indices,
            worker.config.limits.prefill_chunk_size,
            Some(128),
            ready_lanes_l,
            ready_tokens_l,
            ready_lanes_l,
            ready_tokens_l,
            worker.scheduler.has_any_prefill_spans(),
        );
        let (long_prop, _) = long_sel.unwrap();
        assert_eq!(
            long_prop.graph_index, idx_4x128,
            "live work_tokens (256) exceeding joiner_cap (128) must still pick 4x128"
        );
        assert_eq!(long_prop.work_tokens, 128);
    }

    #[test]
    fn encoder_only_backlog_lifts_joiner_chunk_cap_while_preserving_full_main_cap() {
        let (mut config, mut manifest, frontend) = dp_ep_test_config_and_manifest();
        config.prepared_sequence_tokens = 16_384;
        config.limits.request_slots = 16;
        config.limits.max_active = 16;
        config.limits.max_sequence_tokens = 16_384;
        config.limits.prefill_chunk_size = 4_096;
        config.limits.pages = 4_096;
        config.limits.snapshots = 32;
        config.parallelism = ParallelismContract::DpEp {
            world_size: 4,
            ep_hetero_recv_tokens: 12_288,
            ep_max_local_tokens: 4_096,
            dp_ep_narrow_max_fleet_concurrency: 0,
        };

        let base_pf = manifest
            .graphs
            .iter()
            .find(|g| g.kind == GraphKind::Prefill && g.batch_capacity == 1)
            .expect("single-lane prefill fixture")
            .clone();
        let base_pf_sem = config
            .contract
            .graphs
            .iter()
            .find(|g| g.graph == base_pf.name)
            .expect("single-lane prefill contract")
            .clone();

        manifest.graphs.retain(|g| !g.kind.is_prefill());
        config
            .contract
            .graphs
            .retain(|g| manifest.graphs.iter().any(|mg| mg.name == g.graph));

        for cap in [256usize, 512, 1024, 2048, 4096] {
            for (kind, name) in [
                (GraphKind::Prefill, format!("prefill{cap}")),
                (GraphKind::TerminalPrefill, format!("terminal_prefill{cap}")),
            ] {
                let mut g = base_pf.clone();
                g.name = name.clone();
                g.kind = kind;
                g.batch_capacity = 1;
                g.token_capacity = cap;
                g.packed_token_capacity = 0;
                g.estimated_duration_ns = (cap as u64) * 50_000;
                manifest.graphs.push(g);
                let mut cg = base_pf_sem.clone();
                cg.graph = name;
                config.contract.graphs.push(cg);
            }
        }
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let idx_enc_2048 = manifest
            .graphs
            .iter()
            .position(|g| g.name == "prefill2048")
            .unwrap();
        let idx_enc_4096 = manifest
            .graphs
            .iter()
            .position(|g| g.name == "prefill4096")
            .unwrap();
        let idx_term_2048 = manifest
            .graphs
            .iter()
            .position(|g| g.name == "terminal_prefill2048")
            .unwrap();

        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let stop = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(64);
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let scheduler = configure_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
        let mut worker = new_dp_ep_worker(&config, &frontend, &stop, &metrics, scheduler, rx, 64);

        let mut gens = Vec::new();
        let mut fence = 1u64;
        let mut seed = 1u32;
        let admit_and_init = |worker: &mut Worker<'_>,
                              tx: &mpsc::SyncSender<Vec<Incoming>>,
                              router: &Arc<DpRouter>,
                              metrics: &Arc<super::super::super::metrics::Metrics>,
                              gens: &mut Vec<crate::server::runtime::Generation>,
                              fence: &mut u64,
                              seed: &mut u32,
                              prompt_len: usize| {
            let s = *seed;
            *seed += 1;
            let prompt: Vec<u32> = (0..prompt_len as u32)
                .map(|k| 10 + ((s * 31 + k) % 240))
                .collect();
            let p = plain_prompt(prompt, 16, None);
            let (_, guard) = router.route(&p.tokens);
            let (inc, gen_rx) = make_incoming(p, metrics.clone(), guard);
            gens.push(gen_rx);
            tx.send(vec![inc]).unwrap();
            let _ = worker.admit().unwrap();
            while let Some(init_plan) = worker.scheduler.plan_rank_local() {
                let f = *fence;
                *fence += 1;
                worker
                    .scheduler
                    .commit(&init_plan, crate::cache::Fence(f))
                    .unwrap();
                let mut records =
                    vec![crate::execution::CompletionRecord::default(); config.limits.request_slots];
                for lane in &init_plan.lanes {
                    let req = worker.scheduler.request(lane.request).unwrap();
                    records[lane.request.slot as usize] = crate::execution::CompletionRecord {
                        generation: lane.request.generation as i64,
                        submission_sequence: f as i64,
                        consumed_tokens: req.consumed_tokens as i64,
                        generated_tokens: req.generated_tokens as i64,
                        token_id: -1,
                        status: 1,
                        ..Default::default()
                    };
                }
                let mut timing = crate::execution::ExecutionTiming::default();
                timing.gpu_ns[0] = Some(100_000);
                worker
                    .scheduler
                    .complete(crate::cache::Fence(f), &records, timing)
                    .unwrap();
            }
        };

        // 1. Advance 4 short prompts into active decode so ready_decode_lanes == 4.
        for _ in 0..4 {
            admit_and_init(&mut worker, &tx, &router, &metrics, &mut gens, &mut fence, &mut seed, 200);
            let plan = worker
                .scheduler
                .plan_single_prefill_for_proposal(GraphKind::TerminalPrefill, 256)
                .expect("short terminal prefill")
                .into_scheduled_plan(&worker.scheduler);
            let f = fence;
            fence += 1;
            worker
                .scheduler
                .commit(&plan, crate::cache::Fence(f))
                .unwrap();
            let mut records =
                vec![crate::execution::CompletionRecord::default(); config.limits.request_slots];
            for lane in &plan.lanes {
                records[lane.request.slot as usize] = crate::execution::CompletionRecord {
                    generation: lane.request.generation as i64,
                    submission_sequence: f as i64,
                    consumed_tokens: (lane.start_position as usize + lane.tokens) as i64,
                    generated_tokens: 1,
                    token_id: 7,
                    status: 1,
                    ..Default::default()
                };
            }
            let mut timing = crate::execution::ExecutionTiming::default();
            timing.gpu_ns[0] = Some(10_000_000);
            worker
                .scheduler
                .complete(crate::cache::Fence(f), &records, timing)
                .unwrap();
        }

        // 2. Single sporadic EncoderOnly joiner while 4 lanes decode (4 >= 1): stays capped at 2,048.
        admit_and_init(&mut worker, &tx, &router, &metrics, &mut gens, &mut fence, &mut seed, 8_192);
        let summary_one = worker.scheduler.dp_ep_ready_summary();
        assert_eq!(summary_one.ready_decode_lanes, 4);
        assert_eq!(summary_one.ready_encoder_prefill_lanes, 1);
        let (one_enc, _) = select_wide_prefill_for_class(
            &worker,
            &catalog,
            summary_one,
            crate::execution::CollectiveClass::EncoderOnly,
        )
        .expect("single joiner encoder proposal");
        assert_eq!(
            one_enc.graph_index, idx_enc_2048,
            "lone EncoderOnly joiner must stay capped at 2048 to protect decode ITL"
        );
        assert_eq!(one_enc.work_tokens, 2_048);

        // 3. Second EncoderOnly lane queues under continuous churn (4 decoders >= 2 prefills):
        //    EncoderOnly lifts to 4,096 while FullMainOnly stays capped at 2,048 for HeteroSplit.
        admit_and_init(&mut worker, &tx, &router, &metrics, &mut gens, &mut fence, &mut seed, 8_192);
        let summary_two = worker.scheduler.dp_ep_ready_summary();
        assert_eq!(summary_two.ready_decode_lanes, 4);
        assert_eq!(summary_two.ready_encoder_prefill_lanes, 2);
        let (two_enc, _) = select_wide_prefill_for_class(
            &worker,
            &catalog,
            summary_two,
            crate::execution::CollectiveClass::EncoderOnly,
        )
        .expect("backlog encoder proposal");
        assert_eq!(
            two_enc.graph_index, idx_enc_4096,
            "queued EncoderOnly backlog (>= 2 lanes) must lift cap to prefill4096"
        );
        assert_eq!(two_enc.work_tokens, 4_096);

        let (two_fm, _) = select_wide_prefill_for_class(
            &worker,
            &catalog,
            summary_two,
            crate::execution::CollectiveClass::FullMainOnly,
        )
        .expect("full-main proposal under encoder backlog");
        assert_eq!(
            two_fm.graph_index, idx_term_2048,
            "FullMainOnly must keep the 2048 joiner cap while decoders outnumber prefills"
        );
        assert_eq!(two_fm.work_tokens, 2_048);

        // 4. Pure cold ramp (0 active decoders, 1 long 8,192-token prompt): EncoderOnly uses 4,096.
        let mut cold_summary = summary_one;
        cold_summary.ready_decode_lanes = 0;
        let (cold_enc, _) = select_wide_prefill_for_class(
            &worker,
            &catalog,
            cold_summary,
            crate::execution::CollectiveClass::EncoderOnly,
        )
        .expect("cold ramp encoder proposal");
        assert_eq!(cold_enc.graph_index, idx_enc_4096);
        assert_eq!(cold_enc.work_tokens, 4_096);
    }

    #[test]
    fn wide_packed_prefill_enforces_joiner_cap_and_completion_tiers_under_cold_churn() {
        const MS: u64 = 1_000_000;
        // 0. Zero-completion packed TerminalPrefill must never beat single-lane even when
        //    single-lane also has 0 completions and smaller work_tokens (e.g. p=4096 vs 2048).
        assert!(!should_prefer_packed_prefill_over_single(
            GraphKind::TerminalPrefill,
            4_096,
            0,
            180 * MS,
            2_048,
            0,
            110 * MS,
        ));
        // Encoder-only packed `GraphKind::Prefill` keeps throughput-rate comparison unchanged.
        assert!(should_prefer_packed_prefill_over_single(
            GraphKind::Prefill,
            4_096,
            0,
            180 * MS,
            2_048,
            0,
            110 * MS,
        ));

        let (mut config, mut manifest, frontend) = dp_ep_test_config_and_manifest();
        config.prepared_sequence_tokens = 16_384;
        config.limits.request_slots = 32;
        config.limits.max_active = 32;
        config.limits.max_sequence_tokens = 16_384;
        config.limits.prefill_chunk_size = 4_096;
        config.limits.pages = 8_192;
        config.limits.snapshots = 64;
        config.parallelism = ParallelismContract::DpEp {
            world_size: 4,
            ep_hetero_recv_tokens: 12_288,
            ep_max_local_tokens: 4_096,
            dp_ep_narrow_max_fleet_concurrency: 0,
        };

        let base_pf = manifest
            .graphs
            .iter()
            .find(|g| g.kind == GraphKind::Prefill && g.batch_capacity == 1)
            .expect("single-lane prefill fixture")
            .clone();
        let base_pf_sem = config
            .contract
            .graphs
            .iter()
            .find(|g| g.graph == base_pf.name)
            .expect("single-lane prefill contract")
            .clone();
        let base_packed = manifest
            .graphs
            .iter()
            .find(|g| g.name == "terminal_packed_prefill4x256")
            .expect("packed terminal fixture")
            .clone();
        let base_packed_sem = config
            .contract
            .graphs
            .iter()
            .find(|g| g.graph == "terminal_packed_prefill4x256")
            .expect("packed terminal contract")
            .clone();

        manifest.graphs.retain(|g| !g.kind.is_prefill());
        config
            .contract
            .graphs
            .retain(|g| manifest.graphs.iter().any(|mg| mg.name == g.graph));

        for cap in [256usize, 512, 1024, 2048, 4096] {
            for (kind, name) in [
                (GraphKind::Prefill, format!("prefill{cap}")),
                (GraphKind::TerminalPrefill, format!("terminal_prefill{cap}")),
            ] {
                let mut g = base_pf.clone();
                g.name = name.clone();
                g.kind = kind;
                g.batch_capacity = 1;
                g.token_capacity = cap;
                g.packed_token_capacity = 0;
                g.estimated_duration_ns = (cap as u64) * 50_000;
                manifest.graphs.push(g);
                let mut cg = base_pf_sem.clone();
                cg.graph = name;
                config.contract.graphs.push(cg);
            }
        }
        for (name, batch, width, packed, dur_ms) in [
            ("packed-terminal-prefill-b16-w128-p2048", 16usize, 128usize, 2_048usize, 90u64),
            ("packed-terminal-prefill-b4-w512-p2048", 4, 512, 2_048, 120),
            ("packed-terminal-prefill-b4-w1024-p4096", 4, 1_024, 4_096, 175),
        ] {
            let mut g = base_packed.clone();
            g.name = name.to_string();
            g.kind = GraphKind::TerminalPrefill;
            g.batch_capacity = batch;
            g.token_capacity = width;
            g.packed_token_capacity = packed;
            g.estimated_duration_ns = dur_ms * MS;
            manifest.graphs.push(g);
            let mut cg = base_packed_sem.clone();
            cg.graph = name.to_string();
            config.contract.graphs.push(cg);
        }
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let idx_b4_w512 = manifest
            .graphs
            .iter()
            .position(|g| g.name == "packed-terminal-prefill-b4-w512-p2048")
            .unwrap();
        let idx_b4_w1024_4k = manifest
            .graphs
            .iter()
            .position(|g| g.name == "packed-terminal-prefill-b4-w1024-p4096")
            .unwrap();
        let idx_term_2048 = manifest
            .graphs
            .iter()
            .position(|g| g.name == "terminal_prefill2048")
            .unwrap();

        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let stop = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(64);
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let scheduler = configure_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
        let mut worker = new_dp_ep_worker(&config, &frontend, &stop, &metrics, scheduler, rx, 64);

        let mut gens = Vec::new();
        let mut fence = 1u64;
        let mut seed = 1u32;
        let admit_and_init = |worker: &mut Worker<'_>,
                              tx: &mpsc::SyncSender<Vec<Incoming>>,
                              router: &Arc<DpRouter>,
                              metrics: &Arc<super::super::super::metrics::Metrics>,
                              gens: &mut Vec<crate::server::runtime::Generation>,
                              fence: &mut u64,
                              seed: &mut u32,
                              prompt_len: usize| {
            let s = *seed;
            *seed += 1;
            let prompt: Vec<u32> = (0..prompt_len as u32)
                .map(|k| 10 + ((s * 37 + k) % 240))
                .collect();
            let p = plain_prompt(prompt, 16, None);
            let (_, guard) = router.route(&p.tokens);
            let (inc, gen_rx) = make_incoming(p, metrics.clone(), guard);
            gens.push(gen_rx);
            tx.send(vec![inc]).unwrap();
            let _ = worker.admit().unwrap();
            while let Some(init_plan) = worker.scheduler.plan_rank_local() {
                let f = *fence;
                *fence += 1;
                worker
                    .scheduler
                    .commit(&init_plan, crate::cache::Fence(f))
                    .unwrap();
                let mut records =
                    vec![crate::execution::CompletionRecord::default(); config.limits.request_slots];
                for lane in &init_plan.lanes {
                    let req = worker.scheduler.request(lane.request).unwrap();
                    records[lane.request.slot as usize] = crate::execution::CompletionRecord {
                        generation: lane.request.generation as i64,
                        submission_sequence: f as i64,
                        consumed_tokens: req.consumed_tokens as i64,
                        generated_tokens: req.generated_tokens as i64,
                        token_id: -1,
                        status: 1,
                        ..Default::default()
                    };
                }
                let mut timing = crate::execution::ExecutionTiming::default();
                timing.gpu_ns[0] = Some(100_000);
                worker
                    .scheduler
                    .complete(crate::cache::Fence(f), &records, timing)
                    .unwrap();
            }
        };

        // 1. Advance 6 short prompts into active decode so joiner_cap = 2048 stays active.
        for _ in 0..6 {
            admit_and_init(&mut worker, &tx, &router, &metrics, &mut gens, &mut fence, &mut seed, 128);
            let plan = worker
                .scheduler
                .plan_single_prefill_for_proposal(GraphKind::TerminalPrefill, 256)
                .unwrap()
                .into_scheduled_plan(&worker.scheduler);
            let f = fence;
            fence += 1;
            worker.scheduler.commit(&plan, crate::cache::Fence(f)).unwrap();
            let mut records =
                vec![crate::execution::CompletionRecord::default(); config.limits.request_slots];
            for lane in &plan.lanes {
                records[lane.request.slot as usize] = crate::execution::CompletionRecord {
                    generation: lane.request.generation as i64,
                    submission_sequence: f as i64,
                    consumed_tokens: (lane.start_position as usize + lane.tokens) as i64,
                    generated_tokens: 1,
                    token_id: 7,
                    status: 1,
                    ..Default::default()
                };
            }
            let mut timing = crate::execution::ExecutionTiming::default();
            timing.gpu_ns[0] = Some(10 * MS);
            worker
                .scheduler
                .complete(crate::cache::Fence(f), &records, timing)
                .unwrap();
        }

        // 2. Admit 4 pure cold 8,192-token prompts (0 completions on all packed TerminalPrefill
        //    shapes): packed pass must return None and FullMainOnly must use capped single-lane
        //    terminal_prefill2048 (never slicing cold prompts in b4-w1024-p4096 or b16-w128-p2048).
        for _ in 0..4 {
            admit_and_init(&mut worker, &tx, &router, &metrics, &mut gens, &mut fence, &mut seed, 8_192);
        }
        let cold_only_summary = worker.scheduler.dp_ep_ready_summary();
        let (uncapped_4k_only, _) = select_wide_packed_prefill_pass(
            &worker,
            &catalog,
            crate::execution::CollectiveClass::FullMainOnly,
            &[idx_b4_w1024_4k],
            worker.config.limits.prefill_chunk_size,
            Some(WIDE_JOINER_PREFILL_CHUNK_CAP),
            4,
            4 * 4_096,
            4,
            4 * 4_096,
            false,
        );
        assert!(
            uncapped_4k_only.is_none(),
            "joiner_cap=2048 must refuse uncapped p=4096 packed fallback when capped single-lane exists"
        );
        let (cold_fm, _) = select_wide_prefill_for_class(
            &worker,
            &catalog,
            cold_only_summary,
            crate::execution::CollectiveClass::FullMainOnly,
        )
        .expect("capped single-lane terminal fallback");
        assert!(!cold_fm.packed, "pure cold backlog must defer to single-lane, not 0-completion packed");
        assert_eq!(cold_fm.graph_index, idx_term_2048);
        assert_eq!(cold_fm.work_tokens, 2_048);

        // 3. Admit 2 warm 300-token prompts alongside the 4 cold prompts (6 decoders >= 6 prefills):
        //    b16-w128-p2048 completes 0 lanes (300 > 128), while b4-w512-p2048 completes 2 lanes
        //    within joiner_cap=2048 (300 + 300 + 512 + 512 = 1624 <= 2048) and b4-w1024-p4096
        //    exceeds joiner_cap (300 + 300 + 1024 + 1024 = 2648 > 2048).
        //    Completion-tier + joiner_cap selection MUST pick b4-w512-p2048.
        for _ in 0..2 {
            admit_and_init(&mut worker, &tx, &router, &metrics, &mut gens, &mut fence, &mut seed, 300);
        }
        let mixed_summary = worker.scheduler.dp_ep_ready_summary();
        assert_eq!(mixed_summary.ready_decode_lanes, 6);
        assert_eq!(mixed_summary.ready_prefill_lanes, 6);
        let (mixed_fm, mixed_plan) = select_wide_prefill_for_class(
            &worker,
            &catalog,
            mixed_summary,
            crate::execution::CollectiveClass::FullMainOnly,
        )
        .expect("mixed warm+cold FullMainOnly proposal");
        assert!(mixed_fm.packed);
        assert_eq!(
            mixed_fm.graph_index, idx_b4_w512,
            "completion-tier + joiner_cap selection must pick b4-w512-p2048 (2 completions, <=2048) over 0-completion b16-w128-p2048 and uncapped b4-w1024-p4096"
        );
        assert!(mixed_fm.work_tokens <= WIDE_JOINER_PREFILL_CHUNK_CAP);
        assert_eq!(
            worker.scheduler.prefill_plan_completed_lanes(&mixed_plan),
            2
        );
    }

    #[test]
    fn dp4_ep4_wave_fairness_sustains_wide_speculative_decode_under_prefill_stream() {
        let (mut config, mut manifest, frontend) = dp_ep_test_config_and_manifest();
        // Single-lane prefill catalog (no packed prefill) mirrors real single-lane serving so
        // queued peer prefills execute one wave at a time alongside Rank 0's speculative decode.
        manifest
            .graphs
            .retain(|g| !(g.kind.is_prefill() && g.batch_capacity > 1));
        config
            .contract
            .graphs
            .retain(|g| manifest.graphs.iter().any(|mg| mg.name == g.graph));
        config.limits.request_slots = 4;
        config.limits.max_active = 4;

        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));

        let mut senders = Vec::new();
        let mut threads = Vec::new();
        for rank in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(64);
            senders.push(tx);
            let cfg = config.clone();
            let fe = frontend.clone();
            let st = stop.clone();
            let m = metrics.clone();
            let fm = fleet_metrics.clone();
            let coord = coordinator.clone();
            let fab = fabric.clone();
            let man = manifest.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_scheduler(&cfg, &man, PolicyConfig::default()).unwrap();
                let mut worker = new_dp_ep_worker(&cfg, &fe, &st, &m, scheduler, rx, 64);
                worker.inputs = Some(crate::model::Inputs::new(&cfg, &man).unwrap());
                let mut backend = MockRankBackend::new(rank, man, &cfg, fab, Vec::new());
                let res = run_dp_ep_rank(rank, &mut worker, &mut backend, &coord, &fm);
                if let Err(err) = &res {
                    coord.abort(err.clone());
                }
                res
            }));
        }

        // Start a long-generating decoder directly on Rank 0 and wait for its first token so
        // Rank 0 is stably proposing width=8 speculative decode.
        let decode_prompt = plain_prompt(vec![65; 40], 48, None);
        let (_, g_dec) = router.route(&decode_prompt.tokens);
        let (inc_dec, mut gen_dec) = make_incoming(decode_prompt, metrics.clone(), g_dec);
        senders[0].send(vec![inc_dec]).unwrap();
        coordinator.wake_all();
        loop {
            match gen_dec.events.blocking_recv().expect("decode stream closed") {
                GenerationEvent::Token(_) => break,
                GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => {
                    panic!("unexpected decode error: {e}");
                }
                _ => {}
            }
        }
        fabric.clear_launches();

        // Enqueue 4 distinct 200-token prompts on each peer rank (1..4) so FullMainOnly
        // terminal_prefill256 work is continuously queued while Rank 0 decodes.
        let mut peer_gens = Vec::new();
        for peer in 1..4 {
            for seq in 0..4u32 {
                let mut toks = vec![70 + (peer as u32) * 10 + seq; 200];
                toks[0] = 10 + seq;
                let p = plain_prompt(toks, 1, None);
                let (_, g) = router.route(&p.tokens);
                let (inc, gen_stream) = make_incoming(p, metrics.clone(), g);
                senders[peer].send(vec![inc]).unwrap();
                peer_gens.push(gen_stream);
            }
        }
        coordinator.wake_all();

        let mut decode_done = false;
        while let Some(ev) = gen_dec.events.blocking_recv() {
            if matches!(ev, GenerationEvent::Finished { .. }) {
                decode_done = true;
                break;
            }
        }
        assert!(decode_done);
        for mut gen_stream in peer_gens {
            let mut finished = false;
            while let Some(ev) = gen_stream.events.blocking_recv() {
                if matches!(ev, GenerationEvent::Finished { .. }) {
                    finished = true;
                    break;
                }
            }
            assert!(finished);
        }

        let r0_spec: Vec<String> = fabric
            .launches()
            .into_iter()
            .filter(|(rank, _, kind, _, live)| *rank == 0 && *kind == GraphKind::Speculative && *live > 0)
            .map(|(_, name, _, _, _)| name)
            .collect();
        let w8_waves = r0_spec.iter().filter(|n| n.ends_with("x8")).count();
        let w1_waves = r0_spec.iter().filter(|n| n.ends_with("x1")).count();
        let mut max_consec_w1 = 0usize;
        let mut cur_w1 = 0usize;
        for name in &r0_spec {
            if name.ends_with("x1") {
                cur_w1 += 1;
                max_consec_w1 = max_consec_w1.max(cur_w1);
            } else {
                cur_w1 = 0;
            }
        }
        // Without the SpecWidthOne wait-counter and decode-fairness fix, Rank 0 stays locked in
        // SpecWidthOne for every peer prefill wave. With the fix, width=8 waves interleave cleanly
        // and never suffer back-to-back SpecWidthOne lock-in.
        assert!(
            w8_waves >= 4,
            "expected sustained width=8 speculative decode waves, got w8={w8_waves} w1={w1_waves} seq={r0_spec:?}"
        );
        assert!(
            max_consec_w1 <= 1,
            "SpecWidthOne must not run back-to-back while width=8 decode is proposed: max_consec_w1={max_consec_w1} seq={r0_spec:?}"
        );

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        drop(senders);
        for handle in threads {
            handle.join().unwrap().unwrap();
        }
    }

    #[test]
    fn dp4_ep4_fleet_metrics_delta_handles_noop_increment_decrement_and_oob() {
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(256, 64, 0, 8));
        let fleet = DpEpFleetMetrics::new(metrics.clone(), 4);
        let r0 = SchedulerStats {
            cache_lookups: 5,
            cache_hits: 3,
            reused_tokens: 120,
            active_requests: 2,
            free_pages: 40,
            ..Default::default()
        };
        let r2 = SchedulerStats {
            cache_lookups: 4,
            cache_hits: 4,
            reused_tokens: 200,
            active_requests: 1,
            free_pages: 55,
            ..Default::default()
        };
        fleet.update(0, r0, 3);
        // Repeating identical stats is a clean no-op without doubling totals.
        fleet.update(0, r0, 3);
        fleet.update(2, r2, 1);
        // Out-of-range rank updates are safely ignored.
        fleet.update(9, r2, 7);
        let snap = metrics.snapshot(true);
        assert_eq!(snap.active, 3);
        assert_eq!(snap.pending, 4);
        assert_eq!(snap.free_pages, 95);

        let r0_next = SchedulerStats {
            cache_lookups: 6,
            cache_hits: 4,
            reused_tokens: 184,
            active_requests: 1,
            free_pages: 52,
            ..Default::default()
        };
        fleet.update(0, r0_next, 0);
        let snap2 = metrics.snapshot(true);
        assert_eq!(snap2.active, 2);
        assert_eq!(snap2.pending, 1);
        assert_eq!(snap2.free_pages, 107);

        fleet.update(0, SchedulerStats::default(), 0);
        fleet.update(2, SchedulerStats::default(), 0);
        let snap3 = metrics.snapshot(true);
        assert_eq!(snap3.active, 0);
        assert_eq!(snap3.pending, 0);
        assert_eq!(snap3.free_pages, 0);
    }

    #[test]
    fn dp4_ep4_fleet_metrics_tracks_wide_and_narrow_lane_phase_gauges() {
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(256, 64, 0, 8));
        let fleet = DpEpFleetMetrics::new(metrics.clone(), 4);
        // Wide mode: each rank owns disjoint requests; fleet sums decode and prefill+pending.
        let r0 = SchedulerStats {
            active_requests: 5,
            active_decode_lanes: 3,
            active_prefill_lanes: 2,
            ..Default::default()
        };
        let r1 = SchedulerStats {
            active_requests: 4,
            active_decode_lanes: 1,
            active_prefill_lanes: 3,
            ..Default::default()
        };
        fleet.update(0, r0, 7);
        fleet.update(1, r1, 2);
        let snap = metrics.snapshot(false);
        assert_eq!(snap.active, 9);
        assert_eq!(snap.active_decode_lanes, 4);
        assert_eq!(snap.queued_prefill_lanes, 5 + 9);
        let text = metrics.render();
        assert!(text.contains("flare_active_decode_lanes 4\n"));
        assert!(text.contains("flare_queued_prefill_lanes 14\n"));

        // Clearing pending on rank 0 lowers queued_prefill_lanes by exactly 7.
        fleet.clear_pending(0);
        assert_eq!(metrics.snapshot(false).queued_prefill_lanes, 5 + 2);

        // Narrow mode: 4-way replicated request where only rank 0 owns it (no 4x inflation).
        let replicated = SchedulerStats {
            active_requests: 2,
            active_decode_lanes: 1,
            active_prefill_lanes: 1,
            ..Default::default()
        };
        for rank in 0..4 {
            let (owned_active, owned_decode, owned_prefill, owned_pending) =
                if rank == 0 { (2, 1, 1, 3) } else { (0, 0, 0, 0) };
            fleet.update_with_ownership(
                rank,
                replicated,
                owned_active,
                owned_decode,
                owned_prefill,
                owned_pending,
                true,
            );
        }
        let narrow = metrics.snapshot(false);
        assert_eq!(narrow.active, 2);
        assert_eq!(narrow.active_decode_lanes, 1);
        assert_eq!(narrow.queued_prefill_lanes, 4);
        assert_eq!(narrow.pending, 3);
    }

    #[test]
    fn dp4_ep4_rank_fails_closed_when_async_transfer_faults() {
        let (config, mut rank0_manifest, frontend) = dp_ep_test_config_and_manifest();
        let mut peer_manifest = rank0_manifest.clone();
        let faulted = Arc::new(AtomicBool::new(true));
        let peer_faulted = faulted.clone();
        rank0_manifest.async_transfers = Some(crate::execution::AsyncTransferHealth::new(Arc::new(
            || Ok(()),
        )));
        peer_manifest.async_transfers = Some(crate::execution::AsyncTransferHealth::new(Arc::new(
            move || {
                if peer_faulted.load(Ordering::Acquire) {
                    Err(Error::execution(
                        ExecutionError::Worker,
                        "async transfer channel 'experts' on rank 1 faulted: IoFailure",
                    ))
                } else {
                    Ok(())
                }
            },
        )));
        let peers = RankPeers::Threads(vec![peer_manifest]);
        let health = collect_async_transfer_health(&rank0_manifest, Some(&peers));
        assert_eq!(health.len(), 2);

        let mut metrics = super::super::super::metrics::Metrics::new(256, 64, 0, 8);
        metrics.async_transfer_health = health;
        let metrics = Arc::new(metrics);
        let fleet = DpEpFleetMetrics::new(metrics.clone(), 4);
        let catalog = DpEpCatalog::from_manifest(&rank0_manifest, config.parallelism).unwrap();
        let coordinator = DpEpCoordinator::new(catalog);
        let scheduler =
            configure_scheduler(&config, &rank0_manifest, PolicyConfig::default()).unwrap();
        let stop = AtomicBool::new(false);
        let (_tx, rx) = mpsc::channel();
        let mut worker = new_dp_ep_worker(&config, &frontend, &stop, &metrics, scheduler, rx, 4);
        let fabric = Arc::new(MockEpFabric::new(4, 0));
        let mut backend = MockRankBackend::new(0, rank0_manifest, &config, fabric, Vec::new());

        let err = run_dp_ep_rank(0, &mut worker, &mut backend, &coordinator, &fleet)
            .expect_err("DP-EP rank loop must fail closed when a peer AsyncTransfer channel faults");
        assert!(err.to_string().contains("IoFailure"), "{err}");
        assert_eq!(backend.next_fence, 1, "no graph submission may occur after a channel fault");
    }

    #[test]
    fn dp4_ep4_undrained_shutdown_clears_rank_pending_while_preserving_slot_gauges() {
        struct ShutdownBackend {
            outstanding: usize,
            abandoned: bool,
            closed: bool,
        }

        impl StartupBackend for ShutdownBackend {
            fn referenced_tuning_graphs(&self) -> Vec<usize> {
                Vec::new()
            }
            fn run_tuning_graph(&mut self, _index: usize) -> Result<()> {
                Ok(())
            }
            fn finish_startup(&mut self) -> Result<()> {
                Ok(())
            }
            fn outstanding(&self) -> usize {
                self.outstanding
            }
            fn close(&mut self) -> Shutdown {
                self.closed = true;
                Shutdown {
                    drained: true,
                    error: None,
                }
            }
            fn abandon(&mut self, error: Error) -> Shutdown {
                self.abandoned = true;
                Shutdown {
                    drained: false,
                    error: Some(error),
                }
            }
        }

        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = DpEpCoordinator::new(catalog);
        let abort_err = Error::execution(ExecutionError::Worker, "injected peer abort");
        coordinator.abort(abort_err.clone());

        let metrics = Arc::new(super::super::super::metrics::Metrics::new(256, 64, 0, 8));
        let fleet = DpEpFleetMetrics::new(metrics.clone(), 4);
        let r0_stats = SchedulerStats {
            active_requests: 2,
            free_pages: 40,
            ..Default::default()
        };
        let r1_stats = SchedulerStats {
            active_requests: 1,
            free_pages: 55,
            ..Default::default()
        };
        fleet.update(0, r0_stats, 3);
        fleet.update(1, r1_stats, 2);

        let stop = AtomicBool::new(false);
        let (_tx0, rx0) = mpsc::channel();
        let mut worker0 = new_dp_ep_worker(
            &config,
            &frontend,
            &stop,
            &metrics,
            configure_scheduler(&config, &manifest, PolicyConfig::default()).unwrap(),
            rx0,
            4,
        );
        let mut exec0 = ShutdownBackend {
            outstanding: 1,
            abandoned: false,
            closed: false,
        };
        let shutdown0 = finalize_dp_ep_rank_shutdown(
            0,
            &mut worker0,
            &mut exec0,
            &coordinator,
            &fleet,
            Some(abort_err.clone()),
        );
        assert!(exec0.abandoned);
        assert!(!shutdown0.drained);
        let snap0 = metrics.snapshot(true);
        assert_eq!(snap0.pending, 2, "abandoned rank 0 pending count must be cleared");
        assert_eq!(
            snap0.active, 3,
            "unreleased active_requests gauge must stay intact when drained == false"
        );
        assert_eq!(
            snap0.free_pages, 95,
            "unreleased free_pages gauge must stay intact when drained == false"
        );

        let (_tx1, rx1) = mpsc::channel();
        let mut worker1 = new_dp_ep_worker(
            &config,
            &frontend,
            &stop,
            &metrics,
            configure_scheduler(&config, &manifest, PolicyConfig::default()).unwrap(),
            rx1,
            4,
        );
        let mut exec1 = ShutdownBackend {
            outstanding: 0,
            abandoned: false,
            closed: false,
        };
        let shutdown1 = finalize_dp_ep_rank_shutdown(
            1,
            &mut worker1,
            &mut exec1,
            &coordinator,
            &fleet,
            None,
        );
        assert!(exec1.closed);
        assert!(shutdown1.drained);
        let snap1 = metrics.snapshot(true);
        assert_eq!(snap1.pending, 0, "drained rank 1 must clear pending without underflow");
        assert_eq!(
            snap1.active, 2,
            "rank 1's released active_requests gauge should update while rank 0 stays intact"
        );

        // Redundant and out-of-range clears remain no-ops without underflow.
        fleet.clear_pending(0);
        fleet.clear_pending(99);
        assert_eq!(metrics.snapshot(true).pending, 0);
    }

    #[test]
    fn dp4_ep4_prefix_aware_router_preserves_multi_turn_kv_cache_affinity() {
        let (mut config, manifest, frontend) = dp_ep_test_config_and_manifest();
        config.limits.pages = 128;
        config.limits.snapshots = 16;
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));

        let mut senders = Vec::new();
        let mut threads = Vec::new();
        for rank in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(64);
            senders.push(tx);
            let cfg = config.clone();
            let fe = frontend.clone();
            let st = stop.clone();
            let m = metrics.clone();
            let fm = fleet_metrics.clone();
            let coord = coordinator.clone();
            let fab = fabric.clone();
            let man = manifest.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_scheduler(&cfg, &man, PolicyConfig::default()).unwrap();
                let mut worker = new_dp_ep_worker(&cfg, &fe, &st, &m, scheduler, rx, 64);
                worker.inputs = Some(crate::model::Inputs::new(&cfg, &man).unwrap());
                let mut backend = MockRankBackend::new(rank, man, &cfg, fab, Vec::new());
                let res = run_dp_ep_rank(rank, &mut worker, &mut backend, &coord, &fm);
                if let Err(err) = &res {
                    coord.abort(err.clone());
                }
                res
            }));
        }

        // Shared 128-token system prompt + 4 distinct Turn-0 user suffixes (64 tokens each = 192 total).
        let sys_prompt: Vec<u32> = (0u32..128).map(|i| 33 + (i % 60)).collect();
        let (_, warm_guard) = router.route_replicated(&sys_prompt);
        drop(warm_guard);

        let mut turn0_prompts = Vec::new();
        let mut turn0_ranks = Vec::new();
        let mut turn0_streams = Vec::new();
        for conv in 0u32..4 {
            let mut prompt = sys_prompt.clone();
            prompt.extend((0u32..64).map(|i| 100 + conv * 20 + (i % 19)));
            let p = plain_prompt(prompt.clone(), 2, None);
            let (rank, guard) = router.route(&p.tokens);
            let (inc, stream) = make_incoming(p, metrics.clone(), guard);
            senders[rank].send(vec![inc]).unwrap();
            turn0_prompts.push(prompt);
            turn0_ranks.push(rank);
            turn0_streams.push(stream);
        }
        coordinator.wake_all();
        // Zero-skew balance places one conversation on each rank.
        let mut sorted_r0 = turn0_ranks.clone();
        sorted_r0.sort_unstable();
        assert_eq!(sorted_r0, vec![0, 1, 2, 3]);

        for mut stream in turn0_streams {
            let mut done = false;
            while let Some(ev) = stream.events.blocking_recv() {
                if matches!(ev, GenerationEvent::Finished { .. }) {
                    done = true;
                    break;
                }
            }
            assert!(done);
        }

        let reused_before = metrics.snapshot(true).reused_tokens;
        let mut turn1_streams = Vec::new();
        for (conv, (base_prompt, &expected_rank)) in
            turn0_prompts.iter().zip(&turn0_ranks).enumerate()
        {
            let mut turn1 = base_prompt.clone();
            turn1.extend((0u32..32).map(|i| 190 + (conv as u32) * 10 + (i % 9)));
            let p = plain_prompt(turn1, 2, None);
            let (rank, guard) = router.route(&p.tokens);
            assert_eq!(
                rank, expected_rank,
                "Turn-1 of conversation {conv} must route back to Turn-0 rank {expected_rank}"
            );
            let (inc, stream) = make_incoming(p, metrics.clone(), guard);
            senders[rank].send(vec![inc]).unwrap();
            turn1_streams.push(stream);
        }
        coordinator.wake_all();

        for mut stream in turn1_streams {
            let mut done = false;
            while let Some(ev) = stream.events.blocking_recv() {
                if matches!(ev, GenerationEvent::Finished { .. }) {
                    done = true;
                    break;
                }
            }
            assert!(done);
        }
        let reused_delta = metrics.snapshot(true).reused_tokens - reused_before;
        // Each Turn-1 request hits its Turn-0 checkpoint on its owning rank (>= 190 tokens x 4).
        assert!(
            reused_delta >= 4 * 190,
            "expected multi-turn prefix cache reuse across all 4 conversations, got reused_delta={reused_delta}"
        );

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        drop(senders);
        for handle in threads {
            handle.join().unwrap().unwrap();
        }
    }

    fn dual_catalog_fixture(narrow_lanes: usize) -> (ModelConfig, ExecutionManifest, Frontend) {
        let (mut config, mut manifest, frontend) = dp_ep_test_config_and_manifest();
        config.parallelism = ParallelismContract::DpEp {
            world_size: 4,
            ep_hetero_recv_tokens: 1024,
            ep_max_local_tokens: 1024,
            dp_ep_narrow_max_fleet_concurrency: narrow_lanes,
        };
        let mut extra_graphs = Vec::new();
        let mut extra_contracts = Vec::new();
        let narrow_batch_cap = narrow_lanes.next_power_of_two();
        for g in &manifest.graphs {
            let mirror = match g.kind {
                GraphKind::Prefill | GraphKind::TerminalPrefill => {
                    g.batch_capacity <= narrow_batch_cap
                }
                GraphKind::Resume | GraphKind::Speculative => g.batch_capacity <= narrow_batch_cap,
                _ => false,
            };
            if mirror {
                let mut narrow = g.clone();
                narrow.name = format!("narrow-{}", g.name);
                extra_graphs.push(narrow);
                let mut sem = config.contract.graph(&g.name).unwrap().clone();
                sem.graph = format!("narrow-{}", g.name);
                extra_contracts.push(sem);
            }
        }
        manifest.graphs.extend(extra_graphs);
        config.contract.graphs.extend(extra_contracts);
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        crate::model::catalog::validate(&config, &manifest).unwrap();
        (config, manifest, frontend)
    }

    fn make_dual_incoming(
        prompt: Prompt,
        metrics: Arc<super::super::super::metrics::Metrics>,
    ) -> (Incoming, super::super::Generation) {
        let (events, receiver) = tokio::sync::mpsc::channel(256);
        let (admission, admitted) = tokio::sync::oneshot::channel();
        let (first_token, first_token_ready) = tokio::sync::oneshot::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let failure = Arc::new(Mutex::new(None));
        let outcome = super::super::RequestOutcome::new(metrics.clone(), false);
        let incoming = Incoming {
            _capacity: None,
            _rank_load: None,
            arrival_ns: 1,
            publications: Default::default(),
            prompt_score_end: 0,
            prompt_scored: 0,
            prompt,
            events,
            admission: Mutex::new(Some(admission)),
            first_token: std::cell::Cell::new(Some(first_token)),
            cancelled: cancelled.clone(),
            failure: failure.clone(),
            outcome: outcome.clone(),
            metrics,
            observation: None,
            host_lookup: false,
            readmitted: false,
            blocked: None,
            pool_lookup: None,
            pool_lookup_started: None,
            pool_lookup_reissued: false,
            host_lookup_outcome: None,
            pool_plan: None,
            restore_wait: super::super::RestoreWait::default(),
            grammar_reasoning_mode: None,
            one_shot_mask: None,
            shadow_replica: false,
            narrow_request_id: 0,
        };
        let generation = super::super::Generation {
            events: receiver,
            _capacity: None,
            admission: admitted,
            first_token: Some(first_token_ready),
            cancelled,
            failure,
            outcome,
            enqueue_ns: None,
        };
        (incoming, generation)
    }

    fn spawn_dual_mode_cluster(
        config: Arc<ModelConfig>,
        manifest: ExecutionManifest,
        frontend: Arc<Frontend>,
        fabric: Arc<MockEpFabric>,
        grammar_target: Vec<u32>,
    ) -> (
        Arc<DpEpCoordinator>,
        Arc<DpRouter>,
        Arc<DualModeIngress>,
        Arc<super::super::super::metrics::Metrics>,
        Arc<AtomicBool>,
        Vec<mpsc::SyncSender<Vec<Incoming>>>,
        Vec<JoinHandle<Result<()>>>,
    ) {
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let dual_ingress = Arc::new(DualModeIngress::new(router.clone(), 4, 64));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));
        let mut senders = Vec::with_capacity(4);
        let mut threads = Vec::new();
        for rank in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(32);
            senders.push(tx);
            let r_cfg = config.clone();
            let r_fe = frontend.clone();
            let r_stop = stop.clone();
            let r_metrics = metrics.clone();
            let r_fleet = fleet_metrics.clone();
            let r_coord = coordinator.clone();
            let r_dual = dual_ingress.clone();
            let r_manifest = manifest.clone();
            let r_fabric = fabric.clone();
            let r_target = grammar_target.clone();
            threads.push(thread::spawn(move || {
                let (scheduler, dual_catalog_state) =
                    configure_dual_rank_scheduler(&r_cfg, &r_manifest, PolicyConfig::default())?;
                let inputs = crate::model::Inputs::new(&r_cfg, &r_manifest)?;
                let mut worker = new_dp_ep_worker(
                    &r_cfg, &r_fe, &r_stop, &r_metrics, scheduler, rx, 32,
                );
                worker.inputs = Some(inputs);
                worker.dual_catalog = dual_catalog_state;
                r_fleet.update_worker(rank, &worker, r_coord.mode() == ExecutionMode::Narrow);
                let mut backend =
                    MockRankBackend::new(rank, r_manifest, &r_cfg, r_fabric, r_target);
                let result = run_dp_ep_rank_with_ingress(
                    rank,
                    &mut worker,
                    &mut backend,
                    &r_coord,
                    &r_fleet,
                    Some(&r_dual),
                );
                let final_error = match &result {
                    Err(err) => {
                        r_coord.abort(err.clone());
                        err.clone()
                    }
                    Ok(()) => Error::execution(ExecutionError::Closed, "DP-EP test runtime stopped"),
                };
                r_dual.close_and_fail_all(&final_error);
                worker.fail_all(&final_error);
                result
            }));
        }
        (coordinator, router, dual_ingress, metrics, stop, senders, threads)
    }

    fn drain_generation(mut stream: super::super::Generation) -> (Vec<u32>, u64, &'static str, crate::output::Termination) {
        let mut toks = Vec::new();
        while let Some(ev) = stream.events.blocking_recv() {
            match ev {
                GenerationEvent::Token(t) => toks.push(t),
                GenerationEvent::Finished {
                    reused_prompt_tokens,
                    reason,
                    termination,
                    ..
                } => return (toks, reused_prompt_tokens, reason, termination),
                GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => {
                    panic!("unexpected request failure: {e}");
                }
                _ => {}
            }
        }
        panic!("generation stream closed before Finished");
    }

    #[test]
    fn dp4_ep4_dual_mode_narrow_c1_plain_speculative_and_grammar_uses_only_narrow_compute() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let mut grammar_target: Vec<u32> = b"{\"tool\":\"ok\"}".iter().map(|&b| b as u32).collect();
        grammar_target.push(256);
        let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) = spawn_dual_mode_cluster(
            config.clone(),
            manifest,
            frontend,
            fabric.clone(),
            grammar_target,
        );
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        // 1. Plain C1 speculative decode in Narrow mode.
        let p1 = plain_prompt(vec![65, 66, 67, 68, 69, 70], 10, None);
        let (inc1, stream1) = make_dual_incoming(p1, metrics.clone());
        dual_ingress.try_enqueue(vec![inc1]).unwrap();
        coordinator.wake_all();
        let (toks1, _, _, _) = drain_generation(stream1);
        assert_eq!(toks1.len(), 10);

        // 2. Grammar-constrained C2 in Narrow mode (<= dp_ep_narrow_max_fleet_concurrency = 2).
        let tok = byte_tokenizer();
        let compiler = GrammarCompiler::new(&tok, config.contract.vocabulary, &[256], &[]).unwrap();
        let schema = json!({
            "type": "object",
            "properties": { "tool": { "const": "ok" } },
            "required": ["tool"],
            "additionalProperties": false
        });
        let m_a = compiler.compile_json_schema(&schema).unwrap();
        let m_b = compiler.compile_json_schema(&schema).unwrap();
        let (inc_a, stream_a) = make_dual_incoming(
            plain_prompt(vec![71, 72, 73, 74], 24, Some(m_a)),
            metrics.clone(),
        );
        let (inc_b, stream_b) = make_dual_incoming(
            plain_prompt(vec![75, 76, 77, 78], 24, Some(m_b)),
            metrics.clone(),
        );
        dual_ingress.try_enqueue(vec![inc_a, inc_b]).unwrap();
        coordinator.wake_all();
        for stream in [stream_a, stream_b] {
            let (toks, _, reason, _) = drain_generation(stream);
            assert_eq!(reason, "stop");
            let out: String = toks
                .iter()
                .filter(|&&t| t < 256)
                .map(|&t| t as u8 as char)
                .collect();
            assert_eq!(out, "{\"tool\":\"ok\"}");
            assert_eq!(toks.last().copied(), Some(256));
        }

        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);
        let launches = fabric.launches();
        let wide_compute: Vec<_> = launches
            .iter()
            .filter(|(_, _, kind, is_narrow, _)| {
                !*is_narrow
                    && !matches!(
                        kind,
                        GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot | GraphKind::Vision
                    )
            })
            .collect();
        assert!(
            wide_compute.is_empty(),
            "Narrow mode must never launch wide compute graphs: {wide_compute:?}"
        );
        assert!(
            launches
                .iter()
                .any(|(_, name, _, is_narrow, _)| *is_narrow && name.starts_with("narrow-speculative")),
            "expected narrow-speculative launches"
        );

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn dp4_ep4_dual_mode_narrow_exact_prompt_hit_runs_lockstep_narrow_resume_never_wide() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) = spawn_dual_mode_cluster(
            config,
            manifest,
            frontend,
            fabric.clone(),
            Vec::new(),
        );

        let prompt_tokens: Vec<u32> = (0..43).map(|i| 65 + (i % 26)).collect();
        // Round 0: cold prefill + snapshot on all 4 ranks.
        let (inc0, s0) = make_dual_incoming(plain_prompt(prompt_tokens.clone(), 6, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc0]).unwrap();
        coordinator.wake_all();
        let (toks0, reused0, _, _) = drain_generation(s0);
        assert_eq!(toks0.len(), 6);
        assert_eq!(reused0, 0);

        // Round 1: exact-prompt hit must Restore on all 4 ranks and run lockstep narrow-resume1 (never wide resume1).
        fabric.clear_launches();
        let (inc1, s1) = make_dual_incoming(plain_prompt(prompt_tokens.clone(), 6, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc1]).unwrap();
        coordinator.wake_all();
        let (toks1, reused1, _, _) = drain_generation(s1);
        assert_eq!(toks1.len(), 6);
        assert_eq!(reused1, 43);

        let launches = fabric.launches();
        let restore_ranks: std::collections::BTreeSet<usize> = launches
            .iter()
            .filter(|(_, _, kind, _, _)| *kind == GraphKind::Restore)
            .map(|(r, _, _, _, _)| *r)
            .collect();
        assert_eq!(restore_ranks, [0, 1, 2, 3].into_iter().collect());
        let narrow_resume_ranks: std::collections::BTreeSet<usize> = launches
            .iter()
            .filter(|(_, name, kind, is_narrow, _)| {
                *kind == GraphKind::Resume && *is_narrow && name.starts_with("narrow-")
            })
            .map(|(r, _, _, _, _)| *r)
            .collect();
        assert_eq!(narrow_resume_ranks, [0, 1, 2, 3].into_iter().collect());
        assert!(
            launches
                .iter()
                .all(|(_, _, kind, is_narrow, _)| !(*kind == GraphKind::Resume && !*is_narrow)),
            "Narrow exact-prompt hit must NEVER run wide resume*: {launches:?}"
        );

        // Round 2: max_new_tokens == 1 exact-prompt hit finishes cleanly in narrow-resume1.
        let (inc2, s2) = make_dual_incoming(plain_prompt(prompt_tokens, 1, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc2]).unwrap();
        coordinator.wake_all();
        let (toks2, reused2, _, _) = drain_generation(s2);
        assert_eq!(toks2.len(), 1);
        assert_eq!(reused2, 43);

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn dp4_ep4_dual_mode_cross_rank_prefix_consensus_blocks_wide_only_phantom_restore() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) = spawn_dual_mode_cluster(
            config,
            manifest,
            frontend,
            fabric.clone(),
            Vec::new(),
        );

        // Burst 4 distinct prompts (> narrow_lanes = 2) so each prompt is cached on ONLY ONE rank in Wide mode.
        let wide_only_prompt: Vec<u32> = (0..45).map(|i| 80 + (i % 20)).collect();
        let mut batch = Vec::new();
        let mut streams = Vec::new();
        for idx in 0..4u32 {
            let prompt = if idx == 0 {
                wide_only_prompt.clone()
            } else {
                (0..40).map(|i| 40 + idx * 7 + (i % 15)).collect()
            };
            let (inc, stream) = make_dual_incoming(plain_prompt(prompt, 4, None), metrics.clone());
            batch.push(inc);
            streams.push(stream);
        }
        dual_ingress.try_enqueue(batch).unwrap();
        coordinator.wake_all();
        for s in streams {
            let (toks, _, _, _) = drain_generation(s);
            assert_eq!(toks.len(), 4);
        }
        // Wait for clean idle-boundary Wide -> Narrow re-entry.
        for _ in 0..200 {
            if coordinator.mode() == ExecutionMode::Narrow {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(
            coordinator.mode(),
            ExecutionMode::Narrow,
            "fleet must re-enter Narrow mode once Wide burst drains to zero active requests"
        );

        // Now submit `wide_only_prompt` in Narrow mode: only 1 rank has it cached!
        // Cross-rank prefix consensus must reject the 1-rank hit -> cold Init + narrow-prefill + Snapshot on all 4 ranks.
        fabric.clear_launches();
        let (inc_cold, s_cold) = make_dual_incoming(
            plain_prompt(wide_only_prompt.clone(), 4, None),
            metrics.clone(),
        );
        dual_ingress.try_enqueue(vec![inc_cold]).unwrap();
        coordinator.wake_all();
        let (toks_cold, reused_cold, _, _) = drain_generation(s_cold);
        assert_eq!(toks_cold.len(), 4);
        assert_eq!(
            reused_cold, 0,
            "Wide-only single-rank prefix must NOT trigger a phantom Restore in Narrow mode"
        );
        let cold_launches = fabric.launches();
        assert!(
            cold_launches
                .iter()
                .all(|(_, _, kind, _, _)| *kind != GraphKind::Restore && *kind != GraphKind::Resume),
            "expected cold Init + narrow-prefill fallback without Restore/Resume: {cold_launches:?}"
        );

        // Now all 4 ranks cached `wide_only_prompt` in lockstep; the next Narrow request MUST hit unanimous Restore -> narrow-resume!
        fabric.clear_launches();
        let (inc_hit, s_hit) =
            make_dual_incoming(plain_prompt(wide_only_prompt, 4, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc_hit]).unwrap();
        coordinator.wake_all();
        let (toks_hit, reused_hit, _, _) = drain_generation(s_hit);
        assert_eq!(toks_hit.len(), 4);
        assert_eq!(reused_hit, 45);
        assert!(fabric.launches().iter().any(|(_, name, kind, is_narrow, _)| {
            *kind == GraphKind::Resume && *is_narrow && name.starts_with("narrow-")
        }));

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn dp4_ep4_dual_mode_narrow_prefix_consensus_retargets_greatest_common_ancestor() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) =
            spawn_dual_mode_cluster(config, manifest, frontend, fabric.clone(), Vec::new());

        // 1. Warm a shared 45-token system prompt in Narrow mode so all 4 ranks cache it.
        let shared_system: Vec<u32> = (0..45).map(|i| 80 + (i % 20)).collect();
        let (inc_sys, s_sys) =
            make_dual_incoming(plain_prompt(shared_system.clone(), 2, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc_sys]).unwrap();
        coordinator.wake_all();
        let (toks_sys, _, _, _) = drain_generation(s_sys);
        assert_eq!(toks_sys.len(), 2);
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        // 2. Burst 4 requests (> narrow_lanes = 2) into Wide mode where prompt 0 extends
        //    `shared_system` by 35 tokens (total 80). Only ONE rank caches the 80-token
        //    endpoint while all 4 ranks still retain the 45-token system-prompt ancestor.
        let mut extended_prompt = shared_system.clone();
        extended_prompt.extend((0..35).map(|i| 130 + (i % 25)));
        let mut batch = Vec::new();
        let mut streams = Vec::new();
        for idx in 0..4u32 {
            let prompt = if idx == 0 {
                extended_prompt.clone()
            } else {
                (0..40).map(|i| 40 + idx * 7 + (i % 15)).collect()
            };
            let (inc, stream) = make_dual_incoming(plain_prompt(prompt, 2, None), metrics.clone());
            batch.push(inc);
            streams.push(stream);
        }
        dual_ingress.try_enqueue(batch).unwrap();
        coordinator.wake_all();
        for s in streams {
            let (toks, _, _, _) = drain_generation(s);
            assert_eq!(toks.len(), 2);
        }
        for _ in 0..200 {
            if coordinator.mode() == ExecutionMode::Narrow {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        // 3. Replay `extended_prompt` in Narrow mode: 1 rank matches [45, 80] while 3 peers
        //    match [45]. Narrow consensus must retarget the deeper rank down to the greatest
        //    common resident prefix (45) and Restore in lockstep instead of discarding all 45
        //    tokens and running cold prefill from 0.
        fabric.clear_launches();
        let (inc_replay, s_replay) = make_dual_incoming(
            plain_prompt(extended_prompt.clone(), 2, None),
            metrics.clone(),
        );
        dual_ingress.try_enqueue(vec![inc_replay]).unwrap();
        coordinator.wake_all();
        let (toks_replay, reused_replay, _, _) = drain_generation(s_replay);
        assert_eq!(toks_replay.len(), 2);
        assert_eq!(
            reused_replay, 45,
            "Narrow admission must restore the shared 45-token ancestor instead of falling back cold"
        );
        assert!(
            fabric
                .launches()
                .iter()
                .any(|(_, _, kind, _, _)| *kind == GraphKind::Restore),
            "expected lockstep Restore on the shared 45-token ancestor"
        );

        // 4. Now all 4 ranks cached the full 80-token prompt; a subsequent Narrow replay hits 80.
        let (inc_full, s_full) =
            make_dual_incoming(plain_prompt(extended_prompt, 2, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc_full]).unwrap();
        coordinator.wake_all();
        let (toks_full, reused_full, _, _) = drain_generation(s_full);
        assert_eq!(toks_full.len(), 2);
        assert_eq!(reused_full, 80);

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    impl DualModeIngress {
        fn enqueue_distinct_burst(&self, items: Vec<Incoming>) {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            assert!(!inner.closed, "dual ingress unexpectedly closed");
            for item in items {
                inner.queued_items += 1;
                inner.queue.push_back(vec![item]);
            }
        }
    }

    #[test]
    fn dp4_ep4_dual_mode_narrow_entry_escalates_zero_copy_to_wide_warm_checkpoint_without_cold_miss() {
        let (mut config, manifest, frontend) = dual_catalog_fixture(2);
        config.limits.pages = 128;
        config.limits.snapshots = 32;
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) =
            spawn_dual_mode_cluster(config, manifest, frontend, fabric.clone(), Vec::new());

        // 1. Warm 8 distinct 128-token prompts (>= page_tokens = 64) in Wide mode (> narrow_lanes = 2)
        //    so every prompt's checkpoint resides on a single Wide rank with zero shared ancestor.
        let prompts: Vec<Vec<u32>> = (0..8u32)
            .map(|idx| (0..128u32).map(|i| 40 + ((idx * 17 + i) % 180)).collect())
            .collect();
        let mut warm_items = Vec::with_capacity(prompts.len());
        let mut warm_streams = Vec::with_capacity(prompts.len());
        for prompt in &prompts {
            let (inc, s) = make_dual_incoming(plain_prompt(prompt.clone(), 2, None), metrics.clone());
            warm_items.push(inc);
            warm_streams.push(s);
        }
        dual_ingress.enqueue_distinct_burst(warm_items);
        coordinator.wake_all();
        for s in warm_streams {
            let (toks, _, _, _) = drain_generation(s);
            assert_eq!(toks.len(), 2);
        }
        for _ in 0..200 {
            if coordinator.mode() == ExecutionMode::Narrow {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(
            coordinator.mode(),
            ExecutionMode::Narrow,
            "fleet must return to Narrow after Wide warmup drains"
        );

        // 2. Rung-start trickle burst: enqueue all 8 Wide-warmed prompts one-by-one while the
        //    fleet starts in Narrow mode. The very first arrival must escalate zero-copy to Wide
        //    onto its warm rank so ALL 8 requests reuse 128 tokens with zero cold misses and zero
        //    Narrow prefill launches.
        fabric.clear_launches();
        let prefill_before = metrics.snapshot(true).prefill_tokens;
        let reused_before = metrics.snapshot(true).reused_tokens;
        let mut burst_streams = Vec::with_capacity(prompts.len());
        for prompt in &prompts {
            let (inc, s) = make_dual_incoming(plain_prompt(prompt.clone(), 2, None), metrics.clone());
            dual_ingress.try_enqueue(vec![inc]).unwrap();
            coordinator.wake_all();
            burst_streams.push(s);
        }
        for (idx, s) in burst_streams.into_iter().enumerate() {
            let (toks, reused, _, _) = drain_generation(s);
            assert_eq!(toks.len(), 2);
            assert_eq!(
                reused, 128,
                "rung-start arrival {idx} must reuse its Wide-warmed 128-token checkpoint without cold miss"
            );
        }
        assert_eq!(
            metrics.snapshot(true).prefill_tokens,
            prefill_before,
            "expected zero computed prefill tokens across all 8 Wide-warmed rung-start arrivals"
        );
        assert_eq!(
            metrics.snapshot(true).reused_tokens - reused_before,
            8 * 128,
            "expected all 8 rung-start arrivals to account 128 reused tokens each"
        );
        assert!(
            fabric
                .launches()
                .iter()
                .all(|(_, _, kind, is_narrow, _)| !(*is_narrow && kind.is_prefill())),
            "no Narrow cold prefill launch should run when Wide-warmed checkpoints exist"
        );

        // 3. Drain back to Narrow, then send a single post-drain request whose `DpRouter`
        //    directory entry has been invalidated (poisoned to all 4 ranks). Ground-truth
        //    `agree_narrow_prefix` must still route directly to the rank holding the checkpoint
        //    and achieve a full 128-token hit.
        for _ in 0..200 {
            if coordinator.mode() == ExecutionMode::Narrow {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);
        router.record_replicated_prefix(&prompts[0]);
        fabric.clear_launches();
        let (inc_single, s_single) =
            make_dual_incoming(plain_prompt(prompts[0].clone(), 2, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc_single]).unwrap();
        coordinator.wake_all();
        let (toks_single, reused_single, _, _) = drain_generation(s_single);
        assert_eq!(toks_single.len(), 2);
        assert_eq!(
            reused_single, 128,
            "post-drain single arrival must escalate to the verified warm rank even with stale router hints"
        );
        for _ in 0..200 {
            if coordinator.mode() == ExecutionMode::Narrow {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn dp4_ep4_dual_mode_narrow_entry_escalates_on_deep_wide_history_above_shared_ancestor() {
        let (mut config, manifest, frontend) = dual_catalog_fixture(2);
        config.limits.pages = 128;
        config.limits.snapshots = 32;
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) =
            spawn_dual_mode_cluster(config, manifest, frontend, fabric.clone(), Vec::new());

        // 1. Warm a shared 64-token system prompt in Narrow mode across all 4 ranks.
        let shared_sys: Vec<u32> = (0..64u32).map(|i| 50 + (i % 40)).collect();
        let (inc_sys, s_sys) =
            make_dual_incoming(plain_prompt(shared_sys.clone(), 2, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc_sys]).unwrap();
        coordinator.wake_all();
        let (toks_sys, _, _, _) = drain_generation(s_sys);
        assert_eq!(toks_sys.len(), 2);
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        // 2. Burst into Wide mode with a 352-token prompt extending `shared_sys` by 288 tokens
        //    (>= prefill_chunk_size = 256), caching 352 on one Wide rank while 3 peers keep 64.
        let mut deep_prompt = shared_sys.clone();
        deep_prompt.extend((0..288u32).map(|i| 100 + (i % 90)));
        let mut batch = Vec::new();
        let mut streams = Vec::new();
        for idx in 0..4u32 {
            let prompt = if idx == 0 {
                deep_prompt.clone()
            } else {
                (0..40u32).map(|i| 40 + idx * 11 + (i % 15)).collect()
            };
            let (inc, s) = make_dual_incoming(plain_prompt(prompt, 2, None), metrics.clone());
            batch.push(inc);
            streams.push(s);
        }
        dual_ingress.enqueue_distinct_burst(batch);
        coordinator.wake_all();
        for s in streams {
            let (toks, _, _, _) = drain_generation(s);
            assert_eq!(toks.len(), 2);
        }
        for _ in 0..200 {
            if coordinator.mode() == ExecutionMode::Narrow {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        // 3. Replay `deep_prompt` after drain: missed = 352 - 64 = 288 >= 256 -> must escalate
        //    zero-copy to Wide and reuse all 352 tokens instead of truncating back to 64.
        let (inc_replay, s_replay) =
            make_dual_incoming(plain_prompt(deep_prompt, 2, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc_replay]).unwrap();
        coordinator.wake_all();
        let (toks_replay, reused_replay, _, _) = drain_generation(s_replay);
        assert_eq!(toks_replay.len(), 2);
        assert_eq!(
            reused_replay, 352,
            "deep Wide-warmed multi-turn checkpoint (>= prefill_chunk_size beyond shared ancestor) must escalate and reuse full 352 tokens"
        );

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn dp4_ep4_dual_mode_mixed_cold_and_warm_narrow_batch_escalates_cleanly_preserving_both() {
        let (mut config, manifest, frontend) = dual_catalog_fixture(2);
        config.limits.pages = 128;
        config.limits.snapshots = 32;
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) =
            spawn_dual_mode_cluster(config, manifest, frontend, fabric, Vec::new());

        // 1. Warm one 128-token prompt on a single Wide rank, then drain back to Narrow.
        let warm_prompt: Vec<u32> = (0..128u32).map(|i| 60 + (i % 100)).collect();
        let mut batch = Vec::new();
        let mut streams = Vec::new();
        for idx in 0..4u32 {
            let prompt = if idx == 0 {
                warm_prompt.clone()
            } else {
                (0..40u32).map(|i| 150 + idx * 9 + (i % 20)).collect()
            };
            let (inc, s) = make_dual_incoming(plain_prompt(prompt, 2, None), metrics.clone());
            batch.push(inc);
            streams.push(s);
        }
        dual_ingress.enqueue_distinct_burst(batch);
        coordinator.wake_all();
        for s in streams {
            let (toks, _, _, _) = drain_generation(s);
            assert_eq!(toks.len(), 2);
        }
        for _ in 0..200 {
            if coordinator.mode() == ExecutionMode::Narrow {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        // 2. Submit a 2-item Narrow batch `[cold_prompt, warm_prompt]` (<= narrow_lanes = 2):
        //    item 0 commits in Narrow (`common = 0, deepest = 0`), then item 1 triggers Wide
        //    escalation mid-batch. Both must complete with zero deadlock; item 1 hits 128 tokens.
        let cold_prompt: Vec<u32> = (0..96u32).map(|i| 200 + (i % 45)).collect();
        let (inc_cold, s_cold) =
            make_dual_incoming(plain_prompt(cold_prompt, 4, None), metrics.clone());
        let (inc_warm, s_warm) =
            make_dual_incoming(plain_prompt(warm_prompt, 4, None), metrics.clone());
        dual_ingress.enqueue_distinct_burst(vec![inc_cold, inc_warm]);
        coordinator.wake_all();

        let (toks_cold, reused_cold, _, _) = drain_generation(s_cold);
        let (toks_warm, reused_warm, _, _) = drain_generation(s_warm);
        assert_eq!(toks_cold.len(), 4);
        assert_eq!(reused_cold, 0);
        assert_eq!(toks_warm.len(), 4);
        assert_eq!(
            reused_warm, 128,
            "second item in mixed Narrow batch must escalate to Wide and reuse its 128-token checkpoint"
        );

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn dp4_ep4_dual_mode_transition_to_wide_recovers_sub_threshold_local_prefix_hit() {
        let (mut config, manifest, frontend) = dual_catalog_fixture(2);
        config.limits.pages = 64;
        config.limits.snapshots = 16;
        let stop = AtomicBool::new(false);
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let (_tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
        let (scheduler, dual_catalog_state) =
            configure_dual_rank_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
        let mut worker = new_dp_ep_worker(&config, &frontend, &stop, &metrics, scheduler, rx, 16);
        worker.inputs = Some(crate::model::Inputs::new(&config, &manifest).unwrap());
        worker.dual_catalog = dual_catalog_state;

        let shared_sys: Vec<u32> = (0..45u32).map(|i| 80 + (i % 20)).collect();
        let mut extended = shared_sys.clone();
        extended.extend((0..35u32).map(|i| 130 + (i % 25)));

        // Publish both a 45-token ancestor checkpoint and an 80-token local Wide checkpoint on this rank.
        let mut publish_prompt = |tokens: &[u32]| {
            let (inc_pub, _s_pub) =
                make_dual_incoming(plain_prompt(tokens.to_vec(), 2, None), metrics.clone());
            let spec = inc_pub.spec(!config.speculative_widths.is_empty());
            let plan = worker
                .scheduler
                .plan_admission_with_core_parameters(&spec, &inc_pub.prompt.core_parameters)
                .unwrap();
            let adm = worker
                .scheduler
                .admit_planned_with_checkpoint_accounting(spec, plan, None, None)
                .unwrap();
            let h = adm.handle;
            let mut fence = crate::cache::Fence(worker.scheduler.completed().0 + 1);
            loop {
                let maybe_plan = worker.scheduler.plan_rank_local().or_else(|| {
                    let summary = worker.scheduler.dp_ep_ready_summary();
                    if summary.ready_prefill_lanes > 0 {
                        worker
                            .scheduler
                            .plan_single_prefill(GraphKind::TerminalPrefill, 256)
                            .or_else(|| worker.scheduler.plan_single_prefill(GraphKind::Prefill, 256))
                    } else {
                        None
                    }
                });
                let Some(plan) = maybe_plan else {
                    worker.scheduler.cancel(h).unwrap();
                    break;
                };
                let (live_consumed, live_generated) = {
                    let live = worker.scheduler.request(h).unwrap();
                    (live.consumed_tokens, live.generated_tokens)
                };
                let lane_tokens = plan.lanes.iter().map(|l| l.tokens as u64).sum::<u64>();
                worker.scheduler.commit(&plan, fence).unwrap();
                let mut records = vec![
                    crate::execution::CompletionRecord::default();
                    config.limits.request_capacity()
                ];
                let (consumed, generated, token_id, status) = match plan.kind {
                    GraphKind::TerminalPrefill => (
                        live_consumed + lane_tokens,
                        live_generated + 1,
                        66,
                        2,
                    ),
                    GraphKind::Prefill => (live_consumed + lane_tokens, live_generated, -1, 1),
                    _ => (live_consumed, live_generated, -1, 1),
                };
                records[h.slot as usize] = crate::execution::CompletionRecord {
                    generation: h.generation as i64,
                    submission_sequence: fence.0 as i64,
                    consumed_tokens: consumed as i64,
                    generated_tokens: generated as i64,
                    token_id,
                    status,
                    ..Default::default()
                };
                worker
                    .scheduler
                    .complete(fence, &records, crate::execution::ExecutionTiming::default())
                    .unwrap();
                fence = crate::cache::Fence(fence.0 + 1);
            }
        };
        publish_prompt(&shared_sys);
        publish_prompt(&extended);

        // Admit `extended` in Narrow retargeted down to the 45-token shared ancestor (simulating
        // a sub-threshold Narrow admission where missed = 35 < page_tokens = 64), including a
        // reasoning_cut to verify cut state is preserved across Parked recovery.
        let mut prompt = plain_prompt(extended.clone(), 4, None);
        prompt.reasoning_cut = Some(dual_budget_cut(vec![200], 8));
        let (inc, _stream) = make_dual_incoming(prompt, metrics.clone());
        // Retarget directly via scheduler to 45 and place into active slot 0 as an owned Narrow slot.
        let spec = inc.spec(!config.speculative_widths.is_empty());
        let mut plan = worker
            .scheduler
            .plan_admission_with_core_parameters(&spec, &inc.prompt.core_parameters)
            .unwrap();
        assert_eq!(plan.resident_tokens(), 80);
        worker
            .scheduler
            .retarget_admission_plan_prefix(&mut plan, 45)
            .unwrap();
        let adm = worker
            .scheduler
            .admit_planned_with_checkpoint_accounting(spec, plan, None, None)
            .unwrap();
        assert_eq!(worker.scheduler.request(adm.handle).unwrap().consumed_tokens, 45);
        let slot = adm.handle.slot as usize;
        metrics.admitted.fetch_add(1, Ordering::Relaxed);
        let mut inc = inc;
        let reasoning = inc.prompt.reasoning_cut.as_mut().map(|cut| {
            crate::server::output::Decoder::new(
                &frontend,
                &config.eos_token_ids,
                cut.output.take(),
            )
        });
        assert!(reasoning.is_some());
        worker.active[slot] = Some(crate::server::runtime::Active {
            request: adm.handle,
            stops: crate::server::stops::TokenStops::new(vec![], config.contract.vocabulary).unwrap(),
            text_stops: None,
            incoming: inc,
            last_token: None,
            next_image: 0,
            selected_images: Vec::new(),
            prepared_image: None,
            carried: crate::server::runtime::Carried::default(),
            checkpoint_accounting: worker.scheduler.request(adm.handle).unwrap().checkpoint_accounting(),
            held_logprobs: VecDeque::new(),
            reasoning,
            pending_grammar_park: None,
        });
        let admitted_before = metrics.admitted.load(Ordering::Relaxed);

        // TransitionToWide recovery via `drop_shadow_replica_slots` must cancel the 45-token
        // Narrow handle and park the owned request so Wide admission immediately restores 80.
        worker.drop_shadow_replica_slots().unwrap();
        assert_eq!(worker.active_count(), 0);
        assert_eq!(worker.parked.len(), 1);
        assert!(worker.parked[0].0.readmitted);
        assert!(worker.parked[0].1.reasoning.is_some());
        assert!(worker.parked[0].1.carried.reused_prompt_tokens.is_none());

        sync_scheduler_mode(&mut worker, ExecutionMode::Wide).unwrap();
        let flow = worker.admit().unwrap();
        assert!(matches!(flow, std::ops::ControlFlow::Continue(true)));
        assert_eq!(worker.active_count(), 1);
        let recovered = worker.active.iter().flatten().next().unwrap();
        let live = worker.scheduler.request(recovered.request).unwrap();
        assert_eq!(
            live.consumed_tokens, 80,
            "Wide re-admission after drop_shadow_replica_slots must restore the deeper 80-token local checkpoint"
        );
        assert_eq!(
            metrics.admitted.load(Ordering::Relaxed),
            admitted_before,
            "Wide local prefix recovery must not double-count admitted requests"
        );
        assert!(recovered.reasoning.is_some());
    }

    #[test]
    fn dp4_ep4_dual_mode_escalated_narrow_burst_does_not_poison_wide_router_affinity() {
        let (mut config, manifest, frontend) = dual_catalog_fixture(2);
        config.limits.pages = 128;
        config.limits.snapshots = 32;
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) =
            spawn_dual_mode_cluster(config, manifest, frontend, fabric, Vec::new());

        // 1. Warm 4 distinct 128-token conversations in Wide mode (as separate HTTP requests so
        //    DpRouter records each prompt on its Wide rank), then drain back to Narrow.
        let prompts: Vec<Vec<u32>> = (0..4u32)
            .map(|idx| (0..128u32).map(|i| 40 + idx * 45 + (i % 40)).collect())
            .collect();
        let mut warm_items = Vec::new();
        let mut warm_streams = Vec::new();
        for p in &prompts {
            let (inc, s) = make_dual_incoming(plain_prompt(p.clone(), 2, None), metrics.clone());
            warm_items.push(inc);
            warm_streams.push(s);
        }
        dual_ingress.enqueue_distinct_burst(warm_items);
        coordinator.wake_all();
        for s in warm_streams {
            let (toks, _, _, _) = drain_generation(s);
            assert_eq!(toks.len(), 2);
        }
        for _ in 0..200 {
            if coordinator.mode() == ExecutionMode::Narrow {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        // 2. Re-enter via Narrow with prompts[0] (triggers Wide escalation), then immediately
        //    send Turn-2 continuations for all 4 conversations while in Wide mode. Because
        //    tentative Narrow routing did not call `record_all_ranks`, all 4 Turn-2 continuations
        //    must stick to their original Wide ranks and reuse >= 128 tokens.
        let (inc0, s0) = make_dual_incoming(plain_prompt(prompts[0].clone(), 2, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc0]).unwrap();
        coordinator.wake_all();
        let (t0, r0, _, _) = drain_generation(s0);
        assert_eq!(t0.len(), 2);
        assert_eq!(r0, 128);

        let mut t2_items = Vec::new();
        let mut t2_streams = Vec::new();
        for (idx, base) in prompts.iter().enumerate() {
            let mut turn2 = base.clone();
            turn2.extend((0..32u32).map(|i| 190 + (idx as u32) * 10 + (i % 9)));
            let (inc, s) = make_dual_incoming(plain_prompt(turn2, 2, None), metrics.clone());
            t2_items.push(inc);
            t2_streams.push(s);
        }
        dual_ingress.enqueue_distinct_burst(t2_items);
        coordinator.wake_all();
        for (idx, s) in t2_streams.into_iter().enumerate() {
            let (toks, reused, _, _) = drain_generation(s);
            assert_eq!(toks.len(), 2);
            assert!(
                reused >= 128,
                "Turn-2 continuation {idx} lost Wide prefix affinity (reused={reused}, expected >= 128)"
            );
        }

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn dp4_ep4_dual_mode_midflight_zero_copy_narrow_to_wide_burst_and_wide_to_narrow_reentry() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) = spawn_dual_mode_cluster(
            config,
            manifest,
            frontend,
            fabric.clone(),
            Vec::new(),
        );

        // Start a longer request in Narrow mode and wait until it has emitted its first token in Narrow.
        let (inc_long, mut stream_long) =
            make_dual_incoming(plain_prompt(vec![65, 66, 67, 68], 40, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc_long]).unwrap();
        coordinator.wake_all();
        let first_tok = stream_long.first_token.take().unwrap().blocking_recv().unwrap();
        assert!(first_tok.is_ok());
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        // Burst 5 concurrent requests mid-flight (1 + 5 = 6 > narrow_lanes = 2) -> zero-copy Narrow -> Wide handoff.
        let mut burst_in = Vec::new();
        let mut burst_streams = Vec::new();
        for i in 0..5u32 {
            let prompt: Vec<u32> = (0..16).map(|k| 70 + i * 5 + (k % 10)).collect();
            let (inc, s) = make_dual_incoming(plain_prompt(prompt, 12, None), metrics.clone());
            burst_in.push(inc);
            burst_streams.push(s);
        }
        dual_ingress.try_enqueue(burst_in).unwrap();
        coordinator.wake_all();

        // Both the pre-existing Narrow request (continued zero-copy in Wide) and all 5 burst requests complete cleanly.
        let (long_toks, _, _, _) = drain_generation(stream_long);
        assert_eq!(long_toks.len(), 40);
        for s in burst_streams {
            let (toks, _, _, _) = drain_generation(s);
            assert_eq!(toks.len(), 12);
        }
        let saw_wide_compute = fabric.launches().iter().any(|(_, _, kind, is_narrow, _)| {
            !*is_narrow && matches!(kind, GraphKind::Speculative | GraphKind::Prefill | GraphKind::TerminalPrefill)
        });
        assert!(saw_wide_compute, "expected wide compute graphs during burst");

        // After draining to 0 active requests, fleet re-enters Narrow mode cleanly.
        for _ in 0..200 {
            if coordinator.mode() == ExecutionMode::Narrow {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        // Post-drain C1 request runs strictly on narrow-* compute graphs.
        fabric.clear_launches();
        let (inc_post, stream_post) =
            make_dual_incoming(plain_prompt(vec![90, 91, 92, 93], 8, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc_post]).unwrap();
        coordinator.wake_all();
        let (post_toks, _, _, _) = drain_generation(stream_post);
        assert_eq!(post_toks.len(), 8);
        assert!(
            fabric.launches().iter().all(|(_, _, kind, is_narrow, _)| {
                *is_narrow
                    || matches!(
                        kind,
                        GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot | GraphKind::Vision
                    )
            }),
            "post-reentry C1 request must run strictly on narrow-* compute graphs"
        );

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn dp4_ep4_dual_mode_narrow_midflight_cancel_keeps_sibling_alive_without_deadlock() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) = spawn_dual_mode_cluster(
            config,
            manifest,
            frontend,
            fabric,
            Vec::new(),
        );

        let (inc0, mut s0) =
            make_dual_incoming(plain_prompt(vec![65, 66, 67, 68], 48, None), metrics.clone());
        let (inc1, s1) =
            make_dual_incoming(plain_prompt(vec![75, 76, 77, 78], 16, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc0, inc1]).unwrap();
        coordinator.wake_all();

        let _ = s0.first_token.take().unwrap().blocking_recv().unwrap();
        s0.cancel();
        let (_, _, _, term0) = drain_generation(s0);
        assert!(matches!(
            term0,
            crate::output::Termination::Cancelled | crate::output::Termination::OutputLimit
        ));

        let (toks1, _, _, _) = drain_generation(s1);
        assert_eq!(toks1.len(), 16);
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn dp4_ep4_dual_mode_narrow_peer_device_error_unwinds_all_ranks_without_deadlock() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024).with_failure(2, 1));
        let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) = spawn_dual_mode_cluster(
            config,
            manifest,
            frontend,
            fabric,
            Vec::new(),
        );

        let (inc, mut stream) =
            make_dual_incoming(plain_prompt(vec![65, 66, 67, 68], 16, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc]).unwrap();
        coordinator.wake_all();

        let mut saw_error = false;
        while let Some(ev) = stream.events.blocking_recv() {
            if matches!(ev, GenerationEvent::Error(_)) {
                saw_error = true;
                break;
            }
        }
        assert!(saw_error, "expected peer device error to fail Narrow request");
        assert!(coordinator.is_aborted().is_some());

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        let mut err_count = 0usize;
        for h in threads {
            if h.join().unwrap().is_err() {
                err_count += 1;
            }
        }
        assert!(err_count >= 1);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    fn dual_budget_cut(close: Vec<u32>, after: u32) -> super::super::ReasoningCut {
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.reasoning = Some(crate::model::contract::ReasoningParser {
            kind: crate::model::contract::ReasoningParserKind::ThinkTags,
            open: "<think>".into(),
            close: "</think>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        });
        let close_tok = close[0];
        super::super::ReasoningCut {
            close,
            after,
            output: Some(crate::output::OutputConfig {
                syntax,
                content: crate::output::tagged::OutputConfig {
                    structured: false,
                    start: crate::output::tagged::OutputStart::Reasoning,
                    tools: vec![],
                },
                control_tokens: vec![(close_tok, "</think>".into())],
            }),
        }
    }

    fn spawn_dual_mode_runtime(
        config: Arc<ModelConfig>,
        manifest: ExecutionManifest,
        frontend: Arc<Frontend>,
        fabric: Arc<MockEpFabric>,
        queue_capacity: usize,
    ) -> (
        ModelRuntime,
        Arc<DpEpCoordinator>,
        Arc<DpRouter>,
        Arc<DualModeIngress>,
        usize,
    ) {
        let world_size = 4usize;
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(world_size, config.limits.max_active));
        let fleet_slots = config.limits.max_active * world_size;
        let total_permits = queue_capacity + fleet_slots;
        let dual_ingress = Arc::new(DualModeIngress::new(router.clone(), world_size, total_permits));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * world_size as u32,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), world_size));
        let stop = Arc::new(AtomicBool::new(false));
        let healthy = Arc::new(AtomicBool::new(true));
        let finished = Arc::new((Mutex::new(false), Condvar::new()));
        let finished_ranks = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let capacity = Arc::new(tokio::sync::Semaphore::new(total_permits));
        let mut senders = Vec::with_capacity(world_size);
        let mut threads = Vec::with_capacity(world_size);
        for rank in 0..world_size {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(queue_capacity.max(1));
            senders.push(tx);
            let r_cfg = config.clone();
            let r_fe = frontend.clone();
            let r_stop = stop.clone();
            let r_health = healthy.clone();
            let r_metrics = metrics.clone();
            let r_fleet = fleet_metrics.clone();
            let r_coord = coordinator.clone();
            let r_dual = dual_ingress.clone();
            let r_manifest = manifest.clone();
            let r_fabric = fabric.clone();
            let r_finished = finished.clone();
            let r_finished_ranks = finished_ranks.clone();
            threads.push(thread::spawn(move || {
                let (scheduler, dual_catalog_state) =
                    configure_dual_rank_scheduler(&r_cfg, &r_manifest, PolicyConfig::default())
                        .unwrap();
                let inputs = crate::model::Inputs::new(&r_cfg, &r_manifest).unwrap();
                let mut worker = new_dp_ep_worker(
                    &r_cfg,
                    &r_fe,
                    &r_stop,
                    &r_metrics,
                    scheduler,
                    rx,
                    queue_capacity.max(1),
                );
                worker.inputs = Some(inputs);
                worker.dual_catalog = dual_catalog_state;
                r_fleet.update_worker(rank, &worker, r_coord.mode() == ExecutionMode::Narrow);
                let mut backend =
                    MockRankBackend::new(rank, r_manifest, &r_cfg, r_fabric, Vec::new());
                let result = run_dp_ep_rank_with_ingress(
                    rank,
                    &mut worker,
                    &mut backend,
                    &r_coord,
                    &r_fleet,
                    Some(&r_dual),
                );
                let error = match result {
                    Ok(()) => None,
                    Err(err) => {
                        r_coord.abort(err.clone());
                        Some(err)
                    }
                };
                let final_error = error.clone().unwrap_or_else(|| {
                    Error::execution(ExecutionError::Closed, "DP-EP model runtime stopped")
                });
                r_dual.close_and_fail_all(&final_error);
                worker.fail_all(&final_error);
                r_health.store(false, Ordering::Release);
                if r_finished_ranks.fetch_add(1, Ordering::AcqRel) + 1 == world_size {
                    *r_finished.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
                    r_finished.1.notify_all();
                }
                Shutdown {
                    drained: error.is_none(),
                    error,
                }
            }));
        }
        let runtime = ModelRuntime {
            ingress: RuntimeIngress::DpEp {
                senders,
                router: router.clone(),
                coordinator: coordinator.clone(),
                dual_ingress: Some(dual_ingress.clone()),
            },
            stop,
            healthy,
            config,
            event_capacity: 256,
            input_store: None,
            admin_tx: disabled_dp_ep_admin_tx(),
            sleep_controller: Arc::new(Mutex::new(None)),
            sleep_state: Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
            sleep_transitioning: Arc::new(AtomicBool::new(false)),
            capacity,
            threads: Mutex::new(threads),
            shutdown: Mutex::new(None),
            finished,
            metrics,
        };
        (runtime, coordinator, router, dual_ingress, total_permits)
    }

    #[test]
    fn dual_ingress_rejects_enqueue_after_fail_all() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let dual = DualModeIngress::new(router, 4, 2);
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        // Bounded capacity: 1 item fits, a 2-item group overflowing max_queue=2 is rejected
        // atomically without partial enqueue, and a 2nd single item fits.
        let (inc_a, mut stream_a) =
            make_dual_incoming(plain_prompt(vec![65, 66], 4, None), metrics.clone());
        dual.try_enqueue(vec![inc_a]).unwrap();
        let (inc_over1, _s_over1) =
            make_dual_incoming(plain_prompt(vec![67, 68], 4, None), metrics.clone());
        let (inc_over2, _s_over2) =
            make_dual_incoming(plain_prompt(vec![69, 70], 4, None), metrics.clone());
        let cap_err = dual.try_enqueue(vec![inc_over1, inc_over2]).unwrap_err();
        assert!(matches!(cap_err, Error::Admission(crate::AdmissionError::Capacity(_))), "got {cap_err:?}");
        assert_eq!(dual.inner.lock().unwrap().queued_items, 1);

        // close_and_fail_all fails buffered requests and permanently rejects later enqueues.
        dual.close_and_fail_all(&Error::execution(ExecutionError::Closed, "stopped"));
        assert!(matches!(
            stream_a.events.try_recv(),
            Ok(GenerationEvent::Error(_))
        ));
        let (inc_late, mut stream_late) =
            make_dual_incoming(plain_prompt(vec![65, 66, 67], 4, None), metrics);
        let closed_err = dual.try_enqueue(vec![inc_late]).unwrap_err();
        assert!(matches!(closed_err, Error::Admission(crate::AdmissionError::Unavailable(_))), "got {closed_err:?}");
        let inner = dual.inner.lock().unwrap();
        assert_eq!(inner.queue.len(), 0);
        assert_eq!(inner.queued_items, 0);
        drop(inner);
        assert!(matches!(
            stream_late.events.try_recv(),
            Err(tokio::sync::mpsc::error::TryRecvError::Disconnected)
        ));

        // ModelRuntime::generate_many returns Unavailable post-close without leaking permits.
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (runtime, _coord, _router, rt_dual, total_permits) = spawn_dual_mode_runtime(
            Arc::new(config),
            manifest,
            Arc::new(frontend),
            fabric,
            4,
        );
        rt_dual.close_and_fail_all(&Error::execution(ExecutionError::Closed, "rank exited"));
        let err = runtime
            .generate_many(vec![plain_prompt(vec![65, 66, 67], 4, None)])
            .err()
            .expect("generate_many after close_and_fail_all must fail");
        assert!(matches!(err, Error::Admission(crate::AdmissionError::Unavailable(_))), "got {err:?}");
        assert_eq!(runtime.capacity.available_permits(), total_permits);
        let _ = runtime.close();
    }

    #[test]
    fn narrow_capacity_deferral_and_asymmetric_reject() {
        let (mut config, manifest, frontend) = dual_catalog_fixture(2);
        config.limits.pages = 3; // page_tokens=64 -> each 70-token prompt needs 2 pages.
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) =
            spawn_dual_mode_cluster(
                config.clone(),
                manifest,
                frontend,
                fabric,
                Vec::new(),
            );
        let p1 = plain_prompt(vec![65; 70], 4, None);
        let p2 = plain_prompt(vec![66; 70], 4, None);
        let (inc1, s1) = make_dual_incoming(p1, metrics.clone());
        let (inc2, mut s2) = make_dual_incoming(p2, metrics.clone());
        dual_ingress.try_enqueue(vec![inc1, inc2]).unwrap();
        coordinator.wake_all();
        let (t1, _, _, _) = drain_generation(s1);
        assert_eq!(t1.len(), 4);

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut t2 = Vec::new();
        let mut finished2 = false;
        while std::time::Instant::now() < deadline {
            match s2.events.try_recv() {
                Ok(GenerationEvent::Token(t)) => t2.push(t),
                Ok(GenerationEvent::Finished { .. }) => {
                    finished2 = true;
                    break;
                }
                Ok(GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e)) => {
                    panic!("unexpected req2 error: {e}");
                }
                Ok(_) => {}
                Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => break,
            }
        }
        assert!(
            finished2 && t2.len() == 4,
            "KV-capacity-deferred Narrow request hung in worker.pending (finished={finished2}, tokens={})",
            t2.len()
        );

        // An oversized request exceeding the entire idle pool (3 * 64 = 192 tokens) must be
        // rejected with AdmissionRejected rather than deferring forever when idle.
        let (inc_big, mut s_big) =
            make_dual_incoming(plain_prompt(vec![67; 210], 4, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc_big]).unwrap();
        coordinator.wake_all();
        let ev = s_big.events.blocking_recv();
        assert!(
            matches!(ev, Some(GenerationEvent::AdmissionRejected(_))),
            "oversized idle Narrow request must be rejected, got {ev:?}"
        );

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn narrow_parked_capacity_exhaustion_is_bounded() {
        let (mut config, manifest, frontend) = dual_catalog_fixture(2);
        config.limits.pages = 4; // 4 * 64 = 256 tokens per rank.
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) =
            spawn_dual_mode_cluster(
                config.clone(),
                manifest,
                frontend,
                fabric,
                Vec::new(),
            );
        // p1 holds 3 pages (130..142 tokens). p2 initially fits in 1 page (58 + 2 = 60 <= 64),
        // then its reasoning_cut appends 10 close tokens (70 > 64 -> needs 2 pages), so p2
        // parks under capacity exhaustion while p1 is still active. Bounded pass-once retry
        // must let p1 finish instead of spinning infinitely on worker.parked, then resume p2.
        let p1 = plain_prompt(vec![65; 130], 12, None);
        let mut p2 = plain_prompt(vec![66; 58], 2, None);
        p2.reasoning_cut = Some(dual_budget_cut(vec![126; 10], 4));
        let (inc1, s1) = make_dual_incoming(p1, metrics.clone());
        let (inc2, s2) = make_dual_incoming(p2, metrics.clone());
        dual_ingress.try_enqueue(vec![inc1, inc2]).unwrap();
        coordinator.wake_all();
        let (t1, _, _, _) = drain_generation(s1);
        let (t2, _, _, _) = drain_generation(s2);
        assert_eq!(t1.len(), 12);
        assert!(t2.len() >= 2, "parked reasoning_cut request must complete: {t2:?}");
        assert_eq!(
            metrics.snapshot(true).reasoning_budget_cuts,
            1,
            "reasoning_budget_cuts must be counted once across all 4 Narrow ranks"
        );
        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn narrow_asymmetric_peer_rejection_notifies_owner() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coord = Arc::new(DpEpCoordinator::new(catalog));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let (owner_inc, mut owner_stream) =
            make_dual_incoming(plain_prompt(vec![65; 12], 4, None), metrics.clone());
        let mut peer_incs: Vec<Incoming> = (1..4)
            .map(|r| {
                let mut rep = owner_inc.clone_shadow_replica();
                if r == 1 {
                    // Trigger AdmissionError::Invalid only on shadow rank 1 (max_top_logprobs == 0).
                    rep.prompt.logprobs = true;
                }
                rep
            })
            .collect();
        let mut all_incs = Vec::with_capacity(4);
        all_incs.push(owner_inc);
        all_incs.append(&mut peer_incs);
        let mut handles = Vec::new();
        for (rank, inc) in all_incs.into_iter().enumerate() {
            let cfg = config.clone();
            let fe = frontend.clone();
            let mf = manifest.clone();
            let m = metrics.clone();
            let c = coord.clone();
            handles.push(thread::spawn(move || {
                let stop = AtomicBool::new(false);
                let (_tx, rx) = mpsc::sync_channel(8);
                let (sched, dual_cat) =
                    configure_dual_rank_scheduler(&cfg, &mf, PolicyConfig::default()).unwrap();
                let mut worker = new_dp_ep_worker(&cfg, &fe, &stop, &m, sched, rx, 8);
                worker.dual_catalog = dual_cat;
                worker.admit_narrow_item(rank, inc, None, &c).unwrap()
            }));
        }
        for h in handles {
            assert_eq!(h.join().unwrap(), NarrowAdmitOutcome::Rejected);
        }
        assert!(
            matches!(
                owner_stream.events.try_recv(),
                Ok(GenerationEvent::AdmissionRejected(_))
            ),
            "owner must receive AdmissionRejected when a shadow rank rejects admission"
        );
    }

    #[test]
    fn dual_mode_escalates_image_conditioned_prompt_to_wide() {
        use crate::frontend::images::{
            ImageDescription, ImageEncoding, ImageGeometry, ImageInput, ImageLimits,
            ImageProcessor, ImageSettings, PreparedImageInput,
        };
        let (config, _, _) = dual_catalog_fixture(2);
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let dual = DualModeIngress::new(router, 4, 8);
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let mut prompt = plain_prompt(vec![65; 24], 4, None);
        let processor = Arc::new(
            ImageProcessor::load(ImageSettings::Moonvit {}, ImageLimits::default()).unwrap(),
        );
        prompt.conditioned_inputs.push(PreparedImageInput::new(
            ImageInput {
                description: ImageDescription {
                    identity: [1; 32],
                    width: 112,
                    height: 112,
                    geometry: ImageGeometry {
                        height: 112,
                        width: 112,
                        grid_thw: [1, 8, 8],
                        patches: 64,
                        tokens: 16,
                    },
                },
                source: processor.encoded_source(ImageEncoding::Png, Arc::from(&b"png"[..]), None),
            },
            4..20,
            0..16,
            processor,
        ));
        let (inc, _stream) = make_dual_incoming(prompt, metrics.clone());
        dual.try_enqueue(vec![inc]).unwrap();
        assert!(
            !dual.can_reenter_narrow(2),
            "Wide must not re-enter Narrow while an image-conditioned prompt is queued"
        );
        let decision = dual.decide_narrow_leader(
            2,
            NarrowSurvivingCounts::default(),
            NarrowCancelMasks::default(),
            None,
            false,
            NarrowStep::Idle,
        );
        assert!(
            matches!(decision, NarrowCycleDecision::TransitionToWide { .. }),
            "image-conditioned prompt must escalate to Wide instead of stalling in Narrow: {decision:?}"
        );
        // Multi-item groups drained to Wide stay co-located on a single owner rank.
        let (g0, _sg0) = make_dual_incoming(plain_prompt(vec![70; 12], 4, None), metrics.clone());
        let (g1, _sg1) = make_dual_incoming(plain_prompt(vec![70; 12], 4, None), metrics);
        dual.try_enqueue(vec![g0, g1]).unwrap();
        {
            let mut inner = dual.inner.lock().unwrap();
            for q in &mut inner.wide_queues {
                q.clear();
            }
            dual.route_queue_to_wide(&mut inner);
            let non_empty: Vec<usize> = inner
                .wide_queues
                .iter()
                .map(VecDeque::len)
                .filter(|&n| n > 0)
                .collect();
            assert_eq!(non_empty, vec![2], "multi-item group must route to one rank");
        }
    }

    #[test]
    fn dp4_ep4_dual_mode_narrow_escalates_heavy_distinct_cold_prefill_but_keeps_shared_and_warm_narrow() {
        let (mut config, manifest, frontend) = dual_catalog_fixture(4);
        // Ensure 4 concurrent 1,800-token prompts fit comfortably in both Narrow and Wide KV pools
        // (page_tokens = 64 -> 4 * 29 = 116 pages; keep headroom for snapshots and warm prefixes).
        config.limits.max_sequence_tokens = 2048;
        config.limits.pages = 512;
        config.limits.snapshots = 32;
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, _router, dual_ingress, metrics, stop, _senders, threads) =
            spawn_dual_mode_cluster(
                config.clone(),
                manifest,
                frontend,
                fabric.clone(),
                vec![256],
            );
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        let is_wide_compute =
            |(_, _, kind, is_narrow, _): &(usize, String, GraphKind, bool, usize)| {
                !*is_narrow
                    && !matches!(
                        kind,
                        GraphKind::Init
                            | GraphKind::Restore
                            | GraphKind::Snapshot
                            | GraphKind::Vision
                    )
            };
        let is_narrow_prefill =
            |(_, _, kind, is_narrow, _): &(usize, String, GraphKind, bool, usize)| {
                *is_narrow && kind.is_prefill()
            };

        // Wait until cluster drains back to idle in Narrow mode.
        let wait_narrow = |coord: &DpEpCoordinator| {
            for _ in 0..200 {
                if coord.mode() == ExecutionMode::Narrow {
                    return;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            assert_eq!(coord.mode(), ExecutionMode::Narrow);
        };

        // 1. Identical-prefix cold stampede (4 x 1,800 tokens sharing the same first 1,300 tokens,
        //    <= narrow_lanes = 4): even as the leading request prefills multiple 256-token chunks,
        //    hashing from stable `live.reused_prompt_tokens()` (0) keeps all 4 deduplicated to 1
        //    owner so the shared prefix warms once in Narrow lockstep without falsely escalating.
        let shared_head: Vec<u32> = (0..1_300).map(|i| 1_000 + (i % 199)).collect();
        let mut stampede_streams = Vec::new();
        for i in 0..4u32 {
            let mut prompt = shared_head.clone();
            prompt.extend((0..500).map(|j| 2_000 + i * 500 + j));
            let (inc, stream) = make_dual_incoming(plain_prompt(prompt, 4, None), metrics.clone());
            dual_ingress.try_enqueue(vec![inc]).unwrap();
            stampede_streams.push(stream);
        }
        coordinator.wake_all();
        for stream in stampede_streams {
            let (toks, _, _, _) = drain_generation(stream);
            assert!(!toks.is_empty());
        }
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);
        let launches_after_stampede = fabric.launches();
        assert!(
            !launches_after_stampede.iter().any(is_wide_compute),
            "identical-prefix cold stampede must stay Narrow, saw wide compute: {:?}",
            launches_after_stampede
                .iter()
                .filter(|row| is_wide_compute(row))
                .collect::<Vec<_>>()
        );

        // 2. Warm cached multi-owner burst (4 distinct 768-token prompts warmed one-by-one in
        //    Narrow, followed by 4 concurrent follow-ups adding only 16 uncached tokens each):
        //    parallelizable uncached work = 3 * 16 = 48 << 5,120 (5 * 4 * 256) -> stays Narrow.
        let warm_bases: Vec<Vec<u32>> = (0..4u32)
            .map(|i| (0..768).map(|j| 10_000 + i * 1_000 + j).collect())
            .collect();
        for base in &warm_bases {
            let (inc, stream) =
                make_dual_incoming(plain_prompt(base.clone(), 2, None), metrics.clone());
            dual_ingress.try_enqueue(vec![inc]).unwrap();
            coordinator.wake_all();
            let (toks, _, _, _) = drain_generation(stream);
            assert!(!toks.is_empty());
        }
        wait_narrow(&coordinator);
        let warm_start = fabric.launches().len();
        let mut warm_streams = Vec::new();
        for (i, base) in warm_bases.iter().enumerate() {
            let mut follow = base.clone();
            follow.extend((0..16u32).map(|j| 50_000 + (i as u32) * 100 + j));
            let (inc, stream) = make_dual_incoming(plain_prompt(follow, 4, None), metrics.clone());
            dual_ingress.try_enqueue(vec![inc]).unwrap();
            warm_streams.push(stream);
        }
        coordinator.wake_all();
        for stream in warm_streams {
            let (toks, _, _, _) = drain_generation(stream);
            assert!(!toks.is_empty());
        }
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);
        let warm_launches = &fabric.launches()[warm_start..];
        assert!(
            !warm_launches.iter().any(is_wide_compute),
            "warm cached multi-owner burst must stay Narrow, saw wide compute: {:?}",
            warm_launches
                .iter()
                .filter(|row| is_wide_compute(row))
                .collect::<Vec<_>>()
        );

        // 3. Heavy distinct cold burst (4 brand-new distinct 1,800-token prompts, <= narrow_lanes = 4,
        //    spread across 4 owners -> parallelizable = 3 * 1,800 = 5,400 >= 5 * 4 * 256 = 5,120):
        //    must escalate zero-copy to Wide BEFORE launching any Narrow prefill graph, complete
        //    using Wide prefill, and re-enter Narrow once drained.
        //    Give the idle loop a moment to sleep at the Narrow barrier so all 4 enqueue together.
        std::thread::sleep(Duration::from_millis(10));
        let burst_start = fabric.launches().len();
        let mut burst_streams = Vec::new();
        for i in 0..4u32 {
            let prompt: Vec<u32> = (0..1_800).map(|j| 80_000 + i * 2_000 + j).collect();
            let (inc, stream) = make_dual_incoming(plain_prompt(prompt, 4, None), metrics.clone());
            dual_ingress.try_enqueue(vec![inc]).unwrap();
            burst_streams.push(stream);
        }
        coordinator.wake_all();
        for stream in burst_streams {
            let (toks, _, _, _) = drain_generation(stream);
            assert!(!toks.is_empty());
        }
        wait_narrow(&coordinator);
        let burst_launches = &fabric.launches()[burst_start..];
        assert!(
            !burst_launches.iter().any(is_narrow_prefill),
            "heavy distinct cold burst must escalate to Wide before running Narrow prefill: {:?}",
            burst_launches
                .iter()
                .filter(|row| is_narrow_prefill(row))
                .collect::<Vec<_>>()
        );
        assert!(
            burst_launches
                .iter()
                .any(|(_, _, kind, is_narrow, _)| !*is_narrow && kind.is_prefill()),
            "expected Wide prefill launches after zero-copy escalation: {burst_launches:?}"
        );

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
    }

    #[test]
    fn separate_wide_and_narrow_scheduler_catalogs() {
        let (mut config, mut manifest, frontend) = dual_catalog_fixture(2);
        // Keep wide terminal_prefill256 while stripping narrow-terminal_prefill* so
        // narrow-prefill256 is standalone (no narrow terminal twin).
        assert!(
            manifest
                .graphs
                .iter()
                .any(|g| !g.is_narrow() && g.kind == GraphKind::TerminalPrefill),
            "fixture must include wide terminal_prefill"
        );
        manifest
            .graphs
            .retain(|g| !(g.is_narrow() && g.kind == GraphKind::TerminalPrefill));
        // Add a narrow-only narrow-resume3 (absent from wide) and confirm Wide never sees it.
        let nr1 = manifest
            .graphs
            .iter()
            .find(|g| g.is_narrow() && g.kind == GraphKind::Resume && g.batch_capacity == 1)
            .unwrap()
            .clone();
        let mut nr3 = nr1.clone();
        nr3.name = "narrow-resume3".into();
        nr3.batch_capacity = 3;
        nr3.packed_token_capacity = 3 * nr1.token_capacity;
        let mut nr3_sem = config.contract.graph(&nr1.name).unwrap().clone();
        nr3_sem.graph = nr3.name.clone();
        manifest.graphs.push(nr3);
        config.contract.graphs.push(nr3_sem);
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let stop = AtomicBool::new(false);
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let (_tx, rx) = mpsc::sync_channel(8);
        let (sched, dual_cat) =
            configure_dual_rank_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
        let mut worker = new_dp_ep_worker(&config, &frontend, &stop, &metrics, sched, rx, 8);
        worker.dual_catalog = dual_cat;
        let backend = MockRankBackend::new(
            0,
            manifest.clone(),
            &config,
            Arc::new(MockEpFabric::new(1, 1024)),
            Vec::new(),
        );
        let tokens: Vec<u32> = vec![65; 40];
        let h = worker
            .scheduler
            .admit(crate::scheduler::RequestSpec {
                prompt_logprobs: false,
                message_boundaries: vec![],
                prompt: tokens,
                conditioning: vec![],
                max_new_tokens: 4,
                grammar_constrained: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        let init = worker.scheduler.plan_rank_local_maintenance().unwrap();
        worker
            .scheduler
            .commit(&init, crate::cache::Fence(1))
            .unwrap();
        let mut recs = vec![crate::execution::CompletionRecord::default(); 4];
        recs[h.slot as usize] = crate::execution::CompletionRecord {
            generation: h.generation as i64,
            submission_sequence: 1,
            consumed_tokens: 0,
            generated_tokens: 0,
            token_id: -1,
            status: 1,
            ..Default::default()
        };
        worker
            .scheduler
            .complete(crate::cache::Fence(1), &recs, Default::default())
            .unwrap();
        let step = plan_narrow_step(&worker, &backend, &catalog, 0, 0).unwrap();
        assert!(
            matches!(step, NarrowStep::Compute { .. }),
            "standalone narrow-prefill256 must run even when wide has terminal_prefill256, got {step:?}"
        );
        // Swap to Wide and confirm narrow-resume3 never leaked into the Wide catalog while
        // wide terminal_prefill IS active.
        sync_scheduler_mode(&mut worker, ExecutionMode::Wide).unwrap();
        assert!(
            worker
                .scheduler
                .capabilities()
                .completion_inputs
                .iter()
                .all(|((kind, batch, ..), _)| !(*kind == GraphKind::Resume && *batch == 3)),
            "narrow-only resume3 leaked into Wide scheduler catalog"
        );
        let wide_plan = worker.scheduler.plan_single_prefill(GraphKind::TerminalPrefill, 256);
        assert!(
            wide_plan.is_some(),
            "Wide scheduler must retain wide terminal_prefill256 after swap"
        );

        // best_speculative_graph_family fits packed_token_capacity instead of picking
        // the lowest packed_token_capacity by tuple order.
        let spec_catalog = DpEpCatalog {
            world_size: 4,
            ep_hetero_recv_tokens: 1024,
            ep_max_local_tokens: 1024,
            effective_ep_max_local_tokens: 1024,
            dp_ep_narrow_max_fleet_concurrency: 2,
            graphs: vec![
                DpEpGraphInfo {
                    index: 0,
                    kind: GraphKind::Speculative,
                    collective_class: CollectiveClass::FullMainOnly,
                    role: Some(SpeculativeRole::Fused),
                    binds_packed_grammar_mask: false,
                    batch_capacity: 2,
                    token_capacity: 8,
                    packed_token_capacity: 4,
                    prefill_capacity: 0,
                    confidence_width: 0,
                    effective_tokens: 4,
                    draft_tokens: 7,
                    packed_prefill: false,
                    single_strip: true,
                    is_narrow: true,
                },
                DpEpGraphInfo {
                    index: 1,
                    kind: GraphKind::Speculative,
                    collective_class: CollectiveClass::FullMainOnly,
                    role: Some(SpeculativeRole::Fused),
                    binds_packed_grammar_mask: false,
                    batch_capacity: 2,
                    token_capacity: 8,
                    packed_token_capacity: 16,
                    prefill_capacity: 0,
                    confidence_width: 0,
                    effective_tokens: 16,
                    draft_tokens: 7,
                    packed_prefill: false,
                    single_strip: true,
                    is_narrow: true,
                },
            ],
            wide_indices: vec![],
            narrow_indices: vec![0, 1],
            split_ladders: vec![],
            zero_live_full_main: None,
            zero_live_encoder: None,
            has_standalone_packed_prefill: false,
            single_full_main_prefill_indices: vec![],
            single_encoder_prefill_indices: vec![],
            packed_full_main_prefill_indices: vec![],
            packed_encoder_prefill_indices: vec![],
            packed_prefill_indices: vec![],
            packed_terminal_prefill_indices: vec![],
            decode_indices: vec![],
            speculative_indices: vec![],
            width_one_speculative_indices: vec![],
        };
        assert_eq!(
            best_speculative_graph_family(&spec_catalog, 2, 8, 16, true, None),
            Some(1),
            "must select p=16 over lower-index p=4 when 2 lanes need 16 tokens"
        );
        assert_eq!(
            best_speculative_graph_family(&spec_catalog, 2, 3, 4, true, None),
            Some(0),
            "must still pick tightest fitting p=4 when 2 lanes need 4 tokens"
        );
        assert_eq!(
            best_speculative_graph_family(&spec_catalog, 2, 8, 24, true, None),
            Some(1),
            "when want_tokens exceeds all packed caps, must fall back to largest p=16"
        );
    }

    #[test]
    fn dp4_ep4_hetero_split_makespan_caps_verify_behind_short_prefill_and_upgrades_behind_long_prefill() {
        let run_case = |prefill_duration_ns: u64| -> Vec<String> {
            let (mut config, mut manifest, frontend) = dual_catalog_split_only_fixture(2);
            manifest.graphs.retain(|g| !g.is_narrow());
            config
                .contract
                .graphs
                .retain(|gc| manifest.graphs.iter().any(|g| g.name == gc.graph));
            for (i, g) in manifest.graphs.iter_mut().enumerate() {
                g.handle = i + 1;
            }
            config.parallelism = ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 0,
                dp_ep_narrow_max_fleet_concurrency: 0,
            };
            let config = Arc::new(config);
            let frontend = Arc::new(frontend);
            let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
            let coordinator = Arc::new(DpEpCoordinator::new(catalog));

            // Seed unskewed fleet durations AND lock the mock backend's reported GPU/wall
            // durations to the exact same values so heavy parallel CPU load can never drift
            // `coordinator`'s rolling graph-duration tracker before rank 0's prefills arrive.
            let mut graph_gpu_ns_by_name = HashMap::new();
            for (idx, g) in manifest.graphs.iter().enumerate() {
                if g.kind.is_prefill() {
                    coordinator.record_graph_duration_for_test(idx, prefill_duration_ns, true);
                    graph_gpu_ns_by_name.insert(g.name.clone(), prefill_duration_ns);
                } else if g.name == "packed-verify1x8-drafts7-tokens2" {
                    coordinator.record_graph_duration_for_test(idx, 40_000_000, true);
                    graph_gpu_ns_by_name.insert(g.name.clone(), 40_000_000);
                } else if g.name == "packed-verify1x8-drafts7-tokens4" {
                    coordinator.record_graph_duration_for_test(idx, 80_000_000, true);
                    graph_gpu_ns_by_name.insert(g.name.clone(), 80_000_000);
                } else if g.name == "packed-verify1x8-drafts7-tokens8" {
                    coordinator.record_graph_duration_for_test(idx, 600_000_000, true);
                    graph_gpu_ns_by_name.insert(g.name.clone(), 600_000_000);
                }
            }

            let metrics = Arc::new(super::super::super::metrics::Metrics::new(
                config.limits.pages * 4,
                config.contract.cache.page_tokens,
                config.decode_weight_bytes,
                config.completion_token_capacity,
            ));
            let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
            let stop = Arc::new(AtomicBool::new(false));
            let mut fabric = MockEpFabric::new(4, 8192);
            fabric.graph_gpu_ns_by_name = Some(graph_gpu_ns_by_name);
            let fabric = Arc::new(fabric);
            let mut senders = Vec::new();
            let mut threads = Vec::new();
            for rank in 0..4usize {
                let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(64);
                senders.push(tx);
                let r_cfg = config.clone();
                let r_fe = frontend.clone();
                let r_stop = stop.clone();
                let r_metrics = metrics.clone();
                let r_fleet = fleet_metrics.clone();
                let r_coord = coordinator.clone();
                let r_manifest = manifest.clone();
                let r_fabric = fabric.clone();
                threads.push(thread::spawn(move || {
                    let scheduler =
                        configure_rank_scheduler(&r_cfg, &r_manifest, PolicyConfig::default())?;
                    let inputs = crate::model::Inputs::new(&r_cfg, &r_manifest)?;
                    let mut worker = new_dp_ep_worker(
                        &r_cfg,
                        &r_fe,
                        &r_stop,
                        &r_metrics,
                        scheduler,
                        rx,
                        64,
                    );
                    worker.inputs = Some(inputs);
                    let mut backend = MockRankBackend::new(
                        rank,
                        r_manifest,
                        &r_cfg,
                        r_fabric,
                        vec![65, 66, 67, 68, 69, 70, 71, 256],
                    );
                    let result =
                        run_dp_ep_rank(rank, &mut worker, &mut backend, &r_coord, &r_fleet);
                    if let Err(err) = &result {
                        r_coord.abort(err.clone());
                    }
                    result
                }));
            }

            // Enqueue long decoding requests on ranks 1..3 (`max_new = 120`, safely under
            // `make_dual_incoming`'s 256-event channel capacity) and wait until all 3 have
            // completed prefill and entered Decode, then enqueue 6 `FullMainOnly` terminal
            // prefills (100 tokens <= prefill_chunk_size = 256) on rank 0 with zero wall-clock
            // sleeps so `HeteroSplit` deterministically overlaps rank 0 prefill with ranks 1..3
            // 1x8 verify under any host CPU load.
            let mut streams = Vec::new();
            for r in 1..4usize {
                let (inc, stream) = make_dual_incoming(
                    plain_prompt(vec![10 + r as u32; 12], 120, None),
                    metrics.clone(),
                );
                senders[r].send(vec![inc]).unwrap();
                streams.push(stream);
            }
            coordinator.wake_all();
            let readiness_deadline = Instant::now() + std::time::Duration::from_secs(10);
            let prefill_start = loop {
                let waves = fabric.observed_waves.lock().unwrap();
                let has_decode = waves.iter().any(|wave| {
                    wave.iter().any(|&(_, _, g, live)| {
                        live && manifest.graphs[g].name.starts_with("packed-verify1x8-")
                    })
                });
                if has_decode {
                    break waves.len();
                }
                drop(waves);
                if stop.load(Ordering::Acquire) || Instant::now() >= readiness_deadline {
                    stop.store(true, Ordering::Release);
                    drop(senders);
                    coordinator.wake_all();
                    for handle in threads {
                        let _ = handle.join();
                    }
                    panic!(
                        "timed out waiting for live packed-verify1x8-* decode wave before injecting rank-0 prefills"
                    );
                }
                thread::yield_now();
            };
            let rank0_batch: Vec<Incoming> = (0..6u32)
                .map(|i| {
                    let (pf_inc, pf_stream) = make_dual_incoming(
                        plain_prompt((0..100u32).map(|k| 1000 + i * 200 + k).collect(), 4, None),
                        metrics.clone(),
                    );
                    streams.push(pf_stream);
                    pf_inc
                })
                .collect();
            senders[0].send(rank0_batch).unwrap();
            coordinator.wake_all();
            for stream in streams {
                let _ = drain_generation(stream);
            }

            let waves = fabric.observed_waves.lock().unwrap().clone();
            let hetero_verify_names: Vec<String> = waves[prefill_start..]
                .iter()
                .filter(|wave| {
                    let has_pf = wave
                        .iter()
                        .any(|&(_, _, g, live)| live && manifest.graphs[g].kind.is_prefill());
                    let has_ver = wave.iter().any(|&(_, _, g, live)| {
                        live && manifest.graphs[g].name.starts_with("packed-verify1x8-")
                    });
                    has_pf && has_ver
                })
                .flat_map(|wave| {
                    wave.iter().filter_map(|&(_, _, g, live)| {
                        (live && manifest.graphs[g].name.starts_with("packed-verify1x8-"))
                            .then(|| manifest.graphs[g].name.clone())
                    })
                })
                .collect();

            stop.store(true, Ordering::Release);
            drop(senders);
            coordinator.wake_all();
            for h in threads {
                h.join().unwrap().unwrap();
            }
            hetero_verify_names
        };

        let short_verifiers = run_case(50_000_000);
        assert!(
            !short_verifiers.is_empty(),
            "expected HeteroSplit verify launches alongside short prefill"
        );
        assert!(
            short_verifiers
                .iter()
                .all(|name| name != "packed-verify1x8-drafts7-tokens8"),
            "short 50ms sibling prefill must cap HeteroSplit verify below 600ms tokens8: {short_verifiers:?}"
        );

        let long_verifiers = run_case(900_000_000);
        assert!(
            !long_verifiers.is_empty(),
            "expected HeteroSplit verify launches alongside long prefill"
        );
        assert!(
            long_verifiers
                .iter()
                .any(|name| name == "packed-verify1x8-drafts7-tokens8"),
            "long 900ms sibling prefill must allow free upgrade to 600ms tokens8: {long_verifiers:?}"
        );
    }

    #[test]
    fn dp4_ep4_standalone_prefill_selects_smaller_bucket_and_captures_endpoints() {
        let (mut config, mut manifest, frontend) = dual_catalog_fixture(2);
        // Remove packed prefill graphs to mirror a single-lane catalog with standalone
        // `prefill128` / `narrow-prefill128` (FullMainOnly) + paired `prefill256`/`terminal_prefill256`.
        manifest
            .graphs
            .retain(|g| !(g.kind.is_prefill() && g.batch_capacity > 1));
        config
            .contract
            .graphs
            .retain(|g| manifest.graphs.iter().any(|mg| mg.name == g.graph));
        config.limits.pages = 128;
        config.limits.snapshots = 16;

        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) =
            spawn_dual_mode_cluster(config, manifest, frontend, fabric.clone(), Vec::new());

        // 1. Narrow mode: a 90-token prompt (<= 128) must select standalone `narrow-prefill128`
        //    rather than overshooting to `narrow-terminal_prefill256`.
        let narrow_prompt: Vec<u32> = (0..90).map(|i| 65 + (i % 40)).collect();
        fabric.clear_launches();
        let (inc1, s1) =
            make_dual_incoming(plain_prompt(narrow_prompt.clone(), 2, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc1]).unwrap();
        coordinator.wake_all();
        let (toks1, _, _, _) = drain_generation(s1);
        assert_eq!(toks1.len(), 2);
        let narrow_prefill_names: Vec<String> = fabric
            .launches()
            .into_iter()
            .filter(|(rank, _, kind, _, live)| *rank == 0 && kind.is_prefill() && *live > 0)
            .map(|(_, name, _, _, _)| name)
            .collect();
        assert!(
            narrow_prefill_names
                .iter()
                .all(|name| name == "narrow-prefill128"),
            "expected standalone narrow-prefill128 for 90-token prompt, got {narrow_prefill_names:?}"
        );

        // Once narrow-prefill128 has executed and measured its predictor, a second <=128-token
        // prompt captures its endpoint without skipping for unknown cost, and its replay hits
        // exact full-prompt reuse via narrow-resume with zero prefill waves.
        let unknown_cost_skips = || -> u64 {
            metrics
                .render()
                .lines()
                .find_map(|line| {
                    line.strip_prefix("flare_checkpoint_skips_total{reason=\"unknown_cost\"} ")
                        .and_then(|v| v.trim().parse::<u64>().ok())
                })
                .unwrap_or(0)
        };
        let narrow_prompt2: Vec<u32> = (0..96).map(|i| 110 + (i % 40)).collect();
        let unknown_before = unknown_cost_skips();
        let (inc2, s2) =
            make_dual_incoming(plain_prompt(narrow_prompt2.clone(), 2, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc2]).unwrap();
        coordinator.wake_all();
        let _ = drain_generation(s2);
        assert_eq!(
            unknown_cost_skips(),
            unknown_before,
            "narrow-prefill128 predictor must be populated after first run"
        );
        fabric.clear_launches();
        let (inc2_rep, s2_rep) =
            make_dual_incoming(plain_prompt(narrow_prompt2, 2, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc2_rep]).unwrap();
        coordinator.wake_all();
        let (_, reused2, _, _) = drain_generation(s2_rep);
        assert_eq!(reused2, 96);
        assert!(
            fabric
                .launches()
                .iter()
                .all(|(_, _, kind, _, live)| !(kind.is_prefill() && *live > 0)),
            "exact endpoint replay must use narrow-resume without re-running prefill"
        );

        // 2. Wide mode: burst 4 distinct 90-token prompts (> narrow_lanes = 2); every rank must
        //    execute standalone `prefill128` rather than `terminal_prefill256`.
        fabric.clear_launches();
        let mut wide_batch = Vec::new();
        let mut wide_streams = Vec::new();
        for idx in 0..4u32 {
            let prompt: Vec<u32> = (0..90).map(|i| 40 + idx * 30 + (i % 25)).collect();
            let (inc, s) = make_dual_incoming(plain_prompt(prompt, 2, None), metrics.clone());
            wide_batch.push(inc);
            wide_streams.push(s);
        }
        dual_ingress.try_enqueue(wide_batch).unwrap();
        coordinator.wake_all();
        for s in wide_streams {
            let (toks, _, _, _) = drain_generation(s);
            assert_eq!(toks.len(), 2);
        }
        let wide_prefill_names: Vec<String> = fabric
            .launches()
            .into_iter()
            .filter(|(_, _, kind, is_narrow, live)| !*is_narrow && kind.is_prefill() && *live > 0)
            .map(|(_, name, _, _, _)| name)
            .collect();
        assert!(
            !wide_prefill_names.is_empty()
                && wide_prefill_names.iter().all(|name| name == "prefill128"),
            "expected standalone wide prefill128 for 90-token prompts, got {wide_prefill_names:?}"
        );

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn shadow_replica_tracks_publications_for_lockstep_scheduler() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        // Shadow replica tracks publication counts identically to the owner rank.
        let (owner, _stream) =
            make_dual_incoming(plain_prompt(vec![65; 8], 4, None), metrics.clone());
        let shadow = owner.clone_shadow_replica();
        owner.emit(GenerationEvent::Token(66));
        shadow.emit(GenerationEvent::Token(66));
        assert_eq!(
            shadow.publications.get(),
            owner.publications.get(),
            "shadow replica must track publications so scheduler.published_output stays synchronized"
        );

        // Post-Wide cost/policy divergence on a 250-token prompt with anchor boundary at 200:
        // rank 0 exports LockedStepPlan and rank 1 materializes the exact same lane token count
        // with freshly re-quoted local checkpoints.
        let mut policy0 = PolicyConfig::default();
        policy0.checkpoint_extra_work_fraction = 0.0;
        let mut policy1 = PolicyConfig::default();
        policy1.checkpoint_extra_work_fraction = 1.0;
        let (mut sched0, _) =
            configure_dual_rank_scheduler(&config, &manifest, policy0).unwrap();
        let (mut sched1, _) =
            configure_dual_rank_scheduler(&config, &manifest, policy1).unwrap();
        let spec = crate::scheduler::RequestSpec {
            prompt_logprobs: false,
            message_boundaries: vec![200],
            prompt: vec![65; 250],
            conditioning: vec![],
            max_new_tokens: 4,
            grammar_constrained: false,
            growable_output: false,
            preserve_message_anchor: true,
        };
        let h0 = sched0.admit(spec.clone()).unwrap();
        let h1 = sched1.admit(spec).unwrap();
        for (sched, h) in [(&mut sched0, h0), (&mut sched1, h1)] {
            let init = sched.plan_rank_local_maintenance().unwrap();
            sched.commit(&init, crate::cache::Fence(1)).unwrap();
            let mut recs = vec![crate::execution::CompletionRecord::default(); 4];
            recs[h.slot as usize] = crate::execution::CompletionRecord {
                generation: h.generation as i64,
                submission_sequence: 1,
                status: 1,
                token_id: -1,
                ..Default::default()
            };
            sched
                .complete(crate::cache::Fence(1), &recs, Default::default())
                .unwrap();
        }
        let plan0 = sched0
            .plan_single_prefill(GraphKind::Prefill, 256)
            .or_else(|| sched0.plan_single_prefill(GraphKind::TerminalPrefill, 256))
            .expect("rank 0 prefill plan");
        let locked = sched0.export_locked_plan(&plan0);
        let plan1 = sched1
            .materialize_locked_plan(&locked)
            .expect("rank 1 must materialize rank 0's locked plan");
        let tokens0: Vec<usize> = plan0.lanes.iter().map(|l| l.tokens).collect();
        let tokens1: Vec<usize> = plan1.lanes.iter().map(|l| l.tokens).collect();
        assert_eq!(tokens0, tokens1, "materialized Narrow lane tokens must match rank 0");
        sched0.commit(&plan0, crate::cache::Fence(2)).unwrap();
        sched1.commit(&plan1, crate::cache::Fence(2)).unwrap();

        // publish_narrow ignores raw unsynchronized incoming.cancelled loads during
        // reasoning_cut parking so rank 0 and rank 1 park identically until the barrier cancel mask.
        let stop = AtomicBool::new(false);
        let mut p = plain_prompt(vec![65; 10], 1, None);
        p.reasoning_cut = Some(dual_budget_cut(vec![126], 4));
        let (inc0, _s0) = make_dual_incoming(p, metrics.clone());
        let inc1 = inc0.clone_shadow_replica();
        let mut parked_counts = Vec::new();
        for (rank_idx, inc) in [inc0, inc1].into_iter().enumerate() {
            let (_tx, rx) = mpsc::sync_channel(8);
            let (sched, dual_cat) =
                configure_dual_rank_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
            let mut w = new_dp_ep_worker(&config, &frontend, &stop, &metrics, sched, rx, 8);
            w.dual_catalog = dual_cat;
            w.enqueue(vec![inc]);
            let _ = w.admit().unwrap();
            let h = w.active[0].as_ref().unwrap().request;
            let init = w.scheduler.plan_rank_local_maintenance().unwrap();
            w.scheduler.commit(&init, crate::cache::Fence(1)).unwrap();
            let mut recs = vec![crate::execution::CompletionRecord::default(); 4];
            recs[h.slot as usize] = crate::execution::CompletionRecord {
                generation: h.generation as i64,
                submission_sequence: 1,
                consumed_tokens: 0,
                generated_tokens: 0,
                token_id: -1,
                status: 1,
                ..Default::default()
            };
            w.scheduler
                .complete(crate::cache::Fence(1), &recs, Default::default())
                .unwrap();
            let pf = w
                .scheduler
                .plan_single_prefill(GraphKind::TerminalPrefill, 256)
                .expect("terminal prefill plan");
            w.scheduler.commit(&pf, crate::cache::Fence(2)).unwrap();
            let mut pf_recs = vec![crate::execution::CompletionRecord::default(); 4];
            pf_recs[h.slot as usize] = crate::execution::CompletionRecord {
                generation: h.generation as i64,
                submission_sequence: 2,
                consumed_tokens: 10,
                generated_tokens: 1,
                token_id: 66,
                status: 2,
                ..Default::default()
            };
            w.scheduler
                .complete(crate::cache::Fence(2), &pf_recs, Default::default())
                .unwrap();
            if let Some(snap) = w.scheduler.plan_rank_local_snapshot() {
                w.scheduler.commit(&snap, crate::cache::Fence(3)).unwrap();
                let mut snap_recs = vec![crate::execution::CompletionRecord::default(); 4];
                snap_recs[h.slot as usize] = crate::execution::CompletionRecord {
                    generation: h.generation as i64,
                    submission_sequence: 3,
                    consumed_tokens: 10,
                    generated_tokens: 1,
                    token_id: -1,
                    status: 1,
                    ..Default::default()
                };
                w.scheduler
                    .complete(crate::cache::Fence(3), &snap_recs, Default::default())
                    .unwrap();
            }
            if rank_idx == 1 {
                w.active[0]
                    .as_ref()
                    .unwrap()
                    .incoming
                    .cancelled
                    .store(true, Ordering::Release);
            }
            let _ = w.publish_narrow().unwrap();
            parked_counts.push((w.active_count(), w.parked.len()));
        }
        assert_eq!(
            parked_counts,
            vec![(0, 1), (0, 1)],
            "both ranks must park identically under publish_narrow despite mid-step cancelled flag"
        );
    }

    #[test]
    fn narrow_metrics_not_inflated_by_world_size() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let per_rank_pages = config.limits.pages as u64;
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, _router, dual_ingress, metrics, stop, _senders, threads) =
            spawn_dual_mode_cluster(config, manifest, frontend, fabric, Vec::new());
        let prompt_tokens: Vec<u32> = (0..43).map(|i| 65 + (i % 26)).collect();

        // Cold request: 43 prefill tokens, 10 generated tokens.
        let (inc0, s0) = make_dual_incoming(
            plain_prompt(prompt_tokens.clone(), 10, None),
            metrics.clone(),
        );
        dual_ingress.try_enqueue(vec![inc0]).unwrap();
        coordinator.wake_all();
        let (t0, reused0, _, _) = drain_generation(s0);
        assert_eq!(t0.len(), 10);
        assert_eq!(reused0, 0);

        // Exact-prompt hit: 43 reused tokens, 0 new prefill tokens, 6 generated tokens.
        let (inc1, s1) =
            make_dual_incoming(plain_prompt(prompt_tokens, 6, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc1]).unwrap();
        coordinator.wake_all();
        let (t1, reused1, _, _) = drain_generation(s1);
        assert_eq!(t1.len(), 6);
        assert_eq!(reused1, 43);

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        let snap = metrics.snapshot(true);
        let prom = metrics.render();
        assert_eq!(snap.generated_tokens, 16, "generated_tokens inflated: {snap:?}");
        assert_eq!(snap.prefill_tokens, 43, "prefill_tokens inflated: {snap:?}");
        assert_eq!(snap.reused_tokens, 43, "reused_tokens inflated: {snap:?}");
        assert_eq!(snap.active, 0, "idle active gauge must be 0: {snap:?}");
        assert!(
            snap.accepted_drafts <= snap.generated_tokens,
            "accepted_drafts inflated above generated_tokens: {snap:?}"
        );
        assert!(
            snap.verification_rounds <= snap.generated_tokens,
            "verification_rounds inflated: {snap:?}"
        );
        assert!(
            snap.draft_steps <= snap.generated_tokens * 2,
            "draft_steps inflated: {snap:?}"
        );
        assert_eq!(
            snap.free_pages + snap.cached_pages,
            per_rank_pages * 4,
            "physical free_pages + cached_pages must remain 4x per-rank pool sum: {snap:?}"
        );
        assert!(
            prom.contains("flare_cache_lookups_total 2\n"),
            "cache_lookups_total must be 2 (not 8), got:\n{}",
            prom.lines()
                .filter(|l| l.contains("cache_"))
                .collect::<Vec<_>>()
                .join("\n")
        );
        assert!(
            prom.contains("flare_cache_hits_total 1\n"),
            "cache_hits_total must be 1 (not 4), got:\n{}",
            prom.lines()
                .filter(|l| l.contains("cache_"))
                .collect::<Vec<_>>()
                .join("\n")
        );
    }

    #[test]
    fn dp4_ep4_dual_mode_responses_match_bounded_lifecycle_invariants() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (runtime, coordinator, router, _dual, total_permits) =
            spawn_dual_mode_runtime(config, manifest, frontend, fabric.clone(), 4);
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        // 1. Narrow C1 request through public ModelRuntime::generate_many.
        let mut g1 = runtime
            .generate_many(vec![plain_prompt(vec![65; 12], 6, None)])
            .unwrap();
        let (t1, _, _, _) = drain_generation(g1.pop().unwrap());
        assert_eq!(t1.len(), 6);
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);
        // Wait for the owning rank to run `clear_active_slot` and drop `Incoming._capacity` after
        // transmitting `GenerationEvent::Finished`, before checking synchronous rejection permits.
        for _ in 0..2000 {
            if runtime.capacity.available_permits() == total_permits {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(runtime.capacity.available_permits(), total_permits);

        // 2. Atomic prompt_logprobs rejection leaves permits and Narrow mode intact.
        let mut bad = plain_prompt(vec![66; 8], 4, None);
        bad.prompt_logprobs = true;
        let bad_err = runtime
            .generate_many(vec![plain_prompt(vec![67; 8], 4, None), bad])
            .err()
            .expect("prompt_logprobs must be rejected on DP-EP");
        assert!(matches!(bad_err, Error::Admission(crate::AdmissionError::Feature(_))), "got {bad_err:?}");
        assert_eq!(runtime.capacity.available_permits(), total_permits);
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        // 3. Capacity overflow batch (> total_permits) rejected atomically without permit leak.
        let too_many: Vec<_> = (0..=total_permits)
            .map(|i| plain_prompt(vec![68 + (i as u32 % 10); 8], 2, None))
            .collect();
        let cap_err = runtime
            .generate_many(too_many)
            .err()
            .expect("oversized batch must hit AdmissionError::Capacity");
        assert!(matches!(cap_err, Error::Admission(crate::AdmissionError::Capacity(_))), "got {cap_err:?}");
        assert_eq!(runtime.capacity.available_permits(), total_permits);

        // 4. Mid-flight Narrow -> Wide burst (5 concurrent + 2-item sibling group) & Wide -> Narrow re-entry.
        let mut long_g = runtime
            .generate_many(vec![plain_prompt(vec![70; 10], 24, None)])
            .unwrap();
        let mut long_stream = long_g.pop().unwrap();
        let _ = long_stream
            .first_token
            .take()
            .unwrap()
            .blocking_recv()
            .unwrap();
        let burst: Vec<_> = (0..4u32)
            .map(|i| plain_prompt(vec![72 + i; 14], 6, None))
            .collect();
        let burst_streams = runtime.generate_many(burst).unwrap();
        let group_streams = runtime
            .generate_many(vec![
                plain_prompt(vec![80; 14], 6, None),
                plain_prompt(vec![80; 14], 6, None),
            ])
            .unwrap();
        assert_eq!(drain_generation(long_stream).0.len(), 24);
        for s in burst_streams.into_iter().chain(group_streams) {
            assert_eq!(drain_generation(s).0.len(), 6);
        }
        assert!(
            fabric.launches().iter().any(|(_, _, kind, is_narrow, _)| {
                !*is_narrow
                    && matches!(
                        kind,
                        GraphKind::Speculative | GraphKind::Prefill | GraphKind::TerminalPrefill
                    )
            }),
            "burst must exercise Wide compute graphs"
        );
        for _ in 0..200 {
            if coordinator.mode() == ExecutionMode::Narrow {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        // 5. Mid-flight cancel in Narrow alongside surviving sibling.
        let mut pair = runtime
            .generate_many(vec![
                plain_prompt(vec![82; 10], 40, None),
                plain_prompt(vec![83; 10], 8, None),
            ])
            .unwrap();
        let sib = pair.pop().unwrap();
        let mut victim = pair.pop().unwrap();
        let _ = victim.first_token.take().unwrap().blocking_recv().unwrap();
        victim.cancel();
        let (_, _, _, v_term) = drain_generation(victim);
        assert!(matches!(
            v_term,
            crate::output::Termination::Cancelled | crate::output::Termination::OutputLimit
        ));
        assert_eq!(drain_generation(sib).0.len(), 8);

        // 6. Clean close, post-close Unavailable rejection, full permit/load/outcome conservation.
        let shutdown = runtime.close();
        assert!(shutdown.drained && shutdown.error.is_none(), "shutdown: {shutdown:?}");
        let post_err = runtime
            .generate_many(vec![plain_prompt(vec![90; 8], 4, None)])
            .err()
            .expect("generate_many after close must fail");
        assert!(matches!(post_err, Error::Admission(crate::AdmissionError::Unavailable(_))), "got {post_err:?}");
        assert_eq!(runtime.capacity.available_permits(), total_permits);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        let snap = runtime.metrics.snapshot(true);
        let cancelled = runtime.metrics.cancelled.load(Ordering::Relaxed);
        assert_eq!(
            snap.completed + cancelled + snap.failed,
            10,
            "every accepted request must resolve to exactly one terminal outcome: completed={} cancelled={} failed={}",
            snap.completed,
            cancelled,
            snap.failed
        );
    }

    #[test]
    fn narrow_asymmetric_snapshot_drain_with_deferred_request_does_not_deadlock() {
        let (mut config, manifest, frontend) = dual_catalog_fixture(2);
        config.limits.pages = 5;
        config.limits.snapshots = 2;
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let dual_ingress = Arc::new(DualModeIngress::new(router.clone(), 4, 16));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));
        let mut senders = Vec::with_capacity(4);
        let mut threads = Vec::new();
        for rank in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
            senders.push(tx);
            let r_cfg = config.clone();
            let r_fe = frontend.clone();
            let r_stop = stop.clone();
            let r_metrics = metrics.clone();
            let r_fleet = fleet_metrics.clone();
            let r_coord = coordinator.clone();
            let r_dual = dual_ingress.clone();
            let r_manifest = manifest.clone();
            let r_fabric = fabric.clone();
            threads.push(thread::spawn(move || {
                let (mut scheduler, dual_catalog_state) =
                    configure_dual_rank_scheduler(&r_cfg, &r_manifest, PolicyConfig::default())?;
                if rank == 0 {
                    scheduler.share_snapshot_pages(&[0..0, 0..0])?;
                } else {
                    scheduler.share_snapshot_pages(&[0..5, 0..5])?;
                }
                let inputs = crate::model::Inputs::new(&r_cfg, &r_manifest)?;
                let mut worker =
                    new_dp_ep_worker(&r_cfg, &r_fe, &r_stop, &r_metrics, scheduler, rx, 16);
                worker.inputs = Some(inputs);
                worker.dual_catalog = dual_catalog_state;
                r_fleet.update_worker(rank, &worker, r_coord.mode() == ExecutionMode::Narrow);
                let mut backend =
                    MockRankBackend::new(rank, r_manifest, &r_cfg, r_fabric, Vec::new());
                run_dp_ep_rank_with_ingress(
                    rank,
                    &mut worker,
                    &mut backend,
                    &r_coord,
                    &r_fleet,
                    Some(&r_dual),
                )
            }));
        }
        // Each 140-token request needs 3 pages; with 5 pages per rank, p2 stays deferred in
        // `worker.pending` while p1 executes. Only rank 0 has unaliased snapshot slots, so rank 0
        // drains a rank-local `Snapshot` while peers do not.
        let mut p1 = plain_prompt(vec![65; 140], 6, None);
        p1.message_boundaries = vec![70];
        let p2 = plain_prompt(vec![66; 140], 4, None);
        let (inc1, mut s1) = make_dual_incoming(p1, metrics.clone());
        let (inc2, mut s2) = make_dual_incoming(p2, metrics.clone());
        dual_ingress.try_enqueue(vec![inc1, inc2]).unwrap();
        coordinator.wake_all();

        let wait_stream = |stream: &mut super::super::Generation, expected: usize| -> Result<()> {
            let deadline = std::time::Instant::now() + Duration::from_secs(3);
            let mut count = 0usize;
            while std::time::Instant::now() < deadline {
                match stream.events.try_recv() {
                    Ok(GenerationEvent::Token(_)) => count += 1,
                    Ok(GenerationEvent::Finished { .. }) => {
                        return if count == expected {
                            Ok(())
                        } else {
                            Err(format!("expected {expected} tokens, got {count}").into())
                        };
                    }
                    Ok(GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e)) => {
                        return Err(format!("unexpected stream error: {e}").into());
                    }
                    Ok(_) => {}
                    Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                        return Err("stream disconnected before Finished".into());
                    }
                }
            }
            Err(format!(
                "timed out waiting for {expected} tokens (got {count}, any_waiting_at_wave={}, aborted={:?})",
                coordinator.any_waiting_at_wave(),
                coordinator.is_aborted()
            )
            .into())
        };
        let r1 = wait_stream(&mut s1, 6);
        let r2 = if r1.is_ok() {
            wait_stream(&mut s2, 4)
        } else {
            Ok(())
        };
        if r1.is_err() || r2.is_err() {
            stop.store(true, Ordering::Release);
            coordinator.abort("test timeout abort".into());
            for h in threads {
                let _ = h.join();
            }
            panic!("narrow asymmetric snapshot drain failed: r1={r1:?} r2={r2:?}");
        }
        let snapshot_ranks: std::collections::BTreeSet<usize> = fabric
            .launches()
            .into_iter()
            .filter(|(_, _, kind, _, _)| *kind == GraphKind::Snapshot)
            .map(|(rank, _, _, _, _)| rank)
            .collect();
        assert!(
            snapshot_ranks.contains(&0) && snapshot_ranks.len() < 4,
            "expected rank-local Snapshot drain on a strict subset of ranks including rank 0, got {snapshot_ranks:?}"
        );
        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn narrow_stage2_asymmetric_snapshot_alias_cold_fallback_stays_in_lockstep() {
        let (mut config, manifest, frontend) = dual_catalog_fixture(2);
        config.limits.pages = 7;
        config.limits.snapshots = 4;
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coord = Arc::new(DpEpCoordinator::new(catalog));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let aliases = [0..0, 4..7, 4..7, 4..7];
        let unrelated = vec![50u32; 70];
        let prefix = vec![65u32; 70];
        let mut query = prefix.clone();
        query.extend(std::iter::repeat_n(66u32, 200));

        // Rank 1 owns the request so `owned_cache_delta` covers an owner that initially restored
        // before rolling back to cold admission.
        let (owner_inc, _owner_stream) =
            make_dual_incoming(plain_prompt(query.clone(), 4, None), metrics.clone());
        let rank_incs: Vec<Incoming> = (0..4)
            .map(|r| {
                if r == 1 {
                    make_dual_incoming(plain_prompt(query.clone(), 4, None), metrics.clone()).0
                } else {
                    owner_inc.clone_shadow_replica()
                }
            })
            .collect();
        drop(owner_inc);

        let barrier = Arc::new(std::sync::Barrier::new(4));
        let locked_init = Arc::new(Mutex::new(None));
        let mut handles = Vec::new();
        for (rank, inc) in rank_incs.into_iter().enumerate() {
            let cfg = config.clone();
            let fe = frontend.clone();
            let mf = manifest.clone();
            let m = metrics.clone();
            let c = coord.clone();
            let b = barrier.clone();
            let l_init = locked_init.clone();
            let unrelated_r = unrelated.clone();
            let prefix_r = prefix.clone();
            let aliases_r = aliases.clone();
            handles.push(thread::spawn(move || {
                let stop = AtomicBool::new(false);
                let (_tx, rx) = mpsc::sync_channel(8);
                let (mut sched, dual_cat) =
                    configure_dual_rank_scheduler(&cfg, &mf, PolicyConfig::default()).unwrap();
                sched.share_snapshot_pages(&aliases_r).unwrap();
                let mut worker = new_dp_ep_worker(&cfg, &fe, &stop, &m, sched, rx, 8);
                worker.inputs = Some(crate::model::Inputs::new(&cfg, &mf).unwrap());
                worker.dual_catalog = dual_cat;
                let local_fabric = Arc::new(MockEpFabric::new(1, 1024));
                let mut backend = MockRankBackend::new(0, mf, &cfg, local_fabric, Vec::new());

                let warm = |worker: &mut Worker<'_>,
                            backend: &mut MockRankBackend,
                            tokens: Vec<u32>| {
                    let (w_inc, _w_stream) =
                        make_dual_incoming(plain_prompt(tokens, 1, None), m.clone());
                    worker.enqueue(vec![w_inc]);
                    let _ = worker.admit().unwrap();
                    while worker.active_count() > 0 {
                        if let Some(plan) = worker.scheduler.plan_rank_local() {
                            let gi = crate::model::catalog::select_shape_with_drafts(
                                worker.config,
                                backend.manifest(),
                                plan.kind,
                                plan.batch_capacity,
                                plan.token_capacity,
                                plan.prefill_capacity(),
                                plan.packed_token_capacity,
                                plan.draft_tokens,
                                crate::execution::SamplingMode::General,
                            )
                            .unwrap();
                            execute_active_single_phase(worker, backend, &c, gi, &plan).unwrap();
                        } else {
                            let step =
                                plan_narrow_step(worker, backend, c.catalog(), 0, 0).unwrap();
                            let (gi, locked) = match step {
                                NarrowStep::Maintenance { graph_index, plan }
                                | NarrowStep::Resume { graph_index, plan }
                                | NarrowStep::Compute {
                                    graph_index, plan, ..
                                } => (graph_index, plan),
                                NarrowStep::SplitSpeculative { .. } => {
                                    unreachable!("fixture has no split speculative ladders")
                                }
                                NarrowStep::Idle => break,
                            };
                            let mat = worker.scheduler.materialize_locked_plan(&locked).unwrap();
                            execute_active_single_phase(worker, backend, &c, gi, &mat).unwrap();
                        }
                        let _ = worker.publish().unwrap();
                    }
                };
                if rank == 0 {
                    // Simulate prior Wide traffic occupying snapshot slot 0 (`0..0`).
                    warm(&mut worker, &mut backend, unrelated_r);
                }
                warm(&mut worker, &mut backend, prefix_r);

                let probe = worker
                    .scheduler
                    .plan_admission_with_core_parameters(
                        &inc.spec(!cfg.speculative_widths.is_empty()),
                        &inc.prompt.core_parameters,
                    )
                    .unwrap();
                assert!(probe.has_prefix_hit(), "rank {rank} expected resident prefix hit");
                assert_eq!(probe.resident_tokens(), 70, "rank {rank} resident mismatch");

                b.wait();
                let outcome = worker.admit_narrow_item(rank, inc, None, &c).unwrap();
                let (slot, phase, consumed) = {
                    let active = worker
                        .active
                        .iter()
                        .flatten()
                        .next()
                        .expect("admitted active request");
                    let live = worker.scheduler.request(active.request).unwrap();
                    (active.request.slot, live.phase, live.consumed_tokens)
                };
                if rank == 0 {
                    let plan = worker
                        .scheduler
                        .plan_rank_local_maintenance()
                        .expect("rank 0 Init plan");
                    assert_eq!(plan.kind, GraphKind::Init);
                    *l_init.lock().unwrap() = Some(worker.scheduler.export_locked_plan(&plan));
                }
                b.wait();
                let locked = l_init.lock().unwrap().clone().unwrap();
                let materialized = worker
                    .scheduler
                    .materialize_locked_plan(&locked)
                    .expect("all ranks must materialize rank 0's locked Init plan");
                assert_eq!(materialized.kind, GraphKind::Init);
                (rank, outcome, slot, phase, consumed)
            }));
        }
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        for (rank, outcome, slot, phase, consumed) in &results {
            assert_eq!(
                *phase,
                crate::scheduler::RequestPhase::Initialize,
                "rank {rank} diverged from unanimous cold fallback: {results:?}"
            );
            assert_eq!(*consumed, 0, "rank {rank} consumed_tokens diverged: {results:?}");
            assert_eq!(*slot, results[0].2, "rank {rank} slot diverged: {results:?}");
            if *rank == 1 {
                assert_eq!(
                    *outcome,
                    NarrowAdmitOutcome::Admitted {
                        owned_cache_delta: (1, 0, 0),
                    },
                    "owner rank cache delta must reflect the committed cold admission"
                );
            } else {
                assert_eq!(
                    *outcome,
                    NarrowAdmitOutcome::Admitted {
                        owned_cache_delta: (0, 0, 0),
                    }
                );
            }
        }
    }

    fn run_narrow_asymmetric_starvation_case(aliased_rank: usize) {
        let (mut config, manifest, frontend) = dual_catalog_fixture(2);
        config.limits.pages = 8;
        config.limits.snapshots = 4;
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let dual_ingress = Arc::new(DualModeIngress::new(router.clone(), 4, 16));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));
        let (ready_tx, ready_rx) = mpsc::channel::<()>();
        let aliases = [0..0, 5..8, 5..8, 5..8];
        let unrelated = vec![50u32; 70];
        let prefix = vec![65u32; 70];

        let mut threads = Vec::new();
        for rank in 0..4 {
            let r_cfg = config.clone();
            let r_fe = frontend.clone();
            let r_stop = stop.clone();
            let r_metrics = metrics.clone();
            let r_fleet = fleet_metrics.clone();
            let r_coord = coordinator.clone();
            let r_dual = dual_ingress.clone();
            let r_manifest = manifest.clone();
            let r_fabric = fabric.clone();
            let r_ready = ready_tx.clone();
            let r_aliases = aliases.clone();
            let r_unrelated = unrelated.clone();
            let r_prefix = prefix.clone();
            threads.push(thread::spawn(move || -> Result<u64> {
                let (_tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
                let (mut scheduler, dual_catalog_state) =
                    configure_dual_rank_scheduler(&r_cfg, &r_manifest, PolicyConfig::default())?;
                scheduler.share_snapshot_pages(&r_aliases)?;
                let mut worker =
                    new_dp_ep_worker(&r_cfg, &r_fe, &r_stop, &r_metrics, scheduler, rx, 16);
                worker.inputs = Some(crate::model::Inputs::new(&r_cfg, &r_manifest)?);
                worker.dual_catalog = dual_catalog_state;
                let warm_fabric = Arc::new(MockEpFabric::new(1, 1024));
                let mut warm_backend =
                    MockRankBackend::new(0, r_manifest.clone(), &r_cfg, warm_fabric, Vec::new());
                let warm = |worker: &mut Worker<'_>,
                            backend: &mut MockRankBackend,
                            tokens: Vec<u32>|
                 -> Result<()> {
                    let (w_inc, _w_stream) =
                        make_dual_incoming(plain_prompt(tokens, 1, None), r_metrics.clone());
                    worker.enqueue(vec![w_inc]);
                    let _ = worker.admit()?;
                    while worker.active_count() > 0 {
                        if let Some(plan) = worker.scheduler.plan_rank_local() {
                            let gi = crate::model::catalog::select_shape_with_drafts(
                                worker.config,
                                backend.manifest(),
                                plan.kind,
                                plan.batch_capacity,
                                plan.token_capacity,
                                plan.prefill_capacity(),
                                plan.packed_token_capacity,
                                plan.draft_tokens,
                                crate::execution::SamplingMode::General,
                            )?;
                            execute_active_single_phase(worker, backend, &r_coord, gi, &plan)?;
                        } else {
                            let step = plan_narrow_step(worker, backend, r_coord.catalog(), 0, 0)?;
                            let (gi, locked) = match step {
                                NarrowStep::Maintenance { graph_index, plan }
                                | NarrowStep::Resume { graph_index, plan }
                                | NarrowStep::Compute {
                                    graph_index, plan, ..
                                } => (graph_index, plan),
                                NarrowStep::SplitSpeculative { .. } => {
                                    unreachable!("fixture has no split speculative ladders")
                                }
                                NarrowStep::Idle => break,
                            };
                            let mat = worker.scheduler.materialize_locked_plan(&locked)?;
                            execute_active_single_phase(worker, backend, &r_coord, gi, &mat)?;
                        }
                        let _ = worker.publish()?;
                    }
                    Ok(())
                };
                if rank == aliased_rank {
                    warm(&mut worker, &mut warm_backend, r_unrelated)?;
                }
                warm(&mut worker, &mut warm_backend, r_prefix.clone())?;
                let probe_spec = plain_prompt(r_prefix, 250, None);
                let (probe_inc, _probe_stream) = make_dual_incoming(probe_spec, r_metrics.clone());
                let probe = worker.scheduler.plan_admission_with_core_parameters(
                    &probe_inc.spec(!r_cfg.speculative_widths.is_empty()),
                    &probe_inc.prompt.core_parameters,
                )?;
                let st = worker.scheduler.stats();
                assert!(
                    probe.has_prefix_hit() && probe.resident_tokens() == 70,
                    "rank {rank} missing warmed prefix: hit={} resident={} stats={st:?}",
                    probe.has_prefix_hit(),
                    probe.resident_tokens()
                );
                if rank == aliased_rank {
                    assert_eq!(st.snapshot_backing_pages, 3);
                    assert_eq!(st.free_pages, 3);
                } else {
                    assert_eq!(st.snapshot_backing_pages, 0);
                    assert_eq!(st.free_pages, 7);
                }
                r_fleet.update_worker(rank, &worker, r_coord.mode() == ExecutionMode::Narrow);
                let _ = r_ready.send(());
                let mut backend =
                    MockRankBackend::new(rank, r_manifest, &r_cfg, r_fabric, Vec::new());
                backend.next_fence = warm_backend.next_fence;
                let res = run_dp_ep_rank_with_ingress(
                    rank,
                    &mut worker,
                    &mut backend,
                    &r_coord,
                    &r_fleet,
                    Some(&r_dual),
                );
                if let Err(err) = &res {
                    r_coord.abort(err.clone());
                }
                res?;
                Ok(worker.scheduler.stats().preemptions)
            }));
        }
        drop(ready_tx);
        for _ in 0..4 {
            ready_rx.recv().expect("rank thread failed during warmup");
        }

        let (inc, mut stream) = make_dual_incoming(plain_prompt(prefix, 250, None), metrics);
        dual_ingress.try_enqueue(vec![inc]).unwrap();
        coordinator.wake_all();

        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let mut generated = 0usize;
        let mut finished = false;
        while std::time::Instant::now() < deadline {
            if let Some(err) = coordinator.is_aborted() {
                stop.store(true, Ordering::Release);
                coordinator.wake_all();
                for h in threads {
                    let _ = h.join();
                }
                panic!(
                    "aliased_rank={aliased_rank} aborted after {generated} tokens: {err:?}"
                );
            }
            match stream.events.try_recv() {
                Ok(GenerationEvent::Token(_) | GenerationEvent::LogprobToken(_)) => {
                    generated += 1;
                }
                Ok(GenerationEvent::Finished { .. }) => {
                    finished = true;
                    break;
                }
                Ok(_) => {}
                Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                    thread::sleep(Duration::from_millis(1));
                }
                Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => break,
            }
        }
        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        if !finished {
            coordinator.abort("test timeout abort".into());
        }
        let preemptions: Vec<Result<u64>> = threads.into_iter().map(|h| h.join().unwrap()).collect();
        assert!(
            finished && generated == 250,
            "aliased_rank={aliased_rank} expected 250 tokens (finished={finished}, generated={generated}, aborted={:?}, preemptions={preemptions:?})",
            coordinator.is_aborted()
        );
        let counts: Vec<u64> = preemptions.into_iter().map(|r| r.unwrap()).collect();
        assert!(
            counts[0] >= 1 && counts.iter().all(|&c| c == counts[0]),
            "aliased_rank={aliased_rank} expected unanimous nonzero preemption counts across all ranks, got {counts:?}"
        );
        let restore_ranks: std::collections::BTreeSet<usize> = fabric
            .launches()
            .into_iter()
            .filter(|(_, _, kind, _, _)| *kind == GraphKind::Restore)
            .map(|(rank, _, _, _, _)| rank)
            .collect();
        assert_eq!(
            restore_ranks.len(),
            4,
            "aliased_rank={aliased_rank} expected initial unanimous Restore across all 4 ranks, got {restore_ranks:?}"
        );
        assert_eq!(coordinator.is_aborted().map(|e| e.to_string()), None);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn narrow_asymmetric_reservation_starvation_on_leader_preempts_in_lockstep() {
        run_narrow_asymmetric_starvation_case(0);
    }

    #[test]
    fn narrow_asymmetric_reservation_starvation_on_peer_preempts_in_lockstep() {
        run_narrow_asymmetric_starvation_case(1);
    }

    fn run_narrow_asymmetric_terminal_snapshot_order_case(len_a: usize, len_b: usize) {
        struct RecordingBackend {
            inner: MockRankBackend,
            snapshot_ns: u64,
            prefills: Arc<Mutex<Vec<(usize, i64)>>>,
        }

        impl RankBackend for RecordingBackend {
            fn manifest(&self) -> &ExecutionManifest {
                self.inner.manifest()
            }
            fn next_fence(&self) -> Result<Fence> {
                self.inner.next_fence()
            }
            fn outstanding(&self) -> usize {
                self.inner.outstanding()
            }
            fn submit_step(
                &mut self,
                graph_index: usize,
                uploads: &[Upload<'_>],
                requires_empty_queue: bool,
                blocks_following: bool,
            ) -> Result<Option<Fence>> {
                let kind = self.inner.manifest().graphs[graph_index].kind;
                if kind.is_prefill() {
                    let read_i32s = |name: &str| -> Vec<i32> {
                        uploads
                            .iter()
                            .find(|u| u.buffer == name && u.offset == 0)
                            .map(|u| {
                                u.bytes
                                    .chunks_exact(4)
                                    .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                                    .collect()
                            })
                            .unwrap_or_default()
                    };
                    let live_rows = read_i32s("live_rows")
                        .first()
                        .copied()
                        .unwrap_or(0)
                        .max(0) as usize;
                    let slots = read_i32s("row_slot_ids");
                    let qlens = read_i32s("query_lengths");
                    let tokens: Vec<i64> = uploads
                        .iter()
                        .find(|u| u.buffer == "token_ids" && u.offset == 0)
                        .map(|u| {
                            u.bytes
                                .chunks_exact(8)
                                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                                .collect()
                        })
                        .unwrap_or_default();
                    let mut offset = 0usize;
                    let mut log = self.prefills.lock().unwrap();
                    for row in 0..live_rows {
                        let slot = slots[row] as usize;
                        let first_tok = tokens.get(offset).copied().unwrap_or(-1);
                        log.push((slot, first_tok));
                        offset += qlens.get(row).copied().unwrap_or(0).max(0) as usize;
                    }
                }
                self.inner.submit_step(
                    graph_index,
                    uploads,
                    requires_empty_queue,
                    blocks_following,
                )
            }
            fn poll(&mut self) -> Result<Option<FrameCompletion>> {
                let mut done = self.inner.poll()?;
                if let Some(comp) = done.as_mut()
                    && self.inner.manifest().graphs[comp.graph_index].kind == GraphKind::Snapshot
                {
                    comp.timing.gpu_ns[0] = Some(self.snapshot_ns);
                }
                Ok(done)
            }
            fn park(&self) -> bool {
                self.inner.park()
            }
        }

        let (mut config, manifest, frontend) = dual_catalog_fixture(2);
        config.limits.pages = 16;
        config.limits.snapshots = 3;
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let dual_ingress = Arc::new(DualModeIngress::new(router.clone(), 4, 16));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));
        let prefill_logs: Vec<Arc<Mutex<Vec<(usize, i64)>>>> =
            (0..4).map(|_| Arc::new(Mutex::new(Vec::new()))).collect();
        let (done_tx, done_rx) = mpsc::channel::<(usize, Result<()>)>();

        for rank in 0..4 {
            let (_tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
            let r_cfg = config.clone();
            let r_fe = frontend.clone();
            let r_stop = stop.clone();
            let r_metrics = metrics.clone();
            let r_fleet = fleet_metrics.clone();
            let r_coord = coordinator.clone();
            let r_dual = dual_ingress.clone();
            let r_manifest = manifest.clone();
            let r_fabric = fabric.clone();
            let r_prefills = prefill_logs[rank].clone();
            let r_done = done_tx.clone();
            thread::spawn(move || {
                let res = (|| -> Result<()> {
                    let (mut scheduler, dual_catalog_state) =
                        configure_dual_rank_scheduler(&r_cfg, &r_manifest, PolicyConfig::default())?;
                    if rank == 0 {
                        scheduler.share_snapshot_pages(&[0..0, 0..0, 0..0])?;
                    } else {
                        scheduler.share_snapshot_pages(&[0..16, 0..16, 0..16])?;
                    }
                    let mut worker =
                        new_dp_ep_worker(&r_cfg, &r_fe, &r_stop, &r_metrics, scheduler, rx, 16);
                    worker.inputs = Some(crate::model::Inputs::new(&r_cfg, &r_manifest)?);
                    worker.dual_catalog = dual_catalog_state;
                    r_fleet.update_worker(rank, &worker, r_coord.mode() == ExecutionMode::Narrow);
                    let mut backend = RecordingBackend {
                        inner: MockRankBackend::new(rank, r_manifest, &r_cfg, r_fabric, Vec::new()),
                        snapshot_ns: 1_000,
                        prefills: r_prefills,
                    };
                    run_dp_ep_rank_with_ingress(
                        rank,
                        &mut worker,
                        &mut backend,
                        &r_coord,
                        &r_fleet,
                        Some(&r_dual),
                    )
                })();
                if let Err(err) = &res {
                    r_coord.abort(err.clone());
                }
                let _ = r_done.send((rank, res));
            });
        }
        drop(done_tx);

        let wait_stream = |stream: &mut super::super::Generation| -> Result<usize> {
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            let mut count = 0usize;
            while std::time::Instant::now() < deadline {
                if let Some(err) = coordinator.is_aborted() {
                    return Err(err);
                }
                match stream.events.try_recv() {
                    Ok(GenerationEvent::Token(_) | GenerationEvent::LogprobToken(_)) => count += 1,
                    Ok(GenerationEvent::Finished { .. }) => return Ok(count),
                    Ok(_) => {}
                    Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                        thread::sleep(Duration::from_millis(1));
                    }
                    Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                        return Err("stream disconnected before Finished".into());
                    }
                }
            }
            Err("timed out waiting for stream completion".into())
        };

        // Warm one short request so rank 0 discovers the low measured Snapshot duration.
        let (warm_inc, mut warm_stream) =
            make_dual_incoming(plain_prompt(vec![90; 16], 1, None), metrics.clone());
        dual_ingress.try_enqueue(vec![warm_inc]).unwrap();
        coordinator.wake_all();
        assert_eq!(wait_stream(&mut warm_stream).unwrap(), 1);

        let mut pa = plain_prompt(vec![65; len_a], 35, None);
        pa.reasoning_cut = Some(dual_budget_cut(vec![126], 4));
        let mut pb = plain_prompt(vec![66; len_b], 35, None);
        pb.reasoning_cut = Some(dual_budget_cut(vec![126], 4));
        let (inc_a, mut stream_a) = make_dual_incoming(pa, metrics.clone());
        let (inc_b, mut stream_b) = make_dual_incoming(pb, metrics);
        dual_ingress.try_enqueue(vec![inc_a, inc_b]).unwrap();
        coordinator.wake_all();

        let ra = wait_stream(&mut stream_a);
        let rb = wait_stream(&mut stream_b);
        stop.store(true, Ordering::Release);
        coordinator.wake_all();

        let join_deadline = std::time::Instant::now() + Duration::from_secs(3);
        let mut exited = Vec::new();
        while exited.len() < 4 {
            let rem = join_deadline.saturating_duration_since(std::time::Instant::now());
            if rem.is_zero() {
                break;
            }
            match done_rx.recv_timeout(rem) {
                Ok(entry) => exited.push(entry),
                Err(_) => break,
            }
        }
        let hung_ranks = 4 - exited.len();
        let observed: Vec<Vec<(usize, i64)>> = prefill_logs
            .iter()
            .map(|l| l.lock().unwrap().clone())
            .collect();
        assert_eq!(
            hung_ranks,
            0,
            "ranks stranded after exit: ra={ra:?} rb={rb:?} aborted={:?} observed={observed:?}",
            coordinator.is_aborted()
        );
        assert_eq!(ra.unwrap(), 39);
        assert_eq!(rb.unwrap(), 39);
        for (rank, res) in exited {
            res.unwrap_or_else(|err| panic!("rank {rank} exited with error: {err:?}"));
        }
        for rank in 1..4 {
            assert_eq!(
                observed[rank], observed[0],
                "rank {rank} prefill slot/token sequence diverged from rank 0: {observed:?}"
            );
        }
        let snap_counts: Vec<usize> = (0..4)
            .map(|r| {
                fabric
                    .launches()
                    .into_iter()
                    .filter(|(rank, _, kind, _, _)| *rank == r && *kind == GraphKind::Snapshot)
                    .count()
            })
            .collect();
        assert!(
            snap_counts[0] >= 2 && snap_counts[1..].iter().all(|&c| c == 0),
            "expected asymmetric terminal Snapshot capture on rank 0 only, got {snap_counts:?}"
        );
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn narrow_asymmetric_terminal_snapshot_preserves_parked_order_for_equal_lengths() {
        run_narrow_asymmetric_terminal_snapshot_order_case(32, 32);
    }

    #[test]
    fn narrow_asymmetric_terminal_snapshot_preserves_parked_order_for_mismatched_lengths() {
        run_narrow_asymmetric_terminal_snapshot_order_case(32, 50);
    }

    #[test]
    fn narrow_execute_step_prepare_barrier_prevents_stranding_peer_in_collective() {
        let (config, manifest, frontend) = dual_catalog_fixture(2);
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let locked_step = Arc::new(Mutex::new(None));
        let ready = Arc::new(std::sync::Barrier::new(4));
        let (done_tx, done_rx) = mpsc::channel::<(usize, Result<(bool, bool)>)>();

        for rank in 0..4 {
            let r_cfg = config.clone();
            let r_fe = frontend.clone();
            let r_mf = manifest.clone();
            let r_metrics = metrics.clone();
            let r_coord = coordinator.clone();
            let r_fabric = fabric.clone();
            let r_step = locked_step.clone();
            let r_ready = ready.clone();
            let r_done = done_tx.clone();
            thread::spawn(move || {
                let stop = AtomicBool::new(false);
                let (_tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(4);
                let (scheduler, dual_cat) =
                    configure_dual_rank_scheduler(&r_cfg, &r_mf, PolicyConfig::default()).unwrap();
                let mut worker = new_dp_ep_worker(&r_cfg, &r_fe, &stop, &r_metrics, scheduler, rx, 4);
                worker.inputs = Some(crate::model::Inputs::new(&r_cfg, &r_mf).unwrap());
                worker.dual_catalog = dual_cat;
                let prompt_len = if rank == 0 { 64 } else { 32 };
                let (inc, _stream) = make_dual_incoming(
                    plain_prompt(vec![65; prompt_len], 4, None),
                    r_metrics.clone(),
                );
                worker.enqueue(vec![inc]);
                let _ = worker.admit().unwrap();
                // Run rank-local Init independently so all ranks sit at RequestPhase::Prefill.
                let local_fabric = Arc::new(MockEpFabric::new(1, 1024));
                let mut init_backend =
                    MockRankBackend::new(0, r_mf.clone(), &r_cfg, local_fabric, Vec::new());
                let init_plan = worker.scheduler.plan_rank_local_maintenance().unwrap();
                let init_gi = crate::model::catalog::select_shape_with_drafts(
                    worker.config,
                    init_backend.manifest(),
                    init_plan.kind,
                    init_plan.batch_capacity,
                    init_plan.token_capacity,
                    init_plan.prefill_capacity(),
                    init_plan.packed_token_capacity,
                    init_plan.draft_tokens,
                    crate::execution::SamplingMode::General,
                )
                .unwrap();
                execute_active_single_phase(&mut worker, &mut init_backend, &r_coord, init_gi, &init_plan)
                    .unwrap();
                let mut backend =
                    MockRankBackend::new(rank, r_mf, &r_cfg, r_fabric, Vec::new());
                backend.next_fence = init_backend.next_fence;
                if rank == 0 {
                    let step =
                        plan_narrow_step(&worker, &backend, r_coord.catalog(), 0, 0).unwrap();
                    *r_step.lock().unwrap() = Some(step);
                }
                r_ready.wait();
                let step = r_step.lock().unwrap().clone().unwrap();
                let res = execute_narrow_step(rank, &mut worker, &mut backend, &r_coord, None, step);
                let _ = r_done.send((rank, res));
            });
        }
        drop(done_tx);

        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        let mut results = Vec::new();
        while results.len() < 4 {
            let rem = deadline.saturating_duration_since(std::time::Instant::now());
            results.push(
                done_rx
                    .recv_timeout(rem)
                    .expect("rank stranded in execute_narrow_step despite prepare barrier"),
            );
        }
        for (rank, res) in results {
            assert!(res.is_err(), "rank {rank} unexpectedly succeeded on divergent step");
        }
        assert!(
            fabric.launches().is_empty(),
            "no rank may invoke backend.submit_step when pre-submit staging fails: {:?}",
            fabric.launches()
        );
        assert!(coordinator.is_aborted().is_some());
    }

    #[test]
    fn narrow_leaving_coordinated_preemption_flushes_deferred_pressure() {
        let (mut config, manifest, frontend) = dual_catalog_fixture(2);
        config.limits.pages = 8;
        config.limits.snapshots = 4;
        let stop = AtomicBool::new(false);
        let (_tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(8);
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = DpEpCoordinator::new(catalog);
        let (mut scheduler, dual_cat) =
            configure_dual_rank_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
        scheduler.share_snapshot_pages(&[0..0, 5..8, 5..8, 5..8]).unwrap();
        let mut worker = new_dp_ep_worker(&config, &frontend, &stop, &metrics, scheduler, rx, 8);
        worker.inputs = Some(crate::model::Inputs::new(&config, &manifest).unwrap());
        worker.dual_catalog = dual_cat;
        let local_fabric = Arc::new(MockEpFabric::new(1, 1024));
        let mut backend = MockRankBackend::new(0, manifest, &config, local_fabric, Vec::new());

        let step_once = |worker: &mut Worker<'_>, backend: &mut MockRankBackend| {
            let (gi, plan) = if let Some(plan) = worker.scheduler.plan_rank_local() {
                let gi = crate::model::catalog::select_shape_with_drafts(
                    worker.config,
                    backend.manifest(),
                    plan.kind,
                    plan.batch_capacity,
                    plan.token_capacity,
                    plan.prefill_capacity(),
                    plan.packed_token_capacity,
                    plan.draft_tokens,
                    crate::execution::SamplingMode::General,
                )
                .unwrap();
                (gi, plan)
            } else {
                let step = plan_narrow_step(worker, backend, coordinator.catalog(), 0, 0).unwrap();
                let (gi, locked) = match step {
                    NarrowStep::Maintenance { graph_index, plan }
                    | NarrowStep::Resume { graph_index, plan }
                    | NarrowStep::Compute {
                        graph_index, plan, ..
                    } => (graph_index, plan),
                    NarrowStep::SplitSpeculative { .. } => {
                        unreachable!("fixture has no split speculative ladders")
                    }
                    NarrowStep::Idle => panic!("unexpected Idle while warming/stepping"),
                };
                let mat = worker.scheduler.materialize_locked_plan(&locked).unwrap();
                (gi, mat)
            };
            execute_active_single_phase(worker, backend, &coordinator, gi, &plan).unwrap();
        };
        let prefix = vec![65u32; 70];
        for tokens in [vec![50u32; 70], prefix.clone()] {
            let (inc, _stream) = make_dual_incoming(plain_prompt(tokens, 1, None), metrics.clone());
            worker.enqueue(vec![inc]);
            let _ = worker.admit().unwrap();
            while worker.active_count() > 0 {
                step_once(&mut worker, &mut backend);
                let _ = worker.publish().unwrap();
            }
        }
        worker.scheduler.set_coordinated_preemption(true).unwrap();
        let (inc, _stream) = make_dual_incoming(plain_prompt(prefix, 250, None), metrics.clone());
        worker.enqueue(vec![inc]);
        let _ = worker.admit().unwrap();
        loop {
            let pressure = worker.scheduler.inspect_reservation_pressure().unwrap();
            if pressure.starved {
                break;
            }
            step_once(&mut worker, &mut backend);
        }
        assert_eq!(worker.scheduler.stats().preemptions, 0);
        assert_eq!(worker.scheduler.newest_preemptable_decode_slot(), Some(0));
        worker.scheduler.set_coordinated_preemption(false).unwrap();
        assert_eq!(worker.scheduler.stats().preemptions, 1);
    }

    #[test]
    fn dp4_ep4_serves_128_and_256_lanes_per_rank_across_wide_slots() {
        for lanes_per_rank in [128usize, 256] {
            let world_size = 4usize;
            let mut config = ModelConfig {
                completion_token_capacity: 8,
                max_top_logprobs: 0,
                logprob_token_id_capacity: 0,
                prepared_sequence_tokens: 256,
                contract: testing::metadata(),
                identity: [53; 32],
                model_id: "dpep-wide-lanes".into(),
                limits: SchedulerLimits {
                    request_slots: lanes_per_rank,
                    max_active: lanes_per_rank,
                    max_sequence_tokens: 256,
                    prefill_chunk_size: 256,
                    pages: (lanes_per_rank as u32) * 2,
                    snapshots: 8,
                },
                eos_token_ids: vec![256],
                sampling_ranges: SamplingRanges::default(),
                sampling_defaults: SamplingParameters::default(),
                max_new_tokens: 8,
                speculative_widths: vec![1, 8],
                speculative_fixed_width: None,
                speculative_token_capacity: lanes_per_rank * 8,
                decode_weight_bytes: 0,
                parallelism: ParallelismContract::DpEp {
                    world_size,
                    ep_hetero_recv_tokens: lanes_per_rank * 32,
                    ep_max_local_tokens: lanes_per_rank * 8,
                    dp_ep_narrow_max_fleet_concurrency: 0,
                },
            };
            config.contract.vocabulary = 260;
            config.contract.input_vocabulary = 260;
            config.contract.graphs.retain(|g| {
                g.kind != crate::model::contract::GraphOperation::Speculative
                    || matches!(g.graph.split('-').nth(2), Some("1") | Some("8"))
            });
            let extra: Vec<_> = config
                .contract
                .graphs
                .iter()
                .filter(|g| {
                    g.graph.split('-').nth(1) == Some("4")
                        && matches!(
                            g.kind,
                            crate::model::contract::GraphOperation::Init
                                | crate::model::contract::GraphOperation::Restore
                                | crate::model::contract::GraphOperation::Snapshot
                                | crate::model::contract::GraphOperation::Resume
                                | crate::model::contract::GraphOperation::Decode
                                | crate::model::contract::GraphOperation::Speculative
                        )
                })
                .cloned()
                .map(|mut g| {
                    let parts: Vec<_> = g.graph.split('-').collect();
                    g.graph = format!("{}-{lanes_per_rank}-{}", parts[0], parts[2]);
                    g
                })
                .collect();
            config.contract.graphs.extend(extra);
            let mut manifest = testing::manifest(&config);
            for (idx, g) in manifest.graphs.iter_mut().enumerate() {
                g.handle = idx + 1;
            }
            manifest.validate().unwrap();
            let (_, _, frontend) = dp_ep_test_config_and_manifest();
            let config = Arc::new(config);
            let frontend = Arc::new(frontend);
            let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
            let coordinator = Arc::new(DpEpCoordinator::new(catalog));
            let router = Arc::new(DpRouter::new(world_size, lanes_per_rank));
            let fabric = Arc::new(MockEpFabric::new(world_size, lanes_per_rank * 32));
            let metrics = Arc::new(super::super::super::metrics::Metrics::with_request_capacity(
                config.limits.pages * world_size as u32,
                config.contract.cache.page_tokens,
                0,
                config.completion_token_capacity,
                config.limits.request_capacity(),
            ));
            let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), world_size));
            let stop = Arc::new(AtomicBool::new(false));
            let mut senders = Vec::with_capacity(world_size);
            let mut threads = Vec::with_capacity(world_size);
            for rank in 0..world_size {
                let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(lanes_per_rank + 16);
                senders.push(tx);
                let cfg = config.clone();
                let fe = frontend.clone();
                let st = stop.clone();
                let m = metrics.clone();
                let fm = fleet_metrics.clone();
                let coord = coordinator.clone();
                let fab = fabric.clone();
                let man = manifest.clone();
                threads.push(thread::spawn(move || {
                    let scheduler =
                        configure_rank_scheduler(&cfg, &man, PolicyConfig::default()).unwrap();
                    let mut worker =
                        new_dp_ep_worker(&cfg, &fe, &st, &m, scheduler, rx, lanes_per_rank + 16);
                    worker.inputs = Some(crate::model::Inputs::new(&cfg, &man).unwrap());
                    let mut backend = MockRankBackend::new(rank, man, &cfg, fab, vec![65, 66, 256]);
                    let res = run_dp_ep_rank(rank, &mut worker, &mut backend, &coord, &fm);
                    if let Err(err) = &res {
                        coord.abort(err.clone());
                    }
                    res
                }));
            }
            let total_requests = lanes_per_rank * world_size;
            let mut receivers = Vec::with_capacity(total_requests);
            for i in 0..total_requests {
                let prompt = plain_prompt(vec![65 + (i % 180) as u32, (i / 180) as u32 + 1, 70, 71], 2, None);
                let (rank, guard) = router.route(&prompt.tokens);
                let (inc, gen_handle) = make_incoming(prompt, metrics.clone(), guard);
                senders[rank].send(vec![inc]).unwrap();
                receivers.push(gen_handle);
            }
            coordinator.wake_all();
            for mut handle in receivers {
                let mut done = false;
                while let Some(ev) = handle.events.blocking_recv() {
                    match ev {
                        GenerationEvent::Finished { generated_tokens, .. } => {
                            assert_eq!(generated_tokens, 2);
                            done = true;
                            break;
                        }
                        GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => {
                            panic!("unexpected wide DP-EP failure (lanes={lanes_per_rank}): {e}");
                        }
                        _ => {}
                    }
                }
                assert!(done, "request stream ended early (lanes={lanes_per_rank})");
            }
            stop.store(true, Ordering::Release);
            drop(senders);
            coordinator.wake_all();
            for t in threads {
                t.join().unwrap().unwrap();
            }
        }
    }

    /// Dual-catalog DP4-EP4 fixture with split-only multi-token speculation and packed
    /// grammar masks across both Wide (`B in {1, 2, 4}`) and Narrow (`B in {1, 2}`) families
    /// and zero fused multi-token speculative graphs.
    fn dual_catalog_split_only_fixture(
        narrow_lanes: usize,
    ) -> (ModelConfig, ExecutionManifest, Frontend) {
        use crate::execution::{BufferDescriptor, Dtype, InputBinding};
        use crate::model::contract::{InputIndexing, ValueBinding, ValueSource};

        let (mut config, mut manifest, frontend) = dual_catalog_fixture(narrow_lanes);
        // Strip all fused multi-token speculative graphs from both families.
        manifest
            .graphs
            .retain(|g| !(g.kind == GraphKind::Speculative && g.token_capacity > 1));
        config
            .contract
            .graphs
            .retain(|gc| manifest.graphs.iter().any(|g| g.name == gc.graph));

        let slots = manifest.request_capacity();
        let words = config.contract.vocabulary.div_ceil(32);
        let mut next_addr = manifest
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap()
            .next_multiple_of(4096);
        let mut next_host = manifest.input_frame_bytes.next_multiple_of(8);
        let mut add_buf =
            |name: &str, dtype: Dtype, shape: Vec<usize>, host: bool| -> Option<InputBinding> {
                let mut strides = vec![1usize; shape.len()];
                for i in (0..shape.len().saturating_sub(1)).rev() {
                    strides[i] = strides[i + 1] * shape[i + 1];
                }
                let nbytes = shape.iter().product::<usize>() * dtype.size();
                manifest.buffers.push(BufferDescriptor {
                    name: name.into(),
                    address: next_addr,
                    nbytes,
                    dtype,
                    shape,
                    strides,
                });
                next_addr = (next_addr + nbytes).next_multiple_of(4096);
                if host {
                    let offset = next_host.next_multiple_of(dtype.size());
                    next_host = (offset + nbytes).next_multiple_of(8);
                    manifest.input_frame_bytes = next_host;
                    Some(InputBinding {
                        buffer_name: name.into(),
                        host_offset: offset,
                        nbytes,
                    })
                } else {
                    None
                }
            };
        let prefix_binding =
            add_buf("speculative_prefix_limits", Dtype::Int32, vec![slots], true).unwrap();
        let _ = add_buf("proposal_confidence", Dtype::Float32, vec![2, slots, 7], false);
        let _ = add_buf("packed_grammar_drafts", Dtype::Int32, vec![slots, 7], false);
        let mask_binding =
            add_buf("packed_grammar_mask", Dtype::Int32, vec![slots, 8, words], true).unwrap();

        let template_for = |batch: usize| {
            let g = manifest
                .graphs
                .iter()
                .find(|g| {
                    !g.is_narrow()
                        && g.kind == GraphKind::Speculative
                        && g.batch_capacity == batch
                        && g.token_capacity == 1
                })
                .unwrap()
                .clone();
            let sem = config.contract.graph(&g.name).unwrap().clone();
            (g, sem)
        };
        let add_split_family = |manifest: &mut ExecutionManifest,
                                config: &mut ModelConfig,
                                prefix: &str,
                                batch: usize,
                                verify_budgets: &[usize],
                                tpl: &crate::execution::GraphDescriptor,
                                tpl_sem: &crate::model::contract::GraphContract| {
            let make_bindings = |with_mask: bool| {
                let mut b: Vec<_> = tpl
                    .input_bindings
                    .iter()
                    .filter(|b| b.buffer_name != "query_lengths")
                    .cloned()
                    .collect();
                b.push(prefix_binding.clone());
                if with_mask {
                    b.push(mask_binding.clone());
                }
                b
            };
            let make_sem = |name: String| {
                let mut s = tpl_sem.clone();
                s.graph = name;
                s.inputs.retain(|i| i.source != ValueSource::QueryLength);
                s.inputs.push(ValueBinding {
                    buffer: "speculative_prefix_limits".into(),
                    source: ValueSource::SpeculativePrefixLimit,
                    indexing: InputIndexing::SubmissionRow,
                    value_offset: 0,
                    padding: 0,
                    tensor: String::new(),
                    parameter: String::new(),
                });
                s
            };
            let prop_name = format!("{prefix}packed-proposal{batch}x8-drafts7");
            let mut prop = tpl.clone();
            prop.name = prop_name.clone();
            prop.batch_capacity = batch;
            prop.token_capacity = 8;
            prop.draft_tokens = 7;
            prop.packed_token_capacity = batch;
            prop.confidence_width = 7;
            prop.input_bindings = make_bindings(false);
            manifest.graphs.push(prop);
            config.contract.graphs.push(make_sem(prop_name));

            for &packed in verify_budgets {
                let ver_name =
                    format!("{prefix}packed-verify{batch}x8-drafts7-tokens{packed}");
                let mut ver = tpl.clone();
                ver.name = ver_name.clone();
                ver.batch_capacity = batch;
                ver.token_capacity = 8;
                ver.draft_tokens = 7;
                ver.packed_token_capacity = packed;
                ver.confidence_width = 0;
                ver.input_bindings = make_bindings(true);
                manifest.graphs.push(ver);
                config.contract.graphs.push(make_sem(ver_name));
            }
        };

        let (tpl1, sem1) = template_for(1);
        let (tpl2, sem2) = template_for(2);
        let (tpl4, sem4) = template_for(4);
        add_split_family(&mut manifest, &mut config, "", 1, &[2, 4, 8], &tpl1, &sem1);
        add_split_family(&mut manifest, &mut config, "", 2, &[4, 8, 16], &tpl2, &sem2);
        add_split_family(&mut manifest, &mut config, "", 4, &[8, 16, 32], &tpl4, &sem4);
        add_split_family(
            &mut manifest,
            &mut config,
            "narrow-",
            1,
            &[2, 4, 8],
            &tpl1,
            &sem1,
        );
        add_split_family(
            &mut manifest,
            &mut config,
            "narrow-",
            2,
            &[4, 8, 16],
            &tpl2,
            &sem2,
        );
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        crate::model::catalog::validate(&config, &manifest).unwrap();
        (config, manifest, frontend)
    }

    #[test]
    fn dp4_ep4_dual_catalog_split_only_packed_grammar_narrow_and_wide_burst() {
        let (config, manifest, frontend) = dual_catalog_split_only_fixture(2);
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let mut grammar_target: Vec<u32> = b"{\"status\":\"ok\"}"
            .iter()
            .map(|&b| b as u32)
            .collect();
        grammar_target.push(256);
        let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) =
            spawn_dual_mode_cluster(
                config.clone(),
                manifest,
                frontend,
                fabric.clone(),
                grammar_target,
            );
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        // Phase A: Narrow C1 plain split speculative decode (uses both tokens2 and tokens8).
        let (inc_plain, stream_plain) =
            make_dual_incoming(plain_prompt(vec![65, 66, 67, 68], 14, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc_plain]).unwrap();
        coordinator.wake_all();
        let (plain_toks, _, _, _) = drain_generation(stream_plain);
        assert_eq!(plain_toks.len(), 14);
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);
        let phase_a_launches = fabric.launches();
        assert!(
            phase_a_launches
                .iter()
                .any(|(_, name, _, is_narrow, _)| *is_narrow && name == "narrow-packed-proposal1x8-drafts7"),
            "expected narrow-packed-proposal1x8-drafts7 launches"
        );
        assert!(
            phase_a_launches
                .iter()
                .any(|(_, name, _, _, _)| name == "narrow-packed-verify1x8-drafts7-tokens2"),
            "low-confidence narrow split round must select tokens2 verifier"
        );
        assert!(
            phase_a_launches
                .iter()
                .any(|(_, name, _, _, _)| name == "narrow-packed-verify1x8-drafts7-tokens8"),
            "high-confidence narrow split round must select tokens8 verifier"
        );
        assert!(
            phase_a_launches.iter().all(|(_, _, kind, is_narrow, _)| {
                *is_narrow
                    || matches!(
                        kind,
                        GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot
                    )
            }),
            "Phase A Narrow C1 must never execute Wide compute graphs"
        );

        // Phase B: Narrow C1 strict JSON-schema multi-token packed-grammar decode.
        fabric.clear_launches();
        let tok = byte_tokenizer();
        let compiler =
            GrammarCompiler::new(&tok, config.contract.vocabulary, &[256], &[]).unwrap();
        let schema = json!({
            "type": "object",
            "properties": { "status": { "const": "ok" } },
            "required": ["status"],
            "additionalProperties": false
        });
        let matcher_narrow = compiler.compile_json_schema(&schema).unwrap();
        let (inc_gram, stream_gram) = make_dual_incoming(
            plain_prompt(vec![70, 71, 72, 73], 32, Some(matcher_narrow)),
            metrics.clone(),
        );
        dual_ingress.try_enqueue(vec![inc_gram]).unwrap();
        coordinator.wake_all();
        let (gram_toks, _, gram_reason, _) = drain_generation(stream_gram);
        assert_eq!(gram_reason, "stop");
        let gram_out: String = gram_toks
            .iter()
            .filter(|&&t| t < 256)
            .map(|&t| t as u8 as char)
            .collect();
        assert_eq!(gram_out, "{\"status\":\"ok\"}");
        assert_eq!(gram_toks.last().copied(), Some(256));
        assert!(
            fabric.multi_token_grammar_verifies.load(Ordering::Relaxed) >= 4,
            "Narrow packed-grammar split verify must emit multiple grammar tokens per round on all 4 ranks"
        );
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        // Phase C: Narrow -> Wide burst escalation (> narrow_lanes = 2) mixing plain +
        // strict JSON-schema requests, leaving at least one rank zero-live on split verify.
        fabric.clear_launches();
        let before_wide_gram = fabric.multi_token_grammar_verifies.load(Ordering::Relaxed);
        let mut burst_in = Vec::new();
        let mut burst_streams = Vec::new();
        // 3 requests routed across 4 ranks guarantees at least 1 zero-live idle rank during Wide split waves.
        for i in 0..3u32 {
            let prompt: Vec<u32> = (0..10).map(|k| 80 + i * 17 + (k % 7)).collect();
            let matcher = (i == 0).then(|| compiler.compile_json_schema(&schema).unwrap());
            let max_new = if i == 0 { 32 } else { 14 };
            let (inc, stream) =
                make_dual_incoming(plain_prompt(prompt, max_new, matcher), metrics.clone());
            burst_in.push(inc);
            burst_streams.push((i == 0, stream));
        }
        // Enqueue 3 independent requests before waking so queued_items (3) > narrow_lanes (2)
        // triggers immediate Narrow -> Wide escalation while distributing across multiple ranks
        // and leaving at least 1 zero-live idle rank during Wide split waves.
        for inc in burst_in {
            dual_ingress.try_enqueue(vec![inc]).unwrap();
        }
        coordinator.wake_all();
        for (is_gram, stream) in burst_streams {
            let (toks, _, reason, _) = drain_generation(stream);
            if is_gram {
                assert_eq!(reason, "stop");
                let out: String = toks
                    .iter()
                    .filter(|&&t| t < 256)
                    .map(|&t| t as u8 as char)
                    .collect();
                assert_eq!(out, "{\"status\":\"ok\"}");
                assert_eq!(toks.last().copied(), Some(256));
            } else {
                assert_eq!(toks.len(), 14);
            }
        }
        let wide_launches = fabric.launches();
        assert!(
            wide_launches
                .iter()
                .any(|(_, name, _, is_narrow, _)| !*is_narrow && name.starts_with("packed-proposal")),
            "Wide burst must execute wide packed-proposal* graphs"
        );
        assert!(
            wide_launches
                .iter()
                .any(|(_, name, _, is_narrow, _)| !*is_narrow && name.starts_with("packed-verify")),
            "Wide burst must execute wide packed-verify* graphs"
        );
        assert!(
            fabric.multi_token_grammar_verifies.load(Ordering::Relaxed) > before_wide_gram,
            "Wide split verify must emit multi-token packed-grammar sequences"
        );
        assert!(
            wide_launches
                .iter()
                .any(|(_, name, _, is_narrow, live)| !*is_narrow && *live == 0 && name == "speculative1x1"),
            "Heterogeneous Wide split verify (`ep_max_local_tokens = 1024`) must use zero-live FullMainOnly anchor on idle ranks"
        );

        // Phase D: Wide -> Narrow clean idle re-entry + post-reentry Narrow split decode.
        for _ in 0..200 {
            if coordinator.mode() == ExecutionMode::Narrow {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);
        fabric.clear_launches();
        let (inc_post, stream_post) =
            make_dual_incoming(plain_prompt(vec![95, 96, 97, 98], 10, None), metrics.clone());
        dual_ingress.try_enqueue(vec![inc_post]).unwrap();
        coordinator.wake_all();
        let (post_toks, _, _, _) = drain_generation(stream_post);
        assert_eq!(post_toks.len(), 10);
        assert!(
            fabric
                .launches()
                .iter()
                .any(|(_, name, _, is_narrow, _)| *is_narrow && name.starts_with("narrow-packed-verify")),
            "post-reentry request must execute narrow split speculative graphs"
        );

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);

        // Phase E: Homogeneous fail-closed Wide split verify (`ep_hetero_recv_tokens = 0`)
        // forces idle ranks onto zero-live `packed-verify*` and proves zero-initialized
        // `packed_grammar_mask` neutralization works on idle peers too.
        {
            let (mut homo_cfg, homo_manifest, homo_fe) = dual_catalog_split_only_fixture(2);
            homo_cfg.parallelism = ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 0,
                ep_max_local_tokens: 0,
                dp_ep_narrow_max_fleet_concurrency: 2,
            };
            let homo_cfg = Arc::new(homo_cfg);
            let homo_fe = Arc::new(homo_fe);
            let homo_fabric = Arc::new(MockEpFabric::new(4, 0));
            let (h_coord, h_router, h_ingress, h_metrics, h_stop, _h_senders, h_threads) =
                spawn_dual_mode_cluster(
                    homo_cfg,
                    homo_manifest,
                    homo_fe,
                    homo_fabric.clone(),
                    b"{\"status\":\"ok\"}"
                        .iter()
                        .map(|&b| b as u32)
                        .chain(std::iter::once(256))
                        .collect(),
                );
            let mut h_streams = Vec::new();
            for i in 0..3u32 {
                let prompt: Vec<u32> = (0..10).map(|k| 100 + i * 19 + (k % 7)).collect();
                let matcher = (i == 0).then(|| compiler.compile_json_schema(&schema).unwrap());
                let (inc, stream) = make_dual_incoming(
                    plain_prompt(prompt, if i == 0 { 32 } else { 10 }, matcher),
                    h_metrics.clone(),
                );
                h_ingress.try_enqueue(vec![inc]).unwrap();
                h_streams.push((i == 0, stream));
            }
            h_coord.wake_all();
            for (is_gram, stream) in h_streams {
                let (toks, _, reason, _) = drain_generation(stream);
                if is_gram {
                    assert_eq!(reason, "stop");
                    let out: String = toks
                        .iter()
                        .filter(|&&t| t < 256)
                        .map(|&t| t as u8 as char)
                        .collect();
                    assert_eq!(out, "{\"status\":\"ok\"}");
                } else {
                    assert_eq!(toks.len(), 10);
                }
            }
            assert!(
                homo_fabric.zero_live_packed_verifies.load(Ordering::Relaxed) >= 1,
                "Homogeneous Wide split verify (`ep_max_local_tokens = 0`) must neutralize zero-live packed_grammar_mask on idle ranks"
            );
            h_stop.store(true, Ordering::Release);
            h_coord.wake_all();
            for h in h_threads {
                h.join().unwrap().unwrap();
            }
            assert_eq!(h_router.loads(), vec![0, 0, 0, 0]);
        }
    }

    #[test]
    fn dp4_ep4_split_phase1_failure_aborts_midpoint_without_deadlock() {
        // 1. Narrow split Phase-1 device failure on rank 2 aborts midpoint barrier cleanly.
        {
            let (config, manifest, frontend) = dual_catalog_split_only_fixture(2);
            let config = Arc::new(config);
            let frontend = Arc::new(frontend);
            let fabric = Arc::new(MockEpFabric::new(4, 1024).with_proposal_failure(2, true));
            let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) =
                spawn_dual_mode_cluster(config, manifest, frontend, fabric, Vec::new());
            let (inc, mut stream) =
                make_dual_incoming(plain_prompt(vec![65, 66, 67, 68], 16, None), metrics);
            dual_ingress.try_enqueue(vec![inc]).unwrap();
            coordinator.wake_all();
            let mut saw_error = false;
            while let Some(ev) = stream.events.blocking_recv() {
                if matches!(ev, GenerationEvent::Error(_)) {
                    saw_error = true;
                    break;
                }
            }
            assert!(saw_error, "Narrow Phase-1 failure must report request error");
            assert!(coordinator.is_aborted().is_some());
            stop.store(true, Ordering::Release);
            coordinator.wake_all();
            let results: Vec<_> = threads.into_iter().map(|h| h.join().unwrap()).collect();
            assert!(results.iter().any(Result::is_err));
            assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        }

        // 2. Wide split Phase-1 device failure on rank 2 aborts midpoint barrier cleanly.
        {
            let (config, manifest, frontend) = dual_catalog_split_only_fixture(2);
            let config = Arc::new(config);
            let frontend = Arc::new(frontend);
            let fabric = Arc::new(MockEpFabric::new(4, 1024).with_proposal_failure(2, false));
            let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) =
                spawn_dual_mode_cluster(config, manifest, frontend, fabric, Vec::new());
            // Enqueue 8 independent requests before waking so queued_items (8) > narrow_lanes (2)
            // escalates immediately to Wide and bounded-skew routing guarantees rank 2 has an
            // active lane when Wide SplitProposal executes.
            let mut streams = Vec::new();
            for i in 0..8u32 {
                let prompt: Vec<u32> = (0..12).map(|k| 65 + i * 11 + (k % 8)).collect();
                let (inc, s) = make_dual_incoming(plain_prompt(prompt, 16, None), metrics.clone());
                dual_ingress.try_enqueue(vec![inc]).unwrap();
                streams.push(s);
            }
            coordinator.wake_all();
            let mut saw_error = false;
            for mut s in streams {
                while let Some(ev) = s.events.blocking_recv() {
                    if matches!(ev, GenerationEvent::Error(_)) {
                        saw_error = true;
                        break;
                    }
                }
            }
            assert!(saw_error, "Wide Phase-1 failure must report request error");
            assert!(coordinator.is_aborted().is_some());
            stop.store(true, Ordering::Release);
            coordinator.wake_all();
            let results: Vec<_> = threads.into_iter().map(|h| h.join().unwrap()).collect();
            assert!(results.iter().any(Result::is_err));
            assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        }
    }

    #[test]
    fn dp4_ep4_narrow_split_verify_host_query_length_agrees_under_rank_timing_skew() {
        use crate::model::contract::{InputIndexing, ValueBinding, ValueSource};

        let (mut config, mut manifest, frontend) = dual_catalog_split_only_fixture(2);
        let qlen_binding = manifest
            .graphs
            .iter()
            .find(|g| g.name == "speculative2x1")
            .unwrap()
            .input_bindings
            .iter()
            .find(|b| b.buffer_name == "query_lengths")
            .unwrap()
            .clone();
        for graph in &mut manifest.graphs {
            if graph.name.starts_with("narrow-packed-verify2x8") {
                graph
                    .input_bindings
                    .retain(|b| b.buffer_name != "speculative_prefix_limits");
                graph.input_bindings.push(qlen_binding.clone());
            }
        }
        for sem in &mut config.contract.graphs {
            if sem.graph.starts_with("narrow-packed-verify2x8") {
                sem.inputs
                    .retain(|i| i.source != ValueSource::SpeculativePrefixLimit);
                sem.inputs.push(ValueBinding {
                    buffer: "query_lengths".into(),
                    source: ValueSource::QueryLength,
                    indexing: InputIndexing::SubmissionRow,
                    value_offset: 0,
                    padding: 0,
                    tensor: String::new(),
                    parameter: String::new(),
                });
            }
        }
        crate::model::catalog::validate(&config, &manifest).unwrap();

        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(
            MockEpFabric::new(4, 1024)
                .with_prefill_gpu_ns_by_rank(vec![1_000_000, 40_000_000, 40_000_000, 40_000_000]),
        );
        let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) =
            spawn_dual_mode_cluster(config, manifest, frontend, fabric.clone(), Vec::new());
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        // Two requests with different prompt lengths under rank-local prefill timing skew
        // (1ms on rank 0 vs 40ms on ranks 1..3) trigger host QueryLength prefix allocation
        // on narrow-packed-verify2x8-drafts7-tokens4.
        let (inc0, stream0) =
            make_dual_incoming(plain_prompt(vec![65; 8], 14, None), metrics.clone());
        let (inc1, stream1) =
            make_dual_incoming(plain_prompt(vec![66; 80], 14, None), metrics);
        dual_ingress.try_enqueue(vec![inc0]).unwrap();
        dual_ingress.try_enqueue(vec![inc1]).unwrap();
        coordinator.wake_all();

        let (toks0, _, _, _) = drain_generation(stream0);
        let (toks1, _, _, _) = drain_generation(stream1);
        assert_eq!(toks0.len(), 14);
        assert_eq!(toks1.len(), 14);
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        // Group observed narrow-packed-verify2x8 launches in waves of 4 ranks and verify every
        // rank staged identical per-lane query_lengths.
        let verify2x8: Vec<_> = fabric
            .split_verify_lengths()
            .into_iter()
            .filter(|(_, name, _)| name.starts_with("narrow-packed-verify2x8"))
            .collect();
        assert!(
            verify2x8
                .iter()
                .any(|(_, name, _)| name == "narrow-packed-verify2x8-drafts7-tokens4"),
            "expected narrow-packed-verify2x8-drafts7-tokens4 launches"
        );
        assert_eq!(verify2x8.len() % 4, 0);
        for wave in verify2x8.chunks_exact(4) {
            let expected = &wave[0].2;
            for (rank, name, lengths) in wave {
                assert_eq!(
                    lengths, expected,
                    "rank {rank} staged divergent query_lengths {lengths:?} vs {expected:?} on {name}"
                );
            }
        }

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn dp4_ep4_narrow_unbound_split_verify_preserves_2d_sampling_grammar_mask() {
        let (config, mut manifest, frontend) = dual_catalog_split_only_fixture(2);
        // Strip packed_grammar_mask from Narrow split verifiers while keeping it bound on
        // Wide split verifiers (valid per catalog::validate).
        for graph in &mut manifest.graphs {
            if graph.is_narrow() {
                graph
                    .input_bindings
                    .retain(|b| b.buffer_name != "packed_grammar_mask");
            }
        }
        crate::model::catalog::validate(&config, &manifest).unwrap();

        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024).with_forbidden_probe(65));
        let mut grammar_target: Vec<u32> = b"{\"status\":\"ok\"}"
            .iter()
            .map(|&b| b as u32)
            .collect();
        grammar_target.push(256);
        let (coordinator, router, dual_ingress, metrics, stop, _senders, threads) =
            spawn_dual_mode_cluster(
                config.clone(),
                manifest,
                frontend,
                fabric.clone(),
                grammar_target,
            );
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        let tok = byte_tokenizer();
        let compiler =
            GrammarCompiler::new(&tok, config.contract.vocabulary, &[256], &[]).unwrap();
        let schema = json!({
            "type": "object",
            "properties": { "status": { "const": "ok" } },
            "required": ["status"],
            "additionalProperties": false
        });
        let matcher_narrow = compiler.compile_json_schema(&schema).unwrap();

        // Co-schedule 1 plain lane + 1 grammar-constrained lane in Narrow mode so
        // narrow-packed-verify2x8* executes without packed_grammar_mask bound.
        let (inc_plain, stream_plain) =
            make_dual_incoming(plain_prompt(vec![70, 71, 72, 73], 32, None), metrics.clone());
        let (inc_gram, stream_gram) = make_dual_incoming(
            plain_prompt(vec![74, 75, 76, 77], 32, Some(matcher_narrow)),
            metrics.clone(),
        );
        dual_ingress.try_enqueue(vec![inc_plain]).unwrap();
        dual_ingress.try_enqueue(vec![inc_gram]).unwrap();
        coordinator.wake_all();

        let (plain_toks, _, _, _) = drain_generation(stream_plain);
        assert_eq!(plain_toks.len(), 32);
        let (gram_toks, _, gram_reason, _) = drain_generation(stream_gram);
        assert_eq!(gram_reason, "stop");
        let gram_out: String = gram_toks
            .iter()
            .filter(|&&t| t < 256)
            .map(|&t| t as u8 as char)
            .collect();
        assert_eq!(gram_out, "{\"status\":\"ok\"}");
        assert_eq!(gram_toks.last().copied(), Some(256));
        assert!(
            fabric
                .launches()
                .iter()
                .any(|(_, name, _, is_narrow, _)| *is_narrow && name.starts_with("narrow-packed-verify2x8")),
            "expected narrow-packed-verify2x8* to execute with co-scheduled grammar lane"
        );
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        // Follow with a Wide burst (> narrow_lanes = 2) to prove Wide packed-verify* still
        // neutralizes 2-D sampling_grammar_mask and runs multi-token packed_grammar_mask.
        fabric.clear_launches();
        let mut burst_streams = Vec::new();
        for i in 0..3u32 {
            let prompt: Vec<u32> = (0..10).map(|k| 80 + i * 17 + (k % 7)).collect();
            let matcher = (i == 0).then(|| compiler.compile_json_schema(&schema).unwrap());
            let (inc, stream) = make_dual_incoming(
                plain_prompt(prompt, if i == 0 { 32 } else { 10 }, matcher),
                metrics.clone(),
            );
            dual_ingress.try_enqueue(vec![inc]).unwrap();
            burst_streams.push((i == 0, stream));
        }
        coordinator.wake_all();
        for (is_gram, stream) in burst_streams {
            let (toks, _, reason, _) = drain_generation(stream);
            if is_gram {
                assert_eq!(reason, "stop");
                let out: String = toks
                    .iter()
                    .filter(|&&t| t < 256)
                    .map(|&t| t as u8 as char)
                    .collect();
                assert_eq!(out, "{\"status\":\"ok\"}");
            } else {
                assert_eq!(toks.len(), 10);
            }
        }
        assert!(
            fabric.multi_token_grammar_verifies.load(Ordering::Relaxed) >= 1,
            "Wide bound packed-verify* must still emit multi-token packed-grammar steps"
        );

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn dp4_ep4_c512_dual_catalog_split_only_packed_grammar_128_lanes_per_rank() {
        use crate::execution::{BufferDescriptor, Dtype, InputBinding};
        use crate::model::contract::{GraphOperation, InputIndexing, ValueBinding, ValueSource};
        use serde_json::json;

        let world_size = 4usize;
        let lanes_per_rank = 128usize;
        let narrow_lanes = 32usize;
        let mut config = ModelConfig {
            completion_token_capacity: 8,
            max_top_logprobs: 0,
            logprob_token_id_capacity: 0,
            prepared_sequence_tokens: 256,
            contract: testing::metadata(),
            identity: [59; 32],
            model_id: "dpep-c512-split-grammar".into(),
            limits: SchedulerLimits {
                request_slots: lanes_per_rank,
                max_active: lanes_per_rank,
                max_sequence_tokens: 256,
                prefill_chunk_size: 256,
                pages: (lanes_per_rank as u32) * 16,
                snapshots: 8,
            },
            eos_token_ids: vec![256],
            sampling_ranges: SamplingRanges::default(),
            sampling_defaults: SamplingParameters::default(),
            max_new_tokens: 180,
            speculative_widths: vec![1, 8],
            speculative_fixed_width: None,
            speculative_token_capacity: lanes_per_rank * 8,
            decode_weight_bytes: 0,
            parallelism: ParallelismContract::DpEp {
                world_size,
                ep_hetero_recv_tokens: lanes_per_rank * 32,
                ep_max_local_tokens: lanes_per_rank * 8,
                dp_ep_narrow_max_fleet_concurrency: narrow_lanes,
            },
        };
        config.contract.vocabulary = 260;
        config.contract.input_vocabulary = 260;
        // Keep only width-1 speculative + lifecycle/prefill base templates; multi-token speculation is split-only.
        config.contract.graphs.retain(|g| {
            g.kind != GraphOperation::Speculative || g.graph.split('-').nth(2) == Some("1")
        });
        let base_b4: Vec<_> = config
            .contract
            .graphs
            .iter()
            .filter(|g| {
                g.graph.split('-').nth(1) == Some("4")
                    && matches!(
                        g.kind,
                        GraphOperation::Init
                            | GraphOperation::Restore
                            | GraphOperation::Snapshot
                            | GraphOperation::Resume
                            | GraphOperation::Decode
                            | GraphOperation::Speculative
                    )
            })
            .cloned()
            .collect();
        for batch in [narrow_lanes, lanes_per_rank] {
            for tpl in &base_b4 {
                let parts: Vec<_> = tpl.graph.split('-').collect();
                let mut g = tpl.clone();
                g.graph = format!("{}-{batch}-{}", parts[0], parts[2]);
                config.contract.graphs.push(g);
            }
        }
        let mut manifest = testing::manifest(&config);
        // Add narrow prefill/resume/speculative-w1 base graphs for B in {1, narrow_lanes}.
        let mut narrow_graphs = Vec::new();
        let mut narrow_contracts = Vec::new();
        for g in &manifest.graphs {
            let include = (g.kind == GraphKind::Prefill
                && g.batch_capacity == 1
                && g.token_capacity == 256)
                || (matches!(g.kind, GraphKind::Resume | GraphKind::Speculative)
                    && g.token_capacity == 1
                    && (g.batch_capacity == 1 || g.batch_capacity == narrow_lanes));
            if include {
                let mut ng = g.clone();
                ng.name = format!("narrow-{}", g.name);
                let mut nc = config.contract.graph(&g.name).unwrap().clone();
                nc.graph = ng.name.clone();
                narrow_graphs.push(ng);
                narrow_contracts.push(nc);
            }
        }
        manifest.graphs.extend(narrow_graphs);
        config.contract.graphs.extend(narrow_contracts);

        let slots = manifest.request_capacity();
        assert_eq!(slots, 128);
        let words = config.contract.vocabulary.div_ceil(32);
        let mut next_addr = manifest
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap()
            .next_multiple_of(4096);
        let mut next_host = manifest.input_frame_bytes.next_multiple_of(8);
        let mut add_buf =
            |name: &str, dtype: Dtype, shape: Vec<usize>, host: bool| -> Option<InputBinding> {
                let mut strides = vec![1usize; shape.len()];
                for i in (0..shape.len().saturating_sub(1)).rev() {
                    strides[i] = strides[i + 1] * shape[i + 1];
                }
                let nbytes = shape.iter().product::<usize>() * dtype.size();
                manifest.buffers.push(BufferDescriptor {
                    name: name.into(),
                    address: next_addr,
                    nbytes,
                    dtype,
                    shape,
                    strides,
                });
                next_addr = (next_addr + nbytes).next_multiple_of(4096);
                if host {
                    let offset = next_host.next_multiple_of(dtype.size());
                    next_host = (offset + nbytes).next_multiple_of(8);
                    manifest.input_frame_bytes = next_host;
                    Some(InputBinding {
                        buffer_name: name.into(),
                        host_offset: offset,
                        nbytes,
                    })
                } else {
                    None
                }
            };
        let prefix_binding =
            add_buf("speculative_prefix_limits", Dtype::Int32, vec![slots], true).unwrap();
        let _ = add_buf("proposal_confidence", Dtype::Float32, vec![2, slots, 7], false);
        let _ = add_buf("packed_grammar_drafts", Dtype::Int32, vec![slots, 7], false);
        let mask_binding =
            add_buf("packed_grammar_mask", Dtype::Int32, vec![slots, 8, words], true).unwrap();

        let template_for = |manifest: &ExecutionManifest, config: &ModelConfig, batch: usize| {
            let g = manifest
                .graphs
                .iter()
                .find(|g| {
                    !g.is_narrow()
                        && g.kind == GraphKind::Speculative
                        && g.batch_capacity == batch
                        && g.token_capacity == 1
                })
                .unwrap()
                .clone();
            let sem = config.contract.graph(&g.name).unwrap().clone();
            (g, sem)
        };
        let add_split_family = |manifest: &mut ExecutionManifest,
                                config: &mut ModelConfig,
                                prefix: &str,
                                batch: usize,
                                verify_budgets: &[usize],
                                tpl: &crate::execution::GraphDescriptor,
                                tpl_sem: &crate::model::contract::GraphContract| {
            let make_bindings = |with_mask: bool| {
                let mut b: Vec<_> = tpl
                    .input_bindings
                    .iter()
                    .filter(|b| b.buffer_name != "query_lengths")
                    .cloned()
                    .collect();
                b.push(prefix_binding.clone());
                if with_mask {
                    b.push(mask_binding.clone());
                }
                b
            };
            let make_sem = |name: String| {
                let mut s = tpl_sem.clone();
                s.graph = name;
                s.inputs.retain(|i| i.source != ValueSource::QueryLength);
                s.inputs.push(ValueBinding {
                    buffer: "speculative_prefix_limits".into(),
                    source: ValueSource::SpeculativePrefixLimit,
                    indexing: InputIndexing::SubmissionRow,
                    value_offset: 0,
                    padding: 0,
                    tensor: String::new(),
                    parameter: String::new(),
                });
                s
            };
            let prop_name = format!("{prefix}packed-proposal{batch}x8-drafts7");
            let mut prop = tpl.clone();
            prop.name = prop_name.clone();
            prop.batch_capacity = batch;
            prop.token_capacity = 8;
            prop.draft_tokens = 7;
            prop.packed_token_capacity = batch;
            prop.confidence_width = 7;
            prop.input_bindings = make_bindings(false);
            manifest.graphs.push(prop);
            config.contract.graphs.push(make_sem(prop_name));

            for &packed in verify_budgets {
                let ver_name =
                    format!("{prefix}packed-verify{batch}x8-drafts7-tokens{packed}");
                let mut ver = tpl.clone();
                ver.name = ver_name.clone();
                ver.batch_capacity = batch;
                ver.token_capacity = 8;
                ver.draft_tokens = 7;
                ver.packed_token_capacity = packed;
                ver.confidence_width = 0;
                ver.input_bindings = make_bindings(true);
                manifest.graphs.push(ver);
                config.contract.graphs.push(make_sem(ver_name));
            }
        };

        let (tpl1, sem1) = template_for(&manifest, &config, 1);
        let (tpl2, sem2) = template_for(&manifest, &config, 2);
        let (tpl4, sem4) = template_for(&manifest, &config, 4);
        let (tpl32, sem32) = template_for(&manifest, &config, narrow_lanes);
        let (tpl128, sem128) = template_for(&manifest, &config, lanes_per_rank);
        add_split_family(&mut manifest, &mut config, "", 1, &[2, 8], &tpl1, &sem1);
        add_split_family(&mut manifest, &mut config, "", 2, &[4, 16], &tpl2, &sem2);
        add_split_family(&mut manifest, &mut config, "", 4, &[8, 32], &tpl4, &sem4);
        add_split_family(
            &mut manifest,
            &mut config,
            "",
            narrow_lanes,
            &[64, 256],
            &tpl32,
            &sem32,
        );
        add_split_family(
            &mut manifest,
            &mut config,
            "",
            lanes_per_rank,
            &[256, 512],
            &tpl128,
            &sem128,
        );
        add_split_family(
            &mut manifest,
            &mut config,
            "narrow-",
            1,
            &[2, 8],
            &tpl1,
            &sem1,
        );
        add_split_family(
            &mut manifest,
            &mut config,
            "narrow-",
            narrow_lanes,
            &[64, 256],
            &tpl32,
            &sem32,
        );
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        manifest.validate().unwrap();
        crate::model::catalog::validate(&config, &manifest).unwrap();

        let (_, _, frontend) = dp_ep_test_config_and_manifest();
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(world_size, lanes_per_rank));
        let dual_ingress = Arc::new(DualModeIngress::new(router.clone(), world_size, 640));
        let fabric = Arc::new(MockEpFabric::new(world_size, lanes_per_rank * 32));
        let metrics = Arc::new(super::super::super::metrics::Metrics::with_request_capacity(
            config.limits.pages * world_size as u32,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
            config.limits.request_capacity(),
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), world_size));
        let stop = Arc::new(AtomicBool::new(false));
        let mut grammar_target: Vec<u32> = b"{\"status\":\"ok\"}"
            .iter()
            .map(|&b| b as u32)
            .collect();
        grammar_target.push(256);

        let mut senders = Vec::with_capacity(world_size);
        let mut threads = Vec::with_capacity(world_size);
        for rank in 0..world_size {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(lanes_per_rank + 32);
            senders.push(tx);
            let r_cfg = config.clone();
            let r_fe = frontend.clone();
            let r_stop = stop.clone();
            let r_metrics = metrics.clone();
            let r_fleet = fleet_metrics.clone();
            let r_coord = coordinator.clone();
            let r_dual = dual_ingress.clone();
            let r_manifest = manifest.clone();
            let r_fabric = fabric.clone();
            let r_target = grammar_target.clone();
            threads.push(thread::spawn(move || {
                let (scheduler, dual_catalog_state) =
                    configure_dual_rank_scheduler(&r_cfg, &r_manifest, PolicyConfig::default())?;
                let inputs = crate::model::Inputs::new(&r_cfg, &r_manifest)?;
                let mut worker = new_dp_ep_worker(
                    &r_cfg,
                    &r_fe,
                    &r_stop,
                    &r_metrics,
                    scheduler,
                    rx,
                    lanes_per_rank + 32,
                );
                worker.inputs = Some(inputs);
                worker.dual_catalog = dual_catalog_state;
                r_fleet.update_worker(rank, &worker, r_coord.mode() == ExecutionMode::Narrow);
                let mut backend =
                    MockRankBackend::new(rank, r_manifest, &r_cfg, r_fabric, r_target);
                let result = run_dp_ep_rank_with_ingress(
                    rank,
                    &mut worker,
                    &mut backend,
                    &r_coord,
                    &r_fleet,
                    Some(r_dual.as_ref()),
                );
                if let Err(err) = &result {
                    r_coord.abort(err.clone());
                }
                result
            }));
        }
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        let tok = byte_tokenizer();
        let compiler =
            GrammarCompiler::new(&tok, config.contract.vocabulary, &[256], &[]).unwrap();
        let schema = json!({
            "type": "object",
            "properties": { "status": { "const": "ok" } },
            "required": ["status"],
            "additionalProperties": false
        });

        // Phase A: Narrow C1 grammar-constrained split speculative decode.
        let (inc_narrow, stream_narrow) = make_dual_incoming(
            plain_prompt(vec![65, 66, 67, 68], 32, Some(compiler.compile_json_schema(&schema).unwrap())),
            metrics.clone(),
        );
        dual_ingress.try_enqueue(vec![inc_narrow]).unwrap();
        coordinator.wake_all();
        let (narrow_toks, _, narrow_reason, _) = drain_generation(stream_narrow);
        assert_eq!(narrow_reason, "stop");
        let narrow_out: String = narrow_toks
            .iter()
            .filter(|&&t| t < 256)
            .map(|&t| t as u8 as char)
            .collect();
        assert_eq!(narrow_out, "{\"status\":\"ok\"}");
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        // Phase B: Wide burst exceeding 64 lanes per rank (288 concurrent requests across 4 ranks,
        // ~72 per rank > 64, including grammar-constrained requests on high slots >= 64).
        fabric.clear_launches();
        let total_burst = 288usize;
        let mut burst_streams = Vec::with_capacity(total_burst);
        let mut batch_in = Vec::with_capacity(total_burst);
        for i in 0..total_burst {
            let is_gram = i >= total_burst - 8;
            let matcher = is_gram.then(|| compiler.compile_json_schema(&schema).unwrap());
            let prompt = vec![
                65 + (i % 180) as u32,
                ((i / 180) + 1) as u32,
                70 + (i % 7) as u32,
                71,
            ];
            let (inc, stream) = make_dual_incoming(
                plain_prompt(prompt, if is_gram { 32 } else { 160 }, matcher),
                metrics.clone(),
            );
            batch_in.push(inc);
            burst_streams.push((is_gram, stream));
        }
        dual_ingress.try_enqueue(batch_in).unwrap();
        coordinator.wake_all();

        for (is_gram, stream) in burst_streams {
            let (toks, _, reason, _) = drain_generation(stream);
            if is_gram {
                assert_eq!(reason, "stop");
                let out: String = toks
                    .iter()
                    .filter(|&&t| t < 256)
                    .map(|&t| t as u8 as char)
                    .collect();
                assert_eq!(out, "{\"status\":\"ok\"}");
                assert_eq!(toks.last().copied(), Some(256));
            } else {
                assert_eq!(toks.len(), 160);
            }
        }
        let wide_launches = fabric.launches();
        assert!(
            wide_launches
                .iter()
                .any(|(_, name, _, is_narrow, _)| !*is_narrow && name == "packed-proposal128x8-drafts7"),
            "expected Wide B=128 split proposal launch across >64 lanes/rank"
        );
        assert!(
            wide_launches.iter().any(|(_, name, _, is_narrow, _)| {
                !*is_narrow && name.starts_with("packed-verify128x8-drafts7-tokens")
            }),
            "expected Wide B=128 split verifier launch across >64 lanes/rank"
        );
        assert!(
            fabric.multi_token_grammar_verifies.load(Ordering::Relaxed) >= 1,
            "expected multi-token packed_grammar_mask verification at >64 lanes/rank"
        );

        stop.store(true, Ordering::Release);
        drop(senders);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn dp4_ep4_hetero_split_overlaps_prefill_and_full_width_verify_with_default_strip_cap() {
        // Mirror a deployment that declares `ep_hetero_recv_tokens = 8192` while omitting
        // `ep_max_local_tokens` (0), with split-only speculation and packed grammar masks.
        let (mut config, mut manifest, frontend) = dual_catalog_split_only_fixture(2);
        manifest.graphs.retain(|g| !g.is_narrow());
        config
            .contract
            .graphs
            .retain(|gc| manifest.graphs.iter().any(|g| g.name == gc.graph));
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        config.parallelism = ParallelismContract::DpEp {
            world_size: 4,
            ep_hetero_recv_tokens: 8192,
            ep_max_local_tokens: 0,
            dp_ep_narrow_max_fleet_concurrency: 0,
        };
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        assert!(catalog.hetero_enabled());
        assert_eq!(
            catalog.effective_ep_max_local_tokens,
            crate::execution::dp_ep::DEFAULT_EP_MAX_LOCAL_TOKENS
        );

        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));
        let fabric = Arc::new(MockEpFabric::new(4, 8192));
        let grammar_target: Vec<u32> = b"{\"status\":\"ok\"}"
            .iter()
            .map(|&b| b as u32)
            .chain(std::iter::once(256))
            .collect();

        let mut senders = Vec::new();
        let mut threads = Vec::new();
        for rank in 0..4usize {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(64);
            senders.push(tx);
            let r_cfg = config.clone();
            let r_fe = frontend.clone();
            let r_stop = stop.clone();
            let r_metrics = metrics.clone();
            let r_fleet = fleet_metrics.clone();
            let r_coord = coordinator.clone();
            let r_manifest = manifest.clone();
            let r_fabric = fabric.clone();
            let r_target = grammar_target.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_rank_scheduler(&r_cfg, &r_manifest, PolicyConfig::default())?;
                let inputs = crate::model::Inputs::new(&r_cfg, &r_manifest)?;
                let mut worker = new_dp_ep_worker(
                    &r_cfg,
                    &r_fe,
                    &r_stop,
                    &r_metrics,
                    scheduler,
                    rx,
                    64,
                );
                worker.inputs = Some(inputs);
                let mut backend =
                    MockRankBackend::new(rank, r_manifest, &r_cfg, r_fabric, r_target);
                let result = run_dp_ep_rank(rank, &mut worker, &mut backend, &r_coord, &r_fleet);
                if let Err(err) = &result {
                    r_coord.abort(err.clone());
                }
                result
            }));
        }

        let tok = byte_tokenizer();
        let compiler =
            GrammarCompiler::new(&tok, config.contract.vocabulary, &[256], &[]).unwrap();
        let schema = json!({
            "type": "object",
            "properties": { "status": { "const": "ok" } },
            "required": ["status"],
            "additionalProperties": false
        });

        let send_to = |rank: usize, prompt: Prompt| {
            let (inc, stream) = make_dual_incoming(prompt, metrics.clone());
            senders[rank].send(vec![inc]).unwrap();
            coordinator.wake_all();
            stream
        };

        // Seed Ranks 1..3 with active multi-token decoders (including packed-grammar on Rank 1).
        let mut gram_streams = vec![send_to(
            1,
            plain_prompt(
                vec![70, 71, 72, 73, 74, 75],
                32,
                Some(compiler.compile_json_schema(&schema).unwrap()),
            ),
        )];
        let mut plain_streams = vec![
            (
                80usize,
                send_to(2, plain_prompt(vec![80, 81, 82, 83, 84, 85], 80, None)),
            ),
            (
                80usize,
                send_to(3, plain_prompt(vec![90, 91, 92, 93, 94, 95], 80, None)),
            ),
        ];

        // Stagger fresh prefills onto Rank 0 (and another grammar request onto Rank 1) while
        // Ranks 1..3 decode so HeteroSplit waves pair TerminalPrefill with SplitVerify.
        for i in 0..8u32 {
            thread::sleep(Duration::from_millis(2));
            let prompt: Vec<u32> = (0..12).map(|k| 110 + i * 17 + k).collect();
            if i % 3 == 0 {
                gram_streams.push(send_to(
                    0,
                    plain_prompt(
                        prompt,
                        32,
                        Some(compiler.compile_json_schema(&schema).unwrap()),
                    ),
                ));
            } else {
                plain_streams.push((12, send_to(0, plain_prompt(prompt, 12, None))));
            }
        }

        for stream in gram_streams {
            let (toks, _, reason, _) = drain_generation(stream);
            assert_eq!(reason, "stop");
            let out: String = toks
                .iter()
                .filter(|&&t| t < 256)
                .map(|&t| t as u8 as char)
                .collect();
            assert_eq!(out, "{\"status\":\"ok\"}");
            assert_eq!(toks.last().copied(), Some(256));
        }
        for (expected_len, stream) in plain_streams {
            let (toks, _, _, _) = drain_generation(stream);
            assert_eq!(toks.len(), expected_len);
        }

        // Confirm at least one FullMainOnly collective wave directly overlapped a live prefill
        // on one rank with a live SplitVerify (`packed-verify*`) on a sibling rank.
        let waves = fabric.observed_waves.lock().unwrap().clone();
        let overlapped_split_verify = waves.iter().any(|wave| {
            let has_live_prefill = wave.iter().any(|&(_, class, g_idx, live)| {
                live && class == CollectiveClass::FullMainOnly
                    && manifest.graphs[g_idx].kind.is_prefill()
            });
            let has_live_split_verify = wave.iter().any(|&(_, class, g_idx, live)| {
                live && class == CollectiveClass::FullMainOnly
                    && manifest.speculative_role(&manifest.graphs[g_idx])
                        == Some(SpeculativeRole::SplitVerify)
            });
            has_live_prefill && has_live_split_verify
        });
        assert!(
            overlapped_split_verify,
            "expected at least one HeteroSplit FullMainOnly wave overlapping live prefill with live packed-verify*"
        );
        assert!(
            fabric.multi_token_grammar_verifies.load(Ordering::Relaxed) >= 1,
            "expected multi-token packed_grammar_mask verification across HeteroSplit / SplitSpeculative waves"
        );

        stop.store(true, Ordering::Release);
        drop(senders);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
    }

    #[test]
    fn dp4_ep4_hetero_split_phase1_failure_aborts_prefill_peers_without_deadlock() {
        let (mut config, mut manifest, frontend) = dual_catalog_split_only_fixture(2);
        manifest.graphs.retain(|g| !g.is_narrow());
        config
            .contract
            .graphs
            .retain(|gc| manifest.graphs.iter().any(|g| g.name == gc.graph));
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        config.parallelism = ParallelismContract::DpEp {
            world_size: 4,
            ep_hetero_recv_tokens: 8192,
            ep_max_local_tokens: 0,
            dp_ep_narrow_max_fleet_concurrency: 0,
        };
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));
        // Fail Rank 1 on its wide SplitProposal so Rank 0 (running ZeroLive in Phase 1 while
        // holding a Phase-2 Prefill) must abort cleanly at `agree_hetero_split_phase2`.
        let fabric = Arc::new(MockEpFabric::new(4, 8192).with_proposal_failure(1, false));

        let mut senders = Vec::new();
        let mut threads = Vec::new();
        for rank in 0..4usize {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(32);
            senders.push(tx);
            let r_cfg = config.clone();
            let r_fe = frontend.clone();
            let r_stop = stop.clone();
            let r_metrics = metrics.clone();
            let r_fleet = fleet_metrics.clone();
            let r_coord = coordinator.clone();
            let r_manifest = manifest.clone();
            let r_fabric = fabric.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_rank_scheduler(&r_cfg, &r_manifest, PolicyConfig::default())?;
                let inputs = crate::model::Inputs::new(&r_cfg, &r_manifest)?;
                let mut worker = new_dp_ep_worker(
                    &r_cfg,
                    &r_fe,
                    &r_stop,
                    &r_metrics,
                    scheduler,
                    rx,
                    32,
                );
                worker.inputs = Some(inputs);
                let mut backend =
                    MockRankBackend::new(rank, r_manifest, &r_cfg, r_fabric, Vec::new());
                let result = run_dp_ep_rank(rank, &mut worker, &mut backend, &r_coord, &r_fleet);
                if let Err(err) = &result {
                    r_coord.abort(err.clone());
                }
                result
            }));
        }

        // Send a short prompt to Rank 1 (prefills to SplitDecode) and a 2-chunk prompt to Rank 0
        // (or fresh prompt) so Phase 1 failure on Rank 1 triggers abort across all 4 peers cleanly.
        let (inc1, mut stream1) =
            make_dual_incoming(plain_prompt(vec![65, 66, 67, 68], 24, None), metrics.clone());
        let (inc0, mut stream0) =
            make_dual_incoming(plain_prompt(vec![70, 71, 72, 73], 24, None), metrics);
        senders[1].send(vec![inc1]).unwrap();
        coordinator.wake_all();
        thread::sleep(Duration::from_millis(1));
        let _ = senders[0].send(vec![inc0]);
        coordinator.wake_all();

        // Both streams must terminate (either completion or error) without hanging, and all 4
        // rank threads must exit cleanly with the coordinator aborted.
        let mut saw_err = false;
        for stream in [&mut stream1, &mut stream0] {
            while let Some(ev) = stream.events.blocking_recv() {
                if matches!(ev, GenerationEvent::Error(_)) {
                    saw_err = true;
                    break;
                }
            }
        }
        assert!(
            saw_err || coordinator.is_aborted().is_some(),
            "expected Phase-1 SplitProposal device failure to abort the fleet"
        );
        stop.store(true, Ordering::Release);
        drop(senders);
        coordinator.wake_all();
        let mut err_ranks = 0usize;
        for h in threads {
            if h.join().unwrap().is_err() {
                err_ranks += 1;
            }
        }
        assert!(err_ranks >= 1);
        assert!(coordinator.is_aborted().is_some());
    }

    #[test]
    fn dp4_ep4_hetero_split_overlaps_phase2_prefill_staging_during_phase1_zero_live() {
        struct OverlappedStagingProbeBackend {
            inner: MockRankBackend,
            in_flight_phase1_proposal: bool,
            prestage_during_phase1: Arc<std::sync::atomic::AtomicUsize>,
        }

        impl RankBackend for OverlappedStagingProbeBackend {
            fn manifest(&self) -> &ExecutionManifest {
                self.inner.manifest()
            }

            fn next_fence(&self) -> Result<Fence> {
                if self.in_flight_phase1_proposal && self.inner.outstanding() > 0 {
                    self.prestage_during_phase1.fetch_add(1, Ordering::Relaxed);
                }
                self.inner.next_fence()
            }

            fn outstanding(&self) -> usize {
                self.inner.outstanding()
            }

            fn submit_step(
                &mut self,
                graph_index: usize,
                uploads: &[Upload<'_>],
                requires_empty_queue: bool,
                blocks_following: bool,
            ) -> Result<Option<Fence>> {
                let res = self.inner.submit_step(
                    graph_index,
                    uploads,
                    requires_empty_queue,
                    blocks_following,
                )?;
                if res.is_some() && self.inner.manifest().graphs[graph_index].confidence_width > 0 {
                    self.in_flight_phase1_proposal = true;
                }
                Ok(res)
            }

            fn submit_step_with_options(
                &mut self,
                graph_index: usize,
                uploads: &[Upload<'_>],
                requires_empty_queue: bool,
                blocks_following: bool,
                read_grammar_drafts: bool,
            ) -> Result<Option<Fence>> {
                let res = self.inner.submit_step_with_options(
                    graph_index,
                    uploads,
                    requires_empty_queue,
                    blocks_following,
                    read_grammar_drafts,
                )?;
                if res.is_some() && self.inner.manifest().graphs[graph_index].confidence_width > 0 {
                    self.in_flight_phase1_proposal = true;
                }
                Ok(res)
            }

            fn submit_chained_split_proposal(
                &mut self,
                graph_index: usize,
                uploads: &[Upload<'_>],
            ) -> Result<Option<Fence>> {
                self.inner.submit_chained_split_proposal(graph_index, uploads)
            }

            fn submit_chained_split_verify(
                &mut self,
                graph_index: usize,
                uploads: &[Upload<'_>],
            ) -> Result<Option<Fence>> {
                self.inner.submit_chained_split_verify(graph_index, uploads)
            }

            fn poll(&mut self) -> Result<Option<FrameCompletion>> {
                let comp = self.inner.poll()?;
                if let Some(ref c) = comp
                    && self.inner.manifest().graphs[c.graph_index].confidence_width > 0
                {
                    self.in_flight_phase1_proposal = false;
                }
                Ok(comp)
            }

            fn park(&self) -> bool {
                self.inner.park()
            }

            fn prefers_spin(&self) -> bool {
                self.inner.prefers_spin()
            }
        }

        let (mut config, mut manifest, frontend) = dual_catalog_split_only_fixture(2);
        manifest.graphs.retain(|g| !g.is_narrow());
        config
            .contract
            .graphs
            .retain(|gc| manifest.graphs.iter().any(|g| g.name == gc.graph));
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        config.parallelism = ParallelismContract::DpEp {
            world_size: 4,
            ep_hetero_recv_tokens: 8192,
            ep_max_local_tokens: 0,
            dp_ep_narrow_max_fleet_concurrency: 0,
        };
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));
        let fabric = Arc::new(MockEpFabric::new(4, 8192));
        let rank0_prestage_during_phase1 = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut senders = Vec::new();
        let mut threads = Vec::new();
        for rank in 0..4usize {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(64);
            senders.push(tx);
            let r_cfg = config.clone();
            let r_fe = frontend.clone();
            let r_stop = stop.clone();
            let r_metrics = metrics.clone();
            let r_fleet = fleet_metrics.clone();
            let r_coord = coordinator.clone();
            let r_manifest = manifest.clone();
            let r_fabric = fabric.clone();
            let r_probe = rank0_prestage_during_phase1.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_rank_scheduler(&r_cfg, &r_manifest, PolicyConfig::default())?;
                let inputs = crate::model::Inputs::new(&r_cfg, &r_manifest)?;
                let mut worker =
                    new_dp_ep_worker(&r_cfg, &r_fe, &r_stop, &r_metrics, scheduler, rx, 64);
                worker.inputs = Some(inputs);
                let mock = MockRankBackend::new(
                    rank,
                    r_manifest,
                    &r_cfg,
                    r_fabric,
                    vec![65, 66, 67, 68, 69, 70, 71, 256],
                );
                let result = if rank == 0 {
                    let mut backend = OverlappedStagingProbeBackend {
                        inner: mock,
                        in_flight_phase1_proposal: false,
                        prestage_during_phase1: r_probe,
                    };
                    run_dp_ep_rank(rank, &mut worker, &mut backend, &r_coord, &r_fleet)
                } else {
                    let mut backend = mock;
                    run_dp_ep_rank(rank, &mut worker, &mut backend, &r_coord, &r_fleet)
                };
                if let Err(err) = &result {
                    r_coord.abort(err.clone());
                }
                result
            }));
        }

        // Ranks 1..3 decode long streams while rank 0 receives staggered FullMainOnly prefills
        // so `HeteroSplit` overlaps rank 0 prefill with ranks 1..3 split verify.
        let mut decode_streams = Vec::new();
        for r in 1..4usize {
            let (inc, stream) = make_dual_incoming(
                plain_prompt(vec![10 + r as u32; 12], 120, None),
                metrics.clone(),
            );
            senders[r].send(vec![inc]).unwrap();
            decode_streams.push(stream);
        }
        coordinator.wake_all();
        let mut prefill_streams = Vec::new();
        for i in 0..6u32 {
            thread::sleep(Duration::from_millis(1));
            let (pf_inc, pf_stream) = make_dual_incoming(
                plain_prompt((0..100u32).map(|k| 1000 + i * 200 + k).collect(), 4, None),
                metrics.clone(),
            );
            senders[0].send(vec![pf_inc]).unwrap();
            coordinator.wake_all();
            prefill_streams.push(pf_stream);
        }
        for stream in decode_streams {
            let (toks, _, reason, _) = drain_generation(stream);
            assert!(reason == "length" || reason == "stop");
            assert!(!toks.is_empty());
        }
        for stream in prefill_streams {
            let (toks, _, reason, _) = drain_generation(stream);
            assert!(reason == "length" || reason == "stop");
            assert!(!toks.is_empty());
        }

        let waves = fabric.observed_waves.lock().unwrap().clone();
        let hetero_split_prefill_waves = waves
            .iter()
            .filter(|wave| {
                let has_r0_pf = wave
                    .iter()
                    .any(|&(r, _, g, live)| r == 0 && live && manifest.graphs[g].kind.is_prefill());
                let has_ver = wave.iter().any(|&(_, _, g, live)| {
                    live && manifest.graphs[g].name.starts_with("packed-verify")
                });
                has_r0_pf && has_ver
            })
            .count();
        let overlapped_count = rank0_prestage_during_phase1.load(Ordering::Relaxed);
        assert!(
            hetero_split_prefill_waves > 0,
            "expected at least one HeteroSplit wave pairing rank 0 prefill with sibling verify"
        );
        assert!(
            overlapped_count >= hetero_split_prefill_waves,
            "expected rank 0 to pre-stage Phase-2 prefill while Phase-1 ZeroLive was in flight \
             (overlapped={overlapped_count}, hetero_split_prefill_waves={hetero_split_prefill_waves})"
        );

        stop.store(true, Ordering::Release);
        drop(senders);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
    }

    #[test]
    fn dp4_ep4_dense_decode_overlaps_prefill_heterogeneously() {
        let (mut config, mut manifest, frontend) = dp_ep_test_config_and_manifest();
        // Convert speculative width=1 graphs into pure dense `GraphKind::Decode` graphs and drop
        // speculative widths so the fleet serves dense decode only.
        manifest
            .graphs
            .retain(|g| g.kind != GraphKind::Speculative || g.token_capacity == 1);
        for g in &mut manifest.graphs {
            if g.kind == GraphKind::Speculative {
                let new_name = format!("decode{}", g.batch_capacity);
                if let Some(sem) = config.contract.graphs.iter_mut().find(|gc| gc.graph == g.name) {
                    sem.graph = new_name.clone();
                    sem.kind = crate::model::contract::GraphOperation::Decode;
                }
                g.name = new_name;
                g.kind = GraphKind::Decode;
                g.draft_tokens = 0;
                g.packed_token_capacity = 0;
            }
        }
        config
            .contract
            .graphs
            .retain(|gc| manifest.graphs.iter().any(|g| g.name == gc.graph));
        config.speculative_widths.clear();
        config.speculative_fixed_width = None;
        config.completion_token_capacity = 1;
        manifest.completion_token_capacity = 1;
        config.parallelism = ParallelismContract::DpEp {
            world_size: 4,
            ep_hetero_recv_tokens: 8192,
            ep_max_local_tokens: 0,
            dp_ep_narrow_max_fleet_concurrency: 0,
        };
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));
        let fabric = Arc::new(MockEpFabric::new(4, 8192));

        let mut senders = Vec::new();
        let mut threads = Vec::new();
        for rank in 0..4usize {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(32);
            senders.push(tx);
            let r_cfg = config.clone();
            let r_fe = frontend.clone();
            let r_stop = stop.clone();
            let r_metrics = metrics.clone();
            let r_fleet = fleet_metrics.clone();
            let r_coord = coordinator.clone();
            let r_manifest = manifest.clone();
            let r_fabric = fabric.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_rank_scheduler(&r_cfg, &r_manifest, PolicyConfig::default())?;
                let inputs = crate::model::Inputs::new(&r_cfg, &r_manifest)?;
                let mut worker = new_dp_ep_worker(
                    &r_cfg,
                    &r_fe,
                    &r_stop,
                    &r_metrics,
                    scheduler,
                    rx,
                    32,
                );
                worker.inputs = Some(inputs);
                let mut backend =
                    MockRankBackend::new(rank, r_manifest, &r_cfg, r_fabric, Vec::new());
                let result = run_dp_ep_rank(rank, &mut worker, &mut backend, &r_coord, &r_fleet);
                if let Err(err) = &result {
                    r_coord.abort(err.clone());
                }
                result
            }));
        }

        let send_to = |rank: usize, prompt: Vec<u32>, max_new: u32| {
            let (inc, stream) =
                make_dual_incoming(plain_prompt(prompt, max_new, None), metrics.clone());
            senders[rank].send(vec![inc]).unwrap();
            coordinator.wake_all();
            stream
        };

        // Rank 1 decodes 2 lanes (`decode4`), Rank 2 decodes 1 lane (`decode1`), while Rank 0
        // receives staggered fresh prefills.
        let mut streams = vec![
            (40usize, send_to(1, vec![10, 11, 12, 13], 40)),
            (40usize, send_to(1, vec![20, 21, 22, 23], 40)),
            (40usize, send_to(2, vec![30, 31, 32, 33], 40)),
        ];
        for i in 0..6u32 {
            thread::sleep(Duration::from_millis(2));
            let p: Vec<u32> = (0..10).map(|k| 100 + i * 13 + k).collect();
            streams.push((8, send_to(0, p, 8)));
        }
        for (want, stream) in streams {
            let (toks, _, _, _) = drain_generation(stream);
            assert_eq!(toks.len(), want);
        }

        let waves = fabric.observed_waves.lock().unwrap().clone();
        let saw_prefill_plus_dense_decode = waves.iter().any(|wave| {
            let has_pf = wave
                .iter()
                .any(|&(_, _, g, live)| live && manifest.graphs[g].kind.is_prefill());
            let has_dec = wave
                .iter()
                .any(|&(_, _, g, live)| live && manifest.graphs[g].kind == GraphKind::Decode);
            has_pf && has_dec
        });
        let saw_hetero_dense_decode = waves.iter().any(|wave| {
            let all_decode = wave
                .iter()
                .all(|&(_, _, g, _)| manifest.graphs[g].kind == GraphKind::Decode);
            let distinct: std::collections::HashSet<usize> =
                wave.iter().map(|&(_, _, g, _)| g).collect();
            all_decode && distinct.len() > 1
        });
        assert!(
            saw_prefill_plus_dense_decode,
            "expected FullMainOnly wave overlapping live prefill with live dense Decode"
        );
        assert!(
            saw_hetero_dense_decode,
            "expected heterogeneous dense Decode wave mixing decode4 and decode1/ZeroLive"
        );

        stop.store(true, Ordering::Release);
        drop(senders);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
    }

    fn spawn_dual_mode_cluster_with_chain(
        config: Arc<ModelConfig>,
        manifest: ExecutionManifest,
        frontend: Arc<Frontend>,
        fabric: Arc<MockEpFabric>,
        grammar_target: Vec<u32>,
    ) -> (
        Arc<DpEpCoordinator>,
        Arc<DpEpSplitChain>,
        Arc<DpRouter>,
        Arc<DualModeIngress>,
        Arc<super::super::super::metrics::Metrics>,
        Arc<AtomicBool>,
        Vec<mpsc::SyncSender<Vec<Incoming>>>,
        Vec<JoinHandle<Result<()>>>,
    ) {
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let split_chain = Arc::new(DpEpSplitChain::new(4));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let dual_ingress = Arc::new(DualModeIngress::new(router.clone(), 4, 64));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));
        let mut senders = Vec::with_capacity(4);
        let mut threads = Vec::new();
        for rank in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(32);
            senders.push(tx);
            let r_cfg = config.clone();
            let r_fe = frontend.clone();
            let r_stop = stop.clone();
            let r_metrics = metrics.clone();
            let r_fleet = fleet_metrics.clone();
            let r_coord = coordinator.clone();
            let r_chain = split_chain.clone();
            let r_dual = dual_ingress.clone();
            let r_manifest = manifest.clone();
            let r_fabric = fabric.clone();
            let r_target = grammar_target.clone();
            threads.push(thread::spawn(move || {
                let (scheduler, dual_catalog_state) =
                    configure_dual_rank_scheduler(&r_cfg, &r_manifest, PolicyConfig::default())?;
                let inputs = crate::model::Inputs::new(&r_cfg, &r_manifest)?;
                let mut worker =
                    new_dp_ep_worker(&r_cfg, &r_fe, &r_stop, &r_metrics, scheduler, rx, 32);
                worker.inputs = Some(inputs);
                worker.dual_catalog = dual_catalog_state;
                r_fleet.update_worker(rank, &worker, r_coord.mode() == ExecutionMode::Narrow);
                let mut backend =
                    MockRankBackend::new(rank, r_manifest, &r_cfg, r_fabric, r_target);
                let result = run_dp_ep_rank_with_chain(
                    rank,
                    &mut worker,
                    &mut backend,
                    &r_coord,
                    &r_fleet,
                    Some(r_dual.as_ref()),
                    Some(r_chain.as_ref()),
                );
                if let Err(err) = &result {
                    r_coord.abort(err.clone());
                    worker.fail_all(err);
                }
                result
            }));
        }
        (
            coordinator,
            split_chain,
            router,
            dual_ingress,
            metrics,
            stop,
            senders,
            threads,
        )
    }

    #[test]
    fn dp4_ep4_chained_split_speculative_skips_midpoint_and_pipelines_two_frames() {
        let (config, manifest, frontend) = dual_catalog_split_only_fixture(2);
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        // Steady high confidence so all 4 ranks probe, settle on the optimal rung, warm up, and chain.
        fabric.set_confidence_override(Some(0.95));
        let (coordinator, split_chain, router, dual_ingress, metrics, stop, senders, threads) =
            spawn_dual_mode_cluster_with_chain(config, manifest, frontend, fabric.clone(), Vec::new());

        // Enqueue 8 unmasked requests (> narrow_lanes=2) -> immediate Wide mode, 2 lanes/rank.
        // 157 = 1 (prefill) + 28 (6 active-probe waves: 8+8+4+4+2+2) + 16*8 (steady width-8 waves),
        // so no final-wave truncation shrinks `total_ceiling` below the widest rung.
        let mut streams = Vec::new();
        for i in 0..8u32 {
            let prompt: Vec<u32> = (0..12).map(|k| 65 + i * 11 + (k % 8)).collect();
            let (inc, s) = make_dual_incoming(plain_prompt(prompt, 157, None), metrics.clone());
            dual_ingress.try_enqueue(vec![inc]).unwrap();
            streams.push(s);
        }
        coordinator.wake_all();

        for s in streams {
            let (toks, _, reason, _) = drain_generation(s);
            assert_eq!(reason, "length");
            assert_eq!(toks.len(), 157);
        }

        stop.store(true, Ordering::Release);
        drop(senders);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);

        let (midpoint_waves, chained_waves, fallbacks) = split_chain.stats();
        assert!(
            midpoint_waves >= 3,
            "expected >=3 warmup midpoint waves, got {midpoint_waves}"
        );
        assert!(
            chained_waves >= 3,
            "expected steady unmasked waves to stream-chain, got {chained_waves}"
        );
        assert_eq!(
            fallbacks, 0,
            "steady high confidence must not trigger disagreement fallbacks"
        );
        assert_eq!(
            fabric.max_outstanding_frames.load(Ordering::Relaxed),
            2,
            "chained split pairs must hold both SplitProposal and SplitVerify in flight"
        );
        assert_eq!(
            fabric.chained_proposals.load(Ordering::Relaxed),
            fabric.chained_verifies.load(Ordering::Relaxed),
            "every chained SplitProposal must pair with a chained SplitVerify"
        );
        assert_eq!(
            fabric.chained_proposals.load(Ordering::Relaxed) as u64,
            chained_waves * 4
        );
    }

    #[test]
    fn dp4_ep4_chained_split_speculative_bypasses_when_grammar_mask_active() {
        let (config, manifest, frontend) = dual_catalog_split_only_fixture(2);
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        fabric.set_confidence_override(Some(0.95));
        let mut grammar_target: Vec<u32> = b"{\"status\":\"ok\"}"
            .iter()
            .map(|&b| b as u32)
            .collect();
        grammar_target.push(256);
        let (coordinator, split_chain, router, dual_ingress, metrics, stop, senders, threads) =
            spawn_dual_mode_cluster_with_chain(
                config.clone(),
                manifest,
                frontend,
                fabric.clone(),
                grammar_target,
            );

        let tok = byte_tokenizer();
        let compiler =
            GrammarCompiler::new(&tok, config.contract.vocabulary, &[256], &[]).unwrap();
        let schema = json!({
            "type": "object",
            "properties": { "status": { "const": "ok" } },
            "required": ["status"],
            "additionalProperties": false
        });

        // 8 concurrent grammar-constrained requests in Wide mode: must never chain while masked.
        let mut streams = Vec::new();
        for i in 0..8u32 {
            let prompt: Vec<u32> = (0..10).map(|k| 70 + i * 9 + (k % 6)).collect();
            let matcher = compiler.compile_json_schema(&schema).unwrap();
            let (inc, s) =
                make_dual_incoming(plain_prompt(prompt, 32, Some(matcher)), metrics.clone());
            dual_ingress.try_enqueue(vec![inc]).unwrap();
            streams.push(s);
        }
        coordinator.wake_all();

        for s in streams {
            let (toks, _, reason, _) = drain_generation(s);
            assert_eq!(reason, "stop");
            let out: String = toks
                .iter()
                .filter(|&&t| t < 256)
                .map(|&t| t as u8 as char)
                .collect();
            assert_eq!(out, "{\"status\":\"ok\"}");
        }
        assert_eq!(
            fabric.chained_proposals.load(Ordering::Relaxed),
            0,
            "grammar-constrained waves must stay on the midpoint-synced path"
        );
        assert!(
            fabric.multi_token_grammar_verifies.load(Ordering::Relaxed) >= 1,
            "packed grammar verification must execute normally"
        );

        // Follow-up unmasked burst in Wide mode chains cleanly once grammar lanes drain.
        let mut unmasked = Vec::new();
        for i in 0..8u32 {
            let prompt: Vec<u32> = (0..10).map(|k| 110 + i * 7 + (k % 5)).collect();
            let (inc, s) = make_dual_incoming(plain_prompt(prompt, 160, None), metrics.clone());
            dual_ingress.try_enqueue(vec![inc]).unwrap();
            unmasked.push(s);
        }
        coordinator.wake_all();
        for s in unmasked {
            let (toks, _, reason, _) = drain_generation(s);
            assert_eq!(reason, "length");
            assert_eq!(toks.len(), 160);
        }

        stop.store(true, Ordering::Release);
        drop(senders);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);

        let (_, chained_waves, _) = split_chain.stats();
        assert!(
            chained_waves >= 1,
            "unmasked waves following grammar drain must resume stream chaining"
        );
    }

    #[test]
    fn dp4_ep4_chained_split_speculative_falls_back_on_live_confidence_shift() {
        let (config, manifest, frontend) = dual_catalog_split_only_fixture(2);
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        // Start at high confidence (probes, settles on widest verifier rung, then chains), then
        // deterministically drop confidence after the 1st chained wave's proposals (count == 4)
        // so the retrospective audit immediately triggers midpoint fallback without sleep races.
        fabric.set_confidence_override(Some(0.95));
        fabric.arm_confidence_shift_at_chained_proposals(4, 0.01);
        let (coordinator, split_chain, router, dual_ingress, metrics, stop, senders, threads) =
            spawn_dual_mode_cluster_with_chain(config, manifest, frontend, fabric.clone(), Vec::new());

        let mut streams = Vec::new();
        for i in 0..8u32 {
            let prompt: Vec<u32> = (0..12).map(|k| 65 + i * 13 + (k % 7)).collect();
            let (inc, s) = make_dual_incoming(plain_prompt(prompt, 157, None), metrics.clone());
            dual_ingress.try_enqueue(vec![inc]).unwrap();
            streams.push(s);
        }
        coordinator.wake_all();

        for s in streams {
            let (toks, _, reason, _) = drain_generation(s);
            assert_eq!(reason, "length");
            assert_eq!(toks.len(), 157);
        }

        stop.store(true, Ordering::Release);
        drop(senders);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);

        let (_, chained_waves, fallbacks) = split_chain.stats();
        assert!(chained_waves >= 1);
        assert!(
            fallbacks >= 1,
            "live proposal_confidence shift during chaining must trigger immediate midpoint fallback"
        );
    }

    #[test]
    fn dp4_ep4_chained_split_speculative_zero_live_rank_hetero_partner() {
        // Pure Wide mode (no dual_ingress) with 1 active rank (rank 0) and 3 idle ranks
        // executing zero-live `zero_live_full_main` (`Decode`) as phase-2 chained partners.
        let (mut config, mut manifest, frontend) = dual_catalog_split_only_fixture(2);
        config.parallelism = ParallelismContract::DpEp {
            world_size: 4,
            ep_hetero_recv_tokens: 1024,
            ep_max_local_tokens: 1024,
            dp_ep_narrow_max_fleet_concurrency: 0,
        };
        manifest.graphs.retain(|g| !g.is_narrow());
        config
            .contract
            .graphs
            .retain(|gc| manifest.graphs.iter().any(|g| g.name == gc.graph));
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        fabric.set_confidence_override(Some(0.95));

        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let split_chain = Arc::new(DpEpSplitChain::new(4));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));
        let mut senders = Vec::with_capacity(4);
        let mut threads = Vec::new();
        for rank in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(32);
            senders.push(tx);
            let r_cfg = config.clone();
            let r_fe = frontend.clone();
            let r_stop = stop.clone();
            let r_metrics = metrics.clone();
            let r_fleet = fleet_metrics.clone();
            let r_coord = coordinator.clone();
            let r_chain = split_chain.clone();
            let r_manifest = manifest.clone();
            let r_fabric = fabric.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_scheduler(&r_cfg, &r_manifest, PolicyConfig::default())?;
                let inputs = crate::model::Inputs::new(&r_cfg, &r_manifest)?;
                let mut worker =
                    new_dp_ep_worker(&r_cfg, &r_fe, &r_stop, &r_metrics, scheduler, rx, 32);
                worker.inputs = Some(inputs);
                let mut backend =
                    MockRankBackend::new(rank, r_manifest, &r_cfg, r_fabric, Vec::new());
                let result = run_dp_ep_rank_with_chain(
                    rank,
                    &mut worker,
                    &mut backend,
                    &r_coord,
                    &r_fleet,
                    None,
                    Some(r_chain.as_ref()),
                );
                if let Err(err) = &result {
                    r_coord.abort(err.clone());
                    worker.fail_all(err);
                }
                result
            }));
        }

        // Send 1 long request to rank 0 only; ranks 1..3 remain ZeroLive throughout.
        // 157 = 1 (prefill) + 28 (6 probe waves) + 16*8 (steady waves) -> zero tail truncation.
        let prompt: Vec<u32> = (0..12).map(|k| 65 + (k % 8)).collect();
        let (inc, stream) = make_dual_incoming(plain_prompt(prompt, 157, None), metrics.clone());
        senders[0].send(vec![inc]).unwrap();
        coordinator.wake_all();

        let (toks, _, reason, _) = drain_generation(stream);
        assert_eq!(reason, "length");
        assert_eq!(toks.len(), 157);

        stop.store(true, Ordering::Release);
        drop(senders);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }

        let (_, chained_waves, fallbacks) = split_chain.stats();
        assert!(
            chained_waves >= 3,
            "expected active+ZeroLive split waves to stream-chain, got {chained_waves}"
        );
        assert_eq!(fallbacks, 0);
        assert_eq!(
            fabric.chained_proposals.load(Ordering::Relaxed) as u64,
            chained_waves * 4
        );
        assert_eq!(
            fabric.chained_verifies.load(Ordering::Relaxed) as u64,
            chained_waves * 4
        );
    }

    #[test]
    fn dp4_ep4_chained_split_speculative_phase1_fault_aborts_cleanly_without_deadlock() {
        let (config, mut manifest, frontend) = dual_catalog_split_only_fixture(2);
        // Trim each Wide split ladder to a single verifier so Wave 1 chains immediately.
        let mut kept_wide_verify: std::collections::HashSet<(usize, usize, usize)> =
            std::collections::HashSet::new();
        manifest.graphs.retain(|g| {
            if !g.is_narrow()
                && g.kind == GraphKind::Speculative
                && g.confidence_width == 0
                && g.name.contains("packed-verify")
            {
                let key = (g.batch_capacity, g.token_capacity, g.draft_tokens);
                return kept_wide_verify.insert(key);
            }
            true
        });
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024).with_proposal_failure(2, false));
        let (coordinator, split_chain, router, dual_ingress, metrics, stop, senders, threads) =
            spawn_dual_mode_cluster_with_chain(config, manifest, frontend, fabric.clone(), Vec::new());

        let mut streams = Vec::new();
        for i in 0..8u32 {
            let prompt: Vec<u32> = (0..12).map(|k| 65 + i * 11 + (k % 8)).collect();
            let (inc, s) = make_dual_incoming(plain_prompt(prompt, 16, None), metrics.clone());
            dual_ingress.try_enqueue(vec![inc]).unwrap();
            streams.push(s);
        }
        coordinator.wake_all();

        let mut saw_error = false;
        for mut s in streams {
            while let Some(ev) = s.events.blocking_recv() {
                if matches!(ev, GenerationEvent::Error(_)) {
                    saw_error = true;
                    break;
                }
            }
        }
        assert!(
            saw_error,
            "chained Phase-1 device failure must report request error"
        );
        assert!(coordinator.is_aborted().is_some());

        stop.store(true, Ordering::Release);
        drop(senders);
        coordinator.wake_all();
        let results: Vec<_> = threads.into_iter().map(|h| h.join().unwrap()).collect();
        assert!(results.iter().any(Result::is_err));
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);

        let (midpoint_waves, chained_waves, _) = split_chain.stats();
        assert_eq!(midpoint_waves, 0, "single-verifier ladder must chain on wave 1");
        assert!(chained_waves >= 1);
    }

    #[test]
    fn merge_chained_phase_timing_does_not_double_count_overlapped_wall_ns() {
        // Phase 1 runs [t0=0, t2=30ms]; Phase 2 is submitted at t1=1ms and finishes at t3=100ms,
        // so prop.wall_ns=30ms and verify.wall_ns=99ms overlap by 29ms, while CUDA gpu_ns
        // intervals (28ms + 68ms = 96ms) are disjoint on resources.model.
        let mut prop = crate::execution::ExecutionTiming {
            wall_ns: 30_000_000,
            ..Default::default()
        };
        prop.gpu_ns[0] = Some(28_000_000);
        let mut verify = crate::execution::ExecutionTiming {
            wall_ns: 99_000_000,
            ..Default::default()
        };
        verify.gpu_ns[0] = Some(68_000_000);
        merge_chained_phase_timing(&mut verify, prop, 100_000_000);
        assert_eq!(
            verify.wall_ns, 100_000_000,
            "chained wall_ns must not sum overlapped prop + verify host intervals"
        );
        assert_eq!(
            verify.gpu_ns[0],
            Some(96_000_000),
            "disjoint CUDA gpu_ns intervals must still sum across Phase 1 and Phase 2"
        );
    }

    fn assert_prometheus_idle_slot_gauges(
        metrics: &super::super::super::metrics::Metrics,
        total_slots: u64,
        context: &str,
    ) {
        let snap = metrics.snapshot(true);
        let prom = metrics.render();
        let relevant = || {
            prom.lines()
                .filter(|l| {
                    l.contains("active_requests")
                        || l.contains("request_slots")
                        || l.contains("pending_requests")
                })
                .collect::<Vec<_>>()
                .join("\n")
        };
        assert_eq!(
            snap.active, 0,
            "{context}: flare_active_requests must be 0:\n{}",
            relevant()
        );
        assert_eq!(
            snap.pending, 0,
            "{context}: flare_pending_requests must be 0:\n{}",
            relevant()
        );
        assert!(
            prom.contains("flare_active_requests 0\n"),
            "{context}: rendered flare_active_requests must be 0:\n{}",
            relevant()
        );
        assert!(
            prom.contains(&format!("flare_free_request_slots {total_slots}\n")),
            "{context}: flare_free_request_slots must recover to {total_slots}:\n{}",
            relevant()
        );
        assert!(
            prom.contains("flare_retiring_request_slots 0\n"),
            "{context}: flare_retiring_request_slots must be 0:\n{}",
            relevant()
        );
        assert!(
            prom.contains("flare_pending_requests 0\n"),
            "{context}: rendered flare_pending_requests must be 0:\n{}",
            relevant()
        );
    }

    #[test]
    fn dp4_ep4_dual_mode_wide_bulk_cancel_reentry_flushes_idle_slot_gauges() {
        let (mut config, manifest, frontend) = dual_catalog_fixture(2);
        config.limits.pages = 256;
        let total_slots = (config.limits.max_active * 4) as u64;
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, _split_chain, router, dual_ingress, metrics, stop, senders, threads) =
            spawn_dual_mode_cluster_with_chain(config, manifest, frontend, fabric, Vec::new());

        let wait_narrow_idle = |expected_cancelled: u64, context: &str| {
            for _ in 0..400 {
                if coordinator.mode() == ExecutionMode::Narrow
                    && router.loads() == vec![0, 0, 0, 0]
                    && metrics.cancelled.load(Ordering::Relaxed) == expected_cancelled
                {
                    break;
                }
                thread::sleep(Duration::from_millis(5));
            }
            assert_eq!(coordinator.mode(), ExecutionMode::Narrow, "{context}");
            assert_eq!(router.loads(), vec![0, 0, 0, 0], "{context}");
            assert_eq!(
                metrics.cancelled.load(Ordering::Relaxed),
                expected_cancelled,
                "{context}"
            );
            // Allow idle Narrow iterations to run before inspecting gauges.
            thread::sleep(Duration::from_millis(20));
            assert_prometheus_idle_slot_gauges(&metrics, total_slots, context);
        };

        // Round 1: simultaneous Wide bulk cancellation across all 16 fleet slots -> ReturnToNarrow.
        let wide_count = 16usize;
        let mut streams = Vec::with_capacity(wide_count);
        for i in 0..wide_count {
            let prompt: Vec<u32> = (0..12).map(|k| 65 + ((i * 7 + k) % 26) as u32).collect();
            let (inc, s) = make_dual_incoming(plain_prompt(prompt, 800, None), metrics.clone());
            dual_ingress.try_enqueue(vec![inc]).unwrap();
            streams.push(s);
        }
        coordinator.wake_all();
        for s in &mut streams {
            let first = s.first_token.take().unwrap().blocking_recv().unwrap();
            assert!(first.is_ok(), "unexpected stream failure before cancel: {first:?}");
        }
        assert_eq!(coordinator.mode(), ExecutionMode::Wide);
        for s in streams {
            s.cancel();
            drop(s);
        }
        wait_narrow_idle(wide_count as u64, "round 1 simultaneous Wide bulk cancel");

        // Round 2: staggered Wide cancellation so intermediate waves update metrics before the
        // final cancelled streams trigger ReturnToNarrow.
        let mut staggered = Vec::with_capacity(wide_count);
        for i in 0..wide_count {
            let prompt: Vec<u32> = (0..12).map(|k| 70 + ((i * 5 + k) % 26) as u32).collect();
            let (inc, s) = make_dual_incoming(plain_prompt(prompt, 800, None), metrics.clone());
            dual_ingress.try_enqueue(vec![inc]).unwrap();
            staggered.push(s);
        }
        coordinator.wake_all();
        for s in &mut staggered {
            let first = s.first_token.take().unwrap().blocking_recv().unwrap();
            assert!(first.is_ok(), "unexpected stream failure in round 2: {first:?}");
        }
        assert_eq!(coordinator.mode(), ExecutionMode::Wide);
        let tail = staggered.split_off(wide_count / 2);
        for s in staggered {
            s.cancel();
            drop(s);
        }
        for _ in 0..2000 {
            if metrics.cancelled.load(Ordering::Relaxed) >= (wide_count + wide_count / 2) as u64 {
                break;
            }
            thread::sleep(Duration::from_micros(100));
        }
        for s in tail {
            s.cancel();
            drop(s);
        }
        wait_narrow_idle((wide_count * 2) as u64, "round 2 staggered Wide cancel");

        // Round 3: Narrow-mode simultaneous cancellation flushes gauges identically.
        let mut narrow_streams = Vec::with_capacity(2);
        for i in 0..2usize {
            let prompt: Vec<u32> = (0..12).map(|k| 80 + ((i * 3 + k) % 20) as u32).collect();
            let (inc, s) = make_dual_incoming(plain_prompt(prompt, 800, None), metrics.clone());
            dual_ingress.try_enqueue(vec![inc]).unwrap();
            narrow_streams.push(s);
        }
        coordinator.wake_all();
        for s in &mut narrow_streams {
            let first = s.first_token.take().unwrap().blocking_recv().unwrap();
            assert!(first.is_ok(), "unexpected Narrow stream failure: {first:?}");
        }
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);
        for s in narrow_streams {
            s.cancel();
            drop(s);
        }
        wait_narrow_idle((wide_count * 2 + 2) as u64, "round 3 Narrow bulk cancel");

        stop.store(true, Ordering::Release);
        drop(senders);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
    }

    #[test]
    fn dp4_ep4_dual_mode_wide_oversubscribed_cancel_flushes_pending_and_active_gauges() {
        let (mut config, manifest, frontend) = dual_catalog_fixture(2);
        config.limits.pages = 256;
        let total_slots = (config.limits.max_active * 4) as u64;
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, _split_chain, router, dual_ingress, metrics, stop, senders, threads) =
            spawn_dual_mode_cluster_with_chain(config, manifest, frontend, fabric, Vec::new());

        // Exceed the 16-slot fleet capacity so requests occupy both active slots and worker.pending.
        let total_reqs = (total_slots as usize) + 8;
        let mut streams = Vec::with_capacity(total_reqs);
        for i in 0..total_reqs {
            let prompt: Vec<u32> = (0..12).map(|k| 65 + ((i * 9 + k) % 26) as u32).collect();
            let (inc, s) = make_dual_incoming(plain_prompt(prompt, 800, None), metrics.clone());
            dual_ingress.try_enqueue(vec![inc]).unwrap();
            streams.push(s);
        }
        coordinator.wake_all();

        for _ in 0..400 {
            let snap = metrics.snapshot(true);
            if coordinator.mode() == ExecutionMode::Wide && snap.active > 0 && snap.pending > 0 {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(coordinator.mode(), ExecutionMode::Wide);
        assert!(
            metrics.snapshot(true).pending > 0,
            "oversubscribed Wide burst must publish non-zero flare_pending_requests"
        );

        for s in streams {
            s.cancel();
            drop(s);
        }
        for _ in 0..400 {
            if coordinator.mode() == ExecutionMode::Narrow
                && router.loads() == vec![0, 0, 0, 0]
                && metrics.cancelled.load(Ordering::Relaxed) == total_reqs as u64
            {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        assert_eq!(metrics.cancelled.load(Ordering::Relaxed), total_reqs as u64);
        thread::sleep(Duration::from_millis(20));
        assert_prometheus_idle_slot_gauges(
            &metrics,
            total_slots,
            "oversubscribed Wide cancel -> ReturnToNarrow",
        );

        stop.store(true, Ordering::Release);
        drop(senders);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
    }

    #[test]
    fn worker_admit_reports_progress_when_draining_rejected_pending_requests() {
        let (mut config, manifest, frontend) = dual_catalog_fixture(2);
        config.max_top_logprobs = 0;
        let (scheduler, _) =
            configure_dual_rank_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let stop = AtomicBool::new(false);
        let (_tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(8);
        let mut worker = new_dp_ep_worker(&config, &frontend, &stop, &metrics, scheduler, rx, 8);

        // 1. Unsupported logprobs rejection removes the pending item and reports progress.
        let mut logprob_prompt = plain_prompt(vec![65; 8], 4, None);
        logprob_prompt.logprobs = true;
        let (inc_lp, mut stream_lp) = make_dual_incoming(logprob_prompt, metrics.clone());
        worker.pending.push_back(inc_lp);
        assert!(matches!(
            worker.admit().unwrap(),
            std::ops::ControlFlow::Continue(true)
        ));
        assert!(worker.pending.is_empty());
        assert!(matches!(
            stream_lp.events.blocking_recv(),
            Some(GenerationEvent::AdmissionRejected(_))
        ));

        // 2. Context-length rejection from plan_admission removes the pending item and reports progress.
        let oversized_len = config.limits.max_sequence_tokens + 4;
        let (inc_ctx, mut stream_ctx) =
            make_dual_incoming(plain_prompt(vec![65; oversized_len], 4, None), metrics.clone());
        worker.pending.push_back(inc_ctx);
        assert!(matches!(
            worker.admit().unwrap(),
            std::ops::ControlFlow::Continue(true)
        ));
        assert!(worker.pending.is_empty());
        assert!(matches!(
            stream_ctx.events.blocking_recv(),
            Some(GenerationEvent::AdmissionRejected(_))
        ));
    }

    #[test]
    fn should_prefer_packed_prefill_over_single_guards_compact_w128_against_long_prompts() {
        const MS: u64 = 1_000_000;
        // 1. Short-prompt burst completing >= 2 prompts in one wave: packed always wins.
        assert!(should_prefer_packed_prefill_over_single(
            GraphKind::TerminalPrefill,
            160,
            2,
            40 * MS,
            80,
            1,
            35 * MS,
        ));
        // Mixed 2 short prompts (80 + 80) + 1 long prompt (128 chunk) completes 2 lanes -> packed wins.
        assert!(should_prefer_packed_prefill_over_single(
            GraphKind::TerminalPrefill,
            288,
            2,
            45 * MS,
            2_809,
            1,
            110 * MS,
        ));
        // 2. Two long prompts (2,809 & 2,535 tokens) sliced by w128 (256 tok, 0 completions) vs
        //    single-lane terminal_prefill3072 (2,809 tok, 1 completion): single-lane MUST win.
        assert!(!should_prefer_packed_prefill_over_single(
            GraphKind::TerminalPrefill,
            256,
            0,
            87 * MS,
            2_809,
            1,
            110 * MS,
        ));
        // 3. 16 long prompts (2,000 tok each) sliced by b16-w128-p2048 (2,048 tok, 0 completions)
        //    vs single-lane terminal_prefill2048 (2,000 tok, 1 completion): single-lane MUST win.
        assert!(!should_prefer_packed_prefill_over_single(
            GraphKind::TerminalPrefill,
            2_048,
            0,
            150 * MS,
            2_000,
            1,
            110 * MS,
        ));
        // 4. Equal work (2,048 vs 2,048) with 0 completions: single-lane wins (avoids splitting TTFT).
        assert!(!should_prefer_packed_prefill_over_single(
            GraphKind::TerminalPrefill,
            2_048,
            0,
            120 * MS,
            2_048,
            0,
            120 * MS,
        ));
        // 5. Larger encoder-only packed graph (4 x 1,024 = 4,096) vs single 2,048 with better rate:
        //    packed wins.
        assert!(should_prefer_packed_prefill_over_single(
            GraphKind::Prefill,
            4_096,
            0,
            180 * MS,
            2_048,
            0,
            110 * MS,
        ));
        // 6. Larger packed graph with worse per-token throughput than single-lane: single-lane wins.
        assert!(!should_prefer_packed_prefill_over_single(
            GraphKind::Prefill,
            4_096,
            0,
            300 * MS,
            2_048,
            0,
            110 * MS,
        ));
    }

    #[test]
    fn compact_w128_packed_terminal_prefill_defers_to_single_lane_on_long_prompts_in_narrow_and_wide()
    {
        let (mut config, mut manifest, frontend) = dual_catalog_fixture(4);
        config.limits.prefill_chunk_size = 256;
        // Replace legacy `packed_prefill4x256`/`terminal_packed_prefill4x256` with compact
        // `w64` terminal-only packed graphs (`B=4, T=64, P=256`) alongside `256`-token single-lane
        // graphs, mirroring Export 1f's `w128` vs `4096` geometry.
        manifest
            .graphs
            .retain(|g| !g.name.contains("packed_prefill"));
        config
            .contract
            .graphs
            .retain(|g| !g.graph.contains("packed_prefill"));
        let base_term = manifest
            .graphs
            .iter()
            .find(|g| g.name == "terminal_prefill256")
            .unwrap()
            .clone();
        let base_term_sem = config.contract.graph("terminal_prefill256").unwrap().clone();
        for name in [
            "packed-terminal-prefill-b4-w64-p256",
            "narrow-packed-terminal-prefill-b4-w64-p256",
        ] {
            let mut g = base_term.clone();
            g.name = name.into();
            g.kind = GraphKind::TerminalPrefill;
            g.batch_capacity = 4;
            g.token_capacity = 64;
            g.packed_token_capacity = 256;
            g.input_bindings.retain(|b| {
                b.buffer_name != "vision_token_indices" && b.buffer_name != "vision_feature_slot"
            });
            let mut sem = base_term_sem.clone();
            sem.graph = name.into();
            sem.inputs.retain(|inp| {
                inp.buffer != "vision_token_indices" && inp.buffer != "vision_feature_slot"
            });
            manifest.graphs.push(g);
            config.contract.graphs.push(sem);
        }
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        crate::model::catalog::validate(&config, &manifest).unwrap();

        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let stop = AtomicBool::new(false);

        let run_selector_check = |narrow: bool, lens: &[usize]| -> (bool, usize) {
            let (sched, dual_cat) =
                configure_dual_rank_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
            let (_tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(8);
            let mut worker = new_dp_ep_worker(&config, &frontend, &stop, &metrics, sched, rx, 8);
            worker.dual_catalog = dual_cat;
            sync_scheduler_mode(
                &mut worker,
                if narrow {
                    ExecutionMode::Narrow
                } else {
                    ExecutionMode::Wide
                },
            )
            .unwrap();
            let mut fence = 1u64;
            for (idx, &len) in lens.iter().enumerate() {
                let mut sp = plain_prompt(
                    (0..len as u32).map(|t| 10_000 * (idx as u32 + 1) + t).collect(),
                    4,
                    None,
                );
                sp.preserve_message_anchor = false;
                let (inc, _stream) = make_dual_incoming(sp, metrics.clone());
                let _ = worker.scheduler.admit(inc.spec(true)).unwrap();
            }
            while let Some(init) = worker.scheduler.plan_rank_local() {
                worker.scheduler.commit(&init, Fence(fence)).unwrap();
                let mut recs = vec![CompletionRecord::default(); config.limits.request_slots];
                for lane in &init.lanes {
                    let req = worker.scheduler.request(lane.request).unwrap();
                    recs[lane.request.slot as usize] = CompletionRecord {
                        generation: lane.request.generation as i64,
                        submission_sequence: fence as i64,
                        consumed_tokens: req.consumed_tokens as i64,
                        generated_tokens: req.generated_tokens as i64,
                        token_id: -1,
                        status: 1,
                        error_code: 0,
                        reserved: 0,
                        vector: None,
                    };
                }
                worker
                    .scheduler
                    .complete(Fence(fence), &recs, Default::default())
                    .unwrap();
                fence += 1;
            }
            let summary = worker.scheduler.dp_ep_ready_summary();
            let (prop, _plan) = if narrow {
                worker
                    .scheduler
                    .with_checkpoint_planning_scope(|| {
                        select_best_prefill_proposal_family(&worker, &catalog, summary, true)
                    })
                    .expect("narrow prefill proposal")
            } else {
                select_wide_prefill_for_class(
                    &worker,
                    &catalog,
                    summary,
                    crate::execution::CollectiveClass::FullMainOnly,
                )
                .expect("wide FullMainOnly prefill proposal")
            };
            (prop.packed, prop.work_tokens)
        };

        // Two 200-token prompts (> w64) in BOTH Narrow and Wide must pick single-lane 256
        // (`work_tokens = 200`, `packed = false`) rather than w64 packed (`work_tokens = 128`).
        assert_eq!(
            run_selector_check(true, &[200, 190]),
            (false, 200),
            "Narrow must choose single-lane 256 over w64 packed on concurrent long prompts"
        );
        assert_eq!(
            run_selector_check(false, &[200, 190]),
            (false, 200),
            "Wide must choose single-lane 256 over w64 packed on concurrent long prompts"
        );

        // Two 48-token prompts (<= w64) in BOTH Narrow and Wide must still pick packed w64
        // (`work_tokens = 96`, `packed = true`) and finish both in one wave.
        assert_eq!(
            run_selector_check(true, &[48, 48]),
            (true, 96),
            "Narrow must keep packed w64 on concurrent short prompts"
        );
        assert_eq!(
            run_selector_check(false, &[48, 48]),
            (true, 96),
            "Wide must keep packed w64 on concurrent short prompts"
        );
    }

    #[test]
    fn narrow_step_prefers_prefill_up_to_streak_limit_and_yields_to_decode() {
        assert!(should_choose_narrow_prefill(0));
        assert!(should_choose_narrow_prefill(1));
        assert!(!should_choose_narrow_prefill(NARROW_MAX_PREFILL_STREAK));
        assert!(!should_choose_narrow_prefill(NARROW_MAX_PREFILL_STREAK + 1));

        let (config, manifest, frontend) = dual_catalog_fixture(4);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let stop = AtomicBool::new(false);
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let backend = MockRankBackend::new(0, manifest.clone(), &config, fabric, Vec::new());
        let (scheduler, dual_cat) =
            configure_dual_rank_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
        let (_tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
        let mut worker = new_dp_ep_worker(&config, &frontend, &stop, &metrics, scheduler, rx, 16);
        worker.dual_catalog = dual_cat;
        sync_scheduler_mode(&mut worker, ExecutionMode::Narrow).unwrap();

        // Admit slot 0 first and advance it into Decode, then admit slot 1 into Prefill.
        let (inc0, _s0) = make_dual_incoming(plain_prompt(vec![11; 32], 4, None), metrics.clone());
        let (inc1, _s1) = make_dual_incoming(plain_prompt(vec![22; 128], 4, None), metrics.clone());
        let h0 = worker.scheduler.admit(inc0.spec(true)).unwrap();
        let mut fence = 1u64;
        let drain_rank_local = |worker: &mut Worker<'_>, fence: &mut u64| {
            while let Some(plan) = worker.scheduler.plan_rank_local() {
                worker.scheduler.commit(&plan, Fence(*fence)).unwrap();
                let mut recs = vec![CompletionRecord::default(); config.limits.request_slots];
                for lane in &plan.lanes {
                    let req = worker.scheduler.request(lane.request).unwrap();
                    recs[lane.request.slot as usize] = CompletionRecord {
                        generation: lane.request.generation as i64,
                        submission_sequence: *fence as i64,
                        consumed_tokens: req.consumed_tokens as i64,
                        generated_tokens: req.generated_tokens as i64,
                        token_id: -1,
                        status: 1,
                        ..Default::default()
                    };
                }
                worker
                    .scheduler
                    .complete(Fence(*fence), &recs, Default::default())
                    .unwrap();
                *fence += 1;
            }
        };
        drain_rank_local(&mut worker, &mut fence);
        // Complete prefill on slot 0 so slot 0 enters Decode.
        let init_summary = worker.scheduler.dp_ep_ready_summary();
        let (_pf_prop, pf_prop_plan) = worker
            .scheduler
            .with_checkpoint_planning_scope(|| {
                select_best_prefill_proposal_family(&worker, &catalog, init_summary, true)
            })
            .expect("narrow prefill proposal for slot 0");
        let pf0 = pf_prop_plan.into_scheduled_plan(&worker.scheduler);
        assert_eq!(pf0.lanes.len(), 1);
        assert_eq!(pf0.lanes[0].request, h0);
        worker.scheduler.commit(&pf0, Fence(fence)).unwrap();
        let mut recs = vec![CompletionRecord::default(); config.limits.request_slots];
        recs[h0.slot as usize] = CompletionRecord {
            generation: h0.generation as i64,
            submission_sequence: fence as i64,
            consumed_tokens: 32,
            generated_tokens: 1,
            token_id: 7,
            status: 1,
            ..Default::default()
        };
        worker
            .scheduler
            .complete(Fence(fence), &recs, Default::default())
            .unwrap();
        fence += 1;
        drain_rank_local(&mut worker, &mut fence);
        // Now admit slot 1 and drain its Init so slot 1 is ready for Prefill while slot 0 decodes.
        let _h1 = worker.scheduler.admit(inc1.spec(true)).unwrap();
        drain_rank_local(&mut worker, &mut fence);

        let summary = worker.scheduler.dp_ep_ready_summary();
        assert_eq!(summary.ready_decode_lanes, 1);
        assert_eq!(summary.ready_prefill_lanes, 1);

        // Prefill-first at decode_wait_waves = 0 and 1 (even with prefill_wait_waves = 0).
        for decode_wait in 0..NARROW_MAX_PREFILL_STREAK {
            let step = plan_narrow_step(&worker, &backend, &catalog, 0, decode_wait).unwrap();
            let NarrowStep::Compute { graph_index, .. } = step else {
                panic!("expected Narrow prefill Compute at decode_wait={decode_wait}, got {step:?}");
            };
            assert!(
                catalog.graph(graph_index).kind.is_prefill(),
                "decode_wait={decode_wait} must run Narrow prefill immediately, got {:?}",
                catalog.graph(graph_index).kind
            );
        }
        // Once decode has waited NARROW_MAX_PREFILL_STREAK waves, yield to decode.
        let decode_step =
            plan_narrow_step(&worker, &backend, &catalog, 0, NARROW_MAX_PREFILL_STREAK).unwrap();
        let is_decode = match decode_step {
            NarrowStep::SplitSpeculative { .. } => true,
            NarrowStep::Compute { graph_index, .. } => {
                !catalog.graph(graph_index).kind.is_prefill()
            }
            _ => false,
        };
        assert!(
            is_decode,
            "decode_wait={NARROW_MAX_PREFILL_STREAK} must yield to Narrow decode"
        );
    }

    #[test]
    fn dp4_ep4_dual_mode_narrow_coalesces_cold_shared_prefix_without_hol_blocking() {
        let (mut config, manifest, frontend) = dual_catalog_fixture(4);
        config.limits.max_sequence_tokens = 2048;
        config.limits.pages = 512;
        config.limits.snapshots = 32;
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, _router, dual_ingress, metrics, stop, _senders, threads) =
            spawn_dual_mode_cluster(
                config.clone(),
                manifest,
                frontend,
                fabric.clone(),
                vec![256],
            );
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        // 3 concurrent cold requests sharing a 1,024-token system prompt boundary plus distinct
        // 128-token user suffixes, followed by an unrelated 512-token prompt (4 total <= narrow=4).
        // Only 1 leader should prefill the 1,024-token shared prefix (4 x 256-token chunks); the
        // 2 followers must coalesce in pending, restore the published 1,024-token checkpoint, and
        // prefill only their 128-token suffix, while the unrelated prompt finishes without HOL.
        let shared_sys: Vec<u32> = (0..1_024).map(|i| 1_000 + (i % 197)).collect();
        let mut streams = Vec::new();
        for i in 0..3u32 {
            let mut tokens = shared_sys.clone();
            tokens.extend((0..128).map(|j| 4_000 + i * 256 + j));
            let mut prompt = plain_prompt(tokens, 3, None);
            prompt.message_boundaries = vec![1_024];
            let (inc, stream) = make_dual_incoming(prompt, metrics.clone());
            dual_ingress.try_enqueue(vec![inc]).unwrap();
            streams.push(stream);
        }
        let unrelated_tokens: Vec<u32> = (0..512).map(|i| 9_000 + (i % 131)).collect();
        let (unrelated_inc, unrelated_stream) =
            make_dual_incoming(plain_prompt(unrelated_tokens, 3, None), metrics.clone());
        dual_ingress.try_enqueue(vec![unrelated_inc]).unwrap();
        streams.push(unrelated_stream);

        coordinator.wake_all();
        for stream in streams {
            let (toks, _, _, _) = drain_generation(stream);
            assert!(!toks.is_empty());
        }
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);

        let launches = fabric.launches();
        // Count rank-0 Narrow prefill and Restore launches:
        // Without coalescing: 3 * 5 (shared + suffix) + 2 (unrelated) = 17 rank-0 prefill launches
        // and 0 Restore launches.
        // With Narrow prefix coalescing: 1 leader (5 prefill chunks) + 2 followers (1 suffix chunk
        // each after Restore, or 1 packed wave) + 1 unrelated (2 chunks) <= 9 rank-0 prefills and
        // >= 1 Restore launch across the 2 followers.
        let r0_prefills = launches
            .iter()
            .filter(|(rank, _, kind, is_narrow, _)| *rank == 0 && *is_narrow && kind.is_prefill())
            .count();
        let r0_restores = launches
            .iter()
            .filter(|(rank, _, kind, _, _)| *rank == 0 && *kind == GraphKind::Restore)
            .count();
        let wide_compute = launches
            .iter()
            .filter(|(_, _, kind, is_narrow, _)| {
                !*is_narrow
                    && !matches!(
                        kind,
                        GraphKind::Init
                            | GraphKind::Restore
                            | GraphKind::Snapshot
                            | GraphKind::Vision
                    )
            })
            .count();
        assert_eq!(wide_compute, 0, "cold shared burst <= narrow_lanes must stay Narrow");
        assert!(
            r0_restores >= 1,
            "coalesced Narrow followers must restore the published shared checkpoint (restores={r0_restores}, prefills={r0_prefills})"
        );
        assert!(
            r0_prefills <= 10,
            "Narrow prefix coalescing must skip redundant 1,024-token follower prefills (got {r0_prefills} rank-0 prefills; uncoalesced would be ~17)"
        );

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for t in threads {
            t.join().unwrap().unwrap();
        }
    }

    #[test]
    fn dual_mode_ingress_wide_atomic_counters_track_queue_and_fast_path() {
        let (config, mut manifest, _frontend) = dp_ep_test_config_and_manifest();
        // Append narrow-* mirror graphs so DpEpCatalog accepts a dual-catalog contract.
        for g in manifest.graphs.clone() {
            if matches!(
                g.kind,
                GraphKind::Prefill
                    | GraphKind::TerminalPrefill
                    | GraphKind::Resume
                    | GraphKind::Speculative
            ) {
                let mut narrow = g;
                narrow.name = format!("narrow-{}", narrow.name);
                manifest.graphs.push(narrow);
            }
        }
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 2,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 2,
            },
        )
        .unwrap();
        let coord = DpEpCoordinator::new(catalog);
        let router = Arc::new(DpRouter::new(2, 4));
        let dual = DualModeIngress::new(router.clone(), 2, 16);
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 2,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let make_req = |tokens: Vec<u32>| {
            let prompt = plain_prompt(tokens, 4, None);
            let (_, guard) = router.route(&prompt.tokens);
            let (mut inc, handle) = make_incoming(prompt, metrics.clone(), guard);
            inc._rank_load = None;
            (inc, handle)
        };

        // Empty queues stay at zero and drain_wide_for_rank returns empty via the lock-free path.
        assert_eq!(dual.pending_queue_len.load(Ordering::Acquire), 0);
        assert_eq!(dual.wide_queue_lens[0].load(Ordering::Acquire), 0);
        assert_eq!(dual.wide_queue_lens[1].load(Ordering::Acquire), 0);
        assert!(dual.drain_wide_for_rank(0, &coord).is_empty());
        assert!(dual.drain_wide_for_rank(1, &coord).is_empty());

        // Enqueue in Narrow mode updates pending_queue_len without routing to Wide yet.
        let (inc_a, _gen_a) = make_req(vec![10, 20, 30]);
        dual.try_enqueue(vec![inc_a]).unwrap();
        assert_eq!(dual.pending_queue_len.load(Ordering::Acquire), 1);
        assert!(dual.drain_wide_for_rank(0, &coord).is_empty());

        // Transition coordinator to Wide via agree_narrow_to_wide and drain from both ranks.
        std::thread::scope(|s| {
            let t0 = s.spawn(|| coord.agree_narrow_to_wide(0, Ok(())).unwrap());
            let t1 = s.spawn(|| coord.agree_narrow_to_wide(1, Ok(())).unwrap());
            t0.join().unwrap();
            t1.join().unwrap();
        });
        assert_eq!(coord.mode(), ExecutionMode::Wide);

        let mut drained = dual.drain_wide_for_rank(0, &coord);
        drained.extend(dual.drain_wide_for_rank(1, &coord));
        assert_eq!(drained.len(), 1);
        assert_eq!(dual.pending_queue_len.load(Ordering::Acquire), 0);
        assert_eq!(dual.wide_queue_lens[0].load(Ordering::Acquire), 0);
        assert_eq!(dual.wide_queue_lens[1].load(Ordering::Acquire), 0);

        // Enqueue again in Wide mode and close_and_fail_all resets all atomic mirrors to zero.
        let (inc_b, _gen_b) = make_req(vec![40, 50, 60]);
        dual.try_enqueue(vec![inc_b]).unwrap();
        assert_eq!(dual.pending_queue_len.load(Ordering::Acquire), 1);
        dual.close_and_fail_all(&Error::execution(ExecutionError::Closed, "shutdown"));
        assert_eq!(dual.pending_queue_len.load(Ordering::Acquire), 0);
        assert_eq!(dual.wide_queue_lens[0].load(Ordering::Acquire), 0);
        assert_eq!(dual.wide_queue_lens[1].load(Ordering::Acquire), 0);
    }

    #[test]
    fn pre_wave_split_chain_state_ignores_reasoning_disabled_and_prefill_only_grammars() {
        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let stop = Arc::new(AtomicBool::new(false));
        let (_tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(8);
        let scheduler = configure_rank_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
        let mut worker = new_dp_ep_worker(&config, &frontend, &stop, &metrics, scheduler, rx, 8);

        let tok = byte_tokenizer();
        let compiler = GrammarCompiler::new(&tok, config.contract.vocabulary, &[256], &[]).unwrap();
        let schema = json!({
            "type": "object",
            "properties": { "ok": { "const": true } },
            "required": ["ok"],
            "additionalProperties": false
        });

        // Admit two requests carrying compiled grammars: slot 0 moves to Decode in reasoning mode
        // (`AdmissionGrammar::Disabled`), slot 1 remains in Prefill with `AdmissionGrammar::Masked`.
        let (inc0, _s0) = make_dual_incoming(
            plain_prompt(vec![65, 66, 67, 68], 32, Some(compiler.compile_json_schema(&schema).unwrap())),
            metrics.clone(),
        );
        let (inc1, _s1) = make_dual_incoming(
            plain_prompt(vec![69, 70, 71, 72], 32, Some(compiler.compile_json_schema(&schema).unwrap())),
            metrics.clone(),
        );
        worker.pending.push_back(inc0);
        worker.pending.push_back(inc1);
        let _ = worker.admit().unwrap();

        let slot0 = worker.active[0].as_ref().unwrap().request;
        let slot1 = worker.active[1].as_ref().unwrap().request;
        // Complete rank-local Init maintenance so both admitted requests enter Prefill.
        let init_step = worker.scheduler.plan_rank_local_maintenance().unwrap();
        worker.scheduler.commit(&init_step, Fence(1)).unwrap();
        let mut init_recs = vec![CompletionRecord::default(); config.limits.request_capacity()];
        for lane in &init_step.lanes {
            init_recs[lane.request.slot as usize] = CompletionRecord {
                generation: lane.request.generation as i64,
                submission_sequence: 1,
                consumed_tokens: 0,
                generated_tokens: 0,
                token_id: -1,
                status: 1,
                ..Default::default()
            };
        }
        worker
            .scheduler
            .complete(Fence(1), &init_recs, ExecutionTiming::default())
            .unwrap();
        // Simulate terminal prefill completing on slot 0 and entering unconstrained reasoning.
        let step0 = worker
            .scheduler
            .plan_single_prefill(GraphKind::TerminalPrefill, 256)
            .unwrap();
        assert_eq!(step0.lanes[0].request, slot0);
        worker.scheduler.commit(&step0, Fence(2)).unwrap();
        let mut recs = vec![CompletionRecord::default(); config.limits.request_capacity()];
        recs[slot0.slot as usize] = CompletionRecord {
            generation: slot0.generation as i64,
            submission_sequence: 2,
            consumed_tokens: 4,
            generated_tokens: 1,
            token_id: 65,
            status: 1,
            ..Default::default()
        };
        worker
            .scheduler
            .complete(Fence(2), &recs, ExecutionTiming::default())
            .unwrap();
        // Complete post-prefill Snapshot maintenance if scheduled so slot 0 transitions to Decode.
        if let Some(snap_step) = worker.scheduler.plan_rank_local_maintenance() {
            worker.scheduler.commit(&snap_step, Fence(3)).unwrap();
            let mut snap_recs = vec![CompletionRecord::default(); config.limits.request_capacity()];
            for lane in &snap_step.lanes {
                snap_recs[lane.request.slot as usize] = CompletionRecord {
                    generation: lane.request.generation as i64,
                    submission_sequence: 3,
                    consumed_tokens: 4,
                    generated_tokens: 1,
                    token_id: -1,
                    status: 1,
                    ..Default::default()
                };
            }
            worker
                .scheduler
                .complete(Fence(3), &snap_recs, ExecutionTiming::default())
                .unwrap();
        }
        worker.admissions[slot0.slot as usize]
            .as_mut()
            .unwrap()
            .set_grammar(crate::model::AdmissionGrammar::Disabled);

        // Slot 0 is in Decode with `prompt.grammar.is_some()` but `AdmissionGrammar::Disabled`;
        // slot 1 is still in Prefill with `AdmissionGrammar::Masked`. Decode wave must allow chaining!
        assert_eq!(
            worker.scheduler.request(slot0).unwrap().phase,
            crate::scheduler::RequestPhase::Decode
        );
        assert_eq!(
            worker.scheduler.request(slot1).unwrap().phase,
            crate::scheduler::RequestPhase::Prefill
        );
        assert!(worker.admissions[slot1.slot as usize].as_ref().unwrap().grammar.mask().is_some());
        assert_eq!(pre_wave_split_chain_state(&worker), (false, 1));

        // UnmaskedEnabled during reasoning must also stay chain-eligible.
        worker.admissions[slot0.slot as usize]
            .as_mut()
            .unwrap()
            .set_grammar(crate::model::AdmissionGrammar::UnmaskedEnabled);
        assert_eq!(pre_wave_split_chain_state(&worker), (false, 1));

        // The instant slot 0 transitions to Masked during Decode, chaining must disable immediately.
        let mask_words = config.contract.vocabulary.div_ceil(32);
        worker.admissions[slot0.slot as usize]
            .as_mut()
            .unwrap()
            .set_grammar(crate::model::AdmissionGrammar::Masked(vec![0x55; mask_words]));
        assert_eq!(pre_wave_split_chain_state(&worker), (true, 1));

        // Reset slot 0 to Disabled while slot 1 remains Masked in Prefill, and verify
        // `plan_speculative_shape` plans strictly Decode-phase unmasked lanes matching
        // `pre_wave_split_chain_state == (false, 1)`.
        worker.admissions[slot0.slot as usize]
            .as_mut()
            .unwrap()
            .set_grammar(crate::model::AdmissionGrammar::Disabled);
        assert_eq!(pre_wave_split_chain_state(&worker), (false, 1));
        let spec_plan = worker
            .scheduler
            .plan_speculative_shape(1, 8, 7, 8)
            .expect("unmasked Decode slot0 must plan into speculative shape");
        assert_eq!(spec_plan.lanes.len(), 1);
        assert_eq!(spec_plan.lanes[0].request, slot0);
        assert_eq!(
            worker.scheduler.request(spec_plan.lanes[0].request).unwrap().phase,
            crate::scheduler::RequestPhase::Decode
        );
        assert!(
            worker.admissions[spec_plan.lanes[0].request.slot as usize]
                .as_ref()
                .unwrap()
                .grammar
                .mask()
                .is_none()
        );
    }

    #[test]
    fn dp4_ep4_split_chain_single_candidate_chains_from_wave_one_end_to_end() {
        let (mut config, mut manifest, frontend) = dual_catalog_split_only_fixture(2);
        // Keep only `P=32` on the Wide `b4` split ladder so `resolve_single_candidate_plan`
        // immediately resolves the unique covering rung on wave 1 without 3-wave warmup.
        manifest.graphs.retain(|g| {
            g.name != "packed-verify4x8-drafts7-tokens8"
                && g.name != "packed-verify4x8-drafts7-tokens16"
        });
        config
            .contract
            .graphs
            .retain(|gc| manifest.graphs.iter().any(|g| g.name == gc.graph));
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        fabric.set_confidence_override(Some(0.95));
        let (coordinator, split_chain, _router, dual_ingress, metrics, stop, senders, threads) =
            spawn_dual_mode_cluster_with_chain(config, manifest, frontend, fabric.clone(), Vec::new());

        // Enqueue 12 unmasked requests (3 lanes/rank -> Wide b4 single-verifier `[P=32]`).
        let mut streams = Vec::new();
        for i in 0..12u32 {
            let prompt: Vec<u32> = (0..12).map(|k| 65 + i * 7 + (k % 8)).collect();
            let (inc, s) = make_dual_incoming(plain_prompt(prompt, 49, None), metrics.clone());
            dual_ingress.try_enqueue(vec![inc]).unwrap();
            streams.push(s);
        }
        coordinator.wake_all();

        for s in streams {
            let (toks, _, reason, _) = drain_generation(s);
            assert_eq!(reason, "length");
            assert_eq!(toks.len(), 49);
        }

        stop.store(true, Ordering::Release);
        drop(senders);
        coordinator.wake_all();
        for handle in threads {
            handle.join().unwrap().unwrap();
        }

        let (midpoint_waves, chained_waves, fallbacks) = split_chain.stats();
        assert_eq!(
            midpoint_waves, 0,
            "single covering verifier rung must chain from wave 1 without warmup midpoints"
        );
        assert!(
            chained_waves >= 3,
            "expected wave-1+ single-candidate chaining across b4 decode waves, got {chained_waves}"
        );
        assert_eq!(fallbacks, 0);
    }

    #[test]
    fn dp4_ep4_hetero_split_settled_multi_rung_prestages_audits_and_recovers_on_shift() {
        let (mut config, mut manifest, frontend) = dual_catalog_split_only_fixture(2);
        manifest.graphs.retain(|g| !g.is_narrow());
        config
            .contract
            .graphs
            .retain(|gc| manifest.graphs.iter().any(|g| g.name == gc.graph));
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        config.limits.max_sequence_tokens = 4096;
        config.limits.pages = 1024;
        config.parallelism = ParallelismContract::DpEp {
            world_size: 4,
            ep_hetero_recv_tokens: 8192,
            ep_max_local_tokens: 0,
            dp_ep_narrow_max_fleet_concurrency: 0,
        };
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));

        // Seed graph durations so high confidence (0.95) settles on `tokens8` while low confidence
        // (0.01) unambiguously prefers `tokens2`, exercising 3-wave warmup -> settled multi-rung
        // shadow pre-staging -> Phase-2 shadow retrospective audit -> 1-wave drift recovery.
        let mut graph_gpu_ns_by_name = HashMap::new();
        for (idx, g) in manifest.graphs.iter().enumerate() {
            if g.kind.is_prefill() {
                coordinator.record_graph_duration_for_test(idx, 60_000_000, true);
                graph_gpu_ns_by_name.insert(g.name.clone(), 60_000_000);
            } else if g.name == "packed-verify1x8-drafts7-tokens2" {
                coordinator.record_graph_duration_for_test(idx, 40_000_000, true);
                graph_gpu_ns_by_name.insert(g.name.clone(), 40_000_000);
            } else if g.name == "packed-verify1x8-drafts7-tokens4" {
                coordinator.record_graph_duration_for_test(idx, 60_000_000, true);
                graph_gpu_ns_by_name.insert(g.name.clone(), 60_000_000);
            } else if g.name == "packed-verify1x8-drafts7-tokens8" {
                coordinator.record_graph_duration_for_test(idx, 120_000_000, true);
                graph_gpu_ns_by_name.insert(g.name.clone(), 120_000_000);
            } else if g.name.contains("packed-proposal") {
                graph_gpu_ns_by_name.insert(g.name.clone(), 20_000_000);
            }
        }

        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));
        let mut fabric = MockEpFabric::new(4, 8192);
        fabric.graph_gpu_ns_by_name = Some(graph_gpu_ns_by_name);
        fabric.set_confidence_override(Some(0.95));
        // Trigger a sharp confidence drop after 18 SplitVerify launches (6 waves x 3 decoding ranks)
        // so settled multi-rung shadow pre-staging has already warmed up (3 waves) and hit >=2
        // prestaged waves before retrospective auditing detects the regime shift.
        fabric.arm_confidence_shift_at_split_verifies(18, 0.01);
        let fabric = Arc::new(fabric);

        let mut senders = Vec::new();
        let mut threads = Vec::new();
        for rank in 0..4usize {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(64);
            senders.push(tx);
            let r_cfg = config.clone();
            let r_fe = frontend.clone();
            let r_stop = stop.clone();
            let r_metrics = metrics.clone();
            let r_fleet = fleet_metrics.clone();
            let r_coord = coordinator.clone();
            let r_manifest = manifest.clone();
            let r_fabric = fabric.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_rank_scheduler(&r_cfg, &r_manifest, PolicyConfig::default())?;
                let inputs = crate::model::Inputs::new(&r_cfg, &r_manifest)?;
                let mut worker =
                    new_dp_ep_worker(&r_cfg, &r_fe, &r_stop, &r_metrics, scheduler, rx, 64);
                worker.inputs = Some(inputs);
                let mut backend =
                    MockRankBackend::new(rank, r_manifest, &r_cfg, r_fabric, Vec::new());
                let result = run_dp_ep_rank(rank, &mut worker, &mut backend, &r_coord, &r_fleet);
                if let Err(err) = &result {
                    r_coord.abort(err.clone());
                }
                result
            }));
        }

        // Ranks 1..3 hold 1 long decode stream each (`b1` multi-rung ladder `[tokens2, tokens4,
        // tokens8]`). Send 12 sequential short `FullMainOnly` terminal prefills (`max_new = 1`)
        // to rank 0 one-by-one (draining each before sending the next), guaranteeing >=10
        // multi-rung `HeteroSplit` waves in lockstep with ranks 1..3 with zero sleep races.
        let mut decode_streams = Vec::new();
        for r in 1..4usize {
            let (inc, s) = make_dual_incoming(
                plain_prompt(vec![20 + r as u32; 12], 180, None),
                metrics.clone(),
            );
            senders[r].send(vec![inc]).unwrap();
            decode_streams.push((180usize, s));
        }
        coordinator.wake_all();
        for i in 0..12u32 {
            let prompt: Vec<u32> = (0..24).map(|k| 100 + i * 31 + k).collect();
            let (inc, s) = make_dual_incoming(plain_prompt(prompt, 1, None), metrics.clone());
            senders[0].send(vec![inc]).unwrap();
            coordinator.wake_all();
            let (toks, _, reason, _) = drain_generation(s);
            assert_eq!(reason, "length");
            assert_eq!(toks.len(), 1);
        }

        for (want, s) in decode_streams {
            let (toks, _, reason, _) = drain_generation(s);
            assert_eq!(reason, "length");
            assert_eq!(toks.len(), want);
        }

        stop.store(true, Ordering::Release);
        drop(senders);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }

        let (hits, audits, fallbacks) = metrics.hetero_split_prestage_stats();
        assert!(
            hits >= 3,
            "expected settled multi-rung HeteroSplit shadow pre-stage hits, got hits={hits} audits={audits} fallbacks={fallbacks}"
        );
        assert!(
            audits >= 3,
            "expected multi-rung retrospective audits in Phase-2 shadow, got hits={hits} audits={audits} fallbacks={fallbacks}"
        );
        assert!(
            fallbacks >= 1,
            "expected confidence shift to trigger >=1 retrospective fallback, got hits={hits} audits={audits} fallbacks={fallbacks}"
        );
        let rendered = metrics.render();
        assert!(
            rendered.contains(&format!("flare_hetero_split_prestage_hits_total {hits}\n")),
            "{rendered}"
        );
        assert!(
            rendered.contains(&format!("flare_hetero_split_prestage_audits_total {audits}\n")),
            "{rendered}"
        );
        assert!(
            rendered.contains(&format!(
                "flare_hetero_split_prestage_fallbacks_total {fallbacks}\n"
            )),
            "{rendered}"
        );
    }

    #[test]
    fn dp4_ep4_split_chain_mixed_masked_rank_defers_midpoint_while_peers_stream_chain() {
        let (mut config, mut manifest, frontend) = dual_catalog_split_only_fixture(2);
        manifest.graphs.retain(|g| !g.is_narrow());
        config
            .contract
            .graphs
            .retain(|gc| manifest.graphs.iter().any(|g| g.name == gc.graph));
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        config.parallelism = ParallelismContract::DpEp {
            world_size: 4,
            ep_hetero_recv_tokens: 1024,
            ep_max_local_tokens: 1024,
            dp_ep_narrow_max_fleet_concurrency: 0,
        };
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        fabric.set_confidence_override(Some(0.95));
        // Drop confidence mid-run after unmasked peers have chained >=6 proposals (2+ mixed
        // settled waves across 3 unmasked peers) to confirm mixed masked deferral also recovers.
        fabric.arm_confidence_shift_at_chained_proposals(6, 0.01);

        let long_val = "a".repeat(96);
        let expected_json = format!("{{\"payload\":\"{long_val}\"}}");
        let mut grammar_target: Vec<u32> = expected_json.bytes().map(u32::from).collect();
        grammar_target.push(256);

        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let split_chain = Arc::new(DpEpSplitChain::new(4));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));
        let mut senders = Vec::with_capacity(4);
        let mut threads = Vec::new();
        for rank in 0..4usize {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(32);
            senders.push(tx);
            let r_cfg = config.clone();
            let r_fe = frontend.clone();
            let r_stop = stop.clone();
            let r_metrics = metrics.clone();
            let r_fleet = fleet_metrics.clone();
            let r_coord = coordinator.clone();
            let r_chain = split_chain.clone();
            let r_manifest = manifest.clone();
            let r_fabric = fabric.clone();
            let r_target = grammar_target.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_scheduler(&r_cfg, &r_manifest, PolicyConfig::default())?;
                let inputs = crate::model::Inputs::new(&r_cfg, &r_manifest)?;
                let mut worker =
                    new_dp_ep_worker(&r_cfg, &r_fe, &r_stop, &r_metrics, scheduler, rx, 32);
                worker.inputs = Some(inputs);
                let mut backend =
                    MockRankBackend::new(rank, r_manifest, &r_cfg, r_fabric, r_target);
                let result = run_dp_ep_rank_with_chain(
                    rank,
                    &mut worker,
                    &mut backend,
                    &r_coord,
                    &r_fleet,
                    None,
                    Some(r_chain.as_ref()),
                );
                if let Err(err) = &result {
                    r_coord.abort(err.clone());
                    worker.fail_all(err);
                }
                result
            }));
        }

        let tok = byte_tokenizer();
        let compiler =
            GrammarCompiler::new(&tok, config.contract.vocabulary, &[256], &[]).unwrap();
        let schema = json!({
            "type": "object",
            "properties": { "payload": { "type": "string", "minLength": 96, "maxLength": 96 } },
            "required": ["payload"],
            "additionalProperties": false
        });

        // Rank 0 runs 2 streaming JSON-schema lanes; Ranks 1..3 run 2 unconstrained lanes each.
        let mut masked_streams = Vec::new();
        for i in 0..2u32 {
            let prompt: Vec<u32> = (0..10).map(|k| 70 + i * 7 + (k % 5)).collect();
            let matcher = compiler.compile_json_schema(&schema).unwrap();
            let (inc, s) =
                make_dual_incoming(plain_prompt(prompt, 128, Some(matcher)), metrics.clone());
            senders[0].send(vec![inc]).unwrap();
            masked_streams.push(s);
        }
        let mut plain_streams = Vec::new();
        for rank in 1..4usize {
            for i in 0..2u32 {
                let prompt: Vec<u32> =
                    (0..10).map(|k| 110 + (rank as u32) * 19 + i * 7 + (k % 5)).collect();
                let (inc, s) =
                    make_dual_incoming(plain_prompt(prompt, 157, None), metrics.clone());
                senders[rank].send(vec![inc]).unwrap();
                plain_streams.push(s);
            }
        }
        coordinator.wake_all();

        for s in masked_streams {
            let (toks, _, reason, _) = drain_generation(s);
            assert_eq!(reason, "stop");
            let out: String = toks
                .iter()
                .filter(|&&t| t < 256)
                .map(|&t| t as u8 as char)
                .collect();
            assert_eq!(out, expected_json);
        }
        for s in plain_streams {
            let (toks, _, reason, _) = drain_generation(s);
            assert_eq!(reason, "length");
            assert_eq!(toks.len(), 157);
        }

        stop.store(true, Ordering::Release);
        drop(senders);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }

        let (_, _, fallbacks) = split_chain.stats();
        let masked_waves = split_chain.masked_deferred_waves();
        let deferrals = metrics.split_masked_midpoint_deferrals();
        assert!(
            masked_waves >= 2,
            "mixed masked wave must settle and resolve without midpoint barrier (masked_waves={masked_waves})"
        );
        assert!(
            deferrals >= 2,
            "masked rank must execute settled masked midpoint deferral (deferrals={deferrals})"
        );
        assert!(
            fabric.chained_proposals.load(Ordering::Relaxed) >= 6,
            "unmasked peer ranks must keep stream-chaining while rank 0 defers masked midpoint"
        );
        assert!(
            fabric.multi_token_grammar_verifies.load(Ordering::Relaxed) >= 1,
            "packed grammar verification must remain active throughout deferred masked waves"
        );
        assert!(
            fallbacks >= 1,
            "confidence shift during mixed masked deferral must trigger retrospective fallback"
        );
        let rendered = metrics.render();
        assert!(
            rendered.contains(&format!(
                "flare_split_masked_midpoint_deferrals_total {deferrals}\n"
            )),
            "{rendered}"
        );
    }

    #[test]
    fn dp4_ep4_split_chain_draft_independent_oneshot_and_remaining_one_stream_chain() {
        // Part 1: Verify `pre_wave_split_chain_state` treats both one-shot admission masks
        // (`prompt.grammar.is_none()`) and `remaining == 1` streaming grammars as draft-independent.
        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let stop = Arc::new(AtomicBool::new(false));
        let (_tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(8);
        let scheduler = configure_rank_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
        let mut worker = new_dp_ep_worker(&config, &frontend, &stop, &metrics, scheduler, rx, 8);
        let tok = byte_tokenizer();
        let compiler = GrammarCompiler::new(&tok, config.contract.vocabulary, &[256], &[]).unwrap();
        let schema = json!({
            "type": "object",
            "properties": { "k": { "const": 1 } },
            "required": ["k"],
            "additionalProperties": false
        });
        // `max_new_tokens = 2`: after terminal prefill emits 1 token, `remaining == 1` in Decode.
        let (inc, _s) = make_dual_incoming(
            plain_prompt(
                vec![65, 66, 67, 68],
                2,
                Some(compiler.compile_json_schema(&schema).unwrap()),
            ),
            metrics.clone(),
        );
        worker.pending.push_back(inc);
        let _ = worker.admit().unwrap();
        let slot0 = worker.active[0].as_ref().unwrap().request;
        let init_step = worker.scheduler.plan_rank_local_maintenance().unwrap();
        worker.scheduler.commit(&init_step, Fence(1)).unwrap();
        let mut init_recs = vec![CompletionRecord::default(); config.limits.request_capacity()];
        init_recs[slot0.slot as usize] = CompletionRecord {
            generation: slot0.generation as i64,
            submission_sequence: 1,
            status: 1,
            token_id: -1,
            ..Default::default()
        };
        worker
            .scheduler
            .complete(Fence(1), &init_recs, ExecutionTiming::default())
            .unwrap();
        let pf_step = worker
            .scheduler
            .plan_single_prefill(GraphKind::TerminalPrefill, 256)
            .unwrap();
        worker.scheduler.commit(&pf_step, Fence(2)).unwrap();
        let mut pf_recs = vec![CompletionRecord::default(); config.limits.request_capacity()];
        pf_recs[slot0.slot as usize] = CompletionRecord {
            generation: slot0.generation as i64,
            submission_sequence: 2,
            consumed_tokens: 4,
            generated_tokens: 1,
            token_id: i64::from(b'{'),
            status: 1,
            ..Default::default()
        };
        worker
            .scheduler
            .complete(Fence(2), &pf_recs, ExecutionTiming::default())
            .unwrap();
        if let Some(snap_step) = worker.scheduler.plan_rank_local_maintenance() {
            worker.scheduler.commit(&snap_step, Fence(3)).unwrap();
            let mut snap_recs = vec![CompletionRecord::default(); config.limits.request_capacity()];
            snap_recs[slot0.slot as usize] = CompletionRecord {
                generation: slot0.generation as i64,
                submission_sequence: 3,
                consumed_tokens: 4,
                generated_tokens: 1,
                token_id: -1,
                status: 1,
                ..Default::default()
            };
            worker
                .scheduler
                .complete(Fence(3), &snap_recs, ExecutionTiming::default())
                .unwrap();
        }
        let mask_words = config.contract.vocabulary.div_ceil(32);
        worker.admissions[slot0.slot as usize]
            .as_mut()
            .unwrap()
            .set_grammar(crate::model::AdmissionGrammar::Masked(vec![0x55; mask_words]));
        // `remaining == 1` streaming grammar must report draft-independent `(false, 1)`.
        assert_eq!(pre_wave_split_chain_state(&worker), (false, 1));

        // Now give slot 0 a one-shot mask (`prompt.grammar = None`) with large remaining budget:
        // must also report draft-independent `(false, 1)`.
        worker.active[0].as_mut().unwrap().incoming.prompt.grammar = None;
        assert_eq!(pre_wave_split_chain_state(&worker), (false, 1));
        drop(worker);

        // Part 2: End-to-end 4-rank single-candidate split-only Wide cluster serving `max_new = 2`
        // streaming JSON requests (Decode wave has `remaining == 1`): must stream-chain with ZERO
        // `packed_grammar_drafts` readbacks while strictly enforcing position-0 grammar masking.
        let (mut config, mut manifest, frontend) = dual_catalog_split_only_fixture(2);
        manifest.graphs.retain(|g| !g.is_narrow());
        // Keep only a single verifier per batch size so wave 1 chains immediately.
        let mut kept = std::collections::HashSet::new();
        manifest.graphs.retain(|g| {
            if g.kind == GraphKind::Speculative
                && g.confidence_width == 0
                && g.name.contains("packed-verify")
            {
                return kept.insert((g.batch_capacity, g.token_capacity, g.draft_tokens));
            }
            true
        });
        config
            .contract
            .graphs
            .retain(|gc| manifest.graphs.iter().any(|g| g.name == gc.graph));
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        config.parallelism = ParallelismContract::DpEp {
            world_size: 4,
            ep_hetero_recv_tokens: 1024,
            ep_max_local_tokens: 1024,
            dp_ep_narrow_max_fleet_concurrency: 0,
        };
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024).with_forbidden_probe(b'X' as u32));
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let split_chain = Arc::new(DpEpSplitChain::new(4));
        let metrics2 = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics2.clone(), 4));
        let stop2 = Arc::new(AtomicBool::new(false));
        let mut senders = Vec::with_capacity(4);
        let mut threads = Vec::new();
        let grammar_target: Vec<u32> = b"{\"k\":1}".iter().map(|&b| b as u32).collect();
        for rank in 0..4usize {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
            senders.push(tx);
            let r_cfg = config.clone();
            let r_fe = frontend.clone();
            let r_stop = stop2.clone();
            let r_metrics = metrics2.clone();
            let r_fleet = fleet_metrics.clone();
            let r_coord = coordinator.clone();
            let r_chain = split_chain.clone();
            let r_manifest = manifest.clone();
            let r_fabric = fabric.clone();
            let r_target = grammar_target.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_scheduler(&r_cfg, &r_manifest, PolicyConfig::default())?;
                let inputs = crate::model::Inputs::new(&r_cfg, &r_manifest)?;
                let mut worker =
                    new_dp_ep_worker(&r_cfg, &r_fe, &r_stop, &r_metrics, scheduler, rx, 16);
                worker.inputs = Some(inputs);
                let mut backend =
                    MockRankBackend::new(rank, r_manifest, &r_cfg, r_fabric, r_target);
                let result = run_dp_ep_rank_with_chain(
                    rank,
                    &mut worker,
                    &mut backend,
                    &r_coord,
                    &r_fleet,
                    None,
                    Some(r_chain.as_ref()),
                );
                if let Err(err) = &result {
                    r_coord.abort(err.clone());
                    worker.fail_all(err);
                }
                result
            }));
        }

        let mut masked_streams = Vec::new();
        let mut unmasked_streams = Vec::new();
        for rank in 0..4usize {
            let prompt_u: Vec<u32> = (0..8).map(|k| 65 + (rank as u32) * 11 + k).collect();
            let prompt_m: Vec<u32> = (0..8).map(|k| 120 + (rank as u32) * 11 + k).collect();
            let matcher = compiler.compile_json_schema(&schema).unwrap();
            // Pair each rank's `remaining == 1` masked lane (`max_new = 2`) with an unmasked
            // `max_new = 12` companion so the 2-lane cohort enters `SplitSpeculative` rather
            // than width-1 decode while staying 100% draft-independent.
            let (inc_u, s_u) = make_dual_incoming(plain_prompt(prompt_u, 12, None), metrics2.clone());
            let (inc_m, s_m) =
                make_dual_incoming(plain_prompt(prompt_m, 2, Some(matcher)), metrics2.clone());
            senders[rank].send(vec![inc_u, inc_m]).unwrap();
            unmasked_streams.push(s_u);
            masked_streams.push(s_m);
        }
        coordinator.wake_all();

        for s in masked_streams {
            let (toks, _, reason, _) = drain_generation(s);
            assert_eq!(reason, "length");
            assert_eq!(toks, vec![b'{' as u32, b'"' as u32]);
        }
        for s in unmasked_streams {
            let (toks, _, reason, _) = drain_generation(s);
            assert_eq!(reason, "length");
            assert_eq!(toks.len(), 12);
        }

        stop2.store(true, Ordering::Release);
        drop(senders);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }

        assert!(
            fabric
                .launches()
                .iter()
                .any(|(_, name, _, _, _)| name.starts_with("packed-verify2x8-")),
            "mixed unmasked + remaining==1 masked cohort must run 2-lane SplitSpeculative"
        );
        assert_eq!(
            fabric.read_grammar_drafts_count.load(Ordering::Relaxed),
            0,
            "draft-independent remaining==1 masked wave must skip packed_grammar_drafts readback"
        );
        assert!(
            fabric.chained_proposals.load(Ordering::Relaxed) >= 4,
            "draft-independent remaining==1 masked wave must stream-chain across all 4 ranks"
        );
        assert_eq!(metrics2.split_masked_midpoint_deferrals(), 0);
    }

    #[test]
    fn dp4_ep4_hetero_split_settled_masked_defers_midpoint_and_audits_in_phase2_shadow() {
        let (mut config, mut manifest, frontend) = dual_catalog_split_only_fixture(2);
        manifest.graphs.retain(|g| !g.is_narrow());
        config
            .contract
            .graphs
            .retain(|gc| manifest.graphs.iter().any(|g| g.name == gc.graph));
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        config.limits.max_sequence_tokens = 4096;
        config.limits.pages = 1024;
        config.parallelism = ParallelismContract::DpEp {
            world_size: 4,
            ep_hetero_recv_tokens: 8192,
            ep_max_local_tokens: 0,
            dp_ep_narrow_max_fleet_concurrency: 0,
        };
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));

        let mut graph_gpu_ns_by_name = HashMap::new();
        for (idx, g) in manifest.graphs.iter().enumerate() {
            if g.kind.is_prefill() {
                coordinator.record_graph_duration_for_test(idx, 60_000_000, true);
                graph_gpu_ns_by_name.insert(g.name.clone(), 60_000_000);
            } else if g.name == "packed-verify1x8-drafts7-tokens2" {
                coordinator.record_graph_duration_for_test(idx, 40_000_000, true);
                graph_gpu_ns_by_name.insert(g.name.clone(), 40_000_000);
            } else if g.name == "packed-verify1x8-drafts7-tokens4" {
                coordinator.record_graph_duration_for_test(idx, 60_000_000, true);
                graph_gpu_ns_by_name.insert(g.name.clone(), 60_000_000);
            } else if g.name == "packed-verify1x8-drafts7-tokens8" {
                coordinator.record_graph_duration_for_test(idx, 120_000_000, true);
                graph_gpu_ns_by_name.insert(g.name.clone(), 120_000_000);
            } else if g.name.contains("packed-proposal") {
                graph_gpu_ns_by_name.insert(g.name.clone(), 20_000_000);
            }
        }

        let long_val = "z".repeat(120);
        let expected_json = format!("{{\"msg\":\"{long_val}\"}}");
        let mut grammar_target: Vec<u32> = expected_json.bytes().map(u32::from).collect();
        grammar_target.push(256);

        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));
        let mut fabric = MockEpFabric::new(4, 8192);
        fabric.graph_gpu_ns_by_name = Some(graph_gpu_ns_by_name);
        fabric.set_confidence_override(Some(0.95));
        let fabric = Arc::new(fabric);

        let mut senders = Vec::new();
        let mut threads = Vec::new();
        for rank in 0..4usize {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(64);
            senders.push(tx);
            let r_cfg = config.clone();
            let r_fe = frontend.clone();
            let r_stop = stop.clone();
            let r_metrics = metrics.clone();
            let r_fleet = fleet_metrics.clone();
            let r_coord = coordinator.clone();
            let r_manifest = manifest.clone();
            let r_fabric = fabric.clone();
            let r_target = grammar_target.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_rank_scheduler(&r_cfg, &r_manifest, PolicyConfig::default())?;
                let inputs = crate::model::Inputs::new(&r_cfg, &r_manifest)?;
                let mut worker =
                    new_dp_ep_worker(&r_cfg, &r_fe, &r_stop, &r_metrics, scheduler, rx, 64);
                worker.inputs = Some(inputs);
                let mut backend =
                    MockRankBackend::new(rank, r_manifest, &r_cfg, r_fabric, r_target);
                let result = run_dp_ep_rank(rank, &mut worker, &mut backend, &r_coord, &r_fleet);
                if let Err(err) = &result {
                    r_coord.abort(err.clone());
                }
                result
            }));
        }

        let tok = byte_tokenizer();
        let compiler =
            GrammarCompiler::new(&tok, config.contract.vocabulary, &[256], &[]).unwrap();
        let schema = json!({
            "type": "object",
            "properties": { "msg": { "type": "string", "minLength": 120, "maxLength": 120 } },
            "required": ["msg"],
            "additionalProperties": false
        });

        let mut masked_streams = Vec::new();
        for r in 1..4usize {
            let matcher = compiler.compile_json_schema(&schema).unwrap();
            let (inc, s) = make_dual_incoming(
                plain_prompt(vec![30 + r as u32; 12], 160, Some(matcher)),
                metrics.clone(),
            );
            senders[r].send(vec![inc]).unwrap();
            masked_streams.push(s);
        }
        coordinator.wake_all();
        // Drive 10 sequential short `FullMainOnly` terminal prefills (`max_new = 1`) on rank 0
        // so ranks 1..3 execute >=8 multi-rung grammar-masked `HeteroSplit` waves (3 warmup +
        // >=5 settled deferred waves with Phase-2 shadow retrospective audits).
        for i in 0..10u32 {
            let prompt: Vec<u32> = (0..24).map(|k| 120 + i * 29 + k).collect();
            let (inc, s) = make_dual_incoming(plain_prompt(prompt, 1, None), metrics.clone());
            senders[0].send(vec![inc]).unwrap();
            coordinator.wake_all();
            let (toks, _, reason, _) = drain_generation(s);
            assert_eq!(reason, "length");
            assert_eq!(toks.len(), 1);
        }

        for s in masked_streams {
            let (toks, _, reason, _) = drain_generation(s);
            assert_eq!(reason, "stop");
            let out: String = toks
                .iter()
                .filter(|&&t| t < 256)
                .map(|&t| t as u8 as char)
                .collect();
            assert_eq!(out, expected_json);
        }

        stop.store(true, Ordering::Release);
        drop(senders);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }

        let (hits, audits, _) = metrics.hetero_split_prestage_stats();
        let deferrals = metrics.split_masked_midpoint_deferrals();
        assert!(
            hits >= 3 && audits >= 3,
            "masked HeteroSplit waves must warm up, settle, and audit in Phase-2 shadow (hits={hits}, audits={audits})"
        );
        assert!(
            deferrals >= 3,
            "masked HeteroSplit waves must record settled masked midpoint deferrals (deferrals={deferrals})"
        );
        assert!(
            fabric.multi_token_grammar_verifies.load(Ordering::Relaxed) >= 3,
            "packed grammar verification must execute throughout deferred HeteroSplit waves"
        );
    }

    #[test]
    fn validate_dp_ep_rank_manifests_accepts_independent_local_offload_and_rejects_mismatched_or_shared() {
        use flare_selene::offload::{
            self, Binding as SeleneBinding, PrefixCacheOffload, PrepareInputs, Startup,
        };

        struct DummyRegistration(u64);
        impl flare_selene::Registration for DummyRegistration {
            fn device_address(&self) -> u64 {
                self.0
            }
        }
        struct FakeRegistrar;
        impl flare_selene::HostRegistrar for FakeRegistrar {
            fn register(
                &self,
                _context: usize,
                ptr: usize,
                _bytes: usize,
            ) -> flare_selene::Result<Box<dyn flare_selene::Registration>> {
                Ok(Box::new(DummyRegistration(ptr as u64)))
            }
            fn map_split(
                &self,
                _ranks: &[(usize, i32, usize)],
            ) -> flare_selene::Result<Box<dyn flare_selene::SplitMapping>> {
                Err("split mapping unused in CPU test".into())
            }
        }

        let (config, base_manifest, _frontend) = dp_ep_test_config_and_manifest();
        let geom1 = vec![flare_selene::testing::geometry(64, &[("kv", 8192)], 8192)];
        let layout1 = flare_selene::Layout::new(&geom1).unwrap();
        let opts = PrefixCacheOffload {
            memory_bytes: Some(8 * layout1.page_record_bytes),
            compression: offload::KvCompression::Cpu,
            ..Default::default()
        };
        let inputs = PrepareInputs {
            max_active: 4,
            input_staging: 0,
            shard: None,
            integrated: false,
            max_sequence_pages: None,
        };
        let mut startup = Startup::default();
        let preps = (0..2)
            .map(|rank| {
                offload::prepare_with_inputs(
                    &opts,
                    [rank as u8; 32],
                    geom1.clone(),
                    vec![(rank + 1, rank as i32)],
                    inputs,
                    &FakeRegistrar,
                )
                .unwrap()
            })
            .collect();
        startup.attach_per_rank(preps).unwrap();

        // 1. Independent 1-rank local bindings on every rank are accepted.
        let mut ok_manifests = vec![base_manifest.clone(), base_manifest.clone()];
        for (rank, m) in ok_manifests.iter_mut().enumerate() {
            m.offload = Some(crate::offload::Binding::new(
                startup.binding(rank).unwrap(),
                Vec::new(),
                None,
            ));
        }
        assert!(validate_dp_ep_rank_manifests(&config, &ok_manifests).is_ok());

        // 2. Partial offload presence across ranks fails closed.
        let mut partial = ok_manifests.clone();
        partial[1].offload = None;
        let err = validate_dp_ep_rank_manifests(&config, &partial)
            .err()
            .expect("partial offload across ranks must fail")
            .to_string();
        assert!(err.contains("uniformly across all DP-EP ranks"), "{err}");

        // 3. Shared offload binding across two ranks fails closed.
        let mut shared = vec![base_manifest.clone(), base_manifest.clone()];
        let b0 = startup.binding(0).unwrap();
        shared[0].offload = Some(crate::offload::Binding::new(b0.clone(), Vec::new(), None));
        shared[1].offload = Some(crate::offload::Binding::new(b0, Vec::new(), None));
        let err = validate_dp_ep_rank_manifests(&config, &shared)
            .err()
            .expect("shared offload store across DP-EP ranks must fail")
            .to_string();
        assert!(err.contains("independent host prefix offload stores"), "{err}");

        // 4. Multi-rank geometry binding (2 ranks in one Prepared) fails closed.
        let geom2 = vec![
            flare_selene::testing::geometry(64, &[("kv", 8192)], 8192),
            flare_selene::testing::geometry(64, &[("kv", 8192)], 8192),
        ];
        let layout2 = flare_selene::Layout::new(&geom2).unwrap();
        let opts2 = PrefixCacheOffload {
            memory_bytes: Some(8 * layout2.page_record_bytes),
            compression: offload::KvCompression::Cpu,
            ..Default::default()
        };
        let mut multi_manifests = vec![base_manifest.clone(), base_manifest];
        for (rank, m) in multi_manifests.iter_mut().enumerate() {
            let prep = offload::prepare_with_inputs(
                &opts2,
                [rank as u8; 32],
                geom2.clone(),
                vec![(1, 0), (2, 1)],
                inputs,
                &FakeRegistrar,
            )
            .unwrap();
            let shared_multi = prep.into_shared().unwrap();
            m.offload = Some(crate::offload::Binding::new(
                SeleneBinding::new(shared_multi, rank),
                Vec::new(),
                None,
            ));
        }
        let err = validate_dp_ep_rank_manifests(&config, &multi_manifests)
            .err()
            .expect("multi-rank offload geometry in DP-EP must fail")
            .to_string();
        assert!(err.contains("independent single-rank store"), "{err}");

        // 5. Uniform shared DP-EP binding (data_parallel_shared=true covering all ranks) is accepted.
        let shared_dp_ep_prep = offload::prepare_shared_dp_ep_with_scan_progress(
            &opts,
            [0x42; 32],
            geom2.clone(),
            vec![(1, 0), (2, 1)],
            inputs,
            None,
            &FakeRegistrar,
            |_| {},
            None,
        )
        .unwrap();
        let shared_dp_ep = shared_dp_ep_prep.into_shared().unwrap();
        let mut shared_dp_ep_manifests = vec![ok_manifests[0].clone(), ok_manifests[1].clone()];
        for (rank, m) in shared_dp_ep_manifests.iter_mut().enumerate() {
            m.offload = Some(crate::offload::Binding::new(
                SeleneBinding::new(shared_dp_ep.clone(), rank),
                Vec::new(),
                None,
            ));
        }
        assert!(validate_dp_ep_rank_manifests(&config, &shared_dp_ep_manifests).is_ok());

        // 6. Two distinct shared DP-EP stores across ranks fail closed.
        let other_shared = offload::prepare_shared_dp_ep_with_scan_progress(
            &opts,
            [0x42; 32],
            geom2,
            vec![(1, 0), (2, 1)],
            inputs,
            None,
            &FakeRegistrar,
            |_| {},
            None,
        )
        .unwrap()
        .into_shared()
        .unwrap();
        shared_dp_ep_manifests[1].offload = Some(crate::offload::Binding::new(
            SeleneBinding::new(other_shared, 1),
            Vec::new(),
            None,
        ));
        let err = validate_dp_ep_rank_manifests(&config, &shared_dp_ep_manifests)
            .err()
            .expect("mismatched shared DP-EP stores across ranks must fail")
            .to_string();
        assert!(err.contains("must share one prepared store"), "{err}");
    }

    #[test]
    fn dp_ep_fleet_metrics_aggregates_per_rank_store_stats_and_preserves_overflow_counter() {
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(200, 64, 0, 8));
        let fleet = DpEpFleetMetrics::new(metrics.clone(), 2);

        // Seed monotonic host-DRAM snapshot overflow restores first.
        metrics.record_host_dram_restores(5);

        let mut r0 = flare_selene::StoreStats::default();
        r0.memory_records = 12;
        r0.memory_bytes = 1024;
        r0.fetched = 3;
        r0.bytes_in = 4096;
        r0.bytes_out = 8192;
        r0.restores_by_tier = [0, 3, 1];
        r0.retirement_max_depth = 4;
        r0.retirement_max_ns = 2_000;
        r0.inbound_rate = 10.0e9;

        let mut r1 = flare_selene::StoreStats::default();
        r1.memory_records = 18;
        r1.memory_bytes = 2048;
        r1.fetched = 7;
        r1.bytes_in = 6144;
        r1.bytes_out = 12288;
        r1.restores_by_tier = [0, 7, 2];
        r1.retirement_max_depth = 9;
        r1.retirement_max_ns = 1_500;
        r1.inbound_rate = 12.0e9;

        fleet.update_store_stats(0, r0);
        fleet.update_store_stats(1, r1);

        let text = metrics.render();
        assert!(text.contains("flare_host_cache_memory_records 30\n"), "{text}");
        assert!(text.contains("flare_host_cache_memory_bytes 3072\n"), "{text}");
        // DRAM restores = 3 (r0) + 7 (r1) + 5 (monotonic overflow counter) = 15.
        assert!(
            text.contains("flare_host_cache_restores_total{tier=\"dram\"} 15\n"),
            "{text}"
        );
        assert!(
            text.contains("flare_host_cache_restores_total{tier=\"nvme\"} 3\n"),
            "{text}"
        );
        assert!(text.contains("flare_host_cache_fetched_total 10\n"), "{text}");
        assert!(text.contains("flare_host_cache_bytes_in_total 10240\n"), "{text}");
        assert!(text.contains("flare_host_cache_bytes_out_total 20480\n"), "{text}");

        // Shared CopyEngineGate background urgency stays true while ANY rank is urgent.
        let gate = Arc::new(crate::offload::CopyEngineGate::new());
        fleet.update_offload_urgent(0, true, Some(&gate));
        fleet.update_offload_urgent(1, false, Some(&gate));
        fleet.update_offload_urgent(0, false, Some(&gate));
    }

    #[test]
    fn dp_ep_wide_worker_publishes_evicts_and_restores_via_per_rank_host_store() {
        use flare_selene::{
            History, HostHit, HostStore, InboundTicket, PublishedCheckpoint, StoreEvent,
            StoreOutcome, StoreStats, index, shared::Tier,
        };

        struct InMemoryMockStore {
            page_tokens: u64,
            saved: std::collections::HashMap<crate::cache::PrefixKey, u64>,
            events: Vec<StoreEvent>,
            stats: StoreStats,
            closed: Arc<AtomicBool>,
        }
        impl HostStore for InMemoryMockStore {
            fn lookup(&mut self, history: &dyn History, resident: u64, before: u64) -> Option<HostHit> {
                self.stats.lookups += 1;
                let mut best: Option<HostHit> = None;
                for (&key, &consumed_tokens) in &self.saved {
                    if consumed_tokens > resident
                        && consumed_tokens <= history.token_count()
                        && consumed_tokens < before
                        && history.key_at(consumed_tokens) == Some(key)
                    {
                        let pages = (consumed_tokens / self.page_tokens)
                            .saturating_sub(resident / self.page_tokens)
                            as usize;
                        let candidate = HostHit {
                            key,
                            consumed_tokens,
                            resident_tokens: resident,
                            pages,
                            bytes: (pages as u64) * 4096,
                            tier: Tier::Dram,
                            pooled: false,
                            estimated_seconds: 1e-9,
                            chain: index::Match {
                                key,
                                consumed_tokens,
                                resident_tokens: resident,
                                nodes: vec![key],
                                skip_pages: 0,
                                pages,
                            },
                        };
                        if best
                            .as_ref()
                            .is_none_or(|b| candidate.consumed_tokens > b.consumed_tokens)
                        {
                            best = Some(candidate);
                        }
                    }
                }
                if best.is_some() {
                    self.stats.hits += 1;
                }
                best
            }
            fn store(&mut self, checkpoint: &PublishedCheckpoint) -> flare_selene::Result<StoreOutcome> {
                let pages = checkpoint.chain_pages.len();
                self.saved
                    .insert(checkpoint.key, checkpoint.key.consumed_tokens);
                self.stats.stored += 1;
                self.stats.memory_records = self.saved.len();
                self.stats.memory_bytes = (self.saved.len() as u64) * 4096;
                self.stats.progress += 1;
                self.events.push(StoreEvent::Stored {
                    checkpoint: checkpoint.id,
                    key: checkpoint.key,
                    result: Ok((pages as u64) * 4096),
                });
                Ok(StoreOutcome::Queued)
            }
            fn can_fetch(&self, _hit: &HostHit) -> bool {
                true
            }
            fn fetch(&mut self, hit: HostHit, _ticket: InboundTicket) -> flare_selene::Result<()> {
                self.stats.fetched += 1;
                self.stats.restores_by_tier[1] += 1;
                self.stats.bytes_in += hit.bytes;
                self.stats.progress += 1;
                self.events.push(StoreEvent::Fetched {
                    key: hit.key,
                    result: Ok(hit.bytes),
                });
                Ok(())
            }
            fn poll(&mut self, events: &mut Vec<StoreEvent>) -> flare_selene::Result<()> {
                events.extend(self.events.drain(..));
                Ok(())
            }
            fn stats(&self) -> StoreStats {
                self.stats
            }
            fn close(&mut self) -> flare_selene::Result<()> {
                self.closed.store(true, Ordering::Release);
                Ok(())
            }
        }

        let (mut config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let world_size = config.parallelism.world_size();
        // Keep GPU cache tiny so a second distinct prompt forces GPU eviction of prompt A,
        // proving prompt A's third turn restores from the per-rank HostStore.
        config.limits.pages = 16;
        config.limits.snapshots = 1;
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(world_size, config.limits.max_active));
        let fabric = Arc::new(MockEpFabric::new(world_size, 1024));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * world_size as u32,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), world_size));
        let stop = Arc::new(AtomicBool::new(false));
        let closed_flags: Vec<Arc<AtomicBool>> = (0..world_size)
            .map(|_| Arc::new(AtomicBool::new(false)))
            .collect();

        let mut senders = Vec::with_capacity(world_size);
        let mut receivers = Vec::with_capacity(world_size);
        for _ in 0..world_size {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
            senders.push(tx);
            receivers.push(rx);
        }

        struct StopGuard<'a> {
            stop: &'a AtomicBool,
            coord: &'a DpEpCoordinator,
        }
        impl Drop for StopGuard<'_> {
            fn drop(&mut self) {
                self.stop.store(true, Ordering::Release);
                self.coord.wake_all();
            }
        }

        thread::scope(|scope| {
            let _stop_guard = StopGuard {
                stop: &stop,
                coord: &coordinator,
            };
            let mut threads = Vec::new();
            for (rank, rx) in receivers.into_iter().enumerate() {
                let cfg = &config;
                let man = manifest.clone();
                let fe = &frontend;
                let st = &stop;
                let met = &metrics;
                let fmet = &fleet_metrics;
                let coord = &coordinator;
                let fab = fabric.clone();
                let closed = closed_flags[rank].clone();
                threads.push(scope.spawn(move || {
                    let scheduler = configure_scheduler(cfg, &man, PolicyConfig::default()).unwrap();
                    let mut worker = new_dp_ep_worker(cfg, fe, st, met, scheduler, rx, 16);
                    worker.inputs = Some(crate::model::Inputs::new(cfg, &man).unwrap());
                    worker.attach_store(Some(Box::new(InMemoryMockStore {
                        page_tokens: cfg.contract.cache.page_tokens as u64,
                        saved: std::collections::HashMap::new(),
                        events: Vec::new(),
                        stats: StoreStats::default(),
                        closed,
                    })));
                    let mut backend = MockRankBackend::new(rank, man, cfg, fab, Vec::new());
                    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        run_dp_ep_rank_with_chain(
                            rank,
                            &mut worker,
                            &mut backend,
                            coord,
                            fmet,
                            None,
                            None,
                        )
                    }));
                    let run_res = match res {
                        Ok(r) => r,
                        Err(payload) => {
                            coord.abort(Error::execution(
                                ExecutionError::Worker,
                                format!("rank {rank} test thread panicked"),
                            ));
                            std::panic::resume_unwind(payload);
                        }
                    };
                    if let Err(err) = run_res {
                        coord.abort(err.clone());
                        panic!("rank {rank} worker failed: {err}");
                    }
                    let mut shutdown = Shutdown {
                        drained: true,
                        error: None,
                    };
                    worker.close_store(&mut shutdown);
                    assert!(shutdown.drained);
                }));
            }

            let send_and_wait = |rank: usize, tokens: Vec<u32>| {
                let prompt = plain_prompt(tokens, 2, None);
                let (_, guard) = router.route(&prompt.tokens);
                let (mut inc, mut handle) = make_incoming(prompt, metrics.clone(), guard);
                inc._rank_load = None;
                inc.host_lookup = true;
                senders[rank].send(vec![inc]).unwrap();
                coordinator.wake_all();
                let mut finished = false;
                let deadline = Instant::now() + Duration::from_secs(5);
                while Instant::now() < deadline {
                    match handle.events.try_recv() {
                        Ok(crate::server::GenerationEvent::Finished { .. }) => {
                            finished = true;
                            break;
                        }
                        Ok(crate::server::GenerationEvent::Error(e))
                        | Ok(crate::server::GenerationEvent::AdmissionRejected(e)) => {
                            panic!("rank {rank} unexpected request error: {e}");
                        }
                        Ok(_) => continue,
                        Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                            thread::sleep(Duration::from_millis(2))
                        }
                        Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => break,
                    }
                }
                assert!(finished, "rank {rank} request did not complete within 5s");
            };

            // 1. Run prompt A on rank 0 -> captures and stores checkpoint A into rank 0's HostStore.
            let prompt_a: Vec<u32> = vec![65; 160];
            send_and_wait(0, prompt_a.clone());
            // 2. Run unrelated prompt B on rank 0 -> with snapshots=1, evicts checkpoint A from GPU.
            let prompt_b: Vec<u32> = vec![66; 160];
            send_and_wait(0, prompt_b);
            // 3. Re-run prompt A (extended) on rank 0 -> restores checkpoint A from rank 0's HostStore.
            let mut prompt_a_ext = prompt_a;
            prompt_a_ext.extend(std::iter::repeat_n(67u32, 20));
            send_and_wait(0, prompt_a_ext);

            let rendered = metrics.render();
            assert!(
                rendered.contains("flare_host_cache_stored_total "),
                "expected stored checkpoints in metrics:\n{rendered}"
            );
            let fetched = rendered
                .lines()
                .find_map(|line| line.strip_prefix("flare_host_cache_fetched_total "))
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
            assert!(
                fetched >= 1,
                "returning prompt A must restore from per-rank HostStore (fetched={fetched}):\n{rendered}"
            );

            stop.store(true, Ordering::Release);
            coordinator.wake_all();
            for t in threads {
                t.join().unwrap();
            }
        });
        assert!(closed_flags.iter().all(|flag| flag.load(Ordering::Acquire)));
    }

    #[test]
    fn dp_ep_fleet_metrics_shared_host_store_reports_exact_stats_without_4x_inflation() {
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(400, 64, 0, 8));
        let fleet = DpEpFleetMetrics::new_with_shared_store(metrics.clone(), 4, true);
        metrics.record_host_dram_restores(5);

        let mut shared_stats = flare_selene::StoreStats::default();
        shared_stats.memory_records = 42;
        shared_stats.memory_bytes = 8192;
        shared_stats.fetched = 11;
        shared_stats.restores_by_tier = [0, 11, 2];

        for rank in 0..4 {
            fleet.update_store_stats(rank, shared_stats);
        }
        let text = metrics.render();
        assert!(text.contains("flare_host_cache_memory_records 42\n"), "{text}");
        assert!(text.contains("flare_host_cache_memory_bytes 8192\n"), "{text}");
        assert!(text.contains("flare_host_cache_fetched_total 11\n"), "{text}");
        // 11 shared DRAM restores + 5 monotonic host-snapshot overflow restores = 16 (not 4*11 + 5).
        assert!(
            text.contains("flare_host_cache_restores_total{tier=\"dram\"} 16\n"),
            "{text}"
        );
    }

    #[test]
    fn dp_ep_shared_host_store_restores_rank0_evicted_prefix_on_rank2() {
        use flare_selene::{
            History, HostHit, HostStore, InboundTicket, PrefixKey, PublishedCheckpoint, StoreEvent,
            StoreOutcome, StoreStats, index, shared::Tier,
        };

        struct CrossRankMockStore {
            page_tokens: u64,
            saved: std::collections::HashMap<PrefixKey, u64>,
            events: Vec<StoreEvent>,
            stats: StoreStats,
            last_store_rank: Option<usize>,
            last_fetch_rank: Option<usize>,
            active_rank: Option<usize>,
            closed: Arc<AtomicBool>,
        }
        impl HostStore for CrossRankMockStore {
            fn set_target_rank(&mut self, rank: Option<usize>) {
                self.active_rank = rank;
            }
            fn lookup(&mut self, history: &dyn History, resident: u64, before: u64) -> Option<HostHit> {
                self.stats.lookups += 1;
                let mut best: Option<HostHit> = None;
                for (&key, &consumed_tokens) in &self.saved {
                    if consumed_tokens > resident
                        && consumed_tokens < before
                        && history.key_at(consumed_tokens) == Some(key)
                    {
                        let pages = ((consumed_tokens / self.page_tokens)
                            - (resident / self.page_tokens)) as usize;
                        let candidate = HostHit {
                            key,
                            consumed_tokens,
                            resident_tokens: resident,
                            pages,
                            bytes: (pages as u64) * 4096,
                            tier: Tier::Dram,
                            pooled: false,
                            estimated_seconds: 1e-9,
                            chain: index::Match {
                                key,
                                consumed_tokens,
                                resident_tokens: resident,
                                nodes: vec![key],
                                skip_pages: 0,
                                pages,
                            },
                        };
                        if best
                            .as_ref()
                            .is_none_or(|b| candidate.consumed_tokens > b.consumed_tokens)
                        {
                            best = Some(candidate);
                        }
                    }
                }
                if best.is_some() {
                    self.stats.hits += 1;
                }
                best
            }
            fn store(&mut self, checkpoint: &PublishedCheckpoint) -> flare_selene::Result<StoreOutcome> {
                self.last_store_rank = self.active_rank;
                let pages = checkpoint.chain_pages.len();
                self.saved
                    .insert(checkpoint.key, checkpoint.key.consumed_tokens);
                self.stats.stored += 1;
                self.stats.memory_records = self.saved.len();
                self.stats.memory_bytes = (self.saved.len() as u64) * 4096;
                self.stats.progress += 1;
                self.events.push(StoreEvent::Stored {
                    checkpoint: checkpoint.id,
                    key: checkpoint.key,
                    result: Ok((pages as u64) * 4096),
                });
                Ok(StoreOutcome::Queued)
            }
            fn can_fetch(&self, _hit: &HostHit) -> bool {
                true
            }
            fn fetch(&mut self, hit: HostHit, _ticket: InboundTicket) -> flare_selene::Result<()> {
                self.last_fetch_rank = self.active_rank;
                self.stats.fetched += 1;
                self.stats.restores_by_tier[1] += 1;
                self.stats.bytes_in += hit.bytes;
                self.stats.progress += 1;
                self.events.push(StoreEvent::Fetched {
                    key: hit.key,
                    result: Ok(hit.bytes),
                });
                Ok(())
            }
            fn poll(&mut self, events: &mut Vec<StoreEvent>) -> flare_selene::Result<()> {
                events.extend(self.events.drain(..));
                Ok(())
            }
            fn stats(&self) -> StoreStats {
                self.stats
            }
            fn close(&mut self) -> flare_selene::Result<()> {
                self.closed.store(true, Ordering::Release);
                Ok(())
            }
        }

        let (mut config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let world_size = config.parallelism.world_size();
        assert!(world_size >= 3, "test requires at least 3 DP-EP ranks");
        config.limits.pages = 16;
        config.limits.snapshots = 1;
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(world_size, config.limits.max_active));
        let fabric = Arc::new(MockEpFabric::new(world_size, 1024));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * world_size as u32,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new_with_shared_store(
            metrics.clone(),
            world_size,
            true,
        ));
        let stop = Arc::new(AtomicBool::new(false));
        let shared_closed = Arc::new(AtomicBool::new(false));
        let shared_handles = flare_selene::offload::share_across_dp_ep_ranks(
            Box::new(CrossRankMockStore {
                page_tokens: config.contract.cache.page_tokens as u64,
                saved: std::collections::HashMap::new(),
                events: Vec::new(),
                stats: StoreStats::default(),
                last_store_rank: None,
                last_fetch_rank: None,
                active_rank: None,
                closed: shared_closed.clone(),
            }),
            world_size,
        )
        .unwrap();

        let mut senders = Vec::with_capacity(world_size);
        let mut receivers = Vec::with_capacity(world_size);
        for _ in 0..world_size {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
            senders.push(tx);
            receivers.push(rx);
        }

        struct StopGuard<'a> {
            stop: &'a AtomicBool,
            coord: &'a DpEpCoordinator,
        }
        impl Drop for StopGuard<'_> {
            fn drop(&mut self) {
                self.stop.store(true, Ordering::Release);
                self.coord.wake_all();
            }
        }

        thread::scope(|scope| {
            let _stop_guard = StopGuard {
                stop: &stop,
                coord: &coordinator,
            };
            let mut threads = Vec::new();
            for (rank, (rx, store_handle)) in
                receivers.into_iter().zip(shared_handles.into_iter()).enumerate()
            {
                let cfg = &config;
                let man = manifest.clone();
                let fe = &frontend;
                let st = &stop;
                let met = &metrics;
                let fmet = &fleet_metrics;
                let coord = &coordinator;
                let fab = fabric.clone();
                threads.push(scope.spawn(move || {
                    let scheduler = configure_scheduler(cfg, &man, PolicyConfig::default()).unwrap();
                    let mut worker = new_dp_ep_worker(cfg, fe, st, met, scheduler, rx, 16);
                    worker.inputs = Some(crate::model::Inputs::new(cfg, &man).unwrap());
                    worker.attach_store(Some(Box::new(store_handle)));
                    let mut backend = MockRankBackend::new(rank, man, cfg, fab, Vec::new());
                    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        run_dp_ep_rank_with_chain(
                            rank,
                            &mut worker,
                            &mut backend,
                            coord,
                            fmet,
                            None,
                            None,
                        )
                    }));
                    let run_res = match res {
                        Ok(r) => r,
                        Err(payload) => {
                            coord.abort(Error::execution(
                                ExecutionError::Worker,
                                format!("rank {rank} test thread panicked"),
                            ));
                            std::panic::resume_unwind(payload);
                        }
                    };
                    if let Err(err) = run_res {
                        coord.abort(err.clone());
                        panic!("rank {rank} worker failed: {err}");
                    }
                    let mut shutdown = Shutdown {
                        drained: true,
                        error: None,
                    };
                    worker.close_store(&mut shutdown);
                    assert!(shutdown.drained);
                }));
            }

            let send_and_wait = |rank: usize, tokens: Vec<u32>| {
                let prompt = plain_prompt(tokens, 2, None);
                let (_, guard) = router.route(&prompt.tokens);
                let (mut inc, mut handle) = make_incoming(prompt, metrics.clone(), guard);
                inc._rank_load = None;
                inc.host_lookup = true;
                senders[rank].send(vec![inc]).unwrap();
                coordinator.wake_all();
                let mut finished = false;
                let deadline = Instant::now() + Duration::from_secs(5);
                while Instant::now() < deadline {
                    match handle.events.try_recv() {
                        Ok(crate::server::GenerationEvent::Finished { .. }) => {
                            finished = true;
                            break;
                        }
                        Ok(crate::server::GenerationEvent::Error(e))
                        | Ok(crate::server::GenerationEvent::AdmissionRejected(e)) => {
                            panic!("rank {rank} unexpected request error: {e}");
                        }
                        Ok(_) => continue,
                        Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                            thread::sleep(Duration::from_millis(2))
                        }
                        Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => break,
                    }
                }
                assert!(finished, "rank {rank} request did not complete within 5s");
            };

            // 1. Run prompt A on rank 0 -> publishes checkpoint A into the shared host store.
            let prompt_a: Vec<u32> = vec![65; 160];
            send_and_wait(0, prompt_a.clone());
            // 2. Evict prompt A from rank 0's GPU KV.
            let prompt_b: Vec<u32> = vec![66; 160];
            send_and_wait(0, prompt_b);
            // 3. Send extended prompt A to RANK 2 (completely cold GPU KV!) -> must restore from shared host store.
            let mut prompt_a_ext = prompt_a;
            prompt_a_ext.extend(std::iter::repeat_n(67u32, 20));
            send_and_wait(2, prompt_a_ext);

            let rendered = metrics.render();
            let fetched = rendered
                .lines()
                .find_map(|line| line.strip_prefix("flare_host_cache_fetched_total "))
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
            assert_eq!(
                fetched, 1,
                "rank 2 must restore rank 0's checkpoint exactly once without 4x metric inflation:\n{rendered}"
            );

            stop.store(true, Ordering::Release);
            coordinator.wake_all();
            for t in threads {
                t.join().unwrap();
            }
        });
        assert!(shared_closed.load(Ordering::Acquire));
    }
}
