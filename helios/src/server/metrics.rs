/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::{
    fmt::Write,
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
};

pub(super) mod scheduler;

pub(super) fn input_metrics(
    stats: flare_selene::input::InputStats,
    preparation: crate::frontend::images::ImagePreparationCounts,
) -> Vec<(&'static str, &'static str, &'static str, u64)> {
    vec![
        ("input_decoded_images_total", "counter", "Images decoded from encoded request sources.", preparation.decoded_images),
        ("input_prepared_images_total", "counter", "Images resized and converted into vision input tensors.", preparation.prepared_images),
        ("input_decoded_source_bytes", "gauge", "Decoded source bytes retained for one-use image preparation.", preparation.decoded_source_bytes),
        ("input_decoded_source_capacity", "gauge", "Maximum decoded source bytes retained across requests.", preparation.decoded_source_capacity),
        ("input_cache_metadata_hits_total", "counter", "Coalesced source-description lookups served by host retention.", stats.metadata_hits),
        ("input_cache_metadata_misses_total", "counter", "Coalesced source-description lookups requiring decoding.", stats.metadata_misses),
        ("input_cache_payload_hits_total", "counter", "Coalesced prepared-input lookups served by host retention.", stats.payload_hits),
        ("input_cache_payload_misses_total", "counter", "Coalesced prepared-input lookups requiring preprocessing.", stats.payload_misses),
        ("input_cache_memory_hits_total", "counter", "Prepared-input records read from host memory.", stats.memory_hits),
        ("input_cache_disk_hits_total", "counter", "Prepared-input records read from disk.", stats.disk_hits),
        ("input_cache_failures_total", "counter", "Failed prepared-input reads or writes.", stats.failures),
        ("input_cache_stored_total", "counter", "Prepared-input records committed to disk.", stats.stored),
        ("input_cache_skipped_total", "counter", "Prepared-input jobs skipped because a resource bound was reached.", stats.skipped),
        ("input_cache_queued", "gauge", "Outstanding prepared-input retention jobs.", stats.queued as u64),
        ("input_cache_pending_writes", "gauge", "Prepared-input writes waiting for shared disk capacity.", stats.pending_writes as u64),
        ("input_cache_staging_bytes", "gauge", "Prepared-input bytes held by queued writes and disk-read leases.", stats.staging_bytes),
        ("input_cache_staging_limit", "gauge", "Prepared-input serialization and disk-read window capacity.", stats.staging_limit),
        ("input_cache_index_bytes", "gauge", "Host bytes charged to the prepared-input disk index.", stats.index_bytes),
        ("input_cache_memory_limit", "gauge", "Host memory capacity reserved for prepared-input retention.", stats.memory_limit),
        ("input_cache_memory_records", "gauge", "Prepared-input records retained in host memory.", stats.memory_records as u64),
        ("input_cache_memory_bytes", "gauge", "Host bytes charged to prepared-input retention and active leases.", stats.memory_bytes),
        ("input_cache_disk_records", "gauge", "Prepared-input records retained on disk.", stats.disk_records as u64),
        ("input_cache_disk_bytes", "gauge", "Prepared-input record bytes retained on disk.", stats.disk_bytes),
    ]
}

use serde::{Deserialize, Serialize};
use flare_selene::StoreStats;

use crate::{
    execution::{CompletionRecord, GraphKind},
    scheduler::SchedulerStats,
};

#[derive(Default)]
struct RoundMetrics {
    rounds: AtomicU64,
    gpu_ns: AtomicU64,
    emitted: AtomicU64,
    offered: AtomicU64,
    accepted: AtomicU64,
}

/// Point-in-time serving counters and gauges for dashboards.
///
/// `GET /metrics?format=json` serializes this structure with its field names as
/// keys. Totals count from server start; `active`, `pending`, the page fields,
/// and the host record fields are instantaneous gauges. Fields absent from a
/// serialized snapshot deserialize as zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Snapshot {
    /// Prompt tokens consumed by completed prefill work, excluding padding and prefix reuse.
    pub prefill_tokens: u64,
    /// Committed generated tokens, including EOS and tokens withheld by text stops.
    pub generated_tokens: u64,
    /// Draft positions run by the learned drafter; zero for models without one.
    pub draft_steps: u64,
    /// Completed speculative generation graphs, including terminal no-op rounds.
    pub verify_steps: u64,
    /// Draft positions allocated for progressing request rounds, including rejected drafts.
    pub verification_drafts: u64,
    /// Progressing decode or verification request rounds, including zero-draft rounds.
    pub verification_rounds: u64,
    /// Accepted draft tokens from progressing request rounds, excluding the bonus token.
    pub accepted_drafts: u64,
    /// Progressing request rounds that offered at least one draft.
    pub draft_rounds: u64,
    /// Physical model slots with a live request.
    pub active: u64,
    /// Admitted request slots currently in the decode phase.
    pub active_decode_lanes: u64,
    /// Requests waiting for or executing prefill before entering decode (admitted prefill slots plus pending queue).
    pub queued_prefill_lanes: u64,
    /// Requests waiting inside the model scheduler, excluding its ingress channel.
    pub pending: u64,
    /// Served HTTP and Decisions requests whose generation and output validation completed successfully, plus direct `ModelRuntime::generate*` requests whose model generation completed successfully.
    pub completed: u64,
    /// Requests whose reasoning was closed by their hard token budget.
    pub reasoning_budget_cuts: u64,
    /// Requests failed by admission, execution, grammar, or output processing.
    pub failed: u64,
    /// Sum of maximum rank-local CUDA intervals of completed graphs, including readiness waits.
    pub replay_gpu_ns: u64,
    /// Sum of exposed embedding readiness delay measured by instrumented graphs.
    pub replay_readiness_wait_ns: u64,
    /// Completed graphs with prepared readiness timing outputs.
    pub replay_readiness_samples: u64,
    /// Tokens covered by checkpoints returned from GPU prefix lookups.
    pub reused_tokens: u64,
    /// KV pages owned by immutable checkpoints.
    pub cached_pages: u64,
    /// KV pages reusable after completed GPU fences.
    pub free_pages: u64,
    /// Pages in the per-rank KV pool.
    pub total_pages: u64,
    /// Logical history tokens per KV page.
    pub page_tokens: u64,
    /// Requests attached to a successfully restored host prefix.
    pub host_hits: u64,
    /// Successfully restored tokens beyond each request's admission GPU prefix.
    pub host_reused_tokens: u64,
    /// Checkpoint records resident in the host store's registered memory.
    pub host_memory_records: u64,
    /// Checkpoint records in the host store's record directory.
    pub host_disk_records: u64,
    /// Bytes copied from GPU checkpoints to the host store.
    pub host_bytes_out: u64,
    /// Bytes copied from the host store into GPU pages and rows.
    pub host_bytes_in: u64,
    /// Bytes of weights one decode step reads for one request, as the core declares; zero
    /// when it declares none. Times verification steps per second, the weight bandwidth consumed.
    #[serde(default)]
    pub decode_weight_bytes: u64,
}

impl Snapshot {
    /// JSON object of every field plus `learned_drafter`, which reports whether
    /// the model has a learned drafter; `draft_steps` is zero without one.
    pub(super) fn json(&self, learned_drafter: bool) -> serde_json::Value {
        let mut value = serde_json::to_value(self).unwrap_or_default();
        if let Some(fields) = value.as_object_mut() {
            fields.insert("learned_drafter".into(), learned_drafter.into());
        }
        value
    }
}

/// Response body formats of `GET /metrics`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Format {
    /// Prometheus text exposition format 0.0.4 of every Helios counter and gauge.
    Prometheus,
    /// The [`Snapshot`] fields as one JSON object.
    Json,
}

impl Format {
    /// Selects the format from the `format` query parameter (`json` or
    /// `prometheus`), else from whichever of `application/json` and
    /// `text/plain` the `Accept` header ranks higher, else Prometheus text.
    /// Equal quality values keep the earlier media range.
    pub(super) fn negotiate(query: Option<&str>, accept: Option<&str>) -> Result<Self, String> {
        if let Some(format) = query
            .into_iter()
            .flat_map(|query| query.split('&'))
            .find_map(|pair| pair.strip_prefix("format="))
        {
            return match format {
                "json" => Ok(Self::Json),
                "prometheus" => Ok(Self::Prometheus),
                _ => Err(format!(
                    "unsupported metrics format {format:?}; use json or prometheus"
                )),
            };
        }
        let mut selected = (0.0, Self::Prometheus);
        for range in accept.unwrap_or_default().split(',') {
            let mut parameters = range.split(';');
            let media = parameters.next().unwrap_or_default().trim();
            let format = if media.eq_ignore_ascii_case("application/json") {
                Self::Json
            } else if media.eq_ignore_ascii_case("text/plain") {
                Self::Prometheus
            } else {
                continue;
            };
            let quality = parameters
                .find_map(|parameter| {
                    let (name, value) = parameter.split_once('=')?;
                    name.trim()
                        .eq_ignore_ascii_case("q")
                        .then(|| value.trim().parse::<f32>().ok())
                        .flatten()
                })
                .unwrap_or(1.0);
            if quality > selected.0 {
                selected = (quality, format);
            }
        }
        Ok(selected.1)
    }
}

const HOST_TIME_BUCKETS: [u64; 8] = [
    100_000,
    1_000_000,
    10_000_000,
    100_000_000,
    1_000_000_000,
    10_000_000_000,
    100_000_000_000,
    u64::MAX,
];
const HOST_TOKEN_BUCKETS: [u64; 8] = [64, 256, 1024, 4096, 16384, 65536, 262144, u64::MAX];

const fn is_strictly_ascending(bounds: &[u64]) -> bool {
    let mut i = 1;
    while i < bounds.len() {
        if bounds[i - 1] >= bounds[i] {
            return false;
        }
        i += 1;
    }
    true
}

// `partition_point` bucketing requires strictly ascending bounds; host buckets additionally
// terminate in `u64::MAX` so every `u64` value maps to a valid in-bounds index.
const _: () = {
    assert!(is_strictly_ascending(&HOST_TIME_BUCKETS));
    assert!(HOST_TIME_BUCKETS[HOST_TIME_BUCKETS.len() - 1] == u64::MAX);
    assert!(is_strictly_ascending(&HOST_TOKEN_BUCKETS));
    assert!(HOST_TOKEN_BUCKETS[HOST_TOKEN_BUCKETS.len() - 1] == u64::MAX);
    assert!(is_strictly_ascending(&Metrics::ITL_BUCKET_BOUNDS_NS));
};

#[derive(Default)]
pub(super) struct Metrics {
    pub scheduler_trace: scheduler::SchedulerMetrics,
    pub prefill_plot: std::sync::OnceLock<Box<super::dashboard::PrefillPlot>>,
    total_pages: u64,
    page_tokens: u64,
    decode_weight_bytes: u64,
    pub engram: Vec<std::sync::Arc<crate::engram::Stats>>,
    pub persistent_worker: Option<crate::execution::PersistentWorkerReader>,
    pub async_transfer_health: Vec<crate::execution::AsyncTransferHealth>,
    #[cfg(feature = "runtime-core")]
    pub async_transfers:
        std::sync::OnceLock<Vec<std::sync::Arc<crate::async_transfer::AsyncTransferRuntime>>>,
    prefill_tokens: AtomicU64,
    generated_tokens: AtomicU64,
    accepted_drafts: AtomicU64,
    draft_rounds: AtomicU64,
    verification_drafts: AtomicU64,
    verification_rounds: AtomicU64,
    pub admitted: AtomicU64,
    pub http_requests: [AtomicU64; 5],
    pub completed: AtomicU64,
    pub reasoning_budget_cuts: AtomicU64,
    pub cancelled: AtomicU64,
    pub failed: AtomicU64,
    replay_gpu_ns: AtomicU64,
    replay_readiness_wait_ns: AtomicU64,
    replay_readiness_samples: AtomicU64,
    launches: [AtomicU64; 9],
    graph_gpu_ns: [AtomicU64; 9],
    sampling_launches: [AtomicU64; 5],
    verify_steps: AtomicU64,
    speculative: Vec<Vec<RoundMetrics>>,
    speculative_active_batches: Vec<AtomicU64>,
    draft_sources: Vec<[AtomicU64; 2]>,
    mixed_grammar_decode_steps: AtomicU64,
    hetero_split_prestage_hits: AtomicU64,
    hetero_split_prestage_audits: AtomicU64,
    hetero_split_prestage_fallbacks: AtomicU64,
    split_masked_midpoint_deferrals: AtomicU64,
    constrained_max_inflight: AtomicU64,
    cache_lookups: AtomicU64,
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    reused_tokens: AtomicU64,
    snapshot_publications: AtomicU64,
    snapshot_evictions: AtomicU64,
    preemptions: AtomicU64,
    message_checkpoints: AtomicU64,
    prompt_checkpoints: AtomicU64,
    checkpoint_captures: [AtomicU64; 3],
    checkpoint_skips: [AtomicU64; 3],
    checkpoint_extra_work_ns: AtomicU64,
    checkpoint_anchor_guards: AtomicU64,
    pub(super) copyout_headroom_deferrals: AtomicU64,
    active_requests: AtomicU64,
    active_decode_lanes: AtomicU64,
    active_prefill_lanes: AtomicU64,
    inter_token_buckets: [AtomicU64; 12],
    inter_token_sum_ns: AtomicU64,
    free_slots: AtomicU64,
    retiring_slots: AtomicU64,
    free_pages: AtomicU64,
    free_snapshots: AtomicU64,
    snapshot_capacity: AtomicU64,
    snapshot_backing_pages: AtomicU64,
    cached_checkpoints: AtomicU64,
    cached_pages: AtomicU64,
    pub pending: AtomicU64,
    host_lookups: AtomicU64,
    host_hits: AtomicU64,
    host_reused_tokens: AtomicU64,
    host_stored: AtomicU64,
    host_row_refills: AtomicU64,
    host_retirement: [AtomicU64; 4],
    host_retirement_buckets: [AtomicU64; 8],
    host_retirement_pinned: AtomicU64,
    host_restores_by_tier: [AtomicU64; 3],
    /// Monotonic counter for DP-EP pinned host-DRAM state-snapshot restores, folded into
    /// `flare_host_cache_restores_total{tier="dram"}` at render time so periodic `Metrics::store`
    /// snapshots cannot overwrite or regress it.
    host_snapshot_overflow_restores: AtomicU64,
    host_lookup_outcomes: [AtomicU64; 5],
    host_store_reasons: [AtomicU64; 7],
    pub(super) host_retry_success: AtomicU64,
    pub(super) host_retry_abandoned: [AtomicU64; 6],
    host_cost_sums: [AtomicU64; 3],
    host_missing_tokens: [AtomicU64; 8],
    host_transfer_ns: [AtomicU64; 8],
    host_prefill_ns: [AtomicU64; 8],
    host_store_skipped: AtomicU64,
    host_store_failed: AtomicU64,
    host_held: [AtomicU64; 2],
    host_expired: [AtomicU64; 2],
    host_rows_thinned: [AtomicU64; 2],
    host_spill_skipped_unprofitable: [AtomicU64; 2],
    host_spill_skipped_unprofitable_bytes: [AtomicU64; 2],
    host_packed_records: [AtomicU64; 2],
    host_per_rank_records: [AtomicU64; 2],
    host_abandoned_stores: AtomicU64,
    host_root_records: [[AtomicU64; flare_selene::RootReason::COUNT]; 2],
    host_root_pages: [[AtomicU64; flare_selene::RootReason::COUNT]; 2],
    host_deeper_link_records: [AtomicU64; 2],
    host_deeper_link_pages: [AtomicU64; 2],
    host_slots: [AtomicU64; 3],
    host_dropped: [AtomicU64; 8],
    decode: std::sync::Mutex<flare_selene::codec_copy::DecodeStats>,
    codec_state: std::sync::OnceLock<crate::offload::KvCompression>,
    host_refusal_drops: [AtomicU64; 5],
    pub(super) host_reoffer_calls: AtomicU64,
    pub(super) host_reoffer_present: AtomicU64,
    host_parked: AtomicU64,
    host_fetched: AtomicU64,
    host_fetch_failed: AtomicU64,
    host_bytes_out: AtomicU64,
    host_bytes_in: AtomicU64,
    host_outbound_in_flight: AtomicU64,
    host_inbound_in_flight: AtomicU64,
    host_memory_records: AtomicU64,
    host_memory_bytes: AtomicU64,
    host_disk_records: AtomicU64,
    host_disk_bytes: AtomicU64,
    host_disk_reserved_records: AtomicU64,
    host_disk_reserved_bytes: AtomicU64,
    host_outbound_rate: AtomicU64,
    host_inbound_rate: AtomicU64,
    host_pool_rates_present: AtomicBool,
    host_pool_inbound_rates: [AtomicU64; 4],
    host_inbound_waiting: AtomicU64,
    learned_draft_steps: AtomicU64,
}

impl Metrics {
    #[cfg(test)]
    pub fn new(total_pages: u32, page_tokens: usize, decode_weight_bytes: u64, token_capacity: usize) -> Self {
        Self::with_request_capacity(
            total_pages,
            page_tokens,
            decode_weight_bytes,
            token_capacity,
            crate::execution::REQUEST_LANES,
        )
    }

    pub fn with_request_capacity(
        total_pages: u32,
        page_tokens: usize,
        decode_weight_bytes: u64,
        token_capacity: usize,
        request_capacity: usize,
    ) -> Self {
        Self {
            total_pages: total_pages as u64,
            page_tokens: page_tokens as u64,
            decode_weight_bytes,
            speculative: (0..=request_capacity)
                .map(|_| (0..token_capacity).map(|_| RoundMetrics::default()).collect())
                .collect(),
            speculative_active_batches: (0..(request_capacity + 1).div_ceil(64))
                .map(|_| AtomicU64::new(0))
                .collect(),
            draft_sources: (0..token_capacity.saturating_sub(1)).map(|_| Default::default()).collect(),
            ..Self::default()
        }
    }

    pub fn progress(&self, prefill: u64, generated: usize, accepted: u64, rounds: u64,
        verification_drafts: u64, verification_rounds: u64) {
        for (counter, value) in [
            (&self.prefill_tokens, prefill),
            (&self.generated_tokens, generated as u64),
            (&self.accepted_drafts, accepted),
            (&self.draft_rounds, rounds),
            (&self.verification_drafts, verification_drafts),
            (&self.verification_rounds, verification_rounds),
        ] {
            if value != 0 {
                counter.fetch_add(value, Ordering::Relaxed);
            }
        }
    }

    pub fn persistent_worker_snapshot(&self) -> Option<crate::execution::PersistentWorkerSnapshot> {
        self.persistent_worker
            .as_ref()
            .map(crate::execution::PersistentWorkerReader::snapshot)
    }

    pub fn snapshot(&self, learned_drafter: bool) -> Snapshot {
        Snapshot {
            draft_steps: if learned_drafter { self.learned_draft_steps.load(Ordering::Relaxed) } else { 0 },
            verify_steps: self.verify_steps.load(Ordering::Relaxed),
            prefill_tokens: self.prefill_tokens.load(Ordering::Relaxed),
            generated_tokens: self.generated_tokens.load(Ordering::Relaxed),
            accepted_drafts: self.accepted_drafts.load(Ordering::Relaxed),
            draft_rounds: self.draft_rounds.load(Ordering::Relaxed),
            verification_drafts: self.verification_drafts.load(Ordering::Relaxed),
            verification_rounds: self.verification_rounds.load(Ordering::Relaxed),
            active: self.active_requests.load(Ordering::Relaxed),
            active_decode_lanes: self.active_decode_lanes.load(Ordering::Relaxed),
            queued_prefill_lanes: self
                .active_prefill_lanes
                .load(Ordering::Relaxed)
                .saturating_add(self.pending.load(Ordering::Relaxed)),
            pending: self.pending.load(Ordering::Relaxed),
            completed: self.completed.load(Ordering::Relaxed),
            reasoning_budget_cuts: self.reasoning_budget_cuts.load(Ordering::Relaxed),
            failed: self.failed.load(Ordering::Relaxed),
            replay_gpu_ns: self.replay_gpu_ns.load(Ordering::Relaxed),
            replay_readiness_wait_ns: self.replay_readiness_wait_ns.load(Ordering::Relaxed),
            replay_readiness_samples: self.replay_readiness_samples.load(Ordering::Relaxed),
            reused_tokens: self.reused_tokens.load(Ordering::Relaxed),
            cached_pages: self.cached_pages.load(Ordering::Relaxed),
            free_pages: self.free_pages.load(Ordering::Relaxed),
            total_pages: self.total_pages,
            page_tokens: self.page_tokens,
            host_hits: self.host_hits.load(Ordering::Relaxed),
            host_reused_tokens: self.host_reused_tokens.load(Ordering::Relaxed),
            host_memory_records: self.host_memory_records.load(Ordering::Relaxed),
            host_disk_records: self.host_disk_records.load(Ordering::Relaxed),
            host_bytes_out: self.host_bytes_out.load(Ordering::Relaxed),
            host_bytes_in: self.host_bytes_in.load(Ordering::Relaxed),
            decode_weight_bytes: self.decode_weight_bytes,
        }
    }

    const GRAPH_KIND_LABELS: [&'static str; 9] = [
        "init",
        "restore",
        "resume",
        "prefill",
        "decode",
        "vision",
        "snapshot",
        "speculative",
        "mixed",
    ];

    fn graph_kind_index(kind: GraphKind) -> usize {
        match kind {
            GraphKind::Init => 0,
            GraphKind::Restore => 1,
            GraphKind::Resume => 2,
            GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill => 3,
            GraphKind::Decode => 4,
            GraphKind::Vision => 5,
            GraphKind::Snapshot => 6,
            GraphKind::Speculative => 7,
            GraphKind::Mixed => 8,
        }
    }

    fn record_replay_completed(
        &self,
        raw: u64,
        completed_at_ns: u64,
        timing: crate::execution::ExecutionTiming,
        prefill: u64,
    ) {
        if raw != 0 {
            self.replay_gpu_ns.fetch_add(raw, Ordering::Relaxed);
        }
        if prefill > 0 && self.scheduler_trace.is_enabled() && let Some(plot) = self.prefill_plot.get() {
            plot.record(completed_at_ns, raw, prefill);
        }
        if let Some(intervals) = timing.readiness {
            let wait_ns = intervals.wait_ns();
            if wait_ns != 0 {
                self.replay_readiness_wait_ns.fetch_add(wait_ns, Ordering::Relaxed);
            }
            self.replay_readiness_samples.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[cfg(test)]
    pub fn replay_completed(&self, completed_at_ns: u64, timing: crate::execution::ExecutionTiming, prefill: u64) {
        let raw = timing.gpu_ns.into_iter().flatten().max().unwrap_or(0);
        self.record_replay_completed(raw, completed_at_ns, timing, prefill);
    }

    pub fn replay_completed_for_kind(
        &self,
        kind: GraphKind,
        completed_at_ns: u64,
        timing: crate::execution::ExecutionTiming,
        prefill: u64,
    ) {
        let raw = timing.gpu_ns.into_iter().flatten().max().unwrap_or(0);
        if raw != 0 {
            self.graph_gpu_ns[Self::graph_kind_index(kind)].fetch_add(raw, Ordering::Relaxed);
        }
        self.record_replay_completed(raw, completed_at_ns, timing, prefill);
    }

    pub fn launched(&self, kind: GraphKind) {
        let index = Self::graph_kind_index(kind);
        self.launches[index].fetch_add(1, Ordering::Relaxed);
        let sampling_index = match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill => 0,
            GraphKind::Decode => 1,
            GraphKind::Resume => 2,
            GraphKind::Speculative => 3,
            GraphKind::Mixed => 4,
            _ => return,
        };
        self.sampling_launches[sampling_index].fetch_add(1, Ordering::Relaxed);
    }

    /// Increments both a `(batch, width)` round counter and the aggregate `verify_steps` counter
    /// in one place so `verify_steps` stays coupled to every `RoundMetrics::rounds` increment
    /// (quiescent `verify_steps == sum(speculative[*][*].rounds)` across all batches including 0).
    #[inline]
    fn record_speculative_round(&self, counters: &RoundMetrics) {
        counters.rounds.fetch_add(1, Ordering::Relaxed);
        self.verify_steps.fetch_add(1, Ordering::Relaxed);
    }

    pub fn speculative_completed(
        &self,
        batch: usize,
        width: usize,
        drafts: usize,
        elapsed_ns: u64,
        records: &[CompletionRecord],
    ) {
        const STACK_DRAFT_CAP: usize = 16;
        if drafts != 0 {
            self.learned_draft_steps
                .fetch_add(drafts as u64, Ordering::Relaxed);
        }
        let Some(counters) = width
            .checked_sub(1)
            .and_then(|w| self.speculative.get(batch)?.get(w))
        else {
            return;
        };
        self.record_speculative_round(counters);
        // Mark `batch` active in the render bitmap. A concurrent `/metrics` scrape that loads the
        // bitmap word between `record_speculative_round` and this `fetch_or(Release)` omits the
        // newly activated batch for that one scrape; the next scrape observes the set bit and
        // counters remain monotonic (self-healing one-sample exposition gap).
        if batch != 0 {
            let word_idx = batch >> 6;
            let bit = 1u64 << (batch & 63);
            if let Some(word) = self.speculative_active_batches.get(word_idx)
                && (word.load(Ordering::Relaxed) & bit) == 0
            {
                word.fetch_or(bit, Ordering::Release);
            }
        }
        if elapsed_ns != 0 {
            counters.gpu_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
        }
        if records.is_empty() {
            return;
        }
        let mut emitted = 0u64;
        let mut offered = 0u64;
        let mut accepted = 0u64;
        let mut offered_hist = [0u64; STACK_DRAFT_CAP + 1];
        let mut accepted_hist = [0u64; STACK_DRAFT_CAP + 1];
        let mut overflow_offered: Vec<u64> = Vec::new();
        let mut overflow_accepted: Vec<u64> = Vec::new();
        let mut max_offered = 0usize;
        for record in records {
            if record.status == 0 {
                continue;
            }
            let Some(v) = record.vector.as_ref() else {
                continue;
            };
            emitted = emitted.wrapping_add(v.emitted_count as u64);
            offered = offered.wrapping_add(v.offered_drafts as u64);
            accepted = accepted.wrapping_add(v.accepted_drafts as u64);
            let o = v.offered_drafts as usize;
            if o == 0 {
                continue;
            }
            let a = (v.accepted_drafts as usize).min(o);
            if o > max_offered {
                max_offered = o;
            }
            if o <= STACK_DRAFT_CAP {
                offered_hist[o] += 1;
                if a != 0 {
                    accepted_hist[a] += 1;
                }
            } else {
                assert!(
                    o <= self.draft_sources.len(),
                    "offered drafts {o} exceed configured draft_sources length {}",
                    self.draft_sources.len()
                );
                if overflow_offered.len() <= o {
                    overflow_offered.resize(o + 1, 0);
                    overflow_accepted.resize(o + 1, 0);
                }
                overflow_offered[o] += 1;
                if a != 0 {
                    overflow_accepted[a] += 1;
                }
            }
        }
        if emitted != 0 {
            counters.emitted.fetch_add(emitted, Ordering::Relaxed);
        }
        if offered != 0 {
            counters.offered.fetch_add(offered, Ordering::Relaxed);
        }
        if accepted != 0 {
            counters.accepted.fetch_add(accepted, Ordering::Relaxed);
        }
        if max_offered != 0 {
            let draft_sources = &self.draft_sources[..max_offered];
            let mut o_running = 0u64;
            let mut a_running = 0u64;
            if overflow_offered.is_empty() {
                for depth in (0..max_offered).rev() {
                    o_running += offered_hist[depth + 1];
                    a_running += accepted_hist[depth + 1];
                    let pair = &draft_sources[depth];
                    if o_running != 0 {
                        pair[0].fetch_add(o_running, Ordering::Relaxed);
                    }
                    if a_running != 0 {
                        pair[1].fetch_add(a_running, Ordering::Relaxed);
                    }
                }
            } else {
                for depth in (0..max_offered).rev() {
                    let idx = depth + 1;
                    o_running += overflow_offered[idx];
                    a_running += overflow_accepted[idx];
                    if idx <= STACK_DRAFT_CAP {
                        o_running += offered_hist[idx];
                        a_running += accepted_hist[idx];
                    }
                    let pair = &draft_sources[depth];
                    if o_running != 0 {
                        pair[0].fetch_add(o_running, Ordering::Relaxed);
                    }
                    if a_running != 0 {
                        pair[1].fetch_add(a_running, Ordering::Relaxed);
                    }
                }
            }
        }
    }

    pub fn constrained_submission(&self, outstanding: usize, mixed_decode: bool) {
        self.constrained_max_inflight
            .fetch_max(outstanding as u64, Ordering::Relaxed);
        if mixed_decode {
            self.mixed_grammar_decode_steps
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn record_hetero_split_prestage_hit(&self) {
        self.hetero_split_prestage_hits
            .fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_hetero_split_prestage_audit(&self, agreed: bool) {
        self.hetero_split_prestage_audits
            .fetch_add(1, Ordering::Relaxed);
        if !agreed {
            self.hetero_split_prestage_fallbacks
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn record_split_masked_midpoint_deferral(&self) {
        self.split_masked_midpoint_deferrals
            .fetch_add(1, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn hetero_split_prestage_stats(&self) -> (u64, u64, u64) {
        (
            self.hetero_split_prestage_hits.load(Ordering::Relaxed),
            self.hetero_split_prestage_audits.load(Ordering::Relaxed),
            self.hetero_split_prestage_fallbacks.load(Ordering::Relaxed),
        )
    }

    #[cfg(test)]
    pub(crate) fn split_masked_midpoint_deferrals(&self) -> u64 {
        self.split_masked_midpoint_deferrals.load(Ordering::Relaxed)
    }

    const ITL_BUCKET_BOUNDS_NS: [u64; 11] = [
        2_000_000,
        5_000_000,
        10_000_000,
        20_000_000,
        40_000_000,
        80_000_000,
        160_000_000,
        320_000_000,
        640_000_000,
        1_280_000_000,
        2_560_000_000,
    ];
    const ITL_BUCKET_LABELS: [&'static str; 11] = [
        "0.002", "0.005", "0.01", "0.02", "0.04", "0.08", "0.16", "0.32", "0.64", "1.28", "2.56",
    ];

    pub fn record_inter_token_ns(&self, delta_ns: u64) {
        let bucket = Self::ITL_BUCKET_BOUNDS_NS.partition_point(|&bound| bound < delta_ns);
        self.inter_token_buckets[bucket].fetch_add(1, Ordering::Relaxed);
        if delta_ns != 0 {
            self.inter_token_sum_ns
                .fetch_add(delta_ns, Ordering::Relaxed);
        }
    }

    pub fn scheduler(&self, stats: SchedulerStats) {
        if stats.host_lookups != 0 || stats.host_hits != 0 {
            for (target, value) in [
                (&self.host_lookups, stats.host_lookups),
                (&self.host_hits, stats.host_hits),
                (&self.host_reused_tokens, stats.host_reused_tokens),
                (&self.host_inbound_waiting, stats.inbound_waiting as u64),
            ] {
                target.store(value, Ordering::Relaxed);
            }
        }
        for (target, value) in [
            (&self.cache_lookups, stats.cache_lookups),
            (&self.cache_hits, stats.cache_hits),
            (&self.cache_misses, stats.cache_lookups - stats.cache_hits),
            (&self.reused_tokens, stats.reused_tokens),
            (&self.snapshot_publications, stats.snapshot_publications),
            (&self.snapshot_evictions, stats.snapshot_evictions),
            (&self.preemptions, stats.preemptions),
            (&self.message_checkpoints, stats.message_checkpoints),
            (&self.prompt_checkpoints, stats.prompt_checkpoints),
            (&self.checkpoint_captures[0], stats.checkpoint_anchor_captures),
            (&self.checkpoint_captures[1], stats.checkpoint_message_captures),
            (&self.checkpoint_captures[2], stats.checkpoint_endpoint_captures),
            (&self.checkpoint_skips[0], stats.checkpoint_skip_unknown_cost),
            (&self.checkpoint_skips[1], stats.checkpoint_skip_work_budget),
            (&self.checkpoint_skips[2], stats.checkpoint_skip_storage),
            (&self.checkpoint_extra_work_ns, stats.checkpoint_extra_work_ns),
            (&self.checkpoint_anchor_guards, stats.checkpoint_anchor_guards as u64),
            (&self.active_requests, stats.active_requests as u64),
            (&self.active_decode_lanes, stats.active_decode_lanes as u64),
            (&self.active_prefill_lanes, stats.active_prefill_lanes as u64),
            (&self.free_slots, stats.free_slots as u64),
            (&self.retiring_slots, stats.retiring_slots as u64),
            (&self.free_pages, stats.free_pages as u64),
            (&self.free_snapshots, stats.free_snapshots as u64),
            (&self.snapshot_capacity, stats.snapshot_capacity as u64),
            (
                &self.snapshot_backing_pages,
                stats.snapshot_backing_pages as u64,
            ),
            (&self.cached_checkpoints, stats.cached_checkpoints as u64),
            (&self.cached_pages, stats.cached_pages as u64),
        ] {
            target.store(value, Ordering::Relaxed);
        }
    }

    pub(super) fn host_lookup_outcome(&self, outcome: crate::offload::LookupOutcome) {
        self.host_lookup_outcomes[outcome as usize].fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn host_store_outcome(&self, outcome: flare_selene::StoreOutcome) {
        use flare_selene::StoreOutcome;
        let reason = match outcome {
            StoreOutcome::Queued => return,
            StoreOutcome::Present => 0,
            StoreOutcome::Retry(reason) => reason as usize + 1,
            StoreOutcome::Oversize => 5,
            StoreOutcome::Unprofitable => 6,
        };
        self.host_store_reasons[reason].fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn record_host_dram_restores(&self, count: u64) {
        if count != 0 {
            self.host_snapshot_overflow_restores
                .fetch_add(count, Ordering::Relaxed);
        }
    }

    pub(super) fn host_lookup_cost(
        &self,
        missing_tokens: u64,
        transfer_seconds: f64,
        prefill_saved_seconds: f64,
    ) {
        for (index, (buckets, value, limits)) in [
            (&self.host_missing_tokens, missing_tokens, HOST_TOKEN_BUCKETS),
            (
                &self.host_transfer_ns,
                (transfer_seconds * 1e9) as u64,
                HOST_TIME_BUCKETS,
            ),
            (
                &self.host_prefill_ns,
                (prefill_saved_seconds * 1e9) as u64,
                HOST_TIME_BUCKETS,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            if value != 0 {
                self.host_cost_sums[index].fetch_add(value, Ordering::Relaxed);
            }
            let bucket = limits.partition_point(|&limit| limit < value);
            buckets[bucket].fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(super) fn codec_placement(&self, placement: crate::offload::KvCompression) {
        let _ = self.codec_state.set(placement);
    }

    /// Host prefix store counters and gauges, written from the model thread.
    /// Lookups, hits, and reused tokens come from the scheduler, which applies
    /// the fetch policy.
    pub fn store(&self, stats: StoreStats) {
        if self.codec_state.get().is_some_and(|placement| *placement != crate::offload::KvCompression::Off) {
            *self.decode.lock().unwrap() = stats.decode;
        }
        for (gauge, value) in self
            .host_retirement_buckets
            .iter()
            .zip(stats.retirement_latency_buckets)
        {
            gauge.store(value, Ordering::Relaxed);
        }
        self.host_retirement_pinned
            .store(stats.retirement_pinned_bytes, Ordering::Relaxed);
        for (gauge, count) in self
            .host_restores_by_tier
            .iter()
            .zip(stats.restores_by_tier)
        {
            gauge.store(count, Ordering::Relaxed);
        }
        for (gauge, value) in self.host_retirement.iter().zip([
            stats.retirement_paths,
            stats.retirement_max_depth,
            stats.retirement_ns,
            stats.retirement_max_ns,
        ]) {
            gauge.store(value, Ordering::Relaxed);
        }
        for (counter, value) in self
            .host_held
            .iter()
            .chain(&self.host_refusal_drops)
            .chain(&self.host_dropped)
            .chain(&self.host_expired)
            .chain(&self.host_rows_thinned)
            .chain(&self.host_packed_records)
            .chain(&self.host_per_rank_records)
            .zip(
                stats
                    .held
                    .into_iter()
                    .chain(stats.refusal_drops)
                    .chain(stats.dropped)
                    .chain(stats.expired)
                    .chain(stats.rows_thinned)
                    .chain(stats.packed_records)
                    .chain(stats.per_rank_records),
            )
        {
            counter.store(value, Ordering::Relaxed);
        }
        for tier in 0..stats.root_records.len() {
            self.host_deeper_link_records[tier]
                .store(stats.deeper_link_records[tier], Ordering::Relaxed);
            self.host_deeper_link_pages[tier]
                .store(stats.deeper_link_pages[tier], Ordering::Relaxed);
            self.host_spill_skipped_unprofitable[tier]
                .store(stats.spill_skipped_unprofitable[tier], Ordering::Relaxed);
            self.host_spill_skipped_unprofitable_bytes[tier].store(
                stats.spill_skipped_unprofitable_bytes[tier],
                Ordering::Relaxed,
            );
            for reason in 0..flare_selene::RootReason::COUNT {
                self.host_root_records[tier][reason]
                    .store(stats.root_records[tier][reason], Ordering::Relaxed);
                self.host_root_pages[tier][reason]
                    .store(stats.root_pages[tier][reason], Ordering::Relaxed);
            }
        }
        for (target, value) in [
            (&self.host_stored, stats.stored),
            (&self.host_abandoned_stores, stats.abandoned_stores),
            (&self.host_row_refills, stats.row_refills),
            (&self.host_store_skipped, stats.store_skipped),
            (&self.host_store_failed, stats.store_failed),
            (&self.host_parked, stats.parked_records as u64),
            (&self.host_fetched, stats.fetched),
            (&self.host_fetch_failed, stats.fetch_failed),
            (&self.host_bytes_out, stats.bytes_out),
            (&self.host_bytes_in, stats.bytes_in),
            (
                &self.host_outbound_in_flight,
                stats.outbound_in_flight as u64,
            ),
            (&self.host_inbound_in_flight, stats.inbound_in_flight as u64),
            (&self.host_memory_records, stats.memory_records as u64),
            (&self.host_slots[0], stats.slots_used as u64),
            (&self.host_slots[1], stats.slots_total as u64),
            (&self.host_slots[2], stats.intake_slots as u64),
            (&self.host_memory_bytes, stats.memory_bytes),
            (&self.host_disk_records, stats.disk_records as u64),
            (&self.host_disk_bytes, stats.disk_bytes),
            (
                &self.host_disk_reserved_records,
                stats.disk_reserved_records as u64,
            ),
            (&self.host_disk_reserved_bytes, stats.disk_reserved_bytes),
            (
                &self.host_outbound_rate,
                stats.outbound_rate.max(0.0) as u64,
            ),
            (&self.host_inbound_rate, stats.inbound_rate.max(0.0) as u64),
        ] {
            target.store(value, Ordering::Relaxed);
        }
        if let Some(rates) = stats.pool_inbound_rates {
            for (target, rate) in self.host_pool_inbound_rates.iter().zip(rates) {
                target.store(rate.max(0.0) as u64, Ordering::Relaxed);
            }
            self.host_pool_rates_present.store(true, Ordering::Release);
        } else {
            self.host_pool_rates_present.store(false, Ordering::Release);
        }
    }

    pub fn render(&self) -> String {
        use super::logprobs::push_u64;
        use crate::offload::KvCompression;

        // Collect 1-based active speculative batch indices once from the compact bitmap
        // (O(words + active_batches) instead of 5 full scans over the batch x width matrix).
        // `Acquire` pairs with `speculative_completed`'s `fetch_or(Release)`: a scrape that races
        // ahead of the first `fetch_or` for a batch skips that batch for one scrape and self-heals
        // on the next scrape with monotonic totals.
        let mut active_spec_stack = [0usize; 64];
        let mut active_spec_len = 0usize;
        let mut active_spec_heap: Vec<usize> = Vec::new();
        for (word_idx, word) in self.speculative_active_batches.iter().enumerate() {
            let mut bits = word.load(Ordering::Acquire);
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let batch = (word_idx << 6) | tz;
                if batch != 0
                    && let Some(widths) = self.speculative.get(batch)
                    && widths.iter().any(|c| c.rounds.load(Ordering::Relaxed) != 0)
                {
                    if active_spec_heap.is_empty() && active_spec_len < active_spec_stack.len() {
                        active_spec_stack[active_spec_len] = batch;
                        active_spec_len += 1;
                    } else {
                        if active_spec_heap.is_empty() {
                            active_spec_heap.reserve(active_spec_len + 16);
                            active_spec_heap
                                .extend_from_slice(&active_spec_stack[..active_spec_len]);
                        }
                        active_spec_heap.push(batch);
                    }
                }
            }
        }
        let active_spec_batches: &[usize] = if active_spec_heap.is_empty() {
            &active_spec_stack[..active_spec_len]
        } else {
            &active_spec_heap
        };

        let width_count = self.speculative.first().map_or(0, Vec::len);
        let spec_estimate = active_spec_batches
            .len()
            .saturating_mul(width_count)
            .saturating_mul(360);
        let draft_estimate = self.draft_sources.len().saturating_mul(160);
        let mut text = String::with_capacity(
            32_768usize
                .saturating_add(spec_estimate)
                .saturating_add(draft_estimate),
        );

        let placement = self.codec_state.get().copied().unwrap_or_default();
        if placement != KvCompression::Off {
            let _ = writeln!(text, "# HELP flare_kv_codec_active Active lossless KV checkpoint codec placement.");
            let _ = writeln!(text, "# TYPE flare_kv_codec_active gauge");
            let _ = writeln!(text, "flare_kv_codec_active{{placement=\"{placement}\"}} 1");
            let stats = *self.decode.lock().unwrap();
            for (name, help, value) in [
                (
                    "original_bytes_total",
                    "Logical uncompressed KV checkpoint bytes processed by the codec.",
                    stats.original_bytes,
                ),
                (
                    "stored_bytes_total",
                    "Compressed or literal stored KV checkpoint bytes processed by the codec.",
                    stats.stored_bytes,
                ),
                (
                    "failed_windows_total",
                    "KV checkpoint codec windows that failed encode or decode.",
                    stats.failed_windows,
                ),
                (
                    "transform_nanoseconds_total",
                    "Cumulative time spent in KV checkpoint codec transforms and coding.",
                    stats.transform_ns,
                ),
            ] {
                let _ = writeln!(text, "# HELP flare_kv_codec_{name} {help}");
                let _ = writeln!(text, "# TYPE flare_kv_codec_{name} counter");
                let _ = writeln!(text, "flare_kv_codec_{name}{{placement=\"{placement}\"}} {value}");
            }
            text.push_str(
                "# HELP flare_kv_codec_verification_failures_total CRC-32/IEEE verification failures during KV checkpoint decode.\n\
                 # TYPE flare_kv_codec_verification_failures_total counter\n",
            );
            for (stage, value) in [("stored", stats.stored_failures), ("original", stats.original_failures)] {
                text.push_str("flare_kv_codec_verification_failures_total{stage=\"");
                text.push_str(stage);
                text.push_str("\"} ");
                push_u64(&mut text, value);
                text.push('\n');
            }
        }
        let dram_overflow = self.host_snapshot_overflow_restores.load(Ordering::Relaxed);
        for (idx, (tier, count)) in ["gpu", "dram", "nvme"]
            .iter()
            .zip(&self.host_restores_by_tier)
            .enumerate()
        {
            let value = count
                .load(Ordering::Relaxed)
                .saturating_add(if idx == 1 { dram_overflow } else { 0 });
            text.push_str("flare_host_cache_restores_total{tier=\"");
            text.push_str(tier);
            text.push_str("\"} ");
            push_u64(&mut text, value);
            text.push('\n');
        }
        text.push_str("# TYPE flare_host_cache_retirement_seconds histogram\n");
        for (ms, count) in flare_selene::RETIREMENT_LATENCY_MS
            .iter()
            .zip(&self.host_retirement_buckets)
        {
            text.push_str("flare_host_cache_retirement_seconds_bucket{le=\"");
            let _ = write!(text, "{}", *ms as f64 / 1000.0);
            text.push_str("\"} ");
            push_u64(&mut text, count.load(Ordering::Relaxed));
            text.push('\n');
        }
        let [paths, max_depth, elapsed_ns, max_ns] = self
            .host_retirement
            .each_ref()
            .map(|value| value.load(Ordering::Relaxed));
        text.push_str("flare_host_cache_retirement_seconds_bucket{le=\"+Inf\"} ");
        push_u64(&mut text, paths);
        text.push_str("\nflare_host_cache_retirement_seconds_count ");
        push_u64(&mut text, paths);
        text.push_str("\nflare_host_cache_retirement_seconds_sum ");
        let _ = writeln!(text, "{}", elapsed_ns as f64 / 1e9);
        text.push_str("flare_host_cache_retirement_pinned_bytes ");
        push_u64(&mut text, self.host_retirement_pinned.load(Ordering::Relaxed));
        text.push('\n');
        for (name, value) in [
            ("paths_total", paths),
            ("max_depth", max_depth),
            ("nanoseconds_total", elapsed_ns),
            ("max_nanoseconds", max_ns),
        ] {
            text.push_str("flare_host_cache_retirement_");
            text.push_str(name);
            text.push(' ');
            push_u64(&mut text, value);
            text.push('\n');
        }
        text.push_str("# HELP flare_host_cache_held_total Records held because the next tier could not accept them.\n# TYPE flare_host_cache_held_total counter\n# HELP flare_host_cache_dropped_total Host records dropped at the local end, through oversize or I/O errors, or by a refused pool put.\n# TYPE flare_host_cache_dropped_total counter\n");
        text.push_str("# TYPE flare_host_cache_pool_refusal_drops_total counter\n");
        for (reason, count) in ["invalid", "unlinked", "oversize", "budget", "inflight"]
            .iter()
            .zip(&self.host_refusal_drops)
        {
            text.push_str("flare_host_cache_pool_refusal_drops_total{reason=\"");
            text.push_str(reason);
            text.push_str("\"} ");
            push_u64(&mut text, count.load(Ordering::Relaxed));
            text.push('\n');
        }
        text.push_str("# TYPE flare_host_cache_expired_total counter\n");
        text.push_str("# HELP flare_host_cache_rows_thinned_total Rows eagerly dropped after a child commits.\n# TYPE flare_host_cache_rows_thinned_total counter\n");
        text.push_str("# HELP flare_host_cache_packed_records_total Records stored with identical rank bytes packed once.\n# TYPE flare_host_cache_packed_records_total counter\n# HELP flare_host_cache_per_rank_records_total Records stored with separate rank bytes.\n# TYPE flare_host_cache_per_rank_records_total counter\n# HELP flare_host_cache_abandoned_stores_total Stores abandoned after later rank bytes differed.\n# TYPE flare_host_cache_abandoned_stores_total counter\n");
        text.push_str("flare_host_cache_abandoned_stores_total ");
        push_u64(&mut text, self.host_abandoned_stores.load(Ordering::Relaxed));
        text.push('\n');
        text.push_str("# HELP flare_host_cache_root_records_total Records copied as roots.\n# TYPE flare_host_cache_root_records_total counter\n");
        text.push_str("# HELP flare_host_cache_root_pages_total Pages copied in root records.\n# TYPE flare_host_cache_root_pages_total counter\n");
        text.push_str("# HELP flare_host_cache_deeper_link_records_total Records linked under a later offered ancestor.\n# TYPE flare_host_cache_deeper_link_records_total counter\n");
        text.push_str("# HELP flare_host_cache_deeper_link_pages_total Pages copied in records linked under a later offered ancestor.\n# TYPE flare_host_cache_deeper_link_pages_total counter\n");
        for (tier, name) in ["dram", "pool"].into_iter().enumerate() {
            for (metric, counters) in [
                ("deeper_link_records", &self.host_deeper_link_records),
                ("deeper_link_pages", &self.host_deeper_link_pages),
            ] {
                text.push_str("flare_host_cache_");
                text.push_str(metric);
                text.push_str("_total{tier=\"");
                text.push_str(name);
                text.push_str("\"} ");
                push_u64(&mut text, counters[tier].load(Ordering::Relaxed));
                text.push('\n');
            }
            for (reason, label) in ["first", "no_held_ancestor"].into_iter().enumerate() {
                text.push_str("flare_host_cache_root_records_total{tier=\"");
                text.push_str(name);
                text.push_str("\",reason=\"");
                text.push_str(label);
                text.push_str("\"} ");
                push_u64(&mut text, self.host_root_records[tier][reason].load(Ordering::Relaxed));
                text.push('\n');
                text.push_str("flare_host_cache_root_pages_total{tier=\"");
                text.push_str(name);
                text.push_str("\",reason=\"");
                text.push_str(label);
                text.push_str("\"} ");
                push_u64(&mut text, self.host_root_pages[tier][reason].load(Ordering::Relaxed));
                text.push('\n');
            }
        }
        for (i, tier) in ["dram", "nvme"].into_iter().enumerate() {
            for (name, counters) in [
                ("packed_records", &self.host_packed_records),
                ("per_rank_records", &self.host_per_rank_records),
            ] {
                text.push_str("flare_host_cache_");
                text.push_str(name);
                text.push_str("_total{tier=\"");
                text.push_str(tier);
                text.push_str("\"} ");
                push_u64(&mut text, counters[i].load(Ordering::Relaxed));
                text.push('\n');
            }
            text.push_str("flare_host_cache_rows_thinned_total{tier=\"");
            text.push_str(tier);
            text.push_str("\"} ");
            push_u64(&mut text, self.host_rows_thinned[i].load(Ordering::Relaxed));
            text.push_str("\nflare_host_cache_expired_total{tier=\"");
            text.push_str(tier);
            text.push_str("\"} ");
            push_u64(&mut text, self.host_expired[i].load(Ordering::Relaxed));
            text.push_str("\nflare_host_cache_held_total{tier=\"");
            text.push_str(tier);
            text.push_str("\"} ");
            push_u64(&mut text, self.host_held[i].load(Ordering::Relaxed));
            text.push('\n');
            for (reason, index) in [
                ("end_of_chain", i * 3),
                ("oversize", i * 3 + 1),
                ("io_error", i * 3 + 2),
                ("pool_refused", 6 + i),
            ]
            {
                text.push_str("flare_host_cache_dropped_total{tier=\"");
                text.push_str(tier);
                text.push_str("\",reason=\"");
                text.push_str(reason);
                text.push_str("\"} ");
                push_u64(&mut text, self.host_dropped[index].load(Ordering::Relaxed));
                text.push('\n');
            }
        }
        text.push_str("# HELP flare_host_cache_spill_skipped_unprofitable_total Spills skipped because standalone restore latency exceeds the profitability threshold.\n# TYPE flare_host_cache_spill_skipped_unprofitable_total counter\n");
        text.push_str("# HELP flare_host_cache_spill_skipped_unprofitable_bytes_total Bytes of spills skipped because standalone restore latency exceeds the profitability threshold.\n# TYPE flare_host_cache_spill_skipped_unprofitable_bytes_total counter\n");
        for (i, tier) in ["nvme", "pool"].into_iter().enumerate() {
            text.push_str("flare_host_cache_spill_skipped_unprofitable_total{tier=\"");
            text.push_str(tier);
            text.push_str("\"} ");
            push_u64(&mut text, self.host_spill_skipped_unprofitable[i].load(Ordering::Relaxed));
            text.push_str("\nflare_host_cache_spill_skipped_unprofitable_bytes_total{tier=\"");
            text.push_str(tier);
            text.push_str("\"} ");
            push_u64(
                &mut text,
                self.host_spill_skipped_unprofitable_bytes[i].load(Ordering::Relaxed),
            );
            text.push('\n');
        }
        for (name, label, names, counters) in [
            ("checkpoint_captures_total", "role", &["anchor", "message", "endpoint"][..], &self.checkpoint_captures[..]),
            ("checkpoint_skips_total", "reason", &["unknown_cost", "work_budget", "storage"][..], &self.checkpoint_skips[..]),
        ] {
            text.push_str("# TYPE flare_");
            text.push_str(name);
            text.push_str(" counter\n");
            for (value, counter) in names.iter().zip(counters) {
                text.push_str("flare_");
                text.push_str(name);
                text.push('{');
                text.push_str(label);
                text.push_str("=\"");
                text.push_str(value);
                text.push_str("\"} ");
                push_u64(&mut text, counter.load(Ordering::Relaxed));
                text.push('\n');
            }
        }
        for (name, kind, counter) in [
            ("checkpoint_extra_work_nanoseconds_total", "counter", &self.checkpoint_extra_work_ns),
            ("checkpoint_anchor_reservations", "gauge", &self.checkpoint_anchor_guards),
            ("host_cache_copyout_headroom_deferrals_total", "counter", &self.copyout_headroom_deferrals),
        ] {
            text.push_str("# TYPE flare_");
            text.push_str(name);
            text.push(' ');
            text.push_str(kind);
            text.push_str("\nflare_");
            text.push_str(name);
            text.push(' ');
            push_u64(&mut text, counter.load(Ordering::Relaxed));
            text.push('\n');
        }
        for (name, labels, counters) in [
            (
                "host_cache_retry_abandoned_total",
                &[
                    "inflight", "slabs", "queue", "budget", "oversize", "io_error",
                ][..],
                &self.host_retry_abandoned[..],
            ),
            (
                "host_cache_lookup_outcomes_total",
                &[
                    "no_match",
                    "cost_rejected",
                    "capacity_rejected",
                    "enqueue_rejected",
                    "admitted",
                ][..],
                &self.host_lookup_outcomes[..],
            ),
            (
                "host_cache_store_reasons_total",
                &[
                    "present",
                    "inflight",
                    "slabs",
                    "queue",
                    "budget",
                    "oversize",
                    "unprofitable",
                ][..],
                &self.host_store_reasons[..],
            ),
        ] {
            text.push_str("# TYPE flare_");
            text.push_str(name);
            text.push_str(" counter\n");
            for (label, counter) in labels.iter().zip(counters) {
                text.push_str("flare_");
                text.push_str(name);
                text.push_str("{reason=\"");
                text.push_str(label);
                text.push_str("\"} ");
                push_u64(&mut text, counter.load(Ordering::Relaxed));
                text.push('\n');
            }
        }
        for (index, (name, counters, limits)) in [
            (
                "host_cache_missing_tokens",
                &self.host_missing_tokens,
                HOST_TOKEN_BUCKETS,
            ),
            (
                "host_cache_estimated_transfer_ns",
                &self.host_transfer_ns,
                HOST_TIME_BUCKETS,
            ),
            (
                "host_cache_estimated_prefill_ns",
                &self.host_prefill_ns,
                HOST_TIME_BUCKETS,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            text.push_str("# TYPE flare_");
            text.push_str(name);
            text.push_str(" histogram\n");
            let mut count = 0u64;
            for (counter, limit) in counters.iter().zip(limits) {
                count += counter.load(Ordering::Relaxed);
                text.push_str("flare_");
                text.push_str(name);
                text.push_str("_bucket{le=\"");
                if limit == u64::MAX {
                    text.push_str("+Inf");
                } else {
                    push_u64(&mut text, limit);
                }
                text.push_str("\"} ");
                push_u64(&mut text, count);
                text.push('\n');
            }
            text.push_str("flare_");
            text.push_str(name);
            text.push_str("_count ");
            push_u64(&mut text, count);
            text.push_str("\nflare_");
            text.push_str(name);
            text.push_str("_sum ");
            push_u64(&mut text, self.host_cost_sums[index].load(Ordering::Relaxed));
            text.push('\n');
        }

        for (name, help, counts) in [
            ("execution_nanoseconds_total", "Raw execution time by scheduler selection reason, including readiness stalls and isolated host handoff.", &self.scheduler_trace.execution_ns),
            ("executions_total", "Completed physical executions by scheduler selection reason; each generation round counts once.", &self.scheduler_trace.executions),
        ] {
            text.push_str("# HELP flare_scheduler_");
            text.push_str(name);
            text.push(' ');
            text.push_str(help);
            text.push_str("\n# TYPE flare_scheduler_");
            text.push_str(name);
            text.push_str(" counter\n");
            for (reason, count) in ["ordinary", "discovery", "timing_refresh", "acceptance_learning"].into_iter().zip(counts) {
                text.push_str("flare_scheduler_");
                text.push_str(name);
                text.push_str("{reason=\"");
                text.push_str(reason);
                text.push_str("\"} ");
                push_u64(&mut text, count.load(Ordering::Relaxed));
                text.push('\n');
            }
        }
        for (name, help, count) in [
            ("replay_gpu_nanoseconds_total", "Sum of maximum rank-local CUDA durations of completed graphs, including readiness waits.", &self.replay_gpu_ns),
            ("replay_readiness_wait_nanoseconds_total", "Exposed embedding readiness delay measured across ranks; includes RAM and disk delivery.", &self.replay_readiness_wait_ns),
            ("replay_readiness_samples_total", "Completed graphs with prepared readiness timing outputs.", &self.replay_readiness_samples),
        ] {
            metric(&mut text, name, "counter", help, count.load(Ordering::Relaxed));
        }
        text.push_str("# HELP flare_http_requests_total HTTP generation or token-count requests by API, before request validation.\n# TYPE flare_http_requests_total counter\n");
        for (api, count) in [
            "chat",
            "completions",
            "messages",
            "responses",
            "count_tokens",
        ]
        .into_iter()
        .zip(&self.http_requests)
        {
            text.push_str("flare_http_requests_total{api=\"");
            text.push_str(api);
            text.push_str("\"} ");
            push_u64(&mut text, count.load(Ordering::Relaxed));
            text.push('\n');
        }

        crate::engram::Stats::render_all(&self.engram, &mut text);
        if let Some(worker) = self.persistent_worker_snapshot() {
            render_persistent_worker_metrics(&mut text, &worker);
        }
        #[cfg(feature = "runtime-core")]
        if let Some(channels) = self.async_transfers.get() {
            if !channels.is_empty() {
                render_async_transfer_metrics(&mut text, channels);
            }
        }
        text.push_str("# HELP flare_sampling_graph_launches_total Successful native submissions by captured sampler mode; includes consumption-only prefill.\n# TYPE flare_sampling_graph_launches_total counter\n");
        for (kind, count) in ["prefill", "decode", "resume", "speculative", "mixed"]
            .into_iter()
            .zip(&self.sampling_launches)
        {
            text.push_str("flare_sampling_graph_launches_total{kind=\"");
            text.push_str(kind);
            text.push_str("\",mode=\"general\"} ");
            push_u64(&mut text, count.load(Ordering::Relaxed));
            text.push('\n');
        }
        const SPECULATIVE_METRICS: [(&str, &str, fn(&RoundMetrics) -> &AtomicU64); 5] = [
            (
                "rounds_total",
                "Completed speculative generation programs, including terminal no-op rounds.",
                |c| &c.rounds,
            ),
            (
                "gpu_nanoseconds_total",
                "CUDA event duration of complete speculative generation programs, including proposal and verification work; excludes transport.",
                |c| &c.gpu_ns,
            ),
            (
                "emitted_tokens_total",
                "Raw emitted tokens in completed speculative records, including lanes cancelled after submission.",
                |c| &c.emitted,
            ),
            (
                "offered_drafts_total",
                "Drafts offered in completed speculative records.",
                |c| &c.offered,
            ),
            (
                "accepted_drafts_total",
                "Accepted draft tokens after EOS and output-budget clipping.",
                |c| &c.accepted,
            ),
        ];
        for (metric_name, help, field) in SPECULATIVE_METRICS {
            text.push_str("# HELP flare_speculative_");
            text.push_str(metric_name);
            text.push(' ');
            text.push_str(help);
            text.push_str("\n# TYPE flare_speculative_");
            text.push_str(metric_name);
            text.push_str(" counter\n");
            for &batch in active_spec_batches {
                let widths = &self.speculative[batch];
                for (width, counts) in (1usize..).zip(widths) {
                    text.push_str("flare_speculative_");
                    text.push_str(metric_name);
                    text.push_str("{batch=\"");
                    push_u64(&mut text, batch as u64);
                    text.push_str("\",width=\"");
                    push_u64(&mut text, width as u64);
                    text.push_str("\"} ");
                    push_u64(&mut text, field(counts).load(Ordering::Relaxed));
                    text.push('\n');
                }
            }
        }
        text.push_str("# HELP flare_speculative_drafts_total Draft outcomes by one-based depth and proposal source; accepted counts are clipped at EOS/output budget.\n# TYPE flare_speculative_drafts_total counter\n");
        for (index, outcomes) in self.draft_sources.iter().enumerate() {
            let depth = (index + 1) as u64;
            text.push_str("flare_speculative_drafts_total{depth=\"");
            push_u64(&mut text, depth);
            text.push_str("\",source=\"mtp\",outcome=\"offered\"} ");
            push_u64(&mut text, outcomes[0].load(Ordering::Relaxed));
            text.push_str("\nflare_speculative_drafts_total{depth=\"");
            push_u64(&mut text, depth);
            text.push_str("\",source=\"mtp\",outcome=\"accepted\"} ");
            push_u64(&mut text, outcomes[1].load(Ordering::Relaxed));
            text.push('\n');
        }
        for (name, help, value) in [
            (
                "prefill_tokens_total",
                "Prompt tokens consumed by successful completed prefill work, excluding padding and prefix reuse.",
                &self.prefill_tokens,
            ),
            (
                "generated_tokens_total",
                "Committed generated tokens, including host-forced tokens, EOS and tokens subsequently withheld by text stops.",
                &self.generated_tokens,
            ),
            (
                "accepted_draft_tokens_total",
                "Accepted draft tokens from progressing live request rounds, excluding the bonus token.",
                &self.accepted_drafts,
            ),
            (
                "draft_request_rounds_total",
                "Progressing live request rounds offering at least one draft; denominator for mean acceptance length.",
                &self.draft_rounds,
            ),
            (
                "verification_draft_tokens_total",
                "Draft positions allocated for progressing live request rounds, including rejected drafts and excluding padding.",
                &self.verification_drafts,
            ),
            (
                "verification_request_rounds_total",
                "Progressing live decode or verification request rounds, including zero-draft rounds; denominator for mean planned verification depth.",
                &self.verification_rounds,
            ),
            (
                "requests_admitted_total",
                "Requests admitted into a physical model slot.",
                &self.admitted,
            ),
            (
                "requests_completed_total",
                "Served HTTP and Decisions requests whose generation and output validation completed successfully (including explicit token stops), plus direct in-process ModelRuntime::generate* requests whose model generation completed successfully.",
                &self.completed,
            ),
            (
                "reasoning_budget_cuts_total",
                "Requests whose reasoning was closed by their hard token budget.",
                &self.reasoning_budget_cuts,
            ),
            (
                "requests_cancelled_total",
                "Queued, active, or unread served HTTP and Decisions requests cancelled or disconnected before output validation completes (or before model generation completes for direct in-process ModelRuntime::generate* callers).",
                &self.cancelled,
            ),
            (
                "requests_failed_total",
                "Model requests failed by admission, execution, grammar, or output processing.",
                &self.failed,
            ),
            (
                "mixed_grammar_decode_steps_total",
                "Successful decode and speculative submissions containing both grammar-constrained and unconstrained request lanes.",
                &self.mixed_grammar_decode_steps,
            ),
            (
                "hetero_split_prestage_hits_total",
                "HeteroSplit SplitVerify waves whose Phase-2 verifier rung was predicted ahead of Phase-1 completion.",
                &self.hetero_split_prestage_hits,
            ),
            (
                "hetero_split_prestage_audits_total",
                "Retrospective causal audits executed on predicted multi-rung HeteroSplit waves.",
                &self.hetero_split_prestage_audits,
            ),
            (
                "hetero_split_prestage_fallbacks_total",
                "Retrospective causal audits on HeteroSplit waves that disagreed with the predicted rung and triggered next-wave midpoint re-election.",
                &self.hetero_split_prestage_fallbacks,
            ),
            (
                "split_masked_midpoint_deferrals_total",
                "Grammar-masked DP-EP SplitSpeculative and HeteroSplit waves that bypassed midpoint confidence bidding via a settled or single-candidate verifier prediction (retrospectively audited on multi-rung ladders).",
                &self.split_masked_midpoint_deferrals,
            ),
            (
                "cache_lookups_total",
                "Prefix lookups during model admission, including admissions rejected for resource pressure.",
                &self.cache_lookups,
            ),
            (
                "cache_hits_total",
                "Prefix lookups returning a GPU-ready checkpoint.",
                &self.cache_hits,
            ),
            (
                "cache_reused_tokens_total",
                "Tokens covered by checkpoints returned from prefix lookups.",
                &self.reused_tokens,
            ),
            (
                "snapshot_publications_total",
                "Unique checkpoints made visible after completed GPU writes.",
                &self.snapshot_publications,
            ),
            (
                "message_checkpoints_total",
                "Exact rendered message endpoints retained after completed snapshot copies.",
                &self.message_checkpoints,
            ),
            (
                "prompt_checkpoints_total",
                "Exact prompt endpoints retained after completed snapshot copies.",
                &self.prompt_checkpoints,
            ),
            (
                "snapshot_evictions_total",
                "Checkpoints logically evicted; GPU retirement may still be pending.",
                &self.snapshot_evictions,
            ),
            (
                "preemptions_total",
                "Requests that yielded their KV pages under pressure and were readmitted.",
                &self.preemptions,
            ),
            (
                "host_cache_lookups_total",
                "Host prefix store lookups above the GPU checkpoint during admission.",
                &self.host_lookups,
            ),
            (
                "host_cache_hits_total",
                "Requests attached to a successfully restored host prefix.",
                &self.host_hits,
            ),
            (
                "host_cache_reused_tokens_total",
                "Successfully restored tokens beyond each request's admission GPU prefix.",
                &self.host_reused_tokens,
            ),
            (
                "host_cache_row_refills_total",
                "Compacted endpoints restored by complete record replacement.",
                &self.host_row_refills,
            ),
            (
                "host_cache_reoffer_calls_total",
                "Store calls for reoffered publications.",
                &self.host_reoffer_calls,
            ),
            (
                "host_cache_reoffer_present_total",
                "Reoffered publication calls answered PRESENT.",
                &self.host_reoffer_present,
            ),
            (
                "host_cache_retry_success_total",
                "Deferred publications admitted or found present after resource progress.",
                &self.host_retry_success,
            ),
            (
                "host_cache_stored_total",
                "Published checkpoints whose copy to the host store completed.",
                &self.host_stored,
            ),
            (
                "host_cache_store_skipped_total",
                "Published checkpoints the host store did not copy: already present, in flight, or no free slabs.",
                &self.host_store_skipped,
            ),
            (
                "host_cache_store_failed_total",
                "Host store copy-outs that failed after draining their transfers.",
                &self.host_store_failed,
            ),
            (
                "host_cache_fetched_total",
                "Host store chains restored into GPU pages and rows.",
                &self.host_fetched,
            ),
            (
                "host_cache_fetch_failed_total",
                "Host store restores that failed; their requests were re-admitted without the host store.",
                &self.host_fetch_failed,
            ),
            (
                "host_cache_bytes_out_total",
                "Bytes copied from GPU checkpoints to the host store.",
                &self.host_bytes_out,
            ),
            (
                "host_cache_bytes_in_total",
                "Bytes copied from the host store into GPU pages and rows.",
                &self.host_bytes_in,
            ),
        ] {
            metric(
                &mut text,
                name,
                "counter",
                help,
                value.load(Ordering::Relaxed),
            );
        }
        metric(
            &mut text,
            "cache_misses_total",
            "counter",
            "Prefix lookups without a GPU-ready checkpoint.",
            self.cache_misses.load(Ordering::Relaxed),
        );
        text.push_str("# HELP flare_graph_launches_total Successful native CUDA graph submissions.\n# TYPE flare_graph_launches_total counter\n");
        for (kind, count) in Self::GRAPH_KIND_LABELS.into_iter().zip(&self.launches) {
            text.push_str("flare_graph_launches_total{kind=\"");
            text.push_str(kind);
            text.push_str("\"} ");
            push_u64(&mut text, count.load(Ordering::Relaxed));
            text.push('\n');
        }
        text.push_str("# HELP flare_graph_gpu_nanoseconds_total Sum of maximum rank-local CUDA durations of completed graphs by kind, including readiness waits.\n# TYPE flare_graph_gpu_nanoseconds_total counter\n");
        for (kind, nanos) in Self::GRAPH_KIND_LABELS.into_iter().zip(&self.graph_gpu_ns) {
            text.push_str("flare_graph_gpu_nanoseconds_total{kind=\"");
            text.push_str(kind);
            text.push_str("\"} ");
            push_u64(&mut text, nanos.load(Ordering::Relaxed));
            text.push('\n');
        }
        for (name, help, value) in [
            (
                "constrained_max_inflight",
                "Maximum outstanding executor frames immediately after a successful grammar-constrained graph submission; zero until the first such submission.",
                &self.constrained_max_inflight,
            ),
            (
                "active_requests",
                "Physical model slots with a live request.",
                &self.active_requests,
            ),
            (
                "active_decode_lanes",
                "Admitted request slots currently in the decode phase.",
                &self.active_decode_lanes,
            ),
            (
                "free_request_slots",
                "Request slots available for admission.",
                &self.free_slots,
            ),
            (
                "retiring_request_slots",
                "Cancelled slots waiting for GPU completion.",
                &self.retiring_slots,
            ),
            (
                "free_kv_pages",
                "KV pages reusable after completed GPU fences.",
                &self.free_pages,
            ),
            (
                "snapshot_capacity",
                "Prepared snapshot slot capacity.",
                &self.snapshot_capacity,
            ),
            (
                "free_snapshots",
                "Unowned snapshot slots; shared backing may be held by KV pages.",
                &self.free_snapshots,
            ),
            (
                "snapshot_backing_pages",
                "KV page ids excluded by owned snapshots, including pending GPU retirement.",
                &self.snapshot_backing_pages,
            ),
            (
                "cached_checkpoints",
                "GPU-ready immutable checkpoints.",
                &self.cached_checkpoints,
            ),
            (
                "cached_kv_pages",
                "Pages owned by immutable checkpoints.",
                &self.cached_pages,
            ),
            (
                "pending_requests",
                "Requests waiting inside the model scheduler, excluding its ingress channel.",
                &self.pending,
            ),
            (
                "host_cache_outbound_in_flight",
                "Host store copy-outs in progress.",
                &self.host_outbound_in_flight,
            ),
            (
                "host_cache_parked_records",
                "Complete DRAM records waiting for a disk write.",
                &self.host_parked,
            ),
            (
                "host_cache_inbound_in_flight",
                "Host store restores in progress.",
                &self.host_inbound_in_flight,
            ),
            (
                "host_cache_inbound_waiting",
                "Admitted requests waiting for a host store restore.",
                &self.host_inbound_waiting,
            ),
            (
                "host_cache_slots_in_use",
                "Allocated host checkpoint and intake slots.",
                &self.host_slots[0],
            ),
            (
                "host_cache_slots_total",
                "Host checkpoint slot capacity, including intake.",
                &self.host_slots[1],
            ),
            (
                "host_cache_intake_slots",
                "Slots reserved for automatic host checkpoint intake.",
                &self.host_slots[2],
            ),
            (
                "host_cache_memory_records",
                "Checkpoint records resident in the host store's registered memory.",
                &self.host_memory_records,
            ),
            (
                "host_cache_memory_bytes",
                "Bytes of records resident in the host store's registered memory.",
                &self.host_memory_bytes,
            ),
            (
                "host_cache_disk_records",
                "Ready indexed checkpoint records in the host store's record directory.",
                &self.host_disk_records,
            ),
            (
                "host_cache_disk_bytes",
                "Logical bytes of ready indexed checkpoint records in the host store's record directory.",
                &self.host_disk_bytes,
            ),
            (
                "host_cache_disk_reserved_records",
                "Uncommitted checkpoint records reserved against the disk cache budget.",
                &self.host_disk_reserved_records,
            ),
            (
                "host_cache_disk_reserved_bytes",
                "Disk cache budget bytes reserved for uncommitted checkpoint records.",
                &self.host_disk_reserved_bytes,
            ),
            (
                "host_cache_outbound_bytes_per_second",
                "Measured copy-out rate of the host store's most recent transfers.",
                &self.host_outbound_rate,
            ),
            (
                "host_cache_inbound_bytes_per_second",
                "Measured restore rate of the host store's most recent transfers.",
                &self.host_inbound_rate,
            ),
        ] {
            metric(
                &mut text,
                name,
                "gauge",
                help,
                value.load(Ordering::Relaxed),
            );
        }
        metric(
            &mut text,
            "queued_prefill_lanes",
            "gauge",
            "Requests waiting for or executing prefill before entering decode (admitted prefill slots plus pending queue).",
            self.active_prefill_lanes
                .load(Ordering::Relaxed)
                .saturating_add(self.pending.load(Ordering::Relaxed)),
        );
        text.push_str(
            "# HELP flare_inter_token_seconds Server-side seconds between consecutive token-emitting decode steps of a request.\n\
             # TYPE flare_inter_token_seconds histogram\n",
        );
        let mut itl_cumulative = 0u64;
        for (label, bucket) in Self::ITL_BUCKET_LABELS
            .iter()
            .zip(&self.inter_token_buckets[..Self::ITL_BUCKET_LABELS.len()])
        {
            itl_cumulative = itl_cumulative.saturating_add(bucket.load(Ordering::Relaxed));
            text.push_str("flare_inter_token_seconds_bucket{le=\"");
            text.push_str(label);
            text.push_str("\"} ");
            push_u64(&mut text, itl_cumulative);
            text.push('\n');
        }
        let itl_total = itl_cumulative.saturating_add(
            self.inter_token_buckets[Self::ITL_BUCKET_LABELS.len()].load(Ordering::Relaxed),
        );
        text.push_str("flare_inter_token_seconds_bucket{le=\"+Inf\"} ");
        push_u64(&mut text, itl_total);
        text.push_str("\nflare_inter_token_seconds_sum ");
        let _ = writeln!(
            text,
            "{}",
            self.inter_token_sum_ns.load(Ordering::Relaxed) as f64 / 1e9
        );
        text.push_str("flare_inter_token_seconds_count ");
        push_u64(&mut text, itl_total);
        text.push('\n');
        if self.host_pool_rates_present.load(Ordering::Acquire) {
            text.push_str(
                "# HELP flare_host_cache_pool_inbound_bytes_per_second Pool restore rate estimate used for source ranking.\n\
                 # TYPE flare_host_cache_pool_inbound_bytes_per_second gauge\n",
            );
            for ((_, level), value) in flare_selene::levels::POOL_LEVELS
                .iter()
                .zip(&self.host_pool_inbound_rates)
            {
                text.push_str("flare_host_cache_pool_inbound_bytes_per_second{level=\"");
                text.push_str(level);
                text.push_str("\"} ");
                push_u64(&mut text, value.load(Ordering::Relaxed));
                text.push('\n');
            }
        }
        for (name, help, value) in [
            (
                "total_kv_pages",
                "Total pages in the per-rank KV pool before checkpoint retention.",
                self.total_pages,
            ),
            (
                "kv_page_tokens",
                "Logical history tokens per KV page, including compressed storage.",
                self.page_tokens,
            ),
            (
                "decode_weight_bytes",
                "Bytes of weights one decode step reads for one request, as the core declares; zero when undeclared.",
                self.decode_weight_bytes,
            ),
            (
                "total_kv_tokens",
                "Logical token capacity of the per-rank KV pool before checkpoint retention.",
                self.total_pages.saturating_mul(self.page_tokens),
            ),
            (
                "free_kv_tokens",
                "Logical token capacity of KV pages reusable after completed GPU fences.",
                self.free_pages
                    .load(Ordering::Relaxed)
                    .saturating_mul(self.page_tokens),
            ),
            (
                "cached_kv_tokens",
                "Logical token capacity of pages owned by immutable checkpoints.",
                self.cached_pages
                    .load(Ordering::Relaxed)
                    .saturating_mul(self.page_tokens),
            ),
        ] {
            metric(&mut text, name, "gauge", help, value);
        }
        text
    }
}

pub(super) fn insert_grammar_cache_json(
    object: &mut serde_json::Map<String, serde_json::Value>,
    stats: crate::grammar::GrammarCacheStats,
) {
    object.insert(
        "grammar_cache".into(),
        serde_json::to_value(stats).expect("GrammarCacheStats must serialize to JSON"),
    );
}

pub(super) fn render_grammar_cache_metrics(
    text: &mut String,
    stats: crate::grammar::GrammarCacheStats,
) {
    let pools = [
        ("request", stats.request),
        ("text", stats.text),
        ("validation_regex", stats.validation_regex),
    ];
    for (name, kind, help, extract) in [
        (
            "grammar_cache_hits_total",
            "counter",
            "Compiled grammar cache hits served from bounded LRU storage.",
            (|p: crate::grammar::GrammarCachePoolStats| p.hits)
                as fn(crate::grammar::GrammarCachePoolStats) -> u64,
        ),
        (
            "grammar_cache_misses_total",
            "counter",
            "Grammar cache misses requiring compilation.",
            |p| p.misses,
        ),
        (
            "grammar_cache_coalesced_total",
            "counter",
            "Concurrent grammar misses coalesced onto an in-flight leader compile.",
            |p| p.coalesced,
        ),
        (
            "grammar_cache_evictions_total",
            "counter",
            "Compiled grammar cache entries evicted by count or byte budget.",
            |p| p.evictions,
        ),
        (
            "grammar_cache_entries",
            "gauge",
            "Compiled grammar templates currently resident in cache.",
            |p| p.entries as u64,
        ),
        (
            "grammar_cache_resident_bytes",
            "gauge",
            "Estimated heap bytes currently charged to resident grammar cache entries.",
            |p| p.resident_bytes as u64,
        ),
    ] {
        text.push_str("# HELP flare_");
        text.push_str(name);
        text.push(' ');
        text.push_str(help);
        text.push_str("\n# TYPE flare_");
        text.push_str(name);
        text.push(' ');
        text.push_str(kind);
        text.push('\n');
        for (pool, pool_stats) in pools {
            let value = extract(pool_stats);
            text.push_str("flare_");
            text.push_str(name);
            text.push_str("{pool=\"");
            text.push_str(pool);
            text.push_str("\"} ");
            super::logprobs::push_u64(text, value);
            text.push('\n');
        }
    }
    text.push_str(
        "# HELP flare_grammar_cache_skipped_oversize_total Grammar compiles bypassed from LRU storage because the canonical key or compiled entry exceeded cache bounds.\n\
         # TYPE flare_grammar_cache_skipped_oversize_total counter\n",
    );
    for (pool, pool_stats) in pools {
        text.push_str("flare_grammar_cache_skipped_oversize_total{pool=\"");
        text.push_str(pool);
        text.push_str("\",reason=\"key\"} ");
        super::logprobs::push_u64(text, pool_stats.skipped_oversize_key);
        text.push_str("\nflare_grammar_cache_skipped_oversize_total{pool=\"");
        text.push_str(pool);
        text.push_str("\",reason=\"value\"} ");
        super::logprobs::push_u64(text, pool_stats.skipped_oversize_value);
        text.push('\n');
    }
}

pub(super) fn metric(text: &mut String, name: &str, kind: &str, help: &str, value: u64) {
    text.push_str("# HELP flare_");
    text.push_str(name);
    text.push(' ');
    text.push_str(help);
    text.push_str("\n# TYPE flare_");
    text.push_str(name);
    text.push(' ');
    text.push_str(kind);
    text.push_str("\nflare_");
    text.push_str(name);
    text.push(' ');
    super::logprobs::push_u64(text, value);
    text.push('\n');
}

fn escape_prometheus_label(value: &str) -> std::borrow::Cow<'_, str> {
    if !value.bytes().any(|b| matches!(b, b'\\' | b'"' | b'\n')) {
        return std::borrow::Cow::Borrowed(value);
    }
    let mut escaped = String::with_capacity(value.len() + 4);
    for ch in value.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            _ => escaped.push(ch),
        }
    }
    std::borrow::Cow::Owned(escaped)
}

fn render_persistent_worker_metrics(
    text: &mut String,
    worker: &crate::execution::PersistentWorkerSnapshot,
) {
    use super::logprobs::push_u64;
    let label = escape_prometheus_label(&worker.name);
    let active = u64::from(worker.state.is_active());
    text.push_str(
        "# HELP flare_persistent_worker_active Whether the core's persistent GPU worker is actively running (1) or not (0).\n\
         # TYPE flare_persistent_worker_active gauge\n\
         flare_persistent_worker_active{worker=\"",
    );
    text.push_str(&label);
    text.push_str("\"} ");
    push_u64(text, active);
    text.push_str(
        "\n# HELP flare_persistent_worker_sm_count Streaming multiprocessors partitioned for the persistent GPU worker.\n\
         # TYPE flare_persistent_worker_sm_count gauge\n\
         flare_persistent_worker_sm_count{worker=\"",
    );
    text.push_str(&label);
    text.push_str("\"} ");
    push_u64(text, u64::from(worker.worker_sm_count));
    text.push('\n');
    if !worker.counters.is_empty() {
        text.push_str(
            "# HELP flare_persistent_worker_counter Raw 64-bit counter values reported by the persistent worker in mapped-host memory.\n\
             # TYPE flare_persistent_worker_counter gauge\n",
        );
        for (index, &value) in worker.counters.iter().enumerate() {
            text.push_str("flare_persistent_worker_counter{worker=\"");
            text.push_str(&label);
            text.push_str("\",index=\"");
            push_u64(text, index as u64);
            text.push_str("\"} ");
            push_u64(text, value);
            text.push('\n');
        }
    }
}

#[cfg(feature = "runtime-core")]
fn render_async_transfer_metrics(
    text: &mut String,
    channels: &[std::sync::Arc<crate::async_transfer::AsyncTransferRuntime>],
) {
    let snapshots: Vec<_> = channels.iter().map(|c| c.snapshot()).collect();
    render_async_transfer_snapshots(text, &snapshots);
}

#[cfg(feature = "runtime-core")]
fn render_async_transfer_snapshots(
    text: &mut String,
    snapshots: &[crate::async_transfer::AsyncTransferSnapshot],
) {
    use super::logprobs::push_u64;
    text.push_str(
        "# HELP flare_async_transfer_device_pool_bytes Mapped device pool capacity in bytes.\n\
         # TYPE flare_async_transfer_device_pool_bytes gauge\n\
         # HELP flare_async_transfer_host_pool_bytes Mapped pinned host pool capacity in bytes.\n\
         # TYPE flare_async_transfer_host_pool_bytes gauge\n\
         # HELP flare_async_transfer_submitted_cmds_total Validated commands enqueued on the channel.\n\
         # TYPE flare_async_transfer_submitted_cmds_total counter\n\
         # HELP flare_async_transfer_completed_cmds_total Completed commands on the channel.\n\
         # TYPE flare_async_transfer_completed_cmds_total counter\n\
         # HELP flare_async_transfer_canceled_cmds_total Canceled commands on the channel.\n\
         # TYPE flare_async_transfer_canceled_cmds_total counter\n\
         # HELP flare_async_transfer_rejected_cmds_total Rejected commands on the channel.\n\
         # TYPE flare_async_transfer_rejected_cmds_total counter\n\
         # HELP flare_async_transfer_bytes_disk_to_host_total Total direct-IO bytes read from storage into host pool.\n\
         # TYPE flare_async_transfer_bytes_disk_to_host_total counter\n\
         # HELP flare_async_transfer_bytes_host_to_dev_total Total Copy Engine bytes copied from host pool into device pool.\n\
         # TYPE flare_async_transfer_bytes_host_to_dev_total counter\n\
         # HELP flare_async_transfer_bytes_disk_to_dev_total Total fused direct-IO plus Copy Engine bytes transferred to device pool.\n\
         # TYPE flare_async_transfer_bytes_disk_to_dev_total counter\n\
         # HELP flare_async_transfer_last_error Most recent non-zero async transfer error code (0 when error-free).\n\
         # TYPE flare_async_transfer_last_error gauge\n",
    );
    for s in snapshots {
        let rank = s.rank as u64;
        let label = escape_prometheus_label(&s.name);
        for (name, value) in [
            ("device_pool_bytes", s.device_pool_bytes),
            ("host_pool_bytes", s.host_pool_bytes),
            ("submitted_cmds_total", s.submitted_cmds),
            ("completed_cmds_total", s.completed_cmds),
            ("canceled_cmds_total", s.canceled_cmds),
            ("rejected_cmds_total", s.rejected_cmds),
            ("bytes_disk_to_host_total", s.bytes_disk_to_host),
            ("bytes_host_to_dev_total", s.bytes_host_to_dev),
            ("bytes_disk_to_dev_total", s.bytes_disk_to_dev),
            ("last_error", u64::from(s.last_error)),
        ] {
            text.push_str("flare_async_transfer_");
            text.push_str(name);
            text.push_str("{channel=\"");
            text.push_str(&label);
            text.push_str("\",rank=\"");
            push_u64(text, rank);
            text.push_str("\"} ");
            push_u64(text, value);
            text.push('\n');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "runtime-core")]
    #[test]
    fn async_transfer_metrics_label_true_rank_ids_not_flat_vector_indices() {
        use crate::async_transfer::{AsyncTransferSnapshot, ChannelState};

        let make = |name: &str, rank: usize, submitted: u64| AsyncTransferSnapshot {
            name: name.into(),
            rank,
            state: ChannelState::Running,
            device_pool_bytes: 1024,
            host_pool_bytes: 2048,
            extent_count: 4,
            submitted_cmds: submitted,
            completed_cmds: submitted,
            canceled_cmds: 0,
            rejected_cmds: 0,
            bytes_disk_to_host: 0,
            bytes_host_to_dev: 0,
            bytes_disk_to_dev: 0,
            last_error: 0,
        };
        let snapshots = vec![
            make("experts_a", 0, 11),
            make("experts_b", 0, 22),
            make("experts_a", 3, 33),
        ];
        let mut text = String::new();
        render_async_transfer_snapshots(&mut text, &snapshots);
        assert!(text.contains(
            "flare_async_transfer_submitted_cmds_total{channel=\"experts_a\",rank=\"0\"} 11\n"
        ));
        assert!(text.contains(
            "flare_async_transfer_submitted_cmds_total{channel=\"experts_b\",rank=\"0\"} 22\n"
        ));
        assert!(text.contains(
            "flare_async_transfer_submitted_cmds_total{channel=\"experts_a\",rank=\"3\"} 33\n"
        ));
        assert!(!text.contains("rank=\"1\""));
        assert!(!text.contains("rank=\"2\""));
    }

    #[test]
    fn checkpoint_metrics_report_capture_roles_rejection_reasons_work_and_reservations() {
        let metrics = Metrics::new(0, 0, 0, 16);
        metrics.scheduler(SchedulerStats {
            checkpoint_anchor_captures: 2,
            checkpoint_message_captures: 3,
            checkpoint_endpoint_captures: 4,
            checkpoint_skip_unknown_cost: 5,
            checkpoint_skip_work_budget: 6,
            checkpoint_skip_storage: 7,
            checkpoint_extra_work_ns: 800,
            checkpoint_anchor_guards: 1,
            ..Default::default()
        });
        metrics.copyout_headroom_deferrals.fetch_add(9, Ordering::Relaxed);
        let text = metrics.render();
        for expected in [
            "flare_checkpoint_captures_total{role=\"anchor\"} 2\n",
            "flare_checkpoint_captures_total{role=\"message\"} 3\n",
            "flare_checkpoint_captures_total{role=\"endpoint\"} 4\n",
            "flare_checkpoint_skips_total{reason=\"unknown_cost\"} 5\n",
            "flare_checkpoint_skips_total{reason=\"work_budget\"} 6\n",
            "flare_checkpoint_skips_total{reason=\"storage\"} 7\n",
            "flare_checkpoint_extra_work_nanoseconds_total 800\n",
            "flare_checkpoint_anchor_reservations 1\n",
            "flare_host_cache_copyout_headroom_deferrals_total 9\n",
        ] {
            assert!(text.contains(expected), "missing {expected}");
        }
    }

    #[test]
    fn host_outcomes_and_capacity_have_bounded_labels_and_cost_histograms() {
        use flare_selene::{StoreOutcome, StoreReason};
        use crate::offload::LookupOutcome;
        let metrics = Metrics::new(0, 0, 0, 16);
        for outcome in [
            LookupOutcome::NoMatch,
            LookupOutcome::CostRejected,
            LookupOutcome::CapacityRejected,
            LookupOutcome::EnqueueRejected,
            LookupOutcome::Admitted,
        ] {
            metrics.host_lookup_outcome(outcome);
        }
        for outcome in [
            StoreOutcome::Present,
            StoreOutcome::Retry(StoreReason::Inflight),
            StoreOutcome::Retry(StoreReason::Slabs),
            StoreOutcome::Retry(StoreReason::Queue),
            StoreOutcome::Retry(StoreReason::Budget),
            StoreOutcome::Oversize,
        ] {
            metrics.host_store_outcome(outcome);
        }
        metrics.host_lookup_cost(1024, 0.001, 1.0);
        metrics.scheduler(SchedulerStats {
            snapshot_capacity: 256,
            ..Default::default()
        });
        let text = metrics.render();
        assert!(text.contains("flare_snapshot_capacity 256\n"));
        assert!(text.contains("flare_host_cache_missing_tokens_sum 1024\n"));
        assert!(text.contains("flare_host_cache_estimated_transfer_ns_sum 1000000\n"));
        assert!(text.contains("flare_host_cache_estimated_prefill_ns_sum 1000000000\n"));
        assert_eq!(
            metrics
                .host_lookup_outcomes
                .iter()
                .map(|c| c.load(Ordering::Relaxed))
                .sum::<u64>(),
            5
        );
        assert_eq!(
            metrics
                .host_store_reasons
                .iter()
                .map(|c| c.load(Ordering::Relaxed))
                .sum::<u64>(),
            6
        );
    }

    #[test]
    fn readiness_metrics_retain_raw_gpu_time_and_count_only_measured_waits() {
        let metrics = Metrics::new(0, 0, 0, 16);
        let mut timing = crate::execution::ExecutionTiming::default();
        timing.gpu_ns[0] = Some(10_000);
        timing.gpu_ns[1] = Some(9_000);
        metrics.replay_completed(0, timing, 0);
        let bytes = [1000u64, 3000, 3100].into_iter().flat_map(u64::to_ne_bytes).collect::<Vec<_>>();
        timing.readiness = Some(crate::execution::ReadinessIntervals::decode(&bytes).unwrap());
        metrics.replay_completed(0, timing, 0);
        let snapshot = metrics.snapshot(false);
        assert_eq!(snapshot.replay_gpu_ns, 20_000);
        assert_eq!(snapshot.replay_readiness_wait_ns, 2_000);
        assert_eq!(snapshot.replay_readiness_samples, 1);
        let text = metrics.render();
        assert!(text.contains("flare_replay_gpu_nanoseconds_total 20000\n"));
        assert!(text.contains("flare_replay_readiness_wait_nanoseconds_total 2000\n"));
        assert!(text.contains("flare_replay_readiness_samples_total 1\n"));
    }

    #[test]
    fn graph_gpu_nanoseconds_by_kind_sum_to_replay_gpu_total() {
        let metrics = Metrics::new(0, 0, 0, 16);
        let timing = |ns: u64| {
            let mut t = crate::execution::ExecutionTiming::default();
            t.gpu_ns[0] = Some(ns);
            t
        };
        metrics.replay_completed_for_kind(GraphKind::Prefill, 0, timing(1_000), 128);
        metrics.replay_completed_for_kind(GraphKind::TerminalPrefill, 0, timing(2_500), 64);
        metrics.replay_completed_for_kind(GraphKind::Snapshot, 0, timing(400), 0);
        metrics.replay_completed_for_kind(GraphKind::Restore, 0, timing(600), 0);
        metrics.replay_completed_for_kind(GraphKind::Resume, 0, timing(300), 0);
        metrics.replay_completed_for_kind(GraphKind::Speculative, 0, timing(5_200), 0);

        let text = metrics.render();
        assert!(text.contains("flare_replay_gpu_nanoseconds_total 10000\n"));
        for line in [
            "flare_graph_gpu_nanoseconds_total{kind=\"init\"} 0",
            "flare_graph_gpu_nanoseconds_total{kind=\"restore\"} 600",
            "flare_graph_gpu_nanoseconds_total{kind=\"resume\"} 300",
            "flare_graph_gpu_nanoseconds_total{kind=\"prefill\"} 3500",
            "flare_graph_gpu_nanoseconds_total{kind=\"decode\"} 0",
            "flare_graph_gpu_nanoseconds_total{kind=\"vision\"} 0",
            "flare_graph_gpu_nanoseconds_total{kind=\"snapshot\"} 400",
            "flare_graph_gpu_nanoseconds_total{kind=\"speculative\"} 5200",
            "flare_graph_gpu_nanoseconds_total{kind=\"mixed\"} 0",
        ] {
            assert!(text.lines().any(|value| value == line), "missing {line}");
        }
    }

    #[test]
    fn scheduler_host_gauges_reset_after_inbound_requests_finish() {
        let metrics = Metrics::new(0, 0, 0, 16);
        let mut stats = SchedulerStats::default();
        metrics.scheduler(stats);
        assert_eq!(metrics.host_inbound_waiting.load(Ordering::Relaxed), 0);
        stats.host_lookups = 1;
        stats.host_hits = 1;
        stats.host_reused_tokens = 64;
        stats.inbound_waiting = 1;
        metrics.scheduler(stats);
        assert_eq!(metrics.host_inbound_waiting.load(Ordering::Relaxed), 1);
        stats.inbound_waiting = 0;
        metrics.scheduler(stats);
        assert_eq!(metrics.host_inbound_waiting.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.host_lookups.load(Ordering::Relaxed), 1);
        assert_eq!(metrics.host_hits.load(Ordering::Relaxed), 1);
        assert_eq!(metrics.host_reused_tokens.load(Ordering::Relaxed), 64);
    }

    #[test]
    fn speculative_metrics_preserve_depth_and_clipped_progress() {
        let metrics = Metrics::new(0, 0, 0, 16);
        let mut records = vec![CompletionRecord::default(); 4];
        records[2] = CompletionRecord {
            status: 2,
            vector: Some(crate::execution::TokenVector {
                verification_width: 8,
                emitted_count: 2,
                offered_drafts: 7,
                accepted_drafts: 2,
                copy_offered_mask: 0,
                ..Default::default()
            }),
            ..Default::default()
        };
        metrics.speculative_completed(1, 8, 7, 1000, &records);
        for learned in [false, true] {
            let snapshot = metrics.snapshot(learned);
            assert_eq!(snapshot.verify_steps, 1);
        }
        let text = metrics.render();
        for line in [
            "flare_speculative_rounds_total{batch=\"1\",width=\"8\"} 1",
            "flare_speculative_gpu_nanoseconds_total{batch=\"1\",width=\"8\"} 1000",
            "flare_speculative_emitted_tokens_total{batch=\"1\",width=\"8\"} 2",
            "flare_speculative_offered_drafts_total{batch=\"1\",width=\"8\"} 7",
            "flare_speculative_drafts_total{depth=\"1\",source=\"mtp\",outcome=\"accepted\"} 1",
            "flare_speculative_drafts_total{depth=\"2\",source=\"mtp\",outcome=\"accepted\"} 1",
            "flare_speculative_drafts_total{depth=\"3\",source=\"mtp\",outcome=\"offered\"} 1",
            "flare_speculative_drafts_total{depth=\"3\",source=\"mtp\",outcome=\"accepted\"} 0",
        ] {
            assert!(text.lines().any(|value| value == line), "{line}");
        }
        assert!(!text.contains("source=\"copy\""));
    }

    #[test]
    fn complete_round_metrics_count_actual_draft_depth_once() {
        let metrics = Metrics::new(0, 0, 0, 16);
        metrics.speculative_completed(2, 8, 5, 300, &[]);
        metrics.speculative_completed(2, 1, 0, 100, &[]);
        let snapshot = metrics.snapshot(true);
        assert_eq!(snapshot.draft_steps, 5);
        assert_eq!(snapshot.verify_steps, 2);
        let text = metrics.render();
        assert!(text.contains("flare_speculative_gpu_nanoseconds_total{batch=\"2\",width=\"8\"} 300"));
    }

    #[test]
    fn snapshot_json_round_trips_beside_the_prometheus_counters() {
        let metrics = Metrics::new(100, 128, 0, 16);
        metrics.progress(40, 3, 2, 1, 5, 2);
        metrics.scheduler(SchedulerStats {
            active_requests: 2,
            free_pages: 10,
            cached_pages: 3,
            ..SchedulerStats::default()
        });
        let snapshot = metrics.snapshot(true);
        let json = snapshot.json(true);
        assert_eq!(json["generated_tokens"], 3);
        assert_eq!(json["verification_drafts"], 5);
        assert_eq!(json["verification_rounds"], 2);
        assert_eq!(json["free_pages"], 10);
        assert_eq!(json["learned_drafter"], true);
        assert_eq!(serde_json::from_value::<Snapshot>(json).unwrap(), snapshot);
        assert_eq!(
            serde_json::from_str::<Snapshot>(r#"{"generated_tokens":5}"#).unwrap(),
            Snapshot {
                generated_tokens: 5,
                ..Snapshot::default()
            }
        );
        let text = metrics.render();
        for line in [
            "flare_generated_tokens_total 3",
            "flare_verification_draft_tokens_total 5",
            "flare_verification_request_rounds_total 2",
            "flare_prefill_tokens_total 40",
            "flare_active_requests 2",
            "flare_free_kv_pages 10",
            "flare_total_kv_pages 100",
        ] {
            assert!(text.lines().any(|value| value == line), "{line}");
        }
    }

    #[test]
    fn metrics_format_follows_query_then_ranked_accept_then_prometheus() {
        for (query, accept, format) in [
            (None, None, Format::Prometheus),
            (None, Some("*/*"), Format::Prometheus),
            (None, Some("application/json"), Format::Json),
            (
                None,
                Some("application/json, text/plain, */*"),
                Format::Json,
            ),
            (
                None,
                Some("text/plain, application/json"),
                Format::Prometheus,
            ),
            (
                None,
                Some("text/plain;q=0.5, Application/JSON; Q=0.9"),
                Format::Json,
            ),
            (None, Some("application/json;q=0"), Format::Prometheus),
            (
                None,
                Some(
                    "application/openmetrics-text;version=1.0.0;q=0.5,text/plain;version=0.0.4;q=0.3,*/*;q=0.2",
                ),
                Format::Prometheus,
            ),
            (Some("format=json"), Some("text/plain"), Format::Json),
            (
                Some("x=1&format=prometheus"),
                Some("application/json"),
                Format::Prometheus,
            ),
        ] {
            assert_eq!(
                Format::negotiate(query, accept),
                Ok(format),
                "{query:?} {accept:?}"
            );
        }
        assert!(Format::negotiate(Some("format=yaml"), None).is_err());
    }

    #[test]
    fn counters_expose_fixed_names_without_request_payloads() {
        let metrics = Metrics::new(100, 128, 0, 16);
        metrics.scheduler(SchedulerStats {
            cache_lookups: 5,
            cache_hits: 2,
            reused_tokens: 192,
            free_pages: 10,
            cached_pages: 3,
            host_lookups: 4,
            host_hits: 1,
            host_reused_tokens: 640,
            inbound_waiting: 1,
            ..SchedulerStats::default()
        });
        metrics.launched(GraphKind::Restore);
        metrics.launched(GraphKind::Decode);
        metrics.launched(GraphKind::Decode);
        metrics.store(StoreStats {
            bytes_out: 1 << 20,
            memory_records: 3,
            parked_records: 2,
            slots_used: 3,
            slots_total: 8,
            intake_slots: 2,
            expired: [7, 9],
            rows_thinned: [5, 6],
            packed_records: [7, 8],
            per_rank_records: [9, 10],
            abandoned_stores: 11,
            held: [3, 4],
            dropped: [1, 2, 3, 4, 5, 6, 7, 8],
            refusal_drops: [1, 2, 3, 4, 5],
            root_records: [[1, 2], [3, 4]],
            deeper_link_records: [5, 6],
            deeper_link_pages: [50, 60],
            root_pages: [[10, 20], [30, 40]],
            retirement_paths: 2,
            retirement_ns: 1_250_000_000,
            retirement_latency_buckets: [0, 0, 0, 1, 2, 2, 2, 2],
            disk_records: 4,
            disk_bytes: 4096,
            disk_reserved_records: 2,
            disk_reserved_bytes: 2048,
            outbound_rate: 2.5e9,
            ..StoreStats::default()
        });
        let text = metrics.render();
        for (name, value) in [
            ("total_kv_pages", 100),
            ("kv_page_tokens", 128),
            ("total_kv_tokens", 12800),
            ("free_kv_pages", 10),
            ("free_kv_tokens", 1280),
            ("cached_kv_pages", 3),
            ("cached_kv_tokens", 384),
            ("host_cache_slots_in_use", 3),
            ("host_cache_slots_total", 8),
            ("host_cache_intake_slots", 2),
            ("host_cache_disk_records", 4),
            ("host_cache_disk_bytes", 4096),
            ("host_cache_disk_reserved_records", 2),
            ("host_cache_disk_reserved_bytes", 2048),
        ] {
            assert!(text.contains(&format!("# TYPE flare_{name} gauge\n")));
            assert!(text.contains(&format!("\nflare_{name} {value}\n")));
        }
        assert!(
            !text.contains("flare_host_cache_pool_inbound_bytes_per_second"),
            "non-pooled store must omit pool inbound rate gauges"
        );
        assert!(text.contains("flare_host_cache_lookups_total 4\n"));
        assert!(text.contains("flare_host_cache_hits_total 1\n"));
        assert!(text.contains("flare_host_cache_reused_tokens_total 640\n"));
        assert!(text.contains("flare_host_cache_inbound_waiting 1\n"));
        assert!(text.contains("flare_host_cache_bytes_out_total 1048576\n"));
        assert!(text.contains("flare_host_cache_memory_records 3\n"));
        assert!(text.contains("flare_host_cache_expired_total{tier=\"dram\"} 7\n"));
        assert!(text.contains("flare_host_cache_expired_total{tier=\"nvme\"} 9\n"));
        assert!(text.contains("flare_host_cache_packed_records_total{tier=\"dram\"} 7\n"));
        assert!(text.contains("flare_host_cache_packed_records_total{tier=\"nvme\"} 8\n"));
        assert!(text.contains("flare_host_cache_per_rank_records_total{tier=\"dram\"} 9\n"));
        assert!(text.contains("flare_host_cache_per_rank_records_total{tier=\"nvme\"} 10\n"));
        assert!(text.contains("flare_host_cache_abandoned_stores_total 11\n"));
        for (tier, name) in ["dram", "pool"].into_iter().enumerate() {
            for (metric, value) in [
                ("deeper_link_records", 5 + tier),
                ("deeper_link_pages", (5 + tier) * 10),
            ] {
                assert!(text.contains(&format!(
                    "flare_host_cache_{metric}_total{{tier=\"{name}\"}} {value}\n"
                )));
            }
            for (reason, label) in ["first", "no_held_ancestor"].into_iter().enumerate() {
                let records = (tier * flare_selene::RootReason::COUNT + reason + 1) as u64;
                assert!(text.contains(&format!(
                    "flare_host_cache_root_records_total{{tier=\"{name}\",reason=\"{label}\"}} {records}\n"
                )));
                assert!(text.contains(&format!(
                    "flare_host_cache_root_pages_total{{tier=\"{name}\",reason=\"{label}\"}} {}\n",
                    records * 10
                )));
            }
        }
        assert!(text.contains("flare_host_cache_rows_thinned_total{tier=\"dram\"} 5\n"));
        assert!(text.contains("flare_host_cache_rows_thinned_total{tier=\"nvme\"} 6\n"));
        for reason in [
            "inflight", "slabs", "queue", "budget", "oversize", "io_error",
        ] {
            assert!(text.contains(&format!(
                "flare_host_cache_retry_abandoned_total{{reason=\"{reason}\"}} 0\n"
            )));
        }
        assert!(text.contains("# TYPE flare_host_cache_retirement_seconds histogram\n"));
        assert!(text.contains("flare_host_cache_retirement_seconds_bucket{le=\"0.5\"} 1\n"));
        assert!(text.contains("flare_host_cache_retirement_seconds_bucket{le=\"+Inf\"} 2\n"));
        assert!(text.contains("flare_host_cache_retirement_seconds_count 2\n"));
        assert!(text.contains("flare_host_cache_retirement_seconds_sum 1.25\n"));
        assert!(text.contains("flare_host_cache_retirement_paths_total 2\n"));
        assert!(text.contains("flare_host_cache_retirement_nanoseconds_total 1250000000\n"));
        assert!(!text.contains("flare_host_cache_replay_tokens_total"));
        assert!(text.contains("# TYPE flare_host_cache_parked_records gauge\n"));
        assert!(text.contains("flare_host_cache_parked_records 2\n"));
        for (i, reason) in ["invalid", "unlinked", "oversize", "budget", "inflight"].iter().enumerate() {
            assert!(text.contains(&format!("flare_host_cache_pool_refusal_drops_total{{reason=\"{reason}\"}} {}\n", i + 1)));
        }
        for (i, tier) in ["dram", "nvme"].into_iter().enumerate() {
            assert!(text.contains(&format!(
                "flare_host_cache_held_total{{tier=\"{tier}\"}} {}\n",
                i + 3
            )));
            for (reason, value) in [
                ("end_of_chain", i * 3 + 1),
                ("oversize", i * 3 + 2),
                ("io_error", i * 3 + 3),
                ("pool_refused", 7 + i),
            ]
            {
                assert!(text.contains(&format!(
                    "flare_host_cache_dropped_total{{tier=\"{tier}\",reason=\"{reason}\"}} {}\n",
                    value
                )));
            }
        }
        assert!(text.contains("flare_host_cache_outbound_bytes_per_second 2500000000\n"));
        assert!(text.contains("flare_cache_misses_total 3\n"));
        assert!(text.contains("flare_cache_reused_tokens_total 192\n"));
        assert!(text.contains("flare_graph_launches_total{kind=\"restore\"} 1\n"));
        assert!(!text.contains("mode=\"greedy\""));
        assert!(
            text.contains(
                "flare_sampling_graph_launches_total{kind=\"decode\",mode=\"general\"} 2\n"
            )
        );
        assert_eq!(
            text.lines()
                .filter(|line| line.starts_with("flare_graph_launches_total{"))
                .count(),
            9
        );
    }
    #[test]
    fn persistent_worker_prometheus_metrics_render_only_when_present() {
        use crate::execution::{PersistentWorkerReader, PersistentWorkerSnapshot, WorkerState};
        use std::sync::{Arc, Mutex};

        let mut metrics = Metrics::new(0, 0, 0, 16);
        let without_worker = metrics.render();
        assert!(!without_worker.contains("flare_persistent_worker_"));

        let state = Arc::new(Mutex::new(PersistentWorkerSnapshot {
            name: "sm103_expert_mover".into(),
            worker_sm_count: 8,
            state: WorkerState::Running,
            counters: vec![12, 4096, 1, 3, (2u64 << 32) | 19, 95, 5, 16],
        }));
        let state_ref = Arc::clone(&state);
        metrics.persistent_worker = Some(PersistentWorkerReader::new(Arc::new(move || {
            state_ref.lock().unwrap().clone()
        })));

        let text = metrics.render();
        for expected in [
            "# TYPE flare_persistent_worker_active gauge\n",
            "flare_persistent_worker_active{worker=\"sm103_expert_mover\"} 1\n",
            "# TYPE flare_persistent_worker_sm_count gauge\n",
            "flare_persistent_worker_sm_count{worker=\"sm103_expert_mover\"} 8\n",
            "# TYPE flare_persistent_worker_counter gauge\n",
            "flare_persistent_worker_counter{worker=\"sm103_expert_mover\",index=\"0\"} 12\n",
            "flare_persistent_worker_counter{worker=\"sm103_expert_mover\",index=\"1\"} 4096\n",
            "flare_persistent_worker_counter{worker=\"sm103_expert_mover\",index=\"7\"} 16\n",
        ] {
            assert!(text.contains(expected), "missing {expected}");
        }

        // Transitioning to Draining/Stopped flips active gauge to 0 and preserves label escaping.
        {
            let mut snap = state.lock().unwrap();
            snap.state = WorkerState::Stopped;
            snap.name = "custom\"worker".into();
            snap.counters.clear();
        }
        let stopped = metrics.render();
        assert!(stopped.contains("flare_persistent_worker_active{worker=\"custom\\\"worker\"} 0\n"));
        assert!(stopped.contains("flare_persistent_worker_sm_count{worker=\"custom\\\"worker\"} 8\n"));
        assert!(!stopped.contains("flare_persistent_worker_counter{"));
    }

    #[test]
    fn pool_inbound_rates_render_only_when_present() {
        let metrics = Metrics::new(10, 64, 0, 8);
        metrics.store(StoreStats {
            inbound_rate: 1.5e9,
            pool_inbound_rates: None,
            ..StoreStats::default()
        });
        let unpooled = metrics.render();
        assert!(unpooled.contains("flare_host_cache_inbound_bytes_per_second 1500000000\n"));
        assert!(!unpooled.contains("flare_host_cache_pool_inbound_bytes_per_second"));

        metrics.store(StoreStats {
            inbound_rate: 1.5e9,
            pool_inbound_rates: Some([2.0e10, 1.8e10, 3.0e9, 4.0e8]),
            ..StoreStats::default()
        });
        let pooled = metrics.render();
        for expected in [
            "# HELP flare_host_cache_pool_inbound_bytes_per_second Pool restore rate estimate used for source ranking.\n",
            "# TYPE flare_host_cache_pool_inbound_bytes_per_second gauge\n",
            "flare_host_cache_pool_inbound_bytes_per_second{level=\"neighbour_gpu\"} 20000000000\n",
            "flare_host_cache_pool_inbound_bytes_per_second{level=\"host_dram\"} 18000000000\n",
            "flare_host_cache_pool_inbound_bytes_per_second{level=\"host_nvme\"} 3000000000\n",
            "flare_host_cache_pool_inbound_bytes_per_second{level=\"remote_nvme\"} 400000000\n",
            "flare_host_cache_inbound_bytes_per_second 1500000000\n",
        ] {
            assert!(pooled.contains(expected), "missing {expected}");
        }
    }

    #[test]
    fn spill_skipped_unprofitable_metrics_and_store_reason_render() {
        let metrics = Metrics::new(10, 64, 0, 8);
        metrics.host_store_outcome(flare_selene::StoreOutcome::Unprofitable);
        metrics.store(StoreStats {
            spill_skipped_unprofitable: [3, 5],
            spill_skipped_unprofitable_bytes: [1024, 4096],
            ..StoreStats::default()
        });
        let text = metrics.render();
        for expected in [
            "# TYPE flare_host_cache_spill_skipped_unprofitable_total counter\n",
            "# TYPE flare_host_cache_spill_skipped_unprofitable_bytes_total counter\n",
            "flare_host_cache_spill_skipped_unprofitable_total{tier=\"nvme\"} 3\n",
            "flare_host_cache_spill_skipped_unprofitable_total{tier=\"pool\"} 5\n",
            "flare_host_cache_spill_skipped_unprofitable_bytes_total{tier=\"nvme\"} 1024\n",
            "flare_host_cache_spill_skipped_unprofitable_bytes_total{tier=\"pool\"} 4096\n",
            "flare_host_cache_store_reasons_total{reason=\"unprofitable\"} 1\n",
        ] {
            assert!(text.contains(expected), "missing {expected}");
        }
    }

    #[test]
    fn lane_phase_gauges_and_inter_token_histogram_render() {
        let metrics = Metrics::new(100, 128, 0, 16);
        // Boot state: zero lanes and zero ITL samples, all histogram buckets rendered.
        let empty = metrics.render();
        for expected in [
            "# TYPE flare_active_decode_lanes gauge\nflare_active_decode_lanes 0\n",
            "# TYPE flare_queued_prefill_lanes gauge\nflare_queued_prefill_lanes 0\n",
            "# TYPE flare_inter_token_seconds histogram\n",
            "flare_inter_token_seconds_bucket{le=\"0.002\"} 0\n",
            "flare_inter_token_seconds_bucket{le=\"2.56\"} 0\n",
            "flare_inter_token_seconds_bucket{le=\"+Inf\"} 0\n",
            "flare_inter_token_seconds_sum 0\n",
            "flare_inter_token_seconds_count 0\n",
        ] {
            assert!(empty.contains(expected), "missing boot line {expected}");
        }

        metrics.scheduler(SchedulerStats {
            active_requests: 10,
            active_decode_lanes: 6,
            active_prefill_lanes: 4,
            ..SchedulerStats::default()
        });
        metrics.pending.store(9, Ordering::Relaxed);
        // Exact boundary (2ms), mid-bucket (55ms -> le=0.08), exact upper finite (2.56s), overflow (3.5s).
        metrics.record_inter_token_ns(2_000_000);
        metrics.record_inter_token_ns(55_000_000);
        metrics.record_inter_token_ns(2_560_000_000);
        metrics.record_inter_token_ns(3_500_000_000);

        let snap = metrics.snapshot(false);
        assert_eq!(snap.active, 10);
        assert_eq!(snap.active_decode_lanes, 6);
        assert_eq!(snap.queued_prefill_lanes, 13);
        assert_eq!(snap.pending, 9);
        let json = snap.json(false);
        assert_eq!(json["active_decode_lanes"], 6);
        assert_eq!(json["queued_prefill_lanes"], 13);
        assert_eq!(serde_json::from_value::<Snapshot>(json).unwrap(), snap);

        let text = metrics.render();
        for expected in [
            "flare_active_requests 10\n",
            "flare_active_decode_lanes 6\n",
            "flare_queued_prefill_lanes 13\n",
            "flare_inter_token_seconds_bucket{le=\"0.002\"} 1\n",
            "flare_inter_token_seconds_bucket{le=\"0.005\"} 1\n",
            "flare_inter_token_seconds_bucket{le=\"0.04\"} 1\n",
            "flare_inter_token_seconds_bucket{le=\"0.08\"} 2\n",
            "flare_inter_token_seconds_bucket{le=\"1.28\"} 2\n",
            "flare_inter_token_seconds_bucket{le=\"2.56\"} 3\n",
            "flare_inter_token_seconds_bucket{le=\"+Inf\"} 4\n",
            "flare_inter_token_seconds_sum 6.117\n",
            "flare_inter_token_seconds_count 4\n",
        ] {
            assert!(text.contains(expected), "missing rendered line {expected}\n{text}");
        }
    }

    #[test]
    fn host_dram_snapshot_restores_survive_store_overwrites_monotonically() {
        let metrics = Metrics::new(64, 64, 0, 8);
        metrics.record_host_dram_restores(7);
        assert!(
            metrics
                .render()
                .contains("flare_host_cache_restores_total{tier=\"dram\"} 7\n")
        );

        let mut stats = flare_selene::StoreStats::default();
        stats.restores_by_tier = [2, 3, 1];
        metrics.store(stats);
        let text = metrics.render();
        assert!(text.contains("flare_host_cache_restores_total{tier=\"gpu\"} 2\n"));
        assert!(text.contains("flare_host_cache_restores_total{tier=\"dram\"} 10\n"));
        assert!(text.contains("flare_host_cache_restores_total{tier=\"nvme\"} 1\n"));

        // Even if store resets to zero, overflow counter stays monotonic.
        metrics.store(flare_selene::StoreStats::default());
        metrics.record_host_dram_restores(5);
        assert!(
            metrics
                .render()
                .contains("flare_host_cache_restores_total{tier=\"dram\"} 12\n")
        );
    }

    #[test]
    fn grammar_cache_metrics_render_all_pools_and_oversize_reasons() {
        use crate::grammar::{GrammarCachePoolStats, GrammarCacheStats};
        let stats = GrammarCacheStats {
            request: GrammarCachePoolStats {
                hits: 100,
                misses: 5,
                coalesced: 12,
                evictions: 1,
                skipped_oversize_key: 2,
                skipped_oversize_value: 3,
                entries: 4,
                resident_bytes: 600_000,
            },
            text: GrammarCachePoolStats {
                hits: 250,
                misses: 11,
                coalesced: 30,
                evictions: 0,
                skipped_oversize_key: 0,
                skipped_oversize_value: 1,
                entries: 11,
                resident_bytes: 1_335_743,
            },
            validation_regex: GrammarCachePoolStats {
                hits: 40,
                misses: 3,
                coalesced: 0,
                evictions: 0,
                skipped_oversize_key: 1,
                skipped_oversize_value: 0,
                entries: 2,
                resident_bytes: 40_960,
            },
        };
        let mut text = String::new();
        render_grammar_cache_metrics(&mut text, stats);
        for expected in [
            "# TYPE flare_grammar_cache_hits_total counter\n",
            "flare_grammar_cache_hits_total{pool=\"request\"} 100\n",
            "flare_grammar_cache_hits_total{pool=\"text\"} 250\n",
            "flare_grammar_cache_hits_total{pool=\"validation_regex\"} 40\n",
            "flare_grammar_cache_misses_total{pool=\"request\"} 5\n",
            "flare_grammar_cache_coalesced_total{pool=\"text\"} 30\n",
            "flare_grammar_cache_evictions_total{pool=\"request\"} 1\n",
            "flare_grammar_cache_entries{pool=\"text\"} 11\n",
            "flare_grammar_cache_resident_bytes{pool=\"text\"} 1335743\n",
            "# TYPE flare_grammar_cache_skipped_oversize_total counter\n",
            "flare_grammar_cache_skipped_oversize_total{pool=\"request\",reason=\"key\"} 2\n",
            "flare_grammar_cache_skipped_oversize_total{pool=\"request\",reason=\"value\"} 3\n",
            "flare_grammar_cache_skipped_oversize_total{pool=\"text\",reason=\"key\"} 0\n",
            "flare_grammar_cache_skipped_oversize_total{pool=\"text\",reason=\"value\"} 1\n",
            "flare_grammar_cache_skipped_oversize_total{pool=\"validation_regex\",reason=\"key\"} 1\n",
            "flare_grammar_cache_skipped_oversize_total{pool=\"validation_regex\",reason=\"value\"} 0\n",
        ] {
            assert!(text.contains(expected), "missing {expected}\n{text}");
        }
    }

    #[test]
    fn batched_speculative_completed_and_o1_verify_steps_match_reference() {
        fn ref_speculative_completed(
            m: &Metrics,
            batch: usize,
            width: usize,
            drafts: usize,
            elapsed_ns: u64,
            records: &[CompletionRecord],
        ) {
            m.learned_draft_steps
                .fetch_add(drafts as u64, Ordering::Relaxed);
            let Some(counters) = width
                .checked_sub(1)
                .and_then(|w| m.speculative.get(batch)?.get(w))
            else {
                return;
            };
            counters.rounds.fetch_add(1, Ordering::Relaxed);
            counters.gpu_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
            for record in records.iter().filter(|r| r.status != 0) {
                let Some(v) = record.vector.as_ref() else {
                    continue;
                };
                counters
                    .emitted
                    .fetch_add(v.emitted_count as u64, Ordering::Relaxed);
                counters
                    .offered
                    .fetch_add(v.offered_drafts as u64, Ordering::Relaxed);
                counters
                    .accepted
                    .fetch_add(v.accepted_drafts as u64, Ordering::Relaxed);
                for depth in 0..v.offered_drafts as usize {
                    m.draft_sources[depth][0].fetch_add(1, Ordering::Relaxed);
                    if depth < v.accepted_drafts as usize {
                        m.draft_sources[depth][1].fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }

        fn ref_verify_steps(m: &Metrics) -> u64 {
            let mut sum = 0u64;
            for widths in &m.speculative {
                for counts in widths {
                    sum += counts.rounds.load(Ordering::Relaxed);
                }
            }
            sum
        }

        fn ref_speculative_section(m: &Metrics) -> String {
            let mut out = String::new();
            for (metric, help) in [
                (
                    "rounds_total",
                    "Completed speculative generation programs, including terminal no-op rounds.",
                ),
                (
                    "gpu_nanoseconds_total",
                    "CUDA event duration of complete speculative generation programs, including proposal and verification work; excludes transport.",
                ),
                (
                    "emitted_tokens_total",
                    "Raw emitted tokens in completed speculative records, including lanes cancelled after submission.",
                ),
                (
                    "offered_drafts_total",
                    "Drafts offered in completed speculative records.",
                ),
                (
                    "accepted_drafts_total",
                    "Accepted draft tokens after EOS and output-budget clipping.",
                ),
            ] {
                let _ = writeln!(
                    out,
                    "# HELP flare_speculative_{metric} {help}\n# TYPE flare_speculative_{metric} counter"
                );
                for (batch, widths) in m.speculative.iter().enumerate().skip(1) {
                    if widths
                        .iter()
                        .all(|counts| counts.rounds.load(Ordering::Relaxed) == 0)
                    {
                        continue;
                    }
                    for (width, counts) in (1..).zip(widths) {
                        let value = match metric {
                            "rounds_total" => &counts.rounds,
                            "gpu_nanoseconds_total" => &counts.gpu_ns,
                            "emitted_tokens_total" => &counts.emitted,
                            "offered_drafts_total" => &counts.offered,
                            _ => &counts.accepted,
                        }
                        .load(Ordering::Relaxed);
                        let _ = writeln!(
                            out,
                            "flare_speculative_{metric}{{batch=\"{batch}\",width=\"{width}\"}} {value}"
                        );
                    }
                }
            }
            out
        }

        // Cover: capacity=65 (stack <=16 + overflow >16 mixed in one call), batch=0 (verify_steps
        // counts it, render skips it), width=0 (safe early return), OOB batch/width, empty records,
        // status=0, vector=None, offered=0, accepted>offered clamp, and >64 distinct active batches
        // (exercises bitmap multi-word scan and active_spec_heap spill in render()).
        let fast = Metrics::with_request_capacity(64, 128, 1024, 65, 80);
        let reference = Metrics::with_request_capacity(64, 128, 1024, 65, 80);

        let mixed_records = vec![
            CompletionRecord::default(), // status == 0 -> skipped
            CompletionRecord {
                status: 1,
                vector: None, // no vector -> skipped
                ..Default::default()
            },
            CompletionRecord {
                status: 1,
                vector: Some(crate::execution::TokenVector {
                    emitted_count: 1,
                    offered_drafts: 0,
                    accepted_drafts: 0,
                    ..Default::default()
                }),
                ..Default::default()
            },
            CompletionRecord {
                status: 1,
                vector: Some(crate::execution::TokenVector {
                    emitted_count: 4,
                    offered_drafts: 7,
                    accepted_drafts: 3,
                    ..Default::default()
                }),
                ..Default::default()
            },
            CompletionRecord {
                status: 2,
                vector: Some(crate::execution::TokenVector {
                    emitted_count: 17,
                    offered_drafts: 16,
                    accepted_drafts: 16,
                    ..Default::default()
                }),
                ..Default::default()
            },
            CompletionRecord {
                status: 1,
                vector: Some(crate::execution::TokenVector {
                    emitted_count: 6,
                    offered_drafts: 5,
                    accepted_drafts: 9, // accepted > offered: clipped to offered in draft_sources
                    ..Default::default()
                }),
                ..Default::default()
            },
            CompletionRecord {
                status: 1,
                vector: Some(crate::execution::TokenVector {
                    emitted_count: 65,
                    offered_drafts: 64,
                    accepted_drafts: 20,
                    ..Default::default()
                }),
                ..Default::default()
            },
            CompletionRecord {
                status: 1,
                vector: Some(crate::execution::TokenVector {
                    emitted_count: 19,
                    offered_drafts: 40,
                    accepted_drafts: 5, // overflow offered with stack-range accepted
                    ..Default::default()
                }),
                ..Default::default()
            },
        ];

        // Edge calls: batch=0, width=0, OOB batch, OOB width, empty records, and 70 active batches.
        let calls: Vec<(usize, usize, usize, u64, &[CompletionRecord])> = vec![
            (0, 8, 5, 111, &mixed_records[..4]),
            (1, 0, 3, 222, &mixed_records),
            (81, 8, 2, 333, &mixed_records),
            (1, 66, 4, 444, &mixed_records),
            (63, 1, 0, 0, &[]),
            (64, 16, 15, 500, &mixed_records[..5]),
            (65, 65, 64, 700, &mixed_records),
        ];
        for &(b, w, d, ns, recs) in &calls {
            fast.speculative_completed(b, w, d, ns, recs);
            ref_speculative_completed(&reference, b, w, d, ns, recs);
        }
        // Populate 70 distinct active batches (exceeds 64-entry stack array in render()).
        for b in 1..=70usize {
            let recs = if b % 3 == 0 {
                &mixed_records[..5]
            } else {
                &mixed_records[3..4]
            };
            fast.speculative_completed(b, 1 + (b % 8), 5, 100 + b as u64, recs);
            ref_speculative_completed(&reference, b, 1 + (b % 8), 5, 100 + b as u64, recs);
        }

        assert_eq!(fast.snapshot(true).verify_steps, ref_verify_steps(&reference));
        assert_eq!(
            fast.snapshot(true).draft_steps,
            reference.learned_draft_steps.load(Ordering::Relaxed)
        );
        for (bw_fast, bw_ref) in fast.speculative.iter().zip(&reference.speculative) {
            for (c_fast, c_ref) in bw_fast.iter().zip(bw_ref) {
                assert_eq!(c_fast.rounds.load(Ordering::Relaxed), c_ref.rounds.load(Ordering::Relaxed));
                assert_eq!(c_fast.gpu_ns.load(Ordering::Relaxed), c_ref.gpu_ns.load(Ordering::Relaxed));
                assert_eq!(c_fast.emitted.load(Ordering::Relaxed), c_ref.emitted.load(Ordering::Relaxed));
                assert_eq!(c_fast.offered.load(Ordering::Relaxed), c_ref.offered.load(Ordering::Relaxed));
                assert_eq!(c_fast.accepted.load(Ordering::Relaxed), c_ref.accepted.load(Ordering::Relaxed));
            }
        }
        for (d_fast, d_ref) in fast.draft_sources.iter().zip(&reference.draft_sources) {
            assert_eq!(d_fast[0].load(Ordering::Relaxed), d_ref[0].load(Ordering::Relaxed));
            assert_eq!(d_fast[1].load(Ordering::Relaxed), d_ref[1].load(Ordering::Relaxed));
        }

        let rendered = fast.render();
        let expected_spec = ref_speculative_section(&reference);
        assert!(
            rendered.contains(&expected_spec),
            "bitmap-indexed speculative render diverged from full-matrix scan"
        );
        assert!(
            !rendered.contains("batch=\"0\""),
            "batch=0 must stay excluded from Prometheus speculative output"
        );

        // Concurrent 4-thread contention parity against sequential reference.
        let conc_fast = std::sync::Arc::new(Metrics::with_request_capacity(64, 128, 0, 17, 128));
        let conc_ref = Metrics::with_request_capacity(64, 128, 0, 17, 128);
        let batch_recs = &mixed_records[..6];
        std::thread::scope(|scope| {
            for tid in 0..4usize {
                let m = std::sync::Arc::clone(&conc_fast);
                scope.spawn(move || {
                    for iter in 0..200usize {
                        let b = 1 + ((tid * 31 + iter) % 128);
                        let w = 1 + (iter % 8);
                        m.speculative_completed(b, w, 7, 1000 + tid as u64, batch_recs);
                    }
                });
            }
        });
        for tid in 0..4usize {
            for iter in 0..200usize {
                let b = 1 + ((tid * 31 + iter) % 128);
                let w = 1 + (iter % 8);
                ref_speculative_completed(&conc_ref, b, w, 7, 1000 + tid as u64, batch_recs);
            }
        }
        assert_eq!(conc_fast.snapshot(true).verify_steps, ref_verify_steps(&conc_ref));
        assert!(conc_fast.render().contains(&ref_speculative_section(&conc_ref)));
        for (d_fast, d_ref) in conc_fast.draft_sources.iter().zip(&conc_ref.draft_sources) {
            assert_eq!(d_fast[0].load(Ordering::Relaxed), d_ref[0].load(Ordering::Relaxed));
            assert_eq!(d_fast[1].load(Ordering::Relaxed), d_ref[1].load(Ordering::Relaxed));
        }
    }

    #[test]
    fn partition_point_buckets_match_linear_scan_at_all_boundaries() {
        let mut samples = vec![0u64, 1, u64::MAX - 1, u64::MAX];
        for &b in Metrics::ITL_BUCKET_BOUNDS_NS
            .iter()
            .chain(&HOST_TOKEN_BUCKETS)
            .chain(&HOST_TIME_BUCKETS)
        {
            samples.push(b.saturating_sub(1));
            samples.push(b);
            samples.push(b.saturating_add(1));
        }
        for &v in &samples {
            let expected_itl = Metrics::ITL_BUCKET_BOUNDS_NS
                .iter()
                .position(|&bound| v <= bound)
                .unwrap_or(Metrics::ITL_BUCKET_BOUNDS_NS.len());
            let actual_itl = Metrics::ITL_BUCKET_BOUNDS_NS.partition_point(|&bound| bound < v);
            assert_eq!(actual_itl, expected_itl, "ITL mismatch at {v}");

            let expected_tok = HOST_TOKEN_BUCKETS.iter().position(|&b| v <= b).unwrap();
            let actual_tok = HOST_TOKEN_BUCKETS.partition_point(|&b| b < v);
            assert_eq!(actual_tok, expected_tok, "HOST_TOKEN_BUCKETS mismatch at {v}");

            let expected_time = HOST_TIME_BUCKETS.iter().position(|&b| v <= b).unwrap();
            let actual_time = HOST_TIME_BUCKETS.partition_point(|&b| b < v);
            assert_eq!(actual_time, expected_time, "HOST_TIME_BUCKETS mismatch at {v}");
        }

        let m = Metrics::new(16, 64, 0, 8);
        m.record_inter_token_ns(0);
        m.host_lookup_cost(0, 0.0, 0.0);
        assert_eq!(m.inter_token_buckets[0].load(Ordering::Relaxed), 1);
        assert_eq!(m.inter_token_sum_ns.load(Ordering::Relaxed), 0);
        assert_eq!(m.host_missing_tokens[0].load(Ordering::Relaxed), 1);
        assert_eq!(m.host_cost_sums[0].load(Ordering::Relaxed), 0);
    }

    #[test]
    fn fast_render_helpers_and_codec_path_match_reference_formatting() {
        let m = Metrics::with_request_capacity(100, 128, 4096, 8, 16);
        m.codec_placement(crate::offload::KvCompression::Cpu);
        let mut store = StoreStats::default();
        store.decode.original_bytes = 123_456;
        store.decode.stored_bytes = 65_432;
        store.decode.failed_windows = 2;
        store.decode.transform_ns = 9_876_543;
        store.decode.stored_failures = 1;
        store.decode.original_failures = 3;
        store.pool_inbound_rates = Some([1e9, 2e9, 3e9, 4e9]);
        m.store(store);
        m.host_lookup_cost(1024, 0.005, 0.25);
        m.record_inter_token_ns(12_345_678);

        let rendered = m.render();
        // Verify exact lines for codec, host histograms, ITL, and pool rates.
        for expected in [
            "flare_kv_codec_active{placement=\"cpu\"} 1\n",
            "flare_kv_codec_original_bytes_total{placement=\"cpu\"} 123456\n",
            "flare_kv_codec_stored_bytes_total{placement=\"cpu\"} 65432\n",
            "flare_kv_codec_verification_failures_total{stage=\"stored\"} 1\n",
            "flare_kv_codec_verification_failures_total{stage=\"original\"} 3\n",
            "# TYPE flare_host_cache_missing_tokens histogram\n",
            "flare_host_cache_missing_tokens_bucket{le=\"64\"} 0\n",
            "flare_host_cache_missing_tokens_bucket{le=\"1024\"} 1\n",
            "flare_host_cache_missing_tokens_bucket{le=\"+Inf\"} 1\n",
            "flare_host_cache_missing_tokens_count 1\n",
            "flare_host_cache_missing_tokens_sum 1024\n",
            "flare_inter_token_seconds_bucket{le=\"0.01\"} 0\n",
            "flare_inter_token_seconds_bucket{le=\"0.02\"} 1\n",
            "flare_inter_token_seconds_bucket{le=\"+Inf\"} 1\n",
            "flare_inter_token_seconds_count 1\n",
            "flare_host_cache_pool_inbound_bytes_per_second{level=\"neighbour_gpu\"} 1000000000\n",
        ] {
            assert!(rendered.contains(expected), "missing {expected}");
        }

        // Verify escape_prometheus_label borrows cleanly when unescaped and escapes special chars.
        assert!(matches!(
            escape_prometheus_label("plain_worker_0"),
            std::borrow::Cow::Borrowed("plain_worker_0")
        ));
        assert_eq!(
            escape_prometheus_label("a\\b\"c\nd").as_ref(),
            "a\\\\b\\\"c\\nd"
        );

        // Verify metric() matches writeln! verbatim across boundary u64 values.
        for v in [0u64, 1, 9, 10, 99, 100, 9999, 10_000, u64::MAX] {
            let mut actual = String::new();
            metric(&mut actual, "sample_total", "counter", "help text.", v);
            let expected = format!(
                "# HELP flare_sample_total help text.\n# TYPE flare_sample_total counter\nflare_sample_total {v}\n"
            );
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn speculative_prometheus_golden_and_heap_spill_order_no_duplicates() {
        let make_rec = |emitted: i64, offered: i64, accepted: i64| CompletionRecord {
            status: 1,
            vector: Some(crate::execution::TokenVector {
                emitted_count: emitted,
                offered_drafts: offered,
                accepted_drafts: accepted,
                ..Default::default()
            }),
            ..Default::default()
        };

        // 1. Frozen golden Prometheus output pinning exact format and ascending batch order
        //    (recorded out of order: batch 7, then batch 2, plus batch 0 excluded from render).
        let golden_m = Metrics::with_request_capacity(64, 128, 0, 2, 8);
        let r7 = [make_rec(2, 1, 1), make_rec(2, 1, 1)];
        let r2 = [make_rec(2, 1, 0), make_rec(1, 1, 1)];
        golden_m.speculative_completed(0, 1, 1, 999, &r2);
        golden_m.speculative_completed(7, 2, 1, 12_345, &r7);
        golden_m.speculative_completed(2, 1, 1, 4_567, &r2);

        let rendered = golden_m.render();
        let start = rendered
            .find("# HELP flare_speculative_rounds_total")
            .expect("speculative rounds header missing");
        let end = rendered
            .find("# HELP flare_speculative_drafts_total")
            .expect("speculative drafts header missing");
        let actual_section = &rendered[start..end];
        let expected_golden = concat!(
            "# HELP flare_speculative_rounds_total Completed speculative generation programs, including terminal no-op rounds.\n",
            "# TYPE flare_speculative_rounds_total counter\n",
            "flare_speculative_rounds_total{batch=\"2\",width=\"1\"} 1\n",
            "flare_speculative_rounds_total{batch=\"2\",width=\"2\"} 0\n",
            "flare_speculative_rounds_total{batch=\"7\",width=\"1\"} 0\n",
            "flare_speculative_rounds_total{batch=\"7\",width=\"2\"} 1\n",
            "# HELP flare_speculative_gpu_nanoseconds_total CUDA event duration of complete speculative generation programs, including proposal and verification work; excludes transport.\n",
            "# TYPE flare_speculative_gpu_nanoseconds_total counter\n",
            "flare_speculative_gpu_nanoseconds_total{batch=\"2\",width=\"1\"} 4567\n",
            "flare_speculative_gpu_nanoseconds_total{batch=\"2\",width=\"2\"} 0\n",
            "flare_speculative_gpu_nanoseconds_total{batch=\"7\",width=\"1\"} 0\n",
            "flare_speculative_gpu_nanoseconds_total{batch=\"7\",width=\"2\"} 12345\n",
            "# HELP flare_speculative_emitted_tokens_total Raw emitted tokens in completed speculative records, including lanes cancelled after submission.\n",
            "# TYPE flare_speculative_emitted_tokens_total counter\n",
            "flare_speculative_emitted_tokens_total{batch=\"2\",width=\"1\"} 3\n",
            "flare_speculative_emitted_tokens_total{batch=\"2\",width=\"2\"} 0\n",
            "flare_speculative_emitted_tokens_total{batch=\"7\",width=\"1\"} 0\n",
            "flare_speculative_emitted_tokens_total{batch=\"7\",width=\"2\"} 4\n",
            "# HELP flare_speculative_offered_drafts_total Drafts offered in completed speculative records.\n",
            "# TYPE flare_speculative_offered_drafts_total counter\n",
            "flare_speculative_offered_drafts_total{batch=\"2\",width=\"1\"} 2\n",
            "flare_speculative_offered_drafts_total{batch=\"2\",width=\"2\"} 0\n",
            "flare_speculative_offered_drafts_total{batch=\"7\",width=\"1\"} 0\n",
            "flare_speculative_offered_drafts_total{batch=\"7\",width=\"2\"} 2\n",
            "# HELP flare_speculative_accepted_drafts_total Accepted draft tokens after EOS and output-budget clipping.\n",
            "# TYPE flare_speculative_accepted_drafts_total counter\n",
            "flare_speculative_accepted_drafts_total{batch=\"2\",width=\"1\"} 1\n",
            "flare_speculative_accepted_drafts_total{batch=\"2\",width=\"2\"} 0\n",
            "flare_speculative_accepted_drafts_total{batch=\"7\",width=\"1\"} 0\n",
            "flare_speculative_accepted_drafts_total{batch=\"7\",width=\"2\"} 2\n",
        );
        assert_eq!(actual_section, expected_golden);

        // 2. Explicitly verify the 64-slot stack -> heap spill transition (`64`, `65`, `80` active
        //    batches spanning two 64-bit bitmap words) produces strictly ascending batches with
        //    zero double-counting across every speculative metric family.
        let parse_rounds_batches = |text: &str| -> Vec<(usize, u64)> {
            text.lines()
                .filter_map(|line| {
                    let rest = line.strip_prefix("flare_speculative_rounds_total{batch=\"")?;
                    let (b_str, tail) = rest.split_once("\",width=\"1\"} ")?;
                    Some((
                        b_str.parse::<usize>().unwrap(),
                        tail.parse::<u64>().unwrap(),
                    ))
                })
                .collect()
        };

        let spill = Metrics::with_request_capacity(64, 128, 0, 1, 96);
        // Populate 1..=64 in reverse order (exact stack capacity, zero heap spill).
        for b in (1..=64).rev() {
            spill.speculative_completed(b, 1, 1, 100, &[]);
        }
        let at_64 = parse_rounds_batches(&spill.render());
        let expected_64: Vec<(usize, u64)> = (1..=64).map(|b| (b, 1)).collect();
        assert_eq!(at_64, expected_64, "exact 64-batch stack boundary mismatch");

        // Trigger the exact first heap spill at 65 active batches (word 1, bit 1).
        spill.speculative_completed(65, 1, 1, 100, &[]);
        let at_65 = parse_rounds_batches(&spill.render());
        let expected_65: Vec<(usize, u64)> = (1..=65).map(|b| (b, 1)).collect();
        assert_eq!(
            at_65, expected_65,
            "65-batch heap spill must not duplicate batches 1..=64 or scramble order"
        );

        // Populate 66..=80 in reverse order plus a second round on batch 1 and batch 80.
        for b in (66..=80).rev() {
            spill.speculative_completed(b, 1, 1, 100, &[]);
        }
        spill.speculative_completed(1, 1, 1, 100, &[]);
        spill.speculative_completed(80, 1, 1, 100, &[]);
        let rendered_80 = spill.render();
        let at_80 = parse_rounds_batches(&rendered_80);
        let expected_80: Vec<(usize, u64)> = (1..=80)
            .map(|b| (b, if b == 1 || b == 80 { 2 } else { 1 }))
            .collect();
        assert_eq!(at_80, expected_80, "80-batch multi-word spill mismatch");
        for prefix in [
            "flare_speculative_rounds_total{",
            "flare_speculative_gpu_nanoseconds_total{",
            "flare_speculative_emitted_tokens_total{",
            "flare_speculative_offered_drafts_total{",
            "flare_speculative_accepted_drafts_total{",
        ] {
            let count = rendered_80
                .lines()
                .filter(|line| line.starts_with(prefix))
                .count();
            assert_eq!(count, 80, "expected exactly 80 series for {prefix}");
        }
    }

    #[test]
    fn verify_steps_stays_coupled_to_rounds_sum_across_batches() {
        let sum_rounds = |m: &Metrics| -> u64 {
            m.speculative
                .iter()
                .flat_map(|widths| widths.iter())
                .map(|c| c.rounds.load(Ordering::Relaxed))
                .sum()
        };
        let m = Metrics::with_request_capacity(64, 128, 0, 4, 12);
        // Valid calls across batch 0 and non-zero batches, plus out-of-range no-ops.
        m.speculative_completed(0, 1, 0, 10, &[]);
        m.speculative_completed(1, 1, 1, 20, &[]);
        m.speculative_completed(12, 4, 3, 30, &[]);
        m.speculative_completed(13, 1, 1, 40, &[]); // out-of-range batch -> ignored
        m.speculative_completed(1, 0, 1, 50, &[]); // width 0 -> ignored
        m.speculative_completed(1, 5, 1, 60, &[]); // out-of-range width -> ignored

        assert_eq!(sum_rounds(&m), 3);
        assert_eq!(m.snapshot(true).verify_steps, sum_rounds(&m));

        // Direct mutation bypassing `record_speculative_round` breaks the coupling invariant.
        m.speculative[2][0].rounds.fetch_add(1, Ordering::Relaxed);
        assert_ne!(m.snapshot(true).verify_steps, sum_rounds(&m));
        // Calling `record_speculative_round` increments both counters in lockstep.
        m.record_speculative_round(&m.speculative[2][1]);
        assert_eq!(m.snapshot(true).verify_steps + 1, sum_rounds(&m));
    }
}

#[cfg(test)]
#[test]
fn sixteen_width_metrics_include_fifteenth_draft() {
    let metrics = Metrics::new(0, 0, 0, 16);
    let record = CompletionRecord { status: 1,
        vector: Some(crate::execution::TokenVector { verification_width: 16, emitted_count: 16,
            offered_drafts: 15, accepted_drafts: 15, copy_offered_mask: 0,
            ..Default::default() }), ..Default::default() };
    metrics.speculative_completed(1, 16, 15, 1000, &[record]);
    let text = metrics.render();
    assert!(text.contains("flare_speculative_rounds_total{batch=\"1\",width=\"16\"} 1"));
    assert!(text.contains("flare_speculative_drafts_total{depth=\"15\",source=\"mtp\",outcome=\"accepted\"} 1"));
}

#[cfg(test)]
#[test]
fn core_capacity_sizes_metrics_to_declared_draft_depth() {
    for capacity in [8, 13, 16, 32, 65] {
        let metrics = Metrics::new(0, 0, 0, capacity);
        let drafts = capacity - 1;
        let record = CompletionRecord { status: 1,
            vector: Some(crate::execution::TokenVector {
                verification_width: capacity as i64, emitted_count: capacity as i64,
                offered_drafts: drafts as i64, accepted_drafts: drafts as i64,
                copy_offered_mask: 0, tokens: vec![7; capacity].into(), ..Default::default()
            }), ..Default::default() };
        metrics.speculative_completed(1, capacity, drafts, 1000, &[record]);
        assert_eq!(metrics.speculative[0].len(), capacity);
        assert_eq!(metrics.draft_sources.len(), drafts);
        assert_eq!(metrics.draft_sources[drafts - 1][1].load(Ordering::Relaxed), 1);
    }
}

#[cfg(test)]
#[test]
#[ignore = "manual release benchmark (--release -- --ignored --nocapture)"]
fn bench_metrics_speculative_snapshot_and_render() {
    use std::{
        hint::black_box,
        sync::Arc,
        time::Instant,
    };

    fn make_records(batch: usize, drafts: usize) -> Vec<CompletionRecord> {
        let mut records = Vec::with_capacity(batch);
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for i in 0..batch {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let r = s.wrapping_mul(0x2545_f491_4f6c_dd1d);
            let offered = if i % 16 == 0 {
                0
            } else {
                1 + (r as usize % drafts)
            };
            let accepted = if offered == 0 {
                0
            } else {
                ((r >> 8) as usize) % (offered + 1)
            };
            records.push(CompletionRecord {
                status: 1,
                vector: Some(crate::execution::TokenVector {
                    verification_width: (drafts + 1) as i64,
                    emitted_count: (accepted + 1) as i64,
                    offered_drafts: offered as i64,
                    accepted_drafts: accepted as i64,
                    copy_offered_mask: 0,
                    ..Default::default()
                }),
                ..Default::default()
            });
        }
        records
    }

    fn fnv1a_str(s: &str) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in s.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    // 1. Single-thread speculative_completed at C1024 per-rank geometry (B=256, d=7).
    let records_256 = make_records(256, 7);
    let m1 = Metrics::with_request_capacity(4096, 128, 1 << 30, 8, 256);
    for _ in 0..200 {
        m1.speculative_completed(256, 8, 7, 1_500_000, &records_256);
    }
    let m1 = Metrics::with_request_capacity(4096, 128, 1 << 30, 8, 256);
    let iters_1t = 10_000usize;
    let t0 = Instant::now();
    for _ in 0..iters_1t {
        m1.speculative_completed(256, 8, 7, 1_500_000, black_box(&records_256));
    }
    let dt_1t = t0.elapsed();
    let chk_1t = fnv1a_str(&m1.render());

    // 2. 4-thread concurrent DP-EP rank contention on shared Metrics (4 x 2,500 rounds, B=256, d=7).
    let m4 = Arc::new(Metrics::with_request_capacity(4096, 128, 1 << 30, 8, 256));
    let recs_arc = Arc::new(records_256);
    let iters_per_thread = 2_500usize;
    let t0 = Instant::now();
    std::thread::scope(|scope| {
        for tid in 0..4usize {
            let m = Arc::clone(&m4);
            let recs = Arc::clone(&recs_arc);
            let batch = 252 + tid;
            scope.spawn(move || {
                for _ in 0..iters_per_thread {
                    m.speculative_completed(batch, 8, 7, 1_500_000, black_box(&recs));
                }
            });
        }
    });
    let dt_4t = t0.elapsed();
    let chk_4t = fnv1a_str(&m4.render());

    // 3. snapshot(true) at C1024 per-rank geometry (request_capacity=256, token_capacity=8).
    let snap_iters = 200_000usize;
    let mut snap_acc = 0u64;
    let t0 = Instant::now();
    for _ in 0..snap_iters {
        let s = black_box(m4.snapshot(true));
        snap_acc = snap_acc.wrapping_add(s.verify_steps ^ s.draft_steps);
    }
    let dt_snap = t0.elapsed();

    // 4. render() at C1024 per-rank geometry (6 active batches out of 256 + ITL + host histograms).
    let m_render = Metrics::with_request_capacity(4096, 128, 1 << 30, 8, 256);
    for (idx, b) in [1usize, 4, 16, 64, 128, 256].into_iter().enumerate() {
        let r = make_records(b.min(32), 7);
        m_render.speculative_completed(b, 8, 7, 900_000 + idx as u64 * 1000, &r);
    }
    for ns in [1_000_000u64, 5_000_000, 15_000_000, 90_000_000, 400_000_000, 3_000_000_000] {
        m_render.record_inter_token_ns(ns);
    }
    m_render.host_lookup_cost(2048, 0.002, 0.5);
    m_render.progress(50_000, 12_000, 9_500, 2_000, 14_000, 2_200);
    let render_sample = m_render.render();
    let render_len = render_sample.len();
    let chk_render = fnv1a_str(&render_sample);
    let render_iters = 5_000usize;
    let t0 = Instant::now();
    let mut render_len_acc = 0usize;
    for _ in 0..render_iters {
        let out = black_box(m_render.render());
        render_len_acc = render_len_acc.wrapping_add(out.len());
    }
    let dt_render = t0.elapsed();

    // 5. record_inter_token_ns across all 12 buckets (1,000,000 samples).
    let itl_inputs: [u64; 16] = [
        500_000, 2_000_000, 3_500_000, 5_000_000, 9_999_999, 15_000_000, 35_000_000, 75_000_000,
        150_000_000, 300_000_000, 600_000_000, 1_200_000_000, 2_560_000_000, 2_560_000_001,
        5_000_000_000, 0,
    ];
    let m_itl = Metrics::with_request_capacity(64, 128, 0, 8, 16);
    let itl_iters = 1_000_000usize;
    let t0 = Instant::now();
    for i in 0..itl_iters {
        m_itl.record_inter_token_ns(black_box(itl_inputs[i & 15]));
    }
    let dt_itl = t0.elapsed();
    let chk_itl = fnv1a_str(&m_itl.render());

    println!(
        "BENCH spec_1t_us={:.2} spec_4t_us={:.2} snap_us={:.2} render_us={:.2} itl_us={:.2} render_bytes={} chk_1t={:016x} chk_4t={:016x} chk_snap={:016x} chk_render={:016x} chk_itl={:016x} render_len_acc={}",
        dt_1t.as_secs_f64() * 1e6,
        dt_4t.as_secs_f64() * 1e6,
        dt_snap.as_secs_f64() * 1e6,
        dt_render.as_secs_f64() * 1e6,
        dt_itl.as_secs_f64() * 1e6,
        render_len,
        chk_1t,
        chk_4t,
        snap_acc,
        chk_render,
        chk_itl,
        render_len_acc,
    );
}
