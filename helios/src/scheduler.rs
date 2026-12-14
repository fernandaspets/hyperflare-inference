/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Bounded live-request resources and scheduling with CUDA-fenced retirement.

mod cost;
mod checkpoints;
pub use checkpoints::{CheckpointAccounting, PlanningScope};
mod learning;
mod page_pool;
mod policy;
mod refresh;
mod service;
mod sharing;
mod utility;
#[cfg(feature = "server")]
pub(crate) use cost::cache::{
    CostCurveCachePolicy, CostCurveFingerprint, CostCurveLoadOutcome, CostCurveSkipReason,
    CostCurveSnapshot,
};
#[cfg(feature = "server")]
pub(crate) use cost::observed_duration_ns;
pub use policy::{DpEpReadySummary, PolicyConfig, PrefillProposalPlan, RequestAccounting};
use refresh::PlanOrigin;
pub use sharing::{EvictedCheckpoint, NextAdmission};
pub mod speculation;
mod rounds;
#[cfg(test)]
mod valuation;

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::Arc;

use crate::cache::{
    CheckpointId, CompletionUpdate, ConditioningEvent, EvictionReport, EvictionTarget, Fence,
    HASH_BLOCK_TOKENS, Lookup, PageId, PrefixCheckpointCache, PrefixHistory, PrefixKey,
    Publication, PublishResult, Reclaimable, RetentionRank, RetentionRole, SnapshotId,
    StateSnapshot,
};
use crate::execution::{CompletionRecord, GraphKind, LaneMask, REQUEST_LANES};
use flare_selene::{InboundTicket, PublishedCheckpoint};
use crate::{Result, Shutdown};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct RequestHandle {
    pub slot: u32,
    pub generation: u64,
}

pub use flare_selene::StateSlotId;

#[derive(Clone, Copy, Debug)]
pub struct SchedulerLimits {
    pub max_active: usize,
    /// Physical request slots and buffer strides fixed by graph capture.
    pub request_slots: usize,
    pub max_sequence_tokens: usize,
    pub prefill_chunk_size: usize,
    pub pages: u32,
    /// Prefix-cache rows, separate from the fixed execution partition.
    pub snapshots: u32,
}

impl SchedulerLimits {
    pub fn request_capacity(&self) -> usize {
        self.request_slots
    }

    pub(crate) fn validate_prefill(&self) -> Result<()> {
        if self.prefill_chunk_size < 64
            || !self.prefill_chunk_size.is_multiple_of(64)
            || self.prefill_chunk_size > self.max_sequence_tokens
        {
            return Err(crate::Error::execution(
                crate::ExecutionError::Manifest,
                "prefill_chunk_size must be divisible by 64 and within 64..=context",
            ));
        }
        Ok(())
    }
}

/// Required token capacities for a validated, 64-aligned prefill chunk limit.
/// Prepared prefill token capacities: starting at 256, doubling to a step of at least 512 tokens
/// and a quarter of the chunk, then growing by that step, then the chunk size itself. Matches
/// `ignition.components.capacity.prefill_capacities`.
pub fn prefill_capacities(chunk_size: usize) -> impl Iterator<Item = usize> {
    let step = 512.max(chunk_size / 4 / 512 * 512);
    std::iter::successors(Some(256usize), |capacity| capacity.checked_mul(2))
        .take_while(move |capacity| *capacity < chunk_size.min(step))
        .chain(
            std::iter::successors(Some(step), move |capacity| capacity.checked_add(step))
                .take_while(move |capacity| *capacity < chunk_size),
        )
        .chain(std::iter::once(chunk_size))
}

#[derive(Clone, Debug)]
pub struct SchedulerCapabilities {
    pub completion_token_capacity: usize,
    pub vocabulary: usize,
    /// Logical history tokens per appendable page, including compressed or sharded storage.
    /// Recurrent state and sliding windows occupy separately reserved continuation rows.
    pub page_tokens: usize,
    pub vision: crate::model::VisionCapabilities,
    pub draft_pages_per_request: usize,
    /// Host completion inputs keyed by kind, batch, draft depth, width, packed rows and prefill rows.
    /// Graphs requiring these values drain before another generation round.
    pub completion_inputs: Vec<((GraphKind, usize, usize, usize, usize, usize), Vec<String>)>,
    pub speculative_allocations: Vec<(usize, usize, usize, usize, crate::execution::PrefixAllocation)>,
    /// Effective per-request query-length ceilings stricter than declared `token_capacity` for
    /// packed prefill graphs declaring `token_capacity == packed_token_capacity` alongside neutral
    /// vision metadata bindings, keyed by
    /// `(kind, batch_capacity, token_capacity, packed_token_capacity)`.
    pub packed_prefill_query_limits: Vec<((GraphKind, usize, usize, usize), usize)>,
    /// Execution state rows each active request holds; None, the widest speculative graph's width.
    pub state_rows_per_request: Option<usize>,
    /// Core-declared FP32 forward parameters validated and hashed into every admission plan.
    pub core_parameters: Vec<crate::model::contract::CoreParameter>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SchedulerStats {
    pub cache_lookups: u64,
    pub cache_hits: u64,
    pub reused_tokens: u64,
    pub snapshot_publications: u64,
    pub snapshot_evictions: u64,
    pub message_checkpoints: u64,
    pub prompt_checkpoints: u64,
    pub active_requests: usize,
    pub active_decode_lanes: usize,
    pub active_prefill_lanes: usize,
    pub free_slots: usize,
    pub retiring_slots: usize,
    pub free_pages: usize,
    pub free_snapshots: usize,
    pub snapshot_capacity: usize,
    pub snapshot_backing_pages: usize,
    pub cached_checkpoints: usize,
    pub cached_pages: usize,
    pub host_lookups: u64,
    pub host_hits: u64,
    pub host_reused_tokens: u64,
    /// Requests waiting in `Inbound` for a host restore; they count as active.
    pub inbound_waiting: usize,
    /// Growable requests finished early to free KV pages and requeued by the runtime.
    pub preemptions: u64,
    pub checkpoint_anchor_captures: u64,
    pub checkpoint_message_captures: u64,
    pub checkpoint_endpoint_captures: u64,
    pub checkpoint_skip_unknown_cost: u64,
    pub checkpoint_skip_work_budget: u64,
    pub checkpoint_skip_storage: u64,
    pub checkpoint_extra_work_ns: u64,
    pub checkpoint_anchor_guards: usize,
}

#[derive(Clone)]
pub struct RequestSpec {
    pub prompt: Vec<u32>,
    pub message_boundaries: Vec<usize>,
    pub conditioning: Vec<ConditioningEvent>,
    pub max_new_tokens: u32,
    pub grammar_constrained: bool,
    pub prompt_logprobs: bool,
    /// Reserve pages for the prompt and one page of output, then grow them while the
    /// request decodes. When pages run out the scheduler may preempt such a request:
    /// it finishes through its terminal checkpoint and the runtime readmits its history.
    pub growable_output: bool,
    /// Retain the last eligible interior message boundary as the conversation anchor
    /// under nonzero `checkpoint_extra_work_fraction` instead of budgeting its split.
    pub preserve_message_anchor: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RequestPhase {
    Initialize,
    /// Waiting for a host-restored checkpoint; never selected by `plan`.
    Inbound,
    Restore,
    Vision,
    Prefill,
    Resume,
    Decode,
    Snapshot,
    Finishing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BoundaryKind {
    Message,
    Prompt,
    ConditionedWindow,
}
#[derive(Clone, Copy, Debug)]
struct BoundaryCapture {
    kind: BoundaryKind,
    snapshot: SnapshotId,
    consumed_tokens: u64,
    resume: RequestPhase,
    role: RetentionRole,
}

#[derive(Clone, Debug)]
#[cfg(any(feature = "server", test))]
pub(crate) struct ConditionedInput {
    pub token_span: std::ops::Range<usize>,
    pub feature_range: std::ops::Range<usize>,
    pub patches: usize,
}

#[derive(Clone, Debug)]
struct ConditionedWindow {
    #[cfg(any(feature = "server", test))]
    inputs: std::ops::Range<usize>,
    #[cfg(any(feature = "server", test))]
    token_start: usize,
    prefill_end: usize,
    #[cfg(any(feature = "server", test))]
    features: Vec<std::ops::Range<usize>>,
    patches: VecDeque<usize>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum AnchorPromoteState {
    #[default]
    Pending,
    Promoted(CheckpointId),
    AbsentAtPubGen(u64),
}

pub struct LiveRequest {
    pub image_slot: Option<usize>,
    conditioned_features: Option<Vec<std::ops::Range<usize>>>,
    conditioned_inputs_ready: bool,
    conditioned_windows: VecDeque<ConditionedWindow>,
    window_snapshot: Option<SnapshotId>,
    window_snapshot_ready: bool,
    window_restore: bool,
    epoch: u64,
    acceptance: speculation::AcceptanceProfile,
    accounting: RequestAccounting,
    pub handle: RequestHandle,
    pub state_slot: StateSlotId,
    pub terminal_snapshot: Option<SnapshotId>,
    pub phase: RequestPhase,
    pub consumed_tokens: u64,
    pub generated_tokens: u32,
    pub prompt_tokens: usize,
    pub grammar_constrained: bool,
    pub preserve_message_anchor: bool,
    /// Trailing sub-page interior anchor (`0 < prompt_tokens - raw_anchor < page_tokens`)
    /// suppressed for this request by `trailing_anchor_gate` at admission so prefill runs in one
    /// step and captures only the prompt endpoint instead of duplicate checkpoints a few tokens
    /// apart.
    suppressed_trailing_anchor: Option<usize>,
    pub error_code: Option<i64>,
    prompt_logprobs: bool,
    execution_limit: u64,
    history: PrefixHistory,
    tokens: Vec<u32>,
    prefix: Option<CheckpointId>,
    prefix_tokens: u64,
    admission_reused_tokens: u64,
    inbound_reused_tokens: u64,
    message_boundaries: Vec<usize>,
    checkpoints: CheckpointAccounting,
    anchor_guard: Option<SnapshotId>,
    anchor_promote: AnchorPromoteState,
    checkpoint_capture: Option<checkpoints::ArmedCapture>,
    checkpoint_copy_ns: u64,
    message_snapshot: Option<SnapshotId>,
    prompt_snapshot: Option<SnapshotId>,
    boundary_capture: Option<BoundaryCapture>,
    prefix_snapshot: Option<SnapshotId>,
    shared_pages: Vec<PageId>,
    private_pages: Vec<PageId>,
    reserved_pages: Vec<PageId>,
    max_new_tokens: u32,
    scheduled_consumed: u64,
    /// True after a non-terminal prefill chunk skips trailing continuation layers
    /// on a core with `GraphKind::TerminalPrefill`, until `TerminalPrefill` completes.
    deferred_prefill: bool,
    last_use: Fence,
    pending: usize,
    terminal_snapshot_ready: bool,
    vision_patches: VecDeque<usize>,
    prefill_spans: Vec<std::ops::Range<usize>>,
    growable_output: bool,
    /// Finishing to free its pages; the runtime readmits its history instead of completing it.
    preempted: bool,
    /// Waiting for an in-flight frame to drain before transitioning to a checkpoint-preserving park.
    paused_for_park: bool,
    admission_order: u64,
    /// True when this live request was admitted fresh rather than readmitted after parking.
    fresh_admission: bool,
    core_parameters: crate::model::CoreParameters,
}

impl LiveRequest {
    pub fn core_parameters(&self) -> &crate::model::CoreParameters {
        &self.core_parameters
    }

    pub fn pending(&self) -> usize {
        self.pending
    }

    #[cfg(feature = "server")]
    pub(crate) fn scheduled_consumed(&self) -> u64 {
        self.scheduled_consumed
    }

    pub fn deferred_prefill(&self) -> bool {
        self.deferred_prefill
    }

    pub fn paused_for_park(&self) -> bool {
        self.paused_for_park
    }

    pub fn checkpoint_accounting(&self) -> CheckpointAccounting {
        self.checkpoints.clone()
    }

    fn prefill_kind(&self) -> GraphKind {
        if self.prompt_logprobs { GraphKind::ScoredPrefill } else { GraphKind::Prefill }
    }

    pub(crate) fn feature_index(&self, canonical: i32) -> Result<i64> {
        if canonical < 0 {
            return Ok(i64::from(canonical));
        }
        let Some(ranges) = &self.conditioned_features else {
            return Ok(i64::from(canonical));
        };
        let mut destination = 0usize;
        for range in ranges {
            if range.contains(&(canonical as usize)) {
                return i64::try_from(destination + canonical as usize - range.start)
                    .map_err(|_| "image feature index exceeds integer range".into());
            }
            destination += range.len();
        }
        Err("prefill references an image feature omitted from execution".into())
    }

    pub fn accounting(&self) -> &RequestAccounting {
        &self.accounting
    }

    pub fn acceptance(&self) -> &speculation::AcceptanceProfile {
        &self.acceptance
    }

    pub fn prefix(&self) -> Option<CheckpointId> {
        self.prefix
    }
    pub fn prefix_snapshot(&self) -> Option<SnapshotId> {
        if self.window_restore {
            self.window_snapshot
        } else {
            self.prefix_snapshot
        }
    }
    #[cfg(feature = "server")]
    pub(crate) fn conditioned_input_end(&self) -> usize {
        self.conditioned_windows
            .front()
            .map_or(usize::MAX, |window| window.inputs.end)
    }
    #[cfg(any(feature = "server", test))]
    pub(crate) fn conditioned_window_ready(&self) -> bool {
        self.window_snapshot_ready
    }
    fn following_conditioned_window(&self) -> Option<&ConditionedWindow> {
        let window = self.conditioned_windows.front()?;
        (self.vision_patches.is_empty() && self.consumed_tokens as usize == window.prefill_end)
            .then(|| self.conditioned_windows.get(1))
            .flatten()
    }
    fn prefill_limit(&self) -> usize {
        if let Some(window) = self.following_conditioned_window() {
            return window.prefill_end;
        }
        self.conditioned_windows
            .front()
            .map_or(self.prompt_tokens, |window| window.prefill_end)
    }
    fn prompt_phase(&self) -> RequestPhase {
        if !self.vision_patches.is_empty() {
            RequestPhase::Vision
        } else if self.consumed_tokens == self.prompt_tokens as u64 {
            RequestPhase::Resume
        } else {
            RequestPhase::Prefill
        }
    }
    pub fn is_decode_phase(&self) -> bool {
        self.phase == RequestPhase::Decode
    }
    pub fn is_prefill_phase(&self) -> bool {
        !matches!(self.phase, RequestPhase::Decode | RequestPhase::Finishing)
            && !(self.phase == RequestPhase::Snapshot && self.generated_tokens > 0)
    }
    pub fn reused_prompt_tokens(&self) -> u64 {
        self.admission_reused_tokens
    }
    pub(super) fn initial_prefill_tokens(&self) -> usize {
        self.prompt_tokens
            .saturating_sub(self.admission_reused_tokens as usize)
            .max(1)
    }
    pub fn snapshot_destination(&self) -> SnapshotId {
        self.boundary_capture
            .map(|c| c.snapshot)
            .or(self.terminal_snapshot)
            .expect("scheduled snapshot owns a destination")
    }
    pub fn snapshot_consumed(&self) -> u64 {
        self.boundary_capture
            .map_or(self.consumed_tokens, |c| c.consumed_tokens)
    }
    pub fn last_use(&self) -> Fence {
        self.last_use
    }
    pub fn preempted(&self) -> bool {
        self.preempted
    }
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    pub fn pages(&self) -> impl Iterator<Item = PageId> + '_ {
        self.shared_pages.iter().chain(&self.private_pages).copied()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScheduledLane {
    pub request: RequestHandle,
    /// Upper bound on the committed start, not a queued GPU position.
    pub start_position: u64,
    pub tokens: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MixedStep {
    pub prefill_capacity: usize,
    /// Index in the active lane list; absent when only decode rows are populated.
    pub prefill_row: Option<usize>,
    pub speculative: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScheduledStep {
    pub draft_tokens: usize,
    pub kind: GraphKind,
    pub batch_capacity: usize,
    pub token_capacity: usize,
    pub packed_token_capacity: usize,
    pub mixed: Option<MixedStep>,
    pub lanes: Vec<ScheduledLane>,
    /// Completion feedback must be processed before another action is submitted.
    pub requires_feedback: bool,
}

fn has_duplicate_slots(lanes: &[ScheduledLane]) -> bool {
    let mut seen = LaneMask::EMPTY;
    for (i, lane) in lanes.iter().enumerate() {
        let slot = lane.request.slot as usize;
        if slot < REQUEST_LANES {
            if seen.contains(slot) {
                return true;
            }
            seen.insert(slot);
        } else if lanes[..i]
            .iter()
            .any(|other| other.request.slot == lane.request.slot)
        {
            return true;
        }
    }
    false
}

impl ScheduledStep {
    fn lane_advance_ceiling(&self, lane: &ScheduledLane) -> usize {
        if self.kind == GraphKind::Speculative {
            lane.tokens.min(self.packed_token_capacity)
        } else {
            lane.tokens
        }
    }

    pub fn validate_mixed(&self) -> Result<()> {
        if self.kind == GraphKind::Speculative {
            if self.draft_tokens == usize::MAX || self.token_capacity == 0
                || (self.token_capacity == 1 && self.draft_tokens != 0)
                || self.packed_token_capacity < self.batch_capacity
                || !(1..=REQUEST_LANES).contains(&self.batch_capacity)
                || self.lanes.is_empty() || self.lanes.len() > self.batch_capacity
                || self.lanes.iter().any(|lane| !(1..=self.token_capacity.min(self.draft_tokens + 1)).contains(&lane.tokens))
                || has_duplicate_slots(&self.lanes) {
                return Err("speculative lanes exceed their captured geometry".into());
            }
        } else if self.draft_tokens != 0 {
            return Err("proposal depth belongs only to speculative steps".into());
        }
        if matches!(self.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
            && self.batch_capacity >= 2
        {
            if !crate::execution::valid_packed_prefill_geometry(
                self.batch_capacity,
                self.token_capacity,
                self.packed_token_capacity,
                REQUEST_LANES,
                None,
            ) || self.lanes.is_empty()
                || self.lanes.len() > self.batch_capacity
                || self
                    .lanes
                    .iter()
                    .any(|lane| lane.tokens == 0 || lane.tokens > self.token_capacity)
                || self
                    .lanes
                    .iter()
                    .try_fold(0usize, |sum, lane| sum.checked_add(lane.tokens))
                    .is_none_or(|sum| sum > self.packed_token_capacity)
                || has_duplicate_slots(&self.lanes)
            {
                return Err("packed prefill lanes exceed their captured geometry".into());
            }
        } else if self.packed_token_capacity != 0
            && (self.kind != GraphKind::Speculative
                || self.packed_token_capacity < self.batch_capacity
                || self.packed_token_capacity
                    > self.batch_capacity.saturating_mul(self.token_capacity))
        {
            return Err("speculative physical token capacity is invalid".into());
        }
        match &self.mixed {
            None if self.kind != GraphKind::Mixed => Ok(()),
            Some(m)
                if self.kind == GraphKind::Mixed
                    && (2..=REQUEST_LANES).contains(&self.batch_capacity)
                    && !self.lanes.is_empty()
                    && self.lanes.len() <= self.batch_capacity
                    && m.prefill_capacity >= 64
                    && m.prefill_capacity.is_multiple_of(64)
                    && m.prefill_row.is_none_or(|row| row < self.lanes.len())
                    && self.token_capacity > 0
                    && (m.speculative || self.token_capacity == 1)
                    && self.lanes.iter().enumerate().all(|(row, lane)| {
                        lane.tokens > 0
                            && lane.tokens
                                <= if m.prefill_row == Some(row) {
                                    m.prefill_capacity
                                } else {
                                    self.token_capacity
                                }
                    }) =>
            {
                Ok(())
            }
            _ => Err("mixed step roles do not match its graph or lane capacities".into()),
        }
    }

    pub fn prefill_capacity(&self) -> usize {
        self.mixed.as_ref().map_or(0, |m| m.prefill_capacity)
    }

    pub fn lane_kind(&self, row: usize) -> GraphKind {
        match &self.mixed {
            Some(m) if m.prefill_row == Some(row) => GraphKind::Prefill,
            Some(m) if m.speculative => GraphKind::Speculative,
            Some(_) => GraphKind::Decode,
            None => self.kind,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CostFreshness {
    #[default]
    Unknown,
    Fresh,
    Stale,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TimingOrigin {
    #[default]
    Discovery,
    Ordinary,
    Refresh,
    Acceptance,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SubmittedTiming {
    pub retained_ns: u64,
    pub observed_at_ns: Option<u64>,
    pub freshness: CostFreshness,
    pub origin: TimingOrigin,
    pub credit_ns: f64,
    pub commit_ns: u64,
    pub selected_at_ns: u64,
    pub refresh_episode: Option<u64>,
}

#[derive(Clone, Copy, Debug, Default)]
struct SelectedCost {
    retained_ns: u64,
    observed_at_ns: Option<u64>,
    freshness: CostFreshness,
    selected_at_ns: u64,
}

/// An immutable selection with frozen estimates. Commit rechecks request state,
/// feedback barriers, and refresh eligibility without rerunning selection.
#[derive(Clone, Debug)]
pub struct ScheduledPlan {
    owner: Arc<()>,
    step: ScheduledStep,
    epochs: Vec<u64>,
    estimated_duration_ns: u64,
    selection_value_rate: f64,
    selection_log_scale: f64,
    origin: PlanOrigin,
    selected_cost: SelectedCost,
    checkpoint_plans: Vec<checkpoints::CapturePlan>,
    cold_seed_prefill: bool,
}

/// Single lane inside a rank-0-authoritative lockstep DP-EP Narrow step plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LockedStepLane {
    pub slot: u32,
    pub start_position: u64,
    pub tokens: usize,
}

/// Rank-independent snapshot of a rank-0 [`ScheduledPlan`] broadcast across all DP-EP ranks
/// during Narrow mode so peers execute identical lanes, token counts, and checkpoint cuts
/// instead of re-running local cost- or clock-dependent planners.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LockedStepPlan {
    pub kind: GraphKind,
    pub batch_capacity: usize,
    pub token_capacity: usize,
    pub packed_token_capacity: usize,
    pub draft_tokens: usize,
    pub lanes: Vec<LockedStepLane>,
    pub captures: Vec<checkpoints::LockedCapture>,
}

/// Swappable per-family graph catalog and measured [`cost::ActionCosts`] for dual-catalog
/// DP-EP serving so Wide and Narrow modes share one KV pool without cross-family shape or
/// timing pollution.
#[cfg(feature = "server")]
pub(crate) struct SchedulerCatalog {
    capabilities: SchedulerCapabilities,
    speculative_widths: Vec<usize>,
    speculative_fixed_width: Option<usize>,
    packed_grammar_shapes: Vec<(usize, usize, usize, usize, usize)>,
    speculative_catalog: Vec<(usize, Vec<usize>)>,
    prefill_catalog: Vec<usize>,
    terminal_prefill_catalog: Vec<usize>,
    terminal_prefill_window: usize,
    scored_prefill_catalog: Vec<usize>,
    packed_prefill_catalog: Vec<(GraphKind, usize, usize, usize)>,
    mixed_catalog: Vec<(usize, usize, usize)>,
    costs: cost::ActionCosts,
}

impl ScheduledPlan {
    pub fn estimated_duration_ns(&self) -> u64 {
        self.estimated_duration_ns
    }
    pub fn cost_freshness(&self) -> CostFreshness {
        self.selected_cost.freshness
    }
    pub fn selection_value_rate(&self) -> f64 {
        self.selection_value_rate
    }
    pub fn selection_log_scale(&self) -> f64 {
        self.selection_log_scale
    }
}

struct Submission {
    step: ScheduledStep,
    lane_mask: LaneMask,
    expected_finish_ns: u64,
    estimated_duration_ns: u64,
    participants: Vec<Option<service::ServiceParticipant>>,
    participants_mask: LaneMask,
    expected_tokens: Vec<f64>,
    origin: PlanOrigin,
    timing: SubmittedTiming,
    cold_seed_prefill: bool,
}
impl std::ops::Deref for Submission {
    type Target = ScheduledStep;
    fn deref(&self) -> &Self::Target {
        &self.step
    }
}

impl std::ops::Deref for ScheduledPlan {
    type Target = ScheduledStep;

    fn deref(&self) -> &Self::Target {
        &self.step
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GeneratedToken {
    pub request: RequestHandle,
    pub token: u32,
    pub finished: bool,
}

struct RetiredRequest {
    image_slot: Option<usize>,
    pages: Vec<PageId>,
    snapshots: [Option<SnapshotId>; 5],
    slot: usize,
    through: Fence,
}
struct Slot {
    generation: u64,
    request: Option<LiveRequest>,
    retiring: bool,
}

/// A validated request with its prefix history and GPU cache lookup, before any
/// reservation. The worker consults the host store between `plan_admission` and
/// `admit_planned`.
#[derive(Clone)]
pub struct AdmissionPlan {
    history: PrefixHistory,
    lookup: Lookup,
    core_parameters: crate::model::CoreParameters,
}

impl AdmissionPlan {
    pub fn history(&self) -> &PrefixHistory {
        &self.history
    }
    /// Consumed count of the GPU checkpoint the lookup matched; zero on a miss.
    pub fn resident_tokens(&self) -> u64 {
        self.lookup.consumed_tokens
    }
    /// True when the GPU prefix lookup matched a resident checkpoint.
    #[cfg(feature = "server")]
    pub(crate) fn has_prefix_hit(&self) -> bool {
        self.lookup.checkpoint.is_some()
    }
    /// Cached GPU prefix lookup captured for this admission plan.
    #[cfg(all(feature = "server", test))]
    pub(crate) fn lookup(&self) -> &Lookup {
        &self.lookup
    }
    /// Discards the local GPU prefix lookup so admission runs cold (`Init` + prefill).
    #[cfg(feature = "server")]
    pub(crate) fn clear_lookup(&mut self) {
        self.lookup = Lookup::default();
    }
}

/// A host record chain the worker chose to restore above the plan's GPU hit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InboundRequest {
    pub key: PrefixKey,
    pub consumed_tokens: u64,
    /// Complete pages at `consumed_tokens` minus complete pages at the plan's
    /// resident count.
    pub pages: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Admitted {
    pub handle: RequestHandle,
    /// Destination ids of the restore this admission started; `None` when the
    /// request joined a restore already in flight or needs none.
    pub ticket: Option<InboundTicket>,
}

/// Scheduler-owned destination of one host-to-GPU restore. Its pages, snapshot,
/// and pin on the GPU ancestor outlive the requests waiting for it.
struct Ticket {
    parent: Option<CheckpointId>,
    pages: Vec<PageId>,
    snapshot: SnapshotId,
    history: PrefixHistory,
    waiters: Vec<(RequestHandle, bool)>,
    demand_epoch: u64,
    role: RetentionRole,
}

pub struct RequestScheduler {
    plan_owner: Arc<()>,
    limits: SchedulerLimits,
    capabilities: SchedulerCapabilities,
    identity: [u8; 32],
    default_prefix_root_key: PrefixKey,
    prefix_history_cache: std::cell::RefCell<PrefixHistorySeedCache>,
    cache: PrefixCheckpointCache,
    slots: Vec<Slot>,
    free_pages: page_pool::PagePool,
    free_image_slots: BTreeSet<usize>,
    free_snapshots: BTreeSet<SnapshotId>,
    snapshot_pages: Vec<std::ops::Range<u32>>,
    snapshot_alias_index: cache_memory::SnapshotAliasIndex,
    page_snapshot_refs: Vec<u32>,
    freeable_prefix_scratch: std::cell::RefCell<Vec<i32>>,
    projection_scratch: std::cell::RefCell<cache_memory::ProjectionScratch>,
    retired: Vec<RetiredRequest>,
    submissions: BTreeMap<Fence, Submission>,
    completed: Fence,
    submitted: Fence,
    terminal_prefill_steps: u64,
    now_ns: u64,
    policy: PolicyConfig,
    candidates: std::cell::RefCell<Vec<policy::Candidate>>,
    checkpoint_selections: std::cell::RefCell<Option<checkpoints::SelectionCache>>,
    trailing_anchor_gate: checkpoints::TrailingAnchorGate,
    stats: SchedulerStats,
    speculative_widths: Vec<usize>,
    speculative_fixed_width: Option<usize>,
    packed_grammar_shapes: Vec<(usize, usize, usize, usize, usize)>,
    speculative_catalog: Vec<(usize, Vec<usize>)>,
    prefill_catalog: Vec<usize>,
    terminal_prefill_catalog: Vec<usize>,
    terminal_prefill_window: usize,
    scored_prefill_catalog: Vec<usize>,
    packed_prefill_catalog: Vec<(GraphKind, usize, usize, usize)>,
    mixed_catalog: Vec<(usize, usize, usize)>,
    forecasts: rounds::Forecasts,
    costs: cost::ActionCosts,
    catalog_gen: u64,
    service_rate_cache: std::cell::RefCell<service::ServiceRateCache>,
    snapshot_discovery: Option<RequestHandle>,
    refresh: refresh::RefreshState,
    tickets: HashMap<PrefixKey, Ticket>,
    track_publications: bool,
    publications: Vec<CheckpointId>,
    offered_publications: BTreeSet<CheckpointId>,
    pending_reoffers: BTreeSet<CheckpointId>,
    /// Completion refreshes in retirement order, including repeated keys.
    /// The worker drains them on each host-store service pass.
    reused: Vec<PrefixKey>,
    track_evictions: bool,
    evictions: Vec<EvictedCheckpoint>,
    evictions_lost: bool,
    /// Offered ancestors compacted into each surviving live checkpoint, kept
    /// until the checkpoint leaves the cache so unready or deferred heirs carry
    /// compaction lineage to host stores on later publication.
    compacted_ancestors: HashMap<CheckpointId, Vec<PrefixKey>>,
    /// Latched when cache eviction cannot reclaim requested pages or snapshots
    /// while at least one checkpoint is pinned, signaling outbound offload
    /// writeback to promote to the urgent gate cadence until checkpoints unpin.
    pinned_eviction_pressure: bool,
    admissions: u64,
    /// When true (lockstep DP-EP narrow mode), `refill_reservations` still refills free and
    /// reclaimable unpinned pages but leaves `finish_early` and `preempt_newest` to the
    /// fleet-wide cycle barrier.
    coordinated_preemption: bool,
    /// Two-slot recycled `Submission` buffer pools (at most two submissions may be in flight).
    /// Entries returned to these pools are sparse-cleared on active bitmasks so subsequent
    /// commits avoid per-step heap allocations and full-slot zero fills.
    submission_participants_pool: Vec<Vec<Option<service::ServiceParticipant>>>,
    submission_expected_tokens_pool: Vec<Vec<f64>>,
    /// Slots whose `LiveRequest.accounting.service.pending_delivery` may be `Some`, allowing
    /// `observe_service` to clear pending deliveries in O(|pending|) instead of scanning all slots.
    pending_delivery_mask: LaneMask,
}

/// Deferred growable-decode reservation pressure reported while coordinated cross-rank
/// preemption is enabled.
#[cfg(feature = "server")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ReservationPressure {
    pub finish_early_mask: LaneMask,
    pub starved: bool,
}

fn validate_state_slot_extent(limits: &SchedulerLimits, rows: usize) -> Result<()> {
    let extent = limits.max_active.checked_mul(rows)
        .and_then(|live| live.checked_add(1))
        .and_then(|live| live.checked_add(limits.snapshots as usize));
    if rows == 0 || extent.is_none_or(|extent| extent - 1 > u32::MAX as usize) {
        return Err("execution and snapshot state rows exceed state-slot identifiers".into());
    }
    Ok(())
}

impl RequestScheduler {
    pub fn new(
        identity: [u8; 32],
        limits: SchedulerLimits,
        capabilities: SchedulerCapabilities,
    ) -> Result<Self> {
        limits.validate_prefill()?;
        capabilities.vision.validate()?;
        crate::model::contract::validate_core_parameter_declarations(&capabilities.core_parameters)?;
        if capabilities.completion_token_capacity == 0
            || capabilities.draft_pages_per_request > limits.pages as usize
            || capabilities.vocabulary == 0
            || capabilities.vocabulary > i32::MAX as usize
            || capabilities.packed_prefill_query_limits.iter().any(
                |&((kind, batch, width, packed), limit)| {
                    !matches!(kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
                        || !crate::execution::valid_packed_prefill_geometry(
                            batch,
                            width,
                            packed,
                            REQUEST_LANES,
                            None,
                        )
                        || limit == 0
                        || limit > width
                },
            )
        {
            return Err("invalid model scheduling capabilities".into());
        }

        if !(1..=REQUEST_LANES).contains(&limits.request_slots)
            || limits.max_active > limits.request_slots
            || !(1..=REQUEST_LANES).contains(&limits.max_active)
            || limits.max_sequence_tokens == 0
            || limits.pages == 0
            || limits.max_sequence_tokens > i64::MAX as usize
        {
            return Err("invalid live request capacities".into());
        }
        validate_state_slot_extent(&limits, capabilities.state_rows_per_request.unwrap_or(1))?;
        let cache = PrefixCheckpointCache::new(
            identity,
            limits.pages,
            limits.snapshots,
            capabilities.page_tokens,
        )?;
        let forecasts = rounds::Forecasts::with_slots(capabilities.completion_token_capacity, limits.max_active);
        Ok(Self {
            plan_owner: Arc::new(()),
            limits,
            free_image_slots: (0..capabilities.vision.feature_slots).collect(),
            capabilities,
            identity,
            default_prefix_root_key: PrefixHistory::root_key_for(
                identity,
                std::iter::empty::<(&str, f32)>(),
            ),
            prefix_history_cache: std::cell::RefCell::new(PrefixHistorySeedCache::for_slots(
                limits.max_active,
            )),
            cache,
            slots: (0..limits.max_active)
                .map(|_| Slot {
                    generation: 0,
                    request: None,
                    retiring: false,
                })
                .collect(),
            free_pages: page_pool::PagePool::new(limits.pages),
            free_snapshots: (0..limits.snapshots).map(SnapshotId).collect(),
            snapshot_pages: Vec::new(),
            snapshot_alias_index: cache_memory::SnapshotAliasIndex::default(),
            page_snapshot_refs: vec![0; limits.pages as usize],
            freeable_prefix_scratch: std::cell::RefCell::new(Vec::new()),
            projection_scratch: std::cell::RefCell::new(
                cache_memory::ProjectionScratch::default(),
            ),
            retired: Vec::new(),
            submissions: BTreeMap::new(),
            completed: Fence(0),
            submitted: Fence(0),
            terminal_prefill_steps: 0,
            now_ns: 0,
            policy: PolicyConfig::default(),
            candidates: policy::scratch(),
            checkpoint_selections: Default::default(),
            trailing_anchor_gate: Default::default(),
            stats: SchedulerStats::default(),
            speculative_widths: Vec::new(),
            speculative_fixed_width: None,
            packed_grammar_shapes: Vec::new(),
            speculative_catalog: Default::default(),
            prefill_catalog: prefill_capacities(limits.prefill_chunk_size).collect(),
            terminal_prefill_catalog: Vec::new(),
            terminal_prefill_window: 0,
            scored_prefill_catalog: Vec::new(),
            packed_prefill_catalog: Vec::new(),
            mixed_catalog: Vec::new(),
            forecasts,
            costs: cost::ActionCosts::default(),
            catalog_gen: 0,
            service_rate_cache: std::cell::RefCell::new(service::ServiceRateCache::with_slots(
                limits.max_active,
            )),
            snapshot_discovery: None,
            refresh: refresh::RefreshState::default(),
            tickets: HashMap::new(),
            track_publications: false,
            publications: Vec::new(),
            offered_publications: BTreeSet::new(),
            pending_reoffers: BTreeSet::new(),
            reused: Vec::new(),
            track_evictions: false,
            evictions: Vec::new(),
            evictions_lost: false,
            compacted_ancestors: HashMap::new(),
            pinned_eviction_pressure: false,
            admissions: 0,
            coordinated_preemption: false,
            submission_participants_pool: Vec::with_capacity(2),
            submission_expected_tokens_pool: Vec::with_capacity(2),
            pending_delivery_mask: LaneMask::EMPTY,
        })
    }

    pub fn execution_width(&self) -> usize {
        self.speculative_catalog
            .iter()
            .flat_map(|(_, widths)| widths)
            .copied()
            .chain(self.mixed_catalog.iter().map(|(_, width, _)| *width))
            .max()
            .unwrap_or(1)
    }

    /// Execution state rows each active request holds, from its first state slot on.
    pub fn execution_rows(&self) -> usize {
        self.capabilities
            .state_rows_per_request
            .unwrap_or_else(|| self.execution_width())
    }

    fn bump_catalog_gen(&mut self) {
        self.catalog_gen = self.catalog_gen.wrapping_add(1);
        self.service_rate_cache.borrow_mut().clear();
    }

    pub fn prefill_graphs(&mut self, capacities: &[usize]) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(|s| s.request.is_some()) {
            return Err("prefill graphs must be selected before admission".into());
        }
        let mut catalog = capacities.to_vec();
        catalog.sort_unstable();
        if catalog.last() != Some(&self.limits.prefill_chunk_size)
            || catalog.iter().any(|n| *n == 0 || !n.is_multiple_of(64))
            || catalog.windows(2).any(|pair| pair[0] == pair[1])
        {
            return Err(
                "prefill graphs must be distinct aligned capacities covering the chunk size".into(),
            );
        }
        self.prefill_catalog = catalog;
        self.recompute_terminal_prefill_window();
        self.bump_catalog_gen();
        Ok(())
    }

    pub fn scored_prefill_graphs(&mut self, capacities: &[usize]) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(|s| s.request.is_some()) {
            return Err("scored prefill graphs must be selected before admission".into());
        }
        let mut catalog = capacities.to_vec();
        catalog.sort_unstable();
        if !catalog.is_empty() && (catalog.last() != Some(&self.limits.prefill_chunk_size)
            || catalog.iter().any(|n| *n == 0 || !n.is_multiple_of(64))
            || catalog.windows(2).any(|p| p[0] == p[1])) {
            return Err("scored prefill capacities must cover the chunk size".into());
        }
        self.scored_prefill_catalog = catalog;
        self.bump_catalog_gen();
        Ok(())
    }

    pub fn terminal_prefill_graphs(&mut self, capacities: &[usize]) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(|s| s.request.is_some()) {
            return Err("terminal prefill graphs must be selected before admission".into());
        }
        let mut catalog = capacities.to_vec();
        catalog.sort_unstable();
        if catalog.iter().any(|n| {
            *n == 0 || !n.is_multiple_of(64) || *n > self.limits.prefill_chunk_size
        }) || catalog.windows(2).any(|p| p[0] == p[1])
        {
            return Err(
                "terminal prefill capacities must be distinct aligned capacities within the chunk size"
                    .into(),
            );
        }
        self.terminal_prefill_catalog = catalog;
        self.recompute_terminal_prefill_window();
        self.bump_catalog_gen();
        Ok(())
    }

    pub fn packed_prefill_graphs(
        &mut self,
        shapes: &[(GraphKind, usize, usize, usize)],
    ) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(|s| s.request.is_some()) {
            return Err("packed prefill graphs must be selected before admission".into());
        }
        let mut catalog = shapes.to_vec();
        catalog.sort_unstable_by_key(|&(kind, batch, width, packed)| {
            (kind as u8, batch, width, packed)
        });
        if catalog.iter().any(|&(kind, batch, width, packed)| {
            !matches!(kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
                || !crate::execution::valid_packed_prefill_geometry(
                    batch,
                    width,
                    packed,
                    self.limits.request_slots,
                    Some(self.limits.prefill_chunk_size),
                )
        }) || catalog.windows(2).any(|pair| pair[0] == pair[1])
        {
            return Err(
                "packed prefill shapes must be distinct aligned multi-request capacities within the chunk size"
                    .into(),
            );
        }
        self.packed_prefill_catalog = catalog;
        self.bump_catalog_gen();
        Ok(())
    }

    pub(super) fn packed_prefill_query_limit(
        &self,
        kind: GraphKind,
        batch: usize,
        width: usize,
        packed: usize,
    ) -> usize {
        self.capabilities
            .packed_prefill_query_limits
            .iter()
            .filter(|&&(shape, _)| shape == (kind, batch, width, packed))
            .map(|&(_, limit)| limit)
            .min()
            .map_or(width, |limit| limit.min(width))
    }

    /// O(1) read-only probe for a declared packed prefill shape returning `(duration_ns,
    /// lane_limit, non_terminal, packed_non_terminal)` without scanning waiting requests or
    /// prefix checkpoints. Returns `None` when submissions are in flight or the shape is not
    /// registered in `ActionCosts`.
    pub fn packed_prefill_shape_probe(
        &self,
        kind: GraphKind,
        batch_capacity: usize,
        token_capacity: usize,
        packed_token_capacity: usize,
    ) -> Option<(u64, usize, bool, bool)> {
        if !self.submissions.is_empty()
            || !matches!(kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
            || !crate::execution::valid_packed_prefill_geometry(
                batch_capacity,
                token_capacity,
                packed_token_capacity,
                self.limits.request_slots,
                Some(self.limits.prefill_chunk_size),
            )
        {
            return None;
        }
        let key = cost::Key {
            drafts: 0,
            kind,
            batch: batch_capacity,
            tokens: token_capacity,
            prefill: 0,
            packed: packed_token_capacity,
        };
        let duration_ns = self.costs.duration_key(key)?;
        let lane_limit = self.packed_prefill_query_limit(
            kind,
            batch_capacity,
            token_capacity,
            packed_token_capacity,
        );
        let non_terminal = self.is_non_terminal_prefill_step(
            kind,
            batch_capacity,
            token_capacity,
            packed_token_capacity,
        );
        let packed_non_terminal = self.is_non_terminal_prefill_step(
            GraphKind::Prefill,
            batch_capacity,
            token_capacity,
            packed_token_capacity,
        );
        Some((duration_ns, lane_limit, non_terminal, packed_non_terminal))
    }

    /// Returns true if any active request slot declares atomic `prefill_spans`.
    pub fn has_any_prefill_spans(&self) -> bool {
        self.slots
            .iter()
            .any(|entry| entry.request.as_ref().is_some_and(|r| !r.prefill_spans.is_empty()))
    }

    /// O(1) lookup of a single-lane prefill graph's current measured duration in nanoseconds
    /// (`None` if not registered or still unmeasured).
    pub fn single_prefill_duration_ns(&self, kind: GraphKind, token_capacity: usize) -> Option<u64> {
        let key = cost::Key {
            drafts: 0,
            kind,
            batch: 1,
            tokens: token_capacity,
            prefill: 0,
            packed: 0,
        };
        self.costs.duration_key(key).filter(|&ns| ns > 0)
    }

    /// Counts how many lanes in a prefill proposal plan reach their next prefill stop
    /// (`checkpoint_cut`, `prefill_limit`, or `prompt_tokens`).
    pub fn prefill_plan_completed_lanes(&self, plan: &PrefillProposalPlan) -> usize {
        self.with_checkpoint_planning_scope(|| {
            plan.lanes()
                .iter()
                .filter(|lane| {
                    self.request(lane.request).is_ok_and(|r| {
                        let cut = self.checkpoint_cut(r);
                        let next_stop = cut
                            .unwrap_or(r.prompt_tokens)
                            .min(r.prefill_limit())
                            .min(r.prompt_tokens) as u64;
                        lane.start_position.saturating_add(lane.tokens as u64) >= next_stop
                    })
                })
                .count()
        })
    }

    /// Returns the number of committed `TerminalPrefill` steps submitted to this scheduler.
    #[inline]
    pub fn terminal_prefill_steps(&self) -> u64 {
        self.terminal_prefill_steps
    }

    /// Returns the widest effective per-lane query limit across declared packed
    /// `TerminalPrefill` shapes (`0` when no packed `TerminalPrefill` graph is declared).
    pub(crate) fn max_packed_terminal_lane_limit(&self) -> usize {
        self.packed_prefill_catalog
            .iter()
            .filter(|&&(kind, _, _, _)| kind == GraphKind::TerminalPrefill)
            .map(|&(kind, batch, tokens, packed)| {
                self.packed_prefill_query_limit(kind, batch, tokens, packed)
            })
            .max()
            .unwrap_or(0)
    }

    /// Returns `true` when `plan` includes `slot` and advances it to its next checkpoint
    /// cut or prompt end (completing the current prefill stop in this wave).
    pub fn prefill_plan_completes_slot(&self, plan: &PrefillProposalPlan, slot: u32) -> bool {
        self.with_checkpoint_planning_scope(|| {
            plan.lanes().iter().any(|lane| {
                lane.request.slot == slot
                    && self.request(lane.request).is_ok_and(|r| {
                        let cut = self.checkpoint_cut(r);
                        let next_stop = cut
                            .unwrap_or(r.prompt_tokens)
                            .min(r.prefill_limit())
                            .min(r.prompt_tokens) as u64;
                        lane.start_position.saturating_add(lane.tokens as u64) >= next_stop
                    })
            })
        })
    }

    fn recompute_terminal_prefill_window(&mut self) {
        self.terminal_prefill_window = if self.terminal_prefill_catalog.is_empty() {
            0
        } else {
            self.prefill_catalog
                .iter()
                .copied()
                .filter(|capacity| self.terminal_prefill_catalog.binary_search(capacity).is_err())
                .max()
                .unwrap_or(0)
        };
    }

    pub(super) fn is_non_terminal_prefill(&self, kind: GraphKind, capacity: usize) -> bool {
        kind == GraphKind::Prefill && self.terminal_prefill_catalog.binary_search(&capacity).is_ok()
    }

    pub(super) fn is_non_terminal_prefill_step(
        &self,
        kind: GraphKind,
        batch: usize,
        capacity: usize,
        packed: usize,
    ) -> bool {
        if batch <= 1 {
            self.is_non_terminal_prefill(kind, capacity)
        } else {
            kind == GraphKind::Prefill
                && self
                    .packed_prefill_catalog
                    .binary_search_by_key(
                        &(GraphKind::TerminalPrefill as u8, batch, capacity, packed),
                        |&(k, b, w, p)| (k as u8, b, w, p),
                    )
                    .is_ok()
        }
    }

    pub(super) fn terminal_prefill_window(&self) -> usize {
        self.terminal_prefill_window
    }

    pub(super) fn prefill_cursor(request: &LiveRequest) -> usize {
        request.scheduled_consumed.max(request.consumed_tokens) as usize
    }

    pub(super) fn resolve_prefill_kind(
        &self,
        request: &LiveRequest,
        capacity: usize,
        work: usize,
        cut: Option<usize>,
    ) -> GraphKind {
        self.resolve_prefill_kind_from(request, Self::prefill_cursor(request), capacity, work, cut)
    }

    pub(super) fn resolve_prefill_kind_from(
        &self,
        request: &LiveRequest,
        start: usize,
        capacity: usize,
        work: usize,
        cut: Option<usize>,
    ) -> GraphKind {
        if request.prompt_logprobs {
            return GraphKind::ScoredPrefill;
        }
        let next_stop = cut
            .unwrap_or(request.prompt_tokens)
            .min(request.prefill_limit())
            .min(request.prompt_tokens);
        let end = start.saturating_add(work);
        let window = self.terminal_prefill_window();
        let needs_terminal =
            end >= next_stop || (window > 0 && next_stop.saturating_sub(end) <= window);
        if self.terminal_prefill_catalog.binary_search(&capacity).is_err() {
            return if request.deferred_prefill {
                GraphKind::TerminalPrefill
            } else {
                GraphKind::Prefill
            };
        }
        if needs_terminal {
            GraphKind::TerminalPrefill
        } else {
            GraphKind::Prefill
        }
    }

    pub(super) fn prefill_requires_terminal_completion(
        &self,
        request: &LiveRequest,
        cut: Option<usize>,
    ) -> bool {
        self.prefill_requires_terminal_completion_from(request, Self::prefill_cursor(request), cut)
    }

    pub(super) fn prefill_requires_terminal_completion_from(
        &self,
        request: &LiveRequest,
        start: usize,
        cut: Option<usize>,
    ) -> bool {
        if request.prompt_logprobs || self.terminal_prefill_catalog.is_empty() {
            return false;
        }
        let next_stop = cut
            .unwrap_or(request.prompt_tokens)
            .min(request.prefill_limit())
            .min(request.prompt_tokens);
        let remaining = next_stop.saturating_sub(start);
        if remaining == 0 {
            return false;
        }
        if request.deferred_prefill {
            let Some(&max_terminal) = self.terminal_prefill_catalog.last() else {
                return false;
            };
            return self.prefill_work_from(request, start, max_terminal, cut) >= remaining;
        }
        let Some(&max_capacity) = self.prefill_catalog.last() else {
            return false;
        };
        if self.prefill_work_from(request, start, max_capacity, cut) < remaining {
            return false;
        }
        let Some(&smallest_fit) = self.prefill_catalog.iter().find(|&&cap| cap >= remaining) else {
            return false;
        };
        self.terminal_prefill_catalog
            .binary_search(&smallest_fit)
            .is_ok()
    }

    /// Whether no legal non-terminal `Prefill` capacity can advance `request` from `start`.
    /// Terminal-capable `Prefill` shapes absent from `terminal_prefill_catalog` remain legal
    /// when `!request.deferred_prefill`, alongside terminal-catalog chunks that stop before
    /// the tail-protection window and `next_stop`.
    pub(super) fn prefill_must_complete_terminally_from(
        &self,
        request: &LiveRequest,
        start: usize,
        cut: Option<usize>,
    ) -> bool {
        if !self.prefill_requires_terminal_completion_from(request, start, cut) {
            return false;
        }
        let catalog = if request.deferred_prefill {
            &self.terminal_prefill_catalog
        } else {
            &self.prefill_catalog
        };
        let limit = if request.deferred_prefill { 0 } else { self.terminal_prefill_window };
        for &capacity in catalog {
            let work = self.prefill_work_from(request, start, capacity, cut);
            if work == 0 {
                continue;
            }
            if self.resolve_prefill_kind_from(request, start, capacity, work, cut)
                == GraphKind::Prefill
            {
                return false;
            }
            if capacity >= limit {
                return true;
            }
        }
        true
    }

    pub(super) fn has_active_age_priced_stream(&self) -> bool {
        self.slots.iter().filter_map(|s| s.request.as_ref()).any(|r| {
            if policy::terminal_cleanup(r) {
                self.policy.terminal_age_price > 0.0
            } else {
                self.policy.decode_age_price > 0.0
                    && matches!(r.phase, RequestPhase::Decode | RequestPhase::Resume)
            }
        })
    }

    pub(super) fn prefill_requires_terminal_completion_for_age(
        &self,
        request: &LiveRequest,
        cut: Option<usize>,
        age_price: f64,
    ) -> bool {
        if age_price > 0.0 {
            self.prefill_must_complete_terminally_from(
                request,
                Self::prefill_cursor(request),
                cut,
            )
        } else {
            self.prefill_requires_terminal_completion(request, cut)
        }
    }

    pub fn snapshot_slot(&self, snapshot: SnapshotId) -> StateSlotId {
        StateSlotId((1 + self.limits.max_active * self.execution_rows()) as u32 + snapshot.0)
    }

    /// Each shape supplies (physical rows, decode width, prompt capacity).
    pub fn mixed_graphs(&mut self, shapes: &[(usize, usize, usize)]) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(|s| s.request.is_some()) {
            return Err("mixed graphs must be selected before admission".into());
        }
        let mut catalog = shapes.to_vec();
        catalog.sort_unstable();
        if catalog.windows(2).any(|s| s[0] == s[1])
            || catalog.iter().any(|&(batch, width, prefill)| {
                !(2..=self.limits.request_slots).contains(&batch)
                    || prefill == 0
                    || !prefill.is_multiple_of(64)
                    || prefill > self.limits.prefill_chunk_size
                    || prefill.saturating_add(batch.saturating_sub(1).saturating_mul(width))
                        > i32::MAX as usize
                    || if self.speculative_widths.is_empty() {
                        width != 1
                    } else {
                        !self.speculative_widths.contains(&width)
                            || self.speculative_fixed_width.is_some_and(|w| w != width && width != 1)
                    }
            })
        {
            return Err("mixed graph shape is duplicated or outside runtime limits".into());
        }
        if let Some(fixed) = self.speculative_fixed_width {
            catalog.retain(|&(batch, width, _)| width == fixed
                || !shapes.iter().any(|&(b, w, _)| b == batch && w == fixed));
        }
        self.mixed_catalog = catalog;
        self.bump_catalog_gen();
        Ok(())
    }

    pub fn enable_speculation(&mut self, widths: &[usize]) -> Result<()> {
        speculation::validate_widths(widths)?;
        if widths.iter().any(|&width| width > self.capabilities.completion_token_capacity) {
            return Err("speculative widths exceed completion capacity".into());
        }
        if self.slots.iter().any(|s| s.request.is_some())
            || self.submitted != Fence(0)
            || !self.mixed_catalog.is_empty()
        {
            return Err("speculation must be configured before mixed graphs and admission".into());
        }
        validate_state_slot_extent(&self.limits, self.capabilities.state_rows_per_request
            .unwrap_or_else(|| widths.last().copied().unwrap_or(1)))?;
        self.speculative_widths = widths.to_vec();
        self.refresh_speculative_catalog();
        self.bump_catalog_gen();
        Ok(())
    }
    pub fn fixed_speculative_width(&mut self, width: Option<usize>) -> Result<()> {
        if self.submitted != Fence(0)
            || !self.mixed_catalog.is_empty()
            || self.slots.iter().any(|s| s.request.is_some())
            || width.is_some_and(|w| !self.speculative_widths.contains(&w))
        {
            return Err(
                "fixed speculative width must be prepared and configured before admission".into(),
            );
        }
        self.speculative_fixed_width = width;
        self.refresh_speculative_catalog();
        self.bump_catalog_gen();
        Ok(())
    }

    /// Configures the per-shape per-position verification widths backed by `packed_grammar_mask`
    /// (`(batch, drafts, width, packed, grammar_width)`). Speculative shapes absent from this list
    /// restrict grammar-constrained lanes to width 1.
    pub fn set_packed_grammar_shapes(
        &mut self,
        shapes: &[(usize, usize, usize, usize, usize)],
    ) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(|s| s.request.is_some()) {
            return Err("packed grammar shapes must be configured before admission".into());
        }
        let mut normalized: Vec<(usize, usize, usize, usize, usize)> =
            Vec::with_capacity(shapes.len());
        for &(batch, drafts, width, packed, grammar_width) in shapes {
            if batch == 0
                || batch > self.limits.request_slots
                || width <= 1
                || width > self.capabilities.completion_token_capacity
                || packed < batch
                || grammar_width == 0
                || grammar_width > self.capabilities.completion_token_capacity
            {
                return Err("packed grammar shape exceeds runtime capacity".into());
            }
            let key = (batch, drafts, width, packed);
            if let Some(&(_, _, _, _, existing)) = normalized
                .iter()
                .find(|&&(b, d, w, p, _)| (b, d, w, p) == key)
            {
                if existing != grammar_width {
                    return Err("conflicting packed grammar widths for identical shape".into());
                }
                continue;
            }
            normalized.push((batch, drafts, width, packed, grammar_width));
        }
        self.packed_grammar_shapes = normalized;
        self.bump_catalog_gen();
        Ok(())
    }

    pub(crate) fn packed_grammar_width_for_shape(
        &self,
        batch: usize,
        drafts: usize,
        width: usize,
        packed: usize,
    ) -> usize {
        self.packed_grammar_shapes
            .iter()
            .find_map(|&(b, d, w, p, gw)| {
                ((b, d, w, p) == (batch, drafts, width, packed)).then_some(gw)
            })
            .unwrap_or(0)
    }

    pub(super) fn packed_grammar_width_for_batch_width(&self, batch: usize, width: usize) -> usize {
        self.packed_grammar_shapes
            .iter()
            .filter_map(|&(b, _, w, _, gw)| (b == batch && w == width).then_some(gw))
            .max()
            .unwrap_or(0)
    }

    pub(super) fn packed_grammar_width_for_batch(&self, batch: usize, max_width: usize) -> usize {
        self.packed_grammar_shapes
            .iter()
            .filter_map(|&(b, _, w, _, gw)| (b == batch && w <= max_width).then_some(gw.min(w)))
            .max()
            .unwrap_or(0)
    }
    pub(super) fn speculative_widths_for(&self, batch: usize) -> &[usize] {
        self.speculative_catalog
            .binary_search_by_key(&batch, |&(b, _)| b)
            .map_or(&[], |index| self.speculative_catalog[index].1.as_slice())
    }
    fn refresh_speculative_catalog(&mut self) {
        self.speculative_catalog = speculation::graph_catalog(
            self.costs.batches(GraphKind::Speculative),
            &self.speculative_widths,
            self.speculative_fixed_width,
            self.limits.request_slots,
        );
    }
    /// Restricts scheduling to graph shapes present in the loaded execution manifest.
    pub fn speculative_graphs(&mut self, shapes: &[(usize, usize)]) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(|s| s.request.is_some()) {
            return Err("speculative graphs must be selected before admission".into());
        }
        let mut catalog: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
        for &(batch, width) in shapes {
            if !(1..=self.limits.request_slots).contains(&batch)
                || !self.speculative_widths.contains(&width)
                || self
                    .speculative_fixed_width
                    .is_some_and(|fixed| fixed != width && width != 1)
            {
                return Err("loaded speculative shape is outside runtime limits".into());
            }
            let widths = catalog.entry(batch).or_default();
            if widths.contains(&width) {
                return Err("duplicate speculative graph shape".into());
            }
            widths.push(width);
        }
        for widths in catalog.values_mut() {
            widths.sort_unstable();
            if let Some(fixed) = self.speculative_fixed_width.filter(|fixed| widths.contains(fixed)) {
                widths.retain(|w| *w == fixed);
            }
        }
        if !self.speculative_widths.is_empty() && catalog.is_empty() {
            return Err("missing speculative graph for a runtime batch capacity".into());
        }
        self.speculative_catalog = catalog.into_iter().collect();
        self.bump_catalog_gen();
        Ok(())
    }

    pub fn graph_durations(&mut self, graphs: &[crate::execution::GraphDescriptor]) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(|s| s.request.is_some()) {
            return Err("graph durations must be configured before admission".into());
        }
        self.costs = cost::ActionCosts::prepared(graphs, self.capabilities.completion_token_capacity)?;
        self.costs
            .advance_to(self.now_ns, self.policy.estimate_ttl_ns);
        // Each graph contributes at most one candidate per request slot.
        self.candidates = std::cell::RefCell::new(Vec::with_capacity(self.costs.len() * self.slots.len()));
        if !self.speculative_widths.is_empty() && self.speculative_catalog.is_empty() {
            self.refresh_speculative_catalog();
        }
        self.bump_catalog_gen();
        Ok(())
    }

    #[cfg(all(test, feature = "server"))]
    pub(crate) fn capabilities(&self) -> &SchedulerCapabilities {
        &self.capabilities
    }

    #[cfg(feature = "server")]
    pub(crate) fn into_catalog(self) -> SchedulerCatalog {
        SchedulerCatalog {
            capabilities: self.capabilities,
            speculative_widths: self.speculative_widths,
            speculative_fixed_width: self.speculative_fixed_width,
            packed_grammar_shapes: self.packed_grammar_shapes,
            speculative_catalog: self.speculative_catalog,
            prefill_catalog: self.prefill_catalog,
            terminal_prefill_catalog: self.terminal_prefill_catalog,
            terminal_prefill_window: self.terminal_prefill_window,
            scored_prefill_catalog: self.scored_prefill_catalog,
            packed_prefill_catalog: self.packed_prefill_catalog,
            mixed_catalog: self.mixed_catalog,
            costs: self.costs,
        }
    }

    #[cfg(feature = "server")]
    pub(crate) fn swap_catalog(&mut self, other: &mut SchedulerCatalog) -> Result<()> {
        if !self.submissions.is_empty() {
            return Err("cannot switch scheduler graph catalog with in-flight submissions".into());
        }
        std::mem::swap(&mut self.capabilities, &mut other.capabilities);
        std::mem::swap(&mut self.speculative_widths, &mut other.speculative_widths);
        std::mem::swap(
            &mut self.speculative_fixed_width,
            &mut other.speculative_fixed_width,
        );
        std::mem::swap(
            &mut self.packed_grammar_shapes,
            &mut other.packed_grammar_shapes,
        );
        std::mem::swap(&mut self.speculative_catalog, &mut other.speculative_catalog);
        std::mem::swap(&mut self.prefill_catalog, &mut other.prefill_catalog);
        std::mem::swap(
            &mut self.terminal_prefill_catalog,
            &mut other.terminal_prefill_catalog,
        );
        std::mem::swap(
            &mut self.terminal_prefill_window,
            &mut other.terminal_prefill_window,
        );
        std::mem::swap(
            &mut self.scored_prefill_catalog,
            &mut other.scored_prefill_catalog,
        );
        std::mem::swap(
            &mut self.packed_prefill_catalog,
            &mut other.packed_prefill_catalog,
        );
        std::mem::swap(&mut self.mixed_catalog, &mut other.mixed_catalog);
        other.costs.copy_missing_maintenance_from(&self.costs);
        std::mem::swap(&mut self.costs, &mut other.costs);
        self.costs
            .advance_to(self.now_ns, self.policy.estimate_ttl_ns);
        self.candidates =
            std::cell::RefCell::new(Vec::with_capacity(self.costs.len() * self.slots.len()));
        *self.checkpoint_selections.borrow_mut() = None;
        self.bump_catalog_gen();
        Ok(())
    }

    /// Defers unilateral early finishes and preemptions inside `refill_reservations` while ranks
    /// execute lockstep DP-EP narrow cycles. Disabling coordinated preemption immediately runs
    /// `refill_reservations` so any locally starved request transitions in Wide mode rather than
    /// remaining ineligible without further completions.
    #[cfg(feature = "server")]
    pub(crate) fn set_coordinated_preemption(&mut self, enabled: bool) -> Result<()> {
        let was_enabled = self.coordinated_preemption;
        self.coordinated_preemption = enabled;
        if was_enabled && !enabled {
            self.refill_reservations()?;
        }
        Ok(())
    }

    /// Reclaims evictable unpinned snapshots into active growable decode reservations and reports
    /// remaining shortfall that requires unanimous cross-rank early finish or preemption.
    #[cfg(feature = "server")]
    pub(crate) fn inspect_reservation_pressure(&mut self) -> Result<ReservationPressure> {
        self.refill_reservations()?;
        let mut pressure = ReservationPressure::default();
        for slot in 0..self.slots.len() {
            let Some(request) = self.slots[slot].request.as_ref() else {
                continue;
            };
            if !request.growable_output
                || request.preempted
                || request.paused_for_park
                || request.phase != RequestPhase::Decode
                || self.fits_next_rounds(request)
            {
                continue;
            }
            let held = request.shared_pages.len()
                + request.private_pages.len()
                + request.reserved_pages.len();
            let missing = self
                .pages_through(request, request.scheduled_consumed + self.decode_horizon())
                .saturating_sub(request.reserved_pages.len());
            if held + missing <= self.limits.pages as usize {
                if self.submissions.is_empty() || self.pending_page_count() < missing {
                    pressure.starved = true;
                }
            } else if request.pending == 0 {
                if slot >= REQUEST_LANES {
                    return Err(crate::Error::execution(
                        crate::ExecutionError::State,
                        format!(
                            "coordinated early finish slot {slot} exceeds {REQUEST_LANES}-slot narrow control mask"
                        ),
                    ));
                }
                pressure.finish_early_mask.insert(slot);
            }
        }
        Ok(pressure)
    }

    /// Applies a fleet-agreed reservation-pressure action across identical DP-EP narrow slots.
    /// Nonzero `finish_early_mask` bits finish those decoding slots without preemption; otherwise
    /// `preempt_slot` records one preemption and parks the targeted slot via `finish_early`.
    #[cfg(feature = "server")]
    pub(crate) fn apply_coordinated_pressure(
        &mut self,
        finish_early_mask: LaneMask,
        preempt_slot: Option<u32>,
    ) -> Result<()> {
        let decode_handle = |slots: &[Slot], slot: usize, action: &str| -> Result<RequestHandle> {
            slots
                .get(slot)
                .and_then(|entry| entry.request.as_ref())
                .filter(|request| {
                    request.growable_output
                        && !request.preempted
                        && !request.paused_for_park
                        && request.phase == RequestPhase::Decode
                        && request.pending == 0
                })
                .map(|request| request.handle)
                .ok_or_else(|| {
                    crate::Error::execution(
                        crate::ExecutionError::State,
                        format!("coordinated {action} targeted non-decoding slot {slot}"),
                    )
                })
        };
        if !finish_early_mask.is_empty() {
            for slot in finish_early_mask.iter() {
                let handle = decode_handle(&self.slots, slot, "early finish")?;
                self.finish_early(handle, false)?;
            }
            return Ok(());
        }
        if let Some(slot) = preempt_slot {
            let handle = decode_handle(&self.slots, slot as usize, "preemption")?;
            self.stats.preemptions += 1;
            self.finish_early(handle, true)?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn request_demand_epoch(&self, handle: RequestHandle) -> u64 {
        self.request(handle).unwrap().checkpoints.demand_epoch
    }

    #[cfg(test)]
    pub(crate) fn plan_checkpoint_demand_epochs(plan: &ScheduledPlan) -> Vec<u64> {
        plan.checkpoint_plans
            .iter()
            .map(|cp| cp.accounting.demand_epoch)
            .collect()
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn export_locked_plan(&self, plan: &ScheduledPlan) -> LockedStepPlan {
        LockedStepPlan {
            kind: plan.step.kind,
            batch_capacity: plan.step.batch_capacity,
            token_capacity: plan.step.token_capacity,
            packed_token_capacity: plan.step.packed_token_capacity,
            draft_tokens: plan.step.draft_tokens,
            lanes: plan
                .step
                .lanes
                .iter()
                .map(|lane| LockedStepLane {
                    slot: lane.request.slot,
                    start_position: lane.start_position,
                    tokens: lane.tokens,
                })
                .collect(),
            captures: plan
                .checkpoint_plans
                .iter()
                .map(checkpoints::CapturePlan::to_locked)
                .collect(),
        }
    }

    /// Materializes a rank-0-authoritative [`LockedStepPlan`] against this rank's local live
    /// request handles, epochs, and snapshot pool without re-running local cut/cost selection.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn materialize_locked_plan(&self, locked: &LockedStepPlan) -> Result<ScheduledPlan> {
        if !self.submissions.is_empty() {
            return Err("cannot materialize lockstep narrow plan with in-flight submissions".into());
        }
        if locked.lanes.is_empty() || locked.lanes.len() > locked.batch_capacity {
            return Err("lockstep narrow plan has invalid lane count".into());
        }
        let key = cost::Key {
            drafts: locked.draft_tokens,
            kind: locked.kind,
            batch: locked.batch_capacity,
            tokens: locked.token_capacity,
            prefill: 0,
            packed: locked.packed_token_capacity,
        };
        let duration_ns = self
            .costs
            .duration_key(key)
            .ok_or("lockstep narrow plan shape missing from active scheduler catalog")?;
        let expected_kind = match locked.kind {
            GraphKind::TerminalPrefill => GraphKind::Prefill,
            other => other,
        };
        let mut lanes = Vec::with_capacity(locked.lanes.len());
        let mut epochs = Vec::with_capacity(locked.lanes.len());
        for entry in &locked.lanes {
            let r = self
                .slots
                .get(entry.slot as usize)
                .and_then(|s| s.request.as_ref())
                .ok_or("dual-catalog narrow plan slot is not active on peer rank")?;
            if !self.eligible(r) || self.request_kind(r) != Some(expected_kind) {
                return Err(format!(
                    "dual-catalog narrow plan diverged on slot {}: expected {expected_kind:?}, got {:?}",
                    entry.slot,
                    self.request_kind(r)
                )
                .into());
            }
            if r.scheduled_consumed != entry.start_position {
                return Err(format!(
                    "dual-catalog narrow plan position diverged on slot {}: expected {}, got {}",
                    entry.slot, entry.start_position, r.scheduled_consumed
                )
                .into());
            }
            let through = entry
                .start_position
                .checked_add(entry.tokens as u64)
                .ok_or("lockstep narrow plan token overflow")?;
            if through > self.limits.max_sequence_tokens as u64
                || self.pages_through(r, through) > r.reserved_pages.len()
            {
                return Err(format!(
                    "dual-catalog narrow plan exceeds reserved bounds on slot {}",
                    entry.slot
                )
                .into());
            }
            epochs.push(r.epoch);
            lanes.push(ScheduledLane {
                request: r.handle,
                start_position: entry.start_position,
                tokens: entry.tokens,
            });
        }
        let step = ScheduledStep {
            draft_tokens: locked.draft_tokens,
            kind: locked.kind,
            batch_capacity: locked.batch_capacity,
            token_capacity: locked.token_capacity,
            packed_token_capacity: locked.packed_token_capacity,
            mixed: None,
            lanes,
            requires_feedback: true,
        };
        step.validate_mixed()?;
        if matches!(step.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
            && step.batch_capacity >= 2
        {
            let lane_limit = self.packed_prefill_query_limit(
                step.kind,
                step.batch_capacity,
                step.token_capacity,
                step.packed_token_capacity,
            );
            if step.lanes.iter().any(|lane| lane.tokens > lane_limit) {
                return Err("lockstep narrow packed prefill lane exceeds per-request query limit".into());
            }
        }
        let checkpoint_plans = self.requote_locked_captures(&step, &locked.captures)?;
        let mut plan = ScheduledPlan {
            owner: self.plan_owner.clone(),
            step,
            epochs,
            estimated_duration_ns: duration_ns,
            selection_value_rate: 0.0,
            selection_log_scale: 0.0,
            origin: PlanOrigin::Ordinary,
            cold_seed_prefill: false,
            selected_cost: self.selected_cost(key),
            checkpoint_plans,
        };
        plan.step.requires_feedback = self.plan_requires_feedback(&plan);
        Ok(plan)
    }

    pub fn estimated_duration_ns(&self, step: &ScheduledStep) -> Option<u64> {
        self.costs.get(step)
    }

    pub fn speculative_duration_ns(
        &self,
        batch_capacity: usize,
        token_capacity: usize,
        draft_tokens: usize,
        packed_token_capacity: usize,
    ) -> Option<u64> {
        self.costs.duration_key(cost::Key {
            drafts: draft_tokens,
            kind: GraphKind::Speculative,
            batch: batch_capacity,
            tokens: token_capacity,
            prefill: 0,
            packed: packed_token_capacity,
        })
    }

    pub fn observe_execution(
        &mut self,
        step: &ScheduledStep,
        timing: crate::execution::ExecutionTiming,
    ) {
        self.costs.observe(step, timing);
    }

    pub fn submitted_timing(&self, fence: Fence) -> Result<SubmittedTiming> {
        self.submissions.get(&fence).map(|submission| submission.timing)
            .ok_or_else(|| "unknown scheduled submission".into())
    }

    pub fn acceptance_credit_ns(&self) -> f64 {
        self.refresh.acceptance_credit_ns
    }

    pub fn refresh_credit_ns(&self) -> f64 {
        self.refresh.credit_ns
    }

    /// Verifies that no scheduled execution remains in flight when entering idle.
    pub fn assert_idle(&self) -> Result<()> {
        if !self.submissions.is_empty() {
            return Err("idle requires no submitted execution".into());
        }
        Ok(())
    }

    /// Evict every unpinned ready GPU prefix-cache checkpoint, reclaim storage whose last-use
    /// fence has already completed, and queue eviction notices for any attached host store.
    pub fn reset_prefix_cache(&mut self) -> Result<crate::execution::CacheResetReport> {
        let report = self.cache.evict_all_unpinned();
        self.record_evictions(&report);
        let update = self.cache.advance_completed(self.completed)?;
        self.apply_completion(update);
        let stats = self.cache.stats();
        Ok(crate::execution::CacheResetReport {
            evicted_checkpoints: report.retired.len(),
            evicted_pages: report.pages_scheduled,
            evicted_snapshots: report.snapshots_scheduled,
            remaining_checkpoints: stats.published_checkpoints + stats.pending_checkpoints,
        })
    }

    /// True when the GPU prefix cache owns zero active or retiring pages and snapshots.
    pub fn prefix_cache_empty(&self) -> bool {
        self.cache.is_empty()
    }

    fn prefill_step_requires_feedback(&self, plan: &ScheduledPlan) -> bool {
        if self.has_active_age_priced_stream() {
            return true;
        }
        if plan
            .checkpoint_plans
            .iter()
            .any(checkpoints::CapturePlan::requires_feedback)
        {
            return true;
        }
        plan.lanes.iter().any(|lane| {
            let Ok(request) = self.request(lane.request) else {
                return true;
            };
            let end = lane.start_position.saturating_add(lane.tokens as u64);
            request.prompt_logprobs
                || request.checkpoint_capture.is_some()
                || end >= request.prompt_tokens as u64
                || end >= request.prefill_limit() as u64
        })
    }

    pub fn plan_requires_feedback(&self, plan: &ScheduledPlan) -> bool {
        let geometry = (plan.kind, plan.batch_capacity, plan.draft_tokens, plan.token_capacity,
            plan.packed_token_capacity, plan.prefill_capacity());
        let kind_requires_feedback = match plan.kind {
            GraphKind::Prefill => self.prefill_step_requires_feedback(plan),
            kind => !kind.pipelines(),
        };
        plan.requires_feedback
            || kind_requires_feedback
            || self.capabilities.completion_inputs.iter().any(|(key, inputs)| *key == geometry && !inputs.is_empty())
            || plan.lanes.iter().any(|lane| self.request(lane.request).is_ok_and(|request|
                request.grammar_constrained))
            || !self.costs.is_fresh(cost::Key::from_step(plan))
            || plan.origin.is_probe()
    }

    /// Whether `plan` must wait for the in-flight execution queue to drain empty before
    /// submission.
    ///
    /// `TerminalPrefill` and sampling `Prefill` tail chunks still set `requires_feedback = true`
    /// so nothing can follow them until completion, but may overlap H2D/Engram preparation
    /// behind a preceding non-feedback `Prefill` chunk when no age-priced stream, grammar,
    /// checkpoint capture, logprob, completion input, probe, or stale cost barrier is active.
    pub fn plan_requires_empty_queue(&self, plan: &ScheduledPlan) -> bool {
        let geometry = (
            plan.kind,
            plan.batch_capacity,
            plan.draft_tokens,
            plan.token_capacity,
            plan.packed_token_capacity,
            plan.prefill_capacity(),
        );
        match plan.kind {
            GraphKind::TerminalPrefill | GraphKind::Prefill if self.plan_requires_feedback(plan) => {
                !self
                    .submissions
                    .values()
                    .all(|step| step.kind == GraphKind::Prefill && !step.requires_feedback)
                    || self.has_active_age_priced_stream()
                    || self
                        .capabilities
                        .completion_inputs
                        .iter()
                        .any(|(key, inputs)| *key == geometry && !inputs.is_empty())
                    || plan.lanes.iter().any(|lane| {
                        self.request(lane.request).map_or(true, |request| {
                            request.grammar_constrained
                                || request.prompt_logprobs
                                || request.checkpoint_capture.is_some()
                        })
                    })
                    || !self.costs.is_fresh(cost::Key::from_step(plan))
                    || plan.origin.is_probe()
            }
            _ => self.plan_requires_feedback(plan),
        }
    }

    fn selected_cost(&self, key: cost::Key) -> SelectedCost {
        let (retained_ns, observed_at_ns, fresh) = self.costs.observation(key).unwrap_or((0, None, false));
        SelectedCost { retained_ns, observed_at_ns, selected_at_ns: self.now_ns,
            freshness: if observed_at_ns.is_none() { CostFreshness::Unknown }
                else if fresh { CostFreshness::Fresh } else { CostFreshness::Stale } }
    }

    fn refresh_ready(&self) -> bool {
        self.refresh.ready()
    }

    pub fn submitted_step(&self, fence: Fence) -> Result<&ScheduledStep> {
        self.submissions
            .get(&fence)
            .map(|submission| &submission.step)
            .ok_or_else(|| "unknown scheduled submission".into())
    }
    pub fn cache(&self) -> &PrefixCheckpointCache {
        &self.cache
    }
    pub fn stats(&self) -> SchedulerStats {
        let cache = self.cache.stats();
        let (mut active_requests, mut active_decode_lanes, mut active_prefill_lanes) = (0, 0, 0);
        for slot in &self.slots {
            if let Some(request) = slot.request.as_ref() {
                active_requests += 1;
                if request.is_decode_phase() {
                    active_decode_lanes += 1;
                } else if request.is_prefill_phase() {
                    active_prefill_lanes += 1;
                }
            }
        }
        SchedulerStats {
            active_requests,
            active_decode_lanes,
            active_prefill_lanes,
            free_slots: self.free_slot_count(),
            retiring_slots: self.slots.iter().filter(|slot| slot.retiring).count(),
            free_pages: self.free_pages.len(),
            free_snapshots: self.free_snapshots.len(),
            checkpoint_anchor_guards: self.slots.iter().filter_map(|slot| slot.request.as_ref()).filter(|request| request.anchor_guard.is_some()).count(),
            snapshot_capacity: self.limits.snapshots as usize,
            cached_checkpoints: cache.published_checkpoints,
            cached_pages: cache.cached_pages,
            inbound_waiting: if self.tickets.is_empty() {
                0
            } else {
                self.slots
                    .iter()
                    .filter(|slot| {
                        slot.request
                            .as_ref()
                            .is_some_and(|request| request.phase == RequestPhase::Inbound)
                    })
                    .count()
            },
            ..self.stats
        }
    }
    pub fn completed(&self) -> Fence {
        self.completed
    }
    pub fn free_page_count(&self) -> usize {
        self.free_pages.len()
    }
    pub fn free_snapshot_count(&self) -> usize {
        self.free_snapshots.len()
    }
    /// Whether `handle` is still expected to publish a checkpoint at `target_tokens`
    /// (including while checkpoint cost measurements are not yet known).
    ///
    /// Returns `false` when the request is absent, has already consumed or scheduled
    /// prefill past `target_tokens`, has suppressed `target_tokens` through
    /// `trailing_anchor_gate`, or when the current checkpoint selection with fully
    /// known timings (`!unknown`) already omits `target_tokens` (such as budget-skipped
    /// or headroom-strided cuts).
    ///
    /// Note that `unknown` from `estimated_checkpoint_cut_with_unknown` is
    /// selection-wide: it is `true` whenever *any* candidate split in the selection
    /// could not be priced, even if other known-cost cuts are present or another
    /// candidate was skipped for a known work-budget reason. Keeping this predicate
    /// permissive while `unknown` is `true` is bounded to at most one prefill chunk
    /// because prefix-coalescing callers also require `scheduled_consumed <= target`.
    #[cfg(feature = "server")]
    pub(crate) fn may_publish_checkpoint_at(
        &self,
        handle: RequestHandle,
        target_tokens: usize,
    ) -> bool {
        let Ok(request) = self.request(handle) else {
            return false;
        };
        let target = target_tokens as u64;
        if request.consumed_tokens > target {
            return false;
        }
        match request.phase {
            RequestPhase::Initialize | RequestPhase::Restore => {}
            RequestPhase::Prefill => {
                if request.consumed_tokens >= target || request.scheduled_consumed > target {
                    return false;
                }
            }
            RequestPhase::Snapshot => return request.consumed_tokens == target,
            _ => return false,
        }
        if request.suppressed_trailing_anchor == Some(target_tokens) {
            return false;
        }
        let Some(anchor) = self.request_anchor_endpoint(request) else {
            return false;
        };
        let raw_anchor = request.checkpoint_anchor();
        if target_tokens == raw_anchor && anchor != raw_anchor {
            return false;
        }
        if target_tokens != anchor && self.policy.checkpoint_extra_work_fraction == 0.0 {
            return false;
        }
        let (next_cut, unknown) = self.estimated_checkpoint_cut_with_unknown(request);
        if let Some(next_cut) = next_cut {
            if next_cut == target_tokens {
                return true;
            }
            if !unknown
                && next_cut > target_tokens
                && self
                    .costs
                    .measured_duration(GraphKind::Snapshot, 1)
                    .is_some()
            {
                return false;
            }
        }
        true
    }
    /// Slots a new request can take: empty, not retiring, with a generation left.
    pub fn free_slot_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| {
                slot.request.is_none() && !slot.retiring && slot.generation < i64::MAX as u64
            })
            .count()
    }
    /// Whether requests, transfers, or retirement fences may release admission resources.
    pub(crate) fn resources_in_flight(&self) -> bool {
        self.slots.iter().any(|slot| slot.request.is_some() || slot.retiring)
            || !self.cache.pending_retirement().is_empty()
            || !self.retired.is_empty()
            || !self.tickets.is_empty()
            || self.cache.has_pins()
    }
    /// Whether an inbound restore ticket for `key` is already in flight.
    pub(crate) fn has_inbound_ticket(&self, key: &PrefixKey) -> bool {
        self.tickets.contains_key(key)
    }
    pub fn has_available_slot(&self) -> bool {
        self.slots.iter().any(|slot| {
            slot.request.is_none() && !slot.retiring && slot.generation < i64::MAX as u64
        })
    }
    pub fn has_available_image_slot(&self) -> bool {
        !self.free_image_slots.is_empty()
    }
    pub fn request(&self, handle: RequestHandle) -> Result<&LiveRequest> {
        self.slots
            .get(handle.slot as usize)
            .and_then(|slot| slot.request.as_ref())
            .filter(|request| request.handle == handle)
            .ok_or_else(|| "stale or retired request handle".into())
    }
    /// Accumulates remaining in-flight advance ceilings per slot across all
    /// active submissions in `O(|remaining lanes|)`.
    pub(super) fn pending_by_slot_ceilings(&self) -> [u64; REQUEST_LANES] {
        let mut pending_by_slot = [0u64; REQUEST_LANES];
        for sub in self.submissions.values() {
            for sub_lane in &sub.lanes {
                let slot = sub_lane.request.slot as usize;
                if self
                    .slots
                    .get(slot)
                    .and_then(|s| s.request.as_ref())
                    .is_some_and(|r| r.handle == sub_lane.request)
                {
                    pending_by_slot[slot] = pending_by_slot[slot]
                        .saturating_add(sub.lane_advance_ceiling(sub_lane) as u64);
                }
            }
        }
        pending_by_slot
    }

    fn request_mut(&mut self, handle: RequestHandle) -> Result<&mut LiveRequest> {
        let request = self
            .slots
            .get_mut(handle.slot as usize)
            .and_then(|slot| slot.request.as_mut())
            .filter(|request| request.handle == handle)
            .ok_or("stale or retired request handle")?;
        request.epoch = request
            .epoch
            .checked_add(1)
            .ok_or("request epoch exhausted")?;
        Ok(request)
    }

    /// Allocates `count` free pages in ascending execution order.
    ///
    /// On unaliased pools (`snapshot_pages.is_empty()`), uses best-fit buddy contiguous
    /// placement (preferring pages immediately after `after`) to minimize KV page-ID
    /// fragmentation. On VMM-aliased pools, draws lowest-ID pages first so upper
    /// snapshot-backing ranges stay undisturbed.
    fn allocate_pages(&mut self, count: usize, after: Option<PageId>) -> Vec<PageId> {
        if self.snapshot_pages.is_empty() {
            self.free_pages.allocate_contiguous_near(count, after)
        } else {
            (0..count)
                .map(|_| self.free_pages.pop_first().unwrap())
                .collect()
        }
    }

    fn ensure_resources(&mut self, pages: usize, snapshots: usize) -> Result<()> {
        let mut prefix_state: Option<bool> = None;
        loop {
            let need_pages = pages.saturating_sub(self.free_pages.len());
            let missing_snapshots = snapshots.saturating_sub(self.free_snapshots.len());
            let snapshot_unavailable = snapshots > 0 && self.available_snapshot(pages).is_none();
            let backing_conflict = snapshot_unavailable && !self.free_snapshots.is_empty();
            let need_snapshots = missing_snapshots.max(usize::from(snapshot_unavailable));
            if need_pages == 0 && need_snapshots == 0 {
                return Ok(());
            }
            if self.revoke_unused_anchor_guards() {
                prefix_state = None;
                continue;
            }
            // Defer admission while enough backing is already fenced for reclamation.
            if self.pending_resources(pages, snapshots) {
                return Err(crate::Error::admission(
                    crate::AdmissionError::Capacity,
                    "request resources are awaiting GPU retirement",
                ));
            }
            let evicted = self.evict_for_pressure_cached(
                need_pages,
                need_snapshots,
                need_pages > 0 || backing_conflict,
                &mut prefix_state,
            );
            self.stats.snapshot_evictions += evicted.retired.len() as u64;
            let update = self.cache.advance_completed(self.completed)?;
            if !update.published.is_empty() {
                prefix_state = None;
            }
            self.apply_completion(update);
            if evicted.retired.is_empty() {
                if self.cache.has_pins() {
                    self.pinned_eviction_pressure = true;
                }
                return Err(crate::Error::admission(
                    crate::AdmissionError::Capacity,
                    "live request resources are exhausted or awaiting GPU retirement",
                ));
            }
        }
    }

    fn draft_pages(&self) -> usize {
        if !self.speculative_widths.is_empty() {
            self.capabilities.draft_pages_per_request
        } else {
            0
        }
    }

    /// Pages beyond its private ones that `request` needs to commit work ending at `through`.
    fn pages_through(&self, request: &LiveRequest, through: u64) -> usize {
        (through.min(request.execution_limit) as usize)
            .div_ceil(self.capabilities.page_tokens)
            .saturating_sub(request.prefix_tokens as usize / self.capabilities.page_tokens)
            .saturating_add(self.draft_pages())
            .saturating_sub(request.private_pages.len())
    }

    /// Tokens a decoding request may consume before its next completion: two rounds
    /// at the widest verification, as two submissions may be in flight.
    fn decode_horizon(&self) -> u64 {
        2 * self.speculative_widths.last().copied().unwrap_or(1) as u64
    }

    /// Whether a request's reservation covers its next decode rounds; reservations of
    /// requests that are not growable always cover their whole output.
    pub(super) fn fits_next_rounds(&self, request: &LiveRequest) -> bool {
        !request.growable_output
            || self.pages_through(request, request.scheduled_consumed + self.decode_horizon())
                <= request.reserved_pages.len()
    }

    fn has_starved_request(&self) -> bool {
        self.slots
            .iter()
            .filter_map(|slot| slot.request.as_ref())
            .any(|request| {
                request.phase == RequestPhase::Decode
                    && !request.preempted
                    && !request.paused_for_park
                    && !self.fits_next_rounds(request)
            })
    }

    /// Grows each decoding growable reservation a page beyond its next rounds, evicting
    /// unpinned prefix pages when the free list is short. If a request still cannot run,
    /// the newest growable decoder without work in flight is preempted.
    fn refill_reservations(&mut self) -> Result<()> {
        let ahead = self.decode_horizon() + self.capabilities.page_tokens as u64;
        let mut starved = false;
        for slot in 0..self.slots.len() {
            let want = match self.slots[slot].request.as_ref() {
                Some(request)
                    if request.growable_output
                        && !request.preempted
                        && !request.paused_for_park
                        && request.phase == RequestPhase::Decode =>
                {
                    self.pages_through(request, request.scheduled_consumed + ahead)
                        .saturating_sub(request.reserved_pages.len())
                }
                _ => continue,
            };
            if want == 0 {
                continue;
            }
            let mut prefix_state: Option<bool> = None;
            while self.free_pages.len() < want {
                if self.revoke_unused_anchor_guards() {
                    prefix_state = None;
                    continue;
                }
                if self.pending_page_count() >= want {
                    break;
                }
                let evicted = self.evict_for_pressure_cached(
                    want - self.free_pages.len(),
                    0,
                    true,
                    &mut prefix_state,
                );
                self.stats.snapshot_evictions += evicted.retired.len() as u64;
                let update = self.cache.advance_completed(self.completed)?;
                if !update.published.is_empty() {
                    prefix_state = None;
                }
                self.apply_completion(update);
                if evicted.retired.is_empty() {
                    if self.cache.has_pins() {
                        self.pinned_eviction_pressure = true;
                    }
                    break;
                }
            }
            let take = want.min(self.free_pages.len());
            let after = {
                let request = self.slots[slot].request.as_ref().unwrap();
                request
                    .reserved_pages
                    .first()
                    .copied()
                    .or_else(|| request.private_pages.last().copied())
                    .or_else(|| request.shared_pages.last().copied())
            };
            // Reserved pages are taken from the back, so new pages go behind the remaining ones.
            let mut pages = self.allocate_pages(take, after);
            pages.reverse();
            let request = self.slots[slot].request.as_mut().unwrap();
            pages.append(&mut request.reserved_pages);
            request.reserved_pages = pages;
            let request = self.slots[slot].request.as_ref().unwrap();
            if self.fits_next_rounds(request) || self.coordinated_preemption {
                continue;
            }
            let held = request.shared_pages.len()
                + request.private_pages.len()
                + request.reserved_pages.len();
            let missing = self
                .pages_through(request, request.scheduled_consumed + self.decode_horizon())
                - request.reserved_pages.len();
            if held + missing <= self.limits.pages as usize {
                if self.pending_page_count() < missing {
                    starved = true;
                }
            } else if request.pending == 0 {
                // No other request's pages would let it continue: finish it at this length.
                let handle = request.handle;
                self.finish_early(handle, false)?;
            }
        }
        if starved {
            self.preempt_newest()?;
        }
        Ok(())
    }

    /// Slot index of the newest growable decoder without work in flight eligible for preemption.
    pub(crate) fn newest_preemptable_decode_slot(&self) -> Option<u32> {
        self.slots
            .iter()
            .filter_map(|slot| slot.request.as_ref())
            .filter(|request| {
                request.growable_output
                    && !request.preempted
                    && !request.paused_for_park
                    && request.phase == RequestPhase::Decode
                    && request.pending == 0
            })
            .max_by_key(|request| request.admission_order)
            .map(|request| request.handle.slot)
    }

    /// Finishes the newest growable decoder without work in flight through its terminal
    /// checkpoint, when backing allows one, so its pages return to the cache or the free
    /// list. The runtime readmits the request's history instead of completing it.
    fn preempt_newest(&mut self) -> Result<()> {
        let Some(slot) = self.newest_preemptable_decode_slot() else {
            return Ok(());
        };
        let handle = self.slots[slot as usize].request.as_ref().unwrap().handle;
        self.stats.preemptions += 1;
        self.finish_early(handle, true)
    }

    /// Ends a decoding request before its output limit. As a finished request does, it
    /// returns its unused reservation and retains its state in a terminal checkpoint when
    /// KV backing allows; a preempted request is readmitted by the runtime.
    fn finish_early(&mut self, handle: RequestHandle, preempted: bool) -> Result<()> {
        let now_ns = self.now_ns;
        let request = self.request_mut(handle)?;
        request.preempted = preempted;
        request.phase = RequestPhase::Finishing;
        if request.consumed_tokens <= request.prefix_tokens
            || request.error_code.is_some()
            || request.deferred_prefill
        {
            return Ok(());
        }
        let rank = RetentionRank {
            use_epoch: request.checkpoints.demand_epoch,
            role: RetentionRole::Endpoint,
            consumed_tokens: request.consumed_tokens,
        };
        let gain_tokens = request.consumed_tokens.saturating_sub(request.prefix_tokens);
        let unused = std::mem::take(&mut request.reserved_pages);
        self.free_pages.extend(unused);
        if let Some(snapshot) = self.retain_snapshot(rank, Some(gain_tokens))? {
            let request = self.request_mut(handle)?;
            request.terminal_snapshot = Some(snapshot);
            request.phase = RequestPhase::Snapshot;
            request.accounting.terminal_since_ns.get_or_insert(now_ns);
        } else {
            self.stats.checkpoint_skip_storage += 1;
        }
        Ok(())
    }

    /// Tokens a request may consume, including the widest speculative verification.
    fn execution_limit(&self, prompt_tokens: usize, max_new_tokens: u32) -> usize {
        let extra = self.speculative_widths.last().copied().unwrap_or(1) - 1;
        (prompt_tokens + max_new_tokens as usize)
            .saturating_add(extra)
            .min(self.limits.max_sequence_tokens)
    }

    /// Pages a request reserves at admission when the destination already holds
    /// `consumed_tokens`: a growable request reserves its prompt and one page of
    /// output, and decoding grows it.
    fn admission_pages(
        &self,
        prompt_tokens: usize,
        max_new_tokens: u32,
        growable: bool,
        consumed_tokens: u64,
    ) -> usize {
        let page_tokens = self.capabilities.page_tokens;
        let execution_limit = self.execution_limit(prompt_tokens, max_new_tokens);
        let limit = if growable {
            execution_limit.min(prompt_tokens + page_tokens)
        } else {
            execution_limit
        };
        limit.div_ceil(page_tokens) - (consumed_tokens / page_tokens as u64) as usize
            + self.draft_pages()
    }

    /// Admits a request with no inbound host restore. Rejects cores that
    /// declare `core_parameters`.
    pub fn admit(&mut self, spec: RequestSpec) -> Result<RequestHandle> {
        let plan = self.plan_admission(&spec)?;
        Ok(self.admit_planned(spec, plan, None)?.handle)
    }

    /// Validates the request, builds its prefix history, and looks up the GPU
    /// cache without reserving anything. Rejects cores that declare core parameters.
    pub fn plan_admission(&mut self, spec: &RequestSpec) -> Result<AdmissionPlan> {
        self.plan_admission_with_core_parameters(spec, &Default::default())
    }

    /// Validates the request and its resolved core parameters against the
    /// scheduler's declared core parameters, builds its salted prefix history,
    /// and looks up the GPU cache without reserving anything.
    pub fn plan_admission_with_core_parameters(
        &mut self,
        spec: &RequestSpec,
        core_parameters: &crate::model::CoreParameters,
    ) -> Result<AdmissionPlan> {
        self.plan_admission_slices(
            &spec.prompt,
            &spec.message_boundaries,
            &spec.conditioning,
            spec.max_new_tokens,
            spec.prompt_logprobs,
            core_parameters,
        )
    }

    /// Borrowed-slice variant of [`Self::plan_admission_with_core_parameters`] so
    /// runtime admission scans and refresh fallbacks avoid cloning prompt tokens,
    /// message boundaries, and conditioning slices.
    pub(crate) fn plan_admission_slices(
        &self,
        prompt: &[u32],
        message_boundaries: &[usize],
        conditioning: &[ConditioningEvent],
        max_new_tokens: u32,
        prompt_logprobs: bool,
        core_parameters: &crate::model::CoreParameters,
    ) -> Result<AdmissionPlan> {
        let parameters = &self.capabilities.core_parameters;
        if prompt.is_empty()
            || message_boundaries.first() == Some(&0)
            || message_boundaries.last().is_some_and(|n| *n > prompt.len())
            || message_boundaries.windows(2).any(|pair| pair[0] >= pair[1])
            || (max_new_tokens == 0 && !prompt_logprobs)
            || prompt
                .len()
                .checked_add(max_new_tokens as usize)
                .is_none_or(|count| count > self.limits.max_sequence_tokens)
            || crate::model::contract::validate_resolved_core_parameters(
                parameters,
                core_parameters,
            )
            .is_err()
        {
            return Err(crate::Error::admission(
                crate::AdmissionError::Invalid,
                "request requires a nonempty prompt, positive output limit, bounded total tokens, and resolved core parameters",
            ));
        }
        self.free_slot()?;
        if prompt_logprobs && self.scored_prefill_catalog.is_empty() {
            return Err(crate::Error::admission(
                crate::AdmissionError::Invalid,
                "prompt logprobs are not available in this model core",
            ));
        }
        let root_key = if parameters.is_empty() {
            self.default_prefix_root_key
        } else {
            let parameter_values = parameters.iter().map(|parameter| {
                (
                    parameter.name.as_str(),
                    core_parameters[parameter.name.as_str()],
                )
            });
            PrefixHistory::root_key_for(self.identity, parameter_values)
        };
        let history = self.prefix_history_cache.borrow_mut().build_history(
            self.identity,
            root_key,
            prompt,
            message_boundaries,
            conditioning,
        )?;
        let lookup = if prompt_logprobs {
            Lookup::default()
        } else {
            self.cache.lookup(&history)?
        };
        Ok(AdmissionPlan {
            history,
            lookup,
            core_parameters: core_parameters.clone(),
        })
    }

    #[cfg(test)]
    pub(crate) fn prefix_history_cache_stats(&self) -> PrefixHistoryCacheStats {
        self.prefix_history_cache.borrow().stats()
    }

    /// Whether this model core carries a scored prefill catalog for `prompt_logprobs`.
    #[cfg(feature = "server")]
    pub(crate) fn has_scored_prefill_catalog(&self) -> bool {
        !self.scored_prefill_catalog.is_empty()
    }

    /// Recheck GPU residency in place without cloning the queued history or core parameters.
    #[cfg(feature = "server")]
    pub(crate) fn refresh_admission_plan_in_place(&mut self, plan: &mut AdmissionPlan) -> Result<()> {
        plan.lookup = self.cache.lookup(&plan.history)?;
        Ok(())
    }

    /// Returns all ready GPU checkpoint consumed-token lengths matching `plan`'s history,
    /// sorted ascending with no duplicates.
    #[cfg(feature = "server")]
    pub(crate) fn matching_prefix_lengths_for_plan(&self, plan: &AdmissionPlan) -> Result<Vec<u64>> {
        if !plan.has_prefix_hit() {
            return Ok(Vec::new());
        }
        self.cache.matching_prefix_lengths(&plan.history)
    }

    /// Retargets `plan`'s GPU lookup to an exact agreed resident checkpoint length, or clears
    /// the lookup when `consumed_tokens == 0` or no ready checkpoint exists at that length.
    #[cfg(feature = "server")]
    pub(crate) fn retarget_admission_plan_prefix(
        &self,
        plan: &mut AdmissionPlan,
        consumed_tokens: u64,
    ) -> Result<()> {
        plan.lookup = self.cache.lookup_at(&plan.history, consumed_tokens)?;
        Ok(())
    }

    fn free_slot(&self) -> Result<usize> {
        self.slots
            .iter()
            .position(|slot| {
                slot.request.is_none() && !slot.retiring && slot.generation < i64::MAX as u64
            })
            .ok_or_else(|| {
                crate::Error::admission(
                    crate::AdmissionError::Capacity,
                    "all request slots are active, retired, or generation-exhausted",
                )
            })
    }

    /// Reserves resources and creates the request described by `plan`.
    ///
    /// Without `inbound` the plan's GPU lookup becomes the request's prefix. With
    /// `inbound` at consumed count `c`, the request reserves as if it had hit a
    /// GPU prefix of depth `c`, starts in `Inbound`, and waits for the restore of
    /// `inbound.key`. A new restore takes `inbound.pages` page ids and one
    /// snapshot from the free lists, pins the plan's GPU checkpoint until
    /// `finish_inbound`, and is returned as the ticket for the worker to fill; a
    /// restore already in flight gains this request as a waiter and `ticket` is
    /// `None`. A failure leaves no reservation, ticket, or request behind.
    pub fn admit_planned(
        &mut self,
        spec: RequestSpec,
        plan: AdmissionPlan,
        inbound: Option<InboundRequest>,
    ) -> Result<Admitted> {
        self.admit_planned_with_checkpoint_accounting(spec, plan, inbound, None)
    }

    pub fn admit_planned_with_checkpoint_accounting(
        &mut self,
        spec: RequestSpec,
        plan: AdmissionPlan,
        inbound: Option<InboundRequest>,
        accounting: Option<CheckpointAccounting>,
    ) -> Result<Admitted> {
        self.admit_planned_or_return(spec, plan, inbound, accounting)
            .map_err(|(error, _plan)| error)
    }

    /// Admits a planned request, returning `Some(plan)` without cloning when
    /// validation or capacity checks fail before any request state is allocated.
    ///
    /// On a pre-reservation `Capacity` failure where a cold fallback retry also
    /// fails, the returned plan restores its original `lookup` so callers keyed
    /// on `PrefixCheckpointCache::ready_generation` never observe an artificially
    /// cleared lookup paired with an unchanged generation.
    pub(crate) fn admit_planned_or_return(
        &mut self,
        spec: RequestSpec,
        plan: AdmissionPlan,
        inbound: Option<InboundRequest>,
        accounting: Option<CheckpointAccounting>,
    ) -> std::result::Result<Admitted, (crate::Error, Option<AdmissionPlan>)> {
        let AdmissionPlan {
            history,
            lookup,
            core_parameters,
        } = plan;
        macro_rules! fail_with_plan {
            ($err:expr) => {
                return Err((
                    $err,
                    Some(AdmissionPlan {
                        history,
                        lookup,
                        core_parameters,
                    }),
                ))
            };
        }
        // Lookups count once per admitted request, not per attempt of a waiting one.
        let (hit, reused) = (lookup.checkpoint.is_some(), lookup.consumed_tokens);
        let page_tokens = self.capabilities.page_tokens as u64;
        if let Some(inbound) = &inbound {
            let consumed = inbound.consumed_tokens;
            if inbound.key.consumed_tokens != consumed
                || consumed <= lookup.consumed_tokens
                || history.key_at(consumed) != Some(inbound.key)
                || inbound.pages as u64
                    != consumed / page_tokens - lookup.consumed_tokens / page_tokens
            {
                fail_with_plan!(
                    "inbound checkpoint does not extend the admission plan's prefix history".into()
                );
            }
        }
        let slot = match self.free_slot() {
            Ok(slot) => slot,
            Err(error) => fail_with_plan!(error),
        };
        let consumed = inbound
            .as_ref()
            .map_or(lookup.consumed_tokens, |inbound| inbound.consumed_tokens);
        let creating = inbound
            .as_ref()
            .is_some_and(|inbound| !self.tickets.contains_key(&inbound.key));
        // The request pins its own prefix; a new ticket pins the ancestor instead.
        let pinned = if inbound.is_none() || creating {
            lookup.checkpoint
        } else {
            None
        };
        if let Some(id) = pinned
            && let Err(error) = self.cache.pin(id)
        {
            fail_with_plan!(error);
        }
        let execution_limit = self.execution_limit(spec.prompt.len(), spec.max_new_tokens);
        let reserved_count = self.admission_pages(
            spec.prompt.len(),
            spec.max_new_tokens,
            spec.growable_output,
            consumed,
        );
        if reserved_count + (consumed / page_tokens) as usize > self.limits.pages as usize {
            if let Some(id) = pinned
                && let Err(error) = self.cache.unpin(id)
            {
                fail_with_plan!(error);
            }
            fail_with_plan!(crate::Error::admission(
                crate::AdmissionError::Context,
                "request needs more KV pages than this server holds",
            ));
        }
        let (ticket_pages, ticket_snapshots) = match &inbound {
            Some(inbound) if creating => (inbound.pages, 1),
            _ => (0, 0),
        };
        let execution_rows = self.execution_rows();
        let starving = spec.growable_output && self.has_starved_request();
        if let Err(error) = if starving {
            Err(crate::Error::admission(
                crate::AdmissionError::Capacity,
                "running requests are waiting for KV pages",
            ))
        } else {
            self.ensure_resources(reserved_count + ticket_pages, ticket_snapshots)
        } {
            if let Some(id) = pinned {
                if let Err(unpin_error) = self.cache.unpin(id) {
                    fail_with_plan!(unpin_error);
                }
                // A short prefix can pin more shared KV storage than it saves.
                // When no other work can release storage, try a cold reservation.
                if inbound.is_none()
                    && matches!(
                        error,
                        crate::Error::Admission(crate::AdmissionError::Capacity(_))
                    )
                    && !self.resources_in_flight()
                {
                    let original_lookup = lookup;
                    let cold = AdmissionPlan {
                        history,
                        lookup: Lookup::default(),
                        core_parameters,
                    };
                    return self
                        .admit_planned_or_return(spec, cold, None, accounting)
                        .map_err(|(cold_error, maybe_plan)| {
                            let restored = maybe_plan.map(|mut cold_plan| {
                                cold_plan.lookup = original_lookup;
                                cold_plan
                            });
                            (cold_error, restored)
                        });
                }
            }
            fail_with_plan!(error);
        }
        let generation = self.slots[slot].generation + 1;
        let handle = RequestHandle {
            slot: slot as u32,
            generation,
        };
        let fresh_admission = accounting.is_none();
        let mut ticket = None;
        if let Some(inbound) = &inbound {
            if creating {
                let snapshot = self
                    .reserve_snapshot(reserved_count + ticket_pages)
                    .unwrap();
                let pages = self.allocate_pages(inbound.pages, lookup.pages.last().copied());
                self.tickets.insert(
                    inbound.key,
                    Ticket {
                        parent: lookup.checkpoint,
                        pages: pages.clone(),
                        snapshot,
                        history: history.clone(),
                        waiters: vec![(handle, fresh_admission)],
                        demand_epoch: 0,
                        role: RetentionRole::Endpoint,
                    },
                );
                ticket = Some(InboundTicket {
                    key: inbound.key,
                    pages,
                    slot: self.snapshot_slot(snapshot),
                });
            } else {
                self.tickets
                    .get_mut(&inbound.key)
                    .unwrap()
                    .waiters
                    .push((handle, fresh_admission));
            }
        }
        let mut reserved_pages = self.allocate_pages(reserved_count, lookup.pages.last().copied());
        reserved_pages.reverse();
        let (phase, prefix, prefix_snapshot, shared_pages) = if inbound.is_some() {
            (RequestPhase::Inbound, None, None, Vec::new())
        } else if lookup.checkpoint.is_some() {
            (
                RequestPhase::Restore,
                lookup.checkpoint,
                lookup.snapshot,
                lookup.pages,
            )
        } else {
            (RequestPhase::Initialize, None, None, Vec::new())
        };
        let mut checkpoints = match accounting {
            Some(accounting) => accounting,
            None => CheckpointAccounting::for_epoch(
                self.cache.new_use_epoch().map_err(|error| (error, None))?,
                consumed as usize,
                spec.prompt.len(),
            ),
        };
        checkpoints.clear_reservations();
        let demand_epoch = checkpoints.demand_epoch;
        if let Some(id) = lookup.checkpoint {
            if fresh_admission {
                self.cache
                    .touch_hit(id, demand_epoch)
                    .map_err(|error| (error, None))?;
            } else {
                self.cache
                    .touch(id, demand_epoch)
                    .map_err(|error| (error, None))?;
            }
        }
        let suppressed_trailing_anchor = self.decide_suppressed_trailing_anchor(
            fresh_admission,
            spec.prompt_logprobs,
            spec.preserve_message_anchor,
            inbound.is_some(),
            &history,
            &spec.message_boundaries,
            spec.prompt.len(),
            lookup.checkpoint,
            lookup.consumed_tokens,
            consumed,
        );
        let message_boundaries = spec.message_boundaries;
        self.slots[slot].generation = generation;
        self.slots[slot].request = Some(LiveRequest {
            image_slot: None,
            conditioned_features: None,
            conditioned_inputs_ready: true,
            conditioned_windows: VecDeque::new(),
            window_snapshot: None,
            window_snapshot_ready: false,
            window_restore: false,
            epoch: 0,
            acceptance: if self.gpu_confidence() {
                speculation::AcceptanceProfile::new(self.capabilities.completion_token_capacity)
            } else {
                speculation::AcceptanceProfile::seeded(
                    self.capabilities.completion_token_capacity, &self.forecasts.population)
            },
            accounting: self.accounting(),
            handle,
            state_slot: StateSlotId((1 + slot * execution_rows) as u32),
            terminal_snapshot: None,
            phase,
            consumed_tokens: consumed,
            generated_tokens: 0,
            prompt_tokens: spec.prompt.len(),
            grammar_constrained: spec.grammar_constrained,
            preserve_message_anchor: spec.preserve_message_anchor,
            suppressed_trailing_anchor,
            prompt_logprobs: spec.prompt_logprobs,
            execution_limit: execution_limit as u64,
            error_code: None,
            history,
            tokens: spec.prompt,
            prefix,
            prefix_tokens: consumed,
            admission_reused_tokens: consumed,
            inbound_reused_tokens: consumed - lookup.consumed_tokens,
            message_boundaries,
            checkpoints,
            anchor_guard: None,
            anchor_promote: AnchorPromoteState::Pending,
            checkpoint_capture: None,
            checkpoint_copy_ns: 0,
            message_snapshot: None,
            prompt_snapshot: None,
            boundary_capture: None,
            prefix_snapshot,
            shared_pages,
            private_pages: Vec::new(),
            reserved_pages,
            max_new_tokens: spec.max_new_tokens,
            scheduled_consumed: consumed,
            deferred_prefill: false,
            last_use: Fence(0),
            pending: 0,
            terminal_snapshot_ready: false,
            vision_patches: VecDeque::new(),
            prefill_spans: Vec::new(),
            growable_output: spec.growable_output,
            preempted: false,
            paused_for_park: false,
            admission_order: self.admissions,
            fresh_admission,
            core_parameters,
        });
        self.admissions += 1;
        if let Some(inbound) = &inbound {
            let request = self.request(handle).map_err(|error| (error, None))?;
            let role = if self.is_request_anchor_endpoint(request, inbound.consumed_tokens) {
                RetentionRole::Anchor
            } else if request
                .message_boundaries
                .binary_search(&(inbound.consumed_tokens as usize))
                .is_ok()
            {
                RetentionRole::Message
            } else {
                RetentionRole::Endpoint
            };
            let ticket = self.tickets.get_mut(&inbound.key).unwrap();
            ticket.demand_epoch = ticket.demand_epoch.max(demand_epoch);
            ticket.role = ticket.role.max(role);
        }
        self.stats.cache_lookups += u64::from(!spec.prompt_logprobs);
        self.stats.cache_hits += u64::from(hit);
        self.stats.reused_tokens += reused;
        if inbound.is_none()
            && let Some(id) = lookup.checkpoint
        {
            self.record_publication(id);
        }
        Ok(Admitted { handle, ticket })
    }

    /// Completes the restore for `key`.
    ///
    /// On success the ticket's pages and snapshot become a GPU checkpoint under
    /// the ticket's ancestor, ready at the completed fence, or return to the free
    /// lists when the cache already holds that key; every waiter is pinned to the
    /// resulting checkpoint and proceeds through `Restore` as a GPU prefix hit,
    /// and the returned list is empty. On failure the ticket's resources return
    /// to the free lists and every waiter is retired immediately, as a cancelled
    /// request that never executed; the returned handles identify them so the
    /// caller can admit them again.
    pub fn finish_inbound(&mut self, key: PrefixKey, success: bool) -> Result<Vec<RequestHandle>> {
        let ticket = self
            .tickets
            .remove(&key)
            .ok_or("no inbound restore is in flight for the supplied prefix key")?;
        if !success {
            return self.fail_ticket(ticket);
        }
        let proposal = Publication {
            parent: ticket.parent,
            consumed_tokens: key.consumed_tokens,
            tail_pages: ticket.pages.clone(),
            snapshot: StateSnapshot {
                id: ticket.snapshot,
                consumed_tokens: key.consumed_tokens,
            },
            ready_after: self.completed,
        };
        let has_fresh_waiter = ticket.waiters.iter().any(|&(_, fresh)| fresh);
        let result = match self.cache.publish_with_retention_with_hit(
            &ticket.history,
            &proposal,
            ticket.role,
            ticket.demand_epoch,
            has_fresh_waiter,
        ) {
            Ok(result) => result,
            Err(error) => {
                self.fail_ticket(ticket)?;
                return Err(error);
            }
        };
        let (id, ready) = match result {
            PublishResult::Created { id, ready } => (id, ready),
            PublishResult::Existing { id, ready } => {
                self.free_pages.extend(ticket.pages.iter().copied());
                self.release_snapshot(ticket.snapshot);
                (id, ready)
            }
        };
        if let Some(parent) = ticket.parent {
            self.cache.unpin(parent)?;
        }
        if !ready {
            // The checkpoint becomes ready at a later fence; the waiters are
            // re-admitted rather than left waiting without a ticket.
            for &(handle, _) in &ticket.waiters {
                self.retire(handle, false)?;
            }
            return Ok(ticket.waiters.into_iter().map(|(handle, _)| handle).collect());
        }
        if matches!(result, PublishResult::Created { .. }) {
            self.stats.snapshot_publications += 1;
            if has_fresh_waiter {
                self.cache.touch_hit(id, ticket.demand_epoch)?;
            } else {
                self.cache.touch(id, ticket.demand_epoch)?;
            }
        }
        self.record_publication(id);
        let snapshot = self.cache.checkpoint(id)?.snapshot();
        let shared_pages = self.cache.page_chain(id)?;
        for (handle, _) in ticket.waiters {
            self.request(handle)?;
            self.cache.pin(id)?;
            let request = self.request_mut(handle)?;
            request.prefix = Some(id);
            request.prefix_tokens = key.consumed_tokens;
            request.prefix_snapshot = Some(snapshot);
            request.shared_pages = shared_pages.clone();
            request.phase = RequestPhase::Restore;
            let reused = request.inbound_reused_tokens;
            self.stats.host_hits += 1;
            self.stats.host_reused_tokens += reused;
        }
        if self.rebind_waiting_prefills_to_checkpoint(id)? > 0 {
            self.refill_reservations()?;
        }
        Ok(Vec::new())
    }

    fn fail_ticket(&mut self, ticket: Ticket) -> Result<Vec<RequestHandle>> {
        self.free_pages.extend(ticket.pages);
        self.release_snapshot(ticket.snapshot);
        if let Some(parent) = ticket.parent {
            self.cache.unpin(parent)?;
        }
        for &(handle, _) in &ticket.waiters {
            self.retire(handle, false)?;
        }
        Ok(ticket.waiters.into_iter().map(|(handle, _)| handle).collect())
    }

    /// Queue GPU-ready checkpoint notifications for an attached host store.
    pub fn enable_publications(&mut self) {
        self.track_publications = true;
    }

    /// GPU-ready checkpoints offered since the previous call, each once and
    /// omitting retired checkpoints. Deferred checkpoints are offered on reuse.
    pub fn take_publications(&mut self) -> Vec<PublishedCheckpoint> {
        std::mem::take(&mut self.publications)
            .into_iter()
            .filter_map(|id| self.publication(id))
            .collect()
    }

    /// Takes all completion refreshes since the previous drain, in retirement order.
    pub fn take_reused(&mut self) -> Vec<PrefixKey> {
        std::mem::take(&mut self.reused)
    }

    pub(crate) fn publication(&self, id: CheckpointId) -> Option<PublishedCheckpoint> {
        let checkpoint = self.cache.checkpoint(id).ok()?;
        let ancestors =
            self.offered_ancestors(checkpoint.parent(), checkpoint.prefix().consumed_tokens)?;
        let parent = ancestors.first().copied();
        let page_tokens = self.capabilities.page_tokens as u64;
        Some(PublishedCheckpoint {
            capture_role: match checkpoint.retention_rank().role {
                RetentionRole::Endpoint => flare_selene::CaptureRole::Endpoint,
                RetentionRole::Message => flare_selene::CaptureRole::Message,
                RetentionRole::Anchor => flare_selene::CaptureRole::Anchor,
            },
            id,
            key: checkpoint.prefix(),
            ancestors,
            bucket: checkpoint.bucket(),
            chain_pages: self.cache.page_chain(id).ok()?,
            tail_pages: (checkpoint.prefix().consumed_tokens / page_tokens
                - parent.map_or(0, |key| key.consumed_tokens / page_tokens))
                as usize,
            slot: self.snapshot_slot(checkpoint.snapshot()),
            prefill_saved_ns: 0,
        })
    }

    fn offered_ancestors(
        &self,
        mut ancestor: Option<CheckpointId>,
        mut below: u64,
    ) -> Option<Vec<PrefixKey>> {
        let mut ancestors = Vec::new();
        while let Some(ancestor_id) = ancestor {
            let node = match self.cache.checkpoint(ancestor_id) {
                Ok(node) => node,
                // Keep a publication that the nearest readable ancestor already permits.
                Err(_) if !ancestors.is_empty() => break,
                Err(_) => return None,
            };
            let key = node.prefix();
            if self.offered_publications.contains(&ancestor_id) && key.consumed_tokens < below {
                below = key.consumed_tokens;
                ancestors.push(key);
                if ancestors.len() == flare_selene::MAX_PUBLISHED_ANCESTORS {
                    break;
                }
            }
            ancestor = node.parent();
        }
        Some(ancestors)
    }

    pub(crate) fn reoffer_publication(&mut self, id: CheckpointId) {
        if !self.publications.contains(&id) {
            if self.offered_publications.remove(&id) {
                self.pending_reoffers.insert(id);
            }
            self.record_publication(id);
        }
    }

    pub(crate) fn submitted_reoffer(&mut self, id: CheckpointId, retry: bool) -> bool {
        if retry {
            self.pending_reoffers.contains(&id)
        } else {
            self.pending_reoffers.remove(&id)
        }
    }

    fn record_publication(&mut self, id: CheckpointId) {
        if !self.track_publications || !self.offered_publications.insert(id) {
            return;
        }
        // Bound queued notifications when the store delays draining them.
        if self.publications.len() >= 2 * self.limits.snapshots as usize {
            self.publications
                .retain(|id| self.cache.checkpoint(*id).is_ok());
        }
        self.publications.push(id);
    }

    fn apply_completion(&mut self, update: CompletionUpdate) -> Vec<CheckpointId> {
        self.stats.snapshot_publications += update.published.len() as u64;
        // Boundary and terminal captures publish already ready, so deferral is decided there.
        for &id in &update.published {
            self.record_publication(id);
        }
        self.free_pages.extend(update.reusable.pages);
        for snapshot in update.reusable.snapshots {
            self.release_snapshot(snapshot);
        }
        update.published
    }

    /// Rebinds already-admitted, unstarted waiting requests in `self.slots` whose
    /// prompt prefix matches a newly GPU-ready checkpoint `id` deeper than their
    /// current prefix.
    ///
    /// When a cold burst of sessions sharing a common prefix (for example a shared
    /// system prompt or tool schema) is admitted before the first session publishes
    /// its prefix checkpoint, every follower would otherwise sit in `self.slots`
    /// with `prefix = None` and recompute the full shared prefix from token 0.
    /// Rebinding unstarted followers (`consumed_tokens == prefix_tokens`,
    /// `scheduled_consumed == prefix_tokens`, `private_pages.is_empty()`, `pending == 0`)
    /// immediately transitions them to `RequestPhase::Restore`, releases their excess
    /// reserved KV pages back to `self.free_pages`, and preserves exact
    /// `prefill + cached == prompt` accounting with zero wasted GPU work.
    ///
    /// Disabled while `coordinated_preemption` (Narrow DP-EP lockstep mode) is active
    /// because rank-local snapshot retention can legitimately differ across ranks after
    /// Wide-to-Narrow transitions and must not diverge slot phases across peers.
    fn rebind_waiting_prefills_to_checkpoint(&mut self, id: CheckpointId) -> Result<usize> {
        if self.coordinated_preemption {
            return Ok(0);
        }
        let checkpoint = match self.cache.checkpoint(id) {
            Ok(cp) => cp,
            Err(_) => return Ok(0),
        };
        if !checkpoint.ready() {
            return Ok(0);
        }
        let key = checkpoint.prefix();
        let new_consumed = key.consumed_tokens;
        if new_consumed == 0 {
            return Ok(0);
        }
        let snapshot = checkpoint.snapshot();
        let page_tokens = self.capabilities.page_tokens as u64;

        let mut matching_slots: Vec<usize> = Vec::new();
        for (slot_idx, entry) in self.slots.iter().enumerate() {
            let Some(request) = entry.request.as_ref() else {
                continue;
            };
            if !request.fresh_admission
                || !matches!(
                    request.phase,
                    RequestPhase::Initialize | RequestPhase::Prefill | RequestPhase::Restore
                )
            {
                continue;
            }
            if request.pending > 0
                || request.last_use > self.completed
                || request.prompt_logprobs
                || request.error_code.is_some()
                || request.preempted
                || request.paused_for_park
                || request.deferred_prefill
                || request.window_restore
                || request.window_snapshot.is_some()
                || request.terminal_snapshot.is_some()
                || request.message_snapshot.is_some()
                || request.prompt_snapshot.is_some()
                || request.boundary_capture.is_some()
                || request.checkpoint_capture.is_some()
                || request.anchor_guard.is_some()
                || request.conditioned_features.is_some()
                || !request.conditioned_windows.is_empty()
                || request.image_slot.is_some()
                || !request.vision_patches.is_empty()
                || !request.private_pages.is_empty()
                || request.consumed_tokens != request.prefix_tokens
                || request.scheduled_consumed != request.prefix_tokens
            {
                continue;
            }
            // Only rebind strict prefixes (`new_consumed < prompt_tokens`) that save at least
            // one full KV page (`page_tokens`), so we never pay a GPU state-restore copy for
            // sub-page crumbs or turn a single-chunk full-prompt prefill into Restore + Resume.
            if new_consumed <= request.prefix_tokens
                || new_consumed >= request.prompt_tokens as u64
                || new_consumed / page_tokens <= request.prefix_tokens / page_tokens
            {
                continue;
            }
            if request.prefill_spans.iter().any(|span| {
                span.start < new_consumed as usize && (new_consumed as usize) < span.end
            }) {
                continue;
            }
            if request.history.key_at(new_consumed) != Some(key) {
                continue;
            }
            let new_reserved = self.admission_pages(
                request.prompt_tokens,
                request.max_new_tokens,
                request.growable_output,
                new_consumed,
            );
            if new_reserved > request.reserved_pages.len()
                || new_reserved + (new_consumed / page_tokens) as usize > self.limits.pages as usize
            {
                continue;
            }
            matching_slots.push(slot_idx);
        }
        if matching_slots.is_empty() {
            return Ok(0);
        }
        let shared_pages = self.cache.page_chain(id)?;
        let mut rebound = 0usize;
        for slot_idx in matching_slots {
            let Some(request) = self.slots[slot_idx].request.as_ref() else {
                continue;
            };
            let old_prefix = request.prefix;
            let old_consumed = request.prefix_tokens;
            let old_inbound = request.inbound_reused_tokens;
            let demand_epoch = request.checkpoints.demand_epoch;
            let prompt_tokens = request.prompt_tokens;
            let new_reserved = self.admission_pages(
                request.prompt_tokens,
                request.max_new_tokens,
                request.growable_output,
                new_consumed,
            );
            self.cache.pin(id)?;
            if let Some(old_id) = old_prefix {
                self.cache.unpin(old_id)?;
            }
            self.cache.touch_hit(id, demand_epoch)?;

            let request = self.slots[slot_idx].request.as_mut().unwrap();
            let excess = request.reserved_pages.len().saturating_sub(new_reserved);
            for _ in 0..excess {
                if let Some(page) = request.reserved_pages.pop() {
                    self.free_pages.insert(page);
                }
            }
            request.phase = RequestPhase::Restore;
            request.prefix = Some(id);
            request.prefix_tokens = new_consumed;
            request.prefix_snapshot = Some(snapshot);
            request.shared_pages = shared_pages.clone();
            request.consumed_tokens = new_consumed;
            request.scheduled_consumed = new_consumed;
            request.admission_reused_tokens = new_consumed;
            request.checkpoints = CheckpointAccounting::for_epoch(
                demand_epoch,
                new_consumed as usize,
                prompt_tokens,
            );
            request.epoch = request.epoch.wrapping_add(1);

            let newly_hit = old_prefix.is_none() && old_inbound == 0;
            let reused_delta = new_consumed.saturating_sub(old_consumed);
            self.stats.cache_hits += u64::from(newly_hit);
            self.stats.reused_tokens += reused_delta;
            rebound += 1;
        }
        Ok(rebound)
    }

    /// Pins a GPU-ready checkpoint for the worker's copy-out; eviction and
    /// compaction skip it until `unpin_checkpoint`.
    pub fn pin_checkpoint(&mut self, id: CheckpointId) -> Result<()> {
        self.cache.pin(id)
    }

    pub fn unpin_checkpoint(&mut self, id: CheckpointId) -> Result<()> {
        self.cache.unpin(id)?;
        self.pinned_eviction_pressure = false;
        Ok(())
    }

    pub(crate) fn has_pinned_checkpoints(&self) -> bool {
        self.cache.has_pins()
    }

    pub(crate) fn has_pinned_eviction_pressure(&self) -> bool {
        self.cache.has_pins() && (self.pinned_eviction_pressure || self.has_starved_request())
    }

    pub fn record_host_lookup(&mut self) {
        self.stats.host_lookups += 1;
    }

    /// Keep model-declared bidirectional spans inside one prefill submission.
    pub fn set_prefill_spans(
        &mut self,
        handle: RequestHandle,
        spans: &[std::ops::Range<usize>],
    ) -> Result<()> {
        let capacity = self.limits.prefill_chunk_size;
        let request = self.request_mut(handle)?;
        if request.last_use != Fence(0)
            || !request.prefill_spans.is_empty()
            || spans.windows(2).any(|p| p[0].end > p[1].start)
            || spans.iter().any(|s| {
                s.start >= s.end
                    || s.end > request.prompt_tokens
                    || s.end - s.start > capacity
                    || (s.start < request.consumed_tokens as usize
                        && (request.consumed_tokens as usize) < s.end)

            })
        {
            return Err("invalid atomic prefill spans or prefix boundary".into());
        }
        request.prefill_spans.extend_from_slice(spans);
        Ok(())
    }

    #[cfg(any(feature = "server", test))]
    pub(crate) fn conditioned_inputs_ready(
        &mut self,
        handle: RequestHandle,
        ready: bool,
    ) -> Result<()> {
        let request = self.request_mut(handle)?;
        request.conditioned_inputs_ready = ready;
        request.epoch += 1;
        Ok(())
    }

    /// Maps immutable prompt feature indices into the compact execution arena.
    #[cfg(test)]
    pub(crate) fn set_conditioned_features(
        &mut self,
        handle: RequestHandle,
        ranges: &[std::ops::Range<usize>],
    ) -> Result<()> {
        let request = self.request_mut(handle)?;
        if request.last_use != Fence(0)
            || request.conditioned_features.is_some()
            || ranges.iter().any(|range| range.is_empty())
            || ranges.windows(2).any(|pair| pair[0].end > pair[1].start)
        {
            return Err("invalid conditioned feature execution ranges".into());
        }
        request.conditioned_features = Some(ranges.to_vec());
        Ok(())
    }

    /// Partitions ordered `(index, input)` pairs into contiguous `inputs` index ranges
    /// whose total feature count fits within `capacity`, paired with each window's
    /// `prefill_end` (`next_window.token_span.start`, or `prompt_tokens` for the last).
    #[cfg(any(feature = "server", test))]
    fn partition_conditioned_windows<'a>(
        inputs: impl IntoIterator<Item = (usize, &'a ConditionedInput)>,
        capacity: usize,
        prompt_tokens: usize,
    ) -> Vec<(std::ops::Range<usize>, usize)> {
        if capacity == 0 {
            return Vec::new();
        }
        let mut windows: Vec<(std::ops::Range<usize>, usize)> = Vec::new();
        let mut features = 0usize;
        for (index, input) in inputs {
            if windows.is_empty() || features + input.feature_range.len() > capacity {
                if let Some(previous) = windows.last_mut() {
                    previous.1 = input.token_span.start;
                }
                windows.push((index..index, prompt_tokens));
                features = 0;
            }
            windows.last_mut().unwrap().0.end = index + 1;
            features += input.feature_range.len();
        }
        windows
    }

    /// Prefill window boundaries enforced by `set_conditioned_inputs` for a prompt of
    /// `prompt_tokens` starting at `consumed` tokens.
    #[cfg(any(feature = "server", test))]
    pub(crate) fn conditioned_window_ends(
        &self,
        prompt_tokens: usize,
        consumed: usize,
        inputs: &[ConditionedInput],
    ) -> Vec<usize> {
        let mut ends: Vec<usize> = Self::partition_conditioned_windows(
            inputs
                .iter()
                .enumerate()
                .filter(|(_, input)| input.token_span.end > consumed),
            self.capabilities.vision.features_per_request,
            prompt_tokens,
        )
        .into_iter()
        .map(|(_, prefill_end)| prefill_end)
        .collect();
        ends.sort_unstable();
        ends.dedup();
        ends
    }

    #[cfg(any(feature = "server", test))]
    pub(crate) fn set_conditioned_inputs(
        &mut self,
        handle: RequestHandle,
        inputs: &[ConditionedInput],
    ) -> Result<()> {
        let maximum = self
            .capabilities
            .vision
            .patch_capacities
            .last()
            .copied()
            .unwrap_or(0);
        let capacity = self.capabilities.vision.features_per_request;
        let merge = self.capabilities.vision.patches_per_feature;
        let request = self.request(handle)?;
        if request.last_use != Fence(0)
            || request.conditioned_features.is_some()
            || inputs.windows(2).any(|pair| {
                pair[0].token_span.end > pair[1].token_span.start
                    || pair[0].feature_range.end > pair[1].feature_range.start
            })
            || inputs.iter().any(|input| {
                input.token_span.is_empty()
                    || input.token_span.end > request.prompt_tokens
                    || input.token_span.end <= request.consumed_tokens as usize
                    || input.feature_range.is_empty()
                    || input.feature_range.len() > capacity
                    || input.patches == 0
                    || input.patches > maximum
                    || merge == 0
                    || input.patches % merge != 0
                    || input.feature_range.len() != input.patches / merge
            })
        {
            return Err("conditioned inputs violate prompt or prepared vision geometry".into());
        }
        let windows: VecDeque<ConditionedWindow> = Self::partition_conditioned_windows(
            inputs.iter().enumerate(),
            capacity,
            request.prompt_tokens,
        )
        .into_iter()
        .map(|(range, prefill_end)| ConditionedWindow {
            token_start: inputs[range.start].token_span.start,
            prefill_end,
            features: inputs[range.clone()]
                .iter()
                .map(|input| input.feature_range.clone())
                .collect(),
            patches: inputs[range.clone()]
                .iter()
                .map(|input| input.patches)
                .collect(),
            inputs: range,
        })
        .collect();
        if windows.iter().any(|window| request.prefill_spans.iter().any(|span| {
            (span.start < window.token_start && window.token_start < span.end)
                || (span.start < window.prefill_end && window.prefill_end < span.end)
        })) {
            return Err("conditioned input windows cannot split atomic prefill spans".into());
        }
        if handle
            .generation
            .checked_add(windows.len().saturating_sub(1) as u64)
            .is_none_or(|generation| generation > i64::MAX as u64)
        {
            return Err("request generation cannot cover its conditioned input windows".into());
        }
        if let Some(window) = windows.front() {
            self.set_vision_images(handle, &window.patches.iter().copied().collect::<Vec<_>>())?;
        }
        if windows.len() > 1 {
            // Unsubmitted page reservations may be rebound around the snapshot's backing pages.
            let pages = std::mem::take(&mut self.request_mut(handle)?.reserved_pages);
            let count = pages.len();
            self.free_pages.extend(pages);
            let resources = self.ensure_resources(count, 1);
            let snapshot = if resources.is_ok() {
                self.reserve_snapshot(count)
            } else {
                None
            };
            let mut reserved = self.allocate_pages(count, None);
            reserved.reverse();
            self.request_mut(handle)?.reserved_pages = reserved;
            if let Err(error) = resources {
                let cache = self.cache.stats();
                let mut prefix = self.request(handle)?.prefix;
                let mut own_checkpoints = 0;
                let mut exclusive_prefix = true;
                while let Some(id) = prefix {
                    let checkpoint = self.cache.checkpoint(id)?;
                    exclusive_prefix &= checkpoint.pin_count() == 1;
                    own_checkpoints += 1;
                    prefix = checkpoint.parent();
                }
                let quiescent = exclusive_prefix
                    && cache.published_checkpoints == own_checkpoints
                    && cache.pending_checkpoints == 0
                    && cache.retired_pages == 0
                    && cache.retired_snapshots == 0
                    && self.slots.iter().filter(|slot| slot.request.is_some()).count() == 1
                    && self.tickets.is_empty()
                    && self.submissions.is_empty()
                    && self.retired.is_empty();
                if quiescent {
                    return Err(crate::Error::admission(
                        crate::AdmissionError::Context,
                        "request pages and a conditioned input checkpoint exceed prepared storage",
                    ));
                }
                return Err(error);
            }
            self.request_mut(handle)?.window_snapshot =
                Some(snapshot.ok_or("conditioned input window lacks reserved snapshot storage")?);
        }
        let request = self.request_mut(handle)?;
        request.conditioned_features = Some(
            windows
                .front()
                .map_or_else(Vec::new, |window| window.features.clone()),
        );
        request.conditioned_inputs_ready = inputs.is_empty();
        request.checkpoints.retain_window_ends(windows.iter().map(|window| window.prefill_end));
        request.conditioned_windows = windows;
        Ok(())
    }

    #[cfg(any(feature = "server", test))]
    pub(crate) fn resume_conditioned_window(
        &mut self,
        handle: RequestHandle,
    ) -> Result<RequestHandle> {
        let request = self.request(handle)?;
        if !request.window_snapshot_ready
            || request.window_snapshot.is_none()
            || request.pending != 0
            || request.last_use > self.completed
            || request.generated_tokens != 0
            || request.conditioned_windows.len() < 2
            || request.boundary_capture.is_some()
        {
            return Err("conditioned window restore requires a completed private checkpoint before generation".into());
        }
        let generation = handle
            .generation
            .checked_add(1)
            .filter(|generation| *generation <= i64::MAX as u64)
            .ok_or("request generation exhausted")?;
        self.slots[handle.slot as usize].generation = generation;
        let next_handle = RequestHandle {
            slot: handle.slot,
            generation,
        };
        let request = self.request_mut(handle)?;
        request.handle = next_handle;
        request.conditioned_windows.pop_front();
        let window = request.conditioned_windows.front().unwrap();
        request.conditioned_features = Some(window.features.clone());
        request.vision_patches = window.patches.clone();
        request.conditioned_inputs_ready = false;
        request.window_snapshot_ready = false;
        request.window_restore = true;
        request.phase = RequestPhase::Restore;
        Ok(next_handle)
    }

    pub fn set_vision_images(&mut self, handle: RequestHandle, patches: &[usize]) -> Result<()> {
        let vision = &self.capabilities.vision;
        let maximum = *vision
            .patch_capacities
            .last()
            .ok_or("vision is unsupported")?;
        let maximum_features = vision.features_per_request;
        let merge = vision.patches_per_feature;
        if patches.iter().try_fold(0usize, |total, count| total.checked_add(count / merge))
            .is_none_or(|total| total > maximum_features)
        {
            return Err("images exceed prepared feature storage".into());
        }
        let request = self.request_mut(handle)?;
        if request.last_use != Fence(0)
            || !request.vision_patches.is_empty()
            || request.image_slot.is_some()
            || patches.is_empty()
            || patches
                .iter()
                .any(|count| *count == 0 || *count > maximum || *count % merge != 0)
        {
            return Err("vision images must be assigned once before request initialization".into());
        }
        let slot = self.free_image_slots.pop_first().ok_or_else(|| crate::Error::admission(
            crate::AdmissionError::Capacity, "image feature slots are occupied or awaiting GPU retirement"))?;
        let request = self.request_mut(handle)?;
        request.image_slot = Some(slot);
        request.vision_patches.extend(patches.iter().copied());
        Ok(())
    }

    /// Plans one operation without submitting GPU work or reserving new pages.
    pub fn plan(&self) -> Option<ScheduledPlan> {
        self.select_plan()
    }

    fn speculative_tokens(&self, request: &LiveRequest, width: usize) -> usize {
        self.speculative_tokens_with_grammar(request, width, 0)
    }

    pub(super) fn speculative_tokens_with_grammar(
        &self,
        request: &LiveRequest,
        width: usize,
        grammar_width: usize,
    ) -> usize {
        let context = self.limits.max_sequence_tokens - request.scheduled_consumed as usize;
        let output = (request.max_new_tokens - request.generated_tokens) as usize;
        let output = output.saturating_sub(self.pending_ceiling(request));
        let proposal = if request.grammar_constrained {
            grammar_width.max(1)
        } else {
            width
        };
        width.min(context).min(output).min(proposal)
    }

    pub(super) fn speculative_tokens_for_shape(
        &self,
        request: &LiveRequest,
        batch: usize,
        drafts: usize,
        width: usize,
        packed: usize,
    ) -> usize {
        let grammar_width = self.packed_grammar_width_for_shape(batch, drafts, width, packed);
        self.speculative_tokens_with_grammar(
            request,
            width.min(drafts.saturating_add(1)),
            grammar_width,
        )
    }

    fn grammar_token_cap_for_shape(
        &self,
        request: &LiveRequest,
        batch: usize,
        drafts: usize,
        width: usize,
        packed: usize,
    ) -> usize {
        if request.grammar_constrained {
            self.packed_grammar_width_for_shape(batch, drafts, width, packed)
                .max(1)
        } else {
            usize::MAX
        }
    }

    /// Promotes any reserved KV pages required for `plan`'s token horizon into each
    /// active request's live page table before a non-committing split proposal phase runs.
    /// Updates `plan`'s frozen epochs for lanes whose reservations were promoted so the
    /// subsequent [`Self::commit`] for the paired verification phase succeeds with zero
    /// remaining unpromoted pages.
    pub fn prepare_step_pages(&mut self, plan: &mut ScheduledPlan) -> Result<()> {
        if !Arc::ptr_eq(&plan.owner, &self.plan_owner) {
            return Err("execution plan belongs to another scheduler".into());
        }
        debug_assert!(plan.step.lanes.len() <= REQUEST_LANES);
        let mut needed = [(0u16, 0u32); REQUEST_LANES];
        let mut needed_len = 0usize;
        for (row, (lane, epoch)) in plan.step.lanes.iter().zip(&plan.epochs).enumerate() {
            let request = self.request(lane.request)?;
            if request.epoch != *epoch {
                return Err("execution plan has stale request state".into());
            }
            let through = lane
                .start_position
                .checked_add(lane.tokens as u64)
                .ok_or("consumed token overflow")?;
            if through > self.limits.max_sequence_tokens as u64 {
                return Err("scheduled request exceeds sequence capacity".into());
            }
            let pages = self.pages_through(request, through);
            if pages > request.reserved_pages.len() {
                return Err("scheduled step exceeds the request's reserved page budget".into());
            }
            if pages > 0 {
                needed[needed_len] = (row as u16, pages as u32);
                needed_len += 1;
            }
        }
        for &(row_u16, pages_u32) in &needed[..needed_len] {
            let row = usize::from(row_u16);
            let handle = plan.step.lanes[row].request;
            let request = self.request_mut(handle)?;
            for _ in 0..pages_u32 {
                let page = request.reserved_pages.pop().unwrap();
                request.private_pages.push(page);
            }
            plan.epochs[row] = request.epoch;
        }
        Ok(())
    }

    /// Retargets a planned speculative step to a phase-2 split verification graph shape
    /// chosen after inspecting phase-1 proposal confidence.
    pub fn retarget_split_verify(
        &self,
        plan: &ScheduledPlan,
        batch_capacity: usize,
        draft_tokens: usize,
        packed_token_capacity: usize,
    ) -> Result<ScheduledPlan> {
        self.retarget_split_verify_inner(
            plan,
            batch_capacity,
            draft_tokens,
            packed_token_capacity,
            None,
        )
    }

    /// Retargets a planned speculative step to a phase-2 split verification graph shape using
    /// fleet-agreed per-lane token lengths broadcast across lockstep Narrow DP-EP ranks,
    /// avoiding rank-local timing/cost recomputation under host prefix allocation.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn retarget_split_verify_locked(
        &self,
        plan: &ScheduledPlan,
        batch_capacity: usize,
        draft_tokens: usize,
        packed_token_capacity: usize,
        agreed_lane_tokens: &[usize],
    ) -> Result<ScheduledPlan> {
        self.retarget_split_verify_inner(
            plan,
            batch_capacity,
            draft_tokens,
            packed_token_capacity,
            Some(agreed_lane_tokens),
        )
    }

    fn retarget_split_verify_inner(
        &self,
        plan: &ScheduledPlan,
        batch_capacity: usize,
        draft_tokens: usize,
        packed_token_capacity: usize,
        agreed_lane_tokens: Option<&[usize]>,
    ) -> Result<ScheduledPlan> {
        if !Arc::ptr_eq(&plan.owner, &self.plan_owner) {
            return Err("execution plan belongs to another scheduler".into());
        }
        if plan.step.kind != GraphKind::Speculative || plan.step.token_capacity <= 1 {
            return Err("split verification retarget requires a speculative step".into());
        }
        if plan.step.lanes.is_empty() || plan.step.lanes.len() > batch_capacity {
            return Err("split verification batch capacity does not cover planned lanes".into());
        }
        let mut step = plan.step.clone();
        step.batch_capacity = batch_capacity;
        step.draft_tokens = draft_tokens;
        step.packed_token_capacity = packed_token_capacity;
        step.requires_feedback = true;
        let max_lane_tokens = step.token_capacity.min(draft_tokens.saturating_add(1));
        let gpu_alloc = self.gpu_prefix_allocation(
            batch_capacity,
            draft_tokens,
            step.token_capacity,
            packed_token_capacity,
        );
        if let Some(agreed_lengths) = agreed_lane_tokens {
            if agreed_lengths.len() != step.lanes.len() {
                return Err(
                    "agreed split verification lane length count differs from planned lanes".into(),
                );
            }
            for (lane, &agreed) in step.lanes.iter_mut().zip(agreed_lengths) {
                let request = self.request(lane.request)?;
                let grammar_cap = self.grammar_token_cap_for_shape(
                    request,
                    batch_capacity,
                    draft_tokens,
                    step.token_capacity,
                    packed_token_capacity,
                );
                let ceiling = lane.tokens.min(max_lane_tokens).min(grammar_cap);
                if agreed == 0 || agreed > ceiling {
                    return Err(
                        "agreed split verification lane length exceeds planned bounds".into(),
                    );
                }
                lane.tokens = agreed;
            }
            if !gpu_alloc {
                let total = step
                    .lanes
                    .iter()
                    .try_fold(0usize, |sum, lane| sum.checked_add(lane.tokens))
                    .ok_or("agreed split verification lane length sum overflow")?;
                if total > packed_token_capacity {
                    return Err(
                        "agreed split verification lane lengths exceed packed token capacity"
                            .into(),
                    );
                }
            }
        } else {
            for lane in &mut step.lanes {
                let request = self.request(lane.request)?;
                let grammar_cap = self.grammar_token_cap_for_shape(
                    request,
                    batch_capacity,
                    draft_tokens,
                    step.token_capacity,
                    packed_token_capacity,
                );
                lane.tokens = lane.tokens.min(max_lane_tokens).min(grammar_cap).max(1);
            }
            if !gpu_alloc {
                let mut mask = LaneMask::EMPTY;
                for lane in &step.lanes {
                    mask.insert(lane.request.slot as usize);
                }
                let lengths = self.round_lengths_optimistic(
                    mask,
                    batch_capacity,
                    draft_tokens,
                    step.token_capacity,
                    packed_token_capacity,
                    false,
                );
                for lane in &mut step.lanes {
                    let request = self.request(lane.request)?;
                    let grammar_cap = self.grammar_token_cap_for_shape(
                        request,
                        batch_capacity,
                        draft_tokens,
                        step.token_capacity,
                        packed_token_capacity,
                    );
                    lane.tokens = lane
                        .tokens
                        .min(lengths[lane.request.slot as usize])
                        .min(max_lane_tokens)
                        .min(grammar_cap)
                        .max(1);
                }
            }
        }
        step.validate_mixed()?;
        let old_key = cost::Key::from_step(&plan.step);
        let new_key = cost::Key::from_step(&step);
        let duration_ns = self
            .costs
            .duration_key(new_key)
            .ok_or("split verification shape is absent from the prepared graph catalog")?;
        let origin = if new_key == old_key {
            plan.origin
        } else {
            PlanOrigin::Ordinary
        };
        Ok(ScheduledPlan {
            owner: plan.owner.clone(),
            step,
            epochs: plan.epochs.clone(),
            estimated_duration_ns: duration_ns,
            selection_value_rate: plan.selection_value_rate,
            selection_log_scale: plan.selection_log_scale,
            origin,
            selected_cost: self.selected_cost(new_key),
            checkpoint_plans: plan.checkpoint_plans.clone(),
            cold_seed_prefill: plan.cold_seed_prefill,
        })
    }

    /// Records resource use before enqueueing the matching GPU operation.
    /// A CUDA submission failure requires stream drain before retirement can advance.
    pub fn commit(&mut self, plan: &ScheduledPlan, fence: Fence) -> Result<()> {
        if !Arc::ptr_eq(&plan.owner, &self.plan_owner) {
            return Err("execution plan belongs to another scheduler".into());
        }
        let step = &plan.step;
        step.validate_mixed()?;
        if matches!(step.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
            && step.batch_capacity >= 2
        {
            let lane_limit = self.packed_prefill_query_limit(
                step.kind,
                step.batch_capacity,
                step.token_capacity,
                step.packed_token_capacity,
            );
            if step.lanes.iter().any(|lane| lane.tokens > lane_limit) {
                return Err("packed prefill lane exceeds per-request query limit".into());
            }
        }
        if fence <= self.submitted || fence.0 > i64::MAX as u64 {
            return Err("submission fences must increase within int64 range".into());
        }
        let key = cost::Key::from_step(step);
        let observed_at_ns = self.costs.observation(key).and_then(|(_, observed, _)| observed);
        let origin = match plan.origin {
            PlanOrigin::Ordinary if observed_at_ns.is_none() => PlanOrigin::Discovery,
            origin => origin,
        };
        self.refresh.validate(origin)?;
        if origin.is_acceptance()
            && (self.speculative_fixed_width.is_some() || step.token_capacity <= 1
                || !matches!(step.kind, GraphKind::Speculative | GraphKind::Mixed)) {
            return Err("acceptance learning requires an adaptive speculative choice".into());
        }
        if let PlanOrigin::RefreshStart(target) = origin {
            if self.costs.duration_key(target).is_none_or(|duration| duration == 0) || self.costs.is_fresh(target) {
                return Err("refresh target must have a stale measured cost".into());
            }
            if target != key {
                return Err("refresh must execute its physical target".into());
            }
        }
        let feedback = self.plan_requires_feedback(plan);
        let empty_queue = self.plan_requires_empty_queue(plan);
        if self.submissions.len() >= 2
            || (empty_queue && !self.submissions.is_empty())
            || self.submissions.values().any(|step| step.requires_feedback)
        {
            return Err("submission window or feedback barrier is full".into());
        }
        if !self.submission_window_available(plan.estimated_duration_ns) {
            return Err("in-flight execution requires completion feedback".into());
        }
        for (lane, epoch) in step.lanes.iter().zip(&plan.epochs) {
            if self.request(lane.request)?.epoch != *epoch {
                return Err("execution plan has stale request state".into());
            }
        }
        if step.lanes.len() > step.batch_capacity {
            return Err("scheduled step exceeds batch capacity".into());
        }
        debug_assert!(step.lanes.len() <= REQUEST_LANES);
        let mut needed = [(0u32, 0u64); REQUEST_LANES];
        let mut lane_mask = LaneMask::EMPTY;
        for (row, lane) in step.lanes.iter().enumerate() {
            let request = self.request(lane.request)?;
            lane_mask.insert(lane.request.slot as usize);
            let through = lane
                .start_position
                .checked_add(lane.tokens as u64)
                .ok_or("consumed token overflow")?;
            if through > self.limits.max_sequence_tokens as u64 {
                return Err("scheduled request exceeds sequence capacity".into());
            }
            let pages = self.pages_through(request, through);
            if pages > request.reserved_pages.len() {
                return Err("scheduled step exceeds the request's reserved page budget".into());
            }
            let next_consumed_ceiling = lane.start_position
                .checked_add(step.lane_advance_ceiling(lane) as u64)
                .ok_or("consumed token overflow")?;
            needed[row] = (pages as u32, next_consumed_ceiling);
        }
        let expected_lengths = (step.kind == GraphKind::Speculative && self.gpu_prefix_allocation(step.batch_capacity,
            step.draft_tokens, step.token_capacity, step.packed_token_capacity)).then(|| {
            self.estimated_round_lengths(lane_mask, step.batch_capacity, step.draft_tokens, step.token_capacity, step.packed_token_capacity, false)
        });
        let mut expected_tokens = self
            .submission_expected_tokens_pool
            .pop()
            .unwrap_or_else(|| vec![0.0; self.slots.len()]);
        if expected_tokens.len() != self.slots.len() {
            expected_tokens.clear();
            expected_tokens.resize(self.slots.len(), 0.0);
        }
        debug_assert!(expected_tokens.iter().all(|&v| v == 0.0));
        for (row, lane) in step.lanes.iter().enumerate() {
            let slot = lane.request.slot as usize;
            expected_tokens[slot] = if step.lane_kind(row) == GraphKind::Speculative {
                self.expected_speculative_tokens(self.request(lane.request).unwrap(), expected_lengths.as_ref().map_or(lane.tokens, |lengths| lengths[slot]))
            } else if matches!(step.lane_kind(row), GraphKind::Decode | GraphKind::Resume) { 1.0 }
            else if step.lane_kind(row).is_prefill() { lane.tokens as f64 } else { 0.0 };
        }
        let mut participants = self
            .submission_participants_pool
            .pop()
            .unwrap_or_else(|| vec![None; self.slots.len()]);
        let participants_mask = self.service_participants_into(&mut participants);
        let submitted_timing = SubmittedTiming {
            retained_ns: plan.selected_cost.retained_ns,
            observed_at_ns: plan.selected_cost.observed_at_ns,
            freshness: plan.selected_cost.freshness,
            origin: match origin {
                PlanOrigin::Ordinary => TimingOrigin::Ordinary,
                PlanOrigin::Discovery => TimingOrigin::Discovery,
                PlanOrigin::AcceptanceStart(_) => TimingOrigin::Acceptance,
                _ => TimingOrigin::Refresh,
            },
            credit_ns: if origin.is_acceptance() { self.refresh.acceptance_credit_ns } else { self.refresh.credit_ns }, commit_ns: self.now_ns,
            selected_at_ns: plan.selected_cost.selected_at_ns,
            refresh_episode: match origin {
                PlanOrigin::RefreshStart(_) | PlanOrigin::AcceptanceStart(_) => Some(fence.0),
                _ => None,
            },
        };
        if self.limits.snapshots > 0 {
            let pub_gen = self.stats.snapshot_publications;
            for lane in &step.lanes {
                let req = self.request(lane.request)?;
                let skip = if req.consumed_tokens < req.prompt_tokens as u64 {
                    false
                } else {
                    match req.anchor_promote {
                        AnchorPromoteState::Promoted(id) => self.cache.checkpoint(id).is_ok(),
                        AnchorPromoteState::AbsentAtPubGen(g) => g == pub_gen,
                        AnchorPromoteState::Pending => false,
                    }
                };
                if !skip {
                    self.promote_request_anchor(lane.request)?;
                    let req = self.request(lane.request)?;
                    if req.consumed_tokens >= req.prompt_tokens as u64 {
                        let next_state = match self
                            .request_anchor_endpoint(req)
                            .and_then(|anchor| req.history.key_at(anchor as u64))
                            .and_then(|key| self.cache.ready_by_prefix(&key))
                        {
                            Some(id) => AnchorPromoteState::Promoted(id),
                            None => AnchorPromoteState::AbsentAtPubGen(pub_gen),
                        };
                        self.slots[lane.request.slot as usize]
                            .request
                            .as_mut()
                            .unwrap()
                            .anchor_promote = next_state;
                    }
                }
            }
        }
        self.commit_checkpoint_plans(&plan.checkpoint_plans, fence)?;
        self.commit_checkpoint_copies(step)?;
        let non_terminal_prefill = self.is_non_terminal_prefill_step(
            step.kind,
            step.batch_capacity,
            step.token_capacity,
            step.packed_token_capacity,
        );
        {
            let mut rate_cache = self.service_rate_cache.borrow_mut();
            for lane in &step.lanes {
                rate_cache.invalidate_slot(lane.request.slot as usize);
            }
        }
        for (row, lane) in step.lanes.iter().enumerate() {
            let (pages_u32, next_consumed_ceiling) = needed[row];
            let pages = pages_u32 as usize;
            let request = self.request_mut(lane.request)?;
            if pages > 0 {
                request.private_pages.reserve(pages);
                for _ in 0..pages {
                    request
                        .private_pages
                        .push(request.reserved_pages.pop().unwrap());
                }
            }
            request.scheduled_consumed = next_consumed_ceiling;
            if non_terminal_prefill {
                request.deferred_prefill = true;
            }
            request.last_use = fence;
            request.pending += 1;
            if let Some(prefix) = request.prefix {
                self.cache.mark_used(prefix, fence)?;
            }
        }
        self.submitted = fence;
        if step.kind == GraphKind::TerminalPrefill {
            self.terminal_prefill_steps = self.terminal_prefill_steps.wrapping_add(1);
        }
        self.refresh.commit(origin, fence, step);
        self.costs.record_attempt(key);
        if let PlanOrigin::RefreshStart(target) = origin {
            self.costs.record_attempt(target);
        }
        let cold_seed_prefill = plan.cold_seed_prefill;
        let expected_finish_ns = self
            .now_ns
            .saturating_add(self.window_remaining().unwrap_or(0))
            .saturating_add(plan.estimated_duration_ns);
        self.submissions.insert(
            fence,
            Submission {
                step: ScheduledStep { requires_feedback: feedback, ..step.clone() },
                lane_mask,
                expected_finish_ns,
                estimated_duration_ns: plan.estimated_duration_ns,
                participants,
                participants_mask,
                expected_tokens,
                origin,
                timing: submitted_timing,
                cold_seed_prefill,
            },
        );
        Ok(())
    }

    pub fn complete(
        &mut self,
        fence: Fence,
        records: &[CompletionRecord],
        timing: crate::execution::ExecutionTiming,
    ) -> Result<Vec<GeneratedToken>> {
        self.complete_with_survival(fence, records, timing, None)
    }

    pub fn complete_with_survival(
        &mut self,
        fence: Fence,
        records: &[CompletionRecord],
        timing: crate::execution::ExecutionTiming,
        survival: Option<&[Vec<f32>]>,
    ) -> Result<Vec<GeneratedToken>> {
        if self.submissions.get(&fence).is_some_and(|s| s.kind == GraphKind::Speculative && s.draft_tokens > 0
            && self.gpu_prefix_allocation(s.batch_capacity, s.draft_tokens, s.token_capacity, s.packed_token_capacity)) {
            return Err("speculative round completion requires its terminal confidence sidecar".into());
        }
        self.complete_inner(fence, records, timing, survival, None)
    }

    pub fn complete_packed_round(
        &mut self,
        fence: Fence,
        records: &[CompletionRecord],
        timing: crate::execution::ExecutionTiming,
        confidence: &[Vec<f32>],
    ) -> Result<Vec<GeneratedToken>> {
        self.complete_packed_round_with_survival(fence, records, timing, confidence, None)
    }

    pub fn complete_packed_round_with_survival(
        &mut self,
        fence: Fence,
        records: &[CompletionRecord],
        timing: crate::execution::ExecutionTiming,
        confidence: &[Vec<f32>],
        survival: Option<&[Vec<f32>]>,
    ) -> Result<Vec<GeneratedToken>> {
        let step = self.submissions.get(&fence)
            .ok_or("speculative round completion has no submission")?.step.clone();
        if step.kind != GraphKind::Speculative || step.packed_token_capacity == 0 || confidence.len() < step.batch_capacity
            || confidence.iter().any(|row| row.len() != self.capabilities.completion_token_capacity - 1)
            || step.lanes.iter().enumerate().any(|(row, _)| confidence[row][..step.draft_tokens]
                .iter().any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))) {
            return Err("invalid speculative round confidence sidecar".into());
        }
        self.complete_inner(fence, records, timing, survival, Some(confidence))
    }

    fn complete_inner(
        &mut self,
        fence: Fence,
        records: &[CompletionRecord],
        timing: crate::execution::ExecutionTiming,
        survival: Option<&[Vec<f32>]>,
        confidence: Option<&[Vec<f32>]>,
    ) -> Result<Vec<GeneratedToken>> {
        if records.len() < self.limits.request_capacity() || records.len() > REQUEST_LANES {
            return Err("completion does not cover the prepared request capacity".into());
        }
        if let Some(survival) = survival {
            crate::execution::validate_speculative_survival(survival, records)?;
        }
        if self.submissions.first_key_value().map(|(next, _)| *next) != Some(fence) {
            return Err("completion fence must match the oldest submitted step".into());
        }
        let step = self.submissions.get(&fence).unwrap();
        if records
            .iter()
            .enumerate()
            .any(|(slot, record)| record.status != 0 && !step.lane_mask.contains(slot))
        {
            return Err(
                "completion contains an active physical slot outside the submitted lanes".into(),
            );
        }
        // Validate every live lane before committing any completion state.
        if step.kind == GraphKind::Speculative && step.packed_token_capacity != 0 {
            let mut physical = 0usize;
            for lane in &step.lanes {
                let record = &records[lane.request.slot as usize];
                record.validate_vector()?;
                let vector = record.vector.as_ref().ok_or("speculative round completion requires a token vector")?;
                if record.status != 0 && record.status != 3 {
                    let offered = usize::try_from(vector.offered_drafts)
                        .map_err(|_| "negative speculative prefix offer")?;
                    if offered >= lane.tokens || vector.verification_width != step.token_capacity as i64 {
                        return Err("speculative round completion exceeds its frozen lane ceiling".into());
                    }
                    if record.status == 2 && vector.emitted_count == 0 {
                        if offered != 0 {
                            return Err("finished speculative no-op cannot offer draft positions".into());
                        }
                    } else {
                        physical = physical.checked_add(offered + 1).ok_or("speculative row count overflow")?;
                    }
                }
            }
            if physical > step.packed_token_capacity {
                return Err("speculative round completion exceeds its physical row budget".into());
            }
        }
        let mut total_generated = 0usize;
        for (row, lane) in step.lanes.iter().enumerate() {
            let kind = step.lane_kind(row);
            records[lane.request.slot as usize].validate_vector()?;
            let Ok(request) = self.request(lane.request) else {
                continue;
            };
            if matches!(
                kind,
                GraphKind::Init
                    | GraphKind::Restore
                    | GraphKind::Snapshot
                    | GraphKind::Vision
            ) {
                let record = &records[lane.request.slot as usize];
                if !(1..=3).contains(&record.status)
                    || record.generation != lane.request.generation as i64
                    || record.submission_sequence != fence.0 as i64
                    || (record.status != 3
                        && (record.consumed_tokens != request.consumed_tokens as i64
                            || record.generated_tokens != request.generated_tokens as i64
                            || record.token_id != -1
                            || record.vector.as_ref().is_some_and(|v| v.emitted_count != 0)))
                {
                    return Err(
                        "state-transfer completion is inactive or has mismatched generation, sequence or counters".into(),
                    );
                }
                continue;
            }
            let record = &records[lane.request.slot as usize];
            if let Some(survival) = survival {
                let observed = if matches!(kind, GraphKind::Speculative) && record.status != 3 {
                    let vector = record.vector.as_ref().ok_or("speculative survival requires a completion vector")?;
                    let offered = vector.offered_drafts as usize;
                    if vector.emitted_count > vector.accepted_drafts { offered }
                    else { vector.accepted_drafts as usize }
                } else { 0 };
                if survival[lane.request.slot as usize].iter().enumerate()
                    .any(|(depth, p)| (*p != -1.0) != (depth < observed)) {
                    return Err("speculative survival does not match the observed logical prefix".into());
                }
            }
            let emitted = record.generated_tokens - request.generated_tokens as i64;
            let width = if matches!(kind, GraphKind::Speculative) {
                step.token_capacity as i64
            } else {
                1
            };
            if let Some(vector) = record.vector.as_ref() {
                if vector.emitted_count != emitted
                    || (matches!(kind, GraphKind::Speculative)
                        && (vector.verification_width != width
                            || record.consumed_tokens - request.consumed_tokens as i64 != emitted))
                {
                    return Err("token vector does not match committed request progress".into());
                }
            } else if matches!(kind, GraphKind::Speculative) {
                return Err("speculative completion requires a token vector".into());
            }
            if record.generation != lane.request.generation as i64
                || record.submission_sequence != fence.0 as i64
                || !(1..=3).contains(&record.status)
                || record.consumed_tokens < request.consumed_tokens as i64
                || record.consumed_tokens as u64 > lane.start_position + lane.tokens as u64
                || record.generated_tokens < request.generated_tokens as i64
                || record.generated_tokens > request.generated_tokens as i64 + width
                || (kind == GraphKind::Decode && record.status != 3
                    && record.consumed_tokens - request.consumed_tokens as i64 != emitted)
                || (matches!(kind, GraphKind::Decode | GraphKind::Speculative)
                    && (record.consumed_tokens - request.consumed_tokens as i64 > lane.tokens as i64
                        || record.generated_tokens - request.generated_tokens as i64 > lane.tokens as i64))
                || record.generated_tokens > request.max_new_tokens as i64
                || (record.status == 1
                    && !matches!(kind, GraphKind::Speculative)
                    && record.consumed_tokens as u64 != lane.start_position + lane.tokens as u64)
                || (record.status == 1
                    && matches!(
                        kind,
                        GraphKind::Decode
                            | GraphKind::Speculative
                            | GraphKind::Resume
                    )
                    && record.generated_tokens == request.generated_tokens as i64)
                || (record.status == 1
                    && matches!(
                        request.phase,
                        RequestPhase::Finishing | RequestPhase::Snapshot
                    ))
                || (record.generated_tokens > request.generated_tokens as i64
                    && u32::try_from(record.token_id).is_err())
            {
                return Err(
                    "completion counters, generation or token do not match the live request".into(),
                );
            }
            total_generated += emitted as usize;
        }
        self.refresh.validate_completion(step.origin, timing)?;
        let mut submission = self.submissions.remove(&fence).unwrap();
        self.refresh.complete(submission.origin, timing);
        self.observe_execution(&submission.step, timing);
        if submission.cold_seed_prefill
            && !self.costs.has_measured_prefill_peer(submission.step.kind)
        {
            self.costs.arm_cold_seed_backoff(submission.step.kind);
        }
        let step = submission.step;
        let now_ns = self.now_ns;
        // One population update per round: this path for host estimates, `observe_packed_forecasts` for GPU confidence.
        let gpu_confidence = self.gpu_confidence();
        let host_population = !gpu_confidence;
        let collect_calibration = confidence.is_some() && gpu_confidence;
        let mut calibration = Vec::new();
        let mut useful_tokens = [0u64; REQUEST_LANES];
        let mut generated = Vec::with_capacity(total_generated);
        let mut boundaries = Vec::new();
        let mut captures = Vec::new();
        let mut window_snapshots = Vec::new();
        for (row, lane) in step.lanes.iter().enumerate() {
            let kind = step.lane_kind(row);
            let record = &records[lane.request.slot as usize];
            if matches!(
                kind,
                GraphKind::Init
                    | GraphKind::Restore
                    | GraphKind::Snapshot
                    | GraphKind::Vision
            ) {
                let Ok(request) = self.request_mut(lane.request) else {
                    continue;
                };
                let was_terminal_cleanup =
                    kind == GraphKind::Snapshot && policy::terminal_cleanup(request);
                request.pending -= 1;
                if record.status == 3 {
                    request.error_code = Some(record.error_code);
                    request.terminal_snapshot_ready = false;
                    request.phase = RequestPhase::Finishing;
                    if self.snapshot_discovery == Some(lane.request) {
                        self.snapshot_discovery = None;
                    }
                } else if kind == GraphKind::Snapshot {
                    if request.boundary_capture.is_some() {
                        boundaries.push(lane.request);
                    } else {
                        request.terminal_snapshot_ready = true;
                        request.phase = RequestPhase::Finishing;
                        self.stats.checkpoint_endpoint_captures += 1;
                        if self.snapshot_discovery == Some(lane.request) {
                            self.snapshot_discovery = None;
                        }
                    }
                } else {
                    if kind == GraphKind::Vision {
                        request.vision_patches.pop_front();
                    }
                    if kind == GraphKind::Restore && request.window_restore {
                        request.window_restore = false;
                        if request.conditioned_windows.len() == 1 {
                            window_snapshots.extend(request.window_snapshot.take());
                        }
                    }
                    request.phase = request.prompt_phase();
                }
                if was_terminal_cleanup {
                    self.costs.clear_cold_seed_backoff();
                }
                continue;
            }
            let (finished, prefill, output, preserve_first_output_wait) =
                match self.request(lane.request) {
                    Ok(request) => {
                        let finished = record.status == 3
                            || ((record.status >= 2
                                || record.generated_tokens == request.max_new_tokens as i64)
                                && record.consumed_tokens >= request.prompt_tokens as i64);
                        let prefill = if kind.is_prefill() {
                            record.consumed_tokens as u64 - request.consumed_tokens
                        } else {
                            0
                        };
                        let output =
                            (record.generated_tokens - request.generated_tokens as i64) as u32;
                        let preserve = self.preserves_first_output_wait(
                            kind, request, record, finished, prefill, output,
                        );
                        (finished, prefill, output, preserve)
                    }
                    Err(_) => continue,
                };
            let slot_idx = lane.request.slot as usize;
            let request = self.slots[slot_idx].request.as_mut().unwrap();
            debug_assert_eq!(request.handle, lane.request);
            request.epoch = request
                .epoch
                .checked_add(1)
                .ok_or("request epoch exhausted")?;
            request.pending -= 1;
            if matches!(kind, GraphKind::Speculative)
                && record.status != 3
            {
                let vector = record.vector.as_ref().unwrap();
                let offered = vector.offered_drafts as usize;
                let survival = survival.map(|rows| rows[slot_idx].as_slice());
                request.acceptance.observe(
                    record.generated_tokens as u32,
                    offered,
                    vector.accepted_drafts as usize,
                    vector.emitted_count > vector.accepted_drafts,
                    survival,
                );
                // The population and GPU confidence calibration learn from the exact
                // offered, determined prefix outcomes that update the request's profile.
                if host_population || collect_calibration {
                    const INLINE_POP_DEPTHS: usize = 16;
                    let mut row_pop_stack = [(0usize, 0.0f64); INLINE_POP_DEPTHS];
                    let mut row_pop_len = 0usize;
                    let mut row_pop_overflow = Vec::new();
                    for (depth, realized) in speculation::observed_prefixes(
                        offered,
                        vector.accepted_drafts as usize,
                        vector.emitted_count > vector.accepted_drafts,
                        survival,
                    ) {
                        if host_population {
                            if row_pop_overflow.is_empty() && row_pop_len < INLINE_POP_DEPTHS {
                                row_pop_stack[row_pop_len] = (depth, realized);
                                row_pop_len += 1;
                            } else {
                                if row_pop_overflow.is_empty() {
                                    row_pop_overflow
                                        .extend_from_slice(&row_pop_stack[..row_pop_len]);
                                }
                                row_pop_overflow.push((depth, realized));
                            }
                        }
                        if collect_calibration {
                            calibration.push((row, depth, realized));
                        }
                    }
                    if host_population {
                        if !row_pop_overflow.is_empty() {
                            self.forecasts.observe_population_row(&row_pop_overflow);
                        } else if row_pop_len > 0 {
                            self.forecasts
                                .observe_population_row(&row_pop_stack[..row_pop_len]);
                        }
                    }
                }
            }
            if record.status == 3 {
                request.error_code = Some(record.error_code);
            }
            if record.status != 3 {
                request
                    .accounting
                    .credit(prefill, output, now_ns, preserve_first_output_wait);
                useful_tokens[slot_idx] = prefill + u64::from(output);
            }
            if kind == GraphKind::TerminalPrefill && record.status != 3 {
                request.deferred_prefill = false;
            }
            request.consumed_tokens = record.consumed_tokens as u64;
            if record.generated_tokens > request.generated_tokens as i64 {
                request.accounting.pending_publication_fence = Some(fence);
                let count = (record.generated_tokens - request.generated_tokens as i64) as usize;
                const INLINE_EMIT_TOKENS: usize = 16;
                if count <= INLINE_EMIT_TOKENS {
                    let mut batch = [0u32; INLINE_EMIT_TOKENS];
                    for (index, dst) in batch[..count].iter_mut().enumerate() {
                        let token = record
                            .vector
                            .as_ref()
                            .map_or(record.token_id, |v| v.tokens[index])
                            as u32;
                        *dst = token;
                        generated.push(GeneratedToken {
                            request: lane.request,
                            token,
                            finished: finished && index + 1 == count,
                        });
                    }
                    request.history.append(&batch[..count], &[])?;
                    request.tokens.extend_from_slice(&batch[..count]);
                    request.generated_tokens += count as u32;
                } else {
                    for index in 0..count {
                        let token = record
                            .vector
                            .as_ref()
                            .map_or(record.token_id, |v| v.tokens[index])
                            as u32;
                        request.history.append(&[token], &[])?;
                        request.tokens.push(token);
                        request.generated_tokens += 1;
                        generated.push(GeneratedToken {
                            request: lane.request,
                            token,
                            finished: finished && index + 1 == count,
                        });
                    }
                }
            }
            request.phase = if finished {
                if request.consumed_tokens > request.prefix_tokens
                    && request.error_code.is_none()
                    && !request.deferred_prefill
                    && !(request.preserve_message_anchor
                        && request.consumed_tokens > request.prompt_tokens as u64)
                {
                    RequestPhase::Snapshot
                } else {
                    RequestPhase::Finishing
                }
            } else if request.consumed_tokens < request.prompt_tokens as u64 {
                RequestPhase::Prefill
            } else if request.generated_tokens == 0 {
                RequestPhase::Resume
            } else {
                RequestPhase::Decode
            };
            if request.phase == RequestPhase::Snapshot {
                request.accounting.terminal_since_ns.get_or_insert(now_ns);
            }
            if kind.is_prefill() && request.error_code.is_none() {
                let endpoint = request.consumed_tokens;
                if !finished
                    && request.conditioned_windows.len() > 1
                    && request.vision_patches.is_empty()
                    && request.conditioned_windows.front().is_some_and(|window| endpoint as usize == window.prefill_end)
                {
                    captures.push((
                        lane.request,
                        Some(BoundaryKind::ConditionedWindow),
                        endpoint,
                        RequestPhase::Restore,
                    ));
                    continue;
                }
                if !finished && request.consumed_tokens < request.prompt_tokens as u64 {
                    request.phase = request.prompt_phase();
                }
                if !request.deferred_prefill
                    && let Some(capture) = request.checkpoint_capture
                    && capture.fence == fence
                    && capture.endpoint == endpoint
                {
                    let kind = if endpoint == request.prompt_tokens as u64 { BoundaryKind::Prompt } else { BoundaryKind::Message };
                    captures.push((lane.request, Some(kind), endpoint, request.phase));
                }
            }
            if request.phase == RequestPhase::Snapshot
                && request.pending == 0
                && request.terminal_snapshot.is_none()
                && captures.last().is_none_or(|c| c.0 != lane.request)
            {
                captures.push((lane.request, None, request.consumed_tokens, RequestPhase::Finishing));
            }
            if request.pending == 0 {
                request.scheduled_consumed = request.consumed_tokens;
            }
        }
        if let Some(confidence) = confidence {
            self.observe_packed_forecasts(&step, records, confidence, &calibration);
        }
        if self.submissions.is_empty() {
            for lane in &step.lanes {
                if let Ok(request) = self.request_mut(lane.request) {
                    request.scheduled_consumed = request.consumed_tokens;
                }
            }
        } else {
            // Accumulate remaining in-flight advance ceilings per slot in O(|remaining lanes|)
            // instead of scanning every remaining submission per completed lane (O(N^2)).
            let pending_by_slot = self.pending_by_slot_ceilings();
            for lane in &step.lanes {
                let slot = lane.request.slot as usize;
                #[cfg(debug_assertions)]
                if self.request(lane.request).is_ok() {
                    debug_assert_eq!(
                        pending_by_slot[slot],
                        self.pending_token_ceiling(lane.request) as u64
                    );
                }
                if let Ok(request) = self.request_mut(lane.request) {
                    request.scheduled_consumed =
                        request.consumed_tokens.saturating_add(pending_by_slot[slot]);
                }
            }
        }
        self.advance_retirement(fence)?;
        for snapshot in window_snapshots {
            self.release_snapshot(snapshot);
        }
        for handle in boundaries {
            self.publish_boundary(handle)?;
        }
        let useful_slice = &useful_tokens[..self.slots.len()];
        self.credit_checkpoint_decode(&step, useful_slice, &generated, timing);
        for (handle, kind, endpoint, resume) in captures {
            if matches!(resume, RequestPhase::Snapshot | RequestPhase::Finishing) {
                let request = self.request_mut(handle)?;
                if request.pending == 0 {
                    let unused = std::mem::take(&mut request.reserved_pages);
                    self.free_pages.extend(unused);
                }
            }
            let armed = if matches!(kind, Some(BoundaryKind::ConditionedWindow)) { None }
                else { self.request_mut(handle)?.checkpoint_capture.take() };
            let snapshot = if matches!(kind, Some(BoundaryKind::ConditionedWindow)) {
                self.request(handle)?.window_snapshot
            } else if let Some(capture) = armed {
                if self.checkpoint_copy_allowed(handle, capture)? {
                    self.request_mut(handle)?.checkpoint_copy_ns = capture.copy_ns;
                    Some(capture.snapshot)
                } else {
                    self.request_mut(handle)?.checkpoints.refund_copy(capture.copy_ns);
                    self.release_snapshot(capture.snapshot);
                    None
                }
            } else if kind.is_none() { self.allocate_terminal_capture(handle)? } else { None };
            let request = self.request_mut(handle)?;
            if let Some(snapshot) = snapshot {
                if let Some(kind) = kind {
                    match kind {
                        BoundaryKind::Message => request.message_snapshot = Some(snapshot),
                        BoundaryKind::Prompt => request.prompt_snapshot = Some(snapshot),
                        BoundaryKind::ConditionedWindow => {}
                    }
                    request.boundary_capture = Some(BoundaryCapture {
                        kind,
                        snapshot,
                        consumed_tokens: endpoint,
                        resume,
                        role: armed.map_or(RetentionRole::Endpoint, |capture| capture.role),
                    });
                } else {
                    request.terminal_snapshot = Some(snapshot);
                }
                request.phase = RequestPhase::Snapshot;
                // A capture whose resume retires the request starts terminal retirement; mid-request
                // boundary captures resume generation and must leave the start time at EOS.
                if matches!(resume, RequestPhase::Snapshot | RequestPhase::Finishing) {
                    request.accounting.terminal_since_ns.get_or_insert(now_ns);
                }
            } else if request.phase == RequestPhase::Snapshot {
                request.phase = RequestPhase::Finishing;
            }
        }
        for lane in &step.lanes {
            let release = self.request_mut(lane.request).ok().and_then(|request| {
                let capture = request.checkpoint_capture?;
                if capture.fence > fence {
                    return None;
                }
                request.checkpoint_capture = None;
                request.checkpoints.refund_copy(capture.copy_ns);
                Some(capture)
            });
            if let Some(capture) = release { self.release_snapshot(capture.snapshot); }
        }
        self.observe_service(
            fence,
            &submission.participants,
            submission.participants_mask,
            &useful_tokens[..self.slots.len()],
            timing,
        );
        for slot in policy::bits(submission.participants_mask) {
            submission.participants[slot] = None;
        }
        if self.submission_participants_pool.len() < 2 {
            self.submission_participants_pool
                .push(submission.participants);
        }
        for slot in policy::bits(submission.lane_mask) {
            submission.expected_tokens[slot] = 0.0;
        }
        if self.submission_expected_tokens_pool.len() < 2 {
            self.submission_expected_tokens_pool
                .push(submission.expected_tokens);
        }
        self.refill_reservations()?;
        Ok(generated)
    }

    fn publish_boundary(&mut self, handle: RequestHandle) -> Result<()> {
        let slot_idx = handle.slot as usize;
        let (
            capture,
            proposal,
            suppressed_raw_anchor,
            prompt_tokens,
            preserve_message_anchor,
            raw_anchor,
            admission_reused_tokens,
            demand_epoch,
        ) = {
            let request = self.request(handle)?;
            let capture = request.boundary_capture.ok_or("missing boundary capture")?;
            if matches!(capture.kind, BoundaryKind::ConditionedWindow) {
                let request = self.request_mut(handle)?;
                request.boundary_capture = None;
                request.window_snapshot_ready = true;
                request.phase = RequestPhase::Restore;
                return Ok(());
            }
            let pages = capture.consumed_tokens as usize / self.capabilities.page_tokens
                - request.prefix_tokens as usize / self.capabilities.page_tokens;
            let proposal = Publication {
                parent: request.prefix,
                consumed_tokens: capture.consumed_tokens,
                tail_pages: request.private_pages[..pages].to_vec(),
                snapshot: StateSnapshot {
                    id: capture.snapshot,
                    consumed_tokens: capture.consumed_tokens,
                },
                ready_after: request.last_use,
            };
            (
                capture,
                proposal,
                request.suppressed_trailing_anchor,
                request.prompt_tokens as u64,
                request.preserve_message_anchor,
                request.checkpoint_anchor() as u64,
                request.admission_reused_tokens,
                request.checkpoints.demand_epoch,
            )
        };
        let pages = proposal.tail_pages.len();
        let result = {
            let history = &self.slots[slot_idx]
                .request
                .as_ref()
                .expect("validated live request slot")
                .history;
            self.cache
                .publish_with_retention(history, &proposal, capture.role, demand_epoch)?
        };
        if capture.consumed_tokens == prompt_tokens
            && let Some(published_id) = match result {
                PublishResult::Created { id, ready: true }
                | PublishResult::Existing { id, ready: true } => Some(id),
                _ => None,
            }
        {
            if let Some(raw_anchor) = suppressed_raw_anchor
                && let Some(skipped_key) = self.slots[slot_idx]
                    .request
                    .as_ref()
                    .expect("validated live request slot")
                    .history
                    .key_at(raw_anchor as u64)
            {
                self.trailing_anchor_gate
                    .record_suppressed(published_id, skipped_key, prompt_tokens);
            } else if preserve_message_anchor
                && capture.role == RetentionRole::Endpoint
                && admission_reused_tokens < raw_anchor
                && raw_anchor < prompt_tokens
                && prompt_tokens.saturating_sub(raw_anchor) < self.capabilities.page_tokens as u64
                && let Some(parent_id) = proposal.parent
                && let Ok(parent) = self.cache.checkpoint(parent_id)
                && parent.retention_rank().role == RetentionRole::Anchor
                && parent.prefix().consumed_tokens == raw_anchor
            {
                self.trailing_anchor_gate.record_probed_anchor(parent_id);
            }
        }
        if let PublishResult::Created { id, ready } = result {
            if !ready {
                return Err("completed boundary copy was not GPU-ready".into());
            }
            self.record_publication(id);
            self.cache.pin(id)?;
            if let Some(parent) = self.request(handle)?.prefix {
                self.cache.unpin(parent)?;
            }
            let request = self.request_mut(handle)?;
            request
                .shared_pages
                .extend(request.private_pages.drain(..pages));
            request.prefix = Some(id);
            request.prefix_tokens = capture.consumed_tokens;
            request.prefix_snapshot = Some(capture.snapshot);
            request.anchor_promote = AnchorPromoteState::Pending;
            self.stats.snapshot_publications += 1;
        } else {
            if let PublishResult::Existing { id, ready: true } = result {
                self.reoffer_publication(id);
            }
            self.release_snapshot(capture.snapshot);
            if let PublishResult::Existing { id, ready: true } = result
                && matches!(capture.resume, RequestPhase::Snapshot | RequestPhase::Finishing)
            {
                self.cache.pin(id)?;
                if let Some(parent) = self.request(handle)?.prefix { self.cache.unpin(parent)?; }
                let snapshot = self.cache.checkpoint(id)?.snapshot();
                let shared_pages = self.cache.page_chain(id)?;
                let request = self.request_mut(handle)?;
                request.prefix = Some(id);
                request.prefix_tokens = capture.consumed_tokens;
                request.prefix_snapshot = Some(snapshot);
                request.shared_pages = shared_pages;
                request.anchor_promote = AnchorPromoteState::Pending;
            }
        }
        match capture.role {
            RetentionRole::Anchor => self.stats.checkpoint_anchor_captures += 1,
            RetentionRole::Message => self.stats.checkpoint_message_captures += 1,
            RetentionRole::Endpoint => self.stats.checkpoint_endpoint_captures += 1,
        }
        match capture.kind {
            BoundaryKind::Message => self.stats.message_checkpoints += 1,
            BoundaryKind::Prompt => self.stats.prompt_checkpoints += 1,
            BoundaryKind::ConditionedWindow => unreachable!(),
        }
        let request = self.request_mut(handle)?;
        match capture.kind {
            BoundaryKind::Message => request.message_snapshot = None,
            BoundaryKind::Prompt => request.prompt_snapshot = None,
            BoundaryKind::ConditionedWindow => unreachable!(),
        }
        request.boundary_capture = None;
        request.phase = if capture.resume == RequestPhase::Snapshot {
            RequestPhase::Finishing
        } else {
            capture.resume
        };
        if let PublishResult::Created { id, ready: true } | PublishResult::Existing { id, ready: true } =
            result
        {
            let _ = self.rebind_waiting_prefills_to_checkpoint(id)?;
        }
        Ok(())
    }

    fn advance_retirement(&mut self, fence: Fence) -> Result<()> {
        let update = self.cache.advance_completed(fence)?;
        let became_ready = self.apply_completion(update);
        self.completed = fence;
        if self.retired.iter().any(|r| r.through <= fence) {
            let mut retired = std::mem::take(&mut self.retired);
            let mut write = 0usize;
            for read in 0..retired.len() {
                if retired[read].through <= fence {
                    if let Some(slot) = retired[read].image_slot {
                        self.free_image_slots.insert(slot);
                    }
                    self.free_pages
                        .extend(std::mem::take(&mut retired[read].pages));
                    for snapshot in retired[read].snapshots.into_iter().flatten() {
                        self.release_snapshot(snapshot);
                    }
                    self.slots[retired[read].slot].retiring = false;
                } else {
                    if write != read {
                        retired.swap(write, read);
                    }
                    write += 1;
                }
            }
            retired.truncate(write);
            self.retired = retired;
        }
        for id in became_ready {
            let _ = self.rebind_waiting_prefills_to_checkpoint(id)?;
        }
        Ok(())
    }

    /// Toggles device-side grammar enforcement for an active request with no pending GPU work.
    pub fn set_grammar_constrained(
        &mut self,
        handle: RequestHandle,
        constrained: bool,
    ) -> Result<()> {
        let request = self.request(handle)?;
        if request.pending != 0
            || matches!(request.phase, RequestPhase::Inbound | RequestPhase::Finishing)
            || (request.phase == RequestPhase::Snapshot && request.boundary_capture.is_none())
        {
            return Err(
                "grammar constraint mode requires a live request with no pending GPU work".into(),
            );
        }
        self.request_mut(handle)?.grammar_constrained = constrained;
        Ok(())
    }

    /// Pauses a request with pending GPU work from receiving additional steps while its
    /// in-flight frame drains for a checkpoint-preserving park.
    pub fn pause_for_park(&mut self, handle: RequestHandle) -> Result<()> {
        let request = self.request(handle)?;
        if request.pending == 0
            || matches!(request.phase, RequestPhase::Inbound | RequestPhase::Finishing)
        {
            return Err("pausing for park requires an active request with pending GPU work".into());
        }
        self.request_mut(handle)?.paused_for_park = true;
        Ok(())
    }

    /// Transitions a live request with no pending GPU work to terminal checkpoint publication
    /// so the runtime can park and readmit it without discarding KV or recurrent state.
    pub fn finish_for_park(&mut self, handle: RequestHandle) -> Result<()> {
        let request = self.request(handle)?;
        if request.pending != 0 || request.phase == RequestPhase::Inbound {
            return Err(
                "finishing for park requires a live request with no pending GPU work".into(),
            );
        }
        if let Some(capture) = request.boundary_capture
            && matches!(capture.kind, BoundaryKind::ConditionedWindow)
        {
            return Err("cannot park during a conditioned-window boundary capture".into());
        }
        let now_ns = self.now_ns;
        let phase = request.phase;
        let has_boundary = request.boundary_capture.is_some();
        let has_terminal = request.terminal_snapshot.is_some();
        self.request_mut(handle)?.paused_for_park = false;
        match phase {
            RequestPhase::Finishing => Ok(()),
            RequestPhase::Snapshot if has_boundary => {
                let request = self.request_mut(handle)?;
                request.boundary_capture.as_mut().unwrap().resume = RequestPhase::Finishing;
                request.accounting.terminal_since_ns.get_or_insert(now_ns);
                Ok(())
            }
            RequestPhase::Snapshot if has_terminal => Ok(()),
            _ => self.finish_early(handle, false),
        }
    }

    /// Cancels scheduling immediately; resources remain reserved through last GPU use.
    pub fn cancel(&mut self, handle: RequestHandle) -> Result<()> {
        self.retire(handle, false).map(|_| ())
    }

    /// Publishes an immutable terminal snapshot after all writes have completed.
    pub fn finish(&mut self, handle: RequestHandle) -> Result<Option<CheckpointId>> {
        let request = self.request(handle)?;
        if request.phase != RequestPhase::Finishing || request.last_use > self.completed {
            return Err("terminal checkpoint publication requires a finished request and completed GPU writes".into());
        }
        self.retire(handle, true)
    }

    /// Releases live ownership after the executor confirms both streams drained.
    /// Unconfirmed shutdown leaves every live resource and pending fence intact.
    /// Inbound tickets are dropped with their resources; the host store has
    /// drained its transfers before this point.
    pub fn release_after_shutdown(&mut self, shutdown: &Shutdown) -> Result<()> {
        if !shutdown.drained {
            return Err("cannot release request resources before confirmed CUDA drain".into());
        }
        for ticket in std::mem::take(&mut self.tickets).into_values() {
            self.fail_ticket(ticket)?;
        }
        let handles: Vec<_> = self
            .slots
            .iter()
            .filter_map(|slot| slot.request.as_ref().map(|request| request.handle))
            .collect();
        for handle in handles {
            self.cancel(handle)?;
        }
        self.submissions.clear();
        self.pending_delivery_mask = LaneMask::EMPTY;
        self.refresh.abort();
        self.advance_retirement(self.submitted)
    }

    fn retire(&mut self, handle: RequestHandle, publish: bool) -> Result<Option<CheckpointId>> {
        if self.snapshot_discovery == Some(handle) {
            self.snapshot_discovery = None;
        }
        if self.request(handle)?.phase == RequestPhase::Inbound {
            for ticket in self.tickets.values_mut() {
                ticket.waiters.retain(|(waiter, _)| *waiter != handle);
            }
        }
        let slot_idx = handle.slot as usize;
        let (publication, refresh_recency, prefix, demand_epoch) = {
            let request = self.request(handle)?;
            let publication = (publish && request.terminal_snapshot_ready).then(|| Publication {
                parent: request.prefix,
                consumed_tokens: request.consumed_tokens,
                tail_pages: request.private_pages[..(request.consumed_tokens as usize
                    / self.capabilities.page_tokens
                    - request.prefix_tokens as usize / self.capabilities.page_tokens)]
                    .to_vec(),
                snapshot: StateSnapshot {
                    id: request
                        .terminal_snapshot
                        .expect("completed terminal snapshot owns a destination"),
                    consumed_tokens: request.consumed_tokens,
                },
                ready_after: request.last_use,
            });
            let refresh_recency = !request.preempted
                && request.error_code.is_none()
                && (publish
                    || request.consumed_tokens > request.admission_reused_tokens
                    || request.generated_tokens > 0);
            (
                publication,
                refresh_recency,
                request.prefix,
                request.checkpoints.demand_epoch,
            )
        };
        let result = match &publication {
            Some(proposal) => {
                let history = &self.slots[slot_idx]
                    .request
                    .as_ref()
                    .expect("validated live request slot")
                    .history;
                Some(self.cache.publish_with_retention(
                    history,
                    proposal,
                    RetentionRole::Endpoint,
                    demand_epoch,
                )?)
            }
            None => None,
        };
        // Completed work is conversation activity, including a client stop after progress.
        // Preemption and cancellation before inference must not advance cache recency.
        if refresh_recency && let Some(id) = result.map(PublishResult::id).or(prefix) {
            let epoch = self.cache.new_use_epoch()?;
            self.cache.touch(id, epoch)?;
            // Duplicate publication can retain a different parent than the request's prefix.
            let parent = if result.is_some() {
                self.cache.checkpoint(id)?.parent()
            } else {
                None
            };
            if let Some(parent) = parent {
                self.cache.touch(parent, epoch)?;
            }
            if self.track_publications {
                if let Some(parent) = parent {
                    self.reused.push(self.cache.checkpoint(parent)?.prefix());
                }
                self.reused.push(self.cache.checkpoint(id)?.prefix());
            }
        }
        let mut request = self.slots[slot_idx].request.take().unwrap();
        if request.error_code.is_none() {
            let first_boundary_tokens =
                request.message_boundaries.first().copied().unwrap_or(0) as u64;
            let promoted = request.admission_reused_tokens > first_boundary_tokens
                && request.admission_reused_tokens >= HASH_BLOCK_TOKENS as u64;
            self.prefix_history_cache
                .borrow_mut()
                .insert_owned_history(request.history, &request.message_boundaries, promoted);
        }
        if let Some(guard) = request.anchor_guard.take() { self.release_snapshot(guard); }
        let mut snapshot = request.terminal_snapshot;
        if matches!(result, Some(PublishResult::Created { .. })) {
            if let Some(PublishResult::Created { ready: true, .. }) = result {
                self.stats.snapshot_publications += 1;
            }
            request
                .private_pages
                .drain(..publication.as_ref().unwrap().tail_pages.len());
            snapshot = None;
        }
        if let Some(prefix) = request.prefix {
            if !publish || request.error_code.is_some() {
                self.record_publication(prefix);
            }
            self.cache.unpin(prefix)?;
        }
        if request.preempted
            && let Some(
                PublishResult::Created { id, ready: true }
                | PublishResult::Existing { id, ready: true },
            ) = result
        {
            self.record_publication(id);
        }
        self.slots[handle.slot as usize].retiring = true;
        request.private_pages.extend(request.reserved_pages);
        self.retired.push(RetiredRequest {
            image_slot: request.image_slot,
            pages: request.private_pages,
            snapshots: [
                snapshot,
                request.message_snapshot,
                request.prompt_snapshot,
                request.window_snapshot,
                request.checkpoint_capture.map(|capture| capture.snapshot),
            ],
            slot: handle.slot as usize,
            through: request.last_use,
        });
        self.advance_retirement(self.completed)?;
        if let Some(
            PublishResult::Created { id, ready: true }
            | PublishResult::Existing { id, ready: true },
        ) = result
        {
            let _ = self.rebind_waiting_prefills_to_checkpoint(id)?;
        }
        self.refill_reservations()?;
        Ok(result.map(PublishResult::id).or(request.prefix))
    }
}

const SEED_CACHE_MIN_ENTRIES: usize = 64;
const SEED_CACHE_MAX_ENTRIES: usize = 2_048;
const SEED_CACHE_ENTRIES_PER_SLOT: usize = 4;
const SEED_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;
const SEED_CACHE_PROTECTED_NUM: usize = 3;
const SEED_CACHE_PROTECTED_DEN: usize = 4;
const SEED_CACHE_ADMISSION_MIN_NEW_BLOCKS: usize = 4;
const SEED_TIER_PROBATIONARY: usize = 0;
const SEED_TIER_PROTECTED: usize = 1;
const SEED_NONE_SLOT: u32 = u32::MAX;

#[inline]
fn seed_splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn seed_process_salt() -> u64 {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    static SALT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SALT.get_or_init(|| {
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u64(0x9e37_79b9_7f4a_7c15);
        hasher.finish() | 1
    })
}

#[derive(Clone, Copy)]
struct SeedFastU64BuildHasher {
    salt: u64,
}

impl SeedFastU64BuildHasher {
    fn new(salt: u64) -> Self {
        Self { salt }
    }
}

struct SeedFastU64Hasher {
    state: u64,
}

impl std::hash::Hasher for SeedFastU64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.state
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.state;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.state = h;
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.state = seed_splitmix64(self.state ^ value);
    }
}

impl std::hash::BuildHasher for SeedFastU64BuildHasher {
    type Hasher = SeedFastU64Hasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        SeedFastU64Hasher { state: self.salt }
    }
}

#[inline]
fn hash_seed_block_key(
    salt: u64,
    root_digest: [u8; 16],
    block_idx: usize,
    block_tokens: &[u32],
) -> u64 {
    debug_assert_eq!(block_tokens.len(), HASH_BLOCK_TOKENS);
    let r0 = u64::from_le_bytes(root_digest[..8].try_into().unwrap());
    let r1 = u64::from_le_bytes(root_digest[8..16].try_into().unwrap());
    let mut acc = salt ^ r0 ^ r1.rotate_left(29) ^ seed_splitmix64(block_idx as u64);
    for pair in block_tokens.chunks_exact(2) {
        let word = u64::from(pair[0]) | (u64::from(pair[1]) << 32);
        acc = (acc ^ word).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        acc = acc.rotate_left(27);
    }
    seed_splitmix64(acc)
}

#[inline]
fn common_aligned_prefix_blocks(a: &[u32], b: &[u32], max_blocks: usize) -> usize {
    let limit_tokens = max_blocks * HASH_BLOCK_TOKENS;
    debug_assert!(a.len() >= limit_tokens && b.len() >= limit_tokens);
    const CHUNK_BLOCKS: usize = 4;
    const CHUNK_TOKENS: usize = CHUNK_BLOCKS * HASH_BLOCK_TOKENS;
    let mut block = 0usize;
    let mut offset = 0usize;
    while block + CHUNK_BLOCKS <= max_blocks {
        if a[offset..offset + CHUNK_TOKENS] != b[offset..offset + CHUNK_TOKENS] {
            break;
        }
        block += CHUNK_BLOCKS;
        offset += CHUNK_TOKENS;
    }
    while block < max_blocks {
        if a[offset..offset + HASH_BLOCK_TOKENS] != b[offset..offset + HASH_BLOCK_TOKENS] {
            break;
        }
        block += 1;
        offset += HASH_BLOCK_TOKENS;
    }
    block
}

fn push_unique_desc<const N: usize>(buf: &mut [usize; N], len: &mut usize, value: usize) {
    if buf[..*len].contains(&value) || *len >= N {
        return;
    }
    let pos = buf[..*len].partition_point(|&existing| existing > value);
    let mut idx = *len;
    while idx > pos {
        buf[idx] = buf[idx - 1];
        idx -= 1;
    }
    buf[pos] = value;
    *len += 1;
}

/// Collects up to 6 distinct aligned block indices (sorted descending) to index
/// a cached seed: final block, penultimate block, last two message boundaries,
/// first message boundary (shared system prompt), and block 0.
fn collect_seed_index_blocks(
    aligned_blocks: usize,
    message_boundaries: &[usize],
) -> ([usize; 6], usize, Option<usize>) {
    let mut blocks = [0usize; 6];
    let mut len = 0usize;
    if aligned_blocks == 0 {
        return (blocks, 0, None);
    }
    let last = aligned_blocks - 1;
    push_unique_desc(&mut blocks, &mut len, last);
    if aligned_blocks >= 2 {
        push_unique_desc(&mut blocks, &mut len, aligned_blocks - 2);
    }
    for &boundary in message_boundaries.iter().rev() {
        if boundary < HASH_BLOCK_TOKENS {
            continue;
        }
        let block_idx = (boundary / HASH_BLOCK_TOKENS - 1).min(last);
        if block_idx >= last {
            continue;
        }
        push_unique_desc(&mut blocks, &mut len, block_idx);
        if len >= 4 {
            break;
        }
    }
    let first_boundary_block = message_boundaries
        .first()
        .copied()
        .filter(|&b| b >= HASH_BLOCK_TOKENS)
        .map(|b| (b / HASH_BLOCK_TOKENS - 1).min(last));
    if let Some(b0) = first_boundary_block {
        push_unique_desc(&mut blocks, &mut len, b0);
    }
    push_unique_desc(&mut blocks, &mut len, 0);
    (blocks, len, first_boundary_block)
}

/// Collects up to 8 distinct aligned block indices (sorted descending, deepest
/// first) to probe on admission: deepest three message boundaries (plus the
/// block immediately before the deepest boundary for small chat-template drift),
/// the prompt's own final aligned block, first message boundary, and block 0.
fn collect_probe_blocks(
    max_event_free_blocks: usize,
    message_boundaries: &[usize],
) -> ([usize; 8], usize) {
    let mut blocks = [0usize; 8];
    let mut len = 0usize;
    if max_event_free_blocks == 0 {
        return (blocks, 0);
    }
    let last = max_event_free_blocks - 1;
    let mut added_deepest_neighbor = false;
    for &boundary in message_boundaries.iter().rev() {
        if boundary < HASH_BLOCK_TOKENS {
            continue;
        }
        let block_idx = boundary / HASH_BLOCK_TOKENS - 1;
        if block_idx > last {
            continue;
        }
        push_unique_desc(&mut blocks, &mut len, block_idx);
        if !added_deepest_neighbor {
            added_deepest_neighbor = true;
            if block_idx > 0 {
                push_unique_desc(&mut blocks, &mut len, block_idx - 1);
            }
        }
        if len >= 4 {
            break;
        }
    }
    push_unique_desc(&mut blocks, &mut len, last);
    if let Some(&b0) = message_boundaries.first()
        && b0 >= HASH_BLOCK_TOKENS
    {
        let block_idx = b0 / HASH_BLOCK_TOKENS - 1;
        if block_idx <= last {
            push_unique_desc(&mut blocks, &mut len, block_idx);
        }
    }
    push_unique_desc(&mut blocks, &mut len, 0);
    (blocks, len)
}

#[derive(Clone, Copy, Default)]
struct SeedTierList {
    mru: u32,
    lru: u32,
    len: usize,
}

impl SeedTierList {
    fn empty() -> Self {
        Self {
            mru: SEED_NONE_SLOT,
            lru: SEED_NONE_SLOT,
            len: 0,
        }
    }
}

struct SeedEntry {
    root_digest: [u8; 16],
    tokens: Vec<u32>,
    boundaries: Vec<PrefixKey>,
    bytes: usize,
    index_keys: [u64; 6],
    index_key_len: u8,
    tier: u8,
    prev: u32,
    next: u32,
}

impl SeedEntry {
    #[inline]
    fn aligned_blocks(&self) -> usize {
        self.boundaries.len().saturating_sub(1)
    }
}

enum SeedArenaSlot {
    Occupied(SeedEntry),
    Free { next_free: u32 },
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PrefixHistoryCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub reused_blocks: u64,
    pub hashed_blocks: u64,
    pub entries: usize,
    pub protected_entries: usize,
    pub total_bytes: usize,
    pub evictions: u64,
}

/// Bounded scan-resistant 2-tier SLRU cache of event-free aligned `PrefixHistory`
/// prefixes, indexed by process-seeded fast 64-bit block fingerprints and verified
/// with exact token-slice equality before copying any Blake2b boundary digests.
struct PrefixHistorySeedCache {
    salt: u64,
    max_entries: usize,
    max_bytes: usize,
    max_entry_bytes: usize,
    protected_cap_entries: usize,
    protected_cap_bytes: usize,
    slots: Vec<SeedArenaSlot>,
    free_head: u32,
    tiers: [SeedTierList; 2],
    index: HashMap<u64, u32, SeedFastU64BuildHasher>,
    total_bytes: usize,
    protected_bytes: usize,
    #[cfg(test)]
    hits: u64,
    #[cfg(test)]
    misses: u64,
    #[cfg(test)]
    reused_blocks: u64,
    #[cfg(test)]
    hashed_blocks: u64,
    #[cfg(test)]
    evictions: u64,
}

impl PrefixHistorySeedCache {
    fn for_slots(max_active: usize) -> Self {
        let max_entries = max_active
            .saturating_mul(SEED_CACHE_ENTRIES_PER_SLOT)
            .clamp(SEED_CACHE_MIN_ENTRIES, SEED_CACHE_MAX_ENTRIES);
        Self::with_limits(max_entries, SEED_CACHE_MAX_BYTES)
    }

    fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        let salt = seed_process_salt();
        let max_entries = max_entries.max(1);
        let max_bytes = max_bytes.max(1024);
        let max_entry_bytes = (max_bytes / 4).max(1024);
        let protected_cap_entries =
            (max_entries.saturating_mul(SEED_CACHE_PROTECTED_NUM) / SEED_CACHE_PROTECTED_DEN)
                .max(1);
        let protected_cap_bytes =
            (max_bytes.saturating_mul(SEED_CACHE_PROTECTED_NUM) / SEED_CACHE_PROTECTED_DEN).max(1);
        Self {
            salt,
            max_entries,
            max_bytes,
            max_entry_bytes,
            protected_cap_entries,
            protected_cap_bytes,
            slots: Vec::new(),
            free_head: SEED_NONE_SLOT,
            tiers: [SeedTierList::empty(), SeedTierList::empty()],
            index: HashMap::with_hasher(SeedFastU64BuildHasher::new(salt)),
            total_bytes: 0,
            protected_bytes: 0,
            #[cfg(test)]
            hits: 0,
            #[cfg(test)]
            misses: 0,
            #[cfg(test)]
            reused_blocks: 0,
            #[cfg(test)]
            hashed_blocks: 0,
            #[cfg(test)]
            evictions: 0,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.tiers[SEED_TIER_PROBATIONARY].len + self.tiers[SEED_TIER_PROTECTED].len
    }

    #[cfg(test)]
    fn stats(&self) -> PrefixHistoryCacheStats {
        PrefixHistoryCacheStats {
            hits: self.hits,
            misses: self.misses,
            reused_blocks: self.reused_blocks,
            hashed_blocks: self.hashed_blocks,
            entries: self.len(),
            protected_entries: self.tiers[SEED_TIER_PROTECTED].len,
            total_bytes: self.total_bytes,
            evictions: self.evictions,
        }
    }

    #[inline]
    fn slot_ref(&self, idx: u32) -> Option<&SeedEntry> {
        match self.slots.get(idx as usize) {
            Some(SeedArenaSlot::Occupied(entry)) => Some(entry),
            _ => None,
        }
    }

    #[inline]
    fn slot_mut(&mut self, idx: u32) -> Option<&mut SeedEntry> {
        match self.slots.get_mut(idx as usize) {
            Some(SeedArenaSlot::Occupied(entry)) => Some(entry),
            _ => None,
        }
    }

    fn link_mru(&mut self, tier: usize, idx: u32) {
        let old_mru = self.tiers[tier].mru;
        if let Some(entry) = self.slot_mut(idx) {
            entry.tier = tier as u8;
            entry.prev = old_mru;
            entry.next = SEED_NONE_SLOT;
        } else {
            return;
        }
        if old_mru != SEED_NONE_SLOT {
            if let Some(prev_entry) = self.slot_mut(old_mru) {
                prev_entry.next = idx;
            }
        } else {
            self.tiers[tier].lru = idx;
        }
        self.tiers[tier].mru = idx;
        self.tiers[tier].len += 1;
    }

    fn unlink(&mut self, idx: u32) -> Option<usize> {
        let (tier, prev, next) = {
            let entry = self.slot_mut(idx)?;
            let out = (usize::from(entry.tier), entry.prev, entry.next);
            entry.prev = SEED_NONE_SLOT;
            entry.next = SEED_NONE_SLOT;
            out
        };
        if prev != SEED_NONE_SLOT {
            if let Some(prev_entry) = self.slot_mut(prev) {
                prev_entry.next = next;
            }
        } else {
            self.tiers[tier].lru = next;
        }
        if next != SEED_NONE_SLOT {
            if let Some(next_entry) = self.slot_mut(next) {
                next_entry.prev = prev;
            }
        } else {
            self.tiers[tier].mru = prev;
        }
        self.tiers[tier].len = self.tiers[tier].len.saturating_sub(1);
        Some(tier)
    }

    fn touch_or_promote(&mut self, idx: u32, promote: bool) {
        let Some((cur_tier, bytes)) = self
            .slot_ref(idx)
            .map(|entry| (usize::from(entry.tier), entry.bytes))
        else {
            return;
        };
        let target_tier = if promote {
            SEED_TIER_PROTECTED
        } else {
            cur_tier
        };
        if cur_tier == target_tier && self.tiers[target_tier].mru == idx {
            return;
        }
        if self.unlink(idx).is_none() {
            return;
        }
        if cur_tier == SEED_TIER_PROBATIONARY && target_tier == SEED_TIER_PROTECTED {
            self.protected_bytes = self.protected_bytes.saturating_add(bytes);
        }
        self.link_mru(target_tier, idx);
        if target_tier == SEED_TIER_PROTECTED {
            self.enforce_protected_cap();
        }
    }

    fn enforce_protected_cap(&mut self) {
        while self.tiers[SEED_TIER_PROTECTED].len > 1
            && (self.tiers[SEED_TIER_PROTECTED].len > self.protected_cap_entries
                || self.protected_bytes > self.protected_cap_bytes)
        {
            let victim = self.tiers[SEED_TIER_PROTECTED].lru;
            if victim == SEED_NONE_SLOT {
                break;
            }
            let Some(bytes) = self.slot_ref(victim).map(|entry| entry.bytes) else {
                break;
            };
            if self.unlink(victim).is_none() {
                break;
            }
            self.protected_bytes = self.protected_bytes.saturating_sub(bytes);
            self.link_mru(SEED_TIER_PROBATIONARY, victim);
        }
    }

    fn evict_slot(&mut self, victim: u32) -> bool {
        let Some(tier) = self.unlink(victim) else {
            return false;
        };
        let prev_free = self.free_head;
        let replaced = std::mem::replace(
            &mut self.slots[victim as usize],
            SeedArenaSlot::Free {
                next_free: prev_free,
            },
        );
        self.free_head = victim;
        if let SeedArenaSlot::Occupied(entry) = replaced {
            self.total_bytes = self.total_bytes.saturating_sub(entry.bytes);
            if tier == SEED_TIER_PROTECTED {
                self.protected_bytes = self.protected_bytes.saturating_sub(entry.bytes);
            }
            for &key in &entry.index_keys[..usize::from(entry.index_key_len)] {
                if self.index.get(&key).copied() == Some(victim) {
                    self.index.remove(&key);
                }
            }
            #[cfg(test)]
            {
                self.evictions += 1;
            }
        }
        true
    }

    fn evict_one(&mut self) -> bool {
        let victim = if self.tiers[SEED_TIER_PROBATIONARY].lru != SEED_NONE_SLOT {
            self.tiers[SEED_TIER_PROBATIONARY].lru
        } else if self.tiers[SEED_TIER_PROTECTED].lru != SEED_NONE_SLOT {
            self.tiers[SEED_TIER_PROTECTED].lru
        } else {
            return false;
        };
        self.evict_slot(victim)
    }

    fn alloc_slot(&mut self, entry: SeedEntry) -> Option<u32> {
        if self.free_head != SEED_NONE_SLOT {
            let idx = self.free_head;
            if let Some(SeedArenaSlot::Free { next_free }) = self.slots.get(idx as usize) {
                let next_free = *next_free;
                self.free_head = next_free;
                self.slots[idx as usize] = SeedArenaSlot::Occupied(entry);
                return Some(idx);
            }
            self.free_head = SEED_NONE_SLOT;
        }
        let idx = u32::try_from(self.slots.len()).ok()?;
        if idx == SEED_NONE_SLOT {
            return None;
        }
        self.slots.push(SeedArenaSlot::Occupied(entry));
        Some(idx)
    }

    fn find_best_seed(
        &self,
        root_digest: [u8; 16],
        tokens: &[u32],
        message_boundaries: &[usize],
        max_event_free_blocks: usize,
    ) -> Option<(u32, usize)> {
        if self.index.is_empty() || max_event_free_blocks == 0 {
            return None;
        }
        let (probes, probe_len) = collect_probe_blocks(max_event_free_blocks, message_boundaries);
        let mut best: Option<(u32, usize)> = None;
        let mut visited = [SEED_NONE_SLOT; 8];
        let mut visited_len = 0usize;

        for &block_idx in &probes[..probe_len] {
            let start = block_idx * HASH_BLOCK_TOKENS;
            let end = start + HASH_BLOCK_TOKENS;
            let key = hash_seed_block_key(self.salt, root_digest, block_idx, &tokens[start..end]);
            let Some(&slot_idx) = self.index.get(&key) else {
                continue;
            };
            if visited[..visited_len].contains(&slot_idx) {
                continue;
            }
            if visited_len < visited.len() {
                visited[visited_len] = slot_idx;
                visited_len += 1;
            }
            let Some(entry) = self.slot_ref(slot_idx) else {
                continue;
            };
            let entry_blocks = entry.aligned_blocks();
            if entry.root_digest != root_digest
                || entry_blocks <= block_idx
                || entry.tokens[start..end] != tokens[start..end]
            {
                continue;
            }
            let limit = max_event_free_blocks.min(entry_blocks);
            let matched = common_aligned_prefix_blocks(tokens, &entry.tokens, limit);
            if matched > best.map_or(0, |(_, m)| m) {
                best = Some((slot_idx, matched));
                if matched == max_event_free_blocks
                    || (block_idx > 0 && matched >= block_idx + 1 && matched == entry_blocks)
                {
                    break;
                }
            }
        }
        best
    }

    fn build_history(
        &mut self,
        identity: [u8; 32],
        root_key: PrefixKey,
        tokens: &[u32],
        message_boundaries: &[usize],
        events: &[ConditioningEvent],
    ) -> Result<PrefixHistory> {
        let event_free_tokens = events
            .first()
            .map_or(tokens.len(), |event| (event.position as usize).min(tokens.len()));
        let max_event_free_blocks = event_free_tokens / HASH_BLOCK_TOKENS;
        if max_event_free_blocks == 0 {
            let mut history = PrefixHistory::from_root_key(identity, root_key);
            history.append(tokens, events)?;
            #[cfg(test)]
            {
                self.misses += 1;
            }
            return Ok(history);
        }

        let best = self.find_best_seed(
            root_key.digest,
            tokens,
            message_boundaries,
            max_event_free_blocks,
        );
        let (history, matched_blocks) = if let Some((slot_idx, matched_blocks)) = best
            && matched_blocks > 0
        {
            let history = {
                let Some(entry) = self.slot_ref(slot_idx) else {
                    let mut fallback = PrefixHistory::from_root_key(identity, root_key);
                    fallback.append(tokens, events)?;
                    return Ok(fallback);
                };
                PrefixHistory::from_seeded_prefix(
                    identity,
                    root_key,
                    &entry.boundaries[..=matched_blocks],
                    tokens,
                    events,
                )?
            };
            self.touch_or_promote(slot_idx, true);
            #[cfg(test)]
            {
                self.hits += 1;
                self.reused_blocks += matched_blocks as u64;
                self.hashed_blocks += (max_event_free_blocks - matched_blocks) as u64;
            }
            (history, matched_blocks)
        } else {
            let mut history = PrefixHistory::from_root_key(identity, root_key);
            history.append(tokens, events)?;
            #[cfg(test)]
            {
                self.misses += 1;
                self.hashed_blocks += max_event_free_blocks as u64;
            }
            (history, 0)
        };

        // Seed at admission only when nothing matched yet (cold-storm first arrival
        // or standalone prompt) or when an interior message boundary strictly deeper
        // than our match is uncached (shared document / mid-conversation prefix).
        // Avoid cloning unique terminal user prompts once their shared prefix is
        // already cached; `retire()` harvests completed histories zero-copy.
        let seed_blocks = if matched_blocks == 0 {
            if max_event_free_blocks >= SEED_CACHE_ADMISSION_MIN_NEW_BLOCKS {
                max_event_free_blocks
            } else {
                0
            }
        } else {
            let deepest_interior_blocks = message_boundaries
                .iter()
                .rev()
                .copied()
                .find(|&b| b < tokens.len())
                .map_or(0, |b| (b / HASH_BLOCK_TOKENS).min(max_event_free_blocks));
            if deepest_interior_blocks
                >= matched_blocks.saturating_add(SEED_CACHE_ADMISSION_MIN_NEW_BLOCKS)
            {
                deepest_interior_blocks
            } else {
                0
            }
        };
        if seed_blocks > 0 {
            let aligned_tokens = seed_blocks * HASH_BLOCK_TOKENS;
            let first_boundary_blocks = message_boundaries
                .first()
                .map_or(0, |&b| b / HASH_BLOCK_TOKENS);
            let promoted = first_boundary_blocks > 0 && matched_blocks > first_boundary_blocks;
            self.insert_seed_parts(
                root_key.digest,
                history.tokens_slice()[..aligned_tokens].to_vec(),
                history.boundaries_with_root()[..=seed_blocks].to_vec(),
                message_boundaries,
                promoted,
                false,
            );
        }
        Ok(history)
    }

    fn insert_owned_history(
        &mut self,
        history: PrefixHistory,
        message_boundaries: &[usize],
        promoted: bool,
    ) {
        let (root_key, mut tokens, mut boundaries) = history.into_event_free_aligned_parts();
        if boundaries.len() <= 1 {
            return;
        }
        if tokens.capacity() > tokens.len() + (tokens.len() >> 2) + 256 {
            tokens.shrink_to_fit();
        }
        if boundaries.capacity() > boundaries.len() + (boundaries.len() >> 2) + 16 {
            boundaries.shrink_to_fit();
        }
        self.insert_seed_parts(
            root_key.digest,
            tokens,
            boundaries,
            message_boundaries,
            promoted,
            true,
        );
    }

    fn insert_seed_parts(
        &mut self,
        root_digest: [u8; 16],
        tokens: Vec<u32>,
        boundaries: Vec<PrefixKey>,
        message_boundaries: &[usize],
        promoted: bool,
        supersede_parent_turn: bool,
    ) {
        let aligned_blocks = boundaries.len().saturating_sub(1);
        if aligned_blocks == 0 || tokens.len() != aligned_blocks * HASH_BLOCK_TOKENS {
            return;
        }
        let bytes = tokens.capacity() * std::mem::size_of::<u32>()
            + boundaries.capacity() * std::mem::size_of::<PrefixKey>();
        if bytes > self.max_entry_bytes || bytes > self.max_bytes {
            return;
        }

        let (block_indices, block_len, first_boundary_block) =
            collect_seed_index_blocks(aligned_blocks, message_boundaries);
        if block_len == 0 {
            return;
        }

        // Deduplicate against an already-resident identical seed (e.g. a turn
        // that finished with < 64 newly generated tokens beyond its admission seed).
        let deepest_block = block_indices[0];
        let deepest_start = deepest_block * HASH_BLOCK_TOKENS;
        let deepest_key = hash_seed_block_key(
            self.salt,
            root_digest,
            deepest_block,
            &tokens[deepest_start..deepest_start + HASH_BLOCK_TOKENS],
        );
        if let Some(&existing_slot) = self.index.get(&deepest_key)
            && let Some(existing) = self.slot_ref(existing_slot)
            && existing.root_digest == root_digest
            && existing.aligned_blocks() == aligned_blocks
            && existing.tokens == tokens
        {
            self.touch_or_promote(existing_slot, promoted);
            return;
        }

        // When a retired multi-turn conversation extends its own prior turn strictly
        // beyond the shared first boundary, replace the prior turn's shorter entry
        // in place so long conversations stay O(1) slots instead of accumulating one
        // seed per turn.
        if supersede_parent_turn {
            let shallow_floor = first_boundary_block.map_or(1, |b| b + 1);
            let mut superseded: Option<u32> = None;
            for &boundary in message_boundaries.iter().rev() {
                if boundary < HASH_BLOCK_TOKENS {
                    continue;
                }
                let block_idx = boundary / HASH_BLOCK_TOKENS - 1;
                if block_idx >= deepest_block {
                    continue;
                }
                if block_idx < shallow_floor {
                    break;
                }
                let start = block_idx * HASH_BLOCK_TOKENS;
                let key = hash_seed_block_key(
                    self.salt,
                    root_digest,
                    block_idx,
                    &tokens[start..start + HASH_BLOCK_TOKENS],
                );
                if let Some(&old_slot) = self.index.get(&key)
                    && let Some(old) = self.slot_ref(old_slot)
                    && old.root_digest == root_digest
                    && old.aligned_blocks() < aligned_blocks
                    && old.aligned_blocks() > shallow_floor
                    && tokens[..old.tokens.len()] == old.tokens[..]
                {
                    superseded = Some(old_slot);
                    break;
                }
            }
            if let Some(old_slot) = superseded {
                self.evict_slot(old_slot);
            }
        }

        while self.len() >= self.max_entries
            || self.total_bytes.saturating_add(bytes) > self.max_bytes
        {
            if !self.evict_one() {
                return;
            }
        }

        let tier = if promoted {
            SEED_TIER_PROTECTED
        } else {
            SEED_TIER_PROBATIONARY
        };
        let mut keys_to_register = [0u64; 6];
        let mut reg_len = 0usize;
        for &block_idx in &block_indices[..block_len] {
            let start = block_idx * HASH_BLOCK_TOKENS;
            let key = hash_seed_block_key(
                self.salt,
                root_digest,
                block_idx,
                &tokens[start..start + HASH_BLOCK_TOKENS],
            );
            let is_shallow = block_idx == 0 || first_boundary_block == Some(block_idx);
            if is_shallow
                && let Some(&existing_slot) = self.index.get(&key)
                && self
                    .slot_ref(existing_slot)
                    .is_some_and(|e| usize::from(e.tier) == SEED_TIER_PROTECTED)
            {
                // Preserve an already-protected shared-prefix anchor so 1-hit
                // cold-churn arrivals never displace it or fragment its hits.
                continue;
            }
            if !keys_to_register[..reg_len].contains(&key) {
                keys_to_register[reg_len] = key;
                reg_len += 1;
            }
        }
        if reg_len == 0 {
            return;
        }

        let entry = SeedEntry {
            root_digest,
            tokens,
            boundaries,
            bytes,
            index_keys: keys_to_register,
            index_key_len: reg_len as u8,
            tier: tier as u8,
            prev: SEED_NONE_SLOT,
            next: SEED_NONE_SLOT,
        };
        let Some(slot_idx) = self.alloc_slot(entry) else {
            return;
        };
        for &key in &keys_to_register[..reg_len] {
            self.index.insert(key, slot_idx);
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        if tier == SEED_TIER_PROTECTED {
            self.protected_bytes = self.protected_bytes.saturating_add(bytes);
        }
        self.link_mru(tier, slot_idx);
        if tier == SEED_TIER_PROTECTED {
            self.enforce_protected_cap();
        }
    }
}

#[cfg(test)]
mod prefix_history_cache_tests {
    use super::*;

    fn synth_tokens(seed: u64, len: usize) -> Vec<u32> {
        let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            x = seed_splitmix64(x);
            out.push((x as u32) & 0x0001_FFFF);
        }
        out
    }

    fn assert_history_exact(
        actual: &PrefixHistory,
        identity: [u8; 32],
        root_key: PrefixKey,
        tokens: &[u32],
        events: &[ConditioningEvent],
    ) {
        let mut reference = PrefixHistory::from_root_key(identity, root_key);
        reference.append(tokens, events).unwrap();
        assert_eq!(actual.token_count(), reference.token_count());
        assert_eq!(actual.aligned_boundaries(), reference.aligned_boundaries());
        for pos in [
            0u64,
            1,
            63,
            64,
            65,
            (tokens.len() / 2) as u64,
            tokens.len().saturating_sub(1) as u64,
            tokens.len() as u64,
        ] {
            if pos <= tokens.len() as u64 {
                assert_eq!(actual.key_at(pos), reference.key_at(pos), "pos={pos}");
            }
        }
    }

    #[test]
    fn seed_cache_randomized_differential_parity_across_turns_branches_and_events() {
        let identity = [0x42u8; 32];
        let root_a = PrefixHistory::root_key_for(identity, std::iter::empty::<(&str, f32)>());
        let root_b = PrefixHistory::root_key_for(identity, [("temp", 0.7f32)]);
        let shared_sys = synth_tokens(1, HASH_BLOCK_TOKENS * 10 + 19);
        let mut cache = PrefixHistorySeedCache::with_limits(32, 512 * 1024);

        let mut sessions: Vec<(Vec<u32>, Vec<usize>, PrefixKey)> = (0..24)
            .map(|s| {
                let mut prompt = shared_sys.clone();
                let user0 = synth_tokens(100 + s as u64, 150 + (s % 5) * 47);
                let b0 = shared_sys.len();
                prompt.extend_from_slice(&user0);
                let b1 = prompt.len();
                let root = if s % 7 == 0 { root_b } else { root_a };
                (prompt, vec![b0, b1], root)
            })
            .collect();

        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        for step in 0..320u64 {
            rng = seed_splitmix64(rng ^ step);
            let mode = rng % 5;
            if mode < 3 {
                // Multi-turn continuation of an existing session.
                let idx = (rng as usize >> 8) % sessions.len();
                let (prompt, boundaries, root) = &mut sessions[idx];
                let history = cache
                    .build_history(identity, *root, prompt, boundaries, &[])
                    .unwrap();
                assert_history_exact(&history, identity, *root, prompt, &[]);
                // Simulate decoding assistant tokens and retiring into the seed cache.
                let reply = synth_tokens(10_000 + step, 30 + ((rng as usize >> 16) % 180));
                let mut retired = history;
                retired.append(&reply, &[]).unwrap();
                let b_reply = prompt.len() + reply.len();
                prompt.extend_from_slice(&reply);
                boundaries.push(b_reply);
                let first_b = boundaries.first().copied().unwrap_or(0);
                let promoted = retired.token_count() as usize > first_b + HASH_BLOCK_TOKENS;
                cache.insert_owned_history(retired, boundaries, promoted);
                // Append next user turn for the next visit.
                let next_user = synth_tokens(20_000 + step, 40 + ((rng as usize >> 24) % 160));
                prompt.extend_from_slice(&next_user);
                boundaries.push(prompt.len());
            } else if mode == 3 {
                // Brand-new cold arrival sharing the system prompt + late conditioning events.
                let mut prompt = shared_sys.clone();
                let extra = synth_tokens(30_000 + step, 200 + ((rng as usize >> 8) % 256));
                let b0 = shared_sys.len();
                prompt.extend_from_slice(&extra);
                let events = vec![
                    ConditioningEvent {
                        position: (b0 + 17) as u64,
                        identity: [(step & 0xFF) as u8; 32],
                    },
                    ConditioningEvent {
                        position: (prompt.len() - 5) as u64,
                        identity: [((step + 1) & 0xFF) as u8; 32],
                    },
                ];
                let history = cache
                    .build_history(identity, root_a, &prompt, &[b0, prompt.len()], &events)
                    .unwrap();
                assert_history_exact(&history, identity, root_a, &prompt, &events);
            } else {
                // Completely unrelated prompt (no shared prefix, empty message boundaries).
                let len = 10 + ((rng as usize >> 8) % 500);
                let prompt = synth_tokens(50_000 + step, len);
                let history = cache
                    .build_history(identity, root_a, &prompt, &[], &[])
                    .unwrap();
                assert_history_exact(&history, identity, root_a, &prompt, &[]);
            }
            let stats = cache.stats();
            assert!(stats.entries <= cache.max_entries);
            assert!(stats.total_bytes <= cache.max_bytes);
        }

        let stats = cache.stats();
        assert!(stats.hits > 150, "expected heavy seed reuse, got {stats:?}");
        assert!(
            stats.reused_blocks > stats.hashed_blocks,
            "expected more blocks reused than newly hashed, got {stats:?}"
        );
    }

    #[test]
    fn seed_cache_is_scan_resistant_under_cold_arrival_churn() {
        let identity = [0x77u8; 32];
        let root = PrefixHistory::root_key_for(identity, std::iter::empty::<(&str, f32)>());
        let sys_blocks = 16;
        let sys_tokens = synth_tokens(7, HASH_BLOCK_TOKENS * sys_blocks);
        // Tight 32-entry cache: 24 protected slots, 8 probationary slots.
        let mut cache = PrefixHistorySeedCache::with_limits(32, 8 * 1024 * 1024);

        // Warm up 12 multi-turn sessions (each advances through Turn 0 -> Turn 1 so it promotes).
        let mut warm_sessions = Vec::new();
        for s in 0..12u64 {
            let mut prompt = sys_tokens.clone();
            prompt.extend(synth_tokens(1_000 + s, HASH_BLOCK_TOKENS * 6));
            let b0 = sys_tokens.len();
            let b1 = prompt.len();
            let h0 = cache
                .build_history(identity, root, &prompt, &[b0, b1], &[])
                .unwrap();
            let reply0 = synth_tokens(2_000 + s, HASH_BLOCK_TOKENS * 2);
            let mut h0_done = h0;
            h0_done.append(&reply0, &[]).unwrap();
            prompt.extend_from_slice(&reply0);
            let b2 = prompt.len();
            cache.insert_owned_history(h0_done, &[b0, b1, b2], false);

            // Turn 1 hits Turn 0's deep boundary and retires as a protected multi-turn seed.
            prompt.extend(synth_tokens(3_000 + s, HASH_BLOCK_TOKENS * 2));
            let b3 = prompt.len();
            let mut h1 = cache
                .build_history(identity, root, &prompt, &[b0, b1, b2, b3], &[])
                .unwrap();
            let reply1 = synth_tokens(4_000 + s, HASH_BLOCK_TOKENS * 2);
            h1.append(&reply1, &[]).unwrap();
            prompt.extend_from_slice(&reply1);
            let b4 = prompt.len();
            cache.insert_owned_history(h1, &[b0, b1, b2, b3, b4], true);
            warm_sessions.push((prompt, vec![b0, b1, b2, b3, b4]));
        }

        // Flood with 120 one-hit cold-churn sessions (both shared-system and unrelated) —
        // nearly 4x the entire cache capacity.
        for c in 0..120u64 {
            let mut cold = if c % 2 == 0 {
                sys_tokens.clone()
            } else {
                synth_tokens(50_000 + c, HASH_BLOCK_TOKENS * sys_blocks)
            };
            let b0 = cold.len();
            cold.extend(synth_tokens(60_000 + c, HASH_BLOCK_TOKENS * 6));
            let b1 = cold.len();
            let _ = cache
                .build_history(identity, root, &cold, &[b0, b1], &[])
                .unwrap();
        }

        // Every one of the 12 protected warm sessions must still hit its full deep history.
        let before = cache.stats();
        for (idx, (prompt, boundaries)) in warm_sessions.iter().enumerate() {
            let mut turn2 = prompt.clone();
            turn2.extend(synth_tokens(90_000 + idx as u64, HASH_BLOCK_TOKENS * 2));
            let mut b = boundaries.clone();
            b.push(turn2.len());
            let h = cache
                .build_history(identity, root, &turn2, &b, &[])
                .unwrap();
            assert_history_exact(&h, identity, root, &turn2, &[]);
        }
        let after = cache.stats();
        assert_eq!(after.hits - before.hits, 12);
        // Each warm session had 16 (sys) + 6 + 2 + 2 + 2 = 28 blocks prior to Turn 2's 2 new blocks.
        assert_eq!(after.reused_blocks - before.reused_blocks, 12 * 28);
        assert_eq!(after.hashed_blocks - before.hashed_blocks, 12 * 2);
    }

    #[test]
    fn seed_cache_enforces_byte_budget_and_rejects_oversized_entries() {
        let identity = [0x99u8; 32];
        let root = PrefixHistory::root_key_for(identity, std::iter::empty::<(&str, f32)>());
        // Tiny 64 KiB budget -> max_entry_bytes = 16 KiB.
        let mut cache = PrefixHistorySeedCache::with_limits(64, 64 * 1024);

        // 8,192 tokens -> ~36 KiB > 16 KiB max_entry_bytes: must be skipped cleanly.
        let huge = synth_tokens(1, HASH_BLOCK_TOKENS * 128);
        let h = cache.build_history(identity, root, &huge, &[], &[]).unwrap();
        assert_history_exact(&h, identity, root, &huge, &[]);
        assert_eq!(cache.stats().entries, 0);
        assert_eq!(cache.stats().total_bytes, 0);

        // Insert 30 distinct 10-block (~3 KiB) seeds and verify hard byte cap holds.
        for i in 0..30u64 {
            let p = synth_tokens(100 + i, HASH_BLOCK_TOKENS * 10);
            let _ = cache.build_history(identity, root, &p, &[], &[]).unwrap();
            assert!(cache.stats().total_bytes <= 64 * 1024);
        }
        assert!(cache.stats().evictions > 0);
    }

    #[test]
    #[ignore = "timed release microbenchmark: run with --release --ignored --nocapture --test-threads=1"]
    fn bench_prefix_history_seed_cache_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        let identity = [0x55u8; 32];
        let root = PrefixHistory::root_key_for(identity, std::iter::empty::<(&str, f32)>());

        // Verbatim pre-change 6-update Blake2b per-block hashing reference (no seed cache).
        fn reference_legacy_build(
            identity: [u8; 32],
            prompt: &[u32],
            reply: Option<&[u32]>,
        ) -> (PrefixKey, usize) {
            use blake2::digest::consts::U16;
            use blake2::{Blake2b, Digest};
            let mut root_hash = Blake2b::<U16>::new();
            root_hash.update(b"flare-prefix-root-v1\0");
            root_hash.update(identity);
            let mut boundaries = Vec::with_capacity(
                1 + (prompt.len() + reply.map_or(0, |r| r.len())) / HASH_BLOCK_TOKENS,
            );
            boundaries.push(PrefixKey {
                consumed_tokens: 0,
                digest: root_hash.finalize().into(),
            });
            let mut tokens = prompt.to_vec();
            let mut tail = Vec::with_capacity(HASH_BLOCK_TOKENS);
            let mut buf = [0u8; HASH_BLOCK_TOKENS * 4];
            let hash_block = |boundaries: &mut Vec<PrefixKey>, buf: &mut [u8; HASH_BLOCK_TOKENS * 4], block: &[u32]| {
                let parent = *boundaries.last().unwrap();
                let consumed_tokens = parent.consumed_tokens + HASH_BLOCK_TOKENS as u64;
                let mut blake = Blake2b::<U16>::new();
                blake.update(b"flare-prefix-block-v1\0");
                blake.update(identity);
                blake.update(parent.digest);
                blake.update(consumed_tokens.to_le_bytes());
                for (dst, &tok) in buf.chunks_exact_mut(4).zip(block.iter()) {
                    dst.copy_from_slice(&tok.to_le_bytes());
                }
                blake.update(&*buf);
                blake.update(0u64.to_le_bytes());
                boundaries.push(PrefixKey {
                    consumed_tokens,
                    digest: blake.finalize().into(),
                });
            };
            let mut chunks = prompt.chunks_exact(HASH_BLOCK_TOKENS);
            for block in &mut chunks {
                hash_block(&mut boundaries, &mut buf, block);
            }
            tail.extend_from_slice(chunks.remainder());
            let prompt_last = *boundaries.last().unwrap();
            if let Some(rep) = reply {
                tokens.extend_from_slice(rep);
                for &tok in rep {
                    tail.push(tok);
                    if tail.len() == HASH_BLOCK_TOKENS {
                        hash_block(&mut boundaries, &mut buf, &tail);
                        tail.clear();
                    }
                }
            }
            let len = tokens.len() + tail.len();
            (prompt_last, len)
        }

        // Scenarios: (label, sys_blocks, turn_blocks, sessions, rounds)
        for &(label, sys_blocks, extra_blocks, sessions, rounds) in &[
            ("cold_storm_16k_c256", 150usize, 100usize, 256usize, 1usize),
            ("warm_multiturn_16k_15pct_churn", 150, 100, 128, 4),
            ("warm_multiturn_64k_15pct_churn", 256, 768, 64, 3),
            ("warm_multiturn_128k_15pct_churn", 256, 1792, 32, 3),
        ] {
            let sys = synth_tokens(1, sys_blocks * HASH_BLOCK_TOKENS);
            let b0 = sys.len();
            // Build deterministic request trace: 85% returning multi-turn + 15% brand-new cold churn.
            let mut trace: Vec<(Vec<u32>, Vec<usize>, bool, Option<Vec<u32>>)> = Vec::new();
            let mut active_sessions: Vec<(Vec<u32>, Vec<usize>)> = (0..sessions)
                .map(|s| {
                    let mut p = sys.clone();
                    p.extend(synth_tokens(1000 + s as u64, extra_blocks * HASH_BLOCK_TOKENS + 17));
                    let b1 = p.len();
                    (p, vec![b0, b1])
                })
                .collect();
            let mut cold_seq = 0u64;
            for r in 0..rounds {
                for s in 0..sessions {
                    let is_cold_churn = r > 0 && (s % 20) < 3; // 15% cold arrival churn
                    if is_cold_churn {
                        cold_seq += 1;
                        let mut p = sys.clone();
                        p.extend(synth_tokens(
                            900_000 + cold_seq,
                            extra_blocks * HASH_BLOCK_TOKENS + 17,
                        ));
                        let b1 = p.len();
                        trace.push((p, vec![b0, b1], false, None));
                    } else {
                        let (p, b) = &mut active_sessions[s];
                        let req_p = p.clone();
                        let req_b = b.clone();
                        let reply = synth_tokens(
                            50_000 + (r * sessions + s) as u64,
                            HASH_BLOCK_TOKENS * 2 + 11,
                        );
                        p.extend_from_slice(&reply);
                        b.push(p.len());
                        let next_user = synth_tokens(
                            80_000 + (r * sessions + s) as u64,
                            HASH_BLOCK_TOKENS * 3 + 9,
                        );
                        p.extend_from_slice(&next_user);
                        b.push(p.len());
                        trace.push((req_p, req_b, r > 0, Some(reply)));
                    }
                }
            }

            // Verify exact digest parity on the full trace first.
            let mut check_cache = PrefixHistorySeedCache::for_slots(256);
            let mut expected_xor = 0u64;
            let mut actual_xor = 0u64;
            for (prompt, bounds, promoted, reply) in &trace {
                let mut ref_h = PrefixHistory::from_root_key(identity, root);
                ref_h.append(prompt, &[]).unwrap();
                let mut opt_h = check_cache
                    .build_history(identity, root, prompt, bounds, &[])
                    .unwrap();
                assert_eq!(opt_h.aligned_boundaries(), ref_h.aligned_boundaries());
                expected_xor ^= u64::from_le_bytes(
                    ref_h.aligned_boundaries().last().unwrap().digest[..8]
                        .try_into()
                        .unwrap(),
                );
                actual_xor ^= u64::from_le_bytes(
                    opt_h.aligned_boundaries().last().unwrap().digest[..8]
                        .try_into()
                        .unwrap(),
                );
                if let Some(rep) = reply {
                    opt_h.append(rep, &[]).unwrap();
                    let mut rb = bounds.clone();
                    rb.push(opt_h.token_count() as usize);
                    check_cache.insert_owned_history(opt_h, &rb, *promoted);
                }
            }
            assert_eq!(expected_xor, actual_xor);
            let stats = check_cache.stats();

            // Measure 3-way interleaved: verbatim legacy 6-update Blake2b vs single-frame
            // unseeded PrefixHistory::append vs full PrefixHistorySeedCache.
            let mut legacy_times = [0.0f64; 3];
            let mut unseeded_times = [0.0f64; 3];
            let mut seeded_times = [0.0f64; 3];
            for run in 0..3 {
                let t_leg = Instant::now();
                let mut sink_leg = 0u64;
                for (prompt, _, _, reply) in &trace {
                    let (last, _) = reference_legacy_build(identity, prompt, reply.as_deref());
                    sink_leg ^= u64::from_le_bytes(last.digest[..8].try_into().unwrap());
                }
                black_box(sink_leg);
                legacy_times[run] = t_leg.elapsed().as_secs_f64() * 1e6 / trace.len() as f64;

                let t0 = Instant::now();
                let mut sink = 0u64;
                for (prompt, _, _, reply) in &trace {
                    let mut h = PrefixHistory::with_core_parameters(
                        identity,
                        std::iter::empty::<(&str, f32)>(),
                    );
                    h.append(prompt, &[]).unwrap();
                    sink ^= u64::from_le_bytes(
                        h.aligned_boundaries().last().unwrap().digest[..8]
                            .try_into()
                            .unwrap(),
                    );
                    if let Some(rep) = reply {
                        h.append(rep, &[]).unwrap();
                    }
                    black_box(h.token_count());
                }
                black_box(sink);
                unseeded_times[run] = t0.elapsed().as_secs_f64() * 1e6 / trace.len() as f64;

                let mut cache = PrefixHistorySeedCache::for_slots(256);
                let t1 = Instant::now();
                let mut sink2 = 0u64;
                for (prompt, bounds, promoted, reply) in &trace {
                    let mut h = cache
                        .build_history(identity, root, prompt, bounds, &[])
                        .unwrap();
                    sink2 ^= u64::from_le_bytes(
                        h.aligned_boundaries().last().unwrap().digest[..8]
                            .try_into()
                            .unwrap(),
                    );
                    if let Some(rep) = reply {
                        h.append(rep, &[]).unwrap();
                        let mut rb = bounds.clone();
                        rb.push(h.token_count() as usize);
                        cache.insert_owned_history(h, &rb, *promoted);
                    }
                }
                black_box(sink2);
                assert_eq!(sink_leg, sink);
                assert_eq!(sink, sink2);
                seeded_times[run] = t1.elapsed().as_secs_f64() * 1e6 / trace.len() as f64;
            }
            let mut l_sorted = legacy_times;
            let mut u_sorted = unseeded_times;
            let mut s_sorted = seeded_times;
            l_sorted.sort_by(|a, b| a.total_cmp(b));
            u_sorted.sort_by(|a, b| a.total_cmp(b));
            s_sorted.sort_by(|a, b| a.total_cmp(b));
            println!(
                "BENCH_PREFIX_HISTORY {label}: reqs={} legacy_med={:.2}us single_frame_med={:.2}us ({:.2}x) seeded_med={:.2}us ({:.2}x vs legacy, {:.2}x vs single_frame) runs_legacy={:?} runs_single={:?} runs_seeded={:?} reuse={}/{} ({:.1}%) cache_entries={} cache_bytes={}",
                trace.len(),
                l_sorted[1],
                u_sorted[1],
                l_sorted[1] / u_sorted[1],
                s_sorted[1],
                l_sorted[1] / s_sorted[1],
                u_sorted[1] / s_sorted[1],
                legacy_times,
                unseeded_times,
                seeded_times,
                stats.reused_blocks,
                stats.reused_blocks + stats.hashed_blocks,
                100.0 * stats.reused_blocks as f64 / (stats.reused_blocks + stats.hashed_blocks).max(1) as f64,
                stats.entries,
                stats.total_bytes,
            );
        }
    }
}

#[cfg(test)]
mod complete_epoch_and_pending_tests {
    use super::*;
    use crate::execution::{CompletionRecord, ExecutionTiming, GraphDescriptor, GraphKind, SamplingMode};

    fn make_graph(
        name: &str,
        kind: GraphKind,
        batch: usize,
        drafts: usize,
        width: usize,
    ) -> GraphDescriptor {
        GraphDescriptor {
            name: name.into(),
            kind,
            sampling_mode: SamplingMode::General,
            confidence_width: drafts,
            draft_tokens: drafts,
            handle: 1,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        }
    }

    fn build_decode_scheduler(slots: usize, batch: usize) -> RequestScheduler {
        let caps = SchedulerCapabilities {
            completion_token_capacity: 6,
            vocabulary: 1024,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            speculative_allocations: vec![],
            packed_prefill_query_limits: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        };
        let mut s = RequestScheduler::new(
            [88; 32],
            SchedulerLimits {
                max_active: slots,
                request_slots: slots,
                max_sequence_tokens: 4096,
                prefill_chunk_size: 512,
                pages: 4096,
                snapshots: 64,
            },
            caps,
        )
        .unwrap();
        s.graph_durations(&[
            make_graph("init", GraphKind::Init, 1, 0, 1),
            make_graph("pref512", GraphKind::Prefill, 1, 0, 512),
            make_graph("dec", GraphKind::Decode, batch, 0, 1),
        ])
        .unwrap();
        s.prefill_graphs(&[512]).unwrap();
        let dec_step = ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Decode,
            batch_capacity: batch,
            token_capacity: 1,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![],
            requires_feedback: false,
        };
        let pref_step = ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Prefill,
            batch_capacity: 1,
            token_capacity: 512,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![],
            requires_feedback: false,
        };
        s.costs.set_measured(&dec_step, 500_000);
        s.costs.set_measured(&pref_step, 100_000);
        s
    }

    fn make_decode_records(
        sched: &RequestScheduler,
        plan: &ScheduledPlan,
        fence: u64,
        tok: i64,
    ) -> Vec<CompletionRecord> {
        let mut recs = vec![CompletionRecord::default(); sched.limits.request_capacity()];
        for lane in &plan.lanes {
            let slot = lane.request.slot as usize;
            let (consumed, generated) = match sched.request(lane.request) {
                Ok(r) => (r.consumed_tokens as i64 + 1, r.generated_tokens as i64 + 1),
                Err(_) => (65, 2),
            };
            recs[slot] = CompletionRecord {
                generation: lane.request.generation as i64,
                submission_sequence: fence as i64,
                consumed_tokens: consumed,
                generated_tokens: generated,
                token_id: tok,
                status: 1,
                error_code: 0,
                reserved: 0,
                vector: None,
            };
        }
        recs
    }

    #[test]
    fn complete_inner_bumps_epoch_and_rejects_stale_plan_in_both_pipeline_depths() {
        let mut timing = ExecutionTiming::default();
        timing.gpu_ns[0] = Some(450_000);

        // Depth 1 (submissions empty after completing fence 1): plan created before completion
        // must be rejected as stale after completion, and epoch must advance by +2.
        let mut s_non_pipe = build_decode_scheduler(16, 8);
        let h1 = s_non_pipe.admit(tests::spec(64, 128)).unwrap();
        {
            let r = s_non_pipe.request_mut(h1).unwrap();
            r.phase = RequestPhase::Decode;
            r.consumed_tokens = 64;
            r.scheduled_consumed = 64;
            r.generated_tokens = 1;
        }
        let plan1 = s_non_pipe.plan().unwrap();
        assert_eq!(plan1.kind, GraphKind::Decode);
        s_non_pipe.commit(&plan1, Fence(1)).unwrap();
        let stale_non_pipe = s_non_pipe.plan().unwrap();
        let epoch_before_non_pipe = s_non_pipe.request(h1).unwrap().epoch;
        let recs1 = make_decode_records(&s_non_pipe, &plan1, 1, 77);
        s_non_pipe.complete(Fence(1), &recs1, timing).unwrap();
        assert!(s_non_pipe.submissions.is_empty());
        let epoch_delta_non_pipe = s_non_pipe.request(h1).unwrap().epoch - epoch_before_non_pipe;
        // 4 bumps: per-lane completion update, scheduled_consumed reconciliation,
        // checkpoint-capture cleanup, and post-step page-reservation refill.
        assert_eq!(epoch_delta_non_pipe, 4);
        let err = s_non_pipe
            .commit(&stale_non_pipe, Fence(2))
            .expect_err("plan built before non-pipelined completion must be rejected as stale");
        assert!(
            err.to_string().contains("stale request state"),
            "unexpected error: {err}"
        );

        // Depth 2 (another submission remains in flight when fence 1 completes):
        // plan for `h_a` built before fence 1 completes must likewise be rejected as stale
        // and advance `h_a`'s epoch by the exact same delta (+4) as the non-pipelined path.
        // Using `batch = 1` lets a second higher-urgency decode request `h_b` occupy fence 2
        // without touching `h_a`'s epoch.
        let mut s_pipe = build_decode_scheduler(16, 1);
        let h_a = s_pipe.admit(tests::spec(64, 128)).unwrap();
        {
            let r = s_pipe.request_mut(h_a).unwrap();
            r.phase = RequestPhase::Decode;
            r.consumed_tokens = 64;
            r.scheduled_consumed = 64;
            r.generated_tokens = 1;
        }
        let plan_a1 = s_pipe.plan().unwrap();
        assert_eq!(plan_a1.kind, GraphKind::Decode);
        s_pipe.commit(&plan_a1, Fence(1)).unwrap();

        // Plan `stale_pipe` for `h_a` BEFORE admitting/submitting `h_b` or completing fence 1.
        let stale_pipe = s_pipe.plan().unwrap();
        assert_eq!(stale_pipe.lanes.len(), 1);
        assert_eq!(stale_pipe.lanes[0].request, h_a);

        // Admit a separate decode request `h_b` with fewer remaining output tokens (higher
        // priority in batch=1 decode) and commit it at fence 2 so `submissions` remains
        // non-empty when fence 1 completes without modifying `h_a`'s epoch.
        let h_b = s_pipe.admit(tests::spec(64, 8)).unwrap();
        {
            let r = s_pipe.request_mut(h_b).unwrap();
            r.phase = RequestPhase::Decode;
            r.consumed_tokens = 64;
            r.scheduled_consumed = 64;
            r.generated_tokens = 1;
        }
        let plan_b = s_pipe.plan().unwrap();
        assert_eq!(plan_b.kind, GraphKind::Decode);
        assert_eq!(plan_b.lanes.len(), 1);
        assert_eq!(
            plan_b.lanes[0].request, h_b,
            "expected disjoint second submission on h_b, got {:?}",
            plan_b.lanes
        );
        s_pipe.commit(&plan_b, Fence(2)).unwrap();
        assert_eq!(s_pipe.submissions.len(), 2);

        let epoch_before_pipe = s_pipe.request(h_a).unwrap().epoch;
        assert_eq!(stale_pipe.epochs[0], epoch_before_pipe);

        let recs_a1 = make_decode_records(&s_pipe, &plan_a1, 1, 78);
        s_pipe.complete(Fence(1), &recs_a1, timing).unwrap();
        assert_eq!(
            s_pipe.submissions.len(),
            1,
            "fence 2 must still be in flight so complete_inner took the pipelined branch"
        );
        let epoch_delta_pipe = s_pipe.request(h_a).unwrap().epoch - epoch_before_pipe;
        assert_eq!(
            epoch_delta_pipe, epoch_delta_non_pipe,
            "epoch increment must not depend on pipeline depth"
        );

        let err = s_pipe
            .commit(&stale_pipe, Fence(3))
            .expect_err("plan built before pipelined completion must be rejected as stale");
        assert!(
            err.to_string().contains("stale request state"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn wide_128_lane_pipelined_complete_verifies_pending_by_slot_ceilings_unbounded() {
        let slots = 256;
        let active = 128;
        let mut s = build_decode_scheduler(slots, active);
        let mut handles = Vec::with_capacity(active);
        for _ in 0..active {
            let h = s.admit(tests::spec(64, 128)).unwrap();
            let r = s.request_mut(h).unwrap();
            r.phase = RequestPhase::Decode;
            r.consumed_tokens = 64;
            r.scheduled_consumed = 64;
            r.generated_tokens = 1;
            handles.push(h);
        }
        let plan1 = s.plan().unwrap();
        assert_eq!(plan1.lanes.len(), active);
        s.commit(&plan1, Fence(1)).unwrap();
        let plan2 = s.plan().unwrap();
        assert_eq!(plan2.lanes.len(), active);
        s.commit(&plan2, Fence(2)).unwrap();
        assert_eq!(s.submissions.len(), 2);

        // Cancel a mid-flight lane to test mixed live + cancelled slot accounting above 64 lanes.
        let cancelled = handles[73];
        s.cancel(cancelled).unwrap();

        let ceilings_before = s.pending_by_slot_ceilings();
        for &h in &handles {
            let expected = if h == cancelled {
                0
            } else {
                s.pending_token_ceiling(h) as u64
            };
            assert_eq!(ceilings_before[h.slot as usize], expected);
        }

        let mut timing = ExecutionTiming::default();
        timing.gpu_ns[0] = Some(450_000);
        let recs1 = make_decode_records(&s, &plan1, 1, 91);
        // Exercises the unbounded debug_assert_eq! in complete_inner for all 128 lanes (> 64).
        let gen1 = s.complete(Fence(1), &recs1, timing).unwrap();
        assert_eq!(gen1.len(), active - 1);
        assert_eq!(s.submissions.len(), 1);

        let ceilings_after = s.pending_by_slot_ceilings();
        for &h in &handles {
            if h == cancelled {
                assert_eq!(ceilings_after[h.slot as usize], 0);
            } else {
                assert_eq!(
                    ceilings_after[h.slot as usize],
                    s.pending_token_ceiling(h) as u64
                );
                let r = s.request(h).unwrap();
                assert_eq!(r.scheduled_consumed, r.consumed_tokens + 1);
            }
        }
    }

    #[test]
    #[ignore = "microbenchmark comparing shipped pending_by_slot_ceilings vs pending_token_ceiling at C512"]
    fn bench_shipped_pending_by_slot_ceilings_c512() {
        use std::hint::black_box;
        use std::time::Instant;

        let active = REQUEST_LANES;
        let mut s = build_decode_scheduler(active, active);
        let mut handles = Vec::with_capacity(active);
        for _ in 0..active {
            let h = s.admit(tests::spec(64, 128)).unwrap();
            let r = s.request_mut(h).unwrap();
            r.phase = RequestPhase::Decode;
            r.consumed_tokens = 64;
            r.scheduled_consumed = 64;
            r.generated_tokens = 1;
            handles.push(h);
        }
        let plan = s.plan().unwrap();
        assert_eq!(plan.lanes.len(), active);
        s.commit(&plan, Fence(1)).unwrap();

        let iters = 2_000usize;
        let mut base_us = Vec::with_capacity(3);
        let mut opt_us = Vec::with_capacity(3);
        for _ in 0..3 {
            let t0 = Instant::now();
            let mut sum_base = 0u64;
            for _ in 0..iters {
                for &h in black_box(&handles) {
                    sum_base = sum_base.wrapping_add(s.pending_token_ceiling(h) as u64);
                }
            }
            black_box(sum_base);
            base_us.push(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);

            let t1 = Instant::now();
            let mut sum_opt = 0u64;
            for _ in 0..iters {
                let pending = s.pending_by_slot_ceilings();
                for &h in black_box(&handles) {
                    sum_opt = sum_opt.wrapping_add(pending[h.slot as usize]);
                }
            }
            black_box(sum_opt);
            assert_eq!(sum_base, sum_opt);
            opt_us.push(t1.elapsed().as_secs_f64() * 1e6 / iters as f64);
        }
        base_us.sort_by(f64::total_cmp);
        opt_us.sort_by(f64::total_cmp);
        eprintln!(
            "AB shipped_pending_by_slot_ceilings_c512: base={:.3}us opt={:.3}us speedup={:.2}x (base_runs={base_us:.3?} opt_runs={opt_us:.3?})",
            base_us[1],
            opt_us[1],
            base_us[1] / opt_us[1]
        );
    }
}

mod cache_memory;

#[cfg(test)]
mod boundary_tests;
#[cfg(test)]
mod checkpoint_lifecycle_tests;
#[cfg(test)]
mod dp_ep_tests;
#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
mod policy_tests;

#[cfg(test)]
mod vision_window_tests;

#[cfg(test)]
mod lifecycle_tests;

#[cfg(test)]
mod speculative_lifecycle_tests;
