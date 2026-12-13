/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Expected useful value per time over prepared physical execution shapes.

use super::{
    utility::{LaneValue, ServicePrice, ValueRate, best_cohort, best_two_stage_cohort},
    *,
};

/// Wait duration without forward progress after which a queued prefill request
/// becomes eligible for the single reserved starvation-protection lane in a packed
/// prefill wave (the remaining lanes fill in SJF order so sustained bursts do not
/// collapse into a pure FIFO convoy).
const PACKED_PREFILL_STARVATION_AGE_NS: u64 = 2_000_000_000;

/// Wait duration without forward progress after which a queued prefill request is
/// promoted ahead of larger throughput-maximal candidates in single-lane (`B=1`)
/// prefill selection, avoiding premature FIFO collapse on short bursts while still
/// bounding worst-case wait.
const SINGLE_PREFILL_STARVATION_AGE_NS: u64 = 8_000_000_000;

/// Cadence (in submitted steps) at which single-lane prefill selection forces an
/// oldest-aged FIFO rescue wave when multiple queued requests exceed
/// [`SINGLE_PREFILL_STARVATION_AGE_NS`]. On the intervening `(K - 1) / K` steps
/// during a multi-lane prefill storm, single-lane selection uses SRPT (shortest
/// remaining completing prompt first) so short turns do not stall behind a deep
/// FIFO convoy while tail latency remains strictly bounded.
const SINGLE_PREFILL_AGED_RESCUE_PERIOD: u64 = 3;

/// Snapshot of ready collective work on one rank for DP-EP wave proposals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DpEpReadySummary {
    pub ready_resume_lanes: usize,
    pub ready_decode_lanes: usize,
    pub ready_decode_tokens: usize,
    pub max_decode_width: usize,
    pub ready_prefill_lanes: usize,
    pub ready_encoder_prefill_lanes: usize,
    pub ready_encoder_prefill_tokens: usize,
    pub ready_terminal_prefill_lanes: usize,
    pub ready_terminal_prefill_tokens: usize,
    pub ready_scored_prefill_lanes: usize,
    pub max_single_prefill_tokens: usize,
    pub max_encoder_single_prefill_tokens: usize,
    pub max_terminal_single_prefill_tokens: usize,
}

/// Candidate DP-EP prefill plan whose checkpoint capture quotes have not yet been
/// materialized.
///
/// Proposal scoring inspects only lane work and measured durations, while the collective
/// wave barrier may select decode or a different prefill graph. Keeping checkpoint
/// quoting deferred until [`PrefillProposalPlan::into_scheduled_plan`] avoids quoting
/// and cloning snapshot pools for discarded candidate shapes and decode-winning waves.
#[derive(Clone, Debug)]
pub struct PrefillProposalPlan(ScheduledPlan);

impl PrefillProposalPlan {
    pub fn lanes(&self) -> &[ScheduledLane] {
        &self.0.step.lanes
    }

    pub fn estimated_duration_ns(&self) -> u64 {
        self.0.estimated_duration_ns()
    }

    pub fn cost_freshness(&self) -> CostFreshness {
        self.0.cost_freshness()
    }

    /// Populates checkpoint capture plans and feedback requirements against `scheduler`,
    /// yielding the exact [`ScheduledPlan`] produced by eager `plan_*_prefill`.
    pub fn into_scheduled_plan(mut self, scheduler: &RequestScheduler) -> ScheduledPlan {
        scheduler.with_checkpoint_planning_scope(|| {
            self.0.checkpoint_plans = scheduler.plan_checkpoints(&self.0.step);
            self.0.step.requires_feedback = scheduler.plan_requires_feedback(&self.0);
        });
        self.0
    }
}

pub(super) struct PackedCohort {
    pub(super) mask: LaneMask,
    pub(super) promoted_mask: LaneMask,
    pub(super) lengths: Vec<usize>,
    pub(super) total_work: usize,
    pub(super) total_value: f64,
}

impl PackedCohort {
    pub(super) fn selected(&self) -> usize {
        self.mask.count_ones() as usize
    }

    pub(super) fn promoted_count(&self) -> usize {
        self.promoted_mask.count_ones() as usize
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PolicyConfig {
    pub output_token_value: f64,
    pub token_fairness: f64,
    pub delivery_fairness: f64,
    pub decode_age_price: f64,
    pub terminal_value: f64,
    pub terminal_age_price: f64,
    pub adaptation_ms: f64,
    pub estimate_ttl_ns: u64,
    pub adaptive_verification_alpha: f64,
    pub checkpoint_extra_work_fraction: f64,
    pub coalescing_horizon_tokens: f64,
}

impl Default for PolicyConfig {
    fn default() -> Self {
        Self {
            output_token_value: 64.0,
            token_fairness: 16.0,
            delivery_fairness: 4.0,
            decode_age_price: 0.1,
            terminal_value: 256.0,
            terminal_age_price: 1.0,
            adaptation_ms: 100.0,
            estimate_ttl_ns: 30_000_000_000,
            checkpoint_extra_work_fraction: 0.05,
            adaptive_verification_alpha: 1.0,
            coalescing_horizon_tokens: 64.0,
        }
    }
}

impl PolicyConfig {
    /// Prefer token throughput with token-service fairness, without pricing
    /// the frequency of output bursts or their age separately.
    pub fn throughput() -> Self {
        Self { delivery_fairness: 0.0, decode_age_price: 0.0, ..Self::default() }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RequestAccounting {
    pub arrival_ns: u64,
    pub last_progress_ns: u64,
    pub first_output_wait_ns: u64,
    pub last_output_ns: Option<u64>,
    pub terminal_since_ns: Option<u64>,
    pub last_output_fence: Option<Fence>,
    pub published_deliveries: u64,
    pub committed_prefill_tokens: u64,
    pub committed_output_tokens: u64,
    pub(super) pending_publication_fence: Option<Fence>,
    pub(super) service: service::ServiceAccounting,
}

impl RequestAccounting {
    pub(super) fn credit(
        &mut self,
        prefill: u64,
        output: u32,
        now: u64,
        preserve_first_output_wait: bool,
    ) {
        self.committed_prefill_tokens += prefill;
        self.committed_output_tokens += u64::from(output);
        if prefill != 0 || output != 0 {
            self.last_progress_ns = now;
            if !preserve_first_output_wait {
                self.first_output_wait_ns = now;
            }
        }
    }
}

#[derive(Clone, Copy)]
struct PrefillDiscoveryFit {
    natural_fit: usize,
    seed: (usize, GraphKind),
}

#[derive(Clone, Copy, Default)]
struct PrefillSlotPlan {
    ready: bool,
    cut: Option<usize>,
    terminal_only: bool,
    fit: Option<Option<PrefillDiscoveryFit>>,
}

/// Per-slot memoization of powered speculative survival curves within one pricing pass.
/// Each cache instance is bound to one `optimistic` mode so optimistic and ordinary curves never mix.
pub(super) struct CurveCache {
    optimistic: bool,
    entries: Vec<Option<Vec<f64>>>,
}

impl CurveCache {
    #[cfg(test)]
    pub(super) fn new(optimistic: bool) -> Self {
        Self::with_slots(optimistic, REQUEST_LANES)
    }

    pub(super) fn with_slots(optimistic: bool, slots: usize) -> Self {
        Self {
            optimistic,
            entries: vec![None; slots],
        }
    }

    pub(super) fn get_or_insert_with(
        &mut self,
        slot: usize,
        optimistic: bool,
        build: impl FnOnce() -> Vec<f64>,
    ) -> &[f64] {
        debug_assert_eq!(
            self.optimistic, optimistic,
            "CurveCache cannot mix optimistic and non-optimistic survival curves"
        );
        self.entries[slot].get_or_insert_with(build)
    }

    #[cfg(test)]
    pub(super) fn is_cached(&self, slot: usize) -> bool {
        self.entries[slot].is_some()
    }
}

#[derive(Clone)]
pub(super) struct Candidate {
    pub draft_tokens: usize,
    pub kind: GraphKind,
    pub mask: LaneMask,
    pub batch: usize,
    pub capacity: usize,
    pub packed_token_capacity: usize,
    pub prefill_capacity: usize,
    pub prefill_slot: Option<usize>,
    pub work: usize,
    pub duration_ns: u64,
    pub rate: ValueRate,
    pub feedback: bool,
    pub cold_seed_prefill: bool,
    pub host_lengths: Option<Vec<usize>>,
}

impl Candidate {
    pub(super) fn cost_key(&self) -> cost::Key {
        cost::Key { drafts: self.draft_tokens,
            kind: self.kind,
            batch: self.batch,
            tokens: self.capacity,
            prefill: self.prefill_capacity,
            packed: self.packed_token_capacity,
        }
    }
}

impl RequestScheduler {
    #[cfg(test)]
    pub(super) fn dominates_padding(&self, smaller: Candidate, larger: Candidate) -> bool {
        self.dominates_padding_with(&smaller, &larger,
            || self.candidate_round_lengths(&smaller), || self.candidate_round_lengths(&larger))
    }

    fn candidate_round_lengths(&self, candidate: &Candidate) -> Vec<usize> {
        candidate.host_lengths.clone().unwrap_or_else(||
            self.round_lengths(candidate.mask, candidate.batch, candidate.draft_tokens,
                candidate.capacity, candidate.packed_token_capacity))
    }

    fn dominates_padding_with(&self, smaller: &Candidate, larger: &Candidate,
        short: impl FnOnce() -> Vec<usize>, long: impl FnOnce() -> Vec<usize>) -> bool {
        let rows = |candidate: &Candidate| {
            if candidate.packed_token_capacity != 0 {
                candidate.packed_token_capacity
            } else if candidate.kind == GraphKind::Mixed {
                candidate.prefill_capacity + (candidate.batch - 1) * candidate.capacity
            } else {
                candidate.batch * candidate.capacity
            }
        };
        let physical = |candidate: &Candidate| [candidate.batch, candidate.capacity,
            candidate.prefill_capacity, rows(candidate), candidate.draft_tokens];
        let left = physical(smaller);
        let right = physical(larger);
        if smaller.kind != larger.kind || smaller.mask != larger.mask
            || smaller.prefill_slot != larger.prefill_slot
            || left == right || left.iter().zip(right).any(|(a, b)| *a > b) {
            return false;
        }
        if smaller.kind == GraphKind::Speculative {
            let short = short();
            let long = long();
            let gpu = self.gpu_prefix_allocation(smaller.batch, smaller.draft_tokens, smaller.capacity,
                smaller.packed_token_capacity);
            if gpu && smaller.packed_token_capacity != larger.packed_token_capacity
                && short.iter().sum::<usize>() > smaller.packed_token_capacity { return false; }
            return short == long;
        }
        if smaller.kind.is_prefill() {
            return smaller.work == larger.work
                && match (smaller.host_lengths.as_deref(), larger.host_lengths.as_deref()) {
                    (None, None) => true,
                    (Some(left), Some(right)) => {
                        bits(smaller.mask).all(|slot| left[slot] == right[slot])
                    }
                    _ => false,
                };
        }
        if smaller.capacity == larger.capacity && smaller.prefill_capacity == larger.prefill_capacity {
            return true;
        }
        bits(smaller.mask).all(|slot| {
            let request = self.slots[slot].request.as_ref().unwrap();
            if smaller.prefill_slot == Some(slot) {
                self.prefill_work(request, smaller.prefill_capacity)
                    == self.prefill_work(request, larger.prefill_capacity)
            } else {
                let kind = if smaller.kind == GraphKind::Mixed {
                    if self.speculative_widths.is_empty() { GraphKind::Decode } else { GraphKind::Speculative }
                } else { smaller.kind };
                self.lane_tokens(request, kind, smaller.capacity)
                    == self.lane_tokens(request, kind, larger.capacity)
            }
        })
    }

    pub(super) fn prune_padding(&self, candidates: &mut [Candidate]) -> usize {
        // Only candidates with the same kind, cohort, and prefill row can dominate one
        // another. Domination does not depend on candidate order, and each candidate's
        // round lengths are estimated at most once.
        let dominated = {
            let candidates = &*candidates;
            let group = |index: &usize| {
                let candidate = &candidates[*index];
                (candidate.kind as u8, candidate.mask, candidate.prefill_slot)
            };
            let mut order: Vec<_> = (0..candidates.len()).collect();
            order.sort_unstable_by_key(group);
            let lengths: Vec<std::cell::OnceCell<Vec<usize>>> =
                candidates.iter().map(|_| Default::default()).collect();
            let length = |index: usize| lengths[index].get_or_init(|| self.candidate_round_lengths(&candidates[index])).clone();
            let mut dominated = vec![false; candidates.len()];
            for peers in order.chunk_by(|a, b| group(a) == group(b)) {
                for &index in peers {
                    dominated[index] = peers.iter().any(|&other| self.dominates_padding_with(
                        &candidates[other], &candidates[index], || length(other), || length(index)));
                }
            }
            dominated
        };
        let mut retained = 0;
        for (index, dominated) in dominated.into_iter().enumerate() {
            if !dominated {
                candidates.swap(index, retained);
                retained += 1;
            }
        }
        // Keep dominated candidates in the tail for funded cost-refresh probes.
        retained
    }

    pub fn configure_policy(&mut self, policy: PolicyConfig) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(|s| s.request.is_some()) {
            return Err("scheduling policy must be configured before admission".into());
        }
        if !policy.checkpoint_extra_work_fraction.is_finite()
            || !(0.0..=1.0).contains(&policy.checkpoint_extra_work_fraction) {
            return Err("checkpoint extra work fraction must be finite and within 0..=1".into());
        }
        if !policy.adaptive_verification_alpha.is_finite() || policy.adaptive_verification_alpha <= 0.0 {
            return Err("adaptive verification alpha must be finite and greater than zero".into());
        }
        if !policy.output_token_value.is_finite()
            || policy.output_token_value <= 0.0
            || !policy.adaptation_ms.is_finite()
            || policy.adaptation_ms <= 0.0
            || policy.estimate_ttl_ns == 0
            || [
                policy.token_fairness,
                policy.delivery_fairness,
                policy.decode_age_price,
                policy.terminal_value,
                policy.terminal_age_price,
                policy.coalescing_horizon_tokens,
            ]
            .into_iter()
            .any(|v| !v.is_finite() || v < 0.0)
        {
            return Err("invalid scheduler utility coefficients or estimation intervals".into());
        }
        self.policy = policy;
        self.costs.advance_to(self.now_ns, policy.estimate_ttl_ns);
        Ok(())
    }

    pub fn advance_to(&mut self, now_ns: u64) -> Result<()> {
        if now_ns < self.now_ns {
            return Err("scheduler clock must be monotonic".into());
        }
        self.now_ns = now_ns;
        self.costs.advance_to(now_ns, self.policy.estimate_ttl_ns);
        Ok(())
    }

    pub fn set_arrival(
        &mut self,
        handle: RequestHandle,
        arrival_ns: u64,
        readmitted_output_ns: Option<u64>,
    ) -> Result<()> {
        let request = self.request(handle)?;
        if arrival_ns > self.now_ns
            || readmitted_output_ns.is_some_and(|wait_ns| wait_ns > self.now_ns)
            || request.last_use != Fence(0)
        {
            return Err("arrival must precede admission and be assigned before dispatch".into());
        }
        let request = self.slots[handle.slot as usize].request.as_mut().unwrap();
        request.accounting.arrival_ns = arrival_ns;
        request.accounting.last_progress_ns = arrival_ns;
        request.accounting.first_output_wait_ns =
            readmitted_output_ns.map_or(arrival_ns, |wait_ns| wait_ns.max(arrival_ns));
        Ok(())
    }

    pub fn published_output(&mut self, handle: RequestHandle, fence: Fence) -> Result<()> {
        if fence != self.completed {
            return Err("output publication must be reported before the next completion".into());
        }
        if self.request(handle)?.accounting.pending_publication_fence != Some(fence) {
            return Err(
                "output publication must name the request's latest output completion".into(),
            );
        }
        let accounting = &mut self.slots[handle.slot as usize]
            .request
            .as_mut()
            .unwrap()
            .accounting;
        if accounting.last_output_fence != Some(fence) {
            accounting.published_deliveries += 1;
            accounting.last_output_fence = Some(fence);
            accounting.service.publish(fence, self.policy.adaptation_ms);
        }
        accounting.last_output_ns = Some(self.now_ns);
        Ok(())
    }

    pub(super) fn accounting(&self) -> RequestAccounting {
        RequestAccounting {
            arrival_ns: self.now_ns,
            last_progress_ns: self.now_ns,
            first_output_wait_ns: self.now_ns,
            ..Default::default()
        }
    }
    pub(super) fn request_kind(&self, request: &LiveRequest) -> Option<GraphKind> {
        Some(match request.phase {
            RequestPhase::Initialize => GraphKind::Init,
            RequestPhase::Restore => GraphKind::Restore,
            RequestPhase::Vision => GraphKind::Vision,
            RequestPhase::Prefill => request.prefill_kind(),
            RequestPhase::Resume => GraphKind::Resume,
            RequestPhase::Decode if self.speculative_widths.is_empty() => GraphKind::Decode,
            RequestPhase::Decode => GraphKind::Speculative,
            RequestPhase::Snapshot => GraphKind::Snapshot,
            _ => return None,
        })
    }

    pub(super) fn eligible(&self, request: &LiveRequest) -> bool {
        if request.paused_for_park
            || request.window_snapshot_ready
            || self.request_kind(request).is_none()
            || (request.phase == RequestPhase::Vision && !request.conditioned_inputs_ready)
        {
            return false;
        }
        if request.pending > 0
            && !((request.phase == RequestPhase::Decode
                || (request.phase == RequestPhase::Prefill
                    && !request.prompt_logprobs
                    && request.checkpoint_capture.is_none()
                    && request.scheduled_consumed < request.prefill_limit() as u64
                    && request.scheduled_consumed < request.prompt_tokens as u64))
                && request.pending < 2
                && !request.grammar_constrained)
        {
            return false;
        }
        if request.phase == RequestPhase::Decode {
            request.scheduled_consumed < self.limits.max_sequence_tokens as u64
                && request.generated_tokens as usize + self.pending_ceiling(request)
                    < request.max_new_tokens as usize
                && self.fits_next_rounds(request)
        } else {
            true
        }
    }

    fn prefill_catalog(&self, kind: GraphKind) -> &[usize] {
        match kind {
            GraphKind::ScoredPrefill => &self.scored_prefill_catalog,
            GraphKind::TerminalPrefill => &self.terminal_prefill_catalog,
            _ => &self.prefill_catalog,
        }
    }

    fn prefill_catalog_for_terminal(&self, kind: GraphKind, terminal_only: bool) -> &[usize] {
        self.prefill_catalog(if kind == GraphKind::ScoredPrefill { kind }
            else if terminal_only { GraphKind::TerminalPrefill } else { GraphKind::Prefill })
    }

    pub(super) fn prefill_work(&self, request: &LiveRequest, capacity: usize) -> usize {
        self.prefill_work_through(request, capacity, self.estimated_checkpoint_cut(request))
    }

    pub(super) fn prefill_work_through(&self, request: &LiveRequest, capacity: usize, cut: Option<usize>) -> usize {
        self.prefill_work_from(request, Self::prefill_cursor(request), capacity, cut)
    }

    pub(super) fn prefill_work_from(
        &self,
        request: &LiveRequest,
        start: usize,
        capacity: usize,
        cut: Option<usize>,
    ) -> usize {
        let mut end = cut
            .unwrap_or(request.prompt_tokens)
            .min(start.saturating_add(capacity))
            .min(request.prefill_limit());
        if let Some(span) = request
            .prefill_spans
            .iter()
            .find(|s| s.start < end && end < s.end)
        {
            end = span.start;
        }
        end.saturating_sub(start)
    }

    /// Single ascending catalog pass returning `(natural_fit, seed)`:
    /// - `natural_fit`: smallest registered capacity achieving maximum single-step
    ///   prefill work through `cut`, preserving smaller-capacity tie-break.
    /// - `seed`: smallest eligible registered capacity and its resolved prefill kind,
    ///   used to seed cold prefill discovery while active age-priced lanes wait.
    fn prefill_discovery_capacities_for_terminal(
        &self,
        request: &LiveRequest,
        catalog: &[usize],
        cut: Option<usize>,
        terminal_only: bool,
    ) -> Option<PrefillDiscoveryFit> {
        let mut best: Option<(usize, usize, (usize, GraphKind))> = None;
        for &capacity in catalog {
            let work = self.prefill_work_through(request, capacity, cut);
            if work == 0 {
                continue;
            }
            let resolved = self.resolve_prefill_kind(request, capacity, work, cut);
            if terminal_only && resolved == GraphKind::Prefill {
                continue;
            }
            if self.costs.duration(resolved, 1, capacity).is_none() {
                continue;
            }
            match best {
                None => best = Some((capacity, work, (capacity, resolved))),
                Some((_, best_work, seed)) if work > best_work => {
                    best = Some((capacity, work, seed));
                }
                Some(_) => {}
            }
        }
        best.map(|(natural_fit, _, seed)| PrefillDiscoveryFit { natural_fit, seed })
    }

    /// Whether `[start, request.prompt_tokens)` fits in a single eligible prefill
    /// graph when no checkpoint cut is imposed.
    pub(super) fn fits_single_prefill_from(&self, request: &LiveRequest, start: usize) -> bool {
        if request.prefill_limit() != request.prompt_tokens || start >= request.prompt_tokens {
            return false;
        }
        let remaining = request.prompt_tokens - start;
        let terminal_only = self.prefill_requires_terminal_completion_from(request, start, None);
        let catalog = self.prefill_catalog(if request.prompt_logprobs {
            GraphKind::ScoredPrefill
        } else if terminal_only {
            GraphKind::TerminalPrefill
        } else {
            GraphKind::Prefill
        });
        catalog.iter().copied().any(|capacity| {
            let work = self.prefill_work_from(request, start, capacity, None);
            if work != remaining {
                return false;
            }
            let resolved = self.resolve_prefill_kind_from(request, start, capacity, work, None);
            !(terminal_only && resolved == GraphKind::Prefill)
                && self.costs.prefill_entry(resolved, capacity).is_some()
        })
    }

    /// Whether a completed prefill chunk should carry `first_output_wait_ns` forward
    /// rather than resetting it on progress.
    ///
    /// Preserves the wait clock in two cases:
    /// (1) an armed interior `RetentionRole::Anchor` cut whose pre-chunk remainder
    /// `[request.consumed_tokens, request.prompt_tokens)` fits in one eligible prefill
    /// graph (carries across the forced split and boundary snapshot; we intentionally
    /// do not require `prefill < step.token_capacity` because an anchor caps larger
    /// capacities to the same work, and when `TerminalPrefill` clears `deferred_prefill`
    /// at an interior anchor, `fits_single_prefill_from` runs against the pre-completion
    /// `deferred_prefill` state so it checks the terminal prefill catalog), and
    /// (2) an age-priced non-terminal `Prefill` chunk without a checkpoint capture
    /// under an active age-priced stream (`decode_age_price > 0.0`) whose full uncached
    /// prompt `[request.admission_reused_tokens, request.prompt_tokens)` fit in one
    /// eligible prefill graph, including subsequent chunks while `deferred_prefill` is
    /// set. Multi-chunk prompts exceeding max capacity at admission keep resetting on
    /// chunk progress so their tail cannot jump to a large `TerminalPrefill`.
    pub(super) fn preserves_first_output_wait(
        &self,
        kind: GraphKind,
        request: &LiveRequest,
        record: &CompletionRecord,
        finished: bool,
        prefill: u64,
        output: u32,
    ) -> bool {
        let base_ok = kind.is_prefill()
            && record.status != 3
            && !finished
            && prefill > 0
            && output == 0
            && (record.consumed_tokens as usize) < request.prompt_tokens;
        let anchor_split = !(request.deferred_prefill && kind != GraphKind::TerminalPrefill)
            && request.checkpoint_capture.is_some_and(|capture| {
                capture.role == RetentionRole::Anchor
                    && capture.endpoint == record.consumed_tokens as u64
            })
            && self.fits_single_prefill_from(request, request.consumed_tokens as usize);
        let age_priced_chunk = request.checkpoint_capture.is_none()
            && kind == GraphKind::Prefill
            && self.policy.decode_age_price > 0.0
            && self.has_active_age_priced_stream()
            && self.fits_single_prefill_from(request, request.admission_reused_tokens as usize);
        base_ok && (anchor_split || age_priced_chunk)
    }

    fn prefill_slot_state(&self, plan: &mut PrefillSlotPlan, request: &LiveRequest, age_price: f64) -> (Option<usize>, bool) {
        if !plan.ready {
            plan.cut = self.estimated_checkpoint_cut(request);
            plan.terminal_only = self.prefill_requires_terminal_completion_for_age(request, plan.cut, age_price);
            plan.ready = true;
        }
        (plan.cut, plan.terminal_only)
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_candidate_ns(
        &self, plan: &mut PrefillSlotPlan, request: &LiveRequest, kind: GraphKind, capacity: usize,
        work: usize, age_price: f64, predictor: Option<cost::PrefillPredictor>,
        discovery: cost::PrefillDiscoveryAvailability,
        last_interp: &mut Option<(usize, u64, Option<u64>)>,
    ) -> Option<(u64, bool)> {
        if let Some(p) = predictor {
            return Some((p.predict(work, request.scheduled_consumed), false));
        }
        let fit = *plan.fit.get_or_insert_with(|| {
            let catalog = self.prefill_catalog_for_terminal(
                kind,
                plan.terminal_only || request.deferred_prefill,
            );
            self.prefill_discovery_capacities_for_terminal(
                request, catalog, plan.cut, plan.terminal_only,
            )
        });
        let fit = fit?;
        if age_price > 0.0 {
            if discovery.has_measured_decode && !discovery.has_measured_prefill_peer(kind) {
                if discovery.yield_backed_off_cold_seed && discovery.cold_seed_backed_off(kind) {
                    return None;
                }
                if !discovery.cold_seed_exhausted(kind) {
                    return (fit.seed == (capacity, kind)).then_some((0, true));
                }
            }
            if capacity <= fit.natural_fit {
                let interp = match *last_interp {
                    Some((w, pos, res)) if w == work && pos == request.scheduled_consumed => res,
                    _ => {
                        let res = self.costs.interpolated_prefill_duration(kind, capacity, work, request.scheduled_consumed);
                        *last_interp = Some((work, request.scheduled_consumed, res));
                        res
                    }
                };
                if let Some(ns) = interp { return Some((ns, false)); }
            }
        }
        (fit.natural_fit == capacity).then_some((0, false))
    }

    fn is_unmeasured_candidate(&self, candidate: &Candidate) -> bool {
        candidate.rate.duration_ns == 0
            || self.costs.observation(candidate.cost_key()).and_then(|(_, observed, _)| observed).is_none()
    }

    pub fn submission_window_available(&self, duration_ns: u64) -> bool {
        self.submissions.len() < 2
            && !self.submissions.values().any(|s| s.requires_feedback)
            && (self.submissions.is_empty() || duration_ns > 0)
            && self.window_remaining().is_some()
    }

    pub(super) fn window_remaining(&self) -> Option<u64> {
        let Some((_, first)) = self.submissions.first_key_value() else {
            return Some(0);
        };
        if self.now_ns >= first.expected_finish_ns {
            return None;
        }
        Some(
            self.submissions
                .last_key_value()
                .unwrap()
                .1
                .expected_finish_ns
                .saturating_sub(self.now_ns),
        )
    }

    /// Unscaled per-prefill-token coalescing continuation value (in log form)
    /// pricing the steady-state decode-batch efficiency gain (`K -> K + m`)
    /// unlocked over a bounded output horizon when queued prefills join an
    /// under-batched active decode cohort.
    fn coalescing_prefill_log_bonus(&self) -> Vec<f64> {
        let lanes = self.slots.len();
        let mut bonus_log = vec![f64::NEG_INFINITY; lanes];
        if self.policy.coalescing_horizon_tokens <= 0.0 {
            return bonus_log;
        }
        let mut decoder_slots = vec![0usize; lanes];
        let mut decoder_rems = vec![0usize; lanes];
        let mut decoder_count = 0usize;
        let mut prefillers = vec![(0usize, 0usize, 0usize); lanes];
        let mut prefiller_count = 0usize;
        for (slot, entry) in self.slots.iter().enumerate() {
            let Some(r) = entry
                .request
                .as_ref()
                .filter(|r| !terminal_cleanup(r) && self.request_kind(r).is_some())
            else {
                continue;
            };
            if r.consumed_tokens >= r.prompt_tokens as u64 {
                if r.generated_tokens > 0
                    && r.generated_tokens < r.max_new_tokens
                    && r.scheduled_consumed < self.limits.max_sequence_tokens as u64
                {
                    let rem = ((r.max_new_tokens - r.generated_tokens) as usize)
                        .min(self.limits.max_sequence_tokens.saturating_sub(r.scheduled_consumed as usize));
                    if rem > 0 {
                        decoder_slots[decoder_count] = slot;
                        decoder_rems[decoder_count] = rem;
                        decoder_count += 1;
                    }
                }
            } else if !r.prompt_logprobs && r.scheduled_consumed < r.prompt_tokens as u64 {
                let initial_prefill = r.initial_prefill_tokens();
                let post_prefill = (r.max_new_tokens as usize)
                    .min(self.limits.max_sequence_tokens.saturating_sub(r.prompt_tokens))
                    .saturating_sub(1);
                if post_prefill > 0 {
                    prefillers[prefiller_count] = (slot, initial_prefill, post_prefill);
                    prefiller_count += 1;
                }
            }
        }
        if decoder_count == 0 || prefiller_count == 0 {
            return bonus_log;
        }
        let max_drafts = self.capabilities.completion_token_capacity.saturating_sub(1);
        let mut mean_curve = Vec::new();
        if !self.speculative_widths.is_empty() && max_drafts > 0 {
            mean_curve.resize(max_drafts, 0.0f64);
            for &slot in &decoder_slots[..decoder_count] {
                let r = self.slots[slot].request.as_ref().unwrap();
                let curve = self.powered_curve(r, false);
                for (dst, src) in mean_curve.iter_mut().zip(curve.iter()) {
                    *dst += *src;
                }
            }
            let inv = 1.0 / decoder_count as f64;
            for value in &mut mean_curve {
                *value *= inv;
            }
        }
        let expected_at = |eff_width: f64| -> f64 {
            if eff_width <= 1.0 || mean_curve.is_empty() {
                return 1.0;
            }
            let drafts = eff_width - 1.0;
            let full = (drafts.floor() as usize).min(mean_curve.len());
            let frac = (drafts - full as f64).clamp(0.0, 1.0);
            let mut sum = 1.0 + mean_curve[..full].iter().sum::<f64>();
            if full < mean_curve.len() {
                sum += frac * mean_curve[full];
            }
            sum
        };
        fn mean_capped(rems: &[usize], cap: f64) -> f64 {
            rems.iter().map(|&rem| (rem as f64).min(cap)).sum::<f64>() / rems.len() as f64
        }
        let best_decode_rate = |n_streams: usize| -> f64 {
            let mut best = 0.0f64;
            if self.speculative_widths.is_empty() {
                for &batch in self.costs.batches(GraphKind::Decode) {
                    if let Some(ns) = self.costs.duration(GraphKind::Decode, batch, 1).filter(|&n| n > 0) {
                        let served = n_streams.min(batch) as f64;
                        let ms = ns as f64 / 1e6;
                        best = best.max(served / ms);
                    }
                }
            } else {
                let mut saw_packed = false;
                for shape in self.costs.packed_round_shapes() {
                    saw_packed = true;
                    if shape.nanos == 0
                        || shape.batch > self.limits.request_slots
                        || !self.speculative_widths_for(shape.batch).contains(&shape.width)
                    {
                        continue;
                    }
                    let served = n_streams.min(shape.batch);
                    let max_per_lane = (shape.drafts + 1).min(shape.width) as f64;
                    let packed_per_lane = if shape.tokens > 0 {
                        shape.tokens as f64 / served as f64
                    } else {
                        max_per_lane
                    };
                    let eff_width = max_per_lane.min(packed_per_lane).max(1.0);
                    let mean_out = mean_capped(&decoder_rems[..decoder_count], expected_at(eff_width));
                    let ms = shape.nanos as f64 / 1e6;
                    best = best.max(served as f64 * mean_out / ms);
                }
                if !saw_packed {
                    for &(batch, ref widths) in &self.speculative_catalog {
                        for &width in widths {
                            if let Some(ns) = self.costs.duration(GraphKind::Speculative, batch, width).filter(|&n| n > 0) {
                                let served = n_streams.min(batch);
                                let mean_out = mean_capped(&decoder_rems[..decoder_count], expected_at(width as f64));
                                let ms = ns as f64 / 1e6;
                                best = best.max(served as f64 * mean_out / ms);
                            }
                        }
                    }
                }
            }
            best
        };
        let base_rate = best_decode_rate(decoder_count);
        if base_rate <= 0.0 {
            return bonus_log;
        }
        let mut best_surplus_per_horizon = 0.0f64;
        for added in 1..=prefiller_count {
            let next_rate = best_decode_rate(decoder_count + added);
            if next_rate > base_rate {
                let total = (decoder_count + added) as f64;
                let multiplier = (total / added as f64) * (1.0 - base_rate / next_rate);
                // Value the unlocked batch-efficiency throughput surplus at intrinsic
                // `output_token_value` so coalescing never amplifies low-rate fairness
                // prices into starving active decoders during long prefills.
                best_surplus_per_horizon =
                    best_surplus_per_horizon.max(self.policy.output_token_value * multiplier);
            }
        }
        if best_surplus_per_horizon <= 0.0 {
            return bonus_log;
        }
        for &(slot, initial_prefill, post_prefill) in &prefillers[..prefiller_count] {
            let ph = self.policy.coalescing_horizon_tokens.min(post_prefill as f64);
            let horizon = mean_capped(&decoder_rems[..decoder_count], ph);
            // Amortize the unlocked coalescing surplus uniformly across the prefiller's
            // uncached prompt tokens so total credit sums to 1x regardless of chunking
            // and chunk sizing stays smooth under active decode waiting age.
            let per_token = (best_surplus_per_horizon * horizon) / initial_prefill as f64;
            if per_token.is_finite() && per_token > 0.0 {
                bonus_log[slot] = per_token.ln();
            }
        }
        bonus_log
    }

    pub(super) fn lane_values(&self, window_ns: u64) -> (Vec<LaneValue>, f64, f64) {
        let lanes = self.slots.len();
        let mut values = vec![LaneValue::default(); lanes];
        let count = self
            .slots
            .iter()
            .filter_map(|s| s.request.as_ref())
            .filter(|r| self.request_kind(r).is_some())
            .count()
            .max(1);
        let mut token_log = vec![f64::NEG_INFINITY; lanes];
        let mut delivery_log = token_log.clone();
        let coalesce_log = self.coalescing_prefill_log_bonus();
        let rates: Vec<_> = (0..lanes)
            .map(|slot| {
                self.slots
                    .get(slot)
                    .and_then(|s| s.request.as_ref())
                    .filter(|r| self.request_kind(r).is_some())
                    .map(|r| self.service_rates(r))
                    .unwrap_or_default()
            })
            .collect();
        let delivery_rates: Vec<_> = rates.iter().map(|&(_, d)| d).collect();
        let (references, incumbent_decode_batch_ms) =
            self.delivery_references_and_decode_batch(&delivery_rates);
        let mut scale = 0.0f64
            .max(self.policy.output_token_value.ln())
            .max(self.policy.decode_age_price.ln())
            .max(self.policy.terminal_value.ln())
            .max(self.policy.terminal_age_price.ln());
        for (slot, entry) in self.slots.iter().enumerate() {
            let Some(r) = entry
                .request
                .as_ref()
                .filter(|r| self.request_kind(r).is_some())
            else {
                continue;
            };
            let (tokens, deliveries) = rates[slot];
            if terminal_cleanup(r) {
                values[slot].terminal = self.policy.terminal_value;
                values[slot].age_ms = self.now_ns.saturating_add(window_ns).saturating_sub(
                    r.accounting.terminal_since_ns.expect("terminal retirement has a start time"),
                ) as f64 / 1e6;
                if let Some(reference) = references[slot] {
                    values[slot].reference_delivery_ms = reference.excluded_wait_ms;
                    values[slot].age_price = self.policy.terminal_age_price;
                }
                continue;
            }
            let service = self.projected_service(r);
            if let Some(rate) = tokens {
                let mut price = service
                    .tokens
                    .unwrap_or_else(|| ServicePrice::initial(rate / count as f64));
                if let Some(previous) = service.prefill_rate {
                    if r.consumed_tokens < r.prompt_tokens as u64 {
                        price.rebase(previous, rate);
                    } else {
                        price.rebase_upward(previous, rate);
                    }
                }
                token_log[slot] = price.log_price(self.policy.token_fairness);
            }
            if let Some(reference) = references[slot].filter(|_| deliveries.is_some()) {
                delivery_log[slot] = service
                    .deliveries
                    .unwrap_or_else(|| ServicePrice::initial(reference.served_share))
                    .log_price(self.policy.delivery_fairness);
                values[slot].reference_delivery_ms = reference.excluded_wait_ms;
                values[slot].age_price = self.policy.decode_age_price;
                let last_delivery = self.submissions.values().filter(|submission|
                    matches!(submission.kind, GraphKind::Decode | GraphKind::Speculative)
                    && submission.lanes.iter().any(|lane| lane.request == r.handle))
                    .map(|submission| submission.expected_finish_ns).max()
                    .unwrap_or_else(|| r.accounting.last_output_ns.unwrap_or(r.accounting.last_progress_ns));
                values[slot].age_ms = self.now_ns.saturating_add(window_ns)
                    .saturating_sub(last_delivery) as f64 / 1e6;
            } else if r.consumed_tokens < r.prompt_tokens as u64
                && r.max_new_tokens > 0
                && self.policy.decode_age_price > 0.0
                && incumbent_decode_batch_ms > 0.0
            {
                let wait_start = self
                    .submissions
                    .values()
                    .filter(|submission| {
                        submission.lanes.iter().enumerate().any(|(row, lane)| {
                            lane.request == r.handle && submission.lane_kind(row).is_prefill()
                        })
                    })
                    .map(|submission| submission.expected_finish_ns)
                    .max()
                    .unwrap_or(r.accounting.first_output_wait_ns);
                let age_ms = self
                    .now_ns
                    .saturating_add(window_ns)
                    .saturating_sub(wait_start) as f64
                    / 1e6;
                values[slot].first_output_value = if age_ms > 0.0 {
                    incumbent_decode_batch_ms * age_ms
                } else {
                    0.0
                };
            }
            scale = scale
                .max(token_log[slot])
                .max(delivery_log[slot])
                .max(coalesce_log[slot]);
        }
        let unit = (-scale).exp();
        let scaled_decode_age_price = self.policy.decode_age_price * unit;
        let mut age_price = 0.0;
        for (slot, value) in values.iter_mut().enumerate() {
            value.prefill_token =
                unit + (token_log[slot] - scale).exp() + (coalesce_log[slot] - scale).exp();
            value.output_token =
                self.policy.output_token_value * unit + (token_log[slot] - scale).exp();
            value.delivery = (delivery_log[slot] - scale).exp();
            value.terminal *= unit;
            value.age_price *= unit;
            if value.first_output_value > 0.0 {
                value.first_output_value *= scaled_decode_age_price;
            }
            age_price += value.age_price;
        }
        (values, age_price, scale)
    }

    fn next_progress(
        &self,
        r: &LiveRequest,
        value: LaneValue,
        curves: &mut CurveCache,
    ) -> Option<(u64, f64)> {
        let mut best: Option<(ValueRate, f64)> = None;
        let mut consider = |ns, work| {
            let rate = ValueRate::new(ns, work, 0.0);
            if best.is_none_or(|(old, _)| rate.compare(old).is_gt()) {
                best = Some((rate, work));
            }
        };
        if r.consumed_tokens < r.prompt_tokens as u64 {
            let cut = self.estimated_checkpoint_cut(r);
            let terminal_only = self.prefill_requires_terminal_completion(r, cut);
            let catalog = self
                .prefill_catalog_for_terminal(r.prefill_kind(), terminal_only || r.deferred_prefill);
            let mut natural_fit = None;
            for &capacity in catalog {
                let work = self.prefill_work_through(r, capacity, cut);
                if work == 0 {
                    continue;
                }
                let kind = self.resolve_prefill_kind(r, capacity, work, cut);
                if terminal_only && kind == GraphKind::Prefill {
                    continue;
                }
                if let Some(ns) = self.costs.prefill_duration(kind, capacity, work, r.scheduled_consumed) {
                    if ns == 0
                        && *natural_fit.get_or_insert_with(|| {
                            self.prefill_discovery_capacities_for_terminal(
                                r,
                                catalog,
                                cut,
                                terminal_only,
                            )
                            .map(|fit| fit.natural_fit)
                        }) != Some(capacity)
                    {
                        continue;
                    }
                    consider(
                        ns,
                        value.prefill_within(
                            work,
                            r.initial_prefill_tokens(),
                            r.scheduled_consumed + work as u64 == r.prompt_tokens as u64,
                        ),
                    );
                }
            }
        } else {
            if r.generated_tokens == 0 || self.speculative_widths.is_empty() {
                let kind = if r.generated_tokens == 0 {
                    GraphKind::Resume
                } else {
                    GraphKind::Decode
                };
                for &batch in self.costs.batches(kind) {
                    if let Some(ns) = self.costs.duration(kind, batch, 1) {
                        consider(ns, value.decode(1.0, ns as f64 / 1e6));
                    }
                }
            } else {
                for &(batch, ref widths) in &self.speculative_catalog {
                    for &width in widths {
                        if let Some(ns) = self.speculative_duration(r, batch, width) {
                            let grammar_width = self.packed_grammar_width_for_batch_width(batch, width);
                            let expected = self.cached_expected_tokens(
                                r,
                                self.speculative_tokens_with_grammar(r, width, grammar_width),
                                false,
                                curves,
                            );
                            consider(ns, value.decode(expected, ns as f64 / 1e6));
                        }
                    }
                }
            }
        }
        for &(batch, width, prefill) in &self.mixed_catalog {
            let Some(predictor) = self.costs.mixed_entry(batch, width, prefill) else {
                continue;
            };
            if r.consumed_tokens < r.prompt_tokens as u64
                && !r.prompt_logprobs
                && !r.deferred_prefill
            {
                let cut = self.estimated_checkpoint_cut(r);
                if self.prefill_requires_terminal_completion(r, cut) {
                    continue;
                }
                let work = self.prefill_work_through(r, prefill, cut);
                if work > 0 {
                    let ns = predictor.map_or(0, |p| p.predict(work, r.scheduled_consumed));
                    consider(
                        ns,
                        value.prefill_within(
                            work,
                            r.initial_prefill_tokens(),
                            r.scheduled_consumed + work as u64 == r.prompt_tokens as u64,
                        ),
                    );
                }
            } else if r.consumed_tokens >= r.prompt_tokens as u64 && r.generated_tokens > 0 {
                let ns = predictor.map_or(0, |p| p.predict(0, 0));
                let expected = if self.speculative_widths.is_empty() {
                    1.0
                } else {
                    self.cached_expected_tokens(
                        r,
                        self.speculative_tokens(r, width),
                        false,
                        curves,
                    )
                };
                consider(ns, value.decode(expected, ns as f64 / 1e6));
            }
        }
        best.map(|(rate, value)| (rate.duration_ns, value))
    }

    fn prerequisite_value(
        &self,
        r: &LiveRequest,
        kind: GraphKind,
        duration_ns: u64,
        value: LaneValue,
        curves: &mut CurveCache,
    ) -> f64 {
        if terminal_cleanup(r) {
            let ms = duration_ns as f64 / 1e6;
            return value.finish(ms, ms);
        }
        let Some((mut following, work)) = self.next_progress(r, value, curves) else {
            return 0.0;
        };
        if duration_ns == 0 || following == 0 {
            return work;
        }
        let next_window = r.following_conditioned_window();
        if next_window.is_some() {
            let restore = self
                .costs
                .batches(GraphKind::Restore)
                .iter()
                .copied()
                .filter_map(|batch| self.costs.duration(GraphKind::Restore, batch, 1))
                .min()
                .unwrap_or(0);
            if restore == 0 {
                return work;
            }
            following = following.saturating_add(restore);
        }
        let patches = next_window.map_or(&r.vision_patches, |window| &window.patches);
        let skip = usize::from(kind == GraphKind::Vision);
        for patches in patches.iter().skip(skip) {
            let cost = self
                .capabilities
                .vision
                .patch_capacities
                .iter()
                .filter(|n| *n >= patches)
                .filter_map(|n| self.costs.duration(GraphKind::Vision, 1, *n))
                .min()
                .unwrap_or(0);
            if cost == 0 {
                return work;
            }
            following = following.saturating_add(cost);
        }
        work * duration_ns as f64 / duration_ns.saturating_add(following) as f64
    }

    fn following_kind(&self, r: &LiveRequest, kind: GraphKind) -> Option<GraphKind> {
        let phase = match kind {
            GraphKind::Snapshot => r.boundary_capture?.resume,
            GraphKind::Init | GraphKind::Restore | GraphKind::Vision => {
                if r.vision_patches.len() > usize::from(kind == GraphKind::Vision) {
                    return None;
                }
                if r.consumed_tokens == r.prompt_tokens as u64 {
                    RequestPhase::Resume
                } else {
                    RequestPhase::Prefill
                }
            }
            _ => return None,
        };
        match phase {
            RequestPhase::Prefill => Some(r.prefill_kind()),
            RequestPhase::Resume => Some(GraphKind::Resume),
            RequestPhase::Decode if self.speculative_widths.is_empty() => Some(GraphKind::Decode),
            RequestPhase::Decode => Some(GraphKind::Speculative),
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn continuation_candidate(
        &self,
        kind: GraphKind,
        capacity: usize,
        duration_ns: u64,
        first_offers: &[(usize, f64)],
        values: &[LaneValue],
        age_price: f64,
        discovery: cost::PrefillDiscoveryAvailability,
        curves: &mut CurveCache,
    ) -> Option<(LaneMask, ValueRate)> {
        if !matches!(
            kind,
            GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot | GraphKind::Vision
        ) {
            return None;
        }
        let lanes = self.slots.len();
        let mut prefill_plans = vec![PrefillSlotPlan::default(); lanes];
        let mut min_solo_ordinary_seed: Option<usize> = None;
        let mask: LaneMask = first_offers.iter().map(|&(slot, _)| slot).collect();
        let fill = |selected: LaneMask| {
            let count = selected.count_ones() as usize;
            if count == capacity {
                return selected;
            }
            let mut remaining = Vec::with_capacity(first_offers.len());
            for &offer in first_offers {
                if !selected.contains(offer.0) {
                    remaining.push(offer);
                }
            }
            selected | best_cohort(&remaining, capacity - count)
        };
        let mut best: Option<(LaneMask, ValueRate)> = None;
        let mut consider = |following: GraphKind, batch, width, prefill| {
            if following.is_prefill() {
                let Some(predictor) = self.costs.prefill_entry(following, width) else {
                    return;
                };
                let first_ms = duration_ns as f64 / 1e6;
                let mut last_interp: Option<(usize, u64, Option<u64>)> = None;
                for slot in bits(mask) {
                    let request = self.slots[slot].request.as_ref().unwrap();
                    if terminal_cleanup(request) {
                        continue;
                    }
                    let Some(promoted_kind) = self.following_kind(request, kind) else {
                        continue;
                    };
                    let matches_kind = if following == GraphKind::TerminalPrefill {
                        promoted_kind == GraphKind::Prefill
                    } else {
                        promoted_kind == following
                    };
                    if !matches_kind {
                        continue;
                    }
                    let (cut, terminal_only) = self.prefill_slot_state(&mut prefill_plans[slot], request, age_price);
                    if following == GraphKind::Prefill && terminal_only { continue; }
                    let work = self.prefill_work_through(request, width, cut);
                    if work == 0 || (matches!(following, GraphKind::Prefill | GraphKind::TerminalPrefill)
                        && self.resolve_prefill_kind(request, width, work, cut) != following)
                    {
                        continue;
                    }
                    let Some((ns, cold_seed)) = self.prefill_candidate_ns(
                        &mut prefill_plans[slot], request, following, width, work, age_price, predictor, discovery, &mut last_interp,
                    ) else {
                        continue;
                    };
                    if cold_seed
                        && matches!(following, GraphKind::Prefill | GraphKind::TerminalPrefill)
                    {
                        min_solo_ordinary_seed =
                            Some(min_solo_ordinary_seed.map_or(width, |m| m.min(width)));
                    }
                    let horizon = if ns == 0 || duration_ns == 0 {
                        0
                    } else {
                        ns.saturating_add(duration_ns)
                    };
                    let total_ms = horizon as f64 / 1e6;
                    let mut value =
                        self.prefill_lane_value(request, following, work, values[slot]);
                    let mut selected = LaneMask::bit(slot);
                    self.fill_finishing_lanes(
                        mask,
                        &mut selected,
                        &mut value,
                        capacity.saturating_sub(1),
                        first_ms,
                        total_ms,
                        values,
                    );
                    let rate = ValueRate::new(horizon, value, age_price);
                    if best.is_none_or(|(_, old)| rate.compare(old).is_gt()) {
                        best = Some((fill(selected), rate));
                    }
                }
                return;
            }
            let mixed_predictor = if following == GraphKind::Mixed {
                let Some(predictor) = self.costs.mixed_entry(batch, width, prefill) else {
                    return;
                };
                predictor
            } else {
                None
            };
            if following == GraphKind::Mixed
                && let Some(pred) = mixed_predictor
                && !pred.is_constant()
            {
                let first_ms = duration_ns as f64 / 1e6;
                let decode = if self.speculative_widths.is_empty() {
                    GraphKind::Decode
                } else {
                    GraphKind::Speculative
                };
                let mut prompt_offers = vec![(0usize, 0usize, 0u64, false); lanes];
                let mut prompt_count = 0usize;
                for (slot, entry) in self.slots.iter().enumerate() {
                    let Some(request) = entry.request.as_ref() else {
                        continue;
                    };
                    let offered = mask.contains(slot);
                    if offered && terminal_cleanup(request) {
                        continue;
                    }
                    let promoted_kind = offered
                        .then(|| self.following_kind(request, kind))
                        .flatten();
                    let ready_kind = self
                        .eligible(request)
                        .then(|| self.request_kind(request))
                        .flatten();
                    let promoted = if promoted_kind == Some(GraphKind::Prefill)
                        && !request.deferred_prefill
                    {
                        true
                    } else if ready_kind == Some(GraphKind::Prefill) && !request.deferred_prefill {
                        false
                    } else {
                        continue;
                    };
                    let cut = self.estimated_checkpoint_cut(request);
                    let work = self.prefill_work_through(request, prefill, cut);
                    if work == 0 {
                        continue;
                    }
                    prompt_offers[prompt_count] =
                        (slot, work, request.scheduled_consumed, promoted);
                    prompt_count += 1;
                }
                let mut eval_mixed = |ns: u64, prompt: Option<(usize, usize, bool)>| {
                    let horizon = if ns == 0 || duration_ns == 0 {
                        0
                    } else {
                        ns.saturating_add(duration_ns)
                    };
                    let total_ms = horizon as f64 / 1e6;
                    let preceding = if horizon == 0 { 0 } else { duration_ns };
                    let mut preparing = vec![(0usize, 0.0); lanes];
                    let mut ready = vec![(0usize, 0.0); lanes];
                    let mut finishing = vec![(0usize, 0.0); lanes];
                    let (mut p, mut r, mut f) = (0, 0, 0);
                    for (slot, entry) in self.slots.iter().enumerate() {
                        let Some(request) = entry.request.as_ref() else {
                            continue;
                        };
                        let offered = mask.contains(slot);
                        if offered && terminal_cleanup(request) {
                            finishing[f] = (slot, values[slot].finish(first_ms, total_ms));
                            f += 1;
                            continue;
                        }
                        let promoted_kind = offered
                            .then(|| self.following_kind(request, kind))
                            .flatten();
                        let ready_kind = self
                            .eligible(request)
                            .then(|| self.request_kind(request))
                            .flatten();
                        let promoted = if promoted_kind == Some(decode) {
                            true
                        } else if ready_kind == Some(decode) {
                            false
                        } else {
                            continue;
                        };
                        let offer = (
                            slot,
                            self.cached_lane_value_within(
                                request,
                                decode,
                                width,
                                preceding,
                                horizon,
                                values[slot],
                                curves,
                            ),
                        );
                        if promoted {
                            preparing[p] = offer;
                            p += 1;
                        } else {
                            ready[r] = offer;
                            r += 1;
                        }
                    }
                    let preparing_prompt = usize::from(prompt.is_some_and(|(_, _, pr)| pr));
                    let Some((mut selected, _, mut value)) =
                        best_two_stage_cohort(
                            &preparing[..p],
                            &ready[..r],
                            &finishing[..f],
                            capacity - preparing_prompt,
                            batch - usize::from(prompt.is_some()),
                            1 - preparing_prompt,
                        )
                    else {
                        return;
                    };
                    if let Some((slot, work, promoted)) = prompt {
                        let request = self.slots[slot].request.as_ref().unwrap();
                        value += self.cached_lane_value_for_tokens_within(
                            request,
                            GraphKind::Prefill,
                            work,
                            preceding,
                            horizon,
                            values[slot],
                            curves,
                        );
                        if promoted {
                            selected.insert(slot);
                        }
                    }
                    let rate = ValueRate::new(horizon, value, age_price);
                    if best.is_none_or(|(_, old)| rate.compare(old).is_gt()) {
                        best = Some((fill(selected), rate));
                    }
                };
                eval_mixed(pred.predict(0, 0), None);
                for &(slot, work, start_pos, promoted) in &prompt_offers[..prompt_count] {
                    eval_mixed(pred.predict(work, start_pos), Some((slot, work, promoted)));
                }
                return;
            }
            let ns = if following == GraphKind::Speculative {
                // The full B x W graph is already included in the packed round aggregate.
                self.costs.packed_round_duration(batch, width)
            } else if following == GraphKind::Mixed {
                Some(mixed_predictor.map_or(0, |p| p.predict(0, 0)))
            } else {
                self.costs.shape_duration(following, batch, width, prefill)
            };
            let Some(ns) = ns else {
                return;
            };
            let horizon = if ns == 0 || duration_ns == 0 {
                0
            } else {
                ns.saturating_add(duration_ns)
            };
            let total_ms = horizon as f64 / 1e6;
            let first_ms = duration_ns as f64 / 1e6;
            let mut preparing = vec![(0, 0.0); lanes];
            let mut ready = vec![(0, 0.0); lanes];
            let mut finishing = vec![(0, 0.0); lanes];
            let mut prompts: [Option<(usize, f64)>; 2] = [None, None];
            let (mut p, mut r, mut f) = (0, 0, 0);
            let mixed = following == GraphKind::Mixed;
            let decode = if self.speculative_widths.is_empty() {
                GraphKind::Decode
            } else {
                GraphKind::Speculative
            };
            for (slot, entry) in self.slots.iter().enumerate() {
                let Some(request) = entry.request.as_ref() else {
                    continue;
                };
                let offered = mask.contains(slot);
                if offered && terminal_cleanup(request) {
                    finishing[f] = (slot, values[slot].finish(first_ms, total_ms));
                    f += 1;
                    continue;
                }
                let promoted_kind = offered
                    .then(|| self.following_kind(request, kind))
                    .flatten();
                let ready_kind = self
                    .eligible(request)
                    .then(|| self.request_kind(request))
                    .flatten();
                let accepts = |k: GraphKind| {
                    if mixed {
                        (k == GraphKind::Prefill && !request.deferred_prefill) || k == decode
                    } else {
                        k == following
                    }
                };
                let (role, promoted) = if let Some(k) = promoted_kind.filter(|k| accepts(*k)) {
                    (k, true)
                } else if let Some(k) = ready_kind.filter(|k| accepts(*k)) {
                    (k, false)
                } else {
                    continue;
                };
                let extent = if mixed && role == GraphKind::Prefill {
                    prefill
                } else {
                    width
                };
                if role.is_prefill() {
                    let cut = self.estimated_checkpoint_cut(request);
                    if self.prefill_work_through(request, extent, cut) == 0 {
                        continue;
                    }
                }
                let preceding = if horizon == 0 { 0 } else { duration_ns };
                let offer = (
                    slot,
                    self.cached_lane_value_within(
                        request,
                        role,
                        extent,
                        preceding,
                        horizon,
                        values[slot],
                        curves,
                    ),
                );
                if mixed && role == GraphKind::Prefill {
                    let best = &mut prompts[usize::from(promoted)];
                    if best.is_none_or(|(_, value)| offer.1 > value) {
                        *best = Some(offer);
                    }
                    continue;
                }
                if promoted {
                    preparing[p] = offer;
                    p += 1;
                } else {
                    ready[r] = offer;
                    r += 1;
                }
            }
            for prompt in std::iter::once(None).chain(prompts.into_iter().enumerate().filter_map(
                |(promoted, offer)| offer.map(|(slot, value)| Some((slot, value, promoted == 1))),
            )) {
                let preparing_prompt = usize::from(prompt.is_some_and(|(_, _, promoted)| promoted));
                let Some((mut selected, _, mut value)) = best_two_stage_cohort(
                    &preparing[..p],
                    &ready[..r],
                    &finishing[..f],
                    capacity - preparing_prompt,
                    batch - usize::from(prompt.is_some()),
                    1 - preparing_prompt,
                ) else {
                    continue;
                };
                if let Some((slot, work, promoted)) = prompt {
                    value += work;
                    if promoted {
                        selected.insert(slot);
                    }
                }
                let rate = ValueRate::new(horizon, value, age_price);
                if best.is_none_or(|(_, old)| rate.compare(old).is_gt()) {
                    best = Some((fill(selected), rate));
                }
            }
        };
        for &width in &self.prefill_catalog {
            consider(GraphKind::Prefill, 1, width, 0);
        }
        for &width in &self.terminal_prefill_catalog {
            consider(GraphKind::TerminalPrefill, 1, width, 0);
        }
        for &width in &self.scored_prefill_catalog {
            consider(GraphKind::ScoredPrefill, 1, width, 0);
        }
        for &batch in self.costs.batches(GraphKind::Resume) {
            consider(GraphKind::Resume, batch, 1, 0);
        }
        if self.speculative_widths.is_empty() {
            for &batch in self.costs.batches(GraphKind::Decode) {
                consider(GraphKind::Decode, batch, 1, 0);
            }
        } else {
            for &(batch, ref widths) in &self.speculative_catalog {
                for &width in widths {
                    consider(GraphKind::Speculative, batch, width, 0);
                }
            }
        }
        for &(batch, width, prefill) in &self.mixed_catalog {
            consider(GraphKind::Mixed, batch, width, prefill);
        }
        drop(consider);
        let cold_seed_packed = age_price > 0.0
            && discovery.has_measured_decode
            && !discovery.has_measured_ordinary_prefill;
        let mut smallest_packed_seed: Option<(usize, usize, usize, u8, PackedCohort)> = None;
        for &(following, batch, width, packed) in &self.packed_prefill_catalog {
            let Some(raw_ns) = self.costs.packed_prefill_duration(following, batch, width, packed) else {
                continue;
            };
            if raw_ns == 0 && cold_seed_packed {
                if discovery.yield_backed_off_cold_seed && discovery.ordinary_cold_seed_backed_off {
                    continue;
                }
                if !discovery.ordinary_cold_seed_exhausted
                    && min_solo_ordinary_seed.is_some_and(|solo| packed >= solo)
                {
                    continue;
                }
            }
            let non_terminal = self.is_non_terminal_prefill_step(following, batch, width, packed);
            let lane_limit = self.packed_prefill_query_limit(following, batch, width, packed);
            let (offers, n) = self.packed_prefill_offers(
                following,
                lane_limit,
                non_terminal,
                values,
                age_price,
                &mut prefill_plans,
                Some((mask, kind)),
            );
            let Some(choice) = Self::select_packed_prefill_cohort(
                &offers[..n],
                self.slots.len(),
                batch,
                packed,
                Some(capacity),
            ) else {
                continue;
            };
            if raw_ns == 0 && cold_seed_packed && !discovery.ordinary_cold_seed_exhausted {
                let shape_key = (packed, batch, width, following as u8);
                if smallest_packed_seed
                    .as_ref()
                    .is_none_or(|&(p, b, w, k, _)| shape_key < (p, b, w, k))
                {
                    smallest_packed_seed = Some((packed, batch, width, following as u8, choice));
                }
                continue;
            }
            let ns = if raw_ns > 0 {
                raw_ns
            } else if age_price > 0.0 {
                let max_pos = bits(choice.mask)
                    .map(|s| self.slots[s].request.as_ref().unwrap().scheduled_consumed)
                    .max()
                    .unwrap_or(0);
                self.costs
                    .interpolated_packed_prefill_duration(following, packed, max_pos)
                    .unwrap_or(0)
            } else {
                0
            };
            let horizon = if ns == 0 || duration_ns == 0 {
                0
            } else {
                ns.saturating_add(duration_ns)
            };
            let total_ms = horizon as f64 / 1e6;
            let first_ms = duration_ns as f64 / 1e6;
            let mut selected = choice.promoted_mask;
            let mut value = choice.total_value;
            self.fill_finishing_lanes(
                mask,
                &mut selected,
                &mut value,
                capacity.saturating_sub(choice.promoted_count()),
                first_ms,
                total_ms,
                values,
            );
            let rate = ValueRate::new(horizon, value, age_price);
            if best.is_none_or(|(_, old)| rate.compare(old).is_gt()) {
                best = Some((fill(selected), rate));
            }
        }
        if let Some((_, _, _, _, choice)) = smallest_packed_seed {
            let first_ms = duration_ns as f64 / 1e6;
            let mut selected = choice.promoted_mask;
            let mut value = choice.total_value;
            self.fill_finishing_lanes(
                mask,
                &mut selected,
                &mut value,
                capacity.saturating_sub(choice.promoted_count()),
                first_ms,
                0.0,
                values,
            );
            let rate = ValueRate::new(0, value, age_price);
            if best.is_none_or(|(_, old)| rate.compare(old).is_gt()) {
                best = Some((fill(selected), rate));
            }
        }
        let mut terminal = Vec::new();
        for slot in
            bits(mask).filter(|s| terminal_cleanup(self.slots[*s].request.as_ref().unwrap()))
        {
            let ms = duration_ns as f64 / 1e6;
            terminal.push((slot, values[slot].finish(ms, ms)));
        }
        if !terminal.is_empty() {
            let selected = best_cohort(&terminal, capacity);
            let immediate = terminal
                .iter()
                .filter(|(s, _)| selected.contains(*s))
                .map(|(_, v)| v)
                .sum();
            let rate = ValueRate::new(duration_ns, immediate, age_price);
            if best.is_none_or(|(_, old)| rate.compare(old).is_gt()) {
                best = Some((fill(selected), rate));
            }
        }
        best
    }

    fn lane_tokens(&self, r: &LiveRequest, kind: GraphKind, capacity: usize) -> usize {
        match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill => self.prefill_work(r, capacity),
            GraphKind::Decode => 1,
            GraphKind::Speculative => {
                self.speculative_tokens(r, capacity)
            }
            _ => 0,
        }
    }

    fn cached_expected_tokens(
        &self,
        r: &LiveRequest,
        tokens: usize,
        optimistic: bool,
        curves: &mut CurveCache,
    ) -> f64 {
        if tokens <= 1 {
            return f64::from(tokens != 0);
        }
        let curve = curves.get_or_insert_with(
            r.handle.slot as usize,
            optimistic,
            || self.powered_curve(r, optimistic),
        );
        super::rounds::forecast_tokens(curve, tokens)
    }

    fn prefill_lane_value(
        &self,
        r: &LiveRequest,
        kind: GraphKind,
        tokens: usize,
        value: LaneValue,
    ) -> f64 {
        let end = r.scheduled_consumed as usize + tokens;
        let first_output = end == r.prompt_tokens;
        let initial = r.initial_prefill_tokens();
        let mut val = value.prefill_within(tokens, initial, first_output);
        if !first_output
            && kind == GraphKind::TerminalPrefill
            && r.deferred_prefill
            && value.first_output_value > 0.0
            && tokens > 0
            && self.estimated_checkpoint_cut(r) == Some(end)
            && self.fits_single_prefill_from(r, r.admission_reused_tokens as usize)
        {
            let reconciled = end.saturating_sub(r.prefix_tokens as usize);
            if reconciled > tokens {
                let old_frac = tokens as f64 / initial.max(tokens).max(1) as f64;
                let new_frac = reconciled as f64 / initial.max(reconciled).max(1) as f64;
                val += value.first_output_value * (new_frac - old_frac).max(0.0);
            }
        }
        val
    }

    pub(super) fn cached_lane_value(
        &self,
        r: &LiveRequest,
        kind: GraphKind,
        capacity: usize,
        duration_ns: u64,
        value: LaneValue,
        curves: &mut CurveCache,
    ) -> f64 {
        self.cached_lane_value_within(r, kind, capacity, 0, duration_ns, value, curves)
    }

    #[allow(clippy::too_many_arguments)]
    fn cached_lane_value_within(
        &self,
        r: &LiveRequest,
        kind: GraphKind,
        capacity: usize,
        preceding_ns: u64,
        horizon_ns: u64,
        value: LaneValue,
        curves: &mut CurveCache,
    ) -> f64 {
        self.cached_lane_value_for_tokens_within(
            r,
            kind,
            self.lane_tokens(r, kind, capacity),
            preceding_ns,
            horizon_ns,
            value,
            curves,
        )
    }

    #[cfg(test)]
    pub(super) fn lane_value_for_tokens_within(
        &self,
        r: &LiveRequest,
        kind: GraphKind,
        tokens: usize,
        preceding_ns: u64,
        horizon_ns: u64,
        value: LaneValue,
    ) -> f64 {
        let mut curves = CurveCache::with_slots(false, self.slots.len());
        self.cached_lane_value_for_tokens_within(
            r,
            kind,
            tokens,
            preceding_ns,
            horizon_ns,
            value,
            &mut curves,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn cached_lane_value_for_tokens_within(
        &self,
        r: &LiveRequest,
        kind: GraphKind,
        tokens: usize,
        preceding_ns: u64,
        horizon_ns: u64,
        value: LaneValue,
        curves: &mut CurveCache,
    ) -> f64 {
        match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill => {
                self.prefill_lane_value(r, kind, tokens, value)
            }
            GraphKind::Decode | GraphKind::Speculative => value.decode_within(
                self.cached_expected_tokens(r, tokens, false, curves),
                preceding_ns as f64 / 1e6,
                horizon_ns as f64 / 1e6,
            ),
            GraphKind::Resume => {
                value.decode_within(1.0, preceding_ns as f64 / 1e6, horizon_ns as f64 / 1e6)
            }
            _ => self.prerequisite_value(r, kind, horizon_ns, value, curves),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn add_prefill_candidate(
        &self, output: &mut Vec<Candidate>, kind: GraphKind, capacity: usize, mask: LaneMask,
        values: &[LaneValue], age_price: f64,
        discovery: cost::PrefillDiscoveryAvailability,
        prefill_plans: &mut [PrefillSlotPlan],
    ) {
        let Some(predictor) = self.costs.prefill_entry(kind, capacity) else { return; };
        let mut winner: Option<(usize, usize, u64, ValueRate, bool)> = None;
        let mut last_interp: Option<(usize, u64, Option<u64>)> = None;
        for slot in bits(mask) {
            let r = self.slots[slot].request.as_ref().unwrap();
            let (cut, terminal_only) = self.prefill_slot_state(&mut prefill_plans[slot], r, age_price);
            if kind == GraphKind::Prefill && terminal_only { continue; }
            let work = self.prefill_work_through(r, capacity, cut);
            if work == 0 || self.resolve_prefill_kind(r, capacity, work, cut) != kind { continue; }
            let Some((slot_ns, cold_seed)) = self.prefill_candidate_ns(
                &mut prefill_plans[slot], r, kind, capacity, work, age_price, predictor, discovery, &mut last_interp,
            ) else {
                continue;
            };
            let rate = ValueRate::new(slot_ns, self.prefill_lane_value(r, kind, work, values[slot]), age_price);
            if winner.is_none_or(|(best_slot, _, _, best_rate, _)| match rate.compare(best_rate) {
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Equal => slot < best_slot,
                std::cmp::Ordering::Less => false,
            }) {
                winner = Some((slot, work, slot_ns, rate, cold_seed));
            }
        }
        let Some((slot, work, duration_ns, rate, cold_seed_prefill)) = winner else { return; };
        // `materialize` computes the authoritative `plan_requires_feedback` after
        // checkpoint cuts and any prefill resizing are resolved.
        output.push(Candidate {
            host_lengths: None, draft_tokens: 0, packed_token_capacity: 0, kind, mask: LaneMask::bit(slot),
            batch: 1, capacity, prefill_capacity: 0, prefill_slot: None, work, duration_ns, rate,
            feedback: !kind.pipelines(),
            cold_seed_prefill,
        });
    }

    fn is_text_only_prefill_request(r: &LiveRequest) -> bool {
        !r.prompt_logprobs
            && r.image_slot.is_none()
            && r.vision_patches.is_empty()
            && r.conditioned_windows.is_empty()
    }

    /// Select the highest-value packed prefill cohort of `2..=batch` lanes whose aggregate token
    /// work fits within `packed`. When `promoted_limit` is `Some(cap)`, at least one promoted lane
    /// (and at most `cap` promoted lanes) is reserved before ready lanes can fill the remaining
    /// slots, matching two-stage continuation semantics.
    pub(super) fn select_packed_prefill_cohort(
        offers: &[(usize, usize, f64, bool)],
        slot_len: usize,
        batch: usize,
        packed: usize,
        promoted_limit: Option<usize>,
    ) -> Option<PackedCohort> {
        let count = offers.len();
        if count < 2 || batch < 2 || promoted_limit == Some(0) {
            return None;
        }
        // Compute each offer's smallest legal partner in O(N) so unpairable offers
        // (`work + min_partner > packed`, including `work == packed`) cannot claim the
        // first or seeded slot and poison both greedy passes when valid cohorts exist.
        let mut min1 = (usize::MAX, usize::MAX);
        let mut min2_work = usize::MAX;
        let mut min_ready_work = usize::MAX;
        for (i, &(_, work, _, promoted)) in offers.iter().enumerate() {
            if work < min1.0 {
                min2_work = min1.0;
                min1 = (work, i);
            } else if work < min2_work {
                min2_work = work;
            }
            if !promoted && work < min_ready_work {
                min_ready_work = work;
            }
        }
        let mut base = Vec::with_capacity(offers.len());
        for (i, &(_, work, _, promoted)) in offers.iter().enumerate() {
            let min_partner = if promoted && promoted_limit == Some(1) {
                min_ready_work
            } else if i == min1.1 {
                min2_work
            } else {
                min1.0
            };
            if min_partner < usize::MAX && work.saturating_add(min_partner) <= packed {
                base.push(i);
            }
        }
        if base.len() < 2 {
            return None;
        }
        debug_assert!(offers.iter().all(|&(slot, ..)| slot < slot_len));
        let mut best: Option<PackedCohort> = None;
        for by_density in [false, true] {
            let mut order = base.clone();
            order.sort_unstable_by(|&a, &b| {
                let (sa, wa, va, _) = offers[a];
                let (sb, wb, vb, _) = offers[b];
                let primary = if by_density {
                    (vb / wb as f64)
                        .total_cmp(&(va / wa as f64))
                        .then_with(|| vb.total_cmp(&va))
                } else {
                    vb.total_cmp(&va)
                };
                primary.then_with(|| wa.cmp(&wb)).then_with(|| sa.cmp(&sb))
            });
            let mut mask = LaneMask::EMPTY;
            let mut promoted_mask = LaneMask::EMPTY;
            let mut lengths = vec![0usize; slot_len];
            let mut total_work = 0usize;
            let mut total_value = 0.0f64;

            // In continuation valuation, seed the best pairable promoted lane first so ready lanes
            // cannot crowd out all promoted lanes and spuriously reject a valid cohort.
            let mut seeded: Option<usize> = None;
            if promoted_limit.is_some() {
                if let Some(&idx) = order.iter().find(|&&i| offers[i].3) {
                    let (slot, work, val, _) = offers[idx];
                    mask.insert(slot);
                    promoted_mask.insert(slot);
                    lengths[slot] = work;
                    total_work = work;
                    total_value = val;
                    seeded = Some(idx);
                } else {
                    return None;
                }
            }
            for &idx in &order {
                if mask.count_ones() as usize == batch {
                    break;
                }
                if seeded == Some(idx) {
                    continue;
                }
                let (slot, work, val, promoted) = offers[idx];
                if total_work + work > packed {
                    continue;
                }
                if promoted
                    && promoted_limit.is_some_and(|cap| promoted_mask.count_ones() as usize == cap)
                {
                    continue;
                }
                mask.insert(slot);
                lengths[slot] = work;
                total_work += work;
                total_value += val;
                if promoted {
                    promoted_mask.insert(slot);
                }
            }
            if mask.count_ones() < 2 {
                continue;
            }
            let candidate = PackedCohort {
                mask,
                promoted_mask,
                lengths,
                total_work,
                total_value,
            };
            let better = best.as_ref().is_none_or(|prev| {
                candidate
                    .total_value
                    .total_cmp(&prev.total_value)
                    .then_with(|| candidate.selected().cmp(&prev.selected()))
                    .then_with(|| candidate.total_work.cmp(&prev.total_work))
                    .then_with(|| prev.mask.cmp(&candidate.mask))
                    .is_gt()
            });
            if better {
                best = Some(candidate);
            }
        }
        best
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_finishing_lanes(
        &self,
        mask: LaneMask,
        selected: &mut LaneMask,
        value: &mut f64,
        remaining_capacity: usize,
        first_ms: f64,
        total_ms: f64,
        values: &[LaneValue],
    ) {
        if remaining_capacity == 0 {
            return;
        }
        let mut finishing = Vec::new();
        for (other_slot, other_entry) in self.slots.iter().enumerate() {
            if !mask.contains(other_slot) || selected.contains(other_slot) {
                continue;
            }
            if other_entry.request.as_ref().is_some_and(terminal_cleanup) {
                finishing.push((other_slot, values[other_slot].finish(first_ms, total_ms)));
            }
        }
        if !finishing.is_empty() {
            let extra = best_cohort(&finishing, remaining_capacity);
            *selected |= extra;
            *value += finishing
                .iter()
                .filter(|(s, _)| extra.contains(*s))
                .map(|(_, v)| *v)
                .sum::<f64>();
        }
    }

    fn packed_prefill_offers(
        &self,
        kind: GraphKind,
        width: usize,
        non_terminal: bool,
        values: &[LaneValue],
        age_price: f64,
        prefill_plans: &mut [PrefillSlotPlan],
        continuation: Option<(LaneMask, GraphKind)>,
    ) -> (Vec<(usize, usize, f64, bool)>, usize) {
        let mut offers = vec![(0usize, 0usize, 0.0f64, false); self.slots.len()];
        let mut count = 0usize;
        for (slot, entry) in self.slots.iter().enumerate() {
            let Some(request) = entry.request.as_ref() else {
                continue;
            };
            if !Self::is_text_only_prefill_request(request) {
                continue;
            }
            let promoted = match continuation {
                Some((mask, current_kind)) => {
                    let offered = mask.contains(slot);
                    let promoted = offered
                        && !terminal_cleanup(request)
                        && self.following_kind(request, current_kind) == Some(GraphKind::Prefill);
                    let ready = !offered
                        && self.eligible(request)
                        && self.request_kind(request) == Some(GraphKind::Prefill);
                    if !promoted && !ready {
                        continue;
                    }
                    promoted
                }
                None => {
                    if !self.eligible(request)
                        || self.request_kind(request) != Some(GraphKind::Prefill)
                    {
                        continue;
                    }
                    false
                }
            };
            let (cut, terminal_only) =
                self.prefill_slot_state(&mut prefill_plans[slot], request, age_price);
            let work = self.prefill_work_through(request, width, cut);
            if work == 0
                || !self.packed_prefill_lane_compatible(
                    request,
                    kind,
                    non_terminal,
                    terminal_only,
                    work,
                    cut,
                )
            {
                continue;
            }
            let val = self.prefill_lane_value(request, kind, work, values[slot]);
            offers[count] = (slot, work, val, promoted);
            count += 1;
        }
        (offers, count)
    }

    fn packed_prefill_lane_compatible(
        &self,
        r: &LiveRequest,
        kind: GraphKind,
        non_terminal: bool,
        terminal_only: bool,
        work: usize,
        cut: Option<usize>,
    ) -> bool {
        if kind == GraphKind::TerminalPrefill {
            return true;
        }
        if r.deferred_prefill {
            return false;
        }
        if !non_terminal {
            return true;
        }
        if terminal_only {
            return false;
        }
        let start = Self::prefill_cursor(r);
        let next_stop = cut
            .unwrap_or(r.prompt_tokens)
            .min(r.prefill_limit())
            .min(r.prompt_tokens);
        let end = start.saturating_add(work);
        let window = self.terminal_prefill_window();
        !(end >= next_stop || (window > 0 && next_stop.saturating_sub(end) <= window))
    }

    #[allow(clippy::too_many_arguments)]
    fn packed_prefill_candidates(
        &self,
        output: &mut Vec<Candidate>,
        values: &[LaneValue],
        age_price: f64,
        discovery: cost::PrefillDiscoveryAvailability,
        min_solo_ordinary_seed: Option<usize>,
        prefill_plans: &mut [PrefillSlotPlan],
    ) {
        let cold_seed_mode = age_price > 0.0
            && discovery.has_measured_decode
            && !discovery.has_measured_ordinary_prefill;
        let mut smallest_cold_seed: Option<(usize, usize, usize, u8, Candidate)> = None;
        for &(kind, batch, width, packed) in &self.packed_prefill_catalog {
            let Some(raw_duration_ns) = self.costs.packed_prefill_duration(kind, batch, width, packed)
            else {
                continue;
            };
            if raw_duration_ns == 0 && cold_seed_mode {
                if discovery.yield_backed_off_cold_seed && discovery.ordinary_cold_seed_backed_off {
                    continue;
                }
                if !discovery.ordinary_cold_seed_exhausted
                    && min_solo_ordinary_seed.is_some_and(|solo| packed >= solo)
                {
                    continue;
                }
            }
            let non_terminal = self.is_non_terminal_prefill_step(kind, batch, width, packed);
            let lane_limit = self.packed_prefill_query_limit(kind, batch, width, packed);
            let (offers, count) = self.packed_prefill_offers(
                kind,
                lane_limit,
                non_terminal,
                values,
                age_price,
                prefill_plans,
                None,
            );
            let Some(choice) = Self::select_packed_prefill_cohort(
                &offers[..count],
                self.slots.len(),
                batch,
                packed,
                None,
            ) else {
                continue;
            };
            if raw_duration_ns == 0 && cold_seed_mode && !discovery.ordinary_cold_seed_exhausted {
                let shape_key = (packed, batch, width, kind as u8);
                if smallest_cold_seed
                    .as_ref()
                    .is_none_or(|&(p, b, w, k, _)| shape_key < (p, b, w, k))
                {
                    smallest_cold_seed = Some((
                        packed,
                        batch,
                        width,
                        kind as u8,
                        Candidate {
                            host_lengths: Some(choice.lengths),
                            draft_tokens: 0,
                            packed_token_capacity: packed,
                            kind,
                            mask: choice.mask,
                            batch,
                            capacity: width,
                            prefill_capacity: 0,
                            prefill_slot: None,
                            work: choice.total_work,
                            duration_ns: 0,
                            rate: ValueRate::new(0, choice.total_value, age_price),
                            feedback: !kind.pipelines(),
                            cold_seed_prefill: true,
                        },
                    ));
                }
                continue;
            }
            let duration_ns = if raw_duration_ns > 0 {
                raw_duration_ns
            } else if age_price > 0.0 {
                let max_pos = bits(choice.mask)
                    .map(|s| self.slots[s].request.as_ref().unwrap().scheduled_consumed)
                    .max()
                    .unwrap_or(0);
                self.costs
                    .interpolated_packed_prefill_duration(kind, packed, max_pos)
                    .unwrap_or(0)
            } else {
                0
            };
            output.push(Candidate {
                host_lengths: Some(choice.lengths),
                draft_tokens: 0,
                packed_token_capacity: packed,
                kind,
                mask: choice.mask,
                batch,
                capacity: width,
                prefill_capacity: 0,
                prefill_slot: None,
                work: choice.total_work,
                duration_ns,
                rate: ValueRate::new(duration_ns, choice.total_value, age_price),
                feedback: !kind.pipelines(),
                cold_seed_prefill: false,
            });
        }
        if let Some((packed_seed, _, _, _, seed_candidate)) = smallest_cold_seed {
            output.retain(|c| {
                !(c.cold_seed_prefill
                    && c.batch == 1
                    && matches!(c.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
                    && c.capacity > packed_seed)
            });
            output.push(seed_candidate);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn add_candidate(
        &self,
        output: &mut Vec<Candidate>,
        kind: GraphKind,
        batch: usize,
        capacity: usize,
        mask: LaneMask,
        values: &[LaneValue],
        age_price: f64,
        discovery: cost::PrefillDiscoveryAvailability,
        curves: &mut CurveCache,
    ) {
        let Some(duration_ns) = self.costs.duration(kind, batch, capacity) else {
            return;
        };
        let mut offers = Vec::with_capacity(mask.count_ones() as usize);
        for slot in bits(mask) {
            let r = self.slots[slot].request.as_ref().unwrap();
            if kind == GraphKind::Vision && capacity < r.vision_patches[0] {
                continue;
            }
            offers.push((
                slot,
                self.cached_lane_value(r, kind, capacity, duration_ns, values[slot], curves),
            ));
        }
        if offers.is_empty() {
            return;
        }
        let selected = best_cohort(&offers, batch);
        let expected = offers
            .iter()
            .filter(|(s, _)| selected.contains(*s))
            .map(|(_, v)| v)
            .sum();
        let drafts = if kind == GraphKind::Speculative { capacity - 1 } else { 0 };
        let packed = if kind == GraphKind::Speculative { batch * capacity } else { 0 };
        let feedback = !self.costs.is_fresh(cost::Key { drafts,
            kind, batch, tokens: capacity, prefill: 0, packed,
        })
            || !kind.pipelines()
            || bits(selected).any(|slot| {
                self.slots[slot].request.as_ref().unwrap().grammar_constrained
            });
        let (selected, rate) = self
            .continuation_candidate(
                kind,
                batch,
                duration_ns,
                &offers,
                values,
                age_price,
                discovery,
                curves,
            )
            .unwrap_or_else(|| (selected, ValueRate::new(duration_ns, expected, age_price)));
        output.push(Candidate { host_lengths: None, draft_tokens: drafts, packed_token_capacity: packed,
            kind,
            mask: selected,
            batch,
            capacity,
            prefill_capacity: 0,
            prefill_slot: None,
            work: 0,
            duration_ns,
            rate,
            feedback,
            cold_seed_prefill: false,
        });
    }

    pub(super) fn candidate_services_age_priced_lane(&self, c: &Candidate) -> bool {
        match c.kind {
            GraphKind::Decode | GraphKind::Speculative | GraphKind::Resume => !c.mask.is_empty(),
            GraphKind::Mixed => {
                c.prefill_slot
                    .map_or(!c.mask.is_empty(), |slot| !c.mask.without(slot).is_empty())
            }
            GraphKind::Snapshot => bits(c.mask).any(|slot| {
                self.slots[slot]
                    .request
                    .as_ref()
                    .is_some_and(terminal_cleanup)
            }),
            _ => false,
        }
    }

    fn eligible_mask(&self, kind: GraphKind) -> LaneMask {
        let expected = if kind == GraphKind::TerminalPrefill {
            GraphKind::Prefill
        } else {
            kind
        };
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(slot, entry)| {
                entry
                    .request
                    .as_ref()
                    .filter(|r| self.eligible(r) && self.request_kind(r) == Some(expected))
                    .map(|_| slot)
            })
            .collect()
    }

    pub(super) fn candidates(
        &self,
        output: &mut Vec<Candidate>,
        values: &[LaneValue],
        age_price: f64,
    ) {
        output.clear();
        // Request and forecast state stay fixed within a candidate pass; evaluate each lane curve at most once.
        let mut curves = CurveCache::with_slots(false, self.slots.len());
        self.mixed_candidates_with_curves(output, values, age_price, false, &mut curves);
        self.packed_round_candidates_with_curves(output, values, age_price, false, &mut curves);
        let mut discovery = self.costs.prefill_discovery_availability();
        let backoff_armed = age_price > 0.0
            && (discovery.ordinary_cold_seed_backed_off || discovery.scored_cold_seed_backed_off);
        if backoff_armed {
            // Emit non-prerequisite service kinds (Resume, Decode) first only while a
            // cold-seed backoff is armed, so we inspect actual emitted service candidates
            // without changing candidate emission order on normal passes.
            for kind in [GraphKind::Resume, GraphKind::Decode] {
                let mask = self.eligible_mask(kind);
                if mask.is_empty() {
                    continue;
                }
                for &batch in self.costs.batches(kind) {
                    self.add_candidate(
                        output, kind, batch, 1, mask, values, age_price, discovery, &mut curves,
                    );
                }
            }
            let has_terminal_cleanup_snapshot = {
                let snap_mask = self.eligible_mask(GraphKind::Snapshot);
                !snap_mask.is_empty()
                    && bits(snap_mask).any(|slot| {
                        self.slots[slot]
                            .request
                            .as_ref()
                            .is_some_and(terminal_cleanup)
                    })
                    && self
                        .costs
                        .batches(GraphKind::Snapshot)
                        .iter()
                        .any(|&batch| self.costs.duration(GraphKind::Snapshot, batch, 1).is_some())
            };
            discovery.yield_backed_off_cold_seed = has_terminal_cleanup_snapshot
                || output
                    .iter()
                    .any(|c| self.candidate_services_age_priced_lane(c));
        }
        let mut prefill_plans = vec![PrefillSlotPlan::default(); self.slots.len()];
        for kind in [
            GraphKind::Prefill,
            GraphKind::TerminalPrefill,
            GraphKind::ScoredPrefill,
            GraphKind::Vision,
            GraphKind::Init,
            GraphKind::Restore,
            GraphKind::Snapshot,
            GraphKind::Resume,
            GraphKind::Decode,
        ] {
            if backoff_armed && matches!(kind, GraphKind::Resume | GraphKind::Decode) {
                continue;
            }
            let mask = self.eligible_mask(kind);
            if mask.is_empty() {
                continue;
            }
            if kind.is_prefill() {
                for &capacity in self.prefill_catalog(kind) {
                    self.add_prefill_candidate(
                        output, kind, capacity, mask, values, age_price, discovery, &mut prefill_plans,
                    );
                }
            } else if kind == GraphKind::Vision {
                for &capacity in &self.capabilities.vision.patch_capacities {
                    self.add_candidate(
                        output, kind, 1, capacity, mask, values, age_price, discovery, &mut curves,
                    );
                }
            } else if kind == GraphKind::Speculative {
                for &(batch, ref widths) in &self.speculative_catalog {
                    for &capacity in widths {
                        self.add_candidate(
                            output, kind, batch, capacity, mask, values, age_price, discovery, &mut curves,
                        );
                    }
                }
            } else {
                for &batch in self.costs.batches(kind) {
                    self.add_candidate(
                        output, kind, batch, 1, mask, values, age_price, discovery, &mut curves,
                    );
                }
            }
        }
        let min_solo_ordinary_seed = output
            .iter()
            .filter(|c| {
                c.cold_seed_prefill
                    && c.batch == 1
                    && matches!(c.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
            })
            .map(|c| c.capacity)
            .min();
        self.packed_prefill_candidates(
            output,
            values,
            age_price,
            discovery,
            min_solo_ordinary_seed,
            &mut prefill_plans,
        );
        // Liveness fallback: never leave a backed-off cold seed suppressed if no
        // actual age-priced service candidate was emitted into `output`.
        if discovery.yield_backed_off_cold_seed
            && !output
                .iter()
                .any(|c| self.candidate_services_age_priced_lane(c))
        {
            discovery.yield_backed_off_cold_seed = false;
            for kind in [
                GraphKind::Prefill,
                GraphKind::TerminalPrefill,
                GraphKind::ScoredPrefill,
            ] {
                if !discovery.cold_seed_backed_off(kind) || discovery.has_measured_prefill_peer(kind) {
                    continue;
                }
                let mask = self.eligible_mask(kind);
                if mask.is_empty() {
                    continue;
                }
                for &capacity in self.prefill_catalog(kind) {
                    self.add_prefill_candidate(
                        output, kind, capacity, mask, values, age_price, discovery, &mut prefill_plans,
                    );
                }
            }
            if discovery.ordinary_cold_seed_backed_off && !discovery.has_measured_ordinary_prefill {
                let min_solo = output
                    .iter()
                    .filter(|c| {
                        c.cold_seed_prefill
                            && c.batch == 1
                            && matches!(c.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
                    })
                    .map(|c| c.capacity)
                    .min();
                self.packed_prefill_candidates(
                    output,
                    values,
                    age_price,
                    discovery,
                    min_solo,
                    &mut prefill_plans,
                );
            }
        }
    }

    #[cfg(test)]
    pub(super) fn mixed_candidates(
        &self,
        output: &mut Vec<Candidate>,
        values: &[LaneValue],
        age_price: f64,
        optimistic: bool,
    ) {
        let mut curves = CurveCache::with_slots(optimistic, self.slots.len());
        self.mixed_candidates_with_curves(output, values, age_price, optimistic, &mut curves);
    }

    pub(super) fn mixed_candidates_with_curves(
        &self,
        output: &mut Vec<Candidate>,
        values: &[LaneValue],
        age_price: f64,
        optimistic: bool,
        curves: &mut CurveCache,
    ) {
        let lanes = self.slots.len();
        let decode = if self.speculative_widths.is_empty() {
            GraphKind::Decode
        } else {
            GraphKind::Speculative
        };
        for &(batch, width, prefill) in &self.mixed_catalog {
            let Some(predictor) = self.costs.mixed_entry(batch, width, prefill) else {
                continue;
            };
            let decode_ns = predictor.map_or(0, |p| p.predict(0, 0));
            let prefill_unmeasured = predictor.is_none_or(|p| !p.has_positive_fill());
            let variable_cost = predictor.is_some_and(|p| !p.is_constant());
            let mut decoder_slots = vec![0usize; lanes];
            let mut decoder_count = 0usize;
            let mut prefill_slots = vec![(0usize, 0usize, 0u64); lanes];
            let mut prefill_count = 0usize;
            for (slot, entry) in self.slots.iter().enumerate() {
                let Some(r) = entry.request.as_ref().filter(|r| self.eligible(r)) else {
                    continue;
                };
                match self.request_kind(r) {
                    Some(GraphKind::Prefill) if !r.deferred_prefill => {
                        let work = self.prefill_work(r, prefill);
                        if work == 0 {
                            continue;
                        }
                        if prefill_unmeasured
                            && self.mixed_catalog.iter().any(|&(b, w, smaller)| {
                                b == batch
                                    && w == width
                                    && smaller < prefill
                                    && self.prefill_work(r, smaller) == work
                            })
                        {
                            continue;
                        }
                        prefill_slots[prefill_count] = (slot, work, r.scheduled_consumed);
                        prefill_count += 1;
                    }
                    Some(kind) if kind == decode => {
                        decoder_slots[decoder_count] = slot;
                        decoder_count += 1;
                    }
                    _ => {}
                }
            }
            let mut score_decoders = |duration_ns: u64, limit: usize| -> (LaneMask, f64) {
                if decoder_count == 0 || limit == 0 {
                    return (LaneMask::EMPTY, 0.0);
                }
                let mut decoders = vec![(0usize, 0.0); decoder_count];
                for (idx, &slot) in decoder_slots[..decoder_count].iter().enumerate() {
                    let r = self.slots[slot].request.as_ref().unwrap();
                    let val = if optimistic {
                        let tokens = self.speculative_tokens(r, width);
                        values[slot].decode(
                            self.cached_expected_tokens(r, tokens, true, curves),
                            duration_ns as f64 / 1e6,
                        )
                    } else {
                        self.cached_lane_value(r, decode, width, duration_ns, values[slot], curves)
                    };
                    decoders[idx] = (slot, val);
                }
                let mask = best_cohort(&decoders, limit);
                let expected = decoders
                    .iter()
                    .filter(|(s, _)| mask.contains(*s))
                    .map(|(_, v)| *v)
                    .sum::<f64>();
                (mask, expected)
            };
            let skip_unmeasured_decode = decode_ns == 0
                && self
                    .mixed_catalog
                    .iter()
                    .any(|&(b, w, smaller)| b == batch && w == width && smaller < prefill);
            if !skip_unmeasured_decode {
                let (decode_mask, decode_expected) = score_decoders(decode_ns, batch);
                if !decode_mask.is_empty() {
                    output.push(Candidate {
                        host_lengths: None,
                        draft_tokens: 0,
                        packed_token_capacity: 0,
                        kind: GraphKind::Mixed,
                        mask: decode_mask,
                        batch,
                        capacity: width,
                        prefill_capacity: prefill,
                        prefill_slot: None,
                        work: 0,
                        duration_ns: decode_ns,
                        rate: ValueRate::new(decode_ns, decode_expected, age_price),
                        feedback: true,
                        cold_seed_prefill: false,
                    });
                }
            }
            if prefill_count == 0 {
                continue;
            }
            let best_prompt = if variable_cost {
                let pred = predictor.unwrap();
                let mut best: Option<(usize, LaneMask, u64, ValueRate)> = None;
                for &(slot, work, start_pos) in &prefill_slots[..prefill_count] {
                    let slot_ns = pred.predict(work, start_pos);
                    let r = self.slots[slot].request.as_ref().unwrap();
                    let prompt_value = self.prefill_lane_value(
                        r,
                        GraphKind::Prefill,
                        work,
                        values[slot],
                    );
                    let (mut mask, mut expected) = score_decoders(slot_ns, batch - 1);
                    mask.insert(slot);
                    expected += prompt_value;
                    let rate = ValueRate::new(slot_ns, expected, age_price);
                    if best.is_none_or(|(best_slot, _, _, best_rate)| {
                        match rate.compare(best_rate) {
                            std::cmp::Ordering::Greater => true,
                            std::cmp::Ordering::Equal => slot < best_slot,
                            std::cmp::Ordering::Less => false,
                        }
                    }) {
                        best = Some((slot, mask, slot_ns, rate));
                    }
                }
                best
            } else {
                let mut best_value: Option<(usize, f64)> = None;
                for &(slot, work, _) in &prefill_slots[..prefill_count] {
                    let r = self.slots[slot].request.as_ref().unwrap();
                    let value = self.prefill_lane_value(
                        r,
                        GraphKind::Prefill,
                        work,
                        values[slot],
                    );
                    if best_value.is_none_or(|(_, best)| value > best) {
                        best_value = Some((slot, value));
                    }
                }
                best_value.map(|(slot, value)| {
                    let (mut mask, mut expected) = score_decoders(decode_ns, batch - 1);
                    mask.insert(slot);
                    expected += value;
                    (
                        slot,
                        mask,
                        decode_ns,
                        ValueRate::new(decode_ns, expected, age_price),
                    )
                })
            };
            if let Some((slot, mask, duration_ns, rate)) = best_prompt {
                output.push(Candidate {
                    host_lengths: None,
                    draft_tokens: 0,
                    packed_token_capacity: 0,
                    kind: GraphKind::Mixed,
                    mask,
                    batch,
                    capacity: width,
                    prefill_capacity: prefill,
                    prefill_slot: Some(slot),
                    work: 0,
                    duration_ns,
                    rate,
                    feedback: true,
                    cold_seed_prefill: false,
                });
            }
        }
    }

    /// Runs `f` inside a single shared immutable checkpoint-selection planning scope.
    /// Nested planning helpers (`dp_ep_ready_summary`, `plan_packed_prefill*`,
    /// `plan_single_prefill*`, `select_plan`) reuse an already-active scope instead of
    /// clearing and recomputing per-slot checkpoint cuts between candidate shapes.
    pub fn with_checkpoint_planning_scope<R>(&self, f: impl FnOnce() -> R) -> R {
        let need_scope = self.checkpoint_selections.borrow().is_none();
        let _checkpoint_selections = need_scope.then(|| self.checkpoint_planning_scope());
        f()
    }

    pub(super) fn select_plan(&self) -> Option<ScheduledPlan> {
        let need_scope = self.checkpoint_selections.borrow().is_none();
        let _checkpoint_selections = need_scope.then(|| self.checkpoint_planning_scope());
        if self.submissions.len() >= 2 || self.submissions.values().any(|s| s.requires_feedback) {
            return None;
        }
        let window = self.window_remaining()?;
        let (values, age_price, log_scale) = self.lane_values(window);
        let mut candidates = self.candidates.borrow_mut();
        self.candidates(&mut candidates, &values, age_price);
        let ordinary_count = self.prune_padding(&mut candidates);
        let compare = |a: &Candidate, b: &Candidate| self.compare_candidates(a, b);
        let ordinary = candidates[..ordinary_count].iter().max_by(|a, b| compare(a, b))?.clone();
        if self.is_unmeasured_candidate(&ordinary) {
            return self.available_plan(ordinary, &values, age_price, log_scale, PlanOrigin::Discovery);
        }
        if self.refresh_ready() {
            let mut targets: Vec<_> = self.costs.stale_keys().filter(|key| *key != ordinary.cost_key())
                .map(|key| (self.costs.refresh_order(key), key)).collect();
            targets.sort_by_key(|(order, _)| *order);
            let mut best: Option<(u64, cost::Key, Candidate)> = None;
            let mut choices = Vec::new();
            for (order, target) in targets {
                if best.as_ref().is_some_and(|(best_order, _, _)| *best_order < order) { break; }
                choices.clear();
                choices.extend(candidates.iter().filter(|candidate| {
                    if candidate.cost_key() != target {
                        return false;
                    }
                    if candidate.kind == GraphKind::Prefill && candidate.batch == 1 {
                        let slot = bits(candidate.mask).next().unwrap();
                        let request = self.slots[slot].request.as_ref().unwrap();
                        let cut = self.checkpoint_cut(request);
                        let work = self.prefill_work_through(request, candidate.capacity, cut);
                        if self.resolve_prefill_kind(request, candidate.capacity, work, cut)
                            != GraphKind::Prefill
                            || self.prefill_requires_terminal_completion_for_age(
                                request, cut, age_price,
                            )
                        {
                            return false;
                        }
                    } else if candidate.kind.is_prefill() && candidate.batch >= 2 {
                        let lane_limit = self.packed_prefill_query_limit(
                            candidate.kind,
                            candidate.batch,
                            candidate.capacity,
                            candidate.packed_token_capacity,
                        );
                        let non_terminal = self.is_non_terminal_prefill_step(
                            candidate.kind,
                            candidate.batch,
                            candidate.capacity,
                            candidate.packed_token_capacity,
                        );
                        let mut total_work = 0usize;
                        for slot in bits(candidate.mask) {
                            let request = self.slots[slot].request.as_ref().unwrap();
                            let cut = self.checkpoint_cut(request);
                            let work = self.prefill_work_through(request, lane_limit, cut);
                            let terminal_only = self
                                .prefill_requires_terminal_completion_for_age(
                                    request, cut, age_price,
                                );
                            if work == 0
                                || !self.packed_prefill_lane_compatible(
                                    request,
                                    candidate.kind,
                                    non_terminal,
                                    terminal_only,
                                    work,
                                    cut,
                                )
                            {
                                return false;
                            }
                            total_work += work;
                        }
                        if total_work > candidate.packed_token_capacity {
                            return false;
                        }
                    }
                    true
                }));
                if let Some(&candidate) = choices.iter().max_by(|a, b| compare(a, b)) {
                    if best.as_ref().is_none_or(|(_, _, previous)| compare(candidate, previous).is_gt()) {
                        best = Some((order, target, candidate.clone()));
                    }
                }
            }
            if let Some((_, target, candidate)) = best {
                return self.available_plan(candidate, &values, age_price, log_scale, PlanOrigin::RefreshStart(target));
            }
        }
        if self.refresh.acceptance_ready() && self.speculative_fixed_width.is_none() {
            if let Some(candidate) = self.acceptance_probe(&ordinary, &values, age_price) {
                return self.available_plan(candidate, &values, age_price, log_scale, PlanOrigin::AcceptanceStart(ordinary.duration_ns));
            }
        }
        self.available_plan(ordinary, &values, age_price, log_scale, PlanOrigin::Ordinary)
    }

    fn compare_candidates(&self, a: &Candidate, b: &Candidate) -> std::cmp::Ordering {
        let last = |c: &Candidate| {
            bits(c.mask)
                .map(|s| self.slots[s].request.as_ref().unwrap().last_use.0 as u128)
                .sum::<u128>()
        };
        a.rate
            .compare(b.rate)
            .then(a.mask.count_ones().cmp(&b.mask.count_ones()))
            .then(last(b).cmp(&last(a)))
            .then(b.batch.cmp(&a.batch))
            .then(b.capacity.cmp(&a.capacity))
            .then(b.draft_tokens.cmp(&a.draft_tokens))
            .then_with(|| {
                if a.packed_token_capacity != 0 && b.packed_token_capacity != 0 {
                    b.packed_token_capacity.cmp(&a.packed_token_capacity)
                } else {
                    std::cmp::Ordering::Equal
                }
            })
            .then(b.prefill_capacity.cmp(&a.prefill_capacity))
            .then(b.mask.cmp(&a.mask))
    }

    pub(super) fn available_plan(
        &self,
        mut candidate: Candidate,
        values: &[LaneValue],
        age_price: f64,
        log_scale: f64,
        mut origin: PlanOrigin,
    ) -> Option<ScheduledPlan> {
        if ((candidate.kind.is_prefill() && candidate.batch == 1)
            || candidate.prefill_slot.is_some())
            && matches!(origin, PlanOrigin::Ordinary | PlanOrigin::Discovery)
        {
            let slot = candidate.prefill_slot.unwrap_or_else(|| bits(candidate.mask).next().unwrap());
            let request = self.slots[slot].request.as_ref().unwrap();
            let (capacity, work) = if candidate.kind == GraphKind::Mixed {
                (candidate.prefill_capacity, self.prefill_work(request, candidate.prefill_capacity))
            } else {
                (candidate.capacity, candidate.work)
            };
            let cut = self.checkpoint_cut(request);
            let actual_work = self.prefill_work_through(request, capacity, cut);
            let kind_changed = candidate.kind != GraphKind::Mixed
                && (self.resolve_prefill_kind(request, capacity, actual_work, cut) != candidate.kind
                    || (candidate.kind == GraphKind::Prefill
                        && self.prefill_requires_terminal_completion_for_age(
                            request, cut, age_price,
                        )));
            if actual_work != work || kind_changed {
                if let Some(resized) =
                    self.resize_prefill(candidate.clone(), request, cut, values, age_price)
                {
                    candidate = resized;
                    origin = if candidate.duration_ns == 0 {
                        PlanOrigin::Discovery
                    } else {
                        PlanOrigin::Ordinary
                    };
                }
            }
        } else if candidate.kind.is_prefill() && candidate.batch >= 2 {
            let lane_limit = self.packed_prefill_query_limit(
                candidate.kind,
                candidate.batch,
                candidate.capacity,
                candidate.packed_token_capacity,
            );
            let non_terminal = self.is_non_terminal_prefill_step(
                candidate.kind,
                candidate.batch,
                candidate.capacity,
                candidate.packed_token_capacity,
            );
            let host = candidate.host_lengths.as_deref().unwrap_or(&[]);
            let mut changed = false;
            let mut compatible = true;
            let mut new_lengths = vec![0usize; self.slots.len()];
            let mut new_work = 0usize;
            let mut new_value = 0.0f64;
            for slot in bits(candidate.mask) {
                let request = self.slots[slot].request.as_ref().unwrap();
                let cut = self.checkpoint_cut(request);
                let actual_work = self.prefill_work_through(request, lane_limit, cut);
                let terminal_only =
                    self.prefill_requires_terminal_completion_for_age(request, cut, age_price);
                if actual_work != host.get(slot).copied().unwrap_or(0) {
                    changed = true;
                }
                if actual_work == 0
                    || !self.packed_prefill_lane_compatible(
                        request,
                        candidate.kind,
                        non_terminal,
                        terminal_only,
                        actual_work,
                        cut,
                    )
                {
                    compatible = false;
                }
                new_lengths[slot] = actual_work;
                new_work += actual_work;
                new_value +=
                    self.prefill_lane_value(request, candidate.kind, actual_work, values[slot]);
            }
            let fits_packed = compatible && new_work <= candidate.packed_token_capacity;
            if matches!(origin, PlanOrigin::Ordinary | PlanOrigin::Discovery) {
                if changed || !fits_packed {
                    if let Some(resized) =
                        self.resize_packed_prefill(&candidate, values, age_price)
                    {
                        candidate = resized;
                        origin = if self.is_unmeasured_candidate(&candidate) {
                            PlanOrigin::Discovery
                        } else {
                            PlanOrigin::Ordinary
                        };
                    } else if !fits_packed {
                        return None;
                    }
                }
            } else if !fits_packed {
                return None;
            } else if changed {
                candidate.host_lengths = Some(new_lengths);
                candidate.work = new_work;
                candidate.rate = ValueRate::new(candidate.duration_ns, new_value, age_price);
            }
        }
        let plan = self.materialize(candidate, log_scale, origin);
        // A winning operation that requires an empty queue drains the queue instead
        // of yielding to lower-value work that would keep its execution window occupied.
        if self.checkpoint_anchor_waiting(&plan.checkpoint_plans)
            || (self.plan_requires_empty_queue(&plan) && !self.submissions.is_empty()) {
            return None;
        }
        Some(plan)
    }

    fn resize_packed_prefill(
        &self,
        candidate: &Candidate,
        values: &[LaneValue],
        age_price: f64,
    ) -> Option<Candidate> {
        let mut quoted_plans = vec![PrefillSlotPlan::default(); self.slots.len()];
        for (slot, entry) in self.slots.iter().enumerate() {
            let Some(request) = entry.request.as_ref() else {
                continue;
            };
            if !self.eligible(request)
                || self.request_kind(request) != Some(GraphKind::Prefill)
                || !Self::is_text_only_prefill_request(request)
            {
                continue;
            }
            let cut = self.checkpoint_cut(request);
            quoted_plans[slot] = PrefillSlotPlan {
                ready: true,
                cut,
                terminal_only: self.prefill_requires_terminal_completion_for_age(
                    request, cut, age_price,
                ),
                fit: None,
            };
        }
        let discovery = self.costs.prefill_discovery_availability();
        let mut solo = Vec::new();
        for kind in [GraphKind::Prefill, GraphKind::TerminalPrefill] {
            for &capacity in self.prefill_catalog(kind) {
                self.add_prefill_candidate(
                    &mut solo,
                    kind,
                    capacity,
                    candidate.mask,
                    values,
                    age_price,
                    discovery,
                    &mut quoted_plans,
                );
            }
        }
        let min_solo_seed = solo
            .iter()
            .filter(|c| {
                c.cold_seed_prefill
                    && c.batch == 1
                    && matches!(c.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
            })
            .map(|c| c.capacity)
            .min();
        let mut rebuilt = Vec::new();
        self.packed_prefill_candidates(
            &mut rebuilt,
            values,
            age_price,
            discovery,
            min_solo_seed,
            &mut quoted_plans,
        );
        let retained = self.prune_padding(&mut rebuilt);
        if let Some(best) = rebuilt[..retained]
            .iter()
            .max_by(|a, b| self.compare_candidates(a, b))
        {
            return Some(best.clone());
        }
        let solo_retained = self.prune_padding(&mut solo);
        solo[..solo_retained]
            .iter()
            .max_by(|a, b| self.compare_candidates(a, b))
            .cloned()
    }

    fn resize_prefill(
        &self,
        mut candidate: Candidate,
        request: &LiveRequest,
        cut: Option<usize>,
        values: &[LaneValue],
        age_price: f64,
    ) -> Option<Candidate> {
        let mixed = candidate.kind == GraphKind::Mixed;
        let (kind, capacity, prefill, work) = if mixed {
            let catalog = self.mixed_catalog.iter()
                .filter(|&&(batch, width, _)| batch == candidate.batch && width == candidate.capacity)
                .map(|&(_, _, prefill)| prefill);
            let work = self.prefill_work_through(request, catalog.clone().max()?, cut);
            let prefill = catalog.filter(|&capacity| capacity >= work).min()?;
            (candidate.kind, candidate.capacity, prefill, work)
        } else {
            let terminal_only =
                self.prefill_requires_terminal_completion_for_age(request, cut, age_price);
            let catalog = self.prefill_catalog_for_terminal(
                request.prefill_kind(),
                terminal_only || request.deferred_prefill,
            );
            let max_capacity = if age_price > 0.0 && !terminal_only {
                candidate.capacity.min(*catalog.last()?)
            } else {
                *catalog.last()?
            };
            let work = self.prefill_work_through(request, max_capacity, cut);
            let capacity = *catalog.iter().find(|&&capacity| capacity >= work)?;
            let kind = self.resolve_prefill_kind(request, capacity, work, cut);
            (kind, capacity, 0, work)
        };
        let duration_ns = if mixed {
            self.costs.mixed_duration(
                candidate.batch,
                capacity,
                prefill,
                work,
                request.scheduled_consumed,
            )?
        } else {
            self.costs.prefill_duration(kind, capacity, work, request.scheduled_consumed)?
        };
        candidate.kind = kind;
        candidate.capacity = capacity;
        candidate.prefill_capacity = prefill;
        candidate.work = work;
        candidate.duration_ns = duration_ns;
        candidate.feedback = !kind.pipelines();
        candidate.cold_seed_prefill = candidate.cold_seed_prefill && !mixed && duration_ns == 0;
        let slot = request.handle.slot as usize;
        let kind = if mixed { GraphKind::Prefill } else { candidate.kind };
        let mut expected = self.prefill_lane_value(request, kind, work, values[slot]);
        if mixed {
            let decode = if self.speculative_widths.is_empty() { GraphKind::Decode } else { GraphKind::Speculative };
            expected += bits(candidate.mask.without(slot)).map(|slot| {
                let r = self.slots[slot].request.as_ref().unwrap();
                let tokens = self.lane_tokens(r, decode, candidate.capacity);
                values[slot].decode(
                    self.expected_speculative_tokens(r, tokens),
                    duration_ns as f64 / 1e6,
                )
            }).sum::<f64>();
        }
        candidate.rate = ValueRate::new(
            duration_ns,
            expected,
            age_price,
        );
        Some(candidate)
    }

    fn materialize(
        &self,
        candidate: Candidate,
        log_scale: f64,
        origin: PlanOrigin,
    ) -> ScheduledPlan {
        let cost_key = candidate.cost_key();
        let lengths = (candidate.packed_token_capacity != 0).then(||
            candidate.host_lengths.unwrap_or_else(||
                self.round_lengths_optimistic(candidate.mask, candidate.batch, candidate.draft_tokens,
                    candidate.capacity, candidate.packed_token_capacity, origin.is_acceptance())));
        let mut lanes = Vec::with_capacity(candidate.mask.count_ones() as usize);
        let mut epochs = Vec::with_capacity(lanes.capacity());
        for slot in bits(candidate.mask) {
            let r = self.slots[slot].request.as_ref().unwrap();
            let kind = if candidate.kind != GraphKind::Mixed {
                candidate.kind
            } else if candidate.prefill_slot == Some(slot) {
                GraphKind::Prefill
            } else if self.speculative_widths.is_empty() {
                GraphKind::Decode
            } else {
                GraphKind::Speculative
            };
            epochs.push(r.epoch);
            lanes.push(ScheduledLane {
                request: r.handle,
                start_position: r.scheduled_consumed,
                tokens: if let Some(ref host) = lengths {
                    host[slot]
                } else if kind.is_prefill() {
                    let capacity = if candidate.kind == GraphKind::Mixed {
                        candidate.prefill_capacity
                    } else {
                        candidate.capacity
                    };
                    let cut = self.checkpoint_cut(r);
                    self.prefill_work_through(r, capacity, cut)
                } else {
                    self.lane_tokens(r, kind, candidate.capacity)
                },
            });
        }
        let mut plan = ScheduledPlan {
            checkpoint_plans: Vec::new(),
            cold_seed_prefill: candidate.cold_seed_prefill && origin == PlanOrigin::Discovery,
            origin,
            selected_cost: self.selected_cost(cost_key),
            owner: self.plan_owner.clone(),
            epochs,
            estimated_duration_ns: candidate.duration_ns,
            selection_value_rate: candidate.rate.score,
            selection_log_scale: log_scale,
            step: ScheduledStep { draft_tokens: candidate.draft_tokens, packed_token_capacity: candidate.packed_token_capacity,
                kind: candidate.kind,
                batch_capacity: candidate.batch,
                token_capacity: candidate.capacity,
                mixed: (candidate.kind == GraphKind::Mixed).then(|| MixedStep {
                    prefill_capacity: candidate.prefill_capacity,
                    prefill_row: candidate
                        .prefill_slot
                        .map(|s| candidate.mask.count_before(s)),
                    speculative: !self.speculative_widths.is_empty(),
                }),
                lanes,
                requires_feedback: candidate.feedback,
            },
        };
        plan.checkpoint_plans = self.plan_checkpoints(&plan.step);
        plan.step.requires_feedback = self.plan_requires_feedback(&plan);
        plan
    }

    /// Summarizes ready decode and prefill work on this rank for DP-EP wave proposals.
    pub fn dp_ep_ready_summary(&self) -> DpEpReadySummary {
        let mut summary = DpEpReadySummary::default();
        if !self.submissions.is_empty() {
            return summary;
        }
        let need_scope = self.checkpoint_selections.borrow().is_none();
        let _checkpoint_selections = need_scope.then(|| self.checkpoint_planning_scope());
        let max_chunk = self.limits.prefill_chunk_size;
        let max_spec_width = self
            .speculative_fixed_width
            .or_else(|| self.speculative_widths.last().copied())
            .unwrap_or(1);
        let mut spec_requests = Vec::new();
        for entry in &self.slots {
            let Some(r) = entry.request.as_ref().filter(|r| self.eligible(r)) else {
                continue;
            };
            match self.request_kind(r) {
                Some(GraphKind::Resume) => {
                    let through = r.scheduled_consumed;
                    if through <= self.limits.max_sequence_tokens as u64
                        && self.pages_through(r, through) <= r.reserved_pages.len()
                    {
                        summary.ready_resume_lanes += 1;
                    }
                }
                Some(GraphKind::Speculative) => {
                    let min_through = r.scheduled_consumed.saturating_add(1);
                    if min_through <= self.limits.max_sequence_tokens as u64
                        && self.pages_through(r, min_through) <= r.reserved_pages.len()
                    {
                        spec_requests.push(r);
                    }
                }
                Some(GraphKind::Decode) => {
                    let through = r.scheduled_consumed.saturating_add(1);
                    if through <= self.limits.max_sequence_tokens as u64
                        && self.pages_through(r, through) <= r.reserved_pages.len()
                    {
                        summary.ready_decode_lanes += 1;
                        summary.ready_decode_tokens =
                            summary.ready_decode_tokens.saturating_add(1);
                        summary.max_decode_width = summary.max_decode_width.max(1);
                    }
                }
                Some(GraphKind::ScoredPrefill) => {
                    let cut = self.checkpoint_cut(r);
                    let work = self.prefill_work_through(r, max_chunk, cut);
                    let through = r.scheduled_consumed.saturating_add(work as u64);
                    if work > 0
                        && through <= self.limits.max_sequence_tokens as u64
                        && self.pages_through(r, through) <= r.reserved_pages.len()
                    {
                        summary.ready_prefill_lanes += 1;
                        summary.ready_scored_prefill_lanes += 1;
                        summary.max_single_prefill_tokens =
                            summary.max_single_prefill_tokens.max(work);
                    }
                }
                Some(GraphKind::Prefill) => {
                    let cut = self.checkpoint_cut(r);
                    let work = self.prefill_work_through(r, max_chunk, cut);
                    let through = r.scheduled_consumed.saturating_add(work as u64);
                    if work == 0
                        || through > self.limits.max_sequence_tokens as u64
                        || self.pages_through(r, through) > r.reserved_pages.len()
                    {
                        continue;
                    }
                    summary.ready_prefill_lanes += 1;
                    summary.max_single_prefill_tokens =
                        summary.max_single_prefill_tokens.max(work);
                    let cap = self
                        .prefill_catalog
                        .iter()
                        .copied()
                        .find(|&c| c >= work)
                        .unwrap_or(max_chunk);
                    let terminal_only = self.prefill_requires_terminal_completion(r, cut);
                    let resolved = self.resolve_prefill_kind(r, cap, work, cut);
                    if !terminal_only
                        && resolved == GraphKind::Prefill
                        && self.is_non_terminal_prefill(GraphKind::Prefill, cap)
                    {
                        summary.ready_encoder_prefill_lanes += 1;
                        summary.ready_encoder_prefill_tokens =
                            summary.ready_encoder_prefill_tokens.saturating_add(work);
                        summary.max_encoder_single_prefill_tokens =
                            summary.max_encoder_single_prefill_tokens.max(work);
                    } else {
                        summary.ready_terminal_prefill_lanes += 1;
                        summary.ready_terminal_prefill_tokens =
                            summary.ready_terminal_prefill_tokens.saturating_add(work);
                        summary.max_terminal_single_prefill_tokens =
                            summary.max_terminal_single_prefill_tokens.max(work);
                    }
                }
                _ => {}
            }
        }
        if !spec_requests.is_empty() {
            let ready_spec = spec_requests.len();
            let covering_batch = self
                .speculative_catalog
                .iter()
                .filter(|(_, widths)| widths.iter().any(|&w| w > 1))
                .map(|&(batch, _)| batch)
                .find(|&batch| batch >= ready_spec)
                .or_else(|| {
                    self.speculative_catalog
                        .iter()
                        .filter(|(_, widths)| widths.iter().any(|&w| w > 1))
                        .map(|&(batch, _)| batch)
                        .max()
                });
            let grammar_width = covering_batch.map_or(0, |batch| {
                self.packed_grammar_width_for_batch(batch, max_spec_width)
            });
            for r in spec_requests {
                let tokens = self.speculative_tokens_with_grammar(r, max_spec_width, grammar_width);
                let through = r.scheduled_consumed.saturating_add(tokens as u64);
                if tokens > 0
                    && through <= self.limits.max_sequence_tokens as u64
                    && self.pages_through(r, through) <= r.reserved_pages.len()
                {
                    summary.ready_decode_lanes += 1;
                    summary.ready_decode_tokens =
                        summary.ready_decode_tokens.saturating_add(tokens);
                    summary.max_decode_width = summary.max_decode_width.max(tokens);
                }
            }
        }
        summary
    }

    /// Plans one rank-local step (`Snapshot`, `Init`, `Restore`, `Vision`, or `Resume`)
    /// without invoking cross-rank collective scheduling.
    pub fn plan_rank_local(&self) -> Option<ScheduledPlan> {
        self.plan_rank_local_kinds(&[
            GraphKind::Snapshot,
            GraphKind::Init,
            GraphKind::Restore,
            GraphKind::Vision,
            GraphKind::Resume,
        ])
    }

    /// Plans one rank-local state maintenance step (`Snapshot`, `Init`, `Restore`, or `Vision`)
    /// excluding `Resume`. Used in dual-catalog narrow mode where `narrow-resume*` executes
    /// as a lockstep collective across all ranks.
    pub fn plan_rank_local_maintenance(&self) -> Option<ScheduledPlan> {
        self.plan_rank_local_kinds(&[
            GraphKind::Snapshot,
            GraphKind::Init,
            GraphKind::Restore,
            GraphKind::Vision,
        ])
    }

    /// Plans one rank-local `Snapshot` capture step without cross-rank collectives.
    pub fn plan_rank_local_snapshot(&self) -> Option<ScheduledPlan> {
        self.plan_rank_local_kinds(&[GraphKind::Snapshot])
    }

    /// Plans a `Resume` step capped to an explicit `batch_capacity` (for narrow lockstep
    /// `narrow-resume*` execution across all ranks).
    pub fn plan_resume_shape(&self, batch_capacity: usize) -> Option<ScheduledPlan> {
        if !self.submissions.is_empty() || batch_capacity == 0 {
            return None;
        }
        let key = cost::Key {
            drafts: 0,
            kind: GraphKind::Resume,
            batch: batch_capacity,
            tokens: 1,
            prefill: 0,
            packed: 0,
        };
        let duration_ns = self.costs.duration_key(key)?;
        let mut lanes = Vec::with_capacity(batch_capacity);
        let mut epochs = Vec::with_capacity(batch_capacity);
        for entry in &self.slots {
            if lanes.len() >= batch_capacity {
                break;
            }
            let Some(r) = entry
                .request
                .as_ref()
                .filter(|r| self.eligible(r) && self.request_kind(r) == Some(GraphKind::Resume))
            else {
                continue;
            };
            let tokens = self.lane_tokens(r, GraphKind::Resume, 1);
            let through = r.scheduled_consumed.saturating_add(tokens as u64);
            if through > self.limits.max_sequence_tokens as u64
                || self.pages_through(r, through) > r.reserved_pages.len()
            {
                continue;
            }
            epochs.push(r.epoch);
            lanes.push(ScheduledLane {
                request: r.handle,
                start_position: r.scheduled_consumed,
                tokens,
            });
        }
        if lanes.is_empty() {
            return None;
        }
        let step = ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Resume,
            batch_capacity,
            token_capacity: 1,
            packed_token_capacity: 0,
            mixed: None,
            lanes,
            requires_feedback: true,
        };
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
            checkpoint_plans: Vec::new(),
        };
        plan.step.requires_feedback = self.plan_requires_feedback(&plan);
        Some(plan)
    }

    fn plan_rank_local_kinds(&self, kinds: &[GraphKind]) -> Option<ScheduledPlan> {
        if !self.submissions.is_empty() {
            return None;
        }
        for &kind in kinds {
            if kind == GraphKind::Vision {
                for entry in &self.slots {
                    let Some(r) = entry.request.as_ref().filter(|r| {
                        self.eligible(r) && self.request_kind(r) == Some(GraphKind::Vision)
                    }) else {
                        continue;
                    };
                    let Some(&patches) = r.vision_patches.front() else {
                        continue;
                    };
                    let Some(&capacity) = self
                        .capabilities
                        .vision
                        .patch_capacities
                        .iter()
                        .find(|&&cap| cap >= patches)
                    else {
                        continue;
                    };
                    let key = cost::Key {
                        drafts: 0,
                        kind: GraphKind::Vision,
                        batch: 1,
                        tokens: capacity,
                        prefill: 0,
                        packed: 0,
                    };
                    let Some(duration_ns) = self.costs.duration_key(key) else {
                        continue;
                    };
                    let step = ScheduledStep {
                        draft_tokens: 0,
                        kind: GraphKind::Vision,
                        batch_capacity: 1,
                        token_capacity: capacity,
                        packed_token_capacity: 0,
                        mixed: None,
                        lanes: vec![ScheduledLane {
                            request: r.handle,
                            start_position: r.scheduled_consumed,
                            tokens: self.lane_tokens(r, GraphKind::Vision, capacity),
                        }],
                        requires_feedback: true,
                    };
                    return Some(ScheduledPlan {
                        owner: self.plan_owner.clone(),
                        step,
                        epochs: vec![r.epoch],
                        estimated_duration_ns: duration_ns,
                        selection_value_rate: 0.0,
                        selection_log_scale: 0.0,
                        origin: PlanOrigin::Ordinary,
                        cold_seed_prefill: false,
                        selected_cost: self.selected_cost(key),
                        checkpoint_plans: Vec::new(),
                    });
                }
                continue;
            }
            let batches = self.costs.batches(kind);
            if batches.is_empty() {
                continue;
            }
            let mut ready = Vec::new();
            for entry in &self.slots {
                if let Some(r) = entry
                    .request
                    .as_ref()
                    .filter(|r| self.eligible(r) && self.request_kind(r) == Some(kind))
                {
                    ready.push(r);
                }
            }
            if ready.is_empty() {
                continue;
            }
            let batch = *batches
                .iter()
                .find(|&&b| b >= ready.len())
                .unwrap_or_else(|| batches.last().unwrap());
            ready.truncate(batch);
            let key = cost::Key {
                drafts: 0,
                kind,
                batch,
                tokens: 1,
                prefill: 0,
                packed: 0,
            };
            let Some(duration_ns) = self.costs.duration_key(key) else {
                continue;
            };
            let mut lanes = Vec::with_capacity(ready.len());
            let mut epochs = Vec::with_capacity(ready.len());
            for r in ready {
                let tokens = self.lane_tokens(r, kind, 1);
                let through = r.scheduled_consumed.saturating_add(tokens as u64);
                if through > self.limits.max_sequence_tokens as u64
                    || self.pages_through(r, through) > r.reserved_pages.len()
                {
                    continue;
                }
                epochs.push(r.epoch);
                lanes.push(ScheduledLane {
                    request: r.handle,
                    start_position: r.scheduled_consumed,
                    tokens,
                });
            }
            if lanes.is_empty() {
                continue;
            }
            let step = ScheduledStep {
                draft_tokens: 0,
                kind,
                batch_capacity: batch,
                token_capacity: 1,
                packed_token_capacity: 0,
                mixed: None,
                lanes,
                requires_feedback: true,
            };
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
                checkpoint_plans: Vec::new(),
            };
            plan.step.requires_feedback = self.plan_requires_feedback(&plan);
            return Some(plan);
        }
        None
    }

    /// Plans a single-request prefill (`Prefill`, `TerminalPrefill`, or `ScoredPrefill`)
    /// matching an explicit prepared capacity.
    pub fn plan_single_prefill(&self, kind: GraphKind, capacity: usize) -> Option<ScheduledPlan> {
        self.with_checkpoint_planning_scope(|| {
            self.plan_single_prefill_for_proposal(kind, capacity)
                .map(|plan| plan.into_scheduled_plan(self))
        })
    }

    /// Plans a single-request prefill candidate without materializing checkpoint quotes,
    /// allowing DP-EP wave proposal scoring to defer `plan_checkpoints` until execution.
    pub fn plan_single_prefill_for_proposal(
        &self,
        kind: GraphKind,
        capacity: usize,
    ) -> Option<PrefillProposalPlan> {
        if !self.submissions.is_empty() || !kind.is_prefill() {
            return None;
        }
        let key = cost::Key {
            drafts: 0,
            kind,
            batch: 1,
            tokens: capacity,
            prefill: 0,
            packed: 0,
        };
        let duration_ns = self.costs.duration_key(key)?;
        let need_scope = self.checkpoint_selections.borrow().is_none();
        let _checkpoint_selections = need_scope.then(|| self.checkpoint_planning_scope());
        let expected_request_kind = if kind == GraphKind::ScoredPrefill {
            GraphKind::ScoredPrefill
        } else {
            GraphKind::Prefill
        };
        let mut best: Option<(
            bool,
            bool,
            bool,
            std::cmp::Reverse<u64>,
            bool,
            usize,
            std::cmp::Reverse<u64>,
            usize,
        )> = None;
        let aged_count = self
            .slots
            .iter()
            .filter_map(|e| e.request.as_ref())
            .filter(|r| {
                self.eligible(r)
                    && self.request_kind(r) == Some(expected_request_kind)
                    && self
                        .now_ns
                        .saturating_sub(r.accounting.last_progress_ns)
                        >= SINGLE_PREFILL_STARVATION_AGE_NS
            })
            .count();
        // When >= 2 eligible single-lane prefills exceed the 8 s starvation threshold
        // (e.g. during a high-concurrency cold storm), interleave SRPT waves with a
        // periodic oldest-aged FIFO rescue wave every `SINGLE_PREFILL_AGED_RESCUE_PERIOD`
        // steps so short completing turns drain promptly without starving long prompts.
        // When 0 or 1 lanes are aged, preserve the exact non-storm selection order.
        let use_storm_srpt =
            aged_count >= 2 && self.submitted.0 % SINGLE_PREFILL_AGED_RESCUE_PERIOD != 0;
        let mut best_srpt: Option<(
            bool,                   // prefers
            bool,                   // in_progress
            bool,                   // completes_prompt
            std::cmp::Reverse<u64>, // remaining prompt tokens (shortest first)
            std::cmp::Reverse<u64>, // admission_order (oldest tie-break)
            usize,                  // work
            usize,                  // slot
        )> = None;
        let is_standalone_full_main = kind == GraphKind::Prefill
            && !self.terminal_prefill_catalog.is_empty()
            && !self.is_non_terminal_prefill(kind, capacity);
        let max_prefill_cap = self.prefill_catalog.last().copied().unwrap_or(0);
        for (slot, entry) in self.slots.iter().enumerate() {
            let Some(r) = entry.request.as_ref().filter(|r| {
                self.eligible(r) && self.request_kind(r) == Some(expected_request_kind)
            }) else {
                continue;
            };
            let cut = self.checkpoint_cut(r);
            let work = self.prefill_work_through(r, capacity, cut);
            if work == 0 {
                continue;
            }
            let Some(through) = r.scheduled_consumed.checked_add(work as u64) else {
                continue;
            };
            if through > self.limits.max_sequence_tokens as u64
                || self.pages_through(r, through) > r.reserved_pages.len()
            {
                continue;
            }
            let next_stop = cut
                .unwrap_or(r.prompt_tokens)
                .min(r.prefill_limit())
                .min(r.prompt_tokens) as u64;
            let completes_stop = through >= next_stop;
            let completes_prompt = through >= r.prompt_tokens as u64;
            let terminal_only = self.prefill_requires_terminal_completion(r, cut);
            let resolved = self.resolve_prefill_kind(r, capacity, work, cut);
            if kind == GraphKind::Prefill && (terminal_only || resolved != GraphKind::Prefill) {
                continue;
            }
            // Standalone FullMainOnly `Prefill` shapes (for example, `prefill256` with no
            // `terminal_prefill256` twin) serve stops that fit their capacity instead of
            // slicing partial slivers off longer prompts covered by larger `EncoderOnly` graphs.
            if is_standalone_full_main
                && !completes_stop
                && max_prefill_cap > capacity
                && self.prefill_work_through(r, max_prefill_cap, cut) > work
            {
                continue;
            }
            let prefers = resolved == kind || (kind == GraphKind::TerminalPrefill && terminal_only);
            // Prefer finishing an already-started multi-chunk prefill over starting an
            // unstarted request so a shared-prefix leader reaches its checkpoint cut and
            // unlocks late-prefix rebinding for waiting peers without redundant prefill.
            let in_progress = r.scheduled_consumed > r.prefix_tokens;
            if use_storm_srpt {
                let remaining = (r.prompt_tokens as u64).saturating_sub(r.scheduled_consumed);
                let cand = (
                    prefers,
                    in_progress,
                    completes_prompt,
                    std::cmp::Reverse(remaining),
                    std::cmp::Reverse(r.admission_order),
                    work,
                    slot,
                );
                if best_srpt.is_none_or(|b| {
                    (b.0, b.1, b.2, b.3, b.4, std::cmp::Reverse(b.6))
                        < (
                            cand.0,
                            cand.1,
                            cand.2,
                            cand.3,
                            cand.4,
                            std::cmp::Reverse(cand.6),
                        )
                }) {
                    best_srpt = Some(cand);
                }
                continue;
            }
            let aged = self
                .now_ns
                .saturating_sub(r.accounting.last_progress_ns)
                >= SINGLE_PREFILL_STARVATION_AGE_NS;
            let age_order = std::cmp::Reverse(if aged { r.admission_order } else { 0 });
            // Pre-starvation SRPT tie-break strictly for uncached cold prompts with no
            // uncached interior message boundary ahead of `prefix_tokens`: `Reverse(0)`
            // keeps cached-prefix turns and shared-preamble pioneers strictly ahead in
            // baseline slot order while breaking equal-`work` ties among concurrent
            // unshared cold arrivals by shortest remaining prompt tokens (`Reverse(remaining)`).
            let remaining = (r.prompt_tokens as u64).saturating_sub(r.scheduled_consumed);
            let has_uncached_boundary = r
                .message_boundaries
                .iter()
                .any(|&b| (b as u64) > r.prefix_tokens && b < r.prompt_tokens);
            let unshared_cold = !aged && r.prefix_tokens == 0 && !has_uncached_boundary;
            let short_rem_tiebreak = std::cmp::Reverse(if unshared_cold { remaining } else { 0 });
            if best.is_none_or(
                |(b_pref, b_prog, b_aged, b_order, b_complete, b_work, b_short, b_slot)| {
                    (
                        prefers,
                        in_progress,
                        aged,
                        age_order,
                        completes_prompt,
                        work,
                        short_rem_tiebreak,
                        std::cmp::Reverse(slot),
                    ) > (
                        b_pref,
                        b_prog,
                        b_aged,
                        b_order,
                        b_complete,
                        b_work,
                        b_short,
                        std::cmp::Reverse(b_slot),
                    )
                },
            ) {
                best = Some((
                    prefers,
                    in_progress,
                    aged,
                    age_order,
                    completes_prompt,
                    work,
                    short_rem_tiebreak,
                    slot,
                ));
            }
        }
        let (work, slot) = if let Some(b) = best_srpt {
            (b.5, b.6)
        } else {
            let (_, _, _, _, _, work, _, slot) = best?;
            (work, slot)
        };
        let r = self.slots[slot].request.as_ref().unwrap();
        let step = ScheduledStep {
            draft_tokens: 0,
            kind,
            batch_capacity: 1,
            token_capacity: capacity,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: r.handle,
                start_position: r.scheduled_consumed,
                tokens: work,
            }],
            requires_feedback: true,
        };
        let plan = ScheduledPlan {
            owner: self.plan_owner.clone(),
            step,
            epochs: vec![r.epoch],
            estimated_duration_ns: duration_ns,
            selection_value_rate: 0.0,
            selection_log_scale: 0.0,
            origin: PlanOrigin::Ordinary,
            cold_seed_prefill: false,
            selected_cost: self.selected_cost(key),
            checkpoint_plans: Vec::new(),
        };
        Some(PrefillProposalPlan(plan))
    }

    /// Plans a multi-lane packed prefill (`Prefill` or `TerminalPrefill` with shared token
    /// rows) matching an explicit prepared graph shape.
    pub fn plan_packed_prefill(
        &self,
        kind: GraphKind,
        batch_capacity: usize,
        token_capacity: usize,
        packed_token_capacity: usize,
    ) -> Option<ScheduledPlan> {
        self.with_checkpoint_planning_scope(|| {
            self.plan_packed_prefill_for_proposal(
                kind,
                batch_capacity,
                token_capacity,
                packed_token_capacity,
            )
            .map(|plan| plan.into_scheduled_plan(self))
        })
    }

    /// Plans a multi-lane packed prefill candidate without materializing checkpoint quotes,
    /// allowing DP-EP wave proposal scoring to defer `plan_checkpoints` until execution.
    pub fn plan_packed_prefill_for_proposal(
        &self,
        kind: GraphKind,
        batch_capacity: usize,
        token_capacity: usize,
        packed_token_capacity: usize,
    ) -> Option<PrefillProposalPlan> {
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
        let lane_limit = self.packed_prefill_query_limit(
            kind,
            batch_capacity,
            token_capacity,
            packed_token_capacity,
        );
        let duration_ns = self.costs.duration_key(key)?;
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
        let need_scope = self.checkpoint_selections.borrow().is_none();
        let _checkpoint_selections = need_scope.then(|| self.checkpoint_planning_scope());
        // On sub-window Contract-3 packed `TerminalPrefill` shapes (`token_capacity <
        // packed_token_capacity`), `EncoderOnly` multi-chunk prompts (`dp_ep_ready_summary`
        // classification) stay behind `TerminalPrefill`-class lanes (`prefers = !is_encoder_only`),
        // and once >= 2 non-`EncoderOnly` lanes form a productive packed wave we stop before
        // piggybacking `EncoderOnly` cold prompts into spare slots. Legacy `token_capacity ==
        // packed_token_capacity` shapes and `< 2` non-`EncoderOnly` queues keep `EncoderOnly`
        // lanes eligible so legacy clamping and liveness fallbacks remain intact.
        let sub_window_terminal = kind == GraphKind::TerminalPrefill
            && !self.terminal_prefill_catalog.is_empty()
            && token_capacity < packed_token_capacity;
        let max_chunk = self.limits.prefill_chunk_size;
        let mut candidates: Vec<(bool, bool, bool, bool, u64, u64, usize, usize)> = Vec::new();
        for (slot, entry) in self.slots.iter().enumerate() {
            let Some(r) = entry.request.as_ref().filter(|r| {
                self.eligible(r)
                    && Self::is_text_only_prefill_request(r)
                    && self.request_kind(r) == Some(GraphKind::Prefill)
            }) else {
                continue;
            };
            let cut = self.checkpoint_cut(r);
            let terminal_only = self.prefill_requires_terminal_completion(r, cut);
            let max_work = self.prefill_work_through(r, lane_limit, cut);
            if max_work == 0
                || !self.packed_prefill_lane_compatible(
                    r,
                    kind,
                    non_terminal,
                    terminal_only,
                    max_work,
                    cut,
                )
            {
                continue;
            }
            let through = r.scheduled_consumed.saturating_add(max_work as u64);
            let completes_prompt = through >= r.prompt_tokens as u64;
            let is_encoder_only = sub_window_terminal && !terminal_only && {
                let full_work = self.prefill_work_through(r, max_chunk, cut);
                if full_work > max_work {
                    let full_cap = self
                        .prefill_catalog
                        .iter()
                        .copied()
                        .find(|&c| c >= full_work)
                        .unwrap_or(max_chunk);
                    self.resolve_prefill_kind(r, full_cap, full_work, cut) == GraphKind::Prefill
                        && self.is_non_terminal_prefill(GraphKind::Prefill, full_cap)
                } else {
                    false
                }
            };
            let can_use_non_terminal = self.packed_prefill_lane_compatible(
                r,
                GraphKind::Prefill,
                packed_non_terminal,
                terminal_only,
                max_work,
                cut,
            );
            let prefers = match kind {
                GraphKind::TerminalPrefill => {
                    if sub_window_terminal {
                        // Keep every non-`EncoderOnly` lane (both `terminal_only` and
                        // tail-window `TerminalPrefill` lanes) in the preferred tier;
                        // multi-chunk `EncoderOnly` lanes (including mid-flight
                        // `deferred_prefill` chunks that advance via single-lane
                        // `Prefill`) stay behind `>= 2` preferred lanes.
                        !is_encoder_only
                    } else {
                        terminal_only || !can_use_non_terminal
                    }
                }
                GraphKind::Prefill => can_use_non_terminal,
                _ => false,
            };
            let in_progress = r.scheduled_consumed > r.prefix_tokens;
            let aged = self.now_ns.saturating_sub(r.accounting.last_progress_ns)
                >= PACKED_PREFILL_STARVATION_AGE_NS;
            let remaining_prompt = (r.prompt_tokens as u64).saturating_sub(r.scheduled_consumed);
            candidates.push((
                prefers,
                in_progress,
                completes_prompt,
                aged,
                r.admission_order,
                remaining_prompt,
                max_work,
                slot,
            ));
        }
        if candidates.is_empty() {
            return None;
        }
        // Sort into completion-first SRPT/SJF order within `(prefers, in_progress)` tiers:
        // turns that complete within `lane_limit` first in ascending `max_work` order, then
        // non-completing lanes by ascending `max_work` and shortest total `remaining_prompt`.
        // During admission below, completion-first priority is dynamically re-checked against
        // `lane_limit.min(remaining)` so a lane whose `max_work > remaining` never leapfrogs
        // genuinely completing or shorter-work lanes once `packed_token_capacity` runs low.
        // Starvation freedom is enforced by reserving at most ONE oldest admissible aged lane
        // per wave, preventing bursts from collapsing into FIFO.
        candidates.sort_by_key(
            |&(
                prefers,
                in_progress,
                completes_prompt,
                _aged,
                admission_order,
                rem_prompt,
                max_work,
                slot,
            )| {
                (
                    !prefers,
                    !in_progress,
                    !completes_prompt,
                    max_work,
                    rem_prompt,
                    admission_order,
                    slot,
                )
            },
        );
        let mut remaining = packed_token_capacity;
        let mut lanes = Vec::with_capacity(batch_capacity.min(candidates.len()));
        let mut epochs = Vec::with_capacity(batch_capacity.min(candidates.len()));
        let page_tokens = self.capabilities.page_tokens as u64;
        let mut pending_cut_keys: Vec<(u64, crate::cache::PrefixKey)> = Vec::new();
        let try_admit = |slot: usize,
                         lanes: &mut Vec<ScheduledLane>,
                         epochs: &mut Vec<u64>,
                         remaining: &mut usize,
                         pending_cut_keys: &mut Vec<(u64, crate::cache::PrefixKey)>|
         -> bool {
            if lanes.len() >= batch_capacity || *remaining == 0 {
                return false;
            }
            let r = self.slots[slot].request.as_ref().unwrap();
            let unstarted = !self.coordinated_preemption
                && r.fresh_admission
                && !r.prompt_logprobs
                && r.consumed_tokens == r.prefix_tokens
                && r.scheduled_consumed == r.prefix_tokens
                && r.private_pages.is_empty();
            if unstarted
                && pending_cut_keys.iter().any(|&(cut_pos, cut_key)| {
                    cut_pos > r.prefix_tokens
                        && cut_pos < r.prompt_tokens as u64
                        && cut_pos / page_tokens > r.prefix_tokens / page_tokens
                        && !r.prefill_spans.iter().any(|span| {
                            span.start < cut_pos as usize && (cut_pos as usize) < span.end
                        })
                        && r.history.key_at(cut_pos) == Some(cut_key)
                })
            {
                // Defer unstarted duplicate-prefix followers when an earlier lane in
                // this packed wave is already heading toward their shared checkpoint cut
                // so they rebind via `RequestPhase::Restore` instead of duplicating prefill.
                return false;
            }
            let cut = self.checkpoint_cut(r);
            let terminal_only = self.prefill_requires_terminal_completion(r, cut);
            let take = self.prefill_work_through(r, lane_limit.min(*remaining), cut);
            if take == 0 {
                return false;
            }
            let Some(through) = r.scheduled_consumed.checked_add(take as u64) else {
                return false;
            };
            if through > self.limits.max_sequence_tokens as u64
                || self.pages_through(r, through) > r.reserved_pages.len()
            {
                return false;
            }
            if !self.packed_prefill_lane_compatible(
                r,
                kind,
                non_terminal,
                terminal_only,
                take,
                cut,
            ) {
                return false;
            }
            if self.limits.snapshots > 0
                && let Some(cut_pos) = cut
                && cut_pos < r.prompt_tokens
                && (cut_pos as u64) / page_tokens > r.prefix_tokens / page_tokens
                && let Some(cut_key) = r.history.key_at(cut_pos as u64)
            {
                pending_cut_keys.push((cut_pos as u64, cut_key));
            }
            epochs.push(r.epoch);
            lanes.push(ScheduledLane {
                request: r.handle,
                start_position: r.scheduled_consumed,
                tokens: take,
            });
            *remaining -= take;
            true
        };

        let mut scheduled_aged = false;
        for want_prefers in [true, false] {
            if lanes.len() >= batch_capacity || remaining == 0 {
                break;
            }
            if sub_window_terminal && !want_prefers && lanes.len() >= 2 {
                break;
            }
            // 1. Finish already-started multi-chunk prefills first (aged oldest first, then
            //    lanes completing within `lane_limit.min(remaining)`, then remaining partials
            //    by ascending `work.min(remaining)` and shortest `remaining_prompt`).
            let mut in_prog_aged: Vec<(u64, u64, usize, usize)> = candidates
                .iter()
                .filter(|&&(prefers, in_progress, _, aged, ..)| {
                    prefers == want_prefers && in_progress && aged
                })
                .map(|&(_, _, _, _, order, rem_p, work, slot)| (order, rem_p, work, slot))
                .collect();
            in_prog_aged.sort_unstable();
            for (_, _, _, slot) in in_prog_aged {
                if lanes.len() >= batch_capacity || remaining == 0 {
                    break;
                }
                if try_admit(
                    slot,
                    &mut lanes,
                    &mut epochs,
                    &mut remaining,
                    &mut pending_cut_keys,
                ) {
                    scheduled_aged = true;
                }
            }

            let mut in_prog_pending: Vec<(bool, u64, u64, usize, usize)> = candidates
                .iter()
                .filter(|&&(prefers, in_progress, _, aged, ..)| {
                    prefers == want_prefers && in_progress && !aged
                })
                .map(|&(_, _, comp, _, order, rem_p, work, slot)| (comp, order, rem_p, work, slot))
                .collect();
            let mut in_prog_admitted = vec![false; in_prog_pending.len()];
            // 1a. Already-started lanes that genuinely complete within `lane_limit.min(remaining)`.
            for (idx, &(comp, _, _, work, slot)) in in_prog_pending.iter().enumerate() {
                if lanes.len() >= batch_capacity || remaining == 0 {
                    break;
                }
                if comp
                    && work <= remaining
                    && try_admit(
                        slot,
                        &mut lanes,
                        &mut epochs,
                        &mut remaining,
                        &mut pending_cut_keys,
                    )
                {
                    in_prog_admitted[idx] = true;
                }
            }
            // 1b. Remaining already-started lanes (none of which complete under `remaining`),
            //     ranked by actual work under `lane_limit.min(remaining)` then `remaining_prompt`.
            if lanes.len() < batch_capacity && remaining > 0 {
                let mut rest: Vec<(usize, u64, u64, usize)> = in_prog_pending
                    .drain(..)
                    .enumerate()
                    .filter(|&(idx, _)| !in_prog_admitted[idx])
                    .map(|(_, (_, order, rem_p, work, slot))| (work, rem_p, order, slot))
                    .collect();
                rest.sort_by_key(|&(work, rem_p, order, slot)| {
                    (work.min(remaining), rem_p, order, slot)
                });
                for (_, _, _, slot) in rest {
                    if lanes.len() >= batch_capacity || remaining == 0 {
                        break;
                    }
                    try_admit(
                        slot,
                        &mut lanes,
                        &mut epochs,
                        &mut remaining,
                        &mut pending_cut_keys,
                    );
                }
            }

            // 2. Reserve at most ONE oldest admissible aged unstarted lane per wave for
            //    strict starvation freedom without collapsing the rest of the wave to FIFO.
            let mut reserved_aged_slot: Option<usize> = None;
            if !scheduled_aged && lanes.len() < batch_capacity && remaining > 0 {
                let mut aged_unstarted: Vec<(u64, usize, usize)> = candidates
                    .iter()
                    .filter(|&&(prefers, in_progress, _, aged, ..)| {
                        prefers == want_prefers && !in_progress && aged
                    })
                    .map(|&(_, _, _, _, order, _, work, slot)| (order, work, slot))
                    .collect();
                aged_unstarted.sort_unstable();
                for (_, _, slot) in aged_unstarted {
                    if try_admit(
                        slot,
                        &mut lanes,
                        &mut epochs,
                        &mut remaining,
                        &mut pending_cut_keys,
                    ) {
                        scheduled_aged = true;
                        reserved_aged_slot = Some(slot);
                        break;
                    }
                }
            }

            // 3. Fill all remaining lanes and tokens in completion-first SRPT/SJF order
            //    relative to the live `lane_limit.min(remaining)` budget:
            //    3a. Lanes that genuinely complete within `remaining` (already sorted by
            //        ascending `max_work`, then `remaining_prompt`).
            let mut admitted_unstarted: Vec<usize> = Vec::new();
            for &(prefers, in_progress, comp, _, _, _, work, slot) in &candidates {
                if lanes.len() >= batch_capacity || remaining == 0 {
                    break;
                }
                if prefers != want_prefers
                    || in_progress
                    || reserved_aged_slot == Some(slot)
                    || !comp
                    || work > remaining
                {
                    continue;
                }
                if try_admit(
                    slot,
                    &mut lanes,
                    &mut epochs,
                    &mut remaining,
                    &mut pending_cut_keys,
                ) {
                    admitted_unstarted.push(slot);
                }
            }
            //    3b. Remaining unstarted lanes (including formerly-completing lanes whose
            //        `max_work > remaining`, now non-completing under `remaining`), ranked by
            //        effective work `work.min(remaining)`, then shortest `remaining_prompt`.
            if lanes.len() < batch_capacity && remaining > 0 {
                let mut partials: Vec<(usize, u64, u64, usize)> = candidates
                    .iter()
                    .filter(|&&(prefers, in_progress, _, _, _, _, _, slot)| {
                        prefers == want_prefers
                            && !in_progress
                            && reserved_aged_slot != Some(slot)
                            && !admitted_unstarted.contains(&slot)
                    })
                    .map(|&(_, _, _, _, order, rem_p, work, slot)| (work, rem_p, order, slot))
                    .collect();
                partials.sort_by_key(|&(work, rem_p, order, slot)| {
                    (work.min(remaining), rem_p, order, slot)
                });
                for (_, _, _, slot) in partials {
                    if lanes.len() >= batch_capacity || remaining == 0 {
                        break;
                    }
                    try_admit(
                        slot,
                        &mut lanes,
                        &mut epochs,
                        &mut remaining,
                        &mut pending_cut_keys,
                    );
                }
            }
        }
        if lanes.is_empty() {
            return None;
        }
        let step = ScheduledStep {
            draft_tokens: 0,
            kind,
            batch_capacity,
            token_capacity,
            packed_token_capacity,
            mixed: None,
            lanes,
            requires_feedback: true,
        };
        step.validate_mixed().ok()?;
        let plan = ScheduledPlan {
            owner: self.plan_owner.clone(),
            step,
            epochs,
            estimated_duration_ns: duration_ns,
            selection_value_rate: 0.0,
            selection_log_scale: 0.0,
            origin: PlanOrigin::Ordinary,
            cold_seed_prefill: false,
            selected_cost: self.selected_cost(key),
            checkpoint_plans: Vec::new(),
        };
        Some(PrefillProposalPlan(plan))
    }

    /// Plans a fused speculative decode step matching an explicit
    /// `(batch, width, drafts, packed)` prepared shape for cross-rank fleet alignment.
    pub fn plan_speculative_shape(
        &self,
        batch_capacity: usize,
        token_capacity: usize,
        draft_tokens: usize,
        packed_token_capacity: usize,
    ) -> Option<ScheduledPlan> {
        if !self.submissions.is_empty() || self.speculative_widths.is_empty() {
            return None;
        }
        let key = cost::Key {
            drafts: draft_tokens,
            kind: GraphKind::Speculative,
            batch: batch_capacity,
            tokens: token_capacity,
            prefill: 0,
            packed: packed_token_capacity,
        };
        let duration_ns = self.costs.duration_key(key)?;
        let max_lane_tokens = token_capacity.min(draft_tokens.saturating_add(1));
        let mut eligible = Vec::new();
        for (slot, entry) in self.slots.iter().enumerate() {
            let Some(r) = entry.request.as_ref().filter(|r| {
                self.eligible(r) && self.request_kind(r) == Some(GraphKind::Speculative)
            }) else {
                continue;
            };
            let tokens = self.speculative_tokens_for_shape(
                r,
                batch_capacity,
                draft_tokens,
                token_capacity,
                packed_token_capacity,
            );
            if tokens == 0 {
                continue;
            }
            let Some(through) = r.scheduled_consumed.checked_add(tokens as u64) else {
                continue;
            };
            if through > self.limits.max_sequence_tokens as u64
                || self.pages_through(r, through) > r.reserved_pages.len()
            {
                continue;
            }
            eligible.push((
                r.last_use.0,
                r.generated_tokens,
                r.admission_order,
                slot,
                tokens,
            ));
        }
        eligible.sort_by_key(|&(last_use, generated, admission_order, slot, _)| {
            (last_use, generated, admission_order, slot)
        });
        let mut selected_slots: Vec<(usize, usize)> = eligible
            .into_iter()
            .take(batch_capacity)
            .map(|(_, _, _, slot, tokens)| (slot, tokens))
            .collect();
        selected_slots.sort_by_key(|&(slot, _)| slot);
        let mut mask = LaneMask::EMPTY;
        for &(slot, _) in &selected_slots {
            mask.insert(slot);
        }
        if selected_slots.is_empty() {
            return None;
        }
        let host_lengths = (token_capacity > 1
            && !self.gpu_prefix_allocation(
                batch_capacity,
                draft_tokens,
                token_capacity,
                packed_token_capacity,
            ))
        .then(|| {
            self.round_lengths_optimistic(
                mask,
                batch_capacity,
                draft_tokens,
                token_capacity,
                packed_token_capacity,
                false,
            )
        });
        let mut lanes = Vec::with_capacity(selected_slots.len());
        let mut epochs = Vec::with_capacity(selected_slots.len());
        for (slot, default_tokens) in selected_slots {
            let r = self.slots[slot].request.as_ref().unwrap();
            let tokens = host_lengths.as_ref().map_or(default_tokens, |lengths| {
                lengths[slot].min(max_lane_tokens).max(1)
            });
            epochs.push(r.epoch);
            lanes.push(ScheduledLane {
                request: r.handle,
                start_position: r.scheduled_consumed,
                tokens,
            });
        }
        let step = ScheduledStep {
            draft_tokens,
            kind: GraphKind::Speculative,
            batch_capacity,
            token_capacity,
            packed_token_capacity,
            mixed: None,
            lanes,
            requires_feedback: true,
        };
        step.validate_mixed().ok()?;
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
            checkpoint_plans: Vec::new(),
        };
        plan.step.requires_feedback = self.plan_requires_feedback(&plan);
        Some(plan)
    }

    /// Plans a non-speculative `Decode` step matching an explicit prepared `batch_capacity`.
    pub fn plan_decode_shape(&self, batch_capacity: usize) -> Option<ScheduledPlan> {
        if !self.submissions.is_empty() || !self.speculative_widths.is_empty() {
            return None;
        }
        let key = cost::Key {
            drafts: 0,
            kind: GraphKind::Decode,
            batch: batch_capacity,
            tokens: 1,
            prefill: 0,
            packed: 0,
        };
        let duration_ns = self.costs.duration_key(key)?;
        let mut eligible = Vec::new();
        for (slot, entry) in self.slots.iter().enumerate() {
            let Some(r) = entry
                .request
                .as_ref()
                .filter(|r| self.eligible(r) && self.request_kind(r) == Some(GraphKind::Decode))
            else {
                continue;
            };
            let Some(through) = r.scheduled_consumed.checked_add(1) else {
                continue;
            };
            if through > self.limits.max_sequence_tokens as u64
                || self.pages_through(r, through) > r.reserved_pages.len()
            {
                continue;
            }
            eligible.push((r.last_use.0, r.generated_tokens, r.admission_order, slot));
        }
        eligible.sort_by_key(|&(last_use, generated, admission_order, slot)| {
            (last_use, generated, admission_order, slot)
        });
        eligible.truncate(batch_capacity);
        eligible.sort_by_key(|&(_, _, _, slot)| slot);
        let mut lanes = Vec::with_capacity(eligible.len());
        let mut epochs = Vec::with_capacity(eligible.len());
        for (_, _, _, slot) in eligible {
            let r = self.slots[slot].request.as_ref().unwrap();
            epochs.push(r.epoch);
            lanes.push(ScheduledLane {
                request: r.handle,
                start_position: r.scheduled_consumed,
                tokens: 1,
            });
        }
        if lanes.is_empty() {
            return None;
        }
        let step = ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Decode,
            batch_capacity,
            token_capacity: 1,
            packed_token_capacity: 0,
            mixed: None,
            lanes,
            requires_feedback: true,
        };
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
            checkpoint_plans: Vec::new(),
        };
        plan.step.requires_feedback = self.plan_requires_feedback(&plan);
        Some(plan)
    }

    #[cfg(test)]
    pub(crate) fn phase_plan(
        &self,
        kind: GraphKind,
        request: Option<RequestHandle>,
    ) -> ScheduledPlan {
        let _checkpoint_selections = self.checkpoint_planning_scope();
        let (values, age_price, scale) = self.lane_values(0);
        let expected = if kind == GraphKind::TerminalPrefill {
            GraphKind::Prefill
        } else {
            kind
        };
        let mask = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(slot, entry)| {
                entry
                    .request
                    .as_ref()
                    .filter(|r| {
                        self.eligible(r)
                            && self.request_kind(r) == Some(expected)
                            && request.is_none_or(|h| h == r.handle)
                    })
                    .map(|_| slot)
            })
            .collect();
        let mut candidates = Vec::new();
        let discovery = cost::PrefillDiscoveryAvailability::default();
        if kind.is_prefill() {
            let mut prefill_plans = vec![PrefillSlotPlan::default(); self.slots.len()];
            for &capacity in self.prefill_catalog(kind) {
                self.add_prefill_candidate(
                    &mut candidates, kind, capacity, mask, &values, age_price, discovery, &mut prefill_plans,
                );
            }
        } else {
            let mut curves = CurveCache::with_slots(false, self.slots.len());
            for &batch in self.costs.batches(kind) {
                self.add_candidate(
                    &mut candidates, kind, batch, 1, mask, &values, age_price, discovery, &mut curves,
                );
            }
        }
        let candidate = candidates
            .iter()
            .max_by(|a, b| {
                a.rate
                    .compare(b.rate)
                    .then(a.mask.count_ones().cmp(&b.mask.count_ones()))
                    .then(b.batch.cmp(&a.batch))
            })
            .expect("requested lifecycle operation must be feasible")
            .clone();
        let origin = if self.is_unmeasured_candidate(&candidate) { PlanOrigin::Discovery } else { PlanOrigin::Ordinary };
        self.materialize(candidate, scale, origin)
    }
}

pub(super) fn terminal_cleanup(request: &LiveRequest) -> bool {
    request.phase == RequestPhase::Snapshot
        && request.boundary_capture.is_none_or(|capture| {
            matches!(
                capture.resume,
                RequestPhase::Snapshot | RequestPhase::Finishing
            )
        })
}

pub(super) fn bits(mask: LaneMask) -> impl Iterator<Item = usize> {
    mask.iter()
}

pub(super) fn scratch() -> std::cell::RefCell<Vec<Candidate>> {
    std::cell::RefCell::new(Vec::new())
}
