/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Lockstep steady-state verifier tracking for zero-midpoint DP-EP split-speculative
//! stream chaining (`SplitProposal -> SplitVerify`).
//!
//! All `W` ranks publish per-rank grammar-mask presence, pre-wave active lane counts, and
//! prior-wave midpoint or retrospective chained feedback before entering
//! `DpEpCoordinator::agree_wave_with_reentry`, then read the single deterministic per-wave
//! decision immediately after the wave barrier with zero extra cross-rank barriers.

use std::collections::BTreeMap;
use std::sync::Mutex;

use super::dp_ep::{
    DpEpCatalog, DpEpSplitLadder, DpEpSplitMidpointBid, DpEpSplitVerifyAction, DpEpWaveDecision,
    MAX_DP_EP_SPLIT_PAIRS, MAX_DP_EP_SPLIT_RUNGS, dp_ep_split_pair_index, spec_load_bucket,
};
use super::manifest::{CollectiveClass, GraphKind, SpeculativeRole};

/// Ladder key for steady-state unmasked split-speculative stream chaining:
/// `(is_narrow, batch_capacity, token_capacity, draft_tokens, load_bucket)`.
pub(crate) type SplitChainKey = (bool, usize, usize, usize, usize);

/// Consecutive identical midpoint-agreed waves required before chaining a multi-rung ladder.
///
/// Strictly exceeds `DpEpSplitWorldController`'s 2-sample active rung probe window so active
/// width probing finishes without interference before chaining engages.
pub(crate) const SPLIT_CHAIN_WARMUP_STREAK: u32 = 3;

/// Maximum consecutive chained waves on a multi-rung ladder before one midpoint-synced audit wave.
pub(crate) const SPLIT_CHAIN_AUDIT_INTERVAL: u32 = 15;

/// Deterministic fleet-wide phase-2 plan for a chained Wide split-speculative wave.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SplitChainPlan {
    pub agreed_packed: usize,
    pub actions: Vec<DpEpSplitVerifyAction>,
}

/// Per-rank chained phase-2 assignment returned by [`DpEpSplitChain::resolve_wave`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SplitChainRankAssignment {
    pub agreed_packed: usize,
    pub action: DpEpSplitVerifyAction,
    /// `true` when this rank reported an active draft-dependent grammar mask before the wave
    /// barrier: it still skips cross-rank midpoint consensus (`agree_split_verify_causal`) and
    /// midpoint causal-matrix bidding, polling Phase 1 only to stage `packed_grammar_mask` before
    /// immediately submitting Phase 2 and auditing retrospectively in Phase-2 GPU shadow.
    pub masked_midpoint_defer: bool,
}

/// Fleet-summed marginal token-gain baseline captured on the last midpoint-synced wave that
/// confirmed a settled multi-rung plan.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SplitChainBaseline {
    pub rung_count: usize,
    pub min_packed: usize,
    pub packeds: [usize; MAX_DP_EP_SPLIT_RUNGS],
    pub delta_e: [f64; MAX_DP_EP_SPLIT_PAIRS],
}

impl SplitChainBaseline {
    pub(crate) fn from_bids(bids: &[DpEpSplitMidpointBid]) -> Option<Self> {
        let mut shared: Option<(usize, [usize; MAX_DP_EP_SPLIT_RUNGS])> = None;
        let mut min_packed = 0usize;
        let mut delta_e = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];
        for b in bids {
            if !b.eligible {
                return None;
            }
            if b.submitted_lanes == 0 {
                continue;
            }
            if b.rung_count == 0 || b.rung_count > MAX_DP_EP_SPLIT_RUNGS {
                return None;
            }
            match shared {
                None => shared = Some((b.rung_count, b.packeds)),
                Some((n, p)) if n == b.rung_count && p[..n] == b.packeds[..n] => {}
                Some(_) => return None,
            }
            min_packed = min_packed.max(b.first_draft_floor);
            for (acc, &val) in delta_e.iter_mut().zip(&b.delta_e) {
                *acc += val;
            }
        }
        let (rung_count, packeds) = shared?;
        Some(Self {
            rung_count,
            min_packed,
            packeds,
            delta_e,
        })
    }
}

#[derive(Clone, Debug, Default)]
struct SplitChainEntry {
    settled: Option<SplitChainPlan>,
    baseline: Option<SplitChainBaseline>,
    streak: u32,
    chained_since_audit: u32,
    pending_disagreement: bool,
}

/// Pure per-ladder stability state machine governing when an unmasked split wave may bypass
/// midpoint synchronization.
#[derive(Clone, Debug, Default)]
pub(crate) struct SplitChainTracker {
    entries: BTreeMap<SplitChainKey, SplitChainEntry>,
}

impl SplitChainTracker {
    pub(crate) fn observe_midpoint(
        &mut self,
        key: SplitChainKey,
        plan: SplitChainPlan,
        baseline: Option<SplitChainBaseline>,
    ) {
        let entry = self.entries.entry(key).or_default();
        entry.pending_disagreement = false;
        entry.chained_since_audit = 0;
        entry.baseline = baseline;
        if entry.settled.as_ref() == Some(&plan) {
            entry.streak = entry.streak.saturating_add(1);
        } else {
            entry.settled = Some(plan);
            entry.streak = 1;
        }
    }

    pub(crate) fn mark_disagreement(&mut self, key: SplitChainKey) {
        let entry = self.entries.entry(key).or_default();
        entry.pending_disagreement = true;
        entry.streak = 0;
        entry.chained_since_audit = 0;
    }

    pub(crate) fn baseline(&self, key: SplitChainKey) -> Option<SplitChainBaseline> {
        self.entries.get(&key).and_then(|entry| entry.baseline)
    }

    pub(crate) fn predict_chained(
        &mut self,
        key: SplitChainKey,
        active_ranks: &[bool],
        single_candidate: Option<SplitChainPlan>,
    ) -> Option<SplitChainPlan> {
        if let Some(only) = single_candidate {
            return Some(only);
        }
        let entry = self.entries.get_mut(&key)?;
        if entry.pending_disagreement {
            entry.pending_disagreement = false;
            entry.streak = 0;
            entry.chained_since_audit = 0;
            return None;
        }
        let settled = entry.settled.as_ref()?;
        let active_matches = settled.actions.len() == active_ranks.len()
            && settled
                .actions
                .iter()
                .zip(active_ranks)
                .all(|(action, &active)| {
                    matches!(action, DpEpSplitVerifyAction::Verify(_)) == active
                });
        if !active_matches || entry.streak < SPLIT_CHAIN_WARMUP_STREAK {
            return None;
        }
        if entry.chained_since_audit >= SPLIT_CHAIN_AUDIT_INTERVAL {
            entry.chained_since_audit = 0;
            return None;
        }
        entry.chained_since_audit += 1;
        Some(settled.clone())
    }
}

/// Resolves a single-candidate chained phase-2 plan when only one verifier rung covers the
/// fleet's active decode lanes (`packed_token_capacity >= max_active_lanes`), using the exact
/// heterogeneous/homogeneous idle-partner rule enforced by `DpEpCoordinator::agree_split_verify_causal`.
///
/// Applying the unique covering rung to every active rank is coverage-safe (`plan_is_chain_safe`)
/// and preserves emitted tokens because Phase 1 plans proposal lanes at `max_packed`, while
/// unlocking wave-1 chaining without waiting for 3-wave warmup on ladders where narrow rungs
/// cannot cover `max_active_lanes`.
pub(crate) fn resolve_single_candidate_plan(
    catalog: &DpEpCatalog,
    ladder: &DpEpSplitLadder,
    active_ranks: &[bool],
    batch_capacity: usize,
    pre_wave_active_decode: &[usize],
) -> Option<SplitChainPlan> {
    let max_active_lanes = active_ranks
        .iter()
        .zip(pre_wave_active_decode)
        .map(|(&active, &lanes)| if active { lanes.min(batch_capacity) } else { 0 })
        .max()
        .unwrap_or(0);
    let mut covering = ladder
        .verifiers
        .iter()
        .copied()
        .filter(|entry| entry.packed_token_capacity >= max_active_lanes);
    let only = covering.next()?;
    if covering.next().is_some() {
        return None;
    }
    let active_count = active_ranks.iter().filter(|&&active| active).count();
    let agreed_info = catalog.graph(only.graph_index);
    let idle_graph = if active_count < catalog.world_size
        && catalog.hetero_enabled()
        && agreed_info.collective_class == CollectiveClass::FullMainOnly
        && agreed_info.single_strip
        && let Some(zero_graph) = catalog.zero_live_full_main
        && active_count.saturating_mul(agreed_info.effective_tokens)
            <= catalog.ep_hetero_recv_tokens
    {
        zero_graph
    } else {
        only.graph_index
    };
    let actions = active_ranks
        .iter()
        .map(|&active| {
            if active {
                DpEpSplitVerifyAction::Verify(only)
            } else {
                DpEpSplitVerifyAction::ZeroLive {
                    graph_index: idle_graph,
                }
            }
        })
        .collect();
    Some(SplitChainPlan {
        agreed_packed: only.packed_token_capacity,
        actions,
    })
}

/// Verifies that every rank's phase-2 graph in `plan` has zero proposal-confidence writeback
/// (`SplitVerify`, width-1 `Speculative`, or non-speculative `Decode`/`Prefill`/`TerminalPrefill`)
/// so phase-2 execution on `resources.model` cannot race with phase-1 `proposal_confidence` D2H on
/// `resources.copy`, that every active rank's pre-wave active count fits within its verifier, and
/// that every rank with draft-dependent grammar masking binds `packed_grammar_mask` on its
/// resolved verifier.
fn plan_is_chain_safe(
    catalog: &DpEpCatalog,
    plan: &SplitChainPlan,
    batch_capacity: usize,
    pre_wave_active_decode: &[usize],
    pre_wave_grammar: &[bool],
) -> bool {
    if plan.actions.len() != pre_wave_active_decode.len()
        || plan.actions.len() != pre_wave_grammar.len()
    {
        return false;
    }
    plan.actions
        .iter()
        .zip(pre_wave_active_decode)
        .zip(pre_wave_grammar)
        .all(|((action, &active_decode), &grammar_active)| match *action {
            DpEpSplitVerifyAction::Verify(entry) => {
                entry.packed_token_capacity >= active_decode.min(batch_capacity)
                    && (!grammar_active || entry.binds_packed_grammar_mask)
            }
            DpEpSplitVerifyAction::ZeroLive { graph_index } => {
                let info = catalog.graph(graph_index);
                info.role == Some(SpeculativeRole::SplitVerify)
                    || (info.kind == GraphKind::Speculative && info.token_capacity <= 1)
                    || matches!(
                        info.kind,
                        GraphKind::Decode | GraphKind::Prefill | GraphKind::TerminalPrefill
                    )
            }
        })
}

/// Returns `true` when the asynchronous post-wave causal bids from a chained split wave still
/// support `agreed_packed`: no eligibility fallback, no lane/first-draft under-coverage, no
/// strictly narrower eligible rung covering 100% of every rank's remaining ceiling, and no sharp
/// collapse or surge in fleet marginal token gain (`delta_e`) relative to the settled midpoint
/// baseline.
pub(crate) fn retrospective_bids_support_packed(
    ladder: &DpEpSplitLadder,
    agreed_packed: usize,
    bids: &[DpEpSplitMidpointBid],
    baseline: Option<SplitChainBaseline>,
) -> bool {
    let max_packed = ladder.max_packed_token_capacity();
    if bids.iter().any(|b| !b.eligible) {
        return agreed_packed == max_packed;
    }
    let mut fleet_lanes = 0usize;
    let mut max_rank_lanes = 0usize;
    let mut max_rank_ceiling = 0usize;
    let mut min_packed = 0usize;
    for b in bids {
        if b.submitted_lanes == 0 {
            continue;
        }
        fleet_lanes = fleet_lanes.saturating_add(b.submitted_lanes);
        max_rank_lanes = max_rank_lanes.max(b.submitted_lanes);
        max_rank_ceiling = max_rank_ceiling.max(b.total_ceiling);
        min_packed = min_packed.max(b.first_draft_floor);
    }
    if max_rank_lanes == 0 {
        return true;
    }
    if agreed_packed < max_rank_lanes {
        return false;
    }
    if agreed_packed != max_packed && agreed_packed < min_packed {
        return false;
    }
    let tighter_cover = ladder.verifiers.iter().any(|entry| {
        entry.packed_token_capacity < agreed_packed
            && entry.packed_token_capacity >= max_rank_lanes
            && entry.packed_token_capacity >= min_packed
            && entry.packed_token_capacity >= max_rank_ceiling
    });
    if tighter_cover {
        return false;
    }

    // Compare live fleet-summed marginal token gains (`delta_e`) against the midpoint baseline
    // so sudden confidence collapses or surges trigger immediate midpoint re-election.
    if let (Some(base), Some(live)) = (baseline, SplitChainBaseline::from_bids(bids))
        && base.rung_count == live.rung_count
        && base.packeds[..base.rung_count] == live.packeds[..live.rung_count]
        && let Some(k) = base.packeds[..base.rung_count]
            .iter()
            .position(|&p| p == agreed_packed)
    {
        // If the live first-draft floor dropped below the baseline floor, previously skipped
        // sub-floor rungs may now be eligible and require a fresh midpoint baseline.
        if live.min_packed < base.min_packed
            && base.packeds[..k]
                .iter()
                .any(|&p_u| p_u >= max_rank_lanes && p_u >= min_packed && p_u < base.min_packed)
        {
            return false;
        }
        for u in 0..k {
            let p_u = base.packeds[u];
            if p_u < max_rank_lanes || (p_u != max_packed && p_u < min_packed) {
                continue;
            }
            let idx = dp_ep_split_pair_index(u, k);
            let base_gain = base.delta_e[idx];
            let live_gain = live.delta_e[idx];
            if !base_gain.is_finite() || !live_gain.is_finite() {
                return false;
            }
            if base_gain > 0.1 && live_gain < base_gain * 0.5 {
                return false;
            }
        }
        let surge_floor = (fleet_lanes as f64) * 0.5;
        for v in (k + 1)..base.rung_count {
            let p_v = base.packeds[v];
            if p_v > max_packed {
                continue;
            }
            let idx = dp_ep_split_pair_index(k, v);
            let base_gain = base.delta_e[idx];
            let live_gain = live.delta_e[idx];
            if !base_gain.is_finite() || !live_gain.is_finite() {
                return false;
            }
            if live_gain > (base_gain * 2.0).max(surge_floor) && live_gain > base_gain + 0.5 {
                return false;
            }
        }
    }
    true
}

struct SplitChainInner {
    world_size: usize,
    pre_wave_grammar: Vec<bool>,
    pre_wave_active: Vec<usize>,
    prev_midpoint_meta: Option<((bool, usize, usize, usize), usize)>,
    prev_midpoint_actions: Vec<Option<DpEpSplitVerifyAction>>,
    prev_midpoint_bids: Vec<Option<DpEpSplitMidpointBid>>,
    prev_chained_active: Option<(SplitChainKey, usize)>,
    prev_chained_bids: Vec<Option<DpEpSplitMidpointBid>>,
    resolved_wave_seq: Option<u64>,
    resolved_plan: Option<SplitChainPlan>,
    resolved_masked_ranks: Vec<bool>,
    tracker: SplitChainTracker,
    midpoint_waves: u64,
    chained_waves: u64,
    masked_deferred_waves: u64,
    disagreement_fallbacks: u64,
}

/// Cross-rank coordinator sidecar for zero-midpoint Wide split-speculative stream chaining.
///
/// Relies strictly on the happens-before edge established by `DpEpCoordinator::agree_wave_with_reentry`:
/// every rank publishes its local pre-wave grammar flag, pre-wave active count, and prior-wave
/// feedback before entering `agree_wave_with_reentry`, and every rank calls [`Self::resolve_wave`]
/// with the lockstep `wave_seq` immediately after `agree_wave_with_reentry` returns. The first
/// arriving rank for `wave_seq` integrates all `W` ranks' prior-wave reports and caches the fleet
/// decision; peers read the cached entry without blocking.
pub(crate) struct DpEpSplitChain {
    inner: Mutex<SplitChainInner>,
}

impl DpEpSplitChain {
    pub(crate) fn new(world_size: usize) -> Self {
        Self {
            inner: Mutex::new(SplitChainInner {
                world_size,
                pre_wave_grammar: vec![false; world_size],
                pre_wave_active: vec![0; world_size],
                prev_midpoint_meta: None,
                prev_midpoint_actions: vec![None; world_size],
                prev_midpoint_bids: vec![None; world_size],
                prev_chained_active: None,
                prev_chained_bids: vec![None; world_size],
                resolved_wave_seq: None,
                resolved_plan: None,
                resolved_masked_ranks: vec![false; world_size],
                tracker: SplitChainTracker::default(),
                midpoint_waves: 0,
                chained_waves: 0,
                masked_deferred_waves: 0,
                disagreement_fallbacks: 0,
            }),
        }
    }

    /// Publishes whether `rank` currently has at least one draft-dependent grammar-masked `Decode`
    /// lane (streaming `RequestGrammar` matcher with effective token budget `> 1`) and its active
    /// `Decode` request count before entering the wave barrier.
    pub(crate) fn record_pre_wave(
        &self,
        rank: usize,
        grammar_active: bool,
        active_requests: usize,
    ) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if rank < inner.world_size {
            inner.pre_wave_grammar[rank] = grammar_active;
            inner.pre_wave_active[rank] = active_requests;
        }
    }

    /// Clears settled Wide tracking and resets transient wave-resolution cache fields across
    /// `ReturnToNarrow -> TransitionToWide` transitions so stale Wide stability entries do not
    /// persist across idle Narrow regimes (`wide_wave_seq` itself is monotonic, so clearing
    /// `resolved_*` is hygiene rather than a rewind guard). Lifetime counters (`midpoint_waves`,
    /// `chained_waves`, `masked_deferred_waves`, `disagreement_fallbacks`) remain monotonic.
    pub(crate) fn clear_settled(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.tracker.entries.clear();
        inner.prev_midpoint_meta = None;
        inner.prev_midpoint_actions.fill(None);
        inner.prev_midpoint_bids.fill(None);
        inner.prev_chained_active = None;
        inner.prev_chained_bids.fill(None);
        inner.resolved_wave_seq = None;
        inner.resolved_plan = None;
        inner.resolved_masked_ranks.fill(false);
    }

    /// Publishes `rank`'s agreed phase-2 action and causal bid from a midpoint-synced split wave
    /// before entering the next wave barrier.
    pub(crate) fn record_midpoint_action(
        &self,
        rank: usize,
        ladder_key: (bool, usize, usize, usize),
        agreed_packed: usize,
        action: DpEpSplitVerifyAction,
        bid: DpEpSplitMidpointBid,
    ) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if rank < inner.world_size {
            inner.prev_midpoint_meta = Some((ladder_key, agreed_packed));
            inner.prev_midpoint_actions[rank] = Some(action);
            inner.prev_midpoint_bids[rank] = Some(bid);
        }
    }

    /// Publishes `rank`'s retrospective causal bid computed from the asynchronously
    /// downloaded `proposal_confidence` of a chained split wave.
    pub(crate) fn record_chained_bid(&self, rank: usize, bid: DpEpSplitMidpointBid) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if rank < inner.world_size {
            inner.prev_chained_bids[rank] = Some(bid);
        }
    }

    /// Resolves the fleet's chained phase-2 assignment for `rank` on lockstep Wide wave `wave_seq`
    /// immediately after `agree_wave_with_reentry` returns `decision`.
    pub(crate) fn resolve_wave(
        &self,
        wave_seq: u64,
        rank: usize,
        catalog: &DpEpCatalog,
        decision: &DpEpWaveDecision,
    ) -> Option<SplitChainRankAssignment> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if rank >= inner.world_size {
            return None;
        }
        if inner.resolved_wave_seq == Some(wave_seq) {
            return inner.resolved_plan.as_ref().map(|plan| SplitChainRankAssignment {
                agreed_packed: plan.agreed_packed,
                action: plan.actions[rank],
                masked_midpoint_defer: inner.resolved_masked_ranks[rank],
            });
        }

        // First rank arriving after the wave barrier integrates prior-wave feedback from all W ranks.
        if let Some(((is_narrow, batch, width, drafts), agreed_packed)) =
            inner.prev_midpoint_meta.take()
        {
            let all_present = inner.prev_midpoint_actions.iter().all(Option::is_some)
                && inner.prev_midpoint_bids.iter().all(Option::is_some);
            if all_present {
                let actions: Vec<DpEpSplitVerifyAction> = inner
                    .prev_midpoint_actions
                    .iter_mut()
                    .map(|slot| slot.take().unwrap())
                    .collect();
                let bids: Vec<DpEpSplitMidpointBid> = inner
                    .prev_midpoint_bids
                    .iter_mut()
                    .map(|slot| slot.take().unwrap())
                    .collect();
                let fleet_lanes: usize = bids.iter().map(|b| b.submitted_lanes).sum();
                let load_bucket = spec_load_bucket(fleet_lanes, batch, inner.world_size);
                let prev_key = (is_narrow, batch, width, drafts, load_bucket);
                let baseline = SplitChainBaseline::from_bids(&bids);
                inner.tracker.observe_midpoint(
                    prev_key,
                    SplitChainPlan {
                        agreed_packed,
                        actions,
                    },
                    baseline,
                );
                inner.midpoint_waves += 1;
            } else {
                inner.prev_midpoint_actions.fill(None);
                inner.prev_midpoint_bids.fill(None);
            }
        } else {
            inner.prev_midpoint_actions.fill(None);
            inner.prev_midpoint_bids.fill(None);
        }

        if let Some((prev_key, prev_packed)) = inner.prev_chained_active.take() {
            let all_present = inner.prev_chained_bids.iter().all(Option::is_some);
            if all_present {
                let prev_bids: Vec<DpEpSplitMidpointBid> = inner
                    .prev_chained_bids
                    .iter_mut()
                    .map(|slot| slot.take().unwrap())
                    .collect();
                let baseline = inner.tracker.baseline(prev_key);
                if let Some(prev_ladder) =
                    catalog.split_ladder(prev_key.0, prev_key.1, prev_key.2, prev_key.3)
                    && !retrospective_bids_support_packed(
                        prev_ladder,
                        prev_packed,
                        &prev_bids,
                        baseline,
                    )
                {
                    inner.tracker.mark_disagreement(prev_key);
                    inner.disagreement_fallbacks += 1;
                }
            } else {
                inner.prev_chained_bids.fill(None);
                inner.tracker.mark_disagreement(prev_key);
                inner.disagreement_fallbacks += 1;
            }
        } else {
            inner.prev_chained_bids.fill(None);
        }

        let pre_wave_grammar = inner.pre_wave_grammar.clone();
        let any_grammar = pre_wave_grammar.iter().any(|&active| active);
        let pre_wave_active = inner.pre_wave_active.clone();
        inner.pre_wave_grammar.fill(false);
        inner.pre_wave_active.fill(0);

        let resolved = if let DpEpWaveDecision::SplitSpeculative {
            batch_capacity,
            token_capacity,
            draft_tokens,
            ref active_ranks,
            ..
        } = *decision
            && let Some(ladder) =
                catalog.split_ladder(false, batch_capacity, token_capacity, draft_tokens)
        {
            let fleet_lanes: usize = active_ranks
                .iter()
                .zip(&pre_wave_active)
                .map(|(&active, &lanes)| if active { lanes.min(batch_capacity) } else { 0 })
                .sum();
            let load_bucket = spec_load_bucket(fleet_lanes, batch_capacity, catalog.world_size);
            let key = (false, batch_capacity, token_capacity, draft_tokens, load_bucket);
            let single_candidate = resolve_single_candidate_plan(
                catalog,
                ladder,
                active_ranks,
                batch_capacity,
                &pre_wave_active,
            );
            let predicted = inner
                .tracker
                .predict_chained(key, active_ranks, single_candidate)
                .filter(|plan| {
                    plan_is_chain_safe(
                        catalog,
                        plan,
                        batch_capacity,
                        &pre_wave_active,
                        &pre_wave_grammar,
                    )
                });
            if let Some(ref plan) = predicted {
                inner.prev_chained_active = Some((key, plan.agreed_packed));
                if any_grammar {
                    inner.masked_deferred_waves += 1;
                } else {
                    inner.chained_waves += 1;
                }
            }
            predicted
        } else {
            None
        };

        inner.resolved_masked_ranks = if resolved.is_some() {
            pre_wave_grammar
        } else {
            vec![false; inner.world_size]
        };
        let mine = resolved.as_ref().map(|plan| SplitChainRankAssignment {
            agreed_packed: plan.agreed_packed,
            action: plan.actions[rank],
            masked_midpoint_defer: inner.resolved_masked_ranks[rank],
        });
        inner.resolved_wave_seq = Some(wave_seq);
        inner.resolved_plan = resolved;
        mine
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> (u64, u64, u64) {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (
            inner.midpoint_waves,
            inner.chained_waves,
            inner.disagreement_fallbacks,
        )
    }

    #[cfg(test)]
    pub(crate) fn masked_deferred_waves(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .masked_deferred_waves
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::dp_ep::DpEpVerifyEntry;

    fn verify(graph_index: usize, packed: usize) -> DpEpSplitVerifyAction {
        DpEpSplitVerifyAction::Verify(DpEpVerifyEntry {
            graph_index,
            packed_token_capacity: packed,
            binds_packed_grammar_mask: false,
        })
    }

    fn plan(agreed_packed: usize, graph_index: usize) -> SplitChainPlan {
        SplitChainPlan {
            agreed_packed,
            actions: vec![verify(graph_index, agreed_packed); 4],
        }
    }

    fn bid(
        submitted_lanes: usize,
        total_ceiling: usize,
        first_draft_floor: usize,
        eligible: bool,
        delta_0_1: f64,
    ) -> DpEpSplitMidpointBid {
        let mut delta_e = [0.0; MAX_DP_EP_SPLIT_PAIRS];
        delta_e[dp_ep_split_pair_index(0, 1)] = delta_0_1;
        DpEpSplitMidpointBid {
            eligible,
            batch: 64,
            token_capacity: 8,
            draft_tokens: 7,
            max_packed: 305,
            submitted_lanes,
            total_ceiling,
            first_draft_floor,
            rung_count: 2,
            packeds: {
                let mut arr = [0; MAX_DP_EP_SPLIT_RUNGS];
                arr[0] = 182;
                arr[1] = 305;
                arr
            },
            expected_at: [0.0; MAX_DP_EP_SPLIT_RUNGS],
            delta_e,
        }
    }

    #[test]
    fn tracker_chains_single_candidate_immediately_and_multi_rung_after_warmup() {
        let mut tracker = SplitChainTracker::default();
        let key = (false, 64, 8, 7, 4);
        let active = [true; 4];
        let p182 = plan(182, 10);
        let p305 = plan(305, 11);

        // Single-candidate ladder chains on wave 1 without warmup.
        assert_eq!(
            tracker.predict_chained(key, &active, Some(p182.clone())),
            Some(p182.clone())
        );

        // 2-sample active probing across different rungs never triggers chaining prematurely.
        tracker.observe_midpoint(key, p305.clone(), None);
        assert_eq!(tracker.predict_chained(key, &active, None), None);
        tracker.observe_midpoint(key, p305.clone(), None);
        assert_eq!(tracker.predict_chained(key, &active, None), None);
        tracker.observe_midpoint(key, p182.clone(), None);
        assert_eq!(tracker.predict_chained(key, &active, None), None);
        tracker.observe_midpoint(key, p182.clone(), None);
        assert_eq!(tracker.predict_chained(key, &active, None), None);

        // Third consecutive identical midpoint wave satisfies SPLIT_CHAIN_WARMUP_STREAK.
        tracker.observe_midpoint(key, p182.clone(), None);
        for wave in 0..SPLIT_CHAIN_AUDIT_INTERVAL {
            assert_eq!(
                tracker.predict_chained(key, &active, None),
                Some(p182.clone()),
                "expected chained wave {wave}"
            );
        }
        assert_eq!(
            tracker.predict_chained(key, &active, None),
            None,
            "expected periodic midpoint audit wave"
        );

        // Confirming the same rung on the audit wave immediately resumes chaining.
        tracker.observe_midpoint(key, p182.clone(), None);
        assert_eq!(tracker.predict_chained(key, &active, None), Some(p182.clone()));

        // Active-rank topology change immediately falls back to midpoint.
        assert_eq!(
            tracker.predict_chained(key, &[true, true, true, false], None),
            None
        );

        // Live-confidence disagreement resets streak and forces midpoint re-stabilization.
        tracker.mark_disagreement(key);
        assert_eq!(tracker.predict_chained(key, &active, None), None);
        for _ in 1..SPLIT_CHAIN_WARMUP_STREAK {
            tracker.observe_midpoint(key, p305.clone(), None);
            assert_eq!(tracker.predict_chained(key, &active, None), None);
        }
        tracker.observe_midpoint(key, p305.clone(), None);
        assert_eq!(tracker.predict_chained(key, &active, None), Some(p305));
    }

    #[test]
    fn retrospective_bid_check_catches_floor_ceiling_collapse_and_surge() {
        let ladder = DpEpSplitLadder {
            is_narrow: false,
            batch_capacity: 64,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: 1,
            verifiers: vec![
                DpEpVerifyEntry {
                    graph_index: 10,
                    packed_token_capacity: 182,
                    binds_packed_grammar_mask: false,
                },
                DpEpVerifyEntry {
                    graph_index: 11,
                    packed_token_capacity: 305,
                    binds_packed_grammar_mask: false,
                },
            ],
        };

        // Steady high-gain baseline on 305: steady chained wave supported, collapse triggers fallback.
        let high = vec![bid(64, 512, 128, true, 60.0); 4];
        let high_base = SplitChainBaseline::from_bids(&high);
        assert!(retrospective_bids_support_packed(&ladder, 305, &high, high_base));
        let collapsed = vec![bid(64, 512, 128, true, 5.0); 4];
        assert!(!retrospective_bids_support_packed(
            &ladder,
            305,
            &collapsed,
            high_base
        ));

        // Steady low-gain baseline on 182: steady chained wave supported, surge triggers fallback.
        let low = vec![bid(64, 512, 128, true, 4.0); 4];
        let low_base = SplitChainBaseline::from_bids(&low);
        assert!(retrospective_bids_support_packed(&ladder, 182, &low, low_base));
        assert!(!retrospective_bids_support_packed(&ladder, 182, &high, low_base));

        // First-draft floor rises above 182 -> 182 no longer supported; 305 supported.
        let floor_rise = vec![bid(64, 290, 200, true, 4.0); 4];
        assert!(!retrospective_bids_support_packed(&ladder, 182, &floor_rise, low_base));
        assert!(retrospective_bids_support_packed(&ladder, 305, &floor_rise, high_base));

        // Every rank's remaining ceiling drops <= 182 -> 305 strictly overshoots (even without baseline).
        let ceiling_drop = vec![bid(64, 160, 120, true, 0.0); 4];
        assert!(!retrospective_bids_support_packed(&ladder, 305, &ceiling_drop, None));
        assert!(retrospective_bids_support_packed(&ladder, 182, &ceiling_drop, low_base));

        // Ineligible bid forces widest rung and returns None from SplitChainBaseline::from_bids
        // even when submitted_lanes == 0 on the ineligible rank.
        let mut ineligible = low.clone();
        ineligible[2].eligible = false;
        assert!(!retrospective_bids_support_packed(&ladder, 182, &ineligible, low_base));
        assert!(retrospective_bids_support_packed(&ladder, 305, &ineligible, high_base));
        ineligible[2].submitted_lanes = 0;
        assert!(SplitChainBaseline::from_bids(&ineligible).is_none());

        // Floor drop below baseline min_packed unlocks previously sub-floor rung (e.g., 182 when
        // baseline settled at floor 200 with zeroed delta_e[0, 1]) and forces midpoint audit.
        let high_floor = vec![bid(64, 512, 200, true, 0.0); 4];
        let high_floor_base = SplitChainBaseline::from_bids(&high_floor);
        assert_eq!(high_floor_base.unwrap().min_packed, 200);
        let dropped_floor = vec![bid(64, 512, 128, true, 0.0); 4];
        assert!(
            !retrospective_bids_support_packed(&ladder, 305, &dropped_floor, high_floor_base),
            "live floor drop unlocking narrower rung 182 must trigger midpoint re-audit"
        );

        // Non-finite delta_e must fail closed to midpoint re-audit.
        let mut nan_bids = high.clone();
        nan_bids[0].delta_e[dp_ep_split_pair_index(0, 1)] = f64::NAN;
        assert!(!retrospective_bids_support_packed(&ladder, 305, &nan_bids, high_base));
    }

    #[test]
    fn resolve_single_candidate_plan_prunes_narrow_rungs_below_active_lanes() {
        use crate::execution::dp_ep::DpEpGraphInfo;
        let make_info = |index: usize, packed: usize| DpEpGraphInfo {
            index,
            kind: GraphKind::Speculative,
            role: Some(SpeculativeRole::SplitVerify),
            binds_packed_grammar_mask: false,
            collective_class: CollectiveClass::FullMainOnly,
            batch_capacity: 256,
            token_capacity: 8,
            packed_token_capacity: packed,
            prefill_capacity: 0,
            confidence_width: 0,
            draft_tokens: 7,
            effective_tokens: packed,
            single_strip: true,
            packed_prefill: false,
            is_narrow: false,
        };
        let ladder = DpEpSplitLadder {
            is_narrow: false,
            batch_capacity: 256,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: 0,
            verifiers: vec![
                DpEpVerifyEntry {
                    graph_index: 0,
                    packed_token_capacity: 128,
                    binds_packed_grammar_mask: false,
                },
                DpEpVerifyEntry {
                    graph_index: 1,
                    packed_token_capacity: 256,
                    binds_packed_grammar_mask: false,
                },
            ],
        };
        let catalog = DpEpCatalog {
            world_size: 4,
            ep_hetero_recv_tokens: 0,
            ep_max_local_tokens: 0,
            effective_ep_max_local_tokens: 0,
            dp_ep_narrow_max_fleet_concurrency: 0,
            graphs: vec![make_info(0, 128), make_info(1, 256)],
            wide_indices: vec![0, 1],
            narrow_indices: Vec::new(),
            split_ladders: vec![ladder.clone()],
            zero_live_full_main: None,
            zero_live_encoder: None,
            has_standalone_packed_prefill: false,
            single_full_main_prefill_indices: Vec::new(),
            single_encoder_prefill_indices: Vec::new(),
            packed_full_main_prefill_indices: Vec::new(),
            packed_encoder_prefill_indices: Vec::new(),
            packed_prefill_indices: Vec::new(),
            packed_terminal_prefill_indices: Vec::new(),
            decode_indices: Vec::new(),
            speculative_indices: vec![0, 1],
            width_one_speculative_indices: Vec::new(),
        };
        let active = [true; 4];
        // When max_active_lanes <= 128, both rungs cover -> not single-candidate.
        assert!(
            resolve_single_candidate_plan(&catalog, &ladder, &active, 256, &[100, 120, 110, 90])
                .is_none()
        );
        // When any active rank exceeds 128 lanes, only P=256 covers -> immediate single-candidate chain.
        let plan =
            resolve_single_candidate_plan(&catalog, &ladder, &active, 256, &[100, 200, 110, 90])
                .expect("only P=256 covers 200 active lanes");
        assert_eq!(plan.agreed_packed, 256);
        assert!(
            plan.actions
                .iter()
                .all(|a| matches!(a, DpEpSplitVerifyAction::Verify(e) if e.packed_token_capacity == 256))
        );
    }

    #[test]
    fn resolve_wave_defers_masked_ranks_while_peers_stream_chain_and_recovers_on_shift() {
        use crate::execution::dp_ep::DpEpGraphInfo;
        let make_info = |index: usize, packed: usize| DpEpGraphInfo {
            index,
            kind: GraphKind::Speculative,
            role: Some(SpeculativeRole::SplitVerify),
            binds_packed_grammar_mask: true,
            collective_class: CollectiveClass::FullMainOnly,
            batch_capacity: 64,
            token_capacity: 8,
            packed_token_capacity: packed,
            prefill_capacity: 0,
            confidence_width: 0,
            draft_tokens: 7,
            effective_tokens: packed,
            single_strip: true,
            packed_prefill: false,
            is_narrow: false,
        };
        let ladder = DpEpSplitLadder {
            is_narrow: false,
            batch_capacity: 64,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: 0,
            verifiers: vec![
                DpEpVerifyEntry {
                    graph_index: 1,
                    packed_token_capacity: 182,
                    binds_packed_grammar_mask: true,
                },
                DpEpVerifyEntry {
                    graph_index: 2,
                    packed_token_capacity: 305,
                    binds_packed_grammar_mask: true,
                },
            ],
        };
        let catalog = DpEpCatalog {
            world_size: 4,
            ep_hetero_recv_tokens: 0,
            ep_max_local_tokens: 0,
            effective_ep_max_local_tokens: 0,
            dp_ep_narrow_max_fleet_concurrency: 0,
            graphs: vec![make_info(0, 0), make_info(1, 182), make_info(2, 305)],
            wide_indices: vec![0, 1, 2],
            narrow_indices: Vec::new(),
            split_ladders: vec![ladder.clone()],
            zero_live_full_main: None,
            zero_live_encoder: None,
            has_standalone_packed_prefill: false,
            single_full_main_prefill_indices: Vec::new(),
            single_encoder_prefill_indices: Vec::new(),
            packed_full_main_prefill_indices: Vec::new(),
            packed_encoder_prefill_indices: Vec::new(),
            packed_prefill_indices: Vec::new(),
            packed_terminal_prefill_indices: Vec::new(),
            decode_indices: Vec::new(),
            speculative_indices: vec![1, 2],
            width_one_speculative_indices: Vec::new(),
        };
        let decision = DpEpWaveDecision::SplitSpeculative {
            batch_capacity: 64,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: 0,
            active_ranks: vec![true; 4],
        };
        let chain = DpEpSplitChain::new(4);
        let high_bid = bid(64, 512, 128, true, 12.0);
        let action305 = DpEpSplitVerifyAction::Verify(ladder.verifiers[1]);

        // Warm up 3 identical midpoint waves (even while rank 0 is grammar-masked).
        for wave in 1..=3u64 {
            for r in 0..4 {
                chain.record_pre_wave(r, r == 0, 64);
            }
            for r in 0..4 {
                assert!(chain.resolve_wave(wave, r, &catalog, &decision).is_none());
            }
            for r in 0..4 {
                chain.record_midpoint_action(r, (false, 64, 8, 7), 305, action305, high_bid.clone());
            }
        }

        // Wave 4 (mixed: rank 0 masked, ranks 1..3 unmasked): settles! Rank 0 gets
        // `masked_midpoint_defer = true` while ranks 1..3 get `masked_midpoint_defer = false`
        // so unmasked peers continue full zero-midpoint stream chaining.
        for r in 0..4 {
            chain.record_pre_wave(r, r == 0, 64);
        }
        for r in 0..4 {
            let assigned = chain
                .resolve_wave(4, r, &catalog, &decision)
                .expect("settled mixed masked wave should resolve without midpoint barrier");
            assert_eq!(assigned.agreed_packed, 305);
            assert_eq!(assigned.masked_midpoint_defer, r == 0);
        }
        assert_eq!(chain.masked_deferred_waves(), 1);
        assert_eq!(chain.stats().1, 0);

        // Publish a sharp confidence-collapse retrospective bid from wave 4.
        let low_bid = bid(64, 512, 128, true, 0.5);
        for r in 0..4 {
            chain.record_chained_bid(r, low_bid.clone());
        }
        // Wave 5 must immediately fall back to midpoint re-election (1-wave recovery).
        for r in 0..4 {
            chain.record_pre_wave(r, r == 0, 64);
        }
        for r in 0..4 {
            assert!(chain.resolve_wave(5, r, &catalog, &decision).is_none());
        }
        assert_eq!(chain.stats().2, 1);
    }

    #[test]
    fn resolve_wave_refuses_masked_chaining_without_grammar_binding_and_clear_settled_resets_cache() {
        use crate::execution::dp_ep::DpEpGraphInfo;
        let make_info = |index: usize, packed: usize, binds_mask: bool| DpEpGraphInfo {
            index,
            kind: GraphKind::Speculative,
            role: Some(if packed == 0 {
                SpeculativeRole::SplitProposal
            } else {
                SpeculativeRole::SplitVerify
            }),
            binds_packed_grammar_mask: binds_mask,
            collective_class: CollectiveClass::FullMainOnly,
            batch_capacity: 64,
            token_capacity: 8,
            packed_token_capacity: packed,
            prefill_capacity: 0,
            confidence_width: 0,
            draft_tokens: 7,
            effective_tokens: packed,
            single_strip: true,
            packed_prefill: false,
            is_narrow: false,
        };
        let make_catalog = |binds_mask: bool| {
            let ladder = DpEpSplitLadder {
                is_narrow: false,
                batch_capacity: 64,
                token_capacity: 8,
                draft_tokens: 7,
                proposal_graph: 0,
                verifiers: vec![DpEpVerifyEntry {
                    graph_index: 1,
                    packed_token_capacity: 182,
                    binds_packed_grammar_mask: binds_mask,
                }],
            };
            DpEpCatalog {
                world_size: 4,
                ep_hetero_recv_tokens: 0,
                ep_max_local_tokens: 0,
                effective_ep_max_local_tokens: 0,
                dp_ep_narrow_max_fleet_concurrency: 0,
                graphs: vec![
                    make_info(0, 0, false),
                    make_info(1, 182, binds_mask),
                ],
                wide_indices: vec![0, 1],
                narrow_indices: Vec::new(),
                split_ladders: vec![ladder],
                zero_live_full_main: None,
                zero_live_encoder: None,
                has_standalone_packed_prefill: false,
                single_full_main_prefill_indices: Vec::new(),
                single_encoder_prefill_indices: Vec::new(),
                packed_full_main_prefill_indices: Vec::new(),
                packed_encoder_prefill_indices: Vec::new(),
                packed_prefill_indices: Vec::new(),
                packed_terminal_prefill_indices: Vec::new(),
                decode_indices: Vec::new(),
                speculative_indices: vec![1],
                width_one_speculative_indices: Vec::new(),
            }
        };
        let decision = DpEpWaveDecision::SplitSpeculative {
            batch_capacity: 64,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: 0,
            active_ranks: vec![true; 4],
        };

        // 1. Verifier without `binds_packed_grammar_mask` chains when unmasked, but
        //    refuses chaining/deferral (`None`) when any active rank has a draft-dependent mask.
        let unmasked_only_catalog = make_catalog(false);
        let chain = DpEpSplitChain::new(4);
        for r in 0..4 {
            chain.record_pre_wave(r, r == 0, 64);
        }
        for r in 0..4 {
            assert!(
                chain.resolve_wave(1, r, &unmasked_only_catalog, &decision).is_none(),
                "masked rank must not chain into a verifier that does not bind packed_grammar_mask"
            );
        }
        assert_eq!(chain.masked_deferred_waves(), 0);
        for r in 0..4 {
            chain.record_pre_wave(r, false, 64);
        }
        for r in 0..4 {
            let assigned = chain
                .resolve_wave(2, r, &unmasked_only_catalog, &decision)
                .expect("unmasked wave may still chain on a non-binding verifier");
            assert!(!assigned.masked_midpoint_defer);
        }
        assert_eq!(chain.stats().1, 1);

        // 2. Verifier binding `packed_grammar_mask` resolves masked deferral, and `clear_settled()`
        //    clears `resolved_wave_seq`, `resolved_plan`, and `resolved_masked_ranks` so reusing a
        //    wave sequence after a regime transition never serves stale cached state.
        let masked_catalog = make_catalog(true);
        let chain2 = DpEpSplitChain::new(4);
        for r in 0..4 {
            chain2.record_pre_wave(r, r == 1, 64);
        }
        let wave1 = chain2
            .resolve_wave(1, 1, &masked_catalog, &decision)
            .expect("binding single-candidate verifier defers masked midpoint");
        assert!(wave1.masked_midpoint_defer);
        assert_eq!(chain2.masked_deferred_waves(), 1);

        chain2.clear_settled();
        {
            let inner = chain2.inner.lock().unwrap();
            assert_eq!(inner.resolved_wave_seq, None);
            assert!(inner.resolved_plan.is_none());
            assert!(inner.resolved_masked_ranks.iter().all(|&m| !m));
            // Lifetime counter stays monotonic across transitions.
            assert_eq!(inner.masked_deferred_waves, 1);
        }
        for r in 0..4 {
            chain2.record_pre_wave(r, false, 64);
        }
        let reused_seq = chain2
            .resolve_wave(1, 1, &masked_catalog, &decision)
            .expect("re-resolving wave_seq=1 after clear_settled computes fresh state");
        assert!(
            !reused_seq.masked_midpoint_defer,
            "stale resolved_masked_ranks must not leak after clear_settled()"
        );
    }
}
