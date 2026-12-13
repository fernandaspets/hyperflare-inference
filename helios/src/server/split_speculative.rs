/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Two-phase split speculative execution (`SplitProposal` -> midpoint -> `SplitVerify`)
//! and per-position packed grammar mask construction.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use rayon::prelude::*;

use crate::{
    Result,
    execution::{
        ExecutionManifest, ExecutionTiming, PackedGrammarLayout, SpeculativeRole,
        dp_ep::{
            DpEpSplitMidpointBid, MAX_DP_EP_SPLIT_PAIRS, MAX_DP_EP_SPLIT_RUNGS,
            SPLIT_COST_PROBE_SAMPLES, dp_ep_split_pair_index,
        },
    },
    model::{Admission, PackedGrammarRow},
    scheduler::ScheduledStep,
};

/// Minimum cumulative prefix survival probability considered useful when cold-selecting
/// a phase-2 split verifier budget before all ladder timings have been measured.
const COLD_USEFUL_SURVIVAL_THRESHOLD: f32 = 0.25;

/// Maximum per-rank lane count served by the branchless stack-allocated power-of-two
/// `u128` winner tree (`LEAVES = 8..=512`, covering C1..C2048 DP4-EP4 waves without
/// heap allocations). Waves above 512 lanes fall back to the general binary heap.
const WINNER_TREE_MAX_LANES: usize = 512;
/// Inline draft depth stack capacity covering common draft horizons (`D = 5` Export 2+
/// and `D = 7` standard) without heap spill.
const INLINE_CAUSAL_DEPTHS: usize = 7;
/// Power-of-two padded inline depth stride (`8`) so `d & 7` avoids bounds checks in
/// the inner winner-tree loop.
const INLINE_CAUSAL_DEPTHS_PADDED: usize = 8;
/// Maximum draft depth tracked for online per-depth confidence calibration.
pub(crate) const MAX_CALIBRATION_DRAFTS: usize = 16;
const POP_CAL_DECAY: f64 = 255.0 / 256.0;
const SLOT_CAL_DECAY: f64 = 31.0 / 32.0;
const LOCAL_RATE_DECAY: f64 = 63.0 / 64.0;
const TIME_WINDOW_CAP: f64 = 64.0;
const CAL_FACTOR_MIN: f64 = 0.10;
/// Upper bound on cumulative per-depth survival calibration (`actual / predicted`).
/// Must allow correcting deep-draft (`d = 3..6`) independent confidence products on
/// deterministic agent tool-call/code tokens where actual survival exceeds `1.5x` raw
/// `prod(conf_i)`; every calibrated probability stays monotonically clamped in `[0.0, 1.0]`.
const CAL_FACTOR_MAX: f64 = 4.00;
/// Prior weight anchoring a cold slot's depth estimate 100% to `pop_factor` (with
/// `SlotCalibration::depths` initialized to `DecayedRatio::ZERO` instead of `(1.0, 1.0)`).
const SLOT_PRIOR_WEIGHT: f64 = 3.0;
const CONF_PRIOR_INIT: f64 = 0.65;
/// Precomputed `conf_bin(CONF_PRIOR_INIT)` (`0.50 <= 0.65 < 0.68` -> bin `2`).
const CONF_PRIOR_INIT_BIN: u8 = 2;
const CONF_PRIOR_MIN: f64 = 0.05;
const CONF_PRIOR_MAX: f64 = 0.99;
/// Number of tail-concentrated bins (`[0.25, 0.50, 0.68, 0.80, 0.88, 0.94, 0.98]`) for the
/// strictly prior-round-measurable first-order conditional confidence transition table
/// `E[c_d | bin(c_{d-1})]`. Resolves near-deterministic streaks (`0.94..1.00`) separately from
/// moderate-confidence continuations (`0.68..0.88`) across wide multi-step verify-rung gaps.
const COND_CONF_BINS: usize = 8;
/// Bin midpoints used by `smooth_cond_row` to interpolate sparse or empty conditional transition
/// cells during per-round table refresh.
const COND_BIN_CENTERS: [f64; COND_CONF_BINS] = [0.125, 0.375, 0.59, 0.74, 0.84, 0.91, 0.96, 0.99];
/// Prior weight anchoring a cold `(depth, prev_bin)` conditional transition cell toward the
/// unconditional depth mean `conf_prior[depth]`.
const COND_PRIOR_WEIGHT: f64 = 4.0;
/// Steady scheduled exploitation rounds per ladder between strictly causal stalest-rung
/// timing/survival refreshes.
const LOCAL_SPLIT_REFRESH_INTERVAL_STEPS: u64 = 64;
/// Maximum exponential refresh backoff shift (`1 << 3 = 8x`, up to `512` steady rounds
/// for heavily dominated rungs).
const LOCAL_SPLIT_MAX_REFRESH_BACKOFF_SHIFT: u8 = 3;
/// A rung whose steady realized throughput (`tokens / us`) stays below this fraction of the
/// ladder's best calibrated rung rate backs off its periodic refresh interval exponentially.
const LOCAL_SPLIT_DOMINATED_RUNG_RATE_RATIO: f64 = 0.85;

#[inline]
fn conf_bin(conf: f64) -> usize {
    usize::from(conf >= 0.25)
        + usize::from(conf >= 0.50)
        + usize::from(conf >= 0.68)
        + usize::from(conf >= 0.80)
        + usize::from(conf >= 0.88)
        + usize::from(conf >= 0.94)
        + usize::from(conf >= 0.98)
}

/// Shrinks each populated conditional transition bin toward the unconditional depth `prior` and
/// linearly interpolates empty or low-weight bins between their nearest populated neighbors so
/// multi-step rollouts do not collapse to `prior` when stepping across an unvisited bin.
fn smooth_cond_row(bins: &[DecayedMean; COND_CONF_BINS], prior: f64) -> [f64; COND_CONF_BINS] {
    let mut shrunk = [None; COND_CONF_BINS];
    for (b, cell) in bins.iter().enumerate() {
        if cell.weight > 1e-6 {
            shrunk[b] = Some(
                ((cell.sum + COND_PRIOR_WEIGHT * prior) / (cell.weight + COND_PRIOR_WEIGHT))
                    .clamp(CONF_PRIOR_MIN, CONF_PRIOR_MAX),
            );
        }
    }
    let mut vals = [prior; COND_CONF_BINS];
    for b in 0..COND_CONF_BINS {
        let left = (0..b).rev().find(|&j| shrunk[j].is_some());
        let right = ((b + 1)..COND_CONF_BINS).find(|&j| shrunk[j].is_some());
        let neighbor = match (left, right) {
            (Some(lo), Some(hi)) => {
                let y0 = shrunk[lo].expect("checked is_some");
                let y1 = shrunk[hi].expect("checked is_some");
                let t = (COND_BIN_CENTERS[b] - COND_BIN_CENTERS[lo])
                    / (COND_BIN_CENTERS[hi] - COND_BIN_CENTERS[lo]);
                y0 + t * (y1 - y0)
            }
            (Some(lo), None) => shrunk[lo].expect("checked is_some"),
            (None, Some(hi)) => shrunk[hi].expect("checked is_some"),
            (None, None) => prior,
        };
        let c = match shrunk[b] {
            Some(own) => {
                let w = bins[b].weight;
                let blend = w / (w + 1.0);
                blend * own + (1.0 - blend) * neighbor
            }
            None => neighbor,
        };
        vals[b] = c.clamp(CONF_PRIOR_MIN, CONF_PRIOR_MAX);
    }
    vals
}

/// One active lane's midpoint input after Phase 1 (`SplitProposal`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct SplitLaneInput<'a> {
    pub slot: usize,
    pub generation: i64,
    pub ceiling: usize,
    pub confidence: &'a [f32],
}

/// One committed lane's outcome after Phase 2 (`SplitVerify`), used to update online
/// confidence calibration strictly on verified depths (`0..offered`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct SplitLaneOutcome<'a> {
    pub slot: usize,
    pub generation: i64,
    pub offered: usize,
    pub accepted: usize,
    pub confidence: &'a [f32],
    pub survival: Option<&'a [f32]>,
}

#[derive(Clone, Copy, Debug)]
struct DecayedRatio {
    actual: f64,
    predicted: f64,
    weight: f64,
}

impl Default for DecayedRatio {
    fn default() -> Self {
        Self {
            actual: 1.0,
            predicted: 1.0,
            weight: 0.0,
        }
    }
}

impl DecayedRatio {
    const ZERO: Self = Self {
        actual: 0.0,
        predicted: 0.0,
        weight: 0.0,
    };

    fn observe(&mut self, actual: f64, predicted: f64, decay: f64) {
        self.actual = self.actual * decay + actual;
        self.predicted = self.predicted * decay + predicted;
        self.weight = self.weight * decay + 1.0;
    }

    fn factor(self) -> f64 {
        if self.predicted > 1e-6 {
            (self.actual / self.predicted).clamp(CAL_FACTOR_MIN, CAL_FACTOR_MAX)
        } else {
            1.0
        }
    }
}

#[derive(Clone, Debug)]
struct SlotCalibration {
    generation: i64,
    depths: Vec<DecayedRatio>,
    /// Precomputed blended calibration factors for depths `0..INLINE_CAUSAL_DEPTHS`,
    /// refreshed at the end of `observe_round` (off the midpoint critical path) so
    /// `causal_rung_matrix_winner` reads factors with zero per-round divisions.
    factors_inline: [f64; INLINE_CAUSAL_DEPTHS_PADDED],
}

#[derive(Clone, Copy, Debug, Default)]
struct RunningTime {
    mean_us: f64,
    weight: f64,
    samples: usize,
}

impl RunningTime {
    fn observe(&mut self, micros: u64) {
        let sample = micros.max(1) as f64;
        self.samples = self.samples.saturating_add(1);
        self.weight = (self.weight + 1.0).min(TIME_WINDOW_CAP);
        self.mean_us += (sample - self.mean_us) / self.weight;
    }
}

#[derive(Clone, Copy, Debug)]
struct LocalRateEstimate {
    tokens: f64,
    micros: f64,
}

impl LocalRateEstimate {
    fn observe(&mut self, emitted: usize, total_us: u64) {
        self.tokens = self.tokens * LOCAL_RATE_DECAY + emitted as f64;
        self.micros = self.micros * LOCAL_RATE_DECAY + total_us.max(1) as f64;
    }

    fn rate(self) -> f64 {
        if self.micros > 1.0 {
            (self.tokens / self.micros).max(1e-6)
        } else {
            0.0005
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct DecayedMean {
    sum: f64,
    weight: f64,
}

impl Default for DecayedMean {
    fn default() -> Self {
        Self {
            sum: CONF_PRIOR_INIT,
            weight: 1.0,
        }
    }
}

impl DecayedMean {
    const EMPTY: Self = Self {
        sum: 0.0,
        weight: 0.0,
    };

    fn observe(&mut self, value: f64, decay: f64) {
        self.sum = self.sum * decay + value;
        self.weight = self.weight * decay + 1.0;
    }

    fn mean(self) -> f64 {
        if self.weight > 1e-6 {
            (self.sum / self.weight).clamp(CONF_PRIOR_MIN, CONF_PRIOR_MAX)
        } else {
            CONF_PRIOR_INIT
        }
    }
}

#[inline]
fn sanitized_conf(raw: f32) -> f64 {
    let v = f64::from(raw);
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn ordered_f64_bits(value: f64) -> i64 {
    let value = if value == 0.0 { 0.0 } else { value };
    let bits = value.to_bits() as i64;
    if bits < 0 {
        bits ^ 0x7fff_ffff_ffff_ffff
    } else {
        bits
    }
}

/// Maps any finite `f64` to an unsigned bit-order key matching `ordered_f64_bits`.
/// For every `value >= 0.0`, the top bit is set (`>= 0x8000_0000_0000_0000`), so
/// every active packed winner-tree key is strictly non-zero (`0u128` is the empty sentinel).
#[inline(always)]
fn ordered_f64_key(value: f64) -> u64 {
    let value = if value == 0.0 { 0.0 } else { value };
    let bits = value.to_bits();
    if (bits as i64) < 0 {
        !bits
    } else {
        bits ^ (1u64 << 63)
    }
}

#[inline(always)]
fn f64_from_ordered_key(key: u64) -> f64 {
    let bits = if (key & (1u64 << 63)) != 0 {
        key ^ (1u64 << 63)
    } else {
        !key
    };
    f64::from_bits(bits)
}

/// Packs `(prob DESC, slot ASC, lane ASC)` into one 16-byte `u128` winner-tree key.
/// Matches `FrontierEntry::beats` (`prob DESC, slot ASC`) bit-for-bit on every wave
/// with unique active slots, and breaks ties deterministically by `lane ASC`.
#[inline(always)]
fn compact_pack(prob: f64, slot: u32, lane: u16) -> u128 {
    let tie_key = (u64::from(slot) << 16) | u64::from(lane);
    ((ordered_f64_key(prob) as u128) << 64) | u128::from(!tie_key)
}

/// Branchless calibrated survival clamp `prev_cal.min((prob * factor).clamp(0.0, 1.0))`.
/// Because `0.0 <= prev_cal <= 1.0` and `prob * factor >= 0.0` (both finite), the
/// upper clamp to `1.0` and lower clamp to `0.0` are algebraically redundant.
#[inline(always)]
fn fast_min_cal(prev_cal: f64, raw: f64) -> f64 {
    debug_assert!(prev_cal.is_finite() && (0.0..=1.0).contains(&prev_cal));
    debug_assert!(raw.is_finite() && raw >= 0.0);
    prev_cal.min(raw)
}

/// Builds a 1-indexed power-of-two winner tree (`leaves` at `LEAVES..TREE_LEN`,
/// overall maximum at `tree[1]`) and returns the root winner.
#[inline(always)]
fn winner_tree_build<const LEAVES: usize, const TREE_LEN: usize>(
    tree: &mut [u128; TREE_LEN],
) -> u128 {
    debug_assert!(LEAVES.is_power_of_two() && TREE_LEN == LEAVES * 2);
    for p in (1..LEAVES).rev() {
        let l = tree[p << 1];
        let r = tree[(p << 1) | 1];
        tree[p] = std::hint::select_unpredictable(l > r, l, r);
    }
    tree[1]
}

/// Updates leaf `lane` (`0..LEAVES`) of a power-of-two winner tree, propagates the
/// new maximum up to `tree[1]`, and returns the new root directly in registers.
#[inline(always)]
fn winner_tree_update<const LEAVES: usize, const TREE_LEN: usize>(
    tree: &mut [u128; TREE_LEN],
    lane: usize,
    mut cur: u128,
) -> u128 {
    debug_assert!(LEAVES.is_power_of_two() && TREE_LEN == LEAVES * 2);
    let mut p = LEAVES + (lane & (LEAVES - 1));
    tree[p] = cur;
    let mut lvl = LEAVES;
    while lvl > 1 {
        let sib = tree[p ^ 1];
        cur = std::hint::select_unpredictable(sib > cur, sib, cur);
        p >>= 1;
        tree[p] = cur;
        lvl >>= 1;
    }
    cur
}

/// Collects up to `MAX_DP_EP_SPLIT_RUNGS` eligible verifier entries into a fixed-size
/// stack array with zero heap allocation, falling back to `verifiers[0]` when none
/// match `min_packed..=max_budget`.
#[inline]
fn collect_candidate_verifiers<'a>(
    verifiers: &'a [SplitVerifyEntry],
    min_packed: usize,
    max_budget: usize,
) -> ([&'a SplitVerifyEntry; MAX_DP_EP_SPLIT_RUNGS], usize) {
    collect_candidate_verifiers_with_grammar(verifiers, min_packed, max_budget, false)
}

#[inline]
fn collect_candidate_verifiers_with_grammar<'a>(
    verifiers: &'a [SplitVerifyEntry],
    min_packed: usize,
    max_budget: usize,
    require_packed_grammar_mask: bool,
) -> ([&'a SplitVerifyEntry; MAX_DP_EP_SPLIT_RUNGS], usize) {
    debug_assert!(!verifiers.is_empty());
    let mut out = [&verifiers[0]; MAX_DP_EP_SPLIT_RUNGS];
    let mut len = 0usize;
    if require_packed_grammar_mask {
        for entry in verifiers {
            if entry.binds_packed_grammar_mask
                && entry.packed_token_capacity >= min_packed
                && entry.packed_token_capacity <= max_budget
            {
                out[len] = entry;
                len += 1;
                if len == MAX_DP_EP_SPLIT_RUNGS {
                    break;
                }
            }
        }
        if len > 0 {
            return (out, len);
        }
    }
    for entry in verifiers {
        if entry.packed_token_capacity >= min_packed && entry.packed_token_capacity <= max_budget {
            out[len] = entry;
            len += 1;
            if len == MAX_DP_EP_SPLIT_RUNGS {
                break;
            }
        }
    }
    if len == 0 && min_packed > 0 {
        for entry in verifiers {
            if entry.packed_token_capacity <= max_budget {
                out[len] = entry;
                len += 1;
                if len == MAX_DP_EP_SPLIT_RUNGS {
                    break;
                }
            }
        }
    }
    if len == 0 {
        len = 1;
    }
    (out, len)
}

#[derive(Clone, Copy, Debug)]
struct FrontierEntry {
    bits: i64,
    len: usize,
    slot: usize,
    lane: usize,
    prob: f64,
    step_conf: f64,
}

impl FrontierEntry {
    const ZERO: Self = Self {
        bits: i64::MIN,
        len: 0,
        slot: usize::MAX,
        lane: 0,
        prob: 0.0,
        step_conf: 0.0,
    };

    #[inline]
    fn beats(self, other: Self) -> bool {
        self.bits > other.bits || (self.bits == other.bits && self.slot < other.slot)
    }
}

#[inline]
fn heap_sift_down(heap: &mut [FrontierEntry], len: usize, mut idx: usize) {
    loop {
        let left = idx * 2 + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let best = if right < len && heap[right].beats(heap[left]) {
            right
        } else {
            left
        };
        if heap[best].beats(heap[idx]) {
            heap.swap(idx, best);
            idx = best;
        } else {
            break;
        }
    }
}

#[inline]
fn heap_build(heap: &mut [FrontierEntry], len: usize) {
    if len <= 1 {
        return;
    }
    for i in (0..len / 2).rev() {
        heap_sift_down(heap, len, i);
    }
}

/// Consecutive identical causal `HeteroSplit` midpoint elections required before Phase-2
/// staging (`retarget + commit + pack`) moves into Phase-1 GPU shadow.
const HETERO_PRESTAGE_WARMUP_STREAK: u8 = 3;
/// Maximum consecutive shadow-prestaged multi-rung `HeteroSplit` waves before forcing one
/// midpoint election refresh tick.
const HETERO_PRESTAGE_AUDIT_INTERVAL: u8 = 15;
/// Coarse bucket width (10 ms) for sibling prefill duration floors so small timing jitter does
/// not thrash settled `HeteroSplit` pre-staging keys while genuinely different prefill regimes
/// (e.g., short 50 ms suffix vs 700 ms cold chunk) stay cleanly separated.
const HETERO_PREFILL_FLOOR_BUCKET_NS: u64 = 10_000_000;
/// Hard upper bound on distinct settled `HeteroSplit` pre-staging buckets retained per rank so
/// long-lived Wide servers never accumulate unbounded state across prefill-floor regimes.
const MAX_HETERO_PRESTAGE_ENTRIES: usize = 256;

type HeteroPrestageKey = (usize, usize, usize, usize, u64, bool);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct HeteroPrestageEntry {
    packed: usize,
    streak: u8,
    prestaged_since_audit: u8,
    pending_disagreement: bool,
}

/// Online per-rank causal confidence calibration and filtration-measurable Dinkelbach
/// verifier selector for two-phase split speculative execution.
#[derive(Clone, Debug)]
pub(crate) struct SplitDepthController {
    population: Vec<DecayedRatio>,
    conf_prior: Vec<DecayedMean>,
    /// Historical per-depth conditional mean raw confidence `E[c_d | bin(c_{d-1})]` learned
    /// strictly from completed prior rounds so causal multi-token rung-gap lookahead
    /// conditions on each lane's already-admitted frontier confidence without inspecting
    /// un-admitted drafts.
    cond_conf: Vec<[DecayedMean; COND_CONF_BINS]>,
    cached_pop_factors: [f64; MAX_CALIBRATION_DRAFTS],
    cached_pop_factors_inline: [f64; INLINE_CAUSAL_DEPTHS_PADDED],
    cached_cond_table: [[f64; COND_CONF_BINS]; MAX_CALIBRATION_DRAFTS],
    /// Precomputed `conf_bin(cached_cond_table[d][b])` eliminating per-pop float
    /// bin comparisons inside lookahead frontier rollouts.
    cached_cond_bins: [[u8; COND_CONF_BINS]; MAX_CALIBRATION_DRAFTS],
    slots: Vec<Option<SlotCalibration>>,
    /// Dense indices of currently `Some` entries in `slots`, avoiding full-table `None` scans
    /// during [`Self::refresh_cached_tables`].
    populated_slots: Vec<usize>,
    round_us: BTreeMap<(bool, usize, usize, usize, usize), RunningTime>,
    rates: BTreeMap<(bool, usize, usize, usize), LocalRateEstimate>,
    /// EWMA of active submitted lanes on steady rounds per ladder, used to scale `lambda`
    /// proportionally on partial cohorts sharing a padded verify graph.
    avg_lanes: BTreeMap<(bool, usize, usize, usize), RunningTime>,
    /// Total steady observed rounds per ladder for causal rung refresh age.
    ladder_steps: BTreeMap<(bool, usize, usize, usize), u64>,
    /// Steady scheduled exploitation choices since the last refresh tick per ladder.
    steps_since_refresh: BTreeMap<(bool, usize, usize, usize), u64>,
    /// Most recently issued periodic refresh packed capacity waiting for a steady outcome.
    pending_refresh: BTreeMap<(bool, usize, usize, usize), usize>,
    /// Last steady `ladder_steps` index at which `(ladder, packed)` was observed.
    rung_last_step: BTreeMap<(bool, usize, usize, usize, usize), u64>,
    /// Per-rung steady realized throughput (`tokens / us`) for dominated-rung backoff.
    rung_rates: BTreeMap<(bool, usize, usize, usize, usize), LocalRateEstimate>,
    /// Per-rung exponential refresh backoff shift (`0..=3`).
    rung_backoff: BTreeMap<(bool, usize, usize, usize, usize), u8>,
    /// Per-`(batch, width, drafts, verify_budget, prefill_floor_bucket)` settled multi-rung
    /// `HeteroSplit` Phase-2 pre-staging state, audited retrospectively after every Phase 1.
    hetero_prestage: BTreeMap<HeteroPrestageKey, HeteroPrestageEntry>,
}

impl Default for SplitDepthController {
    fn default() -> Self {
        Self {
            population: Vec::new(),
            conf_prior: Vec::new(),
            cond_conf: Vec::new(),
            cached_pop_factors: [1.0; MAX_CALIBRATION_DRAFTS],
            cached_pop_factors_inline: [1.0; INLINE_CAUSAL_DEPTHS_PADDED],
            cached_cond_table: [[CONF_PRIOR_INIT; COND_CONF_BINS]; MAX_CALIBRATION_DRAFTS],
            cached_cond_bins: [[CONF_PRIOR_INIT_BIN; COND_CONF_BINS]; MAX_CALIBRATION_DRAFTS],
            slots: Vec::new(),
            populated_slots: Vec::new(),
            round_us: BTreeMap::new(),
            rates: BTreeMap::new(),
            avg_lanes: BTreeMap::new(),
            ladder_steps: BTreeMap::new(),
            steps_since_refresh: BTreeMap::new(),
            pending_refresh: BTreeMap::new(),
            rung_last_step: BTreeMap::new(),
            rung_rates: BTreeMap::new(),
            rung_backoff: BTreeMap::new(),
            hetero_prestage: BTreeMap::new(),
        }
    }
}

impl SplitDepthController {
    fn ensure_population(&mut self, depth: usize) {
        let len = depth.min(MAX_CALIBRATION_DRAFTS);
        if self.population.len() < len {
            self.population.resize(len, DecayedRatio::default());
        }
        if self.conf_prior.len() < len {
            self.conf_prior.resize(len, DecayedMean::default());
        }
        if self.cond_conf.len() < len {
            self.cond_conf
                .resize(len, [DecayedMean::EMPTY; COND_CONF_BINS]);
        }
    }

    #[inline]
    fn refresh_slot_inline_factors(
        cached_pop_factors_inline: &[f64; INLINE_CAUSAL_DEPTHS_PADDED],
        slot_cal: &mut SlotCalibration,
    ) {
        for d in 0..INLINE_CAUSAL_DEPTHS {
            let pop_factor = cached_pop_factors_inline[d];
            slot_cal.factors_inline[d] = match slot_cal.depths.get(d).copied() {
                Some(est) if est.weight > 0.0 => {
                    let blended_predicted = est.predicted + SLOT_PRIOR_WEIGHT;
                    if blended_predicted > 1e-6 {
                        ((est.actual + SLOT_PRIOR_WEIGHT * pop_factor) / blended_predicted)
                            .clamp(CAL_FACTOR_MIN, CAL_FACTOR_MAX)
                    } else {
                        pop_factor
                    }
                }
                _ => pop_factor,
            };
        }
    }

    /// Sole mutator for per-slot calibration entries (`self.slots` / `slot_cal.depths`),
    /// maintaining `populated_slots` and keeping `factors_inline` synchronization enforced by
    /// `observe_round`'s trailing `refresh_cached_tables`.
    #[allow(clippy::too_many_arguments)]
    fn observe_slot_depths(
        &mut self,
        slot: usize,
        generation: i64,
        verified: usize,
        confidence: &[f32],
        survival: Option<&[f32]>,
        accepted: usize,
        mut on_depth: impl FnMut(usize, f64, f64),
    ) {
        if self.slots.len() <= slot {
            self.slots.resize_with(slot + 1, || None);
        }
        let was_empty = self.slots[slot].is_none();
        let slot_entry = match &mut self.slots[slot] {
            Some(entry) if entry.generation == generation => entry,
            slot_opt => {
                *slot_opt = Some(SlotCalibration {
                    generation,
                    depths: vec![DecayedRatio::ZERO; verified],
                    factors_inline: self.cached_pop_factors_inline,
                });
                if was_empty {
                    self.populated_slots.push(slot);
                }
                slot_opt.as_mut().unwrap()
            }
        };
        if slot_entry.depths.len() < verified {
            slot_entry.depths.resize(verified, DecayedRatio::ZERO);
        }
        let mut raw = 1.0f64;
        for d in 0..verified {
            let clamped = sanitized_conf(confidence[d]);
            raw *= clamped;
            let actual = match survival.and_then(|s| s.get(d).copied()) {
                Some(s) if s.is_finite() && (0.0..=1.0).contains(&s) => f64::from(s),
                _ => {
                    if accepted > d {
                        1.0
                    } else {
                        0.0
                    }
                }
            };
            slot_entry.depths[d].observe(actual, raw, SLOT_CAL_DECAY);
            on_depth(d, actual, raw);
        }
    }

    fn refresh_cached_tables(&mut self, count: usize) {
        let limit = count.min(MAX_CALIBRATION_DRAFTS);
        for d in 0..limit {
            if let Some(pop) = self.population.get(d) {
                let f = pop.factor();
                self.cached_pop_factors[d] = f;
                if d < INLINE_CAUSAL_DEPTHS {
                    self.cached_pop_factors_inline[d] = f;
                }
            }
            let prior = self
                .conf_prior
                .get(d)
                .copied()
                .unwrap_or_default()
                .mean();
            if let Some(bins) = self.cond_conf.get(d) {
                self.cached_cond_table[d] = smooth_cond_row(bins, prior);
            } else {
                self.cached_cond_table[d] = [prior; COND_CONF_BINS];
            }
            for b in 0..COND_CONF_BINS {
                self.cached_cond_bins[d][b] = conf_bin(self.cached_cond_table[d][b]) as u8;
            }
        }
        // Keep every populated slot's inline calibration factor table synchronized with
        // the latest population factors off the midpoint critical path, skipping `None` gaps.
        for &slot in &self.populated_slots {
            if let Some(slot_cal) = self.slots.get_mut(slot).and_then(Option::as_mut) {
                Self::refresh_slot_inline_factors(&self.cached_pop_factors_inline, slot_cal);
            }
        }
    }

    #[inline(always)]
    fn lane_factors_inline(
        &self,
        slot: usize,
        generation: i64,
    ) -> &[f64; INLINE_CAUSAL_DEPTHS_PADDED] {
        let factors = self
            .slots
            .get(slot)
            .and_then(Option::as_ref)
            .filter(|entry| entry.generation == generation)
            .map_or(&self.cached_pop_factors_inline, |entry| {
                &entry.factors_inline
            });
        #[cfg(debug_assertions)]
        for (d, &inline_factor) in factors.iter().enumerate().take(INLINE_CAUSAL_DEPTHS) {
            debug_assert_eq!(
                inline_factor.to_bits(),
                self.calibration_factor(slot, generation, d).to_bits(),
                "factors_inline[{d}] out of sync with calibration_factor for slot={slot} gen={generation}"
            );
        }
        factors
    }

    #[cfg(test)]
    fn conditional_confidence(&self, depth: usize, prev_step_conf: f64) -> f64 {
        self.cached_cond_table
            .get(depth)
            .map_or(CONF_PRIOR_INIT, |row| row[conf_bin(prev_step_conf)])
    }

    fn calibration_factor(&self, slot: usize, generation: i64, depth: usize) -> f64 {
        let pop_factor = self
            .cached_pop_factors
            .get(depth)
            .copied()
            .unwrap_or(1.0);
        let Some(slot_cal) = self
            .slots
            .get(slot)
            .and_then(Option::as_ref)
            .filter(|entry| entry.generation == generation)
        else {
            return pop_factor;
        };
        let Some(&est) = slot_cal.depths.get(depth) else {
            return pop_factor;
        };
        if est.weight <= 0.0 {
            return pop_factor;
        }
        let blended_actual = est.actual + SLOT_PRIOR_WEIGHT * pop_factor;
        let blended_predicted = est.predicted + SLOT_PRIOR_WEIGHT;
        if blended_predicted > 1e-6 {
            (blended_actual / blended_predicted).clamp(CAL_FACTOR_MIN, CAL_FACTOR_MAX)
        } else {
            pop_factor
        }
    }

    fn estimated_round_us(
        &self,
        is_narrow: bool,
        batch: usize,
        token_capacity: usize,
        draft_tokens: usize,
        packed: usize,
    ) -> f64 {
        if let Some(t) = self
            .round_us
            .get(&(is_narrow, batch, token_capacity, draft_tokens, packed))
            .filter(|t| t.samples > 0)
        {
            return t.mean_us.max(1.0);
        }
        let mut count = 0usize;
        let mut sum_x = 0.0f64;
        let mut sum_y = 0.0f64;
        let mut last = (0usize, 0.0f64);
        for (&(narrow, b, w, d, p), t) in &self.round_us {
            if narrow == is_narrow
                && b == batch
                && w == token_capacity
                && d == draft_tokens
                && t.samples > 0
            {
                count += 1;
                sum_x += p as f64;
                sum_y += t.mean_us;
                last = (p, t.mean_us);
            }
        }
        if count >= 2 {
            let mx = sum_x / count as f64;
            let my = sum_y / count as f64;
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for (&(narrow, b, w, d, p), t) in &self.round_us {
                if narrow == is_narrow
                    && b == batch
                    && w == token_capacity
                    && d == draft_tokens
                    && t.samples > 0
                {
                    let dx = p as f64 - mx;
                    num += dx * (t.mean_us - my);
                    den += dx * dx;
                }
            }
            if den > 1e-9 {
                let slope = (num / den).max(1.0);
                let intercept = my - slope * mx;
                return (intercept + slope * packed as f64).max(100.0);
            }
        }
        if count == 1 && last.0 > 0 {
            let scale = 0.5 + 0.5 * (packed as f64 / last.0 as f64);
            return (last.1 * scale).max(100.0);
        }
        5_000.0 + 400.0 * packed as f64
    }

    fn lambda_for(
        &self,
        is_narrow: bool,
        batch: usize,
        token_capacity: usize,
        draft_tokens: usize,
        lane_count: usize,
    ) -> f64 {
        let key = (is_narrow, batch, token_capacity, draft_tokens);
        if let Some(rate) = self.rates.get(&key) {
            let base = rate.rate();
            if lane_count > 0
                && let Some(avg) = self.avg_lanes.get(&key).filter(|t| t.samples > 0)
            {
                let scale = (lane_count as f64 / avg.mean_us.max(1.0)).clamp(0.25, 4.0);
                return (base * scale).max(1e-6);
            }
            return base;
        }
        let approx_tok = (lane_count.max(1) as f64) * 3.5;
        let approx_us = 4_500.0 + 1_200.0 * (lane_count.max(1) as f64);
        approx_tok / approx_us
    }

    fn best_rung_rate(
        &self,
        is_narrow: bool,
        batch: usize,
        token_capacity: usize,
        draft_tokens: usize,
        candidates: &[&SplitVerifyEntry],
    ) -> f64 {
        candidates
            .iter()
            .filter_map(|c| {
                self.rung_rates.get(&(
                    is_narrow,
                    batch,
                    token_capacity,
                    draft_tokens,
                    c.packed_token_capacity,
                ))
            })
            .filter(|r| r.micros > 1.0)
            .map(|r| r.rate())
            .fold(0.0f64, f64::max)
    }

    fn effective_backoff_shift(
        &self,
        is_narrow: bool,
        batch: usize,
        token_capacity: usize,
        draft_tokens: usize,
        packed: usize,
        best_rate: f64,
    ) -> u8 {
        let key = (is_narrow, batch, token_capacity, draft_tokens, packed);
        let shift = self.rung_backoff.get(&key).copied().unwrap_or(0);
        if shift == 0 || best_rate <= 0.0 {
            return 0;
        }
        if self
            .rung_rates
            .get(&key)
            .filter(|r| r.micros > 1.0)
            .is_some_and(|r| r.rate() < LOCAL_SPLIT_DOMINATED_RUNG_RATE_RATIO * best_rate)
        {
            shift.min(LOCAL_SPLIT_MAX_REFRESH_BACKOFF_SHIFT)
        } else {
            0
        }
    }

    /// Computes this rank's strictly causal expected-token vector `expected_at[u]` and
    /// upper-triangular marginal token-gain matrix `delta_e[pair_index(u, v)]` across
    /// ascending verifier capacities `packeds`.
    ///
    /// At each rung `u`, inspects only already-admitted prefix state and each lane's immediate
    /// causal frontier confidence `confidence[L_i - 1]`, forecasting deeper un-admitted steps
    /// strictly from historical conditional transitions `E[c_d | bin(c_{d-1})]` (blended toward
    /// the unconditional depth prior while cold).
    pub(crate) fn causal_rung_matrix(
        &self,
        lanes: &[SplitLaneInput<'_>],
        packeds: &[usize],
    ) -> ([f64; MAX_DP_EP_SPLIT_RUNGS], [f64; MAX_DP_EP_SPLIT_PAIRS]) {
        self.causal_rung_matrix_with_floor(lanes, packeds, 0)
    }

    fn causal_rung_matrix_with_floor(
        &self,
        lanes: &[SplitLaneInput<'_>],
        packeds: &[usize],
        min_lookahead_packed: usize,
    ) -> ([f64; MAX_DP_EP_SPLIT_RUNGS], [f64; MAX_DP_EP_SPLIT_PAIRS]) {
        if lanes.is_empty() || packeds.is_empty() {
            return ([0.0; MAX_DP_EP_SPLIT_RUNGS], [0.0; MAX_DP_EP_SPLIT_PAIRS]);
        }
        match lanes.len() {
            1 => self.causal_rung_matrix_single_lane(&lanes[0], packeds, min_lookahead_packed),
            2..=8 => self
                .causal_rung_matrix_winner::<8, 16>(lanes, packeds, min_lookahead_packed)
                .unwrap_or_else(|| {
                    self.causal_rung_matrix_general(lanes, packeds, min_lookahead_packed)
                }),
            9..=16 => self
                .causal_rung_matrix_winner::<16, 32>(lanes, packeds, min_lookahead_packed)
                .unwrap_or_else(|| {
                    self.causal_rung_matrix_general(lanes, packeds, min_lookahead_packed)
                }),
            17..=32 => self
                .causal_rung_matrix_winner::<32, 64>(lanes, packeds, min_lookahead_packed)
                .unwrap_or_else(|| {
                    self.causal_rung_matrix_general(lanes, packeds, min_lookahead_packed)
                }),
            33..=64 => self
                .causal_rung_matrix_winner::<64, 128>(lanes, packeds, min_lookahead_packed)
                .unwrap_or_else(|| {
                    self.causal_rung_matrix_general(lanes, packeds, min_lookahead_packed)
                }),
            65..=128 => self
                .causal_rung_matrix_winner::<128, 256>(lanes, packeds, min_lookahead_packed)
                .unwrap_or_else(|| {
                    self.causal_rung_matrix_general(lanes, packeds, min_lookahead_packed)
                }),
            129..=256 => self
                .causal_rung_matrix_winner::<256, 512>(lanes, packeds, min_lookahead_packed)
                .unwrap_or_else(|| {
                    self.causal_rung_matrix_general(lanes, packeds, min_lookahead_packed)
                }),
            257..=WINNER_TREE_MAX_LANES => self
                .causal_rung_matrix_winner::<WINNER_TREE_MAX_LANES, 1024>(
                    lanes,
                    packeds,
                    min_lookahead_packed,
                )
                .unwrap_or_else(|| {
                    self.causal_rung_matrix_general(lanes, packeds, min_lookahead_packed)
                }),
            _ => self.causal_rung_matrix_general(lanes, packeds, min_lookahead_packed),
        }
    }

    /// Direct zero-allocation single-lane causal frontier evaluation (Narrow C1).
    #[inline(never)]
    fn causal_rung_matrix_single_lane(
        &self,
        lane: &SplitLaneInput<'_>,
        packeds: &[usize],
        min_lookahead_packed: usize,
    ) -> ([f64; MAX_DP_EP_SPLIT_RUNGS], [f64; MAX_DP_EP_SPLIT_PAIRS]) {
        let mut expected_at = [0.0f64; MAX_DP_EP_SPLIT_RUNGS];
        let mut delta_e_mat = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];
        let rung_count = packeds.len().min(MAX_DP_EP_SPLIT_RUNGS);

        let max_avail = lane.confidence.len().min(MAX_CALIBRATION_DRAFTS);
        let ceiling = lane.ceiling.clamp(1, max_avail + 1);
        let max_drafts = ceiling - 1;
        let inline_factors = self.lane_factors_inline(lane.slot, lane.generation);

        let mut p_real = 1usize;
        let mut expected_real = 1.0f64;
        let mut prev_cal = 1.0f64;
        let mut cur_d = 0usize;
        let mut cur_prob = if max_drafts > 0 {
            sanitized_conf(lane.confidence[0])
        } else {
            0.0
        };
        let mut cur_bin = if max_drafts > 0 {
            conf_bin(cur_prob)
        } else {
            0
        };
        let max_p_tail = packeds[rung_count - 1].min(ceiling);

        for (u, &p_u) in packeds.iter().enumerate().take(rung_count) {
            while p_real < p_u && cur_d < max_drafts {
                let factor = if cur_d < INLINE_CAUSAL_DEPTHS {
                    inline_factors[cur_d]
                } else {
                    self.calibration_factor(lane.slot, lane.generation, cur_d)
                };
                let cal = fast_min_cal(prev_cal, cur_prob * factor);
                prev_cal = cal;
                expected_real += cal;
                p_real += 1;
                cur_d += 1;
                if cur_d < max_drafts {
                    let step_conf = sanitized_conf(lane.confidence[cur_d]);
                    cur_prob *= step_conf;
                    cur_bin = conf_bin(step_conf);
                }
            }
            expected_at[u] = expected_real;

            if u + 1 >= rung_count
                || p_u < min_lookahead_packed
                || p_real >= max_p_tail
                || cur_d >= max_drafts
            {
                continue;
            }

            let mut v_cal = prev_cal;
            let mut l_d = cur_d;
            let mut l_prob = cur_prob;
            let mut l_bin = cur_bin;
            let mut p_cur = p_real;
            let mut delta_e = 0.0f64;
            let mut next_idx = u + 1;
            while next_idx < rung_count && packeds[next_idx] <= p_cur {
                delta_e_mat[dp_ep_split_pair_index(u, next_idx)] = 0.0;
                next_idx += 1;
            }
            while p_cur < max_p_tail && next_idx < rung_count && l_d < max_drafts {
                let factor = if l_d < INLINE_CAUSAL_DEPTHS {
                    inline_factors[l_d]
                } else {
                    self.calibration_factor(lane.slot, lane.generation, l_d)
                };
                let cal = fast_min_cal(v_cal, l_prob * factor);
                v_cal = cal;
                delta_e += cal;
                p_cur += 1;
                l_d += 1;
                if l_d < max_drafts {
                    let step_conf = self.cached_cond_table[l_d][l_bin];
                    l_bin = usize::from(self.cached_cond_bins[l_d][l_bin]);
                    l_prob *= step_conf;
                }
                while next_idx < rung_count && packeds[next_idx] <= p_cur {
                    delta_e_mat[dp_ep_split_pair_index(u, next_idx)] = delta_e;
                    next_idx += 1;
                }
            }
            while next_idx < rung_count {
                delta_e_mat[dp_ep_split_pair_index(u, next_idx)] = delta_e;
                next_idx += 1;
            }
        }
        (expected_at, delta_e_mat)
    }

    /// Branchless power-of-two `u128` winner-tree evaluation for `2..=512` active lanes
    /// (`LEAVES` in `8..=512`, `drafts <= 7`, `slot <= u32::MAX`). Produces results bit-for-bit
    /// identical to [`Self::causal_rung_matrix_general`] on every wave with unique active slots.
    #[inline(never)]
    fn causal_rung_matrix_winner<const LEAVES: usize, const TREE_LEN: usize>(
        &self,
        lanes: &[SplitLaneInput<'_>],
        packeds: &[usize],
        min_lookahead_packed: usize,
    ) -> Option<([f64; MAX_DP_EP_SPLIT_RUNGS], [f64; MAX_DP_EP_SPLIT_PAIRS])> {
        let mut expected_at = [0.0f64; MAX_DP_EP_SPLIT_RUNGS];
        let mut delta_e_mat = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];
        let rung_count = packeds.len().min(MAX_DP_EP_SPLIT_RUNGS);
        let lane_count = lanes.len();
        debug_assert!(
            LEAVES.is_power_of_two()
                && TREE_LEN == LEAVES * 2
                && lane_count <= LEAVES
                && LEAVES <= u16::MAX as usize
        );

        let mut max_drafts = [0u8; LEAVES];
        let mut real_depths = [0u8; LEAVES];
        let mut real_bins = [0u8; LEAVES];
        let mut lane_factors: [&[f64; INLINE_CAUSAL_DEPTHS_PADDED]; LEAVES] =
            [&self.cached_pop_factors_inline; LEAVES];
        let mut prev_cal = [1.0f64; LEAVES];
        let mut real_tree = [0u128; TREE_LEN];

        let has_slots = !self.slots.is_empty();
        let mut total_ceiling = 0usize;
        for (i, lane) in lanes.iter().enumerate() {
            let max_avail = lane.confidence.len().min(MAX_CALIBRATION_DRAFTS);
            let ceiling = lane.ceiling.clamp(1, max_avail + 1);
            let drafts = ceiling - 1;
            if drafts > INLINE_CAUSAL_DEPTHS || lane.slot > u32::MAX as usize {
                return None;
            }
            max_drafts[i] = drafts as u8;
            total_ceiling = total_ceiling.saturating_add(ceiling);
            if drafts > 0 {
                if has_slots {
                    lane_factors[i] = self.lane_factors_inline(lane.slot, lane.generation);
                }
                let c0 = sanitized_conf(lane.confidence[0]);
                real_bins[i] = conf_bin(c0) as u8;
                real_tree[LEAVES + i] = compact_pack(c0, lane.slot as u32, i as u16);
            }
        }
        let mut real_root = winner_tree_build::<LEAVES, TREE_LEN>(&mut real_tree);

        let mut p_real = lane_count;
        let mut expected_real = lane_count as f64;
        let max_p_tail = packeds[rung_count - 1].min(total_ceiling);

        for (u, &p_u) in packeds.iter().enumerate().take(rung_count) {
            while p_real < p_u && real_root != 0 {
                let w = real_root;
                let prob = f64_from_ordered_key((w >> 64) as u64);
                let lo = w as u64;
                let i = ((!lo) as usize) & (LEAVES - 1);
                let d = usize::from(real_depths[i]) & 7;

                let factor = lane_factors[i][d];
                let cal = fast_min_cal(prev_cal[i], prob * factor);
                prev_cal[i] = cal;
                expected_real += cal;
                p_real += 1;

                let next_d = d + 1;
                let next_key = if next_d < usize::from(max_drafts[i]) {
                    real_depths[i] = next_d as u8;
                    let step_conf = sanitized_conf(lanes[i].confidence[next_d]);
                    real_bins[i] = conf_bin(step_conf) as u8;
                    let next_prob = prob * step_conf;
                    ((ordered_f64_key(next_prob) as u128) << 64) | u128::from(lo)
                } else {
                    0u128
                };
                real_root = winner_tree_update::<LEAVES, TREE_LEN>(&mut real_tree, i, next_key);
            }
            expected_at[u] = expected_real;

            if u + 1 >= rung_count
                || p_u < min_lookahead_packed
                || p_real >= max_p_tail
                || real_root == 0
            {
                continue;
            }

            let mut v_cal = prev_cal;
            let mut look_depths = real_depths;
            let mut look_bins = real_bins;
            let mut look_tree = real_tree;
            let mut look_root = real_root;

            let mut p_cur = p_real;
            let mut delta_e = 0.0f64;
            let mut next_idx = u + 1;
            while next_idx < rung_count && packeds[next_idx] <= p_cur {
                delta_e_mat[dp_ep_split_pair_index(u, next_idx)] = 0.0;
                next_idx += 1;
            }
            let mut target_p = if next_idx < rung_count {
                packeds[next_idx]
            } else {
                usize::MAX
            };

            while p_cur < max_p_tail && next_idx < rung_count && look_root != 0 {
                let w = look_root;
                let prob = f64_from_ordered_key((w >> 64) as u64);
                let lo = w as u64;
                let i = ((!lo) as usize) & (LEAVES - 1);
                let d = usize::from(look_depths[i]) & 7;

                let factor = lane_factors[i][d];
                let cal = fast_min_cal(v_cal[i], prob * factor);
                v_cal[i] = cal;
                delta_e += cal;
                p_cur += 1;

                let next_d = d + 1;
                let next_key = if next_d < usize::from(max_drafts[i]) {
                    look_depths[i] = next_d as u8;
                    let prev_bin = usize::from(look_bins[i]) & (COND_CONF_BINS - 1);
                    let step_conf = self.cached_cond_table[next_d & 7][prev_bin];
                    look_bins[i] = self.cached_cond_bins[next_d & 7][prev_bin];
                    let next_prob = prob * step_conf;
                    ((ordered_f64_key(next_prob) as u128) << 64) | u128::from(lo)
                } else {
                    0u128
                };
                look_root = winner_tree_update::<LEAVES, TREE_LEN>(&mut look_tree, i, next_key);

                if p_cur >= target_p {
                    while next_idx < rung_count && packeds[next_idx] <= p_cur {
                        delta_e_mat[dp_ep_split_pair_index(u, next_idx)] = delta_e;
                        next_idx += 1;
                    }
                    target_p = if next_idx < rung_count {
                        packeds[next_idx]
                    } else {
                        usize::MAX
                    };
                }
            }
            while next_idx < rung_count {
                delta_e_mat[dp_ep_split_pair_index(u, next_idx)] = delta_e;
                next_idx += 1;
            }
        }
        Some((expected_at, delta_e_mat))
    }

    /// General heap fallback for waves exceeding `WINNER_TREE_MAX_LANES` (512),
    /// `drafts > INLINE_CAUSAL_DEPTHS` (7), or `slot > u32::MAX`.
    #[inline(never)]
    fn causal_rung_matrix_general(
        &self,
        lanes: &[SplitLaneInput<'_>],
        packeds: &[usize],
        min_lookahead_packed: usize,
    ) -> ([f64; MAX_DP_EP_SPLIT_RUNGS], [f64; MAX_DP_EP_SPLIT_PAIRS]) {
        let mut expected_at = [0.0f64; MAX_DP_EP_SPLIT_RUNGS];
        let mut delta_e_mat = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];
        let rung_count = packeds.len().min(MAX_DP_EP_SPLIT_RUNGS);
        let lane_count = lanes.len();

        let mut ceilings = vec![1usize; lane_count];
        let mut prev_cal = vec![1.0f64; lane_count];
        let mut v_cal = vec![1.0f64; lane_count];
        let mut real_heap = vec![FrontierEntry::ZERO; lane_count];
        let mut look_heap = vec![FrontierEntry::ZERO; lane_count];
        let mut cal_table = vec![[1.0f64; INLINE_CAUSAL_DEPTHS]; lane_count];

        let mut real_len = 0usize;
        let mut total_ceiling = 0usize;
        for (i, lane) in lanes.iter().enumerate() {
            let max_avail = lane.confidence.len().min(MAX_CALIBRATION_DRAFTS);
            let ceiling = lane.ceiling.clamp(1, max_avail + 1);
            ceilings[i] = ceiling;
            total_ceiling = total_ceiling.saturating_add(ceiling);
            if ceiling > 1 {
                let inline_depths = (ceiling - 1).min(INLINE_CAUSAL_DEPTHS);
                let slot_cal = self
                    .slots
                    .get(lane.slot)
                    .and_then(Option::as_ref)
                    .filter(|entry| entry.generation == lane.generation);
                let row = &mut cal_table[i];
                for (d, dst) in row.iter_mut().enumerate().take(inline_depths) {
                    let pop_factor = self.cached_pop_factors[d];
                    *dst = match slot_cal.and_then(|s| s.depths.get(d)).copied() {
                        Some(est) if est.weight > 0.0 => {
                            let blended_predicted = est.predicted + SLOT_PRIOR_WEIGHT;
                            if blended_predicted > 1e-6 {
                                ((est.actual + SLOT_PRIOR_WEIGHT * pop_factor) / blended_predicted)
                                    .clamp(CAL_FACTOR_MIN, CAL_FACTOR_MAX)
                            } else {
                                pop_factor
                            }
                        }
                        _ => pop_factor,
                    };
                }
            }
            if 1 < ceiling {
                let c0 = sanitized_conf(lane.confidence[0]);
                real_heap[real_len] = FrontierEntry {
                    bits: ordered_f64_bits(c0),
                    len: 1,
                    slot: lane.slot,
                    lane: i,
                    prob: c0,
                    step_conf: c0,
                };
                real_len += 1;
            }
        }
        heap_build(&mut real_heap, real_len);

        let mut p_real = lane_count;
        let mut expected_real = lane_count as f64;
        let max_p_tail = packeds[rung_count - 1].min(total_ceiling);

        for (u, &p_u) in packeds.iter().enumerate().take(rung_count) {
            while p_real < p_u {
                if real_len == 0 {
                    break;
                }
                let winner = real_heap[0];
                let i = winner.lane;
                let d = winner.len - 1;
                let factor = if d < INLINE_CAUSAL_DEPTHS {
                    cal_table[i][d]
                } else {
                    self.calibration_factor(lanes[i].slot, lanes[i].generation, d)
                };
                let cal = prev_cal[i].min((winner.prob * factor).clamp(0.0, 1.0));
                prev_cal[i] = cal;
                expected_real += cal;
                p_real += 1;

                let next_len = winner.len + 1;
                if next_len < ceilings[i] {
                    let step_conf = sanitized_conf(lanes[i].confidence[next_len - 1]);
                    let next_prob = winner.prob * step_conf;
                    real_heap[0] = FrontierEntry {
                        bits: ordered_f64_bits(next_prob),
                        len: next_len,
                        slot: winner.slot,
                        lane: i,
                        prob: next_prob,
                        step_conf,
                    };
                    heap_sift_down(&mut real_heap, real_len, 0);
                } else {
                    real_len -= 1;
                    if real_len > 0 {
                        real_heap[0] = real_heap[real_len];
                        heap_sift_down(&mut real_heap, real_len, 0);
                    }
                }
            }
            expected_at[u] = expected_real;

            if u + 1 >= rung_count
                || p_u < min_lookahead_packed
                || p_real >= max_p_tail
                || real_len == 0
            {
                continue;
            }

            v_cal.copy_from_slice(&prev_cal);
            let mut look_len = real_len;
            look_heap[..look_len].copy_from_slice(&real_heap[..look_len]);

            let mut p_cur = p_real;
            let mut delta_e = 0.0f64;
            let mut next_idx = u + 1;
            while next_idx < rung_count && packeds[next_idx] <= p_cur {
                delta_e_mat[dp_ep_split_pair_index(u, next_idx)] = 0.0;
                next_idx += 1;
            }

            while p_cur < max_p_tail && next_idx < rung_count {
                if look_len == 0 {
                    break;
                }
                let winner = look_heap[0];
                let i = winner.lane;
                let d = winner.len - 1;
                let factor = if d < INLINE_CAUSAL_DEPTHS {
                    cal_table[i][d]
                } else {
                    self.calibration_factor(lanes[i].slot, lanes[i].generation, d)
                };
                let cal = v_cal[i].min((winner.prob * factor).clamp(0.0, 1.0));
                v_cal[i] = cal;
                delta_e += cal;
                p_cur += 1;

                let next_len = winner.len + 1;
                if next_len < ceilings[i] {
                    // `ceilings[i] <= MAX_CALIBRATION_DRAFTS + 1` guarantees
                    // `next_len - 1 < MAX_CALIBRATION_DRAFTS`.
                    let step_conf = self.cached_cond_table[next_len - 1][conf_bin(winner.step_conf)];
                    let next_prob = winner.prob * step_conf;
                    look_heap[0] = FrontierEntry {
                        bits: ordered_f64_bits(next_prob),
                        len: next_len,
                        slot: winner.slot,
                        lane: i,
                        prob: next_prob,
                        step_conf,
                    };
                    heap_sift_down(&mut look_heap, look_len, 0);
                } else {
                    look_len -= 1;
                    if look_len > 0 {
                        look_heap[0] = look_heap[look_len];
                        heap_sift_down(&mut look_heap, look_len, 0);
                    }
                }

                while next_idx < rung_count && packeds[next_idx] <= p_cur {
                    delta_e_mat[dp_ep_split_pair_index(u, next_idx)] = delta_e;
                    next_idx += 1;
                }
            }
            while next_idx < rung_count {
                delta_e_mat[dp_ep_split_pair_index(u, next_idx)] = delta_e;
                next_idx += 1;
            }
        }
        (expected_at, delta_e_mat)
    }

    /// Builds a [`DpEpSplitMidpointBid`] for fleet-joint wide DP-EP midpoint election.
    pub(crate) fn build_dp_ep_bid(
        &self,
        batch: usize,
        token_capacity: usize,
        draft_tokens: usize,
        max_packed: usize,
        lanes: &[SplitLaneInput<'_>],
        packeds_slice: &[usize],
    ) -> DpEpSplitMidpointBid {
        if lanes.is_empty() {
            return DpEpSplitMidpointBid::idle(batch, token_capacity, draft_tokens, max_packed);
        }
        if packeds_slice.is_empty() || packeds_slice.len() > MAX_DP_EP_SPLIT_RUNGS {
            return DpEpSplitMidpointBid::fallback(
                batch,
                token_capacity,
                draft_tokens,
                max_packed,
                lanes.len(),
            );
        }
        let submitted_lanes = lanes.len();
        let mut total_ceiling = 0usize;
        let mut first_draft_floor = submitted_lanes;
        for lane in lanes {
            total_ceiling = total_ceiling.saturating_add(lane.ceiling.max(1));
            first_draft_floor += usize::from(lane.ceiling > 1);
        }
        // World election skips non-final rungs below `max_r(first_draft_floor)`, so skipping
        // lookahead below this rank's `first_draft_floor` preserves bit-exact fleet decisions.
        let (expected_at, delta_e) =
            self.causal_rung_matrix_with_floor(lanes, packeds_slice, first_draft_floor);
        let mut packeds = [0usize; MAX_DP_EP_SPLIT_RUNGS];
        let rung_count = packeds_slice.len();
        packeds[..rung_count].copy_from_slice(packeds_slice);
        DpEpSplitMidpointBid {
            eligible: true,
            batch,
            token_capacity,
            draft_tokens,
            max_packed,
            submitted_lanes,
            total_ceiling,
            first_draft_floor,
            rung_count,
            packeds,
            expected_at,
            delta_e,
        }
    }

    /// Stateful wrapper around [`Self::choose_verify_entry_causal`] for live Narrow / single-rank
    /// split execution that periodically refreshes the stalest due eligible rung BEFORE
    /// inspecting round `t`'s draft confidences (strictly `\mathcal{F}_{t-1}`-measurable,
    /// matching `DpEpSplitWorldController`).
    pub(crate) fn choose_verify_entry_causal_scheduled<'a>(
        &mut self,
        ladder: &'a SplitLadder,
        lanes: &[SplitLaneInput<'_>],
        max_budget: usize,
    ) -> &'a SplitVerifyEntry {
        debug_assert!(!ladder.verifiers.is_empty());
        let (cand_buf, cand_len) = collect_candidate_verifiers(&ladder.verifiers, 0, max_budget);
        let candidates = &cand_buf[..cand_len];
        let live = lanes.len();
        if candidates.len() > 1 && live > 0 {
            let total_ceiling: usize = lanes
                .iter()
                .fold(0usize, |acc, l| acc.saturating_add(l.ceiling.max(1)));
            let all_measured = candidates.iter().enumerate().all(|(index, cand)| {
                let prev_covers =
                    index > 0 && candidates[index - 1].packed_token_capacity >= total_ceiling;
                prev_covers
                    || self
                        .round_us
                        .get(&(
                            ladder.is_narrow,
                            ladder.batch_capacity,
                            ladder.token_capacity,
                            ladder.draft_tokens,
                            cand.packed_token_capacity,
                        ))
                        .is_some_and(|t| t.samples >= SPLIT_COST_PROBE_SAMPLES)
            });
            if all_measured && total_ceiling > candidates[0].packed_token_capacity {
                let ladder_key = (
                    ladder.is_narrow,
                    ladder.batch_capacity,
                    ladder.token_capacity,
                    ladder.draft_tokens,
                );
                let counter = self.steps_since_refresh.entry(ladder_key).or_insert(0);
                *counter = counter.saturating_add(1);
                if *counter >= LOCAL_SPLIT_REFRESH_INTERVAL_STEPS {
                    *counter = 0;
                    let step_key = self.ladder_steps.get(&ladder_key).copied().unwrap_or(0);
                    let best_rate = self.best_rung_rate(
                        ladder.is_narrow,
                        ladder.batch_capacity,
                        ladder.token_capacity,
                        ladder.draft_tokens,
                        candidates,
                    );
                    let mut stalest_overall: Option<(usize, u64, usize, u8, u64)> = None;
                    let mut stalest_due: Option<(usize, u64, usize)> = None;
                    for (index, cand) in candidates.iter().enumerate() {
                        let prev_covers = index > 0
                            && candidates[index - 1].packed_token_capacity >= total_ceiling;
                        if prev_covers {
                            continue;
                        }
                        let p = cand.packed_token_capacity;
                        let rkey = (
                            ladder.is_narrow,
                            ladder.batch_capacity,
                            ladder.token_capacity,
                            ladder.draft_tokens,
                            p,
                        );
                        let last = self.rung_last_step.get(&rkey).copied().unwrap_or(0);
                        let shift = self.effective_backoff_shift(
                            ladder.is_narrow,
                            ladder.batch_capacity,
                            ladder.token_capacity,
                            ladder.draft_tokens,
                            p,
                            best_rate,
                        );
                        if shift == 0
                            && self.rung_backoff.get(&rkey).copied().unwrap_or(0) != 0
                        {
                            self.rung_backoff.insert(rkey, 0);
                        }
                        let age = step_key.saturating_sub(last);
                        let interval = LOCAL_SPLIT_REFRESH_INTERVAL_STEPS << shift;
                        if stalest_overall.is_none_or(|(_, bl, bp, _, _)| {
                            (last, std::cmp::Reverse(p)) < (bl, std::cmp::Reverse(bp))
                        }) {
                            stalest_overall = Some((index, last, p, shift, age));
                        }
                        if age >= interval
                            && stalest_due.is_none_or(|(_, bl, bp)| {
                                (last, std::cmp::Reverse(p)) < (bl, std::cmp::Reverse(bp))
                            })
                        {
                            stalest_due = Some((index, last, p));
                        }
                    }
                    let probe_idx = match stalest_overall {
                        Some((idx, _, _, 0, _)) => Some(idx),
                        Some((idx, _, _, shift, age))
                            if age >= (LOCAL_SPLIT_REFRESH_INTERVAL_STEPS << shift) =>
                        {
                            Some(idx)
                        }
                        _ => stalest_due.map(|(idx, _, _)| idx),
                    };
                    if let Some(idx) = probe_idx {
                        let cand = candidates[idx];
                        self.pending_refresh
                            .insert(ladder_key, cand.packed_token_capacity);
                        return cand;
                    }
                }
            }
        }
        self.choose_verify_entry_causal(ladder, lanes, max_budget)
    }

    /// Single-rank / Narrow causal verifier election with demand-gated widest-to-narrowest
    /// active 2-sample probing and exact causal Dinkelbach stopping.
    pub(crate) fn choose_verify_entry_causal<'a>(
        &self,
        ladder: &'a SplitLadder,
        lanes: &[SplitLaneInput<'_>],
        max_budget: usize,
    ) -> &'a SplitVerifyEntry {
        debug_assert!(!ladder.verifiers.is_empty());
        let (cand_buf, cand_len) = collect_candidate_verifiers(&ladder.verifiers, 0, max_budget);
        let candidates = &cand_buf[..cand_len];
        let live = lanes.len();
        if live == 0 || candidates.len() == 1 {
            return candidates[0];
        }
        let total_ceiling: usize = lanes
            .iter()
            .fold(0usize, |acc, l| acc.saturating_add(l.ceiling.max(1)));
        if total_ceiling <= candidates[0].packed_token_capacity {
            return candidates[0];
        }

        // Compute the cold useful demand upper bound so low-confidence Narrow rounds never
        // waste probes on oversized verifiers, while high-confidence rounds probe widest-first
        // without throttling short requests onto narrow rungs.
        let mut cold_demand = 0usize;
        for lane in lanes {
            let max_drafts = lane.ceiling.saturating_sub(1).min(ladder.draft_tokens);
            let mut useful = 0usize;
            let mut surv = 1.0f32;
            for &c in lane.confidence.iter().take(max_drafts) {
                surv *= if c.is_finite() { c.clamp(0.0, 1.0) } else { 0.0 };
                if surv >= COLD_USEFUL_SURVIVAL_THRESHOLD {
                    useful += 1;
                } else {
                    break;
                }
            }
            cold_demand = cold_demand.saturating_add(1 + useful);
        }
        let cold_cap = cold_demand.min(total_ceiling);
        let cold_idx = candidates
            .iter()
            .position(|c| c.packed_token_capacity >= cold_cap)
            .unwrap_or(candidates.len() - 1);

        for index in (0..=cold_idx).rev() {
            let cand = candidates[index];
            let p = cand.packed_token_capacity;
            let samples = self
                .round_us
                .get(&(
                    ladder.is_narrow,
                    ladder.batch_capacity,
                    ladder.token_capacity,
                    ladder.draft_tokens,
                    p,
                ))
                .map_or(0, |t| t.samples);
            if samples >= SPLIT_COST_PROBE_SAMPLES {
                continue;
            }
            let prev_covers_ceiling =
                index > 0 && candidates[index - 1].packed_token_capacity >= total_ceiling;
            if !prev_covers_ceiling {
                return cand;
            }
        }

        // Restrict Dinkelbach comparison to rungs that have been calibrated (or up to
        // cold_idx, which is guaranteed calibrated after the probe loop above).
        let mut eval_count = cold_idx + 1;
        while eval_count < candidates.len() {
            let p = candidates[eval_count].packed_token_capacity;
            let measured = self
                .round_us
                .get(&(
                    ladder.is_narrow,
                    ladder.batch_capacity,
                    ladder.token_capacity,
                    ladder.draft_tokens,
                    p,
                ))
                .is_some_and(|t| t.samples >= SPLIT_COST_PROBE_SAMPLES);
            if !measured {
                break;
            }
            eval_count += 1;
        }
        let rung_count = eval_count.min(MAX_DP_EP_SPLIT_RUNGS);
        let mut packeds = [0usize; MAX_DP_EP_SPLIT_RUNGS];
        for (idx, cand) in candidates.iter().enumerate().take(rung_count) {
            packeds[idx] = cand.packed_token_capacity;
        }
        let (_, delta_e) = self.causal_rung_matrix(lanes, &packeds[..rung_count]);
        let lambda = self.lambda_for(
            ladder.is_narrow,
            ladder.batch_capacity,
            ladder.token_capacity,
            ladder.draft_tokens,
            live,
        );
        let mut rung_us = [0.0f64; MAX_DP_EP_SPLIT_RUNGS];
        for (u, &p) in packeds.iter().enumerate().take(rung_count) {
            rung_us[u] = self.estimated_round_us(
                ladder.is_narrow,
                ladder.batch_capacity,
                ladder.token_capacity,
                ladder.draft_tokens,
                p,
            );
        }
        let mut chosen_u = 0usize;
        for u in 0..rung_count {
            chosen_u = u;
            if u + 1 >= rung_count || packeds[u] >= total_ceiling {
                break;
            }
            let t_u = rung_us[u];
            let mut upgrade = false;
            for v in (u + 1)..rung_count {
                let t_v = rung_us[v];
                let gain = delta_e[dp_ep_split_pair_index(u, v)];
                if gain - lambda * (t_v - t_u) > 0.0 {
                    upgrade = true;
                    break;
                }
            }
            if !upgrade {
                break;
            }
        }
        candidates[chosen_u]
    }

    /// Strictly causal (`\mathcal{F}_{P_u}`-measurable), online-calibrated verifier selection
    /// for a `HeteroSplit` wave, maximizing expected committed tokens per wave makespan
    /// `max(verify_wave_ns(v), prefill_wave_ns)` over eligible verifiers
    /// (`live <= packed_token_capacity <= max_budget`).
    ///
    /// Every stopping or probing decision at rung `P_u` inspects solely `expected_at[u]` and
    /// `delta_e(u -> v)` from [`Self::causal_rung_matrix`], which depend exclusively on each
    /// lane's already-admitted prefix and immediate frontier confidence scaled by online
    /// population, per-slot (`(slot, generation)`), and conditional-transition calibrations.
    /// This preserves exact speculative rejection-sampling filtration measurability at every
    /// sampling temperature `T >= 0` while harvesting free drafts hidden behind long sibling
    /// prefills (`verify_wave_ns <= prefill_wave_ns`) and capping oversized verifiers behind
    /// short sibling prefills.
    #[cfg(test)]
    pub(crate) fn choose_hetero_verify_entry_causal<'a>(
        &self,
        ladder: &'a SplitLadder,
        lanes: &[SplitLaneInput<'_>],
        max_budget: usize,
        prefill_wave_ns: Option<u64>,
        verify_wave_duration_for: impl Fn(&SplitVerifyEntry) -> Option<u64>,
    ) -> &'a SplitVerifyEntry {
        self.choose_hetero_verify_entry_causal_for_grammar(
            ladder,
            lanes,
            max_budget,
            prefill_wave_ns,
            false,
            verify_wave_duration_for,
        )
    }

    /// Grammar-aware variant of [`Self::choose_hetero_verify_entry_causal`]: when
    /// `require_packed_grammar_mask` is `true` and at least one verifier within
    /// `live..=max_budget` binds `packed_grammar_mask`, restricts candidate election to those
    /// binding verifiers so draft-dependent masked waves never silently pick a non-binding rung.
    pub(crate) fn choose_hetero_verify_entry_causal_for_grammar<'a>(
        &self,
        ladder: &'a SplitLadder,
        lanes: &[SplitLaneInput<'_>],
        max_budget: usize,
        prefill_wave_ns: Option<u64>,
        require_packed_grammar_mask: bool,
        verify_wave_duration_for: impl Fn(&SplitVerifyEntry) -> Option<u64>,
    ) -> &'a SplitVerifyEntry {
        debug_assert!(!ladder.verifiers.is_empty());
        let live = lanes.len();
        let (cand_buf, rung_count) = collect_candidate_verifiers_with_grammar(
            &ladder.verifiers,
            live,
            max_budget,
            require_packed_grammar_mask,
        );
        let candidates = &cand_buf[..rung_count];
        if live == 0 || rung_count == 1 {
            return candidates[0];
        }
        let total_ceiling: usize = lanes.iter().fold(0usize, |acc, l| {
            let max_avail = l.confidence.len().min(MAX_CALIBRATION_DRAFTS);
            acc.saturating_add(l.ceiling.clamp(1, max_avail + 1))
        });
        if total_ceiling <= candidates[0].packed_token_capacity {
            return candidates[0];
        }

        let mut packeds = [0usize; MAX_DP_EP_SPLIT_RUNGS];
        for (idx, cand) in candidates.iter().enumerate() {
            packeds[idx] = cand.packed_token_capacity;
        }
        let (expected_at, delta_e) = self.causal_rung_matrix(lanes, &packeds[..rung_count]);

        let cold_causal_step = |start_u: usize| -> usize {
            let mut u = start_u;
            while u + 1 < rung_count && packeds[u] < total_ceiling {
                let p_u = packeds[u].min(total_ceiling);
                let p_next = packeds[u + 1].min(total_ceiling);
                let added = p_next.saturating_sub(p_u);
                if added == 0 {
                    break;
                }
                let marginal = delta_e[dp_ep_split_pair_index(u, u + 1)] / (added as f64);
                if marginal >= f64::from(COLD_USEFUL_SURVIVAL_THRESHOLD) {
                    u += 1;
                } else {
                    break;
                }
            }
            u
        };

        let Some(prefill_ns) = prefill_wave_ns.filter(|&ns| ns > 0) else {
            return candidates[cold_causal_step(0)];
        };

        let mut measured_ns = [None::<u64>; MAX_DP_EP_SPLIT_RUNGS];
        let mut cal_indices = [0usize; MAX_DP_EP_SPLIT_RUNGS];
        let mut cal_len = 0usize;
        for idx in 0..rung_count {
            if let Some(ns) = verify_wave_duration_for(candidates[idx]).filter(|&ns| ns > 0) {
                measured_ns[idx] = Some(ns);
                cal_indices[cal_len] = idx;
                cal_len += 1;
            }
        }
        if cal_len == 0 {
            return candidates[cold_causal_step(0)];
        }

        // Step ascending through measured rungs (`\mathcal{F}_{P_u}`-measurable at every rung):
        // upgrade `u -> next_cal` only while some wider measured rung `v > u` strictly improves
        // calibrated `expected_tokens / max(verify_ns, prefill_ns)`.
        let mut chosen_pos = 0usize;
        while chosen_pos < cal_len {
            let u = cal_indices[chosen_pos];
            if chosen_pos + 1 >= cal_len || packeds[u] >= total_ceiling {
                break;
            }
            let verify_u = measured_ns[u].unwrap();
            let m_u = verify_u.max(prefill_ns) as f64;
            let e_u = expected_at[u];
            let mut upgrade = false;
            for &v in &cal_indices[(chosen_pos + 1)..cal_len] {
                let verify_v = measured_ns[v].unwrap();
                let m_v = verify_v.max(prefill_ns) as f64;
                let gain = delta_e[dp_ep_split_pair_index(u, v)];
                let improves = if m_v <= m_u {
                    gain > f64::EPSILON
                } else {
                    gain * m_u > e_u * (m_v - m_u)
                };
                if improves {
                    upgrade = true;
                    break;
                }
            }
            if upgrade {
                chosen_pos += 1;
            } else {
                break;
            }
        }

        let u = cal_indices[chosen_pos];
        let verify_u = measured_ns[u].unwrap();
        if packeds[u] < total_ceiling {
            // 1. Free-draft probing behind a long sibling prefill: if the chosen measured rung
            //    finishes strictly before `prefill_ns`, calibrate the smallest unmeasured wider
            //    rung that adds positive causal expected drafts (depends solely on `\mathcal{F}_{P_u}`).
            if verify_u < prefill_ns {
                for probe in (u + 1)..rung_count {
                    if measured_ns[probe].is_some() || packeds[probe - 1] >= total_ceiling {
                        continue;
                    }
                    if delta_e[dp_ep_split_pair_index(u, probe)] > f64::EPSILON {
                        return candidates[probe];
                    }
                }
            } else if chosen_pos + 1 == cal_len && u + 1 < rung_count && measured_ns[u + 1].is_none()
            {
                // 2. If `u` is the widest measured rung and the immediate unmeasured successor
                //    still clears the calibrated useful-survival threshold under `\mathcal{F}_{P_u}`,
                //    probe it once so a faster/wider throughput-optimal rung is never permanently
                //    hidden behind an incomplete measurement table.
                let p_u = packeds[u].min(total_ceiling);
                let p_next = packeds[u + 1].min(total_ceiling);
                let added = p_next.saturating_sub(p_u);
                if added > 0
                    && delta_e[dp_ep_split_pair_index(u, u + 1)] / (added as f64)
                        >= f64::from(COLD_USEFUL_SURVIVAL_THRESHOLD)
                {
                    return candidates[u + 1];
                }
            }
        }
        candidates[u]
    }

    fn hetero_prestage_key(
        ladder: &SplitLadder,
        verify_budget: usize,
        prefill_floor_ns: Option<u64>,
        require_packed_grammar_mask: bool,
    ) -> HeteroPrestageKey {
        let floor_bucket = prefill_floor_ns.map_or(0, |ns| {
            (ns / HETERO_PREFILL_FLOOR_BUCKET_NS).saturating_add(1)
        });
        (
            ladder.batch_capacity,
            ladder.token_capacity,
            ladder.draft_tokens,
            verify_budget,
            floor_bucket,
            require_packed_grammar_mask,
        )
    }

    /// Predicts a coverage-safe `HeteroSplit` Phase-2 verifier before Phase 1 finishes so
    /// unmasked ranks can overlap `retarget_split_verify + commit + pack` inside Phase-1 GPU
    /// shadow. Returns `Some((entry, needs_retrospective_audit))`:
    /// - Single eligible rung or host ceiling-capped waves return `(candidates[0], false)` —
    ///   provably identical to [`Self::choose_hetero_verify_entry_causal_for_grammar`], including
    ///   restricting candidate election to binding verifiers when `require_packed_grammar_mask`
    ///   is `true` and at least one eligible verifier binds `packed_grammar_mask`.
    /// - Multi-rung waves return `(entry, true)` once the causal midpoint selector has settled on
    ///   `entry` for [`HETERO_PRESTAGE_WARMUP_STREAK`] consecutive waves under the same
    ///   `(batch, width, drafts, verify_budget, prefill_floor_bucket, require_packed_grammar_mask)`,
    ///   bounded by periodic midpoint refresh every [`HETERO_PRESTAGE_AUDIT_INTERVAL`] waves and
    ///   immediate 1-wave fallback upon any retrospective causal disagreement.
    #[cfg(test)]
    pub(crate) fn predict_hetero_prestage<'a>(
        &mut self,
        ladder: &'a SplitLadder,
        live_lanes: usize,
        total_ceiling: usize,
        verify_budget: usize,
        prefill_floor_ns: Option<u64>,
    ) -> Option<(&'a SplitVerifyEntry, bool)> {
        self.predict_hetero_prestage_for_grammar(
            ladder,
            live_lanes,
            total_ceiling,
            verify_budget,
            prefill_floor_ns,
            false,
        )
    }

    /// Predicts a `HeteroSplit` verifier rung before Phase-1 completion.
    ///
    /// Matches `collect_candidate_verifiers_with_grammar`'s binding preference (`prefer_binding`:
    /// restrict to `binds_packed_grammar_mask` rungs whenever at least one is eligible inside
    /// `live_lanes..=verify_budget`), while returning `None` (deferring to midpoint sync) when no
    /// verifier is eligible in `live_lanes..=verify_budget` instead of falling back to
    /// `verifiers[0]`.
    pub(crate) fn predict_hetero_prestage_for_grammar<'a>(
        &mut self,
        ladder: &'a SplitLadder,
        live_lanes: usize,
        total_ceiling: usize,
        verify_budget: usize,
        prefill_floor_ns: Option<u64>,
        require_packed_grammar_mask: bool,
    ) -> Option<(&'a SplitVerifyEntry, bool)> {
        if live_lanes == 0 || ladder.verifiers.is_empty() {
            return None;
        }
        let prefer_binding = require_packed_grammar_mask
            && ladder.verifiers.iter().any(|entry| {
                entry.binds_packed_grammar_mask
                    && entry.packed_token_capacity >= live_lanes
                    && entry.packed_token_capacity <= verify_budget
            });
        let mut eligible = ladder.verifiers.iter().filter(|entry| {
            entry.packed_token_capacity >= live_lanes
                && entry.packed_token_capacity <= verify_budget
                && (!prefer_binding || entry.binds_packed_grammar_mask)
        });
        let first = eligible.next()?;
        let second = eligible.next();
        if second.is_none() || total_ceiling <= first.packed_token_capacity {
            return Some((first, false));
        }
        let key = Self::hetero_prestage_key(
            ladder,
            verify_budget,
            prefill_floor_ns,
            require_packed_grammar_mask,
        );
        let state = self.hetero_prestage.get_mut(&key)?;
        if state.pending_disagreement || state.streak < HETERO_PRESTAGE_WARMUP_STREAK {
            return None;
        }
        if state.prestaged_since_audit >= HETERO_PRESTAGE_AUDIT_INTERVAL {
            state.prestaged_since_audit = 0;
            return None;
        }
        let target_packed = state.packed;
        let Some(chosen) = ladder
            .verifiers
            .iter()
            .filter(|entry| {
                entry.packed_token_capacity >= live_lanes
                    && entry.packed_token_capacity <= verify_budget
                    && (!prefer_binding || entry.binds_packed_grammar_mask)
            })
            .take(MAX_DP_EP_SPLIT_RUNGS)
            .find(|entry| entry.packed_token_capacity == target_packed)
        else {
            *state = HeteroPrestageEntry::default();
            return None;
        };
        state.prestaged_since_audit = state.prestaged_since_audit.saturating_add(1);
        Some((chosen, true))
    }

    /// Invalidates any settled `HeteroSplit` pre-staging entry for `(ladder, verify_budget,
    /// prefill_floor_ns, require_packed_grammar_mask)` (for example when the causal selector
    /// falls through to the demand fallback).
    #[cfg(test)]
    pub(crate) fn invalidate_hetero_prestage(
        &mut self,
        ladder: &SplitLadder,
        verify_budget: usize,
        prefill_floor_ns: Option<u64>,
    ) {
        self.invalidate_hetero_prestage_for_grammar(ladder, verify_budget, prefill_floor_ns, false);
    }

    pub(crate) fn invalidate_hetero_prestage_for_grammar(
        &mut self,
        ladder: &SplitLadder,
        verify_budget: usize,
        prefill_floor_ns: Option<u64>,
        require_packed_grammar_mask: bool,
    ) {
        let key = Self::hetero_prestage_key(
            ladder,
            verify_budget,
            prefill_floor_ns,
            require_packed_grammar_mask,
        );
        self.hetero_prestage.remove(&key);
    }

    /// Clears all settled `HeteroSplit` pre-staging state across Narrow↔Wide mode transitions.
    pub(crate) fn clear_hetero_prestage(&mut self) {
        self.hetero_prestage.clear();
    }

    /// Records a causal midpoint `HeteroSplit` verifier election to warm up or maintain settled
    /// multi-rung shadow pre-staging.
    #[cfg(test)]
    pub(crate) fn observe_hetero_midpoint(
        &mut self,
        ladder: &SplitLadder,
        verify_budget: usize,
        prefill_floor_ns: Option<u64>,
        chosen_packed: usize,
    ) {
        self.observe_hetero_midpoint_for_grammar(
            ladder,
            verify_budget,
            prefill_floor_ns,
            false,
            chosen_packed,
        );
    }

    pub(crate) fn observe_hetero_midpoint_for_grammar(
        &mut self,
        ladder: &SplitLadder,
        verify_budget: usize,
        prefill_floor_ns: Option<u64>,
        require_packed_grammar_mask: bool,
        chosen_packed: usize,
    ) {
        let key = Self::hetero_prestage_key(
            ladder,
            verify_budget,
            prefill_floor_ns,
            require_packed_grammar_mask,
        );
        if !self.hetero_prestage.contains_key(&key)
            && self.hetero_prestage.len() >= MAX_HETERO_PRESTAGE_ENTRIES
            && let Some(evict_key) = self
                .hetero_prestage
                .iter()
                .min_by_key(|&(&k, e)| (!e.pending_disagreement, e.streak, k))
                .map(|(&k, _)| k)
        {
            self.hetero_prestage.remove(&evict_key);
        }
        let state = self.hetero_prestage.entry(key).or_default();
        state.pending_disagreement = false;
        state.prestaged_since_audit = 0;
        if state.packed == chosen_packed {
            state.streak = state
                .streak
                .saturating_add(1)
                .min(HETERO_PRESTAGE_WARMUP_STREAK);
        } else {
            state.packed = chosen_packed;
            state.streak = 1;
        }
    }

    /// Retrospectively audits a shadow-prestaged multi-rung `HeteroSplit` wave against Phase 1's
    /// actual `proposal_confidence` on the exact same causal makespan basis as
    /// [`Self::choose_hetero_verify_entry_causal_for_grammar`]. Any disagreement immediately resets
    /// stability so the next wave re-elects at the midpoint (1-wave drift recovery). Returns
    /// `true` when the retrospective causal choice agreed with `chosen_packed`.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe_hetero_prestage_retrospective(
        &mut self,
        ladder: &SplitLadder,
        lanes: &[SplitLaneInput<'_>],
        verify_budget: usize,
        prefill_floor_ns: Option<u64>,
        prefill_wave_ns: Option<u64>,
        chosen_packed: usize,
        verify_wave_duration_for: impl Fn(&SplitVerifyEntry) -> Option<u64>,
    ) -> bool {
        self.observe_hetero_prestage_retrospective_for_grammar(
            ladder,
            lanes,
            verify_budget,
            prefill_floor_ns,
            prefill_wave_ns,
            chosen_packed,
            false,
            verify_wave_duration_for,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe_hetero_prestage_retrospective_for_grammar(
        &mut self,
        ladder: &SplitLadder,
        lanes: &[SplitLaneInput<'_>],
        verify_budget: usize,
        prefill_floor_ns: Option<u64>,
        prefill_wave_ns: Option<u64>,
        chosen_packed: usize,
        require_packed_grammar_mask: bool,
        verify_wave_duration_for: impl Fn(&SplitVerifyEntry) -> Option<u64>,
    ) -> bool {
        let retro = self.choose_hetero_verify_entry_causal_for_grammar(
            ladder,
            lanes,
            verify_budget,
            prefill_wave_ns,
            require_packed_grammar_mask,
            verify_wave_duration_for,
        );
        if retro.packed_token_capacity != chosen_packed {
            let key = Self::hetero_prestage_key(
                ladder,
                verify_budget,
                prefill_floor_ns,
                require_packed_grammar_mask,
            );
            if let Some(state) = self.hetero_prestage.get_mut(&key) {
                state.pending_disagreement = true;
                state.streak = 0;
                state.prestaged_since_audit = 0;
            }
            return false;
        }
        true
    }

    /// Folds one completed split round's wall timing, emitted tokens, and verified per-lane
    /// acceptance outcomes into online confidence calibration and local timing estimates.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe_round(
        &mut self,
        is_narrow: bool,
        batch: usize,
        token_capacity: usize,
        draft_tokens: usize,
        packed: usize,
        total_us: u64,
        steady: bool,
        emitted: usize,
        outcomes: &[SplitLaneOutcome<'_>],
    ) {
        let total_us = total_us.max(1);
        let ladder_key = (is_narrow, batch, token_capacity, draft_tokens);
        let was_refresh =
            batch > 0 && packed > 0 && self.pending_refresh.get(&ladder_key) == Some(&packed);
        if was_refresh {
            // Clear pending_refresh even on non-steady rounds so a later ordinary steady
            // round at the same packed width is never misclassified as a refresh probe.
            self.pending_refresh.remove(&ladder_key);
        }
        if steady && batch > 0 && packed > 0 {
            let rung_key = (is_narrow, batch, token_capacity, draft_tokens, packed);
            let rt = self.round_us.entry(rung_key).or_default();
            if was_refresh {
                // A periodic refresh arrives after >= 64 steps; decay stale sample weight so
                // a fresh measurement immediately reflects timing drift (80% fresh, 20% prior).
                rt.weight = rt.weight.min(0.25);
            }
            rt.observe(total_us);
            self.rates
                .entry(ladder_key)
                .or_insert(LocalRateEstimate {
                    tokens: emitted as f64 * 4.0,
                    micros: total_us as f64 * 4.0,
                })
                .observe(emitted, total_us);
            if !outcomes.is_empty() {
                self.avg_lanes
                    .entry(ladder_key)
                    .or_default()
                    .observe(outcomes.len() as u64);
            }
            let step_entry = self.ladder_steps.entry(ladder_key).or_insert(0);
            *step_entry = step_entry.saturating_add(1);
            let now_step = *step_entry;
            self.rung_last_step.insert(rung_key, now_step);
            let rung_rate = self
                .rung_rates
                .entry(rung_key)
                .or_insert(LocalRateEstimate {
                    tokens: 0.0,
                    micros: 0.0,
                });
            if was_refresh {
                // On a periodic refresh after >= 64 steps, evaluate dominance on the fresh
                // sample so a slow prior regime's large `micros` cannot outweigh a faster
                // current regime in the ratio `tokens / micros`.
                rung_rate.tokens = emitted as f64;
                rung_rate.micros = total_us as f64;
            } else {
                rung_rate.tokens = rung_rate.tokens * 0.5 + emitted as f64;
                rung_rate.micros = rung_rate.micros * 0.5 + total_us as f64;
            }
            let measured_rate = rung_rate.rate();
            if was_refresh {
                let best_rate = self
                    .rung_rates
                    .iter()
                    .filter(|((n, b, w, d, _), r)| {
                        (*n, *b, *w, *d) == ladder_key && r.micros > 1.0
                    })
                    .map(|(_, r)| r.rate())
                    .fold(0.0f64, f64::max);
                let shift = self.rung_backoff.entry(rung_key).or_insert(0);
                if best_rate > 0.0
                    && measured_rate < LOCAL_SPLIT_DOMINATED_RUNG_RATE_RATIO * best_rate
                {
                    *shift = shift
                        .saturating_add(1)
                        .min(LOCAL_SPLIT_MAX_REFRESH_BACKOFF_SHIFT);
                } else {
                    *shift = 0;
                }
            }
        }
        let max_conf_d = outcomes
            .iter()
            .map(|o| o.confidence.len())
            .max()
            .unwrap_or(0)
            .min(MAX_CALIBRATION_DRAFTS);
        let max_d = outcomes
            .iter()
            .map(|o| o.offered.min(o.confidence.len()))
            .max()
            .unwrap_or(0)
            .min(MAX_CALIBRATION_DRAFTS);
        let cap_d = max_conf_d.max(max_d);
        if cap_d == 0 {
            return;
        }
        self.ensure_population(cap_d);

        let mut pop_actual = [0.0f64; INLINE_CAUSAL_DEPTHS];
        let mut pop_pred = [0.0f64; INLINE_CAUSAL_DEPTHS];
        let mut pop_count = [0usize; INLINE_CAUSAL_DEPTHS];
        let mut pop_conf = [0.0f64; INLINE_CAUSAL_DEPTHS];
        let mut pop_conf_count = [0usize; INLINE_CAUSAL_DEPTHS];
        let mut pop_cond = [[0.0f64; COND_CONF_BINS]; INLINE_CAUSAL_DEPTHS];
        let mut pop_cond_count = [[0usize; COND_CONF_BINS]; INLINE_CAUSAL_DEPTHS];
        let mut pop_actual_heap: Vec<f64> = Vec::new();
        let mut pop_pred_heap: Vec<f64> = Vec::new();
        let mut pop_count_heap: Vec<usize> = Vec::new();
        let mut pop_conf_heap: Vec<f64> = Vec::new();
        let mut pop_conf_count_heap: Vec<usize> = Vec::new();
        let mut pop_cond_heap: Vec<[f64; COND_CONF_BINS]> = Vec::new();
        let mut pop_cond_count_heap: Vec<[usize; COND_CONF_BINS]> = Vec::new();
        let use_heap = cap_d > INLINE_CAUSAL_DEPTHS;
        if use_heap {
            pop_actual_heap.resize(cap_d, 0.0);
            pop_pred_heap.resize(cap_d, 0.0);
            pop_count_heap.resize(cap_d, 0);
            pop_conf_heap.resize(cap_d, 0.0);
            pop_conf_count_heap.resize(cap_d, 0);
            pop_cond_heap.resize(cap_d, [0.0; COND_CONF_BINS]);
            pop_cond_count_heap.resize(cap_d, [0; COND_CONF_BINS]);
        }

        for outcome in outcomes {
            let conf_len = outcome.confidence.len().min(MAX_CALIBRATION_DRAFTS);
            let mut prev_clamped = 0.0f64;
            for d in 0..conf_len {
                let clamped = sanitized_conf(outcome.confidence[d]);
                if use_heap {
                    pop_conf_heap[d] += clamped;
                    pop_conf_count_heap[d] += 1;
                    if d > 0 {
                        let b = conf_bin(prev_clamped);
                        pop_cond_heap[d][b] += clamped;
                        pop_cond_count_heap[d][b] += 1;
                    }
                } else {
                    pop_conf[d] += clamped;
                    pop_conf_count[d] += 1;
                    if d > 0 {
                        let b = conf_bin(prev_clamped);
                        pop_cond[d][b] += clamped;
                        pop_cond_count[d][b] += 1;
                    }
                }
                prev_clamped = clamped;
            }
            let verified = outcome.offered.min(conf_len);
            if verified == 0 {
                continue;
            }
            self.observe_slot_depths(
                outcome.slot,
                outcome.generation,
                verified,
                outcome.confidence,
                outcome.survival,
                outcome.accepted,
                |d, actual, raw| {
                    if use_heap {
                        pop_actual_heap[d] += actual;
                        pop_pred_heap[d] += raw;
                        pop_count_heap[d] += 1;
                    } else {
                        pop_actual[d] += actual;
                        pop_pred[d] += raw;
                        pop_count[d] += 1;
                    }
                },
            );
        }

        for d in 0..cap_d {
            let (actual_sum, pred_sum, count, conf_sum, conf_count) = if use_heap {
                (
                    pop_actual_heap[d],
                    pop_pred_heap[d],
                    pop_count_heap[d],
                    pop_conf_heap[d],
                    pop_conf_count_heap[d],
                )
            } else {
                (
                    pop_actual[d],
                    pop_pred[d],
                    pop_count[d],
                    pop_conf[d],
                    pop_conf_count[d],
                )
            };
            if count > 0 {
                self.population[d].observe(
                    actual_sum / count as f64,
                    pred_sum / count as f64,
                    POP_CAL_DECAY,
                );
            }
            if conf_count > 0 {
                self.conf_prior[d].observe(conf_sum / conf_count as f64, POP_CAL_DECAY);
            }
            if d > 0 {
                let (cond_sums, cond_counts) = if use_heap {
                    (pop_cond_heap[d], pop_cond_count_heap[d])
                } else {
                    (pop_cond[d], pop_cond_count[d])
                };
                for b in 0..COND_CONF_BINS {
                    if cond_counts[b] > 0 {
                        self.cond_conf[d][b]
                            .observe(cond_sums[b] / cond_counts[b] as f64, POP_CAL_DECAY);
                    }
                }
            }
        }
        self.refresh_cached_tables(cap_d);
    }
}

/// One phase-2 verification graph within a split speculative ladder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SplitVerifyEntry {
    pub graph_index: usize,
    pub packed_token_capacity: usize,
    pub binds_packed_grammar_mask: bool,
}

/// Paired phase-1 proposal graph and sorted phase-2 verification graphs for one
/// `(is_narrow, batch_capacity, token_capacity, draft_tokens)` speculative family.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SplitLadder {
    pub is_narrow: bool,
    pub batch_capacity: usize,
    pub token_capacity: usize,
    pub draft_tokens: usize,
    pub proposal_graph: usize,
    /// Sorted strictly ascending by `packed_token_capacity`.
    pub verifiers: Vec<SplitVerifyEntry>,
}

/// Manifest-derived catalog of split speculative ladders and optional packed grammar storage.
#[derive(Clone, Debug, Default)]
pub(crate) struct SplitCatalog {
    ladders: Vec<SplitLadder>,
    packed_grammar: Option<PackedGrammarLayout>,
}

impl SplitCatalog {
    /// Enumerates every paired `(SplitProposal, Vec<SplitVerify>)` ladder declared by `manifest`
    /// across both wide (`is_narrow = false`) and narrow (`is_narrow = true`) families.
    pub fn from_manifest(manifest: &ExecutionManifest) -> Self {
        Self::build(manifest, None)
    }

    /// Enumerates split speculative ladders strictly within one graph family (`narrow = false`
    /// for wide/standard graphs or `narrow = true` for `narrow-*` graphs).
    pub fn from_manifest_family(manifest: &ExecutionManifest, narrow: bool) -> Self {
        Self::build(manifest, Some(narrow))
    }

    fn build(manifest: &ExecutionManifest, family_filter: Option<bool>) -> Self {
        let mut proposals: BTreeMap<(bool, usize, usize, usize), usize> = BTreeMap::new();
        let mut verifiers: BTreeMap<(bool, usize, usize, usize), Vec<SplitVerifyEntry>> =
            BTreeMap::new();
        for (index, graph) in manifest.graphs.iter().enumerate() {
            let is_narrow = graph.is_narrow();
            if family_filter.is_some_and(|want| want != is_narrow) {
                continue;
            }
            let key = (
                is_narrow,
                graph.batch_capacity,
                graph.token_capacity,
                graph.draft_tokens,
            );
            match manifest.speculative_role(graph) {
                Some(SpeculativeRole::SplitProposal) => {
                    proposals.entry(key).or_insert(index);
                }
                Some(SpeculativeRole::SplitVerify) => {
                    let binds_packed_grammar_mask = graph
                        .input_bindings
                        .iter()
                        .any(|binding| binding.buffer_name == "packed_grammar_mask");
                    verifiers.entry(key).or_default().push(SplitVerifyEntry {
                        graph_index: index,
                        packed_token_capacity: graph.packed_token_capacity,
                        binds_packed_grammar_mask,
                    });
                }
                _ => {}
            }
        }
        let mut ladders = Vec::new();
        for (key, proposal_graph) in proposals {
            let Some(mut entries) = verifiers.remove(&key) else {
                continue;
            };
            entries.sort_by_key(|entry| entry.packed_token_capacity);
            entries.dedup_by_key(|entry| entry.packed_token_capacity);
            if !entries.is_empty() {
                ladders.push(SplitLadder {
                    is_narrow: key.0,
                    batch_capacity: key.1,
                    token_capacity: key.2,
                    draft_tokens: key.3,
                    proposal_graph,
                    verifiers: entries,
                });
            }
        }
        let has_bound_packed_grammar = ladders.iter().any(|ladder| {
            ladder
                .verifiers
                .iter()
                .any(|entry| entry.binds_packed_grammar_mask)
        });
        let packed_grammar = if has_bound_packed_grammar {
            manifest.packed_grammar_layout()
        } else {
            None
        };
        Self {
            ladders,
            packed_grammar,
        }
    }

    pub fn ladder(
        &self,
        is_narrow: bool,
        batch_capacity: usize,
        token_capacity: usize,
        draft_tokens: usize,
    ) -> Option<&SplitLadder> {
        self.ladders.iter().find(|ladder| {
            ladder.is_narrow == is_narrow
                && ladder.batch_capacity == batch_capacity
                && ladder.token_capacity == token_capacity
                && ladder.draft_tokens == draft_tokens
        })
    }

    pub fn packed_grammar_layout(&self) -> Option<PackedGrammarLayout> {
        self.packed_grammar
    }

    /// Returns `(batch, drafts, width, packed, grammar_width)` for every split verification graph
    /// in this catalog that explicitly binds `packed_grammar_mask`.
    ///
    /// Production schedulers construct family-scoped catalogs via [`Self::from_manifest_family`]
    /// so Wide and Narrow schedules register their binding shapes independently.
    pub fn packed_grammar_shapes(&self) -> Vec<(usize, usize, usize, usize, usize)> {
        let Some(layout) = self.packed_grammar else {
            return Vec::new();
        };
        let mut shapes = Vec::new();
        for ladder in &self.ladders {
            let grammar_width = layout.width.min(ladder.token_capacity);
            if grammar_width <= 1 {
                continue;
            }
            for entry in &ladder.verifiers {
                if entry.binds_packed_grammar_mask {
                    shapes.push((
                        ladder.batch_capacity,
                        ladder.draft_tokens,
                        ladder.token_capacity,
                        entry.packed_token_capacity,
                        grammar_width,
                    ));
                }
            }
        }
        shapes
    }

    /// Maximum effective per-lane packed-grammar verification width across all binding split
    /// ladders in `is_narrow`, matching [`Self::packed_grammar_shapes`] and
    /// `RequestScheduler::speculative_tokens_for_shape` (`layout.width.min(width).min(drafts + 1)`).
    /// Returns `0` when no verifier in the family binds `packed_grammar_mask`.
    pub fn max_packed_grammar_width_for_family(&self, is_narrow: bool) -> usize {
        let Some(layout) = self.packed_grammar else {
            return 0;
        };
        self.ladders
            .iter()
            .filter(|ladder| {
                ladder.is_narrow == is_narrow
                    && ladder
                        .verifiers
                        .iter()
                        .any(|entry| entry.binds_packed_grammar_mask)
            })
            .map(|ladder| {
                layout
                    .width
                    .min(ladder.token_capacity)
                    .min(ladder.draft_tokens.saturating_add(1))
            })
            .max()
            .unwrap_or(0)
    }

    /// Maximum effective per-lane packed-grammar verification width across any binding split
    /// ladder in either family (Wide or Narrow). Returns `0` when no verifier binds
    /// `packed_grammar_mask`. Production DP-EP paths use [`Self::max_packed_grammar_width_for_family`]
    /// so Wide and Narrow ladders stay family-isolated.
    #[cfg(test)]
    pub fn max_packed_grammar_width(&self) -> usize {
        self.max_packed_grammar_width_for_family(false)
            .max(self.max_packed_grammar_width_for_family(true))
    }

    #[cfg(test)]
    pub fn packed_grammar_width(&self) -> usize {
        self.packed_grammar.map_or(0, |layout| layout.width)
    }

    #[cfg(test)]
    pub fn packed_grammar_width_for_family(&self, is_narrow: bool) -> usize {
        let Some(layout) = self.packed_grammar else {
            return 0;
        };
        let bound = self.ladders.iter().any(|ladder| {
            ladder.is_narrow == is_narrow
                && ladder
                    .verifiers
                    .iter()
                    .any(|entry| entry.binds_packed_grammar_mask)
        });
        if bound { layout.width } else { 0 }
    }
}

/// Computes cumulative per-position prefix survival probabilities across all active lanes,
/// sorted descending so greedy causal prefix allocation for any budget `P` simply sums the
/// top `P - live_lanes` values.
fn sorted_prefix_survivals(
    confidence: &[Vec<f32>],
    lane_ceilings: &[usize],
    draft_tokens: usize,
) -> Vec<f32> {
    let mut survivals = Vec::with_capacity(lane_ceilings.len().saturating_mul(draft_tokens));
    for (row, &ceiling) in lane_ceilings.iter().enumerate() {
        let max_drafts = ceiling.saturating_sub(1).min(draft_tokens);
        let Some(conf_row) = confidence.get(row) else {
            continue;
        };
        let mut cumulative = 1.0_f32;
        for &raw in conf_row.iter().take(max_drafts) {
            let p = if raw.is_finite() {
                raw.clamp(0.0, 1.0)
            } else {
                0.0
            };
            cumulative *= p;
            survivals.push(cumulative);
        }
    }
    survivals.sort_by(|a, b| b.total_cmp(a));
    survivals
}

/// Number of packed verification rows demanded by a rank's active lanes under cold
/// round-`t` confidence (base rows plus useful speculative prefixes above threshold).
///
/// Cumulative survival products are monotonically non-increasing along each lane, so
/// counting entries `>= COLD_USEFUL_SURVIVAL_THRESHOLD` completes in a single
/// zero-allocation `O(lanes * useful)` pass with early break instead of materializing
/// and sorting all `lanes * draft_tokens` survival products.
pub(crate) fn demanded_verify_tokens(
    confidence: &[Vec<f32>],
    lane_ceilings: &[usize],
    draft_tokens: usize,
) -> usize {
    let live = lane_ceilings.len();
    if live == 0 {
        return 0;
    }
    let mut useful_drafts = 0usize;
    for (row, &ceiling) in lane_ceilings.iter().enumerate() {
        let max_drafts = ceiling.saturating_sub(1).min(draft_tokens);
        let Some(conf_row) = confidence.get(row) else {
            continue;
        };
        let mut cumulative = 1.0_f32;
        for &raw in conf_row.iter().take(max_drafts) {
            let p = if raw.is_finite() {
                raw.clamp(0.0, 1.0)
            } else {
                0.0
            };
            cumulative *= p;
            if cumulative >= COLD_USEFUL_SURVIVAL_THRESHOLD {
                useful_drafts += 1;
            } else {
                break;
            }
        }
    }
    live.saturating_add(useful_drafts)
}

/// Chooses the phase-2 verification graph from `ladder` given round-`t` proposal confidence,
/// active lane token ceilings, an upper packed-token budget `max_budget`, and measured
/// verifier durations (in nanoseconds, `None` or `Some(0)` when unmeasured).
///
/// When every eligible verifier in the ladder has a positive measured duration, selects the
/// rate-optimal verifier maximizing expected committed tokens per nanosecond (tie-breaking
/// toward smaller packed capacity). Otherwise picks the tightest verifier covering the
/// useful confidence prefix demand.
pub(crate) fn select_verify_entry<'a>(
    ladder: &'a SplitLadder,
    confidence: &[Vec<f32>],
    lane_ceilings: &[usize],
    max_budget: usize,
    duration_for: impl Fn(usize) -> Option<u64>,
) -> &'a SplitVerifyEntry {
    debug_assert!(!ladder.verifiers.is_empty());
    let eligible: Vec<&SplitVerifyEntry> = ladder
        .verifiers
        .iter()
        .filter(|entry| entry.packed_token_capacity <= max_budget)
        .collect();
    let candidates = if eligible.is_empty() {
        vec![&ladder.verifiers[0]]
    } else {
        eligible
    };
    let live = lane_ceilings.len();
    if live == 0 || candidates.len() == 1 {
        return candidates[0];
    }

    let survivals = sorted_prefix_survivals(confidence, lane_ceilings, ladder.draft_tokens);
    let max_possible = live.saturating_add(survivals.len());
    let mut prefix_sums = Vec::with_capacity(survivals.len() + 1);
    prefix_sums.push(0.0_f64);
    for &p in &survivals {
        let last = *prefix_sums.last().unwrap();
        prefix_sums.push(last + f64::from(p));
    }

    let measured: Vec<(&SplitVerifyEntry, u64)> = candidates
        .iter()
        .copied()
        .filter_map(|entry| {
            duration_for(entry.packed_token_capacity)
                .filter(|&ns| ns > 0)
                .map(|ns| (entry, ns))
        })
        .collect();
    if measured.len() == candidates.len() {
        let mut best = candidates[0];
        let mut best_rate = -1.0_f64;
        for (entry, ns) in measured {
            let extra = entry
                .packed_token_capacity
                .min(max_possible)
                .saturating_sub(live);
            let expected_tokens = live as f64 + prefix_sums[extra];
            let rate = expected_tokens / (ns as f64);
            if rate > best_rate
                || ((rate - best_rate).abs() <= f64::EPSILON
                    && entry.packed_token_capacity < best.packed_token_capacity)
            {
                best_rate = rate;
                best = entry;
            }
        }
        return best;
    }

    let useful = live
        + survivals
            .iter()
            .take_while(|&&p| p >= COLD_USEFUL_SURVIVAL_THRESHOLD)
            .count();
    let target = useful.min(max_possible);
    candidates
        .iter()
        .copied()
        .find(|entry| entry.packed_token_capacity >= target)
        .unwrap_or_else(|| *candidates.last().unwrap())
}

/// Selects a Phase-2 verifier entry inside a `HeteroSplit` wave by maximizing expected emitted
/// tokens per total wave makespan `max(verify_wave_ns(v), prefill_wave_ns)` over measured
/// eligible verifiers (`live <= packed_token_capacity <= max_budget`).
///
/// - When `prefill_wave_ns` is `None` or `0` (sibling prefill duration unmeasured), falls back
///   directly to the cold useful-survival selector (`select_verify_entry(..., |_| None)`).
/// - If the cold useful-survival baseline (`cold_entry`) has not yet been measured, returns
///   `cold_entry` once so the fleet calibrates its duration.
/// - Otherwise evaluates every measured eligible verifier (`verify_wave_ns > 0`), choosing the
///   highest `expected_tokens / max(verify_wave_ns, prefill_wave_ns)` (ties favor smaller
///   `packed_token_capacity`).
/// - If the best measured verifier finishes strictly faster than `prefill_wave_ns`, probes the
///   smallest unmeasured eligible verifier above it that strictly increases `expected_tokens`
///   so free drafts hidden behind long sibling prefills are harvested once calibrated.
#[cfg(test)]
pub(crate) fn select_hetero_verify_entry<'a>(
    ladder: &'a SplitLadder,
    confidence: &[Vec<f32>],
    lane_ceilings: &[usize],
    max_budget: usize,
    prefill_wave_ns: Option<u64>,
    verify_wave_duration_for: impl Fn(&SplitVerifyEntry) -> Option<u64>,
) -> &'a SplitVerifyEntry {
    let cold_entry = select_verify_entry(ladder, confidence, lane_ceilings, max_budget, |_| None);
    let Some(prefill_ns) = prefill_wave_ns.filter(|&ns| ns > 0) else {
        return cold_entry;
    };
    let live = lane_ceilings.len();
    if live == 0 {
        return cold_entry;
    }
    let eligible: Vec<&SplitVerifyEntry> = ladder
        .verifiers
        .iter()
        .filter(|entry| {
            entry.packed_token_capacity >= live && entry.packed_token_capacity <= max_budget
        })
        .collect();
    if eligible.len() <= 1 {
        return eligible.first().copied().unwrap_or(cold_entry);
    }
    if cold_entry.packed_token_capacity >= live
        && verify_wave_duration_for(cold_entry)
            .filter(|&ns| ns > 0)
            .is_none()
    {
        return cold_entry;
    }

    let survivals = sorted_prefix_survivals(confidence, lane_ceilings, ladder.draft_tokens);
    let max_possible = live.saturating_add(survivals.len());
    let mut prefix_sums = Vec::with_capacity(survivals.len() + 1);
    prefix_sums.push(0.0_f64);
    for &p in &survivals {
        let last = *prefix_sums.last().unwrap();
        prefix_sums.push(last + f64::from(p));
    }
    let expected_for = |entry: &SplitVerifyEntry| -> f64 {
        let extra = entry
            .packed_token_capacity
            .min(max_possible)
            .saturating_sub(live);
        live as f64 + prefix_sums[extra]
    };

    let mut best: Option<(&SplitVerifyEntry, u64, f64, f64)> = None;
    for &entry in &eligible {
        let Some(verify_ns) = verify_wave_duration_for(entry).filter(|&ns| ns > 0) else {
            continue;
        };
        let expected = expected_for(entry);
        let makespan_ns = verify_ns.max(prefill_ns);
        let rate = expected / (makespan_ns as f64);
        let replace = match best {
            None => true,
            Some((best_entry, _, _, best_rate)) => {
                rate > best_rate
                    || ((rate - best_rate).abs() <= f64::EPSILON
                        && entry.packed_token_capacity < best_entry.packed_token_capacity)
            }
        };
        if replace {
            best = Some((entry, verify_ns, expected, rate));
        }
    }

    let Some((best_entry, best_verify_ns, best_expected, _)) = best else {
        return cold_entry;
    };
    if best_verify_ns < prefill_ns
        && let Some(&probe) = eligible.iter().find(|&&entry| {
            entry.packed_token_capacity > best_entry.packed_token_capacity
                && verify_wave_duration_for(entry)
                    .filter(|&ns| ns > 0)
                    .is_none()
                && expected_for(entry) > best_expected + f64::EPSILON
        })
    {
        return probe;
    }
    best_entry
}

/// Adds phase-1 split proposal execution time onto phase-2 verification timing so scheduler
/// cost models learn the combined round cost.
pub(crate) fn merge_phase_timing(verify: &mut ExecutionTiming, proposal: ExecutionTiming) {
    for (dst, src) in verify.gpu_ns.iter_mut().zip(proposal.gpu_ns) {
        match (*dst, src) {
            (Some(v), Some(p)) => *dst = Some(v.saturating_add(p)),
            (None, Some(p)) => *dst = Some(p),
            _ => {}
        }
    }
    verify.wall_ns = verify.wall_ns.saturating_add(proposal.wall_ns);
}

/// Fills one active lane's `packed_grammar_mask` row (`layout.width * layout.mask_words` i32s)
/// from either a stateful `RequestGrammar` matcher or a single-step `one_shot_mask` admission
/// (zero-padding contract-valid padded layouts where `layout.mask_words > mask.len()` and
/// allowing all tokens `-1` on subsequent speculative draft positions).
pub(crate) fn fill_packed_grammar_for_lane(
    layout: PackedGrammarLayout,
    grammar: Option<&mut crate::grammar::RequestGrammar>,
    admission_mask: Option<&[i32]>,
    draft_row: &[i32],
    prefix_limit: usize,
    out: &mut [i32],
) -> Result<()> {
    if let Some(grammar) = grammar {
        grammar.fill_packed_masks(
            draft_row,
            prefix_limit,
            layout.width,
            layout.mask_words,
            out,
        )?;
        return Ok(());
    }
    if let Some(mask) = admission_mask {
        if layout.width == 0
            || mask.len() > layout.mask_words
            || out.len() != layout.width * layout.mask_words
        {
            return Err("one-shot grammar mask exceeds packed grammar layout".into());
        }
        out[..mask.len()].copy_from_slice(mask);
        out[mask.len()..layout.mask_words].fill(0);
        out[layout.mask_words..].fill(-1);
        return Ok(());
    }
    Err("grammar-constrained active lane lacks a grammar matcher".into())
}

/// Fills only the active positions `0..valid_positions` (`1..=prefix_limit.min(layout.width)`)
/// of one constrained lane into `out[..valid_positions * layout.mask_words]`, returning
/// `valid_positions`. Omitted trailing positions `valid_positions..layout.width` are implicitly
/// neutral all-ones (`-1i32`).
pub(crate) fn fill_packed_grammar_active_for_lane(
    layout: PackedGrammarLayout,
    grammar: Option<&mut crate::grammar::RequestGrammar>,
    admission_mask: Option<&[i32]>,
    draft_row: &[i32],
    prefix_limit: usize,
    out: &mut [i32],
) -> Result<usize> {
    if let Some(grammar) = grammar {
        return grammar.fill_packed_masks_active(
            draft_row,
            prefix_limit,
            layout.width,
            layout.mask_words,
            out,
        );
    }
    if let Some(mask) = admission_mask {
        let limit = prefix_limit.min(layout.width).max(1);
        if layout.width == 0
            || mask.len() > layout.mask_words
            || out.len() < limit.saturating_mul(layout.mask_words)
            || out.len() > layout.width.saturating_mul(layout.mask_words)
        {
            return Err("one-shot grammar mask exceeds packed grammar layout".into());
        }
        out[..mask.len()].copy_from_slice(mask);
        out[mask.len()..layout.mask_words].fill(0);
        return Ok(1);
    }
    Err("grammar-constrained active lane lacks a grammar matcher".into())
}

/// Minimum constrained active lanes in a single DP-EP split wave before fanning out
/// `fill_packed_masks_active` across the persistent packed-grammar worker pool.
const PARALLEL_PACKED_GRAMMAR_MIN_LANES: usize = 4;
/// Maximum worker threads in the lazily initialized packed-grammar pool per process for
/// midpoint `packed_grammar_mask` generation.
const PARALLEL_PACKED_GRAMMAR_MAX_WORKERS: usize = 4;

/// Effective per-lane packed grammar verification width for `step`, shared between
/// [`PackedGrammarScratch`] and fallback [`build_packed_grammar_buffers`] so both builders clamp
/// out-of-contract `lane.tokens` identically.
#[inline]
pub(crate) fn effective_packed_grammar_step_width(
    layout: PackedGrammarLayout,
    step: &ScheduledStep,
) -> usize {
    if step.token_capacity > 0 {
        layout.width.min(step.token_capacity)
    } else {
        layout.width
    }
}

/// Computes the symmetric worker count for packed-grammar fan-out given active lane count and
/// available worker threads (returns `1` when below `PARALLEL_PACKED_GRAMMAR_MIN_LANES` or when
/// fewer than 2 workers can each hold at least 2 lanes).
#[inline]
fn packed_grammar_worker_count(job_count: usize, available_threads: usize) -> usize {
    if job_count < PARALLEL_PACKED_GRAMMAR_MIN_LANES {
        return 1;
    }
    available_threads
        .min(PARALLEL_PACKED_GRAMMAR_MAX_WORKERS)
        .min(job_count / 2)
        .max(1)
}

/// Resolves `(pool, workers)` only when `job_count >= PARALLEL_PACKED_GRAMMAR_MIN_LANES`,
/// preserving lazy rayon pool initialization so narrow (`1..=3` constrained lane) waves stay
/// strictly serial without spawning OS worker threads.
#[inline]
fn try_packed_grammar_pool_for_jobs<'a, F>(
    job_count: usize,
    get_pool: F,
) -> Option<(&'a rayon::ThreadPool, usize)>
where
    F: FnOnce() -> Option<&'a rayon::ThreadPool>,
{
    if job_count < PARALLEL_PACKED_GRAMMAR_MIN_LANES {
        return None;
    }
    get_pool().and_then(|pool| {
        let workers = packed_grammar_worker_count(job_count, pool.current_num_threads());
        (workers >= 2).then_some((pool, workers))
    })
}

#[cfg(test)]
std::thread_local! {
    static PACKED_GRAMMAR_POOL_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn packed_grammar_pool_lookup_count() -> usize {
    PACKED_GRAMMAR_POOL_LOOKUPS.with(std::cell::Cell::get)
}

/// Lazily initialized bounded `rayon::ThreadPool` for midpoint packed-grammar mask generation,
/// eliminating per-wave OS `pthread_create`/`pthread_join` overhead on constrained C16..C2048
/// waves without spawning any threads on unmasked workloads or single-core hosts.
fn packed_grammar_pool() -> Option<&'static rayon::ThreadPool> {
    #[cfg(test)]
    PACKED_GRAMMAR_POOL_LOOKUPS.with(|count| count.set(count.get() + 1));
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .min(PARALLEL_PACKED_GRAMMAR_MAX_WORKERS);
        if threads < 2 {
            return None;
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("flare-packed-grammar-{i}"))
            .build()
            .ok()
    })
    .as_ref()
}

/// Reusable per-rank flat staging scratch for active-prefix `packed_grammar_mask` generation,
/// eliminating per-round `batch × width × mask_words` heap allocations and neutral tail fills.
#[derive(Default)]
pub(crate) struct PackedGrammarScratch {
    words: Vec<i32>,
    /// `(submission_row, word_offset, active_word_len)`
    spans: Vec<(usize, usize, usize)>,
    slot_to_job: Vec<Option<usize>>,
    /// Reusable dirty-slot list cleared by `SlotMapGuard::drop` so constrained waves avoid
    /// per-round heap allocations while preserving exact reset on early error or unwind.
    dirty_slots: Vec<usize>,
    /// Reusable `(submission_row, slot, word_offset, limit)` metadata staging buffer, avoiding
    /// a per-wave heap allocation across constrained decode waves.
    job_meta: Vec<(usize, usize, usize, usize)>,
}

impl PackedGrammarScratch {
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.spans.clear();
    }

    pub(crate) fn borrow_rows(&self) -> Vec<PackedGrammarRow<'_>> {
        self.spans
            .iter()
            .map(|&(row, offset, len)| PackedGrammarRow {
                row,
                mask: &self.words[offset..offset + len],
            })
            .collect()
    }

    /// Computes active-prefix packed grammar slices for all grammar-constrained lanes in `step`,
    /// reusing internal word capacity across rounds and fanning out wide constrained waves
    /// (`>= 4` constrained lanes) across the persistent packed-grammar worker pool.
    #[cfg(test)]
    pub(crate) fn build_active<'a, I>(
        &mut self,
        layout: PackedGrammarLayout,
        step: &ScheduledStep,
        drafts: &[Vec<i32>],
        admissions: &[Option<Admission>],
        grammars_by_slot: I,
    ) -> Result<()>
    where
        I: IntoIterator<Item = (usize, Option<&'a mut crate::grammar::RequestGrammar>)>,
    {
        self.build_active_with_optional_drafts(
            layout,
            step,
            Some(drafts),
            admissions,
            grammars_by_slot,
        )
    }

    /// Test-only helper running the exact same [`Self::build_active`] pipeline while dispatching
    /// parallel waves via per-wave `std::thread::scope` instead of `packed_grammar_pool()` so
    /// A/B/B/A microbenchmarks compare pool vs scoped-thread dispatch strictly like-for-like.
    #[cfg(test)]
    pub(crate) fn build_active_with_scoped_threads<'a, I>(
        &mut self,
        layout: PackedGrammarLayout,
        step: &ScheduledStep,
        drafts: &[Vec<i32>],
        admissions: &[Option<Admission>],
        grammars_by_slot: I,
    ) -> Result<()>
    where
        I: IntoIterator<Item = (usize, Option<&'a mut crate::grammar::RequestGrammar>)>,
    {
        self.build_active_with_optional_drafts_dispatch(
            layout,
            step,
            Some(drafts),
            admissions,
            grammars_by_slot,
            false,
        )
    }

    /// Like [`Self::build_active`], allowing `drafts = None` when every grammar-constrained lane
    /// in `step` is provably draft-independent (`limit <= 1` or one-shot `admission_mask` with no
    /// streaming `RequestGrammar`). Any draft-dependent lane with `drafts = None` fails closed.
    pub(crate) fn build_active_with_optional_drafts<'a, I>(
        &mut self,
        layout: PackedGrammarLayout,
        step: &ScheduledStep,
        drafts: Option<&[Vec<i32>]>,
        admissions: &[Option<Admission>],
        grammars_by_slot: I,
    ) -> Result<()>
    where
        I: IntoIterator<Item = (usize, Option<&'a mut crate::grammar::RequestGrammar>)>,
    {
        self.build_active_with_optional_drafts_dispatch(
            layout,
            step,
            drafts,
            admissions,
            grammars_by_slot,
            true,
        )
    }

    fn build_active_with_optional_drafts_dispatch<'a, I>(
        &mut self,
        layout: PackedGrammarLayout,
        step: &ScheduledStep,
        drafts: Option<&[Vec<i32>]>,
        admissions: &[Option<Admission>],
        grammars_by_slot: I,
        use_pool: bool,
    ) -> Result<()>
    where
        I: IntoIterator<Item = (usize, Option<&'a mut crate::grammar::RequestGrammar>)>,
    {
        /// Guarantees every populated `slot_to_job` entry is reset to `None` on every exit
        /// path (success, error, or panic), reusing `dirty_slots` capacity across waves so
        /// unconstrained waves skip zero-filling the entire slot table while keeping stale slot
        /// entries impossible.
        struct SlotMapGuard<'s> {
            slot_to_job: &'s mut Vec<Option<usize>>,
            dirty_slots: &'s mut Vec<usize>,
        }

        impl<'s> SlotMapGuard<'s> {
            fn new(
                slot_to_job: &'s mut Vec<Option<usize>>,
                dirty_slots: &'s mut Vec<usize>,
            ) -> Self {
                debug_assert!(slot_to_job.iter().all(Option::is_none));
                debug_assert!(dirty_slots.is_empty());
                Self {
                    slot_to_job,
                    dirty_slots,
                }
            }

            fn set(&mut self, slot: usize, job_idx: usize) {
                if slot >= self.slot_to_job.len() {
                    self.slot_to_job.resize(slot + 1, None);
                }
                if self.slot_to_job[slot].is_none() {
                    self.dirty_slots.push(slot);
                }
                self.slot_to_job[slot] = Some(job_idx);
            }
        }

        impl Drop for SlotMapGuard<'_> {
            fn drop(&mut self) {
                for &slot in self.dirty_slots.iter() {
                    self.slot_to_job[slot] = None;
                }
                self.dirty_slots.clear();
            }
        }

        self.spans.clear();
        self.job_meta.clear();
        let step_width = effective_packed_grammar_step_width(layout, step);
        let mut slot_guard = SlotMapGuard::new(&mut self.slot_to_job, &mut self.dirty_slots);
        let mut total_words = 0usize;
        for (row, lane) in step.lanes.iter().enumerate() {
            let slot = lane.request.slot as usize;
            let Some(_admission_mask) = admissions
                .get(slot)
                .and_then(Option::as_ref)
                .and_then(|admission| admission.grammar.mask())
            else {
                continue;
            };
            if let Some(rows) = drafts
                && rows.get(row).is_none()
            {
                return Err("split proposal drafts do not cover active lane row".into());
            }
            let limit = lane.tokens.min(step_width).max(1);
            let slice_words = limit
                .checked_mul(layout.mask_words)
                .ok_or("packed grammar mask row extent overflow")?;
            let offset = total_words;
            total_words = total_words
                .checked_add(slice_words)
                .ok_or("packed grammar scratch extent overflow")?;
            let job_idx = self.job_meta.len();
            slot_guard.set(slot, job_idx);
            self.job_meta.push((row, slot, offset, limit));
        }
        if self.job_meta.is_empty() {
            return Ok(());
        }
        if self.words.len() < total_words {
            self.words.resize(total_words, 0);
        }

        struct Job<'a, 'b> {
            row: usize,
            offset: usize,
            limit: usize,
            draft_row: &'b [i32],
            admission_mask: Option<&'b [i32]>,
            grammar: Option<&'a mut crate::grammar::RequestGrammar>,
            out: &'b mut [i32],
            result: Result<usize>,
        }

        let mut jobs: Vec<Job<'a, '_>> = Vec::with_capacity(self.job_meta.len());
        let mut rest = &mut self.words[..total_words];
        for &(row, slot, offset, limit) in &self.job_meta {
            let slice_words = limit * layout.mask_words;
            let (out, tail) = rest.split_at_mut(slice_words);
            rest = tail;
            let draft_row: &[i32] = match drafts {
                Some(rows) => rows[row].as_slice(),
                None => &[],
            };
            let admission_mask = admissions[slot]
                .as_ref()
                .and_then(|admission| admission.grammar.mask());
            jobs.push(Job {
                row,
                offset,
                limit,
                draft_row,
                admission_mask,
                grammar: None,
                out,
                result: Ok(0),
            });
        }
        for (slot, grammar) in grammars_by_slot {
            if let Some(Some(job_idx)) = slot_guard.slot_to_job.get(slot).copied() {
                jobs[job_idx].grammar = grammar;
            }
        }
        drop(slot_guard);
        if drafts.is_none()
            && jobs
                .iter()
                .any(|job| job.limit > 1 && job.grammar.is_some())
        {
            return Err("DP-EP split proposal completion lacks packed_grammar_drafts".into());
        }

        if use_pool {
            let parallel_pool = try_packed_grammar_pool_for_jobs(jobs.len(), packed_grammar_pool);

            if let Some((pool, workers)) = parallel_pool {
                let chunk = jobs.len().div_ceil(workers);
                pool.install(|| {
                    jobs.par_chunks_mut(chunk).for_each(|job_chunk| {
                        for job in job_chunk {
                            job.result = fill_packed_grammar_active_for_lane(
                                layout,
                                job.grammar.as_deref_mut(),
                                job.admission_mask,
                                job.draft_row,
                                job.limit,
                                job.out,
                            );
                        }
                    });
                });
            } else {
                for job in &mut jobs {
                    job.result = fill_packed_grammar_active_for_lane(
                        layout,
                        job.grammar.as_deref_mut(),
                        job.admission_mask,
                        job.draft_row,
                        job.limit,
                        job.out,
                    );
                }
            }
        } else {
            let workers = if jobs.len() >= PARALLEL_PACKED_GRAMMAR_MIN_LANES {
                let available_threads = packed_grammar_pool().map_or_else(
                    || {
                        std::thread::available_parallelism()
                            .map(std::num::NonZeroUsize::get)
                            .unwrap_or(1)
                    },
                    |pool| pool.current_num_threads(),
                );
                packed_grammar_worker_count(jobs.len(), available_threads)
            } else {
                1
            };
            if workers >= 2 {
                let chunk = jobs.len().div_ceil(workers);
                std::thread::scope(|scope| {
                    for job_chunk in jobs.chunks_mut(chunk) {
                        scope.spawn(move || {
                            for job in job_chunk {
                                job.result = fill_packed_grammar_active_for_lane(
                                    layout,
                                    job.grammar.as_deref_mut(),
                                    job.admission_mask,
                                    job.draft_row,
                                    job.limit,
                                    job.out,
                                );
                            }
                        });
                    }
                });
            } else {
                for job in &mut jobs {
                    job.result = fill_packed_grammar_active_for_lane(
                        layout,
                        job.grammar.as_deref_mut(),
                        job.admission_mask,
                        job.draft_row,
                        job.limit,
                        job.out,
                    );
                }
            }
        }

        self.spans.reserve(jobs.len());
        for job in jobs {
            let valid_positions = job.result?;
            self.spans
                .push((job.row, job.offset, valid_positions * layout.mask_words));
        }
        Ok(())
    }
}

/// Computes per-position `packed_grammar_mask` buffers for every active lane in `step` that
/// enforces a grammar mask on device.
pub(crate) fn build_packed_grammar_buffers<F>(
    layout: PackedGrammarLayout,
    step: &ScheduledStep,
    drafts: &[Vec<i32>],
    admissions: &[Option<Admission>],
    mut fill_slot: F,
) -> Result<Vec<(usize, Vec<i32>)>>
where
    F: FnMut(usize, &[i32], usize, &mut [i32]) -> Result<()>,
{
    let row_words = layout
        .width
        .checked_mul(layout.mask_words)
        .ok_or("packed grammar mask row extent overflow")?;
    let step_width = effective_packed_grammar_step_width(layout, step);
    let mut rows = Vec::new();
    for (row, lane) in step.lanes.iter().enumerate() {
        let slot = lane.request.slot as usize;
        if !admissions
            .get(slot)
            .and_then(Option::as_ref)
            .is_some_and(|admission| admission.grammar.mask().is_some())
        {
            continue;
        }
        let draft_row = drafts
            .get(row)
            .ok_or("split proposal drafts do not cover active lane row")?;
        let mut mask = vec![0i32; row_words];
        let limit = lane.tokens.min(step_width).max(1);
        fill_slot(slot, draft_row, limit, &mut mask)?;
        rows.push((row, mask));
    }
    Ok(rows)
}

/// Borrows owned `(row, mask)` pairs as [`PackedGrammarRow`] slices for input staging.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn borrow_packed_grammar_rows(rows: &[(usize, Vec<i32>)]) -> Vec<PackedGrammarRow<'_>> {
    rows.iter()
        .map(|(row, mask)| PackedGrammarRow {
            row: *row,
            mask: mask.as_slice(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        execution::{BufferDescriptor, Dtype, GraphDescriptor, GraphKind, InputBinding},
        model::{AdmissionGrammar, PromptData, SamplingParameters},
        scheduler::{RequestHandle, ScheduledLane},
    };

    fn verify_entry(
        graph_index: usize,
        packed_token_capacity: usize,
        binds_mask: bool,
    ) -> SplitVerifyEntry {
        SplitVerifyEntry {
            graph_index,
            packed_token_capacity,
            binds_packed_grammar_mask: binds_mask,
        }
    }

    #[test]
    fn select_verify_cold_picks_tightest_budget_covering_useful_prefixes() {
        let ladder = SplitLadder {
            is_narrow: false,
            batch_capacity: 1,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: 0,
            verifiers: vec![
                verify_entry(1, 2, true),
                verify_entry(2, 4, true),
                verify_entry(3, 8, true),
            ],
        };
        // Low confidence: only draft 0 above 0.25 -> live(1) + 1 = 2 -> P=2.
        let low = vec![vec![0.8, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1]];
        assert_eq!(
            select_verify_entry(&ladder, &low, &[8], usize::MAX, |_| None).packed_token_capacity,
            2
        );
        // Medium confidence: drafts 0,1,2 survive above 0.25 -> live(1) + 3 = 4 -> P=4.
        let mid = vec![vec![0.9, 0.9, 0.8, 0.1, 0.1, 0.1, 0.1]];
        assert_eq!(
            select_verify_entry(&ladder, &mid, &[8], usize::MAX, |_| None).packed_token_capacity,
            4
        );
        // High confidence: all 7 drafts survive above 0.25 -> live(1) + 7 = 8 -> P=8.
        let high = vec![vec![0.95; 7]];
        assert_eq!(
            select_verify_entry(&ladder, &high, &[8], usize::MAX, |_| None).packed_token_capacity,
            8
        );
        // Budget cap respected.
        assert_eq!(
            select_verify_entry(&ladder, &high, &[8], 4, |_| None).packed_token_capacity,
            4
        );
        // Zero live rows always chooses smallest verifier.
        assert_eq!(
            select_verify_entry(&ladder, &high, &[], usize::MAX, |_| None).packed_token_capacity,
            2
        );
    }

    #[test]
    fn select_verify_warm_picks_rate_optimal_verifier() {
        let ladder = SplitLadder {
            is_narrow: false,
            batch_capacity: 1,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: 0,
            verifiers: vec![
                verify_entry(1, 2, true),
                verify_entry(2, 4, true),
                verify_entry(3, 8, true),
            ],
        };
        // Marginal cumulative survivals: [0.9, 0.81, 0.729, 0.0729, ...]
        // E(2) = 1.9, E(4) = 3.439, E(8) ~ 3.52
        let conf = vec![vec![0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1]];
        // Durations: P=2 -> 1000ns (rate 1.9e-3), P=4 -> 1100ns (rate 3.13e-3), P=8 -> 1500ns (rate 2.35e-3)
        let chosen = select_verify_entry(&ladder, &conf, &[8], usize::MAX, |p| match p {
            2 => Some(1000),
            4 => Some(1100),
            8 => Some(1500),
            _ => None,
        });
        assert_eq!(chosen.packed_token_capacity, 4);
    }

    #[test]
    fn select_hetero_verify_entry_prefers_short_makespan_and_harvests_free_long_prefill_drafts() {
        let ladder = SplitLadder {
            is_narrow: false,
            batch_capacity: 64,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: 0,
            verifiers: vec![
                verify_entry(1, 64, true),
                verify_entry(2, 109, true),
                verify_entry(3, 182, true),
                verify_entry(4, 395, true),
                verify_entry(5, 512, true),
            ],
        };
        // 64 lanes with 5 drafts surviving above 0.25 (cold useful count = 64 + 320 = 384 -> P=395),
        // plus 2 deeper low-probability drafts (depths 5..7) so P=512 adds positive expected tokens.
        // Marginal gain from P=182 -> P=395 is small compared to jumping from 90 ms to 145 ms.
        let confidence = vec![vec![0.92, 0.85, 0.55, 0.35, 0.28, 0.10, 0.05]; 64];
        let ceilings = vec![8; 64];

        // 1. Unmeasured sibling prefill (`None` or `Some(0)`) falls back to cold useful-survival (P=395).
        assert_eq!(
            select_hetero_verify_entry(&ladder, &confidence, &ceilings, 512, None, |_| Some(100))
                .packed_token_capacity,
            395
        );
        assert_eq!(
            select_hetero_verify_entry(&ladder, &confidence, &ceilings, 512, Some(0), |_| Some(100))
                .packed_token_capacity,
            395
        );

        // 2. Partial-measured ladder (P=64 and P=512 unmeasured, P=109/182/395 measured):
        //    Behind a SHORT sibling suffix prefill (62 ms wave), P=182 (90 ms) beats P=395 (145 ms)
        //    on expected_tokens / max(verify_ns, prefill_ns) and does NOT probe P=512.
        let partial_times = |entry: &SplitVerifyEntry| match entry.packed_token_capacity {
            109 => Some(70_000_000),
            182 => Some(90_000_000),
            395 => Some(145_000_000),
            _ => None,
        };
        assert_eq!(
            select_hetero_verify_entry(
                &ladder,
                &confidence,
                &ceilings,
                512,
                Some(62_000_000),
                partial_times,
            )
            .packed_token_capacity,
            182
        );

        // 3. Behind a LONG sibling prefill (185 ms wave), P=395 (145 ms < 185 ms) beats P=182,
        //    and because P=395 finishes strictly before 185 ms while P=512 is unmeasured and adds
        //    positive expected drafts, it probes P=512 once.
        assert_eq!(
            select_hetero_verify_entry(
                &ladder,
                &confidence,
                &ceilings,
                512,
                Some(185_000_000),
                partial_times,
            )
            .packed_token_capacity,
            512
        );

        // 4. Once P=512 is measured at 170 ms (<= 185 ms), P=512 wins permanently behind the 185 ms
        //    long prefill, while P=182 still wins behind the 62 ms short prefill.
        let full_times = |entry: &SplitVerifyEntry| match entry.packed_token_capacity {
            109 => Some(70_000_000),
            182 => Some(90_000_000),
            395 => Some(145_000_000),
            512 => Some(170_000_000),
            _ => None,
        };
        assert_eq!(
            select_hetero_verify_entry(
                &ladder,
                &confidence,
                &ceilings,
                512,
                Some(185_000_000),
                full_times,
            )
            .packed_token_capacity,
            512
        );
        assert_eq!(
            select_hetero_verify_entry(
                &ladder,
                &confidence,
                &ceilings,
                512,
                Some(62_000_000),
                full_times,
            )
            .packed_token_capacity,
            182
        );

        // 5. If cold_entry (P=395) itself is unmeasured, select_hetero_verify_entry returns
        //    cold_entry once to calibrate it instead of ignoring it.
        let missing_cold = |entry: &SplitVerifyEntry| match entry.packed_token_capacity {
            109 => Some(70_000_000),
            182 => Some(90_000_000),
            _ => None,
        };
        assert_eq!(
            select_hetero_verify_entry(
                &ladder,
                &confidence,
                &ceilings,
                512,
                Some(62_000_000),
                missing_cold,
            )
            .packed_token_capacity,
            395
        );

        // 6. If higher unmeasured rung adds zero marginal drafts (max_possible <= 395), do not probe it.
        let capped_ceilings = vec![6; 64]; // max_possible = 64 + 64*5 = 384 <= 395
        assert_eq!(
            select_hetero_verify_entry(
                &ladder,
                &confidence,
                &capped_ceilings,
                512,
                Some(185_000_000),
                partial_times,
            )
            .packed_token_capacity,
            395
        );

        // 7. Budget cap is strictly respected.
        assert_eq!(
            select_hetero_verify_entry(
                &ladder,
                &confidence,
                &ceilings,
                182,
                Some(185_000_000),
                full_times,
            )
            .packed_token_capacity,
            182
        );
    }

    #[test]
    fn split_catalog_isolates_wide_and_narrow_ladders_and_packed_grammar() {
        let make_graph = |name: &str,
                          handle: usize,
                          packed: usize,
                          conf: usize,
                          bind_mask: bool| {
            GraphDescriptor {
                name: name.into(),
                kind: GraphKind::Speculative,
                handle,
                batch_capacity: 1,
                token_capacity: 8,
                prefill_capacity: 0,
                packed_token_capacity: packed,
                draft_tokens: 7,
                confidence_width: conf,
                sampling_mode: crate::execution::SamplingMode::General,
                estimated_duration_ns: 0,
                input_bindings: if bind_mask {
                    vec![InputBinding {
                        buffer_name: "packed_grammar_mask".into(),
                        host_offset: 0,
                        nbytes: 8 * 2 * 4,
                    }]
                } else {
                    vec![]
                },
                tuned_bindings: vec![],
            }
        };
        let mut manifest = ExecutionManifest {
            abi_version: crate::execution::ABI_VERSION,
            context: 1,
            device: 0,
            max_active: 4,
            input_frame_bytes: 16,
            async_transfer_channels: 0,
            queued_upload_module: None,
            completion_token_capacity: 8,
            async_transfers: None,
            buffers: vec![
                BufferDescriptor {
                    name: "packed_grammar_drafts".into(),
                    address: 0x1000,
                    nbytes: 4 * 7 * 4,
                    dtype: Dtype::Int32,
                    shape: vec![4, 7],
                    strides: vec![7, 1],
                },
                BufferDescriptor {
                    name: "packed_grammar_mask".into(),
                    address: 0x2000,
                    nbytes: 4 * 8 * 2 * 4,
                    dtype: Dtype::Int32,
                    shape: vec![4, 8, 2],
                    strides: vec![16, 2, 1],
                },
            ],
            graphs: vec![
                make_graph("packed-proposal1x8-drafts7", 1, 1, 7, false),
                make_graph("packed-verify1x8-drafts7-tokens8", 2, 8, 0, true),
                make_graph("packed-verify1x8-drafts7-tokens2", 3, 2, 0, true),
                make_graph("narrow-packed-proposal1x8-drafts7", 4, 1, 7, false),
                make_graph("narrow-packed-verify1x8-drafts7-tokens4", 5, 4, 0, false),
                make_graph("narrow-packed-verify1x8-drafts7-tokens8", 6, 8, 0, false),
            ],
            tuning_graphs: vec![],
            peer_copy_graphs: vec![],
            engram: None,
            offload: None,
            cache: None,
            collectives: None,
            persistent_workers: vec![],
        };
        let catalog = SplitCatalog::from_manifest(&manifest);
        assert_eq!(catalog.packed_grammar_width(), 8);
        assert_eq!(catalog.packed_grammar_width_for_family(false), 8);
        assert_eq!(catalog.packed_grammar_width_for_family(true), 0);

        let wide = catalog.ladder(false, 1, 8, 7).expect("wide ladder");
        assert!(!wide.is_narrow);
        assert_eq!(wide.proposal_graph, 0);
        assert_eq!(
            wide.verifiers
                .iter()
                .map(|v| (v.graph_index, v.packed_token_capacity, v.binds_packed_grammar_mask))
                .collect::<Vec<_>>(),
            vec![(2, 2, true), (1, 8, true)]
        );

        let narrow = catalog.ladder(true, 1, 8, 7).expect("narrow ladder");
        assert!(narrow.is_narrow);
        assert_eq!(narrow.proposal_graph, 3);
        assert_eq!(
            narrow
                .verifiers
                .iter()
                .map(|v| (v.graph_index, v.packed_token_capacity, v.binds_packed_grammar_mask))
                .collect::<Vec<_>>(),
            vec![(4, 4, false), (5, 8, false)]
        );

        // Family-scoped construction isolates packed_grammar_shapes per family.
        let wide_only = SplitCatalog::from_manifest_family(&manifest, false);
        assert_eq!(wide_only.packed_grammar_width(), 8);
        assert_eq!(
            wide_only.packed_grammar_shapes(),
            vec![(1, 7, 8, 2, 8), (1, 7, 8, 8, 8)]
        );
        assert!(wide_only.ladder(true, 1, 8, 7).is_none());

        let narrow_only = SplitCatalog::from_manifest_family(&manifest, true);
        assert_eq!(narrow_only.packed_grammar_width(), 0);
        assert!(narrow_only.packed_grammar_shapes().is_empty());
        assert!(narrow_only.ladder(false, 1, 8, 7).is_none());
        assert!(narrow_only.ladder(true, 1, 8, 7).is_some());

        // Without packed_grammar_mask bound on any verifier, packed_grammar_shapes is empty.
        for g in &mut manifest.graphs {
            g.input_bindings.clear();
        }
        let catalog_no_mask = SplitCatalog::from_manifest(&manifest);
        assert_eq!(catalog_no_mask.packed_grammar_width(), 0);
        assert!(catalog_no_mask.packed_grammar_shapes().is_empty());
        assert!(catalog_no_mask.ladder(false, 1, 8, 7).is_some());
        assert!(catalog_no_mask.ladder(true, 1, 8, 7).is_some());
    }

    #[test]
    fn build_packed_grammar_buffers_stages_only_constrained_lanes_and_merges_timing() {
        let layout = PackedGrammarLayout {
            batch_capacity: 2,
            draft_depth: 3,
            width: 4,
            mask_words: 2,
        };
        let step = ScheduledStep {
            draft_tokens: 3,
            kind: GraphKind::Speculative,
            batch_capacity: 2,
            token_capacity: 4,
            packed_token_capacity: 4,
            mixed: None,
            lanes: vec![
                ScheduledLane {
                    request: RequestHandle {
                        slot: 0,
                        generation: 1,
                    },
                    start_position: 4,
                    tokens: 4,
                },
                ScheduledLane {
                    request: RequestHandle {
                        slot: 1,
                        generation: 1,
                    },
                    start_position: 4,
                    tokens: 3,
                },
            ],
            requires_feedback: true,
        };
        let make_admission = |slot: u32, grammar: AdmissionGrammar| Admission {
            handle: RequestHandle {
                slot,
                generation: 1,
            },
            sampling: SamplingParameters::default(),
            core_parameters: Default::default(),
            max_new_tokens: 8,
            prompt: vec![1, 2, 3, 4],
            data: PromptData::default(),
            grammar,
            ignore_eos: false,
            prompt_logprobs: false,
        };
        let admissions = vec![
            Some(make_admission(0, AdmissionGrammar::Disabled)),
            Some(make_admission(1, AdmissionGrammar::Masked(vec![0x55, 0x00]))),
        ];
        let drafts = vec![vec![10, 11, 12], vec![20, 21, 22]];
        let rows = build_packed_grammar_buffers(
            layout,
            &step,
            &drafts,
            &admissions,
            |slot, draft_row, limit, out| {
                assert_eq!(slot, 1);
                assert_eq!(draft_row, &[20, 21, 22]);
                assert_eq!(limit, 3);
                out.fill(0x0f);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].0, 1);
        assert_eq!(rows[0].1, vec![0x0f; 8]);
        let borrowed = borrow_packed_grammar_rows(&rows);
        assert_eq!(borrowed.len(), 1);
        assert_eq!(borrowed[0].row, 1);
        assert_eq!(borrowed[0].mask, rows[0].1.as_slice());

        // Short draft rows fail closed for constrained lanes.
        let err = build_packed_grammar_buffers(
            layout,
            &step,
            &drafts[..1],
            &admissions,
            |_, _, _, _| Ok(()),
        )
        .unwrap_err();
        assert!(err.to_string().contains("packed") || err.to_string().contains("drafts"));

        // Timing merge adds proposal GPU + wall nanoseconds into verification timing.
        let mut verify = ExecutionTiming::default();
        verify.gpu_ns[0] = Some(200);
        verify.wall_ns = 300;
        let mut proposal = ExecutionTiming::default();
        proposal.gpu_ns[0] = Some(50);
        proposal.gpu_ns[1] = Some(75);
        proposal.wall_ns = 100;
        merge_phase_timing(&mut verify, proposal);
        assert_eq!(verify.gpu_ns[0], Some(250));
        assert_eq!(verify.gpu_ns[1], Some(75));
        assert_eq!(verify.wall_ns, 400);
    }

    #[test]
    fn causal_filtration_is_invariant_to_unadmitted_confidence() {
        let ctrl = SplitDepthController::default();
        let packeds = [3usize, 5, 8];
        // At rung u=0 (P=3), 2 lanes consume 2 base tokens + 1 draft token (lane 0 depth 0 has
        // higher confidence 0.90 vs lane 1 depth 0 = 0.60). Thus lane 0 has admitted len=2
        // (immediate frontier at depth 1) and lane 1 has admitted len=1 (immediate frontier at
        // depth 0). Any deeper un-admitted depth beyond each lane's immediate causal frontier
        // (lane 0 depths >= 2, lane 1 depths >= 1) must NOT affect expected_at[0] or
        // delta_e[0, v] for any v > 0.
        let conf_a0 = [0.90f32, 0.70, 0.10, 0.10];
        let conf_a1 = [0.60f32, 0.10, 0.10, 0.10];
        let lanes_a = [
            SplitLaneInput {
                slot: 0,
                generation: 1,
                ceiling: 5,
                confidence: &conf_a0,
            },
            SplitLaneInput {
                slot: 1,
                generation: 1,
                ceiling: 5,
                confidence: &conf_a1,
            },
        ];
        let conf_b0 = [0.90f32, 0.70, 0.99, 0.99];
        let conf_b1 = [0.60f32, 0.99, 0.99, 0.99];
        let lanes_b = [
            SplitLaneInput {
                slot: 0,
                generation: 1,
                ceiling: 5,
                confidence: &conf_b0,
            },
            SplitLaneInput {
                slot: 1,
                generation: 1,
                ceiling: 5,
                confidence: &conf_b1,
            },
        ];
        let (exp_a, de_a) = ctrl.causal_rung_matrix(&lanes_a, &packeds);
        let (exp_b, de_b) = ctrl.causal_rung_matrix(&lanes_b, &packeds);
        assert!((exp_a[0] - exp_b[0]).abs() < 1e-12);
        assert!((de_a[dp_ep_split_pair_index(0, 1)] - de_b[dp_ep_split_pair_index(0, 1)]).abs() < 1e-12);
        assert!((de_a[dp_ep_split_pair_index(0, 2)] - de_b[dp_ep_split_pair_index(0, 2)]).abs() < 1e-12);
        // Meanwhile, at rung u=2 (P=8), lane 0 depth 2 and lane 1 depth 1 ARE admitted so higher
        // confidence there strictly increases expected_at[2].
        assert!(exp_b[2] > exp_a[2]);
    }

    #[test]
    fn split_depth_controller_active_probe_escapes_cold_trap_and_selects_optimal_rung() {
        let ladder = SplitLadder {
            is_narrow: false,
            batch_capacity: 64,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: 0,
            verifiers: [65, 84, 109, 182, 305, 395, 512]
                .into_iter()
                .enumerate()
                .map(|(i, p)| SplitVerifyEntry {
                    graph_index: i + 1,
                    packed_token_capacity: p,
                    binds_packed_grammar_mask: false,
                })
                .collect(),
        };
        // 0.85^7 = 0.3206 > 0.25 cold threshold, so uncalibrated cold mode would stay trapped at
        // P=512 forever. Active 2-sample probing must measure every rung and converge on the
        // throughput-maximizing intermediate rung when wider rungs incur superlinear wall latency.
        let conf = [0.85f32; 7];
        let lanes: Vec<SplitLaneInput<'_>> = (0..64)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &conf,
            })
            .collect();
        let wall_us_for = |packed: usize| -> u64 {
            match packed {
                65 => 90_000,
                84 => 92_000,
                109 => 95_000,
                182 => 102_000,
                305 => 155_000,
                395 => 205_000,
                _ => 260_000,
            }
        };
        let mut ctrl = SplitDepthController::default();
        let mut visited = std::collections::BTreeSet::new();
        for _ in 0..(ladder.verifiers.len() * SPLIT_COST_PROBE_SAMPLES) {
            let entry = ctrl.choose_verify_entry_causal(&ladder, &lanes, usize::MAX);
            visited.insert(entry.packed_token_capacity);
            let offered_per_lane = (entry.packed_token_capacity.saturating_sub(64) / 64).min(7);
            let accepted_per_lane = ((offered_per_lane as f64) * 0.65).round() as usize;
            let outcomes: Vec<SplitLaneOutcome<'_>> = (0..64)
                .map(|slot| SplitLaneOutcome {
                    slot,
                    generation: 1,
                    offered: offered_per_lane,
                    accepted: accepted_per_lane.min(offered_per_lane),
                    confidence: &conf,
                    survival: None,
                })
                .collect();
            let emitted = 64 * (1 + accepted_per_lane.min(offered_per_lane));
            ctrl.observe_round(
                false,
                64,
                8,
                7,
                entry.packed_token_capacity,
                wall_us_for(entry.packed_token_capacity),
                true,
                emitted,
                &outcomes,
            );
        }
        assert_eq!(visited.len(), ladder.verifiers.len());
        // Steady-state causal Dinkelbach must avoid the slow 512 rung and pick an intermediate
        // rung (182) where marginal tokens/sec is highest.
        let steady = ctrl.choose_verify_entry_causal(&ladder, &lanes, usize::MAX);
        assert!(
            steady.packed_token_capacity < 395,
            "expected controller to escape P=512/395 trap, got {}",
            steady.packed_token_capacity
        );
        assert!(
            steady.packed_token_capacity >= 109,
            "expected controller to admit profitable drafts above P=65, got {}",
            steady.packed_token_capacity
        );

        // Wide steady timings must stay isolated from a Narrow ladder with identical batch/shape,
        // so Narrow begins fresh widest-first active probing instead of skipping warmup.
        let mut narrow_ladder = ladder.clone();
        narrow_ladder.is_narrow = true;
        let first_narrow = ctrl.choose_verify_entry_causal(&narrow_ladder, &lanes, usize::MAX);
        assert_eq!(
            first_narrow.packed_token_capacity, 512,
            "narrow ladder must start probing widest-first rather than reusing wide timings"
        );
    }

    #[test]
    fn split_depth_controller_calibration_tracks_slot_generation_and_resets_on_reuse() {
        let mut ctrl = SplitDepthController::default();
        let conf = [0.95f32, 0.95, 0.95];
        let lane_gen1 = [SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 4,
            confidence: &conf,
        }];
        let (baseline_exp, _) = ctrl.causal_rung_matrix(&lane_gen1, &[4]);

        // Repeatedly observe 0/3 acceptance on slot 0 generation 1 alongside healthy 3/3
        // acceptance on peer slots 1..4 so population calibration stays high while slot 0 gen 1
        // is specifically penalized.
        let mixed_outcomes = [
            SplitLaneOutcome {
                slot: 0,
                generation: 1,
                offered: 3,
                accepted: 0,
                confidence: &conf,
                survival: None,
            },
            SplitLaneOutcome {
                slot: 1,
                generation: 1,
                offered: 3,
                accepted: 3,
                confidence: &conf,
                survival: None,
            },
            SplitLaneOutcome {
                slot: 2,
                generation: 1,
                offered: 3,
                accepted: 3,
                confidence: &conf,
                survival: None,
            },
            SplitLaneOutcome {
                slot: 3,
                generation: 1,
                offered: 3,
                accepted: 3,
                confidence: &conf,
                survival: None,
            },
        ];
        for _ in 0..20 {
            ctrl.observe_round(false, 4, 4, 3, 16, 20_000, true, 13, &mixed_outcomes);
        }
        let (penalized_exp, _) = ctrl.causal_rung_matrix(&lane_gen1, &[4]);
        assert!(
            penalized_exp[0] < baseline_exp[0] * 0.5,
            "miscalibrated slot expected tokens should shrink sharply ({} vs {})",
            penalized_exp[0],
            baseline_exp[0]
        );

        // Reusing slot 0 with generation 2 must drop stale slot-0 calibration and revert toward
        // population calibration (which is much less decayed than per-slot decay).
        let lane_gen2 = [SplitLaneInput {
            slot: 0,
            generation: 2,
            ceiling: 4,
            confidence: &conf,
        }];
        let (reused_exp, _) = ctrl.causal_rung_matrix(&lane_gen2, &[4]);
        assert!(
            reused_exp[0] > penalized_exp[0],
            "reused slot generation must drop stale per-slot penalty ({} vs {})",
            reused_exp[0],
            penalized_exp[0]
        );
    }

    #[test]
    fn build_dp_ep_bid_overwide_fallback_preserves_submitted_lanes_and_caps_causal_probe() {
        let ctrl = SplitDepthController::default();
        let conf = [0.95f32; 7];
        let lanes: Vec<SplitLaneInput<'_>> = (0..4)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &conf,
            })
            .collect();
        let overwide: Vec<usize> = (0..(MAX_DP_EP_SPLIT_RUNGS + 2))
            .map(|i| 4 + i * 2)
            .collect();
        let bid = ctrl.build_dp_ep_bid(4, 8, 7, *overwide.last().unwrap(), &lanes, &overwide);
        assert!(!bid.eligible);
        assert_eq!(bid.submitted_lanes, 4);
        assert_eq!(bid.token_capacity, 8);
        assert_eq!(bid.draft_tokens, 7);

        let ladder = SplitLadder {
            is_narrow: true,
            batch_capacity: 4,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: 0,
            verifiers: overwide
                .iter()
                .enumerate()
                .map(|(i, &p)| SplitVerifyEntry {
                    graph_index: i + 1,
                    packed_token_capacity: p,
                    binds_packed_grammar_mask: false,
                })
                .collect(),
        };
        let first_probe = ctrl.choose_verify_entry_causal(&ladder, &lanes, usize::MAX);
        assert_eq!(
            first_probe.packed_token_capacity,
            overwide[MAX_DP_EP_SPLIT_RUNGS - 1],
            "probing must not visit indices >= MAX_DP_EP_SPLIT_RUNGS dropped in steady state"
        );
    }

    #[test]
    fn fill_packed_grammar_for_lane_supports_padded_one_shot_mask_and_rejects_oversized() {
        let layout = PackedGrammarLayout {
            batch_capacity: 1,
            draft_depth: 2,
            width: 3,
            mask_words: 4,
        };
        let mask = [0x00ff_00ff_u32 as i32, 0x0f0f_0f0f_u32 as i32];
        let mut out = vec![7i32; layout.width * layout.mask_words];
        fill_packed_grammar_for_lane(layout, None, Some(&mask), &[], 1, &mut out).unwrap();
        // Position 0 copies `mask` and zero-pads `mask.len()..layout.mask_words`.
        assert_eq!(&out[0..2], &mask);
        assert_eq!(&out[2..4], &[0, 0]);
        // Subsequent draft positions `1..width` stay unconstrained (`-1`).
        assert!(out[4..12].iter().all(|&w| w == -1));

        // Mask exceeding layout.mask_words or missing both grammar and mask must error.
        let too_wide = [0i32; 5];
        assert!(
            fill_packed_grammar_for_lane(layout, None, Some(&too_wide), &[], 1, &mut out).is_err()
        );
        assert!(fill_packed_grammar_for_lane(layout, None, None, &[], 1, &mut out).is_err());
    }

    #[test]
    fn conditional_confidence_is_filtration_invariant_and_tracks_correlated_regimes() {
        let mut ctrl = SplitDepthController::default();
        let high = [0.95f32; 7];
        let low = [0.18f32; 7];
        // Train strictly on completed prior rounds containing a 50/50 mixture of correlated
        // high-confidence (structured/code) and low-confidence (prose) regimes.
        for round in 0..64 {
            let (conf, accepted) = if round % 2 == 0 {
                (&high[..], 7usize)
            } else {
                (&low[..], 1usize)
            };
            ctrl.observe_round(
                false,
                1,
                8,
                7,
                8,
                10_000,
                true,
                accepted + 1,
                &[SplitLaneOutcome {
                    slot: 0,
                    generation: 1,
                    offered: 7,
                    accepted,
                    confidence: conf,
                    survival: None,
                }],
            );
        }
        // Conditional transitions separate high vs low streaks while unconditional means stay
        // near the 0.56 midpoint.
        assert!(
            ctrl.conditional_confidence(1, 0.95) > 0.85,
            "high bin must track high continuation: {}",
            ctrl.conditional_confidence(1, 0.95)
        );
        assert!(
            ctrl.conditional_confidence(1, 0.18) < 0.30,
            "low bin must track low continuation: {}",
            ctrl.conditional_confidence(1, 0.18)
        );

        // Strict causal filtration invariance at P_0 = 2 (admits depth 0, inspects immediate
        // frontier depth 1, NEVER peeks at depth 2..6): mutating confidence[2..] must yield
        // BIT-IDENTICAL expected_at[0] and delta_e(P2 -> P4, P2 -> P8).
        let packeds = [2usize, 4, 8];
        let conf_a = [0.95f32, 0.94, 0.99, 0.99, 0.99, 0.99, 0.99];
        let conf_b = [0.95f32, 0.94, 0.01, 0.01, 0.01, 0.01, 0.01];
        let lane_a = [SplitLaneInput {
            slot: 0,
            generation: 2,
            ceiling: 8,
            confidence: &conf_a,
        }];
        let lane_b = [SplitLaneInput {
            slot: 0,
            generation: 2,
            ceiling: 8,
            confidence: &conf_b,
        }];
        let (exp_a, mat_a) = ctrl.causal_rung_matrix(&lane_a, &packeds);
        let (exp_b, mat_b) = ctrl.causal_rung_matrix(&lane_b, &packeds);
        assert_eq!(exp_a[0].to_bits(), exp_b[0].to_bits());
        assert_eq!(
            mat_a[dp_ep_split_pair_index(0, 1)].to_bits(),
            mat_b[dp_ep_split_pair_index(0, 1)].to_bits(),
            "delta_e(P2 -> P4) must not depend on un-admitted confidence[2..]"
        );
        assert_eq!(
            mat_a[dp_ep_split_pair_index(0, 2)].to_bits(),
            mat_b[dp_ep_split_pair_index(0, 2)].to_bits(),
            "delta_e(P2 -> P8) must not depend on un-admitted confidence[2..]"
        );

        // Conditional lookahead distinguishes a high frontier (c1 = 0.94) from a low frontier
        // (c1 = 0.18) across the P2 -> P8 gap.
        let conf_low_frontier = [0.95f32, 0.18, 0.99, 0.99, 0.99, 0.99, 0.99];
        let lane_low = [SplitLaneInput {
            slot: 0,
            generation: 2,
            ceiling: 8,
            confidence: &conf_low_frontier,
        }];
        let (_, mat_low) = ctrl.causal_rung_matrix(&lane_low, &packeds);
        let de_high = mat_a[dp_ep_split_pair_index(0, 2)];
        let de_low = mat_low[dp_ep_split_pair_index(0, 2)];
        assert!(
            de_high > 3.5 && de_low < 1.0,
            "conditional causal forecast must separate high ({de_high:.3}) vs low ({de_low:.3}) streaks"
        );
    }

    #[test]
    fn build_dp_ep_bid_matches_full_matrix_bit_for_bit_at_c512_width() {
        let mut ctrl = SplitDepthController::default();
        let conf_hi = [0.93f32, 0.89, 0.84, 0.78, 0.72, 0.66, 0.61];
        let conf_lo = [0.55f32, 0.42, 0.35, 0.28, 0.22, 0.18, 0.15];
        // Populate both population and per-slot calibrations across 128 lanes.
        for round in 0..8 {
            let outcomes: Vec<SplitLaneOutcome<'_>> = (0..128)
                .map(|slot| SplitLaneOutcome {
                    slot,
                    generation: 1,
                    offered: 7,
                    accepted: if slot % 3 == 0 { 6 } else { (round + slot) % 5 },
                    confidence: if slot % 2 == 0 { &conf_hi } else { &conf_lo },
                    survival: None,
                })
                .collect();
            ctrl.observe_round(false, 128, 8, 7, 512, 160_000, true, 420, &outcomes);
        }
        let packeds = [129usize, 168, 218, 305, 395, 512];
        let lanes: Vec<SplitLaneInput<'_>> = (0..128)
            .map(|slot| SplitLaneInput {
                slot,
                generation: if slot % 5 == 0 { 2 } else { 1 },
                ceiling: 8,
                confidence: if slot % 2 == 0 { &conf_hi } else { &conf_lo },
            })
            .collect();
        let (_, full_delta) = ctrl.causal_rung_matrix(&lanes, &packeds);
        let bid = ctrl.build_dp_ep_bid(128, 8, 7, 512, &lanes, &packeds);
        assert_eq!(bid.first_draft_floor, 256);
        for (u, &p_u) in packeds.iter().enumerate() {
            for v in (u + 1)..packeds.len() {
                let idx = dp_ep_split_pair_index(u, v);
                if p_u >= bid.first_draft_floor {
                    assert_eq!(
                        bid.delta_e[idx].to_bits(),
                        full_delta[idx].to_bits(),
                        "eligible pair ({p_u} -> {}) must match bit-for-bit",
                        packeds[v]
                    );
                } else {
                    assert_eq!(
                        bid.delta_e[idx], 0.0,
                        "sub-floor rung {p_u} lookahead should be skipped"
                    );
                }
            }
        }
    }

    #[test]
    fn deep_draft_calibration_exceeds_old_ceiling_and_slot_prior_has_no_unit_pull() {
        let mut ctrl = SplitDepthController::default();
        // Raw confidence 0.70 per depth -> depth 4 raw cumulative product = 0.70^5 = 0.16807.
        // Realized acceptance = 7/7 (survival 1.0 at depth 4) -> true ratio ~ 5.95, so population
        // factor must climb well above the old 1.50 ceiling toward CAL_FACTOR_MAX (4.00).
        let conf = [0.70f32; 7];
        for _ in 0..40 {
            let outcome = SplitLaneOutcome {
                slot: 0,
                generation: 1,
                offered: 7,
                accepted: 7,
                confidence: &conf,
                survival: None,
            };
            ctrl.observe_round(false, 64, 8, 7, 512, 100_000, true, 8, &[outcome]);
        }
        let pop_d4 = ctrl.cached_pop_factors[4];
        assert!(
            pop_d4 > 2.5,
            "deep-draft pop calibration must exceed old 1.50 cap (got {pop_d4})"
        );

        // Observe ONE matching sample on a brand-new slot (slot 1, gen 1) with actual=1.0,
        // pred=0.16807. With DecayedRatio::ZERO (no double-counted unit prior `(1.0, 1.0)`),
        // the slot factor must stay >= pop_d4 rather than being pulled down toward 1.0.
        let fresh_outcome = SplitLaneOutcome {
            slot: 1,
            generation: 1,
            offered: 7,
            accepted: 7,
            confidence: &conf,
            survival: None,
        };
        ctrl.observe_round(false, 64, 8, 7, 512, 100_000, true, 8, &[fresh_outcome]);
        let slot1_d4 = ctrl.calibration_factor(1, 1, 4);
        assert!(
            slot1_d4 >= pop_d4,
            "fresh slot with agreeing high acceptance must not be pulled toward 1.0: slot={slot1_d4}, pop={pop_d4}"
        );

        // Verify build_dp_ep_bid populates `expected_at` matching causal_rung_matrix.
        let packeds = [128usize, 256, 512];
        let lanes = [SplitLaneInput {
            slot: 1,
            generation: 1,
            ceiling: 8,
            confidence: &conf,
        }];
        let (full_exp, _) = ctrl.causal_rung_matrix(&lanes, &packeds);
        let bid = ctrl.build_dp_ep_bid(64, 8, 7, 512, &lanes, &packeds);
        for u in 0..packeds.len() {
            assert_eq!(bid.expected_at[u].to_bits(), full_exp[u].to_bits());
        }
    }

    #[test]
    fn scheduled_narrow_choice_refreshes_stalest_rung_and_scales_partial_cohort_lambda() {
        let mut ctrl = SplitDepthController::default();
        let ladder = SplitLadder {
            is_narrow: true,
            batch_capacity: 8,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: 0,
            verifiers: vec![
                verify_entry(1, 16, false),
                verify_entry(2, 32, false),
                verify_entry(3, 64, false),
            ],
        };
        let conf_hi = [0.95f32; 7];
        let lanes: Vec<SplitLaneInput<'_>> = (0..8)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &conf_hi,
            })
            .collect();
        let outcomes: Vec<SplitLaneOutcome<'_>> = (0..8)
            .map(|slot| SplitLaneOutcome {
                slot,
                generation: 1,
                offered: 7,
                accepted: 6,
                confidence: &conf_hi,
                survival: None,
            })
            .collect();

        // Calibrate all 3 rungs: 64 is fast/high-rate (56 tok / 20ms), 16 is heavily dominated
        // (16 tok / 18ms -> 0.89 vs 2.80 tok/ms < 0.85 * best).
        for _ in 0..(3 * SPLIT_COST_PROBE_SAMPLES) {
            let entry = ctrl.choose_verify_entry_causal_scheduled(&ladder, &lanes, usize::MAX);
            let (emitted, wall_us) = match entry.packed_token_capacity {
                64 => (56, 20_000),
                32 => (30, 19_000),
                16 => (16, 18_000),
                _ => unreachable!(),
            };
            ctrl.observe_round(true, 8, 8, 7, entry.packed_token_capacity, wall_us, true, emitted, &outcomes);
        }

        // Proportional partial-cohort lambda_for: 2 active lanes on a batch-8 ladder calibrated
        // at 8 avg lanes should scale lambda to ~0.25x of full-cohort lambda.
        let full_lambda = ctrl.lambda_for(true, 8, 8, 7, 8);
        let quarter_lambda = ctrl.lambda_for(true, 8, 8, 7, 2);
        assert!(
            (quarter_lambda / full_lambda - 0.25).abs() < 0.05,
            "partial cohort lambda must scale proportionally: full={full_lambda}, quarter={quarter_lambda}"
        );

        // Run LOCAL_SPLIT_REFRESH_INTERVAL_STEPS steady exploitation calls; the 64th call must
        // trigger a strictly causal refresh of the stalest rung (not 64) before inspecting conf.
        let mut saw_refresh = None;
        for step in 1..=LOCAL_SPLIT_REFRESH_INTERVAL_STEPS {
            let entry = ctrl.choose_verify_entry_causal_scheduled(&ladder, &lanes, usize::MAX);
            if step == LOCAL_SPLIT_REFRESH_INTERVAL_STEPS {
                saw_refresh = Some(entry.packed_token_capacity);
            }
            let (emitted, wall_us) = match entry.packed_token_capacity {
                64 => (56, 20_000),
                32 => (30, 19_000),
                16 => (16, 18_000),
                _ => unreachable!(),
            };
            ctrl.observe_round(true, 8, 8, 7, entry.packed_token_capacity, wall_us, true, emitted, &outcomes);
        }
        assert!(
            matches!(saw_refresh, Some(16 | 32)),
            "64th steady step must refresh a stale non-dominant rung, got {saw_refresh:?}"
        );
        // After observing that dominated refresh outcome, its backoff shift must have incremented.
        let refreshed_p = saw_refresh.unwrap();
        assert!(
            ctrl.rung_backoff
                .get(&(true, 8, 8, 7, refreshed_p))
                .copied()
                .unwrap_or(0)
                >= 1,
            "dominated refreshed rung {refreshed_p} must increment backoff shift"
        );
    }

    /// 64-seed deterministic Monte Carlo validation of the production `SplitDepthController`,
    /// `DpEpSplitWorldController`, and `choose_verify_entry_causal_scheduled` policies across
    /// four split-speculative regimes not modeled by `scripts/scheduling_sim/`:
    /// 1. B=128 3-rung (512/768/1024) under under-confident proposals (`c_k = p^2.8`, needing
    ///    `cal_factor > 1.50`, sensitive to `CAL_FACTOR_MAX = 4.00`),
    /// 2. B=128 3-rung with mid-chain EOS censoring (matching `dp_ep_runtime.rs` `offered = accepted`
    ///    censoring on EOS, sensitive to `DpEpSplitWorldController` per-rung `yield_scale`),
    /// 3a/3b. Narrow 2-rung drift: dominated-rung refresh overhead bound and stale-rung escape,
    /// 4a/4b. Partial-cohort heterogeneous active lanes (downward and upward `lambda_for` scaling).
    #[test]
    fn split_depth_controller_64_seed_monte_carlo_validation() {
        use crate::execution::dp_ep::{DpEpSplitRankOutcome, DpEpSplitWorldController};

        struct SplitMix64(u64);
        impl SplitMix64 {
            fn next_u64(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            }
            fn next_f64(&mut self) -> f64 {
                ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
            }
        }

        // Sample true acceptance chain given per-position survival probabilities `true_p` and
        // per-lane allocated draft depth `offered` (1..=7). Returns `(accepted, emitted)`.
        fn sample_lane(rng: &mut SplitMix64, true_p: f64, offered: usize) -> (usize, usize) {
            let mut acc = 0usize;
            for _ in 0..offered {
                if rng.next_f64() < true_p {
                    acc += 1;
                } else {
                    break;
                }
            }
            (acc, 1 + acc)
        }

        const SEEDS: u64 = 64;

        // --- Regime 1: B=128 3-rung (512/768/1024), UNDER-CONFIDENT proposals ---
        // Proposal confidence is systematically under-confident (`c_k = p^2.8`, e.g. true_p ~0.88,
        // c_k ~0.70 -> cumulative survival at depth 5 is 0.53 vs raw 0.17, needing factor ~3.1 > 1.50).
        // With rung times 512=115ms, 768=132ms, 1024=145ms: P=1024 (5.34 tok/lane -> 683/145ms = 4.71
        // tok/ms/rank) clearly beats P=512 (3.34 -> 427/115ms = 3.71) and P=768 (4.55 -> 582/132ms = 4.41).
        // Under the old CAL_FACTOR_MAX=1.50 clamp, deep survival is clipped at 1.50 * 0.17 = 0.25,
        // starving P=1024 and trapping the controller on P=512/P=768.
        let packeds_128 = [512usize, 768, 1024];
        let wall_r1 = |p: usize| -> u64 {
            match p {
                512 => 115_000,
                768 => 132_000,
                1024 => 145_000,
                _ => unreachable!(),
            }
        };
        let mut r1_cand_tps = Vec::with_capacity(SEEDS as usize);
        let mut r1_oracle_tps = Vec::with_capacity(SEEDS as usize);
        let mut r1_fixed512_tps = Vec::with_capacity(SEEDS as usize);
        for seed in 0..SEEDS {
            let mut rng = SplitMix64(0x1000 + seed);
            let true_p = 0.85 + 0.05 * rng.next_f64();
            let reported_c = true_p.powf(2.8) as f32;
            let conf = [reported_c; 7];
            let mut rank_ctrls: Vec<SplitDepthController> =
                (0..4).map(|_| SplitDepthController::default()).collect();
            let mut world = DpEpSplitWorldController::new(4);
            let mut cand_tok = 0u64;
            let mut cand_us = 0u64;
            let mut oracle_tok = 0u64;
            let mut oracle_us = 0u64;
            let mut fixed_tok = 0u64;
            let mut fixed_us = 0u64;

            for step in 1..=120u64 {
                let lanes: Vec<SplitLaneInput<'_>> = (0..128)
                    .map(|slot| SplitLaneInput {
                        slot,
                        generation: 1,
                        ceiling: 8,
                        confidence: &conf,
                    })
                    .collect();
                let bids: Vec<DpEpSplitMidpointBid> = (0..4)
                    .map(|r| {
                        rank_ctrls[r].build_dp_ep_bid(128, 8, 7, 1024, &lanes, &packeds_128)
                    })
                    .collect();
                let chosen = world.elect(&bids, step);
                let offered_per_lane = ((chosen / 128).saturating_sub(1)).min(7);
                let step_wall = wall_r1(chosen);

                // Paired common-random-numbers draw for candidate, oracle (P=1024), fixed P=512.
                let mut rank_emitted = [0usize; 4];
                for r in 0..4 {
                    let mut outcomes = Vec::with_capacity(128);
                    for slot in 0..128 {
                        let (full_acc, _) = sample_lane(&mut rng, true_p, 7);
                        let c_acc = full_acc.min(offered_per_lane);
                        let o_acc = full_acc.min(7); // P=1024 -> 7 drafts/lane
                        let f_acc = full_acc.min(3); // P=512 -> 3 drafts/lane
                        rank_emitted[r] += 1 + c_acc;
                        oracle_tok += (1 + o_acc) as u64;
                        fixed_tok += (1 + f_acc) as u64;
                        outcomes.push(SplitLaneOutcome {
                            slot,
                            generation: 1,
                            offered: offered_per_lane,
                            accepted: c_acc,
                            confidence: &conf,
                            survival: None,
                        });
                    }
                    rank_ctrls[r].observe_round(
                        false,
                        128,
                        8,
                        7,
                        chosen,
                        step_wall,
                        true,
                        rank_emitted[r],
                        &outcomes,
                    );
                    world.record_outcome(
                        r,
                        DpEpSplitRankOutcome {
                            wave_step: step,
                            batch: 128,
                            token_capacity: 8,
                            draft_tokens: 7,
                            packed: chosen,
                            submitted_lanes: 128,
                            emitted_tokens: rank_emitted[r],
                            wall_us: step_wall,
                            steady: true,
                        },
                    );
                    cand_tok += rank_emitted[r] as u64;
                }
                cand_us += step_wall;
                oracle_us += wall_r1(1024);
                fixed_us += wall_r1(512);
            }
            r1_cand_tps.push(cand_tok as f64 * 1e6 / cand_us as f64);
            r1_oracle_tps.push(oracle_tok as f64 * 1e6 / oracle_us as f64);
            r1_fixed512_tps.push(fixed_tok as f64 * 1e6 / fixed_us as f64);
        }
        let r1_mean_oracle_ratio: f64 = r1_cand_tps
            .iter()
            .zip(&r1_oracle_tps)
            .map(|(c, o)| c / o)
            .sum::<f64>()
            / SEEDS as f64;
        let r1_min_oracle_ratio = r1_cand_tps
            .iter()
            .zip(&r1_oracle_tps)
            .map(|(c, o)| c / o)
            .fold(f64::INFINITY, f64::min);
        let r1_mean_vs_fixed: f64 = r1_cand_tps
            .iter()
            .zip(&r1_fixed512_tps)
            .map(|(c, f)| c / f)
            .sum::<f64>()
            / SEEDS as f64;

        // --- Regime 1b: Narrow B=32 under-confident proposals (isolates CAL_FACTOR_MAX = 4.00) ---
        // Narrow mode invokes `SplitDepthController` directly without `DpEpSplitWorldController`
        // `yield_scale`, so it isolates `CAL_FACTOR_MAX = 4.00` vs old `1.50`.
        // At `true_p = 0.92`, `reported_c = 0.72`, `0.72^4 = 0.269 > 0.25` so P=256 is probed,
        // while depth-4..7 true survival (`0.716..0.558`) needs factors `2.67..5.56` (> 1.50).
        // With P=128 @ 12ms (9.47 tok/ms) and P=256 @ 15.5ms (12.57 tok/ms, break-even ~38.5 tok):
        // `CAL_FACTOR_MAX = 4.00` predicts >48 tok and upgrades to P=256 (~0.99 oracle), while
        // `1.50` clips to ~33.7 tok and stays trapped on P=128 (~0.76 oracle).
        let r1b_ladder = SplitLadder {
            is_narrow: true,
            batch_capacity: 32,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: 0,
            verifiers: vec![verify_entry(1, 128, false), verify_entry(2, 256, false)],
        };
        let mut r1b_oracle_ratios = Vec::with_capacity(SEEDS as usize);
        for seed in 0..SEEDS {
            let mut rng = SplitMix64(0x1800 + seed);
            let mut ctrl = SplitDepthController::default();
            let mut c_tok = 0u64;
            let mut c_us = 0u64;
            let mut o_tok = 0u64;
            let mut o_us = 0u64;
            let true_p = 0.92f64;
            let conf = [0.72f32; 7];
            for _step in 1..=80u64 {
                let lanes: Vec<SplitLaneInput<'_>> = (0..32)
                    .map(|slot| SplitLaneInput {
                        slot,
                        generation: 1,
                        ceiling: 8,
                        confidence: &conf,
                    })
                    .collect();
                let entry = ctrl.choose_verify_entry_causal_scheduled(&r1b_ladder, &lanes, usize::MAX);
                let off = ((entry.packed_token_capacity / 32).saturating_sub(1)).min(7);
                let wall = if entry.packed_token_capacity == 128 { 12_000 } else { 15_500 };
                let mut emitted = 0usize;
                let mut outcomes = Vec::with_capacity(32);
                for slot in 0..32 {
                    let (full_acc, _) = sample_lane(&mut rng, true_p, 7);
                    let acc = full_acc.min(off);
                    emitted += 1 + acc;
                    o_tok += (1 + full_acc) as u64;
                    outcomes.push(SplitLaneOutcome {
                        slot,
                        generation: 1,
                        offered: off,
                        accepted: acc,
                        confidence: &conf,
                        survival: None,
                    });
                }
                ctrl.observe_round(true, 32, 8, 7, entry.packed_token_capacity, wall, true, emitted, &outcomes);
                c_tok += emitted as u64;
                c_us += wall;
                o_us += 15_500;
            }
            r1b_oracle_ratios.push((c_tok as f64 / c_us as f64) / (o_tok as f64 / o_us as f64));
        }
        let r1b_mean = r1b_oracle_ratios.iter().sum::<f64>() / SEEDS as f64;
        let r1b_min = r1b_oracle_ratios.iter().copied().fold(f64::INFINITY, f64::min);

        // --- Regime 2: B=128 3-rung with mid-chain EOS censoring (tests per-rung yield_scale) ---
        // Mirrors production `observe_split_round` (`dp_ep_runtime.rs`): when a lane hits EOS
        // mid-chain (here capped at 4 emitted tokens = 3 accepted drafts on 85% of lanes),
        // `offered` is censored to `accepted` so per-depth `SplitDepthController` calibration
        // still predicts full high-acceptance survival (`p=0.90`) on depths 4..7. Without
        // `DpEpSplitWorldController` per-rung `yield_scale`, the controller believes P=1024
        // yields ~6.0 tok/lane and wastes wall time on P=1024 (160ms); with `yield_scale`,
        // realized/predicted yield on P=768 and P=1024 drops below 1.0 and stops at P=512 (115ms).
        let wall_r2 = |p: usize| -> u64 {
            match p {
                512 => 115_000,
                768 => 136_000,
                1024 => 156_000,
                _ => unreachable!(),
            }
        };
        let mut r2_oracle_ratios = Vec::with_capacity(SEEDS as usize);
        for seed in 0..SEEDS {
            let mut rng = SplitMix64(0x2000 + seed);
            let mut rank_ctrls: Vec<SplitDepthController> =
                (0..4).map(|_| SplitDepthController::default()).collect();
            let mut world = DpEpSplitWorldController::new(4);
            let mut cand_tok = 0u64;
            let mut cand_us = 0u64;
            let mut oracle_tok = 0u64;
            let mut oracle_us = 0u64;
            let true_p = 0.90f64;
            let conf = [0.90f32; 7];
            for step in 1..=120u64 {
                let lanes: Vec<SplitLaneInput<'_>> = (0..128)
                    .map(|slot| SplitLaneInput {
                        slot,
                        generation: 1,
                        ceiling: 8,
                        confidence: &conf,
                    })
                    .collect();
                let bids: Vec<DpEpSplitMidpointBid> = (0..4)
                    .map(|r| {
                        rank_ctrls[r].build_dp_ep_bid(128, 8, 7, 1024, &lanes, &packeds_128)
                    })
                    .collect();
                let chosen = world.elect(&bids, step);
                let offered_per_lane = ((chosen / 128).saturating_sub(1)).min(7);
                let step_wall = wall_r2(chosen);
                // True oracle across {512, 768, 1024} under 85% EOS-at-3-drafts censoring is P=512.
                for r in 0..4 {
                    let mut emitted = 0usize;
                    let mut outcomes = Vec::with_capacity(128);
                    for slot in 0..128 {
                        let (full_acc, _) = sample_lane(&mut rng, true_p, 7);
                        let eos_capped = rng.next_f64() < 0.85;
                        let effective_cap = if eos_capped { 3 } else { 7 };
                        let c_acc = full_acc.min(offered_per_lane).min(effective_cap);
                        let o_acc = full_acc.min(3).min(effective_cap);
                        // Production EOS censoring: when EOS truncates mid-chain (`c_acc < offered_per_lane`
                        // due to `effective_cap`), `offered` is censored to `c_acc`.
                        let reported_offered = if eos_capped && offered_per_lane > effective_cap {
                            c_acc
                        } else {
                            offered_per_lane
                        };
                        emitted += 1 + c_acc;
                        oracle_tok += (1 + o_acc) as u64;
                        outcomes.push(SplitLaneOutcome {
                            slot,
                            generation: 1,
                            offered: reported_offered,
                            accepted: c_acc,
                            confidence: &conf,
                            survival: None,
                        });
                    }
                    rank_ctrls[r].observe_round(
                        false,
                        128,
                        8,
                        7,
                        chosen,
                        step_wall,
                        true,
                        emitted,
                        &outcomes,
                    );
                    world.record_outcome(
                        r,
                        DpEpSplitRankOutcome {
                            wave_step: step,
                            batch: 128,
                            token_capacity: 8,
                            draft_tokens: 7,
                            packed: chosen,
                            submitted_lanes: 128,
                            emitted_tokens: emitted,
                            wall_us: step_wall,
                            steady: true,
                        },
                    );
                    cand_tok += emitted as u64;
                }
                cand_us += step_wall;
                oracle_us += wall_r2(512);
            }
            r2_oracle_ratios.push(
                (cand_tok as f64 / cand_us as f64) / (oracle_tok as f64 / oracle_us as f64),
            );
        }
        let r2_mean = r2_oracle_ratios.iter().sum::<f64>() / SEEDS as f64;
        let r2_min = r2_oracle_ratios
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);

        // --- Regime 3a: Stationary/downward Narrow drift (refresh overhead bound) ---
        // Both controllers switch to P=128 on their own; verify dominated-rung backoff bounds
        // periodic refresh overhead on the non-running P=256 rung to < 2.5%.
        let narrow_ladder = SplitLadder {
            is_narrow: true,
            batch_capacity: 32,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: 0,
            verifiers: vec![verify_entry(1, 128, false), verify_entry(2, 256, false)],
        };
        let mut r3a_overhead_ratios = Vec::with_capacity(SEEDS as usize);
        for seed in 0..SEEDS {
            let mut rng = SplitMix64(0x3000 + seed);
            let mut sched = SplitDepthController::default();
            let mut unsched = SplitDepthController::default();
            let mut s_tok = 0u64;
            let mut s_us = 0u64;
            let mut u_tok = 0u64;
            let mut u_us = 0u64;
            for step in 1..=350u64 {
                let shifted = step > 80;
                let true_p = if shifted { 0.45 } else { 0.88 };
                let conf = [if shifted { 0.60f32 } else { 0.88f32 }; 7];
                let wall_for = |p: usize| -> u64 {
                    if shifted {
                        if p == 128 { 11_000 } else { 25_000 }
                    } else if p == 128 {
                        18_000
                    } else {
                        20_000
                    }
                };
                let lanes: Vec<SplitLaneInput<'_>> = (0..32)
                    .map(|slot| SplitLaneInput {
                        slot,
                        generation: 1,
                        ceiling: 8,
                        confidence: &conf,
                    })
                    .collect();
                let s_entry = sched.choose_verify_entry_causal_scheduled(
                    &narrow_ladder,
                    &lanes,
                    usize::MAX,
                );
                let u_entry = unsched.choose_verify_entry_causal(
                    &narrow_ladder,
                    &lanes,
                    usize::MAX,
                );
                let s_off = ((s_entry.packed_token_capacity / 32).saturating_sub(1)).min(7);
                let u_off = ((u_entry.packed_token_capacity / 32).saturating_sub(1)).min(7);
                let mut s_emit = 0usize;
                let mut u_emit = 0usize;
                let mut s_out = Vec::with_capacity(32);
                let mut u_out = Vec::with_capacity(32);
                for slot in 0..32 {
                    let (full_acc, _) = sample_lane(&mut rng, true_p, 7);
                    let sa = full_acc.min(s_off);
                    let ua = full_acc.min(u_off);
                    s_emit += 1 + sa;
                    u_emit += 1 + ua;
                    s_out.push(SplitLaneOutcome {
                        slot,
                        generation: 1,
                        offered: s_off,
                        accepted: sa,
                        confidence: &conf,
                        survival: None,
                    });
                    u_out.push(SplitLaneOutcome {
                        slot,
                        generation: 1,
                        offered: u_off,
                        accepted: ua,
                        confidence: &conf,
                        survival: None,
                    });
                }
                let sw = wall_for(s_entry.packed_token_capacity);
                let uw = wall_for(u_entry.packed_token_capacity);
                sched.observe_round(
                    true,
                    32,
                    8,
                    7,
                    s_entry.packed_token_capacity,
                    sw,
                    true,
                    s_emit,
                    &s_out,
                );
                unsched.observe_round(
                    true,
                    32,
                    8,
                    7,
                    u_entry.packed_token_capacity,
                    uw,
                    true,
                    u_emit,
                    &u_out,
                );
                if shifted {
                    s_tok += s_emit as u64;
                    s_us += sw;
                    u_tok += u_emit as u64;
                    u_us += uw;
                }
            }
            r3a_overhead_ratios.push((s_tok as f64 / s_us as f64) / (u_tok as f64 / u_us as f64));
        }
        let r3a_mean = r3a_overhead_ratios.iter().sum::<f64>() / SEEDS as f64;
        let r3a_min = r3a_overhead_ratios
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        assert!(
            r3a_mean >= 0.975 && r3a_min >= 0.97,
            "Regime 3a (Narrow backoff overhead bound) failed: mean={r3a_mean:.4} min={r3a_min:.4}"
        );

        // --- Regime 3b: Non-running Narrow rung recovers (stale-timing escape) ---
        // Initially P=256 is slow (34ms vs 12ms) so both lock on P=128. At step 80, P=256
        // speeds up to 14ms (e.g. thermal/contention clears) while P=128 stays 12ms at high
        // acceptance (p=0.88). Without scheduled refresh `unsched` never re-measures P=256
        // and stays trapped on P=128; `sched` refreshes P=256 and recovers full throughput.
        let mut r3b_escape_ratios = Vec::with_capacity(SEEDS as usize);
        for seed in 0..SEEDS {
            let mut rng = SplitMix64(0x4000 + seed);
            let mut sched = SplitDepthController::default();
            let mut unsched = SplitDepthController::default();
            let mut s_tok = 0u64;
            let mut s_us = 0u64;
            let mut u_tok = 0u64;
            let mut u_us = 0u64;
            let true_p = 0.88f64;
            let conf = [0.88f32; 7];
            for step in 1..=480u64 {
                let shifted = step > 80;
                let wall_for = |p: usize| -> u64 {
                    if p == 128 {
                        12_000
                    } else if shifted {
                        14_000
                    } else {
                        34_000
                    }
                };
                let lanes: Vec<SplitLaneInput<'_>> = (0..32)
                    .map(|slot| SplitLaneInput {
                        slot,
                        generation: 1,
                        ceiling: 8,
                        confidence: &conf,
                    })
                    .collect();
                let s_entry = sched.choose_verify_entry_causal_scheduled(
                    &narrow_ladder,
                    &lanes,
                    usize::MAX,
                );
                let u_entry = unsched.choose_verify_entry_causal(
                    &narrow_ladder,
                    &lanes,
                    usize::MAX,
                );
                let s_off = ((s_entry.packed_token_capacity / 32).saturating_sub(1)).min(7);
                let u_off = ((u_entry.packed_token_capacity / 32).saturating_sub(1)).min(7);
                let mut s_emit = 0usize;
                let mut u_emit = 0usize;
                let mut s_out = Vec::with_capacity(32);
                let mut u_out = Vec::with_capacity(32);
                for slot in 0..32 {
                    let (full_acc, _) = sample_lane(&mut rng, true_p, 7);
                    let sa = full_acc.min(s_off);
                    let ua = full_acc.min(u_off);
                    s_emit += 1 + sa;
                    u_emit += 1 + ua;
                    s_out.push(SplitLaneOutcome {
                        slot,
                        generation: 1,
                        offered: s_off,
                        accepted: sa,
                        confidence: &conf,
                        survival: None,
                    });
                    u_out.push(SplitLaneOutcome {
                        slot,
                        generation: 1,
                        offered: u_off,
                        accepted: ua,
                        confidence: &conf,
                        survival: None,
                    });
                }
                let sw = wall_for(s_entry.packed_token_capacity);
                let uw = wall_for(u_entry.packed_token_capacity);
                sched.observe_round(
                    true,
                    32,
                    8,
                    7,
                    s_entry.packed_token_capacity,
                    sw,
                    true,
                    s_emit,
                    &s_out,
                );
                unsched.observe_round(
                    true,
                    32,
                    8,
                    7,
                    u_entry.packed_token_capacity,
                    uw,
                    true,
                    u_emit,
                    &u_out,
                );
                if shifted {
                    s_tok += s_emit as u64;
                    s_us += sw;
                    u_tok += u_emit as u64;
                    u_us += uw;
                }
            }
            r3b_escape_ratios.push((s_tok as f64 / s_us as f64) / (u_tok as f64 / u_us as f64));
        }
        let r3b_mean = r3b_escape_ratios.iter().sum::<f64>() / SEEDS as f64;
        let r3b_min = r3b_escape_ratios
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        assert!(
            r3b_mean >= 1.18 && r3b_min >= 1.12,
            "Regime 3b (Narrow stale-rung escape) failed: mean={r3b_mean:.4} min={r3b_min:.4}"
        );

        // --- Regime 4: Partial-cohort heterogeneous active lanes (`lambda_for` scaling) ---
        // Exercises BOTH `live < avg_lanes` (downward scaling toward 0.25x) and
        // `live > avg_lanes` (upward scaling toward 4.0x) across 64 deterministic seeds on a
        // 3-rung B=32 ladder (P=64 @ 10ms, P=128 @ 11.5ms, P=256 @ 21ms).
        // - Phase A (warm at 32 lanes, then test 12-lane partial cohorts): unscaled 32-lane
        //   `lambda` (~9-10 tok/ms) prices +1.5ms at ~14-15 tok and blocks upgrading 12 lanes
        //   from P=64 to P=128 (4.45 -> 5.06 tok/ms, +13.7%).
        // - Phase B (warm at 8 lanes, then test 32-lane full cohorts): unscaled 8-lane
        //   `lambda` (~4.5 tok/ms) prices +9.5ms (P=128 -> P=256) at ~43 tok < +52 tok and
        //   wrongly upgrades 32 lanes into slower P=256 (8.96 -> 7.38 tok/ms).
        // Compare production proportional `lambda_for` against an identical controller with
        // `avg_lanes` cleared (forcing unscaled `base` lambda on every step).
        let cohort_ladder = SplitLadder {
            is_narrow: true,
            batch_capacity: 32,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: 0,
            verifiers: vec![
                verify_entry(1, 64, false),
                verify_entry(2, 128, false),
                verify_entry(3, 256, false),
            ],
        };
        let cohort_wall = |p: usize| -> u64 {
            match p {
                64 => 10_000,
                128 => 11_500,
                256 => 21_000,
                _ => unreachable!(),
            }
        };
        let mut r4_down_ratios = Vec::with_capacity(SEEDS as usize);
        let mut r4_up_ratios = Vec::with_capacity(SEEDS as usize);
        for seed in 0..SEEDS {
            let mut rng = SplitMix64(0x5000 + seed);
            let true_p = 0.85f64;
            let conf = [0.85f32; 7];

            // Phase A: warm at 32 lanes (24 steps), then evaluate 12-lane partial cohorts (36 steps).
            let mut prop_ctrl = SplitDepthController::default();
            let mut unscaled_ctrl = SplitDepthController::default();
            let mut p_tok = 0u64;
            let mut p_us = 0u64;
            let mut u_tok = 0u64;
            let mut u_us = 0u64;
            for step in 1..=60u64 {
                let live = if step <= 24 { 32 } else { 12 };
                let lanes: Vec<SplitLaneInput<'_>> = (0..live)
                    .map(|slot| SplitLaneInput {
                        slot,
                        generation: 1,
                        ceiling: 8,
                        confidence: &conf,
                    })
                    .collect();
                let pe = prop_ctrl.choose_verify_entry_causal(&cohort_ladder, &lanes, usize::MAX);
                unscaled_ctrl.avg_lanes.clear();
                let ue = unscaled_ctrl.choose_verify_entry_causal(&cohort_ladder, &lanes, usize::MAX);
                let p_off = ((pe.packed_token_capacity / live).saturating_sub(1)).min(7);
                let u_off = ((ue.packed_token_capacity / live).saturating_sub(1)).min(7);
                let mut pe_emit = 0usize;
                let mut ue_emit = 0usize;
                let mut p_out = Vec::with_capacity(live);
                let mut u_out = Vec::with_capacity(live);
                for slot in 0..live {
                    let (full_acc, _) = sample_lane(&mut rng, true_p, 7);
                    let pa = full_acc.min(p_off);
                    let ua = full_acc.min(u_off);
                    pe_emit += 1 + pa;
                    ue_emit += 1 + ua;
                    p_out.push(SplitLaneOutcome {
                        slot,
                        generation: 1,
                        offered: p_off,
                        accepted: pa,
                        confidence: &conf,
                        survival: None,
                    });
                    u_out.push(SplitLaneOutcome {
                        slot,
                        generation: 1,
                        offered: u_off,
                        accepted: ua,
                        confidence: &conf,
                        survival: None,
                    });
                }
                let pw = cohort_wall(pe.packed_token_capacity);
                let uw = cohort_wall(ue.packed_token_capacity);
                prop_ctrl.observe_round(true, 32, 8, 7, pe.packed_token_capacity, pw, true, pe_emit, &p_out);
                unscaled_ctrl.observe_round(true, 32, 8, 7, ue.packed_token_capacity, uw, true, ue_emit, &u_out);
                if step > 24 {
                    p_tok += pe_emit as u64;
                    p_us += pw;
                    u_tok += ue_emit as u64;
                    u_us += uw;
                }
            }
            r4_down_ratios.push((p_tok as f64 / p_us as f64) / (u_tok as f64 / u_us as f64));

            // Phase B: warm at 8 lanes (24 steps, after probing all rungs at 32), then evaluate
            // 32-lane full cohorts (36 steps) -> tests upward `lambda_for` scaling (> 1.0x).
            let mut prop_up = SplitDepthController::default();
            let mut unscaled_up = SplitDepthController::default();
            let mut pu_tok = 0u64;
            let mut pu_us = 0u64;
            let mut uu_tok = 0u64;
            let mut uu_us = 0u64;
            for step in 1..=66u64 {
                let live = if step <= 6 {
                    32 // initial 2-sample probe of all 3 rungs
                } else if step <= 30 {
                    8 // establish small-cohort avg_lanes & base rate
                } else {
                    32 // full-cohort burst testing upward scaling
                };
                let lanes: Vec<SplitLaneInput<'_>> = (0..live)
                    .map(|slot| SplitLaneInput {
                        slot,
                        generation: 1,
                        ceiling: 8,
                        confidence: &conf,
                    })
                    .collect();
                let pe = prop_up.choose_verify_entry_causal(&cohort_ladder, &lanes, usize::MAX);
                unscaled_up.avg_lanes.clear();
                let ue = unscaled_up.choose_verify_entry_causal(&cohort_ladder, &lanes, usize::MAX);
                let p_off = ((pe.packed_token_capacity / live).saturating_sub(1)).min(7);
                let u_off = ((ue.packed_token_capacity / live).saturating_sub(1)).min(7);
                let mut pe_emit = 0usize;
                let mut ue_emit = 0usize;
                let mut p_out = Vec::with_capacity(live);
                let mut u_out = Vec::with_capacity(live);
                for slot in 0..live {
                    let (full_acc, _) = sample_lane(&mut rng, true_p, 7);
                    let pa = full_acc.min(p_off);
                    let ua = full_acc.min(u_off);
                    pe_emit += 1 + pa;
                    ue_emit += 1 + ua;
                    p_out.push(SplitLaneOutcome {
                        slot,
                        generation: 1,
                        offered: p_off,
                        accepted: pa,
                        confidence: &conf,
                        survival: None,
                    });
                    u_out.push(SplitLaneOutcome {
                        slot,
                        generation: 1,
                        offered: u_off,
                        accepted: ua,
                        confidence: &conf,
                        survival: None,
                    });
                }
                let pw = cohort_wall(pe.packed_token_capacity);
                let uw = cohort_wall(ue.packed_token_capacity);
                prop_up.observe_round(true, 32, 8, 7, pe.packed_token_capacity, pw, true, pe_emit, &p_out);
                unscaled_up.observe_round(true, 32, 8, 7, ue.packed_token_capacity, uw, true, ue_emit, &u_out);
                if step > 30 {
                    pu_tok += pe_emit as u64;
                    pu_us += pw;
                    uu_tok += ue_emit as u64;
                    uu_us += uw;
                }
            }
            r4_up_ratios.push((pu_tok as f64 / pu_us as f64) / (uu_tok as f64 / uu_us as f64));
        }
        let r4_down_mean = r4_down_ratios.iter().sum::<f64>() / SEEDS as f64;
        let r4_down_min = r4_down_ratios.iter().copied().fold(f64::INFINITY, f64::min);
        let r4_up_mean = r4_up_ratios.iter().sum::<f64>() / SEEDS as f64;
        let r4_up_min = r4_up_ratios.iter().copied().fold(f64::INFINITY, f64::min);
        eprintln!(
            "64-seed deterministic Monte Carlo split-speculative summary: \
             R1a(B128-underconf) mean/oracle={r1_mean_oracle_ratio:.4} min/oracle={r1_min_oracle_ratio:.4} vs_fixed512={r1_mean_vs_fixed:.4} | \
             R1b(Narrow-CAL4) mean/oracle={r1b_mean:.4} min/oracle={r1b_min:.4} | \
             R2(B128-EOS-yield) mean/oracle={r2_mean:.4} min/oracle={r2_min:.4} | \
             R3a(Narrow-overhead) mean={r3a_mean:.4} min={r3a_min:.4} | \
             R3b(Narrow-escape) mean={r3b_mean:.4} min={r3b_min:.4} | \
             R4a(Cohort-down) mean={r4_down_mean:.4} min={r4_down_min:.4} | \
             R4b(Cohort-up) mean={r4_up_mean:.4} min={r4_up_min:.4}"
        );
        assert!(
            r1_mean_oracle_ratio >= 0.96 && r1_min_oracle_ratio >= 0.95,
            "Regime 1a (B=128 under-confident proposals) failed: mean/oracle={r1_mean_oracle_ratio:.4} min/oracle={r1_min_oracle_ratio:.4}"
        );
        assert!(
            r1_mean_vs_fixed >= 1.20,
            "Regime 1a must beat fixed narrow rung P=512: mean_vs_fixed={r1_mean_vs_fixed:.4}"
        );
        assert!(
            r1b_mean >= 0.95 && r1b_min >= 0.94,
            "Regime 1b (Narrow CAL_FACTOR_MAX=4.00) failed: mean/oracle={r1b_mean:.4} min/oracle={r1b_min:.4}"
        );
        assert!(
            r2_mean >= 0.94 && r2_min >= 0.92,
            "Regime 2 (B=128 EOS-censored yield_scale) failed: mean/oracle={r2_mean:.4} min/oracle={r2_min:.4}"
        );
        assert!(
            r4_down_mean >= 1.01 && r4_down_min >= 1.00,
            "Regime 4a (partial-cohort downward lambda scaling) failed: mean={r4_down_mean:.4} min={r4_down_min:.4}"
        );
        assert!(
            r4_up_mean >= 1.03 && r4_up_min >= 1.00,
            "Regime 4b (partial-cohort upward lambda scaling) failed: mean={r4_up_mean:.4} min={r4_up_min:.4}"
        );
    }

    #[test]
    fn high_tail_confidence_bins_cover_boundaries_and_separate_top_quartile() {
        let cases = [
            (f64::NEG_INFINITY, 0usize),
            (-0.0, 0),
            (0.0, 0),
            (0.25_f64.next_down(), 0),
            (0.25, 1),
            (0.50_f64.next_down(), 1),
            (0.50, 2),
            (CONF_PRIOR_INIT, 2),
            (0.68_f64.next_down(), 2),
            (0.68, 3),
            (0.80_f64.next_down(), 3),
            (0.80, 4),
            (0.88_f64.next_down(), 4),
            (0.88, 5),
            (0.94_f64.next_down(), 5),
            (0.94, 6),
            (0.98_f64.next_down(), 6),
            (0.98, 7),
            (1.0, 7),
            (f64::INFINITY, 7),
            (f64::NAN, 0),
        ];
        for (value, expected) in cases {
            assert_eq!(conf_bin(value), expected, "conf_bin mismatch for {value:?}");
        }

        let mut ctrl = SplitDepthController::default();
        let high_tail = [0.985f32; 7];
        let moderate_top_quartile = [0.78f32; 7];
        for round in 0..64 {
            let (conf, accepted) = if round % 2 == 0 {
                (&high_tail[..], 7usize)
            } else {
                (&moderate_top_quartile[..], 3usize)
            };
            ctrl.observe_round(
                false,
                1,
                8,
                7,
                8,
                10_000,
                true,
                accepted + 1,
                &[SplitLaneOutcome {
                    slot: 0,
                    generation: 1,
                    offered: 7,
                    accepted,
                    confidence: conf,
                    survival: None,
                }],
            );
        }
        let c_high = ctrl.conditional_confidence(1, 0.985);
        let c_mod = ctrl.conditional_confidence(1, 0.78);
        assert!(
            c_high > 0.94 && c_mod < 0.82 && (c_high - c_mod) > 0.14,
            "expected distinct top-quartile predictions: 0.985 -> {c_high:.4}, 0.78 -> {c_mod:.4}"
        );
    }

    #[test]
    fn split_depth_high_tail_confidence_bins_64_seed_forecast_accuracy() {
        const SEEDS: u64 = 64;
        const ROUNDS: usize = 96;
        const WARMUP: usize = 32;
        const DEPTH: usize = 7;

        fn next_u64(state: &mut u64) -> u64 {
            let mut x = *state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *state = x;
            x
        }
        fn next_f64(state: &mut u64) -> f64 {
            ((next_u64(state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }
        fn eval_ladder(batch: usize, packeds: &[usize], high_frac: f64) -> Vec<(usize, usize, f64, f64)> {
            let pairs = packeds.len() - 1;
            let mut sq_err = vec![0.0f64; pairs];
            let mut sum_err = vec![0.0f64; pairs];
            let mut count = 0u64;
            let mut confs = vec![[0.0f32; DEPTH]; batch];
            for seed in 0..SEEDS {
                let mut rng = 0x9e37_79b9_7f4a_7c15u64 ^ (seed.wrapping_add(1).wrapping_mul(0xbf58_476d_1ce4_e5b9));
                let mut ctrl = SplitDepthController::default();
                for rd in 0..ROUNDS {
                    for row in &mut confs {
                        let u = next_f64(&mut rng);
                        let (lo, hi, jitter) = if u < high_frac {
                            (0.965, 0.995, 0.006)
                        } else if u < high_frac + (1.0 - high_frac) * 0.75 {
                            (0.75, 0.83, 0.02)
                        } else {
                            (0.35, 0.65, 0.04)
                        };
                        let base = lo + (hi - lo) * next_f64(&mut rng);
                        for cell in row.iter_mut() {
                            let delta = (next_f64(&mut rng) - 0.5) * 2.0 * jitter;
                            *cell = (base + delta).clamp(0.05, 0.995) as f32;
                        }
                    }
                    let lanes: Vec<SplitLaneInput<'_>> = confs
                        .iter()
                        .enumerate()
                        .map(|(slot, c)| SplitLaneInput {
                            slot,
                            generation: 1,
                            ceiling: DEPTH + 1,
                            confidence: c.as_slice(),
                        })
                        .collect();
                    if rd >= WARMUP {
                        let (expected_at, delta_e) = ctrl.causal_rung_matrix(&lanes, packeds);
                        for u in 0..pairs {
                            let oracle = expected_at[u + 1] - expected_at[u];
                            let pred = delta_e[dp_ep_split_pair_index(u, u + 1)];
                            let err = pred - oracle;
                            sq_err[u] += err * err;
                            sum_err[u] += err;
                        }
                        count += 1;
                    }
                    // Observe well-calibrated realizations matching the proposal marginal probabilities.
                    let outcomes: Vec<SplitLaneOutcome<'_>> = confs
                        .iter()
                        .enumerate()
                        .map(|(slot, c)| {
                            let mut acc = 0usize;
                            while acc < DEPTH && next_f64(&mut rng) < f64::from(c[acc]) {
                                acc += 1;
                            }
                            SplitLaneOutcome {
                                slot,
                                generation: 1,
                                offered: DEPTH,
                                accepted: acc,
                                confidence: c.as_slice(),
                                survival: None,
                            }
                        })
                        .collect();
                    let emitted: usize = outcomes.iter().map(|o| 1 + o.accepted).sum();
                    let max_p = *packeds.last().unwrap();
                    ctrl.observe_round(false, batch, DEPTH + 1, DEPTH, max_p, 150_000, true, emitted, &outcomes);
                }
            }
            (0..pairs)
                .map(|u| {
                    let n = count as f64;
                    (packeds[u], packeds[u + 1], (sq_err[u] / n).sqrt(), sum_err[u] / n)
                })
                .collect()
        }

        let r64 = eval_ladder(64, &[96, 128, 192, 256, 384, 512], 0.35);
        let r128 = eval_ladder(128, &[192, 256, 384, 512, 768, 1024], 0.35);
        eprintln!("64-seed bimodal causal_rung_matrix forecast (COND_CONF_BINS={COND_CONF_BINS}):");
        for (u, v, rmse, bias) in &r64 {
            eprintln!("  B=64  {u}->{v}: rmse={rmse:.3} bias={bias:+.3}");
        }
        for (u, v, rmse, bias) in &r128 {
            eprintln!("  B=128 {u}->{v}: rmse={rmse:.3} bias={bias:+.3}");
        }
        // `256->384` and `512->768` span mixed deterministic/moderate top-quartile frontiers;
        // 8-bin tail resolution keeps RMSE tightly bounded compared to pooling [0.75, 1.00].
        assert!(r64[3].2 < 3.5, "B=64 256->384 RMSE regressed: {:.3}", r64[3].2);
        assert!(r128[1].2 < 2.5, "B=128 256->384 RMSE regressed: {:.3}", r128[1].2);
        assert!(r128[3].2 < 8.0, "B=128 512->768 RMSE regressed: {:.3}", r128[3].2);
    }

    #[test]
    fn causal_rung_matrix_c1024_256_inline_and_overflow_match_zero_inline_bit_for_bit() {
        let mut ctrl = SplitDepthController::default();
        // Seed per-slot and population calibration across slots 0..300 so both calibrated and
        // uncalibrated slots are exercised.
        let mut seed_confs = Vec::with_capacity(300);
        for slot in 0..300usize {
            let conf = [
                0.92 - ((slot % 17) as f32) * 0.03,
                0.85 - ((slot % 13) as f32) * 0.04,
                0.78 - ((slot % 11) as f32) * 0.04,
                0.70 - ((slot % 9) as f32) * 0.05,
                0.62 - ((slot % 7) as f32) * 0.05,
                0.55 - ((slot % 5) as f32) * 0.06,
                0.48 - ((slot % 5) as f32) * 0.05,
            ];
            seed_confs.push(conf);
        }
        let seed_outcomes: Vec<SplitLaneOutcome<'_>> = (0..256usize)
            .map(|slot| SplitLaneOutcome {
                slot,
                generation: 1,
                offered: 7,
                accepted: slot % 8,
                confidence: &seed_confs[slot],
                survival: None,
            })
            .collect();
        for _ in 0..4 {
            ctrl.observe_round(false, 256, 8, 7, 2048, 250_000, true, 1280, &seed_outcomes);
        }

        let packeds = [384usize, 512, 768, 1024, 1536, 2048];
        for lane_count in [129usize, 256, 300] {
            let lanes: Vec<SplitLaneInput<'_>> = (0..lane_count)
                .map(|i| SplitLaneInput {
                    slot: i,
                    generation: 1,
                    ceiling: 8,
                    confidence: &seed_confs[i],
                })
                .collect();
            let via_dispatch = ctrl.causal_rung_matrix_with_floor(&lanes, &packeds, lane_count * 2);
            let via_heap = ctrl.causal_rung_matrix_general(&lanes, &packeds, lane_count * 2);
            assert_eq!(
                via_dispatch.0.map(f64::to_bits),
                via_heap.0.map(f64::to_bits),
                "expected_at mismatch at lane_count={lane_count}"
            );
            assert_eq!(
                via_dispatch.1.map(f64::to_bits),
                via_heap.1.map(f64::to_bits),
                "delta_e mismatch at lane_count={lane_count}"
            );
        }
    }

    #[test]
    fn causal_rung_matrix_c2048_512_inline_and_overflow_match_zero_inline_bit_for_bit() {
        let mut ctrl = SplitDepthController::default();
        let mut seed_confs = Vec::with_capacity(520);
        for slot in 0..520usize {
            let conf = [
                0.93 - ((slot % 17) as f32) * 0.03,
                0.86 - ((slot % 13) as f32) * 0.04,
                0.79 - ((slot % 11) as f32) * 0.04,
                0.71 - ((slot % 9) as f32) * 0.05,
                0.63 - ((slot % 7) as f32) * 0.05,
                0.56 - ((slot % 5) as f32) * 0.06,
                0.49 - ((slot % 5) as f32) * 0.05,
            ];
            seed_confs.push(conf);
        }
        let seed_outcomes: Vec<SplitLaneOutcome<'_>> = (0..512usize)
            .map(|slot| SplitLaneOutcome {
                slot,
                generation: 1,
                offered: 7,
                accepted: slot % 8,
                confidence: &seed_confs[slot],
                survival: None,
            })
            .collect();
        for _ in 0..4 {
            ctrl.observe_round(false, 512, 8, 7, 2048, 400_000, true, 1600, &seed_outcomes);
        }

        let packeds = [768usize, 1024, 1536, 2048, 3072, 4096];
        for lane_count in [257usize, 512, 520] {
            let lanes: Vec<SplitLaneInput<'_>> = (0..lane_count)
                .map(|i| SplitLaneInput {
                    slot: i,
                    generation: 1,
                    ceiling: 8,
                    confidence: &seed_confs[i],
                })
                .collect();
            let via_dispatch = ctrl.causal_rung_matrix_with_floor(&lanes, &packeds, lane_count * 2);
            let via_heap = ctrl.causal_rung_matrix_general(&lanes, &packeds, lane_count * 2);
            assert_eq!(
                via_dispatch.0.map(f64::to_bits),
                via_heap.0.map(f64::to_bits),
                "expected_at mismatch at lane_count={lane_count}"
            );
            assert_eq!(
                via_dispatch.1.map(f64::to_bits),
                via_heap.1.map(f64::to_bits),
                "delta_e mismatch at lane_count={lane_count}"
            );
        }
    }

    #[test]
    fn choose_hetero_verify_entry_causal_makespan_probing_and_filtration_invariance() {
        let ladder = SplitLadder {
            is_narrow: false,
            batch_capacity: 64,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: 0,
            verifiers: vec![
                verify_entry(1, 64, true),
                verify_entry(2, 109, true),
                verify_entry(3, 182, true),
                verify_entry(4, 395, true),
                verify_entry(5, 512, true),
            ],
        };
        let confs = vec![[0.92f32, 0.85, 0.55, 0.35, 0.28, 0.10, 0.05]; 64];
        let lanes: Vec<SplitLaneInput<'_>> = (0..64)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &confs[slot],
            })
            .collect();
        let ctrl = SplitDepthController::default();

        // 1. Unmeasured sibling prefill (`None` / `Some(0)`) stops at calibrated causal cold rung.
        let cold_none = ctrl.choose_hetero_verify_entry_causal(&ladder, &lanes, 512, None, |_| {
            Some(100_000_000)
        });
        let cold_zero =
            ctrl.choose_hetero_verify_entry_causal(&ladder, &lanes, 512, Some(0), |_| {
                Some(100_000_000)
            });
        assert_eq!(cold_none.packed_token_capacity, 395);
        assert_eq!(cold_zero.packed_token_capacity, 395);

        // 2. Partial-measured ladder (`P=64, 512` unmeasured): short 62 ms prefill caps at `P=182`
        //    without probing `P=512`; long 185 ms prefill upgrades to `P=395` and probes `P=512`.
        let partial_times = |entry: &SplitVerifyEntry| match entry.packed_token_capacity {
            109 => Some(70_000_000),
            182 => Some(90_000_000),
            395 => Some(145_000_000),
            _ => None,
        };
        let short_choice = ctrl.choose_hetero_verify_entry_causal(
            &ladder,
            &lanes,
            512,
            Some(62_000_000),
            partial_times,
        );
        assert_eq!(short_choice.packed_token_capacity, 182);

        let long_probe = ctrl.choose_hetero_verify_entry_causal(
            &ladder,
            &lanes,
            512,
            Some(185_000_000),
            partial_times,
        );
        assert_eq!(long_probe.packed_token_capacity, 512);

        // 3. Full-measured (`P=512` at 170 ms <= 185 ms): `P=512` wins behind long prefill,
        //    while `P=182` still wins behind short prefill.
        let full_times = |entry: &SplitVerifyEntry| match entry.packed_token_capacity {
            109 => Some(70_000_000),
            182 => Some(90_000_000),
            395 => Some(145_000_000),
            512 => Some(170_000_000),
            _ => None,
        };
        assert_eq!(
            ctrl.choose_hetero_verify_entry_causal(
                &ladder,
                &lanes,
                512,
                Some(185_000_000),
                full_times,
            )
            .packed_token_capacity,
            512
        );
        assert_eq!(
            ctrl.choose_hetero_verify_entry_causal(
                &ladder,
                &lanes,
                512,
                Some(62_000_000),
                full_times,
            )
            .packed_token_capacity,
            182
        );

        // 4. Widest measured rung `P=182` with unmeasured successor `P=395` probes `P=395` once
        //    when causal marginal survival clears `COLD_USEFUL_SURVIVAL_THRESHOLD`.
        let missing_395 = |entry: &SplitVerifyEntry| match entry.packed_token_capacity {
            109 => Some(70_000_000),
            182 => Some(90_000_000),
            _ => None,
        };
        assert_eq!(
            ctrl.choose_hetero_verify_entry_causal(
                &ladder,
                &lanes,
                512,
                Some(62_000_000),
                missing_395,
            )
            .packed_token_capacity,
            395
        );

        // 5. Strict `\mathcal{F}_{P_u}` filtration-invariance proof:
        //    At `chosen = P=182`, each lane admits at most 2 drafts (`d=0, 1`), exposing at most
        //    frontier `d=2`; depths `d=3..7` are strictly outside `\mathcal{F}_{182}`.
        //    Mutating `d=3..7` arbitrarily (0.01 vs 0.999) must produce the EXACT same decision
        //    under `choose_hetero_verify_entry_causal`, whereas legacy `select_hetero_verify_entry`
        //    leaks `d=3..7` and flips its rung choice.
        let mut mutated_high = confs.clone();
        let mut mutated_low = confs.clone();
        for row in &mut mutated_high {
            row[3] = 0.999;
            row[4] = 0.999;
            row[5] = 0.999;
            row[6] = 0.999;
        }
        for row in &mut mutated_low {
            row[3] = 0.001;
            row[4] = 0.001;
            row[5] = 0.001;
            row[6] = 0.001;
        }
        let lanes_hi: Vec<SplitLaneInput<'_>> = (0..64)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &mutated_high[slot],
            })
            .collect();
        let lanes_lo: Vec<SplitLaneInput<'_>> = (0..64)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &mutated_low[slot],
            })
            .collect();
        for timing_fn in [&partial_times as &dyn Fn(&SplitVerifyEntry) -> Option<u64>, &full_times] {
            let p_hi = ctrl
                .choose_hetero_verify_entry_causal(
                    &ladder,
                    &lanes_hi,
                    512,
                    Some(62_000_000),
                    timing_fn,
                )
                .packed_token_capacity;
            let p_lo = ctrl
                .choose_hetero_verify_entry_causal(
                    &ladder,
                    &lanes_lo,
                    512,
                    Some(62_000_000),
                    timing_fn,
                )
                .packed_token_capacity;
            assert_eq!(p_hi, 182, "causal selector must not leak un-admitted d>=3");
            assert_eq!(p_lo, 182, "causal selector must be invariant to un-admitted d>=3");
        }
        // Confirm legacy `select_hetero_verify_entry` violates filtration invariance when `P=395`
        // is near the rate boundary (`120 ms` vs `90 ms` at `P=182`), whereas our causal selector
        // stays strictly invariant at `P=182` for both `d>=3 = 0.999` and `d>=3 = 0.001`.
        let boundary_times = |entry: &SplitVerifyEntry| match entry.packed_token_capacity {
            109 => Some(70_000_000),
            182 => Some(90_000_000),
            395 => Some(120_000_000),
            512 => Some(170_000_000),
            _ => None,
        };
        let causal_b_hi = ctrl
            .choose_hetero_verify_entry_causal(
                &ladder,
                &lanes_hi,
                512,
                Some(62_000_000),
                boundary_times,
            )
            .packed_token_capacity;
        let causal_b_lo = ctrl
            .choose_hetero_verify_entry_causal(
                &ladder,
                &lanes_lo,
                512,
                Some(62_000_000),
                boundary_times,
            )
            .packed_token_capacity;
        assert_eq!(
            causal_b_hi, causal_b_lo,
            "causal selector must remain filtration-invariant even at the rate boundary"
        );
        let legacy_hi_vec: Vec<Vec<f32>> = mutated_high.iter().map(|r| r.to_vec()).collect();
        let legacy_lo_vec: Vec<Vec<f32>> = mutated_low.iter().map(|r| r.to_vec()).collect();
        let ceilings = vec![8usize; 64];
        let legacy_hi = select_hetero_verify_entry(
            &ladder,
            &legacy_hi_vec,
            &ceilings,
            512,
            Some(62_000_000),
            boundary_times,
        )
        .packed_token_capacity;
        let legacy_lo = select_hetero_verify_entry(
            &ladder,
            &legacy_lo_vec,
            &ceilings,
            512,
            Some(62_000_000),
            boundary_times,
        )
        .packed_token_capacity;
        assert_ne!(
            legacy_hi, legacy_lo,
            "legacy selector should leak un-admitted depths while causal selector is invariant"
        );
    }

    #[test]
    fn choose_hetero_verify_entry_causal_adapts_to_miscalibration_and_isolates_churn_slots() {
        let ladder = SplitLadder {
            is_narrow: false,
            batch_capacity: 64,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: 0,
            verifiers: vec![
                verify_entry(1, 64, true),
                verify_entry(2, 128, true),
                verify_entry(3, 192, true),
                verify_entry(4, 256, true),
                verify_entry(5, 384, true),
                verify_entry(6, 512, true),
            ],
        };
        let timings = |entry: &SplitVerifyEntry| match entry.packed_token_capacity {
            64 => Some(60_000_000),
            128 => Some(70_000_000),
            192 => Some(82_000_000),
            256 => Some(95_000_000),
            384 => Some(122_000_000),
            512 => Some(150_000_000),
            _ => None,
        };
        // Over-confident raw proposal scores (`0.90` at every depth), but true acceptance stops
        // at depth 1 (`accepted = 1` out of 7 offered): raw uncalibrated selector blindly stretches
        // short 65 ms sibling prefills to `P=512` (240 ms!), whereas calibrated causal selector
        // learns the true acceptance via `observe_round(..., steady=false)` (exact `HeteroSplit`
        // feedback path) and drops cleanly to `P=128` (72 ms).
        let raw_confs = vec![[0.90f32; 7]; 64];
        let mut ctrl = SplitDepthController::default();
        let train_outcomes: Vec<SplitLaneOutcome<'_>> = (0..64)
            .map(|slot| SplitLaneOutcome {
                slot,
                generation: 10,
                offered: 7,
                accepted: 1,
                confidence: &raw_confs[slot],
                survival: None,
            })
            .collect();
        for _ in 0..24 {
            ctrl.observe_round(false, 64, 8, 7, 512, 240_000, false, 128, &train_outcomes);
        }

        let warm_lanes: Vec<SplitLaneInput<'_>> = (0..64)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 10,
                ceiling: 8,
                confidence: &raw_confs[slot],
            })
            .collect();
        let legacy_raw: Vec<Vec<f32>> = raw_confs.iter().map(|r| r.to_vec()).collect();
        let ceilings = vec![8usize; 64];
        let legacy_p = select_hetero_verify_entry(
            &ladder,
            &legacy_raw,
            &ceilings,
            512,
            Some(65_000_000),
            timings,
        )
        .packed_token_capacity;
        let causal_p = ctrl
            .choose_hetero_verify_entry_causal(
                &ladder,
                &warm_lanes,
                512,
                Some(65_000_000),
                timings,
            )
            .packed_token_capacity;
        assert!(
            legacy_p >= 256,
            "uncalibrated legacy selector should over-select on over-confident scores, got P={legacy_p}"
        );
        assert!(
            causal_p <= 128 && causal_p < legacy_p,
            "calibrated causal selector must cap over-confident drafts behind short prefill, got causal P={causal_p} vs legacy P={legacy_p}"
        );

        // Behind a long 260 ms sibling prefill, even calibrated lanes still harvest deeper
        // positive-probability drafts when `verify_ns <= prefill_ns`.
        let causal_long_p = ctrl
            .choose_hetero_verify_entry_causal(
                &ladder,
                &warm_lanes,
                512,
                Some(260_000_000),
                timings,
            )
            .packed_token_capacity;
        assert!(
            causal_long_p > causal_p,
            "long prefill floor must harvest free drafts (short P={causal_p}, long P={causal_long_p})"
        );

        // Continuous cold-churn slot isolation: a freshly arrived cold session occupying slot 0
        // with `generation = 11` must use the population factor rather than inheriting an old
        // slot-specific extreme calibration from evicted `generation = 10`.
        let mut ctrl_churn = SplitDepthController::default();
        let high_pop: Vec<SplitLaneOutcome<'_>> = (0..64)
            .map(|slot| SplitLaneOutcome {
                slot,
                generation: 10,
                offered: 7,
                accepted: if slot == 0 { 0 } else { 6 },
                confidence: &raw_confs[slot],
                survival: None,
            })
            .collect();
        for _ in 0..20 {
            ctrl_churn.observe_round(false, 64, 8, 7, 512, 240_000, false, 440, &high_pop);
        }
        let old_slot0_f = ctrl_churn.calibration_factor(0, 10, 0);
        let new_slot0_f = ctrl_churn.calibration_factor(0, 11, 0);
        assert!(
            new_slot0_f > old_slot0_f * 2.0,
            "churned generation must reset to population prior (old={old_slot0_f:.3}, new={new_slot0_f:.3})"
        );
    }

    #[test]
    fn hetero_split_cold_ramp_and_continuous_churn_ab_c256_to_c2048() {
        // Seeded deterministic A/B simulation comparing legacy uncalibrated
        // `select_hetero_verify_entry` vs online-calibrated `choose_hetero_verify_entry_causal`
        // across C256 (`b64`), C512 (`b128`), C1024 (`b256`), and C2048 (`b512`) under a
        // mixed cold-ramp + continuous 15% cold-arrival churn workload with over-confident
        // deep-draft proposal scores (depth 1 ~86%, depth 6-7 ~43% matching live C1024).
        let mut seed: u64 = 0x51a7_c0de_2048_1212;
        let mut next_u64 = || -> u64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };
        let mut next_f64 = || -> f64 { ((next_u64() >> 11) as f64) / ((1u64 << 53) as f64) };

        // Affine GPU HBM + compute verify timing model (`base + slope * P`) spanning C256..C2048.
        let configs: &[(&str, usize, &[usize], &[u64])] = &[
            (
                "C256-b64",
                64,
                &[96, 128, 192, 256, 384, 512],
                &[68_000_000, 76_000_000, 96_000_000, 118_000_000, 165_000_000, 215_000_000],
            ),
            (
                "C512-b128",
                128,
                &[192, 256, 384, 512, 768, 1024],
                &[95_000_000, 108_000_000, 138_000_000, 170_000_000, 235_000_000, 300_000_000],
            ),
            (
                "C1024-b256",
                256,
                &[384, 512, 768, 1024, 1536, 2048],
                &[138_000_000, 158_000_000, 200_000_000, 244_000_000, 330_000_000, 418_000_000],
            ),
            (
                "C2048-b512",
                512,
                &[768, 1024, 1536, 2048, 3072, 4096],
                &[208_000_000, 238_000_000, 298_000_000, 358_000_000, 480_000_000, 602_000_000],
            ),
        ];

        for &(label, batch, packeds, verify_ns) in configs {
            let ladder = SplitLadder {
                is_narrow: false,
                batch_capacity: batch,
                token_capacity: 8,
                draft_tokens: 7,
                proposal_graph: 0,
                verifiers: packeds
                    .iter()
                    .enumerate()
                    .map(|(i, &p)| verify_entry(i + 1, p, true))
                    .collect(),
            };
            let timing_for = |entry: &SplitVerifyEntry| -> Option<u64> {
                packeds
                    .iter()
                    .position(|&p| p == entry.packed_token_capacity)
                    .map(|i| verify_ns[i])
            };
            let mut ctrl = SplitDepthController::default();
            let mut gens = vec![1i64; batch];
            // Per-slot true acceptance scale: 70% moderate-accept warm lanes, 30% hard/churn lanes.
            let mut slot_hard = vec![false; batch];
            for s in 0..batch {
                slot_hard[s] = s % 10 < 3;
            }

            let mut leg_toks = 0usize;
            let mut leg_ns = 0u128;
            let mut leg_p95_samples = Vec::with_capacity(120);
            let mut cau_toks = 0usize;
            let mut cau_ns = 0u128;
            let mut cau_p95_samples = Vec::with_capacity(120);

            // Simulate 120 `HeteroSplit` waves (40 cold ramp + 80 continuous 15% cold-churn steady).
            for wave in 0..120usize {
                let active_lanes = if wave < 20 {
                    (batch / 4).max(16)
                } else if wave < 40 {
                    batch / 2
                } else {
                    batch
                };
                // 15% of active slots churn to brand-new cold sessions every 8 waves.
                if wave > 0 && wave % 8 == 0 {
                    for s in 0..active_lanes {
                        if next_f64() < 0.15 {
                            gens[s] += 1;
                            slot_hard[s] = next_f64() < 0.45;
                        }
                    }
                }
                // Sibling prefill duration mix: 65% short/medium suffix prefills, 35% long cold prefills.
                let prefill_wave_ns = if next_f64() < 0.65 {
                    verify_ns[0].saturating_sub(15_000_000).max(40_000_000)
                } else {
                    verify_ns[3].saturating_add(25_000_000)
                };

                let mut conf_arr = Vec::with_capacity(active_lanes);
                let mut true_accept = Vec::with_capacity(active_lanes);
                for s in 0..active_lanes {
                    // Over-confident raw MTP scores (`0.88..0.80`) whose true per-step acceptance
                    // drops faster on hard/cold-churn lanes and deep depths.
                    let base_raw = if slot_hard[s] { 0.84f32 } else { 0.90f32 };
                    let row = [
                        base_raw,
                        base_raw * 0.98,
                        base_raw * 0.96,
                        base_raw * 0.94,
                        base_raw * 0.92,
                        base_raw * 0.90,
                        base_raw * 0.88,
                    ];
                    let step_true = if slot_hard[s] {
                        [0.58, 0.42, 0.30, 0.22, 0.16, 0.12, 0.08]
                    } else {
                        [0.86, 0.72, 0.58, 0.46, 0.36, 0.28, 0.20]
                    };
                    let mut acc = 0usize;
                    for &p_step in &step_true {
                        if next_f64() < p_step {
                            acc += 1;
                        } else {
                            break;
                        }
                    }
                    conf_arr.push(row);
                    true_accept.push(acc);
                }

                let lane_inputs: Vec<SplitLaneInput<'_>> = (0..active_lanes)
                    .map(|s| SplitLaneInput {
                        slot: s,
                        generation: gens[s],
                        ceiling: 8,
                        confidence: &conf_arr[s],
                    })
                    .collect();
                let leg_confs: Vec<Vec<f32>> = conf_arr.iter().map(|r| r.to_vec()).collect();
                let ceilings = vec![8usize; active_lanes];

                let leg_entry = select_hetero_verify_entry(
                    &ladder,
                    &leg_confs,
                    &ceilings,
                    *packeds.last().unwrap(),
                    Some(prefill_wave_ns),
                    timing_for,
                );
                let cau_entry = ctrl.choose_hetero_verify_entry_causal(
                    &ladder,
                    &lane_inputs,
                    *packeds.last().unwrap(),
                    Some(prefill_wave_ns),
                    timing_for,
                );

                // Allocate drafts up to `packed_token_capacity` by descending cumulative confidence
                // (matching the device prefix-packing frontier in `pack_verify_tokens`).
                let mut draft_order: Vec<(f64, usize)> = Vec::with_capacity(active_lanes * 7);
                for (s, row) in conf_arr.iter().enumerate() {
                    let mut prod = 1.0f64;
                    for &c in row {
                        prod *= f64::from(c);
                        draft_order.push((prod, s));
                    }
                }
                draft_order.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let eval_entry = |entry: &SplitVerifyEntry| -> (usize, u64, Vec<usize>) {
                    let cap = entry.packed_token_capacity;
                    let mut offered = vec![0usize; active_lanes];
                    let extra = cap.saturating_sub(active_lanes).min(draft_order.len());
                    for &(_, s) in &draft_order[..extra] {
                        offered[s] += 1;
                    }
                    let emitted: usize = (0..active_lanes)
                        .map(|s| 1 + true_accept[s].min(offered[s]))
                        .sum();
                    let v_ns = timing_for(entry).unwrap();
                    (emitted, v_ns.max(prefill_wave_ns), offered)
                };

                let (l_emit, l_wave_ns, _) = eval_entry(leg_entry);
                let (c_emit, c_wave_ns, c_offered) = eval_entry(cau_entry);
                let outcomes: Vec<SplitLaneOutcome<'_>> = (0..active_lanes)
                    .map(|s| SplitLaneOutcome {
                        slot: s,
                        generation: gens[s],
                        offered: c_offered[s],
                        accepted: true_accept[s].min(c_offered[s]),
                        confidence: &conf_arr[s],
                        survival: None,
                    })
                    .collect();
                ctrl.observe_round(
                    false,
                    batch,
                    8,
                    7,
                    cau_entry.packed_token_capacity,
                    (c_wave_ns / 1_000).max(1),
                    false,
                    c_emit,
                    &outcomes,
                );

                // Score post-warmup steady + churn waves (waves 20..120).
                if wave >= 20 {
                    leg_toks += l_emit;
                    leg_ns += u128::from(l_wave_ns);
                    leg_p95_samples.push(l_wave_ns);
                    cau_toks += c_emit;
                    cau_ns += u128::from(c_wave_ns);
                    cau_p95_samples.push(c_wave_ns);
                }
            }

            leg_p95_samples.sort_unstable();
            cau_p95_samples.sort_unstable();
            let leg_rate = (leg_toks as f64) / ((leg_ns as f64) * 1e-9);
            let cau_rate = (cau_toks as f64) / ((cau_ns as f64) * 1e-9);
            let leg_mean_ms = (leg_ns as f64) / (leg_p95_samples.len() as f64 * 1e6);
            let cau_mean_ms = (cau_ns as f64) / (cau_p95_samples.len() as f64 * 1e6);
            let leg_p95_ms = leg_p95_samples[(leg_p95_samples.len() * 95) / 100] as f64 / 1e6;
            let cau_p95_ms = cau_p95_samples[(cau_p95_samples.len() * 95) / 100] as f64 / 1e6;
            eprintln!(
                "HeteroSplit A/B [{label}]: legacy={leg_rate:.1} tok/s (mean={leg_mean_ms:.1}ms, p95={leg_p95_ms:.1}ms) -> causal={cau_rate:.1} tok/s (mean={cau_mean_ms:.1}ms, p95={cau_p95_ms:.1}ms) | delta_tok_s={:+.1}%, delta_mean_ms={:+.1}%, delta_p95_ms={:+.1}%",
                100.0 * (cau_rate - leg_rate) / leg_rate,
                100.0 * (cau_mean_ms - leg_mean_ms) / leg_mean_ms,
                100.0 * (cau_p95_ms - leg_p95_ms) / leg_p95_ms,
            );
            assert!(
                cau_rate > leg_rate * 1.05,
                "[{label}] causal calibrated HeteroSplit must beat legacy uncalibrated throughput by >5% (leg={leg_rate:.1}, cau={cau_rate:.1})"
            );
            assert!(
                cau_mean_ms < leg_mean_ms * 0.85,
                "[{label}] causal calibrated HeteroSplit must cut mean wave makespan/ITL by >15% (leg={leg_mean_ms:.1}ms, cau={cau_mean_ms:.1}ms)"
            );
            assert!(
                cau_p95_ms < leg_p95_ms * 0.90,
                "[{label}] causal calibrated HeteroSplit must cut p95 wave makespan/ITL by >10% (leg={leg_p95_ms:.1}ms, cau={cau_p95_ms:.1}ms)"
            );
        }
    }

    #[test]
    fn packed_grammar_scratch_parallel_active_matches_legacy_buffers_bit_for_bit() {
        use crate::execution::PackedGrammarLayout;
        use crate::grammar::GrammarCompiler;
        use serde_json::json;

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
        let tok = tokenizers::Tokenizer::from_bytes(raw.to_string().as_bytes()).unwrap();
        let compiler = GrammarCompiler::new(&tok, 257, &[256], &[]).unwrap();
        let schema = json!({
            "type": "object",
            "properties": { "a": { "const": "ok" } },
            "required": ["a"],
            "additionalProperties": false
        });
        let layout = PackedGrammarLayout {
            batch_capacity: 8,
            width: 8,
            draft_depth: 7,
            mask_words: 9,
        };

        let mut legacy_grammars: Vec<Option<crate::grammar::RequestGrammar>> = Vec::new();
        let mut active_grammars: Vec<Option<crate::grammar::RequestGrammar>> = Vec::new();
        let mut admissions: Vec<Option<Admission>> = Vec::new();
        let mut lanes: Vec<ScheduledLane> = Vec::new();
        let mut drafts: Vec<Vec<i32>> = Vec::new();

        // Mix 6 constrained lanes (including draft-0 allowed, draft-0 disallowed skipping deep_clone,
        // draft-0 EOS, and one-shot mask) plus 2 unconstrained lanes so parallel scoped threads run.
        let sample_drafts: [Vec<i32>; 8] = [
            vec![b'{' as i32, b'"' as i32, b'a' as i32, b'"' as i32, b':' as i32, b'"' as i32, b'o' as i32],
            vec![b'X' as i32, b'Y' as i32, b'Z' as i32, 0, 0, 0, 0], // draft 0 disallowed -> skips deep_clone
            vec![256, b'{' as i32, 0, 0, 0, 0, 0],                  // draft 0 EOS -> skips deep_clone
            vec![b'{' as i32, b'Z' as i32, 0, 0, 0, 0, 0],          // draft 0 ok, draft 1 disallowed
            vec![b'{' as i32, b'"' as i32, 0, 0, 0, 0, 0],          // unconstrained
            vec![b'{' as i32, b'"' as i32, b'a' as i32, 0, 0, 0, 0],// one-shot admission mask
            vec![b'{' as i32, b'"' as i32, b'a' as i32, b'"' as i32, 0, 0, 0],
            vec![0; 7],                                             // unconstrained
        ];
        let limits = [8usize, 6, 4, 5, 8, 3, 5, 4];

        for slot in 0..8usize {
            let handle = RequestHandle {
                slot: slot as u32,
                generation: 100 + slot as u64,
            };
            lanes.push(ScheduledLane {
                request: handle,
                start_position: 10,
                tokens: limits[slot],
            });
            drafts.push(sample_drafts[slot].clone());
            let (grammar, adm_grammar) = match slot {
                4 | 7 => (None, AdmissionGrammar::Disabled),
                5 => {
                    let mut one_shot = vec![0i32; layout.mask_words];
                    one_shot[0] = 0x00ff_00aa;
                    (None, AdmissionGrammar::Masked(one_shot))
                }
                _ => {
                    let g = compiler.compile_json_schema(&schema).unwrap();
                    let mask = g.mask().to_vec();
                    (Some(g), AdmissionGrammar::Masked(mask))
                }
            };
            active_grammars.push(grammar.as_ref().map(|g| g.deep_clone()));
            legacy_grammars.push(grammar);
            admissions.push(Some(Admission {
                handle,
                sampling: SamplingParameters::default(),
                core_parameters: Default::default(),
                max_new_tokens: 32,
                prompt: vec![1],
                data: PromptData {
                    positions: vec![[0; 3]],
                    vision_token_indices: vec![-1],
                    ..Default::default()
                },
                grammar: adm_grammar,
                ignore_eos: false,
                prompt_logprobs: false,
            }));
        }

        let step = ScheduledStep {
            kind: GraphKind::Speculative,
            batch_capacity: 8,
            token_capacity: 8,
            draft_tokens: 7,
            packed_token_capacity: 43,
            mixed: None,
            lanes,
            requires_feedback: true,
        };

        let legacy = build_packed_grammar_buffers(
            layout,
            &step,
            &drafts,
            &admissions,
            |slot, draft_row, prefix_limit, out| {
                let admission_mask = admissions[slot]
                    .as_ref()
                    .and_then(|a| a.grammar.mask());
                fill_packed_grammar_for_lane(
                    layout,
                    legacy_grammars[slot].as_mut(),
                    admission_mask,
                    draft_row,
                    prefix_limit,
                    out,
                )
            },
        )
        .unwrap();

        let mut scratch = PackedGrammarScratch::default();
        for round in 0..2 {
            scratch
                .build_active(
                    layout,
                    &step,
                    &drafts,
                    &admissions,
                    active_grammars
                        .iter_mut()
                        .enumerate()
                        .map(|(slot, g)| (slot, g.as_mut())),
                )
                .unwrap();
            let active_rows = scratch.borrow_rows();
            assert_eq!(active_rows.len(), legacy.len(), "round {round} row count mismatch");
            let row_words = layout.width * layout.mask_words;
            for (active_row, (leg_idx, leg_mask)) in active_rows.iter().zip(&legacy) {
                assert_eq!(active_row.row, *leg_idx);
                let mut reconstructed = vec![-1i32; row_words];
                reconstructed[..active_row.mask.len()].copy_from_slice(active_row.mask);
                assert_eq!(
                    reconstructed, *leg_mask,
                    "round {round} row {} active-prefix mask diverged from full mask",
                    active_row.row
                );
            }
            // Draft-0 disallowed (row 1), draft-0 EOS (row 2), and one-shot (row 5) must emit
            // strictly 1 active position (omitting 7 neutral tail positions).
            for &single_row in &[1usize, 2, 5] {
                let entry = active_rows.iter().find(|r| r.row == single_row).unwrap();
                assert_eq!(entry.mask.len(), layout.mask_words);
            }
        }
    }

    #[test]
    fn packed_grammar_scratch_build_active_clears_stale_slot_map_after_error() {
        let layout = PackedGrammarLayout {
            batch_capacity: 4,
            width: 8,
            draft_depth: 7,
            mask_words: 2,
        };
        let make_adm = |slot: u32, generation: u64, mask: Vec<i32>| {
            Some(Admission {
                handle: RequestHandle { slot, generation },
                sampling: SamplingParameters::default(),
                core_parameters: Default::default(),
                max_new_tokens: 32,
                prompt: vec![1],
                data: PromptData {
                    positions: vec![[0; 3]],
                    vision_token_indices: vec![-1],
                    ..Default::default()
                },
                grammar: AdmissionGrammar::Masked(mask),
                ignore_eos: false,
                prompt_logprobs: false,
            })
        };
        let admissions = vec![
            make_adm(0, 1, vec![0x5555_5555, 0x3333_3333]),
            make_adm(1, 2, vec![0x0f0f_0f0f, 0x00ff_00ff]),
            None,
            None,
        ];
        let step_two = ScheduledStep {
            kind: crate::execution::GraphKind::Speculative,
            batch_capacity: 4,
            token_capacity: 8,
            draft_tokens: 7,
            packed_token_capacity: 16,
            mixed: None,
            lanes: vec![
                ScheduledLane {
                    request: RequestHandle {
                        slot: 0,
                        generation: 1,
                    },
                    start_position: 0,
                    tokens: 4,
                },
                ScheduledLane {
                    request: RequestHandle {
                        slot: 1,
                        generation: 2,
                    },
                    start_position: 0,
                    tokens: 4,
                },
            ],
            requires_feedback: true,
        };
        let mut scratch = PackedGrammarScratch::default();
        // Only 1 draft row for 2 lanes forces an early Err after slot 0 has been written into
        // `slot_to_job`.
        let err = scratch.build_active(
            layout,
            &step_two,
            &[vec![1; 7]],
            &admissions,
            std::iter::empty(),
        );
        assert!(err.is_err());

        // Subsequent valid call with ONLY slot 1 must not observe stale slot 0 in `slot_to_job`.
        let step_one = ScheduledStep {
            lanes: vec![ScheduledLane {
                request: RequestHandle {
                    slot: 1,
                    generation: 2,
                },
                start_position: 0,
                tokens: 1,
            }],
            ..step_two
        };
        scratch
            .build_active(
                layout,
                &step_one,
                &[vec![1; 7]],
                &admissions,
                [(0usize, None), (1usize, None)],
            )
            .unwrap();
        let rows = scratch.borrow_rows();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].row, 0);
        assert_eq!(rows[0].mask, &[0x0f0f_0f0f, 0x00ff_00ff]);
    }

    #[test]
    fn predict_hetero_prestage_single_and_ceiling_cap_matches_causal_selector() {
        let ladder = SplitLadder {
            is_narrow: false,
            batch_capacity: 64,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: 0,
            verifiers: vec![
                SplitVerifyEntry {
                    graph_index: 1,
                    packed_token_capacity: 128,
                    binds_packed_grammar_mask: false,
                },
                SplitVerifyEntry {
                    graph_index: 2,
                    packed_token_capacity: 256,
                    binds_packed_grammar_mask: false,
                },
                SplitVerifyEntry {
                    graph_index: 3,
                    packed_token_capacity: 512,
                    binds_packed_grammar_mask: false,
                },
            ],
        };
        let mut ctrl = SplitDepthController::default();
        let conf = [0.95f32; 7];
        let duration_for = |e: &SplitVerifyEntry| Some(match e.packed_token_capacity {
            128 => 50_000_000,
            256 => 90_000_000,
            _ => 180_000_000,
        });

        // 1. Single eligible rung (`verify_budget = 128`, `live = 64`).
        let lanes_single: Vec<SplitLaneInput<'_>> = (0..64)
            .map(|s| SplitLaneInput {
                slot: s,
                generation: 1,
                ceiling: 8,
                confidence: &conf,
            })
            .collect();
        let (pre, needs_audit) = ctrl
            .predict_hetero_prestage(&ladder, 64, 64 * 8, 128, Some(200_000_000))
            .expect("single eligible rung must prestage immediately");
        assert!(!needs_audit);
        let causal = ctrl.choose_hetero_verify_entry_causal(
            &ladder,
            &lanes_single,
            128,
            Some(200_000_000),
            duration_for,
        );
        assert_eq!(pre.graph_index, causal.graph_index);
        assert_eq!(pre.packed_token_capacity, causal.packed_token_capacity);

        // 2. Host ceiling-capped wave (`total_ceiling = 128 <= first rung 128`, multi-rung budget 512).
        let lanes_capped: Vec<SplitLaneInput<'_>> = (0..64)
            .map(|s| SplitLaneInput {
                slot: s,
                generation: 1,
                ceiling: 2,
                confidence: &conf,
            })
            .collect();
        let (pre_cap, needs_audit_cap) = ctrl
            .predict_hetero_prestage(&ladder, 64, 128, 512, Some(200_000_000))
            .expect("ceiling-capped wave must prestage immediately");
        assert!(!needs_audit_cap);
        let causal_cap = ctrl.choose_hetero_verify_entry_causal(
            &ladder,
            &lanes_capped,
            512,
            Some(200_000_000),
            duration_for,
        );
        assert_eq!(pre_cap.graph_index, causal_cap.graph_index);
        assert_eq!(pre_cap.packed_token_capacity, causal_cap.packed_token_capacity);
    }

    #[test]
    fn remaining_one_ceiling_lane_contributes_zero_delta_e_and_steals_no_verify_budget() {
        let ladder = SplitLadder {
            is_narrow: false,
            batch_capacity: 16,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: 0,
            verifiers: vec![
                SplitVerifyEntry {
                    graph_index: 1,
                    packed_token_capacity: 16,
                    binds_packed_grammar_mask: false,
                },
                SplitVerifyEntry {
                    graph_index: 2,
                    packed_token_capacity: 32,
                    binds_packed_grammar_mask: false,
                },
                SplitVerifyEntry {
                    graph_index: 3,
                    packed_token_capacity: 64,
                    binds_packed_grammar_mask: false,
                },
            ],
        };
        let ctrl = SplitDepthController::default();
        let high_conf = [0.99f32; 7];
        // All 16 lanes have remaining == 1 (ceiling == 1): even with high raw confidence or empty
        // confidence, delta_e across wider rungs must be strictly 0 and selector must pick P=16.
        let lanes_with_conf: Vec<SplitLaneInput<'_>> = (0..16)
            .map(|s| SplitLaneInput {
                slot: s,
                generation: 1,
                ceiling: 1,
                confidence: &high_conf,
            })
            .collect();
        let lanes_empty_conf: Vec<SplitLaneInput<'_>> = (0..16)
            .map(|s| SplitLaneInput {
                slot: s,
                generation: 1,
                ceiling: 1,
                confidence: &[],
            })
            .collect();
        let (exp_a, de_a) = ctrl.causal_rung_matrix(&lanes_with_conf, &[16, 32, 64]);
        let (exp_b, de_b) = ctrl.causal_rung_matrix(&lanes_empty_conf, &[16, 32, 64]);
        assert_eq!(exp_a[..3], [16.0, 16.0, 16.0]);
        assert_eq!(exp_b[..3], [16.0, 16.0, 16.0]);
        assert!(de_a.iter().all(|&d| d.abs() < 1e-12));
        assert!(de_b.iter().all(|&d| d.abs() < 1e-12));
        let chosen = ctrl.choose_hetero_verify_entry_causal(
            &ladder,
            &lanes_empty_conf,
            64,
            Some(500_000_000),
            |e| Some(e.packed_token_capacity as u64 * 1_000_000),
        );
        assert_eq!(chosen.packed_token_capacity, 16);
    }

    #[test]
    fn hetero_split_prestage_offcard_ab_c256_to_c2048_with_regime_shifts() {
        // 120-wave off-card A/B across C256..C2048 multi-rung HeteroSplit ladders with a mid-run
        // confidence regime collapse at wave 60 (high -> low confidence behind a short sibling
        // prefill): measures shadow pre-stage hit rate vs legacy 0% multi-rung pre-staging and
        // verifies 1-wave regime drift recovery.
        for &(label, batch, packeds) in &[
            ("C256-b64", 64usize, [128usize, 256, 384, 512]),
            ("C512-b128", 128, [256, 512, 768, 1024]),
            ("C1024-b256", 256, [512, 768, 1024, 1536]),
            ("C2048-b512", 512, [768, 1024, 1536, 2048]),
        ] {
            let ladder = SplitLadder {
                is_narrow: false,
                batch_capacity: batch,
                token_capacity: 8,
                draft_tokens: 7,
                proposal_graph: 0,
                verifiers: packeds
                    .iter()
                    .enumerate()
                    .map(|(i, &p)| SplitVerifyEntry {
                        graph_index: i + 1,
                        packed_token_capacity: p,
                        binds_packed_grammar_mask: false,
                    })
                    .collect(),
            };
            let verify_budget = packeds[3];
            let prefill_floor_ns = Some(140_000_000u64);
            let prop_ns = 35_000_000u64;
            let prefill_wave_ns = Some(prop_ns + 140_000_000u64);
            let duration_for = |e: &SplitVerifyEntry| {
                let frac = e.packed_token_capacity as f64 / batch as f64;
                Some((prop_ns as f64 + 60_000_000.0 * frac) as u64)
            };
            let high_conf = [0.92f32, 0.88, 0.84, 0.78, 0.72, 0.65, 0.58];
            let low_conf = [0.18f32, 0.12, 0.08, 0.05, 0.04, 0.03, 0.02];

            let mut ctrl = SplitDepthController::default();
            let mut shadow_prestaged = 0usize;
            let mut midpoint_elected = 0usize;
            let mut regime_fallbacks = 0usize;
            let mut recovered_wave = None;
            let mut expected_low_packed = None;

            for wave in 0..120usize {
                let conf = if wave < 60 { &high_conf } else { &low_conf };
                let lanes: Vec<SplitLaneInput<'_>> = (0..batch)
                    .map(|s| SplitLaneInput {
                        slot: s,
                        generation: 1,
                        ceiling: 8,
                        confidence: conf,
                    })
                    .collect();
                if wave == 60 {
                    expected_low_packed = Some(
                        ctrl.choose_hetero_verify_entry_causal(
                            &ladder,
                            &lanes,
                            verify_budget,
                            prefill_wave_ns,
                            duration_for,
                        )
                        .packed_token_capacity,
                    );
                }
                if let Some((entry, needs_audit)) = ctrl.predict_hetero_prestage(
                    &ladder,
                    batch,
                    batch * 8,
                    verify_budget,
                    prefill_floor_ns,
                ) {
                    assert!(needs_audit, "[{label}] multi-rung prestage must audit");
                    let packed = entry.packed_token_capacity;
                    shadow_prestaged += 1;
                    if !ctrl.observe_hetero_prestage_retrospective(
                        &ladder,
                        &lanes,
                        verify_budget,
                        prefill_floor_ns,
                        prefill_wave_ns,
                        packed,
                        duration_for,
                    ) {
                        regime_fallbacks += 1;
                    }
                } else {
                    midpoint_elected += 1;
                    let chosen = ctrl.choose_hetero_verify_entry_causal(
                        &ladder,
                        &lanes,
                        verify_budget,
                        prefill_wave_ns,
                        duration_for,
                    );
                    let chosen_packed = chosen.packed_token_capacity;
                    if wave >= 60
                        && recovered_wave.is_none()
                        && Some(chosen_packed) == expected_low_packed
                    {
                        recovered_wave = Some(wave);
                    }
                    ctrl.observe_hetero_midpoint(
                        &ladder,
                        verify_budget,
                        prefill_floor_ns,
                        chosen_packed,
                    );
                }
            }
            let pct = shadow_prestaged as f64 * 100.0 / 120.0;
            eprintln!(
                "Flare HeteroSplit Prestage A/B [{label}]: legacy_shadow=0/120 (0.0%) -> settled_shadow={shadow_prestaged}/120 ({pct:.1}%), midpoint={midpoint_elected}, regime_fallbacks={regime_fallbacks}, recovered_wave={recovered_wave:?}"
            );
            assert!(
                shadow_prestaged >= 100,
                "[{label}] expected >=100/120 shadow-prestaged multi-rung HeteroSplit waves, got {shadow_prestaged}"
            );
            assert!(
                regime_fallbacks <= 1,
                "[{label}] expected at most 1 regime fallback across wave-60 shift, got {regime_fallbacks}"
            );
            assert!(
                recovered_wave.is_some_and(|w| w <= 61),
                "[{label}] expected 1-wave recovery at wave 60 or 61, got {recovered_wave:?}"
            );
        }
    }

    #[test]
    fn hetero_prestage_resets_stale_entry_on_lookup_miss_and_demand_fallback() {
        let ladder = SplitLadder {
            is_narrow: false,
            batch_capacity: 64,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: 0,
            verifiers: vec![
                SplitVerifyEntry {
                    graph_index: 1,
                    packed_token_capacity: 64,
                    binds_packed_grammar_mask: true,
                },
                SplitVerifyEntry {
                    graph_index: 2,
                    packed_token_capacity: 128,
                    binds_packed_grammar_mask: true,
                },
                SplitVerifyEntry {
                    graph_index: 3,
                    packed_token_capacity: 256,
                    binds_packed_grammar_mask: true,
                },
            ],
        };
        let mut ctrl = SplitDepthController::default();
        let verify_budget = 256;
        let floor = Some(100_000_000u64);

        // Warm up 3 waves settling on `packed = 64`.
        for _ in 0..3 {
            ctrl.observe_hetero_midpoint(&ladder, verify_budget, floor, 64);
        }
        assert_eq!(
            ctrl.predict_hetero_prestage(&ladder, 32, 256, verify_budget, floor)
                .map(|(e, a)| (e.packed_token_capacity, a)),
            Some((64, true))
        );

        // Now `live_lanes = 96` excludes `packed = 64` from eligible rungs: lookup miss must reset
        // the stale settled state so returning to `live_lanes = 32` does not reuse stale `64`.
        assert!(
            ctrl.predict_hetero_prestage(&ladder, 96, 512, verify_budget, floor)
                .is_none()
        );
        assert!(
            ctrl.predict_hetero_prestage(&ladder, 32, 256, verify_budget, floor)
                .is_none(),
            "stale settled entry must be cleared on eligible-lookup miss"
        );

        // Re-settle on `packed = 128`, then invalidate via demand-fallback hook.
        for _ in 0..3 {
            ctrl.observe_hetero_midpoint(&ladder, verify_budget, floor, 128);
        }
        assert_eq!(
            ctrl.predict_hetero_prestage(&ladder, 32, 256, verify_budget, floor)
                .map(|(e, a)| (e.packed_token_capacity, a)),
            Some((128, true))
        );
        ctrl.invalidate_hetero_prestage(&ladder, verify_budget, floor);
        assert!(
            ctrl.predict_hetero_prestage(&ladder, 32, 256, verify_budget, floor)
                .is_none(),
            "demand fallback must invalidate settled hetero_prestage entry"
        );
    }

    #[test]
    fn hetero_prestage_map_is_bounded_and_clears_on_mode_transition() {
        let ladder = SplitLadder {
            is_narrow: false,
            batch_capacity: 64,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: 0,
            verifiers: vec![
                SplitVerifyEntry {
                    graph_index: 1,
                    packed_token_capacity: 128,
                    binds_packed_grammar_mask: true,
                },
                SplitVerifyEntry {
                    graph_index: 2,
                    packed_token_capacity: 256,
                    binds_packed_grammar_mask: true,
                },
            ],
        };
        let mut ctrl = SplitDepthController::default();
        // Settle bucket 0 (`streak = 3`) first, then flood `MAX_HETERO_PRESTAGE_ENTRIES + 64`
        // distinct unsettled buckets (`streak = 1`).
        for _ in 0..3 {
            ctrl.observe_hetero_midpoint(&ladder, 256, Some(0), 256);
        }
        for b in 1..=(MAX_HETERO_PRESTAGE_ENTRIES + 64) {
            let floor_ns = Some((b as u64) * HETERO_PREFILL_FLOOR_BUCKET_NS);
            ctrl.observe_hetero_midpoint(&ladder, 256, floor_ns, 128);
        }
        assert_eq!(ctrl.hetero_prestage.len(), MAX_HETERO_PRESTAGE_ENTRIES);
        assert!(
            ctrl.predict_hetero_prestage(&ladder, 32, 256, 256, Some(0))
                .is_some(),
            "settled entry (streak=3) must survive eviction ahead of unsettled entries (streak=1)"
        );
        ctrl.clear_hetero_prestage();
        assert!(ctrl.hetero_prestage.is_empty());
        assert!(
            ctrl.predict_hetero_prestage(&ladder, 32, 256, 256, Some(0))
                .is_none()
        );
    }

    #[test]
    fn packed_grammar_scratch_allows_none_drafts_for_draft_independent_lanes_and_rejects_streaming()
    {
        use crate::execution::GraphKind;
        use crate::model::{Admission, AdmissionGrammar, CoreParameters, PromptData};
        use crate::scheduler::{RequestHandle, ScheduledLane};
        use serde_json::json;

        let tok = crate::grammar::GrammarCompiler::new(
            &tokenizers::Tokenizer::from_bytes(
                json!({
                    "version": "1.0",
                    "model": {
                        "type": "BPE",
                        "vocab": { "a": 0, "b": 1, "{": 2, "}": 3, "<eos>": 4 },
                        "merges": []
                    },
                    "added_tokens": [
                        { "id": 4, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
                    ],
                    "decoder": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false }
                })
                .to_string()
                .as_bytes(),
            )
            .unwrap(),
            32,
            &[4],
            &[],
        )
        .unwrap();
        let mut grammar = tok.compile_lark("start: \"a\" \"b\"").unwrap();
        let mask_words = 1usize;
        let layout = PackedGrammarLayout {
            batch_capacity: 2,
            width: 8,
            draft_depth: 7,
            mask_words,
        };
        let make_admission = |slot: u32, mask: Vec<i32>| {
            Some(Admission {
                handle: RequestHandle { slot, generation: 1 },
                sampling: Default::default(),
                core_parameters: CoreParameters::default(),
                max_new_tokens: 8,
                prompt: vec![0],
                data: PromptData::default(),
                grammar: AdmissionGrammar::Masked(mask),
                ignore_eos: false,
                prompt_logprobs: false,
            })
        };
        let admissions = vec![
            make_admission(0, vec![0b0001]),
            make_admission(1, vec![0b0010]),
        ];

        // Case 1: slot 0 is a streaming grammar with `lane.tokens == 1` (draft-independent);
        // slot 1 is a one-shot admission mask (`grammar = None`) with `lane.tokens == 8`
        // (draft-independent). `drafts = None` must succeed with exact position-0 masks.
        let step_ok = ScheduledStep {
            kind: GraphKind::Speculative,
            batch_capacity: 2,
            token_capacity: 8,
            draft_tokens: 7,
            packed_token_capacity: 16,
            mixed: None,
            lanes: vec![
                ScheduledLane {
                    request: RequestHandle { slot: 0, generation: 1 },
                    start_position: 1,
                    tokens: 1,
                },
                ScheduledLane {
                    request: RequestHandle { slot: 1, generation: 1 },
                    start_position: 1,
                    tokens: 8,
                },
            ],
            requires_feedback: true,
        };
        let mut scratch = PackedGrammarScratch::default();
        scratch
            .build_active_with_optional_drafts(
                layout,
                &step_ok,
                None,
                &admissions,
                [(0usize, Some(&mut grammar)), (1usize, None)],
            )
            .expect("draft-independent lanes must build active masks with drafts = None");
        let rows = scratch.borrow_rows();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].row, 0);
        assert_eq!(rows[0].mask, grammar.mask());
        assert_eq!(rows[1].row, 1);
        assert_eq!(rows[1].mask, &[0b0010]);

        // Case 2: slot 0 has streaming grammar with `lane.tokens == 4` (>1) -> `drafts = None`
        // must fail closed.
        let mut step_dep = step_ok;
        step_dep.lanes[0].tokens = 4;
        let err = scratch
            .build_active_with_optional_drafts(
                layout,
                &step_dep,
                None,
                &admissions,
                [(0usize, Some(&mut grammar)), (1usize, None)],
            )
            .expect_err("draft-dependent streaming grammar lane must reject drafts = None");
        assert!(err.to_string().contains("packed_grammar_drafts"), "{err}");
    }

    #[test]
    fn masked_settled_dp_ep_and_hetero_offcard_midpoint_deferral_ab_c256_to_c2048() {
        use crate::execution::dp_ep::{
            DpEpCatalog, DpEpGraphInfo, DpEpSplitLadder, DpEpSplitVerifyAction, DpEpVerifyEntry,
            DpEpWaveDecision,
        };
        use crate::execution::{CollectiveClass, GraphKind, SpeculativeRole};
        use crate::execution::split_chain::DpEpSplitChain;

        let high_conf = [0.92f32, 0.88, 0.84, 0.78, 0.72, 0.65, 0.58];
        let low_conf = [0.18f32, 0.12, 0.08, 0.05, 0.04, 0.03, 0.02];

        for &(label, batch, packeds) in &[
            ("C256-b64", 64usize, [128usize, 256, 384, 512]),
            ("C512-b128", 128, [256, 512, 768, 1024]),
            ("C1024-b256", 256, [512, 768, 1024, 1536]),
            ("C2048-b512", 512, [1024, 1280, 1536, 2048]),
        ] {
            // --- Part 1: Masked DP-EP SplitSpeculative via DpEpSplitChain ---
            let make_info = |index: usize, packed: usize| DpEpGraphInfo {
                index,
                kind: GraphKind::Speculative,
                role: Some(SpeculativeRole::SplitVerify),
                binds_packed_grammar_mask: true,
                collective_class: CollectiveClass::FullMainOnly,
                batch_capacity: batch,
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
            let dp_ladder = DpEpSplitLadder {
                is_narrow: false,
                batch_capacity: batch,
                token_capacity: 8,
                draft_tokens: 7,
                proposal_graph: 0,
                verifiers: packeds
                    .iter()
                    .enumerate()
                    .map(|(i, &p)| DpEpVerifyEntry {
                        graph_index: i + 1,
                        packed_token_capacity: p,
                        binds_packed_grammar_mask: true,
                    })
                    .collect(),
            };
            let mut graphs = vec![make_info(0, 0)];
            for (i, &p) in packeds.iter().enumerate() {
                graphs.push(make_info(i + 1, p));
            }
            let catalog = DpEpCatalog {
                world_size: 4,
                ep_hetero_recv_tokens: 0,
                ep_max_local_tokens: 0,
                effective_ep_max_local_tokens: 0,
                dp_ep_narrow_max_fleet_concurrency: 0,
                graphs,
                wide_indices: (0..=4).collect(),
                narrow_indices: Vec::new(),
                split_ladders: vec![dp_ladder.clone()],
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
                speculative_indices: (1..=4).collect(),
                width_one_speculative_indices: Vec::new(),
            };
            let decision = DpEpWaveDecision::SplitSpeculative {
                batch_capacity: batch,
                token_capacity: 8,
                draft_tokens: 7,
                proposal_graph: 0,
                active_ranks: vec![true; 4],
            };
            let ctrl = SplitDepthController::default();
            let chain = DpEpSplitChain::new(4);
            let mut baseline_mid_ns = 0u128;
            let mut deferred_mid_ns = 0u128;
            let mut midpoint_barriers = 0usize;
            let mut deferred_waves = 0usize;

            for wave in 0..120usize {
                let conf = if wave < 60 { &high_conf } else { &low_conf };
                let lanes: Vec<SplitLaneInput<'_>> = (0..batch)
                    .map(|s| SplitLaneInput {
                        slot: s,
                        generation: 1,
                        ceiling: 8,
                        confidence: conf,
                    })
                    .collect();

                // Baseline: 100% of grammar-masked waves compute bid at midpoint + block on barrier.
                let t0 = std::time::Instant::now();
                let base_bid = ctrl.build_dp_ep_bid(batch, 8, 7, packeds[3], &lanes, &packeds);
                baseline_mid_ns += t0.elapsed().as_nanos();

                // Mixed grammar wave: rank 0 grammar-masked, ranks 1..3 unmasked.
                for r in 0..4 {
                    chain.record_pre_wave(r, r == 0, batch);
                }
                let seq = (wave + 1) as u64;
                if let Some(assigned) = chain.resolve_wave(seq, 0, &catalog, &decision) {
                    assert!(assigned.masked_midpoint_defer);
                    for r in 1..4 {
                        let peer = chain.resolve_wave(seq, r, &catalog, &decision).unwrap();
                        assert!(!peer.masked_midpoint_defer);
                    }
                    deferred_waves += 1;
                    // Zero midpoint bid CPU & zero cross-rank midpoint barrier; retrospective bid
                    // runs in Phase-2 GPU shadow.
                    for r in 0..4 {
                        chain.record_chained_bid(r, base_bid.clone());
                    }
                } else {
                    for r in 1..4 {
                        assert!(chain.resolve_wave(seq, r, &catalog, &decision).is_none());
                    }
                    midpoint_barriers += 1;
                    let t1 = std::time::Instant::now();
                    let live_bid = ctrl.build_dp_ep_bid(batch, 8, 7, packeds[3], &lanes, &packeds);
                    deferred_mid_ns += t1.elapsed().as_nanos();
                    let chosen_idx = if wave < 60 { 2 } else { 0 };
                    let action = DpEpSplitVerifyAction::Verify(dp_ladder.verifiers[chosen_idx]);
                    for r in 0..4 {
                        chain.record_midpoint_action(
                            r,
                            (false, batch, 8, 7),
                            packeds[chosen_idx],
                            action,
                            live_bid.clone(),
                        );
                    }
                }
            }
            let (_, _, dp_fallbacks) = chain.stats();
            let base_us = baseline_mid_ns as f64 / (120.0 * 1_000.0);
            let new_us = deferred_mid_ns as f64 / (120.0 * 1_000.0);
            let dp_pct = 100.0 * deferred_waves as f64 / 120.0;
            eprintln!(
                "Flare Masked DP-EP Midpoint Deferral A/B [{label}]: deferred={deferred_waves}/120 ({dp_pct:.1}%), midpoint_barriers=120->{midpoint_barriers}, midpoint_causal_cpu={base_us:.1}->{new_us:.1} us/wave, regime_fallbacks={dp_fallbacks}"
            );
            assert!(
                deferred_waves >= 100,
                "[{label}] expected >=100/120 deferred masked DP-EP waves, got {deferred_waves}"
            );
            assert!(
                dp_fallbacks >= 1,
                "[{label}] expected retrospective audit to catch wave-60 regime shift"
            );

            // --- Part 2: Masked HeteroSplit Midpoint Deferral ---
            let h_ladder = SplitLadder {
                is_narrow: false,
                batch_capacity: batch,
                token_capacity: 8,
                draft_tokens: 7,
                proposal_graph: 0,
                verifiers: packeds
                    .iter()
                    .enumerate()
                    .map(|(i, &p)| SplitVerifyEntry {
                        graph_index: i + 1,
                        packed_token_capacity: p,
                        binds_packed_grammar_mask: true,
                    })
                    .collect(),
            };
            let verify_budget = packeds[3];
            let prefill_floor_ns = Some(140_000_000u64);
            let prefill_wave_ns = Some(175_000_000u64);
            let duration_for = |e: &SplitVerifyEntry| {
                let frac = e.packed_token_capacity as f64 / batch as f64;
                Some((35_000_000.0 + 60_000_000.0 * frac) as u64)
            };
            let mut h_ctrl = SplitDepthController::default();
            let mut h_base_ns = 0u128;
            let mut h_mid_ns = 0u128;
            let mut h_deferred = 0usize;
            let mut h_midpoint = 0usize;
            let mut h_fallbacks = 0usize;
            let mut h_recovered = None;
            let mut h_expected_low = None;

            for wave in 0..120usize {
                let conf = if wave < 60 { &high_conf } else { &low_conf };
                let lanes: Vec<SplitLaneInput<'_>> = (0..batch)
                    .map(|s| SplitLaneInput {
                        slot: s,
                        generation: 1,
                        ceiling: 8,
                        confidence: conf,
                    })
                    .collect();
                let t0 = std::time::Instant::now();
                let base_choice = h_ctrl.choose_hetero_verify_entry_causal(
                    &h_ladder,
                    &lanes,
                    verify_budget,
                    prefill_wave_ns,
                    duration_for,
                );
                h_base_ns += t0.elapsed().as_nanos();
                if wave == 60 {
                    h_expected_low = Some(base_choice.packed_token_capacity);
                }

                if let Some((entry, needs_audit)) = h_ctrl.predict_hetero_prestage(
                    &h_ladder,
                    batch,
                    batch * 8,
                    verify_budget,
                    prefill_floor_ns,
                ) {
                    assert!(needs_audit);
                    let chosen_packed = entry.packed_token_capacity;
                    h_deferred += 1;
                    // Midpoint causal CPU = 0 ns; retrospective audit runs in Phase-2 shadow.
                    if !h_ctrl.observe_hetero_prestage_retrospective(
                        &h_ladder,
                        &lanes,
                        verify_budget,
                        prefill_floor_ns,
                        prefill_wave_ns,
                        chosen_packed,
                        duration_for,
                    ) {
                        h_fallbacks += 1;
                    }
                } else {
                    h_midpoint += 1;
                    let t1 = std::time::Instant::now();
                    let chosen = h_ctrl.choose_hetero_verify_entry_causal(
                        &h_ladder,
                        &lanes,
                        verify_budget,
                        prefill_wave_ns,
                        duration_for,
                    );
                    h_mid_ns += t1.elapsed().as_nanos();
                    let chosen_packed = chosen.packed_token_capacity;
                    if wave >= 60
                        && h_recovered.is_none()
                        && Some(chosen_packed) == h_expected_low
                    {
                        h_recovered = Some(wave);
                    }
                    h_ctrl.observe_hetero_midpoint(
                        &h_ladder,
                        verify_budget,
                        prefill_floor_ns,
                        chosen_packed,
                    );
                }
            }
            let h_pct = 100.0 * h_deferred as f64 / 120.0;
            let h_base_us = h_base_ns as f64 / (120.0 * 1_000.0);
            let h_new_us = h_mid_ns as f64 / (120.0 * 1_000.0);
            eprintln!(
                "Flare Masked HeteroSplit Midpoint Deferral A/B [{label}]: deferred={h_deferred}/120 ({h_pct:.1}%), midpoint_causal=120->{h_midpoint}, midpoint_causal_cpu={h_base_us:.1}->{h_new_us:.1} us/wave, regime_fallbacks={h_fallbacks}, recovered_wave={h_recovered:?}"
            );
            assert!(
                h_deferred >= 100,
                "[{label}] expected >=100/120 deferred masked HeteroSplit waves, got {h_deferred}"
            );
            assert!(
                h_fallbacks <= 1,
                "[{label}] expected <=1 regime fallback on wave-60 shift, got {h_fallbacks}"
            );
            assert!(
                h_recovered.is_some_and(|w| w <= 61),
                "[{label}] expected 1-wave recovery at wave 60 or 61, got {h_recovered:?}"
            );
        }
    }

    #[test]
    fn causal_rung_matrix_winner_matches_general_binary_heap_bit_for_bit_d5_and_d7() {
        let mut ctrl = SplitDepthController::default();

        // Warm population, conditional transition bins, and per-slot calibration across
        // alternating D=7 and D=5 rounds so both inline cached factors and cold population
        // fallbacks are exercised.
        let warm_conf7 = [0.91f32, 0.84, 0.76, 0.68, 0.58, 0.44, 0.30];
        let warm_conf5 = [0.88f32, 0.79, 0.66, 0.52, 0.37];
        for step in 0..12usize {
            let mut outcomes = Vec::new();
            for s in 0..32usize {
                if step % 2 == 0 {
                    outcomes.push(SplitLaneOutcome {
                        slot: s * 3,
                        generation: 10 + (s as i64 % 3),
                        offered: 7,
                        accepted: (s + step) % 8,
                        confidence: &warm_conf7,
                        survival: None,
                    });
                } else {
                    outcomes.push(SplitLaneOutcome {
                        slot: s * 3,
                        generation: 10 + (s as i64 % 3),
                        offered: 5,
                        accepted: (s + step) % 6,
                        confidence: &warm_conf5,
                        survival: None,
                    });
                }
            }
            let (w, d, p) = if step % 2 == 0 {
                (8, 7, 128)
            } else {
                (6, 5, 96)
            };
            ctrl.observe_round(false, 32, w, d, p, 45_000, true, 96, &outcomes);
        }

        let mut rng = 0x51a7_c0de_2026_1212u64;
        let mut next_u64 = || -> u64 {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            rng.wrapping_mul(0x2545_f491_4f6c_dd1d)
        };

        for &draft_depth in &[5usize, 7usize] {
            let max_w = draft_depth + 1;
            for &lane_count in &[1usize, 2, 4, 8, 9, 16, 17, 32, 64, 128, 256, 512] {
                let mut conf_rows: Vec<Vec<f32>> = Vec::with_capacity(lane_count);
                let mut lanes: Vec<SplitLaneInput<'_>> = Vec::with_capacity(lane_count);
                for _ in 0..lane_count {
                    let mut row = Vec::with_capacity(draft_depth);
                    for d in 0..draft_depth {
                        let r = next_u64();
                        let c = match r % 19 {
                            0 => 0.0f32,
                            1 => 1.0f32,
                            2 => f32::NAN,
                            // Deliberate exact ties across slots to verify tie-break parity.
                            3..=5 => 0.75f32 - (d as f32) * 0.05,
                            _ => ((r >> 16) % 1000) as f32 / 1000.0,
                        };
                        row.push(c);
                    }
                    conf_rows.push(row);
                }
                for (i, row) in conf_rows.iter().enumerate() {
                    let ceiling = match i % 7 {
                        0 => 1,
                        1 => (max_w / 2).max(2),
                        _ => max_w,
                    };
                    lanes.push(SplitLaneInput {
                        slot: (lane_count - 1 - i) * 3,
                        generation: 10 + (i as i64 % 4),
                        ceiling,
                        confidence: row.as_slice(),
                    });
                }
                let packeds = [
                    lane_count,
                    lane_count + (lane_count / 2).max(1),
                    lane_count * 2,
                    lane_count * 3,
                    lane_count * 4,
                    lane_count * max_w,
                ];
                let min_floor = if lane_count >= 16 { lane_count + 1 } else { 0 };
                let (got_exp, got_de) =
                    ctrl.causal_rung_matrix_with_floor(&lanes, &packeds, min_floor);
                let (ref_exp, ref_de) =
                    ctrl.causal_rung_matrix_general(&lanes, &packeds, min_floor);
                for r in 0..MAX_DP_EP_SPLIT_RUNGS {
                    assert_eq!(
                        got_exp[r].to_bits(),
                        ref_exp[r].to_bits(),
                        "D={draft_depth} lanes={lane_count} expected_at[{r}]: got={} ref={}",
                        got_exp[r],
                        ref_exp[r]
                    );
                }
                for p in 0..MAX_DP_EP_SPLIT_PAIRS {
                    assert_eq!(
                        got_de[p].to_bits(),
                        ref_de[p].to_bits(),
                        "D={draft_depth} lanes={lane_count} delta_e[{p}]: got={} ref={}",
                        got_de[p],
                        ref_de[p]
                    );
                }
            }
        }
    }

    #[test]
    fn demanded_verify_tokens_matches_sorted_prefix_survivals_oracle_d5_and_d7() {
        let mut rng = 0xfeed_face_cafe_beefu64;
        let mut next_u64 = || -> u64 {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            rng.wrapping_mul(0x2545_f491_4f6c_dd1d)
        };
        for &drafts in &[5usize, 7usize] {
            for &lanes in &[0usize, 1, 4, 16, 64, 256, 512] {
                let mut confidence = Vec::with_capacity(lanes);
                let mut ceilings = Vec::with_capacity(lanes);
                for i in 0..lanes {
                    let mut row = Vec::with_capacity(drafts);
                    for _ in 0..drafts {
                        let r = next_u64();
                        let v = match r % 23 {
                            0 => f32::NAN,
                            1 => f32::INFINITY,
                            2 => -0.5,
                            3 => 1.5,
                            4 => 0.25,
                            _ => ((r >> 12) % 1000) as f32 / 1000.0,
                        };
                        row.push(v);
                    }
                    confidence.push(row);
                    ceilings.push(if i % 9 == 0 { 1 } else { 1 + (i % (drafts + 1)) });
                }
                let got = demanded_verify_tokens(&confidence, &ceilings, drafts);
                let want = if lanes == 0 {
                    0
                } else {
                    lanes
                        + sorted_prefix_survivals(&confidence, &ceilings, drafts)
                            .into_iter()
                            .take_while(|&p| p >= COLD_USEFUL_SURVIVAL_THRESHOLD)
                            .count()
                };
                assert_eq!(got, want, "drafts={drafts} lanes={lanes}");
            }
        }
    }

    #[test]
    fn split_catalog_and_packed_grammar_scratch_support_export2_d5_w6_and_mixed_width_1_6_8() {
        use crate::model::CoreParameters;
        use serde_json::json;

        let make_graph =
            |name: &str, handle: usize, width: usize, drafts: usize, packed: usize, conf: usize, mask: bool| {
                GraphDescriptor {
                    name: name.into(),
                    kind: GraphKind::Speculative,
                    sampling_mode: crate::execution::SamplingMode::General,
                    confidence_width: conf,
                    draft_tokens: drafts,
                    handle,
                    batch_capacity: 64,
                    token_capacity: width,
                    packed_token_capacity: packed,
                    prefill_capacity: 0,
                    estimated_duration_ns: 0,
                    input_bindings: if mask {
                        vec![InputBinding {
                            buffer_name: "packed_grammar_mask".into(),
                            host_offset: 0,
                            nbytes: 64 * 8 * 4,
                        }]
                    } else {
                        Vec::new()
                    },
                    tuned_bindings: Vec::new(),
                }
            };
        let manifest = ExecutionManifest {
            abi_version: crate::execution::ABI_VERSION,
            context: 1,
            device: 0,
            max_active: 64,
            completion_token_capacity: 8,
            input_frame_bytes: 0,
            async_transfer_channels: 0,
            queued_upload_module: None,
            async_transfers: None,
            buffers: vec![
                BufferDescriptor {
                    name: "packed_grammar_drafts".into(),
                    address: 0x1000,
                    nbytes: 64 * 7 * 4,
                    dtype: Dtype::Int32,
                    shape: vec![64, 7],
                    strides: vec![7, 1],
                },
                BufferDescriptor {
                    name: "packed_grammar_mask".into(),
                    address: 0x2000,
                    nbytes: 64 * 8 * 4,
                    dtype: Dtype::Int32,
                    shape: vec![64, 8, 1],
                    strides: vec![8, 1, 1],
                },
            ],
            graphs: vec![
                // Wide Export 2+ D=5 / W=6 ladder sharing width-8 packed grammar storage.
                make_graph("packed-proposal64x6-drafts5", 1, 6, 5, 64, 5, false),
                make_graph("packed-verify64x6-drafts5-tokens128", 2, 6, 5, 128, 0, true),
                make_graph("packed-verify64x6-drafts5-tokens256", 3, 6, 5, 256, 0, true),
                make_graph("packed-verify64x6-drafts5-tokens384", 4, 6, 5, 384, 0, true),
                // Narrow D=7 / W=8 ladder in the same dual-catalog manifest.
                make_graph("narrow-packed-proposal64x8-drafts7", 5, 8, 7, 64, 7, false),
                make_graph("narrow-packed-verify64x8-drafts7-tokens256", 6, 8, 7, 256, 0, true),
            ],
            tuning_graphs: Vec::new(),
            peer_copy_graphs: Vec::new(),
            engram: None,
            offload: None,
            cache: None,
            collectives: None,
            persistent_workers: Vec::new(),
        };
        let catalog = SplitCatalog::from_manifest(&manifest);
        let wide_d5 = catalog
            .ladder(false, 64, 6, 5)
            .expect("wide D=5/W=6 split ladder must register");
        assert_eq!(wide_d5.verifiers.len(), 3);
        let narrow_d7 = catalog
            .ladder(true, 64, 8, 7)
            .expect("narrow D=7/W=8 split ladder must register alongside wide D=5/W=6");
        assert_eq!(narrow_d7.verifiers.len(), 1);
        let shapes = catalog.packed_grammar_shapes();
        assert!(shapes.contains(&(64, 5, 6, 128, 6)));
        assert!(shapes.contains(&(64, 5, 6, 256, 6)));
        assert!(shapes.contains(&(64, 5, 6, 384, 6)));
        assert!(shapes.contains(&(64, 7, 8, 256, 8)));

        // Verify PackedGrammarScratch clamps a wide W=6/D=5 step to 6 positions even when
        // sharing a width-8 PackedGrammarLayout, and keeps slot_to_job clean on unconstrained waves.
        let tok = crate::grammar::GrammarCompiler::new(
            &tokenizers::Tokenizer::from_bytes(
                json!({
                    "version": "1.0",
                    "model": {
                        "type": "BPE",
                        "vocab": { "a": 0, "<eos>": 1 },
                        "merges": []
                    },
                    "added_tokens": [
                        { "id": 1, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
                    ],
                    "decoder": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false }
                })
                .to_string()
                .as_bytes(),
            )
            .unwrap(),
            32,
            &[1],
            &[],
        )
        .unwrap();
        let mut grammar = tok.compile_lark("start: \"a\"+").unwrap();
        let layout = catalog.packed_grammar_layout().unwrap();
        let admissions = vec![
            Some(Admission {
                handle: RequestHandle { slot: 0, generation: 1 },
                sampling: SamplingParameters::default(),
                core_parameters: CoreParameters::default(),
                max_new_tokens: 32,
                prompt: vec![0],
                data: PromptData::default(),
                grammar: AdmissionGrammar::Masked(grammar.mask().to_vec()),
                ignore_eos: false,
                prompt_logprobs: false,
            }),
            Some(Admission {
                handle: RequestHandle { slot: 1, generation: 1 },
                sampling: SamplingParameters::default(),
                core_parameters: CoreParameters::default(),
                max_new_tokens: 32,
                prompt: vec![0],
                data: PromptData::default(),
                grammar: AdmissionGrammar::Disabled,
                ignore_eos: false,
                prompt_logprobs: false,
            }),
        ];
        let step_d5 = ScheduledStep {
            kind: GraphKind::Speculative,
            batch_capacity: 64,
            token_capacity: 6,
            draft_tokens: 5,
            packed_token_capacity: 128,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 0, generation: 1 },
                start_position: 1,
                // Deliberately pass 8 > step.token_capacity (6) to verify clamping to step width.
                tokens: 8,
            }],
            requires_feedback: true,
        };
        let drafts = vec![vec![0i32; 7]];
        let mut scratch = PackedGrammarScratch::default();
        scratch
            .build_active(layout, &step_d5, &drafts, &admissions, [(0, Some(&mut grammar))])
            .unwrap();
        let rows = scratch.borrow_rows();
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows[0].mask.len(),
            6 * layout.mask_words,
            "W=6/D=5 step must clamp active grammar positions to step.token_capacity=6"
        );
        // Unconstrained wave leaves slot_to_job untouched and returns empty rows.
        let step_unconstrained = ScheduledStep {
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 1, generation: 1 },
                start_position: 1,
                tokens: 6,
            }],
            ..step_d5
        };
        scratch
            .build_active_with_optional_drafts(
                layout,
                &step_unconstrained,
                None,
                &admissions,
                std::iter::empty(),
            )
            .unwrap();
        assert!(scratch.borrow_rows().is_empty());
    }

    #[test]
    #[ignore = "CPU release microbenchmark; run with --release -- --ignored --nocapture"]
    fn split_speculative_winner_tree_and_demand_offcard_ab_c16_to_c2048() {
        let mut ctrl = SplitDepthController::default();
        let warm_conf7 = [0.90f32, 0.84, 0.76, 0.68, 0.56, 0.44, 0.31];
        let warm_outcomes: Vec<SplitLaneOutcome<'_>> = (0..64usize)
            .map(|s| SplitLaneOutcome {
                slot: s,
                generation: 1,
                offered: 7,
                accepted: 2 + (s % 6),
                confidence: &warm_conf7,
                survival: None,
            })
            .collect();
        for _ in 0..8 {
            ctrl.observe_round(false, 64, 8, 7, 256, 55_000, true, 220, &warm_outcomes);
        }

        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next_u64 = || -> u64 {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            rng.wrapping_mul(0x2545_f491_4f6c_dd1d)
        };

        for &(label, batch, d, packeds) in &[
            ("C16-b4-D7", 4usize, 7usize, [4usize, 8, 12, 16, 24, 32]),
            ("C64-b16-D7", 16, 7, [16, 32, 48, 64, 96, 128]),
            ("C256-b64-D7", 64, 7, [64, 128, 192, 256, 384, 512]),
            ("C512-b128-D7", 128, 7, [128, 256, 384, 512, 768, 1024]),
            ("C1024-b256-D7", 256, 7, [256, 512, 768, 1024, 1536, 2048]),
            ("C2048-b512-D7", 512, 7, [512, 768, 1024, 1536, 2048, 3072]),
            ("C1024-b256-D5", 256, 5, [256, 512, 768, 1024, 1280, 1536]),
            ("C2048-b512-D5", 512, 5, [512, 768, 1024, 1536, 2048, 3072]),
        ] {
            let conf_rows: Vec<Vec<f32>> = (0..batch)
                .map(|_| {
                    (0..d)
                        .map(|k| {
                            let jitter = ((next_u64() >> 16) % 250) as f32 / 1000.0;
                            (0.92 - 0.08 * k as f32 - jitter).clamp(0.05, 0.99)
                        })
                        .collect()
                })
                .collect();
            let lanes: Vec<SplitLaneInput<'_>> = conf_rows
                .iter()
                .enumerate()
                .map(|(i, row)| SplitLaneInput {
                    slot: i,
                    generation: 1,
                    ceiling: d + 1,
                    confidence: row.as_slice(),
                })
                .collect();
            let ceilings = vec![d + 1; batch];
            let iters = if batch >= 256 { 150usize } else { 500usize };

            // Warmup & bit-exact check
            let r_base = ctrl.causal_rung_matrix_general(&lanes, &packeds, batch * 2);
            let r_win = ctrl.causal_rung_matrix_with_floor(&lanes, &packeds, batch * 2);
            assert_eq!(r_base.0.map(f64::to_bits), r_win.0.map(f64::to_bits));
            assert_eq!(r_base.1.map(f64::to_bits), r_win.1.map(f64::to_bits));

            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                std::hint::black_box(ctrl.causal_rung_matrix_general(&lanes, &packeds, batch * 2));
            }
            let base_us = t0.elapsed().as_nanos() as f64 / (iters as f64 * 1_000.0);

            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                std::hint::black_box(ctrl.causal_rung_matrix_with_floor(&lanes, &packeds, batch * 2));
            }
            let win_us = t1.elapsed().as_nanos() as f64 / (iters as f64 * 1_000.0);

            let demand_iters = 2_000usize;
            let td0 = std::time::Instant::now();
            for _ in 0..demand_iters {
                let useful = sorted_prefix_survivals(&conf_rows, &ceilings, d)
                    .into_iter()
                    .take_while(|&p| p >= COLD_USEFUL_SURVIVAL_THRESHOLD)
                    .count();
                std::hint::black_box(batch + useful);
            }
            let demand_base_ns = td0.elapsed().as_nanos() as f64 / demand_iters as f64;

            let td1 = std::time::Instant::now();
            for _ in 0..demand_iters {
                std::hint::black_box(demanded_verify_tokens(&conf_rows, &ceilings, d));
            }
            let demand_new_ns = td1.elapsed().as_nanos() as f64 / demand_iters as f64;

            eprintln!(
                "Flare SplitSpec A/B [{label}]: causal_rung_matrix={base_us:.2}->{win_us:.2} us ({:.2}x), demanded_verify_tokens={demand_base_ns:.0}->{demand_new_ns:.0} ns ({:.2}x)",
                base_us / win_us.max(0.001),
                demand_base_ns / demand_new_ns.max(1.0)
            );
        }
    }

    #[test]
    fn split_catalog_max_packed_grammar_width_clamps_by_ladder_width_and_drafts() {
        let mut catalog = SplitCatalog {
            ladders: vec![
                SplitLadder {
                    is_narrow: false,
                    batch_capacity: 64,
                    token_capacity: 6,
                    draft_tokens: 5,
                    proposal_graph: 1,
                    verifiers: vec![SplitVerifyEntry {
                        graph_index: 2,
                        packed_token_capacity: 128,
                        binds_packed_grammar_mask: true,
                    }],
                },
                SplitLadder {
                    is_narrow: true,
                    batch_capacity: 16,
                    token_capacity: 8,
                    draft_tokens: 7,
                    proposal_graph: 3,
                    verifiers: vec![SplitVerifyEntry {
                        graph_index: 4,
                        packed_token_capacity: 64,
                        binds_packed_grammar_mask: false,
                    }],
                },
            ],
            packed_grammar: Some(PackedGrammarLayout {
                batch_capacity: 64,
                width: 8,
                draft_depth: 7,
                mask_words: 9,
            }),
        };
        assert_eq!(catalog.max_packed_grammar_width_for_family(false), 6);
        assert_eq!(catalog.max_packed_grammar_width_for_family(true), 0);
        assert_eq!(catalog.max_packed_grammar_width(), 6);

        // When drafts == 0 while token_capacity == 6, drafts + 1 == 1 clamps width to 1.
        catalog.ladders[0].draft_tokens = 0;
        assert_eq!(catalog.max_packed_grammar_width_for_family(false), 1);

        // When no verifier binds packed_grammar_mask, width drops to 0.
        catalog.ladders[0].verifiers[0].binds_packed_grammar_mask = false;
        assert_eq!(catalog.max_packed_grammar_width_for_family(false), 0);
        assert_eq!(catalog.max_packed_grammar_width(), 0);
    }

    #[test]
    fn choose_hetero_verify_entry_causal_for_grammar_prefers_binding_and_audits_consistently() {
        let ladder = SplitLadder {
            is_narrow: false,
            batch_capacity: 64,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: 1,
            verifiers: vec![
                SplitVerifyEntry {
                    graph_index: 10,
                    packed_token_capacity: 64,
                    binds_packed_grammar_mask: false,
                },
                SplitVerifyEntry {
                    graph_index: 11,
                    packed_token_capacity: 128,
                    binds_packed_grammar_mask: true,
                },
                SplitVerifyEntry {
                    graph_index: 12,
                    packed_token_capacity: 256,
                    binds_packed_grammar_mask: true,
                },
            ],
        };
        let conf = [0.20f32; 7];
        let lanes: Vec<SplitLaneInput<'_>> = (0..32usize)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &conf,
            })
            .collect();
        let mut ctrl = SplitDepthController::default();
        let dur = |entry: &SplitVerifyEntry| match entry.packed_token_capacity {
            64 => Some(10_000_000u64),
            128 => Some(40_000_000u64),
            256 => Some(80_000_000u64),
            _ => None,
        };
        // Unmasked low-confidence wave picks the smallest/fastest P=64.
        let unmasked = ctrl.choose_hetero_verify_entry_causal_for_grammar(
            &ladder,
            &lanes,
            256,
            Some(5_000_000),
            false,
            dur,
        );
        assert_eq!(unmasked.packed_token_capacity, 64);
        assert!(!unmasked.binds_packed_grammar_mask);

        // Draft-dependent masked wave restricts candidates to binding rungs -> picks P=128.
        let masked = ctrl.choose_hetero_verify_entry_causal_for_grammar(
            &ladder,
            &lanes,
            256,
            Some(5_000_000),
            true,
            dur,
        );
        assert_eq!(masked.packed_token_capacity, 128);
        assert!(masked.binds_packed_grammar_mask);

        // Retrospective audit with `require_packed_grammar_mask = true` agrees on P=128.
        ctrl.observe_hetero_midpoint_for_grammar(&ladder, 256, Some(5_000_000), true, 128);
        assert!(ctrl.observe_hetero_prestage_retrospective_for_grammar(
            &ladder,
            &lanes,
            256,
            Some(5_000_000),
            Some(5_000_000),
            128,
            true,
            dur,
        ));

        // When verify_budget=64 excludes every binding rung, safely falls back to P=64.
        let tight = ctrl.choose_hetero_verify_entry_causal_for_grammar(
            &ladder,
            &lanes,
            64,
            Some(5_000_000),
            true,
            dur,
        );
        assert_eq!(tight.packed_token_capacity, 64);
    }

    #[test]
    fn predict_hetero_prestage_for_grammar_prefers_binding_across_fast_and_settled_paths() {
        let ladder = SplitLadder {
            is_narrow: false,
            batch_capacity: 64,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: 1,
            verifiers: vec![
                SplitVerifyEntry {
                    graph_index: 10,
                    packed_token_capacity: 64,
                    binds_packed_grammar_mask: false,
                },
                SplitVerifyEntry {
                    graph_index: 11,
                    packed_token_capacity: 128,
                    binds_packed_grammar_mask: true,
                },
                SplitVerifyEntry {
                    graph_index: 12,
                    packed_token_capacity: 256,
                    binds_packed_grammar_mask: true,
                },
            ],
        };
        let mut ctrl = SplitDepthController::default();

        // 1. Fast path `second.is_none()` under verify_budget=128: two eligible rungs exist
        //    (P=64 non-binding, P=128 binding), so binding-filtered election has only P=128 ->
        //    fast-path pre-stage immediately returns `(P=128, false)` without waiting for warmup.
        let (single_binding, audit_single) = ctrl
            .predict_hetero_prestage_for_grammar(&ladder, 32, 256, 128, Some(5_000_000), true)
            .expect("single binding rung must hit pre-stage fast path");
        assert_eq!(single_binding.packed_token_capacity, 128);
        assert!(single_binding.binds_packed_grammar_mask);
        assert!(!audit_single);

        // 2. Fast path `total_ceiling <= first.packed_token_capacity`: with verify_budget=256 and
        //    total_ceiling=96 (exceeds non-binding P=64, fits binding P=128), `require_packed_grammar_mask=true`
        //    returns `(P=128, false)` directly, while `false` does NOT hit the P=64 ceiling cap.
        let (cap_binding, audit_cap) = ctrl
            .predict_hetero_prestage_for_grammar(&ladder, 32, 96, 256, Some(5_000_000), true)
            .expect("binding ceiling-cap fast path must select P=128");
        assert_eq!(cap_binding.packed_token_capacity, 128);
        assert!(cap_binding.binds_packed_grammar_mask);
        assert!(!audit_cap);
        assert!(
            ctrl.predict_hetero_prestage_for_grammar(&ladder, 32, 96, 256, Some(5_000_000), false)
                .is_none(),
            "unmasked cold multi-rung wave (96 > P=64) must wait for settled warmup"
        );

        // 3. Multi-rung settled paths for `require_packed_grammar_mask = false` vs `true` settle
        //    independently without clobbering each other's streak on alternating waves.
        for _ in 0..HETERO_PRESTAGE_WARMUP_STREAK {
            ctrl.observe_hetero_midpoint_for_grammar(&ladder, 256, Some(5_000_000), false, 64);
            ctrl.observe_hetero_midpoint_for_grammar(&ladder, 256, Some(5_000_000), true, 256);
        }
        let (settled_unmasked, audit_unmasked) = ctrl
            .predict_hetero_prestage_for_grammar(&ladder, 32, 256, 256, Some(5_000_000), false)
            .expect("unmasked wave must settle on P=64");
        assert_eq!(settled_unmasked.packed_token_capacity, 64);
        assert!(!settled_unmasked.binds_packed_grammar_mask);
        assert!(audit_unmasked);

        let (settled_masked, audit_masked) = ctrl
            .predict_hetero_prestage_for_grammar(&ladder, 32, 256, 256, Some(5_000_000), true)
            .expect("draft-dependent wave must settle independently on binding P=256");
        assert_eq!(settled_masked.packed_token_capacity, 256);
        assert!(settled_masked.binds_packed_grammar_mask);
        assert!(audit_masked);

        // 4. When verify_budget=64 leaves zero binding rungs, fallback still returns `(P=64, false)`
        //    matching `choose_hetero_verify_entry_causal_for_grammar`.
        let (fallback, audit_fb) = ctrl
            .predict_hetero_prestage_for_grammar(&ladder, 32, 256, 64, Some(5_000_000), true)
            .expect("budget-only fallback must still return P=64");
        assert_eq!(fallback.packed_token_capacity, 64);
        assert!(!fallback.binds_packed_grammar_mask);
        assert!(!audit_fb);
    }

    #[test]
    fn max_packed_grammar_width_for_family_isolates_narrow_and_wide_bindings() {
        let mut catalog = SplitCatalog {
            ladders: vec![
                SplitLadder {
                    is_narrow: false,
                    batch_capacity: 4,
                    token_capacity: 8,
                    draft_tokens: 7,
                    proposal_graph: 1,
                    verifiers: vec![SplitVerifyEntry {
                        graph_index: 2,
                        packed_token_capacity: 16,
                        binds_packed_grammar_mask: false,
                    }],
                },
                SplitLadder {
                    is_narrow: true,
                    batch_capacity: 4,
                    token_capacity: 8,
                    draft_tokens: 7,
                    proposal_graph: 3,
                    verifiers: vec![SplitVerifyEntry {
                        graph_index: 4,
                        packed_token_capacity: 16,
                        binds_packed_grammar_mask: true,
                    }],
                },
            ],
            packed_grammar: Some(PackedGrammarLayout {
                batch_capacity: 4,
                width: 8,
                draft_depth: 7,
                mask_words: 16,
            }),
        };
        assert_eq!(catalog.max_packed_grammar_width_for_family(false), 0);
        assert_eq!(catalog.max_packed_grammar_width_for_family(true), 8);
        assert_eq!(catalog.packed_grammar_shapes(), vec![(4, 7, 8, 16, 8)]);

        // Enabling a Wide binding on the same `(4, 7, 8, 16)` tuple updates Wide independently
        // and registers the Wide `(4, 7, 8, 16, 8)` entry in the unfiltered dual-family catalog.
        catalog.ladders[0].verifiers[0].binds_packed_grammar_mask = true;
        assert_eq!(catalog.max_packed_grammar_width_for_family(false), 8);
        assert_eq!(catalog.max_packed_grammar_width_for_family(true), 8);
        assert_eq!(
            catalog.packed_grammar_shapes(),
            vec![(4, 7, 8, 16, 8), (4, 7, 8, 16, 8)]
        );

        // Disabling Narrow keeps Wide registered independently in `packed_grammar_shapes()`.
        catalog.ladders[1].verifiers[0].binds_packed_grammar_mask = false;
        assert_eq!(catalog.max_packed_grammar_width_for_family(false), 8);
        assert_eq!(catalog.max_packed_grammar_width_for_family(true), 0);
        assert_eq!(catalog.packed_grammar_shapes(), vec![(4, 7, 8, 16, 8)]);
    }

    #[test]
    fn packed_grammar_pool_lookup_is_lazy_below_parallel_min_lanes() {
        for job_count in 0..PARALLEL_PACKED_GRAMMAR_MIN_LANES {
            let mut invoked = false;
            let selected = try_packed_grammar_pool_for_jobs(job_count, || {
                invoked = true;
                packed_grammar_pool()
            });
            assert!(
                selected.is_none(),
                "job_count={job_count} below PARALLEL_PACKED_GRAMMAR_MIN_LANES must stay serial"
            );
            assert!(
                !invoked,
                "job_count={job_count} must not eagerly initialize packed_grammar_pool()"
            );
        }

        let mut invoked = false;
        let selected = try_packed_grammar_pool_for_jobs(PARALLEL_PACKED_GRAMMAR_MIN_LANES, || {
            invoked = true;
            packed_grammar_pool()
        });
        assert!(
            invoked,
            "job_count >= PARALLEL_PACKED_GRAMMAR_MIN_LANES must consult packed_grammar_pool()"
        );
        if let Some((pool, workers)) = selected {
            assert_eq!(
                workers,
                packed_grammar_worker_count(
                    PARALLEL_PACKED_GRAMMAR_MIN_LANES,
                    pool.current_num_threads()
                )
            );
            assert!(workers >= 2);
        } else {
            // `None` is only legal when the host exposes < 2 threads or OS thread-pool creation
            // failed (for example under RLIMIT_NPROC or cgroup pids limits).
            let effective_workers = packed_grammar_pool()
                .map(|pool| {
                    packed_grammar_worker_count(
                        PARALLEL_PACKED_GRAMMAR_MIN_LANES,
                        pool.current_num_threads(),
                    )
                })
                .unwrap_or(1);
            assert!(
                effective_workers < 2,
                "pool selection may return None only when fewer than two workers are available"
            );
        }
    }

    #[test]
    fn packed_grammar_scratch_real_dispatch_is_lazy_below_parallel_min_lanes() {
        use crate::execution::GraphKind;
        use crate::model::{Admission, AdmissionGrammar, CoreParameters, PromptData};
        use crate::scheduler::{RequestHandle, ScheduledLane};
        use serde_json::json;

        let tok = crate::grammar::GrammarCompiler::new(
            &tokenizers::Tokenizer::from_bytes(
                json!({
                    "version": "1.0",
                    "model": {
                        "type": "BPE",
                        "vocab": { "a": 0, "b": 1, "{": 2, "}": 3, "<eos>": 4 },
                        "merges": []
                    },
                    "added_tokens": [
                        { "id": 4, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
                    ],
                    "decoder": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false }
                })
                .to_string()
                .as_bytes(),
            )
            .unwrap(),
            32,
            &[4],
            &[],
        )
        .unwrap();

        let max_lanes = PARALLEL_PACKED_GRAMMAR_MIN_LANES;
        let layout = PackedGrammarLayout {
            batch_capacity: max_lanes,
            width: 8,
            draft_depth: 7,
            mask_words: 1,
        };
        let admissions: Vec<Option<Admission>> = (0..max_lanes)
            .map(|slot| {
                Some(Admission {
                    handle: RequestHandle {
                        slot: slot as u32,
                        generation: 1,
                    },
                    sampling: Default::default(),
                    core_parameters: CoreParameters::default(),
                    max_new_tokens: 8,
                    prompt: vec![0],
                    data: PromptData::default(),
                    grammar: AdmissionGrammar::Masked(vec![0b0001]),
                    ignore_eos: false,
                    prompt_logprobs: false,
                })
            })
            .collect();
        let drafts: Vec<Vec<i32>> = vec![vec![0i32, 1, 4, 4, 4, 4, 4]; max_lanes];
        let make_step = |lane_count: usize| ScheduledStep {
            kind: GraphKind::Speculative,
            batch_capacity: max_lanes,
            token_capacity: 8,
            draft_tokens: 7,
            packed_token_capacity: max_lanes * 8,
            mixed: None,
            lanes: (0..lane_count)
                .map(|slot| ScheduledLane {
                    request: RequestHandle {
                        slot: slot as u32,
                        generation: 1,
                    },
                    start_position: 1,
                    tokens: 3,
                })
                .collect(),
            requires_feedback: true,
        };

        let mut pool_scratch = PackedGrammarScratch::default();
        let mut scoped_scratch = PackedGrammarScratch::default();

        // Exercise both real dispatch paths (`use_pool = true` and `use_pool = false`)
        // across `1..PARALLEL_PACKED_GRAMMAR_MIN_LANES` constrained lanes: neither path
        // may consult `packed_grammar_pool()`.
        for lane_count in 1..PARALLEL_PACKED_GRAMMAR_MIN_LANES {
            let step = make_step(lane_count);
            let mut grammars_pool: Vec<_> = (0..lane_count)
                .map(|_| tok.compile_lark("start: \"a\" \"b\"").unwrap())
                .collect();
            let before_pool = packed_grammar_pool_lookup_count();
            pool_scratch
                .build_active_with_optional_drafts(
                    layout,
                    &step,
                    Some(&drafts),
                    &admissions,
                    grammars_pool.iter_mut().enumerate().map(|(s, g)| (s, Some(g))),
                )
                .unwrap();
            assert_eq!(
                packed_grammar_pool_lookup_count() - before_pool,
                0,
                "use_pool=true with {lane_count} constrained lanes must not look up packed_grammar_pool()"
            );

            let mut grammars_scoped: Vec<_> = (0..lane_count)
                .map(|_| tok.compile_lark("start: \"a\" \"b\"").unwrap())
                .collect();
            let before_scoped = packed_grammar_pool_lookup_count();
            scoped_scratch
                .build_active_with_scoped_threads(
                    layout,
                    &step,
                    &drafts,
                    &admissions,
                    grammars_scoped
                        .iter_mut()
                        .enumerate()
                        .map(|(s, g)| (s, Some(g))),
                )
                .unwrap();
            assert_eq!(
                packed_grammar_pool_lookup_count() - before_scoped,
                0,
                "use_pool=false with {lane_count} constrained lanes must not look up packed_grammar_pool()"
            );

            let pool_rows: Vec<(usize, Vec<i32>)> = pool_scratch
                .borrow_rows()
                .into_iter()
                .map(|r| (r.row, r.mask.to_vec()))
                .collect();
            let scoped_rows: Vec<(usize, Vec<i32>)> = scoped_scratch
                .borrow_rows()
                .into_iter()
                .map(|r| (r.row, r.mask.to_vec()))
                .collect();
            assert_eq!(pool_rows, scoped_rows);
            assert_eq!(pool_rows.len(), lane_count);
        }

        // At `PARALLEL_PACKED_GRAMMAR_MIN_LANES`, both real paths must consult
        // `packed_grammar_pool()` exactly once and produce identical masks.
        let step_min = make_step(PARALLEL_PACKED_GRAMMAR_MIN_LANES);
        let mut grammars_pool: Vec<_> = (0..PARALLEL_PACKED_GRAMMAR_MIN_LANES)
            .map(|_| tok.compile_lark("start: \"a\" \"b\"").unwrap())
            .collect();
        let before_pool = packed_grammar_pool_lookup_count();
        pool_scratch
            .build_active_with_optional_drafts(
                layout,
                &step_min,
                Some(&drafts),
                &admissions,
                grammars_pool.iter_mut().enumerate().map(|(s, g)| (s, Some(g))),
            )
            .unwrap();
        assert_eq!(
            packed_grammar_pool_lookup_count() - before_pool,
            1,
            "use_pool=true at PARALLEL_PACKED_GRAMMAR_MIN_LANES must look up packed_grammar_pool() once"
        );

        let mut grammars_scoped: Vec<_> = (0..PARALLEL_PACKED_GRAMMAR_MIN_LANES)
            .map(|_| tok.compile_lark("start: \"a\" \"b\"").unwrap())
            .collect();
        let before_scoped = packed_grammar_pool_lookup_count();
        scoped_scratch
            .build_active_with_scoped_threads(
                layout,
                &step_min,
                &drafts,
                &admissions,
                grammars_scoped
                    .iter_mut()
                    .enumerate()
                    .map(|(s, g)| (s, Some(g))),
            )
            .unwrap();
        assert_eq!(
            packed_grammar_pool_lookup_count() - before_scoped,
            1,
            "use_pool=false at PARALLEL_PACKED_GRAMMAR_MIN_LANES must look up packed_grammar_pool() once"
        );

        let pool_rows: Vec<(usize, Vec<i32>)> = pool_scratch
            .borrow_rows()
            .into_iter()
            .map(|r| (r.row, r.mask.to_vec()))
            .collect();
        let scoped_rows: Vec<(usize, Vec<i32>)> = scoped_scratch
            .borrow_rows()
            .into_iter()
            .map(|r| (r.row, r.mask.to_vec()))
            .collect();
        assert_eq!(pool_rows, scoped_rows);
        assert_eq!(pool_rows.len(), PARALLEL_PACKED_GRAMMAR_MIN_LANES);
    }

    #[test]
    fn split_depth_populated_slots_keep_factors_inline_synced_on_sparse_slots() {
        let mut ctrl = SplitDepthController::default();
        let conf = [0.90f32, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30];
        let sparse_slots = [3usize, 63, 255, 511];
        for step in 0..6usize {
            let outcomes: Vec<SplitLaneOutcome<'_>> = sparse_slots
                .iter()
                .map(|&slot| SplitLaneOutcome {
                    slot,
                    generation: 7,
                    offered: 7,
                    accepted: (slot + step) % 8,
                    confidence: &conf,
                    survival: None,
                })
                .collect();
            ctrl.observe_round(false, 512, 8, 7, 1024, 90_000, true, 16, &outcomes);
        }
        assert_eq!(ctrl.populated_slots.len(), sparse_slots.len());
        for &slot in &sparse_slots {
            let inline = ctrl.lane_factors_inline(slot, 7);
            for d in 0..INLINE_CAUSAL_DEPTHS {
                assert_eq!(
                    inline[d].to_bits(),
                    ctrl.calibration_factor(slot, 7, d).to_bits(),
                    "sparse slot {slot} depth {d} mismatch"
                );
            }
        }
    }

    #[test]
    fn packed_grammar_scratch_and_legacy_builder_share_step_width_clamp_and_pool_parity() {
        use crate::execution::PackedGrammarLayout;
        use crate::grammar::GrammarCompiler;
        use crate::model::CoreParameters;
        use serde_json::json;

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
        let tok = tokenizers::Tokenizer::from_bytes(raw.to_string().as_bytes()).unwrap();
        let compiler = GrammarCompiler::new(&tok, 257, &[256], &[]).unwrap();
        let schema = json!({
            "type": "object",
            "properties": { "k": { "const": "ok" } },
            "required": ["k"],
            "additionalProperties": false
        });
        let layout = PackedGrammarLayout {
            batch_capacity: 16,
            width: 8,
            draft_depth: 7,
            mask_words: 9,
        };
        let n_lanes = 12usize; // >= PARALLEL_PACKED_GRAMMAR_MIN_LANES (4) -> exercises rayon pool
        let mut grammars_fast: Vec<crate::grammar::RequestGrammar> = (0..n_lanes)
            .map(|_| compiler.compile_json_schema(&schema).unwrap())
            .collect();
        let mut grammars_legacy: Vec<crate::grammar::RequestGrammar> = (0..n_lanes)
            .map(|_| compiler.compile_json_schema(&schema).unwrap())
            .collect();
        let admissions: Vec<Option<Admission>> = (0..n_lanes)
            .map(|slot| {
                Some(Admission {
                    handle: RequestHandle {
                        slot: slot as u32,
                        generation: 1,
                    },
                    sampling: SamplingParameters::default(),
                    core_parameters: CoreParameters::default(),
                    max_new_tokens: 32,
                    prompt: vec![0],
                    data: PromptData::default(),
                    grammar: AdmissionGrammar::Masked(grammars_fast[slot].mask().to_vec()),
                    ignore_eos: false,
                    prompt_logprobs: false,
                })
            })
            .collect();
        // Deliberately pass `lane.tokens = 8 > step.token_capacity = 6` to verify both builders
        // clamp identically via `effective_packed_grammar_step_width`.
        let step_d5 = ScheduledStep {
            kind: GraphKind::Speculative,
            batch_capacity: 16,
            token_capacity: 6,
            draft_tokens: 5,
            packed_token_capacity: 96,
            mixed: None,
            lanes: (0..n_lanes)
                .map(|slot| ScheduledLane {
                    request: RequestHandle {
                        slot: slot as u32,
                        generation: 1,
                    },
                    start_position: 1,
                    tokens: 8,
                })
                .collect(),
            requires_feedback: true,
        };
        let sample_draft: Vec<i32> = b"{\"k\":\"o".iter().map(|&b| i32::from(b)).collect();
        let drafts: Vec<Vec<i32>> = (0..n_lanes).map(|_| sample_draft.clone()).collect();

        let mut scratch = PackedGrammarScratch::default();
        scratch
            .build_active(
                layout,
                &step_d5,
                &drafts,
                &admissions,
                grammars_fast
                    .iter_mut()
                    .enumerate()
                    .map(|(s, g)| (s, Some(g))),
            )
            .unwrap();
        let fast_rows = scratch.borrow_rows();
        assert_eq!(fast_rows.len(), n_lanes);

        let mut observed_limits = Vec::new();
        let legacy_rows = build_packed_grammar_buffers(
            layout,
            &step_d5,
            &drafts,
            &admissions,
            |slot, draft_row, limit, out| {
                observed_limits.push(limit);
                fill_packed_grammar_for_lane(
                    layout,
                    Some(&mut grammars_legacy[slot]),
                    admissions[slot].as_ref().and_then(|a| a.grammar.mask()),
                    draft_row,
                    limit,
                    out,
                )
            },
        )
        .unwrap();
        assert_eq!(observed_limits, vec![6; n_lanes]);
        assert_eq!(legacy_rows.len(), n_lanes);
        for (fast, (leg_row, leg_mask)) in fast_rows.iter().zip(&legacy_rows) {
            assert_eq!(fast.row, *leg_row);
            assert!(fast.mask.len() <= 6 * layout.mask_words);
            assert_eq!(fast.mask, &leg_mask[..fast.mask.len()]);
            // Trailing omitted positions beyond active prefix must be neutral `-1i32`.
            assert!(leg_mask[fast.mask.len()..].iter().all(|&w| w == -1));
        }
        assert!(scratch.dirty_slots.is_empty());
        assert!(scratch.slot_to_job.iter().all(Option::is_none));
    }

    #[test]
    #[ignore = "CPU release microbenchmark; run with --release -- --ignored --nocapture --test-threads=1"]
    fn packed_grammar_scratch_pool_vs_scoped_threads_offcard_ab_c16_to_c2048() {
        use crate::execution::PackedGrammarLayout;
        use crate::grammar::GrammarCompiler;
        use crate::model::CoreParameters;
        use serde_json::json;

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
        let tok = tokenizers::Tokenizer::from_bytes(raw.to_string().as_bytes()).unwrap();
        let compiler = GrammarCompiler::new(&tok, 257, &[256], &[]).unwrap();
        let schema = json!({
            "type": "object",
            "properties": { "tool": { "type": "string", "minLength": 2, "maxLength": 16 } },
            "required": ["tool"],
            "additionalProperties": false
        });
        let sample_draft: Vec<i32> = b"{\"tool\"".iter().map(|&b| i32::from(b)).collect();

        // Warm up and verify the lazily initialized rayon pool before timing so a pool build
        // failure on a multi-core host cannot silently time the serial fallback as a pool run.
        let host_threads = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        let pool = packed_grammar_pool();
        if host_threads >= 2 {
            let pool = pool.expect(
                "rayon packed-grammar pool must initialize on multi-core host for A/B benchmark",
            );
            assert_eq!(
                pool.current_num_threads(),
                host_threads.min(PARALLEL_PACKED_GRAMMAR_MAX_WORKERS)
            );
        }

        for &(label, batch, w, d) in &[
            ("C16-b4-D7", 4usize, 8usize, 7usize),
            ("C64-b16-D7", 16, 8, 7),
            ("C256-b64-D7", 64, 8, 7),
            ("C512-b128-D7", 128, 8, 7),
            ("C1024-b256-D7", 256, 8, 7),
            ("C2048-b512-D7", 512, 8, 7),
            ("C1024-b256-D5", 256, 6, 5),
            ("C2048-b512-D5", 512, 6, 5),
        ] {
            let layout = PackedGrammarLayout {
                batch_capacity: batch,
                width: w,
                draft_depth: d,
                mask_words: 9,
            };
            let mut grammars: Vec<crate::grammar::RequestGrammar> = (0..batch)
                .map(|_| compiler.compile_json_schema(&schema).unwrap())
                .collect();
            let admissions: Vec<Option<Admission>> = (0..batch)
                .map(|slot| {
                    Some(Admission {
                        handle: RequestHandle {
                            slot: slot as u32,
                            generation: 1,
                        },
                        sampling: SamplingParameters::default(),
                        core_parameters: CoreParameters::default(),
                        max_new_tokens: 32,
                        prompt: vec![0],
                        data: PromptData::default(),
                        grammar: AdmissionGrammar::Masked(grammars[slot].mask().to_vec()),
                        ignore_eos: false,
                        prompt_logprobs: false,
                    })
                })
                .collect();
            let step = ScheduledStep {
                kind: GraphKind::Speculative,
                batch_capacity: batch,
                token_capacity: w,
                draft_tokens: d,
                packed_token_capacity: batch * w,
                mixed: None,
                lanes: (0..batch)
                    .map(|slot| ScheduledLane {
                        request: RequestHandle {
                            slot: slot as u32,
                            generation: 1,
                        },
                        start_position: 1,
                        tokens: w,
                    })
                    .collect(),
                requires_feedback: true,
            };
            let drafts: Vec<Vec<i32>> = (0..batch).map(|_| sample_draft[..d].to_vec()).collect();
            let mut scratch_pool = PackedGrammarScratch::default();
            let mut scratch_scoped = PackedGrammarScratch::default();

            // Warmup + exact parity check against like-for-like `std::thread::scope` dispatch
            // inside the identical `PackedGrammarScratch` pipeline (same slot map, `job_meta`,
            // `jobs`, `spans`, and `borrow_rows`).
            scratch_pool
                .build_active(
                    layout,
                    &step,
                    &drafts,
                    &admissions,
                    grammars.iter_mut().enumerate().map(|(s, g)| (s, Some(g))),
                )
                .unwrap();
            let pool_snapshot: Vec<Vec<i32>> = scratch_pool
                .borrow_rows()
                .iter()
                .map(|r| r.mask.to_vec())
                .collect();

            scratch_scoped
                .build_active_with_scoped_threads(
                    layout,
                    &step,
                    &drafts,
                    &admissions,
                    grammars.iter_mut().enumerate().map(|(s, g)| (s, Some(g))),
                )
                .unwrap();
            let scoped_rows = scratch_scoped.borrow_rows();
            assert_eq!(pool_snapshot.len(), scoped_rows.len());
            for (row, (pool_row, scoped_row)) in
                pool_snapshot.iter().zip(&scoped_rows).enumerate()
            {
                assert_eq!(scoped_row.row, row);
                assert_eq!(
                    pool_row.as_slice(),
                    scoped_row.mask,
                    "pool vs scoped mismatch at [{label}] row={row}"
                );
            }

            let iters = if batch >= 256 {
                30usize
            } else if batch >= 64 {
                80usize
            } else {
                200usize
            };

            // Strictly like-for-like interleaved A/B/B/A timing: both arms run identical
            // `PackedGrammarScratch` bookkeeping and `borrow_rows`, varying only the worker
            // dispatch backend (`std::thread::scope` vs `rayon::ThreadPool`).
            let half = (iters / 2).max(1);
            let mut scoped_ns = 0u128;
            let mut pool_ns = 0u128;
            for _ in 0..half {
                let ts = std::time::Instant::now();
                scratch_scoped
                    .build_active_with_scoped_threads(
                        layout,
                        &step,
                        &drafts,
                        &admissions,
                        grammars.iter_mut().enumerate().map(|(s, g)| (s, Some(g))),
                    )
                    .unwrap();
                std::hint::black_box(scratch_scoped.borrow_rows().len());
                scoped_ns += ts.elapsed().as_nanos();

                let tp = std::time::Instant::now();
                scratch_pool
                    .build_active(
                        layout,
                        &step,
                        &drafts,
                        &admissions,
                        grammars.iter_mut().enumerate().map(|(s, g)| (s, Some(g))),
                    )
                    .unwrap();
                std::hint::black_box(scratch_pool.borrow_rows().len());
                pool_ns += tp.elapsed().as_nanos();

                let tp2 = std::time::Instant::now();
                scratch_pool
                    .build_active(
                        layout,
                        &step,
                        &drafts,
                        &admissions,
                        grammars.iter_mut().enumerate().map(|(s, g)| (s, Some(g))),
                    )
                    .unwrap();
                std::hint::black_box(scratch_pool.borrow_rows().len());
                pool_ns += tp2.elapsed().as_nanos();

                let ts2 = std::time::Instant::now();
                scratch_scoped
                    .build_active_with_scoped_threads(
                        layout,
                        &step,
                        &drafts,
                        &admissions,
                        grammars.iter_mut().enumerate().map(|(s, g)| (s, Some(g))),
                    )
                    .unwrap();
                std::hint::black_box(scratch_scoped.borrow_rows().len());
                scoped_ns += ts2.elapsed().as_nanos();
            }
            let total_iters = (half * 2) as f64;
            let scoped_us = scoped_ns as f64 / (total_iters * 1_000.0);
            let pool_us = pool_ns as f64 / (total_iters * 1_000.0);

            eprintln!(
                "Flare PackedGrammar A/B (like-for-like) [{label}]: std::thread::scope={scoped_us:.2} us -> rayon::ThreadPool={pool_us:.2} us ({:.2}x, delta={:+.2} us/wave)",
                scoped_us / pool_us.max(0.001),
                pool_us - scoped_us,
            );
        }
    }
}
