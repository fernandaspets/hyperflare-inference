/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Two-phase split speculative execution (`SplitProposal` -> midpoint -> `SplitVerify`)
//! and per-position packed grammar mask construction.

use std::collections::BTreeMap;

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

/// Inline lane stack capacity for zero-allocation causal frontier simulation (covers up to
/// 128 lanes/rank = C512 fleet without heap allocation).
const INLINE_CAUSAL_LANES: usize = 128;
/// Inline draft depth stack capacity covering common draft horizons without heap spill.
const INLINE_CAUSAL_DEPTHS: usize = 7;
/// Maximum draft depth tracked for online per-depth confidence calibration.
const MAX_CALIBRATION_DRAFTS: usize = 16;
const POP_CAL_DECAY: f64 = 255.0 / 256.0;
const SLOT_CAL_DECAY: f64 = 31.0 / 32.0;
const LOCAL_RATE_DECAY: f64 = 63.0 / 64.0;
const TIME_WINDOW_CAP: f64 = 64.0;
const CAL_FACTOR_MIN: f64 = 0.10;
const CAL_FACTOR_MAX: f64 = 1.50;
const SLOT_PRIOR_WEIGHT: f64 = 2.0;
const CONF_PRIOR_INIT: f64 = 0.65;
const CONF_PRIOR_MIN: f64 = 0.05;
const CONF_PRIOR_MAX: f64 = 0.99;
/// Number of quantile bins for the strictly prior-round-measurable first-order conditional
/// confidence transition table `E[c_d | bin(c_{d-1})]`.
const COND_CONF_BINS: usize = 4;
/// Prior weight anchoring a cold `(depth, prev_bin)` conditional transition cell toward the
/// unconditional depth mean `conf_prior[depth]`.
const COND_PRIOR_WEIGHT: f64 = 4.0;

#[inline]
fn conf_bin(conf: f64) -> usize {
    if !(conf >= 0.25) {
        0
    } else if conf < 0.50 {
        1
    } else if conf < 0.75 {
        2
    } else {
        3
    }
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
    cached_cond_table: [[f64; COND_CONF_BINS]; MAX_CALIBRATION_DRAFTS],
    slots: Vec<Option<SlotCalibration>>,
    round_us: BTreeMap<(bool, usize, usize, usize, usize), RunningTime>,
    rates: BTreeMap<(bool, usize, usize, usize), LocalRateEstimate>,
}

impl Default for SplitDepthController {
    fn default() -> Self {
        Self {
            population: Vec::new(),
            conf_prior: Vec::new(),
            cond_conf: Vec::new(),
            cached_pop_factors: [1.0; MAX_CALIBRATION_DRAFTS],
            cached_cond_table: [[CONF_PRIOR_INIT; COND_CONF_BINS]; MAX_CALIBRATION_DRAFTS],
            slots: Vec::new(),
            round_us: BTreeMap::new(),
            rates: BTreeMap::new(),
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

    fn refresh_cached_tables(&mut self, count: usize) {
        let limit = count.min(MAX_CALIBRATION_DRAFTS);
        for d in 0..limit {
            if let Some(pop) = self.population.get(d) {
                self.cached_pop_factors[d] = pop.factor();
            }
            let prior = self
                .conf_prior
                .get(d)
                .copied()
                .unwrap_or_default()
                .mean();
            if let Some(bins) = self.cond_conf.get(d) {
                for (b, slot) in self.cached_cond_table[d].iter_mut().enumerate() {
                    let cell = bins[b];
                    *slot = if cell.weight <= 1e-6 {
                        prior
                    } else {
                        ((cell.sum + COND_PRIOR_WEIGHT * prior)
                            / (cell.weight + COND_PRIOR_WEIGHT))
                            .clamp(CONF_PRIOR_MIN, CONF_PRIOR_MAX)
                    };
                }
            } else {
                self.cached_cond_table[d] = [prior; COND_CONF_BINS];
            }
        }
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
        if let Some(rate) = self
            .rates
            .get(&(is_narrow, batch, token_capacity, draft_tokens))
        {
            return rate.rate();
        }
        let approx_tok = (lane_count.max(1) as f64) * 3.5;
        let approx_us = 4_500.0 + 1_200.0 * (lane_count.max(1) as f64);
        approx_tok / approx_us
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
        if let [lane] = lanes {
            self.causal_rung_matrix_inline::<1>(
                std::slice::from_ref(lane),
                packeds,
                min_lookahead_packed,
            )
        } else if lanes.len() <= INLINE_CAUSAL_LANES {
            self.causal_rung_matrix_inline::<INLINE_CAUSAL_LANES>(
                lanes,
                packeds,
                min_lookahead_packed,
            )
        } else {
            self.causal_rung_matrix_inline::<0>(lanes, packeds, min_lookahead_packed)
        }
    }

    #[inline]
    fn causal_rung_matrix_inline<const INLINE: usize>(
        &self,
        lanes: &[SplitLaneInput<'_>],
        packeds: &[usize],
        min_lookahead_packed: usize,
    ) -> ([f64; MAX_DP_EP_SPLIT_RUNGS], [f64; MAX_DP_EP_SPLIT_PAIRS]) {
        let mut expected_at = [0.0f64; MAX_DP_EP_SPLIT_RUNGS];
        let mut delta_e_mat = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];
        let rung_count = packeds.len().min(MAX_DP_EP_SPLIT_RUNGS);
        let lane_count = lanes.len();
        let use_inline_cal = lane_count <= INLINE;

        let mut ceilings_stack = [1usize; INLINE];
        let mut ceilings_heap: Vec<usize> = Vec::new();
        let ceilings: &mut [usize] = if lane_count <= INLINE {
            &mut ceilings_stack[..lane_count]
        } else {
            ceilings_heap.resize(lane_count, 1);
            &mut ceilings_heap
        };
        let mut prev_cal_stack = [1.0f64; INLINE];
        let mut prev_cal_heap: Vec<f64> = Vec::new();
        let prev_cal: &mut [f64] = if lane_count <= INLINE {
            &mut prev_cal_stack[..lane_count]
        } else {
            prev_cal_heap.resize(lane_count, 1.0);
            &mut prev_cal_heap
        };
        let mut v_cal_stack = [1.0f64; INLINE];
        let mut v_cal_heap: Vec<f64> = Vec::new();
        let v_cal: &mut [f64] = if lane_count <= INLINE {
            &mut v_cal_stack[..lane_count]
        } else {
            v_cal_heap.resize(lane_count, 1.0);
            &mut v_cal_heap
        };
        let mut real_heap_stack = [FrontierEntry::ZERO; INLINE];
        let mut real_heap_vec: Vec<FrontierEntry> = Vec::new();
        let real_heap: &mut [FrontierEntry] = if lane_count <= INLINE {
            &mut real_heap_stack[..lane_count]
        } else {
            real_heap_vec.resize(lane_count, FrontierEntry::ZERO);
            &mut real_heap_vec
        };
        let mut look_heap_stack = [FrontierEntry::ZERO; INLINE];
        let mut look_heap_vec: Vec<FrontierEntry> = Vec::new();
        let look_heap: &mut [FrontierEntry] = if lane_count <= INLINE {
            &mut look_heap_stack[..lane_count]
        } else {
            look_heap_vec.resize(lane_count, FrontierEntry::ZERO);
            &mut look_heap_vec
        };
        // Precompute per-lane blended calibration factors once for depths `0..INLINE_CAUSAL_DEPTHS`
        // so both the real frontier and every rung's lookahead heap avoid repeated slot lookups
        // and `f64` divisions inside the inner pop loops.
        let mut cal_stack = [[1.0f64; INLINE_CAUSAL_DEPTHS]; INLINE];

        let mut real_len = 0usize;
        let mut total_ceiling = 0usize;
        for (i, lane) in lanes.iter().enumerate() {
            let max_avail = lane.confidence.len().min(MAX_CALIBRATION_DRAFTS);
            let ceiling = lane.ceiling.clamp(1, max_avail + 1);
            ceilings[i] = ceiling;
            total_ceiling = total_ceiling.saturating_add(ceiling);
            if use_inline_cal && ceiling > 1 {
                let inline_depths = (ceiling - 1).min(INLINE_CAUSAL_DEPTHS);
                let slot_cal = self
                    .slots
                    .get(lane.slot)
                    .and_then(Option::as_ref)
                    .filter(|entry| entry.generation == lane.generation);
                let row = &mut cal_stack[i];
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
        heap_build(real_heap, real_len);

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
                let factor = if use_inline_cal && d < INLINE_CAUSAL_DEPTHS {
                    cal_stack[i][d]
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
                    heap_sift_down(real_heap, real_len, 0);
                } else {
                    real_len -= 1;
                    if real_len > 0 {
                        real_heap[0] = real_heap[real_len];
                        heap_sift_down(real_heap, real_len, 0);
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

            v_cal.copy_from_slice(prev_cal);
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
                let factor = if use_inline_cal && d < INLINE_CAUSAL_DEPTHS {
                    cal_stack[i][d]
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
                    heap_sift_down(look_heap, look_len, 0);
                } else {
                    look_len -= 1;
                    if look_len > 0 {
                        look_heap[0] = look_heap[look_len];
                        heap_sift_down(look_heap, look_len, 0);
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
        let (_, delta_e) =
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
            delta_e,
        }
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
        let eligible: Vec<&SplitVerifyEntry> = ladder
            .verifiers
            .iter()
            .filter(|entry| entry.packed_token_capacity <= max_budget)
            .collect();
        let mut candidates = if eligible.is_empty() {
            vec![&ladder.verifiers[0]]
        } else {
            eligible
        };
        candidates.truncate(MAX_DP_EP_SPLIT_RUNGS);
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
        let packeds: Vec<usize> = candidates
            .iter()
            .take(rung_count)
            .map(|c| c.packed_token_capacity)
            .collect();
        let (_, delta_e) = self.causal_rung_matrix(lanes, &packeds);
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
        if steady && batch > 0 && packed > 0 {
            self.round_us
                .entry((is_narrow, batch, token_capacity, draft_tokens, packed))
                .or_default()
                .observe(total_us);
            self.rates
                .entry((is_narrow, batch, token_capacity, draft_tokens))
                .or_insert(LocalRateEstimate {
                    tokens: emitted as f64 * 4.0,
                    micros: total_us as f64 * 4.0,
                })
                .observe(emitted, total_us);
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
            if self.slots.len() <= outcome.slot {
                self.slots.resize_with(outcome.slot + 1, || None);
            }
            let slot_entry = match &mut self.slots[outcome.slot] {
                Some(entry) if entry.generation == outcome.generation => entry,
                slot_opt => {
                    *slot_opt = Some(SlotCalibration {
                        generation: outcome.generation,
                        depths: vec![DecayedRatio::default(); verified],
                    });
                    slot_opt.as_mut().unwrap()
                }
            };
            if slot_entry.depths.len() < verified {
                slot_entry.depths.resize(verified, DecayedRatio::default());
            }
            let mut raw = 1.0f64;
            for d in 0..verified {
                let clamped = sanitized_conf(outcome.confidence[d]);
                raw *= clamped;
                let actual = match outcome.survival.and_then(|s| s.get(d).copied()) {
                    Some(s) if s.is_finite() && (0.0..=1.0).contains(&s) => f64::from(s),
                    _ => {
                        if outcome.accepted > d {
                            1.0
                        } else {
                            0.0
                        }
                    }
                };
                slot_entry.depths[d].observe(actual, raw, SLOT_CAL_DECAY);
                if use_heap {
                    pop_actual_heap[d] += actual;
                    pop_pred_heap[d] += raw;
                    pop_count_heap[d] += 1;
                } else {
                    pop_actual[d] += actual;
                    pop_pred[d] += raw;
                    pop_count[d] += 1;
                }
            }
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
pub(crate) fn demanded_verify_tokens(
    confidence: &[Vec<f32>],
    lane_ceilings: &[usize],
    draft_tokens: usize,
) -> usize {
    let live = lane_ceilings.len();
    if live == 0 {
        return 0;
    }
    let useful_drafts = sorted_prefix_survivals(confidence, lane_ceilings, draft_tokens)
        .into_iter()
        .take_while(|&p| p >= COLD_USEFUL_SURVIVAL_THRESHOLD)
        .count();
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
        fill_slot(slot, draft_row, lane.tokens, &mut mask)?;
        rows.push((row, mask));
    }
    Ok(rows)
}

/// Borrows owned `(row, mask)` pairs as [`PackedGrammarRow`] slices for input staging.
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
}
