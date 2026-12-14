/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Useful-work rates, proportional-fair service prices, and decode-age value.

/// Marginal service price divided by its fairness coefficient, in log form.
#[derive(Clone, Copy, Debug)]
pub(super) struct ServicePrice {
    log_inverse_rate: f64,
}

impl ServicePrice {
    pub fn initial(rate: f64) -> Self {
        assert!(rate.is_finite() && rate > 0.0);
        Self {
            log_inverse_rate: -rate.ln(),
        }
    }

    pub fn log_price(&self, coefficient: f64) -> f64 {
        debug_assert!(coefficient >= 0.0);
        coefficient.ln() + self.log_inverse_rate
    }

    /// Rescales a stored physical price when a request's feasible rate changes
    /// across prefill chunks, preserving its normalized GPU-time share `p * m`.
    pub fn rebase(&mut self, previous_rate: f64, current_rate: f64) {
        debug_assert!(previous_rate.is_finite() && previous_rate > 0.0);
        debug_assert!(current_rate.is_finite() && current_rate > 0.0);
        if current_rate != previous_rate {
            self.log_inverse_rate += (previous_rate / current_rate).ln();
        }
    }

    /// Caps a stored physical price when feasible rate increases across a phase
    /// boundary (such as a short padded prefill tail entering decode), preventing
    /// normalized GPU-time share `p * m` from inflating above its pre-transition value.
    pub fn rebase_upward(&mut self, previous_rate: f64, current_rate: f64) {
        debug_assert!(previous_rate.is_finite() && previous_rate > 0.0);
        debug_assert!(current_rate.is_finite() && current_rate > 0.0);
        if current_rate > previous_rate {
            self.log_inverse_rate += (previous_rate / current_rate).ln();
        }
    }

    /// Integrate dp/dt = (f - p*y)/(m*tau) for physical service rate y.
    /// An unserved request's price grows linearly with occupied elapsed time.
    pub fn observe(
        &mut self,
        duration_ms: f64,
        delivered: f64,
        maximum_rate: f64,
        adaptation_ms: f64,
    ) {
        debug_assert!(duration_ms.is_finite() && duration_ms > 0.0);
        debug_assert!(delivered.is_finite() && delivered >= 0.0);
        debug_assert!(maximum_rate.is_finite() && maximum_rate > 0.0);
        debug_assert!(adaptation_ms.is_finite() && adaptation_ms > 0.0);
        let mut previous = self.log_inverse_rate;
        let incoming = if delivered > 0.0 {
            let normalized = delivered / maximum_rate;
            let decay = normalized / adaptation_ms;
            previous -= decay;
            (-(-decay).exp_m1()).ln() + duration_ms.ln() - delivered.ln()
        } else {
            duration_ms.ln() - adaptation_ms.ln() - maximum_rate.ln()
        };
        let maximum = previous.max(incoming);
        self.log_inverse_rate =
            maximum + ((previous - maximum).exp() + (incoming - maximum).exp()).ln();
    }
}

/// Values share one positive scaling factor across all candidates in a plan.
/// `delivery` is a served-time fairness price (value per served millisecond);
/// `reference_delivery_ms` is the expected excluded wait per served round `sigma_i`.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct LaneValue {
    pub prefill_token: f64,
    pub output_token: f64,
    pub delivery: f64,
    pub terminal: f64,
    pub age_price: f64,
    pub age_ms: f64,
    pub reference_delivery_ms: f64,
    /// Scaled first-output waiting credit for a prompt competing against active decoders:
    /// `unit * decode_age_price * (b_served * T_dec) * age_ms`.
    pub first_output_value: f64,
}

impl LaneValue {
    pub fn prefill_within(&self, consumed: usize, initial_prefill: usize, first_output: bool) -> f64 {
        let mut value =
            self.prefill_token * consumed as f64 + self.output_token * f64::from(first_output);
        if self.first_output_value > 0.0 && (consumed > 0 || first_output) {
            let fraction = if first_output {
                1.0
            } else {
                consumed as f64 / initial_prefill.max(consumed).max(1) as f64
            };
            value += self.first_output_value * fraction;
        }
        value
    }

    pub fn decode(&self, expected_output: f64, duration_ms: f64) -> f64 {
        self.decode_within(expected_output, 0.0, duration_ms)
    }

    /// Decode value when the lane waits during `[0, preceding_ms]` and is served
    /// during `[preceding_ms, horizon_ms]`.
    pub fn decode_within(
        &self,
        expected_output: f64,
        preceding_ms: f64,
        horizon_ms: f64,
    ) -> f64 {
        debug_assert!(horizon_ms == 0.0 || preceding_ms <= horizon_ms);
        let service_ms = (horizon_ms - preceding_ms).max(0.0);
        let mut value = self.output_token * expected_output
            + self.delivery * service_ms
            + self.age_price * self.reference_delivery_ms * (self.age_ms + horizon_ms);
        if service_ms > 0.0 {
            // Only excluded lanes pay waiting age; serving removes waiting during service_ms.
            value += self.age_price
                * service_ms
                * (self.age_ms + (horizon_ms + preceding_ms) / 2.0);
        }
        value
    }

    pub fn finish(&self, completion_ms: f64, horizon_ms: f64) -> f64 {
        debug_assert!(horizon_ms == 0.0 || completion_ms <= horizon_ms);
        let mut value = self.terminal
            + self.age_price * self.reference_delivery_ms * (self.age_ms + horizon_ms);
        if horizon_ms > 0.0 {
            // A selected terminal row is being retired and then absent, so it is never excluded.
            value += self.age_price * horizon_ms * (self.age_ms + horizon_ms / 2.0);
        }
        value
    }
}

/// Expected net value per time, up to terms common to every candidate.
/// Zero duration marks an optimistic exploration candidate, not a divisor.
#[derive(Clone, Copy, Debug)]
pub(super) struct ValueRate {
    pub duration_ns: u64,
    pub score: f64,
}

impl ValueRate {
    pub fn new(duration_ns: u64, expected_value: f64, decode_age_price: f64) -> Self {
        let duration_ms = duration_ns as f64 / 1e6;
        Self {
            duration_ns,
            score: if duration_ns == 0 {
                expected_value
            } else {
                expected_value / duration_ms - decode_age_price * duration_ms / 2.0
            },
        }
    }

    pub fn compare(self, other: Self) -> std::cmp::Ordering {
        (self.duration_ns == 0)
            .cmp(&(other.duration_ns == 0))
            .then_with(|| self.score.total_cmp(&other.score))
            .then_with(|| other.duration_ns.cmp(&self.duration_ns))
    }
}

/// Retain the largest nonnegative lane values for a fixed physical graph.
/// All excluded-lane waiting costs are common to cohorts of that graph.
pub(super) fn best_cohort(offers: &[(usize, f64)], capacity: usize) -> crate::execution::LaneMask {
    use crate::execution::{LaneMask, REQUEST_LANES};
    debug_assert!(offers.len() <= REQUEST_LANES && capacity > 0);
    let rank = |a: &(usize, f64), b: &(usize, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    let limit = capacity.min(offers.len());
    if limit == 0 {
        return LaneMask::EMPTY;
    }
    if limit == offers.len() {
        let mut mask = LaneMask::EMPTY;
        for &(slot, value) in offers {
            debug_assert!(slot < REQUEST_LANES && value.is_finite() && value >= 0.0);
            mask.insert(slot);
        }
        return mask;
    }
    if offers.len() <= 64 {
        let mut selected = [(0usize, f64::NEG_INFINITY); 64];
        let mut count = 0;
        for &(slot, value) in offers {
            debug_assert!(slot < REQUEST_LANES && value.is_finite() && value >= 0.0);
            let insertion = selected[..count]
                .iter()
                .position(|&(existing, score)| value > score || (value == score && slot < existing))
                .unwrap_or(count);
            if insertion < limit {
                let last = count.min(limit - 1);
                selected.copy_within(insertion..last, insertion + 1);
                selected[insertion] = (slot, value);
                count = (count + 1).min(limit);
            }
        }
        return selected[..count].iter().map(|&(slot, _)| slot).collect();
    }
    for &(slot, value) in offers {
        debug_assert!(slot < REQUEST_LANES && value.is_finite() && value >= 0.0);
    }
    if offers.len() <= REQUEST_LANES {
        let mut buf = [(0usize, 0.0f64); REQUEST_LANES];
        let rows = &mut buf[..offers.len()];
        rows.copy_from_slice(offers);
        rows.select_nth_unstable_by(limit - 1, rank);
        let mut mask = LaneMask::EMPTY;
        for &(slot, _) in &rows[..limit] {
            mask.insert(slot);
        }
        return mask;
    }
    let mut rows = offers.to_vec();
    rows.select_nth_unstable_by(limit - 1, rank);
    rows.truncate(limit);
    rows.iter().map(|&(slot, _)| slot).collect()
}

/// Reusable scratch buffers for [`best_two_stage_cohort_with_scratch`], eliminating
/// per-shape heap allocations and inner-loop `LaneMask` copies during continuation valuation.
#[derive(Default)]
pub(super) struct TwoStageScratch {
    rows: Vec<(usize, f64)>,
    prepared_slots: Vec<u16>,
    prepared_sums: Vec<f64>,
    runnable_slots: Vec<u16>,
    runnable_sums: Vec<f64>,
    terminal_slots: Vec<u16>,
    terminal_sums: Vec<f64>,
}

/// Test-only convenience wrapper around [`best_two_stage_cohort_with_scratch`]
/// that allocates a fresh [`TwoStageScratch`] per call. Production callers must
/// reuse a scratch buffer via [`best_two_stage_cohort_with_scratch`].
#[cfg(test)]
pub(super) fn best_two_stage_cohort(
    preparing: &[(usize, f64)],
    ready: &[(usize, f64)],
    finishing: &[(usize, f64)],
    preparation_capacity: usize,
    execution_capacity: usize,
    minimum_preparing: usize,
) -> Option<(crate::execution::LaneMask, crate::execution::LaneMask, f64)> {
    let mut scratch = TwoStageScratch::default();
    best_two_stage_cohort_with_scratch(
        preparing,
        ready,
        finishing,
        preparation_capacity,
        execution_capacity,
        minimum_preparing,
        &mut scratch,
    )
}

/// Maximize additive value across two fixed graph capacities while reusing
/// `scratch`. Preparing rows deliver in the second graph; finishing rows
/// deliver in the first graph. Preserves exact top-K ranking, tie-breaking,
/// and floating-point prefix summation order while bounding sorting work to
/// each array's maximum reachable index.
pub(super) fn best_two_stage_cohort_with_scratch(
    preparing: &[(usize, f64)],
    ready: &[(usize, f64)],
    finishing: &[(usize, f64)],
    preparation_capacity: usize,
    execution_capacity: usize,
    minimum_preparing: usize,
    scratch: &mut TwoStageScratch,
) -> Option<(crate::execution::LaneMask, crate::execution::LaneMask, f64)> {
    use crate::execution::{LaneMask, REQUEST_LANES};
    let max_count = preparing
        .len()
        .min(preparation_capacity)
        .min(execution_capacity);
    if minimum_preparing > max_count {
        return None;
    }
    let max_ready = ready
        .len()
        .min(execution_capacity.saturating_sub(minimum_preparing));
    let max_finishing = finishing
        .len()
        .min(preparation_capacity.saturating_sub(minimum_preparing));
    let fill_prefixes = |offers: &[(usize, f64)],
                         max_take: usize,
                         rows: &mut Vec<(usize, f64)>,
                         out_slots: &mut Vec<u16>,
                         out_sums: &mut Vec<f64>|
     -> LaneMask {
        debug_assert!(offers.len() <= REQUEST_LANES);
        out_slots.clear();
        out_sums.clear();
        if max_take == 0 || offers.is_empty() {
            #[cfg(debug_assertions)]
            for &(slot, value) in offers {
                debug_assert!(slot < REQUEST_LANES && value.is_finite() && value >= 0.0);
            }
            return LaneMask::EMPTY;
        }
        rows.clear();
        rows.extend_from_slice(offers);
        let rank = |a: &(usize, f64), b: &(usize, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if max_take < rows.len() {
            rows.select_nth_unstable_by(max_take - 1, rank);
            rows.truncate(max_take);
        }
        rows.sort_unstable_by(rank);
        out_slots.reserve(rows.len());
        out_sums.reserve(rows.len());
        let mut all_mask = LaneMask::EMPTY;
        let mut sum = 0.0;
        for &(slot, value) in rows.iter() {
            debug_assert!(slot < REQUEST_LANES && value.is_finite() && value >= 0.0);
            all_mask.insert(slot);
            sum += value;
            out_slots.push(slot as u16);
            out_sums.push(sum);
        }
        all_mask
    };
    let all_prepared = fill_prefixes(
        preparing,
        max_count,
        &mut scratch.rows,
        &mut scratch.prepared_slots,
        &mut scratch.prepared_sums,
    );
    let _all_runnable = fill_prefixes(
        ready,
        max_ready,
        &mut scratch.rows,
        &mut scratch.runnable_slots,
        &mut scratch.runnable_sums,
    );
    let all_terminal = fill_prefixes(
        finishing,
        max_finishing,
        &mut scratch.rows,
        &mut scratch.terminal_slots,
        &mut scratch.terminal_sums,
    );
    let prep_fin_disjoint = (all_prepared & all_terminal).is_empty();
    let prefix_sum = |sums: &[f64], count: usize| count.checked_sub(1).map_or(0.0, |i| sums[i]);
    let mask_from_prefix = |slots: &[u16], count: usize| {
        let mut mask = LaneMask::EMPTY;
        for &slot in &slots[..count] {
            mask.insert(slot as usize);
        }
        mask
    };
    let prep_union_ones = |count: usize, fin_count: usize| -> u32 {
        if prep_fin_disjoint {
            (count + fin_count) as u32
        } else {
            let mut mask = mask_from_prefix(&scratch.prepared_slots, count);
            for &slot in &scratch.terminal_slots[..fin_count] {
                mask.insert(slot as usize);
            }
            mask.count_ones()
        }
    };
    // Track `(count, ready_count, fin_count, total_value, lazy_union_ones)`.
    let mut best: Option<(usize, usize, usize, f64, Option<u32>)> = None;
    for count in minimum_preparing..=max_count {
        let ready_count = ready.len().min(execution_capacity - count);
        let fin_count = finishing.len().min(preparation_capacity - count);
        let total = prefix_sum(&scratch.prepared_sums, count)
            + prefix_sum(&scratch.runnable_sums, ready_count)
            + prefix_sum(&scratch.terminal_sums, fin_count);
        match best {
            None => {
                best = Some((count, ready_count, fin_count, total, None));
            }
            Some((old_count, _, old_fin, old_total, old_ones)) => {
                if total.total_cmp(&old_total).is_gt() {
                    best = Some((count, ready_count, fin_count, total, None));
                } else if total == old_total {
                    let prev_ones = old_ones.unwrap_or_else(|| prep_union_ones(old_count, old_fin));
                    let cand_ones = prep_union_ones(count, fin_count);
                    if cand_ones > prev_ones {
                        best = Some((count, ready_count, fin_count, total, Some(cand_ones)));
                    } else if old_ones.is_none() {
                        best = Some((old_count, best.unwrap().1, old_fin, old_total, Some(prev_ones)));
                    }
                }
            }
        }
    }
    best.map(|(count, ready_count, fin_count, total, _)| {
        let unlocked = mask_from_prefix(&scratch.prepared_slots, count);
        let mut stage_one = unlocked;
        for &slot in &scratch.terminal_slots[..fin_count] {
            stage_one.insert(slot as usize);
        }
        let mut stage_two = unlocked;
        for &slot in &scratch.runnable_slots[..ready_count] {
            stage_two.insert(slot as usize);
        }
        (stage_one, stage_two, total)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observed_service_integrates_the_entropy_dual_flow() {
        let mut rate = ServicePrice::initial(5.0);
        rate.observe(20.0, 60.0, 10.0, 100.0);
        let expected = (-0.06f64).exp() / 5.0 + -(-0.06f64).exp_m1() / 3.0;
        assert!((rate.log_inverse_rate.exp() - expected).abs() < 1e-12);
        let before = rate.log_price(3.0).exp();
        rate.observe(200.0, 0.0, 10.0, 100.0);
        assert!((rate.log_price(3.0).exp() - before - 0.6).abs() < 1e-12);
    }

    #[test]
    fn equal_rate_intervals_compose_without_launch_count_bias() {
        let mut whole = ServicePrice::initial(10.0 / 3.0);
        let mut pieces = whole;
        whole.observe(60.0, 120.0, 10.0, 100.0);
        for dt in [3.0, 7.0, 19.0, 31.0] {
            pieces.observe(dt, 2.0 * dt, 10.0, 100.0);
        }
        assert!((whole.log_inverse_rate - pieces.log_inverse_rate).abs() < 1e-12);
    }

    #[test]
    fn long_stalls_do_not_underflow_the_rate_history() {
        let mut rate = ServicePrice::initial(5.0);
        rate.observe(100_000.0, 0.0, 10.0, 100.0);
        assert!(rate.log_price(4.0).is_finite());
        rate.observe(30.0, 8.0, 10.0, 100.0);
        assert!(rate.log_inverse_rate.is_finite());
        assert!(rate.log_price(4.0) < 10.0);
    }

    #[test]
    fn rebase_and_rebase_upward_preserve_and_cap_normalized_price() {
        let mut price = ServicePrice::initial(50.0);
        let normalized_before = price.log_price(2.0).exp() * 50.0;
        price.rebase(50.0, 2.5);
        assert!((price.log_price(2.0).exp() * 2.5 - normalized_before).abs() < 1e-12);
        price.rebase(2.5, 10.0);
        assert!((price.log_price(2.0).exp() * 10.0 - normalized_before).abs() < 1e-12);

        let unchanged = price.log_inverse_rate;
        price.rebase(10.0, 10.0);
        assert_eq!(price.log_inverse_rate, unchanged);

        // rebase_upward caps upward rate jumps without inflating normalized share,
        // and leaves equal or downward rate transitions unchanged.
        price.rebase_upward(10.0, 40.0);
        assert!((price.log_price(2.0).exp() * 40.0 - normalized_before).abs() < 1e-12);
        let after_cap = price.log_inverse_rate;
        price.rebase_upward(40.0, 40.0);
        assert_eq!(price.log_inverse_rate, after_cap);
        price.rebase_upward(40.0, 5.0);
        assert_eq!(price.log_inverse_rate, after_cap);
    }

    #[test]
    fn efficient_long_graphs_remain_candidates() {
        let narrow = ValueRate::new(17_300_000, 3.0 * 64.0, 0.0);
        let wide = ValueRate::new(30_000_000, 8.0 * 64.0, 0.0);
        assert!(wide.compare(narrow).is_gt());
    }

    #[test]
    fn unknown_costs_compete_by_useful_value() {
        let known = ValueRate::new(1, 100.0, 0.0);
        let unknown_small = ValueRate::new(0, 64.0, 0.0);
        let unknown_large = ValueRate::new(0, 4096.0, 0.0);
        assert!(unknown_small.compare(known).is_gt());
        assert!(unknown_large.compare(unknown_small).is_gt());
    }

    #[test]
    fn pure_prefill_and_decode_wait_use_the_same_value_rate() {
        let small = |price| ValueRate::new(8_000_000, 512.0, price);
        let large = |price| ValueRate::new(62_000_000, 4096.0, price);
        assert!(large(0.0).compare(small(0.0)).is_gt());
        assert!(small(4.0 * 0.04).compare(large(4.0 * 0.04)).is_gt());
    }

    #[test]
    fn age_value_counts_a_delivery_once_per_burst() {
        let value = LaneValue {
            output_token: 64.0,
            delivery: 2.0,
            age_price: 0.1,
            age_ms: 500.0,
            reference_delivery_ms: 30.0,
            ..Default::default()
        };
        assert_eq!(
            value.decode(8.0, 30.0) - value.decode(1.0, 30.0),
            7.0 * 64.0
        );
    }

    #[test]
    fn completion_inside_a_sequence_matches_integrated_age_and_continuation() {
        let terminal = LaneValue {
            terminal: 256.0,
            age_price: 0.2,
            age_ms: 13.0,
            reference_delivery_ms: 41.0,
            ..Default::default()
        };
        let continuing = LaneValue {
            output_token: 64.0,
            delivery: 6.0,
            age_price: 0.3,
            age_ms: 29.0,
            reference_delivery_ms: 27.0,
            ..Default::default()
        };
        let excluded = LaneValue {
            age_price: 0.4,
            age_ms: 17.0,
            reference_delivery_ms: 19.0,
            ..Default::default()
        };
        let total = 6.0;
        let total_age_price = terminal.age_price + continuing.age_price + excluded.age_price;
        for finish in [0.0, 1.0, 3.0, 6.0] {
            let value =
                terminal.finish(finish, total) + continuing.decode_within(8.0, finish, total);
            let selected = ValueRate::new(6_000_000, value, total_age_price).score;
            let mut reward = 256.0 + 6.0 * (total - finish) + 8.0 * 64.0;
            let mut potential = 0.0;
            // Selected terminal lane is never excluded; continuing lane waits only during [0, finish].
            potential += terminal.age_price * terminal.reference_delivery_ms * terminal.age_ms;
            reward -= continuing.age_price * (continuing.age_ms * finish + finish * finish / 2.0);
            potential +=
                continuing.age_price * continuing.reference_delivery_ms * continuing.age_ms;
            // Excluded lane waits for the full horizon and advances its continuation age by total.
            reward -= excluded.age_price * (excluded.age_ms * total + total * total / 2.0);
            potential -= excluded.age_price * excluded.reference_delivery_ms * total;
            let common: f64 = [terminal, continuing, excluded]
                .into_iter()
                .map(|lane| lane.age_price * (lane.age_ms + lane.reference_delivery_ms))
                .sum();
            assert!((selected - (reward + potential) / total - common).abs() < 1e-12);
        }
    }

    #[test]
    fn prefill_tail_counts_consumed_tokens_and_one_first_output() {
        let value = LaneValue {
            prefill_token: 1.0,
            output_token: 64.0,
            ..Default::default()
        };
        assert_eq!(value.prefill_within(64, 64, true), 128.0);
        let small = ValueRate::new(3_000_000, value.prefill_within(64, 64, true), 0.0);
        let padded = ValueRate::new(66_000_000, value.prefill_within(64, 64, true), 0.0);
        assert!(small.compare(padded).is_gt());
    }

    #[test]
    fn cohort_matches_exhaustive_subsets_for_sixteen_requests() {
        let offers: [_; 16] = std::array::from_fn(|i| (i, ((i * 7 + 3) % 17) as f64));
        for capacity in [1, 2, 4, 8, 16] {
            let score = |mask: crate::execution::LaneMask| {
                offers
                    .iter()
                    .filter(|(i, _)| mask.contains(*i))
                    .map(|(_, v)| v)
                    .sum::<f64>()
            };
            let selected = best_cohort(&offers, capacity);
            let exhaustive = (1u64..1 << 16)
                .filter(|mask| mask.count_ones() as usize <= capacity)
                .map(|mask| score(crate::execution::LaneMask::from_u64(mask)))
                .fold(0.0, f64::max);
            assert_eq!(score(selected), exhaustive);
        }
    }

    #[test]
    fn physical_padding_adds_neither_lanes_nor_work() {
        use crate::execution::LaneMask;
        assert_eq!(
            best_cohort(&[(7, 9.0), (2, 1.0)], 16),
            LaneMask::from_u64((1 << 7) | (1 << 2))
        );
        assert_eq!(best_cohort(&[(7, 9.0), (2, 9.0)], 1), LaneMask::bit(2));
        assert_eq!(best_cohort(&[], 1), LaneMask::EMPTY);
        // Exercise the > 64 offer select_nth_unstable path across lanes above 64.
        let wide: Vec<_> = (0..140).map(|slot| (slot, (slot % 17) as f64)).collect();
        let chosen = best_cohort(&wide, 9);
        assert_eq!(chosen.count_ones(), 9);
        assert!(chosen.contains(16) && chosen.contains(135));
    }

    #[test]
    fn two_stage_cohorts_match_exhaustive_preparation_and_execution_subsets() {
        use crate::execution::LaneMask;
        let prep_mask = LaneMask::from_u64(7);
        for minimum in [0, 1] {
            for seed in 0..16 {
                let offers: [_; 7] =
                    std::array::from_fn(|i| (i, ((i * 17 + seed * 11) % 23) as f64));
                for preparation_capacity in 1..=4 {
                    for execution_capacity in 1..=6 {
                        let (first, second, value) = best_two_stage_cohort(
                            &offers[..3],
                            &offers[3..6],
                            &offers[6..],
                            preparation_capacity,
                            execution_capacity,
                            minimum,
                        )
                        .unwrap();
                        assert!(first.count_ones() as usize <= preparation_capacity);
                        assert!(second.count_ones() as usize <= execution_capacity);
                        assert_eq!(second & prep_mask & !first, LaneMask::EMPTY);
                        assert!((second & prep_mask).count_ones() as usize >= minimum);
                        let mut exhaustive = 0.0f64;
                        for subset in 0u64..16 {
                            let prepared = subset & 7 | (subset & 8) << 3;
                            if prepared.count_ones() as usize > preparation_capacity {
                                continue;
                            }
                            for executed in 0u64..64 {
                                if executed.count_ones() as usize > execution_capacity
                                    || ((executed & 7).count_ones() as usize) < minimum
                                    || executed & 7 & !prepared != 0
                                {
                                    continue;
                                }
                                let selected = executed | (prepared & 64);
                                let score = offers
                                    .iter()
                                    .filter(|(s, _)| selected & (1 << s) != 0)
                                    .map(|(_, v)| v)
                                    .sum::<f64>();
                                exhaustive = exhaustive.max(score);
                            }
                        }
                        assert_eq!(value, exhaustive);
                    }
                }
            }
        }
        assert!(best_two_stage_cohort(&[], &[(0, 1.0)], &[], 1, 1, 1).is_none());
    }

    fn reference_best_cohort(
        offers: &[(usize, f64)],
        capacity: usize,
    ) -> crate::execution::LaneMask {
        use crate::execution::LaneMask;
        let limit = capacity.min(offers.len());
        if limit == 0 {
            return LaneMask::EMPTY;
        }
        let mut rows = offers.to_vec();
        rows.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        rows.truncate(limit);
        rows.iter().map(|&(slot, _)| slot).collect()
    }

    fn reference_best_two_stage_cohort(
        preparing: &[(usize, f64)],
        ready: &[(usize, f64)],
        finishing: &[(usize, f64)],
        preparation_capacity: usize,
        execution_capacity: usize,
        minimum_preparing: usize,
    ) -> Option<(crate::execution::LaneMask, crate::execution::LaneMask, f64)> {
        use crate::execution::LaneMask;
        fn prefixes(offers: &[(usize, f64)]) -> Vec<(LaneMask, f64)> {
            let mut rows = offers.to_vec();
            rows.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let mut out = Vec::with_capacity(rows.len());
            let mut prefix = (LaneMask::EMPTY, 0.0);
            for &(slot, value) in &rows {
                prefix.0.insert(slot);
                prefix.1 += value;
                out.push(prefix);
            }
            out
        }
        let prepared = prefixes(preparing);
        let runnable = prefixes(ready);
        let terminal = prefixes(finishing);
        let prefix = |rows: &[(LaneMask, f64)], count: usize| {
            count
                .checked_sub(1)
                .map_or((LaneMask::EMPTY, 0.0), |i| rows[i])
        };
        let mut best: Option<(LaneMask, LaneMask, f64)> = None;
        for count in minimum_preparing
            ..=preparing
                .len()
                .min(preparation_capacity)
                .min(execution_capacity)
        {
            let (unlocked, a) = prefix(&prepared, count);
            let (ready_mask, b) = prefix(&runnable, ready.len().min(execution_capacity - count));
            let (finished, c) = prefix(&terminal, finishing.len().min(preparation_capacity - count));
            let candidate = (unlocked | finished, unlocked | ready_mask, a + b + c);
            if best.is_none_or(|old| {
                candidate.2.total_cmp(&old.2).is_gt()
                    || (candidate.2 == old.2 && candidate.0.count_ones() > old.0.count_ones())
            }) {
                best = Some(candidate);
            }
        }
        best
    }

    #[test]
    fn best_cohort_and_two_stage_scratch_match_reference_at_high_concurrency() {
        let mut seed = 0x5EED_CAFE_1234_5678u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut scratch = TwoStageScratch::default();
        for trial in 0..120usize {
            let n = if trial % 4 == 0 {
                512
            } else {
                65 + (next() as usize % 320)
            };
            let mut offers = Vec::with_capacity(n);
            for slot in 0..n {
                // Include frequent equal-score ties to exercise slot tie-breaking.
                let val = ((next() % 37) as f64) * 0.25;
                offers.push((slot, val));
            }
            for &cap in &[1, 8, 32, 64, 128, n, 512] {
                assert_eq!(
                    best_cohort(&offers, cap),
                    reference_best_cohort(&offers, cap),
                    "best_cohort mismatch trial={trial} n={n} cap={cap}"
                );
            }

            // Partition into disjoint preparing / ready / finishing slices.
            let p_len = (next() as usize % 120).min(n);
            let r_len = (next() as usize % 180).min(n - p_len);
            let f_len = (next() as usize % 40).min(n - p_len - r_len);
            let prep = &offers[..p_len];
            let ready = &offers[p_len..p_len + r_len];
            let fin = &offers[p_len + r_len..p_len + r_len + f_len];
            let prep_cap = 1 + (next() as usize % 96);
            let exec_cap = 1 + (next() as usize % 128);
            let min_prep = (next() as usize) % 2;
            let got = best_two_stage_cohort_with_scratch(
                prep,
                ready,
                fin,
                prep_cap,
                exec_cap,
                min_prep,
                &mut scratch,
            );
            let expected = reference_best_two_stage_cohort(
                prep, ready, fin, prep_cap, exec_cap, min_prep,
            );
            match (got, expected) {
                (None, None) => {}
                (Some((g0, g1, gv)), Some((e0, e1, ev))) => {
                    assert_eq!(g0, e0, "trial={trial} first mask mismatch");
                    assert_eq!(g1, e1, "trial={trial} second mask mismatch");
                    assert_eq!(gv.to_bits(), ev.to_bits(), "trial={trial} value bits mismatch");
                }
                _ => panic!("trial={trial} Some/None mismatch: got={got:?} expected={expected:?}"),
            }
        }
    }

    #[test]
    #[ignore = "A/B microbenchmark: run with --release -- --ignored --nocapture --test-threads=1"]
    fn bench_utility_cohort_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        let offers: Vec<(usize, f64)> = (0..512usize)
            .map(|slot| (slot, ((slot * 37 + 13) % 97) as f64 * 0.5))
            .collect();
        let prep = &offers[..128];
        let ready = &offers[128..384];
        let fin = &offers[384..416];

        // 1. best_cohort(512, 64)
        let iters = 20_000usize;
        let t0 = Instant::now();
        let mut acc_ref = 0u32;
        for _ in 0..iters {
            acc_ref = acc_ref.wrapping_add(reference_best_cohort(black_box(&offers), 64).count_ones());
        }
        let ref_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t1 = Instant::now();
        let mut acc_opt = 0u32;
        for _ in 0..iters {
            acc_opt = acc_opt.wrapping_add(best_cohort(black_box(&offers), 64).count_ones());
        }
        let opt_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        assert_eq!(acc_ref, acc_opt);
        println!(
            "| best_cohort_512_k64 | {ref_us:.3} | {opt_us:.3} | {:.2}x |",
            ref_us / opt_us.max(1e-9)
        );

        // 2. best_two_stage_cohort(128, 256, 32, cap=64, exec=64, min=1)
        let iters2 = 10_000usize;
        let t2 = Instant::now();
        let mut sum_ref = 0.0f64;
        for _ in 0..iters2 {
            sum_ref += reference_best_two_stage_cohort(
                black_box(prep),
                black_box(ready),
                black_box(fin),
                64,
                64,
                1,
            )
            .unwrap()
            .2;
        }
        let ref2_us = t2.elapsed().as_secs_f64() * 1e6 / iters2 as f64;

        let mut scratch = TwoStageScratch::default();
        let t3 = Instant::now();
        let mut sum_opt = 0.0f64;
        for _ in 0..iters2 {
            sum_opt += best_two_stage_cohort_with_scratch(
                black_box(prep),
                black_box(ready),
                black_box(fin),
                64,
                64,
                1,
                &mut scratch,
            )
            .unwrap()
            .2;
        }
        let opt2_us = t3.elapsed().as_secs_f64() * 1e6 / iters2 as f64;
        assert_eq!(sum_ref.to_bits(), sum_opt.to_bits());
        println!(
            "| best_two_stage_128_256_32_k64 | {ref2_us:.3} | {opt2_us:.3} | {:.2}x |",
            ref2_us / opt2_us.max(1e-9)
        );
    }

    #[test]
    fn best_two_stage_cohort_matches_reference_on_overlaps_ties_and_512_lanes() {
        let mut scratch = TwoStageScratch::default();
        // Overlapping preparing & finishing slots with exact value ties where union cardinality breaks ties.
        let prep = [(0, 1.0), (1, 1.0), (2, 1.0), (3, 0.0)];
        let ready = [(4, 1.0), (5, 1.0), (6, 0.0)];
        let fin = [(1, 1.0), (2, 1.0), (7, 1.0), (8, 0.0)];
        for prep_cap in 0..=6 {
            for exec_cap in 0..=6 {
                for min_prep in 0..=4 {
                    let got = best_two_stage_cohort_with_scratch(
                        &prep, &ready, &fin, prep_cap, exec_cap, min_prep, &mut scratch,
                    );
                    let expected = reference_best_two_stage_cohort(
                        &prep, &ready, &fin, prep_cap, exec_cap, min_prep,
                    );
                    assert_eq!(
                        got.map(|(a, b, v)| (a, b, v.to_bits())),
                        expected.map(|(a, b, v)| (a, b, v.to_bits())),
                        "overlap/tie mismatch prep_cap={prep_cap} exec_cap={exec_cap} min_prep={min_prep}"
                    );
                }
            }
        }
        // Full 512-lane disjoint & zero-value plateau stress.
        let prep512: Vec<(usize, f64)> = (0..256).map(|i| (i, if i < 64 { 0.0 } else { (i % 7) as f64 * 0.5 })).collect();
        let ready512: Vec<(usize, f64)> = (256..512).map(|i| (i, (i % 5) as f64 * 0.5)).collect();
        let fin512: Vec<(usize, f64)> = (128..384).map(|i| (i, 0.5)).collect();
        for &(pc, ec, mp) in &[(256, 256, 0), (512, 512, 1), (128, 384, 16), (384, 128, 0)] {
            let got = best_two_stage_cohort_with_scratch(
                &prep512, &ready512, &fin512, pc, ec, mp, &mut scratch,
            );
            let expected = reference_best_two_stage_cohort(&prep512, &ready512, &fin512, pc, ec, mp);
            assert_eq!(
                got.map(|(a, b, v)| (a, b, v.to_bits())),
                expected.map(|(a, b, v)| (a, b, v.to_bits())),
                "512-lane mismatch pc={pc} ec={ec} mp={mp}"
            );
        }
    }
}
