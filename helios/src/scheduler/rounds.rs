/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Completed speculative forecasts and unified captured generation rounds.

use super::{policy::{Candidate, CurveCache, bits}, utility::{LaneValue, ValueRate, best_cohort}, *};

#[cfg(test)]
thread_local! {
    /// Powered speculative curve evaluations on this thread, for tests that bound planning work.
    pub(super) static CURVE_EVALUATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

const POPULATION_PRIOR_WEIGHT: f32 = 4.0;
const POPULATION_MAX_WEIGHT: f32 = 64.0;
const CALIBRATION_PRIOR_WEIGHT: f64 = 4.0;
const POPULATION_CALIBRATION_MAX_WEIGHT: f64 = 64.0;
const CALIBRATION_FACTOR_MAX: f64 = 4.0;
const REQUEST_CALIBRATION_PRIOR_WEIGHT: f64 = 2.0;
const REQUEST_CALIBRATION_MAX_WEIGHT: f64 = 32.0;
const REQUEST_CALIBRATION_HALF_LIFE: f64 = 128.0;
const REQUEST_CALIBRATION_ANCHOR_FLOOR: f64 = 0.05;
const SURPLUS_HISTORY_CAPACITY: usize = 256;
const SURPLUS_MIN_SAMPLES: usize = 4;
const SURPLUS_FACTOR_MAX: f64 = 2.0;
const INLINE_SURPLUS_DEPTHS: usize = 16;
const BITSET_FRONTIER_WORDS: usize = 64;
const BITSET_FRONTIER_CAP: usize = BITSET_FRONTIER_WORDS * 64;

/// Self-inverse IEEE-754 descending total-order bit bijection:
/// `f64_from_desc_key(desc_f64_key(x)).to_bits() == x.to_bits()` for all `x: f64`.
#[inline]
fn f64_from_desc_key(key: u64) -> f64 {
    let mask = if (key as i64) < 0 { 0 } else { 0x7fff_ffff_ffff_ffff };
    f64::from_bits(key ^ mask)
}

/// Maps any IEEE-754 `f64` to an unsigned integer whose natural ascending order
/// matches `b.total_cmp(&a)` (descending total order) bit-for-bit across finite
/// values, signed zeros, infinities, and NaN payloads.
#[inline]
fn desc_f64_key(x: f64) -> u64 {
    let bits = x.to_bits();
    let mask = if (bits as i64) < 0 { 0 } else { 0x7fff_ffff_ffff_ffff };
    bits ^ mask
}

/// Adaptive 256-bucket MSB radix sort for `(desc_f64_key, payload)` pairs, bit-exact
/// identical to `items.sort_unstable()` while avoiding `O(N log N)` comparisons on
/// wide high-concurrency score arrays.
fn sort_keyed_u64_u64(items: &mut [(u64, u64)], scratch: &mut Vec<(u64, u64)>) {
    sort_keyed_u64_u64_depth(items, scratch, 0);
}

fn sort_keyed_u64_u64_depth(items: &mut [(u64, u64)], scratch: &mut Vec<(u64, u64)>, depth: u8) {
    let n = items.len();
    if n < 128 || depth >= 2 {
        items.sort_unstable();
        return;
    }
    let mut min_k = u64::MAX;
    let mut max_k = 0u64;
    for &(k, _) in items.iter() {
        min_k = min_k.min(k);
        max_k = max_k.max(k);
    }
    if min_k == max_k {
        items.sort_unstable();
        return;
    }
    let shift = 56usize.saturating_sub((min_k ^ max_k).leading_zeros() as usize);
    let mut counts = [0usize; 256];
    for &(k, _) in items.iter() {
        counts[((k >> shift) & 0xff) as usize] += 1;
    }
    let mut offsets = [0usize; 256];
    let mut sum = 0usize;
    for b in 0..256 {
        offsets[b] = sum;
        sum += counts[b];
    }
    let mut cursors = offsets;
    if scratch.len() < n {
        scratch.resize(n, (0, 0));
    }
    for &entry in items.iter() {
        let b = ((entry.0 >> shift) & 0xff) as usize;
        let dst = cursors[b];
        scratch[dst] = entry;
        cursors[b] = dst + 1;
    }
    items.copy_from_slice(&scratch[..n]);
    for b in 0..256 {
        let len = counts[b];
        if len > 1 {
            let start = offsets[b];
            if len >= 128 && shift > 0 {
                sort_keyed_u64_u64_depth(&mut items[start..start + len], scratch, depth + 1);
            } else {
                items[start..start + len].sort_unstable();
            }
        }
    }
}

/// Adaptive 256-bucket MSB radix sort for descending `f64::total_cmp` slices.
fn sort_desc_f64_keys(keys: &mut [u64], scratch: &mut Vec<u64>, depth: u8) {
    let n = keys.len();
    if n < 128 || depth >= 2 {
        keys.sort_unstable();
        return;
    }
    let mut min_k = u64::MAX;
    let mut max_k = 0u64;
    for &k in keys.iter() {
        min_k = min_k.min(k);
        max_k = max_k.max(k);
    }
    if min_k == max_k {
        return;
    }
    let shift = 56usize.saturating_sub((min_k ^ max_k).leading_zeros() as usize);
    let mut counts = [0usize; 256];
    for &k in keys.iter() {
        counts[((k >> shift) & 0xff) as usize] += 1;
    }
    let mut offsets = [0usize; 256];
    let mut sum = 0usize;
    for b in 0..256 {
        offsets[b] = sum;
        sum += counts[b];
    }
    let mut cursors = offsets;
    if scratch.len() < n {
        scratch.resize(n, 0);
    }
    for &k in keys.iter() {
        let b = ((k >> shift) & 0xff) as usize;
        let dst = cursors[b];
        scratch[dst] = k;
        cursors[b] = dst + 1;
    }
    keys.copy_from_slice(&scratch[..n]);
    for b in 0..256 {
        let len = counts[b];
        if len > 1 {
            let start = offsets[b];
            if len >= 128 && shift > 0 {
                sort_desc_f64_keys(&mut keys[start..start + len], scratch, depth + 1);
            } else {
                keys[start..start + len].sort_unstable();
            }
        }
    }
}

/// Fixed-capacity max-priority queue over unique dense rank indices `0..N` (`N <= 4096`).
/// Preserves exact descending pop order with O(1) push and O(1) 2-level `lzcnt` pop_max.
struct BitsetFrontier {
    words: [u64; BITSET_FRONTIER_WORDS],
    nonempty_words: u64,
    len: usize,
}

impl BitsetFrontier {
    fn new() -> Self {
        Self { words: [0; BITSET_FRONTIER_WORDS], nonempty_words: 0, len: 0 }
    }

    #[inline]
    fn reset(&mut self, _universe: usize) {
        let mut mask = self.nonempty_words;
        while mask != 0 {
            let w = mask.trailing_zeros() as usize;
            self.words[w] = 0;
            mask &= mask - 1;
        }
        self.nonempty_words = 0;
        self.len = 0;
    }

    #[inline]
    fn push(&mut self, rank: usize) {
        let word = rank >> 6;
        let bit = 1u64 << (rank & 63);
        debug_assert_eq!(self.words[word] & bit, 0, "ranks in frontier must be unique");
        self.words[word] |= bit;
        self.nonempty_words |= 1u64 << word;
        self.len += 1;
    }

    #[cfg(test)]
    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[cfg(test)]
    #[inline]
    fn pop_max(&mut self) -> usize {
        debug_assert!(self.len > 0 && self.nonempty_words != 0);
        let w = 63 - self.nonempty_words.leading_zeros() as usize;
        let word = self.words[w];
        let bit = 63 - word.leading_zeros() as usize;
        let updated = word ^ (1u64 << bit);
        self.words[w] = updated;
        if updated == 0 {
            self.nonempty_words ^= 1u64 << w;
        }
        self.len -= 1;
        (w << 6) | bit
    }

    #[inline]
    fn pop_excess<F: FnMut(usize)>(&mut self, target_len: usize, mut on_evict: F) {
        if self.len <= target_len {
            return;
        }
        let mut to_pop = self.len - target_len;
        self.len = target_len;
        let mut nonempty = self.nonempty_words;
        while to_pop > 0 {
            debug_assert!(nonempty != 0);
            let w = 63 - nonempty.leading_zeros() as usize;
            let mut word = self.words[w];
            let base = w << 6;
            while word != 0 && to_pop > 0 {
                let bit = 63 - word.leading_zeros() as usize;
                word ^= 1u64 << bit;
                to_pop -= 1;
                on_evict(base | bit);
            }
            self.words[w] = word;
            if word == 0 {
                nonempty ^= 1u64 << w;
            }
        }
        self.nonempty_words = nonempty;
    }
}

/// Populates `out_slots` with the leading `k = cohort.min(hint.len())` slots ordered by
/// ascending `(desc_f64_key(score_of(slot)), slot)` — bit-exact identical to
/// `select_nth_unstable_by` + `sort_unstable_by` using `b.total_cmp(&a).then(a_slot.cmp(&b_slot))`.
///
/// Exploits temporal rank stability across shapes in a planning pass:
/// - `k == 1` and `k <= 8 && k < N`: O(N) stack-resident top-k scans without heap writes.
/// - General `k`: verifies in O(N) whether `hint[..k]` is already strictly ascending and
///   strictly beats `hint[k..]`; only partitions/sorts and refreshes `hint` on order changes.
fn select_ordered_slots<F: Fn(usize) -> f64>(
    hint: &mut [usize],
    cohort: usize,
    score_of: F,
    scratch: &mut Vec<(u64, usize)>,
    out_slots: &mut Vec<usize>,
) {
    out_slots.clear();
    let n = hint.len();
    let k = cohort.min(n);
    if k == 0 {
        return;
    }
    if k == 1 {
        let mut best = (u64::MAX, usize::MAX);
        for &slot in hint.iter() {
            let cand = (desc_f64_key(score_of(slot)), slot);
            if cand < best {
                best = cand;
            }
        }
        out_slots.push(best.1);
        return;
    }
    if k <= 8 && k < n {
        let mut top = [(u64::MAX, usize::MAX); 8];
        let mut filled = 0usize;
        for &slot in hint.iter() {
            let cand = (desc_f64_key(score_of(slot)), slot);
            if filled < k {
                let mut pos = filled;
                while pos > 0 && cand < top[pos - 1] {
                    top[pos] = top[pos - 1];
                    pos -= 1;
                }
                top[pos] = cand;
                filled += 1;
            } else if cand < top[k - 1] {
                let mut pos = k - 1;
                while pos > 0 && cand < top[pos - 1] {
                    top[pos] = top[pos - 1];
                    pos -= 1;
                }
                top[pos] = cand;
            }
        }
        out_slots.extend(top[..k].iter().map(|&(_, slot)| slot));
        return;
    }
    let mut prefix_sorted = true;
    let mut prev = (0u64, 0usize);
    for (i, &slot) in hint[..k].iter().enumerate() {
        let cur = (desc_f64_key(score_of(slot)), slot);
        if i > 0 && cur <= prev {
            prefix_sorted = false;
            break;
        }
        prev = cur;
    }
    if prefix_sorted {
        let boundary = prev;
        let mut suffix_ok = true;
        for &slot in &hint[k..] {
            if (desc_f64_key(score_of(slot)), slot) <= boundary {
                suffix_ok = false;
                break;
            }
        }
        if suffix_ok {
            out_slots.extend_from_slice(&hint[..k]);
            return;
        }
    }
    scratch.clear();
    scratch.extend(hint.iter().map(|&slot| (desc_f64_key(score_of(slot)), slot)));
    if k < n {
        scratch.select_nth_unstable(k - 1);
        scratch[..k].sort_unstable();
    } else {
        scratch.sort_unstable();
    }
    for (dst, &(_, slot)) in hint.iter_mut().zip(scratch.iter()) {
        *dst = slot;
    }
    out_slots.extend(scratch[..k].iter().map(|&(_, slot)| slot));
}

#[derive(Clone, Copy)]
struct DepthCalibration {
    realized: f64,
    predicted: f64,
    weight: f64,
    observed: bool,
}

impl DepthCalibration {
    fn new(prior: f64) -> Self {
        Self { realized: prior, predicted: prior, weight: CALIBRATION_PRIOR_WEIGHT, observed: false }
    }

    fn observe_weighted(&mut self, realized: f64, predicted: f64, sample_weight: f64) {
        debug_assert!(realized.is_finite() && (0.0..=1.0).contains(&realized));
        debug_assert!(predicted.is_finite() && (0.0..=1.0).contains(&predicted));
        debug_assert!(sample_weight.is_finite() && (0.0..=1.0).contains(&sample_weight));
        if sample_weight <= 1e-6 {
            return;
        }
        self.weight = (self.weight + sample_weight).min(POPULATION_CALIBRATION_MAX_WEIGHT);
        let alpha = sample_weight / self.weight;
        self.realized += alpha * (realized - self.realized);
        self.predicted += alpha * (predicted - self.predicted);
        self.observed = true;
    }

    fn factor(self) -> f64 {
        if self.predicted > 1e-6 {
            (self.realized / self.predicted).clamp(0.0, CALIBRATION_FACTOR_MAX)
        } else {
            1.0
        }
    }
}

/// Request-local aged per-step verification calibration shrunk toward the global prior.
#[derive(Clone, Copy)]
struct RequestCalibration {
    realized: f64,
    predicted: f64,
    weight: f64,
    observed_at: u32,
}

impl RequestCalibration {
    fn new(generated: u32) -> Self {
        Self { realized: 0.0, predicted: 0.0, weight: 0.0, observed_at: generated }
    }

    fn decay(generated: u32, observed_at: u32) -> f64 {
        (-f64::from(generated.saturating_sub(observed_at)) / REQUEST_CALIBRATION_HALF_LIFE).exp2()
    }

    fn weight_at(self, generated: u32) -> f64 {
        self.weight * Self::decay(generated, self.observed_at)
    }

    fn information_at(self, generated: u32) -> f64 {
        let base = if self.weight > 0.0 { self.weight } else { REQUEST_CALIBRATION_PRIOR_WEIGHT };
        base * Self::decay(generated, self.observed_at)
    }

    fn local_factor(self) -> Option<f64> {
        if self.weight == 0.0 {
            None
        } else if self.predicted > 1e-6 {
            Some((self.realized / self.predicted).clamp(0.0, CALIBRATION_FACTOR_MAX))
        } else {
            Some(1.0)
        }
    }

    fn observe(&mut self, realized: f64, predicted: f64, sample_weight: f64, generated: u32, prior_factor: f64) {
        debug_assert!(realized.is_finite() && (0.0..=1.0).contains(&realized));
        debug_assert!(predicted.is_finite() && (0.0..=1.0).contains(&predicted));
        debug_assert!(sample_weight.is_finite() && (0.0..=1.0).contains(&sample_weight));
        if sample_weight <= 1e-6 {
            return;
        }
        let aged = if self.weight == 0.0 {
            let anchor = predicted.max(REQUEST_CALIBRATION_ANCHOR_FLOOR);
            self.predicted = anchor;
            self.realized = (anchor * prior_factor).clamp(0.0, 1.0);
            REQUEST_CALIBRATION_PRIOR_WEIGHT * Self::decay(generated, self.observed_at)
        } else {
            self.weight_at(generated)
        };
        self.weight = (aged + sample_weight).min(REQUEST_CALIBRATION_MAX_WEIGHT);
        let alpha = sample_weight / self.weight;
        self.realized += alpha * (realized - self.realized);
        self.predicted += alpha * (predicted - self.predicted);
        self.observed_at = generated;
    }
}

enum SurplusCurve {
    Inline {
        len: u8,
        actual: [f32; INLINE_SURPLUS_DEPTHS],
        forecast: [f32; INLINE_SURPLUS_DEPTHS],
    },
    Heap {
        actual: Vec<f32>,
        forecast: Vec<f32>,
    },
}

impl SurplusCurve {
    fn from_slices(actual: &[f32], forecast: &[f32]) -> Self {
        if actual.len() <= INLINE_SURPLUS_DEPTHS {
            let mut a = [0.0f32; INLINE_SURPLUS_DEPTHS];
            let mut f = [0.0f32; INLINE_SURPLUS_DEPTHS];
            a[..actual.len()].copy_from_slice(actual);
            f[..forecast.len()].copy_from_slice(forecast);
            Self::Inline { len: actual.len() as u8, actual: a, forecast: f }
        } else {
            Self::Heap { actual: actual.to_vec(), forecast: forecast.to_vec() }
        }
    }

    fn set_from_slices(&mut self, actual: &[f32], forecast: &[f32]) {
        if actual.len() <= INLINE_SURPLUS_DEPTHS {
            match self {
                Self::Inline { len, actual: dst_a, forecast: dst_f } => {
                    *len = actual.len() as u8;
                    dst_a[..actual.len()].copy_from_slice(actual);
                    dst_f[..forecast.len()].copy_from_slice(forecast);
                }
                Self::Heap { .. } => {
                    *self = Self::from_slices(actual, forecast);
                }
            }
        } else {
            match self {
                Self::Heap { actual: dst_a, forecast: dst_f } => {
                    dst_a.clear();
                    dst_a.extend_from_slice(actual);
                    dst_f.clear();
                    dst_f.extend_from_slice(forecast);
                }
                Self::Inline { .. } => {
                    *self = Self::from_slices(actual, forecast);
                }
            }
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len as usize,
            Self::Heap { actual, .. } => actual.len(),
        }
    }

    fn slices(&self) -> (&[f32], &[f32]) {
        match self {
            Self::Inline { len, actual, forecast } => {
                let n = *len as usize;
                (&actual[..n], &forecast[..n])
            }
            Self::Heap { actual, forecast } => (actual.as_slice(), forecast.as_slice()),
        }
    }
}

#[derive(Default)]
struct SurplusTableCache {
    entries: Vec<(usize, Option<std::sync::Arc<SurplusTable>>)>,
    actual_keys: Vec<u64>,
    forecast_keys: Vec<u64>,
    sort_scratch: Vec<u64>,
    counts: Vec<usize>,
}

/// Rolling windows of paired `(actual, pre-step forecast)` calibrated prefix curves
/// for estimating the GPU causal prefix allocator's cross-lane order-statistic surplus.
/// Depth-1 (`width = 2`) pairs are stored in a dedicated 256-entry ring so sustained
/// `W=2` rounds keep depth-1 surplus fresh without evicting deeper (`depth >= 2`) curves.
struct SurplusHistory {
    deep: Vec<SurplusCurve>,
    deep_next: usize,
    depth_one: Vec<(f32, f32)>,
    depth_one_next: usize,
    table_cache: std::cell::RefCell<SurplusTableCache>,
}

impl SurplusHistory {
    fn new() -> Self {
        Self {
            deep: Vec::with_capacity(SURPLUS_HISTORY_CAPACITY),
            deep_next: 0,
            depth_one: Vec::with_capacity(SURPLUS_HISTORY_CAPACITY),
            depth_one_next: 0,
            table_cache: std::cell::RefCell::new(SurplusTableCache::default()),
        }
    }

    fn push_slice(&mut self, actual: &[f32], forecast: &[f32]) {
        debug_assert_eq!(actual.len(), forecast.len());
        if let (Some(&a0), Some(&f0)) = (actual.first(), forecast.first()) {
            if self.depth_one.len() < SURPLUS_HISTORY_CAPACITY {
                self.depth_one.push((a0, f0));
            } else {
                self.depth_one[self.depth_one_next] = (a0, f0);
                self.depth_one_next = (self.depth_one_next + 1) % SURPLUS_HISTORY_CAPACITY;
            }
            self.table_cache.get_mut().entries.clear();
        }
        if actual.len() >= 2 {
            if self.deep.len() < SURPLUS_HISTORY_CAPACITY {
                self.deep.push(SurplusCurve::from_slices(actual, forecast));
            } else {
                self.deep[self.deep_next].set_from_slices(actual, forecast);
                self.deep_next = (self.deep_next + 1) % SURPLUS_HISTORY_CAPACITY;
            }
        }
    }

    #[cfg(test)]
    fn push(&mut self, actual: Vec<f32>, forecast: Vec<f32>) {
        self.push_slice(&actual, &forecast);
    }

    /// Build prefix sums in descending `f64::total_cmp` order from encoded keys.
    ///
    /// Using `desc_f64_key` / `f64_from_desc_key` keeps key encoding and prefix
    /// construction internally total-order-consistent across all IEEE-754 bit
    /// patterns (including `-0.0` and signed NaNs). Any NaN sample still yields
    /// NaN totals in `SurplusTable::new`, which marks the table `valid = false`
    /// so `factor` / `factor_valid_scaled` fail safe to `1.0` without reading
    /// `prefix`.
    fn build_from_scratch(
        depth: usize,
        samples: usize,
        actual_keys: &mut [u64],
        forecast_keys: &mut [u64],
        sort_scratch: &mut Vec<u64>,
    ) -> SurplusTable {
        sort_desc_f64_keys(actual_keys, sort_scratch, 0);
        sort_desc_f64_keys(forecast_keys, sort_scratch, 0);
        let mut prefix = Vec::with_capacity(actual_keys.len() + 1);
        prefix.push((0.0, 0.0));
        let (mut a_sum, mut f_sum) = (0.0, 0.0);
        for (&ak, &fk) in actual_keys.iter().zip(forecast_keys.iter()) {
            a_sum += f64_from_desc_key(ak);
            f_sum += f64_from_desc_key(fk);
            prefix.push((a_sum, f_sum));
        }
        SurplusTable::new(depth, samples, prefix)
    }

    fn build_depth_one_with_cache(&self, cache: &mut SurplusTableCache) -> Option<SurplusTable> {
        let samples = self.depth_one.len();
        if samples < SURPLUS_MIN_SAMPLES {
            return None;
        }
        cache.actual_keys.clear();
        cache.forecast_keys.clear();
        cache.actual_keys.reserve(samples);
        cache.forecast_keys.reserve(samples);
        for &(a0, f0) in &self.depth_one {
            let a = f64::from(a0).clamp(0.0, 1.0);
            let f = f64::from(f0).clamp(0.0, 1.0);
            cache.actual_keys.push(desc_f64_key(a));
            cache.forecast_keys.push(desc_f64_key(f));
        }
        Some(Self::build_from_scratch(
            1,
            samples,
            &mut cache.actual_keys,
            &mut cache.forecast_keys,
            &mut cache.sort_scratch,
        ))
    }

    fn table_shared(&self, depth: usize) -> Option<std::sync::Arc<SurplusTable>> {
        if depth == 0 {
            return None;
        }
        let mut cache_guard = self.table_cache.borrow_mut();
        let cache = &mut *cache_guard;
        if let Some((_, cached)) = cache.entries.iter().find(|&&(d, _)| d == depth) {
            return cached.clone();
        }
        let built = if depth == 1 {
            self.build_depth_one_with_cache(cache)
        } else if self.deep.len() >= SURPLUS_MIN_SAMPLES {
            // Choose the deepest effective depth in 2..=depth with at least SURPLUS_MIN_SAMPLES
            // entries in `deep`, falling back conservatively to `depth_one` (eff_depth=1) only
            // when no deeper history exists yet, without extrapolating past observed depths.
            cache.counts.clear();
            cache.counts.resize(depth, 0);
            for entry in &self.deep {
                let capped = entry.len().min(depth);
                if capped >= 2 {
                    cache.counts[capped - 1] += 1;
                }
            }
            let mut samples = 0usize;
            let mut eff_depth = 0usize;
            for d in (2..=depth).rev() {
                samples += cache.counts[d - 1];
                if samples >= SURPLUS_MIN_SAMPLES {
                    eff_depth = d;
                    break;
                }
            }
            if eff_depth >= 2 {
                cache.actual_keys.clear();
                cache.forecast_keys.clear();
                let total = samples * eff_depth;
                cache.actual_keys.reserve(total);
                cache.forecast_keys.reserve(total);
                for entry in &self.deep {
                    if entry.len() < eff_depth {
                        continue;
                    }
                    let (actual, forecast) = entry.slices();
                    for d in 0..eff_depth {
                        let a = f64::from(actual[d]).clamp(0.0, 1.0);
                        let f = f64::from(forecast[d]).clamp(0.0, 1.0);
                        cache.actual_keys.push(desc_f64_key(a));
                        cache.forecast_keys.push(desc_f64_key(f));
                    }
                }
                Some(Self::build_from_scratch(
                    eff_depth,
                    samples,
                    &mut cache.actual_keys,
                    &mut cache.forecast_keys,
                    &mut cache.sort_scratch,
                ))
            } else {
                self.build_depth_one_with_cache(cache)
            }
        } else {
            self.build_depth_one_with_cache(cache)
        }
        .map(std::sync::Arc::new);
        cache.entries.push((depth, built.clone()));
        built
    }

    #[cfg(test)]
    fn build_table(&self, depth: usize) -> Option<SurplusTable> {
        self.table_shared(depth).map(|table| (*table).clone())
    }
}

#[derive(Clone)]
pub(super) struct SurplusTable {
    depth: usize,
    #[cfg_attr(not(test), allow(dead_code))]
    samples: usize,
    samples_f: f64,
    max_pos: f64,
    last: usize,
    actual_total: f64,
    forecast_total: f64,
    valid: bool,
    /// Interleaved `(actual_prefix[i], forecast_prefix[i])` so both lookups hit
    /// one cache line and share one `(lo, hi, frac)` interpolation calculation.
    prefix: Vec<(f64, f64)>,
}

impl SurplusTable {
    fn new(depth: usize, samples: usize, prefix: Vec<(f64, f64)>) -> Self {
        let (actual_total, forecast_total) = prefix.last().copied().unwrap_or((0.0, 0.0));
        // IEEE-754 comparisons with NaN evaluate false, so any NaN sample keeps
        // `valid == false` and forces `factor` / `factor_valid_scaled` to return
        // `1.0` without consulting `prefix`.
        let valid = actual_total > 1e-9 && forecast_total > 1e-9 && !prefix.is_empty();
        let last = prefix.len().saturating_sub(1);
        Self {
            depth,
            samples,
            samples_f: samples as f64,
            max_pos: (samples * depth) as f64,
            last,
            actual_total,
            forecast_total,
            valid,
            prefix,
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn factor(&self, lanes: usize, draft_budget: usize, alpha: f64) -> f64 {
        if !self.valid || lanes < 2 || draft_budget == 0 || draft_budget >= lanes * self.depth {
            return 1.0;
        }
        let cohort_scale = (1.0 - 1.0 / lanes as f64) * alpha.min(1.0);
        self.factor_valid_scaled(lanes, draft_budget, cohort_scale)
    }

    #[inline]
    fn factor_valid_scaled(&self, lanes: usize, draft_budget: usize, cohort_scale: f64) -> f64 {
        if draft_budget >= lanes * self.depth {
            return 1.0;
        }
        let quota = draft_budget as f64 / lanes as f64;
        let pos = (quota * self.samples_f).clamp(0.0, self.max_pos);
        // `pos` is finite and clamped to `[0.0, max_pos]`, so truncation equals `floor()`.
        let lo = (pos as usize).min(self.last);
        let hi = (lo + 1).min(self.last);
        let frac = pos - lo as f64;
        let (a_lo, f_lo) = self.prefix[lo];
        let (a_hi, f_hi) = self.prefix[hi];
        let actual = a_lo + frac * (a_hi - a_lo);
        let forecast = f_lo + frac * (f_hi - f_lo);
        if forecast <= 1e-9 {
            return 1.0;
        }
        // Normalized Lorenz concentration ratio over linear calibrated survival:
        // identically 1.0 at full quota, under pure mean shifts, and under pure
        // between-request heterogeneity. Dampen smoothly when alpha < 1.0 already
        // applies a concave boost to prefix survival.
        let raw_ratio = (actual * self.forecast_total) / (forecast * self.actual_total);
        (1.0 + cohort_scale * (raw_ratio - 1.0)).clamp(1.0, SURPLUS_FACTOR_MAX)
    }
}

#[derive(Clone)]
struct Forecast {
    request: RequestHandle,
    prefixes: Vec<speculation::PrefixEstimate>,
    calibration: Vec<RequestCalibration>,
}

impl Forecast {
    fn new(request: RequestHandle, prior: &[f32], generated: u32) -> Self {
        Self {
            request,
            prefixes: prior.iter().map(|&p| speculation::PrefixEstimate::new(f64::from(p), generated)).collect(),
            calibration: vec![RequestCalibration::new(generated); prior.len()],
        }
    }

    fn prior_calibration_factor(&self, depth: usize, global: &[DepthCalibration]) -> f64 {
        if let Some(entry) = global.get(depth).filter(|entry| entry.observed) {
            return entry.factor();
        }
        // Unobserved deeper prefixes inherit the deepest verified step's calibration
        // rather than defaulting to unity, preventing upward drift when shallow shapes run.
        for prev in (0..depth).rev() {
            if let Some(factor) = self.calibration.get(prev).and_then(|entry| entry.local_factor()) {
                return factor;
            }
            if let Some(entry) = global.get(prev).filter(|entry| entry.observed) {
                return entry.factor();
            }
        }
        global.get(depth).map_or(1.0, |entry| entry.factor())
    }

    #[cfg(test)]
    fn calibration_factor(&self, depth: usize, global: &[DepthCalibration]) -> f64 {
        if let Some(factor) = self.calibration.get(depth).and_then(|entry| entry.local_factor()) {
            return factor;
        }
        self.prior_calibration_factor(depth, global)
    }

    fn calibration_information(&self, depth: usize, generated: u32) -> f64 {
        self.calibration.get(depth).map_or(REQUEST_CALIBRATION_PRIOR_WEIGHT, |entry| entry.information_at(generated))
    }

    fn observe_calibration(&mut self, depth: usize, realized: f64, predicted: f64, sample_weight: f64, generated: u32, global: &[DepthCalibration]) {
        let prior = self.prior_calibration_factor(depth, global);
        if let Some(entry) = self.calibration.get_mut(depth) {
            entry.observe(realized, predicted, sample_weight, generated, prior);
        }
    }
}

pub(super) enum StackCurve {
    Inline {
        len: usize,
        data: [f64; INLINE_SURPLUS_DEPTHS],
    },
    Heap(Vec<f64>),
}

impl StackCurve {
    #[inline]
    pub(super) fn as_slice(&self) -> &[f64] {
        match self {
            Self::Inline { len, data } => &data[..*len],
            Self::Heap(vec) => vec.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [f64] {
        match self {
            Self::Inline { len, data } => &mut data[..*len],
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }

    fn into_vec(self) -> Vec<f64> {
        match self {
            Self::Inline { len, data } => data[..len].to_vec(),
            Self::Heap(vec) => vec,
        }
    }
}

pub(super) struct Forecasts {
    requests: Vec<Option<Forecast>>,
    pub(super) population: Vec<f32>,
    population_weight: Vec<f32>,
    calibration: Vec<DepthCalibration>,
    surplus: SurplusHistory,
    forecast_gen: u64,
}

impl Forecasts {
    #[cfg(test)]
    pub(super) fn new(token_capacity: usize) -> Self {
        Self::with_slots(token_capacity, REQUEST_LANES)
    }

    pub(super) fn with_slots(token_capacity: usize, slots: usize) -> Self {
        let depths = token_capacity - 1;
        let population: Vec<f32> = (0..depths)
            .map(|i| 0.5f32.powi(i as i32 + 1)).collect();
        let population_weight = vec![POPULATION_PRIOR_WEIGHT; depths];
        let calibration = vec![DepthCalibration::new(0.5); depths];
        Self {
            requests: (0..slots).map(|_| None).collect(),
            population,
            population_weight,
            calibration,
            surplus: SurplusHistory::new(),
            forecast_gen: 0,
        }
    }

    #[inline]
    pub(super) fn generation(&self) -> u64 {
        self.forecast_gen
    }

    /// Moves the mean survival of the prefix at `depth` toward one observed value,
    /// warming up from `POPULATION_PRIOR_WEIGHT` to `POPULATION_MAX_WEIGHT`.
    pub(super) fn observe_population(&mut self, depth: usize, prefix: f32) {
        debug_assert!(prefix.is_finite() && (0.0..=1.0).contains(&prefix));
        let weight = (self.population_weight[depth] + 1.0).min(POPULATION_MAX_WEIGHT);
        self.population_weight[depth] = weight;
        self.population[depth] += (prefix - self.population[depth]) / weight;
        self.forecast_gen = self.forecast_gen.wrapping_add(1);
    }

    /// Updates the host population prior along the conditional per-step chain rule from
    /// one lane's observed cumulative prefix survivals, keeping deeper unobserved prefixes
    /// proportional to observed shallower acceptance.
    pub(super) fn observe_population_row(&mut self, observed: &[(usize, f64)]) {
        if observed.is_empty() {
            return;
        }
        self.forecast_gen = self.forecast_gen.wrapping_add(1);
        let len = self.population.len();
        let mut stack_conditional = [0.0f64; INLINE_SURPLUS_DEPTHS];
        let mut heap_conditional;
        let conditional: &mut [f64] = if len <= INLINE_SURPLUS_DEPTHS {
            &mut stack_conditional[..len]
        } else {
            heap_conditional = vec![0.0f64; len];
            &mut heap_conditional[..]
        };
        let mut prev_pop = 1.0f64;
        for (dst, &p) in conditional.iter_mut().zip(&self.population) {
            let target = f64::from(p).clamp(0.0, prev_pop);
            *dst = if prev_pop > 1e-6 { (target / prev_pop).clamp(0.0, 1.0) } else { 0.0 };
            prev_pop = target;
        }
        let mut prev_realized = 1.0f64;
        for &(depth, realized) in observed {
            let sample_weight = prev_realized.clamp(0.0, 1.0);
            if sample_weight > 1e-6 {
                let cond = (realized / sample_weight).clamp(0.0, 1.0);
                let weight = (f64::from(self.population_weight[depth]) + sample_weight)
                    .min(f64::from(POPULATION_MAX_WEIGHT));
                self.population_weight[depth] = weight as f32;
                conditional[depth] += sample_weight * (cond - conditional[depth]) / weight;
            }
            prev_realized = realized.clamp(0.0, prev_realized);
        }
        let mut survival = 1.0f64;
        for (dst, &cond) in self.population.iter_mut().zip(conditional.iter()) {
            survival *= cond.clamp(0.0, 1.0);
            *dst = survival as f32;
        }
    }

    /// Calibrates raw per-step GPU confidence against realized conditional survival at `depth`.
    #[cfg(test)]
    pub(super) fn observe_calibration(&mut self, depth: usize, realized: f64, predicted: f64) {
        self.observe_calibration_weighted(depth, realized, predicted, 1.0);
    }

    pub(super) fn observe_calibration_weighted(&mut self, depth: usize, realized: f64, predicted: f64, sample_weight: f64) {
        if let Some(entry) = self.calibration.get_mut(depth) {
            entry.observe_weighted(realized, predicted, sample_weight);
            if sample_weight > 1e-6 {
                self.forecast_gen = self.forecast_gen.wrapping_add(1);
            }
        }
    }

    #[cfg(test)]
    pub(super) fn calibration_factor(&self, depth: usize) -> f64 {
        if let Some(entry) = self.calibration.get(depth).filter(|entry| entry.observed) {
            return entry.factor();
        }
        for prev in (0..depth).rev() {
            if let Some(entry) = self.calibration.get(prev).filter(|entry| entry.observed) {
                return entry.factor();
            }
        }
        self.calibration.get(depth).map_or(1.0, |entry| entry.factor())
    }

    #[cfg(test)]
    pub(super) fn request_calibration_factor(&self, request: RequestHandle, depth: usize) -> f64 {
        self.requests[request.slot as usize]
            .as_ref()
            .filter(|forecast| forecast.request == request)
            .map_or_else(
                || self.calibration_factor(depth),
                |forecast| forecast.calibration_factor(depth, &self.calibration),
            )
    }

    #[cfg(test)]
    pub(super) fn observe_surplus(&mut self, actual: Vec<f32>, forecast: Vec<f32>) {
        self.surplus.push(actual, forecast);
    }

    pub(super) fn observe_surplus_slice(&mut self, actual: &[f32], forecast: &[f32]) {
        self.surplus.push_slice(actual, forecast);
    }

    #[cfg(test)]
    pub(super) fn surplus_table(&self, depth: usize) -> Option<SurplusTable> {
        self.surplus.build_table(depth)
    }

    pub(super) fn surplus_table_shared(&self, depth: usize) -> Option<std::sync::Arc<SurplusTable>> {
        self.surplus.table_shared(depth)
    }

    #[cfg(test)]
    pub(super) fn surplus_deep_entries(&self) -> usize {
        self.surplus.deep.len()
    }

    #[cfg(test)]
    pub(super) fn surplus_depth_one_entries(&self) -> usize {
        self.surplus.depth_one.len()
    }
}

pub(super) struct HostPrefixRanking {
    /// Stride per slot in `expected_by_len` (`completion_token_capacity`, >= 1).
    /// `expected_by_len[slot * stride + (len - 1)]` equals
    /// `1.0 + probabilities[slot][..len - 1].iter().sum::<f64>()` bit-for-bit.
    stride: usize,
    expected_by_len: Vec<f64>,
    rank_offsets: Vec<usize>,
    rank_entries: Vec<u32>,
    slots_by_rank: Vec<u32>,
    max_slot_ranks: usize,
}

impl HostPrefixRanking {
    #[inline]
    fn slot_ranks(&self, slot: usize) -> &[u32] {
        &self.rank_entries[self.rank_offsets[slot]..self.rank_offsets[slot + 1]]
    }

    #[inline]
    fn expected(&self, slot: usize, length: usize) -> f64 {
        debug_assert!(length >= 1 && length <= self.stride);
        self.expected_by_len[slot * self.stride + (length - 1)]
    }

    #[cfg(test)]
    pub(super) fn extend_cohort(
        &self,
        slot: usize,
        lengths: &mut [usize],
        frontier: &mut std::collections::BinaryHeap<usize>,
        draft_budget: usize,
    ) {
        let ranks = self.slot_ranks(slot);
        lengths[slot] = 1 + ranks.len();
        for &rank in ranks {
            frontier.push(rank as usize);
        }
        while frontier.len() > draft_budget {
            lengths[self.slots_by_rank[frontier.pop().unwrap()] as usize] -= 1;
        }
    }
}

fn select_top_prefixes(
    positions: &mut [(f64, usize, usize)],
    remaining: usize,
) -> &[(f64, usize, usize)] {
    if remaining >= positions.len() {
        return positions;
    }
    if remaining == 0 {
        return &[];
    }
    positions.select_nth_unstable_by(remaining, |a, b| {
        desc_f64_key(a.0)
            .cmp(&desc_f64_key(b.0))
            .then(a.1.cmp(&b.1))
            .then(a.2.cmp(&b.2))
    });
    &positions[..remaining]
}

impl RequestScheduler {
    pub(super) fn pending_ceiling(&self, request: &LiveRequest) -> usize {
        // Completion reconciles the scheduled cursor with the remaining submissions.
        let pending = (request.scheduled_consumed - request.consumed_tokens) as usize;
        debug_assert_eq!(pending, self.pending_token_ceiling(request.handle));
        pending
    }

    pub(super) fn pending_token_ceiling(&self, handle: RequestHandle) -> usize {
        self.submissions.values().map(|submission| submission.lanes.iter()
            .filter(|lane| lane.request == handle)
            .map(|lane| submission.lane_advance_ceiling(lane)).sum::<usize>()).sum()
    }

    fn fill_gpu_speculative_curve(
        &self,
        request: &LiveRequest,
        optimistic: bool,
        out: &mut [f64],
    ) {
        let existing = self.forecasts.requests[request.handle.slot as usize]
            .as_ref()
            .filter(|forecast| forecast.request == request.handle);
        let global = &self.forecasts.calibration;
        let mut cumulative_factor = 1.0f64;
        let mut bound = 1.0f64;
        if let Some(forecast) = existing {
            let mut last_prior_obs: Option<f64> = None;
            for (depth, (estimate, dst)) in forecast.prefixes.iter().zip(out.iter_mut()).enumerate() {
                let local = forecast
                    .calibration
                    .get(depth)
                    .and_then(|entry| entry.local_factor());
                let global_obs = global
                    .get(depth)
                    .filter(|entry| entry.observed)
                    .map(|entry| entry.factor());
                let factor = local
                    .or(global_obs)
                    .or(last_prior_obs)
                    .unwrap_or_else(|| global.get(depth).map_or(1.0, |entry| entry.factor()));
                if let Some(obs) = local.or(global_obs) {
                    last_prior_obs = Some(obs);
                }
                cumulative_factor *= factor;
                let calibrated = estimate.mean() * cumulative_factor;
                let value = if optimistic {
                    let info = estimate
                        .weight_at(request.generated_tokens)
                        .min(forecast.calibration_information(depth, request.generated_tokens));
                    calibrated + (20.0f64.ln() / (2.0 * info.max(1e-9))).sqrt()
                } else {
                    calibrated
                };
                bound = bound.min(value.clamp(0.0, 1.0));
                *dst = bound;
            }
        } else {
            // Exact equivalent of Forecast::new(handle, &population, generated) without heap
            // allocation: every local calibration slot has weight == 0 (local_factor() == None)
            // and information_at(generated) == REQUEST_CALIBRATION_PRIOR_WEIGHT == 2.0 == PrefixEstimate::weight_at(generated).
            let opt_bonus = if optimistic {
                let info = 2.0f64.min(REQUEST_CALIBRATION_PRIOR_WEIGHT);
                (20.0f64.ln() / (2.0 * info.max(1e-9))).sqrt()
            } else {
                0.0
            };
            let mut last_global_obs: Option<f64> = None;
            for (depth, (&prior, dst)) in self.forecasts.population.iter().zip(out.iter_mut()).enumerate() {
                let global_obs = global
                    .get(depth)
                    .filter(|entry| entry.observed)
                    .map(|entry| entry.factor());
                let factor = global_obs
                    .or(last_global_obs)
                    .unwrap_or_else(|| global.get(depth).map_or(1.0, |entry| entry.factor()));
                if let Some(obs) = global_obs {
                    last_global_obs = Some(obs);
                }
                cumulative_factor *= factor;
                let calibrated = f64::from(prior) * cumulative_factor;
                let value = if optimistic { calibrated + opt_bonus } else { calibrated };
                bound = bound.min(value.clamp(0.0, 1.0));
                *dst = bound;
            }
        }
    }

    pub(super) fn speculative_curve_stack(&self, request: &LiveRequest, optimistic: bool) -> StackCurve {
        if self.gpu_confidence() {
            let depths = self.forecasts.requests[request.handle.slot as usize]
                .as_ref()
                .filter(|forecast| forecast.request == request.handle)
                .map_or(self.forecasts.population.len(), |forecast| forecast.prefixes.len());
            if depths <= INLINE_SURPLUS_DEPTHS {
                let mut data = [0.0f64; INLINE_SURPLUS_DEPTHS];
                self.fill_gpu_speculative_curve(request, optimistic, &mut data[..depths]);
                StackCurve::Inline { len: depths, data }
            } else {
                let mut data = vec![0.0f64; depths];
                self.fill_gpu_speculative_curve(request, optimistic, &mut data);
                StackCurve::Heap(data)
            }
        } else {
            StackCurve::Heap(request.acceptance.curve(request.generated_tokens, optimistic))
        }
    }

    #[cfg(test)]
    pub(super) fn speculative_curve(&self, request: &LiveRequest, optimistic: bool) -> Vec<f64> {
        self.speculative_curve_stack(request, optimistic).into_vec()
    }

    /// Whether the model reports per-depth confidence on the GPU rather than leaving it to host estimates.
    pub(super) fn gpu_confidence(&self) -> bool {
        self.capabilities.speculative_allocations.iter().any(|shape| shape.4 == crate::execution::PrefixAllocation::Gpu)
    }

    pub(super) fn gpu_prefix_allocation(&self, batch: usize, drafts: usize, width: usize, packed: usize) -> bool {
        self.capabilities.speculative_allocations.iter().any(|&(b, d, w, p, allocation)|
            (b, d, w, p) == (batch, drafts, width, packed) && allocation == crate::execution::PrefixAllocation::Gpu)
    }

    fn round_ceilings(
        &self,
        mask: LaneMask,
        batch: usize,
        drafts: usize,
        width: usize,
        packed: usize,
    ) -> Vec<usize> {
        let grammar_width = self.packed_grammar_width_for_shape(batch, drafts, width, packed);
        let max_tokens = width.min(drafts.saturating_add(1));
        let mut ceilings = vec![0; self.slots.len()];
        for slot in bits(mask) {
            ceilings[slot] = self.speculative_tokens_with_grammar(
                self.slots[slot].request.as_ref().unwrap(),
                max_tokens,
                grammar_width,
            );
        }
        ceilings
    }

    pub(super) fn round_lengths(&self, mask: LaneMask, batch: usize, drafts: usize, width: usize, packed: usize) -> Vec<usize> {
        self.round_lengths_optimistic(mask, batch, drafts, width, packed, false)
    }

    pub(super) fn round_lengths_optimistic(&self, mask: LaneMask, batch: usize, drafts: usize, width: usize, packed: usize, optimistic: bool) -> Vec<usize> {
        let ceilings = self.round_ceilings(mask, batch, drafts, width, packed);
        if self.gpu_prefix_allocation(batch, drafts, width, packed)
            || self.speculative_fixed_width.is_some()
            || ceilings.iter().sum::<usize>() <= packed
        {
            return ceilings;
        }
        self.round_lengths_host_weighted(mask, packed, ceilings, optimistic)
    }

    pub(super) fn estimated_round_lengths(&self, mask: LaneMask, batch: usize, drafts: usize, width: usize, packed: usize, optimistic: bool) -> Vec<usize> {
        let gpu = self.gpu_prefix_allocation(batch, drafts, width, packed);
        let ceilings = self.round_ceilings(mask, batch, drafts, width, packed);
        if (!gpu && self.speculative_fixed_width.is_some()) || ceilings.iter().sum::<usize>() <= packed {
            return ceilings;
        }
        if gpu {
            self.prefix_lengths_from_ceilings(mask, packed, ceilings, true, &[], optimistic)
        } else {
            self.round_lengths_host_weighted(mask, packed, ceilings, optimistic)
        }
    }

    /// Host-allocated prefix lengths using exact per-mask `output_token` weights without
    /// evaluating full `lane_values` (prefill checkpoints, coalescing, and delivery references).
    fn round_lengths_host_weighted(
        &self,
        mask: LaneMask,
        packed: usize,
        ceilings: Vec<usize>,
        optimistic: bool,
    ) -> Vec<usize> {
        let lanes = self.slots.len();
        let mut lengths = vec![0; lanes];
        for slot in bits(mask) {
            lengths[slot] = 1;
        }
        let remaining = packed.saturating_sub(mask.count_ones() as usize);
        if remaining == 0 {
            return lengths;
        }
        let mut active_count: Option<usize> = None;
        let mut mask_logs = Vec::with_capacity(mask.count_ones() as usize);
        let mut scale = 0.0f64
            .max(self.policy.output_token_value.ln())
            .max(self.policy.decode_age_price.ln())
            .max(self.policy.terminal_value.ln())
            .max(self.policy.terminal_age_price.ln());
        for slot in bits(mask) {
            let r = self.slots[slot].request.as_ref().unwrap();
            let token_log = if self.request_kind(r).is_some() && !policy::terminal_cleanup(r) {
                let (tokens, _) = self.service_rates(r);
                if let Some(rate) = tokens {
                    let service = self.projected_service(r);
                    let mut price = service.tokens.unwrap_or_else(|| {
                        let count = *active_count.get_or_insert_with(|| {
                            self.slots
                                .iter()
                                .filter_map(|s| s.request.as_ref())
                                .filter(|r| self.request_kind(r).is_some())
                                .count()
                                .max(1)
                        });
                        super::utility::ServicePrice::initial(rate / count as f64)
                    });
                    if let Some(previous) = service.prefill_rate {
                        if r.consumed_tokens < r.prompt_tokens as u64 {
                            price.rebase(previous, rate);
                        } else {
                            price.rebase_upward(previous, rate);
                        }
                    }
                    price.log_price(self.policy.token_fairness)
                } else {
                    f64::NEG_INFINITY
                }
            } else {
                f64::NEG_INFINITY
            };
            scale = scale.max(token_log);
            mask_logs.push((slot, token_log));
        }
        let unit = (-scale).exp();
        let alpha = self.policy.adaptive_verification_alpha;
        let max_depths = self.capabilities.completion_token_capacity.saturating_sub(1);
        let mut positions = Vec::with_capacity(mask_logs.len().saturating_mul(max_depths));
        for (slot, token_log) in mask_logs {
            let limit = ceilings[slot].saturating_sub(1);
            if limit == 0 {
                continue;
            }
            let output_token = self.policy.output_token_value * unit + (token_log - scale).exp();
            let request = self.slots[slot].request.as_ref().unwrap();
            let curve = request.acceptance.curve(request.generated_tokens, optimistic);
            for (depth, &probability) in curve.iter().take(limit).enumerate() {
                let powered = if alpha == 1.0 {
                    probability
                } else {
                    probability.powf(alpha)
                };
                positions.push((powered * output_token, depth, slot));
            }
        }
        for &(_, _, slot) in select_top_prefixes(&mut positions, remaining) {
            lengths[slot] += 1;
        }
        lengths
    }

    pub(super) fn prefix_lengths_with_values(&self, mask: LaneMask, batch: usize, drafts: usize, width: usize, packed: usize,
        preserve_gpu_ceilings: bool, values: &[LaneValue], optimistic: bool) -> Vec<usize> {
        let ceiling = self.round_ceilings(mask, batch, drafts, width, packed);
        let gpu = self.gpu_prefix_allocation(batch, drafts, width, packed);
        if (gpu && preserve_gpu_ceilings) || (!gpu && self.speculative_fixed_width.is_some())
            || ceiling.iter().sum::<usize>() <= packed { return ceiling; }
        self.prefix_lengths_from_ceilings(mask, packed, ceiling, gpu, values, optimistic)
    }

    fn prefix_lengths_from_ceilings(
        &self,
        mask: LaneMask,
        packed: usize,
        ceiling: Vec<usize>,
        gpu: bool,
        values: &[LaneValue],
        optimistic: bool,
    ) -> Vec<usize> {
        let lanes = self.slots.len();
        let mut lengths = vec![0; lanes];
        for slot in bits(mask) {
            lengths[slot] = 1;
        }
        let remaining = packed.saturating_sub(mask.count_ones() as usize);
        if remaining == 0 {
            return lengths;
        }
        let max_depths = self.capabilities.completion_token_capacity.saturating_sub(1);
        let mut positions = Vec::with_capacity((mask.count_ones() as usize).saturating_mul(max_depths));
        let alpha = self.policy.adaptive_verification_alpha;
        for slot in bits(mask) {
            let limit = ceiling[slot].saturating_sub(1);
            if limit == 0 {
                continue;
            }
            let request = self.slots[slot].request.as_ref().unwrap();
            if gpu {
                let curve = self.speculative_curve_stack(request, optimistic);
                for (depth, &probability) in curve.as_slice().iter().take(limit).enumerate() {
                    positions.push((probability, depth, slot));
                }
            } else {
                let output_token = values[slot].output_token;
                let curve = request.acceptance.curve(request.generated_tokens, optimistic);
                for (depth, &probability) in curve.iter().take(limit).enumerate() {
                    let powered = if alpha == 1.0 {
                        probability
                    } else {
                        probability.powf(alpha)
                    };
                    positions.push((powered * output_token, depth, slot));
                }
            }
        }
        for &(_, _, slot) in select_top_prefixes(&mut positions, remaining) {
            lengths[slot] += 1;
        }
        lengths
    }

    #[cfg(test)]
    pub(super) fn host_prefix_ranking(&self, available: &[usize], drafts: usize, width: usize,
        values: &[LaneValue], optimistic: bool) -> HostPrefixRanking {
        self.host_prefix_ranking_with_grammar(available, drafts, width, 0, values, optimistic)
    }

    #[cfg(test)]
    pub(super) fn host_prefix_ranking_with_grammar(
        &self,
        available: &[usize],
        drafts: usize,
        width: usize,
        grammar_width: usize,
        values: &[LaneValue],
        optimistic: bool,
    ) -> HostPrefixRanking {
        let mut scratch = Vec::new();
        self.host_prefix_ranking_inner(
            available,
            drafts,
            width,
            grammar_width,
            values,
            optimistic,
            None,
            &mut scratch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn host_prefix_ranking_inner(
        &self,
        available: &[usize],
        drafts: usize,
        width: usize,
        grammar_width: usize,
        values: &[LaneValue],
        optimistic: bool,
        mut curves: Option<&mut CurveCache>,
        sort_scratch: &mut Vec<(u64, u64)>,
    ) -> HostPrefixRanking {
        let lanes = self.slots.len();
        let stride = self.capabilities.completion_token_capacity.max(1);
        let depth_cap = drafts.min(width.saturating_sub(1));
        let max_tokens = width.min(drafts + 1);
        let alpha = self.policy.adaptive_verification_alpha;
        let reuse_curve_cache = curves.is_some() && !self.gpu_confidence();
        let mut expected_by_len = vec![1.0f64; lanes.saturating_mul(stride)];
        let mut rank_offsets = vec![0usize; lanes + 1];
        let mut scores: Vec<(u64, u64)> =
            Vec::with_capacity(available.len().saturating_mul(depth_cap));
        let mut max_slot_ranks = 0usize;
        for &slot in available {
            let request = self.slots[slot].request.as_ref().unwrap();
            let limit = self.speculative_tokens_with_grammar(request, max_tokens, grammar_width);
            let count = limit.saturating_sub(1);
            if count == 0 {
                continue;
            }
            rank_offsets[slot + 1] = count;
            max_slot_ranks = max_slot_ranks.max(count);
            let price = values[slot].output_token;
            let row_base = slot * stride;
            let mut sum = 0.0f64;
            if reuse_curve_cache {
                let cache = curves.as_deref_mut().unwrap();
                let powered = cache
                    .get_or_insert_with(slot, optimistic, || self.powered_curve(request, optimistic));
                for (position, &prob) in powered[..count].iter().enumerate() {
                    sum += prob;
                    expected_by_len[row_base + position + 1] = 1.0 + sum;
                    let payload = ((position as u64) << 32) | (slot as u64);
                    scores.push((desc_f64_key(prob * price), payload));
                }
            } else {
                let curve = request.acceptance.curve(request.generated_tokens, optimistic);
                if alpha == 1.0 {
                    for (position, &prob) in curve[..count].iter().enumerate() {
                        sum += prob;
                        expected_by_len[row_base + position + 1] = 1.0 + sum;
                        let payload = ((position as u64) << 32) | (slot as u64);
                        scores.push((desc_f64_key(prob * price), payload));
                    }
                } else {
                    for (position, &raw_prob) in curve[..count].iter().enumerate() {
                        let prob = raw_prob.powf(alpha);
                        sum += prob;
                        expected_by_len[row_base + position + 1] = 1.0 + sum;
                        let payload = ((position as u64) << 32) | (slot as u64);
                        scores.push((desc_f64_key(prob * price), payload));
                    }
                }
            }
        }
        sort_keyed_u64_u64(&mut scores, sort_scratch);
        for slot in 0..lanes {
            rank_offsets[slot + 1] += rank_offsets[slot];
        }
        let mut cursors = rank_offsets[..lanes].to_vec();
        let mut rank_entries = vec![0u32; scores.len()];
        let mut slots_by_rank = Vec::with_capacity(scores.len());
        for (rank, &(_, payload)) in scores.iter().enumerate() {
            let slot = (payload & 0xffff_ffff) as usize;
            let dst = cursors[slot];
            rank_entries[dst] = rank as u32;
            cursors[slot] = dst + 1;
            slots_by_rank.push(slot as u32);
        }
        HostPrefixRanking {
            stride,
            expected_by_len,
            rank_offsets,
            rank_entries,
            slots_by_rank,
            max_slot_ranks,
        }
    }

    pub(super) fn speculative_information(&self, request: &LiveRequest, depth: usize) -> f64 {
        self.forecasts.requests[request.handle.slot as usize].as_ref().filter(|forecast| forecast.request == request.handle)
            .map_or_else(|| request.acceptance.information(depth, request.generated_tokens),
                |forecast| {
                    let info = forecast.prefixes[depth].weight_at(request.generated_tokens);
                    if self.gpu_confidence() {
                        info.min(forecast.calibration_information(depth, request.generated_tokens))
                    } else {
                        info
                    }
                })
    }

    pub(super) fn expected_speculative_tokens(&self, request: &LiveRequest, width: usize) -> f64 {
        self.proposal_forecast_tokens(request, width, false)
    }

    pub(super) fn proposal_forecast_tokens(&self, request: &LiveRequest, width: usize, optimistic: bool) -> f64 {
        if width <= 1 {
            return f64::from(width != 0);
        }
        let curve = self.powered_curve_stack(request, optimistic);
        forecast_tokens(curve.as_slice(), width)
    }

    pub(super) fn powered_curve_stack(&self, request: &LiveRequest, optimistic: bool) -> StackCurve {
        let mut curve = self.speculative_curve_stack(request, optimistic);
        let alpha = self.policy.adaptive_verification_alpha;
        if alpha != 1.0 {
            for p in curve.as_mut_slice() {
                *p = p.powf(alpha);
            }
        }
        curve
    }

    /// Prefix survival raised to the adaptive verification exponent.
    pub(super) fn powered_curve(&self, request: &LiveRequest, optimistic: bool) -> Vec<f64> {
        #[cfg(test)]
        CURVE_EVALUATIONS.set(CURVE_EVALUATIONS.get() + 1);
        self.powered_curve_stack(request, optimistic).into_vec()
    }

    pub(super) fn speculative_duration(&self, request: &LiveRequest, batch: usize, width: usize) -> Option<u64> {
        if self.speculative_fixed_width.is_none() {
            // The full B x W graph is among the rounds this table minimizes over.
            return self.costs.packed_round_duration(batch, width);
        }
        self.costs
            .packed_round_shapes()
            .filter(|shape| {
                if shape.batch != batch || shape.width != width {
                    return false;
                }
                let length = self.speculative_tokens_for_shape(
                    request,
                    shape.batch,
                    shape.drafts,
                    shape.width,
                    shape.tokens,
                );
                shape.drafts + 1 >= length && shape.tokens >= length
            })
            .fold(None, |best, shape| cost::min_measured_duration(best, shape.nanos))
    }

    pub(super) fn observe_packed_forecasts(&mut self, step: &ScheduledStep,
        records: &[CompletionRecord], confidence: &[Vec<f32>],
        observed_realized: &[(usize, usize, f64)]) {
        // A model that does not report GPU confidence feeds the population from host estimates instead.
        let gpu_confidence = self.gpu_confidence();
        let cal_len = self.forecasts.calibration.len();
        let mut stack_round_cal = [(0.0f64, 0.0f64, 0.0f64, 0usize); INLINE_SURPLUS_DEPTHS];
        let mut heap_round_cal = Vec::new();
        let round_cal: &mut [(f64, f64, f64, usize)] = if !gpu_confidence {
            &mut []
        } else if cal_len <= INLINE_SURPLUS_DEPTHS {
            &mut stack_round_cal[..cal_len]
        } else {
            heap_round_cal.resize(cal_len, (0.0f64, 0.0f64, 0.0f64, 0usize));
            &mut heap_round_cal[..]
        };
        let mut stack_cal_factors = [0.0f64; INLINE_SURPLUS_DEPTHS];
        let mut stack_host_pred = [0.0f32; INLINE_SURPLUS_DEPTHS];
        let mut stack_actual_cal = [0.0f32; INLINE_SURPLUS_DEPTHS];
        let mut stack_step_conf = [0.0f32; INLINE_SURPLUS_DEPTHS];
        let mut heap_cal_factors = Vec::new();
        let mut heap_host_pred = Vec::new();
        let mut heap_actual_cal = Vec::new();
        let mut heap_step_conf = Vec::new();
        let mut cursor = 0usize;
        for (row, lane) in step.lanes.iter().enumerate() {
            while cursor < observed_realized.len() && observed_realized[cursor].0 < row {
                cursor += 1;
            }
            let row_start = cursor;
            while cursor < observed_realized.len() && observed_realized[cursor].0 == row {
                cursor += 1;
            }
            let row_realized = &observed_realized[row_start..cursor];
            let record = &records[lane.request.slot as usize];
            let Some(vector) = record.vector.as_ref() else { continue; };
            if !matches!(record.status, 1 | 2) || vector.emitted_count == 0
                || self.request(lane.request).is_err() { continue; }
            let generated = (record.generated_tokens - vector.emitted_count) as u32;
            let mut forecast = self.forecasts.requests[lane.request.slot as usize].take()
                .filter(|forecast| forecast.request == lane.request)
                .unwrap_or_else(|| Forecast::new(lane.request, &self.forecasts.population, generated));
            let depth_limit = lane.tokens.saturating_sub(1).min(step.draft_tokens);
            let record_surplus = gpu_confidence && depth_limit >= 1;
            let (cal_factors, host_pred, actual_cal, step_confidences): (
                &mut [f64],
                &mut [f32],
                &mut [f32],
                &mut [f32],
            ) = if depth_limit <= INLINE_SURPLUS_DEPTHS {
                (
                    &mut stack_cal_factors[..depth_limit],
                    &mut stack_host_pred[..depth_limit],
                    &mut stack_actual_cal[..depth_limit],
                    &mut stack_step_conf[..depth_limit],
                )
            } else {
                heap_cal_factors.resize(depth_limit, 0.0);
                heap_host_pred.resize(depth_limit, 0.0);
                heap_actual_cal.resize(depth_limit, 0.0);
                heap_step_conf.resize(depth_limit, 0.0);
                (
                    &mut heap_cal_factors[..depth_limit],
                    &mut heap_host_pred[..depth_limit],
                    &mut heap_actual_cal[..depth_limit],
                    &mut heap_step_conf[..depth_limit],
                )
            };
            if record_surplus {
                let mut cumulative_factor = 1.0f64;
                let mut bound = 1.0f64;
                let mut last_prior_obs: Option<f64> = None;
                let global = &self.forecasts.calibration;
                for depth in 0..depth_limit {
                    let local = forecast
                        .calibration
                        .get(depth)
                        .and_then(|entry| entry.local_factor());
                    let global_obs = global
                        .get(depth)
                        .filter(|entry| entry.observed)
                        .map(|entry| entry.factor());
                    let factor = local
                        .or(global_obs)
                        .or(last_prior_obs)
                        .unwrap_or_else(|| global.get(depth).map_or(1.0, |entry| entry.factor()));
                    if let Some(obs) = local.or(global_obs) {
                        last_prior_obs = Some(obs);
                    }
                    cumulative_factor *= factor;
                    cal_factors[depth] = cumulative_factor;
                    let calibrated = forecast.prefixes[depth].mean() * cumulative_factor;
                    bound = bound.min(calibrated.clamp(0.0, 1.0));
                    host_pred[depth] = bound as f32;
                }
            }
            let mut prefix = 1.0f32;
            let mut actual_bound = 1.0f64;
            for depth in 0..depth_limit {
                let step_c = confidence[row][depth];
                step_confidences[depth] = step_c;
                prefix *= step_c;
                if record_surplus {
                    let calibrated = f64::from(prefix) * cal_factors[depth];
                    actual_bound = actual_bound.min(calibrated.clamp(0.0, 1.0));
                    actual_cal[depth] = actual_bound as f32;
                }
                forecast.prefixes[depth].observe(f64::from(prefix), generated);
                if gpu_confidence { self.forecasts.observe_population(depth, prefix); }
            }
            if record_surplus {
                self.forecasts.observe_surplus_slice(actual_cal, host_pred);
            }
            if gpu_confidence {
                let mut prev_realized = 1.0f64;
                for &(_, depth, realized) in row_realized {
                    if let Some(&step_c) = step_confidences.get(depth) {
                        let sample_weight = prev_realized.clamp(0.0, 1.0);
                        if sample_weight > 1e-6 {
                            let cond_realized = (realized / sample_weight).clamp(0.0, 1.0);
                            let cond_pred = f64::from(step_c).clamp(0.0, 1.0);
                            forecast.observe_calibration(
                                depth, cond_realized, cond_pred, sample_weight, generated, &self.forecasts.calibration,
                            );
                            if let Some(acc) = round_cal.get_mut(depth) {
                                acc.0 += sample_weight * cond_realized;
                                acc.1 += sample_weight * cond_pred;
                                acc.2 += sample_weight;
                                acc.3 += 1;
                            }
                        }
                        prev_realized = realized;
                    }
                }
            }
            self.forecasts.requests[lane.request.slot as usize] = Some(forecast);
            self.forecasts.forecast_gen = self.forecasts.forecast_gen.wrapping_add(1);
        }
        // Update the global calibration prior once per completed round using the round's
        // survival-weighted conditional realized and predicted probabilities across contributing
        // lanes, so a single correlated large-batch dip cannot overwrite the prior in one step.
        if gpu_confidence {
            for (depth, &(sum_real, sum_pred, sum_w, count)) in round_cal.iter().enumerate() {
                if count > 0 && sum_w > 1e-6 {
                    let round_w = (sum_w / count as f64).clamp(0.0, 1.0);
                    self.forecasts.observe_calibration_weighted(
                        depth,
                        (sum_real / sum_w).clamp(0.0, 1.0),
                        (sum_pred / sum_w).clamp(0.0, 1.0),
                        round_w,
                    );
                }
            }
        }
    }
}

impl RequestScheduler {
    fn fixed_round_candidate(&self, shape: &cost::PackedRoundShape, prefixes: &[(usize, usize, f64)],
        values: &[LaneValue], age: f64) -> Option<Candidate> {
        let offers: Vec<_> = prefixes.iter().filter_map(|&(slot, length, expected)| {
            (length != 0 && length <= shape.tokens).then(||
                (slot, length, values[slot].decode(expected, shape.nanos as f64 / 1e6)))
        }).collect();
        let &(_, first_length, _) = offers.first()?;
        let scores: Vec<_> = offers.iter().map(|&(slot, _, value)| (slot, value)).collect();
        let unconstrained = best_cohort(&scores, shape.batch);
        let full_rows: usize = offers.iter().filter(|&&(slot, _, _)| unconstrained.contains(slot))
            .map(|offer| offer.1).sum();
        let mask = if full_rows <= shape.tokens {
            unconstrained
        } else if offers.iter().all(|&(_, length, _)| length == first_length) {
            best_cohort(&scores, shape.batch.min(shape.tokens / first_length))
        } else {
            let budget = shape.tokens.min(offers.iter().map(|offer| offer.1).sum());
            let mut lengths: Vec<_> = offers.iter().map(|offer| offer.1).collect();
            lengths.sort_unstable();
            let mut minimum_rows = vec![0];
            for length in lengths {
                minimum_rows.push(minimum_rows.last().unwrap() + length);
            }
            let maximum_lanes = minimum_rows.iter().take_while(|&&rows| rows <= budget).count() - 1;
            let count = shape.batch.min(maximum_lanes);
            // A row budget that already bounds cohort size needs no cardinality dimension.
            let cardinality = maximum_lanes > shape.batch;
            let stride = budget + 1;
            let layers = if cardinality { count + 1 } else { 1 };
            let mut states = vec![None; layers * stride];
            states[0] = Some((0.0, LaneMask::EMPTY));
            let maximum_length = offers.iter().map(|offer| offer.1).max().unwrap();
            for (index, &(slot, length, value)) in offers.iter().enumerate() {
                let first = usize::from(cardinality);
                let last = if cardinality { count.min(index + 1) } else { 0 };
                for lanes in (first..=last).rev() {
                    let previous = if cardinality { lanes - 1 } else { 0 };
                    let lower = length + if cardinality { minimum_rows[previous] } else { 0 };
                    let upper = budget.min(length + if cardinality { previous * maximum_length } else { budget });
                    for rows in (lower..=upper).rev() {
                        let Some((before, mask)) = states[previous * stride + rows - length] else { continue; };
                        let candidate = (before + value, mask.with(slot));
                        let destination = &mut states[lanes * stride + rows];
                        if destination.is_none_or(|old: (f64, LaneMask)| candidate.0 > old.0
                            || candidate.0 == old.0 && (candidate.1.count_ones() > old.1.count_ones()
                                || candidate.1.count_ones() == old.1.count_ones() && candidate.1 < old.1)) {
                            *destination = Some(candidate);
                        }
                    }
                }
            }
            states.into_iter().flatten().max_by(|a, b| a.0.total_cmp(&b.0)
                .then(a.1.count_ones().cmp(&b.1.count_ones())).then(b.1.cmp(&a.1)))?.1
        };
        if mask.is_empty() { return None; }
        let value = offers.iter().filter(|&&(slot, _, _)| mask.contains(slot))
            .map(|offer| offer.2).sum();
        let mut host_lengths = vec![0; self.slots.len()];
        for &(slot, length, _) in &offers {
            if mask.contains(slot) { host_lengths[slot] = length; }
        }
        Some(Candidate { host_lengths: Some(host_lengths), draft_tokens: shape.drafts, kind: GraphKind::Speculative,
            mask, batch: shape.batch, capacity: shape.width, packed_token_capacity: shape.tokens,
            prefill_capacity: 0, prefill_slot: None, work: 0, duration_ns: shape.nanos,
            rate: ValueRate::new(shape.nanos, value, age), feedback: false, cold_seed_prefill: false })
    }

    #[cfg(test)]
    pub(super) fn packed_round_candidates(&self, output: &mut Vec<Candidate>,
        values: &[LaneValue], age: f64, optimistic: bool) {
        let mut curves = CurveCache::with_slots(optimistic, self.slots.len());
        self.packed_round_candidates_with_curves(output, values, age, optimistic, &mut curves);
    }

    /// Price packed speculative rounds while reusing per-lane powered curves for the same `optimistic` mode.
    pub(super) fn packed_round_candidates_with_curves(&self, output: &mut Vec<Candidate>,
        values: &[LaneValue], age: f64, optimistic: bool, curves: &mut CurveCache) {
        let available: Vec<_> = self.slots.iter().enumerate().filter_map(|(slot, entry)| {
            let request = entry.request.as_ref()?;
            (request.phase == RequestPhase::Decode && self.eligible(request)).then_some(slot)
        }).collect();
        if available.is_empty() {
            return;
        }
        struct PackedForecast {
            gain_price: Vec<(f64, f64)>,
            rank_offsets: Vec<usize>,
            rank_entries: Vec<u32>,
            slot_full_gains: Vec<f64>,
            limits: Vec<usize>,
            max_slot_ranks: usize,
            uniform_limit_pow2: bool,
            surplus: Option<std::sync::Arc<SurplusTable>>,
        }
        impl PackedForecast {
            #[inline]
            fn slot_ranks(&self, slot: usize) -> &[u32] {
                &self.rank_entries[self.rank_offsets[slot]..self.rank_offsets[slot + 1]]
            }
        }
        let lane_slots = self.slots.len();
        let gpu_confidence = self.gpu_confidence();
        let mut gpu_alloc_shapes: Vec<(usize, usize, usize, usize)> = self
            .capabilities
            .speculative_allocations
            .iter()
            .filter_map(|&(b, d, w, p, alloc)| {
                (alloc == crate::execution::PrefixAllocation::Gpu).then_some((b, d, w, p))
            })
            .collect();
        gpu_alloc_shapes.sort_unstable();
        gpu_alloc_shapes.dedup();
        let mut forecasts: Vec<((usize, usize, usize), PackedForecast)> = Vec::new();
        let mut fixed_prefixes: Vec<((usize, usize, usize), Vec<(usize, usize, f64)>)> = Vec::new();
        let mut host_rankings: Vec<((usize, usize, usize), HostPrefixRanking)> = Vec::new();
        let mut order_scratch: Vec<(u64, usize)> = Vec::with_capacity(available.len());
        let mut hint_0 = available.clone();
        let mut hint_1 = available.clone();
        let mut hint_2 = available.clone();
        let mut order_0: Vec<usize> = Vec::with_capacity(available.len());
        let mut order_1: Vec<usize> = Vec::with_capacity(available.len());
        let mut order_2: Vec<usize> = Vec::with_capacity(available.len());
        let mut frontier = std::collections::BinaryHeap::new();
        let mut bitset_frontier = BitsetFrontier::new();
        let mut sort_scratch: Vec<(u64, u64)> = Vec::new();
        let mut base = vec![0.0f64; lane_slots];
        let mut full = vec![0.0f64; lane_slots];
        let mut last_base_nanos: Option<u64> = None;
        let mut host_lengths_buf: Option<Vec<usize>> = None;
        let mut best_host_lengths_buf: Option<Vec<usize>> = None;
        let mut lane_terms_buf: Option<Vec<f64>> = None;
        let mut lane_term_lens_buf: Option<Vec<usize>> = None;
        let mut dirty_slots_buf: Vec<usize> = Vec::new();
        let mut evicted_log: Vec<u32> = Vec::new();
        let mut evicted_mark: Vec<u32> = Vec::new();
        let mut approx_bounds: Vec<(f64, f64)> = Vec::new();
        let mut prefix_max_ub: Vec<f64> = Vec::new();
        let alpha = self.policy.adaptive_verification_alpha;
        let alpha_clamped = alpha.min(1.0);
        let max_cohort_lanes = available.len().min(self.limits.request_slots);
        let mut cohort_scales = Vec::with_capacity(max_cohort_lanes + 1);
        cohort_scales.push(0.0);
        for lanes in 1..=max_cohort_lanes {
            cohort_scales.push((1.0 - 1.0 / lanes as f64) * alpha_clamped);
        }
        for shape in self.costs.packed_round_shapes() {
            if shape.batch > self.limits.request_slots
                || !self.speculative_widths_for(shape.batch).contains(&shape.width) { continue; }
            let grammar_width = self.packed_grammar_width_for_shape(
                shape.batch,
                shape.drafts,
                shape.width,
                shape.tokens,
            );
            let gpu_alloc = !gpu_alloc_shapes.is_empty()
                && gpu_alloc_shapes
                    .binary_search(&(shape.batch, shape.drafts, shape.width, shape.tokens))
                    .is_ok();
            let cache_key = (shape.drafts, shape.width, grammar_width);
            if self.speculative_fixed_width.is_some() && !gpu_alloc {
                let prefix_idx = if let Some(idx) = fixed_prefixes.iter().position(|(k, _)| *k == cache_key) {
                    idx
                } else {
                    let built = available.iter().map(|&slot| {
                        let request = self.slots[slot].request.as_ref().unwrap();
                        let length = self.speculative_tokens_with_grammar(request, shape.width.min(shape.drafts + 1), grammar_width);
                        let expected = f64::from(length != 0) + request.acceptance.curve(
                            request.generated_tokens, false)[..length.saturating_sub(1)]
                            .iter().map(|&probability| {
                                if alpha == 1.0 { probability } else { probability.powf(alpha) }
                            }).sum::<f64>();
                        (slot, length, expected)
                    }).collect::<Vec<_>>();
                    fixed_prefixes.push((cache_key, built));
                    fixed_prefixes.len() - 1
                };
                if let Some(candidate) = self.fixed_round_candidate(&shape, &fixed_prefixes[prefix_idx].1, values, age) {
                    output.push(candidate);
                }
                continue;
            }
            // Speculative positions ranked by marginal forecast tokens; shapes with equal
            // draft, width, and packed-grammar bounds share the ranking.
            let depth_cap = shape.drafts.min(shape.width.saturating_sub(1));
            let forecast_idx = if let Some(idx) = forecasts.iter().position(|(k, _)| *k == cache_key) {
                idx
            } else {
                let mut scores: Vec<(u64, u64)> =
                    Vec::with_capacity(available.len().saturating_mul(depth_cap));
                let mut limits = vec![0usize; lane_slots];
                let mut rank_offsets = vec![0usize; lane_slots + 1];
                let mut max_slot_ranks = 0usize;
                let mut first_limit: Option<usize> = None;
                let mut uniform_limits = true;
                let max_tokens = (shape.drafts + 1).min(shape.width);
                for &slot in &available {
                    let request = self.slots[slot].request.as_ref().unwrap();
                    let limit = self.speculative_tokens_with_grammar(request, max_tokens, grammar_width);
                    limits[slot] = limit;
                    match first_limit {
                        None => first_limit = Some(limit),
                        Some(prev) if prev != limit => uniform_limits = false,
                        Some(_) => {}
                    }
                    if limit <= 1 {
                        continue;
                    }
                    let count = limit - 1;
                    rank_offsets[slot + 1] = count;
                    max_slot_ranks = max_slot_ranks.max(count);
                    let curve = curves.get_or_insert_with(slot, optimistic, || self.powered_curve(request, optimistic));
                    let mut prefix_sum = 0.0;
                    let mut before = 1.0;
                    for (position, &p) in curve[..count].iter().enumerate() {
                        prefix_sum += p;
                        let total = 1.0 + prefix_sum;
                        let payload = ((position as u64) << 32) | (slot as u64);
                        scores.push((desc_f64_key(total - before), payload));
                        before = total;
                    }
                }
                sort_keyed_u64_u64(&mut scores, &mut sort_scratch);
                let mut gain_price = Vec::with_capacity(scores.len());
                for &(key, payload) in &scores {
                    let slot = (payload & 0xffff_ffff) as usize;
                    let score = f64_from_desc_key(key);
                    let price = values[slot].output_token;
                    gain_price.push((score * price, price));
                }
                for slot in 0..lane_slots {
                    rank_offsets[slot + 1] += rank_offsets[slot];
                }
                let mut cursors = rank_offsets[..lane_slots].to_vec();
                let mut rank_entries = vec![0u32; scores.len()];
                for (rank, &(_, payload)) in scores.iter().enumerate() {
                    let slot = (payload & 0xffff_ffff) as usize;
                    rank_entries[cursors[slot]] = rank as u32;
                    cursors[slot] += 1;
                }
                let mut slot_full_gains = vec![0.0f64; lane_slots];
                for &slot in &available {
                    let s = &rank_entries[rank_offsets[slot]..rank_offsets[slot + 1]];
                    slot_full_gains[slot] = s.iter().map(|&rank| gain_price[rank as usize].0).sum();
                }
                let surplus = if gpu_confidence {
                    self.forecasts.surplus_table_shared(depth_cap)
                } else {
                    None
                };
                let uniform_limit_pow2 =
                    uniform_limits && first_limit.is_some_and(|l| l.is_power_of_two());
                forecasts.push((
                    cache_key,
                    PackedForecast {
                        gain_price,
                        rank_offsets,
                        rank_entries,
                        slot_full_gains,
                        limits,
                        max_slot_ranks,
                        uniform_limit_pow2,
                        surplus,
                    },
                ));
                forecasts.len() - 1
            };
            let forecast = &forecasts[forecast_idx].1;
            let host_ranking_idx = if gpu_alloc {
                None
            } else if let Some(idx) = host_rankings.iter().position(|(k, _)| *k == cache_key) {
                Some(idx)
            } else {
                let built = self.host_prefix_ranking_inner(
                    &available,
                    shape.drafts,
                    shape.width,
                    grammar_width,
                    values,
                    optimistic,
                    Some(curves),
                    &mut sort_scratch,
                );
                host_rankings.push((cache_key, built));
                Some(host_rankings.len() - 1)
            };
            let host_ranking = host_ranking_idx.map(|idx| &host_rankings[idx].1);
            let nanos = shape.nanos;
            let duration_ms = nanos as f64 / 1e6;
            let full_fits_all = shape.tokens.saturating_sub(1) >= forecast.max_slot_ranks;
            if last_base_nanos != Some(nanos) {
                for &slot in &available {
                    base[slot] = values[slot].decode(1.0, duration_ms);
                }
                last_base_nanos = Some(nanos);
            }
            if full_fits_all {
                for &slot in &available {
                    full[slot] = base[slot] + forecast.slot_full_gains[slot];
                }
            } else {
                let take_n = shape.tokens - 1;
                for &slot in &available {
                    full[slot] = base[slot]
                        + forecast
                            .slot_ranks(slot)
                            .iter()
                            .take(take_n)
                            .map(|&rank| forecast.gain_price[rank as usize].0)
                            .sum::<f64>();
                }
            }
            let cohort = shape.batch.min(shape.tokens);
            let mut best: Option<(LaneMask, f64)> = None;
            let mut best_ones = 0u32;
            let mut has_best_host_lengths = false;
            order_0.clear();
            order_1.clear();
            // Alternate bounded orderings expose long useful prefixes, delivery
            // fairness, and short tails. Every cohort is priced by its causal
            // prefix allocation and the full measured physical B/D/W/P round.
            for ordering in 0..3 {
                if ordering == 1 && forecast.max_slot_ranks == 0 {
                    // When every lane has zero speculative ranks, `full[slot] == base[slot]`.
                    continue;
                }
                if ordering == 2 && forecast.uniform_limit_pow2 {
                    // Dividing every `full[slot]` by the same power-of-two limit is an exact
                    // exponent shift in IEEE-754 and preserves ordering 0 identically.
                    continue;
                }
                let active_order: &[usize] = match ordering {
                    0 => {
                        select_ordered_slots(
                            &mut hint_0,
                            cohort,
                            |slot| full[slot],
                            &mut order_scratch,
                            &mut order_0,
                        );
                        &order_0
                    }
                    1 => {
                        select_ordered_slots(
                            &mut hint_1,
                            cohort,
                            |slot| base[slot],
                            &mut order_scratch,
                            &mut order_1,
                        );
                        if order_1 == order_0 {
                            continue;
                        }
                        &order_1
                    }
                    _ => {
                        let limits = forecast.limits.as_slice();
                        select_ordered_slots(
                            &mut hint_2,
                            cohort,
                            |slot| full[slot] / limits[slot] as f64,
                            &mut order_scratch,
                            &mut order_2,
                        );
                        if order_2 == order_0 || (!order_1.is_empty() && order_2 == order_1) {
                            continue;
                        }
                        &order_2
                    }
                };
                if let Some(ranking) = host_ranking {
                    let best_host_lengths =
                        best_host_lengths_buf.get_or_insert_with(|| vec![0; lane_slots]);
                    let lane_terms = lane_terms_buf.get_or_insert_with(|| vec![0.0; lane_slots]);
                    let max_possible_rows = active_order
                        .len()
                        .saturating_mul(1 + ranking.max_slot_ranks);
                    let host_unconstrained = max_possible_rows <= shape.tokens;
                    if host_unconstrained {
                        let mut all_nonneg = true;
                        for &slot in active_order {
                            let len = 1 + ranking.slot_ranks(slot).len();
                            let term = values[slot].decode(ranking.expected(slot, len), duration_ms);
                            lane_terms[slot] = term;
                            if !(term >= 0.0) {
                                all_nonneg = false;
                            }
                        }
                        if all_nonneg {
                            // Under IEEE-754 monotonic `+`, adding nonnegative lane terms
                            // without evictions achieves its maximum at the full cohort.
                            let mut ord_mask = LaneMask::EMPTY;
                            for &slot in active_order {
                                ord_mask.insert(slot);
                            }
                            let mut value = 0.0f64;
                            for s in bits(ord_mask) {
                                value += lane_terms[s];
                            }
                            let ord_len = active_order.len() as u32;
                            if best.is_none_or(|(old_mask, old_value)| {
                                value > old_value
                                    || (value == old_value
                                        && (ord_len, std::cmp::Reverse(ord_mask))
                                            > (best_ones, std::cmp::Reverse(old_mask)))
                            }) {
                                best = Some((ord_mask, value));
                                best_ones = ord_len;
                                best_host_lengths.fill(0);
                                for &slot in active_order {
                                    best_host_lengths[slot] = 1 + ranking.slot_ranks(slot).len();
                                }
                                has_best_host_lengths = true;
                            }
                        } else {
                            let mut mask = LaneMask::EMPTY;
                            let mut ord_best_len = 0usize;
                            let mut ord_best_value = f64::NEG_INFINITY;
                            approx_bounds.clear();
                            let mut approx_sum = 0.0f64;
                            let mut cum_abs = 0.0f64;
                            let mut all_finite = true;
                            for (count, &slot) in active_order.iter().enumerate() {
                                mask.insert(slot);
                                let term = lane_terms[slot];
                                if all_finite && term.is_finite() {
                                    approx_sum += term;
                                    cum_abs += term.abs();
                                    let margin = 4.0
                                        * ((2 * count + 3) as f64)
                                        * f64::EPSILON
                                        * cum_abs
                                        + 2.0 * f64::MIN_POSITIVE;
                                    if approx_sum.is_finite() && margin.is_finite() {
                                        approx_bounds.push((approx_sum, margin));
                                    } else {
                                        all_finite = false;
                                        approx_bounds.push((approx_sum, f64::INFINITY));
                                    }
                                } else {
                                    all_finite = false;
                                    approx_bounds.push((approx_sum, f64::INFINITY));
                                }
                            }
                            if !all_finite {
                                mask = LaneMask::EMPTY;
                                for (count, &slot) in active_order.iter().enumerate() {
                                    mask.insert(slot);
                                    let mut value = 0.0f64;
                                    for s in bits(mask) {
                                        value += lane_terms[s];
                                    }
                                    if ord_best_len == 0 || value >= ord_best_value {
                                        ord_best_value = value;
                                        ord_best_len = count + 1;
                                    }
                                }
                            } else if !active_order.is_empty() {
                                prefix_max_ub.clear();
                                let mut running_ub = f64::NEG_INFINITY;
                                let mut best_lb = f64::NEG_INFINITY;
                                for &(approx, margin) in &approx_bounds {
                                    running_ub = running_ub.max(approx + margin);
                                    prefix_max_ub.push(running_ub);
                                    best_lb = best_lb.max(approx - margin);
                                }
                                let mut cur = active_order.len();
                                for count in (0..active_order.len()).rev() {
                                    if ord_best_len > 0 && prefix_max_ub[count] < best_lb {
                                        break;
                                    }
                                    let (approx, margin) = approx_bounds[count];
                                    if approx + margin < best_lb {
                                        continue;
                                    }
                                    let target = count + 1;
                                    while cur > target {
                                        cur -= 1;
                                        mask = mask.without(active_order[cur]);
                                    }
                                    let mut value = 0.0f64;
                                    for s in bits(mask) {
                                        value += lane_terms[s];
                                    }
                                    if ord_best_len == 0 || value > ord_best_value {
                                        ord_best_value = value;
                                        ord_best_len = target;
                                        best_lb = best_lb.max(value);
                                    }
                                }
                            }
                            if ord_best_len > 0
                                && best.is_none_or(|(_, old_value)| ord_best_value >= old_value)
                            {
                                let mut ord_mask = LaneMask::EMPTY;
                                for &slot in &active_order[..ord_best_len] {
                                    ord_mask.insert(slot);
                                }
                                let ord_ones = ord_best_len as u32;
                                if best.is_none_or(|(old_mask, old_value)| {
                                    ord_best_value > old_value
                                        || (ord_best_value == old_value
                                            && (ord_ones, std::cmp::Reverse(ord_mask))
                                                > (best_ones, std::cmp::Reverse(old_mask)))
                                }) {
                                    best = Some((ord_mask, ord_best_value));
                                    best_ones = ord_ones;
                                    best_host_lengths.fill(0);
                                    for &slot in &active_order[..ord_best_len] {
                                        best_host_lengths[slot] = 1 + ranking.slot_ranks(slot).len();
                                    }
                                    has_best_host_lengths = true;
                                }
                            }
                        }
                    } else {
                        let host_lengths =
                            host_lengths_buf.get_or_insert_with(|| vec![0; lane_slots]);
                        host_lengths.fill(0);
                        let lane_term_lens =
                            lane_term_lens_buf.get_or_insert_with(|| vec![0; lane_slots]);
                        lane_term_lens.fill(0);
                        evicted_log.clear();
                        evicted_mark.clear();
                        approx_bounds.clear();
                        let mut mask = LaneMask::EMPTY;
                        let mut ord_best_len = 0usize;
                        let mut ord_best_value = f64::NEG_INFINITY;
                        let mut approx_sum = 0.0f64;
                        let mut cum_abs = 0.0f64;
                        let mut op_count = 0usize;
                        let mut all_finite = true;
                        if ranking.slots_by_rank.len() <= BITSET_FRONTIER_CAP {
                            bitset_frontier.reset(ranking.slots_by_rank.len());
                            for (count, &slot) in active_order.iter().enumerate() {
                                mask.insert(slot);
                                dirty_slots_buf.clear();
                                dirty_slots_buf.push(slot);
                                let slot_ranks = ranking.slot_ranks(slot);
                                host_lengths[slot] = 1 + slot_ranks.len();
                                for &rank in slot_ranks {
                                    bitset_frontier.push(rank as usize);
                                }
                                let draft_budget = shape.tokens - count - 1;
                                bitset_frontier.pop_excess(draft_budget, |evicted_rank| {
                                    let evicted_slot = ranking.slots_by_rank[evicted_rank] as usize;
                                    host_lengths[evicted_slot] -= 1;
                                    dirty_slots_buf.push(evicted_slot);
                                    evicted_log.push(evicted_slot as u32);
                                });
                                evicted_mark.push(evicted_log.len() as u32);
                                for &s in &dirty_slots_buf {
                                    let len = host_lengths[s];
                                    let prev_len = lane_term_lens[s];
                                    if prev_len != len {
                                        let old_term = if prev_len != 0 { lane_terms[s] } else { 0.0 };
                                        let new_term =
                                            values[s].decode(ranking.expected(s, len), duration_ms);
                                        lane_term_lens[s] = len;
                                        lane_terms[s] = new_term;
                                        if all_finite && new_term.is_finite() {
                                            if prev_len != 0 {
                                                approx_sum = (approx_sum - old_term) + new_term;
                                                cum_abs += old_term.abs() + new_term.abs();
                                                op_count += 2;
                                            } else {
                                                approx_sum += new_term;
                                                cum_abs += new_term.abs();
                                                op_count += 1;
                                            }
                                        } else {
                                            all_finite = false;
                                        }
                                    }
                                }
                                let margin = if all_finite {
                                    let m = 4.0
                                        * ((op_count + count + 2) as f64)
                                        * f64::EPSILON
                                        * cum_abs
                                        + 2.0 * f64::MIN_POSITIVE;
                                    if approx_sum.is_finite() && m.is_finite() {
                                        m
                                    } else {
                                        all_finite = false;
                                        f64::INFINITY
                                    }
                                } else {
                                    f64::INFINITY
                                };
                                approx_bounds.push((approx_sum, margin));
                            }
                        } else {
                            frontier.clear();
                            for (count, &slot) in active_order.iter().enumerate() {
                                mask.insert(slot);
                                dirty_slots_buf.clear();
                                dirty_slots_buf.push(slot);
                                let slot_ranks = ranking.slot_ranks(slot);
                                host_lengths[slot] = 1 + slot_ranks.len();
                                for &rank in slot_ranks {
                                    frontier.push(rank as usize);
                                }
                                let draft_budget = shape.tokens - count - 1;
                                while frontier.len() > draft_budget {
                                    let evicted_slot =
                                        ranking.slots_by_rank[frontier.pop().unwrap()] as usize;
                                    host_lengths[evicted_slot] -= 1;
                                    dirty_slots_buf.push(evicted_slot);
                                    evicted_log.push(evicted_slot as u32);
                                }
                                evicted_mark.push(evicted_log.len() as u32);
                                for &s in &dirty_slots_buf {
                                    let len = host_lengths[s];
                                    let prev_len = lane_term_lens[s];
                                    if prev_len != len {
                                        let old_term = if prev_len != 0 { lane_terms[s] } else { 0.0 };
                                        let new_term =
                                            values[s].decode(ranking.expected(s, len), duration_ms);
                                        lane_term_lens[s] = len;
                                        lane_terms[s] = new_term;
                                        if all_finite && new_term.is_finite() {
                                            if prev_len != 0 {
                                                approx_sum = (approx_sum - old_term) + new_term;
                                                cum_abs += old_term.abs() + new_term.abs();
                                                op_count += 2;
                                            } else {
                                                approx_sum += new_term;
                                                cum_abs += new_term.abs();
                                                op_count += 1;
                                            }
                                        } else {
                                            all_finite = false;
                                        }
                                    }
                                }
                                let margin = if all_finite {
                                    let m = 4.0
                                        * ((op_count + count + 2) as f64)
                                        * f64::EPSILON
                                        * cum_abs
                                        + 2.0 * f64::MIN_POSITIVE;
                                    if approx_sum.is_finite() && m.is_finite() {
                                        m
                                    } else {
                                        all_finite = false;
                                        f64::INFINITY
                                    }
                                } else {
                                    f64::INFINITY
                                };
                                approx_bounds.push((approx_sum, margin));
                            }
                        }
                        if !all_finite {
                            // Non-finite term fallback: replay exact forward scan to preserve NaN/Inf tie behavior.
                            host_lengths.fill(0);
                            lane_term_lens.fill(0);
                            mask = LaneMask::EMPTY;
                            let mut prev_mark = 0usize;
                            for (count, &slot) in active_order.iter().enumerate() {
                                mask.insert(slot);
                                host_lengths[slot] = 1 + ranking.slot_ranks(slot).len();
                                let cur_mark = evicted_mark[count] as usize;
                                for &evicted_slot in &evicted_log[prev_mark..cur_mark] {
                                    host_lengths[evicted_slot as usize] -= 1;
                                }
                                prev_mark = cur_mark;
                                let mut value = 0.0f64;
                                for s in bits(mask) {
                                    let len = host_lengths[s];
                                    if lane_term_lens[s] != len {
                                        lane_term_lens[s] = len;
                                        lane_terms[s] =
                                            values[s].decode(ranking.expected(s, len), duration_ms);
                                    }
                                    value += lane_terms[s];
                                }
                                if ord_best_len == 0 || value >= ord_best_value {
                                    ord_best_value = value;
                                    ord_best_len = count + 1;
                                }
                            }
                        } else if !active_order.is_empty() {
                            // Guaranteed 0-ULP bit-exact evaluation: only prefixes whose upper
                            // bound `approx + margin` can reach the guaranteed lower bound
                            // `best_lb` are summed via exact ascending-slot `bits(mask)` left-fold.
                            // Walking backward with strict `>` preserves the forward largest-count tie-break.
                            prefix_max_ub.clear();
                            let mut running_ub = f64::NEG_INFINITY;
                            let mut best_lb = f64::NEG_INFINITY;
                            for &(approx, margin) in &approx_bounds {
                                running_ub = running_ub.max(approx + margin);
                                prefix_max_ub.push(running_ub);
                                best_lb = best_lb.max(approx - margin);
                            }
                            let mut cur = active_order.len();
                            for count in (0..active_order.len()).rev() {
                                if ord_best_len > 0 && prefix_max_ub[count] < best_lb {
                                    break;
                                }
                                let (approx, margin) = approx_bounds[count];
                                if approx + margin < best_lb {
                                    continue;
                                }
                                let target = count + 1;
                                while cur > target {
                                    cur -= 1;
                                    let prev_mark = evicted_mark[cur - 1] as usize;
                                    let cur_mark = evicted_mark[cur] as usize;
                                    for &evicted_slot in &evicted_log[prev_mark..cur_mark] {
                                        let es = evicted_slot as usize;
                                        host_lengths[es] += 1;
                                        lane_term_lens[es] = 0;
                                    }
                                    let removed = active_order[cur];
                                    mask = mask.without(removed);
                                    host_lengths[removed] = 0;
                                    lane_term_lens[removed] = 0;
                                }
                                let mut value = 0.0f64;
                                for s in bits(mask) {
                                    let len = host_lengths[s];
                                    if lane_term_lens[s] != len {
                                        lane_term_lens[s] = len;
                                        lane_terms[s] =
                                            values[s].decode(ranking.expected(s, len), duration_ms);
                                    }
                                    value += lane_terms[s];
                                }
                                if ord_best_len == 0 || value > ord_best_value {
                                    ord_best_value = value;
                                    ord_best_len = target;
                                    best_lb = best_lb.max(value);
                                }
                            }
                        }
                        if ord_best_len > 0
                            && best.is_none_or(|(_, old_value)| ord_best_value >= old_value)
                        {
                            let mut ord_mask = LaneMask::EMPTY;
                            for &slot in &active_order[..ord_best_len] {
                                ord_mask.insert(slot);
                            }
                            let ord_ones = ord_best_len as u32;
                            if best.is_none_or(|(old_mask, old_value)| {
                                ord_best_value > old_value
                                    || (ord_best_value == old_value
                                        && (ord_ones, std::cmp::Reverse(ord_mask))
                                            > (best_ones, std::cmp::Reverse(old_mask)))
                            }) {
                                best = Some((ord_mask, ord_best_value));
                                best_ones = ord_ones;
                                best_host_lengths.fill(0);
                                for &slot in &active_order[..ord_best_len] {
                                    best_host_lengths[slot] = 1 + ranking.slot_ranks(slot).len();
                                }
                                let mark = evicted_mark[ord_best_len - 1] as usize;
                                for &evicted_slot in &evicted_log[..mark] {
                                    best_host_lengths[evicted_slot as usize] -= 1;
                                }
                                has_best_host_lengths = true;
                            }
                        }
                    }
                } else {
                    let max_possible_rows = active_order
                        .len()
                        .saturating_mul(1 + forecast.max_slot_ranks);
                    let unconstrained = max_possible_rows <= shape.tokens
                        || active_order
                            .iter()
                            .map(|&slot| 1 + forecast.slot_ranks(slot).len())
                            .sum::<usize>()
                            <= shape.tokens;
                    let (mut pending_value, mut draft_value, mut draft_cap, mut total_ceiling_drafts) =
                        (0., 0., 0., 0usize);
                    let mut ord_best_len = 0usize;
                    let mut ord_best_value = f64::NEG_INFINITY;
                    let gain_price = forecast.gain_price.as_slice();
                    if unconstrained {
                        // Every prefix position in the cohort fits within `shape.tokens`;
                        // neither frontier eviction nor surplus adjustment can trigger.
                        for (count, &slot) in active_order.iter().enumerate() {
                            pending_value += base[slot];
                            for &rank in forecast.slot_ranks(slot) {
                                draft_value += gain_price[rank as usize].0;
                            }
                            let value = pending_value + draft_value;
                            if ord_best_len == 0 || value >= ord_best_value {
                                ord_best_value = value;
                                ord_best_len = count + 1;
                            }
                        }
                    } else if gain_price.len() <= BITSET_FRONTIER_CAP {
                        // Dense bitset max-priority queue preserves exact descending
                        // eviction order without heap sift-up/sift-down overhead.
                        bitset_frontier.reset(gain_price.len());
                        let surplus_valid = forecast.surplus.as_deref().filter(|t| t.valid);
                        for (count, &slot) in active_order.iter().enumerate() {
                            pending_value += base[slot];
                            let slot_ranks = forecast.slot_ranks(slot);
                            for &rank in slot_ranks {
                                let r = rank as usize;
                                bitset_frontier.push(r);
                                let (g, p) = gain_price[r];
                                draft_value += g;
                                draft_cap += p;
                            }
                            total_ceiling_drafts += slot_ranks.len();
                            let lanes = count + 1;
                            let draft_budget = shape.tokens - lanes;
                            bitset_frontier.pop_excess(draft_budget, |evicted| {
                                let (g, p) = gain_price[evicted];
                                draft_value -= g;
                                draft_cap -= p;
                            });
                            let effective_draft = if lanes >= 2 && draft_budget > 0 && draft_budget < total_ceiling_drafts {
                                let surplus = surplus_valid.map_or(1.0, |t| {
                                    t.factor_valid_scaled(lanes, draft_budget, cohort_scales[lanes])
                                });
                                (draft_value * surplus).min(draft_cap)
                            } else {
                                draft_value
                            };
                            let value = pending_value + effective_draft;
                            if ord_best_len == 0 || value >= ord_best_value {
                                ord_best_value = value;
                                ord_best_len = lanes;
                            }
                        }
                    } else {
                        frontier.clear();
                        let surplus_valid = forecast.surplus.as_deref().filter(|t| t.valid);
                        for (count, &slot) in active_order.iter().enumerate() {
                            pending_value += base[slot];
                            let slot_ranks = forecast.slot_ranks(slot);
                            for &rank in slot_ranks {
                                let r = rank as usize;
                                frontier.push(r);
                                let (g, p) = gain_price[r];
                                draft_value += g;
                                draft_cap += p;
                            }
                            total_ceiling_drafts += slot_ranks.len();
                            let lanes = count + 1;
                            let draft_budget = shape.tokens - lanes;
                            while frontier.len() > draft_budget {
                                let evicted = frontier.pop().unwrap();
                                let (g, p) = gain_price[evicted];
                                draft_value -= g;
                                draft_cap -= p;
                            }
                            let effective_draft = if lanes >= 2 && draft_budget > 0 && draft_budget < total_ceiling_drafts {
                                let surplus = surplus_valid.map_or(1.0, |t| {
                                    t.factor_valid_scaled(lanes, draft_budget, cohort_scales[lanes])
                                });
                                (draft_value * surplus).min(draft_cap)
                            } else {
                                draft_value
                            };
                            let value = pending_value + effective_draft;
                            if ord_best_len == 0 || value >= ord_best_value {
                                ord_best_value = value;
                                ord_best_len = lanes;
                            }
                        }
                    }
                    if ord_best_len > 0
                        && best.is_none_or(|(_, old_value)| ord_best_value >= old_value)
                    {
                        let mut ord_mask = LaneMask::EMPTY;
                        for &slot in &active_order[..ord_best_len] {
                            ord_mask.insert(slot);
                        }
                        let ord_ones = ord_best_len as u32;
                        if best.is_none_or(|(old_mask, old_value)| {
                            ord_best_value > old_value
                                || (ord_best_value == old_value
                                    && (ord_ones, std::cmp::Reverse(ord_mask))
                                        > (best_ones, std::cmp::Reverse(old_mask)))
                        }) {
                            best = Some((ord_mask, ord_best_value));
                            best_ones = ord_ones;
                        }
                    }
                }
            }
            if let Some((mask, value)) = best {
                let host_lengths = has_best_host_lengths
                    .then(|| best_host_lengths_buf.as_ref().unwrap().clone());
                output.push(Candidate { host_lengths, draft_tokens: shape.drafts, kind: GraphKind::Speculative,
                    mask, batch: shape.batch, capacity: shape.width, packed_token_capacity: shape.tokens,
                    prefill_capacity: 0, prefill_slot: None, work: 0, duration_ns: nanos,
                    rate: ValueRate::new(nanos, value, age), feedback: false, cold_seed_prefill: false,
                    });
            }
        }
    }
}

/// Expected tokens from a round of `width` positions with powered prefix survival.
pub(super) fn forecast_tokens(powered: &[f64], width: usize) -> f64 {
    f64::from(width != 0) + powered[..width.saturating_sub(1)].iter().sum::<f64>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::{PrefixAllocation, TokenVector};

    fn reference_build_table(
        deep: &[(Vec<f32>, Vec<f32>)],
        depth_one: &[(f32, f32)],
        depth: usize,
    ) -> Option<SurplusTable> {
        let build_from = |d: usize, samples: usize, mut a: Vec<f64>, mut f: Vec<f64>| {
            a.sort_unstable_by(|x, y| y.total_cmp(x));
            f.sort_unstable_by(|x, y| y.total_cmp(x));
            let mut prefix = Vec::with_capacity(a.len() + 1);
            prefix.push((0.0, 0.0));
            let (mut asum, mut fsum) = (0.0, 0.0);
            for (av, fv) in a.into_iter().zip(f) {
                asum += av;
                fsum += fv;
                prefix.push((asum, fsum));
            }
            SurplusTable::new(d, samples, prefix)
        };
        let build_d1 = || {
            let samples = depth_one.len();
            if samples < SURPLUS_MIN_SAMPLES {
                return None;
            }
            let a = depth_one.iter().map(|&(v, _)| f64::from(v).clamp(0.0, 1.0)).collect();
            let f = depth_one.iter().map(|&(_, v)| f64::from(v).clamp(0.0, 1.0)).collect();
            Some(build_from(1, samples, a, f))
        };
        if depth == 0 {
            return None;
        }
        if depth == 1 {
            return build_d1();
        }
        if deep.len() >= SURPLUS_MIN_SAMPLES {
            let mut counts = vec![0usize; depth];
            for (actual, _) in deep {
                let capped = actual.len().min(depth);
                if capped >= 2 {
                    counts[capped - 1] += 1;
                }
            }
            let mut samples = 0usize;
            let mut eff_depth = 0usize;
            for d in (2..=depth).rev() {
                samples += counts[d - 1];
                if samples >= SURPLUS_MIN_SAMPLES {
                    eff_depth = d;
                    break;
                }
            }
            if eff_depth >= 2 {
                let mut a = Vec::with_capacity(samples * eff_depth);
                let mut f = Vec::with_capacity(samples * eff_depth);
                for (actual, forecast) in deep {
                    if actual.len() < eff_depth {
                        continue;
                    }
                    for d in 0..eff_depth {
                        a.push(f64::from(actual[d]).clamp(0.0, 1.0));
                        f.push(f64::from(forecast[d]).clamp(0.0, 1.0));
                    }
                }
                return Some(build_from(eff_depth, samples, a, f));
            }
        }
        build_d1()
    }

    #[test]
    fn surplus_history_cache_and_ring_match_reference_inline_and_heap() {
        let mut history = SurplusHistory::new();
        let mut ref_deep: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
        let mut ref_deep_next = 0usize;
        let mut ref_d1: Vec<(f32, f32)> = Vec::new();
        let mut ref_d1_next = 0usize;

        for step in 0..320usize {
            // Mix depth-1, inline depth-4/7, and heap-overflow depth-20 entries across wraparound.
            let len = match step % 17 {
                0 => 1,
                1 => 20,
                2..=5 => 4,
                _ => 7,
            };
            let actual: Vec<f32> = (0..len)
                .map(|d| (0.95 - 0.04 * d as f32 - ((step * 13 + d * 7) % 19) as f32 * 0.015).clamp(0.0, 1.0))
                .collect();
            let forecast: Vec<f32> = (0..len)
                .map(|d| (0.85 - 0.05 * d as f32).clamp(0.0, 1.0))
                .collect();
            history.push_slice(&actual, &forecast);
            if ref_d1.len() < SURPLUS_HISTORY_CAPACITY {
                ref_d1.push((actual[0], forecast[0]));
            } else {
                ref_d1[ref_d1_next] = (actual[0], forecast[0]);
                ref_d1_next = (ref_d1_next + 1) % SURPLUS_HISTORY_CAPACITY;
            }
            if actual.len() >= 2 {
                if ref_deep.len() < SURPLUS_HISTORY_CAPACITY {
                    ref_deep.push((actual, forecast));
                } else {
                    ref_deep[ref_deep_next] = (actual, forecast);
                    ref_deep_next = (ref_deep_next + 1) % SURPLUS_HISTORY_CAPACITY;
                }
            }
            if step % 31 == 0 || step == 319 {
                for &query_depth in &[0, 1, 3, 4, 7, 20] {
                    let expected = reference_build_table(&ref_deep, &ref_d1, query_depth);
                    let got_first = history.table_shared(query_depth);
                    let got_cached = history.table_shared(query_depth);
                    assert_eq!(got_first.is_some(), expected.is_some());
                    assert_eq!(got_cached.is_some(), expected.is_some());
                    if let (Some(exp), Some(a), Some(b)) = (expected, got_first, got_cached) {
                        assert!(std::sync::Arc::ptr_eq(&a, &b), "second query must hit cached Arc");
                        assert_eq!(a.depth, exp.depth);
                        assert_eq!(a.samples, exp.samples);
                        assert_eq!(a.prefix, exp.prefix);
                    }
                }
            }
        }
    }

    /// Exact reference implementation of `packed_round_candidates_with_curves` using
    /// uncached `SurplusTable` rebuilds, `Vec<Vec<usize>>` ranks, per-ordering `BinaryHeap`,
    /// and unconditional 3-ordering evaluation (for bit-exact parity and A/B benchmarking).
    fn reference_packed_round_candidates(
        scheduler: &RequestScheduler,
        output: &mut Vec<Candidate>,
        values: &[LaneValue],
        age: f64,
        optimistic: bool,
        curves: &mut CurveCache,
    ) {
        let available: Vec<_> = scheduler
            .slots
            .iter()
            .enumerate()
            .filter_map(|(slot, entry)| {
                let request = entry.request.as_ref()?;
                (request.phase == RequestPhase::Decode && scheduler.eligible(request))
                    .then_some(slot)
            })
            .collect();
        let ref_deep: Vec<(Vec<f32>, Vec<f32>)> = scheduler
            .forecasts
            .surplus
            .deep
            .iter()
            .map(|e| {
                let (a, f) = e.slices();
                (a.to_vec(), f.to_vec())
            })
            .collect();
        struct ReferenceHostRanking {
            probabilities: Vec<Vec<f64>>,
            ranks: Vec<Vec<usize>>,
            slots: Vec<usize>,
        }
        impl ReferenceHostRanking {
            fn build(
                scheduler: &RequestScheduler,
                available: &[usize],
                drafts: usize,
                width: usize,
                grammar_width: usize,
                values: &[LaneValue],
                optimistic: bool,
            ) -> Self {
                let lanes = scheduler.slots.len();
                let mut probabilities = vec![Vec::new(); lanes];
                let mut scores = Vec::new();
                for &slot in available {
                    let request = scheduler.slots[slot].request.as_ref().unwrap();
                    let limit = scheduler.speculative_tokens_with_grammar(
                        request,
                        width.min(drafts + 1),
                        grammar_width,
                    );
                    let curve = request.acceptance.curve(request.generated_tokens, optimistic);
                    for (position, &probability) in
                        curve.iter().take(limit.saturating_sub(1)).enumerate()
                    {
                        let powered = if scheduler.policy.adaptive_verification_alpha == 1.0 {
                            probability
                        } else {
                            probability.powf(scheduler.policy.adaptive_verification_alpha)
                        };
                        probabilities[slot].push(powered);
                        scores.push((powered * values[slot].output_token, position, slot));
                    }
                }
                scores.sort_unstable_by(|a, b| {
                    b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2))
                });
                let mut ranks = vec![Vec::new(); lanes];
                let mut slots = Vec::with_capacity(scores.len());
                for (rank, &(_, _, slot)) in scores.iter().enumerate() {
                    ranks[slot].push(rank);
                    slots.push(slot);
                }
                Self { probabilities, ranks, slots }
            }
            fn extend_cohort(
                &self,
                slot: usize,
                lengths: &mut [usize],
                frontier: &mut std::collections::BinaryHeap<usize>,
                draft_budget: usize,
            ) {
                lengths[slot] = 1 + self.ranks[slot].len();
                for &rank in &self.ranks[slot] {
                    frontier.push(rank);
                }
                while frontier.len() > draft_budget {
                    lengths[self.slots[frontier.pop().unwrap()]] -= 1;
                }
            }
        }
        let mut forecasts = HashMap::new();
        let mut host_rankings = HashMap::new();
        let mut order = Vec::with_capacity(available.len());
        let mut frontier = std::collections::BinaryHeap::new();
        for shape in scheduler.costs.packed_round_shapes() {
            if shape.batch > scheduler.limits.request_slots
                || !scheduler.speculative_widths_for(shape.batch).contains(&shape.width)
            {
                continue;
            }
            let grammar_width = scheduler.packed_grammar_width_for_shape(
                shape.batch,
                shape.drafts,
                shape.width,
                shape.tokens,
            );
            let gpu_alloc = scheduler.gpu_prefix_allocation(
                shape.batch,
                shape.drafts,
                shape.width,
                shape.tokens,
            );
            let depth_cap = shape.drafts.min(shape.width.saturating_sub(1));
            let forecast = forecasts
                .entry((shape.drafts, shape.width, grammar_width))
                .or_insert_with(|| {
                    let mut scores = Vec::new();
                    for &slot in &available {
                        let request = scheduler.slots[slot].request.as_ref().unwrap();
                        let limit = scheduler.speculative_tokens_with_grammar(
                            request,
                            (shape.drafts + 1).min(shape.width),
                            grammar_width,
                        );
                        if limit <= 1 {
                            continue;
                        }
                        let curve = curves.get_or_insert_with(slot, optimistic, || {
                            scheduler.powered_curve(request, optimistic)
                        });
                        let mut before = 1.0;
                        for position in 0..limit.saturating_sub(1) {
                            let total = forecast_tokens(curve, position + 2);
                            scores.push((total - before, position, slot));
                            before = total;
                        }
                    }
                    scores.sort_unstable_by(|a, b| {
                        b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2))
                    });
                    let gains: Vec<_> = scores
                        .iter()
                        .map(|&(score, _, slot)| score * values[slot].output_token)
                        .collect();
                    let slot_prices: Vec<_> = scores
                        .iter()
                        .map(|&(_, _, slot)| values[slot].output_token)
                        .collect();
                    let mut ranks: Vec<Vec<usize>> = vec![Vec::new(); scheduler.slots.len()];
                    for (rank, &(_, _, slot)) in scores.iter().enumerate() {
                        ranks[slot].push(rank);
                    }
                    let surplus = if scheduler.gpu_confidence() {
                        reference_build_table(
                            &ref_deep,
                            &scheduler.forecasts.surplus.depth_one,
                            depth_cap,
                        )
                    } else {
                        None
                    };
                    (gains, slot_prices, ranks, surplus)
                });
            let (gains, slot_prices, ranks, surplus_table) =
                (&forecast.0, &forecast.1, &forecast.2, &forecast.3);
            let host_ranking = if gpu_alloc {
                None
            } else {
                Some(
                    host_rankings
                        .entry((shape.drafts, shape.width, grammar_width))
                        .or_insert_with(|| {
                            ReferenceHostRanking::build(
                                scheduler,
                                &available,
                                shape.drafts,
                                shape.width,
                                grammar_width,
                                values,
                                optimistic,
                            )
                        }),
                )
            };
            let nanos = shape.nanos;
            let lane_slots = scheduler.slots.len();
            let mut base = vec![0.0; lane_slots];
            let mut full = vec![0.0; lane_slots];
            let mut limits = vec![0; lane_slots];
            for &slot in &available {
                let request = scheduler.slots[slot].request.as_ref().unwrap();
                base[slot] = values[slot].decode(1.0, nanos as f64 / 1e6);
                full[slot] = base[slot]
                    + ranks[slot]
                        .iter()
                        .take(shape.tokens - 1)
                        .map(|&rank| gains[rank])
                        .sum::<f64>();
                limits[slot] = scheduler.speculative_tokens_with_grammar(
                    request,
                    (shape.drafts + 1).min(shape.width),
                    grammar_width,
                );
            }
            let mut best: Option<(LaneMask, f64, Option<Vec<usize>>)> = None;
            for ordering in 0..3 {
                order.clear();
                order.extend(available.iter().map(|&slot| {
                    (
                        slot,
                        match ordering {
                            0 => full[slot],
                            1 => base[slot],
                            _ => full[slot] / limits[slot] as f64,
                        },
                    )
                }));
                let rank =
                    |a: &(usize, f64), b: &(usize, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
                let cohort = shape.batch.min(shape.tokens);
                if (1..order.len()).contains(&cohort) {
                    order.select_nth_unstable_by(cohort - 1, rank);
                    order.truncate(cohort);
                }
                order.sort_unstable_by(rank);
                frontier.clear();
                let mut host_lengths = vec![0; lane_slots];
                let mut lane_terms = vec![(0, 0.0); lane_slots];
                let (
                    mut mask,
                    mut pending_value,
                    mut draft_value,
                    mut draft_cap,
                    mut total_ceiling_drafts,
                ) = (LaneMask::EMPTY, 0., 0., 0., 0usize);
                for (count, &(slot, _)) in
                    order.iter().take(shape.batch.min(shape.tokens)).enumerate()
                {
                    mask.insert(slot);
                    pending_value += base[slot];
                    let value = if let Some(ranking) = &host_ranking {
                        ranking.extend_cohort(
                            slot,
                            &mut host_lengths,
                            &mut frontier,
                            shape.tokens - count - 1,
                        );
                        bits(mask)
                            .map(|slot| {
                                if lane_terms[slot].0 != host_lengths[slot] {
                                    let expected = 1.0
                                        + ranking.probabilities[slot]
                                            [..host_lengths[slot] - 1]
                                            .iter()
                                            .sum::<f64>();
                                    lane_terms[slot] = (
                                        host_lengths[slot],
                                        values[slot].decode(expected, nanos as f64 / 1e6),
                                    );
                                }
                                lane_terms[slot].1
                            })
                            .sum()
                    } else {
                        for &rank in &ranks[slot] {
                            frontier.push(rank);
                            draft_value += gains[rank];
                            draft_cap += slot_prices[rank];
                        }
                        total_ceiling_drafts += ranks[slot].len();
                        let lanes = count + 1;
                        let draft_budget = shape.tokens - lanes;
                        while frontier.len() > draft_budget {
                            let evicted = frontier.pop().unwrap();
                            draft_value -= gains[evicted];
                            draft_cap -= slot_prices[evicted];
                        }
                        let effective_draft = if lanes >= 2
                            && draft_budget > 0
                            && draft_budget < total_ceiling_drafts
                        {
                            let surplus = surplus_table.as_ref().map_or(1.0, |t| {
                                t.factor(
                                    lanes,
                                    draft_budget,
                                    scheduler.policy.adaptive_verification_alpha,
                                )
                            });
                            (draft_value * surplus).min(draft_cap)
                        } else {
                            draft_value
                        };
                        pending_value + effective_draft
                    };
                    if best.as_ref().is_none_or(|(old_mask, old_value, _)| {
                        value > *old_value
                            || (value == *old_value
                                && (mask.count_ones(), std::cmp::Reverse(mask))
                                    > (old_mask.count_ones(), std::cmp::Reverse(*old_mask)))
                    }) {
                        best = Some((
                            mask,
                            value,
                            host_ranking.as_ref().map(|_| host_lengths.clone()),
                        ));
                    }
                }
            }
            if let Some((mask, value, host_lengths)) = best {
                output.push(Candidate {
                    host_lengths,
                    draft_tokens: shape.drafts,
                    kind: GraphKind::Speculative,
                    mask,
                    batch: shape.batch,
                    capacity: shape.width,
                    packed_token_capacity: shape.tokens,
                    prefill_capacity: 0,
                    prefill_slot: None,
                    work: 0,
                    duration_ns: nanos,
                    rate: ValueRate::new(nanos, value, age),
                    feedback: false,
                    cold_seed_prefill: false,
                });
            }
        }
    }

    #[test]
    fn bench_rounds_hot_path_at_128_lanes() {
        let mut scheduler = RequestScheduler::new(
            [7; 32],
            SchedulerLimits {
                max_active: 128,
                request_slots: 128,
                max_sequence_tokens: 8192,
                prefill_chunk_size: 4096,
                pages: 16384,
                snapshots: 256,
            },
            SchedulerCapabilities {
                completion_token_capacity: 8,
                vocabulary: 1024,
                page_tokens: 64,
                vision: crate::model::VisionCapabilities::disabled(),
                draft_pages_per_request: 0,
                completion_inputs: vec![],
                speculative_allocations: vec![],
                packed_prefill_query_limits: vec![],
                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();

        let mut graphs = super::super::tests::duration_graphs(128);
        let b64_spec: Vec<_> = graphs
            .iter()
            .filter(|g| g.kind == GraphKind::Speculative && g.batch_capacity == 64)
            .cloned()
            .collect();
        for graph in b64_spec {
            let mut g = graph;
            g.name = format!("{}-b128", g.name);
            g.batch_capacity = 128;
            g.packed_token_capacity = 128 * g.token_capacity;
            graphs.push(g);
        }
        let base_spec: Vec<_> = graphs
            .iter()
            .filter(|g| g.kind == GraphKind::Speculative && g.batch_capacity >= 16)
            .cloned()
            .collect();
        for graph in &base_spec {
            for rows in [1usize, 2, 4] {
                let packed = graph.batch_capacity * rows;
                if packed >= graph.packed_token_capacity || packed > 512 {
                    continue;
                }
                let mut g = graph.clone();
                g.name = format!("{}-p{packed}", g.name);
                g.packed_token_capacity = packed;
                graphs.push(g);
            }
        }
        for graph in &mut graphs {
            graph.estimated_duration_ns = if graph.kind == GraphKind::Speculative {
                50_000_000
                    + graph.batch_capacity as u64 * 500_000
                    + graph.packed_token_capacity as u64 * 120_000
            } else {
                20_000_000
            };
            if graph.kind == GraphKind::Speculative {
                graph.confidence_width = graph.draft_tokens;
                scheduler.capabilities.speculative_allocations.push((
                    graph.batch_capacity,
                    graph.draft_tokens,
                    graph.token_capacity,
                    graph.packed_token_capacity,
                    PrefixAllocation::Gpu,
                ));
            }
        }
        scheduler.measured_graph_durations(&graphs).unwrap();
        scheduler.enable_speculation(&[1, 2, 4, 8]).unwrap();

        let mut handles = Vec::with_capacity(128);
        for i in 0..128usize {
            let h = scheduler
                .admit(RequestSpec {
                    prompt: vec![(i as u32) + 1; 64],
                    message_boundaries: vec![],
                    conditioning: vec![],
                    max_new_tokens: 256,
                    grammar_constrained: false,
                    prompt_logprobs: false,
                    growable_output: false,
                    preserve_message_anchor: false,
                })
                .unwrap();
            let req = scheduler.slots[h.slot as usize].request.as_mut().unwrap();
            req.phase = RequestPhase::Decode;
            req.consumed_tokens = 64;
            req.scheduled_consumed = 64;
            req.generated_tokens = 16;
            handles.push(h);
        }

        let step = ScheduledStep {
            kind: GraphKind::Speculative,
            batch_capacity: 128,
            draft_tokens: 7,
            token_capacity: 8,
            packed_token_capacity: 512,
            mixed: None,
            requires_feedback: false,
            lanes: handles
                .iter()
                .map(|&request| ScheduledLane {
                    request,
                    start_position: 64,
                    tokens: 8,
                })
                .collect(),
        };
        let records: Vec<CompletionRecord> = (0..128)
            .map(|_| CompletionRecord {
                status: 1,
                generated_tokens: 20,
                vector: Some(TokenVector {
                    emitted_count: 4,
                    offered_drafts: 7,
                    verification_width: 8,
                    ..Default::default()
                }),
                ..Default::default()
            })
            .collect();
        let confidence: Vec<Vec<f32>> = (0..128)
            .map(|i| {
                (0..7)
                    .map(|d| (0.94 - 0.05 * d as f32 - ((i + d) % 7) as f32 * 0.03).clamp(0.1, 0.99))
                    .collect()
            })
            .collect();
        let mut observed_realized = Vec::with_capacity(128 * 4);
        for row in 0..128 {
            observed_realized.push((row, 0, 1.0));
            observed_realized.push((row, 1, 1.0));
            observed_realized.push((row, 2, 1.0));
            observed_realized.push((row, 3, 0.0));
        }

        // Fill the 256-entry ring first.
        for _ in 0..3 {
            scheduler.observe_packed_forecasts(&step, &records, &confidence, &observed_realized);
        }
        assert_eq!(scheduler.forecasts.surplus_deep_entries(), SURPLUS_HISTORY_CAPACITY);

        let (values, age, _) = scheduler.lane_values(0);
        let mut out = Vec::new();
        let mut ref_out = Vec::new();

        // Verify bit-exact parity across both passes (uniform limits AND mixed limits).
        for &optimistic in &[false, true] {
            out.clear();
            ref_out.clear();
            let mut c_new = CurveCache::with_slots(optimistic, scheduler.slots.len());
            let mut c_ref = CurveCache::with_slots(optimistic, scheduler.slots.len());
            scheduler.packed_round_candidates_with_curves(&mut out, &values, age, optimistic, &mut c_new);
            reference_packed_round_candidates(&scheduler, &mut ref_out, &values, age, optimistic, &mut c_ref);
            assert_eq!(out.len(), ref_out.len(), "candidate count mismatch (opt={optimistic})");
            for (i, (a, b)) in out.iter().zip(&ref_out).enumerate() {
                assert_eq!(a.mask, b.mask, "mask mismatch at candidate {i} (opt={optimistic})");
                assert_eq!(a.batch, b.batch);
                assert_eq!(a.capacity, b.capacity);
                assert_eq!(a.packed_token_capacity, b.packed_token_capacity);
                assert_eq!(a.host_lengths, b.host_lengths);
                assert_eq!(
                    a.rate.score.to_bits(),
                    b.rate.score.to_bits(),
                    "rate score mismatch at candidate {i} (opt={optimistic})"
                );
            }
        }

        // Measure new vs reference 2-pass planning and observe_packed_forecasts.
        let iters = 40;
        let t_obs = std::time::Instant::now();
        for _ in 0..iters {
            scheduler.observe_packed_forecasts(&step, &records, &confidence, &observed_realized);
        }
        let obs_us = t_obs.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t_plan = std::time::Instant::now();
        for _ in 0..iters {
            out.clear();
            let mut c0 = CurveCache::with_slots(false, scheduler.slots.len());
            scheduler.packed_round_candidates_with_curves(&mut out, &values, age, false, &mut c0);
            out.clear();
            let mut c1 = CurveCache::with_slots(true, scheduler.slots.len());
            scheduler.packed_round_candidates_with_curves(&mut out, &values, age, true, &mut c1);
        }
        let plan_us = t_plan.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t_ref_plan = std::time::Instant::now();
        for _ in 0..iters {
            ref_out.clear();
            let mut c0 = CurveCache::with_slots(false, scheduler.slots.len());
            reference_packed_round_candidates(&scheduler, &mut ref_out, &values, age, false, &mut c0);
            ref_out.clear();
            let mut c1 = CurveCache::with_slots(true, scheduler.slots.len());
            reference_packed_round_candidates(&scheduler, &mut ref_out, &values, age, true, &mut c1);
        }
        let ref_plan_us = t_ref_plan.elapsed().as_secs_f64() * 1e6 / iters as f64;

        // Also verify bit-exact parity under mixed non-uniform remaining output limits and alpha != 1.0.
        scheduler.policy.adaptive_verification_alpha = 0.75;
        for (idx, &h) in handles.iter().enumerate() {
            let req = scheduler.slots[h.slot as usize].request.as_mut().unwrap();
            req.max_new_tokens = req.generated_tokens + 1 + (idx % 9) as u32;
        }
        for &optimistic in &[false, true] {
            out.clear();
            ref_out.clear();
            let mut c_new = CurveCache::with_slots(optimistic, scheduler.slots.len());
            let mut c_ref = CurveCache::with_slots(optimistic, scheduler.slots.len());
            scheduler.packed_round_candidates_with_curves(&mut out, &values, age, optimistic, &mut c_new);
            reference_packed_round_candidates(&scheduler, &mut ref_out, &values, age, optimistic, &mut c_ref);
            assert_eq!(out.len(), ref_out.len());
            for (i, (a, b)) in out.iter().zip(&ref_out).enumerate() {
                assert_eq!(a.mask, b.mask, "mixed-limit mask mismatch at {i} (opt={optimistic})");
                assert_eq!(
                    a.rate.score.to_bits(),
                    b.rate.score.to_bits(),
                    "mixed-limit score mismatch at {i} (opt={optimistic})"
                );
            }
        }

        eprintln!(
            "BENCH_ROUNDS_128: candidates={} observe={obs_us:.1}us old_plan_2pass={ref_plan_us:.1}us new_plan_2pass={plan_us:.1}us speedup={:.2}x",
            out.len(),
            ref_plan_us / plan_us
        );
        assert!(out.len() >= 10, "expected >= 10 packed candidates, got {}", out.len());
    }

    #[test]
    fn bitset_frontier_matches_binary_heap_exactly() {
        let mut bitset = BitsetFrontier::new();
        let mut heap = std::collections::BinaryHeap::new();
        for universe in [1usize, 63, 64, 65, 256, 896, 1024, 1792, 3584, 4096] {
            bitset.reset(universe);
            heap.clear();
            // Insert every unique rank in deterministic pseudo-random permutation, popping periodically.
            let stride = 37usize.min(universe.max(1));
            let mut visited = vec![false; universe];
            let mut idx = 0usize;
            for step in 0..universe {
                while visited[idx] {
                    idx = (idx + 1) % universe;
                }
                visited[idx] = true;
                bitset.push(idx);
                heap.push(idx);
                assert_eq!(bitset.len(), heap.len());
                if step % 3 == 2 {
                    assert_eq!(bitset.pop_max(), heap.pop().unwrap());
                    assert_eq!(bitset.len(), heap.len());
                }
                idx = (idx + stride) % universe;
            }
            while let Some(expected) = heap.pop() {
                assert_eq!(bitset.pop_max(), expected);
            }
            assert_eq!(bitset.len(), 0);
        }
    }

    #[test]
    fn round_lengths_optimistic_host_matches_full_lane_values_exactly() {
        use crate::execution::{GraphDescriptor, GraphKind, PrefixAllocation, SamplingMode};
        let caps = SchedulerCapabilities {
            completion_token_capacity: 8,
            vocabulary: 1024,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            speculative_allocations: vec![(8, 7, 8, 20, PrefixAllocation::Host)],
            packed_prefill_query_limits: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        };
        let mut scheduler = RequestScheduler::new(
            [17; 32],
            SchedulerLimits {
                max_active: 16,
                request_slots: 16,
                max_sequence_tokens: 4096,
                prefill_chunk_size: 512,
                pages: 2048,
                snapshots: 64,
            },
            caps,
        )
        .unwrap();
        let make_g = |name: &str, kind, batch, drafts, width, packed| GraphDescriptor {
            name: name.into(),
            kind,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: drafts,
            handle: 1,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: packed,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let graphs = vec![
            make_g("init", GraphKind::Init, 1, 0, 1, 0),
            make_g("pref512", GraphKind::Prefill, 1, 0, 512, 0),
            make_g("spec_b8w8p20", GraphKind::Speculative, 8, 7, 8, 20),
            make_g("snap", GraphKind::Snapshot, 1, 0, 1, 0),
        ];
        scheduler.graph_durations(&graphs).unwrap();
        scheduler.enable_speculation(&[1, 8]).unwrap();
        scheduler.speculative_graphs(&[(8, 8)]).unwrap();
        scheduler.set_packed_grammar_shapes(&[(8, 7, 8, 20, 3)]).unwrap();
        scheduler.costs.set_measured(
            &ScheduledStep {
                draft_tokens: 7,
                kind: GraphKind::Speculative,
                batch_capacity: 8,
                token_capacity: 8,
                packed_token_capacity: 20,
                mixed: None,
                lanes: vec![],
                requires_feedback: false,
            },
            2_000_000,
        );
        scheduler.costs.set_measured(
            &ScheduledStep {
                draft_tokens: 0,
                kind: GraphKind::Prefill,
                batch_capacity: 1,
                token_capacity: 512,
                packed_token_capacity: 0,
                mixed: None,
                lanes: vec![],
                requires_feedback: false,
            },
            4_000_000,
        );
        // Mix waiting prefills (to exercise coalescing/checkpoint exclusion) and decoding lanes
        // with skewed acceptance, grammar constraints, and heterogeneous service prices.
        for _ in 0..4 {
            let h = scheduler.admit(super::super::tests::spec(512, 64)).unwrap();
            scheduler.request_mut(h).unwrap().phase = RequestPhase::Prefill;
        }
        let mut mask = LaneMask::EMPTY;
        for i in 0..8usize {
            let mut spec = super::super::tests::spec(64, 64);
            spec.grammar_constrained = i % 3 == 0;
            let h = scheduler.admit(spec).unwrap();
            let req = scheduler.request_mut(h).unwrap();
            req.phase = RequestPhase::Decode;
            req.consumed_tokens = 64;
            req.scheduled_consumed = 64;
            req.generated_tokens = 1 + i as u32;
            req.acceptance
                .observe(req.generated_tokens, 7, (i % 6) + 1, i % 2 == 0, None);
            req.accounting.service.tokens =
                Some(super::utility::ServicePrice::initial(0.05 * (1 + i) as f64));
            mask.insert(h.slot as usize);
        }

        for alpha in [1.0, 0.7] {
            scheduler.policy.adaptive_verification_alpha = alpha;
            let (values, _, _) = scheduler.lane_values(0);
            for optimistic in [false, true] {
                let fast = scheduler.round_lengths_optimistic(mask, 8, 7, 8, 20, optimistic);
                let ref_len =
                    scheduler.prefix_lengths_with_values(mask, 8, 7, 8, 20, true, &values, optimistic);
                assert_eq!(
                    fast, ref_len,
                    "round_lengths_optimistic mismatch (alpha={alpha}, opt={optimistic})"
                );
            }
        }
    }

    #[test]
    fn gpu_speculative_curve_stack_and_estimated_round_lengths_match_reference() {
        use crate::execution::{GraphDescriptor, GraphKind, PrefixAllocation, SamplingMode};
        let caps = SchedulerCapabilities {
            completion_token_capacity: 8,
            vocabulary: 1024,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            speculative_allocations: vec![(8, 7, 8, 20, PrefixAllocation::Gpu)],
            packed_prefill_query_limits: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        };
        let mut scheduler = RequestScheduler::new(
            [19; 32],
            SchedulerLimits {
                max_active: 16,
                request_slots: 16,
                max_sequence_tokens: 4096,
                prefill_chunk_size: 512,
                pages: 2048,
                snapshots: 64,
            },
            caps,
        )
        .unwrap();
        let graphs = vec![
            GraphDescriptor {
                name: "spec_b8w8p20".into(),
                kind: GraphKind::Speculative,
                sampling_mode: SamplingMode::General,
                confidence_width: 7,
                draft_tokens: 7,
                handle: 1,
                batch_capacity: 8,
                token_capacity: 8,
                packed_token_capacity: 20,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
            },
            GraphDescriptor {
                name: "pref512".into(),
                kind: GraphKind::Prefill,
                sampling_mode: SamplingMode::General,
                confidence_width: 0,
                draft_tokens: 0,
                handle: 2,
                batch_capacity: 1,
                token_capacity: 512,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
            },
        ];
        scheduler.graph_durations(&graphs).unwrap();
        scheduler.enable_speculation(&[1, 8]).unwrap();
        scheduler.speculative_graphs(&[(8, 8)]).unwrap();
        scheduler.forecasts.observe_calibration_weighted(0, 0.85, 0.9, 1.0);
        scheduler.forecasts.observe_calibration_weighted(2, 0.65, 0.8, 1.0);
        scheduler.forecasts.observe_population(0, 0.82);
        scheduler.forecasts.observe_population(1, 0.61);

        let mut mask = LaneMask::EMPTY;
        let mut handles = Vec::new();
        for i in 0..8usize {
            let h = scheduler.admit(super::super::tests::spec(64, 64)).unwrap();
            let req = scheduler.request_mut(h).unwrap();
            req.phase = RequestPhase::Decode;
            req.consumed_tokens = 64;
            req.scheduled_consumed = 64;
            req.generated_tokens = 2 + i as u32;
            mask.insert(h.slot as usize);
            handles.push(h);
        }
        // Give half the lanes explicit calibrated per-request forecasts; leave the other half
        // on the unallocated population-prior fallback path.
        for (i, &h) in handles.iter().take(4).enumerate() {
            let mut fc = Forecast::new(h, &scheduler.forecasts.population, 2 + i as u32);
            for d in 0..7 {
                fc.prefixes[d].observe((0.92 - 0.08 * d as f64 - 0.03 * i as f64).clamp(0.1, 0.99), 2 + i as u32);
            }
            scheduler.forecasts.requests[h.slot as usize] = Some(fc);
        }

        // Verify stack curve matches Forecast::new reference bit-for-bit on both fallback and calibrated lanes.
        for &h in &handles {
            let req = scheduler.request(h).unwrap();
            for optimistic in [false, true] {
                let fast = scheduler.speculative_curve_stack(req, optimistic);
                let slow = scheduler.speculative_curve(req, optimistic);
                assert_eq!(fast.as_slice().len(), slow.len());
                for (a, b) in fast.as_slice().iter().zip(&slow) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }
        for optimistic in [false, true] {
            let fast = scheduler.estimated_round_lengths(mask, 8, 7, 8, 20, optimistic);
            let ref_len =
                scheduler.prefix_lengths_with_values(mask, 8, 7, 8, 20, false, &[], optimistic);
            assert_eq!(fast, ref_len);
            assert_eq!(fast.iter().sum::<usize>(), 20);
        }
    }

    #[test]
    fn desc_f64_key_and_radix_sort_match_total_cmp_across_all_edge_cases() {
        let edge_vals: Vec<f64> = vec![
            f64::from_bits(0xffff_ffff_ffff_ffff), // -qNaN (max payload)
            f64::from_bits(0xfff8_0000_0000_0001), // -qNaN
            f64::from_bits(0xfff0_0000_0000_0001), // -sNaN
            f64::NEG_INFINITY,
            -f64::MAX,
            -1.0e100,
            -1.0,
            -f64::MIN_POSITIVE,
            -f64::from_bits(1), // -subnormal
            -0.0,
            0.0,
            f64::from_bits(1), // +subnormal
            f64::MIN_POSITIVE,
            1.0e-12,
            0.5,
            1.0,
            1.0e100,
            f64::MAX,
            f64::INFINITY,
            f64::from_bits(0x7ff0_0000_0000_0001), // +sNaN
            f64::from_bits(0x7ff8_0000_0000_0001), // +qNaN
            f64::from_bits(0x7fff_ffff_ffff_ffff), // +qNaN (max payload)
        ];
        // Self-inverse bit-exact bijection & strict descending total order match.
        for &a in &edge_vals {
            let ka = desc_f64_key(a);
            assert_eq!(f64_from_desc_key(ka).to_bits(), a.to_bits());
            for &b in &edge_vals {
                assert_eq!(ka.cmp(&desc_f64_key(b)), b.total_cmp(&a));
            }
        }
        // Radix sort vs `sort_unstable_by(total_cmp)` across sizes, distributions, and ties.
        let mut pair_scratch = Vec::new();
        let mut key_scratch = Vec::new();
        for &n in &[0usize, 1, 2, 127, 128, 129, 512, 3584] {
            for mode in 0..4u32 {
                let mut raw: Vec<(f64, u32, u32)> = (0..n)
                    .map(|i| {
                        let x = match mode {
                            0 => edge_vals[(i * 7 + 3) % edge_vals.len()],
                            1 => 0.5, // all equal
                            2 => ((i.wrapping_mul(2654435761) >> 16) as f64) / 65536.0,
                            _ => 0.9999 - ((i % 257) as f64) * 1e-7, // tightly clustered
                        };
                        (x, (i % 7) as u32, (n - i) as u32)
                    })
                    .collect();
                let mut keyed: Vec<(u64, u64)> = raw
                    .iter()
                    .map(|&(x, pos, slot)| (desc_f64_key(x), ((pos as u64) << 32) | (slot as u64)))
                    .collect();
                let mut keys_only: Vec<u64> = raw.iter().map(|&(x, _, _)| desc_f64_key(x)).collect();
                raw.sort_unstable_by(|a, b| {
                    b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2))
                });
                sort_keyed_u64_u64(&mut keyed, &mut pair_scratch);
                sort_desc_f64_keys(&mut keys_only, &mut key_scratch, 0);
                for i in 0..n {
                    let (rx, rp, rs) = raw[i];
                    let (kk, payload) = keyed[i];
                    assert_eq!(f64_from_desc_key(kk).to_bits(), rx.to_bits());
                    assert_eq!((payload >> 32) as u32, rp);
                    assert_eq!((payload & 0xffff_ffff) as u32, rs);
                    assert_eq!(f64_from_desc_key(keys_only[i]).to_bits(), rx.to_bits());
                }
            }
        }
    }

    #[test]
    fn surplus_history_table_matches_total_cmp_for_negative_nan_and_signed_zeros() {
        let neg_nan = f32::from_bits(0xffc0_0001);
        let pos_nan = f32::from_bits(0x7fc0_0001);
        assert!(neg_nan.is_nan() && neg_nan.is_sign_negative());
        assert!(pos_nan.is_nan() && pos_nan.is_sign_positive());

        let reference_prefix = |mut actual: Vec<f64>, mut forecast: Vec<f64>| -> Vec<(f64, f64)> {
            actual.sort_unstable_by(|a, b| b.total_cmp(a));
            forecast.sort_unstable_by(|a, b| b.total_cmp(a));
            let mut prefix = Vec::with_capacity(actual.len() + 1);
            prefix.push((0.0, 0.0));
            let (mut a_sum, mut f_sum) = (0.0, 0.0);
            for (a, f) in actual.into_iter().zip(forecast) {
                a_sum += a;
                f_sum += f;
                prefix.push((a_sum, f_sum));
            }
            prefix
        };

        let assert_prefix_eq = |got: &[(f64, f64)], exp: &[(f64, f64)], label: &str| {
            assert_eq!(got.len(), exp.len(), "{label}: length mismatch");
            for (i, (&(got_a, got_f), &(exp_a, exp_f))) in got.iter().zip(exp).enumerate() {
                if exp_a.is_nan() {
                    assert!(
                        got_a.is_nan(),
                        "{label} actual idx={i}: expected NaN, got {got_a}"
                    );
                } else {
                    assert_eq!(
                        got_a.to_bits(),
                        exp_a.to_bits(),
                        "{label} actual prefix mismatch at idx={i}"
                    );
                }
                if exp_f.is_nan() {
                    assert!(
                        got_f.is_nan(),
                        "{label} forecast idx={i}: expected NaN, got {got_f}"
                    );
                } else {
                    assert_eq!(
                        got_f.to_bits(),
                        exp_f.to_bits(),
                        "{label} forecast prefix mismatch at idx={i}"
                    );
                }
            }
        };

        // Depth-1 (`build_depth_one_with_cache`): include `-NaN`, `-0.0`, `+0.0`, and finite values
        // without `+NaN` so prefix entries before the final `-NaN` remain finite; the previous
        // unconditional `^ 0x7fff_ffff_ffff_ffff` XOR sorted `-NaN` ahead of `-0.0` and turned
        // `prefix[samples - 1]` into NaN.
        let d1_samples: &[(f32, f32)] = &[
            (-0.0, 0.25),
            (0.8, -0.0),
            (neg_nan, 0.5),
            (0.0, neg_nan),
            (0.4, 0.0),
        ];
        let mut history = SurplusHistory::new();
        for &(a, f) in d1_samples {
            history.push(vec![a], vec![f]);
        }
        let table_d1 = history
            .table_shared(1)
            .expect("depth-1 table must build once SURPLUS_MIN_SAMPLES is met");
        let ref_d1 = reference_prefix(
            d1_samples
                .iter()
                .map(|&(a, _)| f64::from(a).clamp(0.0, 1.0))
                .collect(),
            d1_samples
                .iter()
                .map(|&(_, f)| f64::from(f).clamp(0.0, 1.0))
                .collect(),
        );
        // With 4 non-NaN entries + 1 trailing `-NaN`, prefix[4] must still be finite.
        assert!(
            table_d1.prefix[4].0.is_finite() && table_d1.prefix[4].1.is_finite(),
            "negative NaN must sort after -0.0 so earlier prefix sums stay finite: {:?}",
            table_d1.prefix
        );
        assert!(table_d1.prefix[5].0.is_nan() && table_d1.prefix[5].1.is_nan());
        assert_prefix_eq(&table_d1.prefix, &ref_d1, "depth-1");
        assert!(!table_d1.valid);
        assert_eq!(table_d1.factor(4, 2, 1.0), 1.0);

        // Deep path (`table_shared(2)`): exercise `-NaN`, `-0.0`, `+0.0`, and finite values first,
        // then also verify `+NaN` sorts first bit-identically to `b.total_cmp(&a)`.
        let deep_samples: &[([f32; 2], [f32; 2])] = &[
            ([0.9, -0.0], [0.7, 0.2]),
            ([neg_nan, 0.3], [0.5, -0.0]),
            ([0.0, 0.6], [neg_nan, 0.4]),
            ([-0.0, 0.1], [0.0, 0.8]),
        ];
        let mut deep_history = SurplusHistory::new();
        for &(a, f) in deep_samples {
            deep_history.push(a.to_vec(), f.to_vec());
        }
        let table_d2 = deep_history
            .table_shared(2)
            .expect("depth-2 table must build once SURPLUS_MIN_SAMPLES is met");
        let ref_d2 = reference_prefix(
            deep_samples
                .iter()
                .flat_map(|&(a, _)| a.into_iter().map(|v| f64::from(v).clamp(0.0, 1.0)))
                .collect(),
            deep_samples
                .iter()
                .flat_map(|&(_, f)| f.into_iter().map(|v| f64::from(v).clamp(0.0, 1.0)))
                .collect(),
        );
        assert!(
            table_d2.prefix[7].0.is_finite() && table_d2.prefix[7].1.is_finite(),
            "depth-2 negative NaN must sort after -0.0 so prefix[7] stays finite: {:?}",
            table_d2.prefix
        );
        assert_prefix_eq(&table_d2.prefix, &ref_d2, "depth-2");
        assert!(!table_d2.valid);
        assert_eq!(table_d2.factor(4, 4, 1.0), 1.0);

        // Also check `+NaN` mixed with `-NaN` and signed zeros on the deep path (`+NaN` sorts
        // first in `b.total_cmp(&a)`, making `prefix[1..]` NaN while `prefix[0]` stays 0.0).
        deep_history.push(vec![pos_nan, -0.0], vec![0.1, pos_nan]);
        let table_d2_pos = deep_history.table_shared(2).unwrap();
        let mut all_a: Vec<f64> = deep_samples
            .iter()
            .flat_map(|&(a, _)| a.into_iter().map(|v| f64::from(v).clamp(0.0, 1.0)))
            .collect();
        all_a.extend([
            f64::from(pos_nan).clamp(0.0, 1.0),
            f64::from(-0.0_f32).clamp(0.0, 1.0),
        ]);
        let mut all_f: Vec<f64> = deep_samples
            .iter()
            .flat_map(|&(_, f)| f.into_iter().map(|v| f64::from(v).clamp(0.0, 1.0)))
            .collect();
        all_f.extend([
            f64::from(0.1_f32).clamp(0.0, 1.0),
            f64::from(pos_nan).clamp(0.0, 1.0),
        ]);
        let ref_d2_pos = reference_prefix(all_a, all_f);
        assert!(table_d2_pos.prefix[1].0.is_nan() && table_d2_pos.prefix[1].1.is_nan());
        assert_prefix_eq(&table_d2_pos.prefix, &ref_d2_pos, "depth-2 +NaN");
        assert!(!table_d2_pos.valid);
        assert_eq!(table_d2_pos.factor(4, 4, 1.0), 1.0);
    }

    #[test]
    fn select_ordered_slots_matches_reference_sort_across_permutations_and_ties() {
        let available: Vec<usize> = (0..64).map(|i| i * 3).collect();
        let mut hint = available.clone();
        let mut scratch = Vec::new();
        let mut out = Vec::new();
        for round in 0..16usize {
            let scores: Vec<f64> = (0..200)
                .map(|slot| match round % 4 {
                    0 => ((slot * 17 + round * 11) % 23) as f64 * 0.25, // heavy ties
                    1 => 100.0 - slot as f64 + (round as f64) * 1e-4,    // stable order across rounds
                    2 => if slot % 9 == 0 { -0.0 } else { 0.0 },         // signed zeros
                    _ => ((slot * 31 + round * 5) % 64) as f64,
                })
                .collect();
            for &cohort in &[1usize, 2, 4, 8, 9, 16, 32, 64, 128] {
                select_ordered_slots(&mut hint, cohort, |s| scores[s], &mut scratch, &mut out);
                let mut expected: Vec<(usize, f64)> =
                    available.iter().map(|&s| (s, scores[s])).collect();
                expected.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                let expected_slots: Vec<usize> =
                    expected.iter().take(cohort).map(|&(s, _)| s).collect();
                assert_eq!(out, expected_slots, "round={round} cohort={cohort}");
            }
            // Hint must remain an exact permutation of `available`.
            let mut sorted_hint = hint.clone();
            sorted_hint.sort_unstable();
            assert_eq!(sorted_hint, available);
        }
    }

    #[test]
    fn bitset_frontier_pop_excess_matches_binary_heap_exactly() {
        let mut bitset = BitsetFrontier::new();
        let mut heap = std::collections::BinaryHeap::new();
        for universe in [64usize, 129, 896, 3584, 4096] {
            bitset.reset(universe);
            heap.clear();
            let stride = 41usize;
            let mut visited = vec![false; universe];
            let mut idx = 0usize;
            let mut batch = 0usize;
            while batch * 7 < universe {
                let take = 7.min(universe - batch * 7);
                for _ in 0..take {
                    while visited[idx] {
                        idx = (idx + 1) % universe;
                    }
                    visited[idx] = true;
                    bitset.push(idx);
                    heap.push(idx);
                    idx = (idx + stride) % universe;
                }
                let target = bitset.len().saturating_sub(5);
                let mut got = Vec::new();
                bitset.pop_excess(target, |evicted| got.push(evicted));
                let mut exp = Vec::new();
                while heap.len() > target {
                    exp.push(heap.pop().unwrap());
                }
                assert_eq!(got, exp);
                assert_eq!(bitset.len(), heap.len());
                batch += 1;
            }
            let mut rest_got = Vec::new();
            bitset.pop_excess(0, |evicted| rest_got.push(evicted));
            let mut rest_exp = Vec::new();
            while let Some(v) = heap.pop() {
                rest_exp.push(v);
            }
            assert_eq!(rest_got, rest_exp);
            assert_eq!(bitset.len(), 0);
        }
    }

    #[test]
    fn o1_calibration_carry_matches_reverse_scan_oracle() {
        use crate::execution::{GraphDescriptor, GraphKind, PrefixAllocation, SamplingMode};
        let caps = SchedulerCapabilities {
            completion_token_capacity: 12,
            vocabulary: 1024,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            speculative_allocations: vec![(4, 11, 12, 32, PrefixAllocation::Gpu)],
            packed_prefill_query_limits: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        };
        let mut scheduler = RequestScheduler::new(
            [29; 32],
            SchedulerLimits {
                max_active: 8,
                request_slots: 8,
                max_sequence_tokens: 4096,
                prefill_chunk_size: 512,
                pages: 2048,
                snapshots: 64,
            },
            caps,
        )
        .unwrap();
        let graphs = vec![
            GraphDescriptor {
                name: "spec_b4w12p32".into(),
                kind: GraphKind::Speculative,
                sampling_mode: SamplingMode::General,
                confidence_width: 11,
                draft_tokens: 11,
                handle: 1,
                batch_capacity: 4,
                token_capacity: 12,
                packed_token_capacity: 32,
                prefill_capacity: 0,
                estimated_duration_ns: 2_000_000,
                input_bindings: vec![],
                tuned_bindings: vec![],
            },
            GraphDescriptor {
                name: "pref512".into(),
                kind: GraphKind::Prefill,
                sampling_mode: SamplingMode::General,
                confidence_width: 0,
                draft_tokens: 0,
                handle: 2,
                batch_capacity: 1,
                token_capacity: 512,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                estimated_duration_ns: 2_000_000,
                input_bindings: vec![],
                tuned_bindings: vec![],
            },
        ];
        scheduler.measured_graph_durations(&graphs).unwrap();
        scheduler.enable_speculation(&[1, 12]).unwrap();
        // Sparse global observations at depths 1, 5, 8 (gaps at 0, 2, 3, 4, 6, 7, 9, 10).
        scheduler.forecasts.observe_calibration_weighted(1, 0.72, 0.90, 1.0);
        scheduler.forecasts.observe_calibration_weighted(5, 0.55, 0.80, 1.0);
        scheduler.forecasts.observe_calibration_weighted(8, 0.90, 0.60, 1.0);

        let h0 = scheduler.admit(super::super::tests::spec(64, 64)).unwrap();
        let h1 = scheduler.admit(super::super::tests::spec(64, 64)).unwrap();
        for &h in &[h0, h1] {
            let r = scheduler.request_mut(h).unwrap();
            r.phase = RequestPhase::Decode;
            r.consumed_tokens = 64;
            r.scheduled_consumed = 64;
            r.generated_tokens = 12;
        }
        // Give h0 sparse local observations at depths 0, 3, 6 (interleaved with global 1, 5, 8);
        // leave h1 on the unallocated population-prior path.
        let mut fc = Forecast::new(h0, &scheduler.forecasts.population, 12);
        for d in 0..11 {
            fc.prefixes[d].observe((0.93 - 0.05 * d as f64).clamp(0.1, 0.99), 12);
        }
        fc.observe_calibration(0, 0.60, 0.85, 1.0, 12, &scheduler.forecasts.calibration);
        fc.observe_calibration(3, 0.95, 0.70, 1.0, 12, &scheduler.forecasts.calibration);
        fc.observe_calibration(6, 0.40, 0.80, 1.0, 12, &scheduler.forecasts.calibration);
        scheduler.forecasts.requests[h0.slot as usize] = Some(fc);

        for &h in &[h0, h1] {
            let req = scheduler.request(h).unwrap();
            for optimistic in [false, true] {
                let fast = scheduler.speculative_curve_stack(req, optimistic);
                // Independent reverse-scan oracle calling `Forecast::calibration_factor`.
                let oracle_fc = scheduler.forecasts.requests[h.slot as usize]
                    .clone()
                    .unwrap_or_else(|| Forecast::new(h, &scheduler.forecasts.population, req.generated_tokens));
                let mut cum = 1.0f64;
                let mut bound = 1.0f64;
                let mut expected = Vec::with_capacity(oracle_fc.prefixes.len());
                for (depth, est) in oracle_fc.prefixes.iter().enumerate() {
                    cum *= oracle_fc.calibration_factor(depth, &scheduler.forecasts.calibration);
                    let cal = est.mean() * cum;
                    let val = if optimistic {
                        let info = est
                            .weight_at(req.generated_tokens)
                            .min(oracle_fc.calibration_information(depth, req.generated_tokens));
                        cal + (20.0f64.ln() / (2.0 * info.max(1e-9))).sqrt()
                    } else {
                        cal
                    };
                    bound = bound.min(val.clamp(0.0, 1.0));
                    expected.push(bound);
                }
                assert_eq!(fast.as_slice().len(), expected.len());
                for (d, (&a, &b)) in fast.as_slice().iter().zip(&expected).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "curve mismatch handle={h:?} opt={optimistic} depth={d}"
                    );
                }
            }
        }
    }

    fn build_rounds_harness(lanes: usize, mode: &str) -> (RequestScheduler, Vec<RequestHandle>) {
        let mut scheduler = RequestScheduler::new(
            [11; 32],
            SchedulerLimits {
                max_active: lanes,
                request_slots: lanes,
                max_sequence_tokens: 8192,
                prefill_chunk_size: 4096,
                pages: ((lanes * 128).max(4096)) as u32,
                snapshots: ((lanes * 2).max(64)) as u32,
            },
            SchedulerCapabilities {
                completion_token_capacity: 8,
                vocabulary: 1024,
                page_tokens: 64,
                vision: crate::model::VisionCapabilities::disabled(),
                draft_pages_per_request: 0,
                completion_inputs: vec![],
                speculative_allocations: vec![],
                packed_prefill_query_limits: vec![],
                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();

        let mut graphs = super::super::tests::duration_graphs(lanes.min(64));
        let b64_spec: Vec<_> = graphs
            .iter()
            .filter(|g| g.kind == GraphKind::Speculative && g.batch_capacity == lanes.min(64))
            .cloned()
            .collect();
        let mut batch = lanes.min(64) * 2;
        while batch <= lanes {
            for graph in &b64_spec {
                let mut g = graph.clone();
                g.name = format!("{}-b{batch}", g.name);
                g.batch_capacity = batch;
                g.packed_token_capacity = batch * g.token_capacity;
                graphs.push(g);
            }
            batch *= 2;
        }
        let base_spec: Vec<_> = graphs
            .iter()
            .filter(|g| g.kind == GraphKind::Speculative && g.batch_capacity >= 16)
            .cloned()
            .collect();
        for graph in &base_spec {
            for rows in [1usize, 2, 4] {
                let packed = graph.batch_capacity * rows;
                if packed >= graph.packed_token_capacity || packed > lanes * 4 {
                    continue;
                }
                let mut g = graph.clone();
                g.name = format!("{}-p{packed}", g.name);
                g.packed_token_capacity = packed;
                graphs.push(g);
            }
        }
        for (idx, graph) in graphs.iter_mut().enumerate() {
            graph.estimated_duration_ns = if graph.kind == GraphKind::Speculative {
                50_000_000
                    + graph.batch_capacity as u64 * 500_000
                    + graph.packed_token_capacity as u64 * 120_000
                    + (idx as u64 % 5) * 17_000
            } else {
                20_000_000
            };
            if graph.kind == GraphKind::Speculative {
                let alloc = match mode {
                    "gpu" => PrefixAllocation::Gpu,
                    "host" => PrefixAllocation::Host,
                    _ => {
                        if graph.batch_capacity >= 64 {
                            PrefixAllocation::Gpu
                        } else {
                            PrefixAllocation::Host
                        }
                    }
                };
                graph.confidence_width = if alloc == PrefixAllocation::Gpu {
                    graph.draft_tokens
                } else {
                    0
                };
                scheduler.capabilities.speculative_allocations.push((
                    graph.batch_capacity,
                    graph.draft_tokens,
                    graph.token_capacity,
                    graph.packed_token_capacity,
                    alloc,
                ));
            }
        }
        scheduler.measured_graph_durations(&graphs).unwrap();
        scheduler.enable_speculation(&[1, 2, 4, 8]).unwrap();

        let mut handles = Vec::with_capacity(lanes);
        for i in 0..lanes {
            let h = scheduler
                .admit(RequestSpec {
                    prompt: vec![(i as u32) + 1; 64],
                    message_boundaries: vec![],
                    conditioning: vec![],
                    max_new_tokens: 256,
                    grammar_constrained: false,
                    prompt_logprobs: false,
                    growable_output: false,
                    preserve_message_anchor: false,
                })
                .unwrap();
            let req = scheduler.slots[h.slot as usize].request.as_mut().unwrap();
            req.phase = RequestPhase::Decode;
            req.consumed_tokens = 64;
            req.scheduled_consumed = 64;
            req.generated_tokens = 16 + (i % 13) as u32;
            req.acceptance.observe(
                req.generated_tokens,
                7,
                (i % 7) + 1,
                i % 3 == 0,
                None,
            );
            req.accounting.service.tokens =
                Some(super::utility::ServicePrice::initial(0.05 + 0.02 * (i % 19) as f64));
            handles.push(h);
        }

        if mode != "host" {
            let step = ScheduledStep {
                kind: GraphKind::Speculative,
                batch_capacity: lanes,
                draft_tokens: 7,
                token_capacity: 8,
                packed_token_capacity: lanes * 4,
                mixed: None,
                requires_feedback: false,
                lanes: handles
                    .iter()
                    .map(|&request| ScheduledLane {
                        request,
                        start_position: 64,
                        tokens: 8,
                    })
                    .collect(),
            };
            let records: Vec<CompletionRecord> = (0..lanes)
                .map(|i| CompletionRecord {
                    status: 1,
                    generated_tokens: 20 + (i % 13) as i64,
                    vector: Some(TokenVector {
                        emitted_count: 4,
                        offered_drafts: 7,
                        verification_width: 8,
                        ..Default::default()
                    }),
                    ..Default::default()
                })
                .collect();
            let confidence: Vec<Vec<f32>> = (0..lanes)
                .map(|i| {
                    (0..7)
                        .map(|d| (0.94 - 0.05 * d as f32 - ((i + d) % 7) as f32 * 0.03).clamp(0.1, 0.99))
                        .collect()
                })
                .collect();
            let mut observed_realized = Vec::with_capacity(lanes * 4);
            for row in 0..lanes {
                observed_realized.push((row, 0, 1.0));
                observed_realized.push((row, 1, 1.0));
                observed_realized.push((row, 2, 1.0));
                observed_realized.push((row, 3, 0.0));
            }
            let reps = (SURPLUS_HISTORY_CAPACITY / lanes).max(1) + 1;
            for _ in 0..reps {
                scheduler.observe_packed_forecasts(&step, &records, &confidence, &observed_realized);
            }
        }
        (scheduler, handles)
    }

    #[test]
    fn packed_round_candidates_host_and_gpu_match_reference_bit_exact_through_512_lanes() {
        for &(lanes, mode) in &[
            (16usize, "host"),
            (16, "gpu"),
            (16, "mixed"),
            (128, "host"),
            (128, "gpu"),
            (128, "mixed"),
            (512, "gpu"),
            (512, "host"),
        ] {
            let (mut scheduler, handles) = build_rounds_harness(lanes, mode);
            let mut out = Vec::new();
            let mut ref_out = Vec::new();
            for &alpha in &[1.0f64, 0.75] {
                scheduler.policy.adaptive_verification_alpha = alpha;
                for mixed_limits in [false, true] {
                    if mixed_limits {
                        for (idx, &h) in handles.iter().enumerate() {
                            let req = scheduler.slots[h.slot as usize].request.as_mut().unwrap();
                            req.max_new_tokens = req.generated_tokens + 1 + (idx % 9) as u32;
                        }
                    }
                    let (values, age, _) = scheduler.lane_values(0);
                    for optimistic in [false, true] {
                        out.clear();
                        ref_out.clear();
                        let mut c_new = CurveCache::with_slots(optimistic, scheduler.slots.len());
                        let mut c_ref = CurveCache::with_slots(optimistic, scheduler.slots.len());
                        scheduler.packed_round_candidates_with_curves(
                            &mut out,
                            &values,
                            age,
                            optimistic,
                            &mut c_new,
                        );
                        reference_packed_round_candidates(
                            &scheduler,
                            &mut ref_out,
                            &values,
                            age,
                            optimistic,
                            &mut c_ref,
                        );
                        assert_eq!(
                            out.len(),
                            ref_out.len(),
                            "count mismatch lanes={lanes} mode={mode} alpha={alpha} mixed={mixed_limits} opt={optimistic}"
                        );
                        for (i, (a, b)) in out.iter().zip(&ref_out).enumerate() {
                            assert_eq!(
                                a.mask, b.mask,
                                "mask mismatch lanes={lanes} mode={mode} alpha={alpha} mixed={mixed_limits} opt={optimistic} idx={i}"
                            );
                            assert_eq!(a.batch, b.batch);
                            assert_eq!(a.capacity, b.capacity);
                            assert_eq!(a.packed_token_capacity, b.packed_token_capacity);
                            assert_eq!(
                                a.host_lengths, b.host_lengths,
                                "host_lengths mismatch lanes={lanes} mode={mode} alpha={alpha} mixed={mixed_limits} opt={optimistic} idx={i}"
                            );
                            assert_eq!(
                                a.rate.score.to_bits(),
                                b.rate.score.to_bits(),
                                "score mismatch lanes={lanes} mode={mode} alpha={alpha} mixed={mixed_limits} opt={optimistic} idx={i}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "manual multi-rung CPU rounds.rs A/B benchmark"]
    fn bench_rounds_c128_to_c512_gpu_and_host_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        for &(label, lanes, mode, mixed_limits, iters) in &[
            ("gpu_c128", 128usize, "gpu", false, 40usize),
            ("gpu_c256", 256, "gpu", false, 20),
            ("gpu_c512", 512, "gpu", false, 10),
            ("gpu_c512_mixed", 512, "gpu", true, 10),
            ("host_c128", 128, "host", false, 20),
            ("host_c256", 256, "host", false, 10),
            ("host_c512", 512, "host", false, 5),
        ] {
            let (mut scheduler, handles) = build_rounds_harness(lanes, mode);
            if mixed_limits {
                scheduler.policy.adaptive_verification_alpha = 0.75;
                for (idx, &h) in handles.iter().enumerate() {
                    let req = scheduler.slots[h.slot as usize].request.as_mut().unwrap();
                    req.max_new_tokens = req.generated_tokens + 1 + (idx % 9) as u32;
                }
            }
            let (values, age, _) = scheduler.lane_values(0);
            let mut out = Vec::new();
            // Warmup.
            for _ in 0..3 {
                out.clear();
                let mut c0 = CurveCache::with_slots(false, scheduler.slots.len());
                scheduler.packed_round_candidates_with_curves(&mut out, &values, age, false, &mut c0);
                out.clear();
                let mut c1 = CurveCache::with_slots(true, scheduler.slots.len());
                scheduler.packed_round_candidates_with_curves(&mut out, &values, age, true, &mut c1);
                black_box(out.len());
            }
            let t0 = Instant::now();
            for _ in 0..iters {
                out.clear();
                let mut c0 = CurveCache::with_slots(false, scheduler.slots.len());
                scheduler.packed_round_candidates_with_curves(&mut out, &values, age, false, &mut c0);
                out.clear();
                let mut c1 = CurveCache::with_slots(true, scheduler.slots.len());
                scheduler.packed_round_candidates_with_curves(&mut out, &values, age, true, &mut c1);
                black_box(out.len());
            }
            let plan_2pass_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            eprintln!(
                "BENCH_ROUNDS_AB {label}: candidates={} plan_2pass={plan_2pass_us:.1}us",
                out.len()
            );
        }

        // Measure observe_packed_forecasts at C512 and SurplusHistory::build_table(7).
        let (mut scheduler, handles) = build_rounds_harness(512, "gpu");
        let step = ScheduledStep {
            kind: GraphKind::Speculative,
            batch_capacity: 512,
            draft_tokens: 7,
            token_capacity: 8,
            packed_token_capacity: 2048,
            mixed: None,
            requires_feedback: false,
            lanes: handles
                .iter()
                .map(|&request| ScheduledLane { request, start_position: 64, tokens: 8 })
                .collect(),
        };
        let records: Vec<CompletionRecord> = (0..512)
            .map(|i| CompletionRecord {
                status: 1,
                generated_tokens: 20 + (i % 13) as i64,
                vector: Some(TokenVector {
                    emitted_count: 4,
                    offered_drafts: 7,
                    verification_width: 8,
                    ..Default::default()
                }),
                ..Default::default()
            })
            .collect();
        let confidence: Vec<Vec<f32>> = (0..512)
            .map(|i| {
                (0..7)
                    .map(|d| (0.94 - 0.05 * d as f32 - ((i + d) % 7) as f32 * 0.03).clamp(0.1, 0.99))
                    .collect()
            })
            .collect();
        let mut observed_realized = Vec::with_capacity(512 * 4);
        for row in 0..512 {
            observed_realized.push((row, 0, 1.0));
            observed_realized.push((row, 1, 1.0));
            observed_realized.push((row, 2, 1.0));
            observed_realized.push((row, 3, 0.0));
        }
        let obs_iters = 40;
        let t_obs = Instant::now();
        for _ in 0..obs_iters {
            scheduler.observe_packed_forecasts(&step, &records, &confidence, &observed_realized);
        }
        let obs_us = t_obs.elapsed().as_secs_f64() * 1e6 / obs_iters as f64;
        let rebuild_iters = 200;
        let t_surp = Instant::now();
        for _ in 0..rebuild_iters {
            scheduler.forecasts.surplus.table_cache.get_mut().entries.clear();
            black_box(scheduler.forecasts.surplus.table_shared(7));
        }
        let surp_us = t_surp.elapsed().as_secs_f64() * 1e6 / rebuild_iters as f64;
        eprintln!("BENCH_ROUNDS_AB observe_c512: {obs_us:.1}us");
        eprintln!("BENCH_ROUNDS_AB surplus_build_d7: {surp_us:.1}us");
    }

    #[test]
    fn packed_round_candidates_pruned_host_path_matches_reference_on_ties_and_interior_peaks() {
        for &(lanes, scenario) in &[
            (64usize, "uniform_zero_plateau"),
            (128, "steep_interior_peak"),
            (256, "near_ulp_ties"),
            (512, "steep_interior_peak"),
        ] {
            let (scheduler, handles) = build_rounds_harness(lanes, "host");
            let (mut values, age, _) = scheduler.lane_values(0);
            match scenario {
                "uniform_zero_plateau" => {
                    for v in &mut values {
                        *v = LaneValue::default();
                    }
                }
                "steep_interior_peak" => {
                    // Mix high-value and zero/tiny-value lanes so constrained eviction peaks mid-order.
                    for (idx, &h) in handles.iter().enumerate() {
                        if idx % 3 == 0 {
                            values[h.slot as usize] = LaneValue::default();
                        }
                    }
                }
                "near_ulp_ties" => {
                    // Identical lane values create exact-sum ties across prefixes and orderings.
                    let template = values[handles[0].slot as usize];
                    for &h in &handles {
                        values[h.slot as usize] = template;
                    }
                }
                _ => {}
            }
            for optimistic in [false, true] {
                let mut out = Vec::new();
                let mut ref_out = Vec::new();
                let mut c_new = CurveCache::with_slots(optimistic, scheduler.slots.len());
                let mut c_ref = CurveCache::with_slots(optimistic, scheduler.slots.len());
                scheduler.packed_round_candidates_with_curves(
                    &mut out,
                    &values,
                    age,
                    optimistic,
                    &mut c_new,
                );
                reference_packed_round_candidates(
                    &scheduler,
                    &mut ref_out,
                    &values,
                    age,
                    optimistic,
                    &mut c_ref,
                );
                assert_eq!(out.len(), ref_out.len(), "lanes={lanes} scenario={scenario}");
                for (i, (a, b)) in out.iter().zip(&ref_out).enumerate() {
                    assert_eq!(a.mask, b.mask, "mask mismatch lanes={lanes} scenario={scenario} idx={i}");
                    assert_eq!(
                        a.host_lengths, b.host_lengths,
                        "host_lengths mismatch lanes={lanes} scenario={scenario} idx={i}"
                    );
                    assert_eq!(
                        a.rate.score.to_bits(),
                        b.rate.score.to_bits(),
                        "score mismatch lanes={lanes} scenario={scenario} idx={i}"
                    );
                }
            }
        }
    }
}
