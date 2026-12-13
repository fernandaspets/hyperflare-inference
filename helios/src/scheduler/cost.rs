/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Retained duration estimates; zero denotes an unmeasured graph cost.

pub(crate) mod cache;

use super::ScheduledStep;
use crate::{
    Result,
    execution::{ExecutionTiming, GraphDescriptor, GraphKind},
};

#[cfg(test)]
thread_local! {
    /// Cost-table lookups on this thread, for tests that bound planning work.
    pub(super) static ENTRY_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(crate) fn observed_duration_ns(timing: ExecutionTiming) -> Option<u64> {
    timing
        .gpu_ns
        .into_iter()
        .flatten()
        .max()
        .filter(|ns| *ns > 0)
        .map(|ns| if timing.queued { ns } else { ns.max(timing.wall_ns) })
}

/// Prefers the shortest positive measured duration, yielding `0` only when every
/// aggregated shape is unmeasured.
pub(super) fn min_measured_duration(current: Option<u64>, nanos: u64) -> Option<u64> {
    Some(match current {
        None | Some(0) => nanos,
        Some(old) if nanos == 0 => old,
        Some(old) => old.min(nanos),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    pub drafts: usize,
    pub kind: GraphKind,
    pub batch: usize,
    pub tokens: usize,
    pub prefill: usize,
    pub packed: usize,
}

impl Key {
    pub fn from_step(step: &ScheduledStep) -> Self {
        Self { drafts: step.draft_tokens, kind: step.kind, batch: step.batch_capacity, tokens: step.token_capacity,
            prefill: step.prefill_capacity(), packed: step.packed_token_capacity }
    }
}

pub(super) struct PackedRoundShape {
    pub batch: usize,
    pub drafts: usize,
    pub width: usize,
    pub tokens: usize,
    pub nanos: u64,
}

const PREFILL_FILL_STRATA: usize = 2;
const PREFILL_CTX_STRATA: usize = 3;
const PREFILL_STRATA: usize = PREFILL_FILL_STRATA * PREFILL_CTX_STRATA;
const PREFILL_CTX_SCALE: f64 = 4096.0;
const PREFILL_MAX_UPWARD_EXTRAPOLATION: f64 = 4.0;

#[derive(Clone, Copy, Debug)]
pub(super) struct FullChunkAffine {
    pub exact_constant_ns: Option<u64>,
    pub intercept_ns: f64,
    pub slope_per_pos_ns: f64,
}

fn clamp_nanos(value: f64) -> u64 {
    if !value.is_finite() || value <= 1.0 {
        1
    } else if value >= u64::MAX as f64 {
        u64::MAX
    } else {
        value.round() as u64
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct PrefillPredictor {
    capacity: usize,
    constant_nanos: Option<u64>,
    theta: [f64; 3],
    pos_u_min: f64,
    pos_u_max: f64,
    t_at_umin: f64,
    pos_t_at_umax: f64,
    has_zero_fill: bool,
    has_deep_context: bool,
}

impl PrefillPredictor {
    pub fn constant(capacity: usize, nanos: u64) -> Self {
        let nanos_f = nanos as f64;
        Self {
            capacity: capacity.max(1),
            constant_nanos: Some(nanos),
            theta: [nanos_f, 0.0, 0.0],
            pos_u_min: 1.0,
            pos_u_max: 1.0,
            t_at_umin: nanos_f,
            pos_t_at_umax: nanos_f,
            has_zero_fill: false,
            has_deep_context: false,
        }
    }

    fn bit_eq(self, other: Self) -> bool {
        self.capacity == other.capacity
            && self.constant_nanos == other.constant_nanos
            && self.theta[0].to_bits() == other.theta[0].to_bits()
            && self.theta[1].to_bits() == other.theta[1].to_bits()
            && self.theta[2].to_bits() == other.theta[2].to_bits()
            && self.pos_u_min.to_bits() == other.pos_u_min.to_bits()
            && self.pos_u_max.to_bits() == other.pos_u_max.to_bits()
            && self.t_at_umin.to_bits() == other.t_at_umin.to_bits()
            && self.pos_t_at_umax.to_bits() == other.pos_t_at_umax.to_bits()
            && self.has_zero_fill == other.has_zero_fill
            && self.has_deep_context == other.has_deep_context
    }

    pub fn is_constant(&self) -> bool {
        self.constant_nanos.is_some()
    }

    #[cfg(test)]
    pub fn constant_ns(&self) -> Option<u64> {
        self.constant_nanos
    }

    pub fn has_positive_fill(&self) -> bool {
        self.pos_u_max > 0.0
    }

    pub fn has_deep_context(&self) -> bool {
        self.has_deep_context
    }

    pub fn context_slope_per_token(self) -> Option<f64> {
        (self.has_deep_context && self.theta[2] > 0.0 && self.theta[2].is_finite())
            .then_some(self.theta[2] / self.capacity.max(1) as f64)
    }

    pub fn with_borrowed_context_slope(mut self, theta2: f64) -> Self {
        if !self.has_deep_context && self.pos_u_max > 0.0 && theta2 > 0.0 && theta2.is_finite() {
            self.theta[2] = theta2;
            self.constant_nanos = None;
        }
        self
    }

    fn upward_extrapolation_floor(&self, u: f64) -> f64 {
        if self.pos_u_max > 0.0
            && (self.pos_u_max - self.pos_u_min) < 0.15
            && u > self.pos_u_max
        {
            self.pos_t_at_umax * (u / self.pos_u_max).min(PREFILL_MAX_UPWARD_EXTRAPOLATION)
        } else {
            0.0
        }
    }

    /// Affine representation of full-chunk (`work == capacity`) duration as a function of
    /// `start_position`: `intercept_ns + slope_per_pos_ns * start_position`.
    pub fn full_chunk_affine(&self) -> FullChunkAffine {
        if let Some(nanos) = self.constant_nanos {
            return FullChunkAffine {
                exact_constant_ns: Some(nanos),
                intercept_ns: nanos as f64,
                slope_per_pos_ns: 0.0,
            };
        }
        if self.pos_u_max <= 0.0 {
            return FullChunkAffine {
                exact_constant_ns: Some(0),
                intercept_ns: 0.0,
                slope_per_pos_ns: 0.0,
            };
        }
        let intercept = (self.theta[0] + self.theta[1]).max(self.upward_extrapolation_floor(1.0));
        let slope = self.theta[2] / PREFILL_CTX_SCALE;
        if slope == 0.0 {
            let nanos = self.predict(self.capacity, 0);
            FullChunkAffine {
                exact_constant_ns: Some(nanos),
                intercept_ns: nanos as f64,
                slope_per_pos_ns: 0.0,
            }
        } else {
            FullChunkAffine {
                exact_constant_ns: None,
                intercept_ns: intercept,
                slope_per_pos_ns: slope,
            }
        }
    }

    pub fn predict(&self, work: usize, start_position: u64) -> u64 {
        if let Some(nanos) = self.constant_nanos {
            return nanos;
        }
        if work == 0 {
            // Only trust NNLS intercept `theta[0]` when an actual zero-fill sample anchors it;
            // barely sub-linear positive-fill pairs can otherwise fit a tiny positive intercept
            // and collapse decode-only pricing toward 1 ns.
            let base = if self.has_zero_fill && self.theta[0] > 0.0 && self.theta[0].is_finite() {
                self.theta[0]
            } else {
                self.t_at_umin
            };
            return clamp_nanos(base);
        }
        if self.pos_u_max <= 0.0 {
            // Only zero-fill (decode-only) samples have been observed; positive-fill duration
            // remains unmeasured (0 ns) until a positive-fill step executes.
            return 0;
        }
        let cap = self.capacity.max(1);
        let u = work.clamp(1, cap) as f64 / cap as f64;
        let h = u * (start_position as f64 / PREFILL_CTX_SCALE);
        // Bounded constant-throughput upward guard when only a narrow positive-fill regime has
        // been observed (`pos_u_max - pos_u_min < 0.15`), preventing partial fills from discounting
        // full-chunk cost while avoiding uncapped post-TTL lockout on large capacities.
        let base = (self.theta[0] + self.theta[1] * u).max(self.upward_extrapolation_floor(u));
        clamp_nanos(base + self.theta[2] * h)
    }
}

#[derive(Clone, Copy)]
struct Ring9<T> {
    samples: [T; 9],
    len: u8,
    next: u8,
}

impl<T: Copy + Default> Default for Ring9<T> {
    fn default() -> Self {
        Self {
            samples: [T::default(); 9],
            len: 0,
            next: 0,
        }
    }
}

impl<T: Copy + Default> Ring9<T> {
    #[inline]
    fn push(&mut self, value: T) {
        self.samples[self.next as usize] = value;
        self.next = (self.next + 1) % (self.samples.len() as u8);
        self.len = (self.len + 1).min(self.samples.len() as u8);
    }

    #[inline]
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn chronological(&self) -> ([T; 9], usize) {
        let mut out = [T::default(); 9];
        let len = self.len as usize;
        if len == 0 {
            return (out, 0);
        }
        let start = if len == self.samples.len() {
            self.next as usize
        } else {
            0
        };
        for i in 0..len {
            out[i] = self.samples[(start + i) % self.samples.len()];
        }
        (out, len)
    }

    #[inline]
    fn sorted_by(&self, mut cmp: impl FnMut(&T, &T) -> std::cmp::Ordering) -> ([T; 9], usize) {
        let len = self.len as usize;
        let mut ordered = self.samples;
        for i in 1..len {
            let key = ordered[i];
            let mut j = i;
            while j > 0 && cmp(&key, &ordered[j - 1]) == std::cmp::Ordering::Less {
                ordered[j] = ordered[j - 1];
                j -= 1;
            }
            ordered[j] = key;
        }
        (ordered, len)
    }
}

#[derive(Clone, Copy, Default)]
struct PrefillSample {
    nanos: u64,
    u: f64,
    h: f64,
}

#[derive(Clone, Copy, Default)]
struct PrefillBucket {
    ring: Ring9<PrefillSample>,
}

impl PrefillBucket {
    fn observe(&mut self, sample: PrefillSample) {
        self.ring.push(sample);
    }

    fn median(&self) -> Option<(f64, f64, f64)> {
        let (ordered, len) = self.ring.sorted_by(|a, b| {
            a.nanos
                .cmp(&b.nanos)
                .then_with(|| a.u.total_cmp(&b.u))
                .then_with(|| a.h.total_cmp(&b.h))
        });
        if len == 0 {
            return None;
        }
        let mid = len / 2;
        if len % 2 == 0 {
            let lo = ordered[mid - 1];
            let hi = ordered[mid];
            let nanos = ((u128::from(lo.nanos) + u128::from(hi.nanos) + 1) / 2) as f64;
            Some((nanos, 0.5 * (lo.u + hi.u), 0.5 * (lo.h + hi.h)))
        } else {
            let s = ordered[mid];
            Some((s.nanos as f64, s.u, s.h))
        }
    }
}

#[derive(Clone)]
struct PrefillCostModel {
    capacity: usize,
    zero_fill: PrefillBucket,
    strata: [PrefillBucket; PREFILL_STRATA],
    predictor: Option<PrefillPredictor>,
}

impl PrefillCostModel {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            zero_fill: PrefillBucket::default(),
            strata: [PrefillBucket::default(); PREFILL_STRATA],
            predictor: None,
        }
    }

    #[cfg(test)]
    fn reset_with_full(&mut self, nanos: u64) {
        self.zero_fill = PrefillBucket::default();
        self.strata = [PrefillBucket::default(); PREFILL_STRATA];
        if nanos == 0 {
            self.predictor = None;
            return;
        }
        self.strata[3].observe(PrefillSample { nanos, u: 1.0, h: 0.0 });
        self.predictor = Some(PrefillPredictor::constant(self.capacity, nanos));
    }

    /// Records a prefill or mixed-graph replay sample and returns the fitted full-fill,
    /// zero-context prediction (`predict(capacity, 0)`), which `Estimate::nanos` and
    /// telemetry (`SubmittedTiming.retained_ns`) retain as the graph's baseline duration.
    fn observe(&mut self, nanos: u64, work: usize, start_position: u64, fresh: bool) -> u64 {
        if !fresh {
            self.zero_fill = PrefillBucket::default();
            self.strata = [PrefillBucket::default(); PREFILL_STRATA];
        }
        if work == 0 {
            self.zero_fill
                .observe(PrefillSample { nanos, u: 0.0, h: 0.0 });
        } else {
            let cap = self.capacity.max(1);
            let u = work.clamp(1, cap) as f64 / cap as f64;
            let h = u * (start_position as f64 / PREFILL_CTX_SCALE);
            let fill_bin = usize::from(u > 0.5);
            let ctx_bin = if start_position < 4096 {
                0
            } else if start_position < 32768 {
                1
            } else {
                2
            };
            self.strata[fill_bin * PREFILL_CTX_STRATA + ctx_bin]
                .observe(PrefillSample { nanos, u, h });
        }
        let predictor = self.fit();
        self.predictor = Some(predictor);
        if predictor.has_positive_fill() {
            predictor.predict(self.capacity, 0)
        } else {
            predictor.predict(0, 0)
        }
    }

    fn fit(&self) -> PrefillPredictor {
        let mut pts = [(0.0f64, 0.0f64, 0.0f64); PREFILL_STRATA + 1];
        let mut n = 0usize;
        let mut u_min = f64::INFINITY;
        let mut t_at_umin = 0.0f64;
        let mut h_at_umin = f64::INFINITY;
        let mut pos_u_min = f64::INFINITY;
        let mut pos_u_max = 0.0f64;
        let mut pos_t_at_umax = 0.0f64;
        let mut pos_h_at_umax = f64::INFINITY;
        let mut has_zero_fill = false;
        let mut has_deep_context = false;
        let mut record_point = |t: f64, u: f64, h: f64| {
            pts[n] = (t, u, h);
            n += 1;
            if u < u_min - 1e-12 || ((u - u_min).abs() <= 1e-12 && h < h_at_umin) {
                u_min = u;
                t_at_umin = t;
                h_at_umin = h;
            }
            if u > 0.0 {
                if u < pos_u_min - 1e-12 {
                    pos_u_min = u;
                }
                if u > pos_u_max + 1e-12 || ((u - pos_u_max).abs() <= 1e-12 && h < pos_h_at_umax) {
                    pos_u_max = u;
                    pos_t_at_umax = t;
                    pos_h_at_umax = h;
                }
            }
        };
        if let Some((t, u, h)) = self.zero_fill.median()
            && t > 0.0
            && t.is_finite()
        {
            has_zero_fill = true;
            record_point(t, u, h);
        }
        for (stratum_idx, bucket) in self.strata.iter().enumerate() {
            let Some((t, u, h)) = bucket.median() else {
                continue;
            };
            if t <= 0.0 || !t.is_finite() {
                continue;
            }
            if stratum_idx % PREFILL_CTX_STRATA > 0 {
                has_deep_context = true;
            }
            record_point(t, u, h);
        }
        if n == 0 {
            return PrefillPredictor::constant(self.capacity, 1);
        }
        let pts = &pts[..n];
        // Normal equations for relative-error weighted NNLS:
        // minimize sum_s ((theta_0 + theta_1*u_s + theta_2*h_s - t_s) / t_s)^2, theta >= 0.
        let mut ata = [[0.0f64; 3]; 3];
        let mut atb = [0.0f64; 3];
        for &(t, u, h) in pts {
            let inv = 1.0 / t;
            let row = [inv, u * inv, h * inv];
            for i in 0..3 {
                atb[i] += row[i];
                for j in 0..3 {
                    ata[i][j] += row[i] * row[j];
                }
            }
        }
        let fallback_t = if pos_u_max > 0.0 { pos_t_at_umax } else { t_at_umin };
        let mut best_theta = [fallback_t, 0.0, 0.0];
        let mut best_sse = f64::INFINITY;
        let mut best_params = usize::MAX;
        for mask in 1u8..8u8 {
            let mut idx = [0usize; 3];
            let mut k = 0usize;
            for j in 0..3 {
                if mask & (1 << j) != 0 {
                    idx[k] = j;
                    k += 1;
                }
            }
            let Some(sol) = solve_small_spd(&ata, &atb, &idx[..k]) else {
                continue;
            };
            if sol[..k].iter().any(|&v| !v.is_finite() || v < -1e-9) {
                continue;
            }
            let mut theta = [0.0f64; 3];
            for pos in 0..k {
                theta[idx[pos]] = sol[pos].max(0.0);
            }
            let sse: f64 = pts
                .iter()
                .map(|&(t, u, h)| {
                    let err = (theta[0] + theta[1] * u + theta[2] * h - t) / t;
                    err * err
                })
                .sum();
            let better = sse + 1e-12 < best_sse
                || ((sse - best_sse).abs() <= 1e-12 && k < best_params);
            if better {
                best_sse = sse;
                best_theta = theta;
                best_params = k;
            }
        }
        let wide_or_full_positive =
            pos_u_max > 0.0 && (pos_u_max >= 1.0 - 1e-9 || (pos_u_max - pos_u_min) >= 0.15);
        let constant_nanos = (best_theta[1] == 0.0
            && best_theta[2] == 0.0
            && wide_or_full_positive)
            .then_some(clamp_nanos(best_theta[0]));
        PrefillPredictor {
            capacity: self.capacity,
            constant_nanos,
            theta: best_theta,
            pos_u_min: if pos_u_max > 0.0 { pos_u_min } else { 0.0 },
            pos_u_max,
            t_at_umin,
            pos_t_at_umax,
            has_zero_fill,
            has_deep_context,
        }
    }
}

fn solve_small_spd(a: &[[f64; 3]; 3], b: &[f64; 3], idx: &[usize]) -> Option<[f64; 3]> {
    let mut out = [0.0f64; 3];
    match idx.len() {
        1 => {
            let i = idx[0];
            if a[i][i] <= 1e-30 {
                return None;
            }
            out[0] = b[i] / a[i][i];
            Some(out)
        }
        2 => {
            let (i, j) = (idx[0], idx[1]);
            let (a00, a01, a11) = (a[i][i], a[i][j], a[j][j]);
            let det = a00 * a11 - a01 * a01;
            if det <= 1e-18 * (a00 * a11).max(1e-30) {
                return None;
            }
            out[0] = (b[i] * a11 - b[j] * a01) / det;
            out[1] = (a00 * b[j] - a01 * b[i]) / det;
            Some(out)
        }
        3 => {
            let mut m = [[0.0f64; 4]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    m[r][c] = a[idx[r]][idx[c]];
                }
                m[r][3] = b[idx[r]];
            }
            let scale = (m[0][0] * m[1][1] * m[2][2]).max(1e-30);
            let mut det = 1.0;
            for col in 0..3 {
                let mut pivot = col;
                for r in (col + 1)..3 {
                    if m[r][col].abs() > m[pivot][col].abs() {
                        pivot = r;
                    }
                }
                if pivot != col {
                    m.swap(col, pivot);
                }
                let diag = m[col][col];
                if diag.abs() <= 1e-30 {
                    return None;
                }
                det *= diag.abs();
                for r in (col + 1)..3 {
                    let factor = m[r][col] / diag;
                    for c in col..4 {
                        m[r][c] -= factor * m[col][c];
                    }
                }
            }
            if det <= 1e-18 * scale {
                return None;
            }
            for r in (0..3).rev() {
                let mut rhs = m[r][3];
                for c in (r + 1)..3 {
                    rhs -= m[r][c] * out[c];
                }
                out[r] = rhs / m[r][r];
            }
            Some(out)
        }
        _ => None,
    }
}

const NO_PREFILL_MODEL: u32 = u32::MAX;

/// Hot per-graph metadata kept compact (32 bytes) inside `ActionCosts::entries`
/// so steady-state lookups stay L1-resident. Cold 9-sample replay windows and
/// `PrefillCostModel` strata live in parallel side arrays.
#[derive(Clone, Copy)]
struct Estimate {
    nanos: u64,
    observed_at_ns: u64,
    last_attempt_ns: u64,
    /// Index into `ActionCosts::prefill_models`, or `NO_PREFILL_MODEL` when absent.
    prefill_slot: u32,
    needs_refresh: bool,
}

#[derive(Clone, Copy, Default)]
struct ReplayTimes {
    ring: Ring9<u64>,
}

impl ReplayTimes {
    fn observe(&mut self, sample: u64, fresh: bool) -> u64 {
        if !fresh {
            self.ring.reset();
        }
        self.ring.push(sample);
        let (ordered, len) = self.ring.sorted_by(u64::cmp);
        let middle = len / 2;
        if len % 2 == 0 {
            ((u128::from(ordered[middle - 1]) + u128::from(ordered[middle]) + 1) / 2) as u64
        } else {
            ordered[middle]
        }
    }
}

impl Estimate {
    #[inline]
    fn fresh(&self, now_ns: u64, ttl_ns: u64) -> bool {
        self.nanos != 0 && !self.needs_refresh && now_ns.saturating_sub(self.observed_at_ns) < ttl_ns
    }
}

#[inline]
fn hash_key(key: &Key) -> u64 {
    let a = (key.batch as u64)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (key.tokens as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let b = (key.prefill as u64)
        .wrapping_mul(0x94d0_49bb_1331_11eb)
        ^ (key.packed as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    let c = (((key.drafts as u64) << 8) | kind_index(key.kind) as u64)
        .wrapping_mul(0x2545_f491_4f6c_dd1d);
    let mut h = a ^ b.rotate_left(21) ^ c.rotate_left(43);
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^ (h >> 33)
}

/// Outcome of inserting a unique key into [`KeyIndex`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KeyInsert {
    Inserted,
    Duplicate,
    Full,
}

/// Immutable tagged open-addressed power-of-two table mapping `Key -> entry index`.
/// Each non-zero bucket packs `(hash_tag_u32 << 32) | (entry_idx + 1)` with load <= 50%
/// so negative probes terminate in L1 without touching `entries`.
#[derive(Default)]
struct KeyIndex {
    buckets: Vec<u64>,
    mask: usize,
}

impl KeyIndex {
    fn with_expected_len(expected_len: usize) -> Self {
        if expected_len == 0 {
            return Self::default();
        }
        let cap = expected_len.saturating_mul(2).next_power_of_two().max(8);
        Self {
            buckets: vec![0u64; cap],
            mask: cap - 1,
        }
    }

    fn insert_unique(
        &mut self,
        key: Key,
        entry_idx: usize,
        entries: &[(Key, Estimate)],
    ) -> KeyInsert {
        let len = self.buckets.len();
        if len == 0 {
            return KeyInsert::Full;
        }
        debug_assert!(entry_idx < u32::MAX as usize);
        let h = hash_key(&key);
        let tag = h & 0xffff_ffff_0000_0000;
        let mut slot = (h as usize) & self.mask;
        for _ in 0..len {
            let word = self.buckets[slot];
            if word == 0 {
                self.buckets[slot] = tag | ((entry_idx as u64) + 1);
                return KeyInsert::Inserted;
            }
            if (word & 0xffff_ffff_0000_0000) == tag {
                let existing = (word as u32 - 1) as usize;
                if entries[existing].0 == key {
                    return KeyInsert::Duplicate;
                }
            }
            slot = (slot + 1) & self.mask;
        }
        KeyInsert::Full
    }

    #[inline]
    fn get(&self, key: &Key, entries: &[(Key, Estimate)]) -> Option<usize> {
        let len = self.buckets.len();
        if len == 0 {
            return None;
        }
        let h = hash_key(key);
        let tag = h & 0xffff_ffff_0000_0000;
        let mut slot = (h as usize) & self.mask;
        for _ in 0..len {
            let word = self.buckets[slot];
            if word == 0 {
                return None;
            }
            if (word & 0xffff_ffff_0000_0000) == tag {
                let idx = (word as u32 - 1) as usize;
                if entries[idx].0 == *key {
                    return Some(idx);
                }
            }
            slot = (slot + 1) & self.mask;
        }
        None
    }
}

#[derive(Clone, Copy)]
struct PrefillPeerRef {
    peer_cap: usize,
    entry_idx: u32,
    kind: GraphKind,
    packed: bool,
}

fn kind_index(kind: GraphKind) -> usize {
    match kind {
        GraphKind::Init => 0,
        GraphKind::Restore => 1,
        GraphKind::Snapshot => 2,
        GraphKind::Prefill => 3,
        GraphKind::TerminalPrefill => 4,
        GraphKind::ScoredPrefill => 5,
        GraphKind::Decode => 6,
        GraphKind::Speculative => 7,
        GraphKind::Mixed => 8,
        GraphKind::Resume => 9,
        GraphKind::Vision => 10,
    }
}

fn prefill_kind_slot(kind: GraphKind) -> Option<usize> {
    match kind {
        GraphKind::Prefill => Some(0),
        GraphKind::TerminalPrefill => Some(1),
        GraphKind::ScoredPrefill => Some(2),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct MixedContextSlope {
    batch: usize,
    width: usize,
    prefill: usize,
    slope: f64,
    observed_at_ns: u64,
}

/// Maximum consecutive active-age cold-seed completions without a usable GPU
/// timing sample before cold discovery falls back to natural fit (after
/// yielding once more to any eligible age-priced service lane).
const MAX_COLD_SEED_MISSES: u8 = 2;

#[derive(Clone, Copy, Default)]
struct ColdSeedState {
    backed_off: bool,
    consecutive_misses: u8,
}

impl ColdSeedState {
    fn arm(&mut self) {
        self.backed_off = true;
        self.consecutive_misses = self.consecutive_misses.saturating_add(1);
    }

    fn reset(&mut self) {
        self.backed_off = false;
        self.consecutive_misses = 0;
    }

    fn exhausted(self) -> bool {
        self.consecutive_misses >= MAX_COLD_SEED_MISSES
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct PrefillDiscoveryAvailability {
    pub has_measured_decode: bool,
    pub has_measured_ordinary_prefill: bool,
    pub has_measured_scored_prefill: bool,
    pub ordinary_cold_seed_backed_off: bool,
    pub scored_cold_seed_backed_off: bool,
    pub ordinary_cold_seed_exhausted: bool,
    pub scored_cold_seed_exhausted: bool,
    pub yield_backed_off_cold_seed: bool,
}

impl PrefillDiscoveryAvailability {
    pub fn has_measured_prefill_peer(self, kind: GraphKind) -> bool {
        match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill => self.has_measured_ordinary_prefill,
            GraphKind::ScoredPrefill => self.has_measured_scored_prefill,
            _ => false,
        }
    }

    pub fn cold_seed_backed_off(self, kind: GraphKind) -> bool {
        match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill => self.ordinary_cold_seed_backed_off,
            GraphKind::ScoredPrefill => self.scored_cold_seed_backed_off,
            _ => false,
        }
    }

    pub fn cold_seed_exhausted(self, kind: GraphKind) -> bool {
        match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill => self.ordinary_cold_seed_exhausted,
            GraphKind::ScoredPrefill => self.scored_cold_seed_exhausted,
            _ => false,
        }
    }
}

#[derive(Default)]
pub(super) struct ActionCosts {
    /// Hot `(Key, Estimate)` table (80 bytes/entry) kept L1-resident for queries.
    entries: Vec<(Key, Estimate)>,
    /// Cold 9-sample replay windows parallel to `entries`, touched only on writes/export/import.
    replays: Vec<ReplayTimes>,
    /// Compact side store for solo-prefill and mixed `PrefillCostModel` instances.
    prefill_models: Vec<PrefillCostModel>,
    index: KeyIndex,
    batches: [Vec<usize>; 11],
    /// Flattened `(max_batch + 1) * packed_round_stride` lookup table for packed speculative rounds.
    packed_round_durations: Vec<Option<u64>>,
    packed_round_stride: usize,
    /// Pre-sorted static peer slices built once in `prepared()` so interpolation and packed
    /// fallback binary-search + scan only matching peers instead of scanning all `entries`.
    ordinary_prefill_peers: Vec<PrefillPeerRef>,
    scored_prefill_peers: Vec<PrefillPeerRef>,
    packed_prefill_peers: Vec<PrefillPeerRef>,
    /// Entry indices for `Speculative` graphs with `packed != 0` in registration order.
    packed_spec_indices: Vec<u32>,
    /// Per-prefill-kind entry indices for solo prefill context-slope refreshes.
    prefill_slope_indices: [Vec<u32>; 3],
    /// Entry indices for `Mixed` (`prefill > 0`) context-slope refreshes.
    mixed_slope_indices: Vec<u32>,
    /// Entry indices for `Decode | Speculative` graphs used to recompute `min_decode_floor_ns`.
    decode_floor_indices: Vec<u32>,
    /// Per prefill kind, measured `(capacity, theta_2 / capacity, observed_at_ns)` peers
    /// sorted descending by `capacity` so unmeasured-at-deep-context smaller capacities can
    /// borrow KV-attention scaling from strictly larger fresh peers without extra lookups.
    prefill_context_slopes: [Vec<(usize, f64, u64)>; 3],
    /// Measured peers for `GraphKind::Mixed`, sorted descending by `prefill`.
    mixed_context_slopes: Vec<MixedContextSlope>,
    measured_decode_count: usize,
    measured_ordinary_prefill_count: usize,
    measured_packed_prefill_count: usize,
    measured_scored_prefill_count: usize,
    ordinary_cold_seed: ColdSeedState,
    scored_cold_seed: ColdSeedState,
    now_ns: u64,
    ttl_ns: u64,
    prefill_cost_gen: u64,
    decode_cost_gen: u64,
    snapshot_cost_gen: u64,
    min_decode_floor_ns: Option<u64>,
    next_prefill_slope_expiry_ns: u64,
    next_mixed_slope_expiry_ns: u64,
}

impl ActionCosts {
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn prefill_cost_gen(&self) -> u64 {
        self.prefill_cost_gen
    }

    #[inline]
    pub fn decode_cost_gen(&self) -> u64 {
        self.decode_cost_gen
    }

    #[inline]
    pub fn snapshot_cost_gen(&self) -> u64 {
        self.snapshot_cost_gen
    }

    #[inline]
    fn prefill_model(&self, estimate: &Estimate) -> Option<&PrefillCostModel> {
        (estimate.prefill_slot != NO_PREFILL_MODEL)
            .then(|| &self.prefill_models[estimate.prefill_slot as usize])
    }

    fn recompute_min_decode_floor(&self) -> Option<u64> {
        self.decode_floor_indices
            .iter()
            .filter_map(|&idx| {
                let ns = self.entries[idx as usize].1.nanos;
                (ns > 0).then_some(ns)
            })
            .min()
    }

    fn recompute_prefill_slope_expiry(&mut self) {
        self.next_prefill_slope_expiry_ns = self
            .prefill_context_slopes
            .iter()
            .flat_map(|list| list.iter())
            .filter(|&&(_, slope, observed_at_ns)| {
                slope > 0.0 && self.now_ns.saturating_sub(observed_at_ns) < self.ttl_ns
            })
            .map(|&(_, _, observed_at_ns)| observed_at_ns.saturating_add(self.ttl_ns))
            .min()
            .unwrap_or(u64::MAX);
    }

    fn recompute_mixed_slope_expiry(&mut self) {
        self.next_mixed_slope_expiry_ns = self
            .mixed_context_slopes
            .iter()
            .filter(|peer| {
                peer.slope > 0.0 && self.now_ns.saturating_sub(peer.observed_at_ns) < self.ttl_ns
            })
            .map(|peer| peer.observed_at_ns.saturating_add(self.ttl_ns))
            .min()
            .unwrap_or(u64::MAX);
    }

    fn recompute_slope_expiries(&mut self) {
        self.recompute_prefill_slope_expiry();
        self.recompute_mixed_slope_expiry();
    }

    fn note_cost_update(&mut self, key: Key, old_nanos: u64, new_nanos: u64, model_changed: bool) {
        match key.kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill => {
                if model_changed || old_nanos != new_nanos {
                    self.prefill_cost_gen = self.prefill_cost_gen.wrapping_add(1);
                }
            }
            GraphKind::Snapshot => {
                if old_nanos != new_nanos {
                    self.snapshot_cost_gen = self.snapshot_cost_gen.wrapping_add(1);
                    self.prefill_cost_gen = self.prefill_cost_gen.wrapping_add(1);
                }
            }
            GraphKind::Mixed => {
                if model_changed || old_nanos != new_nanos {
                    self.prefill_cost_gen = self.prefill_cost_gen.wrapping_add(1);
                    self.decode_cost_gen = self.decode_cost_gen.wrapping_add(1);
                }
            }
            GraphKind::Decode | GraphKind::Speculative => {
                if old_nanos != new_nanos {
                    self.decode_cost_gen = self.decode_cost_gen.wrapping_add(1);
                    let prev_min = self.min_decode_floor_ns;
                    let next_min = if new_nanos > 0 && prev_min.is_none_or(|m| new_nanos < m) {
                        Some(new_nanos)
                    } else if old_nanos > 0 && prev_min == Some(old_nanos) {
                        self.recompute_min_decode_floor()
                    } else {
                        prev_min
                    };
                    if next_min != prev_min {
                        self.min_decode_floor_ns = next_min;
                        self.prefill_cost_gen = self.prefill_cost_gen.wrapping_add(1);
                    }
                }
            }
            GraphKind::Resume => {
                if old_nanos != new_nanos {
                    self.decode_cost_gen = self.decode_cost_gen.wrapping_add(1);
                }
            }
            _ => {}
        }
    }

    #[cfg(test)]
    pub fn set_measured(&mut self, step: &ScheduledStep, nanos: u64) {
        let key = Key {
            drafts: step.draft_tokens,
            kind: step.kind,
            batch: step.batch_capacity,
            tokens: step.token_capacity,
            prefill: step.prefill_capacity(),
            packed: step.packed_token_capacity,
        };
        let idx = self
            .index
            .get(&key, &self.entries)
            .expect("measured key must exist in ActionCosts");
        let (old_nanos, model_changed) = {
            let estimate = &mut self.entries[idx].1;
            let prefill_slot = estimate.prefill_slot;
            let old = estimate.nanos;
            let old_pred = (prefill_slot != NO_PREFILL_MODEL)
                .then(|| self.prefill_models[prefill_slot as usize].predictor)
                .flatten();
            let was_fresh = estimate.fresh(self.now_ns, self.ttl_ns);
            estimate.nanos = nanos;
            self.replays[idx].observe(nanos, false);
            if prefill_slot != NO_PREFILL_MODEL {
                self.prefill_models[prefill_slot as usize].reset_with_full(nanos);
            }
            estimate.observed_at_ns = self.now_ns;
            estimate.needs_refresh = false;
            let new_pred = (prefill_slot != NO_PREFILL_MODEL)
                .then(|| self.prefill_models[prefill_slot as usize].predictor)
                .flatten();
            let pred_changed = match (old_pred, new_pred) {
                (Some(a), Some(b)) => !a.bit_eq(b),
                (None, None) => false,
                _ => true,
            };
            let slope_revived = !was_fresh
                && new_pred
                    .and_then(PrefillPredictor::context_slope_per_token)
                    .is_some();
            (old, pred_changed || slope_revived)
        };
        let was_measured = old_nanos > 0;
        let is_measured = nanos > 0;
        self.update_measured_counts(key, was_measured, is_measured);
        if is_measured {
            self.reset_cold_seed_for(key);
        }
        if key.kind == GraphKind::Speculative && key.packed != 0 && old_nanos != nanos {
            self.refresh_packed_durations_for_batch(key.batch);
        }
        if key.kind.is_prefill() && key.batch == 1 {
            if let Some(slot) = prefill_kind_slot(key.kind) {
                self.refresh_prefill_context_slopes_for_slot(slot);
            }
        } else if key.kind == GraphKind::Mixed && key.prefill > 0 {
            self.refresh_mixed_context_slopes();
        }
        self.note_cost_update(key, old_nanos, nanos, model_changed);
    }

    pub fn prepared(graphs: &[GraphDescriptor], token_capacity: usize) -> Result<Self> {
        if graphs.len() >= (1usize << 28) {
            return Err("prepared graph catalog exceeds indexable capacity".into());
        }
        let has_split_proposals = graphs.iter().any(GraphDescriptor::is_split_proposal);
        let (split_pairs, split_batch_widths) = if has_split_proposals {
            let mut split_proposals = std::collections::HashSet::new();
            let mut split_verifiers = std::collections::HashSet::new();
            for graph in graphs {
                let pair_key = (
                    graph.is_narrow(),
                    graph.sampling_mode,
                    graph.batch_capacity,
                    graph.token_capacity,
                    graph.draft_tokens,
                );
                if graph.is_split_proposal() {
                    split_proposals.insert(pair_key);
                } else if graph.kind == GraphKind::Speculative
                    && graph.token_capacity > 1
                    && graph.confidence_width == 0
                    && graph.draft_tokens > 0
                    && graph.packed_token_capacity > graph.batch_capacity
                {
                    split_verifiers.insert(pair_key);
                }
            }
            let pairs: std::collections::HashSet<_> = split_proposals
                .intersection(&split_verifiers)
                .copied()
                .collect();
            let widths: std::collections::HashSet<_> = pairs
                .iter()
                .map(|&(narrow, mode, batch, width, _)| (narrow, mode, batch, width))
                .collect();
            (Some(pairs), Some(widths))
        } else {
            (None, None)
        };

        let mut entries = Vec::with_capacity(graphs.len());
        let mut prefill_models = Vec::new();
        let mut index = KeyIndex::with_expected_len(graphs.len());
        let mut batches: [Vec<usize>; 11] = Default::default();
        let mut ordinary_prefill_peers = Vec::new();
        let mut scored_prefill_peers = Vec::new();
        let mut packed_prefill_peers = Vec::new();
        let mut packed_spec_indices = Vec::new();
        let mut prefill_slope_indices: [Vec<u32>; 3] = Default::default();
        let mut mixed_slope_indices = Vec::new();
        let mut decode_floor_indices = Vec::new();
        let mut max_batch = 0usize;

        for graph in graphs {
            if let (Some(pairs), Some(widths)) = (&split_pairs, &split_batch_widths) {
                let pair_key = (
                    graph.is_narrow(),
                    graph.sampling_mode,
                    graph.batch_capacity,
                    graph.token_capacity,
                    graph.draft_tokens,
                );
                if graph.is_split_proposal() && pairs.contains(&pair_key) {
                    continue;
                }
                let is_fused = graph.kind == GraphKind::Speculative
                    && graph.token_capacity > 1
                    && graph.confidence_width > 0
                    && !graph.is_split_proposal();
                if is_fused
                    && widths.contains(&(
                        graph.is_narrow(),
                        graph.sampling_mode,
                        graph.batch_capacity,
                        graph.token_capacity,
                    ))
                {
                    continue;
                }
            }
            let key = Key {
                drafts: graph.draft_tokens,
                kind: graph.kind,
                batch: graph.batch_capacity,
                tokens: graph.token_capacity,
                prefill: graph.prefill_capacity,
                packed: graph.packed_token_capacity,
            };
            let entry_idx = entries.len();
            match index.insert_unique(key, entry_idx, &entries) {
                KeyInsert::Inserted => {}
                KeyInsert::Duplicate => return Err("prepared graphs require unique shapes".into()),
                KeyInsert::Full => return Err("cost model key index capacity exhausted".into()),
            }
            let entry_u32 = entry_idx as u32;
            let prefill_slot = if key.kind.is_prefill() && key.batch == 1 {
                let slot = prefill_models.len() as u32;
                prefill_models.push(PrefillCostModel::new(key.tokens));
                if let Some(kind_slot) = prefill_kind_slot(key.kind) {
                    prefill_slope_indices[kind_slot].push(entry_u32);
                }
                slot
            } else if key.kind == GraphKind::Mixed && key.prefill > 0 {
                let slot = prefill_models.len() as u32;
                prefill_models.push(PrefillCostModel::new(key.prefill));
                mixed_slope_indices.push(entry_u32);
                slot
            } else {
                NO_PREFILL_MODEL
            };
            entries.push((
                key,
                Estimate {
                    nanos: 0,
                    observed_at_ns: 0,
                    last_attempt_ns: 0,
                    prefill_slot,
                    needs_refresh: false,
                },
            ));
            batches[kind_index(key.kind)].push(key.batch);
            max_batch = max_batch.max(key.batch);

            match key.kind {
                GraphKind::Decode | GraphKind::Speculative => {
                    decode_floor_indices.push(entry_u32);
                    if key.kind == GraphKind::Speculative && key.packed != 0 {
                        packed_spec_indices.push(entry_u32);
                    }
                }
                GraphKind::Prefill | GraphKind::TerminalPrefill => {
                    if key.batch == 1 {
                        ordinary_prefill_peers.push(PrefillPeerRef {
                            peer_cap: key.tokens,
                            entry_idx: entry_u32,
                            kind: key.kind,
                            packed: false,
                        });
                    } else if key.batch >= 2 && key.packed > 0 {
                        let peer = PrefillPeerRef {
                            peer_cap: key.packed,
                            entry_idx: entry_u32,
                            kind: key.kind,
                            packed: true,
                        };
                        ordinary_prefill_peers.push(peer);
                        packed_prefill_peers.push(peer);
                    }
                }
                GraphKind::ScoredPrefill if key.batch == 1 => {
                    scored_prefill_peers.push(PrefillPeerRef {
                        peer_cap: key.tokens,
                        entry_idx: entry_u32,
                        kind: key.kind,
                        packed: false,
                    });
                }
                _ => {}
            }
        }
        for list in &mut batches {
            list.sort_unstable();
            list.dedup();
        }
        ordinary_prefill_peers.sort_unstable_by_key(|p| (p.peer_cap, p.entry_idx));
        scored_prefill_peers.sort_unstable_by_key(|p| (p.peer_cap, p.entry_idx));
        packed_prefill_peers.sort_unstable_by_key(|p| (p.peer_cap, p.entry_idx));

        let replays = vec![ReplayTimes::default(); entries.len()];
        let packed_round_stride = token_capacity
            .checked_add(1)
            .ok_or("cost model token capacity overflow")?;
        let packed_round_cells = max_batch
            .checked_add(1)
            .and_then(|rows| rows.checked_mul(packed_round_stride))
            .ok_or("cost model packed round table dimensions overflow")?;
        let packed_round_durations = vec![None; packed_round_cells];
        let mut costs = Self {
            entries,
            replays,
            prefill_models,
            index,
            batches,
            packed_round_durations,
            packed_round_stride,
            ordinary_prefill_peers,
            scored_prefill_peers,
            packed_prefill_peers,
            packed_spec_indices,
            prefill_slope_indices,
            mixed_slope_indices,
            decode_floor_indices,
            ttl_ns: super::PolicyConfig::default().estimate_ttl_ns,
            next_prefill_slope_expiry_ns: u64::MAX,
            next_mixed_slope_expiry_ns: u64::MAX,
            ..Default::default()
        };
        costs.refresh_packed_durations();
        Ok(costs)
    }

    pub fn batches(&self, kind: GraphKind) -> &[usize] {
        &self.batches[kind_index(kind)]
    }

    pub fn advance_to(&mut self, now_ns: u64, ttl_ns: u64) {
        let ttl_changed = ttl_ns != self.ttl_ns;
        self.now_ns = now_ns;
        self.ttl_ns = ttl_ns;
        let prefill_expired = ttl_changed || now_ns >= self.next_prefill_slope_expiry_ns;
        let mixed_expired = ttl_changed || now_ns >= self.next_mixed_slope_expiry_ns;
        if prefill_expired || mixed_expired {
            if prefill_expired && self.prefill_context_slopes.iter().any(|l| !l.is_empty()) {
                self.prefill_cost_gen = self.prefill_cost_gen.wrapping_add(1);
            }
            if mixed_expired && !self.mixed_context_slopes.is_empty() {
                self.prefill_cost_gen = self.prefill_cost_gen.wrapping_add(1);
                self.decode_cost_gen = self.decode_cost_gen.wrapping_add(1);
            }
            self.recompute_slope_expiries();
        }
    }

    pub fn duration(&self, kind: GraphKind, batch: usize, tokens: usize) -> Option<u64> {
        self.shape_duration(kind, batch, tokens, 0)
    }

    pub fn packed_prefill_duration(
        &self,
        kind: GraphKind,
        batch: usize,
        width: usize,
        packed: usize,
    ) -> Option<u64> {
        self.duration_key(Key {
            drafts: 0,
            kind,
            batch,
            tokens: width,
            prefill: 0,
            packed,
        })
    }

    pub fn prefill_duration(
        &self,
        kind: GraphKind,
        capacity: usize,
        work: usize,
        start_position: u64,
    ) -> Option<u64> {
        self.prefill_entry(kind, capacity)
            .map(|predictor| predictor.map_or(0, |p| p.predict(work, start_position)))
    }

    pub fn prefill_entry(
        &self,
        kind: GraphKind,
        capacity: usize,
    ) -> Option<Option<PrefillPredictor>> {
        let key = Key {
            drafts: 0,
            kind,
            batch: 1,
            tokens: capacity,
            prefill: 0,
            packed: 0,
        };
        let estimate = self.entry(key)?;
        if estimate.nanos == 0 {
            return Some(None);
        }
        let mut predictor = self
            .prefill_model(estimate)
            .and_then(|model| model.predictor)
            .unwrap_or_else(|| PrefillPredictor::constant(capacity, estimate.nanos));
        if !predictor.has_deep_context()
            && let Some(theta2) = self.borrowed_prefill_context_slope(kind, capacity)
        {
            predictor = predictor.with_borrowed_context_slope(theta2);
        }
        Some(Some(predictor))
    }

    pub fn prefill_predictor(&self, kind: GraphKind, capacity: usize) -> Option<PrefillPredictor> {
        self.prefill_entry(kind, capacity).flatten()
    }

    /// Fallback constant-rate predictor for an unmeasured solo prefill capacity derived
    /// solely from already-measured packed prefill peers (`batch >= 2, packed > 0`).
    ///
    /// Returns `None` in O(1) when no packed prefill peer has been measured (leaving
    /// solo-prefill pricing and cold-start behavior untouched) or for `ScoredPrefill`.
    pub fn packed_prefill_predictor(
        &self,
        kind: GraphKind,
        capacity: usize,
    ) -> Option<PrefillPredictor> {
        if capacity == 0 || self.measured_packed_prefill_count == 0 {
            return None;
        }
        if !matches!(kind, GraphKind::Prefill | GraphKind::TerminalPrefill) {
            return None;
        }
        let better = |same_kind: bool, ns: u64, cur_same: bool, cur_ns: u64| {
            same_kind > cur_same || (same_kind == cur_same && ns < cur_ns)
        };
        let peers = &self.packed_prefill_peers;
        let mid_start = peers.partition_point(|p| p.peer_cap < capacity);
        let mut exact: Option<(bool, u64)> = None;
        let mut mid_end = mid_start;
        while mid_end < peers.len() && peers[mid_end].peer_cap == capacity {
            let p = peers[mid_end];
            mid_end += 1;
            let ns = self.entries[p.entry_idx as usize].1.nanos;
            if ns == 0 {
                continue;
            }
            let same_kind = p.kind == kind;
            if exact.is_none_or(|(cur_same, cur_ns)| better(same_kind, ns, cur_same, cur_ns)) {
                exact = Some((same_kind, ns));
            }
        }
        if let Some((_, t_exact)) = exact {
            return Some(PrefillPredictor::constant(capacity, t_exact.max(1)));
        }

        let mut hi: Option<(usize, bool, u64)> = None;
        for p in &peers[mid_end..] {
            if let Some((c_hi, _, _)) = hi
                && p.peer_cap > c_hi
            {
                break;
            }
            let ns = self.entries[p.entry_idx as usize].1.nanos;
            if ns == 0 {
                continue;
            }
            let same_kind = p.kind == kind;
            if hi.is_none_or(|(c, cur_same, cur_ns)| {
                p.peer_cap < c || (p.peer_cap == c && better(same_kind, ns, cur_same, cur_ns))
            }) {
                hi = Some((p.peer_cap, same_kind, ns));
            }
        }

        let mut lo: Option<(usize, bool, u64)> = None;
        for p in peers[..mid_start].iter().rev() {
            if let Some((c_lo, _, _)) = lo
                && p.peer_cap < c_lo
            {
                break;
            }
            let ns = self.entries[p.entry_idx as usize].1.nanos;
            if ns == 0 {
                continue;
            }
            let same_kind = p.kind == kind;
            if lo.is_none_or(|(c, cur_same, cur_ns)| {
                p.peer_cap > c || (p.peer_cap == c && better(same_kind, ns, cur_same, cur_ns))
            }) {
                lo = Some((p.peer_cap, same_kind, ns));
            }
        }

        let decode_floor = self.min_decode_floor_ns;
        let nanos = if let Some((c_hi, _, t_hi)) = hi {
            match lo {
                Some((c_lo, _, t_lo)) => {
                    if t_hi <= t_lo {
                        t_hi.max(1)
                    } else {
                        let span = (c_hi - c_lo) as u128;
                        let offset = (capacity - c_lo) as u128;
                        let interp = u128::from(t_lo) + (u128::from(t_hi - t_lo) * offset) / span;
                        (interp.min(u128::from(u64::MAX)) as u64).max(1)
                    }
                }
                None => {
                    if let Some(floor) = decode_floor {
                        let t_lo = floor.min(t_hi);
                        if t_hi <= t_lo {
                            t_hi.max(1)
                        } else {
                            let interp = u128::from(t_lo)
                                + (u128::from(t_hi - t_lo) * capacity as u128) / c_hi as u128;
                            (interp.min(u128::from(u64::MAX)) as u64).max(1)
                        }
                    } else {
                        let scaled = (u128::from(t_hi) * capacity as u128) / c_hi as u128;
                        (scaled.min(u128::from(u64::MAX)) as u64).max(1)
                    }
                }
            }
        } else if let Some((c_lo, _, t_lo)) = lo {
            let scaled = (u128::from(t_lo) * capacity as u128) / c_lo as u128;
            (scaled.min(u128::from(u64::MAX)) as u64).max(1)
        } else {
            return None;
        };
        Some(PrefillPredictor::constant(capacity, nanos))
    }

    /// Minimum positive measured `Decode` / `Speculative` duration across the active catalog,
    /// maintained incrementally in O(1) for lower-bound interpolation of unmeasured prefill shapes.
    #[inline]
    pub fn min_decode_floor_ns(&self) -> Option<u64> {
        self.min_decode_floor_ns
    }

    /// Copies positive measured rank-local maintenance durations (`Snapshot`, `Restore`, `Init`)
    /// from `source` into entries of `self` that are still unmeasured (`0`), so catalog swaps
    /// (for example Narrow <-> Wide DP-EP transitions) do not lose shared maintenance timings.
    #[cfg(feature = "server")]
    pub(crate) fn copy_missing_maintenance_from(&mut self, source: &Self) {
        for (src_idx, &(key, ref src)) in source.entries.iter().enumerate() {
            if src.nanos == 0
                || !matches!(
                    key.kind,
                    GraphKind::Snapshot | GraphKind::Restore | GraphKind::Init
                )
            {
                continue;
            }
            if let Some(dst_idx) = self.index.get(&key, &self.entries) {
                let dst = &mut self.entries[dst_idx].1;
                if dst.nanos == 0 {
                    dst.nanos = src.nanos;
                    self.replays[dst_idx] = source.replays[src_idx];
                    dst.observed_at_ns = src.observed_at_ns;
                    dst.last_attempt_ns = src.last_attempt_ns;
                    dst.needs_refresh = src.needs_refresh;
                    if key.kind == GraphKind::Snapshot {
                        self.snapshot_cost_gen = self.snapshot_cost_gen.wrapping_add(1);
                        self.prefill_cost_gen = self.prefill_cost_gen.wrapping_add(1);
                    }
                }
            }
        }
    }

    pub fn mixed_entry(
        &self,
        batch: usize,
        width: usize,
        prefill: usize,
    ) -> Option<Option<PrefillPredictor>> {
        let key = Key {
            drafts: 0,
            kind: GraphKind::Mixed,
            batch,
            tokens: width,
            prefill,
            packed: 0,
        };
        let estimate = self.entry(key)?;
        if estimate.nanos == 0 {
            return Some(None);
        }
        let mut predictor = self
            .prefill_model(estimate)
            .and_then(|model| model.predictor)
            .unwrap_or_else(|| PrefillPredictor::constant(prefill.max(1), estimate.nanos));
        if !predictor.has_deep_context()
            && let Some(theta2) = self.borrowed_mixed_context_slope(batch, width, prefill)
        {
            predictor = predictor.with_borrowed_context_slope(theta2);
        }
        Some(Some(predictor))
    }

    pub fn mixed_duration(
        &self,
        batch: usize,
        width: usize,
        prefill: usize,
        work: usize,
        start_position: u64,
    ) -> Option<u64> {
        self.mixed_entry(batch, width, prefill)
            .map(|predictor| predictor.map_or(0, |p| p.predict(work, start_position)))
    }

    fn update_measured_counts(&mut self, key: Key, was_measured: bool, is_measured: bool) {
        if was_measured == is_measured {
            return;
        }
        let is_packed_ordinary_prefill = matches!(
            key.kind,
            GraphKind::Prefill | GraphKind::TerminalPrefill
        ) && key.batch >= 2
            && key.packed > 0;
        let counter = match key.kind {
            GraphKind::Decode | GraphKind::Speculative => &mut self.measured_decode_count,
            GraphKind::Prefill | GraphKind::TerminalPrefill => {
                &mut self.measured_ordinary_prefill_count
            }
            GraphKind::ScoredPrefill if key.batch == 1 => &mut self.measured_scored_prefill_count,
            _ => return,
        };
        if is_measured {
            *counter += 1;
            if is_packed_ordinary_prefill {
                self.measured_packed_prefill_count += 1;
            }
        } else {
            *counter = counter.saturating_sub(1);
            if is_packed_ordinary_prefill {
                self.measured_packed_prefill_count =
                    self.measured_packed_prefill_count.saturating_sub(1);
            }
        }
    }

    fn reset_cold_seed_for(&mut self, key: Key) {
        match key.kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill => {
                self.ordinary_cold_seed.reset();
            }
            GraphKind::ScoredPrefill if key.batch == 1 => {
                self.scored_cold_seed.reset();
            }
            _ => {}
        }
    }

    /// Return decode and per-family pure-prefill measurement availability in
    /// O(1) time from incrementally maintained counts.
    pub fn prefill_discovery_availability(&self) -> PrefillDiscoveryAvailability {
        PrefillDiscoveryAvailability {
            has_measured_decode: self.measured_decode_count > 0,
            has_measured_ordinary_prefill: self.measured_ordinary_prefill_count > 0,
            has_measured_scored_prefill: self.measured_scored_prefill_count > 0,
            ordinary_cold_seed_backed_off: self.ordinary_cold_seed.backed_off,
            scored_cold_seed_backed_off: self.scored_cold_seed.backed_off,
            ordinary_cold_seed_exhausted: self.ordinary_cold_seed.exhausted(),
            scored_cold_seed_exhausted: self.scored_cold_seed.exhausted(),
            yield_backed_off_cold_seed: false,
        }
    }

    /// Arm cold-seed backoff for the family of `kind` after an active-age cold-seed
    /// prefill completes without producing a positive GPU timing sample.
    pub fn arm_cold_seed_backoff(&mut self, kind: GraphKind) {
        match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill => {
                self.ordinary_cold_seed.arm();
            }
            GraphKind::ScoredPrefill => {
                self.scored_cold_seed.arm();
            }
            _ => {}
        }
    }

    /// Clear any pending cold-seed backoff after a waiting age-priced lane
    /// (decode, speculative, resume, mixed with decode/speculative/resume, or
    /// terminal cleanup) completes. Preserves `consecutive_misses` until a
    /// positive prefill sample arrives so persistently missing timings escalate.
    pub fn clear_cold_seed_backoff(&mut self) {
        self.ordinary_cold_seed.backed_off = false;
        self.scored_cold_seed.backed_off = false;
    }

    /// Whether any full forward-pass decode graph (`Decode` or `Speculative`,
    /// excluding LM-head-only `Resume`) has a positive measured duration.
    #[cfg(test)]
    pub fn has_measured_decode(&self) -> bool {
        self.prefill_discovery_availability().has_measured_decode
    }

    /// Whether any pure-prefill peer of `kind` (`Prefill` / `TerminalPrefill`
    /// share solo and packed siblings; `ScoredPrefill` is isolated) has a
    /// positive measured duration.
    pub fn has_measured_prefill_peer(&self, kind: GraphKind) -> bool {
        self.prefill_discovery_availability().has_measured_prefill_peer(kind)
    }

    /// Positive duration estimate for an unmeasured solo pure-prefill capacity
    /// derived strictly from already-measured GPU durations: first a measured
    /// solo sibling (`Prefill` <-> `TerminalPrefill`) at the same capacity, else
    /// a measured equal-capacity peer, else linear interpolation between the
    /// nearest measured smaller peer (or the fastest measured decode step as a
    /// forward-pass floor) and the nearest measured strictly larger peer, else
    /// upward secant extrapolation from two smaller measured anchors (the two
    /// largest smaller peers, or the decode floor and the largest smaller peer)
    /// whenever the larger anchor is strictly slower. Returns `None` when no
    /// valid measured match, bracket, or upward secant exists.
    pub fn interpolated_prefill_duration(
        &self,
        kind: GraphKind,
        capacity: usize,
        work: usize,
        start_position: u64,
    ) -> Option<u64> {
        let sibling = match kind {
            GraphKind::Prefill => Some(GraphKind::TerminalPrefill),
            GraphKind::TerminalPrefill => Some(GraphKind::Prefill),
            GraphKind::ScoredPrefill => None,
            _ => return None,
        };
        if let Some(sib) = sibling
            && let Some(pred) = self.prefill_predictor(sib, capacity)
        {
            return Some(pred.predict(work, start_position).max(1));
        }
        self.interpolated_prefill_duration_impl(kind, capacity, start_position, false)
    }

    /// Positive duration estimate for an unmeasured packed multi-request
    /// prefill shape (`B >= 2`) with aggregate token capacity `packed`, derived
    /// from already-measured solo and packed pure-prefill peers (preferring
    /// packed peers on equal capacity ties) and the measured decode floor.
    pub fn interpolated_packed_prefill_duration(
        &self,
        kind: GraphKind,
        packed: usize,
        start_position: u64,
    ) -> Option<u64> {
        if !matches!(kind, GraphKind::Prefill | GraphKind::TerminalPrefill) {
            return None;
        }
        self.interpolated_prefill_duration_impl(kind, packed, start_position, true)
    }

    fn interpolated_prefill_duration_impl(
        &self,
        kind: GraphKind,
        capacity: usize,
        start_position: u64,
        target_packed: bool,
    ) -> Option<u64> {
        let peers = match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill => {
                if self.measured_ordinary_prefill_count == 0 {
                    return None;
                }
                &self.ordinary_prefill_peers
            }
            GraphKind::ScoredPrefill => {
                if self.measured_scored_prefill_count == 0 {
                    return None;
                }
                &self.scored_prefill_peers
            }
            _ => return None,
        };
        // Tie-break at equal token capacity prefers matching batch class (solo vs packed),
        // then matching GraphKind, then smaller full-capacity duration so results stay
        // independent of graph registration order.
        type Anchor = (usize, (bool, bool), u64);
        let better_rank = |rank: (bool, bool), ns: u64, cur_rank: (bool, bool), cur_ns: u64| {
            rank > cur_rank || (rank == cur_rank && ns < cur_ns)
        };
        let eval_full_ns = |p: PrefillPeerRef| -> Option<u64> {
            let estimate = &self.entries[p.entry_idx as usize].1;
            if estimate.nanos == 0 {
                return None;
            }
            let full_ns = if p.packed {
                estimate.nanos
            } else {
                let mut pred = self
                    .prefill_model(estimate)
                    .and_then(|model| model.predictor)
                    .unwrap_or_else(|| PrefillPredictor::constant(p.peer_cap, estimate.nanos));
                if !pred.has_deep_context()
                    && let Some(theta2) = self.borrowed_prefill_context_slope(p.kind, p.peer_cap)
                {
                    pred = pred.with_borrowed_context_slope(theta2);
                }
                pred.predict(p.peer_cap, start_position)
            };
            (full_ns != 0).then_some(full_ns)
        };

        let mid_start = peers.partition_point(|p| p.peer_cap < capacity);
        let mut exact: Option<((bool, bool), u64)> = None;
        let mut mid_end = mid_start;
        while mid_end < peers.len() && peers[mid_end].peer_cap == capacity {
            let p = peers[mid_end];
            mid_end += 1;
            let rank = (p.packed == target_packed, p.kind == kind);
            if exact.is_some_and(|(cur_rank, _)| cur_rank > rank) {
                continue;
            }
            let Some(full_ns) = eval_full_ns(p) else {
                continue;
            };
            if exact.is_none_or(|(cur_rank, cur_ns)| better_rank(rank, full_ns, cur_rank, cur_ns)) {
                exact = Some((rank, full_ns));
            }
        }
        if let Some((_, t_exact)) = exact {
            return Some(t_exact.max(1));
        }

        let mut hi: Option<Anchor> = None;
        for &p in &peers[mid_end..] {
            if let Some((c_hi, _, _)) = hi
                && p.peer_cap > c_hi
            {
                break;
            }
            let rank = (p.packed == target_packed, p.kind == kind);
            if hi.is_some_and(|(c, cur_rank, _)| p.peer_cap == c && cur_rank > rank) {
                continue;
            }
            let Some(full_ns) = eval_full_ns(p) else {
                continue;
            };
            if hi.is_none_or(|(c, cur_rank, cur_ns)| {
                p.peer_cap < c || (p.peer_cap == c && better_rank(rank, full_ns, cur_rank, cur_ns))
            }) {
                hi = Some((p.peer_cap, rank, full_ns));
            }
        }

        let need_lo_prev = hi.is_none();
        let mut lo: Option<Anchor> = None;
        let mut lo_prev: Option<Anchor> = None;
        for &p in peers[..mid_start].iter().rev() {
            let rank = (p.packed == target_packed, p.kind == kind);
            match lo {
                None => {
                    let Some(full_ns) = eval_full_ns(p) else {
                        continue;
                    };
                    lo = Some((p.peer_cap, rank, full_ns));
                }
                Some((lc, l_rank, l_ns)) if p.peer_cap == lc => {
                    if l_rank > rank {
                        continue;
                    }
                    let Some(full_ns) = eval_full_ns(p) else {
                        continue;
                    };
                    if better_rank(rank, full_ns, l_rank, l_ns) {
                        lo = Some((p.peer_cap, rank, full_ns));
                    }
                }
                Some(_) => {
                    if !need_lo_prev {
                        break;
                    }
                    if let Some((pc, p_rank, _)) = lo_prev {
                        if p.peer_cap < pc {
                            break;
                        }
                        if p.peer_cap == pc && p_rank > rank {
                            continue;
                        }
                    }
                    let Some(full_ns) = eval_full_ns(p) else {
                        continue;
                    };
                    if lo_prev.is_none_or(|(pc, p_rank, p_ns)| {
                        p.peer_cap > pc
                            || (p.peer_cap == pc && better_rank(rank, full_ns, p_rank, p_ns))
                    }) {
                        lo_prev = Some((p.peer_cap, rank, full_ns));
                    }
                }
            }
        }

        let decode_floor = self.min_decode_floor_ns;
        if let Some((c_hi, _, t_hi)) = hi {
            let (c_lo, t_lo) = match lo {
                Some((c, _, t)) => (c, t),
                None => (0, decode_floor?.min(t_hi)),
            };
            if t_hi <= t_lo {
                return Some(t_hi.max(1));
            }
            let span = (c_hi - c_lo) as u128;
            let offset = (capacity - c_lo) as u128;
            let interp = u128::from(t_lo) + (u128::from(t_hi - t_lo) * offset) / span;
            return Some((interp.min(u128::from(u64::MAX)) as u64).max(1));
        }
        let (c_lo, _, t_lo) = lo?;
        let (c_0, t_0) = match lo_prev {
            Some((c_prev, _, t_prev)) if t_lo > t_prev => (c_prev, t_prev),
            _ => {
                let floor = decode_floor?;
                if t_lo <= floor {
                    return None;
                }
                (0, floor)
            }
        };
        let span = (c_lo - c_0) as u128;
        let offset = (capacity - c_lo) as u128;
        let extrap = u128::from(t_lo) + (u128::from(t_lo - t_0) * offset) / span;
        Some((extrap.min(u128::from(u64::MAX)) as u64).max(1))
    }

    fn borrowed_prefill_context_slope(&self, kind: GraphKind, capacity: usize) -> Option<f64> {
        let slot = prefill_kind_slot(kind)?;
        self.prefill_context_slopes[slot]
            .iter()
            .find(|&&(peer_cap, slope, observed_at_ns)| {
                peer_cap > capacity
                    && slope > 0.0
                    && self.now_ns.saturating_sub(observed_at_ns) < self.ttl_ns
            })
            .map(|&(_, slope, _)| slope * capacity.max(1) as f64)
    }

    fn borrowed_mixed_context_slope(
        &self,
        batch: usize,
        width: usize,
        prefill: usize,
    ) -> Option<f64> {
        self.mixed_context_slopes
            .iter()
            .find(|peer| {
                peer.batch == batch
                    && peer.width == width
                    && peer.prefill > prefill
                    && peer.slope > 0.0
                    && self.now_ns.saturating_sub(peer.observed_at_ns) < self.ttl_ns
            })
            .map(|peer| peer.slope * prefill.max(1) as f64)
    }

    fn refresh_prefill_context_slopes_for_slot(&mut self, slot: usize) {
        self.prefill_context_slopes[slot].clear();
        for &idx in &self.prefill_slope_indices[slot] {
            let (key, ref estimate) = self.entries[idx as usize];
            if estimate.nanos == 0 || estimate.needs_refresh {
                continue;
            }
            let Some(slope) = self
                .prefill_model(estimate)
                .and_then(|model| model.predictor)
                .and_then(PrefillPredictor::context_slope_per_token)
            else {
                continue;
            };
            self.prefill_context_slopes[slot].push((key.tokens, slope, estimate.observed_at_ns));
        }
        self.prefill_context_slopes[slot].sort_unstable_by(|a, b| b.0.cmp(&a.0));
        self.recompute_prefill_slope_expiry();
    }

    fn refresh_mixed_context_slopes(&mut self) {
        self.mixed_context_slopes.clear();
        for &idx in &self.mixed_slope_indices {
            let (key, ref estimate) = self.entries[idx as usize];
            if estimate.nanos == 0 || estimate.needs_refresh {
                continue;
            }
            let Some(slope) = self
                .prefill_model(estimate)
                .and_then(|model| model.predictor)
                .and_then(PrefillPredictor::context_slope_per_token)
            else {
                continue;
            };
            self.mixed_context_slopes.push(MixedContextSlope {
                batch: key.batch,
                width: key.tokens,
                prefill: key.prefill,
                slope,
                observed_at_ns: estimate.observed_at_ns,
            });
        }
        self.mixed_context_slopes
            .sort_unstable_by(|a, b| b.prefill.cmp(&a.prefill));
        self.recompute_mixed_slope_expiry();
    }

    fn refresh_prefill_context_slopes(&mut self) {
        for slot in 0..self.prefill_context_slopes.len() {
            self.refresh_prefill_context_slopes_for_slot(slot);
        }
        self.refresh_mixed_context_slopes();
    }

    fn refresh_packed_durations(&mut self) {
        self.packed_round_durations.fill(None);
        let stride = self.packed_round_stride;
        if stride == 0 {
            return;
        }
        for &idx in &self.packed_spec_indices {
            let (key, ref estimate) = self.entries[idx as usize];
            let Some(row_start) = key.batch.checked_mul(stride) else {
                continue;
            };
            let Some(row) = self
                .packed_round_durations
                .get_mut(row_start..row_start + stride)
            else {
                continue;
            };
            let maximum = (key.drafts + 1).min(key.tokens).min(key.packed);
            let nanos = estimate.nanos;
            for duration in row.iter_mut().take(maximum + 1).skip(1) {
                *duration = min_measured_duration(*duration, nanos);
            }
        }
    }

    fn refresh_packed_durations_for_batch(&mut self, batch: usize) {
        let stride = self.packed_round_stride;
        if stride == 0 {
            return;
        }
        let Some(row_start) = batch.checked_mul(stride) else {
            return;
        };
        let Some(row) = self
            .packed_round_durations
            .get_mut(row_start..row_start + stride)
        else {
            return;
        };
        row.fill(None);
        for &idx in &self.packed_spec_indices {
            let (key, ref estimate) = self.entries[idx as usize];
            if key.batch != batch {
                continue;
            }
            let maximum = (key.drafts + 1).min(key.tokens).min(key.packed);
            let nanos = estimate.nanos;
            for duration in row.iter_mut().take(maximum + 1).skip(1) {
                *duration = min_measured_duration(*duration, nanos);
            }
        }
    }

    #[inline]
    pub fn packed_round_duration(&self, batch: usize, width: usize) -> Option<u64> {
        if width >= self.packed_round_stride {
            return None;
        }
        let idx = batch.checked_mul(self.packed_round_stride)?.checked_add(width)?;
        self.packed_round_durations.get(idx).copied().flatten()
    }

    pub fn packed_round_shapes(&self) -> impl Iterator<Item = PackedRoundShape> + '_ {
        self.packed_spec_indices.iter().map(|&idx| {
            let (key, ref estimate) = self.entries[idx as usize];
            PackedRoundShape {
                batch: key.batch,
                drafts: key.drafts,
                width: key.tokens,
                tokens: key.packed,
                nanos: estimate.nanos,
            }
        })
    }

    pub fn shape_duration(
        &self,
        kind: GraphKind,
        batch: usize,
        tokens: usize,
        prefill: usize,
    ) -> Option<u64> {
        self.exact_duration(kind, batch, tokens, prefill, 0)
    }

    fn exact_duration(&self, kind: GraphKind, batch: usize, tokens: usize, prefill: usize, packed: usize) -> Option<u64> {
        self.entry(Key {
            drafts: if kind == GraphKind::Speculative { tokens - 1 } else { 0 },
            kind,
            batch,
            tokens,
            prefill,
            packed: if kind == GraphKind::Speculative { batch * tokens } else { packed },
        })
        .map(|estimate| estimate.nanos)
    }

    pub fn duration_key(&self, key: Key) -> Option<u64> {
        self.entry(key).map(|estimate| estimate.nanos)
    }

    pub fn is_fresh(&self, key: Key) -> bool {
        self.entry(key).is_some_and(|estimate| estimate.fresh(self.now_ns, self.ttl_ns))
    }

    /// Returns the smallest declared batch with a positive measured duration,
    /// retaining measured estimates after `ttl_ns` expiry just like prefill costs.
    pub fn measured_duration(&self, kind: GraphKind, tokens: usize) -> Option<u64> {
        self.batches(kind).iter().find_map(|&batch| {
            let key = Key { drafts: 0, kind, batch, tokens, prefill: 0, packed: 0 };
            self.entry(key)
                .map(|estimate| estimate.nanos)
                .filter(|&nanos| nanos != 0)
        })
    }

    pub fn stale_keys(&self) -> impl Iterator<Item = Key> + '_ {
        self.entries.iter().filter(|(_, estimate)| estimate.nanos != 0
            && !estimate.fresh(self.now_ns, self.ttl_ns)).map(|(key, _)| *key)
    }

    pub fn refresh_order(&self, key: Key) -> u64 {
        self.entry(key).map_or(0, |estimate| estimate.observed_at_ns.max(estimate.last_attempt_ns))
    }

    pub fn record_attempt(&mut self, key: Key) {
        if let Some(index) = self.index.get(&key, &self.entries) {
            let estimate = &mut self.entries[index].1;
            estimate.last_attempt_ns = self.now_ns;
        }
    }

    pub fn observation(&self, key: Key) -> Option<(u64, Option<u64>, bool)> {
        self.entry(key).map(|estimate| (estimate.nanos,
            (estimate.nanos != 0).then_some(estimate.observed_at_ns),
            estimate.fresh(self.now_ns, self.ttl_ns)))
    }

    #[inline]
    fn entry(&self, key: Key) -> Option<&Estimate> {
        #[cfg(test)]
        ENTRY_LOOKUPS.set(ENTRY_LOOKUPS.get() + 1);
        self.index.get(&key, &self.entries).map(|index| &self.entries[index].1)
    }

    pub fn get(&self, step: &ScheduledStep) -> Option<u64> {
        if step.kind.is_prefill() && step.batch_capacity == 1 {
            if let Some(lane) = step.lanes.first() {
                return self.prefill_duration(
                    step.kind,
                    step.token_capacity,
                    lane.tokens,
                    lane.start_position,
                );
            }
        }
        if step.kind == GraphKind::Mixed {
            let (work, start_position) = step
                .mixed
                .as_ref()
                .and_then(|m| m.prefill_row)
                .and_then(|row| step.lanes.get(row))
                .map_or((0, 0), |lane| (lane.tokens, lane.start_position));
            return self.mixed_duration(
                step.batch_capacity,
                step.token_capacity,
                step.prefill_capacity(),
                work,
                start_position,
            );
        }
        self.duration_key(Key::from_step(step))
    }

    pub fn observe(&mut self, step: &ScheduledStep, timing: ExecutionTiming) {
        let sample = timing
            .gpu_ns
            .into_iter()
            .flatten()
            .max()
            .filter(|n| *n > 0)
            .map(|raw| raw.saturating_sub(timing.readiness.map_or(0, |intervals| intervals.wait_ns())))
            .filter(|&s| s > 0);
        let serviced_age_priced = match step.kind {
            GraphKind::Decode | GraphKind::Speculative | GraphKind::Resume => true,
            GraphKind::Mixed => (0..step.lanes.len()).any(|row| {
                matches!(
                    step.lane_kind(row),
                    GraphKind::Decode | GraphKind::Speculative | GraphKind::Resume
                )
            }),
            _ => false,
        };
        if serviced_age_priced {
            self.clear_cold_seed_backoff();
        }
        let Some(sample) = sample else {
            return;
        };
        let key = Key {
            drafts: step.draft_tokens,
            kind: step.kind,
            batch: step.batch_capacity,
            tokens: step.token_capacity,
            prefill: step.prefill_capacity(),
            packed: step.packed_token_capacity,
        };
        if let Some(index) = self.index.get(&key, &self.entries) {
            let (old_nanos, new_nanos, model_changed) = {
                let estimate = &mut self.entries[index].1;
                let prefill_slot = estimate.prefill_slot;
                let old = estimate.nanos;
                let old_pred = (prefill_slot != NO_PREFILL_MODEL)
                    .then(|| self.prefill_models[prefill_slot as usize].predictor)
                    .flatten();
                let fresh = estimate.fresh(self.now_ns, self.ttl_ns);
                if prefill_slot != NO_PREFILL_MODEL {
                    let (work, start_position) = if step.kind == GraphKind::Mixed {
                        if step.lanes.is_empty() {
                            (step.prefill_capacity(), 0)
                        } else {
                            step.mixed
                                .as_ref()
                                .and_then(|m| m.prefill_row)
                                .and_then(|row| step.lanes.get(row))
                                .map_or((0, 0), |lane| (lane.tokens, lane.start_position))
                        }
                    } else {
                        step.lanes
                            .first()
                            .map_or((step.token_capacity, 0), |lane| (lane.tokens, lane.start_position))
                    };
                    estimate.nanos = self.prefill_models[prefill_slot as usize]
                        .observe(sample, work, start_position, fresh);
                } else {
                    estimate.nanos = self.replays[index].observe(sample, fresh);
                }
                estimate.observed_at_ns = self.now_ns;
                estimate.needs_refresh = false;
                let new_pred = (prefill_slot != NO_PREFILL_MODEL)
                    .then(|| self.prefill_models[prefill_slot as usize].predictor)
                    .flatten();
                let pred_changed = match (old_pred, new_pred) {
                    (Some(a), Some(b)) => !a.bit_eq(b),
                    (None, None) => false,
                    _ => true,
                };
                let slope_revived = !fresh
                    && new_pred
                        .and_then(PrefillPredictor::context_slope_per_token)
                        .is_some();
                (old, estimate.nanos, pred_changed || slope_revived)
            };
            let was_measured = old_nanos > 0;
            let is_measured = new_nanos > 0;
            self.update_measured_counts(key, was_measured, is_measured);
            if is_measured {
                self.reset_cold_seed_for(key);
            }
            if key.kind == GraphKind::Speculative && key.packed != 0 && old_nanos != new_nanos {
                self.refresh_packed_durations_for_batch(key.batch);
            }
            if key.kind.is_prefill() && key.batch == 1 {
                if let Some(slot) = prefill_kind_slot(key.kind) {
                    self.refresh_prefill_context_slopes_for_slot(slot);
                }
            } else if key.kind == GraphKind::Mixed && key.prefill > 0 {
                self.refresh_mixed_context_slopes();
            }
            self.note_cost_update(key, old_nanos, new_nanos, model_changed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ActionCosts, ReplayTimes, ScheduledStep};
    use crate::execution::{GraphDescriptor, GraphKind, SamplingMode};

    #[test]
    fn isolated_slow_replay_does_not_displace_the_steady_cost() {
        let mut replays = ReplayTimes::default();
        for _ in 0..9 {
            assert_eq!(replays.observe(8_000_000, true), 8_000_000);
        }
        assert_eq!(replays.observe(16_000_000, true), 8_000_000);
        for _ in 0..9 {
            assert_eq!(replays.observe(8_000_000, true), 8_000_000);
        }
    }

    #[test]
    fn sustained_cost_changes_replace_the_window_and_staleness_resets_it() {
        let mut replays = ReplayTimes::default();
        for _ in 0..9 {
            replays.observe(8, true);
        }
        for _ in 0..4 {
            assert_eq!(replays.observe(16, true), 8);
        }
        assert_eq!(replays.observe(16, true), 16);
        assert_eq!(replays.observe(32, false), 32);
        assert_eq!(replays.observe(16, true), 24);
    }

    #[test]
    fn even_sample_median_does_not_overflow() {
        let mut replays = ReplayTimes::default();
        assert_eq!(replays.observe(u64::MAX, true), u64::MAX);
        assert_eq!(replays.observe(u64::MAX - 1, true), u64::MAX);
    }

    #[test]
    fn unmeasured_packed_sibling_does_not_zero_measured_round_duration() {
        let make = |name: &str, drafts, width, packed| GraphDescriptor {
            name: name.into(),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: drafts,
            draft_tokens: drafts,
            handle: 1,
            batch_capacity: 16,
            token_capacity: width,
            packed_token_capacity: packed,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let step_for = |drafts, width, packed| ScheduledStep {
            draft_tokens: drafts,
            kind: GraphKind::Speculative,
            batch_capacity: 16,
            token_capacity: width,
            packed_token_capacity: packed,
            mixed: None,
            lanes: vec![],
            requires_feedback: false,
        };
        let graphs = vec![
            make("b16w4p64", 3, 4, 64),
            make("b16w6p39", 5, 6, 39),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        assert_eq!(costs.packed_round_duration(16, 4), Some(0));
        // Measured first entry must not be zeroed by trailing unmeasured sibling.
        costs.set_measured(&step_for(3, 4, 64), 24_000_000);
        assert_eq!(costs.packed_round_duration(16, 4), Some(24_000_000));
        assert_eq!(costs.packed_round_duration(16, 6), Some(0));
        // Measuring a faster second sibling replaces the positive minimum.
        costs.set_measured(&step_for(5, 6, 39), 18_000_000);
        assert_eq!(costs.packed_round_duration(16, 4), Some(18_000_000));
        assert_eq!(costs.packed_round_duration(16, 6), Some(18_000_000));

        // Reverse order: unmeasured first entry must not block a measured sibling.
        let mut reversed = ActionCosts::prepared(&graphs, 8).unwrap();
        reversed.set_measured(&step_for(5, 6, 39), 18_000_000);
        assert_eq!(reversed.packed_round_duration(16, 4), Some(18_000_000));
        assert_eq!(reversed.packed_round_duration(16, 6), Some(18_000_000));
    }

    fn snapshot_fixture(batches: &[usize]) -> ActionCosts {
        let graphs: Vec<_> = batches
            .iter()
            .map(|&batch| GraphDescriptor {
                name: format!("snapshot-b{batch}"),
                kind: GraphKind::Snapshot,
                sampling_mode: SamplingMode::General,
                confidence_width: 0,
                draft_tokens: 0,
                handle: 1,
                batch_capacity: batch,
                token_capacity: 1,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
            })
            .collect();
        ActionCosts::prepared(&graphs, 1).unwrap()
    }

    fn snapshot_step(batch: usize) -> ScheduledStep {
        ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Snapshot,
            batch_capacity: batch,
            token_capacity: 1,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![],
            requires_feedback: false,
        }
    }

    #[test]
    fn measured_duration_uses_smallest_measured_batch_and_retains_after_ttl() {
        use crate::execution::ExecutionTiming;

        // Absent batch 1 falls back to batch 2.
        let mut b2_only = snapshot_fixture(&[2]);
        let step_b2 = snapshot_step(2);
        assert_eq!(b2_only.measured_duration(GraphKind::Snapshot, 1), None);
        b2_only.set_measured(&step_b2, 750_000);
        assert_eq!(
            b2_only.measured_duration(GraphKind::Snapshot, 1),
            Some(750_000)
        );

        // Multi-batch catalog falls back to a measured wider batch when batch 1 is
        // still unmeasured, prefers batch 1 once observed, retains after ttl expiry,
        // and resets its rolling window on the next observation after expiry.
        let mut costs = snapshot_fixture(&[1, 4]);
        let ttl = 30_000_000_000u64;
        costs.advance_to(0, ttl);
        assert_eq!(costs.measured_duration(GraphKind::Snapshot, 1), None);

        let step_b1 = snapshot_step(1);
        let step_b4 = snapshot_step(4);
        costs.set_measured(&step_b4, 900_000);
        assert_eq!(
            costs.measured_duration(GraphKind::Snapshot, 1),
            Some(900_000)
        );

        costs.set_measured(&step_b1, 400_000);
        assert_eq!(
            costs.measured_duration(GraphKind::Snapshot, 1),
            Some(400_000)
        );

        costs.advance_to(ttl, ttl);
        assert_eq!(
            costs.measured_duration(GraphKind::Snapshot, 1),
            Some(400_000)
        );

        let mut gpu_ns = [None; 16];
        gpu_ns[0] = Some(550_000);
        costs.observe(
            &step_b1,
            ExecutionTiming { gpu_ns, wall_ns: 550_000, queued: false, readiness: None },
        );
        assert_eq!(
            costs.measured_duration(GraphKind::Snapshot, 1),
            Some(550_000)
        );
    }

    #[test]
    fn prefill_cost_model_prevents_tail_poisoning_and_tracks_fill_and_context() {
        use crate::execution::ExecutionTiming;
        use crate::scheduler::{RequestHandle, ScheduledLane};

        let make_prefill = |name: &str, cap: usize| GraphDescriptor {
            name: name.into(),
            kind: GraphKind::Prefill,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 1,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let step_for = |cap: usize, tokens: usize, start_position: u64| ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Prefill,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 0, generation: 1 },
                start_position,
                tokens,
            }],
            requires_feedback: true,
        };
        let timing = |ns: u64| {
            let mut gpu_ns = [None; 16];
            gpu_ns[0] = Some(ns);
            ExecutionTiming {
                gpu_ns,
                wall_ns: ns,
                queued: false,
                readiness: None,
            }
        };

        let graphs = vec![make_prefill("p3584", 3584), make_prefill("p4096", 4096)];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        let ttl = 30_000_000_000u64;
        costs.advance_to(1_000_000_000, ttl);

        // Kimi K3.1 #485 scenario: 3584 full chunk takes 7.81 s, 4096 full chunk takes 1.76 s.
        costs.observe(&step_for(3584, 3584, 0), timing(7_810_000_000));
        costs.observe(&step_for(4096, 4096, 0), timing(1_760_000_000));

        // 100 consecutive 128-token tails at 1.51 s must NOT evict or poison the full-chunk cost.
        for _ in 0..100 {
            costs.observe(&step_for(3584, 128, 0), timing(1_510_000_000));
        }
        let tail_3584 = costs.prefill_duration(GraphKind::Prefill, 3584, 128, 0).unwrap();
        let mid_3584 = costs.prefill_duration(GraphKind::Prefill, 3584, 1792, 0).unwrap();
        let full_3584 = costs.prefill_duration(GraphKind::Prefill, 3584, 3584, 0).unwrap();
        let full_4096 = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 0).unwrap();
        assert!((tail_3584 as i64 - 1_510_000_000).abs() < 50_000_000, "tail={tail_3584}");
        assert!((mid_3584 as i64 - 4_547_000_000).abs() < 100_000_000, "mid={mid_3584}");
        assert!((full_3584 as i64 - 7_810_000_000).abs() < 50_000_000, "full={full_3584}");
        assert!(full_4096 < full_3584 / 4, "4096 ({full_4096}) must beat 3584 ({full_3584})");

        // Post-TTL reset with ONLY a single 128-token tail at 1.51 s: bounded upward
        // extrapolation must prevent 3584 full-chunk from looking cheaper than 4096 at 1.76 s
        // without exploding to an uncapped 28x (42.28 s) lockout cost.
        costs.advance_to(1_000_000_000 + ttl + 1, ttl);
        costs.observe(&step_for(3584, 128, 0), timing(1_510_000_000));
        assert_eq!(costs.prefill_duration(GraphKind::Prefill, 3584, 128, 0), Some(1_510_000_000));
        let guarded_full_3584 = costs.prefill_duration(GraphKind::Prefill, 3584, 3584, 0).unwrap();
        let expected_capped = 1_510_000_000 * 4;
        assert!(
            guarded_full_3584 >= expected_capped - 10_000_000
                && guarded_full_3584 <= expected_capped + 10_000_000,
            "single tail must be bounded at 4x upward extrapolation: guarded={guarded_full_3584}"
        );
        assert!(
            guarded_full_3584 > 1_760_000_000 * 3,
            "guarded 3584 ({guarded_full_3584}) must still not undercut 4096 at 1.76 s"
        );

        // Deep KV context scaling: 4096 full chunk at start=0 (100 ms) vs start=32768 (260 ms).
        costs.advance_to(1_000_000_000 + 2 * ttl + 2, ttl);
        costs.observe(&step_for(4096, 4096, 0), timing(100_000_000));
        costs.observe(&step_for(4096, 4096, 32768), timing(260_000_000));
        let shallow = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 0).unwrap();
        let mid_ctx = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 16384).unwrap();
        let deep = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 32768).unwrap();
        assert!((shallow as i64 - 100_000_000).abs() < 2_000_000, "shallow={shallow}");
        assert!((mid_ctx as i64 - 180_000_000).abs() < 2_000_000, "mid_ctx={mid_ctx}");
        assert!((deep as i64 - 260_000_000).abs() < 2_000_000, "deep={deep}");

        // Flat unmasked graph: partial and full chunks have identical runtime -> constant predictor.
        costs.advance_to(1_000_000_000 + 3 * ttl + 3, ttl);
        costs.observe(&step_for(4096, 4096, 0), timing(50_000_000));
        costs.observe(&step_for(4096, 128, 0), timing(50_000_000));
        let pred = costs.prefill_predictor(GraphKind::Prefill, 4096).unwrap();
        assert!(pred.is_constant());
        assert_eq!(pred.constant_ns(), Some(50_000_000));
    }

    #[test]
    fn smaller_prefill_borrows_larger_peer_context_slope_to_prevent_run1_ladder_drift() {
        use crate::execution::ExecutionTiming;
        use crate::scheduler::{RequestHandle, ScheduledLane};

        let make_prefill = |name: &str, cap: usize| GraphDescriptor {
            name: name.into(),
            kind: GraphKind::Prefill,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 1,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let step_for = |cap: usize, tokens: usize, start_position: u64| ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Prefill,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 0, generation: 1 },
                start_position,
                tokens,
            }],
            requires_feedback: true,
        };
        let timing = |ns: u64| {
            let mut gpu_ns = [None; 16];
            gpu_ns[0] = Some(ns);
            ExecutionTiming {
                gpu_ns,
                wall_ns: ns,
                queued: false,
                readiness: None,
            }
        };

        let graphs = vec![
            make_prefill("p4096", 4096),
            make_prefill("p7168", 7168),
            make_prefill("p8192", 8192),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        let ttl = 30_000_000_000u64;
        costs.advance_to(1_000_000_000, ttl);

        // At start_position = 0, larger capacities are cheaper per token (24.4 vs 25.1 vs 26.9 ns/tok).
        costs.observe(&step_for(4096, 4096, 0), timing(110_000_000));
        costs.observe(&step_for(7168, 7168, 0), timing(180_000_000));
        costs.observe(&step_for(8192, 8192, 0), timing(200_000_000));

        // On Run 1 at 64k context, 8192 slows down by +80 ms (10 ms per 8k history).
        // 4096 and 7168 have never run at deep context yet.
        costs.observe(&step_for(8192, 8192, 65_536), timing(280_000_000));

        // At start_position = 0, borrowing must leave shallow costs untouched.
        assert_eq!(costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 0), Some(110_000_000));
        assert_eq!(costs.prefill_duration(GraphKind::Prefill, 7168, 7168, 0), Some(180_000_000));

        // At start_position = 98304, 4096 and 7168 borrow 8192's per-token KV slope, so
        // 8192 stays strictly cheaper per token (no Run-1 ladder drift onto stale 0k smaller shapes).
        let ns_8192 = costs.prefill_duration(GraphKind::Prefill, 8192, 8192, 98_304).unwrap();
        let ns_7168 = costs.prefill_duration(GraphKind::Prefill, 7168, 7168, 98_304).unwrap();
        let ns_4096 = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 98_304).unwrap();
        assert!(
            u128::from(ns_8192) * 7168 < u128::from(ns_7168) * 8192,
            "8192 ({ns_8192}) must beat 7168 ({ns_7168}) per token at 96k"
        );
        assert!(
            u128::from(ns_8192) * 4096 < u128::from(ns_4096) * 8192,
            "8192 ({ns_8192}) must beat 4096 ({ns_4096}) per token at 96k"
        );

        // Once 4096 observes its own deep-context runtime, it uses its own fit rather than borrowing.
        costs.observe(&step_for(4096, 4096, 65_536), timing(120_000_000));
        let own_4096 = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 65_536).unwrap();
        assert!((own_4096 as i64 - 120_000_000).abs() < 2_000_000, "own_4096={own_4096}");
    }

    fn make_test_graph(name: &str, kind: GraphKind, batch: usize, cap: usize) -> GraphDescriptor {
        GraphDescriptor {
            name: name.into(),
            kind,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 1,
            batch_capacity: batch,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        }
    }

    fn make_test_step(kind: GraphKind, batch: usize, cap: usize, tokens: usize) -> ScheduledStep {
        use crate::scheduler::{RequestHandle, ScheduledLane};

        ScheduledStep {
            draft_tokens: 0,
            kind,
            batch_capacity: batch,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 0, generation: 1 },
                start_position: 0,
                tokens,
            }],
            requires_feedback: true,
        }
    }

    fn make_test_timing(ns: u64) -> crate::execution::ExecutionTiming {
        let mut gpu_ns = [None; 16];
        gpu_ns[0] = Some(ns);
        crate::execution::ExecutionTiming { gpu_ns, wall_ns: ns, queued: false, readiness: None }
    }

    #[test]
    fn interpolated_prefill_duration_uses_sibling_or_measured_peers() {

        let graphs = vec![
            make_test_graph("p2048", GraphKind::Prefill, 1, 2048),
            make_test_graph("p4096", GraphKind::Prefill, 1, 4096),
            make_test_graph("p16384", GraphKind::Prefill, 1, 16384),
            make_test_graph("t2048", GraphKind::TerminalPrefill, 1, 2048),
            make_test_graph("d1", GraphKind::Decode, 1, 1),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        costs.advance_to(1_000_000_000, 30_000_000_000);

        // No measured peer or decode floor yet -> None.
        assert_eq!(costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0), None);

        // Measure 16384 (1302 ms) and decode floor (18 ms).
        costs.observe(&make_test_step(GraphKind::Prefill, 1, 16384, 16384), make_test_timing(1_302_000_000));
        assert_eq!(costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0), None);
        costs.observe(&make_test_step(GraphKind::Decode, 1, 1, 1), make_test_timing(18_000_000));
        let est_4k = costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0).unwrap();
        let expected_4k = 18_000_000 + (1_302_000_000 - 18_000_000) / 4;
        assert_eq!(est_4k, expected_4k);
        // Strictly lower throughput than 16384 so solo zero-age prefill still prefers 16384.
        assert!(u128::from(est_4k) * 16384 > u128::from(1_302_000_000u64) * 4096);

        // Measuring sibling TerminalPrefill(2048) (240 ms) supplies both direct sibling fallback
        // for Prefill(2048) and a tighter lower peer for Prefill(4096).
        costs.observe(&make_test_step(GraphKind::TerminalPrefill, 1, 2048, 2048), make_test_timing(240_000_000));
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::Prefill, 2048, 2048, 0),
            Some(240_000_000)
        );
        let est_4k_peer = costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0).unwrap();
        let expected_4k_peer = 240_000_000 + (1_302_000_000 - 240_000_000) * 2048 / 14336;
        assert_eq!(est_4k_peer, expected_4k_peer);
    }

    #[test]
    fn interpolated_prefill_duration_is_order_independent_for_same_kind_and_sibling() {
        let build = |prefill_first: bool, with_lo: bool| -> ActionCosts {
            let mut graphs = vec![
                make_test_graph("p4096", GraphKind::Prefill, 1, 4096),
                make_test_graph("t4096", GraphKind::TerminalPrefill, 1, 4096),
                make_test_graph("d1", GraphKind::Decode, 1, 1),
            ];
            if prefill_first {
                graphs.push(make_test_graph("p2048", GraphKind::Prefill, 1, 2048));
                graphs.push(make_test_graph("t2048", GraphKind::TerminalPrefill, 1, 2048));
                graphs.push(make_test_graph("p16384", GraphKind::Prefill, 1, 16384));
                graphs.push(make_test_graph("t16384", GraphKind::TerminalPrefill, 1, 16384));
            } else {
                graphs.push(make_test_graph("t2048", GraphKind::TerminalPrefill, 1, 2048));
                graphs.push(make_test_graph("p2048", GraphKind::Prefill, 1, 2048));
                graphs.push(make_test_graph("t16384", GraphKind::TerminalPrefill, 1, 16384));
                graphs.push(make_test_graph("p16384", GraphKind::Prefill, 1, 16384));
            }
            let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
            costs.advance_to(1_000_000_000, 30_000_000_000);
            costs.observe(&make_test_step(GraphKind::Decode, 1, 1, 1), make_test_timing(18_000_000));
            costs.observe(&make_test_step(GraphKind::Prefill, 1, 16384, 16384), make_test_timing(1_312_000_000));
            costs.observe(
                &make_test_step(GraphKind::TerminalPrefill, 1, 16384, 16384),
                make_test_timing(1_200_000_000),
            );
            if with_lo {
                costs.observe(&make_test_step(GraphKind::Prefill, 1, 2048, 2048), make_test_timing(250_000_000));
                costs.observe(
                    &make_test_step(GraphKind::TerminalPrefill, 1, 2048, 2048),
                    make_test_timing(210_000_000),
                );
            }
            costs
        };

        // Upper peer only (decode floor): same-kind must strictly beat faster sibling regardless
        // of GraphDescriptor registration order.
        let pf_no_lo = build(true, false);
        let tf_no_lo = build(false, false);
        assert_eq!(
            pf_no_lo.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(341_500_000)
        );
        assert_eq!(
            pf_no_lo.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            tf_no_lo.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0)
        );
        assert_eq!(
            pf_no_lo.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0),
            Some(313_500_000)
        );
        assert_eq!(
            pf_no_lo.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0),
            tf_no_lo.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0)
        );

        // Both lower and upper peers present with faster siblings at both boundaries.
        let pf_with_lo = build(true, true);
        let tf_with_lo = build(false, true);
        let expected_p = 250_000_000 + (1_312_000_000 - 250_000_000) * 2048 / 14336;
        let expected_t = 210_000_000 + (1_200_000_000 - 210_000_000) * 2048 / 14336;
        assert_eq!(
            pf_with_lo.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(expected_p)
        );
        assert_eq!(
            pf_with_lo.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            tf_with_lo.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0)
        );
        assert_eq!(
            pf_with_lo.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0),
            Some(expected_t)
        );
        assert_eq!(
            pf_with_lo.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0),
            tf_with_lo.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0)
        );
    }

    #[test]
    fn interpolated_prefill_duration_isolates_scored_prefill_and_clamps_non_monotonic_timings() {
        // ScoredPrefill must never borrow same-capacity or peer timings from Prefill/TerminalPrefill.
        let scored_graphs = vec![
            make_test_graph("p2048", GraphKind::Prefill, 1, 2048),
            make_test_graph("t2048", GraphKind::TerminalPrefill, 1, 2048),
            make_test_graph("p16384", GraphKind::Prefill, 1, 16384),
            make_test_graph("t16384", GraphKind::TerminalPrefill, 1, 16384),
            make_test_graph("s2048", GraphKind::ScoredPrefill, 1, 2048),
            make_test_graph("s4096", GraphKind::ScoredPrefill, 1, 4096),
            make_test_graph("s16384", GraphKind::ScoredPrefill, 1, 16384),
            make_test_graph("d1", GraphKind::Decode, 1, 1),
        ];
        let mut costs = ActionCosts::prepared(&scored_graphs, 1).unwrap();
        costs.advance_to(1_000_000_000, 30_000_000_000);
        costs.observe(&make_test_step(GraphKind::Decode, 1, 1, 1), make_test_timing(18_000_000));
        costs.observe(&make_test_step(GraphKind::Prefill, 1, 2048, 2048), make_test_timing(200_000_000));
        costs.observe(&make_test_step(GraphKind::TerminalPrefill, 1, 2048, 2048), make_test_timing(210_000_000));
        costs.observe(&make_test_step(GraphKind::Prefill, 1, 16384, 16384), make_test_timing(1_300_000_000));
        costs.observe(&make_test_step(GraphKind::TerminalPrefill, 1, 16384, 16384), make_test_timing(1_310_000_000));
        assert_eq!(costs.interpolated_prefill_duration(GraphKind::ScoredPrefill, 2048, 2048, 0), None);
        assert_eq!(costs.interpolated_prefill_duration(GraphKind::ScoredPrefill, 4096, 4096, 0), None);

        // Once ScoredPrefill(16384) is measured, ScoredPrefill(4096) interpolates from Decode floor
        // to ScoredPrefill(16384) without borrowing Prefill(2048) as a lower peer.
        costs.observe(&make_test_step(GraphKind::ScoredPrefill, 1, 16384, 16384), make_test_timing(1_600_000_000));
        let expected_scored = 18_000_000 + (1_600_000_000 - 18_000_000) * 4096 / 16384;
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::ScoredPrefill, 4096, 4096, 0),
            Some(expected_scored)
        );

        // Non-monotonic peer timings (t_hi < t_lo and t_hi == t_lo) clamp safely to t_hi.
        let mono_graphs = vec![
            make_test_graph("p2048", GraphKind::Prefill, 1, 2048),
            make_test_graph("p4096", GraphKind::Prefill, 1, 4096),
            make_test_graph("p16384", GraphKind::Prefill, 1, 16384),
            make_test_graph("d1", GraphKind::Decode, 1, 1),
        ];
        let mut inverted = ActionCosts::prepared(&mono_graphs, 1).unwrap();
        inverted.advance_to(1_000_000_000, 30_000_000_000);
        inverted.observe(&make_test_step(GraphKind::Prefill, 1, 2048, 2048), make_test_timing(500_000_000));
        inverted.observe(&make_test_step(GraphKind::Prefill, 1, 16384, 16384), make_test_timing(300_000_000));
        assert_eq!(
            inverted.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(300_000_000)
        );

        let mut equal_peers = ActionCosts::prepared(&mono_graphs, 1).unwrap();
        equal_peers.advance_to(1_000_000_000, 30_000_000_000);
        equal_peers.observe(&make_test_step(GraphKind::Prefill, 1, 2048, 2048), make_test_timing(300_000_000));
        equal_peers.observe(&make_test_step(GraphKind::Prefill, 1, 16384, 16384), make_test_timing(300_000_000));
        assert_eq!(
            equal_peers.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(300_000_000)
        );

        // Decode floor exceeding t_hi clamps cleanly to t_hi without underflow.
        let mut high_floor = ActionCosts::prepared(&mono_graphs, 1).unwrap();
        high_floor.advance_to(1_000_000_000, 30_000_000_000);
        high_floor.observe(&make_test_step(GraphKind::Decode, 1, 1, 1), make_test_timing(400_000_000));
        high_floor.observe(&make_test_step(GraphKind::Prefill, 1, 16384, 16384), make_test_timing(250_000_000));
        assert_eq!(
            high_floor.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(250_000_000)
        );
    }

    #[test]
    fn interpolated_prefill_duration_excludes_resume_from_decode_floor() {
        let graphs = vec![
            make_test_graph("p128", GraphKind::Prefill, 1, 128),
            make_test_graph("p16384", GraphKind::Prefill, 1, 16384),
            make_test_graph("r1", GraphKind::Resume, 1, 1),
            make_test_graph("d1", GraphKind::Decode, 1, 1),
            make_test_graph("s1", GraphKind::Speculative, 1, 2),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        costs.advance_to(1_000_000_000, 30_000_000_000);
        costs.observe(&make_test_step(GraphKind::Prefill, 1, 16384, 16384), make_test_timing(225_000_000));
        costs.observe(&make_test_step(GraphKind::Resume, 1, 1, 1), make_test_timing(500_000));

        // Resume runs only vocabulary projection and sampling; it must not supply a forward-pass floor.
        assert_eq!(costs.interpolated_prefill_duration(GraphKind::Prefill, 128, 128, 0), None);

        // Once Decode is measured, interpolation uses the Decode floor rather than Resume.
        costs.observe(&make_test_step(GraphKind::Decode, 1, 1, 1), make_test_timing(18_000_000));
        let expected_decode = 18_000_000 + (225_000_000 - 18_000_000) * 128 / 16384;
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::Prefill, 128, 128, 0),
            Some(expected_decode)
        );

        // Speculative steps also represent full forward passes and participate in the floor.
        costs.observe(&make_test_step(GraphKind::Speculative, 1, 2, 2), make_test_timing(15_000_000));
        let expected_spec = 15_000_000 + (225_000_000 - 15_000_000) * 128 / 16384;
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::Prefill, 128, 128, 0),
            Some(expected_spec)
        );
    }

    #[test]
    fn mixed_cost_model_tracks_zero_fill_partial_fill_deep_context_and_peer_slope() {
        use crate::scheduler::{MixedStep, RequestHandle, ScheduledLane};

        let make_mixed = |name: &str, batch: usize, width: usize, prefill: usize| GraphDescriptor {
            name: name.into(),
            kind: GraphKind::Mixed,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 1,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: 0,
            prefill_capacity: prefill,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let mixed_step = |batch: usize,
                          width: usize,
                          prefill: usize,
                          prompt: Option<(usize, u64)>| ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Mixed,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: 0,
            mixed: Some(MixedStep {
                prefill_capacity: prefill,
                prefill_row: prompt.map(|_| 0),
                speculative: width > 1,
            }),
            lanes: match prompt {
                Some((tokens, start_position)) => vec![
                    ScheduledLane {
                        request: RequestHandle { slot: 0, generation: 1 },
                        start_position,
                        tokens,
                    },
                    ScheduledLane {
                        request: RequestHandle { slot: 1, generation: 1 },
                        start_position: 128,
                        tokens: width,
                    },
                ],
                None => vec![ScheduledLane {
                    request: RequestHandle { slot: 1, generation: 1 },
                    start_position: 128,
                    tokens: width,
                }],
            },
            requires_feedback: true,
        };

        let graphs = vec![
            make_mixed("m4-1-512", 4, 1, 512),
            make_mixed("m4-1-2048", 4, 1, 2048),
            make_mixed("m2-1-512", 2, 1, 512),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        let ttl = 30_000_000_000u64;
        costs.advance_to(1_000_000_000, ttl);

        // Observe decode-only (work=0, 15 ms), full shallow prefill (2048 @ 0, 95 ms),
        // and deep-context full prefill (2048 @ 32768, 175 ms).
        costs.observe(&mixed_step(4, 1, 2048, None), make_test_timing(15_000_000));
        costs.observe(&mixed_step(4, 1, 2048, Some((2048, 0))), make_test_timing(95_000_000));
        costs.observe(&mixed_step(4, 1, 2048, Some((2048, 32_768))), make_test_timing(175_000_000));

        // 50 consecutive decode-only or short-tail steps must not poison full-chunk predictions.
        for _ in 0..50 {
            costs.observe(&mixed_step(4, 1, 2048, None), make_test_timing(15_000_000));
            costs.observe(&mixed_step(4, 1, 2048, Some((256, 0))), make_test_timing(25_000_000));
        }
        let decode_only = costs.mixed_duration(4, 1, 2048, 0, 0).unwrap();
        let quarter_fill = costs.mixed_duration(4, 1, 2048, 512, 0).unwrap();
        let full_shallow = costs.mixed_duration(4, 1, 2048, 2048, 0).unwrap();
        let full_mid_ctx = costs.mixed_duration(4, 1, 2048, 2048, 16_384).unwrap();
        let full_deep = costs.mixed_duration(4, 1, 2048, 2048, 32_768).unwrap();
        assert!((decode_only as i64 - 15_000_000).abs() < 2_000_000, "decode_only={decode_only}");
        assert!((quarter_fill as i64 - 35_000_000).abs() < 3_000_000, "quarter={quarter_fill}");
        assert!((full_shallow as i64 - 95_000_000).abs() < 3_000_000, "shallow={full_shallow}");
        assert!((full_mid_ctx as i64 - 135_000_000).abs() < 3_000_000, "mid={full_mid_ctx}");
        assert!((full_deep as i64 - 175_000_000).abs() < 3_000_000, "deep={full_deep}");

        // ActionCosts::get routes Mixed steps through (work, start_position).
        assert_eq!(costs.get(&mixed_step(4, 1, 2048, None)), Some(decode_only));
        assert_eq!(costs.get(&mixed_step(4, 1, 2048, Some((2048, 32_768)))), Some(full_deep));

        // Smaller same-(batch, width) Mixed peer borrows per-token KV-context slope from 2048,
        // while a different-batch peer (batch=2) does not cross-borrow.
        costs.observe(&mixed_step(4, 1, 512, Some((512, 0))), make_test_timing(35_000_000));
        costs.observe(&mixed_step(2, 1, 512, Some((512, 0))), make_test_timing(30_000_000));
        let borrowed_512 = costs.mixed_duration(4, 1, 512, 512, 32_768).unwrap();
        let isolated_b2 = costs.mixed_duration(2, 1, 512, 512, 32_768).unwrap();
        assert!(
            (borrowed_512 as i64 - 55_000_000).abs() < 3_000_000,
            "same-(B,W) peer must borrow 20ms KV slope at 32k: {borrowed_512}"
        );
        assert_eq!(isolated_b2, 30_000_000, "different batch must not borrow slope");

        // Super-linear fill without a work==0 sample (NNLS clamps theta_0 = 0) must fall back
        // to t_at_umin for work==0 instead of returning 1 ns.
        costs.advance_to(1_000_000_000 + ttl + 1, ttl);
        costs.observe(&mixed_step(2, 1, 512, Some((128, 0))), make_test_timing(20_000_000));
        costs.observe(&mixed_step(2, 1, 512, Some((512, 0))), make_test_timing(90_000_000));
        let safe_zero = costs.mixed_duration(2, 1, 512, 0, 0).unwrap();
        assert!(
            safe_zero >= 20_000_000,
            "zero-intercept fit must not extrapolate work==0 below t_at_umin: {safe_zero}"
        );

        // Barely sub-linear positive-fill observations without a zero_fill sample fit a tiny
        // positive theta[0]; predict(0, 0) must still return t_at_umin rather than collapsing to 1 ns.
        costs.advance_to(1_000_000_000 + 2 * ttl + 2, ttl);
        costs.observe(&mixed_step(2, 1, 512, Some((128, 0))), make_test_timing(20_000_000));
        costs.observe(&mixed_step(2, 1, 512, Some((512, 0))), make_test_timing(79_999_999));
        let guarded_zero = costs.mixed_duration(2, 1, 512, 0, 0).unwrap();
        assert_eq!(
            guarded_zero, 20_000_000,
            "barely sub-linear positive-fill points without zero_fill must not collapse work==0"
        );

        // Post-TTL zero_fill-only observations must price decode-only (work==0) accurately while
        // leaving positive-fill queries unmeasured (0 ns, non-constant) until a positive-fill step
        // executes, so full-chunk prefills are never under-priced at decode_ns.
        costs.advance_to(1_000_000_000 + 3 * ttl + 3, ttl);
        costs.observe(&mixed_step(4, 1, 2048, None), make_test_timing(15_000_000));
        let zero_only_pred = costs.mixed_entry(4, 1, 2048).flatten().unwrap();
        assert_eq!(zero_only_pred.constant_ns(), None);
        assert!(!zero_only_pred.has_positive_fill());
        assert_eq!(costs.mixed_duration(4, 1, 2048, 0, 0), Some(15_000_000));
        assert_eq!(costs.mixed_duration(4, 1, 2048, 2048, 0), Some(0));
        assert_eq!(costs.mixed_duration(4, 1, 2048, 2048, 32_768), Some(0));

        // Adding a single narrow positive tail (u=0.0625) on top of zero_fill must still apply
        // the bounded 4x upward floor over positive-fill strata (64 ms vs 31 ms raw NNLS).
        costs.observe(&mixed_step(4, 1, 2048, Some((128, 0))), make_test_timing(16_000_000));
        let guarded_with_zero = costs.mixed_duration(4, 1, 2048, 2048, 0).unwrap();
        assert_eq!(guarded_with_zero, 64_000_000);

        // Post-TTL single narrow positive tail (no zero_fill) applies bounded 4x upward floor.
        costs.advance_to(1_000_000_000 + 4 * ttl + 4, ttl);
        costs.observe(&mixed_step(4, 1, 2048, Some((128, 0))), make_test_timing(20_000_000));
        let guarded = costs.mixed_duration(4, 1, 2048, 2048, 0).unwrap();
        assert_eq!(guarded, 80_000_000);
    }

    #[test]
    fn interpolated_prefill_duration_extrapolates_upward_from_smaller_peers_or_decode_floor() {
        const MS: u64 = 1_000_000;
        let graphs = vec![
            make_test_graph("d2", GraphKind::Decode, 2, 1),
            make_test_graph("r1", GraphKind::Resume, 1, 1),
            make_test_graph("p128", GraphKind::Prefill, 1, 128),
            make_test_graph("p256", GraphKind::Prefill, 1, 256),
            make_test_graph("p512", GraphKind::Prefill, 1, 512),
            make_test_graph("p4096", GraphKind::Prefill, 1, 4096),
            make_test_graph("t4096", GraphKind::TerminalPrefill, 1, 4096),
            make_test_graph("s256", GraphKind::ScoredPrefill, 1, 256),
            make_test_graph("s4096", GraphKind::ScoredPrefill, 1, 4096),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        costs.advance_to(1_000_000_000, 30_000_000_000);
        costs.observe(&make_test_step(GraphKind::Decode, 2, 1, 1), make_test_timing(45 * MS));
        costs.observe(&make_test_step(GraphKind::Resume, 1, 1, 1), make_test_timing(500_000));
        costs.observe(&make_test_step(GraphKind::Prefill, 1, 256, 256), make_test_timing(145 * MS));

        assert!(costs.has_measured_decode());
        assert!(costs.has_measured_prefill_peer(GraphKind::Prefill));
        assert!(costs.has_measured_prefill_peer(GraphKind::TerminalPrefill));
        assert!(!costs.has_measured_prefill_peer(GraphKind::ScoredPrefill));

        // Upward secant from (0, decode_floor=45ms) through (256, 145ms):
        // slope = 100ms / 256 tok -> 512 => 245ms, 4096 => 1645ms (including TerminalPrefill sibling).
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::Prefill, 512, 512, 0),
            Some(245 * MS)
        );
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(1645 * MS)
        );
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0),
            Some(1645 * MS)
        );
        // ScoredPrefill remains isolated from Prefill/TerminalPrefill peers.
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::ScoredPrefill, 4096, 4096, 0),
            None
        );

        // Two smaller measured peers (lo_prev=128 @ 95ms, lo=256 @ 155ms) take precedence over decode_floor:
        // slope = 60ms / 128 tok -> 512 => 155 + 60 * 2 = 275ms.
        let mut two_peers = ActionCosts::prepared(&graphs, 1).unwrap();
        two_peers.advance_to(1_000_000_000, 30_000_000_000);
        two_peers.observe(&make_test_step(GraphKind::Decode, 2, 1, 1), make_test_timing(45 * MS));
        two_peers.observe(&make_test_step(GraphKind::Prefill, 1, 128, 128), make_test_timing(95 * MS));
        two_peers.observe(&make_test_step(GraphKind::Prefill, 1, 256, 256), make_test_timing(155 * MS));
        assert_eq!(
            two_peers.interpolated_prefill_duration(GraphKind::Prefill, 512, 512, 0),
            Some(275 * MS)
        );

        // Non-monotonic smaller peers (t_lo <= t_prev) fall back to decode_floor when t_lo > decode_floor.
        let mut non_mono = ActionCosts::prepared(&graphs, 1).unwrap();
        non_mono.advance_to(1_000_000_000, 30_000_000_000);
        non_mono.observe(&make_test_step(GraphKind::Decode, 2, 1, 1), make_test_timing(45 * MS));
        non_mono.observe(&make_test_step(GraphKind::Prefill, 1, 128, 128), make_test_timing(200 * MS));
        non_mono.observe(&make_test_step(GraphKind::Prefill, 1, 256, 256), make_test_timing(145 * MS));
        assert_eq!(
            non_mono.interpolated_prefill_duration(GraphKind::Prefill, 512, 512, 0),
            Some(245 * MS)
        );

        // When t_lo <= decode_floor and no strictly increasing smaller peer exists, return None
        // so fast/synthetic catalogs are never trapped on a tiny bucket.
        let below_graphs = vec![
            make_test_graph("d1", GraphKind::Decode, 1, 1),
            make_test_graph("p64", GraphKind::Prefill, 1, 64),
            make_test_graph("p4096", GraphKind::Prefill, 1, 4096),
        ];
        let mut below_floor = ActionCosts::prepared(&below_graphs, 1).unwrap();
        below_floor.advance_to(1_000_000_000, 30_000_000_000);
        below_floor.observe(&make_test_step(GraphKind::Decode, 1, 1, 1), make_test_timing(15 * MS));
        below_floor.observe(&make_test_step(GraphKind::Prefill, 1, 64, 64), make_test_timing(3 * MS));
        assert_eq!(
            below_floor.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            None
        );

        // Resume-only does not satisfy has_measured_decode or provide an upward floor.
        let resume_graphs = vec![
            make_test_graph("r1", GraphKind::Resume, 1, 1),
            make_test_graph("p256", GraphKind::Prefill, 1, 256),
            make_test_graph("p4096", GraphKind::Prefill, 1, 4096),
        ];
        let mut resume_only = ActionCosts::prepared(&resume_graphs, 1).unwrap();
        resume_only.advance_to(1_000_000_000, 30_000_000_000);
        resume_only.observe(&make_test_step(GraphKind::Resume, 1, 1, 1), make_test_timing(500_000));
        resume_only.observe(&make_test_step(GraphKind::Prefill, 1, 256, 256), make_test_timing(145 * MS));
        assert!(!resume_only.has_measured_decode());
        assert_eq!(
            resume_only.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            None
        );

        // Extreme durations clamp cleanly to u64::MAX without overflow.
        let mut extreme = ActionCosts::prepared(&below_graphs, 1).unwrap();
        extreme.advance_to(1_000_000_000, 30_000_000_000);
        extreme.observe(&make_test_step(GraphKind::Decode, 1, 1, 1), make_test_timing(1));
        extreme.observe(&make_test_step(GraphKind::Prefill, 1, 64, 64), make_test_timing(u64::MAX / 2));
        assert_eq!(
            extreme.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(u64::MAX)
        );
    }

    #[test]
    fn interpolated_prefill_duration_upward_extrapolation_is_order_independent() {
        const MS: u64 = 1_000_000;
        let specs = [
            ("d1", GraphKind::Decode, 1usize, 1usize, Some(20 * MS)),
            ("p128", GraphKind::Prefill, 1, 128, Some(60 * MS)),
            ("p256", GraphKind::Prefill, 1, 256, Some(110 * MS)),
            ("t256", GraphKind::TerminalPrefill, 1, 256, Some(125 * MS)),
            ("p512", GraphKind::Prefill, 1, 512, Some(230 * MS)),
            ("t512", GraphKind::TerminalPrefill, 1, 512, Some(245 * MS)),
            ("p4096", GraphKind::Prefill, 1, 4096, None),
            ("t4096", GraphKind::TerminalPrefill, 1, 4096, None),
        ];
        let orderings: [[usize; 8]; 4] = [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [7, 6, 5, 4, 3, 2, 1, 0],
            [5, 3, 1, 4, 2, 0, 6, 7],
            [2, 5, 1, 3, 4, 0, 7, 6],
        ];
        for perm in orderings {
            let graphs: Vec<_> = perm
                .iter()
                .map(|&i| {
                    let (name, kind, b, tok, _) = specs[i];
                    make_test_graph(name, kind, b, tok)
                })
                .collect();
            let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
            costs.advance_to(1_000_000_000, 30_000_000_000);
            for &i in &perm {
                let (_, kind, b, tok, dur) = specs[i];
                if let Some(ns) = dur {
                    costs.observe(&make_test_step(kind, b, tok, tok), make_test_timing(ns));
                }
            }
            assert_eq!(
                costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
                Some(1910 * MS),
                "Prefill(4096) upward extrapolation depended on registration order {perm:?}"
            );
            assert_eq!(
                costs.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0),
                Some(1925 * MS),
                "TerminalPrefill(4096) upward extrapolation depended on registration order {perm:?}"
            );
        }
    }

    #[test]
    fn interpolated_packed_prefill_duration_interpolates_extrapolates_and_prefers_packed_peers() {
        const MS: u64 = 1_000_000;
        let make_packed = |name: &str, kind: GraphKind, batch: usize, width: usize, packed: usize| {
            let mut g = make_test_graph(name, kind, batch, width);
            g.packed_token_capacity = packed;
            g
        };
        let make_packed_step = |kind: GraphKind, batch: usize, width: usize, packed: usize| {
            let mut step = make_test_step(kind, batch, width, packed);
            step.packed_token_capacity = packed;
            step
        };
        let graphs = vec![
            make_test_graph("d2", GraphKind::Decode, 2, 1),
            make_test_graph("p256", GraphKind::Prefill, 1, 256),
            make_test_graph("p1024", GraphKind::Prefill, 1, 1024),
            make_packed("tp-b4-w128-p512", GraphKind::TerminalPrefill, 4, 128, 512),
            make_packed("tp-b8-w128-p1024", GraphKind::TerminalPrefill, 8, 128, 1024),
            make_packed("tp-b16-w128-p1024", GraphKind::TerminalPrefill, 16, 128, 1024),
            make_packed("tp-b16-w128-p2048", GraphKind::TerminalPrefill, 16, 128, 2048),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        costs.advance_to(1_000_000_000, 30_000_000_000);
        costs.observe(&make_test_step(GraphKind::Decode, 2, 1, 1), make_test_timing(45 * MS));
        costs.observe(&make_test_step(GraphKind::Prefill, 1, 256, 256), make_test_timing(145 * MS));

        // Upward secant from (0, decode=45ms) through solo Prefill(256)=145ms:
        // slope = 100ms / 256 tok -> packed 512 => 245ms, packed 2048 => 845ms.
        assert_eq!(
            costs.interpolated_packed_prefill_duration(GraphKind::TerminalPrefill, 512, 0),
            Some(245 * MS)
        );
        assert_eq!(
            costs.interpolated_packed_prefill_duration(GraphKind::TerminalPrefill, 2048, 0),
            Some(845 * MS)
        );

        // Once packed (4, 128, 512) is measured at 265ms and solo Prefill(1024) at 465ms:
        // - packed 1024 matches exact capacity solo Prefill(1024) = 465ms.
        // - once packed (8, 128, 1024) is measured at 485ms, packed 1024 prefers the packed peer
        //   over solo Prefill(1024), and packed 2048 extrapolates from packed 512 (265ms) and
        //   packed 1024 (485ms) -> 485 + 220 * 2 = 925ms.
        costs.observe(
            &make_packed_step(GraphKind::TerminalPrefill, 4, 128, 512),
            make_test_timing(265 * MS),
        );
        costs.observe(&make_test_step(GraphKind::Prefill, 1, 1024, 1024), make_test_timing(465 * MS));
        assert_eq!(
            costs.interpolated_packed_prefill_duration(GraphKind::TerminalPrefill, 1024, 0),
            Some(465 * MS)
        );
        costs.observe(
            &make_packed_step(GraphKind::TerminalPrefill, 8, 128, 1024),
            make_test_timing(485 * MS),
        );
        assert_eq!(
            costs.interpolated_packed_prefill_duration(GraphKind::TerminalPrefill, 1024, 0),
            Some(485 * MS)
        );
        assert_eq!(
            costs.interpolated_packed_prefill_duration(GraphKind::TerminalPrefill, 2048, 0),
            Some(925 * MS)
        );
        // Solo query at 2048 still prefers solo Prefill(1024) (465ms) over packed (485ms) on equal capacity.
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::Prefill, 2048, 2048, 0),
            Some(865 * MS)
        );
    }

    #[test]
    fn prefill_discovery_availability_tracks_measured_counts_across_transitions() {
        let mut packed_graph = make_test_graph("packed_512", GraphKind::TerminalPrefill, 4, 128);
        packed_graph.packed_token_capacity = 512;
        let graphs = vec![
            make_test_graph("decode_b1", GraphKind::Decode, 1, 1),
            make_test_graph("spec_b1", GraphKind::Speculative, 1, 4),
            make_test_graph("resume_b1", GraphKind::Resume, 1, 1),
            make_test_graph("prefill_256", GraphKind::Prefill, 1, 256),
            make_test_graph("tprefill_256", GraphKind::TerminalPrefill, 1, 256),
            make_test_graph("scored_256", GraphKind::ScoredPrefill, 1, 256),
            packed_graph,
        ];
        let mut costs = ActionCosts::prepared(&graphs, 256).unwrap();
        let dec = make_test_step(GraphKind::Decode, 1, 1, 1);
        let spec = make_test_step(GraphKind::Speculative, 1, 4, 4);
        let res = make_test_step(GraphKind::Resume, 1, 1, 1);
        let pref = make_test_step(GraphKind::Prefill, 1, 256, 256);
        let tpref = make_test_step(GraphKind::TerminalPrefill, 1, 256, 256);
        let scored = make_test_step(GraphKind::ScoredPrefill, 1, 256, 256);
        let mut packed_step = make_test_step(GraphKind::TerminalPrefill, 4, 128, 512);
        packed_step.packed_token_capacity = 512;

        let a0 = costs.prefill_discovery_availability();
        assert!(!a0.has_measured_decode);
        assert!(!a0.has_measured_ordinary_prefill);
        assert!(!a0.has_measured_scored_prefill);

        // Resume never counts toward decode availability.
        costs.set_measured(&res, 1_000_000);
        assert!(!costs.prefill_discovery_availability().has_measured_decode);

        // 0 -> >0 -> >0 must not double-count; clearing one of two keeps decode true until both clear.
        costs.set_measured(&dec, 2_000_000);
        costs.set_measured(&dec, 3_000_000);
        costs.set_measured(&spec, 4_000_000);
        assert!(costs.prefill_discovery_availability().has_measured_decode);
        costs.set_measured(&dec, 0);
        assert!(costs.prefill_discovery_availability().has_measured_decode);
        costs.set_measured(&spec, 0);
        assert!(!costs.prefill_discovery_availability().has_measured_decode);

        // Ordinary prefill (solo and packed Prefill | TerminalPrefill) stays isolated from ScoredPrefill.
        costs.set_measured(&pref, 5_000_000);
        costs.set_measured(&tpref, 6_000_000);
        costs.set_measured(&packed_step, 8_000_000);
        let a1 = costs.prefill_discovery_availability();
        assert!(a1.has_measured_ordinary_prefill);
        assert!(!a1.has_measured_scored_prefill);
        costs.set_measured(&pref, 0);
        costs.set_measured(&tpref, 0);
        assert!(costs.prefill_discovery_availability().has_measured_ordinary_prefill);
        costs.set_measured(&packed_step, 0);
        assert!(!costs.prefill_discovery_availability().has_measured_ordinary_prefill);

        costs.set_measured(&scored, 7_000_000);
        let a2 = costs.prefill_discovery_availability();
        assert!(!a2.has_measured_ordinary_prefill);
        assert!(a2.has_measured_scored_prefill);
        costs.set_measured(&scored, 0);
        assert!(!costs.prefill_discovery_availability().has_measured_scored_prefill);
    }

    #[test]
    fn packed_prefill_predictor_interpolates_extrapolates_and_isolates_scored_prefill() {
        let mut p512_g = make_test_graph("packed_512", GraphKind::Prefill, 4, 512);
        p512_g.packed_token_capacity = 512;
        let mut p2048_g = make_test_graph("packed_2048", GraphKind::Prefill, 4, 2048);
        p2048_g.packed_token_capacity = 2048;
        let graphs = vec![
            make_test_graph("decode_b1", GraphKind::Decode, 1, 1),
            p512_g,
            p2048_g,
            make_test_graph("scored_512", GraphKind::ScoredPrefill, 1, 512),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 256).unwrap();
        let dec = make_test_step(GraphKind::Decode, 1, 1, 1);
        let mut p512 = make_test_step(GraphKind::Prefill, 4, 512, 512);
        p512.packed_token_capacity = 512;
        let mut p2048 = make_test_step(GraphKind::Prefill, 4, 2048, 2048);
        p2048.packed_token_capacity = 2048;

        costs.set_measured(&dec, 2_000_000);
        assert!(costs.packed_prefill_predictor(GraphKind::Prefill, 1024).is_none());

        // Single packed measurement: linear extrapolation below and above anchor.
        costs.set_measured(&p512, 10_000_000);
        let below = costs.packed_prefill_predictor(GraphKind::Prefill, 256).unwrap();
        assert_eq!(below.predict(256, 0), 6_000_000);
        let above = costs.packed_prefill_predictor(GraphKind::Prefill, 1024).unwrap();
        assert_eq!(above.predict(1024, 0), 20_000_000);
        // ScoredPrefill remains isolated from ordinary packed prefill measurements.
        assert!(costs.packed_prefill_predictor(GraphKind::ScoredPrefill, 512).is_none());

        // Two packed measurements: linear interpolation between 512 (10ms) and 2048 (40ms).
        costs.set_measured(&p2048, 40_000_000);
        let mid = costs.packed_prefill_predictor(GraphKind::TerminalPrefill, 1280).unwrap();
        assert_eq!(mid.predict(1280, 0), 25_000_000);
    }

    #[cfg(feature = "server")]
    #[test]
    fn copy_missing_maintenance_from_preserves_replay_window_for_outlier_rejection() {
        let graphs = vec![make_test_graph("snap_b1", GraphKind::Snapshot, 1, 1)];
        let mut src = ActionCosts::prepared(&graphs, 256).unwrap();
        let mut dst = ActionCosts::prepared(&graphs, 256).unwrap();
        let step = make_test_step(GraphKind::Snapshot, 1, 1, 1);
        let timing_of = |ns: u64| {
            let mut t = super::ExecutionTiming::default();
            t.gpu_ns[0] = Some(ns);
            t.wall_ns = ns;
            t
        };
        // Populate 5 steady 1ms samples in src's 9-sample replay window.
        for _ in 0..5 {
            src.observe(&step, timing_of(1_000_000));
        }
        dst.copy_missing_maintenance_from(&src);
        assert_eq!(dst.duration(GraphKind::Snapshot, 1, 1), Some(1_000_000));
        // A single slow 50ms outlier right after catalog swap must not replace the 1ms median.
        dst.observe(&step, timing_of(50_000_000));
        assert_eq!(
            dst.duration(GraphKind::Snapshot, 1, 1),
            Some(1_000_000),
            "copied ReplayTimes window must reject single post-swap outlier"
        );
    }

    #[test]
    fn cost_generations_track_updates_and_slope_ttl_expiry() {
        let graphs = vec![
            make_test_graph("restore_b1", GraphKind::Restore, 1, 1),
            make_test_graph("snap_b1", GraphKind::Snapshot, 1, 1),
            make_test_graph("decode_b1", GraphKind::Decode, 1, 1),
            make_test_graph("prefill_512", GraphKind::Prefill, 1, 512),
            make_test_graph("prefill_2048", GraphKind::Prefill, 1, 2048),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        let ttl = 10_000_000_000u64;
        costs.advance_to(1_000_000_000, ttl);
        let timing_of = |ns: u64| {
            let mut t = super::ExecutionTiming::default();
            t.gpu_ns[0] = Some(ns);
            t.wall_ns = ns;
            t
        };

        let g0 = (
            costs.prefill_cost_gen(),
            costs.decode_cost_gen(),
            costs.snapshot_cost_gen(),
        );
        // Restore observation must not bump prefill, decode, or snapshot generations.
        let restore = make_test_step(GraphKind::Restore, 1, 1, 1);
        costs.observe(&restore, timing_of(70_000));
        assert_eq!(
            (
                costs.prefill_cost_gen(),
                costs.decode_cost_gen(),
                costs.snapshot_cost_gen()
            ),
            g0
        );

        // Snapshot observation bumps snapshot + prefill generations (checkpoint copy cost).
        let snap = make_test_step(GraphKind::Snapshot, 1, 1, 1);
        costs.observe(&snap, timing_of(500_000));
        assert!(costs.snapshot_cost_gen() > g0.2);
        assert!(costs.prefill_cost_gen() > g0.0);
        assert_eq!(costs.decode_cost_gen(), g0.1);

        // Decode floor change bumps decode + prefill generations; repeated identical median does not.
        let g1 = (costs.prefill_cost_gen(), costs.decode_cost_gen());
        let dec = make_test_step(GraphKind::Decode, 1, 1, 1);
        costs.observe(&dec, timing_of(2_000_000));
        assert!(costs.decode_cost_gen() > g1.1);
        assert!(costs.prefill_cost_gen() > g1.0);
        let g2 = (costs.prefill_cost_gen(), costs.decode_cost_gen());
        costs.observe(&dec, timing_of(2_000_000));
        assert_eq!((costs.prefill_cost_gen(), costs.decode_cost_gen()), g2);

        // Prefill observations with a deep-context slope: unchanged predictor keeps prefill_cost_gen
        // stable, while advancing past TTL expires the borrowed slope and bumps prefill_cost_gen.
        let mut p_shallow = make_test_step(GraphKind::Prefill, 1, 2048, 2048);
        p_shallow.lanes[0].start_position = 0;
        let mut p_deep = make_test_step(GraphKind::Prefill, 1, 2048, 2048);
        p_deep.lanes[0].start_position = 65_536;
        costs.observe(&p_shallow, timing_of(10_000_000));
        costs.observe(&p_deep, timing_of(25_000_000));
        let gp_before = costs.prefill_cost_gen();
        // Repeat exact same deep observation -> median unchanged -> prefill_cost_gen unchanged.
        costs.observe(&p_deep, timing_of(25_000_000));
        assert_eq!(costs.prefill_cost_gen(), gp_before);
        // Advance clock past TTL -> borrowed context slope expires -> prefill_cost_gen bumps.
        costs.advance_to(1_000_000_000 + ttl + 1, ttl);
        assert!(costs.prefill_cost_gen() > gp_before);
    }

    #[test]
    fn hot_estimate_layout_stays_compact() {
        assert!(
            std::mem::size_of::<super::Estimate>() <= 32,
            "Estimate grew beyond 32 bytes: {}",
            std::mem::size_of::<super::Estimate>()
        );
        assert!(
            std::mem::size_of::<(super::Key, super::Estimate)>() <= 80,
            "(Key, Estimate) grew beyond 80 bytes: {}",
            std::mem::size_of::<(super::Key, super::Estimate)>()
        );
    }

    #[test]
    fn key_index_matches_hashmap_across_boundary_sizes_and_rejects_duplicates() {
        let full = realistic_catalog_260();
        for &count in &[0usize, 1, 2, 4, 7, 8, 9, 16, 64, full.len()] {
            let slice = &full[..count];
            let costs = ActionCosts::prepared(slice, 8).unwrap();
            assert_eq!(costs.len(), count);
            for g in slice {
                let key = super::Key {
                    drafts: g.draft_tokens,
                    kind: g.kind,
                    batch: g.batch_capacity,
                    tokens: g.token_capacity,
                    prefill: g.prefill_capacity,
                    packed: g.packed_token_capacity,
                };
                assert_eq!(costs.duration_key(key), Some(0));
            }
            for missing_batch in [3usize, 5, 19, 999] {
                let miss = super::Key {
                    drafts: 0,
                    kind: GraphKind::Decode,
                    batch: missing_batch,
                    tokens: 1,
                    prefill: 0,
                    packed: 0,
                };
                assert_eq!(costs.duration_key(miss), None);
            }
        }
        // Duplicate shape rejection must match original behavior.
        let dup = vec![
            make_test_graph("d1-a", GraphKind::Decode, 1, 1),
            make_test_graph("d1-b", GraphKind::Decode, 1, 1),
        ];
        assert!(ActionCosts::prepared(&dup, 1).is_err());

        // Empty default ActionCosts returns None cleanly for every query.
        let empty = ActionCosts::default();
        assert_eq!(empty.duration(GraphKind::Decode, 1, 1), None);
        assert_eq!(empty.packed_round_duration(1, 1), None);
        assert_eq!(
            empty.interpolated_prefill_duration(GraphKind::Prefill, 512, 512, 0),
            None
        );
        assert!(empty.packed_prefill_predictor(GraphKind::Prefill, 512).is_none());
    }

    #[test]
    fn ring9_insertion_sort_matches_sort_unstable_across_lengths_and_wraparound() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_u64 = || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            state.wrapping_mul(0x2545_f491_4f6c_dd1d)
        };
        let mut ring = super::Ring9::<u64>::default();
        let mut window = std::collections::VecDeque::<u64>::new();
        for step in 0..200 {
            if step % 23 == 0 {
                ring.reset();
                window.clear();
            } else {
                let v = if step % 7 == 0 {
                    42
                } else if step % 11 == 0 {
                    u64::MAX - (step as u64)
                } else {
                    next_u64() % 1_000
                };
                ring.push(v);
                if window.len() == 9 {
                    window.pop_front();
                }
                window.push_back(v);
            }
            let (ordered, len) = ring.sorted_by(u64::cmp);
            let mut expected: Vec<u64> = window.iter().copied().collect();
            expected.sort_unstable();
            assert_eq!(len, expected.len());
            assert_eq!(&ordered[..len], expected.as_slice());

            let (chrono, clen) = ring.chronological();
            let expected_chrono: Vec<u64> = window.iter().copied().collect();
            assert_eq!(clen, expected_chrono.len());
            assert_eq!(&chrono[..clen], expected_chrono.as_slice());
        }
    }

    #[test]
    fn peer_interpolation_and_packed_predictor_match_full_scan_oracle() {
        // Verbatim pre-optimization full-`entries` scan oracles for exact differential parity.
        let oracle_packed_predictor =
            |costs: &ActionCosts, kind: GraphKind, capacity: usize| -> Option<u64> {
                if capacity == 0 || costs.measured_packed_prefill_count == 0 {
                    return None;
                }
                let sibling = match kind {
                    GraphKind::Prefill => Some(GraphKind::TerminalPrefill),
                    GraphKind::TerminalPrefill => Some(GraphKind::Prefill),
                    _ => return None,
                };
                let better = |same_kind: bool, ns: u64, cur_same: bool, cur_ns: u64| {
                    same_kind > cur_same || (same_kind == cur_same && ns < cur_ns)
                };
                let mut exact: Option<(bool, u64)> = None;
                let mut lo: Option<(usize, bool, u64)> = None;
                let mut hi: Option<(usize, bool, u64)> = None;
                let mut decode_floor: Option<u64> = None;
                for (key, estimate) in &costs.entries {
                    if estimate.nanos == 0 {
                        continue;
                    }
                    if matches!(key.kind, GraphKind::Decode | GraphKind::Speculative) {
                        decode_floor =
                            Some(decode_floor.map_or(estimate.nanos, |f| f.min(estimate.nanos)));
                        continue;
                    }
                    if key.batch < 2
                        || key.packed == 0
                        || (key.kind != kind && Some(key.kind) != sibling)
                    {
                        continue;
                    }
                    let same_kind = key.kind == kind;
                    let peer_cap = key.packed;
                    let ns = estimate.nanos;
                    if peer_cap == capacity {
                        if exact.is_none_or(|(cs, cn)| better(same_kind, ns, cs, cn)) {
                            exact = Some((same_kind, ns));
                        }
                    } else if peer_cap > capacity {
                        if hi.is_none_or(|(c, cs, cn)| {
                            peer_cap < c || (peer_cap == c && better(same_kind, ns, cs, cn))
                        }) {
                            hi = Some((peer_cap, same_kind, ns));
                        }
                    } else if lo.is_none_or(|(c, cs, cn)| {
                        peer_cap > c || (peer_cap == c && better(same_kind, ns, cs, cn))
                    }) {
                        lo = Some((peer_cap, same_kind, ns));
                    }
                }
                let nanos = if let Some((_, t_exact)) = exact {
                    t_exact.max(1)
                } else if let Some((c_hi, _, t_hi)) = hi {
                    match lo {
                        Some((c_lo, _, t_lo)) => {
                            if t_hi <= t_lo {
                                t_hi.max(1)
                            } else {
                                let span = (c_hi - c_lo) as u128;
                                let offset = (capacity - c_lo) as u128;
                                let interp =
                                    u128::from(t_lo) + (u128::from(t_hi - t_lo) * offset) / span;
                                (interp.min(u128::from(u64::MAX)) as u64).max(1)
                            }
                        }
                        None => {
                            if let Some(floor) = decode_floor {
                                let t_lo = floor.min(t_hi);
                                if t_hi <= t_lo {
                                    t_hi.max(1)
                                } else {
                                    let interp = u128::from(t_lo)
                                        + (u128::from(t_hi - t_lo) * capacity as u128)
                                            / c_hi as u128;
                                    (interp.min(u128::from(u64::MAX)) as u64).max(1)
                                }
                            } else {
                                let scaled = (u128::from(t_hi) * capacity as u128) / c_hi as u128;
                                (scaled.min(u128::from(u64::MAX)) as u64).max(1)
                            }
                        }
                    }
                } else if let Some((c_lo, _, t_lo)) = lo {
                    let scaled = (u128::from(t_lo) * capacity as u128) / c_lo as u128;
                    (scaled.min(u128::from(u64::MAX)) as u64).max(1)
                } else {
                    return None;
                };
                Some(nanos)
            };

        let oracle_interp = |costs: &ActionCosts,
                             kind: GraphKind,
                             capacity: usize,
                             start_position: u64,
                             target_packed: bool|
         -> Option<u64> {
            let sibling = match kind {
                GraphKind::Prefill => Some(GraphKind::TerminalPrefill),
                GraphKind::TerminalPrefill => Some(GraphKind::Prefill),
                GraphKind::ScoredPrefill => None,
                _ => return None,
            };
            type Anchor = (usize, (bool, bool), u64);
            let better_rank = |rank: (bool, bool), ns: u64, cur_rank: (bool, bool), cur_ns: u64| {
                rank > cur_rank || (rank == cur_rank && ns < cur_ns)
            };
            let mut exact: Option<((bool, bool), u64)> = None;
            let mut lo: Option<Anchor> = None;
            let mut lo_prev: Option<Anchor> = None;
            let mut hi: Option<Anchor> = None;
            let mut decode_floor: Option<u64> = None;
            for (key, estimate) in &costs.entries {
                if estimate.nanos == 0 {
                    continue;
                }
                if matches!(key.kind, GraphKind::Decode | GraphKind::Speculative) {
                    decode_floor =
                        Some(decode_floor.map_or(estimate.nanos, |f| f.min(estimate.nanos)));
                    continue;
                }
                if key.kind != kind && Some(key.kind) != sibling {
                    continue;
                }
                let (peer_cap, peer_packed) = if key.batch == 1 {
                    (key.tokens, false)
                } else if key.batch >= 2
                    && matches!(key.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
                    && key.packed > 0
                {
                    (key.packed, true)
                } else {
                    continue;
                };
                let rank = (peer_packed == target_packed, key.kind == kind);
                let full_ns = if peer_packed {
                    estimate.nanos
                } else {
                    let mut pred = costs
                        .prefill_model(estimate)
                        .and_then(|model| model.predictor)
                        .unwrap_or_else(|| super::PrefillPredictor::constant(key.tokens, estimate.nanos));
                    if !pred.has_deep_context()
                        && let Some(theta2) =
                            costs.borrowed_prefill_context_slope(key.kind, key.tokens)
                    {
                        pred = pred.with_borrowed_context_slope(theta2);
                    }
                    pred.predict(key.tokens, start_position)
                };
                if full_ns == 0 {
                    continue;
                }
                if peer_cap == capacity {
                    if exact.is_none_or(|(cr, cn)| better_rank(rank, full_ns, cr, cn)) {
                        exact = Some((rank, full_ns));
                    }
                } else if peer_cap > capacity {
                    if hi.is_none_or(|(c, cr, cn)| {
                        peer_cap < c || (peer_cap == c && better_rank(rank, full_ns, cr, cn))
                    }) {
                        hi = Some((peer_cap, rank, full_ns));
                    }
                } else {
                    match lo {
                        None => lo = Some((peer_cap, rank, full_ns)),
                        Some((lc, _, _)) if peer_cap > lc => {
                            lo_prev = lo;
                            lo = Some((peer_cap, rank, full_ns));
                        }
                        Some((lc, lr, ln)) if peer_cap == lc => {
                            if better_rank(rank, full_ns, lr, ln) {
                                lo = Some((peer_cap, rank, full_ns));
                            }
                        }
                        Some(_) => {
                            if lo_prev.is_none_or(|(pc, pr, pn)| {
                                peer_cap > pc
                                    || (peer_cap == pc && better_rank(rank, full_ns, pr, pn))
                            }) {
                                lo_prev = Some((peer_cap, rank, full_ns));
                            }
                        }
                    }
                }
            }
            if let Some((_, t_exact)) = exact {
                return Some(t_exact.max(1));
            }
            if let Some((c_hi, _, t_hi)) = hi {
                let (c_lo, t_lo) = match lo {
                    Some((c, _, t)) => (c, t),
                    None => (0, decode_floor?.min(t_hi)),
                };
                if t_hi <= t_lo {
                    return Some(t_hi.max(1));
                }
                let span = (c_hi - c_lo) as u128;
                let offset = (capacity - c_lo) as u128;
                let interp = u128::from(t_lo) + (u128::from(t_hi - t_lo) * offset) / span;
                return Some((interp.min(u128::from(u64::MAX)) as u64).max(1));
            }
            let (c_lo, _, t_lo) = lo?;
            let (c_0, t_0) = match lo_prev {
                Some((c_prev, _, t_prev)) if t_lo > t_prev => (c_prev, t_prev),
                _ => {
                    let floor = decode_floor?;
                    if t_lo <= floor {
                        return None;
                    }
                    (0, floor)
                }
            };
            let span = (c_lo - c_0) as u128;
            let offset = (capacity - c_lo) as u128;
            let extrap = u128::from(t_lo) + (u128::from(t_lo - t_0) * offset) / span;
            Some((extrap.min(u128::from(u64::MAX)) as u64).max(1))
        };

        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next_u64 = || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            state.wrapping_mul(0x2545_f491_4f6c_dd1d)
        };

        let base_graphs = realistic_catalog_260();
        let ttl = 30_000_000_000u64;
        for trial in 0..3 {
            let mut graphs = base_graphs.clone();
            if trial == 1 {
                graphs.reverse();
            } else if trial == 2 {
                // Deterministic Fisher-Yates shuffle.
                for i in (1..graphs.len()).rev() {
                    let j = (next_u64() as usize) % (i + 1);
                    graphs.swap(i, j);
                }
            }
            let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
            costs.advance_to(1_000_000_000, ttl);

            // Progressive randomized measurements including clears back to 0 and deep context.
            for step_idx in 0..140 {
                let g = &graphs[(next_u64() as usize) % graphs.len()];
                let step = ScheduledStep {
                    draft_tokens: g.draft_tokens,
                    kind: g.kind,
                    batch_capacity: g.batch_capacity,
                    token_capacity: g.token_capacity,
                    packed_token_capacity: g.packed_token_capacity,
                    mixed: (g.kind == GraphKind::Mixed).then_some(crate::scheduler::MixedStep {
                        prefill_capacity: g.prefill_capacity,
                        prefill_row: Some(0),
                        speculative: false,
                    }),
                    lanes: vec![crate::scheduler::ScheduledLane {
                        request: crate::scheduler::RequestHandle { slot: 0, generation: 1 },
                        start_position: if step_idx % 4 == 0 { 32_768 } else { 0 },
                        tokens: if g.kind == GraphKind::Mixed {
                            g.prefill_capacity
                        } else {
                            g.token_capacity
                        },
                    }],
                    requires_feedback: false,
                };
                if step_idx % 9 == 8 {
                    costs.set_measured(&step, 0);
                } else {
                    let ns = 5_000_000 + (next_u64() % 400_000_000);
                    costs.observe(&step, make_test_timing(ns));
                }

                if step_idx % 10 == 0 {
                    for &kind in &[
                        GraphKind::Prefill,
                        GraphKind::TerminalPrefill,
                        GraphKind::ScoredPrefill,
                    ] {
                        for &cap in &[32usize, 64, 192, 512, 1024, 1536, 2048, 3072, 4096, 6144] {
                            for &pos in &[0u64, 32_768] {
                                // Check `interpolated_prefill_duration_impl` directly for solo & packed.
                                assert_eq!(
                                    costs.interpolated_prefill_duration_impl(kind, cap, pos, false),
                                    oracle_interp(&costs, kind, cap, pos, false),
                                    "solo interp mismatch trial={trial} step={step_idx} kind={kind:?} cap={cap} pos={pos}"
                                );
                                if kind != GraphKind::ScoredPrefill {
                                    assert_eq!(
                                        costs.interpolated_packed_prefill_duration(kind, cap, pos),
                                        oracle_interp(&costs, kind, cap, pos, true),
                                        "packed interp mismatch trial={trial} step={step_idx} kind={kind:?} cap={cap} pos={pos}"
                                    );
                                    assert_eq!(
                                        costs
                                            .packed_prefill_predictor(kind, cap)
                                            .and_then(|p| p.constant_ns()),
                                        oracle_packed_predictor(&costs, kind, cap),
                                        "packed predictor mismatch trial={trial} step={step_idx} kind={kind:?} cap={cap}"
                                    );
                                }
                            }
                        }
                    }
                    // Verify single-batch packed duration refresh matches full rebuild.
                    let mut rebuilt = vec![None; costs.packed_round_durations.len()];
                    let stride = costs.packed_round_stride;
                    for (key, est) in &costs.entries {
                        if key.kind != GraphKind::Speculative || key.packed == 0 {
                            continue;
                        }
                        let row = &mut rebuilt[key.batch * stride..(key.batch + 1) * stride];
                        let maximum = (key.drafts + 1).min(key.tokens).min(key.packed);
                        for slot in row.iter_mut().take(maximum + 1).skip(1) {
                            *slot = super::min_measured_duration(*slot, est.nanos);
                        }
                    }
                    assert_eq!(costs.packed_round_durations, rebuilt);
                }
            }
        }
    }

    /// Build a realistic 260-graph catalog (solo prefill, terminal prefill, scored prefill,
    /// packed prefill, decode, rectangular & packed speculative, mixed, snapshot, restore,
    /// init, resume, vision) matching production dual-catalog / high-concurrency shapes.
    fn realistic_catalog_260() -> Vec<GraphDescriptor> {
        let mut graphs = Vec::with_capacity(260);
        let mut push_g = |name: String,
                          kind: GraphKind,
                          batch: usize,
                          tokens: usize,
                          drafts: usize,
                          packed: usize,
                          prefill: usize| {
            graphs.push(GraphDescriptor {
                name,
                kind,
                sampling_mode: SamplingMode::General,
                confidence_width: if kind == GraphKind::Speculative { drafts } else { 0 },
                draft_tokens: drafts,
                handle: 1,
                batch_capacity: batch,
                token_capacity: tokens,
                packed_token_capacity: packed,
                prefill_capacity: prefill,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
            });
        };
        // Maintenance & vision graphs (18)
        for &b in &[1, 2, 4, 8, 16, 32] {
            push_g(format!("init-b{b}"), GraphKind::Init, b, 1, 0, 0, 0);
            push_g(format!("restore-b{b}"), GraphKind::Restore, b, 1, 0, 0, 0);
            push_g(format!("snap-b{b}"), GraphKind::Snapshot, b, 1, 0, 0, 0);
        }
        for &v in &[1, 2, 4, 8] {
            push_g(format!("vision-{v}"), GraphKind::Vision, 1, v, 0, 0, 0);
        }
        // Resume & Decode ladders (24)
        for &b in &[1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128] {
            push_g(format!("resume-b{b}"), GraphKind::Resume, b, 1, 0, 0, 0);
            push_g(format!("decode-b{b}"), GraphKind::Decode, b, 1, 0, 0, 0);
        }
        // Solo prefill, terminal prefill, scored prefill (30)
        for &cap in &[64, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096] {
            push_g(format!("prefill-{cap}"), GraphKind::Prefill, 1, cap, 0, 0, 0);
            push_g(format!("tprefill-{cap}"), GraphKind::TerminalPrefill, 1, cap, 0, 0, 0);
            push_g(format!("sprefill-{cap}"), GraphKind::ScoredPrefill, 1, cap, 0, 0, 0);
        }
        // Packed prefill & packed terminal prefill (48)
        for &b in &[2, 4, 8, 16, 32, 64] {
            for &cap in &[512, 1024, 2048, 4096] {
                push_g(
                    format!("pprefill-b{b}-p{cap}"),
                    GraphKind::Prefill,
                    b,
                    cap / b,
                    0,
                    cap,
                    0,
                );
                push_g(
                    format!("ptprefill-b{b}-p{cap}"),
                    GraphKind::TerminalPrefill,
                    b,
                    cap / b,
                    0,
                    cap,
                    0,
                );
            }
        }
        // Rectangular & packed speculative graphs (120)
        for &b in &[1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128] {
            for &w in &[2, 3, 4, 5, 6, 7, 8] {
                push_g(
                    format!("spec-b{b}-w{w}"),
                    GraphKind::Speculative,
                    b,
                    w,
                    w - 1,
                    b * w,
                    0,
                );
            }
            for &(w, p) in &[(4, b * 3), (6, b * 4), (8, b * 5)] {
                if p != b * w && p > 0 {
                    push_g(
                        format!("pspec-b{b}-w{w}-p{p}"),
                        GraphKind::Speculative,
                        b,
                        w,
                        w - 1,
                        p,
                        0,
                    );
                }
            }
        }
        // Mixed graphs (16)
        for &b in &[2, 4, 8, 16] {
            for &pf in &[256, 512, 1024, 2048] {
                push_g(format!("mixed-b{b}-pf{pf}"), GraphKind::Mixed, b, 1, 0, 0, pf);
            }
        }
        graphs
    }

    #[test]
    #[ignore = "microbenchmark: run with --release -- --ignored --nocapture --test-threads=1"]
    fn bench_action_costs_hot_paths() {
        use std::hint::black_box;
        use std::time::Instant;

        let graphs = realistic_catalog_260();
        let ttl = 30_000_000_000u64;

        // 1. ActionCosts::prepared() construction
        let t0 = Instant::now();
        let mut prepared_sum = 0usize;
        for _ in 0..2_000 {
            let c = ActionCosts::prepared(black_box(&graphs), 8).unwrap();
            prepared_sum = prepared_sum.wrapping_add(c.len());
        }
        let prepared_ms = t0.elapsed().as_secs_f64() * 1e3;
        black_box(prepared_sum);

        // Build a partially measured catalog matching steady serving with unmeasured gaps.
        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        costs.advance_to(1_000_000_000, ttl);
        let step_of = |g: &GraphDescriptor, tokens: usize, start_pos: u64| ScheduledStep {
            draft_tokens: g.draft_tokens,
            kind: g.kind,
            batch_capacity: g.batch_capacity,
            token_capacity: g.token_capacity,
            packed_token_capacity: g.packed_token_capacity,
            mixed: (g.kind == GraphKind::Mixed).then_some(crate::scheduler::MixedStep {
                prefill_capacity: g.prefill_capacity,
                prefill_row: Some(0),
                speculative: false,
            }),
            lanes: vec![crate::scheduler::ScheduledLane {
                request: crate::scheduler::RequestHandle { slot: 0, generation: 1 },
                start_position: start_pos,
                tokens,
            }],
            requires_feedback: false,
        };
        for (i, g) in graphs.iter().enumerate() {
            // Leave ~1/3 of prefill shapes unmeasured to exercise peer interpolation & packed fallback.
            if matches!(g.kind, GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill)
                && i % 3 == 1
            {
                continue;
            }
            let base_ns = match g.kind {
                GraphKind::Decode => 12_000_000 + g.batch_capacity as u64 * 80_000,
                GraphKind::Speculative => 16_000_000 + g.packed_token_capacity as u64 * 25_000,
                GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill => {
                    let cap = if g.packed_token_capacity > 0 { g.packed_token_capacity } else { g.token_capacity };
                    18_000_000 + cap as u64 * 45_000
                }
                GraphKind::Mixed => 20_000_000 + g.prefill_capacity as u64 * 45_000,
                _ => 500_000 + g.batch_capacity as u64 * 50_000,
            };
            let work = if g.kind == GraphKind::Mixed { g.prefill_capacity } else { g.token_capacity };
            costs.observe(&step_of(g, work, 0), make_test_timing(base_ns));
            if (g.kind.is_prefill() && g.batch_capacity == 1 && g.token_capacity >= 2048)
                || (g.kind == GraphKind::Mixed && g.prefill_capacity >= 1024)
            {
                costs.observe(&step_of(g, work, 32_768), make_test_timing(base_ns + 40_000_000));
            }
        }

        // 2. Hot entry lookups (hits + misses across duration/prefill_entry/packed_prefill/is_fresh/observation)
        let mut lookup_keys = Vec::with_capacity(graphs.len() + 64);
        for g in &graphs {
            lookup_keys.push(super::Key {
                drafts: g.draft_tokens,
                kind: g.kind,
                batch: g.batch_capacity,
                tokens: g.token_capacity,
                prefill: g.prefill_capacity,
                packed: g.packed_token_capacity,
            });
        }
        // Add ~20% misses (shapes not in catalog)
        for b in [3usize, 5, 6, 7, 9, 10, 14, 18, 20, 28, 36, 40, 56, 72, 80, 112] {
            for w in [1usize, 2, 4, 6] {
                lookup_keys.push(super::Key {
                    drafts: w.saturating_sub(1),
                    kind: if w == 1 { GraphKind::Decode } else { GraphKind::Speculative },
                    batch: b,
                    tokens: w,
                    prefill: 0,
                    packed: if w == 1 { 0 } else { b * w },
                });
            }
        }
        let t1 = Instant::now();
        let mut lookup_acc = 0u64;
        for _ in 0..20_000 {
            for &k in &lookup_keys {
                if let Some(ns) = costs.duration_key(black_box(k)) {
                    lookup_acc = lookup_acc.wrapping_add(ns);
                }
                if costs.is_fresh(black_box(k)) {
                    lookup_acc = lookup_acc.wrapping_add(1);
                }
            }
        }
        let lookups_ms = t1.elapsed().as_secs_f64() * 1e3;
        black_box(lookup_acc);

        // 3. Peer interpolation & packed prefill predictor queries (unmeasured shapes + deep context)
        let interp_queries = [
            (GraphKind::Prefill, 192usize, 0u64),
            (GraphKind::Prefill, 640, 16_384),
            (GraphKind::Prefill, 1280, 32_768),
            (GraphKind::Prefill, 2560, 65_536),
            (GraphKind::Prefill, 6144, 0),
            (GraphKind::TerminalPrefill, 384, 8_192),
            (GraphKind::TerminalPrefill, 1792, 49_152),
            (GraphKind::TerminalPrefill, 5120, 0),
            (GraphKind::ScoredPrefill, 640, 16_384),
            (GraphKind::ScoredPrefill, 2560, 32_768),
        ];
        let t2 = Instant::now();
        let mut interp_acc = 0u64;
        for _ in 0..100_000 {
            for &(kind, cap, pos) in &interp_queries {
                if let Some(ns) = costs.interpolated_prefill_duration(
                    black_box(kind),
                    black_box(cap),
                    black_box(cap),
                    black_box(pos),
                ) {
                    interp_acc = interp_acc.wrapping_add(ns);
                }
                if kind != GraphKind::ScoredPrefill {
                    if let Some(ns) = costs.interpolated_packed_prefill_duration(
                        black_box(kind),
                        black_box(cap),
                        black_box(pos),
                    ) {
                        interp_acc = interp_acc.wrapping_add(ns);
                    }
                    if let Some(pred) = costs.packed_prefill_predictor(black_box(kind), black_box(cap)) {
                        interp_acc = interp_acc.wrapping_add(pred.predict(cap, pos));
                    }
                }
            }
        }
        let interp_ms = t2.elapsed().as_secs_f64() * 1e3;
        black_box(interp_acc);

        // 4. Steady-state observe() mix (decode + packed speculative + solo prefill + mixed)
        let observe_steps: Vec<(ScheduledStep, u64)> = [
            graphs.iter().find(|g| g.kind == GraphKind::Decode && g.batch_capacity == 32).unwrap(),
            graphs.iter().find(|g| g.kind == GraphKind::Speculative && g.batch_capacity == 32 && g.token_capacity == 6 && g.packed_token_capacity == 192).unwrap(),
            graphs.iter().find(|g| g.kind == GraphKind::Speculative && g.batch_capacity == 64 && g.token_capacity == 8 && g.packed_token_capacity == 320).unwrap(),
            graphs.iter().find(|g| g.kind == GraphKind::Prefill && g.batch_capacity == 1 && g.token_capacity == 2048).unwrap(),
            graphs.iter().find(|g| g.kind == GraphKind::TerminalPrefill && g.batch_capacity == 1 && g.token_capacity == 4096).unwrap(),
            graphs.iter().find(|g| g.kind == GraphKind::Mixed && g.batch_capacity == 8 && g.prefill_capacity == 1024).unwrap(),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, g)| {
            let work = if g.kind == GraphKind::Mixed { g.prefill_capacity } else { g.token_capacity };
            (step_of(g, work, (i as u64) * 8192), 22_000_000 + (i as u64) * 3_000_000)
        })
        .collect();
        let t3 = Instant::now();
        for iter in 0..50_000u64 {
            let (ref step, base_ns) = observe_steps[(iter as usize) % observe_steps.len()];
            // Alternate +/-100us so medians legitimately update and exercise refresh paths.
            let jitter = ((iter & 3) * 100_000) as u64;
            costs.observe(black_box(step), make_test_timing(base_ns + jitter));
        }
        let observe_ms = t3.elapsed().as_secs_f64() * 1e3;
        black_box(costs.prefill_cost_gen() ^ costs.decode_cost_gen());

        println!(
            "BENCH_COST graphs={} prepared_ms={:.2} lookups_ms={:.2} interp_ms={:.2} observe_ms={:.2}",
            graphs.len(),
            prepared_ms,
            lookups_ms,
            interp_ms,
            observe_ms
        );
    }

    #[test]
    fn key_index_probes_are_bounded_even_when_table_is_saturated() {
        use super::{Estimate, Key, KeyIndex, KeyInsert, NO_PREFILL_MODEL};

        let mut empty = KeyIndex::default();
        let probe_key = Key {
            drafts: 0,
            kind: GraphKind::Decode,
            batch: 1,
            tokens: 1,
            prefill: 0,
            packed: 0,
        };
        assert_eq!(empty.insert_unique(probe_key, 0, &[]), KeyInsert::Full);
        assert_eq!(empty.get(&probe_key, &[]), None);

        let mut index = KeyIndex::with_expected_len(4);
        assert_eq!(index.buckets.len(), 8);
        let mut entries = Vec::with_capacity(8);
        for batch in 1..=8usize {
            let key = Key {
                drafts: 0,
                kind: GraphKind::Decode,
                batch,
                tokens: batch,
                prefill: 0,
                packed: 0,
            };
            let idx = entries.len();
            assert_eq!(index.insert_unique(key, idx, &entries), KeyInsert::Inserted);
            entries.push((
                key,
                Estimate {
                    nanos: 0,
                    observed_at_ns: 0,
                    last_attempt_ns: 0,
                    prefill_slot: NO_PREFILL_MODEL,
                    needs_refresh: false,
                },
            ));
        }
        // Every bucket is now occupied: duplicate detection, full rejection, and miss lookup
        // must all terminate cleanly within `buckets.len()` probes.
        assert_eq!(
            index.insert_unique(entries[0].0, 8, &entries),
            KeyInsert::Duplicate
        );
        let missing = Key {
            drafts: 0,
            kind: GraphKind::Decode,
            batch: 99,
            tokens: 99,
            prefill: 0,
            packed: 0,
        };
        assert_eq!(index.insert_unique(missing, 8, &entries), KeyInsert::Full);
        assert_eq!(index.get(&missing, &entries), None);
        for (i, (k, _)) in entries.iter().enumerate() {
            assert_eq!(index.get(k, &entries), Some(i));
        }
    }

    #[test]
    fn prepared_rejects_packed_round_table_dimension_overflow() {
        let make_graph = |name: &str, kind: GraphKind, batch: usize, tokens: usize, drafts: usize, packed: usize| {
            GraphDescriptor {
                name: name.into(),
                kind,
                sampling_mode: SamplingMode::General,
                confidence_width: drafts,
                draft_tokens: drafts,
                handle: 1,
                batch_capacity: batch,
                token_capacity: tokens,
                packed_token_capacity: packed,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
            }
        };

        let g_rows = make_graph("spec_overflow", GraphKind::Speculative, usize::MAX / 2, 4, 3, 4);
        let err = ActionCosts::prepared(&[g_rows], 4)
            .err()
            .expect("expected packed round table dimension overflow");
        assert!(
            err.to_string().contains("overflow"),
            "unexpected error: {err}"
        );

        let g_tok = make_graph("tok_overflow", GraphKind::Prefill, 1, 1024, 0, 0);
        let err_tok = ActionCosts::prepared(&[g_tok], usize::MAX)
            .err()
            .expect("expected token capacity overflow");
        assert!(
            err_tok.to_string().contains("overflow"),
            "unexpected error: {err_tok}"
        );
    }

    #[test]
    fn cached_min_decode_floor_matches_full_recompute_across_observations() {
        let make_graph = |name: &str, kind: GraphKind, batch: usize, tokens: usize, drafts: usize, packed: usize| {
            GraphDescriptor {
                name: name.into(),
                kind,
                sampling_mode: SamplingMode::General,
                confidence_width: drafts,
                draft_tokens: drafts,
                handle: 1,
                batch_capacity: batch,
                token_capacity: tokens,
                packed_token_capacity: packed,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
            }
        };
        let step_for = |g: &GraphDescriptor| ScheduledStep {
            draft_tokens: g.draft_tokens,
            kind: g.kind,
            batch_capacity: g.batch_capacity,
            token_capacity: g.token_capacity,
            packed_token_capacity: g.packed_token_capacity,
            mixed: None,
            lanes: vec![],
            requires_feedback: false,
        };

        let g_d1 = make_graph("dec1", GraphKind::Decode, 1, 1, 0, 0);
        let g_d4 = make_graph("dec4", GraphKind::Decode, 4, 4, 0, 0);
        let g_s1 = make_graph("spec1", GraphKind::Speculative, 1, 6, 5, 6);
        let g_p = make_graph("prefill1024", GraphKind::Prefill, 1, 1024, 0, 0);
        let step_d1 = step_for(&g_d1);
        let step_d4 = step_for(&g_d4);
        let step_s1 = step_for(&g_s1);
        let mut costs = ActionCosts::prepared(&[g_d1, g_d4, g_s1, g_p], 8).unwrap();
        assert_eq!(costs.min_decode_floor_ns, costs.recompute_min_decode_floor());
        assert_eq!(costs.min_decode_floor_ns, None);

        // Observe descending then rising medians so both fast-min and full-recompute paths fire,
        // and verify `set_measured(..., 0)` clearing a floor entry also keeps the cache exact.
        for (step, ns) in [
            (&step_d4, 5_000_000u64),
            (&step_d1, 3_000_000),
            (&step_s1, 2_000_000),
            (&step_s1, 8_000_000),
            (&step_s1, 8_000_000),
            (&step_s1, 8_000_000),
            (&step_d1, 9_000_000),
            (&step_d1, 9_000_000),
            (&step_d1, 9_000_000),
            (&step_d4, 1_500_000),
            (&step_d4, 1_500_000),
            (&step_d4, 1_500_000),
        ] {
            costs.observe(step, make_test_timing(ns));
            assert_eq!(
                costs.min_decode_floor_ns,
                costs.recompute_min_decode_floor(),
                "min_decode_floor_ns drifted after observing {ns} ns"
            );
        }
        costs.set_measured(&step_d4, 0);
        assert_eq!(costs.min_decode_floor_ns, costs.recompute_min_decode_floor());
        costs.set_measured(&step_s1, 0);
        costs.set_measured(&step_d1, 0);
        assert_eq!(costs.min_decode_floor_ns, None);
        assert_eq!(costs.min_decode_floor_ns(), None);
        assert_eq!(costs.min_decode_floor_ns, costs.recompute_min_decode_floor());
    }
}
