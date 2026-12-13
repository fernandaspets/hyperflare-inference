/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native data-parallel / expert-parallel (DP-EP) catalog, prefix-affinity router,
//! lockstep wave election, and cross-rank coordinator.

use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap, hash_map::Entry},
    hash::{BuildHasherDefault, Hasher},
    sync::{
        Arc, Condvar, Mutex, MutexGuard,
        atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

#[inline]
fn dp_ep_mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Zero-`unsafe` SplitMix64 hasher for internal 64-bit prefix-hash dedup maps
/// (`should_escalate_narrow_prefill_burst`). Keys are internal XxHash3_64
/// prefix hashes, never attacker-controlled raw strings.
#[derive(Default)]
struct FastDpEpHasher(u64);

impl Hasher for FastDpEpHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = dp_ep_mix64(self.0 ^ i.wrapping_add(0x9e37_79b9_7f4a_7c15));
    }
}

type FastPrefixWorkMap = HashMap<u64, (usize, usize), BuildHasherDefault<FastDpEpHasher>>;

/// Target capacity retained in thread-local `ROUTER_FINGERPRINTS_SCRATCH` after an
/// oversized prompt (> 524,288 tokens) triggers a shrink.
const ROUTER_FINGERPRINTS_SCRATCH_RETAIN_CAP: usize = 4_096;
/// Upper capacity bound (doubling boundary above `ROUTER_FINGERPRINTS_SCRATCH_RETAIN_CAP`)
/// above which `ROUTER_FINGERPRINTS_SCRATCH` shrinks back down, avoiding repeated
/// grow/shrink reallocation churn on prompts between 256k and 512k tokens while
/// preventing extreme outliers from pinning megabytes per HTTP worker thread.
const ROUTER_FINGERPRINTS_SCRATCH_MAX_CAP: usize = 8_192;

/// Target hash-table capacity retained in [`NARROW_BURST_PREFIX_SCRATCH`] after
/// an outlier spike shrinks back down.
const NARROW_BURST_PREFIX_SCRATCH_RETAIN_CAP: usize = 4_096;
/// Upper capacity bound above which [`NARROW_BURST_PREFIX_SCRATCH`] clears and
/// shrinks back to [`NARROW_BURST_PREFIX_SCRATCH_RETAIN_CAP`] so a single huge
/// cold burst does not pin unbounded memory on every worker thread. Set above
/// hashbrown's rounded bucket capacity for `4_096` (`7_168`) so normal waves up
/// to 4k prefixes incur zero shrink or reallocation overhead.
const NARROW_BURST_PREFIX_SCRATCH_MAX_CAP: usize = 8_192;

thread_local! {
    static NARROW_BURST_PREFIX_SCRATCH: RefCell<FastPrefixWorkMap> =
        RefCell::new(FastPrefixWorkMap::default());
    static ROUTER_FINGERPRINTS_SCRATCH: RefCell<Vec<(usize, u64)>> =
        const { RefCell::new(Vec::new()) };
}

/// Zero-`unsafe` stack-backed buffer for small `Copy` per-rank wave election
/// scratch arrays (inline up to `N` ranks, spilling to `Vec<T>` beyond `N`).
enum SmallCopyBuf<T: Copy, const N: usize> {
    Inline { buf: [T; N], len: usize },
    Heap(Vec<T>),
}

impl<T: Copy, const N: usize> SmallCopyBuf<T, N> {
    #[inline]
    fn new(fill: T) -> Self {
        Self::Inline {
            buf: [fill; N],
            len: 0,
        }
    }

    #[inline]
    fn with_filled(len: usize, fill: T) -> Self {
        if len <= N {
            Self::Inline {
                buf: [fill; N],
                len,
            }
        } else {
            Self::Heap(vec![fill; len])
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len,
            Self::Heap(v) => v.len(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn push(&mut self, value: T) {
        match self {
            Self::Inline { buf, len } if *len < N => {
                buf[*len] = value;
                *len += 1;
            }
            Self::Inline { buf, len } => {
                let mut vec = Vec::with_capacity(N * 2);
                vec.extend_from_slice(&buf[..*len]);
                vec.push(value);
                *self = Self::Heap(vec);
            }
            Self::Heap(vec) => vec.push(value),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Heap(vec) => vec.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Inline { buf, len } => &mut buf[..*len],
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }

    #[inline]
    fn retain<F: FnMut(&T) -> bool>(&mut self, mut keep: F) {
        match self {
            Self::Inline { buf, len } => {
                let mut write = 0usize;
                for read in 0..*len {
                    let item = buf[read];
                    if keep(&item) {
                        buf[write] = item;
                        write += 1;
                    }
                }
                *len = write;
            }
            Self::Heap(vec) => vec.retain(keep),
        }
    }
}

use twox_hash::XxHash3_64;

use crate::{
    Error, Result,
    execution::{CollectiveClass, ExecutionManifest, GraphKind, LaneMask, SamplingMode, SpeculativeRole},
    model::ParallelismContract,
};

/// Token stride between prefix-directory fingerprints.
const ROUTER_PREFIX_BLOCK_TOKENS: usize = crate::cache::HASH_BLOCK_TOKENS;
/// Baseline maximum number of `(prefix_len, fingerprint)` entries retained in [`DpRouter`]'s
/// advisory prefix directory (2-tier scan-resistant SLRU, 75% protected / 25% probationary,
/// `<= C512` fleets). Larger fleets scale linearly via [`default_router_directory_entries`] up to
/// `ROUTER_MAX_DIRECTORY_ENTRIES_SCALED` so C1024+ workloads do not thrash under cold churn.
const ROUTER_MAX_DIRECTORY_ENTRIES: usize = 524_288;
const ROUTER_MAX_DIRECTORY_ENTRIES_SCALED: usize = 2_097_152;
const ROUTER_DIRECTORY_ENTRIES_PER_FLEET_SLOT: usize = 1_024;
/// Baseline maximum load skew (`preferred_load - min_load`) at low occupancy or Narrow mode.
const ROUTER_MAX_SKEW: usize = 2;
/// Upper bound on load-proportional affinity skew at high Wide concurrency so normal
/// turn-completion jitter does not evict deep KV prefixes onto cold ranks.
const ROUTER_HIGH_LOAD_MAX_SKEW: usize = 16;
/// Minimum unique cached prefix token gain (above the deepest prefix held by a peer that
/// avoids crossing a decode bucket cliff or active-slot ceiling) required to allow bounded
/// over-subscription queue slack on a saturated warm owner rank.
const ROUTER_DEEP_PREFIX_MIN_GAIN_TOKENS: usize = 512;
/// Scaling factor (`tokens * bucket_slots`) governing the unique cached token gain needed
/// to cross a decode batch bucket cliff (`fleet_bucket -> next_bucket`), proportional to
/// `(next_bucket - fleet_bucket) / fleet_bucket^2` (fractional bucket jump times expected
/// dwell waves `~1 / fleet_bucket`).
const ROUTER_CLIFF_BYPASS_TOKEN_SCALE: usize = 131_072;
/// Maximum per-rank over-subscription queue slack permitted on a warm owner rank when
/// preserving a deep unique prefix at active-slot saturation (`max_active_per_rank`),
/// scaled as `(max_active_per_rank / 16).min(ROUTER_DEEP_PREFIX_MAX_QUEUE_SLACK)`.
const ROUTER_DEEP_PREFIX_MAX_QUEUE_SLACK: usize = 8;
/// Minimum fleet-wide per-rank occupancy (`min_load`) before deep-prefix skew relaxation
/// engages. Keeping skew strict below this floor guarantees cold shared-head bursts fan
/// out across every rank during boot/ramp instead of monopolizing rank 0.
const ROUTER_DEEP_PREFIX_MIN_BASE_LOAD: usize = 4;
/// Upper bound on additional load skew permitted beyond `affinity_max_skew` to keep a deep
/// warm session on its KV owner during transient prime-pass or churn jitter.
const ROUTER_DEEP_PREFIX_MAX_EXTRA_SKEW: usize = 16;
/// Unique cached token savings required per lane of excess skew beyond `max_affinity_load`.
const ROUTER_DEEP_PREFIX_SKEW_GAIN_PER_LANE: usize = 512;
/// Granularity (in uncached prompt tokens, matching one `EncoderOnly` chunk) used to
/// balance fresh cold-arrival prefill backlogs across DP-EP ranks.
const ROUTER_COLD_PREFILL_CHUNK_TOKENS: u64 = 2_048;
/// Maximum within-bucket active-slot slack permitted when steering a heavy fresh cold
/// arrival away from a rank already carrying deep in-flight uncached prefill work.
const ROUTER_COLD_PREFILL_MAX_LOAD_SLACK: usize = 4;
/// Quantization step (in physical occupied KV tokens) for dual-dimension load
/// balancing (`active_seqs` + physical `occupied_kv_tokens`) when at least one rank
/// reaches moderate KV pressure (`<35%` free). Quantizing at 16,384 tokens balances
/// single long-context arrivals (~20k-48k tokens) across ranks while suppressing
/// tie-break oscillation from smaller turn-length jitter within a bucket.
const ROUTER_KV_LEN_QUANTUM_TOKENS: u64 = 16_384;
/// Maximum within-bucket active-slot slack permitted when steering fresh cold arrivals
/// away from a rank under high/critical KV-pool pressure (`<20%` free) toward a healthier rank.
const ROUTER_KV_PRESSURE_MAX_LOAD_SLACK: usize = 4;
/// Maximum consecutive waves a ready prefill may be deferred behind decode.
pub(crate) const MAX_PREFILL_WAIT_WAVES: usize = 2;
/// Maximum consecutive waves ready decode may be deferred behind prefill.
pub(crate) const MAX_DECODE_WAIT_WAVES: usize = 1;
/// Maximum consecutive full-fleet prefill waves permitted before yielding to decode
/// during a prefill-dominated storm (`fleet_ready_prefill > fleet_ready_decode` and
/// `fleet_ready_prefill >= 4 * world_size`), preventing tiny early-ramp decode waves
/// from starving hundreds of queued prefills while remaining a strict no-op once
/// decode lanes reach parity with queued prefills.
pub(crate) const STORM_MAX_DECODE_WAIT_WAVES: usize = 3;
/// Maximum consecutive sibling prefill waves that may bypass a waiting prefill
/// rank (for example, an `EncoderOnly` chunk waiting behind `FullMainOnly`
/// overlap) before that bypassed prefill receives priority.
pub(crate) const MAX_PREFILL_BYPASS_WAVES: usize = 2;
/// Maximum consecutive decode waves an under-filled short prefill (fewer lanes
/// than the smallest declared packed prefill shape and at most half its token
/// capacity, on ranks already actively decoding at least that many lanes) may
/// wait to coalesce additional short suffixes into a packed prefill wave.
pub(crate) const MAX_UNDERFILLED_PREFILL_WAIT_WAVES: usize = 4;
/// DeepInfer-style GPU KV occupancy watermark divisor (`90%` used <=>
/// `< 10%` free KV pages). When any rank holding both ready `EncoderOnly`
/// prefill and runnable local decode lanes crosses this watermark, wave
/// election suppresses `storm_burst` and defers non-overlapping `EncoderOnly`
/// up to [`KV_WATERMARK_PREFILL_WAIT_WAVES`] decode waves so local decoders
/// finish and release reserved KV pages.
pub(crate) const KV_WATERMARK_FREE_DIVISOR: usize = 10;
/// Maximum consecutive decode waves a non-overlapping `EncoderOnly` prefill
/// waits when a participating rank with local decoders has crossed the `90%`
/// GPU KV watermark.
pub(crate) const KV_WATERMARK_PREFILL_WAIT_WAVES: usize = 4;
/// Default single-strip local token cap for non-ping-pong DP-EP deployments
/// that declare `ep_hetero_recv_tokens > 0` without explicit
/// `ep_max_local_tokens` metadata (matching the exporter's 4096-token
/// non-stripped EP collective limit).
pub(crate) const DEFAULT_EP_MAX_LOCAL_TOKENS: usize = 4096;

/// One phase-2 verification entry inside a DP-EP split speculative ladder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DpEpVerifyEntry {
    pub graph_index: usize,
    pub packed_token_capacity: usize,
    pub binds_packed_grammar_mask: bool,
}

/// Per-rank phase-2 Wide split verification assignment agreed at the midpoint barrier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DpEpSplitVerifyAction {
    /// Active rank verifies its buffered proposal using `entry` from the active ladder.
    Verify(DpEpVerifyEntry),
    /// Idle rank executes `graph_index` with zero live rows (`zero_live_full_main` in
    /// heterogeneous waves, or the fleet-wide verifier graph in homogeneous waves).
    ZeroLive { graph_index: usize },
}

/// Authoritative Narrow-mode phase-2 split verification bundle broadcast by rank 0 at the
/// midpoint barrier so every rank consumes identical verifier geometry, per-lane token lengths,
/// confidence, and draft token IDs.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct NarrowSplitVerifyAgreement {
    pub entry: DpEpVerifyEntry,
    pub lane_tokens: Vec<usize>,
    pub confidence: Vec<Vec<f32>>,
    pub packed_grammar_drafts: Option<Vec<Vec<i32>>>,
}

/// Maximum number of candidate phase-2 `packed-verify` rungs supported inline for causal
/// fleet-joint midpoint election.
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub(crate) const MAX_DP_EP_SPLIT_RUNGS: usize = 12;
/// Number of strictly ordered `(u, v)` pairs with `0 <= u < v < MAX_DP_EP_SPLIT_RUNGS`.
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub(crate) const MAX_DP_EP_SPLIT_PAIRS: usize =
    MAX_DP_EP_SPLIT_RUNGS * (MAX_DP_EP_SPLIT_RUNGS - 1) / 2;
/// Steady wall-time samples collected per `(batch, packed, load_bucket)` before exiting
/// active cost-calibration probing.
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub(crate) const SPLIT_COST_PROBE_SAMPLES: usize = 2;
const SPLIT_WALL_RING_CAPACITY: usize = 5;
const SPLIT_MAX_PROBE_ATTEMPTS: u64 = 6;
const SPLIT_REFRESH_INTERVAL_STEPS: u64 = 64;
/// Maximum exponential refresh backoff shift (`1 << 2 = 4x`, up to `256` steady steps between
/// periodic refreshes for heavily dominated rungs so short saturated windows still re-sample).
const SPLIT_MAX_REFRESH_BACKOFF_SHIFT: u8 = 2;
/// A rung whose steady realized throughput (`tokens / us`) stays below this fraction of the
/// active `(batch, load_bucket)` best calibrated rung rate backs off its periodic refresh
/// interval exponentially when confirmed by a periodic refresh, resetting immediately if rates
/// shift.
const SPLIT_DOMINATED_RUNG_RATE_RATIO: f64 = 0.85;
const SPLIT_RATE_DECAY: f64 = 63.0 / 64.0;
/// EWMA decay for per-rung strictly-causal actual/predicted token yield ratio.
const SPLIT_YIELD_CAL_DECAY: f64 = 7.0 / 8.0;
/// Reset the per-rung yield-ratio accumulator on unbiased periodic refresh probes (`decay = 0.0`,
/// with `SPLIT_YIELD_CAL_PRIOR_TOKENS = 400` anchoring small-batch variance) so stale warm-up
/// yield drift cannot block a newly competitive rung after one steady refresh.
const SPLIT_REFRESH_YIELD_CAL_DECAY: f64 = 0.0;
/// Conjugate token-volume prior anchoring a cold or low-concurrency rung's yield
/// ratio toward `1.0` so small-batch binomial noise cannot cause thrash while wide
/// cohorts converge within 1–2 calibration probes.
const SPLIT_YIELD_CAL_PRIOR_TOKENS: f64 = 400.0;
/// Bounds on per-rung causal yield ratio calibration (`actual / predicted`).
const SPLIT_YIELD_CAL_MIN: f64 = 0.50;
const SPLIT_YIELD_CAL_MAX: f64 = 2.00;

#[inline]
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub(crate) const fn dp_ep_split_pair_index(u: usize, v: usize) -> usize {
    debug_assert!(u < v && v < MAX_DP_EP_SPLIT_RUNGS);
    u * (2 * MAX_DP_EP_SPLIT_RUNGS - u - 1) / 2 + (v - u - 1)
}

/// Quartile load bucket (`1..=4`) of active fleet lanes relative to lockstep fleet capacity
/// (`batch * world_size`), separating light vs saturated waves for wall-time modeling.
#[inline]
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub(crate) fn spec_load_bucket(fleet_lanes: usize, batch: usize, world_size: usize) -> usize {
    let cap = batch.saturating_mul(world_size);
    if fleet_lanes == 0 || cap == 0 {
        return 0;
    }
    let ratio = ((fleet_lanes.min(cap) as u128) * 4).div_ceil(cap as u128) as usize;
    ratio.clamp(1, 4)
}

/// Per-rank causal midpoint bid submitted to [`DpEpCoordinator::agree_split_verify_causal`].
#[derive(Clone, Debug)]
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub(crate) struct DpEpSplitMidpointBid {
    pub eligible: bool,
    pub batch: usize,
    pub token_capacity: usize,
    pub draft_tokens: usize,
    pub max_packed: usize,
    pub submitted_lanes: usize,
    pub total_ceiling: usize,
    /// Base pending rows plus one first-draft row per lane legally able to draft.
    pub first_draft_floor: usize,
    pub rung_count: usize,
    pub packeds: [usize; MAX_DP_EP_SPLIT_RUNGS],
    /// Strictly causal expected emitted tokens at each rung `u` (`expected_at[u]`), used
    /// strictly at rung `u` (`\mathcal{F}_{P_u}`-measurable) and to record the elected
    /// rung's predicted emission for post-verify per-rung yield calibration.
    pub expected_at: [f64; MAX_DP_EP_SPLIT_RUNGS],
    /// Upper-triangular marginal token-gain matrix `delta_e[dp_ep_split_pair_index(u, v)]`.
    /// Entries with `packeds[u] < first_draft_floor` are intentionally left at `0.0` because
    /// fleet election skips non-final rungs below `max_r(first_draft_floor)`.
    pub delta_e: [f64; MAX_DP_EP_SPLIT_PAIRS],
}

#[cfg_attr(not(feature = "server"), allow(dead_code))]
impl DpEpSplitMidpointBid {
    pub fn idle(
        batch: usize,
        token_capacity: usize,
        draft_tokens: usize,
        max_packed: usize,
    ) -> Self {
        Self {
            eligible: true,
            batch,
            token_capacity,
            draft_tokens,
            max_packed,
            submitted_lanes: 0,
            total_ceiling: 0,
            first_draft_floor: 0,
            rung_count: 0,
            packeds: [0; MAX_DP_EP_SPLIT_RUNGS],
            expected_at: [0.0; MAX_DP_EP_SPLIT_RUNGS],
            delta_e: [0.0; MAX_DP_EP_SPLIT_PAIRS],
        }
    }

    pub fn fallback(
        batch: usize,
        token_capacity: usize,
        draft_tokens: usize,
        max_packed: usize,
        submitted_lanes: usize,
    ) -> Self {
        let mut bid = Self::idle(batch, token_capacity, draft_tokens, max_packed);
        bid.eligible = false;
        bid.submitted_lanes = submitted_lanes;
        bid
    }
}

/// Post-verify per-rank telemetry folded into [`DpEpSplitWorldController`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub(crate) struct DpEpSplitRankOutcome {
    pub wave_step: u64,
    pub batch: usize,
    pub token_capacity: usize,
    pub draft_tokens: usize,
    pub packed: usize,
    pub submitted_lanes: usize,
    pub emitted_tokens: usize,
    pub wall_us: u64,
    pub steady: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct SplitRungTiming {
    wall_ring: [u64; SPLIT_WALL_RING_CAPACITY],
    wall_len: usize,
    wall_next: usize,
    wall_median: u64,
    steady_samples: u64,
    total_attempts: u64,
    last_used_step: u64,
    /// Fast EWMA of realized steady throughput (`rate_tokens / rate_micros`) observed strictly
    /// from completed prior rounds.
    rate_tokens: f64,
    rate_micros: f64,
    /// Exponential refresh backoff exponent (`0..=SPLIT_MAX_REFRESH_BACKOFF_SHIFT`), increased
    /// only when post-calibration periodic refreshes confirm heavy rate dominance.
    refresh_backoff_shift: u8,
    /// True only while a periodic refresh elected for this rung is in flight so Dinkelbach
    /// exploitation rounds (which carry round-`t` confidence selection bias) never increment
    /// backoff.
    pending_refresh_probe: bool,
    /// Decayed sum of clamped realized fleet tokens emitted on this rung.
    yield_actual_tokens: f64,
    /// Decayed sum of predicted fleet tokens accompanying `yield_actual_tokens`.
    yield_predicted_tokens: f64,
}

impl SplitRungTiming {
    fn push_wall(&mut self, wall_us: u64) {
        self.wall_ring[self.wall_next] = wall_us;
        self.wall_next = (self.wall_next + 1) % SPLIT_WALL_RING_CAPACITY;
        if self.wall_len < SPLIT_WALL_RING_CAPACITY {
            self.wall_len += 1;
        }
        let mut sorted = self.wall_ring;
        sorted[..self.wall_len].sort_unstable();
        self.wall_median = sorted[self.wall_len / 2];
        self.steady_samples = self.steady_samples.saturating_add(1);
    }

    /// Re-anchor the wall-time ring on an unbiased periodic refresh probe using an 80/20
    /// fresh/prior blend so a stale warm-up spike recovers in one refresh rather than waiting
    /// for three refreshes to overturn a 5-sample median.
    fn refresh_wall(&mut self, wall_us: u64) {
        let blended = if let Some(prev) = self.median_wall_us() {
            (u128::from(prev) + 4u128 * u128::from(wall_us) + 2) / 5
        } else {
            u128::from(wall_us)
        } as u64;
        let anchored = blended.max(1);
        self.wall_ring[0] = anchored;
        self.wall_len = 1;
        self.wall_next = 1 % SPLIT_WALL_RING_CAPACITY;
        self.wall_median = anchored;
        self.steady_samples = self.steady_samples.saturating_add(1);
    }

    fn median_wall_us(&self) -> Option<u64> {
        (self.wall_len != 0).then_some(self.wall_median)
    }

    fn realized_rate(&self) -> Option<f64> {
        (self.rate_micros > 1.0).then(|| self.rate_tokens / self.rate_micros)
    }

    fn observe_yield_with_decay(&mut self, actual: f64, predicted: f64, decay: f64) {
        if predicted <= 1.0 || actual <= 0.0 || !predicted.is_finite() {
            return;
        }
        let clamped_actual = actual.clamp(
            predicted * SPLIT_YIELD_CAL_MIN,
            predicted * SPLIT_YIELD_CAL_MAX,
        );
        self.yield_actual_tokens = self.yield_actual_tokens * decay + clamped_actual;
        self.yield_predicted_tokens = self.yield_predicted_tokens * decay + predicted;
    }

    fn yield_scale(&self) -> f64 {
        if self.yield_predicted_tokens <= 0.0 {
            return 1.0;
        }
        let num = self.yield_actual_tokens + SPLIT_YIELD_CAL_PRIOR_TOKENS;
        let den = self.yield_predicted_tokens + SPLIT_YIELD_CAL_PRIOR_TOKENS;
        (num / den).clamp(SPLIT_YIELD_CAL_MIN, SPLIT_YIELD_CAL_MAX)
    }

    fn effective_backoff_shift(&self, reference_rate: f64) -> u8 {
        if self.refresh_backoff_shift == 0 || reference_rate <= 0.0 {
            return 0;
        }
        if self
            .realized_rate()
            .is_some_and(|r| r < SPLIT_DOMINATED_RUNG_RATE_RATIO * reference_rate)
        {
            self.refresh_backoff_shift
                .min(SPLIT_MAX_REFRESH_BACKOFF_SHIFT)
        } else {
            0
        }
    }

    fn needs_probe(&self) -> bool {
        self.steady_samples < SPLIT_COST_PROBE_SAMPLES as u64
            && self.total_attempts < SPLIT_MAX_PROBE_ATTEMPTS
    }
}

#[derive(Clone, Copy, Debug)]
struct SplitWorldRate {
    tokens: f64,
    micros: f64,
}

impl SplitWorldRate {
    fn observe(&mut self, emitted: usize, wall_us: u64) {
        self.tokens = self.tokens * SPLIT_RATE_DECAY + emitted as f64;
        self.micros = self.micros * SPLIT_RATE_DECAY + wall_us.max(1) as f64;
    }

    fn rate(self) -> f64 {
        if self.micros > 1.0 {
            (self.tokens / self.micros).max(1e-6)
        } else {
            0.0005
        }
    }
}

/// Compact per-rank arrival tracker for `PendingSplitOutcome`: zero-alloc
/// `u64` bitmask for `world_size <= 64` (every production DP-EP cluster), with
/// a `Vec<bool>` fallback beyond 64 ranks.
#[derive(Clone, Debug)]
enum ReportedRanks {
    Mask(u64),
    Wide(Vec<bool>),
}

#[cfg_attr(not(feature = "server"), allow(dead_code))]
impl ReportedRanks {
    #[inline]
    fn new(world_size: usize) -> Self {
        if world_size <= 64 {
            Self::Mask(0)
        } else {
            Self::Wide(vec![false; world_size])
        }
    }

    /// Marks `rank` as reported, returning `true` on first arrival and `false`
    /// if `rank` had already reported.
    #[inline]
    fn mark(&mut self, rank: usize) -> bool {
        match self {
            Self::Mask(bits) => {
                let bit = 1u64 << rank;
                if (*bits & bit) != 0 {
                    false
                } else {
                    *bits |= bit;
                    true
                }
            }
            Self::Wide(flags) => {
                if flags[rank] {
                    false
                } else {
                    flags[rank] = true;
                    true
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
struct PendingSplitOutcome {
    batch: usize,
    token_capacity: usize,
    draft_tokens: usize,
    packed: usize,
    reported_ranks: ReportedRanks,
    count: usize,
    fleet_lanes: usize,
    fleet_emitted: usize,
    max_wall_us: u64,
    all_steady: bool,
}

type SplitBucketKey = (usize, usize, usize, usize);

#[derive(Clone, Copy)]
enum SplitLinearFallback {
    /// Linear least-squares fit (`intercept + slope * packed`) across >= 2 calibrated rungs.
    Line { intercept: f64, slope: f64 },
    /// Single-point scaling from one calibrated rung `(packed, median_us)`.
    Single { packed: usize, median_us: f64 },
    /// Uncalibrated analytic prior `12_000 + 300 * packed`.
    Prior,
}

impl SplitLinearFallback {
    fn from_rungs(rungs: &[(usize, SplitRungTiming)]) -> Self {
        let mut count = 0usize;
        let mut sum_x = 0.0f64;
        let mut sum_y = 0.0f64;
        let mut last = (0usize, 0.0f64);
        for &(p, ref stats) in rungs {
            if let Some(med) = stats.median_wall_us() {
                count += 1;
                sum_x += p as f64;
                sum_y += med as f64;
                last = (p, med as f64);
            }
        }
        if count >= 2 {
            let mx = sum_x / count as f64;
            let my = sum_y / count as f64;
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for &(p, ref stats) in rungs {
                if let Some(med) = stats.median_wall_us() {
                    let dx = p as f64 - mx;
                    num += dx * (med as f64 - my);
                    den += dx * dx;
                }
            }
            if den > 1e-9 {
                let slope = (num / den).max(1.0);
                let intercept = my - slope * mx;
                return Self::Line { intercept, slope };
            }
        }
        if count == 1 && last.0 > 0 {
            return Self::Single {
                packed: last.0,
                median_us: last.1,
            };
        }
        Self::Prior
    }

    #[inline]
    fn estimate(self, packed: usize) -> f64 {
        match self {
            Self::Line { intercept, slope } => (intercept + slope * packed as f64).max(100.0),
            Self::Single {
                packed: last_p,
                median_us,
            } => {
                let scale = 0.6 + 0.4 * (packed as f64 / last_p as f64);
                (median_us * scale).max(100.0)
            }
            Self::Prior => 12_000.0 + 300.0 * packed as f64,
        }
    }
}

/// Consolidated per-`(batch, token_capacity, draft_tokens, load_bucket)` controller state.
///
/// Storing all rungs (typically 2..=12, sorted ascending by `packed`) alongside the bucket's
/// rate, refresh counter, and last prediction turns ~35 per-wave `BTreeMap` traversals into
/// a single hash lookup and preserves exact ascending-`packed` floating-point reduction order.
#[derive(Debug, Default)]
struct SplitBucketState {
    rungs: Vec<(usize, SplitRungTiming)>,
    rate: Option<SplitWorldRate>,
    steps_since_refresh: u64,
    /// `(step_key, packed, raw_expected_emitted)` from the most recent `elect()`, consumed only
    /// when the exact matching non-chained `(wave_step == step_key, packed)` steady outcome commits.
    last_elected_prediction: Option<(u64, usize, f64)>,
}

#[cfg_attr(not(feature = "server"), allow(dead_code))]
impl SplitBucketState {
    #[inline]
    fn find_rung(&self, packed: usize) -> std::result::Result<usize, usize> {
        self.rungs.binary_search_by_key(&packed, |&(p, _)| p)
    }

    #[inline]
    fn get_rung(&self, packed: usize) -> Option<&SplitRungTiming> {
        self.find_rung(packed).ok().map(|idx| &self.rungs[idx].1)
    }

    #[inline]
    fn get_rung_mut(&mut self, packed: usize) -> Option<&mut SplitRungTiming> {
        self.find_rung(packed)
            .ok()
            .map(|idx| &mut self.rungs[idx].1)
    }

    #[inline]
    fn get_or_insert_rung_index(&mut self, packed: usize) -> usize {
        match self.find_rung(packed) {
            Ok(idx) => idx,
            Err(pos) => {
                self.rungs.insert(pos, (packed, SplitRungTiming::default()));
                pos
            }
        }
    }

    fn best_rung_rate(&self) -> f64 {
        let mut best = 0.0f64;
        for &(_, ref stats) in &self.rungs {
            if stats.steady_samples >= SPLIT_COST_PROBE_SAMPLES as u64
                && let Some(rate) = stats.realized_rate()
                && rate > best
            {
                best = rate;
            }
        }
        best
    }

    #[inline]
    fn lambda_for(&self, fleet_lanes: usize) -> f64 {
        if let Some(rate) = self.rate {
            return rate.rate();
        }
        let approx_tok = (fleet_lanes.max(1) as f64) * 3.5;
        let approx_us = 12_000.0 + 1_500.0 * (fleet_lanes.max(1) as f64);
        approx_tok / approx_us
    }
}

/// World-shared load-bucketed timing and causal joint-filtration Dinkelbach controller
/// for lockstep wide DP-EP split verification.
#[derive(Debug)]
pub(crate) struct DpEpSplitWorldController {
    world_size: usize,
    buckets: HashMap<SplitBucketKey, SplitBucketState, BuildHasherDefault<FastDpEpHasher>>,
    /// Reusable flat buffer for active in-flight wave-step outcomes (usually 0..=2 entries),
    /// avoiding per-wave `BTreeMap` node allocations and frees.
    pending_outcomes: Vec<(u64, PendingSplitOutcome)>,
}

#[cfg_attr(not(feature = "server"), allow(dead_code))]
impl DpEpSplitWorldController {
    pub fn new(world_size: usize) -> Self {
        Self {
            world_size: world_size.max(1),
            buckets: HashMap::with_hasher(BuildHasherDefault::default()),
            pending_outcomes: Vec::with_capacity(8),
        }
    }

    pub fn record_outcome(&mut self, rank: usize, outcome: DpEpSplitRankOutcome) {
        if rank >= self.world_size || outcome.batch == 0 || outcome.packed == 0 {
            return;
        }
        const CHAINED_TAG_BIT: u64 = 1u64 << 63;
        let tag = outcome.wave_step & CHAINED_TAG_BIT;
        let seq = outcome.wave_step & !CHAINED_TAG_BIT;
        let floor = seq.saturating_sub(4);
        // Prune only within the same wave-step tag space so bit-63 chained wave outcomes
        // never evict in-flight non-chained midpoint outcomes.
        if floor > 0 && !self.pending_outcomes.is_empty() {
            self.pending_outcomes.retain(|&(step, _)| {
                (step & CHAINED_TAG_BIT) != tag || (step & !CHAINED_TAG_BIT) >= floor
            });
        }

        let idx = if let Some(pos) = self
            .pending_outcomes
            .iter()
            .position(|&(step, _)| step == outcome.wave_step)
        {
            pos
        } else {
            let pos = self.pending_outcomes.len();
            self.pending_outcomes.push((
                outcome.wave_step,
                PendingSplitOutcome {
                    batch: outcome.batch,
                    token_capacity: outcome.token_capacity,
                    draft_tokens: outcome.draft_tokens,
                    packed: outcome.packed,
                    reported_ranks: ReportedRanks::new(self.world_size),
                    count: 0,
                    fleet_lanes: 0,
                    fleet_emitted: 0,
                    max_wall_us: 0,
                    all_steady: true,
                },
            ));
            pos
        };
        let entry = &mut self.pending_outcomes[idx].1;
        if entry.batch != outcome.batch
            || entry.token_capacity != outcome.token_capacity
            || entry.draft_tokens != outcome.draft_tokens
            || entry.packed != outcome.packed
        {
            return;
        }
        if !entry.reported_ranks.mark(rank) {
            return;
        }
        entry.count += 1;
        entry.fleet_lanes = entry.fleet_lanes.saturating_add(outcome.submitted_lanes);
        entry.fleet_emitted = entry.fleet_emitted.saturating_add(outcome.emitted_tokens);
        entry.max_wall_us = entry.max_wall_us.max(outcome.wall_us);
        entry.all_steady &= outcome.steady;

        if entry.count == self.world_size {
            let (wave_step, done) = self.pending_outcomes.swap_remove(idx);
            self.commit_fleet_outcome(wave_step, done);
        }
    }

    fn commit_fleet_outcome(&mut self, wave_step: u64, done: PendingSplitOutcome) {
        let lb = spec_load_bucket(done.fleet_lanes, done.batch, self.world_size);
        if lb == 0 || done.batch == 0 || done.packed == 0 {
            return;
        }
        let bucket_key = (done.batch, done.token_capacity, done.draft_tokens, lb);
        let bucket = self.buckets.entry(bucket_key).or_default();
        // Chained wide waves carry bit 63 set (`CHAINED_SPLIT_WAVE_STEP_TAG`) and never call
        // `elect()`; leave any midpoint prediction untouched and require exact `wave_step` +
        // `packed` equality before consuming a midpoint prediction.
        let pred_emitted = if (wave_step & (1u64 << 63)) != 0 {
            None
        } else {
            bucket
                .last_elected_prediction
                .take()
                .filter(|&(step, p, _)| step == wave_step && p == done.packed)
                .map(|(_, _, pred)| pred)
        };
        let rung_idx = bucket.get_or_insert_rung_index(done.packed);
        let was_refresh_probe;
        let check_backoff;
        {
            let stats = &mut bucket.rungs[rung_idx].1;
            stats.total_attempts = stats.total_attempts.saturating_add(1);
            was_refresh_probe = stats.pending_refresh_probe;
            stats.pending_refresh_probe = false;
            if done.all_steady && done.max_wall_us > 0 {
                if was_refresh_probe {
                    stats.refresh_wall(done.max_wall_us);
                    stats.rate_tokens = done.fleet_emitted as f64;
                    stats.rate_micros = done.max_wall_us as f64;
                    if let Some(pred) = pred_emitted {
                        stats.observe_yield_with_decay(
                            done.fleet_emitted as f64,
                            pred,
                            SPLIT_REFRESH_YIELD_CAL_DECAY,
                        );
                    }
                } else {
                    stats.push_wall(done.max_wall_us);
                    stats.rate_tokens = stats.rate_tokens * 0.5 + done.fleet_emitted as f64;
                    stats.rate_micros = stats.rate_micros * 0.5 + done.max_wall_us as f64;
                    if let Some(pred) = pred_emitted {
                        stats.observe_yield_with_decay(
                            done.fleet_emitted as f64,
                            pred,
                            SPLIT_YIELD_CAL_DECAY,
                        );
                    }
                }
                bucket
                    .rate
                    .get_or_insert(SplitWorldRate {
                        tokens: done.fleet_emitted as f64 * 4.0,
                        micros: done.max_wall_us as f64 * 4.0,
                    })
                    .observe(done.fleet_emitted, done.max_wall_us);
                check_backoff = stats.steady_samples > SPLIT_COST_PROBE_SAMPLES as u64
                    && (was_refresh_probe || stats.refresh_backoff_shift > 0);
            } else {
                check_backoff = false;
            }
        }
        if check_backoff {
            let best_rate = bucket.best_rung_rate();
            let stats = &mut bucket.rungs[rung_idx].1;
            let dominated = best_rate > 0.0
                && stats
                    .realized_rate()
                    .is_some_and(|r| r < SPLIT_DOMINATED_RUNG_RATE_RATIO * best_rate);
            if !dominated {
                stats.refresh_backoff_shift = 0;
            } else if was_refresh_probe {
                stats.refresh_backoff_shift = stats
                    .refresh_backoff_shift
                    .saturating_add(1)
                    .min(SPLIT_MAX_REFRESH_BACKOFF_SHIFT);
            }
        }
    }

    /// Elects the fleet-optimal Phase-2 `packed_token_capacity` across all `W` ranks using
    /// active 2-sample rung calibration, 64-step causal refresh, and exact joint-filtration
    /// causal Dinkelbach stopping.
    pub fn elect(&mut self, bids: &[DpEpSplitMidpointBid], step_key: u64) -> usize {
        let Some(first) = bids.first() else {
            return 1;
        };
        let batch = first.batch;
        let token_capacity = first.token_capacity;
        let draft_tokens = first.draft_tokens;
        let max_packed = first.max_packed;
        if batch == 0
            || max_packed == 0
            || bids.iter().any(|b| {
                !b.eligible
                    || b.batch != batch
                    || b.token_capacity != token_capacity
                    || b.draft_tokens != draft_tokens
                    || b.max_packed != max_packed
            })
        {
            return max_packed.max(1);
        }

        let mut shared_rungs: Option<(usize, [usize; MAX_DP_EP_SPLIT_RUNGS])> = None;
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
            if b.rung_count == 0 || b.rung_count > MAX_DP_EP_SPLIT_RUNGS {
                return max_packed;
            }
            match shared_rungs {
                None => shared_rungs = Some((b.rung_count, b.packeds)),
                Some((n, p)) if n == b.rung_count && p[..n] == b.packeds[..n] => {}
                Some(_) => return max_packed,
            }
        }
        let Some((rung_count, packeds)) = shared_rungs else {
            return max_packed;
        };
        if fleet_lanes == 0 || max_rank_lanes == 0 {
            return max_packed;
        }
        let load_bucket = spec_load_bucket(fleet_lanes, batch, bids.len());
        if load_bucket == 0 {
            return max_packed;
        }

        let mut kept = [0usize; MAX_DP_EP_SPLIT_RUNGS];
        let mut kept_len = 0usize;
        for (u, &p) in packeds.iter().enumerate().take(rung_count) {
            if p < max_rank_lanes || p > max_packed {
                continue;
            }
            if p != max_packed && p < min_packed {
                continue;
            }
            if kept_len > 0 && packeds[kept[kept_len - 1]] >= max_rank_ceiling {
                break;
            }
            kept[kept_len] = u;
            kept_len += 1;
        }
        if kept_len == 0 {
            return max_packed;
        }

        let fleet_expected = |u: usize| -> f64 {
            bids.iter()
                .filter(|b| b.submitted_lanes > 0)
                .map(|b| b.expected_at[u])
                .sum()
        };
        let finish = |bucket: &mut SplitBucketState, u: usize, periodic_refresh: bool| -> usize {
            let p = packeds[u];
            let raw_expected = fleet_expected(u);
            let idx = bucket.get_or_insert_rung_index(p);
            let entry = &mut bucket.rungs[idx].1;
            entry.last_used_step = entry.last_used_step.max(step_key);
            entry.pending_refresh_probe = periodic_refresh;
            bucket.last_elected_prediction = Some((step_key, p, raw_expected));
            p
        };

        let bucket = self
            .buckets
            .entry((batch, token_capacity, draft_tokens, load_bucket))
            .or_default();

        if kept_len == 1 {
            return finish(bucket, kept[0], false);
        }

        // 1. Causal active probing widest -> narrowest so lambda anchors on the widest rung
        //    immediately and every eligible rung collects 2 steady samples without trapping.
        for &u in kept[..kept_len].iter().rev() {
            if bucket
                .get_rung(packeds[u])
                .is_none_or(SplitRungTiming::needs_probe)
            {
                return finish(bucket, u, false);
            }
        }

        // 2. Strictly causal periodic refresh every `SPLIT_REFRESH_INTERVAL_STEPS` steady steps,
        //    checked before inspecting round `t`'s `delta_e`. Resets the counter unconditionally
        //    on each 64-step tick so backed-off buckets never rescan rungs on every `elect()`.
        //    Heavily dominated rungs (`rung_rate < 0.85 * best_rung_rate`, confirmed by a periodic
        //    refresh) back off exponentially (`64 -> 128 -> 256` steps) using only
        //    completed prior outcomes, resetting immediately if `best_rung_rate` drops into range.
        bucket.steps_since_refresh = bucket.steps_since_refresh.saturating_add(1);
        if bucket.steps_since_refresh >= SPLIT_REFRESH_INTERVAL_STEPS {
            bucket.steps_since_refresh = 0;
            // Scope reference best rate to active `kept[..kept_len]` rungs so an excluded rung's
            // frozen rate never backs off currently eligible rungs.
            let mut best_rate = 0.0f64;
            for &u in &kept[..kept_len] {
                if let Some(st) = bucket.get_rung(packeds[u])
                    && st.steady_samples >= SPLIT_COST_PROBE_SAMPLES as u64
                    && let Some(rate) = st.realized_rate()
                    && rate > best_rate
                {
                    best_rate = rate;
                }
            }
            let mut stalest_overall: Option<(usize, u64, usize, u8, u64)> = None;
            let mut stalest_due: Option<(usize, u64, usize)> = None;
            for &u in &kept[..kept_len] {
                let p = packeds[u];
                let (last, shift) = if let Some(st) = bucket.get_rung_mut(p) {
                    let eff = st.effective_backoff_shift(best_rate);
                    if eff == 0 && st.refresh_backoff_shift != 0 {
                        st.refresh_backoff_shift = 0;
                    }
                    (st.last_used_step, eff)
                } else {
                    (0, 0)
                };
                let age = step_key.saturating_sub(last);
                let interval = SPLIT_REFRESH_INTERVAL_STEPS << shift;
                if stalest_overall.is_none_or(|(_, bl, bp, _, _)| {
                    (last, std::cmp::Reverse(p)) < (bl, std::cmp::Reverse(bp))
                }) {
                    stalest_overall = Some((u, last, p, shift, age));
                }
                if age >= interval
                    && stalest_due.is_none_or(|(_, bl, bp)| {
                        (last, std::cmp::Reverse(p)) < (bl, std::cmp::Reverse(bp))
                    })
                {
                    stalest_due = Some((u, last, p));
                }
            }
            let probe_u = match stalest_overall {
                Some((u, _, _, 0, _)) => Some(u),
                Some((u, _, _, shift, age))
                    if age >= (SPLIT_REFRESH_INTERVAL_STEPS << shift) =>
                {
                    Some(u)
                }
                _ => stalest_due.map(|(u, _, _)| u),
            };
            if let Some(u) = probe_u {
                return finish(bucket, u, true);
            }
        }

        // 3. Exact joint-filtration causal Dinkelbach stopping rule across all ranks,
        //    calibrated by each rung's strictly `\mathcal{F}_{t-1}`-measurable
        //    `actual / predicted` yield ratio (anchored strictly on the
        //    `\mathcal{F}_{P_u}`-measurable forecast `exp_u + raw_delta` so un-admitted
        //    future confidences in `expected_at[v]` are never inspected).
        let lambda = bucket.lambda_for(fleet_lanes);
        let mut rung_us = [0.0f64; MAX_DP_EP_SPLIT_RUNGS];
        let mut yield_scales = [1.0f64; MAX_DP_EP_SPLIT_RUNGS];
        let mut linear_fallback: Option<SplitLinearFallback> = None;
        for (k, &u) in kept.iter().enumerate().take(kept_len) {
            let p = packeds[u];
            if let Some(stats) = bucket.get_rung(p) {
                yield_scales[k] = stats.yield_scale();
                if let Some(med) = stats.median_wall_us() {
                    rung_us[k] = med.max(1) as f64;
                    continue;
                }
            }
            let fb = *linear_fallback
                .get_or_insert_with(|| SplitLinearFallback::from_rungs(&bucket.rungs));
            rung_us[k] = fb.estimate(p);
        }
        let mut chosen_k = 0usize;
        for k in 0..kept_len {
            chosen_k = k;
            if k + 1 >= kept_len {
                break;
            }
            let u = kept[k];
            let p_u = packeds[u];
            if p_u >= max_rank_ceiling {
                break;
            }
            let t_u = rung_us[k];
            let exp_u = fleet_expected(u);
            let bias_u = exp_u * (yield_scales[k] - 1.0);
            let mut upgrade = false;
            for (v_idx, &v) in kept.iter().enumerate().take(kept_len).skip(k + 1) {
                let t_v = rung_us[v_idx];
                let idx = dp_ep_split_pair_index(u, v);
                let raw_delta: f64 = bids
                    .iter()
                    .filter(|b| b.submitted_lanes > 0)
                    .map(|b| b.delta_e[idx])
                    .sum();
                let bias_v = (exp_u + raw_delta) * (yield_scales[v_idx] - 1.0);
                let delta_e = (raw_delta + (bias_v - bias_u)).max(0.0);
                if delta_e - lambda * (t_v - t_u) > 0.0 {
                    upgrade = true;
                    break;
                }
            }
            if !upgrade {
                break;
            }
        }
        finish(bucket, kept[chosen_k], false)
    }

    #[cfg(test)]
    fn steps_since_refresh_for(&self, key: SplitBucketKey) -> Option<u64> {
        self.buckets.get(&key).map(|b| b.steps_since_refresh)
    }

    #[cfg(test)]
    fn clear_steps_since_refresh(&mut self) {
        for bucket in self.buckets.values_mut() {
            bucket.steps_since_refresh = 0;
        }
    }

    #[cfg(test)]
    fn rung_stats(&self, key: (usize, usize, usize, usize, usize)) -> &SplitRungTiming {
        let (b, w, d, p, lb) = key;
        self.buckets[&(b, w, d, lb)].get_rung(p).unwrap()
    }

    #[cfg(test)]
    fn rung_stats_mut(
        &mut self,
        key: (usize, usize, usize, usize, usize),
    ) -> Option<&mut SplitRungTiming> {
        let (b, w, d, p, lb) = key;
        self.buckets.get_mut(&(b, w, d, lb))?.get_rung_mut(p)
    }

    #[cfg(test)]
    fn has_last_elected_prediction(&self, key: SplitBucketKey) -> bool {
        self.buckets
            .get(&key)
            .is_some_and(|b| b.last_elected_prediction.is_some())
    }

    #[cfg(test)]
    fn has_pending_outcome(&self, wave_step: u64) -> bool {
        self.pending_outcomes
            .iter()
            .any(|&(step, _)| step == wave_step)
    }
}

/// Paired phase-1 proposal and sorted phase-2 verifiers discovered from the manifest
/// within one graph family (`is_narrow = false` for wide, `is_narrow = true` for narrow).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DpEpSplitLadder {
    pub is_narrow: bool,
    pub batch_capacity: usize,
    pub token_capacity: usize,
    pub draft_tokens: usize,
    pub proposal_graph: usize,
    /// Sorted strictly ascending by `packed_token_capacity`.
    pub verifiers: Vec<DpEpVerifyEntry>,
}

impl DpEpSplitLadder {
    /// Returns the verifier entry whose `packed_token_capacity` is the tightest
    /// cover for `target_tokens` (clamped to the ladder's maximum verifier capacity).
    pub fn verifier_for_demand(&self, target_tokens: usize) -> DpEpVerifyEntry {
        self.verifiers
            .iter()
            .copied()
            .find(|entry| entry.packed_token_capacity >= target_tokens)
            .unwrap_or_else(|| *self.verifiers.last().unwrap())
    }

    /// Returns the tightest verifier entry covering `target_tokens` whose
    /// `packed_token_capacity <= max_budget`, or the largest verifier
    /// `<= max_budget` when `target_tokens` exceeds `max_budget`.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn verifier_for_demand_capped(
        &self,
        target_tokens: usize,
        max_budget: usize,
    ) -> Option<DpEpVerifyEntry> {
        let mut largest_within: Option<DpEpVerifyEntry> = None;
        for &entry in &self.verifiers {
            if entry.packed_token_capacity > max_budget {
                break;
            }
            if entry.packed_token_capacity >= target_tokens {
                return Some(entry);
            }
            largest_within = Some(entry);
        }
        largest_within
    }

    /// Smallest single-strip `FullMainOnly` verifier capacity in this ladder
    /// that can cover at least `min_tokens`.
    pub fn min_single_strip_verify_budget(
        &self,
        catalog: &DpEpCatalog,
        min_tokens: usize,
    ) -> Option<usize> {
        self.verifiers
            .iter()
            .find(|entry| {
                entry.packed_token_capacity >= min_tokens && {
                    let info = catalog.graph(entry.graph_index);
                    info.collective_class == CollectiveClass::FullMainOnly && info.single_strip
                }
            })
            .map(|entry| entry.packed_token_capacity)
    }

    /// Largest single-strip `FullMainOnly` verifier capacity in this ladder
    /// within `min_tokens..=max_budget`.
    pub fn max_single_strip_verify_budget(
        &self,
        catalog: &DpEpCatalog,
        min_tokens: usize,
        max_budget: usize,
    ) -> Option<usize> {
        self.verifiers
            .iter()
            .rev()
            .find(|entry| {
                entry.packed_token_capacity >= min_tokens
                    && entry.packed_token_capacity <= max_budget
                    && {
                        let info = catalog.graph(entry.graph_index);
                        info.collective_class == CollectiveClass::FullMainOnly && info.single_strip
                    }
            })
            .map(|entry| entry.packed_token_capacity)
    }

    pub fn max_packed_token_capacity(&self) -> usize {
        self.verifiers.last().unwrap().packed_token_capacity
    }
}

/// Per-graph collective metadata derived solely from [`ExecutionManifest`] and
/// [`ParallelismContract`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DpEpGraphInfo {
    pub index: usize,
    pub kind: GraphKind,
    pub collective_class: CollectiveClass,
    pub role: Option<SpeculativeRole>,
    pub binds_packed_grammar_mask: bool,
    pub batch_capacity: usize,
    pub token_capacity: usize,
    pub packed_token_capacity: usize,
    pub prefill_capacity: usize,
    pub confidence_width: usize,
    pub draft_tokens: usize,
    pub effective_tokens: usize,
    pub single_strip: bool,
    pub packed_prefill: bool,
    pub is_narrow: bool,
}

/// Manifest-derived DP-EP graph catalog shared by every rank thread.
#[derive(Clone, Debug)]
pub(crate) struct DpEpCatalog {
    pub world_size: usize,
    pub ep_hetero_recv_tokens: usize,
    #[allow(dead_code)]
    pub ep_max_local_tokens: usize,
    /// Resolved single-strip token cap used for heterogeneous eligibility:
    /// `0` when `ep_hetero_recv_tokens == 0`, otherwise `ep_max_local_tokens`
    /// if positive or [`DEFAULT_EP_MAX_LOCAL_TOKENS`] when omitted.
    pub effective_ep_max_local_tokens: usize,
    pub dp_ep_narrow_max_fleet_concurrency: usize,
    pub graphs: Vec<DpEpGraphInfo>,
    pub wide_indices: Vec<usize>,
    pub narrow_indices: Vec<usize>,
    pub split_ladders: Vec<DpEpSplitLadder>,
    pub zero_live_full_main: Option<usize>,
    pub zero_live_encoder: Option<usize>,
    /// True when the wide catalog contains at least one packed `Prefill` graph with no
    /// matching wide packed `TerminalPrefill` twin of the same `(B, W, P)` geometry.
    pub has_standalone_packed_prefill: bool,
    /// Pre-sorted wide single-lane `FullMainOnly` prefill graph indices (`TerminalPrefill`
    /// and standalone `Prefill` with no terminal twin) ascending by `(token_capacity, index)`.
    pub single_full_main_prefill_indices: Vec<usize>,
    /// Pre-sorted wide single-lane `EncoderOnly` prefill graph indices (`Prefill` with a
    /// matching `TerminalPrefill` twin) ascending by `(token_capacity, index)`.
    pub single_encoder_prefill_indices: Vec<usize>,
    /// Wide packed `FullMainOnly` prefill graph indices (`TerminalPrefill` and standalone
    /// packed `Prefill` with no terminal twin).
    pub packed_full_main_prefill_indices: Vec<usize>,
    /// Wide packed `EncoderOnly` prefill graph indices (`Prefill` with a matching
    /// `TerminalPrefill` twin).
    pub packed_encoder_prefill_indices: Vec<usize>,
    /// Wide packed `Prefill` graph indices (`batch_capacity >= 2`).
    pub packed_prefill_indices: Vec<usize>,
    /// Wide packed `TerminalPrefill` graph indices (`batch_capacity >= 2`).
    pub packed_terminal_prefill_indices: Vec<usize>,
    /// Wide `Decode` graph indices.
    pub decode_indices: Vec<usize>,
    /// Wide `Speculative` graph indices.
    pub speculative_indices: Vec<usize>,
    /// Wide width-one `Speculative` graph indices sorted ascending by `(batch_capacity, index)`.
    pub width_one_speculative_indices: Vec<usize>,
}

impl DpEpCatalog {
    pub fn from_manifest(
        manifest: &ExecutionManifest,
        parallelism: ParallelismContract,
    ) -> Result<Self> {
        let ParallelismContract::DpEp {
            world_size,
            ep_hetero_recv_tokens,
            ep_max_local_tokens,
            dp_ep_narrow_max_fleet_concurrency,
        } = parallelism
        else {
            return Err("DP-EP catalog requires a DP-EP parallelism contract".into());
        };
        parallelism.validate()?;
        let effective_ep_max_local_tokens = if ep_hetero_recv_tokens == 0 {
            0
        } else if ep_max_local_tokens > 0 {
            ep_max_local_tokens
        } else {
            DEFAULT_EP_MAX_LOCAL_TOKENS
        };
        let mut graphs = Vec::with_capacity(manifest.graphs.len());
        let mut wide_indices = Vec::new();
        let mut narrow_indices = Vec::new();
        let mut split_proposals: BTreeMap<(bool, usize, usize, usize), usize> = BTreeMap::new();
        let mut split_verifiers: BTreeMap<(bool, usize, usize, usize), Vec<DpEpVerifyEntry>> =
            BTreeMap::new();
        for (index, graph) in manifest.graphs.iter().enumerate() {
            // Compile-time guard: DP-EP wave election assumes general sampling graphs.
            // Any future non-General variant must be explicitly handled or rejected here.
            match graph.sampling_mode {
                SamplingMode::General => {}
            }
            let collective_class = manifest.collective_class(graph);
            let role = manifest.speculative_role(graph);
            let binds_packed_grammar_mask = graph
                .input_bindings
                .iter()
                .any(|binding| binding.buffer_name == "packed_grammar_mask");
            let packed_prefill =
                matches!(graph.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
                    && graph.batch_capacity >= 2
                    && graph.packed_token_capacity > 0;
            let effective_tokens = if role == Some(SpeculativeRole::SplitProposal) {
                graph.batch_capacity.saturating_mul(graph.token_capacity)
            } else {
                graph.packed_tokens()
            };
            // Single-strip eligibility fails closed when `ep_hetero_recv_tokens == 0`,
            // honors explicit `ep_max_local_tokens` when declared (including 2047 for
            // `ep_ping_pong = true`), and otherwise uses the exporter default (4096).
            let single_strip = effective_ep_max_local_tokens > 0
                && effective_tokens <= effective_ep_max_local_tokens;
            let is_narrow = graph.is_narrow();
            if is_narrow {
                narrow_indices.push(index);
            } else {
                wide_indices.push(index);
            }
            let split_key = (
                is_narrow,
                graph.batch_capacity,
                graph.token_capacity,
                graph.draft_tokens,
            );
            match role {
                Some(SpeculativeRole::SplitProposal) => {
                    split_proposals.entry(split_key).or_insert(index);
                }
                Some(SpeculativeRole::SplitVerify) => {
                    split_verifiers
                        .entry(split_key)
                        .or_default()
                        .push(DpEpVerifyEntry {
                            graph_index: index,
                            packed_token_capacity: graph.packed_token_capacity,
                            binds_packed_grammar_mask,
                        });
                }
                _ => {}
            }
            graphs.push(DpEpGraphInfo {
                index,
                kind: graph.kind,
                collective_class,
                role,
                binds_packed_grammar_mask,
                batch_capacity: graph.batch_capacity,
                token_capacity: graph.token_capacity,
                packed_token_capacity: graph.packed_token_capacity,
                prefill_capacity: graph.prefill_capacity,
                confidence_width: graph.confidence_width,
                draft_tokens: graph.draft_tokens,
                effective_tokens,
                single_strip,
                packed_prefill,
                is_narrow,
            });
        }
        if dp_ep_narrow_max_fleet_concurrency > 0 && narrow_indices.is_empty() {
            return Err("dual-catalog DP-EP deployment declares dp_ep_narrow_max_fleet_concurrency > 0 but has no narrow-* graphs".into());
        }
        if dp_ep_narrow_max_fleet_concurrency == 0 && !narrow_indices.is_empty() {
            return Err("pure DP-EP deployment contains narrow-* graphs without dp_ep_narrow_max_fleet_concurrency > 0".into());
        }
        let mut split_ladders = Vec::new();
        for (key, proposal_graph) in split_proposals {
            let Some(mut entries) = split_verifiers.remove(&key) else {
                continue;
            };
            entries.sort_by_key(|entry| (entry.packed_token_capacity, entry.graph_index));
            entries.dedup_by_key(|entry| entry.packed_token_capacity);
            if !entries.is_empty() {
                split_ladders.push(DpEpSplitLadder {
                    is_narrow: key.0,
                    batch_capacity: key.1,
                    token_capacity: key.2,
                    draft_tokens: key.3,
                    proposal_graph,
                    verifiers: entries,
                });
            }
        }
        let zero_live_full_main = graphs
            .iter()
            .filter(|g| {
                !g.is_narrow
                    && g.kind != GraphKind::ScoredPrefill
                    && !matches!(
                        g.role,
                        Some(SpeculativeRole::SplitProposal | SpeculativeRole::SplitVerify)
                    )
                    && g.collective_class == CollectiveClass::FullMainOnly
                    && g.single_strip
            })
            .min_by_key(|g| (g.effective_tokens, g.batch_capacity, g.index))
            .map(|g| g.index);
        let zero_live_encoder = graphs
            .iter()
            .filter(|g| {
                !g.is_narrow
                    && g.kind != GraphKind::ScoredPrefill
                    && !matches!(
                        g.role,
                        Some(SpeculativeRole::SplitProposal | SpeculativeRole::SplitVerify)
                    )
                    && g.collective_class == CollectiveClass::EncoderOnly
                    && g.single_strip
            })
            .min_by_key(|g| (g.effective_tokens, g.batch_capacity, g.index))
            .map(|g| g.index);

        let mut single_full_main_prefill_indices = Vec::new();
        let mut single_encoder_prefill_indices = Vec::new();
        let mut packed_full_main_prefill_indices = Vec::new();
        let mut packed_encoder_prefill_indices = Vec::new();
        let mut packed_prefill_indices = Vec::new();
        let mut packed_terminal_prefill_indices = Vec::new();
        let mut decode_indices = Vec::new();
        let mut speculative_indices = Vec::new();
        let mut width_one_speculative_indices = Vec::new();
        for g in &graphs {
            if g.is_narrow {
                continue;
            }
            match g.kind {
                GraphKind::Prefill if g.packed_prefill => {
                    packed_prefill_indices.push(g.index);
                    match g.collective_class {
                        CollectiveClass::FullMainOnly => {
                            packed_full_main_prefill_indices.push(g.index);
                        }
                        CollectiveClass::EncoderOnly => {
                            packed_encoder_prefill_indices.push(g.index);
                        }
                        _ => {}
                    }
                }
                GraphKind::TerminalPrefill if g.packed_prefill => {
                    packed_terminal_prefill_indices.push(g.index);
                    if g.collective_class == CollectiveClass::FullMainOnly {
                        packed_full_main_prefill_indices.push(g.index);
                    }
                }
                GraphKind::Prefill | GraphKind::TerminalPrefill if g.batch_capacity == 1 => {
                    match g.collective_class {
                        CollectiveClass::FullMainOnly => {
                            single_full_main_prefill_indices.push(g.index);
                        }
                        CollectiveClass::EncoderOnly => {
                            single_encoder_prefill_indices.push(g.index);
                        }
                        _ => {}
                    }
                }
                GraphKind::Decode => decode_indices.push(g.index),
                GraphKind::Speculative => {
                    speculative_indices.push(g.index);
                    if g.token_capacity == 1 {
                        width_one_speculative_indices.push(g.index);
                    }
                }
                _ => {}
            }
        }
        single_full_main_prefill_indices.sort_by_key(|&idx| (graphs[idx].token_capacity, idx));
        single_encoder_prefill_indices.sort_by_key(|&idx| (graphs[idx].token_capacity, idx));
        width_one_speculative_indices.sort_by_key(|&idx| (graphs[idx].batch_capacity, idx));

        let has_standalone_packed_prefill = packed_prefill_indices.iter().any(|&idx| {
            let g = &graphs[idx];
            !packed_terminal_prefill_indices.iter().any(|&twin_idx| {
                let twin = &graphs[twin_idx];
                twin.batch_capacity == g.batch_capacity
                    && twin.token_capacity == g.token_capacity
                    && twin.packed_token_capacity == g.packed_token_capacity
            })
        });

        Ok(Self {
            world_size,
            ep_hetero_recv_tokens,
            ep_max_local_tokens,
            effective_ep_max_local_tokens,
            dp_ep_narrow_max_fleet_concurrency,
            graphs,
            wide_indices,
            narrow_indices,
            split_ladders,
            zero_live_full_main,
            zero_live_encoder,
            has_standalone_packed_prefill,
            single_full_main_prefill_indices,
            single_encoder_prefill_indices,
            packed_full_main_prefill_indices,
            packed_encoder_prefill_indices,
            packed_prefill_indices,
            packed_terminal_prefill_indices,
            decode_indices,
            speculative_indices,
            width_one_speculative_indices,
        })
    }

    pub fn hetero_enabled(&self) -> bool {
        self.ep_hetero_recv_tokens > 0 && self.effective_ep_max_local_tokens > 0
    }

    pub fn is_dual_catalog(&self) -> bool {
        self.dp_ep_narrow_max_fleet_concurrency > 0
    }

    pub fn graph(&self, index: usize) -> &DpEpGraphInfo {
        &self.graphs[index]
    }

    pub fn single_prefill_indices_for_class(&self, class: CollectiveClass) -> &[usize] {
        match class {
            CollectiveClass::FullMainOnly => &self.single_full_main_prefill_indices,
            CollectiveClass::EncoderOnly => &self.single_encoder_prefill_indices,
            _ => &[],
        }
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn packed_prefill_indices_for_class(&self, class: CollectiveClass) -> &[usize] {
        match class {
            CollectiveClass::FullMainOnly => &self.packed_full_main_prefill_indices,
            CollectiveClass::EncoderOnly => &self.packed_encoder_prefill_indices,
            _ => &[],
        }
    }

    /// Smallest declared wide packed prefill `(batch_capacity, packed_token_capacity)`
    /// for `class`, used to identify under-filled short suffix prefills that benefit
    /// from bounded coalescing before pulling actively decoding ranks out of decode.
    pub(crate) fn min_packed_prefill_shape(&self, class: CollectiveClass) -> Option<(usize, usize)> {
        self.packed_prefill_indices_for_class(class)
            .iter()
            .map(|&idx| &self.graphs[idx])
            .map(|g| (g.batch_capacity, g.packed_token_capacity))
            .min()
    }

    pub fn packed_prefill_indices_for(&self, kind: GraphKind) -> &[usize] {
        match kind {
            GraphKind::Prefill => &self.packed_prefill_indices,
            GraphKind::TerminalPrefill => &self.packed_terminal_prefill_indices,
            _ => &[],
        }
    }

    pub fn zero_live_for_class(&self, class: CollectiveClass) -> Option<usize> {
        match class {
            CollectiveClass::FullMainOnly => self.zero_live_full_main,
            CollectiveClass::EncoderOnly => self.zero_live_encoder,
            _ => None,
        }
    }

    pub fn smallest_width_one_for(&self, lanes: usize) -> Option<usize> {
        if lanes == 0 {
            return None;
        }
        self.width_one_speculative_indices
            .iter()
            .copied()
            .find(|&idx| self.graphs[idx].batch_capacity >= lanes)
            .or_else(|| self.width_one_speculative_indices.last().copied())
    }

    #[allow(dead_code)]
    pub fn narrow_resume_for(&self, lanes: usize) -> Option<usize> {
        if lanes == 0 || !self.is_dual_catalog() {
            return None;
        }
        self.narrow_indices
            .iter()
            .map(|&idx| &self.graphs[idx])
            .filter(|g| g.kind == GraphKind::Resume && g.batch_capacity >= lanes)
            .min_by_key(|g| (g.batch_capacity, g.index))
            .map(|g| g.index)
    }

    #[allow(dead_code)]
    pub fn narrow_speculative_width_one_for(&self, lanes: usize) -> Option<usize> {
        if lanes == 0 || !self.is_dual_catalog() {
            return None;
        }
        self.narrow_indices
            .iter()
            .map(|&idx| &self.graphs[idx])
            .filter(|g| {
                g.kind == GraphKind::Speculative
                    && g.token_capacity == 1
                    && g.batch_capacity >= lanes
            })
            .min_by_key(|g| (g.batch_capacity, g.index))
            .map(|g| g.index)
    }

    pub fn split_ladder(
        &self,
        is_narrow: bool,
        batch_capacity: usize,
        token_capacity: usize,
        draft_tokens: usize,
    ) -> Option<&DpEpSplitLadder> {
        self.split_ladders.iter().find(|ladder| {
            ladder.is_narrow == is_narrow
                && ladder.batch_capacity == batch_capacity
                && ladder.token_capacity == token_capacity
                && ladder.draft_tokens == draft_tokens
        })
    }

    pub fn split_ladder_covering(
        &self,
        is_narrow: bool,
        min_lanes: usize,
        want_width: usize,
    ) -> Option<&DpEpSplitLadder> {
        self.split_ladders
            .iter()
            .filter(|ladder| {
                ladder.is_narrow == is_narrow
                    && ladder.batch_capacity >= min_lanes
                    && ladder.token_capacity >= want_width
            })
            .min_by_key(|ladder| {
                (
                    ladder.batch_capacity,
                    ladder.token_capacity,
                    std::cmp::Reverse(ladder.draft_tokens),
                    ladder.proposal_graph,
                )
            })
            .or_else(|| {
                self.split_ladders
                    .iter()
                    .filter(|ladder| {
                        ladder.is_narrow == is_narrow && ladder.batch_capacity >= min_lanes
                    })
                    .max_by_key(|ladder| {
                        (
                            ladder.token_capacity,
                            ladder.draft_tokens,
                            std::cmp::Reverse(ladder.batch_capacity),
                            std::cmp::Reverse(ladder.proposal_graph),
                        )
                    })
            })
            .or_else(|| {
                self.split_ladders
                    .iter()
                    .filter(|ladder| {
                        ladder.is_narrow == is_narrow && ladder.token_capacity >= want_width
                    })
                    .max_by_key(|ladder| {
                        (
                            ladder.batch_capacity,
                            std::cmp::Reverse(ladder.token_capacity),
                            ladder.draft_tokens,
                            std::cmp::Reverse(ladder.proposal_graph),
                        )
                    })
            })
            .or_else(|| {
                self.split_ladders
                    .iter()
                    .filter(|ladder| ladder.is_narrow == is_narrow)
                    .max_by_key(|ladder| {
                        (
                            ladder.batch_capacity,
                            ladder.token_capacity,
                            ladder.draft_tokens,
                            std::cmp::Reverse(ladder.proposal_graph),
                        )
                    })
            })
    }

    /// Sorted unique wide decode / speculative batch capacities enumerated from the manifest.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn wide_decode_batch_capacities(&self) -> Vec<usize> {
        let mut caps: Vec<usize> = self
            .decode_indices
            .iter()
            .chain(&self.speculative_indices)
            .map(|&idx| self.graphs[idx].batch_capacity)
            .filter(|&cap| cap > 0)
            .collect();
        caps.sort_unstable();
        caps.dedup();
        caps
    }
}

/// Borrowed rank membership view returned by [`PrefixDirectory::get_ranks`]: inline `u64`
/// bitmask for `world_size <= 64`, or slice into the overflow bitset for `world_size > 64`.
#[derive(Clone, Copy, Debug)]
enum RankMaskRef<'a> {
    Inline(u64),
    Wide(&'a [u64]),
}

impl<'a> RankMaskRef<'a> {
    #[inline]
    fn contains(self, rank: usize) -> bool {
        match self {
            Self::Inline(bits) => rank < 64 && (bits & (1u64 << rank)) != 0,
            Self::Wide(words) => words
                .get(rank / 64)
                .is_some_and(|&w| (w & (1u64 << (rank % 64))) != 0),
        }
    }

    #[inline]
    fn len(self) -> usize {
        match self {
            Self::Inline(bits) => bits.count_ones() as usize,
            Self::Wide(words) => words.iter().map(|w| w.count_ones() as usize).sum(),
        }
    }
}

#[inline]
fn inline_all_ranks_mask(world_size: usize) -> u64 {
    debug_assert!(world_size <= 64);
    if world_size == 64 {
        u64::MAX
    } else {
        (1u64 << world_size) - 1
    }
}

/// Computes chained `XxHash3_64` fingerprints at every [`ROUTER_PREFIX_BLOCK_TOKENS`] boundary
/// plus the exact prompt length into `out`, returning `full_prompt_hash`.
///
/// Uses [`XxHash3_64::oneshot_with_seed`] over a stack-allocated `[u8; 8 + 64 * 4]` frame
/// rather than `XxHash3_64::with_seed` (which allocates a boxed `RawHasherCore` per block),
/// producing bit-identical digests with zero per-block heap allocations.
fn prefix_fingerprints_into(tokens: &[u32], out: &mut Vec<(usize, u64)>) -> u64 {
    let full_blocks = tokens.len() / ROUTER_PREFIX_BLOCK_TOKENS;
    let rem = tokens.len() % ROUTER_PREFIX_BLOCK_TOKENS;
    let needed = full_blocks + usize::from(rem > 0);
    out.clear();
    if out.capacity() < needed {
        out.reserve(needed);
    }
    if tokens.is_empty() {
        return XxHash3_64::oneshot_with_seed(0, &0u64.to_le_bytes());
    }
    const FRAME_LEN: usize = 8 + ROUTER_PREFIX_BLOCK_TOKENS * 4;
    let mut frame = [0u8; FRAME_LEN];
    let mut prev = 0u64;
    for (idx, chunk) in tokens.chunks_exact(ROUTER_PREFIX_BLOCK_TOKENS).enumerate() {
        let len = (idx + 1) * ROUTER_PREFIX_BLOCK_TOKENS;
        frame[..8].copy_from_slice(&(len as u64).to_le_bytes());
        for (dst, &tok) in frame[8..].chunks_exact_mut(4).zip(chunk) {
            dst.copy_from_slice(&tok.to_le_bytes());
        }
        prev = XxHash3_64::oneshot_with_seed(prev, &frame);
        out.push((len, prev));
    }
    if rem > 0 {
        let tail = &tokens[full_blocks * ROUTER_PREFIX_BLOCK_TOKENS..];
        frame[..8].copy_from_slice(&(tokens.len() as u64).to_le_bytes());
        let byte_len = rem * 4;
        for (dst, &tok) in frame[8..8 + byte_len].chunks_exact_mut(4).zip(tail) {
            dst.copy_from_slice(&tok.to_le_bytes());
        }
        let full_hash = XxHash3_64::oneshot_with_seed(prev, &frame[..8 + byte_len]);
        out.push((tokens.len(), full_hash));
        full_hash
    } else {
        prev
    }
}

/// Runs `f(fingerprints, full_hash)` backed by a reusable thread-local scratch buffer
/// (falling back to a local `Vec` on re-entrant borrows).
#[inline]
fn with_prefix_fingerprints<R>(
    tokens: &[u32],
    f: impl FnOnce(&[(usize, u64)], u64) -> R,
) -> R {
    ROUTER_FINGERPRINTS_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            let full_hash = prefix_fingerprints_into(tokens, &mut guard);
            let res = f(&guard, full_hash);
            guard.clear();
            if guard.capacity() > ROUTER_FINGERPRINTS_SCRATCH_MAX_CAP {
                guard.shrink_to(ROUTER_FINGERPRINTS_SCRATCH_RETAIN_CAP);
            }
            res
        } else {
            let mut local = Vec::new();
            let full_hash = prefix_fingerprints_into(tokens, &mut local);
            f(&local, full_hash)
        }
    })
}

const DIR_NONE: u32 = u32::MAX;
const DIR_TIER_PROBATIONARY: u8 = 0;
const DIR_TIER_PROTECTED: u8 = 1;

/// Compact 32-byte SLRU directory slot (half a 64-byte cache line; down from 64 bytes).
///
/// For all `world_size <= 64` deployments, rank membership fits inline in `ranks_inline`.
/// Larger deployments store overflow rank bitsets lazily in `PrefixDirectory::wide_ranks`,
/// while tier tags sit in the parallel `PrefixDirectory::tiers` byte array.
struct PrefixDirSlot {
    key: (usize, u64),
    ranks_inline: u64,
    prev: u32,
    next: u32,
}

/// Fast per-directory-salted hasher for `(prefix_len, XxHash3_64)` keys.
/// Keys already carry a full 64-bit `XxHash3_64` digest, so skipping SipHash-1-3
/// avoids unnecessary per-lookup CPU cost and cuts hash-table maintenance latency.
#[derive(Clone, Copy)]
struct PrehashedDirBuildHasher(u64);

impl Default for PrehashedDirBuildHasher {
    fn default() -> Self {
        use std::collections::hash_map::RandomState;
        use std::hash::BuildHasher;
        Self(RandomState::new().hash_one(0x9E37_79B9_7F4A_7C15u64))
    }
}

struct PrehashedDirHasher(u64);

impl Hasher for PrehashedDirHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.rotate_left(5) ^ (b as u64);
        }
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = self.0.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = self.0.rotate_left(27) ^ i;
    }
}

impl std::hash::BuildHasher for PrehashedDirBuildHasher {
    type Hasher = PrehashedDirHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        PrehashedDirHasher(self.0)
    }
}

/// Arena-backed 2-tier scan-resistant SLRU prefix directory with strict O(1)
/// lookup, promotion, demotion, and eviction (zero stop-the-world mutex scans).
///
/// Newly inserted 1-hit entries enter `DIR_TIER_PROBATIONARY` (25% share) so
/// continuous cold-arrival churn evicts itself first; reused multi-turn prefix
/// blocks promote to `DIR_TIER_PROTECTED` (75% share) and remain pinned across
/// inter-turn idle gaps.
struct PrefixDirectory {
    index: HashMap<(usize, u64), u32, PrehashedDirBuildHasher>,
    slots: Vec<PrefixDirSlot>,
    tiers: Vec<u8>,
    wide_ranks: HashMap<u32, Box<[u64]>, BuildHasherDefault<FastDpEpHasher>>,
    free_list: Vec<u32>,
    /// MRU head and LRU tail per tier (`[probationary, protected]`).
    head: [u32; 2],
    tail: [u32; 2],
    tier_len: [usize; 2],
}

impl PrefixDirectory {
    fn new() -> Self {
        Self {
            index: HashMap::with_hasher(PrehashedDirBuildHasher::default()),
            slots: Vec::new(),
            tiers: Vec::new(),
            wide_ranks: HashMap::with_hasher(BuildHasherDefault::default()),
            free_list: Vec::new(),
            head: [DIR_NONE; 2],
            tail: [DIR_NONE; 2],
            tier_len: [0; 2],
        }
    }

    #[cfg(test)]
    #[inline]
    fn len(&self) -> usize {
        self.index.len()
    }

    #[inline]
    fn get_ranks(&self, key: &(usize, u64)) -> Option<RankMaskRef<'_>> {
        let &idx = self.index.get(key)?;
        if self.wide_ranks.is_empty() {
            Some(RankMaskRef::Inline(self.slots[idx as usize].ranks_inline))
        } else if let Some(words) = self.wide_ranks.get(&idx) {
            Some(RankMaskRef::Wide(words))
        } else {
            // A `PrefixDirectory` serves a fixed `world_size`, so once any slot uses
            // `wide_ranks` (`world_size > 64`), every live slot must carry one.
            debug_assert!(
                false,
                "wide-world prefix directory slot {idx} missing wide_ranks entry"
            );
            Some(RankMaskRef::Inline(self.slots[idx as usize].ranks_inline))
        }
    }

    fn clear(&mut self) {
        self.index.clear();
        self.slots.clear();
        self.tiers.clear();
        self.wide_ranks.clear();
        self.free_list.clear();
        self.head = [DIR_NONE; 2];
        self.tail = [DIR_NONE; 2];
        self.tier_len = [0; 2];
    }

    #[inline]
    fn apply_rank_update(&mut self, idx: u32, world_size: usize, rank: Option<usize>) {
        if world_size <= 64 {
            let bits = &mut self.slots[idx as usize].ranks_inline;
            match rank {
                Some(r) => *bits |= 1u64 << r,
                None => *bits = inline_all_ranks_mask(world_size),
            }
        } else {
            let words = self
                .wide_ranks
                .entry(idx)
                .or_insert_with(|| vec![0u64; world_size.div_ceil(64)].into_boxed_slice());
            match rank {
                Some(r) => words[r / 64] |= 1u64 << (r % 64),
                None => {
                    for word in words.iter_mut() {
                        *word = u64::MAX;
                    }
                    let rem = world_size % 64;
                    if rem != 0
                        && let Some(last) = words.last_mut()
                    {
                        *last = (1u64 << rem) - 1;
                    }
                }
            }
        }
    }

    #[inline]
    fn unlink(&mut self, idx: u32) {
        let tier = self.tiers[idx as usize] as usize;
        let slot = &self.slots[idx as usize];
        let prev = slot.prev;
        let next = slot.next;
        if prev != DIR_NONE {
            self.slots[prev as usize].next = next;
        } else {
            self.head[tier] = next;
        }
        if next != DIR_NONE {
            self.slots[next as usize].prev = prev;
        } else {
            self.tail[tier] = prev;
        }
        let slot = &mut self.slots[idx as usize];
        slot.prev = DIR_NONE;
        slot.next = DIR_NONE;
        self.tier_len[tier] = self.tier_len[tier].saturating_sub(1);
    }

    #[inline]
    fn push_front(&mut self, tier: u8, idx: u32) {
        let t = tier as usize;
        let old_head = self.head[t];
        self.tiers[idx as usize] = tier;
        {
            let slot = &mut self.slots[idx as usize];
            slot.prev = DIR_NONE;
            slot.next = old_head;
        }
        if old_head != DIR_NONE {
            self.slots[old_head as usize].prev = idx;
        } else {
            self.tail[t] = idx;
        }
        self.head[t] = idx;
        self.tier_len[t] += 1;
    }

    #[inline]
    fn demote_protected_tail(&mut self) {
        let victim = self.tail[DIR_TIER_PROTECTED as usize];
        if victim == DIR_NONE {
            return;
        }
        self.unlink(victim);
        self.push_front(DIR_TIER_PROBATIONARY, victim);
    }

    #[inline]
    fn evict_one(&mut self) -> bool {
        let victim = if self.tail[DIR_TIER_PROBATIONARY as usize] != DIR_NONE {
            self.tail[DIR_TIER_PROBATIONARY as usize]
        } else {
            self.tail[DIR_TIER_PROTECTED as usize]
        };
        if victim == DIR_NONE {
            debug_assert!(
                self.index.is_empty(),
                "PrefixDirectory tier lists empty with {} live index entries",
                self.index.len()
            );
            return false;
        }
        self.unlink(victim);
        let key = self.slots[victim as usize].key;
        self.index.remove(&key);
        if !self.wide_ranks.is_empty() {
            self.wide_ranks.remove(&victim);
        }
        self.free_list.push(victim);
        true
    }

    fn trim_to_cap(&mut self, max_entries: usize) {
        if max_entries == 0 {
            self.clear();
            return;
        }
        while self.index.len() > max_entries {
            if !self.evict_one() {
                // In release builds, reset the advisory prefix directory if tier lists ever
                // diverge from `index` so memory never grows past `max_entries`. Recovery
                // cost: discarding all cached hints causes temporary cold-style misses on
                // subsequent admissions until active sessions re-register their prefixes;
                // because the directory is strictly advisory, routing remains bounded and
                // self-healing.
                self.clear();
                return;
            }
        }
        let protected_cap = (max_entries * 3) / 4;
        while self.tier_len[DIR_TIER_PROTECTED as usize] > protected_cap {
            self.demote_protected_tail();
        }
    }

    #[inline]
    fn touch_or_insert_nonzero(
        &mut self,
        world_size: usize,
        key: (usize, u64),
        rank: Option<usize>,
        max_entries: usize,
        protected_cap: usize,
    ) {
        if let Some(&idx) = self.index.get(&key) {
            self.apply_rank_update(idx, world_size, rank);
            let was_protected = self.tiers[idx as usize] == DIR_TIER_PROTECTED;
            if idx != self.head[DIR_TIER_PROTECTED as usize] {
                self.unlink(idx);
                self.push_front(DIR_TIER_PROTECTED, idx);
            }
            if !was_protected
                || self.index.len() > max_entries
                || self.tier_len[DIR_TIER_PROTECTED as usize] > protected_cap
            {
                self.trim_to_cap(max_entries);
            }
            return;
        }

        while self.index.len() >= max_entries {
            if !self.evict_one() {
                // Same bounded recovery fallback as `trim_to_cap`: clearing discards all
                // advisory hints (causing temporary misses until re-populated) rather than
                // allowing unbounded growth if tier lists diverge from `index`.
                self.clear();
                break;
            }
        }
        let ranks_inline = if world_size <= 64 {
            match rank {
                Some(r) => 1u64 << r,
                None => inline_all_ranks_mask(world_size),
            }
        } else {
            0
        };
        let idx = if let Some(reused) = self.free_list.pop() {
            self.slots[reused as usize] = PrefixDirSlot {
                key,
                ranks_inline,
                prev: DIR_NONE,
                next: DIR_NONE,
            };
            self.tiers[reused as usize] = DIR_TIER_PROBATIONARY;
            reused
        } else {
            let new_idx = self.slots.len() as u32;
            self.slots.push(PrefixDirSlot {
                key,
                ranks_inline,
                prev: DIR_NONE,
                next: DIR_NONE,
            });
            self.tiers.push(DIR_TIER_PROBATIONARY);
            new_idx
        };
        if world_size > 64 {
            self.apply_rank_update(idx, world_size, rank);
        }
        self.index.insert(key, idx);
        self.push_front(DIR_TIER_PROBATIONARY, idx);
    }

    fn record_rank(
        &mut self,
        world_size: usize,
        fingerprints: &[(usize, u64)],
        rank: usize,
        max_entries: usize,
    ) {
        if max_entries == 0 {
            self.clear();
            return;
        }
        let protected_cap = (max_entries * 3) / 4;
        for &key in fingerprints {
            self.touch_or_insert_nonzero(world_size, key, Some(rank), max_entries, protected_cap);
        }
    }

    fn record_all_ranks(
        &mut self,
        world_size: usize,
        fingerprints: &[(usize, u64)],
        max_entries: usize,
    ) {
        if max_entries == 0 {
            self.clear();
            return;
        }
        let protected_cap = (max_entries * 3) / 4;
        for &key in fingerprints {
            self.touch_or_insert_nonzero(world_size, key, None, max_entries, protected_cap);
        }
    }
}

struct RouterState {
    loads: Vec<usize>,
    /// In-flight uncached prompt tokens currently routed to each rank (decremented on
    /// [`RankLoadGuard`] drop), used to spread fresh cold-arrival prefill work evenly
    /// across ranks and avoid single-rank cold queues / sibling `ZeroLive` waste.
    inflight_uncached_tokens: Vec<u64>,
    /// Count of fresh (unowned) conversations assigned to each rank, used to break equal-load
    /// ties evenly across ranks instead of letting hash collisions skew long-lived KV ownership.
    assigned_fresh: Vec<u64>,
    max_directory_entries: usize,
    directory: PrefixDirectory,
}

impl RouterState {
    fn record_rank(&mut self, world_size: usize, fingerprints: &[(usize, u64)], rank: usize) {
        let cap = self.max_directory_entries;
        self.directory
            .record_rank(world_size, fingerprints, rank, cap);
    }

    fn record_all_ranks(&mut self, world_size: usize, fingerprints: &[(usize, u64)]) {
        let cap = self.max_directory_entries;
        self.directory
            .record_all_ranks(world_size, fingerprints, cap);
    }
}

/// Prefix-affinity request router with occupancy-scaled load-skew bounds, deep-prefix skew
/// relaxation, prefill-backlog-aware fresh cold balancing, scan-resistant 2-tier SLRU prefix
/// directory eviction, and decode bucket-cliff protection for DP-EP fleets.
///
/// Tracks 64-token block-aligned prefix fingerprints per rank so multi-turn continuations
/// and replayed prompts stick to the rank holding their deepest cached prefix (within
/// `ROUTER_MAX_SKEW..=ROUTER_HIGH_LOAD_MAX_SKEW`, or relaxed for deep unique prefixes when
/// saved prefill tokens outweigh skew/bucket cost), while fresh cold arrivals spread
/// uncached prefill tokens evenly across ranks.
pub(crate) struct DpRouter {
    world_size: usize,
    max_active_per_rank: usize,
    /// Sorted unique manifest-derived wide decode batch capacities (empty if unspecified).
    decode_batch_capacities: Vec<usize>,
    /// Lock-free per-rank live KV telemetry (`free_kv_pages`, `total_kv_pages`,
    /// physical `occupied_kv_tokens`). When `total_kv_pages == 0`, KV-pressure steering
    /// stays neutral so callers without live telemetry preserve exact baseline routing.
    rank_free_kv_pages: Vec<AtomicU64>,
    rank_total_kv_pages: Vec<AtomicU64>,
    rank_active_kv_tokens: Vec<AtomicU64>,
    #[cfg(test)]
    kv_len_quantum_tokens: u64,
    state: Mutex<RouterState>,
}

/// RAII token tracking one admitted/queued request's occupancy and in-flight uncached prefill
/// tokens on a DP-EP rank.
pub(crate) struct RankLoadGuard {
    router: Arc<DpRouter>,
    rank: usize,
    uncached_tokens: u64,
}

impl Drop for RankLoadGuard {
    fn drop(&mut self) {
        self.router.release(self.rank, self.uncached_tokens);
    }
}

fn default_router_directory_entries(world_size: usize, max_active_per_rank: usize) -> usize {
    world_size
        .saturating_mul(max_active_per_rank)
        .saturating_mul(ROUTER_DIRECTORY_ENTRIES_PER_FLEET_SLOT)
        .clamp(
            ROUTER_MAX_DIRECTORY_ENTRIES,
            ROUTER_MAX_DIRECTORY_ENTRIES_SCALED,
        )
}

impl DpRouter {
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn new(world_size: usize, max_active_per_rank: usize) -> Self {
        Self::with_batch_capacities(world_size, max_active_per_rank, Vec::new())
    }

    pub fn with_batch_capacities(
        world_size: usize,
        max_active_per_rank: usize,
        mut decode_batch_capacities: Vec<usize>,
    ) -> Self {
        assert!(world_size >= 2);
        decode_batch_capacities.retain(|&cap| cap > 0);
        decode_batch_capacities.sort_unstable();
        decode_batch_capacities.dedup();
        let max_directory_entries =
            default_router_directory_entries(world_size, max_active_per_rank);
        Self {
            world_size,
            max_active_per_rank,
            decode_batch_capacities,
            rank_free_kv_pages: (0..world_size).map(|_| AtomicU64::new(0)).collect(),
            rank_total_kv_pages: (0..world_size).map(|_| AtomicU64::new(0)).collect(),
            rank_active_kv_tokens: (0..world_size).map(|_| AtomicU64::new(0)).collect(),
            #[cfg(test)]
            kv_len_quantum_tokens: ROUTER_KV_LEN_QUANTUM_TOKENS,
            state: Mutex::new(RouterState {
                loads: vec![0; world_size],
                inflight_uncached_tokens: vec![0; world_size],
                assigned_fresh: vec![0; world_size],
                max_directory_entries,
                directory: PrefixDirectory::new(),
            }),
        }
    }

    /// Publishes lock-free per-rank live KV-pool telemetry so fresh cold arrivals steer away
    /// from KV-tight ranks and balance physical occupied KV token volume across ranks.
    ///
    /// Passing `total_kv_pages == 0` disables KV-pressure adjustment for `rank`.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn update_rank_kv_state(
        &self,
        rank: usize,
        free_kv_pages: usize,
        total_kv_pages: usize,
        occupied_kv_tokens: u64,
    ) {
        if rank >= self.world_size {
            return;
        }
        self.rank_free_kv_pages[rank].store(free_kv_pages as u64, Ordering::Relaxed);
        self.rank_total_kv_pages[rank].store(total_kv_pages as u64, Ordering::Relaxed);
        self.rank_active_kv_tokens[rank].store(occupied_kv_tokens, Ordering::Relaxed);
    }

    /// Coarse KV pressure tier for `rank`: `0` (healthy / unreported, `>=35%` free),
    /// `1` (moderate, `20-34%` free), `2` (high, `10-19%` free), `3` (critical, `<10%` free).
    #[inline]
    fn rank_kv_pressure_bucket(&self, rank: usize) -> u8 {
        let total = self.rank_total_kv_pages[rank].load(Ordering::Relaxed);
        if total == 0 {
            return 0;
        }
        let free = self.rank_free_kv_pages[rank]
            .load(Ordering::Relaxed)
            .min(total);
        let free_pct = free.saturating_mul(100) / total;
        if free_pct < 10 {
            3
        } else if free_pct < 20 {
            2
        } else if free_pct < 35 {
            1
        } else {
            0
        }
    }

    #[inline]
    fn rank_kv_len_bucket(&self, rank: usize) -> u64 {
        #[cfg(test)]
        let quantum = self.kv_len_quantum_tokens;
        #[cfg(not(test))]
        let quantum = ROUTER_KV_LEN_QUANTUM_TOKENS;
        self.rank_active_kv_tokens[rank].load(Ordering::Relaxed) / quantum
    }

    #[cfg(test)]
    fn with_kv_len_quantum(
        world_size: usize,
        max_active_per_rank: usize,
        decode_batch_capacities: Vec<usize>,
        kv_len_quantum_tokens: u64,
    ) -> Self {
        let mut router =
            Self::with_batch_capacities(world_size, max_active_per_rank, decode_batch_capacities);
        router.kv_len_quantum_tokens = kv_len_quantum_tokens.max(1);
        router
    }

    #[inline]
    fn has_kv_telemetry(&self) -> bool {
        self.rank_total_kv_pages
            .iter()
            .any(|total| total.load(Ordering::Relaxed) > 0)
    }

    #[cfg(test)]
    pub(crate) fn rank_kv_snapshot(&self, rank: usize) -> (usize, usize, u64) {
        (
            self.rank_free_kv_pages[rank].load(Ordering::Relaxed) as usize,
            self.rank_total_kv_pages[rank].load(Ordering::Relaxed) as usize,
            self.rank_active_kv_tokens[rank].load(Ordering::Relaxed),
        )
    }

    #[cfg(test)]
    fn with_directory_cap(
        world_size: usize,
        max_active_per_rank: usize,
        decode_batch_capacities: Vec<usize>,
        max_directory_entries: usize,
    ) -> Self {
        let router =
            Self::with_batch_capacities(world_size, max_active_per_rank, decode_batch_capacities);
        let mut state = router.state.lock().unwrap();
        state.max_directory_entries = max_directory_entries;
        state.directory.trim_to_cap(max_directory_entries);
        drop(state);
        router
    }

    #[cfg(test)]
    fn set_directory_cap(&self, max_directory_entries: usize) {
        let mut state = self.state.lock().unwrap();
        state.max_directory_entries = max_directory_entries;
        state.directory.trim_to_cap(max_directory_entries);
    }

    #[inline]
    fn affinity_max_skew(&self, min_load: usize, record_all: bool) -> usize {
        if record_all {
            return ROUTER_MAX_SKEW;
        }
        let cap = (self.max_active_per_rank / 8).clamp(ROUTER_MAX_SKEW, ROUTER_HIGH_LOAD_MAX_SKEW);
        (min_load / 4).clamp(ROUTER_MAX_SKEW, cap)
    }

    #[inline]
    fn deep_prefix_max_skew(&self, min_load: usize, record_all: bool) -> usize {
        let base = self.affinity_max_skew(min_load, record_all);
        if record_all || min_load < ROUTER_DEEP_PREFIX_MIN_BASE_LOAD {
            return base;
        }
        let extra_cap = (self.max_active_per_rank / 16)
            .clamp(4, ROUTER_DEEP_PREFIX_MAX_EXTRA_SKEW);
        base.saturating_add((min_load / 4).clamp(4, extra_cap))
    }

    #[inline]
    fn decode_bucket(&self, load: usize) -> usize {
        if load == 0 || self.decode_batch_capacities.is_empty() {
            return 0;
        }
        self.decode_batch_capacities
            .iter()
            .copied()
            .find(|&cap| cap >= load)
            .unwrap_or(usize::MAX)
    }

    #[inline]
    fn deep_prefix_queue_slack(&self, record_all: bool) -> usize {
        if record_all {
            return 0;
        }
        (self.max_active_per_rank / 16).min(ROUTER_DEEP_PREFIX_MAX_QUEUE_SLACK)
    }

    #[inline]
    fn deep_prefix_required_gain(
        &self,
        fleet_bucket: usize,
        new_load: usize,
        guard_bucket_cliff: bool,
    ) -> usize {
        let next_bucket = self.decode_bucket(new_load);
        let effective_next = if next_bucket == usize::MAX {
            self.decode_batch_capacities.last().copied().unwrap_or(0)
        } else {
            next_bucket
        };
        if !guard_bucket_cliff || effective_next <= fleet_bucket {
            return ROUTER_DEEP_PREFIX_MIN_GAIN_TOKENS;
        }
        let jump = effective_next.saturating_sub(fleet_bucket) as u128;
        let denom = (fleet_bucket as u128)
            .saturating_mul(fleet_bucket as u128)
            .max(1);
        let scaled = (jump.saturating_mul(ROUTER_CLIFF_BYPASS_TOKEN_SCALE as u128) / denom)
            .min(usize::MAX as u128) as usize;
        scaled.max(ROUTER_DEEP_PREFIX_MIN_GAIN_TOKENS)
    }

    fn reserve_rank(&self, prompt_tokens: &[u32], count: usize, record_all: bool) -> (usize, u64) {
        with_prefix_fingerprints(prompt_tokens, |fingerprints, full_hash| {
            self.reserve_rank_with_fingerprints(
                prompt_tokens.len(),
                fingerprints,
                full_hash,
                count,
                record_all,
            )
        })
    }

    fn reserve_rank_with_fingerprints(
        &self,
        prompt_len: usize,
        fingerprints: &[(usize, u64)],
        full_hash: u64,
        count: usize,
        record_all: bool,
    ) -> (usize, u64) {
        let tie_rank = (full_hash as usize) % self.world_size;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let min_load = *state.loads.iter().min().unwrap();
        let max_affinity_load =
            min_load.saturating_add(self.affinity_max_skew(min_load, record_all));
        let max_deep_affinity_load =
            min_load.saturating_add(self.deep_prefix_max_skew(min_load, record_all));
        // Protect decode batch bucket cliffs at C64+ (`fleet_bucket >= min(max_active / 4, 16)`)
        // when another rank can absorb the request without widening the fleet's lockstep batch
        // graph (e.g. preventing C64 B=16 -> B=24 spills on 128-slot/rank packages). Below that
        // threshold, prefix reuse outweighs small decode bucket transitions.
        let fleet_bucket = state
            .loads
            .iter()
            .map(|&l| self.decode_bucket(l))
            .max()
            .unwrap_or(0);
        let bucket_guard_threshold = (self.max_active_per_rank / 4).clamp(1, 16);
        let guard_bucket_cliff = !self.decode_batch_capacities.is_empty()
            && fleet_bucket >= bucket_guard_threshold
            && fleet_bucket < usize::MAX
            && self.decode_bucket(min_load.saturating_add(count)) <= fleet_bucket;
        let queue_slack = self.deep_prefix_queue_slack(record_all);
        let relaxed_load_cap = self.max_active_per_rank.saturating_add(queue_slack);
        let has_kv = self.has_kv_telemetry();
        let mut pressures = [0u8; 64];
        let mut kv_lens = [0u64; 64];
        let mut wide_pressures: Vec<u8> = Vec::new();
        let mut wide_kv_lens: Vec<u64> = Vec::new();
        let (min_pressure, max_pressure) = if has_kv {
            let mut min_p = u8::MAX;
            let mut max_p = 0u8;
            if self.world_size <= 64 {
                for r in 0..self.world_size {
                    let p = self.rank_kv_pressure_bucket(r);
                    pressures[r] = p;
                    kv_lens[r] = self.rank_kv_len_bucket(r);
                    min_p = min_p.min(p);
                    max_p = max_p.max(p);
                }
            } else {
                wide_pressures.resize(self.world_size, 0);
                wide_kv_lens.resize(self.world_size, 0);
                for r in 0..self.world_size {
                    let p = self.rank_kv_pressure_bucket(r);
                    wide_pressures[r] = p;
                    wide_kv_lens[r] = self.rank_kv_len_bucket(r);
                    min_p = min_p.min(p);
                    max_p = max_p.max(p);
                }
            }
            (min_p, max_p)
        } else {
            (0u8, 0u8)
        };
        let rank_pressure = |r: usize| -> u8 {
            if !has_kv {
                0
            } else if self.world_size <= 64 {
                pressures[r]
            } else {
                wide_pressures[r]
            }
        };
        let rank_kv_len = |r: usize| -> u64 {
            if !has_kv {
                0
            } else if self.world_size <= 64 {
                kv_lens[r]
            } else {
                wide_kv_lens[r]
            }
        };

        // Scan deepest -> shallowest for the deepest cached prefix held by a strict subset
        // of ranks. On the fast path (a warm rank is within load-skew, bucket-cliff, and
        // active-capacity bounds), select it immediately. When the deepest unique prefix is
        // blocked by transient load skew (e.g. prime-pass / churn jitter), a decode bucket
        // cliff, or saturated active-slot ceiling, continue scanning to measure the exact
        // cached-token loss (`deep_len - alt_len`) against the best strictly eligible
        // alternative and keep the warm owner when saved prefill exceeds `req_gain`.
        let mut chosen: Option<(usize, usize)> = None;
        let mut deep_relaxed: Option<(usize, usize, usize)> = None;
        let mut strict_match: Option<(usize, usize)> = None;
        let mut alt_len = 0usize;
        for &key in fingerprints.iter().rev() {
            let Some(ranks) = state.directory.get_ranks(&key) else {
                continue;
            };
            if ranks.len() >= self.world_size {
                alt_len = key.0;
                break;
            }
            let mut strict_best: Option<(usize, (usize, u64))> = None;
            let mut relax_best: Option<(usize, (usize, usize, u64))> = None;
            for offset in 0..self.world_size {
                let candidate = (tie_rank + offset) % self.world_size;
                if !ranks.contains(candidate) {
                    continue;
                }
                let load = state.loads[candidate];
                let fresh = state.assigned_fresh[candidate];
                let new_load = load.saturating_add(count);
                let skew_blocked = load > max_affinity_load;
                let cliff_blocked =
                    guard_bucket_cliff && self.decode_bucket(new_load) > fleet_bucket;
                let cap_blocked = new_load > self.max_active_per_rank;
                if !skew_blocked && !cliff_blocked && !cap_blocked {
                    let key = (load, fresh);
                    if strict_best.is_none_or(|(_, best_key)| key < best_key) {
                        strict_best = Some((candidate, key));
                    }
                } else if !record_all
                    && new_load <= relaxed_load_cap
                    && load <= max_deep_affinity_load
                    && !(has_kv && rank_pressure(candidate) >= 3 && min_pressure <= 1)
                {
                    let cliff_gain =
                        self.deep_prefix_required_gain(fleet_bucket, new_load, guard_bucket_cliff);
                    let excess_skew = load.saturating_sub(max_affinity_load);
                    let skew_gain = excess_skew
                        .saturating_mul(ROUTER_DEEP_PREFIX_SKEW_GAIN_PER_LANE)
                        .max(ROUTER_DEEP_PREFIX_MIN_GAIN_TOKENS);
                    let req_gain = cliff_gain.max(skew_gain);
                    let key = (req_gain, load, fresh);
                    if relax_best.is_none_or(|(_, best_key)| key < best_key) {
                        relax_best = Some((candidate, key));
                    }
                }
            }
            if let Some((rank, _)) = strict_best {
                if deep_relaxed.is_none() {
                    chosen = Some((rank, key.0));
                } else {
                    strict_match = Some((key.0, rank));
                    alt_len = key.0;
                }
                break;
            }
            if deep_relaxed.is_none()
                && let Some((rank, (req_gain, _, _))) = relax_best
            {
                deep_relaxed = Some((key.0, rank, req_gain));
            }
        }

        if chosen.is_none() {
            if let Some((deep_len, deep_rank, req_gain)) = deep_relaxed
                && deep_len.saturating_sub(alt_len) >= req_gain
            {
                chosen = Some((deep_rank, deep_len));
            } else if let Some((strict_len, strict_rank)) = strict_match {
                chosen = Some((strict_rank, strict_len));
            }
        }

        let is_fresh_assignment = chosen.is_none() && deep_relaxed.is_none();
        let (chosen, matched_len) = match chosen {
            Some(pair) => pair,
            None => {
                // Prefer least-loaded rank with capacity headroom; when live KV telemetry
                // shows uneven KV-pool pressure across ranks, steer fresh cold arrivals off
                // KV-tight ranks within a bounded same-bucket load slack (`kv_load_slack`),
                // breaking ties by `(pressure, inflight_uncached_chunks, active_kv_len_bucket,
                // load, assigned_fresh)` to jointly balance active sequences, cold prefill
                // backlog, and active KV cache length. For heavy fresh cold arrivals
                // (>= 2,048 uncached tokens) when KV pressure is uniform, spread across ranks
                // within `cold_load_slack` by fewest in-flight uncached prefill chunks.
                let uncached_fresh = prompt_len.saturating_sub(alt_len) as u64;
                let is_heavy_cold =
                    !record_all && uncached_fresh >= ROUTER_COLD_PREFILL_CHUNK_TOKENS;
                let cold_load_slack = if is_heavy_cold && min_load >= 16 {
                    (min_load / 16).min(ROUTER_COLD_PREFILL_MAX_LOAD_SLACK)
                } else {
                    0
                };
                let kv_skew_active =
                    has_kv && !record_all && max_pressure >= 2 && max_pressure > min_pressure;
                let kv_load_slack = if kv_skew_active {
                    (min_load / 16).clamp(2, ROUTER_KV_PRESSURE_MAX_LOAD_SLACK)
                } else {
                    0
                };
                let use_kv_len = has_kv && max_pressure >= 1;
                type ColdPressureKey = (u8, u64, u64, usize, u64);
                type RankBalanceKey = (usize, u8, u64, u64, u64);
                let mut best_kv_relief: Option<(usize, ColdPressureKey)> = None;
                let mut best_cold: Option<(usize, ColdPressureKey)> = None;
                let mut best_with_headroom: Option<(usize, RankBalanceKey)> = None;
                let mut best_any: Option<(usize, RankBalanceKey)> = None;
                for offset in 0..self.world_size {
                    let candidate = (tie_rank + offset) % self.world_size;
                    let load = state.loads[candidate];
                    let pressure = rank_pressure(candidate);
                    let kv_len = if use_kv_len {
                        rank_kv_len(candidate)
                    } else {
                        0
                    };
                    let cold_chunks = state.inflight_uncached_tokens[candidate]
                        / ROUTER_COLD_PREFILL_CHUNK_TOKENS;
                    let fresh = state.assigned_fresh[candidate];
                    let new_load = load.saturating_add(count);
                    let has_headroom = new_load <= self.max_active_per_rank;
                    let within_cliff =
                        !guard_bucket_cliff || self.decode_bucket(new_load) <= fleet_bucket;
                    if kv_skew_active
                        && has_headroom
                        && load <= min_load.saturating_add(kv_load_slack)
                        && within_cliff
                    {
                        let kv_key = (pressure, cold_chunks, kv_len, load, fresh);
                        if best_kv_relief.is_none_or(|(_, best_key)| kv_key < best_key) {
                            best_kv_relief = Some((candidate, kv_key));
                        }
                    }
                    if is_heavy_cold
                        && cold_load_slack > 0
                        && has_headroom
                        && load <= min_load.saturating_add(cold_load_slack)
                        && within_cliff
                    {
                        let cold_key = (pressure, cold_chunks, kv_len, load, fresh);
                        if best_cold.is_none_or(|(_, best_key)| cold_key < best_key) {
                            best_cold = Some((candidate, cold_key));
                        }
                    }
                    let rank_key = (load, pressure, cold_chunks, kv_len, fresh);
                    if has_headroom
                        && best_with_headroom.is_none_or(|(_, best_key)| rank_key < best_key)
                    {
                        best_with_headroom = Some((candidate, rank_key));
                    }
                    if best_any.is_none_or(|(_, best_key)| rank_key < best_key) {
                        best_any = Some((candidate, rank_key));
                    }
                }
                let rank = best_kv_relief
                    .map(|(r, _)| r)
                    .or_else(|| best_cold.map(|(r, _)| r))
                    .or_else(|| best_with_headroom.map(|(r, _)| r))
                    .unwrap_or_else(|| best_any.unwrap().0);
                (rank, alt_len)
            }
        };

        // Replicated admission executes the prefill identically across every rank, so
        // charging `uncached_tokens` to only `chosen` would skew cold-spreading against
        // one rank relative to its siblings.
        let uncached_tokens = if record_all {
            0
        } else {
            prompt_len.saturating_sub(matched_len) as u64
        };
        state.loads[chosen] = state.loads[chosen].saturating_add(count);
        state.inflight_uncached_tokens[chosen] = state.inflight_uncached_tokens[chosen]
            .saturating_add(uncached_tokens);
        if is_fresh_assignment && !record_all {
            state.assigned_fresh[chosen] = state.assigned_fresh[chosen].saturating_add(1);
        }
        if record_all {
            state.record_all_ranks(self.world_size, fingerprints);
        } else {
            state.record_rank(self.world_size, fingerprints, chosen);
        }
        (chosen, uncached_tokens)
    }

    pub fn route(self: &Arc<Self>, prompt_tokens: &[u32]) -> (usize, RankLoadGuard) {
        let (chosen, uncached_tokens) = self.reserve_rank(prompt_tokens, 1, false);
        (
            chosen,
            RankLoadGuard {
                router: Arc::clone(self),
                rank: chosen,
                uncached_tokens,
            },
        )
    }

    pub fn route_group(
        self: &Arc<Self>,
        prompt_tokens: &[u32],
        count: usize,
    ) -> (usize, Vec<RankLoadGuard>) {
        let (chosen, uncached_tokens) = self.reserve_rank(prompt_tokens, count, false);
        let per_guard = if count > 0 {
            uncached_tokens / (count as u64)
        } else {
            0
        };
        let rem = if count > 0 {
            uncached_tokens % (count as u64)
        } else {
            0
        };
        let guards = (0..count)
            .map(|i| RankLoadGuard {
                router: Arc::clone(self),
                rank: chosen,
                uncached_tokens: per_guard + if i == 0 { rem } else { 0 },
            })
            .collect();
        (chosen, guards)
    }

    /// Routes one request while recording fleet-wide residency across all `W` ranks
    /// (for Narrow-mode replicated admission) in a single pass.
    #[allow(dead_code)]
    pub fn route_replicated(self: &Arc<Self>, prompt_tokens: &[u32]) -> (usize, RankLoadGuard) {
        let (chosen, uncached_tokens) = self.reserve_rank(prompt_tokens, 1, true);
        (
            chosen,
            RankLoadGuard {
                router: Arc::clone(self),
                rank: chosen,
                uncached_tokens,
            },
        )
    }

    /// Routes a multi-item group while recording fleet-wide residency across all `W` ranks
    /// (for Narrow-mode replicated admission) in a single pass.
    #[allow(dead_code)]
    pub fn route_group_replicated(
        self: &Arc<Self>,
        prompt_tokens: &[u32],
        count: usize,
    ) -> (usize, Vec<RankLoadGuard>) {
        let (chosen, uncached_tokens) = self.reserve_rank(prompt_tokens, count, true);
        let per_guard = if count > 0 {
            uncached_tokens / (count as u64)
        } else {
            0
        };
        let rem = if count > 0 {
            uncached_tokens % (count as u64)
        } else {
            0
        };
        let guards = (0..count)
            .map(|i| RankLoadGuard {
                router: Arc::clone(self),
                rank: chosen,
                uncached_tokens: per_guard + if i == 0 { rem } else { 0 },
            })
            .collect();
        (chosen, guards)
    }

    /// Selects a Narrow-mode owner rank and reserves its load count and uncached prefill
    /// backlog without mutating the prefix directory. Replicated residency is recorded only
    /// after Narrow checkpoints actually publish, preventing aborted/escalated Narrow
    /// admissions or dropped shadow replicas from poisoning Wide prefix affinity.
    fn reserve_narrow_owner_only(&self, prompt_tokens: &[u32], count: usize) -> usize {
        with_prefix_fingerprints(prompt_tokens, |fingerprints, full_hash| {
            let tie_rank = (full_hash as usize) % self.world_size;
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let min_load = *state.loads.iter().min().unwrap();
            let max_affinity_load = min_load.saturating_add(ROUTER_MAX_SKEW);

            let mut chosen: Option<usize> = None;
            for &key in fingerprints.iter().rev() {
                let Some(ranks) = state.directory.get_ranks(&key) else {
                    continue;
                };
                if ranks.len() >= self.world_size {
                    break;
                }
                let mut best: Option<(usize, usize)> = None;
                for offset in 0..self.world_size {
                    let candidate = (tie_rank + offset) % self.world_size;
                    if !ranks.contains(candidate) {
                        continue;
                    }
                    let load = state.loads[candidate];
                    if load <= max_affinity_load
                        && load.saturating_add(count) <= self.max_active_per_rank
                        && best.is_none_or(|(_, best_load)| load < best_load)
                    {
                        best = Some((candidate, load));
                    }
                }
                if let Some((rank, _)) = best {
                    chosen = Some(rank);
                    break;
                }
            }

            let chosen = chosen.unwrap_or_else(|| {
                let mut best_with_headroom: Option<(usize, usize)> = None;
                let mut best_any: Option<(usize, usize)> = None;
                for offset in 0..self.world_size {
                    let candidate = (tie_rank + offset) % self.world_size;
                    let load = state.loads[candidate];
                    if load.saturating_add(count) <= self.max_active_per_rank
                        && best_with_headroom.is_none_or(|(_, best_load)| load < best_load)
                    {
                        best_with_headroom = Some((candidate, load));
                    }
                    if best_any.is_none_or(|(_, best_load)| load < best_load) {
                        best_any = Some((candidate, load));
                    }
                }
                best_with_headroom.or(best_any).unwrap().0
            });

            // Narrow admission executes the same prefill in lockstep across every rank
            // (shadow replicas run without router load guards), so per-rank differential
            // uncached prefill backlog is zero, matching `route_replicated`.
            state.loads[chosen] = state.loads[chosen].saturating_add(count);
            chosen
        })
    }

    /// Routes one request for tentative Narrow admission without recording phantom
    /// fleet-wide residency before Narrow execution publishes checkpoints.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn route_narrow(self: &Arc<Self>, prompt_tokens: &[u32]) -> (usize, RankLoadGuard) {
        let chosen = self.reserve_narrow_owner_only(prompt_tokens, 1);
        (
            chosen,
            RankLoadGuard {
                router: Arc::clone(self),
                rank: chosen,
                uncached_tokens: 0,
            },
        )
    }

    /// Routes a multi-item group for tentative Narrow admission without recording phantom
    /// fleet-wide residency before Narrow execution publishes checkpoints.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn route_group_narrow(
        self: &Arc<Self>,
        prompt_tokens: &[u32],
        count: usize,
    ) -> (usize, Vec<RankLoadGuard>) {
        let chosen = self.reserve_narrow_owner_only(prompt_tokens, count);
        let guards = (0..count)
            .map(|_| RankLoadGuard {
                router: Arc::clone(self),
                rank: chosen,
                uncached_tokens: 0,
            })
            .collect();
        (chosen, guards)
    }

    /// Reserves one slot on the least-loaded rank among `candidate_ranks` (typically the
    /// exact rank(s) holding a verified Wide-warmed checkpoint) and records residency on
    /// that chosen rank. Falls back to [`Self::route`] if `candidate_ranks` has no valid rank.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn reserve_among(
        self: &Arc<Self>,
        candidate_ranks: &[usize],
        prompt_tokens: &[u32],
    ) -> (usize, RankLoadGuard) {
        let (chosen, uncached_tokens) =
            with_prefix_fingerprints(prompt_tokens, |fingerprints, full_hash| {
                let tie_rank = (full_hash as usize) % self.world_size;
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let mut best_with_headroom: Option<(usize, usize, usize)> = None;
                let mut best_any: Option<(usize, usize, usize)> = None;
                for &candidate in candidate_ranks {
                    if candidate >= self.world_size {
                        continue;
                    }
                    let load = state.loads[candidate];
                    let tie_dist = (candidate + self.world_size - tie_rank) % self.world_size;
                    let key = (load, tie_dist);
                    if load.saturating_add(1) <= self.max_active_per_rank
                        && best_with_headroom.is_none_or(|(_, bl, bt)| key < (bl, bt))
                    {
                        best_with_headroom = Some((candidate, load, tie_dist));
                    }
                    if best_any.is_none_or(|(_, bl, bt)| key < (bl, bt)) {
                        best_any = Some((candidate, load, tie_dist));
                    }
                }
                let Some((chosen, _, _)) = best_with_headroom.or(best_any) else {
                    drop(state);
                    return self.reserve_rank_with_fingerprints(
                        prompt_tokens.len(),
                        fingerprints,
                        full_hash,
                        1,
                        false,
                    );
                };
                let matched_len = fingerprints
                    .iter()
                    .rev()
                    .find_map(|key| {
                        state
                            .directory
                            .get_ranks(key)
                            .filter(|ranks| ranks.contains(chosen))
                            .map(|_| key.0)
                    })
                    .unwrap_or(0);
                let uncached_tokens = prompt_tokens.len().saturating_sub(matched_len) as u64;
                state.loads[chosen] = state.loads[chosen].saturating_add(1);
                state.inflight_uncached_tokens[chosen] = state.inflight_uncached_tokens[chosen]
                    .saturating_add(uncached_tokens);
                state.record_rank(self.world_size, fingerprints, chosen);
                (chosen, uncached_tokens)
            });
        (
            chosen,
            RankLoadGuard {
                router: Arc::clone(self),
                rank: chosen,
                uncached_tokens,
            },
        )
    }

    /// Records verified single-rank prefix residency in the advisory directory.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn record_rank_prefix(&self, rank: usize, prompt_tokens: &[u32]) {
        if rank >= self.world_size || prompt_tokens.is_empty() {
            return;
        }
        with_prefix_fingerprints(prompt_tokens, |fingerprints, _| {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.record_rank(self.world_size, fingerprints, rank);
        });
    }

    /// Records verified fleet-wide prefix residency across all `W` ranks in the advisory
    /// directory (after Narrow checkpoint publication completes across the fleet).
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn record_replicated_prefix(&self, prompt_tokens: &[u32]) {
        if prompt_tokens.is_empty() {
            return;
        }
        with_prefix_fingerprints(prompt_tokens, |fingerprints, _| {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.record_all_ranks(self.world_size, fingerprints);
        });
    }

    fn release(&self, rank: usize, uncached_tokens: u64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(count) = state.loads.get_mut(rank) {
            *count = count.saturating_sub(1);
        }
        if let Some(toks) = state.inflight_uncached_tokens.get_mut(rank) {
            *toks = toks.saturating_sub(uncached_tokens);
        }
    }

    #[cfg(test)]
    pub fn loads(&self) -> Vec<usize> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .loads
            .clone()
    }

    #[cfg(test)]
    pub fn inflight_uncached_tokens(&self) -> Vec<u64> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .inflight_uncached_tokens
            .clone()
    }

    #[cfg(test)]
    pub fn directory_len(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .directory
            .len()
    }

    #[cfg(test)]
    fn directory_tier_lens(&self) -> (usize, usize) {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (
            st.directory.tier_len[DIR_TIER_PROBATIONARY as usize],
            st.directory.tier_len[DIR_TIER_PROTECTED as usize],
        )
    }
}

/// A rank's candidate decode or fused speculative graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecodeProposal {
    pub graph_index: usize,
    pub lanes: usize,
}

/// A rank's candidate two-phase split speculative decode proposal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SplitDecodeProposal {
    pub lanes: usize,
    pub width: usize,
    pub drafts: usize,
}

/// A rank's candidate prefill (single-lane or packed multi-request) graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrefillProposal {
    pub graph_index: usize,
    pub lanes: usize,
    pub work_tokens: usize,
    pub packed: bool,
}

/// Collective work offered by one rank entering a DP-EP wave barrier.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct DpEpRankProposal {
    pub decode: Option<DecodeProposal>,
    pub split_decode: Option<SplitDecodeProposal>,
    pub width_one_decode: Option<DecodeProposal>,
    pub prefill: Option<PrefillProposal>,
    /// Optional secondary prefill proposal in the opposite collective class
    /// (`FullMainOnly` vs `EncoderOnly`) so a rank holding both classes ready
    /// can participate in whichever class wins the wave.
    pub alt_prefill: Option<PrefillProposal>,
    pub prefill_wait_waves: usize,
    pub prefill_bypass_waves: usize,
    /// Consecutive sibling-class prefill waves that bypassed `alt_prefill` while this rank
    /// held ready work in `alt_prefill`'s collective class (even when `prefill` ran).
    pub alt_prefill_bypass_waves: usize,
    pub decode_wait_waves: usize,
    /// Total queued prefill lanes ready on this rank (0 when omitted by synthetic unit tests).
    pub ready_prefill_lanes: usize,
    /// True when any active request on this rank declares indivisible `prefill_spans`
    /// (for example, multimodal image spans), preventing down-bucketing an `EncoderOnly`
    /// proposal into a narrower chunk graph where `prefill_work_from` could yield `0`.
    pub has_prefill_spans: bool,
    /// Rank's current unallocated free KV pages (`0` when untracked in synthetic unit tests).
    pub kv_free_pages: usize,
    /// Rank's physical KV pool capacity in pages (`0` when untracked in synthetic unit tests).
    pub kv_capacity_pages: usize,
}

impl DpEpRankProposal {
    pub fn has_prefill(&self) -> bool {
        self.prefill.is_some() || self.alt_prefill.is_some()
    }

    /// True when this rank has crossed the `90%` GPU KV occupancy watermark
    /// (`kv_free_pages < 10%` of `kv_capacity_pages`).
    pub fn kv_tight(&self) -> bool {
        self.kv_capacity_pages > 0
            && self.kv_free_pages.saturating_mul(KV_WATERMARK_FREE_DIVISOR)
                < self.kv_capacity_pages
    }

    pub fn prefills(&self) -> impl Iterator<Item = PrefillProposal> {
        self.prefill.into_iter().chain(self.alt_prefill)
    }

    pub fn prefills_with_bypass(&self) -> impl Iterator<Item = (PrefillProposal, usize)> {
        self.prefill
            .map(|pf| (pf, self.prefill_bypass_waves))
            .into_iter()
            .chain(
                self.alt_prefill
                    .map(|pf| (pf, self.alt_prefill_bypass_waves.max(self.prefill_bypass_waves))),
            )
    }

    pub fn prefill_for_graph(&self, graph_index: usize) -> Option<PrefillProposal> {
        self.prefills().find(|pf| pf.graph_index == graph_index)
    }
}

/// Per-rank graph assignment within a heterogeneous same-class collective wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DpEpRankAction {
    Prefill { graph_index: usize, packed: bool },
    Decode { graph_index: usize },
    SpecWidthOne { graph_index: usize },
    /// Active two-phase split speculative rider within [`DpEpWaveDecision::HeteroSplit`]:
    /// runs live `proposal_graph` in Phase 1 and a single-strip `FullMainOnly` verifier
    /// from the wave's ladder with `packed_token_capacity <= verify_budget` in Phase 2.
    SplitVerify { verify_budget: usize },
    ZeroLive { graph_index: usize },
}

impl DpEpRankAction {
    #[cfg(test)]
    pub fn static_graph_index(self) -> Option<usize> {
        match self {
            Self::Prefill { graph_index, .. }
            | Self::Decode { graph_index }
            | Self::SpecWidthOne { graph_index }
            | Self::ZeroLive { graph_index } => Some(graph_index),
            Self::SplitVerify { .. } => None,
        }
    }
}

/// Active cross-rank serving mode for a DP-EP fleet.
///
/// Pure DP-EP deployments remain permanently in [`ExecutionMode::Wide`]. Dual-catalog
/// deployments (`dp_ep_narrow_max_fleet_concurrency > 0`) start in [`ExecutionMode::Narrow`], transition
/// zero-copy to [`ExecutionMode::Wide`] at a wave boundary when fleet demand exceeds
/// `dp_ep_narrow_max_fleet_concurrency`, and re-enter [`ExecutionMode::Narrow`] cleanly when all ranks
/// drain to zero active requests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExecutionMode {
    Wide = 0,
    Narrow = 1,
}

impl ExecutionMode {
    fn from_u8(raw: u8) -> Self {
        if raw == Self::Narrow as u8 {
            Self::Narrow
        } else {
            Self::Wide
        }
    }
}

/// Exact lockstep step broadcast from rank 0 to all `W` ranks during [`ExecutionMode::Narrow`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub(crate) enum NarrowStep {
    Idle,
    /// Shared maintenance graph (`Snapshot`, `Init`, `Restore`) executed identically
    /// across all `W` ranks so every rank keeps identical KV and prefix-cache state.
    Maintenance {
        graph_index: usize,
        plan: crate::scheduler::LockedStepPlan,
    },
    /// Lockstep narrow exact-prompt resume (`narrow-resume*`) executed across all `W` ranks.
    Resume {
        graph_index: usize,
        plan: crate::scheduler::LockedStepPlan,
    },
    /// Lockstep narrow compute graph (`narrow-prefill*`, `narrow-terminal_prefill*`,
    /// `narrow-packed-*`, `narrow-speculative*`, `narrow-decode*`).
    Compute {
        graph_index: usize,
        packed_prefill: bool,
        plan: crate::scheduler::LockedStepPlan,
    },
    /// Lockstep two-phase narrow split speculative round (`narrow-packed-proposal*` ->
    /// rank-0 verifier midpoint broadcast -> `narrow-packed-verify*`).
    SplitSpeculative {
        batch_capacity: usize,
        token_capacity: usize,
        draft_tokens: usize,
        proposal_graph: usize,
        plan: crate::scheduler::LockedStepPlan,
    },
}

/// Unanimous cross-rank cancellation bitsets across active slots and deferred FIFO queues.
///
/// Backed by lazily grown 64-bit word vectors so common cycles with zero cancellations perform
/// no heap allocation while arbitrarily wide active cohorts and deferred queues never truncate.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct NarrowCancelMasks {
    pub active: Vec<u64>,
    pub parked: Vec<u64>,
    pub pending: Vec<u64>,
}

impl NarrowCancelMasks {
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn set_word_bit(words: &mut Vec<u64>, index: usize) {
        let word = index / 64;
        if words.len() <= word {
            words.resize(word + 1, 0);
        }
        words[word] |= 1u64 << (index % 64);
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn has_word_bit(words: &[u64], index: usize) -> bool {
        words
            .get(index / 64)
            .is_some_and(|word| (*word & (1u64 << (index % 64))) != 0)
    }

    fn count_words(words: &[u64]) -> usize {
        words.iter().map(|word| word.count_ones() as usize).sum()
    }

    fn or_words(left: &[u64], right: &[u64]) -> Vec<u64> {
        let len = left.len().max(right.len());
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            out.push(left.get(i).copied().unwrap_or(0) | right.get(i).copied().unwrap_or(0));
        }
        while out.last() == Some(&0) {
            out.pop();
        }
        out
    }

    #[cfg(test)]
    pub fn from_u64(active: u64, parked: u64, pending: u64) -> Self {
        let wrap = |word: u64| if word == 0 { Vec::new() } else { vec![word] };
        Self {
            active: wrap(active),
            parked: wrap(parked),
            pending: wrap(pending),
        }
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn any(&self) -> bool {
        self.active.iter().any(|&w| w != 0)
            || self.parked.iter().any(|&w| w != 0)
            || self.pending.iter().any(|&w| w != 0)
    }

    fn bit_or(&self, other: &Self) -> Self {
        Self {
            active: Self::or_words(&self.active, &other.active),
            parked: Self::or_words(&self.parked, &other.parked),
            pending: Self::or_words(&self.pending, &other.pending),
        }
    }
}

/// Per-rank deferred growable-decode reservation pressure reported into the Narrow cycle barrier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct NarrowReservationPressure {
    /// Active growable decode slots whose next decode horizon exceeds `limits.pages`.
    pub finish_early_mask: LaneMask,
    /// True when at least one active growable decode slot fits within `limits.pages` but still
    /// lacks enough free or reclaimable unpinned pages for its next decode horizon.
    pub starved: bool,
}

impl NarrowReservationPressure {
    fn bit_or(self, other: Self) -> Self {
        Self {
            finish_early_mask: self.finish_early_mask | other.finish_early_mask,
            starved: self.starved || other.starved,
        }
    }
}

/// Fleet-agreed action relieving growable-decode reservation pressure across all Narrow ranks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub(crate) enum NarrowPressureAction {
    /// Finish the masked decoding slots early without preemption because they exceed `limits.pages`.
    FinishEarly(LaneMask),
    /// Preempt and park the agreed newest preemptable decode slot so its backing pages release.
    PreemptSlot(u32),
}

/// One surviving owned Narrow request with uncached prompt tokens still needing prefill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NarrowOwnedPrefillWork {
    /// Deterministic hash of the leading uncached prompt chunk (`consumed..min(len, consumed + chunk)`),
    /// used to deduplicate identical-prefix cold stampedes so they warm once in Narrow lockstep.
    pub prefix_hash: u64,
    /// Remaining uncached prompt tokens still needing prefill on this request.
    pub uncached_tokens: usize,
}

/// Per-rank status reported into the dual-catalog narrow-cycle barrier.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct NarrowRankStatus {
    pub active_count: usize,
    pub parked_count: usize,
    pub pending_count: usize,
    /// Order-sensitive digest of active Narrow slots (identity, phase, position) and deferred queues.
    pub queue_fingerprint: u64,
    /// Slot index of the newest preemptable growable decoder without work in flight, if any.
    pub newest_decode_slot: Option<u32>,
    /// Deferred local decode reservation pressure remaining after reclaiming unpinned cache.
    pub pressure: NarrowReservationPressure,
    pub cancels: NarrowCancelMasks,
    /// True when this rank holds deferred Narrow work (`parked` or `pending`) and observed local
    /// progress (or zero active slots) warranting a unanimous FIFO deferred-retry pass.
    pub retry_deferred: bool,
    /// Model prefill chunk size in tokens (`0` disables prefill-volume burst escalation).
    pub prefill_chunk_size: usize,
    /// Surviving owned (`!shadow_replica`) active requests on this rank with uncached prefill work.
    pub owned_prefill_work: Vec<NarrowOwnedPrefillWork>,
    pub proposed_step: Option<NarrowStep>,
}

/// World-agreed surviving queue counts passed to the Narrow cycle barrier leader.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct NarrowSurvivingCounts {
    pub active: usize,
    pub parked: usize,
    pub pending: usize,
    /// True when surviving owned uncached Narrow prefill spans multiple distinct owning ranks
    /// with enough distinct-prefix parallelizable volume to justify zero-copy escalation to Wide.
    pub heavy_prefill_burst: bool,
}

impl NarrowSurvivingCounts {
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn total(self) -> usize {
        self.active
            .saturating_add(self.parked)
            .saturating_add(self.pending)
    }
}

/// World-agreed decision returned by [`DpEpCoordinator::agree_narrow_cycle`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum NarrowCycleDecision {
    Stop,
    TransitionToWide {
        cancels: NarrowCancelMasks,
    },
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    RelievePressure {
        action: NarrowPressureAction,
    },
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    RetryDeferred {
        cancels: NarrowCancelMasks,
    },
    Admit {
        cancels: NarrowCancelMasks,
        count: usize,
    },
    Step {
        cancels: NarrowCancelMasks,
        step: NarrowStep,
    },
}

/// Per-rank committed slot and prefix state reported after reservation during Narrow admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub(crate) struct NarrowCommittedAdmission {
    pub slot: u32,
    pub is_restore: bool,
    pub consumed_tokens: u64,
}

/// World-agreed Stage 2 Narrow admission-commit outcome returned by
/// [`DpEpCoordinator::agree_narrow_commit`].
#[derive(Clone, Debug)]
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub(crate) enum NarrowCommitConsensus {
    /// Every rank committed the identical request slot, initial phase (`Initialize` or `Restore`),
    /// and consumed prefix token length.
    Committed(NarrowCommittedAdmission),
    /// Every rank committed the same slot without error, but initial phase or consumed prefix
    /// token length differed (for example, a rank-local cold fallback under snapshot-page
    /// aliasing); callers cancel their tentative handles and re-admit cold together.
    RetryCold,
    /// No rank hit a fatal error, and at least one rank returned `AdmissionError::Capacity`.
    CapacityDeferred,
    /// At least one rank returned a non-capacity admission error (lowest rank wins).
    Rejected(crate::Error),
    /// Ranks committed different request slots and cannot proceed in lockstep.
    Diverged(String),
}

/// World-agreed prefix-cache and admission consensus returned by
/// [`DpEpCoordinator::agree_narrow_prefix`].
#[derive(Clone, Debug)]
pub(crate) enum NarrowPrefixConsensus {
    /// Every rank succeeded; `common_prefix` is the greatest nonzero consumed token length
    /// resident on every rank, or `None` when ranks share no common resident checkpoint.
    /// `deepest_prefix` is the greatest nonzero consumed token length resident on any rank
    /// (`0` when no rank matches), paired with the sorted rank indices holding `deepest_prefix`.
    Admit {
        common_prefix: Option<u64>,
        deepest_prefix: u64,
        deepest_ranks: Vec<usize>,
    },
    /// No rank hit a fatal error, and at least one rank returned `AdmissionError::Capacity`.
    CapacityDeferred,
    /// At least one rank returned a non-capacity admission/setup error (lowest rank wins).
    Rejected(crate::Error),
}

/// Returns true when admitting a fresh request in Narrow mode would discard enough
/// Wide-warmed per-rank KV cache to justify zero-copy escalation to Wide mode:
/// - Either Narrow shares less than one full KV page (`common < page_tokens`) while at
///   least one Wide rank holds at least one full KV page beyond `common` (preventing a
///   Narrow cold miss), or
/// - At least one Wide rank holds at least one full `prefill_chunk_size` beyond `common`
///   (preventing multi-chunk re-prefill of Wide-warmed history).
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub(crate) fn should_escalate_narrow_prefix(
    common_prefix: Option<u64>,
    deepest_prefix: u64,
    page_tokens: u64,
    prefill_chunk_size: u64,
) -> bool {
    let common = common_prefix.unwrap_or(0);
    let missed = deepest_prefix.saturating_sub(common);
    if missed == 0 {
        return false;
    }
    let page_floor = page_tokens.max(1);
    let chunk_floor = prefill_chunk_size.max(page_floor);
    (common < page_floor && missed >= page_floor) || missed >= chunk_floor
}

/// Minimum multiple of `world_size * prefill_chunk_size` in serialized prefill tokens saved by
/// parallel Wide DP-EP execution before escalating a multi-owner Narrow prefill burst zero-copy.
///
/// For `world_size = 4` and `prefill_chunk_size = 4096`, this threshold is `81,920` serialized
/// tokens (`20` full Narrow prefill chunks saved across `>= 2` distinct owning ranks): high enough
/// to keep cached multi-turn C16/C32 traffic (typically `<= 40k` simultaneous distinct delta
/// tokens) in lower-latency Narrow decode while still escalating heavy distinct cold bursts
/// (such as C8/C16 16k–64k prompts) zero-copy to Wide.
pub(crate) const NARROW_PREFILL_ESCALATION_CHUNKS_PER_RANK: usize = 5;

/// Returns true when surviving owned uncached Narrow prefill work spans at least two distinct
/// owning ranks and carries enough distinct-prefix volume that parallel Wide DP-EP prefill saves
/// at least `NARROW_PREFILL_ESCALATION_CHUNKS_PER_RANK * world_size * prefill_chunk_size`
/// serialized tokens relative to lockstep Narrow TP prefill.
///
/// Deduplicates requests sharing an identical leading uncached chunk (`prefix_hash`) across the
/// fleet—keeping only the largest remaining uncached token count per distinct leading prefix
/// (lowest rank breaks ties deterministically)—so identical-prefix cold stampedes stay in Narrow
/// to warm the shared prefix once across all ranks, while distinct multi-owner cold bursts
/// escalate zero-copy to Wide before running lockstep Narrow TP prefill waves.
pub(crate) fn should_escalate_narrow_prefill_burst(
    per_rank_work: &[&[NarrowOwnedPrefillWork]],
    prefill_chunk_size: usize,
) -> bool {
    let world_size = per_rank_work.len();
    if world_size < 2 || prefill_chunk_size == 0 {
        return false;
    }
    let total_items: usize = per_rank_work.iter().map(|items| items.len()).sum();
    if total_items < 2 {
        return false;
    }
    let threshold = world_size
        .saturating_mul(prefill_chunk_size)
        .saturating_mul(NARROW_PREFILL_ESCALATION_CHUNKS_PER_RANK);

    let mut owner_stack = [0usize; 16];
    let mut owner_heap: Vec<usize> = Vec::new();
    let per_owner_tokens: &mut [usize] = if world_size <= owner_stack.len() {
        &mut owner_stack[..world_size]
    } else {
        owner_heap.resize(world_size, 0);
        owner_heap.as_mut_slice()
    };

    if total_items <= 8 {
        let mut unique: [(u64, usize, usize); 8] = [(0, 0, 0); 8];
        let mut unique_len = 0usize;
        for (rank, items) in per_rank_work.iter().enumerate() {
            for item in *items {
                if item.uncached_tokens == 0 {
                    continue;
                }
                if let Some(existing) = unique[..unique_len]
                    .iter_mut()
                    .find(|(hash, _, _)| *hash == item.prefix_hash)
                {
                    if item.uncached_tokens > existing.2 {
                        existing.1 = rank;
                        existing.2 = item.uncached_tokens;
                    }
                } else {
                    unique[unique_len] = (item.prefix_hash, rank, item.uncached_tokens);
                    unique_len += 1;
                }
            }
        }
        if unique_len < 2 {
            return false;
        }
        for &(_, owner_rank, tokens) in &unique[..unique_len] {
            per_owner_tokens[owner_rank] = per_owner_tokens[owner_rank].saturating_add(tokens);
        }
    } else {
        let accumulate = |seen: &mut FastPrefixWorkMap, per_owner: &mut [usize]| -> bool {
            seen.clear();
            seen.reserve(total_items);
            for (rank, items) in per_rank_work.iter().enumerate() {
                for item in *items {
                    if item.uncached_tokens == 0 {
                        continue;
                    }
                    match seen.entry(item.prefix_hash) {
                        Entry::Occupied(mut e) => {
                            let existing = e.get_mut();
                            if item.uncached_tokens > existing.1 {
                                *existing = (rank, item.uncached_tokens);
                            }
                        }
                        Entry::Vacant(e) => {
                            e.insert((rank, item.uncached_tokens));
                        }
                    }
                }
            }
            if seen.len() < 2 {
                return false;
            }
            // `usize::saturating_add` is commutative and associative, so hash
            // iteration order cannot affect per-owner sums even at saturation.
            for &(owner_rank, tokens) in seen.values() {
                per_owner[owner_rank] = per_owner[owner_rank].saturating_add(tokens);
            }
            true
        };
        let enough = NARROW_BURST_PREFIX_SCRATCH.with(|cell| {
            if let Ok(mut seen) = cell.try_borrow_mut() {
                let enough = accumulate(&mut seen, per_owner_tokens);
                if seen.capacity() > NARROW_BURST_PREFIX_SCRATCH_MAX_CAP {
                    seen.clear();
                    seen.shrink_to(NARROW_BURST_PREFIX_SCRATCH_RETAIN_CAP);
                }
                enough
            } else {
                let mut seen = FastPrefixWorkMap::with_capacity_and_hasher(
                    total_items,
                    BuildHasherDefault::default(),
                );
                accumulate(&mut seen, per_owner_tokens)
            }
        });
        if !enough {
            return false;
        }
    }

    let mut active_owners = 0usize;
    let mut total_tokens = 0usize;
    let mut max_owner_tokens = 0usize;
    for &t in per_owner_tokens.iter() {
        if t > 0 {
            active_owners += 1;
            total_tokens = total_tokens.saturating_add(t);
            if t > max_owner_tokens {
                max_owner_tokens = t;
            }
        }
    }
    if active_owners < 2 {
        return false;
    }
    let parallelizable_tokens = total_tokens.saturating_sub(max_owner_tokens);
    parallelizable_tokens >= threshold
}

/// World-agreed collective wave decision broadcast identically to all `W` ranks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DpEpWaveDecision {
    /// Clean fleet shutdown at a wave boundary with zero stranded collectives.
    Stop,
    /// No rank has collective work ready; wait cooperatively on the coordinator condvar.
    Idle,
    /// Fleet drained to zero active requests in Wide mode and re-entered Narrow mode.
    ReturnToNarrow,
    /// Deadlock-free single-phase heterogeneous wave where every rank launches a
    /// single-strip graph of identical `class` (`FullMainOnly` or `EncoderOnly`) and
    /// live fleet tokens fit within `ep_hetero_recv_tokens`.
    Hetero {
        class: CollectiveClass,
        actions: Vec<DpEpRankAction>,
    },
    /// Two-phase heterogeneous overlap wave pairing `FullMainOnly` single-strip prefills
    /// with full-width split speculative decoding in one main EP collective:
    /// - Phase 1: lockstep `proposal_graph` (`SplitVerify` ranks active, others zero-live).
    /// - Midpoint: abort-safe barrier (`agree_hetero_split_phase2`).
    /// - Phase 2: heterogeneous `FullMainOnly` wave where `SplitVerify` ranks run a ladder
    ///   verifier `<= verify_budget` alongside `Prefill`, `Decode`, `SpecWidthOne`, and
    ///   `ZeroLive` ranks within `ep_hetero_recv_tokens`.
    HeteroSplit {
        batch_capacity: usize,
        token_capacity: usize,
        draft_tokens: usize,
        proposal_graph: usize,
        actions: Vec<DpEpRankAction>,
    },
    /// Two-phase wide split speculative wave (`packed-proposal*` -> midpoint token-budget
    /// agreement -> `packed-verify*`).
    SplitSpeculative {
        batch_capacity: usize,
        token_capacity: usize,
        draft_tokens: usize,
        proposal_graph: usize,
        active_ranks: Vec<bool>,
    },
    /// Homogeneous collective wave where every rank launches `graph_index` (active ranks
    /// pack live lanes, idle ranks pack zero-live).
    Homogeneous { graph_index: usize },
}

/// Pure fairness rule for choosing between ready prefill and ready decode.
///
/// Prefers decode while waiting prefill is within [`MAX_PREFILL_WAIT_WAVES`]. Once
/// prefill reaches [`MAX_PREFILL_WAIT_WAVES`], yields to prefill whenever decode is
/// not itself at or above [`MAX_DECODE_WAIT_WAVES`]. Because every decoding rank
/// advances in a single homogeneous decode wave (resetting `decode_wait_waves` to 0),
/// this sustains 2 decode : 1 prefill under continuous load and bounded alternation
/// without starvation even across incompatible prefill classes.
pub(crate) fn should_choose_prefill(prefill_wait_waves: usize, decode_wait_waves: usize) -> bool {
    prefill_wait_waves >= MAX_PREFILL_WAIT_WAVES && decode_wait_waves < MAX_DECODE_WAIT_WAVES
}

fn elect_prefill_winner(
    catalog: &DpEpCatalog,
    proposals: &[DpEpRankProposal],
    decode_active: bool,
) -> Option<(usize, PrefillProposal)> {
    let mut full_main_bypass_starved = false;
    let mut encoder_bypass_starved = false;
    for prop in proposals {
        for (pf, bypass) in prop.prefills_with_bypass() {
            if bypass >= MAX_PREFILL_BYPASS_WAVES {
                match catalog.graph(pf.graph_index).collective_class {
                    CollectiveClass::FullMainOnly => full_main_bypass_starved = true,
                    CollectiveClass::EncoderOnly => encoder_bypass_starved = true,
                    _ => {}
                }
            }
        }
    }
    proposals
        .iter()
        .enumerate()
        .flat_map(|(r, p)| {
            p.prefills_with_bypass()
                .map(move |(pf, bypass)| (r, p.prefill_wait_waves, bypass, pf))
        })
        .max_by_key(|&(rank, wait, bypass, pf)| {
            let info = catalog.graph(pf.graph_index);
            let starved = wait >= MAX_PREFILL_WAIT_WAVES;
            let bypass_starved = bypass >= MAX_PREFILL_BYPASS_WAVES;
            let class_bypass_starved = match info.collective_class {
                CollectiveClass::FullMainOnly => full_main_bypass_starved,
                CollectiveClass::EncoderOnly => encoder_bypass_starved,
                _ => false,
            };
            let can_overlap_decode = decode_active
                && catalog.hetero_enabled()
                && info.collective_class == CollectiveClass::FullMainOnly
                && info.single_strip;
            (
                starved,
                if starved { wait } else { 0 },
                bypass_starved,
                if bypass_starved { bypass } else { 0 },
                class_bypass_starved,
                can_overlap_decode,
                pf.packed && pf.lanes > 1,
                info.collective_class == CollectiveClass::FullMainOnly,
                pf.work_tokens,
                std::cmp::Reverse(rank),
            )
        })
        .map(|(rank, _, _, pf)| (rank, pf))
}

fn should_homogenize_full_fleet_packed_prefill(
    catalog: &DpEpCatalog,
    proposals: &[DpEpRankProposal],
    win_prefill: PrefillProposal,
    prefill_candidates: &[(usize, PrefillProposal)],
    actions: &[Option<DpEpRankAction>],
) -> bool {
    if !win_prefill.packed || win_prefill.lanes <= 1 || prefill_candidates.len() != actions.len() {
        return false;
    }
    let win_info = catalog.graph(win_prefill.graph_index);
    if !win_info.packed_prefill {
        return false;
    }
    let mut should_promote = false;
    for &(r, pf) in prefill_candidates {
        if !pf.packed {
            return false;
        }
        let info = catalog.graph(pf.graph_index);
        if !info.packed_prefill
            || info.kind != win_info.kind
            || info.batch_capacity > win_info.batch_capacity
            || info.packed_token_capacity > win_info.packed_token_capacity
            || info.token_capacity > win_info.token_capacity
            || u128::from(win_info.packed_token_capacity as u64)
                * u128::from(info.batch_capacity as u64)
                < u128::from(info.packed_token_capacity as u64)
                    * u128::from(win_info.batch_capacity as u64)
        {
            return false;
        }
        if pf.graph_index != win_prefill.graph_index {
            // Never homogenize a rank carrying indivisible `prefill_spans` onto a
            // different packed shape whose per-lane query limit may exclude its span.
            if proposals[r].has_prefill_spans {
                return false;
            }
            let strictly_smaller = info.batch_capacity < win_info.batch_capacity
                || info.packed_token_capacity < win_info.packed_token_capacity;
            let saturated =
                pf.lanes >= info.batch_capacity || pf.work_tokens >= info.packed_token_capacity;
            if actions[r].is_none() || (strictly_smaller && saturated) {
                should_promote = true;
            }
        }
    }
    should_promote
}

fn try_decide_hetero_prefill_wave(
    catalog: &DpEpCatalog,
    proposals: &[DpEpRankProposal],
    win_rank: usize,
    win_prefill: PrefillProposal,
) -> Option<DpEpWaveDecision> {
    if !catalog.hetero_enabled() {
        return None;
    }
    let win_info = catalog.graph(win_prefill.graph_index);
    let win_class = win_info.collective_class;
    if !win_info.single_strip
        || !matches!(
            win_class,
            CollectiveClass::FullMainOnly | CollectiveClass::EncoderOnly
        )
    {
        return None;
    }
    let zero_graph = catalog.zero_live_for_class(win_class)?;
    let win_live_tokens = win_prefill.work_tokens.max(1);
    if win_live_tokens > catalog.ep_hetero_recv_tokens {
        return None;
    }

    const INLINE_RANKS: usize = 16;
    let world = proposals.len();
    let mut actions: SmallCopyBuf<Option<DpEpRankAction>, INLINE_RANKS> =
        SmallCopyBuf::with_filled(world, None);
    let mut remaining = catalog.ep_hetero_recv_tokens;

    // Pass 1: admit same-class single-strip prefills (winner first, then largest
    // live work_tokens descending) using actual live token counts rather than padded
    // graph capacities.
    let mut prefill_candidates: SmallCopyBuf<(usize, PrefillProposal), INLINE_RANKS> =
        SmallCopyBuf::new((0, win_prefill));
    for (r, p) in proposals.iter().enumerate() {
        if r == win_rank {
            prefill_candidates.push((r, win_prefill));
            continue;
        }
        if let Some(pf) = p
            .prefills()
            .filter(|pf| {
                let info = catalog.graph(pf.graph_index);
                info.collective_class == win_class && info.single_strip
            })
            .max_by_key(|pf| {
                (
                    pf.packed && pf.lanes > 1,
                    pf.work_tokens,
                    std::cmp::Reverse(pf.graph_index),
                )
            })
        {
            prefill_candidates.push((r, pf));
        }
    }
    prefill_candidates.as_mut_slice().sort_by_key(|&(r, pf)| {
        (r != win_rank, std::cmp::Reverse(pf.work_tokens), r)
    });
    let mut hetero_prefill_tokens = 0usize;
    {
        let actions_slice = actions.as_mut_slice();
        for &(r, pf) in prefill_candidates.as_slice() {
            let toks = pf.work_tokens.max(1);
            if toks <= remaining {
                actions_slice[r] = Some(DpEpRankAction::Prefill {
                    graph_index: pf.graph_index,
                    packed: pf.packed,
                });
                remaining -= toks;
                hetero_prefill_tokens = hetero_prefill_tokens.saturating_add(toks);
            }
        }
    }

    // Homogeneous rescue: a homogeneous launch on a single prefill graph has a
    // `W * chunk` EP receive buffer (not capped to `ep_hetero_recv_tokens`). If
    // compatible prefill owners were parked by `ep_hetero_recv_tokens` and a
    // homogeneous wave clears strictly more prefill tokens in one step (or clears
    // equal `EncoderOnly` tokens across strictly more live ranks at a smaller
    // chunk capacity), fall back to `Homogeneous` rather than parking DP ranks
    // as `ZeroLive`.
    //
    // - For non-packed `TerminalPrefill` (`FullMainOnly`), any smaller-capacity
    //   non-packed `TerminalPrefill` or standalone `FullMainOnly` `Prefill` (e.g.
    //   `prefill256`) executes live inside the wider homogeneous `TerminalPrefill`.
    //   Exact-graph matches (`prefill_for_graph(win_prefill.graph_index)`) stay
    //   eligible even when `p.has_prefill_spans` because that rank runs its own
    //   proposed graph unchanged; only cross-graph promotion is blocked for spans.
    let compatible_for_homog = |p: &DpEpRankProposal| -> Option<PrefillProposal> {
        if let Some(exact) = p.prefill_for_graph(win_prefill.graph_index) {
            return Some(exact);
        }
        if p.has_prefill_spans
            || win_info.kind != GraphKind::TerminalPrefill
            || win_info.packed_prefill
        {
            return None;
        }
        p.prefills()
            .filter(|pf| {
                let g = catalog.graph(pf.graph_index);
                !g.packed_prefill
                    && matches!(g.kind, GraphKind::TerminalPrefill | GraphKind::Prefill)
                    && g.collective_class == win_info.collective_class
                    && g.token_capacity <= win_info.token_capacity
            })
            .max_by_key(|pf| pf.work_tokens)
    };
    let parked_same_graph_owner = proposals.iter().enumerate().any(|(r, p)| {
        actions.as_slice()[r].is_none() && compatible_for_homog(p).is_some()
    });
    if parked_same_graph_owner {
        // Never fall back to `Homogeneous { win_prefill }` when a span-bearing rank with
        // a different `win_class` proposal would be forced onto an incompatible graph.
        let span_excluded_homog_rank = proposals.iter().enumerate().any(|(r, p)| {
            p.has_prefill_spans
                && p.prefill_for_graph(win_prefill.graph_index).is_none()
                && (actions.as_slice()[r].is_some()
                    || p.prefills()
                        .any(|pf| catalog.graph(pf.graph_index).collective_class == win_class))
        });
        if !span_excluded_homog_rank {
            let homog_prefill_tokens: usize = proposals
                .iter()
                .filter_map(compatible_for_homog)
                .map(|pf| pf.work_tokens.min(win_info.token_capacity).max(1))
                .fold(0usize, usize::saturating_add);
            if homog_prefill_tokens > hetero_prefill_tokens {
                return None;
            }
        }
    }

    // - For non-packed `EncoderOnly` (`GraphKind::Prefill`), a smaller offered
    //   non-packed `EncoderOnly` chunk graph `g_cand` (`cap <= win_cap`) runs live
    //   on every rank proposing an `EncoderOnly` graph with `cap >= g_cand.cap`
    //   (provided the rank has no indivisible `prefill_spans` that could truncate
    //   below `cap`, since any non-span prompt that does not finish at `cap_big`
    //   cannot finish at `cap_small <= cap_big`), lifting parked `ZeroLive` peers
    //   into a full-fleet homogeneous wave with `W * cap_small` receive capacity.
    if win_class == CollectiveClass::EncoderOnly
        && !win_info.packed_prefill
        && prefill_candidates
            .as_slice()
            .iter()
            .any(|&(r, _)| actions.as_slice()[r].is_none())
    {
        let hetero_active_ranks = actions.as_slice().iter().filter(|a| a.is_some()).count();
        let mut best_down_homog: Option<(usize, usize, usize, usize)> = None;
        for &(_, cand_pf) in prefill_candidates.as_slice() {
            let cand_info = catalog.graph(cand_pf.graph_index);
            if cand_info.packed_prefill
                || cand_info.kind != win_info.kind
                || cand_info.collective_class != CollectiveClass::EncoderOnly
                || cand_info.token_capacity >= win_info.token_capacity
            {
                continue;
            }
            let cap = cand_info.token_capacity;
            let mut total_toks = 0usize;
            let mut active_ranks = 0usize;
            let mut span_excluded_prefill_rank = false;
            for p in proposals {
                if let Some(best_pf) = p
                    .prefills()
                    .filter(|pf| {
                        let g = catalog.graph(pf.graph_index);
                        pf.graph_index == cand_pf.graph_index
                            || (!p.has_prefill_spans
                                && !g.packed_prefill
                                && g.kind == cand_info.kind
                                && g.collective_class == CollectiveClass::EncoderOnly
                                && g.token_capacity >= cap)
                    })
                    .max_by_key(|pf| pf.work_tokens.min(cap))
                {
                    active_ranks += 1;
                    total_toks = total_toks.saturating_add(best_pf.work_tokens.min(cap).max(1));
                } else if p.has_prefill_spans
                    && p.prefills().any(|pf| {
                        let g = catalog.graph(pf.graph_index);
                        !g.packed_prefill
                            && g.kind == cand_info.kind
                            && g.collective_class == CollectiveClass::EncoderOnly
                            && g.token_capacity >= cap
                    })
                {
                    span_excluded_prefill_rank = true;
                }
            }
            // Never promote to a narrower homogeneous `EncoderOnly` graph when any
            // rank carrying indivisible `prefill_spans` would be dropped to `ZeroLive`,
            // even on wider worlds or tighter `ep_hetero_recv_tokens` caps.
            if span_excluded_prefill_rank {
                continue;
            }
            let beats_hetero = total_toks > hetero_prefill_tokens
                || (total_toks == hetero_prefill_tokens && active_ranks > hetero_active_ranks);
            if beats_hetero
                && best_down_homog.is_none_or(|(b_toks, b_ranks, b_cap, _)| {
                    (total_toks, active_ranks, std::cmp::Reverse(cap))
                        > (b_toks, b_ranks, std::cmp::Reverse(b_cap))
                })
            {
                best_down_homog = Some((total_toks, active_ranks, cap, cand_pf.graph_index));
            }
        }
        if let Some((_, _, _, graph_index)) = best_down_homog {
            return Some(DpEpWaveDecision::Homogeneous { graph_index });
        }
    }

    // Full-fleet packed homogenization: when every rank offers a same-kind packed
    // prefill within `win_prefill`'s shape and at least one peer is capacity-saturated
    // on a narrower shape (or parked by `ep_hetero_recv_tokens`), running mixed packed
    // graphs in `Hetero` makes every rank pay `win_prefill`'s full collective MoE wave
    // duration while retiring fewer lanes on the narrower peers. Promote to `Homogeneous`
    // so every rank upgrades to `win_prefill`'s wider packed shape in lockstep.
    if should_homogenize_full_fleet_packed_prefill(
        catalog,
        proposals,
        win_prefill,
        prefill_candidates.as_slice(),
        actions.as_slice(),
    ) {
        return None;
    }

    // Pass 2 (`FullMainOnly` only): overlap decode riders on unassigned sibling ranks.
    let mut hetero_split_ladder: Option<&DpEpSplitLadder> = None;
    if win_class == CollectiveClass::FullMainOnly && remaining > 0 {
        let dummy_sd = SplitDecodeProposal {
            lanes: 0,
            width: 0,
            drafts: 0,
        };
        // Sub-pass 2a: full-width `SplitVerify` riders sharing one wide split ladder.
        let mut split_candidates: SmallCopyBuf<(usize, SplitDecodeProposal), INLINE_RANKS> =
            SmallCopyBuf::new((0, dummy_sd));
        for (r, p) in proposals.iter().enumerate() {
            if actions.as_slice()[r].is_some() {
                continue;
            }
            if let Some(sd) = p.split_decode.filter(|sd| sd.lanes > 0 && sd.lanes <= remaining) {
                split_candidates.push((r, sd));
            }
        }
        if !split_candidates.is_empty() {
            split_candidates.as_mut_slice().sort_by_key(|&(r, sd)| {
                (
                    std::cmp::Reverse(proposals[r].decode_wait_waves),
                    std::cmp::Reverse(sd.lanes),
                    r,
                )
            });

            #[derive(Clone, Copy)]
            struct SplitRider {
                rank: usize,
                lanes: usize,
                budget: usize,
                max_rung: usize,
            }

            while !split_candidates.is_empty() {
                let mut max_lanes = 0usize;
                let mut want_width = 0usize;
                for &(_, sd) in split_candidates.as_slice() {
                    max_lanes = max_lanes.max(sd.lanes);
                    want_width = want_width.max(sd.width);
                }
                let Some(ladder) = catalog.split_ladder_covering(false, max_lanes, want_width)
                else {
                    split_candidates.retain(|&(_, sd)| sd.lanes < max_lanes);
                    continue;
                };
                let Some(min_max_lane_rung) =
                    ladder.min_single_strip_verify_budget(catalog, max_lanes)
                else {
                    split_candidates.retain(|&(_, sd)| sd.lanes < max_lanes);
                    continue;
                };
                if min_max_lane_rung > remaining {
                    split_candidates.retain(|&(_, sd)| sd.lanes < max_lanes);
                    continue;
                }
                let mut admitted_raw: SmallCopyBuf<(usize, SplitDecodeProposal), INLINE_RANKS> =
                    SmallCopyBuf::new((0, dummy_sd));
                let mut min_used = 0usize;
                for &(r, sd) in split_candidates.as_slice() {
                    if let Some(min_r) = ladder.min_single_strip_verify_budget(catalog, sd.lanes)
                        && min_used.saturating_add(min_r) <= remaining
                    {
                        min_used += min_r;
                        admitted_raw.push((r, sd));
                    }
                }
                if admitted_raw.is_empty() {
                    split_candidates.retain(|&(_, sd)| sd.lanes < max_lanes);
                    continue;
                }
                // Tighten the proposal ladder to the admitted riders' actual max lanes.
                let mut admitted_max_lanes = 0usize;
                let mut admitted_width = 0usize;
                for &(_, sd) in admitted_raw.as_slice() {
                    admitted_max_lanes = admitted_max_lanes.max(sd.lanes);
                    admitted_width = admitted_width.max(sd.width);
                }
                let active_ladder = catalog
                    .split_ladder_covering(false, admitted_max_lanes, admitted_width)
                    .unwrap_or(ladder);
                let mut riders: SmallCopyBuf<SplitRider, INLINE_RANKS> =
                    SmallCopyBuf::new(SplitRider {
                        rank: 0,
                        lanes: 0,
                        budget: 0,
                        max_rung: 0,
                    });
                let mut base_used = 0usize;
                for &(r, sd) in admitted_raw.as_slice() {
                    if let Some(min_r) =
                        active_ladder.min_single_strip_verify_budget(catalog, sd.lanes)
                        && base_used.saturating_add(min_r) <= remaining
                    {
                        let demand_cap = sd.lanes.saturating_mul(active_ladder.token_capacity);
                        let wanted_cap = active_ladder
                            .verifier_for_demand(demand_cap)
                            .packed_token_capacity;
                        let max_rung = active_ladder
                            .max_single_strip_verify_budget(catalog, min_r, wanted_cap)
                            .unwrap_or(min_r);
                        base_used += min_r;
                        riders.push(SplitRider {
                            rank: r,
                            lanes: sd.lanes,
                            budget: min_r,
                            max_rung,
                        });
                    }
                }
                if !riders.is_empty() {
                    remaining -= base_used;
                    // Fair rung-by-rung water-filling up to each rider's useful max rung.
                    loop {
                        let mut progressed = false;
                        for rider in riders.as_mut_slice() {
                            let next_rung = active_ladder.verifiers.iter().find(|v| {
                                v.packed_token_capacity > rider.budget
                                    && v.packed_token_capacity <= rider.max_rung
                                    && {
                                        let info = catalog.graph(v.graph_index);
                                        info.collective_class == CollectiveClass::FullMainOnly
                                            && info.single_strip
                                    }
                            });
                            if let Some(next_v) = next_rung {
                                let delta = next_v.packed_token_capacity - rider.budget;
                                if delta <= remaining {
                                    rider.budget = next_v.packed_token_capacity;
                                    remaining -= delta;
                                    progressed = true;
                                }
                            }
                        }
                        if !progressed {
                            break;
                        }
                    }
                    let actions_slice = actions.as_mut_slice();
                    for rider in riders.as_slice() {
                        debug_assert!(rider.budget >= rider.lanes);
                        actions_slice[rider.rank] = Some(DpEpRankAction::SplitVerify {
                            verify_budget: rider.budget,
                        });
                    }
                    hetero_split_ladder = Some(active_ladder);
                }
                break;
            }
        }

        // Sub-pass 2b: dense `Decode` and `SpecWidthOne` riders on remaining ranks.
        if remaining > 0 {
            let mut fallback_ranks: SmallCopyBuf<usize, INLINE_RANKS> = SmallCopyBuf::new(0);
            for (r, act) in actions.as_slice().iter().enumerate() {
                if act.is_none() {
                    fallback_ranks.push(r);
                }
            }
            if !fallback_ranks.is_empty() {
                fallback_ranks
                    .as_mut_slice()
                    .sort_by_key(|&r| (std::cmp::Reverse(proposals[r].decode_wait_waves), r));
                let actions_slice = actions.as_mut_slice();
                for &r in fallback_ranks.as_slice() {
                    let prop = &proposals[r];
                    if let Some(dec) = prop.decode {
                        let info = catalog.graph(dec.graph_index);
                        let toks = dec.lanes.max(1);
                        if info.kind == GraphKind::Decode
                            && info.collective_class == CollectiveClass::FullMainOnly
                            && info.single_strip
                            && toks <= remaining
                        {
                            actions_slice[r] = Some(DpEpRankAction::Decode {
                                graph_index: dec.graph_index,
                            });
                            remaining -= toks;
                            continue;
                        }
                    }
                    if let Some(w1) = prop.width_one_decode {
                        let info = catalog.graph(w1.graph_index);
                        let toks = w1.lanes.max(1);
                        if info.collective_class == CollectiveClass::FullMainOnly
                            && info.single_strip
                            && toks <= remaining
                        {
                            actions_slice[r] = Some(DpEpRankAction::SpecWidthOne {
                                graph_index: w1.graph_index,
                            });
                            remaining -= toks;
                        }
                    }
                }
            }
        }
    }

    // If every rank ended on `win_prefill.graph_index` with no decode riders, stay on
    // standard `Homogeneous` without allocating `final_actions`.
    if hetero_split_ladder.is_none() {
        let all_same_prefill_graph = actions.as_slice().iter().all(|opt| {
            let a = opt.unwrap_or(DpEpRankAction::ZeroLive {
                graph_index: zero_graph,
            });
            matches!(
                a,
                DpEpRankAction::Prefill { graph_index, .. }
                    | DpEpRankAction::ZeroLive { graph_index }
                    if graph_index == win_prefill.graph_index
            )
        });
        if all_same_prefill_graph {
            return None;
        }
    }

    // Pass 3: idle fill (`ZeroLive` contributes 0 live tokens to the EP wire budget).
    let final_actions: Vec<DpEpRankAction> = actions
        .as_slice()
        .iter()
        .map(|opt| {
            opt.unwrap_or(DpEpRankAction::ZeroLive {
                graph_index: zero_graph,
            })
        })
        .collect();

    if let Some(ladder) = hetero_split_ladder {
        return Some(DpEpWaveDecision::HeteroSplit {
            batch_capacity: ladder.batch_capacity,
            token_capacity: ladder.token_capacity,
            draft_tokens: ladder.draft_tokens,
            proposal_graph: ladder.proposal_graph,
            actions: final_actions,
        });
    }

    Some(DpEpWaveDecision::Hetero {
        class: win_class,
        actions: final_actions,
    })
}

fn try_decide_hetero_decode(
    catalog: &DpEpCatalog,
    proposals: &[DpEpRankProposal],
) -> Option<DpEpWaveDecision> {
    if !catalog.hetero_enabled() {
        return None;
    }
    let zero_graph = catalog.zero_live_for_class(CollectiveClass::FullMainOnly)?;
    let mut actions = Vec::with_capacity(proposals.len());
    let mut total_tokens = 0usize;
    let mut first_graph: Option<usize> = None;
    let mut has_distinct_graphs = false;
    for prop in proposals {
        let action = if let Some(dec) = prop.decode {
            let info = catalog.graph(dec.graph_index);
            if info.kind != GraphKind::Decode
                || info.collective_class != CollectiveClass::FullMainOnly
                || !info.single_strip
            {
                return None;
            }
            total_tokens = total_tokens.saturating_add(dec.lanes.max(1));
            DpEpRankAction::Decode {
                graph_index: dec.graph_index,
            }
        } else {
            DpEpRankAction::ZeroLive {
                graph_index: zero_graph,
            }
        };
        let g = match action {
            DpEpRankAction::Decode { graph_index } | DpEpRankAction::ZeroLive { graph_index } => {
                graph_index
            }
            _ => unreachable!(),
        };
        if let Some(first) = first_graph {
            if first != g {
                has_distinct_graphs = true;
            }
        } else {
            first_graph = Some(g);
        }
        actions.push(action);
    }
    if has_distinct_graphs && total_tokens <= catalog.ep_hetero_recv_tokens {
        Some(DpEpWaveDecision::Hetero {
            class: CollectiveClass::FullMainOnly,
            actions,
        })
    } else {
        None
    }
}

/// Returns `true` when every rank offering prefill is also actively decoding at or above
/// the smallest declared packed-prefill batch for its collective class, is not bypass-starved,
/// and holds only under-filled short prefill work (`lanes < min_batch` and
/// `work_tokens * 2 <= min_tokens`). Deferring such micro-waves up to
/// [`MAX_UNDERFILLED_PREFILL_WAIT_WAVES`] lets short cached-prefix suffixes accumulate into
/// packed prefill batches without interrupting full-fleet decode on every single arrival.
fn all_waiting_prefills_underfilled(
    catalog: &DpEpCatalog,
    proposals: &[DpEpRankProposal],
) -> bool {
    let mut saw_prefill = false;
    for prop in proposals {
        if !prop.has_prefill() {
            continue;
        }
        saw_prefill = true;
        if prop
            .prefills_with_bypass()
            .any(|(_, bypass)| bypass >= MAX_PREFILL_BYPASS_WAVES)
        {
            return false;
        }
        let decode_lanes = prop
            .split_decode
            .map(|s| s.lanes)
            .or_else(|| prop.decode.map(|d| d.lanes))
            .unwrap_or(0);
        for pf in prop.prefills() {
            let info = catalog.graph(pf.graph_index);
            if !info.single_strip || info.kind == GraphKind::ScoredPrefill {
                return false;
            }
            let Some((min_batch, min_tokens)) =
                catalog.min_packed_prefill_shape(info.collective_class)
            else {
                return false;
            };
            if decode_lanes < min_batch
                || pf.lanes >= min_batch
                || pf.work_tokens.saturating_mul(2) > min_tokens
            {
                return false;
            }
        }
    }
    saw_prefill
}

/// Returns `true` when `decision` keeps every rank in the fleet busy with live prefill
/// work (zero `ZeroLive` GPUs and zero degraded `SpecWidthOne` decoders):
/// - `Hetero`: every rank received an explicit `DpEpRankAction::Prefill`.
/// - `Homogeneous` packed prefill: every rank offered either the elected graph or a
///   same-kind packed prefill fitting within `info`'s `(batch, packed, token)` shape.
/// - `Homogeneous` non-packed `TerminalPrefill`: every rank offered a same-class
///   non-packed `TerminalPrefill` or standalone `FullMainOnly` `Prefill` at
///   `cap <= info.token_capacity` (guaranteed live in `plan_single_prefill` since
///   `GraphKind::TerminalPrefill` accepts every eligible `Prefill`-phase prompt).
/// - `Homogeneous` non-packed `EncoderOnly`: every rank offered either the elected
///   graph or (when `!p.has_prefill_spans`) a wider `EncoderOnly` `Prefill` with
///   `cap >= info.token_capacity` (still non-terminal at the narrower chunk).
fn is_full_fleet_prefill(
    catalog: &DpEpCatalog,
    proposals: &[DpEpRankProposal],
    decision: &DpEpWaveDecision,
) -> bool {
    if proposals.is_empty() {
        return false;
    }
    match decision {
        DpEpWaveDecision::Hetero { actions, .. } => {
            actions.len() == proposals.len()
                && actions
                    .iter()
                    .all(|a| matches!(a, DpEpRankAction::Prefill { .. }))
        }
        DpEpWaveDecision::Homogeneous { graph_index } => {
            let info = catalog.graph(*graph_index);
            info.kind.is_prefill()
                && matches!(
                    info.collective_class,
                    CollectiveClass::FullMainOnly | CollectiveClass::EncoderOnly
                )
                && proposals.iter().all(|p| {
                    p.prefills().any(|pf| {
                        let g = catalog.graph(pf.graph_index);
                        pf.graph_index == *graph_index
                            || (info.packed_prefill
                                && g.packed_prefill
                                && g.kind == info.kind
                                && g.collective_class == info.collective_class
                                && g.batch_capacity <= info.batch_capacity
                                && g.packed_token_capacity <= info.packed_token_capacity
                                && g.token_capacity <= info.token_capacity)
                            || (info.kind == GraphKind::TerminalPrefill
                                && !info.packed_prefill
                                && !g.packed_prefill
                                && matches!(g.kind, GraphKind::TerminalPrefill | GraphKind::Prefill)
                                && g.collective_class == info.collective_class
                                && g.token_capacity <= info.token_capacity)
                            || (info.collective_class == CollectiveClass::EncoderOnly
                                && !info.packed_prefill
                                && !p.has_prefill_spans
                                && !g.packed_prefill
                                && g.kind == info.kind
                                && g.collective_class == CollectiveClass::EncoderOnly
                                && g.token_capacity >= info.token_capacity)
                    })
                })
        }
        _ => false,
    }
}

/// Pure, deterministic fleet wave election across all `W` rank proposals.
pub(crate) fn decide_dp_ep_wave(
    catalog: &DpEpCatalog,
    proposals: &[DpEpRankProposal],
    stop: bool,
) -> DpEpWaveDecision {
    if stop {
        return DpEpWaveDecision::Stop;
    }
    let any_prefill = proposals.iter().any(DpEpRankProposal::has_prefill);
    let any_split = proposals.iter().any(|p| p.split_decode.is_some());
    let any_decode = any_split || proposals.iter().any(|p| p.decode.is_some());
    if !any_prefill && !any_decode {
        return DpEpWaveDecision::Idle;
    }

    let max_prefill_wait = proposals
        .iter()
        .filter(|p| p.has_prefill())
        .map(|p| p.prefill_wait_waves)
        .max()
        .unwrap_or(0);
    let max_decode_wait = proposals
        .iter()
        .filter(|p| p.split_decode.is_some() || p.decode.is_some())
        .map(|p| p.decode_wait_waves)
        .max()
        .unwrap_or(0);

    if any_prefill {
        let (win_rank, win_prefill) = elect_prefill_winner(catalog, proposals, any_decode).unwrap();
        let candidate_prefill_decision =
            try_decide_hetero_prefill_wave(catalog, proposals, win_rank, win_prefill).unwrap_or(
                DpEpWaveDecision::Homogeneous {
                    graph_index: win_prefill.graph_index,
                },
            );

        let choose_prefill = if !any_decode {
            true
        } else {
            let underfilled_short = all_waiting_prefills_underfilled(catalog, proposals);
            // Waves that keep every rank productive without degrading sibling decoders to
            // width-1 — either overlapping live full-speed decode (`HeteroSplit` with
            // `SplitVerify` or `Hetero` with dense `Decode`) or running live prefill on
            // every rank (`is_full_fleet_prefill`) — may launch after 1 wait wave (1:1
            // alternation) or immediately when an active prefill owner has no decode work
            // of its own, while honoring `MAX_DECODE_WAIT_WAVES` outside prefill-dominated
            // storm bursts (`STORM_MAX_DECODE_WAIT_WAVES` during storm bursts). When any
            // rank holding both ready `EncoderOnly` prefill and runnable local decode
            // crosses the `90%` GPU KV occupancy watermark, non-overlapping `EncoderOnly`
            // waves suppress `storm_burst` and defer up to `KV_WATERMARK_PREFILL_WAIT_WAVES`
            // decode waves so local decoders finish and release reserved KV pages.
            // Under-filled short suffix waves on busy decoding ranks coalesce up to
            // `MAX_UNDERFILLED_PREFILL_WAIT_WAVES` unless a full packed batch or longer
            // prompt arrives earlier. Partial-fleet prefill-only (`ZeroLive`) or
            // `SpecWidthOne`-only waves retain the 2:1 decode-prioritized fairness gate
            // (`should_choose_prefill`).
            let full_speed_overlap_actions = match &candidate_prefill_decision {
                DpEpWaveDecision::HeteroSplit { actions, .. } => Some(actions.as_slice()),
                DpEpWaveDecision::Hetero { actions, .. }
                    if actions
                        .iter()
                        .any(|a| matches!(a, DpEpRankAction::Decode { .. })) =>
                {
                    Some(actions.as_slice())
                }
                _ => None,
            };
            let is_encoder_only_decision = match &candidate_prefill_decision {
                DpEpWaveDecision::Hetero { class, .. } => *class == CollectiveClass::EncoderOnly,
                DpEpWaveDecision::Homogeneous { graph_index } => {
                    catalog.graph(*graph_index).collective_class == CollectiveClass::EncoderOnly
                }
                _ => false,
            };
            let kv_watermark_tight = is_encoder_only_decision
                && proposals.iter().any(|p| {
                    p.has_prefill()
                        && p.kv_tight()
                        && (p.split_decode.is_some() || p.decode.is_some())
                });
            let full_fleet_prefill = full_speed_overlap_actions.is_none()
                && is_full_fleet_prefill(catalog, proposals, &candidate_prefill_decision);
            let fleet_ready_prefill: usize =
                proposals.iter().map(|p| p.ready_prefill_lanes).sum();
            let fleet_ready_decode: usize = proposals
                .iter()
                .map(|p| {
                    p.split_decode
                        .map(|s| s.lanes)
                        .or_else(|| p.decode.map(|d| d.lanes))
                        .unwrap_or(0)
                })
                .sum();
            if kv_watermark_tight {
                max_prefill_wait >= KV_WATERMARK_PREFILL_WAIT_WAVES
                    && max_decode_wait < MAX_DECODE_WAIT_WAVES
            } else if full_speed_overlap_actions.is_some() || full_fleet_prefill {
                let any_active_prefill_owner_lacks_decode =
                    if let Some(actions) = full_speed_overlap_actions {
                        actions.iter().enumerate().any(|(r, action)| {
                            matches!(action, DpEpRankAction::Prefill { .. })
                                && proposals[r].split_decode.is_none()
                                && proposals[r].decode.is_none()
                        })
                    } else {
                        proposals
                            .iter()
                            .any(|p| p.split_decode.is_none() && p.decode.is_none())
                    };
                let required_wait = if underfilled_short {
                    MAX_UNDERFILLED_PREFILL_WAIT_WAVES
                } else {
                    1
                };
                let storm_burst = !underfilled_short
                    && full_fleet_prefill
                    && fleet_ready_prefill > fleet_ready_decode
                    && fleet_ready_prefill >= proposals.len().saturating_mul(4);
                let decode_wait_limit = if storm_burst {
                    STORM_MAX_DECODE_WAIT_WAVES
                } else {
                    MAX_DECODE_WAIT_WAVES
                };
                let eff_required_wait = if storm_burst { 0 } else { required_wait };
                max_decode_wait < decode_wait_limit
                    && (max_prefill_wait >= eff_required_wait
                        || any_active_prefill_owner_lacks_decode)
            } else if underfilled_short {
                max_prefill_wait >= MAX_UNDERFILLED_PREFILL_WAIT_WAVES
                    && max_decode_wait < MAX_DECODE_WAIT_WAVES
            } else {
                should_choose_prefill(max_prefill_wait, max_decode_wait)
            }
        };

        if choose_prefill {
            return candidate_prefill_decision;
        }
    }

    if any_split {
        let max_lanes = proposals
            .iter()
            .filter_map(|p| {
                p.split_decode
                    .map(|s| s.lanes)
                    .or_else(|| p.decode.map(|d| d.lanes))
            })
            .max()
            .unwrap_or(1);
        let want_width = proposals
            .iter()
            .filter_map(|p| p.split_decode.map(|s| s.width))
            .max()
            .unwrap_or(1);
        if let Some(ladder) = catalog.split_ladder_covering(false, max_lanes, want_width) {
            let active_ranks = proposals
                .iter()
                .map(|p| p.split_decode.is_some() || p.decode.is_some())
                .collect();
            return DpEpWaveDecision::SplitSpeculative {
                batch_capacity: ladder.batch_capacity,
                token_capacity: ladder.token_capacity,
                draft_tokens: ladder.draft_tokens,
                proposal_graph: ladder.proposal_graph,
                active_ranks,
            };
        }
    }

    if let Some(hetero_decode) = try_decide_hetero_decode(catalog, proposals) {
        return hetero_decode;
    }

    let win_decode = proposals
        .iter()
        .enumerate()
        .filter_map(|(r, p)| p.decode.map(|d| (r, p.decode_wait_waves, d)))
        .max_by_key(|&(rank, wait, d)| {
            let info = catalog.graph(d.graph_index);
            let starved = wait >= MAX_DECODE_WAIT_WAVES;
            (
                starved,
                if starved { wait } else { 0 },
                info.batch_capacity,
                info.token_capacity,
                info.packed_token_capacity,
                std::cmp::Reverse(rank),
            )
        })
        .map(|(_, _, d)| d.graph_index)
        .unwrap();
    DpEpWaveDecision::Homogeneous {
        graph_index: win_decode,
    }
}

/// Per-graph fleet duration tracker separating unskewed homogeneous / split-speculative
/// observations (smoothed via 3/4 EMA) from heterogeneous observations (running minimum,
/// since sibling waits can only inflate execution time).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct GraphDurationSample {
    homog_ns: u64,
    hetero_min_ns: u64,
}

impl GraphDurationSample {
    fn record(&mut self, duration_ns: u64, homogeneous: bool) {
        if duration_ns == 0 {
            return;
        }
        if homogeneous {
            self.homog_ns = if self.homog_ns == 0 {
                duration_ns
            } else {
                (self.homog_ns.saturating_mul(3).saturating_add(duration_ns) / 4).max(1)
            };
        } else if self.hetero_min_ns == 0 || duration_ns < self.hetero_min_ns {
            self.hetero_min_ns = duration_ns;
        }
    }

    fn estimated_ns(self) -> Option<u64> {
        if self.homog_ns > 0 {
            Some(self.homog_ns)
        } else if self.hetero_min_ns > 0 {
            Some(self.hetero_min_ns)
        } else {
            None
        }
    }
}

fn compute_hetero_split_prefill_floor_ns(
    graph_durations: &[GraphDurationSample],
    actions: &[DpEpRankAction],
) -> u64 {
    let mut saw_prefill = false;
    let mut max_prefill_ns = 0u64;
    for action in actions {
        if let DpEpRankAction::Prefill { graph_index, .. } = *action {
            saw_prefill = true;
            let Some(ns) = graph_durations
                .get(graph_index)
                .and_then(|sample| sample.estimated_ns())
            else {
                // Any unmeasured sibling prefill keeps the wave on cold useful-survival fallback.
                return 0;
            };
            max_prefill_ns = max_prefill_ns.max(ns);
        }
    }
    if saw_prefill { max_prefill_ns } else { 0 }
}

/// Cache-line-padded wrapper preventing cross-core false sharing between hot DP-EP
/// coordinator atomics and mutexes across lockstep rank threads.
#[repr(align(64))]
pub(crate) struct CachePadded<T>(T);

impl<T> CachePadded<T> {
    #[inline]
    pub(crate) const fn new(value: T) -> Self {
        Self(value)
    }
}

impl<T> std::ops::Deref for CachePadded<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// Consecutive eligible low-occupancy Decode-only Wide waves required before
/// initiating a mid-wave `Wide -> Narrow` downshift (absorbs brief dips while
/// entering Narrow within < 1 s of tail entry).
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub const WIDE_DOWNSHIFT_HYSTERESIS_WAVES: usize = 8;

/// Minimum Wide waves after any `Narrow -> Wide` transition before mid-wave
/// downshift may begin accumulating hysteresis (prevents mode ping-pong).
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub const WIDE_DOWNSHIFT_COOLDOWN_WAVES: usize = 16;

/// Maximum fleet-wide active context tokens (prompt plus generated) permitted for
/// a mid-wave `Wide -> Narrow` downshift when no shared `HostStore` is attached and
/// Narrow tensor-parallel execution must re-prefill the active contexts. Bounds the
/// one-time re-prefill latency while covering low-concurrency long-context tails.
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub const WIDE_DOWNSHIFT_MAX_REPREFILL_TOKENS: usize = 512_000;

/// Minimum maximum-remaining output tokens across active Wide lanes required
/// to amortize a mid-wave `Wide -> Narrow` downshift.
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub const WIDE_DOWNSHIFT_MIN_REMAINING_TOKENS: usize = 16;

/// Policy parameters governing sustained low-occupancy mid-wave `Wide -> Narrow`
/// downshift on dual-catalog DP-EP deployments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub struct WideDownshiftConfig {
    /// Consecutive eligible low-occupancy Wide waves required (`0` disables mid-wave downshift).
    pub hysteresis_waves: usize,
    /// Minimum Wide waves after entering Wide before hysteresis may accumulate.
    pub cooldown_waves: usize,
    /// Maximum fleet active context tokens when `shared_host_store == false`.
    pub max_reprefill_tokens: usize,
    /// Minimum remaining output tokens on at least one active lane.
    pub min_remaining_tokens: usize,
    /// True when a shared multi-rank `HostStore` is attached so Narrow re-admission
    /// restores KV in parallel instead of re-prefilling from scratch.
    pub shared_host_store: bool,
}

impl Default for WideDownshiftConfig {
    fn default() -> Self {
        Self::for_dual_catalog(false)
    }
}

impl WideDownshiftConfig {
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub const fn for_dual_catalog(shared_host_store: bool) -> Self {
        Self {
            hysteresis_waves: WIDE_DOWNSHIFT_HYSTERESIS_WAVES,
            cooldown_waves: WIDE_DOWNSHIFT_COOLDOWN_WAVES,
            max_reprefill_tokens: WIDE_DOWNSHIFT_MAX_REPREFILL_TOKENS,
            min_remaining_tokens: WIDE_DOWNSHIFT_MIN_REMAINING_TOKENS,
            shared_host_store,
        }
    }

    /// Maximum fleet-wide active Wide lanes eligible for mid-wave `Wide -> Narrow`
    /// downshift under this configuration (`<= narrow_lanes`, leaving headroom
    /// for late arrivals without immediate re-escalation).
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub const fn max_active_lanes(&self, narrow_lanes: usize) -> usize {
        if narrow_lanes == 0 {
            return 0;
        }
        let target = if self.shared_host_store {
            narrow_lanes.saturating_mul(3) / 4
        } else {
            narrow_lanes / 2
        };
        if target == 0 {
            1
        } else if target > narrow_lanes {
            narrow_lanes
        } else {
            target
        }
    }
}

/// Per-rank Wide-mode occupancy and safety snapshot reported into
/// [`DpEpCoordinator::agree_wave_with_downshift`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub struct WideDownshiftRankStatus {
    /// True when this rank has zero active, parked, pending, in-flight store, or
    /// rank-local maintenance work (controls immediate idle `ReturnToNarrow`).
    pub rank_idle: bool,
    /// Number of active live Wide slots currently resident on this rank.
    pub active_slots: usize,
    /// Sum of `live.tokens().len()` across this rank's active live Wide slots.
    pub active_context_tokens: usize,
    /// Maximum remaining decode tokens across this rank's active live Wide slots.
    pub max_remaining_tokens: usize,
    /// True iff every active slot on this rank is settled in `Decode` phase with
    /// zero parked/pending/store/vision/grammar-park blockers and exact shadow-replayable
    /// stop/reasoning state.
    pub eligible: bool,
}

/// World-agreed Wide wave outcome returned by [`DpEpCoordinator::agree_wave_with_downshift`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub(crate) struct DpEpWaveOutcome {
    pub wake_epoch: u64,
    pub decision: DpEpWaveDecision,
    /// True iff `decision == DpEpWaveDecision::ReturnToNarrow` was triggered mid-wave
    /// with live active Wide slots requiring lockstep park + shadow-replica handoff.
    pub live_downshift: bool,
}

struct CoordState {
    aborted: Option<Error>,
    condvar_sleepers: usize,
    graph_durations: Vec<GraphDurationSample>,
    last_wave_homogeneous: bool,
    hetero_split_prefill_floor_ns: u64,
    wake_epoch: u64,
    startup_generation: u64,
    startup_arrived: usize,
    startup_arrived_ranks: Vec<bool>,
    wave_generation: u64,
    wave_arrived: usize,
    wave_proposals: Vec<Option<DpEpRankProposal>>,
    wave_proposals_scratch: Vec<DpEpRankProposal>,
    wave_downshift_status: Vec<WideDownshiftRankStatus>,
    wave_outcome: Option<DpEpWaveOutcome>,
    wide_downshift_config: WideDownshiftConfig,
    wide_downshift_streak: usize,
    wide_downshift_cooldown: usize,
    narrow_generation: u64,
    narrow_arrived: usize,
    narrow_statuses: Vec<Option<NarrowRankStatus>>,
    narrow_statuses_scratch: Vec<NarrowRankStatus>,
    narrow_decision: Option<(u64, NarrowCycleDecision)>,
    prefix_generation: u64,
    prefix_arrived: usize,
    prefix_entries: Vec<Option<std::result::Result<Vec<u64>, crate::Error>>>,
    prefix_consensus: Option<NarrowPrefixConsensus>,
    commit_generation: u64,
    commit_arrived: usize,
    commit_entries: Vec<Option<std::result::Result<NarrowCommittedAdmission, crate::Error>>>,
    commit_consensus: Option<NarrowCommitConsensus>,
    prepare_generation: u64,
    prepare_arrived: usize,
    prepare_arrived_ranks: Vec<bool>,
    midpoint_generation: u64,
    midpoint_arrived: usize,
    midpoint_arrived_ranks: Vec<bool>,
    #[allow(dead_code)]
    midpoint_verify_choices: Vec<Option<DpEpVerifyEntry>>,
    midpoint_causal_bids: Vec<Option<DpEpSplitMidpointBid>>,
    midpoint_bids_scratch: Vec<DpEpSplitMidpointBid>,
    midpoint_wide_meta: Option<(u64, usize)>,
    midpoint_wide_actions: Vec<DpEpSplitVerifyAction>,
    midpoint_narrow_choice: Option<NarrowSplitVerifyAgreement>,
    midpoint_narrow_agreed: Option<NarrowSplitVerifyAgreement>,
}

/// Bounded spin duration before falling back to futex `Condvar::wait` on hot DP-EP barriers.
const BARRIER_SPIN_LIMIT: Duration = Duration::from_micros(150);
/// Number of `spin_loop()` iterations between `Instant::elapsed()` checks inside barrier spins.
const BARRIER_SPIN_CHECK_INTERVAL: u32 = 64;

/// Lockstep cross-rank barrier and cooperative wake coordinator for in-process DP-EP ranks.
pub(crate) struct DpEpCoordinator {
    catalog: DpEpCatalog,
    mode: CachePadded<AtomicU8>,
    state: CachePadded<Mutex<CoordState>>,
    split_controller: CachePadded<Mutex<DpEpSplitWorldController>>,
    condvar: Condvar,
    aborted: CachePadded<AtomicBool>,
    wave_waiters: CachePadded<AtomicUsize>,
    wave_gen_atomic: CachePadded<AtomicU64>,
    narrow_gen_atomic: CachePadded<AtomicU64>,
    prepare_gen_atomic: CachePadded<AtomicU64>,
    midpoint_gen_atomic: CachePadded<AtomicU64>,
}

impl DpEpCoordinator {
    pub fn new(catalog: DpEpCatalog) -> Self {
        let w = catalog.world_size;
        let graph_count = catalog.graphs.len();
        let initial_mode = if catalog.is_dual_catalog() {
            ExecutionMode::Narrow
        } else {
            ExecutionMode::Wide
        };
        Self {
            catalog,
            mode: CachePadded::new(AtomicU8::new(initial_mode as u8)),
            state: CachePadded::new(Mutex::new(CoordState {
                aborted: None,
                condvar_sleepers: 0,
                graph_durations: vec![GraphDurationSample::default(); graph_count],
                last_wave_homogeneous: false,
                hetero_split_prefill_floor_ns: 0,
                wake_epoch: 0,
                startup_generation: 0,
                startup_arrived: 0,
                startup_arrived_ranks: vec![false; w],
                wave_generation: 0,
                wave_arrived: 0,
                wave_proposals: vec![None; w],
                wave_proposals_scratch: Vec::with_capacity(w),
                wave_downshift_status: vec![WideDownshiftRankStatus::default(); w],
                wave_outcome: None,
                wide_downshift_config: WideDownshiftConfig::default(),
                wide_downshift_streak: 0,
                wide_downshift_cooldown: 0,
                narrow_generation: 0,
                narrow_arrived: 0,
                narrow_statuses: vec![None; w],
                narrow_statuses_scratch: Vec::with_capacity(w),
                narrow_decision: None,
                prefix_generation: 0,
                prefix_arrived: 0,
                prefix_entries: vec![None; w],
                prefix_consensus: None,
                commit_generation: 0,
                commit_arrived: 0,
                commit_entries: vec![None; w],
                commit_consensus: None,
                prepare_generation: 0,
                prepare_arrived: 0,
                prepare_arrived_ranks: vec![false; w],
                midpoint_generation: 0,
                midpoint_arrived: 0,
                midpoint_arrived_ranks: vec![false; w],
                midpoint_verify_choices: vec![None; w],
                midpoint_causal_bids: vec![None; w],
                midpoint_bids_scratch: Vec::with_capacity(w),
                midpoint_wide_meta: None,
                midpoint_wide_actions: Vec::with_capacity(w),
                midpoint_narrow_choice: None,
                midpoint_narrow_agreed: None,
            })),
            split_controller: CachePadded::new(Mutex::new(DpEpSplitWorldController::new(w))),
            condvar: Condvar::new(),
            aborted: CachePadded::new(AtomicBool::new(false)),
            wave_waiters: CachePadded::new(AtomicUsize::new(0)),
            wave_gen_atomic: CachePadded::new(AtomicU64::new(0)),
            narrow_gen_atomic: CachePadded::new(AtomicU64::new(0)),
            prepare_gen_atomic: CachePadded::new(AtomicU64::new(0)),
            midpoint_gen_atomic: CachePadded::new(AtomicU64::new(0)),
        }
    }

    /// Wakes threads parked on `self.condvar` only when at least one sleeper is registered
    /// under `state`, avoiding kernel `futex_wake` overhead on spin-hit barrier releases.
    #[inline]
    fn notify_sleepers(&self, state: &CoordState) {
        if state.condvar_sleepers > 0 {
            self.condvar.notify_all();
        }
    }

    /// Parks on `self.condvar` while tracking sleeper occupancy under `state`.
    #[inline]
    fn condvar_wait<'a>(&'a self, mut state: MutexGuard<'a, CoordState>) -> MutexGuard<'a, CoordState> {
        state.condvar_sleepers += 1;
        let mut state = self.condvar.wait(state).unwrap_or_else(|e| e.into_inner());
        state.condvar_sleepers -= 1;
        state
    }

    /// Parks on `self.condvar` with a timeout while tracking sleeper occupancy under `state`.
    #[inline]
    fn condvar_wait_timeout<'a>(
        &'a self,
        mut state: MutexGuard<'a, CoordState>,
        timeout: Duration,
    ) -> MutexGuard<'a, CoordState> {
        state.condvar_sleepers += 1;
        let (mut state, _) = self
            .condvar
            .wait_timeout(state, timeout)
            .unwrap_or_else(|e| e.into_inner());
        state.condvar_sleepers -= 1;
        state
    }

    /// Spins briefly on `gen_atomic` without holding `self.state`, polling `Instant::elapsed()`
    /// only once per [`BARRIER_SPIN_CHECK_INTERVAL`] iterations. Returns `true` when the
    /// generation advanced without an abort.
    #[inline]
    fn spin_for_generation(&self, gen_atomic: &AtomicU64, generation: u64) -> bool {
        let spin_start = Instant::now();
        loop {
            for _ in 0..BARRIER_SPIN_CHECK_INTERVAL {
                if gen_atomic.load(Ordering::Acquire) != generation {
                    return !self.aborted.load(Ordering::Acquire);
                }
                if self.aborted.load(Ordering::Acquire) {
                    return false;
                }
                std::hint::spin_loop();
            }
            if spin_start.elapsed() >= BARRIER_SPIN_LIMIT {
                return false;
            }
        }
    }

    /// Adaptive barrier wait: spins briefly on the lock-free generation atomic to avoid
    /// futex sleep/wake jitter across lockstep GPU ranks, then falls back to `Condvar::wait`.
    fn wait_for_generation<'a>(
        &'a self,
        state: MutexGuard<'a, CoordState>,
        gen_atomic: &AtomicU64,
        generation: u64,
        read_gen: impl Fn(&CoordState) -> u64,
    ) -> MutexGuard<'a, CoordState> {
        if read_gen(&state) != generation || state.aborted.is_some() {
            return state;
        }
        drop(state);
        let _ = self.spin_for_generation(gen_atomic, generation);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while read_gen(&state) == generation && state.aborted.is_none() {
            state = self.condvar_wait(state);
        }
        state
    }

    /// Adaptive barrier wait for unit-returning barriers (`agree_narrow_prepare`,
    /// `agree_narrow_to_wide`, `agree_hetero_split_phase2`). When the generation advances
    /// cleanly during the spin window without an abort, exits immediately without re-acquiring
    /// `self.state`.
    fn wait_for_generation_unit(
        &self,
        state: MutexGuard<'_, CoordState>,
        gen_atomic: &AtomicU64,
        generation: u64,
        read_gen: impl Fn(&CoordState) -> u64,
    ) -> Result<()> {
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        if read_gen(&state) != generation {
            return Ok(());
        }
        drop(state);
        if self.spin_for_generation(gen_atomic, generation) {
            return Ok(());
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while read_gen(&state) == generation && state.aborted.is_none() {
            state = self.condvar_wait(state);
        }
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        Ok(())
    }

    pub fn catalog(&self) -> &DpEpCatalog {
        &self.catalog
    }

    pub fn mode(&self) -> ExecutionMode {
        ExecutionMode::from_u8(self.mode.load(Ordering::Acquire))
    }

    /// Updates the mid-wave `Wide -> Narrow` downshift hysteresis/cooldown policy
    /// (e.g. enabling shared-`HostStore` thresholds once startup wires the store).
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn set_wide_downshift_config(&self, config: WideDownshiftConfig) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.wide_downshift_config = config;
        state.wide_downshift_streak = 0;
        if state.wide_downshift_cooldown > config.cooldown_waves {
            state.wide_downshift_cooldown = config.cooldown_waves;
        }
    }

    pub fn any_waiting_at_wave(&self) -> bool {
        self.wave_waiters.load(Ordering::Relaxed) > 0
    }

    pub fn wake_all(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.wake_epoch = state.wake_epoch.wrapping_add(1);
        self.notify_sleepers(&state);
    }

    pub fn abort(&self, error: Error) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.aborted.is_none() {
            state.aborted = Some(error);
        }
        self.aborted.store(true, Ordering::Release);
        state.wake_epoch = state.wake_epoch.wrapping_add(1);
        self.notify_sleepers(&state);
    }

    pub fn is_aborted(&self) -> Option<Error> {
        if !self.aborted.load(Ordering::Acquire) {
            return None;
        }
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .aborted
            .clone()
    }

    /// Records a completed Wide collective wave graph duration into the fleet-shared
    /// duration table using the just-completed wave's homogeneity classification.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn record_wave_graph_duration_ns(&self, graph_index: usize, duration_ns: u64) {
        if duration_ns == 0 {
            return;
        }
        if self
            .catalog
            .graphs
            .get(graph_index)
            .is_none_or(|g| g.is_narrow)
        {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let homogeneous = state.last_wave_homogeneous;
        if let Some(cell) = state.graph_durations.get_mut(graph_index) {
            cell.record(duration_ns, homogeneous);
        }
    }

    /// Returns the fleet-shared estimated duration for Wide `graph_index` (preferring
    /// unskewed homogeneous / split-speculative EMA over heterogeneous running minimum).
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn graph_duration_ns(&self, graph_index: usize) -> Option<u64> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state
            .graph_durations
            .get(graph_index)
            .and_then(|cell| cell.estimated_ns())
    }

    /// Returns the active `HeteroSplit` wave's sibling prefill duration floor (`None` when
    /// any active sibling prefill graph in the wave has not been measured yet).
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn hetero_split_prefill_floor_ns(&self) -> Option<u64> {
        let ns = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .hetero_split_prefill_floor_ns;
        (ns > 0).then_some(ns)
    }

    #[cfg(test)]
    pub(crate) fn record_graph_duration_for_test(
        &self,
        graph_index: usize,
        duration_ns: u64,
        homogeneous: bool,
    ) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cell) = state.graph_durations.get_mut(graph_index) {
            cell.record(duration_ns, homogeneous);
        }
    }

    pub fn startup_generation(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .startup_generation
    }

    /// Synchronizes all `W` ranks during startup tuning-graph execution.
    pub fn startup_barrier(&self, rank: usize) -> Result<()> {
        self.startup_barrier_with_release(rank, || {})
    }

    /// Synchronizes all `W` ranks at a startup barrier and invokes `on_release`
    /// exactly once on the last-arriving rank under the coordinator lock before
    /// any rank is released into the next phase.
    pub fn startup_barrier_with_release(
        &self,
        rank: usize,
        on_release: impl FnOnce(),
    ) -> Result<()> {
        if rank >= self.catalog.world_size {
            return Err("DP-EP rank index out of range".into());
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        if state.startup_arrived_ranks[rank] {
            return Err("DP-EP rank entered startup barrier twice in one generation".into());
        }
        let generation = state.startup_generation;
        state.startup_arrived_ranks[rank] = true;
        state.startup_arrived += 1;
        if state.startup_arrived == self.catalog.world_size {
            on_release();
            state.startup_arrived_ranks.fill(false);
            state.startup_arrived = 0;
            state.startup_generation = generation.wrapping_add(1);
            self.notify_sleepers(&state);
            return Ok(());
        }
        while state.startup_generation == generation {
            if let Some(err) = &state.aborted {
                return Err(err.clone());
            }
            state = self.condvar_wait(state);
        }
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        Ok(())
    }

    /// Exchanges collective wave proposals across all `W` ranks and returns the identical
    /// `(wake_epoch, DpEpWaveDecision)` to every rank.
    #[cfg(test)]
    pub fn agree_wave(
        &self,
        rank: usize,
        proposal: DpEpRankProposal,
        stop: &AtomicBool,
    ) -> Result<(u64, DpEpWaveDecision)> {
        self.agree_wave_with_reentry(rank, proposal, false, stop, || false)
    }

    /// Exchanges Wide-mode collective wave proposals across all `W` ranks, optionally
    /// re-entering [`ExecutionMode::Narrow`] at a clean idle boundary when every rank has
    /// zero active/parked/pending requests and `can_reenter_narrow` confirms fleet ingress
    /// fits within `dp_ep_narrow_max_fleet_concurrency`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn agree_wave_with_reentry(
        &self,
        rank: usize,
        proposal: DpEpRankProposal,
        rank_idle: bool,
        stop: &AtomicBool,
        can_reenter_narrow: impl FnOnce() -> bool,
    ) -> Result<(u64, DpEpWaveDecision)> {
        let outcome = self.agree_wave_with_downshift(
            rank,
            proposal,
            WideDownshiftRankStatus {
                rank_idle,
                ..Default::default()
            },
            stop,
            can_reenter_narrow,
            |_, _| false,
        )?;
        Ok((outcome.wake_epoch, outcome.decision))
    }

    /// Exchanges Wide-mode collective wave proposals across all `W` ranks, supporting
    /// both clean idle `ReturnToNarrow` (`live_downshift == false`) and sustained
    /// low-occupancy mid-wave `Wide -> Narrow` downshift (`live_downshift == true`).
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn agree_wave_with_downshift(
        &self,
        rank: usize,
        proposal: DpEpRankProposal,
        status: WideDownshiftRankStatus,
        stop: &AtomicBool,
        can_reenter_narrow: impl FnOnce() -> bool,
        can_downshift_narrow: impl FnOnce(usize, usize) -> bool,
    ) -> Result<DpEpWaveOutcome> {
        if rank >= self.catalog.world_size {
            return Err("DP-EP rank index out of range".into());
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        if state.wave_proposals[rank].is_some() {
            return Err("DP-EP rank submitted duplicate wave proposal in one generation".into());
        }
        let generation = state.wave_generation;
        state.wave_proposals[rank] = Some(proposal);
        state.wave_downshift_status[rank] = status;
        state.wave_arrived += 1;
        if state.wave_arrived == self.catalog.world_size {
            let mut proposals = std::mem::take(&mut state.wave_proposals_scratch);
            proposals.clear();
            for slot in &mut state.wave_proposals {
                proposals.push(slot.take().unwrap());
            }
            let mut all_idle = true;
            let mut all_eligible = true;
            let mut fleet_active = 0usize;
            let mut fleet_context_tokens = 0usize;
            let mut fleet_max_remaining = 0usize;
            for rank_status in &state.wave_downshift_status {
                all_idle &= rank_status.rank_idle;
                all_eligible &= rank_status.eligible;
                fleet_active = fleet_active.saturating_add(rank_status.active_slots);
                fleet_context_tokens =
                    fleet_context_tokens.saturating_add(rank_status.active_context_tokens);
                fleet_max_remaining = fleet_max_remaining.max(rank_status.max_remaining_tokens);
            }
            state
                .wave_downshift_status
                .fill(WideDownshiftRankStatus::default());
            let stopped = stop.load(Ordering::Acquire);
            let mut decision = decide_dp_ep_wave(&self.catalog, &proposals, stopped);
            proposals.clear();
            state.wave_proposals_scratch = proposals;
            let mut live_downshift = false;
            let abort_on_callback_panic = |state: &mut CoordState, msg: &str| {
                let err = crate::Error::execution(crate::ExecutionError::Worker, msg);
                state.aborted.get_or_insert(err);
                self.aborted.store(true, Ordering::Release);
                state.wave_arrived = 0;
                state.wave_outcome = None;
                state.wave_generation = generation.wrapping_add(1);
                self.wave_gen_atomic
                    .store(state.wave_generation, Ordering::Release);
                self.notify_sleepers(state);
            };
            if !stopped
                && decision == DpEpWaveDecision::Idle
                && self.catalog.is_dual_catalog()
                && all_idle
            {
                state.wide_downshift_streak = 0;
                state.wide_downshift_cooldown = 0;
                let reenter =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(can_reenter_narrow));
                match reenter {
                    Ok(true) => {
                        self.mode
                            .store(ExecutionMode::Narrow as u8, Ordering::Release);
                        decision = DpEpWaveDecision::ReturnToNarrow;
                    }
                    Ok(false) => {}
                    Err(payload) => {
                        abort_on_callback_panic(
                            &mut state,
                            "DP-EP coordinator Wide -> Narrow re-entry callback panicked",
                        );
                        drop(state);
                        std::panic::resume_unwind(payload);
                    }
                }
            } else if !stopped
                && self.catalog.is_dual_catalog()
                && !matches!(decision, DpEpWaveDecision::Stop)
            {
                let cfg = state.wide_downshift_config;
                if state.wide_downshift_cooldown > 0 {
                    state.wide_downshift_cooldown -= 1;
                    state.wide_downshift_streak = 0;
                } else if cfg.hysteresis_waves > 0 {
                    let downshift_max =
                        cfg.max_active_lanes(self.catalog.dp_ep_narrow_max_fleet_concurrency);
                    let tokens_ok = cfg.shared_host_store
                        || fleet_context_tokens <= cfg.max_reprefill_tokens;
                    let eligible_wave = all_eligible
                        && fleet_active >= 1
                        && fleet_active <= downshift_max
                        && tokens_ok
                        && fleet_max_remaining >= cfg.min_remaining_tokens;
                    if eligible_wave {
                        state.wide_downshift_streak =
                            state.wide_downshift_streak.saturating_add(1);
                        if state.wide_downshift_streak >= cfg.hysteresis_waves {
                            let allow = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                                || can_downshift_narrow(fleet_active, downshift_max),
                            ));
                            match allow {
                                Ok(true) => {
                                    state.wide_downshift_streak = 0;
                                    self.mode
                                        .store(ExecutionMode::Narrow as u8, Ordering::Release);
                                    decision = DpEpWaveDecision::ReturnToNarrow;
                                    live_downshift = true;
                                }
                                Ok(false) => {
                                    state.wide_downshift_streak = 0;
                                }
                                Err(payload) => {
                                    abort_on_callback_panic(
                                        &mut state,
                                        "DP-EP coordinator Wide -> Narrow downshift callback panicked",
                                    );
                                    drop(state);
                                    std::panic::resume_unwind(payload);
                                }
                            }
                        }
                    } else {
                        state.wide_downshift_streak = 0;
                    }
                }
            } else {
                state.wide_downshift_streak = 0;
            }
            state.last_wave_homogeneous = matches!(
                decision,
                DpEpWaveDecision::Homogeneous { .. } | DpEpWaveDecision::SplitSpeculative { .. }
            );
            state.hetero_split_prefill_floor_ns = match &decision {
                DpEpWaveDecision::HeteroSplit { actions, .. } => {
                    compute_hetero_split_prefill_floor_ns(&state.graph_durations, actions)
                }
                _ => 0,
            };
            let epoch = state.wake_epoch;
            let outcome = DpEpWaveOutcome {
                wake_epoch: epoch,
                decision,
                live_downshift,
            };
            state.wave_outcome = Some(outcome.clone());
            state.wave_arrived = 0;
            state.wave_generation = generation.wrapping_add(1);
            self.wave_gen_atomic
                .store(state.wave_generation, Ordering::Release);
            self.notify_sleepers(&state);
            return Ok(outcome);
        }
        self.wave_waiters.fetch_add(1, Ordering::Relaxed);
        let state = self.wait_for_generation(state, &self.wave_gen_atomic, generation, |s| {
            s.wave_generation
        });
        let result = if let Some(err) = &state.aborted {
            Err(err.clone())
        } else {
            Ok(state.wave_outcome.clone().unwrap())
        };
        drop(state);
        self.wave_waiters.fetch_sub(1, Ordering::Relaxed);
        result
    }

    fn fail_narrow_cycle(&self, state: &mut CoordState, generation: u64, message: String) -> Error {
        let err = crate::Error::execution(crate::ExecutionError::State, message);
        state.aborted.get_or_insert_with(|| err.clone());
        self.aborted.store(true, Ordering::Release);
        state.narrow_arrived = 0;
        state.narrow_decision = None;
        state.narrow_generation = generation.wrapping_add(1);
        self.narrow_gen_atomic
            .store(state.narrow_generation, Ordering::Release);
        self.notify_sleepers(state);
        err
    }

    /// Synchronizes all `W` ranks at a dual-catalog Narrow-mode cycle boundary.
    ///
    /// Rejects duplicate arrivals within one generation, aborts if ranks disagree on
    /// `(active_count, parked_count, pending_count)`, `queue_fingerprint`, or `newest_decode_slot`,
    /// ORs per-rank `cancels`, `pressure`, and `retry_deferred` fields, and aborts waiting peers
    /// if `on_leader` panics. The leader rank executes
    /// `on_leader(surviving, cancels, pressure_action, retry_deferred, rank0_step)` while all `W`
    /// ranks are paused at the barrier, returning one identical [`NarrowCycleDecision`].
    pub fn agree_narrow_cycle(
        &self,
        rank: usize,
        status: NarrowRankStatus,
        stop: &AtomicBool,
        on_leader: impl FnOnce(
            NarrowSurvivingCounts,
            NarrowCancelMasks,
            Option<NarrowPressureAction>,
            bool,
            NarrowStep,
        ) -> NarrowCycleDecision,
    ) -> Result<(u64, NarrowCycleDecision)> {
        if rank >= self.catalog.world_size {
            return Err("DP-EP rank index out of range".into());
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        if state.narrow_statuses[rank].is_some() {
            return Err(
                "DP-EP rank submitted duplicate narrow cycle status in one generation".into(),
            );
        }
        let generation = state.narrow_generation;
        state.narrow_statuses[rank] = Some(status);
        state.narrow_arrived += 1;
        if state.narrow_arrived == self.catalog.world_size {
            let mut statuses = std::mem::take(&mut state.narrow_statuses_scratch);
            statuses.clear();
            for slot in &mut state.narrow_statuses {
                statuses.push(slot.take().unwrap());
            }
            let expected_counts = (
                statuses[0].active_count,
                statuses[0].parked_count,
                statuses[0].pending_count,
            );
            if let Some((bad_rank, bad)) = statuses.iter().enumerate().find(|(_, s)| {
                (s.active_count, s.parked_count, s.pending_count) != expected_counts
            }) {
                let msg = format!(
                    "DP-EP narrow rank {bad_rank} queue counts {:?} diverged from rank 0 {:?}",
                    (bad.active_count, bad.parked_count, bad.pending_count),
                    expected_counts
                );
                statuses.clear();
                state.narrow_statuses_scratch = statuses;
                return Err(self.fail_narrow_cycle(&mut state, generation, msg));
            }
            let expected_fingerprint = statuses[0].queue_fingerprint;
            if let Some((bad_rank, bad)) = statuses
                .iter()
                .enumerate()
                .find(|(_, s)| s.queue_fingerprint != expected_fingerprint)
            {
                let msg = format!(
                    "DP-EP narrow rank {bad_rank} queue fingerprint {:#018x} diverged from rank 0 {:#018x}",
                    bad.queue_fingerprint, expected_fingerprint
                );
                statuses.clear();
                state.narrow_statuses_scratch = statuses;
                return Err(self.fail_narrow_cycle(&mut state, generation, msg));
            }
            let expected_newest_decode = statuses[0].newest_decode_slot;
            if let Some((bad_rank, bad)) = statuses
                .iter()
                .enumerate()
                .find(|(_, s)| s.newest_decode_slot != expected_newest_decode)
            {
                let msg = format!(
                    "DP-EP narrow rank {bad_rank} newest preemptable decode slot {:?} diverged from rank 0 {:?}",
                    bad.newest_decode_slot, expected_newest_decode
                );
                statuses.clear();
                state.narrow_statuses_scratch = statuses;
                return Err(self.fail_narrow_cycle(&mut state, generation, msg));
            }
            let cancels = statuses
                .iter()
                .fold(NarrowCancelMasks::default(), |acc, s| acc.bit_or(&s.cancels));
            let pressure = statuses
                .iter()
                .fold(NarrowReservationPressure::default(), |acc, s| {
                    acc.bit_or(s.pressure)
                });
            let pressure_action = if !pressure.finish_early_mask.is_empty() {
                Some(NarrowPressureAction::FinishEarly(pressure.finish_early_mask))
            } else if pressure.starved {
                let Some(slot) = expected_newest_decode else {
                    statuses.clear();
                    state.narrow_statuses_scratch = statuses;
                    return Err(self.fail_narrow_cycle(
                        &mut state,
                        generation,
                        "DP-EP narrow rank reported decode reservation starvation without a preemptable decode slot".into(),
                    ));
                };
                Some(NarrowPressureAction::PreemptSlot(slot))
            } else {
                None
            };
            let retry_deferred = statuses.iter().any(|s| s.retry_deferred);
            let prefill_chunk_size = statuses
                .iter()
                .map(|s| s.prefill_chunk_size)
                .min()
                .unwrap_or(0);
            let heavy_prefill_burst = prefill_chunk_size > 0
                && statuses.iter().any(|s| !s.owned_prefill_work.is_empty())
                && {
                    let mut per_rank_work: SmallCopyBuf<&[NarrowOwnedPrefillWork], 16> =
                        SmallCopyBuf::new(&[]);
                    for s in &statuses {
                        per_rank_work.push(s.owned_prefill_work.as_slice());
                    }
                    should_escalate_narrow_prefill_burst(
                        per_rank_work.as_slice(),
                        prefill_chunk_size,
                    )
                };
            let surviving = NarrowSurvivingCounts {
                active: expected_counts
                    .0
                    .saturating_sub(NarrowCancelMasks::count_words(&cancels.active)),
                parked: expected_counts
                    .1
                    .saturating_sub(NarrowCancelMasks::count_words(&cancels.parked)),
                pending: expected_counts
                    .2
                    .saturating_sub(NarrowCancelMasks::count_words(&cancels.pending)),
                heavy_prefill_burst,
            };
            let rank0_step = statuses[0].proposed_step.take().unwrap_or(NarrowStep::Idle);
            statuses.clear();
            state.narrow_statuses_scratch = statuses;
            let decision = if stop.load(Ordering::Acquire) {
                NarrowCycleDecision::Stop
            } else {
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    on_leader(surviving, cancels, pressure_action, retry_deferred, rank0_step)
                })) {
                    Ok(decision) => decision,
                    Err(payload) => {
                        let err = crate::Error::execution(
                            crate::ExecutionError::Worker,
                            "DP-EP coordinator narrow cycle leader callback panicked",
                        );
                        state.aborted.get_or_insert(err);
                        self.aborted.store(true, Ordering::Release);
                        state.narrow_arrived = 0;
                        state.narrow_decision = None;
                        state.narrow_generation = generation.wrapping_add(1);
                        self.narrow_gen_atomic
                            .store(state.narrow_generation, Ordering::Release);
                        self.notify_sleepers(&state);
                        drop(state);
                        std::panic::resume_unwind(payload);
                    }
                }
            };
            if matches!(decision, NarrowCycleDecision::TransitionToWide { .. }) {
                state.wide_downshift_streak = 0;
                state.wide_downshift_cooldown = state.wide_downshift_config.cooldown_waves;
                self.mode
                    .store(ExecutionMode::Wide as u8, Ordering::Release);
            }
            let epoch = state.wake_epoch;
            state.narrow_decision = Some((epoch, decision.clone()));
            state.narrow_arrived = 0;
            state.narrow_generation = generation.wrapping_add(1);
            self.narrow_gen_atomic
                .store(state.narrow_generation, Ordering::Release);
            self.notify_sleepers(&state);
            return Ok((epoch, decision));
        }
        self.wave_waiters.fetch_add(1, Ordering::Relaxed);
        let state = self.wait_for_generation(state, &self.narrow_gen_atomic, generation, |s| {
            s.narrow_generation
        });
        let result = if let Some(err) = &state.aborted {
            Err(err.clone())
        } else {
            Ok(state.narrow_decision.clone().unwrap())
        };
        drop(state);
        self.wave_waiters.fetch_sub(1, Ordering::Relaxed);
        result
    }

    /// Reaches unanimous cross-rank admission and prefix-cache consensus during Narrow mode.
    ///
    /// Rejects duplicate rank arrivals within one generation. Non-capacity errors take
    /// precedence over `AdmissionError::Capacity` (lowest rank wins) so the owning rank always
    /// emits a deterministic rejection even when only a shadow rank fails. When every rank
    /// succeeds, intersects their resident matching prefix lengths to select the greatest
    /// common nonzero prefix length resident on every rank (`common_prefix`), or `None` when
    /// no common resident prefix exists.
    pub fn agree_narrow_prefix(
        &self,
        rank: usize,
        local: std::result::Result<Vec<u64>, crate::Error>,
    ) -> Result<NarrowPrefixConsensus> {
        if rank >= self.catalog.world_size {
            return Err("DP-EP rank index out of range".into());
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        if state.prefix_entries[rank].is_some() {
            return Err(
                "DP-EP rank submitted duplicate narrow prefix proposal in one generation".into(),
            );
        }
        let generation = state.prefix_generation;
        state.prefix_entries[rank] = Some(local);
        state.prefix_arrived += 1;
        if state.prefix_arrived == self.catalog.world_size {
            let entries: Vec<std::result::Result<Vec<u64>, crate::Error>> = state
                .prefix_entries
                .iter_mut()
                .map(|slot| slot.take().unwrap())
                .collect();
            let fatal = entries.iter().find_map(|entry| match entry {
                Err(err) if !matches!(err, crate::Error::Admission(crate::AdmissionError::Capacity(_))) => {
                    Some(err.clone())
                }
                _ => None,
            });
            let consensus = if let Some(err) = fatal {
                NarrowPrefixConsensus::Rejected(err)
            } else if entries.iter().any(Result::is_err) {
                NarrowPrefixConsensus::CapacityDeferred
            } else {
                let mut lists: Vec<Vec<u64>> = entries
                    .into_iter()
                    .map(|e| {
                        let mut v = e.expect("fatal and capacity errors already handled");
                        v.retain(|&len| len > 0);
                        v.sort_unstable();
                        v.dedup();
                        v
                    })
                    .collect();
                let mut deepest_prefix = 0u64;
                let mut deepest_ranks = Vec::new();
                for (r, list) in lists.iter().enumerate() {
                    if let Some(&max_len) = list.last() {
                        if max_len > deepest_prefix {
                            deepest_prefix = max_len;
                            deepest_ranks.clear();
                            deepest_ranks.push(r);
                        } else if max_len == deepest_prefix && max_len > 0 {
                            deepest_ranks.push(r);
                        }
                    }
                }
                let common_prefix = if lists.iter().any(Vec::is_empty) {
                    None
                } else {
                    let first = lists.swap_remove(0);
                    first
                        .into_iter()
                        .rev()
                        .find(|len| lists.iter().all(|other| other.binary_search(len).is_ok()))
                };
                NarrowPrefixConsensus::Admit {
                    common_prefix,
                    deepest_prefix,
                    deepest_ranks,
                }
            };
            state.prefix_consensus = Some(consensus.clone());
            state.prefix_arrived = 0;
            state.prefix_generation = generation.wrapping_add(1);
            self.notify_sleepers(&state);
            return Ok(consensus);
        }
        loop {
            if let Some(err) = &state.aborted {
                return Err(err.clone());
            }
            if state.prefix_generation != generation {
                return Ok(state.prefix_consensus.clone().unwrap());
            }
            state = self.condvar_wait(state);
        }
    }

    /// Reaches unanimous cross-rank agreement on committed `(slot, is_restore, consumed_tokens)`
    /// after local scheduler reservation during Narrow admission.
    ///
    /// Rejects duplicate rank arrivals within one generation. Non-capacity errors take precedence
    /// over `AdmissionError::Capacity` (lowest rank wins). When every rank succeeds on the same
    /// slot but differs on initial phase or consumed prefix length, returns
    /// [`NarrowCommitConsensus::RetryCold`] so every rank cancels its reservation and retries cold
    /// in lockstep. Slot disagreement returns [`NarrowCommitConsensus::Diverged`].
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn agree_narrow_commit(
        &self,
        rank: usize,
        local: std::result::Result<NarrowCommittedAdmission, crate::Error>,
    ) -> Result<NarrowCommitConsensus> {
        if rank >= self.catalog.world_size {
            return Err("DP-EP rank index out of range".into());
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        if state.commit_entries[rank].is_some() {
            return Err(
                "DP-EP rank submitted duplicate narrow commit status in one generation".into(),
            );
        }
        let generation = state.commit_generation;
        state.commit_entries[rank] = Some(local);
        state.commit_arrived += 1;
        if state.commit_arrived == self.catalog.world_size {
            let fatal = state.commit_entries.iter().find_map(|slot| match slot.as_ref().unwrap() {
                Err(err)
                    if !matches!(err, crate::Error::Admission(crate::AdmissionError::Capacity(_))) =>
                {
                    Some(err.clone())
                }
                _ => None,
            });
            let consensus = if let Some(err) = fatal {
                NarrowCommitConsensus::Rejected(err)
            } else if state
                .commit_entries
                .iter()
                .any(|slot| slot.as_ref().unwrap().is_err())
            {
                NarrowCommitConsensus::CapacityDeferred
            } else {
                let first = *state.commit_entries[0].as_ref().unwrap().as_ref().unwrap();
                if let Some((bad_rank, bad)) = state
                    .commit_entries
                    .iter()
                    .enumerate()
                    .skip(1)
                    .find_map(|(r, slot)| {
                        slot.as_ref()
                            .unwrap()
                            .as_ref()
                            .ok()
                            .filter(|c| c.slot != first.slot)
                            .map(|c| (r, *c))
                    })
                {
                    NarrowCommitConsensus::Diverged(format!(
                        "DP-EP narrow rank {bad_rank} committed slot {} instead of rank 0 slot {}",
                        bad.slot, first.slot
                    ))
                } else if state.commit_entries.iter().skip(1).any(|slot| {
                    let c = slot.as_ref().unwrap().as_ref().unwrap();
                    c.is_restore != first.is_restore || c.consumed_tokens != first.consumed_tokens
                }) {
                    NarrowCommitConsensus::RetryCold
                } else {
                    NarrowCommitConsensus::Committed(first)
                }
            };
            for slot in &mut state.commit_entries {
                *slot = None;
            }
            state.commit_consensus = Some(consensus.clone());
            state.commit_arrived = 0;
            state.commit_generation = generation.wrapping_add(1);
            self.notify_sleepers(&state);
            return Ok(consensus);
        }
        loop {
            if let Some(err) = &state.aborted {
                return Err(err.clone());
            }
            if state.commit_generation != generation {
                return Ok(state.commit_consensus.clone().unwrap());
            }
            state = self.condvar_wait(state);
        }
    }

    /// Confirms all `W` ranks completed pre-submit staging for a lockstep Narrow step before any
    /// rank submits to its backend.
    ///
    /// Rejects duplicate rank arrivals within one generation. On the first local error, aborts the
    /// coordinator immediately and wakes all waiting peers with that error so no rank enters a
    /// blocking collective alone.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn agree_narrow_prepare(&self, rank: usize, local: Result<()>) -> Result<()> {
        self.agree_narrow_prepare_inner(rank, local, false)
    }

    /// Synchronizes all `W` ranks at a Narrow-to-Wide escalation boundary after every rank has
    /// placed escalated and remaining non-shadow requests into Wide ingress queues and swapped
    /// local scheduler state. Atomically switches [`Self::mode`] to [`ExecutionMode::Wide`] once
    /// all `W` ranks report `Ok(())`, guaranteeing happens-before visibility before any rank
    /// drains its Wide queue.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn agree_narrow_to_wide(&self, rank: usize, local: Result<()>) -> Result<()> {
        self.agree_narrow_prepare_inner(rank, local, true)
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    fn agree_narrow_prepare_inner(
        &self,
        rank: usize,
        local: Result<()>,
        transition_to_wide: bool,
    ) -> Result<()> {
        if rank >= self.catalog.world_size {
            return Err("DP-EP rank index out of range".into());
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        if state.prepare_arrived_ranks[rank] {
            return Err(
                "DP-EP rank submitted duplicate narrow prepare status in one generation".into(),
            );
        }
        let generation = state.prepare_generation;
        if let Err(err) = local {
            state.aborted.get_or_insert_with(|| err.clone());
            self.aborted.store(true, Ordering::Release);
            state.prepare_arrived = 0;
            state.prepare_arrived_ranks.fill(false);
            state.prepare_generation = generation.wrapping_add(1);
            self.prepare_gen_atomic
                .store(state.prepare_generation, Ordering::Release);
            self.notify_sleepers(&state);
            return Err(err);
        }
        state.prepare_arrived_ranks[rank] = true;
        state.prepare_arrived += 1;
        if state.prepare_arrived == self.catalog.world_size {
            if transition_to_wide {
                state.wide_downshift_streak = 0;
                state.wide_downshift_cooldown = state.wide_downshift_config.cooldown_waves;
                self.mode
                    .store(ExecutionMode::Wide as u8, Ordering::Release);
            }
            state.prepare_arrived = 0;
            state.prepare_arrived_ranks.fill(false);
            state.prepare_generation = generation.wrapping_add(1);
            self.prepare_gen_atomic
                .store(state.prepare_generation, Ordering::Release);
            self.notify_sleepers(&state);
            return Ok(());
        }
        self.wait_for_generation_unit(state, &self.prepare_gen_atomic, generation, |s| {
            s.prepare_generation
        })
    }

    /// Cooperatively waits after an `Idle` wave until either `wake_epoch` advances
    /// (new request arrival or shutdown), the coordinator aborts, or `timeout` elapses.
    pub fn wait_idle(&self, seen_epoch: u64, stop: &AtomicBool, timeout: Duration) -> Result<()> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        if state.wake_epoch != seen_epoch || stop.load(Ordering::Acquire) {
            return Ok(());
        }
        let state = self.condvar_wait_timeout(state, timeout);
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        Ok(())
    }

    /// Exchanges round-`t` Wide-mode phase-2 split verification choices across all `W` ranks
    /// after phase 1 (`SplitProposal`) completes and returns this rank's agreed action.
    ///
    /// Permits heterogeneous per-rank verification from `ladder` plus `zero_live_full_main`
    /// on idle ranks strictly when `catalog.hetero_enabled()`, `zero_live_full_main` is
    /// declared, every active rank's chosen verifier is single-strip `FullMainOnly`, and
    /// total live cross-rank tokens (`ZeroLive` contributes 0) fit within
    /// `ep_hetero_recv_tokens`. Otherwise fails closed to homogeneous verification using
    /// the largest active verifier.
    #[allow(dead_code)]
    pub fn agree_split_verify(
        &self,
        rank: usize,
        ladder: &DpEpSplitLadder,
        rank_choice: Option<DpEpVerifyEntry>,
    ) -> Result<DpEpSplitVerifyAction> {
        if rank >= self.catalog.world_size {
            return Err("DP-EP rank index out of range".into());
        }
        if ladder.is_narrow || ladder.verifiers.is_empty() {
            let err = crate::Error::execution(
                crate::ExecutionError::State,
                "DP-EP wide split verify barrier requires a non-empty wide split ladder",
            );
            self.abort(err.clone());
            return Err(err);
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        if state.midpoint_arrived_ranks[rank] {
            return Err("DP-EP rank entered split verify barrier twice in one generation".into());
        }
        if let Some(choice) = rank_choice
            && !ladder.verifiers.contains(&choice)
        {
            let err = crate::Error::execution(
                crate::ExecutionError::State,
                "DP-EP wide split verify choice is not a member of the active wide ladder",
            );
            state.aborted.get_or_insert_with(|| err.clone());
            self.aborted.store(true, Ordering::Release);
            state.midpoint_arrived_ranks.fill(false);
            state.midpoint_arrived = 0;
            state.midpoint_verify_choices.fill(None);
            state.midpoint_wide_meta = None;
            state.midpoint_wide_actions.clear();
            state.midpoint_generation = state.midpoint_generation.wrapping_add(1);
            self.midpoint_gen_atomic
                .store(state.midpoint_generation, Ordering::Release);
            self.notify_sleepers(&state);
            return Err(err);
        }
        let generation = state.midpoint_generation;
        state.midpoint_arrived_ranks[rank] = true;
        state.midpoint_verify_choices[rank] = rank_choice;
        state.midpoint_arrived += 1;
        if state.midpoint_arrived == self.catalog.world_size {
            let mut choices: SmallCopyBuf<Option<DpEpVerifyEntry>, 16> = SmallCopyBuf::new(None);
            for slot in &mut state.midpoint_verify_choices {
                choices.push(slot.take());
            }
            let choices = choices.as_slice();
            let can_hetero = self.catalog.hetero_enabled()
                && self.catalog.zero_live_full_main.is_some()
                && choices.iter().flatten().all(|entry| {
                    let info = self.catalog.graph(entry.graph_index);
                    info.collective_class == CollectiveClass::FullMainOnly && info.single_strip
                });
            let use_hetero = if can_hetero {
                // Zero-live idle ranks contribute 0 live tokens to the EP all-to-all wire budget;
                // each active SplitVerify rank sends at most its verifier `packed_token_capacity`.
                let total_tokens: usize = choices
                    .iter()
                    .flatten()
                    .map(|entry| entry.packed_token_capacity)
                    .fold(0usize, usize::saturating_add);
                total_tokens <= self.catalog.ep_hetero_recv_tokens
            } else {
                false
            };
            state.midpoint_wide_actions.clear();
            if use_hetero {
                let zero_graph = self.catalog.zero_live_full_main.unwrap();
                for choice in choices {
                    state.midpoint_wide_actions.push(match choice {
                        Some(entry) => DpEpSplitVerifyAction::Verify(*entry),
                        None => DpEpSplitVerifyAction::ZeroLive {
                            graph_index: zero_graph,
                        },
                    });
                }
            } else {
                let max_demand = choices
                    .iter()
                    .flatten()
                    .map(|e| e.packed_token_capacity)
                    .max()
                    .unwrap_or(0);
                let agreed = ladder.verifier_for_demand(max_demand);
                for choice in choices {
                    state.midpoint_wide_actions.push(match choice {
                        Some(_) => DpEpSplitVerifyAction::Verify(agreed),
                        None => DpEpSplitVerifyAction::ZeroLive {
                            graph_index: agreed.graph_index,
                        },
                    });
                }
            }
            let mine = state.midpoint_wide_actions[rank];
            state.midpoint_arrived_ranks.fill(false);
            state.midpoint_arrived = 0;
            state.midpoint_wide_meta = Some((generation, 0));
            state.midpoint_generation = generation.wrapping_add(1);
            self.midpoint_gen_atomic
                .store(state.midpoint_generation, Ordering::Release);
            self.notify_sleepers(&state);
            return Ok(mine);
        }
        let state = self.wait_for_generation(state, &self.midpoint_gen_atomic, generation, |s| {
            s.midpoint_generation
        });
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        Ok(state.midpoint_wide_actions[rank])
    }

    /// Synchronizes all `W` ranks at the Wide split speculative midpoint using per-rank causal
    /// marginal token-gain bids and elects a single lockstep verifier capacity via
    /// [`DpEpSplitWorldController`], assigning `ZeroLive` on idle ranks (using
    /// `zero_live_full_main` when heterogeneous receive budget permits, else zero-live on the
    /// agreed verifier graph).
    ///
    /// Returns `(wave_step, agreed_packed, action)` where `wave_step` and `agreed_packed`
    /// correlate subsequent [`Self::record_split_outcome`] reports across ranks without an extra
    /// barrier.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn agree_split_verify_causal(
        &self,
        rank: usize,
        ladder: &DpEpSplitLadder,
        bid: DpEpSplitMidpointBid,
    ) -> Result<(u64, usize, DpEpSplitVerifyAction)> {
        if rank >= self.catalog.world_size {
            return Err("DP-EP rank index out of range".into());
        }
        if ladder.is_narrow || ladder.verifiers.is_empty() {
            let err = crate::Error::execution(
                crate::ExecutionError::State,
                "DP-EP wide split verify barrier requires a non-empty wide split ladder",
            );
            self.abort(err.clone());
            return Err(err);
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        if state.midpoint_arrived_ranks[rank] {
            return Err("DP-EP rank entered split verify barrier twice in one generation".into());
        }
        let generation = state.midpoint_generation;
        state.midpoint_arrived_ranks[rank] = true;
        state.midpoint_causal_bids[rank] = Some(bid);
        state.midpoint_arrived += 1;
        if state.midpoint_arrived == self.catalog.world_size {
            let mut bids = std::mem::take(&mut state.midpoint_bids_scratch);
            bids.clear();
            for slot in &mut state.midpoint_causal_bids {
                bids.push(slot.take().unwrap());
            }
            let elected_packed = {
                let mut ctrl = self
                    .split_controller
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                ctrl.elect(&bids, generation)
            };
            let agreed = ladder.verifier_for_demand(elected_packed);
            let active_count = bids.iter().filter(|b| b.submitted_lanes > 0).count();
            let agreed_info = self.catalog.graph(agreed.graph_index);
            let idle_graph = if active_count < self.catalog.world_size
                && self.catalog.hetero_enabled()
                && agreed_info.collective_class == CollectiveClass::FullMainOnly
                && agreed_info.single_strip
                && let Some(zero_graph) = self.catalog.zero_live_full_main
                && active_count.saturating_mul(agreed_info.effective_tokens)
                    <= self.catalog.ep_hetero_recv_tokens
            {
                zero_graph
            } else {
                agreed.graph_index
            };
            state.midpoint_wide_actions.clear();
            for b in &bids {
                state.midpoint_wide_actions.push(if b.submitted_lanes > 0 {
                    DpEpSplitVerifyAction::Verify(agreed)
                } else {
                    DpEpSplitVerifyAction::ZeroLive {
                        graph_index: idle_graph,
                    }
                });
            }
            bids.clear();
            state.midpoint_bids_scratch = bids;
            let mine = state.midpoint_wide_actions[rank];
            let agreed_packed = agreed.packed_token_capacity;
            state.midpoint_arrived_ranks.fill(false);
            state.midpoint_arrived = 0;
            state.midpoint_wide_meta = Some((generation, agreed_packed));
            state.midpoint_generation = generation.wrapping_add(1);
            self.midpoint_gen_atomic
                .store(state.midpoint_generation, Ordering::Release);
            self.notify_sleepers(&state);
            return Ok((generation, agreed_packed, mine));
        }
        let state = self.wait_for_generation(state, &self.midpoint_gen_atomic, generation, |s| {
            s.midpoint_generation
        });
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        let (step, agreed_packed) = state.midpoint_wide_meta.unwrap();
        Ok((step, agreed_packed, state.midpoint_wide_actions[rank]))
    }

    /// Feeds one rank's completed Wide split round timing and token yield into the world-shared
    /// causal Dinkelbach controller without blocking on peer ranks.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn record_split_outcome(&self, rank: usize, outcome: DpEpSplitRankOutcome) {
        let mut ctrl = self
            .split_controller
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        ctrl.record_outcome(rank, outcome);
    }

    /// Synchronizes all `W` ranks between Phase 1 (`proposal_graph`) and Phase 2
    /// (`FullMainOnly` heterogeneous collective) of [`DpEpWaveDecision::HeteroSplit`]
    /// so any Phase-1 error aborts every peer before entering the Phase-2 collective.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub fn agree_hetero_split_phase2(&self, rank: usize) -> Result<()> {
        if rank >= self.catalog.world_size {
            return Err("DP-EP rank index out of range".into());
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        if state.midpoint_arrived_ranks[rank] {
            return Err(
                "DP-EP rank entered hetero split phase-2 barrier twice in one generation".into(),
            );
        }
        let generation = state.midpoint_generation;
        state.midpoint_arrived_ranks[rank] = true;
        state.midpoint_arrived += 1;
        if state.midpoint_arrived == self.catalog.world_size {
            state.midpoint_arrived_ranks.fill(false);
            state.midpoint_arrived = 0;
            state.midpoint_generation = generation.wrapping_add(1);
            self.midpoint_gen_atomic
                .store(state.midpoint_generation, Ordering::Release);
            self.notify_sleepers(&state);
            return Ok(());
        }
        self.wait_for_generation_unit(state, &self.midpoint_gen_atomic, generation, |s| {
            s.midpoint_generation
        })
    }

    /// Broadcasts rank 0's authoritative Narrow-mode phase-2 verifier choice, per-lane token
    /// lengths, proposal confidence, and optional `packed_grammar_drafts` across all `W` ranks
    /// after lockstep `narrow-packed-proposal*` completes so timing or floating-point drift across
    /// ranks cannot launch mismatched `narrow-packed-verify*` graphs, divergent host query
    /// lengths, or divergent grammar masks.
    pub fn agree_narrow_split_verify(
        &self,
        rank: usize,
        ladder: &DpEpSplitLadder,
        rank0_agreement: Option<NarrowSplitVerifyAgreement>,
    ) -> Result<NarrowSplitVerifyAgreement> {
        if rank >= self.catalog.world_size {
            return Err("DP-EP rank index out of range".into());
        }
        if !ladder.is_narrow || ladder.verifiers.is_empty() {
            let err = crate::Error::execution(
                crate::ExecutionError::State,
                "DP-EP narrow split verify barrier requires a non-empty narrow split ladder",
            );
            self.abort(err.clone());
            return Err(err);
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        if state.midpoint_arrived_ranks[rank] {
            return Err(
                "DP-EP rank entered narrow split verify barrier twice in one generation".into(),
            );
        }
        if (rank == 0) != rank0_agreement.is_some() {
            let err = crate::Error::execution(
                crate::ExecutionError::State,
                format!(
                    "DP-EP narrow split verify choice polarity mismatch on rank {rank}"
                ),
            );
            state.aborted.get_or_insert_with(|| err.clone());
            self.aborted.store(true, Ordering::Release);
            state.midpoint_arrived_ranks.fill(false);
            state.midpoint_arrived = 0;
            state.midpoint_narrow_choice = None;
            state.midpoint_narrow_agreed = None;
            state.midpoint_generation = state.midpoint_generation.wrapping_add(1);
            self.midpoint_gen_atomic
                .store(state.midpoint_generation, Ordering::Release);
            self.notify_sleepers(&state);
            return Err(err);
        }
        if let Some(agreement) = rank0_agreement {
            let max_lane_tokens = ladder
                .token_capacity
                .min(ladder.draft_tokens.saturating_add(1));
            let valid_lengths = !agreement.lane_tokens.is_empty()
                && agreement.lane_tokens.len() <= ladder.batch_capacity
                && agreement
                    .lane_tokens
                    .iter()
                    .all(|&tokens| (1..=max_lane_tokens).contains(&tokens));
            if !ladder.verifiers.contains(&agreement.entry) || !valid_lengths {
                let err = crate::Error::execution(
                    crate::ExecutionError::State,
                    if !valid_lengths {
                        "DP-EP narrow split verify lane lengths are outside the active narrow ladder bounds"
                    } else {
                        "DP-EP narrow split verify choice is not a member of the active narrow ladder"
                    },
                );
                state.aborted.get_or_insert_with(|| err.clone());
                self.aborted.store(true, Ordering::Release);
                state.midpoint_arrived_ranks.fill(false);
                state.midpoint_arrived = 0;
                state.midpoint_narrow_choice = None;
                state.midpoint_narrow_agreed = None;
                state.midpoint_generation = state.midpoint_generation.wrapping_add(1);
                self.midpoint_gen_atomic
                    .store(state.midpoint_generation, Ordering::Release);
                self.notify_sleepers(&state);
                return Err(err);
            }
            state.midpoint_narrow_choice = Some(agreement);
        }
        let generation = state.midpoint_generation;
        state.midpoint_arrived_ranks[rank] = true;
        state.midpoint_arrived += 1;
        if state.midpoint_arrived == self.catalog.world_size {
            let agreed = match state.midpoint_narrow_choice.take() {
                Some(bundle) => bundle,
                None => {
                    let err = crate::Error::execution(
                        crate::ExecutionError::State,
                        "DP-EP narrow split verify barrier completed without rank 0 choice",
                    );
                    state.aborted.get_or_insert_with(|| err.clone());
                    self.aborted.store(true, Ordering::Release);
                    state.midpoint_arrived_ranks.fill(false);
                    state.midpoint_arrived = 0;
                    state.midpoint_narrow_agreed = None;
                    state.midpoint_generation = generation.wrapping_add(1);
                    self.midpoint_gen_atomic
                        .store(state.midpoint_generation, Ordering::Release);
                    self.notify_sleepers(&state);
                    return Err(err);
                }
            };
            state.midpoint_arrived_ranks.fill(false);
            state.midpoint_arrived = 0;
            state.midpoint_narrow_agreed = Some(agreed.clone());
            state.midpoint_generation = generation.wrapping_add(1);
            self.midpoint_gen_atomic
                .store(state.midpoint_generation, Ordering::Release);
            self.notify_sleepers(&state);
            return Ok(agreed);
        }
        let state = self.wait_for_generation(state, &self.midpoint_gen_atomic, generation, |s| {
            s.midpoint_generation
        });
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        Ok(state.midpoint_narrow_agreed.clone().unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::{GraphDescriptor, SamplingMode};

    fn graph(
        name: &str,
        kind: GraphKind,
        batch: usize,
        tokens: usize,
        packed: usize,
        drafts: usize,
    ) -> GraphDescriptor {
        GraphDescriptor {
            name: name.into(),
            kind,
            sampling_mode: SamplingMode::General,
            handle: 1,
            batch_capacity: batch,
            token_capacity: tokens,
            prefill_capacity: 0,
            packed_token_capacity: packed,
            draft_tokens: drafts,
            confidence_width: 0,
            estimated_duration_ns: 1000,
            input_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
        }
    }

    fn dp_ep_manifest() -> ExecutionManifest {
        ExecutionManifest {
            abi_version: 6,
            context: 1,
            device: 0,
            max_active: 4,
            graphs: vec![
                graph("init", GraphKind::Init, 1, 1, 0, 0),
                graph("prefill256", GraphKind::Prefill, 1, 256, 0, 0),
                graph("terminal_prefill256", GraphKind::TerminalPrefill, 1, 256, 0, 0),
                graph("prefill4096", GraphKind::Prefill, 1, 4096, 0, 0),
                graph("terminal_prefill4096", GraphKind::TerminalPrefill, 1, 4096, 0, 0),
                graph("prefill8192", GraphKind::Prefill, 1, 8192, 0, 0),
                graph("terminal_prefill8192", GraphKind::TerminalPrefill, 1, 8192, 0, 0),
                graph("speculative1x1", GraphKind::Speculative, 1, 1, 1, 0),
                graph("speculative4x1", GraphKind::Speculative, 4, 1, 4, 0),
                graph("speculative1x8", GraphKind::Speculative, 1, 8, 8, 7),
                graph("speculative4x8", GraphKind::Speculative, 4, 8, 32, 7),
                graph("packed_prefill4x256", GraphKind::TerminalPrefill, 4, 256, 256, 0),
            ],
            peer_copy_graphs: Vec::new(),
            tuning_graphs: Vec::new(),
            buffers: Vec::new(),
            input_frame_bytes: 0,
            async_transfer_channels: 0,
            queued_upload_module: None,
            completion_token_capacity: 8,
            cache: None,
            collectives: None,
            async_transfers: None,
            engram: None,
            offload: None,
            persistent_workers: Vec::new(),
        }
    }

    #[test]
    fn dp_ep_catalog_classifies_zero_live_anchors_and_single_strip() {
        let manifest = dp_ep_manifest();
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        assert_eq!(catalog.zero_live_full_main, Some(7)); // speculative1x1
        assert_eq!(catalog.zero_live_encoder, Some(1)); // prefill256
        assert!(!catalog.has_standalone_packed_prefill);
        assert!(catalog.graph(4).single_strip); // 4096 <= 4096
        assert!(!catalog.graph(6).single_strip); // 8192 > 4096
        assert!(catalog.graph(11).packed_prefill);
        assert_eq!(catalog.smallest_width_one_for(1), Some(7));
        assert_eq!(catalog.smallest_width_one_for(3), Some(8));

        // Smaller declared strip capacity (2048) reclassifies 4096 as multi-strip.
        let narrow_strip = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 2048,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        assert!(narrow_strip.graph(2).single_strip); // 256 <= 2048
        assert!(!narrow_strip.graph(4).single_strip); // 4096 > 2048
        assert_eq!(narrow_strip.zero_live_full_main, Some(7));
        assert_eq!(narrow_strip.zero_live_encoder, Some(1));

        // Undeclared strip capacity (`ep_max_local_tokens == 0`) with `ep_hetero_recv_tokens > 0`
        // resolves to the exporter default single-strip limit (4096): 4096 is single-strip, 8192 is not.
        let default_strip = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 0,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        assert!(default_strip.hetero_enabled());
        assert_eq!(
            default_strip.effective_ep_max_local_tokens,
            DEFAULT_EP_MAX_LOCAL_TOKENS
        );
        assert!(default_strip.graph(4).single_strip); // 4096 <= 4096
        assert!(!default_strip.graph(6).single_strip); // 8192 > 4096
        assert_eq!(default_strip.zero_live_full_main, Some(7));
        assert_eq!(default_strip.zero_live_encoder, Some(1));

        // Zero hetero receive budget fails closed: no single-strip graphs or hetero anchors.
        let disabled = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 0,
                ep_max_local_tokens: 0,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        assert!(!disabled.hetero_enabled());
        assert!(disabled.graphs.iter().all(|g| !g.single_strip));
        assert_eq!(disabled.zero_live_full_main, None);
        assert_eq!(disabled.zero_live_encoder, None);
    }

    #[test]
    fn router_preserves_prefix_affinity_until_skew_threshold_and_releases_on_drop() {
        let router = Arc::new(DpRouter::new(4, 64));
        let prefix = vec![10u32, 20, 30, 40];
        let (r0, g0) = router.route(&prefix);
        let (r1, g1) = router.route(&prefix);
        let (r2, g2) = router.route(&prefix);
        assert_eq!((r0, r1, r2), (r0, r0, r0));
        // Fourth identical request exceeds ROUTER_MAX_SKEW (= 2) -> spills to least-loaded peer.
        let (r3, g3) = router.route(&prefix);
        assert_ne!(r3, r0);
        drop((g0, g1, g2, g3));
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);

        // Group routing reserves all items on one rank and releases each guard independently.
        let (rg, mut guards) = router.route_group(&prefix, 3);
        assert_eq!(router.loads()[rg], 3);
        guards.pop();
        assert_eq!(router.loads()[rg], 2);
        drop(guards);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn router_spill_path_respects_cap_with_headroom_and_balances_past_saturation() {
        let cap = 4usize;
        let router = Arc::new(DpRouter::new(4, cap));
        let prefix = vec![99u32, 88, 77, 66];
        let (preferred, probe) = router.route(&prefix);
        drop(probe);

        // Preload preferred rank up to the cap while peers retain headroom (0, 0, 0).
        // Spill path must stay within `cap` on every rank for both single and group routes.
        let mut held = Vec::new();
        let (r_fill, g_fill) = router.route_group(&prefix, cap);
        assert_eq!(r_fill, preferred);
        held.extend(g_fill);
        let (r_spill_single, g_spill_single) = router.route(&prefix);
        assert_ne!(r_spill_single, preferred);
        assert!(router.loads().iter().all(|&load| load <= cap));
        held.push(g_spill_single);
        // Same-prefix group fits on warm `r_spill_single` (1 + 2 = 3 <= cap); a subsequent
        // 2-item group exceeds both warm ranks' capacity and spills to a third idle peer.
        let (r_spill_group, g_spill_group) = router.route_group(&prefix, 2);
        assert_ne!(r_spill_group, preferred);
        assert!(router.loads().iter().all(|&load| load <= cap));
        held.extend(g_spill_group);
        let (r_spill_third, g_spill_third) = router.route_group(&prefix, 2);
        assert_ne!(r_spill_third, preferred);
        assert_ne!(r_spill_third, r_spill_single);
        assert!(router.loads().iter().all(|&load| load <= cap));
        held.extend(g_spill_third);
        drop(held);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);

        // Saturate all four ranks evenly at [4, 4, 4, 4]. ModelRuntime intentionally allows
        // queuing past fleet_slots up to ingress queue_capacity; verify the spill fallback
        // spreads follow-on multi-item groups and single requests across least-loaded ranks
        // instead of piling repeatedly onto `preferred`.
        let mut sat = Vec::new();
        for _ in 0..4 {
            let (_, g) = router.route_group(&prefix, cap);
            sat.extend(g);
        }
        assert_eq!(router.loads(), vec![cap, cap, cap, cap]);

        let mut overflow_ranks = Vec::new();
        for _ in 0..4 {
            let (r, g) = router.route_group(&prefix, 2);
            overflow_ranks.push(r);
            sat.extend(g);
        }
        overflow_ranks.sort_unstable();
        assert_eq!(overflow_ranks, vec![0, 1, 2, 3]);
        assert_eq!(router.loads(), vec![cap + 2; 4]);

        let (r_next_a, ga) = router.route(&prefix);
        let (r_next_b, gb) = router.route(&prefix);
        assert_ne!(r_next_a, r_next_b);
        sat.push(ga);
        sat.push(gb);
        drop(sat);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn router_tracks_deep_multi_turn_prefix_and_balances_shared_system_prompt_without_skew() {
        let router = Arc::new(DpRouter::new(4, 64));
        let system_prompt: Vec<u32> = (1000u32..1256).collect(); // 256 shared leading tokens

        // 1. After Narrow-mode warmup (`route_replicated`), 64 distinct Turn-0 prompts sharing
        //    the identical 256-token system prompt must balance with ZERO skew ([16, 16, 16, 16])
        //    instead of piling +ROUTER_MAX_SKEW onto one colliding rank.
        let (_, warm_guard) = router.route_replicated(&system_prompt);
        drop(warm_guard);
        let mut turn0_prompts = Vec::new();
        let mut turn0_ranks = Vec::new();
        let mut turn0_guards = Vec::new();
        for conv in 0u32..64 {
            let mut prompt = system_prompt.clone();
            prompt.extend((0u32..128).map(|i| 50_000 + conv * 1000 + i));
            let (rank, guard) = router.route(&prompt);
            turn0_prompts.push(prompt);
            turn0_ranks.push(rank);
            turn0_guards.push(guard);
        }
        assert_eq!(router.loads(), vec![16, 16, 16, 16]);
        drop(turn0_guards);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);

        // 2. Same check at C128 (32 per rank): zero skew across all 4 ranks.
        let mut c128_guards = Vec::new();
        for conv in 100u32..228 {
            let mut prompt = system_prompt.clone();
            prompt.extend((0u32..128).map(|i| 200_000 + conv * 1000 + i));
            let (_, guard) = router.route(&prompt);
            c128_guards.push(guard);
        }
        assert_eq!(router.loads(), vec![32, 32, 32, 32]);
        drop(c128_guards);

        // 3. Multi-turn continuations (Turn 1 extends each Turn-0 prompt beyond its unique
        //    64-token block boundary) must route 100% back to the exact Turn-0 owner rank.
        let mut turn1_hits = 0usize;
        let mut turn1_guards = Vec::new();
        for (conv, (base_prompt, &expected_rank)) in
            turn0_prompts.iter().zip(&turn0_ranks).enumerate()
        {
            let mut turn1 = base_prompt.clone();
            turn1.extend((0u32..128).map(|i| 900_000 + (conv as u32) * 1000 + i));
            let (rank, guard) = router.route(&turn1);
            if rank == expected_rank {
                turn1_hits += 1;
            }
            turn1_guards.push(guard);
        }
        assert_eq!(turn1_hits, 64, "all 64 multi-turn continuations must hit their Turn-0 rank");
        assert_eq!(router.loads(), vec![16, 16, 16, 16]);
        drop(turn1_guards);

        // 4. Cold-start (no replicated warmup) burst of 64 distinct prompts sharing a 256-token
        //    system prompt still converges to exact [16, 16, 16, 16] balance once all ranks warm.
        let cold_router = Arc::new(DpRouter::new(4, 64));
        let mut cold_guards = Vec::new();
        for conv in 0u32..64 {
            let mut prompt = system_prompt.clone();
            prompt.extend((0u32..128).map(|i| 500_000 + conv * 1000 + i));
            let (_, guard) = cold_router.route(&prompt);
            cold_guards.push(guard);
        }
        assert_eq!(cold_router.loads(), vec![16, 16, 16, 16]);
        drop(cold_guards);

        // 5. C512 (128 lanes/rank) shared-system-prompt burst balances [128, 128, 128, 128]
        //    with zero skew and retains 512/512 Turn-1 multi-turn rank affinity.
        let c512_router = Arc::new(DpRouter::new(4, 128));
        let (_, c512_warm) = c512_router.route_group_replicated(&system_prompt, 2);
        drop(c512_warm);
        let mut c512_prompts = Vec::with_capacity(512);
        let mut c512_ranks = Vec::with_capacity(512);
        let mut c512_guards = Vec::with_capacity(512);
        for conv in 0u32..512 {
            let mut prompt = system_prompt.clone();
            prompt.extend((0u32..128).map(|i| 1_500_000 + conv * 1000 + i));
            let (rank, guard) = c512_router.route(&prompt);
            c512_prompts.push(prompt);
            c512_ranks.push(rank);
            c512_guards.push(guard);
        }
        assert_eq!(c512_router.loads(), vec![128, 128, 128, 128]);
        drop(c512_guards);
        let mut c512_turn1_hits = 0usize;
        let mut c512_turn1_guards = Vec::with_capacity(512);
        for (conv, (base_prompt, &expected_rank)) in
            c512_prompts.iter().zip(&c512_ranks).enumerate()
        {
            let mut turn1 = base_prompt.clone();
            turn1.extend((0u32..128).map(|i| 2_500_000 + (conv as u32) * 1000 + i));
            let (rank, guard) = c512_router.route(&turn1);
            if rank == expected_rank {
                c512_turn1_hits += 1;
            }
            c512_turn1_guards.push(guard);
        }
        assert_eq!(c512_turn1_hits, 512);
        assert_eq!(c512_router.loads(), vec![128, 128, 128, 128]);
        drop(c512_turn1_guards);

        // 6. Directory stays strictly bounded under eviction when exceeding configured cap.
        let bounded = Arc::new(DpRouter::with_directory_cap(4, 64, Vec::new(), 4_096));
        for i in 0u32..1_500 {
            let prompt: Vec<u32> = (0u32..256).map(|j| i * 1024 + j).collect();
            let (_, g) = bounded.route(&prompt);
            drop(g);
        }
        assert!(
            bounded.directory_len() <= 4_096,
            "directory_len={} exceeded cap 4096",
            bounded.directory_len(),
        );

        // 7. High-concurrency C256/C512 routing preserves warm prefix affinity across +/-8 lane
        //    jitter inside the same decode bucket, avoids tripping a top-tier B=64 -> B=128 cliff
        //    when peers have headroom in B=64, and retains 512 concurrent 20k-token sessions
        //    without directory eviction.
        let wide_buckets = vec![1, 2, 4, 8, 16, 24, 32, 64, 96, 128];
        let high_router = Arc::new(DpRouter::with_batch_capacities(4, 128, wide_buckets));
        let mut warm_prompts = Vec::with_capacity(200);
        let mut warm_owners = Vec::with_capacity(200);
        let mut held_guards = Vec::new();
        // Warm 200 distinct sessions balanced [50, 50, 50, 50] (fleet_bucket = 64).
        for conv in 0u32..200 {
            let prompt: Vec<u32> = (0u32..128).map(|i| 10_000_000 + conv * 1000 + i).collect();
            let (rank, guard) = high_router.route(&prompt);
            warm_prompts.push(prompt);
            warm_owners.push(rank);
            held_guards.push(guard);
        }
        assert_eq!(high_router.loads(), vec![50, 50, 50, 50]);
        // Pick one rank (say rank 0), release 8 guards on peers so loads become [50, 42, 50, 50]
        // (skew = 8 > old ROUTER_MAX_SKEW=2, still well within B=64 and dynamic skew=10).
        let mut released_r1 = 0usize;
        let mut kept = Vec::new();
        for g in held_guards {
            if g.rank == 1 && released_r1 < 8 {
                released_r1 += 1;
                drop(g);
            } else {
                kept.push(g);
            }
        }
        assert_eq!(high_router.loads()[0], 50);
        assert_eq!(high_router.loads()[1], 42);
        // Continuation of a rank-0 session must STILL hit rank 0 despite +8 skew.
        let r0_idx = warm_owners.iter().position(|&r| r == 0).unwrap();
        let mut r0_turn2 = warm_prompts[r0_idx].clone();
        r0_turn2.extend(0u32..64);
        let (r0_hit, g_r0_hit) = high_router.route(&r0_turn2);
        assert_eq!(r0_hit, 0, "high-load continuation must preserve affinity under +8 skew");
        kept.push(g_r0_hit);

        // Now bring the fleet to C256 near the B=64 ceiling ([64, 60, 62, 62]) where rank 0
        // sits at exactly 64 while rank 1 has headroom in B=64 (60 < 64) and skew (4 <= 15)
        // would otherwise allow affinity. Bucket-cliff protection must spill rank 0's continuation
        // to a peer inside B=64 instead of widening the fleet to B=128.
        drop(kept);
        let mut cliff_guards = Vec::new();
        for conv in 0u32..248 {
            let prompt: Vec<u32> = (0u32..128).map(|i| 20_000_000 + conv * 1000 + i).collect();
            let (_, g) = high_router.route(&prompt);
            cliff_guards.push(g);
        }
        assert_eq!(high_router.loads(), vec![62, 62, 62, 62]);
        // Route two continuations onto rank 0 to put rank 0 at exactly 64 while peers stay at 62.
        for extra in 0u32..2 {
            let mut p = warm_prompts[r0_idx].clone();
            p.push(1000 + extra);
            let (r, g) = high_router.route(&p);
            assert_eq!(r, 0);
            cliff_guards.push(g);
        }
        assert_eq!(high_router.loads(), vec![64, 62, 62, 62]);
        let (cliff_rank, g_cliff) = high_router.route(&r0_turn2);
        assert_ne!(
            cliff_rank, 0,
            "router must avoid crossing B=64 -> B=128 cliff when peers fit in B=64"
        );
        cliff_guards.push(g_cliff);
        drop(cliff_guards);

        // Also guard C64 (`B=16 -> B=24`) on a 128-slot/rank package: loads [16, 14, 14, 14]
        // must spill a rank-0 continuation to a peer inside B=16 instead of triggering B=24.
        // Pick a fresh rank-0 session whose prefix was not re-homed by the B=64 spill above.
        let r0_c64_idx = warm_owners
            .iter()
            .enumerate()
            .find_map(|(i, &r)| (r == 0 && i != r0_idx).then_some(i))
            .unwrap();
        let mut r0_c64_turn2 = warm_prompts[r0_c64_idx].clone();
        r0_c64_turn2.extend(0u32..64);
        let mut c64_guards = Vec::new();
        for conv in 0u32..56 {
            let prompt: Vec<u32> = (0u32..128).map(|i| 30_000_000 + conv * 1000 + i).collect();
            let (_, g) = high_router.route(&prompt);
            c64_guards.push(g);
        }
        assert_eq!(high_router.loads(), vec![14, 14, 14, 14]);
        for extra in 0u32..2 {
            let mut p = warm_prompts[r0_c64_idx].clone();
            p.push(2000 + extra);
            let (r, g) = high_router.route(&p);
            assert_eq!(r, 0);
            c64_guards.push(g);
        }
        assert_eq!(high_router.loads(), vec![16, 14, 14, 14]);
        let (c64_cliff_rank, g_c64_cliff) = high_router.route(&r0_c64_turn2);
        assert_ne!(
            c64_cliff_rank, 0,
            "router must avoid crossing C64 B=16 -> B=24 cliff on 128-slot/rank packages"
        );
        c64_guards.push(g_c64_cliff);
        drop(c64_guards);

        // 512 simultaneous 20k-token sessions must fit well under ROUTER_MAX_DIRECTORY_ENTRIES
        // at full 64-token stride without eviction, and a Turn-0 prompt ending in an odd
        // 64-token block above 1024 past a 4-rank-shared even system preamble (e.g. shared
        // 17,792 = 278*64, unique Turn-0 ending at 17,915 covering 17,856 = 279*64) must pin
        // Turn 1 back to the Turn-0 rank even when a peer has slightly lower load.
        let deep_router = Arc::new(DpRouter::new(4, 128));
        for conv in 0u32..512 {
            let prompt: Vec<u32> = (0u32..20_000).map(|i| conv * 100_000 + i).collect();
            let (_, g) = deep_router.route(&prompt);
            drop(g);
        }
        assert!(
            deep_router.directory_len() < ROUTER_MAX_DIRECTORY_ENTRIES,
            "512 20k-token sessions ({} entries) must fit without eviction (< {})",
            deep_router.directory_len(),
            ROUTER_MAX_DIRECTORY_ENTRIES,
        );

        let odd_router = Arc::new(DpRouter::new(4, 128));
        let shared_preamble: Vec<u32> = (1u32..=17_797).collect();
        // Seed the shared 17,797-token preamble (even block 17,792 = 278 * 64) on all 4 ranks.
        let mut seed_guards = Vec::new();
        for r in 0u32..4 {
            let mut p = shared_preamble.clone();
            p.extend((0u32..32).map(|i| 900_000 + r * 100 + i));
            let (_, g) = odd_router.route(&p);
            seed_guards.push(g);
        }
        drop(seed_guards);
        // Route Turn 0 ending at 17,915 tokens (past odd block 17,856 = 279 * 64, before 17,920).
        let mut turn0_odd = shared_preamble.clone();
        turn0_odd.extend((0u32..118).map(|i| 5_000_000 + i));
        assert_eq!(turn0_odd.len(), 17_915);
        let (owner_rank, g_turn0) = odd_router.route(&turn0_odd);
        // Keep owner_rank slightly busier (+1 load) than peers so a fallback to the 4-rank-shared
        // 17,792 entry would misroute Turn 1 onto a peer instead of owner_rank.
        let mut turn1_odd = turn0_odd.clone();
        turn1_odd.extend((0u32..713).map(|i| 6_000_000 + i));
        assert_eq!(turn1_odd.len(), 18_628);
        let (turn1_rank, g_turn1) = odd_router.route(&turn1_odd);
        assert_eq!(
            turn1_rank, owner_rank,
            "Turn 1 past odd 64-token boundary (17,856) must preserve Turn-0 rank affinity"
        );
        drop((g_turn0, g_turn1));
    }

    #[test]
    fn router_preserves_deep_unique_prefix_across_bucket_cliffs_by_scaled_gain() {
        let wide_buckets = vec![1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 96, 128];
        let router = Arc::new(DpRouter::with_batch_capacities(4, 128, wide_buckets));
        let shared_preamble: Vec<u32> = (1u32..=2_048).collect();

        // Warm the 2,048-token shared preamble across all 4 ranks.
        let (_, warm_guard) = router.route_replicated(&shared_preamble);
        drop(warm_guard);

        // Warm one medium (1,536 unique tok) and one deep (4,608 unique tok) conversation.
        let mut med_conv = shared_preamble.clone();
        med_conv.extend((0u32..1_536).map(|i| 200_000 + i));
        let (med_owner, g_med) = router.route(&med_conv);
        drop(g_med);

        let mut deep_conv = shared_preamble.clone();
        deep_conv.extend((0u32..4_608).map(|i| 300_000 + i));
        let (deep_owner, g_deep) = router.route(&deep_conv);
        drop(g_deep);

        // Case 1: C256 (`B=64 -> B=96`, required gain = 1,024 tokens).
        // Put `med_owner` at exactly 64 while peers sit at 62/63 (`guard_bucket_cliff = true`).
        let mut guards = Vec::new();
        for idx in 0u32..252 {
            let mut p = shared_preamble.clone();
            p.extend((0u32..64).map(|i| 1_000_000 + idx * 100 + i));
            let (_, g) = router.route(&p);
            guards.push(g);
        }
        assert_eq!(router.loads(), vec![63, 63, 63, 63]);
        // Push `med_owner` to 64 and release one slot on a peer so loads have 64 vs 62.
        let mut bump_med = med_conv.clone();
        bump_med.push(99);
        let (r_bump, g_bump) = router.route(&bump_med);
        assert_eq!(r_bump, med_owner);
        guards.push(g_bump);
        assert_eq!(router.loads()[med_owner], 64);

        // A continuation saving 1,536 unique tokens (>= 1,024) must stay on `med_owner`.
        let mut med_next = med_conv.clone();
        med_next.extend(0u32..128);
        let (r_hit, g_hit) = router.route(&med_next);
        assert_eq!(
            r_hit, med_owner,
            "deep continuation (1,536 unique tokens) must bypass B=64 -> B=96 cliff"
        );
        drop(g_hit);

        // Short unique tail (256 tokens < 1,024) on `med_owner` must still spill inside B=64.
        let mut short_conv = shared_preamble.clone();
        short_conv.extend((0u32..256).map(|i| 400_000 + i));
        drop(guards);
        let (short_owner, g_short) = router.route(&short_conv);
        drop(g_short);
        let mut c256_guards = Vec::new();
        for idx in 0u32..252 {
            let mut p = shared_preamble.clone();
            p.extend((0u32..64).map(|i| 2_000_000 + idx * 100 + i));
            let (_, g) = router.route(&p);
            c256_guards.push(g);
        }
        let mut bump_short = short_conv.clone();
        bump_short.push(77);
        let (r_sb, g_sb) = router.route(&bump_short);
        assert_eq!(r_sb, short_owner);
        c256_guards.push(g_sb);
        assert_eq!(router.loads()[short_owner], 64);
        let mut short_next = short_conv.clone();
        short_next.extend(0u32..64);
        let (r_spill, g_spill) = router.route(&short_next);
        assert_ne!(
            r_spill, short_owner,
            "short unique tail (256 tokens < 1,024) must still honor B=64 -> B=96 bucket cliff"
        );
        drop(g_spill);
        drop(c256_guards);

        // Case 2: C128 (`B=32 -> B=64` 2x jump, required gain = 4,096 tokens).
        // `med_conv` (1,536 < 4,096) spills to stay in B=32, while `deep_conv` (4,608 >= 4,096)
        // stays on `deep_owner`.
        let mut c128_guards = Vec::new();
        for idx in 0u32..124 {
            let mut p = shared_preamble.clone();
            p.extend((0u32..64).map(|i| 3_000_000 + idx * 100 + i));
            let (_, g) = router.route(&p);
            c128_guards.push(g);
        }
        assert_eq!(router.loads(), vec![31, 31, 31, 31]);
        // Push both `med_owner` and `deep_owner` to 32 (if distinct; handle same owner too).
        let mut bm = med_conv.clone();
        bm.push(55);
        let (rm, gm) = router.route(&bm);
        assert_eq!(rm, med_owner);
        c128_guards.push(gm);
        if deep_owner != med_owner {
            let mut bd = deep_conv.clone();
            bd.push(55);
            let (rd, gd) = router.route(&bd);
            assert_eq!(rd, deep_owner);
            c128_guards.push(gd);
        }
        assert_eq!(router.loads()[med_owner], 32);
        assert_eq!(router.loads()[deep_owner], 32);

        let mut med_c128 = med_conv.clone();
        med_c128.extend(0u32..64);
        let (r_med_c128, g_med_c128) = router.route(&med_c128);
        assert_ne!(
            r_med_c128, med_owner,
            "1,536-token unique prefix (< 4,096) must not trip 2x B=32 -> B=64 cliff"
        );
        drop(g_med_c128);

        let mut deep_c128 = deep_conv.clone();
        deep_c128.extend(0u32..64);
        let (r_deep_c128, g_deep_c128) = router.route(&deep_c128);
        assert_eq!(
            r_deep_c128, deep_owner,
            "4,608-token unique prefix (>= 4,096) must preserve affinity across B=32 -> B=64 cliff"
        );
        drop(g_deep_c128);
        drop(c128_guards);
    }

    #[test]
    fn router_queues_deep_prefix_at_saturated_top_bucket_within_bounded_slack() {
        let wide_buckets = vec![1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 96, 128];
        let router = Arc::new(DpRouter::with_batch_capacities(4, 128, wide_buckets));
        let shared_preamble: Vec<u32> = (1u32..=2_048).collect();

        // Warm preamble on all 4 ranks.
        let (_, warm_guard) = router.route_replicated(&shared_preamble);
        drop(warm_guard);

        // Warm one deep conversation (1,024 unique tok) and one short conversation (192 unique tok).
        let mut deep_conv = shared_preamble.clone();
        deep_conv.extend((0u32..1_024).map(|i| 500_000 + i));
        let (deep_owner, g0) = router.route(&deep_conv);
        drop(g0);

        let mut short_conv = shared_preamble.clone();
        short_conv.extend((0u32..192).map(|i| 600_000 + i));
        let (short_owner, g1) = router.route(&short_conv);
        drop(g1);

        // Fill all 4 ranks to [128, 128, 128, 128], then free 1 slot on a peer != deep_owner
        // and != short_owner if possible, else one peer != deep_owner.
        let mut fill = Vec::new();
        for idx in 0u32..512 {
            let mut p = shared_preamble.clone();
            p.extend((0u32..64).map(|i| 4_000_000 + idx * 100 + i));
            let (_, g) = router.route(&p);
            fill.push(g);
        }
        assert_eq!(router.loads(), vec![128, 128, 128, 128]);
        let peer = (deep_owner + 1) % 4;
        let peer_pos = fill.iter().position(|g| g.rank == peer).unwrap();
        drop(fill.remove(peer_pos));
        assert_eq!(router.loads()[deep_owner], 128);
        assert_eq!(router.loads()[peer], 127);

        // Deep continuations (>= 512 unique tok) queue onto saturated `deep_owner` up to
        // `max_active + 8` (`136`), then spill to the peer with headroom (`127`).
        let mut queued = Vec::new();
        for step in 0u32..8 {
            let mut cont = deep_conv.clone();
            cont.extend((0u32..64).map(|i| 7_000_000 + step * 100 + i));
            let (r, g) = router.route(&cont);
            assert_eq!(
                r, deep_owner,
                "deep continuation {step} within +8 slack must stay on saturated owner rank"
            );
            queued.push(g);
        }
        assert_eq!(router.loads()[deep_owner], 136);

        let mut overflow = deep_conv.clone();
        overflow.extend(0u32..64);
        let (r_over, g_over) = router.route(&overflow);
        assert_eq!(
            r_over, peer,
            "once owner reaches max_active + queue_slack (136), follow-on must spill to peer"
        );
        drop(g_over);
        drop(queued);

        // Verify short tail (< 512 unique tok) still spills immediately when owner is at 128.
        let peer2 = (short_owner + 1) % 4;
        if router.loads()[peer2] == 128 {
            let p2_pos = fill.iter().position(|g| g.rank == peer2).unwrap();
            drop(fill.remove(p2_pos));
        }
        assert_eq!(router.loads()[short_owner], 128);
        let mut short_cont = short_conv.clone();
        short_cont.extend(0u32..64);
        let (r_short, g_short) = router.route(&short_cont);
        assert_ne!(
            r_short, short_owner,
            "short tail (< 512 unique tokens) must not queue above max_active_per_rank"
        );
        drop(g_short);
        drop(fill);
    }

    #[test]
    fn router_scales_directory_and_balances_c1024_fleet_with_bounded_slack() {
        assert_eq!(default_router_directory_entries(4, 128), 524_288);
        assert_eq!(default_router_directory_entries(4, 256), 1_048_576);
        assert_eq!(default_router_directory_entries(4, 512), 2_097_152);
        assert_eq!(default_router_directory_entries(8, 512), 2_097_152);

        let wide_buckets = vec![1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 96, 128, 256];
        let router = Arc::new(DpRouter::with_batch_capacities(4, 256, wide_buckets));
        assert_eq!(router.state.lock().unwrap().max_directory_entries, 1_048_576);

        let shared_preamble: Vec<u32> = (1u32..=2_048).collect();
        let (_, warm_guard) = router.route_replicated(&shared_preamble);
        drop(warm_guard);

        let mut deep_conv = shared_preamble.clone();
        deep_conv.extend((0u32..1_024).map(|i| 500_000 + i));
        let (deep_owner, g0) = router.route(&deep_conv);
        drop(g0);

        // Fill all 1,024 fleet slots cleanly to [256, 256, 256, 256].
        let mut fill = Vec::with_capacity(1_024);
        for idx in 0u32..1_024 {
            let mut p = shared_preamble.clone();
            p.extend((0u32..64).map(|i| 8_000_000 + idx * 100 + i));
            let (_, g) = router.route(&p);
            fill.push(g);
        }
        assert_eq!(router.loads(), vec![256, 256, 256, 256]);

        // Free 1 slot on a sibling rank and verify deep-prefix slack remains bounded at +8 (264).
        let peer = (deep_owner + 1) % 4;
        let peer_pos = fill.iter().position(|g| g.rank == peer).unwrap();
        drop(fill.remove(peer_pos));
        let mut queued = Vec::new();
        for step in 0u32..8 {
            let mut cont = deep_conv.clone();
            cont.extend((0u32..64).map(|i| 9_000_000 + step * 100 + i));
            let (r, g) = router.route(&cont);
            assert_eq!(r, deep_owner);
            queued.push(g);
        }
        assert_eq!(router.loads()[deep_owner], 264);

        let mut overflow = deep_conv.clone();
        overflow.extend(0u32..64);
        let (r_over, g_over) = router.route(&overflow);
        assert_eq!(r_over, peer);
        drop(g_over);
        drop(queued);
        drop(fill);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn router_balances_fresh_conversation_ownership_on_equal_load_ties() {
        let router = Arc::new(DpRouter::new(4, 128));
        let shared_preamble: Vec<u32> = (1u32..=1_024).collect();

        // Seed the shared preamble across all 4 ranks (as after Narrow warmup or a concurrent burst).
        let (_, warm_guard) = router.route_replicated(&shared_preamble);
        drop(warm_guard);

        // Route 656 fresh conversations sequentially at equal load (loads == [0, 0, 0, 0]).
        // Without fresh-assignment balancing, hash ties skew rank ownership; with `assigned_fresh`,
        // all 4 ranks receive an exact 164-conversation split.
        let mut owned = [0usize; 4];
        for conv in 0u32..656 {
            let mut p = shared_preamble.clone();
            p.extend((0u32..128).map(|i| 9_000_000 + conv * 1_000 + i));
            let (rank, guard) = router.route(&p);
            owned[rank] += 1;
            drop(guard);
        }
        assert_eq!(
            owned,
            [164, 164, 164, 164],
            "fresh conversations at equal load must balance ownership evenly across ranks"
        );
    }

    #[test]
    fn router_prefers_strict_peer_when_shallower_peer_narrows_saved_gain_below_threshold() {
        let wide_buckets = vec![1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 96, 128];
        let router = Arc::new(DpRouter::with_batch_capacities(4, 128, wide_buckets));
        let shared_preamble: Vec<u32> = (1u32..=2_048).collect();

        let (_, warm_guard) = router.route_replicated(&shared_preamble);
        drop(warm_guard);

        // Warm base conversation (4,096 unique tok) on rank A, then force a copy up to 4,096
        // on rank B (by saturating rank A to 128 briefly or routing via `record_rank_prefix`),
        // and extend rank A by only 256 more tokens (4,352 unique tok).
        let mut base = shared_preamble.clone();
        base.extend((0u32..4_096).map(|i| 800_000 + i));
        let (rank_a, g_a) = router.route(&base);
        drop(g_a);
        let rank_b = (rank_a + 1) % 4;
        router.record_rank_prefix(rank_b, &base);

        let mut ext = base.clone();
        ext.extend((0u32..256).map(|i| 900_000 + i));
        router.record_rank_prefix(rank_a, &ext);

        // Put `rank_a` at B=64 cliff while `rank_b` sits at 63.
        let mut fill = Vec::new();
        for idx in 0u32..252 {
            let mut p = shared_preamble.clone();
            p.extend((0u32..64).map(|i| 5_000_000 + idx * 100 + i));
            let (_, g) = router.route(&p);
            fill.push(g);
        }
        assert_eq!(router.loads(), vec![63, 63, 63, 63]);
        // Bump rank_a to 64.
        let mut bump = ext.clone();
        bump.push(11);
        let (rb, gb) = router.route(&bump);
        assert_eq!(rb, rank_a);
        fill.push(gb);
        assert_eq!(router.loads()[rank_a], 64);
        assert_eq!(router.loads()[rank_b], 63);

        // Continuation of `ext`: `rank_a` is only 256 tokens deeper than strictly eligible
        // `rank_b` (< 1,024 cliff threshold), so router must choose `rank_b` inside B=64.
        let mut next = ext.clone();
        next.extend(0u32..32);
        let (chosen, g_next) = router.route(&next);
        assert_eq!(
            chosen, rank_b,
            "strictly eligible peer within 256 tokens of cliff-blocked owner must avoid B=64 -> B=96 cliff"
        );
        drop(g_next);
        drop(fill);
    }

    #[test]
    fn router_preserves_deep_warm_prefix_across_transient_skew_without_duplicating_kv() {
        let wide_buckets = vec![1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 96, 128, 256];
        let router = Arc::new(DpRouter::with_batch_capacities(4, 256, wide_buckets));
        let shared_preamble: Vec<u32> = (1u32..=17_792).collect();

        // 1. Cold-ramp fan-out guard: starting from `[0, 0, 0, 0]`, 16 concurrent Turn-0 arrivals
        //    sharing a 17,792-token system prompt must spread across ALL 4 ranks (never letting
        //    deep-prefix skew relaxation monopolize rank 0 during boot/ramp).
        let mut boot_guards = Vec::new();
        for i in 0u32..16 {
            let mut p = shared_preamble.clone();
            p.extend((0u32..128).map(|j| 1_000_000 + i * 500 + j));
            let (_, g) = router.route(&p);
            boot_guards.push(g);
        }
        assert!(
            router.loads().iter().all(|&l| l >= 3),
            "cold shared-head ramp must warm all ranks evenly, got {:?}",
            router.loads()
        );
        drop(boot_guards);

        // 2. Warm one deep session (8,192 unique tokens past shared preamble) and one shallow
        //    session (256 unique tokens < ROUTER_DEEP_PREFIX_MIN_GAIN_TOKENS = 512).
        let mut deep_conv = shared_preamble.clone();
        deep_conv.extend((0u32..8_192).map(|i| 10_000_000 + i));
        let (deep_owner, g_d) = router.route(&deep_conv);
        drop(g_d);

        let mut shallow_conv = shared_preamble.clone();
        shallow_conv.extend((0u32..256).map(|i| 20_000_000 + i));
        let (shallow_owner, g_s) = router.route(&shallow_conv);
        drop(g_s);

        // Create transient prime-pass / churn skew where `deep_owner` has 60 active lanes while
        // peers sit at 40 (`min_load = 40`, `max_affinity_load = 40 + 10 = 50`,
        // `max_deep_affinity_load = 50 + 10 = 60`, `excess_skew = 10 => skew_gain = 5,120`).
        let mut fill = Vec::new();
        for i in 0u32..60 {
            let mut p = shared_preamble.clone();
            p.extend((0u32..64).map(|j| 30_000_000 + i * 100 + j));
            let (_, g) = router.reserve_among(&[deep_owner], &p);
            fill.push(g);
        }
        for r in 0..4 {
            if r == deep_owner {
                continue;
            }
            for i in 0u32..40 {
                let mut p = shared_preamble.clone();
                p.extend((0u32..64).map(|j| 40_000_000 + (r as u32) * 10_000 + i * 100 + j));
                let (_, g) = router.reserve_among(&[r], &p);
                fill.push(g);
            }
        }
        assert_eq!(router.loads()[deep_owner], 60);

        // Deep warm session (8,192 unique tokens >= 5,120) must stay on `deep_owner` inside B=64
        // instead of duplicating 26k tokens of KV onto a cold peer.
        let mut deep_next = deep_conv.clone();
        deep_next.extend(0u32..128);
        let (r_deep, g_deep) = router.route(&deep_next);
        assert_eq!(
            r_deep, deep_owner,
            "deep warm session must survive transient load skew without duplicating KV"
        );
        drop(g_deep);

        // Extreme skew past `max_deep_affinity_load` (61 > 60) must still spill to protect balance.
        let (_, extra_g) = router.reserve_among(&[deep_owner], &shared_preamble);
        assert_eq!(router.loads()[deep_owner], 61);
        let (r_extreme, g_extreme) = router.route(&deep_next);
        assert_ne!(
            r_extreme, deep_owner,
            "skew beyond max_deep_affinity_load must still spill to prevent rank runaway"
        );
        drop(g_extreme);
        drop(extra_g);
        drop(fill);

        // 3. Shallow unique tail (256 tokens < 512) must still spill when its owner exceeds
        //    `max_affinity_load` (60 vs 40).
        let mut fill_shallow = Vec::new();
        for i in 0u32..60 {
            let mut p = shared_preamble.clone();
            p.extend((0u32..64).map(|j| 50_000_000 + i * 100 + j));
            let (_, g) = router.reserve_among(&[shallow_owner], &p);
            fill_shallow.push(g);
        }
        for r in 0..4 {
            if r == shallow_owner {
                continue;
            }
            for i in 0u32..40 {
                let mut p = shared_preamble.clone();
                p.extend((0u32..64).map(|j| 60_000_000 + (r as u32) * 10_000 + i * 100 + j));
                let (_, g) = router.reserve_among(&[r], &p);
                fill_shallow.push(g);
            }
        }
        let mut shallow_next = shallow_conv.clone();
        shallow_next.extend(0u32..64);
        let (r_shallow, g_shallow) = router.route(&shallow_next);
        assert_ne!(
            r_shallow, shallow_owner,
            "shallow prefix (< 512 unique tokens) must still respect affinity_max_skew"
        );
        drop(g_shallow);
        drop(fill_shallow);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn router_spreads_heavy_cold_arrivals_by_inflight_uncached_prefill_backlog() {
        let wide_buckets = vec![1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 96, 128];
        let router = Arc::new(DpRouter::with_batch_capacities(4, 128, wide_buckets));

        // 1. Heterogeneous cold ramp (`loads = [0,0,0,0] -> [2,2,2,2]`): four 32k prompts and
        //    four 2k prompts must balance total uncached tokens evenly across all 4 ranks
        //    (one 32k + one 2k per rank) instead of piling multiple 32k prompts onto one rank.
        let mut ramp_guards = Vec::new();
        let mut ramp_lens = vec![32_768usize, 2_048, 2_048, 2_048, 32_768, 32_768, 32_768, 2_048];
        for (idx, len) in ramp_lens.drain(..).enumerate() {
            let prompt: Vec<u32> = (0..len as u32)
                .map(|j| 100_000 + (idx as u32) * 50_000 + j)
                .collect();
            let (_, g) = router.route(&prompt);
            ramp_guards.push(g);
        }
        assert_eq!(router.loads(), vec![2, 2, 2, 2]);
        let tok_per_rank = router.inflight_uncached_tokens();
        assert_eq!(
            tok_per_rank,
            vec![34_816, 34_816, 34_816, 34_816],
            "heterogeneous cold ramp must pair heavy and light prompts evenly across ranks"
        );
        drop(ramp_guards);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        assert_eq!(router.inflight_uncached_tokens(), vec![0, 0, 0, 0]);

        // 2. Steady-state 15% churn inside `B=64`: fill ranks with warm (0-uncached) load to
        //    `[58, 62, 62, 62]`.
        //    - First 20k cold arrival: rank 0 is 4 lanes below peers (`> cold_load_slack = 3`),
        //      so it lands on rank 0 (`[59, 62, 62, 62]`, uncached `[20_480, 0, 0, 0]`).
        //    - Second 20k cold arrival: peers are now within `cold_load_slack = 3` (`62 <= 59+3`)
        //      and stay inside `B=64` (`63 <= 64`), so the router spreads the second 20k prompt
        //      onto a 0-cold peer instead of stacking 40k of cold prefill on rank 0.
        let mut steady_guards = Vec::new();
        let warm_seed: Vec<u32> = (1u32..=128).collect();
        router.record_replicated_prefix(&warm_seed);
        for (rank, target) in [58usize, 62, 62, 62].into_iter().enumerate() {
            for _ in 0..target {
                let (_, g) = router.reserve_among(&[rank], &warm_seed);
                steady_guards.push(g);
            }
        }
        let cold0: Vec<u32> = (0u32..20_480).map(|j| 5_000_000 + j).collect();
        let (r0, g0) = router.route(&cold0);
        assert_eq!(r0, 0, "rank 0 starts 4 lanes below peers (> cold_load_slack)");
        steady_guards.push(g0);
        assert_eq!(router.loads(), vec![59, 62, 62, 62]);
        assert_eq!(router.inflight_uncached_tokens(), vec![20_480, 0, 0, 0]);

        let cold1: Vec<u32> = (0u32..20_480).map(|j| 8_000_000 + j).collect();
        let (r1, g1) = router.route(&cold1);
        assert_ne!(
            r1, 0,
            "second heavy cold arrival must avoid rank 0's 20k prefill backlog within B=64 slack"
        );
        steady_guards.push(g1);
        assert_eq!(router.inflight_uncached_tokens()[0], 20_480);
        assert_eq!(router.inflight_uncached_tokens()[r1], 20_480);

        // 3. Bucket-cliff guard: if peers are at `B=64` (64 lanes) while rank 0 is at 62 with
        //    a cold prompt, adding a lane to peers would cross into `B=128` (`65 > 64`), so the
        //    bucket-cliff guard keeps the arrival on rank 0 instead of pushing the fleet cliff.
        drop(steady_guards);
        let mut cliff_guards = Vec::new();
        for (rank, target) in [61usize, 64, 64, 64].into_iter().enumerate() {
            for _ in 0..target {
                let (_, g) = router.reserve_among(&[rank], &warm_seed);
                cliff_guards.push(g);
            }
        }
        let cold_cliff0: Vec<u32> = (0u32..20_480).map(|j| 9_000_000 + j).collect();
        let (rc0, gc0) = router.route(&cold_cliff0);
        assert_eq!(rc0, 0);
        cliff_guards.push(gc0);
        let cold_cliff1: Vec<u32> = (0u32..20_480).map(|j| 9_100_000 + j).collect();
        let (rc1, gc1) = router.route(&cold_cliff1);
        assert_eq!(
            rc1, 0,
            "cold prefill slack must never push a peer across the B=64 -> B=128 bucket cliff"
        );
        cliff_guards.push(gc1);
        drop(cliff_guards);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        assert_eq!(router.inflight_uncached_tokens(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn router_slru_directory_protects_warm_multiturn_sessions_under_heavy_cold_churn() {
        // Tight cap (16,384 entries). Warm 32 multi-turn sessions (20,480 tokens = 320 entries
        // each => 10,240 entries total, fitting inside 75% protected cap = 12,288) and advance
        // each through Turn 1 so their blocks promote into `DIR_TIER_PROTECTED`.
        let cap = 16_384usize;
        let router = Arc::new(DpRouter::with_directory_cap(4, 128, Vec::new(), cap));
        let mut warm_prompts = Vec::with_capacity(32);
        let mut warm_owners = Vec::with_capacity(32);
        for s in 0u32..32 {
            let turn0: Vec<u32> = (0u32..20_480)
                .map(|j| 100_000_000 + s * 100_000 + j)
                .collect();
            let (owner, g0) = router.route(&turn0);
            drop(g0);
            let mut turn1 = turn0.clone();
            turn1.extend((0u32..128).map(|j| 200_000_000 + s * 1000 + j));
            let (owner1, g1) = router.route(&turn1);
            assert_eq!(owner1, owner);
            drop(g1);
            warm_prompts.push(turn1);
            warm_owners.push(owner);
        }

        // Flood with 200 one-hit 20k-token cold-churn sessions (~64,000 new entries = 3.9x cap).
        // Under pure LRU, 0/32 warm sessions survive; under 2-tier SLRU, 32/32 must survive.
        for c in 0u32..200 {
            let cold: Vec<u32> = (0u32..20_480)
                .map(|j| 500_000_000 + c * 100_000 + j)
                .collect();
            let (_, g) = router.route(&cold);
            drop(g);
        }
        assert!(router.directory_len() <= cap);
        let (prob, prot) = router.directory_tier_lens();
        assert_eq!(prob + prot, router.directory_len());
        assert!(prot <= (cap * 3) / 4);

        // Now hold 1 extra lane on every non-owner rank (or equal load with shifted tie-break)
        // and verify all 32 warm Turn-2 continuations still resolve back to their exact owner.
        let mut hits = 0usize;
        for (s, (base, &expected_owner)) in warm_prompts.iter().zip(&warm_owners).enumerate() {
            // Put expected_owner at +1 load vs peers so a directory miss would route to a peer!
            let dummy: Vec<u32> = vec![999_000_000 + s as u32];
            let (_, bias) = router.reserve_among(&[expected_owner], &dummy);
            let mut turn2 = base.clone();
            turn2.extend((0u32..128).map(|j| 300_000_000 + (s as u32) * 1000 + j));
            let (rank, g2) = router.route(&turn2);
            if rank == expected_owner {
                hits += 1;
            }
            drop(g2);
            drop(bias);
        }
        assert_eq!(
            hits, 32,
            "all 32 warm multi-turn sessions must keep affinity across 3.9x-capacity cold churn"
        );
    }

    #[test]
    fn router_steers_fresh_cold_arrivals_away_from_kv_tight_and_heavy_kv_ranks() {
        let router = Arc::new(DpRouter::with_batch_capacities(
            4,
            128,
            vec![16, 32, 64, 128],
        ));
        let mut held = Vec::new();
        let seed: Vec<u32> = vec![1, 2, 3, 4];
        router.record_replicated_prefix(&seed);
        // Put rank 0 slightly lighter in active count (36) than ranks 1..3 (38), so
        // without KV telemetry a fresh request would land on rank 0.
        for r in 0..4usize {
            let count = if r == 0 { 36 } else { 38 };
            for _ in 0..count {
                let (_, g) = router.reserve_among(&[r], &seed);
                held.push(g);
            }
        }

        // Report rank 0 at critical KV pressure (5% free), rank 1 high (15% free),
        // rank 2 moderate (25% free), rank 3 healthy (60% free).
        router.update_rank_kv_state(0, 5_000, 100_000, 3_000_000);
        router.update_rank_kv_state(1, 15_000, 100_000, 2_000_000);
        router.update_rank_kv_state(2, 25_000, 100_000, 1_500_000);
        router.update_rank_kv_state(3, 60_000, 100_000, 500_000);

        // Fresh cold arrival must bypass KV-tight rank 0 (despite lower load 36 < 38)
        // and land on healthy rank 3 within same-bucket slack (38 <= 36 + 2, B=64).
        let fresh_a: Vec<u32> = (0u32..4096).map(|j| 610_000_000 + j).collect();
        let (chosen_a, guard_a) = router.route(&fresh_a);
        assert_eq!(
            chosen_a, 3,
            "fresh cold arrival should steer to healthy KV rank 3 instead of KV-tight rank 0"
        );
        drop(guard_a);

        // Dual-dimension KV-length tie-break: when all 4 ranks have identical load (40)
        // and identical moderate KV pressure tier (25% free, pressure == 1), steer to the
        // rank carrying the fewest active KV tokens (rank 2), even at a 32k-token spread
        // (`ROUTER_KV_LEN_QUANTUM_TOKENS = 16_384`).
        for _ in 0..4 {
            let (_, g) = router.reserve_among(&[0], &seed);
            held.push(g);
        }
        for r in 1..4usize {
            for _ in 0..2 {
                let (_, g) = router.reserve_among(&[r], &seed);
                held.push(g);
            }
        }
        assert_eq!(router.loads(), vec![40, 40, 40, 40]);
        router.update_rank_kv_state(0, 25_000, 100_000, 64_000);
        router.update_rank_kv_state(1, 25_000, 100_000, 48_000);
        router.update_rank_kv_state(2, 25_000, 100_000, 16_000);
        router.update_rank_kv_state(3, 25_000, 100_000, 32_000);

        let fresh_b: Vec<u32> = (0u32..4096).map(|j| 620_000_000 + j).collect();
        let (chosen_b, guard_b) = router.route(&fresh_b);
        assert_eq!(
            chosen_b, 2,
            "on equal load and KV pressure tier, fresh arrival should steer to lowest active KV length"
        );
        drop(guard_b);

        // Bucket-cliff guard still holds under KV skew: put rank 3 at B=64 edge (64) and
        // rank 0..2 at 60 (critical KV). Rank 3 would spill B=64 -> B=128, so fresh cold
        // arrival must NOT break the fleet decode bucket cliff onto rank 3.
        held.clear();
        for r in 0..4usize {
            let count = if r == 3 { 64 } else { 60 };
            for _ in 0..count {
                let (_, g) = router.reserve_among(&[r], &seed);
                held.push(g);
            }
        }
        router.update_rank_kv_state(0, 5_000, 100_000, 3_000_000);
        router.update_rank_kv_state(1, 5_000, 100_000, 3_000_000);
        router.update_rank_kv_state(2, 5_000, 100_000, 3_000_000);
        router.update_rank_kv_state(3, 80_000, 100_000, 200_000);
        let fresh_c: Vec<u32> = (0u32..4096).map(|j| 630_000_000 + j).collect();
        let (chosen_c, guard_c) = router.route(&fresh_c);
        assert_ne!(
            chosen_c, 3,
            "KV-pressure steering must not cross a decode bucket cliff onto rank 3 (64 -> 65)"
        );
        drop(guard_c);

        // Critical-KV deep-skew guard: warm owner rank 0 at skewed load (58 vs 40) with
        // critical KV (<10% free) while rank 1..3 are healthy (>=50% free) must NOT relax
        // skew past `max_affinity_load` (50).
        held.clear();
        let deep_prompt: Vec<u32> = (0u32..8192).map(|j| 640_000_000 + j).collect();
        router.record_rank_prefix(0, &deep_prompt);
        for r in 0..4usize {
            let count = if r == 0 { 58 } else { 40 };
            for _ in 0..count {
                let (_, g) = router.reserve_among(&[r], &seed);
                held.push(g);
            }
        }
        router.update_rank_kv_state(0, 4_000, 100_000, 3_500_000);
        router.update_rank_kv_state(1, 60_000, 100_000, 500_000);
        router.update_rank_kv_state(2, 60_000, 100_000, 500_000);
        router.update_rank_kv_state(3, 60_000, 100_000, 500_000);
        let (chosen_d, guard_d) = router.route(&deep_prompt);
        assert_ne!(
            chosen_d, 0,
            "deep-prefix skew relaxation must not overload a rank under critical KV pressure (<10% free)"
        );
        drop(guard_d);
        drop(held);
    }

    #[test]
    fn router_kv_len_quantum_suppresses_sub_quantum_jitter_and_balances_long_context() {
        let router = Arc::new(DpRouter::with_batch_capacities(
            4,
            128,
            vec![16, 32, 64, 128],
        ));
        let seed: Vec<u32> = vec![1, 2, 3, 4];
        router.record_replicated_prefix(&seed);
        let mut held = Vec::new();
        for r in 0..4usize {
            for _ in 0..32 {
                let (_, g) = router.reserve_among(&[r], &seed);
                held.push(g);
            }
        }
        assert_eq!(router.loads(), vec![32, 32, 32, 32]);

        // 1. Sub-quantum jitter suppression (< ROUTER_KV_LEN_QUANTUM_TOKENS = 16_384):
        //    all four ranks sit in moderate pressure (25% free, pressure == 1) and inside
        //    the same KV-length bucket (`16_384..32_768`, bucket == 1) despite a 12,000-token
        //    spread across ranks. Four fresh arrivals must fan out evenly across all 4 ranks
        //    (1 each via `assigned_fresh`) instead of piling onto the single slightly smaller
        //    rank on small turn-length jitter.
        router.update_rank_kv_state(0, 25_000, 100_000, 29_000);
        router.update_rank_kv_state(1, 25_000, 100_000, 25_000);
        router.update_rank_kv_state(2, 25_000, 100_000, 21_000);
        router.update_rank_kv_state(3, 25_000, 100_000, 17_000);
        let mut sub_quantum_counts = [0usize; 4];
        for i in 0..4usize {
            let prompt: Vec<u32> = (0u32..512)
                .map(|j| 650_000_000 + (i as u32) * 10_000 + j)
                .collect();
            let (r, g) = router.route(&prompt);
            sub_quantum_counts[r] += 1;
            drop(g);
        }
        assert_eq!(
            sub_quantum_counts, [1, 1, 1, 1],
            "sub-quantum KV spread within one 16,384-token bucket must preserve even fresh distribution"
        );

        // 2. Cross-quantum long-context balancing (>= 16,384 tokens, < 65,536 tokens):
        //    ranks 0..2 each carry one 24k-32k long-context session (buckets 1-2) while rank 3
        //    sits in bucket 0 (`8_000` tokens). Even though the spread (24k tokens) would still
        //    collapse into bucket 0 under a 65,536-token quantum, the 16,384-token quantum
        //    immediately steers the next fresh arrival onto rank 3.
        router.update_rank_kv_state(0, 25_000, 100_000, 32_768);
        router.update_rank_kv_state(1, 25_000, 100_000, 24_576);
        router.update_rank_kv_state(2, 25_000, 100_000, 20_480);
        router.update_rank_kv_state(3, 25_000, 100_000, 8_000);
        let long_probe: Vec<u32> = (0u32..512).map(|j| 660_000_000 + j).collect();
        let (chosen, guard) = router.route(&long_probe);
        assert_eq!(
            chosen, 3,
            "16,384-token quantum must steer fresh arrivals to rank 3 on a 24k-token spread"
        );
        drop(guard);
        drop(held);
    }

    #[test]
    fn router_kv_len_quantum_sensitivity_sweep_balances_spread_without_jitter() {
        // Reproducible in-tree 4-rank sensitivity sweep across real `DpRouter::route`
        // comparing `quantum = 1`, `4_096`, `ROUTER_KV_LEN_QUANTUM_TOKENS (16_384)`,
        // and `65_536`:
        // 1. Mixed cold-arrival spread (200 arrivals: 25% long-context 20k..49k tokens,
        //    75% short 2k..6k tokens, balanced per-rank baseline load under moderate KV
        //    pressure `25% free`): measures peak max-min occupied KV token spread.
        // 2. Sub-quantum jitter flips (99 steps where ranks oscillate +/- 4k tokens within
        //    one 16,384-token bucket): counts how many steps collapse fresh routing onto
        //    a single slightly smaller rank instead of preserving balanced round-robin.
        let run_sweep = |quantum: u64| -> (u64, usize) {
            let router = Arc::new(DpRouter::with_kv_len_quantum(
                4,
                256,
                vec![16, 32, 64, 128, 256],
                quantum,
            ));
            let seed: Vec<u32> = vec![1, 2, 3, 4];
            router.record_replicated_prefix(&seed);
            let mut held = Vec::new();
            for r in 0..4usize {
                for _ in 0..32 {
                    let (_, g) = router.reserve_among(&[r], &seed);
                    held.push(g);
                }
            }

            // Phase 1: 200 mixed cold arrivals (deterministic xorshift64*).
            let mut rng: u64 = 0x5EED_C0DE_2620_0001;
            let mut next_u64 = || -> u64 {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                rng.wrapping_mul(0x2545_F491_4F6C_DD1D)
            };
            let mut rank_kv = [200_000u64; 4];
            let mut peak_spread = 0u64;
            for step in 0..200usize {
                for r in 0..4usize {
                    // Moderate KV pressure (25% free -> pressure bucket 1) so KV-len
                    // bucketing drives long-context balancing.
                    router.update_rank_kv_state(r, 25_000, 100_000, rank_kv[r]);
                }
                let is_long = (next_u64() % 4) == 0;
                let req_kv = if is_long {
                    20_000 + (next_u64() % 29_001)
                } else {
                    2_000 + (next_u64() % 4_001)
                };
                let prompt: Vec<u32> = (0u32..512)
                    .map(|j| 800_000_000 + (step as u32) * 1_000 + j)
                    .collect();
                let (chosen, guard) = router.route(&prompt);
                drop(guard);
                rank_kv[chosen] = rank_kv[chosen].saturating_add(req_kv);
                let spread = *rank_kv.iter().max().unwrap() - *rank_kv.iter().min().unwrap();
                peak_spread = peak_spread.max(spread);
            }

            // Phase 2: 99 sub-quantum jitter probes on a fresh balanced router within
            // `[17_000, 29_000]` (all inside bucket 1 of `ROUTER_KV_LEN_QUANTUM_TOKENS = 16_384`).
            // A step counts as a jitter flip if 4 consecutive fresh arrivals fail to fan out
            // `[1, 1, 1, 1]`.
            drop(held);
            let jitter_router = Arc::new(DpRouter::with_kv_len_quantum(
                4,
                256,
                vec![16, 32, 64, 128, 256],
                quantum,
            ));
            jitter_router.record_replicated_prefix(&seed);
            let mut jitter_held = Vec::new();
            for r in 0..4usize {
                for _ in 0..32 {
                    let (_, g) = jitter_router.reserve_among(&[r], &seed);
                    jitter_held.push(g);
                }
            }
            let mut jitter_flips = 0usize;
            for step in 0..99usize {
                let jitter = ((step * 397) % 4_096) as u64;
                jitter_router.update_rank_kv_state(0, 25_000, 100_000, 29_000 - jitter);
                jitter_router.update_rank_kv_state(1, 25_000, 100_000, 25_000 + (jitter / 2));
                jitter_router.update_rank_kv_state(2, 25_000, 100_000, 21_000 + (jitter / 3));
                jitter_router.update_rank_kv_state(3, 25_000, 100_000, 17_000 + (jitter / 4));
                let mut counts = [0usize; 4];
                for k in 0..4usize {
                    let prompt: Vec<u32> = (0u32..512)
                        .map(|j| 850_000_000 + ((step * 4 + k) as u32) * 1_000 + j)
                        .collect();
                    let (r, g) = jitter_router.route(&prompt);
                    counts[r] += 1;
                    drop(g);
                }
                if counts != [1, 1, 1, 1] {
                    jitter_flips += 1;
                }
            }
            drop(jitter_held);
            (peak_spread, jitter_flips)
        };

        let (spread_1, flips_1) = run_sweep(1);
        let (spread_4k, flips_4k) = run_sweep(4_096);
        let (spread_16k, flips_16k) = run_sweep(ROUTER_KV_LEN_QUANTUM_TOKENS);
        let (spread_64k, flips_64k) = run_sweep(65_536);

        assert!(
            flips_1 > 0 && flips_4k > 0,
            "fine quanta (1, 4096) must exhibit sub-quantum jitter flips (got flips_1={flips_1}, flips_4k={flips_4k})"
        );
        assert_eq!(
            flips_16k, 0,
            "ROUTER_KV_LEN_QUANTUM_TOKENS=16384 must suppress all 99 sub-quantum jitter flips"
        );
        assert_eq!(flips_64k, 0);
        assert!(
            spread_16k * 100 <= spread_64k * 65,
            "16,384-token quantum must reduce peak mixed-context KV spread by >=35% vs 65,536 \
             (spread_1={spread_1}, spread_4k={spread_4k}, spread_16k={spread_16k}, spread_64k={spread_64k})"
        );
        assert!(
            spread_16k <= spread_1 + 2 * ROUTER_KV_LEN_QUANTUM_TOKENS,
            "16,384-token quantum peak spread ({spread_16k}) must remain tightly bounded near quantum=1 ({spread_1})"
        );
    }

    #[test]
    fn router_narrow_primer_warms_all_four_ranks_for_c225_wide_burst() {
        // Verifies the 4-rank DP-EP Narrow-primer -> C=225 Wide-burst contract:
        // 1. A single Narrow-mode primer (`route_narrow` + post-publish
        //    `record_replicated_prefix`) warms the 1,280-token shared system head
        //    across ALL 4 DP ranks (unlike 1-rank Wide-only priming where 3/4 ranks
        //    stay cold and ~75% of C=225 burst cases miss the shared head).
        // 2. Repeating 4 concurrent identical Narrow primers preserves all-4-rank
        //    residency without skewing `inflight_uncached_tokens`.
        const SHARED_HEAD_LEN: usize = 1_280;
        const BURST_CASES: usize = 225;

        let shared_head: Vec<u32> = (0..SHARED_HEAD_LEN as u32).map(|t| 10_000 + t).collect();
        let mut primer = shared_head.clone();
        primer.extend((0u32..64).map(|t| 50_000 + t));

        // Build 225 distinct Aider-like cases sharing `shared_head` + unique suffixes
        // of 1,280..=3,840 tokens (total prompt 2,560..=5,120 tokens).
        let cases: Vec<(Vec<u32>, u64)> = (0..BURST_CASES)
            .map(|i| {
                let suffix_len = 1_280 + ((i % 21) * 128);
                let mut tok = shared_head.clone();
                tok.extend((0..suffix_len as u32).map(|t| 1_000_000 + (i as u32) * 10_000 + t));
                (tok, suffix_len as u64)
            })
            .collect();
        let total_unique_suffix_tokens: u64 = cases.iter().map(|(_, s)| *s).sum();

        // Arm A: Narrow-mode single primer (`p2`) + 4-primer (`p3`) -> C=225 Wide burst.
        for primer_count in [1usize, 4usize] {
            let router = Arc::new(DpRouter::with_batch_capacities(
                4,
                256,
                vec![16, 32, 64, 128, 256],
            ));
            let mut primer_guards = Vec::with_capacity(primer_count);
            for _ in 0..primer_count {
                let (_, g) = router.route_narrow(&primer);
                primer_guards.push(g);
            }
            assert_eq!(
                router.inflight_uncached_tokens(),
                vec![0, 0, 0, 0],
                "Narrow lockstep primers must not skew single-rank uncached backlog"
            );
            // Narrow checkpoint publication completes across all 4 ranks.
            router.record_replicated_prefix(&primer);
            drop(primer_guards);
            assert_eq!(router.loads(), vec![0, 0, 0, 0]);

            // Wide C=225 burst fans out evenly across all 4 DP ranks with 0 uncached
            // shared-head tokens (225/225 cases hit `shared_head` on their chosen rank).
            let mut burst_guards = Vec::with_capacity(BURST_CASES);
            for (prompt, _) in &cases {
                let (_, g) = router.route(prompt);
                burst_guards.push(g);
            }
            let loads = router.loads();
            assert_eq!(loads.iter().sum::<usize>(), BURST_CASES);
            let min_load = *loads.iter().min().unwrap();
            let max_load = *loads.iter().max().unwrap();
            assert!(
                max_load - min_load <= ROUTER_COLD_PREFILL_MAX_LOAD_SLACK && min_load >= 54,
                "C=225 Wide burst after {primer_count} Narrow primer(s) must balance tightly across all 4 ranks (within cold-prefill slack), got {loads:?}"
            );
            let uncached_per_rank = router.inflight_uncached_tokens();
            let uncached_min = *uncached_per_rank.iter().min().unwrap();
            let uncached_max = *uncached_per_rank.iter().max().unwrap();
            assert!(
                uncached_max - uncached_min <= 4_096,
                "C=225 Wide burst uncached prefill tokens must balance tightly across all 4 ranks, got {uncached_per_rank:?}"
            );
            let uncached_sum: u64 = uncached_per_rank.iter().sum();
            assert_eq!(
                uncached_sum, total_unique_suffix_tokens,
                "all 225/225 burst cases must match the 1,280-token Narrow-primed shared head across all 4 ranks"
            );
            drop(burst_guards);
        }

        // Arm B (control): Wide-only single-rank priming (`route` instead of Narrow
        // replicated publish) warms only 1 of 4 DP ranks, leaving ~3/4 of C=225 burst
        // cases cold on the 1,280-token shared head during fan-out.
        let wide_only_router = Arc::new(DpRouter::with_batch_capacities(
            4,
            256,
            vec![16, 32, 64, 128, 256],
        ));
        let (_, primer_g) = wide_only_router.route(&primer);
        drop(primer_g);
        let mut wide_burst_guards = Vec::with_capacity(BURST_CASES);
        for (prompt, _) in &cases {
            let (_, g) = wide_only_router.route(prompt);
            wide_burst_guards.push(g);
        }
        let wide_uncached_sum: u64 = wide_only_router.inflight_uncached_tokens().iter().sum();
        assert!(
            wide_uncached_sum >= total_unique_suffix_tokens + (3 * SHARED_HEAD_LEN as u64),
            "1-rank Wide-only primer control must incur shared-head cold misses on the 3 cold ranks"
        );
        drop(wide_burst_guards);
    }

    #[test]
    fn router_tracks_uncached_backlog_on_narrow_and_reserve_among_without_replicated_skew() {
        let router = Arc::new(DpRouter::with_batch_capacities(
            4,
            128,
            vec![16, 32, 64, 128],
        ));
        let prompt: Vec<u32> = (0u32..8192).map(|j| 700_000_000 + j).collect();

        // 1. `route_replicated` must not skew a single rank's uncached backlog since all
        //    ranks execute the replicated prefill identically.
        let (rep_rank, rep_guard) = router.route_replicated(&prompt);
        assert_eq!(
            router.inflight_uncached_tokens(),
            vec![0, 0, 0, 0],
            "replicated admission on rank {rep_rank} must not skew single-rank uncached backlog"
        );
        drop(rep_guard);

        // 2. `route_narrow` executes identical prefill across every rank (shadow replicas
        //    carry no router load guard), so differential per-rank uncached backlog stays 0.
        let narrow_prompt: Vec<u32> = (0u32..4096).map(|j| 710_000_000 + j).collect();
        let (narrow_rank, narrow_guard) = router.route_narrow(&narrow_prompt);
        assert_eq!(
            router.inflight_uncached_tokens(),
            vec![0, 0, 0, 0],
            "Narrow admission on owner rank {narrow_rank} must not skew per-rank uncached backlog"
        );
        assert_eq!(router.loads()[narrow_rank], 1);
        drop(narrow_guard);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        assert_eq!(router.inflight_uncached_tokens(), vec![0, 0, 0, 0]);

        // 3. `route_group_narrow` likewise keeps differential backlog at 0 across all guards.
        let (grp_rank, grp_guards) = router.route_group_narrow(&narrow_prompt, 3);
        assert_eq!(router.loads()[grp_rank], 3);
        assert_eq!(router.inflight_uncached_tokens(), vec![0, 0, 0, 0]);
        drop(grp_guards);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        assert_eq!(router.inflight_uncached_tokens(), vec![0, 0, 0, 0]);

        // 4. `reserve_among` accounts only for uncached suffix tokens past verified residency.
        let prefix: Vec<u32> = (0u32..2048).map(|j| 720_000_000 + j).collect();
        router.record_rank_prefix(2, &prefix);
        let mut extended = prefix;
        extended.extend((0u32..1024).map(|j| 730_000_000 + j));
        let (res_rank, res_guard) = router.reserve_among(&[2], &extended);
        assert_eq!(res_rank, 2);
        assert_eq!(router.inflight_uncached_tokens(), vec![0, 0, 1024, 0]);
        drop(res_guard);
        assert_eq!(router.inflight_uncached_tokens(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn router_prefix_directory_enforces_cap_on_shrink_and_hit_trim() {
        let router = Arc::new(DpRouter::with_directory_cap(4, 32, vec![16, 32], 12));
        let first_prompt: Vec<u32> = (0u32..128).map(|j| 800_000_000 + j).collect();
        for i in 0..12u32 {
            let p: Vec<u32> = (0u32..128).map(|j| 800_000_000 + i * 1_000 + j).collect();
            router.record_rank_prefix((i as usize) % 4, &p);
        }
        assert_eq!(router.state.lock().unwrap().directory.len(), 12);

        // Shrinking the directory cap immediately trims entries down to the new cap.
        router.set_directory_cap(5);
        assert!(router.state.lock().unwrap().directory.len() <= 5);

        // Even if `max_directory_entries` shrinks without pre-trimming, a hit in
        // `touch_or_insert` trims back down to `max_entries` immediately.
        router.record_rank_prefix(0, &first_prompt);
        router.state.lock().unwrap().max_directory_entries = 3;
        router.record_rank_prefix(0, &first_prompt);
        assert!(router.state.lock().unwrap().directory.len() <= 3);

        // Zero cap clears the directory completely on hit or miss.
        router.set_directory_cap(0);
        assert_eq!(router.state.lock().unwrap().directory.len(), 0);
        router.record_rank_prefix(0, &first_prompt);
        assert_eq!(router.state.lock().unwrap().directory.len(), 0);
    }

    #[test]
    fn wave_election_mixes_same_class_within_hetero_budget_and_falls_back_above_budget() {
        let manifest = dp_ep_manifest();
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();

        // Rank 0 offers terminal_prefill4096 (FullMainOnly, 4096), rank 1 offers width-one
        // speculative4x1 (FullMainOnly, 4) alongside full speculative4x8, rank 2 offers
        // EncoderOnly prefill256 (different class -> ZeroLive FullMainOnly), rank 3 is idle
        // (-> ZeroLive FullMainOnly). Total = 4102 <= 8192.
        // With decode-prioritized election, unstarved prefill yields to ready decode first,
        // then mixes heterogeneously once prefill reaches MAX_PREFILL_WAIT_WAVES.
        let mut proposals = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 4,
                    lanes: 1,
                    work_tokens: 4096,
                    packed: false,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                decode: Some(DecodeProposal {
                    graph_index: 10,
                    lanes: 4,
                }),
                width_one_decode: Some(DecodeProposal {
                    graph_index: 8,
                    lanes: 4,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 1,
                    lanes: 1,
                    work_tokens: 256,
                    packed: false,
                }),
                ..Default::default()
            },
            DpEpRankProposal::default(),
        ];
        assert_eq!(
            decide_dp_ep_wave(&catalog, &proposals, false),
            DpEpWaveDecision::Homogeneous { graph_index: 10 }
        );
        proposals[0].prefill_wait_waves = MAX_PREFILL_WAIT_WAVES;
        assert_eq!(
            decide_dp_ep_wave(&catalog, &proposals, false),
            DpEpWaveDecision::Hetero {
                class: CollectiveClass::FullMainOnly,
                actions: vec![
                    DpEpRankAction::Prefill {
                        graph_index: 4,
                        packed: false,
                    },
                    DpEpRankAction::SpecWidthOne { graph_index: 8 },
                    DpEpRankAction::ZeroLive { graph_index: 7 },
                    DpEpRankAction::ZeroLive { graph_index: 7 },
                ],
            }
        );

        // Multi-strip 8192-token prefill cannot mix heterogeneously -> Homogeneous.
        let multi_strip = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 6,
                    lanes: 1,
                    work_tokens: 8192,
                    packed: false,
                }),
                ..Default::default()
            },
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
        ];
        assert_eq!(
            decide_dp_ep_wave(&catalog, &multi_strip, false),
            DpEpWaveDecision::Homogeneous { graph_index: 6 }
        );

        // Tight hetero budget (2048) forces fallback to Homogeneous for 4096-token prefill.
        let tight = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 2048,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        assert_eq!(
            decide_dp_ep_wave(&tight, &proposals, false),
            DpEpWaveDecision::Homogeneous { graph_index: 4 }
        );

        // Smaller declared strip capacity (2048) forces 4096-token prefill to Homogeneous even
        // when ep_hetero_recv_tokens (8192) would otherwise cover the fleet sum.
        let smaller_strip = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 2048,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        assert_eq!(
            decide_dp_ep_wave(&smaller_strip, &proposals, false),
            DpEpWaveDecision::Homogeneous { graph_index: 4 }
        );

        // Zero hetero budget (`ep_hetero_recv_tokens == 0`) fails closed to Homogeneous
        // even for a 256-token prefill, while omitted `ep_max_local_tokens` with positive
        // `ep_hetero_recv_tokens` resolves to the 4096 default strip cap.
        let disabled_hetero = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 0,
                ep_max_local_tokens: 0,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        let default_strip = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 0,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        let small_prefill = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 2,
                    lanes: 1,
                    work_tokens: 256,
                    packed: false,
                }),
                ..Default::default()
            },
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
        ];
        assert_eq!(
            decide_dp_ep_wave(&disabled_hetero, &small_prefill, false),
            DpEpWaveDecision::Homogeneous { graph_index: 2 }
        );
        let expected_small_hetero = DpEpWaveDecision::Hetero {
            class: CollectiveClass::FullMainOnly,
            actions: vec![
                DpEpRankAction::Prefill {
                    graph_index: 2,
                    packed: false,
                },
                DpEpRankAction::ZeroLive { graph_index: 7 },
                DpEpRankAction::ZeroLive { graph_index: 7 },
                DpEpRankAction::ZeroLive { graph_index: 7 },
            ],
        };
        assert_eq!(
            decide_dp_ep_wave(&default_strip, &small_prefill, false),
            expected_small_hetero
        );
        // Same 256-token prefill mixes heterogeneously when strip capacity 2048 is declared.
        assert_eq!(
            decide_dp_ep_wave(&smaller_strip, &small_prefill, false),
            expected_small_hetero
        );
    }

    #[test]
    fn wave_election_honors_decode_starvation_guard_and_stop() {
        let manifest = dp_ep_manifest();
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        let proposals = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 2,
                    lanes: 1,
                    work_tokens: 256,
                    packed: false,
                }),
                decode: Some(DecodeProposal {
                    graph_index: 10,
                    lanes: 4,
                }),
                decode_wait_waves: MAX_DECODE_WAIT_WAVES,
                ..Default::default()
            },
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
        ];
        assert_eq!(
            decide_dp_ep_wave(&catalog, &proposals, false),
            DpEpWaveDecision::Homogeneous { graph_index: 10 }
        );
        assert_eq!(
            decide_dp_ep_wave(&catalog, &proposals, true),
            DpEpWaveDecision::Stop
        );
    }

    #[test]
    fn coordinator_propagates_abort_across_waiting_ranks() {
        let manifest = dp_ep_manifest();
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        let coord = Arc::new(DpEpCoordinator::new(catalog));
        let stop = Arc::new(AtomicBool::new(false));
        let mut handles = Vec::new();
        for rank in 0..3 {
            let c = coord.clone();
            let s = stop.clone();
            handles.push(std::thread::spawn(move || {
                c.agree_wave(rank, DpEpRankProposal::default(), &s)
            }));
        }
        while !coord.any_waiting_at_wave() {
            std::thread::yield_now();
        }
        coord.abort("injected peer fault".into());
        for handle in handles {
            assert!(handle.join().unwrap().is_err());
        }
        assert!(coord.is_aborted().is_some());
    }

    #[test]
    fn catalog_excludes_scored_prefill_from_zero_live_anchors() {
        let mut manifest = dp_ep_manifest();
        // Insert a 1-token ScoredPrefill ahead of speculative1x1 so it would win the
        // smallest effective_tokens tie-break unless ScoredPrefill is excluded.
        manifest
            .graphs
            .insert(1, graph("scored_prefill1", GraphKind::ScoredPrefill, 1, 1, 0, 0));
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        let anchor = catalog
            .zero_live_for_class(CollectiveClass::FullMainOnly)
            .expect("FullMainOnly still has speculative1x1 anchor");
        assert_ne!(catalog.graph(anchor).kind, GraphKind::ScoredPrefill);
        assert_eq!(catalog.graph(anchor).kind, GraphKind::Speculative);
    }

    #[test]
    fn wave_election_prevents_prefill_and_decode_starvation() {
        let manifest = dp_ep_manifest();
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();

        // Exact reproducer: Rank 0 holds a packed FullMainOnly 256-tok prefill (graph 11) +
        // starved decode (wait=100); Rank 1 holds a multi-strip 8192-tok prefill (graph 6,
        // wait=100) + starved decode (wait=100). Neither Rank 1's prefill nor fleet decode
        // may be bypassed in favor of Rank 0's non-starved packed prefill.
        let both_starved = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 11,
                    lanes: 2,
                    work_tokens: 256,
                    packed: true,
                }),
                decode: Some(DecodeProposal {
                    graph_index: 10,
                    lanes: 4,
                }),
                width_one_decode: Some(DecodeProposal {
                    graph_index: 8,
                    lanes: 4,
                }),
                prefill_wait_waves: 0,
                decode_wait_waves: 100,
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 6,
                    lanes: 1,
                    work_tokens: 8192,
                    packed: false,
                }),
                decode: Some(DecodeProposal {
                    graph_index: 10,
                    lanes: 4,
                }),
                width_one_decode: Some(DecodeProposal {
                    graph_index: 8,
                    lanes: 4,
                }),
                prefill_wait_waves: 100,
                decode_wait_waves: 100,
                ..Default::default()
            },
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
        ];
        assert_eq!(
            decide_dp_ep_wave(&catalog, &both_starved, false),
            DpEpWaveDecision::Homogeneous { graph_index: 10 },
            "decode excess wait (100 - 2) >= prefill excess wait (100 - 3) must elect decode"
        );

        // Once decode ran (decode_wait_waves = 0), Rank 1's starved multi-strip prefill
        // (wait=101) must beat Rank 0's non-starved packed prefill (graph 11).
        let mut prefill_turn = both_starved.clone();
        prefill_turn[0].prefill_wait_waves = 1;
        prefill_turn[0].decode_wait_waves = 0;
        prefill_turn[1].prefill_wait_waves = 101;
        prefill_turn[1].decode_wait_waves = 0;
        assert_eq!(
            decide_dp_ep_wave(&catalog, &prefill_turn, false),
            DpEpWaveDecision::Homogeneous { graph_index: 6 },
            "starved multi-strip prefill must win over non-starved packed prefill"
        );

        // Multi-wave simulation with continuous incompatible prefills on Rank 0 (packed 256,
        // FullMainOnly), Rank 1 (multi-strip 8192, FullMainOnly), and Rank 2 (256, EncoderOnly)
        // plus continuous decode on all three ranks: every rank advances with bounded waits.
        let mut pf_wait = [0usize; 4];
        let mut dec_wait = [0usize; 4];
        let mut pf_runs = [0usize; 4];
        let mut dec_runs = [0usize; 4];
        let mut max_pf_wait = 0usize;
        let mut max_dec_wait = 0usize;
        for _ in 0..60 {
            let props = vec![
                DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: 11,
                        lanes: 2,
                        work_tokens: 256,
                        packed: true,
                    }),
                    decode: Some(DecodeProposal {
                        graph_index: 10,
                        lanes: 4,
                    }),
                    width_one_decode: Some(DecodeProposal {
                        graph_index: 8,
                        lanes: 4,
                    }),
                    prefill_wait_waves: pf_wait[0],
                    decode_wait_waves: dec_wait[0],
                    ..Default::default()
                },
                DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: 6,
                        lanes: 1,
                        work_tokens: 8192,
                        packed: false,
                    }),
                    decode: Some(DecodeProposal {
                        graph_index: 10,
                        lanes: 4,
                    }),
                    width_one_decode: Some(DecodeProposal {
                        graph_index: 8,
                        lanes: 4,
                    }),
                    prefill_wait_waves: pf_wait[1],
                    decode_wait_waves: dec_wait[1],
                    ..Default::default()
                },
                DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: 1,
                        lanes: 1,
                        work_tokens: 256,
                        packed: false,
                    }),
                    decode: Some(DecodeProposal {
                        graph_index: 10,
                        lanes: 4,
                    }),
                    width_one_decode: Some(DecodeProposal {
                        graph_index: 8,
                        lanes: 4,
                    }),
                    prefill_wait_waves: pf_wait[2],
                    decode_wait_waves: dec_wait[2],
                    ..Default::default()
                },
                DpEpRankProposal::default(),
            ];
            let decision = decide_dp_ep_wave(&catalog, &props, false);
            for r in 0..3 {
                let (did_pf, did_full_dec) = match &decision {
                    DpEpWaveDecision::Hetero { actions, .. } => match actions[r] {
                        DpEpRankAction::Prefill { .. } => (true, false),
                        DpEpRankAction::Decode { .. } | DpEpRankAction::SplitVerify { .. } => {
                            (false, true)
                        }
                        // SpecWidthOne is a degraded width=1 fallback when width=8 was proposed
                        // and does not reset decode_wait_waves.
                        DpEpRankAction::SpecWidthOne { .. } => (false, false),
                        DpEpRankAction::ZeroLive { .. } => (false, false),
                    },
                    DpEpWaveDecision::Homogeneous { graph_index } => match *graph_index {
                        10 => (false, true),
                        6 => (r == 1, false),
                        1 => (r == 2, false),
                        11 => (r == 0, false),
                        _ => (false, false),
                    },
                    other => panic!("unexpected wave decision: {other:?}"),
                };
                if did_pf {
                    pf_runs[r] += 1;
                    pf_wait[r] = 0;
                } else {
                    pf_wait[r] += 1;
                    max_pf_wait = max_pf_wait.max(pf_wait[r]);
                }
                if did_full_dec {
                    dec_runs[r] += 1;
                    dec_wait[r] = 0;
                } else {
                    dec_wait[r] += 1;
                    max_dec_wait = max_dec_wait.max(dec_wait[r]);
                }
            }
        }
        assert!(pf_runs[0] >= 9 && pf_runs[1] >= 9 && pf_runs[2] >= 9, "pf_runs={pf_runs:?}");
        assert!(dec_runs[0] >= 30 && dec_runs[1] >= 30 && dec_runs[2] >= 30, "dec_runs={dec_runs:?}");
        assert!(max_pf_wait <= 6, "max_pf_wait={max_pf_wait}");
        assert!(max_dec_wait <= 1, "max_dec_wait={max_dec_wait}");

        // Exact width_one_decode = None case from review reproducer: when Rank 1 lacks
        // width-one decode too, decode still wins when both are starved, and Rank 1's
        // starved multi-strip prefill wins once decode has run (decode_wait_waves = 0).
        let mut no_w1 = both_starved;
        no_w1[0].width_one_decode = None;
        no_w1[1].width_one_decode = None;
        assert_eq!(
            decide_dp_ep_wave(&catalog, &no_w1, false),
            DpEpWaveDecision::Homogeneous { graph_index: 10 }
        );
        no_w1[0].decode_wait_waves = 0;
        no_w1[1].decode_wait_waves = 0;
        assert_eq!(
            decide_dp_ep_wave(&catalog, &no_w1, false),
            DpEpWaveDecision::Homogeneous { graph_index: 6 }
        );
    }

    #[test]
    fn wave_election_sustains_decode_cadence_and_prefers_full_main_over_non_starved_encoder() {
        let manifest = dp_ep_manifest();
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();

        // 1. Continuous FullMainOnly prefill on Rank 0 + width=8 decode on Ranks 1..3:
        //    must sustain 2 full-width decode waves per 1 hetero prefill wave (never
        //    locking into consecutive SpecWidthOne waves).
        let mut pf_wait = 0usize;
        let mut dec_wait = 0usize;
        let mut full_decode_waves = 0usize;
        let mut hetero_prefill_waves = 0usize;
        let mut consecutive_w1 = 0usize;
        let mut max_consecutive_w1 = 0usize;
        for _ in 0..30 {
            let props = vec![
                DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: 2, // terminal_prefill256 (FullMainOnly)
                        lanes: 1,
                        work_tokens: 256,
                        packed: false,
                    }),
                    prefill_wait_waves: pf_wait,
                    ..Default::default()
                },
                DpEpRankProposal {
                    decode: Some(DecodeProposal {
                        graph_index: 10, // speculative4x8
                        lanes: 4,
                    }),
                    width_one_decode: Some(DecodeProposal {
                        graph_index: 8, // speculative4x1
                        lanes: 4,
                    }),
                    decode_wait_waves: dec_wait,
                    ..Default::default()
                },
                DpEpRankProposal::default(),
                DpEpRankProposal::default(),
            ];
            match decide_dp_ep_wave(&catalog, &props, false) {
                DpEpWaveDecision::Homogeneous { graph_index: 10 } => {
                    full_decode_waves += 1;
                    pf_wait += 1;
                    dec_wait = 0;
                    consecutive_w1 = 0;
                }
                DpEpWaveDecision::Hetero {
                    class: CollectiveClass::FullMainOnly,
                    actions,
                } => {
                    assert!(matches!(actions[1], DpEpRankAction::SpecWidthOne { .. }));
                    hetero_prefill_waves += 1;
                    pf_wait = 0;
                    dec_wait += 1;
                    consecutive_w1 += 1;
                    max_consecutive_w1 = max_consecutive_w1.max(consecutive_w1);
                }
                other => panic!("unexpected wave decision: {other:?}"),
            }
        }
        assert_eq!(full_decode_waves, 20);
        assert_eq!(hetero_prefill_waves, 10);
        assert_eq!(max_consecutive_w1, 1);

        // 2. Among equally ready prefill proposals, FullMainOnly (terminal_prefill256, 256 tok)
        //    beats non-starved EncoderOnly (prefill4096, 4096 tok) so peers avoid ZeroLive,
        //    while a strictly more starved EncoderOnly still wins its turn.
        let equal_wait = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 3, // prefill4096 (EncoderOnly)
                    lanes: 1,
                    work_tokens: 4096,
                    packed: false,
                }),
                prefill_wait_waves: MAX_PREFILL_WAIT_WAVES,
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 2, // terminal_prefill256 (FullMainOnly)
                    lanes: 1,
                    work_tokens: 256,
                    packed: false,
                }),
                prefill_wait_waves: MAX_PREFILL_WAIT_WAVES,
                ..Default::default()
            },
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
        ];
        assert!(matches!(
            decide_dp_ep_wave(&catalog, &equal_wait, false),
            DpEpWaveDecision::Hetero {
                class: CollectiveClass::FullMainOnly,
                ..
            }
        ));
        let mut encoder_more_starved = equal_wait;
        encoder_more_starved[0].prefill_wait_waves = MAX_PREFILL_WAIT_WAVES + 1;
        assert!(matches!(
            decide_dp_ep_wave(&catalog, &encoder_more_starved, false),
            DpEpWaveDecision::Hetero {
                class: CollectiveClass::EncoderOnly,
                ..
            }
        ));
    }

    #[test]
    fn dp_ep_coordinator_and_wave_bounded_model_invariants() {
        let mut manifest = dp_ep_manifest();
        manifest.graphs.insert(
            1,
            graph("scored_prefill1", GraphKind::ScoredPrefill, 1, 1, 0, 0),
        );
        for &(hetero_budget, max_local) in &[(0, 0), (8192, 0), (0, 4096), (512, 4096), (8192, 4096)]
        {
            let catalog = DpEpCatalog::from_manifest(
                &manifest,
                ParallelismContract::DpEp {
                    world_size: 3,
                    ep_hetero_recv_tokens: hetero_budget,
                    ep_max_local_tokens: max_local,
                dp_ep_narrow_max_fleet_concurrency: 0,
                },
            )
            .unwrap();
            // Sample domain of representative single-rank proposals across 3 ranks (exhaustive
            // Cartesian product = 6^3 = 216 states per catalog configuration x stop in {false, true}).
            let samples = [
                DpEpRankProposal::default(),
                DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: 2, // prefill256 (EncoderOnly, single-strip at 4096)
                        lanes: 1,
                        work_tokens: 256,
                        packed: false,
                    }),
                    prefill_wait_waves: 0,
                    ..Default::default()
                },
                DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: 7, // terminal_prefill8192 (FullMainOnly, multi-strip)
                        lanes: 1,
                        work_tokens: 8192,
                        packed: false,
                    }),
                    prefill_wait_waves: MAX_PREFILL_WAIT_WAVES + 2,
                    ..Default::default()
                },
                DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: 12, // packed_prefill4x256 (FullMainOnly, single-strip)
                        lanes: 2,
                        work_tokens: 256,
                        packed: true,
                    }),
                    decode: Some(DecodeProposal {
                        graph_index: 11, // speculative4x8
                        lanes: 4,
                    }),
                    width_one_decode: Some(DecodeProposal {
                        graph_index: 9, // speculative4x1
                        lanes: 4,
                    }),
                    decode_wait_waves: MAX_DECODE_WAIT_WAVES,
                    ..Default::default()
                },
                DpEpRankProposal {
                    decode: Some(DecodeProposal {
                        graph_index: 10, // speculative1x8
                        lanes: 1,
                    }),
                    width_one_decode: Some(DecodeProposal {
                        graph_index: 8, // speculative1x1
                        lanes: 1,
                    }),
                    decode_wait_waves: MAX_DECODE_WAIT_WAVES + 4,
                    ..Default::default()
                },
                DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: 3, // terminal_prefill256 (FullMainOnly, single-strip)
                        lanes: 1,
                        work_tokens: 256,
                        packed: false,
                    }),
                    prefill_wait_waves: MAX_PREFILL_WAIT_WAVES,
                    decode: Some(DecodeProposal {
                        graph_index: 11,
                        lanes: 4,
                    }),
                    decode_wait_waves: MAX_DECODE_WAIT_WAVES,
                    ..Default::default()
                },
            ];
            for a in &samples {
                for b in &samples {
                    for c in &samples {
                        let props = [a.clone(), b.clone(), c.clone()];
                        assert_eq!(
                            decide_dp_ep_wave(&catalog, &props, true),
                            DpEpWaveDecision::Stop
                        );
                        let decision = decide_dp_ep_wave(&catalog, &props, false);
                        let any_work = props
                            .iter()
                            .any(|p| p.prefill.is_some() || p.decode.is_some());
                        if !any_work {
                            assert_eq!(decision, DpEpWaveDecision::Idle);
                            continue;
                        }
                        match decision {
                            DpEpWaveDecision::Hetero { class, actions } => {
                                assert!(catalog.hetero_enabled());
                                assert_eq!(actions.len(), 3);
                                assert!(matches!(
                                    class,
                                    CollectiveClass::FullMainOnly | CollectiveClass::EncoderOnly
                                ));
                                let mut total = 0usize;
                                for (r, action) in actions.iter().enumerate() {
                                    let idx = action
                                        .static_graph_index()
                                        .expect("Hetero actions always have a static graph index");
                                    let info = catalog.graph(idx);
                                    assert_eq!(info.collective_class, class);
                                    assert!(info.single_strip);
                                    assert_ne!(info.kind, GraphKind::ScoredPrefill);
                                    total += match action {
                                        DpEpRankAction::Prefill { graph_index, .. } => props[r]
                                            .prefill_for_graph(*graph_index)
                                            .map_or(info.effective_tokens, |pf| {
                                                pf.work_tokens.max(1)
                                            }),
                                        DpEpRankAction::Decode { .. } => props[r]
                                            .decode
                                            .map_or(info.effective_tokens, |d| d.lanes.max(1)),
                                        DpEpRankAction::SpecWidthOne { .. } => props[r]
                                            .width_one_decode
                                            .map_or(info.effective_tokens, |w| w.lanes.max(1)),
                                        DpEpRankAction::ZeroLive { .. } => 0,
                                        DpEpRankAction::SplitVerify { .. } => unreachable!(),
                                    };
                                }
                                assert!(total <= hetero_budget);
                            }
                            DpEpWaveDecision::Homogeneous { graph_index } => {
                                let _ = catalog.graph(graph_index);
                            }
                            other => panic!("unexpected decision with live work: {other:?}"),
                        }
                    }
                }
            }
        }

        // Coordinator invariants: out-of-range rank rejected, duplicate arrival rejected without
        // advancing generation, on_release runs exactly once before any peer exits, abort unwinds
        // every partial arrival count (1..world_size) and stays sticky.
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 3,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        let coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
        let stop = Arc::new(AtomicBool::new(false));
        assert!(coord.startup_barrier(3).is_err());
        assert!(coord.agree_wave(3, DpEpRankProposal::default(), &stop).is_err());

        let release_calls = Arc::new(AtomicUsize::new(0));
        let observed_before_exit = Arc::new(AtomicUsize::new(0));
        std::thread::scope(|scope| {
            for r in 0..3 {
                let c = Arc::clone(&coord);
                let rel = Arc::clone(&release_calls);
                let obs = Arc::clone(&observed_before_exit);
                scope.spawn(move || {
                    c.startup_barrier_with_release(r, || {
                        rel.fetch_add(1, Ordering::AcqRel);
                    })
                    .unwrap();
                    if rel.load(Ordering::Acquire) == 1 {
                        obs.fetch_add(1, Ordering::AcqRel);
                    }
                });
            }
        });
        assert_eq!(release_calls.load(Ordering::Acquire), 1);
        assert_eq!(observed_before_exit.load(Ordering::Acquire), 3);
        assert_eq!(coord.startup_generation(), 1);

        // Duplicate startup barrier arrival from rank 0 while rank 0 is already waiting fails
        // cleanly without releasing the generation.
        let c_dup = Arc::clone(&coord);
        let h0 = std::thread::spawn(move || c_dup.startup_barrier(0));
        loop {
            let arrived = coord.state.lock().unwrap().startup_arrived;
            if arrived == 1 {
                break;
            }
            std::thread::yield_now();
        }
        assert!(coord.startup_barrier(0).is_err());
        assert_eq!(coord.startup_generation(), 1);
        coord.abort("first fault".into());
        coord.abort("second fault".into());
        assert!(h0.join().unwrap().is_err());
        assert!(coord.is_aborted().unwrap().to_string().contains("first fault"));
        assert!(coord.startup_barrier(1).is_err());
        assert!(coord.agree_wave(1, DpEpRankProposal::default(), &stop).is_err());
        assert!(coord.wait_idle(0, &stop, Duration::from_millis(1)).is_err());

        // Duplicate wave proposal rejection and partial-arrival abort cleanup of wave_waiters.
        for partial in 1..3 {
            let c = Arc::new(DpEpCoordinator::new(catalog.clone()));
            let mut hs = Vec::new();
            for r in 0..partial {
                let cc = Arc::clone(&c);
                let ss = Arc::clone(&stop);
                hs.push(std::thread::spawn(move || {
                    cc.agree_wave(r, DpEpRankProposal::default(), &ss)
                }));
            }
            while c.wave_waiters.load(Ordering::Acquire) < partial {
                std::thread::yield_now();
            }
            assert!(c.agree_wave(0, DpEpRankProposal::default(), &stop).is_err());
            c.abort("wave abort".into());
            for h in hs {
                assert!(h.join().unwrap().is_err());
            }
            assert_eq!(c.wave_waiters.load(Ordering::Acquire), 0);
        }
    }

    #[test]
    fn dual_catalog_partitions_narrow_and_wide_graphs_and_keeps_zero_live_anchors_wide() {
        let mut manifest = dp_ep_manifest();
        // Pure DP-EP rejects narrow-* graphs when dp_ep_narrow_max_fleet_concurrency == 0.
        let mut with_narrow = manifest.clone();
        with_narrow.graphs.push(graph("narrow-prefill256", GraphKind::Prefill, 1, 256, 0, 0));
        with_narrow.graphs.push(graph(
            "narrow-terminal_prefill256",
            GraphKind::TerminalPrefill,
            1,
            256,
            0,
            0,
        ));
        with_narrow
            .graphs
            .push(graph("narrow-resume1", GraphKind::Resume, 1, 1, 0, 0));
        with_narrow
            .graphs
            .push(graph("narrow-speculative1x1", GraphKind::Speculative, 1, 1, 1, 0));
        assert!(
            DpEpCatalog::from_manifest(
                &with_narrow,
                ParallelismContract::DpEp {
                    world_size: 4,
                    ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                    dp_ep_narrow_max_fleet_concurrency: 0,
                }
            )
            .is_err()
        );
        // Dual-catalog contract without narrow-* graphs is rejected.
        assert!(
            DpEpCatalog::from_manifest(
                &manifest,
                ParallelismContract::DpEp {
                    world_size: 4,
                    ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                    dp_ep_narrow_max_fleet_concurrency: 4,
                }
            )
            .is_err()
        );

        let catalog = DpEpCatalog::from_manifest(
            &with_narrow,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 4,
            },
        )
        .unwrap();
        assert!(catalog.is_dual_catalog());
        assert_eq!(catalog.wide_indices.len(), manifest.graphs.len());
        assert_eq!(catalog.narrow_indices.len(), 4);
        // Wide zero-live anchors and width-1 lookup remain strictly wide.
        assert_eq!(catalog.zero_live_full_main, Some(7));
        assert_eq!(catalog.zero_live_encoder, Some(1));
        assert!(!catalog.graph(catalog.zero_live_full_main.unwrap()).is_narrow);
        assert!(!catalog.graph(catalog.zero_live_encoder.unwrap()).is_narrow);
        assert_eq!(catalog.smallest_width_one_for(1), Some(7));
        for slice in [
            &catalog.single_full_main_prefill_indices,
            &catalog.single_encoder_prefill_indices,
            &catalog.packed_prefill_indices,
            &catalog.packed_terminal_prefill_indices,
            &catalog.decode_indices,
            &catalog.speculative_indices,
            &catalog.width_one_speculative_indices,
        ] {
            assert!(
                slice.iter().all(|&idx| !catalog.graph(idx).is_narrow),
                "precomputed wide index slice leaked narrow graph: {slice:?}"
            );
        }
        // Narrow lookups find the narrow family and classify narrow-resume as collective FullMainOnly.
        let narrow_resume = catalog.narrow_resume_for(1).unwrap();
        assert_eq!(catalog.graph(narrow_resume).collective_class, CollectiveClass::FullMainOnly);
        let narrow_prefill = catalog
            .narrow_indices
            .iter()
            .copied()
            .find(|&idx| catalog.graph(idx).kind == GraphKind::Prefill)
            .unwrap();
        assert_eq!(
            catalog.graph(narrow_prefill).collective_class,
            CollectiveClass::EncoderOnly
        );
        assert!(catalog.narrow_speculative_width_one_for(1).is_some());
        manifest.graphs.push(graph("narrow-prefill128", GraphKind::Prefill, 1, 128, 0, 0));
        // A narrow prefill without a narrow terminal twin is FullMainOnly even if a wide terminal twin existed.
        manifest
            .graphs
            .push(graph("terminal_prefill128", GraphKind::TerminalPrefill, 1, 128, 0, 0));
        let narrow_unpaired = manifest.graphs.iter().find(|g| g.name == "narrow-prefill128").unwrap();
        assert_eq!(
            manifest.collective_class(narrow_unpaired),
            CollectiveClass::FullMainOnly
        );
    }

    #[test]
    fn coordinator_dual_mode_transitions_and_cross_rank_prefix_consensus() {
        let mut manifest = dp_ep_manifest();
        manifest
            .graphs
            .push(graph("narrow-prefill256", GraphKind::Prefill, 1, 256, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-resume1", GraphKind::Resume, 1, 1, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-speculative1x1", GraphKind::Speculative, 1, 1, 1, 0));
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 4,
            },
        )
        .unwrap();
        let coord = Arc::new(DpEpCoordinator::new(catalog));
        assert_eq!(coord.mode(), ExecutionMode::Narrow);
        let stop = Arc::new(AtomicBool::new(false));

        // 1. Prefix consensus selects the greatest common nonzero resident prefix length across
        //    all ranks, prefers non-capacity errors over CapacityDeferred, and reports CapacityDeferred.
        let run_prefix =
            |entries: [std::result::Result<Vec<u64>, crate::Error>; 4]| -> NarrowPrefixConsensus {
                let mut handles = Vec::new();
                for (rank, entry) in entries.into_iter().enumerate() {
                    let c = coord.clone();
                    handles.push(std::thread::spawn(move || {
                        c.agree_narrow_prefix(rank, entry).unwrap()
                    }));
                }
                let out: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
                let tag = |x: &NarrowPrefixConsensus| match x {
                    NarrowPrefixConsensus::Admit {
                        common_prefix,
                        deepest_prefix,
                        deepest_ranks,
                    } => (
                        0u8,
                        *common_prefix,
                        *deepest_prefix,
                        deepest_ranks.clone(),
                        String::new(),
                    ),
                    NarrowPrefixConsensus::CapacityDeferred => (1, None, 0, Vec::new(), String::new()),
                    NarrowPrefixConsensus::Rejected(e) => (2, None, 0, Vec::new(), e.to_string()),
                };
                assert!(out.windows(2).all(|w| tag(&w[0]) == tag(&w[1])));
                out.into_iter().next().unwrap()
            };
        match run_prefix([
            Ok(vec![512]),
            Ok(vec![512]),
            Ok(vec![512]),
            Ok(vec![512]),
        ]) {
            NarrowPrefixConsensus::Admit {
                common_prefix,
                deepest_prefix,
                deepest_ranks,
            } => {
                assert_eq!(common_prefix, Some(512));
                assert_eq!(deepest_prefix, 512);
                assert_eq!(deepest_ranks, vec![0, 1, 2, 3]);
            }
            other => panic!("expected Admit, got {other:?}"),
        }
        // Greatest common ancestor: 1 rank has a deeper Wide-warmed checkpoint (768) while all
        // 4 ranks share the system-prompt checkpoint (512) -> agree on Some(512) and report rank 0
        // holding deepest_prefix 768.
        match run_prefix([
            Ok(vec![512, 768]),
            Ok(vec![512]),
            Ok(vec![256, 512]),
            Ok(vec![512, 640]),
        ]) {
            NarrowPrefixConsensus::Admit {
                common_prefix,
                deepest_prefix,
                deepest_ranks,
            } => {
                assert_eq!(common_prefix, Some(512));
                assert_eq!(deepest_prefix, 768);
                assert_eq!(deepest_ranks, vec![0]);
            }
            other => panic!("expected Admit, got {other:?}"),
        }
        match run_prefix([Ok(vec![]), Ok(vec![512]), Ok(vec![]), Ok(vec![])]) {
            NarrowPrefixConsensus::Admit {
                common_prefix,
                deepest_prefix,
                deepest_ranks,
            } => {
                assert_eq!(common_prefix, None);
                assert_eq!(deepest_prefix, 512);
                assert_eq!(deepest_ranks, vec![1]);
            }
            other => panic!("expected Admit, got {other:?}"),
        }
        match run_prefix([
            Ok(vec![256]),
            Ok(vec![512]),
            Ok(vec![512]),
            Ok(vec![512]),
        ]) {
            NarrowPrefixConsensus::Admit {
                common_prefix,
                deepest_prefix,
                deepest_ranks,
            } => {
                assert_eq!(common_prefix, None);
                assert_eq!(deepest_prefix, 512);
                assert_eq!(deepest_ranks, vec![1, 2, 3]);
            }
            other => panic!("expected Admit, got {other:?}"),
        }
        assert!(matches!(
            run_prefix([
                Ok(vec![512]),
                Err(crate::Error::admission(crate::AdmissionError::Capacity, "full")),
                Ok(vec![512]),
                Ok(vec![512]),
            ]),
            NarrowPrefixConsensus::CapacityDeferred
        ));
        assert!(matches!(
            run_prefix([
                Ok(vec![512]),
                Err(crate::Error::admission(crate::AdmissionError::Capacity, "full")),
                Err(crate::Error::admission(crate::AdmissionError::Invalid, "bad")),
                Ok(vec![512]),
            ]),
            NarrowPrefixConsensus::Rejected(crate::Error::Admission(crate::AdmissionError::Invalid(_)))
        ));

        // 2. Narrow -> Wide transition flips mode atomically and ORs cancel masks.
        let mut handles = Vec::new();
        for rank in 0..4 {
            let c = coord.clone();
            let s = stop.clone();
            handles.push(std::thread::spawn(move || {
                let status = NarrowRankStatus {
                    active_count: 3,
                    parked_count: 1,
                    pending_count: 1,
                    cancels: NarrowCancelMasks::from_u64(
                        if rank == 2 { 1 << 1 } else { 0 },
                        if rank == 1 { 1 } else { 0 },
                        if rank == 3 { 1 } else { 0 },
                    ),
                    retry_deferred: false,
                    proposed_step: Some(NarrowStep::Idle),
                    ..Default::default()
                };
                c.agree_narrow_cycle(rank, status, &s, |surviving, cancels, pressure, retry, _| {
                    assert!(pressure.is_none());
                    assert!(!retry);
                    assert_eq!(surviving.active, 2);
                    assert_eq!(surviving.parked, 0);
                    assert_eq!(surviving.pending, 0);
                    NarrowCycleDecision::TransitionToWide { cancels }
                })
                .unwrap()
                .1
            }));
        }
        let expected_cancels = NarrowCancelMasks::from_u64(1 << 1, 1, 1);
        for h in handles {
            assert_eq!(
                h.join().unwrap(),
                NarrowCycleDecision::TransitionToWide {
                    cancels: expected_cancels.clone(),
                }
            );
        }
        assert_eq!(coord.mode(), ExecutionMode::Wide);

        // 3. Wide -> Narrow re-entry happens only when all ranks are idle and can_reenter_narrow is true.
        let mut handles = Vec::new();
        for rank in 0..4 {
            let c = coord.clone();
            let s = stop.clone();
            handles.push(std::thread::spawn(move || {
                c.agree_wave_with_reentry(rank, DpEpRankProposal::default(), true, &s, || true)
                    .unwrap()
                    .1
            }));
        }
        for h in handles {
            assert_eq!(h.join().unwrap(), DpEpWaveDecision::ReturnToNarrow);
        }
        assert_eq!(coord.mode(), ExecutionMode::Narrow);
    }

    #[test]
    fn narrow_barriers_reject_duplicate_rank_and_abort_on_leader_panic() {
        let mut manifest = dp_ep_manifest();
        manifest
            .graphs
            .push(graph("narrow-prefill256", GraphKind::Prefill, 1, 256, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-resume1", GraphKind::Resume, 1, 1, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-speculative1x1", GraphKind::Speculative, 1, 1, 1, 0));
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

        // 1. Duplicate rank arrival rejected in agree_narrow_cycle.
        {
            let coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
            let stop = Arc::new(AtomicBool::new(false));
            let c0 = coord.clone();
            let s0 = stop.clone();
            let t0 = std::thread::spawn(move || {
                c0.agree_narrow_cycle(0, NarrowRankStatus::default(), &s0, |_, cancels, _, _, step| {
                    NarrowCycleDecision::Step { cancels, step }
                })
            });
            for _ in 0..200 {
                if coord.any_waiting_at_wave() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            let dup = coord.agree_narrow_cycle(
                0,
                NarrowRankStatus::default(),
                &stop,
                |_, cancels, _, _, step| NarrowCycleDecision::Step { cancels, step },
            );
            assert!(dup.is_err(), "duplicate agree_narrow_cycle must fail");
            // Rank 1 can still arrive and complete the generation cleanly.
            let r1 = coord.agree_narrow_cycle(
                1,
                NarrowRankStatus::default(),
                &stop,
                |_, cancels, _, _, step| NarrowCycleDecision::Step { cancels, step },
            );
            assert!(r1.is_ok());
            assert!(t0.join().unwrap().is_ok());
        }

        // 2. Duplicate rank arrival rejected in agree_narrow_prefix.
        {
            let coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
            let c0 = coord.clone();
            let t0 = std::thread::spawn(move || c0.agree_narrow_prefix(0, Ok(vec![64])));
            for _ in 0..200 {
                if coord.state.lock().unwrap().prefix_arrived == 1 {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            assert!(
                coord.agree_narrow_prefix(0, Ok(vec![64])).is_err(),
                "duplicate agree_narrow_prefix must fail"
            );
            assert!(matches!(
                coord.agree_narrow_prefix(1, Ok(vec![64])).unwrap(),
                NarrowPrefixConsensus::Admit {
                    common_prefix: Some(64),
                    deepest_prefix: 64,
                    ..
                }
            ));
            assert!(t0.join().unwrap().is_ok());
        }

        // 3. Cross-rank queue count divergence aborts coordinator and wakes peers.
        {
            let coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
            let stop = Arc::new(AtomicBool::new(false));
            let c0 = coord.clone();
            let s0 = stop.clone();
            let t0 = std::thread::spawn(move || {
                c0.agree_narrow_cycle(
                    0,
                    NarrowRankStatus {
                        active_count: 1,
                        ..Default::default()
                    },
                    &s0,
                    |_, cancels, _, _, step| NarrowCycleDecision::Step { cancels, step },
                )
            });
            let r1 = coord.agree_narrow_cycle(
                1,
                NarrowRankStatus {
                    active_count: 2,
                    ..Default::default()
                },
                &stop,
                |_, cancels, _, _, step| NarrowCycleDecision::Step { cancels, step },
            );
            assert!(r1.is_err());
            assert!(t0.join().unwrap().is_err());
            assert!(coord.is_aborted().is_some());
        }

        // 4. Panic inside on_leader aborts coordinator and unblocks waiting peer immediately.
        {
            let coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
            let stop = Arc::new(AtomicBool::new(false));
            let c0 = coord.clone();
            let s0 = stop.clone();
            let (tx, rx) = std::sync::mpsc::channel();
            let t0 = std::thread::spawn(move || {
                let res = c0.agree_narrow_cycle(
                    0,
                    NarrowRankStatus::default(),
                    &s0,
                    |_, cancels, _, _, step| NarrowCycleDecision::Step { cancels, step },
                );
                let _ = tx.send(res.is_err());
            });
            for _ in 0..200 {
                if coord.any_waiting_at_wave() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = coord.agree_narrow_cycle(
                    1,
                    NarrowRankStatus::default(),
                    &stop,
                    |_, _, _, _, _| -> NarrowCycleDecision { panic!("injected leader panic") },
                );
            }));
            assert!(panicked.is_err());
            assert_eq!(rx.recv_timeout(Duration::from_millis(500)), Ok(true));
            t0.join().unwrap();
            assert!(coord.is_aborted().is_some());
        }

        // 5. Panic inside can_reenter_narrow aborts coordinator and unblocks waiting peer immediately.
        {
            let coord = Arc::new(DpEpCoordinator::new(catalog));
            coord.mode.store(ExecutionMode::Wide as u8, Ordering::Release);
            let stop = Arc::new(AtomicBool::new(false));
            let c0 = coord.clone();
            let s0 = stop.clone();
            let (tx, rx) = std::sync::mpsc::channel();
            let t0 = std::thread::spawn(move || {
                let res = c0.agree_wave_with_reentry(
                    0,
                    DpEpRankProposal::default(),
                    true,
                    &s0,
                    || false,
                );
                let _ = tx.send(res.is_err());
            });
            for _ in 0..200 {
                if coord.any_waiting_at_wave() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = coord.agree_wave_with_reentry(
                    1,
                    DpEpRankProposal::default(),
                    true,
                    &stop,
                    || -> bool { panic!("injected reentry panic") },
                );
            }));
            assert!(panicked.is_err());
            assert_eq!(rx.recv_timeout(Duration::from_millis(500)), Ok(true));
            t0.join().unwrap();
            assert!(coord.is_aborted().is_some());
        }
    }

    #[test]
    fn should_escalate_narrow_prefix_policy_matrix() {
        // Cold miss (0 common) vs >= 1 full KV page resident on a Wide rank -> escalate.
        assert!(should_escalate_narrow_prefix(None, 64, 64, 256));
        assert!(should_escalate_narrow_prefix(None, 128, 128, 4096));
        assert!(should_escalate_narrow_prefix(None, 17_917, 128, 4096));
        // BOS-only or sub-page common prefix with >= 1 full page missed -> escalate.
        assert!(should_escalate_narrow_prefix(Some(1), 17_917, 128, 4096));
        assert!(should_escalate_narrow_prefix(Some(64), 192, 128, 4096));
        // BOS-only or sub-page deepest prefix without a full page saved -> stay Narrow.
        assert!(!should_escalate_narrow_prefix(None, 1, 128, 4096));
        assert!(!should_escalate_narrow_prefix(None, 45, 64, 256));
        assert!(!should_escalate_narrow_prefix(Some(64), 191, 128, 4096));
        // Brand-new cold prompt or identical across all ranks -> stay Narrow.
        assert!(!should_escalate_narrow_prefix(None, 0, 128, 4096));
        assert!(!should_escalate_narrow_prefix(Some(17_797), 17_797, 128, 4096));
        // Small Wide-only delta above a shared ancestor (< prefill_chunk_size) -> stay Narrow.
        assert!(!should_escalate_narrow_prefix(Some(45), 80, 64, 256));
        assert!(!should_escalate_narrow_prefix(Some(17_797), 17_917, 128, 4096));
        assert!(!should_escalate_narrow_prefix(Some(17_797), 21_892, 128, 4096));
        // Deep Wide-only multi-turn history (>= prefill_chunk_size beyond common) -> escalate.
        assert!(should_escalate_narrow_prefix(Some(17_797), 21_893, 128, 4096));
        assert!(should_escalate_narrow_prefix(Some(45), 301, 64, 256));
        // Zero-page / inverted-floor guards clamp safely without panicking.
        assert!(should_escalate_narrow_prefix(None, 1, 0, 0));
        assert!(!should_escalate_narrow_prefix(Some(1), 1, 0, 0));
    }

    #[test]
    fn should_escalate_narrow_prefill_burst_policy_matrix() {
        let w = |prefix_hash: u64, uncached_tokens: usize| NarrowOwnedPrefillWork {
            prefix_hash,
            uncached_tokens,
        };

        // World size < 2 or disabled chunk size (0) never escalates.
        assert!(!should_escalate_narrow_prefill_burst(&[&[w(1, 50_000)]], 4096));
        assert!(!should_escalate_narrow_prefill_burst(
            &[&[w(1, 50_000)], &[w(2, 50_000)]],
            0,
        ));

        // Single owning rank (C1 long prompt of any length) stays Narrow.
        assert!(!should_escalate_narrow_prefill_burst(
            &[&[w(1, 100_000)], &[], &[], &[]],
            4096,
        ));

        // Warm/short suffix prefills across all 4 ranks stay Narrow (32 * 30 = 960 tokens).
        let warm_rank: Vec<_> = (0..8).map(|i| w(100 + i, 30)).collect();
        let warm_r1: Vec<_> = (0..8).map(|i| w(200 + i, 30)).collect();
        let warm_r2: Vec<_> = (0..8).map(|i| w(300 + i, 30)).collect();
        let warm_r3: Vec<_> = (0..8).map(|i| w(400 + i, 30)).collect();
        assert!(!should_escalate_narrow_prefill_burst(
            &[&warm_rank, &warm_r1, &warm_r2, &warm_r3],
            4096,
        ));

        // Small C4 cold burst (4 * 4096 = 16,384; parallelizable = 12,288 < 32,768) stays Narrow.
        assert!(!should_escalate_narrow_prefill_burst(
            &[&[w(1, 4096)], &[w(2, 4096)], &[w(3, 4096)], &[w(4, 4096)]],
            4096,
        ));

        // Exact threshold boundary for W=4, chunk=4096: threshold = 5 * 4 * 4096 = 81,920.
        // Sum = 109,226 (max = 27,307, parallelizable = 81,919) -> stays Narrow.
        assert!(!should_escalate_narrow_prefill_burst(
            &[
                &[w(1, 27_307)],
                &[w(2, 27_307)],
                &[w(3, 27_306)],
                &[w(4, 27_306)],
            ],
            4096,
        ));
        // Sum = 109,227 (max = 27,307, parallelizable = 81,920) -> escalates.
        assert!(should_escalate_narrow_prefill_burst(
            &[
                &[w(1, 27_307)],
                &[w(2, 27_307)],
                &[w(3, 27_307)],
                &[w(4, 27_306)],
            ],
            4096,
        ));

        // Cached multi-turn C32 delta burst (32 * 1,500 = 48,000; parallelizable = 36,000 < 81,920)
        // stays Narrow rather than trapping long-running multi-turn decode in Wide.
        let c32_r0: Vec<_> = (0..8).map(|i| w(1000 + i, 1_500)).collect();
        let c32_r1: Vec<_> = (0..8).map(|i| w(2000 + i, 1_500)).collect();
        let c32_r2: Vec<_> = (0..8).map(|i| w(3000 + i, 1_500)).collect();
        let c32_r3: Vec<_> = (0..8).map(|i| w(4000 + i, 1_500)).collect();
        assert!(!should_escalate_narrow_prefill_burst(
            &[&c32_r0, &c32_r1, &c32_r2, &c32_r3],
            4096,
        ));

        // 8 distinct 16k cold prompts across 4 ranks (parallelizable = 96,000 >= 81,920) -> escalates.
        assert!(should_escalate_narrow_prefill_burst(
            &[
                &[w(1, 16_000), w(2, 16_000)],
                &[w(3, 16_000), w(4, 16_000)],
                &[w(5, 16_000), w(6, 16_000)],
                &[w(7, 16_000), w(8, 16_000)],
            ],
            4096,
        ));

        // Identical-prefix cold stampede (all 4 ranks share prefix_hash 42) deduplicates to 1 owner
        // and stays Narrow so the shared prefix warms once in lockstep across all ranks.
        assert!(!should_escalate_narrow_prefill_burst(
            &[
                &[w(42, 20_000), w(42, 20_000)],
                &[w(42, 20_000), w(42, 20_000)],
                &[w(42, 20_000), w(42, 20_000)],
                &[w(42, 20_000), w(42, 20_000)],
            ],
            4096,
        ));

        // Mixed shared + distinct prefixes: shared hash 42 assigns max (45,000) to rank 1,
        // while rank 0 holds distinct hash 99 (41,000) -> parallelizable = 41,000 >= 40,960 (W=2).
        assert!(should_escalate_narrow_prefill_burst(
            &[&[w(42, 10_000), w(99, 41_000)], &[w(42, 45_000)]],
            4096,
        ));
        // If rank 0 had held the max of hash 42 (45,000) alongside hash 99 (41,000), all
        // unique prefixes collapse onto rank 0 alone -> active_owners == 1 -> stays Narrow.
        assert!(!should_escalate_narrow_prefill_burst(
            &[&[w(42, 45_000), w(99, 41_000)], &[w(42, 10_000)]],
            4096,
        ));
    }

    #[test]
    fn agree_narrow_cycle_aggregates_heavy_prefill_burst_across_ranks() {
        let mut manifest = dp_ep_manifest();
        manifest
            .graphs
            .push(graph("narrow-prefill256", GraphKind::Prefill, 1, 256, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-speculative1x1", GraphKind::Speculative, 1, 1, 1, 0));
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 2,
                ep_hetero_recv_tokens: 1024,
                ep_max_local_tokens: 1024,
                dp_ep_narrow_max_fleet_concurrency: 4,
            },
        )
        .unwrap();
        let coord = Arc::new(DpEpCoordinator::new(catalog));
        let stop = Arc::new(AtomicBool::new(false));

        // 1. Distinct heavy cold prefills across both ranks (W=2, chunk=256 => threshold 2560):
        //    each rank owns 3000 distinct uncached tokens -> parallelizable = 3000 >= 2560.
        let mut handles = Vec::new();
        for rank in 0..2 {
            let c = coord.clone();
            let s = stop.clone();
            handles.push(std::thread::spawn(move || {
                let status = NarrowRankStatus {
                    active_count: 2,
                    prefill_chunk_size: 256,
                    owned_prefill_work: vec![NarrowOwnedPrefillWork {
                        prefix_hash: 100 + rank as u64,
                        uncached_tokens: 3000,
                    }],
                    ..Default::default()
                };
                c.agree_narrow_cycle(rank, status, &s, |surviving, cancels, _, _, step| {
                    if surviving.heavy_prefill_burst {
                        NarrowCycleDecision::TransitionToWide { cancels }
                    } else {
                        NarrowCycleDecision::Step { cancels, step }
                    }
                })
                .unwrap()
                .1
            }));
        }
        for h in handles {
            assert_eq!(
                h.join().unwrap(),
                NarrowCycleDecision::TransitionToWide {
                    cancels: NarrowCancelMasks::default()
                }
            );
        }
        assert_eq!(coord.mode(), ExecutionMode::Wide);
    }

    #[test]
    fn router_narrow_no_phantom_recording_and_reserve_among_warm_ranks() {
        let router = Arc::new(DpRouter::new(4, 16));
        let prompt_a: Vec<u32> = (0..128).map(|i| 1_000 + i).collect();
        let prompt_b: Vec<u32> = (0..128).map(|i| 2_000 + i).collect();

        // 1. Warm `prompt_a` on one Wide rank.
        let (wide_owner, g_wide) = router.route(&prompt_a);
        drop(g_wide);

        // 2. Tentative Narrow routing (`route_narrow`) must balance load without marking all 4
        //    ranks in the prefix directory.
        let (narrow_owner, g_narrow) = router.route_narrow(&prompt_a);
        assert_eq!(narrow_owner, wide_owner);
        assert_eq!(router.loads()[wide_owner], 1);
        drop(g_narrow);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);

        // Add load on `wide_owner` by 1 (within ROUTER_MAX_SKEW = 2); because `route_narrow` did
        // not poison all 4 ranks, a Wide continuation of `prompt_a` still sticks to `wide_owner`.
        let mut ext_a = prompt_a.clone();
        ext_a.extend(500..532);
        let (_, g_busy) = router.reserve_among(&[wide_owner], &prompt_b);
        let (routed_ext, g_ext) = router.route(&ext_a);
        assert_eq!(
            routed_ext, wide_owner,
            "route_narrow must not poison all ranks and break Wide multi-turn affinity"
        );
        drop(g_ext);
        drop(g_busy);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);

        // 3. `reserve_among` selects the least-loaded rank strictly within `candidate_ranks`,
        //    ignoring idle non-candidate ranks, and records that chosen rank.
        let (_, g_r1_load) = router.reserve_among(&[1], &prompt_b);
        let (chosen, g_chosen) = router.reserve_among(&[1, 3], &prompt_a);
        assert_eq!(chosen, 3, "must pick least-loaded warm candidate (rank 3) over busier rank 1");
        assert_eq!(router.loads(), vec![0, 1, 0, 1]);
        drop(g_chosen);
        drop(g_r1_load);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);

        // 4. Empty `candidate_ranks` falls back cleanly to standard `route`.
        let (fallback_rank, g_fb) = router.reserve_among(&[], &prompt_b);
        assert!(fallback_rank < 4);
        drop(g_fb);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);

        // 5. `record_replicated_prefix` marks all 4 ranks so fresh prompts sharing that system
        //    prompt spread evenly [1, 1, 1, 1].
        let sys: Vec<u32> = (0..128).map(|i| 9_000 + i).collect();
        router.record_replicated_prefix(&sys);
        let mut guards = Vec::new();
        for c in 0u32..4 {
            let mut p = sys.clone();
            p.extend((0..32).map(|i| 20_000 + c * 64 + i));
            guards.push(router.route(&p).1);
        }
        assert_eq!(router.loads(), vec![1, 1, 1, 1]);
        drop(guards);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn coordinator_agree_narrow_to_wide_synchronizes_flips_mode_and_aborts_on_error() {
        let mut manifest = dp_ep_manifest();
        manifest
            .graphs
            .push(graph("narrow-prefill256", GraphKind::Prefill, 1, 256, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-resume1", GraphKind::Resume, 1, 1, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-speculative1x1", GraphKind::Speculative, 1, 1, 1, 0));
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 4,
            },
        )
        .unwrap();

        // 1. All 4 ranks synchronize happens-before and flip mode Narrow -> Wide atomically.
        {
            let coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
            assert_eq!(coord.mode(), ExecutionMode::Narrow);
            let published = Arc::new(AtomicUsize::new(0));
            let handles: Vec<_> = (0..4)
                .map(|r| {
                    let c = coord.clone();
                    let p = published.clone();
                    std::thread::spawn(move || {
                        p.fetch_add(1, Ordering::Release);
                        c.agree_narrow_to_wide(r, Ok(())).unwrap();
                        assert_eq!(c.mode(), ExecutionMode::Wide);
                        assert_eq!(p.load(Ordering::Acquire), 4);
                    })
                })
                .collect();
            for h in handles {
                h.join().unwrap();
            }
            assert_eq!(coord.mode(), ExecutionMode::Wide);
        }

        // 2. Local error on one rank aborts coordinator and wakes peers without flipping mode.
        {
            let coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
            let c0 = coord.clone();
            let t0 = std::thread::spawn(move || c0.agree_narrow_to_wide(0, Ok(())));
            while coord.state.lock().unwrap().prepare_arrived < 1 {
                std::thread::yield_now();
            }
            assert!(
                coord
                    .agree_narrow_to_wide(1, Err("injected handoff error".into()))
                    .is_err()
            );
            assert!(t0.join().unwrap().is_err());
            assert!(coord.is_aborted().is_some());
            assert_eq!(coord.mode(), ExecutionMode::Narrow);
        }

        // 3. Duplicate rank arrival rejected cleanly.
        {
            let coord = Arc::new(DpEpCoordinator::new(catalog));
            let c0 = coord.clone();
            let t0 = std::thread::spawn(move || c0.agree_narrow_to_wide(0, Ok(())));
            while coord.state.lock().unwrap().prepare_arrived < 1 {
                std::thread::yield_now();
            }
            assert!(coord.agree_narrow_to_wide(0, Ok(())).is_err());
            coord.abort("cleanup".into());
            assert!(t0.join().unwrap().is_err());
        }
    }

    #[test]
    fn dp_ep_dual_mode_coordinator_bounded_invariants() {
        // Bounded exhaustive state sweep over 3-rank prefix consensus outcomes and
        // Narrow <-> Wide mode transitions across 24 cycles.
        let mut manifest = dp_ep_manifest();
        manifest
            .graphs
            .push(graph("narrow-prefill256", GraphKind::Prefill, 1, 256, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-resume1", GraphKind::Resume, 1, 1, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-speculative1x1", GraphKind::Speculative, 1, 1, 1, 0));
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 3,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 2,
            },
        )
        .unwrap();
        let coord = Arc::new(DpEpCoordinator::new(catalog));
        let outcomes = [0u8, 1, 2, 3, 4, 6]; // [], [0], [64], [128], Capacity, [64, 128], plus Invalid (5)
        let mk = |code: u8| -> std::result::Result<Vec<u64>, crate::Error> {
            match code {
                0 => Ok(vec![]),
                1 => Ok(vec![0]),
                2 => Ok(vec![64]),
                3 => Ok(vec![128]),
                4 => Err(crate::Error::admission(crate::AdmissionError::Capacity, "cap")),
                6 => Ok(vec![64, 128]),
                _ => Err(crate::Error::admission(crate::AdmissionError::Invalid, "inv")),
            }
        };
        let mut checked_prefix = 0usize;
        for &a in &[0u8, 1, 2, 3, 4, 5, 6] {
            for &b in &outcomes {
                for &c in &[0u8, 2, 4, 5, 6] {
                    let triplet = [a, b, c];
                    let handles: Vec<_> = triplet
                        .into_iter()
                        .enumerate()
                        .map(|(r, code)| {
                            let cc = coord.clone();
                            std::thread::spawn(move || cc.agree_narrow_prefix(r, mk(code)).unwrap())
                        })
                        .collect();
                    let res: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
                    let expect_reject = triplet.contains(&5);
                    let expect_cap = !expect_reject && triplet.contains(&4);
                    let expect_common = if expect_reject || expect_cap {
                        None
                    } else if triplet.iter().all(|&x| matches!(x, 3 | 6)) {
                        Some(128)
                    } else if triplet.iter().all(|&x| matches!(x, 2 | 6)) {
                        Some(64)
                    } else {
                        None
                    };
                    let expect_deepest = if expect_reject || expect_cap {
                        0u64
                    } else if triplet.iter().any(|&x| matches!(x, 3 | 6)) {
                        128
                    } else if triplet.iter().any(|&x| x == 2) {
                        64
                    } else {
                        0
                    };
                    let expect_deepest_ranks: Vec<usize> = if expect_deepest == 0 {
                        Vec::new()
                    } else {
                        triplet
                            .iter()
                            .enumerate()
                            .filter_map(|(r, &x)| {
                                let max_x = match x {
                                    3 | 6 => 128,
                                    2 => 64,
                                    _ => 0,
                                };
                                (max_x == expect_deepest).then_some(r)
                            })
                            .collect()
                    };
                    for item in &res {
                        match item {
                            NarrowPrefixConsensus::Rejected(_) => assert!(expect_reject),
                            NarrowPrefixConsensus::CapacityDeferred => assert!(expect_cap),
                            NarrowPrefixConsensus::Admit {
                                common_prefix,
                                deepest_prefix,
                                deepest_ranks,
                            } => {
                                assert!(!expect_reject && !expect_cap);
                                assert_eq!(*common_prefix, expect_common);
                                assert_eq!(*deepest_prefix, expect_deepest);
                                assert_eq!(*deepest_ranks, expect_deepest_ranks);
                            }
                        }
                    }
                    checked_prefix += 1;
                }
            }
        }
        assert_eq!(checked_prefix, 210);

        // Mode-transition round trips: Narrow -> Wide -> stay Wide (non-idle or !can_reenter) -> Narrow.
        let stop = Arc::new(AtomicBool::new(false));
        for round in 0..8usize {
            assert_eq!(coord.mode(), ExecutionMode::Narrow);
            let burst = round % 2 == 0;
            let handles: Vec<_> = (0..3)
                .map(|r| {
                    let cc = coord.clone();
                    let ss = stop.clone();
                    std::thread::spawn(move || {
                        let status = NarrowRankStatus {
                            active_count: 2,
                            parked_count: 1,
                            pending_count: 0,
                            cancels: NarrowCancelMasks::from_u64(
                                if r == (round % 3) { 1 } else { 0 },
                                0,
                                0,
                            ),
                            retry_deferred: false,
                            proposed_step: Some(NarrowStep::Idle),
                            ..Default::default()
                        };
                        cc.agree_narrow_cycle(r, status, &ss, |surv, cancels, pressure, retry, step| {
                            assert!(pressure.is_none());
                            assert!(!retry);
                            assert_eq!(surv.total(), 2);
                            if burst {
                                NarrowCycleDecision::TransitionToWide { cancels }
                            } else {
                                NarrowCycleDecision::Step { cancels, step }
                            }
                        })
                        .unwrap()
                        .1
                    })
                })
                .collect();
            let outs: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
            assert!(outs.windows(2).all(|w| w[0] == w[1]));
            if !burst {
                assert_eq!(coord.mode(), ExecutionMode::Narrow);
                continue;
            }
            assert_eq!(coord.mode(), ExecutionMode::Wide);
            // Non-idle rank blocks ReturnToNarrow.
            let stay_handles: Vec<_> = (0..3)
                .map(|r| {
                    let cc = coord.clone();
                    let ss = stop.clone();
                    std::thread::spawn(move || {
                        cc.agree_wave_with_reentry(r, DpEpRankProposal::default(), r != 1, &ss, || true)
                            .unwrap()
                            .1
                    })
                })
                .collect();
            for h in stay_handles {
                assert_eq!(h.join().unwrap(), DpEpWaveDecision::Idle);
            }
            assert_eq!(coord.mode(), ExecutionMode::Wide);
            // All idle + can_reenter=false stays Wide.
            let deny_handles: Vec<_> = (0..3)
                .map(|r| {
                    let cc = coord.clone();
                    let ss = stop.clone();
                    std::thread::spawn(move || {
                        cc.agree_wave_with_reentry(r, DpEpRankProposal::default(), true, &ss, || false)
                            .unwrap()
                            .1
                    })
                })
                .collect();
            for h in deny_handles {
                assert_eq!(h.join().unwrap(), DpEpWaveDecision::Idle);
            }
            assert_eq!(coord.mode(), ExecutionMode::Wide);
            // All idle + can_reenter=true returns to Narrow atomically across all 3 ranks.
            let ret_handles: Vec<_> = (0..3)
                .map(|r| {
                    let cc = coord.clone();
                    let ss = stop.clone();
                    std::thread::spawn(move || {
                        cc.agree_wave_with_reentry(r, DpEpRankProposal::default(), true, &ss, || true)
                            .unwrap()
                            .1
                    })
                })
                .collect();
            for h in ret_handles {
                assert_eq!(h.join().unwrap(), DpEpWaveDecision::ReturnToNarrow);
            }
            assert_eq!(coord.mode(), ExecutionMode::Narrow);
        }
        assert_eq!(coord.wave_waiters.load(Ordering::Acquire), 0);
    }

    #[test]
    fn narrow_cycle_ors_retry_deferred_and_commit_consensus_classifies_outcomes() {
        let mut manifest = dp_ep_manifest();
        manifest
            .graphs
            .push(graph("narrow-prefill256", GraphKind::Prefill, 1, 256, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-resume1", GraphKind::Resume, 1, 1, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-speculative1x1", GraphKind::Speculative, 1, 1, 1, 0));
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 3,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 2,
            },
        )
        .unwrap();
        let coord = Arc::new(DpEpCoordinator::new(catalog));
        let stop = Arc::new(AtomicBool::new(false));

        // Any single rank requesting `retry_deferred` produces a unanimous `RetryDeferred` cycle.
        for trigger_rank in [None, Some(0usize), Some(2usize)] {
            let handles: Vec<_> = (0..3)
                .map(|r| {
                    let c = coord.clone();
                    let s = stop.clone();
                    std::thread::spawn(move || {
                        let status = NarrowRankStatus {
                            active_count: 1,
                            pending_count: 1,
                            retry_deferred: trigger_rank == Some(r),
                            proposed_step: Some(NarrowStep::Idle),
                            ..Default::default()
                        };
                        c.agree_narrow_cycle(r, status, &s, |_, cancels, pressure, retry, step| {
                            assert!(pressure.is_none());
                            if retry {
                                NarrowCycleDecision::RetryDeferred { cancels }
                            } else {
                                NarrowCycleDecision::Step { cancels, step }
                            }
                        })
                        .unwrap()
                        .1
                    })
                })
                .collect();
            let expected = if trigger_rank.is_some() {
                NarrowCycleDecision::RetryDeferred {
                    cancels: NarrowCancelMasks::default(),
                }
            } else {
                NarrowCycleDecision::Step {
                    cancels: NarrowCancelMasks::default(),
                    step: NarrowStep::Idle,
                }
            };
            for h in handles {
                assert_eq!(h.join().unwrap(), expected);
            }
        }

        let run_commit =
            |entries: [std::result::Result<NarrowCommittedAdmission, crate::Error>; 3]| {
                let handles: Vec<_> = entries
                    .into_iter()
                    .enumerate()
                    .map(|(r, entry)| {
                        let c = coord.clone();
                        std::thread::spawn(move || c.agree_narrow_commit(r, entry).unwrap())
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            };
        let restore70 = NarrowCommittedAdmission {
            slot: 0,
            is_restore: true,
            consumed_tokens: 70,
        };
        let restore128 = NarrowCommittedAdmission {
            slot: 0,
            is_restore: true,
            consumed_tokens: 128,
        };
        let cold0 = NarrowCommittedAdmission {
            slot: 0,
            is_restore: false,
            consumed_tokens: 0,
        };
        let slot1 = NarrowCommittedAdmission {
            slot: 1,
            is_restore: true,
            consumed_tokens: 70,
        };
        assert!(run_commit([Ok(restore70), Ok(restore70), Ok(restore70)])
            .iter()
            .all(|c| matches!(c, NarrowCommitConsensus::Committed(v) if *v == restore70)));
        assert!(run_commit([Ok(cold0), Ok(restore70), Ok(restore70)])
            .iter()
            .all(|c| matches!(c, NarrowCommitConsensus::RetryCold)));
        assert!(run_commit([Ok(restore70), Ok(restore128), Ok(restore70)])
            .iter()
            .all(|c| matches!(c, NarrowCommitConsensus::RetryCold)));
        assert!(run_commit([Ok(restore70), Ok(slot1), Ok(restore70)])
            .iter()
            .all(|c| matches!(c, NarrowCommitConsensus::Diverged(_))));
        assert!(run_commit([
            Ok(restore70),
            Err(crate::Error::admission(crate::AdmissionError::Capacity, "full")),
            Ok(cold0),
        ])
        .iter()
        .all(|c| matches!(c, NarrowCommitConsensus::CapacityDeferred)));
        assert!(run_commit([
            Err(crate::Error::admission(crate::AdmissionError::Capacity, "full")),
            Err(crate::Error::admission(crate::AdmissionError::Invalid, "bad")),
            Ok(restore70),
        ])
        .iter()
        .all(|c| matches!(
            c,
            NarrowCommitConsensus::Rejected(crate::Error::Admission(
                crate::AdmissionError::Invalid(_)
            ))
        )));

        // Duplicate rank arrival within one commit generation fails without poisoning waiting peers.
        let c0 = coord.clone();
        let t0 = std::thread::spawn(move || c0.agree_narrow_commit(0, Ok(cold0)));
        for _ in 0..200 {
            if coord.state.lock().unwrap().commit_arrived == 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(coord.agree_narrow_commit(0, Ok(cold0)).is_err());
        let c1 = coord.clone();
        let t1 = std::thread::spawn(move || c1.agree_narrow_commit(1, Ok(cold0)));
        assert!(matches!(
            coord.agree_narrow_commit(2, Ok(cold0)).unwrap(),
            NarrowCommitConsensus::Committed(v) if v == cold0
        ));
        assert!(t0.join().unwrap().is_ok());
        assert!(t1.join().unwrap().is_ok());
    }

    #[test]
    fn narrow_cycle_validates_fingerprint_aggregates_pressure_and_gates_prepare() {
        let mut manifest = dp_ep_manifest();
        manifest
            .graphs
            .push(graph("narrow-prefill256", GraphKind::Prefill, 1, 256, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-resume1", GraphKind::Resume, 1, 1, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-speculative1x1", GraphKind::Speculative, 1, 1, 1, 0));
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 3,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 2,
            },
        )
        .unwrap();

        // Single-rank starvation resolves unanimously to PreemptSlot; FinishEarly takes priority.
        let coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
        let stop = Arc::new(AtomicBool::new(false));
        let run_pressure = |pressures: [NarrowReservationPressure; 3], victim: Option<u32>| {
            let handles: Vec<_> = (0..3)
                .map(|r| {
                    let c = coord.clone();
                    let s = stop.clone();
                    let status = NarrowRankStatus {
                        active_count: 2,
                        queue_fingerprint: 0x1234_5678_9abc_def0,
                        newest_decode_slot: victim,
                        pressure: pressures[r],
                        proposed_step: Some(NarrowStep::Idle),
                        ..Default::default()
                    };
                    std::thread::spawn(move || {
                        c.agree_narrow_cycle(r, status, &s, |_, cancels, pressure, _, step| {
                            match pressure {
                                Some(action) => NarrowCycleDecision::RelievePressure { action },
                                None => NarrowCycleDecision::Step { cancels, step },
                            }
                        })
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
        };
        let none = NarrowReservationPressure::default();
        let starved = NarrowReservationPressure {
            finish_early_mask: LaneMask::default(),
            starved: true,
        };
        let finish0 = NarrowReservationPressure {
            finish_early_mask: LaneMask::default().with(0),
            starved: false,
        };
        let finish130 = NarrowReservationPressure {
            finish_early_mask: LaneMask::default().with(130),
            starved: false,
        };
        let finish255 = NarrowReservationPressure {
            finish_early_mask: LaneMask::default().with(255),
            starved: true,
        };
        for out in run_pressure([none, starved, none], Some(1)) {
            assert_eq!(
                out.unwrap().1,
                NarrowCycleDecision::RelievePressure {
                    action: NarrowPressureAction::PreemptSlot(1),
                }
            );
        }
        for out in run_pressure([none, starved, finish0], Some(1)) {
            assert_eq!(
                out.unwrap().1,
                NarrowCycleDecision::RelievePressure {
                    action: NarrowPressureAction::FinishEarly(LaneMask::default().with(0)),
                }
            );
        }
        for out in run_pressure([finish130, none, finish255], Some(1)) {
            assert_eq!(
                out.unwrap().1,
                NarrowCycleDecision::RelievePressure {
                    action: NarrowPressureAction::FinishEarly(
                        LaneMask::default().with(130).with(255),
                    ),
                }
            );
        }

        // Queue fingerprint mismatch aborts fail-closed with ExecutionError::State.
        let fp_coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
        let fp_handles: Vec<_> = (0..3)
            .map(|r| {
                let c = fp_coord.clone();
                let s = stop.clone();
                let status = NarrowRankStatus {
                    parked_count: 2,
                    queue_fingerprint: if r == 0 { 0xaaaa } else { 0xbbbb },
                    ..Default::default()
                };
                std::thread::spawn(move || {
                    c.agree_narrow_cycle(r, status, &s, |_, cancels, _, _, step| {
                        NarrowCycleDecision::Step { cancels, step }
                    })
                })
            })
            .collect();
        for h in fp_handles {
            assert!(matches!(
                h.join().unwrap(),
                Err(crate::Error::Execution(crate::ExecutionError::State(_)))
            ));
        }
        assert!(fp_coord.is_aborted().is_some());

        // Mismatched newest_decode_slot aborts fail-closed.
        let victim_coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
        let victim_handles: Vec<_> = (0..3)
            .map(|r| {
                let c = victim_coord.clone();
                let s = stop.clone();
                let status = NarrowRankStatus {
                    active_count: 2,
                    newest_decode_slot: Some(if r == 2 { 0 } else { 1 }),
                    ..Default::default()
                };
                std::thread::spawn(move || {
                    c.agree_narrow_cycle(r, status, &s, |_, cancels, _, _, step| {
                        NarrowCycleDecision::Step { cancels, step }
                    })
                })
            })
            .collect();
        for h in victim_handles {
            assert!(matches!(
                h.join().unwrap(),
                Err(crate::Error::Execution(crate::ExecutionError::State(_)))
            ));
        }

        // Starvation reported with no preemptable decode slot fails closed.
        let no_victim = run_pressure([starved, none, none], None);
        for out in no_victim {
            assert!(matches!(
                out,
                Err(crate::Error::Execution(crate::ExecutionError::State(_)))
            ));
        }

        // agree_narrow_prepare releases on unanimous Ok, rejects duplicates, and aborts on peer Err.
        let prep_coord = Arc::new(DpEpCoordinator::new(catalog));
        let p0 = prep_coord.clone();
        let t0 = std::thread::spawn(move || p0.agree_narrow_prepare(0, Ok(())));
        for _ in 0..200 {
            if prep_coord.state.lock().unwrap().prepare_arrived == 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(prep_coord.agree_narrow_prepare(0, Ok(())).is_err());
        let p1 = prep_coord.clone();
        let t1 = std::thread::spawn(move || p1.agree_narrow_prepare(1, Ok(())));
        assert!(prep_coord.agree_narrow_prepare(2, Ok(())).is_ok());
        assert!(t0.join().unwrap().is_ok());
        assert!(t1.join().unwrap().is_ok());

        let w0 = prep_coord.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        let waiter = std::thread::spawn(move || {
            let _ = tx.send(w0.agree_narrow_prepare(0, Ok(())));
        });
        for _ in 0..200 {
            if prep_coord.state.lock().unwrap().prepare_arrived == 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        let err = crate::Error::execution(
            crate::ExecutionError::State,
            "prompt slice exceeds admission",
        );
        assert!(prep_coord.agree_narrow_prepare(1, Err(err)).is_err());
        assert!(rx.recv_timeout(Duration::from_millis(500)).unwrap().is_err());
        waiter.join().unwrap();
        assert!(prep_coord.is_aborted().is_some());
    }

    #[test]
    fn narrow_cancel_masks_preserve_indices_above_64_without_empty_alloc() {
        let empty = NarrowCancelMasks::default();
        assert!(!empty.any());
        assert_eq!(empty.active.capacity(), 0);
        assert_eq!(empty.parked.capacity(), 0);
        assert_eq!(empty.pending.capacity(), 0);

        let mut m0 = NarrowCancelMasks::default();
        NarrowCancelMasks::set_word_bit(&mut m0.active, 130);
        let mut m1 = NarrowCancelMasks::default();
        NarrowCancelMasks::set_word_bit(&mut m1.parked, 70);
        NarrowCancelMasks::set_word_bit(&mut m1.pending, 520);
        let merged = m0.bit_or(&m1);
        assert!(merged.any());
        assert!(NarrowCancelMasks::has_word_bit(&merged.active, 130));
        assert!(NarrowCancelMasks::has_word_bit(&merged.parked, 70));
        assert!(NarrowCancelMasks::has_word_bit(&merged.pending, 520));
        assert!(!NarrowCancelMasks::has_word_bit(&merged.active, 2));
        assert_eq!(NarrowCancelMasks::count_words(&merged.active), 1);
        assert_eq!(NarrowCancelMasks::count_words(&merged.parked), 1);
        assert_eq!(NarrowCancelMasks::count_words(&merged.pending), 1);
    }

    #[test]
    fn dp_ep_catalog_zero_live_excludes_split_verify_even_when_smaller_or_earlier() {
        let mut manifest = dp_ep_manifest();
        let mut prop = graph("packed-proposal1x8-drafts7", GraphKind::Speculative, 1, 8, 1, 7);
        prop.confidence_width = 7;
        let verify = graph("packed-verify1x8-drafts7-tokens2", GraphKind::Speculative, 1, 8, 2, 7);
        let spec_w1 = graph("speculative2x1", GraphKind::Speculative, 2, 1, 2, 0);
        // Place SplitVerify (effective_tokens=2, batch=1) before speculative2x1 (effective_tokens=2, batch=2)
        // and omit speculative1x1 so an unguarded min_by_key would pick SplitVerify as zero_live_full_main.
        manifest.graphs = vec![
            graph("init", GraphKind::Init, 1, 1, 0, 0),
            graph("prefill256", GraphKind::Prefill, 1, 256, 0, 0),
            graph("terminal_prefill256", GraphKind::TerminalPrefill, 1, 256, 0, 0),
            prop,
            verify,
            spec_w1,
        ];
        for (idx, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = idx + 1;
        }
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        let zero_idx = catalog
            .zero_live_full_main
            .expect("catalog must have a non-SplitVerify zero_live_full_main graph");
        assert_eq!(
            manifest.graphs[zero_idx].name, "speculative2x1",
            "zero_live_full_main must never pick a SplitVerify graph"
        );
    }

    #[test]
    fn coordinator_graph_durations_separate_homog_ema_from_hetero_min_and_compute_prefill_floor() {
        let mut manifest = dp_ep_manifest();
        let make_split = |name: &str, b: usize, p: usize, conf: usize| {
            let mut g = graph(name, GraphKind::Speculative, b, 8, p, 7);
            g.confidence_width = conf;
            g
        };
        manifest
            .graphs
            .push(make_split("packed-proposal1x8-drafts7", 1, 1, 7));
        manifest
            .graphs
            .push(make_split("packed-verify1x8-drafts7-tokens4", 1, 4, 0));
        manifest
            .graphs
            .push(make_split("packed-verify1x8-drafts7-tokens8", 1, 8, 0));
        manifest
            .graphs
            .push(graph("narrow-prefill256", GraphKind::Prefill, 1, 256, 0, 0));
        let narrow_idx = manifest.graphs.len() - 1;
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 2,
                ep_hetero_recv_tokens: 1024,
                ep_max_local_tokens: 1024,
                dp_ep_narrow_max_fleet_concurrency: 2,
            },
        )
        .unwrap();
        let prefill_g = catalog
            .graphs
            .iter()
            .position(|g| {
                !g.is_narrow
                    && g.kind == GraphKind::TerminalPrefill
                    && g.collective_class == CollectiveClass::FullMainOnly
            })
            .unwrap();
        let coord = Arc::new(DpEpCoordinator::new(catalog));

        // 1. Narrow graphs are ignored by the Wide duration tracker.
        coord.record_graph_duration_for_test(narrow_idx, 50_000, true);
        coord.record_wave_graph_duration_ns(narrow_idx, 50_000);
        assert_eq!(coord.graph_duration_ns(prefill_g), None);

        // 2. Hetero-only observations track the running minimum (immune to upward sibling skew).
        coord.record_graph_duration_for_test(prefill_g, 90_000_000, false);
        assert_eq!(coord.graph_duration_ns(prefill_g), Some(90_000_000));
        coord.record_graph_duration_for_test(prefill_g, 160_000_000, false);
        assert_eq!(coord.graph_duration_ns(prefill_g), Some(90_000_000));
        coord.record_graph_duration_for_test(prefill_g, 49_000_000, false);
        assert_eq!(coord.graph_duration_ns(prefill_g), Some(49_000_000));

        // 3. Homogeneous observations supersede hetero_min and use 3/4 EMA; subsequent hetero
        //    skew cannot pollute the homogeneous estimate.
        coord.record_graph_duration_for_test(prefill_g, 60_000_000, true);
        assert_eq!(coord.graph_duration_ns(prefill_g), Some(60_000_000));
        coord.record_graph_duration_for_test(prefill_g, 64_000_000, true);
        assert_eq!(coord.graph_duration_ns(prefill_g), Some(61_000_000));
        coord.record_graph_duration_for_test(prefill_g, 180_000_000, false);
        assert_eq!(coord.graph_duration_ns(prefill_g), Some(61_000_000));

        // 4. `agree_wave_with_reentry` publishes `hetero_split_prefill_floor_ns` for HeteroSplit
        //    waves using the measured sibling prefill floor.
        let stop = Arc::new(AtomicBool::new(false));
        let p0 = DpEpRankProposal {
            prefill: Some(PrefillProposal {
                graph_index: prefill_g,
                lanes: 1,
                work_tokens: 64,
                packed: false,
            }),
            prefill_wait_waves: 1,
            ..Default::default()
        };
        let p1 = DpEpRankProposal {
            split_decode: Some(SplitDecodeProposal {
                lanes: 1,
                width: 8,
                drafts: 7,
            }),
            ..Default::default()
        };
        let c0 = coord.clone();
        let s0 = stop.clone();
        let t0 = std::thread::spawn(move || c0.agree_wave(0, p0, &s0).unwrap().1);
        let d1 = coord.agree_wave(1, p1, &stop).unwrap().1;
        let d0 = t0.join().unwrap();
        assert_eq!(d0, d1);
        assert!(matches!(d0, DpEpWaveDecision::HeteroSplit { .. }));
        assert_eq!(coord.hetero_split_prefill_floor_ns(), Some(61_000_000));

        // 5. After a HeteroSplit wave, `record_wave_graph_duration_ns` classifies the completion
        //    as heterogeneous (updating hetero_min only, never polluting homog_ns = 61ms).
        coord.record_wave_graph_duration_ns(prefill_g, 175_000_000);
        assert_eq!(coord.graph_duration_ns(prefill_g), Some(61_000_000));
    }

    #[test]
    fn split_speculative_ladders_wide_and_narrow_isolation_and_wave_election() {
        let mut manifest = dp_ep_manifest();
        manifest
            .graphs
            .retain(|g| !(g.kind == GraphKind::Speculative && g.token_capacity > 1));
        let make_split = |name: &str, b: usize, p: usize, conf: usize| {
            let mut g = graph(name, GraphKind::Speculative, b, 8, p, 7);
            g.confidence_width = conf;
            g
        };
        let wide_prop_1 = manifest.graphs.len();
        manifest
            .graphs
            .push(make_split("packed-proposal1x8-drafts7", 1, 1, 7));
        let wide_ver_1_2 = manifest.graphs.len();
        manifest
            .graphs
            .push(make_split("packed-verify1x8-drafts7-tokens2", 1, 2, 0));
        let wide_ver_1_8 = manifest.graphs.len();
        manifest
            .graphs
            .push(make_split("packed-verify1x8-drafts7-tokens8", 1, 8, 0));
        let wide_prop_4 = manifest.graphs.len();
        manifest
            .graphs
            .push(make_split("packed-proposal4x8-drafts7", 4, 4, 7));
        let wide_ver_4_8 = manifest.graphs.len();
        manifest
            .graphs
            .push(make_split("packed-verify4x8-drafts7-tokens8", 4, 8, 0));
        let narrow_prop_1 = manifest.graphs.len();
        manifest
            .graphs
            .push(make_split("narrow-packed-proposal1x8-drafts7", 1, 1, 7));
        let narrow_ver_1_4 = manifest.graphs.len();
        manifest
            .graphs
            .push(make_split("narrow-packed-verify1x8-drafts7-tokens4", 1, 4, 0));
        let narrow_ver_1_8 = manifest.graphs.len();
        manifest
            .graphs
            .push(make_split("narrow-packed-verify1x8-drafts7-tokens8", 1, 8, 0));
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 2,
            },
        )
        .unwrap();

        let wide1 = catalog.split_ladder(false, 1, 8, 7).expect("wide B=1 ladder");
        assert_eq!(wide1.proposal_graph, wide_prop_1);
        assert_eq!(
            wide1
                .verifiers
                .iter()
                .map(|v| (v.graph_index, v.packed_token_capacity))
                .collect::<Vec<_>>(),
            vec![(wide_ver_1_2, 2), (wide_ver_1_8, 8)]
        );
        let wide4 = catalog.split_ladder(false, 4, 8, 7).expect("wide B=4 ladder");
        assert_eq!(wide4.proposal_graph, wide_prop_4);
        assert_eq!(wide4.verifiers[0].graph_index, wide_ver_4_8);

        let narrow1 = catalog.split_ladder(true, 1, 8, 7).expect("narrow B=1 ladder");
        assert_eq!(narrow1.proposal_graph, narrow_prop_1);
        assert_eq!(
            narrow1
                .verifiers
                .iter()
                .map(|v| (v.graph_index, v.packed_token_capacity))
                .collect::<Vec<_>>(),
            vec![(narrow_ver_1_4, 4), (narrow_ver_1_8, 8)]
        );
        assert!(catalog.split_ladder(true, 4, 8, 7).is_none());

        // Rank 0 offers split decode (1 lane), Rank 1 offers width-one decode (3 lanes),
        // Ranks 2..3 idle -> elects wide B=4 SplitSpeculative with ranks 0 and 1 active.
        let proposals = vec![
            DpEpRankProposal {
                split_decode: Some(SplitDecodeProposal {
                    lanes: 1,
                    width: 8,
                    drafts: 7,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                decode: Some(DecodeProposal {
                    graph_index: 8, // speculative4x1
                    lanes: 3,
                }),
                ..Default::default()
            },
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
        ];
        assert_eq!(
            decide_dp_ep_wave(&catalog, &proposals, false),
            DpEpWaveDecision::SplitSpeculative {
                batch_capacity: 4,
                token_capacity: 8,
                draft_tokens: 7,
                proposal_graph: wide_prop_4,
                active_ranks: vec![true, true, false, false],
            }
        );

        // FullMainOnly prefill + split decode: when the prefill owner has no decode work of its
        // own, HeteroSplit pairs the prefill with full-width SplitVerify on wave 0 without
        // degrading sibling decode; when the prefill owner also has ready decode, wave 0 runs
        // SplitSpeculative (1:1 alternation with HeteroSplit); and MAX_DECODE_WAIT_WAVES always
        // yields immediately to SplitSpeculative.
        let hetero_props = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 2, // terminal_prefill256
                    lanes: 1,
                    work_tokens: 256,
                    packed: false,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                split_decode: Some(SplitDecodeProposal {
                    lanes: 1,
                    width: 8,
                    drafts: 7,
                }),
                width_one_decode: Some(DecodeProposal {
                    graph_index: 7, // speculative1x1
                    lanes: 1,
                }),
                decode_wait_waves: 0,
                ..Default::default()
            },
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
        ];
        let expected_split = DpEpWaveDecision::SplitSpeculative {
            batch_capacity: 1,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: wide_prop_1,
            active_ranks: vec![false, true, false, false],
        };
        let expected_hetero_split = DpEpWaveDecision::HeteroSplit {
            batch_capacity: 1,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: wide_prop_1,
            actions: vec![
                DpEpRankAction::Prefill {
                    graph_index: 2,
                    packed: false,
                },
                DpEpRankAction::SplitVerify { verify_budget: 8 },
                DpEpRankAction::ZeroLive { graph_index: 7 },
                DpEpRankAction::ZeroLive { graph_index: 7 },
            ],
        };
        assert_eq!(
            decide_dp_ep_wave(&catalog, &hetero_props, false),
            expected_hetero_split
        );
        // When Rank 0 also holds ready split decode, wave 0 (pf_wait=0) runs SplitSpeculative
        // so both ranks decode, then wave 1 (pf_wait=1) overlaps via HeteroSplit.
        let mut both_decoding = hetero_props.clone();
        both_decoding[0].split_decode = Some(SplitDecodeProposal {
            lanes: 1,
            width: 8,
            drafts: 7,
        });
        assert_eq!(
            decide_dp_ep_wave(&catalog, &both_decoding, false),
            DpEpWaveDecision::SplitSpeculative {
                batch_capacity: 1,
                token_capacity: 8,
                draft_tokens: 7,
                proposal_graph: wide_prop_1,
                active_ranks: vec![true, true, false, false],
            }
        );
        both_decoding[0].prefill_wait_waves = 1;
        assert_eq!(
            decide_dp_ep_wave(&catalog, &both_decoding, false),
            expected_hetero_split
        );
        let mut starved_split = hetero_props;
        starved_split[1].decode_wait_waves = MAX_DECODE_WAIT_WAVES;
        assert_eq!(
            decide_dp_ep_wave(&catalog, &starved_split, false),
            expected_split
        );
    }

    #[test]
    fn underfilled_short_suffix_prefills_coalesce_with_bounded_wait_and_exact_exemptions() {
        let mut manifest = dp_ep_manifest();
        // Add a realistic packed prefill ladder (min shape = 4x512) plus a 16-lane split ladder.
        manifest.graphs.push(graph(
            "terminal_packed_prefill4x512",
            GraphKind::TerminalPrefill,
            4,
            512,
            512,
            0,
        ));
        manifest.graphs.push(graph(
            "terminal_packed_prefill8x1024",
            GraphKind::TerminalPrefill,
            8,
            1024,
            1024,
            0,
        ));
        let make_split = |name: &str, b: usize, p: usize, conf: usize| {
            let mut g = graph(name, GraphKind::Speculative, b, 8, p, 7);
            g.confidence_width = conf;
            g
        };
        manifest
            .graphs
            .push(make_split("packed-proposal16x8-drafts7", 16, 16, 7));
        manifest
            .graphs
            .push(make_split("packed-verify16x8-drafts7-tokens47", 16, 47, 0));
        manifest
            .graphs
            .push(make_split("packed-verify16x8-drafts7-tokens128", 16, 128, 0));
        let parallelism = ParallelismContract::DpEp {
            world_size: 4,
            ep_hetero_recv_tokens: 8192,
            ep_max_local_tokens: 4096,
            dp_ep_narrow_max_fleet_concurrency: 0,
        };
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        let catalog = DpEpCatalog::from_manifest(&manifest, parallelism).unwrap();
        assert_eq!(
            catalog.min_packed_prefill_shape(CollectiveClass::FullMainOnly),
            Some((4, 256))
        );
        // Remove the smaller 4x256 fixture graph from a second catalog so we test against 4x512 directly.
        let mut manifest_512 = manifest.clone();
        manifest_512
            .graphs
            .retain(|g| !(g.kind == GraphKind::TerminalPrefill && g.packed_token_capacity == 256));
        for (i, g) in manifest_512.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        let catalog = DpEpCatalog::from_manifest(&manifest_512, parallelism).unwrap();
        assert_eq!(
            catalog.min_packed_prefill_shape(CollectiveClass::FullMainOnly),
            Some((4, 512))
        );
        let pf128 = catalog
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::TerminalPrefill && !g.packed_prefill && g.token_capacity == 256)
            .unwrap();
        let pf4x512 = catalog
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::TerminalPrefill && g.packed_prefill && g.batch_capacity == 4 && g.packed_token_capacity == 512)
            .unwrap();

        let make_props = |lanes: usize, work_tokens: usize, packed: bool, pf_graph: usize, r0_decode: usize, pf_wait: usize| {
            let mut props: Vec<DpEpRankProposal> = (0..4)
                .map(|r| DpEpRankProposal {
                    split_decode: (r > 0 || r0_decode > 0).then_some(SplitDecodeProposal {
                        lanes: if r == 0 { r0_decode } else { 16 },
                        width: 8,
                        drafts: 7,
                    }),
                    ..Default::default()
                })
                .collect();
            props[0].prefill = Some(PrefillProposal {
                graph_index: pf_graph,
                lanes,
                work_tokens,
                packed,
            });
            props[0].prefill_wait_waves = pf_wait;
            props
        };

        // 1. Under-filled 1-lane short suffix (31 tok <= 256) on a busy decoding rank (16 >= 4):
        //    stays on SplitSpeculative for wait 0..MAX_UNDERFILLED_PREFILL_WAIT_WAVES-1,
        //    then launches HeteroSplit deterministically at MAX_UNDERFILLED_PREFILL_WAIT_WAVES.
        for wait in 0..MAX_UNDERFILLED_PREFILL_WAIT_WAVES {
            let props = make_props(1, 31, false, pf128, 16, wait);
            assert!(
                matches!(
                    decide_dp_ep_wave(&catalog, &props, false),
                    DpEpWaveDecision::SplitSpeculative { .. }
                ),
                "wait={wait} should coalesce short suffix behind full-fleet decode"
            );
        }
        let at_cap = make_props(1, 31, false, pf128, 16, MAX_UNDERFILLED_PREFILL_WAIT_WAVES);
        assert!(matches!(
            decide_dp_ep_wave(&catalog, &at_cap, false),
            DpEpWaveDecision::HeteroSplit { .. }
        ));

        // 2. MAX_DECODE_WAIT_WAVES still strictly preempts under-filled prefill even at cap.
        let mut starved_decode = at_cap;
        starved_decode[1].decode_wait_waves = MAX_DECODE_WAIT_WAVES;
        assert!(matches!(
            decide_dp_ep_wave(&catalog, &starved_decode, false),
            DpEpWaveDecision::SplitSpeculative { .. }
        ));

        // 3. Full packed batch (4 lanes == min_batch) launches immediately at wait=1.
        let full_packed = make_props(4, 124, true, pf4x512, 16, 1);
        assert!(matches!(
            decide_dp_ep_wave(&catalog, &full_packed, false),
            DpEpWaveDecision::HeteroSplit { .. }
        ));

        // 4. Cold/longer prompt (> min_tokens / 2 = 256) launches immediately at wait=1.
        let longer_prompt = make_props(1, 257, false, pf128, 16, 1);
        assert!(matches!(
            decide_dp_ep_wave(&catalog, &longer_prompt, false),
            DpEpWaveDecision::HeteroSplit { .. }
        ));

        // 5. Low concurrency (decode_lanes = 3 < min_batch = 4) launches immediately at wait=1.
        let low_conc = make_props(1, 31, false, pf128, 3, 1);
        assert!(matches!(
            decide_dp_ep_wave(&catalog, &low_conc, false),
            DpEpWaveDecision::HeteroSplit { .. }
        ));

        // 6. Prefill owner with no decode work launches immediately at wait=0.
        let no_decode_owner = make_props(1, 31, false, pf128, 0, 0);
        assert!(matches!(
            decide_dp_ep_wave(&catalog, &no_decode_owner, false),
            DpEpWaveDecision::HeteroSplit { .. }
        ));

        // 7. Bypass-starved rank launches immediately at wait=1.
        let mut bypass_starved = make_props(1, 31, false, pf128, 16, 1);
        bypass_starved[0].prefill_bypass_waves = MAX_PREFILL_BYPASS_WAVES;
        assert!(matches!(
            decide_dp_ep_wave(&catalog, &bypass_starved, false),
            DpEpWaveDecision::HeteroSplit { .. }
        ));

        // 8. Catalog without packed prefill graphs keeps normal wait=1 behavior.
        let mut no_packed_manifest = manifest_512;
        no_packed_manifest
            .graphs
            .retain(|g| !(g.kind.is_prefill() && g.batch_capacity >= 2 && g.packed_token_capacity > 0));
        for (i, g) in no_packed_manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        let no_packed_catalog = DpEpCatalog::from_manifest(&no_packed_manifest, parallelism).unwrap();
        assert_eq!(
            no_packed_catalog.min_packed_prefill_shape(CollectiveClass::FullMainOnly),
            None
        );
        let no_packed_pf128 = no_packed_catalog
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::TerminalPrefill && g.token_capacity == 256)
            .unwrap();
        let no_packed_props = make_props(1, 31, false, no_packed_pf128, 16, 1);
        assert!(matches!(
            decide_dp_ep_wave(&no_packed_catalog, &no_packed_props, false),
            DpEpWaveDecision::HeteroSplit { .. }
        ));
    }

    #[test]
    fn full_fleet_prefill_uses_one_to_one_cadence_and_preserves_coalescing_and_fairness() {
        let mut manifest = dp_ep_manifest();
        manifest.graphs.retain(|g| {
            !(g.kind == GraphKind::TerminalPrefill && g.packed_token_capacity == 256)
        });
        manifest.graphs.push(graph(
            "terminal_packed_prefill4x512",
            GraphKind::TerminalPrefill,
            4,
            512,
            512,
            0,
        ));
        manifest.graphs.push(graph(
            "terminal_packed_prefill8x1024",
            GraphKind::TerminalPrefill,
            8,
            1024,
            1024,
            0,
        ));
        manifest.graphs.push(graph(
            "terminal_packed_prefill16x2048",
            GraphKind::TerminalPrefill,
            16,
            2048,
            2048,
            0,
        ));
        let make_split = |name: &str, b: usize, p: usize, conf: usize| {
            let mut g = graph(name, GraphKind::Speculative, b, 8, p, 7);
            g.confidence_width = conf;
            g
        };
        manifest
            .graphs
            .push(make_split("packed-proposal16x8-drafts7", 16, 16, 7));
        manifest
            .graphs
            .push(make_split("packed-verify16x8-drafts7-tokens128", 16, 128, 0));
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        let parallelism = ParallelismContract::DpEp {
            world_size: 4,
            ep_hetero_recv_tokens: 4096,
            ep_max_local_tokens: 4096,
            dp_ep_narrow_max_fleet_concurrency: 0,
        };
        let catalog = DpEpCatalog::from_manifest(&manifest, parallelism).unwrap();
        let pf256 = catalog
            .graphs
            .iter()
            .position(|g| {
                g.kind == GraphKind::TerminalPrefill && !g.packed_prefill && g.token_capacity == 256
            })
            .unwrap();
        let pf4x512 = catalog
            .graphs
            .iter()
            .position(|g| {
                g.kind == GraphKind::TerminalPrefill
                    && g.packed_prefill
                    && g.batch_capacity == 4
                    && g.packed_token_capacity == 512
            })
            .unwrap();
        let pf8x1024 = catalog
            .graphs
            .iter()
            .position(|g| {
                g.kind == GraphKind::TerminalPrefill
                    && g.packed_prefill
                    && g.batch_capacity == 8
                    && g.packed_token_capacity == 1024
            })
            .unwrap();
        let pf16x2048 = catalog
            .graphs
            .iter()
            .position(|g| {
                g.kind == GraphKind::TerminalPrefill
                    && g.packed_prefill
                    && g.batch_capacity == 16
                    && g.packed_token_capacity == 2048
            })
            .unwrap();
        let enc4096 = catalog
            .graphs
            .iter()
            .position(|g| {
                g.kind == GraphKind::Prefill
                    && !g.packed_prefill
                    && g.collective_class == CollectiveClass::EncoderOnly
                    && g.token_capacity == 4096
            })
            .unwrap();

        // 1. Homogeneous full-fleet packed prefill sustains strict 1:1 alternation with
        //    SplitSpeculative (never falling back to 1:2) and honors MAX_DECODE_WAIT_WAVES.
        let mut pf_wait = 0usize;
        let mut dec_wait = 0usize;
        let mut prefill_waves = 0usize;
        let mut decode_waves = 0usize;
        for _ in 0..20 {
            let props: Vec<DpEpRankProposal> = (0..4)
                .map(|_| DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: pf8x1024,
                        lanes: 8,
                        work_tokens: 248,
                        packed: true,
                    }),
                    split_decode: Some(SplitDecodeProposal {
                        lanes: 16,
                        width: 8,
                        drafts: 7,
                    }),
                    prefill_wait_waves: pf_wait,
                    decode_wait_waves: dec_wait,
                    ..Default::default()
                })
                .collect();
            match decide_dp_ep_wave(&catalog, &props, false) {
                DpEpWaveDecision::Homogeneous { graph_index } if graph_index == pf8x1024 => {
                    prefill_waves += 1;
                    pf_wait = 0;
                    dec_wait += 1;
                }
                DpEpWaveDecision::SplitSpeculative { .. } => {
                    decode_waves += 1;
                    pf_wait += 1;
                    dec_wait = 0;
                }
                other => panic!("unexpected full-fleet homogeneous decision: {other:?}"),
            }
        }
        assert_eq!(prefill_waves, 10);
        assert_eq!(decode_waves, 10);

        // Decode starvation guard strictly preempts even full-fleet packed prefill.
        let starved_decode: Vec<DpEpRankProposal> = (0..4)
            .map(|_| DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: pf8x1024,
                    lanes: 8,
                    work_tokens: 248,
                    packed: true,
                }),
                split_decode: Some(SplitDecodeProposal {
                    lanes: 16,
                    width: 8,
                    drafts: 7,
                }),
                prefill_wait_waves: MAX_PREFILL_WAIT_WAVES,
                decode_wait_waves: MAX_DECODE_WAIT_WAVES,
                ..Default::default()
            })
            .collect();
        assert!(matches!(
            decide_dp_ep_wave(&catalog, &starved_decode, false),
            DpEpWaveDecision::SplitSpeculative { .. }
        ));

        // 2a. Heterogeneous full-fleet packed prefill (all 4 ranks execute Prefill with
        //     unsaturated narrower peers `lanes = 3 < 4` so homogenization does not trigger)
        //     keeps `Hetero` and uses 1:1 cadence (launches at wait=1).
        let hetero_full: Vec<DpEpRankProposal> = (0..4)
            .map(|r| DpEpRankProposal {
                prefill: Some(if r < 2 {
                    PrefillProposal {
                        graph_index: pf8x1024,
                        lanes: 8,
                        work_tokens: 248,
                        packed: true,
                    }
                } else {
                    PrefillProposal {
                        graph_index: pf4x512,
                        lanes: 3,
                        work_tokens: 93,
                        packed: true,
                    }
                }),
                split_decode: Some(SplitDecodeProposal {
                    lanes: 16,
                    width: 8,
                    drafts: 7,
                }),
                prefill_wait_waves: 1,
                ..Default::default()
            })
            .collect();
        assert!(matches!(
            decide_dp_ep_wave(&catalog, &hetero_full, false),
            DpEpWaveDecision::Hetero { ref actions, .. }
                if actions.iter().all(|a| matches!(a, DpEpRankAction::Prefill { .. }))
        ));

        // 2b. When narrower packed peers are capacity-saturated (`lanes == 4 == batch_capacity`),
        //     full-fleet packed homogenization promotes to `Homogeneous { pf8x1024 }` and still
        //     uses 1:1 cadence (launches at wait=1).
        let saturated_full: Vec<DpEpRankProposal> = (0..4)
            .map(|r| DpEpRankProposal {
                prefill: Some(if r < 2 {
                    PrefillProposal {
                        graph_index: pf8x1024,
                        lanes: 8,
                        work_tokens: 248,
                        packed: true,
                    }
                } else {
                    PrefillProposal {
                        graph_index: pf4x512,
                        lanes: 4,
                        work_tokens: 124,
                        packed: true,
                    }
                }),
                split_decode: Some(SplitDecodeProposal {
                    lanes: 16,
                    width: 8,
                    drafts: 7,
                }),
                prefill_wait_waves: 1,
                ..Default::default()
            })
            .collect();
        assert_eq!(
            decide_dp_ep_wave(&catalog, &saturated_full, false),
            DpEpWaveDecision::Homogeneous {
                graph_index: pf8x1024,
            }
        );

        // 3. Homogeneous rescue over ep_hetero_recv_tokens (3x 16x2048 @ 1600 tok + 1x 8x1024
        //    @ 400 tok -> total 5200 > 4096) still keeps all 4 ranks live on FullMainOnly packed
        //    prefill and launches at wait=1.
        let rescue_full: Vec<DpEpRankProposal> = (0..4)
            .map(|r| DpEpRankProposal {
                prefill: Some(if r < 3 {
                    PrefillProposal {
                        graph_index: pf16x2048,
                        lanes: 16,
                        work_tokens: 1600,
                        packed: true,
                    }
                } else {
                    PrefillProposal {
                        graph_index: pf8x1024,
                        lanes: 8,
                        work_tokens: 400,
                        packed: true,
                    }
                }),
                split_decode: Some(SplitDecodeProposal {
                    lanes: 16,
                    width: 8,
                    drafts: 7,
                }),
                prefill_wait_waves: 1,
                ..Default::default()
            })
            .collect();
        assert_eq!(
            decide_dp_ep_wave(&catalog, &rescue_full, false),
            DpEpWaveDecision::Homogeneous {
                graph_index: pf16x2048,
            }
        );

        // 4. Full-fleet prefill where one rank has no decode work launches at wait=0 while
        //    still yielding to decode when decode_wait_waves == MAX_DECODE_WAIT_WAVES.
        let mut lacking_decode: Vec<DpEpRankProposal> = (0..4)
            .map(|r| DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: pf8x1024,
                    lanes: 8,
                    work_tokens: 248,
                    packed: true,
                }),
                split_decode: (r > 0).then_some(SplitDecodeProposal {
                    lanes: 16,
                    width: 8,
                    drafts: 7,
                }),
                prefill_wait_waves: 0,
                ..Default::default()
            })
            .collect();
        assert_eq!(
            decide_dp_ep_wave(&catalog, &lacking_decode, false),
            DpEpWaveDecision::Homogeneous {
                graph_index: pf8x1024,
            }
        );
        lacking_decode[1].decode_wait_waves = MAX_DECODE_WAIT_WAVES;
        assert!(matches!(
            decide_dp_ep_wave(&catalog, &lacking_decode, false),
            DpEpWaveDecision::SplitSpeculative { .. }
        ));

        // 5. All 4 ranks holding under-filled short suffixes (1 lane, 31 tok) on busy decoding
        //    ranks still coalesce up to MAX_UNDERFILLED_PREFILL_WAIT_WAVES.
        for wait in 0..MAX_UNDERFILLED_PREFILL_WAIT_WAVES {
            let underfilled_all: Vec<DpEpRankProposal> = (0..4)
                .map(|_| DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: pf256,
                        lanes: 1,
                        work_tokens: 31,
                        packed: false,
                    }),
                    split_decode: Some(SplitDecodeProposal {
                        lanes: 16,
                        width: 8,
                        drafts: 7,
                    }),
                    prefill_wait_waves: wait,
                    ..Default::default()
                })
                .collect();
            assert!(
                matches!(
                    decide_dp_ep_wave(&catalog, &underfilled_all, false),
                    DpEpWaveDecision::SplitSpeculative { .. }
                ),
                "wait={wait} underfilled short suffix across all ranks must still coalesce"
            );
        }
        let underfilled_at_cap: Vec<DpEpRankProposal> = (0..4)
            .map(|_| DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: pf256,
                    lanes: 1,
                    work_tokens: 31,
                    packed: false,
                }),
                split_decode: Some(SplitDecodeProposal {
                    lanes: 16,
                    width: 8,
                    drafts: 7,
                }),
                prefill_wait_waves: MAX_UNDERFILLED_PREFILL_WAIT_WAVES,
                ..Default::default()
            })
            .collect();
        assert_eq!(
            decide_dp_ep_wave(&catalog, &underfilled_at_cap, false),
            DpEpWaveDecision::Homogeneous { graph_index: pf256 }
        );

        // 6. Partial-fleet EncoderOnly prefill (rank 3 has no prefill -> ZeroLive) keeps the
        //    2:1 decode-prioritized gate (waits until MAX_PREFILL_WAIT_WAVES).
        let partial_encoder = |wait: usize| -> Vec<DpEpRankProposal> {
            (0..4)
                .map(|r| DpEpRankProposal {
                    prefill: (r < 3).then_some(PrefillProposal {
                        graph_index: enc4096,
                        lanes: 1,
                        work_tokens: 2048,
                        packed: false,
                    }),
                    split_decode: Some(SplitDecodeProposal {
                        lanes: 16,
                        width: 8,
                        drafts: 7,
                    }),
                    prefill_wait_waves: wait,
                    ..Default::default()
                })
                .collect()
        };
        assert!(matches!(
            decide_dp_ep_wave(&catalog, &partial_encoder(1), false),
            DpEpWaveDecision::SplitSpeculative { .. }
        ));
        assert_eq!(
            decide_dp_ep_wave(&catalog, &partial_encoder(MAX_PREFILL_WAIT_WAVES), false),
            DpEpWaveDecision::Homogeneous {
                graph_index: enc4096,
            }
        );
    }

    #[test]
    fn midpoint_barriers_agree_max_demand_broadcast_narrow_reject_duplicates_and_abort() {
        let mut manifest = dp_ep_manifest();
        let make_split = |name: &str, b: usize, p: usize, conf: usize| {
            let mut g = graph(name, GraphKind::Speculative, b, 8, p, 7);
            g.confidence_width = conf;
            g
        };
        manifest
            .graphs
            .push(make_split("packed-proposal1x8-drafts7", 1, 1, 7));
        manifest
            .graphs
            .push(make_split("packed-verify1x8-drafts7-tokens2", 1, 2, 0));
        manifest
            .graphs
            .push(make_split("packed-verify1x8-drafts7-tokens4", 1, 4, 0));
        manifest
            .graphs
            .push(make_split("packed-verify1x8-drafts7-tokens8", 1, 8, 0));
        manifest
            .graphs
            .push(make_split("narrow-packed-proposal1x8-drafts7", 1, 1, 7));
        manifest
            .graphs
            .push(make_split("narrow-packed-verify1x8-drafts7-tokens2", 1, 2, 0));
        manifest
            .graphs
            .push(make_split("narrow-packed-verify1x8-drafts7-tokens4", 1, 4, 0));
        manifest
            .graphs
            .push(make_split("narrow-packed-verify1x8-drafts7-tokens8", 1, 8, 0));
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 2,
            },
        )
        .unwrap();
        let wide_ladder = catalog.split_ladder(false, 1, 8, 7).unwrap().clone();
        let narrow_ladder = catalog.split_ladder(true, 1, 8, 7).unwrap().clone();

        // 1a. Wide midpoint barrier (hetero eligible): each active rank keeps its tightest
        //     verifier while idle rank 2 runs `zero_live_full_main` (`speculative1x1`).
        let coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
        let v2 = wide_ladder.verifiers[0];
        let v4 = wide_ladder.verifiers[1];
        let v8 = wide_ladder.verifiers[2];
        let zero_idx = catalog.zero_live_full_main.unwrap();
        let choices = [Some(v2), Some(v8), None, Some(v4)];
        let handles: Vec<_> = (0..4)
            .map(|r| {
                let c = coord.clone();
                let l = wide_ladder.clone();
                let ch = choices[r];
                std::thread::spawn(move || c.agree_split_verify(r, &l, ch).unwrap())
            })
            .collect();
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(
            results,
            vec![
                DpEpSplitVerifyAction::Verify(v2),
                DpEpSplitVerifyAction::Verify(v8),
                DpEpSplitVerifyAction::ZeroLive {
                    graph_index: zero_idx
                },
                DpEpSplitVerifyAction::Verify(v4),
            ]
        );

        // 1b. Wide midpoint barrier enables hetero verification with default 4096 strip cap
        //     when `ep_hetero_recv_tokens > 0` and `ep_max_local_tokens == 0`, and fails closed
        //     to homogeneous max-demand verifier when `ep_hetero_recv_tokens == 0`.
        let default_strip_catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 0,
                dp_ep_narrow_max_fleet_concurrency: 2,
            },
        )
        .unwrap();
        let default_coord = Arc::new(DpEpCoordinator::new(default_strip_catalog));
        let handles: Vec<_> = (0..4)
            .map(|r| {
                let c = default_coord.clone();
                let l = wide_ladder.clone();
                let ch = choices[r];
                std::thread::spawn(move || c.agree_split_verify(r, &l, ch).unwrap())
            })
            .collect();
        let default_results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(default_results, results);

        let homo_catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 0,
                ep_max_local_tokens: 0,
                dp_ep_narrow_max_fleet_concurrency: 2,
            },
        )
        .unwrap();
        let homo_coord = Arc::new(DpEpCoordinator::new(homo_catalog));
        let handles: Vec<_> = (0..4)
            .map(|r| {
                let c = homo_coord.clone();
                let l = wide_ladder.clone();
                let ch = choices[r];
                std::thread::spawn(move || c.agree_split_verify(r, &l, ch).unwrap())
            })
            .collect();
        let homo_results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(
            homo_results,
            vec![
                DpEpSplitVerifyAction::Verify(v8),
                DpEpSplitVerifyAction::Verify(v8),
                DpEpSplitVerifyAction::ZeroLive {
                    graph_index: v8.graph_index
                },
                DpEpSplitVerifyAction::Verify(v8),
            ]
        );

        // 1c. Wide midpoint barrier charges 0 live tokens for ZeroLive idle rank 2:
        //     2 + 8 + 0 + 4 = 14 fits inside `ep_hetero_recv_tokens = 14`, while 10 fails closed
        //     to homogeneous max-demand verifier.
        let exact_catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 14,
                ep_max_local_tokens: 1024,
                dp_ep_narrow_max_fleet_concurrency: 2,
            },
        )
        .unwrap();
        let exact_coord = Arc::new(DpEpCoordinator::new(exact_catalog));
        let handles: Vec<_> = (0..4)
            .map(|r| {
                let c = exact_coord.clone();
                let l = wide_ladder.clone();
                let ch = choices[r];
                std::thread::spawn(move || c.agree_split_verify(r, &l, ch).unwrap())
            })
            .collect();
        let exact_results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(exact_results, results);

        let tight_catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 10,
                ep_max_local_tokens: 1024,
                dp_ep_narrow_max_fleet_concurrency: 2,
            },
        )
        .unwrap();
        let tight_coord = Arc::new(DpEpCoordinator::new(tight_catalog));
        let handles: Vec<_> = (0..4)
            .map(|r| {
                let c = tight_coord.clone();
                let l = wide_ladder.clone();
                let ch = choices[r];
                std::thread::spawn(move || c.agree_split_verify(r, &l, ch).unwrap())
            })
            .collect();
        let tight_results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(
            tight_results,
            vec![
                DpEpSplitVerifyAction::Verify(v8),
                DpEpSplitVerifyAction::Verify(v8),
                DpEpSplitVerifyAction::ZeroLive {
                    graph_index: v8.graph_index
                },
                DpEpSplitVerifyAction::Verify(v8),
            ]
        );

        // 2. Narrow midpoint barrier broadcasts rank 0's chosen verifier, lane_tokens, confidence,
        //    and packed_grammar_drafts identically to all 4 ranks.
        let chosen = narrow_ladder.verifiers[1];
        assert_eq!(chosen.packed_token_capacity, 4);
        let bundle = NarrowSplitVerifyAgreement {
            entry: chosen,
            lane_tokens: vec![4],
            confidence: vec![vec![0.9; 7]],
            packed_grammar_drafts: Some(vec![vec![10, 11, 12, 13, 14, 15, 16]]),
        };
        let handles: Vec<_> = (0..4)
            .map(|r| {
                let c = coord.clone();
                let l = narrow_ladder.clone();
                let b = (r == 0).then(|| bundle.clone());
                std::thread::spawn(move || c.agree_narrow_split_verify(r, &l, b).unwrap())
            })
            .collect();
        for h in handles {
            assert_eq!(h.join().unwrap(), bundle);
        }

        // 3. Duplicate rank arrival rejected on BOTH Wide and Narrow midpoint barriers.
        {
            let c1 = Arc::new(DpEpCoordinator::new(catalog.clone()));
            let c1_bg = c1.clone();
            let wl = wide_ladder.clone();
            let t0 = std::thread::spawn(move || c1_bg.agree_split_verify(0, &wl, Some(v2)));
            while c1.state.lock().unwrap().midpoint_arrived < 1 {
                std::thread::yield_now();
            }
            assert!(c1.agree_split_verify(0, &wide_ladder, Some(v2)).is_err());
            c1.abort("cleanup".into());
            assert!(t0.join().unwrap().is_err());
        }
        {
            let c2 = Arc::new(DpEpCoordinator::new(catalog.clone()));
            let c2_bg = c2.clone();
            let nl = narrow_ladder.clone();
            let b = bundle.clone();
            let t0 = std::thread::spawn(move || {
                c2_bg.agree_narrow_split_verify(0, &nl, Some(b))
            });
            while c2.state.lock().unwrap().midpoint_arrived < 1 {
                std::thread::yield_now();
            }
            assert!(
                c2.agree_narrow_split_verify(0, &narrow_ladder, Some(bundle.clone()))
                    .is_err()
            );
            c2.abort("cleanup".into());
            assert!(t0.join().unwrap().is_err());
        }

        // 4. Invalid rank-0 narrow verifier choice (foreign wide verifier) aborts waiting peers.
        {
            let c3 = Arc::new(DpEpCoordinator::new(catalog.clone()));
            let c3_bg = c3.clone();
            let nl = narrow_ladder.clone();
            let t1 = std::thread::spawn(move || c3_bg.agree_narrow_split_verify(1, &nl, None));
            while c3.state.lock().unwrap().midpoint_arrived < 1 {
                std::thread::yield_now();
            }
            let foreign = NarrowSplitVerifyAgreement {
                entry: wide_ladder.verifiers[0],
                lane_tokens: vec![2],
                confidence: vec![vec![0.9; 7]],
                packed_grammar_drafts: None,
            };
            assert!(
                c3.agree_narrow_split_verify(0, &narrow_ladder, Some(foreign))
                    .is_err()
            );
            assert!(t1.join().unwrap().is_err());
            assert!(c3.is_aborted().is_some());
        }

        // 5. Invalid rank-0 lane_tokens (empty, zero, > batch_capacity, > width) abort waiting peers.
        for bad_lanes in [vec![], vec![0], vec![1, 1], vec![9]] {
            let c_bad = Arc::new(DpEpCoordinator::new(catalog.clone()));
            let c_bad_bg = c_bad.clone();
            let nl = narrow_ladder.clone();
            let t1 = std::thread::spawn(move || c_bad_bg.agree_narrow_split_verify(1, &nl, None));
            while c_bad.state.lock().unwrap().midpoint_arrived < 1 {
                std::thread::yield_now();
            }
            let invalid = NarrowSplitVerifyAgreement {
                entry: chosen,
                lane_tokens: bad_lanes,
                confidence: vec![vec![0.9; 7]],
                packed_grammar_drafts: None,
            };
            assert!(
                c_bad
                    .agree_narrow_split_verify(0, &narrow_ladder, Some(invalid))
                    .is_err()
            );
            assert!(t1.join().unwrap().is_err());
            assert!(c_bad.is_aborted().is_some());
        }

        // 6. Polarity mismatch (non-rank-0 supplying a choice) aborts waiting peers.
        {
            let c4 = Arc::new(DpEpCoordinator::new(catalog));
            let c4_bg = c4.clone();
            let nl = narrow_ladder.clone();
            let b = bundle.clone();
            let t0 = std::thread::spawn(move || {
                c4_bg.agree_narrow_split_verify(0, &nl, Some(b))
            });
            while c4.state.lock().unwrap().midpoint_arrived < 1 {
                std::thread::yield_now();
            }
            assert!(
                c4.agree_narrow_split_verify(1, &narrow_ladder, Some(bundle))
                    .is_err()
            );
            assert!(t0.join().unwrap().is_err());
            assert!(c4.is_aborted().is_some());
        }
    }

    fn split_c512_shaped_catalog(ep_hetero_recv_tokens: usize, ep_max_local_tokens: usize) -> DpEpCatalog {
        let mut manifest = dp_ep_manifest();
        // Add realistic packed prefills (FullMainOnly and EncoderOnly twins) and split ladders.
        manifest.graphs.push(graph(
            "terminal_packed_prefill32x4096",
            GraphKind::TerminalPrefill,
            32,
            4096,
            4096,
            0,
        ));
        manifest.graphs.push(graph(
            "packed_prefill32x4096",
            GraphKind::Prefill,
            32,
            4096,
            4096,
            0,
        ));
        manifest.graphs.push(graph(
            "terminal_prefill3072",
            GraphKind::TerminalPrefill,
            1,
            3072,
            0,
            0,
        ));
        manifest.graphs.push(graph(
            "speculative128x1",
            GraphKind::Speculative,
            128,
            1,
            128,
            0,
        ));
        let make_split = |name: &str, b: usize, p: usize, conf: usize| {
            let mut g = graph(name, GraphKind::Speculative, b, 8, p, 7);
            g.confidence_width = conf;
            g
        };
        // B=16 ladder
        manifest
            .graphs
            .push(make_split("packed-proposal16x8-drafts7", 16, 16, 7));
        for p in [17, 28, 36, 47, 78, 128] {
            manifest.graphs.push(make_split(
                &format!("packed-verify16x8-drafts7-tokens{p}"),
                16,
                p,
                0,
            ));
        }
        // B=128 ladder
        manifest
            .graphs
            .push(make_split("packed-proposal128x8-drafts7", 128, 128, 7));
        for p in [129, 182, 257, 363, 512] {
            manifest.graphs.push(make_split(
                &format!("packed-verify128x8-drafts7-tokens{p}"),
                128,
                p,
                0,
            ));
        }
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens,
                ep_max_local_tokens,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap()
    }

    #[test]
    fn wave_election_live_token_budget_two_pass_and_homogeneous_rescue() {
        // Omitted ep_max_local_tokens (0) with ep_hetero_recv_tokens = 8192 uses the 4096 default.
        let catalog = split_c512_shaped_catalog(8192, 0);
        let packed_fm = catalog
            .graphs
            .iter()
            .position(|g| g.packed_prefill && g.batch_capacity == 32 && g.kind == GraphKind::TerminalPrefill)
            .unwrap();
        let pf_3072 = catalog
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::TerminalPrefill && g.token_capacity == 3072)
            .unwrap();
        let w1_128 = catalog
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Speculative && g.batch_capacity == 128 && g.token_capacity == 1)
            .unwrap();
        let prop_128 = catalog.split_ladder(false, 128, 8, 7).unwrap().proposal_graph;

        // 1. Live-token budgeting: two 32x4096 packed prefills with 2500 live tokens each
        //    (padded capacity sum = 8192) + two B=128 split decoders (512 + 512) = 6024 <= 8192
        //    -> elects HeteroSplit with all 4 ranks live!
        let live_budget_props = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: packed_fm,
                    lanes: 16,
                    work_tokens: 2500,
                    packed: true,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: packed_fm,
                    lanes: 16,
                    work_tokens: 2500,
                    packed: true,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                split_decode: Some(SplitDecodeProposal {
                    lanes: 128,
                    width: 8,
                    drafts: 7,
                }),
                width_one_decode: Some(DecodeProposal {
                    graph_index: w1_128,
                    lanes: 128,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                split_decode: Some(SplitDecodeProposal {
                    lanes: 128,
                    width: 8,
                    drafts: 7,
                }),
                width_one_decode: Some(DecodeProposal {
                    graph_index: w1_128,
                    lanes: 128,
                }),
                ..Default::default()
            },
        ];
        assert_eq!(
            decide_dp_ep_wave(&catalog, &live_budget_props, false),
            DpEpWaveDecision::HeteroSplit {
                batch_capacity: 128,
                token_capacity: 8,
                draft_tokens: 7,
                proposal_graph: prop_128,
                actions: vec![
                    DpEpRankAction::Prefill {
                        graph_index: packed_fm,
                        packed: true,
                    },
                    DpEpRankAction::Prefill {
                        graph_index: packed_fm,
                        packed: true,
                    },
                    DpEpRankAction::SplitVerify { verify_budget: 512 },
                    DpEpRankAction::SplitVerify { verify_budget: 512 },
                ],
            }
        );

        // 2. Homogeneous rescue: 3 ranks all want packed_fm with 3600 live tokens each
        //    (10,800 > 8192). Parking Rank 2 would drop prefill to 7,200 < 10,800, so
        //    homogeneous rescue launches packed_fm across all 3 ranks in one wave.
        let burst_props = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: packed_fm,
                    lanes: 20,
                    work_tokens: 3600,
                    packed: true,
                }),
                prefill_wait_waves: MAX_PREFILL_WAIT_WAVES,
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: packed_fm,
                    lanes: 20,
                    work_tokens: 3600,
                    packed: true,
                }),
                prefill_wait_waves: MAX_PREFILL_WAIT_WAVES,
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: packed_fm,
                    lanes: 20,
                    work_tokens: 3600,
                    packed: true,
                }),
                prefill_wait_waves: MAX_PREFILL_WAIT_WAVES,
                ..Default::default()
            },
            DpEpRankProposal {
                split_decode: Some(SplitDecodeProposal {
                    lanes: 128,
                    width: 8,
                    drafts: 7,
                }),
                ..Default::default()
            },
        ];
        assert_eq!(
            decide_dp_ep_wave(&catalog, &burst_props, false),
            DpEpWaveDecision::Homogeneous {
                graph_index: packed_fm
            }
        );

        // 3. No false rescue when hetero clears MORE prefill than homogeneous:
        //    Rank 0 (packed_fm, 4096) + Rank 1 (pf_3072, 3000) = 7096 >= homog(4096 + 2000 = 6096),
        //    plus Ranks 2 and 3 ride as SplitVerify (512 + 512 = 1024; total = 8120 <= 8192).
        let mixed_no_rescue = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: packed_fm,
                    lanes: 24,
                    work_tokens: 4096,
                    packed: true,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: pf_3072,
                    lanes: 1,
                    work_tokens: 3000,
                    packed: false,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: packed_fm,
                    lanes: 10,
                    work_tokens: 2000,
                    packed: true,
                }),
                split_decode: Some(SplitDecodeProposal {
                    lanes: 128,
                    width: 8,
                    drafts: 7,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                split_decode: Some(SplitDecodeProposal {
                    lanes: 128,
                    width: 8,
                    drafts: 7,
                }),
                ..Default::default()
            },
        ];
        assert_eq!(
            decide_dp_ep_wave(&catalog, &mixed_no_rescue, false),
            DpEpWaveDecision::HeteroSplit {
                batch_capacity: 128,
                token_capacity: 8,
                draft_tokens: 7,
                proposal_graph: prop_128,
                actions: vec![
                    DpEpRankAction::Prefill {
                        graph_index: packed_fm,
                        packed: true,
                    },
                    DpEpRankAction::Prefill {
                        graph_index: pf_3072,
                        packed: false,
                    },
                    DpEpRankAction::SplitVerify { verify_budget: 512 },
                    DpEpRankAction::SplitVerify { verify_budget: 512 },
                ],
            }
        );

        // 4. ZeroLive idle ranks charge 0 live tokens: 4096 + 256 + 0 + 0 = 4352 fits
        //    strictly inside ep_hetero_recv_tokens = 4352.
        let exact_zero = split_c512_shaped_catalog(4352, 0);
        let zero_props = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: packed_fm,
                    lanes: 16,
                    work_tokens: 4096,
                    packed: true,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 2, // terminal_prefill256
                    lanes: 1,
                    work_tokens: 256,
                    packed: false,
                }),
                ..Default::default()
            },
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
        ];
        assert_eq!(
            decide_dp_ep_wave(&exact_zero, &zero_props, false),
            DpEpWaveDecision::Hetero {
                class: CollectiveClass::FullMainOnly,
                actions: vec![
                    DpEpRankAction::Prefill {
                        graph_index: packed_fm,
                        packed: true,
                    },
                    DpEpRankAction::Prefill {
                        graph_index: 2,
                        packed: false,
                    },
                    DpEpRankAction::ZeroLive { graph_index: 7 },
                    DpEpRankAction::ZeroLive { graph_index: 7 },
                ],
            }
        );
    }

    #[test]
    fn wave_election_hetero_split_fair_verify_budget_fallback_and_cadence() {
        let catalog = split_c512_shaped_catalog(8192, 0);
        let packed_fm = catalog
            .graphs
            .iter()
            .position(|g| g.packed_prefill && g.batch_capacity == 32 && g.kind == GraphKind::TerminalPrefill)
            .unwrap();
        let w1_128 = catalog
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Speculative && g.batch_capacity == 128 && g.token_capacity == 1)
            .unwrap();
        let prop_16 = catalog.split_ladder(false, 16, 8, 7).unwrap().proposal_graph;
        let prop_128 = catalog.split_ladder(false, 128, 8, 7).unwrap().proposal_graph;

        // 1. Fair water-filling under tight remaining budget: 3800 + 3800 = 7600 leaves 592
        //    for two B=128 split riders -> snaps evenly to [257, 257] (514 <= 592).
        let tight_split = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: packed_fm,
                    lanes: 16,
                    work_tokens: 3800,
                    packed: true,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: packed_fm,
                    lanes: 16,
                    work_tokens: 3800,
                    packed: true,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                split_decode: Some(SplitDecodeProposal {
                    lanes: 128,
                    width: 8,
                    drafts: 7,
                }),
                width_one_decode: Some(DecodeProposal {
                    graph_index: w1_128,
                    lanes: 128,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                split_decode: Some(SplitDecodeProposal {
                    lanes: 128,
                    width: 8,
                    drafts: 7,
                }),
                width_one_decode: Some(DecodeProposal {
                    graph_index: w1_128,
                    lanes: 128,
                }),
                ..Default::default()
            },
        ];
        assert_eq!(
            decide_dp_ep_wave(&catalog, &tight_split, false),
            DpEpWaveDecision::HeteroSplit {
                batch_capacity: 128,
                token_capacity: 8,
                draft_tokens: 7,
                proposal_graph: prop_128,
                actions: vec![
                    DpEpRankAction::Prefill {
                        graph_index: packed_fm,
                        packed: true,
                    },
                    DpEpRankAction::Prefill {
                        graph_index: packed_fm,
                        packed: true,
                    },
                    DpEpRankAction::SplitVerify { verify_budget: 257 },
                    DpEpRankAction::SplitVerify { verify_budget: 257 },
                ],
            }
        );

        // 2. Graceful fallback to SpecWidthOne when remaining = 128 (< B=128 min rung 129):
        //    uses 2:1 fairness (requires MAX_PREFILL_WAIT_WAVES) and falls back cleanly.
        let mut w1_fallback = tight_split.clone();
        w1_fallback[0].prefill.as_mut().unwrap().work_tokens = 4032;
        w1_fallback[1].prefill.as_mut().unwrap().work_tokens = 4032; // remaining = 128
        assert!(matches!(
            decide_dp_ep_wave(&catalog, &w1_fallback, false),
            DpEpWaveDecision::SplitSpeculative { .. }
        ));
        w1_fallback[0].prefill_wait_waves = MAX_PREFILL_WAIT_WAVES;
        assert_eq!(
            decide_dp_ep_wave(&catalog, &w1_fallback, false),
            DpEpWaveDecision::Hetero {
                class: CollectiveClass::FullMainOnly,
                actions: vec![
                    DpEpRankAction::Prefill {
                        graph_index: packed_fm,
                        packed: true,
                    },
                    DpEpRankAction::Prefill {
                        graph_index: packed_fm,
                        packed: true,
                    },
                    DpEpRankAction::SpecWidthOne {
                        graph_index: w1_128,
                    },
                    DpEpRankAction::ZeroLive { graph_index: 7 },
                ],
            }
        );

        // 3. Ladder tightening when remaining = 100 cannot cover B=128 (min 129) on Rank 2
        //    but covers B=16 (min 17 -> rung 78 <= 100) on Rank 3.
        let mut tighten_props = tight_split;
        tighten_props[0].prefill.as_mut().unwrap().work_tokens = 4046;
        tighten_props[1].prefill.as_mut().unwrap().work_tokens = 4046; // remaining = 100
        tighten_props[3].split_decode.as_mut().unwrap().lanes = 16;
        tighten_props[3].width_one_decode = None;
        tighten_props[2].width_one_decode = None;
        assert_eq!(
            decide_dp_ep_wave(&catalog, &tighten_props, false),
            DpEpWaveDecision::HeteroSplit {
                batch_capacity: 16,
                token_capacity: 8,
                draft_tokens: 7,
                proposal_graph: prop_16,
                actions: vec![
                    DpEpRankAction::Prefill {
                        graph_index: packed_fm,
                        packed: true,
                    },
                    DpEpRankAction::Prefill {
                        graph_index: packed_fm,
                        packed: true,
                    },
                    DpEpRankAction::ZeroLive { graph_index: 7 },
                    DpEpRankAction::SplitVerify { verify_budget: 78 },
                ],
            }
        );

        // 4. 30-wave steady-state cadence: Rank 0 has continuous prefill + B=128 split decode,
        //    Ranks 1..3 have continuous B=128 split decode -> exact 1:1 alternation
        //    (15 SplitSpeculative : 15 HeteroSplit), 87.5% fleet width-8 decode utilization
        //    (105/120 rank-waves), zero SpecWidthOne downgrades, bounded waits <= 1.
        let mut pf_wait = 0usize;
        let mut dec_wait = [0usize; 4];
        let mut split_waves = 0usize;
        let mut hetero_split_waves = 0usize;
        let mut width8_rank_waves = 0usize;
        let mut max_pf_wait = 0usize;
        let mut max_dec_wait = 0usize;
        for _ in 0..30 {
            let props = vec![
                DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: packed_fm,
                        lanes: 16,
                        work_tokens: 4096,
                        packed: true,
                    }),
                    split_decode: Some(SplitDecodeProposal {
                        lanes: 128,
                        width: 8,
                        drafts: 7,
                    }),
                    width_one_decode: Some(DecodeProposal {
                        graph_index: w1_128,
                        lanes: 128,
                    }),
                    prefill_wait_waves: pf_wait,
                    decode_wait_waves: dec_wait[0],
                    ..Default::default()
                },
                DpEpRankProposal {
                    split_decode: Some(SplitDecodeProposal {
                        lanes: 128,
                        width: 8,
                        drafts: 7,
                    }),
                    width_one_decode: Some(DecodeProposal {
                        graph_index: w1_128,
                        lanes: 128,
                    }),
                    decode_wait_waves: dec_wait[1],
                    ..Default::default()
                },
                DpEpRankProposal {
                    split_decode: Some(SplitDecodeProposal {
                        lanes: 128,
                        width: 8,
                        drafts: 7,
                    }),
                    width_one_decode: Some(DecodeProposal {
                        graph_index: w1_128,
                        lanes: 128,
                    }),
                    decode_wait_waves: dec_wait[2],
                    ..Default::default()
                },
                DpEpRankProposal {
                    split_decode: Some(SplitDecodeProposal {
                        lanes: 128,
                        width: 8,
                        drafts: 7,
                    }),
                    width_one_decode: Some(DecodeProposal {
                        graph_index: w1_128,
                        lanes: 128,
                    }),
                    decode_wait_waves: dec_wait[3],
                    ..Default::default()
                },
            ];
            match decide_dp_ep_wave(&catalog, &props, false) {
                DpEpWaveDecision::SplitSpeculative { active_ranks, .. } => {
                    assert_eq!(active_ranks, vec![true, true, true, true]);
                    split_waves += 1;
                    width8_rank_waves += 4;
                    pf_wait += 1;
                    max_pf_wait = max_pf_wait.max(pf_wait);
                    dec_wait = [0; 4];
                }
                DpEpWaveDecision::HeteroSplit { actions, .. } => {
                    assert!(matches!(actions[0], DpEpRankAction::Prefill { .. }));
                    for r in 1..4 {
                        assert_eq!(
                            actions[r],
                            DpEpRankAction::SplitVerify { verify_budget: 512 }
                        );
                    }
                    hetero_split_waves += 1;
                    width8_rank_waves += 3;
                    pf_wait = 0;
                    dec_wait[0] += 1;
                    max_dec_wait = max_dec_wait.max(dec_wait[0]);
                    dec_wait[1] = 0;
                    dec_wait[2] = 0;
                    dec_wait[3] = 0;
                }
                other => panic!("unexpected wave decision in C512 hetero-split cadence: {other:?}"),
            }
        }
        assert_eq!(split_waves, 15);
        assert_eq!(hetero_split_waves, 15);
        assert_eq!(width8_rank_waves, 105);
        assert!(max_pf_wait <= 1);
        assert!(max_dec_wait <= 1);
    }

    #[test]
    fn wave_election_dual_class_alt_prefill_and_bypass_anti_starvation() {
        let catalog = split_c512_shaped_catalog(8192, 0);
        let packed_enc = catalog
            .graphs
            .iter()
            .position(|g| g.packed_prefill && g.batch_capacity == 32 && g.kind == GraphKind::Prefill)
            .unwrap();
        let prop_128 = catalog.split_ladder(false, 128, 8, 7).unwrap().proposal_graph;

        // Rank 0 offers both FullMainOnly (terminal_prefill256) and alt_prefill EncoderOnly
        // (prefill4096); Rank 1 offers EncoderOnly packed_prefill32x4096; Ranks 2..3 decode.
        // Before bypass starvation, FullMainOnly overlap beats even packed EncoderOnly.
        let mut props = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 2, // terminal_prefill256 (FullMainOnly)
                    lanes: 1,
                    work_tokens: 256,
                    packed: false,
                }),
                alt_prefill: Some(PrefillProposal {
                    graph_index: 3, // prefill4096 (EncoderOnly)
                    lanes: 1,
                    work_tokens: 2000,
                    packed: false,
                }),
                prefill_wait_waves: MAX_PREFILL_WAIT_WAVES,
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: packed_enc, // EncoderOnly packed
                    lanes: 8,
                    work_tokens: 3000,
                    packed: true,
                }),
                prefill_wait_waves: MAX_PREFILL_WAIT_WAVES,
                prefill_bypass_waves: 0,
                ..Default::default()
            },
            DpEpRankProposal {
                split_decode: Some(SplitDecodeProposal {
                    lanes: 128,
                    width: 8,
                    drafts: 7,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                split_decode: Some(SplitDecodeProposal {
                    lanes: 128,
                    width: 8,
                    drafts: 7,
                }),
                ..Default::default()
            },
        ];
        assert_eq!(
            decide_dp_ep_wave(&catalog, &props, false),
            DpEpWaveDecision::HeteroSplit {
                batch_capacity: 128,
                token_capacity: 8,
                draft_tokens: 7,
                proposal_graph: prop_128,
                actions: vec![
                    DpEpRankAction::Prefill {
                        graph_index: 2,
                        packed: false,
                    },
                    DpEpRankAction::ZeroLive { graph_index: 7 },
                    DpEpRankAction::SplitVerify { verify_budget: 512 },
                    DpEpRankAction::SplitVerify { verify_budget: 512 },
                ],
            }
        );

        // Once Rank 1 hits MAX_PREFILL_BYPASS_WAVES, EncoderOnly wins its guaranteed turn
        // AND Rank 0 joins via alt_prefill (EncoderOnly prefill4096) in the same Hetero wave!
        props[1].prefill_bypass_waves = MAX_PREFILL_BYPASS_WAVES;
        assert_eq!(
            decide_dp_ep_wave(&catalog, &props, false),
            DpEpWaveDecision::Hetero {
                class: CollectiveClass::EncoderOnly,
                actions: vec![
                    DpEpRankAction::Prefill {
                        graph_index: 3,
                        packed: false,
                    },
                    DpEpRankAction::Prefill {
                        graph_index: packed_enc,
                        packed: true,
                    },
                    DpEpRankAction::ZeroLive { graph_index: 1 },
                    DpEpRankAction::ZeroLive { graph_index: 1 },
                ],
            }
        );
    }

    #[test]
    fn wave_election_dense_decode_hetero_overlap_and_mixing() {
        let manifest = ExecutionManifest {
            abi_version: 6,
            context: 1,
            device: 0,
            max_active: 16,
            graphs: vec![
                graph("init", GraphKind::Init, 1, 1, 0, 0),
                graph("prefill256", GraphKind::Prefill, 1, 256, 0, 0),
                graph("terminal_prefill256", GraphKind::TerminalPrefill, 1, 256, 0, 0),
                graph("terminal_prefill4096", GraphKind::TerminalPrefill, 1, 4096, 0, 0),
                graph("decode1", GraphKind::Decode, 1, 1, 0, 0),
                graph("decode4", GraphKind::Decode, 4, 1, 0, 0),
                graph("decode16", GraphKind::Decode, 16, 1, 0, 0),
            ],
            peer_copy_graphs: Vec::new(),
            tuning_graphs: Vec::new(),
            buffers: Vec::new(),
            input_frame_bytes: 0,
            async_transfer_channels: 0,
            queued_upload_module: None,
            completion_token_capacity: 1,
            cache: None,
            collectives: None,
            async_transfers: None,
            engram: None,
            offload: None,
            persistent_workers: Vec::new(),
        };
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 0,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();

        // 1. Decode-only wave mixes per-rank Decode widths heterogeneously (decode16 + decode4
        //    + ZeroLive decode1).
        let decode_only = vec![
            DpEpRankProposal {
                decode: Some(DecodeProposal {
                    graph_index: 6,
                    lanes: 16,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                decode: Some(DecodeProposal {
                    graph_index: 5,
                    lanes: 4,
                }),
                ..Default::default()
            },
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
        ];
        assert_eq!(
            decide_dp_ep_wave(&catalog, &decode_only, false),
            DpEpWaveDecision::Hetero {
                class: CollectiveClass::FullMainOnly,
                actions: vec![
                    DpEpRankAction::Decode { graph_index: 6 },
                    DpEpRankAction::Decode { graph_index: 5 },
                    DpEpRankAction::ZeroLive { graph_index: 4 },
                    DpEpRankAction::ZeroLive { graph_index: 4 },
                ],
            }
        );

        // 2. FullMainOnly prefill overlaps live dense Decode on wave 0 when prefill owner
        //    has no decode work of its own.
        let prefill_and_dense = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 3, // terminal_prefill4096
                    lanes: 1,
                    work_tokens: 4096,
                    packed: false,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                decode: Some(DecodeProposal {
                    graph_index: 6,
                    lanes: 16,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                decode: Some(DecodeProposal {
                    graph_index: 5,
                    lanes: 4,
                }),
                ..Default::default()
            },
            DpEpRankProposal::default(),
        ];
        assert_eq!(
            decide_dp_ep_wave(&catalog, &prefill_and_dense, false),
            DpEpWaveDecision::Hetero {
                class: CollectiveClass::FullMainOnly,
                actions: vec![
                    DpEpRankAction::Prefill {
                        graph_index: 3,
                        packed: false,
                    },
                    DpEpRankAction::Decode { graph_index: 6 },
                    DpEpRankAction::Decode { graph_index: 5 },
                    DpEpRankAction::ZeroLive { graph_index: 4 },
                ],
            }
        );
    }

    #[test]
    fn coordinator_agree_hetero_split_phase2_synchronizes_and_aborts_cleanly() {
        let catalog = split_c512_shaped_catalog(8192, 0);
        let coord = Arc::new(DpEpCoordinator::new(catalog.clone()));

        // 1. Two back-to-back 4-rank synchronizations succeed cleanly.
        for _ in 0..2 {
            let handles: Vec<_> = (0..4)
                .map(|r| {
                    let c = coord.clone();
                    std::thread::spawn(move || c.agree_hetero_split_phase2(r).unwrap())
                })
                .collect();
            for h in handles {
                h.join().unwrap();
            }
        }

        // 2. Duplicate arrival rejected, and abort wakes waiting peers without deadlock.
        let c_dup = Arc::new(DpEpCoordinator::new(catalog));
        let c_bg = c_dup.clone();
        let t0 = std::thread::spawn(move || c_bg.agree_hetero_split_phase2(0));
        while c_dup.state.lock().unwrap().midpoint_arrived < 1 {
            std::thread::yield_now();
        }
        assert!(c_dup.agree_hetero_split_phase2(0).is_err());
        c_dup.abort("phase1 fault".into());
        assert!(t0.join().unwrap().is_err());
        assert!(c_dup.agree_hetero_split_phase2(1).is_err());
    }

    #[test]
    fn dp_ep_split_world_controller_probes_elects_fleet_optimum_and_refreshes() {
        let packeds_slice = [65usize, 182, 305, 512];
        let mut packeds = [0usize; MAX_DP_EP_SPLIT_RUNGS];
        packeds[..4].copy_from_slice(&packeds_slice);
        // Synthetic per-rank marginal token gains across rungs [65, 182, 305, 512]:
        //   P=65  -> E=65
        //   P=182 -> E=145 (+80)
        //   P=305 -> E=175 (+30 over 182, +110 over 65)
        //   P=512 -> E=190 (+15 over 305, +45 over 182, +125 over 65)
        let mut expected_at = [0.0f64; MAX_DP_EP_SPLIT_RUNGS];
        expected_at[..4].copy_from_slice(&[65.0, 145.0, 175.0, 190.0]);
        let mut delta_e = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];
        for u in 0..4 {
            for v in (u + 1)..4 {
                delta_e[dp_ep_split_pair_index(u, v)] = expected_at[v] - expected_at[u];
            }
        }
        let rank_bid = DpEpSplitMidpointBid {
            eligible: true,
            batch: 64,
            token_capacity: 8,
            draft_tokens: 7,
            max_packed: 512,
            submitted_lanes: 64,
            total_ceiling: 512,
            first_draft_floor: 128,
            rung_count: 4,
            packeds,
            expected_at: [0.0; MAX_DP_EP_SPLIT_RUNGS],
            delta_e,
        };
        let bids = vec![rank_bid; 4];
        let wall_us_for = |packed: usize| -> u64 {
            match packed {
                65 => 95_000,
                182 => 105_000,
                305 => 170_000,
                _ => 240_000,
            }
        };
        let emitted_for = |packed: usize| -> usize {
            match packed {
                65 => 65,
                182 => 145,
                305 => 175,
                _ => 190,
            }
        };

        let mut ctrl = DpEpSplitWorldController::new(4);
        let mut probed = Vec::new();
        let mut step = 1u64;
        // 3 eligible rungs >= first_draft_floor (182, 305, 512) * 2 probe samples = 6 active
        // probes, widest-to-narrowest (P=65 < first_draft_floor=128 is skipped).
        for _ in 0..(3 * SPLIT_COST_PROBE_SAMPLES) {
            let elected = ctrl.elect(&bids, step);
            probed.push(elected);
            for rank in 0..4 {
                ctrl.record_outcome(
                    rank,
                    DpEpSplitRankOutcome {
                        wave_step: step,
                        batch: 64,
                        token_capacity: 8,
                        draft_tokens: 7,
                        packed: elected,
                        submitted_lanes: 64,
                        emitted_tokens: emitted_for(elected),
                        wall_us: wall_us_for(elected),
                        steady: true,
                    },
                );
            }
            step += 1;
        }
        assert_eq!(probed, vec![512, 512, 305, 305, 182, 182]);

        // Steady state: P=182 yields 4*145 / 0.105s = 5,524 tok/s, beating P=305 (4,118 tok/s),
        // P=512 (3,167 tok/s), and P=65 (2,737 tok/s).
        let elected_steady = ctrl.elect(&bids, step);
        assert_eq!(elected_steady, 182);
        for rank in 0..4 {
            ctrl.record_outcome(
                rank,
                DpEpSplitRankOutcome {
                    wave_step: step,
                    batch: 64,
                    token_capacity: 8,
                    draft_tokens: 7,
                    packed: elected_steady,
                    submitted_lanes: 64,
                    emitted_tokens: emitted_for(elected_steady),
                    wall_us: wall_us_for(elected_steady),
                    steady: true,
                },
            );
        }

        // Advancing 64+ steps triggers a single periodic refresh of the stalest rung, then
        // resumes electing P=182.
        let mut saw_refresh = false;
        for _ in 0..70 {
            step += 1;
            let elected = ctrl.elect(&bids, step);
            if elected != 182 {
                saw_refresh = true;
            }
            for rank in 0..4 {
                ctrl.record_outcome(
                    rank,
                    DpEpSplitRankOutcome {
                        wave_step: step,
                        batch: 64,
                        token_capacity: 8,
                        draft_tokens: 7,
                        packed: elected,
                        submitted_lanes: 64,
                        emitted_tokens: emitted_for(elected),
                        wall_us: wall_us_for(elected),
                        steady: true,
                    },
                );
            }
        }
        assert!(saw_refresh, "controller must periodically refresh stale rung timings");
        assert_eq!(ctrl.elect(&bids, step + 1), 182);

        // A different (token_capacity, draft_tokens) ladder with the same batch must stay
        // isolated and start probing widest-first instead of reusing the (8, 7) calibration.
        let mut alt_bids = bids.clone();
        for b in &mut alt_bids {
            b.token_capacity = 4;
            b.draft_tokens = 3;
        }
        assert_eq!(ctrl.elect(&alt_bids, step + 2), 512);
    }

    #[test]
    fn dominated_rung_backs_off_refresh_causally_and_resets_on_regime_shift() {
        let mut world = DpEpSplitWorldController::new(4);
        let mut packeds = [0usize; MAX_DP_EP_SPLIT_RUNGS];
        packeds[..2].copy_from_slice(&[129, 256]);
        let mut delta_e = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];
        // P=129 -> P=256 yields +100 extra tokens per rank (+400 fleet) for +10ms -> P=256 wins.
        delta_e[dp_ep_split_pair_index(0, 1)] = 100.0;
        let bid = DpEpSplitMidpointBid {
            eligible: true,
            batch: 64,
            token_capacity: 8,
            draft_tokens: 7,
            max_packed: 256,
            submitted_lanes: 64,
            total_ceiling: 512,
            first_draft_floor: 128,
            rung_count: 2,
            packeds,
            expected_at: [0.0; MAX_DP_EP_SPLIT_RUNGS],
            delta_e,
        };
        let bids = vec![bid; 4];

        let mut step = 1u64;
        for &(p, emitted, wall) in &[(129usize, 110usize, 80_000u64), (256, 210, 90_000)] {
            for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                for rank in 0..4 {
                    world.record_outcome(
                        rank,
                        DpEpSplitRankOutcome {
                            wave_step: step,
                            batch: 64,
                            token_capacity: 8,
                            draft_tokens: 7,
                            packed: p,
                            submitted_lanes: 64,
                            emitted_tokens: emitted,
                            wall_us: wall,
                            steady: true,
                        },
                    );
                }
                step += 1;
            }
        }

        // Steps 1..63 exploit P=256; step 64 fires the first periodic refresh on P=129.
        for s in 1..SPLIT_REFRESH_INTERVAL_STEPS {
            assert_eq!(world.elect(&bids, s), 256);
        }
        assert_eq!(world.elect(&bids, SPLIT_REFRESH_INTERVAL_STEPS), 129);

        // Record dominated steady outcome for P=129 (110/80ms << 0.85 * 210/90ms).
        for rank in 0..4 {
            world.record_outcome(
                rank,
                DpEpSplitRankOutcome {
                    wave_step: 200,
                    batch: 64,
                    token_capacity: 8,
                    draft_tokens: 7,
                    packed: 129,
                    submitted_lanes: 64,
                    emitted_tokens: 110,
                    wall_us: 80_000,
                    steady: true,
                },
            );
        }

        // Next 64 steps (65..=128) must NOT re-probe P=129 (backed off to 128 steps), and the
        // 64-step tick at step 128 must reset steps_since_refresh to 0.
        for s in (SPLIT_REFRESH_INTERVAL_STEPS + 1)..=(SPLIT_REFRESH_INTERVAL_STEPS * 2) {
            assert_eq!(
                world.elect(&bids, s),
                256,
                "dominated rung must back off at step {s}"
            );
        }
        assert_eq!(
            world.steps_since_refresh_for((64, 8, 7, 4)),
            Some(0),
            "refresh counter must reset on the 64-step tick even when all rungs are backed off"
        );

        // At step 64 + 128 = 192, P=129 becomes due again and refreshes causally.
        for s in (SPLIT_REFRESH_INTERVAL_STEPS * 2 + 1)..(SPLIT_REFRESH_INTERVAL_STEPS * 3) {
            assert_eq!(world.elect(&bids, s), 256);
        }
        assert_eq!(world.elect(&bids, SPLIT_REFRESH_INTERVAL_STEPS * 3), 129);

        // Regime shift: if P=256 slows down so P=129 is no longer dominated, backoff resets
        // immediately and P=129 refreshes after SPLIT_REFRESH_INTERVAL_STEPS (64).
        for s in 0..40u64 {
            for rank in 0..4 {
                world.record_outcome(
                    rank,
                    DpEpSplitRankOutcome {
                        wave_step: 400 + s,
                        batch: 64,
                        token_capacity: 8,
                        draft_tokens: 7,
                        packed: 256,
                        submitted_lanes: 64,
                        emitted_tokens: 100,
                        wall_us: 120_000,
                        steady: true,
                    },
                );
            }
        }
        let next_step = SPLIT_REFRESH_INTERVAL_STEPS * 4;
        for s in (SPLIT_REFRESH_INTERVAL_STEPS * 3 + 1)..next_step {
            let _ = world.elect(&bids, s);
        }
        assert_eq!(world.elect(&bids, next_step), 129);
    }

    #[test]
    fn dinkelbach_exploitation_never_increments_backoff_and_does_not_starve_stale_sibling() {
        let mut world = DpEpSplitWorldController::new(4);
        let mut packeds = [0usize; MAX_DP_EP_SPLIT_RUNGS];
        packeds[..3].copy_from_slice(&[47, 78, 128]);
        let mut step = 1u64;
        for &(p, emitted, wall) in &[
            (47usize, 24usize, 20_500u64),
            (78, 52, 25_000),
            (128, 90, 33_000),
        ] {
            for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                for rank in 0..4 {
                    world.record_outcome(
                        rank,
                        DpEpSplitRankOutcome {
                            wave_step: step,
                            batch: 16,
                            token_capacity: 8,
                            draft_tokens: 7,
                            packed: p,
                            submitted_lanes: 16,
                            emitted_tokens: emitted,
                            wall_us: wall,
                            steady: true,
                        },
                    );
                }
                step += 1;
            }
        }
        let mut high_delta = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];
        high_delta[dp_ep_split_pair_index(0, 1)] = 30.0;
        high_delta[dp_ep_split_pair_index(0, 2)] = 70.0;
        high_delta[dp_ep_split_pair_index(1, 2)] = 40.0;
        let high_bids = vec![
            DpEpSplitMidpointBid {
                eligible: true,
                batch: 16,
                token_capacity: 8,
                draft_tokens: 7,
                max_packed: 128,
                submitted_lanes: 16,
                total_ceiling: 128,
                first_draft_floor: 32,
                rung_count: 3,
                packeds,
                expected_at: [0.0; MAX_DP_EP_SPLIT_RUNGS],
                delta_e: high_delta,
            };
            4
        ];
        let low_bids = vec![
            DpEpSplitMidpointBid {
                eligible: true,
                batch: 16,
                token_capacity: 8,
                draft_tokens: 7,
                max_packed: 128,
                submitted_lanes: 16,
                total_ceiling: 128,
                first_draft_floor: 32,
                rung_count: 3,
                packeds,
                expected_at: [0.0; MAX_DP_EP_SPLIT_RUNGS],
                delta_e: [0.0; MAX_DP_EP_SPLIT_PAIRS],
            };
            4
        ];

        // Repeated low-confidence Dinkelbach exploitation on P=47 must NEVER bump its refresh
        // backoff shift, even though low-confidence P=47 emits at < 0.85x of P=128's rate.
        for s in 1..=10u64 {
            assert_eq!(world.elect(&low_bids, s), 47);
            for rank in 0..4 {
                world.record_outcome(
                    rank,
                    DpEpSplitRankOutcome {
                        wave_step: 100 + s,
                        batch: 16,
                        token_capacity: 8,
                        draft_tokens: 7,
                        packed: 47,
                        submitted_lanes: 16,
                        emitted_tokens: 24,
                        wall_us: 20_500,
                        steady: true,
                    },
                );
            }
        }
        assert_eq!(
            world.rung_stats((16, 8, 7, 47, 4)).refresh_backoff_shift,
            0,
            "Dinkelbach exploitation must never increment refresh_backoff_shift"
        );

        // When P=47 is the stalest rung overall (last = 1) and backed off (shift = 2, interval =
        // 256), a due un-backed-off sibling P=78 (last = 5, age >= 64) must still be refreshed.
        world
            .rung_stats_mut((16, 8, 7, 47, 4))
            .unwrap()
            .refresh_backoff_shift = 2;
        world
            .rung_stats_mut((16, 8, 7, 47, 4))
            .unwrap()
            .last_used_step = 1;
        world
            .rung_stats_mut((16, 8, 7, 78, 4))
            .unwrap()
            .last_used_step = 5;
        world.clear_steps_since_refresh();
        for s in 11..(11 + SPLIT_REFRESH_INTERVAL_STEPS - 1) {
            assert_eq!(world.elect(&high_bids, s), 128);
        }
        let tick_step = 11 + SPLIT_REFRESH_INTERVAL_STEPS - 1;
        assert_eq!(
            world.elect(&high_bids, tick_step),
            78,
            "backed-off stalest P=47 must not starve due sibling P=78"
        );

        // If P=47 is still backed off (age < 256) and P=78 is fresh (age < 64), the next 64-step
        // tick must NOT falsely probe active P=128 or fresh P=78.
        world
            .rung_stats_mut((16, 8, 7, 78, 4))
            .unwrap()
            .last_used_step = tick_step + 40;
        for s in (tick_step + 1)..=(tick_step + SPLIT_REFRESH_INTERVAL_STEPS) {
            assert_eq!(
                world.elect(&high_bids, s),
                128,
                "backed-off P=47 must not force a probe on fresh siblings at step {s}"
            );
        }
    }

    #[test]
    fn agree_split_verify_causal_synchronizes_active_and_idle_ranks() {
        let mut manifest = dp_ep_manifest();
        let mut proposal = graph(
            "packed-proposal4x8-drafts7",
            GraphKind::Speculative,
            4,
            8,
            4,
            7,
        );
        proposal.confidence_width = 7;
        manifest.graphs.push(proposal);
        manifest.graphs.push(graph(
            "packed-verify4x8-drafts7-tokens8",
            GraphKind::Speculative,
            4,
            8,
            8,
            7,
        ));
        manifest.graphs.push(graph(
            "packed-verify4x8-drafts7-tokens32",
            GraphKind::Speculative,
            4,
            8,
            32,
            7,
        ));
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 1024,
                ep_max_local_tokens: 1024,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        let ladder = catalog.split_ladder(false, 4, 8, 7).unwrap().clone();
        let coord = Arc::new(DpEpCoordinator::new(catalog));

        let mut packeds = [0usize; MAX_DP_EP_SPLIT_RUNGS];
        packeds[..2].copy_from_slice(&[8, 32]);
        let active_bid = DpEpSplitMidpointBid {
            eligible: true,
            batch: 4,
            token_capacity: 8,
            draft_tokens: 7,
            max_packed: 32,
            submitted_lanes: 4,
            total_ceiling: 32,
            first_draft_floor: 8,
            rung_count: 2,
            packeds,
            expected_at: [0.0; MAX_DP_EP_SPLIT_RUNGS],
            delta_e: [0.0; MAX_DP_EP_SPLIT_PAIRS],
        };

        let mut handles = Vec::new();
        for rank in 0..4 {
            let c = coord.clone();
            let l = ladder.clone();
            let bid = if rank < 3 {
                active_bid.clone()
            } else {
                DpEpSplitMidpointBid::idle(4, 8, 7, 32)
            };
            handles.push(std::thread::spawn(move || {
                c.agree_split_verify_causal(rank, &l, bid)
            }));
        }
        let results: Vec<_> = handles
            .into_iter()
            .map(|h| h.join().unwrap().unwrap())
            .collect();
        let wave_step = results[0].0;
        let agreed_packed = results[0].1;
        assert_eq!(agreed_packed, 32);
        for (rank, &(step, packed, action)) in results.iter().enumerate() {
            assert_eq!(step, wave_step);
            assert_eq!(packed, agreed_packed);
            if rank < 3 {
                assert!(matches!(action, DpEpSplitVerifyAction::Verify(e) if e.packed_token_capacity == 32));
            } else {
                assert!(matches!(action, DpEpSplitVerifyAction::ZeroLive { .. }));
            }
        }

        // Fallback bids (e.g. > MAX_DP_EP_SPLIT_RUNGS verifiers) must preserve submitted_lanes > 0
        // so active ranks receive Verify(max_packed) rather than ZeroLive abort mismatch.
        let mut fb_handles = Vec::new();
        for rank in 0..4 {
            let c = coord.clone();
            let l = ladder.clone();
            let bid = if rank < 3 {
                DpEpSplitMidpointBid::fallback(4, 8, 7, 32, 4)
            } else {
                DpEpSplitMidpointBid::idle(4, 8, 7, 32)
            };
            fb_handles.push(std::thread::spawn(move || {
                c.agree_split_verify_causal(rank, &l, bid)
            }));
        }
        let fb_results: Vec<_> = fb_handles
            .into_iter()
            .map(|h| h.join().unwrap().unwrap())
            .collect();
        for (rank, &(_, packed, action)) in fb_results.iter().enumerate() {
            assert_eq!(packed, 32);
            if rank < 3 {
                assert!(matches!(action, DpEpSplitVerifyAction::Verify(e) if e.packed_token_capacity == 32));
            } else {
                assert!(matches!(action, DpEpSplitVerifyAction::ZeroLive { .. }));
            }
        }
    }

    #[test]
    fn full_fleet_saturated_packed_prefill_promotes_to_homogeneous_winner() {
        let mut manifest = dp_ep_manifest();
        manifest.graphs.push(graph(
            "terminal_packed_prefill16x2048",
            GraphKind::TerminalPrefill,
            16,
            2048,
            2048,
            0,
        ));
        manifest.graphs.push(graph(
            "terminal_packed_prefill32x4096",
            GraphKind::TerminalPrefill,
            32,
            4096,
            4096,
            0,
        ));
        manifest.graphs.push(graph(
            "packed_prefill16x2048",
            GraphKind::Prefill,
            16,
            2048,
            2048,
            0,
        ));
        manifest
            .graphs
            .push(graph("decode4", GraphKind::Decode, 4, 1, 0, 0));
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 4096,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        let tp16 = manifest
            .graphs
            .iter()
            .position(|g| g.name == "terminal_packed_prefill16x2048")
            .unwrap();
        let tp32 = manifest
            .graphs
            .iter()
            .position(|g| g.name == "terminal_packed_prefill32x4096")
            .unwrap();
        let p16 = manifest
            .graphs
            .iter()
            .position(|g| g.name == "packed_prefill16x2048")
            .unwrap();
        let single_tp = manifest
            .graphs
            .iter()
            .position(|g| g.name == "terminal_prefill256")
            .unwrap();
        let decode_idx = manifest
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Decode)
            .unwrap();

        // 1. Rank 0 proposes 32x4096 while ranks 1..3 are batch-saturated on 16x2048 (16/16 lanes):
        //    must promote to Homogeneous(32x4096) so every rank drains 32 lanes in lockstep.
        let saturated_mixed = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: tp32,
                    lanes: 32,
                    work_tokens: 992,
                    packed: true,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: tp16,
                    lanes: 16,
                    work_tokens: 496,
                    packed: true,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: tp16,
                    lanes: 16,
                    work_tokens: 496,
                    packed: true,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: tp16,
                    lanes: 16,
                    work_tokens: 496,
                    packed: true,
                }),
                ..Default::default()
            },
        ];
        assert_eq!(
            decide_dp_ep_wave(&catalog, &saturated_mixed, false),
            DpEpWaveDecision::Homogeneous { graph_index: tp32 },
            "full-fleet saturated narrower packed peers must promote to Homogeneous winner"
        );

        // 2. Unsaturated narrower peers (6/16 lanes, < 2048 tokens) stay Hetero to avoid
        //    padding small tails into 32x4096 when no extra lanes can be retired.
        let unsaturated_mixed = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: tp32,
                    lanes: 32,
                    work_tokens: 992,
                    packed: true,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: tp16,
                    lanes: 6,
                    work_tokens: 186,
                    packed: true,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: tp16,
                    lanes: 6,
                    work_tokens: 186,
                    packed: true,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: tp16,
                    lanes: 6,
                    work_tokens: 186,
                    packed: true,
                }),
                ..Default::default()
            },
        ];
        assert!(matches!(
            decide_dp_ep_wave(&catalog, &unsaturated_mixed, false),
            DpEpWaveDecision::Hetero { .. }
        ));

        // 3. Partial fleet (rank 3 decoding) must stay Hetero so the decode rider is preserved.
        let mut with_decode_rider = saturated_mixed.clone();
        with_decode_rider[3] = DpEpRankProposal {
            decode: Some(DecodeProposal {
                graph_index: decode_idx,
                lanes: 4,
            }),
            ..Default::default()
        };
        assert!(matches!(
            decide_dp_ep_wave(&catalog, &with_decode_rider, false),
            DpEpWaveDecision::Hetero { ref actions, .. }
                if matches!(actions[3], DpEpRankAction::Decode { .. })
        ));

        // 4. Mixed GraphKind (TerminalPrefill winner + non-terminal Prefill peer) stays Hetero.
        let mut mixed_kind = saturated_mixed.clone();
        mixed_kind[3].prefill = Some(PrefillProposal {
            graph_index: p16,
            lanes: 16,
            work_tokens: 512,
            packed: true,
        });
        assert!(matches!(
            decide_dp_ep_wave(&catalog, &mixed_kind, false),
            DpEpWaveDecision::Hetero { .. }
        ));

        // 5. Non-packed single-lane peer (e.g. vision or prompt_logprobs) stays Hetero.
        let mut with_single = saturated_mixed.clone();
        with_single[3].prefill = Some(PrefillProposal {
            graph_index: single_tp,
            lanes: 1,
            work_tokens: 31,
            packed: false,
        });
        assert!(matches!(
            decide_dp_ep_wave(&catalog, &with_single, false),
            DpEpWaveDecision::Hetero { .. }
        ));

        // 6. Narrower winner (16x2048 with higher work_tokens than 32x4096 peer) never downgrades.
        let narrower_winner = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: tp16,
                    lanes: 16,
                    work_tokens: 1600,
                    packed: true,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: tp32,
                    lanes: 32,
                    work_tokens: 992,
                    packed: true,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: tp16,
                    lanes: 16,
                    work_tokens: 496,
                    packed: true,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: tp16,
                    lanes: 16,
                    work_tokens: 496,
                    packed: true,
                }),
                ..Default::default()
            },
        ];
        assert!(matches!(
            decide_dp_ep_wave(&catalog, &narrower_winner, false),
            DpEpWaveDecision::Hetero { .. }
        ));

        // 7. Parked narrower packed peer exceeding ep_hetero_recv_tokens (4096) promotes to
        //    Homogeneous(32x4096) so all 4 ranks execute instead of parking rank 3.
        let parked_narrower = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: tp32,
                    lanes: 32,
                    work_tokens: 2000,
                    packed: true,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: tp16,
                    lanes: 10,
                    work_tokens: 1000,
                    packed: true,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: tp16,
                    lanes: 10,
                    work_tokens: 1000,
                    packed: true,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: tp16,
                    lanes: 10,
                    work_tokens: 1000,
                    packed: true,
                }),
                ..Default::default()
            },
        ];
        assert_eq!(
            decide_dp_ep_wave(&catalog, &parked_narrower, false),
            DpEpWaveDecision::Homogeneous { graph_index: tp32 },
            "full-fleet packed wave with narrower peer parked by ep_hetero_recv_tokens must promote to Homogeneous"
        );
    }

    #[test]
    fn wave_election_dual_class_all_ranks_breaks_encoder_only_starvation() {
        let catalog = split_c512_shaped_catalog(8192, 0);
        let tp32 = catalog
            .graphs
            .iter()
            .position(|g| {
                g.packed_prefill
                    && g.batch_capacity == 32
                    && g.kind == GraphKind::TerminalPrefill
            })
            .unwrap();
        let enc32 = catalog
            .graphs
            .iter()
            .position(|g| {
                g.packed_prefill && g.batch_capacity == 32 && g.kind == GraphKind::Prefill
            })
            .unwrap();

        // All 4 ranks simultaneously carry active decode, FullMainOnly packed prefill
        // (primary, bypass=0), and EncoderOnly packed prefill (alt_prefill).
        let make_props = |alt_bypass: usize| -> Vec<DpEpRankProposal> {
            (0..4)
                .map(|_| DpEpRankProposal {
                    split_decode: Some(SplitDecodeProposal {
                        lanes: 64,
                        width: 8,
                        drafts: 7,
                    }),
                    prefill: Some(PrefillProposal {
                        graph_index: tp32,
                        lanes: 8,
                        work_tokens: 1024,
                        packed: true,
                    }),
                    alt_prefill: Some(PrefillProposal {
                        graph_index: enc32,
                        lanes: 4,
                        work_tokens: 2048,
                        packed: true,
                    }),
                    prefill_wait_waves: 1,
                    prefill_bypass_waves: 0,
                    alt_prefill_bypass_waves: alt_bypass,
                    decode_wait_waves: 0,
                    ..Default::default()
                })
                .collect()
        };

        // Below MAX_PREFILL_BYPASS_WAVES, FullMainOnly wins as usual.
        let before = decide_dp_ep_wave(&catalog, &make_props(MAX_PREFILL_BYPASS_WAVES - 1), false);
        let is_full_main = match &before {
            DpEpWaveDecision::Hetero {
                class: CollectiveClass::FullMainOnly,
                ..
            } => true,
            DpEpWaveDecision::Homogeneous { graph_index } => *graph_index == tp32,
            _ => false,
        };
        assert!(
            is_full_main,
            "expected FullMainOnly before alt_prefill bypass threshold, got {before:?}"
        );

        // Once alt_prefill_bypass_waves hits MAX_PREFILL_BYPASS_WAVES on dual-class ranks,
        // EncoderOnly wins cleanly without poisoning full_main_bypass_starved and launches a
        // full-fleet EncoderOnly wave on all 4 ranks.
        let after = decide_dp_ep_wave(&catalog, &make_props(MAX_PREFILL_BYPASS_WAVES), false);
        let is_full_encoder = match &after {
            DpEpWaveDecision::Hetero {
                class: CollectiveClass::EncoderOnly,
                actions,
            } => actions
                .iter()
                .all(|a| matches!(a, DpEpRankAction::Prefill { .. })),
            DpEpWaveDecision::Homogeneous { graph_index } => *graph_index == enc32,
            _ => false,
        };
        assert!(
            is_full_encoder,
            "expected full-fleet EncoderOnly wave once alt_prefill is bypass-starved, got {after:?}"
        );

        // Underfilled short FullMainOnly arrivals must not defer a bypass-starved alt_prefill.
        let underfilled_with_starved_alt: Vec<DpEpRankProposal> = (0..4)
            .map(|_| DpEpRankProposal {
                split_decode: Some(SplitDecodeProposal {
                    lanes: 64,
                    width: 8,
                    drafts: 7,
                }),
                prefill: Some(PrefillProposal {
                    graph_index: 2, // single terminal_prefill256 (underfilled)
                    lanes: 1,
                    work_tokens: 128,
                    packed: false,
                }),
                alt_prefill: Some(PrefillProposal {
                    graph_index: 3, // EncoderOnly prefill4096
                    lanes: 1,
                    work_tokens: 256,
                    packed: false,
                }),
                prefill_wait_waves: 1,
                prefill_bypass_waves: 0,
                alt_prefill_bypass_waves: MAX_PREFILL_BYPASS_WAVES,
                ..Default::default()
            })
            .collect();
        assert!(
            !all_waiting_prefills_underfilled(&catalog, &underfilled_with_starved_alt),
            "bypass-starved alt_prefill must prevent underfilled micro-wave deferral"
        );
    }

    #[test]
    fn causal_rung_yield_calibration_promotes_underpredicted_395v_and_stops_before_512v() {
        let mut world = DpEpSplitWorldController::new(4);
        let packeds = [182usize, 305, 395, 512];

        // Model predicts `[167, 235, 255, 295]` tok/rank (raw delta 305->395 = 20/rank = 80 fleet,
        // below lambda * dt ~= 113), while realized execution delivers `[167, 236, 288, 286]`
        // tok/rank at `[113.6, 157.9, 176.8, 196.0] ms` (395v is throughput-optimal, 512v saturates).
        let make_bid = || {
            let mut b = DpEpSplitMidpointBid::idle(64, 8, 7, 512);
            b.submitted_lanes = 60;
            b.total_ceiling = 480;
            b.first_draft_floor = 120;
            b.rung_count = 4;
            b.packeds[..4].copy_from_slice(&packeds);
            let exp = [167.0f64, 235.0, 255.0, 295.0];
            b.expected_at[..4].copy_from_slice(&exp);
            for u in 0..4 {
                for v in (u + 1)..4 {
                    b.delta_e[dp_ep_split_pair_index(u, v)] = exp[v] - exp[u];
                }
            }
            b
        };
        let bids = [make_bid(), make_bid(), make_bid(), make_bid()];
        let realized = |packed: usize| -> (usize, u64) {
            match packed {
                182 => (167, 113_600),
                305 => (236, 157_900),
                395 => (288, 176_800),
                512 => (286, 196_000),
                _ => unreachable!(),
            }
        };

        let mut step = 1u64;
        for _ in 0..(packeds.len() * SPLIT_COST_PROBE_SAMPLES) {
            let chosen = world.elect(&bids, step);
            let (emitted, wall_us) = realized(chosen);
            for r in 0..4 {
                world.record_outcome(
                    r,
                    DpEpSplitRankOutcome {
                        wave_step: step,
                        batch: 64,
                        token_capacity: 8,
                        draft_tokens: 7,
                        packed: chosen,
                        submitted_lanes: 60,
                        emitted_tokens: emitted,
                        wall_us,
                        steady: true,
                    },
                );
            }
            step += 1;
        }

        let steady = world.elect(&bids, step);
        assert_eq!(
            steady, 395,
            "causal yield calibration must promote 395 over 305 and stop before 512, got {steady}"
        );
    }

    #[test]
    fn chained_and_mismatched_wave_steps_do_not_consume_elected_yield_prediction() {
        let mut world = DpEpSplitWorldController::new(4);
        let packeds = [128usize, 256];
        let mut b = DpEpSplitMidpointBid::idle(64, 8, 7, 256);
        b.submitted_lanes = 64;
        b.total_ceiling = 512;
        b.first_draft_floor = 128;
        b.rung_count = 2;
        b.packeds[..2].copy_from_slice(&packeds);
        b.expected_at[..2].copy_from_slice(&[120.0, 220.0]);
        b.delta_e[dp_ep_split_pair_index(0, 1)] = 100.0;
        let bids: [DpEpSplitMidpointBid; 4] = std::array::from_fn(|_| b.clone());

        let chosen = world.elect(&bids, 10);
        assert_eq!(chosen, 256);
        let lb = spec_load_bucket(256, 64, 4);
        let rung_key = (64, 8, 7, 256, lb);

        // 1. A chained wave outcome (bit 63 set) with matching `packed` must NOT consume the
        //    midpoint election's prediction or disturb yield calibration.
        for r in 0..4 {
            world.record_outcome(
                r,
                DpEpSplitRankOutcome {
                    wave_step: (1u64 << 63) | 10,
                    batch: 64,
                    token_capacity: 8,
                    draft_tokens: 7,
                    packed: 256,
                    submitted_lanes: 64,
                    emitted_tokens: 100,
                    wall_us: 30_000,
                    steady: true,
                },
            );
        }
        assert!(
            (world.rung_stats(rung_key).yield_scale() - 1.0).abs() < 1e-12,
            "chained outcome must not consume midpoint yield prediction"
        );
        assert!(
            world.has_last_elected_prediction((64, 8, 7, lb)),
            "chained outcome must leave midpoint prediction intact"
        );

        // 2. A non-chained outcome with a mismatched `wave_step` must NOT calibrate yield.
        for r in 0..4 {
            world.record_outcome(
                r,
                DpEpSplitRankOutcome {
                    wave_step: 99,
                    batch: 64,
                    token_capacity: 8,
                    draft_tokens: 7,
                    packed: 256,
                    submitted_lanes: 64,
                    emitted_tokens: 100,
                    wall_us: 30_000,
                    steady: true,
                },
            );
        }
        assert!(
            (world.rung_stats(rung_key).yield_scale() - 1.0).abs() < 1e-12,
            "mismatched wave_step must not consume stale yield prediction"
        );

        // 3. Re-elect at wave_step 100 (probing moves to P=128 now that P=256 has 2 steady
        //    samples). Interleave a bit-63 chained wave while 3/4 ranks of midpoint wave 100
        //    are pending -> pending midpoint outcome must survive tag-scoped pruning and
        //    calibrate P=128 yield once rank 3 arrives.
        let chosen2 = world.elect(&bids, 100);
        assert_eq!(chosen2, 128);
        let rung_key_128 = (64, 8, 7, 128, lb);
        for r in 0..3 {
            world.record_outcome(
                r,
                DpEpSplitRankOutcome {
                    wave_step: 100,
                    batch: 64,
                    token_capacity: 8,
                    draft_tokens: 7,
                    packed: 128,
                    submitted_lanes: 64,
                    emitted_tokens: 60,
                    wall_us: 20_000,
                    steady: true,
                },
            );
        }
        for r in 0..4 {
            world.record_outcome(
                r,
                DpEpSplitRankOutcome {
                    wave_step: (1u64 << 63) | 500,
                    batch: 64,
                    token_capacity: 8,
                    draft_tokens: 7,
                    packed: 256,
                    submitted_lanes: 64,
                    emitted_tokens: 100,
                    wall_us: 30_000,
                    steady: true,
                },
            );
        }
        world.record_outcome(
            3,
            DpEpSplitRankOutcome {
                wave_step: 100,
                batch: 64,
                token_capacity: 8,
                draft_tokens: 7,
                packed: 128,
                submitted_lanes: 64,
                emitted_tokens: 60,
                wall_us: 20_000,
                steady: true,
            },
        );
        assert!(
            world.rung_stats(rung_key_128).yield_scale() < 0.90,
            "exact wave_step match must survive interleaved chained outcomes and update yield calibration, got {}",
            world.rung_stats(rung_key_128).yield_scale()
        );
    }

    #[test]
    fn causal_yield_calibration_bias_ignores_unadmitted_expected_at() {
        let mut world = DpEpSplitWorldController::new(4);
        let packeds = [36usize, 47, 78, 128];
        let make_bid = |future_exp_78: f64, future_exp_128: f64| {
            let mut b = DpEpSplitMidpointBid::idle(16, 8, 7, 128);
            b.submitted_lanes = 16;
            b.total_ceiling = 128;
            b.first_draft_floor = 32;
            b.rung_count = 4;
            b.packeds[..4].copy_from_slice(&packeds);
            b.expected_at[..4].copy_from_slice(&[34.0, 44.0, future_exp_78, future_exp_128]);
            // Keep strictly causal `delta_e` fixed while perturbing un-admitted `expected_at[2..4]`.
            b.delta_e[dp_ep_split_pair_index(0, 1)] = 10.0;
            b.delta_e[dp_ep_split_pair_index(0, 2)] = 16.0;
            b.delta_e[dp_ep_split_pair_index(0, 3)] = 20.0;
            b.delta_e[dp_ep_split_pair_index(1, 2)] = 6.0;
            b.delta_e[dp_ep_split_pair_index(1, 3)] = 10.0;
            b.delta_e[dp_ep_split_pair_index(2, 3)] = 4.0;
            b
        };
        let cal_bids: [DpEpSplitMidpointBid; 4] = std::array::from_fn(|_| make_bid(50.0, 54.0));
        let realized = |packed: usize| -> (usize, u64) {
            match packed {
                36 => (34, 24_000),
                47 => (44, 30_000),
                78 => (66, 36_000),
                128 => (67, 45_000),
                _ => unreachable!(),
            }
        };
        let mut step = 1u64;
        for _ in 0..(packeds.len() * SPLIT_COST_PROBE_SAMPLES) {
            let chosen = world.elect(&cal_bids, step);
            let (emitted, wall_us) = realized(chosen);
            for r in 0..4 {
                world.record_outcome(
                    r,
                    DpEpSplitRankOutcome {
                        wave_step: step,
                        batch: 16,
                        token_capacity: 8,
                        draft_tokens: 7,
                        packed: chosen,
                        submitted_lanes: 16,
                        emitted_tokens: emitted,
                        wall_us,
                        steady: true,
                    },
                );
            }
            step += 1;
        }
        // Perturbing un-admitted `expected_at[2..4]` must never alter the stopping decision
        // at rung 1 (`packed = 47`), while keeping rung `78` promoted after calibration.
        let low_future: [DpEpSplitMidpointBid; 4] = std::array::from_fn(|_| make_bid(1.0, 1.0));
        let high_future: [DpEpSplitMidpointBid; 4] =
            std::array::from_fn(|_| make_bid(500.0, 500.0));
        let d_low = world.elect(&low_future, step);
        world.clear_steps_since_refresh();
        let d_high = world.elect(&high_future, step + 1);
        assert_eq!(d_low, 78);
        assert_eq!(d_high, 78);
    }

    #[test]
    fn periodic_refresh_recovers_from_inflated_warm_wall_and_stale_yield_in_one_probe() {
        let mut world = DpEpSplitWorldController::new(4);
        let packeds = [157usize, 192];
        let make_bid = |exp_157: f64, exp_192: f64| {
            let mut b = DpEpSplitMidpointBid::idle(32, 8, 7, 192);
            b.submitted_lanes = 30;
            b.total_ceiling = 240;
            b.first_draft_floor = 60;
            b.rung_count = 2;
            b.packeds[..2].copy_from_slice(&packeds);
            b.expected_at[..2].copy_from_slice(&[exp_157, exp_192]);
            b.delta_e[dp_ep_split_pair_index(0, 1)] = exp_192 - exp_157;
            b
        };
        // Per-rank: 157 emits 120 tok (480 fleet), 192 adds +5.5 tok/rank (+22 fleet = 502).
        // Under warm host stall: 157 = 99.15 ms, 192 = 105.14 ms (+5.99 ms -> lambda*dT = 29.0 > 22)
        // so 157 initially wins. Also seed 192 with a stale depressed warm yield (actual 440 vs pred 502).
        let bids: [DpEpSplitMidpointBid; 4] = std::array::from_fn(|_| make_bid(120.0, 125.5));
        let mut step = 1u64;
        for _ in 0..(packeds.len() * SPLIT_COST_PROBE_SAMPLES) {
            let chosen = world.elect(&bids, step);
            let (emitted, wall_us) = match chosen {
                157 => (120, 99_150),
                192 => (110, 105_140),
                _ => unreachable!(),
            };
            for r in 0..4 {
                world.record_outcome(
                    r,
                    DpEpSplitRankOutcome {
                        wave_step: step,
                        batch: 32,
                        token_capacity: 8,
                        draft_tokens: 7,
                        packed: chosen,
                        submitted_lanes: 30,
                        emitted_tokens: emitted,
                        wall_us,
                        steady: true,
                    },
                );
            }
            step += 1;
        }
        // Exploitation elects 157 because 192 carries the stale 105.14 ms warm spike and stale yield.
        for _ in 0..(SPLIT_REFRESH_INTERVAL_STEPS - 1) {
            let chosen = world.elect(&bids, step);
            assert_eq!(chosen, 157);
            for r in 0..4 {
                world.record_outcome(
                    r,
                    DpEpSplitRankOutcome {
                        wave_step: step,
                        batch: 32,
                        token_capacity: 8,
                        draft_tokens: 7,
                        packed: chosen,
                        submitted_lanes: 30,
                        emitted_tokens: 120,
                        wall_us: 100_160,
                        steady: true,
                    },
                );
            }
            step += 1;
        }
        // Periodic refresh fires on the stale 192 rung with true steady window timing (102.91 ms)
        // and true steady emission (126 tok/rank = 504 fleet).
        let refresh = world.elect(&bids, step);
        assert_eq!(refresh, 192);
        for r in 0..4 {
            world.record_outcome(
                r,
                DpEpSplitRankOutcome {
                    wave_step: step,
                    batch: 32,
                    token_capacity: 8,
                    draft_tokens: 7,
                    packed: refresh,
                    submitted_lanes: 30,
                    emitted_tokens: 126,
                    wall_us: 102_910,
                    steady: true,
                },
            );
        }
        step += 1;

        let stats_192 = *world.rung_stats((32, 8, 7, 192, 4));
        // 80/20 blend: (105_140 + 4 * 102_910 + 2) / 5 = 103_356 us (well below 105_140 us).
        assert_eq!(stats_192.median_wall_us(), Some(103_356));
        // Immediately on the very next exploitation round, 192 wins:
        // dT = 103.356 - 100.160 = 3.196 ms -> lambda*dT ~= 15.3 < +22 fleet tokens.
        assert_eq!(
            world.elect(&bids, step),
            192,
            "one steady refresh must overturn warm wall spike and promote 192 immediately"
        );
    }

    #[test]
    fn refresh_backoff_caps_at_256_steps_inside_short_saturated_windows() {
        let mut world = DpEpSplitWorldController::new(4);
        let mut packeds = [0usize; MAX_DP_EP_SPLIT_RUNGS];
        packeds[..2].copy_from_slice(&[512, 768]);
        let mut delta_e = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];
        delta_e[dp_ep_split_pair_index(0, 1)] = 10.0;
        let bid = DpEpSplitMidpointBid {
            eligible: true,
            batch: 128,
            token_capacity: 8,
            draft_tokens: 7,
            max_packed: 768,
            submitted_lanes: 128,
            total_ceiling: 1024,
            first_draft_floor: 256,
            rung_count: 2,
            packeds,
            expected_at: [0.0; MAX_DP_EP_SPLIT_RUNGS],
            delta_e,
        };
        let bids = vec![bid; 4];
        let mut step = 1u64;
        for &(p, emitted, wall) in &[(768usize, 400usize, 260_000u64), (512, 480, 200_000)] {
            for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                for r in 0..4 {
                    world.record_outcome(
                        r,
                        DpEpSplitRankOutcome {
                            wave_step: step,
                            batch: 128,
                            token_capacity: 8,
                            draft_tokens: 7,
                            packed: p,
                            submitted_lanes: 128,
                            emitted_tokens: emitted,
                            wall_us: wall,
                            steady: true,
                        },
                    );
                }
                step += 1;
            }
        }
        // Run enough steady refreshes to saturate backoff and verify it caps at shift=2 (256 steps).
        let mut refresh_steps = Vec::new();
        for s in 1..=900u64 {
            let chosen = world.elect(&bids, s);
            let (emitted, wall) = if chosen == 768 {
                refresh_steps.push(s);
                (400, 260_000)
            } else {
                (480, 200_000)
            };
            for r in 0..4 {
                world.record_outcome(
                    r,
                    DpEpSplitRankOutcome {
                        wave_step: 1000 + s,
                        batch: 128,
                        token_capacity: 8,
                        draft_tokens: 7,
                        packed: chosen,
                        submitted_lanes: 128,
                        emitted_tokens: emitted,
                        wall_us: wall,
                        steady: true,
                    },
                );
            }
        }
        assert_eq!(
            world.rung_stats((128, 8, 7, 768, 4)).refresh_backoff_shift,
            SPLIT_MAX_REFRESH_BACKOFF_SHIFT
        );
        assert_eq!(SPLIT_MAX_REFRESH_BACKOFF_SHIFT, 2);
        // Expected refresh schedule: 64 -> +128 (192) -> +256 (448) -> +256 (704), never +512.
        assert_eq!(refresh_steps, vec![64, 192, 448, 704]);
    }

    #[test]
    fn coordinator_cache_line_padding_and_unit_barrier_fast_exit_and_sleepers() {
        assert_eq!(std::mem::align_of::<CachePadded<AtomicU64>>(), 64);
        assert_eq!(std::mem::align_of::<CachePadded<AtomicBool>>(), 64);

        let mut manifest = dp_ep_manifest();
        manifest
            .graphs
            .push(graph("narrow-prefill256", GraphKind::Prefill, 1, 256, 0, 0));
        manifest.graphs.push(graph(
            "narrow-terminal_prefill256",
            GraphKind::TerminalPrefill,
            1,
            256,
            0,
            0,
        ));
        manifest
            .graphs
            .push(graph("narrow-resume1", GraphKind::Resume, 1, 1, 0, 0));
        manifest.graphs.push(graph(
            "narrow-speculative1x1",
            GraphKind::Speculative,
            1,
            1,
            1,
            0,
        ));
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 4,
            },
        )
        .unwrap();
        let coord = Arc::new(DpEpCoordinator::new(catalog));

        // Verify hot atomics sit on distinct 64-byte cache lines.
        let addrs = [
            std::ptr::addr_of!(coord.mode) as usize,
            std::ptr::addr_of!(coord.state) as usize,
            std::ptr::addr_of!(coord.aborted) as usize,
            std::ptr::addr_of!(coord.wave_waiters) as usize,
            std::ptr::addr_of!(coord.wave_gen_atomic) as usize,
            std::ptr::addr_of!(coord.narrow_gen_atomic) as usize,
            std::ptr::addr_of!(coord.prepare_gen_atomic) as usize,
            std::ptr::addr_of!(coord.midpoint_gen_atomic) as usize,
        ];
        let lines: std::collections::HashSet<usize> = addrs.iter().map(|a| a / 64).collect();
        assert_eq!(lines.len(), addrs.len(), "coordinator hot fields must occupy distinct cache lines");

        // Exercise 32 rounds of unit-returning barriers (`agree_narrow_prepare`,
        // `agree_hetero_split_phase2`) and `agree_narrow_to_wide` across 4 threads.
        std::thread::scope(|s| {
            for r in 0..4 {
                let c = coord.clone();
                s.spawn(move || {
                    for _ in 0..32 {
                        c.agree_narrow_prepare(r, Ok(())).unwrap();
                        c.agree_hetero_split_phase2(r).unwrap();
                    }
                    c.agree_narrow_to_wide(r, Ok(())).unwrap();
                    assert_eq!(c.mode(), ExecutionMode::Wide);
                });
            }
        });
        assert_eq!(coord.state.lock().unwrap().condvar_sleepers, 0);

        // Exercise condvar sleeper wakeup via `wait_idle` + `wake_all` and abort propagation.
        let stop = Arc::new(AtomicBool::new(false));
        let seen_epoch = coord.state.lock().unwrap().wake_epoch;
        let sleeper = {
            let c = coord.clone();
            let stop = stop.clone();
            std::thread::spawn(move || c.wait_idle(seen_epoch, &stop, Duration::from_secs(2)))
        };
        // Wait briefly for sleeper to register on condvar, then wake it.
        let wait_start = Instant::now();
        while coord.state.lock().unwrap().condvar_sleepers == 0
            && wait_start.elapsed() < Duration::from_millis(200)
        {
            std::thread::yield_now();
        }
        coord.wake_all();
        sleeper.join().unwrap().unwrap();
        assert_eq!(coord.state.lock().unwrap().condvar_sleepers, 0);

        // Verify unit barrier error aborts peers cleanly even if they sleep past spin limit.
        let err_res = std::thread::scope(|s| {
            let h0 = s.spawn(|| {
                std::thread::sleep(Duration::from_millis(1));
                coord.agree_narrow_prepare(0, Err("boom".into()))
            });
            let h1 = s.spawn(|| coord.agree_narrow_prepare(1, Ok(())));
            (h0.join().unwrap(), h1.join().unwrap())
        });
        assert!(err_res.0.is_err());
        assert!(err_res.1.is_err());
        assert_eq!(coord.state.lock().unwrap().condvar_sleepers, 0);
    }

    #[test]
    fn storm_prefill_burst_drains_up_to_storm_cap_and_is_noop_in_steady_state() {
        let mut manifest = dp_ep_manifest();
        let pf_idx = manifest.graphs.len();
        manifest.graphs.push(crate::execution::GraphDescriptor {
            name: "terminal_prefill4096".into(),
            kind: GraphKind::TerminalPrefill,
            sampling_mode: crate::execution::SamplingMode::General,
            handle: pf_idx + 1,
            batch_capacity: 1,
            token_capacity: 4096,
            prefill_capacity: 0,
            packed_token_capacity: 0,
            draft_tokens: 0,
            confidence_width: 0,
            estimated_duration_ns: 60_000_000,
            input_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
        });
        let dec_idx = manifest.graphs.len();
        manifest.graphs.push(crate::execution::GraphDescriptor {
            name: "spec-b32x8".into(),
            kind: GraphKind::Speculative,
            sampling_mode: crate::execution::SamplingMode::General,
            handle: dec_idx + 1,
            batch_capacity: 32,
            token_capacity: 8,
            prefill_capacity: 0,
            packed_token_capacity: 0,
            draft_tokens: 7,
            confidence_width: 7,
            estimated_duration_ns: 50_000_000,
            input_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
        });
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();

        let make_props = |ready_pf: usize, dec_lanes: usize, dec_wait: usize| -> Vec<DpEpRankProposal> {
            (0..4)
                .map(|_| DpEpRankProposal {
                    decode: Some(DecodeProposal {
                        graph_index: dec_idx,
                        lanes: dec_lanes,
                    }),
                    prefill: Some(PrefillProposal {
                        graph_index: pf_idx,
                        lanes: 1,
                        work_tokens: 4096,
                        packed: false,
                    }),
                    prefill_wait_waves: 0,
                    decode_wait_waves: dec_wait,
                    ready_prefill_lanes: ready_pf,
                    ..Default::default()
                })
                .collect()
        };

        // 1. Storm regime (`fleet_ready_prefill = 160 > fleet_ready_decode = 16`, full-fleet prefill):
        //    allows up to `STORM_MAX_DECODE_WAIT_WAVES` (3) consecutive prefill waves, then yields.
        for w in 0..STORM_MAX_DECODE_WAIT_WAVES {
            assert_eq!(
                decide_dp_ep_wave(&catalog, &make_props(40, 4, w), false),
                DpEpWaveDecision::Homogeneous { graph_index: pf_idx },
                "storm burst must continue full-fleet prefill at decode_wait_waves={w}"
            );
        }
        assert_eq!(
            decide_dp_ep_wave(&catalog, &make_props(40, 4, STORM_MAX_DECODE_WAIT_WAVES), false),
            DpEpWaveDecision::Homogeneous { graph_index: dec_idx },
            "storm burst must yield to decode once decode_wait_waves reaches STORM_MAX_DECODE_WAIT_WAVES"
        );

        // 2. Steady-state / decode-dominated regime (`fleet_ready_prefill = 16 <= fleet_ready_decode = 128`):
        //    strictly honors `MAX_DECODE_WAIT_WAVES` (1) and `required_wait = 1` (exact no-op).
        assert_eq!(
            decide_dp_ep_wave(&catalog, &make_props(4, 32, MAX_DECODE_WAIT_WAVES), false),
            DpEpWaveDecision::Homogeneous { graph_index: dec_idx },
            "steady-state decode-dominated regime must yield at MAX_DECODE_WAIT_WAVES"
        );
    }

    #[test]
    fn compatible_terminal_prefill_homogeneous_rescue_avoids_parking_smaller_peers() {
        let mut manifest = dp_ep_manifest();
        // Match Export 1f where `prefill256` is standalone FullMainOnly (no `terminal_prefill256`).
        manifest.graphs.retain(|g| g.name != "terminal_prefill256");
        manifest.graphs.push(graph(
            "terminal_prefill2048",
            GraphKind::TerminalPrefill,
            1,
            2048,
            0,
            0,
        ));
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        let term4096 = catalog
            .graphs
            .iter()
            .position(|g| {
                g.kind == GraphKind::TerminalPrefill && !g.packed_prefill && g.token_capacity == 4096
            })
            .unwrap();
        let term2048 = catalog
            .graphs
            .iter()
            .position(|g| {
                g.kind == GraphKind::TerminalPrefill && !g.packed_prefill && g.token_capacity == 2048
            })
            .unwrap();
        let pf256 = catalog
            .graphs
            .iter()
            .position(|g| {
                g.kind == GraphKind::Prefill
                    && !g.packed_prefill
                    && g.collective_class == CollectiveClass::FullMainOnly
                    && g.token_capacity == 256
            })
            .unwrap();
        let dec = catalog
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Speculative && g.batch_capacity == 4 && g.token_capacity == 8)
            .unwrap();

        // Ranks 0 & 1 offer `terminal_prefill4096` (3800 + 3600 = 7400), rank 2 offers
        // `terminal_prefill2048` (1900 — parked by `ep_hetero_recv_tokens = 8192`), and
        // rank 3 offers standalone `FullMainOnly` `prefill256` (200). Homogeneous rescue
        // on `terminal_prefill4096` clears all 4 ranks (9500 > 7600) with zero parked GPUs
        // and qualifies as full-fleet prefill (launches at `prefill_wait_waves = 1`).
        let props: Vec<DpEpRankProposal> = [
            (term4096, 3800usize),
            (term4096, 3600),
            (term2048, 1900),
            (pf256, 200),
        ]
        .into_iter()
        .map(|(gi, work)| DpEpRankProposal {
            prefill: Some(PrefillProposal {
                graph_index: gi,
                lanes: 1,
                work_tokens: work,
                packed: false,
            }),
            decode: Some(DecodeProposal {
                graph_index: dec,
                lanes: 4,
            }),
            prefill_wait_waves: 1,
            decode_wait_waves: 0,
            ..Default::default()
        })
        .collect();
        assert_eq!(
            decide_dp_ep_wave(&catalog, &props, false),
            DpEpWaveDecision::Homogeneous {
                graph_index: term4096,
            }
        );
        // Decode starvation guard remains strictly enforced.
        let mut decode_starved = props;
        for p in &mut decode_starved {
            p.decode_wait_waves = MAX_DECODE_WAIT_WAVES;
        }
        assert_eq!(
            decide_dp_ep_wave(&catalog, &decode_starved, false),
            DpEpWaveDecision::Homogeneous { graph_index: dec }
        );
    }

    #[test]
    fn encoder_only_down_bucket_homogeneous_rescue_lifts_parked_zero_live_peers() {
        let mut manifest = dp_ep_manifest();
        manifest.graphs.push(graph(
            "prefill2048",
            GraphKind::Prefill,
            1,
            2048,
            0,
            0,
        ));
        manifest.graphs.push(graph(
            "terminal_prefill2048",
            GraphKind::TerminalPrefill,
            1,
            2048,
            0,
            0,
        ));
        manifest.graphs.push(graph(
            "prefill3072",
            GraphKind::Prefill,
            1,
            3072,
            0,
            0,
        ));
        manifest.graphs.push(graph(
            "terminal_prefill3072",
            GraphKind::TerminalPrefill,
            1,
            3072,
            0,
            0,
        ));
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        let enc4096 = catalog
            .graphs
            .iter()
            .position(|g| {
                g.kind == GraphKind::Prefill
                    && !g.packed_prefill
                    && g.collective_class == CollectiveClass::EncoderOnly
                    && g.token_capacity == 4096
            })
            .unwrap();
        let enc3072 = catalog
            .graphs
            .iter()
            .position(|g| {
                g.kind == GraphKind::Prefill
                    && !g.packed_prefill
                    && g.collective_class == CollectiveClass::EncoderOnly
                    && g.token_capacity == 3072
            })
            .unwrap();
        let enc2048 = catalog
            .graphs
            .iter()
            .position(|g| {
                g.kind == GraphKind::Prefill
                    && !g.packed_prefill
                    && g.collective_class == CollectiveClass::EncoderOnly
                    && g.token_capacity == 2048
            })
            .unwrap();
        let dec = catalog
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Speculative && g.batch_capacity == 4 && g.token_capacity == 8)
            .unwrap();

        // 1. `[4096, 4096, 3072, 3072]` under `ep_hetero_recv_tokens = 8192`:
        //    Hetero admits only 2x4096 = 8192 and parks ranks 2..3 as ZeroLive.
        //    Down-bucket rescue elects `Homogeneous { prefill3072 }` (4x3072 = 12288 > 8192),
        //    keeping all 4 GPUs live and launching at full-fleet `prefill_wait_waves = 1`.
        let props_3072: Vec<DpEpRankProposal> = [
            (enc4096, 4096usize),
            (enc4096, 4096),
            (enc3072, 3072),
            (enc3072, 3072),
        ]
        .into_iter()
        .map(|(gi, work)| DpEpRankProposal {
            prefill: Some(PrefillProposal {
                graph_index: gi,
                lanes: 1,
                work_tokens: work,
                packed: false,
            }),
            decode: Some(DecodeProposal {
                graph_index: dec,
                lanes: 4,
            }),
            prefill_wait_waves: 1,
            decode_wait_waves: 0,
            ..Default::default()
        })
        .collect();
        assert_eq!(
            decide_dp_ep_wave(&catalog, &props_3072, false),
            DpEpWaveDecision::Homogeneous {
                graph_index: enc3072,
            }
        );

        // 2. `[4096, 4096, 2048, 2048]`: equal token total (4x2048 == 2x4096 == 8192)
        //    lifts all 4 GPUs out of ZeroLive into faster `Homogeneous { prefill2048 }`.
        let props_2048: Vec<DpEpRankProposal> = [
            (enc4096, 4096usize),
            (enc4096, 4096),
            (enc2048, 2048),
            (enc2048, 2048),
        ]
        .into_iter()
        .map(|(gi, work)| DpEpRankProposal {
            prefill: Some(PrefillProposal {
                graph_index: gi,
                lanes: 1,
                work_tokens: work,
                packed: false,
            }),
            decode: Some(DecodeProposal {
                graph_index: dec,
                lanes: 4,
            }),
            prefill_wait_waves: 1,
            decode_wait_waves: 0,
            ..Default::default()
        })
        .collect();
        assert_eq!(
            decide_dp_ep_wave(&catalog, &props_2048, false),
            DpEpWaveDecision::Homogeneous {
                graph_index: enc2048,
            }
        );

        // 3. When a wider EncoderOnly rank declares indivisible `prefill_spans` (e.g. multimodal
        //    image spans > 2048), down-bucketing into `enc2048` is disabled so that rank cannot
        //    drop to `ZeroLive`.
        let mut with_spans = props_2048.clone();
        with_spans[0].has_prefill_spans = true;
        with_spans[1].has_prefill_spans = true;
        let span_decision = decide_dp_ep_wave(&catalog, &with_spans, false);
        assert_ne!(
            span_decision,
            DpEpWaveDecision::Homogeneous {
                graph_index: enc2048,
            },
            "ranks with indivisible prefill_spans must not be down-bucketed into a narrower EncoderOnly graph"
        );
    }

    #[test]
    fn terminal_prefill_homog_rescue_clamps_work_tokens_to_winner_capacity() {
        let mut manifest = dp_ep_manifest();
        manifest.graphs.push(graph(
            "terminal_prefill2048",
            GraphKind::TerminalPrefill,
            1,
            2048,
            0,
            0,
        ));
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 4096,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        let term2048 = catalog
            .graphs
            .iter()
            .position(|g| {
                g.kind == GraphKind::TerminalPrefill && !g.packed_prefill && g.token_capacity == 2048
            })
            .unwrap();
        let term4096 = catalog
            .graphs
            .iter()
            .position(|g| {
                g.kind == GraphKind::TerminalPrefill && !g.packed_prefill && g.token_capacity == 4096
            })
            .unwrap();

        // Rank 0 is bypass-starved on `term2048` (2048 tok); rank 1 offers `term2048` with an
        // oversized work_tokens=3000 (clamped to win_cap=2048 in homogeneous accounting) while
        // rank 2 offers `term4096` (2048 tok) which does not fit under win_cap=2048. Hetero
        // admits rank 0 (2048) + rank 2 (2048) = 4096 tokens, which ties clamped homog
        // (2048 + 2048 = 4096) instead of falsely promoting to Homogeneous via unclamped 5048.
        let props = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: term2048,
                    lanes: 1,
                    work_tokens: 2048,
                    packed: false,
                }),
                prefill_bypass_waves: MAX_PREFILL_BYPASS_WAVES,
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: term2048,
                    lanes: 1,
                    work_tokens: 3000,
                    packed: false,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: term4096,
                    lanes: 1,
                    work_tokens: 2048,
                    packed: false,
                }),
                ..Default::default()
            },
            DpEpRankProposal::default(),
        ];
        assert!(
            matches!(
                decide_dp_ep_wave(&catalog, &props, false),
                DpEpWaveDecision::Hetero { .. }
            ),
            "clamped homog_prefill_tokens (4096) must not falsely outbid equal hetero_prefill_tokens (4096)"
        );
    }

    #[test]
    fn kv_watermark_defers_encoder_only_and_suppresses_storm_burst_only_when_local_decode_exists() {
        let manifest = dp_ep_manifest();
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        let enc4096 = catalog
            .graphs
            .iter()
            .position(|g| {
                g.kind == GraphKind::Prefill
                    && !g.packed_prefill
                    && g.collective_class == CollectiveClass::EncoderOnly
                    && g.token_capacity == 4096
            })
            .unwrap();
        let term4096 = catalog
            .graphs
            .iter()
            .position(|g| {
                g.kind == GraphKind::TerminalPrefill && !g.packed_prefill && g.token_capacity == 4096
            })
            .unwrap();
        let dec = catalog
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Speculative && g.batch_capacity == 4 && g.token_capacity == 8)
            .unwrap();

        // 1. Storm burst (`ready_prefill_lanes = 32 > 16 = ready_decode`) with healthy KV (10/100 free)
        //    fires `EncoderOnly` immediately at `prefill_wait = 0, decode_wait = 1`.
        let make_enc_storm = |kv_free: usize, pf_wait: usize, dec_wait: usize| -> Vec<DpEpRankProposal> {
            (0..4)
                .map(|_| DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: enc4096,
                        lanes: 1,
                        work_tokens: 4096,
                        packed: false,
                    }),
                    decode: Some(DecodeProposal {
                        graph_index: dec,
                        lanes: 4,
                    }),
                    ready_prefill_lanes: 8,
                    prefill_wait_waves: pf_wait,
                    decode_wait_waves: dec_wait,
                    kv_free_pages: kv_free,
                    kv_capacity_pages: 100,
                    ..Default::default()
                })
                .collect()
        };
        assert_eq!(
            decide_dp_ep_wave(&catalog, &make_enc_storm(10, 0, 1), false),
            DpEpWaveDecision::Homogeneous { graph_index: enc4096 },
            "at >=10% free KV, full-fleet EncoderOnly storm burst remains enabled"
        );

        // 2. Once any rank with local decode crosses <10% free KV (9/100), storm burst is
        //    suppressed and EncoderOnly yields to decode until KV_WATERMARK_PREFILL_WAIT_WAVES.
        for wait in 0..KV_WATERMARK_PREFILL_WAIT_WAVES {
            assert_eq!(
                decide_dp_ep_wave(&catalog, &make_enc_storm(9, wait, 0), false),
                DpEpWaveDecision::Homogeneous { graph_index: dec },
                "wait={wait} under 90% KV watermark must prioritize local decode drain"
            );
        }
        // At `KV_WATERMARK_PREFILL_WAIT_WAVES` with `decode_wait < MAX_DECODE_WAIT_WAVES`, prefill advances.
        assert_eq!(
            decide_dp_ep_wave(
                &catalog,
                &make_enc_storm(9, KV_WATERMARK_PREFILL_WAIT_WAVES, 0),
                false
            ),
            DpEpWaveDecision::Homogeneous { graph_index: enc4096 }
        );
        // Decode starvation guard still takes precedence when `decode_wait >= MAX_DECODE_WAIT_WAVES`.
        assert_eq!(
            decide_dp_ep_wave(
                &catalog,
                &make_enc_storm(9, KV_WATERMARK_PREFILL_WAIT_WAVES, MAX_DECODE_WAIT_WAVES),
                false
            ),
            DpEpWaveDecision::Homogeneous { graph_index: dec }
        );

        // 3. A kv-tight rank with ZERO local decode does NOT stall waiting on sibling decode.
        let mut tight_without_local_decode = make_enc_storm(50, 0, 0);
        tight_without_local_decode[0].kv_free_pages = 5;
        tight_without_local_decode[0].decode = None;
        assert_eq!(
            decide_dp_ep_wave(&catalog, &tight_without_local_decode, false),
            DpEpWaveDecision::Homogeneous { graph_index: enc4096 },
            "kv-tight rank without local decode must not defer EncoderOnly waiting on peer decode"
        );

        // 4. FullMainOnly TerminalPrefill waves are not deferred by the EncoderOnly KV watermark.
        let full_main_tight: Vec<DpEpRankProposal> = (0..4)
            .map(|_| DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: term4096,
                    lanes: 1,
                    work_tokens: 1024,
                    packed: false,
                }),
                decode: Some(DecodeProposal {
                    graph_index: dec,
                    lanes: 4,
                }),
                prefill_wait_waves: 1,
                kv_free_pages: 5,
                kv_capacity_pages: 100,
                ..Default::default()
            })
            .collect();
        assert_eq!(
            decide_dp_ep_wave(&catalog, &full_main_tight, false),
            DpEpWaveDecision::Homogeneous { graph_index: term4096 },
            "FullMainOnly TerminalPrefill must not be deferred by EncoderOnly KV watermark"
        );
    }

    #[test]
    fn dp8_ep8_encoder_down_bucket_refuses_to_drop_span_bearing_rank_to_zero_live() {
        // On a wider world (`W = 8`, `ep_hetero_recv_tokens = 8192`), 7 non-span ranks
        // down-bucketed onto `enc2048` yield `7 * 2048 = 14,336` tokens, which beats the
        // `Hetero` cap of `8,192` tokens (`2 * 4096`). Still, homogeneous down-bucket
        // rescue MUST NOT fire because rank 0 carries indivisible `has_prefill_spans` on
        // `enc4096` and would be dropped to `ZeroLive` by `Homogeneous { enc2048 }`.
        let mut manifest = dp_ep_manifest();
        manifest
            .graphs
            .push(graph("prefill2048", GraphKind::Prefill, 1, 2048, 0, 0));
        manifest.graphs.push(graph(
            "terminal_prefill2048",
            GraphKind::TerminalPrefill,
            1,
            2048,
            0,
            0,
        ));
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 8,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        let enc2048 = catalog
            .graphs
            .iter()
            .position(|g| {
                g.kind == GraphKind::Prefill && !g.packed_prefill && g.token_capacity == 2048
            })
            .unwrap();
        let enc4096 = catalog
            .graphs
            .iter()
            .position(|g| {
                g.kind == GraphKind::Prefill && !g.packed_prefill && g.token_capacity == 4096
            })
            .unwrap();

        let mut proposals: Vec<DpEpRankProposal> = (0..8)
            .map(|rank| DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: if rank < 2 { enc4096 } else { enc2048 },
                    lanes: 1,
                    work_tokens: if rank < 2 { 4096 } else { 2048 },
                    packed: false,
                }),
                ..Default::default()
            })
            .collect();

        // Without indivisible spans, all 8 ranks down-bucket cleanly onto `enc2048`.
        assert_eq!(
            decide_dp_ep_wave(&catalog, &proposals, false),
            DpEpWaveDecision::Homogeneous {
                graph_index: enc2048
            }
        );

        // Once rank 0 carries indivisible `prefill_spans`, `Homogeneous { enc2048 }`
        // would exclude rank 0 to `ZeroLive` even though the other 7 ranks total 14,336 > 8,192.
        // Down-bucket rescue must refuse and keep `Hetero` so rank 0 advances on `enc4096`.
        proposals[0].has_prefill_spans = true;
        let decision = decide_dp_ep_wave(&catalog, &proposals, false);
        assert_ne!(
            decision,
            DpEpWaveDecision::Homogeneous {
                graph_index: enc2048
            },
            "down-bucket homogeneous rescue must not drop span-bearing rank 0 to ZeroLive"
        );
        match decision {
            DpEpWaveDecision::Hetero { ref actions, .. } => {
                assert_eq!(
                    actions[0],
                    DpEpRankAction::Prefill {
                        graph_index: enc4096,
                        packed: false,
                    },
                    "span-bearing rank 0 must run its native enc4096 graph in Hetero"
                );
            }
            other => panic!("expected Hetero keeping rank 0 on enc4096, got {other:?}"),
        }
    }

    #[test]
    fn dp4_ep4_full_main_homog_rescue_refuses_to_homogenize_span_bearing_rank() {
        let mut manifest = dp_ep_manifest();
        manifest.graphs.push(graph(
            "terminal_prefill2048",
            GraphKind::TerminalPrefill,
            1,
            2048,
            0,
            0,
        ));
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 6144,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        let term2048 = catalog
            .graphs
            .iter()
            .position(|g| {
                g.kind == GraphKind::TerminalPrefill
                    && !g.packed_prefill
                    && g.token_capacity == 2048
            })
            .unwrap();
        let term4096 = catalog
            .graphs
            .iter()
            .position(|g| {
                g.kind == GraphKind::TerminalPrefill
                    && !g.packed_prefill
                    && g.token_capacity == 4096
            })
            .unwrap();

        // Rank 0 wins on `term2048` (`prefill_wait_waves = 2`); ranks 1..2 offer `term2048`
        // (1 parked by `ep_hetero_recv_tokens = 6144`); rank 3 carries indivisible spans on
        // `term4096` (work=4096). Homogenizing onto `term2048` would drop rank 3 to `ZeroLive`.
        let mut proposals = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: term2048,
                    lanes: 1,
                    work_tokens: 2048,
                    packed: false,
                }),
                prefill_wait_waves: 2,
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: term2048,
                    lanes: 1,
                    work_tokens: 2048,
                    packed: false,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: term2048,
                    lanes: 1,
                    work_tokens: 2048,
                    packed: false,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: term4096,
                    lanes: 1,
                    work_tokens: 4096,
                    packed: false,
                }),
                ..Default::default()
            },
        ];

        // Without `has_prefill_spans`, `Hetero` takes ranks 0 (2048) + 3 (4096) = 6144 tokens,
        // matching `Homogeneous { term2048 }` (3 * 2048 = 6144). With `work_tokens = 2048` on
        // 3 ranks and `work_tokens = 2500` on rank 3, `Hetero` takes 2048 + 2500 = 4548 < 6144,
        // so without spans `Homogeneous { term2048 }` wins, while with spans on rank 3 `Hetero`
        // must be retained so rank 3 runs its native `term4096`.
        proposals[3].prefill.as_mut().unwrap().work_tokens = 2500;
        assert_eq!(
            decide_dp_ep_wave(&catalog, &proposals, false),
            DpEpWaveDecision::Homogeneous {
                graph_index: term2048
            }
        );

        // Exact-graph span-bearing rank (rank 1 already proposes `term2048 == win_prefill`)
        // MUST keep `FullMainOnly` homogeneous rescue available because rank 1 runs its own
        // proposed graph unchanged.
        proposals[1].has_prefill_spans = true;
        assert_eq!(
            decide_dp_ep_wave(&catalog, &proposals, false),
            DpEpWaveDecision::Homogeneous {
                graph_index: term2048
            },
            "exact-graph span-bearing rank must not block FullMainOnly homogeneous rescue"
        );
        proposals[1].has_prefill_spans = false;

        proposals[3].has_prefill_spans = true;
        match decide_dp_ep_wave(&catalog, &proposals, false) {
            DpEpWaveDecision::Hetero { actions, .. } => {
                assert_eq!(
                    actions[3],
                    DpEpRankAction::Prefill {
                        graph_index: term4096,
                        packed: false,
                    }
                );
            }
            other => {
                panic!("expected Hetero keeping span-bearing rank 3 on term4096, got {other:?}")
            }
        }
    }

    #[test]
    fn dp4_ep4_full_fleet_packed_homog_refuses_span_bearing_non_matching_rank() {
        let mut manifest = dp_ep_manifest();
        manifest.graphs.push(graph(
            "packed_term_b4_w256_p1024",
            GraphKind::TerminalPrefill,
            4,
            256,
            1024,
            0,
        ));
        manifest.graphs.push(graph(
            "packed_term_b8_w256_p2048",
            GraphKind::TerminalPrefill,
            8,
            256,
            2048,
            0,
        ));
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 12288,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        let small_packed = manifest
            .graphs
            .iter()
            .position(|g| g.name == "packed_term_b4_w256_p1024")
            .unwrap();
        let wide_packed = manifest
            .graphs
            .iter()
            .position(|g| g.name == "packed_term_b8_w256_p2048")
            .unwrap();

        let mut proposals = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: wide_packed,
                    lanes: 8,
                    work_tokens: 2048,
                    packed: true,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: small_packed,
                    lanes: 4,
                    work_tokens: 1024,
                    packed: true,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: small_packed,
                    lanes: 4,
                    work_tokens: 1024,
                    packed: true,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: small_packed,
                    lanes: 4,
                    work_tokens: 1024,
                    packed: true,
                }),
                ..Default::default()
            },
        ];

        // Without `has_prefill_spans`, saturated narrower packed ranks promote to `Homogeneous`.
        assert_eq!(
            decide_dp_ep_wave(&catalog, &proposals, false),
            DpEpWaveDecision::Homogeneous {
                graph_index: wide_packed
            }
        );

        // Exact-graph span-bearing rank (rank 0 already proposes `wide_packed == win_prefill`)
        // keeps full-fleet packed homogenization available.
        proposals[0].has_prefill_spans = true;
        assert_eq!(
            decide_dp_ep_wave(&catalog, &proposals, false),
            DpEpWaveDecision::Homogeneous {
                graph_index: wide_packed
            },
            "exact-graph span-bearing winner rank must not block full-fleet packed homogenization"
        );
        proposals[0].has_prefill_spans = false;

        // With `has_prefill_spans` on non-matching rank 1, full-fleet packed homogenization
        // refuses and keeps `Hetero` so rank 1 runs its native `small_packed` graph.
        proposals[1].has_prefill_spans = true;
        match decide_dp_ep_wave(&catalog, &proposals, false) {
            DpEpWaveDecision::Hetero { actions, .. } => {
                assert_eq!(
                    actions[1],
                    DpEpRankAction::Prefill {
                        graph_index: small_packed,
                        packed: true,
                    }
                );
            }
            other => {
                panic!("expected Hetero keeping span-bearing rank 1 on small_packed, got {other:?}")
            }
        }
    }

    #[test]
    fn wide_to_narrow_downshift_enforces_hysteresis_cooldown_reprefill_cap_veto_and_panic_abort() {
        let mut manifest = dp_ep_manifest();
        manifest
            .graphs
            .push(graph("narrow-prefill256", GraphKind::Prefill, 1, 256, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-decode1", GraphKind::Decode, 1, 1, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-resume1", GraphKind::Resume, 1, 1, 0, 0));
        manifest
            .graphs
            .push(graph("narrow-speculative1x1", GraphKind::Speculative, 1, 1, 1, 0));
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 32,
            },
        )
        .unwrap();
        let coord = Arc::new(DpEpCoordinator::new(catalog));
        let stop = Arc::new(AtomicBool::new(false));

        // Verify `max_active_lanes` sizing for both no-host-store (half) and shared-host-store (3/4).
        assert_eq!(WideDownshiftConfig::for_dual_catalog(false).max_active_lanes(32), 16);
        assert_eq!(WideDownshiftConfig::for_dual_catalog(true).max_active_lanes(32), 24);
        assert_eq!(WideDownshiftConfig::for_dual_catalog(false).max_active_lanes(2), 1);
        assert_eq!(WideDownshiftConfig::for_dual_catalog(false).max_active_lanes(0), 0);

        coord.set_wide_downshift_config(WideDownshiftConfig {
            hysteresis_waves: 3,
            cooldown_waves: 2,
            max_reprefill_tokens: 100_000,
            min_remaining_tokens: 16,
            shared_host_store: false,
        });

        // Transition Narrow -> Wide arms the 2-wave cooldown.
        let mut handles = Vec::new();
        for rank in 0..4 {
            let c = coord.clone();
            let s = stop.clone();
            handles.push(std::thread::spawn(move || {
                c.agree_narrow_cycle(rank, NarrowRankStatus::default(), &s, |_, cancels, _, _, _| {
                    NarrowCycleDecision::TransitionToWide { cancels }
                })
                .unwrap()
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(coord.mode(), ExecutionMode::Wide);

        let run_wave = |statuses: [WideDownshiftRankStatus; 4], allow_downshift: bool| {
            let mut hs = Vec::new();
            for rank in 0..4 {
                let c = coord.clone();
                let s = stop.clone();
                let st = statuses[rank];
                hs.push(std::thread::spawn(move || {
                    let mut p = DpEpRankProposal::default();
                    if st.active_slots > 0 {
                        p.decode = Some(DecodeProposal {
                            graph_index: 10,
                            lanes: st.active_slots,
                        });
                    }
                    c.agree_wave_with_downshift(
                        rank,
                        p,
                        st,
                        &s,
                        || false,
                        move |active, max| allow_downshift && active <= max,
                    )
                    .unwrap()
                }));
            }
            let out: Vec<DpEpWaveOutcome> = hs.into_iter().map(|h| h.join().unwrap()).collect();
            for item in &out[1..] {
                assert_eq!(*item, out[0], "all ranks must receive identical wave outcome");
            }
            out.into_iter().next().unwrap()
        };

        let eligible_low = [
            WideDownshiftRankStatus {
                rank_idle: false,
                active_slots: 2,
                active_context_tokens: 20_000,
                max_remaining_tokens: 64,
                eligible: true,
            },
            WideDownshiftRankStatus {
                rank_idle: true,
                active_slots: 0,
                active_context_tokens: 0,
                max_remaining_tokens: 0,
                eligible: true,
            },
            WideDownshiftRankStatus {
                rank_idle: false,
                active_slots: 2,
                active_context_tokens: 20_000,
                max_remaining_tokens: 48,
                eligible: true,
            },
            WideDownshiftRankStatus {
                rank_idle: true,
                active_slots: 0,
                active_context_tokens: 0,
                max_remaining_tokens: 0,
                eligible: true,
            },
        ];

        // 1. Cooldown suppresses 2 eligible waves before hysteresis starts counting.
        for _ in 0..2 {
            let out = run_wave(eligible_low, true);
            assert!(!out.live_downshift);
            assert_eq!(coord.mode(), ExecutionMode::Wide);
        }

        // 2. Two eligible waves build streak to 2/3, then a high-context wave (> 100k tokens)
        //    resets streak back to 0 without downshifting.
        for _ in 0..2 {
            let out = run_wave(eligible_low, true);
            assert!(!out.live_downshift);
        }
        let mut too_much_context = eligible_low;
        too_much_context[0].active_context_tokens = 120_000;
        let out = run_wave(too_much_context, true);
        assert!(!out.live_downshift);
        assert_eq!(coord.mode(), ExecutionMode::Wide);

        // 3. Low `max_remaining_tokens` (< 16) also refuses downshift.
        let mut almost_done = eligible_low;
        almost_done[0].max_remaining_tokens = 8;
        almost_done[2].max_remaining_tokens = 4;
        assert!(!run_wave(almost_done, true).live_downshift);

        // 4. Ingress veto (`allow_downshift = false`) on wave 3 resets streak and executes Wide.
        for _ in 0..2 {
            assert!(!run_wave(eligible_low, true).live_downshift);
        }
        let vetoed = run_wave(eligible_low, false);
        assert!(!vetoed.live_downshift);
        assert_ne!(vetoed.decision, DpEpWaveDecision::ReturnToNarrow);
        assert_eq!(coord.mode(), ExecutionMode::Wide);

        // 5. Three consecutive eligible waves with ingress allowing downshift trigger live
        //    `ReturnToNarrow { live_downshift: true }` and flip coordinator mode to Narrow!
        for _ in 0..2 {
            assert!(!run_wave(eligible_low, true).live_downshift);
        }
        let downshift = run_wave(eligible_low, true);
        assert_eq!(downshift.decision, DpEpWaveDecision::ReturnToNarrow);
        assert!(downshift.live_downshift);
        assert_eq!(coord.mode(), ExecutionMode::Narrow);

        // 6. With `shared_host_store = true`, context tokens > `max_reprefill_tokens` and
        //    occupancy up to 24 (3/4 of 32) are permitted once hysteresis completes.
        coord.set_wide_downshift_config(WideDownshiftConfig {
            hysteresis_waves: 1,
            cooldown_waves: 0,
            max_reprefill_tokens: 100_000,
            min_remaining_tokens: 16,
            shared_host_store: true,
        });
        let mut hs = Vec::new();
        for rank in 0..4 {
            let c = coord.clone();
            let s = stop.clone();
            hs.push(std::thread::spawn(move || {
                c.agree_narrow_cycle(rank, NarrowRankStatus::default(), &s, |_, cancels, _, _, _| {
                    NarrowCycleDecision::TransitionToWide { cancels }
                })
                .unwrap()
            }));
        }
        for h in hs {
            h.join().unwrap();
        }
        let mut host_store_wave = [WideDownshiftRankStatus {
            rank_idle: false,
            active_slots: 6, // 4 * 6 = 24 <= 24 (3/4 of 32)
            active_context_tokens: 250_000, // 1M total > 100k reprefill cap, allowed with host store!
            max_remaining_tokens: 64,
            eligible: true,
        }; 4];
        let out = run_wave(host_store_wave, true);
        assert_eq!(out.decision, DpEpWaveDecision::ReturnToNarrow);
        assert!(out.live_downshift);
        assert_eq!(coord.mode(), ExecutionMode::Narrow);

        // 7. Panic inside `can_downshift_narrow` aborts all peer ranks without deadlock.
        let mut hs = Vec::new();
        for rank in 0..4 {
            let c = coord.clone();
            let s = stop.clone();
            hs.push(std::thread::spawn(move || {
                c.agree_narrow_cycle(rank, NarrowRankStatus::default(), &s, |_, cancels, _, _, _| {
                    NarrowCycleDecision::TransitionToWide { cancels }
                })
                .unwrap()
            }));
        }
        for h in hs {
            h.join().unwrap();
        }
        host_store_wave[0].active_slots = 1;
        let mut panic_hs = Vec::new();
        for rank in 0..4 {
            let c = coord.clone();
            let s = stop.clone();
            let st = host_store_wave[rank];
            panic_hs.push(std::thread::spawn(move || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    c.agree_wave_with_downshift(
                        rank,
                        DpEpRankProposal::default(),
                        st,
                        &s,
                        || false,
                        |_, _| panic!("simulated downshift callback panic"),
                    )
                }))
            }));
        }
        let mut saw_panic = 0usize;
        let mut saw_abort = 0usize;
        for h in panic_hs {
            match h.join().unwrap() {
                Err(_) => saw_panic += 1,
                Ok(Err(_)) => saw_abort += 1,
                Ok(Ok(other)) => panic!("expected panic or abort, got {other:?}"),
            }
        }
        assert_eq!(saw_panic, 1);
        assert_eq!(saw_abort, 3);
        assert!(coord.is_aborted().is_some());
    }

    #[test]
    fn dp_ep_narrow_escalation_reported_ranks_and_small_buf_match_legacy_oracles() {
        fn legacy_should_escalate(
            per_rank_work: &[&[NarrowOwnedPrefillWork]],
            prefill_chunk_size: usize,
        ) -> bool {
            let world_size = per_rank_work.len();
            if world_size < 2 || prefill_chunk_size == 0 {
                return false;
            }
            let threshold = world_size
                .saturating_mul(prefill_chunk_size)
                .saturating_mul(NARROW_PREFILL_ESCALATION_CHUNKS_PER_RANK);
            let mut unique_prefixes: Vec<(u64, usize, usize)> = Vec::new();
            for (rank, items) in per_rank_work.iter().enumerate() {
                for item in *items {
                    if item.uncached_tokens == 0 {
                        continue;
                    }
                    if let Some(existing) = unique_prefixes
                        .iter_mut()
                        .find(|(hash, _, _)| *hash == item.prefix_hash)
                    {
                        if item.uncached_tokens > existing.2 {
                            existing.1 = rank;
                            existing.2 = item.uncached_tokens;
                        }
                    } else {
                        unique_prefixes.push((item.prefix_hash, rank, item.uncached_tokens));
                    }
                }
            }
            if unique_prefixes.len() < 2 {
                return false;
            }
            let mut per_owner_tokens = vec![0usize; world_size];
            for (_, owner_rank, tokens) in unique_prefixes {
                per_owner_tokens[owner_rank] = per_owner_tokens[owner_rank].saturating_add(tokens);
            }
            let active_owners = per_owner_tokens.iter().filter(|&&t| t > 0).count();
            if active_owners < 2 {
                return false;
            }
            let total_tokens: usize = per_owner_tokens
                .iter()
                .copied()
                .fold(0usize, usize::saturating_add);
            let max_owner_tokens = per_owner_tokens.iter().copied().max().unwrap_or(0);
            let parallelizable_tokens = total_tokens.saturating_sub(max_owner_tokens);
            parallelizable_tokens >= threshold
        }

        // 0. Independent hand-checked boundary, tie-break, saturation, and
        //    TLS scratch retention cases (not derived from `legacy_should_escalate`).
        {
            let chunk = 100usize;
            let threshold = 2 * chunk * NARROW_PREFILL_ESCALATION_CHUNKS_PER_RANK;
            let work = |prefix_hash: u64, uncached_tokens: usize| NarrowOwnedPrefillWork {
                prefix_hash,
                uncached_tokens,
            };
            // World size < 2 or zero chunk never escalates.
            assert!(!should_escalate_narrow_prefill_burst(&[], chunk));
            assert!(!should_escalate_narrow_prefill_burst(
                &[&[work(1, threshold), work(2, threshold)]],
                chunk,
            ));
            assert!(!should_escalate_narrow_prefill_burst(
                &[&[work(1, threshold)], &[work(2, threshold)]],
                0,
            ));
            // Zero-token items are ignored: only one active prefix remains.
            assert!(!should_escalate_narrow_prefill_burst(
                &[&[work(1, threshold)], &[work(2, 0)]],
                chunk,
            ));
            // Multiple distinct prefixes owned by a single rank never escalate.
            assert!(!should_escalate_narrow_prefill_burst(
                &[&[work(1, threshold), work(2, threshold)], &[]],
                chunk,
            ));
            // Exact threshold boundary: `threshold - 1` stays narrow, `threshold` escalates.
            assert!(!should_escalate_narrow_prefill_burst(
                &[&[work(1, threshold)], &[work(2, threshold - 1)]],
                chunk,
            ));
            assert!(should_escalate_narrow_prefill_burst(
                &[&[work(1, threshold)], &[work(2, threshold)]],
                chunk,
            ));
            // Duplicate-prefix tie-break: equal tokens keep the earlier rank (active_owners == 1),
            // whereas strictly greater tokens transfer ownership to the later rank. Exercise both
            // the inline (`<= 8` items) and TLS hash-map (`> 8` items, via 8 zero-token pad items)
            // paths.
            for &pad_zeros in &[0usize, 8usize] {
                let mut r0: Vec<NarrowOwnedPrefillWork> =
                    (0..pad_zeros).map(|i| work(1_000 + i as u64, 0)).collect();
                r0.push(work(1, threshold));
                r0.push(work(2, threshold));
                let r1_tie = [work(2, threshold)];
                assert!(
                    !should_escalate_narrow_prefill_burst(&[&r0, &r1_tie], chunk),
                    "equal-token tie must stay on earlier rank (pad_zeros={pad_zeros})"
                );
                let r1_win = [work(2, threshold + 1)];
                assert!(
                    should_escalate_narrow_prefill_burst(&[&r0, &r1_win], chunk),
                    "strictly larger token count must transfer ownership (pad_zeros={pad_zeros})"
                );
                // Saturation: two owners at `usize::MAX / 2 + 10` saturate `total_tokens` to
                // `usize::MAX`, leaving `parallelizable_tokens = usize::MAX - max >= threshold`.
                let mut s0: Vec<NarrowOwnedPrefillWork> =
                    (0..pad_zeros).map(|i| work(2_000 + i as u64, 0)).collect();
                s0.push(work(10, usize::MAX / 2 + 10));
                let s1 = [work(11, usize::MAX / 2 + 10)];
                assert!(
                    should_escalate_narrow_prefill_burst(&[&s0, &s1], chunk),
                    "balanced saturation must escalate (pad_zeros={pad_zeros})"
                );
                // Saturation: one owner at `usize::MAX` saturates both `total_tokens` and
                // `max_owner_tokens` to `usize::MAX`, so `parallelizable_tokens == 0 < threshold`.
                let mut d0: Vec<NarrowOwnedPrefillWork> =
                    (0..pad_zeros).map(|i| work(3_000 + i as u64, 0)).collect();
                d0.push(work(20, usize::MAX));
                let d1 = [work(21, threshold)];
                assert!(
                    !should_escalate_narrow_prefill_burst(&[&d0, &d1], chunk),
                    "single-owner usize::MAX saturation collapses parallelizable_tokens to 0 (pad_zeros={pad_zeros})"
                );
            }
            // Outlier burst above `NARROW_BURST_PREFIX_SCRATCH_MAX_CAP` shrinks back cleanly.
            let big_r0: Vec<NarrowOwnedPrefillWork> = (0..5_000u64).map(|h| work(h, 512)).collect();
            let big_r1: Vec<NarrowOwnedPrefillWork> =
                (5_000..10_000u64).map(|h| work(h, 512)).collect();
            assert!(should_escalate_narrow_prefill_burst(
                &[&big_r0, &big_r1],
                chunk,
            ));
            NARROW_BURST_PREFIX_SCRATCH.with(|cell| {
                let scratch = cell.borrow();
                assert!(scratch.is_empty());
                assert!(
                    scratch.capacity() <= NARROW_BURST_PREFIX_SCRATCH_MAX_CAP,
                    "scratch capacity {} exceeded cap {}",
                    scratch.capacity(),
                    NARROW_BURST_PREFIX_SCRATCH_MAX_CAP
                );
            });
            // Subsequent small check still matches expected result after shrink.
            assert!(should_escalate_narrow_prefill_burst(
                &[&[work(1, threshold)], &[work(2, threshold)]],
                chunk,
            ));
        }

        // 1. Randomized differential parity of `should_escalate_narrow_prefill_burst`
        //    across inline (<=8 items), map (>8 items), stack owners (<=16 ranks),
        //    and heap-spill owners (>16 ranks up to 70), including saturation & ties.
        let mut rng = 0x5EED_C0DE_CAFE_BABEu64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for &world in &[1usize, 2, 4, 8, 16, 20, 64, 65, 70] {
            for trial in 0..48usize {
                let per_rank_cap = match trial % 4 {
                    0 => 2,
                    1 => 5,
                    2 => 24,
                    _ => 64,
                };
                let hash_domain = ((next_u64() as usize) % 64).max(1) as u64;
                let mut owned: Vec<Vec<NarrowOwnedPrefillWork>> = Vec::with_capacity(world);
                for _ in 0..world {
                    let len = (next_u64() as usize) % (per_rank_cap + 1);
                    let mut v = Vec::with_capacity(len);
                    for _ in 0..len {
                        let h = next_u64() % hash_domain;
                        let toks = if next_u64().is_multiple_of(7) {
                            0
                        } else if next_u64().is_multiple_of(19) {
                            usize::MAX / 2
                        } else {
                            ((next_u64() as usize) % 24_000) + 1
                        };
                        v.push(NarrowOwnedPrefillWork {
                            prefix_hash: h,
                            uncached_tokens: toks,
                        });
                    }
                    owned.push(v);
                }
                let slices: Vec<&[NarrowOwnedPrefillWork]> =
                    owned.iter().map(Vec::as_slice).collect();
                let chunk = if trial == 0 { 0 } else { 4096 };
                assert_eq!(
                    should_escalate_narrow_prefill_burst(&slices, chunk),
                    legacy_should_escalate(&slices, chunk),
                    "world={world} trial={trial}"
                );
            }
        }

        // 2. `ReportedRanks` bitmask (<=64) vs wide (>64) + tag-scoped prune parity
        //    on `DpEpSplitWorldController::record_outcome`.
        for &world in &[1usize, 4, 64, 65, 70] {
            let mut rr = ReportedRanks::new(world);
            let mut ref_flags = vec![false; world];
            for r in [0, world - 1, world / 2, 0, world - 1] {
                let got = rr.mark(r);
                let want = !ref_flags[r];
                ref_flags[r] = true;
                assert_eq!(got, want, "world={world} rank={r}");
            }
            let mut ctrl = DpEpSplitWorldController::new(world);
            // Interleave non-chained wave 10 and chained wave (bit63 | 2) so chained
            // arrivals never prune non-chained entries and stale wave 1 gets pruned at wave 10.
            let mk_out = |wave_step: u64| DpEpSplitRankOutcome {
                wave_step,
                batch: 8,
                token_capacity: 6,
                draft_tokens: 5,
                packed: 48,
                submitted_lanes: 4,
                emitted_tokens: 12,
                wall_us: 1000,
                steady: true,
            };
            ctrl.record_outcome(0, mk_out(1));
            ctrl.record_outcome(0, mk_out((1u64 << 63) | 2));
            if world == 1 {
                assert!(ctrl.pending_outcomes.is_empty());
                continue;
            }
            assert_eq!(ctrl.pending_outcomes.len(), 2);
            // Wave 10 (floor=6) prunes non-chained wave 1, keeps chained wave (bit63 | 2).
            ctrl.record_outcome(0, mk_out(10));
            assert!(!ctrl.has_pending_outcome(1));
            assert!(ctrl.has_pending_outcome((1u64 << 63) | 2));
            assert!(ctrl.has_pending_outcome(10));
            // Complete wave 10 across all ranks (including duplicate rank-0 arrival ignored).
            ctrl.record_outcome(0, mk_out(10));
            for r in 1..world {
                ctrl.record_outcome(r, mk_out(10));
            }
            assert!(!ctrl.has_pending_outcome(10));
            assert!(ctrl.has_pending_outcome((1u64 << 63) | 2));
        }

        // 3. `SmallCopyBuf` inline-to-heap spill + retain parity.
        let mut buf: SmallCopyBuf<usize, 16> = SmallCopyBuf::new(0);
        for i in 0..24 {
            buf.push(i);
        }
        buf.retain(|&x| x % 2 == 0);
        let expected: Vec<usize> = (0..24).filter(|x| x % 2 == 0).collect();
        assert_eq!(buf.as_slice(), expected.as_slice());
    }

    #[test]
    #[ignore = "CPU release microbenchmark for dp_ep narrow escalation, hetero wave election, and split outcome tracking"]
    fn bench_dp_ep_high_concurrency_scaling() {
        use std::hint::black_box;

        // 1. `should_escalate_narrow_prefill_burst` across C64 / C256 / C1024 / C2048 distinct cold bursts.
        for &(label, per_rank, iters) in &[
            ("C64", 16usize, 40_000usize),
            ("C256", 64, 8_000),
            ("C1024", 256, 1_500),
            ("C2048", 512, 400),
        ] {
            let owned: Vec<Vec<NarrowOwnedPrefillWork>> = (0..4usize)
                .map(|r| {
                    (0..per_rank)
                        .map(|i| NarrowOwnedPrefillWork {
                            prefix_hash: ((r as u64) << 32) ^ (i as u64) ^ 0x9e37_79b9_7f4a_7c15,
                            uncached_tokens: 2_048 + (i % 512),
                        })
                        .collect()
                })
                .collect();
            let slices: Vec<&[NarrowOwnedPrefillWork]> = owned.iter().map(Vec::as_slice).collect();
            let mut hits = 0u64;
            let mut digest = 0x243f_6a88_85a3_08d3u64;
            let t0 = Instant::now();
            for iter in 0..iters {
                let escalated = should_escalate_narrow_prefill_burst(black_box(&slices), 4096);
                if escalated {
                    hits += 1;
                }
                digest = dp_ep_mix64(digest ^ ((iter as u64) << 1) ^ u64::from(escalated));
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!("BENCH_DP_EP_ESCALATE_{label} us={us:.2} digest={digest:#018x} hits={hits}");
        }

        // 2. `try_decide_hetero_prefill_wave` (DP4-EP4 hetero split + homogeneous rescue).
        let mut manifest = dp_ep_manifest();
        manifest
            .graphs
            .push(graph("decode64", GraphKind::Decode, 64, 1, 0, 0));
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 8192,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        let pf_idx = catalog
            .graphs
            .iter()
            .position(|g| {
                g.collective_class == CollectiveClass::FullMainOnly
                    && g.single_strip
                    && matches!(g.kind, GraphKind::TerminalPrefill | GraphKind::Prefill)
            })
            .expect("FullMainOnly single-strip prefill in dp_ep_manifest");
        let dec_idx = catalog
            .graphs
            .iter()
            .position(|g| {
                g.kind == GraphKind::Decode
                    && g.collective_class == CollectiveClass::FullMainOnly
                    && g.single_strip
            })
            .expect("FullMainOnly single-strip decode in dp_ep_manifest");
        let win_pf = PrefillProposal {
            graph_index: pf_idx,
            lanes: 1,
            work_tokens: 1024,
            packed: false,
        };
        let mut mixed_props = vec![DpEpRankProposal::default(); 4];
        mixed_props[0].prefill = Some(win_pf);
        for (r, p) in mixed_props.iter_mut().enumerate().skip(1) {
            p.decode = Some(DecodeProposal {
                graph_index: dec_idx,
                lanes: 16 + r,
            });
            p.decode_wait_waves = r;
        }
        let mut homog_props = vec![DpEpRankProposal::default(); 4];
        for p in &mut homog_props {
            p.prefill = Some(win_pf);
        }
        const WAVE_ITERS: usize = 200_000;
        let fold_action = |acc: u64, rank: usize, action: DpEpRankAction| -> u64 {
            let (tag, payload) = match action {
                DpEpRankAction::Prefill {
                    graph_index,
                    packed,
                } => (1u64, ((graph_index as u64) << 1) | u64::from(packed)),
                DpEpRankAction::Decode { graph_index } => (2u64, graph_index as u64),
                DpEpRankAction::SpecWidthOne { graph_index } => (3u64, graph_index as u64),
                DpEpRankAction::SplitVerify { verify_budget } => (4u64, verify_budget as u64),
                DpEpRankAction::ZeroLive { graph_index } => (5u64, graph_index as u64),
            };
            dp_ep_mix64(acc ^ ((rank as u64) << 40) ^ (tag << 32) ^ payload)
        };
        let mut wave_digest = 0x1319_8a2e_0370_7344u64;
        let t_wave = Instant::now();
        for iter in 0..WAVE_ITERS {
            match try_decide_hetero_prefill_wave(&catalog, black_box(&mixed_props), 0, win_pf) {
                Some(DpEpWaveDecision::Hetero { class, actions }) => {
                    let class_tag = match class {
                        CollectiveClass::RankLocal => 1u64,
                        CollectiveClass::EncoderOnly => 2u64,
                        CollectiveClass::FullMainOnly => 3u64,
                        CollectiveClass::DraftOnly => 4u64,
                        CollectiveClass::DraftAndMain => 5u64,
                    };
                    wave_digest = dp_ep_mix64(
                        wave_digest
                            ^ ((iter as u64) << 8)
                            ^ (class_tag << 4)
                            ^ actions.len() as u64,
                    );
                    for (rank, action) in actions.into_iter().enumerate() {
                        wave_digest = fold_action(wave_digest, rank, action);
                    }
                }
                _ => {
                    wave_digest = dp_ep_mix64(wave_digest ^ ((iter as u64) << 8) ^ 0xff);
                }
            }
            let homog_none =
                try_decide_hetero_prefill_wave(&catalog, black_box(&homog_props), 0, win_pf)
                    .is_none();
            wave_digest = dp_ep_mix64(wave_digest ^ u64::from(homog_none));
        }
        let wave_ns = t_wave.elapsed().as_secs_f64() * 1e9 / WAVE_ITERS as f64;

        // 3. `DpEpSplitWorldController::record_outcome` (DP4-EP4 steady waves).
        const OUT_ITERS: usize = 100_000;
        let mut ctrl = DpEpSplitWorldController::new(4);
        let t_out = Instant::now();
        for step in 1..=(OUT_ITERS as u64) {
            for r in 0..4 {
                ctrl.record_outcome(
                    r,
                    DpEpSplitRankOutcome {
                        wave_step: step,
                        batch: 64,
                        token_capacity: 6,
                        draft_tokens: 5,
                        packed: 384,
                        submitted_lanes: 32,
                        emitted_tokens: 96,
                        wall_us: 12_000,
                        steady: true,
                    },
                );
            }
        }
        let out_ns = t_out.elapsed().as_secs_f64() * 1e9 / OUT_ITERS as f64;
        let mut sorted_rungs: Vec<((usize, usize, usize, usize, usize), &SplitRungTiming)> = ctrl
            .buckets
            .iter()
            .flat_map(|(&(b, tc, dt, l), bucket)| {
                bucket.rungs.iter().map(move |&(p, ref s)| ((b, tc, dt, p, l), s))
            })
            .collect();
        sorted_rungs.sort_unstable_by_key(|&(k, _)| k);
        let mut out_digest = 0xa409_3822_299f_31d0u64;
        let mut out_attempts = 0u64;
        for ((b, tc, dt, p, l), s) in sorted_rungs {
            out_attempts += s.total_attempts;
            out_digest = dp_ep_mix64(
                out_digest
                    ^ ((b as u64) << 48)
                    ^ ((tc as u64) << 32)
                    ^ ((dt as u64) << 16)
                    ^ (p as u64)
                    ^ ((l as u64) << 8),
            );
            out_digest = dp_ep_mix64(
                out_digest
                    ^ s.total_attempts
                    ^ (s.steady_samples << 17)
                    ^ s.wall_median
                    ^ s.last_used_step,
            );
        }
        println!(
            "BENCH_DP_EP_WAVE_AND_OUTCOME hetero_pair_ns={wave_ns:.1} record_4ranks_ns={out_ns:.1} digest=({wave_digest:#018x},{out_digest:#018x}) attempts={out_attempts}"
        );
    }

    /// Reference pre-change streaming `XxHash3_64::with_seed` fingerprinter for bit-exact
    /// differential verification and A/B benchmarking.
    fn ref_prefix_fingerprints_streaming(tokens: &[u32]) -> (Vec<(usize, u64)>, u64) {
        let full_blocks = tokens.len() / ROUTER_PREFIX_BLOCK_TOKENS;
        let rem = tokens.len() % ROUTER_PREFIX_BLOCK_TOKENS;
        let mut out = Vec::with_capacity(full_blocks + usize::from(rem > 0));
        let mut prev = 0u64;
        let mut block_bytes = [0u8; ROUTER_PREFIX_BLOCK_TOKENS * 4];
        for (idx, chunk) in tokens.chunks_exact(ROUTER_PREFIX_BLOCK_TOKENS).enumerate() {
            for (dst, &tok) in block_bytes.chunks_exact_mut(4).zip(chunk) {
                dst.copy_from_slice(&tok.to_le_bytes());
            }
            let len = (idx + 1) * ROUTER_PREFIX_BLOCK_TOKENS;
            let mut h = XxHash3_64::with_seed(prev);
            h.write(&(len as u64).to_le_bytes());
            h.write(&block_bytes);
            prev = h.finish();
            out.push((len, prev));
        }
        if rem > 0 {
            let tail = &tokens[full_blocks * ROUTER_PREFIX_BLOCK_TOKENS..];
            let mut h = XxHash3_64::with_seed(prev);
            h.write(&(tokens.len() as u64).to_le_bytes());
            let byte_len = rem * 4;
            for (dst, &tok) in block_bytes[..byte_len].chunks_exact_mut(4).zip(tail) {
                dst.copy_from_slice(&tok.to_le_bytes());
            }
            h.write(&block_bytes[..byte_len]);
            let full_hash = h.finish();
            out.push((tokens.len(), full_hash));
            (out, full_hash)
        } else if tokens.is_empty() {
            let mut h = XxHash3_64::with_seed(0);
            h.write(&0u64.to_le_bytes());
            (out, h.finish())
        } else {
            (out, prev)
        }
    }

    #[test]
    fn prefix_fingerprints_oneshot_matches_streaming_xxh3_bit_for_bit() {
        let mut scratch = Vec::new();
        // Sweep every length 0..=160 (covering every tail mod 64, including the 32-token /
        // 128-byte and 58..61-token / 240-byte `twox-hash` XXH3 cutoff boundaries) plus a
        // multi-block grid up to 8,255 tokens.
        let mut lengths: Vec<usize> = (0..=160).collect();
        for blocks in [3usize, 4, 7, 16, 64, 128] {
            for tail in [0usize, 1, 31, 32, 33, 58, 59, 60, 63] {
                lengths.push(blocks * 64 + tail);
            }
        }
        for len in lengths {
            let tokens: Vec<u32> = (0..len)
                .map(|i| ((i as u32).wrapping_mul(2654435761)) ^ 0x5a5a_1234)
                .collect();
            let (ref_fps, ref_full) = ref_prefix_fingerprints_streaming(&tokens);
            let got_full = prefix_fingerprints_into(&tokens, &mut scratch);
            assert_eq!(got_full, ref_full, "full hash mismatch at len={len}");
            assert_eq!(scratch, ref_fps, "fingerprint vector mismatch at len={len}");

            with_prefix_fingerprints(&tokens, |fps, full| {
                assert_eq!(full, ref_full, "scratch full hash mismatch at len={len}");
                assert_eq!(fps, ref_fps.as_slice(), "scratch slice mismatch at len={len}");
            });
        }
        // Prompts between `RETAIN_CAP` and `MAX_CAP` keep their buffer without thrashing;
        // prompts above `MAX_CAP` shrink back to `RETAIN_CAP` so outliers do not pin memory.
        let mid: Vec<u32> = vec![5u32; (ROUTER_FINGERPRINTS_SCRATCH_RETAIN_CAP + 32) * 64];
        with_prefix_fingerprints(&mid, |fps, _| {
            assert_eq!(fps.len(), ROUTER_FINGERPRINTS_SCRATCH_RETAIN_CAP + 32);
        });
        ROUTER_FINGERPRINTS_SCRATCH.with(|cell| {
            let g = cell.borrow();
            assert!(g.is_empty());
            assert!(g.capacity() >= ROUTER_FINGERPRINTS_SCRATCH_RETAIN_CAP + 32);
            assert!(g.capacity() <= ROUTER_FINGERPRINTS_SCRATCH_MAX_CAP);
        });
        let huge: Vec<u32> = vec![7u32; (ROUTER_FINGERPRINTS_SCRATCH_MAX_CAP + 32) * 64];
        with_prefix_fingerprints(&huge, |fps, _| {
            assert_eq!(fps.len(), ROUTER_FINGERPRINTS_SCRATCH_MAX_CAP + 32);
        });
        ROUTER_FINGERPRINTS_SCRATCH.with(|cell| {
            let g = cell.borrow();
            assert!(g.is_empty());
            assert!(g.capacity() <= ROUTER_FINGERPRINTS_SCRATCH_RETAIN_CAP);
        });
    }

    #[test]
    fn prefix_directory_compact_32b_slot_and_wide_world_parity() {
        // Compact layout guard: 32 bytes (exact half cache line, down from 64 bytes).
        assert_eq!(std::mem::size_of::<PrefixDirSlot>(), 32);

        // Exercise protected-hit MRU head no-op, promotion/demotion, and wide_ranks overflow
        // cleanup across `world_size = 4`, `64`, and `72` (> 64 ranks).
        for &world_size in &[4usize, 64, 72] {
            let mut dir = PrefixDirectory::new();
            let cap = 8usize; // protected_cap = 6, probationary = 2
            let keys: Vec<(usize, u64)> = (1..=12).map(|i| (i * 64, i as u64 * 17 + 3)).collect();

            // First insert enters probationary.
            dir.record_rank(world_size, &keys[..4], 0, cap);
            assert_eq!(dir.len(), 4);
            assert_eq!(dir.tier_len[DIR_TIER_PROBATIONARY as usize], 4);
            assert_eq!(dir.tier_len[DIR_TIER_PROTECTED as usize], 0);
            assert_eq!(dir.wide_ranks.is_empty(), world_size <= 64);

            // Second touch promotes to protected; repeated touch of MRU head is a clean no-op
            // that still updates the rank bitmask.
            dir.record_rank(world_size, &keys[..4], world_size - 1, cap);
            assert_eq!(dir.tier_len[DIR_TIER_PROTECTED as usize], 4);
            let head_key = keys[3];
            dir.record_rank(world_size, &[head_key], 1, cap);
            let ranks = dir.get_ranks(&head_key).unwrap();
            assert!(ranks.contains(0));
            assert!(ranks.contains(1));
            assert!(ranks.contains(world_size - 1));
            assert_eq!(ranks.len(), 3);

            // Record all ranks on a new entry and verify exact rank count == world_size.
            dir.record_all_ranks(world_size, &[keys[4]], cap);
            let all_ranks = dir.get_ranks(&keys[4]).unwrap();
            assert_eq!(all_ranks.len(), world_size);
            assert!(all_ranks.contains(0));
            assert!(all_ranks.contains(world_size - 1));

            // Flood beyond cap to force eviction + slot reuse; verify no stale wide_ranks leak.
            dir.record_rank(world_size, &keys[5..], 2, cap);
            assert!(dir.len() <= cap);
            let reused_key = keys[11];
            let reused_ranks = dir.get_ranks(&reused_key).unwrap();
            assert!(reused_ranks.contains(2));
            assert_eq!(reused_ranks.len(), 1);
            assert!(!reused_ranks.contains(world_size - 1));
            if world_size > 64 {
                assert_eq!(dir.wide_ranks.len(), dir.len());
            } else {
                assert!(dir.wide_ranks.is_empty());
            }
        }
    }

    /// Reference pre-change `BTreeMap`-backed split controller for differential parity and
    /// release A/B benchmarking.
    struct ReferenceBTreeSplitController {
        world_size: usize,
        rungs: BTreeMap<(usize, usize, usize, usize, usize), SplitRungTiming>,
        rates: BTreeMap<(usize, usize, usize, usize), SplitWorldRate>,
        steps_since_refresh: BTreeMap<(usize, usize, usize, usize), u64>,
        last_elected_prediction: BTreeMap<(usize, usize, usize, usize), (u64, usize, f64)>,
        pending_outcomes: BTreeMap<u64, PendingSplitOutcome>,
    }

    impl ReferenceBTreeSplitController {
        fn new(world_size: usize) -> Self {
            Self {
                world_size: world_size.max(1),
                rungs: BTreeMap::new(),
                rates: BTreeMap::new(),
                steps_since_refresh: BTreeMap::new(),
                last_elected_prediction: BTreeMap::new(),
                pending_outcomes: BTreeMap::new(),
            }
        }

        fn record_outcome(&mut self, rank: usize, outcome: DpEpSplitRankOutcome) {
            if rank >= self.world_size || outcome.batch == 0 || outcome.packed == 0 {
                return;
            }
            const CHAINED_TAG_BIT: u64 = 1u64 << 63;
            let tag = outcome.wave_step & CHAINED_TAG_BIT;
            let seq = outcome.wave_step & !CHAINED_TAG_BIT;
            let floor = seq.saturating_sub(4);
            if floor > 0 && self.pending_outcomes.range(tag..(tag | floor)).next().is_some() {
                self.pending_outcomes.retain(|&step, _| {
                    (step & CHAINED_TAG_BIT) != tag || (step & !CHAINED_TAG_BIT) >= floor
                });
            }
            let world_size = self.world_size;
            let entry = self
                .pending_outcomes
                .entry(outcome.wave_step)
                .or_insert_with(|| PendingSplitOutcome {
                    batch: outcome.batch,
                    token_capacity: outcome.token_capacity,
                    draft_tokens: outcome.draft_tokens,
                    packed: outcome.packed,
                    reported_ranks: ReportedRanks::new(world_size),
                    count: 0,
                    fleet_lanes: 0,
                    fleet_emitted: 0,
                    max_wall_us: 0,
                    all_steady: true,
                });
            if entry.batch != outcome.batch
                || entry.token_capacity != outcome.token_capacity
                || entry.draft_tokens != outcome.draft_tokens
                || entry.packed != outcome.packed
            {
                return;
            }
            if !entry.reported_ranks.mark(rank) {
                return;
            }
            entry.count += 1;
            entry.fleet_lanes = entry.fleet_lanes.saturating_add(outcome.submitted_lanes);
            entry.fleet_emitted = entry.fleet_emitted.saturating_add(outcome.emitted_tokens);
            entry.max_wall_us = entry.max_wall_us.max(outcome.wall_us);
            entry.all_steady &= outcome.steady;
            if entry.count == self.world_size {
                let done = self.pending_outcomes.remove(&outcome.wave_step).unwrap();
                self.commit_fleet_outcome(outcome.wave_step, done);
            }
        }

        fn best_rung_rate(&self, b: usize, w: usize, d: usize, lb: usize) -> f64 {
            let mut best = 0.0f64;
            for (&(_, _, _, _, rlb), stats) in
                self.rungs.range((b, w, d, 0, 0)..=(b, w, d, usize::MAX, usize::MAX))
            {
                if rlb == lb
                    && stats.steady_samples >= SPLIT_COST_PROBE_SAMPLES as u64
                    && let Some(rate) = stats.realized_rate()
                    && rate > best
                {
                    best = rate;
                }
            }
            best
        }

        fn commit_fleet_outcome(&mut self, wave_step: u64, done: PendingSplitOutcome) {
            let lb = spec_load_bucket(done.fleet_lanes, done.batch, self.world_size);
            if lb == 0 || done.batch == 0 || done.packed == 0 {
                return;
            }
            let bucket_key = (done.batch, done.token_capacity, done.draft_tokens, lb);
            let pred_emitted = if (wave_step & (1u64 << 63)) != 0 {
                None
            } else {
                self.last_elected_prediction
                    .remove(&bucket_key)
                    .filter(|&(step, p, _)| step == wave_step && p == done.packed)
                    .map(|(_, _, pred)| pred)
            };
            let rung_key = (done.batch, done.token_capacity, done.draft_tokens, done.packed, lb);
            let was_refresh_probe;
            let check_backoff;
            {
                let stats = self.rungs.entry(rung_key).or_default();
                stats.total_attempts = stats.total_attempts.saturating_add(1);
                was_refresh_probe = stats.pending_refresh_probe;
                stats.pending_refresh_probe = false;
                if done.all_steady && done.max_wall_us > 0 {
                    if was_refresh_probe {
                        stats.refresh_wall(done.max_wall_us);
                        stats.rate_tokens = done.fleet_emitted as f64;
                        stats.rate_micros = done.max_wall_us as f64;
                        if let Some(pred) = pred_emitted {
                            stats.observe_yield_with_decay(
                                done.fleet_emitted as f64,
                                pred,
                                SPLIT_REFRESH_YIELD_CAL_DECAY,
                            );
                        }
                    } else {
                        stats.push_wall(done.max_wall_us);
                        stats.rate_tokens = stats.rate_tokens * 0.5 + done.fleet_emitted as f64;
                        stats.rate_micros = stats.rate_micros * 0.5 + done.max_wall_us as f64;
                        if let Some(pred) = pred_emitted {
                            stats.observe_yield_with_decay(
                                done.fleet_emitted as f64,
                                pred,
                                SPLIT_YIELD_CAL_DECAY,
                            );
                        }
                    }
                    self.rates
                        .entry(bucket_key)
                        .or_insert(SplitWorldRate {
                            tokens: done.fleet_emitted as f64 * 4.0,
                            micros: done.max_wall_us as f64 * 4.0,
                        })
                        .observe(done.fleet_emitted, done.max_wall_us);
                    check_backoff = stats.steady_samples > SPLIT_COST_PROBE_SAMPLES as u64
                        && (was_refresh_probe || stats.refresh_backoff_shift > 0);
                } else {
                    check_backoff = false;
                }
            }
            if check_backoff {
                let best_rate =
                    self.best_rung_rate(done.batch, done.token_capacity, done.draft_tokens, lb);
                if let Some(stats) = self.rungs.get_mut(&rung_key) {
                    let dominated = best_rate > 0.0
                        && stats
                            .realized_rate()
                            .is_some_and(|r| r < SPLIT_DOMINATED_RUNG_RATE_RATIO * best_rate);
                    if !dominated {
                        stats.refresh_backoff_shift = 0;
                    } else if was_refresh_probe {
                        stats.refresh_backoff_shift = stats
                            .refresh_backoff_shift
                            .saturating_add(1)
                            .min(SPLIT_MAX_REFRESH_BACKOFF_SHIFT);
                    }
                }
            }
        }

        fn estimated_total_us(
            &self,
            batch: usize,
            token_capacity: usize,
            draft_tokens: usize,
            packed: usize,
            load_bucket: usize,
        ) -> f64 {
            if let Some(med) = self
                .rungs
                .get(&(batch, token_capacity, draft_tokens, packed, load_bucket))
                .and_then(SplitRungTiming::median_wall_us)
            {
                return med.max(1) as f64;
            }
            let mut count = 0usize;
            let mut sum_x = 0.0f64;
            let mut sum_y = 0.0f64;
            let mut last = (0usize, 0.0f64);
            for (&(b, w, d, p, lb), stats) in &self.rungs {
                if b == batch
                    && w == token_capacity
                    && d == draft_tokens
                    && lb == load_bucket
                    && let Some(med) = stats.median_wall_us()
                {
                    count += 1;
                    sum_x += p as f64;
                    sum_y += med as f64;
                    last = (p, med as f64);
                }
            }
            if count >= 2 {
                let mx = sum_x / count as f64;
                let my = sum_y / count as f64;
                let mut num = 0.0f64;
                let mut den = 0.0f64;
                for (&(b, w, d, p, lb), stats) in &self.rungs {
                    if b == batch
                        && w == token_capacity
                        && d == draft_tokens
                        && lb == load_bucket
                        && let Some(med) = stats.median_wall_us()
                    {
                        let dx = p as f64 - mx;
                        num += dx * (med as f64 - my);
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
                let scale = 0.6 + 0.4 * (packed as f64 / last.0 as f64);
                return (last.1 * scale).max(100.0);
            }
            12_000.0 + 300.0 * packed as f64
        }

        fn lambda_for(
            &self,
            batch: usize,
            token_capacity: usize,
            draft_tokens: usize,
            load_bucket: usize,
            fleet_lanes: usize,
        ) -> f64 {
            if let Some(rate) = self
                .rates
                .get(&(batch, token_capacity, draft_tokens, load_bucket))
            {
                return rate.rate();
            }
            let approx_tok = (fleet_lanes.max(1) as f64) * 3.5;
            let approx_us = 12_000.0 + 1_500.0 * (fleet_lanes.max(1) as f64);
            approx_tok / approx_us
        }

        fn elect(&mut self, bids: &[DpEpSplitMidpointBid], step_key: u64) -> usize {
            let Some(first) = bids.first() else {
                return 1;
            };
            let (batch, token_capacity, draft_tokens, max_packed) = (
                first.batch,
                first.token_capacity,
                first.draft_tokens,
                first.max_packed,
            );
            if batch == 0
                || max_packed == 0
                || bids.iter().any(|b| {
                    !b.eligible
                        || b.batch != batch
                        || b.token_capacity != token_capacity
                        || b.draft_tokens != draft_tokens
                        || b.max_packed != max_packed
                })
            {
                return max_packed.max(1);
            }
            let mut shared_rungs: Option<(usize, [usize; MAX_DP_EP_SPLIT_RUNGS])> = None;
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
                if b.rung_count == 0 || b.rung_count > MAX_DP_EP_SPLIT_RUNGS {
                    return max_packed;
                }
                match shared_rungs {
                    None => shared_rungs = Some((b.rung_count, b.packeds)),
                    Some((n, p)) if n == b.rung_count && p[..n] == b.packeds[..n] => {}
                    Some(_) => return max_packed,
                }
            }
            let Some((rung_count, packeds)) = shared_rungs else {
                return max_packed;
            };
            if fleet_lanes == 0 || max_rank_lanes == 0 {
                return max_packed;
            }
            let load_bucket = spec_load_bucket(fleet_lanes, batch, bids.len());
            if load_bucket == 0 {
                return max_packed;
            }
            let mut kept = [0usize; MAX_DP_EP_SPLIT_RUNGS];
            let mut kept_len = 0usize;
            for (u, &p) in packeds.iter().enumerate().take(rung_count) {
                if p < max_rank_lanes || p > max_packed {
                    continue;
                }
                if p != max_packed && p < min_packed {
                    continue;
                }
                if kept_len > 0 && packeds[kept[kept_len - 1]] >= max_rank_ceiling {
                    break;
                }
                kept[kept_len] = u;
                kept_len += 1;
            }
            if kept_len == 0 {
                return max_packed;
            }
            let fleet_expected = |u: usize| -> f64 {
                bids.iter()
                    .filter(|b| b.submitted_lanes > 0)
                    .map(|b| b.expected_at[u])
                    .sum()
            };
            let finish = |this: &mut Self, u: usize, periodic_refresh: bool| -> usize {
                let p = packeds[u];
                let raw_expected = fleet_expected(u);
                let entry = this
                    .rungs
                    .entry((batch, token_capacity, draft_tokens, p, load_bucket))
                    .or_default();
                entry.last_used_step = entry.last_used_step.max(step_key);
                entry.pending_refresh_probe = periodic_refresh;
                this.last_elected_prediction.insert(
                    (batch, token_capacity, draft_tokens, load_bucket),
                    (step_key, p, raw_expected),
                );
                p
            };
            if kept_len == 1 {
                return finish(self, kept[0], false);
            }
            for &u in kept[..kept_len].iter().rev() {
                let key = (batch, token_capacity, draft_tokens, packeds[u], load_bucket);
                if self.rungs.get(&key).is_none_or(SplitRungTiming::needs_probe) {
                    return finish(self, u, false);
                }
            }
            let counter = self
                .steps_since_refresh
                .entry((batch, token_capacity, draft_tokens, load_bucket))
                .or_insert(0);
            *counter = counter.saturating_add(1);
            if *counter >= SPLIT_REFRESH_INTERVAL_STEPS {
                *counter = 0;
                let mut best_rate = 0.0f64;
                for &u in &kept[..kept_len] {
                    if let Some(st) = self.rungs.get(&(
                        batch,
                        token_capacity,
                        draft_tokens,
                        packeds[u],
                        load_bucket,
                    )) && st.steady_samples >= SPLIT_COST_PROBE_SAMPLES as u64
                        && let Some(rate) = st.realized_rate()
                        && rate > best_rate
                    {
                        best_rate = rate;
                    }
                }
                let mut stalest_overall: Option<(usize, u64, usize, u8, u64)> = None;
                let mut stalest_due: Option<(usize, u64, usize)> = None;
                for &u in &kept[..kept_len] {
                    let p = packeds[u];
                    let key = (batch, token_capacity, draft_tokens, p, load_bucket);
                    let (last, shift) = if let Some(st) = self.rungs.get_mut(&key) {
                        let eff = st.effective_backoff_shift(best_rate);
                        if eff == 0 && st.refresh_backoff_shift != 0 {
                            st.refresh_backoff_shift = 0;
                        }
                        (st.last_used_step, eff)
                    } else {
                        (0, 0)
                    };
                    let age = step_key.saturating_sub(last);
                    let interval = SPLIT_REFRESH_INTERVAL_STEPS << shift;
                    if stalest_overall.is_none_or(|(_, bl, bp, _, _)| {
                        (last, std::cmp::Reverse(p)) < (bl, std::cmp::Reverse(bp))
                    }) {
                        stalest_overall = Some((u, last, p, shift, age));
                    }
                    if age >= interval
                        && stalest_due.is_none_or(|(_, bl, bp)| {
                            (last, std::cmp::Reverse(p)) < (bl, std::cmp::Reverse(bp))
                        })
                    {
                        stalest_due = Some((u, last, p));
                    }
                }
                let probe_u = match stalest_overall {
                    Some((u, _, _, 0, _)) => Some(u),
                    Some((u, _, _, shift, age))
                        if age >= (SPLIT_REFRESH_INTERVAL_STEPS << shift) =>
                    {
                        Some(u)
                    }
                    _ => stalest_due.map(|(u, _, _)| u),
                };
                if let Some(u) = probe_u {
                    return finish(self, u, true);
                }
            }
            let lambda =
                self.lambda_for(batch, token_capacity, draft_tokens, load_bucket, fleet_lanes);
            let mut rung_us = [0.0f64; MAX_DP_EP_SPLIT_RUNGS];
            let mut yield_scales = [1.0f64; MAX_DP_EP_SPLIT_RUNGS];
            for (k, &u) in kept.iter().enumerate().take(kept_len) {
                rung_us[k] = self.estimated_total_us(
                    batch,
                    token_capacity,
                    draft_tokens,
                    packeds[u],
                    load_bucket,
                );
                if let Some(stats) = self.rungs.get(&(
                    batch,
                    token_capacity,
                    draft_tokens,
                    packeds[u],
                    load_bucket,
                )) {
                    yield_scales[k] = stats.yield_scale();
                }
            }
            let mut chosen_k = 0usize;
            for k in 0..kept_len {
                chosen_k = k;
                if k + 1 >= kept_len {
                    break;
                }
                let u = kept[k];
                let p_u = packeds[u];
                if p_u >= max_rank_ceiling {
                    break;
                }
                let t_u = rung_us[k];
                let exp_u = fleet_expected(u);
                let bias_u = exp_u * (yield_scales[k] - 1.0);
                let mut upgrade = false;
                for (v_idx, &v) in kept.iter().enumerate().take(kept_len).skip(k + 1) {
                    let t_v = rung_us[v_idx];
                    let idx = dp_ep_split_pair_index(u, v);
                    let raw_delta: f64 = bids
                        .iter()
                        .filter(|b| b.submitted_lanes > 0)
                        .map(|b| b.delta_e[idx])
                        .sum();
                    let bias_v = (exp_u + raw_delta) * (yield_scales[v_idx] - 1.0);
                    let delta_e = (raw_delta + (bias_v - bias_u)).max(0.0);
                    if delta_e - lambda * (t_v - t_u) > 0.0 {
                        upgrade = true;
                        break;
                    }
                }
                if !upgrade {
                    break;
                }
            }
            finish(self, kept[chosen_k], false)
        }
    }

    #[test]
    fn split_world_controller_flat_bucket_matches_btreemap_reference_across_regimes() {
        let mut opt = DpEpSplitWorldController::new(4);
        let mut reference = ReferenceBTreeSplitController::new(4);
        let packeds_6 = [64usize, 96, 128, 192, 256, 384];
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next_u64 = || {
            rng = dp_ep_mix64(rng.wrapping_add(0x9e37_79b9_7f4a_7c15));
            rng
        };

        for step in 1..=400u64 {
            let batch = if step % 3 == 0 { 32 } else { 64 };
            let lanes = if batch == 32 {
                16 + (next_u64() as usize % 17)
            } else {
                32 + (next_u64() as usize % 33)
            };
            let max_p = if batch == 32 { 256 } else { 384 };
            let rc = if batch == 32 { 5 } else { 6 };
            let bids: [DpEpSplitMidpointBid; 4] = std::array::from_fn(|r| {
                let mut b = DpEpSplitMidpointBid::idle(batch, 8, 7, max_p);
                b.submitted_lanes = lanes;
                b.total_ceiling = max_p;
                b.first_draft_floor = 64;
                b.rung_count = rc;
                b.packeds[..rc].copy_from_slice(&packeds_6[..rc]);
                let mut base = 30.0 + (r as f64) * 2.0;
                for u in 0..rc {
                    base += ((next_u64() % 20) as f64) * 0.75;
                    b.expected_at[u] = base;
                }
                for u in 0..rc {
                    for v in (u + 1)..rc {
                        b.delta_e[dp_ep_split_pair_index(u, v)] =
                            (b.expected_at[v] - b.expected_at[u]).max(0.0);
                    }
                }
                b
            });
            let got = opt.elect(&bids, step);
            let exp = reference.elect(&bids, step);
            assert_eq!(got, exp, "elected rung diverged at step {step}");

            let wall_us = 12_000 + (got as u64) * 140 + (next_u64() % 1_500);
            let emitted = (got / 2) + (next_u64() as usize % 12);
            // Deliver ranks out of order and periodically interleave a bit-63 chained wave.
            let order = [(step as usize) % 4, (step as usize + 2) % 4, (step as usize + 1) % 4, (step as usize + 3) % 4];
            for (idx, &r) in order.iter().enumerate() {
                let out = DpEpSplitRankOutcome {
                    wave_step: step,
                    batch,
                    token_capacity: 8,
                    draft_tokens: 7,
                    packed: got,
                    submitted_lanes: lanes,
                    emitted_tokens: emitted,
                    wall_us,
                    steady: step % 19 != 0,
                };
                opt.record_outcome(r, out);
                reference.record_outcome(r, out);
                if idx == 1 && step % 7 == 0 {
                    for cr in 0..4 {
                        let chained = DpEpSplitRankOutcome {
                            wave_step: (1u64 << 63) | step,
                            batch,
                            token_capacity: 8,
                            draft_tokens: 7,
                            packed: max_p,
                            submitted_lanes: lanes,
                            emitted_tokens: max_p / 2,
                            wall_us: 40_000,
                            steady: true,
                        };
                        opt.record_outcome(cr, chained);
                        reference.record_outcome(cr, chained);
                    }
                }
            }
        }
        // Every rung's median wall time and yield scale must match bit-for-bit.
        for (&(b, w, d, p, lb), ref_stats) in &reference.rungs {
            let opt_stats = opt.rung_stats((b, w, d, p, lb));
            assert_eq!(opt_stats.median_wall_us(), ref_stats.median_wall_us());
            assert_eq!(
                opt_stats.yield_scale().to_bits(),
                ref_stats.yield_scale().to_bits()
            );
            assert_eq!(
                opt_stats.refresh_backoff_shift,
                ref_stats.refresh_backoff_shift
            );
        }
    }

    #[test]
    #[ignore = "off-card CPU A/B microbenchmark; run with --release -- --ignored --nocapture --test-threads=1"]
    fn bench_dp_ep_oneshot_xxh3_and_flat_split_controller_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1. 32,768-token prompt fingerprinting (512 blocks): streaming `XxHash3_64::with_seed`
        //    vs zero-alloc `prefix_fingerprints_into` (`XxHash3_64::oneshot_with_seed` + scratch).
        let prompt_32k: Vec<u32> = (0..32_768u32)
            .map(|i| i.wrapping_mul(1_664_525).wrapping_add(1_013_904_223))
            .collect();
        const FP_ITERS: usize = 2_000;
        let mut fp_base_ms = [0.0f64; 3];
        let mut fp_opt_ms = [0.0f64; 3];
        let mut fp_opt_chk = 0u64;
        let mut scratch = Vec::new();
        for run in 0..3 {
            let mut bchk = 0u64;
            let t0 = Instant::now();
            for iter in 0..FP_ITERS {
                let (fps, full) = ref_prefix_fingerprints_streaming(black_box(&prompt_32k));
                bchk = bchk.wrapping_add(full ^ (fps.len() as u64) ^ (iter as u64));
            }
            fp_base_ms[run] = t0.elapsed().as_secs_f64() * 1e3;

            let mut ochk = 0u64;
            let t1 = Instant::now();
            for iter in 0..FP_ITERS {
                let full = prefix_fingerprints_into(black_box(&prompt_32k), &mut scratch);
                ochk = ochk.wrapping_add(full ^ (scratch.len() as u64) ^ (iter as u64));
            }
            fp_opt_ms[run] = t1.elapsed().as_secs_f64() * 1e3;
            fp_opt_chk = ochk;
            assert_ne!(fp_opt_chk, 0, "fingerprint checksum must be non-degenerate");
            assert_eq!(fp_opt_chk, bchk);
        }
        fp_base_ms.sort_by(f64::total_cmp);
        fp_opt_ms.sort_by(f64::total_cmp);

        // 2. `DpEpSplitWorldController` 50,000-wave midpoint `elect` + 4-rank `record_outcome`
        //    (8 candidate rungs across 2 load buckets): reference `BTreeMap` vs flat bucket table.
        let packeds_8 = [64usize, 96, 128, 160, 192, 256, 320, 384];
        let make_bids = |lanes: usize| -> [DpEpSplitMidpointBid; 4] {
            std::array::from_fn(|r| {
                let mut b = DpEpSplitMidpointBid::idle(64, 8, 7, 384);
                b.submitted_lanes = lanes;
                b.total_ceiling = 384;
                b.first_draft_floor = 64;
                b.rung_count = 8;
                b.packeds[..8].copy_from_slice(&packeds_8);
                for u in 0..8 {
                    b.expected_at[u] = 40.0 + (u as f64) * 14.0 + (r as f64);
                }
                for u in 0..8 {
                    for v in (u + 1)..8 {
                        b.delta_e[dp_ep_split_pair_index(u, v)] = (v - u) as f64 * 14.0;
                    }
                }
                b
            })
        };
        let bids_full = make_bids(64);
        let bids_half = make_bids(32);
        const SPLIT_WAVES: u64 = 50_000;
        let mut sp_base_ms = [0.0f64; 3];
        let mut sp_opt_ms = [0.0f64; 3];
        let mut sp_opt_chk = 0u64;
        for run in 0..3 {
            let mut rctrl = ReferenceBTreeSplitController::new(4);
            let mut bchk = 0u64;
            let t0 = Instant::now();
            for step in 1..=SPLIT_WAVES {
                let bids = if (step & 1) == 0 { &bids_full } else { &bids_half };
                let lanes = bids[0].submitted_lanes;
                let p = rctrl.elect(black_box(bids), step);
                bchk = bchk.wrapping_add(p as u64);
                for r in 0..4 {
                    rctrl.record_outcome(
                        r,
                        DpEpSplitRankOutcome {
                            wave_step: step,
                            batch: 64,
                            token_capacity: 8,
                            draft_tokens: 7,
                            packed: p,
                            submitted_lanes: lanes,
                            emitted_tokens: p / 2,
                            wall_us: 12_000 + (p as u64) * 120,
                            steady: true,
                        },
                    );
                }
            }
            sp_base_ms[run] = t0.elapsed().as_secs_f64() * 1e3;

            let mut octrl = DpEpSplitWorldController::new(4);
            let mut ochk = 0u64;
            let t1 = Instant::now();
            for step in 1..=SPLIT_WAVES {
                let bids = if (step & 1) == 0 { &bids_full } else { &bids_half };
                let lanes = bids[0].submitted_lanes;
                let p = octrl.elect(black_box(bids), step);
                ochk = ochk.wrapping_add(p as u64);
                for r in 0..4 {
                    octrl.record_outcome(
                        r,
                        DpEpSplitRankOutcome {
                            wave_step: step,
                            batch: 64,
                            token_capacity: 8,
                            draft_tokens: 7,
                            packed: p,
                            submitted_lanes: lanes,
                            emitted_tokens: p / 2,
                            wall_us: 12_000 + (p as u64) * 120,
                            steady: true,
                        },
                    );
                }
            }
            sp_opt_ms[run] = t1.elapsed().as_secs_f64() * 1e3;
            sp_opt_chk = ochk;
            assert_eq!(sp_opt_chk, bchk);
        }
        sp_base_ms.sort_by(f64::total_cmp);
        sp_opt_ms.sort_by(f64::total_cmp);

        println!(
            "BENCH_DP_EP_FINGERPRINT_32K base_med_ms={:.2} ({:.2},{:.2},{:.2}) opt_med_ms={:.2} ({:.2},{:.2},{:.2}) speedup={:.2}x chk={}",
            fp_base_ms[1],
            fp_base_ms[0],
            fp_base_ms[1],
            fp_base_ms[2],
            fp_opt_ms[1],
            fp_opt_ms[0],
            fp_opt_ms[1],
            fp_opt_ms[2],
            fp_base_ms[1] / fp_opt_ms[1],
            fp_opt_chk
        );
        println!(
            "BENCH_DP_EP_SPLIT_CTRL_50K base_med_ms={:.2} ({:.2},{:.2},{:.2}) opt_med_ms={:.2} ({:.2},{:.2},{:.2}) speedup={:.2}x chk={}",
            sp_base_ms[1],
            sp_base_ms[0],
            sp_base_ms[1],
            sp_base_ms[2],
            sp_opt_ms[1],
            sp_opt_ms[0],
            sp_opt_ms[1],
            sp_opt_ms[2],
            sp_base_ms[1] / sp_opt_ms[1],
            sp_opt_chk
        );
    }
}
