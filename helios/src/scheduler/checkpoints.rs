/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Exact-prefix capture selection and request-local predicted work accounting.

use super::*;
use std::cell::RefCell;
use std::hash::{BuildHasher, Hasher};

/// Zero-`unsafe` state-folding SplitMix64 hasher for internal scheduler maps/sets
/// keyed by `CheckpointId`, `PrefixKey`, or `(RequestHandle, bool)`.
#[derive(Default)]
struct FastKeyHasher {
    state: u64,
}

impl FastKeyHasher {
    #[inline]
    fn mix64(mut x: u64) -> u64 {
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    #[inline]
    fn fold_u64(&mut self, word: u64) {
        self.state = Self::mix64(self.state.rotate_left(19) ^ word.wrapping_add(0x9e37_79b9_7f4a_7c15));
    }
}

impl Hasher for FastKeyHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in chunks.by_ref() {
            let word = u64::from_le_bytes(chunk.try_into().unwrap());
            self.fold_u64(word);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut buf = [0u8; 8];
            buf[..rem.len()].copy_from_slice(rem);
            self.fold_u64(u64::from_le_bytes(buf));
        }
        self.fold_u64(bytes.len() as u64);
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.fold_u64(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.fold_u64(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.fold_u64(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.fold_u64(i as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.state
    }
}

#[derive(Clone, Copy, Default, Debug)]
struct FastKeyBuildHasher;

impl BuildHasher for FastKeyBuildHasher {
    type Hasher = FastKeyHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastKeyHasher::default()
    }
}

type FastKeyMap<K, V> = HashMap<K, V, FastKeyBuildHasher>;
type FastKeySet<T> = std::collections::HashSet<T, FastKeyBuildHasher>;

type SelectionEntry = (CheckpointAccounting, bool, bool);

/// Maximum request-slot index kept on the direct flat array in [`SlotSelectionTable`].
const SLOT_TABLE_CAP: usize = 32_768;

type SlotTableBuffers = (Vec<[Option<(u64, SelectionEntry)>; 2]>, Vec<u32>);

thread_local! {
    static RECYCLED_SELECTION_TABLE: RefCell<Option<SlotTableBuffers>> =
        const { RefCell::new(None) };
    static DECODE_CREDIT_SCRATCH: RefCell<(Vec<Option<(u64, usize)>>, Vec<u32>)> =
        const { RefCell::new((Vec::new(), Vec::new())) };
}

/// Slot-indexed planning-scope cache replacing per-wave SipHash `HashMap`
/// allocations for `(RequestHandle, quote_storage)` checkpoint selections.
///
/// Touched slots are recorded in `dirty` so `Drop` clears only occupied entries
/// in O(dirty) and recycles the backing vectors across scheduling waves.
pub(super) struct SlotSelectionTable {
    entries: Vec<[Option<(u64, SelectionEntry)>; 2]>,
    dirty: Vec<u32>,
    sparse: Option<FastKeyMap<(RequestHandle, bool), SelectionEntry>>,
}

impl Default for SlotSelectionTable {
    fn default() -> Self {
        let (entries, dirty) = RECYCLED_SELECTION_TABLE
            .try_with(|cell| cell.try_borrow_mut().ok().and_then(|mut slot| slot.take()))
            .ok()
            .flatten()
            .unwrap_or_default();
        Self {
            entries,
            dirty,
            sparse: None,
        }
    }
}

impl Drop for SlotSelectionTable {
    fn drop(&mut self) {
        for slot in self.dirty.drain(..) {
            if let Some(pair) = self.entries.get_mut(slot as usize) {
                *pair = [None, None];
            }
        }
        if self.entries.capacity() <= SLOT_TABLE_CAP && self.dirty.capacity() <= SLOT_TABLE_CAP {
            let entries = std::mem::take(&mut self.entries);
            let dirty = std::mem::take(&mut self.dirty);
            let _ = RECYCLED_SELECTION_TABLE.try_with(|cell| {
                if let Ok(mut slot) = cell.try_borrow_mut() {
                    if slot
                        .as_ref()
                        .is_none_or(|(prev, _)| entries.len() >= prev.len())
                    {
                        *slot = Some((entries, dirty));
                    }
                }
            });
        }
    }
}

impl SlotSelectionTable {
    #[inline]
    fn get(&self, handle: RequestHandle, quote_storage: bool) -> Option<&SelectionEntry> {
        let slot = handle.slot as usize;
        if slot < SLOT_TABLE_CAP {
            let pair = self.entries.get(slot)?;
            let (generation, entry) = pair[usize::from(quote_storage)].as_ref()?;
            (*generation == handle.generation).then_some(entry)
        } else {
            self.sparse
                .as_ref()
                .and_then(|map| map.get(&(handle, quote_storage)))
        }
    }

    fn insert(
        &mut self,
        handle: RequestHandle,
        quote_storage: bool,
        value: SelectionEntry,
    ) {
        let slot = handle.slot as usize;
        if slot < SLOT_TABLE_CAP {
            if slot >= self.entries.len() {
                let new_len = (slot + 1).next_power_of_two().clamp(16, SLOT_TABLE_CAP);
                self.entries.resize_with(new_len, || [None, None]);
            }
            let pair = &mut self.entries[slot];
            if pair[0].is_none() && pair[1].is_none() {
                self.dirty.push(handle.slot);
            }
            pair[usize::from(quote_storage)] = Some((handle.generation, value));
        } else {
            self.sparse
                .get_or_insert_with(FastKeyMap::default)
                .insert((handle, quote_storage), value);
        }
    }
}

#[derive(Default)]
pub(super) struct SelectionCache {
    pub(super) selections: SlotSelectionTable,
    pub(super) readonly_snapshots: Option<cache_memory::ReadonlySnapshotIndex>,
    pub(super) evictable_catalog: Option<std::sync::Arc<crate::cache::EvictableCatalog>>,
    catalog_plans: [Option<std::sync::Arc<PrefillCatalogPlan>>; 2],
    snapshot_copy_ns: Option<Option<u64>>,
    #[cfg(debug_assertions)]
    prefill_cost_gen: u64,
    #[cfg(debug_assertions)]
    snapshot_cost_gen: u64,
}

/// Scoped immutable planning cache bound to `&RequestScheduler`.
///
/// Re-entrant: nested calls to [`RequestScheduler::checkpoint_planning_scope`] reuse the
/// active outer cache (sharing both checkpoint selections and the read-only snapshot prefix
/// index across multi-candidate packed-prefill evaluation) and clear it when the outermost
/// guard drops.
pub struct PlanningScope<'a> {
    cache: &'a std::cell::RefCell<Option<SelectionCache>>,
    owns_scope: bool,
}

impl Drop for PlanningScope<'_> {
    fn drop(&mut self) {
        if self.owns_scope {
            *self.cache.borrow_mut() = None;
        }
    }
}

/// Adaptive per-scheduler gate for sub-page trailing open-reasoning interior anchors
/// (`0 < prompt_tokens - raw_anchor < page_tokens`).
///
/// Workloads that strip an opening reasoning prefix between turns diverge right at `raw_anchor`
/// and need the interior cut to preserve multi-turn reuse. Workloads that retain the opening
/// reasoning prefix verbatim across turns (e.g. interleaved reasoning tool loops) instead match
/// all the way through `prompt_tokens`; unconditionally splitting at `raw_anchor` on every turn
/// doubles both prefill launches and aliased recurrent-state snapshot consumption for pairs of
/// checkpoints separated by only a few tokens.
///
/// The gate keeps stride `1` (preserving every trailing interior anchor) until
/// [`Self::BACKOFF_START`] strict continuations (`query_len > matched_tokens`) confirm the
/// trailing suffix is retained, then backs off exponentially (`2, 4, 8, 16, 32, 64`). Any single
/// continuation that diverges inside the trailing suffix — observed either against a probed
/// `(Anchor, Endpoint)` pair or against a recorded skipped-anchor prefix key — resets the stride
/// immediately to `1`.
#[derive(Clone, Debug, Default)]
pub(super) struct TrailingAnchorGate {
    unstripped_continuations: u32,
    deferred_since_probe: u32,
    probed_anchors: FastKeySet<CheckpointId>,
    probed_order: VecDeque<CheckpointId>,
    suppressed_endpoints: FastKeySet<CheckpointId>,
    suppressed_order: VecDeque<CheckpointId>,
    skipped_anchors: FastKeyMap<PrefixKey, u64>,
    skipped_order: VecDeque<PrefixKey>,
}

impl TrailingAnchorGate {
    /// Consecutive strict unstripped continuations required before backing off past stride `1`.
    pub(super) const BACKOFF_START: u32 = 4;
    /// Maximum doubling shift past `BACKOFF_START` (`1 << 6 = 64`).
    const MAX_SHIFT: u32 = 6;
    /// Upper bound on tracked suppressed endpoints and skipped-anchor prefix keys per scheduler.
    const MAX_TRACKED: usize = 8_192;

    #[inline]
    pub(super) fn probe_stride(&self) -> u32 {
        if self.unstripped_continuations < Self::BACKOFF_START {
            1
        } else {
            let shift = (self.unstripped_continuations - Self::BACKOFF_START + 1)
                .min(Self::MAX_SHIFT);
            1u32 << shift
        }
    }

    /// Decide whether a newly admitted open-reasoning prompt with a sub-page trailing interior
    /// anchor should pay the extra split and snapshot to probe `raw_anchor`.
    pub(super) fn should_preserve(&mut self) -> bool {
        let stride = self.probe_stride();
        if stride <= 1 {
            self.deferred_since_probe = 0;
            return true;
        }
        self.deferred_since_probe = self.deferred_since_probe.saturating_add(1);
        if self.deferred_since_probe >= stride {
            self.deferred_since_probe = 0;
            true
        } else {
            false
        }
    }

    pub(super) fn note_unstripped(&mut self) {
        let cap = Self::BACKOFF_START.saturating_add(Self::MAX_SHIFT);
        self.unstripped_continuations = self.unstripped_continuations.saturating_add(1).min(cap);
    }

    pub(super) fn note_stripped(&mut self) {
        self.unstripped_continuations = 0;
        self.deferred_since_probe = 0;
    }

    pub(super) fn take_probed_anchor(&mut self, id: CheckpointId) -> bool {
        self.probed_anchors.remove(&id)
    }

    pub(super) fn record_probed_anchor(&mut self, anchor_id: CheckpointId) {
        if self.probed_anchors.insert(anchor_id) {
            self.probed_order.push_back(anchor_id);
            while self.probed_order.len() > Self::MAX_TRACKED {
                if let Some(oldest) = self.probed_order.pop_front() {
                    self.probed_anchors.remove(&oldest);
                }
            }
        }
    }

    pub(super) fn is_suppressed_endpoint(&self, id: CheckpointId) -> bool {
        self.suppressed_endpoints.contains(&id)
    }

    pub(super) fn has_skipped_anchors(&self) -> bool {
        !self.skipped_anchors.is_empty()
    }

    pub(super) fn skipped_anchor_missed(&self, key: &PrefixKey, query_len: u64) -> bool {
        self.skipped_anchors
            .get(key)
            .is_some_and(|&endpoint| query_len >= endpoint)
    }

    pub(super) fn record_suppressed(
        &mut self,
        endpoint_id: CheckpointId,
        skipped_anchor_key: PrefixKey,
        prompt_tokens: u64,
    ) {
        if self.suppressed_endpoints.insert(endpoint_id) {
            self.suppressed_order.push_back(endpoint_id);
            while self.suppressed_order.len() > Self::MAX_TRACKED {
                if let Some(oldest) = self.suppressed_order.pop_front() {
                    self.suppressed_endpoints.remove(&oldest);
                }
            }
        }
        match self.skipped_anchors.entry(skipped_anchor_key) {
            std::collections::hash_map::Entry::Occupied(mut entry) => {
                let current = *entry.get();
                if prompt_tokens < current {
                    entry.insert(prompt_tokens);
                }
            }
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(prompt_tokens);
                self.skipped_order.push_back(skipped_anchor_key);
                while self.skipped_order.len() > Self::MAX_TRACKED {
                    if let Some(oldest) = self.skipped_order.pop_front() {
                        self.skipped_anchors.remove(&oldest);
                    }
                }
            }
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CheckpointAccounting {
    pub demand_epoch: u64,
    pub initial_prefill_ns: Option<u64>,
    pub productive_decode_ns: u64,
    pub extra_spent_ns: u64,
    baseline_interval: Option<(usize, usize)>,
    budgeted_anchor: Option<(usize, usize, usize)>,
    window_ends: Vec<usize>,
    reserved_ns: u64,
    cuts: Vec<Cut>,
}

impl CheckpointAccounting {
    pub(super) fn for_epoch(demand_epoch: u64, consumed: usize, prompt: usize) -> Self {
        Self {
            demand_epoch,
            baseline_interval: Some((consumed, prompt)),
            ..Self::default()
        }
    }
    pub(super) fn retain_window_ends(&mut self, ends: impl Iterator<Item = usize>) {
        self.window_ends.extend(ends);
        self.window_ends.sort_unstable();
        self.window_ends.dedup();
    }

    pub(super) fn clear_reservations(&mut self) {
        self.cuts.clear();
        self.reserved_ns = 0;
    }

    pub(super) fn refund_copy(&mut self, cost: u64) {
        self.reserved_ns = self.reserved_ns.saturating_sub(cost);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cut {
    endpoint: usize,
    role: RetentionRole,
    split_ns: u64,
    copy_ns: u64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ArmedCapture {
    pub snapshot: SnapshotId,
    pub endpoint: u64,
    pub role: RetentionRole,
    pub copy_ns: u64,
    pub fence: Fence,
}

#[derive(Clone, Debug)]
pub(super) struct CapturePlan {
    handle: RequestHandle,
    pub(super) accounting: CheckpointAccounting,
    anchor: usize,
    cut: Option<Cut>,
    quote: Option<cache_memory::SnapshotQuote>,
    reserve_guard: bool,
    wait_snapshots: usize,
    unknown: bool,
    budget: bool,
}

/// Rank-independent checkpoint-capture directive exported by rank 0 for lockstep Narrow
/// execution. Peer ranks re-quote snapshot reservations against their own local prefix cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LockedCapture {
    pub(super) slot: u32,
    accounting: CheckpointAccounting,
    anchor: usize,
    cut: Option<Cut>,
    reserve_guard: bool,
    unknown: bool,
    budget: bool,
}

impl CapturePlan {
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(super) fn to_locked(&self) -> LockedCapture {
        LockedCapture {
            slot: self.handle.slot,
            accounting: self.accounting.clone(),
            anchor: self.anchor,
            cut: self.cut,
            reserve_guard: self.reserve_guard,
            unknown: self.unknown,
            budget: self.budget,
        }
    }
}

impl CapturePlan {
    pub(super) fn requires_feedback(&self) -> bool {
        self.cut.is_some() || self.reserve_guard
    }

    #[cfg(test)]
    pub(super) fn quote(&self) -> Option<&cache_memory::SnapshotQuote> {
        self.quote.as_ref()
    }

    #[cfg(test)]
    pub(super) fn wait_snapshots(&self) -> usize {
        self.wait_snapshots
    }
}

fn allowance(work: u64, fraction: f64) -> u64 {
    ((work as f64) * fraction).floor().min(u64::MAX as f64) as u64
}

fn anchor_split_affordable(budget_base: u64, split_ns: u64, spent_ns: u64, fraction: f64) -> bool {
    split_ns == 0 || spent_ns.saturating_add(split_ns) <= allowance(budget_base, fraction)
}

#[derive(Clone, Copy, Debug)]
struct PrefillCatalogCost {
    capacity: usize,
    has_terminal: bool,
    non_terminal: Option<cost::PrefillPredictor>,
    terminal: Option<cost::PrefillPredictor>,
}

#[derive(Clone, Copy, Debug)]
struct AffineCatalogEntry {
    capacity: usize,
    predictor: cost::PrefillPredictor,
    affine: cost::FullChunkAffine,
    intercept_per_tok: f64,
    slope_per_tok: f64,
}

/// Precomputed per-scope summary of a prefill catalog so `interval_prefill_ns`
/// and `checkpoint_selection` do not rebuild predictors or rescan catalog
/// metadata on every candidate boundary across hundreds of active requests.
#[derive(Clone, Debug)]
struct PrefillCatalogPlan {
    entries: Vec<PrefillCatalogCost>,
    has_terminal_catalog: bool,
    constant_stride: Option<(usize, u64)>,
    constant_entries: Vec<(usize, u64)>,
    all_affine: bool,
    affine_entries: Vec<AffineCatalogEntry>,
    max_terminal_cap: usize,
    all_predictors_known: bool,
}

impl PrefillCatalogPlan {
    fn from_entries(entries: Vec<PrefillCatalogCost>) -> Self {
        let has_terminal_catalog = entries.iter().any(|entry| entry.has_terminal);
        let constant_stride = entries
            .iter()
            .try_fold(None, |best, entry| {
                let nanos = entry.non_terminal?.full_chunk_affine().exact_constant_ns?;
                Some(if cheaper(entry.capacity, nanos, best) {
                    Some((entry.capacity, nanos))
                } else {
                    best
                })
            })
            .flatten();
        let constant_entries = if !has_terminal_catalog
            && !entries.is_empty()
            && entries
                .iter()
                .all(|e| e.non_terminal.is_some_and(|p| p.is_constant()))
        {
            entries
                .iter()
                .map(|e| (e.capacity, e.non_terminal.unwrap().predict(e.capacity, 0)))
                .collect()
        } else {
            Vec::new()
        };
        let all_affine = constant_stride.is_none()
            && !entries.is_empty()
            && entries.iter().all(|entry| entry.non_terminal.is_some());
        let affine_entries = if all_affine {
            entries
                .iter()
                .map(|entry| {
                    let predictor = entry.non_terminal.unwrap();
                    let affine = predictor.full_chunk_affine();
                    let inv_cap = 1.0 / entry.capacity as f64;
                    AffineCatalogEntry {
                        capacity: entry.capacity,
                        predictor,
                        affine,
                        intercept_per_tok: affine.intercept_ns * inv_cap,
                        slope_per_tok: affine.slope_per_pos_ns * inv_cap,
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        let max_terminal_cap = if has_terminal_catalog {
            entries.last().map_or(0, |entry| entry.capacity)
        } else {
            0
        };
        let all_predictors_known = !entries.is_empty()
            && entries.iter().all(|entry| {
                entry.capacity > 0
                    && entry.non_terminal.is_some()
                    && (!entry.has_terminal || entry.terminal.is_some())
            });
        Self {
            entries,
            has_terminal_catalog,
            constant_stride,
            constant_entries,
            all_affine,
            affine_entries,
            max_terminal_cap,
            all_predictors_known,
        }
    }

    /// True when every sub-interval `[a, b] ⊆ [0, prompt_tokens]` (with empty
    /// `prefill_spans`) is mathematically guaranteed to return `Some(_)` without
    /// missing predictors or `u64`/`f64` sum overflow.
    fn guaranteed_interval_some(&self, prompt_tokens: usize) -> bool {
        if !self.all_predictors_known {
            return false;
        }
        let max_pos = prompt_tokens as u64;
        let max_steps = max_pos.max(1);
        let max_per_chunk = (u64::MAX / 4) / max_steps;
        let max_per_chunk_f = max_per_chunk as f64;
        for entry in &self.entries {
            let pred = entry.non_terminal.unwrap();
            let nt = pred.predict(entry.capacity, max_pos);
            if nt > max_per_chunk {
                return false;
            }
            let aff = pred.full_chunk_affine();
            if !aff.intercept_ns.is_finite()
                || !aff.slope_per_pos_ns.is_finite()
                || aff.intercept_ns < 0.0
                || aff.slope_per_pos_ns < 0.0
                || aff.intercept_ns + aff.slope_per_pos_ns * max_pos as f64 > max_per_chunk_f
            {
                return false;
            }
            if entry.has_terminal {
                let term = entry.terminal.unwrap().predict(entry.capacity, max_pos);
                if term > max_per_chunk {
                    return false;
                }
            }
        }
        true
    }
}

/// Whether `work` tokens for `nanos` cost less per token than `best`; a tie prefers more work.
fn cheaper(work: usize, nanos: u64, best: Option<(usize, u64)>) -> bool {
    best.is_none_or(|(old_work, old_ns)| {
        u128::from(nanos) * (old_work as u128) < u128::from(old_ns) * work as u128
            || (u128::from(nanos) * old_work as u128 == u128::from(old_ns) * work as u128
                && work > old_work)
    })
}

impl LiveRequest {
    pub(super) fn checkpoint_anchor(&self) -> usize {
        self.message_boundaries
            .iter()
            .rev()
            .copied()
            .find(|&end| self.checkpoint_endpoint_eligible(end))
            .unwrap_or(self.prompt_tokens)
    }

    fn checkpoint_endpoint_eligible(&self, end: usize) -> bool {
        !self
            .prefill_spans
            .iter()
            .any(|span| span.start < end && end < span.end)
            && (end == self.prompt_tokens
                || self.checkpoints.window_ends.binary_search(&end).is_err())
    }
}

/// Interpolates a constant-rate fallback predictor for an unmeasured ordinary prefill
/// `capacity` strictly below a measured catalog anchor `c_hi` from already-measured
/// catalog anchors (sorted ascending by capacity) and an optional positive `decode_floor`
/// at capacity `0`.
///
/// Checkpoint planning intentionally uses a stricter policy than graph selection's peer
/// interpolators in `scheduler/cost.rs` (`packed_prefill_predictor` and
/// `mixed_prefill_peer_predictor`, which allow single-anchor upward scaling and downward
/// secants): checkpoint work-budget admission requires two bounding points — bracketing
/// `(c_lo, c_hi)`, `(0, decode_floor)` with `c_hi`, or two upper anchors `(c_hi, c_hi2)`
/// clamped below by the proportional floor — and never extrapolates above the largest
/// measured catalog capacity. That prevents single-point catalogs without a decode floor
/// from inventing zero-intercept estimates that underprice a larger measured graph and
/// keeps unmeasured larger capacities `unknown` until executed.
fn interpolate_catalog_peer_predictor(
    anchors: &[(usize, u64)],
    capacity: usize,
    decode_floor: Option<u64>,
) -> Option<cost::PrefillPredictor> {
    if capacity == 0 || anchors.is_empty() {
        return None;
    }
    debug_assert!(anchors.windows(2).all(|w| w[0].0 < w[1].0));
    let pos = anchors.partition_point(|&(c, _)| c < capacity);
    let (c_hi, t_hi) = anchors.get(pos).copied()?;
    let nanos = if c_hi == capacity {
        t_hi.max(1)
    } else if let Some((c_lo, t_lo)) = pos.checked_sub(1).and_then(|i| anchors.get(i).copied()) {
        if t_hi <= t_lo {
            t_hi.max(1)
        } else {
            let span = (c_hi - c_lo) as u128;
            let offset = (capacity - c_lo) as u128;
            let interp = u128::from(t_lo) + (u128::from(t_hi - t_lo) * offset) / span;
            (interp.min(u128::from(u64::MAX)) as u64).max(1)
        }
    } else if let Some(floor) = decode_floor {
        let t_lo = floor.min(t_hi);
        if t_hi <= t_lo {
            t_hi.max(1)
        } else {
            let interp =
                u128::from(t_lo) + (u128::from(t_hi - t_lo) * capacity as u128) / c_hi as u128;
            (interp.min(u128::from(u64::MAX)) as u64).max(1)
        }
    } else {
        let (c_hi2, t_hi2) = anchors.get(pos + 1).copied()?;
        if t_hi2 <= t_hi {
            t_hi.max(1)
        } else {
            let span = (c_hi2 - c_hi) as u128;
            let back = (c_hi - capacity) as u128;
            let drop = (u128::from(t_hi2 - t_hi) * back) / span;
            let line = u128::from(t_hi).saturating_sub(drop);
            let prop_floor = (u128::from(t_hi) * capacity as u128) / c_hi as u128;
            (line.max(prop_floor).min(u128::from(u64::MAX)) as u64).max(1)
        }
    };
    Some(cost::PrefillPredictor::constant(capacity, nanos))
}

impl RequestScheduler {
    pub fn checkpoint_planning_scope(&self) -> PlanningScope<'_> {
        let mut slot = self.checkpoint_selections.borrow_mut();
        let owns_scope = slot.is_none();
        if owns_scope {
            *slot = Some(SelectionCache {
                #[cfg(debug_assertions)]
                prefill_cost_gen: self.costs.prefill_cost_gen(),
                #[cfg(debug_assertions)]
                snapshot_cost_gen: self.costs.snapshot_cost_gen(),
                ..SelectionCache::default()
            });
        }
        PlanningScope {
            cache: &self.checkpoint_selections,
            owns_scope,
        }
    }
    pub(super) fn revoke_unused_anchor_guards(&mut self) -> bool {
        let handle = self
            .slots
            .iter()
            .filter_map(|slot| slot.request.as_ref())
            .filter(|request| request.anchor_guard.is_some())
            .min_by_key(|request| {
                (
                    request.checkpoints.demand_epoch,
                    request.handle.slot,
                    request.handle.generation,
                )
            })
            .map(|request| request.handle);
        let Some(handle) = handle else {
            return false;
        };
        let guard = self
            .request_mut(handle)
            .unwrap()
            .anchor_guard
            .take()
            .unwrap();
        self.release_snapshot(guard);
        true
    }

    /// Each prefill capacity a request can use, with its measured non-terminal and terminal
    /// costs when known and nonzero. Selection reads the costs once instead of once per chunk of
    /// every interval.
    fn prefill_catalog_costs_for(&self, prompt_logprobs: bool) -> Vec<PrefillCatalogCost> {
        let catalog = if prompt_logprobs {
            &self.scored_prefill_catalog
        } else {
            &self.prefill_catalog
        };
        let kind = if prompt_logprobs {
            GraphKind::ScoredPrefill
        } else {
            GraphKind::Prefill
        };
        let has_terminal_catalog = !prompt_logprobs && !self.terminal_prefill_catalog.is_empty();
        let mut entries: Vec<PrefillCatalogCost> = catalog
            .iter()
            .map(|&capacity| {
                // Prefill dispatch retains measured costs after expiry; aging alone
                // does not make its predicted work unknown. Prefer same-capacity solo
                // siblings (preserving affine partial-fill and history slopes) before
                // falling back to measured packed prefill peers so packed-only workloads
                // still price prompt-endpoint and terminal captures.
                let solo_prefill = self.costs.prefill_predictor(kind, capacity);
                if !has_terminal_catalog {
                    let prefill = solo_prefill
                        .or_else(|| self.costs.packed_prefill_predictor(kind, capacity));
                    return PrefillCatalogCost {
                        capacity,
                        has_terminal: false,
                        non_terminal: prefill,
                        terminal: prefill,
                    };
                }
                let has_terminal = self.terminal_prefill_catalog.binary_search(&capacity).is_ok();
                let solo_terminal = if has_terminal {
                    self.costs
                        .prefill_predictor(GraphKind::TerminalPrefill, capacity)
                } else {
                    None
                };
                let prefill = solo_prefill
                    .or(solo_terminal)
                    .or_else(|| self.costs.packed_prefill_predictor(kind, capacity));
                let terminal = if has_terminal {
                    solo_terminal
                        .or(solo_prefill)
                        .or_else(|| {
                            self.costs
                                .packed_prefill_predictor(GraphKind::TerminalPrefill, capacity)
                        })
                        .or(prefill)
                } else {
                    prefill
                };
                let non_terminal = prefill.or(terminal);
                PrefillCatalogCost {
                    capacity,
                    has_terminal,
                    non_terminal,
                    terminal,
                }
            })
            .collect();
        // When an ordinary prefill catalog is partially warmed (e.g., a cold burst of
        // >2,048-token prompts has measured `prefill3072`/`4096` plus `terminal_prefill512`
        // or a decode floor, while intermediate solo capacities such as `1024`/`2048` and
        // packed prefill remain unmeasured), fill unmeasured smaller catalog slots by
        // bounded two-point interpolation across measured catalog peers + decode floor so
        // interior `Message` checkpoint planning does not deadlock in `unknown_cost`.
        // Unmeasured capacities above the largest measured anchor stay `None`, and
        // `ScoredPrefill` stays strictly isolated.
        if !prompt_logprobs
            && entries
                .iter()
                .any(|e| e.non_terminal.is_none() || (e.has_terminal && e.terminal.is_none()))
        {
            let decode_floor = self.costs.min_decode_floor_ns();
            let mut nt_anchors = Vec::with_capacity(entries.len());
            for entry in &entries {
                if let Some(pred) = entry.non_terminal {
                    let ns = pred.predict(entry.capacity, 0);
                    if ns > 0 {
                        nt_anchors.push((entry.capacity, ns));
                    }
                }
            }
            if !nt_anchors.is_empty() {
                let mut term_anchors = Vec::new();
                if has_terminal_catalog {
                    term_anchors.reserve(entries.len());
                    for entry in &entries {
                        if let Some(pred) = entry.terminal.or(entry.non_terminal) {
                            let ns = pred.predict(entry.capacity, 0);
                            if ns > 0 {
                                term_anchors.push((entry.capacity, ns));
                            }
                        }
                    }
                }
                for entry in &mut entries {
                    if entry.non_terminal.is_none() {
                        entry.non_terminal = interpolate_catalog_peer_predictor(
                            &nt_anchors,
                            entry.capacity,
                            decode_floor,
                        );
                    }
                    if entry.has_terminal {
                        if entry.terminal.is_none() {
                            entry.terminal = interpolate_catalog_peer_predictor(
                                &term_anchors,
                                entry.capacity,
                                decode_floor,
                            )
                            .or(entry.non_terminal);
                        }
                    } else {
                        entry.terminal = entry.non_terminal;
                    }
                }
            }
        }
        entries
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn prefill_catalog_costs(&self, request: &LiveRequest) -> Vec<PrefillCatalogCost> {
        self.prefill_catalog_costs_for(request.prompt_logprobs)
    }

    /// Returns a cached [`PrefillCatalogPlan`] when inside a [`PlanningScope`] so
    /// every request evaluated during a single scheduling step shares one predictor
    /// snapshot without repeating `cost::CostModel` lookups or `Vec` allocations.
    ///
    /// **Invariant:** a [`PlanningScope`] is strictly an immutable planning snapshot
    /// (`&RequestScheduler`); callers must never record cost observations while a
    /// scope is live, or cached plans would read stale predictors. Debug builds
    /// enforce this against `self.costs.prefill_cost_gen()`.
    fn prefill_catalog_plan_for(
        &self,
        prompt_logprobs: bool,
    ) -> std::sync::Arc<PrefillCatalogPlan> {
        let slot = usize::from(prompt_logprobs);
        if let Some(plan) = self
            .checkpoint_selections
            .borrow()
            .as_ref()
            .and_then(|cache| {
                #[cfg(debug_assertions)]
                debug_assert_eq!(
                    cache.prefill_cost_gen,
                    self.costs.prefill_cost_gen(),
                    "PlanningScope cached PrefillCatalogPlan observed a prefill cost mutation",
                );
                cache.catalog_plans[slot].clone()
            })
        {
            return plan;
        }
        let plan = std::sync::Arc::new(PrefillCatalogPlan::from_entries(
            self.prefill_catalog_costs_for(prompt_logprobs),
        ));
        if let Some(cache) = self.checkpoint_selections.borrow_mut().as_mut() {
            #[cfg(debug_assertions)]
            debug_assert_eq!(
                cache.prefill_cost_gen,
                self.costs.prefill_cost_gen(),
                "PlanningScope cached PrefillCatalogPlan observed a prefill cost mutation",
            );
            cache.catalog_plans[slot] = Some(std::sync::Arc::clone(&plan));
        }
        plan
    }

    /// Returns a cached `GraphKind::Snapshot` batch-1 measured duration when inside
    /// a [`PlanningScope`].
    ///
    /// **Invariant:** a [`PlanningScope`] must not span cost-model mutations; debug
    /// builds verify `cache.snapshot_cost_gen == self.costs.snapshot_cost_gen()`.
    fn snapshot_copy_ns_cached(&self) -> Option<u64> {
        if let Some(cached) = self
            .checkpoint_selections
            .borrow()
            .as_ref()
            .and_then(|cache| {
                #[cfg(debug_assertions)]
                debug_assert_eq!(
                    cache.snapshot_cost_gen,
                    self.costs.snapshot_cost_gen(),
                    "PlanningScope cached snapshot_copy_ns observed a snapshot cost mutation",
                );
                cache.snapshot_copy_ns
            })
        {
            return cached;
        }
        let measured = self.costs.measured_duration(GraphKind::Snapshot, 1);
        if let Some(cache) = self.checkpoint_selections.borrow_mut().as_mut() {
            #[cfg(debug_assertions)]
            debug_assert_eq!(
                cache.snapshot_cost_gen,
                self.costs.snapshot_cost_gen(),
                "PlanningScope cached snapshot_copy_ns observed a snapshot cost mutation",
            );
            cache.snapshot_copy_ns = Some(measured);
        }
        measured
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn interval_prefill_ns(
        request: &LiveRequest,
        catalog: &[PrefillCatalogCost],
        terminal_window: usize,
        start: usize,
        end: usize,
    ) -> Option<u64> {
        let plan = PrefillCatalogPlan::from_entries(catalog.to_vec());
        Self::interval_prefill_ns_with_plan(request, &plan, terminal_window, start, end)
    }

    fn interval_prefill_ns_with_plan(
        request: &LiveRequest,
        plan: &PrefillCatalogPlan,
        terminal_window: usize,
        start: usize,
        end: usize,
    ) -> Option<u64> {
        Self::interval_prefill_ns_for_plan(
            &request.checkpoints.window_ends,
            &request.prefill_spans,
            plan,
            terminal_window,
            start,
            end,
        )
    }

    fn interval_prefill_ns_for_plan(
        window_ends: &[usize],
        prefill_spans: &[std::ops::Range<usize>],
        plan: &PrefillCatalogPlan,
        terminal_window: usize,
        mut start: usize,
        end: usize,
    ) -> Option<u64> {
        let catalog = &plan.entries;
        let has_terminal_catalog = plan.has_terminal_catalog;
        let uniform = terminal_window == 0 && !has_terminal_catalog;
        // With every non-terminal cost known and full-chunk affine in `start_position`,
        // a full chunk of the per-token cheapest capacity dominates every partial fill
        // (since `theta_0 >= 0`), so consecutive full chunks before the next window end,
        // span start, terminal window, or capacity crossover collapse to O(1) arithmetic.
        let constant_stride = plan.constant_stride;
        let all_affine = plan.all_affine;
        let max_terminal_cap = plan.max_terminal_cap;
        let no_spans = prefill_spans.is_empty();
        let mut total = 0u64;
        debug_assert!(
            window_ends.windows(2).all(|w| w[0] < w[1]),
            "window_ends must be strictly increasing"
        );
        // Fast path for uniform, span-free, constant-cost catalogs (all predictors
        // independent of `start_position` and fill): strides full chunks in O(1) and
        // prices remainder chunks directly from the flat `(capacity, nanos)` slice.
        if uniform && no_spans && !plan.constant_entries.is_empty() {
            while start < end {
                let limit = if window_ends.is_empty() {
                    end
                } else {
                    let idx = window_ends.partition_point(|&limit| limit <= start);
                    window_ends
                        .get(idx)
                        .copied()
                        .map_or(end, |limit| limit.min(end))
                };
                if let Some((capacity, nanos)) = constant_stride {
                    let chunks = limit.saturating_sub(start) / capacity;
                    if chunks > 0 {
                        #[cfg(test)]
                        tests::STRIDE_RUNS.set(tests::STRIDE_RUNS.get() + 1);
                        total = total.checked_add(nanos.checked_mul(chunks as u64)?)?;
                        start += chunks * capacity;
                        continue;
                    }
                }
                let step_remaining = limit.saturating_sub(start);
                let mut best: Option<(usize, u64)> = None;
                for &(cap, nanos) in &plan.constant_entries {
                    let work = cap.min(step_remaining);
                    if work == 0 {
                        continue;
                    }
                    if cheaper(work, nanos, best) {
                        best = Some((work, nanos));
                    }
                }
                let (work, nanos) = best?;
                start += work;
                total = total.checked_add(nanos)?;
            }
            return Some(total);
        }
        while start < end {
            let limit = if window_ends.is_empty() {
                end
            } else {
                let idx = window_ends.partition_point(|&limit| limit <= start);
                window_ends
                    .get(idx)
                    .copied()
                    .map_or(end, |limit| limit.min(end))
            };
            let step_remaining = limit.saturating_sub(start);
            let terminal_only = has_terminal_catalog
                && catalog.last().is_some_and(|last| {
                    let mut through = start.saturating_add(last.capacity).min(limit);
                    if !no_spans
                        && let Some(span) = prefill_spans
                            .iter()
                            .find(|span| span.start < through && through < span.end)
                    {
                        through = span.start;
                    }
                    through >= limit && step_remaining <= last.capacity
                })
                && catalog
                    .iter()
                    .find(|entry| entry.capacity >= step_remaining)
                    .is_some_and(|entry| entry.has_terminal);
            if !terminal_only
                && (constant_stride.is_some() || all_affine)
                && (no_spans
                    || !prefill_spans
                        .iter()
                        .any(|span| span.start <= start && start < span.end))
            {
                let mut bound = if no_spans {
                    limit
                } else {
                    prefill_spans
                        .iter()
                        .map(|span| span.start)
                        .filter(|&span_start| start < span_start)
                        .fold(limit, usize::min)
                };
                if has_terminal_catalog {
                    bound = bound.min(limit.saturating_sub(max_terminal_cap));
                }
                if !uniform {
                    // Stop before the window's terminal chunk and any penultimate chunk inside the
                    // SWA tail protection window so those chunks price with `terminal_ns`.
                    bound = bound.min(limit.saturating_sub(terminal_window + 1));
                }
                if let Some((capacity, nanos)) = constant_stride {
                    let chunks = bound.saturating_sub(start) / capacity;
                    if chunks > 0 {
                        #[cfg(test)]
                        tests::STRIDE_RUNS.set(tests::STRIDE_RUNS.get() + 1);
                        total = total.checked_add(nanos.checked_mul(chunks as u64)?)?;
                        start += chunks * capacity;
                        continue;
                    }
                } else if all_affine && start < bound {
                    let mut best: Option<(usize, u64, usize)> = None;
                    for (idx, entry) in plan.affine_entries.iter().enumerate() {
                        let nanos = entry.predictor.predict(entry.capacity, start as u64);
                        if cheaper(entry.capacity, nanos, best.map(|(w, n, _)| (w, n))) {
                            best = Some((entry.capacity, nanos, idx));
                        }
                    }
                    if let Some((win_cap, _, win_idx)) = best {
                        let win = &plan.affine_entries[win_idx];
                        let win_aff = win.affine;
                        let win_intercept = win.intercept_per_tok;
                        let win_slope = win.slope_per_tok;
                        let mut limit_pos = bound;
                        for other in &plan.affine_entries {
                            if other.capacity == win_cap {
                                continue;
                            }
                            if other.slope_per_tok < win_slope {
                                let diff_intercept = other.intercept_per_tok - win_intercept;
                                let diff_slope = win_slope - other.slope_per_tok;
                                if diff_intercept <= 0.0 {
                                    limit_pos = start;
                                    break;
                                }
                                let cross = (diff_intercept / diff_slope).floor();
                                if cross < limit_pos as f64 {
                                    limit_pos = cross.max(start as f64) as usize;
                                }
                            }
                        }
                        let chunks = limit_pos.saturating_sub(start) / win_cap;
                        if chunks > 0 {
                            #[cfg(test)]
                            tests::STRIDE_RUNS.set(tests::STRIDE_RUNS.get() + 1);
                            let step_ns = if let Some(nanos) = win_aff.exact_constant_ns {
                                nanos.checked_mul(chunks as u64)?
                            } else {
                                let m = chunks as f64;
                                let sum = m * win_aff.intercept_ns
                                    + win_aff.slope_per_pos_ns
                                        * (m * start as f64
                                            + win_cap as f64 * (m * (m - 1.0) * 0.5));
                                if !sum.is_finite() || sum >= u64::MAX as f64 {
                                    return None;
                                }
                                sum.floor().max(m) as u64
                            };
                            total = total.checked_add(step_ns)?;
                            start += chunks * win_cap;
                            continue;
                        }
                    }
                }
            }
            let pricing_capacity = if plan.all_predictors_known {
                None
            } else {
                catalog
                    .iter()
                    .map(|entry| entry.capacity)
                    .find(|&capacity| capacity >= step_remaining)
                    .or_else(|| catalog.last().map(|entry| entry.capacity))
            };
            let mut best: Option<(usize, u64)> = None;
            let mut max_work = 0usize;
            for entry in catalog {
                let mut through = start.saturating_add(entry.capacity).min(limit);
                if !no_spans
                    && let Some(span) = prefill_spans
                        .iter()
                        .find(|span| span.start < through && through < span.end)
                {
                    through = span.start;
                }
                let work = through.saturating_sub(start);
                if work == 0 {
                    continue;
                }
                let is_terminal = entry.has_terminal
                    && (through >= limit
                        || (terminal_window > 0
                            && limit.saturating_sub(through) <= terminal_window));
                if terminal_only && !is_terminal {
                    continue;
                }
                let adds_work = work > max_work;
                max_work = max_work.max(work);
                let predictor = if is_terminal {
                    entry.terminal
                } else {
                    entry.non_terminal
                };
                // Only an unmeasured pricing capacity that adds work makes the price
                // unknown: the pricing capacity covers at least as much work, so the
                // skip loses no capacity that could cover more.
                let Some(predictor) = predictor else {
                    if !adds_work || Some(entry.capacity) != pricing_capacity {
                        continue;
                    }
                    return None;
                };
                let nanos = predictor.predict(work, start as u64);
                if cheaper(work, nanos, best) {
                    best = Some((work, nanos));
                }
            }
            let (work, nanos) = best?;
            start += work;
            total = total.checked_add(nanos)?;
        }
        Some(total)
    }

    /// Read-only estimate of GPU prefill nanoseconds saved by starting prefill at
    /// `candidate_start` instead of `resident_start` for a prompt of `prompt_tokens`
    /// with optional atomic `prefill_spans` and `conditioned_inputs`.
    ///
    /// Prices the difference between the viable remaining prefill plans
    /// `[resident_start, prompt_tokens)` and `[candidate_start, prompt_tokens)` using
    /// the scheduler's prepared graph catalog and retained `PrefillPredictor` models,
    /// including terminal/scored variants, sliding-window terminal tails, atomic spans,
    /// conditioned window boundaries, and partial fills, without creating a `LiveRequest`.
    ///
    /// Returns `None` when required prefill capacities are still unmeasured (cold) or
    /// when `candidate_start <= resident_start` or bounds are invalid, so callers can
    /// apply a cold fallback estimate. Returns `Some(0)` when both start positions
    /// price identically (for example, both fit in the same partial tail chunk).
    #[cfg(any(feature = "server", test))]
    pub(crate) fn estimate_prefill_delta_ns(
        &self,
        prompt_tokens: usize,
        resident_start: usize,
        candidate_start: usize,
        prompt_logprobs: bool,
        prefill_spans: &[std::ops::Range<usize>],
        conditioned_inputs: &[ConditionedInput],
    ) -> Option<u64> {
        if candidate_start <= resident_start || candidate_start > prompt_tokens {
            return None;
        }
        let plan = self.prefill_catalog_plan_for(prompt_logprobs);
        let terminal_window = if prompt_logprobs {
            0
        } else {
            self.terminal_prefill_window()
        };
        let resident_windows = if conditioned_inputs.is_empty() {
            Vec::new()
        } else {
            self.conditioned_window_ends(prompt_tokens, resident_start, conditioned_inputs)
        };
        let from_resident = Self::interval_prefill_ns_for_plan(
            &resident_windows,
            prefill_spans,
            &plan,
            terminal_window,
            resident_start,
            prompt_tokens,
        )?;
        let from_candidate = if candidate_start == prompt_tokens {
            0
        } else {
            let candidate_windows = if conditioned_inputs.is_empty() {
                Vec::new()
            } else {
                self.conditioned_window_ends(prompt_tokens, candidate_start, conditioned_inputs)
            };
            Self::interval_prefill_ns_for_plan(
                &candidate_windows,
                prefill_spans,
                &plan,
                terminal_window,
                candidate_start,
                prompt_tokens,
            )?
        };
        Some(from_resident.saturating_sub(from_candidate))
    }

    fn checkpoint_selection(&self, request: &LiveRequest) -> (CheckpointAccounting, bool, bool) {
        self.checkpoint_selection_cached(request, true)
    }

    fn checkpoint_selection_cached(
        &self,
        request: &LiveRequest,
        quote_storage: bool,
    ) -> (CheckpointAccounting, bool, bool) {
        if let Some(value) = self
            .checkpoint_selections
            .borrow()
            .as_ref()
            .and_then(|cache| cache.selections.get(request.handle, quote_storage))
        {
            return value.clone();
        }
        let selection = self.checkpoint_selection_uncached(request, quote_storage);
        if let Some(cache) = self.checkpoint_selections.borrow_mut().as_mut() {
            cache
                .selections
                .insert(request.handle, quote_storage, selection.clone());
        }
        selection
    }

    fn split_overhead_ns_with_plan(
        request: &LiveRequest,
        plan: &PrefillCatalogPlan,
        terminal_window: usize,
        left: usize,
        whole: u64,
        endpoint: usize,
        right: usize,
    ) -> Option<u64> {
        let before =
            Self::interval_prefill_ns_with_plan(request, plan, terminal_window, left, endpoint)?;
        let after =
            Self::interval_prefill_ns_with_plan(request, plan, terminal_window, endpoint, right)?;
        Some(before.saturating_add(after).saturating_sub(whole))
    }

    fn anchor_split_ns_with_plan(
        request: &LiveRequest,
        plan: &PrefillCatalogPlan,
        terminal_window: usize,
        start: usize,
        end: usize,
        anchor: usize,
        known_whole: Option<u64>,
    ) -> Option<(u64, u64)> {
        let whole = match known_whole {
            Some(nanos) => nanos,
            None => {
                Self::interval_prefill_ns_with_plan(request, plan, terminal_window, start, end)?
            }
        };
        let split_ns = Self::split_overhead_ns_with_plan(
            request,
            plan,
            terminal_window,
            start,
            whole,
            anchor,
            end,
        )?;
        Some((whole, split_ns))
    }

    #[cfg(test)]
    fn anchor_split_ns(
        request: &LiveRequest,
        catalog: &[PrefillCatalogCost],
        terminal_window: usize,
        start: usize,
        end: usize,
        anchor: usize,
    ) -> Option<(u64, u64)> {
        let plan = PrefillCatalogPlan::from_entries(catalog.to_vec());
        Self::anchor_split_ns_with_plan(request, &plan, terminal_window, start, end, anchor, None)
    }

    fn anchor_baseline_start(request: &LiveRequest) -> usize {
        request
            .checkpoints
            .baseline_interval
            .filter(|&(_, end)| end == request.prompt_tokens)
            .map_or(request.admission_reused_tokens as usize, |(start, _)| start)
            .max(request.admission_reused_tokens as usize)
    }

    /// Whether `raw_anchor` advances the request's cached prefix by less than one KV page
    /// (`page_tokens`). Splitting prefill at an interior anchor inside a single sub-page
    /// suffix cannot add a full KV page of reusable prefix and would force an entire extra
    /// prefill step just for the short trailing generation prefix (for example `<think>`).
    fn sub_page_interior_anchor(&self, request: &LiveRequest, raw_anchor: usize) -> bool {
        let baseline_start = Self::anchor_baseline_start(request);
        raw_anchor < request.prompt_tokens
            && raw_anchor.saturating_sub(baseline_start) < self.capabilities.page_tokens
    }

    fn budget_interior_anchor(&self, request: &LiveRequest) -> bool {
        self.policy.checkpoint_extra_work_fraction == 0.0
            || !request.preserve_message_anchor
            || self.sub_page_interior_anchor(request, request.checkpoint_anchor())
    }

    fn keep_unmeasured_interior_anchor(&self, request: &LiveRequest, raw_anchor: usize) -> bool {
        let fraction = self.policy.checkpoint_extra_work_fraction;
        if fraction >= 1.0 {
            return true;
        }
        if fraction == 0.0 {
            return false;
        }
        let baseline_start = Self::anchor_baseline_start(request);
        !((baseline_start > 0 || request.preserve_message_anchor)
            && self.sub_page_interior_anchor(request, raw_anchor))
    }

    /// Whether this request's trailing sub-page interior anchor was suppressed at admission by
    /// `trailing_anchor_gate` and has not since been satisfied by a cache restore/rebind.
    #[inline]
    fn suppress_trailing_interior_anchor(&self, request: &LiveRequest, raw_anchor: usize) -> bool {
        request.suppressed_trailing_anchor == Some(raw_anchor)
            && raw_anchor < request.prompt_tokens
            && request.admission_reused_tokens < raw_anchor as u64
    }

    /// Returns the minimum incremental token gain required before publishing a new
    /// non-root checkpoint when VMM-aliased snapshot backing enters persistent occupancy
    /// pressure on a shared KV/snapshot pool.
    ///
    /// Gated on persistent cache occupancy (`snapshot_backing_pages` + `cached_pages`)
    /// rather than transient `free_pages` so active-request KV reservations during a
    /// high-concurrency cold ramp cannot falsely trigger striding while snapshot backing
    /// is still small:
    /// - Un-aliased pools (`snapshot_pages.is_empty()`), small-alias synthetic pools
    ///   (`alias_pages < 8`), pools with `< 25%` snapshot backing, or pools with
    ///   `>= 24%` persistent headroom and `< 50%` backing: returns `None` (no-op).
    /// - Tier 1 (`< 24%` persistent headroom or `>= 50%` backing): `alias_pages / 4`
    ///   (e.g. 1,024 tokens at 33 pages/slot).
    /// - Tier 2 (`< 18%` persistent headroom or `>= 56%` backing): `alias_pages / 2`
    ///   (e.g. 2,048 tokens at 33 pages/slot).
    /// - Tier 3 (`< 12%` persistent headroom or `>= 62%` backing): full `alias_pages`
    ///   break-even ROI (e.g. 4,224 tokens at 33 pages/slot).
    fn vmm_snapshot_stride_tokens(&self) -> Option<u64> {
        let alias_pages = self.snapshot_alias_index.max_alias_pages;
        if alias_pages < 8 {
            return None;
        }
        let total_pages = self.limits.pages as usize;
        if total_pages == 0 {
            return None;
        }
        let backing_pages = self.stats.snapshot_backing_pages;
        if backing_pages.saturating_mul(4) < total_pages {
            return None;
        }
        let cached_pages = self.cache.stats().cached_pages;
        let persistent_free = total_pages.saturating_sub(backing_pages.saturating_add(cached_pages));
        let stride_pages = if persistent_free.saturating_mul(100) < total_pages.saturating_mul(12)
            || backing_pages.saturating_mul(100) >= total_pages.saturating_mul(62)
        {
            // Severe persistent pressure (< 12% persistent headroom or >= 62% backing): full alias ROI.
            alias_pages
        } else if persistent_free.saturating_mul(100) < total_pages.saturating_mul(18)
            || backing_pages.saturating_mul(100) >= total_pages.saturating_mul(56)
        {
            // Moderate persistent pressure (< 18% persistent headroom or >= 56% backing): half alias.
            (alias_pages / 2).max(1)
        } else if persistent_free.saturating_mul(100) < total_pages.saturating_mul(24)
            || backing_pages.saturating_mul(100) >= total_pages.saturating_mul(50)
        {
            // Mild persistent pressure (< 24% persistent headroom or >= 50% backing): quarter alias.
            (alias_pages / 4).max(1)
        } else {
            return None;
        };
        Some((stride_pages as u64).saturating_mul(self.capabilities.page_tokens as u64))
    }

    /// Update `trailing_anchor_gate` from a fresh open-reasoning admission lookup and decide
    /// whether to suppress a trailing sub-page interior anchor (`0 < prompt_len - raw_anchor <
    /// page_tokens`) for the new request.
    pub(super) fn decide_suppressed_trailing_anchor(
        &mut self,
        fresh_admission: bool,
        prompt_logprobs: bool,
        preserve_message_anchor: bool,
        inbound_present: bool,
        history: &PrefixHistory,
        message_boundaries: &[usize],
        prompt_len: usize,
        matched_checkpoint: Option<CheckpointId>,
        matched_tokens: u64,
        consumed: u64,
    ) -> Option<usize> {
        if !fresh_admission
            || prompt_logprobs
            || !preserve_message_anchor
            || self.limits.snapshots == 0
            || self.policy.checkpoint_extra_work_fraction == 0.0
        {
            return None;
        }
        let page_tokens = self.capabilities.page_tokens;
        let query_len = prompt_len as u64;
        let mut stripped = false;
        if !inbound_present
            && matched_tokens < query_len
            && self.trailing_anchor_gate.has_skipped_anchors()
        {
            for &end in message_boundaries.iter().rev() {
                let end_u64 = end as u64;
                if end_u64 <= matched_tokens || end_u64 >= query_len {
                    continue;
                }
                if let Some(key) = history.key_at(end_u64)
                    && self
                        .trailing_anchor_gate
                        .skipped_anchor_missed(&key, query_len)
                {
                    self.trailing_anchor_gate.note_stripped();
                    stripped = true;
                    break;
                }
            }
        }
        if !stripped
            && !inbound_present
            && query_len > matched_tokens
            && let Some(id) = matched_checkpoint
            && let Ok(cp) = self.cache.checkpoint(id)
        {
            let role = cp.retention_rank().role;
            let page_u64 = page_tokens as u64;
            if role == RetentionRole::Anchor
                && self
                    .cache
                    .has_ready_subpage_endpoint_child(id, page_u64, query_len)
                && self.trailing_anchor_gate.take_probed_anchor(id)
            {
                self.trailing_anchor_gate.note_stripped();
            } else if self.trailing_anchor_gate.is_suppressed_endpoint(id) {
                self.trailing_anchor_gate.note_unstripped();
            } else if role == RetentionRole::Endpoint
                && let Some(parent_id) = cp.parent()
                && let Ok(parent) = self.cache.checkpoint(parent_id)
                && parent.retention_rank().role == RetentionRole::Anchor
            {
                let gap = matched_tokens.saturating_sub(parent.prefix().consumed_tokens);
                if gap > 0 && gap < page_u64 {
                    self.trailing_anchor_gate.note_unstripped();
                }
            }
        }
        let raw_anchor = message_boundaries.last().copied().unwrap_or(prompt_len);
        let trailing_subpage = raw_anchor > consumed as usize
            && raw_anchor < prompt_len
            && prompt_len.saturating_sub(raw_anchor) < page_tokens;
        if trailing_subpage && !self.trailing_anchor_gate.should_preserve() {
            Some(raw_anchor)
        } else {
            None
        }
    }

    pub(super) fn request_anchor_endpoint(&self, request: &LiveRequest) -> Option<usize> {
        if self.limits.snapshots == 0 {
            return None;
        }
        let raw_anchor = request.checkpoint_anchor();
        if self.suppress_trailing_interior_anchor(request, raw_anchor) {
            return Some(request.prompt_tokens);
        }
        if raw_anchor >= request.prompt_tokens
            || request.prefix_tokens == raw_anchor as u64
            || !self.budget_interior_anchor(request)
        {
            return Some(raw_anchor);
        }
        if let Some((latched_raw, latched_prompt, chosen)) = request.checkpoints.budgeted_anchor
            && latched_raw == raw_anchor
            && latched_prompt == request.prompt_tokens
        {
            return Some(chosen);
        }
        let baseline_start = request
            .checkpoints
            .baseline_interval
            .filter(|&(_, end)| end == request.prompt_tokens)
            .map_or(request.admission_reused_tokens as usize, |(start, _)| start);
        let price_start = if baseline_start < raw_anchor {
            baseline_start
        } else if baseline_start == request.prompt_tokens {
            let gpu_reused = request
                .admission_reused_tokens
                .saturating_sub(request.inbound_reused_tokens) as usize;
            if gpu_reused < raw_anchor {
                gpu_reused
            } else if request.inbound_reused_tokens == 0 {
                if request
                    .history
                    .key_at(raw_anchor as u64)
                    .and_then(|key| self.cache.ready_by_prefix(&key))
                    .is_some()
                {
                    return Some(raw_anchor);
                }
                if request
                    .prefix
                    .and_then(|id| self.cache.checkpoint(id).ok())
                    .is_some_and(|cp| cp.retention_rank().role == RetentionRole::Anchor)
                {
                    return Some(request.prompt_tokens);
                }
                0
            } else {
                return Some(raw_anchor);
            }
        } else {
            return Some(raw_anchor);
        };
        let plan = self.prefill_catalog_plan_for(request.prompt_logprobs);
        let terminal_window = if request.prompt_logprobs {
            0
        } else {
            self.terminal_prefill_window()
        };
        let fraction = self.policy.checkpoint_extra_work_fraction;
        let keep_raw = match Self::anchor_split_ns_with_plan(
            request,
            &plan,
            terminal_window,
            price_start,
            request.prompt_tokens,
            raw_anchor,
            None,
        ) {
            Some((whole, split_ns)) => anchor_split_affordable(
                request.checkpoints.initial_prefill_ns.unwrap_or(whole),
                split_ns,
                request.checkpoints.extra_spent_ns,
                fraction,
            ),
            None => self.keep_unmeasured_interior_anchor(request, raw_anchor),
        };
        if keep_raw {
            Some(raw_anchor)
        } else {
            Some(request.prompt_tokens)
        }
    }

    pub(super) fn is_request_anchor_endpoint(&self, request: &LiveRequest, endpoint: u64) -> bool {
        self.request_anchor_endpoint(request)
            .is_some_and(|anchor| endpoint == anchor as u64)
    }

    #[inline]
    fn has_reusable_cuts(request: &LiveRequest, start: usize) -> bool {
        let cuts = &request.checkpoints.cuts;
        cuts.iter().any(|cut| cut.role != RetentionRole::Anchor)
            || cuts.iter().any(|cut| {
                cut.role == RetentionRole::Anchor
                    && cut.endpoint > start
                    && (request.anchor_guard.is_some()
                        || request.checkpoints.extra_spent_ns > 0
                        || cut.split_ns > 0)
            })
    }

    fn checkpoint_selection_uncached(
        &self,
        request: &LiveRequest,
        quote_storage: bool,
    ) -> (CheckpointAccounting, bool, bool) {
        #[cfg(test)]
        tests::SELECTIONS.set(tests::SELECTIONS.get() + 1);
        let mut accounting = request.checkpoints.clone();
        let start = Self::prefill_cursor(request);
        if Self::has_reusable_cuts(request, start) {
            return (accounting, false, false);
        }
        accounting.cuts.clear();
        accounting.reserved_ns = 0;
        if self.limits.snapshots == 0 {
            return (accounting, false, false);
        }
        let raw_anchor = request.checkpoint_anchor();
        let (baseline_start, baseline_end) = *accounting.baseline_interval.get_or_insert((
            request.admission_reused_tokens as usize,
            request.prompt_tokens,
        ));
        let plan = self.prefill_catalog_plan_for(request.prompt_logprobs);
        let terminal_window = if request.prompt_logprobs {
            0
        } else {
            self.terminal_prefill_window()
        };
        let mut fresh_baseline_ns = None;
        if accounting.initial_prefill_ns.is_none() {
            let computed = Self::interval_prefill_ns_with_plan(
                request,
                &plan,
                terminal_window,
                baseline_start,
                baseline_end,
            );
            accounting.initial_prefill_ns = computed;
            fresh_baseline_ns = computed;
        }
        let fraction = self.policy.checkpoint_extra_work_fraction;
        // Under a nonzero fraction, requests whose generation prompt opens a
        // reasoning block (`preserve_message_anchor`, set when
        // `output.content.start == OutputStart::Reasoning`) retain `raw_anchor`
        // without charging its split once `raw_anchor` advances the cached prefix
        // by at least one KV page (`page_tokens`), so stripped reasoning tags do
        // not break multi-turn reuse while short sub-page suffixes do not pay a
        // full second prefill step.
        // Otherwise an interior message boundary is kept only when its predicted
        // split overhead fits the request's extra-work allowance (reducing to
        // exact zero split cost when `fraction == 0.0`). Unknown prefill costs
        // retain best-effort interior anchors under nonzero fractions when they
        // advance the cached prefix by at least one KV page (or `fraction >= 1.0`)
        // and otherwise fall back to the zero-split prompt end.
        let (anchor, anchor_split_ns) = if raw_anchor < request.prompt_tokens {
            if self.suppress_trailing_interior_anchor(request, raw_anchor) {
                accounting.budgeted_anchor = None;
                (request.prompt_tokens, 0)
            } else if !self.budget_interior_anchor(request) {
                accounting.budgeted_anchor = None;
                (raw_anchor, 0)
            } else if raw_anchor > start {
                let known_whole =
                    if start == baseline_start && request.prompt_tokens == baseline_end {
                        fresh_baseline_ns
                    } else {
                        None
                    };
                let (chosen, split_ns) = match Self::anchor_split_ns_with_plan(
                    request,
                    &plan,
                    terminal_window,
                    start,
                    request.prompt_tokens,
                    raw_anchor,
                    known_whole,
                ) {
                    Some((whole, split_ns)) => {
                        let budget_base = accounting.initial_prefill_ns.unwrap_or(whole);
                        if anchor_split_affordable(
                            budget_base,
                            split_ns,
                            accounting.extra_spent_ns,
                            fraction,
                        ) {
                            (raw_anchor, split_ns)
                        } else {
                            (request.prompt_tokens, 0)
                        }
                    }
                    None if self.keep_unmeasured_interior_anchor(request, raw_anchor) => {
                        (raw_anchor, 0)
                    }
                    None => (request.prompt_tokens, 0),
                };
                accounting.budgeted_anchor = Some((raw_anchor, request.prompt_tokens, chosen));
                (chosen, split_ns)
            } else if request.prefix_tokens != raw_anchor as u64
                && let Some((latched_raw, latched_prompt, chosen)) = accounting.budgeted_anchor
                && latched_raw == raw_anchor
                && latched_prompt == request.prompt_tokens
            {
                (chosen, 0)
            } else {
                accounting.budgeted_anchor = Some((raw_anchor, request.prompt_tokens, raw_anchor));
                (raw_anchor, 0)
            }
        } else {
            accounting.budgeted_anchor = None;
            (raw_anchor, 0)
        };
        let vmm_stride = self.vmm_snapshot_stride_tokens();
        let skip_vmm_low_gain_anchor = vmm_stride.is_some_and(|stride| {
            request.prefix_tokens > 0
                && (anchor as u64).saturating_sub(request.prefix_tokens) < stride
        });
        let accepted_anchor = if anchor > start && !skip_vmm_low_gain_anchor {
            accounting.reserved_ns = accounting.reserved_ns.saturating_add(anchor_split_ns);
            accounting.cuts.push(Cut {
                endpoint: anchor,
                role: RetentionRole::Anchor,
                split_ns: anchor_split_ns,
                copy_ns: 0,
            });
            Some(anchor as u64)
        } else {
            None
        };
        if fraction == 0.0 {
            return (accounting, false, false);
        }
        let Some(prefill) = accounting.initial_prefill_ns else {
            return (accounting, true, false);
        };
        let Some(copy_ns) = self.snapshot_copy_ns_cached() else {
            return (accounting, true, false);
        };
        let mut unknown = false;
        let mut budget = false;
        let available = allowance(prefill, fraction);
        let endpoint_candidate = (start < request.prompt_tokens && request.prompt_tokens != anchor)
            .then_some((request.prompt_tokens, RetentionRole::Endpoint));
        // Guaranteed `Some(_)` pricing lets us exit the candidate loop as soon as
        // remaining work budget cannot even cover `copy_ns` (since `split_ns >= 0`
        // and `unknown` cannot flip).
        let guaranteed_some = request.prefill_spans.is_empty()
            && plan.guaranteed_interval_some(request.prompt_tokens);
        // The interval between accepted cuts is shared by every candidate inside it.
        // Because `Message` candidates are visited in strictly decreasing order below
        // `anchor`, `left == start` and `right == min_cut` hold in O(1), and an
        // accepted `Message` cut's `before` cost (`[start, endpoint)`) is already the
        // exact `whole` interval for the next smaller candidate.
        let mut between: Option<((usize, usize), Option<u64>)> = None;
        let anchor_guard_active = usize::from(request.anchor_guard.is_some() && start < anchor);
        let mut future_cuts = accounting.cuts.len();
        let mut min_cut = accepted_anchor.map(|a| a as usize);
        let mut max_cut = min_cut;
        let mut consider_candidate = |endpoint: usize, role: RetentionRole| -> bool {
            if guaranteed_some
                && accounting
                    .extra_spent_ns
                    .saturating_add(accounting.reserved_ns)
                    .saturating_add(copy_ns)
                    > available
            {
                budget = true;
                return false;
            }
            let (left, right) = if role == RetentionRole::Message {
                (start, min_cut.unwrap_or(request.prompt_tokens))
            } else {
                (max_cut.unwrap_or(start), request.prompt_tokens)
            };
            debug_assert_eq!(
                left,
                accounting
                    .cuts
                    .iter()
                    .map(|cut| cut.endpoint)
                    .filter(|&cut| cut < endpoint)
                    .max()
                    .unwrap_or(start)
            );
            debug_assert_eq!(
                right,
                accounting
                    .cuts
                    .iter()
                    .map(|cut| cut.endpoint)
                    .filter(|&cut| endpoint < cut)
                    .min()
                    .unwrap_or(request.prompt_tokens)
            );
            let mut computed_before: Option<u64> = None;
            let split = if endpoint == right {
                Some(0)
            } else {
                let whole = match between {
                    Some((interval, nanos)) if interval == (left, right) => nanos,
                    _ => {
                        let nanos = Self::interval_prefill_ns_with_plan(
                            request,
                            &plan,
                            terminal_window,
                            left,
                            right,
                        );
                        between = Some(((left, right), nanos));
                        nanos
                    }
                };
                whole.and_then(|whole| {
                    let before = Self::interval_prefill_ns_with_plan(
                        request,
                        &plan,
                        terminal_window,
                        left,
                        endpoint,
                    )?;
                    computed_before = Some(before);
                    let after = Self::interval_prefill_ns_with_plan(
                        request,
                        &plan,
                        terminal_window,
                        endpoint,
                        right,
                    )?;
                    Some(before.saturating_add(after).saturating_sub(whole))
                })
            };
            let Some(split_ns) = split else {
                unknown = true;
                return true;
            };
            let charge = split_ns.saturating_add(copy_ns);
            if accounting
                .extra_spent_ns
                .saturating_add(accounting.reserved_ns)
                .saturating_add(charge)
                > available
            {
                budget = true;
                return true;
            }
            let rank = RetentionRank {
                use_epoch: accounting.demand_epoch,
                role,
                consumed_tokens: endpoint as u64,
            };
            let rows = 1 + future_cuts - anchor_guard_active;
            let subpage_endpoint_without_eviction = role == RetentionRole::Endpoint
                && left > 0
                && endpoint.saturating_sub(left) < self.capabilities.page_tokens;
            let protected_budget =
                (role == RetentionRole::Endpoint).then_some(endpoint.saturating_sub(left) as u64);
            if quote_storage {
                let fits = if subpage_endpoint_without_eviction {
                    self.can_quote_free_snapshots_preserving(1, rows, 0, rank, protected_budget)
                } else {
                    self.can_quote_snapshots_preserving_with_budget(
                        1,
                        rows,
                        0,
                        rank,
                        protected_budget,
                    )
                };
                if !fits {
                    return true;
                }
            }
            accounting.reserved_ns = accounting.reserved_ns.saturating_add(charge);
            accounting.cuts.push(Cut {
                endpoint,
                role,
                split_ns,
                copy_ns,
            });
            future_cuts += 1;
            min_cut = Some(min_cut.map_or(endpoint, |c| c.min(endpoint)));
            max_cut = Some(max_cut.map_or(endpoint, |c| c.max(endpoint)));
            if role == RetentionRole::Message
                && let Some(before) = computed_before
            {
                between = Some(((left, endpoint), Some(before)));
            }
            true
        };

        if let Some(stride) = vmm_stride {
            if request.prefix_tokens > 0 {
                // Under VMM pressure on follow-up turns, skip secondary interior `Message`
                // cuts, but still permit the prompt `Endpoint` when it advances by at least
                // `stride` beyond the retained anchor (or restored prefix).
                let baseline = accepted_anchor.unwrap_or(request.prefix_tokens);
                if let Some((endpoint, role)) = endpoint_candidate
                    && (endpoint as u64).saturating_sub(baseline) >= stride
                {
                    let _ = consider_candidate(endpoint, role);
                }
            } else {
                // Under VMM pressure on cold prompts (`prefix_tokens == 0`), pick the earliest
                // eligible interior `Message` boundary strictly after `start` that satisfies
                // `>= stride` (using binary search over strictly increasing `message_boundaries`)
                // and a trailing `Endpoint` when it advances by at least `stride` beyond the
                // retained anchor.
                let lo = request
                    .message_boundaries
                    .partition_point(|&b| b <= start || (b as u64) < stride);
                let hi = request
                    .message_boundaries
                    .partition_point(|&b| b < raw_anchor);
                let earliest_vmm_msg = if lo < hi {
                    request.message_boundaries[lo..hi]
                        .iter()
                        .copied()
                        .find(|&b| request.checkpoint_endpoint_eligible(b))
                } else {
                    None
                };
                let mut keep_going = true;
                if let Some(msg_end) = earliest_vmm_msg {
                    keep_going = consider_candidate(msg_end, RetentionRole::Message);
                }
                if keep_going
                    && let Some((endpoint, role)) = endpoint_candidate
                    && (endpoint as u64).saturating_sub(accepted_anchor.unwrap_or(0)) >= stride
                {
                    let _ = consider_candidate(endpoint, role);
                }
            }
        } else {
            let lo = request.message_boundaries.partition_point(|&b| b <= start);
            let hi = request
                .message_boundaries
                .partition_point(|&b| b < raw_anchor);
            let mut keep_going = true;
            if lo < hi {
                for &end in request.message_boundaries[lo..hi].iter().rev() {
                    if !request.checkpoint_endpoint_eligible(end) {
                        continue;
                    }
                    if !consider_candidate(end, RetentionRole::Message) {
                        keep_going = false;
                        break;
                    }
                }
            }
            if keep_going && let Some((endpoint, role)) = endpoint_candidate {
                let _ = consider_candidate(endpoint, role);
            }
        }
        accounting.cuts.sort_unstable_by_key(|cut| cut.endpoint);
        (accounting, unknown, budget)
    }

    fn next_checkpoint_cut_with_unknown(
        &self,
        request: &LiveRequest,
        quote_storage: bool,
    ) -> (Option<usize>, bool) {
        let start = Self::prefill_cursor(request);
        if let Some(cache) = self.checkpoint_selections.borrow().as_ref()
            && let Some((accounting, unknown, _)) =
                cache.selections.get(request.handle, quote_storage)
        {
            return (
                accounting
                    .cuts
                    .iter()
                    .find(|cut| cut.endpoint > start)
                    .map(|cut| cut.endpoint),
                *unknown,
            );
        }
        if Self::has_reusable_cuts(request, start) {
            return (
                request
                    .checkpoints
                    .cuts
                    .iter()
                    .find(|cut| cut.endpoint > start)
                    .map(|cut| cut.endpoint),
                false,
            );
        }
        if self.limits.snapshots == 0 {
            return (None, false);
        }
        let selection = self.checkpoint_selection_uncached(request, quote_storage);
        let cut = selection
            .0
            .cuts
            .iter()
            .find(|cut| cut.endpoint > start)
            .map(|cut| cut.endpoint);
        let unknown = selection.1;
        if let Some(cache) = self.checkpoint_selections.borrow_mut().as_mut() {
            cache
                .selections
                .insert(request.handle, quote_storage, selection);
        }
        (cut, unknown)
    }

    pub(super) fn estimated_checkpoint_cut(&self, request: &LiveRequest) -> Option<usize> {
        self.next_checkpoint_cut_with_unknown(request, false).0
    }

    #[cfg(feature = "server")]
    pub(super) fn estimated_checkpoint_cut_with_unknown(
        &self,
        request: &LiveRequest,
    ) -> (Option<usize>, bool) {
        self.next_checkpoint_cut_with_unknown(request, false)
    }

    pub(super) fn checkpoint_cut(&self, request: &LiveRequest) -> Option<usize> {
        self.next_checkpoint_cut_with_unknown(request, true).0
    }

    pub(super) fn plan_checkpoints(&self, step: &ScheduledStep) -> Vec<CapturePlan> {
        let mut plans = Vec::new();
        let non_terminal = self.is_non_terminal_prefill_step(
            step.kind,
            step.batch_capacity,
            step.token_capacity,
            step.packed_token_capacity,
        );
        let multi_prefill = step
            .lanes
            .iter()
            .enumerate()
            .filter(|(row, _)| step.lane_kind(*row).is_prefill())
            .count()
            > 1;
        let mut pool: Option<cache_memory::SnapshotQuotePool<'_>> = None;
        for (row, lane) in step.lanes.iter().enumerate() {
            let request = self.request(lane.request).unwrap();
            let kind = step.lane_kind(row);
            if !kind.is_prefill() {
                continue;
            }
            let (accounting, unknown, budget) = self.checkpoint_selection(request);
            let anchor = accounting
                .cuts
                .iter()
                .find(|cut| cut.role == RetentionRole::Anchor)
                .map_or_else(|| request.checkpoint_anchor(), |cut| cut.endpoint);
            let end = lane.start_position as usize + lane.tokens;
            let deferred_after =
                (request.deferred_prefill || non_terminal) && kind != GraphKind::TerminalPrefill;
            let cut = accounting
                .cuts
                .iter()
                .find(|cut| cut.endpoint == end && !deferred_after)
                .copied();
            let reserve_guard = cut.is_some_and(|cut| cut.endpoint < anchor)
                && request.anchor_guard.is_none()
                && anchor > request.consumed_tokens as usize;
            let rank = RetentionRank {
                use_epoch: accounting.demand_epoch,
                role: cut.map_or(RetentionRole::Endpoint, |cut| cut.role),
                consumed_tokens: end as u64,
            };
            let rows = usize::from(cut.is_some()) + usize::from(reserve_guard);
            let planned_rows = accounting
                .cuts
                .len()
                .saturating_sub(usize::from(request.anchor_guard.is_some()))
                .max(rows);
            let subpage_endpoint_without_eviction = cut.is_some_and(|cut| {
                cut.role == RetentionRole::Endpoint
                    && request.prefix_tokens > 0
                    && (cut.endpoint as u64).saturating_sub(request.prefix_tokens)
                        < self.capabilities.page_tokens as u64
            });
            let protected_budget = cut
                .filter(|cut| cut.role == RetentionRole::Endpoint)
                .map(|cut| (cut.endpoint as u64).saturating_sub(request.prefix_tokens));
            let wait_snapshots = pool.as_ref().map_or(1, |pool| {
                self.free_snapshots
                    .len()
                    .saturating_sub(pool.free_snapshot_count())
                    + 1
            });
            let needs_quote = !(cut.is_some_and(|cut| cut.role == RetentionRole::Anchor)
                && request.anchor_guard.is_some())
                && rows > 0;
            let quote = if needs_quote {
                if subpage_endpoint_without_eviction {
                    if multi_prefill {
                        let pool = pool.get_or_insert_with(|| self.snapshot_quote_pool());
                        pool.quote_free_snapshots_preserving(
                            rows,
                            planned_rows,
                            0,
                            rank,
                            protected_budget,
                        )
                    } else {
                        self.quote_free_snapshots_preserving(
                            rows,
                            planned_rows,
                            0,
                            rank,
                            protected_budget,
                        )
                    }
                } else if multi_prefill {
                    let pool = pool.get_or_insert_with(|| self.snapshot_quote_pool());
                    pool.quote_snapshots_preserving_with_budget(
                        rows,
                        planned_rows,
                        0,
                        rank,
                        protected_budget,
                    )
                } else {
                    self.quote_snapshots_preserving_with_budget(
                        rows,
                        planned_rows,
                        0,
                        rank,
                        protected_budget,
                    )
                }
            } else {
                None
            };
            if needs_quote
                && let Some(pool) = pool.as_mut()
            {
                // Mirror the exact reservation `commit_checkpoint_plans` performs for this
                // lane so subsequent lanes in a packed prefill step quote disjoint snapshots.
                let committed_quote = if cut.is_some_and(|cut| cut.role == RetentionRole::Anchor) {
                    if rows == 1 && planned_rows == 1 {
                        quote.clone()
                    } else {
                        pool.quote_snapshots(1, 0, rank)
                    }
                } else if quote.is_some() {
                    quote.clone()
                } else if reserve_guard && request.anchor_guard.is_none() {
                    let guard_rank = RetentionRank {
                        use_epoch: accounting.demand_epoch,
                        role: RetentionRole::Anchor,
                        consumed_tokens: anchor as u64,
                    };
                    pool.quote_snapshots(1, 0, guard_rank)
                } else {
                    None
                };
                if let Some(committed) = committed_quote {
                    pool.apply_quote(&committed);
                }
            }
            plans.push(CapturePlan {
                handle: lane.request,
                accounting,
                anchor,
                cut,
                quote,
                reserve_guard,
                wait_snapshots,
                unknown,
                budget,
            });
        }
        plans
    }

    /// Re-quotes rank-0-authoritative checkpoint directives against this rank's local snapshot
    /// pool so peer ranks never reuse another rank's eviction `CheckpointId`s.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(super) fn requote_locked_captures(
        &self,
        step: &ScheduledStep,
        locked: &[LockedCapture],
    ) -> Result<Vec<CapturePlan>> {
        let mut plans = Vec::with_capacity(locked.len());
        let multi_prefill = step
            .lanes
            .iter()
            .enumerate()
            .filter(|(row, _)| step.lane_kind(*row).is_prefill())
            .count()
            > 1;
        let mut pool: Option<cache_memory::SnapshotQuotePool<'_>> = None;
        let lane_by_slot: Option<FastKeyMap<u32, usize>> =
            (locked.len() > 4 && step.lanes.len() > 8).then(|| {
                let mut map =
                    FastKeyMap::with_capacity_and_hasher(step.lanes.len(), FastKeyBuildHasher);
                for (idx, lane) in step.lanes.iter().enumerate() {
                    map.entry(lane.request.slot).or_insert(idx);
                }
                map
            });
        for entry in locked {
            let lane = if let Some(map) = lane_by_slot.as_ref() {
                map.get(&entry.slot).map(|&idx| &step.lanes[idx])
            } else {
                step.lanes.iter().find(|lane| lane.request.slot == entry.slot)
            }
            .ok_or("locked checkpoint capture references unscheduled slot")?;
            let request = self.request(lane.request)?;
            let mut accounting = entry.accounting.clone();
            accounting.demand_epoch = request.checkpoints.demand_epoch;
            let cut = entry.cut;
            let anchor = entry.anchor;
            let reserve_guard = entry.reserve_guard && request.anchor_guard.is_none();
            let end = lane.start_position as usize + lane.tokens;
            let rank = RetentionRank {
                use_epoch: accounting.demand_epoch,
                role: cut.map_or(RetentionRole::Endpoint, |c| c.role),
                consumed_tokens: end as u64,
            };
            let rows = usize::from(cut.is_some()) + usize::from(reserve_guard);
            let planned_rows = entry
                .accounting
                .cuts
                .len()
                .saturating_sub(usize::from(request.anchor_guard.is_some()))
                .max(rows);
            let subpage_endpoint_without_eviction = cut.is_some_and(|c| {
                c.role == RetentionRole::Endpoint
                    && request.prefix_tokens > 0
                    && (c.endpoint as u64).saturating_sub(request.prefix_tokens)
                        < self.capabilities.page_tokens as u64
            });
            let protected_budget = cut
                .filter(|c| c.role == RetentionRole::Endpoint)
                .map(|c| (c.endpoint as u64).saturating_sub(request.prefix_tokens));
            let wait_snapshots = pool.as_ref().map_or(1, |pool| {
                self.free_snapshots
                    .len()
                    .saturating_sub(pool.free_snapshot_count())
                    + 1
            });
            let needs_quote = !(cut.is_some_and(|c| c.role == RetentionRole::Anchor)
                && request.anchor_guard.is_some())
                && rows > 0;
            let quote = if needs_quote {
                if subpage_endpoint_without_eviction {
                    if multi_prefill {
                        let pool = pool.get_or_insert_with(|| self.snapshot_quote_pool());
                        pool.quote_free_snapshots_preserving(
                            rows,
                            planned_rows,
                            0,
                            rank,
                            protected_budget,
                        )
                    } else {
                        self.quote_free_snapshots_preserving(
                            rows,
                            planned_rows,
                            0,
                            rank,
                            protected_budget,
                        )
                    }
                } else if multi_prefill {
                    let pool = pool.get_or_insert_with(|| self.snapshot_quote_pool());
                    pool.quote_snapshots_preserving_with_budget(
                        rows,
                        planned_rows,
                        0,
                        rank,
                        protected_budget,
                    )
                } else {
                    self.quote_snapshots_preserving_with_budget(
                        rows,
                        planned_rows,
                        0,
                        rank,
                        protected_budget,
                    )
                }
            } else {
                None
            };
            if needs_quote
                && let Some(pool) = pool.as_mut()
            {
                let committed_quote = if cut.is_some_and(|c| c.role == RetentionRole::Anchor) {
                    if rows == 1 && planned_rows == 1 {
                        quote.clone()
                    } else {
                        pool.quote_snapshots(1, 0, rank)
                    }
                } else if quote.is_some() {
                    quote.clone()
                } else if reserve_guard && request.anchor_guard.is_none() {
                    let guard_rank = RetentionRank {
                        use_epoch: accounting.demand_epoch,
                        role: RetentionRole::Anchor,
                        consumed_tokens: anchor as u64,
                    };
                    pool.quote_snapshots(1, 0, guard_rank)
                } else {
                    None
                };
                if let Some(committed) = committed_quote {
                    pool.apply_quote(&committed);
                }
            }
            plans.push(CapturePlan {
                handle: lane.request,
                accounting,
                anchor,
                cut,
                quote,
                reserve_guard,
                wait_snapshots,
                unknown: entry.unknown,
                budget: entry.budget,
            });
        }
        Ok(plans)
    }

    pub(super) fn checkpoint_anchor_waiting(&self, plans: &[CapturePlan]) -> bool {
        !self.submissions.is_empty()
            && plans.iter().any(|plan| {
                plan.cut
                    .is_some_and(|cut| cut.role == RetentionRole::Anchor)
                    && self
                        .request(plan.handle)
                        .is_ok_and(|request| request.anchor_guard.is_none())
                    && plan.quote.is_none()
                    && self.pending_resources(self.decode_growth_pages(), plan.wait_snapshots)
            })
    }

    pub(super) fn promote_request_anchor(&mut self, handle: RequestHandle) -> Result<()> {
        let request = self.request(handle)?;
        let Some(anchor) = self.request_anchor_endpoint(request) else {
            return Ok(());
        };
        let raw_anchor = request.checkpoint_anchor();
        if anchor != raw_anchor && request.consumed_tokens < raw_anchor as u64 {
            return Ok(());
        }
        let prompt_tokens = request.prompt_tokens;
        let latch = (self.budget_interior_anchor(request)
            && raw_anchor < prompt_tokens
            && request.prefix_tokens != raw_anchor as u64
            && request.consumed_tokens >= prompt_tokens as u64)
            .then_some((raw_anchor, prompt_tokens, anchor));
        let epoch = request.checkpoints.demand_epoch;
        let key = request.history.key_at(anchor as u64);
        if let Some(target) = latch
            && request.checkpoints.budgeted_anchor != Some(target)
        {
            self.request_mut(handle)?.checkpoints.budgeted_anchor = Some(target);
        }
        if let Some(id) = key.and_then(|key| self.cache.ready_by_prefix(&key)) {
            let promoted = self.cache.checkpoint(id)?.retention_rank().role < RetentionRole::Anchor;
            self.cache.promote(id, RetentionRole::Anchor, epoch)?;
            if promoted {
                self.reoffer_publication(id);
            }
        }
        Ok(())
    }

    pub(super) fn commit_checkpoint_plans(
        &mut self,
        plans: &[CapturePlan],
        fence: Fence,
    ) -> Result<()> {
        let mut commit_index: Option<cache_memory::ReadonlySnapshotIndex> = None;
        for plan in plans {
            let handle = plan.handle;
            let mut accounting = plan.accounting.clone();
            self.stats.checkpoint_skip_unknown_cost += u64::from(plan.unknown);
            self.stats.checkpoint_skip_work_budget += u64::from(plan.budget);
            let Some(cut) = plan.cut else {
                self.request_mut(handle)?.checkpoints = accounting;
                continue;
            };
            {
                accounting
                    .cuts
                    .retain(|candidate| candidate.endpoint != cut.endpoint);
                accounting.reserved_ns = accounting.reserved_ns.saturating_sub(cut.split_ns);
                accounting.extra_spent_ns = accounting.extra_spent_ns.saturating_add(cut.split_ns);
                self.stats.checkpoint_extra_work_ns = self
                    .stats
                    .checkpoint_extra_work_ns
                    .saturating_add(cut.split_ns);
            }
            let mut destination = if cut.role == RetentionRole::Anchor {
                self.request_mut(handle)?.anchor_guard.take()
            } else {
                None
            };
            if destination.is_none() {
                let mut quote = plan.quote.clone();
                if cut.role == RetentionRole::Anchor {
                    let rank = RetentionRank {
                        use_epoch: accounting.demand_epoch,
                        role: cut.role,
                        consumed_tokens: cut.endpoint as u64,
                    };
                    quote = self.quote_snapshots_with_index(&mut commit_index, 1, 1, 0, rank, None);
                }
                if let Some(quote) = quote {
                    if let Some(mut rows) =
                        self.apply_snapshot_quote_with_index(&mut commit_index, &quote)?
                    {
                        if plan.reserve_guard {
                            let guard = rows.remove(0);
                            self.request_mut(handle)?.anchor_guard = Some(guard);
                        }
                        destination = rows.pop();
                    }
                }
            }
            if destination.is_none()
                && plan.reserve_guard
                && self.request(handle)?.anchor_guard.is_none()
            {
                let rank = RetentionRank {
                    use_epoch: accounting.demand_epoch,
                    role: RetentionRole::Anchor,
                    consumed_tokens: plan.anchor as u64,
                };
                if let Some(quote) =
                    self.quote_snapshots_with_index(&mut commit_index, 1, 1, 0, rank, None)
                {
                    if let Some(rows) =
                        self.apply_snapshot_quote_with_index(&mut commit_index, &quote)?
                    {
                        self.request_mut(handle)?.anchor_guard = rows.first().copied();
                    }
                }
            }
            if let Some(snapshot) = destination {
                let capture = ArmedCapture {
                    snapshot,
                    endpoint: cut.endpoint as u64,
                    role: cut.role,
                    copy_ns: cut.copy_ns,
                    fence,
                };
                self.request_mut(handle)?.checkpoint_capture = Some(capture);
            } else {
                accounting.reserved_ns = accounting.reserved_ns.saturating_sub(cut.copy_ns);
                self.stats.checkpoint_skip_storage += 1;
            }
            self.request_mut(handle)?.checkpoints = accounting;
        }
        Ok(())
    }

    pub(super) fn checkpoint_copy_allowed(
        &self,
        handle: RequestHandle,
        capture: ArmedCapture,
    ) -> Result<bool> {
        if capture.role == RetentionRole::Anchor {
            return Ok(true);
        }
        if self.costs.measured_duration(GraphKind::Snapshot, 1).is_none() {
            return Ok(false);
        }
        let accounting = &self.request(handle)?.checkpoints;
        let Some(prefill) = accounting.initial_prefill_ns else {
            return Ok(false);
        };
        Ok(accounting
            .extra_spent_ns
            .saturating_add(accounting.reserved_ns)
            <= allowance(prefill, self.policy.checkpoint_extra_work_fraction))
    }

    pub(super) fn credit_checkpoint_decode(
        &mut self,
        step: &ScheduledStep,
        useful: &[u64],
        generated: &[GeneratedToken],
        timing: crate::execution::ExecutionTiming,
    ) {
        let total: u128 = useful.iter().map(|&tokens| u128::from(tokens)).sum();
        if total == 0 {
            return;
        }
        let Some(gpu_ns) = timing
            .gpu_ns
            .into_iter()
            .flatten()
            .max()
            .filter(|&nanos| nanos > 0)
        else {
            return;
        };
        let work =
            gpu_ns.saturating_sub(timing.readiness.map_or(0, |readiness| readiness.wait_ns()));
        if generated.len() <= 8 || step.lanes.len() <= 4 {
            for (row, lane) in step.lanes.iter().enumerate() {
                if step.lane_kind(row).is_prefill() || useful[lane.request.slot as usize] == 0 {
                    continue;
                }
                let output = generated
                    .iter()
                    .filter(|event| event.request == lane.request)
                    .count();
                let credit = ((u128::from(work) * output as u128) / total) as u64;
                if let Ok(request) = self.request_mut(lane.request) {
                    request.checkpoints.productive_decode_ns = request
                        .checkpoints
                        .productive_decode_ns
                        .saturating_add(credit);
                }
            }
            return;
        }
        let max_slot = step
            .lanes
            .iter()
            .map(|lane| lane.request.slot as usize)
            .max()
            .unwrap_or(0);
        let used_dense = max_slot < SLOT_TABLE_CAP
            && DECODE_CREDIT_SCRATCH
                .try_with(|cell| {
                    let Ok(mut scratch) = cell.try_borrow_mut() else {
                        return false;
                    };
                    let (counts, dirty) = &mut *scratch;
                    let needed = max_slot + 1;
                    if counts.len() < needed {
                        counts.resize(needed, None);
                    }
                    dirty.clear();
                    let mut duplicate_slot = false;
                    for (row, lane) in step.lanes.iter().enumerate() {
                        if step.lane_kind(row).is_prefill()
                            || useful[lane.request.slot as usize] == 0
                        {
                            continue;
                        }
                        let s = lane.request.slot as usize;
                        if counts[s].is_some() {
                            duplicate_slot = true;
                            break;
                        }
                        counts[s] = Some((lane.request.generation, 0));
                        dirty.push(lane.request.slot);
                    }
                    if duplicate_slot {
                        for slot in dirty.drain(..) {
                            counts[slot as usize] = None;
                        }
                        return false;
                    }
                    for event in generated {
                        let s = event.request.slot as usize;
                        if let Some(Some((generation, cnt))) = counts.get_mut(s)
                            && *generation == event.request.generation
                        {
                            *cnt += 1;
                        }
                    }
                    for (row, lane) in step.lanes.iter().enumerate() {
                        if step.lane_kind(row).is_prefill()
                            || useful[lane.request.slot as usize] == 0
                        {
                            continue;
                        }
                        let output = counts[lane.request.slot as usize].map_or(0, |(_, c)| c);
                        let credit = ((u128::from(work) * output as u128) / total) as u64;
                        if let Ok(request) = self.request_mut(lane.request) {
                            request.checkpoints.productive_decode_ns = request
                                .checkpoints
                                .productive_decode_ns
                                .saturating_add(credit);
                        }
                    }
                    for slot in dirty.drain(..) {
                        counts[slot as usize] = None;
                    }
                    true
                })
                .unwrap_or(false);
        if !used_dense {
            let mut by_handle: FastKeyMap<RequestHandle, usize> =
                FastKeyMap::with_capacity_and_hasher(step.lanes.len(), FastKeyBuildHasher);
            for event in generated {
                *by_handle.entry(event.request).or_insert(0) += 1;
            }
            for (row, lane) in step.lanes.iter().enumerate() {
                if step.lane_kind(row).is_prefill() || useful[lane.request.slot as usize] == 0 {
                    continue;
                }
                let output = by_handle.get(&lane.request).copied().unwrap_or(0);
                let credit = ((u128::from(work) * output as u128) / total) as u64;
                if let Ok(request) = self.request_mut(lane.request) {
                    request.checkpoints.productive_decode_ns = request
                        .checkpoints
                        .productive_decode_ns
                        .saturating_add(credit);
                }
            }
        }
    }

    fn snapshot_discovery_in_flight(&self) -> bool {
        self.snapshot_discovery.is_some_and(|handle| {
            self.request(handle)
                .is_ok_and(|request| request.phase != RequestPhase::Finishing)
        })
    }

    pub(super) fn allocate_terminal_capture(
        &mut self,
        handle: RequestHandle,
    ) -> Result<Option<SnapshotId>> {
        let request = self.request(handle)?;
        if self.limits.snapshots == 0 {
            return Ok(None);
        }
        if request.deferred_prefill
            || (request.preserve_message_anchor
                && request.consumed_tokens > request.prompt_tokens as u64)
        {
            return Ok(None);
        }
        let (mut accounting, _, _) = self.checkpoint_selection(request);
        accounting.cuts.clear();
        accounting.reserved_ns = 0;
        let measured = self.costs.measured_duration(GraphKind::Snapshot, 1);
        let discovering = measured.is_none()
            && self.policy.checkpoint_extra_work_fraction > 0.0
            && !self.snapshot_discovery_in_flight();
        let cost = measured.or_else(|| discovering.then_some(0));
        let (Some(cost), Some(prefill)) = (cost, accounting.initial_prefill_ns) else {
            self.stats.checkpoint_skip_unknown_cost += 1;
            return Ok(None);
        };
        if accounting.extra_spent_ns.saturating_add(cost)
            > allowance(
                prefill.saturating_add(accounting.productive_decode_ns),
                self.policy.checkpoint_extra_work_fraction,
            )
        {
            self.stats.checkpoint_skip_work_budget += 1;
            return Ok(None);
        }
        let rank = RetentionRank {
            use_epoch: accounting.demand_epoch,
            role: RetentionRole::Endpoint,
            consumed_tokens: request.consumed_tokens,
        };
        let gain_tokens = request.consumed_tokens.saturating_sub(request.prefix_tokens);
        if let Some(stride) = self.vmm_snapshot_stride_tokens()
            && request.prefix_tokens > 0
            && gain_tokens < stride
        {
            return Ok(None);
        }
        let mut quote_index = None;
        let quote = self.quote_snapshots_with_index(
            &mut quote_index,
            1,
            1,
            0,
            rank,
            Some(gain_tokens),
        );
        let rows = match quote {
            Some(quote) => self.apply_snapshot_quote_with_index(&mut quote_index, &quote)?,
            None => None,
        };
        let snapshot = rows.and_then(|rows| rows.first().copied());
        if snapshot.is_some() {
            if discovering {
                self.snapshot_discovery = Some(handle);
            }
            accounting.reserved_ns = cost;
            let request = self.request_mut(handle)?;
            request.checkpoint_copy_ns = cost;
            request.checkpoints = accounting;
        } else {
            self.stats.checkpoint_skip_storage += 1;
        }
        Ok(snapshot)
    }

    pub(super) fn commit_checkpoint_copies(&mut self, step: &ScheduledStep) -> Result<()> {
        for (row, lane) in step.lanes.iter().enumerate() {
            if step.lane_kind(row) != GraphKind::Snapshot {
                continue;
            }
            let request = self.request_mut(lane.request)?;
            let cost = std::mem::take(&mut request.checkpoint_copy_ns);
            request.checkpoints.reserved_ns = request.checkpoints.reserved_ns.saturating_sub(cost);
            request.checkpoints.extra_spent_ns =
                request.checkpoints.extra_spent_ns.saturating_add(cost);
            self.stats.checkpoint_extra_work_ns =
                self.stats.checkpoint_extra_work_ns.saturating_add(cost);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        /// Uncached checkpoint selections on this thread.
        pub(super) static SELECTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        /// Runs of whole cheapest chunks the interval walk summed at once.
        pub(super) static STRIDE_RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    fn measure(scheduler: &mut RequestScheduler, kind: GraphKind, tokens: usize, nanos: u64) {
        scheduler.costs.set_measured(
            &ScheduledStep {
                draft_tokens: 0,
                kind,
                batch_capacity: 1,
                token_capacity: tokens,
                packed_token_capacity: 0,
                mixed: None,
                lanes: Vec::new(),
                requires_feedback: true,
            },
            nanos,
        );
    }

    fn observe_prefill(
        scheduler: &mut RequestScheduler,
        cap: usize,
        work: usize,
        pos: u64,
        ns: u64,
    ) {
        let mut gpu_ns = [None; 16];
        gpu_ns[0] = Some(ns);
        scheduler.observe_execution(
            &ScheduledStep {
                draft_tokens: 0,
                kind: GraphKind::Prefill,
                batch_capacity: 1,
                token_capacity: cap,
                packed_token_capacity: 0,
                mixed: None,
                lanes: vec![ScheduledLane {
                    request: RequestHandle {
                        slot: 0,
                        generation: 1,
                    },
                    start_position: pos,
                    tokens: work,
                }],
                requires_feedback: true,
            },
            crate::execution::ExecutionTiming {
                gpu_ns,
                wall_ns: ns,
                queued: false,
                readiness: None,
            },
        );
    }

    fn scheduler_with_prefill_variant(kind: GraphKind, caps: &[usize]) -> RequestScheduler {
        let mut scheduler = super::super::tests::scheduler(2, 256, 8);
        let mut graphs = super::super::tests::duration_graphs(2);
        for &tokens in caps {
            graphs.push(crate::execution::GraphDescriptor {
                tuned_bindings: vec![],
                confidence_width: 0,
                draft_tokens: 0,
                packed_token_capacity: 0,
                name: format!("{kind:?}-{tokens}"),
                kind,
                sampling_mode: crate::execution::SamplingMode::General,
                handle: 1,
                batch_capacity: 1,
                token_capacity: tokens,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
            });
        }
        scheduler.measured_graph_durations(&graphs).unwrap();
        scheduler.prefill_graphs(caps).unwrap();
        match kind {
            GraphKind::TerminalPrefill => scheduler.terminal_prefill_graphs(caps).unwrap(),
            GraphKind::ScoredPrefill => scheduler.scored_prefill_graphs(caps).unwrap(),
            other => panic!("unsupported prefill variant {other:?}"),
        }
        scheduler
    }

    fn linear_costs(scheduler: &mut RequestScheduler) {
        for capacity in scheduler.prefill_catalog.clone() {
            measure(
                scheduler,
                GraphKind::Prefill,
                capacity,
                capacity as u64 * 1000,
            );
        }
        measure(scheduler, GraphKind::Snapshot, 1, 1);
    }

    /// Reference walk that looks each step's cost up directly instead of from the
    /// once-per-selection catalog, used to check that both price a request identically.
    fn reference_interval_prefill_ns(
        scheduler: &RequestScheduler,
        request: &LiveRequest,
        mut start: usize,
        end: usize,
    ) -> Option<u64> {
        let catalog = if request.prompt_logprobs {
            &scheduler.scored_prefill_catalog
        } else {
            &scheduler.prefill_catalog
        };
        let mut total = 0u64;
        while start < end {
            let limit = request
                .checkpoints
                .window_ends
                .iter()
                .copied()
                .filter(|&limit| start < limit)
                .min()
                .unwrap_or(end)
                .min(end);
            let pricing_capacity = catalog
                .iter()
                .copied()
                .find(|&capacity| capacity >= limit - start)
                .or_else(|| catalog.last().copied());
            let mut best: Option<(usize, u64)> = None;
            let mut max_work = 0usize;
            for &capacity in catalog {
                let mut through = start.saturating_add(capacity).min(limit);
                if let Some(span) = request
                    .prefill_spans
                    .iter()
                    .find(|span| span.start < through && through < span.end)
                {
                    through = span.start;
                }
                let work = through.saturating_sub(start);
                if work == 0 {
                    continue;
                }
                let adds_work = work > max_work;
                max_work = max_work.max(work);
                let Some(nanos) = scheduler
                    .costs
                    .duration(request.prefill_kind(), 1, capacity)
                    .filter(|&nanos| nanos != 0)
                else {
                    if !adds_work || Some(capacity) != pricing_capacity {
                        continue;
                    }
                    return None;
                };
                if best.is_none_or(|(old_work, old_ns)| {
                    u128::from(nanos) * (old_work as u128) < u128::from(old_ns) * work as u128
                        || (u128::from(nanos) * old_work as u128
                            == u128::from(old_ns) * work as u128
                            && work > old_work)
                }) {
                    best = Some((work, nanos));
                }
            }
            let (work, nanos) = best?;
            start += work;
            total = total.checked_add(nanos)?;
        }
        Some(total)
    }

    /// Scored prefill and one mixed shape, which the shared duration fixture lacks.
    fn extra_graphs() -> Vec<crate::execution::GraphDescriptor> {
        let graph = |kind, batch, tokens, prefill| crate::execution::GraphDescriptor {
            tuned_bindings: vec![],
            confidence_width: 0,
            draft_tokens: 0,
            packed_token_capacity: 0,
            name: format!("{kind:?}-{batch}-{tokens}-{prefill}"),
            kind,
            sampling_mode: crate::execution::SamplingMode::General,
            handle: 1,
            batch_capacity: batch,
            token_capacity: tokens,
            prefill_capacity: prefill,
            estimated_duration_ns: 5_000,
            input_bindings: vec![],
        };
        let mut graphs: Vec<_> = [128, 256, 512]
            .into_iter()
            .map(|tokens| graph(GraphKind::ScoredPrefill, 1, tokens, 0))
            .collect();
        graphs.push(graph(GraphKind::Mixed, 2, 1, 512));
        graphs
    }

    fn walk_scheduler(scored: bool) -> RequestScheduler {
        let template = super::super::tests::scheduler(2, 128, 16);
        let mut scheduler = RequestScheduler::new(
            [9; 32],
            SchedulerLimits {
                max_sequence_tokens: 16_384,
                pages: 1024,
                ..template.limits
            },
            template.capabilities.clone(),
        )
        .unwrap();
        let mut graphs = super::super::tests::duration_graphs(2);
        graphs.extend(extra_graphs());
        scheduler.measured_graph_durations(&graphs).unwrap();
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        if scored {
            scheduler.scored_prefill_graphs(&[128, 256, 512]).unwrap();
        }
        scheduler
    }

    #[test]
    fn resolved_catalog_costs_walk_every_interval_as_the_lookups_did() {
        let profiles: [(&str, &[(usize, u64)]); 7] = [
            ("smallest cheapest", &[(128, 90_000), (256, 250_000), (512, 410_000)]),
            ("middle cheapest", &[(128, 120_000), (256, 200_000), (512, 450_000)]),
            ("ties take the largest", &[(128, 128_000), (256, 256_000), (512, 512_000)]),
            ("largest cheapest", &[(128, 200_000), (256, 300_000), (512, 400_000)]),
            ("one capacity unknown", &[(128, 90_000), (256, 0), (512, 410_000)]),
            ("largest capacity unknown", &[(128, 90_000), (256, 200_000), (512, 0)]),
            ("sums overflow", &[(128, u64::MAX / 16), (256, u64::MAX / 8), (512, u64::MAX / 4)]),
        ];
        // A span longer than the 128 and 256 strides, two adjacent spans, and a window
        // ending at a span end. A span may be at most one chunk long.
        let spans = [1000..1500, 2500..2600, 2600..2700, 4000..4100];
        let windows = vec![1500, 3333, 5120];
        let prompt = 6000;
        let landmarks = [
            0, 999, 1000, 1001, 1500, 2500, 2600, 2700, 3333, 4000, 4100, 5120, prompt,
        ];
        let mut intervals: Vec<(usize, usize)> = (0..prompt)
            .step_by(97)
            .flat_map(|start| (start..=prompt).step_by(113).map(move |end| (start, end)))
            .collect();
        for &mark in &landmarks {
            for &other in &landmarks {
                intervals.push((mark.min(other), mark.max(other)));
            }
            for offset in [1, 63, 128, 511, 512, 513, 1500] {
                intervals.push((mark.saturating_sub(offset), mark));
                intervals.push((mark, (mark + offset).min(prompt)));
            }
        }
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..2000 {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let a = (seed >> 33) as usize % (prompt + 1);
            let b = (seed >> 11) as usize % (prompt + 1);
            intervals.push((a.min(b), a.max(b)));
        }
        for scored in [false, true] {
            let kind = if scored {
                GraphKind::ScoredPrefill
            } else {
                GraphKind::Prefill
            };
            for (name, costs) in profiles {
                let mut scheduler = walk_scheduler(scored);
                for &(capacity, nanos) in costs {
                    measure(&mut scheduler, kind, capacity, nanos);
                }
                let mut spec = super::super::tests::spec(prompt, 1);
                spec.prompt_logprobs = scored;
                let handle = scheduler.admit(spec).unwrap();
                scheduler.set_prefill_spans(handle, &spans).unwrap();
                scheduler.request_mut(handle).unwrap().checkpoints.window_ends = windows.clone();
                let request = scheduler.request(handle).unwrap();
                assert_eq!(request.prefill_kind(), kind);
                let catalog = scheduler.prefill_catalog_costs(request);
                let interpolated_mid = !scored && name == "one capacity unknown";
                if interpolated_mid {
                    assert_eq!(
                        catalog[1].non_terminal.unwrap().predict(256, 0),
                        196_666,
                        "bracketed ordinary Prefill(256) must interpolate between 128 and 512"
                    );
                }
                STRIDE_RUNS.set(0);
                let mut unknown = 0;
                for &(start, end) in &intervals {
                    let walked =
                        RequestScheduler::interval_prefill_ns(request, &catalog, 0, start, end);
                    let expected = if interpolated_mid {
                        reference_catalog_interval_prefill_ns(request, &catalog, 0, start, end)
                    } else {
                        reference_interval_prefill_ns(&scheduler, request, start, end)
                    };
                    assert_eq!(walked, expected, "{name}, scored {scored}: {start}..{end}");
                    unknown += usize::from(walked.is_none());
                }
                // The shortcut ran wherever every resolved catalog cost is known; unknown
                // or overflowing sums came back as None on both walks.
                let known = catalog.iter().all(|entry| entry.non_terminal.is_some());
                assert_eq!(STRIDE_RUNS.get() > 0, known, "{name}, scored {scored}");
                let expect_unknown = !known || name == "sums overflow";
                if expect_unknown {
                    assert!(unknown > 100, "{name}, scored {scored}: {unknown} unknown");
                }
            }
        }
    }

    #[test]
    fn selections_over_long_agentic_prompts_look_costs_up_once_per_selection() {
        let template = super::super::tests::scheduler(4, 128, 16);
        let mut scheduler = RequestScheduler::new(
            [9; 32],
            SchedulerLimits {
                max_sequence_tokens: 262_144,
                prefill_chunk_size: 8192,
                pages: 16_384,
                ..template.limits
            },
            template.capabilities.clone(),
        )
        .unwrap();
        let mut graphs = super::super::tests::duration_graphs(4);
        graphs.extend(extra_graphs());
        scheduler.measured_graph_durations(&graphs).unwrap();
        scheduler.mixed_graphs(&[(2, 1, 512)]).unwrap();
        linear_costs(&mut scheduler);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.05,
                ..Default::default()
            })
            .unwrap();
        // Four long agentic conversations in prefill, each with a boundary every 150 tokens.
        let mut handles = Vec::new();
        for _ in 0..4 {
            let mut spec = super::super::tests::spec(150_000, 1);
            spec.message_boundaries = (150..150_000).step_by(150).collect();
            handles.push(scheduler.admit(spec).unwrap());
        }
        let catalog = scheduler.prefill_catalog.len();
        super::super::cost::ENTRY_LOOKUPS.set(0);
        let started = std::time::Instant::now();
        for &handle in &handles {
            let request = scheduler.request(handle).unwrap();
            std::hint::black_box(scheduler.checkpoint_cut(request));
        }
        let elapsed = started.elapsed();
        let lookups = super::super::cost::ENTRY_LOOKUPS.get();
        let started = std::time::Instant::now();
        for &handle in &handles {
            let request = scheduler.request(handle).unwrap();
            std::hint::black_box(scheduler.estimated_checkpoint_cut(request));
        }
        println!(
            "LONG_PROMPT_ESTIMATE requests=4 elapsed={:.2} ms",
            started.elapsed().as_secs_f64() * 1e3
        );
        println!(
            "LONG_PROMPT_SELECTION requests=4 boundaries=999 catalog={catalog} \
             lookups={lookups} elapsed={:.1} ms",
            elapsed.as_secs_f64() * 1e3
        );
        // Each selection resolves the catalog once; the snapshot cost adds one more.
        assert!(lookups <= handles.len() * (catalog + 4), "{lookups} cost lookups");
        // Service rates price every prefill capacity and the mixed shape from one selection,
        // with the work each capacity would take unchanged.
        let request = scheduler.request(handles[0]).unwrap();
        let cut = scheduler.estimated_checkpoint_cut(request);
        let capacities = scheduler.prefill_catalog.iter().copied().chain([512]);
        for capacity in capacities {
            assert_eq!(
                scheduler.prefill_work_through(request, capacity, cut),
                scheduler.prefill_work(request, capacity),
                "{capacity}"
            );
        }
        assert!(scheduler.prefill_work(request, 512) > 0);
        SELECTIONS.set(0);
        std::hint::black_box(scheduler.service_rates(request));
        assert_eq!(SELECTIONS.get(), 1);
    }

    #[test]
    fn non_constant_prefill_cost_model_preserves_stride_fast_path_on_long_agentic_prompts() {
        let template = super::super::tests::scheduler(4, 128, 16);
        let mut scheduler = RequestScheduler::new(
            [11; 32],
            SchedulerLimits {
                max_sequence_tokens: 262_144,
                prefill_chunk_size: 8192,
                pages: 16_384,
                ..template.limits
            },
            template.capabilities.clone(),
        )
        .unwrap();
        let mut graphs = super::super::tests::duration_graphs(4);
        graphs.extend(extra_graphs());
        scheduler.measured_graph_durations(&graphs).unwrap();
        // Seed non-constant fill + KV-context predictors via real prefill observations.
        let caps: Vec<usize> = scheduler.prefill_catalog.clone();
        for cap in caps {
            // Non-zero fixed overhead + fill slope + KV-context slope.
            let full_0 = 2_000_000 + cap as u64 * 25_000;
            let quarter_0 = 2_000_000 + (cap / 4).max(1) as u64 * 25_000;
            let full_64k = full_0 + cap as u64 * 8_000;
            observe_prefill(&mut scheduler, cap, cap, 0, full_0);
            observe_prefill(&mut scheduler, cap, (cap / 4).max(1), 0, quarter_0);
            observe_prefill(&mut scheduler, cap, cap, 65_536, full_64k);
            assert!(
                !scheduler
                    .costs
                    .prefill_predictor(GraphKind::Prefill, cap)
                    .unwrap()
                    .is_constant(),
                "expected non-constant predictor for cap={cap}"
            );
        }
        // Also measure Snapshot so checkpoint selection runs the full boundary loop.
        let mut snap_gpu = [None; 16];
        snap_gpu[0] = Some(1_000_000);
        scheduler.observe_execution(
            &ScheduledStep {
                draft_tokens: 0,
                kind: GraphKind::Snapshot,
                batch_capacity: 1,
                token_capacity: 1,
                packed_token_capacity: 0,
                mixed: None,
                lanes: vec![],
                requires_feedback: true,
            },
            crate::execution::ExecutionTiming {
                gpu_ns: snap_gpu,
                wall_ns: 1_000_000,
                queued: false,
                readiness: None,
            },
        );
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.05,
                ..Default::default()
            })
            .unwrap();
        let mut handles = Vec::new();
        for _ in 0..4 {
            let mut spec = super::super::tests::spec(150_000, 1);
            spec.message_boundaries = (150..150_000).step_by(150).collect();
            handles.push(scheduler.admit(spec).unwrap());
        }
        let catalog_len = scheduler.prefill_catalog.len();
        super::super::cost::ENTRY_LOOKUPS.set(0);
        STRIDE_RUNS.set(0);
        for &handle in &handles {
            let request = scheduler.request(handle).unwrap();
            std::hint::black_box(scheduler.checkpoint_cut(request));
        }
        let lookups = super::super::cost::ENTRY_LOOKUPS.get();
        let stride_runs = STRIDE_RUNS.get();
        assert!(lookups <= handles.len() * (catalog_len + 4), "{lookups} cost lookups");
        assert!(
            stride_runs >= handles.len() * 100,
            "expected affine O(1) stride fast path to engage across 999 boundaries, got {stride_runs}"
        );

        // Verify exact chunk-aligned anchor split remains zero-cost under positive context slope.
        let request = scheduler.request(handles[0]).unwrap();
        let catalog = scheduler.prefill_catalog_costs(request);
        let max_cap = *scheduler.prefill_catalog.last().unwrap();
        assert_eq!(
            RequestScheduler::anchor_split_ns(request, &catalog, 0, 0, max_cap * 10, max_cap * 4)
                .map(|(_, split)| split),
            Some(0)
        );
    }

    #[test]
    fn prefill_capacity_matches_submitted_work_without_snapshot_storage() {
        for (prompt_tokens, capacity, refresh) in [
            (200, 256, false),
            (300, 512, false),
            (1024, 512, false),
            (300, 256, true),
        ] {
            let mut scheduler = super::super::tests::scheduler(1, 128, 16);
            scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
            linear_costs(&mut scheduler);
            scheduler
                .configure_policy(PolicyConfig {
                    checkpoint_extra_work_fraction: 0.5,
                    ..Default::default()
                })
                .unwrap();
            let mut spec = super::super::tests::spec(prompt_tokens, 1);
            spec.message_boundaries = vec![100, prompt_tokens];
            let handle = scheduler.admit(spec).unwrap();
            let records = |sequence: i64, consumed: usize| {
                let output = consumed == prompt_tokens;
                let mut records = vec![CompletionRecord::default(); 4];
                records[handle.slot as usize] = CompletionRecord {
                    generation: handle.generation as i64,
                    submission_sequence: sequence,
                    consumed_tokens: consumed as i64,
                    generated_tokens: i64::from(output),
                    token_id: if output { 42 } else { -1 },
                    status: 1,
                    ..Default::default()
                };
                records
            };
            let init = scheduler.plan().unwrap();
            assert_eq!(init.kind, GraphKind::Init);
            scheduler.commit(&init, Fence(1)).unwrap();
            scheduler
                .complete(Fence(1), &records(1, 0), Default::default())
                .unwrap();
            let origin = if refresh {
                scheduler
                    .advance_to(scheduler.policy.estimate_ttl_ns)
                    .unwrap();
                measure(&mut scheduler, GraphKind::Snapshot, 1, 1);
                scheduler.refresh.credit_ns = refresh::CREDIT_CAP_NS;
                let plan = scheduler.plan().unwrap();
                assert_eq!(plan.token_capacity, capacity);
                assert!(matches!(plan.origin, PlanOrigin::RefreshStart(_)));
                plan.origin
            } else {
                PlanOrigin::Ordinary
            };
            let mut held = Vec::new();
            while let Some(snapshot) = scheduler.reserve_snapshot(0) {
                held.push(snapshot);
            }
            assert_eq!(held.len(), 16);
            assert_eq!(scheduler.free_snapshots.len(), 0);
            let request = scheduler.request(handle).unwrap();
            assert_eq!(scheduler.estimated_checkpoint_cut(request), Some(100));
            assert_eq!(scheduler.checkpoint_cut(request), Some(prompt_tokens));
            let plan = scheduler.plan().unwrap();
            assert_eq!(plan.kind, GraphKind::Prefill);
            assert_eq!(
                (plan.token_capacity, plan.lanes[0].tokens),
                (capacity, prompt_tokens.min(capacity))
            );
            assert_eq!(plan.estimated_duration_ns(), capacity as u64 * 1000);
            assert_eq!(plan.selected_cost.retained_ns, capacity as u64 * 1000);
            assert_eq!(plan.origin, origin);
        }
    }

    #[test]
    fn missing_cost_retries_original_uncached_interval_after_progress() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        scheduler
            .graph_durations(&super::super::tests::duration_graphs(1))
            .unwrap();
        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = vec![128, 256, 512, 896];
        let handle = scheduler.admit(spec).unwrap();
        let (cold, unknown, _) = scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert!(unknown);
        assert_eq!(cold.initial_prefill_ns, None);
        assert_eq!(
            cold.cuts.iter().map(|cut| cut.endpoint).collect::<Vec<_>>(),
            [896]
        );
        scheduler.request_mut(handle).unwrap().checkpoints = cold;
        scheduler.request_mut(handle).unwrap().consumed_tokens = 128;
        linear_costs(&mut scheduler);
        let (warm, unknown, _) = scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert!(!unknown);
        assert_eq!(warm.initial_prefill_ns, Some(1_024_000));
        assert!(warm.cuts.len() > 1);
        assert!(warm.cuts.iter().all(|cut| cut.endpoint > 128));
    }

    #[test]
    fn unknown_prefill_or_unmeasured_snapshot_cost_disables_extras() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = vec![128, 256, 512, 896];
        let handle = scheduler.admit(spec).unwrap();
        linear_costs(&mut scheduler);
        measure(&mut scheduler, GraphKind::Prefill, 512, 0);
        let (unknown, _, _) = scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert_eq!(unknown.initial_prefill_ns, None);
        assert_eq!(unknown.cuts.len(), 1);
        assert_eq!(unknown.cuts[0].endpoint, 896);
        linear_costs(&mut scheduler);
        measure(&mut scheduler, GraphKind::Snapshot, 1, 0);
        let (unmeasured_snap, _, _) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert_eq!(unmeasured_snap.initial_prefill_ns, Some(1_024_000));
        assert_eq!(unmeasured_snap.cuts.len(), 1);
    }

    #[test]
    fn measured_prefill_and_snapshot_costs_keep_extras_available_after_idle() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        linear_costs(&mut scheduler);
        scheduler
            .advance_to(scheduler.policy.estimate_ttl_ns)
            .unwrap();
        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = vec![128, 256, 512, 896];
        let handle = scheduler.admit(spec).unwrap();
        let (selected, unknown, budget) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert!(!unknown);
        assert!(!budget);
        assert_eq!(selected.initial_prefill_ns, Some(1_024_000));
        assert_eq!(
            selected
                .cuts
                .iter()
                .map(|cut| cut.endpoint)
                .collect::<Vec<_>>(),
            [128, 256, 512, 896, 1024]
        );
    }

    #[test]
    fn joint_storage_selection_keeps_supplementaries_nearest_anchor() {
        for snapshots in [2, 3] {
            let mut scheduler = super::super::tests::scheduler(1, 128, snapshots);
            scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
            linear_costs(&mut scheduler);
            let mut spec = super::super::tests::spec(1024, 3);
            spec.message_boundaries = (128..1024).step_by(128).collect();
            let handle = scheduler.admit(spec).unwrap();
            let (selected, _, _) =
                scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
            let endpoints: Vec<_> = selected.cuts.iter().map(|cut| cut.endpoint).collect();
            assert_eq!(
                endpoints,
                if snapshots == 2 {
                    vec![768, 896]
                } else {
                    vec![640, 768, 896]
                }
            );
        }
    }

    #[test]
    fn decode_attribution_excludes_prefill_and_uses_mixed_useful_denominator() {
        let mut scheduler = super::super::tests::scheduler(2, 128, 16);
        let prefill = scheduler.admit(super::super::tests::spec(128, 3)).unwrap();
        let decoder = scheduler.admit(super::super::tests::spec(128, 3)).unwrap();
        let step = ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Mixed,
            batch_capacity: 2,
            token_capacity: 1,
            packed_token_capacity: 0,
            mixed: Some(MixedStep {
                prefill_capacity: 128,
                prefill_row: Some(0),
                speculative: false,
            }),
            lanes: vec![
                ScheduledLane {
                    request: prefill,
                    start_position: 0,
                    tokens: 128,
                },
                ScheduledLane {
                    request: decoder,
                    start_position: 128,
                    tokens: 1,
                },
            ],
            requires_feedback: true,
        };
        let mut useful = [0; REQUEST_LANES];
        useful[prefill.slot as usize] = 128;
        useful[decoder.slot as usize] = 1;
        let generated = [
            GeneratedToken {
                request: prefill,
                token: 1,
                finished: false,
            },
            GeneratedToken {
                request: decoder,
                token: 1,
                finished: false,
            },
        ];
        scheduler.credit_checkpoint_decode(&step, &useful, &generated, Default::default());
        assert_eq!(
            scheduler
                .request(decoder)
                .unwrap()
                .checkpoints
                .productive_decode_ns,
            0
        );
        let mut timing = crate::execution::ExecutionTiming::default();
        timing.gpu_ns[0] = Some(1290);
        timing.gpu_ns[1] = Some(2580);
        scheduler.credit_checkpoint_decode(&step, &useful, &generated, timing);
        assert_eq!(
            scheduler
                .request(prefill)
                .unwrap()
                .checkpoints
                .productive_decode_ns,
            0
        );
        assert_eq!(
            scheduler
                .request(decoder)
                .unwrap()
                .checkpoints
                .productive_decode_ns,
            20
        );
        let mut readiness = crate::execution::ReadinessIntervals::default();
        readiness.len = 1;
        readiness.intervals[0] = [1500, 210];
        timing.readiness = Some(readiness);
        scheduler.credit_checkpoint_decode(&step, &useful, &generated, timing);
        assert_eq!(
            scheduler
                .request(decoder)
                .unwrap()
                .checkpoints
                .productive_decode_ns,
            30
        );
    }

    #[test]
    fn joint_split_ledger_prices_interacting_cuts_and_keeps_spent_work_on_stale_quote() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.5,
                ..Default::default()
            })
            .unwrap();
        for (tokens, nanos) in [(128, 100), (256, 110), (512, 200)] {
            measure(&mut scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut scheduler, GraphKind::Snapshot, 1, 1);
        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = (128..1024).step_by(128).collect();
        let handle = scheduler.admit(spec).unwrap();
        let (selected, _, _) = scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert_eq!(selected.initial_prefill_ns, Some(400));
        // Anchor 896 adds 110 ns of split work (410 + 100 - 400), leaving 90 ns of the 200 ns
        // budget for optional cuts; 640 (split 90 + copy 1) exceeds the remaining budget, while
        // 768, 512, 256 (split 20), and 1024 fit with exact telescoping total 134 ns <= 200 ns.
        assert_eq!(
            selected
                .cuts
                .iter()
                .map(|cut| cut.endpoint)
                .collect::<Vec<_>>(),
            [256, 512, 768, 896, 1024]
        );
        assert_eq!(selected.reserved_ns, 134);
        assert_eq!(
            selected
                .cuts
                .iter()
                .find(|cut| cut.endpoint == 896)
                .unwrap()
                .split_ns,
            110
        );
        assert_eq!(
            selected
                .cuts
                .iter()
                .find(|cut| cut.endpoint == 256)
                .unwrap()
                .split_ns,
            20
        );
        scheduler.request_mut(handle).unwrap().phase = RequestPhase::Prefill;
        let plan = scheduler.plan().unwrap();
        assert_eq!(plan.lanes[0].tokens, 256);
        let _held = scheduler.reserve_snapshot(0).unwrap();
        scheduler.commit(&plan, Fence(1)).unwrap();
        let accounting = scheduler.request(handle).unwrap().checkpoint_accounting();
        assert_eq!(accounting.extra_spent_ns, 20);
        assert_eq!(accounting.reserved_ns, 113);
        assert!(
            scheduler
                .request(handle)
                .unwrap()
                .checkpoint_capture
                .is_none()
        );
        assert!(scheduler.request(handle).unwrap().anchor_guard.is_some());
    }

    #[test]
    fn restored_prefix_promotes_exact_anchor_outside_its_parent_chain_without_rewind() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        let mut history = PrefixHistory::new([9; 32]);
        history.append(&(0..1024).collect::<Vec<_>>(), &[]).unwrap();
        let mut ids = Vec::new();
        for consumed in [1024u64, 512] {
            let snapshot = scheduler.reserve_snapshot(0).unwrap();
            let pages = (0..consumed / 64)
                .map(|_| scheduler.free_pages.pop_first().unwrap())
                .collect();
            ids.push(
                scheduler
                    .cache
                    .publish(
                        &history,
                        &Publication {
                            parent: None,
                            consumed_tokens: consumed,
                            tail_pages: pages,
                            snapshot: StateSnapshot {
                                id: snapshot,
                                consumed_tokens: consumed,
                            },
                            ready_after: Fence(0),
                        },
                    )
                    .unwrap()
                    .id(),
            );
        }
        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = vec![512];
        let handle = scheduler.admit(spec).unwrap();
        assert_eq!(scheduler.request(handle).unwrap().prefix, Some(ids[0]));
        let plan = scheduler.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::Restore);
        scheduler.commit(&plan, Fence(1)).unwrap();
        assert_eq!(scheduler.request(handle).unwrap().consumed_tokens, 1024);
        assert_eq!(
            scheduler
                .cache
                .checkpoint(ids[1])
                .unwrap()
                .retention_rank()
                .role,
            RetentionRole::Anchor
        );
    }

    #[test]
    fn completed_conditioned_windows_preserve_anchor_eligibility_and_baseline_cuts() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        let mut spec = super::super::tests::spec(768, 3);
        spec.message_boundaries = vec![256, 400, 512];
        let handle = scheduler.admit(spec).unwrap();
        scheduler
            .request_mut(handle)
            .unwrap()
            .checkpoints
            .retain_window_ends([256, 512, 768].into_iter());
        assert!(
            scheduler
                .request(handle)
                .unwrap()
                .conditioned_windows
                .is_empty()
        );
        assert_eq!(scheduler.request(handle).unwrap().checkpoint_anchor(), 400);
        let (accounting, _, _) = scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert_eq!(accounting.initial_prefill_ns, Some(3000));
    }

    #[test]
    fn zero_fraction_never_reserves_or_charges_extra_copy_work() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();
        linear_costs(&mut scheduler);
        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = vec![128, 512, 896];
        let handle = scheduler.admit(spec).unwrap();
        let (selected, _, _) = scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert_eq!(selected.cuts.len(), 1);
        assert_eq!(selected.cuts[0].role, RetentionRole::Anchor);
        assert!(
            scheduler
                .allocate_terminal_capture(handle)
                .unwrap()
                .is_none()
        );
        assert_eq!(scheduler.free_snapshot_count(), 16);
        assert_eq!(scheduler.stats().checkpoint_extra_work_ns, 0);
    }

    #[test]
    fn terminal_prefill_cut_pricing_accounts_for_extra_terminal_chunk_cost() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        let mut graphs = super::super::tests::duration_graphs(1);
        for tokens in [256, 512] {
            graphs.push(crate::execution::GraphDescriptor {
                tuned_bindings: vec![],
                confidence_width: 0,
                draft_tokens: 0,
                packed_token_capacity: 0,
                name: format!("terminal_prefill{tokens}"),
                kind: GraphKind::TerminalPrefill,
                sampling_mode: crate::execution::SamplingMode::General,
                handle: 1,
                batch_capacity: 1,
                token_capacity: tokens,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
            });
        }
        scheduler.measured_graph_durations(&graphs).unwrap();
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        scheduler.terminal_prefill_graphs(&[256, 512]).unwrap();
        measure(&mut scheduler, GraphKind::Prefill, 128, 18_000);
        measure(&mut scheduler, GraphKind::Prefill, 256, 25_000);
        measure(&mut scheduler, GraphKind::Prefill, 512, 40_000);
        measure(&mut scheduler, GraphKind::TerminalPrefill, 256, 41_000);
        measure(&mut scheduler, GraphKind::TerminalPrefill, 512, 56_000);
        measure(&mut scheduler, GraphKind::Snapshot, 1, 500);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.25,
                ..Default::default()
            })
            .unwrap();
        // 1024 tokens = 1 encoder-only Prefill(512) (40_000) + 1 TerminalPrefill(512) (56_000) = 96_000.
        // Cutting at 512 turns chunk 0 into TerminalPrefill(512) (+16_000 split cost) + 500 snapshot.
        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = vec![512, 1024];
        let handle = scheduler.admit(spec).unwrap();
        let (selected, _, _) = scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert_eq!(selected.initial_prefill_ns, Some(96_000));
        let cut = selected
            .cuts
            .iter()
            .find(|c| c.endpoint == 512)
            .expect("cut at 512 fits within 25% allowance (24_000)");
        assert_eq!(cut.split_ns, 16_000);
    }

    #[test]
    fn terminal_prefill_catalog_captures_extras_without_nonterminal_or_padded_costs() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        let caps = [128usize, 256, 512];
        scheduler.prefill_graphs(&caps).unwrap();
        scheduler.terminal_prefill_graphs(&caps).unwrap();
        let mut graphs = super::super::tests::duration_graphs(1);
        let terminal: Vec<_> = graphs
            .iter()
            .filter(|g| g.kind == GraphKind::Prefill && caps.contains(&g.token_capacity))
            .cloned()
            .map(|mut g| {
                g.kind = GraphKind::TerminalPrefill;
                g.name = format!("terminal-{}", g.token_capacity);
                g
            })
            .collect();
        graphs.extend(terminal);
        scheduler.graph_durations(&graphs).unwrap();
        // Only TerminalPrefill(128) and Snapshot(1) are measured; non-terminal Prefill
        // and larger padded capacities (256, 512) remain unmeasured (0 ns).
        measure(&mut scheduler, GraphKind::TerminalPrefill, 128, 100_000);
        measure(&mut scheduler, GraphKind::Snapshot, 1, 1_000);
        let mut spec = super::super::tests::spec(96, 3);
        spec.message_boundaries = vec![94];
        let handle = scheduler.admit(spec).unwrap();
        let (selected, unknown, budget) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert!(!unknown, "short terminal prefill must not report unknown_cost");
        assert!(!budget);
        assert_eq!(selected.initial_prefill_ns, Some(100_000));
        // Splitting 96 at 94 adds +100% (>5% budget), so anchor falls back to 96.
        let endpoints: Vec<_> = selected.cuts.iter().map(|cut| cut.endpoint).collect();
        assert_eq!(endpoints, vec![96]);
        scheduler.cancel(handle).unwrap();

        // With TerminalPrefill(64) = 50_000 and TerminalPrefill(128) = 100_000 measured
        // (leaving 256, 512 and all non-terminal Prefill unmeasured), aligned 64 in 128
        // has 0 split cost and captures both Anchor(64) and Endpoint(128) under default 0.05.
        let caps64 = [64usize, 128, 256, 512];
        let mut sched64 = super::super::tests::scheduler(1, 128, 16);
        sched64.prefill_graphs(&caps64).unwrap();
        sched64.terminal_prefill_graphs(&caps64).unwrap();
        let mut graphs64 = super::super::tests::duration_graphs(1);
        let term64: Vec<_> = graphs64
            .iter()
            .filter(|g| g.kind == GraphKind::Prefill && caps64.contains(&g.token_capacity))
            .cloned()
            .map(|mut g| {
                g.kind = GraphKind::TerminalPrefill;
                g.name = format!("terminal-{}", g.token_capacity);
                g
            })
            .collect();
        graphs64.extend(term64);
        sched64.graph_durations(&graphs64).unwrap();
        measure(&mut sched64, GraphKind::TerminalPrefill, 64, 50_000);
        measure(&mut sched64, GraphKind::TerminalPrefill, 128, 100_000);
        measure(&mut sched64, GraphKind::Snapshot, 1, 1_000);
        let mut spec64 = super::super::tests::spec(128, 3);
        spec64.message_boundaries = vec![64];
        let h64 = sched64.admit(spec64).unwrap();
        let (sel64, unk64, bud64) =
            sched64.checkpoint_selection(sched64.request(h64).unwrap());
        assert!(!unk64, "short terminal prefill must not report unknown_cost");
        assert!(!bud64);
        assert_eq!(sel64.initial_prefill_ns, Some(100_000));
        let ep64: Vec<_> = sel64.cuts.iter().map(|cut| cut.endpoint).collect();
        assert_eq!(ep64, vec![64, 128]);

        // Partial terminal catalog [256, 512] (window 128): only TerminalPrefill(512)
        // and Snapshot(1) are measured; unmeasured non-terminal Prefill(128) and
        // non-target TerminalPrefill(256) must not fail a 300-token interval.
        let mut partial = super::super::tests::scheduler(1, 128, 16);
        partial.prefill_graphs(&caps).unwrap();
        partial.terminal_prefill_graphs(&[256, 512]).unwrap();
        partial.graph_durations(&graphs).unwrap();
        measure(&mut partial, GraphKind::TerminalPrefill, 512, 150_000);
        measure(&mut partial, GraphKind::Snapshot, 1, 1_000);
        let partial_handle = partial.admit(super::super::tests::spec(300, 3)).unwrap();
        let (partial_selected, partial_unknown, partial_budget) =
            partial.checkpoint_selection(partial.request(partial_handle).unwrap());
        assert!(
            !partial_unknown,
            "partial terminal catalog must not fail on unmeasured non-target capacities"
        );
        assert!(!partial_budget);
        assert_eq!(partial_selected.initial_prefill_ns, Some(150_000));
    }

    fn publish_test_checkpoint(
        scheduler: &mut RequestScheduler,
        parent: Option<CheckpointId>,
        token_fill: u32,
        consumed_tokens: u64,
        role: RetentionRole,
    ) -> CheckpointId {
        let mut history = PrefixHistory::new([9; 32]);
        if let Some(parent_id) = parent {
            let parent_len = scheduler
                .cache
                .checkpoint(parent_id)
                .unwrap()
                .prefix()
                .consumed_tokens as usize;
            history.append(&vec![token_fill; parent_len], &[]).unwrap();
            let extra = consumed_tokens as usize - parent_len;
            history.append(&vec![token_fill + 1; extra], &[]).unwrap();
        } else {
            history
                .append(&vec![token_fill; consumed_tokens as usize], &[])
                .unwrap();
        }
        let parent_pages = parent.map_or(0, |id| {
            scheduler
                .cache
                .checkpoint(id)
                .unwrap()
                .prefix()
                .consumed_tokens as usize
                / scheduler.capabilities.page_tokens
        });
        let total_pages = consumed_tokens as usize / scheduler.capabilities.page_tokens;
        let tail_pages: Vec<_> = (0..(total_pages - parent_pages))
            .map(|_| scheduler.free_pages.pop_first().unwrap())
            .collect();
        let snapshot = scheduler.reserve_snapshot(0).unwrap();
        let epoch = scheduler.cache.new_use_epoch().unwrap();
        scheduler
            .cache
            .publish_with_retention(
                &history,
                &Publication {
                    parent,
                    consumed_tokens,
                    tail_pages,
                    snapshot: StateSnapshot {
                        id: snapshot,
                        consumed_tokens,
                    },
                    ready_after: Fence(0),
                },
                role,
                epoch,
            )
            .unwrap()
            .id()
    }

    #[test]
    fn short_terminal_endpoint_preserves_larger_resident_anchor_leaves_for_all_prompts() {
        for message_boundaries in [vec![512], vec![]] {
            let mut scheduler = super::super::tests::scheduler(2, 64, 2);
            scheduler.enable_evictions();
            linear_costs(&mut scheduler);
            let doc_a =
                publish_test_checkpoint(&mut scheduler, None, 101, 512, RetentionRole::Anchor);
            let doc_b =
                publish_test_checkpoint(&mut scheduler, None, 202, 512, RetentionRole::Anchor);
            assert_eq!(scheduler.free_snapshot_count(), 0);

            let mut spec = super::super::tests::spec(544, 64);
            spec.prompt[..512].fill(202);
            spec.prompt[512..].fill(203);
            spec.message_boundaries = message_boundaries;
            let handle = scheduler.admit(spec).unwrap();
            assert_eq!(scheduler.request(handle).unwrap().prefix, Some(doc_b));
            {
                let req = scheduler.request_mut(handle).unwrap();
                req.consumed_tokens = 544;
                req.checkpoints.initial_prefill_ns = Some(500_000);
            }

            let capture = scheduler.allocate_terminal_capture(handle).unwrap();
            assert!(
                capture.is_none(),
                "short terminal endpoint must not evict a larger protected anchor leaf"
            );
            assert_eq!(scheduler.stats().checkpoint_skip_storage, 1);
            assert!(scheduler.take_evictions().is_empty());
            assert!(scheduler.cache.checkpoint(doc_a).is_ok());
            assert!(scheduler.cache.checkpoint(doc_b).is_ok());
            scheduler.cancel(handle).unwrap();

            // Once doc_a ages enough that `512 / (1 + age) <= 32`, a newer request with the
            // same 32-token terminal delta reaps doc_a freely.
            for _ in 0..16 {
                scheduler.cache.new_use_epoch().unwrap();
            }
            let mut newer_spec = super::super::tests::spec(544, 64);
            newer_spec.prompt[..512].fill(202);
            newer_spec.prompt[512..].fill(204);
            let newer = scheduler.admit(newer_spec).unwrap();
            assert_eq!(scheduler.request(newer).unwrap().prefix, Some(doc_b));
            {
                let req = scheduler.request_mut(newer).unwrap();
                req.consumed_tokens = 544;
                req.checkpoints.initial_prefill_ns = Some(500_000);
            }
            let row = scheduler
                .allocate_terminal_capture(newer)
                .unwrap()
                .expect("aged anchor leaf must be reaped freely by a newer terminal endpoint");
            assert_eq!(scheduler.take_evictions().len(), 1);
            assert!(scheduler.cache.checkpoint(doc_a).is_err());
            assert!(scheduler.cache.checkpoint(doc_b).is_ok());
            scheduler.release_snapshot(row);
            scheduler.cancel(newer).unwrap();
        }
    }

    fn complete_test_step(
        scheduler: &mut RequestScheduler,
        step: &ScheduledPlan,
        fence: Fence,
        dur_ns: u64,
    ) {
        let mut records = vec![CompletionRecord::default(); scheduler.limits.request_capacity()];
        let mut produced_output = false;
        for (row, lane) in step.lanes.iter().enumerate() {
            let r = scheduler.request(lane.request).unwrap();
            let lane_kind = step.lane_kind(row);
            let end = lane.start_position + lane.tokens as u64;
            let emitted = match lane_kind {
                GraphKind::Prefill | GraphKind::TerminalPrefill => {
                    usize::from(end == r.prompt_tokens as u64)
                }
                GraphKind::Decode | GraphKind::Resume => 1,
                GraphKind::Speculative => 3
                    .min(lane.tokens)
                    .min((r.max_new_tokens - r.generated_tokens) as usize),
                _ => 0,
            };
            if emitted > 0 {
                produced_output = true;
            }
            let consumed = if lane_kind == GraphKind::Speculative {
                r.consumed_tokens + emitted as u64
            } else if matches!(
                lane_kind,
                GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot | GraphKind::Vision
            ) {
                r.consumed_tokens
            } else {
                end
            };
            let generated = r.generated_tokens + emitted as u32;
            let mut record = CompletionRecord {
                generation: lane.request.generation as i64,
                submission_sequence: fence.0 as i64,
                consumed_tokens: consumed as i64,
                generated_tokens: generated as i64,
                token_id: if emitted > 0 { 42 } else { -1 },
                status: if emitted > 0 && generated == r.max_new_tokens {
                    2
                } else {
                    1
                },
                ..Default::default()
            };
            if step.kind == GraphKind::Speculative {
                let offered = lane.tokens.saturating_sub(1);
                let mut vector = crate::execution::TokenVector {
                    emitted_count: emitted as i64,
                    offered_drafts: offered as i64,
                    accepted_drafts: emitted.saturating_sub(1).min(offered) as i64,
                    verification_width: step.token_capacity as i64,
                    draft_cache_consumed: consumed as i64 - 1,
                    ..Default::default()
                };
                vector.tokens[..emitted].fill(42);
                record.vector = Some(vector);
            }
            records[lane.request.slot as usize] = record;
        }
        let mut timing = crate::execution::ExecutionTiming::default();
        if dur_ns > 0 {
            timing.gpu_ns[0] = Some(dur_ns);
        }
        scheduler.complete(fence, &records, timing).unwrap();
        if produced_output {
            for lane in &step.lanes {
                let _ = scheduler.published_output(lane.request, fence);
            }
        }
    }

    #[test]
    fn short_terminal_endpoint_evicts_older_non_root_endpoint_keeping_parent_anchor_intact() {
        let mut scheduler = super::super::tests::scheduler(2, 64, 3);
        scheduler.enable_evictions();
        linear_costs(&mut scheduler);
        let doc_a = publish_test_checkpoint(&mut scheduler, None, 101, 512, RetentionRole::Anchor);
        let reply_a = publish_test_checkpoint(
            &mut scheduler,
            Some(doc_a),
            101,
            640,
            RetentionRole::Endpoint,
        );
        // Match real completion recency refresh: terminal Endpoint and its direct parent Anchor
        // share the completion epoch so Endpoint ranks below Anchor at that epoch.
        let reply_epoch = scheduler
            .cache
            .checkpoint(reply_a)
            .unwrap()
            .retention_rank()
            .use_epoch;
        scheduler.cache.touch(doc_a, reply_epoch).unwrap();
        let doc_b = publish_test_checkpoint(&mut scheduler, None, 202, 512, RetentionRole::Anchor);
        assert_eq!(scheduler.free_snapshot_count(), 0);

        let mut spec = super::super::tests::spec(544, 64);
        spec.prompt[..512].fill(202);
        spec.prompt[512..].fill(203);
        spec.message_boundaries = vec![512];
        let handle = scheduler.admit(spec).unwrap();
        assert_eq!(scheduler.request(handle).unwrap().prefix, Some(doc_b));
        {
            let req = scheduler.request_mut(handle).unwrap();
            // Marginal gain is 32 tokens, smaller than reply_a's 128-token delta; LRU among
            // non-root Endpoint leaves must still replace reply_a without touching doc_a.
            req.consumed_tokens = 544;
            req.checkpoints.initial_prefill_ns = Some(500_000);
        }

        let row = scheduler
            .allocate_terminal_capture(handle)
            .unwrap()
            .expect("older non-root endpoint leaf must remain LRU-evictable");
        assert_eq!(scheduler.stats().checkpoint_skip_storage, 0);
        assert_eq!(scheduler.take_evictions().len(), 1);
        assert!(scheduler.cache.checkpoint(reply_a).is_err());
        assert!(scheduler.cache.checkpoint(doc_a).is_ok());
        assert!(scheduler.cache.checkpoint(doc_b).is_ok());
        scheduler.release_snapshot(row);
        scheduler.cancel(handle).unwrap();
    }

    #[test]
    fn long_terminal_endpoint_evicts_smaller_older_anchor_leaf() {
        let mut scheduler = super::super::tests::scheduler(2, 64, 2);
        scheduler.enable_evictions();
        linear_costs(&mut scheduler);
        let short_doc =
            publish_test_checkpoint(&mut scheduler, None, 101, 128, RetentionRole::Anchor);
        let active_doc =
            publish_test_checkpoint(&mut scheduler, None, 202, 512, RetentionRole::Anchor);
        assert_eq!(scheduler.free_snapshot_count(), 0);

        let mut spec = super::super::tests::spec(512, 512);
        spec.prompt.fill(202);
        spec.message_boundaries = vec![512];
        let handle = scheduler.admit(spec).unwrap();
        assert_eq!(scheduler.request(handle).unwrap().prefix, Some(active_doc));
        {
            let req = scheduler.request_mut(handle).unwrap();
            // Marginal gain is 512 tokens >= short_doc's 128-token root anchor.
            req.consumed_tokens = 1024;
            req.checkpoints.initial_prefill_ns = Some(500_000);
        }

        let row = scheduler
            .allocate_terminal_capture(handle)
            .unwrap()
            .expect("terminal gain exceeding older anchor leaf must allow eviction");
        assert_eq!(scheduler.stats().checkpoint_skip_storage, 0);
        assert_eq!(scheduler.take_evictions().len(), 1);
        assert!(scheduler.cache.checkpoint(short_doc).is_err());
        assert!(scheduler.cache.checkpoint(active_doc).is_ok());
        scheduler.release_snapshot(row);
        scheduler.cancel(handle).unwrap();
    }

    #[test]
    fn multi_victim_terminal_capture_enforces_cumulative_protected_token_budget_atomically() {
        // Need 5 free pages for running decoder headroom; each anchor holds 3 pages (192 tokens),
        // so freeing enough pages requires evicting BOTH anchors (384 protected tokens total).
        let mut scheduler = super::super::tests::scheduler(3, 14, 3);
        scheduler.enable_evictions();
        linear_costs(&mut scheduler);
        let anchor_0 =
            publish_test_checkpoint(&mut scheduler, None, 101, 192, RetentionRole::Anchor);
        let anchor_1 =
            publish_test_checkpoint(&mut scheduler, None, 202, 192, RetentionRole::Anchor);
        let active =
            publish_test_checkpoint(&mut scheduler, None, 303, 128, RetentionRole::Anchor);
        assert_eq!(scheduler.free_snapshot_count(), 0);
        // 14 total pages - 3 - 3 - 2 = 6 free pages left.

        let mut growing = super::super::tests::spec(64, 400);
        growing.prompt.fill(404);
        growing.growable_output = true;
        let decoder = scheduler.admit(growing).unwrap();
        {
            let req = scheduler.request_mut(decoder).unwrap();
            req.phase = RequestPhase::Decode;
            // Needs 5 additional pages beyond its 2 reserved pages at decode_horizon=1.
            req.scheduled_consumed = 383;
        }
        assert_eq!(scheduler.decode_growth_pages(), 5);
        // Drain remaining free pages into the live request so 0 free pages remain before eviction.
        let mut spec = super::super::tests::spec(128, 256);
        spec.prompt.fill(303);
        spec.message_boundaries = vec![128];
        let handle = scheduler.admit(spec).unwrap();
        assert_eq!(scheduler.request(handle).unwrap().prefix, Some(active));
        assert_eq!(scheduler.free_pages.len(), 0);

        // Epochs: anchor_0=1 (age 4 -> 192/5 = 38), anchor_1=2 (age 3 -> 192/4 = 48),
        // cumulative age-discounted protected cost = 86 tokens.
        // Gain = 64 tokens covers anchor_0 (38) but not both (86 > 64): must decline atomically.
        {
            let req = scheduler.request_mut(handle).unwrap();
            req.consumed_tokens = 128 + 64;
            req.checkpoints.initial_prefill_ns = Some(500_000);
        }
        assert!(
            scheduler
                .allocate_terminal_capture(handle)
                .unwrap()
                .is_none()
        );
        assert_eq!(scheduler.stats().checkpoint_skip_storage, 1);
        assert!(scheduler.take_evictions().is_empty());
        assert!(scheduler.cache.checkpoint(anchor_0).is_ok());
        assert!(scheduler.cache.checkpoint(anchor_1).is_ok());

        // Gain = 86 tokens: covers the exact cumulative age-discounted cost (38 + 48) and frees 6 >= 5 pages.
        scheduler.request_mut(handle).unwrap().consumed_tokens = 128 + 86;
        let row = scheduler
            .allocate_terminal_capture(handle)
            .unwrap()
            .expect("cumulative gain covering both anchors must succeed");
        assert_eq!(scheduler.take_evictions().len(), 2);
        assert!(scheduler.cache.checkpoint(anchor_0).is_err());
        assert!(scheduler.cache.checkpoint(anchor_1).is_err());
        scheduler.release_snapshot(row);
        scheduler.cancel(handle).unwrap();
        scheduler.cancel(decoder).unwrap();
    }

    #[test]
    fn compacted_root_endpoint_leaf_is_protected_by_its_full_token_span() {
        let mut scheduler = super::super::tests::scheduler(2, 64, 3);
        scheduler.enable_evictions();
        linear_costs(&mut scheduler);
        let root_anchor =
            publish_test_checkpoint(&mut scheduler, None, 101, 512, RetentionRole::Anchor);
        let child_endpoint = publish_test_checkpoint(
            &mut scheduler,
            Some(root_anchor),
            101,
            576,
            RetentionRole::Endpoint,
        );
        // Compact root_anchor into child_endpoint so child_endpoint becomes a root Endpoint leaf
        // owning all 576 tokens (9 pages).
        let retired = scheduler.cache.evict_checkpoint(root_anchor).unwrap();
        let update = scheduler.cache.advance_completed(scheduler.completed).unwrap();
        scheduler.apply_completion(update);
        assert_eq!(retired.heir, Some(child_endpoint));
        assert_eq!(
            scheduler.cache.checkpoint(child_endpoint).unwrap().parent(),
            None
        );

        let active_doc =
            publish_test_checkpoint(&mut scheduler, None, 202, 512, RetentionRole::Anchor);
        // Occupy the remaining free snapshot row with a pinned dummy checkpoint or reserve it.
        let held = scheduler.reserve_snapshot(0).unwrap();
        assert_eq!(scheduler.free_snapshot_count(), 0);

        let mut spec = super::super::tests::spec(512, 64);
        spec.prompt.fill(202);
        let handle = scheduler.admit(spec).unwrap();
        assert_eq!(scheduler.request(handle).unwrap().prefix, Some(active_doc));
        {
            let req = scheduler.request_mut(handle).unwrap();
            req.consumed_tokens = 512 + 64;
            req.checkpoints.initial_prefill_ns = Some(500_000);
        }

        assert!(
            scheduler
                .allocate_terminal_capture(handle)
                .unwrap()
                .is_none(),
            "short terminal endpoint must not evict a compacted root endpoint holding 576 tokens"
        );
        assert!(scheduler.cache.checkpoint(child_endpoint).is_ok());
        scheduler.release_snapshot(held);
        scheduler.cancel(handle).unwrap();
    }

    #[test]
    fn prompt_end_endpoint_respects_marginal_gain_and_decode_headroom() {
        // Part A: a 16-token prompt-end Endpoint past a 512-token Anchor must not evict
        // another resident 512-token Anchor leaf, while keeping the Anchor cut itself.
        let mut scheduler = super::super::tests::scheduler(2, 64, 2);
        linear_costs(&mut scheduler);
        let doc_a = publish_test_checkpoint(&mut scheduler, None, 101, 512, RetentionRole::Anchor);
        let doc_b = publish_test_checkpoint(&mut scheduler, None, 202, 512, RetentionRole::Anchor);
        assert_eq!(scheduler.free_snapshot_count(), 0);

        let mut spec = super::super::tests::spec(528, 16);
        spec.prompt.fill(303);
        spec.message_boundaries = vec![512];
        let handle = scheduler.admit(spec).unwrap();
        let (selected, _, _) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        let endpoints: Vec<_> = selected
            .cuts
            .iter()
            .map(|cut| (cut.endpoint, cut.role))
            .collect();
        assert_eq!(
            endpoints,
            vec![(512, RetentionRole::Anchor)],
            "16-token prompt-end endpoint must be skipped when only 512-token anchors can be evicted"
        );
        assert!(scheduler.cache.checkpoint(doc_a).is_ok());
        assert!(scheduler.cache.checkpoint(doc_b).is_ok());
        scheduler.cancel(handle).unwrap();

        // Part B: terminal capture preserves running decode headroom on aliased free rows.
        let mut s = super::super::tests::scheduler(2, 5, 1);
        s.share_snapshot_pages(&[4..5]).unwrap();
        let mut req_spec = super::super::tests::spec(64, 1);
        req_spec.message_boundaries = vec![32];
        let pending = s.admit(req_spec).unwrap();
        let mut growing = super::super::tests::spec(60, 400);
        growing.growable_output = true;
        let decoder = s.admit(growing).unwrap();
        {
            let req = s.request_mut(decoder).unwrap();
            req.phase = RequestPhase::Decode;
            req.scheduled_consumed = 127;
        }
        assert_eq!(s.decode_growth_pages(), 1);
        assert_eq!(s.available_snapshot(0), Some(SnapshotId(0)));
        assert!(s.available_snapshot(1).is_none());
        assert_eq!(s.allocate_terminal_capture(pending).unwrap(), None);
        assert_eq!(s.stats().checkpoint_skip_storage, 1);
        assert!(s.free_pages.contains(&PageId(4)));
        s.cancel(decoder).unwrap();
        let row = s.allocate_terminal_capture(pending).unwrap().unwrap();
        assert_eq!(s.stats().checkpoint_skip_storage, 1);
        s.release_snapshot(row);
        s.cancel(pending).unwrap();
    }

    #[test]
    fn uniform_prefill_catalog_skips_unmeasured_non_pricing_capacities() {
        // Natural-fit discovery leaves capacities below a full chunk unmeasured.
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        scheduler
            .graph_durations(&super::super::tests::duration_graphs(1))
            .unwrap();
        measure(&mut scheduler, GraphKind::Prefill, 512, 400_000);
        measure(&mut scheduler, GraphKind::Snapshot, 1, 1_000);
        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = vec![512];
        let handle = scheduler.admit(spec).unwrap();
        let (selected, unknown, _) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert!(
            !unknown,
            "uniform catalog must not fail on unmeasured non-pricing capacities"
        );
        assert_eq!(selected.initial_prefill_ns, Some(800_000));
    }

    #[test]
    fn span_shortened_chunk_prices_at_measured_capacities() {
        // The unmeasured 256 is skipped and the chunk is priced at 512.
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        scheduler
            .graph_durations(&super::super::tests::duration_graphs(1))
            .unwrap();
        measure(&mut scheduler, GraphKind::Prefill, 128, 200_000);
        measure(&mut scheduler, GraphKind::Prefill, 512, 200_000);
        let handle = scheduler.admit(super::super::tests::spec(700, 3)).unwrap();
        scheduler.set_prefill_spans(handle, &[200..600]).unwrap();
        let request = scheduler.request(handle).unwrap();
        let catalog = scheduler.prefill_catalog_costs(request);
        assert_eq!(
            RequestScheduler::interval_prefill_ns(request, &catalog, 0, 0, 700),
            Some(400_000)
        );
    }

    #[test]
    fn zero_snapshot_capacity_produces_no_cuts_and_never_splits_prefill() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 0);
        let mut spec = super::super::tests::spec(67, 2);
        spec.message_boundaries = vec![63];
        let handle = scheduler.admit(spec).unwrap();
        super::super::cost::ENTRY_LOOKUPS.set(0);
        let (selected, unknown, budget) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert_eq!(super::super::cost::ENTRY_LOOKUPS.get(), 0);
        assert!(!unknown);
        assert!(!budget);
        assert!(selected.cuts.is_empty());
        assert_eq!(
            scheduler.checkpoint_cut(scheduler.request(handle).unwrap()),
            None
        );
        assert!(
            !scheduler.is_request_anchor_endpoint(scheduler.request(handle).unwrap(), 63),
            "zero snapshot capacity must disable anchor endpoint matching"
        );
        assert!(
            !scheduler.is_request_anchor_endpoint(scheduler.request(handle).unwrap(), 67),
            "zero snapshot capacity must disable fallback anchor endpoint matching"
        );

        let mut prefill_launches = 0usize;
        let mut snapshot_launches = 0usize;
        for step_idx in 1..=8u64 {
            let Some(plan) = scheduler.plan() else {
                break;
            };
            if plan.kind.is_prefill() {
                prefill_launches += 1;
                assert_eq!(plan.lanes[0].tokens, 67);
            } else if plan.kind == GraphKind::Snapshot {
                snapshot_launches += 1;
            }
            let fence = Fence(step_idx);
            scheduler.commit(&plan, fence).unwrap();
            complete_test_step(&mut scheduler, &plan, fence, 1000);
            if scheduler.request(handle).unwrap().consumed_tokens >= 68 {
                break;
            }
        }
        assert_eq!(prefill_launches, 1);
        assert_eq!(snapshot_launches, 0);
        assert_eq!(scheduler.allocate_terminal_capture(handle).unwrap(), None);
        assert_eq!(scheduler.stats().checkpoint_skip_unknown_cost, 0);
        assert_eq!(scheduler.stats().checkpoint_skip_work_budget, 0);
        assert_eq!(scheduler.stats().checkpoint_skip_storage, 0);
    }

    #[test]
    fn zero_fraction_falls_back_to_prompt_end_when_interior_anchor_splits_prefill() {
        let template = super::super::tests::scheduler(1, 128, 16);
        let mut scheduler = RequestScheduler::new(
            [9; 32],
            SchedulerLimits {
                max_sequence_tokens: 262_144,
                prefill_chunk_size: 16_384,
                pages: 8192,
                snapshots: 16,
                ..template.limits
            },
            template.capabilities.clone(),
        )
        .unwrap();
        let prefill_caps = [128usize, 1024, 4096, 10_240, 16_384];
        scheduler.prefill_graphs(&prefill_caps).unwrap();
        let mut graphs = super::super::tests::duration_graphs(1);
        for cap in [10_240usize, 16_384] {
            graphs.push(crate::execution::GraphDescriptor {
                tuned_bindings: vec![],
                confidence_width: 0,
                draft_tokens: 0,
                packed_token_capacity: 0,
                name: format!("prefill{cap}"),
                kind: GraphKind::Prefill,
                sampling_mode: crate::execution::SamplingMode::General,
                handle: 1,
                batch_capacity: 1,
                token_capacity: cap,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
            });
        }
        scheduler.measured_graph_durations(&graphs).unwrap();
        measure(&mut scheduler, GraphKind::Prefill, 128, 23_000_000);
        measure(&mut scheduler, GraphKind::Prefill, 1024, 32_000_000);
        measure(&mut scheduler, GraphKind::Prefill, 4096, 70_000_000);
        measure(&mut scheduler, GraphKind::Prefill, 10_240, 165_000_000);
        measure(&mut scheduler, GraphKind::Prefill, 16_384, 245_000_000);
        measure(&mut scheduler, GraphKind::Snapshot, 1, 300_000);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();

        // Short prompt with interior message boundary 4 tokens before prompt end:
        // splitting at 63 would require two prefill128 launches, so fall back to 67.
        let mut short_spec = super::super::tests::spec(67, 2);
        short_spec.message_boundaries = vec![63];
        let short_handle = scheduler.admit(short_spec).unwrap();
        let (short_sel, _, _) =
            scheduler.checkpoint_selection(scheduler.request(short_handle).unwrap());
        assert_eq!(short_sel.cuts.len(), 1);
        assert_eq!(short_sel.cuts[0].role, RetentionRole::Anchor);
        assert_eq!(short_sel.cuts[0].endpoint, 67);
        scheduler.cancel(short_handle).unwrap();

        // Long 124,610-token prompt with interior boundary 4 tokens before prompt end:
        // splitting at 124,606 would add a 9th launch (prefill128), so fall back to 124,610.
        let mut long_spec = super::super::tests::spec(124_610, 2);
        long_spec.message_boundaries = vec![124_606];
        let long_handle = scheduler.admit(long_spec).unwrap();
        let (long_sel, _, _) =
            scheduler.checkpoint_selection(scheduler.request(long_handle).unwrap());
        assert_eq!(long_sel.cuts.len(), 1);
        assert_eq!(long_sel.cuts[0].role, RetentionRole::Anchor);
        assert_eq!(long_sel.cuts[0].endpoint, 124_610);
        scheduler.cancel(long_handle).unwrap();

        // Exact chunk-aligned interior boundary (7 * 16,384 = 114,688) has zero split cost
        // relative to 7 * prefill16384 + prefill10240, so the interior anchor is kept.
        let mut aligned_spec = super::super::tests::spec(124_610, 2);
        aligned_spec.message_boundaries = vec![114_688];
        let aligned_handle = scheduler.admit(aligned_spec).unwrap();
        let (aligned_sel, _, _) =
            scheduler.checkpoint_selection(scheduler.request(aligned_handle).unwrap());
        assert_eq!(aligned_sel.cuts.len(), 1);
        assert_eq!(aligned_sel.cuts[0].role, RetentionRole::Anchor);
        assert_eq!(aligned_sel.cuts[0].endpoint, 114_688);
    }

    #[test]
    fn balanced_c16_short_prompts_skip_interior_anchor_tails_and_reach_full_batch() {
        let template = super::super::tests::scheduler(16, 128, 64);
        let mut scheduler = RequestScheduler::new(
            [9; 32],
            SchedulerLimits {
                request_slots: 16,
                max_active: 16,
                max_sequence_tokens: 4096,
                prefill_chunk_size: 128,
                pages: 1024,
                snapshots: 64,
            },
            template.capabilities.clone(),
        )
        .unwrap();
        let mut graphs = super::super::tests::duration_graphs(16);
        let spec_dur_ns = |batch: usize| match batch {
            1 => 5_950_000,
            2 => 7_370_000,
            4 => 8_470_000,
            6 => 9_410_000,
            8 => 12_540_000,
            12 => 14_190_000,
            _ => 18_220_000,
        };
        for graph in &mut graphs {
            graph.estimated_duration_ns = match graph.kind {
                GraphKind::Prefill => 22_900_000,
                GraphKind::Decode => 5_500_000 + (graph.batch_capacity as u64) * 800_000,
                GraphKind::Speculative => spec_dur_ns(graph.batch_capacity),
                GraphKind::Snapshot => 300_000,
                GraphKind::Init => 50_000,
                _ => 500_000,
            };
        }
        scheduler.measured_graph_durations(&graphs).unwrap();
        scheduler.enable_speculation(&[1, 2, 4, 8]).unwrap();
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();

        let mut handles = Vec::new();
        for i in 0..16usize {
            let prompt_len = 64 + i;
            let mut spec = super::super::tests::spec(prompt_len, 512);
            spec.prompt = (0..prompt_len).map(|t| (i * 1000 + t + 1) as u32).collect();
            spec.message_boundaries = vec![prompt_len - 4];
            handles.push(scheduler.admit(spec).unwrap());
        }

        let mut now_ns = 0u64;
        let mut prefill_launches = 0usize;
        let mut max_decode_batch = 0usize;
        let mut decode_steps = 0usize;
        let mut all_prefills_done_ns = 0u64;
        for step_idx in 1..=500u64 {
            scheduler.advance_to(now_ns).unwrap();
            let Some(plan) = scheduler.plan() else {
                break;
            };
            let dur_ns = match plan.kind {
                GraphKind::Prefill => {
                    prefill_launches += 1;
                    22_900_000
                }
                GraphKind::Speculative => {
                    decode_steps += 1;
                    max_decode_batch = max_decode_batch.max(plan.lanes.len());
                    spec_dur_ns(plan.batch_capacity)
                }
                GraphKind::Decode => {
                    decode_steps += 1;
                    max_decode_batch = max_decode_batch.max(plan.lanes.len());
                    5_500_000 + (plan.batch_capacity as u64) * 800_000
                }
                GraphKind::Snapshot => 300_000,
                GraphKind::Init => 50_000,
                _ => 500_000,
            };
            let fence = Fence(step_idx);
            scheduler.commit(&plan, fence).unwrap();
            now_ns += dur_ns;
            scheduler.advance_to(now_ns).unwrap();
            complete_test_step(&mut scheduler, &plan, fence, dur_ns);
            if prefill_launches == 16 && all_prefills_done_ns == 0 {
                all_prefills_done_ns = now_ns;
            }
            if max_decode_batch == 16 && decode_steps >= 4 {
                break;
            }
        }
        assert_eq!(
            prefill_launches, 16,
            "each of the 16 short prompts should complete prefill in one launch"
        );
        assert_eq!(
            max_decode_batch, 16,
            "balanced scheduler should converge all 16 prompts into a full B=16 decode batch (all_prefills_done_ms={:.1}, end_ms={:.1})",
            all_prefills_done_ns as f64 / 1e6,
            now_ns as f64 / 1e6,
        );
        assert!(
            all_prefills_done_ns <= 2_000_000_000,
            "16 single-launch short prefills should complete without anchor-tail starvation (took {:.1} ms)",
            all_prefills_done_ns as f64 / 1e6,
        );
    }

    #[test]
    fn zero_fraction_multi_chunk_fallback_captures_prompt_end_restores_and_promotes_on_reuse() {
        let mut scheduler = super::super::tests::scheduler(2, 128, 16);
        let mut graphs = super::super::tests::duration_graphs(2);
        for graph in &mut graphs {
            graph.estimated_duration_ns = match graph.kind {
                GraphKind::Prefill => 20_000_000,
                GraphKind::Decode => 5_000_000,
                GraphKind::Speculative => 6_000_000,
                GraphKind::Snapshot => 300_000,
                GraphKind::Restore => 200_000,
                GraphKind::Init => 50_000,
                _ => 500_000,
            };
        }
        scheduler.measured_graph_durations(&graphs).unwrap();
        scheduler.enable_speculation(&[1, 2, 4]).unwrap();
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();

        // Request 1: 1024-token prompt (two 512-token chunks) with an interior boundary at 200
        // inside the first chunk. Splitting at 200 would require 3 prefill launches instead of 2,
        // so chunk 1 must advance through 200 without splitting and chunk 2 must capture 1024.
        let prompt_tokens: Vec<u32> = (0..1024).map(|t| (t + 500) as u32).collect();
        let mut first_spec = super::super::tests::spec(1024, 16);
        first_spec.prompt = prompt_tokens.clone();
        first_spec.message_boundaries = vec![200];
        let first = scheduler.admit(first_spec).unwrap();

        let mut prefill_ranges = Vec::new();
        let mut snapshot_steps = 0usize;
        let mut fence_id = 0u64;
        while scheduler.request(first).unwrap().generated_tokens < 4 {
            let plan = scheduler.plan().expect("scheduler must make progress");
            if plan.kind.is_prefill() {
                prefill_ranges.push((
                    plan.lanes[0].start_position,
                    plan.lanes[0].start_position + plan.lanes[0].tokens as u64,
                ));
            } else if plan.kind == GraphKind::Snapshot {
                snapshot_steps += 1;
            }
            fence_id += 1;
            let fence = Fence(fence_id);
            scheduler.commit(&plan, fence).unwrap();
            complete_test_step(&mut scheduler, &plan, fence, 1_000_000);
        }
        assert_eq!(prefill_ranges, vec![(0, 512), (512, 1024)]);
        assert_eq!(snapshot_steps, 1);
        assert_eq!(scheduler.stats().checkpoint_anchor_captures, 1);
        assert_eq!(scheduler.stats().checkpoint_endpoint_captures, 0);

        let req_history = scheduler.request(first).unwrap().history.clone();
        assert!(
            scheduler
                .cache
                .ready_by_prefix(&req_history.key_at(200).unwrap())
                .is_none()
        );
        let fallback_id = scheduler
            .cache
            .ready_by_prefix(&req_history.key_at(1024).unwrap())
            .expect("multi-chunk fallback must publish prompt-end Anchor checkpoint");
        assert_eq!(
            scheduler
                .cache
                .checkpoint(fallback_id)
                .unwrap()
                .retention_rank()
                .role,
            RetentionRole::Anchor
        );
        scheduler.cancel(first).unwrap();

        // Request 2: repeat prompt with the same interior boundary (200) reuses the 1024-token
        // fallback via Restore and continues through Resume/Decode and Speculative rounds.
        let mut repeat_spec = super::super::tests::spec(1024, 16);
        repeat_spec.prompt = prompt_tokens.clone();
        repeat_spec.message_boundaries = vec![200];
        let repeat = scheduler.admit(repeat_spec).unwrap();
        assert_eq!(scheduler.request(repeat).unwrap().prefix, Some(fallback_id));
        assert_eq!(scheduler.request(repeat).unwrap().consumed_tokens, 1024);

        let mut saw_restore = false;
        let mut saw_speculative = false;
        while scheduler.request(repeat).unwrap().generated_tokens < 8 {
            let plan = scheduler.plan().expect("restored request must continue");
            if plan.kind == GraphKind::Restore {
                saw_restore = true;
            } else if plan.kind == GraphKind::Speculative {
                saw_speculative = true;
            }
            assert!(
                !plan.kind.is_prefill(),
                "full prompt-end fallback hit must not rerun prefill"
            );
            fence_id += 1;
            let fence = Fence(fence_id);
            scheduler.commit(&plan, fence).unwrap();
            complete_test_step(&mut scheduler, &plan, fence, 1_000_000);
        }
        assert!(saw_restore);
        assert!(saw_speculative);
        scheduler.cancel(repeat).unwrap();

        // Also verify promote_request_anchor upgrades an Endpoint checkpoint at prompt end (1024)
        // to Anchor when reused under zero extra-work budget with a costly interior boundary (200).
        let endpoint_prompt: Vec<u32> = (0..1024).map(|t| (t + 9000) as u32).collect();
        let mut endpoint_history = PrefixHistory::new([9; 32]);
        endpoint_history.append(&endpoint_prompt, &[]).unwrap();
        let snap = scheduler.reserve_snapshot(0).unwrap();
        let pages = (0..16)
            .map(|_| scheduler.free_pages.pop_first().unwrap())
            .collect();
        let endpoint_id = scheduler
            .cache
            .publish_with_retention(
                &endpoint_history,
                &Publication {
                    parent: None,
                    consumed_tokens: 1024,
                    tail_pages: pages,
                    snapshot: StateSnapshot {
                        id: snap,
                        consumed_tokens: 1024,
                    },
                    ready_after: Fence(0),
                },
                RetentionRole::Endpoint,
                1,
            )
            .unwrap()
            .id();
        let mut promote_spec = super::super::tests::spec(1024, 8);
        promote_spec.prompt = endpoint_prompt;
        promote_spec.message_boundaries = vec![200];
        let promoted_handle = scheduler.admit(promote_spec).unwrap();
        let promoted_epoch = scheduler
            .request(promoted_handle)
            .unwrap()
            .checkpoints
            .demand_epoch;
        let restore_plan = scheduler.plan().unwrap();
        assert_eq!(restore_plan.kind, GraphKind::Restore);
        fence_id += 1;
        scheduler.commit(&restore_plan, Fence(fence_id)).unwrap();
        assert_eq!(
            scheduler
                .cache
                .checkpoint(endpoint_id)
                .unwrap()
                .retention_rank(),
            RetentionRank {
                use_epoch: promoted_epoch,
                role: RetentionRole::Anchor,
                consumed_tokens: 1024,
            }
        );
    }

    #[test]
    fn zero_fraction_aligned_interior_anchor_and_mixed_prefill_preserve_exact_contracts() {
        // Part A: chunk-aligned interior boundary (512 in a 1024-token prompt) captures 512 once
        // and does not add a second Anchor at 1024 on chunk 2 under upward GPU EWMA drift.
        let mut scheduler = super::super::tests::scheduler(2, 128, 16);
        linear_costs(&mut scheduler);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();
        let mut aligned_spec = super::super::tests::spec(1024, 4);
        aligned_spec.message_boundaries = vec![512];
        let aligned = scheduler.admit(aligned_spec).unwrap();
        let mut fence_id = 0u64;
        while scheduler.request(aligned).unwrap().generated_tokens < 2 {
            let plan = scheduler.plan().unwrap();
            fence_id += 1;
            let fence = Fence(fence_id);
            scheduler.commit(&plan, fence).unwrap();
            let dur_ns = if plan.kind.is_prefill() { 515_000 } else { 1_000 };
            complete_test_step(&mut scheduler, &plan, fence, dur_ns);
        }
        assert_eq!(scheduler.stats().checkpoint_anchor_captures, 1);
        assert_eq!(scheduler.stats().checkpoint_skip_work_budget, 0);
        let aligned_history = scheduler.request(aligned).unwrap().history.clone();
        assert!(
            scheduler
                .cache
                .ready_by_prefix(&aligned_history.key_at(512).unwrap())
                .is_some()
        );
        assert!(
            scheduler
                .cache
                .ready_by_prefix(&aligned_history.key_at(1024).unwrap())
                .is_none()
        );
        scheduler.cancel(aligned).unwrap();

        // Part B: nonzero fraction budgets interior anchor splits against the extra-work
        // allowance. Splitting 1024 at 200 on [128, 256, 512] adds 128_000 ns (+12.5%): 0.05
        // (51_200 ns) falls back to 1024, while 0.15 (153_600 ns) keeps 200 and accounts for
        // its 128_000 ns split cost.
        let mut nonzero_scheduler = super::super::tests::scheduler(2, 128, 16);
        nonzero_scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        linear_costs(&mut nonzero_scheduler);
        nonzero_scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.05,
                ..Default::default()
            })
            .unwrap();
        let mut nonzero_spec = super::super::tests::spec(1024, 4);
        nonzero_spec.prompt.fill(77);
        nonzero_spec.message_boundaries = vec![200];
        let nonzero = nonzero_scheduler.admit(nonzero_spec.clone()).unwrap();
        let (over_budget_sel, _, _) =
            nonzero_scheduler.checkpoint_selection(nonzero_scheduler.request(nonzero).unwrap());
        assert_eq!(over_budget_sel.cuts.len(), 1);
        assert_eq!(over_budget_sel.cuts[0].endpoint, 1024);
        assert_eq!(over_budget_sel.cuts[0].role, RetentionRole::Anchor);
        assert_eq!(over_budget_sel.cuts[0].split_ns, 0);
        assert_eq!(over_budget_sel.reserved_ns, 0);
        nonzero_scheduler.cancel(nonzero).unwrap();

        nonzero_scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.15,
                ..Default::default()
            })
            .unwrap();
        let in_budget = nonzero_scheduler.admit(nonzero_spec).unwrap();
        let (in_budget_sel, _, _) =
            nonzero_scheduler.checkpoint_selection(nonzero_scheduler.request(in_budget).unwrap());
        assert_eq!(in_budget_sel.cuts[0].endpoint, 200);
        assert_eq!(in_budget_sel.cuts[0].role, RetentionRole::Anchor);
        assert_eq!(in_budget_sel.cuts[0].split_ns, 128_000);
        assert_eq!(in_budget_sel.reserved_ns, 128_000 + 1);
        nonzero_scheduler.cancel(in_budget).unwrap();

        // Part C: zero fraction with an active decoder and Mixed prefill catalog preserves
        // the prompt-end fallback (1024) after crossing interior boundary 200.
        let mut mixed_scheduler = super::super::tests::scheduler(2, 128, 16);
        mixed_scheduler.mixed_graphs(&[(2, 1, 512)]).unwrap();
        let mut mixed_graphs = super::super::tests::duration_graphs(2);
        for g in &mut mixed_graphs {
            if g.estimated_duration_ns == 0 {
                g.estimated_duration_ns = 10_000;
            }
        }
        mixed_graphs.push(crate::execution::GraphDescriptor {
            tuned_bindings: vec![],
            confidence_width: 0,
            draft_tokens: 0,
            packed_token_capacity: 0,
            name: "mixed_b2_p512".into(),
            kind: GraphKind::Mixed,
            sampling_mode: crate::execution::SamplingMode::General,
            handle: 1,
            batch_capacity: 2,
            token_capacity: 1,
            prefill_capacity: 512,
            estimated_duration_ns: 1_000,
            input_bindings: vec![],
        });
        mixed_scheduler
            .measured_graph_durations(&mixed_graphs)
            .unwrap();
        mixed_scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();
        let mut dec_spec = super::super::tests::spec(64, 32);
        dec_spec.prompt.fill(88);
        let decoder = mixed_scheduler.admit(dec_spec).unwrap();
        fence_id = 0;
        while mixed_scheduler.request(decoder).unwrap().phase != RequestPhase::Decode {
            let plan = mixed_scheduler.plan().unwrap();
            fence_id += 1;
            let fence = Fence(fence_id);
            mixed_scheduler.commit(&plan, fence).unwrap();
            complete_test_step(&mut mixed_scheduler, &plan, fence, 1_000);
        }
        let mut mixed_prompt_spec = super::super::tests::spec(1024, 4);
        mixed_prompt_spec.prompt = (0..1024).map(|t| (t + 3000) as u32).collect();
        mixed_prompt_spec.message_boundaries = vec![200];
        let mixed_req = mixed_scheduler.admit(mixed_prompt_spec).unwrap();
        let mut saw_mixed = false;
        while mixed_scheduler.request(mixed_req).unwrap().generated_tokens < 2 {
            let plan = mixed_scheduler.plan().unwrap();
            if plan.kind == GraphKind::Mixed {
                saw_mixed = true;
            }
            fence_id += 1;
            let fence = Fence(fence_id);
            mixed_scheduler.commit(&plan, fence).unwrap();
            complete_test_step(&mut mixed_scheduler, &plan, fence, 1_000);
        }
        assert!(saw_mixed);
        let mixed_history = mixed_scheduler.request(mixed_req).unwrap().history.clone();
        assert!(
            mixed_scheduler
                .cache
                .ready_by_prefix(&mixed_history.key_at(1024).unwrap())
                .is_some(),
            "mixed/partial prefill must preserve zero-budget prompt-end fallback capture"
        );
    }

    #[test]
    fn zero_fraction_ewma_drift_and_mixed_alignment_shift_never_duplicate_or_falsify_anchor() {
        // (a) Upward EWMA drift after selecting aligned interior Anchor (512 in 1024) must not
        // emit a second Anchor at 1024 on chunk 2.
        let mut upward = super::super::tests::scheduler(1, 128, 16);
        upward.prefill_graphs(&[512]).unwrap();
        let mut upward_graphs = super::super::tests::duration_graphs(1);
        upward_graphs.retain(|g| g.kind != GraphKind::Prefill || g.token_capacity == 512);
        upward.measured_graph_durations(&upward_graphs).unwrap();
        measure(&mut upward, GraphKind::Prefill, 512, 512_000);
        measure(&mut upward, GraphKind::Snapshot, 1, 1_000);
        upward
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();
        let mut upward_spec = super::super::tests::spec(1024, 2);
        upward_spec.message_boundaries = vec![512];
        let upward_req = upward.admit(upward_spec).unwrap();
        let mut fence_id = 0u64;
        while upward.request(upward_req).unwrap().generated_tokens < 2 {
            let plan = upward.plan().unwrap();
            fence_id += 1;
            let fence = Fence(fence_id);
            upward.commit(&plan, fence).unwrap();
            let dur_ns = if plan.kind.is_prefill() { 515_000 } else { 1_000 };
            complete_test_step(&mut upward, &plan, fence, dur_ns);
        }
        assert_eq!(upward.stats().checkpoint_anchor_captures, 1);
        assert_eq!(upward.stats().snapshot_publications, 1);
        let upward_history = upward.request(upward_req).unwrap().history.clone();
        assert!(
            upward
                .cache
                .ready_by_prefix(&upward_history.key_at(512).unwrap())
                .is_some()
        );
        assert!(
            upward
                .cache
                .ready_by_prefix(&upward_history.key_at(1024).unwrap())
                .is_none()
        );

        // (b) Downward EWMA drift relative to latched initial_prefill_ns must not falsely
        // classify a costly 3-launch split (0..200..1024 on [512]) as zero-cost.
        let mut downward = super::super::tests::scheduler(1, 128, 16);
        downward.prefill_graphs(&[512]).unwrap();
        let mut downward_graphs = super::super::tests::duration_graphs(1);
        downward_graphs.retain(|g| g.kind != GraphKind::Prefill || g.token_capacity == 512);
        downward.measured_graph_durations(&downward_graphs).unwrap();
        measure(&mut downward, GraphKind::Prefill, 512, 600_000);
        measure(&mut downward, GraphKind::Snapshot, 1, 1_000);
        downward
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();
        let mut downward_spec = super::super::tests::spec(1024, 2);
        downward_spec.message_boundaries = vec![200];
        let downward_req = downward.admit(downward_spec.clone()).unwrap();
        let (latched, _, _) =
            downward.checkpoint_selection(downward.request(downward_req).unwrap());
        assert_eq!(latched.initial_prefill_ns, Some(1_200_000));
        downward.request_mut(downward_req).unwrap().checkpoints = latched;
        // Drop live Prefill(512) cost so 3 * 300_000 = 900_000 < old initial_prefill_ns (1_200_000),
        // while live whole (2 * 300_000 = 600_000) is still cheaper than splitting (900_000).
        measure(&mut downward, GraphKind::Prefill, 512, 300_000);
        let mut downward_prefills = Vec::new();
        fence_id = 0;
        while downward.request(downward_req).unwrap().generated_tokens < 2 {
            let plan = downward.plan().unwrap();
            if plan.kind.is_prefill() {
                downward_prefills.push((
                    plan.lanes[0].start_position,
                    plan.lanes[0].start_position + plan.lanes[0].tokens as u64,
                ));
            }
            fence_id += 1;
            let fence = Fence(fence_id);
            downward.commit(&plan, fence).unwrap();
            complete_test_step(&mut downward, &plan, fence, 300_000);
        }
        assert_eq!(downward_prefills, vec![(0, 512), (512, 1024)]);
        assert_eq!(downward.stats().checkpoint_anchor_captures, 1);
        let downward_history = downward.request(downward_req).unwrap().history.clone();
        assert!(
            downward
                .cache
                .ready_by_prefix(&downward_history.key_at(200).unwrap())
                .is_none()
        );
        assert!(
            downward
                .cache
                .ready_by_prefix(&downward_history.key_at(1024).unwrap())
                .is_some()
        );

        // (c) Mixed(256) shifting chunk alignment so 256..768..1024 becomes zero-cost captures
        // 768 once and does not emit a second Anchor at 1024 when chunk 3 reaches start = 768.
        let mut mixed = super::super::tests::scheduler(2, 128, 16);
        mixed.prefill_graphs(&[128, 512]).unwrap();
        mixed.mixed_graphs(&[(2, 1, 256)]).unwrap();
        let mut mixed_graphs = super::super::tests::duration_graphs(2);
        mixed_graphs.retain(|g| g.kind != GraphKind::Prefill || [128, 512].contains(&g.token_capacity));
        for g in &mut mixed_graphs {
            g.estimated_duration_ns = match (g.kind, g.token_capacity) {
                (GraphKind::Prefill, 128) => 150_000,
                (GraphKind::Prefill, 512) => 400_000,
                (GraphKind::Decode, _) => 200_000,
                _ => 10_000,
            };
        }
        mixed_graphs.push(crate::execution::GraphDescriptor {
            tuned_bindings: vec![],
            confidence_width: 0,
            draft_tokens: 0,
            packed_token_capacity: 0,
            name: "mixed_b2_p256".into(),
            kind: GraphKind::Mixed,
            sampling_mode: crate::execution::SamplingMode::General,
            handle: 1,
            batch_capacity: 2,
            token_capacity: 1,
            prefill_capacity: 256,
            estimated_duration_ns: 210_000,
            input_bindings: vec![],
        });
        mixed.measured_graph_durations(&mixed_graphs).unwrap();
        mixed
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();
        let mut dec_spec = super::super::tests::spec(64, 32);
        dec_spec.prompt.fill(55);
        let decoder = mixed.admit(dec_spec).unwrap();
        fence_id = 0;
        while mixed.request(decoder).unwrap().phase != RequestPhase::Decode {
            let plan = mixed.plan().unwrap();
            fence_id += 1;
            let fence = Fence(fence_id);
            mixed.commit(&plan, fence).unwrap();
            complete_test_step(&mut mixed, &plan, fence, 0);
        }
        let anchor_before = mixed.stats().checkpoint_anchor_captures;
        let mut shift_spec = super::super::tests::spec(1024, 2);
        shift_spec.prompt = (0..1024).map(|t| (t + 5000) as u32).collect();
        shift_spec.message_boundaries = vec![768];
        let shift_req = mixed.admit(shift_spec).unwrap();
        let mut saw_mixed_256 = false;
        while mixed.request(shift_req).unwrap().generated_tokens < 2 {
            let plan = mixed.plan().unwrap();
            if plan.kind == GraphKind::Mixed {
                saw_mixed_256 = true;
            }
            let dur_ns = match (plan.kind, plan.token_capacity) {
                (GraphKind::Mixed, _) => 210_000,
                (GraphKind::Prefill, 128) => 150_000,
                (GraphKind::Prefill, 512) => 400_000,
                (GraphKind::Decode, _) => 200_000,
                _ => 10_000,
            };
            fence_id += 1;
            let fence = Fence(fence_id);
            mixed.commit(&plan, fence).unwrap();
            complete_test_step(&mut mixed, &plan, fence, dur_ns);
            if saw_mixed_256 && mixed.request(decoder).is_ok() {
                let _ = mixed.cancel(decoder);
            }
        }
        assert!(saw_mixed_256);
        assert_eq!(mixed.stats().checkpoint_anchor_captures - anchor_before, 1);
        let shift_history = mixed.request(shift_req).unwrap().history.clone();
        let id_768 = mixed
            .cache
            .ready_by_prefix(&shift_history.key_at(768).unwrap())
            .expect("Mixed-aligned interior boundary 768 must be published once as Anchor");
        assert_eq!(
            mixed.cache.checkpoint(id_768).unwrap().retention_rank().role,
            RetentionRole::Anchor
        );
        assert!(
            mixed
                .cache
                .ready_by_prefix(&shift_history.key_at(1024).unwrap())
                .is_none(),
            "chunk 3 after Mixed-aligned 768 capture must not publish a second Anchor at 1024"
        );
    }

    #[test]
    fn zero_fraction_partial_prefix_hit_and_preemption_preserve_single_anchor_contract() {
        // (d) Partial prefix hit (baseline_start = 88, raw_anchor = 600, prompt = 1024) on
        // prefill_catalog = [128, 512] makes 88..600..1024 zero-cost (512 + 424 vs 936), so
        // only 600 is an anchor endpoint—never 1024—across selection, promote, and inbound.
        let mut scheduler = super::super::tests::scheduler(2, 128, 16);
        scheduler.prefill_graphs(&[128, 512]).unwrap();
        let mut graphs = super::super::tests::duration_graphs(2);
        graphs.retain(|g| g.kind != GraphKind::Prefill || [128, 512].contains(&g.token_capacity));
        scheduler.measured_graph_durations(&graphs).unwrap();
        measure(&mut scheduler, GraphKind::Prefill, 128, 150_000);
        measure(&mut scheduler, GraphKind::Prefill, 512, 400_000);
        measure(&mut scheduler, GraphKind::Snapshot, 1, 1_000);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();

        let prefix_88 =
            publish_test_checkpoint(&mut scheduler, None, 310, 88, RetentionRole::Endpoint);
        let mut partial_spec = super::super::tests::spec(1024, 2);
        partial_spec.prompt[..88].fill(310);
        for (idx, tok) in partial_spec.prompt[88..].iter_mut().enumerate() {
            *tok = (4000 + idx) as u32;
        }
        partial_spec.message_boundaries = vec![600];
        let partial_req = scheduler.admit(partial_spec.clone()).unwrap();
        assert_eq!(scheduler.request(partial_req).unwrap().prefix, Some(prefix_88));
        assert!(scheduler.is_request_anchor_endpoint(scheduler.request(partial_req).unwrap(), 600));
        assert!(
            !scheduler.is_request_anchor_endpoint(scheduler.request(partial_req).unwrap(), 1024),
            "partial prefix hit making 600 zero-cost must not also treat 1024 as an anchor"
        );
        // Publish a concurrent Endpoint at 1024 after admission and verify commit/promote does
        // not upgrade 1024 to Anchor while prefill captures 600 as Anchor.
        let history_1024 = scheduler.request(partial_req).unwrap().history.clone();
        let snap_1024 = scheduler.reserve_snapshot(0).unwrap();
        let pages_1024 = (0..(1024 / 64 - 88 / 64))
            .map(|_| scheduler.free_pages.pop_first().unwrap())
            .collect();
        let endpoint_1024 = scheduler
            .cache
            .publish_with_retention(
                &history_1024,
                &Publication {
                    parent: Some(prefix_88),
                    consumed_tokens: 1024,
                    tail_pages: pages_1024,
                    snapshot: StateSnapshot {
                        id: snap_1024,
                        consumed_tokens: 1024,
                    },
                    ready_after: Fence(0),
                },
                RetentionRole::Endpoint,
                1,
            )
            .unwrap()
            .id();
        let mut fence_id = 0u64;
        while scheduler.request(partial_req).unwrap().generated_tokens < 2 {
            let plan = scheduler.plan().unwrap();
            let dur_ns = match (plan.kind, plan.token_capacity) {
                (GraphKind::Prefill, 128) => 150_000,
                (GraphKind::Prefill, 512) => 400_000,
                _ => 10_000,
            };
            fence_id += 1;
            let fence = Fence(fence_id);
            scheduler.commit(&plan, fence).unwrap();
            complete_test_step(&mut scheduler, &plan, fence, dur_ns);
        }
        assert_eq!(scheduler.stats().checkpoint_anchor_captures, 1);
        assert_eq!(
            scheduler
                .cache
                .checkpoint(endpoint_1024)
                .unwrap()
                .retention_rank()
                .role,
            RetentionRole::Endpoint,
            "promote_request_anchor must keep 1024 at Endpoint when 600 is the zero-cost anchor"
        );
        let id_600 = scheduler
            .cache
            .ready_by_prefix(&history_1024.key_at(600).unwrap())
            .expect("partial prefix hit must publish 600 as Anchor");
        assert_eq!(
            scheduler.cache.checkpoint(id_600).unwrap().retention_rank().role,
            RetentionRole::Anchor
        );
        scheduler.cancel(partial_req).unwrap();

        // Also check Selene inbound restore at 1024 above resident 128 (raw_anchor = 640,
        // 128..640..1024 = 512 + 384 is zero-cost): inbound 1024 must stay Endpoint.
        let prefix_128 =
            publish_test_checkpoint(&mut scheduler, None, 510, 128, RetentionRole::Endpoint);
        let mut inbound_spec = super::super::tests::spec(1024, 2);
        inbound_spec.prompt[..128].fill(510);
        for (idx, tok) in inbound_spec.prompt[128..].iter_mut().enumerate() {
            *tok = (7000 + idx) as u32;
        }
        inbound_spec.message_boundaries = vec![640];
        let plan_in = scheduler.plan_admission(&inbound_spec).unwrap();
        assert_eq!(plan_in.lookup.checkpoint, Some(prefix_128));
        let key_in = plan_in.history.key_at(1024).unwrap();
        let admitted_in = scheduler
            .admit_planned(
                inbound_spec,
                plan_in,
                Some(InboundRequest {
                    key: key_in,
                    consumed_tokens: 1024,
                    pages: (1024 - 128) / 64,
                }),
            )
            .unwrap();
        assert!(admitted_in.ticket.is_some());
        assert!(scheduler.finish_inbound(key_in, true).unwrap().is_empty());
        let restored_in = scheduler.cache.ready_by_prefix(&key_in).unwrap();
        assert_eq!(
            scheduler
                .cache
                .checkpoint(restored_in)
                .unwrap()
                .retention_rank()
                .role,
            RetentionRole::Endpoint
        );
        scheduler.cancel(admitted_in.handle).unwrap();

        // (e) Preemption/readmission (clear_reservations) preserves the latched zero-budget
        // anchor decision in both fallback (200 -> 1024) and Mixed-aligned (768 -> 768) cases.
        let mut preempt_sched = super::super::tests::scheduler(2, 128, 16);
        preempt_sched.prefill_graphs(&[128, 512]).unwrap();
        preempt_sched.mixed_graphs(&[(2, 1, 256)]).unwrap();
        let mut preempt_graphs = super::super::tests::duration_graphs(2);
        preempt_graphs
            .retain(|g| g.kind != GraphKind::Prefill || [128, 512].contains(&g.token_capacity));
        for g in &mut preempt_graphs {
            g.estimated_duration_ns = match (g.kind, g.token_capacity) {
                (GraphKind::Prefill, 128) => 150_000,
                (GraphKind::Prefill, 512) => 400_000,
                (GraphKind::Decode, _) => 200_000,
                _ => 10_000,
            };
        }
        preempt_graphs.push(crate::execution::GraphDescriptor {
            tuned_bindings: vec![],
            confidence_width: 0,
            draft_tokens: 0,
            packed_token_capacity: 0,
            name: "mixed_b2_p256".into(),
            kind: GraphKind::Mixed,
            sampling_mode: crate::execution::SamplingMode::General,
            handle: 1,
            batch_capacity: 2,
            token_capacity: 1,
            prefill_capacity: 256,
            estimated_duration_ns: 210_000,
            input_bindings: vec![],
        });
        preempt_sched
            .measured_graph_durations(&preempt_graphs)
            .unwrap();
        preempt_sched
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();

        // Subcase (e1): fallback (200 -> 1024) latched on chunk 1 survives clear_reservations()
        // when readmitted onto an intermediate Endpoint checkpoint at 320 (> raw_anchor 200).
        let mut fb_spec = super::super::tests::spec(1024, 2);
        fb_spec.prompt[..320].fill(610);
        for (idx, tok) in fb_spec.prompt[320..].iter_mut().enumerate() {
            *tok = (8000 + idx) as u32;
        }
        fb_spec.message_boundaries = vec![200];
        let fb_first = preempt_sched.admit(fb_spec.clone()).unwrap();
        fence_id = 0;
        while preempt_sched.request(fb_first).unwrap().consumed_tokens < 512 {
            let plan = preempt_sched.plan().unwrap();
            let dur_ns = match (plan.kind, plan.token_capacity) {
                (GraphKind::Mixed, _) => 210_000,
                (GraphKind::Prefill, 128) => 150_000,
                (GraphKind::Prefill, 512) => 400_000,
                (GraphKind::Decode, _) => 200_000,
                _ => 10_000,
            };
            fence_id += 1;
            let fence = Fence(fence_id);
            preempt_sched.commit(&plan, fence).unwrap();
            complete_test_step(&mut preempt_sched, &plan, fence, dur_ns);
        }
        assert!(preempt_sched.request(fb_first).unwrap().consumed_tokens >= 512);
        let saved_fb_accounting = preempt_sched.request(fb_first).unwrap().checkpoint_accounting();
        preempt_sched.cancel(fb_first).unwrap();
        let _mid_320 =
            publish_test_checkpoint(&mut preempt_sched, None, 610, 320, RetentionRole::Endpoint);
        let fb_plan = preempt_sched.plan_admission(&fb_spec).unwrap();
        let fb_readmitted = preempt_sched
            .admit_planned_with_checkpoint_accounting(
                fb_spec,
                fb_plan,
                None,
                Some(saved_fb_accounting),
            )
            .unwrap()
            .handle;
        assert_eq!(
            preempt_sched.request(fb_readmitted).unwrap().consumed_tokens,
            320
        );
        while preempt_sched.request(fb_readmitted).unwrap().generated_tokens < 2 {
            let plan = preempt_sched.plan().unwrap();
            let dur_ns = match (plan.kind, plan.token_capacity) {
                (GraphKind::Mixed, _) => 210_000,
                (GraphKind::Prefill, 128) => 150_000,
                (GraphKind::Prefill, 512) => 400_000,
                (GraphKind::Decode, _) => 200_000,
                _ => 10_000,
            };
            fence_id += 1;
            let fence = Fence(fence_id);
            preempt_sched.commit(&plan, fence).unwrap();
            complete_test_step(&mut preempt_sched, &plan, fence, dur_ns);
        }
        let fb_history = preempt_sched
            .request(fb_readmitted)
            .unwrap()
            .history
            .clone();
        assert!(
            preempt_sched
                .cache
                .ready_by_prefix(&fb_history.key_at(1024).unwrap())
                .is_some(),
            "readmitted request must retain latched (200 -> 1024) fallback across clear_reservations"
        );
        preempt_sched.cancel(fb_readmitted).unwrap();

        // Subcase (e2): Mixed-aligned (768 -> 768) latched on chunk 2 survives clear_reservations()
        // when readmitted onto a child Endpoint checkpoint at 832 (> raw_anchor 768).
        let mut dec_spec = super::super::tests::spec(64, 32);
        dec_spec.prompt.fill(620);
        let dec = preempt_sched.admit(dec_spec).unwrap();
        while preempt_sched.request(dec).unwrap().phase != RequestPhase::Decode {
            let plan = preempt_sched.plan().unwrap();
            fence_id += 1;
            let fence = Fence(fence_id);
            preempt_sched.commit(&plan, fence).unwrap();
            complete_test_step(&mut preempt_sched, &plan, fence, 0);
        }
        let mut mx_spec = super::super::tests::spec(1024, 2);
        for (idx, tok) in mx_spec.prompt.iter_mut().enumerate() {
            *tok = (9500 + idx) as u32;
        }
        mx_spec.message_boundaries = vec![768];
        let mx_first = preempt_sched.admit(mx_spec.clone()).unwrap();
        let mut cancelled_dec = false;
        while preempt_sched.request(mx_first).unwrap().prefix_tokens < 768 {
            let plan = preempt_sched.plan().unwrap();
            let was_mixed = plan.kind == GraphKind::Mixed;
            let dur_ns = match (plan.kind, plan.token_capacity) {
                (GraphKind::Mixed, _) => 210_000,
                (GraphKind::Prefill, 128) => 150_000,
                (GraphKind::Prefill, 512) => 400_000,
                (GraphKind::Decode, _) => 200_000,
                _ => 10_000,
            };
            fence_id += 1;
            let fence = Fence(fence_id);
            preempt_sched.commit(&plan, fence).unwrap();
            complete_test_step(&mut preempt_sched, &plan, fence, dur_ns);
            if was_mixed && !cancelled_dec {
                preempt_sched.cancel(dec).unwrap();
                cancelled_dec = true;
            }
        }
        assert!(cancelled_dec);
        let anchors_after_768 = preempt_sched.stats().checkpoint_anchor_captures;
        let saved_mx_accounting = preempt_sched.request(mx_first).unwrap().checkpoint_accounting();
        let mx_history = preempt_sched.request(mx_first).unwrap().history.clone();
        let id_768 = preempt_sched
            .cache
            .ready_by_prefix(&mx_history.key_at(768).unwrap())
            .unwrap();
        preempt_sched.cancel(mx_first).unwrap();
        let snap_832 = preempt_sched.reserve_snapshot(0).unwrap();
        let page_832 = vec![preempt_sched.free_pages.pop_first().unwrap()];
        let _id_832 = preempt_sched
            .cache
            .publish_with_retention(
                &mx_history,
                &Publication {
                    parent: Some(id_768),
                    consumed_tokens: 832,
                    tail_pages: page_832,
                    snapshot: StateSnapshot {
                        id: snap_832,
                        consumed_tokens: 832,
                    },
                    ready_after: Fence(0),
                },
                RetentionRole::Endpoint,
                1,
            )
            .unwrap()
            .id();
        let mx_plan = preempt_sched.plan_admission(&mx_spec).unwrap();
        let mx_readmitted = preempt_sched
            .admit_planned_with_checkpoint_accounting(
                mx_spec,
                mx_plan,
                None,
                Some(saved_mx_accounting),
            )
            .unwrap()
            .handle;
        assert_eq!(
            preempt_sched.request(mx_readmitted).unwrap().consumed_tokens,
            832
        );
        while preempt_sched.request(mx_readmitted).unwrap().generated_tokens < 2 {
            let plan = preempt_sched.plan().unwrap();
            fence_id += 1;
            let fence = Fence(fence_id);
            preempt_sched.commit(&plan, fence).unwrap();
            complete_test_step(&mut preempt_sched, &plan, fence, 150_000);
        }
        assert_eq!(
            preempt_sched.stats().checkpoint_anchor_captures,
            anchors_after_768,
            "readmitted request must retain latched (768 -> 768) decision without capturing 1024"
        );
        assert!(
            preempt_sched
                .cache
                .ready_by_prefix(&mx_history.key_at(1024).unwrap())
                .is_none()
        );
    }

    #[test]
    fn zero_fraction_skips_optional_candidate_pricing_and_work_budget_skip_counters() {
        let template = super::super::tests::scheduler(1, 128, 16);
        let mut scheduler = RequestScheduler::new(
            [9; 32],
            SchedulerLimits {
                max_sequence_tokens: 262_144,
                prefill_chunk_size: 8192,
                pages: 16_384,
                snapshots: 16,
                ..template.limits
            },
            template.capabilities.clone(),
        )
        .unwrap();
        let mut graphs = super::super::tests::duration_graphs(1);
        graphs.extend(extra_graphs());
        scheduler.measured_graph_durations(&graphs).unwrap();
        linear_costs(&mut scheduler);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();

        let mut spec = super::super::tests::spec(150_000, 1);
        spec.message_boundaries = (150..150_000).step_by(150).collect();
        let handle = scheduler.admit(spec).unwrap();
        STRIDE_RUNS.set(0);
        let (selected, unknown, budget) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        let runs = STRIDE_RUNS.get();
        assert!(!unknown);
        assert!(!budget);
        assert_eq!(selected.cuts.len(), 1);
        assert_eq!(selected.cuts[0].endpoint, 150_000);
        assert!(
            runs <= 4,
            "zero-fraction selection must price only baseline + anchor split, not 999 optional cuts (got {runs} stride runs)"
        );

        // Advance one prefill chunk and commit to verify stats stay at zero work_budget skips.
        let init = scheduler.plan().unwrap();
        scheduler.commit(&init, Fence(1)).unwrap();
        complete_test_step(&mut scheduler, &init, Fence(1), 1_000);
        let chunk = scheduler.plan().unwrap();
        assert!(chunk.kind.is_prefill());
        scheduler.commit(&chunk, Fence(2)).unwrap();
        assert_eq!(scheduler.stats().checkpoint_skip_work_budget, 0);
        assert_eq!(scheduler.stats().checkpoint_skip_unknown_cost, 0);
    }

    #[test]
    fn zero_fraction_grown_prompt_readmission_does_not_split_at_stale_prompt_end() {
        // Reproduces real preemption/readmission where park() appends generated tokens to
        // prompt_tokens (1024 -> 1124) while message_boundaries ([200]) stays unchanged:
        // a latched (200, 1024, 1024) fallback must not split 512..1124 at obsolete 1024.
        let template = super::super::tests::scheduler(2, 128, 16);
        let mut scheduler = RequestScheduler::new(
            [9; 32],
            SchedulerLimits {
                prefill_chunk_size: 1024,
                pages: 128,
                snapshots: 16,
                ..template.limits
            },
            template.capabilities.clone(),
        )
        .unwrap();
        scheduler.prefill_graphs(&[128, 512, 1024]).unwrap();
        let mut graphs = super::super::tests::duration_graphs(2);
        graphs.retain(|g| {
            g.kind != GraphKind::Prefill || [128, 512, 1024].contains(&g.token_capacity)
        });
        if !graphs
            .iter()
            .any(|g| g.kind == GraphKind::Prefill && g.token_capacity == 1024)
        {
            let mut g1024 = graphs
                .iter()
                .find(|g| g.kind == GraphKind::Prefill && g.token_capacity == 512)
                .cloned()
                .unwrap();
            g1024.name = "prefill-1024".to_string();
            g1024.token_capacity = 1024;
            graphs.push(g1024);
        }
        scheduler.measured_graph_durations(&graphs).unwrap();
        measure(&mut scheduler, GraphKind::Prefill, 128, 150_000);
        measure(&mut scheduler, GraphKind::Prefill, 512, 400_000);
        measure(&mut scheduler, GraphKind::Prefill, 1024, 500_000);
        measure(&mut scheduler, GraphKind::Snapshot, 1, 10_000);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();

        let base_prompt: Vec<u32> = (0..1024).map(|i| (8000 + i) as u32).collect();
        let mut initial_spec = super::super::tests::spec(1024, 128);
        initial_spec.prompt = base_prompt.clone();
        initial_spec.message_boundaries = vec![200];
        let handle = scheduler.admit(initial_spec).unwrap();
        let (initial_sel, _, _) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert_eq!(
            initial_sel.budgeted_anchor,
            Some((200, 1024, 1024)),
            "initial zero-budget selection should latch (raw_anchor=200, prompt=1024, chosen=1024)"
        );
        scheduler.cancel(handle).unwrap();

        // Resident prefix at 512 while 1024/1124 checkpoints are absent/evicted.
        let mut prefix_history = PrefixHistory::new([9; 32]);
        prefix_history.append(&base_prompt[..512], &[]).unwrap();
        let snap_512 = scheduler.reserve_snapshot(0).unwrap();
        let pages_512 = (0..(512 / 64))
            .map(|_| scheduler.free_pages.pop_first().unwrap())
            .collect();
        let prefix_512 = scheduler
            .cache
            .publish_with_retention(
                &prefix_history,
                &Publication {
                    parent: None,
                    consumed_tokens: 512,
                    tail_pages: pages_512,
                    snapshot: StateSnapshot {
                        id: snap_512,
                        consumed_tokens: 512,
                    },
                    ready_after: Fence(0),
                },
                RetentionRole::Endpoint,
                1,
            )
            .unwrap()
            .id();

        // Simulate park() readmission after decoding 100 tokens: prompt_tokens grows 1024 -> 1124,
        // message_boundaries stays [200], and CheckpointAccounting carries the old latch across
        // clear_reservations().
        let mut grown_prompt = base_prompt.clone();
        let grown_spec_prompt_1024 = base_prompt;
        grown_prompt.extend((0..100).map(|i| (20_000 + i) as u32));
        let grown_prompt_copy = grown_prompt.clone();
        let mut grown_spec = super::super::tests::spec(1124, 28);
        grown_spec.prompt = grown_prompt;
        grown_spec.message_boundaries = vec![200];
        let plan = scheduler.plan_admission(&grown_spec).unwrap();
        assert_eq!(plan.lookup.checkpoint, Some(prefix_512));
        let readmitted = scheduler
            .admit_planned_with_checkpoint_accounting(
                grown_spec,
                plan,
                None,
                Some(initial_sel.clone()),
            )
            .unwrap()
            .handle;
        assert_eq!(
            scheduler.checkpoint_cut(scheduler.request(readmitted).unwrap()),
            None,
            "grown post-decode prompt must not split 512..1124 at obsolete pre-preemption prompt end 1024"
        );

        let restore = scheduler.plan().unwrap();
        assert_eq!(restore.kind, GraphKind::Restore);
        scheduler.commit(&restore, Fence(1)).unwrap();
        assert_eq!(
            scheduler.checkpoint_cut(scheduler.request(readmitted).unwrap()),
            None,
            "Restore commit must not fabricate a budgeted_anchor latch at 1124 before prefill completes"
        );
        complete_test_step(&mut scheduler, &restore, Fence(1), 10_000);

        let prefill = scheduler.plan().unwrap();
        assert_eq!(prefill.kind, GraphKind::Prefill);
        assert_eq!(prefill.token_capacity, 1024);
        assert_eq!(
            prefill.lanes[0].tokens,
            1124 - 512,
            "512..1124 must finish in a single unsplit Prefill(1024) launch"
        );
        scheduler.commit(&prefill, Fence(2)).unwrap();
        assert!(
            scheduler.request(readmitted).unwrap().checkpoint_capture.is_none(),
            "grown-prompt readmission prefill must not arm a duplicate Anchor capture at mid-generation 1124"
        );
        complete_test_step(&mut scheduler, &prefill, Fence(2), 500_000);
        assert_eq!(scheduler.stats().checkpoint_anchor_captures, 0);
        let grown_history = scheduler.request(readmitted).unwrap().history.clone();
        assert!(
            scheduler
                .cache
                .ready_by_prefix(&grown_history.key_at(1124).unwrap())
                .is_none(),
            "mid-generation preemption point 1124 must not be published as an Anchor"
        );
        scheduler.cancel(readmitted).unwrap();

        // Also cover the normal case where the original fallback Anchor at 1024 is still resident
        // on readmission (prefix = 1024, prompt_tokens = 1124): Restore must refresh 1024 without
        // fabricating a duplicate Anchor at 1124 on the 1024..1124 prefill tail.
        let mut anchor_history = PrefixHistory::new([9; 32]);
        anchor_history.append(&grown_spec_prompt_1024, &[]).unwrap();
        let snap_1024 = scheduler.reserve_snapshot(0).unwrap();
        let pages_1024 = (0..((1024 - 512) / 64))
            .map(|_| scheduler.free_pages.pop_first().unwrap())
            .collect();
        let anchor_1024 = scheduler
            .cache
            .publish_with_retention(
                &anchor_history,
                &Publication {
                    parent: Some(prefix_512),
                    consumed_tokens: 1024,
                    tail_pages: pages_1024,
                    snapshot: StateSnapshot {
                        id: snap_1024,
                        consumed_tokens: 1024,
                    },
                    ready_after: Fence(2),
                },
                RetentionRole::Anchor,
                1,
            )
            .unwrap()
            .id();
        let mut grown_spec_1024 = super::super::tests::spec(1124, 28);
        grown_spec_1024.prompt = grown_prompt_copy;
        grown_spec_1024.message_boundaries = vec![200];
        let plan_1024 = scheduler.plan_admission(&grown_spec_1024).unwrap();
        assert_eq!(plan_1024.lookup.checkpoint, Some(anchor_1024));
        let readmitted_1024 = scheduler
            .admit_planned_with_checkpoint_accounting(
                grown_spec_1024,
                plan_1024,
                None,
                Some(initial_sel),
            )
            .unwrap()
            .handle;
        let restore2 = scheduler.plan().unwrap();
        assert_eq!(restore2.kind, GraphKind::Restore);
        scheduler.commit(&restore2, Fence(3)).unwrap();
        assert_eq!(
            scheduler.checkpoint_cut(scheduler.request(readmitted_1024).unwrap()),
            None,
            "Restore on resident 1024 Anchor must not fabricate a 1124 cut on grown prompt"
        );
        complete_test_step(&mut scheduler, &restore2, Fence(3), 10_000);
        let tail_prefill = scheduler.plan().unwrap();
        assert_eq!(tail_prefill.kind, GraphKind::Prefill);
        assert_eq!(tail_prefill.lanes[0].tokens, 1124 - 1024);
        scheduler.commit(&tail_prefill, Fence(4)).unwrap();
        assert!(
            scheduler
                .request(readmitted_1024)
                .unwrap()
                .checkpoint_capture
                .is_none(),
            "1024..1124 tail prefill must not arm a duplicate Anchor capture at 1124"
        );
        complete_test_step(&mut scheduler, &tail_prefill, Fence(4), 150_000);
        assert_eq!(scheduler.stats().checkpoint_anchor_captures, 0);
        assert!(
            scheduler
                .cache
                .ready_by_prefix(&grown_history.key_at(1124).unwrap())
                .is_none()
        );
        scheduler.cancel(readmitted_1024).unwrap();
    }

    #[test]
    fn zero_fraction_full_prompt_cache_hit_refreshes_anchor_with_system_parent_and_latches() {
        // Covers two fixes for full-prompt GPU cache hits under fraction == 0.0:
        // 1. A cached 1024-token Anchor whose cache parent is a 128-token system-prompt
        //    checkpoint (where 128..640..1024 = 512 + 384 looks zero-cost while 640 is absent)
        //    still refreshes demand_epoch on 1024 instead of returning non-existent 640.
        // 2. promote_request_anchor latches budgeted_anchor on the first step so subsequent
        //    decode steps do zero catalog allocations / interval_prefill_ns calls (STRIDE_RUNS == 0).
        let mut scheduler = super::super::tests::scheduler(2, 128, 16);
        scheduler.prefill_graphs(&[128, 512]).unwrap();
        let mut graphs = super::super::tests::duration_graphs(2);
        graphs.retain(|g| g.kind != GraphKind::Prefill || [128, 512].contains(&g.token_capacity));
        scheduler.measured_graph_durations(&graphs).unwrap();
        measure(&mut scheduler, GraphKind::Prefill, 128, 150_000);
        measure(&mut scheduler, GraphKind::Prefill, 512, 400_000);
        measure(&mut scheduler, GraphKind::Snapshot, 1, 10_000);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();

        let prefix_128 =
            publish_test_checkpoint(&mut scheduler, None, 610, 128, RetentionRole::Endpoint);
        let mut prompt: Vec<u32> = vec![610; 128];
        prompt.extend((128..1024).map(|i| (30_000 + i) as u32));
        let mut history = PrefixHistory::new([9; 32]);
        history.append(&prompt, &[]).unwrap();
        let snap_1024 = scheduler.reserve_snapshot(0).unwrap();
        let pages_1024 = (0..((1024 - 128) / 64))
            .map(|_| scheduler.free_pages.pop_first().unwrap())
            .collect();
        let anchor_1024 = scheduler
            .cache
            .publish_with_retention(
                &history,
                &Publication {
                    parent: Some(prefix_128),
                    consumed_tokens: 1024,
                    tail_pages: pages_1024,
                    snapshot: StateSnapshot {
                        id: snap_1024,
                        consumed_tokens: 1024,
                    },
                    ready_after: Fence(0),
                },
                RetentionRole::Anchor,
                1,
            )
            .unwrap()
            .id();

        let mut spec = super::super::tests::spec(1024, 4);
        spec.prompt = prompt;
        spec.message_boundaries = vec![640];
        let handle = scheduler.admit(spec).unwrap();
        let epoch = scheduler.request(handle).unwrap().checkpoints.demand_epoch;
        assert!(epoch > 1);
        assert_eq!(scheduler.request(handle).unwrap().prefix, Some(anchor_1024));
        assert_eq!(
            scheduler.request_anchor_endpoint(scheduler.request(handle).unwrap()),
            Some(1024),
            "cached Anchor at 1024 must stay the anchor even when its 128-token parent makes 128..640..1024 zero-cost"
        );

        let restore = scheduler.plan().unwrap();
        assert_eq!(restore.kind, GraphKind::Restore);
        scheduler.commit(&restore, Fence(1)).unwrap();
        assert_eq!(
            scheduler
                .cache
                .checkpoint(anchor_1024)
                .unwrap()
                .retention_rank(),
            RetentionRank {
                use_epoch: epoch,
                role: RetentionRole::Anchor,
                consumed_tokens: 1024,
            },
            "Restore commit must refresh demand_epoch on the resident 1024 fallback Anchor"
        );
        assert_eq!(
            scheduler
                .request(handle)
                .unwrap()
                .checkpoints
                .budgeted_anchor,
            Some((640, 1024, 1024)),
            "promote_request_anchor must latch budgeted_anchor on full-prompt cache hits"
        );
        complete_test_step(&mut scheduler, &restore, Fence(1), 10_000);

        // Subsequent Resume and Decode steps must hit the latch in O(1) without calling
        // interval_prefill_ns.
        STRIDE_RUNS.set(0);
        let resume = scheduler.plan().unwrap();
        assert_eq!(resume.kind, GraphKind::Resume);
        scheduler.commit(&resume, Fence(2)).unwrap();
        complete_test_step(&mut scheduler, &resume, Fence(2), 10_000);
        let dec1 = scheduler.plan().unwrap();
        assert_eq!(dec1.kind, GraphKind::Decode);
        scheduler.commit(&dec1, Fence(3)).unwrap();
        assert_eq!(
            STRIDE_RUNS.get(),
            0,
            "latched full-prompt cache hit must not re-price prefill intervals on Resume/Decode steps"
        );
        complete_test_step(&mut scheduler, &dec1, Fence(3), 10_000);
        scheduler.cancel(handle).unwrap();

        // Also directly exercise the pricing-bypass latch on a full-prompt Endpoint cache hit
        // where raw_anchor = 512 (zero-cost from 0, absent from cache) keeps 1024 at Endpoint so
        // the early RetentionRole::Anchor shortcut does not apply: Restore prices once and latches
        // (512, 1024, 512), then subsequent Resume/Decode steps run with STRIDE_RUNS == 0.
        let ep_prompt: Vec<u32> = (0..1024).map(|i| (40_000 + i) as u32).collect();
        let mut ep_history = PrefixHistory::new([9; 32]);
        ep_history.append(&ep_prompt, &[]).unwrap();
        let snap_ep = scheduler.reserve_snapshot(0).unwrap();
        let pages_ep = (0..(1024 / 64))
            .map(|_| scheduler.free_pages.pop_first().unwrap())
            .collect();
        let endpoint_1024 = scheduler
            .cache
            .publish_with_retention(
                &ep_history,
                &Publication {
                    parent: None,
                    consumed_tokens: 1024,
                    tail_pages: pages_ep,
                    snapshot: StateSnapshot {
                        id: snap_ep,
                        consumed_tokens: 1024,
                    },
                    ready_after: Fence(0),
                },
                RetentionRole::Endpoint,
                1,
            )
            .unwrap()
            .id();
        let mut ep_spec = super::super::tests::spec(1024, 4);
        ep_spec.prompt = ep_prompt;
        ep_spec.message_boundaries = vec![512];
        let ep_handle = scheduler.admit(ep_spec).unwrap();
        assert_eq!(scheduler.request(ep_handle).unwrap().prefix, Some(endpoint_1024));
        STRIDE_RUNS.set(0);
        let ep_restore = scheduler.plan().unwrap();
        assert_eq!(ep_restore.kind, GraphKind::Restore);
        scheduler.commit(&ep_restore, Fence(4)).unwrap();
        assert!(
            STRIDE_RUNS.get() > 0,
            "first Restore commit on full-prompt Endpoint hit should price once before latching"
        );
        assert_eq!(
            scheduler
                .cache
                .checkpoint(endpoint_1024)
                .unwrap()
                .retention_rank()
                .role,
            RetentionRole::Endpoint
        );
        assert_eq!(
            scheduler
                .request(ep_handle)
                .unwrap()
                .checkpoints
                .budgeted_anchor,
            Some((512, 1024, 512))
        );
        complete_test_step(&mut scheduler, &ep_restore, Fence(4), 10_000);

        STRIDE_RUNS.set(0);
        let ep_resume = scheduler.plan().unwrap();
        assert_eq!(ep_resume.kind, GraphKind::Resume);
        scheduler.commit(&ep_resume, Fence(5)).unwrap();
        complete_test_step(&mut scheduler, &ep_resume, Fence(5), 10_000);
        let ep_dec = scheduler.plan().unwrap();
        assert_eq!(ep_dec.kind, GraphKind::Decode);
        scheduler.commit(&ep_dec, Fence(6)).unwrap();
        assert_eq!(
            STRIDE_RUNS.get(),
            0,
            "latched full-prompt Endpoint hit must bypass interval_prefill_ns on Resume/Decode steps"
        );
        scheduler.cancel(ep_handle).unwrap();
    }

    #[test]
    fn default_fraction_budgets_interior_anchor_splits_and_preserves_prefix_and_terminal_capture() {
        // SM120-like prefill catalog: fixed weight-read floor makes splitting a 453-token
        // turn at raw_anchor=450 add 18 ms (+62%), while splitting a 32K cold prompt at
        // raw_anchor=31_997 adds 18 ms (+4.0% <= 5%).
        let template = super::super::tests::scheduler(2, 128, 16);
        let mut scheduler = RequestScheduler::new(
            [11; 32],
            SchedulerLimits {
                request_slots: 4,
                max_active: 4,
                max_sequence_tokens: 65_536,
                prefill_chunk_size: 16_384,
                pages: 4096,
                snapshots: 16,
            },
            template.capabilities.clone(),
        )
        .unwrap();
        let caps = [128usize, 512, 1024, 2048, 4096, 8192, 16_384];
        scheduler.prefill_graphs(&caps).unwrap();
        let mut graphs = super::super::tests::duration_graphs(4);
        graphs.retain(|g| g.kind != GraphKind::Prefill || caps.contains(&g.token_capacity));
        for cap in [16_384usize] {
            graphs.push(crate::execution::GraphDescriptor {
                tuned_bindings: vec![],
                confidence_width: 0,
                draft_tokens: 0,
                packed_token_capacity: 0,
                name: format!("prefill{cap}"),
                kind: GraphKind::Prefill,
                sampling_mode: crate::execution::SamplingMode::General,
                handle: 1,
                batch_capacity: 1,
                token_capacity: cap,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
            });
        }
        scheduler.measured_graph_durations(&graphs).unwrap();
        measure(&mut scheduler, GraphKind::Prefill, 128, 18_000_000);
        measure(&mut scheduler, GraphKind::Prefill, 512, 29_000_000);
        measure(&mut scheduler, GraphKind::Prefill, 1024, 39_000_000);
        measure(&mut scheduler, GraphKind::Prefill, 2048, 52_000_000);
        measure(&mut scheduler, GraphKind::Prefill, 4096, 83_000_000);
        measure(&mut scheduler, GraphKind::Prefill, 8192, 135_000_000);
        measure(&mut scheduler, GraphKind::Prefill, 16_384, 225_000_000);
        measure(&mut scheduler, GraphKind::Snapshot, 1, 4_500_000);
        // Default checkpoint_extra_work_fraction is 0.05.
        assert_eq!(scheduler.policy.checkpoint_extra_work_fraction, 0.05);

        // Case 1: 453-token turn with raw_anchor=450 (+18 ms > 1.45 ms) falls back to 453,
        // runs in a single prefill launch, captures 453 as Anchor, and still allows terminal capture.
        let mut short_spec = super::super::tests::spec(453, 8);
        short_spec.prompt = (1..=453u32).collect();
        short_spec.message_boundaries = vec![450];
        let short = scheduler.admit(short_spec.clone()).unwrap();
        let (short_sel, _, _) = scheduler.checkpoint_selection(scheduler.request(short).unwrap());
        assert_eq!(short_sel.cuts.len(), 1);
        assert_eq!(short_sel.cuts[0].endpoint, 453);
        assert_eq!(short_sel.cuts[0].role, RetentionRole::Anchor);
        assert_eq!(short_sel.cuts[0].split_ns, 0);
        assert_eq!(short_sel.reserved_ns, 0);

        let mut fence_id = 0u64;
        let mut prefills = 0usize;
        while scheduler.request(short).unwrap().generated_tokens < 4 {
            let plan = scheduler.plan().unwrap();
            if plan.kind.is_prefill() {
                prefills += 1;
                assert_eq!(plan.lanes[0].tokens, 453);
            }
            fence_id += 1;
            let fence = Fence(fence_id);
            scheduler.commit(&plan, fence).unwrap();
            let dur = match plan.kind {
                GraphKind::Prefill => 29_000_000,
                GraphKind::Snapshot => 4_500_000,
                GraphKind::Decode => 30_000_000,
                _ => 50_000,
            };
            complete_test_step(&mut scheduler, &plan, fence, dur);
        }
        assert_eq!(prefills, 1);
        assert_eq!(scheduler.stats().checkpoint_anchor_captures, 1);
        let short_hist = scheduler.request(short).unwrap().history.clone();
        assert!(scheduler.cache.ready_by_prefix(&short_hist.key_at(450).unwrap()).is_none());
        assert!(scheduler.cache.ready_by_prefix(&short_hist.key_at(453).unwrap()).is_some());
        // Productive decode (3 steps * 30 ms = 90 ms; total allowance = 0.05 * 119 ms = 5.95 ms >= 4.5 ms)
        // funds terminal capture cleanly under default 0.05.
        let terminal_row = scheduler.allocate_terminal_capture(short).unwrap();
        assert!(terminal_row.is_some(), "terminal capture must remain funded under default 0.05");
        scheduler.release_snapshot(terminal_row.unwrap());
        scheduler.cancel(short).unwrap();

        // Turn 2 matching Turn 1's 453-token prompt hits Anchor(453) and latches O(1).
        let turn2 = scheduler.admit(short_spec).unwrap();
        assert_eq!(scheduler.request(turn2).unwrap().admission_reused_tokens, 453);
        let restore = scheduler.plan().unwrap();
        assert_eq!(restore.kind, GraphKind::Restore);
        fence_id += 1;
        scheduler.commit(&restore, Fence(fence_id)).unwrap();
        assert_eq!(
            scheduler.request(turn2).unwrap().checkpoints.budgeted_anchor,
            Some((450, 453, 453))
        );
        complete_test_step(&mut scheduler, &restore, Fence(fence_id), 200_000);
        STRIDE_RUNS.set(0);
        let resume = scheduler.plan().unwrap();
        assert_eq!(resume.kind, GraphKind::Resume);
        fence_id += 1;
        scheduler.commit(&resume, Fence(fence_id)).unwrap();
        assert_eq!(STRIDE_RUNS.get(), 0);
        scheduler.cancel(turn2).unwrap();

        // Case 2: 6,400-token prompt with aligned shared system prefix at 2,048 and unaligned
        // raw_anchor=6,397: 6,397 (+18 ms > 6.75 ms) falls back to 6,400, while aligned earlier
        // message boundary 2,048 (0 split + 4.5 ms copy <= 6.75 ms) is still captured as Message.
        let mut med_spec = super::super::tests::spec(6400, 4);
        med_spec.prompt = (10_000..16_400u32).collect();
        med_spec.message_boundaries = vec![2048, 6397];
        let med = scheduler.admit(med_spec).unwrap();
        let (med_sel, _, _) = scheduler.checkpoint_selection(scheduler.request(med).unwrap());
        let med_cuts: Vec<_> = med_sel.cuts.iter().map(|c| (c.endpoint, c.role)).collect();
        assert_eq!(
            med_cuts,
            vec![(2048, RetentionRole::Message), (6400, RetentionRole::Anchor)],
            "earlier aligned system-prompt cut must survive interior anchor fallback"
        );
        scheduler.cancel(med).unwrap();

        // Case 3: 32,000-token cold prompt (2 * 16,384 = 450 ms, 5% = 22.5 ms) with
        // raw_anchor=31,997 (+18 ms <= 22.5 ms): retains 31,997 as Anchor and accounts its
        // 18 ms split in reserved_ns so total extra work stays within 5%.
        let mut long_spec = super::super::tests::spec(32_000, 4);
        long_spec.prompt = (20_000..52_000u32).collect();
        long_spec.message_boundaries = vec![16_384, 31_997];
        let long = scheduler.admit(long_spec).unwrap();
        let (long_sel, _, _) = scheduler.checkpoint_selection(scheduler.request(long).unwrap());
        assert_eq!(long_sel.initial_prefill_ns, Some(450_000_000));
        let anchor_cut = long_sel
            .cuts
            .iter()
            .find(|c| c.role == RetentionRole::Anchor)
            .unwrap();
        assert_eq!(anchor_cut.endpoint, 31_997);
        assert_eq!(anchor_cut.split_ns, 18_000_000);
        // 16_384 adds 0 split + 4.5 ms copy => 18 ms + 4.5 ms = 22.5 ms == exact 5% budget!
        let endpoints: Vec<_> = long_sel.cuts.iter().map(|c| (c.endpoint, c.role)).collect();
        assert_eq!(
            endpoints,
            vec![(16_384, RetentionRole::Message), (31_997, RetentionRole::Anchor)]
        );
        assert_eq!(long_sel.reserved_ns, 22_500_000);
        scheduler.cancel(long).unwrap();
    }

    #[test]
    fn default_fraction_anchor_guard_revocation_preserves_charged_anchor_split() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.5,
                ..Default::default()
            })
            .unwrap();
        for (tokens, nanos) in [(128, 100), (256, 110), (512, 200)] {
            measure(&mut scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut scheduler, GraphKind::Snapshot, 1, 1);
        // Boundaries [768, 896]: anchor 896 has split_ns=110, message 768 has split_ns=0, copy=1,
        // prompt end 1024 is excluded by setting fraction so only 896+768 fit (allowance=111 -> 0.279).
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.279,
                ..Default::default()
            })
            .unwrap();
        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = vec![768, 896];
        let handle = scheduler.admit(spec).unwrap();
        let (sel, _, _) = scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert_eq!(
            sel.cuts.iter().map(|c| (c.endpoint, c.role, c.split_ns)).collect::<Vec<_>>(),
            vec![(768, RetentionRole::Message, 0), (896, RetentionRole::Anchor, 110)]
        );
        assert_eq!(sel.reserved_ns, 111);

        // Execute through 768 (which commits Message(768), spends copy=1, and reserves anchor_guard).
        let mut fence_id = 0u64;
        while scheduler.request(handle).unwrap().prefix_tokens < 768 {
            let plan = scheduler.plan().unwrap();
            fence_id += 1;
            let fence = Fence(fence_id);
            scheduler.commit(&plan, fence).unwrap();
            complete_test_step(&mut scheduler, &plan, fence, 200);
        }
        assert!(scheduler.request(handle).unwrap().anchor_guard.is_some());
        assert_eq!(scheduler.request(handle).unwrap().checkpoints.extra_spent_ns, 1);
        assert_eq!(scheduler.request(handle).unwrap().checkpoints.reserved_ns, 110);

        // Revoke the anchor guard under memory pressure: the remaining Anchor(896) must keep its
        // charged split_ns=110 rather than re-pricing 768..1024 as 90 ns.
        assert!(scheduler.revoke_unused_anchor_guards());
        assert!(scheduler.request(handle).unwrap().anchor_guard.is_none());
        let (after_revoke, _, _) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert_eq!(
            after_revoke.cuts.iter().map(|c| (c.endpoint, c.role, c.split_ns)).collect::<Vec<_>>(),
            vec![(896, RetentionRole::Anchor, 110)]
        );
        assert_eq!(after_revoke.reserved_ns, 110);

        // Finish prefill through 896: total extra_spent_ns = 1 (copy at 768) + 110 (split at 896).
        let prefill_896 = scheduler.plan().unwrap();
        assert_eq!(prefill_896.kind, GraphKind::Prefill);
        assert_eq!(prefill_896.lanes[0].tokens, 128);
        fence_id += 1;
        scheduler.commit(&prefill_896, Fence(fence_id)).unwrap();
        assert_eq!(scheduler.request(handle).unwrap().checkpoints.extra_spent_ns, 111);
        assert_eq!(scheduler.request(handle).unwrap().checkpoints.reserved_ns, 0);
        scheduler.cancel(handle).unwrap();
    }

    #[test]
    fn default_fraction_c16_short_prompts_skip_interior_anchor_tails_and_reach_full_batch() {
        let template = super::super::tests::scheduler(16, 128, 32);
        let mut scheduler = RequestScheduler::new(
            [12; 32],
            SchedulerLimits {
                request_slots: 16,
                max_active: 16,
                max_sequence_tokens: 8192,
                prefill_chunk_size: 1024,
                pages: 1024,
                snapshots: 32,
            },
            template.capabilities.clone(),
        )
        .unwrap();
        scheduler.prefill_graphs(&[128, 512, 1024]).unwrap();
        let mut graphs = super::super::tests::duration_graphs(16);
        graphs.retain(|g| g.kind != GraphKind::Prefill || [128, 512, 1024].contains(&g.token_capacity));
        for graph in &mut graphs {
            graph.estimated_duration_ns = match (graph.kind, graph.token_capacity) {
                (GraphKind::Prefill, 128) => 18_000_000,
                (GraphKind::Prefill, 512) => 29_000_000,
                (GraphKind::Prefill, 1024) => 39_000_000,
                (GraphKind::Decode, _) => 5_500_000 + (graph.batch_capacity as u64) * 800_000,
                (GraphKind::Speculative, _) => 6_000_000 + (graph.batch_capacity as u64) * 700_000,
                (GraphKind::Snapshot, _) => 300_000,
                (GraphKind::Init, _) => 50_000,
                _ => 500_000,
            };
        }
        scheduler.measured_graph_durations(&graphs).unwrap();
        scheduler.enable_speculation(&[1, 2, 4, 8]).unwrap();
        assert_eq!(scheduler.policy.checkpoint_extra_work_fraction, 0.05);

        let mut handles = Vec::new();
        for i in 0..16usize {
            let prompt_len = 450 + i;
            let mut spec = super::super::tests::spec(prompt_len, 256);
            spec.prompt = (0..prompt_len).map(|t| (i * 1000 + t + 1) as u32).collect();
            spec.message_boundaries = vec![prompt_len - 3];
            handles.push(scheduler.admit(spec).unwrap());
        }

        let mut now_ns = 0u64;
        let mut prefill_launches = 0usize;
        let mut max_decode_batch = 0usize;
        let mut decode_steps = 0usize;
        for step_idx in 1..=500u64 {
            scheduler.advance_to(now_ns).unwrap();
            let Some(plan) = scheduler.plan() else {
                break;
            };
            let dur_ns = plan.estimated_duration_ns();
            if plan.kind.is_prefill() {
                prefill_launches += 1;
            } else if matches!(plan.kind, GraphKind::Decode | GraphKind::Speculative) {
                decode_steps += 1;
                max_decode_batch = max_decode_batch.max(plan.lanes.len());
            }
            let fence = Fence(step_idx);
            scheduler.commit(&plan, fence).unwrap();
            now_ns += dur_ns;
            scheduler.advance_to(now_ns).unwrap();
            complete_test_step(&mut scheduler, &plan, fence, dur_ns);
            if max_decode_batch == 16 && decode_steps >= 4 {
                break;
            }
        }
        assert_eq!(
            prefill_launches, 16,
            "default 0.05 fraction must complete 16 short prompts in 16 single-launch prefills"
        );
        assert_eq!(max_decode_batch, 16);
        assert!(
            scheduler.allocate_terminal_capture(handles[0]).unwrap().is_some(),
            "terminal capture must stay available under default 0.05"
        );
    }

    #[test]
    fn anchor_only_multi_chunk_prefill_preserves_split_cost_and_budget() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        for (tokens, nanos) in [(128, 100), (256, 110), (512, 200)] {
            measure(&mut scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut scheduler, GraphKind::Snapshot, 1, 5);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.28,
                ..Default::default()
            })
            .unwrap();

        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = vec![896];
        let handle = scheduler.admit(spec).unwrap();

        let whole_ns = 400u64;
        let budget = allowance(whole_ns, 0.28);
        assert_eq!(budget, 112);

        let (initial_sel, _, _) = scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert_eq!(
            initial_sel
                .cuts
                .iter()
                .map(|c| (c.endpoint, c.role, c.split_ns))
                .collect::<Vec<_>>(),
            vec![(896, RetentionRole::Anchor, 110)]
        );
        assert_eq!(initial_sel.reserved_ns, 110);
        assert_eq!(initial_sel.extra_spent_ns, 0);

        let mut fence_id = 0u64;
        let mut actual_prefill_ns = 0u64;
        let mut actual_optional_copy_ns = 0u64;
        let mut snapshot_endpoints = Vec::new();
        let mut checked_intermediate_768 = false;

        for _ in 0..32 {
            let req = scheduler.request(handle).unwrap();
            if req.consumed_tokens == 768 && req.phase == RequestPhase::Prefill {
                assert!(req.anchor_guard.is_none());
                assert_eq!(req.checkpoints.extra_spent_ns, 0);
                let (mid_sel, _, _) = scheduler.checkpoint_selection(req);
                assert_eq!(
                    mid_sel
                        .cuts
                        .iter()
                        .map(|c| (c.endpoint, c.role, c.split_ns))
                        .collect::<Vec<_>>(),
                    vec![(896, RetentionRole::Anchor, 110)],
                    "intermediate chunk 512..768 must preserve Anchor(896) split_ns=110 without admitting Endpoint(1024)"
                );
                assert_eq!(mid_sel.reserved_ns, 110);
                checked_intermediate_768 = true;
            }
            let plan = scheduler.plan().unwrap();
            if matches!(plan.kind, GraphKind::Decode | GraphKind::Speculative | GraphKind::Resume) {
                break;
            }
            let dur = match (plan.kind, plan.token_capacity) {
                (GraphKind::Prefill, 128) => {
                    actual_prefill_ns += 100;
                    100
                }
                (GraphKind::Prefill, 256) => {
                    actual_prefill_ns += 110;
                    110
                }
                (GraphKind::Prefill, 512) => {
                    actual_prefill_ns += 200;
                    200
                }
                (GraphKind::Snapshot, 1) => {
                    let ep = scheduler.request(handle).unwrap().consumed_tokens as usize;
                    snapshot_endpoints.push(ep);
                    if ep != 896 {
                        actual_optional_copy_ns += 5;
                    }
                    5
                }
                _ => 1,
            };
            fence_id += 1;
            let fence = Fence(fence_id);
            scheduler.commit(&plan, fence).unwrap();
            complete_test_step(&mut scheduler, &plan, fence, dur);
        }

        assert!(
            checked_intermediate_768,
            "multi-chunk prefill must visit intermediate cursor 768 before Anchor(896)"
        );
        assert_eq!(
            snapshot_endpoints,
            vec![896],
            "Endpoint(1024) must not be erroneously admitted when Anchor(896) already consumes 110 of 112 ns"
        );
        let actual_extra_ns = actual_prefill_ns.saturating_sub(whole_ns) + actual_optional_copy_ns;
        let final_req = scheduler.request(handle).unwrap();
        assert_eq!(actual_extra_ns, 110);
        assert_eq!(
            final_req.checkpoints.extra_spent_ns, actual_extra_ns,
            "recorded extra_spent_ns must equal actual extra GPU work"
        );
        assert!(
            actual_extra_ns <= budget,
            "actual extra GPU work {actual_extra_ns} must stay within allowance {budget}"
        );
        assert_eq!(final_req.checkpoints.reserved_ns, 0);
        scheduler.cancel(handle).unwrap();
    }

    #[test]
    fn zero_split_interior_anchor_retained_when_extra_spent_exceeds_available() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        for (tokens, nanos) in [(128, 100), (256, 110), (512, 200)] {
            measure(&mut scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut scheduler, GraphKind::Snapshot, 1, 50);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.5,
                ..Default::default()
            })
            .unwrap();

        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = vec![256, 512];
        let handle = scheduler.admit(spec).unwrap();

        // Advance through Message(256), spending split_ns=20 + copy_ns=50 = 70 ns.
        let mut fence_id = 0u64;
        while scheduler.request(handle).unwrap().prefix_tokens < 256 {
            let plan = scheduler.plan().unwrap();
            let dur = match (plan.kind, plan.token_capacity) {
                (GraphKind::Prefill, 128) => 100,
                (GraphKind::Prefill, 256) => 110,
                (GraphKind::Prefill, 512) => 200,
                (GraphKind::Snapshot, 1) => 50,
                _ => 1,
            };
            fence_id += 1;
            let fence = Fence(fence_id);
            scheduler.commit(&plan, fence).unwrap();
            complete_test_step(&mut scheduler, &plan, fence, dur);
        }
        assert_eq!(scheduler.request(handle).unwrap().checkpoints.extra_spent_ns, 70);

        // Lower fraction so available (allowance(400, 0.05) = 20) < extra_spent_ns (70), and clear
        // reservations/guard so checkpoint_selection_uncached re-evaluates raw_anchor=512.
        // From start=256 to 1024, whole=256+512=310 and 256..512 + 512..1024 = 110+200 = 310 (split_ns == 0).
        scheduler.policy.checkpoint_extra_work_fraction = 0.05;
        let req_mut = scheduler.request_mut(handle).unwrap();
        req_mut.anchor_guard = None;
        req_mut.checkpoints.clear_reservations();

        let (sel, _, _) = scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert_eq!(
            sel.cuts
                .iter()
                .map(|c| (c.endpoint, c.role, c.split_ns))
                .collect::<Vec<_>>(),
            vec![(512, RetentionRole::Anchor, 0)],
            "zero-cost interior anchor must be retained even when extra_spent_ns > available"
        );
        assert_eq!(sel.reserved_ns, 0);
        assert_eq!(sel.budgeted_anchor, Some((512, 1024, 512)));
        assert_eq!(
            scheduler.request_anchor_endpoint(scheduler.request(handle).unwrap()),
            Some(512)
        );
        scheduler.cancel(handle).unwrap();
    }

    #[test]
    fn request_anchor_endpoint_matches_selection_with_spent_budget_and_no_latch() {
        let mut scheduler = super::super::tests::scheduler(1, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        for (tokens, nanos) in [(128, 100), (256, 110), (512, 200)] {
            measure(&mut scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut scheduler, GraphKind::Snapshot, 1, 5);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.30,
                ..Default::default()
            })
            .unwrap();

        // Prompt 0..1024 with interior boundary 896:
        // whole = 200 + 200 = 400 ns (allowance at 0.30 = 120 ns),
        // split_ns = (200 + 110 + 100) + 100 - 400 = 110 ns.
        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = vec![896];
        let handle = scheduler.admit(spec).unwrap();

        // (a) extra_spent_ns = 20 pushes 20 + 110 = 130 > 120 without a matching latch:
        // both request_anchor_endpoint and checkpoint_selection must fall back to 1024.
        {
            let req = scheduler.request_mut(handle).unwrap();
            req.checkpoints.initial_prefill_ns = Some(400);
            req.checkpoints.extra_spent_ns = 20;
            req.checkpoints.budgeted_anchor = None;
        }
        let req = scheduler.request(handle).unwrap();
        let (sel, _, _) = scheduler.checkpoint_selection(req);
        assert_eq!(sel.cuts[0].endpoint, 1024);
        assert_eq!(scheduler.request_anchor_endpoint(req), Some(1024));

        // (b) Stale latch (mismatched prompt length) with extra_spent_ns > 0 must also agree.
        {
            let req = scheduler.request_mut(handle).unwrap();
            req.checkpoints.budgeted_anchor = Some((896, 960, 896));
        }
        let req = scheduler.request(handle).unwrap();
        let (sel, _, _) = scheduler.checkpoint_selection(req);
        assert_eq!(sel.cuts[0].endpoint, 1024);
        assert_eq!(scheduler.request_anchor_endpoint(req), Some(1024));

        // (c) Smaller initial_prefill_ns = 300 (allowance = 90 < 110) with zero extra_spent_ns:
        // both sites must use initial_prefill_ns rather than whole = 400 and fall back to 1024.
        {
            let req = scheduler.request_mut(handle).unwrap();
            req.checkpoints.initial_prefill_ns = Some(300);
            req.checkpoints.extra_spent_ns = 0;
            req.checkpoints.budgeted_anchor = None;
        }
        let req = scheduler.request(handle).unwrap();
        let (sel, _, _) = scheduler.checkpoint_selection(req);
        assert_eq!(sel.cuts[0].endpoint, 1024);
        assert_eq!(scheduler.request_anchor_endpoint(req), Some(1024));

        // (d) Fitting spent budget (10 + 110 = 120 <= 120) without a latch retains 896 on both.
        {
            let req = scheduler.request_mut(handle).unwrap();
            req.checkpoints.initial_prefill_ns = Some(400);
            req.checkpoints.extra_spent_ns = 10;
            req.checkpoints.budgeted_anchor = None;
        }
        let req = scheduler.request(handle).unwrap();
        let (sel, _, _) = scheduler.checkpoint_selection(req);
        assert_eq!(sel.cuts[0].endpoint, 896);
        assert_eq!(scheduler.request_anchor_endpoint(req), Some(896));
        scheduler.cancel(handle).unwrap();

        // (e) Zero-split interior boundary (512 in 1024, split_ns == 0) remains retained even
        // when extra_spent_ns exceeds allowance and no budgeted_anchor latch exists.
        let mut zero_split_spec = super::super::tests::spec(1024, 3);
        zero_split_spec.message_boundaries = vec![512];
        let zero_handle = scheduler.admit(zero_split_spec).unwrap();
        {
            let req = scheduler.request_mut(zero_handle).unwrap();
            req.checkpoints.initial_prefill_ns = Some(400);
            req.checkpoints.extra_spent_ns = 1_000;
            req.checkpoints.budgeted_anchor = None;
        }
        let zero_req = scheduler.request(zero_handle).unwrap();
        let (zero_sel, _, _) = scheduler.checkpoint_selection(zero_req);
        assert_eq!(zero_sel.cuts[0].endpoint, 512);
        assert_eq!(scheduler.request_anchor_endpoint(zero_req), Some(512));
        scheduler.cancel(zero_handle).unwrap();
    }

    #[test]
    fn preserved_message_anchor_retains_interior_boundary_and_respects_zero_fraction() {
        let mut scheduler = super::super::tests::scheduler(2, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        for (tokens, nanos) in [(128, 100), (256, 110), (512, 200)] {
            measure(&mut scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut scheduler, GraphKind::Snapshot, 1, 5);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.05,
                ..Default::default()
            })
            .unwrap();

        // Prompt 0..1024 with interior boundary 896:
        // whole = 200 + 200 = 400 ns (allowance at 0.05 = 20 ns),
        // split_ns = (200 + 110 + 100) + 100 - 400 = 110 ns > 20 ns.
        let mut spec = super::super::tests::spec(1024, 3);
        spec.message_boundaries = vec![896];
        spec.preserve_message_anchor = true;
        let handle = scheduler.admit(spec).unwrap();

        // Nonzero fraction retains raw_anchor without charging split_ns or setting budgeted_anchor,
        // leaving the full 20 ns extra-work allowance available for the optional Endpoint copy (5 ns).
        let req = scheduler.request(handle).unwrap();
        let (sel, _, _) = scheduler.checkpoint_selection(req);
        assert_eq!(sel.cuts[0].endpoint, 896);
        assert_eq!(sel.cuts[0].role, RetentionRole::Anchor);
        assert_eq!(sel.cuts[0].split_ns, 0);
        assert_eq!(sel.cuts.len(), 2);
        assert_eq!(sel.cuts[1].endpoint, 1024);
        assert_eq!(sel.cuts[1].role, RetentionRole::Endpoint);
        assert_eq!(sel.reserved_ns, 5);
        assert_eq!(sel.budgeted_anchor, None);
        assert_eq!(scheduler.request_anchor_endpoint(req), Some(896));

        // Even with a stale fallback latch and exhausted extra_spent_ns, both paths agree on 896
        // and checkpoint_selection clears budgeted_anchor.
        {
            let req = scheduler.request_mut(handle).unwrap();
            req.checkpoints.extra_spent_ns = 1_000;
            req.checkpoints.budgeted_anchor = Some((896, 1024, 1024));
        }
        let req = scheduler.request(handle).unwrap();
        let (sel, _, _) = scheduler.checkpoint_selection(req);
        assert_eq!(sel.cuts[0].endpoint, 896);
        assert_eq!(sel.cuts[0].split_ns, 0);
        assert_eq!(sel.budgeted_anchor, None);
        assert_eq!(scheduler.request_anchor_endpoint(req), Some(896));

        scheduler.cancel(handle).unwrap();

        // Zero fraction strictly enforces zero-split fallback even when preserve_message_anchor is true.
        let mut zero_scheduler = super::super::tests::scheduler(2, 128, 16);
        zero_scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        for (tokens, nanos) in [(128, 100), (256, 110), (512, 200)] {
            measure(&mut zero_scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut zero_scheduler, GraphKind::Snapshot, 1, 5);
        zero_scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();
        let mut zero_spec = super::super::tests::spec(1024, 3);
        zero_spec.message_boundaries = vec![896];
        zero_spec.preserve_message_anchor = true;
        let zero_handle = zero_scheduler.admit(zero_spec).unwrap();
        let zero_req = zero_scheduler.request(zero_handle).unwrap();
        let (sel, _, _) = zero_scheduler.checkpoint_selection(zero_req);
        assert_eq!(sel.cuts[0].endpoint, 1024);
        assert_eq!(sel.cuts[0].role, RetentionRole::Anchor);
        assert_eq!(zero_scheduler.request_anchor_endpoint(zero_req), Some(1024));
        zero_scheduler.cancel(zero_handle).unwrap();
    }

    #[test]
    fn non_preserved_continuation_with_reused_prefix_still_budgets_interior_anchor() {
        let mut scheduler = super::super::tests::scheduler(2, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        for (tokens, nanos) in [(128, 100), (256, 110), (512, 200)] {
            measure(&mut scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut scheduler, GraphKind::Snapshot, 1, 5);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.05,
                ..Default::default()
            })
            .unwrap();

        // Publish a reusable 512-token prefix checkpoint so Turn 2 enters with admission_reused_tokens == 512.
        let prefix_tokens: Vec<u32> = (0..512).map(|i| (i % 100) as u32 + 1).collect();
        let mut turn1_spec = super::super::tests::spec(512, 3);
        turn1_spec.prompt = prefix_tokens.clone();
        let turn1 = scheduler.admit(turn1_spec).unwrap();
        let mut fence = 1u64;
        while scheduler.request(turn1).unwrap().phase != RequestPhase::Decode {
            let step = scheduler.plan().unwrap();
            scheduler.commit(&step, Fence(fence)).unwrap();
            complete_test_step(&mut scheduler, &step, Fence(fence), 50);
            fence += 1;
        }
        scheduler.cancel(turn1).unwrap();

        // Turn 2 extends the cached 512-token prefix to 1024 tokens with interior boundary 896.
        // Uncached interval 512..1024: whole = 200 ns (allowance at 0.05 = 10 ns),
        // split_ns = (110 + 100) + 100 - 200 = 110 ns > 10 ns.
        let mut turn2_prompt = prefix_tokens;
        turn2_prompt.extend((512..1024).map(|i| (i % 100) as u32 + 1));

        let mut non_preserved = super::super::tests::spec(1024, 3);
        non_preserved.prompt = turn2_prompt.clone();
        non_preserved.message_boundaries = vec![896];
        non_preserved.preserve_message_anchor = false;
        let h_non = scheduler.admit(non_preserved).unwrap();
        let req_non = scheduler.request(h_non).unwrap();
        assert_eq!(req_non.admission_reused_tokens, 512);
        let (sel_non, _, _) = scheduler.checkpoint_selection(req_non);
        assert_eq!(sel_non.cuts[0].endpoint, 1024);
        assert_eq!(scheduler.request_anchor_endpoint(req_non), Some(1024));
        scheduler.cancel(h_non).unwrap();

        let mut preserved = super::super::tests::spec(1024, 3);
        preserved.prompt = turn2_prompt;
        preserved.message_boundaries = vec![896];
        preserved.preserve_message_anchor = true;
        let h_pres = scheduler.admit(preserved).unwrap();
        let req_pres = scheduler.request(h_pres).unwrap();
        assert_eq!(req_pres.admission_reused_tokens, 512);
        let (sel_pres, _, _) = scheduler.checkpoint_selection(req_pres);
        assert_eq!(sel_pres.cuts[0].endpoint, 896);
        assert_eq!(sel_pres.cuts[0].split_ns, 0);
        assert_eq!(scheduler.request_anchor_endpoint(req_pres), Some(896));
        scheduler.cancel(h_pres).unwrap();
    }

    #[test]
    fn sub_page_preserved_reasoning_anchor_is_budgeted_and_preserves_multi_turn_reuse() {
        // `tests::scheduler` uses page_tokens = 64.
        let mut scheduler = super::super::tests::scheduler(2, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        for (tokens, nanos) in [(128, 100), (256, 110), (512, 200)] {
            measure(&mut scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut scheduler, GraphKind::Snapshot, 1, 5);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.05,
                ..Default::default()
            })
            .unwrap();

        // Warm a 512-token shared prefix checkpoint (reused across subsequent turns).
        let base_prefix: Vec<u32> = (0..512).map(|i| (i % 97) as u32 + 1).collect();
        let mut warm = super::super::tests::spec(512, 3);
        warm.prompt = base_prefix.clone();
        let h_warm = scheduler.admit(warm).unwrap();
        let mut fence = 1u64;
        while scheduler.request(h_warm).unwrap().phase != RequestPhase::Decode {
            let step = scheduler.plan().unwrap();
            scheduler.commit(&step, Fence(fence)).unwrap();
            complete_test_step(&mut scheduler, &step, Fence(fence), 50);
            fence += 1;
        }
        scheduler.cancel(h_warm).unwrap();

        // Turn 1: sub-page continuation (+28 tokens before raw_anchor=540 < page_tokens=64,
        // +2 trailing `<think>` tokens to prompt=542). Splitting 512..542 into 512..540 + 540..542
        // costs +100% extra work (> 5% allowance), so it must fall back to a single prefill to 542.
        let mut turn1_prompt = base_prefix.clone();
        turn1_prompt.extend((512..540).map(|i| (i % 89) as u32 + 200));
        turn1_prompt.extend([9901, 9902]);
        let mut turn1_spec = super::super::tests::spec(542, 3);
        turn1_spec.prompt = turn1_prompt.clone();
        turn1_spec.message_boundaries = vec![512, 540];
        turn1_spec.preserve_message_anchor = true;
        let h1 = scheduler.admit(turn1_spec).unwrap();
        let r1 = scheduler.request(h1).unwrap();
        assert_eq!(r1.admission_reused_tokens, 512);
        let (sel1, _, _) = scheduler.checkpoint_selection(r1);
        assert_eq!(sel1.cuts.len(), 1);
        assert_eq!(sel1.cuts[0].endpoint, 542);
        assert_eq!(sel1.cuts[0].role, RetentionRole::Anchor);
        assert_eq!(scheduler.request_anchor_endpoint(r1), Some(542));

        let mut prefill_steps = 0usize;
        while scheduler.request(h1).unwrap().phase != RequestPhase::Decode {
            let step = scheduler.plan().unwrap();
            if step.kind.is_prefill() {
                prefill_steps += 1;
            }
            scheduler.commit(&step, Fence(fence)).unwrap();
            complete_test_step(&mut scheduler, &step, Fence(fence), 50);
            fence += 1;
        }
        assert_eq!(
            prefill_steps, 1,
            "sub-page open-reasoning continuation must complete in one prefill wave"
        );
        scheduler.cancel(h1).unwrap();

        // Exact-prompt follow-up on Turn 1 must hit 542 and refresh the 542 fallback Anchor.
        let mut exact_spec = super::super::tests::spec(542, 3);
        exact_spec.prompt = turn1_prompt;
        exact_spec.message_boundaries = vec![512, 540];
        exact_spec.preserve_message_anchor = true;
        let h_exact = scheduler.admit(exact_spec).unwrap();
        let r_exact = scheduler.request(h_exact).unwrap();
        assert_eq!(r_exact.admission_reused_tokens, 542);
        assert_eq!(scheduler.request_anchor_endpoint(r_exact), Some(542));
        scheduler.promote_request_anchor(h_exact).unwrap();
        scheduler.cancel(h_exact).unwrap();

        // Turn 2 (stripped `<think>`): grows +48 tokens past 512 (raw_anchor=560 < 512+64),
        // still sub-page -> single-shot prefill to 562 without splitting.
        let mut turn2_prompt = base_prefix.clone();
        turn2_prompt.extend((512..560).map(|i| (i % 89) as u32 + 200));
        turn2_prompt.extend([9901, 9902]);
        let mut turn2_spec = super::super::tests::spec(562, 3);
        turn2_spec.prompt = turn2_prompt;
        turn2_spec.message_boundaries = vec![512, 540, 560];
        turn2_spec.preserve_message_anchor = true;
        let h2 = scheduler.admit(turn2_spec).unwrap();
        let r2 = scheduler.request(h2).unwrap();
        assert_eq!(r2.admission_reused_tokens, 512);
        assert_eq!(scheduler.request_anchor_endpoint(r2), Some(562));
        scheduler.cancel(h2).unwrap();

        // Turn 3 (stripped `<think>`): grows +70 tokens past 512 (raw_anchor=582 >= 512+64),
        // crossing one KV page -> must preserve raw_anchor=582 unconditionally so Turn 4 reuses it.
        let mut turn3_prompt = base_prefix.clone();
        turn3_prompt.extend((512..582).map(|i| (i % 89) as u32 + 200));
        turn3_prompt.extend([9901, 9902]);
        let mut turn3_spec = super::super::tests::spec(584, 3);
        turn3_spec.prompt = turn3_prompt;
        turn3_spec.message_boundaries = vec![512, 540, 560, 582];
        turn3_spec.preserve_message_anchor = true;
        let h3 = scheduler.admit(turn3_spec).unwrap();
        let r3 = scheduler.request(h3).unwrap();
        assert_eq!(r3.admission_reused_tokens, 512);
        let (sel3, _, _) = scheduler.checkpoint_selection(r3);
        assert_eq!(sel3.cuts[0].endpoint, 582);
        assert_eq!(sel3.cuts[0].role, RetentionRole::Anchor);
        assert_eq!(scheduler.request_anchor_endpoint(r3), Some(582));
        while scheduler.request(h3).unwrap().phase != RequestPhase::Decode {
            let step = scheduler.plan().unwrap();
            scheduler.commit(&step, Fence(fence)).unwrap();
            complete_test_step(&mut scheduler, &step, Fence(fence), 50);
            fence += 1;
        }
        scheduler.cancel(h3).unwrap();

        // Turn 4 (stripped `<think>`): reuses the published 582-token anchor directly.
        let mut turn4_prompt = base_prefix;
        turn4_prompt.extend((512..582).map(|i| (i % 89) as u32 + 200));
        turn4_prompt.extend((582..600).map(|i| (i % 83) as u32 + 400));
        turn4_prompt.extend([9901, 9902]);
        let mut turn4_spec = super::super::tests::spec(602, 3);
        turn4_spec.prompt = turn4_prompt;
        turn4_spec.message_boundaries = vec![512, 582, 600];
        turn4_spec.preserve_message_anchor = true;
        let h4 = scheduler.admit(turn4_spec).unwrap();
        let r4 = scheduler.request(h4).unwrap();
        assert_eq!(
            r4.admission_reused_tokens, 582,
            "Turn 4 must reuse Turn 3's preserved anchor once cumulative growth crossed page_tokens"
        );
        // 600 - 582 = 18 < 64 -> Turn 4 itself stays single-shot to 602.
        assert_eq!(scheduler.request_anchor_endpoint(r4), Some(602));
        scheduler.cancel(h4).unwrap();
    }

    #[test]
    fn sub_page_anchor_handles_unmeasured_cold_costs_and_multi_chunk_monotonicity() {
        // 1. Cold unmeasured prefill costs (`anchor_split_ns == None`): a sub-page continuation
        //    must still avoid a blind cold split at fraction=0.05, while fraction>=1.0 opts in.
        let mut cold = super::super::tests::scheduler(2, 128, 16);
        cold.prefill_graphs(&[128, 512]).unwrap();
        // Warm 512-token prefix using 512-capacity prefill, leaving 128-capacity unmeasured.
        measure(&mut cold, GraphKind::Prefill, 512, 200);
        measure(&mut cold, GraphKind::Snapshot, 1, 5);
        cold.configure_policy(PolicyConfig {
            checkpoint_extra_work_fraction: 0.05,
            ..Default::default()
        })
        .unwrap();
        let prefix: Vec<u32> = (0..512).map(|i| (i % 97) as u32 + 1).collect();
        let mut warm = super::super::tests::spec(512, 3);
        warm.prompt = prefix.clone();
        let h_warm = cold.admit(warm).unwrap();
        let mut fence = 1u64;
        while cold.request(h_warm).unwrap().phase != RequestPhase::Decode {
            let step = cold.plan().unwrap();
            cold.commit(&step, Fence(fence)).unwrap();
            complete_test_step(&mut cold, &step, Fence(fence), 50);
            fence += 1;
        }
        cold.cancel(h_warm).unwrap();

        let mut short_prompt = prefix.clone();
        short_prompt.extend((512..540).map(|i| (i % 89) as u32 + 300));
        short_prompt.extend([9901, 9902]);
        let mut spec = super::super::tests::spec(542, 3);
        spec.prompt = short_prompt;
        spec.message_boundaries = vec![512, 540];
        spec.preserve_message_anchor = true;
        let h = cold.admit(spec.clone()).unwrap();
        let r = cold.request(h).unwrap();
        assert_eq!(r.admission_reused_tokens, 512);
        let (sel, _, _) = cold.checkpoint_selection(r);
        assert_eq!(
            sel.cuts[0].endpoint, 542,
            "unmeasured cold sub-page continuation must not blindly split at fraction=0.05"
        );
        assert_eq!(cold.request_anchor_endpoint(r), Some(542));
        cold.cancel(h).unwrap();

        let mut cold_hi = super::super::tests::scheduler(2, 128, 16);
        cold_hi.prefill_graphs(&[128, 512]).unwrap();
        measure(&mut cold_hi, GraphKind::Prefill, 512, 200);
        measure(&mut cold_hi, GraphKind::Snapshot, 1, 5);
        cold_hi
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 1.0,
                ..Default::default()
            })
            .unwrap();
        let mut warm_hi = super::super::tests::spec(512, 3);
        warm_hi.prompt = prefix;
        let h_warm_hi = cold_hi.admit(warm_hi).unwrap();
        let mut fence_hi = 1u64;
        while cold_hi.request(h_warm_hi).unwrap().phase != RequestPhase::Decode {
            let step = cold_hi.plan().unwrap();
            cold_hi.commit(&step, Fence(fence_hi)).unwrap();
            complete_test_step(&mut cold_hi, &step, Fence(fence_hi), 50);
            fence_hi += 1;
        }
        cold_hi.cancel(h_warm_hi).unwrap();
        let h_hi = cold_hi.admit(spec).unwrap();
        let r_hi = cold_hi.request(h_hi).unwrap();
        let (sel_hi, _, _) = cold_hi.checkpoint_selection(r_hi);
        assert_eq!(
            sel_hi.cuts[0].endpoint, 540,
            "explicit fraction >= 1.0 must retain sub-page anchor even before cost measurement"
        );
        cold_hi.cancel(h_hi).unwrap();

        // 2. Multi-chunk cold prefill monotonicity: a 552-token cold prompt with raw_anchor=550
        //    has baseline_start=0 (550 - 0 >= 64). After chunk 1 advances consumed_tokens to 512,
        //    remaining distance 550 - 512 = 38 < 64 must NOT drop the preserved anchor mid-prefill.
        let mut multi = super::super::tests::scheduler(2, 128, 16);
        multi.prefill_graphs(&[128, 256, 512]).unwrap();
        for (tokens, nanos) in [(128, 100), (256, 110), (512, 200)] {
            measure(&mut multi, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut multi, GraphKind::Snapshot, 1, 5);
        multi
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.05,
                ..Default::default()
            })
            .unwrap();
        let mut long_spec = super::super::tests::spec(552, 3);
        long_spec.message_boundaries = vec![550];
        long_spec.preserve_message_anchor = true;
        let h_long = multi.admit(long_spec).unwrap();
        let mut f = 1u64;
        // Run Init + first 512-token prefill chunk.
        let init = multi.plan().unwrap();
        assert_eq!(init.kind, GraphKind::Init);
        multi.commit(&init, Fence(f)).unwrap();
        complete_test_step(&mut multi, &init, Fence(f), 50);
        f += 1;
        let chunk1 = multi.plan().unwrap();
        assert_eq!(chunk1.kind, GraphKind::Prefill);
        assert_eq!(chunk1.lanes[0].tokens, 512);
        multi.commit(&chunk1, Fence(f)).unwrap();
        complete_test_step(&mut multi, &chunk1, Fence(f), 200);
        let r_mid = multi.request(h_long).unwrap();
        assert_eq!(r_mid.consumed_tokens, 512);
        let (sel_mid, _, _) = multi.checkpoint_selection(r_mid);
        assert_eq!(
            sel_mid.cuts[0].endpoint, 550,
            "multi-chunk prefill must keep raw_anchor=550 even after consumed_tokens reaches 512"
        );
        assert_eq!(multi.request_anchor_endpoint(r_mid), Some(550));
        multi.cancel(h_long).unwrap();
    }

    #[test]
    fn measured_snapshot_cost_retains_terminal_captures_after_long_decode_or_idle() {
        let mut scheduler = super::super::tests::scheduler(2, 128, 4);
        linear_costs(&mut scheduler);
        measure(&mut scheduler, GraphKind::Snapshot, 1, 100_000);

        // Advance past estimate_ttl_ns (e.g. >30 s decode or inter-turn pause).
        let ttl = scheduler.policy.estimate_ttl_ns;
        scheduler.advance_to(ttl).unwrap();
        assert_eq!(
            scheduler.costs.measured_duration(GraphKind::Snapshot, 1),
            Some(100_000)
        );

        // Work-budget check still enforces retained cost (allowance = 51_200 < 100_000).
        let h_small = scheduler.admit(super::super::tests::spec(1024, 3)).unwrap();
        scheduler.request_mut(h_small).unwrap().consumed_tokens = 1027;
        assert_eq!(scheduler.allocate_terminal_capture(h_small).unwrap(), None);
        assert_eq!(scheduler.stats().checkpoint_skip_work_budget, 1);
        assert_eq!(scheduler.stats().checkpoint_skip_unknown_cost, 0);

        // Requests fitting the retained-cost budget allocate terminal captures without
        // unknown_cost skips even after TTL expiry.
        let h_long = scheduler.admit(super::super::tests::spec(512, 16)).unwrap();
        {
            let req = scheduler.request_mut(h_long).unwrap();
            req.consumed_tokens = 528;
            req.checkpoints.productive_decode_ns = 35_000_000_000;
        }
        let row = scheduler
            .allocate_terminal_capture(h_long)
            .unwrap()
            .expect("retained snapshot cost must allow terminal capture after long decode");
        assert_eq!(scheduler.request(h_long).unwrap().checkpoint_copy_ns, 100_000);
        assert_eq!(scheduler.stats().checkpoint_skip_unknown_cost, 0);
        scheduler.release_snapshot(row);
        scheduler.cancel(h_small).unwrap();
        scheduler.cancel(h_long).unwrap();
    }

    fn clear_snapshot_costs(scheduler: &mut RequestScheduler) {
        for batch in scheduler.costs.batches(GraphKind::Snapshot).to_vec() {
            scheduler.costs.set_measured(
                &ScheduledStep {
                    draft_tokens: 0,
                    kind: GraphKind::Snapshot,
                    batch_capacity: batch,
                    token_capacity: 1,
                    packed_token_capacity: 0,
                    mixed: None,
                    lanes: vec![],
                    requires_feedback: false,
                },
                0,
            );
        }
    }

    #[test]
    fn unmeasured_snapshot_cost_allows_one_inflight_terminal_discovery_and_recovers_on_cancel() {
        let mut scheduler = super::super::tests::scheduler(3, 128, 3);
        linear_costs(&mut scheduler);
        // Simulate a warm restart whose restored anchor covers the prompt while no
        // Snapshot has been observed yet (`nanos == 0`).
        clear_snapshot_costs(&mut scheduler);
        assert_eq!(scheduler.costs.measured_duration(GraphKind::Snapshot, 1), None);

        let anchor = publish_test_checkpoint(&mut scheduler, None, 7, 512, RetentionRole::Anchor);
        let mut spec = super::super::tests::spec(512, 16);
        spec.prompt.fill(7);
        spec.message_boundaries = vec![512];
        let h1 = scheduler.admit(spec.clone()).unwrap();
        let h2 = scheduler.admit(spec).unwrap();
        for h in [h1, h2] {
            let req = scheduler.request_mut(h).unwrap();
            assert_eq!(req.prefix, Some(anchor));
            req.consumed_tokens = 528;
            req.checkpoints.productive_decode_ns = 10_000_000;
        }

        // Storage refusal must not claim the single in-flight discovery slot.
        let held1 = scheduler.reserve_snapshot(0).unwrap();
        let held2 = scheduler.reserve_snapshot(0).unwrap();
        assert_eq!(scheduler.allocate_terminal_capture(h1).unwrap(), None);
        assert_eq!(scheduler.stats().checkpoint_skip_storage, 1);
        assert_eq!(scheduler.stats().checkpoint_skip_unknown_cost, 0);
        scheduler.release_snapshot(held1);
        scheduler.release_snapshot(held2);

        // First eligible terminal capture claims discovery; concurrent second skips.
        let row1 = scheduler
            .allocate_terminal_capture(h1)
            .unwrap()
            .expect("first unmeasured terminal capture must run cold discovery");
        assert_eq!(scheduler.request(h1).unwrap().checkpoint_copy_ns, 0);
        assert_eq!(scheduler.allocate_terminal_capture(h2).unwrap(), None);
        assert_eq!(scheduler.stats().checkpoint_skip_unknown_cost, 1);

        // Cancelling the in-flight discovery request immediately frees discovery for h2.
        scheduler.release_snapshot(row1);
        scheduler.cancel(h1).unwrap();
        let row2 = scheduler
            .allocate_terminal_capture(h2)
            .unwrap()
            .expect("cancelling discovery request must immediately release discovery slot");
        scheduler.release_snapshot(row2);
        scheduler.cancel(h2).unwrap();

        // Zero extra-work fraction must never discover unmeasured snapshot cost.
        let mut zero = super::super::tests::scheduler(1, 128, 4);
        zero.configure_policy(PolicyConfig {
            checkpoint_extra_work_fraction: 0.0,
            ..Default::default()
        })
        .unwrap();
        linear_costs(&mut zero);
        clear_snapshot_costs(&mut zero);
        let h_zero = zero.admit(super::super::tests::spec(512, 16)).unwrap();
        {
            let req = zero.request_mut(h_zero).unwrap();
            req.consumed_tokens = 528;
            req.checkpoints.productive_decode_ns = 10_000_000;
        }
        assert_eq!(zero.allocate_terminal_capture(h_zero).unwrap(), None);
        assert_eq!(zero.stats().checkpoint_skip_unknown_cost, 1);
        zero.cancel(h_zero).unwrap();
    }

    #[test]
    fn terminal_snapshot_discovery_end_to_end_plan_commit_complete_unblocks_subsequent_captures() {
        let mut scheduler = super::super::tests::scheduler(2, 128, 8);
        linear_costs(&mut scheduler);
        // Simulate a warm restart: Anchor checkpoint is already resident, Snapshot is unmeasured.
        clear_snapshot_costs(&mut scheduler);
        assert_eq!(scheduler.costs.measured_duration(GraphKind::Snapshot, 1), None);

        let anchor = publish_test_checkpoint(&mut scheduler, None, 11, 512, RetentionRole::Anchor);
        let mut spec = super::super::tests::spec(512, 2);
        spec.prompt.fill(11);
        spec.message_boundaries = vec![512];
        let h1 = scheduler.admit(spec).unwrap();
        assert_eq!(scheduler.request(h1).unwrap().prefix, Some(anchor));

        // Drive h1 end-to-end through Restore -> Resume -> Decode -> terminal Snapshot -> Finish.
        let mut saw_snapshot = false;
        let mut fence = 1u64;
        for _ in 0..16 {
            if scheduler.request(h1).unwrap().phase == RequestPhase::Finishing {
                break;
            }
            let step = scheduler.plan().expect("scheduler must produce a step");
            if step.kind == GraphKind::Snapshot {
                saw_snapshot = true;
            }
            scheduler.commit(&step, Fence(fence)).unwrap();
            complete_test_step(&mut scheduler, &step, Fence(fence), 25_000);
            fence += 1;
        }
        assert!(
            saw_snapshot,
            "warm-restart request hitting cached anchor must execute terminal discovery Snapshot"
        );
        assert_eq!(
            scheduler.costs.measured_duration(GraphKind::Snapshot, 1),
            Some(25_000)
        );
        assert_eq!(scheduler.stats().checkpoint_endpoint_captures, 1);
        assert!(scheduler.finish(h1).unwrap().is_some());

        // Subsequent request with multiple messages now sees measured Snapshot cost and
        // enables prefill Message extras without any manual measure(...) call.
        let mut follow_spec = super::super::tests::spec(1024, 3);
        follow_spec.message_boundaries = vec![128, 256, 512, 896];
        let h2 = scheduler.admit(follow_spec).unwrap();
        let (selected, unknown, _) =
            scheduler.checkpoint_selection(scheduler.request(h2).unwrap());
        assert!(!unknown);
        assert!(
            selected.cuts.len() > 1,
            "observed Snapshot cost must immediately unblock prefill extras"
        );
        scheduler.cancel(h2).unwrap();
    }

    #[test]
    fn admission_prefill_delta_estimator_prices_remaining_plans_read_only() {
        let mut scheduler = super::super::tests::scheduler(2, 256, 8);
        let caps = scheduler.prefill_catalog.clone();
        assert!(!caps.is_empty());
        // Clear startup fixture measurements to verify cold (unmeasured) behavior returns None.
        for &cap in &caps {
            measure(&mut scheduler, GraphKind::Prefill, cap, 0);
        }
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(1024, 0, 512, false, &[], &[]),
            None
        );

        let min_cap = caps[0];
        let max_cap = *caps.last().unwrap();
        for &cap in &caps {
            measure(
                &mut scheduler,
                GraphKind::Prefill,
                cap,
                2_000_000 + cap as u64 * 10_000,
            );
        }

        // Invalid or empty delta returns None without mutating scheduler state.
        for (resident, candidate) in [(512, 512), (600, 512), (0, 1025)] {
            assert_eq!(
                scheduler.estimate_prefill_delta_ns(1024, resident, candidate, false, &[], &[]),
                None
            );
        }
        assert_eq!(scheduler.stats().active_requests, 0);

        // Same-chunk partial tail: both [0, min_cap) and [min_cap / 2, min_cap) fit in one
        // min_cap constant-cost chunk -> exact Some(0) savings (not None).
        if min_cap >= 4 {
            assert_eq!(
                scheduler.estimate_prefill_delta_ns(min_cap, 0, min_cap / 2, false, &[], &[]),
                Some(0)
            );
        }

        // Full-prompt hit saves the full remaining prefill plan from resident_start.
        let full_prompt = max_cap * 3;
        let one_chunk_cost = 2_000_000 + max_cap as u64 * 10_000;
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(full_prompt, 0, full_prompt, false, &[], &[]),
            Some(3 * one_chunk_cost)
        );
        // Partial hit saves the difference between [0, 3*max_cap) and [max_cap, 3*max_cap).
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(full_prompt, 0, max_cap, false, &[], &[]),
            Some(one_chunk_cost)
        );

        // Atomic span forces a split before the span when starting from 0, but not when
        // starting right at the span start.
        if max_cap >= 128 {
            let span_start = max_cap / 2;
            let span_end = max_cap + max_cap / 4;
            let prompt = max_cap * 2;
            let with_span = scheduler
                .estimate_prefill_delta_ns(
                    prompt,
                    0,
                    span_start,
                    false,
                    &[span_start..span_end],
                    &[],
                )
                .unwrap();
            let without_span = scheduler
                .estimate_prefill_delta_ns(prompt, 0, span_start, false, &[], &[])
                .unwrap();
            assert!(
                with_span >= without_span,
                "crossing an atomic span cannot make starting at span_start save less ({with_span} < {without_span})"
            );
        }

        // Context-depth slope: restoring a deeper prefix saves strictly more than an equal-width
        // prefix at depth 0 when PrefillPredictor has positive theta[2].
        for &cap in &caps {
            let full_0 = 2_000_000 + cap as u64 * 20_000;
            let quarter_0 = 2_000_000 + (cap / 4).max(1) as u64 * 20_000;
            let full_64k = full_0 + cap as u64 * 10_000;
            observe_prefill(&mut scheduler, cap, cap, 0, full_0);
            observe_prefill(&mut scheduler, cap, (cap / 4).max(1), 0, quarter_0);
            observe_prefill(&mut scheduler, cap, cap, 65_536, full_64k);
        }
        let shallow_delta = scheduler
            .estimate_prefill_delta_ns(max_cap * 4, 0, max_cap, false, &[], &[])
            .unwrap();
        let deep_delta = scheduler
            .estimate_prefill_delta_ns(
                65_536 + max_cap * 4,
                65_536,
                65_536 + max_cap,
                false,
                &[],
                &[],
            )
            .unwrap();
        assert!(
            deep_delta > shallow_delta,
            "deep context delta ({deep_delta} ns) must exceed shallow delta ({shallow_delta} ns)"
        );
        assert_eq!(scheduler.stats().active_requests, 0);
    }

    #[test]
    fn admission_prefill_delta_estimator_prices_terminal_and_scored_variants() {
        let caps = [128usize, 256, 512];
        let max_cap = *caps.last().unwrap();
        let mut scheduler = scheduler_with_prefill_variant(GraphKind::TerminalPrefill, &caps);
        for &cap in &caps {
            measure(&mut scheduler, GraphKind::Prefill, cap, 10_000_000);
            measure(&mut scheduler, GraphKind::TerminalPrefill, cap, 25_000_000);
        }
        // Full-prompt hit avoids the terminal prefill (25 ms), whereas stopping at max_cap
        // still runs the terminal prefill (25 ms) and only saves the non-terminal chunk (10 ms).
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(max_cap * 2, 0, max_cap * 2, false, &[], &[]),
            Some(35_000_000)
        );
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(max_cap * 2, 0, max_cap, false, &[], &[]),
            Some(10_000_000)
        );

        // Scored prefill uses ScoredPrefill catalog independently.
        let mut scored = scheduler_with_prefill_variant(GraphKind::ScoredPrefill, &caps);
        assert_eq!(
            scored.estimate_prefill_delta_ns(max_cap * 2, 0, max_cap, true, &[], &[]),
            None
        );
        for &cap in &caps {
            measure(&mut scored, GraphKind::ScoredPrefill, cap, 15_000_000);
        }
        assert_eq!(
            scored.estimate_prefill_delta_ns(max_cap * 2, 0, max_cap, true, &[], &[]),
            Some(15_000_000)
        );
    }

    #[test]
    fn admission_prefill_delta_estimator_honors_conditioned_window_ends() {
        let mut scheduler = super::super::tests::scheduler(2, 256, 8);
        scheduler.capabilities.vision.features_per_request = 100;
        scheduler.prefill_graphs(&[512]).unwrap();
        measure(&mut scheduler, GraphKind::Prefill, 512, 10_000_000);

        // Two images whose combined features (60 + 60 = 120) exceed features_per_request (100),
        // even though the entire 400-token prompt fits in a single 512-token prefill graph.
        let images = [
            ConditionedInput {
                token_span: 50..120,
                feature_range: 0..60,
                patches: 240,
            },
            ConditionedInput {
                token_span: 200..270,
                feature_range: 60..120,
                patches: 240,
            },
        ];
        assert_eq!(scheduler.conditioned_window_ends(400, 0, &images), vec![200, 400]);
        assert_eq!(scheduler.conditioned_window_ends(400, 40, &images), vec![200, 400]);
        assert_eq!(scheduler.conditioned_window_ends(400, 150, &images), vec![400]);

        // Restoring past the first image eliminates the forced split before token 200:
        // [0, 400) requires 2 chunks (20 ms), while [150, 400) fits in 1 chunk (10 ms).
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(400, 0, 150, false, &[], &[]),
            Some(0)
        );
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(400, 0, 150, false, &[], &images),
            Some(10_000_000)
        );
        // Restoring before the first image still hits the split at token 200 -> 0 ns saved.
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(400, 0, 40, false, &[], &images),
            Some(0)
        );
        // Full-prompt hit avoids both conditioned windows (20 ms, not 10 ms).
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(400, 0, 400, false, &[], &images),
            Some(20_000_000)
        );
    }

    #[test]
    fn admission_prefill_delta_estimator_prices_intermediate_conditioned_window_as_terminal() {
        let mut scheduler = scheduler_with_prefill_variant(GraphKind::TerminalPrefill, &[512]);
        scheduler.capabilities.vision.features_per_request = 100;
        measure(&mut scheduler, GraphKind::Prefill, 512, 10_000_000);
        measure(&mut scheduler, GraphKind::TerminalPrefill, 512, 50_000_000);

        let images = [
            ConditionedInput {
                token_span: 50..120,
                feature_range: 0..60,
                patches: 240,
            },
            ConditionedInput {
                token_span: 200..270,
                feature_range: 60..120,
                patches: 240,
            },
        ];
        assert_eq!(scheduler.conditioned_window_ends(400, 0, &images), vec![200, 400]);
        assert_eq!(scheduler.conditioned_window_ends(400, 150, &images), vec![400]);

        // Dispatch runs TerminalPrefill (50 ms) at the end of EVERY conditioned window
        // (both token 200 and token 400). Restoring past the first image removes a 50 ms
        // terminal chunk, not a 10 ms non-terminal chunk.
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(400, 0, 150, false, &[], &images),
            Some(50_000_000)
        );
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(400, 0, 40, false, &[], &images),
            Some(0)
        );
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(400, 0, 400, false, &[], &images),
            Some(100_000_000)
        );

        // Multi-chunk intermediate window: the stride fast path must stop strictly before
        // the intermediate window end (1024) so the final chunk [512, 1024) prices as
        // TerminalPrefill (50 ms) rather than non-terminal Prefill (10 ms).
        let multi_chunk_images = [
            ConditionedInput {
                token_span: 50..120,
                feature_range: 0..60,
                patches: 240,
            },
            ConditionedInput {
                token_span: 1024..1094,
                feature_range: 60..120,
                patches: 240,
            },
        ];
        assert_eq!(
            scheduler.conditioned_window_ends(1400, 0, &multi_chunk_images),
            vec![1024, 1400]
        );
        // [0, 1400) = Prefill(0..512 = 10ms) + TerminalPrefill(512..1024 = 50ms)
        //           + TerminalPrefill(1024..1400 = 50ms) = 110ms.
        // [1024, 1400) = TerminalPrefill(1024..1400 = 50ms).
        // Delta = 60ms (not 20ms).
        assert_eq!(
            scheduler.estimate_prefill_delta_ns(1400, 0, 1024, false, &[], &multi_chunk_images),
            Some(60_000_000)
        );
    }

    #[test]
    fn unconsumed_checkpoint_capture_refunds_reserved_copy_ns_on_complete() {
        let mut scheduler = crate::scheduler::tests::scheduler(2, 64, 16);
        let mut spec = crate::scheduler::tests::spec(128, 16);
        spec.message_boundaries = vec![64];
        let handle = scheduler.admit(spec).unwrap();
        let init = scheduler.plan().unwrap();
        assert_eq!(init.kind, GraphKind::Init);
        scheduler.commit(&init, Fence(1)).unwrap();
        let mut init_records = vec![CompletionRecord::default(); 2];
        init_records[handle.slot as usize] = CompletionRecord {
            generation: handle.generation as i64,
            submission_sequence: 1,
            consumed_tokens: 0,
            generated_tokens: 0,
            token_id: -1,
            status: 1,
            ..Default::default()
        };
        scheduler.complete(Fence(1), &init_records, Default::default()).unwrap();

        let prefill = scheduler.plan().unwrap();
        assert!(prefill.kind.is_prefill());
        scheduler.commit(&prefill, Fence(2)).unwrap();

        // Arm a checkpoint capture with an explicit copy_ns reservation and an endpoint that
        // will not match the completed prefill (simulating an unconsumed capture dropped at
        // completion time, e.g. on partial/errored or conditioned-window completion).
        let free_before = scheduler.free_snapshots.len();
        let snapshot = scheduler.free_snapshots.pop_first().unwrap();
        let copy_ns = 7_500_000;
        {
            let req = scheduler.request_mut(handle).unwrap();
            req.checkpoints.reserved_ns = copy_ns;
            req.checkpoint_capture = Some(ArmedCapture {
                snapshot,
                endpoint: 9999,
                role: RetentionRole::Message,
                copy_ns,
                fence: Fence(2),
            });
        }
        let lane = &prefill.lanes[0];
        let mut prefill_records = vec![CompletionRecord::default(); 2];
        prefill_records[handle.slot as usize] = CompletionRecord {
            generation: handle.generation as i64,
            submission_sequence: 2,
            consumed_tokens: (lane.start_position + lane.tokens as u64) as i64,
            generated_tokens: 0,
            token_id: -1,
            status: 1,
            ..Default::default()
        };
        scheduler.complete(Fence(2), &prefill_records, Default::default()).unwrap();

        let req = scheduler.request(handle).unwrap();
        assert!(req.checkpoint_capture.is_none());
        assert_eq!(
            req.checkpoints.reserved_ns, 0,
            "dropping an unconsumed checkpoint_capture must refund its reserved copy_ns"
        );
        assert_eq!(scheduler.free_snapshots.len(), free_before);
    }

    #[test]
    fn packed_prefill_measurement_prices_prompt_endpoint_and_terminal_captures_without_solo_prefill() {
        let mut scheduler = super::super::tests::scheduler(2, 128, 16);
        let caps = [128usize, 256, 512];
        scheduler.prefill_graphs(&caps).unwrap();
        scheduler.terminal_prefill_graphs(&caps).unwrap();
        let mut graphs = super::super::tests::duration_graphs(2);
        let template = graphs
            .iter()
            .find(|g| g.kind == GraphKind::Prefill)
            .cloned()
            .unwrap();
        for &cap in &caps {
            let mut tg = template.clone();
            tg.name = format!("terminal-prefill-{cap}");
            tg.kind = GraphKind::TerminalPrefill;
            tg.batch_capacity = 1;
            tg.token_capacity = cap;
            tg.packed_token_capacity = 0;
            graphs.push(tg);
        }
        let mut packed = template;
        packed.name = "terminal-packed-prefill-b64-p512".to_owned();
        packed.kind = GraphKind::TerminalPrefill;
        packed.batch_capacity = 64;
        packed.token_capacity = 512;
        packed.packed_token_capacity = 512;
        graphs.push(packed);
        scheduler.graph_durations(&graphs).unwrap();
        // Measure ONLY packed TerminalPrefill(B=64, P=512) and Snapshot(1); every solo
        // batch=1 Prefill and TerminalPrefill entry remains unmeasured (0 ns).
        scheduler.costs.set_measured(
            &ScheduledStep {
                draft_tokens: 0,
                kind: GraphKind::TerminalPrefill,
                batch_capacity: 64,
                token_capacity: 512,
                packed_token_capacity: 512,
                mixed: None,
                lanes: vec![],
                requires_feedback: false,
            },
            160_000_000,
        );
        measure(&mut scheduler, GraphKind::Snapshot, 1, 200_000);
        assert!(scheduler.costs.prefill_predictor(GraphKind::Prefill, 128).is_none());
        assert!(scheduler.costs.prefill_predictor(GraphKind::TerminalPrefill, 512).is_none());

        let mut spec = super::super::tests::spec(1500, 16);
        spec.message_boundaries = vec![1024];
        let handle = scheduler.admit(spec).unwrap();
        let (selected, unknown, budget) =
            scheduler.checkpoint_selection(scheduler.request(handle).unwrap());
        assert!(!unknown, "packed prefill measurement must eliminate unknown_cost skips");
        assert!(!budget);
        assert!(selected.initial_prefill_ns.is_some());
        assert!(
            selected
                .cuts
                .iter()
                .any(|cut| cut.endpoint == 1500 && cut.role == RetentionRole::Endpoint),
            "exact prompt Endpoint must be scheduled when packed prefill is measured: {:?}",
            selected.cuts
        );

        // Terminal EOS capture must also succeed with 0 unknown_cost skips.
        {
            let req = scheduler.request_mut(handle).unwrap();
            req.consumed_tokens = 1516;
            req.checkpoints.productive_decode_ns = 20_000_000;
        }
        let terminal_snap = scheduler
            .allocate_terminal_capture(handle)
            .unwrap()
            .expect("terminal EOS capture must succeed after packed prefill measurement");
        assert_eq!(scheduler.stats().checkpoint_skip_unknown_cost, 0);
        scheduler.release_snapshot(terminal_snap);
    }

    #[test]
    fn solo_sibling_precedes_packed_prefill_predictor_for_both_prefill_and_terminal() {
        let make_dual_scheduler = || {
            let mut scheduler = super::super::tests::scheduler(2, 128, 16);
            let caps = [256usize, 512];
            scheduler.prefill_graphs(&caps).unwrap();
            scheduler.terminal_prefill_graphs(&caps).unwrap();
            let mut graphs = super::super::tests::duration_graphs(2);
            let template = graphs
                .iter()
                .find(|g| g.kind == GraphKind::Prefill)
                .cloned()
                .unwrap();
            for &cap in &caps {
                let mut tg = template.clone();
                tg.name = format!("terminal-prefill-{cap}");
                tg.kind = GraphKind::TerminalPrefill;
                tg.batch_capacity = 1;
                tg.token_capacity = cap;
                tg.packed_token_capacity = 0;
                graphs.push(tg);
            }
            let mut packed_p = template.clone();
            packed_p.name = "packed-prefill-b4-p512".to_owned();
            packed_p.kind = GraphKind::Prefill;
            packed_p.batch_capacity = 4;
            packed_p.token_capacity = 512;
            packed_p.packed_token_capacity = 512;
            graphs.push(packed_p);
            let mut packed_t = template;
            packed_t.name = "packed-tprefill-b4-p512".to_owned();
            packed_t.kind = GraphKind::TerminalPrefill;
            packed_t.batch_capacity = 4;
            packed_t.token_capacity = 512;
            packed_t.packed_token_capacity = 512;
            graphs.push(packed_t);
            scheduler.graph_durations(&graphs).unwrap();
            scheduler
        };
        let measure_step =
            |scheduler: &mut RequestScheduler, kind: GraphKind, batch: usize, cap: usize, packed: usize, ns: u64| {
                scheduler.costs.set_measured(
                    &ScheduledStep {
                        draft_tokens: 0,
                        kind,
                        batch_capacity: batch,
                        token_capacity: cap,
                        packed_token_capacity: packed,
                        mixed: None,
                        lanes: vec![],
                        requires_feedback: false,
                    },
                    ns,
                );
            };

        // Case 1: Solo TerminalPrefill(256) measured (11ms) alongside a slower packed
        // Prefill(batch=4, 512) (80ms). Same-capacity solo TerminalPrefill must take precedence
        // for `non_terminal` over `packed_prefill_predictor`.
        let mut s_term = make_dual_scheduler();
        measure_step(&mut s_term, GraphKind::Decode, 1, 1, 0, 2_000_000);
        measure_step(&mut s_term, GraphKind::TerminalPrefill, 1, 256, 0, 11_000_000);
        measure_step(&mut s_term, GraphKind::Prefill, 4, 512, 512, 80_000_000);
        let costs_term = s_term.prefill_catalog_costs_for(false);
        let c256 = costs_term.iter().find(|c| c.capacity == 256).unwrap();
        assert_eq!(
            c256.non_terminal.unwrap().predict(256, 0),
            11_000_000,
            "solo TerminalPrefill must precede packed Prefill predictor for non_terminal"
        );
        assert_eq!(c256.terminal.unwrap().predict(256, 0), 11_000_000);

        // Case 2: Solo Prefill(256) measured (13ms) alongside packed TerminalPrefill(batch=4, 512)
        // (80ms). Same-capacity solo Prefill must take precedence for `terminal`.
        let mut s_pref = make_dual_scheduler();
        measure_step(&mut s_pref, GraphKind::Decode, 1, 1, 0, 2_000_000);
        measure_step(&mut s_pref, GraphKind::Prefill, 1, 256, 0, 13_000_000);
        measure_step(&mut s_pref, GraphKind::TerminalPrefill, 4, 512, 512, 80_000_000);
        let costs_pref = s_pref.prefill_catalog_costs_for(false);
        let c256_p = costs_pref.iter().find(|c| c.capacity == 256).unwrap();
        assert_eq!(c256_p.non_terminal.unwrap().predict(256, 0), 13_000_000);
        assert_eq!(
            c256_p.terminal.unwrap().predict(256, 0),
            13_000_000,
            "solo Prefill must precede packed TerminalPrefill predictor for terminal"
        );
    }

    #[test]
    fn open_reasoning_normal_completion_skips_terminal_snapshot_and_touches_prefix() {
        let run_case = |preserve_message_anchor: bool| {
            let mut scheduler = super::super::tests::scheduler(2, 128, 16);
            scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
            for (tokens, nanos) in [(128, 100_000), (256, 150_000), (512, 250_000)] {
                measure(&mut scheduler, GraphKind::Prefill, tokens, nanos);
            }
            measure(&mut scheduler, GraphKind::Snapshot, 1, 5_000);
            scheduler
                .configure_policy(PolicyConfig {
                    checkpoint_extra_work_fraction: 0.25,
                    ..Default::default()
                })
                .unwrap();

            let mut spec = super::super::tests::spec(512, 4);
            spec.message_boundaries = vec![510];
            spec.preserve_message_anchor = preserve_message_anchor;
            let handle = scheduler.admit(spec).unwrap();
            let mut fence = 1u64;
            while scheduler.request(handle).unwrap().phase != RequestPhase::Decode {
                let step = scheduler.plan().unwrap();
                scheduler.commit(&step, Fence(fence)).unwrap();
                complete_test_step(&mut scheduler, &step, Fence(fence), 50_000);
                fence += 1;
            }
            let prefix_id = scheduler
                .request(handle)
                .unwrap()
                .prefix
                .expect("prompt checkpoint must be published before decode");
            let epoch_before = scheduler.cache.checkpoint(prefix_id).unwrap().retention_rank().use_epoch;
            let pubs_before = scheduler.stats().snapshot_publications;

            // Run decode steps until completion (consumed_tokens > prompt_tokens).
            while !matches!(
                scheduler.request(handle).unwrap().phase,
                RequestPhase::Finishing | RequestPhase::Snapshot
            ) {
                let step = scheduler.plan().unwrap();
                scheduler.commit(&step, Fence(fence)).unwrap();
                complete_test_step(&mut scheduler, &step, Fence(fence), 50_000);
                fence += 1;
            }
            let phase_after_decode = scheduler.request(handle).unwrap().phase;
            let has_terminal_snap = scheduler.request(handle).unwrap().terminal_snapshot.is_some();
            if phase_after_decode == RequestPhase::Snapshot {
                let step = scheduler.plan().unwrap();
                assert_eq!(step.kind, GraphKind::Snapshot);
                scheduler.commit(&step, Fence(fence)).unwrap();
                complete_test_step(&mut scheduler, &step, Fence(fence), 5_000);
            }
            let published = scheduler.finish(handle).unwrap();
            let epoch_after = scheduler.cache.checkpoint(prefix_id).unwrap().retention_rank().use_epoch;
            let child_count = scheduler.cache.checkpoint(prefix_id).unwrap().child_count();
            let pubs_after = scheduler.stats().snapshot_publications;
            (
                phase_after_decode,
                has_terminal_snap,
                prefix_id,
                published,
                epoch_before,
                epoch_after,
                child_count,
                pubs_after - pubs_before,
            )
        };

        // Open-reasoning request skips completion terminal_snapshot, refreshes prefix recency,
        // and attaches no dead completion child to its prompt checkpoint.
        let (phase_r, term_r, prefix_r, pub_r, ep_before_r, ep_after_r, children_r, delta_pubs_r) =
            run_case(true);
        assert_eq!(phase_r, RequestPhase::Finishing);
        assert!(!term_r);
        assert_eq!(pub_r, Some(prefix_r), "finish should return existing prompt prefix without a new terminal publication");
        assert!(ep_after_r > ep_before_r, "retire must still refresh prefix use_epoch");
        assert_eq!(children_r, 0, "no dead completion child should attach to prompt checkpoint");
        assert_eq!(delta_pubs_r, 0);

        // Non-reasoning request retains normal terminal_snapshot publication.
        let (phase_n, term_n, prefix_n, pub_n, _, _, children_n, delta_pubs_n) = run_case(false);
        assert_eq!(phase_n, RequestPhase::Snapshot);
        assert!(term_n);
        assert!(pub_n.is_some() && pub_n != Some(prefix_n));
        assert_eq!(children_n, 1);
        assert_eq!(delta_pubs_n, 1);
    }

    #[test]
    fn open_reasoning_park_and_prompt_only_completion_still_capture_snapshots() {
        let mut scheduler = super::super::tests::scheduler(2, 128, 16);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        for (tokens, nanos) in [(128, 100_000), (256, 150_000), (512, 250_000)] {
            measure(&mut scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut scheduler, GraphKind::Snapshot, 1, 5_000);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.25,
                ..Default::default()
            })
            .unwrap();

        // 1. Mid-decode finish_for_park on an open-reasoning request must still capture
        //    terminal_snapshot so readmission preserves generated state.
        let mut park_spec = super::super::tests::spec(512, 8);
        park_spec.message_boundaries = vec![510];
        park_spec.preserve_message_anchor = true;
        let h_park = scheduler.admit(park_spec).unwrap();
        let mut fence = 1u64;
        while scheduler.request(h_park).unwrap().phase != RequestPhase::Decode {
            let step = scheduler.plan().unwrap();
            scheduler.commit(&step, Fence(fence)).unwrap();
            complete_test_step(&mut scheduler, &step, Fence(fence), 50_000);
            fence += 1;
        }
        // Advance two decode tokens so consumed_tokens > prompt_tokens.
        for _ in 0..2 {
            let step = scheduler.plan().unwrap();
            assert_eq!(step.kind, GraphKind::Decode);
            scheduler.commit(&step, Fence(fence)).unwrap();
            complete_test_step(&mut scheduler, &step, Fence(fence), 50_000);
            fence += 1;
        }
        assert!(scheduler.request(h_park).unwrap().consumed_tokens > 512);
        scheduler.finish_for_park(h_park).unwrap();
        assert_eq!(scheduler.request(h_park).unwrap().phase, RequestPhase::Snapshot);
        assert!(
            scheduler.request(h_park).unwrap().terminal_snapshot.is_some(),
            "finish_for_park must retain terminal_snapshot even when preserve_message_anchor is true"
        );
        let snap_step = scheduler.plan().unwrap();
        assert_eq!(snap_step.kind, GraphKind::Snapshot);
        scheduler.commit(&snap_step, Fence(fence)).unwrap();
        complete_test_step(&mut scheduler, &snap_step, Fence(fence), 5_000);
        fence += 1;
        assert!(scheduler.finish(h_park).unwrap().is_some());

        // 2. Prompt-only finish (max_new_tokens == 1, finishing on prefill with
        //    consumed_tokens == prompt_tokens) must still capture its prompt boundary.
        let mut one_tok = super::super::tests::spec(256, 1);
        one_tok.prompt = vec![9; 256];
        one_tok.message_boundaries = vec![256];
        one_tok.preserve_message_anchor = true;
        let h_one = scheduler.admit(one_tok).unwrap();
        let mut saw_prompt_snapshot = false;
        while scheduler.request(h_one).unwrap().phase != RequestPhase::Finishing {
            let step = scheduler.plan().unwrap();
            if step.kind == GraphKind::Snapshot {
                saw_prompt_snapshot = true;
            }
            scheduler.commit(&step, Fence(fence)).unwrap();
            complete_test_step(&mut scheduler, &step, Fence(fence), 50_000);
            fence += 1;
        }
        assert!(saw_prompt_snapshot, "prompt-only completion must still capture prompt snapshot");
        scheduler.finish(h_one).unwrap();
    }

    #[test]
    fn subpage_prompt_endpoint_captures_when_free_and_skips_without_eviction_when_saturated() {
        // `tests::scheduler` uses page_tokens = 64. Give 3 snapshot slots total:
        //  - Case A (free slot available): prompt=256 with anchor=254 captures both Anchor(254)
        //    and sub-page Endpoint(256) with 0 evictions.
        //  - Case B (saturated pool): after filling all 3 snapshots with distinct prompts, a new
        //    request reusing Anchor(254) with a 2-token sub-page Endpoint(256) must NOT evict any
        //    existing checkpoint to store the 2-token Endpoint.
        let mut scheduler = super::super::tests::scheduler(2, 128, 3);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        for (tokens, nanos) in [(128, 100_000), (256, 150_000), (512, 250_000)] {
            measure(&mut scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut scheduler, GraphKind::Snapshot, 1, 5_000);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.25,
                ..Default::default()
            })
            .unwrap();

        let mut fence = 1u64;
        // Case A: unsaturated (3 free snapshots) -> both Anchor(254) and Endpoint(256) capture.
        let prompt_a: Vec<u32> = (0..256).map(|i| i as u32 + 1).collect();
        let mut spec_a = super::super::tests::spec(256, 2);
        spec_a.prompt = prompt_a.clone();
        spec_a.message_boundaries = vec![254];
        spec_a.preserve_message_anchor = true;
        let ha = scheduler.admit(spec_a).unwrap();
        while scheduler.request(ha).unwrap().phase != RequestPhase::Decode {
            let step = scheduler.plan().unwrap();
            scheduler.commit(&step, Fence(fence)).unwrap();
            complete_test_step(&mut scheduler, &step, Fence(fence), 50_000);
            fence += 1;
        }
        assert_eq!(scheduler.request(ha).unwrap().prefix_tokens, 256);
        assert_eq!(scheduler.stats().snapshot_evictions, 0);
        scheduler.cancel(ha).unwrap();

        // Fill the 3rd (last) snapshot slot with a distinct full-turn prompt so 0 free snapshots remain.
        let prompt_b: Vec<u32> = (0..256).map(|i| i as u32 + 5000).collect();
        let mut spec_b = super::super::tests::spec(256, 2);
        spec_b.prompt = prompt_b.clone();
        spec_b.message_boundaries = vec![256];
        spec_b.preserve_message_anchor = true;
        let hb = scheduler.admit(spec_b).unwrap();
        while scheduler.request(hb).unwrap().phase != RequestPhase::Decode {
            let step = scheduler.plan().unwrap();
            scheduler.commit(&step, Fence(fence)).unwrap();
            complete_test_step(&mut scheduler, &step, Fence(fence), 50_000);
            fence += 1;
        }
        let b_id = scheduler.request(hb).unwrap().prefix.unwrap();
        scheduler.cancel(hb).unwrap();
        assert_eq!(scheduler.free_snapshots.len(), 0);
        assert_eq!(scheduler.stats().snapshot_evictions, 0);

        // Case B: saturated (0 free snapshots). Admit a prompt sharing Anchor(254) with a new
        // 2-token suffix (256 - 254 = 2 < page_tokens = 64). The sub-page Endpoint must skip
        // rather than evicting `b_id` or `prompt_a`'s Endpoint.
        let mut prompt_c = prompt_a[..254].to_vec();
        prompt_c.extend([9991, 9992]);
        let mut spec_c = super::super::tests::spec(256, 2);
        spec_c.prompt = prompt_c;
        spec_c.message_boundaries = vec![254];
        spec_c.preserve_message_anchor = true;
        let hc = scheduler.admit(spec_c).unwrap();
        assert_eq!(scheduler.request(hc).unwrap().admission_reused_tokens, 254);
        let (sel_c, _, _) = scheduler.checkpoint_selection(scheduler.request(hc).unwrap());
        assert!(
            sel_c.cuts.is_empty(),
            "saturated sub-page Endpoint must be omitted without eviction: {:?}",
            sel_c.cuts
        );
        while scheduler.request(hc).unwrap().phase != RequestPhase::Decode {
            let step = scheduler.plan().unwrap();
            scheduler.commit(&step, Fence(fence)).unwrap();
            complete_test_step(&mut scheduler, &step, Fence(fence), 50_000);
            fence += 1;
        }
        assert_eq!(
            scheduler.stats().snapshot_evictions,
            0,
            "sub-page Endpoint must not evict existing checkpoints under saturation"
        );
        assert!(
            scheduler.cache.checkpoint(b_id).is_ok(),
            "existing full-turn checkpoint must survive sub-page Endpoint arrival"
        );
        scheduler.cancel(hc).unwrap();
    }

    #[test]
    fn packed_multi_lane_subpage_endpoints_consume_only_free_snapshots_without_eviction() {
        // 3 snapshots total: 1 holds shared Anchor(254), 1 holds unrelated prompt B, leaving
        // exactly 1 free snapshot. Two concurrent lanes each extend Anchor(254) by 2 distinct
        // tokens (sub-page < 64). In a single packed prefill step, only 1 lane may take the
        // free snapshot; the second lane must skip without evicting B.
        let mut scheduler = super::super::tests::scheduler(4, 128, 3);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        scheduler
            .packed_prefill_graphs(&[(GraphKind::TerminalPrefill, 4, 256, 256)])
            .unwrap();
        for (tokens, nanos) in [(128, 100_000), (256, 150_000), (512, 250_000)] {
            measure(&mut scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut scheduler, GraphKind::Snapshot, 1, 100);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.25,
                ..Default::default()
            })
            .unwrap();

        let mut fence = 1u64;
        // Publish Anchor(254) only (prompt len 254, 1 snapshot used).
        let base_prompt: Vec<u32> = (0..254).map(|i| i as u32 + 1).collect();
        let mut spec_base = super::super::tests::spec(254, 2);
        spec_base.prompt = base_prompt.clone();
        spec_base.message_boundaries = vec![254];
        spec_base.preserve_message_anchor = true;
        let h_base = scheduler.admit(spec_base).unwrap();
        while scheduler.request(h_base).unwrap().phase != RequestPhase::Decode {
            let step = scheduler.plan().unwrap();
            scheduler.commit(&step, Fence(fence)).unwrap();
            complete_test_step(&mut scheduler, &step, Fence(fence), 50_000);
            fence += 1;
        }
        scheduler.cancel(h_base).unwrap();

        // Publish unrelated full-turn prompt B (2nd snapshot used; 1 free snapshot remains).
        let mut spec_b = super::super::tests::spec(256, 2);
        spec_b.prompt = (0..256).map(|i| i as u32 + 9000).collect();
        spec_b.message_boundaries = vec![256];
        spec_b.preserve_message_anchor = true;
        let hb = scheduler.admit(spec_b).unwrap();
        while scheduler.request(hb).unwrap().phase != RequestPhase::Decode {
            let step = scheduler.plan().unwrap();
            scheduler.commit(&step, Fence(fence)).unwrap();
            complete_test_step(&mut scheduler, &step, Fence(fence), 50_000);
            fence += 1;
        }
        let b_id = scheduler.request(hb).unwrap().prefix.unwrap();
        scheduler.cancel(hb).unwrap();
        assert_eq!(scheduler.free_snapshots.len(), 1);

        // Admit two concurrent 2-token continuations off Anchor(254) and plan a packed step.
        let mut p1 = base_prompt.clone();
        p1.extend([7001, 7002]);
        let mut s1 = super::super::tests::spec(256, 2);
        s1.prompt = p1;
        s1.message_boundaries = vec![254];
        s1.preserve_message_anchor = true;
        let h1 = scheduler.admit(s1).unwrap();

        let mut p2 = base_prompt;
        p2.extend([8001, 8002]);
        let mut s2 = super::super::tests::spec(256, 2);
        s2.prompt = p2;
        s2.message_boundaries = vec![254];
        s2.preserve_message_anchor = true;
        let h2 = scheduler.admit(s2).unwrap();

        // Drain Restore for both lanes.
        for _ in 0..4 {
            if scheduler.request(h1).unwrap().phase == RequestPhase::Prefill
                && scheduler.request(h2).unwrap().phase == RequestPhase::Prefill
            {
                break;
            }
            let step = scheduler.plan().unwrap();
            scheduler.commit(&step, Fence(fence)).unwrap();
            complete_test_step(&mut scheduler, &step, Fence(fence), 50_000);
            fence += 1;
        }
        assert_eq!(scheduler.request(h1).unwrap().phase, RequestPhase::Prefill);
        assert_eq!(scheduler.request(h2).unwrap().phase, RequestPhase::Prefill);
        // Reset Snapshot duration after setup steps so copy_ns fits within the 2-token prefill budget.
        measure(&mut scheduler, GraphKind::Snapshot, 1, 100);

        let packed_step = ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::TerminalPrefill,
            batch_capacity: 4,
            token_capacity: 256,
            packed_token_capacity: 256,
            mixed: None,
            lanes: vec![
                ScheduledLane {
                    request: h1,
                    start_position: 254,
                    tokens: 2,
                },
                ScheduledLane {
                    request: h2,
                    start_position: 254,
                    tokens: 2,
                },
            ],
            requires_feedback: false,
        };
        let plans = scheduler.plan_checkpoints(&packed_step);
        assert_eq!(plans.len(), 2);
        let quoted: Vec<_> = plans.iter().filter_map(|p| p.quote.as_ref()).collect();
        assert_eq!(
            quoted.len(),
            1,
            "only the first sub-page lane may claim the single free snapshot: free={} details={:?}",
            scheduler.free_snapshots.len(),
            plans
                .iter()
                .map(|p| (p.cut, p.quote.is_some(), p.unknown, p.budget))
                .collect::<Vec<_>>()
        );
        assert!(
            quoted[0].victims.is_empty(),
            "quoted free snapshot must carry zero eviction victims"
        );
        assert!(scheduler.cache.checkpoint(b_id).is_ok());
        assert_eq!(scheduler.stats().snapshot_evictions, 0);
        scheduler.cancel(h1).unwrap();
        scheduler.cancel(h2).unwrap();
    }

    #[test]
    fn trailing_anchor_gate_backoff_schedule_and_reset() {
        let mut gate = TrailingAnchorGate::default();
        for _ in 0..TrailingAnchorGate::BACKOFF_START {
            assert_eq!(gate.probe_stride(), 1);
            assert!(gate.should_preserve());
            gate.note_unstripped();
        }
        assert_eq!(gate.probe_stride(), 2);
        assert!(!gate.should_preserve());
        assert!(gate.should_preserve());
        for expected in [4, 8, 16, 32, 64, 64] {
            gate.note_unstripped();
            assert_eq!(gate.probe_stride(), expected);
        }
        for i in 1..64 {
            assert!(!gate.should_preserve(), "call {i} must stay suppressed");
        }
        assert!(gate.should_preserve(), "64th call must probe");

        gate.note_stripped();
        assert_eq!(gate.probe_stride(), 1);
        assert!(gate.should_preserve());
    }

    #[test]
    fn adaptive_trailing_reasoning_anchor_suppresses_after_unstripped_and_resets_on_strip() {
        let mut scheduler = super::super::tests::scheduler(2, 256, 64);
        scheduler.prefill_graphs(&[64, 128, 256, 512]).unwrap();
        scheduler.policy.checkpoint_extra_work_fraction = 0.5;
        // Record measured snapshot cost so probed turns emit both `raw_anchor` and `prompt_tokens`.
        let mut fence = 1u64;
        let run_to_decode = |scheduler: &mut RequestScheduler,
                             prompt: &[u32],
                             boundaries: &[usize],
                             fence: &mut u64|
         -> (usize, u64, u64, Option<usize>) {
            let mut spec = super::super::tests::spec(prompt.len(), 3);
            spec.prompt = prompt.to_vec();
            spec.message_boundaries = boundaries.to_vec();
            spec.preserve_message_anchor = true;
            let h = scheduler.admit(spec).unwrap();
            let req = scheduler.request(h).unwrap();
            let suppressed = req.suppressed_trailing_anchor;
            let reused = req.admission_reused_tokens;
            let snaps_before = scheduler.stats().snapshot_publications;
            let mut prefills = 0usize;
            while scheduler.request(h).unwrap().phase != RequestPhase::Decode {
                let step = scheduler.plan().unwrap();
                if step.kind.is_prefill() {
                    prefills += 1;
                }
                let dur = if step.kind == GraphKind::Snapshot { 10 } else { 1_000 };
                scheduler.commit(&step, Fence(*fence)).unwrap();
                complete_test_step(scheduler, &step, Fence(*fence), dur);
                *fence += 1;
            }
            let snaps_added = scheduler.stats().snapshot_publications - snaps_before;
            scheduler.cancel(h).unwrap();
            (prefills, snaps_added, reused, suppressed)
        };

        // Prime snapshot and prefill duration predictors on an unrelated prompt.
        let prime_tokens: Vec<u32> = (0..128).map(|i| 5000 + i).collect();
        run_to_decode(&mut scheduler, &prime_tokens, &[126], &mut fence);
        // Ensure a fresh gate state before driving the open-reasoning conversation.
        scheduler.trailing_anchor_gate.note_stripped();

        // Build 5 multi-turn steps that each add 256 tokens (well above page_tokens=64) and retain
        // the 2-token trailing generation prefix verbatim across turns.
        let mut prompt: Vec<u32> = Vec::new();
        let mut boundaries: Vec<usize> = Vec::new();
        let append_turn = |prompt: &mut Vec<u32>, boundaries: &mut Vec<usize>, tag: u32| {
            let base = prompt.len();
            prompt.extend((0..254).map(|i| tag * 1000 + i as u32));
            boundaries.push(base + 254);
            prompt.extend([9901, 9902]);
        };

        // Turn 0 (cold) + Turns 1..=4 (unstripped_continuations reaches 4 at Turn 4 admission).
        for turn in 0..=4u32 {
            append_turn(&mut prompt, &mut boundaries, turn + 1);
            let prev_len = (prompt.len() - 256) as u64;
            let (prefills, snaps, reused, suppressed) =
                run_to_decode(&mut scheduler, &prompt, &boundaries, &mut fence);
            assert_eq!(reused, prev_len, "turn {turn} must hit previous prompt end");
            if turn < 4 {
                assert_eq!(suppressed, None, "turn {turn} must stay in stride-1 warmup");
                assert_eq!(prefills, 2, "turn {turn} probed split expects 2 prefill steps");
                assert_eq!(snaps, 2, "turn {turn} probed split expects anchor + endpoint");
            } else {
                // At turn 4, `unstripped_continuations` reached BACKOFF_START (4) -> stride 2 ->
                // first non-probe turn suppresses `raw_anchor` and stores only the prompt end.
                assert_eq!(suppressed, Some(prompt.len() - 2));
                assert_eq!(prefills, 1, "suppressed turn must complete in 1 prefill step");
                assert_eq!(snaps, 1, "suppressed turn must publish only 1 snapshot");
            }
        }
        let suppressed_end = prompt.len();
        let suppressed_raw_anchor = suppressed_end - 2;

        // Exact-prompt replay (query_len == matched_tokens) must neither increment backoff nor reset.
        let unstripped_before_replay = scheduler.trailing_anchor_gate.unstripped_continuations;
        let (_, snaps_replay, reused_replay, suppressed_replay) =
            run_to_decode(&mut scheduler, &prompt, &boundaries, &mut fence);
        assert_eq!(reused_replay, suppressed_end as u64);
        assert_eq!(snaps_replay, 0);
        assert_eq!(suppressed_replay, None);
        assert_eq!(
            scheduler.trailing_anchor_gate.unstripped_continuations,
            unstripped_before_replay
        );

        // Turn 5 extends past the suppressed prompt endpoint -> advances unstripped_continuations
        // (4 -> 5, stride 4), staying suppressed while `deferred_since_probe` moves 1 -> 2.
        // Force the next admission onto a probe slot to capture a fresh `(Anchor, Endpoint)` pair
        // for testing Branch B's reset path as well.
        let mut unstripped_turn5 = prompt.clone();
        let mut unstripped_bounds5 = boundaries.clone();
        append_turn(&mut unstripped_turn5, &mut unstripped_bounds5, 6);
        scheduler.trailing_anchor_gate.deferred_since_probe = 3;
        let (_, _, reused_t5, suppressed_t5) = run_to_decode(
            &mut scheduler,
            &unstripped_turn5,
            &unstripped_bounds5,
            &mut fence,
        );
        assert_eq!(reused_t5, suppressed_end as u64);
        assert_eq!(
            scheduler.trailing_anchor_gate.unstripped_continuations,
            TrailingAnchorGate::BACKOFF_START + 1
        );
        assert_eq!(suppressed_t5, None, "4th call under stride 4 must probe");
        let probed_raw_anchor = unstripped_turn5.len() - 2;

        // Branch A: stripped continuation diverging right at the *suppressed* raw_anchor resets to 1.
        let mut stripped_suppressed = prompt[..suppressed_raw_anchor].to_vec();
        stripped_suppressed.extend((0..256).map(|i| 77_000 + i));
        let mut stripped_suppressed_bounds = boundaries.clone();
        stripped_suppressed_bounds.push(stripped_suppressed.len() - 2);
        let mut spec_a = super::super::tests::spec(stripped_suppressed.len(), 3);
        spec_a.prompt = stripped_suppressed;
        spec_a.message_boundaries = stripped_suppressed_bounds;
        spec_a.preserve_message_anchor = true;
        let ha = scheduler.admit(spec_a).unwrap();
        assert_eq!(scheduler.trailing_anchor_gate.probe_stride(), 1);
        assert_eq!(scheduler.request(ha).unwrap().suppressed_trailing_anchor, None);
        scheduler.cancel(ha).unwrap();

        // Re-arm backoff and verify Branch B: stripped continuation stopping at the *probed*
        // raw_anchor (which owns a ready sub-page Endpoint child) also resets immediately to 1.
        for _ in 0..=TrailingAnchorGate::BACKOFF_START {
            scheduler.trailing_anchor_gate.note_unstripped();
        }
        assert!(scheduler.trailing_anchor_gate.probe_stride() > 1);
        let mut stripped_probed = unstripped_turn5[..probed_raw_anchor].to_vec();
        stripped_probed.extend((0..256).map(|i| 88_000 + i));
        let mut stripped_probed_bounds = unstripped_bounds5;
        stripped_probed_bounds.push(stripped_probed.len() - 2);
        let mut spec_b = super::super::tests::spec(stripped_probed.len(), 3);
        spec_b.prompt = stripped_probed;
        spec_b.message_boundaries = stripped_probed_bounds;
        spec_b.preserve_message_anchor = true;
        let hb = scheduler.admit(spec_b).unwrap();
        assert_eq!(
            scheduler.request(hb).unwrap().admission_reused_tokens,
            probed_raw_anchor as u64
        );
        assert_eq!(scheduler.trailing_anchor_gate.probe_stride(), 1);
        assert_eq!(scheduler.request(hb).unwrap().suppressed_trailing_anchor, None);
        scheduler.cancel(hb).unwrap();
    }

    #[test]
    fn shared_system_anchor_with_short_turn0_child_does_not_reset_trailing_anchor_gate() {
        let mut scheduler = super::super::tests::scheduler(2, 512, 64);
        scheduler.prefill_graphs(&[64, 128, 256, 512]).unwrap();
        scheduler.policy.checkpoint_extra_work_fraction = 0.5;
        let mut fence = 1u64;
        let run_to_decode = |scheduler: &mut RequestScheduler,
                             prompt: &[u32],
                             boundaries: &[usize],
                             fence: &mut u64|
         -> (u64, Option<usize>) {
            let mut spec = super::super::tests::spec(prompt.len(), 3);
            spec.prompt = prompt.to_vec();
            spec.message_boundaries = boundaries.to_vec();
            spec.preserve_message_anchor = true;
            let h = scheduler.admit(spec).unwrap();
            let req = scheduler.request(h).unwrap();
            let reused = req.admission_reused_tokens;
            let suppressed = req.suppressed_trailing_anchor;
            while scheduler.request(h).unwrap().phase != RequestPhase::Decode {
                let step = scheduler.plan().unwrap();
                let dur = if step.kind == GraphKind::Snapshot { 10 } else { 1_000 };
                scheduler.commit(&step, Fence(*fence)).unwrap();
                complete_test_step(scheduler, &step, Fence(*fence), dur);
                *fence += 1;
            }
            scheduler.cancel(h).unwrap();
            (reused, suppressed)
        };

        // 1. Prime predictors and publish a shared system-prompt Anchor at token 256.
        let system_prompt: Vec<u32> = (0..256).map(|i| 1_000 + i).collect();
        let mut first = system_prompt.clone();
        first.extend((0..128).map(|i| 2_000 + i));
        run_to_decode(&mut scheduler, &first, &[256], &mut fence);

        // 2. Arm TrailingAnchorGate into backoff (stride > 1) as in an unstripped workload.
        for _ in 0..=TrailingAnchorGate::BACKOFF_START {
            scheduler.trailing_anchor_gate.note_unstripped();
        }
        let stride_before = scheduler.trailing_anchor_gate.probe_stride();
        assert!(stride_before > 1);

        // 3. Admit Trace A Turn 0 with a short user message (< page_tokens = 64) after the
        //    shared system anchor (256 + 40 user + 2 open-reasoning = 298; raw_anchor = 296).
        //    Its Endpoint (298) is a sub-page child of system Anchor (256), NOT of probed
        //    raw_anchor (296), so 256 must NOT be recorded as a probed trailing reasoning anchor.
        let mut trace_a = system_prompt.clone();
        trace_a.extend((0..40).map(|i| 3_000 + i));
        trace_a.extend([9_901, 9_902]);
        let (reused_a, _) = run_to_decode(&mut scheduler, &trace_a, &[256, 296], &mut fence);
        assert_eq!(reused_a, 256);

        // 4. Admit an unrelated sibling Trace B Turn 0 sharing the same system prompt (256)
        //    with a different user message (256 + 90 + 2 = 348). Matching Anchor 256 must NOT
        //    falsely trigger `note_stripped()` and reset `probe_stride()` back to 1.
        let mut trace_b = system_prompt.clone();
        trace_b.extend((0..90).map(|i| 4_000 + i));
        trace_b.extend([9_901, 9_902]);
        let (reused_b, _) = run_to_decode(&mut scheduler, &trace_b, &[256, 346], &mut fence);
        assert_eq!(reused_b, 256);
        assert!(
            scheduler.trailing_anchor_gate.probe_stride() >= stride_before,
            "sibling Turn 0 branching off shared system Anchor must not reset TrailingAnchorGate"
        );

        // 5. Coalesced Turn-0 follower whose sole message boundary IS the restored shared system
        //    anchor (`boundaries = [256]`, `prompt_len = 298`, `admission_reused_tokens == 256 ==
        //    raw_anchor`) never paid a probe split at 256 and must not mark Anchor(256) as probed
        //    when publishing its sub-page Endpoint(298) child.
        let mut trace_c = system_prompt.clone();
        trace_c.extend((0..42).map(|i| 5_000 + i));
        let (reused_c, suppressed_c) = run_to_decode(&mut scheduler, &trace_c, &[256], &mut fence);
        assert_eq!(reused_c, 256);
        assert_eq!(suppressed_c, None);
        let mut trace_d = system_prompt;
        trace_d.extend((0..96).map(|i| 6_000 + i));
        let (reused_d, _) = run_to_decode(&mut scheduler, &trace_d, &[256], &mut fence);
        assert_eq!(reused_d, 256);
        assert!(
            scheduler.trailing_anchor_gate.probe_stride() >= stride_before,
            "restored sub-page Turn-0 follower at raw_anchor must not poison TrailingAnchorGate"
        );
    }

    #[test]
    fn probed_endpoint_stays_endpoint_across_decode_and_arms_trailing_anchor_gate() {
        // Production-like 5% work budget where splitting a 256-token continuation at
        // `raw_anchor = prompt_len - 2` costs +91% extra prefill work (110 + 100 - 110 = 100 vs
        // 110). Running Decode calls `promote_request_anchor`; `anchor_baseline_start` must not
        // use `prefix_tokens` after `Endpoint(prompt_len)` publishes, otherwise
        // `sub_page_interior_anchor` flips true on Decode step 1, promotes `Endpoint(prompt_len)`
        // to `RetentionRole::Anchor`, and silently breaks both `note_unstripped()` and
        // `has_ready_subpage_endpoint_child()` on every turn under ~2,500 tokens.
        let mut scheduler = super::super::tests::scheduler(2, 256, 64);
        scheduler.prefill_graphs(&[128, 256, 512]).unwrap();
        for (tokens, nanos) in [(128, 100), (256, 110), (512, 200)] {
            measure(&mut scheduler, GraphKind::Prefill, tokens, nanos);
        }
        measure(&mut scheduler, GraphKind::Snapshot, 1, 5);
        scheduler
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.05,
                ..Default::default()
            })
            .unwrap();

        let mut fence = 1u64;
        let run_through_decode = |scheduler: &mut RequestScheduler,
                                  prompt: &[u32],
                                  boundaries: &[usize],
                                  fence: &mut u64|
         -> (usize, u64, u64, Option<usize>, Option<usize>, RetentionRole) {
            let mut spec = super::super::tests::spec(prompt.len(), 3);
            spec.prompt = prompt.to_vec();
            spec.message_boundaries = boundaries.to_vec();
            spec.preserve_message_anchor = true;
            let h = scheduler.admit(spec).unwrap();
            let req = scheduler.request(h).unwrap();
            let suppressed = req.suppressed_trailing_anchor;
            let reused = req.admission_reused_tokens;
            let snaps_before = scheduler.stats().snapshot_publications;
            let mut prefills = 0usize;
            while scheduler.request(h).unwrap().phase != RequestPhase::Decode {
                let step = scheduler.plan().unwrap();
                if step.kind.is_prefill() {
                    prefills += 1;
                }
                let dur = if step.kind == GraphKind::Snapshot { 5 } else { 110 };
                scheduler.commit(&step, Fence(*fence)).unwrap();
                complete_test_step(scheduler, &step, Fence(*fence), dur);
                *fence += 1;
            }
            // Execute one Decode step so `commit` runs `promote_request_anchor` after
            // `Endpoint(prompt_len)` has advanced `request.prefix_tokens == prompt_len`.
            let dec = scheduler.plan().unwrap();
            assert_eq!(dec.kind, GraphKind::Decode);
            scheduler.commit(&dec, Fence(*fence)).unwrap();
            complete_test_step(scheduler, &dec, Fence(*fence), 20);
            *fence += 1;

            let req = scheduler.request(h).unwrap();
            let anchor_after_decode = scheduler.request_anchor_endpoint(req);
            let prompt_cp_id = req.prefix.expect("prompt checkpoint must be published");
            let prompt_role = scheduler
                .cache
                .checkpoint(prompt_cp_id)
                .unwrap()
                .retention_rank()
                .role;
            let snaps_added = scheduler.stats().snapshot_publications - snaps_before;
            scheduler.cancel(h).unwrap();
            (prefills, snaps_added, reused, suppressed, anchor_after_decode, prompt_role)
        };

        let mut prompt: Vec<u32> = Vec::new();
        let mut boundaries: Vec<usize> = Vec::new();
        let append_turn = |prompt: &mut Vec<u32>, boundaries: &mut Vec<usize>, tag: u32| {
            let base = prompt.len();
            prompt.extend((0..254).map(|i| tag * 1_000 + i as u32));
            boundaries.push(base + 254);
            prompt.extend([9_901, 9_902]);
        };

        for turn in 0..=4u32 {
            append_turn(&mut prompt, &mut boundaries, turn + 1);
            let prev_len = (prompt.len() - 256) as u64;
            let raw_anchor = prompt.len() - 2;
            let (prefills, snaps, reused, suppressed, anchor_after_decode, prompt_role) =
                run_through_decode(&mut scheduler, &prompt, &boundaries, &mut fence);
            assert_eq!(reused, prev_len, "turn {turn} must hit previous prompt end");
            if turn < 4 {
                assert_eq!(suppressed, None, "turn {turn} must stay in stride-1 warmup");
                assert_eq!(prefills, 2, "turn {turn} probed split expects 2 prefill steps");
                assert_eq!(snaps, 2, "turn {turn} probed split expects anchor + endpoint");
                assert_eq!(
                    anchor_after_decode,
                    Some(raw_anchor),
                    "Decode must keep raw_anchor as the request anchor on probed turn {turn}"
                );
                assert_eq!(
                    prompt_role,
                    RetentionRole::Endpoint,
                    "promote_request_anchor on Decode must not promote probed Endpoint to Anchor on turn {turn}"
                );
            } else {
                assert_eq!(
                    suppressed,
                    Some(raw_anchor),
                    "turn 4 must suppress trailing sub-page anchor once BACKOFF_START is reached"
                );
                assert_eq!(prefills, 1, "suppressed turn 4 must run in 1 prefill step");
                assert_eq!(snaps, 1, "suppressed turn 4 must publish 1 snapshot");
                assert_eq!(
                    anchor_after_decode,
                    Some(prompt.len()),
                    "suppressed turn 4 must keep prompt_tokens as anchor across Decode"
                );
                assert_eq!(prompt_role, RetentionRole::Anchor);
            }
        }

        // Turn 5 (forced probe slot + Decode): probed Endpoint stays Endpoint so a stripped
        // continuation branching off `probed_raw_anchor` still sees `has_ready_subpage_endpoint_child`
        // and resets `probe_stride()` back to 1.
        append_turn(&mut prompt, &mut boundaries, 6);
        let probed_raw_anchor = prompt.len() - 2;
        scheduler.trailing_anchor_gate.deferred_since_probe = 3;
        let (_, _, _, suppressed_5, anchor_5, role_5) =
            run_through_decode(&mut scheduler, &prompt, &boundaries, &mut fence);
        assert_eq!(suppressed_5, None);
        assert_eq!(anchor_5, Some(probed_raw_anchor));
        assert_eq!(role_5, RetentionRole::Endpoint);
        assert!(scheduler.trailing_anchor_gate.probe_stride() > 1);

        let mut stripped = prompt[..probed_raw_anchor].to_vec();
        stripped.extend((0..256).map(|i| 88_000 + i));
        let mut stripped_bounds = boundaries;
        stripped_bounds.push(stripped.len() - 2);
        let mut spec_s = super::super::tests::spec(stripped.len(), 3);
        spec_s.prompt = stripped;
        spec_s.message_boundaries = stripped_bounds;
        spec_s.preserve_message_anchor = true;
        let hs = scheduler.admit(spec_s).unwrap();
        assert_eq!(
            scheduler.request(hs).unwrap().admission_reused_tokens,
            probed_raw_anchor as u64
        );
        assert_eq!(
            scheduler.trailing_anchor_gate.probe_stride(),
            1,
            "stripped continuation against post-Decode probed Anchor must reset probe_stride to 1"
        );
        scheduler.cancel(hs).unwrap();
    }

    #[test]
    fn vmm_snapshot_stride_tokens_noop_when_unaliased_small_alias_or_comfortable_headroom() {
        // 1. Un-aliased pool: always None even when free pages are drained.
        let mut unaliased = super::super::tests::scheduler(2, 160, 4);
        assert_eq!(unaliased.vmm_snapshot_stride_tokens(), None);
        let held = std::mem::take(&mut unaliased.free_pages);
        assert_eq!(unaliased.vmm_snapshot_stride_tokens(), None);
        unaliased.free_pages.extend(held);

        // 2. Small-alias pool (< 8 pages/snapshot): always None.
        let mut small_alias = super::super::tests::scheduler(2, 160, 4);
        small_alias
            .share_snapshot_pages(&[0..4, 4..8, 8..12, 12..16])
            .unwrap();
        let held = std::mem::take(&mut small_alias.free_pages);
        assert_eq!(small_alias.vmm_snapshot_stride_tokens(), None);
        small_alias.free_pages.extend(held);

        // 3. Real-scale VMM alias (32 pages/slot, 640 total pages, page_tokens=64):
        //    transient `free_pages` drain (simulating active-request reservations during a
        //    high-concurrency warm-up) must NOT trigger striding while snapshot backing is < 25%.
        let mut aliased = super::super::tests::scheduler(2, 640, 16);
        let ranges: Vec<std::ops::Range<u32>> =
            (0..16u32).map(|i| (i * 32)..((i + 1) * 32)).collect();
        aliased.share_snapshot_pages(&ranges).unwrap();
        assert_eq!(aliased.vmm_snapshot_stride_tokens(), None);
        // Reserve 4 snapshots = 128 backing pages (20% < 25% floor) and drain all free pages:
        for i in 0..4u32 {
            aliased.reserve_snapshot_id(SnapshotId(i));
        }
        let held = std::mem::take(&mut aliased.free_pages);
        assert_eq!(
            aliased.vmm_snapshot_stride_tokens(),
            None,
            "transient free_pages drain with < 25% snapshot backing must remain a no-op"
        );
        aliased.free_pages.extend(held);

        // 4. Persistent backing tiers on 640 total pages (32 pages/slot = 5% per slot):
        //    - 9 slots = 288 pages (45% backing, 55% persistent headroom): still None.
        for i in 4..9u32 {
            aliased.reserve_snapshot_id(SnapshotId(i));
        }
        assert_eq!(aliased.vmm_snapshot_stride_tokens(), None);

        //    - 10 slots = 320 pages (50% backing >= 50%): Tier 1 = alias/4 = 8 pages = 512 tok.
        aliased.reserve_snapshot_id(SnapshotId(9));
        assert_eq!(aliased.vmm_snapshot_stride_tokens(), Some(8 * 64));

        //    - 12 slots = 384 pages (60% backing >= 56%): Tier 2 = alias/2 = 16 pages = 1024 tok.
        aliased.reserve_snapshot_id(SnapshotId(10));
        aliased.reserve_snapshot_id(SnapshotId(11));
        assert_eq!(aliased.vmm_snapshot_stride_tokens(), Some(16 * 64));

        //    - 13 slots = 416 pages (65% backing >= 62%): Tier 3 = full alias = 32 pages = 2048 tok.
        aliased.reserve_snapshot_id(SnapshotId(12));
        assert_eq!(aliased.vmm_snapshot_stride_tokens(), Some(32 * 64));
    }

    #[test]
    fn vmm_snapshot_stride_skips_low_gain_incremental_anchor_and_retains_large_gain_and_cold_root() {
        // 16 pages/snapshot * 64 tok/page = 1024 tok/snapshot; 12/20 = 60% backing => Tier 2 stride = 512 tok.
        let mut s = super::super::tests::scheduler(2, 320, 16);
        let ranges: Vec<std::ops::Range<u32>> =
            (0..16u32).map(|i| (i * 16)..((i + 1) * 16)).collect();
        s.share_snapshot_pages(&ranges).unwrap();
        super::super::tests::permissive_checkpoint_costs(&mut s, 2, Some(&[64, 128, 256, 512]));

        // Publish a resident parent checkpoint at 512 tokens (8 pages).
        let parent_tokens: Vec<u32> = (1..=512u32).collect();
        let parent_spec = {
            let mut sp = super::super::tests::spec(parent_tokens.len(), 2);
            sp.prompt = parent_tokens.clone();
            sp
        };
        let parent_history = s.plan_admission(&parent_spec).unwrap().history;
        let parent_snap = s.reserve_snapshot(0).unwrap();
        let parent_pages: Vec<PageId> = (0..8).map(|_| s.free_pages.pop_first().unwrap()).collect();
        let epoch = s.cache.new_use_epoch().unwrap();
        let pub_res = s
            .cache
            .publish_with_retention(
                &parent_history,
                &crate::cache::Publication {
                    parent: None,
                    consumed_tokens: 512,
                    tail_pages: parent_pages,
                    snapshot: crate::cache::StateSnapshot {
                        id: parent_snap,
                        consumed_tokens: 512,
                    },
                    ready_after: Fence(0),
                },
                RetentionRole::Anchor,
                epoch,
            )
            .unwrap();
        let _parent_id = match pub_res {
            crate::cache::PublishResult::Created { id, .. } => id,
            other => panic!("expected Created, got {other:?}"),
        };

        // Reserve 11 more aliased snapshots (12 total = 192 backing pages = 60% of 320,
        // + 8 cached = 200 persistent used, 120 free pages remaining -> Tier 2 stride = 512 tokens).
        let mut reserved_snaps = Vec::new();
        for _ in 0..11 {
            let id = s.reserve_snapshot(0).unwrap();
            reserved_snaps.push(id);
        }
        assert_eq!(s.vmm_snapshot_stride_tokens(), Some(512));

        // 1. Low-gain incremental turn (+128 tokens < 512 stride): must plan ZERO cuts
        //    (skips both low-gain Anchor and secondary Message/Endpoint cuts).
        let mut low_prompt = parent_tokens.clone();
        low_prompt.extend(2000..2128u32);
        let mut low_spec = super::super::tests::spec(low_prompt.len(), 2);
        low_spec.prompt = low_prompt;
        low_spec.message_boundaries = vec![512, 576];
        let low_h = s.admit(low_spec).unwrap();
        assert_eq!(s.request(low_h).unwrap().prefix_tokens, 512);
        let (low_sel, _, _) = s.checkpoint_selection(s.request(low_h).unwrap());
        assert!(
            low_sel.cuts.is_empty(),
            "low-gain incremental turn (+128 < 512 stride) under VMM pressure must skip snapshot capture, got {:?}",
            low_sel.cuts
        );
        s.cancel(low_h).unwrap();

        // 2. High-gain incremental turn (+640 tokens, last message boundary at 1024 => +512 >= 512
        //    stride): must retain its Anchor cut at 1024 while skipping interior Message (768)
        //    and trailing low-gain Endpoint (1152, only +128 beyond Anchor 1024).
        let mut high_prompt = parent_tokens.clone();
        high_prompt.extend(3000..3640u32);
        let mut high_spec = super::super::tests::spec(high_prompt.len(), 2);
        high_spec.prompt = high_prompt;
        high_spec.message_boundaries = vec![512, 768, 1024];
        let high_h = s.admit(high_spec).unwrap();
        assert_eq!(s.request(high_h).unwrap().prefix_tokens, 512);
        let (high_sel, _, _) = s.checkpoint_selection(s.request(high_h).unwrap());
        let high_cuts: Vec<_> = high_sel.cuts.iter().map(|c| (c.endpoint, c.role)).collect();
        assert_eq!(
            high_cuts,
            vec![(1024, RetentionRole::Anchor)],
            "high-gain incremental turn (+512 >= 512 stride) must retain only its Anchor cut"
        );
        s.cancel(high_h).unwrap();

        // 3. Multi-turn continuation where `raw_anchor == prefix_tokens` (512) and the new turn
        //    advances prompt_tokens by >= stride (+640 -> 1152): must preserve its Endpoint cut
        //    at 1152 so subsequent turns do not re-prefill the entire turn from 512.
        let mut cont_prompt = parent_tokens.clone();
        cont_prompt.extend(4000..4640u32);
        let mut cont_spec = super::super::tests::spec(cont_prompt.len(), 2);
        cont_spec.prompt = cont_prompt;
        cont_spec.message_boundaries = vec![512];
        let cont_h = s.admit(cont_spec).unwrap();
        assert_eq!(s.request(cont_h).unwrap().prefix_tokens, 512);
        let (cont_sel, _, _) = s.checkpoint_selection(s.request(cont_h).unwrap());
        let cont_cuts: Vec<_> = cont_sel.cuts.iter().map(|c| (c.endpoint, c.role)).collect();
        assert_eq!(
            cont_cuts,
            vec![(1152, RetentionRole::Endpoint)],
            "follow-up turn advancing >= stride with raw_anchor == prefix_tokens must preserve its Endpoint cut"
        );
        s.cancel(cont_h).unwrap();

        // 4. Brand-new cold prompt (prefix_tokens == 0) with multiple message boundaries:
        //    must retain earliest shared-prefix Message (512 >= 512) and Anchor (1536),
        //    while skipping later secondary interior Message (1024).
        let cold_prompt: Vec<u32> = (50_000..51_536u32).collect();
        let mut cold_spec = super::super::tests::spec(cold_prompt.len(), 2);
        cold_spec.prompt = cold_prompt;
        cold_spec.message_boundaries = vec![512, 1024, 1536];
        let cold_h = s.admit(cold_spec).unwrap();
        assert_eq!(s.request(cold_h).unwrap().prefix_tokens, 0);
        let (cold_sel, _, _) = s.checkpoint_selection(s.request(cold_h).unwrap());
        let cold_cuts: Vec<_> = cold_sel.cuts.iter().map(|c| (c.endpoint, c.role)).collect();
        assert_eq!(
            cold_cuts,
            vec![(512, RetentionRole::Message), (1536, RetentionRole::Anchor)],
            "cold root prompt must retain earliest shared-prefix Message (512) and Anchor (1536), skipping secondary Message (1024)"
        );
        s.cancel(cold_h).unwrap();
        for id in reserved_snaps {
            s.release_snapshot(id);
        }
    }

    #[test]
    fn vmm_snapshot_stride_skips_low_gain_terminal_capture_under_pressure() {
        let mut s = super::super::tests::scheduler(2, 320, 16);
        let ranges: Vec<std::ops::Range<u32>> =
            (0..16u32).map(|i| (i * 16)..((i + 1) * 16)).collect();
        s.share_snapshot_pages(&ranges).unwrap();
        let parent_tokens: Vec<u32> = (1..=512u32).collect();
        let mut parent_spec = super::super::tests::spec(parent_tokens.len(), 2);
        parent_spec.prompt = parent_tokens.clone();
        let parent_history = s.plan_admission(&parent_spec).unwrap().history;
        let parent_snap = s.reserve_snapshot(0).unwrap();
        let parent_pages: Vec<PageId> = (0..8).map(|_| s.free_pages.pop_first().unwrap()).collect();
        let epoch = s.cache.new_use_epoch().unwrap();
        s.cache
            .publish_with_retention(
                &parent_history,
                &crate::cache::Publication {
                    parent: None,
                    consumed_tokens: 512,
                    tail_pages: parent_pages,
                    snapshot: crate::cache::StateSnapshot {
                        id: parent_snap,
                        consumed_tokens: 512,
                    },
                    ready_after: Fence(0),
                },
                RetentionRole::Anchor,
                epoch,
            )
            .unwrap();

        let mut reserved_snaps = Vec::new();
        for _ in 0..11 {
            reserved_snaps.push(s.reserve_snapshot(0).unwrap());
        }
        assert_eq!(s.vmm_snapshot_stride_tokens(), Some(512));
        let mut spec = super::super::tests::spec(parent_tokens.len(), 128);
        spec.prompt = parent_tokens;
        let h = s.admit(spec).unwrap();
        let req = s.request_mut(h).unwrap();
        req.phase = RequestPhase::Decode;
        req.consumed_tokens = 512 + 128; // gain = 128 < 512 stride
        req.scheduled_consumed = 512 + 128;

        let captured = s.allocate_terminal_capture(h).unwrap();
        assert_eq!(
            captured, None,
            "low-gain terminal capture (+128 < 512 stride) must be skipped under VMM pressure"
        );
        assert_eq!(s.stats().snapshot_evictions, 0);
        s.cancel(h).unwrap();
        for id in reserved_snaps {
            s.release_snapshot(id);
        }
    }

    #[test]
    fn vmm_snapshot_stride_retains_earliest_eligible_message_at_or_above_stride() {
        let mut s = super::super::tests::scheduler(2, 320, 16);
        s.prefill_graphs(&[64, 128, 256, 512]).unwrap();
        let ranges: Vec<std::ops::Range<u32>> =
            (0..16u32).map(|i| (i * 16)..((i + 1) * 16)).collect();
        s.share_snapshot_pages(&ranges).unwrap();
        linear_costs(&mut s);
        let mut reserved_snaps = Vec::new();
        for _ in 0..12 {
            reserved_snaps.push(s.reserve_snapshot(0).unwrap());
        }
        assert_eq!(s.vmm_snapshot_stride_tokens(), Some(512));

        // Leading short boundaries (< 512 stride, e.g. 112-token system header)
        // must not prevent retaining the earliest shared-prefix boundary >= stride (640),
        // while secondary interior boundaries (1024) remain skipped.
        let cold_prompt: Vec<u32> = (60_000..61_536u32).collect();
        let mut spec = super::super::tests::spec(cold_prompt.len(), 2);
        spec.prompt = cold_prompt.clone();
        spec.message_boundaries = vec![112, 640, 1024, 1536];
        let h = s.admit(spec).unwrap();
        let (sel, _, _) = s.checkpoint_selection(s.request(h).unwrap());
        let cuts: Vec<_> = sel.cuts.iter().map(|c| (c.endpoint, c.role)).collect();
        assert_eq!(
            cuts,
            vec![(640, RetentionRole::Message), (1536, RetentionRole::Anchor)],
            "must skip sub-stride boundary (112) and secondary boundary (1024), retaining 640 and 1536"
        );
        s.cancel(h).unwrap();

        // When 640 falls inside an ineligible atomic prefill span, selection must advance
        // cleanly to the next eligible boundary >= stride (1024).
        let mut span_spec = super::super::tests::spec(cold_prompt.len(), 2);
        span_spec.prompt = cold_prompt;
        span_spec.message_boundaries = vec![112, 640, 1024, 1536];
        let h_span = s.admit(span_spec).unwrap();
        s.set_prefill_spans(h_span, &[600..700]).unwrap();
        let (span_sel, _, _) = s.checkpoint_selection(s.request(h_span).unwrap());
        let span_cuts: Vec<_> = span_sel.cuts.iter().map(|c| (c.endpoint, c.role)).collect();
        assert_eq!(
            span_cuts,
            vec![(1024, RetentionRole::Message), (1536, RetentionRole::Anchor)],
            "ineligible boundary at 640 must advance VMM message retention to 1024"
        );
        s.cancel(h_span).unwrap();

        for id in reserved_snaps {
            s.release_snapshot(id);
        }
    }

    #[test]
    fn vmm_snapshot_stride_advances_past_prefill_cursor_on_cold_prompt() {
        // Cold prompt (`prefix_tokens == 0`) begins prefill before `Snapshot` cost is
        // measured, advancing `prefill_cursor` past an earlier boundary >= stride (640).
        // Once `Snapshot` cost becomes known mid-prefill (`start = 768`), `earliest_vmm_msg`
        // must respect `start < b` so it advances to the next eligible boundary (1024)
        // instead of matching the unreachable 640 and dropping 1024.
        let mut s = super::super::tests::scheduler(2, 320, 16);
        s.graph_durations(&super::super::tests::duration_graphs(2))
            .unwrap();
        s.prefill_graphs(&[64, 128, 256, 512]).unwrap();
        let ranges: Vec<std::ops::Range<u32>> =
            (0..16u32).map(|i| (i * 16)..((i + 1) * 16)).collect();
        s.share_snapshot_pages(&ranges).unwrap();
        let mut reserved_snaps = Vec::new();
        for _ in 0..12 {
            reserved_snaps.push(s.reserve_snapshot(0).unwrap());
        }
        assert_eq!(s.vmm_snapshot_stride_tokens(), Some(512));

        let cold_prompt: Vec<u32> = (70_000..71_536u32).collect();
        let mut spec = super::super::tests::spec(cold_prompt.len(), 2);
        spec.prompt = cold_prompt;
        spec.message_boundaries = vec![112, 640, 1024, 1536];
        let h = s.admit(spec).unwrap();

        // First selection happens before costs are known, then prefill advances
        // `prefill_cursor` past 640 before `linear_costs` completes measurement.
        let (cold, unknown, _) = s.checkpoint_selection(s.request(h).unwrap());
        assert!(unknown);
        s.request_mut(h).unwrap().checkpoints = cold;
        s.request_mut(h).unwrap().consumed_tokens = 768;
        linear_costs(&mut s);

        let req = s.request(h).unwrap();
        assert_eq!(req.prefix_tokens, 0);
        assert_eq!(RequestScheduler::prefill_cursor(req), 768);
        let (sel, unknown, _) = s.checkpoint_selection(req);
        assert!(!unknown);
        let cuts: Vec<_> = sel.cuts.iter().map(|c| (c.endpoint, c.role)).collect();
        assert_eq!(
            cuts,
            vec![(1024, RetentionRole::Message), (1536, RetentionRole::Anchor)],
            "mid-prefill VMM message selection (start=768) must skip 640 and retain 1024"
        );
        s.cancel(h).unwrap();
        for id in reserved_snaps {
            s.release_snapshot(id);
        }
    }

    /// Verbatim pre-#294 interval prefill pricer (`interval_prefill_ns_for`),
    /// kept independent of `PrefillCatalogPlan` and its uniform constant-catalog
    /// fast path so `reference_checkpoint_selection_uncached` verifies both
    /// interval pricing and candidate-selection equivalence in one oracle.
    fn reference_interval_prefill_ns_for(
        window_ends: &[usize],
        prefill_spans: &[std::ops::Range<usize>],
        catalog: &[PrefillCatalogCost],
        terminal_window: usize,
        mut start: usize,
        end: usize,
    ) -> Option<u64> {
        let has_terminal_catalog = catalog.iter().any(|entry| entry.has_terminal);
        let uniform = terminal_window == 0 && !has_terminal_catalog;
        let constant_stride = catalog
            .iter()
            .try_fold(None, |best, entry| {
                let nanos = entry.non_terminal?.full_chunk_affine().exact_constant_ns?;
                Some(if cheaper(entry.capacity, nanos, best) {
                    Some((entry.capacity, nanos))
                } else {
                    best
                })
            })
            .flatten();
        let all_affine = constant_stride.is_none()
            && !catalog.is_empty()
            && catalog.iter().all(|entry| entry.non_terminal.is_some());
        let max_terminal_cap = if has_terminal_catalog {
            catalog.last().map_or(0, |entry| entry.capacity)
        } else {
            0
        };
        let mut total = 0u64;
        while start < end {
            let limit = window_ends
                .iter()
                .copied()
                .filter(|&limit| start < limit)
                .min()
                .unwrap_or(end)
                .min(end);
            let step_remaining = limit.saturating_sub(start);
            let terminal_only = has_terminal_catalog
                && catalog.last().is_some_and(|last| {
                    let mut through = start.saturating_add(last.capacity).min(limit);
                    if let Some(span) = prefill_spans
                        .iter()
                        .find(|span| span.start < through && through < span.end)
                    {
                        through = span.start;
                    }
                    through >= limit && step_remaining <= last.capacity
                })
                && catalog
                    .iter()
                    .find(|entry| entry.capacity >= step_remaining)
                    .is_some_and(|entry| entry.has_terminal);
            if !terminal_only
                && (constant_stride.is_some() || all_affine)
                && !prefill_spans
                    .iter()
                    .any(|span| span.start <= start && start < span.end)
            {
                let mut bound = prefill_spans
                    .iter()
                    .map(|span| span.start)
                    .filter(|&span_start| start < span_start)
                    .fold(limit, usize::min);
                if has_terminal_catalog {
                    bound = bound.min(limit.saturating_sub(max_terminal_cap));
                }
                if !uniform {
                    bound = bound.min(limit.saturating_sub(terminal_window + 1));
                }
                if let Some((capacity, nanos)) = constant_stride {
                    let chunks = bound.saturating_sub(start) / capacity;
                    if chunks > 0 {
                        total = total.checked_add(nanos.checked_mul(chunks as u64)?)?;
                        start += chunks * capacity;
                        continue;
                    }
                } else if all_affine && start < bound {
                    let mut best: Option<(usize, u64, cost::FullChunkAffine)> = None;
                    for entry in catalog {
                        let pred = entry.non_terminal.unwrap();
                        let aff = pred.full_chunk_affine();
                        let nanos = pred.predict(entry.capacity, start as u64);
                        if cheaper(entry.capacity, nanos, best.map(|(w, n, _)| (w, n))) {
                            best = Some((entry.capacity, nanos, aff));
                        }
                    }
                    if let Some((win_cap, _, win_aff)) = best {
                        let win_inv_cap = 1.0 / win_cap as f64;
                        let win_intercept = win_aff.intercept_ns * win_inv_cap;
                        let win_slope = win_aff.slope_per_pos_ns * win_inv_cap;
                        let mut limit_pos = bound;
                        for entry in catalog {
                            if entry.capacity == win_cap {
                                continue;
                            }
                            let other = entry.non_terminal.unwrap().full_chunk_affine();
                            let other_inv_cap = 1.0 / entry.capacity as f64;
                            let other_slope = other.slope_per_pos_ns * other_inv_cap;
                            if other_slope < win_slope {
                                let diff_intercept =
                                    other.intercept_ns * other_inv_cap - win_intercept;
                                let diff_slope = win_slope - other_slope;
                                if diff_intercept <= 0.0 {
                                    limit_pos = start;
                                    break;
                                }
                                let cross = (diff_intercept / diff_slope).floor();
                                if cross < limit_pos as f64 {
                                    limit_pos = cross.max(start as f64) as usize;
                                }
                            }
                        }
                        let chunks = limit_pos.saturating_sub(start) / win_cap;
                        if chunks > 0 {
                            let step_ns = if let Some(nanos) = win_aff.exact_constant_ns {
                                nanos.checked_mul(chunks as u64)?
                            } else {
                                let m = chunks as f64;
                                let sum = m * win_aff.intercept_ns
                                    + win_aff.slope_per_pos_ns
                                        * (m * start as f64
                                            + win_cap as f64 * (m * (m - 1.0) * 0.5));
                                if !sum.is_finite() || sum >= u64::MAX as f64 {
                                    return None;
                                }
                                sum.floor().max(m) as u64
                            };
                            total = total.checked_add(step_ns)?;
                            start += chunks * win_cap;
                            continue;
                        }
                    }
                }
            }
            let pricing_capacity = catalog
                .iter()
                .map(|entry| entry.capacity)
                .find(|&capacity| capacity >= step_remaining)
                .or_else(|| catalog.last().map(|entry| entry.capacity));
            let mut best: Option<(usize, u64)> = None;
            let mut max_work = 0usize;
            for entry in catalog {
                let mut through = start.saturating_add(entry.capacity).min(limit);
                if let Some(span) = prefill_spans
                    .iter()
                    .find(|span| span.start < through && through < span.end)
                {
                    through = span.start;
                }
                let work = through.saturating_sub(start);
                if work == 0 {
                    continue;
                }
                let is_terminal = entry.has_terminal
                    && (through >= limit
                        || (terminal_window > 0
                            && limit.saturating_sub(through) <= terminal_window));
                if terminal_only && !is_terminal {
                    continue;
                }
                let adds_work = work > max_work;
                max_work = max_work.max(work);
                let predictor = if is_terminal {
                    entry.terminal
                } else {
                    entry.non_terminal
                };
                let Some(predictor) = predictor else {
                    if !adds_work || Some(entry.capacity) != pricing_capacity {
                        continue;
                    }
                    return None;
                };
                let nanos = predictor.predict(work, start as u64);
                if cheaper(work, nanos, best) {
                    best = Some((work, nanos));
                }
            }
            let (work, nanos) = best?;
            start += work;
            total = total.checked_add(nanos)?;
        }
        Some(total)
    }

    fn reference_catalog_interval_prefill_ns(
        request: &LiveRequest,
        catalog: &[PrefillCatalogCost],
        terminal_window: usize,
        start: usize,
        end: usize,
    ) -> Option<u64> {
        reference_interval_prefill_ns_for(
            &request.checkpoints.window_ends,
            &request.prefill_spans,
            catalog,
            terminal_window,
            start,
            end,
        )
    }

    fn reference_anchor_split_ns(
        request: &LiveRequest,
        catalog: &[PrefillCatalogCost],
        terminal_window: usize,
        start: usize,
        end: usize,
        anchor: usize,
    ) -> Option<(u64, u64)> {
        let whole =
            reference_catalog_interval_prefill_ns(request, catalog, terminal_window, start, end)?;
        let before = reference_catalog_interval_prefill_ns(
            request,
            catalog,
            terminal_window,
            start,
            anchor,
        )?;
        let after =
            reference_catalog_interval_prefill_ns(request, catalog, terminal_window, anchor, end)?;
        Some((whole, before.saturating_add(after).saturating_sub(whole)))
    }

    /// Reference implementation of `checkpoint_selection_uncached` that resolves
    /// prefill catalog predictors per call, prices intervals through the verbatim
    /// pre-#294 `reference_interval_prefill_ns_for` walk, materializes a candidate
    /// `Vec`, and scans every candidate without budget early-exit, used as a
    /// differential parity oracle and A/B benchmark baseline.
    fn reference_checkpoint_selection_uncached(
        scheduler: &RequestScheduler,
        request: &LiveRequest,
        quote_storage: bool,
    ) -> (CheckpointAccounting, bool, bool) {
        let mut accounting = request.checkpoints.clone();
        let start = RequestScheduler::prefill_cursor(request);
        if accounting
            .cuts
            .iter()
            .any(|cut| cut.role != RetentionRole::Anchor)
            || accounting.cuts.iter().any(|cut| {
                cut.role == RetentionRole::Anchor
                    && cut.endpoint > start
                    && (request.anchor_guard.is_some()
                        || accounting.extra_spent_ns > 0
                        || cut.split_ns > 0)
            })
        {
            return (accounting, false, false);
        }
        accounting.cuts.clear();
        accounting.reserved_ns = 0;
        if scheduler.limits.snapshots == 0 {
            return (accounting, false, false);
        }
        let raw_anchor = request.checkpoint_anchor();
        let (baseline_start, baseline_end) = *accounting.baseline_interval.get_or_insert((
            request.admission_reused_tokens as usize,
            request.prompt_tokens,
        ));
        let catalog = scheduler.prefill_catalog_costs(request);
        let terminal_window = if request.prompt_logprobs {
            0
        } else {
            scheduler.terminal_prefill_window()
        };
        if accounting.initial_prefill_ns.is_none() {
            accounting.initial_prefill_ns = reference_catalog_interval_prefill_ns(
                request,
                &catalog,
                terminal_window,
                baseline_start,
                baseline_end,
            );
        }
        let fraction = scheduler.policy.checkpoint_extra_work_fraction;
        let (anchor, anchor_split_ns) = if raw_anchor < request.prompt_tokens {
            if scheduler.suppress_trailing_interior_anchor(request, raw_anchor) {
                accounting.budgeted_anchor = None;
                (request.prompt_tokens, 0)
            } else if !scheduler.budget_interior_anchor(request) {
                accounting.budgeted_anchor = None;
                (raw_anchor, 0)
            } else if raw_anchor > start {
                let (chosen, split_ns) = match reference_anchor_split_ns(
                    request,
                    &catalog,
                    terminal_window,
                    start,
                    request.prompt_tokens,
                    raw_anchor,
                ) {
                    Some((whole, split_ns)) => {
                        let budget_base = accounting.initial_prefill_ns.unwrap_or(whole);
                        if anchor_split_affordable(
                            budget_base,
                            split_ns,
                            accounting.extra_spent_ns,
                            fraction,
                        ) {
                            (raw_anchor, split_ns)
                        } else {
                            (request.prompt_tokens, 0)
                        }
                    }
                    None if scheduler.keep_unmeasured_interior_anchor(request, raw_anchor) => {
                        (raw_anchor, 0)
                    }
                    None => (request.prompt_tokens, 0),
                };
                accounting.budgeted_anchor = Some((raw_anchor, request.prompt_tokens, chosen));
                (chosen, split_ns)
            } else if request.prefix_tokens != raw_anchor as u64
                && let Some((latched_raw, latched_prompt, chosen)) = accounting.budgeted_anchor
                && latched_raw == raw_anchor
                && latched_prompt == request.prompt_tokens
            {
                (chosen, 0)
            } else {
                accounting.budgeted_anchor = Some((raw_anchor, request.prompt_tokens, raw_anchor));
                (raw_anchor, 0)
            }
        } else {
            accounting.budgeted_anchor = None;
            (raw_anchor, 0)
        };
        let vmm_stride = scheduler.vmm_snapshot_stride_tokens();
        let skip_vmm_low_gain_anchor = vmm_stride.is_some_and(|stride| {
            request.prefix_tokens > 0
                && (anchor as u64).saturating_sub(request.prefix_tokens) < stride
        });
        let accepted_anchor = if anchor > start && !skip_vmm_low_gain_anchor {
            accounting.reserved_ns = accounting.reserved_ns.saturating_add(anchor_split_ns);
            accounting.cuts.push(Cut {
                endpoint: anchor,
                role: RetentionRole::Anchor,
                split_ns: anchor_split_ns,
                copy_ns: 0,
            });
            Some(anchor as u64)
        } else {
            None
        };
        if fraction == 0.0 {
            return (accounting, false, false);
        }
        let Some(prefill) = accounting.initial_prefill_ns else {
            return (accounting, true, false);
        };
        let Some(copy_ns) = scheduler.costs.measured_duration(GraphKind::Snapshot, 1) else {
            return (accounting, true, false);
        };
        let mut unknown = false;
        let mut budget = false;
        let available = allowance(prefill, fraction);
        let mut candidates: Vec<_> = request
            .message_boundaries
            .iter()
            .rev()
            .copied()
            .filter(|&end| {
                start < end && end < raw_anchor && request.checkpoint_endpoint_eligible(end)
            })
            .map(|end| (end, RetentionRole::Message))
            .collect();
        if start < request.prompt_tokens && request.prompt_tokens != anchor {
            candidates.push((request.prompt_tokens, RetentionRole::Endpoint));
        }
        let earliest_vmm_msg = vmm_stride.and_then(|stride| {
            (request.prefix_tokens == 0)
                .then(|| {
                    request.message_boundaries.iter().copied().find(|&b| {
                        start < b
                            && b < raw_anchor
                            && (b as u64) >= stride
                            && request.checkpoint_endpoint_eligible(b)
                    })
                })
                .flatten()
        });
        let mut between: Option<((usize, usize), Option<u64>)> = None;
        for (endpoint, role) in candidates {
            if let Some(stride) = vmm_stride {
                if request.prefix_tokens > 0 {
                    let baseline = accepted_anchor.unwrap_or(request.prefix_tokens);
                    if role != RetentionRole::Endpoint
                        || (endpoint as u64).saturating_sub(baseline) < stride
                    {
                        continue;
                    }
                } else {
                    let keep_msg =
                        role == RetentionRole::Message && earliest_vmm_msg == Some(endpoint);
                    let keep_endpoint = role == RetentionRole::Endpoint
                        && (endpoint as u64).saturating_sub(accepted_anchor.unwrap_or(0)) >= stride;
                    if !keep_msg && !keep_endpoint {
                        continue;
                    }
                }
            }
            let left = accounting
                .cuts
                .iter()
                .map(|cut| cut.endpoint)
                .filter(|&cut| cut < endpoint)
                .max()
                .unwrap_or(start);
            let right = accounting
                .cuts
                .iter()
                .map(|cut| cut.endpoint)
                .filter(|&cut| endpoint < cut)
                .min()
                .unwrap_or(request.prompt_tokens);
            let split = if endpoint == right {
                Some(0)
            } else {
                let whole = match between {
                    Some((interval, nanos)) if interval == (left, right) => nanos,
                    _ => {
                        let nanos = reference_catalog_interval_prefill_ns(
                            request,
                            &catalog,
                            terminal_window,
                            left,
                            right,
                        );
                        between = Some(((left, right), nanos));
                        nanos
                    }
                };
                whole.and_then(|whole| {
                    let before = reference_catalog_interval_prefill_ns(
                        request,
                        &catalog,
                        terminal_window,
                        left,
                        endpoint,
                    )?;
                    let after = reference_catalog_interval_prefill_ns(
                        request,
                        &catalog,
                        terminal_window,
                        endpoint,
                        right,
                    )?;
                    Some(before.saturating_add(after).saturating_sub(whole))
                })
            };
            let Some(split_ns) = split else {
                unknown = true;
                continue;
            };
            let charge = split_ns.saturating_add(copy_ns);
            if accounting
                .extra_spent_ns
                .saturating_add(accounting.reserved_ns)
                .saturating_add(charge)
                > available
            {
                budget = true;
                continue;
            }
            let rank = RetentionRank {
                use_epoch: accounting.demand_epoch,
                role,
                consumed_tokens: endpoint as u64,
            };
            let rows = 1 + accounting
                .cuts
                .iter()
                .filter(|cut| cut.endpoint > start)
                .count()
                - usize::from(request.anchor_guard.is_some() && start < anchor);
            let subpage_endpoint_without_eviction = role == RetentionRole::Endpoint
                && left > 0
                && endpoint.saturating_sub(left) < scheduler.capabilities.page_tokens;
            let protected_budget =
                (role == RetentionRole::Endpoint).then_some(endpoint.saturating_sub(left) as u64);
            if quote_storage {
                let fits = if subpage_endpoint_without_eviction {
                    scheduler.can_quote_free_snapshots_preserving(
                        1,
                        rows,
                        0,
                        rank,
                        protected_budget,
                    )
                } else {
                    scheduler.can_quote_snapshots_preserving_with_budget(
                        1,
                        rows,
                        0,
                        rank,
                        protected_budget,
                    )
                };
                if !fits {
                    continue;
                }
            }
            accounting.reserved_ns = accounting.reserved_ns.saturating_add(charge);
            accounting.cuts.push(Cut {
                endpoint,
                role,
                split_ns,
                copy_ns,
            });
        }
        accounting.cuts.sort_unstable_by_key(|cut| cut.endpoint);
        (accounting, unknown, budget)
    }

    #[test]
    fn fast_checkpoint_selection_and_scoped_cuts_match_reference_oracle() {
        let assert_selection_eq = |actual: &(CheckpointAccounting, bool, bool),
                                   expected: &(CheckpointAccounting, bool, bool),
                                   label: &str| {
            let act_cuts: Vec<_> = actual
                .0
                .cuts
                .iter()
                .map(|c| (c.endpoint, c.role, c.split_ns, c.copy_ns))
                .collect();
            let exp_cuts: Vec<_> = expected
                .0
                .cuts
                .iter()
                .map(|c| (c.endpoint, c.role, c.split_ns, c.copy_ns))
                .collect();
            assert_eq!(act_cuts, exp_cuts, "{label}: cuts");
            assert_eq!(
                actual.0.reserved_ns, expected.0.reserved_ns,
                "{label}: reserved_ns"
            );
            assert_eq!(
                actual.0.initial_prefill_ns, expected.0.initial_prefill_ns,
                "{label}: initial_prefill_ns"
            );
            assert_eq!(
                actual.0.budgeted_anchor, expected.0.budgeted_anchor,
                "{label}: budgeted_anchor"
            );
            assert_eq!(actual.1, expected.1, "{label}: unknown");
            assert_eq!(actual.2, expected.2, "{label}: budget");
        };

        // 1. Constant, non-constant affine, and tight-budget long-prompt parity
        //    plus PlanningScope predictor-cache lookup bound.
        for affine_mode in [false, true] {
            for &fraction in &[0.0, 0.002, 0.02, 0.15] {
                let template = super::super::tests::scheduler(16, 128, 32);
                let mut scheduler = RequestScheduler::new(
                    [21; 32],
                    SchedulerLimits {
                        max_sequence_tokens: 65_536,
                        prefill_chunk_size: 4096,
                        pages: 16_384,
                        request_slots: 32,
                        snapshots: 32,
                        ..template.limits
                    },
                    template.capabilities.clone(),
                )
                .unwrap();
                let mut graphs = super::super::tests::duration_graphs(16);
                graphs.extend(extra_graphs());
                scheduler.measured_graph_durations(&graphs).unwrap();
                if affine_mode {
                    let caps: Vec<usize> = scheduler.prefill_catalog.clone();
                    for cap in caps {
                        let full_0 = 2_000_000 + cap as u64 * 25_000;
                        let quarter_0 = 2_000_000 + (cap / 4).max(1) as u64 * 25_000;
                        let full_64k = full_0 + cap as u64 * 8_000;
                        observe_prefill(&mut scheduler, cap, cap, 0, full_0);
                        observe_prefill(&mut scheduler, cap, (cap / 4).max(1), 0, quarter_0);
                        observe_prefill(&mut scheduler, cap, cap, 65_536, full_64k);
                    }
                    let mut snap_gpu = [None; 16];
                    snap_gpu[0] = Some(5_000_000);
                    scheduler.observe_execution(
                        &ScheduledStep {
                            draft_tokens: 0,
                            kind: GraphKind::Snapshot,
                            batch_capacity: 1,
                            token_capacity: 1,
                            packed_token_capacity: 0,
                            mixed: None,
                            lanes: vec![],
                            requires_feedback: true,
                        },
                        crate::execution::ExecutionTiming {
                            gpu_ns: snap_gpu,
                            wall_ns: 5_000_000,
                            queued: false,
                            readiness: None,
                        },
                    );
                } else {
                    linear_costs(&mut scheduler);
                }
                scheduler
                    .configure_policy(PolicyConfig {
                        checkpoint_extra_work_fraction: fraction,
                        ..Default::default()
                    })
                    .unwrap();

                let mut handles = Vec::new();
                for i in 0..16usize {
                    let prompt_len = 2_048 + i * 1_537;
                    let mut spec = super::super::tests::spec(prompt_len, 1);
                    spec.prompt = (0..prompt_len)
                        .map(|t| (i as u32) * 100_000 + t as u32 + 1)
                        .collect();
                    let stride = 113 + (i % 5) * 37;
                    spec.message_boundaries = (stride..prompt_len.saturating_sub(24))
                        .step_by(stride)
                        .collect();
                    if i % 3 == 0 {
                        spec.message_boundaries.push(prompt_len);
                    }
                    handles.push(scheduler.admit(spec).unwrap());
                }
                // Advance half of the requests mid-prefill to exercise non-zero `start`.
                for (i, &h) in handles.iter().enumerate() {
                    if i % 2 == 1 {
                        scheduler.request_mut(h).unwrap().consumed_tokens = 512;
                    }
                }

                super::super::cost::ENTRY_LOOKUPS.set(0);
                {
                    let _scope = scheduler.checkpoint_planning_scope();
                    for &h in &handles {
                        let req = scheduler.request(h).unwrap();
                        for quote_storage in [false, true] {
                            let actual = scheduler.checkpoint_selection_cached(req, quote_storage);
                            let expected = reference_checkpoint_selection_uncached(
                                &scheduler,
                                req,
                                quote_storage,
                            );
                            assert_selection_eq(
                                &actual,
                                &expected,
                                &format!(
                                    "affine={affine_mode} frac={fraction} h={h:?} q={quote_storage}"
                                ),
                            );
                            let cut = if quote_storage {
                                scheduler.checkpoint_cut(req)
                            } else {
                                scheduler.estimated_checkpoint_cut(req)
                            };
                            let start = RequestScheduler::prefill_cursor(req);
                            let exp_cut = expected
                                .0
                                .cuts
                                .iter()
                                .find(|c| c.endpoint > start)
                                .map(|c| c.endpoint);
                            assert_eq!(cut, exp_cut);
                        }
                    }
                }
                // Scoped `PrefillCatalogPlan` + `snapshot_copy_ns` must resolve cost predictors
                // once per scope rather than once per request (excluding the reference oracle
                // calls we ran inside the loop).
                let catalog_len = scheduler.prefill_catalog.len();
                super::super::cost::ENTRY_LOOKUPS.set(0);
                {
                    let _scope = scheduler.checkpoint_planning_scope();
                    for _pass in 0..3 {
                        for &h in &handles {
                            let req = scheduler.request(h).unwrap();
                            std::hint::black_box(scheduler.estimated_checkpoint_cut(req));
                            std::hint::black_box(scheduler.checkpoint_cut(req));
                        }
                    }
                }
                let scoped_lookups = super::super::cost::ENTRY_LOOKUPS.get();
                assert!(
                    scoped_lookups <= catalog_len * 4 + 4,
                    "expected O(catalog) cost lookups across 16 requests x 3 passes, got {scoped_lookups} (catalog={catalog_len})"
                );
            }
        }

        // 2. VMM-stride parity (both cold `prefix_tokens == 0` and warm `prefix_tokens > 0`,
        //    plus mid-prefill cursor and tight budget).
        let mut vmm = super::super::tests::scheduler(4, 320, 16);
        vmm.graph_durations(&super::super::tests::duration_graphs(4))
            .unwrap();
        vmm.prefill_graphs(&[64, 128, 256, 512]).unwrap();
        let ranges: Vec<std::ops::Range<u32>> =
            (0..16u32).map(|i| (i * 16)..((i + 1) * 16)).collect();
        vmm.share_snapshot_pages(&ranges).unwrap();
        let mut reserved_snaps = Vec::new();
        for _ in 0..12 {
            reserved_snaps.push(vmm.reserve_snapshot(0).unwrap());
        }
        assert_eq!(vmm.vmm_snapshot_stride_tokens(), Some(512));
        linear_costs(&mut vmm);
        vmm.configure_policy(PolicyConfig {
            checkpoint_extra_work_fraction: 0.05,
            ..Default::default()
        })
        .unwrap();
        for &(prefix_tokens, consumed_tokens, trail_end) in &[
            (0u64, 0u64, false),
            (0, 768, true),
            (256, 256, false),
            (256, 256, true),
        ] {
            let mut spec = super::super::tests::spec(1_536, 1);
            spec.prompt = (0..1_536u32)
                .map(|t| 900_000 + prefix_tokens as u32 * 10 + t)
                .collect();
            spec.message_boundaries = if trail_end {
                vec![112, 320, 640, 1024, 1280, 1500]
            } else {
                vec![112, 320, 640, 1024, 1280, 1536]
            };
            let h = vmm.admit(spec).unwrap();
            {
                let req = vmm.request_mut(h).unwrap();
                req.prefix_tokens = prefix_tokens;
                req.consumed_tokens = consumed_tokens;
            }
            let req = vmm.request(h).unwrap();
            for quote_storage in [false, true] {
                let actual = vmm.checkpoint_selection_uncached(req, quote_storage);
                let expected = reference_checkpoint_selection_uncached(&vmm, req, quote_storage);
                assert_selection_eq(
                    &actual,
                    &expected,
                    &format!(
                        "vmm p={prefix_tokens} c={consumed_tokens} trail={trail_end} q={quote_storage}"
                    ),
                );
            }
            vmm.cancel(h).unwrap();
        }
        for id in reserved_snaps {
            vmm.release_snapshot(id);
        }

        // 3. Partial-unknown and overflowing-cost parity (`guaranteed_some == false`).
        let mut overflow = super::super::tests::scheduler(2, 512, 8);
        overflow
            .graph_durations(&super::super::tests::duration_graphs(2))
            .unwrap();
        overflow.prefill_graphs(&[64, 128, 256, 512]).unwrap();
        let huge = u64::MAX / 4;
        for cap in [64usize, 128, 256, 512] {
            measure(&mut overflow, GraphKind::Prefill, cap, huge);
        }
        measure(&mut overflow, GraphKind::Snapshot, 1, 1);
        overflow
            .configure_policy(PolicyConfig {
                checkpoint_extra_work_fraction: 0.05,
                ..Default::default()
            })
            .unwrap();
        let mut spec = super::super::tests::spec(1_024, 1);
        spec.message_boundaries = vec![128, 256, 384, 512, 640, 768, 896, 1024];
        let h = overflow.admit(spec).unwrap();
        let req = overflow.request(h).unwrap();
        let actual = overflow.checkpoint_selection_uncached(req, false);
        let expected = reference_checkpoint_selection_uncached(&overflow, req, false);
        assert_selection_eq(&actual, &expected, "overflow");
    }

    #[test]
    #[ignore]
    fn bench_checkpoint_selection_and_scoped_cuts_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        println!("| scenario | reference_us | optimized_us | speedup |");
        println!("|---|---:|---:|---:|");

        // Scenario 1: Long agentic prompts (150k tokens, 999 boundaries, 5% budget,
        // non-constant affine predictors) — measures budget early-out + cached plan.
        {
            let template = super::super::tests::scheduler(4, 128, 16);
            let mut scheduler = RequestScheduler::new(
                [31; 32],
                SchedulerLimits {
                    max_sequence_tokens: 262_144,
                    prefill_chunk_size: 8192,
                    pages: 16_384,
                    ..template.limits
                },
                template.capabilities.clone(),
            )
            .unwrap();
            let mut graphs = super::super::tests::duration_graphs(4);
            graphs.extend(extra_graphs());
            scheduler.measured_graph_durations(&graphs).unwrap();
            let caps: Vec<usize> = scheduler.prefill_catalog.clone();
            for cap in caps {
                let full_0 = 2_000_000 + cap as u64 * 25_000;
                let quarter_0 = 2_000_000 + (cap / 4).max(1) as u64 * 25_000;
                let full_64k = full_0 + cap as u64 * 8_000;
                observe_prefill(&mut scheduler, cap, cap, 0, full_0);
                observe_prefill(&mut scheduler, cap, (cap / 4).max(1), 0, quarter_0);
                observe_prefill(&mut scheduler, cap, cap, 65_536, full_64k);
            }
            let mut snap_gpu = [None; 16];
            snap_gpu[0] = Some(10_000_000);
            scheduler.observe_execution(
                &ScheduledStep {
                    draft_tokens: 0,
                    kind: GraphKind::Snapshot,
                    batch_capacity: 1,
                    token_capacity: 1,
                    packed_token_capacity: 0,
                    mixed: None,
                    lanes: vec![],
                    requires_feedback: true,
                },
                crate::execution::ExecutionTiming {
                    gpu_ns: snap_gpu,
                    wall_ns: 10_000_000,
                    queued: false,
                    readiness: None,
                },
            );
            scheduler
                .configure_policy(PolicyConfig {
                    checkpoint_extra_work_fraction: 0.05,
                    ..Default::default()
                })
                .unwrap();
            let mut handles = Vec::new();
            for i in 0..4usize {
                let mut spec = super::super::tests::spec(150_000, 1);
                spec.prompt = (0..150_000u32).map(|t| (i as u32) * 200_000 + t).collect();
                spec.message_boundaries = (150..150_000).step_by(150).collect();
                handles.push(scheduler.admit(spec).unwrap());
            }
            let iters = 200;
            let t0 = Instant::now();
            for _ in 0..iters {
                for &h in &handles {
                    let req = scheduler.request(h).unwrap();
                    black_box(reference_checkpoint_selection_uncached(
                        &scheduler, req, false,
                    ));
                }
            }
            let ref_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let t1 = Instant::now();
            for _ in 0..iters {
                let _scope = scheduler.checkpoint_planning_scope();
                for &h in &handles {
                    let req = scheduler.request(h).unwrap();
                    black_box(scheduler.checkpoint_selection_uncached(req, false));
                }
            }
            let opt_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!(
                "| long_affine_4x150k_999b | {ref_us:.2} | {opt_us:.2} | {:.2}x |",
                ref_us / opt_us
            );
        }

        // Scenario 2: High-concurrency C256 step (`PlanningScope` with 256 queued
        // multi-turn prefill lanes, 64 boundaries each, 1 first selection + 6 cut queries
        // per lane matching `policy.rs` candidate evaluation).
        {
            let template = super::super::tests::scheduler(256, 128, 512);
            let mut scheduler = RequestScheduler::new(
                [32; 32],
                SchedulerLimits {
                    max_sequence_tokens: 65_536,
                    prefill_chunk_size: 4096,
                    pages: 65_536,
                    request_slots: 256,
                    snapshots: 512,
                    ..template.limits
                },
                template.capabilities.clone(),
            )
            .unwrap();
            let mut graphs = super::super::tests::duration_graphs(256);
            graphs.extend(extra_graphs());
            scheduler.measured_graph_durations(&graphs).unwrap();
            linear_costs(&mut scheduler);
            scheduler
                .configure_policy(PolicyConfig {
                    checkpoint_extra_work_fraction: 0.05,
                    ..Default::default()
                })
                .unwrap();
            let mut handles = Vec::with_capacity(256);
            for i in 0..256usize {
                let prompt_len = 8_192 + (i % 16) * 256;
                let mut spec = super::super::tests::spec(prompt_len, 1);
                spec.prompt = (0..prompt_len as u32)
                    .map(|t| (i as u32) * 100_000 + t + 1)
                    .collect();
                spec.message_boundaries = (128..prompt_len).step_by(128).collect();
                handles.push(scheduler.admit(spec).unwrap());
            }
            let iters = 100;
            // Reference: old `checkpoint_selection_cached` (uncached catalog build + full
            // `CheckpointAccounting` clone on every hit).
            let t0 = Instant::now();
            for _ in 0..iters {
                let mut cache: HashMap<RequestHandle, (CheckpointAccounting, bool, bool)> =
                    HashMap::new();
                for _pass in 0..6 {
                    for &h in &handles {
                        let req = scheduler.request(h).unwrap();
                        let (acct, _, _) = cache
                            .entry(h)
                            .or_insert_with(|| {
                                reference_checkpoint_selection_uncached(&scheduler, req, false)
                            })
                            .clone();
                        let start = RequestScheduler::prefill_cursor(req);
                        black_box(
                            acct.cuts
                                .iter()
                                .find(|c| c.endpoint > start)
                                .map(|c| c.endpoint),
                        );
                    }
                }
            }
            let ref_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let t1 = Instant::now();
            for _ in 0..iters {
                let _scope = scheduler.checkpoint_planning_scope();
                for _pass in 0..6 {
                    for &h in &handles {
                        let req = scheduler.request(h).unwrap();
                        black_box(scheduler.estimated_checkpoint_cut(req));
                    }
                }
            }
            let opt_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!(
                "| c256_scope_6pass_64b | {ref_us:.2} | {opt_us:.2} | {:.2}x |",
                ref_us / opt_us
            );
        }

        // Scenario 3: VMM-stride pressured 256-lane step (~100 boundaries/req).
        {
            let template = super::super::tests::scheduler(256, 128, 2048);
            let total_pages = 131_072usize;
            let total_snapshots = 2_048u32;
            let alias_pages = 33u32;
            let alias_base = total_pages as u32 - total_snapshots * alias_pages;
            let mut scheduler = RequestScheduler::new(
                [33u8; 32],
                SchedulerLimits {
                    max_sequence_tokens: 65_536,
                    prefill_chunk_size: 4096,
                    pages: total_pages as u32,
                    request_slots: 256,
                    snapshots: total_snapshots,
                    ..template.limits
                },
                template.capabilities.clone(),
            )
            .unwrap();
            let mut graphs = super::super::tests::duration_graphs(256);
            graphs.extend(extra_graphs());
            scheduler.measured_graph_durations(&graphs).unwrap();
            let ranges: Vec<std::ops::Range<u32>> = (0..total_snapshots)
                .map(|i| {
                    let s = alias_base + i * alias_pages;
                    s..(s + alias_pages)
                })
                .collect();
            scheduler.share_snapshot_pages(&ranges).unwrap();
            let mut reserved_snaps = Vec::new();
            for _ in 0..2_000 {
                reserved_snaps.push(scheduler.reserve_snapshot(0).unwrap());
            }
            assert!(scheduler.vmm_snapshot_stride_tokens().is_some());
            linear_costs(&mut scheduler);
            scheduler
                .configure_policy(PolicyConfig {
                    checkpoint_extra_work_fraction: 0.05,
                    ..Default::default()
                })
                .unwrap();
            let mut handles = Vec::with_capacity(256);
            for i in 0..256usize {
                let prompt_len = 8_192;
                let mut spec = super::super::tests::spec(prompt_len, 1);
                spec.prompt = (0..prompt_len as u32)
                    .map(|t| (i as u32) * 100_000 + t + 1)
                    .collect();
                spec.message_boundaries = (80..prompt_len).step_by(80).collect();
                let h = scheduler.admit(spec).unwrap();
                if i % 2 == 1 {
                    scheduler.request_mut(h).unwrap().prefix_tokens = 256;
                }
                handles.push(h);
            }
            let iters = 150;
            let t0 = Instant::now();
            for _ in 0..iters {
                for &h in &handles {
                    let req = scheduler.request(h).unwrap();
                    black_box(reference_checkpoint_selection_uncached(
                        &scheduler, req, false,
                    ));
                }
            }
            let ref_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let t1 = Instant::now();
            for _ in 0..iters {
                let _scope = scheduler.checkpoint_planning_scope();
                for &h in &handles {
                    let req = scheduler.request(h).unwrap();
                    black_box(scheduler.checkpoint_selection_uncached(req, false));
                }
            }
            let opt_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!(
                "| c256_vmm_stride_100b | {ref_us:.2} | {opt_us:.2} | {:.2}x |",
                ref_us / opt_us
            );
            for id in reserved_snaps {
                scheduler.release_snapshot(id);
            }
        }
    }

    #[test]
    #[cfg(debug_assertions)]
    fn planning_scope_stamps_and_refreshes_cost_generations_across_scopes() {
        let mut scheduler = super::super::tests::scheduler(2, 8_192, 64);
        super::super::tests::permissive_checkpoint_costs(
            &mut scheduler,
            2,
            Some(&[64, 128, 256, 512]),
        );
        linear_costs(&mut scheduler);
        let h = scheduler
            .admit(super::super::tests::spec(1_024, 1))
            .unwrap();

        {
            let _scope = scheduler.checkpoint_planning_scope();
            let req = scheduler.request(h).unwrap();
            let _ = scheduler.checkpoint_selection_uncached(req, false);
            let cache = scheduler.checkpoint_selections.borrow();
            let cache = cache.as_ref().expect("active PlanningScope cache");
            assert_eq!(cache.prefill_cost_gen, scheduler.costs.prefill_cost_gen());
            assert_eq!(cache.snapshot_cost_gen, scheduler.costs.snapshot_cost_gen());
            assert!(cache.catalog_plans[0].is_some());
            assert!(cache.snapshot_copy_ns.is_some());
        }
        assert!(scheduler.checkpoint_selections.borrow().is_none());

        let prev_prefill_gen = scheduler.costs.prefill_cost_gen();
        let prev_snapshot_gen = scheduler.costs.snapshot_cost_gen();
        measure(&mut scheduler, GraphKind::Prefill, 128, 123_456);
        measure(&mut scheduler, GraphKind::Snapshot, 1, 65_432);
        assert!(scheduler.costs.prefill_cost_gen() > prev_prefill_gen);
        assert!(scheduler.costs.snapshot_cost_gen() > prev_snapshot_gen);

        {
            let _scope = scheduler.checkpoint_planning_scope();
            let req = scheduler.request(h).unwrap();
            let _ = scheduler.checkpoint_selection_uncached(req, false);
            let cache = scheduler.checkpoint_selections.borrow();
            let cache = cache.as_ref().expect("fresh PlanningScope cache");
            assert_eq!(cache.prefill_cost_gen, scheduler.costs.prefill_cost_gen());
            assert_eq!(cache.snapshot_cost_gen, scheduler.costs.snapshot_cost_gen());
            assert_eq!(cache.snapshot_copy_ns, Some(Some(65_432)));
        }
    }

    #[test]
    fn slot_selection_table_trailing_gate_and_credit_decode_match_reference() {
        use std::hash::Hash;

        // 1. FastKeyHasher order-sensitivity and full key folding.
        let hash_val = |v: &dyn Fn(&mut FastKeyHasher)| {
            let mut h = FastKeyHasher::default();
            v(&mut h);
            h.finish()
        };
        let k_a = PrefixKey {
            consumed_tokens: 128,
            digest: [0x11; 16],
        };
        let k_b = PrefixKey {
            consumed_tokens: 256,
            digest: [0x11; 16],
        };
        let mut d_c = [0x11; 16];
        d_c[15] = 0x12;
        let k_c = PrefixKey {
            consumed_tokens: 128,
            digest: d_c,
        };
        assert_ne!(hash_val(&|h| k_a.hash(h)), hash_val(&|h| k_b.hash(h)));
        assert_ne!(hash_val(&|h| k_a.hash(h)), hash_val(&|h| k_c.hash(h)));
        let h_ab = hash_val(&|h| {
            h.write_u64(1);
            h.write_u64(2);
        });
        let h_ba = hash_val(&|h| {
            h.write_u64(2);
            h.write_u64(1);
        });
        assert_ne!(h_ab, h_ba);

        // 2. SlotSelectionTable parity across dense (0..SLOT_TABLE_CAP), sparse (>= SLOT_TABLE_CAP),
        // generation changes, both `quote_storage` flags, and recycled drops.
        let mut rng: u64 = 0x7777_2026_1213_beef;
        let mut next_u64 = || -> u64 {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            rng.wrapping_mul(0x2545_f491_4f6c_dd1d)
        };
        for round in 0..8usize {
            let mut table = SlotSelectionTable::default();
            let mut oracle: HashMap<(RequestHandle, bool), SelectionEntry> = HashMap::new();
            let slots: [u32; 10] = [0, 1, 7, 128, 1023, 2048, 4095, 32_767, 32_768, 99_999];
            for step in 0..160u64 {
                let slot = slots[(next_u64() as usize) % slots.len()];
                let generation = if (next_u64() % 11) == 0 {
                    u64::MAX
                } else {
                    (next_u64() % 3) + round as u64
                };
                let handle = RequestHandle { slot, generation };
                let quote = (next_u64() & 1) == 0;
                let entry = (
                    CheckpointAccounting {
                        demand_epoch: step + 1,
                        extra_spent_ns: step * 17,
                        ..CheckpointAccounting::default()
                    },
                    (step & 2) != 0,
                    (step & 4) != 0,
                );
                table.insert(handle, quote, entry.clone());
                if (slot as usize) < SLOT_TABLE_CAP {
                    oracle.retain(|&(h, q), _| {
                        !(h.slot == slot && q == quote && h.generation != generation)
                    });
                }
                oracle.insert((handle, quote), entry);

                for &probe_slot in &slots {
                    for probe_q in [false, true] {
                        let probe_gen = (next_u64() % 3) + round as u64;
                        let probe_h = RequestHandle {
                            slot: probe_slot,
                            generation: probe_gen,
                        };
                        assert_eq!(
                            table.get(probe_h, probe_q),
                            oracle.get(&(probe_h, probe_q))
                        );
                    }
                }
            }
            drop(table);
            // Next scope must start completely empty despite buffer recycling!
            let fresh = SlotSelectionTable::default();
            for &probe_slot in &slots {
                for probe_q in [false, true] {
                    for g in [0, 1, 2, round as u64, u64::MAX] {
                        assert!(
                            fresh
                                .get(
                                    RequestHandle {
                                        slot: probe_slot,
                                        generation: g,
                                    },
                                    probe_q
                                )
                                .is_none()
                        );
                    }
                }
            }
        }

        // 3. credit_checkpoint_decode parity against verbatim O(B * |generated|) reference across
        // 32 decode lanes + mixed prefill lanes + multi-token MTP outputs + stale-generation events.
        let mut sched_opt = super::super::tests::scheduler(48, 8_192, 64);
        let mut sched_ref = super::super::tests::scheduler(48, 8_192, 64);
        let mut handles = Vec::new();
        for i in 0..36usize {
            let h1 = sched_opt
                .admit(super::super::tests::spec(64 + (i % 4) * 16, 16))
                .unwrap();
            let h2 = sched_ref
                .admit(super::super::tests::spec(64 + (i % 4) * 16, 16))
                .unwrap();
            assert_eq!(h1, h2);
            handles.push(h1);
        }
        let mut lanes = Vec::new();
        let mut useful = vec![0u64; sched_opt.slots.len()];
        let mut generated = Vec::new();
        for (idx, &h) in handles.iter().enumerate() {
            let is_prefill = idx == 0;
            lanes.push(ScheduledLane {
                request: h,
                start_position: 64,
                tokens: 1,
            });
            if !is_prefill {
                let toks = ((idx % 5) + 1) as u64;
                useful[h.slot as usize] = if idx % 11 == 0 { 0 } else { toks };
                for k in 0..toks {
                    generated.push(GeneratedToken {
                        request: h,
                        token: 100 + k as u32,
                        finished: false,
                    });
                }
            }
        }
        // Inject a stale-generation event for slot 1 to prove exact generation filtering.
        generated.push(GeneratedToken {
            request: RequestHandle {
                slot: handles[1].slot,
                generation: handles[1].generation.wrapping_add(77),
            },
            token: 999,
            finished: false,
        });
        let step = ScheduledStep {
            kind: GraphKind::Mixed,
            batch_capacity: lanes.len(),
            token_capacity: lanes.len(),
            packed_token_capacity: 0,
            draft_tokens: 4,
            mixed: Some(MixedStep {
                prefill_capacity: 64,
                prefill_row: Some(0),
                speculative: true,
            }),
            lanes,
            requires_feedback: false,
        };
        let mut gpu_ns = [None; 16];
        gpu_ns[0] = Some(12_345_678);
        let timing = crate::execution::ExecutionTiming {
            gpu_ns,
            readiness: None,
            wall_ns: 12_345_678,
            queued: false,
        };
        sched_opt.credit_checkpoint_decode(&step, &useful, &generated, timing);
        // Reference verbatim O(B * |generated|) calculation:
        let total: u128 = useful.iter().map(|&t| u128::from(t)).sum();
        let work = 12_345_678u64;
        for (row, lane) in step.lanes.iter().enumerate() {
            if step.lane_kind(row).is_prefill() || useful[lane.request.slot as usize] == 0 {
                continue;
            }
            let output = generated
                .iter()
                .filter(|event| event.request == lane.request)
                .count();
            let credit = ((u128::from(work) * output as u128) / total) as u64;
            sched_ref
                .request_mut(lane.request)
                .unwrap()
                .checkpoints
                .productive_decode_ns += credit;
        }
        for &h in &handles {
            assert_eq!(
                sched_opt.request(h).unwrap().checkpoints.productive_decode_ns,
                sched_ref.request(h).unwrap().checkpoints.productive_decode_ns,
                "decode credit diverged for {h:?}"
            );
        }
    }

    #[test]
    #[ignore = "CPU release microbenchmark for checkpoints PlanningScope, TrailingAnchorGate, and credit_checkpoint_decode"]
    fn bench_checkpoints_max_lanes_planning_and_decode_credit_scaling() {
        use std::hint::black_box;
        use std::time::Instant;

        const B: usize = REQUEST_LANES; // 512 lanes/rank (C2048 across 4 DP-EP ranks)
        const DRAFT: usize = 4;
        let mut scheduler = super::super::tests::scheduler(B, 32_768, 128);
        super::super::tests::permissive_checkpoint_costs(
            &mut scheduler,
            B,
            Some(&[64, 128, 256, 512]),
        );
        linear_costs(&mut scheduler);

        let mut handles = Vec::with_capacity(B);
        for i in 0..B {
            let mut s = super::super::tests::spec(512 + (i % 8) * 64, 16);
            s.message_boundaries = vec![128, 256, 384, 512];
            handles.push(scheduler.admit(s).unwrap());
        }

        // Scenario 1: Repeated PlanningScope waves across 512 active requests/rank (cached
        // selection + next_checkpoint_cut queries on every wave).
        let t_scope = Instant::now();
        let mut scope_chk = 0u64;
        for _ in 0..32 {
            let _scope = scheduler.checkpoint_planning_scope();
            for &h in &handles {
                let req = scheduler.request(h).unwrap();
                if let Some(cut) = scheduler.estimated_checkpoint_cut(req) {
                    scope_chk = scope_chk.wrapping_add(cut as u64);
                }
                if let Some(cut) = scheduler.estimated_checkpoint_cut(req) {
                    scope_chk = scope_chk.wrapping_add(cut as u64);
                }
                if let Some(cut) = scheduler.checkpoint_cut(req) {
                    scope_chk = scope_chk.wrapping_add(cut as u64);
                }
            }
        }
        let scope_ms = t_scope.elapsed().as_secs_f64() * 1e3;

        // Scenario 2: credit_checkpoint_decode at 512 lanes/rank with MTP4 (2,560 generated events/step x 64 steps).
        let mut lanes = Vec::with_capacity(B);
        let mut useful = vec![0u64; scheduler.slots.len()];
        let mut generated = Vec::with_capacity(B * (DRAFT + 1));
        for (idx, &h) in handles.iter().enumerate() {
            lanes.push(ScheduledLane {
                request: h,
                start_position: 512,
                tokens: 1,
            });
            let toks = (DRAFT + 1) as u64;
            useful[h.slot as usize] = toks;
            for k in 0..toks {
                generated.push(GeneratedToken {
                    request: h,
                    token: (idx as u32) * 16 + k as u32,
                    finished: false,
                });
            }
        }
        let step = ScheduledStep {
            kind: GraphKind::Decode,
            batch_capacity: B,
            token_capacity: B,
            packed_token_capacity: 0,
            draft_tokens: DRAFT,
            mixed: None,
            lanes,
            requires_feedback: false,
        };
        let mut gpu_ns = [None; 16];
        gpu_ns[0] = Some(8_500_000);
        let timing = crate::execution::ExecutionTiming {
            gpu_ns,
            readiness: None,
            wall_ns: 8_500_000,
            queued: false,
        };
        let t_credit = Instant::now();
        for _ in 0..64 {
            scheduler.credit_checkpoint_decode(&step, &useful, &generated, timing);
        }
        let credit_ms = t_credit.elapsed().as_secs_f64() * 1e3;
        let credit_chk: u64 = handles
            .iter()
            .map(|&h| scheduler.request(h).unwrap().checkpoints.productive_decode_ns)
            .fold(0u64, u64::wrapping_add);

        // Scenario 3: TrailingAnchorGate steady-state record/probe storm (8,192 keys x 4 rounds).
        let mut gate = TrailingAnchorGate::default();
        let keys: Vec<PrefixKey> = (0..4_096u64)
            .map(|i| {
                let mut d = [0u8; 16];
                d[0..8].copy_from_slice(&(i + 1).to_le_bytes());
                d[8..16].copy_from_slice(&(i.wrapping_mul(0x9e37_79b9)).to_le_bytes());
                PrefixKey {
                    consumed_tokens: 256 + (i % 64),
                    digest: d,
                }
            })
            .collect();
        let t_gate = Instant::now();
        let mut gate_chk = 0u64;
        for round in 0..4u64 {
            for (i, &k) in keys.iter().enumerate() {
                let id = CheckpointId::new(round * 10_000 + i as u64 + 1);
                gate.record_probed_anchor(id);
                gate.record_suppressed(id, k, k.consumed_tokens + 16);
                gate_chk += u64::from(gate.is_suppressed_endpoint(id));
                gate_chk += u64::from(gate.skipped_anchor_missed(&k, k.consumed_tokens + 20));
                gate_chk += u64::from(gate.take_probed_anchor(id));
            }
        }
        let gate_ms = t_gate.elapsed().as_secs_f64() * 1e3;

        black_box((scope_chk, credit_chk, gate_chk));
        println!(
            "CHECKPOINTS_BENCH scope_ms={scope_ms:.3} credit_ms={credit_ms:.3} gate_ms={gate_ms:.3} chk=({scope_chk},{credit_chk},{gate_chk})"
        );
    }

    #[test]
    fn cold_burst_interpolates_intermediate_prefill_capacities_without_packed_prefill() {
        let make_cold_wide_scheduler = || {
            let template = super::super::tests::scheduler(2, 128, 32);
            let mut scheduler = RequestScheduler::new(
                [7; 32],
                SchedulerLimits {
                    max_sequence_tokens: 16_384,
                    prefill_chunk_size: 4096,
                    pages: 4096,
                    ..template.limits
                },
                template.capabilities.clone(),
            )
            .unwrap();
            let prefill_caps = [256usize, 512, 1024, 2048, 3072, 4096];
            let term_caps = [512usize, 1024, 2048, 3072, 4096];
            scheduler.prefill_graphs(&prefill_caps).unwrap();
            scheduler.terminal_prefill_graphs(&term_caps).unwrap();
            let mut graphs = super::super::tests::duration_graphs(2);
            let base_pf = graphs
                .iter()
                .find(|g| g.kind == GraphKind::Prefill)
                .cloned()
                .unwrap();
            graphs.retain(|g| !g.kind.is_prefill());
            for &cap in &prefill_caps {
                let mut g = base_pf.clone();
                g.name = format!("prefill{cap}");
                g.kind = GraphKind::Prefill;
                g.batch_capacity = 1;
                g.token_capacity = cap;
                g.packed_token_capacity = 0;
                graphs.push(g);
            }
            for &cap in &term_caps {
                let mut g = base_pf.clone();
                g.name = format!("terminal_prefill{cap}");
                g.kind = GraphKind::TerminalPrefill;
                g.batch_capacity = 1;
                g.token_capacity = cap;
                g.packed_token_capacity = 0;
                graphs.push(g);
            }
            // Register an unmeasured packed terminal prefill graph to prove interpolation
            // works even while packed prefill has not yet had an unshadowed observation.
            let mut packed = base_pf;
            packed.name = "packed-terminal-prefill-b4-w128-p512".to_owned();
            packed.kind = GraphKind::TerminalPrefill;
            packed.batch_capacity = 4;
            packed.token_capacity = 128;
            packed.packed_token_capacity = 512;
            graphs.push(packed);
            scheduler.graph_durations(&graphs).unwrap();
            // Snapshot(1) already measured (e.g. carried over across catalog swap).
            measure(&mut scheduler, GraphKind::Snapshot, 1, 120_000);
            scheduler
        };

        let make_spec = || {
            let mut spec = super::super::tests::spec(2700, 16);
            spec.preserve_message_anchor = false;
            spec.message_boundaries = vec![918, 1131, 1304, 2698];
            spec
        };

        // Case A: Only `prefill3072` measured (single point, no `512` and no decode floor).
        // Must NOT invent unanchored zero-intercept estimates for 1024/2048.
        let mut s_single = make_cold_wide_scheduler();
        measure(&mut s_single, GraphKind::Prefill, 3072, 200_000_000);
        let h_single = s_single.admit(make_spec()).unwrap();
        let (_, unknown_single, _) =
            s_single.checkpoint_selection(s_single.request(h_single).unwrap());
        assert!(
            unknown_single,
            "single measured prefill capacity without lower peer or decode floor must stay unknown"
        );

        // Case B: `prefill3072` (200 ms) + `terminal_prefill512` (35 ms) measured; `1024`,
        // `2048`, and packed prefill remain unmeasured (0 ns). Bracketed interpolation must
        // price `1024` (68 ms) and `2048` (134 ms), drop the 2-token `raw_anchor` tail to
        // `2700`, and unlock the shared `918` `Message` checkpoint with `unknown == false`.
        let mut s_bracket = make_cold_wide_scheduler();
        measure(&mut s_bracket, GraphKind::Prefill, 3072, 200_000_000);
        measure(&mut s_bracket, GraphKind::TerminalPrefill, 512, 35_000_000);
        let costs_b = s_bracket.prefill_catalog_costs_for(false);
        let pred_cap = |costs: &[PrefillCatalogCost], cap: usize| {
            costs
                .iter()
                .find(|c| c.capacity == cap)
                .and_then(|c| c.non_terminal)
                .map(|p| p.predict(cap, 0))
        };
        assert_eq!(pred_cap(&costs_b, 256), Some(18_500_000));
        assert_eq!(pred_cap(&costs_b, 512), Some(35_000_000));
        assert_eq!(pred_cap(&costs_b, 1024), Some(68_000_000));
        assert_eq!(pred_cap(&costs_b, 2048), Some(134_000_000));
        assert_eq!(pred_cap(&costs_b, 3072), Some(200_000_000));
        assert_eq!(pred_cap(&costs_b, 4096), None);

        let h_bracket = s_bracket.admit(make_spec()).unwrap();
        let (sel_b, unknown_b, _) =
            s_bracket.checkpoint_selection(s_bracket.request(h_bracket).unwrap());
        assert!(
            !unknown_b,
            "bracketed solo prefill peers (512 + 3072) must eliminate unknown_cost on 2700-tok prompt"
        );
        assert!(
            sel_b
                .cuts
                .iter()
                .any(|c| c.endpoint == 918 && c.role == RetentionRole::Message),
            "shared 918 Message boundary must be scheduled without packed prefill: {:?}",
            sel_b.cuts
        );
        assert!(
            sel_b
                .cuts
                .iter()
                .any(|c| c.endpoint == 2700 && c.role == RetentionRole::Anchor),
            "non-reasoning 2-token trailing anchor must still budget-drop to prompt end: {:?}",
            sel_b.cuts
        );

        // Once authoritative solo `Prefill(1024)` is observed, it must immediately supersede
        // the interpolated estimate.
        measure(&mut s_bracket, GraphKind::Prefill, 1024, 77_000_000);
        let costs_b_after = s_bracket.prefill_catalog_costs_for(false);
        assert_eq!(pred_cap(&costs_b_after, 1024), Some(77_000_000));

        // Case C: `prefill3072` (200 ms) + `Decode(1)` floor (6.6 ms) measured; `512`,
        // `1024`, `2048`, and packed prefill all unmeasured. Decode-floor interpolation must
        // price `256..2048` with positive intercept and unlock `918` `Message` capture.
        let mut s_floor = make_cold_wide_scheduler();
        measure(&mut s_floor, GraphKind::Prefill, 3072, 200_000_000);
        measure(&mut s_floor, GraphKind::Decode, 1, 6_600_000);
        let costs_f = s_floor.prefill_catalog_costs_for(false);
        assert_eq!(pred_cap(&costs_f, 1024), Some(71_066_666));
        assert_eq!(pred_cap(&costs_f, 2048), Some(135_533_333));
        assert_eq!(pred_cap(&costs_f, 4096), None);
        let h_floor = s_floor.admit(make_spec()).unwrap();
        let (sel_f, unknown_f, _) = s_floor.checkpoint_selection(s_floor.request(h_floor).unwrap());
        assert!(
            !unknown_f,
            "prefill3072 + decode floor must eliminate unknown_cost on 2700-tok prompt"
        );
        assert!(
            sel_f
                .cuts
                .iter()
                .any(|c| c.endpoint == 918 && c.role == RetentionRole::Message),
            "shared 918 Message boundary must be scheduled via decode-floor interpolation: {:?}",
            sel_f.cuts
        );
    }

    #[test]
    fn catalog_peer_interpolation_preserves_bounds_scored_isolation_and_monotonicity() {
        // Non-monotonic peers (`t_hi <= t_lo`) clamp safely to `t_hi.max(1)`.
        assert_eq!(
            interpolate_catalog_peer_predictor(&[(512, 100_000), (2048, 80_000)], 1024, None)
                .map(|p| p.predict(1024, 0)),
            Some(80_000)
        );
        // Decode floor above `t_hi` clamps safely to `t_hi.max(1)`.
        assert_eq!(
            interpolate_catalog_peer_predictor(&[(2048, 50_000)], 1024, Some(90_000))
                .map(|p| p.predict(1024, 0)),
            Some(50_000)
        );
        // No upward extrapolation above largest measured anchor even with two anchors + floor.
        assert!(
            interpolate_catalog_peer_predictor(
                &[(512, 35_000_000), (3072, 200_000_000)],
                4096,
                Some(6_600_000),
            )
            .is_none()
        );
        // Near-`u64::MAX` anchors interpolate in `u128` without overflow.
        assert_eq!(
            interpolate_catalog_peer_predictor(
                &[(512, u64::MAX - 10), (1536, u64::MAX)],
                1024,
                None
            )
            .map(|p| p.predict(1024, 0)),
            Some(u64::MAX - 5)
        );
        // Zero capacity / empty anchors always return `None`.
        assert!(interpolate_catalog_peer_predictor(&[(512, 10_000)], 0, Some(1_000)).is_none());
        assert!(interpolate_catalog_peer_predictor(&[], 512, Some(1_000)).is_none());

        // `ScoredPrefill` must remain isolated from ordinary prefill interpolation.
        let mut scheduler = walk_scheduler(true);
        measure(&mut scheduler, GraphKind::Prefill, 128, 90_000);
        measure(&mut scheduler, GraphKind::Prefill, 512, 410_000);
        measure(&mut scheduler, GraphKind::ScoredPrefill, 128, 100_000);
        measure(&mut scheduler, GraphKind::ScoredPrefill, 256, 0);
        measure(&mut scheduler, GraphKind::ScoredPrefill, 512, 500_000);
        let scored_costs = scheduler.prefill_catalog_costs_for(true);
        assert!(
            scored_costs
                .iter()
                .find(|c| c.capacity == 256)
                .unwrap()
                .non_terminal
                .is_none(),
            "ScoredPrefill must not interpolate unmeasured intermediate capacities"
        );
    }
}
