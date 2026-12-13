/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Fixed-capacity, two-choice four-way row storage for immutable embedding tables.

use crate::Result;
use std::{
    collections::HashMap,
    sync::{Arc, Condvar, Mutex},
};

const WAYS: usize = 4;
const PINNED: u64 = 1 << 63;
const CLOCK_MASK: u64 = !PINNED;
/// Maximum independent shards for [`SharedRowCache`]. Power of two so shard routing is a mask.
pub(super) const MAX_SHARED_SHARDS: usize = 64;

#[derive(Clone, Copy)]
struct Entry {
    id: i64,
    accessed: u64,
}

enum Victim {
    /// Target `id` is already resident in `slot` (update in place).
    Resident(usize),
    /// Empty way chosen via power-of-two-choices placement.
    Empty(usize),
    /// Both candidate sets are full; `slot` is the lowest `(frequency, accessed)` unpinned way.
    Evict {
        slot: usize,
        frequency: u8,
        accessed: u64,
    },
    /// Every way across both candidate sets is currently pinned.
    AllPinned,
}

pub(super) struct RowCache {
    entries: Vec<Entry>,
    payload: Vec<u8>,
    row_bytes: usize,
    sets: usize,
    clock: u64,
    frequency: Frequency,
}

/// Bounded approximate usage counts, including requests that miss the row cache.
struct Frequency {
    counters: Vec<u8>,
    samples: usize,
}

#[inline]
fn row_hash(id: i64) -> u64 {
    twox_hash::XxHash3_64::oneshot(&id.to_le_bytes())
}

impl Frequency {
    #[inline]
    fn indices_from_hash(&self, hash: u64) -> [usize; 4] {
        let width = self.counters.len() / 4;
        std::array::from_fn(|i| {
            i * width + (hash.rotate_right(i as u32 * 16) as usize & (width - 1))
        })
    }

    #[inline]
    fn estimate_hash(&self, hash: u64) -> u8 {
        self.indices_from_hash(hash)
            .map(|i| self.counters[i])
            .into_iter()
            .min()
            .unwrap()
    }

    #[inline]
    fn estimate(&self, id: i64) -> u8 {
        self.estimate_hash(row_hash(id))
    }

    #[inline]
    fn observe_hash(&mut self, hash: u64) {
        self.samples += 1;
        if self.samples >= self.counters.len() * 10 {
            for value in &mut self.counters {
                *value /= 2;
            }
            self.samples = 0;
        }
        for index in self.indices_from_hash(hash) {
            self.counters[index] = self.counters[index].saturating_add(1);
        }
    }

    #[cfg(test)]
    fn observe(&mut self, id: i64) {
        self.observe_hash(row_hash(id));
    }
}

pub(super) struct Insertion {
    pub added: bool,
    pub evicted: bool,
}

impl RowCache {
    pub fn new(budget: usize, rows: usize, row_bytes: usize) -> Result<Self> {
        let history_bytes = (budget / 64).clamp(16, 1 << 20).next_power_of_two();
        let payload_budget = budget
            .checked_sub(history_bytes)
            .ok_or("embedding row cache budget cannot hold usage counters")?;
        let set_bytes = row_bytes
            .checked_add(size_of::<Entry>())
            .and_then(|n| n.checked_mul(WAYS))
            .ok_or("embedding row cache size overflow")?;
        let sets = (payload_budget / set_bytes).min(rows.div_ceil(WAYS));
        if sets == 0 {
            return Err("embedding row cache budget cannot hold one four-row set".into());
        }
        let capacity = sets * WAYS;
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(capacity)
            .map_err(|e| format!("embedding row cache index: {e}"))?;
        entries.resize(
            capacity,
            Entry {
                id: -1,
                accessed: 0,
            },
        );
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(capacity * row_bytes)
            .map_err(|e| format!("embedding row cache payload: {e}"))?;
        payload.resize(capacity * row_bytes, 0);
        // Commit every host page before the integrated GPU's KV budget reads
        // MemAvailable. A lazily zeroed allocation would leave that budget too large.
        for page in payload.chunks_mut(4096) {
            unsafe { page.as_mut_ptr().write_volatile(0) };
        }
        let mut counters = Vec::new();
        counters
            .try_reserve_exact(history_bytes)
            .map_err(|e| format!("embedding row cache usage counters: {e}"))?;
        counters.resize(history_bytes, 0);
        for page in counters.chunks_mut(4096) {
            unsafe { page.as_mut_ptr().write_volatile(0) };
        }
        Ok(Self {
            entries,
            payload,
            row_bytes,
            sets,
            clock: 0,
            frequency: Frequency {
                counters,
                samples: 0,
            },
        })
    }

    pub fn capacity(&self) -> usize {
        self.entries.len()
    }

    pub fn bytes(&self) -> usize {
        self.entries.capacity() * size_of::<Entry>()
            + self.payload.capacity()
            + self.frequency.counters.capacity()
    }

    /// Primary and optional distinct secondary four-way candidate sets for `id`.
    /// When the cache holds only one set, `secondary` is `None`.
    #[inline]
    fn candidate_sets_from_hash(
        &self,
        hash: u64,
    ) -> (std::ops::Range<usize>, Option<std::ops::Range<usize>>) {
        let sets = self.sets;
        let primary_set = hash as usize % sets;
        let primary_start = primary_set * WAYS;
        let secondary = (sets > 1).then(|| {
            let step = ((hash >> 32) as usize % (sets - 1)) + 1;
            let sum = primary_set + step;
            let secondary_set = if sum >= sets { sum - sets } else { sum };
            let secondary_start = secondary_set * WAYS;
            secondary_start..secondary_start + WAYS
        });
        (primary_start..primary_start + WAYS, secondary)
    }

    #[cfg(test)]
    fn candidate_sets(&self, id: i64) -> (std::ops::Range<usize>, Option<std::ops::Range<usize>>) {
        self.candidate_sets_from_hash(row_hash(id))
    }

    #[inline]
    fn find_slot_with_hash(&self, id: i64, hash: u64) -> Option<usize> {
        let (primary, secondary) = self.candidate_sets_from_hash(hash);
        if let Some(slot) = primary.clone().find(|&slot| self.entries[slot].id == id) {
            return Some(slot);
        }
        secondary.and_then(|set| set.clone().find(|&slot| self.entries[slot].id == id))
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1) & CLOCK_MASK;
        self.clock
    }

    fn is_pinned(&self, entry: Entry) -> bool {
        entry.id >= 0
            && (entry.accessed & PINNED) != 0
            && self.clock.saturating_sub(entry.accessed & CLOCK_MASK) < self.entries.len() as u64
    }

    pub fn get(&mut self, id: i64) -> Option<&[u8]> {
        let hash = row_hash(id);
        self.frequency.observe_hash(hash);
        let slot = self.find_slot_with_hash(id, hash)?;
        let now = self.tick();
        // Consuming a row clears any advisory pin so normal frequency/recency rules manage it.
        self.entries[slot].accessed = now;
        Some(&self.payload[slot * self.row_bytes..(slot + 1) * self.row_bytes])
    }

    /// Protect an already-resident row against eviction until consumed or one cache turnover passes.
    pub fn pin_if_present(&mut self, id: i64) -> bool {
        let hash = row_hash(id);
        let Some(slot) = self.find_slot_with_hash(id, hash) else {
            return false;
        };
        let now = self.tick();
        self.entries[slot].accessed = now | PINNED;
        true
    }

    pub fn insert(&mut self, id: i64, weights: &[u8], scales: &[u8]) -> Insertion {
        debug_assert!(id >= 0);
        debug_assert_eq!(weights.len() + scales.len(), self.row_bytes);
        let hash = row_hash(id);
        let now = self.tick();
        let Some(slot) = self.admit(id, hash, now) else {
            return Insertion {
                added: false,
                evicted: false,
            };
        };
        let previous = self.entries[slot].id;
        self.entries[slot] = Entry { id, accessed: now };
        self.fill(slot, weights, scales);
        Insertion {
            added: previous == -1,
            evicted: previous >= 0 && previous != id,
        }
    }

    /// Admit an advisory-prefetched row without requiring prior frequency, pinning it until
    /// consumed or aged out. Declines admission if every way in both candidate sets is already
    /// pinned.
    pub fn insert_advisory(&mut self, id: i64, weights: &[u8], scales: &[u8]) -> Insertion {
        debug_assert!(id >= 0);
        debug_assert_eq!(weights.len() + scales.len(), self.row_bytes);
        let hash = row_hash(id);
        let slot = match self.victim(id, hash) {
            Victim::Resident(slot) | Victim::Empty(slot) | Victim::Evict { slot, .. } => slot,
            Victim::AllPinned => {
                return Insertion {
                    added: false,
                    evicted: false,
                };
            }
        };
        let previous = self.entries[slot];
        let now = self.tick();
        self.entries[slot] = Entry {
            id,
            accessed: now | PINNED,
        };
        self.fill(slot, weights, scales);
        Insertion {
            added: previous.id == -1,
            evicted: previous.id >= 0 && previous.id != id,
        }
    }

    fn victim(&self, id: i64, hash: u64) -> Victim {
        let (primary, secondary) = self.candidate_sets_from_hash(hash);
        // 1 & 2. Single pass per set: update in place if already resident, while tracking
        //        the first empty way and occupancy for power-of-two-choices placement
        //        (breaking ties toward primary to maximize first-probe hits).
        let mut free_primary = None;
        let mut occ_primary = 0usize;
        for (way, entry) in self.entries[primary.clone()].iter().enumerate() {
            let slot = primary.start + way;
            if entry.id == id {
                return Victim::Resident(slot);
            }
            if entry.id < 0 {
                free_primary.get_or_insert(slot);
            } else {
                occ_primary += 1;
            }
        }
        let mut free_secondary = None;
        let mut occ_secondary = usize::MAX;
        if let Some(ref sec) = secondary {
            occ_secondary = 0;
            for (way, entry) in self.entries[sec.clone()].iter().enumerate() {
                let slot = sec.start + way;
                if entry.id == id {
                    return Victim::Resident(slot);
                }
                if entry.id < 0 {
                    free_secondary.get_or_insert(slot);
                } else {
                    occ_secondary += 1;
                }
            }
        }
        match (free_primary, free_secondary) {
            (Some(s1), Some(s2)) => {
                return Victim::Empty(if occ_secondary < occ_primary { s2 } else { s1 });
            }
            (Some(s1), None) => return Victim::Empty(s1),
            (None, Some(s2)) => return Victim::Empty(s2),
            (None, None) => {}
        }
        // 3. Both candidate sets are full: pick the lowest `(frequency, accessed)` unpinned way.
        //    Pinned entries are never evicted by `admit` or `insert_advisory`, so skip their
        //    frequency-sketch hash completely.
        let mut best: Option<(usize, u8, u64)> = None;
        let mut consider_set = |range: std::ops::Range<usize>| {
            for (way, &entry) in self.entries[range.clone()].iter().enumerate() {
                if self.is_pinned(entry) {
                    continue;
                }
                let freq = self.frequency.estimate(entry.id);
                let accessed = entry.accessed & CLOCK_MASK;
                let better = match best {
                    None => true,
                    Some((_, best_freq, best_accessed)) => {
                        (freq, accessed) < (best_freq, best_accessed)
                    }
                };
                if better {
                    best = Some((range.start + way, freq, accessed));
                }
            }
        };
        consider_set(primary);
        if let Some(sec) = secondary {
            consider_set(sec);
        }
        match best {
            Some((slot, frequency, accessed)) => Victim::Evict {
                slot,
                frequency,
                accessed,
            },
            None => Victim::AllPinned,
        }
    }

    fn admit(&self, id: i64, hash: u64, accessed: u64) -> Option<usize> {
        match self.victim(id, hash) {
            Victim::Resident(slot) | Victim::Empty(slot) => Some(slot),
            Victim::AllPinned => None,
            Victim::Evict {
                slot,
                frequency,
                accessed: victim_accessed,
            } => ((self.frequency.estimate_hash(hash), accessed) >= (frequency, victim_accessed))
                .then_some(slot),
        }
    }

    #[inline]
    fn fill(&mut self, slot: usize, weights: &[u8], scales: &[u8]) {
        let row = &mut self.payload[slot * self.row_bytes..(slot + 1) * self.row_bytes];
        row[..weights.len()].copy_from_slice(weights);
        row[weights.len()..].copy_from_slice(scales);
    }

    #[cfg(test)]
    pub(super) fn truncate_payload_for_test(&mut self) {
        self.payload.clear();
    }
}

#[inline]
fn shared_shard_index(hash: u64, shard_mask: usize) -> usize {
    // Golden-ratio odd multiplier decorrelates top shard bits from intra-shard
    // `hash % sets` and `(hash >> 32) % (sets - 1)` candidate-set placement.
    ((hash.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 58) as usize & shard_mask
}

enum InflightOutcome {
    Loading,
    /// Fetched `[weights || scales]` bytes (`row_bytes` long) published to coalesced waiters.
    Ready(Box<[u8]>),
    /// Owner failed or panicked before publishing; waiters fall back to fetching the row directly.
    Failed,
}

/// Single-flight rendezvous for an in-flight disk miss shared across concurrent ranks.
pub(super) struct InflightRow {
    state: Mutex<InflightOutcome>,
    ready: Condvar,
}

/// Upper bound on how long a coalesced waiter blocks on a sibling rank's in-flight disk fetch
/// before falling back to an independent fetch of its own. Bounds worst-case stall propagation
/// if a sibling worker hangs while staying orders of magnitude above normal NVMe miss latency.
pub(super) const INFLIGHT_WAIT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// Result of waiting on a sibling rank's in-flight disk miss.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum WaitCopyOutcome {
    /// Owner published the row and its `[weights || scales]` bytes were copied into `out`.
    Ready,
    /// Owner failed or panicked before publishing; caller should fall back to fetching directly.
    Failed,
    /// Owner stayed in `Loading` past the wait budget; caller should record a timeout and fall back.
    TimedOut,
}

impl InflightRow {
    fn new() -> Self {
        Self {
            state: Mutex::new(InflightOutcome::Loading),
            ready: Condvar::new(),
        }
    }

    fn publish_ready(&self, bytes: Box<[u8]>) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        *guard = InflightOutcome::Ready(bytes);
        drop(guard);
        self.ready.notify_all();
    }

    fn publish_failed(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(*guard, InflightOutcome::Loading) {
            *guard = InflightOutcome::Failed;
        }
        drop(guard);
        self.ready.notify_all();
    }

    /// Blocks up to [`INFLIGHT_WAIT_TIMEOUT`] for the owner to finish fetching this row. Copies
    /// `[weights || scales]` into `out` and returns `true` on success, or returns `false` if the
    /// owner failed, panicked, or timed out (routing the caller to its own fallback fetch).
    #[cfg(test)]
    pub(super) fn wait_copy(&self, out: &mut [u8]) -> bool {
        self.wait_copy_timeout(out, INFLIGHT_WAIT_TIMEOUT) == WaitCopyOutcome::Ready
    }

    pub(super) fn wait_copy_timeout(
        &self,
        out: &mut [u8],
        timeout: std::time::Duration,
    ) -> WaitCopyOutcome {
        let deadline = std::time::Instant::now() + timeout;
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match &*guard {
                InflightOutcome::Loading => {
                    let Some(remaining) = deadline.checked_duration_since(std::time::Instant::now())
                    else {
                        return WaitCopyOutcome::TimedOut;
                    };
                    if remaining.is_zero() {
                        return WaitCopyOutcome::TimedOut;
                    }
                    let (next, wait_res) = self
                        .ready
                        .wait_timeout(guard, remaining)
                        .unwrap_or_else(|e| e.into_inner());
                    guard = next;
                    if wait_res.timed_out() && matches!(*guard, InflightOutcome::Loading) {
                        return WaitCopyOutcome::TimedOut;
                    }
                }
                InflightOutcome::Ready(bytes) => {
                    debug_assert_eq!(bytes.len(), out.len());
                    out.copy_from_slice(bytes);
                    return WaitCopyOutcome::Ready;
                }
                InflightOutcome::Failed => return WaitCopyOutcome::Failed,
            }
        }
    }
}

struct ShardState {
    cache: RowCache,
    inflight: HashMap<i64, Arc<InflightRow>>,
}

struct Shard {
    state: Mutex<ShardState>,
}

/// Claim on an in-flight row registered by the rank that won single-flight ownership.
struct OwnedMissClaim {
    shard: usize,
    id: i64,
    inflight: Arc<InflightRow>,
}

/// RAII guard for all in-flight row misses owned by one rank during a gather or advisory warm.
///
/// If dropped without calling [`Self::publish_all`] or [`Self::publish_and_insert_advisory`]
/// (e.g. disk I/O error or unwind), removes every remaining claim from its shard and wakes
/// coalesced waiters with `Failed` so no sibling rank can hang.
pub(super) struct OwnedMissGuard<'a> {
    cache: &'a SharedRowCache,
    claims: Vec<OwnedMissClaim>,
}

impl OwnedMissGuard<'_> {
    /// Removes every owned claim from its shard's in-flight table and publishes fetched bytes
    /// to any coalesced sibling ranks. Because `claims` is grouped by shard, each touched shard
    /// lock is acquired once and released before waking waiters (zero lock nesting).
    ///
    /// Panic-safety: `self.claims` stays owned across shard removal and payload packing; each
    /// claim is popped only immediately before the infallible `publish_ready` call, so any
    /// panic leaves all unpublished claims in `self.claims` for `Drop` to wake as `Failed`.
    pub(super) fn publish_all(
        mut self,
        miss_output: &[u8],
        count: usize,
        weights: usize,
        scales: usize,
    ) {
        debug_assert_eq!(self.claims.len(), count);
        let row_bytes = weights + scales;
        let mut begin = 0usize;
        while begin < self.claims.len() {
            let shard_idx = self.claims[begin].shard;
            let mut end = begin + 1;
            while end < self.claims.len() && self.claims[end].shard == shard_idx {
                end += 1;
            }
            {
                let mut state = self.cache.shards[shard_idx]
                    .state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                for claim in &self.claims[begin..end] {
                    if state
                        .inflight
                        .get(&claim.id)
                        .is_some_and(|existing| Arc::ptr_eq(existing, &claim.inflight))
                    {
                        state.inflight.remove(&claim.id);
                    }
                }
            }
            begin = end;
        }
        // Shard locks are now released and map entries are removed. Pop from the back only
        // after packing succeeds so a panic while indexing/allocating leaves `self.claims[..=index]`
        // for `Drop` to wake with `Failed`. When `Arc::strong_count == 1`, no waiter holds a clone
        // (common Wide-mode disjoint case) so we skip both the row copy allocation and wake.
        while let Some(index) = self.claims.len().checked_sub(1) {
            let packed = if Arc::strong_count(&self.claims[index].inflight) > 1 {
                let mut packed = vec![0u8; row_bytes].into_boxed_slice();
                let w = &miss_output[index * weights..(index + 1) * weights];
                let s = &miss_output
                    [count * weights + index * scales..count * weights + (index + 1) * scales];
                packed[..weights].copy_from_slice(w);
                if scales > 0 {
                    packed[weights..].copy_from_slice(s);
                }
                Some(packed)
            } else {
                None
            };
            let claim = self.claims.pop().expect("checked non-empty");
            if let Some(packed) = packed {
                claim.inflight.publish_ready(packed);
            }
        }
    }

    /// Inserts advisory-warmed rows into their shards, removes in-flight claims, and wakes any
    /// real gather that coalesced onto the warm fetch. Returns `(added, evicted)`.
    pub(super) fn publish_and_insert_advisory(
        mut self,
        miss_output: &[u8],
        count: usize,
        weights: usize,
        scales: usize,
    ) -> (u64, u64) {
        debug_assert_eq!(self.claims.len(), count);
        let row_bytes = weights + scales;
        let mut added = 0u64;
        let mut evicted = 0u64;
        let mut begin = 0usize;
        while begin < self.claims.len() {
            let shard_idx = self.claims[begin].shard;
            let mut end = begin + 1;
            while end < self.claims.len() && self.claims[end].shard == shard_idx {
                end += 1;
            }
            {
                let mut state = self.cache.shards[shard_idx]
                    .state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                for (offset, claim) in self.claims[begin..end].iter().enumerate() {
                    let index = begin + offset;
                    let w = &miss_output[index * weights..(index + 1) * weights];
                    let s = &miss_output
                        [count * weights + index * scales..count * weights + (index + 1) * scales];
                    let inserted = state.cache.insert_advisory(claim.id, w, s);
                    added += u64::from(inserted.added);
                    evicted += u64::from(inserted.evicted);
                    if state
                        .inflight
                        .get(&claim.id)
                        .is_some_and(|existing| Arc::ptr_eq(existing, &claim.inflight))
                    {
                        state.inflight.remove(&claim.id);
                    }
                }
            }
            begin = end;
        }
        while let Some(index) = self.claims.len().checked_sub(1) {
            let packed = if Arc::strong_count(&self.claims[index].inflight) > 1 {
                let mut packed = vec![0u8; row_bytes].into_boxed_slice();
                let w = &miss_output[index * weights..(index + 1) * weights];
                let s = &miss_output
                    [count * weights + index * scales..count * weights + (index + 1) * scales];
                packed[..weights].copy_from_slice(w);
                if scales > 0 {
                    packed[weights..].copy_from_slice(s);
                }
                Some(packed)
            } else {
                None
            };
            let claim = self.claims.pop().expect("checked non-empty");
            if let Some(packed) = packed {
                claim.inflight.publish_ready(packed);
            }
        }
        (added, evicted)
    }
}

impl Drop for OwnedMissGuard<'_> {
    fn drop(&mut self) {
        if self.claims.is_empty() {
            return;
        }
        let claims = std::mem::take(&mut self.claims);
        let mut begin = 0usize;
        while begin < claims.len() {
            let shard_idx = claims[begin].shard;
            let mut end = begin + 1;
            while end < claims.len() && claims[end].shard == shard_idx {
                end += 1;
            }
            {
                let mut state = self.cache.shards[shard_idx]
                    .state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                for claim in &claims[begin..end] {
                    if state
                        .inflight
                        .get(&claim.id)
                        .is_some_and(|existing| Arc::ptr_eq(existing, &claim.inflight))
                    {
                        state.inflight.remove(&claim.id);
                    }
                }
            }
            begin = end;
        }
        for claim in claims {
            claim.inflight.publish_failed();
        }
    }
}

/// Sharded concurrent row cache shared across multiple DP-EP delivery groups referencing the
/// same immutable embedding table, with per-shard single-flight miss coalescing.
///
/// Callers must publish (or drop) their [`OwnedMissGuard`] before waiting on any coalesced
/// [`InflightRow`]s returned from the same probe; this strict publish-before-wait discipline
/// prevents cyclic wait deadlocks when sibling ranks overlap on multiple row IDs.
pub(super) struct SharedRowCache {
    shards: Box<[Shard]>,
    shard_mask: usize,
    capacity: usize,
    bytes: usize,
}

impl SharedRowCache {
    pub(super) fn new(budget: usize, rows: usize, row_bytes: usize) -> Result<Self> {
        let min_set_bytes = row_bytes
            .checked_add(size_of::<Entry>())
            .and_then(|n| n.checked_mul(WAYS))
            .ok_or("embedding row cache size overflow")?;
        let min_shard_bytes = min_set_bytes
            .checked_add(16)
            .ok_or("embedding row cache size overflow")?;
        let max_by_budget = budget / min_shard_bytes;
        let max_by_rows = rows.div_ceil(WAYS).max(1);
        let mut shard_count = MAX_SHARED_SHARDS
            .min(max_by_budget.max(1))
            .min(max_by_rows);
        // Round down to a power of two (at least 1).
        shard_count = 1usize << shard_count.ilog2();

        // Step down power-of-two shard count if `RowCache`'s power-of-two history table rounds
        // a tight per-shard budget below one set; always reaches 1 if single-shard fits.
        let built = loop {
            let per_shard_budget = budget / shard_count;
            let mut candidate = Vec::with_capacity(shard_count);
            let mut ok = true;
            for _ in 0..shard_count {
                match RowCache::new(per_shard_budget, rows, row_bytes) {
                    Ok(cache) => candidate.push(Shard {
                        state: Mutex::new(ShardState {
                            cache,
                            inflight: HashMap::new(),
                        }),
                    }),
                    Err(err) => {
                        if shard_count == 1 {
                            return Err(err);
                        }
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                break candidate;
            }
            shard_count >>= 1;
        };

        let shards = built.into_boxed_slice();
        let mut capacity = 0usize;
        let mut bytes = 0usize;
        for shard in shards.iter() {
            let state = shard.state.lock().unwrap_or_else(|e| e.into_inner());
            capacity = capacity.saturating_add(state.cache.capacity());
            bytes = bytes.saturating_add(state.cache.bytes());
        }
        let shard_mask = shards.len() - 1;
        Ok(Self {
            shards,
            shard_mask,
            capacity,
            bytes,
        })
    }

    pub(super) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(super) fn bytes(&self) -> usize {
        self.bytes
    }

    #[cfg(test)]
    pub(super) fn shard_count(&self) -> usize {
        self.shards.len()
    }

    #[cfg(test)]
    pub(super) fn truncate_payload_for_test(&self) {
        for shard in self.shards.iter() {
            let mut state = shard.state.lock().unwrap_or_else(|e| e.into_inner());
            state.cache.truncate_payload_for_test();
        }
    }

    /// Probes all unique row runs in sorted `requests`, copying cache hits directly into `output`,
    /// claiming ownership of uncached non-inflight misses in `miss_ids` / `miss_groups`, and
    /// recording already-inflight misses in `coalesced_waits`.
    ///
    /// Acquires each touched shard lock at most once per batch. Returns `(hit_count, guard)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn probe_and_claim_batch<'a>(
        &'a self,
        requests: &[(i64, usize)],
        output: &mut [u8],
        weights: usize,
        scales: usize,
        scale_base: usize,
        bucketed_runs: &mut Vec<(i64, usize, usize)>,
        miss_ids: &mut Vec<i64>,
        miss_groups: &mut Vec<(usize, usize)>,
        coalesced_waits: &mut Vec<(i64, usize, usize, Arc<InflightRow>)>,
    ) -> (u64, OwnedMissGuard<'a>) {
        miss_ids.clear();
        miss_groups.clear();
        coalesced_waits.clear();
        bucketed_runs.clear();
        if requests.is_empty() {
            return (
                0,
                OwnedMissGuard {
                    cache: self,
                    claims: Vec::new(),
                },
            );
        }

        let shard_count = self.shards.len();
        let mut counts = [0usize; MAX_SHARED_SHARDS];
        let mut begin = 0usize;
        let mut unique_runs = 0usize;
        while begin < requests.len() {
            let id = requests[begin].0;
            let mut end = begin + 1;
            while end < requests.len() && requests[end].0 == id {
                end += 1;
            }
            let shard_idx = shared_shard_index(row_hash(id), self.shard_mask);
            counts[shard_idx] += 1;
            unique_runs += 1;
            begin = end;
        }

        let mut starts = [0usize; MAX_SHARED_SHARDS];
        let mut cursor = [0usize; MAX_SHARED_SHARDS];
        let mut running = 0usize;
        for s in 0..shard_count {
            starts[s] = running;
            cursor[s] = running;
            running += counts[s];
        }
        bucketed_runs.resize(unique_runs, (0, 0, 0));
        begin = 0;
        while begin < requests.len() {
            let id = requests[begin].0;
            let mut end = begin + 1;
            while end < requests.len() && requests[end].0 == id {
                end += 1;
            }
            let shard_idx = shared_shard_index(row_hash(id), self.shard_mask);
            let pos = cursor[shard_idx];
            bucketed_runs[pos] = (id, begin, end);
            cursor[shard_idx] = pos + 1;
            begin = end;
        }

        let mut hits = 0u64;
        let mut claims = Vec::new();
        for s in 0..shard_count {
            let count = counts[s];
            if count == 0 {
                continue;
            }
            let slice = &bucketed_runs[starts[s]..starts[s] + count];
            let mut state = self.shards[s]
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for &(id, run_begin, run_end) in slice {
                if let Some(payload) = state.cache.get(id) {
                    hits += 1;
                    let w = &payload[..weights];
                    let sc = &payload[weights..weights + scales];
                    for &(_, row) in &requests[run_begin..run_end] {
                        output[row * weights..(row + 1) * weights].copy_from_slice(w);
                        if scales > 0 {
                            output[scale_base + row * scales..scale_base + (row + 1) * scales]
                                .copy_from_slice(sc);
                        }
                    }
                } else if let Some(existing) = state.inflight.get(&id) {
                    coalesced_waits.push((id, run_begin, run_end, Arc::clone(existing)));
                } else {
                    let entry = Arc::new(InflightRow::new());
                    state.inflight.insert(id, Arc::clone(&entry));
                    miss_ids.push(id);
                    miss_groups.push((run_begin, run_end));
                    claims.push(OwnedMissClaim {
                        shard: s,
                        id,
                        inflight: entry,
                    });
                }
            }
        }
        (hits, OwnedMissGuard { cache: self, claims })
    }

    /// Inserts a batch of fetched rows into their owning shards, grouping contiguous shard runs
    /// so each touched shard lock is acquired once. Returns `(added, evicted)`.
    pub(super) fn commit_batch(
        &self,
        ids: &[i64],
        miss_output: &[u8],
        weights: usize,
        scales: usize,
    ) -> (u64, u64) {
        let count = ids.len();
        if count == 0 {
            return (0, 0);
        }
        let mut added = 0u64;
        let mut evicted = 0u64;
        let mut begin = 0usize;
        while begin < count {
            let shard_idx = shared_shard_index(row_hash(ids[begin]), self.shard_mask);
            let mut end = begin + 1;
            while end < count
                && shared_shard_index(row_hash(ids[end]), self.shard_mask) == shard_idx
            {
                end += 1;
            }
            let mut state = self.shards[shard_idx]
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for (offset, &id) in ids[begin..end].iter().enumerate() {
                let index = begin + offset;
                let w = &miss_output[index * weights..(index + 1) * weights];
                let s = &miss_output
                    [count * weights + index * scales..count * weights + (index + 1) * scales];
                let inserted = state.cache.insert(id, w, s);
                added += u64::from(inserted.added);
                evicted += u64::from(inserted.evicted);
            }
            begin = end;
        }
        (added, evicted)
    }

    /// Claims advisory-warm candidates that are neither resident (pinning already-resident hits)
    /// nor already in-flight on another rank. Writes shard-grouped owned IDs into `claimed_ids`.
    pub(super) fn claim_warm_batch<'a>(
        &'a self,
        unique_sorted_ids: &[i64],
        claimed_ids: &mut Vec<i64>,
    ) -> OwnedMissGuard<'a> {
        claimed_ids.clear();
        if unique_sorted_ids.is_empty() {
            return OwnedMissGuard {
                cache: self,
                claims: Vec::new(),
            };
        }
        let shard_count = self.shards.len();
        let mut counts = [0usize; MAX_SHARED_SHARDS];
        for &id in unique_sorted_ids {
            counts[shared_shard_index(row_hash(id), self.shard_mask)] += 1;
        }
        let mut starts = [0usize; MAX_SHARED_SHARDS];
        let mut cursor = [0usize; MAX_SHARED_SHARDS];
        let mut running = 0usize;
        for s in 0..shard_count {
            starts[s] = running;
            cursor[s] = running;
            running += counts[s];
        }
        let mut bucketed = vec![0i64; unique_sorted_ids.len()];
        for &id in unique_sorted_ids {
            let s = shared_shard_index(row_hash(id), self.shard_mask);
            let pos = cursor[s];
            bucketed[pos] = id;
            cursor[s] = pos + 1;
        }
        let mut claims = Vec::new();
        for s in 0..shard_count {
            let count = counts[s];
            if count == 0 {
                continue;
            }
            let mut state = self.shards[s]
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for &id in &bucketed[starts[s]..starts[s] + count] {
                if state.cache.pin_if_present(id) || state.inflight.contains_key(&id) {
                    continue;
                }
                let entry = Arc::new(InflightRow::new());
                state.inflight.insert(id, Arc::clone(&entry));
                claimed_ids.push(id);
                claims.push(OwnedMissClaim {
                    shard: s,
                    id,
                    inflight: entry,
                });
            }
        }
        OwnedMissGuard {
            cache: self,
            claims,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collisions_evict_the_least_recent_row_and_keep_both_planes() {
        let mut cache = RowCache::new(16 + 4 * (size_of::<Entry>() + 3), 100, 3).unwrap();
        for id in 0..4 {
            let result = cache.insert(id, &[id as u8, 17], &[42]);
            assert!(result.added && !result.evicted);
        }
        // Admission compares usage before recency. Give the incoming row the
        // same frequency as an untouched resident to exercise the recency tie.
        assert!(cache.get(4).is_none());
        assert_eq!(cache.get(0), Some(&[0, 17, 42][..]));
        let result = cache.insert(4, &[4, 18], &[43]);
        assert!(!result.added && result.evicted);
        assert!(cache.get(1).is_none());
        assert_eq!(cache.get(0), Some(&[0, 17, 42][..]));
        assert_eq!(cache.get(4), Some(&[4, 18, 43][..]));
        let result = cache.insert(4, &[9, 19], &[44]);
        assert!(!result.added && !result.evicted);
        assert_eq!(cache.get(4), Some(&[9, 19, 44][..]));
    }

    #[test]
    fn payload_and_index_stay_within_the_budget() {
        for budget in [1024, 4096, 65536] {
            let cache = RowCache::new(budget, 100000, 90).unwrap();
            assert!(cache.bytes() <= budget);
            assert_eq!(cache.capacity() % WAYS, 0);
            assert!(cache.bytes() >= cache.capacity() * 106);
        }
        assert!(RowCache::new(423, 100, 90).is_err());
    }

    #[test]
    fn frequently_used_rows_survive_scans_and_repeated_misses_gain_admission() {
        // Four resident rows compete for one set, with enough history counters
        // to distinguish a scan from repeated use despite hash approximation.
        let mut cache = RowCache::new(16384, 1000, 2048).unwrap();
        let payload = [0; 2048];
        assert_eq!(cache.capacity(), 4);
        for id in 0..4 {
            cache.get(id);
            cache.insert(id, &payload, &[]);
        }
        for _ in 0..20 {
            for id in 0..4 {
                assert!(cache.get(id).is_some());
            }
        }
        for id in 4..12 {
            assert!(cache.get(id).is_none());
            assert!(!cache.insert(id, &payload, &[]).evicted);
        }
        for id in 0..4 {
            assert!(cache.get(id).is_some());
        }
        for _ in 0..100 {
            if cache.get(12).is_some() {
                break;
            }
            cache.insert(12, &payload, &[]);
        }
        assert!(cache.get(12).is_some());
    }

    #[test]
    fn usage_counts_age_as_requests_shift() {
        let mut frequency = Frequency {
            counters: vec![0; 1024],
            samples: 0,
        };
        for _ in 0..100 {
            frequency.observe(7);
        }
        let before = frequency.estimate(7);
        for _ in 0..frequency.counters.len() * 20 {
            frequency.observe(99);
        }
        assert!(frequency.estimate(7) < before);
    }

    #[test]
    fn advisory_insert_admits_into_full_cache_pins_until_consumed_and_ages_out() {
        let mut cache = RowCache::new(16384, 1000, 2048).unwrap();
        let payload = [7u8; 2048];
        let warm_payload = [42u8; 2048];
        assert_eq!(cache.capacity(), 4);
        // Fill all four ways with hot entries so normal frequency admission rejects cold rows.
        for id in 0..4 {
            cache.get(id);
            cache.insert(id, &payload, &[]);
        }
        for _ in 0..10 {
            for id in 0..4 {
                assert!(cache.get(id).is_some());
            }
        }
        // Advisory insert admits row 100 despite zero prior frequency and protects it from
        // immediate non-advisory eviction.
        let ins = cache.insert_advisory(100, &warm_payload, &[]);
        assert!(ins.evicted);
        assert!(cache.pin_if_present(100));
        // Consuming row 100 returns its exact bytes and clears the pin.
        assert_eq!(cache.get(100), Some(&warm_payload[..]));
        // An unconsumed advisory pin ages out once one full cache turnover of ticks passes.
        // Row 101 evicts row 100 (whose pin cleared on get above), while hot row 1 stays resident.
        let ins101 = cache.insert_advisory(101, &warm_payload, &[]);
        assert!(ins101.evicted);
        assert!(cache.get(100).is_none());
        for _ in 0..cache.capacity() {
            assert!(cache.get(1).is_some());
        }
        let slot = cache.find_slot_with_hash(101, row_hash(101)).unwrap();
        assert!(!cache.is_pinned(cache.entries[slot]));
    }

    #[test]
    fn advisory_insert_does_not_evict_unconsumed_pinned_rows_when_both_candidate_sets_are_full() {
        // Use a multi-set cache (capacity >= WAYS * 8) so pins do not age out during setup.
        let mut cache = RowCache::new(131072, 2000, 2048).unwrap();
        assert!(cache.capacity() >= WAYS * 8);
        let target: i64 = 7;
        let (primary, secondary) = cache.candidate_sets(target);
        let secondary = secondary.expect("multi-set cache must have a distinct secondary set");
        assert_ne!(primary, secondary);

        // Collect 2 * WAYS rows sharing the exact same candidate set pair as `target`.
        let same_pair: Vec<i64> = (100i64..10000)
            .filter(|&id| {
                let (p, s) = cache.candidate_sets(id);
                let s = s.unwrap();
                (p == primary && s == secondary) || (p == secondary && s == primary)
            })
            .take(WAYS * 2)
            .collect();
        assert_eq!(same_pair.len(), WAYS * 2);

        let payloads: Vec<[u8; 2048]> = (0..WAYS * 2).map(|i| [(i + 1) as u8; 2048]).collect();
        for (&id, payload) in same_pair.iter().zip(&payloads) {
            let ins = cache.insert_advisory(id, payload, &[]);
            assert!(ins.added && !ins.evicted);
        }
        assert!(primary.clone().all(|s| cache.is_pinned(cache.entries[s])));
        assert!(secondary.clone().all(|s| cache.is_pinned(cache.entries[s])));

        // All 8 ways across both candidate sets are pinned: advisory and regular inserts decline.
        let target_payload = [0xAAu8; 2048];
        let overflow = cache.insert_advisory(target, &target_payload, &[]);
        assert!(!overflow.added && !overflow.evicted);
        let blocked = cache.insert(target, &target_payload, &[]);
        assert!(!blocked.added && !blocked.evicted);

        // Find a pinned row sitting in `secondary`, consume it to clear its pin, and verify
        // `target` is admitted while the other 7 pinned rows remain protected.
        let (consumed_idx, &consumed_id) = same_pair
            .iter()
            .enumerate()
            .find(|&(_, &id)| {
                let slot = cache.find_slot_with_hash(id, row_hash(id)).unwrap();
                secondary.contains(&slot)
            })
            .expect("secondary set must hold pinned rows");
        assert_eq!(cache.get(consumed_id), Some(&payloads[consumed_idx][..]));
        for &id in &same_pair {
            if id != consumed_id {
                let slot = cache.find_slot_with_hash(id, row_hash(id)).unwrap();
                assert!(cache.is_pinned(cache.entries[slot]));
            }
        }
        cache.get(target);
        let admitted = cache.insert(target, &target_payload, &[]);
        assert!(admitted.evicted);
        assert_eq!(cache.get(target), Some(&target_payload[..]));
    }

    #[test]
    fn single_set_cache_degrades_cleanly_without_secondary_set() {
        // Capacity == WAYS (1 set): secondary must be None across lookups, eviction, and pinning.
        let mut cache = RowCache::new(16384, 16, 2048).unwrap();
        assert_eq!(cache.capacity(), WAYS);
        let (primary, secondary) = cache.candidate_sets(42);
        assert_eq!(primary, 0..WAYS);
        assert!(secondary.is_none());

        for id in 0..WAYS as i64 {
            let payload = [(id + 1) as u8; 2048];
            let ins = cache.insert(id, &payload, &[]);
            assert!(ins.added && !ins.evicted);
        }
        // Warm every resident row (freq >= 2) so an unseen cold row is refused admission
        // (deterministic for the XxHash3_64 Frequency sketch).
        for _ in 0..2 {
            for id in 0..WAYS as i64 {
                assert_eq!(cache.get(id), Some(&[(id + 1) as u8; 2048][..]));
            }
        }
        let cold_refused = cache.insert(11, &[0x11u8; 2048], &[]);
        assert!(!cold_refused.added && !cold_refused.evicted);
        // Observe row 11 enough times to exceed all resident rows, then admit via eviction.
        for _ in 0..4 {
            assert_eq!(cache.get(11), None);
        }
        let evicted = cache.insert(11, &[0x11u8; 2048], &[]);
        assert!(!evicted.added && evicted.evicted);
        assert_eq!(cache.get(11), Some(&[0x11u8; 2048][..]));

        // Pin all 4 ways via advisory inserts (small clock delta < capacity so all 4 stay pinned
        // when checked immediately before aging, using a fresh 1-set cache).
        let mut pin_cache = RowCache::new(16384, 16, 2048).unwrap();
        for id in 0..WAYS as i64 {
            let ins = pin_cache.insert_advisory(id, &[(id + 1) as u8; 2048], &[]);
            assert!(ins.added && !ins.evicted);
        }
        // All 4 ways are pinned (clock == 4, oldest entry at tick 1 -> delta 3 < capacity 4):
        assert!(pin_cache.entries.iter().all(|e| pin_cache.is_pinned(*e)));
        let declined_adv = pin_cache.insert_advisory(99, &[0x99u8; 2048], &[]);
        assert!(!declined_adv.added && !declined_adv.evicted);
        // A regular insert advances clock to 5 (delta 4 == capacity), aging out the oldest pin.
        let aged_evict = pin_cache.insert(99, &[0x99u8; 2048], &[]);
        assert!(!aged_evict.added && aged_evict.evicted);
        assert_eq!(pin_cache.get(99), Some(&[0x99u8; 2048][..]));
    }

    #[test]
    fn two_set_cache_uses_distinct_secondary_set_and_evicts_across_both() {
        // Capacity == 2 * WAYS (sets == 2): exercises `% (sets - 1) == % 1` distinct-set path.
        let mut cache = RowCache::new(32768, WAYS * 2, 2048).unwrap();
        assert_eq!(cache.capacity(), WAYS * 2);
        for id in 0i64..64 {
            let (p, s) = cache.candidate_sets(id);
            let s = s.expect("two-set cache must have a secondary set");
            assert_ne!(p, s);
            assert!(
                (p == (0..WAYS) && s == (WAYS..WAYS * 2))
                    || (p == (WAYS..WAYS * 2) && s == (0..WAYS))
            );
        }

        // Fill all 8 ways with pinned advisory rows without any eviction or duplicates.
        let payloads: Vec<[u8; 2048]> = (0..WAYS * 2).map(|i| [(i + 10) as u8; 2048]).collect();
        for (i, payload) in payloads.iter().enumerate() {
            let ins = cache.insert_advisory(i as i64, payload, &[]);
            assert!(ins.added && !ins.evicted);
        }
        assert!(cache.entries.iter().all(|e| cache.is_pinned(*e)));
        let unique: std::collections::HashSet<i64> = cache.entries.iter().map(|e| e.id).collect();
        assert_eq!(unique.len(), WAYS * 2);

        // insert_advisory checks is_pinned() before calling tick(): with clock == 8 and pins at
        // ticks 1..=8 (delta <= 7 < capacity 8), all 8 ways across both sets are pinned and
        // advisory admission declines without advancing the clock.
        let blocked_adv = cache.insert_advisory(100, &[0xAAu8; 2048], &[]);
        assert!(!blocked_adv.added && !blocked_adv.evicted);

        // Verify secondary-set lookup, re-pinning, and consume-to-unpin (row 0 landed in its
        // primary set since both sets started empty, so sec_id != 0).
        let sec_id = (0..WAYS * 2)
            .map(|i| i as i64)
            .find(|&id| {
                let (p, _) = cache.candidate_sets(id);
                let slot = cache.find_slot_with_hash(id, row_hash(id)).unwrap();
                !p.contains(&slot)
            })
            .expect("filling 8 rows across 2 sets places rows in both sets under XxHash3_64");
        assert_ne!(sec_id, 0);
        assert_eq!(cache.get(sec_id), Some(&payloads[sec_id as usize][..]));
        assert!(cache.pin_if_present(sec_id));
        let sec_slot = cache.find_slot_with_hash(sec_id, row_hash(sec_id)).unwrap();
        assert!(cache.is_pinned(cache.entries[sec_slot]));
        assert_eq!(cache.get(sec_id), Some(&payloads[sec_id as usize][..]));
        assert!(!cache.is_pinned(cache.entries[sec_slot]));

        // Advancing clock to 12 via those hits plus insert() ages out the oldest unconsumed pin
        // (row 0, tick 1, freq 0), so row 100 evicts row 0 while hotter sec_id survives.
        for _ in 0..3 {
            assert_eq!(cache.get(100), None);
        }
        let admitted = cache.insert(100, &[0xAAu8; 2048], &[]);
        assert!(!admitted.added && admitted.evicted);
        assert_eq!(cache.get(0), None);
        assert_eq!(cache.get(sec_id), Some(&payloads[sec_id as usize][..]));
        assert_eq!(cache.get(100), Some(&[0xAAu8; 2048][..]));
        let unique_after: std::collections::HashSet<i64> =
            cache.entries.iter().map(|e| e.id).collect();
        assert_eq!(unique_after.len(), WAYS * 2);
    }

    #[test]
    fn two_choice_sets_balance_load_without_duplicates_and_preserve_high_reread_hit_rate() {
        // Sized to hold exactly 4,096 slots (1,024 four-way sets) with row_bytes = 64;
        // RowCache::new reserves history_bytes = (budget / 64).clamp(16, 1<<20).next_power_of_two().
        let row_bytes = 64;
        let sets = 1024;
        let capacity = sets * WAYS;
        let payload_bytes = capacity * (size_of::<Entry>() + row_bytes);
        let budget = 8192 + payload_bytes;
        let mut cache = RowCache::new(budget, capacity * 4, row_bytes).unwrap();
        let cap = cache.capacity();
        assert_eq!(cap, capacity);

        // #269-shaped 75% load working set: A (25%), A', B (75%), B', A''.
        let n_a = (cap * 75) / 400;
        let n_b = (cap * 75 * 3) / 400;
        let mut payload = [0u8; 64];
        let mut access = |cache: &mut RowCache, id: i64| -> bool {
            if let Some(bytes) = cache.get(id) {
                assert_eq!(bytes[0], (id & 0xFF) as u8);
                assert_eq!(bytes[63], ((id >> 8) & 0xFF) as u8);
                return true;
            }
            payload[0] = (id & 0xFF) as u8;
            payload[63] = ((id >> 8) & 0xFF) as u8;
            cache.insert(id, &payload, &[]);
            false
        };

        for id in 0..n_a as i64 {
            access(&mut cache, id);
        }
        for id in 0..n_a as i64 {
            access(&mut cache, id);
        }
        for id in n_a as i64..(n_a + n_b) as i64 {
            access(&mut cache, id);
        }

        let mut b2_hits = 0usize;
        for id in n_a as i64..(n_a + n_b) as i64 {
            if access(&mut cache, id) {
                b2_hits += 1;
            }
        }
        let mut a3_hits = 0usize;
        for id in 0..n_a as i64 {
            if access(&mut cache, id) {
                a3_hits += 1;
            }
        }

        let b2_rate = b2_hits as f64 / n_b as f64;
        let a3_rate = a3_hits as f64 / n_a as f64;
        // Thresholds are deterministic for XxHash3_64 (~98.4%+ vs ~84% for single-set 4-way).
        assert!(
            b2_rate >= 0.98,
            "expected >=98.0% B re-read hit rate at 75% load, got {:.2}%",
            b2_rate * 100.0
        );
        assert!(
            a3_rate >= 0.98,
            "expected >=98.0% A re-read hit rate at 75% load, got {:.2}%",
            a3_rate * 100.0
        );

        // Verify zero duplicate row IDs across the entire cache and update-in-place works
        // even when a row lives in its secondary candidate set.
        let mut seen = std::collections::HashSet::new();
        let mut in_secondary = None;
        for (slot, entry) in cache.entries.iter().enumerate() {
            if entry.id >= 0 {
                assert!(seen.insert(entry.id), "duplicate resident row {}", entry.id);
                let (p, _) = cache.candidate_sets(entry.id);
                if !(p.start..p.end).contains(&slot) {
                    in_secondary.get_or_insert(entry.id);
                }
            }
        }
        let sec_id = in_secondary.expect("some rows must reside in their secondary set");
        assert!(cache.pin_if_present(sec_id));
        let sec_slot = cache.find_slot_with_hash(sec_id, row_hash(sec_id)).unwrap();
        assert!(cache.is_pinned(cache.entries[sec_slot]));
        let updated = [0x5Au8; 64];
        let ins = cache.insert(sec_id, &updated, &[]);
        assert!(!ins.added && !ins.evicted);
        assert_eq!(cache.get(sec_id), Some(&updated[..]));
        // Still zero duplicates after in-place update of a secondary-set entry.
        let occurrences = cache.entries.iter().filter(|e| e.id == sec_id).count();
        assert_eq!(occurrences, 1);
    }

    /// Verbatim pre-change reference `RowCache` for differential parity and A/B benchmarking.
    struct ReferenceRowCache {
        entries: Vec<Entry>,
        payload: Vec<u8>,
        row_bytes: usize,
        clock: u64,
        frequency: Frequency,
    }

    impl ReferenceRowCache {
        fn new(budget: usize, rows: usize, row_bytes: usize) -> Result<Self> {
            let history_bytes = (budget / 64).clamp(16, 1 << 20).next_power_of_two();
            let payload_budget = budget
                .checked_sub(history_bytes)
                .ok_or("embedding row cache budget cannot hold usage counters")?;
            let set_bytes = row_bytes
                .checked_add(size_of::<Entry>())
                .and_then(|n| n.checked_mul(WAYS))
                .ok_or("embedding row cache size overflow")?;
            let sets = (payload_budget / set_bytes).min(rows.div_ceil(WAYS));
            if sets == 0 {
                return Err("embedding row cache budget cannot hold one four-row set".into());
            }
            let capacity = sets * WAYS;
            Ok(Self {
                entries: vec![
                    Entry {
                        id: -1,
                        accessed: 0,
                    };
                    capacity
                ],
                payload: vec![0u8; capacity * row_bytes],
                row_bytes,
                clock: 0,
                frequency: Frequency {
                    counters: vec![0u8; history_bytes],
                    samples: 0,
                },
            })
        }

        fn candidate_sets_from_hash(
            &self,
            hash: u64,
        ) -> (std::ops::Range<usize>, Option<std::ops::Range<usize>>) {
            let sets = self.entries.len() / WAYS;
            let primary_set = hash as usize % sets;
            let primary_start = primary_set * WAYS;
            let secondary = (sets > 1).then(|| {
                let step = ((hash >> 32) as usize % (sets - 1)) + 1;
                let secondary_start = ((primary_set + step) % sets) * WAYS;
                secondary_start..secondary_start + WAYS
            });
            (primary_start..primary_start + WAYS, secondary)
        }

        fn find_slot_with_hash(&self, id: i64, hash: u64) -> Option<usize> {
            let (primary, secondary) = self.candidate_sets_from_hash(hash);
            if let Some(slot) = primary.clone().find(|&slot| self.entries[slot].id == id) {
                return Some(slot);
            }
            secondary.and_then(|set| set.clone().find(|&slot| self.entries[slot].id == id))
        }

        fn tick(&mut self) -> u64 {
            self.clock = self.clock.saturating_add(1) & CLOCK_MASK;
            self.clock
        }

        fn is_pinned(&self, entry: Entry) -> bool {
            entry.id >= 0
                && (entry.accessed & PINNED) != 0
                && self.clock.saturating_sub(entry.accessed & CLOCK_MASK)
                    < self.entries.len() as u64
        }

        fn get(&mut self, id: i64) -> Option<&[u8]> {
            let hash = row_hash(id);
            self.frequency.observe_hash(hash);
            let slot = self.find_slot_with_hash(id, hash)?;
            let now = self.tick();
            self.entries[slot].accessed = now;
            Some(&self.payload[slot * self.row_bytes..(slot + 1) * self.row_bytes])
        }

        fn pin_if_present(&mut self, id: i64) -> bool {
            let hash = row_hash(id);
            let Some(slot) = self.find_slot_with_hash(id, hash) else {
                return false;
            };
            let now = self.tick();
            self.entries[slot].accessed = now | PINNED;
            true
        }

        fn victim(&self, id: i64, hash: u64) -> usize {
            let (primary, secondary) = self.candidate_sets_from_hash(hash);
            if let Some(slot) = primary.clone().find(|&slot| self.entries[slot].id == id) {
                return slot;
            }
            if let Some(ref sec) = secondary
                && let Some(slot) = sec.clone().find(|&slot| self.entries[slot].id == id)
            {
                return slot;
            }
            let mut free_primary = None;
            let mut occ_primary = 0usize;
            for slot in primary.clone() {
                if self.entries[slot].id < 0 {
                    free_primary.get_or_insert(slot);
                } else {
                    occ_primary += 1;
                }
            }
            let mut free_secondary = None;
            let mut occ_secondary = usize::MAX;
            if let Some(ref sec) = secondary {
                occ_secondary = 0;
                for slot in sec.clone() {
                    if self.entries[slot].id < 0 {
                        free_secondary.get_or_insert(slot);
                    } else {
                        occ_secondary += 1;
                    }
                }
            }
            match (free_primary, free_secondary) {
                (Some(s1), Some(s2)) => return if occ_secondary < occ_primary { s2 } else { s1 },
                (Some(s1), None) => return s1,
                (None, Some(s2)) => return s2,
                (None, None) => {}
            }
            let key_of = |slot: usize| {
                let entry = self.entries[slot];
                (
                    self.is_pinned(entry),
                    self.frequency.estimate(entry.id),
                    entry.accessed & CLOCK_MASK,
                )
            };
            let mut best_slot = primary.start;
            let mut best_key = key_of(best_slot);
            for slot in (primary.start + 1)..primary.end {
                let key = key_of(slot);
                if key < best_key {
                    best_key = key;
                    best_slot = slot;
                }
            }
            if let Some(sec) = secondary {
                for slot in sec {
                    let key = key_of(slot);
                    if key < best_key {
                        best_key = key;
                        best_slot = slot;
                    }
                }
            }
            best_slot
        }

        fn admit(&self, id: i64, hash: u64, accessed: u64) -> Option<usize> {
            let slot = self.victim(id, hash);
            let previous = self.entries[slot];
            if previous.id < 0 || previous.id == id {
                return Some(slot);
            }
            (!self.is_pinned(previous)
                && (self.frequency.estimate_hash(hash), accessed)
                    >= (
                        self.frequency.estimate(previous.id),
                        previous.accessed & CLOCK_MASK,
                    ))
                .then_some(slot)
        }

        fn fill(&mut self, slot: usize, weights: &[u8], scales: &[u8]) {
            let row = &mut self.payload[slot * self.row_bytes..(slot + 1) * self.row_bytes];
            row[..weights.len()].copy_from_slice(weights);
            row[weights.len()..].copy_from_slice(scales);
        }

        fn insert(&mut self, id: i64, weights: &[u8], scales: &[u8]) -> Insertion {
            let hash = row_hash(id);
            let now = self.tick();
            let Some(slot) = self.admit(id, hash, now) else {
                return Insertion {
                    added: false,
                    evicted: false,
                };
            };
            let previous = self.entries[slot].id;
            self.entries[slot] = Entry { id, accessed: now };
            self.fill(slot, weights, scales);
            Insertion {
                added: previous == -1,
                evicted: previous >= 0 && previous != id,
            }
        }

        fn insert_advisory(&mut self, id: i64, weights: &[u8], scales: &[u8]) -> Insertion {
            let hash = row_hash(id);
            let slot = self.victim(id, hash);
            let previous = self.entries[slot];
            if previous.id >= 0 && previous.id != id && self.is_pinned(previous) {
                return Insertion {
                    added: false,
                    evicted: false,
                };
            }
            let now = self.tick();
            self.entries[slot] = Entry {
                id,
                accessed: now | PINNED,
            };
            self.fill(slot, weights, scales);
            Insertion {
                added: previous.id == -1,
                evicted: previous.id >= 0 && previous.id != id,
            }
        }
    }

    #[test]
    fn row_cache_differential_parity_matches_reference_under_mixed_ops() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        let row_bytes = 32usize;
        let set_bytes = (row_bytes + size_of::<Entry>()) * WAYS;
        for sets in [1usize, 2, 13, 64, 97] {
            let budget = 2048 + sets * set_bytes;
            let rows = sets * WAYS;
            let mut opt = RowCache::new(budget, rows, row_bytes).unwrap();
            let mut ref_cache = ReferenceRowCache::new(budget, rows, row_bytes).unwrap();
            assert_eq!(opt.capacity(), sets * WAYS);
            assert_eq!(ref_cache.entries.len(), sets * WAYS);

            let key_space = (sets * WAYS * 3) as i64;
            let mut w = [0u8; 24];
            let mut s = [0u8; 8];
            for step in 0..5_000usize {
                let id = (next_u64() as i64).rem_euclid(key_space);
                match next_u64() % 10 {
                    0..=4 => {
                        assert_eq!(
                            opt.get(id),
                            ref_cache.get(id),
                            "get mismatch at sets={sets} step={step} id={id}"
                        );
                    }
                    5..=7 => {
                        w.fill((id as u8).wrapping_add(step as u8));
                        s.fill((step as u8).wrapping_mul(3));
                        let a = opt.insert(id, &w, &s);
                        let b = ref_cache.insert(id, &w, &s);
                        assert_eq!(
                            (a.added, a.evicted),
                            (b.added, b.evicted),
                            "insert mismatch at sets={sets} step={step} id={id}"
                        );
                    }
                    8 => {
                        w.fill((id as u8) ^ 0x5A);
                        s.fill(0xA5);
                        let a = opt.insert_advisory(id, &w, &s);
                        let b = ref_cache.insert_advisory(id, &w, &s);
                        assert_eq!(
                            (a.added, a.evicted),
                            (b.added, b.evicted),
                            "insert_advisory mismatch at sets={sets} step={step} id={id}"
                        );
                    }
                    _ => {
                        assert_eq!(
                            opt.pin_if_present(id),
                            ref_cache.pin_if_present(id),
                            "pin_if_present mismatch at sets={sets} step={step} id={id}"
                        );
                    }
                }
            }

            assert_eq!(opt.clock, ref_cache.clock);
            assert_eq!(opt.frequency.samples, ref_cache.frequency.samples);
            assert_eq!(opt.frequency.counters, ref_cache.frequency.counters);
            assert_eq!(opt.payload, ref_cache.payload);
            for (slot, (a, b)) in opt.entries.iter().zip(ref_cache.entries.iter()).enumerate() {
                assert_eq!(
                    (a.id, a.accessed),
                    (b.id, b.accessed),
                    "entry mismatch at sets={sets} slot={slot}"
                );
            }

            // Explicit all-pinned phase exercising `Victim::AllPinned` parity:
            // fill every way across `target`'s candidate set(s) with freshly pinned rows,
            // assert both `insert_advisory` and `insert` decline identically, then consume
            // one pinned row and confirm admission matches on both caches.
            let target = (sets * WAYS * 10 + 7) as i64;
            let (primary, secondary) = opt.candidate_sets(target);
            let needed_ways = if secondary.is_some() { WAYS * 2 } else { WAYS };
            let mut same_pair: Vec<i64> = Vec::with_capacity(needed_ways);
            for cand in (target + 1)..(target + 200_000) {
                let (p, s) = opt.candidate_sets(cand);
                let matches = match secondary {
                    Some(ref sec) => {
                        let s = s.as_ref().unwrap();
                        (p == primary && s == sec) || (p == *sec && *s == primary)
                    }
                    None => p == primary,
                };
                if matches {
                    same_pair.push(cand);
                    if same_pair.len() == needed_ways {
                        break;
                    }
                }
            }
            assert_eq!(
                same_pair.len(),
                needed_ways,
                "failed to find {needed_ways} colliding keys for sets={sets}"
            );
            let mut pin_opt = RowCache::new(budget, rows, row_bytes).unwrap();
            let mut pin_ref = ReferenceRowCache::new(budget, rows, row_bytes).unwrap();
            for (idx, &id) in same_pair.iter().enumerate() {
                w.fill(0x20u8.wrapping_add(idx as u8));
                s.fill(0x40u8.wrapping_add(idx as u8));
                let a = pin_opt.insert_advisory(id, &w, &s);
                let b = pin_ref.insert_advisory(id, &w, &s);
                assert_eq!((a.added, a.evicted), (b.added, b.evicted));
                assert!(
                    a.added && !a.evicted,
                    "expected clean fill at sets={sets} idx={idx}"
                );
            }
            // Across all `sets >= 1`, filling all `needed_ways` (`WAYS` when `sets == 1`,
            // `2 * WAYS` when `sets >= 2`) with advisory inserts leaves every way pinned
            // (`clock == needed_ways`, oldest `accessed == 1`, `clock - 1 < capacity()`),
            // so `victim` returns `Victim::AllPinned` and `insert_advisory` declines.
            // For `sets >= 3`, `insert`'s extra `tick()` still leaves `clock - 1 < capacity()`
            // (`8 < 12`), so `admit` also hits `Victim::AllPinned`.
            assert!(matches!(
                pin_opt.victim(target, row_hash(target)),
                Victim::AllPinned
            ));
            w.fill(0xEE);
            s.fill(0xDD);
            let adv_opt = pin_opt.insert_advisory(target, &w, &s);
            let adv_ref = pin_ref.insert_advisory(target, &w, &s);
            assert_eq!(
                (adv_opt.added, adv_opt.evicted),
                (adv_ref.added, adv_ref.evicted),
                "all-pinned insert_advisory mismatch at sets={sets}"
            );
            assert!(!adv_opt.added && !adv_opt.evicted);
            let ins_opt = pin_opt.insert(target, &w, &s);
            let ins_ref = pin_ref.insert(target, &w, &s);
            assert_eq!(
                (ins_opt.added, ins_opt.evicted),
                (ins_ref.added, ins_ref.evicted),
                "all-pinned insert mismatch at sets={sets}"
            );
            if sets >= 3 {
                assert!(!ins_opt.added && !ins_opt.evicted);
            }
            // Consume one pinned key to clear its pin, then verify both admit `target`.
            let released = same_pair[0];
            assert_eq!(pin_opt.get(released), pin_ref.get(released));
            let after_opt = pin_opt.insert_advisory(target, &w, &s);
            let after_ref = pin_ref.insert_advisory(target, &w, &s);
            assert_eq!(
                (after_opt.added, after_opt.evicted),
                (after_ref.added, after_ref.evicted),
                "post-release insert_advisory mismatch at sets={sets}"
            );
            assert_eq!(pin_opt.clock, pin_ref.clock);
            assert_eq!(pin_opt.payload, pin_ref.payload);
        }
    }

    #[test]
    #[ignore = "CPU release microbenchmark for RowCache lookup, victim, and admit A/B"]
    fn bench_row_cache_lookup_and_admit_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        let row_bytes = 264usize;
        let w = [0x3Cu8; 256];
        let s = [0xC3u8; 8];
        let set_bytes = (row_bytes + size_of::<Entry>()) * WAYS;

        for (label, sets, advisory_pin_wave) in [
            ("non_pow2_4093sets_warm_hit", 4093usize, false),
            ("pow2_4096sets_warm_hit", 4096usize, false),
            ("non_pow2_1021sets_churn_evict", 1021usize, false),
            ("non_pow2_1021sets_active_advisory_pins", 1021usize, true),
        ] {
            let budget = (1 << 20) + sets * set_bytes + 65_536;
            let rows = sets * WAYS;
            let mut opt = RowCache::new(budget, rows, row_bytes).unwrap();
            let mut ref_cache = ReferenceRowCache::new(budget, rows, row_bytes).unwrap();
            assert_eq!(opt.capacity(), sets * WAYS);

            let cap = opt.capacity() as i64;
            let mut state = 0xA5A5_1234_5678_9ABCu64 ^ (sets as u64);
            let mut next_u64 = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };

            for id in 0..cap {
                opt.insert(id, &w, &s);
                ref_cache.insert(id, &w, &s);
            }

            let is_hit_only = label.ends_with("warm_hit");
            let ops: Vec<i64> = (0..100_000)
                .map(|_| {
                    if is_hit_only {
                        (next_u64() as i64).rem_euclid(cap)
                    } else {
                        (next_u64() as i64).rem_euclid(cap * 4)
                    }
                })
                .collect();

            let mut run_ref = || {
                let t0 = Instant::now();
                let mut acc = 0usize;
                for (step, &id) in ops.iter().enumerate() {
                    if advisory_pin_wave && step % 2 == 0 {
                        let ins = ref_cache.insert_advisory(black_box(id), &w, &s);
                        acc += usize::from(ins.evicted);
                    } else if let Some(bytes) = ref_cache.get(black_box(id)) {
                        acc ^= bytes[0] as usize;
                    } else if !is_hit_only {
                        let ins = ref_cache.insert(black_box(id), &w, &s);
                        acc += usize::from(ins.evicted);
                    }
                }
                black_box(acc);
                t0.elapsed().as_nanos()
            };
            let mut run_opt = || {
                let t0 = Instant::now();
                let mut acc = 0usize;
                for (step, &id) in ops.iter().enumerate() {
                    if advisory_pin_wave && step % 2 == 0 {
                        let ins = opt.insert_advisory(black_box(id), &w, &s);
                        acc += usize::from(ins.evicted);
                    } else if let Some(bytes) = opt.get(black_box(id)) {
                        acc ^= bytes[0] as usize;
                    } else if !is_hit_only {
                        let ins = opt.insert(black_box(id), &w, &s);
                        acc += usize::from(ins.evicted);
                    }
                }
                black_box(acc);
                t0.elapsed().as_nanos()
            };

            let _ = run_ref();
            let _ = run_opt();
            let mut ref_runs = [0u128; 3];
            let mut opt_runs = [0u128; 3];
            for i in 0..3 {
                ref_runs[i] = run_ref();
                opt_runs[i] = run_opt();
            }
            ref_runs.sort_unstable();
            opt_runs.sort_unstable();
            let ref_ns = ref_runs[1] as f64 / ops.len() as f64;
            let opt_ns = opt_runs[1] as f64 / ops.len() as f64;
            eprintln!(
                "BENCH_ROWCACHE {label}: ref_med={ref_ns:.2}ns/op opt_med={opt_ns:.2}ns/op speedup={:.2}x (ref_runs={ref_runs:?} opt_runs={opt_runs:?})",
                ref_ns / opt_ns
            );
        }
    }

    fn synth_row(id: i64, weights: usize, scales: usize) -> (Vec<u8>, Vec<u8>) {
        let mut w = vec![0u8; weights];
        let mut s = vec![0u8; scales];
        let mut h = (id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        for b in &mut w {
            h ^= h >> 12;
            h ^= h << 25;
            h ^= h >> 27;
            *b = (h.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8;
        }
        for b in &mut s {
            h ^= h >> 12;
            h ^= h << 25;
            h ^= h >> 27;
            *b = (h.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8;
        }
        (w, s)
    }

    fn fill_synth_batch(ids: &[i64], out: &mut [u8], weights: usize, scales: usize) {
        let count = ids.len();
        for (idx, &id) in ids.iter().enumerate() {
            let (w, s) = synth_row(id, weights, scales);
            out[idx * weights..(idx + 1) * weights].copy_from_slice(&w);
            if scales > 0 {
                out[count * weights + idx * scales..count * weights + (idx + 1) * scales]
                    .copy_from_slice(&s);
            }
        }
    }

    #[test]
    fn shared_row_cache_budget_shards_and_small_fallback() {
        let row_bytes = 264usize; // 256B NVFP4 weights + 8B scales
        for budget in [2048usize, 16_384, 65_536, 262_144, 4 << 20] {
            let cache = SharedRowCache::new(budget, 1_000_000, row_bytes).unwrap();
            assert!(
                cache.bytes() <= budget,
                "budget={budget} bytes={}",
                cache.bytes()
            );
            assert_eq!(cache.capacity() % WAYS, 0);
            assert!(cache.shard_count().is_power_of_two());
            if budget >= (1 << 20) {
                assert_eq!(cache.shard_count(), MAX_SHARED_SHARDS);
            }
        }
        assert!(SharedRowCache::new(512, 1000, row_bytes).is_err());
    }

    #[test]
    fn shared_row_cache_narrow_four_rank_single_flight_deduplicates_fetches_and_matches_oracle() {
        use std::sync::{
            Barrier,
            atomic::{AtomicUsize, Ordering},
        };

        let weights = 64usize;
        let scales = 8usize;
        let row_bytes = weights + scales;
        let shared = Arc::new(SharedRowCache::new(4 << 20, 100_000, row_bytes).unwrap());

        // Narrow lockstep wave: all 4 ranks request the exact same 128-row batch (including
        // duplicate IDs and -1 sentinels) concurrently.
        let ids: Vec<i64> = (0..128)
            .map(|i| {
                if i % 17 == 0 {
                    -1
                } else {
                    ((i * 7) % 80) as i64
                }
            })
            .collect();
        let mut unique_ids: Vec<i64> = ids.iter().copied().filter(|&id| id >= 0).collect();
        unique_ids.sort_unstable();
        unique_ids.dedup();
        let expected_unique = unique_ids.len();

        let mut expected_out = vec![0u8; ids.len() * row_bytes];
        let scale_base = ids.len() * weights;
        for (pos, &id) in ids.iter().enumerate() {
            if id >= 0 {
                let (w, s) = synth_row(id, weights, scales);
                expected_out[pos * weights..(pos + 1) * weights].copy_from_slice(&w);
                expected_out[scale_base + pos * scales..scale_base + (pos + 1) * scales]
                    .copy_from_slice(&s);
            }
        }

        let fetched_rows = Arc::new(AtomicUsize::new(0));
        let start_barrier = Arc::new(Barrier::new(4));
        let commit_barrier = Arc::new(Barrier::new(4));
        let owner_entered = Arc::new(AtomicUsize::new(0));
        let release_owner = Arc::new(Barrier::new(4));

        // Run Wave 1 (cold single-flight coalesce) then Wave 2 (100% shared cache hit).
        std::thread::scope(|scope| {
            for rank in 0..4usize {
                let shared = Arc::clone(&shared);
                let ids = &ids;
                let expected_out = &expected_out;
                let fetched_rows = Arc::clone(&fetched_rows);
                let start_barrier = Arc::clone(&start_barrier);
                let commit_barrier = Arc::clone(&commit_barrier);
                let owner_entered = Arc::clone(&owner_entered);
                let release_owner = Arc::clone(&release_owner);
                scope.spawn(move || {
                    let mut bucketed = Vec::new();
                    let mut miss_ids = Vec::new();
                    let mut miss_groups = Vec::new();
                    let mut waits = Vec::new();
                    let mut requests: Vec<(i64, usize)> = Vec::new();
                    let mut out = vec![0u8; ids.len() * row_bytes];

                    // Wave 1: Rank 0 claims first and holds in-flight claims across `release_owner`
                    // so ranks 1..3 deterministically observe every ID in-flight and coalesce 4x->1x.
                    start_barrier.wait();
                    if rank != 0 {
                        while owner_entered.load(Ordering::Acquire) == 0 {
                            std::thread::yield_now();
                        }
                    }
                    for (pos, &id) in ids.iter().enumerate() {
                        if id >= 0 {
                            requests.push((id, pos));
                        }
                    }
                    requests.sort_unstable_by_key(|&(id, _)| id);
                    let (hits, guard) = shared.probe_and_claim_batch(
                        &requests,
                        &mut out,
                        weights,
                        scales,
                        scale_base,
                        &mut bucketed,
                        &mut miss_ids,
                        &mut miss_groups,
                        &mut waits,
                    );
                    assert_eq!(hits, 0);
                    if rank == 0 {
                        owner_entered.store(1, Ordering::Release);
                    }
                    release_owner.wait();

                    let owned_count = miss_ids.len();
                    let mut miss_out = vec![0u8; owned_count * row_bytes];
                    if owned_count > 0 {
                        fetched_rows.fetch_add(owned_count, Ordering::Relaxed);
                        fill_synth_batch(&miss_ids, &mut miss_out, weights, scales);
                        for (idx, &(b, e)) in miss_groups.iter().enumerate() {
                            let w = &miss_out[idx * weights..(idx + 1) * weights];
                            let s = &miss_out
                                [owned_count * weights + idx * scales..owned_count * weights + (idx + 1) * scales];
                            for &(_, row) in &requests[b..e] {
                                out[row * weights..(row + 1) * weights].copy_from_slice(w);
                                out[scale_base + row * scales..scale_base + (row + 1) * scales]
                                    .copy_from_slice(s);
                            }
                        }
                        guard.publish_all(&miss_out, owned_count, weights, scales);
                    } else {
                        drop(guard);
                    }
                    let mut wait_buf = vec![0u8; row_bytes];
                    for (_, b, e, inflight) in waits.drain(..) {
                        assert!(inflight.wait_copy(&mut wait_buf));
                        for &(_, row) in &requests[b..e] {
                            out[row * weights..(row + 1) * weights]
                                .copy_from_slice(&wait_buf[..weights]);
                            out[scale_base + row * scales..scale_base + (row + 1) * scales]
                                .copy_from_slice(&wait_buf[weights..]);
                        }
                    }
                    assert_eq!(&out, expected_out, "wave 1 mismatch on rank {rank}");
                    if owned_count > 0 {
                        shared.commit_batch(&miss_ids, &miss_out, weights, scales);
                    }

                    // Wave 2: all 4 ranks re-request the same IDs and hit 100% in SharedRowCache.
                    commit_barrier.wait();
                    out.fill(0);
                    let (hits2, guard2) = shared.probe_and_claim_batch(
                        &requests,
                        &mut out,
                        weights,
                        scales,
                        scale_base,
                        &mut bucketed,
                        &mut miss_ids,
                        &mut miss_groups,
                        &mut waits,
                    );
                    drop(guard2);
                    assert_eq!(hits2 as usize, expected_unique);
                    assert!(miss_ids.is_empty());
                    assert!(waits.is_empty());
                    assert_eq!(&out, expected_out, "wave 2 hit mismatch on rank {rank}");
                });
            }
        });
        assert_eq!(
            fetched_rows.load(Ordering::Relaxed),
            expected_unique,
            "4-rank narrow lockstep wave must fetch each unique row exactly once"
        );
    }

    #[test]
    fn shared_row_cache_crossing_overlap_has_zero_deadlock_under_publish_before_wait() {
        use std::sync::Barrier;

        let weights = 32usize;
        let scales = 8usize;
        let row_bytes = weights + scales;
        let shared = Arc::new(SharedRowCache::new(1 << 20, 100_000, row_bytes).unwrap());
        let barrier = Arc::new(Barrier::new(4));

        // 4 threads concurrently request overlapping reversed/shifted ID ranges across 20 rounds.
        // Publish-before-wait guarantees zero cyclic wait deadlock even when thread A owns rows
        // thread B waits on while thread B owns rows thread A waits on.
        std::thread::scope(|scope| {
            for tid in 0..4usize {
                let shared = Arc::clone(&shared);
                let barrier = Arc::clone(&barrier);
                scope.spawn(move || {
                    let mut bucketed = Vec::new();
                    let mut miss_ids = Vec::new();
                    let mut miss_groups = Vec::new();
                    let mut waits = Vec::new();
                    let mut wait_buf = vec![0u8; row_bytes];
                    for round in 0..20i64 {
                        let base = round * 256;
                        let ids: Vec<i64> = if tid % 2 == 0 {
                            (0..64).map(|k| base + k).collect()
                        } else {
                            (0..64).rev().map(|k| base + k).collect()
                        };
                        let mut requests: Vec<(i64, usize)> =
                            ids.iter().copied().enumerate().map(|(p, id)| (id, p)).collect();
                        requests.sort_unstable_by_key(|&(id, _)| id);
                        let mut out = vec![0u8; ids.len() * row_bytes];
                        let scale_base = ids.len() * weights;

                        barrier.wait();
                        let (_hits, guard) = shared.probe_and_claim_batch(
                            &requests,
                            &mut out,
                            weights,
                            scales,
                            scale_base,
                            &mut bucketed,
                            &mut miss_ids,
                            &mut miss_groups,
                            &mut waits,
                        );
                        let owned = miss_ids.len();
                        let mut miss_out = vec![0u8; owned * row_bytes];
                        if owned > 0 {
                            fill_synth_batch(&miss_ids, &mut miss_out, weights, scales);
                            for (idx, &(b, e)) in miss_groups.iter().enumerate() {
                                let w = &miss_out[idx * weights..(idx + 1) * weights];
                                let s = &miss_out[owned * weights + idx * scales
                                    ..owned * weights + (idx + 1) * scales];
                                for &(_, row) in &requests[b..e] {
                                    out[row * weights..(row + 1) * weights].copy_from_slice(w);
                                    out[scale_base + row * scales..scale_base + (row + 1) * scales]
                                        .copy_from_slice(s);
                                }
                            }
                            guard.publish_all(&miss_out, owned, weights, scales);
                        } else {
                            drop(guard);
                        }
                        for (_, b, e, inflight) in waits.drain(..) {
                            assert!(inflight.wait_copy(&mut wait_buf));
                            for &(_, row) in &requests[b..e] {
                                out[row * weights..(row + 1) * weights]
                                    .copy_from_slice(&wait_buf[..weights]);
                                out[scale_base + row * scales..scale_base + (row + 1) * scales]
                                    .copy_from_slice(&wait_buf[weights..]);
                            }
                        }
                        for (pos, &id) in ids.iter().enumerate() {
                            let (w, s) = synth_row(id, weights, scales);
                            assert_eq!(&out[pos * weights..(pos + 1) * weights], &w[..]);
                            assert_eq!(
                                &out[scale_base + pos * scales..scale_base + (pos + 1) * scales],
                                &s[..]
                            );
                        }
                        if owned > 0 {
                            shared.commit_batch(&miss_ids, &miss_out, weights, scales);
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn shared_row_cache_owner_error_and_panic_wake_waiters_cleanly_for_fallback() {
        let weights = 32usize;
        let scales = 8usize;
        let row_bytes = weights + scales;
        let shared = Arc::new(SharedRowCache::new(1 << 20, 10_000, row_bytes).unwrap());

        for simulate_panic in [false, true] {
            let base = if simulate_panic { 500i64 } else { 100i64 };
            let reqs: Vec<(i64, usize)> = vec![(base, 0), (base + 1, 1), (base + 2, 2)];
            let mut b0 = Vec::new();
            let mut m0 = Vec::new();
            let mut mg0 = Vec::new();
            let mut w0 = Vec::new();
            let mut out0 = vec![0u8; 3 * row_bytes];
            let (_, guard0) = shared.probe_and_claim_batch(
                &reqs,
                &mut out0,
                weights,
                scales,
                3 * weights,
                &mut b0,
                &mut m0,
                &mut mg0,
                &mut w0,
            );
            assert_eq!(m0.len(), 3);
            assert!(w0.is_empty());

            // Sibling rank coalesces onto all 3 in-flight misses.
            let mut b1 = Vec::new();
            let mut m1 = Vec::new();
            let mut mg1 = Vec::new();
            let mut w1 = Vec::new();
            let mut out1 = vec![0u8; 3 * row_bytes];
            let (_, guard1) = shared.probe_and_claim_batch(
                &reqs,
                &mut out1,
                weights,
                scales,
                3 * weights,
                &mut b1,
                &mut m1,
                &mut mg1,
                &mut w1,
            );
            drop(guard1);
            assert!(m1.is_empty());
            assert_eq!(w1.len(), 3);

            // Drop owner guard (via error return or unwind panic) in a separate thread so waiter
            // wakes immediately with `wait_copy == false`.
            let waiter = std::thread::spawn(move || {
                let mut buf = vec![0u8; row_bytes];
                for (_, _, _, inflight) in w1 {
                    assert!(
                        !inflight.wait_copy(&mut buf),
                        "failed/panicked owner must wake waiters with Failed"
                    );
                }
            });
            if simulate_panic {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                    let _held = guard0;
                    panic!("simulated disk fetch panic");
                }));
            } else {
                drop(guard0);
            }
            waiter.join().unwrap();

            // After failure cleanup, inflight entries are removed and a retry claims cleanly.
            let mut w_retry = Vec::new();
            let (_, guard_retry) = shared.probe_and_claim_batch(
                &reqs,
                &mut out1,
                weights,
                scales,
                3 * weights,
                &mut b1,
                &mut m1,
                &mut mg1,
                &mut w_retry,
            );
            assert_eq!(m1.len(), 3);
            assert!(w_retry.is_empty());
            let mut miss_out = vec![0u8; 3 * row_bytes];
            fill_synth_batch(&m1, &mut miss_out, weights, scales);
            guard_retry.publish_all(&miss_out, 3, weights, scales);
        }
    }

    #[test]
    fn shared_row_cache_advisory_warm_deduplicates_and_coalesces_with_live_gather() {
        let weights = 32usize;
        let scales = 8usize;
        let row_bytes = weights + scales;
        let shared = Arc::new(SharedRowCache::new(1 << 20, 10_000, row_bytes).unwrap());

        let ids: Vec<i64> = (10..26).collect();
        let mut claimed0 = Vec::new();
        let guard0 = shared.claim_warm_batch(&ids, &mut claimed0);
        assert_eq!(claimed0.len(), ids.len());

        // Second rank advisory warm sees every ID already in-flight and claims zero rows.
        let mut claimed1 = Vec::new();
        let guard1 = shared.claim_warm_batch(&ids, &mut claimed1);
        drop(guard1);
        assert!(claimed1.is_empty());

        // Live gather arriving mid-warm coalesces onto the warm fetch instead of reading disk.
        let reqs: Vec<(i64, usize)> = ids.iter().copied().enumerate().map(|(p, id)| (id, p)).collect();
        let mut b = Vec::new();
        let mut m = Vec::new();
        let mut mg = Vec::new();
        let mut waits = Vec::new();
        let mut out = vec![0u8; ids.len() * row_bytes];
        let (_, gather_guard) = shared.probe_and_claim_batch(
            &reqs,
            &mut out,
            weights,
            scales,
            ids.len() * weights,
            &mut b,
            &mut m,
            &mut mg,
            &mut waits,
        );
        drop(gather_guard);
        assert!(m.is_empty());
        assert_eq!(waits.len(), ids.len());

        // Complete advisory warm; live gather wakes and receives exact bytes, and subsequent
        // probe hits 100% in cache.
        let mut warm_out = vec![0u8; claimed0.len() * row_bytes];
        fill_synth_batch(&claimed0, &mut warm_out, weights, scales);
        let (added, evicted) =
            guard0.publish_and_insert_advisory(&warm_out, claimed0.len(), weights, scales);
        assert_eq!(added as usize, ids.len());
        assert_eq!(evicted, 0);

        let mut wait_buf = vec![0u8; row_bytes];
        for (id, begin, end, inflight) in waits.drain(..) {
            assert!(inflight.wait_copy(&mut wait_buf));
            let (ew, es) = synth_row(id, weights, scales);
            assert_eq!(&wait_buf[..weights], &ew[..]);
            assert_eq!(&wait_buf[weights..], &es[..]);
            assert_eq!(end - begin, 1);
        }

        let (hits, g2) = shared.probe_and_claim_batch(
            &reqs,
            &mut out,
            weights,
            scales,
            ids.len() * weights,
            &mut b,
            &mut m,
            &mut mg,
            &mut waits,
        );
        drop(g2);
        assert_eq!(hits as usize, ids.len());
        assert!(m.is_empty());
        assert!(waits.is_empty());
    }

    #[test]
    #[ignore = "CPU release A/B microbenchmark: 4x split RowCache vs SharedRowCache (Wide 4x RAM + Narrow 4x IOPS)"]
    fn bench_shared_row_cache_dp4_ep4_wide_and_narrow_ab() {
        use std::{
            hint::black_box,
            sync::{
                Barrier,
                atomic::{AtomicU64, AtomicUsize, Ordering},
            },
            time::Instant,
        };

        // Same total host RAM budget (4 MiB payload across 4 DP4-EP4 ranks) at DSV41-Flash row
        // geometry (256 B weights + 8 B scales = 264 B/row):
        //   Base: 4 independent 1 MiB RowCaches (~3,600 rows/rank)
        //   Opt:  1 shared 4 MiB SharedRowCache (~14,500 unique rows shared across all 4 ranks)
        let weights = 256usize;
        let scales = 8usize;
        let row_bytes = weights + scales;
        let total_budget = 4usize << 20;
        let per_rank_budget = total_budget / 4;
        let table_rows = 200_000usize;

        // Workload 1 (Wide DP4-EP4): 10,000-row hot working set (~2.64 MiB) + cold scan noise.
        // Fits in the 4 MiB shared cache (~14,500 rows) while overflowing each split 1 MiB cache
        // (~3,600 rows/rank).
        let hot_rows = 10_000i64;
        let waves = 160usize;
        let batch_len = 128usize;
        let mut wide_batches: Vec<Vec<Vec<i64>>> = vec![Vec::with_capacity(waves); 4];
        let mut state = 0x5EED_CAFE_1234_5678u64;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for wave in 0..waves {
            for rank in 0..4usize {
                let mut ids = Vec::with_capacity(batch_len);
                for _ in 0..batch_len {
                    let r = next_u64();
                    let id = if (r & 15) == 0 {
                        hot_rows + (r as i64).abs() % 50_000
                    } else {
                        ((r >> 4) as i64).abs() % hot_rows
                    };
                    ids.push(id);
                }
                wide_batches[rank].push(ids);
            }
            let _ = wave;
        }

        let mut wide_base_runs = [(0u128, 0u64, 0u64); 3];
        let mut wide_opt_runs = [(0u128, 0u64, 0u64); 3];
        let mut wide_opt_chk = 0u64;
        for run in 0..3 {
            // Base: 4 private split RowCaches (1 MiB each).
            let mut split_caches: Vec<RowCache> = (0..4)
                .map(|_| RowCache::new(per_rank_budget, table_rows, row_bytes).unwrap())
                .collect();
            let mut base_hits = 0u64;
            let mut base_misses = 0u64;
            let mut chk = 0u64;
            let t0 = Instant::now();
            for wave in 0..waves {
                for rank in 0..4usize {
                    let mut reqs: Vec<(i64, usize)> = wide_batches[rank][wave]
                        .iter()
                        .copied()
                        .enumerate()
                        .map(|(p, id)| (id, p))
                        .collect();
                    reqs.sort_unstable_by_key(|&(id, _)| id);
                    let mut out = vec![0u8; batch_len * row_bytes];
                    let scale_base = batch_len * weights;
                    let mut miss_ids = Vec::new();
                    let mut miss_groups = Vec::new();
                    let mut b = 0;
                    while b < reqs.len() {
                        let id = reqs[b].0;
                        let mut e = b + 1;
                        while e < reqs.len() && reqs[e].0 == id {
                            e += 1;
                        }
                        if let Some(payload) = split_caches[rank].get(id) {
                            base_hits += 1;
                            for &(_, row) in &reqs[b..e] {
                                out[row * weights..(row + 1) * weights]
                                    .copy_from_slice(&payload[..weights]);
                                out[scale_base + row * scales..scale_base + (row + 1) * scales]
                                    .copy_from_slice(&payload[weights..]);
                            }
                        } else {
                            base_misses += 1;
                            miss_ids.push(id);
                            miss_groups.push((b, e));
                        }
                        b = e;
                    }
                    if !miss_ids.is_empty() {
                        let c = miss_ids.len();
                        let mut mout = vec![0u8; c * row_bytes];
                        fill_synth_batch(&miss_ids, &mut mout, weights, scales);
                        for (idx, &(gb, ge)) in miss_groups.iter().enumerate() {
                            let w = &mout[idx * weights..(idx + 1) * weights];
                            let s = &mout[c * weights + idx * scales..c * weights + (idx + 1) * scales];
                            for &(_, row) in &reqs[gb..ge] {
                                out[row * weights..(row + 1) * weights].copy_from_slice(w);
                                out[scale_base + row * scales..scale_base + (row + 1) * scales]
                                    .copy_from_slice(s);
                            }
                            split_caches[rank].insert(miss_ids[idx], w, s);
                        }
                    }
                    chk = chk.wrapping_add(
                        out.iter().step_by(31).fold(0u64, |a, &v| a.wrapping_add(v as u64)),
                    );
                }
            }
            wide_base_runs[run] = (t0.elapsed().as_nanos(), base_hits, base_misses);
            let wide_base_chk = black_box(chk);

            // Opt: 1 shared 4 MiB SharedRowCache across all 4 ranks.
            let shared = SharedRowCache::new(total_budget, table_rows, row_bytes).unwrap();
            let mut opt_hits = 0u64;
            let mut opt_misses = 0u64;
            let mut chk2 = 0u64;
            let mut bucketed = Vec::new();
            let mut miss_ids = Vec::new();
            let mut miss_groups = Vec::new();
            let mut waits = Vec::new();
            let t1 = Instant::now();
            for wave in 0..waves {
                for rank in 0..4usize {
                    let mut reqs: Vec<(i64, usize)> = wide_batches[rank][wave]
                        .iter()
                        .copied()
                        .enumerate()
                        .map(|(p, id)| (id, p))
                        .collect();
                    reqs.sort_unstable_by_key(|&(id, _)| id);
                    let mut out = vec![0u8; batch_len * row_bytes];
                    let scale_base = batch_len * weights;
                    let (hits, guard) = shared.probe_and_claim_batch(
                        &reqs,
                        &mut out,
                        weights,
                        scales,
                        scale_base,
                        &mut bucketed,
                        &mut miss_ids,
                        &mut miss_groups,
                        &mut waits,
                    );
                    opt_hits += hits;
                    opt_misses += miss_ids.len() as u64;
                    if !miss_ids.is_empty() {
                        let c = miss_ids.len();
                        let mut mout = vec![0u8; c * row_bytes];
                        fill_synth_batch(&miss_ids, &mut mout, weights, scales);
                        for (idx, &(gb, ge)) in miss_groups.iter().enumerate() {
                            let w = &mout[idx * weights..(idx + 1) * weights];
                            let s = &mout[c * weights + idx * scales..c * weights + (idx + 1) * scales];
                            for &(_, row) in &reqs[gb..ge] {
                                out[row * weights..(row + 1) * weights].copy_from_slice(w);
                                out[scale_base + row * scales..scale_base + (row + 1) * scales]
                                    .copy_from_slice(s);
                            }
                        }
                        guard.publish_all(&mout, c, weights, scales);
                        shared.commit_batch(&miss_ids, &mout, weights, scales);
                    } else {
                        drop(guard);
                    }
                    chk2 = chk2.wrapping_add(
                        out.iter().step_by(31).fold(0u64, |a, &v| a.wrapping_add(v as u64)),
                    );
                }
            }
            wide_opt_runs[run] = (t1.elapsed().as_nanos(), opt_hits, opt_misses);
            wide_opt_chk = black_box(chk2);
            assert_eq!(wide_base_chk, wide_opt_chk);
        }
        wide_base_runs.sort_unstable_by_key(|r| r.0);
        wide_opt_runs.sort_unstable_by_key(|r| r.0);
        let (wb_ns, wb_hits, wb_misses) = wide_base_runs[1];
        let (wo_ns, wo_hits, wo_misses) = wide_opt_runs[1];
        eprintln!(
            "BENCH_SHARED_ROWCACHE wide_4rank_4mib: base_med={:.2}ms (hits={wb_hits} misses={wb_misses} hit_rate={:.1}%) opt_med={:.2}ms (hits={wo_hits} misses={wo_misses} hit_rate={:.1}%) miss_reduction={:.2}x chk={wide_opt_chk}",
            wb_ns as f64 / 1e6,
            100.0 * wb_hits as f64 / (wb_hits + wb_misses) as f64,
            wo_ns as f64 / 1e6,
            100.0 * wo_hits as f64 / (wo_hits + wo_misses) as f64,
            wb_misses as f64 / wo_misses.max(1) as f64,
        );

        // Workload 2 (Narrow DP4-EP4 lockstep): 4 concurrent threads requesting identical cold
        // 128-row batches across 40 waves (3-run measurement). Measures actual fetched disk rows
        // (4x -> ~1x via single-flight coalescing) and verifies exact byte checksum parity.
        let narrow_waves = 40usize;
        let narrow_batches: Vec<Vec<i64>> = (0..narrow_waves)
            .map(|w| (0..128i64).map(|k| (w as i64) * 128 + k).collect())
            .collect();
        let base_fetches = (narrow_waves * 128 * 4) as u64;
        let mut expected_single_rank_chk = 0u64;
        for ids in &narrow_batches {
            let mut mout = vec![0u8; ids.len() * row_bytes];
            fill_synth_batch(ids, &mut mout, weights, scales);
            expected_single_rank_chk = expected_single_rank_chk.wrapping_add(
                mout.iter()
                    .step_by(31)
                    .fold(0u64, |a, &v| a.wrapping_add(v as u64)),
            );
        }
        let expected_narrow_chk = expected_single_rank_chk.wrapping_mul(4);

        let mut narrow_runs = [(0u128, 0u64); 3];
        for run in 0..3 {
            let opt_fetches = Arc::new(AtomicUsize::new(0));
            let opt_chk = Arc::new(AtomicU64::new(0));
            let shared = Arc::new(SharedRowCache::new(total_budget, table_rows, row_bytes).unwrap());
            let bar = Arc::new(Barrier::new(4));
            let t_narrow = Instant::now();
            std::thread::scope(|scope| {
                for _ in 0..4usize {
                    let shared = Arc::clone(&shared);
                    let bar = Arc::clone(&bar);
                    let opt_fetches = Arc::clone(&opt_fetches);
                    let opt_chk = Arc::clone(&opt_chk);
                    let narrow_batches = &narrow_batches;
                    scope.spawn(move || {
                        let mut bucketed = Vec::new();
                        let mut miss_ids = Vec::new();
                        let mut miss_groups = Vec::new();
                        let mut waits = Vec::new();
                        let mut wait_buf = vec![0u8; row_bytes];
                        let mut local_chk = 0u64;
                        for ids in narrow_batches {
                            let mut reqs: Vec<(i64, usize)> =
                                ids.iter().copied().enumerate().map(|(p, id)| (id, p)).collect();
                            reqs.sort_unstable_by_key(|&(id, _)| id);
                            let mut out = vec![0u8; ids.len() * row_bytes];
                            let scale_base = ids.len() * weights;
                            bar.wait();
                            let (_, guard) = shared.probe_and_claim_batch(
                                &reqs,
                                &mut out,
                                weights,
                                scales,
                                scale_base,
                                &mut bucketed,
                                &mut miss_ids,
                                &mut miss_groups,
                                &mut waits,
                            );
                            let owned = miss_ids.len();
                            let mut mout = vec![0u8; owned * row_bytes];
                            if owned > 0 {
                                opt_fetches.fetch_add(owned, Ordering::Relaxed);
                                fill_synth_batch(&miss_ids, &mut mout, weights, scales);
                                for (idx, &(gb, ge)) in miss_groups.iter().enumerate() {
                                    let w = &mout[idx * weights..(idx + 1) * weights];
                                    let s = &mout[owned * weights + idx * scales
                                        ..owned * weights + (idx + 1) * scales];
                                    for &(_, row) in &reqs[gb..ge] {
                                        out[row * weights..(row + 1) * weights].copy_from_slice(w);
                                        out[scale_base + row * scales..scale_base + (row + 1) * scales]
                                            .copy_from_slice(s);
                                    }
                                }
                                guard.publish_all(&mout, owned, weights, scales);
                                shared.commit_batch(&miss_ids, &mout, weights, scales);
                            } else {
                                drop(guard);
                            }
                            for (_, gb, ge, inflight) in waits.drain(..) {
                                assert!(inflight.wait_copy(&mut wait_buf));
                                for &(_, row) in &reqs[gb..ge] {
                                    out[row * weights..(row + 1) * weights]
                                        .copy_from_slice(&wait_buf[..weights]);
                                    out[scale_base + row * scales..scale_base + (row + 1) * scales]
                                        .copy_from_slice(&wait_buf[weights..]);
                                }
                            }
                            local_chk = local_chk.wrapping_add(
                                out.iter()
                                    .step_by(31)
                                    .fold(0u64, |a, &v| a.wrapping_add(v as u64)),
                            );
                        }
                        opt_chk.fetch_add(local_chk, Ordering::Relaxed);
                    });
                }
            });
            let got_fetches = opt_fetches.load(Ordering::Relaxed) as u64;
            assert_eq!(opt_chk.load(Ordering::Relaxed), expected_narrow_chk);
            assert!(
                got_fetches <= base_fetches / 2,
                "narrow 4-rank coalescing expected >2x fetch reduction, got {got_fetches}/{base_fetches}"
            );
            narrow_runs[run] = (t_narrow.elapsed().as_nanos(), got_fetches);
        }
        narrow_runs.sort_unstable_by_key(|r| r.1);
        let (med_ns, med_fetches) = narrow_runs[1];
        eprintln!(
            "BENCH_SHARED_ROWCACHE narrow_4rank_lockstep: base_disk_rows={base_fetches} opt_disk_rows_med={med_fetches} (runs={:?}) fetch_reduction={:.2}x wall={:.2}ms chk={expected_narrow_chk}",
            [narrow_runs[0].1, narrow_runs[1].1, narrow_runs[2].1],
            base_fetches as f64 / med_fetches as f64,
            med_ns as f64 / 1e6,
        );
    }

    #[test]
    fn inflight_wait_copy_timeout_bounds_stalled_owner() {
        let row = InflightRow::new();
        let mut out = [0u8; 16];
        let t0 = std::time::Instant::now();
        assert_eq!(
            row.wait_copy_timeout(&mut out, std::time::Duration::from_millis(20)),
            WaitCopyOutcome::TimedOut,
            "stalled Loading owner must time out and return TimedOut so waiter falls back"
        );
        assert!(
            t0.elapsed() < std::time::Duration::from_secs(2),
            "bounded wait must not block indefinitely"
        );

        // Publishing before timeout succeeds with exact bytes.
        let payload = vec![0x5Au8; 16].into_boxed_slice();
        row.publish_ready(payload);
        assert_eq!(
            row.wait_copy_timeout(&mut out, std::time::Duration::from_millis(20)),
            WaitCopyOutcome::Ready
        );
        assert_eq!(out, [0x5Au8; 16]);
    }

    #[test]
    fn publish_all_and_advisory_panic_wakes_coalesced_waiters_as_failed() {
        let weights = 32usize;
        let scales = 8usize;
        let row_bytes = weights + scales;
        let shared = Arc::new(SharedRowCache::new(64 * 1024, 1024, row_bytes).unwrap());

        for advisory in [false, true] {
            let ids = [10i64, 11i64];
            let reqs = [(ids[0], 0usize), (ids[1], 1usize)];
            let mut out = vec![0u8; 2 * row_bytes];
            let mut bucketed = Vec::new();
            let mut miss_ids = Vec::new();
            let mut miss_groups = Vec::new();
            let mut waits = Vec::new();
            let (_, guard) = shared.probe_and_claim_batch(
                &reqs,
                &mut out,
                weights,
                scales,
                2 * weights,
                &mut bucketed,
                &mut miss_ids,
                &mut miss_groups,
                &mut waits,
            );
            assert_eq!(miss_ids.len(), 2);
            assert!(waits.is_empty());

            // Sibling joins both in-flight rows as coalesced waiters.
            let mut sib_out = vec![0u8; 2 * row_bytes];
            let mut sib_bucketed = Vec::new();
            let mut sib_miss_ids = Vec::new();
            let mut sib_miss_groups = Vec::new();
            let mut sib_waits = Vec::new();
            let (_, sib_guard) = shared.probe_and_claim_batch(
                &reqs,
                &mut sib_out,
                weights,
                scales,
                2 * weights,
                &mut sib_bucketed,
                &mut sib_miss_ids,
                &mut sib_miss_groups,
                &mut sib_waits,
            );
            drop(sib_guard);
            assert!(sib_miss_ids.is_empty());
            assert_eq!(sib_waits.len(), 2);

            // Trigger an out-of-bounds panic mid-publish using a truncated `miss_output`.
            // Because `self.claims` stays owned until each packed row is built, `Drop` must
            // remove any remaining shard entries and transition every unpublished waiter to `Failed`.
            let truncated = vec![0x77u8; row_bytes];
            let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if advisory {
                    let _ = guard.publish_and_insert_advisory(&truncated, 2, weights, scales);
                } else {
                    guard.publish_all(&truncated, 2, weights, scales);
                }
            }));
            assert!(panic_res.is_err(), "truncated slice must panic");

            // Every coalesced waiter must transition to `Failed` (not remain `Loading` until
            // timeout); distinguish `Failed` from `TimedOut` explicitly with a generous timeout.
            let mut buf = vec![0u8; row_bytes];
            for (_, _, _, inflight) in sib_waits {
                assert_eq!(
                    inflight.wait_copy_timeout(&mut buf, std::time::Duration::from_secs(5)),
                    WaitCopyOutcome::Failed,
                    "panic mid-publish (advisory={advisory}) must wake waiters as Failed, not TimedOut"
                );
            }
            // Shard inflight maps must have zero leaked entries.
            for shard in &shared.shards {
                assert!(
                    shard
                        .state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .inflight
                        .is_empty()
                );
            }
        }
    }
}
