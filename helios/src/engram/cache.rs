/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Fixed-capacity, two-choice four-way row storage for immutable embedding tables.

use crate::Result;

const WAYS: usize = 4;
const PINNED: u64 = 1 << 63;
const CLOCK_MASK: u64 = !PINNED;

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
            // For `sets == 1`, `clock` advanced by `WAYS == capacity()`, so way 0 aged
            // out by 1 tick. For `sets >= 2`, all `2 * WAYS` ways remain pinned during
            // `victim`/`insert_advisory` (`clock == 8 < capacity` on `sets >= 3` and
            // `clock - 1 == 7 < 8` on `sets == 2`). For `sets >= 3`, `insert`'s `tick()`
            // also leaves all `2 * WAYS` ways pinned, hitting `Victim::AllPinned` in `admit`.
            if sets >= 2 {
                assert!(matches!(
                    pin_opt.victim(target, row_hash(target)),
                    Victim::AllPinned
                ));
            }
            w.fill(0xEE);
            s.fill(0xDD);
            let adv_opt = pin_opt.insert_advisory(target, &w, &s);
            let adv_ref = pin_ref.insert_advisory(target, &w, &s);
            assert_eq!(
                (adv_opt.added, adv_opt.evicted),
                (adv_ref.added, adv_ref.evicted),
                "all-pinned insert_advisory mismatch at sets={sets}"
            );
            if sets >= 2 {
                assert!(!adv_opt.added && !adv_opt.evicted);
            }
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
}
