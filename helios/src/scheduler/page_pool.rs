/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Cache-resident hierarchical bitset and buddy page allocator for KV pages.

use std::fmt;

use crate::cache::PageId;

/// Maximum binary buddy order (`2^8 = 256` pages per aligned block).
const MAX_ORDER: usize = 8;

/// Pages spanned by a single `PagePool` level-1 summary word (`64` `u64`
/// availability words × `64` pages/word = `4,096` pages, occupying `512 B` of
/// order-0 bitset).
pub(super) const SUMMARY_WORD_PAGES: usize = (u64::BITS as usize) * (u64::BITS as usize);

#[inline]
fn pair_and_compact(word: u64) -> u32 {
    let mut x = word & (word >> 1) & 0x5555_5555_5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
    x = (x | (x >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x >> 4)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x >> 8)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x >> 16)) & 0x0000_0000_FFFF_FFFF;
    x as u32
}

#[inline]
fn expand_pairs(half: u32) -> u64 {
    let mut x = half as u64;
    x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
    x = (x | (x << 1)) & 0x5555_5555_5555_5555;
    x | (x << 1)
}

#[inline]
fn word_count_for_bits(bits: usize) -> usize {
    bits.div_ceil(64)
}

/// Free KV page pool backed by a two-level availability bitset, a singleton-hole
/// summary bitmap, and hierarchical full-block buddy bitmaps (orders `1..=8`, up to
/// 256 contiguous pages).
///
/// For a 92,387-page pool, the entire structure occupies ~23 KiB in contiguous
/// vectors (L1d-resident) and supports O(1)-amortized insert/remove/pop_first/pop_last,
/// summary-bitmap isolated-singleton lookup (O(N/4096) worst-case summary words;
/// 23 words for 92k pages), and best-fit buddy contiguous allocation without
/// B-tree node chasing.
#[derive(Clone, Default)]
pub(crate) struct PagePool {
    /// Order-0 availability bitmap: bit `p` is 1 iff `PageId(p)` is free.
    words: Vec<u64>,
    /// Summary bitmap: bit `w` is 1 iff `words[w] != 0`.
    summary: Vec<u64>,
    /// Singleton summary bitmap: bit `w` is 1 iff `words[w]` contains at least one
    /// isolated 1-page free hole (both adjacent pages occupied).
    singleton_summary: Vec<u64>,
    /// `full[k - 1]` holds order-`k` (`k = 1..=MAX_ORDER`) full-block bits:
    /// bit `b` is 1 iff every page in `[b << k .. (b + 1) << k)` is free.
    full: [Vec<u64>; MAX_ORDER],
    /// Exact count of isolated (uncoalesced) aligned blocks at each order `0..MAX_ORDER`.
    isolated_counts: [usize; MAX_ORDER],
    /// Exact count of free pages currently in the pool.
    len: usize,
}

impl PagePool {
    /// Creates a pool with pages `0..pages` all initially free.
    pub(crate) fn new(pages: u32) -> Self {
        let total = pages as usize;
        if total == 0 {
            return Self::default();
        }
        let num_words = word_count_for_bits(total);
        let mut words = vec![u64::MAX; num_words];
        let rem = total & 63;
        if rem != 0 {
            words[num_words - 1] = (1u64 << rem) - 1;
        }
        let num_summary = word_count_for_bits(num_words);
        let mut summary = vec![u64::MAX; num_summary];
        let srem = num_words & 63;
        if srem != 0 {
            summary[num_summary - 1] = (1u64 << srem) - 1;
        }
        let mut full: [Vec<u64>; MAX_ORDER] = std::array::from_fn(|_| Vec::new());
        let mut prev_bits = num_words << 6;
        for level in 0..MAX_ORDER {
            let level_bits = prev_bits >> 1;
            let level_words = word_count_for_bits(level_bits.max(1));
            let mut next = vec![0u64; level_words];
            let prev: &[u64] = if level == 0 {
                &words
            } else {
                &full[level - 1]
            };
            for (pw, &word) in prev.iter().enumerate() {
                if word == 0 {
                    continue;
                }
                let compacted = pair_and_compact(word) as u64;
                let dst = pw >> 1;
                if (pw & 1) == 0 {
                    next[dst] |= compacted;
                } else {
                    next[dst] |= compacted << 32;
                }
            }
            full[level] = next;
            prev_bits = level_bits;
        }
        let mut singleton_summary = vec![0u64; num_summary];
        if total == 1 {
            singleton_summary[0] = 1;
        }
        // Bit `order` of `total` equals `floor(total / 2^order) - 2 * floor(total / 2^(order + 1))`,
        // the exact count of uncoalesced aligned buddy blocks of size `2^order` in `[0..total)`.
        let isolated_counts: [usize; MAX_ORDER] = std::array::from_fn(|order| (total >> order) & 1);
        Self {
            words,
            summary,
            singleton_summary,
            full,
            isolated_counts,
            len: total,
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[cfg(test)]
    pub(crate) fn clear(&mut self) {
        self.words.fill(0);
        self.summary.fill(0);
        self.singleton_summary.fill(0);
        for level in &mut self.full {
            level.fill(0);
        }
        self.isolated_counts.fill(0);
        self.len = 0;
    }

    #[inline]
    pub(crate) fn contains_raw(&self, page: usize) -> bool {
        let w = page >> 6;
        w < self.words.len() && (self.words[w] & (1u64 << (page & 63))) != 0
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn contains(&self, page: &PageId) -> bool {
        self.contains_raw(page.0 as usize)
    }

    fn ensure_capacity_for(&mut self, page: u32) {
        let needed_words = (page as usize >> 6) + 1;
        if needed_words <= self.words.len() {
            return;
        }
        self.words.resize(needed_words, 0);
        let needed_summary = word_count_for_bits(needed_words);
        if needed_summary > self.summary.len() {
            self.summary.resize(needed_summary, 0);
            self.singleton_summary.resize(needed_summary, 0);
        }
        let mut bits = needed_words << 6;
        for level in 0..MAX_ORDER {
            bits >>= 1;
            let lw = word_count_for_bits(bits.max(1));
            if lw > self.full[level].len() {
                self.full[level].resize(lw, 0);
            }
        }
    }

    #[inline]
    fn word_singletons(&self, w: usize) -> u64 {
        let word = self.words[w];
        if word == 0 {
            return 0;
        }
        let prev_msb = if w > 0 { self.words[w - 1] >> 63 } else { 0 };
        let next_lsb = if w + 1 < self.words.len() {
            self.words[w + 1] & 1
        } else {
            0
        };
        let left_adj = (word << 1) | prev_msb;
        let right_adj = (word >> 1) | (next_lsb << 63);
        word & !left_adj & !right_adj
    }

    #[inline]
    fn refresh_singleton_word(&mut self, w: usize) {
        let sw = w >> 6;
        let shift = w & 63;
        let mask = 1u64 << shift;
        let bit = u64::from(self.word_singletons(w) != 0) << shift;
        self.singleton_summary[sw] = (self.singleton_summary[sw] & !mask) | bit;
    }

    #[inline]
    fn refresh_singletons_around(&mut self, p: usize) {
        let w = p >> 6;
        self.refresh_singleton_word(w);
        let bit = p & 63;
        if bit == 0 && w > 0 {
            self.refresh_singleton_word(w - 1);
        } else if bit == 63 && w + 1 < self.words.len() {
            self.refresh_singleton_word(w + 1);
        }
    }

    /// Marks `page` free. Returns `true` if `page` was not already free.
    pub(crate) fn insert(&mut self, page: PageId) -> bool {
        self.ensure_capacity_for(page.0);
        let p = page.0 as usize;
        let w = p >> 6;
        let bit = 1u64 << (p & 63);
        if (self.words[w] & bit) != 0 {
            return false;
        }
        self.words[w] |= bit;
        self.summary[w >> 6] |= 1u64 << (w & 63);
        self.refresh_singletons_around(p);
        self.len += 1;

        let mut idx = p;
        for level in 0..MAX_ORDER {
            let sib = idx ^ 1;
            let prev: &[u64] = if level == 0 {
                &self.words
            } else {
                &self.full[level - 1]
            };
            // `idx` and `idx ^ 1` share the same 64-bit word.
            if (prev[sib >> 6] & (1u64 << (sib & 63))) == 0 {
                self.isolated_counts[level] += 1;
                break;
            }
            self.isolated_counts[level] -= 1;
            let parent = idx >> 1;
            self.full[level][parent >> 6] |= 1u64 << (parent & 63);
            idx = parent;
        }
        true
    }

    /// Removes `page` from the free pool. Returns `true` if `page` was free.
    pub(crate) fn remove(&mut self, page: &PageId) -> bool {
        let p = page.0 as usize;
        let w = p >> 6;
        if w >= self.words.len() {
            return false;
        }
        let bit = 1u64 << (p & 63);
        if (self.words[w] & bit) == 0 {
            return false;
        }
        self.words[w] &= !bit;
        if self.words[w] == 0 {
            self.summary[w >> 6] &= !(1u64 << (w & 63));
        }
        self.refresh_singletons_around(p);
        self.len -= 1;

        let mut idx = p >> 1;
        for level in 0..MAX_ORDER {
            let fw = idx >> 6;
            let fbit = 1u64 << (idx & 63);
            if fw >= self.full[level].len() || (self.full[level][fw] & fbit) == 0 {
                self.isolated_counts[level] -= 1;
                break;
            }
            self.isolated_counts[level] += 1;
            self.full[level][fw] &= !fbit;
            idx >>= 1;
        }
        true
    }

    /// Removes and returns the lowest free page ID.
    pub(crate) fn pop_first(&mut self) -> Option<PageId> {
        if self.len == 0 {
            return None;
        }
        for (sw, &sword) in self.summary.iter().enumerate() {
            if sword != 0 {
                let w = (sw << 6) + sword.trailing_zeros() as usize;
                let p = (w << 6) + self.words[w].trailing_zeros() as usize;
                let id = PageId(p as u32);
                let removed = self.remove(&id);
                debug_assert!(removed);
                return Some(id);
            }
        }
        None
    }

    /// Removes and returns the highest free page ID.
    #[cfg(test)]
    pub(crate) fn pop_last(&mut self) -> Option<PageId> {
        if self.len == 0 {
            return None;
        }
        for (sw, &sword) in self.summary.iter().enumerate().rev() {
            if sword != 0 {
                let w = (sw << 6) + (63 - sword.leading_zeros() as usize);
                let p = (w << 6) + (63 - self.words[w].leading_zeros() as usize);
                let id = PageId(p as u32);
                let removed = self.remove(&id);
                debug_assert!(removed);
                return Some(id);
            }
        }
        None
    }

    /// Finds the lowest isolated (uncoalesced) aligned block at `order` (`0..=MAX_ORDER`),
    /// meaning its `order + 1` parent block is not completely free.
    fn find_isolated_block(&self, order: usize) -> Option<usize> {
        if order < MAX_ORDER && self.isolated_counts[order] == 0 {
            return None;
        }
        if order == MAX_ORDER {
            for (w, &word) in self.full[MAX_ORDER - 1].iter().enumerate() {
                if word != 0 {
                    return Some((w << 6) + word.trailing_zeros() as usize);
                }
            }
            return None;
        }
        let parent_words = &self.full[order];
        if order == 0 {
            for (sw, &sword) in self.summary.iter().enumerate() {
                let mut smask = sword;
                while smask != 0 {
                    let bit = smask.trailing_zeros() as usize;
                    smask &= smask - 1;
                    let w = (sw << 6) + bit;
                    let cw = self.words[w];
                    let pw = parent_words.get(w >> 1).copied().unwrap_or(0);
                    let phalf = if (w & 1) == 0 {
                        pw as u32
                    } else {
                        (pw >> 32) as u32
                    };
                    let isolated = cw & !expand_pairs(phalf);
                    if isolated != 0 {
                        return Some((w << 6) + isolated.trailing_zeros() as usize);
                    }
                }
            }
            return None;
        }
        let child_words = &self.full[order - 1];
        for (w, &cw) in child_words.iter().enumerate() {
            if cw == 0 {
                continue;
            }
            let pw = parent_words.get(w >> 1).copied().unwrap_or(0);
            let phalf = if (w & 1) == 0 {
                pw as u32
            } else {
                (pw >> 32) as u32
            };
            let isolated = cw & !expand_pairs(phalf);
            if isolated != 0 {
                return Some((w << 6) + isolated.trailing_zeros() as usize);
            }
        }
        None
    }

    /// Returns the left edge `start` of the maximal free contiguous run containing free page `p`.
    #[inline]
    fn run_start_containing(&self, p: usize) -> usize {
        let w0 = p >> 6;
        let b0 = p & 63;
        debug_assert!((self.words[w0] & (1u64 << b0)) != 0);

        let left_in_w0 = (self.words[w0] << (63 - b0)).leading_ones() as usize;
        if left_in_w0 <= b0 {
            p + 1 - left_in_w0
        } else {
            let mut lw = w0;
            while lw > 0 && self.words[lw - 1] == u64::MAX {
                lw -= 1;
            }
            if lw > 0 {
                (lw << 6) - (self.words[lw - 1].leading_ones() as usize)
            } else {
                0
            }
        }
    }

    /// Returns the maximal free contiguous run `[start, end)` containing free page `p`.
    fn run_bounds_containing(&self, p: usize) -> (usize, usize) {
        let w0 = p >> 6;
        let b0 = p & 63;
        let start = self.run_start_containing(p);

        let right_in_w0 = (self.words[w0] >> b0).trailing_ones() as usize;
        let end = if b0 + right_in_w0 < 64 {
            p + right_in_w0
        } else {
            let mut rw = w0 + 1;
            while rw < self.words.len() && self.words[rw] == u64::MAX {
                rw += 1;
            }
            if rw < self.words.len() {
                (rw << 6) + (self.words[rw].trailing_ones() as usize)
            } else {
                self.words.len() << 6
            }
        };

        (start, end)
    }

    /// Visits every maximal contiguous run containing at least one aligned block of size
    /// `1 << order`, jumping past `run_end` after each run so no run is expanded twice.
    /// Stops early if `visit(run_start, run_end)` returns `true`.
    fn scan_order_for_runs(&self, order: usize, mut visit: impl FnMut(usize, usize) -> bool) {
        if order == 0 {
            let total_pages = self.words.len() << 6;
            let mut p = 0usize;
            while p < total_pages {
                let mut w = p >> 6;
                let bit = p & 63;
                if bit != 0 {
                    let rem = self.words[w] >> bit;
                    if rem != 0 {
                        p += rem.trailing_zeros() as usize;
                    } else {
                        w += 1;
                        p = w << 6;
                        continue;
                    }
                } else {
                    let mut sw = w >> 6;
                    let sbit = w & 63;
                    if sw >= self.summary.len() {
                        break;
                    }
                    let srem = self.summary[sw] >> sbit;
                    if srem != 0 {
                        w += srem.trailing_zeros() as usize;
                    } else {
                        sw += 1;
                        while sw < self.summary.len() && self.summary[sw] == 0 {
                            sw += 1;
                        }
                        if sw >= self.summary.len() {
                            break;
                        }
                        w = (sw << 6) + self.summary[sw].trailing_zeros() as usize;
                    }
                    if w >= self.words.len() {
                        break;
                    }
                    p = (w << 6) + self.words[w].trailing_zeros() as usize;
                }
                let (start, end) = self.run_bounds_containing(p);
                if visit(start, end) {
                    return;
                }
                p = end + 1;
            }
            return;
        }

        let bitmap = &self.full[order - 1];
        let total_blocks = bitmap.len() << 6;
        let mut b = 0usize;
        while b < total_blocks {
            let fw = b >> 6;
            let shifted = bitmap[fw] >> (b & 63);
            if shifted == 0 {
                b = (fw + 1) << 6;
                continue;
            }
            b += shifted.trailing_zeros() as usize;
            let anchor = b << order;
            let (start, end) = self.run_bounds_containing(anchor);
            if visit(start, end) {
                return;
            }
            b = (end >> order) + 1;
        }
    }

    /// Picks a single free page without splitting large contiguous runs: prefers a true
    /// 1-page isolated hole (both neighbors occupied) via `singleton_summary` (scanning at
    /// most `words.len().div_ceil(64)` = O(N/4096) summary words; 23 words at 92k pages),
    /// otherwise takes the left edge of the smallest uncoalesced buddy block's run
    /// (skipping empty orders in O(1) via `isolated_counts`; the `order == MAX_ORDER`
    /// fallback scans `full[MAX_ORDER - 1]`).
    fn find_single_page(&self) -> Option<u32> {
        for (sw, &sword) in self.singleton_summary.iter().enumerate() {
            if sword != 0 {
                let w = (sw << 6) + sword.trailing_zeros() as usize;
                let singletons = self.word_singletons(w);
                debug_assert!(singletons != 0);
                return Some(((w << 6) + singletons.trailing_zeros() as usize) as u32);
            }
        }
        for order in 0..=MAX_ORDER {
            if let Some(block_idx) = self.find_isolated_block(order) {
                return Some(self.run_start_containing(block_idx << order) as u32);
            }
        }
        None
    }

    /// Finds the best-fit contiguous run of at least `need` free pages (`need >= 2`).
    ///
    /// By the pigeonhole principle, every contiguous run of length `>= need` contains at
    /// least one aligned block of size `2^order` where `2^(order + 1) - 1 <= need`.
    fn find_best_fit_run(&self, need: usize) -> Option<u32> {
        debug_assert!(need >= 2);
        let order = (((need + 1) >> 1).ilog2() as usize).min(MAX_ORDER);
        let mut best: Option<(usize, u32)> = None;
        self.scan_order_for_runs(order, |start, end| {
            let len = end - start;
            if len >= need {
                if len == need {
                    best = Some((len, start as u32));
                    return true;
                }
                if best.is_none_or(|(best_len, _)| len < best_len) {
                    best = Some((len, start as u32));
                }
            }
            false
        });
        best.map(|(_, start)| start)
    }

    /// Finds the globally longest contiguous free run in the pool (greedy-optimal fallback
    /// when no single run satisfies the remaining allocation count).
    fn find_largest_run(&self) -> Option<u32> {
        let highest_order = (1..=MAX_ORDER)
            .rev()
            .find(|&ord| self.full[ord - 1].iter().any(|&w| w != 0))
            .unwrap_or(0);
        // Any run of length >= 2^highest_order contains an aligned block at highest_order - 1.
        let scan_order = highest_order.saturating_sub(1);
        let mut longest: Option<(usize, u32)> = None;
        self.scan_order_for_runs(scan_order, |start, end| {
            let len = end - start;
            if longest.is_none_or(|(best_len, _)| len > best_len) {
                longest = Some((len, start as u32));
            }
            false
        });
        longest.map(|(_, start)| start)
    }

    /// Extends `out` contiguously starting at `start` while pages are free, up to `remaining`.
    fn take_contiguous_from(&mut self, mut p: u32, remaining: &mut usize, out: &mut Vec<PageId>) {
        while *remaining > 0 {
            if !self.remove(&PageId(p)) {
                break;
            }
            out.push(PageId(p));
            *remaining -= 1;
            let Some(next) = p.checked_add(1) else {
                break;
            };
            p = next;
        }
    }

    /// Allocates `count` pages using best-fit contiguous-run placement, preferring pages
    /// immediately following `after` when extending an existing sequence.
    ///
    /// Returned pages are ordered so contiguous runs appear in ascending page-ID order.
    pub(crate) fn allocate_contiguous_near(
        &mut self,
        count: usize,
        after: Option<PageId>,
    ) -> Vec<PageId> {
        debug_assert!(self.len >= count);
        let mut out = Vec::with_capacity(count);
        if count == 0 {
            return out;
        }
        let mut remaining = count;
        if let Some(prev) = after
            && let Some(next) = prev.0.checked_add(1)
        {
            self.take_contiguous_from(next, &mut remaining, &mut out);
        }
        while remaining > 0 {
            let start = if remaining == 1 {
                self.find_single_page()
            } else {
                self.find_best_fit_run(remaining)
                    .or_else(|| self.find_largest_run())
            }
            .unwrap_or_else(|| {
                panic!("PagePool::allocate_contiguous_near exhausted with {remaining} remaining")
            });
            self.take_contiguous_from(start, &mut remaining, &mut out);
        }
        out
    }

    /// Sets `backing[p] = true` for every free page `p < backing.len()`.
    pub(crate) fn fill_backing(&self, backing: &mut [bool]) {
        for (sw, &sword) in self.summary.iter().enumerate() {
            let mut smask = sword;
            while smask != 0 {
                let sbit = smask.trailing_zeros() as usize;
                smask &= smask - 1;
                let w = (sw << 6) + sbit;
                let base = w << 6;
                if base >= backing.len() {
                    return;
                }
                let mut mask = self.words[w];
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let idx = base + bit;
                    if idx < backing.len() {
                        backing[idx] = true;
                    }
                }
            }
        }
    }

    /// Iterates over all free page IDs in strictly ascending order.
    pub(crate) fn iter(&self) -> PagePoolIter<'_> {
        PagePoolIter {
            pool: self,
            summary_idx: 0,
            summary_mask: self.summary.first().copied().unwrap_or(0),
            word_idx: 0,
            word_mask: 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn assert_invariants(&self) {
        assert_eq!(
            self.singleton_summary.len(),
            self.summary.len(),
            "singleton_summary length drifted from summary"
        );
        let mut count = 0usize;
        for (w, &word) in self.words.iter().enumerate() {
            count += word.count_ones() as usize;
            let sbit = (self.summary[w >> 6] >> (w & 63)) & 1;
            assert_eq!(sbit != 0, word != 0, "summary bit drifted at word {w}");
            let sing_bit = (self.singleton_summary[w >> 6] >> (w & 63)) & 1;
            let expected_sing = self.word_singletons(w) != 0;
            assert_eq!(
                sing_bit != 0,
                expected_sing,
                "singleton_summary bit drifted at word {w}"
            );
        }
        if let Some(&last_sing) = self.singleton_summary.last() {
            let rem = self.words.len() & 63;
            if rem != 0 {
                assert_eq!(
                    last_sing >> rem,
                    0,
                    "singleton_summary has stray bits past words.len()"
                );
            }
        }
        assert_eq!(self.len, count, "len drifted from words popcount");
        for level in 0..MAX_ORDER {
            let prev: &[u64] = if level == 0 {
                &self.words
            } else {
                &self.full[level - 1]
            };
            let mut expected_isolated = 0usize;
            for (w, &cw) in prev.iter().enumerate() {
                if cw == 0 {
                    continue;
                }
                let pw = self.full[level].get(w >> 1).copied().unwrap_or(0);
                let phalf = if (w & 1) == 0 {
                    pw as u32
                } else {
                    (pw >> 32) as u32
                };
                expected_isolated += (cw & !expand_pairs(phalf)).count_ones() as usize;
            }
            assert_eq!(
                self.isolated_counts[level], expected_isolated,
                "isolated_counts drifted at order {level}"
            );
            for (fw, &actual) in self.full[level].iter().enumerate() {
                let lo = prev.get(fw << 1).copied().unwrap_or(0);
                let hi = prev.get((fw << 1) + 1).copied().unwrap_or(0);
                let expected =
                    (pair_and_compact(lo) as u64) | ((pair_and_compact(hi) as u64) << 32);
                assert_eq!(
                    actual, expected,
                    "full bitmap drifted at order {} word {fw}",
                    level + 1
                );
            }
        }
    }
}

impl PartialEq for PagePool {
    fn eq(&self, other: &Self) -> bool {
        if self.len != other.len {
            return false;
        }
        let max_words = self.words.len().max(other.words.len());
        for w in 0..max_words {
            let a = self.words.get(w).copied().unwrap_or(0);
            let b = other.words.get(w).copied().unwrap_or(0);
            if a != b {
                return false;
            }
        }
        true
    }
}

impl Eq for PagePool {}

impl fmt::Debug for PagePool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}

impl Extend<PageId> for PagePool {
    fn extend<T: IntoIterator<Item = PageId>>(&mut self, iter: T) {
        for page in iter {
            self.insert(page);
        }
    }
}

impl FromIterator<PageId> for PagePool {
    fn from_iter<T: IntoIterator<Item = PageId>>(iter: T) -> Self {
        let mut pool = Self::default();
        pool.extend(iter);
        pool
    }
}

pub(crate) struct PagePoolIter<'a> {
    pool: &'a PagePool,
    summary_idx: usize,
    summary_mask: u64,
    word_idx: usize,
    word_mask: u64,
}

impl Iterator for PagePoolIter<'_> {
    type Item = PageId;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.word_mask != 0 {
                let bit = self.word_mask.trailing_zeros() as usize;
                self.word_mask &= self.word_mask - 1;
                return Some(PageId(((self.word_idx << 6) + bit) as u32));
            }
            while self.summary_mask == 0 {
                self.summary_idx += 1;
                if self.summary_idx >= self.pool.summary.len() {
                    return None;
                }
                self.summary_mask = self.pool.summary[self.summary_idx];
            }
            let sbit = self.summary_mask.trailing_zeros() as usize;
            self.summary_mask &= self.summary_mask - 1;
            self.word_idx = (self.summary_idx << 6) + sbit;
            self.word_mask = self.pool.words[self.word_idx];
        }
    }
}

pub(crate) struct PagePoolIntoIter {
    pool: PagePool,
}

impl Iterator for PagePoolIntoIter {
    type Item = PageId;

    fn next(&mut self) -> Option<Self::Item> {
        self.pool.pop_first()
    }
}

impl IntoIterator for PagePool {
    type Item = PageId;
    type IntoIter = PagePoolIntoIter;

    fn into_iter(self) -> Self::IntoIter {
        PagePoolIntoIter { pool: self }
    }
}

impl<'a> IntoIterator for &'a PagePool {
    type Item = PageId;
    type IntoIter = PagePoolIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn count_runs(pages: &[PageId]) -> usize {
        if pages.is_empty() {
            return 0;
        }
        let mut runs = 1usize;
        for pair in pages.windows(2) {
            if pair[1].0 != pair[0].0 + 1 {
                runs += 1;
            }
        }
        runs
    }

    #[test]
    fn bitset_and_buddy_invariants_match_btreeset_under_random_ops() {
        let cap = 1029u32;
        let mut pool = PagePool::new(cap);
        let mut oracle: BTreeSet<PageId> = (0..cap).map(PageId).collect();
        pool.assert_invariants();
        assert_eq!(pool.iter().collect::<Vec<_>>(), oracle.iter().copied().collect::<Vec<_>>());

        let mut seed = 0x517cc1b727220a95u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for step in 0..4_000 {
            let op = next_u64() % 6;
            match op {
                0 => {
                    let p = PageId((next_u64() % cap as u64) as u32);
                    assert_eq!(pool.remove(&p), oracle.remove(&p));
                }
                1 => {
                    let p = PageId((next_u64() % cap as u64) as u32);
                    assert_eq!(pool.insert(p), oracle.insert(p));
                }
                2 => {
                    assert_eq!(pool.pop_first(), oracle.pop_first());
                }
                3 => {
                    assert_eq!(pool.pop_last(), oracle.pop_last());
                }
                4 => {
                    let want = ((next_u64() % 37) as usize).min(pool.len());
                    let near = if (next_u64() & 1) == 0 {
                        Some(PageId((next_u64() % cap as u64) as u32))
                    } else {
                        None
                    };
                    let got = pool.allocate_contiguous_near(want, near);
                    assert_eq!(got.len(), want);
                    for p in got {
                        assert!(oracle.remove(&p), "allocated non-free page {p:?}");
                    }
                }
                _ => {
                    let p = PageId((next_u64() % cap as u64) as u32);
                    assert_eq!(pool.contains(&p), oracle.contains(&p));
                }
            }
            assert_eq!(pool.len(), oracle.len());
            if step % 200 == 0 {
                pool.assert_invariants();
                let mut backing = vec![false; cap as usize];
                pool.fill_backing(&mut backing);
                for i in 0..cap {
                    assert_eq!(backing[i as usize], oracle.contains(&PageId(i)));
                }
            }
        }
        pool.assert_invariants();
        assert_eq!(pool.iter().collect::<Vec<_>>(), oracle.iter().copied().collect::<Vec<_>>());
    }

    #[test]
    fn buddy_preserves_large_blocks_and_cuts_run_fragmentation_under_churn() {
        // Place isolated 1-page holes at 1 and 5, leaving [8..16) intact.
        let mut pool = PagePool::new(64);
        for p in 0..8 {
            assert!(pool.remove(&PageId(p)));
        }
        assert!(pool.insert(PageId(1)));
        assert!(pool.insert(PageId(5)));
        pool.assert_invariants();

        // A 1-page allocation takes an isolated 1-page hole without splitting [8..64).
        let one = pool.allocate_contiguous_near(1, None);
        assert_eq!(one, vec![PageId(1)]);

        // A 4-page allocation takes one contiguous 4-page run instead of stitching page 5.
        let four = pool.allocate_contiguous_near(4, None);
        assert_eq!(four, vec![PageId(8), PageId(9), PageId(10), PageId(11)]);
        assert!(pool.contains(&PageId(5)));

        // Adjacent near-growth extends [8..12) directly to 12, 13.
        let grown = pool.allocate_contiguous_near(2, Some(PageId(11)));
        assert_eq!(grown, vec![PageId(12), PageId(13)]);
        pool.assert_invariants();

        // Multi-turn churn fragmentation comparison vs lowest-ID pop_first on 4,096 pages.
        let total = 4_096u32;
        let mut buddy = PagePool::new(total);
        let mut lowest = PagePool::new(total);
        let mut buddy_live: Vec<Vec<PageId>> = Vec::new();
        let mut lowest_live: Vec<Vec<PageId>> = Vec::new();
        let mut buddy_runs = 0usize;
        let mut lowest_runs = 0usize;

        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut rand = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..800 {
            let need = match rand() % 10 {
                0..=5 => 1 + (rand() % 4) as usize,
                6..=8 => 16 + (rand() % 24) as usize,
                _ => 128 + (rand() % 24) as usize,
            };
            while buddy.len() < need && !buddy_live.is_empty() {
                let idx = (rand() as usize) % buddy_live.len();
                buddy.extend(buddy_live.swap_remove(idx));
                lowest.extend(lowest_live.swap_remove(idx));
            }
            if buddy.len() >= need {
                let b_pages = buddy.allocate_contiguous_near(need, None);
                let l_pages: Vec<PageId> =
                    (0..need).map(|_| lowest.pop_first().unwrap()).collect();
                if need >= 16 {
                    buddy_runs += count_runs(&b_pages);
                    lowest_runs += count_runs(&l_pages);
                }
                buddy_live.push(b_pages);
                lowest_live.push(l_pages);
            }
        }
        buddy.assert_invariants();
        lowest.assert_invariants();
        assert!(
            buddy_runs * 3 <= lowest_runs * 2,
            "expected best-fit contiguous allocator to cut 99%-occupancy multi-page fragmentation by >=1.5x: buddy={buddy_runs}, lowest={lowest_runs}"
        );

        // Realistic KV-cache workload with 15% free headroom and multi-turn decode growth
        // (`after = Some(last_page)`): best-fit contiguous placement + adjacent growth must
        // cut run fragmentation by >= 3x compared to lowest-ID `pop_first`.
        let mut buddy_kv = PagePool::new(total);
        let mut lowest_kv = PagePool::new(total);
        let mut buddy_sessions: Vec<Vec<PageId>> = Vec::new();
        let mut lowest_sessions: Vec<Vec<PageId>> = Vec::new();
        let mut kv_buddy_runs = 0usize;
        let mut kv_lowest_runs = 0usize;
        let target_headroom = (total as usize * 15) / 100;

        for _ in 0..800 {
            let op = rand() % 10;
            if op < 5 && !buddy_sessions.is_empty() {
                // Multi-turn decode growth (1..=3 pages) extending an active session.
                let idx = (rand() as usize) % buddy_sessions.len();
                let grow = 1 + (rand() % 3) as usize;
                while buddy_kv.len() < target_headroom + grow && buddy_sessions.len() > 1 {
                    let ev = (rand() as usize) % buddy_sessions.len();
                    if ev == idx {
                        continue;
                    }
                    buddy_kv.extend(buddy_sessions.swap_remove(ev));
                    lowest_kv.extend(lowest_sessions.swap_remove(ev));
                    break;
                }
                if buddy_kv.len() >= grow {
                    let after = buddy_sessions[idx].last().copied();
                    let b_add = buddy_kv.allocate_contiguous_near(grow, after);
                    let l_add: Vec<PageId> =
                        (0..grow).map(|_| lowest_kv.pop_first().unwrap()).collect();
                    buddy_sessions[idx].extend(b_add);
                    lowest_sessions[idx].extend(l_add);
                }
            } else {
                // New prompt prefill (16..=151 pages).
                let need = if op < 8 {
                    16 + (rand() % 24) as usize
                } else {
                    128 + (rand() % 24) as usize
                };
                while buddy_kv.len() < target_headroom + need && !buddy_sessions.is_empty() {
                    let ev = (rand() as usize) % buddy_sessions.len();
                    buddy_kv.extend(buddy_sessions.swap_remove(ev));
                    lowest_kv.extend(lowest_sessions.swap_remove(ev));
                }
                if buddy_kv.len() >= need {
                    let b_pages = buddy_kv.allocate_contiguous_near(need, None);
                    let l_pages: Vec<PageId> =
                        (0..need).map(|_| lowest_kv.pop_first().unwrap()).collect();
                    kv_buddy_runs += count_runs(&b_pages);
                    kv_lowest_runs += count_runs(&l_pages);
                    buddy_sessions.push(b_pages);
                    lowest_sessions.push(l_pages);
                }
            }
        }
        buddy_kv.assert_invariants();
        lowest_kv.assert_invariants();
        assert!(
            kv_buddy_runs * 3 <= kv_lowest_runs,
            "expected KV headroom + decode-growth fragmentation to drop >=3x: buddy={kv_buddy_runs}, lowest={kv_lowest_runs}"
        );
    }

    #[test]
    fn run_bounds_and_largest_run_handle_word_boundaries_and_unaligned_runs() {
        let mut pool = PagePool::new(256);
        for p in 0..256u32 {
            assert!(pool.remove(&PageId(p)));
        }
        // Create three disjoint runs:
        // - [62..66): 4 pages straddling word 0 -> word 1 boundary
        // - [120..136): 16 pages straddling word 1 -> word 2 boundary (no aligned 16-page block)
        // - [200..208): 8 pages aligned
        for p in (62..66).chain(120..136).chain(200..208) {
            assert!(pool.insert(PageId(p)));
        }
        pool.assert_invariants();

        assert_eq!(pool.run_bounds_containing(63), (62, 66));
        assert_eq!(pool.run_bounds_containing(64), (62, 66));
        assert_eq!(pool.run_bounds_containing(127), (120, 136));
        assert_eq!(pool.run_bounds_containing(128), (120, 136));

        // Best-fit for 8 picks exact 8-page run [200..208), leaving [120..136) intact.
        let eight = pool.allocate_contiguous_near(8, None);
        assert_eq!(eight, (200..208).map(PageId).collect::<Vec<_>>());

        // Requesting 20 pages exceeds the largest run (16), so greedy fallback must consume
        // the unaligned 16-page run [120..136) in full first, then the 4-page run [62..66).
        let twenty = pool.allocate_contiguous_near(20, None);
        let expected: Vec<PageId> = (120..136).chain(62..66).map(PageId).collect();
        assert_eq!(twenty, expected);
        assert!(pool.is_empty());
        pool.assert_invariants();
    }

    #[test]
    fn default_take_and_extend_roundtrips_cleanly() {
        let mut pool = PagePool::new(130);
        assert!(pool.remove(&PageId(7)));
        let snapshot = pool.clone();
        let held = std::mem::take(&mut pool);
        assert!(pool.is_empty());
        pool.extend(held);
        pool.assert_invariants();
        assert_eq!(pool, snapshot);
    }

    #[test]
    fn singleton_summary_handles_word_boundaries_and_isolated_orders() {
        // 1-page pool starts with bit 0 as a singleton.
        let mut one = PagePool::new(1);
        one.assert_invariants();
        assert_eq!(one.allocate_contiguous_near(1, None), vec![PageId(0)]);
        assert!(one.is_empty());
        one.assert_invariants();

        // Cross-word boundary transitions around bits 63/64 and 127/128.
        let mut pool = PagePool::new(256);
        pool.assert_invariants();
        pool.clear();
        pool.assert_invariants();

        // Insert isolated page 63 (MSB of word 0); inserting 64 (LSB of word 1) coalesces
        // both out of singleton_summary; removing 63 turns 64 back into a singleton.
        assert!(pool.insert(PageId(63)));
        pool.assert_invariants();
        assert_eq!(pool.find_single_page(), Some(63));
        assert!(pool.insert(PageId(64)));
        pool.assert_invariants();
        assert_eq!(pool.singleton_summary[0], 0);
        assert!(pool.remove(&PageId(63)));
        pool.assert_invariants();
        assert_eq!(pool.find_single_page(), Some(64));

        // Insert large aligned blocks [0..60) and [128..256), plus a high singleton at 127
        // (adjacent to 128 -> NOT a singleton) and a true singleton at 125.
        for p in (0..60).chain(128..256) {
            assert!(pool.insert(PageId(p)));
        }
        assert!(pool.insert(PageId(127)));
        pool.assert_invariants();
        // 64 is still an isolated singleton; 127 is adjacent to 128 so not a singleton.
        assert_eq!(pool.allocate_contiguous_near(1, None), vec![PageId(64)]);
        pool.assert_invariants();
        assert!(pool.insert(PageId(125)));
        pool.assert_invariants();
        assert_eq!(pool.allocate_contiguous_near(1, None), vec![PageId(125)]);
        pool.assert_invariants();

        // With zero singletons remaining, find_single_page falls through to the smallest
        // isolated buddy order without scanning empty orders.
        let mut aligned = PagePool::new(512);
        aligned.assert_invariants();
        assert_eq!(aligned.isolated_counts, [0; MAX_ORDER]);
        assert_eq!(aligned.allocate_contiguous_near(1, None), vec![PageId(0)]);
        aligned.assert_invariants();
    }

    #[test]
    #[ignore = "CPU release microbenchmark comparing PagePool vs BTreeSet at 92k pages"]
    fn bench_page_pool_vs_btreeset_92k() {
        use std::hint::black_box;
        use std::time::Instant;

        const CAP: u32 = 92_000;
        let mut pool = PagePool::new(CAP);
        let mut btree: BTreeSet<PageId> = (0..CAP).map(PageId).collect();

        let bytes = pool.words.len() * 8
            + pool.summary.len() * 8
            + pool.singleton_summary.len() * 8
            + pool.full.iter().map(|v| v.len() * 8).sum::<usize>();
        println!("PagePool bitset footprint for {CAP} pages: {bytes} bytes");

        // 1. Single-page pop_first + insert throughput (200k round-trips).
        const OPS: usize = 200_000;
        let t0 = Instant::now();
        for _ in 0..OPS {
            let p = btree.pop_first().unwrap();
            black_box(btree.insert(p));
        }
        let btree_pop_ns = t0.elapsed().as_nanos() as f64 / OPS as f64;

        let t1 = Instant::now();
        for _ in 0..OPS {
            let p = pool.pop_first().unwrap();
            black_box(pool.insert(p));
        }
        let pool_pop_ns = t1.elapsed().as_nanos() as f64 / OPS as f64;

        // 2. Random remove + insert throughput (200k round-trips at 50% occupancy).
        let mut pool50 = PagePool::new(CAP);
        let mut btree50: BTreeSet<PageId> = (0..CAP).map(PageId).collect();
        for p in (0..CAP).step_by(2) {
            pool50.remove(&PageId(p));
            btree50.remove(&PageId(p));
        }
        let targets: Vec<PageId> = (0..OPS)
            .map(|i| PageId((((i * 2654435761) % (CAP as usize / 2)) * 2 + 1) as u32))
            .collect();

        let t2 = Instant::now();
        for &p in &targets {
            black_box(btree50.remove(&p));
            black_box(btree50.insert(p));
        }
        let btree_rm_ns = t2.elapsed().as_nanos() as f64 / OPS as f64;

        let t3 = Instant::now();
        for &p in &targets {
            black_box(pool50.remove(&p));
            black_box(pool50.insert(p));
        }
        let pool_rm_ns = t3.elapsed().as_nanos() as f64 / OPS as f64;

        // 3. fill_backing throughput (2,000 sweeps at 50% occupancy).
        let mut backing = vec![false; CAP as usize];
        let t4 = Instant::now();
        for _ in 0..2_000 {
            backing.fill(false);
            for &p in &btree50 {
                backing[p.0 as usize] = true;
            }
            black_box(&backing);
        }
        let btree_fill_us = t4.elapsed().as_nanos() as f64 / 2_000_000.0;

        let t5 = Instant::now();
        for _ in 0..2_000 {
            backing.fill(false);
            pool50.fill_backing(&mut backing);
            black_box(&backing);
        }
        let pool_fill_us = t5.elapsed().as_nanos() as f64 / 2_000_000.0;

        // 4. Multi-turn KV churn fragmentation at 92k pages (15% headroom + multi-turn growth).
        let mut buddy_kv = PagePool::new(CAP);
        let mut lowest_kv: BTreeSet<PageId> = (0..CAP).map(PageId).collect();
        let mut b_live: Vec<Vec<PageId>> = Vec::new();
        let mut l_live: Vec<Vec<PageId>> = Vec::new();
        let mut b_runs = 0usize;
        let mut l_runs = 0usize;
        let mut b_pages_alloc = 0usize;
        let mut b_time_ns = 0u128;
        let mut l_time_ns = 0u128;
        let headroom = (CAP as usize * 15) / 100;
        let mut seed = 0x243f_6a88_85a3_08d3u64;
        let mut rand = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..4_000 {
            let op = rand() % 10;
            if op < 5 && !b_live.is_empty() {
                let idx = (rand() as usize) % b_live.len();
                let grow = 1 + (rand() % 3) as usize;
                while buddy_kv.len() < headroom + grow && b_live.len() > 1 {
                    let ev = (rand() as usize) % b_live.len();
                    if ev == idx {
                        continue;
                    }
                    let bp = b_live.swap_remove(ev);
                    let lp = l_live.swap_remove(ev);
                    let tb = Instant::now();
                    buddy_kv.extend(bp);
                    b_time_ns += tb.elapsed().as_nanos();
                    let tl = Instant::now();
                    lowest_kv.extend(lp);
                    l_time_ns += tl.elapsed().as_nanos();
                    break;
                }
                if buddy_kv.len() >= grow {
                    let after = b_live[idx].last().copied();
                    let tb = Instant::now();
                    let ba = buddy_kv.allocate_contiguous_near(grow, after);
                    b_time_ns += tb.elapsed().as_nanos();
                    let tl = Instant::now();
                    let la: Vec<PageId> = (0..grow)
                        .map(|_| lowest_kv.pop_first().unwrap())
                        .collect();
                    l_time_ns += tl.elapsed().as_nanos();
                    b_live[idx].extend(ba);
                    l_live[idx].extend(la);
                }
            } else {
                let need = if op < 8 {
                    16 + (rand() % 48) as usize
                } else {
                    128 + (rand() % 64) as usize
                };
                while buddy_kv.len() < headroom + need && !b_live.is_empty() {
                    let ev = (rand() as usize) % b_live.len();
                    let bp = b_live.swap_remove(ev);
                    let lp = l_live.swap_remove(ev);
                    let tb = Instant::now();
                    buddy_kv.extend(bp);
                    b_time_ns += tb.elapsed().as_nanos();
                    let tl = Instant::now();
                    lowest_kv.extend(lp);
                    l_time_ns += tl.elapsed().as_nanos();
                }
                if buddy_kv.len() >= need {
                    let tb = Instant::now();
                    let bp = buddy_kv.allocate_contiguous_near(need, None);
                    b_time_ns += tb.elapsed().as_nanos();
                    let tl = Instant::now();
                    let lp: Vec<PageId> = (0..need)
                        .map(|_| lowest_kv.pop_first().unwrap())
                        .collect();
                    l_time_ns += tl.elapsed().as_nanos();
                    b_runs += count_runs(&bp);
                    l_runs += count_runs(&lp);
                    b_pages_alloc += need;
                    b_live.push(bp);
                    l_live.push(lp);
                }
            }
        }
        let b_session_runs: usize = b_live.iter().map(|v| count_runs(v)).sum();
        let l_session_runs: usize = l_live.iter().map(|v| count_runs(v)).sum();
        // 5. Single-page `allocate_contiguous_near(1, None)` latency at 92k pages:
        //    (a) late isolated 1-page hole at page 91,997 above 80k free pages,
        //    (b) zero singletons on aligned 256-page blocks (`[0..91,904)`).
        //    Compares pre-summary full-word scan against `singleton_summary` + `isolated_counts`.
        let linear_find_single = |p: &PagePool| -> Option<u32> {
            for (sw, &sword) in p.summary.iter().enumerate() {
                let mut smask = sword;
                while smask != 0 {
                    let sbit = smask.trailing_zeros() as usize;
                    smask &= smask - 1;
                    let w = (sw << 6) + sbit;
                    let singletons = p.word_singletons(w);
                    if singletons != 0 {
                        return Some(((w << 6) + singletons.trailing_zeros() as usize) as u32);
                    }
                }
            }
            for order in 0..=MAX_ORDER {
                if let Some(block_idx) = p.find_isolated_block(order) {
                    let (start, _) = p.run_bounds_containing(block_idx << order);
                    return Some(start as u32);
                }
            }
            None
        };

        let mut late_sing = PagePool::new(CAP);
        for p in 80_000..CAP {
            late_sing.remove(&PageId(p));
        }
        late_sing.insert(PageId(91_997));
        const SING_OPS: usize = 50_000;
        let t6a = Instant::now();
        for _ in 0..SING_OPS {
            let found = linear_find_single(&late_sing);
            debug_assert_eq!(found, Some(91_997));
            black_box(found);
        }
        let late_sing_linear_ns = t6a.elapsed().as_nanos() as f64 / SING_OPS as f64;

        let t6b = Instant::now();
        for _ in 0..SING_OPS {
            let found = late_sing.find_single_page();
            debug_assert_eq!(found, Some(91_997));
            black_box(found);
        }
        let late_sing_find_ns = t6b.elapsed().as_nanos() as f64 / SING_OPS as f64;

        let t6c = Instant::now();
        for _ in 0..SING_OPS {
            let p = late_sing.allocate_contiguous_near(1, None);
            debug_assert_eq!(p[0], PageId(91_997));
            black_box(late_sing.insert(p[0]));
        }
        let late_sing_alloc_ns = t6c.elapsed().as_nanos() as f64 / SING_OPS as f64;

        let mut no_sing = PagePool::new(91_904);
        let t7a = Instant::now();
        for _ in 0..SING_OPS {
            let found = linear_find_single(&no_sing);
            debug_assert_eq!(found, Some(0));
            black_box(found);
        }
        let no_sing_linear_ns = t7a.elapsed().as_nanos() as f64 / SING_OPS as f64;

        let t7b = Instant::now();
        for _ in 0..SING_OPS {
            let found = no_sing.find_single_page();
            debug_assert_eq!(found, Some(0));
            black_box(found);
        }
        let no_sing_find_ns = t7b.elapsed().as_nanos() as f64 / SING_OPS as f64;

        let t7c = Instant::now();
        for _ in 0..SING_OPS {
            let p = no_sing.allocate_contiguous_near(1, None);
            debug_assert_eq!(p[0], PageId(0));
            black_box(no_sing.insert(p[0]));
        }
        let no_sing_alloc_ns = t7c.elapsed().as_nanos() as f64 / SING_OPS as f64;

        println!(
            "pop_first+insert: BTreeSet={btree_pop_ns:.1} ns vs PagePool={pool_pop_ns:.1} ns ({:.2}x)",
            btree_pop_ns / pool_pop_ns.max(0.1)
        );
        println!(
            "remove+insert(50%): BTreeSet={btree_rm_ns:.1} ns vs PagePool={pool_rm_ns:.1} ns ({:.2}x)",
            btree_rm_ns / pool_rm_ns.max(0.1)
        );
        println!(
            "fill_backing(50%): BTreeSet={btree_fill_us:.1} us vs PagePool={pool_fill_us:.1} us ({:.2}x)",
            btree_fill_us / pool_fill_us.max(0.1)
        );
        println!(
            "single-page(92k, late_singleton@91997): word_scan={late_sing_linear_ns:.1} ns vs find_single_page={late_sing_find_ns:.1} ns ({:.1}x), allocate(1,None)+insert={late_sing_alloc_ns:.1} ns",
            late_sing_linear_ns / late_sing_find_ns.max(0.1)
        );
        println!(
            "single-page(92k, no_singleton_aligned): word_scan={no_sing_linear_ns:.1} ns vs find_single_page={no_sing_find_ns:.1} ns ({:.1}x), allocate(1,None)+insert={no_sing_alloc_ns:.1} ns",
            no_sing_linear_ns / no_sing_find_ns.max(0.1)
        );
        println!(
            "92k KV churn (15% headroom, 4k ops, {b_pages_alloc} prompt pages): prompt_runs BTreeSet={l_runs} vs PagePool={b_runs} ({:.2}x fewer), live_session_runs BTreeSet={l_session_runs} vs PagePool={b_session_runs} ({:.2}x fewer), wall BTreeSet={:.2}ms vs PagePool={:.2}ms",
            l_runs as f64 / b_runs.max(1) as f64,
            l_session_runs as f64 / b_session_runs.max(1) as f64,
            l_time_ns as f64 / 1e6,
            b_time_ns as f64 / 1e6,
        );
    }
}
