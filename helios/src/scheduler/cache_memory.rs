/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Mutually exclusive ownership of snapshot aliases and KV page ids.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use super::*;

/// Fast zero-`unsafe` SplitMix64 integer hasher for short-lived `u32` / `SnapshotId`
/// maps and sets inside `AliasOverlay`.
///
/// Contract: intended only for internal single-`u32` / `SnapshotId` keys (never
/// untrusted client-supplied keys and never multi-field composite keys). Debug
/// builds assert at most one hash write per `Hasher` instance; all `write*`
/// methods also fold into `self.state` so even a hypothetical composite key in
/// release mode preserves prior fields instead of discarding them.
#[derive(Default)]
struct FastU32Hasher {
    state: u64,
    #[cfg(debug_assertions)]
    written: bool,
}

impl FastU32Hasher {
    #[inline]
    fn mix_word(&mut self, word: u64) {
        let mut z = (self.state ^ word).wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.state = z ^ (z >> 31);
    }
}

impl Hasher for FastU32Hasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        #[cfg(debug_assertions)]
        {
            debug_assert!(
                !self.written,
                "FastU32Hasher expects a single integer key write"
            );
            self.written = true;
        }
        let mut h = self.state;
        for &b in bytes {
            h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        self.state = h;
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        #[cfg(debug_assertions)]
        {
            debug_assert!(
                !self.written,
                "FastU32Hasher expects a single u32 key write"
            );
            self.written = true;
        }
        self.mix_word(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        #[cfg(debug_assertions)]
        {
            debug_assert!(
                !self.written,
                "FastU32Hasher expects a single integer key write"
            );
            self.written = true;
        }
        self.mix_word(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        #[cfg(debug_assertions)]
        {
            debug_assert!(
                !self.written,
                "FastU32Hasher expects a single integer key write"
            );
            self.written = true;
        }
        self.mix_word(i as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.state
    }
}

type FastU32BuildHasher = BuildHasherDefault<FastU32Hasher>;
/// Internal single-integer-keyed (`u32` / `SnapshotId`) map using [`FastU32Hasher`].
/// Do not key by untrusted input or multi-field composite keys.
type FastU32Map<K, V> = std::collections::HashMap<K, V, FastU32BuildHasher>;
/// Internal single-integer-keyed (`u32` / `SnapshotId`) set using [`FastU32Hasher`].
/// Do not key by untrusted input or multi-field composite keys.
type FastU32Set<K> = std::collections::HashSet<K, FastU32BuildHasher>;

/// Maximum pages scanned directly on the aliased `snapshots == 1` fast path in
/// `free_fits_immediately_status` before handing off to `ProjectionScratch`:
/// tied to one `PagePool` level-2 summary word (`64 * 64 = 4,096` pages = `512 B`
/// of availability bitset + `16 KiB` of `page_snapshot_refs`, L1d-resident).
const IMMEDIATE_DIRECT_SCAN_BUDGET_PAGES: usize = super::page_pool::SUMMARY_WORD_PAGES;

/// Outcome of probing immediately free pages and free snapshots without
/// touching `ProjectionScratch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ImmediateFit {
    /// Current free pages and free snapshots already satisfy `(pages, snapshots)`.
    Fits,
    /// Either free page/snapshot counts are below the demand, or every
    /// immediately free snapshot was checked within the direct scan budget and
    /// none fit. When no retirements or reclaimable checkpoints exist, the full
    /// projection is guaranteed to return `false` without allocating scratch or
    /// rescanning any page.
    ExhaustedNoFit,
    /// The direct scan budget was reached (or `snapshots >= 2` on an aliased
    /// pool). The first `checked_free` entries of `self.free_snapshots` (in
    /// deterministic `BTreeSet` order) were already proven rejected against
    /// `self.free_pages` and `self.page_snapshot_refs` and can be skipped on a
    /// zero-extra-supply fallback so their pages are never visited twice.
    BudgetExceeded { checked_free: usize },
}

#[cfg(test)]
thread_local! {
    pub(super) static STORAGE_SIMULATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static SNAPSHOT_POOL_CLONES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Reusable scratch buffers for read-only backing, cache-reclaimability, and
/// snapshot-fit projections. All buffers — including `surviving_children` and
/// `reclaimable` — grow on demand and retain their high-water capacity across
/// calls to avoid per-call heap churn on fixed-size serving pools. If pool or
/// cache limits ever become dynamically reconfigurable downward, shrink or
/// reset these buffers when limits decrease.
#[derive(Default)]
pub(super) struct ProjectionScratch {
    available: Vec<bool>,
    retiring_diff: Vec<i32>,
    retiring_snapshots: Vec<SnapshotId>,
    free_prefix: Vec<u32>,
    blocked_prefix: Vec<u32>,
    pub(super) surviving_children: HashMap<CheckpointId, u32>,
    pub(super) reclaimable: Reclaimable,
}

// Counts snapshots == 1 prefix-sum fallbacks and skipped free-snapshot rescans;
// read only by projection tests.
#[cfg(test)]
thread_local! {
    static PROJECTION_PREFIX_FALLBACKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static IMMEDIATE_SKIPPED_FREE_SNAPSHOTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn fill_projection_prefixes(
    available: &[bool],
    page_snapshot_refs: &[u32],
    free_prefix: &mut Vec<u32>,
    blocked_prefix: &mut Vec<u32>,
) {
    debug_assert_eq!(
        available.len(),
        page_snapshot_refs.len(),
        "projection available and page_snapshot_refs lengths must match"
    );
    let num_pages = available.len();
    free_prefix.clear();
    free_prefix.reserve_exact(num_pages + 1);
    blocked_prefix.clear();
    blocked_prefix.reserve_exact(num_pages + 1);
    free_prefix.push(0);
    blocked_prefix.push(0);
    let mut free_acc = 0u32;
    let mut blocked_acc = 0u32;
    for (&is_free, &total_refs) in available.iter().zip(page_snapshot_refs) {
        free_acc += u32::from(is_free);
        blocked_acc += u32::from(!is_free && total_refs == 0);
        free_prefix.push(free_acc);
        blocked_prefix.push(blocked_acc);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SnapshotQuote {
    pub(super) snapshots: Vec<SnapshotId>,
    pub(super) victims: Vec<CheckpointId>,
    planned_rows: usize,
    witness: Vec<SnapshotId>,
    keep_pages: usize,
    rank: crate::cache::RetentionRank,
    protected_token_budget: Option<u64>,
}

enum ReadonlyQuote {
    Resolved(Option<SnapshotQuote>),
    NeedsSimulation,
}

fn select_dedicated_snapshots(
    free_snapshots: &BTreeSet<SnapshotId>,
    extra: Option<SnapshotId>,
    allowed: Option<&BTreeSet<SnapshotId>>,
    rows: usize,
) -> Option<Vec<SnapshotId>> {
    if rows == 0 {
        return Some(Vec::new());
    }
    let extra = extra.filter(|id| {
        !free_snapshots.contains(id) && allowed.is_none_or(|allowed| allowed.contains(id))
    });
    let mut selected = Vec::with_capacity(rows);
    let mut pending_extra = extra;
    if let Some(allowed) = allowed {
        for &id in free_snapshots.intersection(allowed) {
            if let Some(ex) = pending_extra
                && ex < id
            {
                selected.push(ex);
                pending_extra = None;
                if selected.len() == rows {
                    return Some(selected);
                }
            }
            selected.push(id);
            if selected.len() == rows {
                return Some(selected);
            }
        }
    } else {
        for &id in free_snapshots {
            if let Some(ex) = pending_extra
                && ex < id
            {
                selected.push(ex);
                pending_extra = None;
                if selected.len() == rows {
                    return Some(selected);
                }
            }
            selected.push(id);
            if selected.len() == rows {
                return Some(selected);
            }
        }
    }
    if let Some(ex) = pending_extra
        && selected.len() < rows
    {
        selected.push(ex);
    }
    (selected.len() == rows).then_some(selected)
}

#[allow(clippy::too_many_arguments)]
fn try_quote_readonly(
    scheduler: &RequestScheduler,
    cache: &PrefixCheckpointCache,
    backing: Option<&[bool]>,
    index: Option<&ReadonlySnapshotIndex>,
    catalog: Option<&crate::cache::EvictableCatalog>,
    available_pages: usize,
    free_snapshots: &BTreeSet<SnapshotId>,
    refs: Option<&[u32]>,
    rows: usize,
    keep_pages: usize,
    rank: crate::cache::RetentionRank,
    protected_token_budget: Option<u64>,
    allowed: Option<&BTreeSet<SnapshotId>>,
) -> ReadonlyQuote {
    let keep_pages = keep_pages.max(scheduler.decode_growth_pages());
    if scheduler.snapshot_pages.is_empty() {
        if available_pages >= keep_pages
            && let Some(snapshots) = select_dedicated_snapshots(free_snapshots, None, allowed, rows)
        {
            return ReadonlyQuote::Resolved(Some(SnapshotQuote {
                witness: snapshots.clone(),
                snapshots,
                victims: Vec::new(),
                planned_rows: rows,
                keep_pages,
                rank,
                protected_token_budget,
            }));
        }
        if cache.pending_retirement().is_empty() && cache.completed() == scheduler.completed {
            let mut avail = available_pages;
            let mut eviction = crate::cache::EvictionOverlay::new(cache);
            let quote = simulate_dedicated_quote_overlay(
                &mut avail,
                free_snapshots,
                &mut eviction,
                catalog,
                rows,
                keep_pages,
                rank,
                protected_token_budget,
                allowed,
            );
            return ReadonlyQuote::Resolved(quote);
        }
        if cache
            .evictable_snapshots(Some(rank), true, protected_token_budget)
            .next()
            .is_none()
        {
            return ReadonlyQuote::Resolved(None);
        }
        return ReadonlyQuote::NeedsSimulation;
    }

    // Aliased snapshot pool: reuse a cached prefix index when supplied, avoiding
    // repeated O(pages) `free_backing()` + prefix-sum rebuilds across planning passes.
    let owned_backing;
    let backing_slice: &[bool] = match (backing, index) {
        (Some(slice), _) => slice,
        (None, Some(idx)) => idx.backing.as_slice(),
        (None, None) => {
            owned_backing = scheduler.free_backing();
            &owned_backing
        }
    };
    let refs_slice = refs.unwrap_or(&scheduler.page_snapshot_refs);
    if available_pages >= keep_pages {
        let immediate = if let Some(idx) = index {
            idx.select(
                &scheduler.snapshot_pages,
                &scheduler.snapshot_alias_index,
                free_snapshots,
                allowed,
                available_pages,
                keep_pages,
                rows,
            )
        } else {
            let candidates =
                allowed.map(|allowed| free_snapshots.intersection(allowed).copied().collect());
            let active_candidates = candidates.as_ref().unwrap_or(free_snapshots);
            if active_candidates.len() >= rows {
                select_snapshots_with_available(
                    backing_slice,
                    available_pages,
                    refs_slice,
                    &scheduler.snapshot_pages,
                    active_candidates,
                    keep_pages,
                    rows,
                )
            } else {
                None
            }
        };
        if let Some(snapshots) = immediate {
            return ReadonlyQuote::Resolved(Some(SnapshotQuote {
                witness: snapshots.clone(),
                snapshots,
                victims: Vec::new(),
                planned_rows: rows,
                keep_pages,
                rank,
                protected_token_budget,
            }));
        }
    }
    if cache.pending_retirement().is_empty() && cache.completed() == scheduler.completed {
        // Zero-clone CSR multi-victim fast path: handles 1, 2, or N victims without cloning
        // `PrefixCheckpointCache`, copying `backing`/`refs`, or rescanning `O(pages)`.
        if let Some(idx) = index
            && scheduler.snapshot_alias_index.has_page_csr()
            && idx.refs.is_some()
            && idx.snap_blocked.is_some()
            && idx.snap_free.is_some()
        {
            let mut alias_overlay = AliasOverlay::new(
                idx.clone(),
                &scheduler.snapshot_alias_index,
                &scheduler.snapshot_pages,
                free_snapshots,
                available_pages,
            );
            let mut eviction_overlay = crate::cache::EvictionOverlay::new(cache);
            let quote = simulate_quote_overlay(
                &mut alias_overlay,
                &mut eviction_overlay,
                catalog,
                rows,
                keep_pages,
                rank,
                protected_token_budget,
                allowed,
                true,
            );
            return ReadonlyQuote::Resolved(quote);
        }
        let first_victim = {
            let page_pressure = available_pages < keep_pages;
            if page_pressure {
                let evictable_count = cache
                    .evictable_snapshots(Some(rank), true, protected_token_budget)
                    .count();
                if evictable_count == 0 {
                    return ReadonlyQuote::Resolved(None);
                }
                let total_owned = (scheduler.limits.snapshots as usize)
                    .saturating_sub(free_snapshots.len());
                let mut scratch = scheduler.freeable_prefix_scratch.borrow_mut();
                let has_prefix = fill_freeable_page_prefix(
                    &mut scratch,
                    &scheduler.snapshot_pages,
                    refs_slice,
                    total_owned,
                    evictable_count,
                    cache.evictable_snapshots(Some(rank), true, protected_token_budget),
                    0,
                    std::iter::empty(),
                );
                let freeable_prefix = has_prefix.then_some(scratch.as_slice());
                cache.eviction_candidate_with_priority(
                    Some(rank),
                    true,
                    protected_token_budget,
                    |node, role_preserving| {
                        page_pressure_victim_priority(
                            &scheduler.snapshot_pages,
                            freeable_prefix,
                            node,
                            role_preserving,
                        )
                    },
                )
            } else {
                cache.eviction_candidate_within_budget(Some(rank), true, protected_token_budget)
            }
        };
        let Some((id, _spent)) = first_victim else {
            return ReadonlyQuote::Resolved(None);
        };
        let Ok(node) = cache.checkpoint(id) else {
            return ReadonlyQuote::NeedsSimulation;
        };
        let freed_snapshot = node.snapshot();
        let freed_pages: &[PageId] = if node.child_count() == 0 {
            node.tail_pages()
        } else {
            &[]
        };
        let mut next_backing = backing_slice.to_vec();
        let mut next_refs = refs_slice.to_vec();
        let mut next_available = available_pages;
        for &page in freed_pages {
            if let Some(slot) = next_backing.get_mut(page.0 as usize)
                && !*slot
            {
                *slot = true;
                next_available += 1;
            }
        }
        if let Some(range) = scheduler.snapshot_pages.get(freed_snapshot.0 as usize) {
            for page in range.clone() {
                next_refs[page as usize] -= 1;
                if next_refs[page as usize] == 0
                    && let Some(slot) = next_backing.get_mut(page as usize)
                    && !*slot
                {
                    *slot = true;
                    next_available += 1;
                }
            }
        }
        if next_available >= keep_pages {
            let mut next_candidates = match allowed {
                Some(allowed) => free_snapshots
                    .intersection(allowed)
                    .copied()
                    .collect::<BTreeSet<_>>(),
                None => free_snapshots.clone(),
            };
            if allowed.is_none_or(|allowed| allowed.contains(&freed_snapshot)) {
                next_candidates.insert(freed_snapshot);
            }
            if next_candidates.len() >= rows
                && let Some(snapshots) = select_snapshots_with_available(
                    &next_backing,
                    next_available,
                    &next_refs,
                    &scheduler.snapshot_pages,
                    &next_candidates,
                    keep_pages,
                    rows,
                )
            {
                return ReadonlyQuote::Resolved(Some(SnapshotQuote {
                    witness: snapshots.clone(),
                    snapshots,
                    victims: vec![id],
                    planned_rows: rows,
                    keep_pages,
                    rank,
                    protected_token_budget,
                }));
            }
        }
        return ReadonlyQuote::NeedsSimulation;
    }
    if cache
        .evictable_snapshots(Some(rank), true, protected_token_budget)
        .next()
        .is_none()
    {
        return ReadonlyQuote::Resolved(None);
    }
    ReadonlyQuote::NeedsSimulation
}

#[derive(Clone)]
struct FastAliasQuotePool<'a> {
    overlay: AliasOverlay<'a>,
    eviction: crate::cache::EvictionOverlay<'a>,
    catalog: std::cell::RefCell<Option<std::sync::Arc<crate::cache::EvictableCatalog>>>,
}

/// Read-only snapshot-pool simulation that advances across lanes of one step so
/// multi-lane prefill plans quote disjoint snapshots and account for cumulative
/// evictions and aliased backing pages without mutating scheduler state.
#[derive(Clone)]
pub(super) struct SnapshotQuotePool<'a> {
    scheduler: &'a RequestScheduler,
    fast_alias: Option<FastAliasQuotePool<'a>>,
    cache: Option<PrefixCheckpointCache>,
    backing: Option<Vec<bool>>,
    index: Option<ReadonlySnapshotIndex>,
    available_pages: usize,
    free_snapshots: BTreeSet<SnapshotId>,
    refs: Option<Vec<u32>>,
}

impl<'a> SnapshotQuotePool<'a> {
    fn cache(&self) -> &PrefixCheckpointCache {
        self.cache.as_ref().unwrap_or(&self.scheduler.cache)
    }

    fn cache_mut(&mut self) -> &mut PrefixCheckpointCache {
        let scheduler = self.scheduler;
        self.cache.get_or_insert_with(|| scheduler.cache.clone())
    }

    pub(super) fn free_snapshot_count(&self) -> usize {
        if let Some(fast) = self.fast_alias.as_ref() {
            fast.overlay.free_snapshot_count()
        } else {
            self.free_snapshots.len()
        }
    }

    pub(super) fn quote_snapshots(
        &self,
        rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
    ) -> Option<SnapshotQuote> {
        self.quote_snapshots_preserving_with_budget(rows, rows, keep_pages, rank, None)
    }

    pub(super) fn quote_snapshots_preserving_with_budget(
        &self,
        rows: usize,
        planned_rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
        protected_token_budget: Option<u64>,
    ) -> Option<SnapshotQuote> {
        if rows > planned_rows {
            return None;
        }
        if rows == planned_rows {
            return self.quote_or_simulate(rows, keep_pages, rank, protected_token_budget, None);
        }
        let future = self.quote_or_simulate(
            planned_rows,
            keep_pages,
            rank,
            protected_token_budget,
            None,
        )?;
        let candidates = future.snapshots.iter().copied().collect();
        let mut current = self.quote_or_simulate(
            rows,
            keep_pages,
            rank,
            protected_token_budget,
            Some(&candidates),
        )?;
        current.planned_rows = planned_rows;
        current.witness = future.snapshots;
        Some(current)
    }

    /// Zero-eviction variant of [`Self::quote_snapshots_preserving_with_budget`]: selects
    /// snapshots strictly from currently free storage (`victims.is_empty()`), returning `None`
    /// if any eviction would be required.
    pub(super) fn quote_free_snapshots_preserving(
        &self,
        rows: usize,
        planned_rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
        protected_token_budget: Option<u64>,
    ) -> Option<SnapshotQuote> {
        if rows > planned_rows {
            return None;
        }
        if rows == planned_rows {
            return self.try_select_free(rows, keep_pages, rank, protected_token_budget, None);
        }
        let future =
            self.try_select_free(planned_rows, keep_pages, rank, protected_token_budget, None)?;
        let candidates = future.snapshots.iter().copied().collect();
        let mut current = self.try_select_free(
            rows,
            keep_pages,
            rank,
            protected_token_budget,
            Some(&candidates),
        )?;
        current.planned_rows = planned_rows;
        current.witness = future.snapshots;
        Some(current)
    }

    fn try_select_free(
        &self,
        rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
        protected_token_budget: Option<u64>,
        allowed: Option<&BTreeSet<SnapshotId>>,
    ) -> Option<SnapshotQuote> {
        if let Some(fast) = self.fast_alias.as_ref() {
            let keep_pages = keep_pages.max(self.scheduler.decode_growth_pages());
            let snapshots = fast.overlay.select_snapshots(allowed, keep_pages, rows)?;
            return Some(SnapshotQuote {
                witness: snapshots.clone(),
                snapshots,
                victims: Vec::new(),
                planned_rows: rows,
                keep_pages,
                rank,
                protected_token_budget,
            });
        }
        self.try_select_immediate(rows, keep_pages, rank, protected_token_budget, allowed)
    }

    /// Read-only zero-eviction fast path: select snapshots directly from the current pool
    /// state without cloning the pool when enough free snapshots and backing pages exist.
    fn try_select_immediate(
        &self,
        rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
        protected_token_budget: Option<u64>,
        allowed: Option<&BTreeSet<SnapshotId>>,
    ) -> Option<SnapshotQuote> {
        let keep_pages = keep_pages.max(self.scheduler.decode_growth_pages());
        if self.available_pages < keep_pages {
            return None;
        }
        let snapshots = if self.scheduler.snapshot_pages.is_empty() {
            select_dedicated_snapshots(&self.free_snapshots, None, allowed, rows)?
        } else {
            let candidates =
                allowed.map(|allowed| self.free_snapshots.intersection(allowed).copied().collect());
            let active_candidates = candidates.as_ref().unwrap_or(&self.free_snapshots);
            if active_candidates.len() < rows {
                return None;
            }
            select_snapshots_with_available(
                self.backing.as_deref().unwrap(),
                self.available_pages,
                self.refs.as_deref().unwrap(),
                &self.scheduler.snapshot_pages,
                active_candidates,
                keep_pages,
                rows,
            )?
        };
        Some(SnapshotQuote {
            witness: snapshots.clone(),
            snapshots,
            victims: Vec::new(),
            planned_rows: rows,
            keep_pages,
            rank,
            protected_token_budget,
        })
    }

    fn quote_or_simulate(
        &self,
        rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
        protected_token_budget: Option<u64>,
        allowed: Option<&BTreeSet<SnapshotId>>,
    ) -> Option<SnapshotQuote> {
        if let Some(fast) = self.fast_alias.as_ref() {
            let keep_pages = keep_pages.max(self.scheduler.decode_growth_pages());
            if let Some(snapshots) = fast.overlay.select_snapshots(allowed, keep_pages, rows) {
                return Some(SnapshotQuote {
                    witness: snapshots.clone(),
                    snapshots,
                    victims: Vec::new(),
                    planned_rows: rows,
                    keep_pages,
                    rank,
                    protected_token_budget,
                });
            }
            let catalog = {
                let mut slot = fast.catalog.borrow_mut();
                if slot.is_none() {
                    *slot = Some(self.scheduler.scoped_evictable_catalog().unwrap_or_else(|| {
                        std::sync::Arc::new(crate::cache::EvictableCatalog::build(
                            &self.scheduler.cache,
                        ))
                    }));
                }
                slot.clone()
            };
            let mut alias_overlay = fast.overlay.clone();
            let mut eviction_overlay = fast.eviction.clone();
            return simulate_quote_overlay(
                &mut alias_overlay,
                &mut eviction_overlay,
                catalog.as_deref(),
                rows,
                keep_pages,
                rank,
                protected_token_budget,
                allowed,
                true,
            );
        }
        let catalog = self.cache.is_none().then(|| self.scheduler.scoped_evictable_catalog()).flatten();
        match try_quote_readonly(
            self.scheduler,
            self.cache(),
            self.backing.as_deref(),
            self.index.as_ref(),
            catalog.as_deref(),
            self.available_pages,
            &self.free_snapshots,
            self.refs.as_deref(),
            rows,
            keep_pages,
            rank,
            protected_token_budget,
            allowed,
        ) {
            ReadonlyQuote::Resolved(quote) => return quote,
            ReadonlyQuote::NeedsSimulation => {}
        }
        #[cfg(test)]
        SNAPSHOT_POOL_CLONES.set(SNAPSHOT_POOL_CLONES.get() + 1);
        self.clone().simulate_quote_after_check(
            rows,
            keep_pages,
            rank,
            protected_token_budget,
            allowed,
            true,
        )
    }

    pub(super) fn apply_quote(&mut self, quote: &SnapshotQuote) {
        if let Some(fast) = self.fast_alias.as_mut() {
            for &id in &quote.victims {
                if let Some(evicted) = fast.eviction.evict_immediate(id) {
                    for slice in evicted.freed_page_slices {
                        for &page in slice {
                            fast.overlay.release_page(page);
                        }
                    }
                    fast.overlay.release_snapshot(evicted.snapshot);
                }
            }
            for &id in &quote.snapshots {
                fast.overlay.reserve_snapshot(id);
            }
            return;
        }
        let needs_cache_advance = !quote.victims.is_empty()
            || !self.cache().pending_retirement().is_empty()
            || self.cache().completed() < self.scheduler.completed;
        if needs_cache_advance {
            let completed = self.scheduler.completed;
            let reusable = {
                let cache = self.cache_mut();
                for &id in &quote.victims {
                    let _ = cache.evict_checkpoint(id);
                }
                cache
                    .advance_completed(completed)
                    .ok()
                    .map(|update| update.reusable)
            };
            match reusable {
                Some(reusable) => {
                    if !quote.victims.is_empty()
                        || !reusable.pages.is_empty()
                        || !reusable.snapshots.is_empty()
                    {
                        self.index = None;
                    }
                    self.release_reusable(reusable);
                }
                None => self.index = None,
            }
        }
        for &id in &quote.snapshots {
            assert!(self.free_snapshots.remove(&id));
            if let (Some(backing), Some(refs)) = (self.backing.as_mut(), self.refs.as_mut())
                && let Some(range) = self.scheduler.snapshot_pages.get(id.0 as usize)
            {
                for page in range.clone() {
                    if let Some(slot) = backing.get_mut(page as usize)
                        && *slot
                    {
                        *slot = false;
                        self.available_pages -= 1;
                    }
                    refs[page as usize] += 1;
                }
            }
        }
        if let Some(index) = self.index.as_mut() {
            if index.ranges_disjoint {
                index.record_disjoint_reserved(
                    &self.scheduler.snapshot_alias_index,
                    &self.scheduler.snapshot_pages,
                    &self.free_snapshots,
                    &quote.snapshots,
                );
            } else {
                self.index = None;
            }
        }
    }

    fn release_reusable(&mut self, reusable: crate::cache::ReclaimedResources) {
        // Eviction only ever returns pages, so the array and free count stay exact
        // and no per-round rescan of `backing` is needed.
        if let Some(backing) = self.backing.as_mut() {
            for page in reusable.pages {
                if let Some(slot) = backing.get_mut(page.0 as usize)
                    && !*slot
                {
                    *slot = true;
                    self.available_pages += 1;
                }
            }
        } else {
            self.available_pages += reusable.pages.len();
        }
        for snapshot in reusable.snapshots {
            self.free_snapshots.insert(snapshot);
            if let (Some(backing), Some(refs)) = (self.backing.as_mut(), self.refs.as_mut())
                && let Some(range) = self.scheduler.snapshot_pages.get(snapshot.0 as usize)
            {
                for page in range.clone() {
                    refs[page as usize] -= 1;
                    if refs[page as usize] == 0
                        && let Some(slot) = backing.get_mut(page as usize)
                        && !*slot
                    {
                        *slot = true;
                        self.available_pages += 1;
                    }
                }
            }
        }
    }

    fn simulate_quote_after_check(
        mut self,
        rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
        protected_token_budget: Option<u64>,
        allowed: Option<&BTreeSet<SnapshotId>>,
        already_checked_immediate: bool,
    ) -> Option<SnapshotQuote> {
        if self.fast_alias.is_some() && !self.scheduler.snapshot_pages.is_empty() && self.backing.is_none() {
            self.fast_alias = None;
            self.backing = Some(self.scheduler.free_backing());
            self.refs = Some(self.scheduler.page_snapshot_refs.clone());
            self.free_snapshots = self.scheduler.free_snapshots.clone();
            self.available_pages = self.scheduler.free_pages.len();
        }
        #[cfg(test)]
        STORAGE_SIMULATIONS.set(STORAGE_SIMULATIONS.get() + 1);
        let scheduler = self.scheduler;
        let keep_pages = keep_pages.max(scheduler.decode_growth_pages());
        let mut victims = Vec::new();
        let mut remaining_budget = protected_token_budget;
        let mut scratch = scheduler.freeable_prefix_scratch.borrow_mut();
        let mut prefix_state: Option<bool> = None;
        let mut check_now = !already_checked_immediate;
        loop {
            if check_now
                && let Some(mut quote) = self.try_select_immediate(
                    rows,
                    keep_pages,
                    rank,
                    protected_token_budget,
                    allowed,
                )
            {
                quote.victims = victims;
                return Some(quote);
            }
            check_now = true;
            let page_pressure = self.available_pages < keep_pages;
            let (id, spent) = if page_pressure {
                if scheduler.snapshot_pages.is_empty() {
                    self.cache().eviction_candidate_dedicated_page_pressure(
                        Some(rank),
                        true,
                        remaining_budget,
                        rows == 0,
                    )?
                } else {
                    let refs = self.refs.as_deref().unwrap();
                    let has_prefix = match prefix_state {
                        Some(has_prefix) => has_prefix,
                        None => {
                            let evictable_count = self
                                .cache()
                                .evictable_snapshots(Some(rank), true, remaining_budget)
                                .count();
                            if evictable_count == 0 {
                                return None;
                            }
                            let total_owned = (scheduler.limits.snapshots as usize)
                                .saturating_sub(self.free_snapshots.len());
                            let built = fill_freeable_page_prefix(
                                &mut scratch,
                                &scheduler.snapshot_pages,
                                refs,
                                total_owned,
                                evictable_count,
                                self.cache()
                                    .evictable_snapshots(Some(rank), true, remaining_budget),
                                0,
                                std::iter::empty(),
                            );
                            prefix_state = Some(built);
                            built
                        }
                    };
                    let freeable_prefix = has_prefix.then_some(scratch.as_slice());
                    self.cache().eviction_candidate_with_priority(
                        Some(rank),
                        true,
                        remaining_budget,
                        |node, role_preserving| {
                            page_pressure_victim_priority(
                                &scheduler.snapshot_pages,
                                freeable_prefix,
                                node,
                                role_preserving,
                            )
                        },
                    )?
                }
            } else {
                self.cache()
                    .eviction_candidate_within_budget(Some(rank), true, remaining_budget)?
            };
            let (evicted_snapshot, invalidates_prefix) = {
                let cache = self.cache();
                let node = cache.checkpoint(id).ok()?;
                let parent_count = node
                    .parent()
                    .and_then(|parent| cache.checkpoint(parent).ok())
                    .map_or(0, |parent| parent.child_count());
                let child_evictable = node
                    .only_child()
                    .and_then(|child| cache.checkpoint(child).ok())
                    .is_some_and(|child| child.pin_count() == 0 && child.ready());
                let invalidates = (node.child_count() == 0 && parent_count == 2)
                    || (remaining_budget.is_some()
                        && (spent > 0
                            || (node.child_count() != 0 && child_evictable)
                            || (node.child_count() == 0 && parent_count == 1)));
                (node.snapshot(), invalidates)
            };
            if invalidates_prefix {
                prefix_state = None;
            }
            if let Some(budget) = remaining_budget.as_mut() {
                *budget = budget.saturating_sub(spent);
            }
            let update = {
                let cache = self.cache_mut();
                cache.evict_checkpoint(id).ok()?;
                victims.push(id);
                cache.advance_completed(scheduler.completed).ok()?
            };
            if !update.published.is_empty()
                || update.reusable.snapshots.len() != 1
                || update.reusable.snapshots[0] != evicted_snapshot
            {
                prefix_state = None;
            }
            self.release_reusable(update.reusable);
        }
    }
}

// Counts pages visited by select_snapshots; read only by the work-bound test.
#[cfg(test)]
thread_local! {
    static SNAPSHOT_PAGE_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Minimizes free-page backing for one or two aliases, with lowest-id ties.
/// Larger selections retain the greedy feasible witness used for future captures.
fn select_snapshots(
    backing: &[bool],
    protected_refs: &[u32],
    ranges: &[std::ops::Range<u32>],
    candidates: &BTreeSet<SnapshotId>,
    keep_pages: usize,
    count: usize,
) -> Option<Vec<SnapshotId>> {
    let available = backing.iter().filter(|free| **free).count();
    select_snapshots_with_available(
        backing,
        available,
        protected_refs,
        ranges,
        candidates,
        keep_pages,
        count,
    )
}

fn ranges_are_disjoint(ranges: &[std::ops::Range<u32>]) -> bool {
    let mut prev_end = 0u32;
    let mut sorted = true;
    for r in ranges {
        if r.start >= r.end {
            continue;
        }
        if r.start < prev_end {
            sorted = false;
            break;
        }
        prev_end = r.end;
    }
    if sorted {
        return true;
    }
    let mut spans: Vec<(u32, u32)> = ranges
        .iter()
        .filter(|r| r.start < r.end)
        .map(|r| (r.start, r.end))
        .collect();
    spans.sort_unstable();
    spans.windows(2).all(|pair| pair[0].1 <= pair[1].0)
}

fn select_best_one(
    candidates: &[(SnapshotId, std::ops::Range<u32>, usize)],
    budget: usize,
) -> Option<(usize, SnapshotId)> {
    let mut best: Option<(usize, SnapshotId)> = None;
    for &(id, _, cost) in candidates {
        if best.is_some_and(|(best_cost, _)| cost >= best_cost) || cost > budget {
            continue;
        }
        best = Some((cost, id));
        if cost == 0 {
            break;
        }
    }
    best
}

fn select_best_two(
    free: &[u32],
    candidates: &[(SnapshotId, std::ops::Range<u32>, usize)],
    budget: usize,
) -> Option<(usize, SnapshotId, SnapshotId)> {
    if candidates.len() < 2 {
        return None;
    }
    // The union costs |A| + |B| - |A ∩ B|; the intersection is another range.
    // Any pair with empty intersection costs |A| + |B| and cannot beat the two
    // lowest-(cost, id) candidates, so only that baseline and overlapping
    // intervals need evaluation.
    let pair_cost = |a: usize, b: usize| {
        let (_, range_a, cost_a) = &candidates[a];
        let (_, range_b, cost_b) = &candidates[b];
        let (lo, hi) = (
            range_a.start.max(range_b.start),
            range_a.end.min(range_b.end),
        );
        let shared = if lo < hi {
            (free[hi as usize] - free[lo as usize]) as usize
        } else {
            0
        };
        cost_a + cost_b - shared
    };
    let mut best: Option<(usize, usize, usize)> = None;
    let consider = |u: usize, v: usize, best: &mut Option<(usize, usize, usize)>| {
        let (a, b) = (u.min(v), u.max(v));
        let union = pair_cost(a, b);
        if union <= budget && best.is_none_or(|(cost, ba, bb)| (union, a, b) < (cost, ba, bb)) {
            *best = Some((union, a, b));
        }
    };
    let (mut first, mut second) = (0usize, 1usize);
    if (candidates[1].2, 1usize) < (candidates[0].2, 0usize) {
        std::mem::swap(&mut first, &mut second);
    }
    for idx in 2..candidates.len() {
        let key = (candidates[idx].2, idx);
        if key < (candidates[first].2, first) {
            second = first;
            first = idx;
        } else if key < (candidates[second].2, second) {
            second = idx;
        }
    }
    consider(first, second, &mut best);
    if best.is_some_and(|(cost, _, _)| cost == 0) {
        return best.map(|(cost, a, b)| (cost, candidates[a].0, candidates[b].0));
    }
    let mut by_start: Vec<usize> = (0..candidates.len())
        .filter(|&idx| candidates[idx].1.start < candidates[idx].1.end)
        .collect();
    by_start.sort_by_key(|&idx| (candidates[idx].1.start, idx));
    for (pos, &u) in by_start.iter().enumerate() {
        let (_, range_u, cost_u) = &candidates[u];
        if *cost_u > budget
            || best.is_some_and(|(cost, ba, bb)| {
                *cost_u > cost || (*cost_u == cost && (ba, bb) == (0, 1))
            })
        {
            continue;
        }
        for &v in &by_start[pos + 1..] {
            let (_, range_v, cost_v) = &candidates[v];
            if range_v.start >= range_u.end {
                break;
            }
            let (a, b) = (u.min(v), u.max(v));
            let lower = (*cost_u).max(*cost_v);
            if lower > budget
                || best.is_some_and(|(cost, ba, bb)| (lower, a, b) >= (cost, ba, bb))
            {
                continue;
            }
            consider(a, b, &mut best);
        }
        if best.is_some_and(|(cost, _, _)| cost == 0) {
            break;
        }
    }
    best.map(|(cost, a, b)| (cost, candidates[a].0, candidates[b].0))
}

fn select_from_candidates_with_prefix(
    backing: &[bool],
    free: &[u32],
    candidates: &[(SnapshotId, std::ops::Range<u32>, usize)],
    budget: usize,
    count: usize,
) -> Option<Vec<SnapshotId>> {
    if candidates.len() < count {
        return None;
    }
    if count == 1 {
        return select_best_one(candidates, budget).map(|(_, id)| vec![id]);
    }
    if count == 2 {
        return select_best_two(free, candidates, budget).map(|(_, a, b)| vec![a, b]);
    }
    let span = |sum: &[u32], r: &std::ops::Range<u32>| {
        (sum[r.end as usize] - sum[r.start as usize]) as usize
    };
    let mut selected = BTreeSet::<SnapshotId>::new();
    let mut excluded = vec![false; backing.len()];
    let mut excluded_pages = 0usize;
    let mut open = free.to_vec();
    for _ in 0..count {
        let (id, range, _) = candidates
            .iter()
            .filter(|(id, _, _)| !selected.contains(id))
            .min_by_key(|(id, range, _)| (span(&open, range), *id))?;
        for page in range.clone() {
            #[cfg(test)]
            SNAPSHOT_PAGE_VISITS.set(SNAPSHOT_PAGE_VISITS.get() + 1);
            if backing[page as usize] && !excluded[page as usize] {
                excluded[page as usize] = true;
                excluded_pages += 1;
            }
        }
        if excluded_pages > budget {
            return None;
        }
        selected.insert(*id);
        for page in 0..backing.len() {
            #[cfg(test)]
            SNAPSHOT_PAGE_VISITS.set(SNAPSHOT_PAGE_VISITS.get() + 1);
            open[page + 1] = open[page] + u32::from(backing[page] && !excluded[page]);
        }
    }
    Some(selected.into_iter().collect())
}

/// Precomputed immutable geometry index for aliased snapshot pools (`!snapshot_pages.is_empty()`).
///
/// Built once in [`RequestScheduler::share_snapshot_pages`], mapping each KV page to the small
/// slice of snapshots aliasing it (typically 1 for disjoint layouts, 1..2 for boundary-overlapping
/// layouts) so incremental reservations and evictions update per-snapshot `(blocked, free)` counts
/// in O(|range|) instead of rescanning all KV pages.
#[derive(Clone, Debug, Default)]
pub(super) struct SnapshotAliasIndex {
    pub(super) ranges_disjoint: bool,
    pub(super) max_alias_pages: usize,
    page_offsets: Vec<u32>,
    page_snaps: Vec<u32>,
    overlap_offsets: Vec<u32>,
    overlap_snaps: Vec<u32>,
    has_exclusive_page: Vec<bool>,
    pub(super) all_snapshots_have_exclusive_page: bool,
}

impl SnapshotAliasIndex {
    pub(super) fn build(num_pages: usize, ranges: &[std::ops::Range<u32>]) -> Self {
        if ranges.is_empty() {
            return Self::default();
        }
        let ranges_disjoint = ranges_are_disjoint(ranges);
        let max_alias_pages = ranges.iter().map(|r| r.len()).max().unwrap_or(0);
        let total_span: usize = ranges.iter().map(|r| r.len()).sum();
        let max_page_csr = num_pages.saturating_mul(8).max(4096);
        if total_span > max_page_csr {
            return Self {
                ranges_disjoint,
                max_alias_pages,
                ..Self::default()
            };
        }
        let mut counts = vec![0u32; num_pages];
        for r in ranges {
            for p in r.start..r.end {
                counts[p as usize] += 1;
            }
        }
        let mut page_offsets = Vec::with_capacity(num_pages + 1);
        let mut acc = 0u32;
        page_offsets.push(0);
        for &c in &counts {
            acc += c;
            page_offsets.push(acc);
        }
        let mut cursor = page_offsets[..num_pages].to_vec();
        let mut page_snaps = vec![0u32; total_span];
        for (snap_idx, r) in ranges.iter().enumerate() {
            let sid = snap_idx as u32;
            for p in r.start..r.end {
                let dst = cursor[p as usize] as usize;
                page_snaps[dst] = sid;
                cursor[p as usize] += 1;
            }
        }
        let mut has_exclusive_page = Vec::with_capacity(ranges.len());
        let mut all_exclusive = true;
        for r in ranges {
            let excl =
                r.start < r.end && (r.start..r.end).any(|p| counts[p as usize] == 1);
            if !excl {
                all_exclusive = false;
            }
            has_exclusive_page.push(excl);
        }

        // Precompute directed overlapping neighbor CSR (`u -> [v != u with r_u ∩ r_v != ∅]`)
        // when ranges overlap sparsely (e.g. 1-page boundary overlap -> 2 neighbors/snapshot).
        let (overlap_offsets, overlap_snaps) = if ranges_disjoint {
            (Vec::new(), Vec::new())
        } else {
            let max_edges = ranges.len().saturating_mul(16).max(4096);
            let mut by_start: Vec<usize> = (0..ranges.len())
                .filter(|&i| ranges[i].start < ranges[i].end)
                .collect();
            by_start.sort_unstable_by_key(|&i| (ranges[i].start, i));
            let mut edge_counts = vec![0u32; ranges.len()];
            let mut total_edges = 0usize;
            let mut exceeded = false;
            'count: for (pos, &u) in by_start.iter().enumerate() {
                let end_u = ranges[u].end;
                for &v in &by_start[pos + 1..] {
                    if ranges[v].start >= end_u {
                        break;
                    }
                    edge_counts[u] += 1;
                    edge_counts[v] += 1;
                    total_edges += 2;
                    if total_edges > max_edges {
                        exceeded = true;
                        break 'count;
                    }
                }
            }
            if exceeded {
                (Vec::new(), Vec::new())
            } else {
                let mut offsets = Vec::with_capacity(ranges.len() + 1);
                let mut eacc = 0u32;
                offsets.push(0);
                for &c in &edge_counts {
                    eacc += c;
                    offsets.push(eacc);
                }
                let mut ecur = offsets[..ranges.len()].to_vec();
                let mut snaps = vec![0u32; total_edges];
                for (pos, &u) in by_start.iter().enumerate() {
                    let end_u = ranges[u].end;
                    for &v in &by_start[pos + 1..] {
                        if ranges[v].start >= end_u {
                            break;
                        }
                        let du = ecur[u] as usize;
                        snaps[du] = v as u32;
                        ecur[u] += 1;
                        let dv = ecur[v] as usize;
                        snaps[dv] = u as u32;
                        ecur[v] += 1;
                    }
                }
                (offsets, snaps)
            }
        };

        Self {
            ranges_disjoint,
            max_alias_pages,
            page_offsets,
            page_snaps,
            overlap_offsets,
            overlap_snaps,
            has_exclusive_page,
            all_snapshots_have_exclusive_page: all_exclusive,
        }
    }

    #[inline]
    pub(super) fn has_page_csr(&self) -> bool {
        !self.page_offsets.is_empty()
    }

    #[inline]
    pub(super) fn has_overlap_csr(&self) -> bool {
        !self.overlap_offsets.is_empty()
    }

    #[inline]
    pub(super) fn snapshots_for_page(&self, page: usize) -> &[u32] {
        let lo = self.page_offsets[page] as usize;
        let hi = self.page_offsets[page + 1] as usize;
        &self.page_snaps[lo..hi]
    }

    #[inline]
    pub(super) fn overlaps_for_snap(&self, snap: usize) -> &[u32] {
        let lo = self.overlap_offsets[snap] as usize;
        let hi = self.overlap_offsets[snap + 1] as usize;
        &self.overlap_snaps[lo..hi]
    }

    #[inline]
    pub(super) fn snap_has_exclusive_page(&self, snap: usize) -> bool {
        self.has_exclusive_page.get(snap).copied().unwrap_or(false)
    }
}

/// Coalesces non-empty ranges into sorted disjoint non-adjacent `[start, end)` intervals.
fn coalesce_intervals(raw: &mut Vec<(u32, u32)>) {
    if raw.len() <= 1 {
        return;
    }
    raw.sort_unstable();
    let mut write = 0usize;
    for read in 1..raw.len() {
        let (s, e) = raw[read];
        if s <= raw[write].1 {
            if e > raw[write].1 {
                raw[write].1 = e;
            }
        } else {
            write += 1;
            raw[write] = (s, e);
        }
    }
    raw.truncate(write + 1);
}

/// Returns `true` iff `range` is non-empty and contains at least one page outside the sorted
/// disjoint non-adjacent interval union `merged_blocked`.
#[inline]
fn range_has_unblocked_page(range: &std::ops::Range<u32>, merged_blocked: &[(u32, u32)]) -> bool {
    if range.start >= range.end {
        return false;
    }
    if merged_blocked.is_empty() {
        return true;
    }
    let pos = merged_blocked.partition_point(|&(lo, _)| lo <= range.start);
    pos == 0 || merged_blocked[pos - 1].1 < range.end
}

/// Reusable read-only prefix-sum and per-snapshot count index for aliased snapshot pools
/// (`!scheduler.snapshot_pages.is_empty()`).
///
/// Built lazily at most once per immutable [`crate::scheduler::PlanningScope`] (or per
/// multi-lane `SnapshotQuotePool` / `commit_checkpoint_plans` batch). When the scheduler's
/// [`SnapshotAliasIndex`] has a sparse page-to-snapshot CSR, stores compact per-snapshot
/// `snap_blocked` and `snap_free` counts inside `Arc`s so incremental reservations, evictions,
/// and sparse [`AliasOverlay`] simulations never rescan `O(pages)` or copy the backing array.
#[derive(Clone)]
pub(super) struct ReadonlySnapshotIndex {
    backing: std::sync::Arc<Vec<bool>>,
    refs: Option<std::sync::Arc<Vec<u32>>>,
    snap_blocked: Option<std::sync::Arc<Vec<u32>>>,
    snap_free: Option<std::sync::Arc<Vec<u32>>>,
    free_snaps_sorted: std::sync::Arc<Vec<SnapshotId>>,
    /// Compact dense free-snapshot bitset (`1` bit per snapshot in `0..ranges.len()`),
    /// kept in lockstep with `free_snaps_sorted` for O(1) membership checks without
    /// `BTreeSet` pointer chasing.
    base_free_bits: std::sync::Arc<Vec<u64>>,
    base_free_bit_len: usize,
    commit_catalog: Option<std::sync::Arc<crate::cache::EvictableCatalog>>,
    free: Option<std::sync::Arc<[u32]>>,
    blocked: Option<std::sync::Arc<[u32]>>,
    unblocked: std::sync::Arc<[(SnapshotId, std::ops::Range<u32>, usize)]>,
    ranges_disjoint: bool,
    summary_valid: bool,
    by_cost: std::sync::Arc<[(usize, SnapshotId)]>,
    by_cost_cursor: usize,
    best_one: Option<(usize, SnapshotId)>,
    best_two: Option<(usize, SnapshotId, SnapshotId)>,
}

#[inline]
fn bitset_contains(bits: &[u64], bit_len: usize, idx: usize) -> Option<bool> {
    if idx < bit_len {
        Some((bits[idx >> 6] & (1u64 << (idx & 63))) != 0)
    } else {
        None
    }
}

impl ReadonlySnapshotIndex {
    fn build(
        backing: Vec<bool>,
        protected_refs: &[u32],
        ranges: &[std::ops::Range<u32>],
        alias: &SnapshotAliasIndex,
        free_snapshots: &BTreeSet<SnapshotId>,
    ) -> Self {
        let base_free_bit_len = ranges.len();
        let mut base_free_bits_vec = vec![0u64; base_free_bit_len.div_ceil(64)];
        let mut free_snaps_vec = Vec::with_capacity(free_snapshots.len());
        for &id in free_snapshots {
            free_snaps_vec.push(id);
            let idx = id.0 as usize;
            if idx < base_free_bit_len {
                base_free_bits_vec[idx >> 6] |= 1u64 << (idx & 63);
            }
        }
        let free_snaps_sorted = std::sync::Arc::new(free_snaps_vec);
        let base_free_bits = std::sync::Arc::new(base_free_bits_vec);
        let ranges_disjoint = if ranges.is_empty() {
            true
        } else {
            alias.ranges_disjoint
        };
        if alias.has_page_csr() {
            let num_snaps = ranges.len();
            let mut snap_free = vec![0u32; num_snaps];
            let mut snap_blocked = vec![0u32; num_snaps];
            for page in 0..backing.len() {
                #[cfg(test)]
                SNAPSHOT_PAGE_VISITS.set(SNAPSHOT_PAGE_VISITS.get() + 1);
                if backing[page] {
                    for &s in alias.snapshots_for_page(page) {
                        snap_free[s as usize] += 1;
                    }
                } else if protected_refs[page] == 0 {
                    for &s in alias.snapshots_for_page(page) {
                        snap_blocked[s as usize] += 1;
                    }
                }
            }
            if ranges_disjoint {
                let mut by_cost: Vec<(usize, SnapshotId)> = free_snapshots
                    .iter()
                    .filter_map(|&id| {
                        let s = id.0 as usize;
                        (snap_blocked[s] == 0).then_some((snap_free[s] as usize, id))
                    })
                    .collect();
                by_cost.sort_unstable();
                return Self {
                    backing: std::sync::Arc::new(backing),
                    refs: Some(std::sync::Arc::new(protected_refs.to_vec())),
                    snap_blocked: Some(std::sync::Arc::new(snap_blocked)),
                    snap_free: Some(std::sync::Arc::new(snap_free)),
                    free_snaps_sorted,
                    base_free_bits,
                    base_free_bit_len,
                    commit_catalog: None,
                    free: None,
                    blocked: None,
                    unblocked: std::sync::Arc::from([]),
                    ranges_disjoint: true,
                    summary_valid: true,
                    by_cost: std::sync::Arc::from(by_cost),
                    by_cost_cursor: 0,
                    best_one: None,
                    best_two: None,
                };
            }
            let unblocked: Vec<(SnapshotId, std::ops::Range<u32>, usize)> = free_snapshots
                .iter()
                .filter_map(|&id| {
                    let s = id.0 as usize;
                    (snap_blocked[s] == 0)
                        .then(|| (id, ranges[s].clone(), snap_free[s] as usize))
                })
                .collect();
            let best_one = select_best_one(&unblocked, usize::MAX);
            let best_two = if alias.has_overlap_csr() {
                select_best_two_with_overlaps(
                    &backing,
                    ranges,
                    alias,
                    &snap_blocked,
                    &snap_free,
                    free_snapshots,
                    Some((base_free_bits.as_slice(), base_free_bit_len)),
                    None,
                    usize::MAX,
                )
            } else {
                let mut free = vec![0u32; backing.len() + 1];
                for page in 0..backing.len() {
                    free[page + 1] = free[page] + u32::from(backing[page]);
                }
                select_best_two(&free, &unblocked, usize::MAX)
            };
            return Self {
                backing: std::sync::Arc::new(backing),
                refs: Some(std::sync::Arc::new(protected_refs.to_vec())),
                snap_blocked: Some(std::sync::Arc::new(snap_blocked)),
                snap_free: Some(std::sync::Arc::new(snap_free)),
                free_snaps_sorted,
                base_free_bits,
                base_free_bit_len,
                commit_catalog: None,
                free: None,
                blocked: None,
                unblocked: std::sync::Arc::from(unblocked),
                ranges_disjoint: false,
                summary_valid: true,
                by_cost: std::sync::Arc::from([]),
                by_cost_cursor: 0,
                best_one,
                best_two,
            };
        }

        // Dense-overlap fallback when page CSR exceeds budget: exact prefix sums.
        let mut free = vec![0u32; backing.len() + 1];
        let mut blocked = vec![0u32; backing.len() + 1];
        for page in 0..backing.len() {
            #[cfg(test)]
            SNAPSHOT_PAGE_VISITS.set(SNAPSHOT_PAGE_VISITS.get() + 1);
            free[page + 1] = free[page] + u32::from(backing[page]);
            blocked[page + 1] = blocked[page] + u32::from(!backing[page] && protected_refs[page] == 0);
        }
        let span = |sum: &[u32], r: &std::ops::Range<u32>| {
            (sum[r.end as usize] - sum[r.start as usize]) as usize
        };
        let unblocked: Vec<(SnapshotId, std::ops::Range<u32>, usize)> = free_snapshots
            .iter()
            .filter_map(|&id| {
                let range = ranges.get(id.0 as usize).cloned().unwrap_or(0..0);
                (span(&blocked, &range) == 0).then(|| {
                    let cost = span(&free, &range);
                    (id, range, cost)
                })
            })
            .collect();
        if ranges_disjoint {
            let mut by_cost: Vec<(usize, SnapshotId)> = unblocked
                .iter()
                .map(|&(id, _, cost)| (cost, id))
                .collect();
            by_cost.sort_unstable();
            Self {
                backing: std::sync::Arc::new(backing),
                refs: None,
                snap_blocked: None,
                snap_free: None,
                free_snaps_sorted,
                base_free_bits,
                base_free_bit_len,
                commit_catalog: None,
                free: Some(std::sync::Arc::from(free)),
                blocked: Some(std::sync::Arc::from(blocked)),
                unblocked: std::sync::Arc::from([]),
                ranges_disjoint: true,
                summary_valid: true,
                by_cost: std::sync::Arc::from(by_cost),
                by_cost_cursor: 0,
                best_one: None,
                best_two: None,
            }
        } else {
            let best_one = select_best_one(&unblocked, usize::MAX);
            let best_two = select_best_two(&free, &unblocked, usize::MAX);
            Self {
                backing: std::sync::Arc::new(backing),
                refs: None,
                snap_blocked: None,
                snap_free: None,
                free_snaps_sorted,
                base_free_bits,
                base_free_bit_len,
                commit_catalog: None,
                free: Some(std::sync::Arc::from(free)),
                blocked: Some(std::sync::Arc::from(blocked)),
                unblocked: std::sync::Arc::from(unblocked),
                ranges_disjoint: false,
                summary_valid: true,
                by_cost: std::sync::Arc::from([]),
                by_cost_cursor: 0,
                best_one,
                best_two,
            }
        }
    }

    #[inline]
    fn is_base_free(&self, id: SnapshotId, fallback: &BTreeSet<SnapshotId>) -> bool {
        bitset_contains(&self.base_free_bits, self.base_free_bit_len, id.0 as usize)
            .unwrap_or_else(|| fallback.contains(&id))
    }

    fn select(
        &self,
        ranges: &[std::ops::Range<u32>],
        alias: &SnapshotAliasIndex,
        free_snapshots: &BTreeSet<SnapshotId>,
        allowed: Option<&BTreeSet<SnapshotId>>,
        available: usize,
        keep_pages: usize,
        count: usize,
    ) -> Option<Vec<SnapshotId>> {
        if available < keep_pages {
            return None;
        }
        if count == 0 {
            return Some(Vec::new());
        }
        let budget = available - keep_pages;

        // Fast CSR path (covers both fresh and incrementally-updated indices, disjoint and overlapping).
        if let (Some(snap_blocked), Some(snap_free)) =
            (self.snap_blocked.as_deref(), self.snap_free.as_deref())
        {
            if allowed.is_none() && self.summary_valid {
                if self.ranges_disjoint {
                    let mut total = 0usize;
                    let mut selected = Vec::with_capacity(count);
                    for &(cost, id) in &self.by_cost[self.by_cost_cursor..] {
                        let is_free = self.is_base_free(id, free_snapshots);
                        debug_assert_eq!(is_free, free_snapshots.contains(&id));
                        if !is_free {
                            continue;
                        }
                        total = total.saturating_add(cost);
                        if total > budget {
                            return None;
                        }
                        selected.push(id);
                        if selected.len() == count {
                            selected.sort_unstable();
                            return Some(selected);
                        }
                    }
                    return None;
                }
                match count {
                    1 => {
                        return self
                            .best_one
                            .filter(|&(c, _)| c <= budget)
                            .map(|(_, id)| vec![id]);
                    }
                    2 => {
                        return self
                            .best_two
                            .filter(|&(c, _, _)| c <= budget)
                            .map(|(_, a, b)| vec![a, b]);
                    }
                    _ => {}
                }
            }
            let overlay = AliasOverlay::new(
                self.clone(),
                alias,
                ranges,
                free_snapshots,
                available,
            );
            let _ = (snap_blocked, snap_free);
            return overlay.select_snapshots(allowed, keep_pages, count);
        }

        // Dense-overlap prefix-sum fallback.
        let free = self.free.as_deref().unwrap();
        let blocked = self.blocked.as_deref().unwrap();
        let span = |sum: &[u32], r: &std::ops::Range<u32>| {
            (sum[r.end as usize] - sum[r.start as usize]) as usize
        };
        if let Some(allowed) = allowed {
            if allowed.len() < count {
                return None;
            }
            let filtered: Vec<(SnapshotId, std::ops::Range<u32>, usize)> = allowed
                .iter()
                .filter(|id| free_snapshots.contains(id))
                .filter_map(|&id| {
                    let range = ranges.get(id.0 as usize).cloned().unwrap_or(0..0);
                    (span(blocked, &range) == 0).then(|| {
                        let cost = span(free, &range);
                        (id, range, cost)
                    })
                })
                .collect();
            if filtered.len() < count {
                return None;
            }
            if self.ranges_disjoint {
                let mut by_cost: Vec<(usize, SnapshotId)> = filtered
                    .iter()
                    .map(|&(id, _, cost)| (cost, id))
                    .collect();
                by_cost.sort_unstable();
                let mut total = 0usize;
                let mut selected = Vec::with_capacity(count);
                for &(cost, id) in by_cost.iter().take(count) {
                    total = total.saturating_add(cost);
                    if total > budget {
                        return None;
                    }
                    selected.push(id);
                }
                selected.sort_unstable();
                return Some(selected);
            }
            return select_from_candidates_with_prefix(
                &self.backing,
                free,
                &filtered,
                budget,
                count,
            );
        }
        if self.ranges_disjoint && self.summary_valid {
            let mut total = 0usize;
            let mut selected = Vec::with_capacity(count);
            for &(cost, id) in &self.by_cost[self.by_cost_cursor..] {
                let is_free = self.is_base_free(id, free_snapshots);
                debug_assert_eq!(is_free, free_snapshots.contains(&id));
                if !is_free {
                    continue;
                }
                total = total.saturating_add(cost);
                if total > budget {
                    return None;
                }
                selected.push(id);
                if selected.len() == count {
                    selected.sort_unstable();
                    return Some(selected);
                }
            }
            return None;
        }
        match count {
            1 => self
                .best_one
                .filter(|&(c, _)| c <= budget)
                .map(|(_, id)| vec![id]),
            2 => self
                .best_two
                .filter(|&(c, _, _)| c <= budget)
                .map(|(_, a, b)| vec![a, b]),
            _ => select_from_candidates_with_prefix(
                &self.backing,
                free,
                &self.unblocked,
                budget,
                count,
            ),
        }
    }

    fn record_disjoint_reserved(
        &mut self,
        alias: &SnapshotAliasIndex,
        ranges: &[std::ops::Range<u32>],
        free_snapshots: &BTreeSet<SnapshotId>,
        reserved: &[SnapshotId],
    ) {
        debug_assert!(self.ranges_disjoint);
        if alias.has_page_csr()
            && self.refs.is_some()
            && self.snap_blocked.is_some()
            && self.snap_free.is_some()
        {
            self.record_csr_reserved(alias, ranges, reserved);
        } else {
            let backing = std::sync::Arc::make_mut(&mut self.backing);
            for &id in reserved {
                if let Some(range) = ranges.get(id.0 as usize) {
                    for page in range.clone() {
                        if let Some(slot) = backing.get_mut(page as usize) {
                            *slot = false;
                        }
                    }
                }
            }
            let free_snaps = std::sync::Arc::make_mut(&mut self.free_snaps_sorted);
            let free_bits = std::sync::Arc::make_mut(&mut self.base_free_bits);
            let bit_len = self.base_free_bit_len;
            for &id in reserved {
                if let Ok(pos) = free_snaps.binary_search(&id) {
                    free_snaps.remove(pos);
                }
                let idx = id.0 as usize;
                if idx < bit_len {
                    free_bits[idx >> 6] &= !(1u64 << (idx & 63));
                }
            }
        }
        while self.by_cost_cursor < self.by_cost.len()
            && !self.is_base_free(self.by_cost[self.by_cost_cursor].1, free_snapshots)
        {
            self.by_cost_cursor += 1;
        }
    }

    /// Incrementally applies reclaimed pages/snapshots in place when page CSR is active,
    /// avoiding full `O(pages)` index rebuilds after evictions during commit batches.
    fn record_csr_reclaimed(
        &mut self,
        alias: &SnapshotAliasIndex,
        ranges: &[std::ops::Range<u32>],
        pages: &[PageId],
        snapshots: &[SnapshotId],
    ) {
        let backing = std::sync::Arc::make_mut(&mut self.backing);
        let refs = std::sync::Arc::make_mut(self.refs.as_mut().unwrap());
        let snap_blocked = std::sync::Arc::make_mut(self.snap_blocked.as_mut().unwrap());
        let snap_free = std::sync::Arc::make_mut(self.snap_free.as_mut().unwrap());
        let apply_page = |p: usize,
                          new_free: bool,
                          new_refs: u32,
                          backing: &mut [bool],
                          refs: &mut [u32],
                          snap_blocked: &mut [u32],
                          snap_free: &mut [u32]| {
            let old_free = backing[p];
            let old_refs = refs[p];
            backing[p] = new_free;
            refs[p] = new_refs;
            let old_blocked = !old_free && old_refs == 0;
            let new_blocked = !new_free && new_refs == 0;
            let free_delta = i32::from(new_free) - i32::from(old_free);
            let blocked_delta = i32::from(new_blocked) - i32::from(old_blocked);
            if free_delta != 0 || blocked_delta != 0 {
                for &s in alias.snapshots_for_page(p) {
                    let si = s as usize;
                    snap_free[si] = (snap_free[si] as i32 + free_delta) as u32;
                    snap_blocked[si] = (snap_blocked[si] as i32 + blocked_delta) as u32;
                }
            }
        };
        for &page in pages {
            let p = page.0 as usize;
            if p < backing.len() && !backing[p] {
                let r = refs[p];
                apply_page(p, true, r, backing, refs, snap_blocked, snap_free);
            }
        }
        for &snap in snapshots {
            if let Some(range) = ranges.get(snap.0 as usize) {
                for page in range.clone() {
                    let p = page as usize;
                    let new_r = refs[p] - 1;
                    let new_f = backing[p] || new_r == 0;
                    apply_page(p, new_f, new_r, backing, refs, snap_blocked, snap_free);
                }
            }
        }
        let free_snaps = std::sync::Arc::make_mut(&mut self.free_snaps_sorted);
        let free_bits = std::sync::Arc::make_mut(&mut self.base_free_bits);
        let bit_len = self.base_free_bit_len;
        for &snap in snapshots {
            if let Err(pos) = free_snaps.binary_search(&snap) {
                free_snaps.insert(pos, snap);
            }
            let idx = snap.0 as usize;
            if idx < bit_len {
                free_bits[idx >> 6] |= 1u64 << (idx & 63);
            }
        }
        self.summary_valid = false;
    }

    fn record_csr_reserved(
        &mut self,
        alias: &SnapshotAliasIndex,
        ranges: &[std::ops::Range<u32>],
        reserved: &[SnapshotId],
    ) {
        let backing = std::sync::Arc::make_mut(&mut self.backing);
        let refs = std::sync::Arc::make_mut(self.refs.as_mut().unwrap());
        let snap_blocked = std::sync::Arc::make_mut(self.snap_blocked.as_mut().unwrap());
        let snap_free = std::sync::Arc::make_mut(self.snap_free.as_mut().unwrap());
        for &id in reserved {
            if let Some(range) = ranges.get(id.0 as usize) {
                for page in range.clone() {
                    let p = page as usize;
                    let old_free = backing[p];
                    let old_refs = refs[p];
                    let new_refs = old_refs + 1;
                    backing[p] = false;
                    refs[p] = new_refs;
                    let old_blocked = !old_free && old_refs == 0;
                    let free_delta = -i32::from(old_free);
                    let blocked_delta = -i32::from(old_blocked);
                    if free_delta != 0 || blocked_delta != 0 {
                        for &s in alias.snapshots_for_page(p) {
                            let si = s as usize;
                            snap_free[si] = (snap_free[si] as i32 + free_delta) as u32;
                            snap_blocked[si] = (snap_blocked[si] as i32 + blocked_delta) as u32;
                        }
                    }
                }
            }
        }
        let free_snaps = std::sync::Arc::make_mut(&mut self.free_snaps_sorted);
        let free_bits = std::sync::Arc::make_mut(&mut self.base_free_bits);
        let bit_len = self.base_free_bit_len;
        for &id in reserved {
            if let Ok(pos) = free_snaps.binary_search(&id) {
                free_snaps.remove(pos);
            }
            let idx = id.0 as usize;
            if idx < bit_len {
                free_bits[idx >> 6] &= !(1u64 << (idx & 63));
            }
        }
        if !self.ranges_disjoint {
            self.summary_valid = false;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn select_best_two_with_overlaps(
    backing: &[bool],
    ranges: &[std::ops::Range<u32>],
    alias: &SnapshotAliasIndex,
    snap_blocked: &[u32],
    snap_free: &[u32],
    free_snapshots: &BTreeSet<SnapshotId>,
    free_bits: Option<(&[u64], usize)>,
    allowed: Option<&BTreeSet<SnapshotId>>,
    budget: usize,
) -> Option<(usize, SnapshotId, SnapshotId)> {
    let is_free = |id: SnapshotId| -> bool {
        free_bits
            .and_then(|(bits, bit_len)| bitset_contains(bits, bit_len, id.0 as usize))
            .unwrap_or_else(|| free_snapshots.contains(&id))
    };
    let mut first: Option<(usize, SnapshotId)> = None;
    let mut second: Option<(usize, SnapshotId)> = None;
    let is_candidate = |id: SnapshotId| -> Option<usize> {
        let s = id.0 as usize;
        if snap_blocked[s] != 0 {
            return None;
        }
        Some(snap_free[s] as usize)
    };
    let mut consider_single = |id: SnapshotId| {
        let Some(cost) = is_candidate(id) else {
            return;
        };
        let key = (cost, id);
        if first.is_none_or(|f| key < f) {
            second = first;
            first = Some(key);
        } else if second.is_none_or(|s| key < s) {
            second = Some(key);
        }
    };
    if let Some(allowed) = allowed {
        for &id in allowed {
            if free_snapshots.contains(&id) {
                consider_single(id);
            }
        }
    } else {
        for &id in free_snapshots {
            consider_single(id);
        }
    }
    let ((c1, id1), (c2, id2)) = (first?, second?);
    let pair_cost = |a: SnapshotId, ca: usize, b: SnapshotId, cb: usize| -> usize {
        let ra = &ranges[a.0 as usize];
        let rb = &ranges[b.0 as usize];
        let lo = ra.start.max(rb.start);
        let hi = ra.end.min(rb.end);
        let shared = if lo < hi {
            (lo..hi).filter(|&p| backing[p as usize]).count()
        } else {
            0
        };
        ca + cb - shared
    };
    let (a0, ca0, b0, cb0) = if id1 < id2 {
        (id1, c1, id2, c2)
    } else {
        (id2, c2, id1, c1)
    };
    let mut best: Option<(usize, SnapshotId, SnapshotId)> = None;
    let u0 = pair_cost(a0, ca0, b0, cb0);
    if u0 <= budget {
        best = Some((u0, a0, b0));
        if u0 == 0 {
            return best;
        }
    }
    if alias.ranges_disjoint {
        return best;
    }
    let check_u = |u: SnapshotId, best: &mut Option<(usize, SnapshotId, SnapshotId)>| {
        let Some(cost_u) = is_candidate(u) else {
            return;
        };
        if cost_u > budget || best.is_some_and(|(bc, _, _)| cost_u > bc) {
            return;
        }
        for &v_raw in alias.overlaps_for_snap(u.0 as usize) {
            if v_raw <= u.0 {
                continue;
            }
            let v = SnapshotId(v_raw);
            if !is_free(v) || allowed.is_some_and(|al| !al.contains(&v)) {
                continue;
            }
            let Some(cost_v) = is_candidate(v) else {
                continue;
            };
            let lower = cost_u.max(cost_v);
            if lower > budget || best.is_some_and(|(bc, ba, bb)| (lower, u, v) >= (bc, ba, bb)) {
                continue;
            }
            let union = pair_cost(u, cost_u, v, cost_v);
            if union <= budget && best.is_none_or(|(bc, ba, bb)| (union, u, v) < (bc, ba, bb)) {
                *best = Some((union, u, v));
            }
        }
    };
    if let Some(allowed) = allowed {
        for &u in allowed {
            if free_snapshots.contains(&u) {
                check_u(u, &mut best);
                if best.is_some_and(|(bc, _, _)| bc == 0) {
                    break;
                }
            }
        }
    } else {
        for &u in free_snapshots {
            check_u(u, &mut best);
            if best.is_some_and(|(bc, _, _)| bc == 0) {
                break;
            }
        }
    }
    best
}

/// Sparse delta overlay over a CSR-backed [`ReadonlySnapshotIndex`], enabling zero-copy
/// multi-victim and multi-lane aliased snapshot quoting without cloning `O(pages)` backing/refs
/// vectors or rescanning KV pages.
#[derive(Clone)]
struct AliasOverlay<'a> {
    index: ReadonlySnapshotIndex,
    alias: &'a SnapshotAliasIndex,
    ranges: &'a [std::ops::Range<u32>],
    base_free_snapshots: &'a BTreeSet<SnapshotId>,
    available_pages: usize,
    /// Single-`u32` page-id keyed overrides (internal IDs only; [`FastU32Map`] invariant).
    backing_overrides: FastU32Map<u32, bool>,
    /// Single-`u32` page-id keyed overrides (internal IDs only; [`FastU32Map`] invariant).
    refs_overrides: FastU32Map<u32, u32>,
    /// Single-`u32` snapshot-id keyed overrides (internal IDs only; [`FastU32Map`] invariant).
    snap_blocked_overrides: FastU32Map<u32, u32>,
    /// Single-`u32` snapshot-id keyed overrides (internal IDs only; [`FastU32Map`] invariant).
    snap_free_overrides: FastU32Map<u32, u32>,
    /// Newly freed snapshots (disjoint from `base_free_snapshots`), kept sorted ascending.
    added_free_snaps: Vec<SnapshotId>,
    /// Single-`u32`-wrapped [`SnapshotId`] set (internal IDs only; [`FastU32Set`] invariant).
    removed_free_snaps: FastU32Set<SnapshotId>,
    /// Exact set of base-free, not-removed snapshot IDs (`u32`, [`FastU32Set`] invariant)
    /// whose `snap_free` or `snap_blocked` has an override in this overlay.
    ///
    /// Mutation contract: `self.index` is an immutable snapshot for the lifetime of the
    /// overlay, and every override write goes through `set_page_state` (with re-insertion
    /// on un-reservation in `release_snapshot` and removal on reservation in
    /// `reserve_snapshot`). Any future code that mutates base `snap_free`/`snap_blocked`
    /// or inserts into `snap_free_overrides`/`snap_blocked_overrides` outside those
    /// methods MUST also update `dirty_base_free_snaps`, or `select_disjoint_by_cost`
    /// would read stale `index.by_cost` rows as clean.
    dirty_base_free_snaps: FastU32Set<u32>,
    /// Cursor into `index.by_cost` skipping leading snapshots already reserved in this overlay;
    /// reset to `index.by_cost_cursor` whenever a previously removed base snapshot is released.
    by_cost_cursor: usize,
}

impl<'a> AliasOverlay<'a> {
    fn new(
        index: ReadonlySnapshotIndex,
        alias: &'a SnapshotAliasIndex,
        ranges: &'a [std::ops::Range<u32>],
        base_free_snapshots: &'a BTreeSet<SnapshotId>,
        available_pages: usize,
    ) -> Self {
        debug_assert_eq!(index.free_snaps_sorted.len(), base_free_snapshots.len());
        let by_cost_cursor = index.by_cost_cursor;
        Self {
            index,
            alias,
            ranges,
            base_free_snapshots,
            available_pages,
            backing_overrides: FastU32Map::default(),
            refs_overrides: FastU32Map::default(),
            snap_blocked_overrides: FastU32Map::default(),
            snap_free_overrides: FastU32Map::default(),
            added_free_snaps: Vec::new(),
            removed_free_snaps: FastU32Set::default(),
            dirty_base_free_snaps: FastU32Set::default(),
            by_cost_cursor,
        }
    }

    #[inline]
    fn free_snapshot_count(&self) -> usize {
        self.base_free_snapshots.len() + self.added_free_snaps.len() - self.removed_free_snaps.len()
    }

    #[inline]
    fn is_base_free(&self, id: SnapshotId) -> bool {
        self.index.is_base_free(id, self.base_free_snapshots)
    }

    #[inline]
    fn is_base_free_and_not_removed(&self, id: SnapshotId) -> bool {
        self.is_base_free(id)
            && (self.removed_free_snaps.is_empty() || !self.removed_free_snaps.contains(&id))
    }

    #[inline]
    fn is_added_free(&self, id: SnapshotId) -> bool {
        !self.added_free_snaps.is_empty() && self.added_free_snaps.binary_search(&id).is_ok()
    }

    #[inline]
    fn is_free_snapshot(&self, id: SnapshotId) -> bool {
        self.is_base_free_and_not_removed(id) || self.is_added_free(id)
    }

    #[inline]
    fn backing(&self, page: u32) -> bool {
        if !self.backing_overrides.is_empty()
            && let Some(&v) = self.backing_overrides.get(&page)
        {
            return v;
        }
        self.index.backing[page as usize]
    }

    #[inline]
    fn refs(&self, page: u32) -> u32 {
        if !self.refs_overrides.is_empty()
            && let Some(&v) = self.refs_overrides.get(&page)
        {
            return v;
        }
        self.index.refs.as_deref().unwrap()[page as usize]
    }

    #[inline]
    fn snap_blocked(&self, snap: u32) -> u32 {
        if !self.snap_blocked_overrides.is_empty()
            && let Some(&v) = self.snap_blocked_overrides.get(&snap)
        {
            return v;
        }
        self.index.snap_blocked.as_deref().unwrap()[snap as usize]
    }

    #[inline]
    fn snap_free(&self, snap: u32) -> u32 {
        if !self.snap_free_overrides.is_empty()
            && let Some(&v) = self.snap_free_overrides.get(&snap)
        {
            return v;
        }
        self.index.snap_free.as_deref().unwrap()[snap as usize]
    }

    /// Single mutation funnel for page backing/ref state and derived per-snapshot
    /// `snap_free_overrides` / `snap_blocked_overrides`. Maintains the
    /// `dirty_base_free_snaps` contract for every affected live base-free snapshot.
    fn set_page_state(&mut self, page: u32, new_free: bool, new_refs: u32) {
        let old_free = self.backing(page);
        let old_refs = self.refs(page);
        if old_free == new_free && old_refs == new_refs {
            return;
        }
        if new_free != old_free {
            if new_free {
                self.available_pages += 1;
            } else {
                self.available_pages -= 1;
            }
            self.backing_overrides.insert(page, new_free);
        }
        if new_refs != old_refs {
            self.refs_overrides.insert(page, new_refs);
        }
        let old_blocked = !old_free && old_refs == 0;
        let new_blocked = !new_free && new_refs == 0;
        let free_delta = i32::from(new_free) - i32::from(old_free);
        let blocked_delta = i32::from(new_blocked) - i32::from(old_blocked);
        if free_delta != 0 || blocked_delta != 0 {
            let base_blocked = self.index.snap_blocked.as_deref().unwrap();
            let base_free = self.index.snap_free.as_deref().unwrap();
            for &s in self.alias.snapshots_for_page(page as usize) {
                if free_delta != 0 {
                    let entry = self
                        .snap_free_overrides
                        .entry(s)
                        .or_insert_with(|| base_free[s as usize]);
                    *entry = (*entry as i32 + free_delta) as u32;
                }
                if blocked_delta != 0 {
                    let entry = self
                        .snap_blocked_overrides
                        .entry(s)
                        .or_insert_with(|| base_blocked[s as usize]);
                    *entry = (*entry as i32 + blocked_delta) as u32;
                }
                if self.is_base_free_and_not_removed(SnapshotId(s)) {
                    self.dirty_base_free_snaps.insert(s);
                }
            }
        }
    }

    fn release_page(&mut self, page: PageId) {
        let p = page.0;
        if (p as usize) < self.index.backing.len() && !self.backing(p) {
            let r = self.refs(p);
            self.set_page_state(p, true, r);
        }
    }

    fn release_snapshot(&mut self, id: SnapshotId) {
        if self.removed_free_snaps.remove(&id) {
            self.by_cost_cursor = self.index.by_cost_cursor;
            if self.snap_free_overrides.contains_key(&id.0)
                || self.snap_blocked_overrides.contains_key(&id.0)
            {
                self.dirty_base_free_snaps.insert(id.0);
            }
        } else {
            debug_assert!(
                !self.is_base_free(id),
                "release_snapshot called on snapshot already free in base index"
            );
            if let Err(pos) = self.added_free_snaps.binary_search(&id) {
                self.added_free_snaps.insert(pos, id);
            }
        }
        if let Some(range) = self.ranges.get(id.0 as usize) {
            for page in range.clone() {
                let new_r = self.refs(page) - 1;
                let new_f = self.backing(page) || new_r == 0;
                self.set_page_state(page, new_f, new_r);
            }
        }
    }

    fn reserve_snapshot(&mut self, id: SnapshotId) {
        if let Ok(pos) = self.added_free_snaps.binary_search(&id) {
            self.added_free_snaps.remove(pos);
        } else {
            assert!(
                self.is_base_free(id) && self.removed_free_snaps.insert(id),
                "overlay snapshot reserved twice or not free"
            );
            if !self.dirty_base_free_snaps.is_empty() {
                self.dirty_base_free_snaps.remove(&id.0);
            }
            while self.by_cost_cursor < self.index.by_cost.len()
                && !self.is_free_snapshot(self.index.by_cost[self.by_cost_cursor].1)
            {
                self.by_cost_cursor += 1;
            }
        }
        if let Some(range) = self.ranges.get(id.0 as usize) {
            for page in range.clone() {
                let new_r = self.refs(page) + 1;
                self.set_page_state(page, false, new_r);
            }
        }
    }

    /// `O(count + |dirty|)` disjoint snapshot selection leveraging `index.by_cost`.
    ///
    /// Partition invariant (holds whenever `self.index.ranges_disjoint && self.index.summary_valid`):
    /// every currently free unblocked snapshot belongs to exactly one of:
    /// 1. Untouched base entries in `index.by_cost[by_cost_cursor..]` (neither removed nor in
    ///    `dirty_base_free_snaps`), visited in strictly ascending `(cost, id)` order;
    /// 2. `added_free_snaps` (strictly disjoint from base free snapshots);
    /// 3. `dirty_base_free_snaps` (base-free, not removed, and overridden in this overlay).
    #[cfg(debug_assertions)]
    fn debug_assert_dirty_base_free_invariants(&self) {
        for &s in self
            .snap_free_overrides
            .keys()
            .chain(self.snap_blocked_overrides.keys())
        {
            if self.is_base_free_and_not_removed(SnapshotId(s)) {
                debug_assert!(
                    self.dirty_base_free_snaps.contains(&s),
                    "dirty_base_free_snaps missing overridden live base-free snapshot {s}"
                );
            }
        }
        for &s in &self.dirty_base_free_snaps {
            debug_assert!(
                self.is_base_free_and_not_removed(SnapshotId(s)),
                "dirty_base_free_snaps contains non-live or non-base-free snapshot {s}"
            );
            debug_assert!(
                self.snap_free_overrides.contains_key(&s)
                    || self.snap_blocked_overrides.contains_key(&s),
                "dirty_base_free_snaps contains non-overridden snapshot {s}"
            );
        }
    }

    fn select_disjoint_by_cost(&self, budget: usize, count: usize) -> Option<Vec<SnapshotId>> {
        debug_assert!(self.index.ranges_disjoint && self.index.summary_valid);
        #[cfg(debug_assertions)]
        self.debug_assert_dirty_base_free_invariants();
        let by_cost = &self.index.by_cost[self.by_cost_cursor..];
        let has_removed = !self.removed_free_snaps.is_empty();
        let has_dirty = !self.dirty_base_free_snaps.is_empty();
        let has_added = !self.added_free_snaps.is_empty();

        if count == 1 {
            let mut best: Option<(usize, SnapshotId)> = None;
            for &(cost, id) in by_cost {
                if cost > budget {
                    break;
                }
                if (has_removed && self.removed_free_snaps.contains(&id))
                    || (has_dirty && self.dirty_base_free_snaps.contains(&id.0))
                {
                    continue;
                }
                best = Some((cost, id));
                break;
            }
            if has_added {
                for &id in &self.added_free_snaps {
                    if self.snap_blocked(id.0) == 0 {
                        let cost = self.snap_free(id.0) as usize;
                        if cost <= budget && best.is_none_or(|b| (cost, id) < b) {
                            best = Some((cost, id));
                        }
                    }
                }
            }
            if has_dirty {
                for &s in &self.dirty_base_free_snaps {
                    if self.snap_blocked(s) == 0 {
                        let cost = self.snap_free(s) as usize;
                        let id = SnapshotId(s);
                        if cost <= budget && best.is_none_or(|b| (cost, id) < b) {
                            best = Some((cost, id));
                        }
                    }
                }
            }
            return best.map(|(_, id)| vec![id]);
        }

        if count == 2 {
            let mut first: Option<(usize, SnapshotId)> = None;
            let mut second: Option<(usize, SnapshotId)> = None;
            for &(cost, id) in by_cost {
                if cost > budget {
                    break;
                }
                if (has_removed && self.removed_free_snaps.contains(&id))
                    || (has_dirty && self.dirty_base_free_snaps.contains(&id.0))
                {
                    continue;
                }
                if first.is_none() {
                    first = Some((cost, id));
                } else {
                    second = Some((cost, id));
                    break;
                }
            }
            let mut consider = |id: SnapshotId| {
                if self.snap_blocked(id.0) != 0 {
                    return;
                }
                let cost = self.snap_free(id.0) as usize;
                if cost > budget {
                    return;
                }
                let key = (cost, id);
                if first.is_none_or(|f| key < f) {
                    second = first;
                    first = Some(key);
                } else if second.is_none_or(|s| key < s) {
                    second = Some(key);
                }
            };
            if has_added {
                for &id in &self.added_free_snaps {
                    consider(id);
                }
            }
            if has_dirty {
                for &s in &self.dirty_base_free_snaps {
                    consider(SnapshotId(s));
                }
            }
            let ((c1, id1), (c2, id2)) = (first?, second?);
            if c1.saturating_add(c2) > budget {
                return None;
            }
            return Some(if id1 < id2 {
                vec![id1, id2]
            } else {
                vec![id2, id1]
            });
        }

        // count >= 3 on disjoint pool: collect at most `count` untouched base entries plus dirty/added.
        let mut candidates: Vec<(usize, SnapshotId)> = Vec::with_capacity(
            count + self.added_free_snaps.len() + self.dirty_base_free_snaps.len(),
        );
        let mut base_taken = 0usize;
        for &(cost, id) in by_cost {
            if cost > budget {
                break;
            }
            if (has_removed && self.removed_free_snaps.contains(&id))
                || (has_dirty && self.dirty_base_free_snaps.contains(&id.0))
            {
                continue;
            }
            candidates.push((cost, id));
            base_taken += 1;
            if base_taken == count {
                break;
            }
        }
        if has_added {
            for &id in &self.added_free_snaps {
                if self.snap_blocked(id.0) == 0 {
                    let cost = self.snap_free(id.0) as usize;
                    if cost <= budget {
                        candidates.push((cost, id));
                    }
                }
            }
        }
        if has_dirty {
            for &s in &self.dirty_base_free_snaps {
                if self.snap_blocked(s) == 0 {
                    let cost = self.snap_free(s) as usize;
                    if cost <= budget {
                        candidates.push((cost, SnapshotId(s)));
                    }
                }
            }
        }
        if candidates.len() < count {
            return None;
        }
        if candidates.len() > count {
            candidates.select_nth_unstable(count - 1);
        }
        let mut total = 0usize;
        let mut selected = Vec::with_capacity(count);
        for &(cost, id) in &candidates[..count] {
            total = total.saturating_add(cost);
            if total > budget {
                return None;
            }
            selected.push(id);
        }
        selected.sort_unstable();
        Some(selected)
    }

    /// Visits every currently-free snapshot in ascending `SnapshotId` order (intersected with
    /// `allowed` when provided).
    fn for_each_free_candidate(
        &self,
        allowed: Option<&BTreeSet<SnapshotId>>,
        mut f: impl FnMut(SnapshotId),
    ) {
        if let Some(allowed) = allowed {
            for &id in allowed {
                if self.is_free_snapshot(id) {
                    f(id);
                }
            }
            return;
        }
        let base = self.index.free_snaps_sorted.as_slice();
        if self.added_free_snaps.is_empty() {
            if self.removed_free_snaps.is_empty() {
                for &id in base {
                    f(id);
                }
            } else {
                for &id in base {
                    if !self.removed_free_snaps.contains(&id) {
                        f(id);
                    }
                }
            }
            return;
        }
        let mut base_it = base
            .iter()
            .copied()
            .filter(|id| {
                self.removed_free_snaps.is_empty() || !self.removed_free_snaps.contains(id)
            })
            .peekable();
        let mut add_it = self.added_free_snaps.iter().copied().peekable();
        loop {
            match (base_it.peek().copied(), add_it.peek().copied()) {
                (Some(b), Some(a)) => {
                    if b < a {
                        base_it.next();
                        f(b);
                    } else {
                        add_it.next();
                        f(a);
                    }
                }
                (Some(b), None) => {
                    base_it.next();
                    f(b);
                }
                (None, Some(a)) => {
                    add_it.next();
                    f(a);
                }
                (None, None) => break,
            }
        }
    }

    fn select_snapshots(
        &self,
        allowed: Option<&BTreeSet<SnapshotId>>,
        keep_pages: usize,
        count: usize,
    ) -> Option<Vec<SnapshotId>> {
        if self.available_pages < keep_pages {
            return None;
        }
        if count == 0 {
            return Some(Vec::new());
        }
        if self.free_snapshot_count() < count {
            return None;
        }
        if let Some(allowed) = allowed
            && allowed.len() < count
        {
            return None;
        }
        let budget = self.available_pages - keep_pages;

        if allowed.is_none() && self.index.ranges_disjoint && self.index.summary_valid {
            return self.select_disjoint_by_cost(budget, count);
        }

        if count == 1 {
            let mut best: Option<(usize, SnapshotId)> = None;
            self.for_each_free_candidate(allowed, |id| {
                if best.is_some_and(|(bc, _)| bc == 0) {
                    return;
                }
                if self.snap_blocked(id.0) != 0 {
                    return;
                }
                let cost = self.snap_free(id.0) as usize;
                if cost <= budget && best.is_none_or(|(bc, _)| cost < bc) {
                    best = Some((cost, id));
                }
            });
            return best.map(|(_, id)| vec![id]);
        }

        if count == 2 {
            let mut first: Option<(usize, SnapshotId)> = None;
            let mut second: Option<(usize, SnapshotId)> = None;
            self.for_each_free_candidate(allowed, |id| {
                if self.snap_blocked(id.0) != 0 {
                    return;
                }
                let key = (self.snap_free(id.0) as usize, id);
                if first.is_none_or(|f| key < f) {
                    second = first;
                    first = Some(key);
                } else if second.is_none_or(|s| key < s) {
                    second = Some(key);
                }
            });
            let ((c1, id1), (c2, id2)) = (first?, second?);
            let pair_cost = |a: SnapshotId, ca: usize, b: SnapshotId, cb: usize| -> usize {
                let ra = &self.ranges[a.0 as usize];
                let rb = &self.ranges[b.0 as usize];
                let lo = ra.start.max(rb.start);
                let hi = ra.end.min(rb.end);
                let shared = if lo < hi {
                    (lo..hi).filter(|&p| self.backing(p)).count()
                } else {
                    0
                };
                ca + cb - shared
            };
            let (a0, ca0, b0, cb0) = if id1 < id2 {
                (id1, c1, id2, c2)
            } else {
                (id2, c2, id1, c1)
            };
            let mut best: Option<(usize, SnapshotId, SnapshotId)> = None;
            let u0 = pair_cost(a0, ca0, b0, cb0);
            if u0 <= budget {
                best = Some((u0, a0, b0));
                if u0 == 0 {
                    return Some(vec![a0, b0]);
                }
            }
            if self.alias.ranges_disjoint {
                return best.map(|(_, a, b)| vec![a, b]);
            }
            if self.alias.has_overlap_csr() {
                self.for_each_free_candidate(allowed, |u| {
                    if best.is_some_and(|(bc, _, _)| bc == 0) {
                        return;
                    }
                    if self.snap_blocked(u.0) != 0 {
                        return;
                    }
                    let cost_u = self.snap_free(u.0) as usize;
                    if cost_u > budget || best.is_some_and(|(bc, _, _)| cost_u > bc) {
                        return;
                    }
                    for &v_raw in self.alias.overlaps_for_snap(u.0 as usize) {
                        if v_raw <= u.0 {
                            continue;
                        }
                        let v = SnapshotId(v_raw);
                        if !self.is_free_snapshot(v)
                            || allowed.is_some_and(|al| !al.contains(&v))
                            || self.snap_blocked(v.0) != 0
                        {
                            continue;
                        }
                        let cost_v = self.snap_free(v.0) as usize;
                        let lower = cost_u.max(cost_v);
                        if lower > budget
                            || best.is_some_and(|(bc, ba, bb)| (lower, u, v) >= (bc, ba, bb))
                        {
                            continue;
                        }
                        let union = pair_cost(u, cost_u, v, cost_v);
                        if union <= budget
                            && best.is_none_or(|(bc, ba, bb)| (union, u, v) < (bc, ba, bb))
                        {
                            best = Some((union, u, v));
                        }
                    }
                });
                return best.map(|(_, a, b)| vec![a, b]);
            }
            // Overlapping without overlap CSR: sweep unblocked free candidates by range.start.
            let mut unblocked: Vec<(SnapshotId, std::ops::Range<u32>, usize)> = Vec::new();
            self.for_each_free_candidate(allowed, |id| {
                if self.snap_blocked(id.0) == 0 {
                    let r = self.ranges[id.0 as usize].clone();
                    if r.start < r.end {
                        unblocked.push((id, r, self.snap_free(id.0) as usize));
                    }
                }
            });
            unblocked.sort_unstable_by_key(|(id, r, _)| (r.start, *id));
            for (pos, (id_u, range_u, cost_u)) in unblocked.iter().enumerate() {
                if *cost_u > budget || best.is_some_and(|(bc, _, _)| *cost_u > bc) {
                    continue;
                }
                for (id_v, range_v, cost_v) in &unblocked[pos + 1..] {
                    if range_v.start >= range_u.end {
                        break;
                    }
                    let (a, ca, b, cb) = if *id_u < *id_v {
                        (*id_u, *cost_u, *id_v, *cost_v)
                    } else {
                        (*id_v, *cost_v, *id_u, *cost_u)
                    };
                    let lower = ca.max(cb);
                    if lower > budget
                        || best.is_some_and(|(bc, ba, bb)| (lower, a, b) >= (bc, ba, bb))
                    {
                        continue;
                    }
                    let union = pair_cost(a, ca, b, cb);
                    if union <= budget
                        && best.is_none_or(|(bc, ba, bb)| (union, a, b) < (bc, ba, bb))
                    {
                        best = Some((union, a, b));
                    }
                }
                if best.is_some_and(|(bc, _, _)| bc == 0) {
                    break;
                }
            }
            return best.map(|(_, a, b)| vec![a, b]);
        }

        // count >= 3:
        if self.alias.ranges_disjoint {
            let mut candidates: Vec<(usize, SnapshotId)> = Vec::new();
            self.for_each_free_candidate(allowed, |id| {
                if self.snap_blocked(id.0) == 0 {
                    candidates.push((self.snap_free(id.0) as usize, id));
                }
            });
            if candidates.len() < count {
                return None;
            }
            candidates.select_nth_unstable(count - 1);
            let mut total = 0usize;
            let mut selected = Vec::with_capacity(count);
            for &(cost, id) in &candidates[..count] {
                total = total.saturating_add(cost);
                if total > budget {
                    return None;
                }
                selected.push(id);
            }
            selected.sort_unstable();
            return Some(selected);
        }

        // Overlapping count >= 3: greedy min-(open_cost, id) updating only CSR neighbors.
        let mut candidates: Vec<(SnapshotId, usize, bool)> = Vec::new();
        let mut snap_to_pos: FastU32Map<u32, usize> = FastU32Map::default();
        self.for_each_free_candidate(allowed, |id| {
            if self.snap_blocked(id.0) == 0 {
                let pos = candidates.len();
                snap_to_pos.insert(id.0, pos);
                candidates.push((id, self.snap_free(id.0) as usize, false));
            }
        });
        if candidates.len() < count {
            return None;
        }
        let mut selected = Vec::with_capacity(count);
        let mut excluded: FastU32Set<u32> = FastU32Set::default();
        let mut excluded_pages = 0usize;
        for _ in 0..count {
            let best_pos = candidates
                .iter()
                .enumerate()
                .filter(|(_, (_, _, picked))| !*picked)
                .min_by_key(|&(_, &(id, cost, _))| (cost, id))
                .map(|(pos, _)| pos)?;
            candidates[best_pos].2 = true;
            let id = candidates[best_pos].0;
            let range = &self.ranges[id.0 as usize];
            for page in range.clone() {
                if self.backing(page) && excluded.insert(page) {
                    excluded_pages += 1;
                    if excluded_pages > budget {
                        return None;
                    }
                    for &other in self.alias.snapshots_for_page(page as usize) {
                        if let Some(&opos) = snap_to_pos.get(&other) {
                            candidates[opos].1 -= 1;
                        }
                    }
                }
            }
            selected.push(id);
        }
        selected.sort_unstable();
        Some(selected)
    }
}

/// Zero-clone multi-victim quote simulation over sparse [`AliasOverlay`] and
/// [`crate::cache::EvictionOverlay`]. Exact parity with full `SnapshotQuotePool::clone()`
/// simulation for both single-victim and multi-victim quotes, without cloning
/// `PrefixCheckpointCache` or rescanning `O(pages)`.
#[allow(clippy::too_many_arguments)]
fn simulate_quote_overlay(
    alias_overlay: &mut AliasOverlay<'_>,
    eviction_overlay: &mut crate::cache::EvictionOverlay<'_>,
    catalog: Option<&crate::cache::EvictableCatalog>,
    rows: usize,
    keep_pages: usize,
    rank: crate::cache::RetentionRank,
    protected_token_budget: Option<u64>,
    allowed: Option<&BTreeSet<SnapshotId>>,
    already_checked_immediate: bool,
) -> Option<SnapshotQuote> {
    let mut victims = Vec::new();
    let mut remaining_budget = protected_token_budget;
    let mut check_now = !already_checked_immediate;
    let num_snaps = alias_overlay.ranges.len();
    let all_exclusive = alias_overlay.alias.all_snapshots_have_exclusive_page;
    let mut evictable_flags: Vec<bool> = Vec::new();
    let mut blocked_intervals: Vec<(u32, u32)> = Vec::new();
    loop {
        if check_now
            && let Some(snapshots) = alias_overlay.select_snapshots(allowed, keep_pages, rows)
        {
            return Some(SnapshotQuote {
                witness: snapshots.clone(),
                snapshots,
                victims,
                planned_rows: rows,
                keep_pages,
                rank,
                protected_token_budget,
            });
        }
        check_now = true;
        let page_pressure = alias_overlay.available_pages < keep_pages;
        let (id, spent) = if page_pressure && !all_exclusive {
            evictable_flags.clear();
            evictable_flags.resize(num_snaps, false);
            let evictable_count = eviction_overlay.for_each_evictable_snapshot(
                Some(rank),
                remaining_budget,
                |snap| {
                    if let Some(slot) = evictable_flags.get_mut(snap.0 as usize) {
                        *slot = true;
                    }
                },
            );
            if evictable_count == 0 {
                return None;
            }
            blocked_intervals.clear();
            for s in 0..num_snaps {
                if !evictable_flags[s] && !alias_overlay.is_free_snapshot(SnapshotId(s as u32)) {
                    let r = &alias_overlay.ranges[s];
                    if r.start < r.end {
                        blocked_intervals.push((r.start, r.end));
                    }
                }
            }
            coalesce_intervals(&mut blocked_intervals);
            let alias = alias_overlay.alias;
            let ranges = alias_overlay.ranges;
            eviction_overlay.select_victim(
                catalog,
                Some(rank),
                remaining_budget,
                crate::cache::PageReleaseMode::AliasedPredicate,
                |snap| {
                    let s = snap.0 as usize;
                    alias.snap_has_exclusive_page(s)
                        || ranges
                            .get(s)
                            .is_some_and(|r| range_has_unblocked_page(r, &blocked_intervals))
                },
            )?
        } else {
            let mode = if page_pressure {
                crate::cache::PageReleaseMode::AllSnapshots
            } else {
                crate::cache::PageReleaseMode::None
            };
            eviction_overlay.select_victim(
                catalog,
                Some(rank),
                remaining_budget,
                mode,
                |_| true,
            )?
        };
        if let Some(budget) = remaining_budget.as_mut() {
            *budget = budget.saturating_sub(spent);
        }
        let evicted = eviction_overlay.evict_immediate(id)?;
        victims.push(id);
        for slice in evicted.freed_page_slices {
            for &page in slice {
                alias_overlay.release_page(page);
            }
        }
        alias_overlay.release_snapshot(evicted.snapshot);
    }
}

/// Zero-clone multi-victim quote simulation for dedicated (non-aliased) snapshot pools.
#[allow(clippy::too_many_arguments)]
fn simulate_dedicated_quote_overlay(
    available_pages: &mut usize,
    base_free_snapshots: &BTreeSet<SnapshotId>,
    eviction_overlay: &mut crate::cache::EvictionOverlay<'_>,
    catalog: Option<&crate::cache::EvictableCatalog>,
    rows: usize,
    keep_pages: usize,
    rank: crate::cache::RetentionRank,
    protected_token_budget: Option<u64>,
    allowed: Option<&BTreeSet<SnapshotId>>,
) -> Option<SnapshotQuote> {
    let mut victims = Vec::new();
    let mut remaining_budget = protected_token_budget;
    let mut added_free: BTreeSet<SnapshotId> = BTreeSet::new();
    loop {
        if *available_pages >= keep_pages {
            let mut selected = Vec::with_capacity(rows);
            if rows == 0 {
                return Some(SnapshotQuote {
                    witness: Vec::new(),
                    snapshots: Vec::new(),
                    victims,
                    planned_rows: rows,
                    keep_pages,
                    rank,
                    protected_token_budget,
                });
            }
            let mut base_it = base_free_snapshots
                .iter()
                .copied()
                .filter(|id| allowed.is_none_or(|al| al.contains(id)))
                .peekable();
            let mut add_it = added_free
                .iter()
                .copied()
                .filter(|id| allowed.is_none_or(|al| al.contains(id)))
                .peekable();
            while selected.len() < rows {
                match (base_it.peek().copied(), add_it.peek().copied()) {
                    (Some(b), Some(a)) => {
                        if b < a {
                            base_it.next();
                            selected.push(b);
                        } else {
                            add_it.next();
                            selected.push(a);
                        }
                    }
                    (Some(b), None) => {
                        base_it.next();
                        selected.push(b);
                    }
                    (None, Some(a)) => {
                        add_it.next();
                        selected.push(a);
                    }
                    (None, None) => break,
                }
            }
            if selected.len() == rows {
                return Some(SnapshotQuote {
                    witness: selected.clone(),
                    snapshots: selected,
                    victims,
                    planned_rows: rows,
                    keep_pages,
                    rank,
                    protected_token_budget,
                });
            }
        }
        let mode = if *available_pages < keep_pages {
            crate::cache::PageReleaseMode::LeafOnly {
                skip_pinned_ancestors: rows == 0,
            }
        } else {
            crate::cache::PageReleaseMode::None
        };
        let (id, spent) = eviction_overlay.select_victim(
            catalog,
            Some(rank),
            remaining_budget,
            mode,
            |_| false,
        )?;
        if let Some(budget) = remaining_budget.as_mut() {
            *budget = budget.saturating_sub(spent);
        }
        let evicted = eviction_overlay.evict_immediate(id)?;
        victims.push(id);
        for slice in evicted.freed_page_slices {
            *available_pages += slice.len();
        }
        added_free.insert(evicted.snapshot);
    }
}

fn select_snapshots_with_available(
    backing: &[bool],
    available: usize,
    protected_refs: &[u32],
    ranges: &[std::ops::Range<u32>],
    candidates: &BTreeSet<SnapshotId>,
    keep_pages: usize,
    count: usize,
) -> Option<Vec<SnapshotId>> {
    if available < keep_pages {
        return None;
    }
    if count == 0 {
        return Some(Vec::new());
    }
    if candidates.len() < count {
        return None;
    }
    if ranges.is_empty() {
        return Some(candidates.iter().take(count).copied().collect());
    }
    let budget = available - keep_pages;
    let mut free = vec![0u32; backing.len() + 1];
    let mut blocked = vec![0u32; backing.len() + 1];
    // Aliases are contiguous ranges. Prefix sums count free pages and detect pages
    // occupied by KV rather than protected snapshot backing in constant time per range.
    for page in 0..backing.len() {
        #[cfg(test)]
        SNAPSHOT_PAGE_VISITS.set(SNAPSHOT_PAGE_VISITS.get() + 1);
        free[page + 1] = free[page] + u32::from(backing[page]);
        blocked[page + 1] = blocked[page] + u32::from(!backing[page] && protected_refs[page] == 0);
    }
    let span = |sum: &[u32], r: &std::ops::Range<u32>| {
        (sum[r.end as usize] - sum[r.start as usize]) as usize
    };
    let candidates: Vec<(SnapshotId, std::ops::Range<u32>, usize)> = candidates
        .iter()
        .filter_map(|&id| {
            let range = ranges.get(id.0 as usize).cloned().unwrap_or(0..0);
            (span(&blocked, &range) == 0).then(|| {
                let cost = span(&free, &range);
                (id, range, cost)
            })
        })
        .collect();
    select_from_candidates_with_prefix(backing, &free, &candidates, budget, count)
}

/// Populates `scratch` with a prefix sum of pages having zero non-evictable (blocked)
/// snapshot owners so `page_pressure_victim_priority` tests any candidate's snapshot span
/// in O(1) without allocating per victim or cloning `page_snapshot_refs`. Returns `false`
/// when every owned snapshot is either evictable or already retiring (zero pages are
/// blocked anywhere in the pool).
fn fill_freeable_page_prefix(
    scratch: &mut Vec<i32>,
    snapshot_pages: &[std::ops::Range<u32>],
    page_snapshot_refs: &[u32],
    total_owned_snapshots: usize,
    evictable_count: usize,
    evictable_snapshots: impl IntoIterator<Item = SnapshotId>,
    retiring_count: usize,
    retiring_snapshots: impl IntoIterator<Item = SnapshotId>,
) -> bool {
    if evictable_count.saturating_add(retiring_count) >= total_owned_snapshots {
        return false;
    }
    let num_pages = page_snapshot_refs.len();
    scratch.clear();
    scratch.resize(num_pages + 1, 0);
    for snapshot in evictable_snapshots.into_iter().chain(retiring_snapshots) {
        if let Some(range) = snapshot_pages.get(snapshot.0 as usize)
            && range.start < range.end
        {
            scratch[range.start as usize] += 1;
            scratch[range.end as usize] -= 1;
        }
    }
    let mut unblocked_refs = 0i32;
    let mut freeable_count = 0i32;
    for (page, &total_refs) in page_snapshot_refs.iter().enumerate() {
        unblocked_refs += scratch[page];
        scratch[page] = freeable_count;
        if total_refs as i32 <= unblocked_refs {
            freeable_count += 1;
        }
    }
    scratch[num_pages] = freeable_count;
    true
}

/// Under page pressure, prefer victims that can release at least one usable KV page
/// (leaf tail pages, or snapshot-backing pages not held by any non-evictable owner)
/// over rows whose entire backing span is blocked by non-evictable owners. Among
/// candidates with equal page-release potential, preserve tiered reuse protection
/// (probationary < linear/speculative < shared branch) and demand recency (`use_epoch`),
/// and within the same tier and epoch prefer role-preserving single-child compactions
/// that retain all KV pages.
fn page_pressure_victim_priority(
    snapshot_pages: &[std::ops::Range<u32>],
    freeable_prefix: Option<&[i32]>,
    node: &crate::cache::Checkpoint,
    role_preserving_compaction: bool,
) -> (bool, u8, u64, bool) {
    let can_free_page = (node.child_count() == 0 && !node.tail_pages().is_empty())
        || snapshot_pages
            .get(node.snapshot().0 as usize)
            .is_some_and(|range| {
                range.start < range.end
                    && freeable_prefix.is_none_or(|prefix| {
                        prefix[range.end as usize] - prefix[range.start as usize] > 0
                    })
            });
    (
        !can_free_page,
        node.protection_tier(),
        node.retention_rank().use_epoch,
        !role_preserving_compaction,
    )
}

impl RequestScheduler {
    pub fn share_snapshot_pages(&mut self, ranges: &[std::ops::Range<u32>]) -> Result<()> {
        if self.submitted != Fence(0)
            || self.slots.iter().any(|s| s.request.is_some())
            || ranges.len() != self.limits.snapshots as usize
            || ranges
                .iter()
                .any(|r| r.start > r.end || r.end > self.limits.pages)
        {
            return Err(
                "snapshot aliases must cover valid KV ids and be configured before admission"
                    .into(),
            );
        }
        self.snapshot_pages = ranges.to_vec();
        self.snapshot_alias_index = SnapshotAliasIndex::build(self.limits.pages as usize, ranges);
        Ok(())
    }

    fn scoped_evictable_catalog(&self) -> Option<std::sync::Arc<crate::cache::EvictableCatalog>> {
        if !self.cache.pending_retirement().is_empty() || self.cache.completed() != self.completed {
            return None;
        }
        let mut scope = self.checkpoint_selections.borrow_mut();
        let cache = scope.as_mut()?;
        let cat = cache
            .evictable_catalog
            .get_or_insert_with(|| std::sync::Arc::new(crate::cache::EvictableCatalog::build(&self.cache)));
        Some(std::sync::Arc::clone(cat))
    }

    pub(super) fn available_snapshot(&self, keep_pages: usize) -> Option<SnapshotId> {
        if self.snapshot_pages.is_empty() {
            return (self.free_pages.len() >= keep_pages)
                .then(|| self.free_snapshots.iter().next().copied())
                .flatten();
        }
        if let Some(id) = self
            .checkpoint_selections
            .borrow()
            .as_ref()
            .and_then(|cache| cache.readonly_snapshots.as_ref())
            .map(|idx| {
                idx.select(
                    &self.snapshot_pages,
                    &self.snapshot_alias_index,
                    &self.free_snapshots,
                    None,
                    self.free_pages.len(),
                    keep_pages,
                    1,
                )
                .and_then(|ids| ids.first().copied())
            })
        {
            return id;
        }
        let backing = self.free_backing();
        select_snapshots_with_available(
            &backing,
            self.free_pages.len(),
            &self.page_snapshot_refs,
            &self.snapshot_pages,
            &self.free_snapshots,
            keep_pages,
            1,
        )
        .and_then(|ids| ids.first().copied())
    }

    pub(super) fn reserve_snapshot_id(&mut self, id: SnapshotId) {
        assert!(self.free_snapshots.remove(&id));
        if let Some(range) = self.snapshot_pages.get(id.0 as usize) {
            for page in range.clone() {
                self.free_pages.remove(&PageId(page));
                if self.page_snapshot_refs[page as usize] == 0 {
                    self.stats.snapshot_backing_pages += 1;
                }
                self.page_snapshot_refs[page as usize] += 1;
            }
        }
    }

    pub(super) fn reserve_snapshot(&mut self, keep_pages: usize) -> Option<SnapshotId> {
        let id = self.available_snapshot(keep_pages)?;
        self.reserve_snapshot_id(id);
        Some(id)
    }

    #[cfg(test)]
    pub(super) fn quote_snapshots(
        &self,
        rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
    ) -> Option<SnapshotQuote> {
        self.quote_snapshots_with_budget(rows, keep_pages, rank, None)
    }

    #[cfg(test)]
    pub(super) fn quote_snapshots_with_budget(
        &self,
        rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
        protected_token_budget: Option<u64>,
    ) -> Option<SnapshotQuote> {
        self.quote_snapshots_preserving_with_budget(
            rows,
            rows,
            keep_pages,
            rank,
            protected_token_budget,
        )
    }

    #[cfg(test)]
    pub(super) fn quote_snapshots_preserving(
        &self,
        rows: usize,
        planned_rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
    ) -> Option<SnapshotQuote> {
        self.quote_snapshots_preserving_with_budget(rows, planned_rows, keep_pages, rank, None)
    }

    pub(super) fn snapshot_quote_pool(&self) -> SnapshotQuotePool<'_> {
        let aliased = !self.snapshot_pages.is_empty();
        let index = if aliased {
            let mut scope = self.checkpoint_selections.borrow_mut();
            if let Some(cache) = scope.as_mut() {
                let idx = cache.readonly_snapshots.get_or_insert_with(|| {
                    ReadonlySnapshotIndex::build(
                        self.free_backing(),
                        &self.page_snapshot_refs,
                        &self.snapshot_pages,
                        &self.snapshot_alias_index,
                        &self.free_snapshots,
                    )
                });
                Some(idx.clone())
            } else {
                drop(scope);
                Some(ReadonlySnapshotIndex::build(
                    self.free_backing(),
                    &self.page_snapshot_refs,
                    &self.snapshot_pages,
                    &self.snapshot_alias_index,
                    &self.free_snapshots,
                ))
            }
        } else {
            None
        };
        if let Some(idx) = index.as_ref()
            && self.snapshot_alias_index.has_page_csr()
            && idx.refs.is_some()
            && idx.snap_blocked.is_some()
            && idx.snap_free.is_some()
            && self.cache.pending_retirement().is_empty()
            && self.cache.completed() == self.completed
        {
            let catalog = self
                .checkpoint_selections
                .borrow()
                .as_ref()
                .and_then(|c| c.evictable_catalog.clone());
            let overlay = AliasOverlay::new(
                idx.clone(),
                &self.snapshot_alias_index,
                &self.snapshot_pages,
                &self.free_snapshots,
                self.free_pages.len(),
            );
            return SnapshotQuotePool {
                scheduler: self,
                fast_alias: Some(FastAliasQuotePool {
                    overlay,
                    eviction: crate::cache::EvictionOverlay::new(&self.cache),
                    catalog: std::cell::RefCell::new(catalog),
                }),
                cache: None,
                backing: None,
                index: None,
                available_pages: self.free_pages.len(),
                free_snapshots: BTreeSet::new(),
                refs: None,
            };
        }
        let backing = index.as_ref().map(|idx| (*idx.backing).clone());
        SnapshotQuotePool {
            scheduler: self,
            fast_alias: None,
            cache: None,
            backing,
            index,
            available_pages: self.free_pages.len(),
            free_snapshots: self.free_snapshots.clone(),
            refs: aliased.then(|| self.page_snapshot_refs.clone()),
        }
    }

    fn snapshot_quote_pool_for_simulation(
        &self,
        backing: Option<Vec<bool>>,
    ) -> SnapshotQuotePool<'_> {
        let aliased = !self.snapshot_pages.is_empty();
        SnapshotQuotePool {
            scheduler: self,
            fast_alias: None,
            cache: None,
            backing: aliased.then(|| backing.unwrap_or_else(|| self.free_backing())),
            index: None,
            available_pages: self.free_pages.len(),
            free_snapshots: self.free_snapshots.clone(),
            refs: aliased.then(|| self.page_snapshot_refs.clone()),
        }
    }

    /// Zero-eviction feasibility check: returns `true` iff `planned_rows` snapshots can be
    /// allocated strictly from currently free storage without evicting any cached checkpoint.
    pub(super) fn can_quote_free_snapshots_preserving(
        &self,
        rows: usize,
        planned_rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
        protected_token_budget: Option<u64>,
    ) -> bool {
        if rows > planned_rows {
            return false;
        }
        self.try_select_free_snapshots(planned_rows, keep_pages, rank, protected_token_budget, None)
            .is_some()
    }

    /// Zero-eviction variant of [`Self::quote_snapshots_preserving_with_budget`]: selects
    /// snapshots strictly from currently free storage (`victims.is_empty()`), returning `None`
    /// if any eviction would be required.
    pub(super) fn quote_free_snapshots_preserving(
        &self,
        rows: usize,
        planned_rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
        protected_token_budget: Option<u64>,
    ) -> Option<SnapshotQuote> {
        if rows > planned_rows {
            return None;
        }
        if rows == planned_rows {
            return self.try_select_free_snapshots(
                rows,
                keep_pages,
                rank,
                protected_token_budget,
                None,
            );
        }
        let future = self.try_select_free_snapshots(
            planned_rows,
            keep_pages,
            rank,
            protected_token_budget,
            None,
        )?;
        let candidates = future.snapshots.iter().copied().collect();
        let mut current = self.try_select_free_snapshots(
            rows,
            keep_pages,
            rank,
            protected_token_budget,
            Some(&candidates),
        )?;
        current.planned_rows = planned_rows;
        current.witness = future.snapshots;
        Some(current)
    }

    fn try_select_free_snapshots(
        &self,
        rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
        protected_token_budget: Option<u64>,
        allowed: Option<&BTreeSet<SnapshotId>>,
    ) -> Option<SnapshotQuote> {
        let keep_pages_eff = keep_pages.max(self.decode_growth_pages());
        if self.free_pages.len() < keep_pages_eff {
            return None;
        }
        let snapshots = if self.snapshot_pages.is_empty() {
            select_dedicated_snapshots(&self.free_snapshots, None, allowed, rows)?
        } else {
            let mut scope = self.checkpoint_selections.borrow_mut();
            if let Some(cache) = scope.as_mut() {
                let idx = cache.readonly_snapshots.get_or_insert_with(|| {
                    ReadonlySnapshotIndex::build(
                        self.free_backing(),
                        &self.page_snapshot_refs,
                        &self.snapshot_pages,
                        &self.snapshot_alias_index,
                        &self.free_snapshots,
                    )
                });
                idx.select(
                    &self.snapshot_pages,
                    &self.snapshot_alias_index,
                    &self.free_snapshots,
                    allowed,
                    self.free_pages.len(),
                    keep_pages_eff,
                    rows,
                )?
            } else {
                drop(scope);
                let idx = ReadonlySnapshotIndex::build(
                    self.free_backing(),
                    &self.page_snapshot_refs,
                    &self.snapshot_pages,
                    &self.snapshot_alias_index,
                    &self.free_snapshots,
                );
                idx.select(
                    &self.snapshot_pages,
                    &self.snapshot_alias_index,
                    &self.free_snapshots,
                    allowed,
                    self.free_pages.len(),
                    keep_pages_eff,
                    rows,
                )?
            }
        };
        Some(SnapshotQuote {
            witness: snapshots.clone(),
            snapshots,
            victims: Vec::new(),
            planned_rows: rows,
            keep_pages: keep_pages_eff,
            rank,
            protected_token_budget,
        })
    }

    /// Feasibility-only variant of [`Self::quote_snapshots_preserving_with_budget`].
    ///
    /// Because victim selection depends only on `(keep_pages, rank, protected_token_budget)`,
    /// any state where `planned_rows` snapshots fit simultaneously guarantees that `rows <= planned_rows`
    /// chosen from that same set also fit, so the second `Some(&candidates)` sub-quote is unnecessary
    /// when callers only need a boolean existence check.
    pub(super) fn can_quote_snapshots_preserving_with_budget(
        &self,
        rows: usize,
        planned_rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
        protected_token_budget: Option<u64>,
    ) -> bool {
        if rows > planned_rows {
            return false;
        }
        self.simulate_snapshot_quote(
            planned_rows,
            keep_pages,
            rank,
            protected_token_budget,
            None,
        )
        .is_some()
    }

    pub(super) fn quote_snapshots_preserving_with_budget(
        &self,
        rows: usize,
        planned_rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
        protected_token_budget: Option<u64>,
    ) -> Option<SnapshotQuote> {
        if rows > planned_rows {
            return None;
        }
        if !self.snapshot_pages.is_empty() && self.checkpoint_selections.borrow().is_none() {
            let mut local_index = None;
            return self.quote_snapshots_with_index(
                &mut local_index,
                rows,
                planned_rows,
                keep_pages,
                rank,
                protected_token_budget,
            );
        }
        if rows == planned_rows {
            return self.simulate_snapshot_quote(
                rows,
                keep_pages,
                rank,
                protected_token_budget,
                None,
            );
        }
        let future = self.simulate_snapshot_quote(
            planned_rows,
            keep_pages,
            rank,
            protected_token_budget,
            None,
        )?;
        let candidates = future.snapshots.iter().copied().collect();
        let mut current = self.simulate_snapshot_quote(
            rows,
            keep_pages,
            rank,
            protected_token_budget,
            Some(&candidates),
        )?;
        current.planned_rows = planned_rows;
        current.witness = future.snapshots;
        Some(current)
    }

    pub(super) fn quote_snapshots_with_index(
        &self,
        index: &mut Option<ReadonlySnapshotIndex>,
        rows: usize,
        planned_rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
        protected_token_budget: Option<u64>,
    ) -> Option<SnapshotQuote> {
        if rows > planned_rows {
            return None;
        }
        if !self.snapshot_pages.is_empty() && index.is_none() {
            *index = Some(ReadonlySnapshotIndex::build(
                self.free_backing(),
                &self.page_snapshot_refs,
                &self.snapshot_pages,
                &self.snapshot_alias_index,
                &self.free_snapshots,
            ));
        }
        if rows == planned_rows {
            return self.simulate_snapshot_quote_with_index(
                index.as_mut(),
                rows,
                keep_pages,
                rank,
                protected_token_budget,
                None,
            );
        }
        let future = self.simulate_snapshot_quote_with_index(
            index.as_mut(),
            planned_rows,
            keep_pages,
            rank,
            protected_token_budget,
            None,
        )?;
        let candidates = future.snapshots.iter().copied().collect();
        let mut current = self.simulate_snapshot_quote_with_index(
            index.as_mut(),
            rows,
            keep_pages,
            rank,
            protected_token_budget,
            Some(&candidates),
        )?;
        current.planned_rows = planned_rows;
        current.witness = future.snapshots;
        Some(current)
    }

    fn simulate_snapshot_quote(
        &self,
        rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
        protected_token_budget: Option<u64>,
        allowed: Option<&BTreeSet<SnapshotId>>,
    ) -> Option<SnapshotQuote> {
        let index: Option<ReadonlySnapshotIndex> = if !self.snapshot_pages.is_empty() {
            let mut scope = self.checkpoint_selections.borrow_mut();
            if let Some(cache) = scope.as_mut() {
                let idx = cache.readonly_snapshots.get_or_insert_with(|| {
                    ReadonlySnapshotIndex::build(
                        self.free_backing(),
                        &self.page_snapshot_refs,
                        &self.snapshot_pages,
                        &self.snapshot_alias_index,
                        &self.free_snapshots,
                    )
                });
                Some(idx.clone())
            } else {
                drop(scope);
                Some(ReadonlySnapshotIndex::build(
                    self.free_backing(),
                    &self.page_snapshot_refs,
                    &self.snapshot_pages,
                    &self.snapshot_alias_index,
                    &self.free_snapshots,
                ))
            }
        } else {
            None
        };
        // Fast immediate check before lazily materializing `EvictableCatalog` so unsaturated
        // workloads pay zero catalog construction cost.
        let keep_pages_eff = keep_pages.max(self.decode_growth_pages());
        if self.free_pages.len() >= keep_pages_eff {
            let immediate = if self.snapshot_pages.is_empty() {
                select_dedicated_snapshots(&self.free_snapshots, None, allowed, rows)
            } else if let Some(idx) = index.as_ref() {
                idx.select(
                    &self.snapshot_pages,
                    &self.snapshot_alias_index,
                    &self.free_snapshots,
                    allowed,
                    self.free_pages.len(),
                    keep_pages_eff,
                    rows,
                )
            } else {
                None
            };
            if let Some(snapshots) = immediate {
                return Some(SnapshotQuote {
                    witness: snapshots.clone(),
                    snapshots,
                    victims: Vec::new(),
                    planned_rows: rows,
                    keep_pages: keep_pages_eff,
                    rank,
                    protected_token_budget,
                });
            }
        }
        let catalog = self.scoped_evictable_catalog();
        match try_quote_readonly(
            self,
            &self.cache,
            None,
            index.as_ref(),
            catalog.as_deref(),
            self.free_pages.len(),
            &self.free_snapshots,
            None,
            rows,
            keep_pages,
            rank,
            protected_token_budget,
            allowed,
        ) {
            ReadonlyQuote::Resolved(quote) => return quote,
            ReadonlyQuote::NeedsSimulation => {}
        }
        self.snapshot_quote_pool_for_simulation(index.map(|idx| (*idx.backing).clone()))
            .simulate_quote_after_check(
                rows,
                keep_pages,
                rank,
                protected_token_budget,
                allowed,
                true,
            )
    }

    fn simulate_snapshot_quote_with_index(
        &self,
        mut index: Option<&mut ReadonlySnapshotIndex>,
        rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
        protected_token_budget: Option<u64>,
        allowed: Option<&BTreeSet<SnapshotId>>,
    ) -> Option<SnapshotQuote> {
        let keep_pages_eff = keep_pages.max(self.decode_growth_pages());
        if self.free_pages.len() >= keep_pages_eff {
            let immediate = if self.snapshot_pages.is_empty() {
                select_dedicated_snapshots(&self.free_snapshots, None, allowed, rows)
            } else if let Some(idx) = index.as_deref() {
                idx.select(
                    &self.snapshot_pages,
                    &self.snapshot_alias_index,
                    &self.free_snapshots,
                    allowed,
                    self.free_pages.len(),
                    keep_pages_eff,
                    rows,
                )
            } else {
                None
            };
            if let Some(snapshots) = immediate {
                return Some(SnapshotQuote {
                    witness: snapshots.clone(),
                    snapshots,
                    victims: Vec::new(),
                    planned_rows: rows,
                    keep_pages: keep_pages_eff,
                    rank,
                    protected_token_budget,
                });
            }
        }
        let catalog = self.scoped_evictable_catalog().or_else(|| {
            if !self.cache.pending_retirement().is_empty() || self.cache.completed() != self.completed
            {
                return None;
            }
            let idx = index.as_deref_mut()?;
            let cat = idx.commit_catalog.get_or_insert_with(|| {
                std::sync::Arc::new(crate::cache::EvictableCatalog::build(&self.cache))
            });
            Some(std::sync::Arc::clone(cat))
        });
        match try_quote_readonly(
            self,
            &self.cache,
            None,
            index.as_deref(),
            catalog.as_deref(),
            self.free_pages.len(),
            &self.free_snapshots,
            None,
            rows,
            keep_pages,
            rank,
            protected_token_budget,
            allowed,
        ) {
            ReadonlyQuote::Resolved(quote) => return quote,
            ReadonlyQuote::NeedsSimulation => {}
        }
        self.snapshot_quote_pool_for_simulation(index.map(|idx| (*idx.backing).clone()))
            .simulate_quote_after_check(
                rows,
                keep_pages,
                rank,
                protected_token_budget,
                allowed,
                true,
            )
    }

    /// `backing[page]` is true exactly where the free pool holds that id.
    fn free_backing(&self) -> Vec<bool> {
        let mut backing = vec![false; self.limits.pages as usize];
        self.free_pages.fill_backing(&mut backing);
        backing
    }

    #[cfg(test)]
    pub(super) fn apply_snapshot_quote(
        &mut self,
        quote: &SnapshotQuote,
    ) -> Result<Option<Vec<SnapshotId>>> {
        let mut index = None;
        self.apply_snapshot_quote_with_index(&mut index, quote)
    }

    pub(super) fn apply_snapshot_quote_with_index(
        &mut self,
        index: &mut Option<ReadonlySnapshotIndex>,
        quote: &SnapshotQuote,
    ) -> Result<Option<Vec<SnapshotId>>> {
        if self
            .quote_snapshots_with_index(
                index,
                quote.snapshots.len(),
                quote.planned_rows,
                quote.keep_pages,
                quote.rank,
                quote.protected_token_budget,
            )
            .as_ref()
            != Some(quote)
        {
            return Ok(None);
        }
        let mut report = EvictionReport::default();
        let mut catalog_demoted = false;
        let track_catalog = index
            .as_ref()
            .is_some_and(|idx| idx.commit_catalog.is_some());
        for &id in &quote.victims {
            let pre_info = if track_catalog && !catalog_demoted {
                self.cache.checkpoint(id).ok().map(|node| {
                    (
                        node.parent(),
                        node.only_child(),
                        node.is_protected(),
                        self.cache.reused_count(),
                    )
                })
            } else {
                None
            };
            let retired = self.cache.evict_checkpoint(id)?;
            if let Some((parent, heir, was_reused, reused_before)) = pre_info {
                let demoted =
                    self.cache.reused_count() + usize::from(was_reused) != reused_before;
                if demoted {
                    catalog_demoted = true;
                    if let Some(idx) = index.as_mut() {
                        idx.commit_catalog = None;
                    }
                } else if let Some(idx) = index.as_mut()
                    && let Some(cat) = idx.commit_catalog.as_mut()
                {
                    std::sync::Arc::make_mut(cat).record_committed_eviction(id, parent, heir);
                }
            }
            report.pages_scheduled += retired.pages.len();
            report.snapshots_scheduled += 1;
            report.retired.push(retired);
        }
        self.record_evictions(&report);
        self.stats.snapshot_evictions += report.retired.len() as u64;
        let update = self.cache.advance_completed(self.completed)?;
        let published = !update.published.is_empty();
        if published
            && let Some(idx) = index.as_mut()
        {
            idx.commit_catalog = None;
        }
        let reclaimed = !update.reusable.pages.is_empty() || !update.reusable.snapshots.is_empty();
        if let Some(idx) = index.as_mut()
            && !published
            && reclaimed
            && self.snapshot_alias_index.has_page_csr()
            && idx.refs.is_some()
            && idx.snap_blocked.is_some()
            && idx.snap_free.is_some()
        {
            idx.record_csr_reclaimed(
                &self.snapshot_alias_index,
                &self.snapshot_pages,
                &update.reusable.pages,
                &update.reusable.snapshots,
            );
        }
        self.apply_completion(update);
        for id in &quote.snapshots {
            self.reserve_snapshot_id(*id);
        }
        if let Some(idx) = index.as_mut() {
            if published {
                *index = None;
            } else if quote.victims.is_empty() && !reclaimed && idx.ranges_disjoint {
                idx.record_disjoint_reserved(
                    &self.snapshot_alias_index,
                    &self.snapshot_pages,
                    &self.free_snapshots,
                    &quote.snapshots,
                );
            } else if self.snapshot_alias_index.has_page_csr()
                && idx.refs.is_some()
                && idx.snap_blocked.is_some()
                && idx.snap_free.is_some()
            {
                idx.record_csr_reserved(
                    &self.snapshot_alias_index,
                    &self.snapshot_pages,
                    &quote.snapshots,
                );
            } else {
                *index = None;
            }
        }
        Ok(Some(quote.snapshots.clone()))
    }

    /// Atomically reserve an immediately usable snapshot row for early finish or
    /// preemption. Evictions use `immediate = true` and enforce the caller's
    /// retention rank and protected-anchor budget on a simulated cache clone so
    /// in-flight checkpoints and aliased KV backing never trigger fruitless evictions.
    pub(super) fn retain_snapshot(
        &mut self,
        rank: crate::cache::RetentionRank,
        protected_token_budget: Option<u64>,
    ) -> Result<Option<SnapshotId>> {
        if self.snapshot_pages.is_empty() {
            if let Some(id) = self.reserve_snapshot(0) {
                return Ok(Some(id));
            }
        }
        let mut quote_index = None;
        let Some(quote) =
            self.quote_snapshots_with_index(&mut quote_index, 1, 1, 0, rank, protected_token_budget)
        else {
            return Ok(None);
        };
        Ok(self
            .apply_snapshot_quote_with_index(&mut quote_index, &quote)?
            .and_then(|rows| rows.first().copied()))
    }

    /// Populate `scratch` with pages free now or once every retired owner and `extra`
    /// reaches its fence, together with the snapshots those owners release. Returns the
    /// exact count of `true` entries in `scratch.available`.
    fn fill_pending_backing(&self, extra: &Reclaimable, scratch: &mut ProjectionScratch) -> usize {
        self.fill_pending_backing_parts(
            extra,
            &mut scratch.available,
            &mut scratch.retiring_diff,
            &mut scratch.retiring_snapshots,
        )
    }

    fn fill_pending_backing_from_scratch_reclaimable(&self, scratch: &mut ProjectionScratch) -> usize {
        self.fill_pending_backing_parts(
            &scratch.reclaimable,
            &mut scratch.available,
            &mut scratch.retiring_diff,
            &mut scratch.retiring_snapshots,
        )
    }

    fn fill_pending_backing_parts(
        &self,
        extra: &Reclaimable,
        available: &mut Vec<bool>,
        retiring_diff: &mut Vec<i32>,
        retiring_snapshots: &mut Vec<SnapshotId>,
    ) -> usize {
        let num_pages = self.limits.pages as usize;
        available.clear();
        available.reserve_exact(num_pages);
        available.resize(num_pages, false);
        retiring_snapshots.clear();
        retiring_snapshots.extend_from_slice(&extra.snapshots);

        self.free_pages.fill_backing(available);
        let mut available_pages = self.free_pages.len();
        for &page in &extra.pages {
            let slot = &mut available[page.0 as usize];
            if !*slot {
                *slot = true;
                available_pages += 1;
            }
        }
        for retirement in self.cache.pending_retirement() {
            for &page in &retirement.pages {
                let slot = &mut available[page.0 as usize];
                if !*slot {
                    *slot = true;
                    available_pages += 1;
                }
            }
            retiring_snapshots.push(retirement.snapshot);
        }
        for retirement in &self.retired {
            for &page in &retirement.pages {
                let slot = &mut available[page.0 as usize];
                if !*slot {
                    *slot = true;
                    available_pages += 1;
                }
            }
            retiring_snapshots.extend(retirement.snapshots.iter().flatten().copied());
        }

        // Deduplicate retiring snapshots so duplicate ids in caller-supplied Reclaimable
        // inputs can never double-count retiring_refs or inflate candidate counts.
        // Precondition: every retiring snapshot id is currently reserved (disjoint from
        // self.free_snapshots and counted once in self.page_snapshot_refs).
        if retiring_snapshots.len() > 1 {
            retiring_snapshots.sort_unstable();
            retiring_snapshots.dedup();
        }
        debug_assert!(
            retiring_snapshots
                .iter()
                .all(|id| !self.free_snapshots.contains(id)),
            "retiring snapshot id must not also be in free_snapshots"
        );

        if !self.snapshot_pages.is_empty() && !retiring_snapshots.is_empty() {
            retiring_diff.clear();
            retiring_diff.reserve_exact(num_pages + 1);
            retiring_diff.resize(num_pages + 1, 0);
            for &snapshot in retiring_snapshots.iter() {
                if let Some(range) = self.snapshot_pages.get(snapshot.0 as usize)
                    && !range.is_empty()
                {
                    retiring_diff[range.start as usize] += 1;
                    retiring_diff[range.end as usize] -= 1;
                }
            }
            let mut retiring_refs = 0i32;
            for ((&diff, &total_refs), slot) in retiring_diff[..num_pages]
                .iter()
                .zip(&self.page_snapshot_refs)
                .zip(available.iter_mut())
            {
                retiring_refs += diff;
                debug_assert!(
                    retiring_refs >= 0 && retiring_refs as u32 <= total_refs,
                    "retiring_refs ({retiring_refs}) must stay within page_snapshot_refs ({total_refs})"
                );
                if retiring_refs > 0 && retiring_refs as u32 == total_refs && !*slot {
                    *slot = true;
                    available_pages += 1;
                }
            }
        }

        available_pages
    }

    /// Project free backing after every already-retired owner reaches its fence.
    pub(super) fn pending_page_count(&self) -> usize {
        if self.cache.pending_retirement().is_empty() && self.retired.is_empty() {
            return self.free_pages.len();
        }
        let mut scratch = self.projection_scratch.borrow_mut();
        self.fill_pending_backing(&Reclaimable::default(), &mut scratch)
    }

    pub(super) fn pending_resources(&self, pages: usize, snapshots: usize) -> bool {
        if self.cache.pending_retirement().is_empty() && self.retired.is_empty() {
            return false;
        }
        self.projected_fits_after(&Reclaimable::default(), pages, snapshots)
    }

    #[cfg(test)]
    pub(super) fn projection_scratch_available_capacity(&self) -> usize {
        self.projection_scratch.borrow().available.capacity()
    }

    #[cfg(any(test, debug_assertions))]
    pub(super) fn projected_fits_after_without_immediate_fast_path(
        &self,
        extra: &Reclaimable,
        pages: usize,
        snapshots: usize,
    ) -> bool {
        let mut scratch = self.projection_scratch.borrow_mut();
        let available_pages = self.fill_pending_backing(extra, &mut scratch);
        self.projected_fits_from_scratch(&mut scratch, available_pages, pages, snapshots, 0)
    }

    /// Probes whether current immediately free pages and free snapshots already
    /// satisfy `(pages, snapshots)` without reclaiming cache checkpoints,
    /// waiting for pending retirements, or touching `ProjectionScratch`.
    ///
    /// Because pending retirements and cache reclamation only add available pages
    /// and snapshot candidates (preserving or improving every candidate's net free
    /// page budget), returning `ImmediateFit::Fits` guarantees
    /// `projected_fits_after(extra, pages, snapshots)` is `true` for every valid
    /// `extra`. On an aliased `snapshots == 1` pool, the direct bitset scan is
    /// bounded by `IMMEDIATE_DIRECT_SCAN_BUDGET_PAGES` (one `PagePool` summary
    /// word = `4,096` pages); returning `ExhaustedNoFit` or
    /// `BudgetExceeded { checked_free }` allows zero-extra-supply callers to
    /// return `false` immediately or resume at candidate `checked_free` without
    /// revisiting already-rejected pages.
    pub(super) fn free_fits_immediately_status(
        &self,
        pages: usize,
        snapshots: usize,
    ) -> ImmediateFit {
        if self.free_pages.len() < pages {
            return ImmediateFit::ExhaustedNoFit;
        }
        if snapshots == 0 {
            return ImmediateFit::Fits;
        }
        if self.free_snapshots.len() < snapshots {
            return ImmediateFit::ExhaustedNoFit;
        }
        if self.snapshot_pages.is_empty() {
            return ImmediateFit::Fits;
        }
        if snapshots == 1 {
            let budget = self.free_pages.len() - pages;
            let mut direct_budget =
                (self.limits.pages as usize).min(IMMEDIATE_DIRECT_SCAN_BUDGET_PAGES);
            for (checked_free, &id) in self.free_snapshots.iter().enumerate() {
                let range = self
                    .snapshot_pages
                    .get(id.0 as usize)
                    .cloned()
                    .unwrap_or(0..0);
                if range.is_empty() {
                    return ImmediateFit::Fits;
                }
                let start = range.start as usize;
                let end = range.end as usize;
                let len = end - start;
                if len > direct_budget {
                    return ImmediateFit::BudgetExceeded { checked_free };
                }
                let mut free_in_range = 0usize;
                let mut rejected = false;
                for page in start..end {
                    direct_budget -= 1;
                    if self.free_pages.contains_raw(page) {
                        free_in_range += 1;
                        if free_in_range > budget {
                            rejected = true;
                            break;
                        }
                    } else if self.page_snapshot_refs[page] == 0 {
                        rejected = true;
                        break;
                    }
                }
                if !rejected {
                    return ImmediateFit::Fits;
                }
            }
            return ImmediateFit::ExhaustedNoFit;
        }
        ImmediateFit::BudgetExceeded { checked_free: 0 }
    }

    #[cfg(test)]
    pub(super) fn free_fits_immediately(&self, pages: usize, snapshots: usize) -> bool {
        matches!(
            self.free_fits_immediately_status(pages, snapshots),
            ImmediateFit::Fits
        )
    }

    /// Whether `pages` pages and `snapshots` snapshot ids are obtainable once every
    /// retired owner and `extra` reaches its fence, honouring snapshot aliases without
    /// cloning `page_snapshot_refs` or `free_snapshots` on the common paths.
    pub(super) fn projected_fits_after(
        &self,
        extra: &Reclaimable,
        pages: usize,
        snapshots: usize,
    ) -> bool {
        let immediate = self.free_fits_immediately_status(pages, snapshots);
        if matches!(immediate, ImmediateFit::Fits) {
            return true;
        }
        let no_extra_supply = extra.pages.is_empty()
            && extra.snapshots.is_empty()
            && self.cache.pending_retirement().is_empty()
            && self.retired.is_empty();
        let skip_free_snapshots = if no_extra_supply {
            match immediate {
                ImmediateFit::Fits => unreachable!(),
                ImmediateFit::ExhaustedNoFit => return false,
                ImmediateFit::BudgetExceeded { checked_free } => checked_free,
            }
        } else {
            0
        };
        let mut scratch = self.projection_scratch.borrow_mut();
        let available_pages = self.fill_pending_backing(extra, &mut scratch);
        self.projected_fits_from_scratch(
            &mut scratch,
            available_pages,
            pages,
            snapshots,
            skip_free_snapshots,
        )
    }

    /// Projection against pending/in-flight retirements only, used by callers
    /// that already proved `free_fits_immediately_status != Fits`.
    pub(super) fn projected_fits_after_retirements_only(
        &self,
        pages: usize,
        snapshots: usize,
    ) -> bool {
        let mut scratch = self.projection_scratch.borrow_mut();
        let available_pages = self.fill_pending_backing(&Reclaimable::default(), &mut scratch);
        self.projected_fits_from_scratch(&mut scratch, available_pages, pages, snapshots, 0)
    }

    /// Projection against `reclaimable_if_pinned(id)` plus any pending/in-flight
    /// retirements, reusing `ProjectionScratch::surviving_children` and
    /// `ProjectionScratch::reclaimable` without per-call heap allocations or
    /// redundant `free_fits_immediately` rescans.
    pub(super) fn projected_fits_after_reclaimable_if_pinned(
        &self,
        id: CheckpointId,
        pages: usize,
        snapshots: usize,
        immediate: ImmediateFit,
    ) -> bool {
        let mut scratch = self.projection_scratch.borrow_mut();
        let scratch = &mut *scratch;
        if self
            .cache
            .fill_reclaimable_if_pinned_with_scratch(
                id,
                &mut scratch.surviving_children,
                &mut scratch.reclaimable,
            )
            .is_err()
        {
            return false;
        }
        let no_extra_supply = scratch.reclaimable.pages.is_empty()
            && scratch.reclaimable.snapshots.is_empty()
            && self.cache.pending_retirement().is_empty()
            && self.retired.is_empty();
        let skip_free_snapshots = if no_extra_supply {
            match immediate {
                ImmediateFit::Fits => return true,
                ImmediateFit::ExhaustedNoFit => return false,
                ImmediateFit::BudgetExceeded { checked_free } => checked_free,
            }
        } else {
            0
        };
        let available_pages = self.fill_pending_backing_from_scratch_reclaimable(scratch);
        self.projected_fits_from_scratch(
            scratch,
            available_pages,
            pages,
            snapshots,
            skip_free_snapshots,
        )
    }

    fn projected_fits_from_scratch(
        &self,
        scratch: &mut ProjectionScratch,
        available_pages: usize,
        pages: usize,
        snapshots: usize,
        skip_free_snapshots: usize,
    ) -> bool {
        debug_assert!(
            skip_free_snapshots == 0
                || (available_pages == self.free_pages.len()
                    && scratch.retiring_snapshots.is_empty()),
            "skip_free_snapshots requires zero extra page/snapshot supply beyond self.free_pages"
        );
        if available_pages < pages {
            return false;
        }
        if snapshots == 0 {
            return true;
        }
        if self.free_snapshots.len() + scratch.retiring_snapshots.len() < snapshots {
            return false;
        }
        if self.snapshot_pages.is_empty() {
            // retiring_snapshots is deduplicated and disjoint from free_snapshots, so
            // free_snapshots.len() + retiring_snapshots.len() >= snapshots is exact.
            return true;
        }

        // Because retiring_snapshots is deduplicated and every retiring id is currently
        // reserved (0 <= retiring_refs[p] <= page_snapshot_refs[p]), fill_pending_backing
        // already marks scratch.available[p] = true whenever
        // retiring_refs[p] == page_snapshot_refs[p] > 0. For every remaining page where
        // !scratch.available[p], (page_snapshot_refs[p] - retiring_refs[p] == 0) is
        // identical to (page_snapshot_refs[p] == 0), so blocked-page tests can read
        // self.page_snapshot_refs directly without cloning or decrementing retiring ranges.
        if snapshots == 1 {
            #[cfg(test)]
            if skip_free_snapshots > 0 {
                IMMEDIATE_SKIPPED_FREE_SNAPSHOTS
                    .set(IMMEDIATE_SKIPPED_FREE_SNAPSHOTS.get() + skip_free_snapshots);
            }
            let budget = available_pages - pages;
            let mut candidates = self
                .free_snapshots
                .iter()
                .skip(skip_free_snapshots)
                .copied()
                .chain(scratch.retiring_snapshots.iter().copied());
            let mut direct_budget = scratch.available.len();
            let mut deferred: Option<SnapshotId> = None;
            for id in candidates.by_ref() {
                let range = self
                    .snapshot_pages
                    .get(id.0 as usize)
                    .cloned()
                    .unwrap_or(0..0);
                if range.is_empty() {
                    return true;
                }
                let start = range.start as usize;
                let end = range.end as usize;
                let len = end - start;
                if len > direct_budget {
                    deferred = Some(id);
                    break;
                }
                let mut free_in_range = 0usize;
                let mut rejected = false;
                for page in start..end {
                    direct_budget -= 1;
                    if scratch.available[page] {
                        free_in_range += 1;
                        if free_in_range > budget {
                            rejected = true;
                            break;
                        }
                    } else if self.page_snapshot_refs[page] == 0 {
                        rejected = true;
                        break;
                    }
                }
                if !rejected {
                    return true;
                }
            }
            let Some(first_deferred) = deferred else {
                return false;
            };
            #[cfg(test)]
            PROJECTION_PREFIX_FALLBACKS.set(PROJECTION_PREFIX_FALLBACKS.get() + 1);
            fill_projection_prefixes(
                &scratch.available,
                &self.page_snapshot_refs,
                &mut scratch.free_prefix,
                &mut scratch.blocked_prefix,
            );
            for id in std::iter::once(first_deferred).chain(candidates) {
                let range = self
                    .snapshot_pages
                    .get(id.0 as usize)
                    .cloned()
                    .unwrap_or(0..0);
                if range.is_empty() {
                    return true;
                }
                let start = range.start as usize;
                let end = range.end as usize;
                let blocked = scratch.blocked_prefix[end] - scratch.blocked_prefix[start];
                let cost = (scratch.free_prefix[end] - scratch.free_prefix[start]) as usize;
                if blocked == 0 && cost <= budget {
                    return true;
                }
            }
            return false;
        }

        // select_snapshots reads protected_refs only in `!backing[p] && protected_refs[p] == 0`,
        // so the same blocked-page equivalence holds for snapshots >= 2 as well.
        let mut candidates = self.free_snapshots.clone();
        candidates.extend(scratch.retiring_snapshots.iter().copied());
        select_snapshots(
            &scratch.available,
            &self.page_snapshot_refs,
            &self.snapshot_pages,
            &candidates,
            pages,
            snapshots,
        )
        .is_some()
    }

    /// Retire cache entries for mandatory execution resources, preferring victims that
    /// can release usable KV pages under page pressure (`need_pages > 0`) while preserving
    /// reuse protection, demand recency, direct vs inherited pins, retirement fences, and
    /// heir notices.
    #[cfg(test)]
    pub(super) fn evict_for_pressure(
        &mut self,
        need_pages: usize,
        need_snapshots: usize,
        backing_pressure: bool,
    ) -> EvictionReport {
        let mut prefix_state = None;
        self.evict_for_pressure_cached(
            need_pages,
            need_snapshots,
            backing_pressure,
            &mut prefix_state,
        )
    }

    /// Single-victim variant of `evict_for_pressure` that reuses `self.freeable_prefix_scratch`
    /// and caches whether the prefix sum remains valid across iterations of a caller's
    /// eviction loop (`None` = rebuild, `Some(false)` = zero blocked snapshots,
    /// `Some(true)` = `self.freeable_prefix_scratch` holds the current prefix).
    pub(super) fn evict_for_pressure_cached(
        &mut self,
        need_pages: usize,
        need_snapshots: usize,
        backing_pressure: bool,
        prefix_state: &mut Option<bool>,
    ) -> EvictionReport {
        let page_pressure = need_pages > 0 && backing_pressure;
        if !page_pressure {
            *prefix_state = None;
            return self.evict(EvictionTarget {
                pages: need_pages,
                snapshots: need_snapshots,
            });
        }
        let id = if self.snapshot_pages.is_empty() {
            *prefix_state = Some(false);
            let Some((id, _)) = self.cache.eviction_candidate_dedicated_page_pressure(
                None,
                false,
                None,
                need_snapshots == 0,
            ) else {
                return EvictionReport::default();
            };
            id
        } else {
            let has_prefix = if self.snapshot_alias_index.all_snapshots_have_exclusive_page {
                *prefix_state = Some(false);
                false
            } else {
                match *prefix_state {
                    Some(has_prefix) => has_prefix,
                    None => {
                        let evictable_count =
                            self.cache.evictable_snapshots(None, false, None).count();
                        if evictable_count == 0 {
                            return EvictionReport::default();
                        }
                        let retiring: BTreeSet<SnapshotId> = if self
                            .cache
                            .pending_retirement()
                            .is_empty()
                            && self.retired.is_empty()
                        {
                            BTreeSet::new()
                        } else {
                            self.cache
                                .pending_retirement()
                                .iter()
                                .map(|retirement| retirement.snapshot)
                                .chain(self.retired.iter().flat_map(|retirement| {
                                    retirement.snapshots.iter().flatten().copied()
                                }))
                                .collect()
                        };
                        let total_owned = (self.limits.snapshots as usize)
                            .saturating_sub(self.free_snapshots.len());
                        let scratch = self.freeable_prefix_scratch.get_mut();
                        let built = fill_freeable_page_prefix(
                            scratch,
                            &self.snapshot_pages,
                            &self.page_snapshot_refs,
                            total_owned,
                            evictable_count,
                            self.cache.evictable_snapshots(None, false, None),
                            retiring.len(),
                            retiring.iter().copied(),
                        );
                        *prefix_state = Some(built);
                        built
                    }
                }
            };
            let freeable_prefix =
                has_prefix.then_some(self.freeable_prefix_scratch.get_mut().as_slice());
            let Some((id, _)) = self.cache.eviction_candidate_with_priority(
                None,
                false,
                None,
                |node, role_preserving| {
                    page_pressure_victim_priority(
                        &self.snapshot_pages,
                        freeable_prefix,
                        node,
                        role_preserving,
                    )
                },
            ) else {
                return EvictionReport::default();
            };
            // Retiring a leaf whose parent drops from 2 -> 1 children can make the parent newly
            // evictable, shrinking the set of blocked snapshot owners.
            if self.cache.checkpoint(id).is_ok_and(|node| {
                node.child_count() == 0
                    && node
                        .parent()
                        .and_then(|parent| self.cache.checkpoint(parent).ok())
                        .is_some_and(|parent| parent.child_count() == 2)
            }) {
                *prefix_state = None;
            }
            id
        };
        let retired = self.cache.evict_checkpoint(id).unwrap();
        let mut report = EvictionReport::default();
        report.pages_scheduled += retired.pages.len();
        report.snapshots_scheduled += 1;
        report.retired.push(retired);
        self.record_evictions(&report);
        report
    }

    pub(super) fn release_snapshot(&mut self, id: SnapshotId) {
        assert!(self.free_snapshots.insert(id), "snapshot released twice");
        if let Some(range) = self.snapshot_pages.get(id.0 as usize) {
            for page in range.clone() {
                let count = &mut self.page_snapshot_refs[page as usize];
                *count = count.checked_sub(1).expect("snapshot alias ownership");
                if *count == 0 {
                    self.stats.snapshot_backing_pages -= 1;
                    assert!(self.free_pages.insert(PageId(page)));
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn capture_rank() -> crate::cache::RetentionRank {
        crate::cache::RetentionRank { use_epoch: 2, role: crate::cache::RetentionRole::Message, consumed_tokens: 2 }
    }

    #[test]
    fn snapshot_selection_minimizes_newly_excluded_pages_before_id() {
        let mut s = super::super::tests::scheduler(1, 4, 2);
        s.share_snapshot_pages(&[0..3, 2..3]).unwrap();
        assert_eq!(s.reserve_snapshot(1), Some(SnapshotId(1)));
        assert_eq!(s.free_page_count(), 3);
    }

    #[test]
    fn joint_snapshot_quote_checks_union_cost_without_evicting_impossible_pairs() {
        let mut s = super::super::tests::scheduler(1, 4, 2);
        s.share_snapshot_pages(&[0..3, 1..4]).unwrap();
        assert!(s.projected_fits_after(&Reclaimable::default(), 1, 1));
        assert!(!s.projected_fits_after(&Reclaimable::default(), 1, 2));
        assert!(s.quote_snapshots(2, 1, capture_rank()).is_none());
        assert_eq!(s.free_page_count(), 4);
        assert_eq!(s.free_snapshot_count(), 2);
    }

    #[test]
    fn impossible_quote_preserves_removable_checkpoints_and_aliases() {
        let mut s = super::super::tests::scheduler(1, 4, 2);
        s.share_snapshot_pages(&[0..2, 2..4]).unwrap();
        let a = s.reserve_snapshot(0).unwrap();
        let b = s.reserve_snapshot(0).unwrap();
        let mut history = PrefixHistory::new([9; 32]);
        history.append(&[1, 2], &[]).unwrap();
        let mut parent = None;
        for (endpoint, snapshot) in [(1, a), (2, b)] {
            parent = Some(s.cache.publish(&history, &Publication {
                parent, consumed_tokens: endpoint, tail_pages: Vec::new(),
                snapshot: StateSnapshot { id: snapshot, consumed_tokens: endpoint }, ready_after: Fence(0),
            }).unwrap().id());
        }
        assert!(s.quote_snapshots(2, 1, capture_rank()).is_none());
        assert_eq!(s.cache.stats().published_checkpoints, 2);
        assert_eq!(s.free_page_count(), 0);
        assert_eq!(s.stats().snapshot_backing_pages, 4);
    }

    #[test]
    fn large_future_capture_witness_reserves_only_the_immediate_pair() {
        let mut s = super::super::tests::scheduler(1, 64, 64);
        s.share_snapshot_pages(&(0..64).map(|page| page..page + 1).collect::<Vec<_>>()).unwrap();
        let quote = s.quote_snapshots_preserving(2, 20, 44, capture_rank()).unwrap();
        assert_eq!(quote.snapshots, [SnapshotId(0), SnapshotId(1)]);
        assert_eq!(quote.witness.len(), 20);
        assert_eq!(s.apply_snapshot_quote(&quote).unwrap(), Some(vec![SnapshotId(0), SnapshotId(1)]));
        assert_eq!(s.free_page_count(), 62);
        assert_eq!(s.free_snapshot_count(), 62);
    }

    #[test]
    fn future_capture_witness_does_not_evict_checkpoints_needed_only_by_future_rows() {
        let mut s = super::super::tests::scheduler(1, 4, 3);
        let snapshot = SnapshotId(2);
        s.reserve_snapshot_id(snapshot);
        let mut history = PrefixHistory::new([9; 32]);
        history.append(&[1], &[]).unwrap();
        let id = s.cache.publish(&history, &Publication {
            parent: None, consumed_tokens: 1, tail_pages: Vec::new(),
            snapshot: StateSnapshot { id: snapshot, consumed_tokens: 1 }, ready_after: Fence(0),
        }).unwrap().id();
        let quote = s.quote_snapshots_preserving(2, 3, 4, capture_rank()).unwrap();
        assert_eq!(quote.snapshots, [SnapshotId(0), SnapshotId(1)]);
        assert!(quote.victims.is_empty());
        s.apply_snapshot_quote(&quote).unwrap().unwrap();
        assert!(s.cache.checkpoint(id).is_ok());
        assert_eq!(s.stats().snapshot_evictions, 0);
    }

    #[test]
    fn future_capture_witness_is_revalidated_before_any_current_eviction() {
        let mut s = super::super::tests::scheduler(1, 4, 3);
        let snapshot = SnapshotId(2);
        s.reserve_snapshot_id(snapshot);
        let mut history = PrefixHistory::new([9; 32]);
        history.append(&[1], &[]).unwrap();
        let id = s.cache.publish(&history, &Publication {
            parent: None, consumed_tokens: 1, tail_pages: Vec::new(),
            snapshot: StateSnapshot { id: snapshot, consumed_tokens: 1 }, ready_after: Fence(0),
        }).unwrap().id();
        let quote = s.quote_snapshots_preserving(1, 3, 4, capture_rank()).unwrap();
        s.cache.pin(id).unwrap();
        assert!(s.apply_snapshot_quote(&quote).unwrap().is_none());
        assert_eq!(s.free_snapshot_count(), 2);
        assert!(s.cache.checkpoint(id).is_ok());
    }

    #[test]
    fn optional_quote_revalidates_live_decode_headroom_before_reserving_aliases() {
        let mut s = super::super::tests::scheduler(1, 4, 1);
        s.share_snapshot_pages(&[3..4]).unwrap();
        let mut admission = super::super::tests::spec(60, 400);
        admission.growable_output = true;
        let handle = s.admit(admission).unwrap();
        let quote = s.quote_snapshots(1, 0, capture_rank()).unwrap();
        let request = s.request_mut(handle).unwrap();
        request.phase = RequestPhase::Decode;
        request.scheduled_consumed = 191;
        assert!(s.apply_snapshot_quote(&quote).unwrap().is_none());
        assert_eq!(s.free_page_count(), 2);
        assert_eq!(s.free_snapshot_count(), 1);
        assert_eq!(s.stats().snapshot_backing_pages, 0);
    }

    #[test]
    fn joint_quote_reserves_overlapping_rows_and_rejects_stale_ownership() {
        let mut s = super::super::tests::scheduler(1, 4, 3);
        s.share_snapshot_pages(&[0..3, 2..3, 2..3]).unwrap();
        let quote = s.quote_snapshots(2, 3, capture_rank()).unwrap();
        assert_eq!(quote.snapshots, [SnapshotId(1), SnapshotId(2)]);
        assert_eq!(s.apply_snapshot_quote(&quote).unwrap().unwrap(), quote.snapshots);
        assert_eq!(s.free_page_count(), 3);
        assert!(s.apply_snapshot_quote(&quote).unwrap().is_none());
        s.release_snapshot(SnapshotId(1));
        assert_eq!(s.free_page_count(), 3);
        s.release_snapshot(SnapshotId(2));
        assert_eq!(s.free_page_count(), 4);
    }

    #[test]
    fn optional_quote_cannot_wait_for_gpu_reads_or_replace_higher_demand_rank() {
        for (use_epoch, fence) in [(1, Fence(3)), (3, Fence(0)), (1, Fence(0))] {
            let mut s = super::super::tests::scheduler(1, 4, 1);
            let snapshot = s.reserve_snapshot(0).unwrap();
            let mut history = PrefixHistory::new([9; 32]);
            history.append(&[1], &[]).unwrap();
            let id = s.cache.publish_with_retention(&history, &Publication {
                parent: None, consumed_tokens: 1, tail_pages: Vec::new(),
                snapshot: StateSnapshot { id: snapshot, consumed_tokens: 1 }, ready_after: Fence(0),
            }, crate::cache::RetentionRole::Endpoint, use_epoch).unwrap().id();
            s.cache.mark_used(id, fence).unwrap();
            let quote = s.quote_snapshots(1, 4, capture_rank());
            if use_epoch == 1 && fence == Fence(0) {
                let quote = quote.unwrap();
                assert!(s.cache.checkpoint(id).is_ok());
                s.cache.pin(id).unwrap();
                assert!(s.apply_snapshot_quote(&quote).unwrap().is_none());
                assert!(s.cache.checkpoint(id).is_ok());
                s.cache.unpin(id).unwrap();
                assert_eq!(s.apply_snapshot_quote(&quote).unwrap(), Some(vec![snapshot]));
                assert!(s.cache.checkpoint(id).is_err());
            } else {
                assert!(quote.is_none());
                assert!(s.cache.checkpoint(id).is_ok());
            }
        }
    }

    #[test]
    fn all_two_snapshot_alias_layouts_preserve_page_ownership_and_reservation_budget() {
        fn check(s: &RequestScheduler, ranges: &[std::ops::Range<u32>; 2], live: &[bool; 2]) {
            let refs: Vec<_> = (0..4)
                .map(|page| (0..2).filter(|&id| live[id] && ranges[id].contains(&page)).count())
                .collect();
            for (page, &count) in refs.iter().enumerate() {
                assert_eq!(s.page_snapshot_refs[page] as usize, count);
                assert_eq!(s.free_pages.contains(&PageId(page as u32)), count == 0);
            }
            assert_eq!(s.stats().snapshot_backing_pages as usize,
                refs.iter().filter(|&&count| count != 0).count());
            for (id, &allocated) in live.iter().enumerate() {
                assert_eq!(s.free_snapshots.contains(&SnapshotId(id as u32)), !allocated);
            }
        }

        fn reserve(s: &mut RequestScheduler, ranges: &[std::ops::Range<u32>; 2],
                   live: &mut [bool; 2], keep: usize) {
            let eligible: Vec<_> = (0..2).filter(|&id| {
                !live[id] && (0..4).filter(|page| {
                    !ranges[id].contains(page)
                        && !(0..2).any(|owner| live[owner] && ranges[owner].contains(page))
                }).count() >= keep
            }).collect();
            match s.reserve_snapshot(keep) {
                Some(id) => {
                    assert!(eligible.contains(&(id.0 as usize)));
                    live[id.0 as usize] = true;
                    assert!(s.free_page_count() >= keep);
                }
                None => assert!(eligible.is_empty()),
            }
            check(s, ranges, live);
        }

        let ranges: Vec<_> = (0..=4).flat_map(|start| (start..=4).map(move |end| start..end)).collect();
        for a in &ranges {
            for b in &ranges {
                let aliases = [a.clone(), b.clone()];
                for first_keep in 0..=5 {
                    for second_keep in 0..=5 {
                        for release_first in 0..2 {
                            let mut s = super::super::tests::scheduler(1, 4, 2);
                            s.share_snapshot_pages(&aliases).unwrap();
                            let mut live = [false; 2];
                            reserve(&mut s, &aliases, &mut live, first_keep);
                            reserve(&mut s, &aliases, &mut live, second_keep);
                            if live[release_first] {
                                s.release_snapshot(SnapshotId(release_first as u32));
                                live[release_first] = false;
                                check(&s, &aliases, &live);
                            }
                            reserve(&mut s, &aliases, &mut live, first_keep);
                            for id in [1 - release_first, release_first] {
                                if live[id] {
                                    s.release_snapshot(SnapshotId(id as u32));
                                    live[id] = false;
                                    check(&s, &aliases, &live);
                                }
                            }
                            assert_eq!(s.free_page_count(), 4);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn snapshots_in_execution_alignment_padding_do_not_exclude_pages() {
        let mut s = super::super::tests::scheduler(1, 16, 1);
        s.share_snapshot_pages(&[0..0]).unwrap();
        let snapshot = s.reserve_snapshot(16).unwrap();
        assert_eq!(s.free_page_count(), 16);
        assert_eq!(s.stats().snapshot_backing_pages, 0);
        s.release_snapshot(snapshot);
        assert_eq!(s.free_page_count(), 16);
    }

    #[test]
    fn overlapping_snapshot_aliases_release_pages_only_after_the_last_owner() {
        let mut s = super::super::tests::scheduler(2, 16, 2);
        s.share_snapshot_pages(&[8..12, 10..14]).unwrap();
        let a = s.reserve_snapshot(0).unwrap();
        let b = s.reserve_snapshot(0).unwrap();
        assert_eq!(s.free_page_count(), 10);
        assert_eq!(s.stats().snapshot_backing_pages, 6);
        s.release_snapshot(a);
        assert_eq!(s.free_page_count(), 12);
        assert_eq!(s.stats().snapshot_backing_pages, 4);
        assert!(!s.free_pages.contains(&PageId(10)));
        s.release_snapshot(b);
        assert_eq!(s.free_page_count(), 16);
        assert_eq!(s.stats().snapshot_backing_pages, 0);
    }

    #[test]
    fn request_page_reservations_exclude_snapshot_aliases() {
        let mut s = super::super::tests::scheduler(2, 16, 2);
        s.share_snapshot_pages(&[0..8, 8..16]).unwrap();
        let handle = s.admit(super::super::tests::spec(64 * 12, 1)).unwrap();
        assert_eq!(s.free_snapshot_count(), 2);
        assert!(s.reserve_snapshot(0).is_none());
        s.cancel(handle).unwrap();
        assert!(s.reserve_snapshot(8).is_some());
        assert!(s.reserve_snapshot(1).is_none());
    }

    #[test]
    fn cancellation_keeps_snapshot_backing_until_the_last_gpu_fence() {
        let mut s = super::super::tests::scheduler(1, 16, 1);
        s.share_snapshot_pages(&[8..16]).unwrap();
        let handle = s.admit(super::super::tests::spec(64, 1)).unwrap();
        let snapshot = s.reserve_snapshot(0).unwrap();
        s.request_mut(handle).unwrap().terminal_snapshot = Some(snapshot);
        let step = s.plan().unwrap();
        s.commit(&step, Fence(1)).unwrap();
        s.cancel(handle).unwrap();
        assert_eq!(s.stats().snapshot_backing_pages, 8);
        assert!(s.reserve_snapshot(0).is_none());
        s.complete(
            Fence(1),
            &vec![CompletionRecord::default(); REQUEST_LANES],
            Default::default(),
        )
        .unwrap();
        assert_eq!(s.stats().snapshot_backing_pages, 0);
        assert_eq!(s.free_page_count(), 16);
        assert_eq!(s.free_snapshot_count(), 1);
    }
    #[test]
    fn page_pressure_compacts_aliases_with_free_snapshot_ids_and_preserves_fences() {
        for delayed in [false, true] {
            let mut s = super::super::tests::scheduler(2, 16, 4);
            s.share_snapshot_pages(&[8..12, 10..14, 0..0, 0..0])
                .unwrap();
            let mut history = PrefixHistory::new([9; 32]);
            history.append(&(0..128).collect::<Vec<_>>(), &[]).unwrap();
            let (a, b) = (SnapshotId(0), SnapshotId(1));
            s.reserve_snapshot_id(a);
            s.reserve_snapshot_id(b);
            let mut parent = None;
            for (endpoint, page, snapshot) in [(64, 0, a), (128, 1, b)] {
                s.free_pages.remove(&PageId(page));
                parent = Some(
                    s.cache
                        .publish(
                            &history,
                            &Publication {
                                parent,
                                consumed_tokens: endpoint,
                                tail_pages: vec![PageId(page)],
                                snapshot: StateSnapshot {
                                    id: snapshot,
                                    consumed_tokens: endpoint,
                                },
                                ready_after: Fence(0),
                            },
                        )
                        .unwrap()
                        .id(),
                );
            }
            let child = parent.unwrap();
            s.cache.pin(child).unwrap();
            if delayed {
                s.cache.mark_used(child, Fence(7)).unwrap();
            }
            let held = std::mem::take(&mut s.free_pages);
            assert_eq!(s.free_snapshot_count(), 2);
            let mut admission = super::super::tests::spec(64, 1);
            admission.prompt.fill(99);
            let result = s.admit(admission);
            if delayed {
                assert!(result.is_err());
                assert_eq!(s.free_page_count(), 0);
                assert_eq!(s.pending_page_count(), 2);
                assert_eq!(s.stats().snapshot_backing_pages, 6);
                let update = s.cache.advance_completed(Fence(7)).unwrap();
                s.apply_completion(update);
            } else {
                s.cancel(result.unwrap()).unwrap();
            }
            assert_eq!(s.free_page_count(), 2);
            assert_eq!(s.stats().snapshot_backing_pages, 4);
            assert_eq!(s.page_snapshot_refs[10], 1);
            assert_eq!(s.cache.page_chain(child).unwrap(), [PageId(0), PageId(1)]);
            s.free_pages.extend(held);
        }
    }

    #[test]
    fn decoder_growth_waits_for_pending_alias_reclamation() {
        let mut s = super::super::tests::scheduler(1, 16, 4);
        s.share_snapshot_pages(&[8..12, 10..14, 0..0, 0..0])
            .unwrap();
        let mut spec = super::super::tests::spec(60, 400);
        spec.growable_output = true;
        let handle = s.admit(spec).unwrap();
        let request = s.request_mut(handle).unwrap();
        request.phase = RequestPhase::Decode;
        request.scheduled_consumed = 127;
        let mut history = PrefixHistory::new([9; 32]);
        history.append(&vec![7; 128], &[]).unwrap();
        let (a, b) = (SnapshotId(0), SnapshotId(1));
        s.reserve_snapshot_id(a);
        s.reserve_snapshot_id(b);
        let mut parent = None;
        for (endpoint, page, snapshot) in [(64, 2, a), (128, 3, b)] {
            s.free_pages.remove(&PageId(page));
            parent = Some(
                s.cache
                    .publish(
                        &history,
                        &Publication {
                            parent,
                            consumed_tokens: endpoint,
                            tail_pages: vec![PageId(page)],
                            snapshot: StateSnapshot {
                                id: snapshot,
                                consumed_tokens: endpoint,
                            },
                            ready_after: Fence(0),
                        },
                    )
                    .unwrap()
                    .id(),
            );
        }
        let child = parent.unwrap();
        s.cache.pin(child).unwrap();
        s.cache.mark_used(child, Fence(7)).unwrap();
        let held = std::mem::take(&mut s.free_pages);
        s.refill_reservations().unwrap();
        assert_eq!(s.stats().preemptions, 0);
        assert!(!s.fits_next_rounds(s.request(handle).unwrap()));
        assert_eq!(s.free_page_count(), 0);
        assert_eq!(s.pending_page_count(), 2);
        let update = s.cache.advance_completed(Fence(7)).unwrap();
        s.apply_completion(update);
        s.refill_reservations().unwrap();
        assert!(s.fits_next_rounds(s.request(handle).unwrap()));
        assert_eq!(s.stats().preemptions, 0);
        s.free_pages.extend(held);
    }

    // ------------------------------------------------------------ quote parity
    //
    // Independent implementations of the selection and quote rules, written in the direct
    // form: clone the free-page set, ask it about every page id, and enumerate candidate
    // subsets. The tests below compare the scheduler's results against these, because
    // `apply_snapshot_quote` re-quotes a stored quote and compares it, so agreement with
    // the selection rule is a runtime contract, not only a test convenience.

    fn reference_select(
        backing: &[bool],
        protected_refs: &[u32],
        ranges: &[std::ops::Range<u32>],
        candidates: &BTreeSet<SnapshotId>,
        keep_pages: usize,
        count: usize,
    ) -> Option<Vec<SnapshotId>> {
        let available = backing.iter().filter(|free| **free).count();
        if available < keep_pages {
            return None;
        }
        if count == 0 {
            return Some(Vec::new());
        }
        let candidates: Vec<_> = candidates
            .iter()
            .copied()
            .filter_map(|id| {
                let mut cost = Vec::new();
                if let Some(range) = ranges.get(id.0 as usize) {
                    for page in range.clone() {
                        if backing[page as usize] {
                            cost.push(page as usize);
                        } else if protected_refs[page as usize] == 0 {
                            return None;
                        }
                    }
                }
                Some((id, cost))
            })
            .collect();
        if count > 2 {
            let mut selected = BTreeSet::<SnapshotId>::new();
            let mut excluded = BTreeSet::<usize>::new();
            for _ in 0..count {
                let (id, pages) = candidates
                    .iter()
                    .filter(|(id, _)| !selected.contains(id))
                    .min_by_key(|(id, pages)| {
                        (
                            pages
                                .iter()
                                .filter(|page| !excluded.contains(*page))
                                .count(),
                            *id,
                        )
                    })?;
                excluded.extend(pages);
                if excluded.len() > available - keep_pages {
                    return None;
                }
                selected.insert(*id);
            }
            return Some(selected.into_iter().collect());
        }
        fn choose(
            candidates: &[(SnapshotId, Vec<usize>)],
            start: usize,
            count: usize,
            selected: &mut Vec<SnapshotId>,
            excluded: &BTreeSet<usize>,
            budget: usize,
            best: &mut Option<(usize, Vec<SnapshotId>)>,
        ) {
            if excluded.len() > budget {
                return;
            }
            if best.as_ref().is_some_and(|best| best.0 == 0) {
                return;
            }
            if count == 0 {
                let candidate = (excluded.len(), selected.clone());
                if best.as_ref().is_none_or(|best| candidate < *best) {
                    *best = Some(candidate);
                }
                return;
            }
            if candidates.len().saturating_sub(start) < count {
                return;
            }
            for index in start..=candidates.len() - count {
                let (id, pages) = &candidates[index];
                let mut union = excluded.clone();
                union.extend(pages);
                if best.as_ref().is_some_and(|best| union.len() > best.0) {
                    continue;
                }
                selected.push(*id);
                choose(
                    candidates,
                    index + 1,
                    count - 1,
                    selected,
                    &union,
                    budget,
                    best,
                );
                selected.pop();
            }
        }
        let mut best = None;
        choose(
            &candidates,
            0,
            count,
            &mut Vec::new(),
            &BTreeSet::new(),
            available - keep_pages,
            &mut best,
        );
        best.map(|(_, selected)| selected)
    }

    fn reference_simulate(
        s: &RequestScheduler,
        rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
        allowed: Option<&BTreeSet<SnapshotId>>,
    ) -> Option<SnapshotQuote> {
        let keep_pages = keep_pages.max(s.decode_growth_pages());
        let mut cache = s.cache.clone();
        let mut free_pages = s.free_pages.clone();
        let mut free_snapshots = s.free_snapshots.clone();
        let mut refs = s.page_snapshot_refs.clone();
        let mut victims = Vec::new();
        loop {
            let backing: Vec<_> = (0..s.limits.pages)
                .map(|page| free_pages.contains(&PageId(page)))
                .collect();
            let candidates =
                allowed.map(|allowed| free_snapshots.intersection(allowed).copied().collect());
            let active_candidates = candidates.as_ref().unwrap_or(&free_snapshots);
            if let Some(snapshots) = reference_select(
                &backing,
                &refs,
                &s.snapshot_pages,
                active_candidates,
                keep_pages,
                rows,
            ) {
                return Some(SnapshotQuote {
                    witness: snapshots.clone(),
                    snapshots,
                    victims,
                    planned_rows: rows,
                    keep_pages,
                    rank,
                    protected_token_budget: None,
                });
            }
            let page_pressure = free_pages.len() < keep_pages;
            let id = if page_pressure {
                if s.snapshot_pages.is_empty() {
                    // Independent raw-node oracle for dedicated page pressure: scans
                    // `cache.checkpoints()` directly without calling production eviction
                    // candidate helpers. Under pure page pressure (`rows == 0`), pinned
                    // single-child ancestors cannot free KV pages while descendants stay
                    // pinned and are excluded; when snapshot rows are also needed
                    // (`rows > 0`), compacting a pinned ancestor still frees a snapshot.
                    cache
                        .checkpoints()
                        .filter(|node| {
                            node.ready()
                                && node.retire_after() <= cache.completed()
                                && node.retention_rank() <= rank
                                && ((node.pin_count() == 0 && node.child_count() == 0)
                                    || (node.direct_pin_count() == 0
                                        && node.child_count() == 1
                                        && (rows > 0 || node.pin_count() == 0)))
                        })
                        .min_by_key(|node| {
                            let can_free_page =
                                node.child_count() == 0 && !node.tail_pages().is_empty();
                            let role_preserving = node.child_count() != 0
                                && (node.role() == crate::cache::RetentionRole::Endpoint
                                    || node
                                        .only_child()
                                        .and_then(|child_id| cache.checkpoint(child_id).ok())
                                        .is_some_and(|child| child.role() >= node.role()));
                            (
                                !can_free_page,
                                node.protection_tier(),
                                node.retention_rank().use_epoch,
                                !role_preserving,
                                node.protection_tier(),
                                node.retention_rank(),
                                node.id(),
                            )
                        })?
                        .id()
                } else {
                    let evictable: BTreeSet<SnapshotId> = cache
                        .evictable_snapshots(Some(rank), true, None)
                        .collect();
                    if evictable.is_empty() {
                        return None;
                    }
                    // Count non-evictable (blocked) snapshot owners directly per page
                    // without calling production prefix or victim-priority helpers.
                    let mut blocked_owners = vec![0usize; s.limits.pages as usize];
                    for snap_idx in 0..s.limits.snapshots {
                        let snap = SnapshotId(snap_idx);
                        if free_snapshots.contains(&snap) || evictable.contains(&snap) {
                            continue;
                        }
                        if let Some(range) = s.snapshot_pages.get(snap_idx as usize) {
                            for page in range.clone() {
                                blocked_owners[page as usize] += 1;
                            }
                        }
                    }
                    cache
                        .eviction_candidate_with_priority(
                            Some(rank),
                            true,
                            None,
                            |node, role_preserving| {
                                let can_free_page = (node.child_count() == 0
                                    && !node.tail_pages().is_empty())
                                    || s.snapshot_pages
                                        .get(node.snapshot().0 as usize)
                                        .is_some_and(|range| {
                                            (range.start..range.end)
                                                .any(|page| blocked_owners[page as usize] == 0)
                                        });
                                (
                                    !can_free_page,
                                    node.protection_tier(),
                                    node.retention_rank().use_epoch,
                                    !role_preserving,
                                )
                            },
                        )?
                        .0
                }
            } else {
                cache.eviction_candidate(Some(rank), true)?
            };
            cache.evict_checkpoint(id).ok()?;
            victims.push(id);
            let reusable = cache.advance_completed(s.completed).ok()?.reusable;
            free_pages.extend(reusable.pages);
            for snapshot in reusable.snapshots {
                free_snapshots.insert(snapshot);
                if let Some(range) = s.snapshot_pages.get(snapshot.0 as usize) {
                    for page in range.clone() {
                        refs[page as usize] -= 1;
                        if refs[page as usize] == 0 {
                            free_pages.insert(PageId(page));
                        }
                    }
                }
            }
        }
    }

    fn reference_quote_preserving(
        s: &RequestScheduler,
        rows: usize,
        planned_rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
    ) -> Option<SnapshotQuote> {
        if rows > planned_rows {
            return None;
        }
        if rows == planned_rows {
            return reference_simulate(s, rows, keep_pages, rank, None);
        }
        let future = reference_simulate(s, planned_rows, keep_pages, rank, None)?;
        let candidates = future.snapshots.iter().copied().collect();
        let mut current = reference_simulate(s, rows, keep_pages, rank, Some(&candidates))?;
        current.planned_rows = planned_rows;
        current.witness = future.snapshots;
        Some(current)
    }

    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state >> 33
    }

    /// Every quote must match the reference implementation, including states with an empty
    /// free set, a full cache, and fragmented free pages, and including quotes that evict.
    #[test]
    fn snapshot_quote_matches_reference() {
        let rng = &mut 0x5eed_1234_9abc_def0u64;
        let (mut quoted, mut evicted, mut compared) = (0u32, 0u32, 0u32);
        for case in 0..120 {
            let pages = if case % 3 == 0 { 4_096u32 } else { 256 };
            let snapshots = if case % 3 == 0 { 32u32 } else { 6 };
            let mut s = super::super::tests::scheduler(1, pages, snapshots);
            let aliases: Vec<_> = (0..snapshots)
                .map(|_| {
                    let start = (lcg(rng) % u64::from(pages)) as u32;
                    let width = (lcg(rng) % 40) as u32;
                    start..(start + width).min(pages)
                })
                .collect();
            s.share_snapshot_pages(&aliases).unwrap();
            let mut history = PrefixHistory::new([9; 32]);
            history
                .append(&(0..512u32).collect::<Vec<_>>(), &[])
                .unwrap();
            let mut parent = None;
            for step in 0..(lcg(rng) % 4) {
                let free: Vec<_> = s.free_snapshots.iter().copied().collect();
                if free.is_empty() {
                    break;
                }
                let pick = free[(lcg(rng) as usize) % free.len()];
                s.reserve_snapshot_id(pick);
                let endpoint = (step + 1) * 64;
                parent = Some(
                    s.cache
                        .publish(
                            &history,
                            &Publication {
                                parent,
                                consumed_tokens: endpoint,
                                tail_pages: vec![PageId(step as u32 % pages)],
                                snapshot: StateSnapshot {
                                    id: pick,
                                    consumed_tokens: endpoint,
                                },
                                ready_after: Fence(0),
                            },
                        )
                        .unwrap()
                        .id(),
                );
            }
            let taken: Vec<PageId> = s
                .free_pages
                .iter()
                .filter(|_| lcg(rng) % 7 == 0)
                .collect();
            for page in &taken {
                s.free_pages.remove(page);
            }
            for _ in 0..(lcg(rng) % 8) {
                let page = PageId((lcg(rng) % u64::from(pages)) as u32);
                s.free_pages.insert(page);
            }
            if case % 11 == 0 {
                s.free_pages.clear();
            }
            if case % 13 == 0 {
                s.free_snapshots.clear();
                s.free_pages.clear();
            }
            for rows in 0..=4usize {
                for planned in [rows, rows + 1] {
                    for keep in [0usize, 1, 4] {
                        let rank = crate::cache::RetentionRank {
                            use_epoch: 3,
                            role: crate::cache::RetentionRole::Message,
                            consumed_tokens: 64,
                        };
                        let actual = s.quote_snapshots_preserving(rows, planned, keep, rank);
                        let reference = reference_quote_preserving(&s, rows, planned, keep, rank);
                        assert_eq!(
                            actual, reference,
                            "case {case} rows {rows} planned {planned} keep {keep}"
                        );
                        compared += 1;
                        if let Some(quote) = &actual {
                            quoted += 1;
                            evicted += u32::from(!quote.victims.is_empty());
                        }
                    }
                }
            }
        }
        println!(
            "SNAPSHOT_QUOTE_PARITY compared={compared} quoted={quoted} with_victims={evicted}"
        );
        assert!(
            quoted > compared / 10,
            "too few successful quotes to prove equality"
        );
        assert!(evicted > 0, "no state exercised the eviction path");
    }

    /// The selection paths alone, on random pools, against the enumerating reference.
    #[test]
    fn snapshot_selection_matches_reference() {
        let rng = &mut 0xfeed_0bad_c0de_0001u64;
        let (mut compared, mut picked) = (0u32, 0u32);
        for case in 0..300 {
            let pages = 1 + (lcg(rng) % 300) as usize;
            let snapshots = 1 + (lcg(rng) % 12) as usize;
            let backing: Vec<bool> = (0..pages).map(|_| lcg(rng) % 3 != 0).collect();
            let refs: Vec<u32> = (0..pages).map(|_| (lcg(rng) % 3) as u32).collect();
            let ranges: Vec<std::ops::Range<u32>> = (0..snapshots)
                .map(|_| {
                    let start = (lcg(rng) % pages as u64) as u32;
                    start..(start + (lcg(rng) % 40) as u32).min(pages as u32)
                })
                .collect();
            let candidates: BTreeSet<SnapshotId> = (0..snapshots)
                .filter(|_| lcg(rng) % 4 != 0)
                .map(|id| SnapshotId(id as u32))
                .collect();
            for count in 0..=4usize {
                for keep in [0usize, 1, 7, pages] {
                    let actual =
                        select_snapshots(&backing, &refs, &ranges, &candidates, keep, count);
                    let reference =
                        reference_select(&backing, &refs, &ranges, &candidates, keep, count);
                    assert_eq!(actual, reference, "case {case} count {count} keep {keep}");
                    compared += 1;
                    picked += u32::from(actual.as_ref().is_some_and(|ids| !ids.is_empty()));
                }
            }
        }
        println!("SNAPSHOT_SELECT_PARITY compared={compared} picked={picked}");
        assert!(picked > compared / 20);
    }

    /// Two rows on pools where candidates' alias windows overlap heavily.
    #[test]
    fn two_row_selection_matches_reference() {
        let rng = &mut 0x00d2_c0de_1234_5678u64;
        let (mut compared, mut picked) = (0u32, 0u32);
        for case in 0..30 {
            let pages = 200 + (lcg(rng) % 800) as usize;
            let snapshots = 40 + (lcg(rng) % 160) as usize;
            let backing: Vec<bool> = (0..pages).map(|_| lcg(rng) % 4 != 0).collect();
            let refs: Vec<u32> = (0..pages).map(|_| (lcg(rng) % 2) as u32).collect();
            let stride = 1 + (lcg(rng) % 12) as u32;
            let ranges: Vec<std::ops::Range<u32>> = (0..snapshots)
                .map(|row| {
                    let start = (row as u32 * stride) % pages as u32;
                    start..(start + 8 + (lcg(rng) % 24) as u32).min(pages as u32)
                })
                .collect();
            let candidates: BTreeSet<SnapshotId> = (0..snapshots)
                .filter(|_| lcg(rng) % 5 != 0)
                .map(|id| SnapshotId(id as u32))
                .collect();
            for keep in [0usize, 1, 40, 200, pages] {
                let actual = select_snapshots(&backing, &refs, &ranges, &candidates, keep, 2);
                let reference = reference_select(&backing, &refs, &ranges, &candidates, keep, 2);
                assert_eq!(actual, reference, "case {case} keep {keep}");
                compared += 1;
                picked += u32::from(actual.is_some());
            }
        }
        println!("SNAPSHOT_TWO_ROW_PARITY compared={compared} picked={picked}");
        assert!(
            picked > compared / 4,
            "too few two-row selections to prove equality"
        );
    }

    #[test]
    fn overlapping_snapshot_selection_matches_reference() {
        let rng = &mut 0x51ec_7100_abc0_1234u64;
        let mut compared = 0;
        for case in 0..500 {
            let pages = (lcg(rng) % 25) as usize;
            let snapshots = (lcg(rng) % 10) as usize;
            let backing: Vec<bool> = (0..pages)
                .map(|_| lcg(rng) % 3 != 0 || case % 3 == 0)
                .collect();
            let refs: Vec<u32> = (0..pages).map(|_| (lcg(rng) % 3) as u32).collect();
            let ranges: Vec<_> = (0..snapshots)
                .map(|_| {
                    let start = (lcg(rng) % (pages + 1) as u64) as u32;
                    let end = (lcg(rng) % (pages + 1) as u64) as u32;
                    start.min(end)..start.max(end)
                })
                .collect();
            // Missing ranges represent rows with no shared page backing.
            let candidates: BTreeSet<_> = (0..snapshots + case % 3)
                .filter(|_| lcg(rng) % 4 != 0)
                .map(|id| SnapshotId(id as u32))
                .collect();
            for count in 0..=5 {
                for keep in 0..=pages + 1 {
                    assert_eq!(
                        select_snapshots(&backing, &refs, &ranges, &candidates, keep, count),
                        reference_select(&backing, &refs, &ranges, &candidates, keep, count),
                        "case {case} count {count} keep {keep}"
                    );
                    compared += 1;
                }
            }
        }
        println!("OVERLAPPING_SNAPSHOT_PARITY compared={compared}");
    }

    #[test]
    fn nested_snapshot_selection_bounds_page_visits() {
        const PAGES: usize = 256;
        const ALIASES: usize = 128;
        let backing = vec![true; PAGES];
        let refs = vec![0; PAGES];
        let ranges: Vec<_> = (0..ALIASES).map(|id| id as u32..PAGES as u32).collect();
        let candidates = (0..ALIASES).map(|id| SnapshotId(id as u32)).collect();
        for count in [2, 4] {
            SNAPSHOT_PAGE_VISITS.set(0);
            let selected = select_snapshots(&backing, &refs, &ranges, &candidates, 0, count);
            let visits = SNAPSHOT_PAGE_VISITS.get();
            let expected = (ALIASES - count..ALIASES)
                .map(|id| SnapshotId(id as u32))
                .collect();
            assert_eq!(selected, Some(expected));
            // One prefix scan, then at most one selected range and one pool scan per
            // greedy row. Page work must not grow with the sum of pairwise overlaps.
            let bound = PAGES * (1 + 2 * count);
            println!("NESTED_SNAPSHOT_WORK count={count} visits={visits} bound={bound}");
            assert!(
                visits <= bound,
                "count {count}: {visits} page visits exceed {bound}"
            );
        }
    }

    #[test]
    fn large_overlapping_alias_pool_selects_lowest_ids() {
        const ALIASES: u32 = 65_537;
        const PAGES: u32 = 65_536;
        let backing = vec![true; PAGES as usize];
        let refs = vec![0; PAGES as usize];
        let ranges = vec![0..PAGES; ALIASES as usize];
        let candidates = (0..ALIASES).map(SnapshotId).collect();
        assert!(u64::from(ALIASES) * u64::from(PAGES) > u64::from(u32::MAX));
        assert_eq!(
            select_snapshots(&backing, &refs, &ranges, &candidates, 0, 2),
            Some(vec![SnapshotId(0), SnapshotId(1)])
        );
    }

    #[test]
    fn two_row_selection_scales_to_large_snapshot_pools() {
        const SNAPSHOTS: u32 = 250_000;
        const PAGES: u32 = SNAPSHOTS * 8;
        let backing = vec![true; PAGES as usize];
        let refs = vec![0u32; PAGES as usize];
        let ranges: Vec<_> = (0..SNAPSHOTS)
            .map(|row| {
                let start = row * 8;
                start..(start + 12).min(PAGES)
            })
            .collect();
        let candidates: BTreeSet<_> = (0..SNAPSHOTS).map(SnapshotId).collect();
        let selected = select_snapshots(&backing, &refs, &ranges, &candidates, 0, 2);
        // The tail pair (249_998, 249_999) spans 16 pages (249_998*8..250_000*8),
        // beating every interior 12-page adjacent pair (union 20).
        assert_eq!(
            selected,
            Some(vec![SnapshotId(SNAPSHOTS - 2), SnapshotId(SNAPSHOTS - 1)])
        );
    }

    #[test]
    fn two_row_selection_matches_exhaustive_pair_search_on_large_pool() {
        const SNAPSHOTS: usize = 1_024;
        const PAGES: usize = 8_192;
        let rng = &mut 0x9e37_79b9_7f4a_7c15u64;
        for case in 0..4 {
            let backing: Vec<bool> = (0..PAGES).map(|_| lcg(rng) % 5 != 0).collect();
            let refs: Vec<u32> = (0..PAGES).map(|_| (lcg(rng) % 2) as u32).collect();
            let ranges: Vec<std::ops::Range<u32>> = (0..SNAPSHOTS)
                .map(|row| {
                    if case == 1 && row == 512 {
                        // Single empty (padding-backed) alias alongside non-empty intervals.
                        return 0..0;
                    }
                    let start = (row as u32 * 8) % PAGES as u32;
                    let width = match case {
                        // Disjoint equal-stride intervals with cost ties.
                        0 => 4,
                        // Mixed widths with partial neighbor overlaps.
                        1 => 4 + (lcg(rng) % 16) as u32,
                        // Scattered intervals that create non-adjacent overlaps.
                        _ => 2 + (lcg(rng) % 24) as u32,
                    };
                    let base = if case >= 2 {
                        (lcg(rng) % PAGES as u64) as u32
                    } else {
                        start
                    };
                    base..(base + width).min(PAGES as u32)
                })
                .collect();
            let candidates: BTreeSet<SnapshotId> = (0..SNAPSHOTS)
                .filter(|_| lcg(rng) % 10 != 0)
                .map(|id| SnapshotId(id as u32))
                .collect();
            let available = backing.iter().filter(|free| **free).count();
            let mut free = vec![0u32; PAGES + 1];
            let mut blocked = vec![0u32; PAGES + 1];
            for page in 0..PAGES {
                free[page + 1] = free[page] + u32::from(backing[page]);
                blocked[page + 1] =
                    blocked[page] + u32::from(!backing[page] && refs[page] == 0);
            }
            let eligible: Vec<(SnapshotId, std::ops::Range<u32>, usize)> = candidates
                .iter()
                .filter_map(|&id| {
                    let r = ranges[id.0 as usize].clone();
                    let blk = blocked[r.end as usize] - blocked[r.start as usize];
                    (blk == 0).then(|| {
                        let cost = (free[r.end as usize] - free[r.start as usize]) as usize;
                        (id, r, cost)
                    })
                })
                .collect();
            for keep in [0usize, available.saturating_sub(12), available] {
                let budget = available.saturating_sub(keep);
                let mut expected: Option<(usize, SnapshotId, SnapshotId)> = None;
                for a in 0..eligible.len() {
                    let (id_a, range_a, cost_a) = &eligible[a];
                    for b in a + 1..eligible.len() {
                        let (id_b, range_b, cost_b) = &eligible[b];
                        let (lo, hi) = (
                            range_a.start.max(range_b.start),
                            range_a.end.min(range_b.end),
                        );
                        let shared = if lo < hi {
                            (free[hi as usize] - free[lo as usize]) as usize
                        } else {
                            0
                        };
                        let union = cost_a + cost_b - shared;
                        if union <= budget
                            && expected.is_none_or(|best| (union, *id_a, *id_b) < best)
                        {
                            expected = Some((union, *id_a, *id_b));
                        }
                    }
                }
                let expected = expected.map(|(_, a, b)| vec![a, b]);
                let actual = select_snapshots(&backing, &refs, &ranges, &candidates, keep, 2);
                assert_eq!(actual, expected, "case {case} keep {keep}");
            }
        }
    }

    /// Cache benchmark fixture: 202,183 pages of 128 KV tokens and 2,457 snapshot rows.
    /// Aliases use contiguous windows with a 32-page overlap between neighbours,
    /// matching the layout shape constructed by `Layout`.
    const FIXTURE_PAGES: u32 = 202_183;
    const FIXTURE_SNAPSHOTS: u32 = 2_457;

    fn fixture_scheduler() -> RequestScheduler {
        let mut scheduler = RequestScheduler::new(
            [7; 32],
            SchedulerLimits {
                request_slots: 16,
                max_active: 1,
                max_sequence_tokens: 1_048_576,
                prefill_chunk_size: 8192,
                pages: FIXTURE_PAGES,
                snapshots: FIXTURE_SNAPSHOTS,
            },
            SchedulerCapabilities {
                completion_token_capacity: 16,
                vocabulary: 248_320,
                page_tokens: 128,
                vision: crate::model::VisionCapabilities {
                    feature_slots: 4,
                    features_per_request: 16384,
                    max_images: 4,
                    patches_per_feature: 4,
                    patch_capacities: vec![256, 1024, 4096, 16384],
                },
                draft_pages_per_request: 1,
                completion_inputs: vec![],
                speculative_allocations: vec![],
                packed_prefill_query_limits: vec![],
                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        scheduler
            .measured_graph_durations(&super::super::tests::duration_graphs(1))
            .unwrap();
        let stride = FIXTURE_PAGES / FIXTURE_SNAPSHOTS;
        let aliases: Vec<_> = (0..FIXTURE_SNAPSHOTS)
            .map(|row| {
                let start = row * stride;
                start..(start + stride + 32).min(FIXTURE_PAGES)
            })
            .collect();
        scheduler.share_snapshot_pages(&aliases).unwrap();
        scheduler
    }

    /// Time quote and admission operations at the 202,183-page, 2,457-row fixture.
    /// Report medians of five optimized samples and one timed reference call per operation.
    /// Run explicitly in release mode with output enabled:
    /// `cargo test -p flare-helios --release --lib -- --ignored --nocapture snapshot_quote_cost`
    #[test]
    #[ignore = "measures cost; run explicitly in release"]
    fn snapshot_quote_cost_at_production_geometry() {
        let mut scheduler = fixture_scheduler();
        scheduler.reserve_snapshot(0).expect("anchor snapshot");
        assert_eq!(scheduler.free_page_count() + 114, FIXTURE_PAGES as usize);
        let rank = crate::cache::RetentionRank {
            use_epoch: 3,
            role: crate::cache::RetentionRole::Anchor,
            consumed_tokens: 16_213,
        };
        let rounds = 5;
        let median = |mut samples: Vec<std::time::Duration>| {
            samples.sort_unstable();
            samples[samples.len() / 2]
        };
        let mut clones = Vec::new();
        let mut scans = Vec::new();
        let mut single = Vec::new();
        let mut pair = Vec::new();
        let mut triple = Vec::new();
        let mut available = Vec::new();
        for _ in 0..rounds {
            let start = std::time::Instant::now();
            let copy = scheduler.free_pages.clone();
            clones.push(start.elapsed());
            std::hint::black_box(copy);

            let start = std::time::Instant::now();
            let backing: Vec<_> = (0..scheduler.limits.pages)
                .map(|page| scheduler.free_pages.contains(&PageId(page)))
                .collect();
            scans.push(start.elapsed());
            std::hint::black_box(backing);

            let start = std::time::Instant::now();
            let quote = scheduler.quote_snapshots_preserving(1, 1, 0, rank);
            single.push(start.elapsed());
            assert!(quote.is_some());

            let start = std::time::Instant::now();
            let quote = scheduler.quote_snapshots_preserving(1, 2, 0, rank);
            pair.push(start.elapsed());
            assert!(quote.is_some());

            let start = std::time::Instant::now();
            let quote = scheduler.quote_snapshots_preserving(1, 3, 0, rank);
            triple.push(start.elapsed());
            assert!(quote.is_some());

            let start = std::time::Instant::now();
            let id = scheduler.available_snapshot(0);
            available.push(start.elapsed());
            assert!(id.is_some());
        }
        let us = |duration: std::time::Duration| duration.as_secs_f64() * 1e6;
        println!(
            "SNAPSHOT_QUOTE_COST pages={} snapshots={} free_pages={}\n\
             free_pages.clone   median {:9.1} us\n\
             full backing scan  median {:9.1} us\n\
             quote rows=1/1     median {:9.1} us\n\
             quote rows=1/2     median {:9.1} us\n\
             quote rows=1/3     median {:9.1} us\n\
             available_snapshot median {:9.1} us",
            scheduler.limits.pages,
            scheduler.limits.snapshots,
            scheduler.free_page_count(),
            us(median(clones)),
            us(median(scans)),
            us(median(single)),
            us(median(pair)),
            us(median(triple)),
            us(median(available)),
        );

        // The same calls through the reference implementation, once each, for comparison.
        // Its two-row search takes seconds at this geometry.
        let start = std::time::Instant::now();
        assert!(reference_quote_preserving(&scheduler, 1, 1, 0, rank).is_some());
        let reference_single = start.elapsed();
        let start = std::time::Instant::now();
        assert!(reference_quote_preserving(&scheduler, 1, 2, 0, rank).is_some());
        let reference_pair = start.elapsed();
        let start = std::time::Instant::now();
        assert!(reference_quote_preserving(&scheduler, 1, 3, 0, rank).is_some());
        let reference_triple = start.elapsed();
        let start = std::time::Instant::now();
        let backing: Vec<_> = (0..scheduler.limits.pages)
            .map(|page| scheduler.free_pages.contains(&PageId(page)))
            .collect();
        let id = reference_select(
            &backing,
            &scheduler.page_snapshot_refs,
            &scheduler.snapshot_pages,
            &scheduler.free_snapshots,
            0,
            1,
        );
        let reference_available = start.elapsed();
        assert!(id.is_some());
        println!(
            "SNAPSHOT_QUOTE_REFERENCE quote rows=1/1 {:9.1} us\n\
             quote rows=1/2     {:9.1} us\n\
             quote rows=1/3     {:9.1} us\n\
             available_snapshot {:9.1} us",
            us(reference_single),
            us(reference_pair),
            us(reference_triple),
            us(reference_available),
        );
    }

    /// The quoted results themselves at production geometry, against the reference
    /// implementation. Ignored because the reference pair search takes seconds here.
    #[test]
    #[ignore = "reference search takes seconds at production geometry"]
    fn production_geometry_quote_matches_reference() {
        let mut scheduler = fixture_scheduler();
        scheduler.reserve_snapshot(0).expect("anchor snapshot");
        let rank = crate::cache::RetentionRank {
            use_epoch: 3,
            role: crate::cache::RetentionRole::Anchor,
            consumed_tokens: 16_213,
        };
        for (rows, planned) in [(1usize, 1usize), (1, 2), (1, 3)] {
            assert_eq!(
                scheduler.quote_snapshots_preserving(rows, planned, 0, rank),
                reference_quote_preserving(&scheduler, rows, planned, 0, rank),
                "rows {rows} planned {planned}"
            );
        }
        let backing = scheduler.free_backing();
        assert_eq!(
            scheduler.available_snapshot(0),
            reference_select(
                &backing,
                &scheduler.page_snapshot_refs,
                &scheduler.snapshot_pages,
                &scheduler.free_snapshots,
                0,
                1,
            )
            .and_then(|ids| ids.first().copied())
        );
    }

    fn publish_at(
        s: &mut RequestScheduler,
        history: &PrefixHistory,
        parent: Option<CheckpointId>,
        consumed_tokens: u64,
        tail_pages: Vec<PageId>,
        snapshot: SnapshotId,
        role: crate::cache::RetentionRole,
        epoch: u64,
    ) -> CheckpointId {
        s.cache
            .publish_with_retention(
                history,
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
    fn admission_recomputes_a_prefix_when_its_snapshot_displaces_the_prompt() {
        use crate::cache::RetentionRole;
        use super::super::tests::{scheduler, spec};

        let mut s = scheduler(1, 16, 1);
        s.share_snapshot_pages(&[8..16]).unwrap();
        let request = spec(640, 1);
        let history = s.plan_admission(&request).unwrap().history;
        s.reserve_snapshot_id(SnapshotId(0));
        publish_at(&mut s, &history, None, 13, Vec::new(), SnapshotId(0),
                   RetentionRole::Message, 1);
        assert_eq!(s.plan_admission(&request).unwrap().resident_tokens(), 13);

        let handle = s.admit(request).unwrap();
        assert_eq!(s.request(handle).unwrap().consumed_tokens, 0);
        assert_eq!(s.stats().snapshot_backing_pages, 0);
    }

    fn history_fill(token: u32, len: usize) -> PrefixHistory {
        let mut history = PrefixHistory::new([9; 32]);
        history.append(&vec![token; len], &[]).unwrap();
        history
    }

    /// Two pinned two-node chains sharing snapshots 0..4 and pages 0..4:
    /// - Chain A (epoch 1): `anc_a` (s0, p0) -> pinned `child_a` (s1, p1)
    /// - Chain B (epoch 2): `anc_b` (s2, p2) -> pinned `child_b` (s3, p3)
    fn two_overlapping_chains(
        aliases: &[std::ops::Range<u32>],
    ) -> (RequestScheduler, CheckpointId, CheckpointId, CheckpointId) {
        let mut s = super::super::tests::scheduler(2, 16, aliases.len() as u32);
        s.share_snapshot_pages(aliases).unwrap();
        for snap in 0..4u32 {
            s.reserve_snapshot_id(SnapshotId(snap));
            assert!(s.free_pages.remove(&PageId(snap)));
        }
        let hist_a = history_fill(1, 128);
        let anc_a = publish_at(
            &mut s,
            &hist_a,
            None,
            64,
            vec![PageId(0)],
            SnapshotId(0),
            crate::cache::RetentionRole::Endpoint,
            1,
        );
        let child_a = publish_at(
            &mut s,
            &hist_a,
            Some(anc_a),
            128,
            vec![PageId(1)],
            SnapshotId(1),
            crate::cache::RetentionRole::Endpoint,
            1,
        );
        s.cache.pin(child_a).unwrap();

        let hist_b = history_fill(2, 128);
        let anc_b = publish_at(
            &mut s,
            &hist_b,
            None,
            64,
            vec![PageId(2)],
            SnapshotId(2),
            crate::cache::RetentionRole::Endpoint,
            2,
        );
        let child_b = publish_at(
            &mut s,
            &hist_b,
            Some(anc_b),
            128,
            vec![PageId(3)],
            SnapshotId(3),
            crate::cache::RetentionRole::Endpoint,
            2,
        );
        s.cache.pin(child_b).unwrap();
        (s, anc_a, anc_b, child_b)
    }

    #[test]
    fn retain_snapshot_preserves_in_flight_and_protected_checkpoints_on_early_finish_and_preempt() {
        for preempted in [false, true] {
            let mut s = super::super::tests::scheduler(2, 16, 3);
            s.enable_evictions();
            let mut ids = Vec::new();
            for (index, fill) in [(0usize, 10u32), (1, 20), (2, 30)] {
                let history = history_fill(fill, 128);
                let pages = vec![
                    s.free_pages.pop_first().unwrap(),
                    s.free_pages.pop_first().unwrap(),
                ];
                let snapshot = s.reserve_snapshot(0).unwrap();
                let epoch = s.cache.new_use_epoch().unwrap();
                let id = publish_at(
                    &mut s,
                    &history,
                    None,
                    128,
                    pages,
                    snapshot,
                    crate::cache::RetentionRole::Anchor,
                    epoch,
                );
                // Mark the two unpinned checkpoints as still in flight past completed Fence(0).
                if index < 2 {
                    s.cache.mark_used(id, Fence(1)).unwrap();
                }
                ids.push(id);
            }
            let mut spec = super::super::tests::spec(128, 128);
            spec.prompt.fill(30);
            spec.growable_output = true;
            let handle = s.admit(spec).unwrap();
            assert_eq!(s.request(handle).unwrap().prefix, Some(ids[2]));
            let req = s.request_mut(handle).unwrap();
            req.phase = RequestPhase::Decode;
            req.consumed_tokens = 128 + 64;
            req.scheduled_consumed = 128 + 64;
            let page = req.reserved_pages.pop().unwrap();
            req.private_pages.push(page);

            if preempted {
                s.preempt_newest().unwrap();
            } else {
                s.finish_early(handle, false).unwrap();
            }
            assert!(
                s.request(handle).unwrap().terminal_snapshot.is_none(),
                "in-flight checkpoints must not be evicted to retain a terminal snapshot"
            );
            assert_eq!(s.request(handle).unwrap().phase, RequestPhase::Finishing);
            assert_eq!(s.stats().checkpoint_skip_storage, 1);
            assert!(
                s.take_evictions().is_empty(),
                "in-flight checkpoints must not be evicted to retain a terminal snapshot"
            );
            assert!(s.cache.pending_retirement().is_empty());
            for id in &ids {
                assert!(
                    s.cache.checkpoint(*id).is_ok(),
                    "in-flight prefix checkpoint {id:?} must survive retain_snapshot"
                );
            }
        }
    }

    #[test]
    fn retain_snapshot_skips_in_flight_older_victim_and_evicts_only_reclaimable_row() {
        let mut s = super::super::tests::scheduler(2, 16, 3);
        s.enable_evictions();
        let mut ids = Vec::new();
        for (index, fill) in [(0usize, 11u32), (1, 22), (2, 33)] {
            let history = history_fill(fill, 128);
            let pages = vec![
                s.free_pages.pop_first().unwrap(),
                s.free_pages.pop_first().unwrap(),
            ];
            let snapshot = s.reserve_snapshot(0).unwrap();
            let epoch = s.cache.new_use_epoch().unwrap();
            let id = publish_at(
                &mut s,
                &history,
                None,
                128,
                pages,
                snapshot,
                crate::cache::RetentionRole::Anchor,
                epoch,
            );
            if index == 0 {
                s.cache.mark_used(id, Fence(1)).unwrap();
            }
            ids.push(id);
        }
        let mut spec = super::super::tests::spec(128, 128);
        spec.prompt.fill(33);
        let handle = s.admit(spec).unwrap();
        let req = s.request_mut(handle).unwrap();
        req.phase = RequestPhase::Decode;
        req.consumed_tokens = 128 + 64;
        req.scheduled_consumed = 128 + 64;

        s.finish_early(handle, false).unwrap();
        assert_eq!(s.request(handle).unwrap().terminal_snapshot, Some(SnapshotId(1)));
        assert!(s.cache.checkpoint(ids[0]).is_ok());
        assert!(s.cache.checkpoint(ids[1]).is_err());
        assert!(s.cache.checkpoint(ids[2]).is_ok());
        assert!(s.cache.pending_retirement().is_empty());
        assert_eq!(s.take_evictions().len(), 1);
    }

    #[test]
    fn retain_snapshot_preserves_checkpoints_when_aliased_pages_are_held_by_live_kv() {
        let mut s = super::super::tests::scheduler(2, 6, 2);
        s.enable_evictions();
        // Row 0 aliases pages 0..2; row 1 aliases pages 4..6.
        s.share_snapshot_pages(&[0..2, 4..6]).unwrap();
        let row1 = s.reserve_snapshot(0).unwrap();
        assert_eq!(row1, SnapshotId(0));
        let history = history_fill(7, 64);
        let tail_page = s.free_pages.pop_first().unwrap();
        let cached = publish_at(
            &mut s,
            &history,
            None,
            64,
            vec![tail_page],
            row1,
            crate::cache::RetentionRole::Anchor,
            1,
        );
        // Move the admitted pages into live private KV so finish_early cannot free them
        // into row 1's alias range, and mark row 0's cached checkpoint in flight so neither
        // row is immediately usable.
        let mut spec = super::super::tests::spec(128, 1);
        spec.prompt.fill(8);
        let handle = s.admit(spec).unwrap();
        s.cache.mark_used(cached, Fence(1)).unwrap();
        let req = s.request_mut(handle).unwrap();
        let live_pages = std::mem::take(&mut req.reserved_pages);
        req.private_pages.extend(live_pages);
        req.phase = RequestPhase::Decode;
        req.consumed_tokens = 192;
        req.scheduled_consumed = 192;

        s.finish_early(handle, false).unwrap();
        assert!(s.request(handle).unwrap().terminal_snapshot.is_none());
        assert_eq!(s.stats().checkpoint_skip_storage, 1);
        assert!(s.take_evictions().is_empty());
        assert!(s.cache.checkpoint(cached).is_ok());
    }

    #[test]
    fn page_pressure_skips_zero_release_overlapping_ancestor_for_page_releasing_victim() {
        // Snapshots 0 and 1 share exact pages 8..12 (overlapping row releases 0 pages while
        // the partner is pinned); snapshot 2 uniquely holds 12..16; snapshot 3 is unconflicted.
        let (mut s, anc_a, anc_b, child_b) = two_overlapping_chains(&[8..12, 8..12, 12..16, 0..0]);
        s.enable_evictions();

        // Drain remaining free pages and trigger page-pressure eviction.
        let held = std::mem::take(&mut s.free_pages);
        let evicted = s.evict_for_pressure(2, 0, true);
        assert_eq!(evicted.retired.len(), 1);
        assert_eq!(
            evicted.retired[0].checkpoint, anc_b,
            "must compact anc_b (releases 4 unique pages) rather than overlapping anc_a (releases 0 pages)"
        );
        assert_eq!(evicted.retired[0].heir, Some(child_b));
        assert!(s.cache.checkpoint(anc_a).is_ok());
        let update = s.cache.advance_completed(s.completed).unwrap();
        s.apply_completion(update);
        assert_eq!(s.free_page_count(), 4);
        assert_eq!(s.cache.page_chain(child_b).unwrap(), [PageId(2), PageId(3)]);
        assert_eq!(s.take_evictions().len(), 1);
        s.free_pages.extend(held);
    }

    #[test]
    fn page_pressure_preserves_recency_and_prefers_role_preserving_compaction_within_epoch() {
        use crate::cache::RetentionRole;
        let mut s = super::super::tests::scheduler(2, 16, 4);
        s.share_snapshot_pages(&[8..10, 10..12, 12..14, 0..0])
            .unwrap();
        for snap in 0..4u32 {
            s.reserve_snapshot_id(SnapshotId(snap));
            s.free_pages.remove(&PageId(snap));
        }

        // Older epoch 1 leaf (s0, releases 2 backing pages + 1 tail page) vs newer epoch 2
        // role-preserving compaction (s1, releases 2 backing pages): completion recency MUST win.
        let hist_old = history_fill(1, 64);
        let old_leaf = publish_at(
            &mut s,
            &hist_old,
            None,
            64,
            vec![PageId(0)],
            SnapshotId(0),
            RetentionRole::Endpoint,
            1,
        );

        let hist_new = history_fill(2, 128);
        let new_parent = publish_at(
            &mut s,
            &hist_new,
            None,
            64,
            vec![PageId(1)],
            SnapshotId(1),
            RetentionRole::Message,
            2,
        );
        let new_child = publish_at(
            &mut s,
            &hist_new,
            Some(new_parent),
            128,
            vec![PageId(2)],
            SnapshotId(3),
            RetentionRole::Anchor,
            2,
        );
        s.cache.pin(new_child).unwrap();

        // Same-epoch (epoch 2) Endpoint leaf (s2, releases 2 backing pages + 1 tail page).
        let hist_same = history_fill(3, 64);
        let same_epoch_leaf = publish_at(
            &mut s,
            &hist_same,
            None,
            64,
            vec![PageId(3)],
            SnapshotId(2),
            RetentionRole::Endpoint,
            2,
        );

        let held = std::mem::take(&mut s.free_pages);
        // Step 1: older epoch 1 leaf must be evicted before epoch 2 entries (recency preserved).
        let first = s.evict_for_pressure(1, 0, true);
        assert_eq!(first.retired[0].checkpoint, old_leaf);
        let update = s.cache.advance_completed(s.completed).unwrap();
        s.apply_completion(update);

        // Step 2: within epoch 2, role-preserving compaction (Message -> Anchor) releasing
        // unique backing pages is preferred over destroying same_epoch_leaf's KV pages.
        let second = s.evict_for_pressure(1, 0, true);
        assert_eq!(second.retired[0].checkpoint, new_parent);
        assert_eq!(second.retired[0].heir, Some(new_child));
        assert!(s.cache.checkpoint(same_epoch_leaf).is_ok());
        assert_eq!(
            s.cache.page_chain(new_child).unwrap(),
            [PageId(1), PageId(2)]
        );
        s.free_pages.extend(held);
    }

    #[test]
    fn page_pressure_still_makes_progress_when_only_overlapping_pair_remains() {
        let mut s = super::super::tests::scheduler(2, 16, 2);
        // Both snapshots share exact pages 8..12 so each individually releases 0 backing pages.
        s.share_snapshot_pages(&[8..12, 8..12]).unwrap();
        for (fill, snap, epoch) in [(1, SnapshotId(0), 1), (2, SnapshotId(1), 2)] {
            s.reserve_snapshot_id(snap);
            let hist = history_fill(fill, 32);
            publish_at(
                &mut s,
                &hist,
                None,
                32,
                Vec::new(),
                snap,
                crate::cache::RetentionRole::Endpoint,
                epoch,
            );
        }
        let held = std::mem::take(&mut s.free_pages);
        // First eviction reduces refcount 2 -> 1 (0 pages freed yet); second frees all 4 pages.
        for expected_free in [0, 4] {
            let report = s.evict_for_pressure(4, 0, true);
            assert_eq!(report.retired.len(), 1);
            let update = s.cache.advance_completed(s.completed).unwrap();
            s.apply_completion(update);
            assert_eq!(s.free_page_count(), expected_free);
        }
        s.free_pages.extend(held);
    }

    #[test]
    fn page_pressure_evicts_cold_unpinned_overlapping_pair_before_hot_anchor() {
        use crate::cache::RetentionRole;
        let mut s = super::super::tests::scheduler(2, 16, 3);
        // Two cold unpinned checkpoints share backing band 8..12 with no pinned owner;
        // a hot Anchor leaf holds its own tail page and backing band 12..14.
        s.share_snapshot_pages(&[8..12, 8..12, 12..14]).unwrap();
        for snap in 0..3u32 {
            s.reserve_snapshot_id(SnapshotId(snap));
        }
        assert!(s.free_pages.remove(&PageId(0)));
        let cold1 = publish_at(
            &mut s,
            &history_fill(1, 32),
            None,
            32,
            Vec::new(),
            SnapshotId(0),
            RetentionRole::Endpoint,
            1,
        );
        let cold2 = publish_at(
            &mut s,
            &history_fill(2, 32),
            None,
            32,
            Vec::new(),
            SnapshotId(1),
            RetentionRole::Endpoint,
            2,
        );
        let hot_anchor = publish_at(
            &mut s,
            &history_fill(3, 64),
            None,
            64,
            vec![PageId(0)],
            SnapshotId(2),
            RetentionRole::Anchor,
            10_000,
        );
        let held = std::mem::take(&mut s.free_pages);

        // First eviction retires cold1 (epoch 1); second retires cold2 (epoch 2) and frees
        // the entire 4-page band 8..12 without ever touching the hot Anchor leaf.
        let first = s.evict_for_pressure(4, 0, true);
        assert_eq!(first.retired.len(), 1);
        assert_eq!(first.retired[0].checkpoint, cold1);
        let update = s.cache.advance_completed(s.completed).unwrap();
        s.apply_completion(update);
        assert_eq!(s.free_page_count(), 0);
        assert!(s.cache.checkpoint(hot_anchor).is_ok());

        let second = s.evict_for_pressure(4, 0, true);
        assert_eq!(second.retired.len(), 1);
        assert_eq!(second.retired[0].checkpoint, cold2);
        let update = s.cache.advance_completed(s.completed).unwrap();
        s.apply_completion(update);
        assert_eq!(s.free_page_count(), 4);
        assert!(
            s.cache.checkpoint(hot_anchor).is_ok(),
            "hot Anchor leaf must survive eviction of colder unpinned overlapping checkpoints"
        );
        s.free_pages.extend(held);
    }

    #[test]
    fn page_pressure_preserves_reuse_protection_before_recency() {
        use crate::cache::RetentionRole;
        let mut s = super::super::tests::scheduler(2, 16, 2);
        s.share_snapshot_pages(&[8..10, 10..12]).unwrap();
        for snap in 0..2u32 {
            s.reserve_snapshot_id(SnapshotId(snap));
            assert!(s.free_pages.remove(&PageId(snap)));
        }
        // Older reused/protected Anchor (epoch 10) vs newer un-reused Endpoint (epoch 20).
        let protected_anchor = publish_at(
            &mut s,
            &history_fill(1, 64),
            None,
            64,
            vec![PageId(0)],
            SnapshotId(0),
            RetentionRole::Anchor,
            10,
        );
        s.cache.touch_hit(protected_anchor, 10).unwrap();
        let newer_endpoint = publish_at(
            &mut s,
            &history_fill(2, 64),
            None,
            64,
            vec![PageId(1)],
            SnapshotId(1),
            RetentionRole::Endpoint,
            20,
        );
        let held = std::mem::take(&mut s.free_pages);

        let report = s.evict_for_pressure(2, 0, true);
        assert_eq!(report.retired.len(), 1);
        assert_eq!(
            report.retired[0].checkpoint, newer_endpoint,
            "page-pressure eviction must retire un-reused endpoint before older protected anchor"
        );
        assert!(s.cache.checkpoint(protected_anchor).is_ok());
        s.free_pages.extend(held);
    }

    #[test]
    fn backing_conflict_with_sufficient_free_pages_preserves_hot_leaf_and_reclaims_cold_snapshot() {
        use crate::cache::RetentionRole;
        // s0 & s1 overlap on 8..12 (s1 is pinned). s2 is a hot Anchor leaf on 12..16.
        // s3 is free and aliases 4..8 (all 4 currently free pages).
        let mut s = super::super::tests::scheduler(2, 16, 4);
        s.share_snapshot_pages(&[8..12, 8..12, 12..16, 4..8])
            .unwrap();
        for snap in 0..3u32 {
            s.reserve_snapshot_id(SnapshotId(snap));
            assert!(s.free_pages.remove(&PageId(snap)));
        }
        assert!(s.free_pages.remove(&PageId(3)));
        let hist_cold = history_fill(1, 128);
        let cold_anc = publish_at(
            &mut s,
            &hist_cold,
            None,
            64,
            vec![PageId(0)],
            SnapshotId(0),
            RetentionRole::Endpoint,
            1,
        );
        let pinned_child = publish_at(
            &mut s,
            &hist_cold,
            Some(cold_anc),
            128,
            vec![PageId(1)],
            SnapshotId(1),
            RetentionRole::Endpoint,
            1,
        );
        s.cache.pin(pinned_child).unwrap();
        let hot_leaf = publish_at(
            &mut s,
            &history_fill(2, 128),
            None,
            128,
            vec![PageId(2), PageId(3)],
            SnapshotId(2),
            RetentionRole::Anchor,
            10_000,
        );

        // Four free pages (4..8) >= 2 requested (`need_pages == 0`) and one free snapshot
        // (`s3`), yet `available_snapshot(2)` fails because `s3` aliases all 4 free pages.
        assert_eq!(s.free_page_count(), 4);
        assert_eq!(s.free_snapshot_count(), 1);
        assert!(s.available_snapshot(2).is_none());

        s.ensure_resources(2, 1).unwrap();
        assert!(
            s.cache.checkpoint(cold_anc).is_err(),
            "need_pages == 0 backing conflict should reclaim coldest snapshot in normal order"
        );
        assert!(
            s.cache.checkpoint(hot_leaf).is_ok(),
            "unrelated hot Anchor leaf must not be evicted when free KV pages already suffice"
        );
        assert_eq!(s.free_page_count(), 4);
        assert_eq!(s.available_snapshot(2), Some(SnapshotId(0)));
    }

    #[test]
    fn backing_conflict_with_page_shortfall_skips_pinned_blocked_ancestor() {
        // s0 & s1 overlap on 8..12 (s1 is pinned, blocking page release for s0).
        // s2 uniquely holds 12..16 (evicting s2 frees 4 backing pages).
        // s4 is free and aliases 4..7 (all 3 currently free pages after holding page 7).
        let (mut s, anc_a, anc_b, child_b) =
            two_overlapping_chains(&[8..12, 8..12, 12..16, 0..0, 4..7]);
        // Hold page 7 (outside s4's alias range) so free_pages = 3 < 4 requested (`need_pages == 1 > 0`).
        assert!(s.free_pages.remove(&PageId(7)));
        assert_eq!(s.free_page_count(), 3);
        assert_eq!(s.free_snapshot_count(), 1);
        assert!(s.available_snapshot(4).is_none());

        s.ensure_resources(4, 1).unwrap();
        assert!(
            s.cache.checkpoint(anc_a).is_ok(),
            "pinned-blocked overlapping ancestor must be skipped when need_pages > 0"
        );
        assert!(
            s.cache.checkpoint(anc_b).is_err(),
            "unique-backing ancestor must be compacted to satisfy need_pages > 0"
        );
        assert_eq!(s.free_page_count(), 7);
        assert_eq!(s.available_snapshot(4), Some(SnapshotId(4)));
        assert_eq!(
            s.cache.page_chain(child_b).unwrap(),
            [PageId(2), PageId(3)]
        );
    }

    #[test]
    fn simultaneous_page_and_snapshot_exhaustion_skips_pinned_blocked_ancestor() {
        use crate::cache::RetentionRole;
        // 16 pages, 3 snapshots, all 3 owned (`free_snapshot_count() == 0`):
        // - s0 (older epoch 1 ancestor) and s1 (pinned child) share alias 8..12 so evicting
        //   s0 frees zero pages.
        // - s2 (newer epoch 2 leaf) holds tail PageId(2) and alias 12..14 so evicting s2
        //   supplies both a snapshot row and usable KV pages in a single eviction.
        let mut s = super::super::tests::scheduler(2, 16, 3);
        s.share_snapshot_pages(&[8..12, 8..12, 12..14]).unwrap();
        for snap in 0..3u32 {
            s.reserve_snapshot_id(SnapshotId(snap));
            assert!(s.free_pages.remove(&PageId(snap)));
        }
        let hist_a = history_fill(1, 128);
        let anc_a = publish_at(
            &mut s,
            &hist_a,
            None,
            64,
            vec![PageId(0)],
            SnapshotId(0),
            RetentionRole::Endpoint,
            1,
        );
        let pinned_child = publish_at(
            &mut s,
            &hist_a,
            Some(anc_a),
            128,
            vec![PageId(1)],
            SnapshotId(1),
            RetentionRole::Endpoint,
            1,
        );
        s.cache.pin(pinned_child).unwrap();
        let leaf_b = publish_at(
            &mut s,
            &history_fill(2, 64),
            None,
            64,
            vec![PageId(2)],
            SnapshotId(2),
            RetentionRole::Endpoint,
            2,
        );

        // Leave exactly 3 free pages (4, 5, 6) and 0 free snapshots so ensure_resources(4, 1)
        // hits simultaneous page + snapshot exhaustion (`need_pages == 1`, `need_snapshots == 1`,
        // `free_snapshots == 0`).
        for page in [3u32, 7, 14, 15] {
            assert!(s.free_pages.remove(&PageId(page)));
        }
        assert_eq!(s.free_page_count(), 3);
        assert_eq!(s.free_snapshot_count(), 0);
        assert!(s.available_snapshot(4).is_none());

        s.ensure_resources(4, 1).unwrap();
        assert_eq!(
            s.stats().snapshot_evictions,
            1,
            "single eviction of leaf_b must satisfy both page and snapshot exhaustion"
        );
        assert!(
            s.cache.checkpoint(anc_a).is_ok(),
            "older pinned-blocked ancestor must be skipped when need_pages > 0 even with 0 free snapshots"
        );
        assert!(s.cache.checkpoint(leaf_b).is_err());
        assert_eq!(s.free_snapshot_count(), 1);
        assert_eq!(s.free_page_count(), 6);
        assert_eq!(s.available_snapshot(4), Some(SnapshotId(2)));
    }

    #[test]
    fn page_pressure_reuses_prefix_scratch_and_invalidates_on_parent_unblock() {
        use crate::cache::RetentionRole;
        // 16 pages, 5 snapshots:
        // - s0 (epoch 5): 2-child root (initially non-evictable), aliases 8..10.
        // - s1 (epoch 2): leaf child A of s0, aliases 0..0, tail PageId(1).
        // - s2 (epoch 6): leaf child B of s0 (pinned), aliases 0..0, tail PageId(2).
        // - s3 (epoch 1): older leaf sharing 8..10 with s0, no tail pages.
        // - s4 (epoch 10): newer leaf with tail PageId(4) and unique alias 12..14.
        // While s0 has 2 children, s0 blocks 8..10 so s3 frees 0 pages and s1 (epoch 2) is
        // evicted first. Retiring s1 lowers s0's child_count from 2 -> 1 so s0 becomes newly
        // evictable, unblocking 8..10: the next victim must then be s3 (epoch 1) ahead of s4!
        let mut s = super::super::tests::scheduler(2, 16, 5);
        s.share_snapshot_pages(&[8..10, 0..0, 0..0, 8..10, 12..14])
            .unwrap();
        for snap in 0..5u32 {
            s.reserve_snapshot_id(SnapshotId(snap));
        }
        for page in [0u32, 1, 2, 4] {
            assert!(s.free_pages.remove(&PageId(page)));
        }
        let mut h1 = PrefixHistory::new([9; 32]);
        h1.append(&[1; 64], &[]).unwrap();
        let mut h2 = h1.clone();
        h1.append(&[2; 64], &[]).unwrap();
        h2.append(&[3; 64], &[]).unwrap();
        let root = publish_at(
            &mut s,
            &h1,
            None,
            64,
            vec![PageId(0)],
            SnapshotId(0),
            RetentionRole::Endpoint,
            5,
        );
        let child_a = publish_at(
            &mut s,
            &h1,
            Some(root),
            128,
            vec![PageId(1)],
            SnapshotId(1),
            RetentionRole::Endpoint,
            2,
        );
        let child_b = publish_at(
            &mut s,
            &h2,
            Some(root),
            128,
            vec![PageId(2)],
            SnapshotId(2),
            RetentionRole::Endpoint,
            6,
        );
        s.cache.pin(child_b).unwrap();
        let older_shared = publish_at(
            &mut s,
            &history_fill(4, 32),
            None,
            32,
            Vec::new(),
            SnapshotId(3),
            RetentionRole::Endpoint,
            1,
        );
        let newer_leaf = publish_at(
            &mut s,
            &history_fill(5, 64),
            None,
            64,
            vec![PageId(4)],
            SnapshotId(4),
            RetentionRole::Endpoint,
            10,
        );

        let held = std::mem::take(&mut s.free_pages);
        // Prime scratch once and record its backing allocation pointer & capacity.
        let mut prefix_state = None;
        let first = s.evict_for_pressure_cached(4, 0, true, &mut prefix_state);
        assert_eq!(first.retired[0].checkpoint, child_a);
        assert!(
            prefix_state.is_none(),
            "retiring a leaf whose parent drops 2 -> 1 children must invalidate cached prefix"
        );
        let (ptr_after_first, cap_after_first) = {
            let scratch = s.freeable_prefix_scratch.borrow();
            (scratch.as_ptr(), scratch.capacity())
        };
        assert!(cap_after_first >= s.limits.pages as usize + 1);
        let update = s.cache.advance_completed(s.completed).unwrap();
        s.apply_completion(update);

        // Next eviction must observe s0 is now evictable (8..10 unblocked), so older_shared
        // (epoch 1) is chosen before newer_leaf (epoch 10) while reusing the exact same scratch.
        let second = s.evict_for_pressure_cached(4, 0, true, &mut prefix_state);
        assert_eq!(second.retired[0].checkpoint, older_shared);
        assert_eq!(
            prefix_state,
            Some(true),
            "retiring a root leaf must keep the cached prefix valid for the next victim"
        );
        let update = s.cache.advance_completed(s.completed).unwrap();
        s.apply_completion(update);

        // Third eviction hits the cached prefix directly and compacts root (epoch 5, freeing
        // 8..10) ahead of newer_leaf (epoch 10), still reusing the exact same scratch buffer.
        let third = s.evict_for_pressure_cached(4, 0, true, &mut prefix_state);
        assert_eq!(third.retired[0].checkpoint, root);
        assert!(s.cache.checkpoint(newer_leaf).is_ok());
        {
            let scratch = s.freeable_prefix_scratch.borrow();
            assert_eq!(
                scratch.as_ptr(),
                ptr_after_first,
                "prefix scratch buffer must be reused in place without heap reallocation"
            );
            assert_eq!(scratch.capacity(), cap_after_first);
        }
        s.free_pages.extend(held);
    }

    fn reference_pending_backing(
        s: &RequestScheduler,
        extra: &Reclaimable,
    ) -> (Vec<bool>, Vec<SnapshotId>) {
        let mut available = vec![false; s.limits.pages as usize];
        let mut retiring_refs = vec![0u32; available.len()];
        let mut snapshots = extra.snapshots.clone();
        for page in s.free_pages.iter().chain(extra.pages.iter().copied()) {
            available[page.0 as usize] = true;
        }
        for retirement in s.cache.pending_retirement() {
            for page in &retirement.pages {
                available[page.0 as usize] = true;
            }
            snapshots.push(retirement.snapshot);
        }
        for retirement in &s.retired {
            for page in &retirement.pages {
                available[page.0 as usize] = true;
            }
            snapshots.extend(retirement.snapshots.iter().flatten().copied());
        }
        for snapshot in &snapshots {
            if let Some(range) = s.snapshot_pages.get(snapshot.0 as usize) {
                for page in range.clone() {
                    retiring_refs[page as usize] += 1;
                }
            }
        }
        for (page, refs) in retiring_refs.into_iter().enumerate() {
            if refs > 0 && refs == s.page_snapshot_refs[page] {
                available[page] = true;
            }
        }
        (available, snapshots)
    }

    fn reference_projected_fits(
        s: &RequestScheduler,
        backing: &[bool],
        retiring: &[SnapshotId],
        pages: usize,
        snapshots: usize,
    ) -> bool {
        let mut candidates = s.free_snapshots.clone();
        let mut refs = s.page_snapshot_refs.clone();
        let retiring: BTreeSet<_> = retiring.iter().copied().collect();
        for snapshot in retiring {
            candidates.insert(snapshot);
            if let Some(range) = s.snapshot_pages.get(snapshot.0 as usize) {
                for page in range.clone() {
                    refs[page as usize] -= 1;
                }
            }
        }
        select_snapshots(
            backing,
            &refs,
            &s.snapshot_pages,
            &candidates,
            pages,
            snapshots,
        )
        .is_some()
    }

    /// Production-equivalent single-snapshot check for the previous cloning path without
    /// the test-only `SNAPSHOT_PAGE_VISITS` thread-local increment inside `select_snapshots`,
    /// so release microbenchmark comparisons are free of test-instrumentation bias.
    fn reference_projected_fits_uninstrumented(
        s: &RequestScheduler,
        backing: &[bool],
        retiring: &[SnapshotId],
        pages: usize,
        snapshots: usize,
    ) -> bool {
        let mut candidates = s.free_snapshots.clone();
        let mut refs = s.page_snapshot_refs.clone();
        let retiring: BTreeSet<_> = retiring.iter().copied().collect();
        for snapshot in retiring {
            candidates.insert(snapshot);
            if let Some(range) = s.snapshot_pages.get(snapshot.0 as usize) {
                for page in range.clone() {
                    refs[page as usize] -= 1;
                }
            }
        }
        let available = backing.iter().filter(|free| **free).count();
        if available < pages {
            return false;
        }
        if snapshots == 0 {
            return true;
        }
        if candidates.len() < snapshots {
            return false;
        }
        debug_assert_eq!(snapshots, 1);
        let budget = available - pages;
        let mut free = vec![0u32; backing.len() + 1];
        let mut blocked = vec![0u32; backing.len() + 1];
        for page in 0..backing.len() {
            free[page + 1] = free[page] + u32::from(backing[page]);
            blocked[page + 1] = blocked[page] + u32::from(!backing[page] && refs[page] == 0);
        }
        let span = |sum: &[u32], r: &std::ops::Range<u32>| {
            (sum[r.end as usize] - sum[r.start as usize]) as usize
        };
        let eligible: Vec<(SnapshotId, std::ops::Range<u32>, usize)> = candidates
            .iter()
            .filter_map(|&id| {
                let range = s.snapshot_pages.get(id.0 as usize).cloned().unwrap_or(0..0);
                (span(&blocked, &range) == 0).then(|| {
                    let cost = span(&free, &range);
                    (id, range, cost)
                })
            })
            .collect();
        eligible.iter().any(|&(_, _, cost)| cost <= budget)
    }

    #[test]
    fn projected_fits_after_matches_reference_across_alias_and_retirement_states() {
        let rng = &mut 0x7030_cace_0001_5eed_u64;
        let mut compared = 0usize;
        let mut fit_true = 0usize;
        let mut fit_false = 0usize;
        let mut multi_true = 0usize;
        let mut multi_false = 0usize;
        let mut empty_alias_cases = 0usize;
        let mut empty_alias_multi_dedup = 0usize;
        let mut retirement_cases = 0usize;
        let mut non_empty_extra_snapshots = 0usize;
        let mut non_empty_extra_pages = 0usize;
        let mut no_retirement_alias_fallthrough = 0usize;
        let mut zero_len_alias_cases = 0usize;
        PROJECTION_PREFIX_FALLBACKS.set(0);

        for case in 0..96usize {
            let num_pages = 8 + (lcg(rng) % 40) as u32;
            let num_snapshots = 2 + (lcg(rng) % 10) as u32;
            let mut s = super::super::tests::scheduler(2, num_pages, num_snapshots);
            let with_aliases = !case.is_multiple_of(4);
            let mut has_zero_len_alias = false;
            if with_aliases {
                let long_overlap = case % 6 == 1;
                let aliases: Vec<_> = (0..num_snapshots)
                    .map(|idx| {
                        if idx % 5 == 4 && case.is_multiple_of(2) {
                            has_zero_len_alias = true;
                            0..0
                        } else if long_overlap {
                            let start = (lcg(rng) % 3) as u32;
                            start..num_pages
                        } else {
                            let start = (lcg(rng) % (num_pages as u64 + 1)) as u32;
                            let span = (lcg(rng) % 14) as u32;
                            start..(start + span).min(num_pages)
                        }
                    })
                    .collect();
                s.share_snapshot_pages(&aliases).unwrap();
            } else {
                empty_alias_cases += 1;
            }
            if has_zero_len_alias {
                zero_len_alias_cases += 1;
            }

            // Reserve a subset of snapshots as live cache entries, pending cache
            // retirements, and retired requests, leaving some snapshots free and
            // some pages occupied by live KV (not backed by any snapshot).
            let page_tokens = s.capabilities.page_tokens;
            let mut live_checkpoints = Vec::new();
            let mut retired_checkpoints = Vec::new();
            let mut held_kv_pages = Vec::new();
            let mut history_seed = 1u32;
            let skip_retirements = case % 12 == 5;
            let reserve_count = if skip_retirements {
                0
            } else {
                1 + (lcg(rng) % num_snapshots as u64) as usize
            };
            let mut parent: Option<CheckpointId> = None;
            let mut consumed = 0usize;
            for step in 0..reserve_count {
                let Some(snap) = s.available_snapshot(0) else {
                    break;
                };
                s.reserve_snapshot_id(snap);
                let want_pages = ((lcg(rng) % 3) as usize).min(s.free_pages.len());
                match step % 4 {
                    0 | 1 => {
                        let start_new_branch = parent.is_none()
                            || lcg(rng).is_multiple_of(3)
                            || (want_pages == 0 && (consumed % page_tokens) + 1 >= page_tokens);
                        if start_new_branch {
                            parent = None;
                            consumed = 0;
                            history_seed = history_seed.wrapping_add(1);
                        }
                        let tail: Vec<PageId> = (0..want_pages)
                            .filter_map(|_| s.free_pages.pop_first())
                            .collect();
                        consumed += if want_pages == 0 {
                            1
                        } else {
                            want_pages * page_tokens
                        };
                        let history = history_fill(history_seed, consumed);
                        let id = publish_at(
                            &mut s,
                            &history,
                            parent,
                            consumed as u64,
                            tail,
                            snap,
                            crate::cache::RetentionRole::Endpoint,
                            (step as u64) + 1,
                        );
                        if lcg(rng).is_multiple_of(4) {
                            s.cache.pin(id).unwrap();
                        }
                        if lcg(rng).is_multiple_of(3) {
                            s.cache.mark_used(id, Fence(2)).unwrap();
                        }
                        parent = Some(id);
                        live_checkpoints.push(id);
                    }
                    2 => {
                        // Publish and immediately retire behind a future fence so
                        // cache.pending_retirement() is populated.
                        let retired_seed = 10_000u32 + (case as u32) * 32 + (step as u32);
                        let tail: Vec<PageId> = (0..want_pages)
                            .filter_map(|_| s.free_pages.pop_first())
                            .collect();
                        let tokens = if want_pages == 0 {
                            1
                        } else {
                            want_pages * page_tokens
                        };
                        let history = history_fill(retired_seed, tokens);
                        let id = publish_at(
                            &mut s,
                            &history,
                            None,
                            tokens as u64,
                            tail,
                            snap,
                            crate::cache::RetentionRole::Endpoint,
                            1,
                        );
                        s.cache.mark_used(id, Fence(3)).unwrap();
                        s.cache.evict_checkpoint(id).unwrap();
                        retired_checkpoints.push(id);
                    }
                    _ => {
                        // Populate self.retired with both snapshot and tail pages.
                        let tail: Vec<PageId> = (0..want_pages)
                            .filter_map(|_| s.free_pages.pop_first())
                            .collect();
                        s.retired.push(RetiredRequest {
                            image_slot: None,
                            pages: tail,
                            snapshots: [Some(snap), None, None, None, None],
                            slot: 0,
                            through: Fence(4),
                        });
                    }
                }
            }
            // Hold a few pages as live non-snapshot KV pages so blocked pages occur.
            for _ in 0..(lcg(rng) % 5) {
                if let Some(page) = s.free_pages.pop_first() {
                    held_kv_pages.push(page);
                }
            }
            if !s.cache.pending_retirement().is_empty() || !s.retired.is_empty() {
                retirement_cases += 1;
            }

            // Compare pending_page_count against reference_pending_backing.
            let (ref_backing, ref_retiring) =
                reference_pending_backing(&s, &Reclaimable::default());
            let ref_pending_pages = ref_backing.iter().filter(|&&free| free).count();
            assert_eq!(s.pending_page_count(), ref_pending_pages, "case {case}");

            // Verify checkpoint(id).is_ok() == reclaimable_if_pinned(id).is_ok() across
            // live (pinned/unpinned/mark_used), evicted-pending-retirement, and unknown ids.
            for &id in live_checkpoints
                .iter()
                .chain(&retired_checkpoints)
                .chain(std::iter::once(&CheckpointId::new(999_999)))
            {
                assert_eq!(
                    s.cache.checkpoint(id).is_ok(),
                    s.cache.reclaimable_if_pinned(id).is_ok(),
                    "case {case} checkpoint vs reclaimable_if_pinned mismatch for {id:?}"
                );
            }

            // Build candidate Reclaimable inputs: empty + one per live checkpoint.
            let mut extras = vec![Reclaimable::default()];
            for &id in &live_checkpoints {
                let reclaimable = s.cache.reclaimable_if_pinned(id).unwrap();
                if !reclaimable.snapshots.is_empty() {
                    non_empty_extra_snapshots += 1;
                }
                if !reclaimable.pages.is_empty() {
                    non_empty_extra_pages += 1;
                }
                extras.push(reclaimable);
            }

            for (extra_idx, extra) in extras.iter().enumerate() {
                let (backing, retiring) = reference_pending_backing(&s, extra);
                let avail = backing.iter().filter(|&&free| free).count();
                let mut page_budgets = vec![
                    0usize,
                    1,
                    avail.saturating_sub(2),
                    avail.saturating_sub(1),
                    avail,
                    avail + 1,
                ];
                page_budgets.sort_unstable();
                page_budgets.dedup();
                for &pages in &page_budgets {
                    for snapshots in 0..=4usize {
                        if !with_aliases
                            && snapshots >= 2
                            && s.free_snapshots.len() < snapshots
                            && s.free_snapshots.len() + retiring.len() >= snapshots
                            && avail >= pages
                        {
                            empty_alias_multi_dedup += 1;
                        }
                        if with_aliases
                            && extra.pages.is_empty()
                            && extra.snapshots.is_empty()
                            && s.cache.pending_retirement().is_empty()
                            && s.retired.is_empty()
                            && snapshots >= 1
                            && s.free_pages.len() >= pages
                        {
                            no_retirement_alias_fallthrough += 1;
                        }
                        let actual = s.projected_fits_after(extra, pages, snapshots);
                        let expected =
                            reference_projected_fits(&s, &backing, &retiring, pages, snapshots);
                        assert_eq!(
                            actual, expected,
                            "case {case} extra {extra_idx} pages {pages} snapshots {snapshots} with_aliases {with_aliases}"
                        );
                        compared += 1;
                        if actual {
                            fit_true += 1;
                            if snapshots >= 2 {
                                multi_true += 1;
                            }
                        } else {
                            fit_false += 1;
                            if snapshots >= 2 {
                                multi_false += 1;
                            }
                        }
                    }
                }
            }

            // Also verify pending_resources matches reference for default Reclaimable.
            let has_pending = !s.cache.pending_retirement().is_empty() || !s.retired.is_empty();
            for pages in [0usize, 1, ref_pending_pages, ref_pending_pages + 1] {
                for snapshots in 0..=3usize {
                    let expected = has_pending
                        && reference_projected_fits(
                            &s,
                            &ref_backing,
                            &ref_retiring,
                            pages,
                            snapshots,
                        );
                    assert_eq!(
                        s.pending_resources(pages, snapshots),
                        expected,
                        "pending_resources case {case} pages {pages} snapshots {snapshots}"
                    );
                }
            }

            // Restore held pages before dropping the fixture.
            s.free_pages.extend(held_kv_pages);
        }

        assert!(compared > 2_000, "too few comparisons: {compared}");
        assert!(fit_true > 200 && fit_false > 200);
        assert!(multi_true > 50 && multi_false > 50);
        assert!(empty_alias_cases >= 10);
        assert!(empty_alias_multi_dedup > 0);
        assert!(retirement_cases >= 40);
        assert!(non_empty_extra_snapshots > 0);
        assert!(non_empty_extra_pages > 0);
        assert!(no_retirement_alias_fallthrough > 0);
        assert!(zero_len_alias_cases > 0);
        assert!(PROJECTION_PREFIX_FALLBACKS.get() > 0);
    }

    #[test]
    fn projected_fits_after_and_export_fits_short_circuit_when_zero_snapshots_already_fit() {
        let mut s = super::super::tests::scheduler(1, 8, 3);
        s.share_snapshot_pages(&[0..4, 4..6, 6..8]).unwrap();
        let snap0 = SnapshotId(0);
        let snap1 = SnapshotId(1);
        s.reserve_snapshot_id(snap0);
        s.reserve_snapshot_id(snap1);
        let history0 = history_fill(11, 8);
        let cp = publish_at(
            &mut s,
            &history0,
            None,
            8,
            Vec::new(),
            snap0,
            crate::cache::RetentionRole::Endpoint,
            1,
        );
        // Publish a second checkpoint and evict it behind a future fence so it sits
        // in cache.pending_retirement().
        let history1 = history_fill(12, 8);
        let retired_cp = publish_at(
            &mut s,
            &history1,
            None,
            8,
            Vec::new(),
            snap1,
            crate::cache::RetentionRole::Endpoint,
            1,
        );
        s.cache.mark_used(retired_cp, Fence(5)).unwrap();
        s.cache.evict_checkpoint(retired_cp).unwrap();
        assert!(!s.cache.pending_retirement().is_empty());

        let non_empty_extra = Reclaimable {
            pages: Vec::new(),
            snapshots: vec![snap0],
        };

        // Even with non-empty extra snapshots and pending retirements, (pages = 0,
        // snapshots = 0) and any snapshots == 0 query satisfied by current free_pages (2)
        // return true without allocating or populating ProjectionScratch.
        super::sharing::EXPORT_FITS_FAST_PATH_HITS.set(0);
        assert!(s.projected_fits_after(&non_empty_extra, 0, 0));
        assert!(s.projected_fits_after(&non_empty_extra, 2, 0));
        assert!(s.export_fits(cp, None));
        assert!(!s.export_fits(retired_cp, None));
        assert!(!s.export_fits(CheckpointId::new(999), None));
        assert_eq!(
            super::sharing::EXPORT_FITS_FAST_PATH_HITS.get(),
            3,
            "export_fits(..., None) must take the O(1) fast path for live, pending-retirement, and unknown ids"
        );
        {
            let sc = s.projection_scratch.borrow();
            assert_eq!(sc.available.capacity(), 0);
            assert_eq!(sc.retiring_diff.capacity(), 0);
            assert_eq!(sc.retiring_snapshots.capacity(), 0);
            assert_eq!(sc.free_prefix.capacity(), 0);
            assert_eq!(sc.blocked_prefix.capacity(), 0);
        }

        // Asking for more pages than currently free (3 > 2) enters fill_pending_backing
        // and succeeds once snap0 (0..4) and pending-retirement snap1 (4..6) are projected free.
        assert!(s.projected_fits_after(&non_empty_extra, 8, 0));
        assert!(!s.projected_fits_after(&non_empty_extra, 9, 0));
        assert!(s.projection_scratch.borrow().available.capacity() >= 8);
    }

    #[test]
    fn free_fits_immediately_reject_path_skips_rescan_and_handles_wide_ranges() {
        // 1. ExhaustedNoFit with zero extra supply: all 4 free snapshots sit within
        //    IMMEDIATE_DIRECT_SCAN_BUDGET_PAGES (SUMMARY_WORD_PAGES == 4096) and each
        //    contains a live non-snapshot page -> projected_fits_after returns false
        //    without allocating ProjectionScratch::available or rescanning.
        let mut small = super::super::tests::scheduler(1, 32, 4);
        small
            .share_snapshot_pages(&[0..8, 8..16, 16..24, 24..32])
            .unwrap();
        for blocked in [7u32, 15, 23, 31] {
            assert!(small.free_pages.remove(&PageId(blocked)));
            assert_eq!(small.page_snapshot_refs[blocked as usize], 0);
        }
        assert_eq!(
            small.free_fits_immediately_status(4, 1),
            ImmediateFit::ExhaustedNoFit
        );
        assert!(!small.projected_fits_after(&Reclaimable::default(), 4, 1));
        assert_eq!(
            small.projection_scratch_available_capacity(),
            0,
            "ExhaustedNoFit with zero extra supply must not allocate ProjectionScratch"
        );
        assert!(!small.projected_fits_after_without_immediate_fast_path(
            &Reclaimable::default(),
            4,
            1
        ));

        // 2. BudgetExceeded { checked_free > 0 } with wide range > SUMMARY_WORD_PAGES (4096):
        //    Snaps 0 and 1 (2,000 pages each) scan and reject within the 4,096-page budget
        //    (leaving 96 pages); Snap 2 spans 4,500 pages (> 96 remaining AND > 4,096) so
        //    immediate scan yields BudgetExceeded { checked_free: 2 } without touching Snap 2.
        //    Snap 3 (4,000..5,000) is unblocked and fits.
        let mut wide = super::super::tests::scheduler(1, 6_000, 4);
        wide.share_snapshot_pages(&[0..2_000, 2_000..4_000, 0..4_500, 4_000..5_000])
            .unwrap();
        assert!(wide.free_pages.remove(&PageId(1_999)));
        assert!(wide.free_pages.remove(&PageId(3_999)));
        assert_eq!(
            wide.free_fits_immediately_status(100, 1),
            ImmediateFit::BudgetExceeded { checked_free: 2 }
        );
        IMMEDIATE_SKIPPED_FREE_SNAPSHOTS.set(0);
        assert!(wide.projected_fits_after(&Reclaimable::default(), 100, 1));
        assert_eq!(
            IMMEDIATE_SKIPPED_FREE_SNAPSHOTS.get(),
            2,
            "zero-extra-supply fallback must skip the 2 already-rejected free snapshots"
        );
        assert!(wide.projected_fits_after_without_immediate_fast_path(
            &Reclaimable::default(),
            100,
            1
        ));

        // Blocking Snap 3 as well yields false while still skipping Snaps 0 and 1.
        assert!(wide.free_pages.remove(&PageId(4_999)));
        IMMEDIATE_SKIPPED_FREE_SNAPSHOTS.set(0);
        assert!(!wide.projected_fits_after(&Reclaimable::default(), 100, 1));
        assert_eq!(IMMEDIATE_SKIPPED_FREE_SNAPSHOTS.get(), 2);
        assert!(!wide.projected_fits_after_without_immediate_fast_path(
            &Reclaimable::default(),
            100,
            1
        ));

        // 3. First candidate itself exceeds SUMMARY_WORD_PAGES (4,500 > 4,096):
        //    immediate probe stops before scanning a single page (`checked_free == 0`)
        //    and fallback agrees with the oracle on both fit and no-fit.
        let mut first_wide = super::super::tests::scheduler(1, 5_000, 1);
        first_wide.share_snapshot_pages(&[0..4_500]).unwrap();
        assert_eq!(
            first_wide.free_fits_immediately_status(400, 1),
            ImmediateFit::BudgetExceeded { checked_free: 0 }
        );
        assert!(first_wide.projected_fits_after(&Reclaimable::default(), 400, 1));
        assert!(first_wide.projected_fits_after_without_immediate_fast_path(
            &Reclaimable::default(),
            400,
            1
        ));
        assert!(!first_wide.projected_fits_after(&Reclaimable::default(), 501, 1));
        assert!(!first_wide.projected_fits_after_without_immediate_fast_path(
            &Reclaimable::default(),
            501,
            1
        ));
    }

    #[test]
    fn projected_fits_after_deduplicates_retiring_snapshots_and_overlapping_extra_pages() {
        // Two overlapping aliases over page 0..2: snapshot 0 covers 0..2, snapshot 1
        // covers 0..2. Reserve both so page_snapshot_refs[0..2] == 2.
        let mut s = super::super::tests::scheduler(1, 4, 2);
        s.share_snapshot_pages(&[0..2, 0..2]).unwrap();
        s.reserve_snapshot_id(SnapshotId(0));
        s.reserve_snapshot_id(SnapshotId(1));

        // If snapshot 0 is mistakenly listed twice in extra.snapshots while snapshot 1
        // stays live, deduplication must count snapshot 0 once (retiring_refs == 1 < 2),
        // keeping pages 0..2 protected rather than falsely marking them free, and must
        // not double-count snapshot 0 toward snapshots == 2.
        let dup_one_owner = Reclaimable {
            pages: vec![PageId(2), PageId(2)], // overlaps free_pages
            snapshots: vec![SnapshotId(0), SnapshotId(0)],
        };
        let unique_one_owner = Reclaimable {
            pages: Vec::new(),
            snapshots: vec![SnapshotId(0)],
        };
        for pages in 0..=4 {
            for snapshots in 0..=2 {
                assert_eq!(
                    s.projected_fits_after(&dup_one_owner, pages, snapshots),
                    s.projected_fits_after(&unique_one_owner, pages, snapshots),
                    "dup vs unique mismatch pages={pages} snapshots={snapshots}"
                );
            }
        }
        assert!(s.projected_fits_after(&dup_one_owner, 2, 0));
        assert!(!s.projected_fits_after(&dup_one_owner, 3, 0));
        assert!(!s.projected_fits_after(&dup_one_owner, 0, 2));

        // Single-owner duplicate case: release snapshot 1 so page_snapshot_refs[0..2] == 1,
        // then list snapshot 0 twice. Deduplication marks 0..2 available (retiring_refs == 1)
        // identically to listing snapshot 0 once (all 4 pages become available).
        s.release_snapshot(SnapshotId(1));
        assert!(s.projected_fits_after(&dup_one_owner, 4, 0));
        assert!(!s.projected_fits_after(&dup_one_owner, 5, 0));
        for pages in 0..=4 {
            for snapshots in 0..=2 {
                assert_eq!(
                    s.projected_fits_after(&dup_one_owner, pages, snapshots),
                    s.projected_fits_after(&unique_one_owner, pages, snapshots),
                    "single-owner dup mismatch pages={pages} snapshots={snapshots}"
                );
            }
        }
    }

    #[test]
    fn projected_fits_after_prefix_fallback_and_scratch_reuse() {
        // 64 pages, 12 snapshots with long overlapping ranges so direct_budget (64)
        // is exhausted before reaching later candidates, forcing the prefix-sum
        // fallback path for snapshots == 1.
        let mut s = super::super::tests::scheduler(1, 64, 12);
        let mut aliases: Vec<std::ops::Range<u32>> = (0..10).map(|_| 0..64).collect();
        // Candidate 10 avoids page 63; candidate 11 covers only 0..4.
        aliases.push(0..63);
        aliases.push(0..4);
        s.share_snapshot_pages(&aliases).unwrap();

        // Reserve snapshot 11 into a pending-retirement cache checkpoint, and hold
        // page 63 as a live non-snapshot KV page. Because candidates 0..10 are free
        // (not reserved), page_snapshot_refs[63] == 0, so page 63 is blocked
        // (!available[63] && page_snapshot_refs[63] == 0).
        // - At keep == 0 (budget 63), candidate 0 scans pages 0..63 (63 free pages <= 63)
        //   and hits blocked page 63 on iteration 64, exhausting direct_budget (0 left)
        //   so candidates 1..=11 run via the prefix fallback where blocked_prefix rejects
        //   candidates 1..=9 on blocked > 0 and candidate 10 (0..63) fits.
        // - At keep == 59 (budget 4), candidate 0 stops at its 5th free page (leaving
        //   direct_budget == 59 < 64), deferring candidates 1..11 to the prefix fallback
        //   where candidate 11 (0..4, retiring) fits and candidates 1..10 are rejected.
        let snap11 = SnapshotId(11);
        s.reserve_snapshot_id(snap11);
        let history = history_fill(7, 8);
        let cp = publish_at(
            &mut s,
            &history,
            None,
            8,
            Vec::new(),
            snap11,
            crate::cache::RetentionRole::Endpoint,
            1,
        );
        s.cache.mark_used(cp, Fence(5)).unwrap();
        s.cache.evict_checkpoint(cp).unwrap();
        assert!(s.free_pages.remove(&PageId(63)));
        assert_eq!(s.page_snapshot_refs[63], 0);

        PROJECTION_PREFIX_FALLBACKS.set(0);
        let (ref_backing, ref_retiring) = reference_pending_backing(&s, &Reclaimable::default());
        for keep in [0usize, 58, 59, 60, 63, 64] {
            let actual = s.projected_fits_after(&Reclaimable::default(), keep, 1);
            let expected = reference_projected_fits(&s, &ref_backing, &ref_retiring, keep, 1);
            assert_eq!(actual, expected, "keep={keep}");
        }
        assert!(s.projected_fits_after(&Reclaimable::default(), 0, 1));
        assert!(s.projected_fits_after(&Reclaimable::default(), 59, 1));
        assert!(!s.projected_fits_after(&Reclaimable::default(), 60, 1));
        assert!(
            PROJECTION_PREFIX_FALLBACKS.get() >= 3,
            "prefix fallback must execute across both blocked-page and budget-exhaustion cases"
        );
        // Confirm blocked_prefix actually recorded page 63 as blocked (not all zero).
        {
            let sc = s.projection_scratch.borrow();
            assert_eq!(sc.blocked_prefix[63], 0);
            assert_eq!(sc.blocked_prefix[64], 1);
        }

        // Record pointers and capacities of all five scratch buffers after priming.
        let snapshot_ptrs = |s: &RequestScheduler| {
            let sc = s.projection_scratch.borrow();
            (
                (sc.available.as_ptr(), sc.available.capacity()),
                (sc.retiring_diff.as_ptr(), sc.retiring_diff.capacity()),
                (
                    sc.retiring_snapshots.as_ptr(),
                    sc.retiring_snapshots.capacity(),
                ),
                (sc.free_prefix.as_ptr(), sc.free_prefix.capacity()),
                (sc.blocked_prefix.as_ptr(), sc.blocked_prefix.capacity()),
            )
        };
        let initial = snapshot_ptrs(&s);
        assert!(initial.0.1 >= 64);
        assert!(initial.1.1 >= 65);
        assert!(initial.2.1 >= 1);
        assert!(initial.3.1 >= 65);
        assert!(initial.4.1 >= 65);

        // Repeated calls across snapshots 0, 1 (feasible & infeasible), 2, and
        // pending_page_count must reuse every buffer in place without reallocation.
        for _ in 0..8 {
            assert!(s.projected_fits_after(&Reclaimable::default(), 63, 0));
            assert!(s.projected_fits_after(&Reclaimable::default(), 0, 1));
            assert!(s.projected_fits_after(&Reclaimable::default(), 59, 1));
            assert!(!s.projected_fits_after(&Reclaimable::default(), 60, 1));
            assert!(s.projected_fits_after(&Reclaimable::default(), 0, 2));
            assert_eq!(s.pending_page_count(), 63);
        }
        assert_eq!(
            snapshot_ptrs(&s),
            initial,
            "projection scratch buffers must be reused in place without heap reallocation"
        );
        s.free_pages.insert(PageId(63));
    }

    /// Measure projected_fits_after vs the previous cloning implementation (without
    /// test-only TLS visit counters) at the issue #703 pool geometry (154,510 KV pages,
    /// 1,871 snapshots, 1,779 reserved snapshot ids with 1,778 in a synthetic Reclaimable,
    /// 92 free snapshots, 7 free pages).
    /// Run explicitly in release mode with output enabled:
    /// `cargo test --locked --release --manifest-path helios/Cargo.toml --features runtime-core,server --lib -- --ignored --nocapture projected_fits_cost_at_production_geometry`
    #[test]
    #[ignore = "measures cost; run explicitly in release"]
    fn projected_fits_cost_at_production_geometry() {
        const PAGES: u32 = 154_510;
        const SNAPSHOTS: u32 = 1_871;
        const RESERVED: u32 = 1_779;

        let mut s = super::super::tests::scheduler(1, PAGES, SNAPSHOTS);
        let stride = PAGES / SNAPSHOTS;
        let aliases: Vec<_> = (0..SNAPSHOTS)
            .map(|row| {
                let start = row * stride;
                start..(start + stride + 32).min(PAGES)
            })
            .collect();
        s.share_snapshot_pages(&aliases).unwrap();

        let mut reclaimable = Reclaimable::default();
        for row in 0..RESERVED {
            let id = SnapshotId(row);
            s.reserve_snapshot_id(id);
            if row > 0 {
                reclaimable.snapshots.push(id);
            }
        }
        // Leave 7 free pages matching the #703 snapshot while keeping 92 free snapshots.
        let mut held = Vec::new();
        while s.free_pages.len() > 7 {
            held.push(s.free_pages.pop_last().unwrap());
        }
        assert_eq!(s.free_snapshots.len(), (SNAPSHOTS - RESERVED) as usize);

        // Verify parity across both instrumented and uninstrumented reference functions.
        let (ref_backing, ref_retiring) = reference_pending_backing(&s, &reclaimable);
        let avail = ref_backing.iter().filter(|&&free| free).count();
        let feasible_keep = avail - 1024;
        let infeasible_keep = avail - 8;
        for (keep, snaps, want) in [
            (feasible_keep, 0, true),
            (feasible_keep, 1, true),
            (infeasible_keep, 1, false),
        ] {
            assert_eq!(s.projected_fits_after(&reclaimable, keep, snaps), want);
            assert_eq!(
                reference_projected_fits(&s, &ref_backing, &ref_retiring, keep, snaps),
                want
            );
            assert_eq!(
                reference_projected_fits_uninstrumented(
                    &s,
                    &ref_backing,
                    &ref_retiring,
                    keep,
                    snaps,
                ),
                want
            );
        }

        // Warm up both old and new paths before timing so neither pays one-time setup.
        for _ in 0..3 {
            let (b, r) = reference_pending_backing(&s, &reclaimable);
            assert!(reference_projected_fits_uninstrumented(
                &s,
                &b,
                &r,
                feasible_keep,
                1
            ));
            assert!(s.projected_fits_after(&reclaimable, feasible_keep, 1));
        }

        let rounds = 15usize;
        let median_us = |mut samples: Vec<std::time::Duration>| {
            samples.sort_unstable();
            samples[samples.len() / 2].as_secs_f64() * 1e6
        };

        let mut old_s0 = Vec::with_capacity(rounds);
        let mut new_s0 = Vec::with_capacity(rounds);
        let mut old_s1_fit = Vec::with_capacity(rounds);
        let mut new_s1_fit = Vec::with_capacity(rounds);
        let mut old_s1_no = Vec::with_capacity(rounds);
        let mut new_s1_no = Vec::with_capacity(rounds);

        // Alternate old/new execution order each round to avoid cache-warming order bias.
        for round in 0..rounds {
            if round.is_multiple_of(2) {
                let t = std::time::Instant::now();
                let (b, r) = reference_pending_backing(&s, &reclaimable);
                assert!(reference_projected_fits_uninstrumented(&s, &b, &r, feasible_keep, 0));
                old_s0.push(t.elapsed());

                let t = std::time::Instant::now();
                assert!(s.projected_fits_after(&reclaimable, feasible_keep, 0));
                new_s0.push(t.elapsed());

                let t = std::time::Instant::now();
                let (b, r) = reference_pending_backing(&s, &reclaimable);
                assert!(reference_projected_fits_uninstrumented(&s, &b, &r, feasible_keep, 1));
                old_s1_fit.push(t.elapsed());

                let t = std::time::Instant::now();
                assert!(s.projected_fits_after(&reclaimable, feasible_keep, 1));
                new_s1_fit.push(t.elapsed());

                let t = std::time::Instant::now();
                let (b, r) = reference_pending_backing(&s, &reclaimable);
                assert!(!reference_projected_fits_uninstrumented(&s, &b, &r, infeasible_keep, 1));
                old_s1_no.push(t.elapsed());

                let t = std::time::Instant::now();
                assert!(!s.projected_fits_after(&reclaimable, infeasible_keep, 1));
                new_s1_no.push(t.elapsed());
            } else {
                let t = std::time::Instant::now();
                assert!(s.projected_fits_after(&reclaimable, feasible_keep, 0));
                new_s0.push(t.elapsed());

                let t = std::time::Instant::now();
                let (b, r) = reference_pending_backing(&s, &reclaimable);
                assert!(reference_projected_fits_uninstrumented(&s, &b, &r, feasible_keep, 0));
                old_s0.push(t.elapsed());

                let t = std::time::Instant::now();
                assert!(s.projected_fits_after(&reclaimable, feasible_keep, 1));
                new_s1_fit.push(t.elapsed());

                let t = std::time::Instant::now();
                let (b, r) = reference_pending_backing(&s, &reclaimable);
                assert!(reference_projected_fits_uninstrumented(&s, &b, &r, feasible_keep, 1));
                old_s1_fit.push(t.elapsed());

                let t = std::time::Instant::now();
                assert!(!s.projected_fits_after(&reclaimable, infeasible_keep, 1));
                new_s1_no.push(t.elapsed());

                let t = std::time::Instant::now();
                let (b, r) = reference_pending_backing(&s, &reclaimable);
                assert!(!reference_projected_fits_uninstrumented(&s, &b, &r, infeasible_keep, 1));
                old_s1_no.push(t.elapsed());
            }
        }

        let (o0, n0) = (median_us(old_s0), median_us(new_s0));
        let (of, nf) = (median_us(old_s1_fit), median_us(new_s1_fit));
        let (on, nn) = (median_us(old_s1_no), median_us(new_s1_no));
        println!(
            "PROJECTED_FITS_COST pages={PAGES} snapshots={SNAPSHOTS} reserved={RESERVED} free_snapshots={} avail={avail}
             snapshots=0          before {:8.1} us  after {:8.1} us  speedup {:5.2}x
             snapshots=1 fit      before {:8.1} us  after {:8.1} us  speedup {:5.2}x
             snapshots=1 no-fit   before {:8.1} us  after {:8.1} us  speedup {:5.2}x",
            s.free_snapshots.len(),
            o0,
            n0,
            o0 / n0,
            of,
            nf,
            of / nf,
            on,
            nn,
            on / nn,
        );
        s.free_pages.extend(held);
    }

    #[test]
    fn pinned_eviction_pressure_latches_on_pinned_shortfall_and_clears_on_unpin() {
        let mut s = super::super::tests::scheduler(2, 2, 2);
        s.reserve_snapshot_id(SnapshotId(0));
        assert!(s.free_pages.remove(&PageId(0)));
        assert!(s.free_pages.remove(&PageId(1)));
        let id = publish_at(
            &mut s,
            &history_fill(7, 128),
            None,
            128,
            vec![PageId(0), PageId(1)],
            SnapshotId(0),
            RetentionRole::Endpoint,
            1,
        );
        assert!(!s.has_pinned_checkpoints());
        assert!(!s.has_pinned_eviction_pressure());

        // Pin the only cached checkpoint so eviction cannot reclaim its pages.
        s.pin_checkpoint(id).unwrap();
        assert!(s.has_pinned_checkpoints());
        assert!(!s.has_pinned_eviction_pressure());

        assert!(s.ensure_resources(1, 0).is_err());
        assert!(
            s.has_pinned_eviction_pressure(),
            "empty eviction under pinned checkpoints must latch pinned_eviction_pressure"
        );

        // Unpinning clears the latch and lets subsequent ensure_resources evict normally.
        s.unpin_checkpoint(id).unwrap();
        assert!(!s.has_pinned_checkpoints());
        assert!(!s.has_pinned_eviction_pressure());
        s.ensure_resources(1, 0).unwrap();
        assert!(!s.has_pinned_eviction_pressure());
    }

    #[test]
    fn zero_clone_single_victim_quote_matches_full_simulation_dedicated_and_aliased() {
        for aliased in [false, true] {
            let pages = 32u32;
            let snaps = 4u32;
            let mut s = super::super::tests::scheduler(1, pages, snaps);
            let pt = s.capabilities.page_tokens;
            if aliased {
                s.share_snapshot_pages(&[20..22, 22..24, 24..26, 26..28])
                    .unwrap();
            }
            for i in 0..snaps {
                let snap = s.reserve_snapshot(0).unwrap();
                let page = s.free_pages.pop_first().unwrap();
                let mut h = PrefixHistory::new([9; 32]);
                let tokens: Vec<u32> = (0..pt).map(|t| 1000 + i * 100 + t as u32).collect();
                h.append(&tokens, &[]).unwrap();
                publish_at(
                    &mut s,
                    &h,
                    None,
                    pt as u64,
                    vec![page],
                    snap,
                    crate::cache::RetentionRole::Message,
                    u64::from(i) + 1,
                );
            }
            assert_eq!(s.free_snapshot_count(), 0);

            let rank = crate::cache::RetentionRank {
                use_epoch: 100,
                role: crate::cache::RetentionRole::Message,
                consumed_tokens: pt as u64,
            };
            for (rows, planned, keep, budget) in [
                (1, 1, 0, None),
                (1, 1, 0, Some(64)),
                (1, 2, 0, None),
                (2, 2, 0, None),
            ] {
                STORAGE_SIMULATIONS.set(0);
                SNAPSHOT_POOL_CLONES.set(0);
                let fast = s.quote_snapshots_preserving_with_budget(rows, planned, keep, rank, budget);
                let sims = STORAGE_SIMULATIONS.get();
                let mut oracle_pool = s.snapshot_quote_pool();
                oracle_pool.cache = Some(s.cache.clone());
                let oracle = if rows == planned {
                    oracle_pool.simulate_quote_after_check(rows, keep, rank, budget, None, false)
                } else {
                    let future = oracle_pool
                        .clone()
                        .simulate_quote_after_check(planned, keep, rank, budget, None, false);
                    future.and_then(|f| {
                        let cands: BTreeSet<_> = f.snapshots.iter().copied().collect();
                        let mut cur = oracle_pool.simulate_quote_after_check(
                            rows,
                            keep,
                            rank,
                            budget,
                            Some(&cands),
                            false,
                        )?;
                        cur.planned_rows = planned;
                        cur.witness = f.snapshots;
                        Some(cur)
                    })
                };
                assert_eq!(
                    fast, oracle,
                    "parity mismatch aliased={aliased} rows={rows} planned={planned} keep={keep} budget={budget:?}"
                );
                if rows == 1 && planned == 1 {
                    assert_eq!(
                        sims, 0,
                        "single-victim quote (aliased={aliased}, budget={budget:?}) must not run full simulation"
                    );
                }
            }
        }
    }

    #[test]
    fn bench_zero_clone_snapshot_quote_at_9500_checkpoints() {
        let num_snaps = 9_500u32;
        let num_pages = 16_384u32;
        let mut s = super::super::tests::scheduler(1, num_pages, num_snaps);
        let pt = s.capabilities.page_tokens;
        let mut tokens = vec![300u32; pt];
        for i in 0..num_snaps {
            let snap = s.reserve_snapshot(0).unwrap();
            let page = s.free_pages.pop_first().unwrap();
            let mut h = PrefixHistory::new([9; 32]);
            tokens[0] = 100 + (i / 128);
            tokens[1] = 200 + (i % 128);
            h.append(&tokens, &[]).unwrap();
            publish_at(
                &mut s,
                &h,
                None,
                pt as u64,
                vec![page],
                snap,
                crate::cache::RetentionRole::Message,
                u64::from(i) + 1,
            );
        }
        assert_eq!(s.free_snapshot_count(), 0);

        let rank = crate::cache::RetentionRank {
            use_epoch: 100_000,
            role: crate::cache::RetentionRole::Message,
            consumed_tokens: pt as u64,
        };
        let iters = 32usize;
        // Baseline: old unconditional clone + full simulation + full backing scan.
        let t0 = std::time::Instant::now();
        let mut baseline_quote = None;
        for _ in 0..iters {
            let pool = SnapshotQuotePool {
                scheduler: &s,
                fast_alias: None,
                cache: Some(s.cache.clone()),
                backing: Some(s.free_backing()),
                index: None,
                available_pages: s.free_pages.len(),
                free_snapshots: s.free_snapshots.clone(),
                refs: Some(s.page_snapshot_refs.clone()),
            };
            baseline_quote = pool.simulate_quote_after_check(1, 0, rank, None, None, false);
        }
        let old_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        // New zero-clone read-only single-victim quote.
        STORAGE_SIMULATIONS.set(0);
        SNAPSHOT_POOL_CLONES.set(0);
        let t1 = std::time::Instant::now();
        let mut fast_quote = None;
        for _ in 0..iters {
            fast_quote = s.quote_snapshots(1, 0, rank);
        }
        let new_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

        assert_eq!(fast_quote, baseline_quote);
        assert_eq!(STORAGE_SIMULATIONS.get(), 0);
        assert_eq!(SNAPSHOT_POOL_CLONES.get(), 0);
        eprintln!(
            "BENCH_SNAPSHOT_QUOTE_9500: old_clone={old_us:.1}us new_zero_clone={new_us:.1}us speedup={:.2}x",
            old_us / new_us.max(0.01)
        );
    }

    #[test]
    fn readonly_snapshot_index_matches_unindexed_across_disjoint_and_overlapping_layouts() {
        let layouts: &[(&str, u32, Vec<std::ops::Range<u32>>)] = &[
            (
                "disjoint_sorted",
                36,
                (0..12).map(|i| (i * 3)..((i + 1) * 3)).collect(),
            ),
            (
                "disjoint_unsorted_with_empty",
                30,
                vec![
                    18..21,
                    0..0,
                    6..9,
                    24..27,
                    0..3,
                    12..15,
                    9..12,
                    21..24,
                    3..6,
                    15..18,
                    27..30,
                    0..0,
                ],
            ),
            (
                "overlapping",
                24,
                vec![
                    0..4,
                    2..6,
                    1..5,
                    4..8,
                    6..10,
                    7..11,
                    9..13,
                    10..14,
                    12..16,
                    14..18,
                    16..20,
                    18..22,
                ],
            ),
        ];

        for (label, num_pages, ranges) in layouts {
            let num_snaps = ranges.len() as u32;
            let build_scheduler = || {
                let mut s = super::super::tests::scheduler(1, *num_pages, num_snaps);
                s.share_snapshot_pages(ranges).unwrap();
                let pt = s.capabilities.page_tokens;

                // Publish 3 checkpoints so some backing pages are refcounted and evictable,
                // and occupy a couple of pages as live KV so some snapshots are blocked.
                for i in 0..3u32 {
                    let snap = s.reserve_snapshot(0).unwrap();
                    let tail = s.free_pages.pop_last().unwrap();
                    let mut h = PrefixHistory::new([9; 32]);
                    let mut tokens = vec![10u32; pt];
                    tokens[0] = 50 + i;
                    h.append(&tokens, &[]).unwrap();
                    publish_at(
                        &mut s,
                        &h,
                        None,
                        pt as u64,
                        vec![tail],
                        snap,
                        crate::cache::RetentionRole::Message,
                        u64::from(i) + 1,
                    );
                }
                // Occupy 2 arbitrary free pages with live KV (not snapshot-protected) to block aliases.
                let _ = s.free_pages.pop_first();
                let _ = s.free_pages.pop_last();
                s
            };
            let s = build_scheduler();
            let pt = s.capabilities.page_tokens;

            let rank = crate::cache::RetentionRank {
                use_epoch: 99,
                role: crate::cache::RetentionRole::Message,
                consumed_tokens: pt as u64,
            };
            let free_now = s.free_pages.len();
            let keeps = [0, 1, free_now.saturating_sub(6), free_now.saturating_sub(2), free_now, free_now + 1];
            let shapes = [(1, 1), (1, 2), (2, 2), (1, 3), (2, 3), (3, 3)];
            let budgets = [None, Some(0), Some(1024)];

            // 1. Parity inside PlanningScope (including nested re-entrant scope + available_snapshot).
            let mut baseline = Vec::new();
            for &keep in &keeps {
                baseline.push((keep, s.available_snapshot(keep)));
            }
            let mut quote_baseline = Vec::new();
            for &(rows, planned) in &shapes {
                for &keep in &keeps {
                    for &budget in &budgets {
                        quote_baseline.push((
                            rows,
                            planned,
                            keep,
                            budget,
                            s.quote_snapshots_preserving_with_budget(
                                rows, planned, keep, rank, budget,
                            ),
                        ));
                    }
                }
            }
            {
                let _outer = s.checkpoint_planning_scope();
                let _inner = s.checkpoint_planning_scope();
                for &(rows, planned, keep, budget, ref expected) in &quote_baseline {
                    let actual = s.quote_snapshots_preserving_with_budget(
                        rows, planned, keep, rank, budget,
                    );
                    assert_eq!(
                        actual, *expected,
                        "PlanningScope quote mismatch ({label}) rows={rows} planned={planned} keep={keep} budget={budget:?}"
                    );
                }
                for &(keep, expected) in &baseline {
                    assert_eq!(
                        s.available_snapshot(keep),
                        expected,
                        "PlanningScope available_snapshot mismatch ({label}) keep={keep}"
                    );
                }
            }

            // 2. Multi-lane parity: SnapshotQuotePool (indexed) vs unindexed scheduler mutation,
            //    AND quote_snapshots_with_index / apply_snapshot_quote_with_index parity!
            let mut unindexed = build_scheduler();
            let mut indexed = build_scheduler();
            let mut pool = s.snapshot_quote_pool();
            let mut commit_index: Option<ReadonlySnapshotIndex> = None;
            for lane in 0..8 {
                let (rows, planned) = if lane % 2 == 0 { (1, 2) } else { (1, 1) };
                let q_unindexed = unindexed.quote_snapshots_preserving_with_budget(
                    rows, planned, 0, rank, None,
                );
                let q_pool = pool.quote_snapshots_preserving_with_budget(
                    rows, planned, 0, rank, None,
                );
                let q_indexed = indexed.quote_snapshots_with_index(
                    &mut commit_index,
                    rows,
                    planned,
                    0,
                    rank,
                    None,
                );
                assert_eq!(q_pool, q_unindexed, "pool mismatch ({label}) lane={lane}");
                assert_eq!(q_indexed, q_unindexed, "commit_index mismatch ({label}) lane={lane}");
                if let Some(ref q) = q_unindexed {
                    pool.apply_quote(q);
                    let r_u = unindexed.apply_snapshot_quote(q).unwrap();
                    let r_i = indexed
                        .apply_snapshot_quote_with_index(&mut commit_index, q)
                        .unwrap();
                    assert_eq!(r_i, r_u, "apply mismatch ({label}) lane={lane}");
                    assert_eq!(indexed.free_pages, unindexed.free_pages);
                    assert_eq!(indexed.free_snapshots, unindexed.free_snapshots);
                    assert_eq!(indexed.page_snapshot_refs, unindexed.page_snapshot_refs);
                }
            }
        }
    }

    #[test]
    fn reentrant_planning_scope_and_commit_index_bound_page_visits_at_c512_scale() {
        // Exact dual-catalog C512 aliased pool geometry: 101,091 KV pages,
        // 3,062 shared snapshots of 33 pages each.
        let num_pages = 101_091u32;
        let num_snaps = 3_062u32;
        let mut s = super::super::tests::scheduler(1, num_pages, num_snaps);
        let ranges: Vec<std::ops::Range<u32>> = (0..num_snaps)
            .map(|i| (i * 33)..((i + 1) * 33))
            .collect();
        s.share_snapshot_pages(&ranges).unwrap();
        // Simulate ~30,000 pages occupied by active KV (blocking the first 900 aliases)
        // and ~70,000 free pages remaining across the rest of the pool.
        for page in 0..30_000u32 {
            s.free_pages.remove(&PageId(page));
        }

        let rank = crate::cache::RetentionRank {
            use_epoch: 1,
            role: crate::cache::RetentionRole::Endpoint,
            consumed_tokens: 8_192,
        };
        let expected_quote = s
            .quote_snapshots_preserving_with_budget(1, 2, 0, rank, Some(8_192))
            .unwrap();

        // 1. Re-entrant PlanningScope: 6 packed-prefill candidates × 128 waiting slots
        //    (1,536 quotes) + a 32-lane SnapshotQuotePool must build the index ONCE.
        SNAPSHOT_PAGE_VISITS.set(0);
        let t0 = std::time::Instant::now();
        {
            let _outer = s.checkpoint_planning_scope();
            for _candidate in 0..6 {
                let _inner = s.checkpoint_planning_scope();
                for _slot in 0..128 {
                    let q = s
                        .quote_snapshots_preserving_with_budget(1, 2, 0, rank, Some(8_192))
                        .unwrap();
                    assert_eq!(q, expected_quote);
                }
            }
            let mut pool = s.snapshot_quote_pool();
            for lane in 0..32u32 {
                let q = pool
                    .quote_snapshots_preserving_with_budget(1, 2, 0, rank, Some(8_192))
                    .unwrap();
                assert_eq!(q.snapshots.len(), 1);
                assert_eq!(q.snapshots[0], SnapshotId(expected_quote.snapshots[0].0 + lane));
                pool.apply_quote(&q);
            }
        }
        let planning_us = t0.elapsed().as_secs_f64() * 1e6;
        assert_eq!(
            SNAPSHOT_PAGE_VISITS.get(),
            num_pages as usize,
            "re-entrant PlanningScope + 32-lane SnapshotQuotePool must scan pages exactly once"
        );

        // 2. Commit phase: 32 lanes of quote + apply through a shared commit_index
        //    must also scan pages exactly once.
        SNAPSHOT_PAGE_VISITS.set(0);
        let t1 = std::time::Instant::now();
        let mut commit_index: Option<ReadonlySnapshotIndex> = None;
        for lane in 0..32u32 {
            let q = s
                .quote_snapshots_with_index(&mut commit_index, 1, 2, 0, rank, Some(8_192))
                .unwrap();
            assert_eq!(q.snapshots, vec![SnapshotId(expected_quote.snapshots[0].0 + lane)]);
            let reserved = s
                .apply_snapshot_quote_with_index(&mut commit_index, &q)
                .unwrap()
                .unwrap();
            assert_eq!(reserved, q.snapshots);
        }
        let commit_us = t1.elapsed().as_secs_f64() * 1e6;
        assert_eq!(
            SNAPSHOT_PAGE_VISITS.get(),
            num_pages as usize,
            "32-lane commit_checkpoint_plans must scan pages exactly once"
        );
        eprintln!(
            "BENCH_C512_SNAPSHOT_INDEX: planning_6x128_plus_32lanes={planning_us:.1}us commit_32lanes={commit_us:.1}us"
        );
    }

    #[test]
    fn zero_clone_multi_victim_overlay_matches_full_simulation_oracle_across_layouts() {
        let layouts: &[(&str, Vec<std::ops::Range<u32>>)] = &[
            (
                "disjoint_4",
                (0..16u32).map(|i| (i * 4)..((i + 1) * 4)).collect(),
            ),
            (
                "overlap1_5",
                (0..16u32).map(|i| (i * 4)..((i + 1) * 4 + 1).min(64)).collect(),
            ),
            (
                "dense_shared_and_empty",
                vec![
                    0..0,
                    0..8,
                    0..8,
                    4..12,
                    4..12,
                    8..16,
                    8..16,
                    12..20,
                    16..24,
                    20..28,
                    24..32,
                    28..36,
                    32..40,
                    36..44,
                    40..48,
                    44..52,
                ],
            ),
        ];

        for (label, ranges) in layouts {
            let build = || {
                let mut s = super::super::tests::scheduler(8, 64, 16);
                let pt = s.capabilities.page_tokens;
                s.share_snapshot_pages(ranges).unwrap();
                let mut epoch = 1u64;
                for root_idx in 0..3u32 {
                    let mut h = PrefixHistory::new([9; 32]);
                    let mut parent = None;
                    let mut consumed = 0u64;
                    for depth in 0..3u32 {
                        let Some(snap) = s.reserve_snapshot(2) else {
                            break;
                        };
                        let page = s.free_pages.pop_last().unwrap();
                        let mut toks = vec![10 + root_idx * 10 + depth; pt];
                        toks[0] = 500 + root_idx * 100 + depth;
                        h.append(&toks, &[]).unwrap();
                        consumed += pt as u64;
                        let role = match depth {
                            0 => crate::cache::RetentionRole::Anchor,
                            1 => crate::cache::RetentionRole::Message,
                            _ => crate::cache::RetentionRole::Endpoint,
                        };
                        let id = publish_at(
                            &mut s,
                            &h,
                            parent,
                            consumed,
                            vec![page],
                            snap,
                            role,
                            epoch,
                        );
                        if depth == 0 && root_idx == 1 {
                            let _ = s.cache.touch_hit(id, epoch);
                        }
                        if depth == 1 && root_idx == 0 {
                            if let Some(branch_snap) = s.reserve_snapshot(2) {
                                let bpage = s.free_pages.pop_last().unwrap();
                                let mut bh = h.clone();
                                let mut btoks = vec![99; pt];
                                btoks[0] = 9999;
                                bh.append(&btoks, &[]).unwrap();
                                let _ = publish_at(
                                    &mut s,
                                    &bh,
                                    Some(id),
                                    consumed + pt as u64,
                                    vec![bpage],
                                    branch_snap,
                                    crate::cache::RetentionRole::Endpoint,
                                    epoch + 1,
                                );
                                epoch += 1;
                            }
                        }
                        parent = Some(id);
                        epoch += 1;
                    }
                }
                while s.free_pages.len() > 2 {
                    s.free_pages.pop_first();
                }
                s
            };

            let s = build();
            let pt = s.capabilities.page_tokens;
            let rank = crate::cache::RetentionRank {
                use_epoch: 1000,
                role: crate::cache::RetentionRole::Endpoint,
                consumed_tokens: (pt * 4) as u64,
            };

            let oracle_quote = |sched: &RequestScheduler,
                                rows: usize,
                                planned: usize,
                                keep: usize,
                                budget: Option<u64>|
             -> Option<SnapshotQuote> {
                let mut pool = sched.snapshot_quote_pool_for_simulation(None);
                pool.cache = Some(sched.cache.clone());
                if rows == planned {
                    pool.simulate_quote_after_check(rows, keep, rank, budget, None, false)
                } else {
                    let fut = pool
                        .clone()
                        .simulate_quote_after_check(planned, keep, rank, budget, None, false)?;
                    let cands: BTreeSet<_> = fut.snapshots.iter().copied().collect();
                    let mut cur = pool.simulate_quote_after_check(
                        rows,
                        keep,
                        rank,
                        budget,
                        Some(&cands),
                        false,
                    )?;
                    cur.planned_rows = planned;
                    cur.witness = fut.snapshots;
                    Some(cur)
                }
            };

            for &(rows, planned) in &[(1, 1), (1, 2), (2, 2), (1, 3), (3, 3)] {
                for &keep in &[0, 3, 6, 12] {
                    for &budget in &[None, Some(0), Some(10), Some(1000)] {
                        let expected = oracle_quote(&s, rows, planned, keep, budget);
                        STORAGE_SIMULATIONS.set(0);
                        SNAPSHOT_POOL_CLONES.set(0);
                        let actual_unscoped =
                            s.quote_snapshots_preserving_with_budget(rows, planned, keep, rank, budget);
                        assert_eq!(
                            actual_unscoped, expected,
                            "{label} unscoped mismatch rows={rows} planned={planned} keep={keep} budget={budget:?}"
                        );
                        assert_eq!(STORAGE_SIMULATIONS.get(), 0);
                        assert_eq!(SNAPSHOT_POOL_CLONES.get(), 0);

                        let _scope = s.checkpoint_planning_scope();
                        STORAGE_SIMULATIONS.set(0);
                        SNAPSHOT_POOL_CLONES.set(0);
                        let actual_scoped =
                            s.quote_snapshots_preserving_with_budget(rows, planned, keep, rank, budget);
                        assert_eq!(
                            actual_scoped, expected,
                            "{label} scoped mismatch rows={rows} planned={planned} keep={keep} budget={budget:?}"
                        );
                        assert_eq!(
                            s.can_quote_snapshots_preserving_with_budget(rows, planned, keep, rank, budget),
                            expected.is_some(),
                            "{label} can_quote parity mismatch"
                        );
                        assert_eq!(STORAGE_SIMULATIONS.get(), 0);
                        assert_eq!(SNAPSHOT_POOL_CLONES.get(), 0);
                    }
                }
            }

            let mut ref_sched = build();
            let mut idx_sched = build();
            let mut commit_index: Option<ReadonlySnapshotIndex> = None;
            let _scope = s.checkpoint_planning_scope();
            let mut fast_pool = s.snapshot_quote_pool();
            let mut ref_pool = s.snapshot_quote_pool_for_simulation(None);
            for lane in 0..8 {
                let (rows, planned) = if lane % 2 == 0 { (1, 2) } else { (1, 1) };
                let budget = if lane % 3 == 0 { Some(500) } else { None };
                let q_ref = oracle_quote(&ref_sched, rows, planned, 0, budget);
                STORAGE_SIMULATIONS.set(0);
                SNAPSHOT_POOL_CLONES.set(0);
                let q_fast_pool =
                    fast_pool.quote_snapshots_preserving_with_budget(rows, planned, 0, rank, budget);
                assert_eq!(STORAGE_SIMULATIONS.get(), 0);
                assert_eq!(SNAPSHOT_POOL_CLONES.get(), 0);
                let q_ref_pool =
                    ref_pool.quote_snapshots_preserving_with_budget(rows, planned, 0, rank, budget);
                let q_commit = idx_sched.quote_snapshots_with_index(
                    &mut commit_index,
                    rows,
                    planned,
                    0,
                    rank,
                    budget,
                );
                assert_eq!(q_fast_pool, q_ref, "{label} fast_pool lane {lane}");
                assert_eq!(q_ref_pool, q_ref, "{label} ref_pool lane {lane}");
                assert_eq!(q_commit, q_ref, "{label} commit_index lane {lane}");
                if let Some(ref q) = q_ref {
                    fast_pool.apply_quote(q);
                    ref_pool.apply_quote(q);
                    let r_ref = ref_sched.apply_snapshot_quote(q).unwrap();
                    let r_idx = idx_sched
                        .apply_snapshot_quote_with_index(&mut commit_index, q)
                        .unwrap();
                    assert_eq!(r_idx, r_ref, "{label} apply lane {lane}");
                    assert_eq!(idx_sched.free_pages, ref_sched.free_pages);
                    assert_eq!(idx_sched.free_snapshots, ref_sched.free_snapshots);
                    assert_eq!(idx_sched.page_snapshot_refs, ref_sched.page_snapshot_refs);
                }
            }
        }
    }

    #[test]
    fn c512_saturated_real_trace_quoting_stays_zero_clone_and_single_scan() {
        for (layout_name, overlap) in [("disjoint_33", 0u32), ("overlap1_34", 1u32)] {
            let num_pages = 101_091u32;
            let num_snaps = 3_062u32;
            let mut s = super::super::tests::scheduler(128, num_pages, num_snaps);
            let pt = s.capabilities.page_tokens;
            let ranges: Vec<std::ops::Range<u32>> = (0..num_snaps)
                .map(|i| {
                    let start = i * 33;
                    let end = ((i + 1) * 33 + overlap).min(num_pages);
                    start..end
                })
                .collect();
            s.share_snapshot_pages(&ranges).unwrap();
            assert!(s.snapshot_alias_index.all_snapshots_have_exclusive_page);

            let mut published = 0usize;
            let target_checkpoints = 2_323usize;
            let target_free = 25usize;
            'outer: for trace in 0..200u32 {
                let mut h = PrefixHistory::new([9; 32]);
                let mut parent = None;
                let mut total_toks = 0u64;
                for turn in 0..14u32 {
                    if published >= target_checkpoints || s.free_pages.len() <= target_free + 45 {
                        break 'outer;
                    }
                    let snap = SnapshotId(published as u32);
                    if !s.free_snapshots.contains(&snap) {
                        break 'outer;
                    }
                    s.reserve_snapshot_id(snap);
                    let mut tail = Vec::new();
                    let pages_here = if turn == 0 { 16 } else { 8 };
                    for _ in 0..pages_here {
                        if s.free_pages.len() <= target_free {
                            break;
                        }
                        if let Some(p) = s.free_pages.pop_last() {
                            tail.push(p);
                        }
                    }
                    if tail.is_empty() {
                        s.release_snapshot(snap);
                        break 'outer;
                    }
                    let mut toks = vec![100 + trace * 100 + turn; tail.len() * pt];
                    toks[0] = trace * 1000 + turn + 1;
                    h.append(&toks, &[]).unwrap();
                    total_toks += toks.len() as u64;
                    let role = if turn % 2 == 0 {
                        crate::cache::RetentionRole::Anchor
                    } else {
                        crate::cache::RetentionRole::Endpoint
                    };
                    let id = s
                        .cache
                        .publish_with_retention(
                            &h,
                            &Publication {
                                parent,
                                consumed_tokens: total_toks,
                                tail_pages: tail,
                                snapshot: StateSnapshot {
                                    id: snap,
                                    consumed_tokens: total_toks,
                                },
                                ready_after: Fence(0),
                            },
                            role,
                            (published as u64) + 1,
                        )
                        .unwrap()
                        .id();
                    if turn % 3 == 0 {
                        let _ = s.cache.touch_hit(id, (published as u64) + 1);
                    }
                    parent = Some(id);
                    published += 1;
                }
            }
            while s.free_pages.len() > target_free {
                s.free_pages.pop_first();
            }

            let rank = crate::cache::RetentionRank {
                use_epoch: 100_000,
                role: crate::cache::RetentionRole::Endpoint,
                consumed_tokens: 20_000,
            };

            SNAPSHOT_POOL_CLONES.set(0);
            STORAGE_SIMULATIONS.set(0);
            SNAPSHOT_PAGE_VISITS.set(0);
            {
                let _scope = s.checkpoint_planning_scope();
                for _slot in 0..32 {
                    assert!(s.can_quote_snapshots_preserving_with_budget(
                        1,
                        2,
                        0,
                        rank,
                        Some(1500),
                    ));
                    assert!(s.can_quote_snapshots_preserving_with_budget(
                        1,
                        3,
                        0,
                        rank,
                        Some(1500),
                    ));
                }
                let mut pool = s.snapshot_quote_pool();
                for lane in 0..32usize {
                    let (rows, planned, budget) = if lane % 2 == 0 {
                        (1, 2, Some(2000))
                    } else {
                        (1, 1, None)
                    };
                    let q = pool
                        .quote_snapshots_preserving_with_budget(rows, planned, 0, rank, budget)
                        .unwrap();
                    pool.apply_quote(&q);
                }
            }
            assert_eq!(SNAPSHOT_POOL_CLONES.get(), 0, "{layout_name}: zero pool clones");
            assert_eq!(STORAGE_SIMULATIONS.get(), 0, "{layout_name}: zero full simulations");
            assert_eq!(
                SNAPSHOT_PAGE_VISITS.get(),
                num_pages as usize,
                "{layout_name}: exactly one 101k-page scan for entire saturated C512 wave"
            );

            SNAPSHOT_POOL_CLONES.set(0);
            STORAGE_SIMULATIONS.set(0);
            SNAPSHOT_PAGE_VISITS.set(0);
            let mut commit_index: Option<ReadonlySnapshotIndex> = None;
            for lane in 0..32usize {
                let (rows, planned, budget) = if lane % 2 == 0 {
                    (1, 2, Some(2000))
                } else {
                    (1, 1, None)
                };
                let q = s
                    .quote_snapshots_with_index(&mut commit_index, rows, planned, 0, rank, budget)
                    .unwrap();
                let res = s
                    .apply_snapshot_quote_with_index(&mut commit_index, &q)
                    .unwrap()
                    .unwrap();
                assert_eq!(res.len(), rows);
            }
            assert_eq!(SNAPSHOT_POOL_CLONES.get(), 0);
            assert_eq!(STORAGE_SIMULATIONS.get(), 0);
            assert_eq!(
                SNAPSHOT_PAGE_VISITS.get(),
                num_pages as usize,
                "{layout_name}: 32 evicting commit lanes must scan 101k pages exactly once"
            );
        }
    }

    #[test]
    fn page_pressure_and_overlay_preserve_shared_branch_tier_parity() {
        use crate::cache::RetentionRole;
        let mut s = super::super::tests::scheduler(2, 32, 6);
        // Six disjoint aliased snapshots (2 backing pages each) so page pressure
        // triggers `page_pressure_victim_priority` and the zero-clone overlay path.
        s.share_snapshot_pages(&[18..20, 20..22, 22..24, 24..26, 26..28, 28..30])
            .unwrap();
        for snap in 0..6u32 {
            s.reserve_snapshot_id(SnapshotId(snap));
        }

        // 1. Shared root preamble (s0, 4 pages = 256 tok), hit via touch_hit.
        let root_hist = history_fill(1, 256);
        let root = publish_at(
            &mut s,
            &root_hist,
            None,
            256,
            vec![PageId(0), PageId(1), PageId(2), PageId(3)],
            SnapshotId(0),
            RetentionRole::Anchor,
            1,
        );
        s.cache.touch_hit(root, 2).unwrap();
        s.cache.pin(root).unwrap();

        // 2. Branched anchor (s1, epoch 3) with two children: ephemeral branch (s2, epoch 4)
        //    and pinned next-turn anchor (s3, epoch 6).
        let mut anc_hist = root_hist.clone();
        anc_hist.append(&[10; 64], &[]).unwrap();
        let anchor = publish_at(
            &mut s,
            &anc_hist,
            Some(root),
            320,
            vec![PageId(4)],
            SnapshotId(1),
            RetentionRole::Anchor,
            3,
        );
        let mut ep0_hist = anc_hist.clone();
        ep0_hist.append(&[11; 64], &[]).unwrap();
        let ep0 = publish_at(
            &mut s,
            &ep0_hist,
            Some(anchor),
            384,
            vec![PageId(5)],
            SnapshotId(2),
            RetentionRole::Endpoint,
            4,
        );
        s.cache.touch_hit(anchor, 5).unwrap();
        let mut next_anc_hist = anc_hist.clone();
        next_anc_hist.append(&[12; 64], &[]).unwrap();
        let next_anchor = publish_at(
            &mut s,
            &next_anc_hist,
            Some(anchor),
            384,
            vec![PageId(6)],
            SnapshotId(3),
            RetentionRole::Anchor,
            6,
        );
        s.cache.pin(next_anchor).unwrap();

        // Evict ep0 so `anchor` is now a single-child compaction candidate (Tier 2, epoch 5).
        let ev = s.cache.evict_checkpoint(ep0).unwrap();
        let upd = s.cache.advance_completed(s.completed).unwrap();
        s.apply_completion(upd);
        assert_eq!(ev.checkpoint, ep0);
        assert_eq!(s.cache.checkpoint(anchor).unwrap().protection_tier(), 2);

        // 3. Newer speculative leaf (s4, epoch 20, Tier 1: inherits from root, 0 children).
        let mut spec_hist = root_hist.clone();
        spec_hist.append(&[20; 64], &[]).unwrap();
        let spec_leaf = publish_at(
            &mut s,
            &spec_hist,
            Some(root),
            320,
            vec![PageId(7)],
            SnapshotId(4),
            RetentionRole::Endpoint,
            20,
        );
        assert_eq!(s.cache.checkpoint(spec_leaf).unwrap().protection_tier(), 1);

        // 4. Even newer probationary scan (s5, epoch 30, Tier 0: 256 * 2 < 576).
        let mut scan_hist = root_hist.clone();
        scan_hist.append(&[30; 576], &[]).unwrap();
        let scan_leaf = publish_at(
            &mut s,
            &scan_hist,
            Some(root),
            832,
            vec![
                PageId(8),
                PageId(9),
                PageId(10),
                PageId(11),
                PageId(12),
                PageId(13),
                PageId(14),
                PageId(15),
                PageId(16),
            ],
            SnapshotId(5),
            RetentionRole::Endpoint,
            30,
        );
        assert_eq!(s.cache.checkpoint(scan_leaf).unwrap().protection_tier(), 0);

        // Drain free pages so page pressure forces multi-victim eviction.
        // Release s2 back to free pool first (evicted above) then re-occupy it or keep 1 free
        // snapshot while demanding keep_pages > available_pages so 2 victims are required.
        let held = std::mem::take(&mut s.free_pages);
        let rank = crate::cache::RetentionRank {
            use_epoch: 100,
            role: RetentionRole::Anchor,
            consumed_tokens: 1024,
        };
        let keep_pages = 12; // scan_leaf frees 9+2=11 < 12, so a 2nd victim (spec_leaf, NOT anchor!) is required.
        let reference = reference_simulate(&s, 1, keep_pages, rank, None).unwrap();
        assert_eq!(
            reference.victims,
            vec![scan_leaf, spec_leaf],
            "reference oracle must evict Tier 0 scan then Tier 1 speculative leaf, preserving Tier 2 shared-branch anchor"
        );
        let fast = {
            let _scope = s.checkpoint_planning_scope();
            let pool = s.snapshot_quote_pool();
            pool.quote_snapshots(1, keep_pages, rank).unwrap()
        };
        assert_eq!(
            fast, reference,
            "zero-clone overlay/catalog quote must match reference oracle bit-for-bit across all 3 protection tiers"
        );
        s.cache.unpin(next_anchor).unwrap();
        s.cache.unpin(root).unwrap();
        s.free_pages.extend(held);
    }

    #[test]
    fn dedicated_page_pressure_evicts_page_bearing_leaves_and_protects_pinned_ancestors() {
        // Dedicated (unaliased) pool: snapshot_pages is empty (same mode as host-snapshot rows).
        let mut s = super::super::tests::scheduler(2, 16, 8);
        assert!(s.snapshot_pages.is_empty());
        for snap in 0..4u32 {
            s.reserve_snapshot_id(SnapshotId(snap));
        }
        // Take specific pages for deterministic assertions.
        for p in 0..8u32 {
            assert!(s.free_pages.remove(&PageId(p)));
        }

        // Chain A (older epoch 1 -> 2): interior anchor `anc` with 1 pinned child `pinned_leaf`.
        // Compacting `anc` frees 0 KV pages because its pages move to `pinned_leaf`.
        let hist_a = history_fill(1, 256);
        let anc = publish_at(
            &mut s,
            &hist_a,
            None,
            128,
            vec![PageId(0), PageId(1)],
            SnapshotId(0),
            RetentionRole::Anchor,
            1,
        );
        let pinned_leaf = publish_at(
            &mut s,
            &hist_a,
            Some(anc),
            256,
            vec![PageId(2), PageId(3)],
            SnapshotId(1),
            RetentionRole::Endpoint,
            2,
        );
        s.cache.pin(pinned_leaf).unwrap();

        // Chain B (newer epoch 10): unpinned page-bearing leaf owning 2 KV pages.
        let hist_b = history_fill(2, 128);
        let page_leaf = publish_at(
            &mut s,
            &hist_b,
            None,
            128,
            vec![PageId(4), PageId(5)],
            SnapshotId(2),
            RetentionRole::Endpoint,
            10,
        );

        // Chain C (older epoch 3): unpinned single-child interior anchor -> unpinned leaf (epoch 12).
        let hist_c = history_fill(3, 128);
        let unpinned_anc = publish_at(
            &mut s,
            &hist_c,
            None,
            64,
            vec![PageId(6)],
            SnapshotId(3),
            RetentionRole::Anchor,
            3,
        );
        s.reserve_snapshot_id(SnapshotId(4));
        let unpinned_child = publish_at(
            &mut s,
            &hist_c,
            Some(unpinned_anc),
            128,
            vec![PageId(7)],
            SnapshotId(4),
            RetentionRole::Endpoint,
            12,
        );

        // Drain all remaining free pages so KV page pressure is active while free snapshots exist.
        let held = std::mem::take(&mut s.free_pages);
        assert!(s.free_snapshots.len() >= 3);

        // Step 1: Under dedicated page pressure (need_pages=2, need_snapshots=0), must evict
        // `page_leaf` (epoch 10, frees 2 KV pages immediately) instead of compacting older
        // interior `anc` (epoch 1) or `unpinned_anc` (epoch 3) for 0 KV pages.
        let first = s.evict_for_pressure(2, 0, true);
        assert_eq!(first.retired.len(), 1);
        assert_eq!(first.retired[0].checkpoint, page_leaf);
        assert_eq!(first.pages_scheduled, 2);
        assert!(s.cache.checkpoint(anc).is_ok());
        assert!(s.cache.checkpoint(unpinned_anc).is_ok());
        let upd = s.cache.advance_completed(s.completed).unwrap();
        s.apply_completion(upd);
        assert_eq!(s.free_pages.len(), 2);

        // Drain those 2 pages again and evict once more: must evict `unpinned_child` (epoch 12,
        // frees PageId(7)) before `unpinned_anc` (epoch 3, 0 pages).
        let held2 = std::mem::take(&mut s.free_pages);
        let second = s.evict_for_pressure(1, 0, true);
        assert_eq!(second.retired[0].checkpoint, unpinned_child);
        assert_eq!(second.pages_scheduled, 1);
        let upd = s.cache.advance_completed(s.completed).unwrap();
        s.apply_completion(upd);
        let held3 = std::mem::take(&mut s.free_pages);

        // Now `unpinned_anc` became a page-bearing leaf (`child_count == 0`, owns PageId(6)):
        // evicting it frees PageId(6), leaving ONLY `anc -> pinned_leaf` (`anc.pins == 1`).
        let third = s.evict_for_pressure(1, 0, true);
        assert_eq!(third.retired[0].checkpoint, unpinned_anc);
        assert_eq!(third.pages_scheduled, 1);
        let upd = s.cache.advance_completed(s.completed).unwrap();
        s.apply_completion(upd);
        let held4 = std::mem::take(&mut s.free_pages);

        // Step 2: Only `anc` (`pins == 1, child_count == 1`) remains evictable. Under pure
        // page pressure (`need_pages > 0, need_snapshots == 0`), `evict_for_pressure` must
        // refuse to compact `anc` (0 KV pages possible) and `ensure_resources(1, 0)` must
        // latch `pinned_eviction_pressure` without destroying `anc`.
        let fourth = s.evict_for_pressure(1, 0, true);
        assert!(
            fourth.retired.is_empty(),
            "dedicated page pressure must skip pins > 0 single-child ancestors"
        );
        assert!(s.cache.checkpoint(anc).is_ok());
        assert!(!s.pinned_eviction_pressure);
        assert!(s.ensure_resources(1, 0).is_err());
        assert!(s.pinned_eviction_pressure);
        assert!(s.cache.checkpoint(anc).is_ok());

        // Step 3: Snapshot-only pressure (`need_pages == 0, need_snapshots == 1`) must still
        // compact `anc` to reclaim its snapshot slot while preserving `pinned_leaf`'s KV chain.
        let snap_ev = s.evict_for_pressure(0, 1, false);
        assert_eq!(snap_ev.retired.len(), 1);
        assert_eq!(snap_ev.retired[0].checkpoint, anc);
        assert_eq!(snap_ev.retired[0].heir, Some(pinned_leaf));
        assert_eq!(
            s.cache.page_chain(pinned_leaf).unwrap(),
            vec![PageId(0), PageId(1), PageId(2), PageId(3)]
        );

        s.cache.unpin(pinned_leaf).unwrap();
        s.free_pages.extend(held);
        s.free_pages.extend(held2);
        s.free_pages.extend(held3);
        s.free_pages.extend(held4);
    }

    #[test]
    fn dedicated_quote_overlay_fallback_and_reference_match_under_page_and_snapshot_pressure() {
        // Dedicated (unaliased) pool with mixed protection tiers and single-child interior anchors.
        let mut s = super::super::tests::scheduler(2, 24, 6);
        assert!(s.snapshot_pages.is_empty());
        for snap in 0..6u32 {
            s.reserve_snapshot_id(SnapshotId(snap));
        }
        for p in 0..16u32 {
            assert!(s.free_pages.remove(&PageId(p)));
        }

        // Shared root (s0, Tier 2, pinned).
        let root_hist = history_fill(1, 128);
        let root = publish_at(
            &mut s,
            &root_hist,
            None,
            128,
            vec![PageId(0), PageId(1)],
            SnapshotId(0),
            RetentionRole::Anchor,
            1,
        );
        s.cache.touch_hit(root, 2).unwrap();
        s.cache.pin(root).unwrap();

        // Older Tier-1 single-child interior anchor `anc` (s1, epoch 3) -> pinned child `child` (s2, epoch 4).
        let mut anc_hist = root_hist.clone();
        anc_hist.append(&[10; 64], &[]).unwrap();
        let anc = publish_at(
            &mut s,
            &anc_hist,
            Some(root),
            192,
            vec![PageId(2)],
            SnapshotId(1),
            RetentionRole::Anchor,
            3,
        );
        let mut child_hist = anc_hist.clone();
        child_hist.append(&[11; 64], &[]).unwrap();
        let child = publish_at(
            &mut s,
            &child_hist,
            Some(anc),
            256,
            vec![PageId(3)],
            SnapshotId(2),
            RetentionRole::Anchor,
            4,
        );
        s.cache.pin(child).unwrap();

        // Newer Tier-1 unpinned leaf (s3, epoch 20, 2 pages).
        let mut leaf1_hist = root_hist.clone();
        leaf1_hist.append(&[20; 128], &[]).unwrap();
        let leaf1 = publish_at(
            &mut s,
            &leaf1_hist,
            Some(root),
            256,
            vec![PageId(4), PageId(5)],
            SnapshotId(3),
            RetentionRole::Endpoint,
            20,
        );
        assert_eq!(s.cache.checkpoint(leaf1).unwrap().protection_tier(), 1);

        // Even newer Tier-0 probationary scan leaf (s4, epoch 30, 5 pages: 128 * 2 < 320).
        let mut scan_hist = root_hist.clone();
        scan_hist.append(&[30; 320], &[]).unwrap();
        let scan_leaf = publish_at(
            &mut s,
            &scan_hist,
            Some(root),
            448,
            vec![PageId(6), PageId(7), PageId(8), PageId(9), PageId(10)],
            SnapshotId(4),
            RetentionRole::Endpoint,
            30,
        );
        assert_eq!(s.cache.checkpoint(scan_leaf).unwrap().protection_tier(), 0);

        // Another Tier-0 probationary leaf (s5, epoch 35, 5 pages).
        let mut scan2_hist = root_hist.clone();
        scan2_hist.append(&[31; 320], &[]).unwrap();
        let scan_leaf2 = publish_at(
            &mut s,
            &scan2_hist,
            Some(root),
            448,
            vec![PageId(11), PageId(12), PageId(13), PageId(14), PageId(15)],
            SnapshotId(5),
            RetentionRole::Endpoint,
            35,
        );
        assert_eq!(s.cache.checkpoint(scan_leaf2).unwrap().protection_tier(), 0);

        let rank = crate::cache::RetentionRank {
            use_epoch: 100,
            role: RetentionRole::Anchor,
            consumed_tokens: 1024,
        };

        // Case 1: Dedicated page pressure (`available_pages = 0 < keep_pages = 11`).
        // Must evict Tier-0 `scan_leaf` (5p), Tier-0 `scan_leaf2` (5p), then Tier-1 `leaf1` (2p)
        // = 12 pages >= 11, NEVER compacting older interior `anc` (0 pages).
        let held = std::mem::take(&mut s.free_pages);
        let ref_page = reference_simulate(&s, 1, 11, rank, None).unwrap();
        assert_eq!(ref_page.victims, vec![scan_leaf, scan_leaf2, leaf1]);
        let fast_page = {
            let _scope = s.checkpoint_planning_scope();
            s.snapshot_quote_pool().quote_snapshots(1, 11, rank).unwrap()
        };
        let fallback_page = s
            .snapshot_quote_pool()
            .simulate_quote_after_check(1, 11, rank, None, None, false)
            .unwrap();
        assert_eq!(fast_page, ref_page);
        assert_eq!(fallback_page, ref_page);

        // Case 2: Dedicated snapshot-only pressure (`available_pages = 8 >= keep_pages = 2`,
        // 0 free snapshots): must follow plain eviction order (Tier-0 `scan_leaf` first),
        // matching all three quote paths bit-for-bit.
        s.free_pages.extend(held);
        let ref_snap = reference_simulate(&s, 1, 2, rank, None).unwrap();
        let fast_snap = {
            let _scope = s.checkpoint_planning_scope();
            s.snapshot_quote_pool().quote_snapshots(1, 2, rank).unwrap()
        };
        let fallback_snap = s
            .snapshot_quote_pool()
            .simulate_quote_after_check(1, 2, rank, None, None, false)
            .unwrap();
        assert_eq!(fast_snap, ref_snap);
        assert_eq!(fallback_snap, ref_snap);

        // Case 3: Pure page-only quote (`rows = 0`, `available_pages = 0 < keep_pages = 13`)
        // vs snapshot+page quote (`rows = 1`, `keep_pages = 13`) when total evictable leaf pages
        // equal 12 and only `pins > 0` interior `anc` remains after all leaves are evicted:
        // - `rows = 0` (`skip_pinned_ancestors = true`): all three quote paths return `None`
        //   without compacting `anc`, matching runtime `evict_for_pressure(1, 0, true)`.
        // - `rows = 1` (`skip_pinned_ancestors = false`, `keep_pages = 12` satisfied, need 4th
        //   snapshot row): all three quote paths compact `anc` as the 4th victim to free its
        //   snapshot row.
        let held3 = std::mem::take(&mut s.free_pages);
        assert_eq!(reference_simulate(&s, 0, 13, rank, None), None);
        {
            let _scope = s.checkpoint_planning_scope();
            assert_eq!(s.snapshot_quote_pool().quote_snapshots(0, 13, rank), None);
        }
        assert_eq!(
            s.snapshot_quote_pool()
                .simulate_quote_after_check(0, 13, rank, None, None, false),
            None
        );

        let ref_compact = reference_simulate(&s, 4, 12, rank, None).unwrap();
        assert_eq!(ref_compact.victims, vec![scan_leaf, scan_leaf2, leaf1, anc]);
        let fast_compact = {
            let _scope = s.checkpoint_planning_scope();
            s.snapshot_quote_pool().quote_snapshots(4, 12, rank).unwrap()
        };
        let fallback_compact = s
            .snapshot_quote_pool()
            .simulate_quote_after_check(4, 12, rank, None, None, false)
            .unwrap();
        assert_eq!(fast_compact, ref_compact);
        assert_eq!(fallback_compact, ref_compact);

        // Now verify `rows = 0` with `keep_pages = 12` succeeds by evicting only the 3 leaves
        // (matching `skip_pinned_ancestors = true` without touching `anc`).
        let ref_pages_only = reference_simulate(&s, 0, 12, rank, None).unwrap();
        assert_eq!(ref_pages_only.victims, vec![scan_leaf, scan_leaf2, leaf1]);
        let fast_pages_only = {
            let _scope = s.checkpoint_planning_scope();
            s.snapshot_quote_pool().quote_snapshots(0, 12, rank).unwrap()
        };
        let fallback_pages_only = s
            .snapshot_quote_pool()
            .simulate_quote_after_check(0, 12, rank, None, None, false)
            .unwrap();
        assert_eq!(fast_pages_only, ref_pages_only);
        assert_eq!(fallback_pages_only, ref_pages_only);

        s.free_pages.extend(held3);
        s.cache.unpin(child).unwrap();
        s.cache.unpin(root).unwrap();
    }

    /// Independent full-scan reference for `AliasOverlay::select_snapshots` that never
    /// consults `index.by_cost`, `by_cost_cursor`, or `dirty_base_free_snaps`.
    fn oracle_select_snapshots_full_scan(
        overlay: &AliasOverlay<'_>,
        allowed: Option<&BTreeSet<SnapshotId>>,
        keep_pages: usize,
        count: usize,
    ) -> Option<Vec<SnapshotId>> {
        if overlay.available_pages < keep_pages {
            return None;
        }
        if count == 0 {
            return Some(Vec::new());
        }
        if overlay.free_snapshot_count() < count {
            return None;
        }
        if let Some(al) = allowed
            && al.len() < count
        {
            return None;
        }
        let budget = overlay.available_pages - keep_pages;
        let mut free_candidates: Vec<(usize, SnapshotId)> = Vec::new();
        overlay.for_each_free_candidate(allowed, |id| {
            if overlay.snap_blocked(id.0) == 0 {
                free_candidates.push((overlay.snap_free(id.0) as usize, id));
            }
        });
        if free_candidates.len() < count {
            return None;
        }
        if overlay.alias.ranges_disjoint {
            free_candidates.sort_unstable();
            let mut total = 0usize;
            let mut out = Vec::with_capacity(count);
            for &(cost, id) in &free_candidates[..count] {
                total = total.saturating_add(cost);
                if total > budget {
                    return None;
                }
                out.push(id);
            }
            out.sort_unstable();
            return Some(out);
        }
        // Overlapping count == 1 / 2 exact oracle.
        if count == 1 {
            free_candidates.sort_unstable();
            let (cost, id) = free_candidates[0];
            return (cost <= budget).then(|| vec![id]);
        }
        if count == 2 {
            let mut best: Option<(usize, SnapshotId, SnapshotId)> = None;
            for i in 0..free_candidates.len() {
                for j in (i + 1)..free_candidates.len() {
                    let (ca, a) = free_candidates[i];
                    let (cb, b) = free_candidates[j];
                    let (a, ca, b, cb) = if a < b {
                        (a, ca, b, cb)
                    } else {
                        (b, cb, a, ca)
                    };
                    let ra = &overlay.ranges[a.0 as usize];
                    let rb = &overlay.ranges[b.0 as usize];
                    let lo = ra.start.max(rb.start);
                    let hi = ra.end.min(rb.end);
                    let shared = if lo < hi {
                        (lo..hi).filter(|&p| overlay.backing(p)).count()
                    } else {
                        0
                    };
                    let u = ca + cb - shared;
                    if u <= budget && best.is_none_or(|cur| (u, a, b) < cur) {
                        best = Some((u, a, b));
                    }
                }
            }
            return best.map(|(_, a, b)| vec![a, b]);
        }
        // Greedy oracle for count >= 3 on overlapping layouts.
        let mut cands: Vec<(SnapshotId, usize, bool)> = free_candidates
            .into_iter()
            .map(|(c, id)| (id, c, false))
            .collect();
        let mut selected = Vec::with_capacity(count);
        let mut excluded: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut excluded_pages = 0usize;
        for _ in 0..count {
            let pos = cands
                .iter()
                .enumerate()
                .filter(|(_, (_, _, picked))| !*picked)
                .min_by_key(|&(_, &(id, cost, _))| (cost, id))
                .map(|(p, _)| p)?;
            cands[pos].2 = true;
            let id = cands[pos].0;
            for page in overlay.ranges[id.0 as usize].clone() {
                if overlay.backing(page) && excluded.insert(page) {
                    excluded_pages += 1;
                    if excluded_pages > budget {
                        return None;
                    }
                    for &other in overlay.alias.snapshots_for_page(page as usize) {
                        for item in &mut cands {
                            if item.0.0 == other {
                                item.1 -= 1;
                            }
                        }
                    }
                }
            }
            selected.push(id);
        }
        selected.sort_unstable();
        Some(selected)
    }

    #[test]
    fn alias_overlay_by_cost_and_fast_maps_match_full_scan_oracle() {
        let layouts: &[(&str, u32, Vec<std::ops::Range<u32>>)] = &[
            (
                "disjoint_sorted",
                48,
                (0..16u32).map(|i| (i * 3)..((i + 1) * 3)).collect(),
            ),
            (
                "disjoint_unsorted_with_empty",
                36,
                vec![
                    18..21,
                    0..0,
                    6..9,
                    24..27,
                    0..3,
                    12..15,
                    9..12,
                    21..24,
                    3..6,
                    15..18,
                    27..30,
                    0..0,
                    30..33,
                    33..36,
                ],
            ),
            (
                "overlapping",
                28,
                vec![
                    0..4,
                    2..6,
                    1..5,
                    4..8,
                    6..10,
                    7..11,
                    9..13,
                    10..14,
                    12..16,
                    14..18,
                    16..20,
                    18..22,
                    20..24,
                    22..26,
                ],
            ),
        ];

        let mut seed = 0x51a7_c0de_2241_0001u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 32) as usize
        };

        for (label, num_pages, ranges) in layouts {
            let num_snaps = ranges.len() as u32;
            let mut s = super::super::tests::scheduler(1, *num_pages, num_snaps);
            s.share_snapshot_pages(ranges).unwrap();

            // Pre-reserve several snapshots so base has a mix of free, occupied, and blocked rows.
            let mut occupied: Vec<SnapshotId> = Vec::new();
            for i in 0..4u32 {
                let id = SnapshotId((i * 3) % num_snaps);
                if s.free_snapshots.contains(&id) {
                    s.reserve_snapshot_id(id);
                    occupied.push(id);
                }
            }
            // Occupy a handful of live KV pages (creating blocked snapshots and partial costs).
            let mut live_kv: Vec<PageId> = Vec::new();
            for _ in 0..6 {
                let p = PageId((next() as u32) % *num_pages);
                if s.free_pages.remove(&p) {
                    live_kv.push(p);
                }
            }

            let index = ReadonlySnapshotIndex::build(
                s.free_backing(),
                &s.page_snapshot_refs,
                &s.snapshot_pages,
                &s.snapshot_alias_index,
                &s.free_snapshots,
            );
            assert!(s.snapshot_alias_index.has_page_csr());
            let mut overlay = AliasOverlay::new(
                index,
                &s.snapshot_alias_index,
                &s.snapshot_pages,
                &s.free_snapshots,
                s.free_pages.len(),
            );
            let mut live_occupied = occupied.clone();
            let mut unreleased_kv = live_kv.clone();

            for step in 0..250usize {
                match next() % 5 {
                    0 | 1 => {
                        // Reserve an arbitrary currently-free snapshot.
                        let mut free_now = Vec::new();
                        overlay.for_each_free_candidate(None, |id| free_now.push(id));
                        if !free_now.is_empty() {
                            let id = free_now[next() % free_now.len()];
                            overlay.reserve_snapshot(id);
                            live_occupied.push(id);
                        }
                    }
                    2 => {
                        // Release an arbitrary occupied snapshot (exercises both `removed_free_snaps`
                        // return + `by_cost_cursor` reset AND `added_free_snaps` sorted-Vec insert).
                        if !live_occupied.is_empty() {
                            let idx = next() % live_occupied.len();
                            let id = live_occupied.swap_remove(idx);
                            overlay.release_snapshot(id);
                        }
                    }
                    3 => {
                        // Release a live KV page (dirties free base snapshots and can unblock rows).
                        if !unreleased_kv.is_empty() {
                            let idx = next() % unreleased_kv.len();
                            let page = unreleased_kv.swap_remove(idx);
                            overlay.release_page(page);
                        }
                    }
                    _ => {
                        // Reserve the lowest-cost snapshot chosen by select_snapshots(1), matching
                        // multi-lane wave quoting cadence.
                        if let Some(picked) = overlay.select_snapshots(None, 0, 1) {
                            overlay.reserve_snapshot(picked[0]);
                            live_occupied.push(picked[0]);
                        }
                    }
                }

                // Verify exact `dirty_base_free_snaps` and `by_cost_cursor` invariants.
                let expected_dirty: std::collections::BTreeSet<u32> = (0..num_snaps)
                    .filter(|&sid| {
                        let id = SnapshotId(sid);
                        overlay.is_base_free_and_not_removed(id)
                            && (overlay.snap_free_overrides.contains_key(&sid)
                                || overlay.snap_blocked_overrides.contains_key(&sid))
                    })
                    .collect();
                let actual_dirty: std::collections::BTreeSet<u32> =
                    overlay.dirty_base_free_snaps.iter().copied().collect();
                assert_eq!(
                    actual_dirty, expected_dirty,
                    "dirty_base_free_snaps mismatch ({label}) step={step}"
                );
                assert!(
                    overlay.index.by_cost[..overlay.by_cost_cursor]
                        .iter()
                        .all(|&(_, id)| !overlay.is_free_snapshot(id)),
                    "by_cost_cursor skipped a free snapshot ({label}) step={step}"
                );
                assert!(
                    overlay.added_free_snaps.windows(2).all(|w| w[0] < w[1]),
                    "added_free_snaps not strictly sorted ({label}) step={step}"
                );

                // Verify exact selection parity across count = 1..=4 and tight/loose/exceeded keeps.
                let avail = overlay.available_pages;
                let keeps = [
                    0,
                    avail.saturating_sub(6),
                    avail.saturating_sub(2),
                    avail,
                    avail + 1,
                ];
                let subset: BTreeSet<SnapshotId> = (0..num_snaps)
                    .filter(|_| next().is_multiple_of(2))
                    .map(SnapshotId)
                    .collect();
                for &keep in &keeps {
                    for count in 1..=4usize {
                        assert_eq!(
                            overlay.select_snapshots(None, keep, count),
                            oracle_select_snapshots_full_scan(&overlay, None, keep, count),
                            "select_snapshots(None) mismatch ({label}) step={step} keep={keep} count={count}"
                        );
                        assert_eq!(
                            overlay.select_snapshots(Some(&subset), keep, count),
                            oracle_select_snapshots_full_scan(&overlay, Some(&subset), keep, count),
                            "select_snapshots(Some) mismatch ({label}) step={step} keep={keep} count={count}"
                        );
                    }
                }
            }
        }
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "FastU32Hasher expects a single u32 key write")]
    fn fast_u32_hasher_panics_on_composite_multi_write_in_debug() {
        use std::hash::Hasher as _;
        let mut h = FastU32Hasher::default();
        h.write_u32(1);
        h.write_u32(2);
    }

    #[test]
    fn fast_u32_map_and_set_roundtrip_and_fold_prior_state() {
        let mut map: FastU32Map<u32, u32> = FastU32Map::default();
        let mut set: FastU32Set<SnapshotId> = FastU32Set::default();
        for i in 0..256u32 {
            assert_eq!(map.insert(i, i.wrapping_mul(3)), None);
            assert!(set.insert(SnapshotId(i)));
        }
        assert_eq!(map.len(), 256);
        assert_eq!(set.len(), 256);
        for i in 0..256u32 {
            assert_eq!(map.get(&i), Some(&i.wrapping_mul(3)));
            assert!(set.contains(&SnapshotId(i)));
        }
        assert_eq!(map.remove(&42), Some(126));
        assert!(set.remove(&SnapshotId(42)));
        assert_eq!(map.get(&42), None);
        assert!(!set.contains(&SnapshotId(42)));

        // Verify in release builds (where the debug single-write guard is compiled out)
        // that `FastU32Hasher::write_u32` folds into prior state rather than discarding it.
        #[cfg(not(debug_assertions))]
        {
            use std::hash::Hash as _;
            let mut h1 = FastU32Hasher::default();
            (1u32, 99u32).hash(&mut h1);
            let mut h2 = FastU32Hasher::default();
            (2u32, 99u32).hash(&mut h2);
            assert_ne!(
                h1.finish(),
                h2.finish(),
                "release fallback must fold prior state for composite keys"
            );
        }
    }

    #[test]
    #[ignore = "manual release A/B benchmark (--release -- --ignored --nocapture --test-threads=1)"]
    fn bench_alias_overlay_multi_lane_and_eviction_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        fn build_vmm_pool(
            num_pages: u32,
            num_snaps: u32,
            pages_per_snap: u32,
            blocked_pages: u32,
            published_ckpts: u32,
        ) -> RequestScheduler {
            let mut s = super::super::tests::scheduler(1, num_pages, num_snaps);
            let ranges: Vec<std::ops::Range<u32>> = (0..num_snaps)
                .map(|i| (i * pages_per_snap)..((i + 1) * pages_per_snap).min(num_pages))
                .collect();
            s.share_snapshot_pages(&ranges).unwrap();
            let pt = s.capabilities.page_tokens;
            for i in 0..published_ckpts {
                let snap = SnapshotId(i);
                s.reserve_snapshot_id(snap);
                let tail = s.free_pages.pop_last().unwrap();
                let mut h = PrefixHistory::new([9; 32]);
                let mut tokens = vec![11u32; pt];
                tokens[0] = 100 + i;
                h.append(&tokens, &[]).unwrap();
                publish_at(
                    &mut s,
                    &h,
                    None,
                    pt as u64,
                    vec![tail],
                    snap,
                    crate::cache::RetentionRole::Endpoint,
                    u64::from(i) + 1,
                );
            }
            for page in (published_ckpts * pages_per_snap)
                ..(published_ckpts * pages_per_snap + blocked_pages).min(num_pages)
            {
                s.free_pages.remove(&PageId(page));
            }
            s
        }

        let rank = crate::cache::RetentionRank {
            use_epoch: 100_000,
            role: crate::cache::RetentionRole::Endpoint,
            consumed_tokens: 8_192,
        };

        // 1. Live C1024 (92,387 pages, 2,797 snaps) & C2048 (111,250 pages, 3,371 snaps)
        //    multi-lane SnapshotQuotePool steady-state waves (`quote_snapshots_preserving_with_budget(1, 2)` + `apply_quote`).
        for (label, num_pages, num_snaps, lanes, iters) in [
            (
                "c1024_wave_64lanes_p12",
                92_387u32,
                2_797u32,
                64usize,
                60usize,
            ),
            ("c1024_wave_128lanes_p12", 92_387, 2_797, 128, 40),
            ("c2048_wave_128lanes_p12", 111_250, 3_371, 128, 40),
        ] {
            let s = build_vmm_pool(num_pages, num_snaps, 33, 25_000, 128);
            let _scope = s.checkpoint_planning_scope();
            // Warm up ReadonlySnapshotIndex inside PlanningScope so we measure quoting, not index build.
            let _ = s.snapshot_quote_pool();
            let mut sink = 0u64;
            let t0 = Instant::now();
            for _ in 0..iters {
                let mut pool = s.snapshot_quote_pool();
                for _ in 0..lanes {
                    let q = pool
                        .quote_snapshots_preserving_with_budget(1, 2, 0, rank, Some(8_192))
                        .unwrap();
                    sink = sink.wrapping_add(u64::from(q.snapshots[0].0));
                    pool.apply_quote(&q);
                }
            }
            let us_per_wave = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            eprintln!(
                "BENCH_ALIAS_OVERLAY {label}: {us_per_wave:.2} us/wave (iters={iters} sink={})",
                black_box(sink)
            );
        }

        // 2. Tight-KV C1024 multi-victim eviction quoting (`simulate_quote_overlay` with dirty
        //    `release_page` + `release_snapshot` across 32 lanes).
        {
            let s = build_vmm_pool(92_387, 2_797, 33, 60_000, 256);
            let keep = s.free_pages.len().saturating_sub(20);
            let _scope = s.checkpoint_planning_scope();
            let _ = s.snapshot_quote_pool();
            let iters = 30usize;
            let mut sink = 0u64;
            let t0 = Instant::now();
            for _ in 0..iters {
                let mut pool = s.snapshot_quote_pool();
                for _ in 0..32 {
                    let q = pool
                        .quote_snapshots_preserving_with_budget(1, 2, keep, rank, None)
                        .unwrap();
                    sink = sink.wrapping_add(q.victims.len() as u64 + u64::from(q.snapshots[0].0));
                    pool.apply_quote(&q);
                }
            }
            let us_per_wave = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            eprintln!(
                "BENCH_ALIAS_OVERLAY c1024_evict_32lanes_dirty: {us_per_wave:.2} us/wave (iters={iters} sink={})",
                black_box(sink)
            );
        }

        // 3. Disjoint `select_snapshots(None, 0, count)` with 32 reserved + 16 dirty released rows.
        {
            let s = build_vmm_pool(92_387, 2_797, 33, 25_000, 128);
            let index = ReadonlySnapshotIndex::build(
                s.free_backing(),
                &s.page_snapshot_refs,
                &s.snapshot_pages,
                &s.snapshot_alias_index,
                &s.free_snapshots,
            );
            let mut overlay = AliasOverlay::new(
                index,
                &s.snapshot_alias_index,
                &s.snapshot_pages,
                &s.free_snapshots,
                s.free_pages.len(),
            );
            let mut picked = Vec::new();
            for _ in 0..32 {
                let q = overlay.select_snapshots(None, 0, 1).unwrap();
                overlay.reserve_snapshot(q[0]);
                picked.push(q[0]);
            }
            for i in 0..16u32 {
                overlay.release_snapshot(SnapshotId(i));
            }
            for &id in &picked[..8] {
                overlay.release_snapshot(id);
            }
            // Verify parity before timing.
            for count in [1usize, 2, 3] {
                assert_eq!(
                    overlay.select_snapshots(None, 0, count),
                    oracle_select_snapshots_full_scan(&overlay, None, 0, count),
                    "parity count={count}"
                );
            }
            let iters = 5_000usize;
            for count in [1usize, 2, 3] {
                let mut sink = 0u64;
                let t0 = Instant::now();
                for _ in 0..iters {
                    let res = overlay.select_snapshots(None, 0, count).unwrap();
                    sink = sink.wrapping_add(u64::from(res[0].0));
                }
                let ns_opt = t0.elapsed().as_secs_f64() * 1e9 / iters as f64;
                let mut sink_ref = 0u64;
                let t1 = Instant::now();
                for _ in 0..iters {
                    let res = oracle_select_snapshots_full_scan(&overlay, None, 0, count).unwrap();
                    sink_ref = sink_ref.wrapping_add(u64::from(res[0].0));
                }
                let ns_ref = t1.elapsed().as_secs_f64() * 1e9 / iters as f64;
                assert_eq!(sink, sink_ref);
                eprintln!(
                    "BENCH_ALIAS_OVERLAY c1024_select_dirty_k{count}: oracle={ns_ref:.1}ns opt={ns_opt:.1}ns speedup={:.2}x (sink={})",
                    ns_ref / ns_opt.max(0.1),
                    black_box(sink)
                );
            }
        }
    }
}
