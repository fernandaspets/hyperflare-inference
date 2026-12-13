/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Zero-clone eviction catalog and delta overlay for read-only multi-victim snapshot quoting.

use std::cell::Cell;
use std::ops::Bound;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{
    Checkpoint, CheckpointId, FastU64Map, FastU64Set, Fence, PageId, PrefixCheckpointCache,
    RetentionRank, RetentionRole, SnapshotId,
};

static NEXT_CATALOG_ID: AtomicU64 = AtomicU64::new(1);

const NO_DIRTY_IDX: u32 = u32::MAX;

#[inline]
fn next_catalog_id() -> u64 {
    NEXT_CATALOG_ID.fetch_add(1, Ordering::Relaxed)
}

/// Pre-extracted metadata for one immediately-evictable checkpoint in an immutable
/// [`PrefixCheckpointCache`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct EvictableEntry {
    pub(crate) id: CheckpointId,
    pub(crate) snapshot: SnapshotId,
    pub(crate) rank: RetentionRank,
    pub(crate) protection_tier: u8,
    pub(crate) role_preserving: bool,
    pub(crate) has_leaf_pages: bool,
    pub(crate) has_pins: bool,
    pub(crate) is_leaf_endpoint_with_parent: bool,
    pub(crate) leaf_tokens: u64,
}

impl EvictableEntry {
    #[inline]
    fn eviction_key(self) -> (u8, RetentionRank, CheckpointId) {
        (self.protection_tier, self.rank, self.id)
    }

    #[inline]
    fn page_pressure_key(self) -> (u8, u64, bool, u8, RetentionRank, CheckpointId) {
        (
            self.protection_tier,
            self.rank.use_epoch,
            !self.role_preserving,
            self.protection_tier,
            self.rank,
            self.id,
        )
    }

    #[inline]
    fn budget_cost(
        self,
        below: Option<RetentionRank>,
        protected_token_budget: Option<u64>,
    ) -> Option<u64> {
        match (below, protected_token_budget) {
            (Some(rank), Some(budget)) => {
                let tokens = if self.role_preserving || self.is_leaf_endpoint_with_parent {
                    0
                } else {
                    let age = rank.use_epoch.saturating_sub(self.rank.use_epoch);
                    self.leaf_tokens / age.saturating_add(1)
                };
                (tokens <= budget).then_some(tokens)
            }
            _ => Some(0),
        }
    }
}

/// Page-release priority policy for [`EvictionOverlay::select_victim`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PageReleaseMode {
    /// Snapshot-only pressure: rank strictly by `(protection_tier, retention_rank, id)`.
    None,
    /// Dedicated (non-aliased) KV page pressure: only leaves with `tail_pages` free KV pages.
    /// When `skip_pinned_ancestors` is true (`rows == 0`), skips `pins > 0` single-child interior
    /// checkpoints that cannot free KV pages while their pinned descendants remain active.
    LeafOnly { skip_pinned_ancestors: bool },
    /// Aliased KV page pressure where every snapshot row has an exclusive backing page.
    AllSnapshots,
    /// Aliased KV page pressure with shared backing ranges evaluated by `snap_can_free`.
    AliasedPredicate,
}

/// Immutable (or incrementally maintained during commit batches) pre-sorted index of
/// immediately-evictable checkpoints built at most once per planning scope or commit batch so
/// repeated single- and multi-victim quotes select the next victim in O(1) amortized time
/// instead of linearly scanning `PrefixCheckpointCache::nodes`.
#[derive(Debug)]
pub(crate) struct EvictableCatalog {
    /// Monotonic per-instance identity so `EvictionOverlay` cursors reset cleanly across
    /// distinct catalogs (including clones) without pointer-reuse ABA hazards.
    catalog_id: u64,
    /// Immediately-evictable entries sorted ascending by `(protection_tier, retention_rank, id)`.
    entries: Vec<EvictableEntry>,
    /// Lazily materialized indices into `entries` sorted ascending by page-pressure priority
    /// when `can_free_page == true`. Deferred via `OnceLock` so `PageReleaseMode::None` and
    /// `LeafOnly` quotes with available page leaves skip the `O(N log N)` sort and allocation.
    by_page_pressure_key: OnceLock<Vec<u32>>,
    /// Subset of `entries` with `has_leaf_pages == true`, sorted ascending by `page_pressure_key`
    /// (identical to `eviction_key` order because leaves have `role_preserving == false`).
    page_leaf_indices: Vec<u32>,
    /// Base entries invalidated by committed evictions in a multi-lane commit batch.
    invalidated: FastU64Set<CheckpointId>,
    /// Live nodes whose eligibility/priority changed after committed evictions in a commit batch.
    extra_candidates: Vec<CheckpointId>,
    /// O(1) deduplication set mirroring `extra_candidates`.
    extra_set: FastU64Set<CheckpointId>,
}

impl Clone for EvictableCatalog {
    fn clone(&self) -> Self {
        Self {
            catalog_id: next_catalog_id(),
            entries: self.entries.clone(),
            by_page_pressure_key: self.by_page_pressure_key.clone(),
            page_leaf_indices: self.page_leaf_indices.clone(),
            invalidated: self.invalidated.clone(),
            extra_candidates: self.extra_candidates.clone(),
            extra_set: self.extra_set.clone(),
        }
    }
}

impl EvictableCatalog {
    pub(crate) fn build(cache: &PrefixCheckpointCache) -> Self {
        let mut entries = Vec::with_capacity(cache.immediate_evictable.len());
        let mut page_leaf_indices = Vec::with_capacity(cache.immediate_page_leaves.len());
        // `cache.immediate_evictable` is already sorted ascending by
        // `(protection_tier, retention_rank, id)` and filtered to `retire <= completed`.
        for node in cache.immediate_eviction_candidates() {
            debug_assert!(node.last_use.max(node.ready_after) <= cache.completed);
            let role_preserving = cache.is_role_preserving(node);
            let parent_tokens = node
                .parent
                .and_then(|parent| cache.nodes.get(&parent))
                .map_or(0, |parent| parent.prefix.consumed_tokens);
            let leaf_tokens = node.prefix.consumed_tokens.saturating_sub(parent_tokens);
            let has_leaf_pages = node.child_count == 0 && !node.tail_pages.is_empty();
            let idx = entries.len() as u32;
            if has_leaf_pages {
                page_leaf_indices.push(idx);
            }
            entries.push(EvictableEntry {
                id: node.id,
                snapshot: node.snapshot,
                rank: node.retention_rank(),
                protection_tier: node.protection_tier(),
                role_preserving,
                has_leaf_pages,
                has_pins: node.pins > 0,
                is_leaf_endpoint_with_parent: node.child_count == 0
                    && node.role == RetentionRole::Endpoint
                    && node.parent.is_some(),
                leaf_tokens,
            });
        }
        Self {
            catalog_id: next_catalog_id(),
            entries,
            by_page_pressure_key: OnceLock::new(),
            page_leaf_indices,
            invalidated: FastU64Set::default(),
            extra_candidates: Vec::new(),
            extra_set: FastU64Set::default(),
        }
    }

    #[inline]
    fn page_pressure_order(&self) -> &[u32] {
        self.by_page_pressure_key.get_or_init(|| {
            let n = self.entries.len();
            if n <= 1 {
                return (0..n as u32).collect();
            }
            // `entries` is already sorted ascending by `(protection_tier, rank, id)`, where
            // `rank` begins with `use_epoch`. Within each contiguous `(protection_tier, use_epoch)`
            // run, `page_pressure_key` differs only by placing `role_preserving == true` before
            // `role_preserving == false` while preserving existing `(rank, id)` order, so a
            // single O(N) stable two-way partition per run builds the exact sorted order without
            // an O(N log N) comparison sort.
            let mut order = Vec::with_capacity(n);
            let mut start = 0usize;
            while start < n {
                let first = self.entries[start];
                let tier = first.protection_tier;
                let epoch = first.rank.use_epoch;
                let mut end = start + 1;
                let mut saw_non_preserving = !first.role_preserving;
                let mut needs_partition = false;
                let mut prev = first;
                while end < n {
                    let cur = self.entries[end];
                    if cur.eviction_key() < prev.eviction_key() {
                        // Defensive fallback if entries were ever constructed out of order.
                        let mut full: Vec<u32> = (0..n as u32).collect();
                        full.sort_unstable_by_key(|&idx| {
                            self.entries[idx as usize].page_pressure_key()
                        });
                        return full;
                    }
                    if cur.protection_tier != tier || cur.rank.use_epoch != epoch {
                        break;
                    }
                    if cur.role_preserving {
                        if saw_non_preserving {
                            needs_partition = true;
                        }
                    } else {
                        saw_non_preserving = true;
                    }
                    prev = cur;
                    end += 1;
                }
                if needs_partition {
                    for i in start..end {
                        if self.entries[i].role_preserving {
                            order.push(i as u32);
                        }
                    }
                    for i in start..end {
                        if !self.entries[i].role_preserving {
                            order.push(i as u32);
                        }
                    }
                } else {
                    order.extend(start as u32..end as u32);
                }
                start = end;
            }
            order
        })
    }

    /// Incrementally updates this catalog after one committed `evict_checkpoint` on the backing
    /// cache when no reuse-protection demotion occurred.
    pub(crate) fn record_committed_eviction(
        &mut self,
        evicted_id: CheckpointId,
        parent: Option<CheckpointId>,
        heir: Option<CheckpointId>,
    ) {
        self.invalidated.insert(evicted_id);
        for maybe_id in [parent, heir] {
            if let Some(id) = maybe_id {
                self.invalidated.insert(id);
                if self.extra_set.insert(id) {
                    self.extra_candidates.push(id);
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
struct SimNodePatch {
    parent: Option<CheckpointId>,
    child_count: usize,
    only_child: Option<CheckpointId>,
    last_use: Fence,
    reused: bool,
    extra_tail_pages: usize,
    absorbed_sources: Vec<CheckpointId>,
    /// Index in `EvictionOverlay::dirty_candidates`, or `NO_DIRTY_IDX` if absent.
    dirty_idx: u32,
}

/// Immediate eviction result returned by [`EvictionOverlay::evict_immediate`].
pub(crate) struct OverlayEviction<'a> {
    pub(crate) snapshot: SnapshotId,
    /// Borrowed tail-page slices released immediately when retiring a leaf (empty for compaction).
    pub(crate) freed_page_slices: Vec<&'a [PageId]>,
}

/// Zero-clone eviction simulator layered over an immutable [`PrefixCheckpointCache`].
///
/// Only checkpoints logically removed or mutated during quoting (typically 1..40 nodes) are
/// recorded in the delta maps, avoiding full `PrefixCheckpointCache::clone()` heap copies.
/// Requires `base.pending_retirement().is_empty() && base.completed() == completed` and
/// immediate-only evictions (`last_use.max(ready_after) <= completed`).
#[derive(Clone)]
/// Lightweight copy-on-write simulation overlay over a [`PrefixCheckpointCache`].
///
/// # Single-threaded precondition & catalog cursor amortization
///
/// `EvictionOverlay` stores interior-mutable `Cell` scan cursors (`cursor_*` and `base_*_after`)
/// so read-only `select_victim` and `for_each_evictable_snapshot` queries advance past leading
/// permanently evicted/patched entries without requiring `&mut self`. As a result,
/// `EvictionOverlay` is `!Sync` and must be queried from a single thread. Catalog cursor progress
/// amortizes across repeated queries against the same `EvictableCatalog` (`catalog_id`);
/// alternating between distinct catalogs on one overlay remains safe and exact because
/// `sync_catalog_cursors` resets all catalog cursors whenever `catalog_id` changes.
pub(crate) struct EvictionOverlay<'a> {
    base: &'a PrefixCheckpointCache,
    evicted: FastU64Set<CheckpointId>,
    patches: FastU64Map<CheckpointId, SimNodePatch>,
    children_patches: FastU64Map<CheckpointId, Vec<CheckpointId>>,
    demoted: FastU64Set<CheckpointId>,
    dirty_candidates: Vec<CheckpointId>,
    ready_checkpoints: usize,
    ready_tail_pages: usize,
    evicted_pages: u64,
    evicted_checkpoints: u64,
    /// Last leading `(reused_at_nodes, id)` in `base.reused_by_node_epoch` already known to be
    /// evicted or demoted. Never advances past a live non-demoted node whose `page_turnover`
    /// may still cross `page_horizon` on a later eviction.
    reused_after: Option<(u64, CheckpointId)>,
    /// Monotonic catalog sweep cursors skipping leading permanently-evicted/patched/invalidated
    /// entries. Automatically reset whenever `catalog_id` changes.
    cursor_catalog_id: Cell<u64>,
    cursor_eviction: Cell<usize>,
    cursor_leaf: Cell<usize>,
    cursor_pressure: Cell<usize>,
    /// Monotonic `BTreeSet` leading-prefix cursors for `catalog == None` scans over
    /// `base.immediate_evictable` and `base.immediate_page_leaves`.
    base_eviction_after: Cell<Option<(u8, RetentionRank, CheckpointId)>>,
    base_leaf_after: Cell<Option<(u8, RetentionRank, CheckpointId)>>,
}

impl<'a> EvictionOverlay<'a> {
    pub(crate) fn new(base: &'a PrefixCheckpointCache) -> Self {
        Self {
            base,
            evicted: FastU64Set::default(),
            patches: FastU64Map::default(),
            children_patches: FastU64Map::default(),
            demoted: FastU64Set::default(),
            dirty_candidates: Vec::new(),
            ready_checkpoints: base.ready_checkpoints,
            ready_tail_pages: base.ready_tail_pages,
            evicted_pages: base.evicted_pages,
            evicted_checkpoints: base.evicted_checkpoints,
            reused_after: None,
            cursor_catalog_id: Cell::new(0),
            cursor_eviction: Cell::new(0),
            cursor_leaf: Cell::new(0),
            cursor_pressure: Cell::new(0),
            base_eviction_after: Cell::new(None),
            base_leaf_after: Cell::new(None),
        }
    }

    #[inline]
    fn is_evicted_or_patched(&self, id: CheckpointId) -> bool {
        (!self.evicted.is_empty() && self.evicted.contains(&id))
            || (!self.patches.is_empty() && self.patches.contains_key(&id))
    }

    #[inline]
    fn sync_catalog_cursors(&self, catalog_id: u64) {
        if self.cursor_catalog_id.get() != catalog_id {
            self.cursor_catalog_id.set(catalog_id);
            self.cursor_eviction.set(0);
            self.cursor_leaf.set(0);
            self.cursor_pressure.set(0);
        }
    }

    fn patch_and_mark_dirty(&mut self, id: CheckpointId) -> &mut SimNodePatch {
        let base = self.base;
        let dirty_candidates = &mut self.dirty_candidates;
        let patch = self.patches.entry(id).or_insert_with(|| {
            let node = &base.nodes[&id];
            SimNodePatch {
                parent: node.parent,
                child_count: node.child_count,
                only_child: node.only_child,
                last_use: node.last_use,
                reused: node.reused,
                extra_tail_pages: 0,
                absorbed_sources: Vec::new(),
                dirty_idx: NO_DIRTY_IDX,
            }
        });
        if patch.dirty_idx == NO_DIRTY_IDX {
            patch.dirty_idx = dirty_candidates.len() as u32;
            dirty_candidates.push(id);
        }
        patch
    }

    #[inline]
    fn eff_child_count(&self, node: &Checkpoint) -> usize {
        self.patches
            .get(&node.id)
            .map_or(node.child_count, |patch| patch.child_count)
    }

    #[inline]
    fn evaluate_unpatched_node(
        &self,
        node: &Checkpoint,
        below: Option<RetentionRank>,
        protected_token_budget: Option<u64>,
    ) -> Option<(EvictableEntry, u64)> {
        if !node.ready {
            return None;
        }
        let child_count = node.child_count;
        let is_candidate =
            (node.pins == 0 && child_count == 0) || (node.direct_pins == 0 && child_count == 1);
        if !is_candidate {
            return None;
        }
        if node.last_use.max(node.ready_after) > self.base.completed {
            return None;
        }
        let rank = node.retention_rank();
        if below.is_some_and(|limit| (rank, node.id.value()) >= (limit, self.base.next_id)) {
            return None;
        }
        let protection_tier = Checkpoint::protection_tier_for(node.reused, node.published_children);
        let role_preserving = child_count != 0
            && (node.role == RetentionRole::Endpoint
                || node
                    .only_child
                    .and_then(|cid| self.base.nodes.get(&cid))
                    .is_some_and(|child| child.role >= node.role));
        let parent = node.parent;
        let parent_tokens = parent
            .and_then(|pid| self.base.nodes.get(&pid))
            .map_or(0, |p| p.prefix.consumed_tokens);
        let leaf_tokens = node.prefix.consumed_tokens.saturating_sub(parent_tokens);
        let entry = EvictableEntry {
            id: node.id,
            snapshot: node.snapshot,
            rank,
            protection_tier,
            role_preserving,
            has_leaf_pages: child_count == 0 && !node.tail_pages.is_empty(),
            has_pins: node.pins > 0,
            is_leaf_endpoint_with_parent: child_count == 0
                && node.role == RetentionRole::Endpoint
                && parent.is_some(),
            leaf_tokens,
        };
        let cost = entry.budget_cost(below, protected_token_budget)?;
        Some((entry, cost))
    }

    fn evaluate_node(
        &self,
        node: &Checkpoint,
        below: Option<RetentionRank>,
        protected_token_budget: Option<u64>,
    ) -> Option<(EvictableEntry, u64)> {
        if !node.ready || (!self.evicted.is_empty() && self.evicted.contains(&node.id)) {
            return None;
        }
        let Some(patch) = self.patches.get(&node.id) else {
            return self.evaluate_unpatched_node(node, below, protected_token_budget);
        };
        let child_count = patch.child_count;
        let is_candidate =
            (node.pins == 0 && child_count == 0) || (node.direct_pins == 0 && child_count == 1);
        if !is_candidate {
            return None;
        }
        if patch.last_use.max(node.ready_after) > self.base.completed {
            return None;
        }
        let rank = node.retention_rank();
        if below.is_some_and(|limit| (rank, node.id.value()) >= (limit, self.base.next_id)) {
            return None;
        }
        let protection_tier =
            Checkpoint::protection_tier_for(patch.reused, node.published_children);
        let role_preserving = child_count != 0
            && (node.role == RetentionRole::Endpoint
                || patch
                    .only_child
                    .and_then(|cid| self.base.nodes.get(&cid))
                    .is_some_and(|child| child.role >= node.role));
        let parent = patch.parent;
        let parent_tokens = parent
            .and_then(|pid| self.base.nodes.get(&pid))
            .map_or(0, |p| p.prefix.consumed_tokens);
        let leaf_tokens = node.prefix.consumed_tokens.saturating_sub(parent_tokens);
        let entry = EvictableEntry {
            id: node.id,
            snapshot: node.snapshot,
            rank,
            protection_tier,
            role_preserving,
            has_leaf_pages: child_count == 0
                && (node.tail_pages.len() + patch.extra_tail_pages) != 0,
            has_pins: node.pins > 0,
            is_leaf_endpoint_with_parent: child_count == 0
                && node.role == RetentionRole::Endpoint
                && parent.is_some(),
            leaf_tokens,
        };
        let cost = entry.budget_cost(below, protected_token_budget)?;
        Some((entry, cost))
    }

    /// Visits the snapshot ID of every currently-live checkpoint that is immediately evictable
    /// for `(below, protected_token_budget)`, returning the total count of evictable checkpoints.
    pub(crate) fn for_each_evictable_snapshot(
        &self,
        below: Option<RetentionRank>,
        protected_token_budget: Option<u64>,
        mut f: impl FnMut(SnapshotId),
    ) -> usize {
        let mut count = 0usize;
        let has_changes = !self.evicted.is_empty() || !self.patches.is_empty();
        let start = self
            .base_eviction_after
            .get()
            .map_or(Bound::Unbounded, Bound::Excluded);
        let mut advancing = true;
        for &entry_key in self
            .base
            .immediate_evictable
            .range((start, Bound::Unbounded))
        {
            let id = entry_key.2;
            if has_changes && self.is_evicted_or_patched(id) {
                if advancing {
                    self.base_eviction_after.set(Some(entry_key));
                }
                continue;
            }
            advancing = false;
            let node = &self.base.nodes[&id];
            if self
                .evaluate_unpatched_node(node, below, protected_token_budget)
                .is_some()
            {
                count += 1;
                f(node.snapshot);
            }
        }
        for &id in &self.dirty_candidates {
            if let Some(node) = self.base.nodes.get(&id)
                && self
                    .evaluate_node(node, below, protected_token_budget)
                    .is_some()
            {
                count += 1;
                f(node.snapshot);
            }
        }
        count
    }

    /// Selects the next immediate eviction victim matching `eviction_candidate_within_budget`
    /// (`PageReleaseMode::None`) or `page_pressure_victim_priority` (page-pressure modes),
    /// using `catalog` when supplied.
    pub(crate) fn select_victim(
        &self,
        catalog: Option<&EvictableCatalog>,
        below: Option<RetentionRank>,
        protected_token_budget: Option<u64>,
        mode: PageReleaseMode,
        mut snap_can_free: impl FnMut(SnapshotId) -> bool,
    ) -> Option<(CheckpointId, u64)> {
        let next_id = self.base.next_id;
        let has_changes = !self.evicted.is_empty() || !self.patches.is_empty();
        if mode == PageReleaseMode::None {
            let mut best: Option<((u8, RetentionRank, CheckpointId), CheckpointId, u64)> = None;
            if let Some(cat) = catalog {
                self.sync_catalog_cursors(cat.catalog_id);
                let has_invalidated = !cat.invalidated.is_empty();
                let mut cur = self.cursor_eviction.get();
                let mut advancing = true;
                while cur < cat.entries.len() {
                    let e = cat.entries[cur];
                    if (has_changes && self.is_evicted_or_patched(e.id))
                        || (has_invalidated && cat.invalidated.contains(&e.id))
                    {
                        cur += 1;
                        if advancing {
                            self.cursor_eviction.set(cur);
                        }
                        continue;
                    }
                    advancing = false;
                    if below.is_some_and(|limit| (e.rank, e.id.value()) >= (limit, next_id)) {
                        cur += 1;
                        continue;
                    }
                    let Some(cost) = e.budget_cost(below, protected_token_budget) else {
                        cur += 1;
                        continue;
                    };
                    best = Some((e.eviction_key(), e.id, cost));
                    break;
                }
                for &id in cat.extra_candidates.iter().chain(&self.dirty_candidates) {
                    if let Some(node) = self.base.nodes.get(&id)
                        && let Some((e, cost)) =
                            self.evaluate_node(node, below, protected_token_budget)
                    {
                        let key = e.eviction_key();
                        if best.is_none_or(|(bk, _, _)| key < bk) {
                            best = Some((key, e.id, cost));
                        }
                    }
                }
            } else {
                let start = self
                    .base_eviction_after
                    .get()
                    .map_or(Bound::Unbounded, Bound::Excluded);
                let mut advancing = true;
                for &entry_key in self
                    .base
                    .immediate_evictable
                    .range((start, Bound::Unbounded))
                {
                    let id = entry_key.2;
                    if has_changes && self.is_evicted_or_patched(id) {
                        if advancing {
                            self.base_eviction_after.set(Some(entry_key));
                        }
                        continue;
                    }
                    advancing = false;
                    let node = &self.base.nodes[&id];
                    if let Some((e, cost)) =
                        self.evaluate_unpatched_node(node, below, protected_token_budget)
                    {
                        best = Some((e.eviction_key(), e.id, cost));
                        break;
                    }
                }
                for &id in &self.dirty_candidates {
                    if let Some(node) = self.base.nodes.get(&id)
                        && let Some((e, cost)) =
                            self.evaluate_node(node, below, protected_token_budget)
                    {
                        let key = e.eviction_key();
                        if best.is_none_or(|(bk, _, _)| key < bk) {
                            best = Some((key, e.id, cost));
                        }
                    }
                }
            }
            return best.map(|(_, id, cost)| (id, cost));
        }

        // Page-pressure priority:
        // (!can_free_page, protection_tier, use_epoch, !role_preserving, protection_tier, rank, id).
        type PressureKey = (bool, u8, u64, bool, u8, RetentionRank, CheckpointId);
        let full_key = |e: EvictableEntry, can_free: bool| -> PressureKey {
            let pk = e.page_pressure_key();
            (!can_free, pk.0, pk.1, pk.2, pk.3, pk.4, pk.5)
        };
        let skip_pinned_ancestors = matches!(
            mode,
            PageReleaseMode::LeafOnly {
                skip_pinned_ancestors: true
            }
        );
        let eval_can_free =
            |e: EvictableEntry, snap_fn: &mut dyn FnMut(SnapshotId) -> bool| -> bool {
                match mode {
                    PageReleaseMode::None => false,
                    PageReleaseMode::LeafOnly { .. } => e.has_leaf_pages,
                    PageReleaseMode::AllSnapshots => true,
                    PageReleaseMode::AliasedPredicate => e.has_leaf_pages || snap_fn(e.snapshot),
                }
            };
        let mut best: Option<(PressureKey, CheckpointId, u64)> = None;
        if let Some(cat) = catalog {
            self.sync_catalog_cursors(cat.catalog_id);
            let has_invalidated = !cat.invalidated.is_empty();
            if matches!(mode, PageReleaseMode::LeafOnly { .. }) {
                let mut cur = self.cursor_leaf.get();
                let mut advancing = true;
                while cur < cat.page_leaf_indices.len() {
                    let e = cat.entries[cat.page_leaf_indices[cur] as usize];
                    if (has_changes && self.is_evicted_or_patched(e.id))
                        || (has_invalidated && cat.invalidated.contains(&e.id))
                    {
                        cur += 1;
                        if advancing {
                            self.cursor_leaf.set(cur);
                        }
                        continue;
                    }
                    advancing = false;
                    if below.is_some_and(|limit| (e.rank, e.id.value()) >= (limit, next_id)) {
                        cur += 1;
                        continue;
                    }
                    let Some(cost) = e.budget_cost(below, protected_token_budget) else {
                        cur += 1;
                        continue;
                    };
                    debug_assert!(!e.has_pins);
                    best = Some((full_key(e, true), e.id, cost));
                    break;
                }
                if best.is_none() {
                    let pressure_order = cat.page_pressure_order();
                    let mut cur = self.cursor_pressure.get();
                    let mut advancing = true;
                    while cur < pressure_order.len() {
                        let e = cat.entries[pressure_order[cur] as usize];
                        if (has_changes && self.is_evicted_or_patched(e.id))
                            || (has_invalidated && cat.invalidated.contains(&e.id))
                        {
                            cur += 1;
                            if advancing {
                                self.cursor_pressure.set(cur);
                            }
                            continue;
                        }
                        advancing = false;
                        if skip_pinned_ancestors && e.has_pins {
                            cur += 1;
                            continue;
                        }
                        if below.is_some_and(|limit| (e.rank, e.id.value()) >= (limit, next_id)) {
                            cur += 1;
                            continue;
                        }
                        let Some(cost) = e.budget_cost(below, protected_token_budget) else {
                            cur += 1;
                            continue;
                        };
                        best = Some((full_key(e, e.has_leaf_pages), e.id, cost));
                        break;
                    }
                }
            } else {
                let pressure_order = cat.page_pressure_order();
                let mut cur = self.cursor_pressure.get();
                let mut advancing = true;
                while cur < pressure_order.len() {
                    let e = cat.entries[pressure_order[cur] as usize];
                    if (has_changes && self.is_evicted_or_patched(e.id))
                        || (has_invalidated && cat.invalidated.contains(&e.id))
                    {
                        cur += 1;
                        if advancing {
                            self.cursor_pressure.set(cur);
                        }
                        continue;
                    }
                    advancing = false;
                    if below.is_some_and(|limit| (e.rank, e.id.value()) >= (limit, next_id)) {
                        cur += 1;
                        continue;
                    }
                    let Some(cost) = e.budget_cost(below, protected_token_budget) else {
                        cur += 1;
                        continue;
                    };
                    let can_free = eval_can_free(e, &mut snap_can_free);
                    let key = full_key(e, can_free);
                    if best.is_none_or(|(bk, _, _)| key < bk) {
                        best = Some((key, e.id, cost));
                    }
                    if can_free {
                        // Entries are sorted ascending by `page_pressure_key`, so the first
                        // `can_free == true` entry strictly beats every remaining catalog entry.
                        break;
                    }
                    cur += 1;
                }
            }
            for &id in cat.extra_candidates.iter().chain(&self.dirty_candidates) {
                if let Some(node) = self.base.nodes.get(&id)
                    && let Some((e, cost)) = self.evaluate_node(node, below, protected_token_budget)
                {
                    if skip_pinned_ancestors && e.has_pins {
                        continue;
                    }
                    let can_free = eval_can_free(e, &mut snap_can_free);
                    let key = full_key(e, can_free);
                    if best.is_none_or(|(bk, _, _)| key < bk) {
                        best = Some((key, e.id, cost));
                    }
                }
            }
        } else {
            if matches!(mode, PageReleaseMode::LeafOnly { .. }) {
                let leaf_start = self
                    .base_leaf_after
                    .get()
                    .map_or(Bound::Unbounded, Bound::Excluded);
                let mut advancing_leaf = true;
                for &entry_key in self
                    .base
                    .immediate_page_leaves
                    .range((leaf_start, Bound::Unbounded))
                {
                    let id = entry_key.2;
                    if has_changes && self.is_evicted_or_patched(id) {
                        if advancing_leaf {
                            self.base_leaf_after.set(Some(entry_key));
                        }
                        continue;
                    }
                    advancing_leaf = false;
                    let node = &self.base.nodes[&id];
                    if let Some((e, cost)) =
                        self.evaluate_unpatched_node(node, below, protected_token_budget)
                    {
                        debug_assert!(!e.has_pins);
                        best = Some((full_key(e, true), e.id, cost));
                        break;
                    }
                }
                if best.is_none() {
                    let start = self
                        .base_eviction_after
                        .get()
                        .map_or(Bound::Unbounded, Bound::Excluded);
                    let mut advancing = true;
                    for &entry_key in self
                        .base
                        .immediate_evictable
                        .range((start, Bound::Unbounded))
                    {
                        let id = entry_key.2;
                        if has_changes && self.is_evicted_or_patched(id) {
                            if advancing {
                                self.base_eviction_after.set(Some(entry_key));
                            }
                            continue;
                        }
                        advancing = false;
                        let node = &self.base.nodes[&id];
                        if let Some((e, cost)) =
                            self.evaluate_unpatched_node(node, below, protected_token_budget)
                        {
                            if skip_pinned_ancestors && e.has_pins {
                                continue;
                            }
                            let key = full_key(e, e.has_leaf_pages);
                            if best.is_none_or(|(bk, _, _)| key < bk) {
                                best = Some((key, e.id, cost));
                            }
                        }
                    }
                }
            } else {
                let start = self
                    .base_eviction_after
                    .get()
                    .map_or(Bound::Unbounded, Bound::Excluded);
                let mut advancing = true;
                for &entry_key in self
                    .base
                    .immediate_evictable
                    .range((start, Bound::Unbounded))
                {
                    let id = entry_key.2;
                    if has_changes && self.is_evicted_or_patched(id) {
                        if advancing {
                            self.base_eviction_after.set(Some(entry_key));
                        }
                        continue;
                    }
                    advancing = false;
                    let node = &self.base.nodes[&id];
                    if let Some((e, cost)) =
                        self.evaluate_unpatched_node(node, below, protected_token_budget)
                    {
                        let can_free = eval_can_free(e, &mut snap_can_free);
                        let key = full_key(e, can_free);
                        if best.is_none_or(|(bk, _, _)| key < bk) {
                            best = Some((key, e.id, cost));
                        }
                    }
                }
            }
            for &id in &self.dirty_candidates {
                if let Some(node) = self.base.nodes.get(&id)
                    && let Some((e, cost)) = self.evaluate_node(node, below, protected_token_budget)
                {
                    if skip_pinned_ancestors && e.has_pins {
                        continue;
                    }
                    let can_free = eval_can_free(e, &mut snap_can_free);
                    let key = full_key(e, can_free);
                    if best.is_none_or(|(bk, _, _)| key < bk) {
                        best = Some((key, e.id, cost));
                    }
                }
            }
        }
        best.map(|(_, id, cost)| (id, cost))
    }

    /// Logically retires or compacts `id` inside the overlay, returning the immediately
    /// reusable snapshot and leaf tail-page slices (matching `evict_checkpoint` +
    /// `advance_completed(base.completed)` for an immediate victim).
    pub(crate) fn evict_immediate(&mut self, id: CheckpointId) -> Option<OverlayEviction<'a>> {
        if !self.evicted.is_empty() && self.evicted.contains(&id) {
            return None;
        }
        let base_node = self.base.nodes.get(&id)?;
        let (child_count, eff_last_use, eff_parent, eff_only_child, eff_tail_len) =
            match self.patches.get(&id) {
                Some(patch) => (
                    patch.child_count,
                    patch.last_use,
                    patch.parent,
                    patch.only_child,
                    base_node.tail_pages.len() + patch.extra_tail_pages,
                ),
                None => (
                    base_node.child_count,
                    base_node.last_use,
                    base_node.parent,
                    base_node.only_child,
                    base_node.tail_pages.len(),
                ),
            };
        let is_candidate = base_node.ready
            && ((base_node.pins == 0 && child_count == 0)
                || (base_node.direct_pins == 0 && child_count == 1));
        if !is_candidate {
            return None;
        }
        if eff_last_use.max(base_node.ready_after) > self.base.completed {
            return None;
        }
        let page_horizon = self.ready_tail_pages.max(1) as u64;
        let node_horizon = self.ready_checkpoints.max(1) as u64;

        self.evicted.insert(id);
        let removed_patch = self.patches.remove(&id);
        if let Some(ref patch) = removed_patch
            && patch.dirty_idx != NO_DIRTY_IDX
        {
            self.remove_dirty_candidate(id, patch.dirty_idx);
        }
        self.ready_checkpoints -= 1;

        if child_count == 0 {
            self.ready_tail_pages -= eff_tail_len;
            self.evicted_pages = self.evicted_pages.saturating_add(eff_tail_len as u64);
            self.evicted_checkpoints = self.evicted_checkpoints.saturating_add(1);
            self.demote_expired_reused(page_horizon, node_horizon);
            if let Some(parent) = eff_parent {
                let parent_base = &self.base.nodes[&parent];
                let new_only = if self.eff_child_count(parent_base) <= 1 {
                    self.children_patches.remove(&parent);
                    None
                } else {
                    let kids = self.children_patches.entry(parent).or_insert_with(|| {
                        self.base
                            .children
                            .get(&parent)
                            .cloned()
                            .unwrap_or_else(|| parent_base.only_child.into_iter().collect())
                    });
                    if let Some(pos) = kids.iter().position(|child| *child == id) {
                        kids.swap_remove(pos);
                    }
                    if kids.len() == 1 {
                        let only = kids[0];
                        self.children_patches.remove(&parent);
                        Some(only)
                    } else {
                        None
                    }
                };
                let p = self.patch_and_mark_dirty(parent);
                p.child_count -= 1;
                p.only_child = new_only;
            }
            let cap = usize::from(!base_node.tail_pages.is_empty())
                + removed_patch
                    .as_ref()
                    .map_or(0, |p| p.absorbed_sources.len());
            let mut freed_page_slices = Vec::with_capacity(cap);
            if let Some(patch) = removed_patch {
                for src in patch.absorbed_sources {
                    let slice = self.base.nodes[&src].tail_pages.as_slice();
                    if !slice.is_empty() {
                        freed_page_slices.push(slice);
                    }
                }
            }
            if !base_node.tail_pages.is_empty() {
                freed_page_slices.push(base_node.tail_pages.as_slice());
            }
            return Some(OverlayEviction {
                snapshot: base_node.snapshot,
                freed_page_slices,
            });
        }

        // Compaction (`child_count == 1`):
        let heir = eff_only_child?;
        self.children_patches.remove(&id);
        let heir_base = &self.base.nodes[&heir];
        if !heir_base.ready {
            self.ready_tail_pages -= eff_tail_len;
        }
        {
            let h = self.patch_and_mark_dirty(heir);
            h.parent = eff_parent;
            h.extra_tail_pages += eff_tail_len;
            if let Some(patch) = removed_patch {
                h.absorbed_sources.extend(patch.absorbed_sources);
            }
            h.absorbed_sources.push(id);
            h.last_use = h.last_use.max(eff_last_use).max(base_node.ready_after);
        }
        if let Some(parent) = eff_parent {
            let parent_base = &self.base.nodes[&parent];
            if self.eff_child_count(parent_base) <= 1 {
                if let Some(kids) = self.children_patches.get_mut(&parent)
                    && let Some(slot) = kids.iter_mut().find(|child| **child == id)
                {
                    *slot = heir;
                }
                let p = self.patch_and_mark_dirty(parent);
                if p.only_child == Some(id) {
                    p.only_child = Some(heir);
                }
            } else {
                let kids = self.children_patches.entry(parent).or_insert_with(|| {
                    self.base
                        .children
                        .get(&parent)
                        .cloned()
                        .unwrap_or_else(|| parent_base.only_child.into_iter().collect())
                });
                if let Some(slot) = kids.iter_mut().find(|child| **child == id) {
                    *slot = heir;
                }
                let p = self.patch_and_mark_dirty(parent);
                if p.only_child == Some(id) {
                    p.only_child = Some(heir);
                }
            }
        }
        self.evicted_checkpoints = self.evicted_checkpoints.saturating_add(1);
        self.demote_expired_reused(page_horizon, node_horizon);
        Some(OverlayEviction {
            snapshot: base_node.snapshot,
            freed_page_slices: Vec::new(),
        })
    }

    /// Remove `id` from the intrusive `dirty_candidates` list in O(1) using `dirty_idx`.
    /// If `dirty_idx` ever drifts out of sync in a release build, rebuilds `dirty_candidates`
    /// from `self.patches` rather than swap-removing an unrelated live candidate.
    fn remove_dirty_candidate(&mut self, id: CheckpointId, dirty_idx: u32) {
        let pos = dirty_idx as usize;
        if self.dirty_candidates.get(pos).copied() == Some(id) {
            let swapped = self.dirty_candidates.swap_remove(pos);
            debug_assert_eq!(swapped, id);
            if let Some(&moved_id) = self.dirty_candidates.get(pos)
                && let Some(moved_patch) = self.patches.get_mut(&moved_id)
            {
                moved_patch.dirty_idx = pos as u32;
            }
        } else {
            debug_assert!(
                false,
                "dirty_idx {dirty_idx} out of sync for {id:?} (len={})",
                self.dirty_candidates.len()
            );
            self.rebuild_dirty_candidates();
        }
    }

    fn rebuild_dirty_candidates(&mut self) {
        self.dirty_candidates.clear();
        for (&patch_id, patch) in &mut self.patches {
            let idx = self.dirty_candidates.len() as u32;
            patch.dirty_idx = idx;
            self.dirty_candidates.push(patch_id);
        }
    }

    fn demote_expired_reused(&mut self, page_horizon: u64, node_horizon: u64) {
        if self.base.reused_by_node_epoch.is_empty() || self.evicted_checkpoints < node_horizon {
            return;
        }
        let snapshot_horizon = node_horizon.saturating_mul(2);
        let cutoff = self.evicted_checkpoints - node_horizon;
        let upper = (cutoff, CheckpointId::new(u64::MAX));
        if self.reused_after.is_some_and(|after| after >= upper) {
            return;
        }
        let start = self.reused_after.map_or(Bound::Unbounded, Bound::Excluded);
        let mut newly_demoted = Vec::new();
        let mut leading_done = true;
        let mut next_after = self.reused_after;
        for &(reused_at_nodes, id) in self
            .base
            .reused_by_node_epoch
            .range((start, Bound::Included(upper)))
        {
            if self.evicted.contains(&id) || self.demoted.contains(&id) {
                if leading_done {
                    next_after = Some((reused_at_nodes, id));
                }
                continue;
            }
            let node = &self.base.nodes[&id];
            let page_turnover = self
                .evicted_pages
                .saturating_sub(node.reused_at_evicted_pages);
            let node_turnover = self.evicted_checkpoints.saturating_sub(reused_at_nodes);
            if (page_turnover >= page_horizon && node_turnover >= node_horizon)
                || node_turnover >= snapshot_horizon
            {
                newly_demoted.push(id);
                if leading_done {
                    next_after = Some((reused_at_nodes, id));
                }
            } else {
                leading_done = false;
            }
        }
        self.reused_after = next_after;
        for id in newly_demoted {
            self.demoted.insert(id);
            self.patch_and_mark_dirty(id).reused = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{PrefixHistory, Publication, PublishResult, StateSnapshot};
    use super::*;

    /// Verbatim pre-optimization `EvictableCatalog` reference oracle.
    #[derive(Clone)]
    struct LegacyEvictableCatalog {
        entries: Vec<EvictableEntry>,
        by_eviction_key: Vec<u32>,
        by_page_pressure_key: Vec<u32>,
        page_leaf_indices: Vec<u32>,
        invalidated: FastU64Set<CheckpointId>,
        extra_candidates: Vec<CheckpointId>,
    }

    impl LegacyEvictableCatalog {
        fn build(cache: &PrefixCheckpointCache) -> Self {
            let mut entries = Vec::with_capacity(cache.immediate_evictable.len());
            let mut page_leaf_indices = Vec::with_capacity(cache.immediate_page_leaves.len());
            for node in cache.immediate_eviction_candidates() {
                let role_preserving = cache.is_role_preserving(node);
                let parent_tokens = node
                    .parent
                    .and_then(|parent| cache.nodes.get(&parent))
                    .map_or(0, |parent| parent.prefix.consumed_tokens);
                let leaf_tokens = node.prefix.consumed_tokens.saturating_sub(parent_tokens);
                let has_leaf_pages = node.child_count == 0 && !node.tail_pages.is_empty();
                let idx = entries.len() as u32;
                if has_leaf_pages {
                    page_leaf_indices.push(idx);
                }
                entries.push(EvictableEntry {
                    id: node.id,
                    snapshot: node.snapshot,
                    rank: node.retention_rank(),
                    protection_tier: node.protection_tier(),
                    role_preserving,
                    has_leaf_pages,
                    has_pins: node.pins > 0,
                    is_leaf_endpoint_with_parent: node.child_count == 0
                        && node.role == RetentionRole::Endpoint
                        && node.parent.is_some(),
                    leaf_tokens,
                });
            }
            let by_eviction_key: Vec<u32> = (0..entries.len() as u32).collect();
            let mut by_page_pressure_key: Vec<u32> = (0..entries.len() as u32).collect();
            by_page_pressure_key
                .sort_unstable_by_key(|&idx| entries[idx as usize].page_pressure_key());
            Self {
                entries,
                by_eviction_key,
                by_page_pressure_key,
                page_leaf_indices,
                invalidated: FastU64Set::default(),
                extra_candidates: Vec::new(),
            }
        }

        fn record_committed_eviction(
            &mut self,
            evicted_id: CheckpointId,
            parent: Option<CheckpointId>,
            heir: Option<CheckpointId>,
        ) {
            self.invalidated.insert(evicted_id);
            for maybe_id in [parent, heir] {
                if let Some(id) = maybe_id {
                    self.invalidated.insert(id);
                    if !self.extra_candidates.contains(&id) {
                        self.extra_candidates.push(id);
                    }
                }
            }
        }
    }

    #[derive(Clone)]
    struct LegacySimNodePatch {
        parent: Option<CheckpointId>,
        child_count: usize,
        only_child: Option<CheckpointId>,
        last_use: Fence,
        reused: bool,
        extra_tail_pages: usize,
        absorbed_sources: Vec<CheckpointId>,
    }

    /// Verbatim pre-optimization `EvictionOverlay` reference oracle.
    #[derive(Clone)]
    struct LegacyEvictionOverlay<'a> {
        base: &'a PrefixCheckpointCache,
        evicted: FastU64Set<CheckpointId>,
        patches: FastU64Map<CheckpointId, LegacySimNodePatch>,
        children_patches: FastU64Map<CheckpointId, Vec<CheckpointId>>,
        demoted: FastU64Set<CheckpointId>,
        dirty_candidates: Vec<CheckpointId>,
        ready_checkpoints: usize,
        ready_tail_pages: usize,
        evicted_pages: u64,
        evicted_checkpoints: u64,
    }

    impl<'a> LegacyEvictionOverlay<'a> {
        fn new(base: &'a PrefixCheckpointCache) -> Self {
            Self {
                base,
                evicted: FastU64Set::default(),
                patches: FastU64Map::default(),
                children_patches: FastU64Map::default(),
                demoted: FastU64Set::default(),
                dirty_candidates: Vec::new(),
                ready_checkpoints: base.ready_checkpoints,
                ready_tail_pages: base.ready_tail_pages,
                evicted_pages: base.evicted_pages,
                evicted_checkpoints: base.evicted_checkpoints,
            }
        }

        fn is_evicted_or_patched(&self, id: CheckpointId) -> bool {
            self.evicted.contains(&id) || self.patches.contains_key(&id)
        }

        fn push_dirty(&mut self, id: CheckpointId) {
            if !self.dirty_candidates.contains(&id) {
                self.dirty_candidates.push(id);
            }
        }

        fn patch_mut(&mut self, id: CheckpointId) -> &mut LegacySimNodePatch {
            let base = self.base;
            self.patches.entry(id).or_insert_with(|| {
                let node = &base.nodes[&id];
                LegacySimNodePatch {
                    parent: node.parent,
                    child_count: node.child_count,
                    only_child: node.only_child,
                    last_use: node.last_use,
                    reused: node.reused,
                    extra_tail_pages: 0,
                    absorbed_sources: Vec::new(),
                }
            })
        }

        fn eff_parent(&self, node: &Checkpoint) -> Option<CheckpointId> {
            self.patches
                .get(&node.id)
                .map_or(node.parent, |patch| patch.parent)
        }

        fn eff_child_count(&self, node: &Checkpoint) -> usize {
            self.patches
                .get(&node.id)
                .map_or(node.child_count, |patch| patch.child_count)
        }

        fn eff_only_child(&self, node: &Checkpoint) -> Option<CheckpointId> {
            self.patches
                .get(&node.id)
                .map_or(node.only_child, |patch| patch.only_child)
        }

        fn eff_last_use(&self, node: &Checkpoint) -> Fence {
            self.patches
                .get(&node.id)
                .map_or(node.last_use, |patch| patch.last_use)
        }

        fn eff_reused(&self, node: &Checkpoint) -> bool {
            self.patches
                .get(&node.id)
                .map_or(node.reused, |patch| patch.reused)
        }

        fn eff_tail_pages_len(&self, node: &Checkpoint) -> usize {
            node.tail_pages.len()
                + self
                    .patches
                    .get(&node.id)
                    .map_or(0, |patch| patch.extra_tail_pages)
        }

        fn evaluate_node(
            &self,
            node: &Checkpoint,
            below: Option<RetentionRank>,
            protected_token_budget: Option<u64>,
        ) -> Option<(EvictableEntry, u64)> {
            if !node.ready || self.evicted.contains(&node.id) {
                return None;
            }
            let child_count = self.eff_child_count(node);
            let is_candidate =
                (node.pins == 0 && child_count == 0) || (node.direct_pins == 0 && child_count == 1);
            if !is_candidate {
                return None;
            }
            let last_use = self.eff_last_use(node);
            if last_use.max(node.ready_after) > self.base.completed {
                return None;
            }
            let rank = node.retention_rank();
            if below.is_some_and(|limit| (rank, node.id.value()) >= (limit, self.base.next_id)) {
                return None;
            }
            let eff_reused = self.eff_reused(node);
            let protection_tier =
                Checkpoint::protection_tier_for(eff_reused, node.published_children);
            let only_child = self.eff_only_child(node);
            let role_preserving = child_count != 0
                && (node.role == RetentionRole::Endpoint
                    || only_child
                        .and_then(|cid| self.base.nodes.get(&cid))
                        .is_some_and(|child| child.role >= node.role));
            let parent = self.eff_parent(node);
            let parent_tokens = parent
                .and_then(|pid| self.base.nodes.get(&pid))
                .map_or(0, |p| p.prefix.consumed_tokens);
            let leaf_tokens = node.prefix.consumed_tokens.saturating_sub(parent_tokens);
            let entry = EvictableEntry {
                id: node.id,
                snapshot: node.snapshot,
                rank,
                protection_tier,
                role_preserving,
                has_leaf_pages: child_count == 0 && self.eff_tail_pages_len(node) != 0,
                has_pins: node.pins > 0,
                is_leaf_endpoint_with_parent: child_count == 0
                    && node.role == RetentionRole::Endpoint
                    && parent.is_some(),
                leaf_tokens,
            };
            let cost = entry.budget_cost(below, protected_token_budget)?;
            Some((entry, cost))
        }

        fn for_each_evictable_snapshot(
            &self,
            below: Option<RetentionRank>,
            protected_token_budget: Option<u64>,
            mut f: impl FnMut(SnapshotId),
        ) -> usize {
            let mut count = 0usize;
            for &(_, _, id) in &self.base.immediate_evictable {
                if self.is_evicted_or_patched(id) {
                    continue;
                }
                let node = &self.base.nodes[&id];
                if self
                    .evaluate_node(node, below, protected_token_budget)
                    .is_some()
                {
                    count += 1;
                    f(node.snapshot);
                }
            }
            for &id in &self.dirty_candidates {
                if let Some(node) = self.base.nodes.get(&id)
                    && self
                        .evaluate_node(node, below, protected_token_budget)
                        .is_some()
                {
                    count += 1;
                    f(node.snapshot);
                }
            }
            count
        }

        fn select_victim(
            &self,
            catalog: Option<&LegacyEvictableCatalog>,
            below: Option<RetentionRank>,
            protected_token_budget: Option<u64>,
            mode: PageReleaseMode,
            mut snap_can_free: impl FnMut(SnapshotId) -> bool,
        ) -> Option<(CheckpointId, u64)> {
            let next_id = self.base.next_id;
            if mode == PageReleaseMode::None {
                let mut best: Option<((u8, RetentionRank, CheckpointId), CheckpointId, u64)> = None;
                if let Some(cat) = catalog {
                    for &idx in &cat.by_eviction_key {
                        let e = cat.entries[idx as usize];
                        if self.is_evicted_or_patched(e.id) || cat.invalidated.contains(&e.id) {
                            continue;
                        }
                        if below.is_some_and(|limit| (e.rank, e.id.value()) >= (limit, next_id)) {
                            continue;
                        }
                        let Some(cost) = e.budget_cost(below, protected_token_budget) else {
                            continue;
                        };
                        best = Some((e.eviction_key(), e.id, cost));
                        break;
                    }
                    for &id in cat.extra_candidates.iter().chain(&self.dirty_candidates) {
                        if let Some(node) = self.base.nodes.get(&id)
                            && let Some((e, cost)) =
                                self.evaluate_node(node, below, protected_token_budget)
                        {
                            let key = e.eviction_key();
                            if best.is_none_or(|(bk, _, _)| key < bk) {
                                best = Some((key, e.id, cost));
                            }
                        }
                    }
                } else {
                    for &(_, _, id) in &self.base.immediate_evictable {
                        if self.is_evicted_or_patched(id) {
                            continue;
                        }
                        let node = &self.base.nodes[&id];
                        if let Some((e, cost)) =
                            self.evaluate_node(node, below, protected_token_budget)
                        {
                            best = Some((e.eviction_key(), e.id, cost));
                            break;
                        }
                    }
                    for &id in &self.dirty_candidates {
                        if let Some(node) = self.base.nodes.get(&id)
                            && let Some((e, cost)) =
                                self.evaluate_node(node, below, protected_token_budget)
                        {
                            let key = e.eviction_key();
                            if best.is_none_or(|(bk, _, _)| key < bk) {
                                best = Some((key, e.id, cost));
                            }
                        }
                    }
                }
                return best.map(|(_, id, cost)| (id, cost));
            }
            type PressureKey = (bool, u8, u64, bool, u8, RetentionRank, CheckpointId);
            let full_key = |e: EvictableEntry, can_free: bool| -> PressureKey {
                let pk = e.page_pressure_key();
                (!can_free, pk.0, pk.1, pk.2, pk.3, pk.4, pk.5)
            };
            let skip_pinned_ancestors = matches!(
                mode,
                PageReleaseMode::LeafOnly {
                    skip_pinned_ancestors: true
                }
            );
            let eval_can_free = |e: EvictableEntry,
                                 snap_fn: &mut dyn FnMut(SnapshotId) -> bool|
             -> bool {
                match mode {
                    PageReleaseMode::None => false,
                    PageReleaseMode::LeafOnly { .. } => e.has_leaf_pages,
                    PageReleaseMode::AllSnapshots => true,
                    PageReleaseMode::AliasedPredicate => e.has_leaf_pages || snap_fn(e.snapshot),
                }
            };
            let mut best: Option<(PressureKey, CheckpointId, u64)> = None;
            if let Some(cat) = catalog {
                if matches!(mode, PageReleaseMode::LeafOnly { .. }) {
                    for &idx in &cat.page_leaf_indices {
                        let e = cat.entries[idx as usize];
                        if self.is_evicted_or_patched(e.id) || cat.invalidated.contains(&e.id) {
                            continue;
                        }
                        if below.is_some_and(|limit| (e.rank, e.id.value()) >= (limit, next_id)) {
                            continue;
                        }
                        let Some(cost) = e.budget_cost(below, protected_token_budget) else {
                            continue;
                        };
                        best = Some((full_key(e, true), e.id, cost));
                        break;
                    }
                    if best.is_none() {
                        for &idx in &cat.by_page_pressure_key {
                            let e = cat.entries[idx as usize];
                            if self.is_evicted_or_patched(e.id) || cat.invalidated.contains(&e.id) {
                                continue;
                            }
                            if skip_pinned_ancestors && e.has_pins {
                                continue;
                            }
                            if below.is_some_and(|limit| (e.rank, e.id.value()) >= (limit, next_id))
                            {
                                continue;
                            }
                            let Some(cost) = e.budget_cost(below, protected_token_budget) else {
                                continue;
                            };
                            best = Some((full_key(e, e.has_leaf_pages), e.id, cost));
                            break;
                        }
                    }
                } else {
                    for &idx in &cat.by_page_pressure_key {
                        let e = cat.entries[idx as usize];
                        if self.is_evicted_or_patched(e.id) || cat.invalidated.contains(&e.id) {
                            continue;
                        }
                        if below.is_some_and(|limit| (e.rank, e.id.value()) >= (limit, next_id)) {
                            continue;
                        }
                        let Some(cost) = e.budget_cost(below, protected_token_budget) else {
                            continue;
                        };
                        let can_free = eval_can_free(e, &mut snap_can_free);
                        let key = full_key(e, can_free);
                        if best.is_none_or(|(bk, _, _)| key < bk) {
                            best = Some((key, e.id, cost));
                        }
                        if can_free {
                            break;
                        }
                    }
                }
                for &id in cat.extra_candidates.iter().chain(&self.dirty_candidates) {
                    if let Some(node) = self.base.nodes.get(&id)
                        && let Some((e, cost)) =
                            self.evaluate_node(node, below, protected_token_budget)
                    {
                        if skip_pinned_ancestors && e.has_pins {
                            continue;
                        }
                        let can_free = eval_can_free(e, &mut snap_can_free);
                        let key = full_key(e, can_free);
                        if best.is_none_or(|(bk, _, _)| key < bk) {
                            best = Some((key, e.id, cost));
                        }
                    }
                }
            } else {
                if matches!(mode, PageReleaseMode::LeafOnly { .. }) {
                    for &(_, _, id) in &self.base.immediate_page_leaves {
                        if self.is_evicted_or_patched(id) {
                            continue;
                        }
                        let node = &self.base.nodes[&id];
                        if let Some((e, cost)) =
                            self.evaluate_node(node, below, protected_token_budget)
                        {
                            best = Some((full_key(e, true), e.id, cost));
                            break;
                        }
                    }
                    if best.is_none() {
                        for &(_, _, id) in &self.base.immediate_evictable {
                            if self.is_evicted_or_patched(id) {
                                continue;
                            }
                            let node = &self.base.nodes[&id];
                            if let Some((e, cost)) =
                                self.evaluate_node(node, below, protected_token_budget)
                            {
                                if skip_pinned_ancestors && e.has_pins {
                                    continue;
                                }
                                let key = full_key(e, e.has_leaf_pages);
                                if best.is_none_or(|(bk, _, _)| key < bk) {
                                    best = Some((key, e.id, cost));
                                }
                            }
                        }
                    }
                } else {
                    for &(_, _, id) in &self.base.immediate_evictable {
                        if self.is_evicted_or_patched(id) {
                            continue;
                        }
                        let node = &self.base.nodes[&id];
                        if let Some((e, cost)) =
                            self.evaluate_node(node, below, protected_token_budget)
                        {
                            let can_free = eval_can_free(e, &mut snap_can_free);
                            let key = full_key(e, can_free);
                            if best.is_none_or(|(bk, _, _)| key < bk) {
                                best = Some((key, e.id, cost));
                            }
                        }
                    }
                }
                for &id in &self.dirty_candidates {
                    if let Some(node) = self.base.nodes.get(&id)
                        && let Some((e, cost)) =
                            self.evaluate_node(node, below, protected_token_budget)
                    {
                        if skip_pinned_ancestors && e.has_pins {
                            continue;
                        }
                        let can_free = eval_can_free(e, &mut snap_can_free);
                        let key = full_key(e, can_free);
                        if best.is_none_or(|(bk, _, _)| key < bk) {
                            best = Some((key, e.id, cost));
                        }
                    }
                }
            }
            best.map(|(_, id, cost)| (id, cost))
        }

        fn evict_immediate(&mut self, id: CheckpointId) -> Option<OverlayEviction<'a>> {
            if self.evicted.contains(&id) {
                return None;
            }
            let base_node = self.base.nodes.get(&id)?;
            let child_count = self.eff_child_count(base_node);
            let is_candidate = base_node.ready
                && ((base_node.pins == 0 && child_count == 0)
                    || (base_node.direct_pins == 0 && child_count == 1));
            if !is_candidate {
                return None;
            }
            let eff_last_use = self.eff_last_use(base_node);
            if eff_last_use.max(base_node.ready_after) > self.base.completed {
                return None;
            }
            let page_horizon = self.ready_tail_pages.max(1) as u64;
            let node_horizon = self.ready_checkpoints.max(1) as u64;
            let eff_parent = self.eff_parent(base_node);
            let eff_only_child = self.eff_only_child(base_node);
            let eff_tail_len = self.eff_tail_pages_len(base_node);

            self.evicted.insert(id);
            let removed_patch = self.patches.remove(&id);
            self.ready_checkpoints -= 1;

            if child_count == 0 {
                self.ready_tail_pages -= eff_tail_len;
                self.evicted_pages = self.evicted_pages.saturating_add(eff_tail_len as u64);
                self.evicted_checkpoints = self.evicted_checkpoints.saturating_add(1);
                self.demote_expired_reused(page_horizon, node_horizon);
                if let Some(parent) = eff_parent {
                    let parent_base = &self.base.nodes[&parent];
                    let new_only = if self.eff_child_count(parent_base) <= 1 {
                        self.children_patches.remove(&parent);
                        None
                    } else {
                        let kids = self.children_patches.entry(parent).or_insert_with(|| {
                            self.base
                                .children
                                .get(&parent)
                                .cloned()
                                .unwrap_or_else(|| parent_base.only_child.into_iter().collect())
                        });
                        if let Some(pos) = kids.iter().position(|child| *child == id) {
                            kids.swap_remove(pos);
                        }
                        if kids.len() == 1 {
                            let only = kids[0];
                            self.children_patches.remove(&parent);
                            Some(only)
                        } else {
                            None
                        }
                    };
                    let p = self.patch_mut(parent);
                    p.child_count -= 1;
                    p.only_child = new_only;
                    self.push_dirty(parent);
                }
                let mut freed_page_slices = Vec::new();
                if let Some(patch) = removed_patch {
                    for src in patch.absorbed_sources {
                        let slice = self.base.nodes[&src].tail_pages.as_slice();
                        if !slice.is_empty() {
                            freed_page_slices.push(slice);
                        }
                    }
                }
                if !base_node.tail_pages.is_empty() {
                    freed_page_slices.push(base_node.tail_pages.as_slice());
                }
                return Some(OverlayEviction {
                    snapshot: base_node.snapshot,
                    freed_page_slices,
                });
            }

            let heir = eff_only_child?;
            self.children_patches.remove(&id);
            let heir_base = &self.base.nodes[&heir];
            if !heir_base.ready {
                self.ready_tail_pages -= eff_tail_len;
            }
            {
                let h = self.patch_mut(heir);
                h.parent = eff_parent;
                h.extra_tail_pages += eff_tail_len;
                if let Some(patch) = removed_patch {
                    h.absorbed_sources.extend(patch.absorbed_sources);
                }
                h.absorbed_sources.push(id);
                h.last_use = h.last_use.max(eff_last_use).max(base_node.ready_after);
            }
            self.push_dirty(heir);
            if let Some(parent) = eff_parent {
                let parent_base = &self.base.nodes[&parent];
                if self.eff_child_count(parent_base) <= 1 {
                    if let Some(kids) = self.children_patches.get_mut(&parent)
                        && let Some(slot) = kids.iter_mut().find(|child| **child == id)
                    {
                        *slot = heir;
                    }
                    let p = self.patch_mut(parent);
                    if p.only_child == Some(id) {
                        p.only_child = Some(heir);
                    }
                } else {
                    let kids = self.children_patches.entry(parent).or_insert_with(|| {
                        self.base
                            .children
                            .get(&parent)
                            .cloned()
                            .unwrap_or_else(|| parent_base.only_child.into_iter().collect())
                    });
                    if let Some(slot) = kids.iter_mut().find(|child| **child == id) {
                        *slot = heir;
                    }
                    let p = self.patch_mut(parent);
                    if p.only_child == Some(id) {
                        p.only_child = Some(heir);
                    }
                }
                self.push_dirty(parent);
            }
            self.evicted_checkpoints = self.evicted_checkpoints.saturating_add(1);
            self.demote_expired_reused(page_horizon, node_horizon);
            Some(OverlayEviction {
                snapshot: base_node.snapshot,
                freed_page_slices: Vec::new(),
            })
        }

        fn demote_expired_reused(&mut self, page_horizon: u64, node_horizon: u64) {
            if self.base.reused_by_node_epoch.is_empty() || self.evicted_checkpoints < node_horizon
            {
                return;
            }
            let snapshot_horizon = node_horizon.saturating_mul(2);
            let cutoff = self.evicted_checkpoints - node_horizon;
            let mut newly_demoted = Vec::new();
            for &(reused_at_nodes, id) in self
                .base
                .reused_by_node_epoch
                .range(..=(cutoff, CheckpointId::new(u64::MAX)))
            {
                if self.evicted.contains(&id) || self.demoted.contains(&id) {
                    continue;
                }
                let node = &self.base.nodes[&id];
                let page_turnover = self
                    .evicted_pages
                    .saturating_sub(node.reused_at_evicted_pages);
                let node_turnover = self.evicted_checkpoints.saturating_sub(reused_at_nodes);
                if (page_turnover >= page_horizon && node_turnover >= node_horizon)
                    || node_turnover >= snapshot_horizon
                {
                    newly_demoted.push(id);
                }
            }
            for id in newly_demoted {
                self.demoted.insert(id);
                self.patch_mut(id).reused = false;
                self.push_dirty(id);
            }
        }
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        fn usize(&mut self, bound: usize) -> usize {
            (self.next() >> 16) as usize % bound.max(1)
        }
    }

    fn build_branched_cache(
        sessions: usize,
        depth: usize,
        branches_per_session: usize,
        seed: u64,
    ) -> (PrefixCheckpointCache, Vec<CheckpointId>) {
        let mut rng = Lcg(seed);
        let max_nodes = sessions * (1 + branches_per_session * depth) + 32;
        let max_pages = max_nodes * 2 + 64;
        let mut cache =
            PrefixCheckpointCache::new([7; 32], max_pages as u32, max_nodes as u32, 64).unwrap();
        let mut next_page = 0u32;
        let mut next_snap = 0u32;
        let mut all_ids = Vec::with_capacity(max_nodes);
        for s in 0..sessions {
            let base_tok = (s as u32) * 100_000 + (seed as u32).wrapping_mul(7_919);
            let mut root_h = PrefixHistory::new([7; 32]);
            root_h
                .append(&(0..64u32).map(|t| base_tok + t).collect::<Vec<_>>(), &[])
                .unwrap();
            let root_pages = vec![PageId(next_page)];
            next_page += 1;
            let root_snap = SnapshotId(next_snap);
            next_snap += 1;
            let root_id = match cache
                .publish(
                    &root_h,
                    &Publication {
                        parent: None,
                        consumed_tokens: 64,
                        tail_pages: root_pages,
                        snapshot: StateSnapshot {
                            id: root_snap,
                            consumed_tokens: 64,
                        },
                        ready_after: Fence(0),
                    },
                )
                .unwrap()
            {
                PublishResult::Created { id, .. } => id,
                other => panic!("unexpected publish result: {other:?}"),
            };
            all_ids.push(root_id);

            for b in 0..branches_per_session {
                let mut h = root_h.clone();
                let mut parent = Some(root_id);
                for d in 1..=depth {
                    let branch_tok = base_tok + ((b as u32 + 1) * 10_000) + (d as u32 * 128);
                    let extra = if rng.usize(4) == 0 { 0 } else { 1 };
                    let tok_add = if extra == 0 { 32u32 } else { 64u32 };
                    h.append(
                        &(0..tok_add).map(|t| branch_tok + t).collect::<Vec<_>>(),
                        &[],
                    )
                    .unwrap();
                    let consumed = h.token_count();
                    let prev_pages = parent.map_or(0, |p| {
                        (cache.nodes[&p].prefix.consumed_tokens / 64) as usize
                    });
                    let cur_pages = (consumed / 64) as usize;
                    let delta_pages = cur_pages.saturating_sub(prev_pages);
                    let tail_pages: Vec<PageId> = (0..delta_pages)
                        .map(|_| {
                            let p = PageId(next_page);
                            next_page += 1;
                            p
                        })
                        .collect();
                    let snap = SnapshotId(next_snap);
                    next_snap += 1;
                    let id = match cache
                        .publish(
                            &h,
                            &Publication {
                                parent,
                                consumed_tokens: consumed,
                                tail_pages,
                                snapshot: StateSnapshot {
                                    id: snap,
                                    consumed_tokens: consumed,
                                },
                                ready_after: Fence(0),
                            },
                        )
                        .unwrap()
                    {
                        PublishResult::Created { id, .. } => id,
                        other => panic!("unexpected publish result: {other:?}"),
                    };
                    if d < depth {
                        match rng.usize(4) {
                            0 => {
                                let _ = cache.promote(id, RetentionRole::Message, 1);
                            }
                            1 => {
                                let _ = cache.promote(id, RetentionRole::Anchor, 1);
                            }
                            _ => {}
                        }
                    }
                    all_ids.push(id);
                    parent = Some(id);
                }
            }
        }
        cache.advance_completed(Fence(10)).unwrap();
        // Mix of reused hits, varied epochs, and occasional pins to stress all protection tiers.
        for (i, &id) in all_ids.iter().enumerate() {
            if rng.usize(4) == 0 {
                let epoch = 1 + (i as u64 % 7);
                let _ = cache.touch_hit(id, epoch);
            }
            if rng.usize(11) == 0 {
                let _ = cache.pin(id);
            }
        }
        cache.advance_completed(Fence(20)).unwrap();
        (cache, all_ids)
    }

    #[test]
    fn lazy_page_pressure_key_defers_sort_until_needed_and_matches_full_sort() {
        let (cache, _) = build_branched_cache(8, 4, 2, 42);
        let cat = EvictableCatalog::build(&cache);
        assert!(
            cat.by_page_pressure_key.get().is_none(),
            "build() must defer by_page_pressure_key sort"
        );
        let ov = EvictionOverlay::new(&cache);
        let _ = ov.select_victim(Some(&cat), None, None, PageReleaseMode::None, |_| false);
        assert!(
            cat.by_page_pressure_key.get().is_none(),
            "PageReleaseMode::None must not force page_pressure_order"
        );
        let _ = ov.select_victim(
            Some(&cat),
            None,
            None,
            PageReleaseMode::LeafOnly {
                skip_pinned_ancestors: true,
            },
            |_| false,
        );
        assert!(
            cat.by_page_pressure_key.get().is_none(),
            "LeafOnly with available leaves must not force page_pressure_order"
        );
        let legacy = LegacyEvictableCatalog::build(&cache);
        let order = cat.page_pressure_order();
        assert_eq!(order, legacy.by_page_pressure_key.as_slice());
        assert!(cat.by_page_pressure_key.get().is_some());
    }

    #[test]
    fn differential_parity_matches_legacy_oracle_across_modes_budgets_compactions_and_commits() {
        let modes = [
            PageReleaseMode::None,
            PageReleaseMode::LeafOnly {
                skip_pinned_ancestors: false,
            },
            PageReleaseMode::LeafOnly {
                skip_pinned_ancestors: true,
            },
            PageReleaseMode::AllSnapshots,
            PageReleaseMode::AliasedPredicate,
        ];

        for seed in 1u64..=32 {
            let mut rng = Lcg(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let (mut cache, _) = build_branched_cache(5, 4, 2, seed);
            let mut opt_cat = EvictableCatalog::build(&cache);
            let mut leg_cat = LegacyEvictableCatalog::build(&cache);

            // Commit a few real evictions and incrementally update both catalogs first.
            for _ in 0..4 {
                if let Some(vid) = cache.eviction_candidate(None, true) {
                    let parent = cache.nodes[&vid].parent;
                    let report = cache.evict_checkpoint(vid).unwrap();
                    opt_cat.record_committed_eviction(vid, parent, report.heir);
                    leg_cat.record_committed_eviction(vid, parent, report.heir);
                }
            }
            let opt_cat_clone = opt_cat.clone();
            let leg_cat_clone = leg_cat.clone();

            let mut opt_ov = EvictionOverlay::new(&cache);
            let mut leg_ov = LegacyEvictionOverlay::new(&cache);

            for step in 0..48 {
                let mode = modes[rng.usize(modes.len())];
                let below = if rng.usize(3) == 0 {
                    Some(RetentionRank {
                        role: match rng.usize(3) {
                            0 => RetentionRole::Endpoint,
                            1 => RetentionRole::Message,
                            _ => RetentionRole::Anchor,
                        },
                        use_epoch: 1 + rng.usize(8) as u64,
                        consumed_tokens: (rng.usize(6) * 32) as u64,
                    })
                } else {
                    None
                };
                let budget = below.and_then(|_| {
                    if rng.usize(2) == 0 {
                        Some((rng.usize(4) * 64) as u64)
                    } else {
                        None
                    }
                });
                let use_cat = rng.usize(4) != 0;
                let use_clone = rng.usize(3) == 0;
                let alias_salt = rng.next();
                let snap_pred = |s: SnapshotId| ((u64::from(s.0) ^ alias_salt) & 3) == 0;

                if step % 6 == 0 {
                    let mut opt_snaps = Vec::new();
                    let mut leg_snaps = Vec::new();
                    let opt_cnt = opt_ov.for_each_evictable_snapshot(below, budget, |s| {
                        opt_snaps.push(s.0);
                    });
                    let leg_cnt = leg_ov.for_each_evictable_snapshot(below, budget, |s| {
                        leg_snaps.push(s.0);
                    });
                    opt_snaps.sort_unstable();
                    leg_snaps.sort_unstable();
                    assert_eq!(opt_cnt, leg_cnt, "seed={seed} step={step} count mismatch");
                    assert_eq!(
                        opt_snaps, leg_snaps,
                        "seed={seed} step={step} snaps mismatch"
                    );
                }

                let opt_v = opt_ov.select_victim(
                    use_cat.then_some(if use_clone { &opt_cat_clone } else { &opt_cat }),
                    below,
                    budget,
                    mode,
                    snap_pred,
                );
                let leg_v = leg_ov.select_victim(
                    use_cat.then_some(if use_clone { &leg_cat_clone } else { &leg_cat }),
                    below,
                    budget,
                    mode,
                    snap_pred,
                );
                assert_eq!(
                    opt_v, leg_v,
                    "seed={seed} step={step} mode={mode:?} use_cat={use_cat} below={below:?} budget={budget:?}"
                );

                // Verify exact bijection between `dirty_candidates` and `patches` (zero zombies,
                // zero silently dropped patches, and every intrusive `dirty_idx` matches `pos`).
                assert_eq!(
                    opt_ov.dirty_candidates.len(),
                    opt_ov.patches.len(),
                    "seed={seed} step={step}: dirty_candidates / patches bijection broken"
                );
                for (pos, &did) in opt_ov.dirty_candidates.iter().enumerate() {
                    assert!(!opt_ov.evicted.contains(&did));
                    assert_eq!(opt_ov.patches[&did].dirty_idx, pos as u32);
                }

                let Some((vid, _)) = opt_v else {
                    continue;
                };
                let opt_ev = opt_ov.evict_immediate(vid);
                let leg_ev = leg_ov.evict_immediate(vid);
                match (opt_ev, leg_ev) {
                    (Some(oe), Some(le)) => {
                        assert_eq!(oe.snapshot, le.snapshot);
                        let mut op: Vec<PageId> = oe
                            .freed_page_slices
                            .iter()
                            .flat_map(|s| s.iter().copied())
                            .collect();
                        let mut lp: Vec<PageId> = le
                            .freed_page_slices
                            .iter()
                            .flat_map(|s| s.iter().copied())
                            .collect();
                        op.sort_unstable();
                        lp.sort_unstable();
                        assert_eq!(op, lp, "seed={seed} step={step} freed pages mismatch");
                    }
                    (None, None) => {}
                    _ => panic!("seed={seed} step={step} evict_immediate Some/None mismatch"),
                }
            }
        }
    }

    #[test]
    fn reused_floor_does_not_skip_deferred_page_turnover_demotion() {
        // Construct a small cache with multiple reused nodes having staggered
        // `reused_at_evicted_pages` so an earlier `(reused_at_nodes, id)` fails the page
        // turnover gate on early evictions while a later node passes, and then the earlier
        // node passes once more pages are evicted. Verify bit-exact parity with Legacy.
        let (mut cache, ids) = build_branched_cache(6, 3, 2, 777);
        // Mark several leaves reused at different evicted_pages watermarks by committing
        // real leaf evictions in between `touch_hit` calls.
        let mut touched = Vec::new();
        for &id in ids.iter().take(12) {
            if cache.nodes.contains_key(&id) {
                let _ = cache.touch_hit(id, 5);
                touched.push(id);
                if let Some(v) = cache.eviction_candidate(None, true)
                    && !touched.contains(&v)
                {
                    let _ = cache.evict_checkpoint(v);
                }
            }
        }
        // Artificially raise `reused_at_evicted_pages` on the earliest reused entry so it
        // waits on `page_turnover` even after `node_turnover >= node_horizon`.
        if let Some(&(_, first_reused)) = cache.reused_by_node_epoch.iter().next() {
            let bump = cache.evicted_pages + 4;
            cache
                .nodes
                .get_mut(&first_reused)
                .unwrap()
                .reused_at_evicted_pages = bump;
        }
        let opt_cat = EvictableCatalog::build(&cache);
        let leg_cat = LegacyEvictableCatalog::build(&cache);
        let mut opt_ov = EvictionOverlay::new(&cache);
        let mut leg_ov = LegacyEvictionOverlay::new(&cache);
        let mut evicted_count = 0usize;
        while let Some((vid, cost)) =
            opt_ov.select_victim(Some(&opt_cat), None, None, PageReleaseMode::None, |_| false)
        {
            let leg_v =
                leg_ov.select_victim(Some(&leg_cat), None, None, PageReleaseMode::None, |_| false);
            assert_eq!(Some((vid, cost)), leg_v);
            let _ = opt_ov.evict_immediate(vid);
            let _ = leg_ov.evict_immediate(vid);
            assert_eq!(opt_ov.demoted, leg_ov.demoted);
            evicted_count += 1;
        }
        assert!(
            evicted_count >= 16,
            "must drain enough checkpoints to cross node/page horizons"
        );
        assert_eq!(
            leg_ov.select_victim(Some(&leg_cat), None, None, PageReleaseMode::None, |_| false),
            None
        );
    }

    #[test]
    fn lazy_page_pressure_monotonic_cursors_and_dirty_rebuild_invariants_hold() {
        let (cache, _ids) = build_branched_cache(32, 3, 2, 0xCAFE_1234);
        let catalog = EvictableCatalog::build(&cache);

        // 1. Lazy OnceLock: building the catalog must NOT eagerly materialize `by_page_pressure_key`.
        assert!(
            catalog.by_page_pressure_key.get().is_none(),
            "by_page_pressure_key must stay uninitialized until PagePressure is requested"
        );
        let mut ov = EvictionOverlay::new(&cache);
        let first_v = ov
            .select_victim(Some(&catalog), None, None, PageReleaseMode::None, |_| false)
            .expect("initial victim");
        assert!(
            catalog.by_page_pressure_key.get().is_none(),
            "PageReleaseMode::None must not trigger lazy by_page_pressure_key initialization"
        );

        // Requesting AllSnapshots materializes the lazy OnceLock exactly once.
        let pressure_v = ov
            .select_victim(
                Some(&catalog),
                None,
                None,
                PageReleaseMode::AllSnapshots,
                |_| false,
            )
            .expect("pressure victim");
        assert!(
            catalog.by_page_pressure_key.get().is_some(),
            "PageReleaseMode::AllSnapshots must populate by_page_pressure_key"
        );
        assert_eq!(
            catalog.page_pressure_order().len(),
            catalog.entries.len(),
            "page_pressure_order must index every catalog entry"
        );

        // 2. Monotonic cursor advancement across sequential evictions (no O(N) full-table rescan).
        let _ = ov.evict_immediate(first_v.0);
        let _ = ov.evict_immediate(pressure_v.0);
        let mut prev_ev_cursor = ov.cursor_eviction.get();
        let mut prev_pr_cursor = ov.cursor_pressure.get();
        for _ in 0..32 {
            let Some((vid, _)) =
                ov.select_victim(Some(&catalog), None, None, PageReleaseMode::None, |_| false)
            else {
                break;
            };
            let _ = ov.evict_immediate(vid);
            let cur_ev = ov.cursor_eviction.get();
            assert!(
                cur_ev >= prev_ev_cursor,
                "cursor_eviction regressed: {prev_ev_cursor} -> {cur_ev}"
            );
            prev_ev_cursor = cur_ev;

            let _ = ov.select_victim(
                Some(&catalog),
                None,
                None,
                PageReleaseMode::AllSnapshots,
                |_| false,
            );
            let cur_pr = ov.cursor_pressure.get();
            assert!(
                cur_pr >= prev_pr_cursor,
                "cursor_pressure regressed: {prev_pr_cursor} -> {cur_pr}"
            );
            prev_pr_cursor = cur_pr;
        }
        assert!(
            prev_ev_cursor > 0 && prev_pr_cursor > 0,
            "cursors must strictly advance past evicted leading entries: ev={prev_ev_cursor} pr={prev_pr_cursor}"
        );

        // Switching to a fresh catalog (new monotonic `catalog_id`) resets cursors cleanly.
        let catalog2 = EvictableCatalog::build(&cache);
        assert_ne!(catalog.catalog_id, catalog2.catalog_id);
        let _ = ov.select_victim(Some(&catalog2), None, None, PageReleaseMode::None, |_| {
            false
        });
        assert_eq!(ov.cursor_catalog_id.get(), catalog2.catalog_id);

        // 3. `rebuild_dirty_candidates` restores an exact bijection from `self.patches`.
        assert!(
            !ov.patches.is_empty(),
            "branched evictions must produce patched parent nodes"
        );
        ov.dirty_candidates.clear();
        for patch in ov.patches.values_mut() {
            patch.dirty_idx = NO_DIRTY_IDX;
        }
        ov.rebuild_dirty_candidates();
        assert_eq!(ov.dirty_candidates.len(), ov.patches.len());
        for (pos, &did) in ov.dirty_candidates.iter().enumerate() {
            assert_eq!(ov.patches[&did].dirty_idx, pos as u32);
        }
    }

    #[test]
    #[ignore = "CPU release A/B microbenchmark for EvictableCatalog + EvictionOverlay at C256-C2048"]
    fn bench_eviction_sim_c256_to_c2048() {
        use std::time::Instant;

        fn mix(h: u64, v: u64) -> u64 {
            (h ^ v).wrapping_mul(0x0000_0100_0000_01b3)
        }

        // 1. Catalog build across 512 / 2048 / 4096 checkpoints.
        let (cache_512, _) = build_branched_cache(64, 3, 2, 101); // ~448 nodes
        let (cache_2048, _) = build_branched_cache(256, 3, 2, 202); // ~1,792 nodes
        let (cache_4096, _) = build_branched_cache(512, 3, 2, 303); // ~3,584 nodes

        let mut chk = 0xcbf2_9ce4_8422_2325u64;

        let t0 = Instant::now();
        for _ in 0..1000 {
            let c = EvictableCatalog::build(&cache_512);
            chk = mix(chk, c.entries.len() as u64);
            std::hint::black_box(&c);
        }
        let build_512_us = t0.elapsed().as_secs_f64() * 1e6 / 1000.0;

        let t0 = Instant::now();
        for _ in 0..300 {
            let c = EvictableCatalog::build(&cache_2048);
            chk = mix(chk, c.entries.len() as u64);
            std::hint::black_box(&c);
        }
        let build_2048_us = t0.elapsed().as_secs_f64() * 1e6 / 300.0;

        let t0 = Instant::now();
        for _ in 0..150 {
            let c = EvictableCatalog::build(&cache_4096);
            chk = mix(chk, c.entries.len() as u64);
            std::hint::black_box(&c);
        }
        let build_4096_us = t0.elapsed().as_secs_f64() * 1e6 / 150.0;

        // 2. Multi-victim catalog quoting: PageReleaseMode::None (N~1792 K=128, N~3584 K=256).
        let cat_2048 = EvictableCatalog::build(&cache_2048);
        let cat_4096 = EvictableCatalog::build(&cache_4096);

        let t0 = Instant::now();
        for _ in 0..100 {
            let mut ov = EvictionOverlay::new(&cache_2048);
            for _ in 0..128 {
                let Some((vid, cost)) =
                    ov.select_victim(Some(&cat_2048), None, None, PageReleaseMode::None, |_| {
                        false
                    })
                else {
                    break;
                };
                chk = mix(chk, vid.value() ^ cost);
                let ev = ov.evict_immediate(vid).unwrap();
                chk = mix(chk, u64::from(ev.snapshot.0));
            }
        }
        let quote_none_2048_128_us = t0.elapsed().as_secs_f64() * 1e6 / 100.0;

        let t0 = Instant::now();
        for _ in 0..50 {
            let mut ov = EvictionOverlay::new(&cache_4096);
            for _ in 0..256 {
                let Some((vid, cost)) =
                    ov.select_victim(Some(&cat_4096), None, None, PageReleaseMode::None, |_| {
                        false
                    })
                else {
                    break;
                };
                chk = mix(chk, vid.value() ^ cost);
                let ev = ov.evict_immediate(vid).unwrap();
                chk = mix(chk, u64::from(ev.snapshot.0));
            }
        }
        let quote_none_4096_256_us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;

        // 3. Multi-victim catalog quoting: PageReleaseMode::LeafOnly (N~3584 K=256).
        let t0 = Instant::now();
        for _ in 0..50 {
            let mut ov = EvictionOverlay::new(&cache_4096);
            for _ in 0..256 {
                let Some((vid, cost)) = ov.select_victim(
                    Some(&cat_4096),
                    None,
                    None,
                    PageReleaseMode::LeafOnly {
                        skip_pinned_ancestors: true,
                    },
                    |_| false,
                ) else {
                    break;
                };
                chk = mix(chk, vid.value() ^ cost);
                let ev = ov.evict_immediate(vid).unwrap();
                chk = mix(chk, u64::from(ev.snapshot.0));
            }
        }
        let quote_leaf_4096_256_us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;

        // 4. Multi-victim catalog quoting: AliasedPredicate (N~1792 K=128).
        let t0 = Instant::now();
        for _ in 0..50 {
            let mut ov = EvictionOverlay::new(&cache_2048);
            for _ in 0..128 {
                let Some((vid, cost)) = ov.select_victim(
                    Some(&cat_2048),
                    None,
                    None,
                    PageReleaseMode::AliasedPredicate,
                    |s| (s.0 & 3) == 0,
                ) else {
                    break;
                };
                chk = mix(chk, vid.value() ^ cost);
                let ev = ov.evict_immediate(vid).unwrap();
                chk = mix(chk, u64::from(ev.snapshot.0));
            }
        }
        let quote_aliased_2048_128_us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;

        // 5. No-catalog multi-victim quoting with reused demotions (N~1792 K=128).
        let t0 = Instant::now();
        for _ in 0..50 {
            let mut ov = EvictionOverlay::new(&cache_2048);
            for _ in 0..128 {
                let Some((vid, cost)) =
                    ov.select_victim(None, None, None, PageReleaseMode::None, |_| false)
                else {
                    break;
                };
                chk = mix(chk, vid.value() ^ cost);
                let ev = ov.evict_immediate(vid).unwrap();
                chk = mix(chk, u64::from(ev.snapshot.0));
            }
        }
        let quote_nocat_2048_128_us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;

        println!(
            "EVICTION_SIM_BENCH build_512_us={build_512_us:.2} build_2048_us={build_2048_us:.2} build_4096_us={build_4096_us:.2} quote_none_2048_128_us={quote_none_2048_128_us:.2} quote_none_4096_256_us={quote_none_4096_256_us:.2} quote_leaf_4096_256_us={quote_leaf_4096_256_us:.2} quote_aliased_2048_128_us={quote_aliased_2048_128_us:.2} quote_nocat_2048_128_us={quote_nocat_2048_128_us:.2} chk={chk:#018x}"
        );
    }
}
