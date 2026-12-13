/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Zero-clone eviction catalog and delta overlay for read-only multi-victim snapshot quoting.

use super::{
    Checkpoint, CheckpointId, FastU64Map, FastU64Set, Fence, PageId, PrefixCheckpointCache,
    RetentionRank, RetentionRole, SnapshotId,
};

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
    fn budget_cost(self, below: Option<RetentionRank>, protected_token_budget: Option<u64>) -> Option<u64> {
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
#[derive(Clone, Debug)]
pub(crate) struct EvictableCatalog {
    entries: Vec<EvictableEntry>,
    /// Indices into `entries` sorted ascending by `(protection_tier, retention_rank, id)`.
    by_eviction_key: Vec<u32>,
    /// Indices into `entries` sorted ascending by page-pressure priority when `can_free_page == true`.
    by_page_pressure_key: Vec<u32>,
    /// Subset of `entries` with `has_leaf_pages == true`, sorted ascending by `page_pressure_key`
    /// (identical to `eviction_key` order because leaves have `role_preserving == false`).
    page_leaf_indices: Vec<u32>,
    /// Base entries invalidated by committed evictions in a multi-lane commit batch.
    invalidated: FastU64Set<CheckpointId>,
    /// Live nodes whose eligibility/priority changed after committed evictions in a commit batch.
    extra_candidates: Vec<CheckpointId>,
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
        let by_eviction_key: Vec<u32> = (0..entries.len() as u32).collect();
        let mut by_page_pressure_key: Vec<u32> = (0..entries.len() as u32).collect();
        by_page_pressure_key.sort_unstable_by_key(|&idx| entries[idx as usize].page_pressure_key());
        Self {
            entries,
            by_eviction_key,
            by_page_pressure_key,
            page_leaf_indices,
            invalidated: FastU64Set::default(),
            extra_candidates: Vec::new(),
        }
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
                if !self.extra_candidates.contains(&id) {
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
        }
    }

    #[inline]
    fn is_evicted_or_patched(&self, id: CheckpointId) -> bool {
        self.evicted.contains(&id) || self.patches.contains_key(&id)
    }

    #[inline]
    fn push_dirty(&mut self, id: CheckpointId) {
        if !self.dirty_candidates.contains(&id) {
            self.dirty_candidates.push(id);
        }
    }

    fn patch_mut(&mut self, id: CheckpointId) -> &mut SimNodePatch {
        let base = self.base;
        self.patches.entry(id).or_insert_with(|| {
            let node = &base.nodes[&id];
            SimNodePatch {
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

    #[inline]
    fn eff_parent(&self, node: &Checkpoint) -> Option<CheckpointId> {
        self.patches
            .get(&node.id)
            .map_or(node.parent, |patch| patch.parent)
    }

    #[inline]
    fn eff_child_count(&self, node: &Checkpoint) -> usize {
        self.patches
            .get(&node.id)
            .map_or(node.child_count, |patch| patch.child_count)
    }

    #[inline]
    fn eff_only_child(&self, node: &Checkpoint) -> Option<CheckpointId> {
        self.patches
            .get(&node.id)
            .map_or(node.only_child, |patch| patch.only_child)
    }

    #[inline]
    fn eff_last_use(&self, node: &Checkpoint) -> Fence {
        self.patches
            .get(&node.id)
            .map_or(node.last_use, |patch| patch.last_use)
    }

    #[inline]
    fn eff_reused(&self, node: &Checkpoint) -> bool {
        self.patches
            .get(&node.id)
            .map_or(node.reused, |patch| patch.reused)
    }

    #[inline]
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
        let protection_tier = Checkpoint::protection_tier_for(eff_reused, node.published_children);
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

    /// Visits the snapshot ID of every currently-live checkpoint that is immediately evictable
    /// for `(below, protected_token_budget)`, returning the total count of evictable checkpoints.
    pub(crate) fn for_each_evictable_snapshot(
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
            if self.evaluate_node(node, below, protected_token_budget).is_some() {
                count += 1;
                f(node.snapshot);
            }
        }
        for &id in &self.dirty_candidates {
            if let Some(node) = self.base.nodes.get(&id)
                && self.evaluate_node(node, below, protected_token_budget).is_some()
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
        let eval_can_free = |e: EvictableEntry, snap_fn: &mut dyn FnMut(SnapshotId) -> bool| -> bool {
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
                    debug_assert!(!e.has_pins);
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
                        if below.is_some_and(|limit| (e.rank, e.id.value()) >= (limit, next_id)) {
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
                        // Entries are sorted ascending by `page_pressure_key`, so the first
                        // `can_free == true` entry strictly beats every remaining catalog entry.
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
                        debug_assert!(!e.has_pins);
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

    /// Logically retires or compacts `id` inside the overlay, returning the immediately
    /// reusable snapshot and leaf tail-page slices (matching `evict_checkpoint` +
    /// `advance_completed(base.completed)` for an immediate victim).
    pub(crate) fn evict_immediate(&mut self, id: CheckpointId) -> Option<OverlayEviction<'a>> {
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

        // Compaction (`child_count == 1`):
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
        if self.base.reused_by_node_epoch.is_empty() || self.evicted_checkpoints < node_horizon {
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
            let page_turnover = self.evicted_pages.saturating_sub(node.reused_at_evicted_pages);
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
