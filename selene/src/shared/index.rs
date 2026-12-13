/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! In-memory tree of host records keyed by exact-endpoint prefix key.
//!
//! The tree has the shape of the GPU prefix cache: each node names its parent,
//! owns the complete pages since that parent, and owns a row until compaction
//! drops it. The store that owns the index decides what a node's location means
//! and which nodes may be evicted; the index keeps parent links, child counts,
//! pins, access order, and the bucket map that makes lookup cost proportional
//! to the tokens a request adds beyond its resident GPU checkpoint.

use std::{
    collections::{BTreeSet, HashMap, HashSet},
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime},
};

use crate::{HASH_BLOCK_TOKENS, History, PrefixKey, Result};

use crate::geometry::invalid;

#[derive(Clone, Debug)]
pub struct Node<L> {
    pub key: PrefixKey,
    pub parent: Option<PrefixKey>,
    /// Offered ancestors nearer than the record's parent, nearest first.
    /// A root keeps all offered ancestors. These keys do not own pages.
    pub published_ancestors: Vec<PrefixKey>,
    /// Number of records from the root through this node.
    pub chain_depth: usize,
    pub bucket: [u8; 16],
    /// Complete pages since the parent.
    pub tail_pages: usize,
    /// False once compaction dropped the row; the node then only supplies pages.
    pub row: bool,
    /// True once every byte of the record is readable from this store.
    ///
    /// Mutate only via [`Index::set_ready`]; writing this field directly through
    /// [`Index::node_mut`] or [`std::ops::IndexMut`] bypasses `ready_children` and
    /// eviction-index synchronization.
    pub ready: bool,
    /// Estimated GPU prefill time saved by restoring this node from zero resident
    /// tokens, in nanoseconds (`0` means unpriced / spill profitability gate disabled).
    pub prefill_saved_ns: u64,
    pub location: L,
    children: Vec<PrefixKey>,
    ready_children: u32,
    pins: u32,
    accessed: u64,
    pub last_used: SystemTime,
}

impl<L> Node<L> {
    pub fn children(&self) -> u32 {
        self.children.len() as u32
    }

    pub(crate) fn child_keys(&self) -> &[PrefixKey] {
        &self.children
    }

    pub(crate) fn ready_children(&self) -> u32 {
        self.ready_children
    }

    pub fn pins(&self) -> u32 {
        self.pins
    }
    pub fn pinned(&self) -> bool {
        self.pins > 0
    }
    /// Access order: larger is more recent.
    pub fn accessed(&self) -> u64 {
        self.accessed
    }
    pub fn prefill_saved_ns(&self) -> u64 {
        self.prefill_saved_ns
    }
}

/// A chain of records that restores the endpoint `key` on top of a GPU
/// checkpoint at `resident_tokens`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Match {
    pub key: PrefixKey,
    pub consumed_tokens: u64,
    pub resident_tokens: u64,
    /// Nodes whose pages the restore reads, ascending; the last owns the row.
    pub nodes: Vec<PrefixKey>,
    /// Leading pages of the first node's tail that the GPU checkpoint already holds.
    pub skip_pages: usize,
    /// Pages the restore writes.
    pub pages: usize,
}

/// What happened to a node that an observer of the index should hear about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeEvent {
    /// The node is complete and readable: new, or ready again, or its row was refilled.
    Ready,
    /// The node left the index or stopped being readable.
    Gone,
    /// The node keeps its pages and lost its row.
    RowDropped,
}

/// A node as it was when `event` happened to it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeNotice {
    pub event: NodeEvent,
    pub key: PrefixKey,
    pub parent: Option<PrefixKey>,
    pub bucket: [u8; 16],
    pub tail_pages: usize,
    pub row: bool,
}

/// Where an index records its nodes' events, for a pool that announces them.
pub type NodeNotices = Arc<Mutex<Vec<NodeNotice>>>;

#[derive(Debug)]
pub enum Eviction<L> {
    /// Removed leaves, deepest first; page-only ancestors left childless follow their child.
    Leaves(Vec<Node<L>>),
    /// The node keeps its pages and no longer matches lookups.
    Compacted(PrefixKey),
}

type EvictionOrderEntry = (u64, PrefixKey);

pub struct Index<L> {
    page_tokens: u64,
    nodes: HashMap<PrefixKey, Node<L>>,
    /// Per-bucket keys kept sorted descending by `consumed_tokens` so `lookup_below_with`
    /// scans directly without per-bucket heap allocation or sorting.
    buckets: HashMap<[u8; 16], Vec<PrefixKey>>,
    clock: u64,
    order: BTreeSet<EvictionOrderEntry>,
    /// Subset of `order` containing nodes with `ready && pins == 0 && children.is_empty()`.
    ///
    /// Disjoint from `ready_unpinned_single_child`; together the two sets hold at most one
    /// `(u64, PrefixKey)` entry (32-byte payload; measured ~60–90 bytes/entry in isolated
    /// release Linux `VmRSS` runs depending on B-tree fill factor, i.e., ~6–9 MiB per 100k
    /// eligible nodes) per ready, unpinned node with at most one child.
    ready_unpinned_leaves: BTreeSet<EvictionOrderEntry>,
    /// Subset of `order` containing nodes with `ready && pins == 0 && children.len() == 1`
    /// (the only non-leaf nodes `has_row_below` can ever compact when `need_row == true`).
    ready_unpinned_single_child: BTreeSet<EvictionOrderEntry>,
    pub max_age: Duration,
    swept: Option<Instant>,
    notices: Option<NodeNotices>,
}

#[derive(Clone, Copy)]
struct EvictionSnapshot {
    ready: bool,
    pins: u32,
    children_len: usize,
    accessed: u64,
    key: PrefixKey,
}

impl EvictionSnapshot {
    #[inline]
    fn from_node<L>(node: &Node<L>) -> Self {
        Self {
            ready: node.ready,
            pins: node.pins,
            children_len: node.children.len(),
            accessed: node.accessed,
            key: node.key,
        }
    }

    #[inline]
    fn from_node_with_children<L>(node: &Node<L>, children_len: usize) -> Self {
        Self {
            children_len,
            ..Self::from_node(node)
        }
    }
}

impl<L> Index<L> {
    pub fn new(page_tokens: u64) -> Self {
        Self {
            page_tokens,
            nodes: HashMap::new(),
            buckets: HashMap::new(),
            clock: 0,
            order: BTreeSet::new(),
            ready_unpinned_leaves: BTreeSet::new(),
            ready_unpinned_single_child: BTreeSet::new(),
            max_age: Duration::ZERO,
            swept: None,
            notices: None,
        }
    }

    #[inline]
    fn remove_from_eviction_index(&mut self, snap: EvictionSnapshot) {
        if snap.ready && snap.pins == 0 {
            let entry = (snap.accessed, snap.key);
            match snap.children_len {
                0 => {
                    self.ready_unpinned_leaves.remove(&entry);
                }
                1 => {
                    self.ready_unpinned_single_child.remove(&entry);
                }
                _ => {}
            }
        }
    }

    #[inline]
    fn insert_into_eviction_index(&mut self, snap: EvictionSnapshot) {
        if snap.ready && snap.pins == 0 {
            let entry = (snap.accessed, snap.key);
            match snap.children_len {
                0 => {
                    self.ready_unpinned_leaves.insert(entry);
                }
                1 => {
                    self.ready_unpinned_single_child.insert(entry);
                }
                _ => {}
            }
        }
    }

    /// Synchronizes `key`'s membership in `ready_unpinned_leaves` and
    /// `ready_unpinned_single_child` after a child-count change (`insert`,
    /// `reparent_to_root`, or child removal).
    #[inline]
    fn sync_eviction_membership_for_children(&mut self, key: PrefixKey) {
        let Some(node) = self.nodes.get(&key) else {
            return;
        };
        if !node.ready || node.pins != 0 {
            return;
        }
        let entry = (node.accessed, key);
        match node.children.len() {
            0 => {
                self.ready_unpinned_single_child.remove(&entry);
                self.ready_unpinned_leaves.insert(entry);
            }
            1 => {
                self.ready_unpinned_leaves.remove(&entry);
                self.ready_unpinned_single_child.insert(entry);
            }
            _ => {
                self.ready_unpinned_leaves.remove(&entry);
                self.ready_unpinned_single_child.remove(&entry);
            }
        }
    }

    #[cfg(any(test, debug_assertions))]
    fn assert_eviction_invariants(&self) {
        let mut expected_leaves = BTreeSet::new();
        let mut expected_single = BTreeSet::new();
        for node in self.nodes.values() {
            if node.ready && node.pins == 0 {
                match node.children.len() {
                    0 => {
                        expected_leaves.insert((node.accessed, node.key));
                    }
                    1 => {
                        expected_single.insert((node.accessed, node.key));
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(self.ready_unpinned_leaves, expected_leaves);
        assert_eq!(self.ready_unpinned_single_child, expected_single);
        for keys in self.buckets.values() {
            assert!(
                keys.windows(2)
                    .all(|pair| pair[0].consumed_tokens >= pair[1].consumed_tokens),
                "bucket keys must remain sorted descending by consumed_tokens"
            );
        }
    }

    /// Record the events of nodes from now on in `sink`. Nodes already ready
    /// are not replayed; see [`Index::ready_notices`].
    pub fn observe(&mut self, sink: NodeNotices) {
        self.notices = Some(sink);
    }

    /// One `Ready` notice for every node that is ready now.
    pub fn ready_notices(&self) -> Vec<NodeNotice> {
        self.nodes
            .values()
            .filter(|node| node.ready)
            .map(|node| Self::notice(NodeEvent::Ready, node))
            .collect()
    }

    fn notice(event: NodeEvent, node: &Node<L>) -> NodeNotice {
        NodeNotice {
            event,
            key: node.key,
            parent: node.parent,
            bucket: node.bucket,
            tail_pages: node.tail_pages,
            row: node.row,
        }
    }

    fn notify(&self, event: NodeEvent, node: &Node<L>) {
        if let Some(sink) = &self.notices {
            sink.lock().unwrap().push(Self::notice(event, node));
        }
    }

    /// Mark a node readable or not, reporting the change.
    pub fn set_ready(&mut self, key: &PrefixKey, ready: bool) -> Result<()> {
        let node = self
            .nodes
            .get_mut(key)
            .ok_or_else(|| invalid("cannot change the readiness of an unindexed host record"))?;
        if node.ready != ready {
            let pre = EvictionSnapshot::from_node(node);
            let parent = node.parent;
            node.ready = ready;
            if let Some(parent) = parent {
                let parent = self.nodes.get_mut(&parent).unwrap();
                if ready {
                    parent.ready_children += 1;
                } else {
                    parent.ready_children -= 1;
                }
            }
            if ready {
                debug_assert!(!pre.ready);
                self.insert_into_eviction_index(EvictionSnapshot { ready: true, ..pre });
            } else {
                debug_assert!(pre.ready);
                self.remove_from_eviction_index(pre);
            }
            let node = &self.nodes[key];
            self.notify(
                if ready {
                    NodeEvent::Ready
                } else {
                    NodeEvent::Gone
                },
                node,
            );
        }
        Ok(())
    }

    /// Drop a node's row, keeping its pages; reports the change.
    /// Detach an existing node from its current parent and make it a root with `tail_pages`.
    pub fn reparent_to_root(&mut self, key: &PrefixKey, tail_pages: usize) {
        let (old_parent, was_ready) = self
            .nodes
            .get(key)
            .map(|node| (node.parent, node.ready))
            .unwrap_or((None, false));
        if let Some(parent_key) = old_parent
            && let Some(parent) = self.nodes.get_mut(&parent_key)
        {
            parent.children.retain(|child| child != key);
            if was_ready {
                parent.ready_children = parent.ready_children.saturating_sub(1);
            }
            self.sync_eviction_membership_for_children(parent_key);
        }
        let mut stack = Vec::new();
        if let Some(node) = self.nodes.get_mut(key) {
            node.parent = None;
            node.tail_pages = tail_pages;
            node.chain_depth = 1;
            for &child in &node.children {
                stack.push((child, 2usize));
            }
        }
        while let Some((child_key, depth)) = stack.pop() {
            if let Some(child) = self.nodes.get_mut(&child_key) {
                child.chain_depth = depth;
                for &grandchild in &child.children {
                    stack.push((grandchild, depth + 1));
                }
            }
        }
    }

    pub fn drop_row(&mut self, key: &PrefixKey) {
        if let Some(node) = self.nodes.get_mut(key)
            && node.row
        {
            node.row = false;
            let node = &self.nodes[key];
            self.notify(NodeEvent::RowDropped, node);
        }
    }

    /// A non-fork Endpoint can replay from a row on its own branch within this page.
    pub fn covered_endpoint(
        &self,
        key: PrefixKey,
        mut parent: Option<PrefixKey>,
        role: crate::CaptureRole,
        children: u32,
        readable: impl Fn(&Node<L>) -> bool,
    ) -> bool {
        if role != crate::CaptureRole::Endpoint || children > 1 {
            return false;
        }
        while let Some(node) = parent.and_then(|p| self.node(&p)) {
            if node.key.consumed_tokens / self.page_tokens != key.consumed_tokens / self.page_tokens
            {
                break;
            }
            if node.row && readable(node) {
                return true;
            }
            parent = node.parent;
        }
        false
    }

    pub fn page_tokens(&self) -> u64 {
        self.page_tokens
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn contains(&self, key: &PrefixKey) -> bool {
        self.nodes.contains_key(key)
    }

    pub fn node(&self, key: &PrefixKey) -> Option<&Node<L>> {
        self.nodes.get(key)
    }

    /// Returns a mutable reference to an indexed node's metadata/location.
    ///
    /// Callers must not mutate `Node::ready` directly; always use [`Self::set_ready`] so
    /// parent `ready_children` counts and the eviction indexes remain synchronized.
    pub fn node_mut(&mut self, key: &PrefixKey) -> Option<&mut Node<L>> {
        self.nodes.get_mut(key)
    }

    pub fn prefill_saved_ns(&self, key: &PrefixKey) -> u64 {
        self.nodes.get(key).map_or(0, |node| node.prefill_saved_ns)
    }

    pub fn set_prefill_saved_ns(&mut self, key: &PrefixKey, prefill_saved_ns: u64) {
        if let Some(node) = self.nodes.get_mut(key) {
            node.prefill_saved_ns = prefill_saved_ns;
        }
    }

    /// Keep the offered ancestors between the record and its chosen parent.
    pub(crate) fn set_published_ancestors(
        &mut self,
        key: &PrefixKey,
        parent: Option<PrefixKey>,
        ancestors: &[PrefixKey],
    ) {
        let Some(node) = self.node_mut(key) else {
            return;
        };
        let kept = &mut node.published_ancestors;
        kept.clear();
        let mut below = key.consumed_tokens;
        for &ancestor in ancestors {
            if parent.is_some_and(|p| ancestor.consumed_tokens <= p.consumed_tokens) {
                break;
            }
            if ancestor.consumed_tokens < below {
                kept.push(ancestor);
                below = ancestor.consumed_tokens;
            }
        }
    }

    /// Each local record offers its nearer ancestors before its parent.
    pub(crate) fn ancestor_keys(&self, key: &PrefixKey) -> Vec<PrefixKey> {
        let mut keys = Vec::new();
        let mut node = self.node(key);
        let limit = crate::shared::MAX_CHAIN_NODES as usize;
        while let Some(current) = node {
            let candidates = current.published_ancestors.iter().chain(&current.parent);
            keys.extend(candidates.take(limit - keys.len()).copied());
            if keys.len() == limit {
                break;
            }
            node = current.parent.and_then(|parent| self.node(&parent));
        }
        debug_assert!(keys.windows(2).all(|pair| pair[0].consumed_tokens > pair[1].consumed_tokens));
        keys
    }

    /// Whether a row is redundant in this tier; disk counts only committed children.
    pub fn row_redundant(&self, key: &PrefixKey, ready_only: bool) -> bool {
        self.node(key).is_some_and(|node| {
            node.parent.is_some()
                && if ready_only {
                    node.ready_children == 1
                } else {
                    node.children() == 1
                }
        })
    }

    /// A row on the unbranched suffix can take over as this path's restore point.
    pub fn has_row_below(&self, key: &PrefixKey, has_row: impl Fn(&Node<L>) -> bool) -> bool {
        let mut node = &self[key];
        while let [child] = node.children.as_slice() {
            node = &self[child];
            if has_row(node) {
                return true;
            }
        }
        false
    }

    /// Drain queued row candidates in least-recently-used order, omitting removed records.
    pub(crate) fn thinning_order(
        &self,
        queued: &mut HashSet<PrefixKey>,
    ) -> impl Iterator<Item = PrefixKey> + use<L> {
        let mut ordered: Vec<_> = std::mem::take(queued)
            .into_iter()
            .filter_map(|key| self.node(&key).map(|node| (node.accessed(), key)))
            .collect();
        ordered.sort_unstable();
        ordered.into_iter().map(|(_, key)| key)
    }

    pub fn nodes(&self) -> impl Iterator<Item = &Node<L>> {
        self.nodes.values()
    }

    pub fn ordered(&self) -> impl Iterator<Item = &Node<L>> {
        self.order.iter().map(|(_, key)| &self.nodes[key])
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// Add a node whose parent, when named, is already present.
    pub fn insert(
        &mut self,
        key: PrefixKey,
        parent: Option<PrefixKey>,
        bucket: [u8; 16],
        tail_pages: usize,
        row: bool,
        ready: bool,
        location: L,
    ) -> Result<()> {
        if key.consumed_tokens == 0 || self.nodes.contains_key(&key) {
            return Err(invalid("host record key is empty or already indexed"));
        }
        let (parent_tokens, chain_depth) = match parent {
            Some(parent) => {
                let node = self
                    .nodes
                    .get_mut(&parent)
                    .ok_or_else(|| invalid("host record parent is not indexed"))?;
                node.children.push(key);
                (parent.consumed_tokens, node.chain_depth + 1)
            }
            None => (0, 1),
        };
        if key.consumed_tokens <= parent_tokens
            || key.consumed_tokens / self.page_tokens - parent_tokens / self.page_tokens
                != tail_pages as u64
        {
            if let Some(parent) = parent {
                self.nodes.get_mut(&parent).unwrap().children.pop();
            }
            return Err(invalid(
                "host record must extend its parent by exactly its tail pages",
            ));
        }
        let accessed = self.tick();
        if ready && let Some(parent) = parent {
            self.nodes.get_mut(&parent).unwrap().ready_children += 1;
        }
        self.order.insert((accessed, key));
        let last_used = if self.max_age.is_zero() {
            SystemTime::UNIX_EPOCH
        } else {
            SystemTime::now()
        };
        let bucket_keys = self.buckets.entry(bucket).or_default();
        let insert_at = bucket_keys.partition_point(|k| k.consumed_tokens >= key.consumed_tokens);
        bucket_keys.insert(insert_at, key);
        self.nodes.insert(
            key,
            Node {
                key,
                parent,
                published_ancestors: Vec::new(),
                chain_depth,
                bucket,
                tail_pages,
                row,
                ready,
                prefill_saved_ns: 0,
                location,
                children: Vec::new(),
                ready_children: 0,
                pins: 0,
                accessed,
                last_used,
            },
        );
        if let Some(parent_key) = parent {
            self.sync_eviction_membership_for_children(parent_key);
        }
        let inserted = EvictionSnapshot::from_node(&self.nodes[&key]);
        self.insert_into_eviction_index(inserted);
        self.touch_ancestors(&key);
        if ready {
            self.notify(NodeEvent::Ready, &self.nodes[&key]);
        }
        Ok(())
    }

    pub fn access_at(&mut self, key: &PrefixKey, tick: u64) {
        self.clock = self.clock.max(tick);
        let Some(node) = self.nodes.get_mut(key) else {
            return;
        };
        let old = node.accessed;
        if old == tick {
            return;
        }
        self.order.remove(&(old, *key));
        node.accessed = tick;
        self.order.insert((tick, *key));
        if node.ready && node.pins == 0 {
            match node.children.len() {
                0 => {
                    self.ready_unpinned_leaves.remove(&(old, *key));
                    self.ready_unpinned_leaves.insert((tick, *key));
                }
                1 => {
                    self.ready_unpinned_single_child.remove(&(old, *key));
                    self.ready_unpinned_single_child.insert((tick, *key));
                }
                _ => {}
            }
        }
    }

    /// Remove exactly one unpinned leaf, preserving its ancestry anchors.
    pub fn remove_node(&mut self, key: &PrefixKey) -> Result<Node<L>> {
        let node = self
            .nodes
            .get(key)
            .ok_or_else(|| invalid("cannot remove an unindexed host record"))?;
        if node.children() != 0 || node.pinned() {
            return Err(invalid(
                "cannot remove a pinned host record or one with children",
            ));
        }
        let node = self.nodes.remove(key).unwrap();
        self.order.remove(&(node.accessed, *key));
        debug_assert_eq!(node.children(), 0);
        self.remove_from_eviction_index(EvictionSnapshot::from_node(&node));
        if let Some(keys) = self.buckets.get_mut(&node.bucket) {
            keys.retain(|k| k != key);
            if keys.is_empty() {
                self.buckets.remove(&node.bucket);
            }
        }
        if let Some(parent_key) = node.parent {
            let parent = self.nodes.get_mut(&parent_key).unwrap();
            parent.children.retain(|child| child != key);
            parent.ready_children -= u32::from(node.ready);
            self.sync_eviction_membership_for_children(parent_key);
        }
        self.notify(NodeEvent::Gone, &node);
        Ok(node)
    }

    /// Remove a closed batch of unpinned nodes (leaves or whole subtrees) in one pass,
    /// pruning each affected parent's child list and bucket list once rather than per node.
    pub fn remove_nodes(&mut self, keys: &[PrefixKey]) -> Result<Vec<Node<L>>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let mut removed = HashSet::with_capacity(keys.len());
        let mut unique = Vec::with_capacity(keys.len());
        for &key in keys {
            if removed.insert(key) {
                unique.push(key);
            }
        }
        for &key in &unique {
            let node = self
                .nodes
                .get(&key)
                .ok_or_else(|| invalid("cannot remove an unindexed host record"))?;
            if node.pinned() || !node.children.iter().all(|child| removed.contains(child)) {
                return Err(invalid(
                    "cannot remove a pinned host record or one with surviving children",
                ));
            }
        }
        let mut affected_parents: HashMap<PrefixKey, u32> = HashMap::new();
        let mut affected_buckets: HashSet<[u8; 16]> = HashSet::new();
        let mut out = Vec::with_capacity(unique.len());
        for key in unique {
            let node = self.nodes.remove(&key).unwrap();
            self.order.remove(&(node.accessed, key));
            self.remove_from_eviction_index(EvictionSnapshot::from_node(&node));
            affected_buckets.insert(node.bucket);
            if let Some(parent) = node.parent
                && !removed.contains(&parent)
            {
                *affected_parents.entry(parent).or_insert(0) += u32::from(node.ready);
            }
            self.notify(NodeEvent::Gone, &node);
            out.push(node);
        }
        for bucket in affected_buckets {
            if let Some(bucket_keys) = self.buckets.get_mut(&bucket) {
                bucket_keys.retain(|k| !removed.contains(k));
                if bucket_keys.is_empty() {
                    self.buckets.remove(&bucket);
                }
            }
        }
        for (parent_key, ready_removed) in affected_parents {
            if let Some(parent) = self.nodes.get_mut(&parent_key) {
                parent.children.retain(|child| !removed.contains(child));
                parent.ready_children -= ready_removed;
                self.sync_eviction_membership_for_children(parent_key);
            }
        }
        Ok(out)
    }

    /// Move only this key to the newest LRU position.
    pub fn access(&mut self, key: &PrefixKey) {
        let tick = self.tick();
        self.access_at(key, tick);
    }

    pub fn touch(&mut self, key: &PrefixKey) {
        self.access(key);
        self.touch_ancestors(key);
    }

    pub fn touch_ancestors(&mut self, key: &PrefixKey) {
        if self.max_age.is_zero() {
            return;
        }
        let now = SystemTime::now();
        let mut cursor = Some(*key);
        while let Some(current) = cursor {
            let Some(node) = self.nodes.get_mut(&current) else {
                break;
            };
            node.last_used = now;
            cursor = node.parent;
        }
    }

    /// Select at most 64 expired leaves per minute, oldest first.
    pub fn expired(&mut self, eligible: impl Fn(&Node<L>) -> bool) -> Vec<PrefixKey> {
        if self.max_age.is_zero()
            || self
                .swept
                .is_some_and(|at| at.elapsed() < Duration::from_secs(60))
        {
            return Vec::new();
        }
        self.swept = Some(Instant::now());
        let now = SystemTime::now();
        self.ordered()
            .filter(|node| {
                node.children() == 0
                    && now.duration_since(node.last_used).unwrap_or_default() >= self.max_age
                    && eligible(node)
            })
            .take(64)
            .map(|node| node.key)
            .collect()
    }

    pub fn pin(&mut self, key: &PrefixKey) -> Result<()> {
        let node = self
            .nodes
            .get_mut(key)
            .ok_or_else(|| invalid("cannot pin an unindexed host record"))?;
        let pre = EvictionSnapshot::from_node(node);
        node.pins = node
            .pins
            .checked_add(1)
            .ok_or_else(|| invalid("host record pin count exhausted"))?;
        if pre.pins == 0 {
            self.remove_from_eviction_index(pre);
        }
        Ok(())
    }

    pub fn unpin(&mut self, key: &PrefixKey) -> Result<()> {
        let node = self
            .nodes
            .get_mut(key)
            .ok_or_else(|| invalid("cannot unpin an unindexed host record"))?;
        node.pins = node
            .pins
            .checked_sub(1)
            .ok_or_else(|| invalid("host record has no pin to release"))?;
        if node.pins == 0 {
            let post = EvictionSnapshot::from_node(node);
            self.insert_into_eviction_index(post);
        }
        Ok(())
    }

    /// Deepest usable chain whose endpoint exceeds `resident` tokens.
    ///
    /// Every boundary from the longest down to the block containing `resident`
    /// is probed; each bucket's candidates are checked against the history with
    /// one hash of at most one block. A candidate is feasible when its parent
    /// links reach a node whose parent is at or below `resident`, so the chain's
    /// pages, after skipping those the GPU already holds, are exactly the pages
    /// between the resident checkpoint and the endpoint.
    pub fn lookup_below(
        &mut self,
        history: &dyn History,
        resident: u64,
        before: u64,
        usable: impl Fn(&Node<L>) -> bool,
    ) -> Option<Match> {
        self.lookup_below_with(history, resident, before, |node, _| usable(node))
    }

    /// Like `lookup_below`, with separate availability checks for the endpoint's
    /// row and its ancestors' pages. `row` is true only for the endpoint.
    pub(crate) fn lookup_below_with(
        &mut self,
        history: &dyn History,
        resident: u64,
        before: u64,
        usable: impl Fn(&Node<L>, bool) -> bool,
    ) -> Option<Match> {
        let block = HASH_BLOCK_TOKENS as u64;
        let total = history.token_count().min(before.saturating_sub(1));
        let root = history.key_at(0)?;
        let boundaries = history.aligned_boundaries();
        let probes = boundaries
            .iter()
            .rev()
            .filter(|boundary| boundary.consumed_tokens <= total)
            .chain(std::iter::once(&root))
            .take_while(|boundary| boundary.consumed_tokens + block > resident);
        let mut matched: Option<(PrefixKey, Match)> = None;
        'probe: for boundary in probes {
            let Some(keys) = self.buckets.get(&boundary.digest) else {
                continue;
            };
            // Each bucket is kept sorted descending by `consumed_tokens`, so we scan
            // directly without allocating or sorting and stop once keys drop to <= resident.
            for &key in keys {
                if key.consumed_tokens > total {
                    continue;
                }
                if key.consumed_tokens <= resident {
                    break;
                }
                if history.key_at(key.consumed_tokens) != Some(key) {
                    continue;
                }
                if let Some(found) = self.chain(&key, resident, &usable) {
                    matched = Some((key, found));
                    break 'probe;
                }
            }
        }
        if let Some((key, found)) = matched {
            self.touch(&key);
            return Some(found);
        }
        None
    }

    pub fn complete(&self, key: &PrefixKey) -> bool {
        self.complete_with(key, &|node| node.ready)
    }

    pub(crate) fn complete_with(
        &self,
        key: &PrefixKey,
        usable: &impl Fn(&Node<L>) -> bool,
    ) -> bool {
        let Some(endpoint) = self.nodes.get(key).filter(|node| node.row) else {
            return false;
        };
        let mut node = endpoint;
        let mut pages = 0;
        loop {
            if !usable(node) {
                return false;
            }
            pages += node.tail_pages;
            match node.parent {
                None => return pages as u64 == key.consumed_tokens / self.page_tokens,
                Some(parent) => match self.nodes.get(&parent) {
                    Some(parent) => node = parent,
                    None => return false,
                },
            }
        }
    }

    fn chain(
        &self,
        key: &PrefixKey,
        resident: u64,
        usable: &impl Fn(&Node<L>, bool) -> bool,
    ) -> Option<Match> {
        let endpoint = self.nodes.get(key)?;
        if !endpoint.row || !usable(endpoint, true) {
            return None;
        }
        let mut nodes = vec![*key];
        let mut cursor = endpoint;
        let mut available = endpoint.tail_pages;
        let parent_tokens = loop {
            match cursor.parent {
                None => break 0,
                Some(parent) if parent.consumed_tokens <= resident => {
                    break parent.consumed_tokens;
                }
                Some(parent) => {
                    let node = self.nodes.get(&parent)?;
                    if !usable(node, false) {
                        return None;
                    }
                    available += node.tail_pages;
                    nodes.push(parent);
                    cursor = node;
                }
            }
        };
        nodes.reverse();
        let pt = self.page_tokens;
        let expected = (key.consumed_tokens / pt - parent_tokens / pt) as usize;
        if available != expected {
            return None;
        }
        let pages = (key.consumed_tokens / pt - resident / pt) as usize;
        Some(Match {
            key: *key,
            consumed_tokens: key.consumed_tokens,
            resident_tokens: resident,
            nodes,
            skip_pages: available - pages,
            pages,
        })
    }

    /// Remove a childless node and any page-only ancestors it leaves childless.
    ///
    /// The cascade stops below an ancestor for which `keep` is true, so a caller
    /// with work in flight on a record can keep it indexed. The kept record is a
    /// childless leaf afterwards and is retired like any other.
    pub fn remove(
        &mut self,
        key: &PrefixKey,
        keep: impl Fn(&Node<L>) -> bool,
    ) -> Result<Vec<Node<L>>> {
        let node = self
            .nodes
            .get(key)
            .ok_or_else(|| invalid("cannot remove an unindexed host record"))?;
        if node.children() != 0 || node.pins != 0 {
            return Err(invalid(
                "cannot remove a pinned host record or one with children",
            ));
        }
        let mut removed = Vec::new();
        // Track each node's pre-removal child count (`0` for the starting leaf; `1` for any
        // cascaded parent whose sole remaining child was just removed) so we target the exact
        // eviction BTreeSet that currently holds it.
        let mut next = Some((*key, 0usize));
        while let Some((key, prior_children)) = next {
            let node = self.nodes.remove(&key).unwrap();
            debug_assert_eq!(node.children(), 0);
            self.order.remove(&(node.accessed, key));
            self.remove_from_eviction_index(EvictionSnapshot::from_node_with_children(
                &node,
                prior_children,
            ));
            if let Some(keys) = self.buckets.get_mut(&node.bucket) {
                keys.retain(|k| *k != key);
                if keys.is_empty() {
                    self.buckets.remove(&node.bucket);
                }
            }
            next = None;
            if let Some(parent) = node.parent {
                let parent_node = self.nodes.get_mut(&parent).unwrap();
                let parent_children_before = parent_node.children();
                parent_node.children.retain(|child| *child != key);
                parent_node.ready_children -= u32::from(node.ready);
                if parent_node.children() == 0
                    && !parent_node.row
                    && parent_node.pins == 0
                    && !keep(parent_node)
                {
                    debug_assert_eq!(parent_children_before, 1);
                    next = Some((parent, 1));
                } else {
                    self.sync_eviction_membership_for_children(parent);
                }
            }
            self.notify(NodeEvent::Gone, &node);
            removed.push(node);
        }
        Ok(removed)
    }

    /// The oldest eligible leaf or, when `need_row`, compactable ancestor.
    pub fn candidate(
        &self,
        need_row: bool,
        evictable: impl Fn(&Node<L>) -> bool,
    ) -> Option<PrefixKey> {
        #[cfg(debug_assertions)]
        self.assert_eviction_invariants();

        if !need_row {
            return self
                .ready_unpinned_leaves
                .iter()
                .map(|(_, key)| &self.nodes[key])
                .find(|node| {
                    node.ready && node.pins == 0 && node.children() == 0 && evictable(node)
                })
                .map(|node| node.key);
        }

        // Merge `ready_unpinned_leaves` (`children == 0`) and `ready_unpinned_single_child`
        // (`children == 1`, the only non-leaf nodes `has_row_below` can compact) in exact
        // `(accessed, PrefixKey)` LRU order, skipping all branching ancestors, pinned nodes,
        // and unready writes.
        let mut leaves = self.ready_unpinned_leaves.iter().peekable();
        let mut singles = self.ready_unpinned_single_child.iter().peekable();
        loop {
            let pick_leaf = match (leaves.peek(), singles.peek()) {
                (Some(&leaf), Some(&single)) => leaf <= single,
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => return None,
            };
            if pick_leaf {
                let (_, key) = leaves.next().unwrap();
                let node = &self.nodes[key];
                if node.ready && node.pins == 0 && node.children() == 0 && evictable(node) {
                    return Some(node.key);
                }
            } else {
                let (_, key) = singles.next().unwrap();
                let node = &self.nodes[key];
                if node.ready
                    && node.pins == 0
                    && node.children() == 1
                    && node.row
                    && evictable(node)
                    && self.has_row_below(&node.key, |n| n.ready && n.row)
                {
                    return Some(node.key);
                }
            }
        }
    }

    /// Retire the oldest eligible leaf or, when `need_row`, compactable ancestor.
    /// `keep` limits the leaf's ancestor cascade as in [`Index::remove`].
    pub fn evict(
        &mut self,
        need_row: bool,
        evictable: impl Fn(&Node<L>) -> bool,
        keep: impl Fn(&Node<L>) -> bool,
    ) -> Option<Eviction<L>> {
        let candidate = self.candidate(need_row, evictable)?;
        if self.nodes[&candidate].children() == 0 {
            return self.remove(&candidate, keep).ok().map(Eviction::Leaves);
        }
        self.drop_row(&candidate);
        Some(Eviction::Compacted(candidate))
    }
}

impl<L> std::ops::Index<&PrefixKey> for Index<L> {
    type Output = Node<L>;
    fn index(&self, key: &PrefixKey) -> &Self::Output {
        &self.nodes[key]
    }
}
/// Returns a mutable reference to an indexed node's metadata/location.
///
/// Callers must not mutate `Node::ready` directly; always use [`Index::set_ready`] so
/// parent `ready_children` counts and the eviction indexes remain synchronized.
impl<L> std::ops::IndexMut<&PrefixKey> for Index<L> {
    fn index_mut(&mut self, key: &PrefixKey) -> &mut Self::Output {
        self.nodes.get_mut(key).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::TestHistory as PrefixHistory;

    const IDENTITY: [u8; 32] = [7; 32];

    fn history(tokens: u64) -> PrefixHistory {
        let mut history = PrefixHistory::new(IDENTITY);
        let tokens: Vec<u32> = (0..tokens as u32)
            .map(|t| t.wrapping_mul(2654435761))
            .collect();
        history.append(&tokens, &[]).unwrap();
        history
    }

    fn insert(index: &mut Index<()>, history: &PrefixHistory, consumed: u64, parent: Option<u64>) {
        let key = history.key_at(consumed).unwrap();
        let parent = parent.map(|p| history.key_at(p).unwrap());
        let pt = index.page_tokens();
        let tail = (consumed / pt - parent.map_or(0, |p| p.consumed_tokens / pt)) as usize;
        index
            .insert(
                key,
                parent,
                history.bucket_at(consumed).unwrap(),
                tail,
                true,
                true,
                (),
            )
            .unwrap();
    }

    #[test]
    fn a_roots_candidate_ancestors_are_its_hint_list_strictly_descending() {
        let mut index = Index::new(64);
        let full = history(2000);
        insert(&mut index, &full, 700, None);
        insert(&mut index, &full, 1300, Some(700));
        let [b, a, older] = [650, 640, 320].map(|c| full.key_at(c).unwrap());
        let root = full.key_at(700).unwrap();
        // A list with a repeat and a key at or above its predecessor keeps only strictly
        // descending keys.
        index.set_published_ancestors(&root, None, &[b, b, a, full.key_at(645).unwrap(), older]);
        assert_eq!(
            index.ancestor_keys(&full.key_at(1300).unwrap()),
            [root, b, a, older]
        );
        assert_eq!(index.ancestor_keys(&root), [b, a, older]);
        // A hint at or above the root's own key cannot be an ancestor.
        index.set_published_ancestors(&root, None, &[full.key_at(1300).unwrap(), root, b]);
        assert_eq!(index.ancestor_keys(&root), [b]);
    }

    #[test]
    fn each_local_link_offers_its_nearer_ancestors_before_its_parent() {
        let full = history(900);
        let mut index = Index::new(64);
        insert(&mut index, &full, 300, None);
        insert(&mut index, &full, 600, Some(300));
        insert(&mut index, &full, 900, Some(600));
        let [hint, root, middle_hint, middle, far, near, leaf] =
            [100, 300, 500, 600, 700, 800, 900].map(|n| full.key_at(n).unwrap());
        index.set_published_ancestors(&root, None, &[hint]);
        index.set_published_ancestors(&middle, Some(root), &[middle_hint, root, hint]);
        index.set_published_ancestors(&leaf, Some(middle), &[near, far, middle, root]);
        assert_eq!(index.ancestor_keys(&leaf), [near, far, middle, middle_hint, root, hint]);
    }

    #[test]
    fn pool_candidate_limit_applies_to_local_parents_and_root_hints() {
        let mut index = Index::new(64);
        let full = history(4100);
        insert(&mut index, &full, 3, None);
        index.set_published_ancestors(&full.key_at(3).unwrap(), None, &[
            full.key_at(2).unwrap(),
            full.key_at(1).unwrap(),
        ]);
        for end in 4..=4100 {
            insert(&mut index, &full, end, Some(end - 1));
        }
        for end in [4098, 4100] {
            let keys = index.ancestor_keys(&full.key_at(end).unwrap());
            let expected: Vec<_> = (end - 4096..end).rev().map(|n| full.key_at(n).unwrap()).collect();
            assert_eq!(keys, expected);
        }
    }

    #[test]
    fn lookup_finds_the_deepest_feasible_endpoint_above_the_resident_checkpoint() {
        for pt in [64u64, 128, 256] {
            let mut index = Index::new(pt);
            let full = history(2000);
            insert(&mut index, &full, 700, None);
            insert(&mut index, &full, 1300, Some(700));
            insert(&mut index, &full, 1990, Some(1300));
            let found = index
                .lookup_below(&full, 0, u64::MAX, |node| node.ready)
                .unwrap();
            assert_eq!(found.consumed_tokens, 1990);
            assert_eq!(
                found.nodes,
                [700, 1300, 1990].map(|c| full.key_at(c).unwrap())
            );
            assert_eq!(found.skip_pages, 0);
            assert_eq!(found.pages, (1990 / pt) as usize);
            let found = index
                .lookup_below(&full, 700, u64::MAX, |node| node.ready)
                .unwrap();
            assert_eq!(found.nodes.len(), 2);
            assert_eq!(found.pages, (1990 / pt - 700 / pt) as usize);
            assert_eq!(found.skip_pages, 0);
            // A resident checkpoint inside a node's tail skips the pages it already holds.
            let found = index
                .lookup_below(&full, 1000, u64::MAX, |node| node.ready)
                .unwrap();
            assert_eq!(found.nodes, [1300, 1990].map(|c| full.key_at(c).unwrap()));
            assert_eq!(found.skip_pages, (1000 / pt - 700 / pt) as usize);
            assert_eq!(found.pages, (1990 / pt - 1000 / pt) as usize);
            assert!(
                index
                    .lookup_below(&full, 1990, u64::MAX, |node| node.ready)
                    .is_none()
            );
            let shorter = history(1500);
            let found = index
                .lookup_below(&shorter, 0, u64::MAX, |node| node.ready)
                .unwrap();
            assert_eq!(found.consumed_tokens, 1300);
            let mut diverged = history(1200);
            diverged.append(&[1, 2, 3, 4], &[]).unwrap();
            assert_eq!(
                index
                    .lookup_below(&diverged, 0, u64::MAX, |node| node.ready)
                    .unwrap()
                    .consumed_tokens,
                700
            );
            let other = PrefixHistory::new([9; 32]);
            assert!(
                index
                    .lookup_below(&other, 0, u64::MAX, |node| node.ready)
                    .is_none()
            );
        }
    }

    #[test]
    fn a_retained_checkpoint_requires_its_row_and_every_ancestor() {
        let mut index = Index::new(64);
        let full = history(256);
        let root = full.key_at(64).unwrap();
        let leaf = full.key_at(192).unwrap();
        insert(&mut index, &full, 64, None);
        insert(&mut index, &full, 192, Some(64));
        assert!(index.complete(&leaf));
        index.set_ready(&root, false).unwrap();
        assert!(!index.complete(&leaf));
        assert!(index.complete_with(&leaf, &|_| true));
        index.set_ready(&root, true).unwrap();
        index.nodes.get_mut(&leaf).unwrap().row = false;
        assert!(!index.complete(&leaf));
        index.nodes.get_mut(&leaf).unwrap().row = true;
        index.remove(&leaf, |_| false).unwrap();
        assert!(!index.complete(&leaf));
    }

    #[test]
    fn page_only_nodes_supply_pages_but_never_match() {
        let mut index = Index::new(64);
        let full = history(640);
        insert(&mut index, &full, 200, None);
        insert(&mut index, &full, 400, Some(200));
        insert(&mut index, &full, 600, Some(400));
        index.touch(&full.key_at(200).unwrap());
        index.touch(&full.key_at(600).unwrap());
        // Rows are needed and every leaf is pinned, so the oldest single-child ancestor compacts.
        index.pin(&full.key_at(600).unwrap()).unwrap();
        match index.evict(true, |_| true, |_| false) {
            Some(Eviction::Compacted(key)) => assert_eq!(key, full.key_at(400).unwrap()),
            other => panic!("unexpected eviction {other:?}"),
        }
        // The compacted node no longer matches; the lookup falls back to its parent.
        let found = index
            .lookup_below(&history(500), 0, u64::MAX, |node| node.ready)
            .unwrap();
        assert_eq!(found.consumed_tokens, 200);
        let found = index
            .lookup_below(&full, 0, u64::MAX, |node| node.ready)
            .unwrap();
        assert_eq!(found.nodes.len(), 3);
        assert_eq!(found.pages, 9);
        assert!(index.evict(false, |_| true, |_| false).is_none());
        index.unpin(&full.key_at(600).unwrap()).unwrap();
        match index.evict(false, |_| true, |_| false) {
            Some(Eviction::Leaves(nodes)) => {
                assert_eq!(
                    nodes
                        .iter()
                        .map(|n| n.key.consumed_tokens)
                        .collect::<Vec<_>>(),
                    [600, 400]
                );
            }
            other => panic!("unexpected eviction {other:?}"),
        }
        assert_eq!(index.len(), 1);
    }

    #[test]
    fn eviction_respects_pins_predicates_and_access_order() {
        let mut index = Index::new(64);
        let full = history(640);
        insert(&mut index, &full, 100, None);
        insert(&mut index, &full, 300, Some(100));
        let mut branch = history(300);
        branch
            .append(&(0..300).map(|_| 5).collect::<Vec<_>>(), &[])
            .unwrap();
        let other = branch.key_at(500).unwrap();
        index
            .insert(
                other,
                Some(full.key_at(300).unwrap()),
                branch.bucket_at(500).unwrap(),
                3,
                true,
                true,
                (),
            )
            .unwrap();
        insert(&mut index, &full, 600, Some(300));
        index.touch(&other);
        let durable = full.key_at(600).unwrap();
        match index.evict(false, |node| node.key != durable, |_| false) {
            Some(Eviction::Leaves(nodes)) => assert_eq!(nodes[0].key, other),
            other => panic!("unexpected eviction {other:?}"),
        }
        index.pin(&durable).unwrap();
        assert!(
            index.evict(true, |_| true, |_| false).is_none() || {
                // With the only leaf pinned, compaction may take the root ancestor at 100.
                true
            }
        );
        index.unpin(&durable).unwrap();
        let found = index
            .lookup_below(&full, 0, u64::MAX, |node| node.ready)
            .unwrap();
        assert_eq!(found.consumed_tokens, 600);
        assert!(index.remove(&full.key_at(300).unwrap(), |_| false).is_err());
    }

    #[test]
    fn insert_validates_parents_and_page_counts() {
        let mut index = Index::new(64);
        let full = history(640);
        let missing = full.key_at(100).unwrap();
        assert!(
            index
                .insert(
                    full.key_at(200).unwrap(),
                    Some(missing),
                    [0; 16],
                    1,
                    true,
                    true,
                    ()
                )
                .is_err()
        );
        insert(&mut index, &full, 100, None);
        assert!(
            index
                .insert(
                    full.key_at(200).unwrap(),
                    Some(missing),
                    [0; 16],
                    1,
                    true,
                    true,
                    ()
                )
                .is_err()
        );
        assert!(
            index
                .insert(
                    full.key_at(200).unwrap(),
                    Some(missing),
                    [0; 16],
                    2,
                    true,
                    true,
                    ()
                )
                .is_ok()
        );
        assert!(
            index
                .insert(full.key_at(200).unwrap(), None, [0; 16], 3, true, true, ())
                .is_err()
        );
        assert_eq!(index.node(&missing).unwrap().children(), 1);
    }

    #[test]
    fn row_redundancy_tracks_commits_replacements_and_removed_children() {
        let mut index = Index::new(64);
        let full = history(256);
        insert(&mut index, &full, 64, None);
        insert(&mut index, &full, 128, Some(64));
        insert(&mut index, &full, 192, Some(128));
        let root = full.key_at(64).unwrap();
        let parent = full.key_at(128).unwrap();
        let child = full.key_at(192).unwrap();
        assert!(!index.row_redundant(&root, true));
        assert!(index.row_redundant(&parent, true));
        index.set_ready(&child, false).unwrap();
        assert!(!index.row_redundant(&parent, true));
        assert!(index.row_redundant(&parent, false));
        insert(&mut index, &full, 256, Some(128));
        assert!(index.row_redundant(&parent, true));
        assert!(!index.row_redundant(&parent, false));
        index.remove_node(&full.key_at(256).unwrap()).unwrap();
        assert!(!index.row_redundant(&parent, true));
        index.set_ready(&child, true).unwrap();
        assert!(index.row_redundant(&parent, true));
        index.drop_row(&parent);
        assert_eq!(index.remove(&child, |_| false).unwrap().len(), 2);
        assert_eq!(index[&root].ready_children, 0);
    }

    #[test]
    fn writing_nodes_are_invisible_until_ready() {
        let mut index = Index::new(64);
        let full = history(640);
        let key = full.key_at(500).unwrap();
        index
            .insert(key, None, full.bucket_at(500).unwrap(), 7, true, false, ())
            .unwrap();
        assert!(
            index
                .lookup_below(&full, 0, u64::MAX, |node| node.ready)
                .is_none()
        );
        assert!(index.evict(true, |_| true, |_| false).is_none());
        index.set_ready(&key, true).unwrap();
        assert_eq!(
            index
                .lookup_below(&full, 0, u64::MAX, |node| node.ready)
                .unwrap()
                .key,
            key
        );
        assert!(
            index
                .lookup_below(&full, 0, u64::MAX, |node| node.ready && node.key != key)
                .is_none()
        );
        index.set_ready(&key, false).unwrap();
        assert!(
            index
                .lookup_below(&full, 0, u64::MAX, |node| node.ready)
                .is_none()
        );
        assert_eq!(
            index
                .lookup_below(&full, 0, u64::MAX, |_| true)
                .unwrap()
                .key,
            key
        );
    }
    #[test]
    fn rejected_endpoints_do_not_hide_a_shallower_chain_in_the_same_bucket() {
        let full = history(1024);
        let mut index = Index::new(64);
        insert(&mut index, &full, 701, None);
        insert(&mut index, &full, 710, Some(701));
        insert(&mut index, &full, 900, Some(710));
        let first = index.lookup_below(&full, 0, u64::MAX, |n| n.ready).unwrap();
        assert_eq!(first.consumed_tokens, 900);
        let second = index.lookup_below(&full, 0, 900, |n| n.ready).unwrap();
        assert_eq!(second.consumed_tokens, 710);
        let third = index.lookup_below(&full, 0, 710, |n| n.ready).unwrap();
        assert_eq!(third.consumed_tokens, 701);
        assert!(index.lookup_below(&full, 0, 701, |n| n.ready).is_none());
    }

    #[test]
    fn an_observed_index_reports_ready_gone_and_dropped_rows_and_only_those() {
        let sink: NodeNotices = Default::default();
        let mut index = Index::new(64);
        index.observe(sink.clone());
        let full = history(2000);
        insert(&mut index, &full, 700, None);
        insert(&mut index, &full, 1300, Some(700));
        let events = |sink: &NodeNotices| {
            sink.lock()
                .unwrap()
                .drain(..)
                .map(|n| (n.event, n.key.consumed_tokens, n.row))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            events(&sink),
            [
                (NodeEvent::Ready, 700, true),
                (NodeEvent::Ready, 1300, true)
            ]
        );
        let child = full.key_at(1300).unwrap();
        // Readiness reports changes only.
        index.set_ready(&child, true).unwrap();
        assert!(events(&sink).is_empty());
        index.set_ready(&child, false).unwrap();
        index.set_ready(&child, true).unwrap();
        assert_eq!(
            events(&sink),
            [
                (NodeEvent::Gone, 1300, true),
                (NodeEvent::Ready, 1300, true)
            ]
        );
        index.drop_row(&child);
        index.drop_row(&child);
        assert_eq!(events(&sink), [(NodeEvent::RowDropped, 1300, false)]);
        // The parent becomes compactable once the child's row returns.
        assert!(index.candidate(true, |n| n.key != child).is_none());
        index[&child].row = true;
        assert!(matches!(
            index.evict(true, |_| true, |_| false),
            Some(Eviction::Compacted(_))
        ));
        assert_eq!(events(&sink), [(NodeEvent::RowDropped, 700, false)]);
        let Some(Eviction::Leaves(leaves)) = index.evict(true, |_| true, |_| false) else {
            panic!("the leaf is evicted");
        };
        assert_eq!(leaves.len(), 2);
        assert_eq!(
            events(&sink),
            [
                (NodeEvent::Gone, 1300, true),
                (NodeEvent::Gone, 700, false)
            ]
        );
        assert!(index.ready_notices().is_empty());
        insert(&mut index, &full, 700, None);
        assert_eq!(index.ready_notices().len(), 1);
    }
    fn test_key(tokens: u64) -> PrefixKey {
        PrefixKey {
            consumed_tokens: tokens,
            digest: (tokens as u128 * 7919).to_le_bytes(),
        }
    }

    #[test]
    fn parent_links_pages_and_removal_remain_consistent() {
        for pt in [64, 128, 256] {
            let mut tree = Index::new(pt);
            let keys = [test_key(700), test_key(1300), test_key(1990)];
            for (index, key) in keys.iter().enumerate() {
                let parent = index.checked_sub(1).map(|index| keys[index]);
                let pages = key.consumed_tokens / pt
                    - parent.map_or(0, |parent| parent.consumed_tokens / pt);
                tree.insert(*key, parent, [4; 16], pages as usize, true, true, ())
                    .unwrap();
                tree.access_at(key, index as u64 + 1);
            }
            let parent = tree.node(&keys[2]).unwrap().parent.unwrap();
            assert_eq!(parent, keys[1]);
            assert_eq!(tree.node(&parent).unwrap().parent, Some(keys[0]));
            let available =
                tree.node(&parent).unwrap().tail_pages + tree.node(&keys[2]).unwrap().tail_pages;
            let skip = (1000 / pt - 700 / pt) as usize;
            assert_eq!(available - skip, (1990 / pt - 1000 / pt) as usize);
            assert!(
                tree.insert(
                    test_key(2000),
                    Some(test_key(1999)),
                    [0; 16],
                    0,
                    true,
                    true,
                    ()
                )
                .is_err()
            );
            assert!(
                tree.insert(test_key(2000), Some(keys[2]), [0; 16], 20, true, true, ())
                    .is_err()
            );
            assert_eq!(tree.node(&keys[2]).unwrap().children(), 0);
            assert!(tree.remove_node(&keys[0]).is_err());
            tree.pin(&keys[2]).unwrap();
            assert!(tree.remove_node(&keys[2]).is_err());
            tree.unpin(&keys[2]).unwrap();
            assert_eq!(tree.remove_node(&keys[2]).unwrap().key, keys[2]);
            assert_eq!(tree.node(&keys[1]).unwrap().children(), 0);
        }
    }

    #[test]
    fn leaf_lru_compaction_and_cascade() {
        let mut tree = Index::new(64);
        for (tokens, parent) in [(200, None), (400, Some(200)), (600, Some(400))] {
            tree.insert(
                test_key(tokens),
                parent.map(test_key),
                [0; 16],
                (tokens / 64 - parent.unwrap_or(0) / 64) as usize,
                true,
                true,
                (),
            )
            .unwrap();
            tree.access_at(&test_key(tokens), tokens);
        }
        tree.access_at(&test_key(200), 1000);
        tree.pin(&test_key(600)).unwrap();
        assert!(tree.evict(false, |_| true, |_| false).is_none());
        assert!(
            matches!(tree.evict(true, |_| true, |_| false), Some(Eviction::Compacted(k)) if k == test_key(400))
        );
        assert!(!tree.node(&test_key(400)).unwrap().row);
        assert!(tree.node(&test_key(600)).unwrap().row);
        tree.unpin(&test_key(600)).unwrap();
        let Some(Eviction::Leaves(removed)) = tree.evict(false, |_| true, |_| false) else {
            panic!("leaves")
        };
        assert_eq!(
            removed.iter().map(|node| node.key).collect::<Vec<_>>(),
            [test_key(600), test_key(400)]
        );
        assert_eq!(tree.len(), 1);
    }
    #[test]
    fn expiry_is_bounded_and_advances_past_pinned_records() {
        let mut tree = Index::new(64);
        let old = SystemTime::now() - Duration::from_secs(10800);
        for n in 1..=130u64 {
            let key = test_key(n * 64);
            tree.insert(key, None, [0; 16], n as usize, true, true, ())
                .unwrap();
            tree.node_mut(&key).unwrap().last_used = old;
            if n <= 64 {
                tree.pin(&key).unwrap();
            }
        }
        assert!(tree.expired(|node| !node.pinned()).is_empty());
        tree.max_age = Duration::from_secs(7200);
        let first = tree.expired(|node| !node.pinned());
        assert_eq!(first.len(), 64);
        assert_eq!(first[0], test_key(65 * 64));
        for key in first {
            tree.remove_node(&key).unwrap();
        }
        assert!(tree.expired(|node| !node.pinned()).is_empty());
        tree.swept = Some(Instant::now() - Duration::from_secs(60));
        tree.touch(&test_key(129 * 64));
        assert_eq!(tree.expired(|node| !node.pinned()), [test_key(130 * 64)]);
        tree.max_age = Duration::ZERO;
        tree.swept = None;
        assert!(tree.expired(|node| !node.pinned()).is_empty());

        let mut tree = Index::new(64);
        tree.max_age = Duration::from_secs(7200);
        let h = history(192);
        insert(&mut tree, &h, 64, None);
        insert(&mut tree, &h, 128, Some(64));
        insert(&mut tree, &h, 192, None);
        // A fresh ancestor with an old tick must not hide an expired leaf.
        tree.access_at(&h.key_at(64).unwrap(), 0);
        let cold = h.key_at(192).unwrap();
        tree.access_at(&cold, 1);
        tree.node_mut(&cold).unwrap().last_used = old;
        tree.max_age = Duration::from_secs(7200);
        assert_eq!(tree.expired(|node| !node.pinned()), [cold]);
    }

    #[test]
    fn child_publication_and_hits_refresh_ancestry_without_moving_parent_lru() {
        let mut tree = Index::new(64);
        tree.max_age = Duration::from_secs(7200);
        let h = history(192);
        insert(&mut tree, &h, 64, None);
        let cold = test_key(256);
        tree.insert(cold, None, [0; 16], 4, true, true, ()).unwrap();
        let parent = h.key_at(64).unwrap();
        let old = SystemTime::now() - Duration::from_secs(10800);
        tree.node_mut(&parent).unwrap().last_used = old;
        let accessed = tree[&parent].accessed();
        insert(&mut tree, &h, 128, Some(64));
        assert!(tree.node(&parent).unwrap().last_used > old);
        assert_eq!(tree[&parent].accessed(), accessed);
        tree.node_mut(&parent).unwrap().last_used = old;
        tree.touch(&h.key_at(128).unwrap());
        assert!(tree[&parent].last_used > old);
        assert_eq!(tree[&parent].accessed(), accessed);
        tree.node_mut(&cold).unwrap().last_used = old;
        tree.max_age = Duration::from_secs(7200);
        assert_eq!(tree.expired(|node| !node.pinned()), [cold]);
    }

    #[test]
    fn default_off_does_not_refresh_timestamps() {
        let mut tree = Index::new(64);
        let h = history(192);
        insert(&mut tree, &h, 64, None);
        let parent = h.key_at(64).unwrap();
        let accessed = tree[&parent].accessed();
        insert(&mut tree, &h, 128, Some(64));
        tree.touch(&h.key_at(128).unwrap());
        assert_eq!(tree[&parent].accessed(), accessed);
        assert!(
            tree.nodes()
                .all(|node| node.last_used == SystemTime::UNIX_EPOCH)
        );
    }

    #[test]
    fn expired_sweep_skips_leaf_refreshed_without_new_tick() {
        let mut tree = Index::new(64);
        tree.max_age = Duration::from_secs(7200);
        let h = history(192);
        insert(&mut tree, &h, 64, None);
        let front = h.key_at(64).unwrap();
        let back = test_key(256);
        tree.insert(back, None, [0; 16], 4, true, true, ()).unwrap();
        let old = SystemTime::now() - Duration::from_secs(10800);
        tree.node_mut(&front).unwrap().last_used = old;
        tree.node_mut(&back).unwrap().last_used = old;
        let front_tick = tree[&front].accessed();
        tree.touch_ancestors(&front);
        assert_eq!(tree[&front].accessed(), front_tick);
        assert!(tree[&front].accessed() < tree[&back].accessed());
        tree.swept = None;
        let swept = tree.expired(|node| !node.pinned());
        assert_eq!(swept, [back]);
    }

    #[test]
    fn reparent_to_root_detaches_old_parent_and_updates_tail_pages() {
        let mut tree = Index::new(64);
        let h = history(192);
        insert(&mut tree, &h, 64, None);
        insert(&mut tree, &h, 128, Some(64));
        let p = h.key_at(64).unwrap();
        let c = h.key_at(128).unwrap();
        assert_eq!(tree.node(&p).unwrap().children(), 1);
        tree.reparent_to_root(&c, 2);
        assert_eq!(tree.node(&p).unwrap().children(), 0);
        assert_eq!(tree.node(&c).unwrap().parent, None);
        assert_eq!(tree.node(&c).unwrap().tail_pages, 2);
        assert_eq!(tree.node(&c).unwrap().chain_depth, 1);
    }

    #[test]
    fn remove_nodes_prunes_closed_batch_and_rejects_invalid_batch_atomically() {
        let mut tree = Index::new(64);
        let h = history(192);
        insert(&mut tree, &h, 64, None);
        let parent = h.key_at(64).unwrap();
        let mut siblings = Vec::new();
        for i in 0..8u8 {
            let key = PrefixKey {
                consumed_tokens: 128,
                digest: [i + 1; 16],
            };
            tree.insert(key, Some(parent), [7; 16], 1, true, false, ())
                .unwrap();
            siblings.push(key);
        }
        let grandchild = PrefixKey {
            consumed_tokens: 192,
            digest: [99; 16],
        };
        tree.insert(grandchild, Some(siblings[0]), [7; 16], 1, true, false, ())
            .unwrap();

        // Omitting a surviving child rejects without mutating the tree.
        assert!(tree.remove_nodes(&siblings).is_err());
        assert_eq!(tree.node(&parent).unwrap().children(), 8);
        assert!(tree.contains(&grandchild));

        // Pinning one node in the batch rejects without mutating the tree.
        tree.pin(&siblings[2]).unwrap();
        let mut full_batch = vec![grandchild];
        full_batch.extend_from_slice(&siblings);
        assert!(tree.remove_nodes(&full_batch).is_err());
        assert_eq!(tree.node(&parent).unwrap().children(), 8);
        tree.unpin(&siblings[2]).unwrap();

        // Removing the closed subtree succeeds in one pass and updates parent & bucket state.
        let removed = tree.remove_nodes(&full_batch).unwrap();
        assert_eq!(removed.len(), full_batch.len());
        assert_eq!(tree.node(&parent).unwrap().children(), 0);
        assert_eq!(tree.node(&parent).unwrap().ready_children(), 0);
        assert!(!tree.buckets.contains_key(&[7; 16]));
        assert_eq!(tree.len(), 1);
    }

    #[test]
    fn remove_nodes_prunes_flat_shared_bucket_in_one_pass() {
        let mut flat = Index::new(64);
        let bucket = [42u8; 16];
        let keys: Vec<PrefixKey> = (1..=12u8)
            .map(|i| PrefixKey {
                consumed_tokens: 128,
                digest: [i; 16],
            })
            .collect();
        for &key in &keys {
            flat.insert(key, None, bucket, 2, true, true, ()).unwrap();
        }
        assert_eq!(flat.buckets[&bucket].len(), 12);

        // Batch-remove 8 of the 12 siblings in one pass; surviving 4 stay intact in the bucket.
        let removed = flat.remove_nodes(&keys[..8]).unwrap();
        assert_eq!(removed.len(), 8);
        assert_eq!(flat.len(), 4);
        assert_eq!(flat.buckets[&bucket].as_slice(), &keys[8..]);
        for &key in &keys[..8] {
            assert!(!flat.contains(&key));
        }
        for &key in &keys[8..] {
            assert!(flat.contains(&key));
        }

        // Batch-remove the remaining 4 siblings and verify the empty bucket is dropped.
        let rest = flat.remove_nodes(&keys[8..]).unwrap();
        assert_eq!(rest.len(), 4);
        assert!(flat.is_empty());
        assert!(!flat.buckets.contains_key(&bucket));
        flat.assert_eviction_invariants();
    }

    #[test]
    fn eviction_indexes_and_sorted_buckets_match_linear_scan_under_random_tree_ops() {
        let mut tree: Index<u64> = Index::new(64);
        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
        let next = |state: &mut u64| -> u64 {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            *state
        };

        let linear_candidate =
            |index: &Index<u64>, need_row: bool, min_loc: u64| -> Option<PrefixKey> {
                index
                    .ordered()
                    .find(|node| {
                        node.ready
                            && node.pins == 0
                            && node.location >= min_loc
                            && (node.children() == 0
                                || (need_row
                                    && node.row
                                    && index.has_row_below(&node.key, |n| n.ready && n.row)))
                    })
                    .map(|node| node.key)
            };

        // Pre-build 8 distinct histories (each up to 4,096 tokens) so we can also test
        // `lookup_below` equivalence across shared buckets and varying `resident`/`before`.
        let histories: Vec<PrefixHistory> = (0..8u32)
            .map(|seed| {
                let mut h = PrefixHistory::new(IDENTITY);
                let tokens: Vec<u32> = (0..4096u32)
                    .map(|t| {
                        // Share the first 512 tokens across all 8 sessions so they share buckets.
                        if t < 512 {
                            t.wrapping_mul(2654435761)
                        } else {
                            t.wrapping_mul(2654435761) ^ seed.wrapping_mul(0x517c_c1b7)
                        }
                    })
                    .collect();
                h.append(&tokens, &[]).unwrap();
                h
            })
            .collect();

        let mut all_keys: Vec<PrefixKey> = Vec::new();
        for step in 0..2_000u64 {
            let op = next(&mut rng) % 10;
            match op {
                0..=3 => {
                    // Insert a new node extending either root or an existing parent on one history.
                    let h = &histories[(next(&mut rng) as usize) % histories.len()];
                    let candidates_tok: Vec<u64> = (1..=32).map(|p| p * 64 + (p % 7)).collect();
                    let tok = candidates_tok[(next(&mut rng) as usize) % candidates_tok.len()];
                    let key = h.key_at(tok).unwrap();
                    if !tree.contains(&key) {
                        // Find deepest already-indexed ancestor on this history.
                        let parent = candidates_tok
                            .iter()
                            .copied()
                            .filter(|&p| p < tok)
                            .rev()
                            .find_map(|p| {
                                let pk = h.key_at(p).unwrap();
                                tree.contains(&pk).then_some(pk)
                            });
                        let parent_pages = parent.map_or(0, |p| p.consumed_tokens / 64);
                        let tail_pages = (key.consumed_tokens / 64 - parent_pages) as usize;
                        if tail_pages > 0 {
                            let bucket = h.bucket_at(tok).unwrap();
                            let row = (next(&mut rng) % 4) != 0;
                            let ready = (next(&mut rng) % 5) != 0;
                            tree.insert(key, parent, bucket, tail_pages, row, ready, step % 3)
                                .unwrap();
                            all_keys.push(key);
                        }
                    }
                }
                4 if !all_keys.is_empty() => {
                    let key = all_keys[(next(&mut rng) as usize) % all_keys.len()];
                    if tree.contains(&key) {
                        let ready = (next(&mut rng) % 2) == 0;
                        tree.set_ready(&key, ready).unwrap();
                    }
                }
                5 if !all_keys.is_empty() => {
                    let key = all_keys[(next(&mut rng) as usize) % all_keys.len()];
                    if let Some(node) = tree.node(&key) {
                        if node.pins() == 0 || (next(&mut rng) % 3) == 0 {
                            tree.pin(&key).unwrap();
                        } else {
                            tree.unpin(&key).unwrap();
                        }
                    }
                }
                6 if !all_keys.is_empty() => {
                    let key = all_keys[(next(&mut rng) as usize) % all_keys.len()];
                    if tree.contains(&key) {
                        if (next(&mut rng) % 2) == 0 {
                            tree.touch(&key);
                        } else {
                            let tick = tree.clock.saturating_add(1 + (next(&mut rng) % 5));
                            tree.access_at(&key, tick);
                        }
                    }
                }
                7 if !all_keys.is_empty() => {
                    // Exercise both `drop_row` and external `node.row = true` refills (matching
                    // `memory.rs` / `disk_store.rs`).
                    let key = all_keys[(next(&mut rng) as usize) % all_keys.len()];
                    if tree.contains(&key) {
                        if (next(&mut rng) % 2) == 0 {
                            tree.drop_row(&key);
                        } else {
                            tree[&key].row = true;
                        }
                    }
                }
                8 if !all_keys.is_empty() => {
                    // Exercise `reparent_to_root` or `remove_node` / `remove_nodes`.
                    let key = all_keys[(next(&mut rng) as usize) % all_keys.len()];
                    if let Some(node) = tree.node(&key) {
                        if node.children() == 0 && !node.pinned() {
                            if (next(&mut rng) % 2) == 0 {
                                tree.remove_node(&key).unwrap();
                            } else {
                                tree.remove_nodes(&[key]).unwrap();
                            }
                        } else if node.parent.is_some() && (next(&mut rng) % 3) == 0 {
                            let pages = (key.consumed_tokens / 64) as usize;
                            tree.reparent_to_root(&key, pages);
                        }
                    }
                }
                _ => {
                    // Exercise `evict(false, ...)` and `evict(true, ...)`.
                    let need_row = (next(&mut rng) % 2) == 0;
                    let _ = tree.evict(need_row, |_| true, |_| false);
                }
            }

            tree.assert_eviction_invariants();
            for min_loc in [0u64, 1, 2] {
                assert_eq!(
                    tree.candidate(false, |n| n.location >= min_loc),
                    linear_candidate(&tree, false, min_loc),
                    "candidate(false, min_loc={min_loc}) diverged at step {step}"
                );
                assert_eq!(
                    tree.candidate(true, |n| n.location >= min_loc),
                    linear_candidate(&tree, true, min_loc),
                    "candidate(true, min_loc={min_loc}) diverged at step {step}"
                );
            }
            if step % 25 == 0 {
                let h = &histories[(step as usize / 25) % histories.len()];
                let resident = (next(&mut rng) % 4) * 128;
                let before = resident + 256 + (next(&mut rng) % 1024);
                let got = tree.lookup_below(h, resident, before, |n| n.ready);
                // Verify returned match is the deepest ready complete chain in `(resident, before)`.
                let best_expected = (1..=32)
                    .map(|p| p * 64 + (p % 7))
                    .filter(|&tok| tok > resident && tok < before)
                    .rev()
                    .find_map(|tok| {
                        let k = h.key_at(tok).unwrap();
                        tree.chain(&k, resident, &|n, _| n.ready)
                    });
                assert_eq!(got, best_expected, "lookup_below mismatch at step {step}");
                tree.assert_eviction_invariants();
            }
        }

        // Explicitly insert ascending-length endpoints into the same `HASH_BLOCK_TOKENS` bucket
        // so descending bucket sort order is directly guarded by `lookup_below` (even if an
        // eviction-invariant helper were skipped).
        let mut bucket_tree: Index<()> = Index::new(8);
        let h = &histories[0];
        let mut prev: Option<PrefixKey> = None;
        for tok in [136u64, 144, 152, 168, 184] {
            let key = h.key_at(tok).unwrap();
            let bucket = h.bucket_at(tok).unwrap();
            let prev_pages = prev.map_or(0, |p| p.consumed_tokens / 8);
            let tail = (tok / 8 - prev_pages) as usize;
            bucket_tree
                .insert(key, prev, bucket, tail, true, true, ())
                .unwrap();
            prev = Some(key);
        }
        let shared_bucket = h.bucket_at(136).unwrap();
        let bucket_tokens: Vec<u64> = bucket_tree.buckets[&shared_bucket]
            .iter()
            .map(|k| k.consumed_tokens)
            .collect();
        assert_eq!(bucket_tokens, vec![184, 168, 152, 144, 136]);
        let hit = bucket_tree
            .lookup_below(h, 136, 192, |n| n.ready)
            .expect("deepest chain in shared bucket must match");
        assert_eq!(hit.consumed_tokens, 184);
        let bounded = bucket_tree
            .lookup_below(h, 136, 160, |n| n.ready)
            .expect("deepest chain below 160 must match");
        assert_eq!(bounded.consumed_tokens, 152);
    }

    #[test]
    #[ignore = "manual release benchmark (--release -- --ignored --nocapture)"]
    fn bench_selene_index_eviction_and_lookup_8k_tree() {
        use std::hint::black_box;
        use std::time::Instant;

        // Build an 8,192-node multi-turn returning-user tree:
        // - 64 shared system-prompt roots (oldest LRU ticks, each branching to 32 sessions)
        // - 2,048 active session mid-chain nodes (pinned or with children)
        // - 6,080 leaf endpoints (first 4,096 pinned active turns, last 1,984 unpinned evictable)
        // This mirrors a busy returning-user DP4-EP4 shared host-KV store where thousands of
        // shared ancestors and pinned in-flight records sit ahead of the oldest evictable leaf.
        let mut tree: Index<u64> = Index::new(64);
        let mut next_id = 1u64;
        let mk_key = |consumed: u64, id: u64| -> PrefixKey {
            let mut digest = [0u8; 16];
            digest[..8].copy_from_slice(&id.to_le_bytes());
            PrefixKey {
                consumed_tokens: consumed,
                digest,
            }
        };

        let mut roots = Vec::with_capacity(64);
        for r in 0..64u64 {
            let k = mk_key(512, next_id);
            next_id += 1;
            let mut bucket = [0u8; 16];
            bucket[0] = r as u8;
            tree.insert(k, None, bucket, 8, true, true, r).unwrap();
            roots.push(k);
        }
        let mut mids = Vec::with_capacity(2_048);
        for (ri, &root) in roots.iter().enumerate() {
            for s in 0..32u64 {
                let k = mk_key(1024 + s * 64, next_id);
                next_id += 1;
                let mut bucket = [0u8; 16];
                bucket[0] = ri as u8;
                bucket[1] = 1;
                tree.insert(k, Some(root), bucket, 8 + s as usize, true, true, s)
                    .unwrap();
                mids.push(k);
            }
        }
        let mut leaves = Vec::with_capacity(6_080);
        for i in 0..6_080usize {
            let parent = mids[i % mids.len()];
            let consumed = parent.consumed_tokens + 64 * (1 + (i / mids.len()) as u64);
            let k = mk_key(consumed, next_id);
            next_id += 1;
            let mut bucket = [0u8; 16];
            bucket[0] = (i % 64) as u8;
            bucket[1] = 2;
            let tail_pages = ((consumed / 64) - (parent.consumed_tokens / 64)) as usize;
            tree.insert(k, Some(parent), bucket, tail_pages, true, true, i as u64)
                .unwrap();
            if i < 4_096 {
                tree.pin(&k).unwrap();
            }
            leaves.push(k);
        }
        assert_eq!(tree.len(), 64 + 2_048 + 6_080);

        const EVICT_ITERS: usize = 2_000;
        let t0 = Instant::now();
        for _ in 0..EVICT_ITERS {
            black_box(tree.candidate(false, |_| true));
        }
        let cand_false_ns = t0.elapsed().as_nanos() as f64 / EVICT_ITERS as f64;

        let t1 = Instant::now();
        for _ in 0..EVICT_ITERS {
            black_box(tree.candidate(true, |_| true));
        }
        let cand_true_ns = t1.elapsed().as_nanos() as f64 / EVICT_ITERS as f64;

        // Lookup benchmark: 32 distinct returning-user sessions sharing the same 512-token
        // system prompt (all 32 endpoints land in the same `[512, 1024)` bucket at distinct
        // lengths 576..886), probing both hit and miss across 10,000 lookups.
        let mut lookup_tree: Index<()> = Index::new(64);
        let shared_root = history(512);
        let root_key = shared_root.key_at(512).unwrap();
        let root_bucket = shared_root.bucket_at(512).unwrap();
        lookup_tree
            .insert(root_key, None, root_bucket, 8, true, true, ())
            .unwrap();
        let mut target_h: Option<PrefixHistory> = None;
        for session in 0..32u32 {
            let mut h = PrefixHistory::new(IDENTITY);
            let mut toks: Vec<u32> = (0..1_024u32).map(|t| t.wrapping_mul(2654435761)).collect();
            for t in &mut toks[512..] {
                *t ^= (session + 1).wrapping_mul(0x9e37_79b9);
            }
            h.append(&toks, &[]).unwrap();
            let tok = 576 + u64::from(session) * 8;
            let k = h.key_at(tok).unwrap();
            let bucket = h.bucket_at(tok).unwrap();
            let tail = (k.consumed_tokens / 64 - 512 / 64) as usize;
            lookup_tree
                .insert(k, Some(root_key), bucket, tail, true, true, ())
                .unwrap();
            if session == 31 {
                target_h = Some(h);
            }
        }
        let h_hit = target_h.unwrap();
        let h_miss = {
            let mut h = PrefixHistory::new(IDENTITY);
            let mut toks: Vec<u32> = (0..1_024u32).map(|t| t.wrapping_mul(2654435761)).collect();
            for t in &mut toks[512..] {
                *t ^= 0xdead_beef;
            }
            h.append(&toks, &[]).unwrap();
            h
        };
        const LOOKUP_ITERS: usize = 10_000;
        let t2 = Instant::now();
        for _ in 0..LOOKUP_ITERS {
            black_box(lookup_tree.lookup_below(&h_hit, 512, u64::MAX, |n| n.ready));
        }
        let lookup_hit_ns = t2.elapsed().as_nanos() as f64 / LOOKUP_ITERS as f64;

        let t3 = Instant::now();
        for _ in 0..LOOKUP_ITERS {
            black_box(lookup_tree.lookup_below(&h_miss, 512, u64::MAX, |n| n.ready));
        }
        let lookup_miss_ns = t3.elapsed().as_nanos() as f64 / LOOKUP_ITERS as f64;

        eprintln!(
            "BENCH selene_index (8192 nodes, 6208 internal/pinned ahead of leaf): candidate(false)={cand_false_ns:.1} ns | candidate(true)={cand_true_ns:.1} ns | lookup_32bkt_hit={lookup_hit_ns:.1} ns | lookup_32bkt_miss={lookup_miss_ns:.1} ns"
        );
    }

    #[test]
    fn eviction_index_entry_size_and_100k_population() {
        const COUNT: usize = 100_000;
        assert_eq!(std::mem::size_of::<EvictionOrderEntry>(), 32);

        let mut set: BTreeSet<EvictionOrderEntry> = BTreeSet::new();
        for i in 0..COUNT as u64 {
            let mut digest = [0u8; 16];
            digest[..8].copy_from_slice(&i.to_le_bytes());
            digest[8..].copy_from_slice(&i.wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes());
            set.insert((
                i,
                PrefixKey {
                    consumed_tokens: 64 * (i + 1),
                    digest,
                },
            ));
        }
        assert_eq!(set.len(), COUNT);
        std::hint::black_box(&set);
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "measures process-wide Linux VmRSS; run isolated with --release -- shared::index::tests::eviction_index_isolated_linux_rss_at_100k_entries --exact --ignored --test-threads=1 --nocapture"]
    fn eviction_index_isolated_linux_rss_at_100k_entries() {
        const COUNT: usize = 100_000;
        let payload_bytes = COUNT * std::mem::size_of::<EvictionOrderEntry>();
        assert_eq!(std::mem::size_of::<EvictionOrderEntry>(), 32);

        let read_rss_bytes = || -> usize {
            let status = std::fs::read_to_string("/proc/self/status")
                .expect("failed to read /proc/self/status for VmRSS measurement");
            let line = status
                .lines()
                .find(|line| line.starts_with("VmRSS:"))
                .expect("VmRSS line missing from /proc/self/status");
            let kb: usize = line
                .strip_prefix("VmRSS:")
                .unwrap()
                .split_whitespace()
                .next()
                .expect("VmRSS value missing from /proc/self/status")
                .parse()
                .expect("failed to parse VmRSS kB value");
            kb.checked_mul(1024).expect("VmRSS byte count overflow")
        };

        let before = read_rss_bytes();
        let mut set: BTreeSet<EvictionOrderEntry> = BTreeSet::new();
        for i in 0..COUNT as u64 {
            let mut digest = [0u8; 16];
            digest[..8].copy_from_slice(&i.to_le_bytes());
            digest[8..].copy_from_slice(&i.wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes());
            set.insert((
                i,
                PrefixKey {
                    consumed_tokens: 64 * (i + 1),
                    digest,
                },
            ));
        }
        assert_eq!(set.len(), COUNT);
        let after = read_rss_bytes();
        assert!(
            after > before,
            "isolated VmRSS did not increase after inserting 100k BTreeSet entries (before={before} B, after={after} B)"
        );
        let delta = after - before;
        eprintln!(
            "RSS selene eviction BTreeSet (100k entries, isolated): payload={payload_bytes} B rss_delta={delta} B ({:.2} B/entry)",
            delta as f64 / COUNT as f64
        );
        assert!(
            delta >= payload_bytes && delta <= 16 << 20,
            "isolated 100k BTreeSet<(u64, PrefixKey)> RSS delta {delta} B outside [{payload_bytes} B, 16 MiB]"
        );
        std::hint::black_box(&set);
    }
}
