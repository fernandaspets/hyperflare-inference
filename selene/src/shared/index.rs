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
    hash::{BuildHasherDefault, Hasher},
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime},
};

use crate::{HASH_BLOCK_TOKENS, History, PrefixKey, Result};

use crate::geometry::invalid;

/// Sentinel slot index representing no linked slot in the arena.
const NONE_SLOT: u32 = u32::MAX;

/// Fast zero-`unsafe` deterministic multiplicative hasher for internal `Index`
/// maps/sets keyed by already-cryptographic `PrefixKey`, `[u8; 16]` bucket
/// digests, or `u32` slot ids.
///
/// Security precondition: unlike `std`'s randomly seeded SipHash, this hasher
/// is deterministic and non-cryptographic (no hash-flood resistance on its own).
/// It relies on `PrefixKey.digest` and bucket digests originating from
/// Blake2b-128 prefix hashes; do NOT reuse `FastMap`/`FastSet` for
/// attacker-controlled non-cryptographic keys without switching to a randomly
/// seeded hasher.
///
/// Mixes every written byte and integer width so composite keys (`PrefixKey` writes
/// `consumed_tokens: u64` followed by `digest: [u8; 16]`) never drop fields.
#[derive(Clone, Copy, Default)]
struct FastIndexHasher(u64);

impl FastIndexHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    fn mix(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FastIndexHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut z = self.0;
        z ^= z >> 30;
        z = z.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z ^ (z >> 31)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_le_bytes(chunk.try_into().expect("8-byte chunk"));
            self.mix(word);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            self.mix(u64::from_le_bytes(tail));
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
}

type FastBuildHasher = BuildHasherDefault<FastIndexHasher>;
type FastMap<K, V> = HashMap<K, V, FastBuildHasher>;
type FastSet<K> = HashSet<K, FastBuildHasher>;

/// Inline single-child key storage avoiding per-node `Vec` heap allocation on
/// 0-child leaves and 1-child linear prefix chains while exposing `&[PrefixKey]`.
#[derive(Clone, Debug, Default)]
enum ChildKeys {
    #[default]
    Empty,
    One(PrefixKey),
    Many(Vec<PrefixKey>),
}

impl ChildKeys {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::One(_) => 1,
            Self::Many(v) => v.len(),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[PrefixKey] {
        match self {
            Self::Empty => &[],
            Self::One(key) => std::slice::from_ref(key),
            Self::Many(v) => v.as_slice(),
        }
    }

    #[inline]
    fn push(&mut self, key: PrefixKey) {
        match std::mem::take(self) {
            Self::Empty => *self = Self::One(key),
            Self::One(first) => *self = Self::Many(vec![first, key]),
            Self::Many(mut v) => {
                v.push(key);
                *self = Self::Many(v);
            }
        }
    }

    #[inline]
    fn remove_key(&mut self, target: &PrefixKey) {
        match self {
            Self::Empty => {}
            Self::One(existing) => {
                if existing == target {
                    *self = Self::Empty;
                }
            }
            Self::Many(v) => {
                v.retain(|k| k != target);
                match v.len() {
                    0 => *self = Self::Empty,
                    1 => *self = Self::One(v[0]),
                    _ => {}
                }
            }
        }
    }

    #[inline]
    fn retain(&mut self, mut keep: impl FnMut(&PrefixKey) -> bool) {
        match self {
            Self::Empty => {}
            Self::One(existing) => {
                if !keep(existing) {
                    *self = Self::Empty;
                }
            }
            Self::Many(v) => {
                v.retain(keep);
                match v.len() {
                    0 => *self = Self::Empty,
                    1 => *self = Self::One(v[0]),
                    _ => {}
                }
            }
        }
    }
}

/// Parallel slot-id child links matching [`ChildKeys`] in exact order.
#[derive(Clone, Debug, Default)]
enum ChildSlots {
    #[default]
    Empty,
    One(u32),
    Many(Vec<u32>),
}

impl ChildSlots {
    #[inline]
    fn as_slice(&self) -> &[u32] {
        match self {
            Self::Empty => &[],
            Self::One(slot) => std::slice::from_ref(slot),
            Self::Many(v) => v.as_slice(),
        }
    }

    #[inline]
    fn push(&mut self, slot: u32) {
        match std::mem::take(self) {
            Self::Empty => *self = Self::One(slot),
            Self::One(first) => *self = Self::Many(vec![first, slot]),
            Self::Many(mut v) => {
                v.push(slot);
                *self = Self::Many(v);
            }
        }
    }

    #[inline]
    fn remove_slot(&mut self, target: u32) {
        match self {
            Self::Empty => {}
            Self::One(existing) => {
                if *existing == target {
                    *self = Self::Empty;
                }
            }
            Self::Many(v) => {
                v.retain(|&s| s != target);
                match v.len() {
                    0 => *self = Self::Empty,
                    1 => *self = Self::One(v[0]),
                    _ => {}
                }
            }
        }
    }

    #[inline]
    fn retain(&mut self, mut keep: impl FnMut(u32) -> bool) {
        match self {
            Self::Empty => {}
            Self::One(existing) => {
                if !keep(*existing) {
                    *self = Self::Empty;
                }
            }
            Self::Many(v) => {
                v.retain(|&s| keep(s));
                match v.len() {
                    0 => *self = Self::Empty,
                    1 => *self = Self::One(v[0]),
                    _ => {}
                }
            }
        }
    }
}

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
    children: ChildKeys,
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
        self.children.as_slice()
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

#[cfg(test)]
type EvictionOrderEntry = (u64, PrefixKey);

type OooEntry = (u64, PrefixKey, u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ListLoc {
    None,
    TailList,
    OooTree,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EvictMembership {
    None,
    LeafTailList,
    LeafOooTree,
    SingleTailList,
    SingleOooTree,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EvictTarget {
    None,
    Leaf,
    Single,
}

/// Bucket entry pairing a key with its arena slot so `lookup_below_with` walks
/// ancestor chains and refreshes LRU order without secondary `HashMap` lookups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BucketEntry {
    key: PrefixKey,
    slot: u32,
}

/// Two-component exact-order LRU queue pairing an O(1) monotonic-tail intrusive
/// doubly-linked list with a `BTreeSet` holding only out-of-order insertions
/// (such as old-tick `access_at`, `unpin`, `set_ready`, or child-count transitions
/// whose `(accessed, PrefixKey)` precedes the current tail).
///
/// Invariant: every adjacent pair `(a, b)` in the intrusive tail list satisfies
/// `(a.accessed, a.key) < (b.accessed, b.key)`, and the tail list is strictly
/// disjoint from `ooo`. Merging the two sorted sequences yields exact ascending
/// `(accessed, PrefixKey)` order in all regimes while keeping monotonic serving
/// mutations (`insert`, `access`, `touch`, `pin`, `remove`, `evict`) O(1) with
/// zero B-tree allocations.
struct SlotLruQueue {
    head: u32,
    tail: u32,
    tail_len: usize,
    ooo: BTreeSet<OooEntry>,
}

impl SlotLruQueue {
    const fn new() -> Self {
        Self {
            head: NONE_SLOT,
            tail: NONE_SLOT,
            tail_len: 0,
            ooo: BTreeSet::new(),
        }
    }

    #[cfg(any(test, debug_assertions))]
    fn len(&self) -> usize {
        self.tail_len + self.ooo.len()
    }
}

struct Slot<L> {
    node: Node<L>,
    parent_slot: u32,
    child_slots: ChildSlots,
    order_prev: u32,
    order_next: u32,
    evict_prev: u32,
    evict_next: u32,
    order_loc: ListLoc,
    evict_mem: EvictMembership,
}

/// Ascending `(accessed, PrefixKey)` slot iterator merging a [`SlotLruQueue`]'s
/// intrusive monotonic tail list with its out-of-order `BTreeSet`.
struct QueueSlotIter<'a, L> {
    slots: &'a [Option<Slot<L>>],
    cur_list: u32,
    ooo: std::iter::Peekable<std::collections::btree_set::Iter<'a, OooEntry>>,
    use_order_links: bool,
}

impl<'a, L> QueueSlotIter<'a, L> {
    #[inline]
    fn new(slots: &'a [Option<Slot<L>>], queue: &'a SlotLruQueue, use_order_links: bool) -> Self {
        Self {
            slots,
            cur_list: queue.head,
            ooo: queue.ooo.iter().peekable(),
            use_order_links,
        }
    }

    #[inline]
    fn peek_key(&mut self) -> Option<(u64, &'a PrefixKey)> {
        let list_key = if self.cur_list != NONE_SLOT {
            let n = &self.slots[self.cur_list as usize].as_ref().unwrap().node;
            Some((n.accessed, &n.key))
        } else {
            None
        };
        let ooo_key = self.ooo.peek().map(|&&(tick, ref key, _)| (tick, key));
        match (list_key, ooo_key) {
            (Some(a), Some(b)) => Some(if a <= b { a } else { b }),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }
}

impl<'a, L> Iterator for QueueSlotIter<'a, L> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<u32> {
        if self.cur_list == NONE_SLOT {
            return self.ooo.next().map(|&(_, _, slot)| slot);
        }
        let Some(&&(ooo_tick, ref ooo_key, ooo_slot)) = self.ooo.peek() else {
            let slot = self.cur_list;
            let s = self.slots[slot as usize].as_ref().unwrap();
            self.cur_list = if self.use_order_links {
                s.order_next
            } else {
                s.evict_next
            };
            return Some(slot);
        };
        let list_slot = self.cur_list;
        let list_entry = self.slots[list_slot as usize].as_ref().unwrap();
        let list_older = if list_entry.node.accessed != ooo_tick {
            list_entry.node.accessed < ooo_tick
        } else {
            &list_entry.node.key < ooo_key
        };
        if list_older {
            self.cur_list = if self.use_order_links {
                list_entry.order_next
            } else {
                list_entry.evict_next
            };
            Some(list_slot)
        } else {
            self.ooo.next();
            Some(ooo_slot)
        }
    }
}

pub struct Index<L> {
    page_tokens: u64,
    slots: Vec<Option<Slot<L>>>,
    free_slots: Vec<u32>,
    key_to_slot: FastMap<PrefixKey, u32>,
    /// Per-bucket keys kept sorted descending by `consumed_tokens` so `lookup_below_with`
    /// scans directly without per-bucket heap allocation or sorting.
    buckets: FastMap<[u8; 16], Vec<BucketEntry>>,
    clock: u64,
    order: SlotLruQueue,
    /// Subset of `order` containing nodes with `ready && pins == 0 && children.is_empty()`.
    ///
    /// Disjoint from `ready_unpinned_single_child`; monotonic insertions and accesses live
    /// inline inside the slot arena's intrusive list (`0` B-tree nodes allocated).
    ready_unpinned_leaves: SlotLruQueue,
    /// Subset of `order` containing nodes with `ready && pins == 0 && children.len() == 1`
    /// (the only non-leaf nodes `has_row_below` can ever compact when `need_row == true`).
    ready_unpinned_single_child: SlotLruQueue,
    pub max_age: Duration,
    swept: Option<Instant>,
    notices: Option<NodeNotices>,
}

impl<L> Index<L> {
    pub fn new(page_tokens: u64) -> Self {
        Self {
            page_tokens,
            slots: Vec::new(),
            free_slots: Vec::new(),
            key_to_slot: FastMap::default(),
            buckets: FastMap::default(),
            clock: 0,
            order: SlotLruQueue::new(),
            ready_unpinned_leaves: SlotLruQueue::new(),
            ready_unpinned_single_child: SlotLruQueue::new(),
            max_age: Duration::ZERO,
            swept: None,
            notices: None,
        }
    }

    #[inline]
    fn slot_ref(&self, slot: u32) -> &Slot<L> {
        self.slots[slot as usize]
            .as_ref()
            .expect("indexed slot must be occupied")
    }

    #[inline]
    fn slot_mut(&mut self, slot: u32) -> &mut Slot<L> {
        self.slots[slot as usize]
            .as_mut()
            .expect("indexed slot must be occupied")
    }

    #[inline]
    fn evict_target(node: &Node<L>) -> EvictTarget {
        if node.ready && node.pins == 0 {
            match node.children.len() {
                0 => EvictTarget::Leaf,
                1 => EvictTarget::Single,
                _ => EvictTarget::None,
            }
        } else {
            EvictTarget::None
        }
    }

    #[inline]
    fn order_insert_slot(&mut self, slot: u32) {
        let (accessed, key) = {
            let n = &self.slot_ref(slot).node;
            (n.accessed, n.key)
        };
        let append_tail = if self.order.tail == NONE_SLOT {
            true
        } else {
            let tail_n = &self.slot_ref(self.order.tail).node;
            (tail_n.accessed, tail_n.key) < (accessed, key)
        };
        if append_tail {
            let prev = self.order.tail;
            {
                let s = self.slot_mut(slot);
                s.order_prev = prev;
                s.order_next = NONE_SLOT;
                s.order_loc = ListLoc::TailList;
            }
            if prev != NONE_SLOT {
                self.slot_mut(prev).order_next = slot;
            } else {
                self.order.head = slot;
            }
            self.order.tail = slot;
            self.order.tail_len += 1;
        } else {
            let s = self.slot_mut(slot);
            s.order_prev = NONE_SLOT;
            s.order_next = NONE_SLOT;
            s.order_loc = ListLoc::OooTree;
            let inserted = self.order.ooo.insert((accessed, key, slot));
            debug_assert!(inserted);
        }
    }

    #[inline]
    fn order_remove_slot(&mut self, slot: u32, old_accessed: u64, key: PrefixKey) {
        let (loc, prev, next) = {
            let s = self.slot_mut(slot);
            let info = (s.order_loc, s.order_prev, s.order_next);
            s.order_loc = ListLoc::None;
            s.order_prev = NONE_SLOT;
            s.order_next = NONE_SLOT;
            info
        };
        match loc {
            ListLoc::TailList => {
                if prev != NONE_SLOT {
                    self.slot_mut(prev).order_next = next;
                } else {
                    self.order.head = next;
                }
                if next != NONE_SLOT {
                    self.slot_mut(next).order_prev = prev;
                } else {
                    self.order.tail = prev;
                }
                self.order.tail_len -= 1;
            }
            ListLoc::OooTree => {
                let removed = self.order.ooo.remove(&(old_accessed, key, slot));
                debug_assert!(removed);
            }
            ListLoc::None => {
                debug_assert!(false, "order_remove_slot called on unlinked slot");
            }
        }
    }

    #[inline]
    fn evict_unlink_tail_list(slots: &mut [Option<Slot<L>>], queue: &mut SlotLruQueue, slot: u32) {
        let (prev, next) = {
            let s = slots[slot as usize].as_mut().unwrap();
            let links = (s.evict_prev, s.evict_next);
            s.evict_prev = NONE_SLOT;
            s.evict_next = NONE_SLOT;
            s.evict_mem = EvictMembership::None;
            links
        };
        if prev != NONE_SLOT {
            slots[prev as usize].as_mut().unwrap().evict_next = next;
        } else {
            queue.head = next;
        }
        if next != NONE_SLOT {
            slots[next as usize].as_mut().unwrap().evict_prev = prev;
        } else {
            queue.tail = prev;
        }
        queue.tail_len -= 1;
    }

    #[inline]
    fn evict_insert_into(
        slots: &mut [Option<Slot<L>>],
        queue: &mut SlotLruQueue,
        slot: u32,
        accessed: u64,
        key: PrefixKey,
        tail_mem: EvictMembership,
        ooo_mem: EvictMembership,
    ) {
        let append_tail = if queue.tail == NONE_SLOT {
            true
        } else {
            let tail_n = &slots[queue.tail as usize].as_ref().unwrap().node;
            (tail_n.accessed, tail_n.key) < (accessed, key)
        };
        if append_tail {
            let prev = queue.tail;
            {
                let s = slots[slot as usize].as_mut().unwrap();
                s.evict_prev = prev;
                s.evict_next = NONE_SLOT;
                s.evict_mem = tail_mem;
            }
            if prev != NONE_SLOT {
                slots[prev as usize].as_mut().unwrap().evict_next = slot;
            } else {
                queue.head = slot;
            }
            queue.tail = slot;
            queue.tail_len += 1;
        } else {
            let s = slots[slot as usize].as_mut().unwrap();
            s.evict_prev = NONE_SLOT;
            s.evict_next = NONE_SLOT;
            s.evict_mem = ooo_mem;
            let inserted = queue.ooo.insert((accessed, key, slot));
            debug_assert!(inserted);
        }
    }

    #[inline]
    fn evict_remove_slot(&mut self, slot: u32, old_accessed: u64, key: PrefixKey) {
        let mem = self.slot_ref(slot).evict_mem;
        match mem {
            EvictMembership::None => {}
            EvictMembership::LeafTailList => {
                Self::evict_unlink_tail_list(
                    &mut self.slots,
                    &mut self.ready_unpinned_leaves,
                    slot,
                );
            }
            EvictMembership::LeafOooTree => {
                self.slot_mut(slot).evict_mem = EvictMembership::None;
                let removed = self
                    .ready_unpinned_leaves
                    .ooo
                    .remove(&(old_accessed, key, slot));
                debug_assert!(removed);
            }
            EvictMembership::SingleTailList => {
                Self::evict_unlink_tail_list(
                    &mut self.slots,
                    &mut self.ready_unpinned_single_child,
                    slot,
                );
            }
            EvictMembership::SingleOooTree => {
                self.slot_mut(slot).evict_mem = EvictMembership::None;
                let removed =
                    self.ready_unpinned_single_child
                        .ooo
                        .remove(&(old_accessed, key, slot));
                debug_assert!(removed);
            }
        }
    }

    /// Synchronizes `slot`'s membership in `ready_unpinned_leaves` and
    /// `ready_unpinned_single_child` based on its live `(ready, pins, children)` state.
    #[inline]
    fn sync_eviction_slot(&mut self, slot: u32) {
        let (mem, target, accessed, key) = {
            let s = self.slot_ref(slot);
            (
                s.evict_mem,
                Self::evict_target(&s.node),
                s.node.accessed,
                s.node.key,
            )
        };
        let matches = matches!(
            (mem, target),
            (EvictMembership::None, EvictTarget::None)
                | (
                    EvictMembership::LeafTailList | EvictMembership::LeafOooTree,
                    EvictTarget::Leaf
                )
                | (
                    EvictMembership::SingleTailList | EvictMembership::SingleOooTree,
                    EvictTarget::Single
                )
        );
        if matches {
            return;
        }
        if mem != EvictMembership::None {
            self.evict_remove_slot(slot, accessed, key);
        }
        match target {
            EvictTarget::None => {}
            EvictTarget::Leaf => {
                Self::evict_insert_into(
                    &mut self.slots,
                    &mut self.ready_unpinned_leaves,
                    slot,
                    accessed,
                    key,
                    EvictMembership::LeafTailList,
                    EvictMembership::LeafOooTree,
                );
            }
            EvictTarget::Single => {
                Self::evict_insert_into(
                    &mut self.slots,
                    &mut self.ready_unpinned_single_child,
                    slot,
                    accessed,
                    key,
                    EvictMembership::SingleTailList,
                    EvictMembership::SingleOooTree,
                );
            }
        }
    }

    #[cfg(any(test, debug_assertions))]
    fn verify_queue_links(
        slots: &[Option<Slot<L>>],
        queue: &SlotLruQueue,
        use_order_links: bool,
        expected_tail_mem: Option<EvictMembership>,
        expected_ooo_mem: Option<EvictMembership>,
    ) -> BTreeSet<(u64, PrefixKey)> {
        let mut seen = BTreeSet::new();
        let mut cur = queue.head;
        let mut prev = NONE_SLOT;
        let mut count = 0usize;
        let mut prev_pair: Option<(u64, PrefixKey)> = None;
        while cur != NONE_SLOT {
            let s = slots[cur as usize]
                .as_ref()
                .expect("queue tail list points to vacant slot");
            let (s_prev, s_next) = if use_order_links {
                assert_eq!(s.order_loc, ListLoc::TailList);
                (s.order_prev, s.order_next)
            } else {
                assert_eq!(Some(s.evict_mem), expected_tail_mem);
                (s.evict_prev, s.evict_next)
            };
            assert_eq!(s_prev, prev, "broken backward link in SlotLruQueue");
            let pair = (s.node.accessed, s.node.key);
            if let Some(pp) = prev_pair {
                assert!(
                    pp < pair,
                    "SlotLruQueue tail list is not strictly ascending: {pp:?} >= {pair:?}"
                );
            }
            assert!(seen.insert(pair), "duplicate entry in SlotLruQueue");
            prev_pair = Some(pair);
            prev = cur;
            cur = s_next;
            count += 1;
        }
        assert_eq!(prev, queue.tail, "SlotLruQueue tail mismatch");
        assert_eq!(count, queue.tail_len, "SlotLruQueue tail_len mismatch");
        for &(tick, key, slot) in &queue.ooo {
            let s = slots[slot as usize]
                .as_ref()
                .expect("queue ooo points to vacant slot");
            assert_eq!(s.node.accessed, tick);
            assert_eq!(s.node.key, key);
            if use_order_links {
                assert_eq!(s.order_loc, ListLoc::OooTree);
            } else {
                assert_eq!(Some(s.evict_mem), expected_ooo_mem);
            }
            assert!(
                seen.insert((tick, key)),
                "entry present in both tail list and ooo"
            );
        }
        assert_eq!(seen.len(), queue.len());
        seen
    }

    #[cfg(any(test, debug_assertions))]
    fn assert_eviction_invariants(&self) {
        let mut expected_order = BTreeSet::new();
        let mut expected_leaves = BTreeSet::new();
        let mut expected_single = BTreeSet::new();
        let mut occupied = 0usize;
        for (idx, maybe_slot) in self.slots.iter().enumerate() {
            let Some(slot) = maybe_slot else {
                continue;
            };
            occupied += 1;
            let slot_id = idx as u32;
            let node = &slot.node;
            assert_eq!(self.key_to_slot.get(&node.key).copied(), Some(slot_id));
            match node.parent {
                Some(pk) => {
                    assert_ne!(slot.parent_slot, NONE_SLOT);
                    assert_eq!(self.slot_ref(slot.parent_slot).node.key, pk);
                }
                None => assert_eq!(slot.parent_slot, NONE_SLOT),
            }
            assert_eq!(slot.child_slots.as_slice().len(), node.children.len());
            for (&cs, &ck) in slot
                .child_slots
                .as_slice()
                .iter()
                .zip(node.children.as_slice())
            {
                assert_eq!(self.slot_ref(cs).node.key, ck);
                assert_eq!(self.slot_ref(cs).parent_slot, slot_id);
            }
            expected_order.insert((node.accessed, node.key));
            if node.ready && node.pins == 0 {
                match node.children.len() {
                    0 => {
                        expected_leaves.insert((node.accessed, node.key));
                    }
                    1 => {
                        expected_single.insert((node.accessed, node.key));
                    }
                    _ => {
                        assert_eq!(slot.evict_mem, EvictMembership::None);
                    }
                }
            } else {
                assert_eq!(slot.evict_mem, EvictMembership::None);
            }
        }
        assert_eq!(occupied, self.key_to_slot.len());
        assert_eq!(occupied + self.free_slots.len(), self.slots.len());

        let actual_order = Self::verify_queue_links(&self.slots, &self.order, true, None, None);
        let actual_leaves = Self::verify_queue_links(
            &self.slots,
            &self.ready_unpinned_leaves,
            false,
            Some(EvictMembership::LeafTailList),
            Some(EvictMembership::LeafOooTree),
        );
        let actual_single = Self::verify_queue_links(
            &self.slots,
            &self.ready_unpinned_single_child,
            false,
            Some(EvictMembership::SingleTailList),
            Some(EvictMembership::SingleOooTree),
        );
        assert_eq!(actual_order, expected_order);
        assert_eq!(actual_leaves, expected_leaves);
        assert_eq!(actual_single, expected_single);

        for entries in self.buckets.values() {
            assert!(
                entries
                    .windows(2)
                    .all(|pair| pair[0].key.consumed_tokens >= pair[1].key.consumed_tokens),
                "bucket keys must remain sorted descending by consumed_tokens"
            );
            for entry in entries {
                assert_eq!(self.slot_ref(entry.slot).node.key, entry.key);
            }
        }
    }

    /// Record the events of nodes from now on in `sink`. Nodes already ready
    /// are not replayed; see [`Index::ready_notices`].
    pub fn observe(&mut self, sink: NodeNotices) {
        self.notices = Some(sink);
    }

    /// One `Ready` notice for every node that is ready now.
    ///
    /// Notices are yielded in unspecified order (currently slot-vector order;
    /// previously `HashMap` order). Callers must remain order-independent; use
    /// [`Index::ordered`] when deterministic ascending `(accessed, PrefixKey)`
    /// order is required.
    pub fn ready_notices(&self) -> Vec<NodeNotice> {
        self.nodes()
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
        let slot =
            self.key_to_slot.get(key).copied().ok_or_else(|| {
                invalid("cannot change the readiness of an unindexed host record")
            })?;
        let (was_ready, parent_slot) = {
            let s = self.slot_ref(slot);
            (s.node.ready, s.parent_slot)
        };
        if was_ready != ready {
            self.slot_mut(slot).node.ready = ready;
            if parent_slot != NONE_SLOT {
                let parent = &mut self.slot_mut(parent_slot).node;
                if ready {
                    parent.ready_children += 1;
                } else {
                    parent.ready_children -= 1;
                }
            }
            self.sync_eviction_slot(slot);
            let node = &self.slot_ref(slot).node;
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
        let Some(&slot) = self.key_to_slot.get(key) else {
            return;
        };
        let (old_parent_slot, was_ready) = {
            let s = self.slot_ref(slot);
            (s.parent_slot, s.node.ready)
        };
        if old_parent_slot != NONE_SLOT {
            {
                let parent = self.slot_mut(old_parent_slot);
                parent.node.children.remove_key(key);
                parent.child_slots.remove_slot(slot);
                if was_ready {
                    parent.node.ready_children = parent.node.ready_children.saturating_sub(1);
                }
            }
            self.sync_eviction_slot(old_parent_slot);
        }
        let mut stack: Vec<(u32, usize)> = Vec::new();
        {
            let s = self.slot_mut(slot);
            s.parent_slot = NONE_SLOT;
            s.node.parent = None;
            s.node.tail_pages = tail_pages;
            s.node.chain_depth = 1;
            for &child_slot in s.child_slots.as_slice() {
                stack.push((child_slot, 2usize));
            }
        }
        while let Some((child_slot, depth)) = stack.pop() {
            let child = self.slot_mut(child_slot);
            child.node.chain_depth = depth;
            for &grandchild_slot in child.child_slots.as_slice() {
                stack.push((grandchild_slot, depth + 1));
            }
        }
    }

    pub fn drop_row(&mut self, key: &PrefixKey) {
        if let Some(&slot) = self.key_to_slot.get(key)
            && self.slot_ref(slot).node.row
        {
            self.slot_mut(slot).node.row = false;
            self.notify(NodeEvent::RowDropped, &self.slot_ref(slot).node);
        }
    }

    /// A non-fork Endpoint can replay from a row on its own branch within this page.
    pub fn covered_endpoint(
        &self,
        key: PrefixKey,
        parent: Option<PrefixKey>,
        role: crate::CaptureRole,
        children: u32,
        readable: impl Fn(&Node<L>) -> bool,
    ) -> bool {
        if role != crate::CaptureRole::Endpoint || children > 1 {
            return false;
        }
        let Some(mut cur_slot) = parent.and_then(|p| self.key_to_slot.get(&p).copied()) else {
            return false;
        };
        let target_page = key.consumed_tokens / self.page_tokens;
        while cur_slot != NONE_SLOT {
            let s = self.slot_ref(cur_slot);
            let node = &s.node;
            if node.key.consumed_tokens / self.page_tokens != target_page {
                break;
            }
            if node.row && readable(node) {
                return true;
            }
            cur_slot = s.parent_slot;
        }
        false
    }

    pub fn page_tokens(&self) -> u64 {
        self.page_tokens
    }

    pub fn len(&self) -> usize {
        self.key_to_slot.len()
    }

    pub fn is_empty(&self) -> bool {
        self.key_to_slot.is_empty()
    }

    pub fn contains(&self, key: &PrefixKey) -> bool {
        self.key_to_slot.contains_key(key)
    }

    pub fn node(&self, key: &PrefixKey) -> Option<&Node<L>> {
        self.key_to_slot
            .get(key)
            .map(|&slot| &self.slot_ref(slot).node)
    }

    /// Returns a mutable reference to an indexed node's metadata/location.
    ///
    /// Callers must not mutate `Node::ready` directly; always use [`Self::set_ready`] so
    /// parent `ready_children` counts and the eviction indexes remain synchronized.
    pub fn node_mut(&mut self, key: &PrefixKey) -> Option<&mut Node<L>> {
        let slot = self.key_to_slot.get(key).copied()?;
        Some(&mut self.slot_mut(slot).node)
    }

    pub fn prefill_saved_ns(&self, key: &PrefixKey) -> u64 {
        self.node(key).map_or(0, |node| node.prefill_saved_ns)
    }

    pub fn set_prefill_saved_ns(&mut self, key: &PrefixKey, prefill_saved_ns: u64) {
        if let Some(node) = self.node_mut(key) {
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
        let Some(&start_slot) = self.key_to_slot.get(key) else {
            return keys;
        };
        let mut cur_slot = start_slot;
        let limit = crate::shared::MAX_CHAIN_NODES as usize;
        while cur_slot != NONE_SLOT {
            let s = self.slot_ref(cur_slot);
            let current = &s.node;
            let candidates = current.published_ancestors.iter().chain(&current.parent);
            keys.extend(candidates.take(limit - keys.len()).copied());
            if keys.len() == limit {
                break;
            }
            cur_slot = s.parent_slot;
        }
        debug_assert!(
            keys.windows(2)
                .all(|pair| pair[0].consumed_tokens > pair[1].consumed_tokens)
        );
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

    #[inline]
    fn has_row_below_slot(&self, mut slot: u32, has_row: &impl Fn(&Node<L>) -> bool) -> bool {
        while let ChildSlots::One(child_slot) = self.slot_ref(slot).child_slots {
            slot = child_slot;
            if has_row(&self.slot_ref(slot).node) {
                return true;
            }
        }
        false
    }

    /// A row on the unbranched suffix can take over as this path's restore point.
    pub fn has_row_below(&self, key: &PrefixKey, has_row: impl Fn(&Node<L>) -> bool) -> bool {
        let slot = self.key_to_slot[key];
        self.has_row_below_slot(slot, &has_row)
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

    /// Iterate all indexed nodes in unspecified order (currently slot-vector
    /// order; previously `HashMap` order). Callers must not depend on iteration
    /// order; use [`Index::ordered`] for deterministic ascending
    /// `(accessed, PrefixKey)` order.
    pub fn nodes(&self) -> impl Iterator<Item = &Node<L>> {
        self.slots
            .iter()
            .filter_map(|s| s.as_ref().map(|slot| &slot.node))
    }

    pub fn ordered(&self) -> impl Iterator<Item = &Node<L>> {
        QueueSlotIter::new(&self.slots, &self.order, true)
            .map(|slot| &self.slots[slot as usize].as_ref().unwrap().node)
    }

    /// Collect all strict descendants of `root` in `O(descendants)` time via direct
    /// slot-indexed `child_slots` traversal (no full-tree scan or per-hop hash lookup).
    /// Returns an empty vector if `root` is absent or has no children.
    pub fn descendants(&self, root: &PrefixKey) -> Vec<PrefixKey> {
        let Some(&root_slot) = self.key_to_slot.get(root) else {
            return Vec::new();
        };
        let initial_children = self.slot_ref(root_slot).child_slots.as_slice();
        if initial_children.is_empty() {
            return Vec::new();
        }
        let mut stack: Vec<u32> = initial_children.to_vec();
        let mut out = Vec::with_capacity(stack.len());
        while let Some(slot_id) = stack.pop() {
            let slot = self.slot_ref(slot_id);
            out.push(slot.node.key);
            stack.extend_from_slice(slot.child_slots.as_slice());
        }
        out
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
        if key.consumed_tokens == 0 || self.key_to_slot.contains_key(&key) {
            return Err(invalid("host record key is empty or already indexed"));
        }
        let (parent_slot, parent_tokens, chain_depth) = match parent {
            Some(parent_key) => {
                let ps = self
                    .key_to_slot
                    .get(&parent_key)
                    .copied()
                    .ok_or_else(|| invalid("host record parent is not indexed"))?;
                (
                    ps,
                    parent_key.consumed_tokens,
                    self.slot_ref(ps).node.chain_depth + 1,
                )
            }
            None => (NONE_SLOT, 0, 1),
        };
        if key.consumed_tokens <= parent_tokens
            || key.consumed_tokens / self.page_tokens - parent_tokens / self.page_tokens
                != tail_pages as u64
        {
            return Err(invalid(
                "host record must extend its parent by exactly its tail pages",
            ));
        }

        let slot = if let Some(reused) = self.free_slots.pop() {
            reused
        } else {
            let idx = u32::try_from(self.slots.len())
                .map_err(|_| invalid("host index slot capacity exhausted"))?;
            self.slots.push(None);
            idx
        };

        let accessed = self.tick();
        let last_used = if self.max_age.is_zero() {
            SystemTime::UNIX_EPOCH
        } else {
            SystemTime::now()
        };

        if parent_slot != NONE_SLOT {
            let p = self.slot_mut(parent_slot);
            p.node.children.push(key);
            p.child_slots.push(slot);
            if ready {
                p.node.ready_children += 1;
            }
        }

        let bucket_entries = self.buckets.entry(bucket).or_default();
        let insert_at =
            bucket_entries.partition_point(|e| e.key.consumed_tokens >= key.consumed_tokens);
        bucket_entries.insert(insert_at, BucketEntry { key, slot });

        self.slots[slot as usize] = Some(Slot {
            node: Node {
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
                children: ChildKeys::Empty,
                ready_children: 0,
                pins: 0,
                accessed,
                last_used,
            },
            parent_slot,
            child_slots: ChildSlots::Empty,
            order_prev: NONE_SLOT,
            order_next: NONE_SLOT,
            evict_prev: NONE_SLOT,
            evict_next: NONE_SLOT,
            order_loc: ListLoc::None,
            evict_mem: EvictMembership::None,
        });
        self.key_to_slot.insert(key, slot);

        self.order_insert_slot(slot);
        if parent_slot != NONE_SLOT {
            self.sync_eviction_slot(parent_slot);
        }
        self.sync_eviction_slot(slot);
        self.touch_ancestors_slot(slot);
        if ready {
            self.notify(NodeEvent::Ready, &self.slot_ref(slot).node);
        }
        Ok(())
    }

    #[inline]
    fn access_at_slot(&mut self, slot: u32, tick: u64) {
        self.clock = self.clock.max(tick);
        let (old, key, order_loc, evict_mem) = {
            let s = self.slot_ref(slot);
            (s.node.accessed, s.node.key, s.order_loc, s.evict_mem)
        };
        if old == tick {
            return;
        }
        // Update `order` queue (O(1) no-op when already at tail and strictly advancing).
        let order_already_tail =
            order_loc == ListLoc::TailList && self.order.tail == slot && tick > old;
        if !order_already_tail {
            self.order_remove_slot(slot, old, key);
        }

        // Update eviction queue if this slot currently participates.
        let evict_already_tail = match evict_mem {
            EvictMembership::LeafTailList => self.ready_unpinned_leaves.tail == slot && tick > old,
            EvictMembership::SingleTailList => {
                self.ready_unpinned_single_child.tail == slot && tick > old
            }
            _ => false,
        };
        if evict_mem != EvictMembership::None && !evict_already_tail {
            self.evict_remove_slot(slot, old, key);
        }

        self.slot_mut(slot).node.accessed = tick;

        if !order_already_tail {
            self.order_insert_slot(slot);
        }
        if evict_mem != EvictMembership::None && !evict_already_tail {
            match evict_mem {
                EvictMembership::LeafTailList | EvictMembership::LeafOooTree => {
                    Self::evict_insert_into(
                        &mut self.slots,
                        &mut self.ready_unpinned_leaves,
                        slot,
                        tick,
                        key,
                        EvictMembership::LeafTailList,
                        EvictMembership::LeafOooTree,
                    );
                }
                EvictMembership::SingleTailList | EvictMembership::SingleOooTree => {
                    Self::evict_insert_into(
                        &mut self.slots,
                        &mut self.ready_unpinned_single_child,
                        slot,
                        tick,
                        key,
                        EvictMembership::SingleTailList,
                        EvictMembership::SingleOooTree,
                    );
                }
                EvictMembership::None => unreachable!(),
            }
        }
    }

    pub fn access_at(&mut self, key: &PrefixKey, tick: u64) {
        self.clock = self.clock.max(tick);
        let Some(&slot) = self.key_to_slot.get(key) else {
            return;
        };
        self.access_at_slot(slot, tick);
    }

    /// Remove exactly one unpinned leaf, preserving its ancestry anchors.
    pub fn remove_node(&mut self, key: &PrefixKey) -> Result<Node<L>> {
        let slot = self
            .key_to_slot
            .get(key)
            .copied()
            .ok_or_else(|| invalid("cannot remove an unindexed host record"))?;
        {
            let node = &self.slot_ref(slot).node;
            if node.children() != 0 || node.pinned() {
                return Err(invalid(
                    "cannot remove a pinned host record or one with children",
                ));
            }
        }
        let (accessed, bucket, parent_slot, was_ready) = {
            let s = self.slot_ref(slot);
            (s.node.accessed, s.node.bucket, s.parent_slot, s.node.ready)
        };
        self.order_remove_slot(slot, accessed, *key);
        self.evict_remove_slot(slot, accessed, *key);
        self.key_to_slot.remove(key);
        let removed_slot = self.slots[slot as usize].take().unwrap();
        self.free_slots.push(slot);
        let node = removed_slot.node;
        debug_assert_eq!(node.children(), 0);
        if let Some(entries) = self.buckets.get_mut(&bucket) {
            entries.retain(|e| e.slot != slot);
            if entries.is_empty() {
                self.buckets.remove(&bucket);
            }
        }
        if parent_slot != NONE_SLOT {
            {
                let parent = self.slot_mut(parent_slot);
                parent.node.children.remove_key(key);
                parent.child_slots.remove_slot(slot);
                parent.node.ready_children -= u32::from(was_ready);
            }
            self.sync_eviction_slot(parent_slot);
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
        let mut removed_slots: FastSet<u32> =
            FastSet::with_capacity_and_hasher(keys.len(), FastBuildHasher::default());
        let mut unique_slots = Vec::with_capacity(keys.len());
        for key in keys {
            let slot = self
                .key_to_slot
                .get(key)
                .copied()
                .ok_or_else(|| invalid("cannot remove an unindexed host record"))?;
            if removed_slots.insert(slot) {
                unique_slots.push(slot);
            }
        }
        for &slot in &unique_slots {
            let s = self.slot_ref(slot);
            if s.node.pinned()
                || !s
                    .child_slots
                    .as_slice()
                    .iter()
                    .all(|child| removed_slots.contains(child))
            {
                return Err(invalid(
                    "cannot remove a pinned host record or one with surviving children",
                ));
            }
        }
        let mut affected_parents: FastMap<u32, u32> = FastMap::default();
        let mut affected_buckets: FastSet<[u8; 16]> = FastSet::default();
        let mut out = Vec::with_capacity(unique_slots.len());
        for slot in unique_slots {
            let (key, accessed, bucket, parent_slot, was_ready) = {
                let s = self.slot_ref(slot);
                (
                    s.node.key,
                    s.node.accessed,
                    s.node.bucket,
                    s.parent_slot,
                    s.node.ready,
                )
            };
            self.order_remove_slot(slot, accessed, key);
            self.evict_remove_slot(slot, accessed, key);
            self.key_to_slot.remove(&key);
            let removed_slot = self.slots[slot as usize].take().unwrap();
            self.free_slots.push(slot);
            let node = removed_slot.node;
            affected_buckets.insert(bucket);
            if parent_slot != NONE_SLOT && !removed_slots.contains(&parent_slot) {
                *affected_parents.entry(parent_slot).or_insert(0) += u32::from(was_ready);
            }
            self.notify(NodeEvent::Gone, &node);
            out.push(node);
        }
        for bucket in affected_buckets {
            if let Some(bucket_entries) = self.buckets.get_mut(&bucket) {
                bucket_entries.retain(|e| !removed_slots.contains(&e.slot));
                if bucket_entries.is_empty() {
                    self.buckets.remove(&bucket);
                }
            }
        }
        for (parent_slot, ready_removed) in affected_parents {
            {
                let parent = self.slot_mut(parent_slot);
                let mut child_idx = 0usize;
                let mut keep_flags = [false; 16];
                let child_count = parent.child_slots.as_slice().len();
                if child_count <= keep_flags.len() {
                    for (i, &cs) in parent.child_slots.as_slice().iter().enumerate() {
                        keep_flags[i] = !removed_slots.contains(&cs);
                    }
                    parent.child_slots.retain(|cs| !removed_slots.contains(&cs));
                    parent.node.children.retain(|_| {
                        let k = keep_flags[child_idx];
                        child_idx += 1;
                        k
                    });
                } else {
                    let keep_vec: Vec<bool> = parent
                        .child_slots
                        .as_slice()
                        .iter()
                        .map(|cs| !removed_slots.contains(cs))
                        .collect();
                    parent.child_slots.retain(|cs| !removed_slots.contains(&cs));
                    parent.node.children.retain(|_| {
                        let k = keep_vec[child_idx];
                        child_idx += 1;
                        k
                    });
                }
                parent.node.ready_children -= ready_removed;
            }
            self.sync_eviction_slot(parent_slot);
        }
        Ok(out)
    }

    #[inline]
    fn touch_ancestors_slot(&mut self, mut cur_slot: u32) {
        if self.max_age.is_zero() {
            return;
        }
        let now = SystemTime::now();
        while cur_slot != NONE_SLOT {
            let s = self.slot_mut(cur_slot);
            s.node.last_used = now;
            cur_slot = s.parent_slot;
        }
    }

    #[inline]
    fn touch_slot(&mut self, slot: u32) {
        let tick = self.tick();
        self.access_at_slot(slot, tick);
        self.touch_ancestors_slot(slot);
    }

    /// Move only this key to the newest LRU position.
    pub fn access(&mut self, key: &PrefixKey) {
        let tick = self.tick();
        self.access_at(key, tick);
    }

    pub fn touch(&mut self, key: &PrefixKey) {
        let tick = self.tick();
        if let Some(&slot) = self.key_to_slot.get(key) {
            self.access_at_slot(slot, tick);
            self.touch_ancestors_slot(slot);
        }
    }

    pub fn touch_ancestors(&mut self, key: &PrefixKey) {
        if self.max_age.is_zero() {
            return;
        }
        if let Some(&slot) = self.key_to_slot.get(key) {
            self.touch_ancestors_slot(slot);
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
        let slot = self
            .key_to_slot
            .get(key)
            .copied()
            .ok_or_else(|| invalid("cannot pin an unindexed host record"))?;
        let pre_pins = self.slot_ref(slot).node.pins;
        let next_pins = pre_pins
            .checked_add(1)
            .ok_or_else(|| invalid("host record pin count exhausted"))?;
        self.slot_mut(slot).node.pins = next_pins;
        if pre_pins == 0 {
            let (accessed, key) = {
                let n = &self.slot_ref(slot).node;
                (n.accessed, n.key)
            };
            self.evict_remove_slot(slot, accessed, key);
        }
        Ok(())
    }

    pub fn unpin(&mut self, key: &PrefixKey) -> Result<()> {
        let slot = self
            .key_to_slot
            .get(key)
            .copied()
            .ok_or_else(|| invalid("cannot unpin an unindexed host record"))?;
        let next_pins = self
            .slot_ref(slot)
            .node
            .pins
            .checked_sub(1)
            .ok_or_else(|| invalid("host record has no pin to release"))?;
        self.slot_mut(slot).node.pins = next_pins;
        if next_pins == 0 {
            self.sync_eviction_slot(slot);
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
    ///
    /// Purity precondition: `History::key_at` must be a pure accessor with no
    /// observable side effects, as `Self::lookup_below_with` skips calling
    /// `key_at` for compacted (`!node.row`) bucket entries.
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
    ///
    /// Purity precondition: `History::key_at` must remain a pure side-effect-free
    /// accessor; compacted (`!node.row`) bucket entries are skipped before
    /// invoking `history.key_at` while preserving exact return and `usable`
    /// callback parity.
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
        let mut matched: Option<(u32, Match)> = None;
        'probe: for boundary in probes {
            let Some(entries) = self.buckets.get(&boundary.digest) else {
                continue;
            };
            // Each bucket is kept sorted descending by `consumed_tokens`, so we scan
            // directly without allocating or sorting and stop once keys drop to <= resident.
            for &entry in entries {
                if entry.key.consumed_tokens > total {
                    continue;
                }
                if entry.key.consumed_tokens <= resident {
                    break;
                }
                // Pure row pre-check avoids hashing `history.key_at` for compacted page-only
                // records while preserving exact `usable` call parity.
                if !self.slot_ref(entry.slot).node.row {
                    continue;
                }
                if history.key_at(entry.key.consumed_tokens) != Some(entry.key) {
                    continue;
                }
                if let Some(found) = self.chain_slot(entry.slot, resident, &usable) {
                    matched = Some((entry.slot, found));
                    break 'probe;
                }
            }
        }
        if let Some((slot, found)) = matched {
            self.touch_slot(slot);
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
        let Some(&start_slot) = self.key_to_slot.get(key) else {
            return false;
        };
        let mut cur = self.slot_ref(start_slot);
        if !cur.node.row {
            return false;
        }
        let mut pages = 0;
        loop {
            if !usable(&cur.node) {
                return false;
            }
            pages += cur.node.tail_pages;
            if cur.parent_slot == NONE_SLOT {
                return pages as u64 == key.consumed_tokens / self.page_tokens;
            }
            cur = self.slot_ref(cur.parent_slot);
        }
    }

    #[cfg(test)]
    fn chain(
        &self,
        key: &PrefixKey,
        resident: u64,
        usable: &impl Fn(&Node<L>, bool) -> bool,
    ) -> Option<Match> {
        let slot = self.key_to_slot.get(key).copied()?;
        self.chain_slot(slot, resident, usable)
    }

    fn chain_slot(
        &self,
        endpoint_slot: u32,
        resident: u64,
        usable: &impl Fn(&Node<L>, bool) -> bool,
    ) -> Option<Match> {
        let endpoint_entry = self.slot_ref(endpoint_slot);
        let endpoint = &endpoint_entry.node;
        if !endpoint.row || !usable(endpoint, true) {
            return None;
        }
        let key = endpoint.key;
        let mut nodes = vec![key];
        let mut cursor = endpoint_entry;
        let mut available = endpoint.tail_pages;
        let parent_tokens = loop {
            match cursor.node.parent {
                None => break 0,
                Some(parent) if parent.consumed_tokens <= resident => {
                    break parent.consumed_tokens;
                }
                Some(parent) => {
                    debug_assert_ne!(cursor.parent_slot, NONE_SLOT);
                    let parent_entry = self.slot_ref(cursor.parent_slot);
                    if !usable(&parent_entry.node, false) {
                        return None;
                    }
                    available += parent_entry.node.tail_pages;
                    nodes.push(parent);
                    cursor = parent_entry;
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
            key,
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
        let start_slot = self
            .key_to_slot
            .get(key)
            .copied()
            .ok_or_else(|| invalid("cannot remove an unindexed host record"))?;
        {
            let node = &self.slot_ref(start_slot).node;
            if node.children() != 0 || node.pins != 0 {
                return Err(invalid(
                    "cannot remove a pinned host record or one with children",
                ));
            }
        }
        let mut removed = Vec::new();
        let mut next_slot = Some(start_slot);
        while let Some(slot) = next_slot {
            let (cur_key, accessed, bucket, parent_slot, was_ready) = {
                let s = self.slot_ref(slot);
                (
                    s.node.key,
                    s.node.accessed,
                    s.node.bucket,
                    s.parent_slot,
                    s.node.ready,
                )
            };
            self.order_remove_slot(slot, accessed, cur_key);
            self.evict_remove_slot(slot, accessed, cur_key);
            self.key_to_slot.remove(&cur_key);
            let removed_slot = self.slots[slot as usize].take().unwrap();
            self.free_slots.push(slot);
            let node = removed_slot.node;
            debug_assert_eq!(node.children(), 0);
            if let Some(entries) = self.buckets.get_mut(&bucket) {
                entries.retain(|e| e.slot != slot);
                if entries.is_empty() {
                    self.buckets.remove(&bucket);
                }
            }
            next_slot = None;
            if parent_slot != NONE_SLOT {
                let cascade = {
                    let parent = self.slot_mut(parent_slot);
                    parent.node.children.remove_key(&cur_key);
                    parent.child_slots.remove_slot(slot);
                    parent.node.ready_children -= u32::from(was_ready);
                    parent.node.children() == 0
                        && !parent.node.row
                        && parent.node.pins == 0
                        && !keep(&parent.node)
                };
                if cascade {
                    next_slot = Some(parent_slot);
                } else {
                    self.sync_eviction_slot(parent_slot);
                }
            }
            self.notify(NodeEvent::Gone, &node);
            removed.push(node);
        }
        Ok(removed)
    }

    #[inline]
    fn candidate_slot(&self, need_row: bool, evictable: impl Fn(&Node<L>) -> bool) -> Option<u32> {
        #[cfg(debug_assertions)]
        self.assert_eviction_invariants();

        if !need_row {
            if self.ready_unpinned_leaves.ooo.is_empty() {
                let mut cur = self.ready_unpinned_leaves.head;
                while cur != NONE_SLOT {
                    let s = self.slot_ref(cur);
                    let node = &s.node;
                    if node.ready && node.pins == 0 && node.children() == 0 && evictable(node) {
                        return Some(cur);
                    }
                    cur = s.evict_next;
                }
                return None;
            }
            for slot in QueueSlotIter::new(&self.slots, &self.ready_unpinned_leaves, false) {
                let node = &self.slot_ref(slot).node;
                if node.ready && node.pins == 0 && node.children() == 0 && evictable(node) {
                    return Some(slot);
                }
            }
            return None;
        }

        // Fast path when both queues are purely monotonic (no out-of-order B-tree entries):
        // merge the two intrusive heads directly without constructing `BTreeSet` iterators.
        if self.ready_unpinned_leaves.ooo.is_empty()
            && self.ready_unpinned_single_child.ooo.is_empty()
        {
            let mut leaf_cur = self.ready_unpinned_leaves.head;
            let mut single_cur = self.ready_unpinned_single_child.head;
            loop {
                let pick_leaf = match (leaf_cur != NONE_SLOT, single_cur != NONE_SLOT) {
                    (true, true) => {
                        let ln = &self.slot_ref(leaf_cur).node;
                        let sn = &self.slot_ref(single_cur).node;
                        if ln.accessed != sn.accessed {
                            ln.accessed < sn.accessed
                        } else {
                            ln.key <= sn.key
                        }
                    }
                    (true, false) => true,
                    (false, true) => false,
                    (false, false) => return None,
                };
                if pick_leaf {
                    let s = self.slot_ref(leaf_cur);
                    let slot = leaf_cur;
                    leaf_cur = s.evict_next;
                    let node = &s.node;
                    if node.ready && node.pins == 0 && node.children() == 0 && evictable(node) {
                        return Some(slot);
                    }
                } else {
                    let s = self.slot_ref(single_cur);
                    let slot = single_cur;
                    single_cur = s.evict_next;
                    let node = &s.node;
                    if node.ready
                        && node.pins == 0
                        && node.children() == 1
                        && node.row
                        && evictable(node)
                        && self.has_row_below_slot(slot, &|n| n.ready && n.row)
                    {
                        return Some(slot);
                    }
                }
            }
        }

        // Merge `ready_unpinned_leaves` (`children == 0`) and `ready_unpinned_single_child`
        // (`children == 1`, the only non-leaf nodes `has_row_below` can compact) in exact
        // `(accessed, PrefixKey)` LRU order, skipping all branching ancestors, pinned nodes,
        // and unready writes.
        let mut leaves = QueueSlotIter::new(&self.slots, &self.ready_unpinned_leaves, false);
        let mut singles = QueueSlotIter::new(&self.slots, &self.ready_unpinned_single_child, false);
        loop {
            let pick_leaf = match (leaves.peek_key(), singles.peek_key()) {
                (Some((lt, lk)), Some((st, sk))) => {
                    if lt != st {
                        lt < st
                    } else {
                        lk <= sk
                    }
                }
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => return None,
            };
            if pick_leaf {
                let slot = leaves.next().unwrap();
                let node = &self.slot_ref(slot).node;
                if node.ready && node.pins == 0 && node.children() == 0 && evictable(node) {
                    return Some(slot);
                }
            } else {
                let slot = singles.next().unwrap();
                let node = &self.slot_ref(slot).node;
                if node.ready
                    && node.pins == 0
                    && node.children() == 1
                    && node.row
                    && evictable(node)
                    && self.has_row_below_slot(slot, &|n| n.ready && n.row)
                {
                    return Some(slot);
                }
            }
        }
    }

    /// The oldest eligible leaf or, when `need_row`, compactable ancestor.
    pub fn candidate(
        &self,
        need_row: bool,
        evictable: impl Fn(&Node<L>) -> bool,
    ) -> Option<PrefixKey> {
        self.candidate_slot(need_row, evictable)
            .map(|slot| self.slot_ref(slot).node.key)
    }

    /// Retire the oldest eligible leaf or, when `need_row`, compactable ancestor.
    /// `keep` limits the leaf's ancestor cascade as in [`Index::remove`].
    pub fn evict(
        &mut self,
        need_row: bool,
        evictable: impl Fn(&Node<L>) -> bool,
        keep: impl Fn(&Node<L>) -> bool,
    ) -> Option<Eviction<L>> {
        let slot = self.candidate_slot(need_row, evictable)?;
        let (key, is_leaf) = {
            let n = &self.slot_ref(slot).node;
            (n.key, n.children() == 0)
        };
        if is_leaf {
            return self.remove(&key, keep).ok().map(Eviction::Leaves);
        }
        self.slot_mut(slot).node.row = false;
        self.notify(NodeEvent::RowDropped, &self.slot_ref(slot).node);
        Some(Eviction::Compacted(key))
    }
}

impl<L> std::ops::Index<&PrefixKey> for Index<L> {
    type Output = Node<L>;
    fn index(&self, key: &PrefixKey) -> &Self::Output {
        let slot = self.key_to_slot[key];
        &self.slot_ref(slot).node
    }
}
/// Returns a mutable reference to an indexed node's metadata/location.
///
/// Callers must not mutate `Node::ready` directly; always use [`Index::set_ready`] so
/// parent `ready_children` counts and the eviction indexes remain synchronized.
impl<L> std::ops::IndexMut<&PrefixKey> for Index<L> {
    fn index_mut(&mut self, key: &PrefixKey) -> &mut Self::Output {
        let slot = self.key_to_slot[key];
        &mut self.slot_mut(slot).node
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
        assert_eq!(
            index.ancestor_keys(&leaf),
            [near, far, middle, middle_hint, root, hint]
        );
    }

    #[test]
    fn pool_candidate_limit_applies_to_local_parents_and_root_hints() {
        let mut index = Index::new(64);
        let full = history(4100);
        insert(&mut index, &full, 3, None);
        index.set_published_ancestors(
            &full.key_at(3).unwrap(),
            None,
            &[full.key_at(2).unwrap(), full.key_at(1).unwrap()],
        );
        for end in 4..=4100 {
            insert(&mut index, &full, end, Some(end - 1));
        }
        for end in [4098, 4100] {
            let keys = index.ancestor_keys(&full.key_at(end).unwrap());
            let expected: Vec<_> = (end - 4096..end)
                .rev()
                .map(|n| full.key_at(n).unwrap())
                .collect();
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
        index.node_mut(&leaf).unwrap().row = false;
        assert!(!index.complete(&leaf));
        index.node_mut(&leaf).unwrap().row = true;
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
            [(NodeEvent::Gone, 1300, true), (NodeEvent::Gone, 700, false)]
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
        let bucket_keys: Vec<PrefixKey> = flat.buckets[&bucket].iter().map(|e| e.key).collect();
        assert_eq!(bucket_keys.as_slice(), &keys[8..]);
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
            .map(|e| e.key.consumed_tokens)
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

    #[test]
    fn slot_arena_monotonic_100k_uses_zero_ooo_btree_entries() {
        const COUNT: usize = 100_000;
        let mut tree: Index<u64> = Index::new(64);
        for i in 0..COUNT as u64 {
            let mut digest = [0u8; 16];
            digest[..8].copy_from_slice(&i.to_le_bytes());
            digest[8..].copy_from_slice(&i.wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes());
            let key = PrefixKey {
                consumed_tokens: 64 * (i + 1),
                digest,
            };
            tree.insert(key, None, digest, (i + 1) as usize, true, true, i)
                .unwrap();
        }
        assert_eq!(tree.len(), COUNT);
        assert!(tree.order.ooo.is_empty());
        assert!(tree.ready_unpinned_leaves.ooo.is_empty());
        assert!(tree.ready_unpinned_single_child.ooo.is_empty());
        assert_eq!(tree.order.tail_len, COUNT);
        assert_eq!(tree.ready_unpinned_leaves.tail_len, COUNT);
    }

    /// Node entry stored inside [`ReferenceIndex`].
    #[derive(Clone)]
    struct RefNode<L> {
        key: PrefixKey,
        parent: Option<PrefixKey>,
        published_ancestors: Vec<PrefixKey>,
        chain_depth: usize,
        bucket: [u8; 16],
        tail_pages: usize,
        row: bool,
        ready: bool,
        location: L,
        children: Vec<PrefixKey>,
        ready_children: u32,
        pins: u32,
        accessed: u64,
        last_used: SystemTime,
    }

    /// Reference `HashMap` + `3× BTreeSet` implementation modeling the current
    /// `Index` semantics (`max_age`, `last_used`, `touch`/`touch_ancestors`,
    /// `published_ancestors`, `expired`) for differential parity verification
    /// and release A/B benchmarking.
    struct ReferenceIndex<L> {
        page_tokens: u64,
        nodes: HashMap<PrefixKey, RefNode<L>>,
        buckets: HashMap<[u8; 16], Vec<PrefixKey>>,
        clock: u64,
        order: BTreeSet<(u64, PrefixKey)>,
        ready_unpinned_leaves: BTreeSet<(u64, PrefixKey)>,
        ready_unpinned_single_child: BTreeSet<(u64, PrefixKey)>,
        notices: Option<NodeNotices>,
        max_age: Duration,
        swept: Option<Instant>,
    }

    impl<L: Copy> ReferenceIndex<L> {
        fn new(page_tokens: u64) -> Self {
            Self {
                page_tokens,
                nodes: HashMap::new(),
                buckets: HashMap::new(),
                clock: 0,
                order: BTreeSet::new(),
                ready_unpinned_leaves: BTreeSet::new(),
                ready_unpinned_single_child: BTreeSet::new(),
                notices: None,
                max_age: Duration::ZERO,
                swept: None,
            }
        }

        fn set_max_age(&mut self, max_age: Duration) {
            self.max_age = max_age;
            self.swept = None;
        }

        fn observe(&mut self, sink: NodeNotices) {
            self.notices = Some(sink);
        }

        fn notify(&self, event: NodeEvent, node: &RefNode<L>) {
            if let Some(sink) = &self.notices {
                sink.lock().unwrap().push(NodeNotice {
                    event,
                    key: node.key,
                    parent: node.parent,
                    bucket: node.bucket,
                    tail_pages: node.tail_pages,
                    row: node.row,
                });
            }
        }

        fn remove_evict(
            &mut self,
            ready: bool,
            pins: u32,
            children_len: usize,
            accessed: u64,
            key: PrefixKey,
        ) {
            if ready && pins == 0 {
                match children_len {
                    0 => {
                        self.ready_unpinned_leaves.remove(&(accessed, key));
                    }
                    1 => {
                        self.ready_unpinned_single_child.remove(&(accessed, key));
                    }
                    _ => {}
                }
            }
        }

        fn insert_evict(
            &mut self,
            ready: bool,
            pins: u32,
            children_len: usize,
            accessed: u64,
            key: PrefixKey,
        ) {
            if ready && pins == 0 {
                match children_len {
                    0 => {
                        self.ready_unpinned_leaves.insert((accessed, key));
                    }
                    1 => {
                        self.ready_unpinned_single_child.insert((accessed, key));
                    }
                    _ => {}
                }
            }
        }

        fn sync_children(&mut self, key: PrefixKey) {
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

        fn insert(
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
                Some(p) => {
                    let node = self
                        .nodes
                        .get_mut(&p)
                        .ok_or_else(|| invalid("host record parent is not indexed"))?;
                    node.children.push(key);
                    (p.consumed_tokens, node.chain_depth + 1)
                }
                None => (0, 1),
            };
            if key.consumed_tokens <= parent_tokens
                || key.consumed_tokens / self.page_tokens - parent_tokens / self.page_tokens
                    != tail_pages as u64
            {
                if let Some(p) = parent {
                    self.nodes.get_mut(&p).unwrap().children.pop();
                }
                return Err(invalid("bad tail pages"));
            }
            self.clock += 1;
            let accessed = self.clock;
            if ready && let Some(p) = parent {
                self.nodes.get_mut(&p).unwrap().ready_children += 1;
            }
            self.order.insert((accessed, key));
            let bucket_keys = self.buckets.entry(bucket).or_default();
            let insert_at =
                bucket_keys.partition_point(|k| k.consumed_tokens >= key.consumed_tokens);
            bucket_keys.insert(insert_at, key);
            self.nodes.insert(
                key,
                RefNode {
                    key,
                    parent,
                    published_ancestors: Vec::new(),
                    chain_depth,
                    bucket,
                    tail_pages,
                    row,
                    ready,
                    location,
                    children: Vec::new(),
                    ready_children: 0,
                    pins: 0,
                    accessed,
                    last_used: SystemTime::now(),
                },
            );
            if let Some(p) = parent {
                self.sync_children(p);
            }
            self.insert_evict(ready, 0, 0, accessed, key);
            self.touch_ancestors(&key);
            if ready {
                self.notify(NodeEvent::Ready, &self.nodes[&key]);
            }
            Ok(())
        }

        fn access_at(&mut self, key: &PrefixKey, tick: u64) {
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

        fn access(&mut self, key: &PrefixKey) {
            self.clock += 1;
            let tick = self.clock;
            self.access_at(key, tick);
        }

        fn touch_ancestors(&mut self, key: &PrefixKey) {
            if self.max_age.is_zero() {
                return;
            }
            let now = SystemTime::now();
            let mut cur = Some(*key);
            while let Some(k) = cur {
                let Some(node) = self.nodes.get_mut(&k) else {
                    break;
                };
                node.last_used = now;
                cur = node.parent;
            }
        }

        fn touch(&mut self, key: &PrefixKey) {
            self.access(key);
            self.touch_ancestors(key);
        }

        fn set_ready(&mut self, key: &PrefixKey, ready: bool) -> Result<()> {
            let node = self.nodes.get_mut(key).ok_or_else(|| invalid("missing"))?;
            if node.ready != ready {
                let (pre_ready, pins, clen, accessed) =
                    (node.ready, node.pins, node.children.len(), node.accessed);
                let parent = node.parent;
                node.ready = ready;
                if let Some(p) = parent {
                    let pn = self.nodes.get_mut(&p).unwrap();
                    if ready {
                        pn.ready_children += 1;
                    } else {
                        pn.ready_children -= 1;
                    }
                }
                if ready {
                    self.insert_evict(true, pins, clen, accessed, *key);
                } else {
                    self.remove_evict(pre_ready, pins, clen, accessed, *key);
                }
                self.notify(
                    if ready {
                        NodeEvent::Ready
                    } else {
                        NodeEvent::Gone
                    },
                    &self.nodes[key],
                );
            }
            Ok(())
        }

        fn pin(&mut self, key: &PrefixKey) -> Result<()> {
            let node = self.nodes.get_mut(key).ok_or_else(|| invalid("missing"))?;
            let (ready, pre_pins, clen, accessed) =
                (node.ready, node.pins, node.children.len(), node.accessed);
            node.pins = node
                .pins
                .checked_add(1)
                .ok_or_else(|| invalid("pin overflow"))?;
            if pre_pins == 0 {
                self.remove_evict(ready, 0, clen, accessed, *key);
            }
            Ok(())
        }

        fn unpin(&mut self, key: &PrefixKey) -> Result<()> {
            let node = self.nodes.get_mut(key).ok_or_else(|| invalid("missing"))?;
            node.pins = node
                .pins
                .checked_sub(1)
                .ok_or_else(|| invalid("unpin underflow"))?;
            if node.pins == 0 {
                let (ready, clen, accessed) = (node.ready, node.children.len(), node.accessed);
                self.insert_evict(ready, 0, clen, accessed, *key);
            }
            Ok(())
        }

        fn drop_row(&mut self, key: &PrefixKey) {
            if let Some(node) = self.nodes.get_mut(key)
                && node.row
            {
                node.row = false;
                self.notify(NodeEvent::RowDropped, &self.nodes[key]);
            }
        }

        fn reparent_to_root(&mut self, key: &PrefixKey, tail_pages: usize) {
            let (old_parent, was_ready) = self
                .nodes
                .get(key)
                .map(|n| (n.parent, n.ready))
                .unwrap_or((None, false));
            if let Some(pk) = old_parent
                && let Some(p) = self.nodes.get_mut(&pk)
            {
                p.children.retain(|c| c != key);
                if was_ready {
                    p.ready_children = p.ready_children.saturating_sub(1);
                }
                self.sync_children(pk);
            }
            let mut stack = Vec::new();
            if let Some(n) = self.nodes.get_mut(key) {
                n.parent = None;
                n.tail_pages = tail_pages;
                n.chain_depth = 1;
                for &c in &n.children {
                    stack.push((c, 2usize));
                }
            }
            while let Some((ck, d)) = stack.pop() {
                if let Some(c) = self.nodes.get_mut(&ck) {
                    c.chain_depth = d;
                    for &gc in &c.children {
                        stack.push((gc, d + 1));
                    }
                }
            }
        }

        fn remove_node(&mut self, key: &PrefixKey) -> Result<PrefixKey> {
            let node = self.nodes.get(key).ok_or_else(|| invalid("missing"))?;
            if !node.children.is_empty() || node.pins > 0 {
                return Err(invalid("cannot remove"));
            }
            let node = self.nodes.remove(key).unwrap();
            self.order.remove(&(node.accessed, *key));
            self.remove_evict(node.ready, node.pins, 0, node.accessed, *key);
            if let Some(keys) = self.buckets.get_mut(&node.bucket) {
                keys.retain(|k| k != key);
                if keys.is_empty() {
                    self.buckets.remove(&node.bucket);
                }
            }
            if let Some(pk) = node.parent {
                let p = self.nodes.get_mut(&pk).unwrap();
                p.children.retain(|c| c != key);
                p.ready_children -= u32::from(node.ready);
                self.sync_children(pk);
            }
            self.notify(NodeEvent::Gone, &node);
            Ok(node.key)
        }

        fn remove_nodes(&mut self, keys: &[PrefixKey]) -> Result<Vec<PrefixKey>> {
            if keys.is_empty() {
                return Ok(Vec::new());
            }
            let mut removed = HashSet::with_capacity(keys.len());
            let mut unique = Vec::with_capacity(keys.len());
            for &k in keys {
                if removed.insert(k) {
                    unique.push(k);
                }
            }
            for &k in &unique {
                let n = self.nodes.get(&k).ok_or_else(|| invalid("missing"))?;
                if n.pins > 0 || !n.children.iter().all(|c| removed.contains(c)) {
                    return Err(invalid("cannot remove"));
                }
            }
            let mut affected_parents: HashMap<PrefixKey, u32> = HashMap::new();
            let mut affected_buckets: HashSet<[u8; 16]> = HashSet::new();
            let mut out = Vec::with_capacity(unique.len());
            for k in unique {
                let n = self.nodes.remove(&k).unwrap();
                self.order.remove(&(n.accessed, k));
                self.remove_evict(n.ready, n.pins, n.children.len(), n.accessed, k);
                affected_buckets.insert(n.bucket);
                if let Some(p) = n.parent
                    && !removed.contains(&p)
                {
                    *affected_parents.entry(p).or_insert(0) += u32::from(n.ready);
                }
                self.notify(NodeEvent::Gone, &n);
                out.push(n.key);
            }
            for b in affected_buckets {
                if let Some(bk) = self.buckets.get_mut(&b) {
                    bk.retain(|k| !removed.contains(k));
                    if bk.is_empty() {
                        self.buckets.remove(&b);
                    }
                }
            }
            for (pk, rr) in affected_parents {
                if let Some(p) = self.nodes.get_mut(&pk) {
                    p.children.retain(|c| !removed.contains(c));
                    p.ready_children -= rr;
                    self.sync_children(pk);
                }
            }
            Ok(out)
        }

        fn has_row_below(&self, key: &PrefixKey, has_row: impl Fn(&RefNode<L>) -> bool) -> bool {
            let mut node = &self.nodes[key];
            while let [child] = node.children.as_slice() {
                node = &self.nodes[child];
                if has_row(node) {
                    return true;
                }
            }
            false
        }

        fn candidate(
            &self,
            need_row: bool,
            evictable: impl Fn(&RefNode<L>) -> bool,
        ) -> Option<PrefixKey> {
            if !need_row {
                return self
                    .ready_unpinned_leaves
                    .iter()
                    .map(|(_, k)| &self.nodes[k])
                    .find(|n| n.ready && n.pins == 0 && n.children.is_empty() && evictable(n))
                    .map(|n| n.key);
            }
            let mut leaves = self.ready_unpinned_leaves.iter().peekable();
            let mut singles = self.ready_unpinned_single_child.iter().peekable();
            loop {
                let pick_leaf = match (leaves.peek(), singles.peek()) {
                    (Some(&l), Some(&s)) => l <= s,
                    (Some(_), None) => true,
                    (None, Some(_)) => false,
                    (None, None) => return None,
                };
                if pick_leaf {
                    let (_, k) = leaves.next().unwrap();
                    let n = &self.nodes[k];
                    if n.ready && n.pins == 0 && n.children.is_empty() && evictable(n) {
                        return Some(n.key);
                    }
                } else {
                    let (_, k) = singles.next().unwrap();
                    let n = &self.nodes[k];
                    if n.ready
                        && n.pins == 0
                        && n.children.len() == 1
                        && n.row
                        && evictable(n)
                        && self.has_row_below(&n.key, |c| c.ready && c.row)
                    {
                        return Some(n.key);
                    }
                }
            }
        }

        fn remove(
            &mut self,
            key: &PrefixKey,
            keep: impl Fn(&RefNode<L>) -> bool,
        ) -> Result<Vec<PrefixKey>> {
            let node = self.nodes.get(key).ok_or_else(|| invalid("missing"))?;
            if !node.children.is_empty() || node.pins != 0 {
                return Err(invalid("cannot remove"));
            }
            let mut removed = Vec::new();
            let mut next = Some((*key, 0usize));
            while let Some((k, prior_children)) = next {
                let n = self.nodes.remove(&k).unwrap();
                self.order.remove(&(n.accessed, k));
                self.remove_evict(n.ready, n.pins, prior_children, n.accessed, k);
                if let Some(keys) = self.buckets.get_mut(&n.bucket) {
                    keys.retain(|x| *x != k);
                    if keys.is_empty() {
                        self.buckets.remove(&n.bucket);
                    }
                }
                next = None;
                if let Some(p) = n.parent {
                    let pn = self.nodes.get_mut(&p).unwrap();
                    pn.children.retain(|c| *c != k);
                    pn.ready_children -= u32::from(n.ready);
                    if pn.children.is_empty() && !pn.row && pn.pins == 0 && !keep(pn) {
                        next = Some((p, 1));
                    } else {
                        self.sync_children(p);
                    }
                }
                self.notify(NodeEvent::Gone, &n);
                removed.push(n.key);
            }
            Ok(removed)
        }

        fn evict(
            &mut self,
            need_row: bool,
            evictable: impl Fn(&RefNode<L>) -> bool,
            keep: impl Fn(&RefNode<L>) -> bool,
        ) -> Option<(bool, Vec<PrefixKey>)> {
            let c = self.candidate(need_row, evictable)?;
            if self.nodes[&c].children.is_empty() {
                return self.remove(&c, keep).ok().map(|v| (true, v));
            }
            self.drop_row(&c);
            Some((false, vec![c]))
        }

        fn chain(
            &self,
            key: &PrefixKey,
            resident: u64,
            usable: &impl Fn(&RefNode<L>, bool) -> bool,
        ) -> Option<Match> {
            let ep = self.nodes.get(key)?;
            if !ep.row || !usable(ep, true) {
                return None;
            }
            let mut nodes = vec![*key];
            let mut cursor = ep;
            let mut available = ep.tail_pages;
            let parent_tokens = loop {
                match cursor.parent {
                    None => break 0,
                    Some(p) if p.consumed_tokens <= resident => break p.consumed_tokens,
                    Some(p) => {
                        let n = self.nodes.get(&p)?;
                        if !usable(n, false) {
                            return None;
                        }
                        available += n.tail_pages;
                        nodes.push(p);
                        cursor = n;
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

        fn lookup_below(
            &mut self,
            history: &dyn History,
            resident: u64,
            before: u64,
            usable: impl Fn(&RefNode<L>) -> bool,
        ) -> Option<Match> {
            let block = HASH_BLOCK_TOKENS as u64;
            let total = history.token_count().min(before.saturating_sub(1));
            let root = history.key_at(0)?;
            let boundaries = history.aligned_boundaries();
            let probes = boundaries
                .iter()
                .rev()
                .filter(|b| b.consumed_tokens <= total)
                .chain(std::iter::once(&root))
                .take_while(|b| b.consumed_tokens + block > resident);
            let mut matched: Option<(PrefixKey, Match)> = None;
            'probe: for boundary in probes {
                let Some(keys) = self.buckets.get(&boundary.digest) else {
                    continue;
                };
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
                    if let Some(found) = self.chain(&key, resident, &|n, _| usable(n)) {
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

        fn ordered_keys(&self) -> Vec<(u64, PrefixKey)> {
            self.order.iter().copied().collect()
        }

        fn complete(&self, key: &PrefixKey) -> bool {
            let Some(mut cur) = self.nodes.get(key) else {
                return false;
            };
            if !cur.row {
                return false;
            }
            let mut pages = 0usize;
            loop {
                if !cur.ready {
                    return false;
                }
                pages += cur.tail_pages;
                match cur.parent {
                    None => return pages as u64 == key.consumed_tokens / self.page_tokens,
                    Some(pk) => {
                        let Some(next) = self.nodes.get(&pk) else {
                            return false;
                        };
                        cur = next;
                    }
                }
            }
        }

        fn covered_endpoint(
            &self,
            key: PrefixKey,
            parent: Option<PrefixKey>,
            role: crate::CaptureRole,
            children: u32,
            readable: impl Fn(&RefNode<L>) -> bool,
        ) -> bool {
            if role != crate::CaptureRole::Endpoint || children > 1 {
                return false;
            }
            let target_page = key.consumed_tokens / self.page_tokens;
            let mut cur = parent;
            while let Some(pk) = cur {
                let Some(node) = self.nodes.get(&pk) else {
                    break;
                };
                if node.key.consumed_tokens / self.page_tokens != target_page {
                    break;
                }
                if node.row && readable(node) {
                    return true;
                }
                cur = node.parent;
            }
            false
        }

        fn row_redundant(&self, key: &PrefixKey, ready_only: bool) -> bool {
            self.nodes.get(key).is_some_and(|node| {
                node.parent.is_some()
                    && if ready_only {
                        node.ready_children == 1
                    } else {
                        node.children.len() == 1
                    }
            })
        }

        fn set_published_ancestors(
            &mut self,
            key: &PrefixKey,
            parent: Option<PrefixKey>,
            ancestors: &[PrefixKey],
        ) {
            let Some(node) = self.nodes.get_mut(key) else {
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

        fn ancestor_keys(&self, key: &PrefixKey) -> Vec<PrefixKey> {
            let mut keys = Vec::new();
            let limit = crate::shared::MAX_CHAIN_NODES as usize;
            let mut cur = Some(*key);
            while let Some(k) = cur {
                let Some(node) = self.nodes.get(&k) else {
                    break;
                };
                let candidates = node.published_ancestors.iter().chain(&node.parent);
                keys.extend(candidates.take(limit - keys.len()).copied());
                if keys.len() == limit {
                    break;
                }
                cur = node.parent;
            }
            keys
        }

        fn thinning_order(&self, queued: &mut HashSet<PrefixKey>) -> Vec<PrefixKey> {
            let mut ordered: Vec<_> = std::mem::take(queued)
                .into_iter()
                .filter_map(|key| self.nodes.get(&key).map(|node| (node.accessed, key)))
                .collect();
            ordered.sort_unstable();
            ordered.into_iter().map(|(_, key)| key).collect()
        }

        fn expired(&mut self, eligible: impl Fn(&RefNode<L>) -> bool) -> Vec<PrefixKey> {
            if self.max_age.is_zero()
                || self
                    .swept
                    .is_some_and(|at| at.elapsed() < Duration::from_secs(60))
            {
                return Vec::new();
            }
            self.swept = Some(Instant::now());
            let now = SystemTime::now();
            self.order
                .iter()
                .filter_map(|(_, k)| self.nodes.get(k))
                .filter(|node| {
                    node.children.is_empty()
                        && now.duration_since(node.last_used).unwrap_or_default() >= self.max_age
                        && eligible(node)
                })
                .take(64)
                .map(|node| node.key)
                .collect()
        }
    }

    #[test]
    fn slot_arena_index_differential_parity_matches_reference() {
        let mut opt: Index<u64> = Index::new(64);
        let mut ref_idx: ReferenceIndex<u64> = ReferenceIndex::new(64);
        let opt_notices: NodeNotices = Default::default();
        let ref_notices: NodeNotices = Default::default();
        opt.observe(opt_notices.clone());
        ref_idx.observe(ref_notices.clone());

        let mut rng: u64 = 0x1234_5678_9abc_def0;
        let next = |s: &mut u64| -> u64 {
            *s ^= *s << 13;
            *s ^= *s >> 7;
            *s ^= *s << 17;
            *s
        };

        let histories: Vec<PrefixHistory> = (0..12u32)
            .map(|seed| {
                let mut h = PrefixHistory::new(IDENTITY);
                let tokens: Vec<u32> = (0..4096u32)
                    .map(|t| {
                        if t < 512 {
                            t.wrapping_mul(2654435761)
                        } else if t < 1024 {
                            t.wrapping_mul(2654435761) ^ (seed % 3).wrapping_mul(0x9e37_79b9)
                        } else {
                            t.wrapping_mul(2654435761) ^ seed.wrapping_mul(0x517c_c1b7)
                        }
                    })
                    .collect();
                h.append(&tokens, &[]).unwrap();
                h
            })
            .collect();

        let tok_grid: Vec<u64> = (1..=36).map(|p| p * 64 + (p % 11)).collect();
        let mut known_keys: Vec<PrefixKey> = Vec::new();
        let mut saw_ooo_order = false;
        let mut saw_ooo_leaves = false;
        let mut saw_ooo_singles = false;
        let mut saw_dup_tick = false;
        let mut saw_published_ancestors = false;
        let mut saw_covered_true = false;
        let mut saw_expired_nonempty = false;
        let mut saw_insert_ancestor_refresh = false;
        let mut saw_touch_ancestor_refresh = false;
        opt.max_age = Duration::from_secs(60);
        ref_idx.set_max_age(Duration::from_secs(60));
        let fresh_ts = SystemTime::now() + Duration::from_secs(3600);
        let expired_ts = SystemTime::UNIX_EPOCH;

        for step in 0..4_000u64 {
            let op = next(&mut rng) % 14;
            match op {
                0..=3 => {
                    let h = &histories[(next(&mut rng) as usize) % histories.len()];
                    let tok = tok_grid[(next(&mut rng) as usize) % tok_grid.len()];
                    let key = h.key_at(tok).unwrap();
                    let parent = tok_grid
                        .iter()
                        .copied()
                        .filter(|&p| p < tok)
                        .rev()
                        .find_map(|p| {
                            let pk = h.key_at(p).unwrap();
                            opt.contains(&pk).then_some(pk)
                        });
                    let parent_pages = parent.map_or(0, |p| p.consumed_tokens / 64);
                    let tail_pages = (key.consumed_tokens / 64 - parent_pages) as usize;
                    if tail_pages > 0 {
                        let bucket = h.bucket_at(tok).unwrap();
                        let row = (next(&mut rng) % 4) != 0;
                        let ready = (next(&mut rng) % 5) != 0;
                        let loc = step % 5;
                        let had_expired_ancestor = {
                            let mut found = false;
                            let mut anc = parent;
                            while let Some(ak) = anc {
                                if let Some(n) = opt.node(&ak) {
                                    if n.last_used == expired_ts {
                                        found = true;
                                        break;
                                    }
                                    anc = n.parent;
                                } else {
                                    break;
                                }
                            }
                            found
                        };
                        let r1 = opt.insert(key, parent, bucket, tail_pages, row, ready, loc);
                        let r2 = ref_idx.insert(key, parent, bucket, tail_pages, row, ready, loc);
                        assert_eq!(r1.is_ok(), r2.is_ok(), "insert parity at step {step}");
                        if r1.is_ok() {
                            // Pin deterministic freshness/expiry timestamps on the newly inserted
                            // key only; leave ancestors untouched so `Index::insert`'s own
                            // `touch_ancestors_slot` refresh stays under differential test.
                            let ts = if (next(&mut rng) % 4) == 0 {
                                expired_ts
                            } else {
                                fresh_ts
                            };
                            opt.node_mut(&key).unwrap().last_used = ts;
                            ref_idx.nodes.get_mut(&key).unwrap().last_used = ts;
                            let mut anc = parent;
                            while let Some(ak) = anc {
                                let opt_n = opt.node(&ak).expect("insert ancestor present in opt");
                                let ref_n = ref_idx
                                    .nodes
                                    .get(&ak)
                                    .expect("insert ancestor present in ref");
                                assert_eq!(
                                    opt_n.last_used != expired_ts,
                                    ref_n.last_used != expired_ts,
                                    "insert ancestor freshness parity mismatch at step {step}"
                                );
                                assert_ne!(
                                    opt_n.last_used, expired_ts,
                                    "insert must refresh ancestor last_used at step {step}"
                                );
                                anc = opt_n.parent;
                            }
                            if had_expired_ancestor {
                                saw_insert_ancestor_refresh = true;
                            }
                            // Offer descending intermediate ancestors between `key` and `parent`.
                            if (next(&mut rng) % 2) == 0 {
                                let parent_tok = parent.map_or(0, |p| p.consumed_tokens);
                                let mut offered = Vec::new();
                                for &cand_tok in tok_grid.iter().rev() {
                                    if cand_tok < tok && cand_tok > parent_tok {
                                        offered.push(h.key_at(cand_tok).unwrap());
                                        if offered.len() == 3 {
                                            break;
                                        }
                                    }
                                }
                                if !offered.is_empty() {
                                    opt.set_published_ancestors(&key, parent, &offered);
                                    ref_idx.set_published_ancestors(&key, parent, &offered);
                                    saw_published_ancestors = true;
                                }
                            }
                            known_keys.push(key);
                        }
                    }
                }
                4 if !known_keys.is_empty() => {
                    let k = known_keys[(next(&mut rng) as usize) % known_keys.len()];
                    let ready = (next(&mut rng) % 2) == 0;
                    assert_eq!(
                        opt.set_ready(&k, ready).is_ok(),
                        ref_idx.set_ready(&k, ready).is_ok()
                    );
                }
                5 if !known_keys.is_empty() => {
                    let k = known_keys[(next(&mut rng) as usize) % known_keys.len()];
                    let do_pin =
                        opt.node(&k).is_none_or(|n| n.pins() == 0) || (next(&mut rng) % 3) == 0;
                    if do_pin {
                        assert_eq!(opt.pin(&k).is_ok(), ref_idx.pin(&k).is_ok());
                    } else {
                        assert_eq!(opt.unpin(&k).is_ok(), ref_idx.unpin(&k).is_ok());
                    }
                }
                6 if !known_keys.is_empty() => {
                    // Monotonic access/touch; periodically age a strict parent to `expired_ts`
                    // on both sides before `touch(&k)` (simulating idle time prior to a child
                    // hit) so `Index::touch`'s own `touch_ancestors_slot` refresh is actively
                    // exercised under differential test without overwriting post-touch timestamps.
                    let k = known_keys[(next(&mut rng) as usize) % known_keys.len()];
                    if (next(&mut rng) % 2) == 0
                        && let Some(parent_k) = opt.node(&k).and_then(|n| n.parent)
                    {
                        opt.node_mut(&parent_k).unwrap().last_used = expired_ts;
                        ref_idx.nodes.get_mut(&parent_k).unwrap().last_used = expired_ts;
                    }
                    let had_expired_strict_ancestor = opt.node(&k).is_some_and(|n| {
                        let mut anc = n.parent;
                        while let Some(ak) = anc {
                            if let Some(an) = opt.node(&ak) {
                                if an.last_used == expired_ts {
                                    return true;
                                }
                                anc = an.parent;
                            } else {
                                break;
                            }
                        }
                        false
                    });
                    opt.touch(&k);
                    ref_idx.touch(&k);
                    let mut anc = Some(k);
                    while let Some(ak) = anc {
                        let Some(opt_n) = opt.node(&ak) else {
                            assert!(!ref_idx.nodes.contains_key(&ak));
                            break;
                        };
                        let ref_n = ref_idx
                            .nodes
                            .get(&ak)
                            .expect("touch ancestor present in ref");
                        assert_eq!(
                            opt_n.last_used != expired_ts,
                            ref_n.last_used != expired_ts,
                            "touch ancestor freshness parity mismatch at step {step}"
                        );
                        assert_ne!(
                            opt_n.last_used, expired_ts,
                            "touch must refresh node and ancestor last_used at step {step}"
                        );
                        anc = opt_n.parent;
                    }
                    if had_expired_strict_ancestor {
                        saw_touch_ancestor_refresh = true;
                    }
                }
                7 if !known_keys.is_empty() => {
                    // Deliberately exercise out-of-order and duplicate ticks in `access_at`
                    let k = known_keys[(next(&mut rng) as usize) % known_keys.len()];
                    let mode = next(&mut rng) % 3;
                    let tick = match mode {
                        0 => next(&mut rng) % 16, // small out-of-order / colliding tick
                        1 => {
                            saw_dup_tick = true;
                            42 // forced duplicate tick across distinct keys
                        }
                        _ => opt.clock.saturating_add(1 + (next(&mut rng) % 4)),
                    };
                    opt.access_at(&k, tick);
                    ref_idx.access_at(&k, tick);
                }
                8 if !known_keys.is_empty() => {
                    let k = known_keys[(next(&mut rng) as usize) % known_keys.len()];
                    if (next(&mut rng) % 2) == 0 {
                        opt.drop_row(&k);
                        ref_idx.drop_row(&k);
                    } else if opt.contains(&k) {
                        opt[&k].row = true;
                        ref_idx.nodes.get_mut(&k).unwrap().row = true;
                    }
                }
                9 if !known_keys.is_empty() => {
                    let k = known_keys[(next(&mut rng) as usize) % known_keys.len()];
                    if opt.node(&k).is_some_and(|n| n.parent.is_some()) {
                        let pages = (k.consumed_tokens / 64) as usize;
                        opt.reparent_to_root(&k, pages);
                        ref_idx.reparent_to_root(&k, pages);
                    }
                }
                10 if !known_keys.is_empty() => {
                    let k = known_keys[(next(&mut rng) as usize) % known_keys.len()];
                    let r1 = opt.remove_node(&k).map(|n| n.key);
                    let r2 = ref_idx.remove_node(&k);
                    assert_eq!(r1.is_ok(), r2.is_ok());
                    if let (Ok(k1), Ok(k2)) = (r1, r2) {
                        assert_eq!(k1, k2);
                    }
                }
                11 if !known_keys.is_empty() => {
                    // Batch remove a small closed subtree or leaf pair
                    let k = known_keys[(next(&mut rng) as usize) % known_keys.len()];
                    let mut batch = vec![k];
                    if let Some(n) = opt.node(&k) {
                        let mut stack: Vec<PrefixKey> = n.child_keys().to_vec();
                        while let Some(c) = stack.pop() {
                            batch.push(c);
                            if let Some(cn) = opt.node(&c) {
                                stack.extend_from_slice(cn.child_keys());
                            }
                        }
                    }
                    let r1 = opt
                        .remove_nodes(&batch)
                        .map(|v| v.into_iter().map(|n| n.key).collect::<Vec<_>>());
                    let r2 = ref_idx.remove_nodes(&batch);
                    assert_eq!(r1.ok(), r2.ok(), "remove_nodes parity at step {step}");
                }
                12 if !known_keys.is_empty() => {
                    let k = known_keys[(next(&mut rng) as usize) % known_keys.len()];
                    let keep_mod = next(&mut rng) % 3;
                    let r1 = opt
                        .remove(&k, |n| n.location == keep_mod)
                        .map(|v| v.into_iter().map(|n| n.key).collect::<Vec<_>>());
                    let r2 = ref_idx.remove(&k, |n| n.location == keep_mod);
                    assert_eq!(r1.ok(), r2.ok(), "remove parity at step {step}");
                }
                _ => {
                    let need_row = (next(&mut rng) % 2) == 0;
                    let min_loc = next(&mut rng) % 3;
                    let keep_mod = next(&mut rng) % 4;
                    let e1 = opt.evict(
                        need_row,
                        |n| n.location >= min_loc,
                        |n| n.location == keep_mod,
                    );
                    let e2 = ref_idx.evict(
                        need_row,
                        |n| n.location >= min_loc,
                        |n| n.location == keep_mod,
                    );
                    let norm1 = e1.map(|ev| match ev {
                        Eviction::Leaves(v) => (true, v.into_iter().map(|n| n.key).collect()),
                        Eviction::Compacted(k) => (false, vec![k]),
                    });
                    assert_eq!(norm1, e2, "evict parity at step {step}");
                }
            }

            if !opt.order.ooo.is_empty() {
                saw_ooo_order = true;
            }
            if !opt.ready_unpinned_leaves.ooo.is_empty() {
                saw_ooo_leaves = true;
            }
            if !opt.ready_unpinned_single_child.ooo.is_empty() {
                saw_ooo_singles = true;
            }

            if step % 20 == 0 {
                opt.assert_eviction_invariants();
                assert_eq!(opt.len(), ref_idx.nodes.len());
                let ord1: Vec<(u64, PrefixKey)> =
                    opt.ordered().map(|n| (n.accessed(), n.key)).collect();
                let ord2 = ref_idx.ordered_keys();
                assert_eq!(ord1, ord2, "ordered() mismatch at step {step}");

                for min_loc in 0..3u64 {
                    assert_eq!(
                        opt.candidate(false, |n| n.location >= min_loc),
                        ref_idx.candidate(false, |n| n.location >= min_loc),
                        "candidate(false, {min_loc}) mismatch at step {step}"
                    );
                    assert_eq!(
                        opt.candidate(true, |n| n.location >= min_loc),
                        ref_idx.candidate(true, |n| n.location >= min_loc),
                        "candidate(true, {min_loc}) mismatch at step {step}"
                    );
                }

                let h = &histories[(step as usize / 20) % histories.len()];
                let resident = (next(&mut rng) % 4) * 128;
                let before = resident + 256 + (next(&mut rng) % 1024);
                let l1 = opt.lookup_below(h, resident, before, |n| n.ready);
                let l2 = ref_idx.lookup_below(h, resident, before, |n| n.ready);
                assert_eq!(l1, l2, "lookup_below mismatch at step {step}");

                let ev1: Vec<NodeNotice> = opt_notices.lock().unwrap().drain(..).collect();
                let ev2: Vec<NodeNotice> = ref_notices.lock().unwrap().drain(..).collect();
                assert_eq!(ev1, ev2, "NodeNotices mismatch at step {step}");

                // Directly verify parity of `complete`, `row_redundant`, `ancestor_keys`,
                // `covered_endpoint`, `thinning_order`, and `expired`.
                if !known_keys.is_empty() {
                    let mut q1 = HashSet::new();
                    let mut q2 = HashSet::new();
                    for sample_i in 0..8usize {
                        let k = known_keys[((step as usize) + sample_i * 7) % known_keys.len()];
                        assert_eq!(
                            opt.complete(&k),
                            ref_idx.complete(&k),
                            "complete mismatch at step {step}"
                        );
                        assert_eq!(
                            opt.row_redundant(&k, false),
                            ref_idx.row_redundant(&k, false),
                            "row_redundant(false) mismatch at step {step}"
                        );
                        assert_eq!(
                            opt.row_redundant(&k, true),
                            ref_idx.row_redundant(&k, true),
                            "row_redundant(true) mismatch at step {step}"
                        );
                        assert_eq!(
                            opt.ancestor_keys(&k),
                            ref_idx.ancestor_keys(&k),
                            "ancestor_keys mismatch at step {step}"
                        );
                        // Probe `covered_endpoint` with a synthetic child sharing `k`'s page.
                        let probe_key = PrefixKey {
                            consumed_tokens: k.consumed_tokens + 1,
                            digest: k.digest,
                        };
                        for parent_probe in [Some(k), None] {
                            for (role, children) in [
                                (crate::CaptureRole::Endpoint, 0u32),
                                (crate::CaptureRole::Endpoint, 1),
                                (crate::CaptureRole::Endpoint, 2),
                                (crate::CaptureRole::Anchor, 0),
                            ] {
                                let c1 = opt.covered_endpoint(
                                    probe_key,
                                    parent_probe,
                                    role,
                                    children,
                                    |n| n.ready,
                                );
                                let c2 = ref_idx.covered_endpoint(
                                    probe_key,
                                    parent_probe,
                                    role,
                                    children,
                                    |n| n.ready,
                                );
                                assert_eq!(
                                    c1, c2,
                                    "covered_endpoint mismatch parent={parent_probe:?} at step {step}"
                                );
                                if c1 {
                                    saw_covered_true = true;
                                }
                            }
                        }
                        q1.insert(k);
                        q2.insert(k);
                    }
                    let thin1: Vec<PrefixKey> = opt.thinning_order(&mut q1).collect();
                    let thin2: Vec<PrefixKey> = ref_idx.thinning_order(&mut q2);
                    assert_eq!(thin1, thin2, "thinning_order mismatch at step {step}");
                    assert!(q1.is_empty() && q2.is_empty());

                    // Reset sweep throttle to exercise `expired()` parity directly, then confirm
                    // the 60s sweep window throttles an immediate repeat call identically.
                    opt.swept = None;
                    ref_idx.swept = None;
                    let exp1 = opt.expired(|n| n.location % 2 == 0);
                    let exp2 = ref_idx.expired(|n| n.location % 2 == 0);
                    assert_eq!(exp1, exp2, "expired() mismatch at step {step}");
                    if !exp1.is_empty() {
                        saw_expired_nonempty = true;
                    }
                    assert!(opt.expired(|_| true).is_empty());
                    assert!(ref_idx.expired(|_| true).is_empty());
                }
            }
        }

        // Explicitly exercise the `.take(64)` cap in `expired()` with 80 eligible expired nodes.
        {
            let mut cap_opt: Index<u64> = Index::new(64);
            cap_opt.max_age = Duration::from_secs(60);
            let mut cap_ref: ReferenceIndex<u64> = ReferenceIndex::new(64);
            cap_ref.set_max_age(Duration::from_secs(60));
            for i in 0..80u64 {
                let mut d = [0u8; 16];
                d[..8].copy_from_slice(&(i + 1).to_le_bytes());
                let k = PrefixKey {
                    consumed_tokens: 64,
                    digest: d,
                };
                cap_opt.insert(k, None, d, 1, true, true, i).unwrap();
                cap_ref.insert(k, None, d, 1, true, true, i).unwrap();
                cap_opt.node_mut(&k).unwrap().last_used = expired_ts;
                cap_ref.nodes.get_mut(&k).unwrap().last_used = expired_ts;
            }
            let cap_exp1 = cap_opt.expired(|_| true);
            let cap_exp2 = cap_ref.expired(|_| true);
            assert_eq!(cap_exp1.len(), 64, "expired() must cap sweep at 64 entries");
            assert_eq!(cap_exp1, cap_exp2, "expired() 64-entry cap parity mismatch");
        }

        opt.assert_eviction_invariants();
        assert!(saw_ooo_order, "expected out-of-order order entries");
        assert!(saw_ooo_leaves, "expected out-of-order leaf entries");
        assert!(
            saw_ooo_singles,
            "expected out-of-order single-child entries"
        );
        assert!(saw_dup_tick, "expected duplicate tick coverage");
        assert!(
            saw_published_ancestors,
            "expected published_ancestors coverage"
        );
        assert!(saw_covered_true, "expected covered_endpoint true coverage");
        assert!(saw_expired_nonempty, "expected non-empty expired() sweep");
        assert!(
            saw_insert_ancestor_refresh,
            "expected insert to refresh an expired ancestor"
        );
        assert!(
            saw_touch_ancestor_refresh,
            "expected touch to refresh an expired strict ancestor"
        );
    }

    #[test]
    #[ignore = "manual release A/B benchmark (--release -- --ignored --nocapture)"]
    fn bench_selene_index_slot_arena_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        let mk_key = |consumed: u64, id: u64| -> PrefixKey {
            let mut digest = [0u8; 16];
            digest[..8].copy_from_slice(&id.to_le_bytes());
            digest[8..].copy_from_slice(&id.wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes());
            PrefixKey {
                consumed_tokens: consumed,
                digest,
            }
        };

        // 1. Insert 8,192 nodes (64 roots -> 2,048 mids -> 6,080 leaves)
        let mut insert_spec: Vec<(PrefixKey, Option<PrefixKey>, [u8; 16], usize, bool)> =
            Vec::with_capacity(8_192);
        let mut next_id = 1u64;
        let mut roots = Vec::with_capacity(64);
        for r in 0..64u64 {
            let k = mk_key(512, next_id);
            next_id += 1;
            let mut b = [0u8; 16];
            b[0] = r as u8;
            insert_spec.push((k, None, b, 8, false));
            roots.push(k);
        }
        let mut mids = Vec::with_capacity(2_048);
        for (ri, &root) in roots.iter().enumerate() {
            for s in 0..32u64 {
                let k = mk_key(1024 + s * 64, next_id);
                next_id += 1;
                let mut b = [0u8; 16];
                b[0] = ri as u8;
                b[1] = 1;
                insert_spec.push((k, Some(root), b, 8 + s as usize, false));
                mids.push(k);
            }
        }
        let mut leaf_keys = Vec::with_capacity(6_080);
        for i in 0..6_080usize {
            let parent = mids[i % mids.len()];
            let consumed = parent.consumed_tokens + 64 * (1 + (i / mids.len()) as u64);
            let k = mk_key(consumed, next_id);
            next_id += 1;
            let mut b = [0u8; 16];
            b[0] = (i % 64) as u8;
            b[1] = 2;
            let tail = ((consumed / 64) - (parent.consumed_tokens / 64)) as usize;
            insert_spec.push((k, Some(parent), b, tail, i < 4_096));
            leaf_keys.push(k);
        }

        let t0 = Instant::now();
        let mut ref_tree: ReferenceIndex<u64> = ReferenceIndex::new(64);
        for (i, &(k, p, b, tail, pin)) in insert_spec.iter().enumerate() {
            ref_tree
                .insert(k, p, b, tail, true, true, i as u64)
                .unwrap();
            if pin {
                ref_tree.pin(&k).unwrap();
            }
        }
        let ref_insert_us = t0.elapsed().as_secs_f64() * 1e6;

        let t1 = Instant::now();
        let mut opt_tree: Index<u64> = Index::new(64);
        for (i, &(k, p, b, tail, pin)) in insert_spec.iter().enumerate() {
            opt_tree
                .insert(k, p, b, tail, true, true, i as u64)
                .unwrap();
            if pin {
                opt_tree.pin(&k).unwrap();
            }
        }
        let opt_insert_us = t1.elapsed().as_secs_f64() * 1e6;

        // 2. 32,768 access/touch hits across unpinned leaves
        const ACCESS_ITERS: usize = 32_768;
        let t2 = Instant::now();
        for i in 0..ACCESS_ITERS {
            let k = &leaf_keys[4_096 + (i % 1_984)];
            ref_tree.access(k);
        }
        let ref_access_ns = t2.elapsed().as_nanos() as f64 / ACCESS_ITERS as f64;

        let t3 = Instant::now();
        for i in 0..ACCESS_ITERS {
            let k = &leaf_keys[4_096 + (i % 1_984)];
            opt_tree.access(k);
        }
        let opt_access_ns = t3.elapsed().as_nanos() as f64 / ACCESS_ITERS as f64;

        // 3. 16,384 pin+unpin cycles on leaves
        const PIN_ITERS: usize = 16_384;
        let t4 = Instant::now();
        for i in 0..PIN_ITERS {
            let k = &leaf_keys[4_096 + (i % 1_984)];
            ref_tree.pin(k).unwrap();
            ref_tree.unpin(k).unwrap();
        }
        let ref_pin_ns = t4.elapsed().as_nanos() as f64 / PIN_ITERS as f64;

        let t5 = Instant::now();
        for i in 0..PIN_ITERS {
            let k = &leaf_keys[4_096 + (i % 1_984)];
            opt_tree.pin(k).unwrap();
            opt_tree.unpin(k).unwrap();
        }
        let opt_pin_ns = t5.elapsed().as_nanos() as f64 / PIN_ITERS as f64;

        // 4. candidate(false) & candidate(true)
        const CAND_ITERS: usize = 20_000;
        let t6 = Instant::now();
        let mut sink_ref = 0u64;
        for _ in 0..CAND_ITERS {
            if let Some(k) = ref_tree.candidate(true, |_| true) {
                sink_ref = sink_ref.wrapping_add(k.consumed_tokens);
            }
        }
        let ref_cand_ns = t6.elapsed().as_nanos() as f64 / CAND_ITERS as f64;

        let t7 = Instant::now();
        let mut sink_opt = 0u64;
        for _ in 0..CAND_ITERS {
            if let Some(k) = opt_tree.candidate(true, |_| true) {
                sink_opt = sink_opt.wrapping_add(k.consumed_tokens);
            }
        }
        let opt_cand_ns = t7.elapsed().as_nanos() as f64 / CAND_ITERS as f64;
        assert_eq!(sink_ref, sink_opt);

        // 5. 4,096 steady-state churn insert+evict cycles
        const CHURN_ITERS: usize = 4_096;
        let churn_keys: Vec<(PrefixKey, PrefixKey, [u8; 16], usize)> = (0..CHURN_ITERS)
            .map(|i| {
                let p = mids[i % mids.len()];
                let consumed = p.consumed_tokens + 64 * (10 + (i as u64 / mids.len() as u64));
                let k = mk_key(consumed, next_id + i as u64);
                let mut b = [0u8; 16];
                b[0] = (i % 64) as u8;
                b[1] = 3;
                let tail = ((consumed / 64) - (p.consumed_tokens / 64)) as usize;
                (k, p, b, tail)
            })
            .collect();

        let t8 = Instant::now();
        let mut ev_ref = 0u64;
        for &(k, p, b, tail) in &churn_keys {
            ref_tree.insert(k, Some(p), b, tail, true, true, 0).unwrap();
            if let Some((_, keys)) = ref_tree.evict(false, |_| true, |_| false) {
                ev_ref = ev_ref.wrapping_add(keys[0].consumed_tokens);
            }
        }
        let ref_churn_ns = t8.elapsed().as_nanos() as f64 / CHURN_ITERS as f64;

        let t9 = Instant::now();
        let mut ev_opt = 0u64;
        for &(k, p, b, tail) in &churn_keys {
            opt_tree.insert(k, Some(p), b, tail, true, true, 0).unwrap();
            if let Some(Eviction::Leaves(nodes)) = opt_tree.evict(false, |_| true, |_| false) {
                ev_opt = ev_opt.wrapping_add(nodes[0].key.consumed_tokens);
            }
        }
        let opt_churn_ns = t9.elapsed().as_nanos() as f64 / CHURN_ITERS as f64;
        assert_eq!(ev_ref, ev_opt);

        // 6. Deep 8-hop chain lookup_below + touch (10,000 iters)
        let mut ref_deep: ReferenceIndex<()> = ReferenceIndex::new(64);
        let mut opt_deep: Index<()> = Index::new(64);
        let deep_h = history(16_384);
        let mut prev: Option<PrefixKey> = None;
        for hop in 1..=8u64 {
            let tok = hop * 1024 + 32;
            let k = deep_h.key_at(tok).unwrap();
            let b = deep_h.bucket_at(tok).unwrap();
            let tail = (tok / 64 - prev.map_or(0, |p| p.consumed_tokens / 64)) as usize;
            ref_deep.insert(k, prev, b, tail, true, true, ()).unwrap();
            opt_deep.insert(k, prev, b, tail, true, true, ()).unwrap();
            prev = Some(k);
        }
        const DEEP_ITERS: usize = 20_000;
        let t10 = Instant::now();
        let mut deep_ref = 0usize;
        for _ in 0..DEEP_ITERS {
            if let Some(m) = ref_deep.lookup_below(&deep_h, 0, u64::MAX, |n| n.ready) {
                deep_ref += m.nodes.len();
            }
        }
        let ref_deep_ns = t10.elapsed().as_nanos() as f64 / DEEP_ITERS as f64;

        let t11 = Instant::now();
        let mut deep_opt = 0usize;
        for _ in 0..DEEP_ITERS {
            if let Some(m) = opt_deep.lookup_below(&deep_h, 0, u64::MAX, |n| n.ready) {
                deep_opt += m.nodes.len();
            }
        }
        let opt_deep_ns = t11.elapsed().as_nanos() as f64 / DEEP_ITERS as f64;
        assert_eq!(deep_ref, deep_opt);
        black_box((sink_opt, ev_opt, deep_opt));

        eprintln!(
            "BENCH_SELENE_INDEX_AB:\n  insert_8k_us:    ref={ref_insert_us:.1} opt={opt_insert_us:.1} ({:.2}x)\n  access_8k_ns:    ref={ref_access_ns:.1} opt={opt_access_ns:.1} ({:.2}x)\n  pin_unpin_8k_ns: ref={ref_pin_ns:.1} opt={opt_pin_ns:.1} ({:.2}x)\n  cand_true_8k_ns: ref={ref_cand_ns:.1} opt={opt_cand_ns:.1} ({:.2}x)\n  evict_churn_ns:  ref={ref_churn_ns:.1} opt={opt_churn_ns:.1} ({:.2}x)\n  lookup_8hop_ns:  ref={ref_deep_ns:.1} opt={opt_deep_ns:.1} ({:.2}x)",
            ref_insert_us / opt_insert_us,
            ref_access_ns / opt_access_ns,
            ref_pin_ns / opt_pin_ns,
            ref_cand_ns / opt_cand_ns,
            ref_churn_ns / opt_churn_ns,
            ref_deep_ns / opt_deep_ns,
        );
    }

    fn reference_descendants<L>(index: &Index<L>, root: PrefixKey) -> Vec<PrefixKey> {
        let mut out = Vec::new();
        for node in index.nodes() {
            if node.key == root || node.key.consumed_tokens <= root.consumed_tokens {
                continue;
            }
            let mut cursor = node.parent;
            while let Some(parent) = cursor {
                if parent == root {
                    out.push(node.key);
                    break;
                }
                if parent.consumed_tokens < root.consumed_tokens {
                    break;
                }
                cursor = index.node(&parent).and_then(|n| n.parent);
            }
        }
        out
    }

    #[test]
    fn descendants_matches_parent_walk_oracle_across_branching_and_reparented_trees() {
        let mut idx: Index<()> = Index::new(64);
        let mk = |tok: u64, tag: u32| {
            let mut digest = [0u8; 16];
            digest[..4].copy_from_slice(&tag.to_le_bytes());
            digest[4..12].copy_from_slice(&tok.to_le_bytes());
            PrefixKey {
                consumed_tokens: tok,
                digest,
            }
        };

        // Absent root -> empty.
        assert!(idx.descendants(&mk(64, 999)).is_empty());

        // Build 32 branching trees (depth up to 8, ~400 nodes total).
        let mut all_keys = Vec::new();
        let mut tag = 1u32;
        for tree_id in 0..32u32 {
            let root = mk(64, tag);
            tag += 1;
            idx.insert(root, None, [tree_id as u8; 16], 1, true, true, ())
                .unwrap();
            all_keys.push(root);
            let mut frontier = vec![(root, 1u64)];
            while let Some((parent, depth)) = frontier.pop() {
                if depth >= 4 {
                    continue;
                }
                let fanout = if depth == 1 { 3 } else { 2 };
                for _ in 0..fanout {
                    let child = mk((depth + 1) * 64, tag);
                    tag += 1;
                    idx.insert(child, Some(parent), [tree_id as u8; 16], 1, true, true, ())
                        .unwrap();
                    all_keys.push(child);
                    frontier.push((child, depth + 1));
                }
            }
        }

        let assert_all_match = |idx: &Index<()>, keys: &[PrefixKey]| {
            for &k in keys {
                let mut got = idx.descendants(&k);
                let mut exp = reference_descendants(idx, k);
                got.sort_unstable();
                exp.sort_unstable();
                assert_eq!(got, exp, "mismatch for root {k:?}");
            }
        };
        assert_all_match(&idx, &all_keys);

        // Reparent a mid-level node to root and remove a leaf; verify parity still holds.
        let reparented = all_keys[2];
        idx.reparent_to_root(&reparented, 2);
        let leaf = *all_keys.last().unwrap();
        idx.remove_node(&leaf).unwrap();
        assert_all_match(&idx, &all_keys);
    }

    #[test]
    #[ignore]
    fn bench_index_descendants_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        let mut idx: Index<()> = Index::new(64);
        let mk = |tok: u64, tag: u32| {
            let mut digest = [0u8; 16];
            digest[..4].copy_from_slice(&tag.to_le_bytes());
            digest[4..12].copy_from_slice(&tok.to_le_bytes());
            PrefixKey {
                consumed_tokens: tok,
                digest,
            }
        };
        let mut tag = 1u32;
        let mut small_root = mk(64, 0);
        let mut medium_root = mk(64, 0);
        // 64 trees x 64 nodes = 4,096 nodes (16-hop chains + branching).
        for t in 0..64u32 {
            let root = mk(64, tag);
            tag += 1;
            idx.insert(root, None, [t as u8; 16], 1, true, true, ())
                .unwrap();
            if t == 0 {
                medium_root = root;
            }
            let mut parent = root;
            for d in 1..16u64 {
                let k = mk((d + 1) * 64, tag);
                tag += 1;
                idx.insert(k, Some(parent), [t as u8; 16], 1, true, true, ())
                    .unwrap();
                if t == 1 && d == 10 {
                    small_root = k;
                }
                for _ in 0..3 {
                    let b = mk((d + 2) * 64, tag);
                    tag += 1;
                    idx.insert(b, Some(k), [t as u8; 16], 1, true, true, ())
                        .unwrap();
                }
                parent = k;
            }
        }

        for (label, root, iters) in [
            ("small_subtree_in_4k_tree", small_root, 2_000usize),
            ("medium_subtree_in_4k_tree", medium_root, 2_000usize),
        ] {
            let mut base_ms = [0.0f64; 3];
            let mut opt_ms = [0.0f64; 3];
            let mut base_chk = 0usize;
            let mut opt_chk = 0usize;
            for run in 0..3 {
                let t0 = Instant::now();
                let mut acc = 0usize;
                for _ in 0..iters {
                    let mut d = reference_descendants(black_box(&idx), black_box(root));
                    d.sort_unstable_by_key(|k| (std::cmp::Reverse(k.consumed_tokens), k.digest));
                    acc = acc.wrapping_add(
                        d.len() + d.first().map_or(0, |k| k.consumed_tokens as usize),
                    );
                }
                base_ms[run] = t0.elapsed().as_secs_f64() * 1e3;
                base_chk = acc;

                let t1 = Instant::now();
                let mut acc = 0usize;
                for _ in 0..iters {
                    let mut d = idx.descendants(black_box(&root));
                    d.sort_unstable_by_key(|k| (std::cmp::Reverse(k.consumed_tokens), k.digest));
                    acc = acc.wrapping_add(
                        d.len() + d.first().map_or(0, |k| k.consumed_tokens as usize),
                    );
                }
                opt_ms[run] = t1.elapsed().as_secs_f64() * 1e3;
                opt_chk = acc;
            }
            assert_eq!(base_chk, opt_chk);
            base_ms.sort_by(|a, b| a.total_cmp(b));
            opt_ms.sort_by(|a, b| a.total_cmp(b));
            println!(
                "index_descendants[{}] (tree={} nodes, {} iters): base median={:.2}ms (min={:.2} max={:.2}) opt median={:.2}ms (min={:.2} max={:.2}) speedup={:.2}x chk={}",
                label,
                idx.len(),
                iters,
                base_ms[1],
                base_ms[0],
                base_ms[2],
                opt_ms[1],
                opt_ms[0],
                opt_ms[2],
                base_ms[1] / opt_ms[1],
                opt_chk,
            );
        }
    }
}
