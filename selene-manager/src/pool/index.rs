/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The announcement index: what each source says it holds, per scope.
//!
//! Entries are hints. They are keyed by `(key, tier)` inside one source, and a
//! scope also keeps a bucket map so a lookup probes by digest instead of
//! scanning. Nothing here knows about sessions: the caller decides which source
//! an entry belongs to and when a source's entries go away.

use crate::Key;
use flare_selene::shared::Tier;
use std::collections::{BTreeSet, HashMap, HashSet, hash_map::RandomState};
use std::hash::{BuildHasher, Hash, Hasher};
use std::sync::OnceLock;

/// Per-process random seed for [`PoolBuildHasher`], preventing cross-session
/// hash-flooding while avoiding SipHash overhead on fixed-width BLAKE2b digests
/// and `SourceId`/`(Key, Tier)` lookups.
fn process_hash_seed() -> u64 {
    static SEED: OnceLock<u64> = OnceLock::new();
    *SEED.get_or_init(|| {
        let mut hasher = RandomState::new().build_hasher();
        0x9E37_79B9_7F4A_7C15u64.hash(&mut hasher);
        hasher.finish() | 1
    })
}

#[derive(Clone, Copy, Debug)]
pub(super) struct PoolBuildHasher {
    seed: u64,
}

impl Default for PoolBuildHasher {
    fn default() -> Self {
        Self {
            seed: process_hash_seed(),
        }
    }
}

impl BuildHasher for PoolBuildHasher {
    type Hasher = PoolHasher;

    #[inline(always)]
    fn build_hasher(&self) -> Self::Hasher {
        PoolHasher { state: self.seed }
    }
}

pub(super) struct PoolHasher {
    state: u64,
}

impl PoolHasher {
    #[inline(always)]
    fn mix_u64(&mut self, word: u64) {
        let mut z = self.state ^ word;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        self.state = z ^ (z >> 31);
    }
}

impl Hasher for PoolHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.state
    }

    #[inline(always)]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let word = u64::from_le_bytes(bytes[..8].try_into().unwrap());
            self.mix_u64(word);
            bytes = &bytes[8..];
        }
        if !bytes.is_empty() {
            let mut tail = [0u8; 8];
            tail[..bytes.len()].copy_from_slice(bytes);
            self.mix_u64(u64::from_le_bytes(tail));
            self.mix_u64(bytes.len() as u64);
        }
    }

    #[inline(always)]
    fn write_u8(&mut self, i: u8) {
        self.mix_u64(u64::from(i));
    }

    #[inline(always)]
    fn write_u32(&mut self, i: u32) {
        self.mix_u64(u64::from(i));
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.mix_u64(i);
    }

    #[inline(always)]
    fn write_usize(&mut self, i: usize) {
        self.mix_u64(i as u64);
    }
}

pub(super) type PoolMap<K, V> = HashMap<K, V, PoolBuildHasher>;
pub(super) type PoolSet<K> = HashSet<K, PoolBuildHasher>;
pub(super) type SourceEntries = PoolMap<(Key, Tier), Entry>;

/// Promote sorted-vector bucket storage to `BTreeSet` above this size so high-fanout
/// root buckets keep `O(log N)` insert/remove while typical 1..32-entry buckets avoid
/// heap B-tree node allocations and pointer chasing.
const SMALL_BUCKET_PROMOTE: usize = 32;
/// Hysteresis threshold for demoting a `Large` bucket back to contiguous sorted `Small`.
const LARGE_BUCKET_DEMOTE: usize = 16;

enum BucketEntries {
    One(EntryRef),
    Small(Vec<EntryRef>),
    Large(BTreeSet<EntryRef>),
}

impl BucketEntries {
    #[inline]
    fn single(item: EntryRef) -> Self {
        Self::One(item)
    }

    fn insert(&mut self, item: EntryRef) {
        match self {
            Self::One(existing) => {
                if *existing == item {
                    return;
                }
                let mut vec = Vec::with_capacity(4);
                if item < *existing {
                    vec.push(item);
                    vec.push(*existing);
                } else {
                    vec.push(*existing);
                    vec.push(item);
                }
                *self = Self::Small(vec);
            }
            Self::Small(vec) => {
                if let Err(pos) = vec.binary_search(&item) {
                    vec.insert(pos, item);
                    if vec.len() > SMALL_BUCKET_PROMOTE {
                        let set: BTreeSet<EntryRef> = vec.drain(..).collect();
                        *self = Self::Large(set);
                    }
                }
            }
            Self::Large(set) => {
                set.insert(item);
            }
        }
    }

    /// Removes `item` and returns `true` when the bucket becomes empty and should
    /// be dropped from `ScopeIndex::buckets`.
    fn remove_is_empty(&mut self, item: &EntryRef) -> bool {
        match self {
            Self::One(existing) => existing == item,
            Self::Small(vec) => {
                if let Ok(pos) = vec.binary_search(item) {
                    vec.remove(pos);
                    if vec.len() == 1 {
                        *self = Self::One(vec[0]);
                    } else if vec.is_empty() {
                        return true;
                    }
                }
                false
            }
            Self::Large(set) => {
                set.remove(item);
                if set.is_empty() {
                    return true;
                }
                if set.len() <= LARGE_BUCKET_DEMOTE {
                    let vec: Vec<EntryRef> = set.iter().copied().collect();
                    *self = if vec.len() == 1 {
                        Self::One(vec[0])
                    } else {
                        Self::Small(vec)
                    };
                }
                false
            }
        }
    }

    #[inline]
    fn iter(&self) -> BucketIter<'_> {
        match self {
            Self::One(item) => BucketIter::One(Some(*item)),
            Self::Small(vec) => BucketIter::Small(vec.iter()),
            Self::Large(set) => BucketIter::Large(set.iter()),
        }
    }
}

enum BucketIter<'a> {
    Empty,
    One(Option<EntryRef>),
    Small(std::slice::Iter<'a, EntryRef>),
    Large(std::collections::btree_set::Iter<'a, EntryRef>),
}

impl Iterator for BucketIter<'_> {
    type Item = EntryRef;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Empty => None,
            Self::One(item) => item.take(),
            Self::Small(iter) => iter.next().copied(),
            Self::Large(iter) => iter.next().copied(),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Empty => (0, Some(0)),
            Self::One(item) => {
                let n = usize::from(item.is_some());
                (n, Some(n))
            }
            Self::Small(iter) => iter.size_hint(),
            Self::Large(iter) => iter.size_hint(),
        }
    }
}

pub type InstanceId = [u8; 16];
pub type Bucket = [u8; 16];

/// Whose holdings an entry set describes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SourceId {
    Instance(InstanceId),
    /// The manager's own store.
    Manager,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub packed: bool,
    pub required_profiles: Vec<Vec<u8>>,
    pub key: Key,
    pub parent: Option<Key>,
    pub bucket: Bucket,
    pub tail_pages: u32,
    pub row: bool,
    pub tier: Tier,
    pub bytes: u64,
}

/// Where an entry lives, as a lookup finds it.
pub type EntryRef = (SourceId, Key, Tier);

#[derive(Default)]
pub struct ScopeIndex {
    sources: PoolMap<SourceId, SourceEntries>,
    buckets: PoolMap<Bucket, BucketEntries>,
    entries: usize,
}

impl ScopeIndex {
    pub fn len(&self) -> usize {
        self.entries
    }

    pub fn source_len(&self, source: SourceId) -> usize {
        self.sources.get(&source).map_or(0, HashMap::len)
    }

    pub(super) fn source_entries(&self, source: SourceId) -> Option<&SourceEntries> {
        self.sources.get(&source)
    }

    pub fn get(&self, source: SourceId, key: Key, tier: Tier) -> Option<&Entry> {
        self.sources.get(&source)?.get(&(key, tier))
    }

    /// Upsert one content key and tier.
    pub fn upsert(&mut self, source: SourceId, entry: Entry) {
        let set = self.sources.entry(source).or_default();
        let slot = (entry.key, entry.tier);
        let new_bucket = entry.bucket;
        if let Some(existing) = set.get_mut(&slot) {
            let old_bucket = existing.bucket;
            *existing = entry;
            if old_bucket == new_bucket {
                return;
            }
            Self::drop_bucket_key(&mut self.buckets, old_bucket, (source, slot.0, slot.1));
        } else {
            set.insert(slot, entry);
            self.entries += 1;
        }
        Self::insert_bucket_key(&mut self.buckets, new_bucket, (source, slot.0, slot.1));
    }

    /// Remove one content key and tier.
    pub fn remove(&mut self, source: SourceId, key: Key, tier: Tier) -> bool {
        let Some(set) = self.sources.get_mut(&source) else {
            return false;
        };
        let Some(removed) = set.remove(&(key, tier)) else {
            return false;
        };
        if set.is_empty() {
            self.sources.remove(&source);
        }
        Self::drop_bucket_key(
            &mut self.buckets,
            removed.bucket,
            (source, removed.key, removed.tier),
        );
        self.entries -= 1;
        true
    }

    /// Removes every entry of one source.
    pub fn clear(&mut self, source: SourceId) -> usize {
        let Some(set) = self.sources.remove(&source) else {
            return 0;
        };
        for entry in set.values() {
            Self::drop_bucket_key(
                &mut self.buckets,
                entry.bucket,
                (source, entry.key, entry.tier),
            );
        }
        self.entries -= set.len();
        set.len()
    }

    /// Replaces every entry of one source with `entries`, as one step.
    pub fn replace(&mut self, source: SourceId, entries: impl IntoIterator<Item = Entry>) {
        self.clear(source);
        let mut iter = entries.into_iter();
        let Some(first) = iter.next() else {
            return;
        };
        let (lower, _) = iter.size_hint();
        let cap = lower.saturating_add(1);
        self.sources
            .entry(source)
            .or_insert_with(|| PoolMap::with_capacity_and_hasher(cap, PoolBuildHasher::default()));
        self.upsert(source, first);
        for entry in iter {
            self.upsert(source, entry);
        }
    }

    /// The entries whose bucket is `bucket`, in a stable ascending `EntryRef` order.
    pub fn in_bucket(&self, bucket: &Bucket) -> impl Iterator<Item = EntryRef> + '_ {
        match self.buckets.get(bucket) {
            Some(entries) => entries.iter(),
            None => BucketIter::Empty,
        }
    }

    #[inline]
    fn insert_bucket_key(
        buckets: &mut PoolMap<Bucket, BucketEntries>,
        bucket: Bucket,
        entry_ref: EntryRef,
    ) {
        match buckets.get_mut(&bucket) {
            Some(existing) => existing.insert(entry_ref),
            None => {
                buckets.insert(bucket, BucketEntries::single(entry_ref));
            }
        }
    }

    #[inline]
    fn drop_bucket_key(
        buckets: &mut PoolMap<Bucket, BucketEntries>,
        bucket: Bucket,
        entry_ref: EntryRef,
    ) {
        if let Some(existing) = buckets.get_mut(&bucket)
            && existing.remove_is_empty(&entry_ref)
        {
            buckets.remove(&bucket);
        }
    }
}

/// One node of a chain a lookup walked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChainStep {
    pub packed: bool,
    pub required_profiles: Vec<Vec<u8>>,
    pub key: Key,
    pub tail_pages: u32,
    pub row: bool,
}

/// The pages a chain supplies from a physical start page to its endpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChainWalk {
    pub nodes: Vec<ChainStep>,
    pub skip_pages: u32,
    pub pages: u64,
}

/// Borrowed chain-walk result populated into caller-owned scratch storage,
/// avoiding per-hop `Entry` / `required_profiles` cloning and repeated
/// `SourceId` lookups during candidate evaluation.
pub(super) struct BorrowedChainSummary {
    pub skip_pages: u32,
    pub pages: u64,
    /// True iff every node emitted into `out_nodes` was found in `Tier::Dram`
    /// (relevant when `source == SourceId::Manager && endpoint.tier == Tier::Dram`).
    pub all_dram: bool,
}

/// Core borrowed parent-chain walk shared by [`walk_chain`] and lookup candidate
/// evaluation. Populates `out_nodes` in root-to-endpoint order.
pub(super) fn walk_chain_borrowed<'a>(
    source_map: Option<&'a SourceEntries>,
    source: SourceId,
    endpoint: &'a Entry,
    page_tokens: u64,
    start_page: u64,
    max_nodes: usize,
    out_nodes: &mut Vec<&'a Entry>,
) -> Option<BorrowedChainSummary> {
    out_nodes.clear();
    if page_tokens == 0 || max_nodes == 0 {
        return None;
    }
    let end_of = |key: Key| key.consumed_tokens / page_tokens;
    out_nodes.push(endpoint);
    let endpoint_end = end_of(endpoint.key);
    let mut current: &'a Entry = endpoint;
    let mut steps = 1usize;
    let mut all_dram = endpoint.tier == Tier::Dram;
    loop {
        let end = end_of(current.key);
        let first = end.checked_sub(u64::from(current.tail_pages))?;
        if first <= start_page {
            break;
        }
        let parent_key = current.parent?;
        if parent_key.consumed_tokens == 0
            || parent_key.consumed_tokens >= current.key.consumed_tokens
            || steps >= max_nodes
        {
            return None;
        }
        let map = source_map?;
        let (parent, parent_tier) = if let Some(p) = map.get(&(parent_key, endpoint.tier)) {
            (p, endpoint.tier)
        } else if source == SourceId::Manager {
            let fallback_tier = if endpoint.tier == Tier::Dram {
                Tier::Nvme
            } else {
                Tier::Dram
            };
            (map.get(&(parent_key, fallback_tier))?, fallback_tier)
        } else {
            return None;
        };
        // The parent must end exactly where this node starts.
        if end_of(parent.key) != first || out_nodes.len() >= max_nodes {
            return None;
        }
        steps += 1;
        // A checkpoint that ends in the page its parent ended in holds no page of its
        // own, and a record with no page and no row is not part of a claim.
        if parent.tail_pages > 0 {
            if parent_tier != Tier::Dram {
                all_dram = false;
            }
            out_nodes.push(parent);
        }
        current = parent;
    }
    out_nodes.reverse();
    let first_node_start = {
        let node = out_nodes[0];
        end_of(node.key).checked_sub(u64::from(node.tail_pages))?
    };
    // The physical start cannot precede the chain's own beginning.
    let start = start_page.max(first_node_start);
    if start > endpoint_end {
        return None;
    }
    Some(BorrowedChainSummary {
        skip_pages: u32::try_from(start - first_node_start).ok()?,
        pages: endpoint_end - start,
        all_dram,
    })
}

/// Walks parents from `endpoint` (an entry of `source` at `tier`) back to the
/// node containing page `start_page`. Returns `None` when the chain has a hole,
/// is inconsistent, or exceeds `max_nodes`.
///
/// A node's pages are `[end - tail_pages, end)` where `end` is its consumed
/// tokens floored to pages: the flooring Flare's `Match` uses. The start of a
/// node is the end of its parent; a root starts at page 0.
pub fn walk_chain(
    index: &ScopeIndex,
    source: SourceId,
    endpoint: &Entry,
    page_tokens: u64,
    start_page: u64,
    max_nodes: usize,
) -> Option<ChainWalk> {
    let mut borrowed = Vec::with_capacity(8);
    let summary = walk_chain_borrowed(
        index.source_entries(source),
        source,
        endpoint,
        page_tokens,
        start_page,
        max_nodes,
        &mut borrowed,
    )?;
    let nodes = borrowed
        .into_iter()
        .map(|node| ChainStep {
            packed: node.packed,
            required_profiles: node.required_profiles.clone(),
            key: node.key,
            tail_pages: node.tail_pages,
            row: node.row,
        })
        .collect();
    Some(ChainWalk {
        nodes,
        skip_pages: summary.skip_pages,
        pages: summary.pages,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(tokens: u64, tag: u8) -> Key {
        Key {
            consumed_tokens: tokens,
            digest: [tag; 16],
        }
    }

    fn entry(tokens: u64, tag: u8, parent: Option<(u64, u8)>, tail: u32, tier: Tier) -> Entry {
        Entry {
            packed: false,
            required_profiles: Default::default(),
            key: key(tokens, tag),
            parent: parent.map(|(tokens, tag)| key(tokens, tag)),
            bucket: [9; 16],
            tail_pages: tail,
            row: true,
            tier,
            bytes: 10,
        }
    }

    const SOURCE: SourceId = SourceId::Instance([1; 16]);

    #[test]
    fn content_entries_update_in_stream_order_and_eviction_cleans_buckets() {
        let mut index = ScopeIndex::default();
        let entry = entry(128, 1, None, 2, Tier::Dram);
        index.upsert(SOURCE, entry.clone());
        let mut updated = entry.clone();
        updated.bytes = 77;
        index.upsert(SOURCE, updated);
        assert_eq!(index.get(SOURCE, entry.key, Tier::Dram).unwrap().bytes, 77);
        assert!(index.remove(SOURCE, entry.key, Tier::Dram));
        assert!(!index.remove(SOURCE, entry.key, Tier::Dram));
        assert!(index.in_bucket(&[9; 16]).next().is_none());
    }

    #[test]
    fn tiers_are_independent() {
        let mut index = ScopeIndex::default();
        let gpu = entry(128, 1, None, 2, Tier::Gpu);
        let dram = entry(128, 1, None, 2, Tier::Dram);
        index.upsert(SOURCE, gpu.clone());
        index.upsert(SOURCE, dram.clone());
        assert_eq!(index.len(), 2);
        assert!(index.remove(SOURCE, dram.key, Tier::Dram));
        assert!(index.get(SOURCE, gpu.key, Tier::Gpu).is_some());
    }

    #[test]
    fn replace_is_one_step_and_clear_cleans_buckets() {
        let mut index = ScopeIndex::default();
        index.upsert(SOURCE, entry(128, 1, None, 2, Tier::Dram));
        index.upsert(SOURCE, entry(256, 2, Some((128, 1)), 2, Tier::Dram));
        index.replace(SOURCE, [entry(64, 7, None, 1, Tier::Dram)]);
        assert_eq!(index.len(), 1);
        assert_eq!(index.in_bucket(&[9; 16]).count(), 1);
        assert_eq!(index.clear(SOURCE), 1);
        assert_eq!(index.len(), 0);
        assert!(index.sources.is_empty());
    }

    #[test]
    fn walk_covers_the_chain_from_a_physical_start() {
        let mut index = ScopeIndex::default();
        // Root 128 tokens = 2 pages, then 256 = pages [2, 4), then 384 = [4, 6).
        index.upsert(SOURCE, entry(128, 1, None, 2, Tier::Dram));
        index.upsert(SOURCE, entry(256, 2, Some((128, 1)), 2, Tier::Dram));
        let endpoint = entry(384, 3, Some((256, 2)), 2, Tier::Dram);
        index.upsert(SOURCE, endpoint.clone());
        let walk = walk_chain(&index, SOURCE, &endpoint, 64, 0, 100).unwrap();
        assert_eq!(walk.nodes.len(), 3);
        assert_eq!((walk.skip_pages, walk.pages), (0, 6));
        // Starting mid-record: page 3 lies in the second node.
        let walk = walk_chain(&index, SOURCE, &endpoint, 64, 3, 100).unwrap();
        assert_eq!(walk.nodes.len(), 2);
        assert_eq!(walk.nodes[0].key, key(256, 2));
        assert_eq!((walk.skip_pages, walk.pages), (1, 3));
        // Starting at the endpoint's own page: a row-only tail has zero pages.
        let walk = walk_chain(&index, SOURCE, &endpoint, 64, 6, 100).unwrap();
        assert_eq!(walk.nodes.len(), 1);
        assert_eq!((walk.skip_pages, walk.pages), (2, 0));
    }

    #[test]
    fn a_manager_chain_can_cross_memory_and_disk() {
        for (parent_tier, child_tier) in [(Tier::Dram, Tier::Nvme), (Tier::Nvme, Tier::Dram)] {
            let parent = entry(128, 1, None, 2, parent_tier);
            let child = entry(256, 2, Some((128, 1)), 2, child_tier);
            let mut index = ScopeIndex::default();
            for source in [SourceId::Manager, SOURCE] {
                index.upsert(source, parent.clone());
                index.upsert(source, child.clone());
            }
            let walk = walk_chain(&index, SourceId::Manager, &child, 64, 1, 3).unwrap();
            assert_eq!((walk.skip_pages, walk.pages), (1, 3));
            assert_eq!(
                walk.nodes.iter().map(|node| node.key).collect::<Vec<_>>(),
                [parent.key, child.key],
            );
            assert!(walk_chain(&index, SOURCE, &child, 64, 1, 3).is_none());
        }
    }

    #[test]
    fn a_checkpoint_that_holds_no_page_is_not_a_record_of_the_walk() {
        let mut index = ScopeIndex::default();
        // Root = pages [0, 2); a checkpoint at 150 tokens ends in the same page and
        // holds none; the endpoint at 256 tokens holds [2, 4).
        index.upsert(SOURCE, entry(128, 1, None, 2, Tier::Dram));
        index.upsert(SOURCE, entry(150, 2, Some((128, 1)), 0, Tier::Dram));
        let endpoint = entry(256, 3, Some((150, 2)), 2, Tier::Dram);
        index.upsert(SOURCE, endpoint.clone());
        let walk = walk_chain(&index, SOURCE, &endpoint, 64, 0, 100).unwrap();
        let keys: Vec<_> = walk.nodes.iter().map(|node| node.key).collect();
        assert_eq!(keys, [key(128, 1), key(256, 3)]);
        assert_eq!((walk.skip_pages, walk.pages), (0, 4));
        // Starting where the empty checkpoint ends needs only the endpoint.
        let walk = walk_chain(&index, SOURCE, &endpoint, 64, 2, 100).unwrap();
        assert_eq!(walk.nodes.len(), 1);
        assert_eq!((walk.skip_pages, walk.pages), (0, 2));
        // The endpoint stays even when it holds no page: its row is the claim.
        let tail = entry(160, 4, Some((150, 2)), 0, Tier::Dram);
        index.upsert(SOURCE, tail.clone());
        let walk = walk_chain(&index, SOURCE, &tail, 64, 2, 100).unwrap();
        assert_eq!(walk.nodes.len(), 1);
        assert_eq!(walk.pages, 0);
    }

    #[test]
    fn a_hole_or_a_long_chain_gives_no_walk() {
        let mut index = ScopeIndex::default();
        index.upsert(SOURCE, entry(128, 1, None, 2, Tier::Dram));
        // The middle node is missing.
        let endpoint = entry(384, 3, Some((256, 2)), 2, Tier::Dram);
        index.upsert(SOURCE, endpoint.clone());
        assert!(walk_chain(&index, SOURCE, &endpoint, 64, 0, 100).is_none());
        // A walk that stops inside the endpoint's own node needs no ancestor.
        assert!(walk_chain(&index, SOURCE, &endpoint, 64, 5, 100).is_some());
        index.upsert(SOURCE, entry(256, 2, Some((128, 1)), 2, Tier::Dram));
        assert!(walk_chain(&index, SOURCE, &endpoint, 64, 0, 2).is_none());
        assert!(walk_chain(&index, SOURCE, &endpoint, 64, 0, 3).is_some());
    }

    #[test]
    fn inconsistent_page_arithmetic_is_not_a_chain() {
        let mut index = ScopeIndex::default();
        index.upsert(SOURCE, entry(128, 1, None, 2, Tier::Dram));
        // Claims 3 tail pages but the parent ends at page 2 and it ends at page 6.
        let endpoint = entry(384, 3, Some((128, 1)), 3, Tier::Dram);
        index.upsert(SOURCE, endpoint.clone());
        assert!(walk_chain(&index, SOURCE, &endpoint, 64, 0, 100).is_none());
    }

    #[test]
    fn walk_chain_rejects_self_parent_cycles_and_zero_page_chains_beyond_max_nodes() {
        // Self-parenting zero-tail entry must terminate and return None.
        let mut index = ScopeIndex::default();
        let self_parent = entry(128, 1, Some((128, 1)), 0, Tier::Dram);
        index.upsert(SOURCE, self_parent.clone());
        assert!(walk_chain(&index, SOURCE, &self_parent, 64, 0, 100).is_none());

        // Two-node cycle with tail_pages == 0 must terminate and return None.
        let mut index = ScopeIndex::default();
        let a = entry(128, 1, Some((128, 2)), 0, Tier::Dram);
        let b = entry(128, 2, Some((128, 1)), 0, Tier::Dram);
        index.upsert(SOURCE, a.clone());
        index.upsert(SOURCE, b);
        assert!(walk_chain(&index, SOURCE, &a, 64, 0, 100).is_none());

        // Strictly decreasing zero-tail chain longer than max_nodes must be bounded.
        let mut index = ScopeIndex::default();
        index.upsert(SOURCE, entry(128, 0, None, 2, Tier::Dram));
        index.upsert(SOURCE, entry(129, 1, Some((128, 0)), 0, Tier::Dram));
        index.upsert(SOURCE, entry(130, 2, Some((129, 1)), 0, Tier::Dram));
        let tip = entry(131, 3, Some((130, 2)), 0, Tier::Dram);
        index.upsert(SOURCE, tip.clone());
        assert!(walk_chain(&index, SOURCE, &tip, 64, 0, 3).is_none());
        assert!(walk_chain(&index, SOURCE, &tip, 64, 0, 4).is_some());
    }

    #[test]
    fn pool_hasher_preserves_prior_state_for_composite_keys_and_tail_lengths() {
        let builder = PoolBuildHasher::default();
        let digest = [0x42u8; 16];
        let mut seen = BTreeSet::new();
        for prefix in 0..64u64 {
            let mut h = builder.build_hasher();
            (prefix, digest).hash(&mut h);
            seen.insert(h.finish());
        }
        assert_eq!(
            seen.len(),
            64,
            "composite keys with identical trailing digest must yield 64 distinct hashes"
        );

        let mut tail_hashes = BTreeSet::new();
        for len in 1..=7usize {
            let mut h = builder.build_hasher();
            h.write(&vec![0u8; len]);
            tail_hashes.insert(h.finish());
        }
        assert_eq!(
            tail_hashes.len(),
            7,
            "zero-byte slices of distinct short lengths must yield distinct hashes"
        );
    }

    #[test]
    fn replace_with_empty_nonzero_size_hint_leaves_source_absent() {
        struct EmptyWithLowerHint;
        impl Iterator for EmptyWithLowerHint {
            type Item = Entry;
            fn next(&mut self) -> Option<Self::Item> {
                None
            }
            fn size_hint(&self) -> (usize, Option<usize>) {
                (8, Some(8))
            }
        }

        let mut index = ScopeIndex::default();
        index.upsert(SOURCE, entry(64, 1, None, 1, Tier::Dram));
        assert!(index.source_entries(SOURCE).is_some());

        index.replace(SOURCE, EmptyWithLowerHint);
        assert!(
            index.source_entries(SOURCE).is_none(),
            "empty iterator with non-zero size_hint must not insert an empty SourceEntries map"
        );
        assert_eq!(index.len(), 0);
        assert_eq!(index.source_len(SOURCE), 0);
    }

    #[test]
    fn bucket_entries_transitions_one_small_large_and_demote_preserve_strict_order() {
        let mut bucket = BucketEntries::single((SOURCE, key(64, 0), Tier::Dram));
        let mut ref_set = BTreeSet::new();
        ref_set.insert((SOURCE, key(64, 0), Tier::Dram));
        assert!(matches!(bucket, BucketEntries::One(_)));

        // Grow through One -> Small (2..=32) -> Large (exact promote at 33) -> 49.
        for i in 1..=48u64 {
            let item = (
                SOURCE,
                key(64 * (i + 1), (i as u8).wrapping_mul(37)),
                Tier::Dram,
            );
            bucket.insert(item);
            ref_set.insert(item);
            let got: Vec<EntryRef> = bucket.iter().collect();
            let want: Vec<EntryRef> = ref_set.iter().copied().collect();
            assert_eq!(got, want, "order mismatch after insert {i}");
            if ref_set.len() == SMALL_BUCKET_PROMOTE {
                assert!(
                    matches!(bucket, BucketEntries::Small(_)),
                    "len == SMALL_BUCKET_PROMOTE ({SMALL_BUCKET_PROMOTE}) must remain Small"
                );
            } else if ref_set.len() == SMALL_BUCKET_PROMOTE + 1 {
                assert!(
                    matches!(bucket, BucketEntries::Large(_)),
                    "len == SMALL_BUCKET_PROMOTE + 1 must promote to Large"
                );
            }
        }
        assert!(matches!(bucket, BucketEntries::Large(_)));

        // Duplicate insert in Large is a no-op.
        let dup = *ref_set.iter().next().unwrap();
        bucket.insert(dup);
        assert_eq!(bucket.iter().count(), ref_set.len());

        // Shrink down to LARGE_BUCKET_DEMOTE (16) -> Small.
        let mut removed_items = Vec::new();
        while ref_set.len() > LARGE_BUCKET_DEMOTE {
            let item = *ref_set.iter().next().unwrap();
            let became_empty = bucket.remove_is_empty(&item);
            assert!(!became_empty);
            ref_set.remove(&item);
            removed_items.push(item);
            let got: Vec<EntryRef> = bucket.iter().collect();
            let want: Vec<EntryRef> = ref_set.iter().copied().collect();
            assert_eq!(got, want, "order mismatch during initial shrink");
            if ref_set.len() > LARGE_BUCKET_DEMOTE {
                assert!(matches!(bucket, BucketEntries::Large(_)));
            }
        }
        assert!(
            matches!(bucket, BucketEntries::Small(_)),
            "len == LARGE_BUCKET_DEMOTE ({LARGE_BUCKET_DEMOTE}) must demote to Small"
        );

        // Re-grow across the hysteresis band (17..=32 stays Small) and re-promote at 33.
        for item in removed_items.drain(..=(SMALL_BUCKET_PROMOTE - LARGE_BUCKET_DEMOTE)) {
            bucket.insert(item);
            ref_set.insert(item);
            let got: Vec<EntryRef> = bucket.iter().collect();
            let want: Vec<EntryRef> = ref_set.iter().copied().collect();
            assert_eq!(got, want, "order mismatch during hysteresis re-growth");
            if ref_set.len() <= SMALL_BUCKET_PROMOTE {
                assert!(
                    matches!(bucket, BucketEntries::Small(_)),
                    "re-growth at len {} (17..={SMALL_BUCKET_PROMOTE}) must stay Small",
                    ref_set.len()
                );
            } else {
                assert!(
                    matches!(bucket, BucketEntries::Large(_)),
                    "re-growth past SMALL_BUCKET_PROMOTE at len {} must promote to Large",
                    ref_set.len()
                );
            }
        }

        // Drain back down through Small (16), One (1), and empty.
        let items: Vec<EntryRef> = ref_set.iter().copied().collect();
        for (idx, item) in items.iter().enumerate() {
            let became_empty = bucket.remove_is_empty(item);
            ref_set.remove(item);
            assert_eq!(became_empty, ref_set.is_empty(), "empty mismatch at {idx}");
            if !became_empty {
                let got: Vec<EntryRef> = bucket.iter().collect();
                let want: Vec<EntryRef> = ref_set.iter().copied().collect();
                assert_eq!(got, want, "order mismatch after remove {idx}");
                if ref_set.len() == LARGE_BUCKET_DEMOTE {
                    assert!(matches!(bucket, BucketEntries::Small(_)));
                }
                if ref_set.len() == 1 {
                    assert!(matches!(bucket, BucketEntries::One(_)));
                }
            }
        }
    }

    #[test]
    fn scope_index_and_walk_chain_differential_parity_matches_reference() {
        #[derive(Default)]
        struct RefIndex {
            sources: HashMap<SourceId, HashMap<(Key, Tier), Entry>>,
            buckets: HashMap<Bucket, BTreeSet<EntryRef>>,
            entries: usize,
        }
        impl RefIndex {
            fn get(&self, source: SourceId, key: Key, tier: Tier) -> Option<&Entry> {
                self.sources.get(&source)?.get(&(key, tier))
            }
            fn upsert(&mut self, source: SourceId, entry: Entry) {
                let set = self.sources.entry(source).or_default();
                let slot = (entry.key, entry.tier);
                if let Some(existing) = set.get(&slot) {
                    if existing.bucket != entry.bucket {
                        if let Some(b) = self.buckets.get_mut(&existing.bucket) {
                            b.remove(&(source, slot.0, slot.1));
                            if b.is_empty() {
                                self.buckets.remove(&existing.bucket);
                            }
                        }
                    }
                } else {
                    self.entries += 1;
                }
                self.buckets
                    .entry(entry.bucket)
                    .or_default()
                    .insert((source, slot.0, slot.1));
                set.insert(slot, entry);
            }
            fn remove(&mut self, source: SourceId, key: Key, tier: Tier) -> bool {
                let Some(set) = self.sources.get_mut(&source) else {
                    return false;
                };
                let Some(removed) = set.remove(&(key, tier)) else {
                    return false;
                };
                if set.is_empty() {
                    self.sources.remove(&source);
                }
                if let Some(b) = self.buckets.get_mut(&removed.bucket) {
                    b.remove(&(source, removed.key, removed.tier));
                    if b.is_empty() {
                        self.buckets.remove(&removed.bucket);
                    }
                }
                self.entries -= 1;
                true
            }
            fn clear(&mut self, source: SourceId) -> usize {
                let Some(set) = self.sources.remove(&source) else {
                    return 0;
                };
                for e in set.values() {
                    if let Some(b) = self.buckets.get_mut(&e.bucket) {
                        b.remove(&(source, e.key, e.tier));
                        if b.is_empty() {
                            self.buckets.remove(&e.bucket);
                        }
                    }
                }
                self.entries -= set.len();
                set.len()
            }
            fn in_bucket(&self, bucket: &Bucket) -> Vec<EntryRef> {
                self.buckets
                    .get(bucket)
                    .into_iter()
                    .flatten()
                    .copied()
                    .collect()
            }
        }

        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        let sources = [
            SourceId::Manager,
            SourceId::Instance([1; 16]),
            SourceId::Instance([2; 16]),
            SourceId::Instance([3; 16]),
        ];
        let tiers = [Tier::Gpu, Tier::Dram, Tier::Nvme];
        let buckets: Vec<Bucket> = (0..12u8).map(|b| [b; 16]).collect();

        let mut opt = ScopeIndex::default();
        let mut ref_idx = RefIndex::default();

        for step in 0..1500usize {
            let src = sources[(next() as usize) % sources.len()];
            let tier = tiers[(next() as usize) % tiers.len()];
            let op = (next() >> 8) % 10;
            if op < 6 {
                // Upsert into a chain of depth 1..=4.
                let level = 1 + ((next() >> 16) as u64 % 4);
                let tag = ((next() >> 24) as u8) % 8;
                let k = key(level * 128, tag);
                let parent = (level > 1).then(|| key((level - 1) * 128, tag));
                let mut e = entry(
                    k.consumed_tokens,
                    tag,
                    parent.map(|p| (p.consumed_tokens, tag)),
                    2,
                    tier,
                );
                e.bucket = buckets[(next() >> 32) as usize % buckets.len()];
                e.bytes = step as u64;
                opt.upsert(src, e.clone());
                ref_idx.upsert(src, e);
            } else if op < 8 {
                let level = 1 + ((next() >> 16) as u64 % 4);
                let tag = ((next() >> 24) as u8) % 8;
                let k = key(level * 128, tag);
                assert_eq!(opt.remove(src, k, tier), ref_idx.remove(src, k, tier));
            } else if op == 8 {
                assert_eq!(opt.clear(src), ref_idx.clear(src));
            } else {
                let batch_len = (next() >> 16) as usize % 5;
                let mut batch = Vec::with_capacity(batch_len);
                for j in 0..batch_len {
                    let parent = (j > 0).then(|| (128 * j as u64, (j - 1) as u8));
                    let mut e = entry(128 * (j as u64 + 1), j as u8, parent, 2, tier);
                    e.bucket = buckets[j % buckets.len()];
                    batch.push(e);
                }
                opt.replace(src, batch.clone());
                ref_idx.clear(src);
                for e in batch {
                    ref_idx.upsert(src, e);
                }
            }

            assert_eq!(opt.len(), ref_idx.entries, "len mismatch at step {step}");
            if step % 25 == 0 {
                for &s in &sources {
                    assert_eq!(
                        opt.source_len(s),
                        ref_idx.sources.get(&s).map_or(0, HashMap::len)
                    );
                }
                for b in &buckets {
                    let got: Vec<EntryRef> = opt.in_bucket(b).collect();
                    let want = ref_idx.in_bucket(b);
                    assert_eq!(got, want, "bucket {b:?} mismatch at step {step}");
                    for (s, k, t) in got {
                        let got_e = opt.get(s, k, t);
                        let want_e = ref_idx.get(s, k, t);
                        assert_eq!(got_e, want_e);
                        if let Some(ep) = got_e {
                            let w_opt = walk_chain(&opt, s, ep, 64, 0, 16);
                            let mut scratch = Vec::new();
                            let w_bor = walk_chain_borrowed(
                                opt.source_entries(s),
                                s,
                                ep,
                                64,
                                0,
                                16,
                                &mut scratch,
                            );
                            assert_eq!(w_opt.is_some(), w_bor.is_some());
                            if let (Some(w), Some(summary)) = (w_opt, w_bor) {
                                assert_eq!(w.pages, summary.pages);
                                assert_eq!(w.skip_pages, summary.skip_pages);
                                assert_eq!(w.nodes.len(), scratch.len());
                                if s == SourceId::Manager && ep.tier == Tier::Dram {
                                    let expected_all_dram = w
                                        .nodes
                                        .iter()
                                        .all(|n| opt.get(s, n.key, Tier::Dram).is_some());
                                    assert_eq!(summary.all_dram, expected_all_dram);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
