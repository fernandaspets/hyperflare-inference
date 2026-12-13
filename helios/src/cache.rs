/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Immutable terminal prefix metadata with explicit GPU readiness and retirement.

mod eviction_sim;
mod hash;

pub(crate) use eviction_sim::{EvictableCatalog, EvictionOverlay, PageReleaseMode};

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hash, Hasher};

use crate::Result;
pub use flare_selene::{CheckpointId, PageId};
pub use hash::{ConditioningEvent, PrefixHistory, PrefixKey, HASH_BLOCK_TOKENS};

const _: () = assert!(HASH_BLOCK_TOKENS == 64);

/// Maximum resource capacity backed by a dense `Vec<u64>` bitset (`128 KiB` max;
/// C1024/C2048 370k-page pools use ~46 KiB, snapshot pools <= 2 KiB). Larger
/// synthetic capacities fall back to a fast-hashed `HashSet` to avoid huge
/// upfront allocations.
const DENSE_OWNED_BITSET_LIMIT: u32 = 1_048_576;

/// Zero-`unsafe` SplitMix64 hasher for monotonic/dense integer cache IDs
/// (`CheckpointId`, `PageId`, `SnapshotId`), avoiding SipHash-1-3 overhead.
#[derive(Default)]
pub(super) struct FastU64Hasher(u64);

impl Hasher for FastU64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0 ^ 0x517c_c1b7_2722_0a95u64;
        for &b in bytes {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        let mut z = self.0.wrapping_add(i).wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.0 = z ^ (z >> 31);
    }
}

pub(super) type FastU64BuildHasher = BuildHasherDefault<FastU64Hasher>;
pub(super) type FastU64Map<K, V> = HashMap<K, V, FastU64BuildHasher>;
pub(super) type FastU64Set<K> = HashSet<K, FastU64BuildHasher>;

/// Zero-`unsafe` hasher for [`PrefixKey`], folding its cryptographic 128-bit
/// Blake2b digest with `consumed_tokens` instead of running SipHash-1-3.
#[derive(Default)]
struct PrefixKeyHasher(u64);

impl Hasher for PrefixKeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        if let Ok(arr) = <[u8; 16]>::try_from(bytes) {
            let lo = u64::from_ne_bytes([
                arr[0], arr[1], arr[2], arr[3], arr[4], arr[5], arr[6], arr[7],
            ]);
            let hi = u64::from_ne_bytes([
                arr[8], arr[9], arr[10], arr[11], arr[12], arr[13], arr[14], arr[15],
            ]);
            let mut z = lo ^ hi.rotate_left(31) ^ self.0.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            z ^= z >> 33;
            z = z.wrapping_mul(0xff51_afd7_ed55_8ccd);
            self.0 = z ^ (z >> 33);
            return;
        }
        let mut h = self.0 ^ 0x517c_c1b7_2722_0a95u64;
        for &b in bytes {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = self.0.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ i;
    }
}

type PrefixKeyBuildHasher = BuildHasherDefault<PrefixKeyHasher>;
type PrefixKeyMap<V> = HashMap<PrefixKey, V, PrefixKeyBuildHasher>;

trait DenseResourceId: Copy + Eq + Hash {
    fn raw_id(self) -> u32;
}

impl DenseResourceId for PageId {
    #[inline]
    fn raw_id(self) -> u32 {
        self.0
    }
}

impl DenseResourceId for SnapshotId {
    #[inline]
    fn raw_id(self) -> u32 {
        self.0
    }
}

/// Compact ownership set for bounded physical `PageId` and `SnapshotId` pools.
///
/// Uses a dense `Vec<u64>` bitset for all real serving capacities (<= 1M IDs)
/// so membership, insert, and retirement checks execute in O(1) without hashing
/// or heap churn, falling back to a fast-hashed `HashSet` for huge synthetic
/// capacities.
///
/// Bounds contract: in `Bitset` mode, storage is word-granular
/// (`capacity.div_ceil(64)` 64-bit words). [`OwnedIdSet::insert`] returns
/// `false` for IDs beyond the allocated word range (indistinguishable from an
/// already-owned ID) rather than panicking, while IDs within the trailing bits
/// of the final word are representable. Callers must enforce logical pool
/// capacity (`id < capacity`) before inserting.
#[derive(Clone, Debug)]
enum OwnedIdSet<T: DenseResourceId> {
    Bitset { bits: Vec<u64>, len: usize },
    Sparse(FastU64Set<T>),
}

impl<T: DenseResourceId> OwnedIdSet<T> {
    fn with_capacity(capacity: u32) -> Self {
        if capacity <= DENSE_OWNED_BITSET_LIMIT {
            Self::Bitset {
                bits: vec![0u64; (capacity as usize).div_ceil(64)],
                len: 0,
            }
        } else {
            Self::Sparse(FastU64Set::default())
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Bitset { len, .. } => *len,
            Self::Sparse(set) => set.len(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn contains(&self, id: &T) -> bool {
        match self {
            Self::Bitset { bits, .. } => {
                let idx = id.raw_id() as usize;
                bits.get(idx >> 6)
                    .is_some_and(|word| (word & (1u64 << (idx & 63))) != 0)
            }
            Self::Sparse(set) => set.contains(id),
        }
    }

    #[inline]
    fn insert(&mut self, id: T) -> bool {
        match self {
            Self::Bitset { bits, len } => {
                let idx = id.raw_id() as usize;
                let Some(word) = bits.get_mut(idx >> 6) else {
                    return false;
                };
                let mask = 1u64 << (idx & 63);
                if (*word & mask) != 0 {
                    false
                } else {
                    *word |= mask;
                    *len += 1;
                    true
                }
            }
            Self::Sparse(set) => set.insert(id),
        }
    }

    #[inline]
    fn remove(&mut self, id: &T) -> bool {
        match self {
            Self::Bitset { bits, len } => {
                let idx = id.raw_id() as usize;
                let Some(word) = bits.get_mut(idx >> 6) else {
                    return false;
                };
                let mask = 1u64 << (idx & 63);
                if (*word & mask) == 0 {
                    false
                } else {
                    *word &= !mask;
                    *len -= 1;
                    true
                }
            }
            Self::Sparse(set) => set.remove(id),
        }
    }
}

impl<T: DenseResourceId> PartialEq for OwnedIdSet<T> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::Bitset {
                    bits: a,
                    len: len_a,
                },
                Self::Bitset {
                    bits: b,
                    len: len_b,
                },
            ) => len_a == len_b && a == b,
            (Self::Sparse(a), Self::Sparse(b)) => a == b,
            (Self::Bitset { bits, len }, Self::Sparse(set))
            | (Self::Sparse(set), Self::Bitset { bits, len }) => {
                *len == set.len()
                    && set.iter().all(|id| {
                        let idx = id.raw_id() as usize;
                        bits.get(idx >> 6)
                            .is_some_and(|word| (word & (1u64 << (idx & 63))) != 0)
                    })
            }
        }
    }
}

impl<T: DenseResourceId> Eq for OwnedIdSet<T> {}

#[cfg(test)]
impl<T: DenseResourceId> PartialEq<HashSet<T>> for OwnedIdSet<T> {
    fn eq(&self, other: &HashSet<T>) -> bool {
        self.len() == other.len() && other.iter().all(|id| self.contains(id))
    }
}

#[cfg(test)]
impl<T: DenseResourceId> PartialEq<OwnedIdSet<T>> for HashSet<T> {
    fn eq(&self, other: &OwnedIdSet<T>) -> bool {
        other == self
    }
}

#[derive(Clone, Debug)]
enum BucketCounts {
    Single { offset: u8, count: u32 },
    Many(Vec<(u8, u32)>),
}

/// Compact per-bucket bitmask of occupied intra-block token offsets (`0..64`).
#[derive(Clone, Debug)]
struct BucketPresence {
    mask: u64,
    counts: BucketCounts,
}

impl BucketPresence {
    fn new(offset: u8) -> Self {
        debug_assert!(usize::from(offset) < HASH_BLOCK_TOKENS);
        Self {
            mask: 1u64 << offset,
            counts: BucketCounts::Single { offset, count: 1 },
        }
    }

    fn insert(&mut self, offset: u8) {
        debug_assert!(usize::from(offset) < HASH_BLOCK_TOKENS);
        self.mask |= 1u64 << offset;
        match &mut self.counts {
            BucketCounts::Single {
                offset: existing,
                count,
            } => {
                if *existing == offset {
                    *count += 1;
                } else {
                    self.counts = BucketCounts::Many(vec![(*existing, *count), (offset, 1)]);
                }
            }
            BucketCounts::Many(entries) => {
                if let Some((_, count)) = entries.iter_mut().find(|(o, _)| *o == offset) {
                    *count += 1;
                } else {
                    entries.push((offset, 1));
                }
            }
        }
    }

    /// Decrements the reference count for `offset` and returns `true` when the bucket becomes empty.
    fn remove(&mut self, offset: u8) -> bool {
        debug_assert!(usize::from(offset) < HASH_BLOCK_TOKENS);
        match &mut self.counts {
            BucketCounts::Single {
                offset: existing,
                count,
            } => {
                debug_assert_eq!(*existing, offset);
                *count -= 1;
                if *count == 0 {
                    self.mask = 0;
                    true
                } else {
                    false
                }
            }
            BucketCounts::Many(entries) => {
                let pos = entries
                    .iter()
                    .position(|(o, _)| *o == offset)
                    .expect("removed offset must be present in bucket index");
                entries[pos].1 -= 1;
                if entries[pos].1 == 0 {
                    entries.swap_remove(pos);
                    self.mask &= !(1u64 << offset);
                    if entries.len() == 1 {
                        let (rem_offset, rem_count) = entries[0];
                        self.counts = BucketCounts::Single {
                            offset: rem_offset,
                            count: rem_count,
                        };
                    }
                }
                self.mask == 0
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SnapshotId(pub u32);

/// Completion on one ordered timeline covering every relevant GPU stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Fence(pub u64);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum RetentionRole {
    #[default]
    Endpoint,
    Message,
    Anchor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct RetentionRank {
    pub use_epoch: u64,
    pub role: RetentionRole,
    pub consumed_tokens: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct StateSnapshot {
    pub id: SnapshotId,
    pub consumed_tokens: u64,
}

#[derive(Clone, Debug)]
pub struct Publication {
    pub parent: Option<CheckpointId>,
    pub consumed_tokens: u64,
    pub tail_pages: Vec<PageId>,
    pub snapshot: StateSnapshot,
    pub ready_after: Fence,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublishResult {
    Created { id: CheckpointId, ready: bool },
    Existing { id: CheckpointId, ready: bool },
}

impl PublishResult {
    pub fn id(self) -> CheckpointId {
        match self {
            Self::Created { id, .. } | Self::Existing { id, .. } => id,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Checkpoint {
    id: CheckpointId,
    parent: Option<CheckpointId>,
    prefix: PrefixKey,
    bucket: [u8; 16],
    tail_pages: Vec<PageId>,
    snapshot: SnapshotId,
    ready_after: Fence,
    ready: bool,
    last_use: Fence,
    child_count: usize,
    only_child: Option<CheckpointId>,
    direct_pins: u64,
    pins: u64,
    accessed: u64,
    role: RetentionRole,
    reused: bool,
    /// Distinct child publications attached since creation (or last turnover demotion),
    /// saturated at 2. Reaching 2 marks a genuine multi-branch prefix (e.g., shared
    /// prompt or conversation anchor with multiple continuations) above linear chains
    /// and un-reused leaves.
    published_children: u8,
    reused_at_evicted_pages: u64,
    reused_at_evicted_nodes: u64,
}

impl Checkpoint {
    pub fn retention_rank(&self) -> RetentionRank {
        RetentionRank {
            use_epoch: self.accessed,
            role: self.role,
            consumed_tokens: self.prefix.consumed_tokens,
        }
    }

    pub fn id(&self) -> CheckpointId {
        self.id
    }
    pub fn parent(&self) -> Option<CheckpointId> {
        self.parent
    }
    pub fn prefix(&self) -> PrefixKey {
        self.prefix
    }
    /// Digest of the aligned hash-block boundary at or below the endpoint, which
    /// keys host-store buckets.
    pub fn bucket(&self) -> [u8; 16] {
        self.bucket
    }
    pub fn tail_pages(&self) -> &[PageId] {
        &self.tail_pages
    }
    pub fn snapshot(&self) -> SnapshotId {
        self.snapshot
    }
    pub fn ready(&self) -> bool {
        self.ready
    }

    pub fn pin_count(&self) -> u64 {
        self.pins
    }
    pub fn child_count(&self) -> usize {
        self.child_count
    }
    pub(crate) fn only_child(&self) -> Option<CheckpointId> {
        self.only_child
    }
    pub fn is_protected(&self) -> bool {
        self.reused
    }

    /// Eviction protection tiers (lower tier is evicted first):
    /// - [`Self::TIER_PROBATIONARY`] (`0`): `!reused` (neither directly hit nor
    ///   inherited protection)
    /// - [`Self::TIER_LINEAR`] (`1`): `reused && published_children < 2` (inherited
    ///   continuation or single-chain checkpoint)
    /// - [`Self::TIER_SHARED_BRANCH`] (`2`): `reused && published_children >= 2`
    ///   (protected checkpoint that has served multiple distinct continuations)
    pub(crate) const TIER_PROBATIONARY: u8 = 0;
    pub(crate) const TIER_LINEAR: u8 = 1;
    pub(crate) const TIER_SHARED_BRANCH: u8 = 2;

    /// Maximum protection tier returned by [`Self::protection_tier_for`].
    pub(crate) const MAX_PROTECTION_TIER: u8 = Self::TIER_SHARED_BRANCH;

    pub(crate) fn protection_tier(&self) -> u8 {
        Self::protection_tier_for(self.reused, self.published_children)
    }

    #[inline]
    pub(crate) fn protection_tier_for(reused: bool, published_children: u8) -> u8 {
        let tier = if !reused {
            Self::TIER_PROBATIONARY
        } else if published_children >= 2 {
            Self::TIER_SHARED_BRANCH
        } else {
            Self::TIER_LINEAR
        };
        debug_assert!(tier <= Self::MAX_PROTECTION_TIER);
        tier
    }

    #[cfg(test)]
    pub(crate) fn direct_pin_count(&self) -> u64 {
        self.direct_pins
    }

    #[cfg(test)]
    pub(crate) fn retire_after(&self) -> Fence {
        self.last_use.max(self.ready_after)
    }

    #[cfg(test)]
    pub(crate) fn role(&self) -> RetentionRole {
        self.role
    }

    fn bucket_key(&self) -> PrefixKey {
        let aligned =
            self.prefix.consumed_tokens - self.prefix.consumed_tokens % HASH_BLOCK_TOKENS as u64;
        PrefixKey {
            consumed_tokens: aligned,
            digest: self.bucket,
        }
    }

    fn bucket_offset(&self) -> u8 {
        (self.prefix.consumed_tokens % HASH_BLOCK_TOKENS as u64) as u8
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Lookup {
    pub checkpoint: Option<CheckpointId>,
    pub consumed_tokens: u64,
    pub pages: Vec<PageId>,
    pub snapshot: Option<SnapshotId>,
}

/// Logically evicted resources, which are not yet permission to reuse storage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RetiredResources {
    pub checkpoint: CheckpointId,
    pub key: PrefixKey,
    /// The single child that took this checkpoint's pages when it was compacted.
    pub heir: Option<CheckpointId>,
    pub pages: Vec<PageId>,
    pub snapshot: SnapshotId,
    pub retire_after: Fence,
}

/// Storage that eviction could retire, as projected by `reclaimable_if_pinned`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Reclaimable {
    pub pages: Vec<PageId>,
    pub snapshots: Vec<SnapshotId>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReclaimedResources {
    pub pages: Vec<PageId>,
    pub snapshots: Vec<SnapshotId>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompletionUpdate {
    pub published: Vec<CheckpointId>,
    pub reusable: ReclaimedResources,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EvictionTarget {
    pub pages: usize,
    pub snapshots: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EvictionReport {
    pub retired: Vec<RetiredResources>,
    pub pages_scheduled: usize,
    pub snapshots_scheduled: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheStats {
    pub published_checkpoints: usize,
    pub pending_checkpoints: usize,
    pub cached_pages: usize,
    pub retired_pages: usize,
    pub retired_snapshots: usize,
    pub owned_pages: usize,
    pub owned_snapshots: usize,
}

/// CPU cache policy over externally allocated GPU storage.
///
/// A Created result transfers logical ownership of the proposal's private pages
/// and snapshot to this cache. Existing or error retains them with the caller;
/// pending writes to unused duplicate resources still require caller retirement.
/// Snapshot IDs cover the recipe's complete continuation state and saved hidden
/// vector. Page IDs cover every layer's corresponding immutable cache storage.
#[derive(Clone)]
pub struct PrefixCheckpointCache {
    identity: [u8; 32],
    page_tokens: usize,
    page_capacity: u32,
    snapshot_capacity: u32,
    nodes: FastU64Map<CheckpointId, Checkpoint>,
    prefixes: PrefixKeyMap<CheckpointId>,
    /// Ready checkpoints indexed by aligned 64-token bucket boundary -> intra-block offset bitmask.
    ready_by_bucket: PrefixKeyMap<BucketPresence>,
    /// Number of occupied ready buckets at each aligned token offset (`0, 64, 128, ...`).
    ready_blocks: BTreeMap<u64, usize>,
    /// Unready checkpoints grouped by their completion fence so `advance_completed` skips ready nodes.
    pending_ready: BTreeMap<Fence, Vec<CheckpointId>>,
    /// Direct children of every branched checkpoint (`child_count >= 2`). Single-child
    /// linear parents store their lone child inline in `Checkpoint::only_child` with zero
    /// map/vector allocation.
    children: FastU64Map<CheckpointId, Vec<CheckpointId>>,
    /// Protected (`reused == true`) checkpoints ordered by `(reused_at_evicted_nodes, id)`.
    reused_by_node_epoch: BTreeSet<(u64, CheckpointId)>,
    /// Currently evictable ready checkpoints ordered ascending by `(protection_tier, retention_rank, id)`.
    evictable: BTreeSet<(u8, RetentionRank, CheckpointId)>,
    /// Subset of `evictable` that are unpinned leaves owning at least one KV tail page.
    evictable_page_leaves: BTreeSet<(u8, RetentionRank, CheckpointId)>,
    /// Subset of `evictable` whose retirement fence (`last_use.max(ready_after)`) is `<= completed`.
    immediate_evictable: BTreeSet<(u8, RetentionRank, CheckpointId)>,
    /// Subset of `evictable_page_leaves` whose retirement fence is `<= completed`.
    immediate_page_leaves: BTreeSet<(u8, RetentionRank, CheckpointId)>,
    /// Evictable checkpoints awaiting `completed >= fence` before entering `immediate_*`.
    pending_immediate: BTreeSet<(Fence, CheckpointId)>,
    owned_pages: OwnedIdSet<PageId>,
    owned_snapshots: OwnedIdSet<SnapshotId>,
    retirement: Vec<RetiredResources>,
    completed: Fence,
    next_id: u64,
    clock: u64,
    /// Ready and unready checkpoints and their tail pages, kept as `nodes` changes so
    /// `stats` does not scan it. The runtime loop reads stats on every pass.
    ready_checkpoints: usize,
    unready_checkpoints: usize,
    tail_pages: usize,
    ready_tail_pages: usize,
    direct_pinned_checkpoints: usize,
    /// Checkpoints currently holding at least one direct pin (`direct_pins > 0`).
    direct_pinned: FastU64Set<CheckpointId>,
    /// Cumulative ready pages and ready checkpoints (leaves and compacted ancestors)
    /// retired from the cache, used to age reuse protection across workload shifts
    /// without configuration knobs.
    evicted_pages: u64,
    evicted_checkpoints: u64,
    /// Monotonic generation bumped on every ready checkpoint publication,
    /// eviction, or compaction (`index_ready_bucket` / `unindex_ready_bucket`).
    /// Starts at `1` and skips `0` so `0` can serve as an unrefreshed sentinel;
    /// two `lookup(&history)` calls seeing the same `ready_generation` observe
    /// the exact same ready prefix tree.
    ready_generation: u64,
}

impl PrefixCheckpointCache {
    pub fn new(
        identity: [u8; 32],
        page_capacity: u32,
        snapshot_capacity: u32,
        page_tokens: usize,
    ) -> Result<Self> {
        if page_tokens == 0 {
            return Err("physical cache pages require a positive token capacity".into());
        }
        Ok(Self {
            identity,
            page_tokens,
            page_capacity,
            snapshot_capacity,
            nodes: FastU64Map::default(),
            prefixes: PrefixKeyMap::default(),
            ready_by_bucket: PrefixKeyMap::default(),
            ready_blocks: BTreeMap::new(),
            pending_ready: BTreeMap::new(),
            children: FastU64Map::default(),
            reused_by_node_epoch: BTreeSet::new(),
            evictable: BTreeSet::new(),
            evictable_page_leaves: BTreeSet::new(),
            immediate_evictable: BTreeSet::new(),
            immediate_page_leaves: BTreeSet::new(),
            pending_immediate: BTreeSet::new(),
            owned_pages: OwnedIdSet::with_capacity(page_capacity),
            owned_snapshots: OwnedIdSet::with_capacity(snapshot_capacity),
            retirement: Vec::new(),
            completed: Fence(0),
            next_id: 1,
            clock: 0,
            ready_checkpoints: 0,
            unready_checkpoints: 0,
            tail_pages: 0,
            ready_tail_pages: 0,
            direct_pinned_checkpoints: 0,
            direct_pinned: FastU64Set::default(),
            evicted_pages: 0,
            evicted_checkpoints: 0,
            ready_generation: 1,
        })
    }

    /// Add a checkpoint entering `nodes` to the counts `stats` reports.
    fn count(&mut self, node: &Checkpoint) {
        if node.ready {
            self.ready_checkpoints += 1;
            self.ready_tail_pages += node.tail_pages.len();
        } else {
            self.unready_checkpoints += 1;
        }
        self.tail_pages += node.tail_pages.len();
    }

    /// Remove a checkpoint leaving `nodes` from the counts `stats` reports.
    fn uncount(&mut self, node: &Checkpoint) {
        debug_assert_eq!(node.direct_pins, 0);
        if node.ready {
            self.ready_checkpoints -= 1;
            self.ready_tail_pages -= node.tail_pages.len();
        } else {
            self.unready_checkpoints -= 1;
        }
        self.tail_pages -= node.tail_pages.len();
    }

    #[inline]
    fn bump_ready_generation(&mut self) {
        let next = self.ready_generation.wrapping_add(1);
        self.ready_generation = if next == 0 { 1 } else { next };
    }

    fn index_ready_bucket(&mut self, bucket_key: PrefixKey, offset: u8) {
        self.bump_ready_generation();
        match self.ready_by_bucket.entry(bucket_key) {
            std::collections::hash_map::Entry::Occupied(mut occupied) => {
                occupied.get_mut().insert(offset);
            }
            std::collections::hash_map::Entry::Vacant(vacant) => {
                vacant.insert(BucketPresence::new(offset));
                *self
                    .ready_blocks
                    .entry(bucket_key.consumed_tokens)
                    .or_default() += 1;
            }
        }
    }

    fn unindex_ready_bucket(&mut self, bucket_key: PrefixKey, offset: u8) {
        self.bump_ready_generation();
        let emptied = self
            .ready_by_bucket
            .get_mut(&bucket_key)
            .expect("ready checkpoint missing from bucket index")
            .remove(offset);
        if emptied {
            self.ready_by_bucket.remove(&bucket_key);
            let aligned = bucket_key.consumed_tokens;
            let count = self
                .ready_blocks
                .get_mut(&aligned)
                .expect("ready bucket missing from block occupancy map");
            *count -= 1;
            if *count == 0 {
                self.ready_blocks.remove(&aligned);
            }
        }
    }

    fn remove_pending_ready(&mut self, ready_after: Fence, id: CheckpointId) {
        let ids = self
            .pending_ready
            .get_mut(&ready_after)
            .expect("unready checkpoint missing from pending_ready index");
        let pos = ids
            .iter()
            .position(|candidate| *candidate == id)
            .expect("unready checkpoint ID missing from pending_ready fence list");
        ids.swap_remove(pos);
        if ids.is_empty() {
            self.pending_ready.remove(&ready_after);
        }
    }

    pub fn completed(&self) -> Fence {
        self.completed
    }

    /// Monotonic generation bumped whenever a ready checkpoint is published,
    /// evicted, or compacted. Guaranteed nonzero (`0` is reserved as a stale
    /// sentinel for callers caching lookup results).
    pub fn ready_generation(&self) -> u64 {
        self.ready_generation
    }

    pub fn checkpoint(&self, id: CheckpointId) -> Result<&Checkpoint> {
        self.nodes.get(&id).ok_or_else(|| {
            crate::Error::execution(
                crate::ExecutionError::State,
                format!("unknown or retired checkpoint {}", id.value()),
            )
        })
    }

    pub(crate) fn has_pins(&self) -> bool {
        !self.direct_pinned.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn checkpoints(&self) -> impl Iterator<Item = &Checkpoint> {
        self.nodes.values()
    }

    pub(crate) fn reused_count(&self) -> usize {
        self.reused_by_node_epoch.len()
    }

    pub(crate) fn single_child(&self, id: CheckpointId) -> Option<CheckpointId> {
        let node = self.nodes.get(&id)?;
        debug_assert_eq!(
            node.only_child,
            (node.child_count == 1).then(|| {
                self.nodes
                    .values()
                    .find(|child| child.parent == Some(id))
                    .map(|child| child.id)
                    .unwrap()
            })
        );
        node.only_child
    }

    /// The GPU-ready checkpoint published under `prefix`, if any.
    pub fn ready_by_prefix(&self, prefix: &PrefixKey) -> Option<CheckpointId> {
        let id = *self.prefixes.get(prefix)?;
        self.nodes[&id].ready.then_some(id)
    }

    /// Whether `id` has a GPU-ready `Endpoint` child advancing its prefix by strictly fewer than
    /// `page_tokens` tokens and fitting within `max_query_tokens`. When longest-prefix lookup
    /// stops at `id` for a query of length `max_query_tokens`, returning `true` proves the query
    /// diverged inside that trailing sub-page suffix.
    pub(crate) fn has_ready_subpage_endpoint_child(
        &self,
        id: CheckpointId,
        page_tokens: u64,
        max_query_tokens: u64,
    ) -> bool {
        let Some(parent) = self.nodes.get(&id) else {
            return false;
        };
        let parent_tokens = parent.prefix.consumed_tokens;
        let matches_subpage = |child_id: CheckpointId| -> bool {
            self.nodes.get(&child_id).is_some_and(|child| {
                let child_tokens = child.prefix.consumed_tokens;
                child.ready
                    && child.role == RetentionRole::Endpoint
                    && child_tokens > parent_tokens
                    && child_tokens <= max_query_tokens
                    && child_tokens.saturating_sub(parent_tokens) < page_tokens
            })
        };
        if let Some(only_child) = parent.only_child {
            return matches_subpage(only_child);
        }
        self.children
            .get(&id)
            .is_some_and(|children| children.iter().copied().any(matches_subpage))
    }

    /// Checkpoints from the root to `id`, each with its parent.
    pub(crate) fn chain(&self, id: CheckpointId) -> Result<Vec<CheckpointId>> {
        let mut chain = Vec::new();
        let mut next = Some(id);
        while let Some(id) = next {
            let checkpoint = self.checkpoint(id)?;
            chain.push(id);
            next = checkpoint.parent;
        }
        Ok(chain)
    }

    fn history_matches(&self, history: &PrefixHistory) -> Result<()> {
        if history.identity() != self.identity {
            return Err("prefix history belongs to a different model/recipe identity".into());
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn publish(
        &mut self,
        history: &PrefixHistory,
        proposal: &Publication,
    ) -> Result<PublishResult> {
        self.publish_with_retention(history, proposal, RetentionRole::Endpoint, 0)
    }

    pub fn new_use_epoch(&mut self) -> Result<u64> {
        self.clock = self
            .clock
            .checked_add(1)
            .ok_or("cache demand epoch exhausted")?;
        Ok(self.clock)
    }

    /// Whether a checkpoint retains reuse protection over un-reused entries.
    /// Demotion is sticky once turnover expires and only a new reuse hit restores it.
    fn is_protected(&self, node: &Checkpoint) -> bool {
        node.reused
    }

    #[inline]
    fn node_eviction_key(node: &Checkpoint) -> (u8, RetentionRank, CheckpointId) {
        let tier = node.protection_tier();
        debug_assert!(tier <= Checkpoint::MAX_PROTECTION_TIER);
        (tier, node.retention_rank(), node.id)
    }

    #[inline]
    fn is_page_leaf_candidate(node: &Checkpoint) -> bool {
        node.ready && node.pins == 0 && node.child_count == 0 && !node.tail_pages.is_empty()
    }

    fn index_evictable(&mut self, node: &Checkpoint) {
        if Self::is_eviction_candidate(node) {
            let key = Self::node_eviction_key(node);
            let is_leaf = Self::is_page_leaf_candidate(node);
            let inserted = self.evictable.insert(key);
            debug_assert!(inserted);
            if is_leaf {
                let inserted_leaf = self.evictable_page_leaves.insert(key);
                debug_assert!(inserted_leaf);
            }
            let retire = node.last_use.max(node.ready_after);
            if retire <= self.completed {
                let inserted_imm = self.immediate_evictable.insert(key);
                debug_assert!(inserted_imm);
                if is_leaf {
                    let inserted_imm_leaf = self.immediate_page_leaves.insert(key);
                    debug_assert!(inserted_imm_leaf);
                }
            } else {
                let inserted_pending = self.pending_immediate.insert((retire, node.id));
                debug_assert!(inserted_pending);
            }
        }
    }

    fn unindex_evictable(&mut self, node: &Checkpoint) {
        if Self::is_eviction_candidate(node) {
            let key = Self::node_eviction_key(node);
            let is_leaf = Self::is_page_leaf_candidate(node);
            let removed = self.evictable.remove(&key);
            debug_assert!(removed);
            if is_leaf {
                let removed_leaf = self.evictable_page_leaves.remove(&key);
                debug_assert!(removed_leaf);
            }
            let retire = node.last_use.max(node.ready_after);
            if retire <= self.completed {
                let removed_imm = self.immediate_evictable.remove(&key);
                debug_assert!(removed_imm);
                if is_leaf {
                    let removed_imm_leaf = self.immediate_page_leaves.remove(&key);
                    debug_assert!(removed_imm_leaf);
                }
            } else {
                let removed_pending = self.pending_immediate.remove(&(retire, node.id));
                debug_assert!(removed_pending);
            }
        }
    }

    fn update_evictable_node(&mut self, id: CheckpointId, mutate: impl FnOnce(&mut Checkpoint)) {
        let completed = self.completed;
        let node = self.nodes.get_mut(&id).unwrap();
        let old = Self::is_eviction_candidate(node).then(|| {
            (
                Self::node_eviction_key(node),
                Self::is_page_leaf_candidate(node),
                node.last_use.max(node.ready_after),
            )
        });
        mutate(node);
        let new = Self::is_eviction_candidate(node).then(|| {
            (
                Self::node_eviction_key(node),
                Self::is_page_leaf_candidate(node),
                node.last_use.max(node.ready_after),
            )
        });
        let old_state = old.map(|(k, l, r)| (k, l, (r > completed).then_some(r)));
        let new_state = new.map(|(k, l, r)| (k, l, (r > completed).then_some(r)));
        if old_state == new_state {
            return;
        }
        if let Some((key, was_leaf, old_retire)) = old {
            let removed = self.evictable.remove(&key);
            debug_assert!(removed);
            if was_leaf {
                let removed_leaf = self.evictable_page_leaves.remove(&key);
                debug_assert!(removed_leaf);
            }
            if old_retire <= completed {
                let removed_imm = self.immediate_evictable.remove(&key);
                debug_assert!(removed_imm);
                if was_leaf {
                    let removed_imm_leaf = self.immediate_page_leaves.remove(&key);
                    debug_assert!(removed_imm_leaf);
                }
            } else {
                let removed_pending = self.pending_immediate.remove(&(old_retire, id));
                debug_assert!(removed_pending);
            }
        }
        if let Some((new_key, is_leaf, new_retire)) = new {
            let inserted = self.evictable.insert(new_key);
            debug_assert!(inserted);
            if is_leaf {
                let inserted_leaf = self.evictable_page_leaves.insert(new_key);
                debug_assert!(inserted_leaf);
            }
            if new_retire <= completed {
                let inserted_imm = self.immediate_evictable.insert(new_key);
                debug_assert!(inserted_imm);
                if is_leaf {
                    let inserted_imm_leaf = self.immediate_page_leaves.insert(new_key);
                    debug_assert!(inserted_imm_leaf);
                }
            } else {
                let inserted_pending = self.pending_immediate.insert((new_retire, id));
                debug_assert!(inserted_pending);
            }
        }
    }

    fn bump_last_use_and_parent(
        &mut self,
        id: CheckpointId,
        through: Fence,
    ) -> Option<CheckpointId> {
        let node = self.nodes.get_mut(&id).unwrap();
        let parent = node.parent;
        if through <= node.last_use {
            return parent;
        }
        let old_retire = node.last_use.max(node.ready_after);
        node.last_use = through;
        let new_retire = node.last_use.max(node.ready_after);
        if new_retire == old_retire
            || new_retire <= self.completed
            || !Self::is_eviction_candidate(node)
        {
            return parent;
        }
        let key = Self::node_eviction_key(node);
        let is_leaf = Self::is_page_leaf_candidate(node);
        if old_retire <= self.completed {
            let removed = self.immediate_evictable.remove(&key);
            debug_assert!(removed);
            if is_leaf {
                let removed_leaf = self.immediate_page_leaves.remove(&key);
                debug_assert!(removed_leaf);
            }
        } else {
            let removed_pending = self.pending_immediate.remove(&(old_retire, id));
            debug_assert!(removed_pending);
        }
        let inserted_pending = self.pending_immediate.insert((new_retire, id));
        debug_assert!(inserted_pending);
        parent
    }

    fn bump_ancestors_last_use(&mut self, mut cur: Option<CheckpointId>, through: Fence) {
        while let Some(cid) = cur {
            cur = self.bump_last_use_and_parent(cid, through);
        }
    }

    /// Permanently demote reused checkpoints whose elapsed retirements since their last
    /// reuse hit have turned over either both the ready-page footprint and ready-checkpoint
    /// count, or twice the ready-checkpoint count under snapshot-bound pressure.
    fn demote_expired_reused(&mut self, page_horizon: u64, node_horizon: u64) {
        if self.reused_by_node_epoch.is_empty() || self.evicted_checkpoints < node_horizon {
            return;
        }
        let evicted_pages = self.evicted_pages;
        let evicted_checkpoints = self.evicted_checkpoints;
        let snapshot_horizon = node_horizon.saturating_mul(2);
        let cutoff = evicted_checkpoints - node_horizon;
        let mut demoted = Vec::new();
        for &(reused_at_nodes, id) in self
            .reused_by_node_epoch
            .range(..=(cutoff, CheckpointId::new(u64::MAX)))
        {
            let node = &self.nodes[&id];
            debug_assert!(node.reused);
            debug_assert_eq!(node.reused_at_evicted_nodes, reused_at_nodes);
            let page_turnover = evicted_pages.saturating_sub(node.reused_at_evicted_pages);
            let node_turnover = evicted_checkpoints.saturating_sub(reused_at_nodes);
            if (page_turnover >= page_horizon && node_turnover >= node_horizon)
                || node_turnover >= snapshot_horizon
            {
                demoted.push((reused_at_nodes, id));
            }
        }
        for (reused_at_nodes, id) in demoted {
            self.reused_by_node_epoch.remove(&(reused_at_nodes, id));
            self.update_evictable_node(id, |node| {
                node.reused = false;
                node.published_children = node.child_count.min(2) as u8;
            });
        }
    }

    pub(crate) fn eviction_key(&self, node: &Checkpoint) -> (u8, RetentionRank, CheckpointId) {
        Self::node_eviction_key(node)
    }

    /// Refresh this snapshot's demand; sharing ancestor pages does not reuse their snapshots.
    pub fn touch(&mut self, id: CheckpointId, use_epoch: u64) -> Result<()> {
        if use_epoch > self.checkpoint(id)?.accessed {
            self.update_evictable_node(id, |node| {
                node.accessed = use_epoch;
            });
        }
        Ok(())
    }

    /// Refresh demand recency and record a cross-request prefix reuse hit.
    pub fn touch_hit(&mut self, id: CheckpointId, use_epoch: u64) -> Result<()> {
        let old_entry = {
            let node = self.checkpoint(id)?;
            node.reused.then_some((node.reused_at_evicted_nodes, id))
        };
        let evicted_pages = self.evicted_pages;
        let evicted_checkpoints = self.evicted_checkpoints;
        let needs_epoch_update = old_entry != Some((evicted_checkpoints, id));
        if needs_epoch_update && let Some(entry) = old_entry {
            self.reused_by_node_epoch.remove(&entry);
        }
        self.update_evictable_node(id, |node| {
            if use_epoch > node.accessed {
                node.accessed = use_epoch;
            }
            node.reused = true;
            node.reused_at_evicted_pages = evicted_pages;
            node.reused_at_evicted_nodes = evicted_checkpoints;
        });
        if needs_epoch_update {
            self.reused_by_node_epoch.insert((evicted_checkpoints, id));
        }
        Ok(())
    }

    pub fn promote(&mut self, id: CheckpointId, role: RetentionRole, use_epoch: u64) -> Result<()> {
        let node = self.checkpoint(id)?;
        if use_epoch > node.accessed || role > node.role {
            self.update_evictable_node(id, |node| {
                if use_epoch > node.accessed {
                    node.accessed = use_epoch;
                }
                if role > node.role {
                    node.role = role;
                }
            });
        }
        Ok(())
    }

    pub fn publish_with_retention(
        &mut self,
        history: &PrefixHistory,
        proposal: &Publication,
        role: RetentionRole,
        use_epoch: u64,
    ) -> Result<PublishResult> {
        self.publish_with_retention_with_hit(history, proposal, role, use_epoch, true)
    }

    #[inline]
    fn rollback_owned_pages(&mut self, pages: &[PageId]) {
        for &page in pages {
            self.owned_pages.remove(&page);
        }
    }

    pub(crate) fn publish_with_retention_with_hit(
        &mut self,
        history: &PrefixHistory,
        proposal: &Publication,
        role: RetentionRole,
        use_epoch: u64,
        record_existing_hit: bool,
    ) -> Result<PublishResult> {
        self.history_matches(history)?;
        let prefix = history.key_at(proposal.consumed_tokens).ok_or(
            "checkpoint endpoint must be an existing nonempty prefix in the supplied history",
        )?;
        let bucket = history.bucket_at(proposal.consumed_tokens).ok_or(
            "checkpoint endpoint has no aligned hash-block boundary in the supplied history",
        )?;
        if proposal.consumed_tokens == 0
            || proposal.snapshot.consumed_tokens != proposal.consumed_tokens
        {
            return Err(
                "snapshot consumed-token length must exactly equal the checkpoint endpoint".into(),
            );
        }
        let parent_len = if let Some(id) = proposal.parent {
            let parent = self.checkpoint(id)?;
            if !parent.ready {
                return Err("checkpoint parent is not GPU-ready".into());
            }
            if history.key_at(parent.prefix.consumed_tokens) != Some(parent.prefix) {
                return Err("checkpoint parent does not match the supplied prefix history".into());
            }
            let len = parent.prefix.consumed_tokens;
            // Verify every ancestor exists before any mutation, matching prior `self.chain(id)?`.
            let mut cur = parent.parent;
            while let Some(anc) = cur {
                cur = self.checkpoint(anc)?.parent;
            }
            len
        } else {
            0
        };
        let tail_tokens = proposal
            .consumed_tokens
            .checked_sub(parent_len)
            .ok_or("checkpoint endpoint precedes its parent")?;
        if tail_tokens == 0
            || proposal.consumed_tokens / self.page_tokens as u64
                - parent_len / self.page_tokens as u64
                != proposal.tail_pages.len() as u64
        {
            return Err(
                "checkpoint must extend its parent and transfer exactly the additional complete pages"
                    .into(),
            );
        }
        let mut marked_pages = 0usize;
        for &page in &proposal.tail_pages {
            if page.0 >= self.page_capacity || !self.owned_pages.insert(page) {
                self.rollback_owned_pages(&proposal.tail_pages[..marked_pages]);
                return Err(
                    "checkpoint tail pages are out of capacity, duplicated, or already owned"
                        .into(),
                );
            }
            marked_pages += 1;
        }
        let marked = &proposal.tail_pages[..marked_pages];
        let pre_commit: Result<Option<PublishResult>> = (|| {
            if proposal.snapshot.id.0 >= self.snapshot_capacity
                || self.owned_snapshots.contains(&proposal.snapshot.id)
            {
                return Err("checkpoint snapshot is out of capacity or already owned".into());
            }
            if let Some(id) = self.prefixes.get(&prefix).copied() {
                if record_existing_hit {
                    let old_entry = {
                        let node = &self.nodes[&id];
                        node.reused.then_some((node.reused_at_evicted_nodes, id))
                    };
                    let evicted_pages = self.evicted_pages;
                    let evicted_checkpoints = self.evicted_checkpoints;
                    let needs_epoch_update = old_entry != Some((evicted_checkpoints, id));
                    if needs_epoch_update && let Some(entry) = old_entry {
                        self.reused_by_node_epoch.remove(&entry);
                    }
                    self.update_evictable_node(id, |node| {
                        if use_epoch > node.accessed {
                            node.accessed = use_epoch;
                        }
                        if role > node.role {
                            node.role = role;
                        }
                        node.reused = true;
                        node.reused_at_evicted_pages = evicted_pages;
                        node.reused_at_evicted_nodes = evicted_checkpoints;
                    });
                    if needs_epoch_update {
                        self.reused_by_node_epoch.insert((evicted_checkpoints, id));
                    }
                } else {
                    self.promote(id, role, use_epoch)?;
                }
                let ready = self.nodes[&id].ready;
                self.bump_ancestors_last_use(proposal.parent, proposal.ready_after);
                return Ok(Some(PublishResult::Existing { id, ready }));
            }
            if self.next_id.checked_add(1).is_none() {
                return Err("checkpoint ID counter exhausted".into());
            }
            Ok(None)
        })();
        match pre_commit {
            Ok(Some(existing)) => {
                self.rollback_owned_pages(marked);
                return Ok(existing);
            }
            Err(err) => {
                self.rollback_owned_pages(marked);
                return Err(err);
            }
            Ok(None) => {}
        }
        // Inherit reuse protection only along a non-shared lineage (`published_children < 2`).
        // Once a checkpoint has fanned out into a shared branch anchor (such as a multi-session
        // system prompt), brand-new cold arrivals attaching beneath it start in the probationary
        // tier rather than immediately displacing active multi-turn sessions.
        let inherited_reuse = proposal.parent.is_some_and(|parent_id| {
            let parent = &self.nodes[&parent_id];
            self.is_protected(parent)
                && parent.published_children < 2
                && parent_len.saturating_mul(2) >= tail_tokens
        });
        let Some(next_id) = self.next_id.checked_add(1) else {
            self.rollback_owned_pages(marked);
            return Err("checkpoint ID counter exhausted".into());
        };
        let id = CheckpointId::new(self.next_id);
        let ready = proposal.ready_after <= self.completed;
        let node = Checkpoint {
            id,
            parent: proposal.parent,
            prefix,
            bucket,
            tail_pages: proposal.tail_pages.clone(),
            snapshot: proposal.snapshot.id,
            ready_after: proposal.ready_after,
            ready,
            last_use: proposal.ready_after,
            child_count: 0,
            only_child: None,
            direct_pins: 0,
            pins: 0,
            accessed: use_epoch,
            role,
            reused: inherited_reuse,
            published_children: 0,
            reused_at_evicted_pages: self.evicted_pages,
            reused_at_evicted_nodes: self.evicted_checkpoints,
        };
        self.next_id = next_id;
        self.owned_snapshots.insert(proposal.snapshot.id);
        if let Some(parent) = proposal.parent {
            let mut promoted_pair: Option<(CheckpointId, CheckpointId)> = None;
            let mut already_branched = false;
            self.update_evictable_node(parent, |parent_node| {
                let prev_only = parent_node.only_child;
                parent_node.child_count += 1;
                parent_node.published_children =
                    parent_node.published_children.saturating_add(1).min(2);
                match parent_node.child_count {
                    1 => parent_node.only_child = Some(id),
                    2 => {
                        parent_node.only_child = None;
                        promoted_pair = Some((
                            prev_only.expect("single-child parent must track its lone child"),
                            id,
                        ));
                    }
                    _ => {
                        parent_node.only_child = None;
                        already_branched = true;
                    }
                }
            });
            if let Some((first, second)) = promoted_pair {
                self.children.insert(parent, vec![first, second]);
            } else if already_branched {
                self.children
                    .get_mut(&parent)
                    .expect("branched parent must track its children")
                    .push(id);
            }
        }
        self.bump_ancestors_last_use(proposal.parent, proposal.ready_after);
        self.prefixes.insert(prefix, id);
        self.count(&node);
        if ready {
            self.index_ready_bucket(node.bucket_key(), node.bucket_offset());
        } else {
            self.pending_ready
                .entry(node.ready_after)
                .or_default()
                .push(id);
        }
        if inherited_reuse {
            self.reused_by_node_epoch
                .insert((node.reused_at_evicted_nodes, id));
        }
        self.index_evictable(&node);
        self.nodes.insert(id, node);
        Ok(PublishResult::Created { id, ready })
    }

    pub fn lookup(&self, history: &PrefixHistory) -> Result<Lookup> {
        self.history_matches(history)?;
        let max_tokens = history.token_count();
        if max_tokens == 0 || self.ready_by_bucket.is_empty() {
            return Ok(Lookup::default());
        }
        let max_aligned = max_tokens - max_tokens % HASH_BLOCK_TOKENS as u64;
        let boundaries = history.bucket_boundaries();
        for (&aligned, _) in self.ready_blocks.range(..=max_aligned).rev() {
            let block_index = (aligned / HASH_BLOCK_TOKENS as u64) as usize;
            let boundary = boundaries[block_index];
            let Some(bucket) = self.ready_by_bucket.get(&boundary) else {
                continue;
            };
            let max_offset = (max_tokens - aligned).min((HASH_BLOCK_TOKENS - 1) as u64) as u32;
            let mut mask = bucket.mask & (u64::MAX >> (63 - max_offset));
            while mask != 0 {
                let offset = 63 - mask.leading_zeros();
                mask &= !(1u64 << offset);
                let consumed = aligned + u64::from(offset);
                let key = if offset == 0 {
                    boundary
                } else {
                    history
                        .key_at(consumed)
                        .expect("offset <= max_tokens must produce a prefix key")
                };
                if let Some(&id) = self.prefixes.get(&key) {
                    let node = &self.nodes[&id];
                    if node.ready {
                        return Ok(Lookup {
                            checkpoint: Some(id),
                            consumed_tokens: node.prefix.consumed_tokens,
                            pages: self.page_chain(id)?,
                            snapshot: Some(node.snapshot),
                        });
                    }
                }
            }
        }
        Ok(Lookup::default())
    }

    /// Returns all ready resident checkpoint consumed-token lengths matching `history`,
    /// sorted ascending with no duplicates.
    pub fn matching_prefix_lengths(&self, history: &PrefixHistory) -> Result<Vec<u64>> {
        self.history_matches(history)?;
        let max_tokens = history.token_count();
        if max_tokens == 0 || self.ready_by_bucket.is_empty() {
            return Ok(Vec::new());
        }
        let max_aligned = max_tokens - max_tokens % HASH_BLOCK_TOKENS as u64;
        let boundaries = history.bucket_boundaries();
        let mut lengths = Vec::new();
        for (&aligned, _) in self.ready_blocks.range(..=max_aligned) {
            let block_index = (aligned / HASH_BLOCK_TOKENS as u64) as usize;
            let boundary = boundaries[block_index];
            let Some(bucket) = self.ready_by_bucket.get(&boundary) else {
                continue;
            };
            let max_offset = (max_tokens - aligned).min((HASH_BLOCK_TOKENS - 1) as u64) as u32;
            let mut mask = bucket.mask & (u64::MAX >> (63 - max_offset));
            while mask != 0 {
                let offset = mask.trailing_zeros();
                mask &= mask - 1;
                let consumed = aligned + u64::from(offset);
                let key = if offset == 0 {
                    boundary
                } else {
                    history
                        .key_at(consumed)
                        .expect("offset <= max_tokens must produce a prefix key")
                };
                if let Some(&id) = self.prefixes.get(&key)
                    && self.nodes[&id].ready
                {
                    lengths.push(consumed);
                }
            }
        }
        Ok(lengths)
    }

    /// Resolves the ready resident checkpoint matching `history` at the exact
    /// `consumed_tokens` length, or returns [`Lookup::default()`] if none is ready.
    pub fn lookup_at(&self, history: &PrefixHistory, consumed_tokens: u64) -> Result<Lookup> {
        self.history_matches(history)?;
        if consumed_tokens == 0 {
            return Ok(Lookup::default());
        }
        let Some(key) = history.key_at(consumed_tokens) else {
            return Ok(Lookup::default());
        };
        let Some(&id) = self.prefixes.get(&key) else {
            return Ok(Lookup::default());
        };
        let Some(node) = self.nodes.get(&id) else {
            return Ok(Lookup::default());
        };
        if !node.ready {
            return Ok(Lookup::default());
        }
        Ok(Lookup {
            checkpoint: Some(id),
            consumed_tokens: node.prefix.consumed_tokens,
            pages: self.page_chain(id)?,
            snapshot: Some(node.snapshot),
        })
    }

    pub fn page_chain(&self, id: CheckpointId) -> Result<Vec<PageId>> {
        let mut inline = [CheckpointId::new(0); 16];
        let mut inline_len = 0usize;
        let mut overflow: Vec<CheckpointId> = Vec::new();
        let mut total_pages = 0usize;
        let mut next = Some(id);
        while let Some(cid) = next {
            let checkpoint = self.checkpoint(cid)?;
            total_pages += checkpoint.tail_pages.len();
            if inline_len < inline.len() && overflow.is_empty() {
                inline[inline_len] = cid;
                inline_len += 1;
            } else {
                if overflow.is_empty() {
                    overflow.reserve(inline_len + 8);
                    overflow.extend_from_slice(&inline[..inline_len]);
                }
                overflow.push(cid);
            }
            next = checkpoint.parent;
        }
        let mut pages = Vec::with_capacity(total_pages);
        let chain = if overflow.is_empty() {
            &inline[..inline_len]
        } else {
            overflow.as_slice()
        };
        for &ancestor in chain.iter().rev() {
            pages.extend_from_slice(&self.nodes[&ancestor].tail_pages);
        }
        Ok(pages)
    }

    pub fn pin(&mut self, id: CheckpointId) -> Result<()> {
        let node = self.checkpoint(id)?;
        if !node.ready {
            return Err("cannot pin a checkpoint before GPU readiness".into());
        }
        if node.direct_pins == u64::MAX || node.pins == u64::MAX {
            return Err("checkpoint reference count exhausted".into());
        }
        let was_unpinned = node.direct_pins == 0;
        let mut cur = node.parent;
        while let Some(anc) = cur {
            let anc_node = self.checkpoint(anc)?;
            if anc_node.pins == u64::MAX {
                return Err("checkpoint reference count exhausted".into());
            }
            cur = anc_node.parent;
        }
        if was_unpinned {
            self.direct_pinned_checkpoints += 1;
            let inserted = self.direct_pinned.insert(id);
            debug_assert!(inserted);
        }
        let mut parent = None;
        self.update_evictable_node(id, |node| {
            node.direct_pins += 1;
            node.pins += 1;
            parent = node.parent;
        });
        while let Some(anc) = parent {
            let anc_node = self.nodes.get_mut(&anc).unwrap();
            anc_node.pins += 1;
            parent = anc_node.parent;
        }
        Ok(())
    }

    pub fn unpin(&mut self, id: CheckpointId) -> Result<()> {
        let node = self.checkpoint(id)?;
        if node.direct_pins == 0 {
            return Err("checkpoint has no direct pin to release".into());
        }
        let now_unpinned = node.direct_pins == 1;
        let mut cur = node.parent;
        while let Some(anc) = cur {
            cur = self.checkpoint(anc)?.parent;
        }
        if now_unpinned {
            self.direct_pinned_checkpoints -= 1;
            let removed = self.direct_pinned.remove(&id);
            debug_assert!(removed);
        }
        let mut parent = None;
        self.update_evictable_node(id, |node| {
            node.direct_pins -= 1;
            node.pins -= 1;
            parent = node.parent;
        });
        while let Some(anc) = parent {
            let anc_node = self.nodes.get_mut(&anc).unwrap();
            anc_node.pins -= 1;
            parent = anc_node.parent;
        }
        Ok(())
    }

    /// Record GPU reads before submission; pinning alone does not track GPU use.
    pub fn mark_used(&mut self, id: CheckpointId, through: Fence) -> Result<()> {
        let node = self.checkpoint(id)?;
        if !node.ready {
            return Err("cannot use a checkpoint before GPU readiness".into());
        }
        let mut cur = node.parent;
        while let Some(anc) = cur {
            cur = self.checkpoint(anc)?.parent;
        }
        self.bump_ancestors_last_use(Some(id), through);
        Ok(())
    }

    fn retire_leaf(&mut self, id: CheckpointId) -> RetiredResources {
        let page_horizon = self.ready_tail_pages.max(1) as u64;
        let node_horizon = self.ready_checkpoints.max(1) as u64;
        let node = self.nodes.remove(&id).unwrap();
        self.unindex_evictable(&node);
        self.uncount(&node);
        if node.reused {
            self.reused_by_node_epoch
                .remove(&(node.reused_at_evicted_nodes, id));
        }
        if node.ready {
            self.unindex_ready_bucket(node.bucket_key(), node.bucket_offset());
            self.evicted_pages = self
                .evicted_pages
                .saturating_add(node.tail_pages.len() as u64);
            self.evicted_checkpoints = self.evicted_checkpoints.saturating_add(1);
            self.demote_expired_reused(page_horizon, node_horizon);
        } else {
            self.remove_pending_ready(node.ready_after, id);
        }
        self.prefixes.remove(&node.prefix);
        debug_assert!(!self.children.contains_key(&id));
        if let Some(parent) = node.parent {
            let only_child = if let Some(kids) = self.children.get_mut(&parent) {
                let pos = kids
                    .iter()
                    .position(|child| *child == id)
                    .expect("retired leaf missing from parent's child list");
                kids.swap_remove(pos);
                if kids.len() == 1 {
                    let remaining = kids[0];
                    self.children.remove(&parent);
                    Some(remaining)
                } else {
                    None
                }
            } else {
                debug_assert_eq!(self.nodes[&parent].only_child, Some(id));
                None
            };
            let node_ready = node.ready;
            self.update_evictable_node(parent, |parent_node| {
                parent_node.child_count -= 1;
                if !node_ready {
                    parent_node.published_children = parent_node
                        .published_children
                        .saturating_sub(1)
                        .max(parent_node.child_count.min(2) as u8);
                }
                parent_node.only_child = only_child;
            });
            debug_assert_eq!(
                self.nodes[&parent].child_count,
                if self.nodes[&parent].only_child.is_some() {
                    1
                } else {
                    self.children.get(&parent).map_or(0, Vec::len)
                }
            );
        }
        let retired = RetiredResources {
            checkpoint: id,
            key: node.prefix,
            heir: None,
            pages: node.tail_pages,
            snapshot: node.snapshot,
            retire_after: node.last_use.max(node.ready_after),
        };
        self.retirement.push(retired.clone());
        retired
    }

    fn compact_ancestor(&mut self, id: CheckpointId) -> RetiredResources {
        let page_horizon = self.ready_tail_pages.max(1) as u64;
        let node_horizon = self.ready_checkpoints.max(1) as u64;
        let node = self.nodes.remove(&id).unwrap();
        self.unindex_evictable(&node);
        let moved_pages = node.tail_pages.len();
        // The ancestor leaves the counts, while its pages stay cached in its heir.
        self.uncount(&node);
        self.tail_pages += moved_pages;
        if node.reused {
            self.reused_by_node_epoch
                .remove(&(node.reused_at_evicted_nodes, id));
        }
        debug_assert!(node.ready);
        self.unindex_ready_bucket(node.bucket_key(), node.bucket_offset());
        let (heir, child_ready) = {
            let heir = node
                .only_child
                .expect("single-child ancestor must track its heir");
            debug_assert!(!self.children.contains_key(&id));
            let tail_pages = node.tail_pages;
            let node_parent = node.parent;
            let node_pins = node.pins;
            let node_direct_pins = node.direct_pins;
            let node_child_count = node.child_count;
            let inherited_last_use = node.last_use.max(node.ready_after);
            let mut child_ready = false;
            self.update_evictable_node(heir, |child| {
                debug_assert_eq!(child.parent, Some(id));
                debug_assert_eq!(node_direct_pins, 0);
                debug_assert_eq!(node_child_count, 1);
                debug_assert_eq!(node_pins, child.pins);
                let mut pages = tail_pages;
                pages.append(&mut child.tail_pages);
                child.tail_pages = pages;
                child.parent = node_parent;
                // Transferred pages retain outstanding reads from the removed ancestor.
                child.last_use = child.last_use.max(inherited_last_use);
                child_ready = child.ready;
            });
            (heir, child_ready)
        };
        if let Some(parent) = node.parent {
            let parent_node = self.nodes.get_mut(&parent).unwrap();
            if parent_node.only_child == Some(id) {
                parent_node.only_child = Some(heir);
            } else {
                let kids = self
                    .children
                    .get_mut(&parent)
                    .expect("branched parent of compacted checkpoint must track its children");
                let slot = kids
                    .iter_mut()
                    .find(|child| **child == id)
                    .expect("compacted checkpoint missing from parent's child list");
                *slot = heir;
            }
        }
        if child_ready {
            self.ready_tail_pages += moved_pages;
        }
        if node.ready {
            self.evicted_checkpoints = self.evicted_checkpoints.saturating_add(1);
            self.demote_expired_reused(page_horizon, node_horizon);
        }
        self.prefixes.remove(&node.prefix);
        let retired = RetiredResources {
            checkpoint: id,
            key: node.prefix,
            heir: Some(heir),
            pages: Vec::new(),
            snapshot: node.snapshot,
            retire_after: node.last_use.max(node.ready_after),
        };
        self.retirement.push(retired.clone());
        retired
    }

    pub fn cancel_publication(&mut self, id: CheckpointId) -> Result<RetiredResources> {
        let node = self.checkpoint(id)?;
        if node.ready || node.pins != 0 || node.child_count != 0 {
            return Err(
                "only an unpublished, unreferenced leaf publication can be cancelled".into(),
            );
        }
        Ok(self.retire_leaf(id))
    }

    fn is_eviction_candidate(node: &Checkpoint) -> bool {
        node.ready
            && ((node.pins == 0 && node.child_count == 0)
                || (node.direct_pins == 0 && node.child_count == 1))
    }

    fn immediate_eviction_candidates(&self) -> impl Iterator<Item = &Checkpoint> {
        self.immediate_evictable
            .iter()
            .map(|&(_, _, id)| &self.nodes[&id])
    }

    fn budget_cost_for(
        &self,
        node: &Checkpoint,
        below: Option<RetentionRank>,
        protected_token_budget: Option<u64>,
        role_preserving: bool,
    ) -> Option<u64> {
        match (below, protected_token_budget) {
            (Some(rank), Some(budget)) => {
                let tokens = if role_preserving
                    || (node.child_count == 0
                        && node.role == RetentionRole::Endpoint
                        && node.parent.is_some())
                {
                    0
                } else {
                    self.age_discounted_protected_tokens(node, rank)
                };
                (tokens <= budget).then_some(tokens)
            }
            _ => Some(0),
        }
    }

    fn first_eligible_in_index(
        &self,
        index: &BTreeSet<(u8, RetentionRank, CheckpointId)>,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_token_budget: Option<u64>,
    ) -> Option<(CheckpointId, u64)> {
        let track_role_preserving = below.is_some() && protected_token_budget.is_some();
        if let Some(rank) = below {
            let min_rank = RetentionRank {
                use_epoch: 0,
                role: RetentionRole::Endpoint,
                consumed_tokens: 0,
            };
            for tier in 0u8..=Checkpoint::MAX_PROTECTION_TIER {
                let start = (tier, min_rank, CheckpointId::new(0));
                let end = (tier, rank, CheckpointId::new(self.next_id));
                for &(_, _, id) in index.range(start..end) {
                    let node = &self.nodes[&id];
                    debug_assert!(
                        !immediate || node.last_use.max(node.ready_after) <= self.completed
                    );
                    let role_preserving = track_role_preserving && self.is_role_preserving(node);
                    if let Some(cost) =
                        self.budget_cost_for(node, below, protected_token_budget, role_preserving)
                    {
                        return Some((id, cost));
                    }
                }
            }
            None
        } else {
            for &(_, _, id) in index {
                let node = &self.nodes[&id];
                debug_assert!(!immediate || node.last_use.max(node.ready_after) <= self.completed);
                let role_preserving = track_role_preserving && self.is_role_preserving(node);
                if let Some(cost) =
                    self.budget_cost_for(node, below, protected_token_budget, role_preserving)
                {
                    return Some((id, cost));
                }
            }
            None
        }
    }

    fn age_discounted_protected_tokens(&self, node: &Checkpoint, rank: RetentionRank) -> u64 {
        let parent_tokens = node
            .parent
            .and_then(|parent| self.nodes.get(&parent))
            .map_or(0, |parent| parent.prefix.consumed_tokens);
        let leaf_tokens = node.prefix.consumed_tokens.saturating_sub(parent_tokens);
        let age = rank.use_epoch.saturating_sub(node.accessed);
        leaf_tokens / age.saturating_add(1)
    }

    fn is_role_preserving(&self, node: &Checkpoint) -> bool {
        node.child_count != 0
            && (node.role == RetentionRole::Endpoint
                || node
                    .only_child
                    .and_then(|child_id| self.nodes.get(&child_id))
                    .is_some_and(|child| child.role >= node.role))
    }

    fn eligible_eviction_candidates(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_token_budget: Option<u64>,
        track_role_preserving: bool,
    ) -> impl Iterator<Item = (&Checkpoint, u64, bool)> {
        let index = if immediate {
            &self.immediate_evictable
        } else {
            &self.evictable
        };
        index
            .iter()
            .map(|&(_, _, id)| &self.nodes[&id])
            .filter(move |node| {
                debug_assert!(!immediate || node.last_use.max(node.ready_after) <= self.completed);
                below.is_none_or(|rank| {
                    (node.retention_rank(), node.id.value()) < (rank, self.next_id)
                })
            })
            .filter_map(move |node| {
                let role_preserving = track_role_preserving && self.is_role_preserving(node);
                let cost = match (below, protected_token_budget) {
                    (Some(rank), Some(budget)) => {
                        let tokens = if role_preserving
                            || (node.child_count == 0
                                && node.role == RetentionRole::Endpoint
                                && node.parent.is_some())
                        {
                            0
                        } else {
                            self.age_discounted_protected_tokens(node, rank)
                        };
                        if tokens > budget {
                            return None;
                        }
                        tokens
                    }
                    _ => 0,
                };
                Some((node, cost, role_preserving))
            })
    }

    pub(crate) fn evictable_snapshots(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_token_budget: Option<u64>,
    ) -> impl Iterator<Item = SnapshotId> {
        let track_role_preserving = below.is_some() && protected_token_budget.is_some();
        self.eligible_eviction_candidates(
            below,
            immediate,
            protected_token_budget,
            track_role_preserving,
        )
        .map(|(node, _, _)| node.snapshot)
    }

    fn select_eviction_candidate<K: Ord>(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_token_budget: Option<u64>,
        priority_uses_role_preserving: bool,
        mut priority: impl FnMut(&Checkpoint, bool) -> K,
    ) -> Option<(CheckpointId, u64)> {
        let track_role_preserving =
            priority_uses_role_preserving || (below.is_some() && protected_token_budget.is_some());
        self.eligible_eviction_candidates(
            below,
            immediate,
            protected_token_budget,
            track_role_preserving,
        )
        .min_by_key(|(node, _, role_preserving)| {
            (priority(node, *role_preserving), self.eviction_key(node))
        })
        .map(|(node, cost, _)| (node.id, cost))
    }

    pub(crate) fn eviction_candidate_with_priority<K: Ord>(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_token_budget: Option<u64>,
        priority: impl FnMut(&Checkpoint, bool) -> K,
    ) -> Option<(CheckpointId, u64)> {
        self.select_eviction_candidate(below, immediate, protected_token_budget, true, priority)
    }

    pub(crate) fn eviction_candidate_within_budget(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_token_budget: Option<u64>,
    ) -> Option<(CheckpointId, u64)> {
        let index = if immediate {
            &self.immediate_evictable
        } else {
            &self.evictable
        };
        self.first_eligible_in_index(index, below, immediate, protected_token_budget)
    }

    /// Selects a victim under dedicated (non-aliased) KV page pressure.
    ///
    /// Prefers unpinned leaves owning KV tail pages (`evictable_page_leaves` or
    /// `immediate_page_leaves`, O(log N) in ascending `(protection_tier, retention_rank, id)`
    /// order, which matches `page_pressure_victim_priority` for `can_free_page == true` leaves)
    /// over zero-page leaves and single-child interior compactions. When `skip_pinned_ancestors`
    /// is true, skips `pins > 0` single-child interior checkpoints that cannot free KV pages
    /// while their pinned descendants remain active.
    pub(crate) fn eviction_candidate_dedicated_page_pressure(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_token_budget: Option<u64>,
        skip_pinned_ancestors: bool,
    ) -> Option<(CheckpointId, u64)> {
        let leaf_index = if immediate {
            &self.immediate_page_leaves
        } else {
            &self.evictable_page_leaves
        };
        if let Some(leaf) =
            self.first_eligible_in_index(leaf_index, below, immediate, protected_token_budget)
        {
            return Some(leaf);
        }
        self.eligible_eviction_candidates(below, immediate, protected_token_budget, true)
            .filter(|(node, _, _)| !skip_pinned_ancestors || node.pins == 0)
            .min_by_key(|(node, _, role_preserving)| {
                (
                    (
                        node.protection_tier(),
                        node.retention_rank().use_epoch,
                        !*role_preserving,
                    ),
                    self.eviction_key(node),
                )
            })
            .map(|(node, cost, _)| (node.id, cost))
    }

    pub(crate) fn eviction_candidate(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
    ) -> Option<CheckpointId> {
        self.eviction_candidate_within_budget(below, immediate, None)
            .map(|(id, _)| id)
    }

    pub(crate) fn evict_checkpoint(&mut self, id: CheckpointId) -> Result<RetiredResources> {
        let Some(node) = self.nodes.get(&id) else {
            return Err("checkpoint is pinned or required by cache branches".into());
        };
        if !Self::is_eviction_candidate(node) {
            return Err("checkpoint is pinned or required by cache branches".into());
        }
        Ok(if node.child_count == 0 {
            self.retire_leaf(id)
        } else {
            self.compact_ancestor(id)
        })
    }

    /// Retire removable checkpoints preferring un-reused entries before actively
    /// reused checkpoints, ordered by demand recency and retention role within
    /// each tier. Only advance_completed permits reuse of the returned storage.
    pub fn evict(&mut self, target: EvictionTarget) -> EvictionReport {
        let mut report = EvictionReport::default();
        while report.pages_scheduled < target.pages || report.snapshots_scheduled < target.snapshots
        {
            let Some(id) = self.eviction_candidate(None, false) else {
                break;
            };
            let retired = self.evict_checkpoint(id).unwrap();
            report.pages_scheduled += retired.pages.len();
            report.snapshots_scheduled += 1;
            report.retired.push(retired);
            if target.pages != 0 && report.snapshots_scheduled >= target.snapshots {
                break;
            }
        }
        report
    }

    /// Retire every removable ready checkpoint (unpinned leaves and compactable ancestors)
    /// in bottom-up worklist order seeded directly from `self.evictable` without disturbing
    /// pinned entries or bypassing GPU read retirement fences.
    pub fn evict_all_unpinned(&mut self) -> EvictionReport {
        let mut report = EvictionReport::default();
        if self.evictable.is_empty() {
            return report;
        }
        let mut worklist: Vec<CheckpointId> = self.evictable.iter().map(|&(_, _, id)| id).collect();
        while let Some(id) = worklist.pop() {
            let Some((ready, pins, direct_pins, child_count, parent)) =
                self.nodes.get(&id).map(|node| {
                    (
                        node.ready,
                        node.pins,
                        node.direct_pins,
                        node.child_count,
                        node.parent,
                    )
                })
            else {
                continue;
            };
            if !ready {
                continue;
            }
            let retired = if pins == 0 && child_count == 0 {
                let retired = self.retire_leaf(id);
                if let Some(parent_id) = parent {
                    worklist.push(parent_id);
                }
                retired
            } else if direct_pins == 0 && child_count == 1 {
                let retired = self.compact_ancestor(id);
                let heir = retired.heir.expect("compact_ancestor must report heir");
                if let Some(parent_id) = parent {
                    worklist.push(parent_id);
                }
                worklist.push(heir);
                retired
            } else {
                continue;
            };
            report.pages_scheduled += retired.pages.len();
            report.snapshots_scheduled += 1;
            report.retired.push(retired);
        }
        report
    }

    /// Populates `surviving` with the set of checkpoints whose subtrees contain at least
    /// one immovable node (`!ready`, `direct_pins > 0`, or the optional tentatively pinned
    /// `target`), mapped to the number of direct children in that set.
    ///
    /// Every ready checkpoint absent from this map lies in a completely unpinned,
    /// ready subtree and evaporates (reclaiming both its snapshot and its tail pages).
    /// Every ready checkpoint present in this map retains its tail pages (directly or
    /// compacted into a surviving descendant), and its snapshot is reclaimed via
    /// ancestor compaction iff `direct_pins == 0 && Some(cid) != target && surviving_children == 1`.
    fn fill_surviving_children(
        &self,
        target: Option<CheckpointId>,
        surviving: &mut HashMap<CheckpointId, u32>,
    ) {
        surviving.clear();
        let seed_bound = self
            .direct_pinned
            .len()
            .saturating_add(self.unready_checkpoints)
            .saturating_add(usize::from(target.is_some()));
        if surviving.capacity() < seed_bound {
            surviving.reserve(seed_bound);
        }
        let mut mark_immovable = |start: CheckpointId| {
            if surviving.contains_key(&start) {
                return;
            }
            surviving.insert(start, 0);
            let mut cur = start;
            while let Some(parent) = self.nodes[&cur].parent {
                if let Some(count) = surviving.get_mut(&parent) {
                    *count += 1;
                    break;
                }
                surviving.insert(parent, 1);
                cur = parent;
            }
        };
        if let Some(id) = target {
            mark_immovable(id);
        }
        for &pinned_id in &self.direct_pinned {
            mark_immovable(pinned_id);
        }
        for ids in self.pending_ready.values() {
            for &unready_id in ids {
                mark_immovable(unready_id);
            }
        }
    }

    fn reclaimable_counts_from_surviving(
        &self,
        target: Option<CheckpointId>,
        surviving: &HashMap<CheckpointId, u32>,
    ) -> (usize, usize) {
        let mut kept_ready_pages = 0usize;
        let mut kept_ready_snapshots = 0usize;
        for (&cid, &surviving_children) in surviving {
            let node = &self.nodes[&cid];
            if !node.ready {
                continue;
            }
            kept_ready_pages += node.tail_pages.len();
            if node.direct_pins > 0 || target == Some(cid) || surviving_children != 1 {
                kept_ready_snapshots += 1;
            }
        }
        debug_assert!(kept_ready_pages <= self.ready_tail_pages);
        debug_assert!(kept_ready_snapshots <= self.ready_checkpoints);
        (
            self.ready_tail_pages - kept_ready_pages,
            self.ready_checkpoints - kept_ready_snapshots,
        )
    }

    /// Exact `(pages, snapshots)` that `evict` could retire if `pin(id)` had happened,
    /// computed in `O(|surviving|)` without scanning unrelated cache entries or
    /// allocating output vectors, reusing caller-owned `surviving` scratch capacity.
    pub(crate) fn reclaimable_counts_if_pinned_with_scratch(
        &self,
        id: CheckpointId,
        surviving: &mut HashMap<CheckpointId, u32>,
    ) -> Result<(usize, usize)> {
        self.checkpoint(id)?;
        self.fill_surviving_children(Some(id), surviving);
        Ok(self.reclaimable_counts_from_surviving(Some(id), surviving))
    }

    /// Exact `(pages, snapshots)` that `evict` could retire if `pin(id)` had happened,
    /// computed in `O(|surviving|)` without scanning unrelated cache entries or
    /// allocating output vectors.
    #[cfg(test)]
    pub(crate) fn reclaimable_counts_if_pinned(&self, id: CheckpointId) -> Result<(usize, usize)> {
        let mut surviving = HashMap::new();
        self.reclaimable_counts_if_pinned_with_scratch(id, &mut surviving)
    }

    /// Populates `out` with what `evict` could retire if `pin(id)` had happened,
    /// reusing caller-owned `surviving` and `out` buffer capacities across calls.
    pub(crate) fn fill_reclaimable_if_pinned_with_scratch(
        &self,
        id: CheckpointId,
        surviving: &mut HashMap<CheckpointId, u32>,
        out: &mut Reclaimable,
    ) -> Result<()> {
        self.checkpoint(id)?;
        self.fill_reclaimable_for_target_with_scratch(Some(id), surviving, out);
        Ok(())
    }

    /// What `evict` could retire if `pin(id)` had happened: both of its rules
    /// run to a fixpoint on the pin-adjusted counts, read-only. A node's
    /// unready children count as live; compaction keeps a node's pages (they
    /// move to its child and are reclaimed with it) and reclaims its snapshot.
    pub fn reclaimable_if_pinned(&self, id: CheckpointId) -> Result<Reclaimable> {
        let mut surviving = HashMap::new();
        let mut out = Reclaimable::default();
        self.fill_reclaimable_if_pinned_with_scratch(id, &mut surviving, &mut out)?;
        Ok(out)
    }

    #[cfg(test)]
    fn reclaimable(&self, chain: &[CheckpointId]) -> Reclaimable {
        let mut surviving = HashMap::new();
        let mut out = Reclaimable::default();
        self.fill_reclaimable_for_target_with_scratch(
            chain.first().copied(),
            &mut surviving,
            &mut out,
        );
        out
    }

    fn fill_reclaimable_for_target_with_scratch(
        &self,
        target: Option<CheckpointId>,
        surviving: &mut HashMap<CheckpointId, u32>,
        out: &mut Reclaimable,
    ) {
        self.fill_surviving_children(target, surviving);
        let (reclaim_pages, reclaim_snapshots) =
            self.reclaimable_counts_from_surviving(target, surviving);
        out.pages.clear();
        out.snapshots.clear();
        if out.pages.capacity() < reclaim_pages {
            out.pages.reserve(reclaim_pages);
        }
        if out.snapshots.capacity() < reclaim_snapshots {
            out.snapshots.reserve(reclaim_snapshots);
        }
        if reclaim_pages == 0 && reclaim_snapshots == 0 {
            return;
        }
        for node in self.nodes.values() {
            if !node.ready {
                continue;
            }
            match surviving.get(&node.id) {
                None => {
                    out.snapshots.push(node.snapshot);
                    out.pages.extend_from_slice(&node.tail_pages);
                }
                Some(&surviving_children) => {
                    if node.direct_pins == 0 && target != Some(node.id) && surviving_children == 1 {
                        out.snapshots.push(node.snapshot);
                    }
                }
            }
        }
        debug_assert_eq!(out.pages.len(), reclaim_pages);
        debug_assert_eq!(out.snapshots.len(), reclaim_snapshots);
    }

    pub(crate) fn pending_retirement(&self) -> &[RetiredResources] {
        &self.retirement
    }

    /// Publish completed snapshots and release retired IDs on an ordered fence.
    /// The caller must cover model work and asynchronous copies with this fence.
    pub fn advance_completed(&mut self, completed: Fence) -> Result<CompletionUpdate> {
        if completed < self.completed {
            return Err("completed GPU fence must not move backwards".into());
        }
        self.completed = completed;
        while self
            .pending_immediate
            .first()
            .is_some_and(|&(fence, _)| fence <= completed)
        {
            let (fence, id) = self.pending_immediate.pop_first().unwrap();
            let node = &self.nodes[&id];
            debug_assert!(Self::is_eviction_candidate(node));
            debug_assert_eq!(node.last_use.max(node.ready_after), fence);
            let key = Self::node_eviction_key(node);
            let inserted = self.immediate_evictable.insert(key);
            debug_assert!(inserted);
            if Self::is_page_leaf_candidate(node) {
                let inserted_leaf = self.immediate_page_leaves.insert(key);
                debug_assert!(inserted_leaf);
            }
        }
        let mut update = CompletionUpdate::default();
        while self
            .pending_ready
            .first_key_value()
            .is_some_and(|(&fence, _)| fence <= completed)
        {
            let (_, ids) = self.pending_ready.pop_first().unwrap();
            for id in ids {
                let (bucket_key, offset, tail_len) = {
                    let mut info = None;
                    self.update_evictable_node(id, |node| {
                        debug_assert!(!node.ready);
                        node.ready = true;
                        info = Some((
                            node.bucket_key(),
                            node.bucket_offset(),
                            node.tail_pages.len(),
                        ));
                    });
                    info.unwrap()
                };
                self.ready_tail_pages += tail_len;
                self.index_ready_bucket(bucket_key, offset);
                update.published.push(id);
            }
        }
        if update.published.len() > 1 {
            update.published.sort_unstable();
        }
        self.unready_checkpoints -= update.published.len();
        self.ready_checkpoints += update.published.len();
        self.retirement.retain(|record| {
            if record.retire_after > completed {
                return true;
            }
            for page in &record.pages {
                self.owned_pages.remove(page);
            }
            self.owned_snapshots.remove(&record.snapshot);
            update.reusable.pages.extend_from_slice(&record.pages);
            update.reusable.snapshots.push(record.snapshot);
            false
        });
        Ok(update)
    }

    /// True when the cache holds zero published, pending, owned, or retiring resources.
    pub fn is_empty(&self) -> bool {
        self.ready_checkpoints == 0
            && self.unready_checkpoints == 0
            && self.owned_pages.is_empty()
            && self.owned_snapshots.is_empty()
            && self.retirement.is_empty()
    }

    pub fn stats(&self) -> CacheStats {
        // Under `#[cfg(test)]`, verify kept counts and primary lookup indices against a full
        // scan; under `#[cfg(any(test, debug_assertions))]`, verify protection-tier bounds,
        // `direct_pinned`, and all five eviction indices on every read.
        #[cfg(test)]
        {
            assert_eq!(
                (
                    self.ready_checkpoints,
                    self.unready_checkpoints,
                    self.tail_pages,
                    self.ready_tail_pages,
                    self.direct_pinned_checkpoints,
                ),
                (
                    self.nodes.values().filter(|node| node.ready).count(),
                    self.nodes.values().filter(|node| !node.ready).count(),
                    self.nodes
                        .values()
                        .map(|node| node.tail_pages.len())
                        .sum::<usize>(),
                    self.nodes
                        .values()
                        .filter(|node| node.ready)
                        .map(|node| node.tail_pages.len())
                        .sum::<usize>(),
                    self.nodes
                        .values()
                        .filter(|node| node.direct_pins != 0)
                        .count(),
                ),
                "cache counts drifted from the checkpoints they count"
            );
            let mut expected_buckets: HashMap<PrefixKey, u64> = HashMap::new();
            let mut expected_pending: BTreeMap<Fence, BTreeSet<CheckpointId>> = BTreeMap::new();
            let mut expected_children: HashMap<CheckpointId, BTreeSet<CheckpointId>> =
                HashMap::new();
            let mut expected_reused: BTreeSet<(u64, CheckpointId)> = BTreeSet::new();
            for node in self.nodes.values() {
                if node.ready {
                    *expected_buckets.entry(node.bucket_key()).or_default() |=
                        1u64 << node.bucket_offset();
                } else {
                    expected_pending
                        .entry(node.ready_after)
                        .or_default()
                        .insert(node.id);
                }
                if let Some(parent) = node.parent {
                    expected_children.entry(parent).or_default().insert(node.id);
                }
                if node.reused {
                    expected_reused.insert((node.reused_at_evicted_nodes, node.id));
                }
                assert!(
                    node.published_children <= 2
                        && usize::from(node.published_children) >= node.child_count.min(2),
                    "published_children invariant drifted for checkpoint {:?}",
                    node.id
                );
            }
            let actual_buckets: HashMap<PrefixKey, u64> = self
                .ready_by_bucket
                .iter()
                .map(|(&key, presence)| (key, presence.mask))
                .collect();
            assert_eq!(
                actual_buckets, expected_buckets,
                "ready_by_bucket drifted from ready checkpoints"
            );
            let mut expected_blocks: BTreeMap<u64, usize> = BTreeMap::new();
            for key in expected_buckets.keys() {
                *expected_blocks.entry(key.consumed_tokens).or_default() += 1;
            }
            assert_eq!(
                self.ready_blocks, expected_blocks,
                "ready_blocks drifted from ready_by_bucket"
            );
            let actual_pending: BTreeMap<Fence, BTreeSet<CheckpointId>> = self
                .pending_ready
                .iter()
                .map(|(&fence, ids)| (fence, ids.iter().copied().collect()))
                .collect();
            assert_eq!(
                actual_pending, expected_pending,
                "pending_ready drifted from unready checkpoints"
            );
            let expected_branched_children: HashMap<CheckpointId, BTreeSet<CheckpointId>> =
                expected_children
                    .into_iter()
                    .filter(|(_, ids)| ids.len() >= 2)
                    .collect();
            let actual_children: HashMap<CheckpointId, BTreeSet<CheckpointId>> = self
                .children
                .iter()
                .map(|(&parent, ids)| (parent, ids.iter().copied().collect()))
                .collect();
            assert_eq!(
                actual_children, expected_branched_children,
                "branched children index drifted from checkpoint parents"
            );
            assert_eq!(
                self.reused_by_node_epoch, expected_reused,
                "reused_by_node_epoch drifted from protected checkpoints"
            );
            for node in self.nodes.values() {
                let expected = (node.child_count == 1).then(|| {
                    self.nodes
                        .values()
                        .find(|child| child.parent == Some(node.id))
                        .map(|child| child.id)
                        .expect("single-child checkpoint missing its child")
                });
                assert_eq!(
                    node.only_child, expected,
                    "only_child drifted for checkpoint {:?}",
                    node.id
                );
            }
        }
        #[cfg(any(test, debug_assertions))]
        {
            let mut expected_evictable: BTreeSet<(u8, RetentionRank, CheckpointId)> =
                BTreeSet::new();
            let mut expected_page_leaves: BTreeSet<(u8, RetentionRank, CheckpointId)> =
                BTreeSet::new();
            let mut expected_immediate: BTreeSet<(u8, RetentionRank, CheckpointId)> =
                BTreeSet::new();
            let mut expected_immediate_leaves: BTreeSet<(u8, RetentionRank, CheckpointId)> =
                BTreeSet::new();
            let mut expected_pending_immediate: BTreeSet<(Fence, CheckpointId)> = BTreeSet::new();
            let mut expected_direct_pinned: FastU64Set<CheckpointId> = FastU64Set::default();
            for node in self.nodes.values() {
                assert!(
                    node.protection_tier() <= Checkpoint::MAX_PROTECTION_TIER,
                    "protection_tier exceeded MAX_PROTECTION_TIER for checkpoint {:?}",
                    node.id
                );
                if node.direct_pins != 0 {
                    expected_direct_pinned.insert(node.id);
                }
                if Self::is_eviction_candidate(node) {
                    let key = Self::node_eviction_key(node);
                    let is_leaf = Self::is_page_leaf_candidate(node);
                    expected_evictable.insert(key);
                    if is_leaf {
                        expected_page_leaves.insert(key);
                    }
                    let retire = node.last_use.max(node.ready_after);
                    if retire <= self.completed {
                        expected_immediate.insert(key);
                        if is_leaf {
                            expected_immediate_leaves.insert(key);
                        }
                    } else {
                        expected_pending_immediate.insert((retire, node.id));
                    }
                }
            }
            assert_eq!(
                self.evictable, expected_evictable,
                "evictable index drifted from cache nodes"
            );
            assert_eq!(
                self.evictable_page_leaves, expected_page_leaves,
                "evictable_page_leaves index drifted from cache nodes"
            );
            assert_eq!(
                self.immediate_evictable, expected_immediate,
                "immediate_evictable index drifted from cache nodes"
            );
            assert_eq!(
                self.immediate_page_leaves, expected_immediate_leaves,
                "immediate_page_leaves index drifted from cache nodes"
            );
            assert_eq!(
                self.pending_immediate, expected_pending_immediate,
                "pending_immediate index drifted from cache nodes"
            );
            assert_eq!(
                self.direct_pinned, expected_direct_pinned,
                "direct_pinned index drifted from cache nodes"
            );
            assert_eq!(
                self.direct_pinned_checkpoints,
                self.direct_pinned.len(),
                "direct_pinned_checkpoints count drifted from direct_pinned set"
            );
        }
        CacheStats {
            published_checkpoints: self.ready_checkpoints,
            pending_checkpoints: self.unready_checkpoints,
            cached_pages: self.tail_pages,
            retired_pages: self
                .retirement
                .iter()
                .map(|record| record.pages.len())
                .sum(),
            retired_snapshots: self.retirement.len(),
            owned_pages: self.owned_pages.len(),
            owned_snapshots: self.owned_snapshots.len(),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
mod lifecycle_tests;
