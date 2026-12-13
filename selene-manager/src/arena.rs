/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use crate::{Result, invalid};
use std::{
    collections::{BTreeSet, HashSet, hash_map::RandomState},
    fs::OpenOptions,
    hash::{BuildHasher, Hasher},
    os::unix::fs::OpenOptionsExt,
    path::Path,
    ptr::NonNull,
    sync::{Arc, Mutex, OnceLock},
};

const MIN_BLOCK_SHIFT: u32 = 12;
const MIN_BLOCK_BYTES: usize = 1usize << MIN_BLOCK_SHIFT;
/// Distinct power-of-two block orders from `4096` (`2^12`) through the largest
/// power of two representable in `usize` (`2^63` on 64-bit, `52` orders).
const MAX_ORDERS: usize = (usize::BITS - MIN_BLOCK_SHIFT) as usize;
const _: () = assert!(MAX_ORDERS <= u64::BITS as usize);
const _: () = assert!(MAX_ORDERS <= u8::MAX as usize);

/// Inline sorted offset capacity per buddy order before spilling to a `BTreeSet`.
/// Covers fresh split chains and low-fragmentation orders without heap allocation.
const SMALL_BUCKET_CAP: usize = 8;
/// Hysteresis threshold for demoting a `BTreeSet` bucket back to inline storage.
const SMALL_BUCKET_DEMOTE_LEN: usize = 4;
/// Inline stack capacity for copy-on-write `coalescing_block` delta sets before
/// spilling to a seeded hash set.
const OVERLAY_INLINE_CAP: usize = 16;

#[inline]
const fn block_order(size: usize) -> Option<usize> {
    if size >= MIN_BLOCK_BYTES && size.is_power_of_two() {
        Some((size.trailing_zeros() - MIN_BLOCK_SHIFT) as usize)
    } else {
        None
    }
}

#[inline]
const fn order_size(order: usize) -> usize {
    MIN_BLOCK_BYTES << order
}

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[derive(Clone, Copy)]
struct SeededOverlayBuildHasher {
    seed: u64,
}

impl SeededOverlayBuildHasher {
    #[inline]
    fn process_seeded() -> Self {
        static SEED: OnceLock<u64> = OnceLock::new();
        let seed = *SEED.get_or_init(|| RandomState::new().build_hasher().finish());
        Self { seed }
    }
}

struct OverlayHasher {
    state: u64,
}

impl OverlayHasher {
    #[inline]
    fn fold(&mut self, value: u64) {
        self.state = splitmix64(self.state ^ value);
    }
}

impl Hasher for OverlayHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_ne_bytes(chunk.try_into().expect("8-byte chunk"));
            self.fold(word);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            self.fold(u64::from_ne_bytes(tail) ^ ((rem.len() as u64) << 56));
        }
    }

    #[inline]
    fn write_u8(&mut self, value: u8) {
        self.fold(u64::from(value));
    }

    #[inline]
    fn write_usize(&mut self, value: usize) {
        self.fold(value as u64);
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.fold(value);
    }

    #[inline]
    fn finish(&self) -> u64 {
        splitmix64(self.state)
    }
}

impl BuildHasher for SeededOverlayBuildHasher {
    type Hasher = OverlayHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        OverlayHasher { state: self.seed }
    }
}

/// Sorted set of free block offsets for a single buddy order.
///
/// Stores up to [`SMALL_BUCKET_CAP`] offsets inline in sorted ascending order so
/// split chains and lightly fragmented orders avoid B-tree heap allocations, and
/// promotes seamlessly to [`BTreeSet`] under heavier fragmentation.
enum OrderBucket {
    Empty,
    Small {
        offsets: [usize; SMALL_BUCKET_CAP],
        len: u8,
    },
    Many(BTreeSet<usize>),
}

impl OrderBucket {
    const EMPTY: Self = Self::Empty;

    #[inline]
    fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Small { len, .. } => usize::from(*len),
            Self::Many(set) => set.len(),
        }
    }

    #[inline]
    fn contains(&self, offset: usize) -> bool {
        match self {
            Self::Empty => false,
            Self::Small { offsets, len } => offsets[..usize::from(*len)].contains(&offset),
            Self::Many(set) => set.contains(&offset),
        }
    }

    fn insert(&mut self, offset: usize) -> bool {
        match self {
            Self::Empty => {
                let mut offsets = [0usize; SMALL_BUCKET_CAP];
                offsets[0] = offset;
                *self = Self::Small { offsets, len: 1 };
                true
            }
            Self::Small { offsets, len } => {
                let n = usize::from(*len);
                let mut pos = 0usize;
                while pos < n {
                    let cur = offsets[pos];
                    if cur == offset {
                        return false;
                    }
                    if cur > offset {
                        break;
                    }
                    pos += 1;
                }
                if n < SMALL_BUCKET_CAP {
                    offsets.copy_within(pos..n, pos + 1);
                    offsets[pos] = offset;
                    *len += 1;
                    true
                } else {
                    let mut set = BTreeSet::new();
                    for &existing in &offsets[..n] {
                        set.insert(existing);
                    }
                    set.insert(offset);
                    *self = Self::Many(set);
                    true
                }
            }
            Self::Many(set) => set.insert(offset),
        }
    }

    fn remove(&mut self, offset: usize) -> bool {
        match self {
            Self::Empty => false,
            Self::Small { offsets, len } => {
                let n = usize::from(*len);
                let Some(pos) = offsets[..n].iter().position(|&cur| cur == offset) else {
                    return false;
                };
                if n == 1 {
                    *self = Self::Empty;
                } else {
                    offsets.copy_within(pos + 1..n, pos);
                    *len -= 1;
                }
                true
            }
            Self::Many(set) => {
                if !set.remove(&offset) {
                    return false;
                }
                self.maybe_demote();
                true
            }
        }
    }

    fn pop_first(&mut self) -> Option<usize> {
        match self {
            Self::Empty => None,
            Self::Small { offsets, len } => {
                let n = usize::from(*len);
                let first = offsets[0];
                if n == 1 {
                    *self = Self::Empty;
                } else {
                    offsets.copy_within(1..n, 0);
                    *len -= 1;
                }
                Some(first)
            }
            Self::Many(set) => {
                let first = set.pop_first()?;
                self.maybe_demote();
                Some(first)
            }
        }
    }

    fn maybe_demote(&mut self) {
        if let Self::Many(set) = self {
            if set.is_empty() {
                *self = Self::Empty;
            } else if set.len() <= SMALL_BUCKET_DEMOTE_LEN {
                let mut offsets = [0usize; SMALL_BUCKET_CAP];
                let mut len = 0u8;
                for &offset in set.iter() {
                    offsets[usize::from(len)] = offset;
                    len += 1;
                }
                *self = Self::Small { offsets, len };
            }
        }
    }
}

/// Fixed-order buddy free-list state protected by [`Mapping::free`].
struct FreeState {
    orders: [OrderBucket; MAX_ORDERS],
    /// Bit `order` is set iff `!orders[order].is_empty()`.
    non_empty_mask: u64,
    /// Exact sum of `order_size(order) * orders[order].len()`.
    free_bytes: usize,
}

impl FreeState {
    fn new() -> Self {
        Self {
            orders: [OrderBucket::EMPTY; MAX_ORDERS],
            non_empty_mask: 0,
            free_bytes: 0,
        }
    }

    #[inline]
    fn contains_block(&self, order: usize, offset: usize) -> bool {
        (self.non_empty_mask & (1u64 << order)) != 0 && self.orders[order].contains(offset)
    }

    #[inline]
    fn can_allocate_order(&self, min_order: usize) -> bool {
        min_order < MAX_ORDERS && (self.non_empty_mask >> min_order) != 0
    }

    #[inline]
    fn find_order(&self, min_order: usize) -> Option<usize> {
        if min_order >= MAX_ORDERS {
            return None;
        }
        let shifted = self.non_empty_mask >> min_order;
        if shifted == 0 {
            None
        } else {
            Some(min_order + shifted.trailing_zeros() as usize)
        }
    }

    #[inline]
    fn insert_block(&mut self, order: usize, offset: usize) {
        if self.orders[order].insert(offset) {
            self.non_empty_mask |= 1u64 << order;
            self.free_bytes += order_size(order);
        }
    }

    #[inline]
    fn remove_block(&mut self, order: usize, offset: usize) -> bool {
        if (self.non_empty_mask & (1u64 << order)) == 0 {
            return false;
        }
        if self.orders[order].remove(offset) {
            if self.orders[order].is_empty() {
                self.non_empty_mask &= !(1u64 << order);
            }
            self.free_bytes -= order_size(order);
            true
        } else {
            false
        }
    }

    #[inline]
    fn pop_first(&mut self, order: usize) -> Option<usize> {
        let offset = self.orders[order].pop_first()?;
        if self.orders[order].is_empty() {
            self.non_empty_mask &= !(1u64 << order);
        }
        self.free_bytes -= order_size(order);
        Some(offset)
    }

    #[cfg(test)]
    fn assert_invariants(&self, arena_length: usize) {
        if MAX_ORDERS < u64::BITS as usize {
            assert_eq!(self.non_empty_mask >> MAX_ORDERS, 0);
        }
        let mut computed_bytes = 0usize;
        for (order, bucket) in self.orders.iter().enumerate() {
            let bit_set = (self.non_empty_mask & (1u64 << order)) != 0;
            assert_eq!(
                bit_set,
                !bucket.is_empty(),
                "mask mismatch at order {order}"
            );
            let size = order_size(order);
            match bucket {
                OrderBucket::Empty => {}
                OrderBucket::Small { offsets, len } => {
                    let n = usize::from(*len);
                    assert!((1..=SMALL_BUCKET_CAP).contains(&n));
                    for i in 0..n {
                        assert_eq!(offsets[i] % size, 0);
                        assert!(offsets[i] + size <= arena_length);
                        if i > 0 {
                            assert!(offsets[i - 1] < offsets[i]);
                        }
                    }
                }
                OrderBucket::Many(set) => {
                    assert!(set.len() > SMALL_BUCKET_DEMOTE_LEN);
                    for &off in set {
                        assert_eq!(off % size, 0);
                        assert!(off + size <= arena_length);
                    }
                }
            }
            computed_bytes += size * bucket.len();
        }
        assert_eq!(self.free_bytes, computed_bytes);
        assert!(computed_bytes <= arena_length);
    }
}

/// Stack-inline set of `(order, offset)` pairs that spills to a per-process
/// seeded hash set only when a coalescing probe touches more than
/// [`OVERLAY_INLINE_CAP`] entries.
///
/// Storing `orders` and `offsets` as parallel arrays removes tuple padding
/// (`144` bytes vs `256` bytes) while keeping the common `<= 16`-entry probe
/// completely stack-resident.
enum OverlaySet {
    Inline {
        orders: [u8; OVERLAY_INLINE_CAP],
        offsets: [usize; OVERLAY_INLINE_CAP],
        len: u8,
    },
    Spilled(HashSet<(u8, usize), SeededOverlayBuildHasher>),
}

impl OverlaySet {
    #[inline]
    fn new() -> Self {
        Self::Inline {
            orders: [0; OVERLAY_INLINE_CAP],
            offsets: [0; OVERLAY_INLINE_CAP],
            len: 0,
        }
    }

    fn insert(&mut self, key: (u8, usize)) -> bool {
        match self {
            Self::Inline {
                orders,
                offsets,
                len,
            } => {
                let n = usize::from(*len);
                for i in 0..n {
                    if offsets[i] == key.1 && orders[i] == key.0 {
                        return false;
                    }
                }
                if n < OVERLAY_INLINE_CAP {
                    orders[n] = key.0;
                    offsets[n] = key.1;
                    *len += 1;
                    true
                } else {
                    let mut set = HashSet::with_capacity_and_hasher(
                        OVERLAY_INLINE_CAP * 2,
                        SeededOverlayBuildHasher::process_seeded(),
                    );
                    for i in 0..n {
                        set.insert((orders[i], offsets[i]));
                    }
                    set.insert(key);
                    *self = Self::Spilled(set);
                    true
                }
            }
            Self::Spilled(set) => set.insert(key),
        }
    }

    fn remove(&mut self, key: (u8, usize)) -> bool {
        match self {
            Self::Inline {
                orders,
                offsets,
                len,
            } => {
                let n = usize::from(*len);
                for i in 0..n {
                    if offsets[i] == key.1 && orders[i] == key.0 {
                        orders[i] = orders[n - 1];
                        offsets[i] = offsets[n - 1];
                        *len -= 1;
                        return true;
                    }
                }
                false
            }
            Self::Spilled(set) => set.remove(&key),
        }
    }
}

/// Copy-on-write view over [`FreeState`] for [`Arena::coalescing_block`].
///
/// Maintains the invariant `effective = (base \ removed) ∪ added` with
/// `added ∩ base == ∅` and `removed ⊆ base`, avoiding full free-list clones
/// while preserving exact parity even for duplicate, already-free, or synthetic
/// non-power-of-two candidate sizes.
struct CoalesceOverlay<'a> {
    base: &'a FreeState,
    added: OverlaySet,
    removed: OverlaySet,
    added_order_mask: u64,
    non_canonical: Option<HashSet<(usize, usize), SeededOverlayBuildHasher>>,
}

impl<'a> CoalesceOverlay<'a> {
    #[inline]
    fn new(base: &'a FreeState) -> Self {
        Self {
            base,
            added: OverlaySet::new(),
            removed: OverlaySet::new(),
            added_order_mask: 0,
            non_canonical: None,
        }
    }

    #[inline]
    fn remove_canonical(&mut self, order: usize, offset: usize) -> bool {
        let bit = 1u64 << order;
        if (self.added_order_mask & bit) != 0 && self.added.remove((order as u8, offset)) {
            return true;
        }
        if self.base.contains_block(order, offset) {
            return self.removed.insert((order as u8, offset));
        }
        false
    }

    #[inline]
    fn insert_canonical(&mut self, order: usize, offset: usize) {
        if self.base.contains_block(order, offset) {
            self.removed.remove((order as u8, offset));
        } else {
            self.added_order_mask |= 1u64 << order;
            self.added.insert((order as u8, offset));
        }
    }

    fn remove_non_canonical(&mut self, size: usize, offset: usize) -> bool {
        self.non_canonical
            .as_mut()
            .is_some_and(|set| set.remove(&(size, offset)))
    }

    fn insert_non_canonical(&mut self, size: usize, offset: usize) {
        let set = self.non_canonical.get_or_insert_with(|| {
            HashSet::with_hasher(SeededOverlayBuildHasher::process_seeded())
        });
        set.insert((size, offset));
    }
}

struct Mapping {
    pointer: NonNull<u8>,
    length: usize,
    free: Mutex<FreeState>,
}

// Allocations never overlap; a mutable slice requires exclusive ownership of its allocation.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.pointer.as_ptr().cast(), self.length);
        }
    }
}

#[derive(Clone)]
pub struct Arena(Arc<Mapping>);

pub struct Extent {
    mapping: Arc<Mapping>,
    offset: usize,
    capacity: usize,
    length: usize,
}

impl Arena {
    pub fn new(length: usize) -> Result<Self> {
        let length = length / 4096 * 4096;
        if length == 0 {
            return Err(invalid("arena must hold at least 4096 bytes"));
        }
        let pointer = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                length,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if pointer == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        Self::from_pointer(pointer, length, false)
    }

    /// Maps a manager region file shared with clients (`MAP_SHARED`).
    ///
    /// The file must already exist and be exactly `length` bytes, rounded down to a page.
    pub fn open(path: &Path, length: usize) -> Result<Self> {
        let length = length / 4096 * 4096;
        if length == 0 {
            return Err(invalid("arena must hold at least 4096 bytes"));
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(path)?;
        let size = file.metadata()?.len();
        if size != length as u64 {
            return Err(invalid(format!(
                "region file {} has size {size}, expected {length}",
                path.display()
            )));
        }
        let pointer = flare_selene::shared::region::map_file(&file, length)?;
        Self::from_pointer(pointer, length, true)
    }

    fn from_pointer(pointer: *mut libc::c_void, length: usize, shared: bool) -> Result<Self> {
        // Only advise MADV_HUGEPAGE when Linux THP defrag is non-blocking (defer/never)
        // and THP is not disabled for this mapping kind; unconditional MADV_HUGEPAGE
        // escalates faults to synchronous compaction (defrag=madvise|defer+madvise) or
        // removes __GFP_NORETRY (defrag=always).
        // SAFETY: `pointer` and `length` come from a freshly mapped page-aligned region
        // that remains live for this call.
        unsafe {
            flare_eos::advise_hugepage_if_nonblocking(pointer as usize, length, shared);
        }
        let mut free = FreeState::new();
        let mut offset = 0;
        let mut remaining = length;
        while remaining > 0 {
            let size = 1usize << (usize::BITS - 1 - remaining.leading_zeros());
            let order = block_order(size).expect("arena length is a multiple of 4096 bytes");
            free.insert_block(order, offset);
            offset += size;
            remaining -= size;
        }
        Ok(Self(Arc::new(Mapping {
            pointer: NonNull::new(pointer.cast()).unwrap(),
            length,
            free: Mutex::new(free),
        })))
    }

    pub fn allocate(&self, length: usize) -> Option<Extent> {
        let capacity = length.max(MIN_BLOCK_BYTES).checked_next_power_of_two()?;
        let target_order = block_order(capacity)?;
        let mut free = self.0.free.lock().unwrap();
        let order = free.find_order(target_order)?;
        let offset = free.pop_first(order).unwrap();
        let mut cur_order = order;
        while cur_order > target_order {
            cur_order -= 1;
            let split = order_size(cur_order);
            free.insert_block(cur_order, offset + split);
        }
        Some(Extent {
            mapping: self.0.clone(),
            offset,
            capacity,
            length,
        })
    }

    /// Takes everything that is free, so nothing can be allocated until the extents drop.
    pub fn reserve_all(&self) -> Vec<Extent> {
        let mut free = self.0.free.lock().unwrap();
        let mut held = Vec::new();
        while free.non_empty_mask != 0 {
            let order = (u64::BITS - 1 - free.non_empty_mask.leading_zeros()) as usize;
            let capacity = order_size(order);
            while let Some(offset) = free.pop_first(order) {
                held.push(Extent {
                    mapping: self.0.clone(),
                    offset,
                    capacity,
                    length: capacity,
                });
            }
        }
        held
    }

    /// Whether an allocation of `length` bytes could be served without freeing anything.
    pub fn can_allocate(&self, length: usize) -> bool {
        let Some(capacity) = length.max(MIN_BLOCK_BYTES).checked_next_power_of_two() else {
            return false;
        };
        let Some(target_order) = block_order(capacity) else {
            return false;
        };
        let free = self.0.free.lock().unwrap();
        free.can_allocate_order(target_order)
    }

    /// Whether releasing a subset of `candidates` (each `(offset, capacity)` of an
    /// unshared allocated extent in LRU order) can coalesce a contiguous buddy
    /// block of at least `length.max(4096).next_power_of_two()` bytes.
    ///
    /// Returns `Some((0, 0))` when `length` already fits without evicting any
    /// candidate, `Some((block_offset, block_size))` for the first coalesced
    /// buddy block satisfying `length` (so callers need to evict only candidates
    /// inside `[block_offset, block_offset + block_size)`), or `None` when even
    /// releasing every candidate cannot form the required buddy block.
    pub fn coalescing_block(
        &self,
        length: usize,
        candidates: &[(usize, usize)],
    ) -> Option<(usize, usize)> {
        let capacity = length.max(MIN_BLOCK_BYTES).checked_next_power_of_two()?;
        let target_order = block_order(capacity)?;
        let free = self.0.free.lock().unwrap();
        if free.can_allocate_order(target_order) {
            return Some((0, 0));
        }
        if candidates.is_empty() {
            return None;
        }
        let mut overlay = CoalesceOverlay::new(&free);
        for &(mut offset, mut size) in candidates {
            if size == 0 {
                continue;
            }
            if size >= capacity {
                return Some((offset, size));
            }
            if let Some(mut order) = block_order(size) {
                loop {
                    let buddy = offset ^ order_size(order);
                    if !overlay.remove_canonical(order, buddy) {
                        break;
                    }
                    offset = offset.min(buddy);
                    order += 1;
                    if order >= target_order {
                        return Some((offset, order_size(order)));
                    }
                }
                overlay.insert_canonical(order, offset);
            } else {
                loop {
                    let buddy = offset ^ size;
                    let removed = match block_order(size) {
                        Some(order) => overlay.remove_canonical(order, buddy),
                        None => overlay.remove_non_canonical(size, buddy),
                    };
                    if !removed {
                        break;
                    }
                    offset = offset.min(buddy);
                    size = size.checked_mul(2)?;
                    if size >= capacity {
                        return Some((offset, size));
                    }
                }
                match block_order(size) {
                    Some(order) => overlay.insert_canonical(order, offset),
                    None => overlay.insert_non_canonical(size, offset),
                }
            }
        }
        None
    }

    pub fn used(&self) -> usize {
        let free = self.0.free.lock().unwrap();
        self.0.length - free.free_bytes
    }

    pub fn capacity(&self) -> usize {
        self.0.length
    }
    /// Base pointer and full mapped length of the region. Valid for the life of the
    /// mapping and stable across allocations.
    pub fn mapping(&self) -> (*mut u8, usize) {
        (self.0.pointer.as_ptr(), self.0.length)
    }
}

/// A window-sized view into a shared extent. Holding it keeps the extent
/// allocation alive, so a queued write can read a staging hold slice after the
/// window itself has been acknowledged.
#[derive(Clone)]
pub struct ExtentSlice {
    extent: std::sync::Arc<Extent>,
    within: usize,
    length: usize,
}

impl ExtentSlice {
    pub fn new(extent: std::sync::Arc<Extent>, within: usize, length: usize) -> Self {
        Self {
            extent,
            within,
            length,
        }
    }

    pub fn bytes(&self) -> &[u8] {
        &self.extent.bytes()[self.within..self.within + self.length]
    }
}

impl Extent {
    pub fn bytes(&self) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(self.mapping.pointer.as_ptr().add(self.offset), self.length)
        }
    }
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        unsafe {
            std::slice::from_raw_parts_mut(
                self.mapping.pointer.as_ptr().add(self.offset),
                self.length,
            )
        }
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    /// Absolute offset of this extent inside its region.
    pub fn offset(&self) -> usize {
        self.offset
    }
    pub fn truncate(&mut self, length: usize) {
        assert!(length <= self.length);
        let needed = length.max(MIN_BLOCK_BYTES).next_power_of_two();
        if self.capacity > needed {
            let mut free = self.mapping.free.lock().unwrap();
            let mut order = block_order(self.capacity).expect("extent capacity is a buddy order");
            let target_order = block_order(needed).expect("needed capacity is a buddy order");
            while order > target_order {
                order -= 1;
                let half = order_size(order);
                self.capacity = half;
                free.insert_block(order, self.offset + half);
            }
        }
        self.length = length;
    }

    fn free(&self) {
        let mut free = self.mapping.free.lock().unwrap();
        let mut offset = self.offset;
        let mut order = block_order(self.capacity).expect("extent capacity is a buddy order");
        while order + 1 < MAX_ORDERS {
            let buddy = offset ^ order_size(order);
            if !free.remove_block(order, buddy) {
                break;
            }
            offset = offset.min(buddy);
            order += 1;
        }
        free.insert_block(order, offset);
    }
}

impl Drop for Extent {
    fn drop(&mut self) {
        self.free();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buddy_allocation_and_reuse() {
        let arena = Arena::new(8192).unwrap();
        let first = arena.allocate(4096).unwrap();
        let second = arena.allocate(4096).unwrap();
        assert_eq!(first.capacity(), 4096);
        assert!(!arena.can_allocate(4096));
        drop(first);
        assert!(arena.can_allocate(4096));
        drop(second);
        assert_eq!(arena.used(), 0);
        assert!(arena.allocate(8192).is_some());
    }

    #[test]
    fn offsets_are_page_aligned_and_bounded() {
        let arena = Arena::new(16384).unwrap();
        let extent = arena.allocate(9000).unwrap();
        assert_eq!(extent.offset() % 4096, 0);
        assert_eq!(extent.capacity(), 16384);
        assert!(extent.offset() + extent.capacity() <= arena.capacity());
    }

    #[test]
    fn independent_anonymous_arenas_do_not_alias() {
        let left = Arena::new(4096).unwrap();
        let right = Arena::new(4096).unwrap();
        let mut a = left.allocate(4096).unwrap();
        let mut b = right.allocate(4096).unwrap();
        assert_eq!(a.offset(), b.offset());
        a.bytes_mut()[0] = 0xaa;
        assert_eq!(b.bytes()[0], 0);
        b.bytes_mut()[0] = 0xbb;
        assert_eq!(a.bytes()[0], 0xaa);
        assert_eq!(b.bytes()[0], 0xbb);
    }

    #[test]
    fn arc_holds_the_allocation() {
        let arena = Arena::new(8192).unwrap();
        let extent = Arc::new(arena.allocate(4096).unwrap());
        let held = extent.clone();
        assert_eq!(Arc::strong_count(&extent), 2);
        drop(extent);
        // The holder still keeps the allocation alive even though the store dropped its handle.
        assert_eq!(arena.used(), 4096);
        assert!(!arena.can_allocate(8192));
        drop(held);
        assert_eq!(arena.used(), 0);
    }

    #[test]
    fn coalescing_block_detects_contiguous_buddy_feasibility() {
        let arena = Arena::new(16384).unwrap();
        // Four 4 KiB blocks: [0..4K], [4K..8K], [8K..12K], [12K..16K].
        let a = arena.allocate(4096).unwrap();
        let b = arena.allocate(4096).unwrap();
        let c = arena.allocate(4096).unwrap();
        let d = arena.allocate(4096).unwrap();
        // Two non-buddy 4 KiB candidates (0 and 8K) cannot coalesce into an 8 KiB block.
        assert_eq!(
            arena.coalescing_block(
                8192,
                &[(a.offset(), a.capacity()), (c.offset(), c.capacity())]
            ),
            None
        );
        // Adding d (buddy of c) yields the [8K..16K) block without touching a.
        assert_eq!(
            arena.coalescing_block(
                8192,
                &[
                    (a.offset(), a.capacity()),
                    (c.offset(), c.capacity()),
                    (d.offset(), d.capacity()),
                ]
            ),
            Some((c.offset().min(d.offset()), 8192))
        );
        drop((c, d));
        // Already allocatable without freeing any candidate.
        assert_eq!(
            arena.coalescing_block(8192, &[(a.offset(), a.capacity())]),
            Some((0, 0))
        );
        drop((a, b));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn arena_new_and_open_avoid_unconditional_madv_hugepage_under_sync_defrag() {
        fn smaps_vmas(addr: usize, len: usize) -> Option<Vec<(usize, usize, Vec<String>)>> {
            let smaps = std::fs::read_to_string("/proc/self/smaps").ok()?;
            let end = addr + len;
            let mut found = Vec::new();
            let mut current = None;
            for line in smaps.lines() {
                if let Some((range, _)) = line.split_once(" ")
                    && let Some((s, e)) = range.split_once("-")
                    && let (Ok(vma_start), Ok(vma_end)) =
                        (usize::from_str_radix(s, 16), usize::from_str_radix(e, 16))
                {
                    current = (vma_start < end && vma_end > addr).then_some((vma_start, vma_end));
                    continue;
                }
                if let Some((vma_start, vma_end)) = current
                    && let Some(rest) = line.strip_prefix("VmFlags:")
                {
                    found.push((
                        vma_start,
                        vma_end,
                        rest.split_whitespace().map(str::to_owned).collect(),
                    ));
                }
            }
            Some(found)
        }

        fn active_token(path: &str) -> Option<String> {
            let text = std::fs::read_to_string(path).ok()?;
            text.split_whitespace()
                .find_map(|tok| tok.strip_prefix("[")?.strip_suffix("]"))
                .map(str::to_owned)
        }

        let defrag = active_token("/sys/kernel/mm/transparent_hugepage/defrag");
        let anon_enabled = active_token("/sys/kernel/mm/transparent_hugepage/enabled");
        let shmem_enabled = active_token("/sys/kernel/mm/transparent_hugepage/shmem_enabled");
        let nonblocking_defrag = matches!(defrag.as_deref(), Some("defer" | "never"));
        let expect_anon_hg =
            nonblocking_defrag && matches!(anon_enabled.as_deref(), Some("always" | "madvise"));
        let expect_shared_hg = nonblocking_defrag && shmem_enabled.as_deref() != Some("deny");

        let bytes = 2 << 20;
        let anon = Arena::new(bytes).unwrap();
        let (ptr, len) = anon.mapping();
        let addr = ptr as usize;
        if let Some(vmas) = smaps_vmas(addr, len) {
            assert_eq!(vmas.len(), 1, "expected one contiguous VMA for Arena::new");
            let (vma_start, vma_end, ref flags) = vmas[0];
            assert!(vma_start <= addr && vma_end >= addr + len);
            let has_hg = flags.iter().any(|f| f == "hg");
            assert_eq!(
                has_hg, expect_anon_hg,
                "Arena::new hg flag mismatch (defrag={defrag:?}, enabled={anon_enabled:?}, flags={flags:?})"
            );
        }

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let filename = format!("selene-arena-thp-test-{}-{stamp}.bin", std::process::id());
        let open_temp = |dir: std::path::PathBuf| {
            let path = dir.join(&filename);
            OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
                .open(&path)
                .map(|file| (path, file))
        };
        let (path, file) = open_temp(std::path::PathBuf::from("/dev/shm"))
            .or_else(|_| open_temp(std::env::temp_dir()))
            .unwrap();
        struct Unlink(std::path::PathBuf);
        impl Drop for Unlink {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let _cleanup = Unlink(path.clone());
        use std::os::fd::AsRawFd;
        if unsafe { libc::fallocate(file.as_raw_fd(), 0, 0, bytes as libc::off_t) } != 0 {
            file.set_len(bytes as u64).unwrap();
        }
        drop(file);

        let shared = Arena::open(&path, bytes).unwrap();
        let (sptr, slen) = shared.mapping();
        let saddr = sptr as usize;
        if let Some(vmas) = smaps_vmas(saddr, slen) {
            assert_eq!(vmas.len(), 1, "expected one contiguous VMA for Arena::open");
            let (vma_start, vma_end, ref flags) = vmas[0];
            assert!(vma_start <= saddr && vma_end >= saddr + slen);
            let has_hg = flags.iter().any(|f| f == "hg");
            if !expect_shared_hg {
                assert!(
                    !has_hg,
                    "Arena::open must not set hg under synchronous or denied THP (defrag={defrag:?}, shmem_enabled={shmem_enabled:?}, flags={flags:?})"
                );
            } else {
                assert!(
                    has_hg,
                    "Arena::open should set hg under non-blocking THP (defrag={defrag:?}, shmem_enabled={shmem_enabled:?}, flags={flags:?})"
                );
            }
        }
    }

    #[test]
    fn order_bucket_transitions_preserve_ascending_order_and_hysteresis() {
        let mut bucket = OrderBucket::EMPTY;
        assert!(bucket.is_empty());
        assert_eq!(bucket.pop_first(), None);
        assert!(!bucket.remove(0));

        // Insert out of order through Small -> Many promotion (9th entry).
        let offsets = [32, 8, 24, 0, 16, 40, 56, 48, 64];
        for (i, &off) in offsets.iter().enumerate() {
            assert!(bucket.insert(off));
            assert!(!bucket.insert(off));
            assert!(bucket.contains(off));
            assert_eq!(bucket.len(), i + 1);
            if i < SMALL_BUCKET_CAP {
                assert!(matches!(bucket, OrderBucket::Small { .. }));
            } else {
                assert!(matches!(bucket, OrderBucket::Many(_)));
            }
        }

        // Remove down to SMALL_BUCKET_DEMOTE_LEN + 1 stays Many, next demotes to Small.
        let mut expected = vec![0, 8, 16, 24, 32, 40, 48, 56, 64];
        for _ in 0..4 {
            let popped = bucket.pop_first().unwrap();
            assert_eq!(popped, expected.remove(0));
            assert!(matches!(bucket, OrderBucket::Many(_)));
        }
        assert_eq!(bucket.pop_first().unwrap(), expected.remove(0));
        assert_eq!(bucket.len(), SMALL_BUCKET_DEMOTE_LEN);
        assert!(matches!(bucket, OrderBucket::Small { .. }));

        // Remove middle element, then drain to Empty.
        assert!(bucket.remove(48));
        expected.retain(|&x| x != 48);
        assert!(!bucket.remove(48));
        for want in expected {
            assert_eq!(bucket.pop_first(), Some(want));
        }
        assert!(bucket.is_empty());
        assert_eq!(bucket.pop_first(), None);
    }

    #[test]
    fn overlay_hasher_folds_state_and_distinguishes_composite_keys() {
        let build = SeededOverlayBuildHasher {
            seed: 0x0123_4567_89ab_cdef,
        };
        let hash_key = |k: (u8, usize)| build.hash_one(k);
        assert_ne!(hash_key((0, 4096)), hash_key((1, 4096)));
        assert_ne!(hash_key((0, 4096)), hash_key((0, 8192)));
        assert_ne!(hash_key((2, 0)), hash_key((0, 2)));

        // Byte-slice write must fold prior chunks rather than overwrite state.
        let hash_bytes = |b: &[u8]| {
            let mut h = build.build_hasher();
            h.write(b);
            h.finish()
        };
        assert_ne!(
            hash_bytes(b"aaaaaaaa12345678"),
            hash_bytes(b"bbbbbbbb12345678")
        );
        assert_ne!(hash_bytes(b"abc"), hash_bytes(b"abc\0"));
    }

    #[test]
    fn overlay_set_matches_hashset_across_inline_to_spilled_transitions() {
        let mut overlay = OverlaySet::new();
        let mut oracle = HashSet::new();
        for i in 0..48usize {
            let key = ((i % 6) as u8, i * 4096);
            assert_eq!(overlay.insert(key), oracle.insert(key));
            assert_eq!(overlay.insert(key), oracle.insert(key));
        }
        assert!(matches!(overlay, OverlaySet::Spilled(_)));
        for i in (0..48usize).step_by(2) {
            let key = ((i % 6) as u8, i * 4096);
            assert_eq!(overlay.remove(key), oracle.remove(&key));
            assert_eq!(overlay.remove(key), oracle.remove(&key));
        }
        for i in 0..48usize {
            let key = ((i % 6) as u8, i * 4096);
            assert_eq!(overlay.remove(key), oracle.remove(&key));
        }
    }

    /// Verbatim pre-optimization `BTreeMap<usize, BTreeSet<usize>>` buddy model
    /// used as a differential parity oracle.
    struct LegacyBuddyOracle {
        length: usize,
        free: std::collections::BTreeMap<usize, BTreeSet<usize>>,
    }

    impl LegacyBuddyOracle {
        fn new(length: usize) -> Self {
            let length = length / 4096 * 4096;
            let mut free: std::collections::BTreeMap<usize, BTreeSet<usize>> =
                std::collections::BTreeMap::new();
            let mut offset = 0;
            let mut remaining = length;
            while remaining > 0 {
                let size = 1usize << (usize::BITS - 1 - remaining.leading_zeros());
                free.entry(size).or_default().insert(offset);
                offset += size;
                remaining -= size;
            }
            Self { length, free }
        }

        fn allocate(&mut self, length: usize) -> Option<(usize, usize)> {
            let capacity = length.max(4096).checked_next_power_of_two()?;
            let (&size, _) = self
                .free
                .range(capacity..)
                .find(|(_, offsets)| !offsets.is_empty())?;
            let offset = self.free.get_mut(&size).unwrap().pop_first().unwrap();
            let mut split = size;
            while split > capacity {
                split /= 2;
                self.free.entry(split).or_default().insert(offset + split);
            }
            Some((offset, capacity))
        }

        fn can_allocate(&self, length: usize) -> bool {
            let Some(capacity) = length.max(4096).checked_next_power_of_two() else {
                return false;
            };
            self.free
                .range(capacity..)
                .any(|(_, offsets)| !offsets.is_empty())
        }

        fn truncate(&mut self, offset: usize, capacity: &mut usize, length: usize) {
            let needed = length.max(4096).next_power_of_two();
            while *capacity > needed {
                *capacity /= 2;
                self.free
                    .entry(*capacity)
                    .or_default()
                    .insert(offset + *capacity);
            }
        }

        fn free_block(&mut self, mut offset: usize, mut size: usize) {
            loop {
                let buddy = offset ^ size;
                if !self
                    .free
                    .get_mut(&size)
                    .is_some_and(|offsets| offsets.remove(&buddy))
                {
                    break;
                }
                offset = offset.min(buddy);
                size *= 2;
            }
            self.free.entry(size).or_default().insert(offset);
        }

        fn coalescing_block(
            &self,
            length: usize,
            candidates: &[(usize, usize)],
        ) -> Option<(usize, usize)> {
            let capacity = length.max(4096).checked_next_power_of_two()?;
            let mut free = self.free.clone();
            if free
                .range(capacity..)
                .any(|(_, offsets)| !offsets.is_empty())
            {
                return Some((0, 0));
            }
            for &(mut offset, mut size) in candidates {
                if size == 0 {
                    continue;
                }
                if size >= capacity {
                    return Some((offset, size));
                }
                loop {
                    let buddy = offset ^ size;
                    if !free
                        .get_mut(&size)
                        .is_some_and(|offsets| offsets.remove(&buddy))
                    {
                        break;
                    }
                    offset = offset.min(buddy);
                    size *= 2;
                    if size >= capacity {
                        return Some((offset, size));
                    }
                }
                free.entry(size).or_default().insert(offset);
            }
            None
        }

        fn used(&self) -> usize {
            self.length
                - self
                    .free
                    .iter()
                    .map(|(size, offsets)| size * offsets.len())
                    .sum::<usize>()
        }

        fn reserve_all(&mut self) -> Vec<(usize, usize)> {
            let mut held = Vec::new();
            let mut size = 1usize << (usize::BITS - 1 - self.length.leading_zeros());
            while size >= 4096 {
                while let Some(pair) = self.allocate(size) {
                    held.push(pair);
                }
                size /= 2;
            }
            held
        }
    }

    #[test]
    fn coalescing_block_handles_duplicates_already_free_and_subpage_synthetic_candidates() {
        let arena = Arena::new(16384).unwrap();
        let mut oracle = LegacyBuddyOracle::new(16384);
        let a = arena.allocate(4096).unwrap();
        let oa = oracle.allocate(4096).unwrap();
        assert_eq!((a.offset(), a.capacity()), oa);
        let b = arena.allocate(4096).unwrap();
        let ob = oracle.allocate(4096).unwrap();
        assert_eq!((b.offset(), b.capacity()), ob);
        let c = arena.allocate(4096).unwrap();
        let oc = oracle.allocate(4096).unwrap();
        assert_eq!((c.offset(), c.capacity()), oc);
        // Leave [12K..16K) free in base.

        // Duplicate candidates, zero-size candidates, already-free block, and sub-page
        // synthetic candidates that merge upward into a canonical 4K buddy in base.
        let cases: &[(&[(usize, usize)], usize)] = &[
            (
                &[
                    (0, 0),
                    (a.offset(), a.capacity()),
                    (a.offset(), a.capacity()),
                ],
                8192,
            ),
            (&[(12288, 4096), (c.offset(), c.capacity())], 8192),
            (&[(8192, 2048), (10240, 2048)], 8192),
            (&[(8192, 2048), (8192, 2048), (10240, 2048)], 8192),
            (&[(0, 3000), (3000, 3000)], 8192),
        ];
        for &(cands, req) in cases {
            assert_eq!(
                arena.coalescing_block(req, cands),
                oracle.coalescing_block(req, cands),
                "req={req} cands={cands:?}"
            );
        }
        drop((a, b, c));
        arena
            .0
            .free
            .lock()
            .unwrap()
            .assert_invariants(arena.capacity());
    }

    #[test]
    fn randomized_differential_parity_against_legacy_btree_oracle() {
        let mut rng: u64 = 0x51a7_cafe_d00d_beef;
        let mut next = || -> u64 {
            rng = splitmix64(rng.wrapping_add(1));
            rng
        };

        for &arena_bytes in &[4 << 20, (3 << 20) + 12 * 4096] {
            let arena = Arena::new(arena_bytes).unwrap();
            let mut oracle = LegacyBuddyOracle::new(arena_bytes);
            let mut live: Vec<(Extent, usize, usize, usize)> = Vec::new();
            let mut coalesce_hits = 0usize;
            let mut coalesce_spills = 0usize;

            for step in 0..5_000usize {
                let action = next() % 100;
                if action < 48 {
                    let order = (next() % 7) as u32; // 4 KiB .. 256 KiB
                    let req = ((1usize << (12 + order)) - ((next() as usize) % 2048)).max(1);
                    assert_eq!(arena.can_allocate(req), oracle.can_allocate(req));
                    let got = arena.allocate(req);
                    let want = oracle.allocate(req);
                    match (got, want) {
                        (Some(ext), Some((off, cap))) => {
                            assert_eq!(ext.offset(), off, "step={step}");
                            assert_eq!(ext.capacity(), cap, "step={step}");
                            live.push((ext, off, cap, req));
                        }
                        (None, None) => {}
                        _ => panic!("allocate mismatch at step {step}"),
                    }
                } else if action < 76 && !live.is_empty() {
                    let idx = (next() as usize) % live.len();
                    let (ext, off, cap, _) = live.swap_remove(idx);
                    drop(ext);
                    oracle.free_block(off, cap);
                } else if action < 86 && !live.is_empty() {
                    let idx = (next() as usize) % live.len();
                    let (ext, off, cap, len) = &mut live[idx];
                    let new_len = (next() as usize) % (*len + 1);
                    ext.truncate(new_len);
                    oracle.truncate(*off, cap, new_len);
                    *len = new_len;
                    assert_eq!(
                        ext.capacity(),
                        *cap,
                        "truncate capacity mismatch at step {step}"
                    );
                } else if action < 98 {
                    let req_order = (next() % 8) as u32;
                    let req = 1usize << (12 + req_order);
                    let mut cands = Vec::new();
                    if !live.is_empty() {
                        let count = ((next() as usize) % 40).min(live.len());
                        let start = (next() as usize) % live.len();
                        for i in 0..count {
                            let (_, off, cap, _) = live[(start + i) % live.len()];
                            cands.push((off, cap));
                        }
                        // Occasionally inject duplicate / zero entries to pin edge semantics.
                        if (next() & 7) == 0 && !cands.is_empty() {
                            cands.push(cands[0]);
                            cands.push((0, 0));
                        }
                    }
                    let got = arena.coalescing_block(req, &cands);
                    let want = oracle.coalescing_block(req, &cands);
                    assert_eq!(got, want, "coalescing_block mismatch at step {step}");
                    if matches!(got, Some((_, sz)) if sz > 0) {
                        coalesce_hits += 1;
                    }
                    if cands.len() > OVERLAY_INLINE_CAP && got.is_none() {
                        coalesce_spills += 1;
                    }
                } else {
                    // Periodic full reserve_all + release parity check.
                    let got_all = arena.reserve_all();
                    let want_all = oracle.reserve_all();
                    let got_pairs: Vec<(usize, usize)> =
                        got_all.iter().map(|e| (e.offset(), e.capacity())).collect();
                    assert_eq!(got_pairs, want_all, "reserve_all mismatch at step {step}");
                    assert_eq!(
                        arena.used(),
                        oracle.used(),
                        "used mismatch after reserve_all"
                    );
                    for ext in got_all {
                        let (off, cap) = (ext.offset(), ext.capacity());
                        drop(ext);
                        oracle.free_block(off, cap);
                    }
                }
                assert_eq!(arena.used(), oracle.used(), "used mismatch at step {step}");
                if step % 250 == 0 {
                    arena
                        .0
                        .free
                        .lock()
                        .unwrap()
                        .assert_invariants(arena.capacity());
                }
            }
            drop(live);
            arena
                .0
                .free
                .lock()
                .unwrap()
                .assert_invariants(arena.capacity());
            assert_eq!(arena.used(), 0);
            assert!(coalesce_hits > 20, "expected meaningful coalesce hits");
            assert!(coalesce_spills > 10, "expected spilled overlay probes");
        }
    }

    #[test]
    #[ignore = "CPU A/B microbenchmark; run with --release --ignored --nocapture --test-threads=1"]
    fn bench_arena_alloc_free_and_coalescing_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        let mut checksum = 0u64;

        // Build a 64 MiB arena fragmented into 8,192 alternating 4 KiB live extents
        // and 8,192 free 4 KiB holes (worst-case fragmented KV pool).
        let frag_arena = Arena::new(64 << 20).unwrap();
        let mut held = Vec::with_capacity(16_384);
        while let Some(ext) = frag_arena.allocate(4096) {
            held.push(ext);
        }
        let mut live_extents = Vec::with_capacity(8_192);
        for (i, ext) in held.into_iter().enumerate() {
            if i % 2 == 0 {
                live_extents.push(ext);
            } else {
                drop(ext);
            }
        }
        let cands_hit_early: Vec<(usize, usize)> = live_extents[..8]
            .iter()
            .map(|e| (e.offset(), e.capacity()))
            .collect();
        let cands_miss_128: Vec<(usize, usize)> = live_extents
            .iter()
            .step_by(8)
            .take(128)
            .map(|e| (e.offset(), e.capacity()))
            .collect();

        // 1. coalescing_block early hit (candidate #0 coalesces with free buddy in 8k-hole arena).
        let iters_hit = 2_000usize;
        let t0 = Instant::now();
        for _ in 0..iters_hit {
            if let Some((off, sz)) = frag_arena.coalescing_block(8192, &cands_hit_early) {
                checksum = checksum.wrapping_add((off ^ sz) as u64);
            }
        }
        let hit_us = t0.elapsed().as_secs_f64() * 1e6 / iters_hit as f64;

        // 2. coalescing_block miss across 128 candidates in 8k-hole arena (spilled overlay).
        let iters_miss = 2_000usize;
        let t1 = Instant::now();
        for _ in 0..iters_miss {
            let res = frag_arena.coalescing_block(65536, &cands_miss_128);
            checksum = checksum.wrapping_add(u64::from(res.is_some()));
        }
        let miss_us = t1.elapsed().as_secs_f64() * 1e6 / iters_miss as f64;

        // 3. coalescing_block already-fits fast path (freeing one 64 KiB run at end of arena).
        // Free 8 consecutive even extents at the end so a 64 KiB block is already free.
        let tail_start = live_extents.len() - 8;
        let tail_saved: Vec<_> = live_extents.drain(tail_start..).collect();
        drop(tail_saved);
        let iters_fits = 5_000usize;
        let t2 = Instant::now();
        for _ in 0..iters_fits {
            if let Some((off, sz)) = frag_arena.coalescing_block(65536, &cands_hit_early) {
                checksum = checksum.wrapping_add((off.wrapping_add(sz).wrapping_add(1)) as u64);
            }
        }
        let fits_us = t2.elapsed().as_secs_f64() * 1e6 / iters_fits as f64;

        // 4. alloc + free + can_allocate + used on heavily fragmented 8k-hole arena.
        let iters_frag = 50_000usize;
        let t3 = Instant::now();
        for i in 0..iters_frag {
            let sz = if (i & 3) == 0 { 4096 } else { 8192 };
            let can = frag_arena.can_allocate(sz);
            checksum = checksum.wrapping_add(u64::from(can));
            if let Some(ext) = frag_arena.allocate(sz) {
                checksum = checksum
                    .wrapping_add(ext.offset() as u64)
                    .wrapping_add(frag_arena.used() as u64);
                drop(ext);
            }
        }
        let frag_churn_ns = t3.elapsed().as_secs_f64() * 1e9 / iters_frag as f64;
        drop(live_extents);

        // 5. small-order alloc/truncate/free/used steady churn on clean 16 MiB arena.
        let clean_arena = Arena::new(16 << 20).unwrap();
        let iters_clean = 100_000usize;
        let t4 = Instant::now();
        let mut ring: Vec<Option<Extent>> = (0..16).map(|_| None).collect();
        for i in 0..iters_clean {
            let slot = i & 15;
            ring[slot] = None;
            let req = 4096usize << (i & 5); // 4 KiB .. 128 KiB
            if let Some(mut ext) = clean_arena.allocate(req) {
                if (i & 3) == 0 && req > 4096 {
                    ext.truncate(req / 2);
                }
                checksum = checksum
                    .wrapping_add(ext.offset() as u64)
                    .wrapping_add(clean_arena.used() as u64);
                ring[slot] = Some(ext);
            }
        }
        drop(ring);
        let clean_churn_ns = t4.elapsed().as_secs_f64() * 1e9 / iters_clean as f64;

        black_box(checksum);
        println!(
            "ARENA_AB checksum={checksum} coalesce_already_fits_us={fits_us:.3} coalesce_hit_early_us={hit_us:.3} coalesce_miss_128_us={miss_us:.3} frag_alloc_free_ns={frag_churn_ns:.1} clean_alloc_trunc_free_ns={clean_churn_ns:.1}"
        );
    }
}
