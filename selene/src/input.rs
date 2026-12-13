/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! CPU prepared-input records retained beside GPU checkpoint records.

use std::{
    collections::{HashMap, VecDeque, hash_map::RandomState},
    fs,
    hash::{BuildHasher, Hasher},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

use super::record::checksum;

/// Per-process randomly seeded SplitMix64 hasher for 32-byte `InputKey` maps.
/// Replaces SipHash-1-3 on internal cache indexes while preserving per-process
/// hash randomization against collision attacks.
#[derive(Clone, Copy)]
struct SeededKeyBuildHasher {
    seed: u64,
}

impl SeededKeyBuildHasher {
    fn new() -> Self {
        let mut h = RandomState::new().build_hasher();
        h.write_u64(0x9e37_79b9_7f4a_7c15);
        Self { seed: h.finish() }
    }
}

struct SeededKeyHasher {
    state: u64,
}

impl Hasher for SeededKeyHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_le_bytes(chunk.try_into().unwrap());
            self.state = self
                .state
                .wrapping_add(word)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15);
            self.state ^= self.state >> 30;
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = 0u64;
            for &b in rem {
                tail = (tail << 8) | u64::from(b);
            }
            self.state = self
                .state
                .wrapping_add(tail)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.state = self
            .state
            .wrapping_add(i)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.state ^= self.state >> 30;
    }

    #[inline]
    fn finish(&self) -> u64 {
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

impl BuildHasher for SeededKeyBuildHasher {
    type Hasher = SeededKeyHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        SeededKeyHasher { state: self.seed }
    }
}

const LRU_NONE: u32 = u32::MAX;

pub type InputKey = [u8; 32];
const HEADER: usize = 88;
const MAX_METADATA: u64 = 4 << 20;
const MAX_PAYLOAD: u64 = 1 << 30;
const QUEUE: usize = 8;
const ENTRY_BYTES: u64 = 256;
const MAX_DISK_RECORDS: usize = 4096;
pub const INDEX_HEADROOM_BYTES: u64 = MAX_DISK_RECORDS as u64 * ENTRY_BYTES;

#[derive(Clone, Debug)]
pub struct PreparedInputRecord {
    pub metadata: Arc<[u8]>,
    pub payload: Option<Arc<Vec<u8>>>,
}
impl PreparedInputRecord {
    fn bytes(&self) -> u64 {
        ENTRY_BYTES
            + self.metadata.len() as u64
            + self.payload.as_ref().map_or(0, |p| p.len() as u64)
    }
    fn valid(&self) -> bool {
        self.metadata.len() as u64 <= MAX_METADATA
            && self
                .payload
                .as_ref()
                .is_none_or(|p| p.len() as u64 <= MAX_PAYLOAD)
    }
}

#[derive(Default, Clone, Copy, Debug)]
pub struct InputStats {
    pub hits: u64,
    pub misses: u64,
    pub failures: u64,
    pub stored: u64,
    pub metadata_hits: u64,
    pub metadata_misses: u64,
    pub payload_hits: u64,
    pub payload_misses: u64,
    pub memory_hits: u64,
    pub disk_hits: u64,
    pub skipped: u64,
    pub queued: usize,
    pub pending_writes: usize,
    pub staging_bytes: u64,
    pub staging_limit: u64,
    pub index_bytes: u64,
    pub memory_limit: u64,
    pub memory_records: usize,
    pub memory_bytes: u64,
    pub disk_records: usize,
    pub disk_bytes: u64,
}

#[derive(Default)]
struct Usage {
    checkpoint: u64,
    input: u64,
    checkpoint_pressure: u64,
    input_pressure: u64,
    progress: u64,
}
/// Shared reservations for both concrete record kinds, including pending writes.
pub struct DiskBudget {
    limit: std::sync::atomic::AtomicU64,
    usage: Mutex<Usage>,
}
impl DiskBudget {
    pub fn new(limit: u64, checkpoint: u64) -> Arc<Self> {
        Arc::new(Self {
            limit: std::sync::atomic::AtomicU64::new(limit),
            usage: Mutex::new(Usage {
                checkpoint,
                ..Default::default()
            }),
        })
    }
    fn limit(&self) -> u64 {
        self.limit.load(std::sync::atomic::Ordering::Relaxed)
    }
    pub fn checkpoint_limit(&self) -> u64 {
        self.limit()
            .saturating_sub(self.usage.lock().unwrap().input)
    }
    pub fn set_checkpoint(&self, bytes: u64) {
        self.usage.lock().unwrap().checkpoint = bytes;
    }
    /// Lower the limit before any record is indexed, when every host's
    /// directory must hold the same records and the smallest host bounds them.
    pub fn set_limit(&self, limit: u64) {
        let mut usage = self.usage.lock().unwrap();
        self.limit
            .store(limit, std::sync::atomic::Ordering::Relaxed);
        usage.checkpoint = usage.checkpoint.min(limit);
        let excess = usage
            .checkpoint
            .saturating_add(usage.input)
            .saturating_sub(limit);
        if excess != 0 {
            usage.input_pressure = usage.input_pressure.max(excess);
        }
    }
    pub fn reserve_checkpoint(&self, bytes: u64) -> bool {
        let mut u = self.usage.lock().unwrap();
        if u.checkpoint.saturating_add(u.input).saturating_add(bytes) > self.limit() {
            u.input_pressure = u.input_pressure.max(bytes);
            false
        } else {
            u.checkpoint += bytes;
            true
        }
    }
    pub fn request_input_reclaim(&self, bytes: u64) {
        let mut u = self.usage.lock().unwrap();
        u.input_pressure = u.input_pressure.max(bytes);
    }
    pub fn checkpoint_pressure(&self) -> u64 {
        self.usage.lock().unwrap().checkpoint_pressure
    }
    fn reserve_input(&self, bytes: u64) -> bool {
        let mut u = self.usage.lock().unwrap();
        if u.checkpoint.saturating_add(u.input).saturating_add(bytes) > self.limit() {
            u.checkpoint_pressure = u.checkpoint_pressure.max(bytes);
            false
        } else {
            u.input += bytes;
            true
        }
    }
    fn clear_checkpoint_pressure(&self) {
        self.usage.lock().unwrap().checkpoint_pressure = 0;
    }
    pub fn progress(&self) -> u64 {
        self.usage.lock().unwrap().progress
    }
    fn release_input(&self, bytes: u64) {
        let mut u = self.usage.lock().unwrap();
        u.input = u.input.saturating_sub(bytes);
        u.progress += 1;
    }
    fn input_pressure(&self) -> u64 {
        self.usage.lock().unwrap().input_pressure
    }
    fn room_for_checkpoint(&self, bytes: u64) -> bool {
        let u = self.usage.lock().unwrap();
        u.checkpoint.saturating_add(u.input).saturating_add(bytes) <= self.limit()
    }
    fn clear_input_pressure_if(&self, seen: u64) {
        let mut u = self.usage.lock().unwrap();
        if u.input_pressure <= seen {
            u.input_pressure = 0;
        }
    }
}

struct Staging {
    limit: u64,
    queued: u64,
    leases: Vec<(Weak<PreparedInputRecord>, u64, bool)>,
    leased_bytes: u64,
}
impl Staging {
    fn new(limit: u64) -> Self {
        Self {
            limit,
            queued: 0,
            leases: Vec::new(),
            leased_bytes: 0,
        }
    }
    fn record_lease(&mut self, record: Weak<PreparedInputRecord>, bytes: u64, retained: bool) {
        self.leases.push((record, bytes, retained));
        self.leased_bytes = self.leased_bytes.saturating_add(bytes);
    }
    fn prune_leases(&mut self) {
        let mut index = 0;
        while index < self.leases.len() {
            let (ref record, _, retained) = self.leases[index];
            if record.strong_count() <= usize::from(retained) {
                let (_, bytes, _) = self.leases.swap_remove(index);
                self.leased_bytes = self.leased_bytes.saturating_sub(bytes);
            } else {
                index += 1;
            }
        }
    }
    fn used(&mut self) -> u64 {
        if !self.leases.is_empty() {
            self.prune_leases();
        }
        self.queued + self.leased_bytes
    }
}
struct Reservation {
    staging: Arc<Mutex<Staging>>,
    bytes: u64,
}
impl Reservation {
    fn new(staging: &Arc<Mutex<Staging>>, bytes: u64) -> Option<Self> {
        let mut state = staging.lock().unwrap();
        if state.used().saturating_add(bytes) > state.limit {
            return None;
        }
        state.queued += bytes;
        Some(Self {
            staging: staging.clone(),
            bytes,
        })
    }
}
impl Drop for Reservation {
    fn drop(&mut self) {
        let mut s = self.staging.lock().unwrap();
        s.queued = s.queued.saturating_sub(self.bytes);
    }
}

type Waiters = Arc<
    Mutex<
        HashMap<
            (InputKey, bool, u64),
            Vec<mpsc::SyncSender<Option<Arc<PreparedInputRecord>>>>,
            SeededKeyBuildHasher,
        >,
    >,
>;
enum Job {
    Invalidate(InputKey),
    Get(InputKey, bool, u64),
    Put(InputKey, Arc<PreparedInputRecord>, Reservation),
}
struct InputLookup {
    receiver: mpsc::Receiver<Option<Arc<PreparedInputRecord>>>,
}
struct Owner {
    source_stripes: [Mutex<()>; 64],
    staging: Arc<Mutex<Staging>>,
    memory_limit: u64,
    memory: Arc<Mutex<MemoryCache>>,
    /// Count of in-flight `Put` jobs whose `MemoryCache::retain` has not yet run
    /// plus queued `Invalidate` notifications/jobs not yet applied by the worker.
    /// When zero, `get_blocking` can serve in-memory hits directly without a
    /// channel/worker round-trip while preserving FIFO visibility of all mutations.
    pending_mutations: Arc<AtomicU64>,
    /// Lock-free hit counters for direct in-memory `try_get_memory_fast` hits,
    /// folded into `InputStore::stats()` so hot RAM hits never contend on the
    /// worker's `stats` mutex.
    fast_payload_hits: AtomicU64,
    fast_metadata_hits: AtomicU64,
    waiters: Waiters,
    generation: AtomicU64,
    invalidations: Arc<Mutex<Vec<InputKey>>>,
    sender: Mutex<Option<mpsc::SyncSender<Job>>>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    stats: Arc<Mutex<InputStats>>,
    directory_guard: Mutex<Option<super::record::DirectoryLock>>,
}
impl Drop for Owner {
    fn drop(&mut self) {
        self.sender.get_mut().unwrap().take();
        if let Some(t) = self.thread.get_mut().unwrap().take() {
            let _ = t.join();
        }
    }
}
#[derive(Clone)]
pub struct InputStore {
    owner: Arc<Owner>,
}
impl InputStore {
    #[cfg(any(test, feature = "test-support"))]
    pub fn start(
        memory: u64,
        directory: Option<PathBuf>,
        budget: Arc<DiskBudget>,
    ) -> crate::Result<Self> {
        Self::start_bounded(
            memory,
            directory,
            budget,
            MAX_METADATA + MAX_PAYLOAD + ENTRY_BYTES,
        )
    }
    pub fn start_bounded(
        memory: u64,
        directory: Option<PathBuf>,
        budget: Arc<DiskBudget>,
        staging_capacity: u64,
    ) -> crate::Result<Self> {
        Self::start_bounded_with_progress(memory, directory, budget, staging_capacity, None)
    }

    pub fn start_bounded_with_progress(
        memory: u64,
        directory: Option<PathBuf>,
        budget: Arc<DiskBudget>,
        staging_capacity: u64,
        observer: Option<Arc<dyn super::record::ScanObserver>>,
    ) -> crate::Result<Self> {
        let staging = Arc::new(Mutex::new(Staging::new(staging_capacity)));
        let worker_staging = staging.clone();
        let memory_cache = Arc::new(Mutex::new(MemoryCache::new(memory)));
        let worker_memory = memory_cache.clone();
        let pending_mutations = Arc::new(AtomicU64::new(0));
        let worker_pending_mutations = pending_mutations.clone();
        let (sender, receiver) = mpsc::sync_channel(QUEUE);
        let stats = Arc::new(Mutex::new(InputStats {
            memory_limit: memory,
            ..InputStats::default()
        }));
        let shared = stats.clone();
        let waiters: Waiters = Arc::new(Mutex::new(HashMap::with_hasher(
            SeededKeyBuildHasher::new(),
        )));
        let pending = waiters.clone();
        let invalidations: Arc<Mutex<Vec<InputKey>>> = Arc::new(Mutex::new(Vec::new()));
        let worker_invalidations = invalidations.clone();
        let (ready, startup) = mpsc::sync_channel(1);
        let thread = std::thread::Builder::new()
            .name("flare-input-records".into())
            .spawn(move || {
                struct WaiterGuard(Waiters);
                impl Drop for WaiterGuard {
                    fn drop(&mut self) {
                        self.0
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .clear();
                    }
                }
                let _waiters = WaiterGuard(pending.clone());
                flare_eos::lower_priority(super::disk::NICE);
                match Worker::new(
                    memory,
                    worker_memory,
                    directory,
                    budget,
                    shared,
                    worker_staging,
                    observer.as_deref(),
                ) {
                    Ok(worker) => {
                        if ready.send(Ok(())).is_ok() {
                            worker.run(
                                receiver,
                                pending,
                                worker_invalidations,
                                worker_pending_mutations,
                            );
                        }
                    }
                    Err(error) => {
                        let _ = ready.send(Err(error));
                    }
                }
            })
            .map_err(|error| super::record::io_failure("spawn prepared-input worker", error))?;
        match startup.recv() {
            Ok(Ok(())) => (),
            result => {
                drop(sender);
                let _ = thread.join();
                return Err(match result {
                    Ok(Err(error)) => error,
                    Err(error) => {
                        format!("prepared-input worker failed during startup: {error}").into()
                    }
                    Ok(Ok(())) => unreachable!(),
                });
            }
        }
        Ok(Self {
            owner: Arc::new(Owner {
                source_stripes: std::array::from_fn(|_| Mutex::new(())),
                staging,
                memory_limit: memory,
                memory: memory_cache,
                pending_mutations,
                fast_payload_hits: AtomicU64::new(0),
                fast_metadata_hits: AtomicU64::new(0),
                waiters,
                generation: AtomicU64::new(0),
                invalidations,
                sender: Mutex::new(Some(sender)),
                thread: Mutex::new(Some(thread)),
                stats,
                directory_guard: Mutex::new(None),
            }),
        })
    }
    pub fn source_guard(&self, key: InputKey) -> std::sync::MutexGuard<'_, ()> {
        let index = u64::from_le_bytes(key[..8].try_into().unwrap()) as usize
            % self.owner.source_stripes.len();
        self.owner.source_stripes[index].lock().unwrap()
    }
    pub fn retain_directory(&self, guard: super::record::DirectoryLock) {
        *self.owner.directory_guard.lock().unwrap() = Some(guard);
    }

    /// Queue saturation and I/O failures are cache misses; callers retain original inputs.
    fn lookup(&self, key: InputKey, payload: bool) -> Option<InputLookup> {
        let (reply, receiver) = mpsc::sync_channel(1);
        let mut waiters = self.owner.waiters.lock().unwrap();
        let epoch = self.owner.generation.load(Ordering::Acquire);
        if let Some(existing) = waiters.get_mut(&(key, payload, epoch)) {
            if existing.len() >= QUEUE {
                self.owner.stats.lock().unwrap().skipped += 1;
                return None;
            }
            existing.push(reply);
            return Some(InputLookup { receiver });
        }
        waiters.insert((key, payload, epoch), vec![reply]);
        self.owner.stats.lock().unwrap().queued += 1;
        let submitted = self
            .owner
            .sender
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|sender| sender.try_send(Job::Get(key, payload, epoch)).is_ok());
        if !submitted {
            waiters.remove(&(key, payload, epoch));
            let mut stats = self.owner.stats.lock().unwrap();
            stats.skipped += 1;
            stats.queued = stats.queued.saturating_sub(1);
            return None;
        }
        Some(InputLookup { receiver })
    }
    fn try_get_memory_fast(
        &self,
        key: InputKey,
        payload: bool,
    ) -> Option<Arc<PreparedInputRecord>> {
        if self.owner.memory_limit == 0
            || self.owner.pending_mutations.load(Ordering::Acquire) != 0
        {
            return None;
        }
        let record = {
            let mut memory = self.owner.memory.lock().unwrap();
            if self.owner.pending_mutations.load(Ordering::Acquire) != 0 {
                return None;
            }
            memory.get(key, payload)?
        };
        if payload {
            self.owner.fast_payload_hits.fetch_add(1, Ordering::Release);
        } else {
            self.owner
                .fast_metadata_hits
                .fetch_add(1, Ordering::Release);
        }
        Some(record)
    }
    pub fn get_blocking(&self, key: InputKey, payload: bool) -> Option<Arc<PreparedInputRecord>> {
        if let Some(record) = self.try_get_memory_fast(key, payload) {
            return Some(record);
        }
        self.lookup(key, payload)?.receiver.recv().ok().flatten()
    }
    /// Drop a record rejected by the consumer's typed metadata or payload validation.
    pub fn invalidate(&self, key: InputKey) {
        self.owner.generation.fetch_add(1, Ordering::AcqRel);
        let sender = self.owner.sender.lock().unwrap();
        {
            let mut invalidations = self.owner.invalidations.lock().unwrap();
            invalidations.push(key);
            self.owner.pending_mutations.fetch_add(1, Ordering::Release);
        }
        if let Some(sender) = sender.as_ref() {
            self.owner.stats.lock().unwrap().queued += 1;
            self.owner.pending_mutations.fetch_add(1, Ordering::Release);
            if sender.try_send(Job::Invalidate(key)).is_err() {
                self.owner.pending_mutations.fetch_sub(1, Ordering::AcqRel);
                let mut stats = self.owner.stats.lock().unwrap();
                stats.queued = stats.queued.saturating_sub(1);
            }
        }
    }
    pub fn insert(&self, key: InputKey, record: Arc<PreparedInputRecord>) {
        if !record.valid() {
            self.owner.stats.lock().unwrap().skipped += 1;
            return;
        }
        let Some(reservation) = Reservation::new(&self.owner.staging, record.bytes()) else {
            self.owner.stats.lock().unwrap().skipped += 1;
            return;
        };
        self.owner.generation.fetch_add(1, Ordering::AcqRel);
        if let Some(sender) = self.owner.sender.lock().unwrap().as_ref() {
            self.owner.stats.lock().unwrap().queued += 1;
            self.owner.pending_mutations.fetch_add(1, Ordering::Release);
            if sender.try_send(Job::Put(key, record, reservation)).is_err() {
                self.owner.pending_mutations.fetch_sub(1, Ordering::AcqRel);
                let mut stats = self.owner.stats.lock().unwrap();
                stats.queued = stats.queued.saturating_sub(1);
                stats.skipped += 1;
            }
        }
    }
    /// Reserve serialized storage before allocating an encoded CPU input record.
    pub fn insert_with(
        &self,
        key: InputKey,
        expected_serialized_bytes: u64,
        encode: impl FnOnce() -> crate::Result<PreparedInputRecord>,
    ) -> crate::Result<bool> {
        let Some(bytes) = expected_serialized_bytes.checked_add(ENTRY_BYTES) else {
            return Ok(false);
        };
        let Some(reservation) = Reservation::new(&self.owner.staging, bytes) else {
            self.owner.stats.lock().unwrap().skipped += 1;
            return Ok(false);
        };
        let record = match encode() {
            Ok(record) if record.valid() && record.bytes() <= bytes => Arc::new(record),
            Ok(_) => {
                self.owner.stats.lock().unwrap().skipped += 1;
                return Ok(false);
            }
            Err(error) => {
                self.owner.stats.lock().unwrap().failures += 1;
                return Err(error);
            }
        };
        self.owner.generation.fetch_add(1, Ordering::AcqRel);
        let sender = self.owner.sender.lock().unwrap();
        let Some(sender) = sender.as_ref() else {
            return Ok(false);
        };
        self.owner.stats.lock().unwrap().queued += 1;
        self.owner.pending_mutations.fetch_add(1, Ordering::Release);
        if sender.try_send(Job::Put(key, record, reservation)).is_err() {
            self.owner.pending_mutations.fetch_sub(1, Ordering::AcqRel);
            let mut stats = self.owner.stats.lock().unwrap();
            stats.queued = stats.queued.saturating_sub(1);
            stats.skipped += 1;
            return Ok(false);
        }
        Ok(true)
    }
    pub fn stats(&self) -> InputStats {
        let mut snapshot = *self.owner.stats.lock().unwrap();
        let fast_payload = self.owner.fast_payload_hits.load(Ordering::Acquire);
        let fast_metadata = self.owner.fast_metadata_hits.load(Ordering::Acquire);
        let fast_total = fast_payload + fast_metadata;
        snapshot.hits += fast_total;
        snapshot.memory_hits += fast_total;
        snapshot.payload_hits += fast_payload;
        snapshot.metadata_hits += fast_metadata;
        {
            let mut staging = self.owner.staging.lock().unwrap();
            snapshot.staging_bytes = staging.used();
            snapshot.staging_limit = staging.limit;
        }
        if self.owner.memory_limit != 0 {
            let mut memory = self.owner.memory.lock().unwrap();
            snapshot.memory_records = memory.len();
            snapshot.memory_bytes = memory.total_bytes();
        }
        snapshot
    }
}
struct MemoryNode {
    key: InputKey,
    record: Arc<PreparedInputRecord>,
    bytes: u64,
    prev: u32,
    next: u32,
}
struct MemoryCache {
    limit: u64,
    index: HashMap<InputKey, u32, SeededKeyBuildHasher>,
    slots: Vec<Option<MemoryNode>>,
    free: Vec<u32>,
    /// Intrusive doubly-linked LRU list (`head` = oldest / LRU, `tail` = newest / MRU).
    /// Provides O(1) hit promotion, O(1) insertion/removal, and direct slot-indexed
    /// eviction scans with zero B-tree traversals or secondary hash lookups.
    head: u32,
    tail: u32,
    resident_bytes: u64,
    leased: Vec<(Weak<PreparedInputRecord>, u64)>,
    leased_bytes: u64,
}
impl MemoryCache {
    fn new(limit: u64) -> Self {
        Self {
            limit,
            index: HashMap::with_hasher(SeededKeyBuildHasher::new()),
            slots: Vec::new(),
            free: Vec::new(),
            head: LRU_NONE,
            tail: LRU_NONE,
            resident_bytes: 0,
            leased: Vec::new(),
            leased_bytes: 0,
        }
    }
    #[inline]
    fn len(&self) -> usize {
        self.index.len()
    }
    fn prune_leased(&mut self) {
        let mut index = 0;
        while index < self.leased.len() {
            if self.leased[index].0.strong_count() == 0 {
                let (_, bytes) = self.leased.swap_remove(index);
                self.leased_bytes = self.leased_bytes.saturating_sub(bytes);
            } else {
                index += 1;
            }
        }
    }
    fn total_bytes(&mut self) -> u64 {
        if !self.leased.is_empty() {
            self.prune_leased();
        }
        self.resident_bytes + self.leased_bytes
    }
    #[inline]
    fn unlink_slot(&mut self, slot: u32) {
        let (prev, next) = {
            let node = self.slots[slot as usize].as_mut().unwrap();
            let pair = (node.prev, node.next);
            node.prev = LRU_NONE;
            node.next = LRU_NONE;
            pair
        };
        if prev != LRU_NONE {
            self.slots[prev as usize].as_mut().unwrap().next = next;
        } else {
            self.head = next;
        }
        if next != LRU_NONE {
            self.slots[next as usize].as_mut().unwrap().prev = prev;
        } else {
            self.tail = prev;
        }
    }
    #[inline]
    fn push_tail_slot(&mut self, slot: u32) {
        let old_tail = self.tail;
        {
            let node = self.slots[slot as usize].as_mut().unwrap();
            node.prev = old_tail;
            node.next = LRU_NONE;
        }
        if old_tail != LRU_NONE {
            self.slots[old_tail as usize].as_mut().unwrap().next = slot;
        } else {
            self.head = slot;
        }
        self.tail = slot;
    }
    #[inline]
    fn move_to_tail(&mut self, slot: u32) {
        if self.tail == slot {
            return;
        }
        self.unlink_slot(slot);
        self.push_tail_slot(slot);
    }
    fn remove_slot(&mut self, slot: u32) -> MemoryNode {
        self.unlink_slot(slot);
        let node = self.slots[slot as usize].take().unwrap();
        let removed = self.index.remove(&node.key);
        debug_assert_eq!(removed, Some(slot));
        self.free.push(slot);
        self.resident_bytes = self.resident_bytes.saturating_sub(node.bytes);
        node
    }
    fn invalidate_key(&mut self, key: &InputKey) {
        if let Some(&slot) = self.index.get(key) {
            let node = self.remove_slot(slot);
            if Arc::strong_count(&node.record) > 1 {
                self.leased.push((Arc::downgrade(&node.record), node.bytes));
                self.leased_bytes += node.bytes;
            }
        }
    }
    fn get(&mut self, key: InputKey, payload: bool) -> Option<Arc<PreparedInputRecord>> {
        let &slot = self.index.get(&key)?;
        let record = {
            let node = self.slots[slot as usize].as_ref().unwrap();
            if payload && node.record.payload.is_none() {
                return None;
            }
            node.record.clone()
        };
        if self.tail != slot {
            self.move_to_tail(slot);
        }
        Some(record)
    }
    fn retain(&mut self, key: InputKey, record: Arc<PreparedInputRecord>) -> bool {
        let record_bytes = record.bytes();
        if self.limit == 0 || record_bytes > self.limit {
            return false;
        }
        let existing_slot = self.index.get(&key).copied();
        let existing_reclaimable = if let Some(slot) = existing_slot {
            let node = self.slots[slot as usize].as_ref().unwrap();
            if node.record.payload.is_some() || record.payload.is_none() {
                return false;
            }
            if Arc::strong_count(&node.record) == 1 {
                node.bytes
            } else {
                0
            }
        } else {
            0
        };
        let total = self.total_bytes();
        let headroom = self.limit - record_bytes;
        let target_free = total.saturating_sub(headroom);
        let mut inline_victims = [LRU_NONE; 16];
        let mut inline_len = 0usize;
        let mut extra_victims: Vec<u32> = Vec::new();
        if target_free > existing_reclaimable {
            let mut remaining = target_free - existing_reclaimable;
            // Verify unleased entries can satisfy the budget before mutating the cache.
            let mut cur = self.head;
            while cur != LRU_NONE {
                let node = self.slots[cur as usize].as_ref().unwrap();
                let next = node.next;
                if Some(cur) != existing_slot && Arc::strong_count(&node.record) == 1 {
                    if inline_len < inline_victims.len() {
                        inline_victims[inline_len] = cur;
                        inline_len += 1;
                    } else {
                        extra_victims.push(cur);
                    }
                    remaining = remaining.saturating_sub(node.bytes);
                    if remaining == 0 {
                        break;
                    }
                }
                cur = next;
            }
            if remaining > 0 {
                return false;
            }
        }
        for &victim_slot in &inline_victims[..inline_len] {
            self.remove_slot(victim_slot);
        }
        for victim_slot in extra_victims {
            self.remove_slot(victim_slot);
        }
        if let Some(slot) = existing_slot {
            // In-place metadata -> payload upgrade: reuse the existing slot and hash entry.
            let old_node = self.slots[slot as usize].as_mut().unwrap();
            let old_bytes = old_node.bytes;
            let old_record = std::mem::replace(&mut old_node.record, record);
            old_node.bytes = record_bytes;
            self.resident_bytes = self.resident_bytes.saturating_sub(old_bytes) + record_bytes;
            if Arc::strong_count(&old_record) > 1 {
                self.leased.push((Arc::downgrade(&old_record), old_bytes));
                self.leased_bytes += old_bytes;
            }
            self.move_to_tail(slot);
        } else {
            let slot = if let Some(free_slot) = self.free.pop() {
                self.slots[free_slot as usize] = Some(MemoryNode {
                    key,
                    record,
                    bytes: record_bytes,
                    prev: LRU_NONE,
                    next: LRU_NONE,
                });
                free_slot
            } else {
                let new_slot =
                    u32::try_from(self.slots.len()).expect("memory cache slot count fits in u32");
                self.slots.push(Some(MemoryNode {
                    key,
                    record,
                    bytes: record_bytes,
                    prev: LRU_NONE,
                    next: LRU_NONE,
                }));
                new_slot
            };
            self.index.insert(key, slot);
            self.push_tail_slot(slot);
            self.resident_bytes += record_bytes;
        }
        true
    }
    #[cfg(test)]
    fn assert_lru_invariants(&self) -> u64 {
        let mut count = 0usize;
        let mut bytes = 0u64;
        let mut cur = self.head;
        let mut prev = LRU_NONE;
        while cur != LRU_NONE {
            let node = self.slots[cur as usize]
                .as_ref()
                .expect("live LRU slot must be occupied");
            assert_eq!(node.prev, prev, "MemoryCache prev link mismatch");
            assert_eq!(self.index.get(&node.key), Some(&cur));
            count += 1;
            bytes += node.record.bytes();
            assert_eq!(node.bytes, node.record.bytes());
            assert!(count <= self.slots.len(), "MemoryCache LRU cycle detected");
            prev = cur;
            cur = node.next;
        }
        assert_eq!(prev, self.tail, "MemoryCache tail link mismatch");
        assert_eq!(count, self.index.len(), "MemoryCache LRU len mismatch");
        assert_eq!(
            bytes, self.resident_bytes,
            "MemoryCache resident_bytes mismatch"
        );
        bytes
    }
}
struct DiskNode {
    key: InputKey,
    bytes: u64,
    has_payload: bool,
    prev: u32,
    next: u32,
}
/// O(1) slot-arena + intrusive doubly-linked LRU index for on-disk prepared inputs.
///
/// Startup `scan` inserts entries in ascending `InputKey` order (`file_name` hex
/// sort order) so untouched boot-scanned records sit oldest-first in ascending key
/// order, matching the prior `BTreeSet<(0, key)>` tie-break order exactly; every
/// subsequent touch or write moves or appends at `tail`.
struct DiskIndex {
    index: HashMap<InputKey, u32, SeededKeyBuildHasher>,
    slots: Vec<Option<DiskNode>>,
    free: Vec<u32>,
    head: u32,
    tail: u32,
    resident_bytes: u64,
}
impl DiskIndex {
    fn new() -> Self {
        Self {
            index: HashMap::with_hasher(SeededKeyBuildHasher::new()),
            slots: Vec::new(),
            free: Vec::new(),
            head: LRU_NONE,
            tail: LRU_NONE,
            resident_bytes: 0,
        }
    }
    #[inline]
    fn len(&self) -> usize {
        self.index.len()
    }
    #[inline]
    fn contains_key(&self, key: &InputKey) -> bool {
        self.index.contains_key(key)
    }
    #[inline]
    fn get(&self, key: &InputKey) -> Option<(u64, bool)> {
        let &slot = self.index.get(key)?;
        let node = self.slots[slot as usize].as_ref().unwrap();
        Some((node.bytes, node.has_payload))
    }
    #[inline]
    fn oldest_key(&self) -> Option<InputKey> {
        if self.head == LRU_NONE {
            None
        } else {
            Some(self.slots[self.head as usize].as_ref().unwrap().key)
        }
    }
    #[inline]
    fn unlink_slot(&mut self, slot: u32) {
        let (prev, next) = {
            let node = self.slots[slot as usize].as_mut().unwrap();
            let pair = (node.prev, node.next);
            node.prev = LRU_NONE;
            node.next = LRU_NONE;
            pair
        };
        if prev != LRU_NONE {
            self.slots[prev as usize].as_mut().unwrap().next = next;
        } else {
            self.head = next;
        }
        if next != LRU_NONE {
            self.slots[next as usize].as_mut().unwrap().prev = prev;
        } else {
            self.tail = prev;
        }
    }
    #[inline]
    fn push_tail_slot(&mut self, slot: u32) {
        let old_tail = self.tail;
        {
            let node = self.slots[slot as usize].as_mut().unwrap();
            node.prev = old_tail;
            node.next = LRU_NONE;
        }
        if old_tail != LRU_NONE {
            self.slots[old_tail as usize].as_mut().unwrap().next = slot;
        } else {
            self.head = slot;
        }
        self.tail = slot;
    }
    #[inline]
    fn move_to_tail(&mut self, slot: u32) {
        if self.tail == slot {
            return;
        }
        self.unlink_slot(slot);
        self.push_tail_slot(slot);
    }
    fn insert(&mut self, key: InputKey, bytes: u64, has_payload: bool) -> Option<u64> {
        if let Some(&slot) = self.index.get(&key) {
            let prev_bytes = {
                let node = self.slots[slot as usize].as_mut().unwrap();
                let prev = node.bytes;
                node.bytes = bytes;
                node.has_payload = has_payload;
                prev
            };
            self.resident_bytes = self.resident_bytes.saturating_sub(prev_bytes) + bytes;
            self.move_to_tail(slot);
            return Some(prev_bytes);
        }
        let slot = if let Some(free_slot) = self.free.pop() {
            self.slots[free_slot as usize] = Some(DiskNode {
                key,
                bytes,
                has_payload,
                prev: LRU_NONE,
                next: LRU_NONE,
            });
            free_slot
        } else {
            let new_slot =
                u32::try_from(self.slots.len()).expect("disk index slot count fits in u32");
            self.slots.push(Some(DiskNode {
                key,
                bytes,
                has_payload,
                prev: LRU_NONE,
                next: LRU_NONE,
            }));
            new_slot
        };
        self.index.insert(key, slot);
        self.push_tail_slot(slot);
        self.resident_bytes += bytes;
        None
    }
    fn touch(&mut self, key: &InputKey) {
        if let Some(&slot) = self.index.get(key) {
            self.move_to_tail(slot);
        }
    }
    fn remove(&mut self, key: &InputKey) -> Option<u64> {
        let slot = self.index.remove(key)?;
        self.unlink_slot(slot);
        let node = self.slots[slot as usize].take().unwrap();
        self.free.push(slot);
        self.resident_bytes = self.resident_bytes.saturating_sub(node.bytes);
        Some(node.bytes)
    }
    #[cfg(test)]
    fn assert_lru_invariants(&self) -> u64 {
        let mut count = 0usize;
        let mut bytes = 0u64;
        let mut cur = self.head;
        let mut prev = LRU_NONE;
        while cur != LRU_NONE {
            let node = self.slots[cur as usize]
                .as_ref()
                .expect("live DiskIndex slot must be occupied");
            assert_eq!(node.prev, prev, "DiskIndex prev link mismatch");
            assert_eq!(self.index.get(&node.key), Some(&cur));
            count += 1;
            bytes += node.bytes;
            assert!(count <= self.slots.len(), "DiskIndex LRU cycle detected");
            prev = cur;
            cur = node.next;
        }
        assert_eq!(prev, self.tail, "DiskIndex tail link mismatch");
        assert_eq!(count, self.index.len(), "DiskIndex LRU len mismatch");
        assert_eq!(
            bytes, self.resident_bytes,
            "DiskIndex resident_bytes mismatch"
        );
        bytes
    }
}
struct Worker {
    staging: Arc<Mutex<Staging>>,
    limit: u64,
    directory: Option<PathBuf>,
    budget: Arc<DiskBudget>,
    stats: Arc<Mutex<InputStats>>,
    memory: Arc<Mutex<MemoryCache>>,
    disk: DiskIndex,
    orphan_bytes: u64,
    disk_writes_blocked: bool,
}
impl Worker {
    fn new(
        limit: u64,
        memory: Arc<Mutex<MemoryCache>>,
        directory: Option<PathBuf>,
        budget: Arc<DiskBudget>,
        stats: Arc<Mutex<InputStats>>,
        staging: Arc<Mutex<Staging>>,
        observer: Option<&dyn super::record::ScanObserver>,
    ) -> crate::Result<Self> {
        let mut w = Self {
            staging,
            limit,
            directory,
            budget,
            stats,
            memory,
            disk: DiskIndex::new(),
            orphan_bytes: 0,
            disk_writes_blocked: false,
        };
        if let Err(error) = w.scan(observer) {
            w.budget.release_input(w.disk.resident_bytes);
            return Err(error);
        }
        w.refresh();
        Ok(w)
    }
    fn insert_disk_entry(&mut self, key: InputKey, bytes: u64, has_payload: bool) -> Option<u64> {
        self.disk.insert(key, bytes, has_payload)
    }
    fn touch_disk_entry(&mut self, key: &InputKey) {
        self.disk.touch(key);
    }
    fn scan(
        &mut self,
        observer: Option<&dyn super::record::ScanObserver>,
    ) -> crate::Result<()> {
        const LABEL: &str = "scanning prepared inputs";
        let Some(directory) = &self.directory else {
            return Ok(());
        };
        let failure = |action: &str, path: &Path, error| {
            super::record::io_failure(format!("{action} {}", path.display()), error)
        };
        let mut entries = Vec::new();
        let mut temporaries = Vec::new();
        for entry in fs::read_dir(directory)
            .map_err(|error| failure("scan prepared-input directory", directory, error))?
        {
            let entry = entry.map_err(|error| {
                failure("read prepared-input directory entry", directory, error)
            })?;
            let path = entry.path();
            let kind = entry
                .file_type()
                .map_err(|error| failure("inspect prepared-input directory entry", &path, error))?;
            if !kind.is_file() {
                continue;
            }
            if path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(is_temporary_name)
            {
                temporaries.push(path);
                continue;
            }
            if path
                .extension()
                .is_none_or(|extension| extension != "input")
            {
                continue;
            }
            entries.push(path);
        }
        entries.sort_unstable_by(|a, b| a.as_os_str().cmp(b.as_os_str()));
        if let Some(observer) = observer
            && !entries.is_empty()
        {
            observer.start(LABEL, entries.len());
        }
        let mut inspected = super::record::par_map_with_progress(
            &entries,
            |delta| {
                if let Some(observer) = observer {
                    observer.advance(LABEL, delta);
                }
            },
            |path| inspect(path),
        );
        if let Some(pos) = inspected.iter().position(|result| {
            matches!(result, Err(error) if error.kind() != std::io::ErrorKind::InvalidData)
        }) {
            return Err(failure(
                "read prepared-input record",
                &entries[pos],
                inspected.swap_remove(pos).unwrap_err(),
            ));
        }
        for path in temporaries {
            fs::remove_file(&path).map_err(|error| {
                failure("remove incomplete prepared-input record", &path, error)
            })?;
        }
        let mut prev_scanned_key: Option<InputKey> = None;
        for (path, result) in entries.into_iter().zip(inspected) {
            match result {
                Ok((key, bytes, has_payload))
                    if self.disk.len() < MAX_DISK_RECORDS && self.budget.reserve_input(bytes) =>
                {
                    debug_assert!(prev_scanned_key.is_none_or(|prev| prev < key));
                    prev_scanned_key = Some(key);
                    self.insert_disk_entry(key, bytes, has_payload);
                }
                _ => fs::remove_file(&path)
                    .map_err(|error| failure("remove prepared-input record", &path, error))?,
            }
        }
        Ok(())
    }
    fn completed(&self) {
        let mut s = self.stats.lock().unwrap();
        s.queued = s.queued.saturating_sub(1);
    }
    fn apply_invalidate(
        &mut self,
        key: InputKey,
        pending: &mut VecDeque<(InputKey, Arc<PreparedInputRecord>, Instant, Reservation)>,
    ) {
        let before = pending.len();
        pending.retain(|(pending_key, _, _, _)| *pending_key != key);
        for _ in pending.len()..before {
            self.completed();
        }
        if self.limit != 0 {
            self.memory.lock().unwrap().invalidate_key(&key);
        }
        self.remove_disk(&key);
    }
    fn drain_invalidations(
        &mut self,
        invalidations: &Mutex<Vec<InputKey>>,
        pending_mutations: &AtomicU64,
        pending: &mut VecDeque<(InputKey, Arc<PreparedInputRecord>, Instant, Reservation)>,
    ) {
        let batch = std::mem::take(&mut *invalidations.lock().unwrap());
        if batch.is_empty() {
            return;
        }
        let count = batch.len() as u64;
        for key in batch {
            self.apply_invalidate(key, pending);
        }
        pending_mutations.fetch_sub(count, Ordering::AcqRel);
    }
    fn run(
        mut self,
        receiver: mpsc::Receiver<Job>,
        waiters: Waiters,
        invalidations: Arc<Mutex<Vec<InputKey>>>,
        pending_mutations: Arc<AtomicU64>,
    ) {
        flare_eos::lower_priority(super::disk::NICE);
        let mut pending: VecDeque<(InputKey, Arc<PreparedInputRecord>, Instant, Reservation)> =
            VecDeque::new();
        let mut disconnected = false;
        loop {
            self.drain_invalidations(&invalidations, &pending_mutations, &mut pending);
            self.reclaim();
            if pending.is_empty() {
                self.budget.clear_checkpoint_pressure();
            }
            let waiting = pending.len();
            for _ in 0..waiting {
                let (key, record, until, reservation) = pending.pop_front().unwrap();
                if !self.write(key, record.clone()) {
                    if Instant::now() < until {
                        pending.push_back((key, record, until, reservation));
                    } else {
                        self.stats.lock().unwrap().skipped += 1;
                        self.completed();
                    }
                } else {
                    self.completed();
                }
            }
            if disconnected && pending.is_empty() {
                break;
            }
            match receiver.recv_timeout(Duration::from_millis(10)) {
                Ok(Job::Invalidate(key)) => {
                    self.apply_invalidate(key, &mut pending);
                    self.completed();
                    pending_mutations.fetch_sub(1, Ordering::AcqRel);
                }
                Ok(Job::Get(key, payload, epoch)) => {
                    self.drain_invalidations(&invalidations, &pending_mutations, &mut pending);
                    let value = self.get(key, payload);
                    let mut s = self.stats.lock().unwrap();
                    s.queued = s.queued.saturating_sub(1);
                    if value.is_some() {
                        s.hits += 1;
                        if payload {
                            s.payload_hits += 1;
                        } else {
                            s.metadata_hits += 1;
                        }
                    } else {
                        s.misses += 1;
                        if payload {
                            s.payload_misses += 1;
                        } else {
                            s.metadata_misses += 1;
                        }
                    }
                    drop(s);
                    if let Some(replies) = waiters.lock().unwrap().remove(&(key, payload, epoch)) {
                        for reply in replies {
                            let _ = reply.try_send(value.clone());
                        }
                    }
                }
                Ok(Job::Put(key, record, reservation)) => {
                    self.retain(key, record.clone());
                    // Memory state is already visible; release fast-path readers before any
                    // synchronous disk write / fsync runs.
                    pending_mutations.fetch_sub(1, Ordering::AcqRel);
                    if !self.write(key, record.clone()) {
                        if pending.len() < QUEUE {
                            pending.push_back((
                                key,
                                record,
                                Instant::now() + Duration::from_secs(1),
                                reservation,
                            ));
                        } else {
                            self.stats.lock().unwrap().skipped += 1;
                            self.completed();
                        }
                    } else {
                        self.completed();
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => (),
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    disconnected = true;
                    if !pending.is_empty() {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                }
            }
            self.stats.lock().unwrap().pending_writes = pending.len();
            self.refresh();
        }
    }
    fn get(&mut self, key: InputKey, payload: bool) -> Option<Arc<PreparedInputRecord>> {
        if self.limit != 0 {
            if let Some(record) = self.memory.lock().unwrap().get(key, payload) {
                self.stats.lock().unwrap().memory_hits += 1;
                return Some(record);
            }
        }
        let entry_bytes = {
            let (bytes, has_payload) = self.disk.get(&key)?;
            if payload && !has_payload {
                return None;
            }
            bytes
        };
        self.touch_disk_entry(&key);
        let path = record_path(self.directory.as_ref()?, &key);
        let opened = match open_and_parse(&path) {
            Ok(opened) => opened,
            Err(_) => {
                self.stats.lock().unwrap().failures += 1;
                self.remove_disk(&key);
                return None;
            }
        };
        let metadata_bytes = opened.metadata_len as u64;
        let bytes = if payload {
            entry_bytes
                .saturating_add(metadata_bytes)
                .saturating_add(ENTRY_BYTES)
        } else {
            metadata_bytes
                .saturating_mul(2)
                .saturating_add(ENTRY_BYTES + HEADER as u64)
        };
        let reservation = Reservation::new(&self.staging, bytes)?;
        match read_opened_body(opened, key, payload, bytes) {
            Ok(record) => {
                self.stats.lock().unwrap().disk_hits += 1;
                let record = Arc::new(record);
                let retained = self.retain(key, record.clone());
                self.staging
                    .lock()
                    .unwrap()
                    .record_lease(Arc::downgrade(&record), bytes, retained);
                drop(reservation);
                Some(record)
            }
            Err(_) => {
                self.stats.lock().unwrap().failures += 1;
                self.remove_disk(&key);
                None
            }
        }
    }
    fn retain(&mut self, key: InputKey, record: Arc<PreparedInputRecord>) -> bool {
        if self.limit == 0 {
            return false;
        }
        self.memory.lock().unwrap().retain(key, record)
    }
    fn remove_disk(&mut self, key: &InputKey) -> bool {
        if !self.disk.contains_key(key) {
            return false;
        }
        let Some(directory) = &self.directory else {
            return false;
        };
        match fs::remove_file(record_path(directory, key)) {
            Ok(()) => (),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => (),
            Err(_) => return false,
        }
        let bytes = self.disk.remove(key).unwrap();
        self.budget.release_input(bytes);
        true
    }
    fn evict_disk(&mut self) -> bool {
        let Some(key) = self.disk.oldest_key() else {
            return false;
        };
        self.remove_disk(&key)
    }
    fn reclaim(&mut self) {
        let pressure = self.budget.input_pressure();
        if pressure != 0 {
            while !self.budget.room_for_checkpoint(pressure) && self.evict_disk() {}
            self.budget.clear_input_pressure_if(pressure);
        }
    }
    fn write(&mut self, key: InputKey, record: Arc<PreparedInputRecord>) -> bool {
        let Some(dir) = self.directory.clone() else {
            return true;
        };
        if self.disk_writes_blocked {
            self.stats.lock().unwrap().skipped += 1;
            return true;
        }
        if self
            .disk
            .get(&key)
            .is_some_and(|(_, has_payload)| has_payload || record.payload.is_none())
        {
            return true;
        }
        while !self.disk.contains_key(&key) && self.disk.len() >= MAX_DISK_RECORDS {
            if !self.evict_disk() {
                return true;
            }
        }
        let bytes = HEADER as u64
            + record.metadata.len() as u64
            + record.payload.as_ref().map_or(0, |p| p.len() as u64);
        if bytes > self.budget.limit() {
            self.stats.lock().unwrap().skipped += 1;
            return true;
        }
        while !self.budget.reserve_input(bytes) {
            if !self.evict_disk() {
                return false;
            }
        }
        let path = record_path(&dir, &key);
        match write(&path, key, &record) {
            Ok(()) => {
                if let Some(prev_bytes) =
                    self.insert_disk_entry(key, bytes, record.payload.is_some())
                {
                    self.budget.release_input(prev_bytes);
                }
                self.stats.lock().unwrap().stored += 1;
            }
            Err(WriteFailure {
                temporary_retained,
                error: _error,
            }) => {
                if temporary_retained {
                    self.orphan_bytes += bytes;
                    self.disk_writes_blocked = true;
                } else {
                    self.budget.release_input(bytes);
                }
                self.stats.lock().unwrap().failures += 1;
            }
        }
        true
    }
    fn refresh(&mut self) {
        let (memory_records, memory_bytes) = if self.limit == 0 {
            (0, 0)
        } else {
            let mut memory = self.memory.lock().unwrap();
            (memory.len(), memory.total_bytes())
        };
        let mut s = self.stats.lock().unwrap();
        s.memory_records = memory_records;
        s.memory_bytes = memory_bytes;
        s.disk_records = self.disk.len();
        s.index_bytes = self.disk.len() as u64 * ENTRY_BYTES;
        s.memory_limit = self.limit;
        s.disk_bytes = self.disk.resident_bytes + self.orphan_bytes;
    }
}
fn is_temporary_name(name: &str) -> bool {
    name.strip_suffix(".input.pending").is_some_and(|key| {
        key.len() == 64
            && key
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    })
}
fn file_name_bytes(key: &InputKey) -> [u8; 70] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut bytes = [0u8; 70];
    for (index, &byte) in key.iter().enumerate() {
        bytes[index * 2] = HEX[(byte >> 4) as usize];
        bytes[index * 2 + 1] = HEX[(byte & 0x0f) as usize];
    }
    bytes[64..70].copy_from_slice(b".input");
    bytes
}
fn record_path(directory: &Path, key: &InputKey) -> PathBuf {
    let bytes = file_name_bytes(key);
    let name = std::str::from_utf8(&bytes).expect("ASCII hex file name is valid UTF-8");
    directory.join(name)
}
#[cfg(test)]
fn file_name(key: &InputKey) -> String {
    let bytes = file_name_bytes(key);
    std::str::from_utf8(&bytes)
        .expect("ASCII hex file name is valid UTF-8")
        .to_owned()
}
fn header(key: InputKey, record: &PreparedInputRecord) -> [u8; HEADER] {
    let mut h = [0; HEADER];
    h[..8].copy_from_slice(b"FLAREINP");
    h[8..12].copy_from_slice(&1u32.to_le_bytes());
    h[12..16].copy_from_slice(&u32::from(record.payload.is_some()).to_le_bytes());
    h[16..48].copy_from_slice(&key);
    h[48..56].copy_from_slice(&(record.metadata.len() as u64).to_le_bytes());
    h[56..64]
        .copy_from_slice(&(record.payload.as_ref().map_or(0, |p| p.len()) as u64).to_le_bytes());
    h[64..72].copy_from_slice(&checksum(&record.metadata).to_le_bytes());
    h[72..80].copy_from_slice(
        &record
            .payload
            .as_ref()
            .map_or(0, |p| checksum(p))
            .to_le_bytes(),
    );
    let sum = checksum(&h[..80]);
    h[80..88].copy_from_slice(&sum.to_le_bytes());
    h
}
fn parse(h: &[u8; HEADER], length: u64) -> std::io::Result<(InputKey, usize, usize, bool)> {
    let value = |offset| u64::from_le_bytes(h[offset..offset + 8].try_into().unwrap());
    let metadata = value(48);
    let payload = value(56);
    if checksum(&h[..80]) != value(80)
        || &h[..8] != b"FLAREINP"
        || h[8..12] != 1u32.to_le_bytes()
        || h[12..16] != [0, 0, 0, 0] && h[12..16] != [1, 0, 0, 0]
        || metadata > MAX_METADATA
        || payload > MAX_PAYLOAD
        || HEADER as u64 + metadata + payload != length
        || h[12] == 0 && payload != 0
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid prepared-input header",
        ));
    }
    Ok((
        h[16..48].try_into().unwrap(),
        metadata as usize,
        payload as usize,
        h[12] == 1,
    ))
}
struct OpenedInput {
    file: fs::File,
    header: [u8; HEADER],
    key: InputKey,
    metadata_len: usize,
    payload_len: usize,
    present: bool,
}
fn open_and_parse(path: &Path) -> std::io::Result<OpenedInput> {
    let mut file = fs::File::open(path)?;
    let length = file.metadata()?.len();
    let mut header = [0; HEADER];
    file.read_exact(&mut header)?;
    let (key, metadata_len, payload_len, present) = parse(&header, length)?;
    Ok(OpenedInput {
        file,
        header,
        key,
        metadata_len,
        payload_len,
        present,
    })
}
fn inspect(path: &Path) -> std::io::Result<(InputKey, u64, bool)> {
    let mut f = fs::File::open(path)?;
    let length = f.metadata()?.len();
    if length < HEADER as u64 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "truncated prepared-input header",
        ));
    }
    let mut h = [0; HEADER];
    f.read_exact(&mut h)?;
    let (key, _, _, has_payload) = parse(&h, length)?;
    let expected_name_bytes = file_name_bytes(&key);
    let expected_name =
        std::str::from_utf8(&expected_name_bytes).expect("ASCII hex file name is valid UTF-8");
    if path.file_name().is_none_or(|n| n != expected_name) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "prepared-input key differs from file name",
        ));
    }
    Ok((key, length, has_payload))
}
#[cfg(test)]
fn read(path: &Path, expected: InputKey, payload: bool) -> std::io::Result<PreparedInputRecord> {
    let opened = open_and_parse(path)?;
    read_opened_body(opened, expected, payload, u64::MAX)
}
fn read_opened_body(
    mut opened: OpenedInput,
    expected: InputKey,
    payload: bool,
    limit: u64,
) -> std::io::Result<PreparedInputRecord> {
    if opened.key != expected {
        return Err(std::io::Error::other("prepared-input identity mismatch"));
    }
    let bytes = HEADER as u64
        + 2 * opened.metadata_len as u64
        + if payload { opened.payload_len as u64 } else { 0 }
        + ENTRY_BYTES;
    if bytes > limit {
        return Err(std::io::Error::other(
            "prepared input exceeds reserved read window",
        ));
    }
    let mut metadata = vec![0; opened.metadata_len];
    opened.file.read_exact(&mut metadata)?;
    if checksum(&metadata) != u64::from_le_bytes(opened.header[64..72].try_into().unwrap()) {
        return Err(std::io::Error::other(
            "prepared-input metadata checksum mismatch",
        ));
    }
    let data = if payload && opened.present {
        let mut data = vec![0; opened.payload_len];
        opened.file.read_exact(&mut data)?;
        if checksum(&data) != u64::from_le_bytes(opened.header[72..80].try_into().unwrap()) {
            return Err(std::io::Error::other(
                "prepared-input payload checksum mismatch",
            ));
        }
        Some(Arc::new(data))
    } else {
        None
    };
    if payload && !opened.present {
        return Err(std::io::Error::other("prepared-input payload absent"));
    }
    Ok(PreparedInputRecord {
        metadata: metadata.into(),
        payload: data,
    })
}
#[derive(Debug)]
struct WriteFailure {
    temporary_retained: bool,
    error: std::io::Error,
}
fn write(
    path: &Path,
    key: InputKey,
    record: &PreparedInputRecord,
) -> std::result::Result<(), WriteFailure> {
    let temporary = path.with_extension("input.pending");
    let result: std::io::Result<()> = (|| {
        let mut f = fs::File::create(&temporary)?;
        f.write_all(&header(key, record))?;
        f.write_all(&record.metadata)?;
        if let Some(payload) = &record.payload {
            f.write_all(payload)?;
        }
        f.sync_data()?;
        drop(f);
        fs::rename(&temporary, path)
    })();
    match result {
        Ok(()) => Ok(()),
        Err(error) => {
            let temporary_retained = match fs::remove_file(&temporary) {
                Ok(()) => false,
                Err(cleanup) if cleanup.kind() == std::io::ErrorKind::NotFound => false,
                Err(_) => true,
            };
            Err(WriteFailure {
                temporary_retained,
                error,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    struct Directory(PathBuf);
    impl Directory {
        fn new() -> Self {
            static SERIAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "flare-input-test-{}-{}",
                std::process::id(),
                SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            ));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    fn record(payload: bool) -> Arc<PreparedInputRecord> {
        Arc::new(PreparedInputRecord {
            metadata: Arc::from(&b"geometry"[..]),
            payload: payload.then(|| Arc::new(b"tensor bytes".to_vec())),
        })
    }
    fn wait(store: &InputStore, predicate: impl Fn(InputStats) -> bool) {
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while !predicate(store.stats()) {
            assert!(
                std::time::Instant::now() < deadline,
                "stats {:?}",
                store.stats()
            );
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    #[test]
    fn codec_metadata_is_lazy_and_corruption_is_rejected() {
        let dir = Directory::new();
        let key = [7; 32];
        let path = dir.0.join(file_name(&key));
        write(&path, key, &record(true)).unwrap();
        assert!(read(&path, key, false).unwrap().payload.is_none());
        assert_eq!(
            &*read(&path, key, true).unwrap().payload.unwrap(),
            b"tensor bytes"
        );
        let mut bytes = fs::read(&path).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        fs::write(&path, &bytes).unwrap();
        assert!(read(&path, key, false).is_ok());
        assert!(read(&path, key, true).is_err());
        bytes[48] ^= 1;
        fs::write(&path, &bytes).unwrap();
        assert!(read(&path, key, false).is_err());
    }
    #[test]
    fn codec_bounds_lengths_before_allocating_and_rejects_wrong_keys() {
        let dir = Directory::new();
        let key = [1; 32];
        let path = dir.0.join(file_name(&key));
        write(&path, key, &record(false)).unwrap();
        assert!(read(&path, [2; 32], false).is_err());
        let mut h = header(key, &record(false));
        h[48..56].copy_from_slice(&(MAX_METADATA + 1).to_le_bytes());
        let sum = checksum(&h[..80]);
        h[80..88].copy_from_slice(&sum.to_le_bytes());
        assert!(parse(&h, HEADER as u64 + MAX_METADATA + 1).is_err());
    }
    #[test]
    fn memory_only_reuses_payload_and_zero_memory_retains_nothing() {
        for limit in [0, 4096] {
            let store = InputStore::start(limit, None, DiskBudget::new(0, 0)).unwrap();
            store.insert([1; 32], record(true));
            let found = store.get_blocking([1; 32], true);
            assert_eq!(found.is_some(), limit != 0);
            wait(&store, |s| s.queued == 0);
            assert_eq!(store.stats().memory_records, usize::from(limit != 0));
        }
    }
    #[test]
    fn disk_only_restarts_and_metadata_can_be_upgraded() {
        let dir = Directory::new();
        let key = [3; 32];
        {
            let store =
                InputStore::start(0, Some(dir.0.clone()), DiskBudget::new(4096, 0)).unwrap();
            store.insert(key, record(false));
            wait(&store, |s| s.stored == 1);
            assert!(store.get_blocking(key, false).is_some());
            assert!(store.get_blocking(key, true).is_none());
            store.insert(key, record(true));
            wait(&store, |s| s.stored == 2);
            assert_eq!(store.stats().memory_bytes, 0);
        }
        let store = InputStore::start(0, Some(dir.0.clone()), DiskBudget::new(4096, 0)).unwrap();
        assert!(store.get_blocking(key, true).is_some());
        assert_eq!(store.stats().disk_records, 1);
    }
    #[test]
    fn live_leases_prevent_memory_eviction_and_release_allows_replacement() {
        let store = InputStore::start(record(true).bytes(), None, DiskBudget::new(0, 0)).unwrap();
        store.insert([1; 32], record(true));
        let lease = store.get_blocking([1; 32], true).unwrap();
        store.insert([2; 32], record(true));
        assert!(store.get_blocking([2; 32], true).is_none());
        assert_eq!(&*lease.metadata, b"geometry");
        drop(lease);
        store.insert([2; 32], record(true));
        assert!(store.get_blocking([2; 32], true).is_some());
        assert!(store.get_blocking([1; 32], true).is_none());
    }
    #[test]
    fn shared_budget_reclaims_inputs_and_checkpoint_pressure_allows_pending_writes() {
        let dir = Directory::new();
        let size = HEADER as u64
            + record(true).metadata.len() as u64
            + record(true).payload.as_ref().unwrap().len() as u64;
        let budget = DiskBudget::new(size, 0);
        let store = InputStore::start(0, Some(dir.0.clone()), budget.clone()).unwrap();
        store.insert([1; 32], record(true));
        wait(&store, |s| s.stored == 1);
        assert!(!budget.reserve_checkpoint(size));
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while !budget.reserve_checkpoint(size) {
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(5));
        }
        store.insert([2; 32], record(true));
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while budget.checkpoint_pressure() == 0 {
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        budget.set_checkpoint(0);
        wait(&store, |s| s.stored == 2);
        assert!(store.get_blocking([2; 32], true).is_some());
        assert!(store.stats().disk_bytes <= size);
    }
    #[test]
    fn canceled_lookup_does_not_prevent_other_waiters() {
        let store = InputStore::start(4096, None, DiskBudget::new(0, 0)).unwrap();
        store.insert([1; 32], record(true));
        let canceled = store.lookup([1; 32], true);
        let second = store.lookup([1; 32], true).unwrap();
        drop(canceled);
        assert!(second.receiver.recv().unwrap().is_some());
    }
    #[test]
    fn memory_and_disk_read_through_after_memory_eviction() {
        let dir = Directory::new();
        let store = InputStore::start(
            record(true).bytes(),
            Some(dir.0.clone()),
            DiskBudget::new(4096, 0),
        )
        .unwrap();
        store.insert([1; 32], record(true));
        wait(&store, |s| s.stored == 1);
        store.insert([2; 32], record(true));
        wait(&store, |s| s.stored == 2);
        let first = store.get_blocking([1; 32], true).unwrap();
        assert_eq!(&*first.metadata, b"geometry");
        assert_eq!(store.stats().disk_hits, 1);
        assert!(store.stats().memory_bytes <= record(true).bytes());
    }

    #[test]
    fn disk_limit_evicts_records_and_skips_oversized_writes() {
        let dir = Directory::new();
        let bytes = HEADER as u64
            + record(true).metadata.len() as u64
            + record(true).payload.as_ref().unwrap().len() as u64;
        let store = InputStore::start(0, Some(dir.0.clone()), DiskBudget::new(bytes, 0)).unwrap();
        store.insert([1; 32], record(true));
        wait(&store, |s| s.stored == 1);
        store.insert([2; 32], record(true));
        wait(&store, |s| s.stored == 2);
        assert!(store.get_blocking([1; 32], true).is_none());
        assert!(store.get_blocking([2; 32], true).is_some());
        store.insert(
            [3; 32],
            Arc::new(PreparedInputRecord {
                metadata: Arc::from(&b"geometry"[..]),
                payload: Some(Arc::new(vec![7; 4096])),
            }),
        );
        assert!(store.get_blocking([3; 32], true).is_none());
        assert!(store.get_blocking([2; 32], true).is_some());
        assert_eq!(store.stats().disk_records, 1);
    }

    #[test]
    fn disk_read_leases_and_write_queue_share_the_staging_limit() {
        let dir = Directory::new();
        let capacity = record(true).bytes() + HEADER as u64 + record(true).metadata.len() as u64;
        let store =
            InputStore::start_bounded(0, Some(dir.0.clone()), DiskBudget::new(4096, 0), capacity)
                .unwrap();
        store.insert([1; 32], record(true));
        wait(&store, |s| s.stored == 1);
        store.insert([2; 32], record(true));
        wait(&store, |s| s.stored == 2);
        let lease = store.get_blocking([1; 32], true).unwrap();
        assert!(store.get_blocking([2; 32], true).is_none());
        store.insert([3; 32], record(true));
        assert!(store.stats().skipped > 0);
        assert!(store.stats().staging_bytes <= capacity);
        drop(lease);
        assert!(store.get_blocking([2; 32], true).is_some());
        assert_eq!(store.stats().memory_bytes, 0);
    }

    #[test]
    fn restart_bounds_the_disk_index_and_preserves_unrelated_pending_files() {
        let dir = Directory::new();
        let empty = PreparedInputRecord {
            metadata: Arc::from([]),
            payload: None,
        };
        for index in 0..=MAX_DISK_RECORDS {
            let mut key = [0; 32];
            key[..8].copy_from_slice(&(index as u64).to_le_bytes());
            fs::write(dir.0.join(file_name(&key)), header(key, &empty)).unwrap();
        }
        let unrelated = dir.0.join("user.pending");
        fs::write(&unrelated, b"preserve").unwrap();
        let temporary = dir.0.join(format!("{}.pending", file_name(&[255; 32])));
        fs::write(&temporary, b"interrupted").unwrap();
        let store =
            InputStore::start_bounded(0, Some(dir.0.clone()), DiskBudget::new(1 << 30, 0), 4096)
                .unwrap();
        let _ = store.get_blocking([255; 32], false);
        assert_eq!(store.stats().disk_records, MAX_DISK_RECORDS);
        assert_eq!(store.stats().index_bytes, INDEX_HEADROOM_BYTES);
        assert!(unrelated.exists());
        assert!(!temporary.exists());
    }

    #[test]
    fn semantic_invalidation_replaces_records_without_damaging_live_leases() {
        let dir = Directory::new();
        let store = InputStore::start(4096, Some(dir.0.clone()), DiskBudget::new(4096, 0)).unwrap();
        store.insert([1; 32], record(true));
        wait(&store, |s| s.stored == 1);
        let lease = store.get_blocking([1; 32], true).unwrap();
        store.invalidate([1; 32]);
        store.insert(
            [1; 32],
            Arc::new(PreparedInputRecord {
                metadata: Arc::from(&b"corrected"[..]),
                payload: Some(Arc::new(b"correct tensor".to_vec())),
            }),
        );
        let repaired = store.get_blocking([1; 32], true).unwrap();
        assert_eq!(&*repaired.metadata, b"corrected");
        assert_eq!(&*lease.metadata, b"geometry");
        wait(&store, |s| s.stored == 2);
        drop(store);
        let reopened = InputStore::start(0, Some(dir.0.clone()), DiskBudget::new(4096, 0)).unwrap();
        assert_eq!(
            &*reopened.get_blocking([1; 32], true).unwrap().metadata,
            b"corrected"
        );
    }

    #[test]
    fn invalidation_cancels_pressured_writes_before_replacement() {
        let dir = Directory::new();
        let budget = DiskBudget::new(4096, 4096);
        let store = InputStore::start(0, Some(dir.0.clone()), budget.clone()).unwrap();
        store.insert([1; 32], record(true));
        wait(&store, |s| s.pending_writes == 1);
        store.invalidate([1; 32]);
        store.insert(
            [1; 32],
            Arc::new(PreparedInputRecord {
                metadata: Arc::from(&b"corrected"[..]),
                payload: Some(Arc::new(b"valid".to_vec())),
            }),
        );
        let _ = store.get_blocking([255; 32], false);
        budget.set_checkpoint(0);
        wait(&store, |s| s.stored == 1 && s.queued == 0);
        assert_eq!(
            &*store.get_blocking([1; 32], true).unwrap().metadata,
            b"corrected"
        );
    }

    #[test]
    fn corrupted_disk_metadata_is_counted_and_can_be_recomputed() {
        let dir = Directory::new();
        let key = [1; 32];
        let store = InputStore::start(0, Some(dir.0.clone()), DiskBudget::new(4096, 0)).unwrap();
        store.insert(key, record(false));
        wait(&store, |s| s.stored == 1);
        let path = dir.0.join(file_name(&key));
        let mut bytes = fs::read(&path).unwrap();
        bytes[48] ^= 1;
        fs::write(&path, bytes).unwrap();
        assert!(store.get_blocking(key, false).is_none());
        assert_eq!(store.stats().failures, 1);
        assert!(!path.exists());
        store.insert(key, record(false));
        wait(&store, |s| s.stored == 2);
        assert!(store.get_blocking(key, false).is_some());
    }

    #[test]
    fn serialized_storage_is_reserved_before_running_the_encoder() {
        let store = InputStore::start_bounded(4096, None, DiskBudget::new(0, 0), 512).unwrap();
        let called = std::cell::Cell::new(false);
        assert!(
            !store
                .insert_with([1; 32], 4096, || {
                    called.set(true);
                    Ok((*record(true)).clone())
                })
                .unwrap()
        );
        assert!(!called.get());
        assert!(
            store
                .insert_with([1; 32], 32, || {
                    called.set(true);
                    Ok((*record(true)).clone())
                })
                .unwrap()
        );
        assert!(called.get());
        assert!(store.get_blocking([1; 32], true).is_some());
    }

    #[test]
    fn startup_rejects_a_directory_it_cannot_scan() {
        let dir = Directory::new();
        let file = dir.0.join("file");
        fs::write(&file, b"not a directory").unwrap();
        for path in [file, dir.0.join("missing")] {
            let error = InputStore::start(0, Some(path), DiskBudget::new(4096, 0))
                .err()
                .unwrap()
                .to_string();
            assert!(error.contains("scan prepared-input directory"), "{error}");
        }
    }

    #[test]
    fn startup_removes_malformed_headers_before_accepting_replacement_records() {
        let dir = Directory::new();
        let key = [1; 32];
        let path = dir.0.join(file_name(&key));
        fs::write(&path, b"truncated header").unwrap();
        let store = InputStore::start(0, Some(dir.0.clone()), DiskBudget::new(4096, 0)).unwrap();
        assert!(!path.exists());
        store.insert(key, record(true));
        wait(&store, |stats| stats.stored == 1);
        assert!(store.get_blocking(key, true).is_some());
    }

    #[cfg(unix)]
    struct ModeGuard {
        path: PathBuf,
        original: fs::Permissions,
    }
    #[cfg(unix)]
    impl ModeGuard {
        fn set(path: &Path, mode: u32) -> Self {
            use std::os::unix::fs::PermissionsExt;
            let original = fs::metadata(path).unwrap().permissions();
            fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
            Self {
                path: path.to_owned(),
                original,
            }
        }
    }
    #[cfg(unix)]
    impl Drop for ModeGuard {
        fn drop(&mut self) {
            fs::set_permissions(&self.path, self.original.clone()).unwrap();
        }
    }
    #[cfg(unix)]
    fn modes_restrict_user() -> bool {
        // SAFETY: geteuid has no preconditions.
        if unsafe { libc::geteuid() } == 0 {
            eprintln!("skipping: file modes do not restrict the superuser");
            false
        } else {
            true
        }
    }

    #[test]
    #[cfg(unix)]
    fn startup_preserves_unreadable_records_and_rejects_failed_cleanup() {
        if !modes_restrict_user() {
            return;
        }
        let dir = Directory::new();
        let key = [1; 32];
        let path = dir.0.join(file_name(&key));
        write(&path, key, &record(true)).unwrap();
        {
            let _mode = ModeGuard::set(&dir.0, 0o000);
            let error = InputStore::start(0, Some(dir.0.clone()), DiskBudget::new(4096, 0))
                .err()
                .unwrap()
                .to_string();
            assert!(error.contains("scan prepared-input directory"), "{error}");
        }
        {
            let _mode = ModeGuard::set(&path, 0o000);
            let error = InputStore::start(0, Some(dir.0.clone()), DiskBudget::new(4096, 0))
                .err()
                .unwrap()
                .to_string();
            assert!(error.contains("read prepared-input record"), "{error}");
            assert!(path.exists());
        }
        for corrupt in [false, true] {
            if corrupt {
                fs::write(&path, b"invalid").unwrap();
            }
            let _mode = ModeGuard::set(&dir.0, 0o555);
            let budget = DiskBudget::new(0, 0);
            let error = InputStore::start(0, Some(dir.0.clone()), budget)
                .err()
                .unwrap()
                .to_string();
            assert!(error.contains("remove prepared-input record"), "{error}");
            assert!(path.exists());
        }
        fs::remove_file(&path).unwrap();
        let temporary = path.with_extension("input.pending");
        fs::write(&temporary, b"partial").unwrap();
        let _mode = ModeGuard::set(&dir.0, 0o555);
        let error = InputStore::start(0, Some(dir.0.clone()), DiskBudget::new(4096, 0))
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("remove incomplete prepared-input record"),
            "{error}"
        );
        assert!(temporary.exists());
    }

    #[test]
    #[cfg(unix)]
    fn failed_write_cleanup_keeps_physical_bytes_charged_until_restart() {
        if !modes_restrict_user() {
            return;
        }
        let dir = Directory::new();
        let key = [1; 32];
        let bytes = HEADER as u64
            + record(true).metadata.len() as u64
            + record(true).payload.as_ref().unwrap().len() as u64;
        let budget = DiskBudget::new(2 * bytes, 0);
        let store = InputStore::start(0, Some(dir.0.clone()), budget.clone()).unwrap();
        let temporary = dir.0.join(file_name(&key)).with_extension("input.pending");
        fs::write(&temporary, []).unwrap();
        {
            let _mode = ModeGuard::set(&dir.0, 0o555);
            store.insert(key, record(true));
            wait(&store, |stats| {
                stats.failures == 1 && stats.queued == 0 && stats.disk_bytes == bytes
            });
            assert_eq!(fs::metadata(&temporary).unwrap().len(), bytes);
            assert!(!budget.reserve_checkpoint(bytes + 1));
            store.insert(key, record(true));
            let _ = store.get_blocking([255; 32], false);
            assert_eq!(store.stats().disk_bytes, bytes);
            assert!(store.stats().skipped > 0);
            assert!(!budget.reserve_checkpoint(bytes + 1));
        }
        drop(store);
        let reopened =
            InputStore::start(0, Some(dir.0.clone()), DiskBudget::new(2 * bytes, 0)).unwrap();
        assert!(!temporary.exists());
        assert_eq!(reopened.stats().disk_bytes, 0);
        reopened.insert(key, record(true));
        wait(&reopened, |stats| stats.stored == 1);
    }

    #[test]
    fn directory_lock_lives_through_last_input_handle() {
        let dir = Directory::new();
        let guard = crate::testing::directory_lock(&dir.0).unwrap();
        let store = InputStore::start(0, Some(dir.0.clone()), DiskBudget::new(4096, 0)).unwrap();
        store.retain_directory(guard.clone());
        drop(guard);
        assert!(crate::testing::directory_lock(&dir.0).is_err());
        drop(store);
        assert!(crate::testing::directory_lock(&dir.0).is_ok());
    }

    #[test]
    fn invalidate_succeeds_even_when_job_queue_is_saturated() {
        let dir = Directory::new();
        let store =
            InputStore::start(1 << 20, Some(dir.0.clone()), DiskBudget::new(1 << 20, 0)).unwrap();
        let key = [7u8; 32];
        store.insert(key, record(true));
        wait(&store, |s| s.stored == 1);
        for i in 1..=32u8 {
            store.insert([i + 10; 32], record(true));
        }
        store.invalidate(key);
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while store.get_blocking(key, true).is_some() {
            assert!(
                std::time::Instant::now() < deadline,
                "invalidated record remained visible"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn indexed_key(fill: u8, index: u64) -> [u8; 32] {
        let mut key = [fill; 32];
        key[..8].copy_from_slice(&index.to_be_bytes());
        key
    }

    fn seed_valid_inputs(
        dir: &Path,
        indices: impl IntoIterator<Item = u64>,
        sample: &PreparedInputRecord,
    ) -> Vec<[u8; 32]> {
        indices
            .into_iter()
            .map(|index| {
                let key = indexed_key(0, index);
                write(&dir.join(file_name(&key)), key, sample).unwrap();
                key
            })
            .collect()
    }

    #[test]
    fn parallel_scan_recovers_large_directory_deterministically_under_tight_budget() {
        let dir = Directory::new();
        let sample = record(true);
        let record_bytes = HEADER as u64
            + sample.metadata.len() as u64
            + sample.payload.as_ref().unwrap().len() as u64;
        // Seed in non-monotonic (odd-then-even) order so admission fails without sorting on FIFO, LIFO (tmpfs), and hash-indexed (ext4) filesystems.
        let mut keys = seed_valid_inputs(&dir.0, (1u64..140).step_by(2).chain((0u64..140).step_by(2)), &sample);
        keys.sort_unstable();
        let mut deleted = Vec::new();
        for index in 0u64..10 {
            let pending = dir.0.join(format!("{}.pending", file_name(&indexed_key(0xee, index))));
            fs::write(&pending, b"partial").unwrap();
            deleted.push(pending);
            let corrupt = dir.0.join(file_name(&indexed_key(0xdd, index)));
            fs::write(&corrupt, b"corrupt").unwrap();
            deleted.push(corrupt);
        }
        let unrelated = dir.0.join("notes.txt");
        fs::write(&unrelated, b"keep").unwrap();

        let keep_count = 80usize;
        let budget = DiskBudget::new(record_bytes * keep_count as u64, 0);
        let store = InputStore::start(0, Some(dir.0.clone()), budget).unwrap();
        assert_eq!(store.stats().disk_records, keep_count);
        for key in &keys[..keep_count] {
            assert!(store.get_blocking(*key, true).is_some());
        }
        for key in &keys[keep_count..] {
            assert!(!dir.0.join(file_name(key)).exists());
            assert!(store.get_blocking(*key, true).is_none());
        }
        for path in &deleted {
            assert!(!path.exists(), "{} survived parallel input scan", path.display());
        }
        assert!(unrelated.exists());
    }

    #[test]
    #[cfg(unix)]
    fn parallel_scan_preserves_directory_and_budget_on_unreadable_entry() {
        if !modes_restrict_user() {
            return;
        }
        let dir = Directory::new();
        let sample = record(true);
        let record_bytes = HEADER as u64
            + sample.metadata.len() as u64
            + sample.payload.as_ref().unwrap().len() as u64;
        let mut preserved = Vec::new();
        let seed_invalid_siblings = |range: std::ops::Range<u64>, out: &mut Vec<PathBuf>| {
            for index in range {
                let corrupt = dir.0.join(file_name(&indexed_key(0xdd, index)));
                fs::write(&corrupt, b"corrupt").unwrap();
                out.push(corrupt);
                let pending =
                    dir.0.join(format!("{}.pending", file_name(&indexed_key(0xee, index))));
                fs::write(&pending, b"partial").unwrap();
                out.push(pending);
            }
        };
        for key in seed_valid_inputs(&dir.0, (1u64..80).step_by(2), &sample) {
            preserved.push(dir.0.join(file_name(&key)));
        }
        seed_invalid_siblings(0..8, &mut preserved);
        let blocked_key = [0xff; 32];
        let blocked = dir.0.join(file_name(&blocked_key));
        write(&blocked, blocked_key, &sample).unwrap();
        let _mode = ModeGuard::set(&blocked, 0o000);
        preserved.push(blocked.clone());
        seed_invalid_siblings(8..16, &mut preserved);
        for key in seed_valid_inputs(&dir.0, (0u64..80).step_by(2), &sample) {
            preserved.push(dir.0.join(file_name(&key)));
        }

        let limit = record_bytes * 40;
        let budget = DiskBudget::new(limit, 0);
        let error = InputStore::start(0, Some(dir.0.clone()), budget.clone())
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("read prepared-input record"), "{error}");
        assert!(error.contains(&file_name(&blocked_key)), "{error}");
        for path in &preserved {
            assert!(
                path.exists(),
                "{} must not be deleted on unreadable scan failure",
                path.display()
            );
        }
        assert_eq!(budget.checkpoint_limit(), limit);
        assert_eq!(budget.checkpoint_pressure(), 0);
        assert!(budget.reserve_input(limit));
    }

    /// Verbatim pre-change memory-cache retention/eviction oracle for parity testing and A/B benchmarks.
    struct ReferenceMemoryCache {
        limit: u64,
        memory: HashMap<InputKey, (Arc<PreparedInputRecord>, u64)>,
        leased: Vec<(Weak<PreparedInputRecord>, u64)>,
        clock: u64,
    }
    impl ReferenceMemoryCache {
        fn new(limit: u64) -> Self {
            Self {
                limit,
                memory: HashMap::new(),
                leased: Vec::new(),
                clock: 0,
            }
        }
        fn memory_bytes(&mut self) -> u64 {
            self.leased.retain(|(weak, _)| weak.strong_count() != 0);
            self.memory.values().map(|(r, _)| r.bytes()).sum::<u64>()
                + self.leased.iter().map(|(_, bytes)| *bytes).sum::<u64>()
        }
        fn get(&mut self, key: InputKey, payload: bool) -> Option<Arc<PreparedInputRecord>> {
            let entry = self.memory.get_mut(&key)?;
            if payload && entry.0.payload.is_none() {
                return None;
            }
            self.clock += 1;
            entry.1 = self.clock;
            Some(entry.0.clone())
        }
        fn invalidate(&mut self, key: &InputKey) {
            if let Some((record, _)) = self.memory.remove(key) {
                self.leased.push((Arc::downgrade(&record), record.bytes()));
            }
        }
        fn retain(&mut self, key: InputKey, record: Arc<PreparedInputRecord>) -> bool {
            if self.limit == 0 || record.bytes() > self.limit {
                return false;
            }
            if let Some((existing, _)) = self.memory.get(&key) {
                if existing.payload.is_some() || record.payload.is_none() {
                    return false;
                }
            }
            self.leased.retain(|(weak, _)| weak.strong_count() != 0);
            let pinned_bytes = self.leased.iter().map(|(_, bytes)| *bytes).sum::<u64>()
                + self
                    .memory
                    .iter()
                    .filter(|(k, (r, _))| **k != key && Arc::strong_count(r) > 1)
                    .map(|(_, (r, _))| r.bytes())
                    .sum::<u64>()
                + self
                    .memory
                    .get(&key)
                    .filter(|(r, _)| Arc::strong_count(r) > 1)
                    .map_or(0, |(r, _)| r.bytes());
            if pinned_bytes.saturating_add(record.bytes()) > self.limit {
                return false;
            }
            if let Some((existing, _)) = self.memory.remove(&key) {
                self.leased
                    .push((Arc::downgrade(&existing), existing.bytes()));
            }
            while self.memory_bytes().saturating_add(record.bytes()) > self.limit {
                let Some(evict_key) = self
                    .memory
                    .iter()
                    .filter(|(_, (r, _))| Arc::strong_count(r) == 1)
                    .min_by_key(|(_, (_, touched))| *touched)
                    .map(|(k, _)| *k)
                else {
                    return false;
                };
                self.memory.remove(&evict_key);
            }
            self.clock += 1;
            self.memory.insert(key, (record, self.clock));
            true
        }
    }

    fn sized_record(meta_len: usize, payload_len: Option<usize>, tag: u8) -> Arc<PreparedInputRecord> {
        Arc::new(PreparedInputRecord {
            metadata: Arc::from(vec![tag; meta_len]),
            payload: payload_len.map(|len| Arc::new(vec![tag.wrapping_add(1); len])),
        })
    }

    #[test]
    fn file_name_matches_legacy_hex_format() {
        fn legacy_file_name(key: &InputKey) -> String {
            let mut name = String::with_capacity(70);
            for byte in key {
                use std::fmt::Write;
                write!(name, "{byte:02x}").unwrap();
            }
            name.push_str(".input");
            name
        }
        let samples: [InputKey; 4] = [
            [0x00; 32],
            [0xff; 32],
            std::array::from_fn(|i| i as u8),
            std::array::from_fn(|i| (0xe0 + i) as u8),
        ];
        for key in samples {
            let expected = legacy_file_name(&key);
            assert_eq!(file_name(&key), expected);
            assert_eq!(file_name_bytes(&key).as_slice(), expected.as_bytes());
        }
    }

    #[test]
    fn memory_fast_path_serves_concurrent_bursts_above_queue_without_misses() {
        let store = InputStore::start(1 << 20, None, DiskBudget::new(0, 0)).unwrap();
        let keys: Vec<InputKey> = (0u64..16).map(|i| indexed_key(0x22, i)).collect();
        for (idx, &key) in keys.iter().enumerate() {
            let tag = idx as u8;
            store.insert(key, sized_record(32, Some(128), tag));
            if (idx + 1) % 4 == 0 {
                wait(&store, |s| s.queued == 0);
            }
        }
        // Also seed a metadata-only key to confirm payload=true does not hit it on the fast path.
        let meta_only_key = indexed_key(0x33, 0);
        store.insert(meta_only_key, sized_record(32, None, 0xaa));
        wait(&store, |s| s.queued == 0 && s.memory_records == 17);

        let threads = 32usize;
        let lookups_per_thread = 500usize;
        let barrier = Arc::new(std::sync::Barrier::new(threads));
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            for tid in 0..threads {
                let store = store.clone();
                let keys = &keys;
                let barrier = barrier.clone();
                handles.push(scope.spawn(move || {
                    barrier.wait();
                    for iter in 0..lookups_per_thread {
                        let idx = (tid * 7 + iter) % keys.len();
                        let tag = idx as u8;
                        let rec = store
                            .get_blocking(keys[idx], true)
                            .expect("hot RAM burst must never miss or saturate");
                        assert_eq!(rec.metadata[0], tag);
                        assert_eq!(rec.payload.as_ref().unwrap()[0], tag.wrapping_add(1));
                    }
                }));
            }
            for handle in handles {
                handle.join().unwrap();
            }
        });

        let expected = (threads * lookups_per_thread) as u64;
        let stats = store.stats();
        assert_eq!(stats.hits, expected);
        assert_eq!(stats.memory_hits, expected);
        assert_eq!(stats.payload_hits, expected);
        assert_eq!(stats.metadata_hits, 0);
        assert_eq!(stats.disk_hits, 0);
        assert_eq!(stats.misses, 0);
        assert_eq!(stats.skipped, 0);

        let meta = store.get_blocking(meta_only_key, false).unwrap();
        assert_eq!(meta.metadata[0], 0xaa);
        assert!(store.get_blocking(meta_only_key, true).is_none());
        let after = store.stats();
        assert_eq!(after.metadata_hits, 1);
        assert_eq!(after.payload_misses, 1);
    }

    #[test]
    fn memory_fast_path_respects_insert_invalidate_replace_linearizability() {
        let one_record = sized_record(32, Some(64), 0).bytes();
        let store = InputStore::start(one_record, None, DiskBudget::new(0, 0)).unwrap();
        let k1 = indexed_key(0x41, 1);
        let k2 = indexed_key(0x41, 2);

        for round in 0..50u8 {
            let v1 = round.wrapping_mul(3);
            let v2 = v1.wrapping_add(1);
            let v3 = v1.wrapping_add(2);

            store.insert(k1, sized_record(32, Some(64), v1));
            let got1 = store.get_blocking(k1, true).unwrap();
            assert_eq!(got1.metadata[0], v1);
            drop(got1);

            store.invalidate(k1);
            assert!(
                store.get_blocking(k1, true).is_none(),
                "invalidate must never be bypassed by stale memory fast path (round {round})"
            );

            assert!(
                store
                    .insert_with(k1, 96, || {
                        Ok(PreparedInputRecord {
                            metadata: Arc::from(vec![v2; 32]),
                            payload: Some(Arc::new(vec![v2.wrapping_add(1); 64])),
                        })
                    })
                    .unwrap()
            );
            let got2 = store.get_blocking(k1, true).unwrap();
            assert_eq!(got2.metadata[0], v2);
            drop(got2);

            // Inserting k2 must evict k1 from the 1-record memory cache; immediately querying k1
            // must observe the eviction instead of reading pre-eviction memory.
            store.insert(k2, sized_record(32, Some(64), v3));
            assert!(
                store.get_blocking(k1, true).is_none(),
                "evicted key must not remain visible after sequential insert (round {round})"
            );
            let got3 = store.get_blocking(k2, true).unwrap();
            assert_eq!(got3.metadata[0], v3);
            drop(got3);
        }
    }

    #[test]
    fn memory_cache_lru_and_pinned_eviction_match_reference_oracle() {
        let limit = 4096u64;
        let mut fast = MemoryCache::new(limit);
        let mut oracle = ReferenceMemoryCache::new(limit);
        let mut fast_leases: Vec<Arc<PreparedInputRecord>> = Vec::new();
        let mut oracle_leases: Vec<Arc<PreparedInputRecord>> = Vec::new();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..1000usize {
            let op = next_u64() % 10;
            let key = indexed_key(0x55, next_u64() % 24);
            match op {
                0..=4 => {
                    let meta_len = (next_u64() % 256) as usize;
                    let payload_len = match next_u64() % 4 {
                        0 => None,
                        1 => Some((next_u64() % 512) as usize),
                        2 => Some((next_u64() % 1800) as usize),
                        _ => Some(5000), // oversized > limit
                    };
                    let tag = (step & 0xff) as u8;
                    let rec_fast = sized_record(meta_len, payload_len, tag);
                    let rec_oracle = sized_record(meta_len, payload_len, tag);
                    assert_eq!(
                        fast.retain(key, rec_fast),
                        oracle.retain(key, rec_oracle),
                        "retain mismatch at step {step}"
                    );
                }
                5..=7 => {
                    let want_payload = (next_u64() & 1) == 1;
                    let f = fast.get(key, want_payload);
                    let o = oracle.get(key, want_payload);
                    assert_eq!(f.is_some(), o.is_some(), "get mismatch at step {step}");
                    if let (Some(fr), Some(or)) = (f, o) {
                        assert_eq!(fr.metadata, or.metadata);
                        assert_eq!(fr.payload, or.payload);
                        if (next_u64() % 3) == 0 && fast_leases.len() < 4 {
                            fast_leases.push(fr);
                            oracle_leases.push(or);
                        }
                    }
                }
                8 => {
                    fast.invalidate_key(&key);
                    oracle.invalidate(&key);
                }
                _ => {
                    if !fast_leases.is_empty() {
                        let idx = (next_u64() as usize) % fast_leases.len();
                        fast_leases.swap_remove(idx);
                        oracle_leases.swap_remove(idx);
                    }
                }
            }

            let fast_keys: BTreeSet<InputKey> = fast.index.keys().copied().collect();
            let oracle_keys: BTreeSet<InputKey> = oracle.memory.keys().copied().collect();
            assert_eq!(fast_keys, oracle_keys, "resident key set diverged at step {step}");
            let sum_bytes = fast.assert_lru_invariants();
            assert_eq!(fast.resident_bytes, sum_bytes);
            assert_eq!(
                fast.total_bytes(),
                oracle.memory_bytes(),
                "total bytes diverged at step {step}"
            );
        }
    }

    #[test]
    fn disk_lru_promotes_scanned_entries_and_single_open_enforces_all_checks() {
        let dir = Directory::new();
        let sample = record(true);
        let record_bytes = HEADER as u64
            + sample.metadata.len() as u64
            + sample.payload.as_ref().unwrap().len() as u64;
        let k0 = indexed_key(0x61, 0);
        let k1 = indexed_key(0x61, 1);
        let k2 = indexed_key(0x61, 2);
        write(&dir.0.join(file_name(&k0)), k0, &sample).unwrap();
        write(&dir.0.join(file_name(&k1)), k1, &sample).unwrap();

        // Reopen with budget for exactly 2 disk records. Both k0 and k1 start with touched=0.
        let store = InputStore::start(
            0,
            Some(dir.0.clone()),
            DiskBudget::new(record_bytes * 2, 0),
        )
        .unwrap();
        // Touch k0 so it moves ahead of untouched k1 (touched 0 -> 1); touching k0 a second
        // time exercises the already-newest disk_clock fast path.
        assert!(store.get_blocking(k0, true).is_some());
        assert!(store.get_blocking(k0, true).is_some());
        // Inserting k2 must evict untouched k1, NOT k0.
        store.insert(k2, sample.clone());
        wait(&store, |s| s.stored == 1);
        assert!(store.get_blocking(k0, true).is_some());
        assert!(store.get_blocking(k1, true).is_none());
        assert!(store.get_blocking(k2, true).is_some());
        assert_eq!(store.stats().disk_bytes, record_bytes * 2);

        // Single-open codec error cases.
        let meta_only_key = indexed_key(0x62, 0);
        let meta_path = dir.0.join(file_name(&meta_only_key));
        write(&meta_path, meta_only_key, &record(false)).unwrap();
        assert!(read(&meta_path, meta_only_key, false).is_ok());
        assert!(read(&meta_path, meta_only_key, true).is_err());
        assert!(read(&meta_path, indexed_key(0x62, 1), false).is_err());
        let opened = open_and_parse(&meta_path).unwrap();
        assert!(read_opened_body(opened, meta_only_key, false, 1).is_err());
    }

    #[test]
    #[ignore = "manual release A/B microbenchmark"]
    fn bench_input_store_hot_paths_ab() {
        use std::hint::black_box;

        fn legacy_inspect_metadata_bytes(path: &Path) -> std::io::Result<u64> {
            let mut f = fs::File::open(path)?;
            let length = f.metadata()?.len();
            let mut h = [0; HEADER];
            f.read_exact(&mut h)?;
            let (_, metadata, _, _) = parse(&h, length)?;
            Ok(metadata as u64)
        }
        fn legacy_read_limited(
            path: &Path,
            expected: InputKey,
            payload: bool,
            limit: u64,
        ) -> std::io::Result<PreparedInputRecord> {
            let mut f = fs::File::open(path)?;
            let length = f.metadata()?.len();
            let mut h = [0; HEADER];
            f.read_exact(&mut h)?;
            let (key, m, p, present) = parse(&h, length)?;
            if key != expected {
                return Err(std::io::Error::other("prepared-input identity mismatch"));
            }
            let bytes =
                HEADER as u64 + 2 * m as u64 + if payload { p as u64 } else { 0 } + ENTRY_BYTES;
            if bytes > limit {
                return Err(std::io::Error::other(
                    "prepared input exceeds reserved read window",
                ));
            }
            let mut metadata = vec![0; m];
            f.read_exact(&mut metadata)?;
            if checksum(&metadata) != u64::from_le_bytes(h[64..72].try_into().unwrap()) {
                return Err(std::io::Error::other(
                    "prepared-input metadata checksum mismatch",
                ));
            }
            let data = if payload && present {
                let mut data = vec![0; p];
                f.read_exact(&mut data)?;
                if checksum(&data) != u64::from_le_bytes(h[72..80].try_into().unwrap()) {
                    return Err(std::io::Error::other(
                        "prepared-input payload checksum mismatch",
                    ));
                }
                Some(Arc::new(data))
            } else {
                None
            };
            if payload && !present {
                return Err(std::io::Error::other("prepared-input payload absent"));
            }
            Ok(PreparedInputRecord {
                metadata: metadata.into(),
                payload: data,
            })
        }
        fn legacy_file_name(key: &InputKey) -> String {
            let mut name = String::with_capacity(70);
            for byte in key {
                use std::fmt::Write;
                write!(name, "{byte:02x}").unwrap();
            }
            name.push_str(".input");
            name
        }

        // 1. Single-thread hot RAM hit: direct memory fast path vs legacy worker round-trip (`lookup`).
        let store = InputStore::start(64 << 20, None, DiskBudget::new(0, 0)).unwrap();
        let hot_keys: Vec<InputKey> = (0u64..16).map(|i| indexed_key(0x70, i)).collect();
        for (i, &k) in hot_keys.iter().enumerate() {
            store.insert(k, sized_record(256, Some(4096), i as u8));
            if (i + 1) % 4 == 0 {
                wait(&store, |s| s.queued == 0);
            }
        }
        wait(&store, |s| s.queued == 0 && s.memory_records == 16);

        let st_iters = 20_000usize;
        let t0 = Instant::now();
        let mut legacy_hits = 0usize;
        for i in 0..st_iters {
            let k = hot_keys[i & 15];
            if let Some(rec) = store.lookup(k, true).and_then(|l| l.receiver.recv().ok().flatten())
            {
                legacy_hits += rec.metadata.len();
            }
        }
        let legacy_st = t0.elapsed();
        black_box(legacy_hits);

        let t0 = Instant::now();
        let mut fast_hits = 0usize;
        for i in 0..st_iters {
            let k = hot_keys[i & 15];
            if let Some(rec) = store.get_blocking(k, true) {
                fast_hits += rec.metadata.len();
            }
        }
        let fast_st = t0.elapsed();
        assert_eq!(fast_hits, legacy_hits);
        println!(
            "ram_hit_1t ({st_iters} ops): legacy={:.2} ms ({:.0} ns/op) fast={:.2} ms ({:.0} ns/op) speedup={:.2}x",
            legacy_st.as_secs_f64() * 1e3,
            legacy_st.as_nanos() as f64 / st_iters as f64,
            fast_st.as_secs_f64() * 1e3,
            fast_st.as_nanos() as f64 / st_iters as f64,
            legacy_st.as_secs_f64() / fast_st.as_secs_f64(),
        );

        // 2. 16-thread concurrent hot RAM burst (16 > QUEUE=8).
        let threads = 16usize;
        let per_thread = 2_000usize;
        let run_burst = |use_fast: bool| -> (Duration, usize) {
            let barrier = Arc::new(std::sync::Barrier::new(threads));
            let t0 = Instant::now();
            let hits: usize = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(threads);
                for tid in 0..threads {
                    let store = store.clone();
                    let hot_keys = &hot_keys;
                    let barrier = barrier.clone();
                    handles.push(scope.spawn(move || {
                        barrier.wait();
                        let mut ok = 0usize;
                        for iter in 0..per_thread {
                            let k = hot_keys[(tid + iter) & 15];
                            let rec = if use_fast {
                                store.get_blocking(k, true)
                            } else {
                                store
                                    .lookup(k, true)
                                    .and_then(|l| l.receiver.recv().ok().flatten())
                            };
                            if rec.is_some() {
                                ok += 1;
                            }
                        }
                        ok
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).sum()
            });
            (t0.elapsed(), hits)
        };
        let (legacy_mt, legacy_mt_hits) = run_burst(false);
        let (fast_mt, fast_mt_hits) = run_burst(true);
        let total_mt = threads * per_thread;
        assert_eq!(fast_mt_hits, total_mt);
        println!(
            "ram_hit_16t ({total_mt} ops): legacy={:.2} ms (hits={legacy_mt_hits}/{total_mt}) fast={:.2} ms (hits={fast_mt_hits}/{total_mt}) speedup={:.2}x",
            legacy_mt.as_secs_f64() * 1e3,
            fast_mt.as_secs_f64() * 1e3,
            legacy_mt.as_secs_f64() / fast_mt.as_secs_f64(),
        );

        // 3. Memory LRU churn at 2,048 resident entries + 1,024 evictions + 1 bulk eviction (512 small -> 1 large),
        //    with distinct Arcs per key (matching production PreparedInputRecord ownership) and 16 pinned oldest leases.
        let sample_small = sized_record(256, Some(512), 1);
        let small_bytes = sample_small.bytes();
        let mem_limit = small_bytes * 2048;
        let churn_keys: Vec<InputKey> = (0u64..3073).map(|i| indexed_key(0x71, i)).collect();
        let leg_records: Vec<Arc<PreparedInputRecord>> = (0..3072)
            .map(|i| sized_record(256, Some(512), (i & 0xff) as u8))
            .collect();
        let fast_records: Vec<Arc<PreparedInputRecord>> = (0..3072)
            .map(|i| sized_record(256, Some(512), (i & 0xff) as u8))
            .collect();
        let leg_bulk = sized_record(256, Some((small_bytes as usize) * 512 - 512), 2);
        let fast_bulk = sized_record(256, Some((small_bytes as usize) * 512 - 512), 2);

        // Pin the 16 oldest entries in both caches to exercise pinned-skip + eviction together.
        let leg_pins: Vec<Arc<PreparedInputRecord>> = leg_records[..16].to_vec();
        let fast_pins: Vec<Arc<PreparedInputRecord>> = fast_records[..16].to_vec();

        let t0 = Instant::now();
        let mut leg_mem = ReferenceMemoryCache::new(mem_limit);
        for (&k, rec) in churn_keys[..3072].iter().zip(leg_records) {
            assert!(leg_mem.retain(k, rec));
        }
        assert!(leg_mem.retain(churn_keys[3072], leg_bulk));
        let leg_mem_dt = t0.elapsed();
        black_box((leg_mem.memory_bytes(), leg_pins.len()));

        let t0 = Instant::now();
        let mut fast_mem = MemoryCache::new(mem_limit);
        for (&k, rec) in churn_keys[..3072].iter().zip(fast_records) {
            assert!(fast_mem.retain(k, rec));
        }
        assert!(fast_mem.retain(churn_keys[3072], fast_bulk));
        let fast_mem_dt = t0.elapsed();
        black_box(fast_pins.len());
        assert_eq!(fast_mem.len(), leg_mem.memory.len());
        assert_eq!(fast_mem.total_bytes(), leg_mem.memory_bytes());
        let fast_keys: BTreeSet<InputKey> = fast_mem.index.keys().copied().collect();
        let leg_keys: BTreeSet<InputKey> = leg_mem.memory.keys().copied().collect();
        assert_eq!(fast_keys, leg_keys);
        println!(
            "memory_lru_churn (2048 cap, 16 pinned, 1024+512 evicts): legacy={:.2} ms fast={:.2} ms speedup={:.2}x",
            leg_mem_dt.as_secs_f64() * 1e3,
            fast_mem_dt.as_secs_f64() * 1e3,
            leg_mem_dt.as_secs_f64() / fast_mem_dt.as_secs_f64(),
        );

        // 4. Disk LRU eviction + refresh accounting at MAX_DISK_RECORDS = 4,096.
        struct LegacyDiskEntry {
            bytes: u64,
            touched: u64,
            #[allow(dead_code)]
            has_payload: bool,
        }
        let disk_keys: Vec<InputKey> = (0u64..(MAX_DISK_RECORDS as u64 + 512))
            .map(|i| indexed_key(0x72, i))
            .collect();
        let t0 = Instant::now();
        let mut leg_disk: HashMap<InputKey, LegacyDiskEntry> =
            HashMap::with_capacity(MAX_DISK_RECORDS);
        let mut leg_sum = 0u64;
        for (i, &k) in disk_keys.iter().enumerate() {
            if leg_disk.len() >= MAX_DISK_RECORDS {
                let victim = *leg_disk.iter().min_by_key(|(_, e)| e.touched).unwrap().0;
                leg_disk.remove(&victim);
            }
            leg_disk.insert(
                k,
                LegacyDiskEntry {
                    bytes: 65_536,
                    touched: (i + 1) as u64,
                    has_payload: true,
                },
            );
            leg_sum = leg_sum.wrapping_add(leg_disk.values().map(|e| e.bytes).sum::<u64>());
        }
        let leg_disk_dt = t0.elapsed();

        let t0 = Instant::now();
        let mut fast_disk = DiskIndex::new();
        let mut fast_sum = 0u64;
        for &k in &disk_keys {
            if fast_disk.len() >= MAX_DISK_RECORDS {
                let victim = fast_disk.oldest_key().unwrap();
                fast_disk.remove(&victim).unwrap();
            }
            fast_disk.insert(k, 65_536, true);
            fast_sum = fast_sum.wrapping_add(fast_disk.resident_bytes);
        }
        let fast_disk_dt = t0.elapsed();
        assert_eq!(fast_sum, leg_sum);
        println!(
            "disk_lru_and_refresh (4096 cap, 512 evicts + 4608 refreshes): legacy={:.2} ms fast={:.2} ms speedup={:.2}x",
            leg_disk_dt.as_secs_f64() * 1e3,
            fast_disk_dt.as_secs_f64() * 1e3,
            leg_disk_dt.as_secs_f64() / fast_disk_dt.as_secs_f64(),
        );

        // 5. Single-open vs legacy double-open disk read (metadata-only & 64 KiB payload).
        let dir = Directory::new();
        let disk_key = indexed_key(0x73, 1);
        let disk_path = dir.0.join(file_name(&disk_key));
        let disk_rec = sized_record(4096, Some(65_536), 9);
        write(&disk_path, disk_key, &disk_rec).unwrap();
        let entry_bytes = HEADER as u64 + 4096 + 65_536;

        for (label, want_payload, iters) in [
            ("disk_read_meta_4k", false, 5_000usize),
            ("disk_read_payload_64k", true, 2_000usize),
        ] {
            let t0 = Instant::now();
            let mut acc_leg = 0usize;
            for _ in 0..iters {
                let m = legacy_inspect_metadata_bytes(&disk_path).unwrap();
                let limit = if want_payload {
                    entry_bytes + m + ENTRY_BYTES
                } else {
                    m * 2 + ENTRY_BYTES + HEADER as u64
                };
                let r = legacy_read_limited(&disk_path, disk_key, want_payload, limit).unwrap();
                acc_leg += r.metadata.len();
            }
            let leg_dt = t0.elapsed();

            let t0 = Instant::now();
            let mut acc_fast = 0usize;
            for _ in 0..iters {
                let opened = open_and_parse(&disk_path).unwrap();
                let m = opened.metadata_len as u64;
                let limit = if want_payload {
                    entry_bytes + m + ENTRY_BYTES
                } else {
                    m * 2 + ENTRY_BYTES + HEADER as u64
                };
                let r = read_opened_body(opened, disk_key, want_payload, limit).unwrap();
                acc_fast += r.metadata.len();
            }
            let fast_dt = t0.elapsed();
            assert_eq!(acc_fast, acc_leg);
            println!(
                "{label} ({iters} ops): legacy={:.2} ms ({:.2} us/op) fast={:.2} ms ({:.2} us/op) speedup={:.2}x",
                leg_dt.as_secs_f64() * 1e3,
                leg_dt.as_secs_f64() * 1e6 / iters as f64,
                fast_dt.as_secs_f64() * 1e3,
                fast_dt.as_secs_f64() * 1e6 / iters as f64,
                leg_dt.as_secs_f64() / fast_dt.as_secs_f64(),
            );
        }

        // 6. file_name LUT vs std::fmt::Write.
        let fname_iters = 100_000usize;
        let t0 = Instant::now();
        let mut acc_leg = 0usize;
        for i in 0..fname_iters {
            acc_leg += black_box(legacy_file_name(&hot_keys[i & 15])).len();
        }
        let leg_fn = t0.elapsed();

        let t0 = Instant::now();
        let mut acc_fast = 0usize;
        for i in 0..fname_iters {
            acc_fast += black_box(file_name(&hot_keys[i & 15])).len();
        }
        let fast_fn = t0.elapsed();
        assert_eq!(acc_fast, acc_leg);
        println!(
            "file_name ({fname_iters} ops): legacy={:.2} ms fast={:.2} ms speedup={:.2}x",
            leg_fn.as_secs_f64() * 1e3,
            fast_fn.as_secs_f64() * 1e3,
            leg_fn.as_secs_f64() / fast_fn.as_secs_f64(),
        );
    }

    #[test]
    fn disk_index_o1_lru_matches_btreeset_oracle_including_scanned_tie_break() {
        struct OracleDisk {
            map: HashMap<InputKey, (u64, u64, bool)>,
            order: BTreeSet<(u64, InputKey)>,
            bytes: u64,
            clock: u64,
        }
        impl OracleDisk {
            fn new() -> Self {
                Self {
                    map: HashMap::new(),
                    order: BTreeSet::new(),
                    bytes: 0,
                    clock: 0,
                }
            }
            fn insert(
                &mut self,
                key: InputKey,
                bytes: u64,
                touched: u64,
                has_payload: bool,
            ) -> Option<u64> {
                let prev = self.map.insert(key, (bytes, touched, has_payload));
                if let Some((pb, pt, _)) = prev {
                    assert!(self.order.remove(&(pt, key)));
                    self.bytes -= pb;
                }
                self.order.insert((touched, key));
                self.bytes += bytes;
                prev.map(|(pb, _, _)| pb)
            }
            fn touch(&mut self, key: &InputKey) {
                let Some(entry) = self.map.get_mut(key) else {
                    return;
                };
                let old_t = entry.1;
                if old_t != 0 && old_t == self.clock {
                    return;
                }
                self.clock += 1;
                let t = self.clock;
                entry.1 = t;
                assert!(self.order.remove(&(old_t, *key)));
                self.order.insert((t, *key));
            }
            fn remove(&mut self, key: &InputKey) -> Option<u64> {
                let (b, t, _) = self.map.remove(key)?;
                assert!(self.order.remove(&(t, *key)));
                self.bytes -= b;
                Some(b)
            }
            fn oldest(&self) -> Option<InputKey> {
                self.order.first().map(|&(_, k)| k)
            }
        }

        let mut fast = DiskIndex::new();
        let mut oracle = OracleDisk::new();

        // Phase 1: Boot scan inserts keys in strictly ascending `InputKey` order (`touched = 0`).
        let mut scanned: Vec<InputKey> = (0u64..128)
            .map(|i| indexed_key(0x91, i.wrapping_mul(37) ^ 0x5a5a))
            .collect();
        scanned.sort_unstable();
        scanned.dedup();
        for (i, &k) in scanned.iter().enumerate() {
            let b = 4096 + (i as u64) * 64;
            let hp = (i & 1) == 0;
            assert_eq!(fast.insert(k, b, hp), oracle.insert(k, b, 0, hp));
        }
        assert_eq!(fast.oldest_key(), oracle.oldest());
        fast.assert_lru_invariants();

        // Phase 2: Randomized mix of touches (including touching tail scanned entry),
        // replacements/upgrades, evictions, and removes across 2,500 steps.
        let mut rng = 0x3141_5926_5358_9793u64;
        let mut next_u64 = || -> u64 {
            rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let mut key_pool = scanned;
        for i in 0u64..128 {
            key_pool.push(indexed_key(0x92, i));
        }

        for step in 0..2500usize {
            let op = next_u64() % 10;
            let key = key_pool[(next_u64() as usize) % key_pool.len()];
            match op {
                0..=3 => {
                    fast.touch(&key);
                    oracle.touch(&key);
                }
                4..=6 => {
                    let b = 1024 + (next_u64() % 65_536);
                    let hp = (next_u64() & 1) != 0;
                    oracle.clock += 1;
                    let t = oracle.clock;
                    assert_eq!(
                        fast.insert(key, b, hp),
                        oracle.insert(key, b, t, hp),
                        "insert prev bytes mismatch at step {step}"
                    );
                }
                7..=8 => {
                    assert_eq!(
                        fast.oldest_key(),
                        oracle.oldest(),
                        "oldest victim mismatch at step {step}"
                    );
                    if let Some(v) = fast.oldest_key() {
                        assert_eq!(fast.remove(&v), oracle.remove(&v));
                    }
                }
                _ => {
                    assert_eq!(
                        fast.remove(&key),
                        oracle.remove(&key),
                        "remove mismatch at step {step}"
                    );
                }
            }
            assert_eq!(fast.len(), oracle.map.len(), "len mismatch at step {step}");
            assert_eq!(
                fast.resident_bytes, oracle.bytes,
                "resident_bytes mismatch at step {step}"
            );
            assert_eq!(
                fast.oldest_key(),
                oracle.oldest(),
                "oldest_key diverged at step {step}"
            );
            if step % 25 == 0 {
                fast.assert_lru_invariants();
            }
        }
        fast.assert_lru_invariants();
    }

    #[test]
    fn staging_incremental_leased_bytes_matches_live_scan() {
        let mut staging = Staging::new(1 << 20);
        staging.queued = 1234;
        assert_eq!(staging.used(), 1234);

        let r_unretained_1 = sized_record(64, Some(1000), 1);
        let r_unretained_2 = sized_record(64, Some(2000), 2);
        let r_retained = sized_record(64, Some(3000), 3);
        let r_retained_extra_handle = r_retained.clone();

        staging.record_lease(Arc::downgrade(&r_unretained_1), 1100, false);
        staging.record_lease(Arc::downgrade(&r_unretained_2), 2200, false);
        staging.record_lease(Arc::downgrade(&r_retained), 3300, true);
        assert_eq!(staging.used(), 1234 + 1100 + 2200 + 3300);

        // Dropping the extra caller handle drops strong_count from 2 -> 1 == usize::from(true),
        // so the retained lease is pruned while both unretained leases stay live.
        drop(r_retained_extra_handle);
        assert_eq!(staging.used(), 1234 + 1100 + 2200);

        drop(r_unretained_1);
        assert_eq!(staging.used(), 1234 + 2200);

        drop(r_unretained_2);
        assert_eq!(staging.used(), 1234);
        assert!(staging.leases.is_empty());
        assert_eq!(staging.leased_bytes, 0);
        drop(r_retained);
    }

    #[test]
    #[ignore = "manual release A/B benchmark for O(1) intrusive arena LRU and atomic RAM hit counters"]
    fn bench_input_store_o1_arena_ab() {
        use std::hint::black_box;

        // 1. Direct MemoryCache::get LRU promotions across 2,048 resident entries.
        let sample_small = sized_record(256, Some(512), 1);
        let small_bytes = sample_small.bytes();
        let cap_2048 = small_bytes * 2048;
        let keys_2048: Vec<InputKey> = (0u64..2048).map(|i| indexed_key(0x81, i)).collect();
        let mut cache = MemoryCache::new(cap_2048);
        for (i, &k) in keys_2048.iter().enumerate() {
            assert!(cache.retain(k, sized_record(256, Some(512), (i & 0xff) as u8)));
        }
        let get_iters = 500_000usize;
        for i in 0..4_096 {
            black_box(cache.get(keys_2048[(i * 73) & 2047], true));
        }
        let t0 = Instant::now();
        let mut get_cksum = 0u64;
        for i in 0..get_iters {
            let k = keys_2048[(i.wrapping_mul(131) ^ (i >> 5)) & 2047];
            if let Some(rec) = cache.get(k, true) {
                get_cksum = get_cksum.wrapping_add(rec.metadata[0] as u64);
            }
        }
        let get_ns = t0.elapsed().as_nanos() as f64 / get_iters as f64;
        println!(
            "BENCH_SELENE_INPUT mem_cache_get_2048cap: {get_ns:.2} ns/op cksum={get_cksum:#018x}"
        );

        // 2. MemoryCache::retain churn + 4x 512-victim bulk evictions with 16 pinned oldest leases.
        let churn_keys: Vec<InputKey> = (0u64..6148).map(|i| indexed_key(0x82, i)).collect();
        let churn_records: Vec<Arc<PreparedInputRecord>> = (0..6144)
            .map(|i| sized_record(256, Some(512), (i & 0xff) as u8))
            .collect();
        let bulk_records: Vec<Arc<PreparedInputRecord>> = (0..4)
            .map(|i| sized_record(256, Some((small_bytes as usize) * 512 - 512), (i + 1) as u8))
            .collect();
        let pins: Vec<Arc<PreparedInputRecord>> = churn_records[..16].to_vec();
        let t0 = Instant::now();
        let mut churn_cache = MemoryCache::new(cap_2048);
        for (&k, rec) in churn_keys[..6144].iter().zip(churn_records) {
            assert!(churn_cache.retain(k, rec));
        }
        for (j, bulk) in bulk_records.into_iter().enumerate() {
            assert!(churn_cache.retain(churn_keys[6144 + j], bulk));
        }
        let churn_ms = t0.elapsed().as_secs_f64() * 1e3;
        let churn_cksum = churn_cache.total_bytes() ^ ((pins.len() as u64) << 40);
        println!(
            "BENCH_SELENE_INPUT mem_cache_retain_churn_2048cap: {churn_ms:.3} ms cksum={churn_cksum:#018x}"
        );
        drop(pins);

        // 3. End-to-end InputStore::get_blocking RAM hits at 2,048 resident entries (1t and 16t).
        let store = InputStore::start(cap_2048 * 2, None, DiskBudget::new(0, 0)).unwrap();
        for (i, &k) in keys_2048.iter().enumerate() {
            store.insert(k, sized_record(256, Some(512), (i & 0xff) as u8));
            if (i + 1) % 4 == 0 {
                wait(&store, |s| s.queued == 0);
            }
        }
        wait(&store, |s| s.queued == 0 && s.memory_records == 2048);

        let st_iters = 200_000usize;
        for i in 0..2_048 {
            black_box(store.get_blocking(keys_2048[i], true));
        }
        let t0 = Instant::now();
        let mut st_cksum = 0u64;
        for i in 0..st_iters {
            let k = keys_2048[(i.wrapping_mul(131) ^ (i >> 5)) & 2047];
            if let Some(rec) = store.get_blocking(k, true) {
                st_cksum = st_cksum.wrapping_add(rec.metadata[0] as u64);
            }
        }
        let st_ns = t0.elapsed().as_nanos() as f64 / st_iters as f64;
        println!("BENCH_SELENE_INPUT ram_hit_1t_2048cap: {st_ns:.2} ns/op cksum={st_cksum:#018x}");

        let threads = 16usize;
        let per_thread = 15_000usize;
        let barrier = Arc::new(std::sync::Barrier::new(threads));
        let t0 = Instant::now();
        let mt_cksum: u64 = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            for tid in 0..threads {
                let store = store.clone();
                let keys = &keys_2048;
                let barrier = barrier.clone();
                handles.push(scope.spawn(move || {
                    barrier.wait();
                    let mut sum = 0u64;
                    for iter in 0..per_thread {
                        let k = keys[((tid * 97) + iter.wrapping_mul(131)) & 2047];
                        if let Some(rec) = store.get_blocking(k, true) {
                            sum = sum.wrapping_add(rec.metadata[0] as u64);
                        }
                    }
                    sum
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).sum()
        });
        let mt_ms = t0.elapsed().as_secs_f64() * 1e3;
        let stats = store.stats();
        assert_eq!(stats.hits, stats.memory_hits + stats.disk_hits);
        assert_eq!(stats.hits, stats.payload_hits + stats.metadata_hits);
        println!("BENCH_SELENE_INPUT ram_hit_16t_2048cap: {mt_ms:.3} ms cksum={mt_cksum:#018x}");
    }
}
