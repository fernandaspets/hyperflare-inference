/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Cross-rank shared single-host [`HostStore`] adapter for DP-EP serving.
//!
//! Under single-host DP-EP, every rank holds an identical single-rank KV and
//! state-row layout (`CacheGeometry::same_layout`). Wrapping one local
//! `MemoryStore`, `DiskStore`, or `CompositeStore` in [`share_across_dp_ep_ranks`]
//! lets all ranks share one portable host-DRAM slab pool, one NVMe directory,
//! and one `PrefixIndex`, while routing each rank's GPU copy-out/copy-in jobs
//! exclusively to that rank's CUDA transfer worker and demuxing completions back
//! to the originating rank with its original `CheckpointId`.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use crate::{
    CheckpointId, Error, History, HostHit, HostStore, InboundTicket, PrefixKey,
    PublishedCheckpoint, Result, StoreEvent, StoreOutcome, StoreReason, StoreStats,
    copier::CLOSE_TIMEOUT,
};

struct SharedDpEpInner {
    store: Box<dyn HostStore + Send>,
    world_size: usize,
    next_outbound_tag: u64,
    /// Maps a globally unique synthetic `CheckpointId` submitted into `store` back
    /// to `(originating_rank, rank_local_checkpoint_id, prefix_key)`.
    ///
    /// Relies on the [`HostStore::store`] contract that every [`StoreOutcome::Queued`]
    /// publication eventually emits exactly one [`StoreEvent::Stored`] or
    /// [`StoreEvent::Deferred`] for its tag (and drains on `close()`).
    outbound_by_tag: HashMap<CheckpointId, (usize, CheckpointId, PrefixKey)>,
    /// Tracks active outbound `PrefixKey`s so duplicate concurrent publications
    /// from another rank retry cleanly instead of copying identical bytes twice.
    outbound_keys: HashMap<PrefixKey, CheckpointId>,
    /// Tracks active `(prefix_key, originating_rank)` inbound restores so
    /// multiple DP-EP ranks can DMA the same immutable host record in parallel
    /// while each rank's completion demuxes strictly back to that rank.
    inbound_owners: HashSet<(PrefixKey, usize)>,
    pending_events: Vec<VecDeque<StoreEvent>>,
    open_ranks: usize,
    closed_ranks: Vec<bool>,
    closed_inner: bool,
    fatal_poll_error: Option<String>,
    /// Lock-free mirror of `self.store.has_records()` updated under `self` mutex so
    /// cold-start admission checks avoid contending on the shared store mutex.
    has_records: Arc<AtomicBool>,
}

impl SharedDpEpInner {
    fn has_in_flight_for_rank(&self, rank: usize) -> bool {
        self.outbound_by_tag
            .values()
            .any(|&(owner, _, _)| owner == rank)
            || self.inbound_owners.iter().any(|&(_, owner)| owner == rank)
    }

    fn drain_inner(&mut self) -> Result<()> {
        if let Some(message) = &self.fatal_poll_error {
            return Err(Error::new(message.clone()));
        }
        if self.closed_inner {
            return Ok(());
        }
        let mut raw = Vec::new();
        if let Err(error) = self.store.poll_with_ranks(&mut raw) {
            let message = error.to_string();
            self.fatal_poll_error = Some(message.clone());
            return Err(Error::new(message));
        }
        for (target_rank, event) in raw {
            match event {
                StoreEvent::Stored {
                    checkpoint: tag,
                    key,
                    result,
                } => {
                    if let Some((owner, local_id, tracked_key)) = self.outbound_by_tag.remove(&tag)
                    {
                        if self.outbound_keys.get(&tracked_key) == Some(&tag) {
                            self.outbound_keys.remove(&tracked_key);
                        }
                        if self.outbound_keys.get(&key) == Some(&tag) {
                            self.outbound_keys.remove(&key);
                        }
                        if owner < self.world_size {
                            self.pending_events[owner].push_back(StoreEvent::Stored {
                                checkpoint: local_id,
                                key,
                                result,
                            });
                        }
                    }
                }
                StoreEvent::Deferred {
                    checkpoint: tag,
                    reason,
                } => {
                    if let Some((owner, local_id, tracked_key)) = self.outbound_by_tag.remove(&tag)
                    {
                        if self.outbound_keys.get(&tracked_key) == Some(&tag) {
                            self.outbound_keys.remove(&tracked_key);
                        }
                        if owner < self.world_size {
                            self.pending_events[owner].push_back(StoreEvent::Deferred {
                                checkpoint: local_id,
                                reason,
                            });
                        }
                    }
                }
                StoreEvent::Fetched { key, result } => {
                    let owner = match target_rank {
                        Some(rank) if self.inbound_owners.remove(&(key, rank)) => Some(rank),
                        _ => self
                            .inbound_owners
                            .iter()
                            .find(|&&(k, _)| k == key)
                            .copied()
                            .map(|entry| {
                                self.inbound_owners.remove(&entry);
                                entry.1
                            }),
                    };
                    if let Some(owner) = owner
                        && owner < self.world_size
                    {
                        self.pending_events[owner]
                            .push_back(StoreEvent::Fetched { key, result });
                    }
                }
                other => {
                    // Shared single-host DP-EP stores reject external pool tiers at startup,
                    // so only `Stored`/`Deferred`/`Fetched` occur in production. Route any
                    // remaining unmapped event deterministically to Rank 0.
                    debug_assert!(
                        !self.store.pooled(),
                        "SharedDpEpRankStore does not route multi-rank pool export events"
                    );
                    if let Some(slot) = self.pending_events.first_mut() {
                        slot.push_back(other);
                    }
                }
            }
        }
        self.has_records
            .store(self.store.has_records(), Ordering::Release);
        Ok(())
    }
}

/// Per-rank [`HostStore`] handle onto a single shared DP-EP host prefix store.
pub struct SharedDpEpRankStore {
    rank: usize,
    shared: Arc<Mutex<SharedDpEpInner>>,
    has_records: Arc<AtomicBool>,
}

/// Wraps one single-rank-layout local [`HostStore`] for concurrent use across
/// `world_size` DP-EP rank threads.
pub fn share_across_dp_ep_ranks(
    store: Box<dyn HostStore + Send>,
    world_size: usize,
) -> Result<Vec<SharedDpEpRankStore>> {
    if world_size == 0 {
        return Err(Error::new("shared DP-EP host store requires at least one rank"));
    }
    let has_records = Arc::new(AtomicBool::new(store.has_records()));
    let shared = Arc::new(Mutex::new(SharedDpEpInner {
        store,
        world_size,
        next_outbound_tag: 1,
        outbound_by_tag: HashMap::new(),
        outbound_keys: HashMap::new(),
        inbound_owners: HashSet::new(),
        pending_events: (0..world_size).map(|_| VecDeque::new()).collect(),
        open_ranks: world_size,
        closed_ranks: vec![false; world_size],
        closed_inner: false,
        fatal_poll_error: None,
        has_records: Arc::clone(&has_records),
    }));
    Ok((0..world_size)
        .map(|rank| SharedDpEpRankStore {
            rank,
            shared: Arc::clone(&shared),
            has_records: Arc::clone(&has_records),
        })
        .collect())
}

impl HostStore for SharedDpEpRankStore {
    fn set_target_rank(&mut self, _rank: Option<usize>) {}

    fn lookup(&mut self, history: &dyn History, resident: u64, before: u64) -> Option<HostHit> {
        let mut inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if inner.closed_inner || inner.fatal_poll_error.is_some() {
            return None;
        }
        inner.store.lookup(history, resident, before)
    }

    fn store(&mut self, checkpoint: &PublishedCheckpoint) -> Result<StoreOutcome> {
        let mut inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        inner.drain_inner()?;
        if inner.closed_inner {
            return Err(Error::new("shared DP-EP host store is closed"));
        }
        if inner.outbound_keys.contains_key(&checkpoint.key) {
            return Ok(StoreOutcome::Retry(StoreReason::Inflight));
        }
        let tag = CheckpointId::new(inner.next_outbound_tag);
        inner.next_outbound_tag = inner.next_outbound_tag.wrapping_add(1).max(1);
        let mut tagged = checkpoint.clone();
        tagged.id = tag;
        inner.store.set_target_rank(Some(self.rank));
        let outcome = inner.store.store(&tagged)?;
        if outcome == StoreOutcome::Queued {
            inner
                .outbound_by_tag
                .insert(tag, (self.rank, checkpoint.id, checkpoint.key));
            inner.outbound_keys.insert(checkpoint.key, tag);
        }
        if inner.store.has_records() {
            self.has_records.store(true, Ordering::Release);
        }
        Ok(outcome)
    }

    fn can_retry_slabs(&self, checkpoint: &PublishedCheckpoint) -> bool {
        let inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if inner.closed_inner || inner.outbound_keys.contains_key(&checkpoint.key) {
            return false;
        }
        inner.store.can_retry_slabs(checkpoint)
    }

    fn can_fetch(&self, hit: &HostHit) -> bool {
        let inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if inner.closed_inner
            || inner.fatal_poll_error.is_some()
            || inner.inbound_owners.contains(&(hit.key, self.rank))
        {
            return false;
        }
        inner.store.can_fetch(hit)
    }

    fn can_fetch_ranks(&self, hit: &HostHit, ranks: usize) -> bool {
        let inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if inner.closed_inner
            || inner.fatal_poll_error.is_some()
            || ranks == 0
            || inner.inbound_owners.iter().any(|&(k, _)| k == hit.key)
        {
            return false;
        }
        inner.store.can_fetch_ranks(hit, ranks)
    }

    fn inbound_in_flight(&self) -> usize {
        let inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        inner
            .inbound_owners
            .len()
            .max(inner.store.inbound_in_flight())
    }

    fn has_records(&self) -> bool {
        self.has_records.load(Ordering::Acquire)
    }

    fn reused(&mut self, key: PrefixKey) {
        let mut inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !inner.closed_inner {
            inner.store.reused(key);
        }
    }

    fn fetch(&mut self, hit: HostHit, ticket: InboundTicket) -> Result<()> {
        let mut inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        inner.drain_inner()?;
        if inner.closed_inner {
            return Err(Error::new("shared DP-EP host store is closed"));
        }
        if inner.inbound_owners.contains(&(ticket.key, self.rank)) {
            return Err(Error::new(
                "this DP-EP rank already has an inbound restore in flight for this prefix key",
            ));
        }
        let key = ticket.key;
        inner.store.set_target_rank(Some(self.rank));
        inner.store.fetch(hit, ticket)?;
        inner.inbound_owners.insert((key, self.rank));
        Ok(())
    }

    fn poll(&mut self, events: &mut Vec<StoreEvent>) -> Result<()> {
        let mut inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let result = inner.drain_inner();
        if let Some(queue) = inner.pending_events.get_mut(self.rank) {
            events.extend(queue.drain(..));
        }
        result
    }

    fn stats(&self) -> StoreStats {
        let inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        inner.store.stats()
    }

    fn evicted(&mut self, key: PrefixKey, heir: Option<&PublishedCheckpoint>) {
        let mut inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !inner.closed_inner {
            inner.store.evicted(key, heir);
        }
    }

    fn compacted(&mut self, evicted: PrefixKey, heir: PrefixKey) {
        let mut inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !inner.closed_inner {
            inner.store.compacted(evicted, heir);
        }
    }

    fn evictions_lost(&mut self) {
        let mut inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !inner.closed_inner {
            inner.store.evictions_lost();
        }
    }

    fn close(&mut self) -> Result<()> {
        let deadline = Instant::now() + CLOSE_TIMEOUT;
        loop {
            let mut inner = self
                .shared
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if inner.closed_ranks[self.rank] {
                return Ok(());
            }
            if let Err(error) = inner.drain_inner() {
                return Err(error);
            }
            if !inner.has_in_flight_for_rank(self.rank) {
                inner.closed_ranks[self.rank] = true;
                inner.open_ranks = inner.open_ranks.saturating_sub(1);
                if inner.open_ranks == 0 && !inner.closed_inner {
                    inner.closed_inner = true;
                    return inner.store.close();
                }
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(Error::new(format!(
                    "shared DP-EP rank {} host transfers did not drain within {:?}",
                    self.rank, CLOSE_TIMEOUT
                )));
            }
            drop(inner);
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}
