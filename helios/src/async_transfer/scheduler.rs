/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Deterministic preemptible priority scheduler and lifecycle state machine for `AsyncTransfer`.
//!
//! This module contains no OS or CUDA calls so both unit tests and TLA+ trace conformance
//! exercise the exact production queueing, epoch-cancellation, hardware-depth bounding,
//! bounce-slot ownership, and shutdown-drain state transitions.

use std::collections::VecDeque;
use std::hash::{BuildHasher, Hasher, RandomState};
use std::sync::OnceLock;

use super::ring::{
    ChannelState, ErrorCode, ExtentEntry, Priority, ValidatedCommand, completion_error_sentinel,
};

/// Sentinel slot index for null links in the intrusive unflushed IO FIFO.
const NONE_SLOT: u32 = u32::MAX;

/// Per-process random seed for [`OpIdIndex`] hash mixing so open-addressed lookup tables stay
/// immune to predictable bucket collisions while keeping [`TransferScheduler::clone`] cheap.
#[inline]
fn op_id_hash_seed() -> u64 {
    static SEED: OnceLock<u64> = OnceLock::new();
    *SEED.get_or_init(|| {
        let mut h = RandomState::new().build_hasher();
        h.write_u64(0x9e37_79b9_7f4a_7c15);
        h.finish()
    })
}

/// Compact zero-`unsafe` open-addressed `OpId -> u32` index with Knuth backward-shift deletion.
///
/// Exploits `TransferScheduler`'s invariant that every live operation has `op_id >= 1` (`0` is the
/// empty-bucket sentinel), avoiding tombstones and keeping small instances L1-resident while
/// scaling to O(1) at C512–C2048 hardware queue depths.
#[derive(Clone, Debug)]
struct OpIdIndex {
    buckets: Vec<(OpId, u32)>,
    len: usize,
    seed: u64,
}

impl Default for OpIdIndex {
    fn default() -> Self {
        Self {
            buckets: Vec::new(),
            len: 0,
            seed: op_id_hash_seed(),
        }
    }
}

impl OpIdIndex {
    #[inline]
    fn slot_for(&self, key: OpId, mask: usize) -> usize {
        let mut z = key.wrapping_add(self.seed);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) as usize) & mask
    }

    fn grow(&mut self) {
        let new_cap = self.buckets.len().saturating_mul(2).max(16);
        let new_mask = new_cap - 1;
        let mut new_buckets = vec![(0u64, 0u32); new_cap];
        for &(k, v) in &self.buckets {
            if k == 0 {
                continue;
            }
            let mut idx = self.slot_for(k, new_mask);
            while new_buckets[idx].0 != 0 {
                idx = (idx + 1) & new_mask;
            }
            new_buckets[idx] = (k, v);
        }
        self.buckets = new_buckets;
    }

    #[inline]
    fn get(&self, key: OpId) -> Option<u32> {
        if key == 0 || self.len == 0 {
            return None;
        }
        let mask = self.buckets.len() - 1;
        let mut idx = self.slot_for(key, mask);
        loop {
            let (k, v) = self.buckets[idx];
            if k == key {
                return Some(v);
            }
            if k == 0 {
                return None;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn insert(&mut self, key: OpId, val: u32) {
        assert_ne!(key, 0, "OpIdIndex reserves 0 as the empty sentinel");
        if (self.len + 1) * 2 > self.buckets.len() {
            self.grow();
        }
        let mask = self.buckets.len() - 1;
        let mut idx = self.slot_for(key, mask);
        loop {
            let (k, _) = self.buckets[idx];
            if k == 0 {
                self.buckets[idx] = (key, val);
                self.len += 1;
                return;
            }
            if k == key {
                self.buckets[idx].1 = val;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Updates an existing `key` in place after a dense `swap_remove` move.
    ///
    /// The unconditional release-mode assertions are intentional fail-closed
    /// hardening: every production call site updates a live key moved out of
    /// the tail immediately after `remove`, so an invariant violation indicates
    /// corrupted scheduler state. Because `async_transfer::worker` does not
    /// wrap the scheduler loop in `catch_unwind`, a violation intentionally
    /// aborts the worker thread and surfaces to callers via disconnected
    /// worker channels rather than continuing with a silently diverged index.
    #[inline]
    fn update(&mut self, key: OpId, val: u32) {
        assert!(
            key != 0 && !self.buckets.is_empty(),
            "OpIdIndex::update requires non-zero key and initialized table (key={key})"
        );
        let mask = self.buckets.len() - 1;
        let mut idx = self.slot_for(key, mask);
        loop {
            let (k, _) = self.buckets[idx];
            if k == key {
                self.buckets[idx].1 = val;
                return;
            }
            assert_ne!(k, 0, "OpIdIndex::update called for missing key {key}");
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn remove(&mut self, key: OpId) -> Option<u32> {
        self.remove_if(key, |_| true)
    }

    #[inline]
    fn remove_if(&mut self, key: OpId, pred: impl FnOnce(u32) -> bool) -> Option<u32> {
        if key == 0 || self.len == 0 {
            return None;
        }
        let mask = self.buckets.len() - 1;
        let mut idx = self.slot_for(key, mask);
        loop {
            let (k, v) = self.buckets[idx];
            if k == 0 {
                return None;
            }
            if k == key {
                if !pred(v) {
                    return None;
                }
                self.len -= 1;
                // Backward-shift deletion preserves probe chains without tombstones.
                let mut hole = idx;
                let mut next = (hole + 1) & mask;
                loop {
                    let (nk, nv) = self.buckets[next];
                    if nk == 0 {
                        self.buckets[hole] = (0, 0);
                        break;
                    }
                    let home = self.slot_for(nk, mask);
                    if (hole.wrapping_sub(home) & mask) < (next.wrapping_sub(home) & mask) {
                        self.buckets[hole] = (nk, nv);
                        hole = next;
                    }
                    next = (next + 1) & mask;
                }
                return Some(v);
            }
            idx = (idx + 1) & mask;
        }
    }
}

/// Slot-arena node for an active storage read, carrying intrusive doubly-linked pointers for the
/// unflushed SQ FIFO (`prev_unflushed` / `next_unflushed` are `NONE_SLOT` once flushed).
#[derive(Clone, Copy, Debug)]
struct IoSlotEntry {
    op: InflightIo,
    prev_unflushed: u32,
    next_unflushed: u32,
}

/// Unique monotonic operation ID assigned to every accepted transfer.
pub type OpId = u64;

/// A validated operation waiting in the preemptible host priority queues.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueuedOp {
    DiskToHost {
        op_id: OpId,
        priority: Priority,
        extent: ExtentEntry,
        host_offset: u64,
        epoch: u64,
        completion_slot: Option<u32>,
        signal_value: u64,
    },
    HostToDev {
        op_id: OpId,
        priority: Priority,
        host_offset: u64,
        device_offset: u64,
        nbytes: u64,
        epoch: u64,
        completion_slot: Option<u32>,
        signal_value: u64,
        /// Internal bounce slot owned by a fused `DiskToDev` op after its IO stage finishes.
        bounce_slot: Option<usize>,
        /// True when this DMA is stage 2 of a fused `DiskToDev` transfer.
        from_disk: bool,
    },
    DiskToDevIo {
        op_id: OpId,
        priority: Priority,
        extent: ExtentEntry,
        host_offset: Option<u64>,
        device_offset: u64,
        epoch: u64,
        completion_slot: Option<u32>,
        signal_value: u64,
    },
    DevToHost {
        op_id: OpId,
        priority: Priority,
        host_offset: u64,
        device_offset: u64,
        nbytes: u64,
        epoch: u64,
        completion_slot: Option<u32>,
        signal_value: u64,
    },
}

impl QueuedOp {
    #[inline]
    pub const fn op_id(&self) -> OpId {
        match *self {
            Self::DiskToHost { op_id, .. }
            | Self::HostToDev { op_id, .. }
            | Self::DiskToDevIo { op_id, .. }
            | Self::DevToHost { op_id, .. } => op_id,
        }
    }

    #[inline]
    pub const fn priority(&self) -> Priority {
        match *self {
            Self::DiskToHost { priority, .. }
            | Self::HostToDev { priority, .. }
            | Self::DiskToDevIo { priority, .. }
            | Self::DevToHost { priority, .. } => priority,
        }
    }

    #[inline]
    pub const fn epoch(&self) -> u64 {
        match *self {
            Self::DiskToHost { epoch, .. }
            | Self::HostToDev { epoch, .. }
            | Self::DiskToDevIo { epoch, .. }
            | Self::DevToHost { epoch, .. } => epoch,
        }
    }

    #[inline]
    pub const fn bounce_slot(&self) -> Option<usize> {
        match *self {
            Self::HostToDev { bounce_slot, .. } => bounce_slot,
            Self::DiskToHost { .. } | Self::DiskToDevIo { .. } | Self::DevToHost { .. } => None,
        }
    }
}

/// An active disk-read operation submitted to the storage backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InflightIo {
    pub op_id: OpId,
    pub priority: Priority,
    pub extent: ExtentEntry,
    pub host_offset: Option<u64>,
    pub bounce_slot: Option<usize>,
    pub device_offset: Option<u64>,
    pub epoch: u64,
    pub completion_slot: Option<u32>,
    pub signal_value: u64,
    /// True once the backend has flushed this read's submission entry to the kernel.
    pub flushed: bool,
}

/// An active H2D DMA operation submitted to the Copy Engine stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InflightDma {
    pub op_id: OpId,
    pub priority: Priority,
    pub host_offset: Option<u64>,
    pub bounce_slot: Option<usize>,
    pub device_offset: u64,
    pub nbytes: u64,
    pub epoch: u64,
    pub completion_slot: Option<u32>,
    pub signal_value: u64,
    pub from_disk: bool,
    /// True once a post-enqueue CUDA failure (`cuEventRecord`/`cuEventQuery`) has been recorded
    /// while hardware drain of `copy_stream` has not yet been confirmed.
    pub faulted: bool,
    /// True when `cuStreamWriteValue64_v2` was already enqueued on the copy stream with the
    /// caller's success cookie before the post-enqueue fault occurred, so writing an error
    /// sentinel later could clobber a completed or reused completion slot.
    pub hardware_signaled: bool,
}

/// An active D2H DMA operation submitted to the dedicated full-duplex D2H Copy Engine stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InflightD2h {
    pub op_id: OpId,
    pub priority: Priority,
    pub host_offset: u64,
    pub device_offset: u64,
    pub nbytes: u64,
    pub epoch: u64,
    pub completion_slot: Option<u32>,
    pub signal_value: u64,
    /// True once a post-enqueue CUDA failure has been recorded while `d2h_stream` drain is pending.
    pub faulted: bool,
    /// True when `cuStreamWriteValue64_v2` already executed with the success cookie before faulting.
    pub hardware_signaled: bool,
}

/// Completion notification emitted by the scheduler when an operation finishes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompletionNotice {
    pub op_id: OpId,
    pub completion_slot: Option<u32>,
    pub signal_value: u64,
    pub error: ErrorCode,
    pub bytes_disk_to_host: u64,
    pub bytes_host_to_dev: u64,
    pub bytes_disk_to_dev: u64,
}

/// Deterministic scheduler and lifecycle state machine for one `AsyncTransfer` channel.
#[derive(Clone, Debug)]
pub struct TransferScheduler {
    state: ChannelState,
    active_epoch: u64,
    next_op_id: OpId,
    max_total_io: usize,
    max_bg_io: usize,
    max_total_dma: usize,
    max_bg_dma: usize,
    max_d2h: usize,
    io_non_bounce_queues: [VecDeque<QueuedOp>; 3],
    io_bounce_queues: [VecDeque<QueuedOp>; 3],
    dma_queues: [VecDeque<QueuedOp>; 3],
    d2h_queues: [VecDeque<QueuedOp>; 3],
    /// Slot arena for active storage reads (`io_by_id` maps `OpId -> slot` in O(1)).
    io_slots: Vec<Option<IoSlotEntry>>,
    io_free_slots: Vec<u32>,
    io_by_id: OpIdIndex,
    inflight_io_len: usize,
    /// Intrusive FIFO head/tail over unflushed IO slots preserving exact kernel SQ submission order.
    unflushed_head: u32,
    unflushed_tail: u32,
    unflushed_io: usize,
    bg_io_inflight: usize,
    dem_io_inflight: usize,
    bounce_in_io: usize,
    bg_bounce_in_io: usize,
    /// Active H2D DMAs with lockstep O(1) `OpId -> Vec index` lookup.
    inflight_dma: Vec<InflightDma>,
    dma_by_id: OpIdIndex,
    bg_dma_inflight: usize,
    dem_dma_inflight: usize,
    bounce_in_dma: usize,
    bg_bounce_in_dma: usize,
    faulted_dma: usize,
    hw_signaled_faulted_dma: usize,
    /// Active D2H DMAs with lockstep O(1) `OpId -> Vec index` lookup.
    inflight_d2h: Vec<InflightD2h>,
    d2h_by_id: OpIdIndex,
    faulted_d2h: usize,
    hw_signaled_faulted_d2h: usize,
    free_bounce_slots: Vec<usize>,
    total_bounce_slots: usize,
    bounce_in_qdma: usize,
    bg_bounce_in_qdma: usize,
    pub submitted_cmds: u64,
    pub completed_cmds: u64,
    pub canceled_cmds: u64,
    pub rejected_cmds: u64,
}

impl TransferScheduler {
    /// Construct a new `Idle` scheduler with explicit total and background concurrency caps.
    pub fn new(
        max_total_io: usize,
        max_bg_io: usize,
        max_total_dma: usize,
        max_bg_dma: usize,
        bounce_slots: usize,
    ) -> Self {
        let max_total_io = max_total_io.max(1);
        let max_total_dma = max_total_dma.max(1);
        Self {
            state: ChannelState::Idle,
            active_epoch: 0,
            next_op_id: 1,
            max_total_io,
            max_bg_io: max_bg_io.min(max_total_io),
            max_total_dma,
            max_bg_dma: max_bg_dma.min(max_total_dma),
            max_d2h: 2,
            io_non_bounce_queues: [VecDeque::new(), VecDeque::new(), VecDeque::new()],
            io_bounce_queues: [VecDeque::new(), VecDeque::new(), VecDeque::new()],
            dma_queues: [VecDeque::new(), VecDeque::new(), VecDeque::new()],
            d2h_queues: [VecDeque::new(), VecDeque::new(), VecDeque::new()],
            io_slots: Vec::new(),
            io_free_slots: Vec::new(),
            io_by_id: OpIdIndex::default(),
            inflight_io_len: 0,
            unflushed_head: NONE_SLOT,
            unflushed_tail: NONE_SLOT,
            unflushed_io: 0,
            bg_io_inflight: 0,
            dem_io_inflight: 0,
            bounce_in_io: 0,
            bg_bounce_in_io: 0,
            inflight_dma: Vec::new(),
            dma_by_id: OpIdIndex::default(),
            bg_dma_inflight: 0,
            dem_dma_inflight: 0,
            bounce_in_dma: 0,
            bg_bounce_in_dma: 0,
            faulted_dma: 0,
            hw_signaled_faulted_dma: 0,
            inflight_d2h: Vec::new(),
            d2h_by_id: OpIdIndex::default(),
            faulted_d2h: 0,
            hw_signaled_faulted_d2h: 0,
            free_bounce_slots: (0..bounce_slots).rev().collect(),
            total_bounce_slots: bounce_slots,
            bounce_in_qdma: 0,
            bg_bounce_in_qdma: 0,
            submitted_cmds: 0,
            completed_cmds: 0,
            canceled_cmds: 0,
            rejected_cmds: 0,
        }
    }

    /// Override the maximum concurrent D2H transfers allowed on the D2H stream.
    #[inline]
    pub fn with_max_d2h(mut self, max_d2h: usize) -> Self {
        self.max_d2h = max_d2h.max(1);
        self
    }

    #[inline]
    pub const fn state(&self) -> ChannelState {
        self.state
    }

    #[inline]
    pub const fn active_epoch(&self) -> u64 {
        self.active_epoch
    }

    #[inline]
    pub fn inflight_io_count(&self) -> usize {
        self.inflight_io_len
    }

    #[inline]
    pub fn inflight_dma_count(&self) -> usize {
        self.inflight_dma.len()
    }

    #[inline]
    pub fn inflight_d2h_count(&self) -> usize {
        self.inflight_d2h.len()
    }

    #[inline]
    pub fn faulted_dma_count(&self) -> usize {
        self.faulted_dma
    }

    #[inline]
    pub fn faulted_d2h_count(&self) -> usize {
        self.faulted_d2h
    }

    #[inline]
    pub fn hw_signaled_faulted_dma_count(&self) -> usize {
        self.hw_signaled_faulted_dma
    }

    #[inline]
    pub fn hw_signaled_faulted_d2h_count(&self) -> usize {
        self.hw_signaled_faulted_d2h
    }

    #[inline]
    pub fn unflushed_io_count(&self) -> usize {
        self.unflushed_io
    }

    /// Mark up to `count` oldest unflushed in-flight IO entries as submitted to the kernel.
    pub fn mark_io_flushed(&mut self, count: usize) -> usize {
        let mut marked = 0;
        while marked < count && self.unflushed_head != NONE_SLOT {
            let slot = self.unflushed_head;
            let entry = self.io_slots[slot as usize]
                .as_mut()
                .expect("unflushed FIFO slot must be occupied");
            debug_assert!(!entry.op.flushed);
            let next = entry.next_unflushed;
            entry.op.flushed = true;
            entry.prev_unflushed = NONE_SLOT;
            entry.next_unflushed = NONE_SLOT;
            self.unflushed_head = next;
            if next != NONE_SLOT {
                self.io_slots[next as usize]
                    .as_mut()
                    .expect("next unflushed slot must be occupied")
                    .prev_unflushed = NONE_SLOT;
            } else {
                self.unflushed_tail = NONE_SLOT;
            }
            self.unflushed_io -= 1;
            marked += 1;
        }
        marked
    }

    #[inline]
    pub fn is_io_flushed(&self, op_id: OpId) -> bool {
        self.io_by_id
            .get(op_id)
            .and_then(|slot| self.io_slots[slot as usize].as_ref())
            .is_some_and(|entry| entry.op.flushed)
    }

    #[inline]
    pub fn is_dma_faulted(&self, op_id: OpId) -> bool {
        self.dma_by_id
            .get(op_id)
            .is_some_and(|idx| self.inflight_dma[idx as usize].faulted)
    }

    #[inline]
    pub fn is_d2h_faulted(&self, op_id: OpId) -> bool {
        self.d2h_by_id
            .get(op_id)
            .is_some_and(|idx| self.inflight_d2h[idx as usize].faulted)
    }

    #[inline]
    pub fn bg_io_inflight(&self) -> usize {
        self.bg_io_inflight
    }

    #[inline]
    pub fn dem_io_inflight(&self) -> usize {
        self.dem_io_inflight
    }

    #[inline]
    pub fn bg_dma_inflight(&self) -> usize {
        self.bg_dma_inflight
    }

    #[inline]
    pub fn dem_dma_inflight(&self) -> usize {
        self.dem_dma_inflight
    }

    #[inline]
    pub fn queued_io_count(&self) -> usize {
        self.io_non_bounce_queues
            .iter()
            .map(VecDeque::len)
            .sum::<usize>()
            + self
                .io_bounce_queues
                .iter()
                .map(VecDeque::len)
                .sum::<usize>()
    }

    #[inline]
    pub fn queued_dma_count(&self) -> usize {
        self.dma_queues.iter().map(VecDeque::len).sum()
    }

    #[inline]
    pub fn queued_d2h_count(&self) -> usize {
        self.d2h_queues.iter().map(VecDeque::len).sum()
    }

    #[inline]
    pub fn free_bounce_count(&self) -> usize {
        self.free_bounce_slots.len()
    }

    #[inline]
    pub const fn total_bounce_slots(&self) -> usize {
        self.total_bounce_slots
    }

    #[inline]
    pub fn bounce_in_io(&self) -> usize {
        self.bounce_in_io
    }

    #[inline]
    pub fn bounce_in_qdma(&self) -> usize {
        self.bounce_in_qdma
    }

    #[inline]
    pub fn bounce_in_dma(&self) -> usize {
        self.bounce_in_dma
    }

    #[inline]
    pub fn bg_bounce_in_io(&self) -> usize {
        self.bg_bounce_in_io
    }

    #[inline]
    pub fn bg_bounce_in_qdma(&self) -> usize {
        self.bg_bounce_in_qdma
    }

    #[inline]
    pub fn bg_bounce_in_dma(&self) -> usize {
        self.bg_bounce_in_dma
    }

    /// Total internal bounce slots currently held by background (`Prefetch` / `Warm`) transfers
    /// across in-flight storage reads, queued stage-2 DMAs, and in-flight DMAs.
    #[inline]
    pub fn bg_bounce_held(&self) -> usize {
        self.bg_bounce_in_io + self.bg_bounce_in_qdma + self.bg_bounce_in_dma
    }

    /// Maximum internal bounce slots that background (`Prefetch` / `Warm`) transfers may hold
    /// simultaneously across `inflight_io`, `dma_queues`, and `inflight_dma`.
    ///
    /// Reserves at least one bounce slot for `Demand` transfers (and half of the pool once four or
    /// more slots exist) so background operations retained in `dma_queues` while `Demand` DMAs
    /// suppress background H2D cannot starve `Demand` disk reads.
    #[inline]
    pub const fn max_bg_bounce_slots(&self) -> usize {
        let min_demand_bounce = if self.total_bounce_slots >= 4 {
            self.total_bounce_slots / 2
        } else {
            1
        };
        let reserved_cap = self.total_bounce_slots.saturating_sub(min_demand_bounce);
        if reserved_cap < self.max_bg_io {
            reserved_cap
        } else {
            self.max_bg_io
        }
    }

    /// True only when no storage I/O or Copy Engine DMA is in flight and the channel is idle or stopped.
    #[inline]
    pub fn can_release_memory(&self) -> bool {
        matches!(self.state, ChannelState::Idle | ChannelState::Stopped)
            && self.inflight_io_len == 0
            && self.inflight_dma.is_empty()
            && self.inflight_d2h.is_empty()
    }

    /// Distinguishes queued priority classes and fused bounce ops during bounded model exploration
    /// without widening the TLA+ state projection.
    #[cfg(test)]
    pub(crate) fn queue_shape_key(&self) -> (usize, usize, usize, usize) {
        let q_bg_io = self.io_non_bounce_queues[Priority::Prefetch.index()].len()
            + self.io_non_bounce_queues[Priority::Warm.index()].len()
            + self.io_bounce_queues[Priority::Prefetch.index()].len()
            + self.io_bounce_queues[Priority::Warm.index()].len();
        let q_fused_io = self
            .io_non_bounce_queues
            .iter()
            .flatten()
            .filter(|op| matches!(op, QueuedOp::DiskToDevIo { .. }))
            .count()
            + self
                .io_bounce_queues
                .iter()
                .map(VecDeque::len)
                .sum::<usize>();
        let q_bg_dma = self.dma_queues[Priority::Prefetch.index()].len()
            + self.dma_queues[Priority::Warm.index()].len();
        let q_bg_d2h = self.d2h_queues[Priority::Prefetch.index()].len()
            + self.d2h_queues[Priority::Warm.index()].len();
        (q_bg_io, q_fused_io, q_bg_dma, q_bg_d2h)
    }

    /// Transition `Idle -> Running` (idempotent when already `Running`).
    pub fn start(&mut self) -> Result<(), &'static str> {
        match self.state {
            ChannelState::Idle => {
                self.state = ChannelState::Running;
                Ok(())
            }
            ChannelState::Running => Ok(()),
            ChannelState::Draining => Err("async transfer channel is draining"),
            ChannelState::Stopped => Err("async transfer channel has already been stopped"),
            ChannelState::FailedDrain => Err("async transfer channel failed to drain"),
        }
    }

    /// Record a rejected malformed command without mutating any hardware queue.
    pub fn record_rejected(&mut self) {
        self.rejected_cmds = self.rejected_cmds.saturating_add(1);
    }

    /// Advance the active epoch monotonically and drop every queued background op with
    /// `op.epoch < active_epoch`. `Demand` operations are never dropped by cancellation.
    pub fn advance_epoch(&mut self, min_epoch: u64) -> u64 {
        if min_epoch <= self.active_epoch {
            return 0;
        }
        self.active_epoch = min_epoch;
        let mut dropped = 0u64;
        for prio in [Priority::Prefetch.index(), Priority::Warm.index()] {
            if !self.io_non_bounce_queues[prio].is_empty() {
                let before_nb = self.io_non_bounce_queues[prio].len();
                self.io_non_bounce_queues[prio].retain(|op| op.epoch() >= min_epoch);
                dropped += (before_nb - self.io_non_bounce_queues[prio].len()) as u64;
            }

            if !self.io_bounce_queues[prio].is_empty() {
                let before_b = self.io_bounce_queues[prio].len();
                self.io_bounce_queues[prio].retain(|op| op.epoch() >= min_epoch);
                dropped += (before_b - self.io_bounce_queues[prio].len()) as u64;
            }

            let dma_len = self.dma_queues[prio].len();
            if dma_len > 0 {
                // In-place zero-alloc FIFO compaction preserving exact bounce-slot release order.
                for _ in 0..dma_len {
                    let op = self.dma_queues[prio].pop_front().unwrap();
                    if op.epoch() < min_epoch {
                        if let Some(slot) = op.bounce_slot() {
                            self.free_bounce_slots.push(slot);
                            self.bounce_in_qdma -= 1;
                            self.bg_bounce_in_qdma -= 1;
                        }
                        dropped += 1;
                    } else {
                        self.dma_queues[prio].push_back(op);
                    }
                }
            }

            if !self.d2h_queues[prio].is_empty() {
                let before_d2h = self.d2h_queues[prio].len();
                self.d2h_queues[prio].retain(|op| op.epoch() >= min_epoch);
                dropped += (before_d2h - self.d2h_queues[prio].len()) as u64;
            }
        }
        self.canceled_cmds = self.canceled_cmds.saturating_add(dropped);
        dropped
    }

    /// Admit one already-validated command into the preemptible host priority queues.
    ///
    /// Returns an immediate [`CompletionNotice`] for `CancelEpoch` or for background commands
    /// whose epoch is already strictly older than `active_epoch`.
    pub fn enqueue(&mut self, cmd: ValidatedCommand) -> Option<CompletionNotice> {
        if self.state != ChannelState::Running {
            self.rejected_cmds = self.rejected_cmds.saturating_add(1);
            return None;
        }
        self.submitted_cmds = self.submitted_cmds.saturating_add(1);
        match cmd {
            ValidatedCommand::CancelEpoch {
                min_epoch,
                completion_slot,
                signal_value,
            } => {
                self.advance_epoch(min_epoch);
                self.completed_cmds = self.completed_cmds.saturating_add(1);
                Some(CompletionNotice {
                    op_id: 0,
                    completion_slot,
                    signal_value,
                    error: ErrorCode::Ok,
                    bytes_disk_to_host: 0,
                    bytes_host_to_dev: 0,
                    bytes_disk_to_dev: 0,
                })
            }
            ValidatedCommand::DiskToHost {
                priority,
                extent,
                host_offset,
                epoch,
                completion_slot,
                signal_value,
            } => {
                if priority.is_background() && epoch < self.active_epoch {
                    self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                    return None;
                }
                let op_id = self.next_op_id;
                self.next_op_id = self.next_op_id.wrapping_add(1).max(1);
                self.io_non_bounce_queues[priority.index()].push_back(QueuedOp::DiskToHost {
                    op_id,
                    priority,
                    extent,
                    host_offset,
                    epoch,
                    completion_slot,
                    signal_value,
                });
                None
            }
            ValidatedCommand::HostToDev {
                priority,
                host_offset,
                device_offset,
                nbytes,
                epoch,
                completion_slot,
                signal_value,
            } => {
                if priority.is_background() && epoch < self.active_epoch {
                    self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                    return None;
                }
                let op_id = self.next_op_id;
                self.next_op_id = self.next_op_id.wrapping_add(1).max(1);
                self.dma_queues[priority.index()].push_back(QueuedOp::HostToDev {
                    op_id,
                    priority,
                    host_offset,
                    device_offset,
                    nbytes,
                    epoch,
                    completion_slot,
                    signal_value,
                    bounce_slot: None,
                    from_disk: false,
                });
                None
            }
            ValidatedCommand::DiskToDev {
                priority,
                extent,
                host_offset,
                device_offset,
                epoch,
                completion_slot,
                signal_value,
            } => {
                if priority.is_background() && epoch < self.active_epoch {
                    self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                    return None;
                }
                let op_id = self.next_op_id;
                self.next_op_id = self.next_op_id.wrapping_add(1).max(1);
                let queue = if host_offset.is_none() {
                    &mut self.io_bounce_queues[priority.index()]
                } else {
                    &mut self.io_non_bounce_queues[priority.index()]
                };
                queue.push_back(QueuedOp::DiskToDevIo {
                    op_id,
                    priority,
                    extent,
                    host_offset,
                    device_offset,
                    epoch,
                    completion_slot,
                    signal_value,
                });
                None
            }
            ValidatedCommand::DevToHost {
                priority,
                host_offset,
                device_offset,
                nbytes,
                epoch,
                completion_slot,
                signal_value,
            } => {
                if priority.is_background() && epoch < self.active_epoch {
                    self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                    return None;
                }
                let op_id = self.next_op_id;
                self.next_op_id = self.next_op_id.wrapping_add(1).max(1);
                self.d2h_queues[priority.index()].push_back(QueuedOp::DevToHost {
                    op_id,
                    priority,
                    host_offset,
                    device_offset,
                    nbytes,
                    epoch,
                    completion_slot,
                    signal_value,
                });
                None
            }
        }
    }

    /// Pop the highest-priority eligible storage read allowed by total, background IO, and
    /// background bounce-slot residency caps.
    ///
    /// Non-bounce operations (`DiskToHost` and caller-staged `DiskToDev`) bypass bounce-blocked
    /// `DiskToDev` entries in the same priority queue rather than stalling behind them.
    pub fn pop_next_io(&mut self) -> Option<InflightIo> {
        if self.state != ChannelState::Running
            || self.inflight_io_len >= self.max_total_io
            || self.queued_io_count() == 0
        {
            return None;
        }
        let bg_used = self.bg_io_inflight;
        let dem_active = self.dem_io_inflight > 0;
        let bg_bounce_used = self.bg_bounce_held();
        let max_bg_bounce = self.max_bg_bounce_slots();
        for prio in [Priority::Demand, Priority::Prefetch, Priority::Warm] {
            if prio.is_background() && (dem_active || bg_used >= self.max_bg_io) {
                continue;
            }
            let bounce_allowed = !self.free_bounce_slots.is_empty()
                && (!prio.is_background() || bg_bounce_used < max_bg_bounce);
            let p = prio.index();
            if prio.is_background() {
                while self.io_non_bounce_queues[p]
                    .front()
                    .is_some_and(|op| op.epoch() < self.active_epoch)
                {
                    self.io_non_bounce_queues[p].pop_front();
                    self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                }
                if bounce_allowed {
                    while self.io_bounce_queues[p]
                        .front()
                        .is_some_and(|op| op.epoch() < self.active_epoch)
                    {
                        self.io_bounce_queues[p].pop_front();
                        self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                    }
                }
            }
            let (op, needs_bounce) = if bounce_allowed {
                match (
                    self.io_non_bounce_queues[p].front(),
                    self.io_bounce_queues[p].front(),
                ) {
                    (Some(nb), Some(b)) => {
                        if b.op_id() < nb.op_id() {
                            (self.io_bounce_queues[p].pop_front().unwrap(), true)
                        } else {
                            (self.io_non_bounce_queues[p].pop_front().unwrap(), false)
                        }
                    }
                    (Some(_), None) => (self.io_non_bounce_queues[p].pop_front().unwrap(), false),
                    (None, Some(_)) => (self.io_bounce_queues[p].pop_front().unwrap(), true),
                    (None, None) => continue,
                }
            } else if let Some(op) = self.io_non_bounce_queues[p].pop_front() {
                (op, false)
            } else {
                continue;
            };
            let bounce_slot = if needs_bounce {
                self.free_bounce_slots.pop()
            } else {
                None
            };
            let inflight = match op {
                QueuedOp::DiskToHost {
                    op_id,
                    priority,
                    extent,
                    host_offset,
                    epoch,
                    completion_slot,
                    signal_value,
                } => InflightIo {
                    op_id,
                    priority,
                    extent,
                    host_offset: Some(host_offset),
                    bounce_slot: None,
                    device_offset: None,
                    epoch,
                    completion_slot,
                    signal_value,
                    flushed: false,
                },
                QueuedOp::DiskToDevIo {
                    op_id,
                    priority,
                    extent,
                    host_offset,
                    device_offset,
                    epoch,
                    completion_slot,
                    signal_value,
                } => InflightIo {
                    op_id,
                    priority,
                    extent,
                    host_offset,
                    bounce_slot,
                    device_offset: Some(device_offset),
                    epoch,
                    completion_slot,
                    signal_value,
                    flushed: false,
                },
                QueuedOp::HostToDev { .. } | QueuedOp::DevToHost { .. } => unreachable!(),
            };
            let slot = if let Some(reused) = self.io_free_slots.pop() {
                reused
            } else {
                let idx = u32::try_from(self.io_slots.len())
                    .expect("in-flight IO slot capacity fits in u32");
                assert_ne!(idx, NONE_SLOT, "in-flight IO slot capacity exhausted");
                self.io_slots.push(None);
                idx
            };
            let prev_tail = self.unflushed_tail;
            self.io_slots[slot as usize] = Some(IoSlotEntry {
                op: inflight,
                prev_unflushed: prev_tail,
                next_unflushed: NONE_SLOT,
            });
            if prev_tail != NONE_SLOT {
                self.io_slots[prev_tail as usize]
                    .as_mut()
                    .expect("unflushed tail slot must be occupied")
                    .next_unflushed = slot;
            } else {
                self.unflushed_head = slot;
            }
            self.unflushed_tail = slot;
            self.io_by_id.insert(inflight.op_id, slot);
            self.inflight_io_len += 1;
            self.unflushed_io += 1;
            if inflight.priority.is_background() {
                self.bg_io_inflight += 1;
                if inflight.bounce_slot.is_some() {
                    self.bounce_in_io += 1;
                    self.bg_bounce_in_io += 1;
                }
            } else {
                self.dem_io_inflight += 1;
                if inflight.bounce_slot.is_some() {
                    self.bounce_in_io += 1;
                }
            }
            return Some(inflight);
        }
        None
    }

    /// Record completion of an in-flight storage read.
    ///
    /// A successful fused `DiskToDev` read transitions into `dma_queues` while still `Running`
    /// (unless canceled by `active_epoch` as a background op); during `Draining`, fused stage 2
    /// is skipped and any bounce slot is returned so drain always terminates.
    pub fn complete_io(&mut self, op_id: OpId, ok: bool) -> Option<CompletionNotice> {
        // Single-probe lookup + conditional removal: an unflushed SQE cannot succeed in hardware
        // until flushed, while failures (`!ok`) remove immediately regardless of flush state.
        let io_slots = &self.io_slots;
        let slot = self.io_by_id.remove_if(op_id, |slot| {
            !ok || io_slots[slot as usize]
                .as_ref()
                .expect("indexed IO slot must be occupied")
                .op
                .flushed
        })?;
        // Preserve submission order matching the kernel io_uring SQ FIFO via O(1) intrusive unlink
        // so `mark_io_flushed` always marks the oldest unsubmitted reads.
        let entry = self.io_slots[slot as usize]
            .take()
            .expect("indexed IO slot must be occupied");
        self.io_free_slots.push(slot);
        self.inflight_io_len -= 1;
        if !entry.op.flushed {
            let prev = entry.prev_unflushed;
            let next = entry.next_unflushed;
            if prev != NONE_SLOT {
                self.io_slots[prev as usize]
                    .as_mut()
                    .expect("prev unflushed slot must be occupied")
                    .next_unflushed = next;
            } else {
                self.unflushed_head = next;
            }
            if next != NONE_SLOT {
                self.io_slots[next as usize]
                    .as_mut()
                    .expect("next unflushed slot must be occupied")
                    .prev_unflushed = prev;
            } else {
                self.unflushed_tail = prev;
            }
            self.unflushed_io -= 1;
        }
        let op = entry.op;
        if op.priority.is_background() {
            self.bg_io_inflight -= 1;
            if op.bounce_slot.is_some() {
                self.bounce_in_io -= 1;
                self.bg_bounce_in_io -= 1;
            }
        } else {
            self.dem_io_inflight -= 1;
            if op.bounce_slot.is_some() {
                self.bounce_in_io -= 1;
            }
        }

        if let Some(device_offset) = op.device_offset {
            let stale_bg = op.priority.is_background() && op.epoch < self.active_epoch;
            if ok && self.state == ChannelState::Running && !stale_bg {
                if op.bounce_slot.is_some() {
                    self.bounce_in_qdma += 1;
                    if op.priority.is_background() {
                        self.bg_bounce_in_qdma += 1;
                    }
                }
                self.dma_queues[op.priority.index()].push_back(QueuedOp::HostToDev {
                    op_id: op.op_id,
                    priority: op.priority,
                    host_offset: op.host_offset.unwrap_or(0),
                    device_offset,
                    nbytes: op.extent.nbytes,
                    epoch: op.epoch,
                    completion_slot: op.completion_slot,
                    signal_value: op.signal_value,
                    bounce_slot: op.bounce_slot,
                    from_disk: true,
                });
                return None;
            }
            if let Some(slot) = op.bounce_slot {
                self.free_bounce_slots.push(slot);
            }
            if !ok {
                self.completed_cmds = self.completed_cmds.saturating_add(1);
                return Some(CompletionNotice {
                    op_id: op.op_id,
                    completion_slot: op.completion_slot,
                    signal_value: completion_error_sentinel(ErrorCode::IoFailure),
                    error: ErrorCode::IoFailure,
                    bytes_disk_to_host: 0,
                    bytes_host_to_dev: 0,
                    bytes_disk_to_dev: 0,
                });
            }
            self.canceled_cmds = self.canceled_cmds.saturating_add(1);
            return None;
        }

        self.completed_cmds = self.completed_cmds.saturating_add(1);
        Some(CompletionNotice {
            op_id: op.op_id,
            completion_slot: op.completion_slot,
            signal_value: if ok {
                op.signal_value
            } else {
                completion_error_sentinel(ErrorCode::IoFailure)
            },
            error: if ok {
                ErrorCode::Ok
            } else {
                ErrorCode::IoFailure
            },
            bytes_disk_to_host: if ok { op.extent.nbytes } else { 0 },
            bytes_host_to_dev: 0,
            bytes_disk_to_dev: 0,
        })
    }

    /// Pop the highest-priority eligible H2D DMA allowed by total and background DMA caps.
    pub fn pop_next_dma(&mut self) -> Option<InflightDma> {
        if self.state != ChannelState::Running || self.inflight_dma.len() >= self.max_total_dma {
            return None;
        }
        let bg_used = self.bg_dma_inflight;
        let dem_active = self.dem_dma_inflight > 0;
        for prio in [Priority::Demand, Priority::Prefetch, Priority::Warm] {
            if prio.is_background() && (dem_active || bg_used >= self.max_bg_dma) {
                continue;
            }
            let queue = &mut self.dma_queues[prio.index()];
            while let Some(op) = queue.pop_front() {
                if op.bounce_slot().is_some() {
                    self.bounce_in_qdma -= 1;
                    if prio.is_background() {
                        self.bg_bounce_in_qdma -= 1;
                    }
                }
                if prio.is_background() && op.epoch() < self.active_epoch {
                    if let Some(slot) = op.bounce_slot() {
                        self.free_bounce_slots.push(slot);
                    }
                    self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                    continue;
                }
                let QueuedOp::HostToDev {
                    op_id,
                    priority,
                    host_offset,
                    device_offset,
                    nbytes,
                    epoch,
                    completion_slot,
                    signal_value,
                    bounce_slot,
                    from_disk,
                } = op
                else {
                    unreachable!();
                };
                let inflight = InflightDma {
                    op_id,
                    priority,
                    host_offset: if bounce_slot.is_some() {
                        None
                    } else {
                        Some(host_offset)
                    },
                    bounce_slot,
                    device_offset,
                    nbytes,
                    epoch,
                    completion_slot,
                    signal_value,
                    from_disk,
                    faulted: false,
                    hardware_signaled: false,
                };
                let idx = u32::try_from(self.inflight_dma.len())
                    .expect("in-flight DMA count fits in u32");
                self.inflight_dma.push(inflight);
                self.dma_by_id.insert(op_id, idx);
                if priority.is_background() {
                    self.bg_dma_inflight += 1;
                    if bounce_slot.is_some() {
                        self.bounce_in_dma += 1;
                        self.bg_bounce_in_dma += 1;
                    }
                } else {
                    self.dem_dma_inflight += 1;
                    if bounce_slot.is_some() {
                        self.bounce_in_dma += 1;
                    }
                }
                return Some(inflight);
            }
        }
        None
    }

    /// Record a post-enqueue CUDA failure on an in-flight Copy Engine DMA while retaining its
    /// in-flight reservation and any owned bounce slot until hardware drain is confirmed.
    ///
    /// When `hardware_signaled` is `true`, `cuStreamWriteValue64_v2` was already enqueued on
    /// `copy_stream` with the caller's success cookie before the fault, so the returned notice
    /// suppresses `completion_slot` (`None`) to prevent overwriting a completed or reused
    /// completion slot with an error sentinel while still reporting `ErrorCode::CudaFailure`.
    /// Returns `None` if `op_id` is unknown or already faulted.
    pub fn mark_dma_faulted(
        &mut self,
        op_id: OpId,
        hardware_signaled: bool,
    ) -> Option<CompletionNotice> {
        if !matches!(self.state, ChannelState::Running | ChannelState::Draining) {
            return None;
        }
        let pos = self.dma_by_id.get(op_id)? as usize;
        let op = &mut self.inflight_dma[pos];
        if op.faulted {
            return None;
        }
        op.faulted = true;
        op.hardware_signaled = hardware_signaled;
        self.faulted_dma += 1;
        if hardware_signaled {
            self.hw_signaled_faulted_dma += 1;
        }
        let completion_slot = if hardware_signaled {
            None
        } else {
            op.completion_slot
        };
        self.completed_cmds = self.completed_cmds.saturating_add(1);
        Some(CompletionNotice {
            op_id,
            completion_slot,
            signal_value: completion_error_sentinel(ErrorCode::CudaFailure),
            error: ErrorCode::CudaFailure,
            bytes_disk_to_host: 0,
            bytes_host_to_dev: 0,
            bytes_disk_to_dev: 0,
        })
    }

    /// Record completion of an in-flight Copy Engine DMA transfer after hardware confirms finish
    /// (or immediately when `cuMemcpyHtoDAsync` itself rejected submission).
    ///
    /// If `op_id` was already recorded via [`Self::mark_dma_faulted`], removes it and returns its
    /// bounce slot without emitting a second completion notice or crediting transferred bytes.
    pub fn complete_dma(&mut self, op_id: OpId, ok: bool) -> Option<CompletionNotice> {
        let pos = self.dma_by_id.remove(op_id)? as usize;
        let op = self.inflight_dma.swap_remove(pos);
        if pos < self.inflight_dma.len() {
            let moved_id = self.inflight_dma[pos].op_id;
            self.dma_by_id.update(moved_id, pos as u32);
        }
        if op.priority.is_background() {
            self.bg_dma_inflight -= 1;
            if op.bounce_slot.is_some() {
                self.bounce_in_dma -= 1;
                self.bg_bounce_in_dma -= 1;
            }
        } else {
            self.dem_dma_inflight -= 1;
            if op.bounce_slot.is_some() {
                self.bounce_in_dma -= 1;
            }
        }
        if op.faulted {
            self.faulted_dma -= 1;
            if op.hardware_signaled {
                self.hw_signaled_faulted_dma -= 1;
            }
        }
        if let Some(slot) = op.bounce_slot {
            self.free_bounce_slots.push(slot);
        }
        if op.faulted {
            return None;
        }
        self.completed_cmds = self.completed_cmds.saturating_add(1);
        Some(CompletionNotice {
            op_id: op.op_id,
            completion_slot: op.completion_slot,
            signal_value: if ok {
                op.signal_value
            } else {
                completion_error_sentinel(ErrorCode::CudaFailure)
            },
            error: if ok {
                ErrorCode::Ok
            } else {
                ErrorCode::CudaFailure
            },
            bytes_disk_to_host: 0,
            bytes_host_to_dev: if ok && !op.from_disk { op.nbytes } else { 0 },
            bytes_disk_to_dev: if ok && op.from_disk { op.nbytes } else { 0 },
        })
    }

    /// Pop the highest-priority eligible D2H DMA allowed by the D2H concurrency cap.
    ///
    /// Background D2H transfers yield while any `Demand` H2D DMA is active so eviction copies
    /// never compete with latency-critical H2D demand loads.
    pub fn pop_next_d2h(&mut self) -> Option<InflightD2h> {
        if self.state != ChannelState::Running || self.inflight_d2h.len() >= self.max_d2h {
            return None;
        }
        let dem_dma_active = self.dem_dma_inflight > 0;
        for prio in [Priority::Demand, Priority::Prefetch, Priority::Warm] {
            if prio.is_background() && dem_dma_active {
                continue;
            }
            let queue = &mut self.d2h_queues[prio.index()];
            while let Some(op) = queue.pop_front() {
                if prio.is_background() && op.epoch() < self.active_epoch {
                    self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                    continue;
                }
                let QueuedOp::DevToHost {
                    op_id,
                    priority,
                    host_offset,
                    device_offset,
                    nbytes,
                    epoch,
                    completion_slot,
                    signal_value,
                } = op
                else {
                    unreachable!();
                };
                let inflight = InflightD2h {
                    op_id,
                    priority,
                    host_offset,
                    device_offset,
                    nbytes,
                    epoch,
                    completion_slot,
                    signal_value,
                    faulted: false,
                    hardware_signaled: false,
                };
                let idx = u32::try_from(self.inflight_d2h.len())
                    .expect("in-flight D2H count fits in u32");
                self.inflight_d2h.push(inflight);
                self.d2h_by_id.insert(op_id, idx);
                return Some(inflight);
            }
        }
        None
    }

    /// Record a post-enqueue CUDA failure on an in-flight D2H DMA while retaining its
    /// in-flight reservation until `d2h_stream` confirms drain.
    pub fn mark_d2h_faulted(
        &mut self,
        op_id: OpId,
        hardware_signaled: bool,
    ) -> Option<CompletionNotice> {
        if !matches!(self.state, ChannelState::Running | ChannelState::Draining) {
            return None;
        }
        let pos = self.d2h_by_id.get(op_id)? as usize;
        let op = &mut self.inflight_d2h[pos];
        if op.faulted {
            return None;
        }
        op.faulted = true;
        op.hardware_signaled = hardware_signaled;
        self.faulted_d2h += 1;
        if hardware_signaled {
            self.hw_signaled_faulted_d2h += 1;
        }
        let completion_slot = if hardware_signaled {
            None
        } else {
            op.completion_slot
        };
        self.completed_cmds = self.completed_cmds.saturating_add(1);
        Some(CompletionNotice {
            op_id,
            completion_slot,
            signal_value: completion_error_sentinel(ErrorCode::CudaFailure),
            error: ErrorCode::CudaFailure,
            bytes_disk_to_host: 0,
            bytes_host_to_dev: 0,
            bytes_disk_to_dev: 0,
        })
    }

    /// Record completion of an in-flight D2H Copy Engine transfer.
    pub fn complete_d2h(&mut self, op_id: OpId, ok: bool) -> Option<CompletionNotice> {
        let pos = self.d2h_by_id.remove(op_id)? as usize;
        let op = self.inflight_d2h.swap_remove(pos);
        if pos < self.inflight_d2h.len() {
            let moved_id = self.inflight_d2h[pos].op_id;
            self.d2h_by_id.update(moved_id, pos as u32);
        }
        if op.faulted {
            self.faulted_d2h -= 1;
            if op.hardware_signaled {
                self.hw_signaled_faulted_d2h -= 1;
            }
            return None;
        }
        self.completed_cmds = self.completed_cmds.saturating_add(1);
        Some(CompletionNotice {
            op_id: op.op_id,
            completion_slot: op.completion_slot,
            signal_value: if ok {
                op.signal_value
            } else {
                completion_error_sentinel(ErrorCode::CudaFailure)
            },
            error: if ok {
                ErrorCode::Ok
            } else {
                ErrorCode::CudaFailure
            },
            bytes_disk_to_host: 0,
            bytes_host_to_dev: 0,
            bytes_disk_to_dev: 0,
        })
    }

    /// Begin shutdown drain: transition `Running -> Draining` and drop all unstarted queued ops.
    ///
    /// Transitions `Idle -> Stopped` immediately. Returns `Err` if already `FailedDrain`.
    pub fn begin_drain(&mut self) -> Result<ChannelState, &'static str> {
        match self.state {
            ChannelState::Idle => {
                self.state = ChannelState::Stopped;
                Ok(self.state)
            }
            ChannelState::Running => {
                self.state = ChannelState::Draining;
                let mut dropped = 0u64;
                for q in &mut self.io_non_bounce_queues {
                    dropped += q.len() as u64;
                    q.clear();
                }
                for q in &mut self.io_bounce_queues {
                    dropped += q.len() as u64;
                    q.clear();
                }
                for q in &mut self.dma_queues {
                    while let Some(op) = q.pop_front() {
                        if let Some(slot) = op.bounce_slot() {
                            self.free_bounce_slots.push(slot);
                        }
                        dropped += 1;
                    }
                }
                self.bounce_in_qdma = 0;
                self.bg_bounce_in_qdma = 0;
                for q in &mut self.d2h_queues {
                    dropped += q.len() as u64;
                    q.clear();
                }
                self.canceled_cmds = self.canceled_cmds.saturating_add(dropped);
                Ok(self.state)
            }
            ChannelState::Draining => Ok(self.state),
            ChannelState::Stopped => Ok(self.state),
            ChannelState::FailedDrain => Err("async transfer channel failed to drain"),
        }
    }

    /// Finalize drain after storage and CUDA stream drain attempts complete.
    ///
    /// Enters `Stopped` only if every in-flight IO and DMA finished and `stream_drained` is true;
    /// otherwise transitions to `FailedDrain` so callers retain backing memory until process exit.
    pub fn finish_drain(&mut self, stream_drained: bool) -> Result<(), &'static str> {
        match self.state {
            ChannelState::Stopped => Ok(()),
            ChannelState::Draining => {
                if stream_drained
                    && self.inflight_io_len == 0
                    && self.inflight_dma.is_empty()
                    && self.inflight_d2h.is_empty()
                {
                    self.state = ChannelState::Stopped;
                    Ok(())
                } else {
                    self.state = ChannelState::FailedDrain;
                    Err("async transfer channel failed to confirm hardware drain")
                }
            }
            ChannelState::Idle => {
                self.state = ChannelState::Stopped;
                Ok(())
            }
            ChannelState::Running => Err("cannot finish drain before begin_drain"),
            ChannelState::FailedDrain => Err("async transfer channel failed to drain"),
        }
    }

    /// Finalize a resumable pause after storage and CUDA stream drain attempts complete.
    ///
    /// Returns to `Idle` only if every in-flight IO and DMA finished and `stream_drained` is true;
    /// otherwise transitions to `FailedDrain` so callers retain backing memory until process exit.
    pub fn finish_pause(&mut self, stream_drained: bool) -> Result<(), &'static str> {
        match self.state {
            ChannelState::Idle => Ok(()),
            ChannelState::Draining => {
                if stream_drained
                    && self.inflight_io_len == 0
                    && self.inflight_dma.is_empty()
                    && self.inflight_d2h.is_empty()
                {
                    self.state = ChannelState::Idle;
                    Ok(())
                } else {
                    self.state = ChannelState::FailedDrain;
                    Err("async transfer channel failed to confirm hardware drain")
                }
            }
            ChannelState::Running => Err("cannot finish pause before begin_drain"),
            ChannelState::Stopped => Err("async transfer channel has already been stopped"),
            ChannelState::FailedDrain => Err("async transfer channel failed to drain"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ext(nbytes: u64) -> ExtentEntry {
        ExtentEntry {
            file_index: 0,
            offset: 4096,
            nbytes,
        }
    }

    #[test]
    fn demand_preempts_background_and_survives_cancel_epoch() {
        let mut sched = TransferScheduler::new(4, 1, 4, 1, 2);
        sched.start().unwrap();
        // Queue two warm/prefetch DMAs and one demand DMA in epoch 1.
        sched.enqueue(ValidatedCommand::HostToDev {
            priority: Priority::Warm,
            host_offset: 0,
            device_offset: 0,
            nbytes: 4096,
            epoch: 1,
            completion_slot: Some(0),
            signal_value: 1,
        });
        sched.enqueue(ValidatedCommand::HostToDev {
            priority: Priority::Prefetch,
            host_offset: 4096,
            device_offset: 4096,
            nbytes: 4096,
            epoch: 1,
            completion_slot: Some(1),
            signal_value: 2,
        });
        sched.enqueue(ValidatedCommand::HostToDev {
            priority: Priority::Demand,
            host_offset: 8192,
            device_offset: 8192,
            nbytes: 4096,
            epoch: 1,
            completion_slot: Some(2),
            signal_value: 3,
        });
        // Cancel epoch 2 drops Warm and Prefetch, leaving Demand intact.
        let notice = sched
            .enqueue(ValidatedCommand::CancelEpoch {
                min_epoch: 2,
                completion_slot: Some(3),
                signal_value: 99,
            })
            .unwrap();
        assert_eq!(notice.signal_value, 99);
        assert_eq!(sched.canceled_cmds, 2);
        assert_eq!(sched.queued_dma_count(), 1);
        let op = sched.pop_next_dma().unwrap();
        assert_eq!(op.priority, Priority::Demand);
        assert_eq!(op.signal_value, 3);
        assert!(sched.pop_next_dma().is_none());
    }

    #[test]
    fn background_depth_is_capped_while_demand_dispatches_immediately() {
        let mut sched = TransferScheduler::new(4, 1, 4, 1, 2);
        sched.start().unwrap();
        for i in 0..3u64 {
            sched.enqueue(ValidatedCommand::HostToDev {
                priority: Priority::Prefetch,
                host_offset: i * 4096,
                device_offset: i * 4096,
                nbytes: 4096,
                epoch: 5,
                completion_slot: Some(i as u32),
                signal_value: i + 1,
            });
        }
        // Only one background DMA may enter hardware (max_bg_dma = 1).
        let bg = sched.pop_next_dma().unwrap();
        assert_eq!(bg.priority, Priority::Prefetch);
        assert!(sched.pop_next_dma().is_none());
        // A newly arriving Demand op jumps ahead immediately despite bg_used == max_bg_dma.
        sched.enqueue(ValidatedCommand::HostToDev {
            priority: Priority::Demand,
            host_offset: 0,
            device_offset: 0,
            nbytes: 4096,
            epoch: 5,
            completion_slot: Some(7),
            signal_value: 77,
        });
        let dem = sched.pop_next_dma().unwrap();
        assert_eq!(dem.priority, Priority::Demand);
        assert_eq!(dem.signal_value, 77);
    }

    #[test]
    fn fused_disk_to_dev_preserves_bounce_slot_across_drain_and_completion() {
        let mut sched = TransferScheduler::new(2, 1, 2, 1, 1);
        sched.start().unwrap();
        sched.enqueue(ValidatedCommand::DiskToDev {
            priority: Priority::Demand,
            extent: ext(8192),
            host_offset: None,
            device_offset: 0,
            epoch: 1,
            completion_slot: Some(0),
            signal_value: 55,
        });
        let io = sched.pop_next_io().unwrap();
        assert_eq!(io.bounce_slot, Some(0));
        assert_eq!(sched.free_bounce_count(), 0);
        assert_eq!(sched.unflushed_io_count(), 1);
        // An unflushed SQE cannot succeed in hardware until flushed.
        assert!(sched.complete_io(io.op_id, true).is_none());
        assert_eq!(sched.inflight_io_count(), 1);
        assert_eq!(sched.mark_io_flushed(1), 1);
        assert_eq!(sched.unflushed_io_count(), 0);
        // Completing IO queues stage-2 DMA keeping bounce_slot=0.
        assert!(sched.complete_io(io.op_id, true).is_none());
        let dma = sched.pop_next_dma().unwrap();
        assert_eq!(dma.bounce_slot, Some(0));
        assert!(dma.from_disk);
        // Cannot release memory while DMA is in flight.
        assert!(!sched.can_release_memory());
        let notice = sched.complete_dma(dma.op_id, true).unwrap();
        assert_eq!(notice.bytes_disk_to_dev, 8192);
        assert_eq!(sched.free_bounce_count(), 1);
        sched.begin_drain().unwrap();
        sched.finish_drain(true).unwrap();
        assert!(sched.can_release_memory());
    }

    #[test]
    fn failed_drain_never_permits_memory_release() {
        let mut sched = TransferScheduler::new(2, 1, 2, 1, 1);
        sched.start().unwrap();
        sched.enqueue(ValidatedCommand::DiskToHost {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: 0,
            epoch: 1,
            completion_slot: None,
            signal_value: 0,
        });
        let _io = sched.pop_next_io().unwrap();
        sched.begin_drain().unwrap();
        assert!(sched.finish_drain(true).is_err());
        assert_eq!(sched.state(), ChannelState::FailedDrain);
        assert!(!sched.can_release_memory());
    }

    #[test]
    fn failed_transfers_signal_error_sentinel_instead_of_success_value() {
        let mut sched = TransferScheduler::new(2, 1, 2, 1, 1);
        sched.start().unwrap();
        // DiskToHost failure emits IoFailure sentinel, not requested cookie 101.
        sched.enqueue(ValidatedCommand::DiskToHost {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: 0,
            epoch: 1,
            completion_slot: Some(0),
            signal_value: 101,
        });
        let io = sched.pop_next_io().unwrap();
        let notice = sched.complete_io(io.op_id, false).unwrap();
        assert_eq!(notice.error, ErrorCode::IoFailure);
        assert_eq!(
            notice.signal_value,
            completion_error_sentinel(ErrorCode::IoFailure)
        );
        assert_ne!(notice.signal_value, 101);

        // Fused DiskToDev IO failure frees bounce slot and emits IoFailure sentinel.
        sched.enqueue(ValidatedCommand::DiskToDev {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: None,
            device_offset: 0,
            epoch: 1,
            completion_slot: Some(1),
            signal_value: 202,
        });
        let io2 = sched.pop_next_io().unwrap();
        let notice2 = sched.complete_io(io2.op_id, false).unwrap();
        assert_eq!(notice2.error, ErrorCode::IoFailure);
        assert_eq!(
            notice2.signal_value,
            completion_error_sentinel(ErrorCode::IoFailure)
        );
        assert_eq!(sched.free_bounce_count(), 1);

        // HostToDev failure emits CudaFailure sentinel, not requested cookie 303.
        sched.enqueue(ValidatedCommand::HostToDev {
            priority: Priority::Demand,
            host_offset: 0,
            device_offset: 0,
            nbytes: 4096,
            epoch: 1,
            completion_slot: Some(2),
            signal_value: 303,
        });
        let dma = sched.pop_next_dma().unwrap();
        let notice3 = sched.complete_dma(dma.op_id, false).unwrap();
        assert_eq!(notice3.error, ErrorCode::CudaFailure);
        assert_eq!(
            notice3.signal_value,
            completion_error_sentinel(ErrorCode::CudaFailure)
        );
        assert_ne!(notice3.signal_value, 303);
    }

    #[test]
    fn faulted_dma_retains_bounce_slot_and_blocks_drain_until_hardware_finishes() {
        let mut sched = TransferScheduler::new(2, 1, 2, 1, 1);
        sched.start().unwrap();
        sched.enqueue(ValidatedCommand::DiskToDev {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: None,
            device_offset: 0,
            epoch: 1,
            completion_slot: Some(0),
            signal_value: 404,
        });
        let io = sched.pop_next_io().unwrap();
        assert_eq!(sched.mark_io_flushed(1), 1);
        assert!(sched.complete_io(io.op_id, true).is_none());
        let dma = sched.pop_next_dma().unwrap();
        assert_eq!(dma.bounce_slot, Some(0));
        assert_eq!(sched.free_bounce_count(), 0);

        // Partial submission failure retains bounce slot and inflight DMA count.
        let notice = sched.mark_dma_faulted(dma.op_id, false).unwrap();
        assert_eq!(notice.error, ErrorCode::CudaFailure);
        assert_eq!(notice.completion_slot, Some(0));
        assert_eq!(
            notice.signal_value,
            completion_error_sentinel(ErrorCode::CudaFailure)
        );
        assert_eq!(sched.inflight_dma_count(), 1);
        assert_eq!(sched.faulted_dma_count(), 1);
        assert_eq!(sched.hw_signaled_faulted_dma_count(), 0);
        assert_eq!(sched.free_bounce_count(), 0);
        assert_eq!(sched.bounce_in_dma(), 1);
        assert!(!sched.can_release_memory());
        // Marking a second time is a no-op.
        assert!(sched.mark_dma_faulted(dma.op_id, false).is_none());
        assert_eq!(sched.completed_cmds, 1);

        // Drain without completing hardware DMA fails into FailedDrain and retains memory.
        let mut unconfirmed = sched.clone();
        unconfirmed.begin_drain().unwrap();
        assert!(unconfirmed.finish_drain(true).is_err());
        assert_eq!(unconfirmed.state(), ChannelState::FailedDrain);
        assert!(!unconfirmed.can_release_memory());

        // Completing after hardware drain reclaims the bounce slot without emitting a second notice.
        assert!(sched.complete_dma(dma.op_id, true).is_none());
        assert_eq!(sched.inflight_dma_count(), 0);
        assert_eq!(sched.faulted_dma_count(), 0);
        assert_eq!(sched.free_bounce_count(), 1);
        assert_eq!(sched.completed_cmds, 1);
        sched.begin_drain().unwrap();
        sched.finish_drain(true).unwrap();
        assert!(sched.can_release_memory());
    }

    #[test]
    fn hardware_signaled_faulted_dma_suppresses_completion_slot_sentinel() {
        let mut sched = TransferScheduler::new(2, 1, 2, 1, 1);
        sched.start().unwrap();
        sched.enqueue(ValidatedCommand::HostToDev {
            priority: Priority::Demand,
            host_offset: 0,
            device_offset: 0,
            nbytes: 4096,
            epoch: 1,
            completion_slot: Some(5),
            signal_value: 777,
        });
        let dma = sched.pop_next_dma().unwrap();
        let notice = sched.mark_dma_faulted(dma.op_id, true).unwrap();
        assert_eq!(notice.error, ErrorCode::CudaFailure);
        assert_eq!(
            notice.completion_slot, None,
            "hardware-signaled faulted DMA must not overwrite live/reused completion slot"
        );
        assert_eq!(sched.hw_signaled_faulted_dma_count(), 1);
        assert!(sched.complete_dma(dma.op_id, true).is_none());
        assert_eq!(sched.hw_signaled_faulted_dma_count(), 0);
    }

    #[test]
    fn partial_flush_preserves_sq_fifo_order_across_completions() {
        let mut sched = TransferScheduler::new(4, 2, 2, 1, 1);
        sched.start().unwrap();
        for (slot, sig) in [(0, 101), (1, 202), (2, 303)] {
            sched.enqueue(ValidatedCommand::DiskToHost {
                priority: Priority::Demand,
                extent: ext(4096),
                host_offset: u64::from(slot) * 4096,
                epoch: 1,
                completion_slot: Some(slot),
                signal_value: sig,
            });
        }
        let op_a = sched.pop_next_io().unwrap();
        let op_b = sched.pop_next_io().unwrap();
        let op_c = sched.pop_next_io().unwrap();
        assert_eq!(sched.unflushed_io_count(), 3);

        // Partial flush submits only A.
        assert_eq!(sched.mark_io_flushed(1), 1);
        assert!(sched.is_io_flushed(op_a.op_id));
        assert!(!sched.is_io_flushed(op_b.op_id));
        assert!(!sched.is_io_flushed(op_c.op_id));

        // Completing A removes index 0 without swapping C ahead of B.
        let notice_a = sched.complete_io(op_a.op_id, true).unwrap();
        assert_eq!(notice_a.error, ErrorCode::Ok);
        assert_eq!(notice_a.signal_value, 101);

        // Next partial flush submits B (oldest remaining SQE), not C.
        assert_eq!(sched.mark_io_flushed(1), 1);
        assert!(sched.is_io_flushed(op_b.op_id));
        assert!(!sched.is_io_flushed(op_c.op_id));

        // B's real kernel CQE must be accepted and never silently dropped.
        let notice_b = sched.complete_io(op_b.op_id, true).unwrap();
        assert_eq!(notice_b.error, ErrorCode::Ok);
        assert_eq!(notice_b.signal_value, 202);

        // C remains unflushed until the final flush, then completes cleanly.
        assert!(sched.complete_io(op_c.op_id, true).is_none());
        assert_eq!(sched.mark_io_flushed(1), 1);
        let notice_c = sched.complete_io(op_c.op_id, true).unwrap();
        assert_eq!(notice_c.error, ErrorCode::Ok);
        assert_eq!(notice_c.signal_value, 303);
        assert_eq!(sched.inflight_io_count(), 0);
        assert_eq!(sched.unflushed_io_count(), 0);
    }

    #[test]
    fn background_queued_dma_bounce_residency_never_starves_demand_io() {
        // Low-RAM bounce geometry (2 slots, max_bg_io = 4): background ops may hold at most 1
        // bounce slot across inflight_io + dma_queues[bg] + inflight_dma, reserving 1 for Demand.
        let mut sched = TransferScheduler::new(4, 4, 4, 2, 2);
        sched.start().unwrap();
        assert_eq!(sched.max_bg_bounce_slots(), 1);

        // Keep one Demand H2D DMA in flight so background DMAs are suppressed in dma_queues[bg].
        sched.enqueue(ValidatedCommand::HostToDev {
            priority: Priority::Demand,
            host_offset: 0,
            device_offset: 0,
            nbytes: 4096,
            epoch: 1,
            completion_slot: Some(0),
            signal_value: 10,
        });
        let dem_dma = sched.pop_next_dma().unwrap();
        assert_eq!(sched.dem_dma_inflight(), 1);

        // Enqueue two background fused DiskToDev bounce reads.
        for i in 0..2u64 {
            sched.enqueue(ValidatedCommand::DiskToDev {
                priority: Priority::Prefetch,
                extent: ext(4096),
                host_offset: None,
                device_offset: (i + 1) * 4096,
                epoch: 1,
                completion_slot: Some((i + 1) as u32),
                signal_value: 20 + i,
            });
        }
        // First background bounce read dispatches, completes IO, and parks in dma_queues[Prefetch]
        // retaining its bounce slot while Demand DMA suppresses background DMA.
        let bg_io1 = sched.pop_next_io().unwrap();
        assert_eq!(bg_io1.priority, Priority::Prefetch);
        assert!(bg_io1.bounce_slot.is_some());
        assert_eq!(sched.mark_io_flushed(1), 1);
        assert!(sched.complete_io(bg_io1.op_id, true).is_none());
        assert_eq!(sched.bg_io_inflight(), 0);
        assert_eq!(sched.bg_bounce_in_io(), 0);
        assert_eq!(sched.bg_bounce_in_qdma(), 1);
        assert_eq!(sched.bg_bounce_held(), 1);
        assert_eq!(sched.free_bounce_count(), 1);

        // Second background bounce read must NOT take the reserved Demand bounce slot.
        assert!(sched.pop_next_io().is_none());
        assert_eq!(sched.free_bounce_count(), 1);

        // Arriving Demand fused DiskToDev dispatches immediately using the reserved slot.
        sched.enqueue(ValidatedCommand::DiskToDev {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: None,
            device_offset: 16384,
            epoch: 1,
            completion_slot: Some(3),
            signal_value: 30,
        });
        let dem_io = sched.pop_next_io().unwrap();
        assert_eq!(dem_io.priority, Priority::Demand);
        assert!(dem_io.bounce_slot.is_some());
        assert_eq!(sched.free_bounce_count(), 0);

        // Clean up active Demand DMA so background bounce DMA can drain.
        let _ = sched.complete_dma(dem_dma.op_id, true);
        let bg_dma = sched.pop_next_dma().unwrap();
        assert_eq!(bg_dma.priority, Priority::Prefetch);
        assert_eq!(sched.bg_bounce_in_qdma(), 0);
        assert_eq!(sched.bg_bounce_in_dma(), 1);
        let _ = sched.complete_dma(bg_dma.op_id, true);
        assert_eq!(sched.bg_bounce_held(), 0);

        // Single-slot bounce pool reserves the sole slot exclusively for Demand.
        let mut single = TransferScheduler::new(4, 2, 4, 1, 1);
        single.start().unwrap();
        assert_eq!(single.max_bg_bounce_slots(), 0);
        single.enqueue(ValidatedCommand::DiskToDev {
            priority: Priority::Warm,
            extent: ext(4096),
            host_offset: None,
            device_offset: 0,
            epoch: 1,
            completion_slot: Some(0),
            signal_value: 1,
        });
        assert!(single.pop_next_io().is_none());
        single.enqueue(ValidatedCommand::DiskToDev {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: None,
            device_offset: 4096,
            epoch: 1,
            completion_slot: Some(1),
            signal_value: 2,
        });
        let dem_single = single.pop_next_io().unwrap();
        assert_eq!(dem_single.priority, Priority::Demand);
        assert_eq!(dem_single.signal_value, 2);
    }

    #[test]
    fn bounce_blocked_io_does_not_head_of_line_stall_non_bounce_ops() {
        let mut sched = TransferScheduler::new(4, 2, 4, 1, 1);
        sched.start().unwrap();

        // Occupy the sole bounce slot with an in-flight Demand fused DiskToDev.
        sched.enqueue(ValidatedCommand::DiskToDev {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: None,
            device_offset: 0,
            epoch: 1,
            completion_slot: Some(0),
            signal_value: 1,
        });
        let first = sched.pop_next_io().unwrap();
        assert_eq!(sched.free_bounce_count(), 0);

        // Queue a bounce-needing Demand DiskToDev ahead of non-bounce Demand reads.
        sched.enqueue(ValidatedCommand::DiskToDev {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: None,
            device_offset: 4096,
            epoch: 1,
            completion_slot: Some(1),
            signal_value: 2,
        });
        sched.enqueue(ValidatedCommand::DiskToHost {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: 0,
            epoch: 1,
            completion_slot: Some(2),
            signal_value: 3,
        });
        sched.enqueue(ValidatedCommand::DiskToDev {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: Some(4096),
            device_offset: 8192,
            epoch: 1,
            completion_slot: Some(3),
            signal_value: 4,
        });

        // Both non-bounce Demand reads bypass the bounce-blocked head op immediately.
        let d2h = sched.pop_next_io().unwrap();
        assert_eq!(d2h.signal_value, 3);
        assert!(d2h.bounce_slot.is_none());
        let staged = sched.pop_next_io().unwrap();
        assert_eq!(staged.signal_value, 4);
        assert!(staged.bounce_slot.is_none());
        assert!(sched.pop_next_io().is_none());
        assert_eq!(sched.queued_io_count(), 1);

        // Once the bounce slot is freed, the queued bounce Demand op dispatches.
        assert_eq!(sched.mark_io_flushed(3), 3);
        let _ = sched.complete_io(first.op_id, false);
        let unblocked = sched.pop_next_io().unwrap();
        assert_eq!(unblocked.signal_value, 2);
        assert!(unblocked.bounce_slot.is_some());
    }

    #[test]
    fn max_bg_bounce_slots_covers_small_and_large_bounce_pools() {
        // 0 and 1 slots reserve all bounce capacity for Demand (0 for background).
        assert_eq!(
            TransferScheduler::new(16, 4, 16, 4, 0).max_bg_bounce_slots(),
            0
        );
        assert_eq!(
            TransferScheduler::new(16, 4, 16, 4, 1).max_bg_bounce_slots(),
            0
        );
        // 2 and 3 slots reserve 1 slot for Demand.
        assert_eq!(
            TransferScheduler::new(16, 4, 16, 4, 2).max_bg_bounce_slots(),
            1
        );
        assert_eq!(
            TransferScheduler::new(16, 4, 16, 4, 3).max_bg_bounce_slots(),
            2
        );
        // 4+ slots reserve half the pool for Demand, capped by max_bg_io.
        assert_eq!(
            TransferScheduler::new(16, 4, 16, 4, 4).max_bg_bounce_slots(),
            2
        );
        assert_eq!(
            TransferScheduler::new(16, 12, 16, 4, 16).max_bg_bounce_slots(),
            8
        );
        assert_eq!(
            TransferScheduler::new(16, 4, 16, 4, 16).max_bg_bounce_slots(),
            4
        );
    }

    #[test]
    fn split_io_queues_preserve_fifo_and_o1_bypass_under_deep_bounce_backlog() {
        let mut sched = TransferScheduler::new(8, 4, 8, 2, 2);
        sched.start().unwrap();

        // Keep one Demand DMA in flight so background bounce DMAs stay queued in dma_queues.
        sched.enqueue(ValidatedCommand::HostToDev {
            priority: Priority::Demand,
            host_offset: 0,
            device_offset: 0,
            nbytes: 4096,
            epoch: 1,
            completion_slot: Some(0),
            signal_value: 1,
        });
        let dem_dma = sched.pop_next_dma().unwrap();

        // Park one background bounce op in dma_queues[Prefetch], exhausting max_bg_bounce_slots (1).
        sched.enqueue(ValidatedCommand::DiskToDev {
            priority: Priority::Prefetch,
            extent: ext(4096),
            host_offset: None,
            device_offset: 4096,
            epoch: 1,
            completion_slot: Some(1),
            signal_value: 2,
        });
        let bg_first = sched.pop_next_io().unwrap();
        assert_eq!(sched.mark_io_flushed(1), 1);
        assert!(sched.complete_io(bg_first.op_id, true).is_none());
        assert_eq!(sched.bg_bounce_in_qdma(), 1);

        // Enqueue 1,024 bounce-blocked Prefetch DiskToDev ops ahead of 3 non-bounce Prefetch ops.
        for i in 0..1024u64 {
            sched.enqueue(ValidatedCommand::DiskToDev {
                priority: Priority::Prefetch,
                extent: ext(4096),
                host_offset: None,
                device_offset: (i + 2) * 4096,
                epoch: 1,
                completion_slot: None,
                signal_value: 100 + i,
            });
        }
        for i in 0..3u64 {
            sched.enqueue(ValidatedCommand::DiskToHost {
                priority: Priority::Prefetch,
                extent: ext(4096),
                host_offset: i * 4096,
                epoch: 1,
                completion_slot: None,
                signal_value: 5000 + i,
            });
        }
        // All 3 non-bounce reads bypass the 1,024 bounce-blocked ops in O(1) FIFO order.
        for i in 0..3u64 {
            let op = sched.pop_next_io().unwrap();
            assert_eq!(op.signal_value, 5000 + i);
            assert!(op.bounce_slot.is_none());
        }
        assert!(sched.pop_next_io().is_none());

        // Advancing epoch drops stale background bounce ops from both io_bounce_queues and dma_queues,
        // resetting bg_bounce_in_qdma to 0 and reclaiming the bounce slot.
        let dropped = sched.advance_epoch(2);
        assert_eq!(dropped, 1025);
        assert_eq!(sched.bg_bounce_in_qdma(), 0);
        assert_eq!(sched.free_bounce_count(), 2);

        // When bounce_allowed is true, bounce and non-bounce ops merge in exact FIFO op_id order.
        sched.enqueue(ValidatedCommand::DiskToHost {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: 0,
            epoch: 2,
            completion_slot: None,
            signal_value: 9001,
        });
        sched.enqueue(ValidatedCommand::DiskToDev {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: None,
            device_offset: 0,
            epoch: 2,
            completion_slot: None,
            signal_value: 9002,
        });
        sched.enqueue(ValidatedCommand::DiskToHost {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: 4096,
            epoch: 2,
            completion_slot: None,
            signal_value: 9003,
        });
        assert_eq!(sched.pop_next_io().unwrap().signal_value, 9001);
        assert_eq!(sched.pop_next_io().unwrap().signal_value, 9002);
        assert_eq!(sched.pop_next_io().unwrap().signal_value, 9003);

        // Drain clears bg_bounce_in_qdma even when background bounce DMAs are still queued.
        let _ = sched.complete_dma(dem_dma.op_id, true);
        sched.begin_drain().unwrap();
        assert_eq!(sched.bg_bounce_in_qdma(), 0);
    }

    struct XorShift64(u64);

    impl XorShift64 {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn gen_range(&mut self, upper: usize) -> usize {
            (self.next() as usize) % upper
        }
    }

    #[test]
    fn op_id_index_matches_hashmap_across_churn_and_backward_shifts() {
        use std::collections::HashMap;

        let mut idx = OpIdIndex::default();
        let mut model: HashMap<OpId, u32> = HashMap::new();
        assert_eq!(idx.get(0), None);
        assert_eq!(idx.remove(0), None);
        assert_eq!(idx.remove_if(0, |_| true), None);

        let mut rng = XorShift64(0x5eed_cafe_1234_5678);
        let mut live_keys: Vec<OpId> = Vec::new();
        let mut next_id: OpId = 1;

        for step in 0..100_000usize {
            let target_cap = match (step / 25_000) % 4 {
                0 => 16,
                1 => 256,
                2 => 8,
                _ => 2048,
            };
            let op = rng.gen_range(100);
            if op < 35 || live_keys.len() < target_cap / 2 {
                let k = next_id;
                next_id += 1;
                let v = (rng.next() as u32) & 0x7fff_ffff;
                idx.insert(k, v);
                model.insert(k, v);
                live_keys.push(k);
            } else if op < 55 && !live_keys.is_empty() {
                let i = rng.gen_range(live_keys.len());
                let k = live_keys[i];
                let v = (rng.next() as u32) & 0x7fff_ffff;
                if rng.next() & 1 == 0 {
                    idx.insert(k, v);
                } else {
                    idx.update(k, v);
                }
                model.insert(k, v);
            } else if op < 85 && !live_keys.is_empty() {
                let i = rng.gen_range(live_keys.len());
                let k = live_keys[i];
                let allow = (rng.next() & 3) != 0;
                let got = idx.remove_if(k, |val| {
                    assert_eq!(Some(&val), model.get(&k));
                    allow
                });
                if allow {
                    assert_eq!(got, model.remove(&k));
                    live_keys.swap_remove(i);
                    assert_eq!(idx.get(k), None);
                    assert_eq!(idx.remove(k), None);
                } else {
                    assert_eq!(got, None);
                    assert_eq!(idx.get(k), model.get(&k).copied());
                }
            } else if !live_keys.is_empty() {
                let k = live_keys[rng.gen_range(live_keys.len())];
                assert_eq!(idx.get(k), model.get(&k).copied());
                let missing = next_id + 10_000 + (rng.next() & 1023);
                assert_eq!(idx.get(missing), None);
            }
            assert_eq!(idx.len, model.len());
        }

        // Verify every remaining entry is still reachable after heavy backward-shift churn,
        // then remove in reverse order to stress wrapped probe clusters down to empty.
        for (&k, &v) in &model {
            assert_eq!(idx.get(k), Some(v));
        }
        while let Some(k) = live_keys.pop() {
            assert_eq!(idx.remove(k), model.remove(&k));
            assert_eq!(idx.get(k), None);
        }
        assert_eq!(idx.len, 0);
        assert!(model.is_empty());
        assert_eq!(idx.get(0), None);
    }

    /// Verbatim pre-change linear-scan scheduler oracle used strictly for bit-exact differential
    /// verification of the O(1) slot-arena / `OpIdIndex` / intrusive-FIFO / cached-counter rewrite.
    #[derive(Clone, Debug)]
    struct ReferenceTransferScheduler {
        state: ChannelState,
        active_epoch: u64,
        next_op_id: OpId,
        max_total_io: usize,
        max_bg_io: usize,
        max_total_dma: usize,
        max_bg_dma: usize,
        max_d2h: usize,
        io_non_bounce_queues: [VecDeque<QueuedOp>; 3],
        io_bounce_queues: [VecDeque<QueuedOp>; 3],
        dma_queues: [VecDeque<QueuedOp>; 3],
        d2h_queues: [VecDeque<QueuedOp>; 3],
        inflight_io: Vec<InflightIo>,
        inflight_dma: Vec<InflightDma>,
        inflight_d2h: Vec<InflightD2h>,
        free_bounce_slots: Vec<usize>,
        total_bounce_slots: usize,
        bg_bounce_in_qdma: usize,
        submitted_cmds: u64,
        completed_cmds: u64,
        canceled_cmds: u64,
        rejected_cmds: u64,
    }

    impl ReferenceTransferScheduler {
        fn new(
            max_total_io: usize,
            max_bg_io: usize,
            max_total_dma: usize,
            max_bg_dma: usize,
            bounce_slots: usize,
        ) -> Self {
            let max_total_io = max_total_io.max(1);
            let max_total_dma = max_total_dma.max(1);
            Self {
                state: ChannelState::Idle,
                active_epoch: 0,
                next_op_id: 1,
                max_total_io,
                max_bg_io: max_bg_io.min(max_total_io),
                max_total_dma,
                max_bg_dma: max_bg_dma.min(max_total_dma),
                max_d2h: 2,
                io_non_bounce_queues: [VecDeque::new(), VecDeque::new(), VecDeque::new()],
                io_bounce_queues: [VecDeque::new(), VecDeque::new(), VecDeque::new()],
                dma_queues: [VecDeque::new(), VecDeque::new(), VecDeque::new()],
                d2h_queues: [VecDeque::new(), VecDeque::new(), VecDeque::new()],
                inflight_io: Vec::new(),
                inflight_dma: Vec::new(),
                inflight_d2h: Vec::new(),
                free_bounce_slots: (0..bounce_slots).rev().collect(),
                total_bounce_slots: bounce_slots,
                bg_bounce_in_qdma: 0,
                submitted_cmds: 0,
                completed_cmds: 0,
                canceled_cmds: 0,
                rejected_cmds: 0,
            }
        }

        fn with_max_d2h(mut self, max_d2h: usize) -> Self {
            self.max_d2h = max_d2h.max(1);
            self
        }

        fn faulted_dma_count(&self) -> usize {
            self.inflight_dma.iter().filter(|op| op.faulted).count()
        }

        fn faulted_d2h_count(&self) -> usize {
            self.inflight_d2h.iter().filter(|op| op.faulted).count()
        }

        fn hw_signaled_faulted_dma_count(&self) -> usize {
            self.inflight_dma
                .iter()
                .filter(|op| op.faulted && op.hardware_signaled)
                .count()
        }

        fn hw_signaled_faulted_d2h_count(&self) -> usize {
            self.inflight_d2h
                .iter()
                .filter(|op| op.faulted && op.hardware_signaled)
                .count()
        }

        fn unflushed_io_count(&self) -> usize {
            self.inflight_io.iter().filter(|op| !op.flushed).count()
        }

        fn mark_io_flushed(&mut self, count: usize) -> usize {
            let mut marked = 0;
            for op in &mut self.inflight_io {
                if marked >= count {
                    break;
                }
                if !op.flushed {
                    op.flushed = true;
                    marked += 1;
                }
            }
            marked
        }

        fn is_io_flushed(&self, op_id: OpId) -> bool {
            self.inflight_io
                .iter()
                .any(|op| op.op_id == op_id && op.flushed)
        }

        fn is_dma_faulted(&self, op_id: OpId) -> bool {
            self.inflight_dma
                .iter()
                .any(|op| op.op_id == op_id && op.faulted)
        }

        fn is_d2h_faulted(&self, op_id: OpId) -> bool {
            self.inflight_d2h
                .iter()
                .any(|op| op.op_id == op_id && op.faulted)
        }

        fn bg_io_inflight(&self) -> usize {
            self.inflight_io
                .iter()
                .filter(|op| op.priority.is_background())
                .count()
        }

        fn dem_io_inflight(&self) -> usize {
            self.inflight_io
                .iter()
                .filter(|op| !op.priority.is_background())
                .count()
        }

        fn bg_dma_inflight(&self) -> usize {
            self.inflight_dma
                .iter()
                .filter(|op| op.priority.is_background())
                .count()
        }

        fn dem_dma_inflight(&self) -> usize {
            self.inflight_dma
                .iter()
                .filter(|op| !op.priority.is_background())
                .count()
        }

        fn queued_io_count(&self) -> usize {
            self.io_non_bounce_queues
                .iter()
                .map(VecDeque::len)
                .sum::<usize>()
                + self
                    .io_bounce_queues
                    .iter()
                    .map(VecDeque::len)
                    .sum::<usize>()
        }

        fn queued_dma_count(&self) -> usize {
            self.dma_queues.iter().map(VecDeque::len).sum()
        }

        fn queued_d2h_count(&self) -> usize {
            self.d2h_queues.iter().map(VecDeque::len).sum()
        }

        fn bounce_in_io(&self) -> usize {
            self.inflight_io
                .iter()
                .filter(|op| op.bounce_slot.is_some())
                .count()
        }

        fn bounce_in_qdma(&self) -> usize {
            self.dma_queues
                .iter()
                .flat_map(|q| q.iter())
                .filter(|op| op.bounce_slot().is_some())
                .count()
        }

        fn bounce_in_dma(&self) -> usize {
            self.inflight_dma
                .iter()
                .filter(|op| op.bounce_slot.is_some())
                .count()
        }

        fn bg_bounce_in_io(&self) -> usize {
            self.inflight_io
                .iter()
                .filter(|op| op.priority.is_background() && op.bounce_slot.is_some())
                .count()
        }

        fn bg_bounce_in_dma(&self) -> usize {
            self.inflight_dma
                .iter()
                .filter(|op| op.priority.is_background() && op.bounce_slot.is_some())
                .count()
        }

        fn bg_bounce_held(&self) -> usize {
            self.bg_bounce_in_io() + self.bg_bounce_in_qdma + self.bg_bounce_in_dma()
        }

        const fn max_bg_bounce_slots(&self) -> usize {
            let min_demand_bounce = if self.total_bounce_slots >= 4 {
                self.total_bounce_slots / 2
            } else {
                1
            };
            let reserved_cap = self.total_bounce_slots.saturating_sub(min_demand_bounce);
            if reserved_cap < self.max_bg_io {
                reserved_cap
            } else {
                self.max_bg_io
            }
        }

        fn can_release_memory(&self) -> bool {
            matches!(self.state, ChannelState::Idle | ChannelState::Stopped)
                && self.inflight_io.is_empty()
                && self.inflight_dma.is_empty()
                && self.inflight_d2h.is_empty()
        }

        fn start(&mut self) -> Result<(), &'static str> {
            match self.state {
                ChannelState::Idle => {
                    self.state = ChannelState::Running;
                    Ok(())
                }
                ChannelState::Running => Ok(()),
                ChannelState::Draining => Err("async transfer channel is draining"),
                ChannelState::Stopped => Err("async transfer channel has already been stopped"),
                ChannelState::FailedDrain => Err("async transfer channel failed to drain"),
            }
        }

        fn record_rejected(&mut self) {
            self.rejected_cmds = self.rejected_cmds.saturating_add(1);
        }

        fn advance_epoch(&mut self, min_epoch: u64) -> u64 {
            if min_epoch <= self.active_epoch {
                return 0;
            }
            self.active_epoch = min_epoch;
            let mut dropped = 0u64;
            for prio in [Priority::Prefetch.index(), Priority::Warm.index()] {
                let before_nb = self.io_non_bounce_queues[prio].len();
                self.io_non_bounce_queues[prio].retain(|op| op.epoch() >= min_epoch);
                dropped += (before_nb - self.io_non_bounce_queues[prio].len()) as u64;

                let before_b = self.io_bounce_queues[prio].len();
                self.io_bounce_queues[prio].retain(|op| op.epoch() >= min_epoch);
                dropped += (before_b - self.io_bounce_queues[prio].len()) as u64;

                let mut kept = VecDeque::with_capacity(self.dma_queues[prio].len());
                while let Some(op) = self.dma_queues[prio].pop_front() {
                    if op.epoch() < min_epoch {
                        if let Some(slot) = op.bounce_slot() {
                            self.free_bounce_slots.push(slot);
                            self.bg_bounce_in_qdma -= 1;
                        }
                        dropped += 1;
                    } else {
                        kept.push_back(op);
                    }
                }
                self.dma_queues[prio] = kept;

                let before_d2h = self.d2h_queues[prio].len();
                self.d2h_queues[prio].retain(|op| op.epoch() >= min_epoch);
                dropped += (before_d2h - self.d2h_queues[prio].len()) as u64;
            }
            self.canceled_cmds = self.canceled_cmds.saturating_add(dropped);
            dropped
        }

        fn enqueue(&mut self, cmd: ValidatedCommand) -> Option<CompletionNotice> {
            if self.state != ChannelState::Running {
                self.rejected_cmds = self.rejected_cmds.saturating_add(1);
                return None;
            }
            self.submitted_cmds = self.submitted_cmds.saturating_add(1);
            match cmd {
                ValidatedCommand::CancelEpoch {
                    min_epoch,
                    completion_slot,
                    signal_value,
                } => {
                    self.advance_epoch(min_epoch);
                    self.completed_cmds = self.completed_cmds.saturating_add(1);
                    Some(CompletionNotice {
                        op_id: 0,
                        completion_slot,
                        signal_value,
                        error: ErrorCode::Ok,
                        bytes_disk_to_host: 0,
                        bytes_host_to_dev: 0,
                        bytes_disk_to_dev: 0,
                    })
                }
                ValidatedCommand::DiskToHost {
                    priority,
                    extent,
                    host_offset,
                    epoch,
                    completion_slot,
                    signal_value,
                } => {
                    if priority.is_background() && epoch < self.active_epoch {
                        self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                        return None;
                    }
                    let op_id = self.next_op_id;
                    self.next_op_id = self.next_op_id.wrapping_add(1).max(1);
                    self.io_non_bounce_queues[priority.index()].push_back(QueuedOp::DiskToHost {
                        op_id,
                        priority,
                        extent,
                        host_offset,
                        epoch,
                        completion_slot,
                        signal_value,
                    });
                    None
                }
                ValidatedCommand::HostToDev {
                    priority,
                    host_offset,
                    device_offset,
                    nbytes,
                    epoch,
                    completion_slot,
                    signal_value,
                } => {
                    if priority.is_background() && epoch < self.active_epoch {
                        self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                        return None;
                    }
                    let op_id = self.next_op_id;
                    self.next_op_id = self.next_op_id.wrapping_add(1).max(1);
                    self.dma_queues[priority.index()].push_back(QueuedOp::HostToDev {
                        op_id,
                        priority,
                        host_offset,
                        device_offset,
                        nbytes,
                        epoch,
                        completion_slot,
                        signal_value,
                        bounce_slot: None,
                        from_disk: false,
                    });
                    None
                }
                ValidatedCommand::DiskToDev {
                    priority,
                    extent,
                    host_offset,
                    device_offset,
                    epoch,
                    completion_slot,
                    signal_value,
                } => {
                    if priority.is_background() && epoch < self.active_epoch {
                        self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                        return None;
                    }
                    let op_id = self.next_op_id;
                    self.next_op_id = self.next_op_id.wrapping_add(1).max(1);
                    let queue = if host_offset.is_none() {
                        &mut self.io_bounce_queues[priority.index()]
                    } else {
                        &mut self.io_non_bounce_queues[priority.index()]
                    };
                    queue.push_back(QueuedOp::DiskToDevIo {
                        op_id,
                        priority,
                        extent,
                        host_offset,
                        device_offset,
                        epoch,
                        completion_slot,
                        signal_value,
                    });
                    None
                }
                ValidatedCommand::DevToHost {
                    priority,
                    host_offset,
                    device_offset,
                    nbytes,
                    epoch,
                    completion_slot,
                    signal_value,
                } => {
                    if priority.is_background() && epoch < self.active_epoch {
                        self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                        return None;
                    }
                    let op_id = self.next_op_id;
                    self.next_op_id = self.next_op_id.wrapping_add(1).max(1);
                    self.d2h_queues[priority.index()].push_back(QueuedOp::DevToHost {
                        op_id,
                        priority,
                        host_offset,
                        device_offset,
                        nbytes,
                        epoch,
                        completion_slot,
                        signal_value,
                    });
                    None
                }
            }
        }

        fn pop_next_io(&mut self) -> Option<InflightIo> {
            if self.state != ChannelState::Running
                || self.inflight_io.len() >= self.max_total_io
                || self.queued_io_count() == 0
            {
                return None;
            }
            let bg_used = self.bg_io_inflight();
            let dem_active = self.dem_io_inflight() > 0;
            let bg_bounce_used = self.bg_bounce_held();
            let max_bg_bounce = self.max_bg_bounce_slots();
            for prio in [Priority::Demand, Priority::Prefetch, Priority::Warm] {
                if prio.is_background() && (dem_active || bg_used >= self.max_bg_io) {
                    continue;
                }
                let bounce_allowed = !self.free_bounce_slots.is_empty()
                    && (!prio.is_background() || bg_bounce_used < max_bg_bounce);
                let p = prio.index();
                if prio.is_background() {
                    while self.io_non_bounce_queues[p]
                        .front()
                        .is_some_and(|op| op.epoch() < self.active_epoch)
                    {
                        self.io_non_bounce_queues[p].pop_front();
                        self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                    }
                    if bounce_allowed {
                        while self.io_bounce_queues[p]
                            .front()
                            .is_some_and(|op| op.epoch() < self.active_epoch)
                        {
                            self.io_bounce_queues[p].pop_front();
                            self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                        }
                    }
                }
                let (op, needs_bounce) = if bounce_allowed {
                    match (
                        self.io_non_bounce_queues[p].front(),
                        self.io_bounce_queues[p].front(),
                    ) {
                        (Some(nb), Some(b)) => {
                            if b.op_id() < nb.op_id() {
                                (self.io_bounce_queues[p].pop_front().unwrap(), true)
                            } else {
                                (self.io_non_bounce_queues[p].pop_front().unwrap(), false)
                            }
                        }
                        (Some(_), None) => {
                            (self.io_non_bounce_queues[p].pop_front().unwrap(), false)
                        }
                        (None, Some(_)) => (self.io_bounce_queues[p].pop_front().unwrap(), true),
                        (None, None) => continue,
                    }
                } else if let Some(op) = self.io_non_bounce_queues[p].pop_front() {
                    (op, false)
                } else {
                    continue;
                };
                let bounce_slot = if needs_bounce {
                    self.free_bounce_slots.pop()
                } else {
                    None
                };
                let inflight = match op {
                    QueuedOp::DiskToHost {
                        op_id,
                        priority,
                        extent,
                        host_offset,
                        epoch,
                        completion_slot,
                        signal_value,
                    } => InflightIo {
                        op_id,
                        priority,
                        extent,
                        host_offset: Some(host_offset),
                        bounce_slot: None,
                        device_offset: None,
                        epoch,
                        completion_slot,
                        signal_value,
                        flushed: false,
                    },
                    QueuedOp::DiskToDevIo {
                        op_id,
                        priority,
                        extent,
                        host_offset,
                        device_offset,
                        epoch,
                        completion_slot,
                        signal_value,
                    } => InflightIo {
                        op_id,
                        priority,
                        extent,
                        host_offset,
                        bounce_slot,
                        device_offset: Some(device_offset),
                        epoch,
                        completion_slot,
                        signal_value,
                        flushed: false,
                    },
                    QueuedOp::HostToDev { .. } | QueuedOp::DevToHost { .. } => unreachable!(),
                };
                self.inflight_io.push(inflight);
                return Some(inflight);
            }
            None
        }

        fn complete_io(&mut self, op_id: OpId, ok: bool) -> Option<CompletionNotice> {
            let pos = self.inflight_io.iter().position(|op| op.op_id == op_id)?;
            if ok && !self.inflight_io[pos].flushed {
                return None;
            }
            let op = self.inflight_io.remove(pos);
            if let Some(device_offset) = op.device_offset {
                let stale_bg = op.priority.is_background() && op.epoch < self.active_epoch;
                if ok && self.state == ChannelState::Running && !stale_bg {
                    if op.priority.is_background() && op.bounce_slot.is_some() {
                        self.bg_bounce_in_qdma += 1;
                    }
                    self.dma_queues[op.priority.index()].push_back(QueuedOp::HostToDev {
                        op_id: op.op_id,
                        priority: op.priority,
                        host_offset: op.host_offset.unwrap_or(0),
                        device_offset,
                        nbytes: op.extent.nbytes,
                        epoch: op.epoch,
                        completion_slot: op.completion_slot,
                        signal_value: op.signal_value,
                        bounce_slot: op.bounce_slot,
                        from_disk: true,
                    });
                    return None;
                }
                if let Some(slot) = op.bounce_slot {
                    self.free_bounce_slots.push(slot);
                }
                if !ok {
                    self.completed_cmds = self.completed_cmds.saturating_add(1);
                    return Some(CompletionNotice {
                        op_id: op.op_id,
                        completion_slot: op.completion_slot,
                        signal_value: completion_error_sentinel(ErrorCode::IoFailure),
                        error: ErrorCode::IoFailure,
                        bytes_disk_to_host: 0,
                        bytes_host_to_dev: 0,
                        bytes_disk_to_dev: 0,
                    });
                }
                self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                return None;
            }
            self.completed_cmds = self.completed_cmds.saturating_add(1);
            Some(CompletionNotice {
                op_id: op.op_id,
                completion_slot: op.completion_slot,
                signal_value: if ok {
                    op.signal_value
                } else {
                    completion_error_sentinel(ErrorCode::IoFailure)
                },
                error: if ok {
                    ErrorCode::Ok
                } else {
                    ErrorCode::IoFailure
                },
                bytes_disk_to_host: if ok { op.extent.nbytes } else { 0 },
                bytes_host_to_dev: 0,
                bytes_disk_to_dev: 0,
            })
        }

        fn pop_next_dma(&mut self) -> Option<InflightDma> {
            if self.state != ChannelState::Running || self.inflight_dma.len() >= self.max_total_dma
            {
                return None;
            }
            let bg_used = self.bg_dma_inflight();
            let dem_active = self.dem_dma_inflight() > 0;
            for prio in [Priority::Demand, Priority::Prefetch, Priority::Warm] {
                if prio.is_background() && (dem_active || bg_used >= self.max_bg_dma) {
                    continue;
                }
                let queue = &mut self.dma_queues[prio.index()];
                while let Some(op) = queue.pop_front() {
                    if prio.is_background() && op.bounce_slot().is_some() {
                        self.bg_bounce_in_qdma -= 1;
                    }
                    if prio.is_background() && op.epoch() < self.active_epoch {
                        if let Some(slot) = op.bounce_slot() {
                            self.free_bounce_slots.push(slot);
                        }
                        self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                        continue;
                    }
                    let QueuedOp::HostToDev {
                        op_id,
                        priority,
                        host_offset,
                        device_offset,
                        nbytes,
                        epoch,
                        completion_slot,
                        signal_value,
                        bounce_slot,
                        from_disk,
                    } = op
                    else {
                        unreachable!();
                    };
                    let inflight = InflightDma {
                        op_id,
                        priority,
                        host_offset: if bounce_slot.is_some() {
                            None
                        } else {
                            Some(host_offset)
                        },
                        bounce_slot,
                        device_offset,
                        nbytes,
                        epoch,
                        completion_slot,
                        signal_value,
                        from_disk,
                        faulted: false,
                        hardware_signaled: false,
                    };
                    self.inflight_dma.push(inflight);
                    return Some(inflight);
                }
            }
            None
        }

        fn mark_dma_faulted(
            &mut self,
            op_id: OpId,
            hardware_signaled: bool,
        ) -> Option<CompletionNotice> {
            if !matches!(self.state, ChannelState::Running | ChannelState::Draining) {
                return None;
            }
            let op = self.inflight_dma.iter_mut().find(|op| op.op_id == op_id)?;
            if op.faulted {
                return None;
            }
            op.faulted = true;
            op.hardware_signaled = hardware_signaled;
            let completion_slot = if hardware_signaled {
                None
            } else {
                op.completion_slot
            };
            self.completed_cmds = self.completed_cmds.saturating_add(1);
            Some(CompletionNotice {
                op_id,
                completion_slot,
                signal_value: completion_error_sentinel(ErrorCode::CudaFailure),
                error: ErrorCode::CudaFailure,
                bytes_disk_to_host: 0,
                bytes_host_to_dev: 0,
                bytes_disk_to_dev: 0,
            })
        }

        fn complete_dma(&mut self, op_id: OpId, ok: bool) -> Option<CompletionNotice> {
            let pos = self.inflight_dma.iter().position(|op| op.op_id == op_id)?;
            let op = self.inflight_dma.swap_remove(pos);
            if let Some(slot) = op.bounce_slot {
                self.free_bounce_slots.push(slot);
            }
            if op.faulted {
                return None;
            }
            self.completed_cmds = self.completed_cmds.saturating_add(1);
            Some(CompletionNotice {
                op_id: op.op_id,
                completion_slot: op.completion_slot,
                signal_value: if ok {
                    op.signal_value
                } else {
                    completion_error_sentinel(ErrorCode::CudaFailure)
                },
                error: if ok {
                    ErrorCode::Ok
                } else {
                    ErrorCode::CudaFailure
                },
                bytes_disk_to_host: 0,
                bytes_host_to_dev: if ok && !op.from_disk { op.nbytes } else { 0 },
                bytes_disk_to_dev: if ok && op.from_disk { op.nbytes } else { 0 },
            })
        }

        fn pop_next_d2h(&mut self) -> Option<InflightD2h> {
            if self.state != ChannelState::Running || self.inflight_d2h.len() >= self.max_d2h {
                return None;
            }
            let dem_dma_active = self.dem_dma_inflight() > 0;
            for prio in [Priority::Demand, Priority::Prefetch, Priority::Warm] {
                if prio.is_background() && dem_dma_active {
                    continue;
                }
                let queue = &mut self.d2h_queues[prio.index()];
                while let Some(op) = queue.pop_front() {
                    if prio.is_background() && op.epoch() < self.active_epoch {
                        self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                        continue;
                    }
                    let QueuedOp::DevToHost {
                        op_id,
                        priority,
                        host_offset,
                        device_offset,
                        nbytes,
                        epoch,
                        completion_slot,
                        signal_value,
                    } = op
                    else {
                        unreachable!();
                    };
                    let inflight = InflightD2h {
                        op_id,
                        priority,
                        host_offset,
                        device_offset,
                        nbytes,
                        epoch,
                        completion_slot,
                        signal_value,
                        faulted: false,
                        hardware_signaled: false,
                    };
                    self.inflight_d2h.push(inflight);
                    return Some(inflight);
                }
            }
            None
        }

        fn mark_d2h_faulted(
            &mut self,
            op_id: OpId,
            hardware_signaled: bool,
        ) -> Option<CompletionNotice> {
            if !matches!(self.state, ChannelState::Running | ChannelState::Draining) {
                return None;
            }
            let op = self.inflight_d2h.iter_mut().find(|op| op.op_id == op_id)?;
            if op.faulted {
                return None;
            }
            op.faulted = true;
            op.hardware_signaled = hardware_signaled;
            let completion_slot = if hardware_signaled {
                None
            } else {
                op.completion_slot
            };
            self.completed_cmds = self.completed_cmds.saturating_add(1);
            Some(CompletionNotice {
                op_id,
                completion_slot,
                signal_value: completion_error_sentinel(ErrorCode::CudaFailure),
                error: ErrorCode::CudaFailure,
                bytes_disk_to_host: 0,
                bytes_host_to_dev: 0,
                bytes_disk_to_dev: 0,
            })
        }

        fn complete_d2h(&mut self, op_id: OpId, ok: bool) -> Option<CompletionNotice> {
            let pos = self.inflight_d2h.iter().position(|op| op.op_id == op_id)?;
            let op = self.inflight_d2h.swap_remove(pos);
            if op.faulted {
                return None;
            }
            self.completed_cmds = self.completed_cmds.saturating_add(1);
            Some(CompletionNotice {
                op_id: op.op_id,
                completion_slot: op.completion_slot,
                signal_value: if ok {
                    op.signal_value
                } else {
                    completion_error_sentinel(ErrorCode::CudaFailure)
                },
                error: if ok {
                    ErrorCode::Ok
                } else {
                    ErrorCode::CudaFailure
                },
                bytes_disk_to_host: 0,
                bytes_host_to_dev: 0,
                bytes_disk_to_dev: 0,
            })
        }

        fn begin_drain(&mut self) -> Result<ChannelState, &'static str> {
            match self.state {
                ChannelState::Idle => {
                    self.state = ChannelState::Stopped;
                    Ok(self.state)
                }
                ChannelState::Running => {
                    self.state = ChannelState::Draining;
                    let mut dropped = 0u64;
                    for q in &mut self.io_non_bounce_queues {
                        dropped += q.len() as u64;
                        q.clear();
                    }
                    for q in &mut self.io_bounce_queues {
                        dropped += q.len() as u64;
                        q.clear();
                    }
                    for q in &mut self.dma_queues {
                        while let Some(op) = q.pop_front() {
                            if let Some(slot) = op.bounce_slot() {
                                self.free_bounce_slots.push(slot);
                            }
                            dropped += 1;
                        }
                    }
                    self.bg_bounce_in_qdma = 0;
                    for q in &mut self.d2h_queues {
                        dropped += q.len() as u64;
                        q.clear();
                    }
                    self.canceled_cmds = self.canceled_cmds.saturating_add(dropped);
                    Ok(self.state)
                }
                ChannelState::Draining => Ok(self.state),
                ChannelState::Stopped => Ok(self.state),
                ChannelState::FailedDrain => Err("async transfer channel failed to drain"),
            }
        }

        fn finish_drain(&mut self, stream_drained: bool) -> Result<(), &'static str> {
            match self.state {
                ChannelState::Stopped => Ok(()),
                ChannelState::Draining => {
                    if stream_drained
                        && self.inflight_io.is_empty()
                        && self.inflight_dma.is_empty()
                        && self.inflight_d2h.is_empty()
                    {
                        self.state = ChannelState::Stopped;
                        Ok(())
                    } else {
                        self.state = ChannelState::FailedDrain;
                        Err("async transfer channel failed to confirm hardware drain")
                    }
                }
                ChannelState::Idle => {
                    self.state = ChannelState::Stopped;
                    Ok(())
                }
                ChannelState::Running => Err("cannot finish drain before begin_drain"),
                ChannelState::FailedDrain => Err("async transfer channel failed to drain"),
            }
        }

        fn finish_pause(&mut self, stream_drained: bool) -> Result<(), &'static str> {
            match self.state {
                ChannelState::Idle => Ok(()),
                ChannelState::Draining => {
                    if stream_drained
                        && self.inflight_io.is_empty()
                        && self.inflight_dma.is_empty()
                        && self.inflight_d2h.is_empty()
                    {
                        self.state = ChannelState::Idle;
                        Ok(())
                    } else {
                        self.state = ChannelState::FailedDrain;
                        Err("async transfer channel failed to confirm hardware drain")
                    }
                }
                ChannelState::Running => Err("cannot finish pause before begin_drain"),
                ChannelState::Stopped => Err("async transfer channel has already been stopped"),
                ChannelState::FailedDrain => Err("async transfer channel failed to drain"),
            }
        }
    }

    /// Full index-bijection and intrusive-list invariant check used by tests after every oracle step.
    fn assert_index_invariants(cand: &TransferScheduler) {
        assert_eq!(cand.io_by_id.len, cand.inflight_io_len);
        assert_eq!(
            cand.io_slots.len(),
            cand.inflight_io_len + cand.io_free_slots.len()
        );
        // Verify exact bijection between `io_free_slots` and `None` entries in
        // `io_slots` (no duplicate free slots and no occupied slot marked free).
        let mut free_seen = vec![false; cand.io_slots.len()];
        for &slot in &cand.io_free_slots {
            let slot_idx = slot as usize;
            assert!(
                slot_idx < cand.io_slots.len(),
                "io_free_slots index {slot_idx} out of bounds (len={})",
                cand.io_slots.len()
            );
            assert!(
                !free_seen[slot_idx],
                "duplicate slot {slot_idx} in io_free_slots"
            );
            assert!(
                cand.io_slots[slot_idx].is_none(),
                "occupied io_slots[{slot_idx}] listed in io_free_slots"
            );
            free_seen[slot_idx] = true;
        }
        let mut live_io = 0usize;
        let mut unflushed_count = 0usize;
        for (slot_idx, slot) in cand.io_slots.iter().enumerate() {
            if let Some(entry) = slot {
                live_io += 1;
                assert_eq!(
                    cand.io_by_id.get(entry.op.op_id),
                    Some(slot_idx as u32),
                    "io_by_id missing or stale for op_id {}",
                    entry.op.op_id
                );
                if entry.op.flushed {
                    assert_eq!(entry.prev_unflushed, NONE_SLOT);
                    assert_eq!(entry.next_unflushed, NONE_SLOT);
                } else {
                    unflushed_count += 1;
                }
            } else {
                assert!(
                    free_seen[slot_idx],
                    "empty io_slots[{slot_idx}] missing from io_free_slots"
                );
            }
        }
        assert_eq!(live_io, cand.inflight_io_len);
        assert_eq!(unflushed_count, cand.unflushed_io);
        for &(k, v) in &cand.io_by_id.buckets {
            if k != 0 {
                let entry = cand.io_slots[v as usize]
                    .as_ref()
                    .expect("io_by_id points to empty io_slots slot");
                assert_eq!(entry.op.op_id, k);
            }
        }
        let mut cur = cand.unflushed_head;
        let mut prev = NONE_SLOT;
        let mut walked = 0usize;
        while cur != NONE_SLOT {
            walked += 1;
            assert!(walked <= cand.unflushed_io, "cycle in unflushed IO list");
            let entry = cand.io_slots[cur as usize]
                .as_ref()
                .expect("unflushed list points to empty slot");
            assert!(!entry.op.flushed);
            assert_eq!(entry.prev_unflushed, prev);
            prev = cur;
            cur = entry.next_unflushed;
        }
        assert_eq!(walked, cand.unflushed_io);
        assert_eq!(prev, cand.unflushed_tail);

        assert_eq!(cand.dma_by_id.len, cand.inflight_dma.len());
        for (idx, op) in cand.inflight_dma.iter().enumerate() {
            assert_eq!(
                cand.dma_by_id.get(op.op_id),
                Some(idx as u32),
                "dma_by_id missing or stale for op_id {}",
                op.op_id
            );
        }
        for &(k, v) in &cand.dma_by_id.buckets {
            if k != 0 {
                assert_eq!(cand.inflight_dma[v as usize].op_id, k);
            }
        }

        assert_eq!(cand.d2h_by_id.len, cand.inflight_d2h.len());
        for (idx, op) in cand.inflight_d2h.iter().enumerate() {
            assert_eq!(
                cand.d2h_by_id.get(op.op_id),
                Some(idx as u32),
                "d2h_by_id missing or stale for op_id {}",
                op.op_id
            );
        }
        for &(k, v) in &cand.d2h_by_id.buckets {
            if k != 0 {
                assert_eq!(cand.inflight_d2h[v as usize].op_id, k);
            }
        }
    }

    fn assert_sched_parity(
        cand: &TransferScheduler,
        oracle: &ReferenceTransferScheduler,
        tracked_io: &[OpId],
        tracked_dma: &[OpId],
        tracked_d2h: &[OpId],
    ) {
        assert_index_invariants(cand);
        assert_eq!(cand.state(), oracle.state);
        assert_eq!(cand.active_epoch(), oracle.active_epoch);
        assert_eq!(cand.inflight_io_count(), oracle.inflight_io.len());
        assert_eq!(cand.inflight_dma_count(), oracle.inflight_dma.len());
        assert_eq!(cand.inflight_d2h_count(), oracle.inflight_d2h.len());
        assert_eq!(cand.faulted_dma_count(), oracle.faulted_dma_count());
        assert_eq!(cand.faulted_d2h_count(), oracle.faulted_d2h_count());
        assert_eq!(
            cand.hw_signaled_faulted_dma_count(),
            oracle.hw_signaled_faulted_dma_count()
        );
        assert_eq!(
            cand.hw_signaled_faulted_d2h_count(),
            oracle.hw_signaled_faulted_d2h_count()
        );
        assert_eq!(cand.unflushed_io_count(), oracle.unflushed_io_count());
        assert_eq!(cand.bg_io_inflight(), oracle.bg_io_inflight());
        assert_eq!(cand.dem_io_inflight(), oracle.dem_io_inflight());
        assert_eq!(cand.bg_dma_inflight(), oracle.bg_dma_inflight());
        assert_eq!(cand.dem_dma_inflight(), oracle.dem_dma_inflight());
        assert_eq!(cand.queued_io_count(), oracle.queued_io_count());
        assert_eq!(cand.queued_dma_count(), oracle.queued_dma_count());
        assert_eq!(cand.queued_d2h_count(), oracle.queued_d2h_count());
        assert_eq!(cand.free_bounce_count(), oracle.free_bounce_slots.len());
        assert_eq!(cand.total_bounce_slots(), oracle.total_bounce_slots);
        assert_eq!(cand.bounce_in_io(), oracle.bounce_in_io());
        assert_eq!(cand.bounce_in_qdma(), oracle.bounce_in_qdma());
        assert_eq!(cand.bounce_in_dma(), oracle.bounce_in_dma());
        assert_eq!(cand.bg_bounce_in_io(), oracle.bg_bounce_in_io());
        assert_eq!(cand.bg_bounce_in_qdma(), oracle.bg_bounce_in_qdma);
        assert_eq!(cand.bg_bounce_in_dma(), oracle.bg_bounce_in_dma());
        assert_eq!(cand.bg_bounce_held(), oracle.bg_bounce_held());
        assert_eq!(cand.max_bg_bounce_slots(), oracle.max_bg_bounce_slots());
        assert_eq!(cand.can_release_memory(), oracle.can_release_memory());
        assert_eq!(cand.submitted_cmds, oracle.submitted_cmds);
        assert_eq!(cand.completed_cmds, oracle.completed_cmds);
        assert_eq!(cand.canceled_cmds, oracle.canceled_cmds);
        assert_eq!(cand.rejected_cmds, oracle.rejected_cmds);
        assert_eq!(cand.free_bounce_slots, oracle.free_bounce_slots);

        // Verify per-op predicates across sentinel 0, an unreachable ID, and
        // `next_op_id`. Because `next_op_id` wraps after 2^64 accepted ops
        // (`wrapping_add(1).max(1)`), check parity-only for `next_op_id` rather
        // than hard-coding `false`.
        const UNKNOWN_OP_ID: OpId = 0xfeed_face_dead_beef;
        for probe in [0, UNKNOWN_OP_ID] {
            assert_eq!(cand.is_io_flushed(probe), oracle.is_io_flushed(probe));
            assert!(!cand.is_io_flushed(probe));
            assert_eq!(cand.is_dma_faulted(probe), oracle.is_dma_faulted(probe));
            assert!(!cand.is_dma_faulted(probe));
            assert_eq!(cand.is_d2h_faulted(probe), oracle.is_d2h_faulted(probe));
            assert!(!cand.is_d2h_faulted(probe));
        }
        assert_eq!(
            cand.is_io_flushed(cand.next_op_id),
            oracle.is_io_flushed(cand.next_op_id)
        );
        assert_eq!(
            cand.is_dma_faulted(cand.next_op_id),
            oracle.is_dma_faulted(cand.next_op_id)
        );
        assert_eq!(
            cand.is_d2h_faulted(cand.next_op_id),
            oracle.is_d2h_faulted(cand.next_op_id)
        );
        for &id in tracked_io {
            assert_eq!(cand.is_io_flushed(id), oracle.is_io_flushed(id));
        }
        for &id in tracked_dma {
            assert_eq!(cand.is_dma_faulted(id), oracle.is_dma_faulted(id));
        }
        for &id in tracked_d2h {
            assert_eq!(cand.is_d2h_faulted(id), oracle.is_d2h_faulted(id));
        }
    }

    #[test]
    #[should_panic(expected = "OpIdIndex::update called for missing key")]
    fn op_id_index_update_panics_on_missing_key() {
        let mut idx = OpIdIndex::default();
        idx.insert(7, 1);
        idx.update(99, 2);
    }

    #[test]
    #[should_panic(expected = "OpIdIndex::update requires non-zero key and initialized table")]
    fn op_id_index_update_panics_on_zero_key() {
        let mut idx = OpIdIndex::default();
        idx.insert(7, 1);
        idx.update(0, 2);
    }

    #[test]
    #[should_panic(expected = "OpIdIndex::update requires non-zero key and initialized table")]
    fn op_id_index_update_panics_on_empty_table() {
        let mut idx = OpIdIndex::default();
        idx.update(7, 2);
    }

    #[test]
    fn transfer_scheduler_matches_reference_oracle_across_randomized_workload() {
        let configs = [
            (4usize, 2usize, 4usize, 2usize, 2usize, 2usize),
            (16, 4, 16, 4, 16, 2),
            (64, 32, 64, 32, 32, 16),
        ];
        let mut rng = XorShift64(0xd1ff_e2e0_b17e_5a5a);

        for (cfg_idx, &(max_io, bg_io, max_dma, bg_dma, bounce, max_d2h)) in
            configs.iter().enumerate()
        {
            let mut cand = TransferScheduler::new(max_io, bg_io, max_dma, bg_dma, bounce)
                .with_max_d2h(max_d2h);
            let mut oracle =
                ReferenceTransferScheduler::new(max_io, bg_io, max_dma, bg_dma, bounce)
                    .with_max_d2h(max_d2h);
            assert_eq!(cand.start(), oracle.start());

            let mut tracked_io: Vec<OpId> = Vec::new();
            let mut tracked_dma: Vec<OpId> = Vec::new();
            let mut tracked_d2h: Vec<OpId> = Vec::new();
            let mut epoch: u64 = 1;
            let mut sig: u64 = 100 + (cfg_idx as u64) * 100_000;

            for step in 0..2_500usize {
                if step == 1_200 {
                    // Exercise full pause -> drain in-flight -> finish_pause -> start restart cycle.
                    assert_eq!(cand.begin_drain(), oracle.begin_drain());
                    assert_sched_parity(&cand, &oracle, &tracked_io, &tracked_dma, &tracked_d2h);
                    let flush_all = cand.unflushed_io_count();
                    assert_eq!(
                        cand.mark_io_flushed(flush_all),
                        oracle.mark_io_flushed(flush_all)
                    );
                    while let Some(id) = tracked_io.pop() {
                        let ok = (rng.next() & 1) == 0;
                        assert_eq!(cand.complete_io(id, ok), oracle.complete_io(id, ok));
                    }
                    while let Some(id) = tracked_dma.pop() {
                        let ok = (rng.next() & 1) == 0;
                        assert_eq!(cand.complete_dma(id, ok), oracle.complete_dma(id, ok));
                    }
                    while let Some(id) = tracked_d2h.pop() {
                        let ok = (rng.next() & 1) == 0;
                        assert_eq!(cand.complete_d2h(id, ok), oracle.complete_d2h(id, ok));
                    }
                    assert_eq!(cand.finish_pause(true), oracle.finish_pause(true));
                    assert_sched_parity(&cand, &oracle, &tracked_io, &tracked_dma, &tracked_d2h);
                    assert_eq!(cand.start(), oracle.start());
                    continue;
                }

                let action = rng.gen_range(100);
                if action < 34 {
                    sig += 1;
                    let priority = match rng.gen_range(3) {
                        0 => Priority::Demand,
                        1 => Priority::Prefetch,
                        _ => Priority::Warm,
                    };
                    let cmd_epoch = epoch.saturating_sub(rng.gen_range(2) as u64);
                    let completion_slot = ((rng.next() & 1) == 0).then_some((sig & 63) as u32);
                    let nbytes = 4096 * (1 + (rng.next() & 7));
                    let cmd = match rng.gen_range(10) {
                        0..=1 => ValidatedCommand::DiskToHost {
                            priority,
                            extent: ext(nbytes),
                            host_offset: sig * 4096,
                            epoch: cmd_epoch,
                            completion_slot,
                            signal_value: sig,
                        },
                        2..=4 => ValidatedCommand::DiskToDev {
                            priority,
                            extent: ext(nbytes),
                            host_offset: ((rng.next() & 3) == 0).then_some(sig * 4096),
                            device_offset: sig * 4096,
                            epoch: cmd_epoch,
                            completion_slot,
                            signal_value: sig,
                        },
                        5..=6 => ValidatedCommand::HostToDev {
                            priority,
                            host_offset: sig * 4096,
                            device_offset: sig * 4096,
                            nbytes,
                            epoch: cmd_epoch,
                            completion_slot,
                            signal_value: sig,
                        },
                        7..=8 => ValidatedCommand::DevToHost {
                            priority,
                            host_offset: sig * 4096,
                            device_offset: sig * 4096,
                            nbytes,
                            epoch: cmd_epoch,
                            completion_slot,
                            signal_value: sig,
                        },
                        _ => {
                            if (rng.next() & 1) == 0 {
                                epoch += 1;
                            }
                            ValidatedCommand::CancelEpoch {
                                min_epoch: epoch,
                                completion_slot,
                                signal_value: sig,
                            }
                        }
                    };
                    assert_eq!(cand.enqueue(cmd), oracle.enqueue(cmd));
                } else if action < 48 {
                    let a = cand.pop_next_io();
                    let b = oracle.pop_next_io();
                    assert_eq!(a, b);
                    if let Some(op) = a {
                        tracked_io.push(op.op_id);
                    }
                } else if action < 58 {
                    let count = rng.gen_range(6);
                    assert_eq!(cand.mark_io_flushed(count), oracle.mark_io_flushed(count));
                } else if action < 70 {
                    let ok = (rng.next() & 3) != 0;
                    if !tracked_io.is_empty() && (rng.next() & 7) != 0 {
                        let i = rng.gen_range(tracked_io.len());
                        let id = tracked_io[i];
                        let was_flushed = oracle.is_io_flushed(id);
                        assert_eq!(cand.complete_io(id, ok), oracle.complete_io(id, ok));
                        if !ok || was_flushed {
                            tracked_io.swap_remove(i);
                        }
                    } else {
                        let unknown = 999_999_999 + rng.next() % 5;
                        assert_eq!(
                            cand.complete_io(unknown, ok),
                            oracle.complete_io(unknown, ok)
                        );
                    }
                } else if action < 78 {
                    let a = cand.pop_next_dma();
                    let b = oracle.pop_next_dma();
                    assert_eq!(a, b);
                    if let Some(op) = a {
                        tracked_dma.push(op.op_id);
                    }
                } else if action < 83 && !tracked_dma.is_empty() {
                    let id = tracked_dma[rng.gen_range(tracked_dma.len())];
                    let hw = (rng.next() & 1) == 0;
                    assert_eq!(
                        cand.mark_dma_faulted(id, hw),
                        oracle.mark_dma_faulted(id, hw)
                    );
                } else if action < 89 && !tracked_dma.is_empty() {
                    let i = rng.gen_range(tracked_dma.len());
                    let id = tracked_dma.swap_remove(i);
                    let ok = (rng.next() & 3) != 0;
                    assert_eq!(cand.complete_dma(id, ok), oracle.complete_dma(id, ok));
                } else if action < 93 {
                    let a = cand.pop_next_d2h();
                    let b = oracle.pop_next_d2h();
                    assert_eq!(a, b);
                    if let Some(op) = a {
                        tracked_d2h.push(op.op_id);
                    }
                } else if action < 95 && !tracked_d2h.is_empty() {
                    let id = tracked_d2h[rng.gen_range(tracked_d2h.len())];
                    let hw = (rng.next() & 1) == 0;
                    assert_eq!(
                        cand.mark_d2h_faulted(id, hw),
                        oracle.mark_d2h_faulted(id, hw)
                    );
                } else if action < 98 && !tracked_d2h.is_empty() {
                    let i = rng.gen_range(tracked_d2h.len());
                    let id = tracked_d2h.swap_remove(i);
                    let ok = (rng.next() & 3) != 0;
                    assert_eq!(cand.complete_d2h(id, ok), oracle.complete_d2h(id, ok));
                } else if (rng.next() & 1) == 0 {
                    if (rng.next() & 1) == 0 {
                        epoch += 1;
                    }
                    assert_eq!(cand.advance_epoch(epoch), oracle.advance_epoch(epoch));
                } else {
                    cand.record_rejected();
                    oracle.record_rejected();
                }

                assert_sched_parity(&cand, &oracle, &tracked_io, &tracked_dma, &tracked_d2h);
            }

            // Final shutdown drain parity (also verify FailedDrain when stream_drained=false on last config).
            assert_eq!(cand.begin_drain(), oracle.begin_drain());
            let flush_all = cand.unflushed_io_count();
            assert_eq!(
                cand.mark_io_flushed(flush_all),
                oracle.mark_io_flushed(flush_all)
            );
            while let Some(id) = tracked_io.pop() {
                assert_eq!(cand.complete_io(id, true), oracle.complete_io(id, true));
            }
            while let Some(id) = tracked_dma.pop() {
                assert_eq!(cand.complete_dma(id, true), oracle.complete_dma(id, true));
            }
            while let Some(id) = tracked_d2h.pop() {
                assert_eq!(cand.complete_d2h(id, true), oracle.complete_d2h(id, true));
            }
            let stream_drained = cfg_idx != configs.len() - 1;
            assert_eq!(
                cand.finish_drain(stream_drained),
                oracle.finish_drain(stream_drained)
            );
            assert_sched_parity(&cand, &oracle, &tracked_io, &tracked_dma, &tracked_d2h);
        }
    }

    #[test]
    #[ignore = "manual release A/B benchmark for TransferScheduler scaling"]
    fn bench_transfer_scheduler_high_depth_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        fn run_steady_depth(
            label: &str,
            depth: usize,
            bg_cap: usize,
            bounce_slots: usize,
            max_d2h: usize,
            total_ops: usize,
        ) {
            let mut sched = TransferScheduler::new(depth, bg_cap, depth, bg_cap, bounce_slots)
                .with_max_d2h(max_d2h);
            sched.start().unwrap();
            let mut active_io: Vec<OpId> = Vec::with_capacity(depth);
            let mut active_dma: Vec<OpId> = Vec::with_capacity(depth);
            let mut active_d2h: Vec<OpId> = Vec::with_capacity(max_d2h);
            let mut rng = XorShift64(0x9e37_79b9_7f4a_7c15 ^ (depth as u64));
            let mut epoch = 1u64;
            let mut checksum = 0u64;

            // Pre-fill active pipelines to steady-state depth before timing.
            let prefill_cmds = depth * 2;
            for i in 0..prefill_cmds {
                let prio = if i % 4 == 0 {
                    Priority::Prefetch
                } else {
                    Priority::Demand
                };
                let cmd = match i % 4 {
                    0 => ValidatedCommand::DiskToHost {
                        priority: prio,
                        extent: ext(4096),
                        host_offset: (i as u64) * 4096,
                        epoch,
                        completion_slot: Some((i & 63) as u32),
                        signal_value: (i as u64) + 1,
                    },
                    1 => ValidatedCommand::DiskToDev {
                        priority: prio,
                        extent: ext(4096),
                        host_offset: None,
                        device_offset: (i as u64) * 4096,
                        epoch,
                        completion_slot: Some((i & 63) as u32),
                        signal_value: (i as u64) + 1,
                    },
                    2 => ValidatedCommand::HostToDev {
                        priority: prio,
                        host_offset: (i as u64) * 4096,
                        device_offset: (i as u64) * 4096,
                        nbytes: 4096,
                        epoch,
                        completion_slot: Some((i & 63) as u32),
                        signal_value: (i as u64) + 1,
                    },
                    _ => ValidatedCommand::DevToHost {
                        priority: prio,
                        host_offset: (i as u64) * 4096,
                        device_offset: (i as u64) * 4096,
                        nbytes: 4096,
                        epoch,
                        completion_slot: Some((i & 63) as u32),
                        signal_value: (i as u64) + 1,
                    },
                };
                sched.enqueue(cmd);
            }
            while let Some(op) = sched.pop_next_io() {
                active_io.push(op.op_id);
            }
            sched.mark_io_flushed(active_io.len());
            while let Some(op) = sched.pop_next_dma() {
                active_dma.push(op.op_id);
            }
            while let Some(op) = sched.pop_next_d2h() {
                active_d2h.push(op.op_id);
            }

            let t0 = Instant::now();
            for step in 0..total_ops {
                let s = (step as u64) + 10_000;
                // Enqueue a realistic mix of fused bounce DiskToDev, DiskToHost, HostToDev, DevToHost.
                let prio = if (step & 3) == 0 {
                    Priority::Prefetch
                } else {
                    Priority::Demand
                };
                let cmd = match step & 3 {
                    0 => ValidatedCommand::DiskToHost {
                        priority: prio,
                        extent: ext(4096),
                        host_offset: s * 4096,
                        epoch,
                        completion_slot: Some((step & 63) as u32),
                        signal_value: s,
                    },
                    1 => ValidatedCommand::DiskToDev {
                        priority: prio,
                        extent: ext(4096),
                        host_offset: None,
                        device_offset: s * 4096,
                        epoch,
                        completion_slot: Some((step & 63) as u32),
                        signal_value: s,
                    },
                    2 => ValidatedCommand::HostToDev {
                        priority: prio,
                        host_offset: s * 4096,
                        device_offset: s * 4096,
                        nbytes: 4096,
                        epoch,
                        completion_slot: Some((step & 63) as u32),
                        signal_value: s,
                    },
                    _ => ValidatedCommand::DevToHost {
                        priority: prio,
                        host_offset: s * 4096,
                        device_offset: s * 4096,
                        nbytes: 4096,
                        epoch,
                        completion_slot: Some((step & 63) as u32),
                        signal_value: s,
                    },
                };
                sched.enqueue(cmd);

                // Complete out-of-order IO, DMA, D2H ops (hitting mid/tail positions in inflight sets).
                if active_io.len() >= depth / 2 {
                    let pick = rng.gen_range(active_io.len());
                    let id = active_io.swap_remove(pick);
                    if let Some(n) = sched.complete_io(id, true) {
                        checksum = checksum.wrapping_add(n.signal_value);
                    }
                }
                if active_dma.len() >= depth / 2 {
                    let pick = rng.gen_range(active_dma.len());
                    let id = active_dma.swap_remove(pick);
                    if let Some(n) = sched.complete_dma(id, true) {
                        checksum = checksum.wrapping_add(n.signal_value);
                    }
                }
                if active_d2h.len() >= (max_d2h / 2).max(1) {
                    let pick = rng.gen_range(active_d2h.len());
                    let id = active_d2h.swap_remove(pick);
                    if let Some(n) = sched.complete_d2h(id, true) {
                        checksum = checksum.wrapping_add(n.signal_value);
                    }
                }

                // Refill IO, flush newly popped SQEs, and refill DMA/D2H.
                let mut popped_io = 0usize;
                while let Some(op) = sched.pop_next_io() {
                    active_io.push(op.op_id);
                    popped_io += 1;
                }
                if popped_io > 0 {
                    checksum = checksum.wrapping_add(sched.mark_io_flushed(popped_io) as u64);
                }
                while let Some(op) = sched.pop_next_dma() {
                    active_dma.push(op.op_id);
                }
                while let Some(op) = sched.pop_next_d2h() {
                    active_d2h.push(op.op_id);
                }
                if (step & 255) == 255 {
                    epoch += 1;
                    checksum = checksum.wrapping_add(sched.advance_epoch(epoch));
                }
            }
            let elapsed = t0.elapsed();
            checksum = checksum
                .wrapping_add(sched.completed_cmds)
                .wrapping_add(sched.canceled_cmds)
                .wrapping_add(sched.inflight_io_count() as u64)
                .wrapping_add(sched.inflight_dma_count() as u64)
                .wrapping_add(sched.inflight_d2h_count() as u64);
            let _ = black_box(checksum);
            eprintln!(
                "BENCH {label}: ops={total_ops} elapsed_ms={:.3} ns_per_op={:.1} checksum={checksum}",
                elapsed.as_secs_f64() * 1e3,
                (elapsed.as_secs_f64() * 1e9) / (total_ops as f64),
            );
        }

        // 1. Production worker default depth (D16) + high-concurrency scaling rungs (D128..D1024).
        run_steady_depth("D16_prod", 16, 4, 16, 2, 100_000);
        run_steady_depth("D128", 128, 64, 64, 16, 60_000);
        run_steady_depth("D256", 256, 128, 128, 32, 40_000);
        run_steady_depth("D512", 512, 256, 256, 64, 25_000);
        run_steady_depth("D1024", 1024, 512, 512, 128, 15_000);

        // 2. Epoch-advance churn at production D16 with 256 queued background DMAs (no-alloc compaction).
        let mut sched = TransferScheduler::new(16, 4, 16, 4, 16).with_max_d2h(2);
        sched.start().unwrap();
        let mut epoch = 1u64;
        let mut checksum = 0u64;
        let rounds = 4_000usize;
        let t0 = Instant::now();
        for r in 0..rounds {
            for j in 0..64u64 {
                sched.enqueue(ValidatedCommand::HostToDev {
                    priority: if (j & 1) == 0 {
                        Priority::Prefetch
                    } else {
                        Priority::Warm
                    },
                    host_offset: j * 4096,
                    device_offset: j * 4096,
                    nbytes: 4096,
                    epoch: epoch + (j & 1),
                    completion_slot: None,
                    signal_value: (r as u64) * 64 + j,
                });
            }
            epoch += 1;
            checksum = checksum.wrapping_add(sched.advance_epoch(epoch));
        }
        let elapsed = t0.elapsed();
        checksum = checksum.wrapping_add(sched.canceled_cmds);
        let _ = black_box(checksum);
        eprintln!(
            "BENCH D16_epoch_churn: rounds={rounds} elapsed_ms={:.3} ns_per_round={:.1} checksum={checksum}",
            elapsed.as_secs_f64() * 1e3,
            (elapsed.as_secs_f64() * 1e9) / (rounds as f64),
        );
    }
}
