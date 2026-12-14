/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Per-rank threads that move checkpoint bytes between GPU ids and host slabs.
//!
//! Each thread makes its rank's context current, owns one stream at the lowest
//! priority and one blocking event, and receives jobs naming page ids, a state
//! slot, and slab addresses. The thread expands ids into device and host
//! addresses from its rank's geometry and the cross-rank [`Layout`], or from
//! its [`RankPart`] for the pool's device addresses, issues
//! batched copies of at most [`BATCH_BYTES`] and [`BATCH_ENTRIES`] per call,
//! records its event, sleeps until the event completes, and replies. A failure
//! is reported only after the stream has drained, so destination ids are
//! quiescent when the scheduler frees them. The model stream never waits on
//! these streams: host-observed completion orders later model work after the
//! copies. When a loaded model contains CUDA graphs with in-graph peer-to-peer
//! Copy Engine nodes, offload batches coordinate with those graphs through
//! [`super::CopyEngineGate`] so host copies never overlap peer-copy graphs on
//! the same devices while leaving single-GPU and non-peer-copy models ungated.
//!
//! Copies within one batch execute in no defined order, so a job may not name
//! a page id or a slab address twice: either would be two writes to one range
//! in one direction.
//!
//! Descriptor arrays are sized at startup for one window and one batch and
//! reused for every job; steady-state jobs allocate nothing on the GPU side
//! and only clone the job message per rank on the submitting thread.

use std::{
    cell::Cell,
    collections::{HashMap, HashSet, VecDeque},
    hash::{BuildHasherDefault, Hasher},
    sync::{
        Arc,
        mpsc::{self, Receiver, RecvTimeoutError, Sender, SyncSender, TrySendError},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

#[inline]
fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Zero-`unsafe` SplitMix64 hasher for internal transfer repeat-check overflow
/// tables (never externally controlled keys).
#[derive(Default)]
struct FastTransferHasher(u64);

impl FastTransferHasher {
    #[inline]
    fn fold(&mut self, word: u64) {
        self.0 = mix64(self.0 ^ word.wrapping_add(0x9e37_79b9_7f4a_7c15));
    }
}

impl Hasher for FastTransferHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.fold(u64::from(b));
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.fold(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.fold(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.fold(i as u64);
    }
}

type FastTransferSet<K> = HashSet<K, BuildHasherDefault<FastTransferHasher>>;

use flare_selene::{
    CLOSE_TIMEOUT, CacheGeometry, Direction, Error, Job, JobId, Layout, PageCopier, QUEUE_DEPTH,
    Reply, Result,
    geometry::{RankLayout, invalid},
    slab::{RankPart, SlabPool, WINDOW_PAGES},
};

mod codec;
mod gpu_codec;
#[cfg(test)]
pub(crate) use gpu_codec::GpuRankCodec;
use crate::cuda::{Event, Stream};

pub use crate::cuda::{BATCH_BYTES, BATCH_ENTRIES};

pub const NICE: i32 = 10;

pub struct Transfers {
    decode: Option<flare_selene::codec_copy::DecodeCounters>,
    profile: Option<[u8; 32]>,
    receive_profiles: Vec<[u8; 32]>,
    async_host_codec: Option<flare_selene::codec_copy::HostEncoder>,
    layout: Layout,
    ranks: Vec<RankThread>,
    receiver: Receiver<RankReply>,
    pending: HashMap<(JobId, u32), Pending>,
}

struct RankThread {
    sender: Option<SyncSender<Job>>,
    thread: Option<JoinHandle<()>>,
    /// Jobs sent to this rank whose replies have not been received.
    outstanding: usize,
}

struct RankReply {
    id: JobId,
    window: u32,
    rank: usize,
    result: Result<()>,
    bytes: u64,
    active_elapsed: Duration,
}

struct Pending {
    direction: Direction,
    remaining: usize,
    bytes: u64,
    error: Option<Error>,
    started: Instant,
    active_elapsed: Duration,
}

/// One contiguous copy of at most [`BATCH_BYTES`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Descriptor {
    pub destination: u64,
    pub source: u64,
    pub bytes: usize,
}

/// Expand a job's ids into copy descriptors for one rank: pages in job order
/// with planes in geometry order, then the row. A unit larger than
/// [`BATCH_BYTES`] becomes several descriptors. Ids outside the rank's
/// capacities, a null slab address, a page id or slab address named twice, or
/// more than [`WINDOW_PAGES`] pages are rejected without touching the driver.
///
/// `part` resolves a slab identity to this rank's GPU address, with the planes
/// at their offsets relative to the rank's first plane. Without a part, the
/// addresses describe an already GPU-addressable cross-rank record.
#[cfg(test)]
pub(crate) fn expand(
    geometry: &CacheGeometry,
    rank: &RankLayout,
    part: Option<&RankPart>,
    job: &Job,
    descriptors: &mut Vec<Descriptor>,
) -> Result<()> {
    expand_with_limit(geometry, rank, part, job, BATCH_BYTES, descriptors)
}

#[cfg(test)]
pub(crate) fn expand_with_limit(
    geometry: &CacheGeometry,
    rank: &RankLayout,
    part: Option<&RankPart>,
    job: &Job,
    max_batch_bytes: usize,
    descriptors: &mut Vec<Descriptor>,
) -> Result<()> {
    expand_with_limit_and_resolver(geometry, rank, part, None, job, max_batch_bytes, descriptors)
}

pub(super) fn resolve_row_unit_address(
    geometry: &CacheGeometry,
    row_resolver: Option<&dyn super::RowAddressResolver>,
    index: u64,
) -> Result<u64> {
    if index == 0 || index >= geometry.row_capacity {
        return Err(invalid(format!(
            "state slot {index} is outside the cache's live rows 1..{}",
            geometry.row_capacity
        )));
    }
    if let Some(resolver) = row_resolver
        && let Some(address) = resolver.resolve_row_address(index)?
    {
        return Ok(address);
    }
    Ok(geometry.row.unit_address(index))
}

pub(crate) fn expand_with_limit_and_resolver(
    geometry: &CacheGeometry,
    rank: &RankLayout,
    part: Option<&RankPart>,
    row_resolver: Option<&dyn super::RowAddressResolver>,
    job: &Job,
    max_batch_bytes: usize,
    descriptors: &mut Vec<Descriptor>,
) -> Result<()> {
    descriptors.clear();
    if job.pages.len() > WINDOW_PAGES {
        return Err(invalid(format!(
            "transfer job {} window {} names {} pages; a window holds at most {WINDOW_PAGES}",
            job.id.0,
            job.window,
            job.pages.len()
        )));
    }
    if rank.plane_offsets.len() != geometry.planes.len() {
        return Err(invalid(
            "record layout and cache geometry disagree on the plane count",
        ));
    }
    if (job.replication.pages || job.replication.row)
        && (job.direction != Direction::In || part.is_none())
    {
        return Err(invalid(
            "replicated shares require a registered pool and an inbound job",
        ));
    }
    reject_repeats(job)?;
    let row_descriptors = job.row.as_ref().map_or(0, |_| {
        if let Some(part) = part {
            let share = if job.replication.row {
                part.record_bytes()
            } else {
                geometry.page_record_bytes()
            };
            if share == 0 {
                0
            } else {
                geometry.row.unit_bytes.div_ceil(share) as usize
            }
        } else {
            1
        }
    });
    let min_descriptors = job
        .pages
        .len()
        .saturating_mul(geometry.planes.len())
        .saturating_add(row_descriptors);
    descriptors.reserve(min_descriptors);
    for (page, slab) in &job.pages {
        let id = u64::from(page.0);
        if id >= geometry.page_capacity {
            return Err(invalid(format!(
                "page id {id} is outside the cache's {} pages",
                geometry.page_capacity
            )));
        }
        let record = match part {
            Some(part) if job.replication.pages => part.replicated_page(*slab, rank.page_offset)?,
            Some(part) => part
                .page(*slab)?
                .ok_or_else(|| invalid("page slab is outside the transfer pool"))?,
            None => slab_address(*slab)? + rank.page_offset,
        };
        for (plane, offset) in geometry.planes.iter().zip(&rank.plane_offsets) {
            push_unit(
                job.direction,
                plane.unit_address(id),
                record + offset,
                plane.unit_bytes,
                max_batch_bytes,
                descriptors,
            );
        }
    }
    if let Some((slot, slots)) = &job.row {
        let index = u64::from(slot.0);
        let row_base = resolve_row_unit_address(geometry, row_resolver, index)?;
        if let Some(part) = part {
            let share = if job.replication.row {
                part.record_bytes()
            } else {
                geometry.page_record_bytes()
            };
            let pieces = geometry.row.unit_bytes.div_ceil(share) as usize;
            if slots.len() < pieces {
                return Err(invalid("row slots do not cover the row"));
            }
            for (piece, &slot) in slots.iter().take(pieces).enumerate() {
                let row = if job.replication.row {
                    part.replicated_page(slot, rank.page_offset)?
                } else {
                    part.page(slot)?
                        .ok_or_else(|| invalid("row slot is outside the transfer pool"))?
                };
                let offset = piece as u64 * share;
                push_unit(
                    job.direction,
                    row_base + offset,
                    row,
                    (geometry.row.unit_bytes - offset).min(share),
                    max_batch_bytes,
                    descriptors,
                );
            }
        } else {
            if slots.len() != 1 {
                return Err(invalid("an unmapped row needs one contiguous address"));
            }
            push_unit(
                job.direction,
                row_base,
                slab_address(slots[0])? + rank.row_offset,
                geometry.row.unit_bytes,
                max_batch_bytes,
                descriptors,
            );
        }
    }
    Ok(())
}

/// A page id or a slab address named twice would place two copies of one
/// range in a batch whose entries execute in no defined order.
///
/// Uses an inline scan for `<= 8` items, a zero-allocation stack open-addressed
/// table (`256` slots + 256-bit occupancy mask, handling all integer values
/// including `0` and `MAX` with zero sentinel collisions) for `<= 128` items
/// (covering every valid `WINDOW_PAGES == 64` job), and a defensive SplitMix64
/// `HashSet` fallback beyond `128`, preserving exact first-duplicate error order.
/// Note that [`expand_with_limit_and_resolver`] enforces `job.pages.len() <= WINDOW_PAGES`
/// (`64`) prior to calling `reject_repeats`, so the `> 128` page-id branch is a
/// defensive fallback for direct/unit callers or future larger windows.
fn reject_repeats(job: &Job) -> Result<()> {
    const STACK_TABLE_CAP: usize = 256;
    const STACK_TABLE_MASK: usize = STACK_TABLE_CAP - 1;
    const STACK_MAX_ITEMS: usize = 128;

    let page_count = job.pages.len();
    if page_count <= 8 {
        for (index, (page, _)) in job.pages.iter().enumerate() {
            if job.pages[..index]
                .iter()
                .any(|(earlier, _)| earlier == page)
            {
                return Err(invalid(format!(
                    "transfer job {} window {} names page id {} twice",
                    job.id.0, job.window, page.0
                )));
            }
        }
    } else if page_count <= STACK_MAX_ITEMS {
        let mut keys = [0u32; STACK_TABLE_CAP];
        let mut occupied = [0u64; STACK_TABLE_CAP / 64];
        for &(page, _) in &job.pages {
            let id = page.0;
            let mut idx = (mix64(u64::from(id)) as usize) & STACK_TABLE_MASK;
            loop {
                let word = &mut occupied[idx >> 6];
                let bit = 1u64 << (idx & 63);
                if (*word & bit) == 0 {
                    *word |= bit;
                    keys[idx] = id;
                    break;
                }
                if keys[idx] == id {
                    return Err(invalid(format!(
                        "transfer job {} window {} names page id {} twice",
                        job.id.0, job.window, id
                    )));
                }
                idx = (idx + 1) & STACK_TABLE_MASK;
            }
        }
    } else {
        // Defensive fallback: production `expand_with_limit_and_resolver` enforces
        // `job.pages.len() <= WINDOW_PAGES` (64) first, so this arm is only reached
        // by direct unit tests or if `WINDOW_PAGES` grows beyond `STACK_MAX_ITEMS`.
        let mut seen =
            FastTransferSet::with_capacity_and_hasher(page_count, BuildHasherDefault::default());
        for &(page, _) in &job.pages {
            if !seen.insert(page.0) {
                return Err(invalid(format!(
                    "transfer job {} window {} names page id {} twice",
                    job.id.0, job.window, page.0
                )));
            }
        }
    }

    let row_slots: &[usize] = job
        .row
        .as_ref()
        .map_or(&[], |(_, slots)| slots.as_slice());
    let total_slots = page_count.saturating_add(row_slots.len());
    if total_slots <= 8 {
        let slots = job.pages.iter().map(|(_, slot)| slot).chain(row_slots);
        for (index, slot) in slots.clone().enumerate() {
            if slots.clone().take(index).any(|earlier| earlier == slot) {
                return Err(invalid(format!(
                    "transfer job {} window {} names slot {slot:#x} twice",
                    job.id.0, job.window
                )));
            }
        }
    } else if total_slots <= STACK_MAX_ITEMS {
        let mut keys = [0usize; STACK_TABLE_CAP];
        let mut occupied = [0u64; STACK_TABLE_CAP / 64];
        let slots = job
            .pages
            .iter()
            .map(|&(_, slot)| slot)
            .chain(row_slots.iter().copied());
        for slot in slots {
            let mut idx = (mix64(slot as u64) as usize) & STACK_TABLE_MASK;
            loop {
                let word = &mut occupied[idx >> 6];
                let bit = 1u64 << (idx & 63);
                if (*word & bit) == 0 {
                    *word |= bit;
                    keys[idx] = slot;
                    break;
                }
                if keys[idx] == slot {
                    return Err(invalid(format!(
                        "transfer job {} window {} names slot {slot:#x} twice",
                        job.id.0, job.window
                    )));
                }
                idx = (idx + 1) & STACK_TABLE_MASK;
            }
        }
    } else {
        let mut seen =
            FastTransferSet::with_capacity_and_hasher(total_slots, BuildHasherDefault::default());
        for slot in job
            .pages
            .iter()
            .map(|&(_, slot)| slot)
            .chain(row_slots.iter().copied())
        {
            if !seen.insert(slot) {
                return Err(invalid(format!(
                    "transfer job {} window {} names slot {slot:#x} twice",
                    job.id.0, job.window
                )));
            }
        }
    }
    Ok(())
}

fn slab_address(slab: usize) -> Result<u64> {
    if slab == 0 {
        return Err(invalid("transfer job names a null slab address"));
    }
    Ok(slab as u64)
}

fn push_unit(
    direction: Direction,
    device: u64,
    host: u64,
    bytes: u64,
    max_batch_bytes: usize,
    descriptors: &mut Vec<Descriptor>,
) {
    let limit = max_batch_bytes.max(1) as u64;
    let mut offset = 0;
    while offset < bytes {
        let chunk = (bytes - offset).min(limit);
        let (destination, source) = match direction {
            Direction::Out => (host + offset, device + offset),
            Direction::In => (device + offset, host + offset),
        };
        descriptors.push(Descriptor {
            destination,
            source,
            bytes: chunk as usize,
        });
        offset += chunk;
    }
}

/// End of the longest run of descriptors from `start` that one batched copy may carry.
#[cfg(test)]
pub(crate) fn batch_end(descriptors: &[Descriptor], start: usize) -> usize {
    batch_end_with_limit(descriptors, start, BATCH_BYTES)
}

pub(crate) fn batch_end_with_limit(
    descriptors: &[Descriptor],
    start: usize,
    max_batch_bytes: usize,
) -> usize {
    let mut end = start;
    let mut bytes = 0;
    while end < descriptors.len()
        && end - start < BATCH_ENTRIES
        && bytes + descriptors[end].bytes <= max_batch_bytes
    {
        bytes += descriptors[end].bytes;
        end += 1;
    }
    end
}

pub(super) fn offload_priority(direction: Direction) -> super::OffloadPriority {
    match direction {
        Direction::In => super::OffloadPriority::Urgent,
        Direction::Out => super::OffloadPriority::Background,
    }
}

pub(super) fn copy_batch_limit(direction: Direction, gated: bool) -> usize {
    if gated && direction == Direction::Out {
        super::copy_gate::GATED_BACKGROUND_BATCH_BYTES.min(BATCH_BYTES)
    } else {
        BATCH_BYTES
    }
}

/// Per-`copy_batch` byte limit for raw DMA transfers, bounded by both the
/// attached [`super::CopyEngineGate`]'s priority quantum and CUDA's
/// [`BATCH_BYTES`] validation cap.
pub(super) fn raw_copy_batch_limit(
    direction: Direction,
    copy_gate: Option<&super::CopyEngineGate>,
) -> usize {
    match copy_gate {
        Some(gate) => gate
            .offload_quantum_bytes(offload_priority(direction))
            .min(BATCH_BYTES)
            .max(1),
        None => BATCH_BYTES,
    }
}

/// Maximum raw DMA bytes transferred under one [`super::copy_gate::OffloadBatchGuard`]
/// lease before releasing the gate back to waiting peer-copy graphs.
fn offload_lease_quantum_bytes(
    direction: Direction,
    copy_gate: &super::CopyEngineGate,
) -> usize {
    copy_gate
        .offload_quantum_bytes(offload_priority(direction))
        .max(1)
}

/// Estimated raw DMA footprint of `job` for lease-quantum coalescing.
///
/// Exact for local and shared DP-EP slab copies; conservative upper bound for
/// replicated remote-pool reads so a coalesced lease never exceeds its quantum.
fn raw_job_bytes(page_record_bytes: u64, row_bytes: u64, job: &Job) -> usize {
    let pages = job
        .pages
        .len()
        .saturating_mul(page_record_bytes.min(usize::MAX as u64) as usize);
    let row = if job.row.is_some() {
        row_bytes.min(usize::MAX as u64) as usize
    } else {
        0
    };
    pages.saturating_add(row)
}

/// Lower scheduling priority where the host permits it.
fn lower_priority() {
    crate::os::lower_priority(NICE);
}

/// Wait for every copy issued on `stream` so far, sleeping on `event` where it
/// can be recorded and spinning on the stream otherwise.
pub(super) fn drain_stream(stream: &Stream, event: &Event) {
    if stream.record(event).is_err() || event.synchronize().is_err() {
        let _ = stream.synchronize();
    }
}

/// Per-worker view of [`super::CopyEngineGate`] that accumulates time spent
/// blocked waiting for peer-copy graphs to yield so active transfer timing
/// excludes gate wait without changing call-site arity.
pub(super) struct TimedGate<'a> {
    gate: &'a super::CopyEngineGate,
    wait: Cell<Duration>,
}

impl<'a> TimedGate<'a> {
    pub(super) fn new(gate: &'a super::CopyEngineGate) -> Self {
        Self {
            gate,
            wait: Cell::new(Duration::ZERO),
        }
    }

    pub(super) fn enter_offload_batch(
        &self,
        priority: super::OffloadPriority,
    ) -> Result<super::copy_gate::OffloadBatchGuard<'a>> {
        let wait_started = Instant::now();
        let guard = self
            .gate
            .enter_offload_batch(priority)
            .map_err(|e| invalid(e.to_string()))?;
        self.wait
            .set(self.wait.get().saturating_add(wait_started.elapsed()));
        Ok(guard)
    }

    pub(super) fn try_enter_offload_batch(
        &self,
        priority: super::OffloadPriority,
    ) -> Result<Option<super::copy_gate::OffloadBatchGuard<'a>>> {
        self.gate
            .try_enter_offload_batch(priority)
            .map_err(|e| invalid(e.to_string()))
    }

    pub(super) fn would_wait_offload(&self, priority: super::OffloadPriority) -> Result<bool> {
        self.gate
            .would_wait_offload(priority)
            .map_err(|e| invalid(e.to_string()))
    }

    pub(super) fn wait(&self) -> Duration {
        self.wait.get()
    }
}

/// Sequences one or more batched Copy Engine transfers with optional [`TimedGate`]
/// coordination and automatic stream drain on error.
///
/// When `copy_gate` is `Some`, each [`Self::batch`] call acquires an offload lease and
/// synchronizes before releasing it (including on error). When `None`, batches enqueue
/// without intermediate syncs and [`Self::finish`] performs one sync at window end;
/// dropping before `finish` drains any already-enqueued ungated batches.
pub(super) struct GatedCopies<'a> {
    stream: &'a Stream,
    event: &'a Event,
    copy_gate: Option<&'a TimedGate<'a>>,
    priority: super::OffloadPriority,
    needs_drain: bool,
}

impl<'a> GatedCopies<'a> {
    pub(super) fn new(
        stream: &'a Stream,
        event: &'a Event,
        copy_gate: Option<&'a TimedGate<'a>>,
        direction: Direction,
    ) -> Self {
        Self {
            stream,
            event,
            copy_gate,
            priority: offload_priority(direction),
            needs_drain: false,
        }
    }

    /// # Safety
    /// Every `(destination, source, bytes)` entry must point to live, mapped,
    /// non-overlapping ranges valid for the duration of the copy.
    pub(super) unsafe fn batch(
        &mut self,
        destinations: &[u64],
        sources: &[u64],
        sizes: &[usize],
    ) -> Result<()> {
        if let Some(gate) = self.copy_gate {
            let _ce = gate.enter_offload_batch(self.priority)?;
            let result = (|| -> Result<()> {
                unsafe {
                    self.stream.copy_batch(destinations, sources, sizes)?;
                }
                self.stream.record(self.event)?;
                self.event.synchronize()?;
                Ok(())
            })();
            if result.is_err() {
                drain_stream(self.stream, self.event);
            }
            result
        } else {
            self.needs_drain = true;
            unsafe {
                self.stream.copy_batch(destinations, sources, sizes)?;
            }
            Ok(())
        }
    }

    pub(super) fn finish(mut self) -> Result<()> {
        if self.copy_gate.is_none() {
            self.stream.record(self.event)?;
            self.event.synchronize()?;
        }
        self.needs_drain = false;
        Ok(())
    }
}

impl Drop for GatedCopies<'_> {
    fn drop(&mut self) {
        if self.needs_drain {
            drain_stream(self.stream, self.event);
        }
    }
}

struct RankWorker {
    codec: Option<codec::RankCodec>,
    rank: usize,
    geometry: CacheGeometry,
    layout: RankLayout,
    /// Resolves slab identities to GPU addresses; without it host addresses are
    /// already GPU-addressable, as for memory registered with identical addresses.
    part: Option<RankPart>,
    /// Optional resolver for continuation-state rows stored in pinned host overflow.
    row_resolver: Option<Arc<dyn super::RowAddressResolver>>,
    copy_gate: Option<std::sync::Arc<super::CopyEngineGate>>,
    stream: Stream,
    event: Event,
    descriptors: Vec<Descriptor>,
    destinations: Vec<u64>,
    sources: Vec<u64>,
    sizes: Vec<usize>,
}

impl RankWorker {
    /// Bind the rank's context to the calling thread and size the descriptor
    /// arrays for one window and one batch.
    #[allow(clippy::too_many_arguments)]
    fn open(
        rank: usize,
        context: usize,
        device: i32,
        geometry: CacheGeometry,
        layout: RankLayout,
        decode: Option<flare_selene::codec_copy::DecodeCounters>,
        gpu_cubin: Option<std::sync::Arc<Vec<u8>>>,
        shared_gpu: Option<codec::SharedGpuCodecs>,
        copy_gate: Option<std::sync::Arc<super::CopyEngineGate>>,
        row_resolver: Option<Arc<dyn super::RowAddressResolver>>,
    ) -> Result<Self> {
        let stream = Stream::open_lowest_priority(context, device)?;
        let event = stream.blocking_event()?;
        let codec = decode
            .map(|counters| {
                codec::RankCodec::new(
                    rank,
                    context,
                    &stream,
                    &event,
                    &geometry,
                    counters,
                    gpu_cubin.as_deref().map(Vec::as_slice),
                    shared_gpu.as_ref(),
                )
            })
            .transpose()?;
        let min_batch_limit = raw_copy_batch_limit(Direction::Out, copy_gate.as_deref()) as u64;
        let chunks = |bytes: u64| bytes.div_ceil(min_batch_limit) as usize;
        let window = geometry
            .planes
            .iter()
            .map(|plane| chunks(plane.unit_bytes))
            .sum::<usize>()
            * WINDOW_PAGES
            + chunks(geometry.row.unit_bytes);
        Ok(Self {
            codec,
            rank,
            geometry,
            layout,
            part: None,
            row_resolver,
            copy_gate,
            stream,
            event,
            descriptors: Vec::with_capacity(window),
            destinations: Vec::with_capacity(BATCH_ENTRIES),
            sources: Vec::with_capacity(BATCH_ENTRIES),
            sizes: Vec::with_capacity(BATCH_ENTRIES),
        })
    }

    /// Issue every batch of the job, then wait for the last one; returns the bytes copied.
    fn run(&mut self, job: &Job, copy_gate: Option<&TimedGate<'_>>) -> Result<u64> {
        if let Some(window) = &job.codec {
            // Shared DP-EP stores use a single-rank record layout whose packed
            // packets are always indexed as logical rank 0 regardless of which
            // physical GPU rank captures or restores them.
            let codec_rank = if job.target_rank.is_some() {
                0
            } else {
                self.rank
            };
            return self
                .codec
                .as_mut()
                .ok_or_else(|| invalid("unqualified codec layout"))?
                .run(
                    codec_rank,
                    &self.geometry,
                    &self.layout,
                    self.row_resolver.as_deref(),
                    &self.stream,
                    &self.event,
                    copy_gate,
                    job,
                    window,
                );
        }
        let batch_limit = raw_copy_batch_limit(job.direction, copy_gate.map(|g| g.gate));
        expand_with_limit_and_resolver(
            &self.geometry,
            &self.layout,
            self.part.as_ref(),
            self.row_resolver.as_deref(),
            job,
            batch_limit,
            &mut self.descriptors,
        )?;
        let mut copies = GatedCopies::new(&self.stream, &self.event, copy_gate, job.direction);
        let mut start = 0;
        let mut bytes = 0u64;
        while start < self.descriptors.len() {
            let end = batch_end_with_limit(&self.descriptors, start, batch_limit);
            if end == start {
                return Err(invalid("copy descriptor exceeds the batch byte limit"));
            }
            self.destinations.clear();
            self.sources.clear();
            self.sizes.clear();
            for descriptor in &self.descriptors[start..end] {
                self.destinations.push(descriptor.destination);
                self.sources.push(descriptor.source);
                self.sizes.push(descriptor.bytes);
                bytes += descriptor.bytes as u64;
            }
            // SAFETY: Device ranges lie inside the rank's cache allocations by
            // the id checks in `expand`, and the submitting store keeps every
            // slab mapped, registered, and unchanged until this job's reply.
            unsafe {
                copies.batch(&self.destinations, &self.sources, &self.sizes)?;
            }
            start = end;
        }
        copies.finish()?;
        Ok(bytes)
    }

    /// Execute one raw (non-codec) transfer job under an optional held
    /// [`super::copy_gate::OffloadBatchGuard`] lease, keeping every lease
    /// bounded to `quantum` bytes and synchronizing the stream before return
    /// (and draining before releasing the lease on error).
    fn run_raw_coalesced<'g>(
        &mut self,
        job: &Job,
        gate: &'g super::CopyEngineGate,
        lease: &mut Option<super::copy_gate::OffloadBatchGuard<'g>>,
        leased_bytes: &mut usize,
        quantum: usize,
        gate_wait: &mut Duration,
    ) -> Result<u64> {
        let batch_limit = raw_copy_batch_limit(job.direction, Some(gate));
        expand_with_limit_and_resolver(
            &self.geometry,
            &self.layout,
            self.part.as_ref(),
            self.row_resolver.as_deref(),
            job,
            batch_limit,
            &mut self.descriptors,
        )?;
        if self.descriptors.is_empty() {
            return Ok(0);
        }
        let priority = offload_priority(job.direction);
        let mut start = 0;
        let mut bytes = 0u64;
        let result = (|| -> Result<u64> {
            while start < self.descriptors.len() {
                let end = batch_end_with_limit(&self.descriptors, start, batch_limit);
                if end == start {
                    return Err(invalid("copy descriptor exceeds the batch byte limit"));
                }
                self.destinations.clear();
                self.sources.clear();
                self.sizes.clear();
                let mut chunk_bytes = 0usize;
                for descriptor in &self.descriptors[start..end] {
                    self.destinations.push(descriptor.destination);
                    self.sources.push(descriptor.source);
                    self.sizes.push(descriptor.bytes);
                    chunk_bytes = chunk_bytes.saturating_add(descriptor.bytes);
                }
                if lease.is_some()
                    && *leased_bytes > 0
                    && leased_bytes.saturating_add(chunk_bytes) > quantum
                {
                    self.stream.record(&self.event)?;
                    self.event.synchronize()?;
                    *lease = None;
                    *leased_bytes = 0;
                }
                if lease.is_none() {
                    let wait_started = Instant::now();
                    let guard = gate
                        .enter_offload_batch(priority)
                        .map_err(|e| invalid(e.to_string()))?;
                    *gate_wait = gate_wait.saturating_add(wait_started.elapsed());
                    *lease = Some(guard);
                    *leased_bytes = 0;
                }
                // SAFETY: Device ranges lie inside the rank's cache allocations by
                // the id checks in `expand`, and the submitting store keeps every
                // slab mapped, registered, and unchanged until this job's reply.
                unsafe {
                    self.stream
                        .copy_batch(&self.destinations, &self.sources, &self.sizes)?;
                }
                *leased_bytes = leased_bytes.saturating_add(chunk_bytes);
                bytes += chunk_bytes as u64;
                start = end;
            }
            self.stream.record(&self.event)?;
            self.event.synchronize()?;
            Ok(bytes)
        })();
        if result.is_err() {
            // Drain GPU transfers before releasing the CopyEngineGate lease so
            // failed work cannot overlap subsequent peer-copy CUDA graphs.
            self.drain();
            *lease = None;
            *leased_bytes = 0;
        }
        result
    }

    /// Wait for every copy issued so far, sleeping on the blocking event where
    /// it can be recorded and spinning on the stream otherwise.
    fn drain(&self) {
        drain_stream(&self.stream, &self.event);
    }

    fn serve(mut self, jobs: Receiver<Job>, replies: Sender<RankReply>) {
        let rank = self.rank;
        let copy_gate = self.copy_gate.take();
        let page_record_bytes = self.geometry.page_record_bytes();
        let row_bytes = self.geometry.row.unit_bytes;
        serve_jobs_with_coalescing(
            rank,
            copy_gate.as_deref(),
            page_record_bytes,
            row_bytes,
            jobs,
            replies,
            |job, gate| match gate {
                JobGate::Single(timed_gate) => match self.run(job, timed_gate) {
                    Ok(bytes) => (Ok(()), bytes),
                    Err(error) => {
                        // Drain the stream before reporting, so destination ids
                        // are quiescent when the caller frees them.
                        self.drain();
                        (Err(error), 0)
                    }
                },
                JobGate::Coalesced {
                    gate,
                    lease,
                    leased_bytes,
                    quantum,
                    gate_wait,
                } => match self.run_raw_coalesced(
                    job,
                    gate,
                    lease,
                    leased_bytes,
                    quantum,
                    gate_wait,
                ) {
                    Ok(bytes) => (Ok(()), bytes),
                    Err(error) => (Err(error), 0),
                },
            },
        );
        self.drain();
    }
}

/// Gate coordination mode handed to one transfer job by [`serve_jobs_with_coalescing`].
enum JobGate<'g, 'a> {
    /// Standard single-job path (ungated, compressed codec, or TP quantum `<= BATCH_BYTES`).
    Single(Option<&'a TimedGate<'g>>),
    /// Coalesced raw-DMA path carrying a bounded-quantum [`super::copy_gate::OffloadBatchGuard`]
    /// across consecutive queued same-priority jobs.
    Coalesced {
        gate: &'g super::CopyEngineGate,
        lease: &'a mut Option<super::copy_gate::OffloadBatchGuard<'g>>,
        leased_bytes: &'a mut usize,
        quantum: usize,
        gate_wait: &'a mut Duration,
    },
}

/// Worker loop shared by production [`RankWorker::serve`] and CPU tests.
///
/// Measures active per-rank execution time starting after `job` is dequeued
/// from `jobs` and ending before sending [`RankReply`], subtracting any time
/// spent blocked in [`TimedGate::enter_offload_batch`] (or coalesced lease
/// acquisition). Queued inbound restores (`Direction::In`, urgent) are drained
/// ahead of queued outbound captures (`Direction::Out`, background) while
/// preserving strict FIFO order within each direction. When the attached
/// [`super::CopyEngineGate`] configures a per-turn quantum above
/// [`BATCH_BYTES`] (DP-EP), consecutive queued raw same-priority jobs share
/// one bounded [`super::copy_gate::OffloadBatchGuard`] lease up to `quantum`
/// bytes, and background bursts yield immediately after their current job when
/// any urgent inbound restore is queued locally or waiting at the gate.
fn serve_jobs_with_coalescing<'g, F>(
    rank: usize,
    copy_gate: Option<&'g super::CopyEngineGate>,
    page_record_bytes: u64,
    row_bytes: u64,
    jobs: Receiver<Job>,
    replies: Sender<RankReply>,
    mut execute: F,
) where
    F: FnMut(&Job, JobGate<'g, '_>) -> (Result<()>, u64),
{
    let mut urgent_queue: VecDeque<Job> = VecDeque::new();
    let mut background_queue: VecDeque<Job> = VecDeque::new();
    let mut channel_closed = false;

    let push_job = |job: Job, urgent: &mut VecDeque<Job>, background: &mut VecDeque<Job>| {
        if job.direction == Direction::In {
            urgent.push_back(job);
        } else {
            background.push_back(job);
        }
    };
    let drain_ready = |rx: &Receiver<Job>,
                       urgent: &mut VecDeque<Job>,
                       background: &mut VecDeque<Job>,
                       closed: &mut bool| {
        if *closed {
            return;
        }
        loop {
            match rx.try_recv() {
                Ok(job) => push_job(job, urgent, background),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    *closed = true;
                    break;
                }
            }
        }
    };

    loop {
        drain_ready(&jobs, &mut urgent_queue, &mut background_queue, &mut channel_closed);
        let job = match urgent_queue
            .pop_front()
            .or_else(|| background_queue.pop_front())
        {
            Some(job) => job,
            None if channel_closed => break,
            None => match jobs.recv() {
                Ok(first) => {
                    push_job(first, &mut urgent_queue, &mut background_queue);
                    drain_ready(&jobs, &mut urgent_queue, &mut background_queue, &mut channel_closed);
                    urgent_queue
                        .pop_front()
                        .or_else(|| background_queue.pop_front())
                        .expect("pushed at least one received job")
                }
                Err(_) => break,
            },
        };
        let can_coalesce = copy_gate.is_some_and(|gate| {
            job.codec.is_none() && offload_lease_quantum_bytes(job.direction, gate) > BATCH_BYTES
        });
        if !can_coalesce {
            let timed_gate = copy_gate.map(TimedGate::new);
            let started = Instant::now();
            let (result, bytes) = execute(&job, JobGate::Single(timed_gate.as_ref()));
            let gate_wait = timed_gate.as_ref().map_or(Duration::ZERO, TimedGate::wait);
            let active_elapsed = started.elapsed().saturating_sub(gate_wait);
            if replies
                .send(RankReply {
                    id: job.id,
                    window: job.window,
                    rank,
                    result,
                    bytes,
                    active_elapsed,
                })
                .is_err()
            {
                break;
            }
            continue;
        }

        let gate = copy_gate.expect("checked above");
        let priority = offload_priority(job.direction);
        let quantum = offload_lease_quantum_bytes(job.direction, gate);
        let mut lease: Option<super::copy_gate::OffloadBatchGuard<'g>> = None;
        let mut leased_bytes: usize = 0;
        let mut current = job;
        loop {
            let started = Instant::now();
            let mut gate_wait = Duration::ZERO;
            let (result, bytes) = execute(
                &current,
                JobGate::Coalesced {
                    gate,
                    lease: &mut lease,
                    leased_bytes: &mut leased_bytes,
                    quantum,
                    gate_wait: &mut gate_wait,
                },
            );
            let active_elapsed = started.elapsed().saturating_sub(gate_wait);
            let failed = result.is_err();
            if replies
                .send(RankReply {
                    id: current.id,
                    window: current.window,
                    rank,
                    result,
                    bytes,
                    active_elapsed,
                })
                .is_err()
            {
                drop(lease);
                return;
            }
            if failed || lease.is_none() || leased_bytes >= quantum || gate.is_poisoned() {
                break;
            }
            drain_ready(&jobs, &mut urgent_queue, &mut background_queue, &mut channel_closed);
            match priority {
                super::OffloadPriority::Urgent => {
                    let can_chain = urgent_queue.front().is_some_and(|next| {
                        next.codec.is_none()
                            && leased_bytes
                                .saturating_add(raw_job_bytes(page_record_bytes, row_bytes, next))
                                <= quantum
                    });
                    if can_chain {
                        current = urgent_queue.pop_front().expect("checked front");
                    } else {
                        break;
                    }
                }
                super::OffloadPriority::Background => {
                    if !urgent_queue.is_empty() || gate.has_urgent_waiting() {
                        break;
                    }
                    let can_chain = background_queue.front().is_some_and(|next| {
                        next.codec.is_none()
                            && leased_bytes
                                .saturating_add(raw_job_bytes(page_record_bytes, row_bytes, next))
                                <= quantum
                    });
                    if can_chain {
                        current = background_queue.pop_front().expect("checked front");
                    } else {
                        break;
                    }
                }
            }
        }
        drop(lease);
        if channel_closed && urgent_queue.is_empty() && background_queue.is_empty() {
            break;
        }
    }
}

/// Legacy single-job wrapper retained for CPU unit tests exercising non-coalesced paths.
#[cfg(test)]
fn serve_jobs<F>(
    rank: usize,
    copy_gate: Option<Arc<super::CopyEngineGate>>,
    jobs: Receiver<Job>,
    replies: Sender<RankReply>,
    mut execute: F,
) where
    F: FnMut(&Job, Option<&TimedGate<'_>>) -> (Result<()>, u64),
{
    for job in jobs {
        let timed_gate = copy_gate.as_deref().map(TimedGate::new);
        let started = Instant::now();
        let (result, bytes) = execute(&job, timed_gate.as_ref());
        let gate_wait = timed_gate.as_ref().map_or(Duration::ZERO, TimedGate::wait);
        let active_elapsed = started.elapsed().saturating_sub(gate_wait);
        let reply = RankReply {
            id: job.id,
            window: job.window,
            rank,
            result,
            bytes,
            active_elapsed,
        };
        if replies.send(reply).is_err() {
            break;
        }
    }
}

impl Transfers {
    #[allow(clippy::too_many_arguments)]
    fn start_parts(
        contexts: &[(usize, i32)],
        geometry: Vec<CacheGeometry>,
        layout: Layout,
        parts: Vec<Option<RankPart>>,
        gpu_cubins: &[std::sync::Arc<Vec<u8>>],
        shared_gpu: Option<codec::SharedGpuCodecs>,
        copy_gate: Option<std::sync::Arc<super::CopyEngineGate>>,
        row_resolvers: &[Option<Arc<dyn super::RowAddressResolver>>],
    ) -> Result<Self> {
        if contexts.is_empty() || contexts.len() != geometry.len() {
            return Err(invalid(format!(
                "transfer threads need one context per rank: {} contexts for {} ranks",
                contexts.len(),
                geometry.len()
            )));
        }
        debug_assert_eq!(parts.len(), geometry.len());
        let single_rank_record = layout.ranks.len() == 1 && geometry.len() > 1;
        let codec_geometry: &[CacheGeometry] = if single_rank_record {
            &geometry[..1]
        } else {
            &geometry[..]
        };
        let (reply_sender, receiver) = mpsc::channel();
        let profile = flare_selene::codec_copy::profile(codec_geometry);
        let is_gpu = codec_geometry
            .first()
            .is_some_and(|g| g.placement == flare_selene::offload::KvCompression::Gpu);
        let receive_profiles = flare_selene::codec_copy::receive_profiles(codec_geometry);
        let decode: Option<flare_selene::codec_copy::DecodeCounters> =
            profile.map(|_| Default::default());
        let async_host_codec = if !is_gpu && profile.is_some() {
            codec_geometry.first().and_then(|g| {
                let ([page, row], cpu_profile) = flare_selene::shared::codec_layout::plans_and_profile(
                    g,
                    flare_selene::shared::codec_layout::REVISION_CPU,
                )
                .ok()?;
                Some(flare_selene::codec_copy::HostEncoder {
                    profile: cpu_profile,
                    page: std::sync::Arc::new(page),
                    row: std::sync::Arc::new(row),
                    counters: decode.clone(),
                })
            })
        } else {
            None
        };
        let mut transfers = Self {
            decode,
            profile,
            receive_profiles,
            async_host_codec,
            layout,
            ranks: Vec::with_capacity(contexts.len()),
            receiver,
            pending: HashMap::new(),
        };
        for (rank, ((&(context, device), mut geometry), part)) in
            contexts.iter().zip(geometry).zip(parts).enumerate()
        {
            let layout = if single_rank_record {
                transfers.layout.ranks[0].clone()
            } else {
                transfers.layout.ranks[rank].clone()
            };
            if transfers.profile.is_none() {
                geometry.codec_fields.clear();
            }
            let (sender, jobs) = mpsc::sync_channel(QUEUE_DEPTH);
            let (ready_sender, ready) = mpsc::channel();
            let decode = transfers.decode.clone();
            let gpu_cubin = gpu_cubins
                .get(rank)
                .or_else(|| gpu_cubins.first())
                .cloned();
            let shared_gpu = shared_gpu.clone();
            let copy_gate = copy_gate.clone();
            let row_resolver = row_resolvers.get(rank).cloned().flatten();
            let replies = reply_sender.clone();
            let thread = std::thread::Builder::new()
                .name(format!("flare-offload-{rank}"))
                .spawn(move || {
                    let worker = match RankWorker::open(
                        rank,
                        context,
                        device,
                        geometry,
                        layout,
                        decode,
                        gpu_cubin,
                        shared_gpu,
                        copy_gate,
                        row_resolver,
                    ) {
                        Ok(mut worker) => {
                            worker.part = part;
                            worker
                        }
                        Err(error) => {
                            let _ = ready_sender.send(Err(error));
                            return;
                        }
                    };
                    lower_priority();
                    if ready_sender.send(Ok(())).is_err() {
                        return;
                    }
                    worker.serve(jobs, replies);
                })
                .map_err(|error| {
                    Error::caused_by(
                        format!("cannot spawn the offload thread for rank {rank}"),
                        error,
                    )
                })?;
            let worker = RankThread {
                sender: Some(sender),
                thread: Some(thread),
                outstanding: 0,
            };
            match ready.recv() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    return Err(invalid(format!("rank {rank} restore workspace: {error}")));
                }
                Err(_) => {
                    return Err(invalid(format!(
                        "offload thread for rank {rank} stopped during startup"
                    )));
                }
            }
            transfers.ranks.push(worker);
        }
        Ok(transfers)
    }
}

impl PageCopier for Transfers {
    fn decode_counters(&self) -> Option<flare_selene::codec_copy::DecodeCounters> {
        self.decode.clone()
    }

    fn codec_profile(&self) -> Option<[u8; 32]> {
        self.profile
    }

    fn codec_receive_profiles(&self) -> Vec<[u8; 32]> {
        self.receive_profiles.clone()
    }
    fn async_host_codec(&self) -> Option<flare_selene::codec_copy::HostEncoder> {
        self.async_host_codec.clone()
    }
    fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Queue the job on every rank without waiting.
    ///
    /// `Err` means no rank accepted the job and no reply follows: a rank's
    /// queue already holds [`QUEUE_DEPTH`] jobs, a thread has stopped, `close`
    /// ran, or the (id, window) pair is already in flight. After `Ok`, exactly
    /// one [`Reply`] follows from `poll`. A thread that stops between that
    /// check and its send counts as a failed rank reply: the ranks that did
    /// accept the job complete their copies and the reply carries the error.
    fn submit(&mut self, job: Job) -> Result<()> {
        let key = (job.id, job.window);
        if self.pending.contains_key(&key) {
            return Err(invalid(format!(
                "transfer job {} window {} is already in flight",
                job.id.0, job.window
            )));
        }
        if let Some(target_rank) = job.target_rank {
            let rank_count = self.ranks.len();
            let thread = self.ranks.get_mut(target_rank).ok_or_else(|| {
                invalid(format!(
                    "transfer job target rank {target_rank} is outside 0..{rank_count}"
                ))
            })?;
            if thread.sender.is_none()
                || thread.thread.as_ref().is_none_or(JoinHandle::is_finished)
            {
                return Err(invalid(format!(
                    "offload thread for rank {target_rank} has stopped"
                )));
            }
            if thread.outstanding >= QUEUE_DEPTH {
                return Err(invalid(format!(
                    "offload queue for rank {target_rank} holds {QUEUE_DEPTH} jobs"
                )));
            }
            let mut pending = Pending {
                direction: job.direction,
                remaining: 1,
                bytes: 0,
                error: None,
                started: Instant::now(),
                active_elapsed: Duration::ZERO,
            };
            if !thread.offer(target_rank, job, &mut pending) {
                return Err(pending
                    .error
                    .unwrap_or_else(|| invalid("target offload thread rejected the job")));
            }
            self.pending.insert(key, pending);
            return Ok(());
        }
        for (rank, thread) in self.ranks.iter().enumerate() {
            if thread.sender.is_none() || thread.thread.as_ref().is_none_or(JoinHandle::is_finished)
            {
                return Err(invalid(format!(
                    "offload thread for rank {rank} has stopped"
                )));
            }
            if thread.outstanding >= QUEUE_DEPTH {
                return Err(invalid(format!(
                    "offload queue for rank {rank} holds {QUEUE_DEPTH} jobs"
                )));
            }
        }
        let mut pending = Pending {
            direction: job.direction,
            remaining: self.ranks.len(),
            bytes: 0,
            error: None,
            started: Instant::now(),
            active_elapsed: Duration::ZERO,
        };
        let mut accepted = 0;
        if let Some((last, rest)) = self.ranks.split_last_mut() {
            for (rank, thread) in rest.iter_mut().enumerate() {
                accepted += usize::from(thread.offer(rank, job.clone(), &mut pending));
            }
            accepted += usize::from(last.offer(rest.len(), job, &mut pending));
        }
        if accepted == 0 {
            return Err(pending
                .error
                .unwrap_or_else(|| invalid("no offload threads are running")));
        }
        self.pending.insert(key, pending);
        Ok(())
    }

    /// Collect replies whose every rank has completed.
    fn poll(&mut self, replies: &mut Vec<Reply>) {
        while let Ok(reply) = self.receiver.try_recv() {
            self.absorb(reply, replies);
        }
    }

    fn in_flight(&self) -> usize {
        self.pending.len()
    }

    /// Wait up to [`CLOSE_TIMEOUT`] for outstanding jobs, discarding their
    /// replies, then stop and join every thread. Jobs still outstanding at
    /// the timeout leave the threads running and are reported as an error;
    /// dropping `Transfers` joins the threads once those jobs finish.
    fn close(&mut self) -> Result<()> {
        let deadline = Instant::now() + CLOSE_TIMEOUT;
        let mut discarded = Vec::new();
        while !self.pending.is_empty() {
            let wait = deadline.saturating_duration_since(Instant::now());
            match self.receiver.recv_timeout(wait) {
                Ok(reply) => self.absorb(reply, &mut discarded),
                Err(RecvTimeoutError::Timeout) => {
                    return Err(invalid(format!(
                        "{} transfer jobs did not complete within {:?}",
                        self.pending.len(),
                        CLOSE_TIMEOUT
                    )));
                }
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        for rank in &mut self.ranks {
            rank.sender.take();
        }
        let mut stopped = Vec::new();
        for (rank, thread) in self.ranks.iter_mut().enumerate() {
            if thread
                .thread
                .take()
                .is_some_and(|thread| thread.join().is_err())
            {
                stopped.push(rank);
            }
        }
        if !stopped.is_empty() {
            return Err(invalid(format!(
                "offload threads for ranks {stopped:?} panicked"
            )));
        }
        if !self.pending.is_empty() {
            return Err(invalid(format!(
                "offload threads stopped with {} transfer jobs outstanding",
                self.pending.len()
            )));
        }
        Ok(())
    }
}

impl Transfers {
    fn absorb(&mut self, reply: RankReply, replies: &mut Vec<Reply>) {
        if let Some(thread) = self.ranks.get_mut(reply.rank) {
            thread.outstanding = thread.outstanding.saturating_sub(1);
        }
        let key = (reply.id, reply.window);
        let Some(pending) = self.pending.get_mut(&key) else {
            return;
        };
        pending.bytes += reply.bytes;
        match reply.result {
            Ok(()) => {
                // Ranks run on independent worker threads and CopyEngineGate may
                // release a late-arriving rank in a subsequent wave, so taking the
                // slowest rank is an allocation-free concurrent-wave approximation
                // of parallel multi-rank active copy duration.
                pending.active_elapsed = pending.active_elapsed.max(reply.active_elapsed);
            }
            Err(error) => {
                pending.error.get_or_insert(error);
            }
        }
        pending.remaining = pending.remaining.saturating_sub(1);
        if pending.remaining > 0 {
            return;
        }
        if let Some(pending) = self.pending.remove(&key) {
            let active_elapsed = pending.error.is_none().then_some(pending.active_elapsed);
            replies.push(Reply {
                id: reply.id,
                window: reply.window,
                direction: pending.direction,
                result: pending.error.map_or(Ok(()), Err),
                bytes: pending.bytes,
                elapsed: pending.started.elapsed(),
                active_elapsed,
            });
        }
    }
}

impl RankThread {
    /// Send without blocking; a refusal is recorded on `pending` as this rank's reply.
    fn offer(&mut self, rank: usize, job: Job, pending: &mut Pending) -> bool {
        let refusal = match self.sender.as_ref().map(|sender| sender.try_send(job)) {
            Some(Ok(())) => {
                self.outstanding += 1;
                return true;
            }
            Some(Err(TrySendError::Full(_))) => "its queue is full",
            Some(Err(TrySendError::Disconnected(_))) | None => "its thread has stopped",
        };
        pending.remaining = pending.remaining.saturating_sub(1);
        pending.error.get_or_insert_with(|| {
            invalid(format!(
                "rank {rank} did not accept the transfer job: {refusal}"
            ))
        });
        false
    }
}

impl Drop for Transfers {
    fn drop(&mut self) {
        for rank in &mut self.ranks {
            rank.sender.take();
        }
        for rank in &mut self.ranks {
            if let Some(thread) = rank.thread.take() {
                let _ = thread.join();
            }
        }
    }
}

#[cfg(test)]
mod lifecycle_tests;

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "runtime-core")]
    use flare_selene::testing::pattern as fill;
    use flare_selene::{
        PageId, StateSlotId,
        testing::{geometry, rank_part},
    };

    fn job(direction: Direction) -> Job {
        Job {
            target_rank: None,
            codec: None,
            replication: Default::default(),
            id: JobId(9),
            window: 2,
            direction,
            pages: vec![(PageId(5), 0x10000), (PageId(7), 0x20000)],
            row: Some((StateSlotId(3), vec![0x30000])),
        }
    }

    #[test]
    fn replicated_restores_fan_out_packed_pages_and_rows_through_device_aliases() {
        let geometry = vec![geometry(64, &[("kv", 4096)], 24576); 2];
        let layout = Layout::new(&geometry).unwrap();
        let device = 0x200000;
        let pool = flare_selene::slab::SlabPool::new(layout.page_record_bytes, 8, 0).unwrap();
        let host = pool.slot_address(flare_selene::slab::Slot(0));
        let parts = pool.registered_parts(&layout, device);
        let mut job = Job {
            target_rank: None,
            codec: None,
            id: JobId(1),
            window: 0,
            direction: Direction::In,
            replication: Default::default(),
            pages: vec![(PageId(5), host)],
            row: Some((StateSlotId(3), (1..=6).map(|i| host + i * 8192).collect())),
        };
        for pages in [false, true] {
            for row in [false, true] {
                job.replication = flare_selene::record::Replication { pages, row };
                for rank in 0..2 {
                    let mut descriptors = Vec::new();
                    expand(
                        &geometry[rank],
                        &layout.ranks[rank],
                        Some(&parts[rank]),
                        &job,
                        &mut descriptors,
                    )
                    .unwrap();
                    let offset = layout.ranks[rank].page_offset;
                    assert_eq!(
                        descriptors[0].source,
                        device + if pages { 0 } else { offset }
                    );
                    assert_eq!(
                        descriptors[0].destination,
                        geometry[rank].planes[0].unit_address(5)
                    );
                    let stride = if row { 8192 } else { 4096 };
                    assert_eq!(descriptors.len() as u64, 1 + 24576 / stride);
                    for (piece, descriptor) in descriptors[1..].iter().enumerate() {
                        assert_eq!(
                            descriptor.source,
                            device + 8192 * (piece as u64 + 1) + if row { 0 } else { offset }
                        );
                        assert_eq!(
                            descriptor.destination,
                            geometry[rank].row.unit_address(3) + stride * piece as u64
                        );
                        assert_eq!(descriptor.bytes, stride as usize);
                    }
                }
            }
        }
        assert!(expand(&geometry[0], &layout.ranks[0], None, &job, &mut Vec::new()).is_err());
        job.direction = Direction::Out;
        assert!(
            expand(
                &geometry[0],
                &layout.ranks[0],
                Some(&parts[0]),
                &job,
                &mut Vec::new()
            )
            .is_err()
        );
    }

    #[test]
    fn registered_parts_use_device_aliases_with_cross_rank_record_strides() {
        let ranks = [
            geometry(64, &[("kv", 8192), ("selector", 100)], 10_000),
            geometry(64, &[("kv", 4096), ("selector", 200)], 5000),
        ];
        let layout = Layout::new(&ranks).unwrap();
        let pool =
            SlabPool::new(layout.page_record_bytes, layout.record_slots(3, true) + layout.row_slots(), 0).unwrap();
        assert!(pool.device_parts(&layout).is_err());
        let device = 0x2_0420_0000;
        let parts = pool.registered_parts(&layout, device);
        let pages: Vec<_> = (0..3).map(|_| pool.allocate_page().unwrap()).collect();
        let rows: Vec<_> = (0..2).map(|_| pool.allocate_page().unwrap()).collect();
        for (rank, part) in parts.iter().enumerate() {
            let mut job = Job {
                target_rank: None,
                codec: None,
                replication: Default::default(),
                id: JobId(1),
                window: 0,
                direction: Direction::Out,
                pages: vec![(PageId(5), pool.slot_address(pages[2]))],
                row: Some((StateSlotId(3), vec![pool.slot_address(rows[1])])),
            };
            let mut outbound = Vec::new();
            expand(
                &ranks[rank],
                &layout.ranks[rank],
                Some(part),
                &job,
                &mut outbound,
            )
            .unwrap();
            let page = device + 2 * layout.page_record_bytes + layout.ranks[rank].page_offset;
            let row = device + 4 * layout.page_record_bytes + layout.ranks[rank].page_offset;
            assert_eq!(
                outbound.iter().map(|d| d.destination).collect::<Vec<_>>(),
                vec![page, page + ranks[rank].planes[0].padded_bytes(), row]
            );
            job.direction = Direction::In;
            let mut inbound = Vec::new();
            expand(
                &ranks[rank],
                &layout.ranks[rank],
                Some(part),
                &job,
                &mut inbound,
            )
            .unwrap();
            for (out, incoming) in outbound.iter().zip(&inbound) {
                assert_eq!(
                    (incoming.source, incoming.destination, incoming.bytes),
                    (out.destination, out.source, out.bytes)
                );
            }
        }
    }

    #[test]
    fn row_resolver_redirects_virtual_host_snapshot_rows_for_mapped_and_unmapped_transfers() {
        struct FixedResolver {
            execution_rows: u32,
            host_rows: u32,
            base: u64,
            row_bytes: usize,
        }
        impl super::super::RowAddressResolver for FixedResolver {
            fn resolve_row_address(&self, row_index: u64) -> flare_selene::Result<Option<u64>> {
                if row_index < u64::from(self.execution_rows) {
                    return Ok(None);
                }
                let slot = row_index - u64::from(self.execution_rows);
                if slot >= u64::from(self.host_rows) {
                    return Err(invalid("virtual row out of range"));
                }
                Ok(Some(self.base + slot * self.row_bytes as u64))
            }
            fn execution_rows(&self) -> u32 {
                self.execution_rows
            }
            fn host_rows(&self) -> u32 {
                self.host_rows
            }
            fn usable_kv_pages(&self) -> u32 {
                64
            }
            fn row_bytes(&self) -> usize {
                self.row_bytes
            }
        }

        let mut rank = geometry(64, &[("kv", 4096)], 12_288);
        rank.row_capacity = 20;
        let ranks = [rank];
        let layout = Layout::new(&ranks).unwrap();
        let resolver = FixedResolver {
            execution_rows: 10,
            host_rows: 10,
            base: 0x7_0000_0000,
            row_bytes: 12_288,
        };

        // Execution row (< 10) keeps GPU state_pool address; virtual row (12 = host slot 2)
        // resolves to the pinned host UVA address for both Out and In directions.
        for (slot_id, expected_row_addr) in [
            (3u32, ranks[0].row.unit_address(3)),
            (12u32, 0x7_0000_0000 + 2 * 12_288),
        ] {
            let job = Job {
                target_rank: None,
                codec: None,
                replication: Default::default(),
                id: JobId(7),
                window: 0,
                direction: Direction::Out,
                pages: vec![(PageId(4), 0x10000)],
                row: Some((StateSlotId(slot_id), vec![0x30000])),
            };
            let mut descriptors = Vec::new();
            expand_with_limit_and_resolver(
                &ranks[0],
                &layout.ranks[0],
                None,
                Some(&resolver),
                &job,
                BATCH_BYTES,
                &mut descriptors,
            )
            .unwrap();
            assert_eq!(descriptors.len(), 2);
            assert_eq!(descriptors[0].source, ranks[0].planes[0].unit_address(4));
            assert_eq!(descriptors[1].source, expected_row_addr);
            assert_eq!(descriptors[1].bytes, 12_288);
        }

        // Mapped RankPart pieces slice the resolved virtual row address across slab slots.
        let pool = SlabPool::new(layout.page_record_bytes, 8, 0).unwrap();
        let host = pool.slot_address(flare_selene::slab::Slot(0));
        let parts = pool.registered_parts(&layout, 0x9000_0000);
        let mapped_job = Job {
            target_rank: None,
            codec: None,
            replication: Default::default(),
            id: JobId(8),
            window: 0,
            direction: Direction::In,
            pages: vec![(PageId(2), host)],
            row: Some((
                StateSlotId(15),
                (1..=3).map(|i| host + i * 4096).collect(),
            )),
        };
        let mut mapped_desc = Vec::new();
        expand_with_limit_and_resolver(
            &ranks[0],
            &layout.ranks[0],
            Some(&parts[0]),
            Some(&resolver),
            &mapped_job,
            BATCH_BYTES,
            &mut mapped_desc,
        )
        .unwrap();
        assert_eq!(mapped_desc.len(), 4);
        let expected_base = 0x7_0000_0000 + 5 * 12_288;
        for (piece, desc) in mapped_desc[1..].iter().enumerate() {
            assert_eq!(desc.destination, expected_base + piece as u64 * 4096);
            assert_eq!(desc.bytes, 4096);
        }

        // Row outside row_capacity fails closed.
        let bad_job = Job {
            target_rank: None,
            row: Some((StateSlotId(20), vec![0x30000])),
            ..mapped_job
        };
        assert!(
            expand_with_limit_and_resolver(
                &ranks[0],
                &layout.ranks[0],
                None,
                Some(&resolver),
                &bad_job,
                BATCH_BYTES,
                &mut Vec::new(),
            )
            .is_err()
        );
    }

    #[test]
    fn expansion_addresses_every_plane_and_the_row() {
        let ranks = [
            geometry(64, &[("k", 8192), ("v", 8192), ("sel", 100)], 10_000),
            geometry(64, &[("k", 8192), ("v", 8192), ("sel", 100)], 10_000),
        ];
        let layout = Layout::new(&ranks).unwrap();
        let mut descriptors = Vec::new();
        expand(
            &ranks[1],
            &layout.ranks[1],
            None,
            &job(Direction::Out),
            &mut descriptors,
        )
        .unwrap();
        assert_eq!(descriptors.len(), 7);
        let rank = &layout.ranks[1];
        for (page, (id, slab)) in [(5u64, 0x10000u64), (7, 0x20000)].into_iter().enumerate() {
            for (plane, geometry) in ranks[1].planes.iter().enumerate() {
                assert_eq!(
                    descriptors[page * 3 + plane],
                    Descriptor {
                        destination: slab + rank.page_offset + rank.plane_offsets[plane],
                        source: geometry.unit_address(id),
                        bytes: geometry.unit_bytes as usize,
                    }
                );
            }
        }
        assert_eq!(
            descriptors[6],
            Descriptor {
                destination: 0x30000 + rank.row_offset,
                source: ranks[1].row.unit_address(3),
                bytes: 10_000,
            }
        );
        let outbound = descriptors.clone();
        expand(
            &ranks[1],
            &layout.ranks[1],
            None,
            &job(Direction::In),
            &mut descriptors,
        )
        .unwrap();
        for (inbound, outbound) in descriptors.iter().zip(&outbound) {
            assert_eq!(inbound.destination, outbound.source);
            assert_eq!(inbound.source, outbound.destination);
            assert_eq!(inbound.bytes, outbound.bytes);
        }
        let total: usize = descriptors.iter().map(|d| d.bytes).sum();
        assert_eq!(total as u64, 2 * ranks[1].page_bytes() + 10_000);
    }

    #[test]
    fn expansion_places_split_slabs_in_the_rank_part_and_rejects_other_pools() {
        let ranks = [
            geometry(64, &[("k", 8192), ("v", 8192), ("sel", 100)], 10_000),
            geometry(64, &[("k", 8192), ("v", 8192), ("sel", 100)], 10_000),
        ];
        let layout = Layout::new(&ranks).unwrap();
        let rank = &layout.ranks[1];
        let page_part = 20480usize;
        let page_record = layout.page_record_bytes as usize;
        let start = 0x7e00_0000_0000usize;
        let page_base = 0x7e00_0100_0000usize;
        let part = rank_part(
            start..start + (8 << 20),
            (page_record, 10, page_base, page_part),
        );
        let rows = start + 8 * page_record;
        let job = Job {
            target_rank: None,
            codec: None,
            replication: Default::default(),
            id: JobId(4),
            window: 0,
            direction: Direction::Out,
            pages: vec![
                (PageId(5), start + 3 * page_record),
                (PageId(7), start + 4 * page_record),
            ],
            row: Some((StateSlotId(3), vec![rows + page_record])),
        };
        let mut descriptors = Vec::new();
        expand(&ranks[1], rank, Some(&part), &job, &mut descriptors).unwrap();
        assert_eq!(descriptors.len(), 7);
        let records = [
            (5u64, (page_base + 3 * page_part) as u64),
            (7, (page_base + 4 * page_part) as u64),
        ];
        for (page, (id, record)) in records.into_iter().enumerate() {
            for (plane, geometry) in ranks[1].planes.iter().enumerate() {
                assert_eq!(
                    descriptors[page * 3 + plane],
                    Descriptor {
                        destination: record + rank.plane_offsets[plane],
                        source: geometry.unit_address(id),
                        bytes: geometry.unit_bytes as usize,
                    }
                );
            }
        }
        assert_eq!(
            descriptors[6],
            Descriptor {
                destination: (page_base + 9 * page_part) as u64,
                source: ranks[1].row.unit_address(3),
                bytes: 10_000,
            }
        );
        let mut inside = job.clone();
        inside.pages[1].1 = start + 4096;
        let error = expand(&ranks[1], rank, Some(&part), &inside, &mut descriptors)
            .unwrap_err()
            .to_string();
        assert!(error.contains("not a slot"), "{error}");
        let mut crossed = job.clone();
        crossed.row = Some((StateSlotId(3), vec![start + 3 * page_record]));
        let error = expand(&ranks[1], rank, Some(&part), &crossed, &mut descriptors)
            .unwrap_err()
            .to_string();
        assert!(error.contains("twice"), "{error}");
        let mut outside = job.clone();
        outside.pages[1].1 = 0x10000;
        assert!(expand(&ranks[1], rank, Some(&part), &outside, &mut descriptors).is_err());
        outside = job;
        outside.row = Some((StateSlotId(3), vec![0x10000]));
        assert!(expand(&ranks[1], rank, Some(&part), &outside, &mut descriptors).is_err());
    }

    #[test]
    fn expansion_rejects_bad_ids_null_slabs_and_oversize_windows() {
        let ranks = [geometry(64, &[("k", 8192)], 4096)];
        let layout = Layout::new(&ranks).unwrap();
        let mut descriptors = Vec::new();
        let mut bad_page = job(Direction::Out);
        bad_page.pages[1].0 = PageId(ranks[0].page_capacity as u32);
        assert!(
            expand(
                &ranks[0],
                &layout.ranks[0],
                None,
                &bad_page,
                &mut descriptors
            )
            .is_err()
        );
        let mut bad_slot = job(Direction::Out);
        bad_slot.row = Some((StateSlotId(ranks[0].row_capacity as u32), vec![0x30000]));
        assert!(
            expand(
                &ranks[0],
                &layout.ranks[0],
                None,
                &bad_slot,
                &mut descriptors
            )
            .is_err()
        );
        let mut null_slot = job(Direction::Out);
        null_slot.row = Some((StateSlotId(0), vec![0x30000]));
        assert!(
            expand(
                &ranks[0],
                &layout.ranks[0],
                None,
                &null_slot,
                &mut descriptors
            )
            .is_err()
        );
        null_slot.direction = Direction::In;
        assert!(
            expand(
                &ranks[0],
                &layout.ranks[0],
                None,
                &null_slot,
                &mut descriptors
            )
            .is_err()
        );
        let mut null_slab = job(Direction::In);
        null_slab.pages[0].1 = 0;
        assert!(
            expand(
                &ranks[0],
                &layout.ranks[0],
                None,
                &null_slab,
                &mut descriptors
            )
            .is_err()
        );
        let mut wide = job(Direction::Out);
        wide.pages = (0..=WINDOW_PAGES as u32)
            .map(|id| (PageId(id), 0x100000 + id as usize * 0x10000))
            .collect();
        assert!(expand(&ranks[0], &layout.ranks[0], None, &wide, &mut descriptors).is_err());
        wide.pages.pop();
        expand(&ranks[0], &layout.ranks[0], None, &wide, &mut descriptors).unwrap();
        assert_eq!(descriptors.len(), WINDOW_PAGES + 1);
        let mut empty = job(Direction::Out);
        empty.pages.clear();
        empty.row = None;
        expand(&ranks[0], &layout.ranks[0], None, &empty, &mut descriptors).unwrap();
        assert!(descriptors.is_empty());
    }

    #[test]
    fn expansion_rejects_repeated_page_ids_and_slabs() {
        let ranks = [geometry(64, &[("k", 8192)], 4096)];
        let layout = Layout::new(&ranks).unwrap();
        let mut descriptors = Vec::new();
        let mut check = |job: &Job| {
            expand(&ranks[0], &layout.ranks[0], None, job, &mut descriptors)
                .map_err(|error| error.to_string())
        };
        for direction in [Direction::Out, Direction::In] {
            let mut repeated_id = job(direction);
            repeated_id.pages[1].0 = repeated_id.pages[0].0;
            let error = check(&repeated_id).unwrap_err();
            assert!(error.contains("page id 5 twice"), "{error}");
            let mut repeated_slab = job(direction);
            repeated_slab.pages[1].1 = repeated_slab.pages[0].1;
            let error = check(&repeated_slab).unwrap_err();
            assert!(error.contains("transfer job 9 window 2 names slot 0x10000 twice"), "{error}");
            let mut row_on_page_slab = job(direction);
            row_on_page_slab.row = Some((StateSlotId(3), vec![0x20000]));
            let error = check(&row_on_page_slab).unwrap_err();
            assert!(error.contains("transfer job 9 window 2 names slot 0x20000 twice"), "{error}");
            check(&job(direction)).unwrap();
        }
    }

    #[test]
    fn units_larger_than_a_batch_split_and_batches_respect_both_bounds() {
        let row = 2 * BATCH_BYTES as u64 + 4096;
        let ranks = [geometry(64, &[("k", 8192)], row)];
        let layout = Layout::new(&ranks).unwrap();
        let mut descriptors = Vec::new();
        let mut only_row = job(Direction::Out);
        only_row.pages.clear();
        expand(
            &ranks[0],
            &layout.ranks[0],
            None,
            &only_row,
            &mut descriptors,
        )
        .unwrap();
        let base = ranks[0].row.unit_address(3);
        assert_eq!(
            descriptors
                .iter()
                .map(|d| (d.source - base, d.destination - 0x30000, d.bytes))
                .collect::<Vec<_>>(),
            [
                (0, 0, BATCH_BYTES),
                (BATCH_BYTES as u64, BATCH_BYTES as u64, BATCH_BYTES),
                (2 * BATCH_BYTES as u64, 2 * BATCH_BYTES as u64, 4096),
            ]
        );
        assert_eq!(batch_end(&descriptors, 0), 1);
        assert_eq!(batch_end(&descriptors, 1), 2);
        assert_eq!(batch_end(&descriptors, 2), 3);
        assert_eq!(batch_end(&descriptors, 3), 3);
        let unit = |bytes| Descriptor {
            destination: 0,
            source: 0,
            bytes,
        };
        let halves = [
            unit(BATCH_BYTES / 2),
            unit(BATCH_BYTES / 2),
            unit(1),
            unit(BATCH_BYTES),
        ];
        assert_eq!(batch_end(&halves, 0), 2);
        assert_eq!(batch_end(&halves, 2), 3);
        assert_eq!(batch_end(&halves, 3), 4);
        let many = vec![unit(1); BATCH_ENTRIES + 5];
        assert_eq!(batch_end(&many, 0), BATCH_ENTRIES);
        assert_eq!(batch_end(&many, BATCH_ENTRIES), BATCH_ENTRIES + 5);
    }

    fn detached(ranks: usize) -> (Transfers, Sender<RankReply>) {
        let (sender, receiver) = mpsc::channel();
        let layout = Layout::new(&[geometry(64, &[("k", 8192)], 4096)]).unwrap();
        let transfers = Transfers {
            decode: None,
            profile: None,
            receive_profiles: Vec::new(),
            async_host_codec: None,
            layout,
            ranks: (0..ranks)
                .map(|_| RankThread {
                    sender: None,
                    thread: None,
                    outstanding: 1,
                })
                .collect(),
            receiver,
            pending: HashMap::new(),
        };
        (transfers, sender)
    }

    #[test]
    fn poll_merges_rank_replies_and_keeps_the_first_error() {
        let (mut transfers, sender) = detached(2);
        for (id, window) in [(JobId(1), 0), (JobId(1), 1)] {
            transfers.pending.insert(
                (id, window),
                Pending {
                    direction: Direction::Out,
                    remaining: 2,
                    bytes: 0,
                    error: None,
                    started: Instant::now(),
                    active_elapsed: Duration::ZERO,
                },
            );
        }
        let reply = |id, window, rank, result, bytes, active_elapsed| RankReply {
            id,
            window,
            rank,
            result,
            bytes,
            active_elapsed,
        };
        let mut replies = Vec::new();
        sender
            .send(reply(JobId(1), 0, 1, Ok(()), 100, Duration::from_millis(2)))
            .unwrap();
        sender
            .send(reply(JobId(1), 1, 0, Ok(()), 7, Duration::from_millis(5)))
            .unwrap();
        transfers.poll(&mut replies);
        assert!(replies.is_empty());
        assert_eq!(transfers.in_flight(), 2);
        assert_eq!(transfers.ranks[1].outstanding, 0);
        assert_eq!(transfers.ranks[0].outstanding, 0);
        sender
            .send(reply(
                JobId(1),
                0,
                0,
                Err(invalid("first")),
                0,
                Duration::from_millis(50),
            ))
            .unwrap();
        sender
            .send(reply(JobId(1), 1, 1, Ok(()), 8, Duration::from_millis(3)))
            .unwrap();
        transfers.poll(&mut replies);
        assert_eq!(replies.len(), 2);
        let failed = replies.iter().find(|reply| reply.window == 0).unwrap();
        assert_eq!(failed.id, JobId(1));
        assert_eq!(failed.direction, Direction::Out);
        assert_eq!(failed.bytes, 100);
        assert_eq!(failed.active_elapsed, None);
        assert_eq!(failed.result.as_ref().unwrap_err().to_string(), "first");
        let finished = replies.iter().find(|reply| reply.window == 1).unwrap();
        assert!(finished.result.is_ok());
        assert_eq!(finished.bytes, 15);
        assert_eq!(finished.active_elapsed, Some(Duration::from_millis(5)));
        assert_eq!(transfers.in_flight(), 0);
        sender
            .send(reply(JobId(42), 0, 0, Ok(()), 1, Duration::from_millis(1)))
            .unwrap();
        transfers.poll(&mut replies);
        assert_eq!(replies.len(), 2);
    }

    #[test]
    fn submit_refuses_stopped_threads_full_queues_and_duplicates() {
        let (mut transfers, sender) = detached(1);
        let error = transfers.submit(job(Direction::Out)).unwrap_err();
        assert!(error.to_string().contains("stopped"), "{error}");
        assert_eq!(transfers.in_flight(), 0);
        transfers.pending.insert(
            (JobId(9), 2),
            Pending {
                direction: Direction::In,
                remaining: 1,
                bytes: 0,
                error: None,
                started: Instant::now(),
                active_elapsed: Duration::ZERO,
            },
        );
        let error = transfers.submit(job(Direction::Out)).unwrap_err();
        assert!(error.to_string().contains("already in flight"), "{error}");
        // With every reply sender gone, close reports the outstanding job
        // instead of waiting for CLOSE_TIMEOUT.
        drop(sender);
        let error = transfers.close().unwrap_err();
        assert!(
            error.to_string().contains("1 transfer jobs outstanding"),
            "{error}"
        );
        assert_eq!(transfers.in_flight(), 1);
    }

    /// A rank whose send fails after the pre-check counts as a failed rank
    /// reply: the ranks that accepted the job run it and the merged reply
    /// carries the refusal.
    #[test]
    fn submit_keeps_accepted_ranks_when_a_later_send_fails() {
        let (reply_sender, receiver) = mpsc::channel();
        let geometry = geometry(64, &[("k", 8192)], 4096);
        let layout = Layout::new(&[geometry.clone(), geometry.clone(), geometry]).unwrap();
        // Threads parked on a channel stand in for running workers.
        let mut parks = Vec::new();
        let mut spawn = || {
            let (park, parked) = mpsc::channel::<()>();
            parks.push(park);
            std::thread::spawn(move || {
                let _ = parked.recv();
            })
        };
        let (accepting, accepted) = mpsc::sync_channel(QUEUE_DEPTH);
        let (full, _full_receiver) = mpsc::sync_channel(1);
        full.try_send(job(Direction::In)).unwrap();
        let (disconnected, gone) = mpsc::sync_channel(1);
        drop(gone);
        let mut rank = |sender| RankThread {
            sender: Some(sender),
            thread: Some(spawn()),
            outstanding: 0,
        };
        let mut transfers = Transfers {
            decode: None,
            profile: None,
            receive_profiles: Vec::new(),
            async_host_codec: None,
            layout,
            ranks: vec![rank(accepting), rank(full), rank(disconnected)],
            receiver,
            pending: HashMap::new(),
        };
        transfers.submit(job(Direction::Out)).unwrap();
        assert_eq!(transfers.in_flight(), 1);
        assert_eq!(accepted.try_recv().unwrap(), job(Direction::Out));
        assert_eq!(transfers.ranks[0].outstanding, 1);
        assert_eq!(transfers.ranks[1].outstanding, 0);
        let pending = &transfers.pending[&(JobId(9), 2)];
        assert_eq!(pending.remaining, 1);
        assert!(
            pending
                .error
                .as_ref()
                .is_some_and(|error| error.to_string().contains("rank 1")
                    && error.to_string().contains("queue is full")),
            "{:?}",
            pending.error
        );
        let mut replies = Vec::new();
        transfers.poll(&mut replies);
        assert!(replies.is_empty());
        reply_sender
            .send(RankReply {
                id: JobId(9),
                window: 2,
                rank: 0,
                result: Ok(()),
                bytes: 40,
                active_elapsed: Duration::from_millis(2),
            })
            .unwrap();
        transfers.poll(&mut replies);
        assert_eq!(replies.len(), 1);
        let reply = &replies[0];
        assert_eq!((reply.id, reply.window), (JobId(9), 2));
        assert_eq!(reply.bytes, 40);
        let error = reply.result.as_ref().unwrap_err().to_string();
        assert!(
            error.contains("rank 1") && error.contains("queue is full"),
            "{error}"
        );
        assert_eq!(transfers.in_flight(), 0);
        assert_eq!(transfers.ranks[0].outstanding, 0);
        // Every rank refusing leaves nothing in flight and reports the refusal.
        transfers.ranks[0].sender = Some(disconnected_sender());
        transfers.ranks[1].sender = Some(disconnected_sender());
        transfers.ranks[2].sender = Some(disconnected_sender());
        let error = transfers.submit(job(Direction::Out)).unwrap_err();
        assert!(error.to_string().contains("thread has stopped"), "{error}");
        assert_eq!(transfers.in_flight(), 0);
        drop(parks);
        drop(transfers);
    }

    fn disconnected_sender() -> SyncSender<Job> {
        let (sender, receiver) = mpsc::sync_channel(1);
        drop(receiver);
        sender
    }

    fn spawn_test_transfers<F>(
        geom: &[CacheGeometry],
        copy_gate: Option<Arc<crate::offload::CopyEngineGate>>,
        work: F,
    ) -> Arc<std::sync::Mutex<Transfers>>
    where
        F: Fn(usize, &Job, Option<&TimedGate<'_>>, u64, u64) -> (Result<()>, u64)
            + Send
            + Sync
            + 'static,
    {
        let layout = Layout::new(geom).unwrap();
        let (reply_sender, receiver) = mpsc::channel();
        let work = Arc::new(work);
        let mut ranks = Vec::with_capacity(geom.len());
        for (rank, rank_geometry) in geom.iter().enumerate() {
            let (sender, jobs) = mpsc::sync_channel::<Job>(QUEUE_DEPTH);
            let replies = reply_sender.clone();
            let gate_rank = copy_gate.clone();
            let work_rank = Arc::clone(&work);
            let page_bytes = rank_geometry.page_record_bytes();
            let row_bytes = rank_geometry.row.unit_bytes;
            let thread = std::thread::spawn(move || {
                serve_jobs(rank, gate_rank, jobs, replies, |job, gate| {
                    work_rank(rank, job, gate, page_bytes, row_bytes)
                });
            });
            ranks.push(RankThread {
                sender: Some(sender),
                thread: Some(thread),
                outstanding: 0,
            });
        }
        Arc::new(std::sync::Mutex::new(Transfers {
            decode: None,
            profile: None,
            receive_profiles: Vec::new(),
            async_host_codec: None,
            layout,
            ranks,
            receiver,
            pending: HashMap::new(),
        }))
    }

    fn job_bytes(job: &Job, page_bytes: u64, row_bytes: u64) -> u64 {
        job.pages.len() as u64 * page_bytes + if job.row.is_some() { row_bytes } else { 0 }
    }

    fn poll_until_stats(
        store: &mut impl flare_selene::HostStore,
        events: &mut Vec<flare_selene::StoreEvent>,
        deadline: Instant,
        mut done: impl FnMut(&flare_selene::StoreStats) -> bool,
    ) {
        while !done(&store.stats()) {
            assert!(
                Instant::now() < deadline,
                "timed out polling store: stats={:?}",
                store.stats()
            );
            store.poll(events).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn queued_and_poll_delayed_inbound_decouples_active_elapsed_from_wall_clock() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        struct ReleaseOnDrop(Arc<AtomicBool>);
        impl Drop for ReleaseOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let rank_geom = geometry(64, &[("kv", 1 << 20)], 1 << 20);
        let geom = vec![rank_geom.clone(), rank_geom];

        // Track blocker arrival atomically with bounded waits, and release via Drop guard
        // declared after `transfers` so unwinding never deadlocks in `Transfers::drop`.
        let work_sleep = Duration::from_millis(5);
        let blocker_arrived = Arc::new(AtomicUsize::new(0));
        let blocker_release = Arc::new(AtomicBool::new(false));
        let probe_started = Arc::new(AtomicUsize::new(0));
        let ba = Arc::clone(&blocker_arrived);
        let br = Arc::clone(&blocker_release);
        let ps = Arc::clone(&probe_started);
        let transfers = spawn_test_transfers(&geom, None, move |_rank, job, _gate, pb, rb| {
            if job.direction == Direction::Out && job.id == JobId(999) {
                ba.fetch_add(1, Ordering::AcqRel);
                let worker_deadline = Instant::now() + Duration::from_secs(10);
                while !br.load(Ordering::Acquire) && Instant::now() < worker_deadline {
                    std::thread::sleep(Duration::from_millis(1));
                }
                return (Ok(()), 0);
            }
            if job.direction == Direction::Out && job.id == JobId(998) {
                // FIFO worker guarantee: reaching this probe happens-after serve_jobs
                // sampled started.elapsed() and sent RankReply for JobId(1).
                ps.fetch_add(1, Ordering::AcqRel);
                return (Ok(()), 0);
            }
            std::thread::sleep(work_sleep);
            (Ok(()), job_bytes(job, pb, rb))
        });
        let release_guard = ReleaseOnDrop(Arc::clone(&blocker_release));

        let mut blocker = job(Direction::Out);
        blocker.id = JobId(999);
        blocker.window = 0;
        blocker.pages.clear();
        blocker.row = None;
        transfers.lock().unwrap().submit(blocker).unwrap();

        let deadline = Instant::now() + Duration::from_secs(10);
        while blocker_arrived.load(Ordering::Acquire) < 2 {
            assert!(Instant::now() < deadline, "timed out waiting for rank blockers");
            std::thread::yield_now();
        }

        let mut work = job(Direction::In);
        work.id = JobId(1);
        work.window = 0;
        work.pages = vec![(PageId(0), 0x1000), (PageId(1), 0x2000)];
        work.row = Some((StateSlotId(1), vec![0x3000]));
        transfers.lock().unwrap().submit(work).unwrap();

        let mut probe = job(Direction::Out);
        probe.id = JobId(998);
        probe.window = 0;
        probe.pages.clear();
        probe.row = None;
        transfers.lock().unwrap().submit(probe).unwrap();

        // Hold the blocker while the inbound job sits in sync_channel, wait until the
        // follow-up probe enters both rank workers (proving serve_jobs already timed
        // and sent RankReply for JobId(1)), then inject host poll lag.
        let queue_hold = Duration::from_millis(200);
        let poll_lag = Duration::from_millis(100);
        std::thread::sleep(queue_hold);
        drop(release_guard);
        while probe_started.load(Ordering::Acquire) < 2 {
            assert!(Instant::now() < deadline, "timed out waiting for probe after inbound work");
            std::thread::yield_now();
        }
        std::thread::sleep(poll_lag);

        let mut replies = Vec::new();
        while !replies.iter().any(|r: &Reply| r.id == JobId(1)) {
            assert!(Instant::now() < deadline);
            transfers.lock().unwrap().poll(&mut replies);
            std::thread::sleep(Duration::from_millis(1));
        }
        let reply = replies.into_iter().find(|r| r.id == JobId(1)).unwrap();
        assert!(reply.result.is_ok());
        assert_eq!(reply.bytes, 6 * (1 << 20));
        // Wall-clock Reply::elapsed keeps queue + poll latency (preserving #628 admission pricing).
        assert!(
            reply.elapsed >= queue_hold + poll_lag - Duration::from_millis(20),
            "expected wall elapsed >= queue+poll wait, got {:?}",
            reply.elapsed
        );
        // Reply::active_elapsed includes worker execution while excluding queue and poll wait.
        let active = reply.active_elapsed.expect("Transfers must report active_elapsed");
        assert!(
            active >= work_sleep,
            "expected active_elapsed >= work time ({work_sleep:?}), got {active:?}"
        );
        let excluded = reply.elapsed.saturating_sub(active);
        assert!(
            excluded >= queue_hold + poll_lag - Duration::from_millis(20),
            "expected elapsed - active_elapsed >= queue+poll wait ({:?}), got {excluded:?} (elapsed={:?}, active={active:?})",
            queue_hold + poll_lag,
            reply.elapsed
        );
        transfers.lock().unwrap().close().unwrap();
    }

    #[test]
    fn gated_outbound_quanta_cap_background_d2h_at_4_mib_while_inbound_keeps_16_mib() {
        let g = geometry(8, &[("kv", 10 << 20)], 10 << 20);
        let layout = Layout::new(std::slice::from_ref(&g)).unwrap();
        let mut out_job = job(Direction::Out);
        out_job.pages = vec![(PageId(0), 0x1000)];
        out_job.row = None;

        let limit_out_gated = copy_batch_limit(Direction::Out, true);
        assert_eq!(
            limit_out_gated,
            crate::offload::copy_gate::GATED_BACKGROUND_BATCH_BYTES
        );
        assert_eq!(copy_batch_limit(Direction::Out, false), BATCH_BYTES);
        assert_eq!(copy_batch_limit(Direction::In, true), BATCH_BYTES);

        let mut descs = Vec::new();
        expand_with_limit(
            &g,
            &layout.ranks[0],
            None,
            &out_job,
            limit_out_gated,
            &mut descs,
        )
        .unwrap();
        assert_eq!(descs.len(), 3);
        assert_eq!(descs[0].bytes, 4 << 20);
        assert_eq!(descs[1].bytes, 4 << 20);
        assert_eq!(descs[2].bytes, 2 << 20);
        assert_eq!(batch_end_with_limit(&descs, 0, limit_out_gated), 1);

        let mut in_job = out_job.clone();
        in_job.direction = Direction::In;
        expand_with_limit(
            &g,
            &layout.ranks[0],
            None,
            &in_job,
            copy_batch_limit(Direction::In, true),
            &mut descs,
        )
        .unwrap();
        assert_eq!(descs.len(), 1);
        assert_eq!(descs[0].bytes, 10 << 20);
    }

    #[test]
    fn copy_engine_gate_wait_excluded_from_active_elapsed_but_kept_in_wall_elapsed() {
        let gate = Arc::new(crate::offload::CopyEngineGate::new());
        let rank_geom = geometry(64, &[("kv", 1 << 20)], 1 << 20);
        let geom = vec![rank_geom];
        let work_sleep = Duration::from_millis(5);
        let transfers =
            spawn_test_transfers(&geom, Some(Arc::clone(&gate)), move |_rank, job, gate, pb, rb| {
                let _lease = gate
                    .unwrap()
                    .enter_offload_batch(offload_priority(job.direction))
                    .unwrap();
                std::thread::sleep(work_sleep);
                (Ok(()), job_bytes(job, pb, rb))
            });
        // Declared after `transfers` so unwinding releases the gate before `Transfers::drop` joins.
        let peer_guard = gate.enter_peer_graph().unwrap();

        let mut work = job(Direction::In);
        work.id = JobId(7);
        work.window = 0;
        work.pages = vec![(PageId(0), 0x1000)];
        work.row = None;
        transfers.lock().unwrap().submit(work).unwrap();

        // Wait deterministically until the worker is actually blocked inside CopyEngineGate.
        gate.wait_offload_waiting(1, Duration::from_secs(10));
        let deadline = Instant::now() + Duration::from_secs(10);
        let hold = Duration::from_millis(200);
        let hold_started = Instant::now();
        std::thread::sleep(hold);
        let actual_hold = hold_started.elapsed();
        drop(peer_guard);

        let mut replies = Vec::new();
        while replies.is_empty() {
            assert!(Instant::now() < deadline);
            transfers.lock().unwrap().poll(&mut replies);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(replies.len(), 1);
        assert!(replies[0].result.is_ok());
        assert_eq!(replies[0].bytes, 1 << 20);
        assert!(
            replies[0].elapsed >= actual_hold.saturating_sub(Duration::from_millis(10)),
            "expected wall elapsed to retain gate hold ({actual_hold:?}), got {:?}",
            replies[0].elapsed
        );
        let active = replies[0]
            .active_elapsed
            .expect("Transfers must report active_elapsed");
        assert!(
            active >= work_sleep,
            "expected active_elapsed >= post-gate work ({work_sleep:?}), got {active:?}"
        );
        let excluded = replies[0].elapsed.saturating_sub(active);
        assert!(
            excluded >= actual_hold.saturating_sub(Duration::from_millis(20)),
            "expected elapsed - active_elapsed >= gate hold ({actual_hold:?}), got {excluded:?} (elapsed={:?}, active={active:?})",
            replies[0].elapsed
        );
        transfers.lock().unwrap().close().unwrap();
    }

    #[test]
    fn composite_nvme_spill_survives_gate_contention_while_admission_keeps_wall_rate() {
        use flare_selene::{
            HostStore, InboundTicket, StoreEvent, StoreOutcome,
            composite::CompositeStore,
            disk::DiskThread,
            disk_store::{DiskStore, Staged},
            geometry::fingerprint,
            memory::MemoryStore,
            slab::SlabPool,
            testing::{Ids, TestHistory, checkpoint, directory_lock, test_directory},
        };

        let Some(directory) = test_directory("composite", "issue741-gate-wait") else {
            return;
        };
        let rank_geom = geometry(64, &[("kv", 1 << 20)], 1 << 20);
        let geom = vec![rank_geom.clone(), rank_geom];
        let layout = Layout::new(&geom).unwrap();
        let fp = fingerprint(&geom);
        let gate = Arc::new(crate::offload::CopyEngineGate::new());

        let make_transfers = |gate: Arc<crate::offload::CopyEngineGate>| {
            spawn_test_transfers(&geom, Some(gate), |_rank, job, gate, pb, rb| {
                let _lease = gate
                    .unwrap()
                    .enter_offload_batch(offload_priority(job.direction))
                    .unwrap();
                std::thread::sleep(Duration::from_millis(1));
                (Ok(()), job_bytes(job, pb, rb))
            })
        };

        // Tight pool (9 total, 4 intake -> reserve threshold 8) forces immediate NVMe spills.
        let pool = SlabPool::new(layout.page_record_bytes, 9, 4).unwrap();
        let mem_transfers = make_transfers(Arc::clone(&gate));
        let disk_transfers = make_transfers(Arc::clone(&gate));
        let memory = MemoryStore::new_flat([0x7b; 32], pool.clone(), mem_transfers).unwrap();
        let disk = DiskStore::new(
            directory_lock(&directory).unwrap(),
            [0x7b; 32],
            fp,
            1 << 30,
            geom.clone(),
            Vec::new(),
            Box::new(Staged::new(
                Some(pool),
                disk_transfers,
                DiskThread::start("issue741-disk").unwrap(),
            )),
        )
        .unwrap();
        let mut store = CompositeStore::new(memory, disk).unwrap();

        let mut hist_a = TestHistory::new([0x7b; 32]);
        hist_a.append(&(1..=128u32).collect::<Vec<_>>(), &[]).unwrap();
        let mut ids = Ids::new();
        let mut cp_a = checkpoint(
            &mut ids,
            &hist_a,
            128,
            None,
            (0..2).map(PageId).collect(),
            2,
            StateSlotId(1),
        );
        cp_a.prefill_saved_ns = 100_000_000;
        assert_eq!(store.store(&cp_a).unwrap(), StoreOutcome::Queued);
        let mut events = Vec::new();
        poll_until_stats(
            &mut store,
            &mut events,
            Instant::now() + Duration::from_secs(15),
            |s| s.disk_records >= 1,
        );

        // Hold CopyEngineGate until both rank workers are demonstrably blocked inside
        // enter_offload_batch, then sustain the peer-graph hold for 160 ms.
        let hit = store.lookup(&hist_a, 0, u64::MAX).unwrap();
        assert_eq!(
            hit.tier,
            flare_selene::Tier::Dram,
            "expected cp_a to restore from DRAM tier so MemoryStore rate estimators are trained"
        );
        let peer_guard = gate.enter_peer_graph().unwrap();
        store
            .fetch(
                hit,
                InboundTicket {
                    key: cp_a.key,
                    pages: (10..12).map(PageId).collect(),
                    slot: StateSlotId(2),
                },
            )
            .unwrap();
        let gate_waiter = Arc::clone(&gate);
        let releaser = std::thread::spawn(move || {
            gate_waiter.wait_offload_waiting(2, Duration::from_secs(10));
            std::thread::sleep(Duration::from_millis(500));
            drop(peer_guard);
        });
        events.clear();
        poll_until_stats(
            &mut store,
            &mut events,
            Instant::now() + Duration::from_secs(15),
            |s| s.fetched >= 1,
        );
        releaser.join().unwrap();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StoreEvent::Fetched { result: Ok(_), .. }))
        );

        // Online restore admission pricing preserves wall-clock contention (#628):
        // 6 MiB over >= 500 ms yields <= 12 MiB/s, so estimated_seconds >= 0.50 s
        // exceeds half of a 400 ms prefill.
        let contended_hit = store.lookup(&hist_a, 0, u64::MAX).unwrap();
        assert!(
            !flare_selene::worth_restore(contended_hit.estimated_seconds, 0.400),
            "online admission pricing lost wall-clock gate wait: estimated_seconds={:.4}s (inbound_rate={} B/s)",
            contended_hit.estimated_seconds,
            store.stats().inbound_rate
        );

        // Write-side NVMe spill profitability (#694) uses active transfer rate so a
        // second profitable checkpoint still spills to NVMe instead of collapsing to 0 (#741).
        let mut hist_b = TestHistory::new([0x7b; 32]);
        hist_b
            .append(&(1001..=1128u32).collect::<Vec<_>>(), &[])
            .unwrap();
        let mut cp_b = checkpoint(
            &mut ids,
            &hist_b,
            128,
            None,
            (20..22).map(PageId).collect(),
            2,
            StateSlotId(3),
        );
        cp_b.prefill_saved_ns = 400_000_000;
        assert_eq!(store.store(&cp_b).unwrap(), StoreOutcome::Queued);
        poll_until_stats(
            &mut store,
            &mut events,
            Instant::now() + Duration::from_secs(15),
            |s| s.disk_records >= 2 || s.spill_skipped_unprofitable[0] > 0,
        );
        let stats = store.stats();
        assert_eq!(
            stats.spill_skipped_unprofitable[0], 0,
            "NVMe spill was skipped despite fast active copy (wall inbound_rate={} B/s)",
            stats.inbound_rate
        );
        assert!(
            stats.disk_records >= 2,
            "expected 2 NVMe disk records, got {}",
            stats.disk_records
        );

        store.close().unwrap();
        drop(store);
        let _ = std::fs::remove_dir_all(directory);
    }

    #[test]
    fn standalone_disk_nvme_spill_survives_gate_contention_while_admission_keeps_wall_rate() {
        use flare_selene::{
            HostStore, InboundTicket, StoreEvent, StoreOutcome,
            disk::DiskThread,
            disk_store::{DiskStore, Staged},
            geometry::fingerprint,
            slab::SlabPool,
            testing::{Ids, TestHistory, checkpoint, directory_lock, test_directory},
        };

        let Some(directory) = test_directory("disk-store", "issue741-standalone-gate-wait") else {
            return;
        };
        let rank_geom = geometry(64, &[("kv", 16 << 10)], 16 << 10);
        let geom = vec![rank_geom.clone(), rank_geom];
        let layout = Layout::new(&geom).unwrap();
        let fp = fingerprint(&geom);
        let gate = Arc::new(crate::offload::CopyEngineGate::new());

        let disk_transfers =
            spawn_test_transfers(&geom, Some(Arc::clone(&gate)), |_rank, job, gate, pb, rb| {
                let _lease = gate
                    .unwrap()
                    .enter_offload_batch(offload_priority(job.direction))
                    .unwrap();
                std::thread::sleep(Duration::from_millis(1));
                (Ok(()), job_bytes(job, pb, rb))
            });
        let pool = SlabPool::new(layout.page_record_bytes, 8, 8).unwrap();
        let mut store = DiskStore::new(
            directory_lock(&directory).unwrap(),
            [0x7c; 32],
            fp,
            1 << 30,
            geom,
            Vec::new(),
            Box::new(Staged::new(
                Some(pool),
                disk_transfers,
                DiskThread::start("issue741-standalone-disk").unwrap(),
            )),
        )
        .unwrap();

        let mut hist_a = TestHistory::new([0x7c; 32]);
        hist_a.append(&(1..=128u32).collect::<Vec<_>>(), &[]).unwrap();
        let mut ids = Ids::new();
        let mut cp_a = checkpoint(
            &mut ids,
            &hist_a,
            128,
            None,
            (0..2).map(PageId).collect(),
            2,
            StateSlotId(1),
        );
        cp_a.prefill_saved_ns = 100_000_000;
        assert_eq!(store.store(&cp_a).unwrap(), StoreOutcome::Queued);
        let mut events = Vec::new();
        poll_until_stats(
            &mut store,
            &mut events,
            Instant::now() + Duration::from_secs(15),
            |s| s.disk_records >= 1,
        );

        let hit = store.lookup(&hist_a, 0, u64::MAX).unwrap();
        assert_eq!(hit.tier, flare_selene::Tier::Nvme);
        let peer_guard = gate.enter_peer_graph().unwrap();
        store
            .fetch(
                hit,
                InboundTicket {
                    key: cp_a.key,
                    pages: (10..12).map(PageId).collect(),
                    slot: StateSlotId(2),
                },
            )
            .unwrap();
        let (gate_hold_ms, prefill_saved_ms) = if cfg!(windows) {
            (1500, 1200)
        } else {
            (500, 400)
        };
        let gate_waiter = Arc::clone(&gate);
        let releaser = std::thread::spawn(move || {
            gate_waiter.wait_offload_waiting(2, Duration::from_secs(10));
            std::thread::sleep(Duration::from_millis(gate_hold_ms));
            drop(peer_guard);
        });
        events.clear();
        poll_until_stats(
            &mut store,
            &mut events,
            Instant::now() + Duration::from_secs(15),
            |s| s.fetched >= 1,
        );
        releaser.join().unwrap();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StoreEvent::Fetched { result: Ok(_), .. }))
        );

        let contended_hit = store.lookup(&hist_a, 0, u64::MAX).unwrap();
        assert!(
            !flare_selene::worth_restore(
                contended_hit.estimated_seconds,
                prefill_saved_ms as f64 / 1000.0,
            ),
            "standalone DiskStore online admission lost wall-clock wait: estimated_seconds={:.4}s (inbound_rate={} B/s)",
            contended_hit.estimated_seconds,
            store.stats().inbound_rate
        );

        let mut hist_b = TestHistory::new([0x7c; 32]);
        hist_b
            .append(&(2001..=2128u32).collect::<Vec<_>>(), &[])
            .unwrap();
        let mut cp_b = checkpoint(
            &mut ids,
            &hist_b,
            128,
            None,
            (20..22).map(PageId).collect(),
            2,
            StateSlotId(3),
        );
        cp_b.prefill_saved_ns = prefill_saved_ms * 1_000_000;
        assert_eq!(store.store(&cp_b).unwrap(), StoreOutcome::Queued);
        poll_until_stats(
            &mut store,
            &mut events,
            Instant::now() + Duration::from_secs(15),
            |s| s.disk_records >= 2 || s.spill_skipped_unprofitable[0] > 0,
        );
        let stats = store.stats();
        assert_eq!(
            stats.spill_skipped_unprofitable[0], 0,
            "standalone DiskStore NVMe spill was skipped despite fast active copy (wall inbound_rate={} B/s)",
            stats.inbound_rate
        );
        assert!(
            stats.disk_records >= 2,
            "expected 2 standalone DiskStore records, got {}",
            stats.disk_records
        );

        store.close().unwrap();
        drop(store);
        let _ = std::fs::remove_dir_all(directory);
    }
    #[cfg(feature = "runtime-core")]
    #[test]
    #[ignore = "requires FLARE_OFFLOAD_TEST_CORE naming an exported core and a free GPU 0"]
    fn transfers_round_trip_pages_and_a_row_through_a_loaded_core() {
        use crate::{
            cuda::Stream,
            runtime_core::{LoadOptions, NativeModel},
            startup::StartupProgress,
        };
        let Some(core) = std::env::var_os("FLARE_OFFLOAD_TEST_CORE") else {
            eprintln!("skipping: FLARE_OFFLOAD_TEST_CORE is unset");
            return;
        };
        let model = unsafe {
            NativeModel::load(
                crate::runtime_core::test_support::authorize(std::path::Path::new(&core)),
                &[0],
                &LoadOptions::default(),
                &StartupProgress::silent(),
            )
        }
        .unwrap();
        let manifest = model.manifests().unwrap().remove(0);
        let geometry = vec![manifest.cache.clone().unwrap()];
        let rank = &geometry[0];
        let (context, device) = (manifest.context, manifest.device);
        let layout = Layout::new(&geometry).unwrap();
        assert!(rank.page_capacity >= 8 && rank.row_capacity >= 4);
        let capacity = rank.page_capacity as u32;
        let sources = [1, 7, capacity / 2, capacity - 1];
        let targets = [2, 9, capacity / 2 + 1, capacity - 2];
        let (source_slot, target_slot) = (1u32, 2u32);

        let seed = |plane: usize, unit: u32| (plane as u64 + 1) * 1_000_003 + u64::from(unit);
        let row_plane = rank.planes.len();

        let stream = Stream::open(context, device).unwrap();
        let largest = rank
            .planes
            .iter()
            .chain([&rank.row])
            .map(|plane| plane.unit_bytes as usize)
            .max()
            .unwrap();
        let mut staging = stream.host_buffer(largest).unwrap();
        let mut write_unit = |address: u64, bytes: usize, seed: u64| {
            fill(&mut staging.bytes_mut()[..bytes], seed);
            unsafe { stream.upload(address as usize, &staging, 0, bytes) }.unwrap();
            stream.synchronize().unwrap();
        };
        for (plane, geometry) in rank.planes.iter().enumerate() {
            for id in sources {
                write_unit(
                    geometry.unit_address(u64::from(id)),
                    geometry.unit_bytes as usize,
                    seed(plane, id),
                );
            }
            for id in targets {
                write_unit(
                    geometry.unit_address(u64::from(id)),
                    geometry.unit_bytes as usize,
                    0xDD,
                );
            }
        }
        write_unit(
            rank.row.unit_address(u64::from(source_slot)),
            rank.row.unit_bytes as usize,
            seed(row_plane, source_slot),
        );
        write_unit(
            rank.row.unit_address(u64::from(target_slot)),
            rank.row.unit_bytes as usize,
            0xDD,
        );

        let pages = sources.len() as u64;
        let bytes = (pages * layout.page_record_bytes + layout.row_record_bytes) as usize;
        let mut pool = SlabPool::new(
            layout.page_record_bytes,
            layout.record_slots(pages as usize, true),
            0,
        )
        .unwrap();
        pool.register(&crate::offload::registrar::CudaRegistrar, context)
            .unwrap();
        let page_slabs: Vec<usize> = (0..pages)
            .map(|_| {
                let slab = pool.allocate_page().unwrap();
                pool.slot_address(slab)
            })
            .collect();
        let row = pool.allocate_page().unwrap();
        let row_slab = pool.slot_address(row);
        let host = page_slabs[0];

        let mut transfers = Copiers::new(Vec::new())
            .start(&[(context, device)], geometry.clone(), Some(&pool))
            .unwrap();
        let wait = |transfers: &mut Transfers| -> Reply {
            let deadline = Instant::now() + Duration::from_secs(60);
            let mut replies = Vec::new();
            while replies.is_empty() {
                assert!(Instant::now() < deadline, "no transfer reply within 60 s");
                transfers.poll(&mut replies);
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(replies.len(), 1);
            replies.pop().unwrap()
        };
        transfers
            .submit(Job {
                target_rank: None,
                codec: None,
                replication: Default::default(),
                id: JobId(1),
                window: 0,
                direction: Direction::Out,
                pages: sources
                    .iter()
                    .zip(&page_slabs)
                    .map(|(id, slab)| (PageId(*id), *slab))
                    .collect(),
                row: Some((StateSlotId(source_slot), vec![row_slab])),
            })
            .unwrap();
        assert_eq!(transfers.in_flight(), 1);
        let reply = wait(&mut transfers);
        assert!(reply.result.is_ok(), "{:?}", reply.result);
        assert_eq!(reply.id, JobId(1));
        assert_eq!(reply.direction, Direction::Out);
        assert_eq!(reply.bytes, pages * rank.page_bytes() + rank.row.unit_bytes);
        assert_eq!(transfers.in_flight(), 0);

        // SAFETY: No copy is in flight and the mapping stays valid.
        let image = unsafe { std::slice::from_raw_parts(host as *const u8, bytes) };
        let mut expected = vec![0u8; bytes];
        for (index, id) in sources.iter().enumerate() {
            let record = page_slabs[index] - host;
            for (plane, geometry) in rank.planes.iter().enumerate() {
                let start = record + layout.ranks[0].plane_offsets[plane] as usize;
                fill(
                    &mut expected[start..start + geometry.unit_bytes as usize],
                    seed(plane, *id),
                );
            }
        }
        let row_start = row_slab - host + layout.ranks[0].row_offset as usize;
        fill(
            &mut expected[row_start..row_start + rank.row.unit_bytes as usize],
            seed(row_plane, source_slot),
        );
        assert!(
            image == &expected[..],
            "host records differ from the device units"
        );

        for (plane, geometry) in rank.planes.iter().enumerate() {
            for id in sources {
                write_unit(
                    geometry.unit_address(u64::from(id)),
                    geometry.unit_bytes as usize,
                    0xEE + plane as u64,
                );
            }
        }
        write_unit(
            rank.row.unit_address(u64::from(source_slot)),
            rank.row.unit_bytes as usize,
            0xEE,
        );

        transfers
            .submit(Job {
                target_rank: None,
                codec: None,
                replication: Default::default(),
                id: JobId(2),
                window: 0,
                direction: Direction::In,
                pages: targets
                    .iter()
                    .zip(&page_slabs)
                    .map(|(id, slab)| (PageId(*id), *slab))
                    .collect(),
                row: Some((StateSlotId(target_slot), vec![row_slab])),
            })
            .unwrap();
        let reply = wait(&mut transfers);
        assert!(reply.result.is_ok(), "{:?}", reply.result);
        assert_eq!(reply.direction, Direction::In);
        assert_eq!(reply.bytes, pages * rank.page_bytes() + rank.row.unit_bytes);

        let read_unit = |address: u64, bytes: usize| -> Vec<u8> {
            unsafe { stream.download(&staging, address as usize, bytes) }.unwrap();
            stream.synchronize().unwrap();
            staging.bytes()[..bytes].to_vec()
        };
        for (plane, geometry) in rank.planes.iter().enumerate() {
            for (source, target) in sources.iter().zip(targets) {
                let mut wanted = vec![0u8; geometry.unit_bytes as usize];
                fill(&mut wanted, seed(plane, *source));
                let actual = read_unit(
                    geometry.unit_address(u64::from(target)),
                    geometry.unit_bytes as usize,
                );
                assert!(
                    actual == wanted,
                    "plane {} ({plane}) page {target} differs from page {source}",
                    geometry.name
                );
            }
        }
        let mut wanted = vec![0u8; rank.row.unit_bytes as usize];
        fill(&mut wanted, seed(row_plane, source_slot));
        let actual = read_unit(
            rank.row.unit_address(u64::from(target_slot)),
            rank.row.unit_bytes as usize,
        );
        assert!(
            actual == wanted,
            "row {target_slot} differs from row {source_slot}"
        );

        for (index, (id, slot)) in [
            (capacity, 1),
            (0, 0),
            (0, rank.row_capacity as u32),
        ]
        .into_iter()
        .enumerate()
        {
            transfers
                .submit(Job {
                    target_rank: None,
                    codec: None,
                    replication: Default::default(),
                    id: JobId(3 + index as u64),
                    window: 0,
                    direction: Direction::Out,
                    pages: vec![(PageId(id), page_slabs[0])],
                    row: Some((StateSlotId(slot), vec![row_slab])),
                })
                .unwrap();
            let reply = wait(&mut transfers);
            assert!(reply.result.is_err());
            assert_eq!(reply.bytes, 0);
        }
        assert_eq!(transfers.in_flight(), 0);
        transfers.close().unwrap();
        assert!(transfers.submit(job(Direction::Out)).is_err());
        drop(transfers);
        drop(pool);
        drop(staging);
        drop(stream);
        drop(model);
    }

    /// Two contexts on the first two devices, each with `k` and `v` page planes
    /// and a row plane; a split pool must cost each device only its part and
    /// carry each rank's units in that rank's part.
    #[cfg(feature = "runtime-core")]
    #[test]
    #[ignore = "requires two CUDA devices"]
    fn split_pools_cost_each_device_its_part_and_round_trip_units() {
        use crate::runtime_core::driver::Driver as Loader;
        use flare_selene::{Plane, slab::SlabPool};
        const PAGES: u64 = 80;
        const ROWS: u64 = 4;
        const ROW_BYTES: u64 = 10_000;
        const POOL_BYTES: u64 = 8 << 30;
        let loader = Loader::load().unwrap();
        let mut contexts = Vec::new();
        let mut geometry = Vec::new();
        let mut allocations = Vec::new();
        // SAFETY: Driver signatures match cuda.h and every output pointer is valid.
        unsafe {
            loader.check("cuInit", (loader.init)(0)).unwrap();
            for ordinal in 0..2 {
                let mut device = 0;
                loader
                    .check("cuDeviceGet", (loader.device)(&mut device, ordinal))
                    .unwrap();
                let mut context = std::ptr::null_mut();
                loader
                    .check(
                        "cuCtxCreate_v2",
                        (loader.context_create)(&mut context, 0, device),
                    )
                    .unwrap();
                let mut allocate = |bytes: u64| {
                    let mut address = 0;
                    loader
                        .check(
                            "cuMemAlloc_v2",
                            (loader.allocate)(&mut address, bytes as usize),
                        )
                        .unwrap();
                    allocations.push((context, address));
                    address
                };
                let planes = [("k", 8192u64), ("v", 4196)]
                    .into_iter()
                    .map(|(name, unit_bytes)| Plane {
                        name: name.into(),
                        address: allocate(unit_bytes * PAGES),
                        unit_bytes,
                    })
                    .collect();
                geometry.push(CacheGeometry {
                    placement: Default::default(),
                    codec_fields: Vec::new(),
                    snapshot_pages: Vec::new(),
                    page_tokens: 64,
                    page_capacity: PAGES,
                    row_capacity: ROWS,
                    row: Plane {
                        name: "state".into(),
                        address: allocate(ROW_BYTES * ROWS),
                        unit_bytes: ROW_BYTES,
                    },
                    planes,
                });
                contexts.push((context as usize, device));
            }
        }
        let free = || -> Vec<i64> {
            contexts
                .iter()
                .map(|&(context, _)| {
                    let (mut free, mut total) = (0, 0);
                    // SAFETY: The context outlives the call and both outputs are valid.
                    unsafe {
                        loader
                            .check("cuCtxSetCurrent", (loader.context_set)(context as _))
                            .unwrap();
                        loader
                            .check(
                                "cuMemGetInfo_v2",
                                (loader.memory_info)(&mut free, &mut total),
                            )
                            .unwrap();
                    }
                    free as i64
                })
                .collect()
        };
        let layout = Layout::new(&geometry).unwrap();
        let before = free();
        let mut registered = SlabPool::sized(&layout, POOL_BYTES, 0).unwrap();
        registered
            .register(&crate::offload::registrar::CudaRegistrar, contexts[0].0)
            .unwrap();
        let with_registered = free();
        drop(registered);
        let between = free();
        let pool = SlabPool::sized_by_rank(
            &layout,
            POOL_BYTES,
            0,
            &contexts,
            &crate::offload::registrar::CudaRegistrar,
        )
        .unwrap();
        let with_split = free();
        let mib = |bytes: i64| bytes as f64 / (1 << 20) as f64;
        for rank in 0..2 {
            let registered = before[rank] - with_registered[rank];
            let split = between[rank] - with_split[rank];
            eprintln!(
                "rank {rank}: registering {:.1} GiB costs {:.1} MiB, its split part {:.1} MiB",
                POOL_BYTES as f64 / (1u64 << 30) as f64,
                mib(registered),
                mib(split)
            );
            assert!(registered > 0, "registration cost rank {rank} nothing");
            assert!(
                split * 4 <= registered * 3,
                "rank {rank}'s split part costs {split} bytes against {registered} registered"
            );
        }
        assert!(pool.registered());
        assert_eq!(pool.page_bytes() as u64, layout.page_record_bytes);
        let parts = pool.rank_parts().unwrap();
        assert_eq!(parts.len(), 2);

        fn fill(bytes: &mut [u8], seed: u64) {
            for (index, byte) in bytes.iter_mut().enumerate() {
                let index = index as u64;
                *byte = (index.wrapping_mul(29) ^ seed.wrapping_mul(7907) ^ (index >> 7)) as u8;
            }
        }
        let seed = |rank: usize, plane: usize, unit: u32| {
            (rank as u64 + 1) * 1_000_000_007 + (plane as u64 + 1) * 1_000_003 + u64::from(unit)
        };
        let write = |context: usize, address: u64, bytes: &[u8]| unsafe {
            loader
                .check("cuCtxSetCurrent", (loader.context_set)(context as _))
                .unwrap();
            loader
                .check(
                    "cuMemcpyHtoD_v2",
                    (loader.upload)(address, bytes.as_ptr().cast(), bytes.len()),
                )
                .unwrap();
        };
        let read = |context: usize, address: u64, length: usize| -> Vec<u8> {
            let mut bytes = vec![0u8; length];
            unsafe {
                loader
                    .check("cuCtxSetCurrent", (loader.context_set)(context as _))
                    .unwrap();
                loader
                    .check(
                        "cuMemcpyDtoH_v2",
                        (loader.download)(bytes.as_mut_ptr().cast(), address, length),
                    )
                    .unwrap();
            }
            bytes
        };
        let sources: Vec<u32> = (1..=WINDOW_PAGES as u32 / 2).collect();
        let targets: Vec<u32> = sources
            .iter()
            .map(|id| id + WINDOW_PAGES as u32 / 2)
            .collect();
        let row_plane = 2;
        for (rank, (rank_geometry, &(context, _))) in geometry.iter().zip(&contexts).enumerate() {
            for (plane, unit) in rank_geometry.planes.iter().enumerate() {
                for &id in &sources {
                    let mut bytes = vec![0u8; unit.unit_bytes as usize];
                    fill(&mut bytes, seed(rank, plane, id));
                    write(context, unit.unit_address(u64::from(id)), &bytes);
                }
            }
            let mut bytes = vec![0u8; ROW_BYTES as usize];
            fill(&mut bytes, seed(rank, row_plane, 1));
            write(context, rank_geometry.row.unit_address(1), &bytes);
        }
        let pool = pool;
        let slabs: Vec<usize> = sources
            .iter()
            .map(|_| {
                let slab = pool.allocate_page().unwrap();
                pool.slot_address(slab)
            })
            .collect();
        let row = pool.allocate_page().unwrap();
        let row_slab = pool.slot_address(row);
        let mut transfers = Copiers::new(Vec::new())
            .start(&contexts, geometry.clone(), Some(&pool))
            .unwrap();
        let wait = |transfers: &mut Transfers| -> Reply {
            let deadline = Instant::now() + Duration::from_secs(60);
            let mut replies = Vec::new();
            while replies.is_empty() {
                assert!(Instant::now() < deadline, "no transfer reply within 60 s");
                transfers.poll(&mut replies);
                std::thread::sleep(Duration::from_millis(1));
            }
            replies.pop().unwrap()
        };
        let unit_bytes: u64 = geometry
            .iter()
            .map(|rank| sources.len() as u64 * rank.page_bytes() + ROW_BYTES)
            .sum();
        transfers
            .submit(Job {
                target_rank: None,
                codec: None,
                replication: Default::default(),
                id: JobId(1),
                window: 0,
                direction: Direction::Out,
                pages: sources
                    .iter()
                    .zip(&slabs)
                    .map(|(id, slab)| (PageId(*id), *slab))
                    .collect(),
                row: Some((StateSlotId(1), vec![row_slab])),
            })
            .unwrap();
        let reply = wait(&mut transfers);
        assert!(reply.result.is_ok(), "{:?}", reply.result);
        assert_eq!(reply.bytes, unit_bytes);

        // Each rank's units must sit in its own part, which the host can read.
        for (rank, part) in parts.iter().enumerate() {
            let offsets = &layout.ranks[rank].plane_offsets;
            for (index, &id) in sources.iter().enumerate() {
                let record = part.page(slabs[index]).unwrap().unwrap() as usize;
                for (plane, unit) in geometry[rank].planes.iter().enumerate() {
                    let mut wanted = vec![0u8; unit.unit_bytes as usize];
                    fill(&mut wanted, seed(rank, plane, id));
                    // SAFETY: The part is mapped for the host and no copy is in flight.
                    let actual = unsafe {
                        std::slice::from_raw_parts(
                            (record + offsets[plane] as usize) as *const u8,
                            unit.unit_bytes as usize,
                        )
                    };
                    assert!(
                        actual == &wanted[..],
                        "rank {rank} plane {plane} page {id} differs in its host part"
                    );
                }
            }
            let row = part.page(row_slab).unwrap().unwrap() as usize;
            let mut wanted = vec![0u8; ROW_BYTES as usize];
            fill(&mut wanted, seed(rank, row_plane, 1));
            // SAFETY: As above.
            let actual =
                unsafe { std::slice::from_raw_parts(row as *const u8, ROW_BYTES as usize) };
            assert!(
                actual == &wanted[..],
                "rank {rank} row differs in its host part"
            );
        }

        transfers
            .submit(Job {
                target_rank: None,
                codec: None,
                replication: Default::default(),
                id: JobId(2),
                window: 0,
                direction: Direction::In,
                pages: targets
                    .iter()
                    .zip(&slabs)
                    .map(|(id, slab)| (PageId(*id), *slab))
                    .collect(),
                row: Some((StateSlotId(2), vec![row_slab])),
            })
            .unwrap();
        let reply = wait(&mut transfers);
        assert!(reply.result.is_ok(), "{:?}", reply.result);
        assert_eq!(reply.bytes, unit_bytes);
        for (rank, (rank_geometry, &(context, _))) in geometry.iter().zip(&contexts).enumerate() {
            for (plane, unit) in rank_geometry.planes.iter().enumerate() {
                for (source, target) in sources.iter().zip(&targets) {
                    let mut wanted = vec![0u8; unit.unit_bytes as usize];
                    fill(&mut wanted, seed(rank, plane, *source));
                    let actual = read(
                        context,
                        unit.unit_address(u64::from(*target)),
                        unit.unit_bytes as usize,
                    );
                    assert!(
                        actual == wanted,
                        "rank {rank} plane {plane} page {target} differs from page {source}"
                    );
                }
            }
            let mut wanted = vec![0u8; ROW_BYTES as usize];
            fill(&mut wanted, seed(rank, row_plane, 1));
            let actual = read(
                context,
                rank_geometry.row.unit_address(2),
                ROW_BYTES as usize,
            );
            assert!(actual == wanted, "rank {rank} row 2 differs from row 1");
        }
        transfers.close().unwrap();
        drop(transfers);

        // Also exercise the gated transfer path: holding a PeerGraphGuard must defer
        // offload batches until dropped, and the transfer must complete cleanly once released.
        let gate = std::sync::Arc::new(crate::offload::CopyEngineGate::new());
        let mut gated = Copiers::with_gate(Vec::new(), Some(std::sync::Arc::clone(&gate)))
            .start(&contexts, geometry.clone(), Some(&pool))
            .unwrap();
        let peer_guard = gate.enter_peer_graph().unwrap();
        gated
            .submit(Job {
                target_rank: None,
                codec: None,
                replication: Default::default(),
                id: JobId(3),
                window: 0,
                direction: Direction::Out,
                pages: sources
                    .iter()
                    .zip(&slabs)
                    .map(|(id, slab)| (PageId(*id), *slab))
                    .collect(),
                row: Some((StateSlotId(1), vec![row_slab])),
            })
            .unwrap();
        std::thread::sleep(Duration::from_millis(30));
        let mut early = Vec::new();
        gated.poll(&mut early);
        assert!(
            early.is_empty(),
            "gated offload transfer completed while PeerGraphGuard was held"
        );
        drop(peer_guard);
        let reply = wait(&mut gated);
        assert!(reply.result.is_ok(), "{:?}", reply.result);
        assert_eq!(reply.bytes, unit_bytes);
        gated.close().unwrap();
        drop(gated);

        drop(pool);
        let released = free();
        for rank in 0..2 {
            assert!(
                released[rank] + (4 << 20) >= between[rank],
                "rank {rank} kept {} MiB after the split pool was dropped",
                mib(between[rank] - released[rank])
            );
        }
        // SAFETY: Every allocation belongs to its context and nothing uses it.
        unsafe {
            for (context, address) in allocations {
                loader
                    .check("cuCtxSetCurrent", (loader.context_set)(context))
                    .unwrap();
                loader
                    .check("cuMemFree_v2", (loader.free)(address))
                    .unwrap();
            }
            for (context, _) in contexts {
                loader
                    .check("cuCtxDestroy_v2", (loader.context_destroy)(context as _))
                    .unwrap();
            }
        }
    }
    #[test]
    fn multi_piece_rows_expand_for_unequal_registered_and_split_ranks() {
        let ranks = [
            geometry(64, &[("kv", 4096)], 5 * 4096 - 17),
            geometry(64, &[("kv", 8192)], 3 * 4096 - 3),
        ];
        let layout = Layout::new(&ranks).unwrap();
        let pool = SlabPool::new(layout.page_record_bytes, 7, 0).unwrap();
        let slots: Vec<_> = (0..layout.row_slots())
            .map(|_| {
                let slot = pool.allocate_page().unwrap();
                pool.slot_address(slot)
            })
            .collect();
        let registered = pool.registered_parts(&layout, 0x2000_0000);
        let split: Vec<_> = (0..ranks.len())
            .map(|rank| {
                rank_part(
                    slots[0]..slots[0] + 7 * layout.page_record_bytes as usize,
                    (
                        layout.page_record_bytes as usize,
                        7,
                        0x3000_0000 + rank * 0x1000_0000,
                        layout.page_share(rank) as usize,
                    ),
                )
            })
            .collect();
        for parts in [&registered, &split] {
            for (rank, geometry) in ranks.iter().enumerate() {
                let mut job = Job {
                    target_rank: None,
                    codec: None,
                    replication: Default::default(),
                    id: JobId(1),
                    window: 0,
                    direction: Direction::Out,
                    pages: vec![],
                    row: Some((StateSlotId(1), slots.clone())),
                };
                let mut copies = Vec::new();
                expand(
                    geometry,
                    &layout.ranks[rank],
                    Some(&parts[rank]),
                    &job,
                    &mut copies,
                )
                .unwrap();
                let share = layout.page_share(rank);
                assert_eq!(
                    copies.len(),
                    geometry.row.unit_bytes.div_ceil(share) as usize
                );
                for (piece, copy) in copies.iter().enumerate() {
                    let offset = piece as u64 * share;
                    assert_eq!(
                        *copy,
                        Descriptor {
                            destination: parts[rank].page(slots[piece]).unwrap().unwrap(),
                            source: geometry.row.unit_address(1) + offset,
                            bytes: (geometry.row.unit_bytes - offset).min(share) as usize,
                        }
                    );
                }
                job.row.as_mut().unwrap().1[1] = slots[0];
                assert!(
                    expand(
                        geometry,
                        &layout.ranks[rank],
                        Some(&parts[rank]),
                        &job,
                        &mut copies
                    )
                    .is_err()
                );
            }
        }
    }

    #[test]
    fn reject_repeats_and_expand_match_legacy_oracle_across_sizes_sentinels_and_duplicate_orders() {
        fn legacy_reject_repeats(job: &Job) -> Result<()> {
            for (index, (page, _)) in job.pages.iter().enumerate() {
                if job.pages[..index]
                    .iter()
                    .any(|(earlier, _)| earlier == page)
                {
                    return Err(invalid(format!(
                        "transfer job {} window {} names page id {} twice",
                        job.id.0, job.window, page.0
                    )));
                }
            }
            let slots = job
                .pages
                .iter()
                .map(|(_, slot)| slot)
                .chain(job.row.iter().flat_map(|(_, slots)| slots));
            for (index, slot) in slots.clone().enumerate() {
                if slots.clone().take(index).any(|earlier| earlier == slot) {
                    return Err(invalid(format!(
                        "transfer job {} window {} names slot {slot:#x} twice",
                        job.id.0, job.window
                    )));
                }
            }
            Ok(())
        }

        let assert_same = |job: &Job, ctx: &str| {
            let got = reject_repeats(job).map_err(|e| e.to_string());
            let want = legacy_reject_repeats(job).map_err(|e| e.to_string());
            assert_eq!(got, want, "{ctx}");
        };

        let mk_job = |pages: Vec<(PageId, usize)>, row: Option<(StateSlotId, Vec<usize>)>| Job {
            target_rank: None,
            codec: None,
            replication: Default::default(),
            id: JobId(77),
            window: 3,
            direction: Direction::Out,
            pages,
            row,
        };

        // 1. Boundary sizes crossing inline (<=8), stack table (9..=128), and heap fallback (>128),
        //    plus sentinel values `0`, `u32::MAX`, and `usize::MAX`.
        for &n in &[0usize, 1, 2, 7, 8, 9, 16, 64, 127, 128, 129, 160] {
            let pages: Vec<_> = (0..n)
                .map(|i| {
                    let pid = if i == 0 {
                        0
                    } else if i == n - 1 && n >= 2 {
                        u32::MAX
                    } else {
                        i as u32
                    };
                    let slot = if i == 0 {
                        0usize
                    } else if i == n - 1 && n >= 2 {
                        usize::MAX
                    } else {
                        0x1000 + i * 0x100
                    };
                    (PageId(pid), slot)
                })
                .collect();
            assert_same(&mk_job(pages.clone(), None), &format!("unique n={n}"));

            if n >= 2 {
                // Duplicate page id 0 and u32::MAX, plus earlier vs later duplicate order.
                let mut dup_zero = pages.clone();
                dup_zero[n - 1].0 = PageId(0);
                assert_same(&mk_job(dup_zero, None), &format!("dup page 0 n={n}"));

                let mut dup_max = pages.clone();
                dup_max[0].0 = PageId(u32::MAX);
                assert_same(&mk_job(dup_max, None), &format!("dup page MAX n={n}"));

                // Duplicate slot 0 and usize::MAX.
                let mut dup_s0 = pages.clone();
                dup_s0[n - 1].1 = 0;
                assert_same(&mk_job(dup_s0, None), &format!("dup slot 0 n={n}"));

                let mut dup_smax = pages.clone();
                dup_smax[0].1 = usize::MAX;
                assert_same(&mk_job(dup_smax, None), &format!("dup slot MAX n={n}"));

                // Both a duplicate page and an earlier duplicate slot: page check runs first.
                let mut both = pages.clone();
                both[1].1 = both[0].1;
                both[n - 1].0 = both[0].0;
                assert_same(&mk_job(both, None), &format!("page beats slot n={n}"));

                // Row slot collides with page slot and with another row slot (including crossing 128).
                let row_collide_page = vec![0x9000_0000, pages[n / 2].1, 0x9000_1000];
                assert_same(
                    &mk_job(pages.clone(), Some((StateSlotId(1), row_collide_page))),
                    &format!("row collides page n={n}"),
                );
                let row_collide_self = vec![0x9000_0000, 0x9000_1000, 0x9000_0000];
                assert_same(
                    &mk_job(pages.clone(), Some((StateSlotId(1), row_collide_self))),
                    &format!("row collides row n={n}"),
                );
            }
        }

        // 2. Randomized fuzz across 256 trials with multiple duplicate candidates to pin
        //    exact first-duplicate selection order.
        let mut rng = 0xD1B5_4A32_D192_ED03u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for trial in 0..256usize {
            let n_pages = (next_u64() as usize) % 144;
            let n_row = (next_u64() as usize) % 16;
            let page_domain = ((next_u64() as usize) % 180).max(4);
            let slot_domain = ((next_u64() as usize) % 180).max(4);
            let pages = (0..n_pages)
                .map(|_| {
                    let p = (next_u64() as usize % page_domain) as u32;
                    let s = next_u64() as usize % slot_domain;
                    (PageId(p), s)
                })
                .collect();
            let row = if n_row == 0 {
                None
            } else {
                Some((
                    StateSlotId(1),
                    (0..n_row)
                        .map(|_| next_u64() as usize % slot_domain)
                        .collect(),
                ))
            };
            assert_same(&mk_job(pages, row), &format!("fuzz trial={trial}"));
        }

        // 3. Full-window (64-page) `expand` descriptor-tuple differential:
        //    compare fresh `Vec::new()` against a pre-populated warm `Vec` across
        //    both unmapped (`part = None`, Out/In) and split `RankPart` (multi-plane
        //    + multi-piece row, including trailing extra row slots to verify the
        //    tightened `pieces` reserve).
        {
            let geom = geometry(128, &[("k", 4096), ("v", 4096), ("sel", 100)], 20_000);
            let layout = Layout::new(std::slice::from_ref(&geom)).unwrap();
            let rank = &layout.ranks[0];
            for direction in [Direction::Out, Direction::In] {
                let job = Job {
                    target_rank: None,
                    codec: None,
                    replication: Default::default(),
                    id: JobId(88),
                    window: 5,
                    direction,
                    pages: (0..WINDOW_PAGES)
                        .map(|i| (PageId(i as u32 + 1), 0x10_0000 + i * 0x8000))
                        .collect(),
                    row: Some((StateSlotId(2), vec![0x8000_0000])),
                };
                let mut fresh = Vec::new();
                expand(&geom, rank, None, &job, &mut fresh).unwrap();
                let mut warm = Vec::with_capacity(WINDOW_PAGES * 3 + 8);
                warm.push(Descriptor {
                    destination: 0xDEAD,
                    source: 0xBEEF,
                    bytes: 1,
                });
                expand(&geom, rank, None, &job, &mut warm).unwrap();
                assert_eq!(
                    fresh, warm,
                    "unmapped 64-page expand mismatch ({direction:?})"
                );
                assert_eq!(fresh.len(), WINDOW_PAGES * 3 + 1);
                assert_eq!(
                    fresh.iter().map(|d| d.bytes as u64).sum::<u64>(),
                    WINDOW_PAGES as u64 * geom.page_bytes() + geom.row.unit_bytes
                );
            }

            // Split RankPart with 64 pages × 3 planes + 3-piece row (`30_000 / 12_288 => 3`
            // pieces with 4 KiB-aligned planes) and extra unused trailing slots in `row.1`
            // (must emit only `pieces` row descriptors and reserve tightly for `pieces`, not
            // `slots.len()`).
            let ranks = [
                geometry(128, &[("k", 4096), ("v", 4096), ("sel", 100)], 30_000),
                geometry(128, &[("k", 4096), ("v", 4096), ("sel", 100)], 30_000),
            ];
            let split_layout = Layout::new(&ranks).unwrap();
            let split_rank = &split_layout.ranks[1];
            let page_record = split_layout.page_record_bytes as usize;
            let page_part = ranks[1].page_record_bytes() as usize;
            let total_slots = WINDOW_PAGES + 12;
            let start = 0x7e00_0000_0000usize;
            let page_base = 0x7e00_0100_0000usize;
            let part = rank_part(
                start..start + (16 << 20),
                (page_record, total_slots, page_base, page_part),
            );
            let pieces = ranks[1]
                .row
                .unit_bytes
                .div_ceil(ranks[1].page_record_bytes()) as usize;
            assert_eq!(pieces, 3);
            let split_job = Job {
                target_rank: None,
                codec: None,
                replication: Default::default(),
                id: JobId(89),
                window: 6,
                direction: Direction::Out,
                pages: (0..WINDOW_PAGES)
                    .map(|i| (PageId(i as u32 + 1), start + i * page_record))
                    .collect(),
                row: Some((
                    StateSlotId(4),
                    (0..10)
                        .map(|j| start + (WINDOW_PAGES + j) * page_record)
                        .collect(),
                )),
            };
            let mut fresh = Vec::new();
            expand(&ranks[1], split_rank, Some(&part), &split_job, &mut fresh).unwrap();
            let mut warm = Vec::with_capacity(WINDOW_PAGES * 3 + pieces + 4);
            warm.push(Descriptor {
                destination: 1,
                source: 2,
                bytes: 3,
            });
            expand(&ranks[1], split_rank, Some(&part), &split_job, &mut warm).unwrap();
            assert_eq!(fresh, warm, "split RankPart 64-page expand mismatch");
            assert_eq!(fresh.len(), WINDOW_PAGES * 3 + pieces);
            assert_eq!(
                fresh.capacity(),
                WINDOW_PAGES * 3 + pieces,
                "fresh Vec should reserve exactly pages*planes + pieces, ignoring extra trailing row slots"
            );
            assert_eq!(
                fresh.iter().map(|d| d.bytes as u64).sum::<u64>(),
                WINDOW_PAGES as u64 * ranks[1].page_bytes() + ranks[1].row.unit_bytes
            );
        }
    }

    #[test]
    #[ignore = "CPU release microbenchmark for offload::transfer expand & reject_repeats scaling"]
    fn bench_offload_transfer_expand_and_reject_repeats_scaling() {
        use std::hint::black_box;

        let geom = geometry(4096, &[("k", 4096), ("v", 4096)], 16 * 4096);
        let layout = Layout::new(std::slice::from_ref(&geom)).unwrap();
        let rank = &layout.ranks[0];

        for &(n_pages, iters) in &[(16usize, 80_000usize), (32, 60_000), (64, 40_000)] {
            let job = Job {
                target_rank: None,
                codec: None,
                replication: Default::default(),
                id: JobId(42),
                window: 1,
                direction: Direction::Out,
                pages: (0..n_pages)
                    .map(|i| (PageId(i as u32 + 1), 0x10_0000 + i * 0x4000))
                    .collect(),
                row: Some((StateSlotId(1), vec![0x8000_0000])),
            };

            let mut reused = Vec::with_capacity(n_pages * 2 + 4);
            let mut chk = 0u64;
            let t_warm = Instant::now();
            for _ in 0..iters {
                expand(&geom, rank, None, black_box(&job), &mut reused).unwrap();
                chk = chk
                    .wrapping_add(reused.len() as u64)
                    .wrapping_add(reused.last().map_or(0, |d| d.destination));
            }
            let warm_ns = t_warm.elapsed().as_secs_f64() * 1e9 / iters as f64;

            let mut fresh_chk = 0u64;
            let t_fresh = Instant::now();
            for _ in 0..(iters / 2) {
                let mut fresh = Vec::new();
                expand(&geom, rank, None, black_box(&job), &mut fresh).unwrap();
                fresh_chk = fresh_chk
                    .wrapping_add(fresh.len() as u64)
                    .wrapping_add(fresh.last().map_or(0, |d| d.source));
            }
            let fresh_ns = t_fresh.elapsed().as_secs_f64() * 1e9 / (iters / 2) as f64;
            println!(
                "BENCH_OFFLOAD_TRANSFER_W{n_pages} expand_warm_ns={warm_ns:.1} expand_fresh_ns={fresh_ns:.1} chk=({chk},{fresh_chk})"
            );
        }
    }

    #[test]
    fn raw_copy_batch_limit_respects_tp_and_dp_ep_gate_quanta() {
        let tp_gate = crate::offload::CopyEngineGate::new();
        let dp_ep_gate = crate::offload::CopyEngineGate::for_dp_ep(4);

        assert_eq!(raw_copy_batch_limit(Direction::Out, None), BATCH_BYTES);
        assert_eq!(raw_copy_batch_limit(Direction::In, None), BATCH_BYTES);
        assert_eq!(
            raw_copy_batch_limit(Direction::Out, Some(&tp_gate)),
            crate::offload::copy_gate::GATED_BACKGROUND_BATCH_BYTES
        );
        assert_eq!(
            raw_copy_batch_limit(Direction::In, Some(&tp_gate)),
            BATCH_BYTES
        );
        assert_eq!(
            raw_copy_batch_limit(Direction::Out, Some(&dp_ep_gate)),
            BATCH_BYTES
        );
        assert_eq!(
            raw_copy_batch_limit(Direction::In, Some(&dp_ep_gate)),
            BATCH_BYTES
        );
    }

    #[test]
    fn dp_ep_coalesced_serve_loop_packs_same_priority_burst_and_enforces_quantum_and_priority_boundaries()
    {
        use std::sync::Mutex;

        let gate = Arc::new(crate::offload::CopyEngineGate::for_dp_ep(4));
        let page_bytes: u64 = 1 << 20;
        let row_bytes: u64 = 0;
        let (tx, rx) = mpsc::sync_channel::<Job>(32);
        let (reply_tx, reply_rx) = mpsc::channel::<RankReply>();

        // Record (lease_id, priority, job_id, lease_bytes_after) for every executed job.
        let trace = Arc::new(Mutex::new(Vec::<(usize, crate::offload::OffloadPriority, u64, usize)>::new()));
        let trace_worker = Arc::clone(&trace);
        let gate_worker = Arc::clone(&gate);
        let worker = std::thread::spawn(move || {
            let mut lease_seq = 0usize;
            serve_jobs_with_coalescing(
                0,
                Some(gate_worker.as_ref()),
                page_bytes,
                row_bytes,
                rx,
                reply_tx,
                |job, job_gate| match job_gate {
                    JobGate::Coalesced {
                        gate,
                        lease,
                        leased_bytes,
                        quantum,
                        gate_wait,
                    } => {
                        let bytes = raw_job_bytes(page_bytes, row_bytes, job);
                        let priority = offload_priority(job.direction);
                        if lease.is_some()
                            && *leased_bytes > 0
                            && leased_bytes.saturating_add(bytes) > quantum
                        {
                            *lease = None;
                            *leased_bytes = 0;
                        }
                        if lease.is_none() {
                            let wait_started = Instant::now();
                            match gate.enter_offload_batch(priority) {
                                Ok(guard) => {
                                    *gate_wait = gate_wait.saturating_add(wait_started.elapsed());
                                    *lease = Some(guard);
                                    *leased_bytes = 0;
                                    lease_seq += 1;
                                }
                                Err(err) => return (Err(invalid(err.to_string())), 0),
                            }
                        }
                        std::thread::sleep(Duration::from_millis(1));
                        *leased_bytes = leased_bytes.saturating_add(bytes);
                        trace_worker.lock().unwrap().push((
                            lease_seq,
                            priority,
                            job.id.0,
                            *leased_bytes,
                        ));
                        (Ok(()), bytes as u64)
                    }
                    JobGate::Single(_) => panic!("expected coalesced path for DP-EP gate"),
                },
            );
        });

        let make_8mib_job = |id: u64, direction: Direction| {
            let mut j = job(direction);
            j.id = JobId(id);
            j.window = 0;
            j.pages = (0..8)
                .map(|i| (PageId(i), 0x1000 + (i as usize) * 0x1000))
                .collect();
            j.row = None;
            j
        };

        // Block the gate while queueing 10 Urgent (80 MiB total), 1 Background (8 MiB),
        // and 1 Urgent (8 MiB), then drop the sender to verify urgent prioritization and
        // clean drain of queued background jobs on disconnect.
        let peer_guard = gate.enter_peer_graph().unwrap();
        for id in 1..=10 {
            tx.send(make_8mib_job(id, Direction::In)).unwrap();
        }
        tx.send(make_8mib_job(11, Direction::Out)).unwrap();
        tx.send(make_8mib_job(12, Direction::In)).unwrap();
        drop(tx);

        gate.wait_offload_waiting(1, Duration::from_secs(5));
        let hold = Duration::from_millis(80);
        std::thread::sleep(hold);
        drop(peer_guard);
        worker.join().unwrap();

        let replies: Vec<RankReply> = reply_rx.iter().collect();
        assert_eq!(replies.len(), 12, "all 12 queued jobs must reply before disconnect");
        let expected_order: [u64; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 11];
        for (reply, &expected_id) in replies.iter().zip(&expected_order) {
            assert!(reply.result.is_ok(), "job {} failed: {:?}", reply.id.0, reply.result);
            assert_eq!(
                reply.id.0, expected_id,
                "urgent jobs must precede queued background while preserving per-direction FIFO"
            );
            assert_eq!(reply.bytes, 8 << 20);
            assert!(
                reply.active_elapsed < hold,
                "job {} active_elapsed {:?} should exclude peer hold {:?}",
                reply.id.0,
                reply.active_elapsed,
                hold
            );
        }

        let log = trace.lock().unwrap();
        assert_eq!(log.len(), 12);
        // Lease 1: urgent jobs 1..=8 (64 MiB == DP_EP_OFFLOAD_QUANTUM_BYTES)
        for (i, &(lease_id, prio, job_id, leased)) in log[0..8].iter().enumerate() {
            assert_eq!(lease_id, 1);
            assert_eq!(prio, crate::offload::OffloadPriority::Urgent);
            assert_eq!(job_id, (i + 1) as u64);
            assert_eq!(leased, (i + 1) * (8 << 20));
        }
        // Lease 2: urgent jobs 9, 10, 12 (24 MiB) drained ahead of queued background job 11.
        assert_eq!(log[8], (2, crate::offload::OffloadPriority::Urgent, 9, 8 << 20));
        assert_eq!(log[9], (2, crate::offload::OffloadPriority::Urgent, 10, 16 << 20));
        assert_eq!(log[10], (2, crate::offload::OffloadPriority::Urgent, 12, 24 << 20));
        // Lease 3: Background job 11 (8 MiB) drained cleanly even after channel disconnect.
        assert_eq!(log[11], (3, crate::offload::OffloadPriority::Background, 11, 8 << 20));
    }

    #[test]
    fn dp_ep_background_burst_yields_to_arriving_urgent_local_and_peer_waiters() {
        use std::sync::{
            Mutex,
            atomic::{AtomicBool, Ordering},
        };

        // 1. Local Urgent job arriving while Background job 1 is running breaks Background
        //    coalescing immediately and runs ahead of queued Background jobs 2 and 3.
        let gate = Arc::new(crate::offload::CopyEngineGate::for_dp_ep(4));
        let (tx, rx) = mpsc::sync_channel::<Job>(16);
        let (reply_tx, reply_rx) = mpsc::channel::<RankReply>();
        let bg1_entered = Arc::new(AtomicBool::new(false));
        let release_bg1 = Arc::new(AtomicBool::new(false));
        let trace = Arc::new(Mutex::new(Vec::<(usize, crate::offload::OffloadPriority, u64)>::new()));
        let bg1_entered_w = Arc::clone(&bg1_entered);
        let release_bg1_w = Arc::clone(&release_bg1);
        let trace_w = Arc::clone(&trace);
        let gate_w = Arc::clone(&gate);
        let worker = std::thread::spawn(move || {
            let mut lease_seq = 0usize;
            serve_jobs_with_coalescing(
                0,
                Some(gate_w.as_ref()),
                1 << 20,
                0,
                rx,
                reply_tx,
                |job, job_gate| match job_gate {
                    JobGate::Coalesced {
                        gate,
                        lease,
                        leased_bytes,
                        ..
                    } => {
                        let priority = offload_priority(job.direction);
                        if lease.is_none() {
                            *lease = Some(gate.enter_offload_batch(priority).unwrap());
                            *leased_bytes = 0;
                            lease_seq += 1;
                        }
                        if job.id.0 == 1 {
                            bg1_entered_w.store(true, Ordering::Release);
                            let deadline = Instant::now() + Duration::from_secs(5);
                            while !release_bg1_w.load(Ordering::Acquire)
                                && Instant::now() < deadline
                            {
                                std::thread::sleep(Duration::from_millis(1));
                            }
                        }
                        let bytes = raw_job_bytes(1 << 20, 0, job);
                        *leased_bytes = leased_bytes.saturating_add(bytes);
                        trace_w.lock().unwrap().push((lease_seq, priority, job.id.0));
                        (Ok(()), bytes as u64)
                    }
                    JobGate::Single(_) => panic!("expected coalesced path"),
                },
            );
        });

        let make_job = |id: u64, direction: Direction| {
            let mut j = job(direction);
            j.id = JobId(id);
            j.window = 0;
            j.pages = (0..4)
                .map(|i| (PageId(i), 0x1000 + (i as usize) * 0x1000))
                .collect();
            j.row = None;
            j
        };

        tx.send(make_job(1, Direction::Out)).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !bg1_entered.load(Ordering::Acquire) {
            assert!(Instant::now() < deadline, "bg1 never entered");
            std::thread::yield_now();
        }
        // Queue 2 more background jobs then 1 urgent inbound restore while bg1 is running.
        tx.send(make_job(2, Direction::Out)).unwrap();
        tx.send(make_job(3, Direction::Out)).unwrap();
        tx.send(make_job(4, Direction::In)).unwrap();
        drop(tx);
        release_bg1.store(true, Ordering::Release);
        worker.join().unwrap();

        let replies: Vec<RankReply> = reply_rx.iter().collect();
        let ids: Vec<u64> = replies.iter().map(|r| r.id.0).collect();
        assert_eq!(
            ids,
            vec![1, 4, 2, 3],
            "urgent job 4 must preempt queued background jobs 2 and 3 after bg1 completes"
        );
        let log = trace.lock().unwrap();
        assert_eq!(log[0], (1, crate::offload::OffloadPriority::Background, 1));
        assert_eq!(log[1], (2, crate::offload::OffloadPriority::Urgent, 4));
        assert_eq!(log[2], (3, crate::offload::OffloadPriority::Background, 2));
        assert_eq!(log[3], (3, crate::offload::OffloadPriority::Background, 3));

        // 2. A peer rank blocked waiting for an Urgent offload lease (`gate.has_urgent_waiting()`)
        //    also halts this rank's Background coalescing after its current job finishes.
        let gate2 = Arc::new(crate::offload::CopyEngineGate::for_dp_ep(4));
        let (tx2, rx2) = mpsc::sync_channel::<Job>(16);
        let (reply_tx2, reply_rx2) = mpsc::channel::<RankReply>();
        let bg_in_flight = Arc::new(AtomicBool::new(false));
        let release_bg = Arc::new(AtomicBool::new(false));
        let trace2 = Arc::new(Mutex::new(Vec::<(usize, u64)>::new()));
        let bg_in_flight_w = Arc::clone(&bg_in_flight);
        let release_bg_w = Arc::clone(&release_bg);
        let trace2_w = Arc::clone(&trace2);
        let gate2_w = Arc::clone(&gate2);
        let worker2 = std::thread::spawn(move || {
            let mut lease_seq = 0usize;
            serve_jobs_with_coalescing(
                0,
                Some(gate2_w.as_ref()),
                1 << 20,
                0,
                rx2,
                reply_tx2,
                |job, job_gate| match job_gate {
                    JobGate::Coalesced {
                        gate,
                        lease,
                        leased_bytes,
                        ..
                    } => {
                        if lease.is_none() {
                            *lease = Some(
                                gate.enter_offload_batch(offload_priority(job.direction))
                                    .unwrap(),
                            );
                            *leased_bytes = 0;
                            lease_seq += 1;
                        }
                        if job.id.0 == 1 {
                            bg_in_flight_w.store(true, Ordering::Release);
                            let deadline = Instant::now() + Duration::from_secs(5);
                            while !release_bg_w.load(Ordering::Acquire)
                                && Instant::now() < deadline
                            {
                                std::thread::sleep(Duration::from_millis(1));
                            }
                        }
                        let bytes = raw_job_bytes(1 << 20, 0, job);
                        *leased_bytes = leased_bytes.saturating_add(bytes);
                        trace2_w.lock().unwrap().push((lease_seq, job.id.0));
                        (Ok(()), bytes as u64)
                    }
                    JobGate::Single(_) => panic!("expected coalesced path"),
                },
            );
        });

        tx2.send(make_job(1, Direction::Out)).unwrap();
        tx2.send(make_job(2, Direction::Out)).unwrap();
        drop(tx2);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !bg_in_flight.load(Ordering::Acquire) {
            assert!(Instant::now() < deadline, "bg job 1 never entered");
            std::thread::yield_now();
        }
        // Have a peer request wait for a peer-graph turn and an urgent offload waiter block on
        // the gate (so `has_urgent_waiting()` becomes true while worker2 holds its Background lease).
        let peer_gate = Arc::clone(&gate2);
        let peer_waiter = std::thread::spawn(move || {
            let _pg = peer_gate.enter_peer_graph().unwrap();
        });
        let urgent_gate = Arc::clone(&gate2);
        let urgent_waiter = std::thread::spawn(move || {
            // Poll briefly until `peer_waiter` registers `peer_graphs_waiting > 0` so our Urgent
            // call enters the waiting queue (`urgent_waiting > 0`).
            let dl = Instant::now() + Duration::from_secs(5);
            while !urgent_gate
                .would_wait_offload(crate::offload::OffloadPriority::Urgent)
                .unwrap()
                && Instant::now() < dl
            {
                std::thread::yield_now();
            }
            let _ul = urgent_gate
                .enter_offload_batch(crate::offload::OffloadPriority::Urgent)
                .unwrap();
        });
        gate2.wait_offload_waiting(1, Duration::from_secs(5));
        assert!(gate2.has_urgent_waiting());
        release_bg.store(true, Ordering::Release);
        worker2.join().unwrap();
        peer_waiter.join().unwrap();
        urgent_waiter.join().unwrap();

        let replies2: Vec<RankReply> = reply_rx2.iter().collect();
        assert_eq!(replies2.len(), 2);
        let log2 = trace2.lock().unwrap();
        assert_eq!(log2[0], (1, 1));
        assert_eq!(
            log2[1],
            (2, 2),
            "peer Urgent waiter at CopyEngineGate must break Background coalescing so job 2 re-acquires a fresh lease"
        );
    }

    #[test]
    fn dp_ep_coalesced_serve_loop_releases_lease_on_error_and_halts_coalescing_when_poisoned() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        // 1. Error mid-burst drops the active lease immediately so the following job re-enters cleanly.
        let gate = Arc::new(crate::offload::CopyEngineGate::for_dp_ep(4));
        let (tx, rx) = mpsc::sync_channel::<Job>(8);
        let (reply_tx, reply_rx) = mpsc::channel::<RankReply>();
        let acquisitions = Arc::new(AtomicUsize::new(0));
        let acq_worker = Arc::clone(&acquisitions);
        let gate_worker = Arc::clone(&gate);
        let worker = std::thread::spawn(move || {
            serve_jobs_with_coalescing(
                0,
                Some(gate_worker.as_ref()),
                1 << 20,
                0,
                rx,
                reply_tx,
                |job, job_gate| match job_gate {
                    JobGate::Coalesced {
                        gate,
                        lease,
                        leased_bytes,
                        gate_wait,
                        ..
                    } => {
                        if lease.is_none() {
                            let t0 = Instant::now();
                            match gate.enter_offload_batch(offload_priority(job.direction)) {
                                Ok(guard) => {
                                    *gate_wait = gate_wait.saturating_add(t0.elapsed());
                                    *lease = Some(guard);
                                    *leased_bytes = 0;
                                    acq_worker.fetch_add(1, Ordering::AcqRel);
                                }
                                Err(err) => return (Err(invalid(err.to_string())), 0),
                            }
                        }
                        if job.id.0 == 2 {
                            // Mirror RankWorker::run_raw_coalesced draining & clearing lease on error.
                            *lease = None;
                            *leased_bytes = 0;
                            return (Err(invalid("injected DMA failure")), 0);
                        }
                        let bytes = raw_job_bytes(1 << 20, 0, job);
                        *leased_bytes = leased_bytes.saturating_add(bytes);
                        (Ok(()), bytes as u64)
                    }
                    JobGate::Single(_) => panic!("expected coalesced path"),
                },
            );
        });

        let make_job = |id: u64| {
            let mut j = job(Direction::In);
            j.id = JobId(id);
            j.window = 0;
            j.pages = vec![(PageId(0), 0x1000)];
            j.row = None;
            j
        };
        let peer_guard = gate.enter_peer_graph().unwrap();
        tx.send(make_job(1)).unwrap();
        tx.send(make_job(2)).unwrap();
        tx.send(make_job(3)).unwrap();
        drop(tx);
        gate.wait_offload_waiting(1, Duration::from_secs(5));
        drop(peer_guard);
        worker.join().unwrap();

        let replies: Vec<RankReply> = reply_rx.iter().collect();
        assert_eq!(replies.len(), 3);
        assert!(replies[0].result.is_ok());
        assert!(replies[1].result.is_err());
        assert!(replies[2].result.is_ok());
        assert_eq!(
            acquisitions.load(Ordering::Acquire),
            2,
            "job 3 after an error must acquire a fresh CopyEngineGate lease"
        );

        // 2. Poisoning during job 1 halts coalescing immediately so job 2 observes the poisoned gate.
        let pgate = Arc::new(crate::offload::CopyEngineGate::for_dp_ep(4));
        let (ptx, prx) = mpsc::sync_channel::<Job>(8);
        let (preply_tx, preply_rx) = mpsc::channel::<RankReply>();
        let pgate_worker = Arc::clone(&pgate);
        let pworker = std::thread::spawn(move || {
            serve_jobs_with_coalescing(
                0,
                Some(pgate_worker.as_ref()),
                1 << 20,
                0,
                prx,
                preply_tx,
                |job, job_gate| match job_gate {
                    JobGate::Coalesced {
                        gate,
                        lease,
                        leased_bytes,
                        ..
                    } => {
                        if lease.is_none() {
                            match gate.enter_offload_batch(offload_priority(job.direction)) {
                                Ok(guard) => {
                                    *lease = Some(guard);
                                    *leased_bytes = 0;
                                }
                                Err(err) => return (Err(invalid(err.to_string())), 0),
                            }
                        }
                        if job.id.0 == 1 {
                            gate.poison("simulated post-commit failure");
                        }
                        let bytes = raw_job_bytes(1 << 20, 0, job);
                        *leased_bytes = leased_bytes.saturating_add(bytes);
                        (Ok(()), bytes as u64)
                    }
                    JobGate::Single(_) => panic!("expected coalesced path"),
                },
            );
        });
        let pguard = pgate.enter_peer_graph().unwrap();
        ptx.send(make_job(1)).unwrap();
        ptx.send(make_job(2)).unwrap();
        drop(ptx);
        pgate.wait_offload_waiting(1, Duration::from_secs(5));
        drop(pguard);
        pworker.join().unwrap();

        let preplies: Vec<RankReply> = preply_rx.iter().collect();
        assert_eq!(preplies.len(), 2);
        assert!(preplies[0].result.is_ok());
        assert!(
            preplies[1]
                .result
                .as_ref()
                .is_err_and(|e| e.to_string().contains("poisoned")),
            "job 2 after gate poison must fail closed instead of coalescing under the old lease: {:?}",
            preplies[1].result
        );
    }
}

pub(crate) struct Copiers {
    gpu_cubins: Vec<std::sync::Arc<Vec<u8>>>,
    shared_gpu: codec::SharedGpuCodecs,
    copy_gate: Option<std::sync::Arc<super::CopyEngineGate>>,
    row_resolvers: Vec<Option<Arc<dyn super::RowAddressResolver>>>,
    data_parallel_shared: bool,
}

impl Copiers {
    #[cfg(test)]
    pub(crate) fn new(gpu_cubins: Vec<std::sync::Arc<Vec<u8>>>) -> Self {
        Self::with_gate(gpu_cubins, None)
    }

    pub(crate) fn with_gate(
        gpu_cubins: Vec<std::sync::Arc<Vec<u8>>>,
        copy_gate: Option<std::sync::Arc<super::CopyEngineGate>>,
    ) -> Self {
        Self::with_gate_and_row_resolver(gpu_cubins, copy_gate, None)
    }

    pub(crate) fn with_gate_and_row_resolver(
        gpu_cubins: Vec<std::sync::Arc<Vec<u8>>>,
        copy_gate: Option<std::sync::Arc<super::CopyEngineGate>>,
        row_resolver: Option<Arc<dyn super::RowAddressResolver>>,
    ) -> Self {
        Self {
            gpu_cubins,
            shared_gpu: Default::default(),
            copy_gate,
            row_resolvers: row_resolver.map(|r| vec![Some(r)]).unwrap_or_default(),
            data_parallel_shared: false,
        }
    }

    pub(crate) fn with_gate_and_dp_ep_resolvers(
        gpu_cubins: Vec<std::sync::Arc<Vec<u8>>>,
        copy_gate: Option<std::sync::Arc<super::CopyEngineGate>>,
        row_resolvers: Vec<Option<Arc<dyn super::RowAddressResolver>>>,
    ) -> Self {
        Self {
            gpu_cubins,
            shared_gpu: Default::default(),
            copy_gate,
            row_resolvers,
            data_parallel_shared: true,
        }
    }

    pub(crate) fn start(
        &self,
        contexts: &[(usize, i32)],
        geometry: Vec<CacheGeometry>,
        pool: Option<&SlabPool>,
    ) -> Result<Transfers> {
        let (layout, parts) = if self.data_parallel_shared {
            if geometry.is_empty() {
                return Err(invalid("shared DP-EP copiers require at least one rank geometry"));
            }
            for (rank, geom) in geometry.iter().enumerate().skip(1) {
                if !geom.same_layout(&geometry[0]) {
                    return Err(invalid(format!(
                        "shared DP-EP rank {rank} cache layout disagrees with rank 0"
                    )));
                }
            }
            if pool.is_some_and(|pool| pool.rank_parts().is_some()) {
                return Err(invalid(
                    "shared DP-EP host prefix store requires portable unsplit host slabs",
                ));
            }
            let layout = Layout::new(&geometry[..1])?;
            let parts = match pool {
                Some(pool) => {
                    let rank0_part = pool
                        .device_parts(&layout)?
                        .into_iter()
                        .next()
                        .ok_or_else(|| invalid("shared DP-EP slab pool returned no device part"))?;
                    vec![Some(rank0_part); contexts.len()]
                }
                None => vec![None; contexts.len()],
            };
            (layout, parts)
        } else {
            let layout = Layout::new(&geometry)?;
            let parts = match pool {
                Some(pool) => pool.device_parts(&layout)?.into_iter().map(Some).collect(),
                None => vec![None; contexts.len()],
            };
            (layout, parts)
        };
        Transfers::start_parts(
            contexts,
            geometry,
            layout,
            parts,
            &self.gpu_cubins,
            Some(self.shared_gpu.clone()),
            self.copy_gate.clone(),
            &self.row_resolvers,
        )
    }
}

impl flare_selene::offload::CopierFactory for Copiers {
    fn mapped(
        &self,
        contexts: &[(usize, i32)],
        geometry: Vec<CacheGeometry>,
        slabs: &SlabPool,
    ) -> Result<flare_selene::SharedCopier> {
        Ok(std::sync::Arc::new(std::sync::Mutex::new(self.start(
            contexts,
            geometry,
            Some(slabs),
        )?)))
    }
    fn unmapped(
        &self,
        contexts: &[(usize, i32)],
        geometry: Vec<CacheGeometry>,
    ) -> Result<Box<dyn PageCopier>> {
        Ok(Box::new(self.start(contexts, geometry, None)?))
    }
}
