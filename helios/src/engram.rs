/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Host- or graph-produced n-gram requests and asynchronous compact-row delivery.

mod cache;
#[cfg(target_os = "linux")]
pub(crate) mod numa;
#[cfg(unix)]
mod prepared;
mod reader;
use crate::{
    Error, Result,
    cuda::{Event, PinnedHost, Stream},
    execution::{ExecutionManifest, GraphKind, Upload},
    os::ThpAdvice,
    startup::Phase,
};
#[cfg(unix)]
pub use prepared::{PlaneSource, PreparedTables, SourceSegment, TableSource};
#[cfg(all(test, target_os = "linux"))]
pub(crate) use reader::MappedPlane;
pub(crate) use reader::{Plane, PlaneSegment, Planes, ResidentPlanes};
#[cfg(feature = "server")]
use std::fmt::Write;
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

#[derive(Default)]
pub(crate) struct Stats {
    gathers: AtomicU64,
    gather_ns: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
    resident_rows: AtomicU64,
    capacity_rows: AtomicU64,
    cache_bytes: AtomicU64,
    resident_scale_bytes: AtomicU64,
    disk_reads: AtomicU64,
    disk_bytes: AtomicU64,
    disk_plan_ns: AtomicU64,
    disk_submit_ns: AtomicU64,
    disk_wait_ns: AtomicU64,
    disk_complete_ns: AtomicU64,
    prefetch_rows_loaded: AtomicU64,
    prefetch_errors: AtomicU64,
    coalesced_wait_timeouts: AtomicU64,
}

impl Stats {
    #[cfg(all(test, feature = "server"))]
    pub(crate) fn record_for_test(
        &self,
        gathers: u64,
        cache_bytes: u64,
        prefetch_rows_loaded: u64,
        prefetch_errors: u64,
    ) {
        self.gathers.store(gathers, Ordering::Relaxed);
        self.cache_bytes.store(cache_bytes, Ordering::Relaxed);
        self.prefetch_rows_loaded
            .store(prefetch_rows_loaded, Ordering::Relaxed);
        self.prefetch_errors
            .store(prefetch_errors, Ordering::Relaxed);
    }

    #[cfg(all(test, feature = "server"))]
    pub(crate) fn render(&self, text: &mut String) {
        Self::render_iter(std::iter::once(self), text);
    }

    #[cfg(feature = "server")]
    pub(crate) fn render_all(stores: &[Arc<Self>], text: &mut String) {
        if stores.is_empty() {
            return;
        }
        Self::render_iter(stores.iter().map(Arc::as_ref), text);
    }

    #[cfg(feature = "server")]
    fn render_iter<'a>(stores: impl Iterator<Item = &'a Self> + Clone, text: &mut String) {
        type Field = fn(&Stats) -> &AtomicU64;
        for (name, kind, help, field) in [
            (
                "gathers_total",
                "counter",
                "Embedding row gathers, excluding the wait for GPU-produced IDs.",
                (|s: &Self| &s.gathers) as Field,
            ),
            (
                "gather_nanoseconds_total",
                "counter",
                "Wall time staging embedding row gathers before signaling readiness, excluding deferred row-cache insertion.",
                (|s: &Self| &s.gather_ns) as Field,
            ),
            (
                "row_cache_hits_total",
                "counter",
                "Cached row hits; duplicate IDs within one gather count once.",
                (|s: &Self| &s.hits) as Field,
            ),
            (
                "row_cache_misses_total",
                "counter",
                "Cached row misses; duplicate IDs within one gather count once.",
                (|s: &Self| &s.misses) as Field,
            ),
            (
                "row_cache_evictions_total",
                "counter",
                "Resident rows replaced by other row IDs.",
                (|s: &Self| &s.evictions) as Field,
            ),
            (
                "row_cache_resident_rows",
                "gauge",
                "Rows held in the embedding row cache.",
                (|s: &Self| &s.resident_rows) as Field,
            ),
            (
                "row_cache_capacity_rows",
                "gauge",
                "Maximum rows held in the embedding row cache.",
                (|s: &Self| &s.capacity_rows) as Field,
            ),
            (
                "row_cache_bytes",
                "gauge",
                "Allocated embedding row payload, usage counters, index and bounded miss workspace bytes.",
                (|s: &Self| &s.cache_bytes) as Field,
            ),
            (
                "resident_scale_bytes",
                "gauge",
                "Resident scale-plane allocation bytes for disk-backed embedding tables, separate from the row cache.",
                (|s: &Self| &s.resident_scale_bytes) as Field,
            ),
            (
                "disk_reads_total",
                "counter",
                "Direct-I/O embedding read requests queued.",
                (|s: &Self| &s.disk_reads) as Field,
            ),
            (
                "disk_bytes_total",
                "counter",
                "Bytes requested by direct-I/O embedding reads.",
                (|s: &Self| &s.disk_bytes) as Field,
            ),
            (
                "disk_plan_nanoseconds_total",
                "counter",
                "Wall time building, sorting and coalescing disk row reads.",
                (|s: &Self| &s.disk_plan_ns) as Field,
            ),
            (
                "disk_submit_nanoseconds_total",
                "counter",
                "Cumulative worker wall time preparing and issuing disk read batches; Linux kernel submission is included in wait time.",
                (|s: &Self| &s.disk_submit_ns) as Field,
            ),
            (
                "disk_wait_nanoseconds_total",
                "counter",
                "Cumulative worker wall time in disk completion waits, including Linux io_uring submission.",
                (|s: &Self| &s.disk_wait_ns) as Field,
            ),
            (
                "disk_complete_nanoseconds_total",
                "counter",
                "Cumulative worker wall time processing disk completions and copying rows, excluding completion waits.",
                (|s: &Self| &s.disk_complete_ns) as Field,
            ),
            (
                "prefetch_rows_loaded_total",
                "counter",
                "Row-cache misses loaded from disk by advisory warming before a real gather requested them.",
                (|s: &Self| &s.prefetch_rows_loaded) as Field,
            ),
            (
                "prefetch_errors_total",
                "counter",
                "Disk errors ignored by advisory warming; real gathers still report storage failures.",
                (|s: &Self| &s.prefetch_errors) as Field,
            ),
            (
                "coalesced_wait_timeouts_total",
                "counter",
                "Coalesced shared-cache misses whose sibling wait timed out and fell back to an independent disk read.",
                (|s: &Self| &s.coalesced_wait_timeouts) as Field,
            ),
        ] {
            let total = stores.clone().fold(0u64, |acc, stats| {
                acc.saturating_add(field(stats).load(Ordering::Relaxed))
            });
            let _ = writeln!(
                text,
                "# HELP flare_engram_{name} {help}\n# TYPE flare_engram_{name} {kind}\nflare_engram_{name} {total}"
            );
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Storage {
    #[default]
    Disk,
    Ram,
}

/// Compacts container file indices across every delivery group's Engram planes
/// into dense `0..N` indices, opening each unique referenced container once via
/// `open_file`. Mapping every group that references the same container to the
/// same compacted file ID lets subsequent `Planes` equality deduplication
/// (`plan_group_row_cache_budgets`, `ResidentPlanes`) share one row cache and
/// one set of resident/mapped planes across ranks.
#[cfg_attr(not(any(feature = "runtime-core", test)), allow(dead_code))]
pub(crate) fn compact_file_indices<'a, T, E, F>(
    indices: impl IntoIterator<Item = &'a mut Index>,
    mut open_file: F,
) -> std::result::Result<Vec<T>, E>
where
    F: FnMut(usize) -> std::result::Result<T, E>,
{
    let mut mapped_files = std::collections::BTreeMap::new();
    let mut opened = Vec::new();
    for index in indices {
        for table in &mut index.tables {
            for plane in table.planes.iter_mut() {
                for segment in &mut plane.segments {
                    let target = match mapped_files.entry(segment.file) {
                        std::collections::btree_map::Entry::Occupied(entry) => *entry.get(),
                        std::collections::btree_map::Entry::Vacant(slot) => {
                            let next = opened.len();
                            opened.push(open_file(segment.file)?);
                            *slot.insert(next)
                        }
                    };
                    segment.file = target;
                }
            }
        }
    }
    Ok(opened)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Table {
    pub(crate) planes: Planes,
    /// Owning partition rank (`None` for shared tables); keeps partitioned delivery groups distinct.
    pub(crate) partition: Option<usize>,
    pub(crate) heads: usize,
    pub(crate) weights: String,
    pub(crate) scales: Option<String>,
    pub(crate) hashes: String,
    pub(crate) event: String,
    pub(crate) request: Option<String>,
    pub(crate) prefetch: Option<(String, usize)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Index {
    pub(crate) tables: Vec<Table>,
}

impl Index {
    /// Two ranks share one delivery group only when every table matches in
    /// planes, bindings, and partition ownership (`Table::partition`).
    pub(crate) fn shares_delivery_with(&self, other: &Self) -> bool {
        self == other
    }
}

impl Table {
    fn staging_payload_bytes(&self, max_tokens: usize) -> Result<usize> {
        self.planes.iter().try_fold(0usize, |total, plane| total.checked_add(plane.row_bytes))
            .and_then(|bytes| bytes.checked_mul(self.heads))
            .and_then(|bytes| bytes.checked_mul(max_tokens))
            .ok_or_else(|| "embedding staging exceeds host range".into())
    }
}

pub(crate) fn staging_bytes(index: &Index, max_tokens: usize) -> Result<u64> {
    index.tables.iter().try_fold(0u64, |total, table| {
        let payload = table.staging_payload_bytes(max_tokens)? as u64;
        payload.checked_add(4).and_then(|bytes| bytes.checked_mul(STAGING_FRAMES as u64))
            .and_then(|bytes| total.checked_add(bytes))
            .ok_or_else(|| "embedding staging exceeds the memory budget".into())
    })
}

pub(crate) fn prefetch_queue_bytes(index: &Index) -> Result<u64> {
    index.tables.iter().try_fold(0u64, |total, table| {
        let queue = table
            .prefetch
            .as_ref()
            .map_or(0u64, |&(_, cap)| cap as u64)
            .checked_mul(std::mem::size_of::<i64>() as u64)
            .ok_or("embedding prefetch queue exceeds the memory budget")?;
        total
            .checked_add(queue)
            .ok_or_else(|| "embedding prefetch queue exceeds the memory budget".into())
    })
}

pub(crate) use reader::TableCachePlan;

/// Plans per-group, per-table row-cache budgets across all delivery groups on one host.
///
/// Tables whose immutable [`Planes`] appear in only one delivery group receive a private
/// zero-lock [`RowCache`] (`TableCachePlan::Private`), matching single-group TP sizing exactly.
/// Tables whose [`Planes`] are shared across multiple DP-EP delivery groups receive one shared
/// sharded [`SharedRowCache`] (`TableCachePlan::Shared`) sized from the table's full proportional
/// share of `total_cache_bytes` minus every sharing group's bounded miss workspace, avoiding `W`-way
/// cache fragmentation while keeping aggregate host memory strictly within `total_cache_bytes`.
#[cfg_attr(not(any(feature = "runtime-core", test)), allow(dead_code))]
pub(crate) fn plan_group_row_cache_budgets(
    groups: &[(&Index, usize)],
    total_cache_bytes: u64,
) -> Result<Vec<Vec<TableCachePlan>>> {
    if total_cache_bytes == 0 {
        return Ok(groups
            .iter()
            .map(|(index, _)| vec![TableCachePlan::Disabled; index.tables.len()])
            .collect());
    }
    struct UniqueTable<'a> {
        planes: &'a Planes,
        sharing_count: usize,
        total_shared_workspace: usize,
    }
    let mut uniques: Vec<UniqueTable<'_>> = Vec::new();
    let mut refs: Vec<Vec<usize>> = Vec::with_capacity(groups.len());
    for &(index, max_tokens) in groups {
        let mut group_refs = Vec::with_capacity(index.tables.len());
        for table in &index.tables {
            let max_rows = max_tokens
                .checked_mul(table.heads)
                .ok_or("embedding row capacity exceeds host range")?;
            let ws = reader::cached_reader_shared_workspace_bytes(max_rows, table.planes.row_bytes())?;
            if let Some(pos) = uniques.iter().position(|u| u.planes == &table.planes) {
                uniques[pos].sharing_count += 1;
                uniques[pos].total_shared_workspace = uniques[pos]
                    .total_shared_workspace
                    .checked_add(ws)
                    .ok_or("embedding row cache workspace size overflow")?;
                group_refs.push(pos);
            } else {
                let pos = uniques.len();
                uniques.push(UniqueTable {
                    planes: &table.planes,
                    sharing_count: 1,
                    total_shared_workspace: ws,
                });
                group_refs.push(pos);
            }
        }
        refs.push(group_refs);
    }
    let unique_total_bytes: u128 = uniques.iter().map(|u| u.planes.total_nbytes()).sum();
    if unique_total_bytes == 0 {
        return Ok(groups
            .iter()
            .map(|(index, _)| vec![TableCachePlan::Disabled; index.tables.len()])
            .collect());
    }
    let mut unique_plans = Vec::with_capacity(uniques.len());
    for entry in &uniques {
        let table_total_budget =
            usize::try_from(total_cache_bytes as u128 * entry.planes.total_nbytes() / unique_total_bytes)
                .map_err(|_| "embedding row cache exceeds host address range")?;
        if table_total_budget == 0 {
            unique_plans.push(TableCachePlan::Disabled);
        } else if entry.sharing_count == 1 {
            unique_plans.push(TableCachePlan::Private {
                total_budget: table_total_budget,
            });
        } else {
            let shared_payload_budget = table_total_budget
                .checked_sub(entry.total_shared_workspace)
                .ok_or("embedding row cache budget cannot hold its bounded miss workspace")?;
            unique_plans.push(TableCachePlan::Shared {
                shared_payload_budget,
            });
        }
    }
    Ok(refs
        .into_iter()
        .map(|group_refs| group_refs.into_iter().map(|idx| unique_plans[idx]).collect())
        .collect())
}

struct Staging {
    data: PinnedHost,
    ready: PinnedHost,
    error: Mutex<Option<Error>>,
}

struct WorkerFrame<'a> {
    data: usize,
    data_bytes: usize,
    ready: &'a AtomicU32,
    error: &'a Mutex<Option<Error>>,
}

impl Staging {
    fn worker_frame(&self, data_bytes: usize) -> WorkerFrame<'_> {
        WorkerFrame {
            data: self.data.address(),
            data_bytes,
            ready: unsafe { &*(self.ready.address() as *const AtomicU32) },
            error: &self.error,
        }
    }
}

impl WorkerFrame<'_> {
    fn signal(&self, generation: u32) {
        self.ready.store(generation, Ordering::Release);
    }
}
#[derive(Clone, Copy)]
struct AdvisoryMailbox {
    address: usize,
    count: usize,
    flag: usize,
    max_rows: usize,
}

impl AdvisoryMailbox {
    /// Snapshot advisory row IDs published for `sequence` into `out`.
    ///
    /// Safety relies on the reader-thread serialization: this copy completes before
    /// `buffers.signal(job.generation)` releases the consuming graph, and every participating
    /// rank must retire that graph before the next submission can launch the producer and
    /// overwrite the mapped-host mailbox. The mailbox is not separately registered in
    /// `State::prepare`/`finish`; `CachedReader::warm` clamps every copied ID against plane
    /// bounds and drops negatives.
    fn snapshot(self, sequence: u64, out: &mut Vec<i64>) {
        out.clear();
        let ready = unsafe { &*(self.flag as *const AtomicU64) };
        if ready.load(Ordering::Acquire) != sequence {
            return;
        }
        let raw_count = unsafe { std::ptr::read_volatile(self.count as *const i64) };
        if raw_count <= 0 {
            return;
        }
        let count = (raw_count as usize).min(self.max_rows);
        let slice = unsafe { std::slice::from_raw_parts(self.address as *const i64, count) };
        out.extend_from_slice(slice);
    }
}

enum Requests {
    Host(Vec<i64>),
    Device {
        address: usize,
        flag: usize,
        sequence: u64,
        rows: usize,
        advisory: Option<AdvisoryMailbox>,
    },
}
impl Requests {
    fn rows(&self) -> usize {
        match self {
            Self::Host(ids) => ids.len(),
            Self::Device { rows, .. } => *rows,
        }
    }
    fn is_ready(&self, cancelled: &AtomicBool) -> bool {
        if cancelled.load(Ordering::Acquire) {
            return true;
        }
        match self {
            Self::Host(_) => true,
            Self::Device { flag, sequence, .. } => {
                let ready = unsafe { &*(*flag as *const AtomicU64) };
                ready.load(Ordering::Acquire) == *sequence
            }
        }
    }
    fn read_into(self, out: &mut Vec<i64>, cancelled: &AtomicBool) -> Result<()> {
        match self {
            Self::Host(ids) => {
                *out = ids;
                Ok(())
            }
            Self::Device {
                address,
                flag,
                sequence,
                rows,
                ..
            } => {
                let ready = unsafe { &*(flag as *const AtomicU64) };
                let mut wait_since: Option<Instant> = None;
                while ready.load(Ordering::Acquire) != sequence {
                    if cancelled.load(Ordering::Acquire) {
                        return Err("n-gram request cancelled".into());
                    }
                    wait_ready_backoff(&mut wait_since);
                }
                // Under PCIe relaxed ordering, the release store to `flag` can become
                // visible before earlier posted writes to `address[0..rows]` finish
                // landing. Require two consecutive Acquire-fenced volatile snapshots
                // to agree before gathering rows.
                let src_ptr = address as *const i64;
                read_device_mailbox(rows, cancelled, &mut wait_since, out, |idx| unsafe {
                    std::ptr::read_volatile(src_ptr.add(idx))
                })
            }
        }
    }
    #[cfg(test)]
    fn read(self, cancelled: &AtomicBool) -> Result<Vec<i64>> {
        let mut out = Vec::new();
        self.read_into(&mut out, cancelled)?;
        Ok(out)
    }
}

/// Settle a mapped-host Engram request mailbox by requiring two consecutive
/// `Acquire`-fenced volatile snapshots of `0..rows` to agree before gathering rows.
fn read_device_mailbox(
    rows: usize,
    cancelled: &AtomicBool,
    wait_since: &mut Option<Instant>,
    out: &mut Vec<i64>,
    mut read_word: impl FnMut(usize) -> i64,
) -> Result<()> {
    out.clear();
    out.resize(rows, 0);
    for attempt in 0..=crate::execution::readback::MAPPED_RETRY_LIMIT {
        std::sync::atomic::fence(Ordering::Acquire);
        for (dst, idx) in out.iter_mut().zip(0..rows) {
            *dst = read_word(idx);
        }
        std::sync::atomic::fence(Ordering::Acquire);
        let mut agreed = true;
        for (expected, idx) in out.iter().zip(0..rows) {
            if read_word(idx) != *expected {
                agreed = false;
                break;
            }
        }
        if agreed {
            return Ok(());
        }
        if cancelled.load(Ordering::Acquire) {
            return Err("n-gram request cancelled".into());
        }
        if attempt < crate::execution::readback::MAPPED_RETRY_LIMIT {
            wait_ready_backoff(wait_since);
        }
    }
    Err("n-gram request mailbox failed to settle".into())
}
const STAGING_FRAMES: usize = 2;
/// Rows warmed per advisory disk micro-batch before re-checking for a ready real gather.
const WARM_BATCH_ROWS: usize = 1024;
/// Tight-spin window before yielding while waiting for a GPU-produced Engram request.
const WAIT_READY_SPIN_MICROS: u64 = 200;
/// Yield window before micro-sleeping so idle reader threads do not starve sibling workers.
const WAIT_READY_YIELD_MICROS: u64 = 700;
/// Sleep granularity once a GPU wave is in flight beyond `WAIT_READY_YIELD_MICROS`.
const WAIT_READY_SLEEP_MICROS: u64 = 25;

#[inline]
fn wait_ready_backoff(wait_since: &mut Option<Instant>) {
    let start = *wait_since.get_or_insert_with(Instant::now);
    let elapsed = start.elapsed();
    if elapsed < Duration::from_micros(WAIT_READY_SPIN_MICROS) {
        std::hint::spin_loop();
    } else if elapsed < Duration::from_micros(WAIT_READY_YIELD_MICROS) {
        thread::yield_now();
    } else {
        thread::sleep(Duration::from_micros(WAIT_READY_SLEEP_MICROS));
    }
}

#[derive(Debug, PartialEq, Eq)]
enum ReaderAction {
    Gather,
    Warm,
    WaitReady,
    BlockRecv,
    Exit,
}

fn next_reader_action(
    held: &mut Option<Job>,
    receiver: &mpsc::Receiver<Job>,
    has_warm_work: bool,
    cancelled: &AtomicBool,
) -> ReaderAction {
    if held.is_none() {
        match receiver.try_recv() {
            Ok(job) => *held = Some(job),
            Err(mpsc::TryRecvError::Disconnected) => return ReaderAction::Exit,
            Err(mpsc::TryRecvError::Empty) => {}
        }
    }
    if held
        .as_ref()
        .is_some_and(|job| job.requests.is_ready(cancelled))
    {
        return ReaderAction::Gather;
    }
    if has_warm_work && !cancelled.load(Ordering::Acquire) {
        return ReaderAction::Warm;
    }
    if held.is_some() {
        ReaderAction::WaitReady
    } else {
        ReaderAction::BlockRecv
    }
}

struct Job {
    frame: usize,
    generation: u32,
    requests: Requests,
}

fn commit_gathered_misses(
    reader: &mut reader::Reader,
    buffers: &WorkerFrame<'_>,
    stop: &AtomicBool,
    pending_warm: &mut Vec<i64>,
    warm_cursor: &mut usize,
) {
    if stop.load(Ordering::Acquire) {
        reader.clear_pending_commit();
        return;
    }
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        reader.commit_misses();
    }))
    .is_err()
    {
        pending_warm.clear();
        *warm_cursor = 0;
        *buffers
            .error
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) =
            Some("Engram reader panicked".into());
        stop.store(true, Ordering::Release);
    }
}

fn run_reader_worker(
    reader: &mut reader::Reader,
    planes: Planes,
    prefetch_cap: usize,
    warm_batch: usize,
    frames: [WorkerFrame<'_>; STAGING_FRAMES],
    receiver: &mpsc::Receiver<Job>,
    stop: &AtomicBool,
) {
    let row_bytes = planes.row_bytes();
    let warm_batch = warm_batch.max(1);
    let mut held: Option<Job> = None;
    let mut pending_warm: Vec<i64> = Vec::with_capacity(prefetch_cap);
    let mut warm_cursor = 0usize;
    let mut ids_buf: Vec<i64> = Vec::new();
    let mut wait_since: Option<Instant> = None;
    loop {
        match next_reader_action(
            &mut held,
            receiver,
            warm_cursor < pending_warm.len(),
            stop,
        ) {
            ReaderAction::Gather => {
                wait_since = None;
                let job = held.take().unwrap();
                // Any unconsumed advisory tail from the previous step is superseded.
                pending_warm.clear();
                warm_cursor = 0;
                // Each frame stays owned until every rank retires its consuming graph.
                // The reader alone writes its data before publishing the ready flag.
                let buffers = &frames[job.frame];
                let advisory = match job.requests {
                    Requests::Device {
                        sequence,
                        advisory: Some(mailbox),
                        ..
                    } if prefetch_cap != 0 => Some((sequence, mailbox)),
                    _ => None,
                };
                let output_bytes = job.requests.rows() * row_bytes;
                assert!(output_bytes <= buffers.data_bytes);
                let output = unsafe {
                    std::slice::from_raw_parts_mut(buffers.data as *mut u8, output_bytes)
                };
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if stop.load(Ordering::Acquire) {
                        return Err("n-gram request cancelled".into());
                    }
                    job.requests.read_into(&mut ids_buf, stop)?;
                    reader.gather_into_output(&planes, &ids_buf, output)
                }))
                .unwrap_or_else(|_| Err("Engram reader panicked".into()));
                let has_pending_misses = match result {
                    Ok(pending) => {
                        if let Some((sequence, mailbox)) = advisory {
                            // Copy advisory IDs before the consuming graph can
                            // advance and overwrite the mailbox.
                            mailbox.snapshot(sequence, &mut pending_warm);
                        }
                        pending
                    }
                    Err(error) => {
                        output.fill(0);
                        *buffers
                            .error
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(error);
                        stop.store(true, Ordering::Release);
                        false
                    }
                };
                // Release failed reads too, so shutdown can drain the graph.
                buffers.signal(job.generation);
                if has_pending_misses {
                    commit_gathered_misses(
                        reader,
                        buffers,
                        stop,
                        &mut pending_warm,
                        &mut warm_cursor,
                    );
                }
            }
            ReaderAction::Warm => {
                wait_since = None;
                let end = (warm_cursor + warm_batch).min(pending_warm.len());
                // Advisory warming is best-effort and never poisons a staging frame.
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    reader.warm(&planes, &pending_warm[warm_cursor..end])
                }));
                warm_cursor = end;
                if warm_cursor >= pending_warm.len() {
                    pending_warm.clear();
                    warm_cursor = 0;
                }
            }
            ReaderAction::WaitReady => {
                wait_ready_backoff(&mut wait_since);
            }
            ReaderAction::BlockRecv => {
                wait_since = None;
                match receiver.recv() {
                    Ok(job) => held = Some(job),
                    Err(_) => break,
                }
            }
            ReaderAction::Exit => break,
        }
    }
}
#[derive(Clone, Copy, Default)]
struct State {
    sequence: u64,
    generation: u32,
    rows: usize,
    submitted: usize,
    completed: usize,
}
impl State {
    fn prepare(&mut self, rank: usize, sequence: u64, rows: usize, ranks: usize) -> Result<bool> {
        if sequence == 0 || rank >= ranks {
            return Err("invalid Engram submission identity".into());
        }
        let fresh = self.sequence != sequence;
        if fresh {
            if self.sequence > sequence
                || (self.sequence != 0 && self.completed != (1 << ranks) - 1)
            {
                return Err("Engram staging reused before all ranks completed".into());
            }
            *self = Self {
                sequence,
                generation: self.generation.wrapping_add(1),
                rows,
                submitted: 0,
                completed: 0,
            };
        }
        if self.rows != rows {
            return Err("ranks submitted different Engram row counts".into());
        }
        if self.submitted & (1 << rank) != 0 {
            return Err("rank submitted Engram generation twice".into());
        }
        self.submitted |= 1 << rank;
        Ok(fresh)
    }

    fn finish(&mut self, rank: usize, sequence: u64) -> Result<()> {
        if self.sequence != sequence || self.submitted & (1 << rank) == 0 {
            return Err("Engram completion does not match its submission".into());
        }
        if self.completed & (1 << rank) != 0 {
            return Err("rank completed Engram generation twice".into());
        }
        self.completed |= 1 << rank;
        Ok(())
    }
}

struct Layer {
    staging: Arc<[Staging; STAGING_FRAMES]>,
    sender: Option<mpsc::SyncSender<Job>>,
    worker: Option<JoinHandle<()>>,
    state: Mutex<[State; STAGING_FRAMES]>,
    cancelled: Arc<AtomicBool>,
}
impl Drop for Layer {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        self.sender.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

pub(crate) struct Shared {
    pub index: Arc<Index>,
    layers: Vec<Layer>,
    ranks: usize,
    max_tokens: usize,
    stats: Arc<Stats>,
    #[cfg(target_os = "linux")]
    mapped_planes: Vec<Arc<reader::MappedPlane>>,
}
impl Shared {
    #[cfg(test)]
    pub(crate) fn layout_fixture(index: Index, ranks: usize) -> Arc<Self> {
        Arc::new(Self {
            index: Arc::new(index),
            layers: Vec::new(),
            ranks,
            max_tokens: 4096,
            stats: Arc::new(Stats::default()),
            #[cfg(target_os = "linux")]
            mapped_planes: Vec::new(),
        })
    }

    #[cfg(all(test, target_os = "linux"))]
    pub(crate) fn layout_fixture_with_mapped_planes(
        index: Index,
        ranks: usize,
        mapped_planes: Vec<Arc<reader::MappedPlane>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            index: Arc::new(index),
            layers: Vec::new(),
            ranks,
            max_tokens: 4096,
            stats: Arc::new(Stats::default()),
            mapped_planes,
        })
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        index: Index,
        files: &[Arc<std::fs::File>],
        ranks: usize,
        max_tokens: usize,
        context: usize,
        device: i32,
        storage: Storage,
        cache_bytes: u64,
        workers: usize,
        resident_scales: bool,
        prefetch: bool,
        thp: ThpAdvice,
        progress: Option<&Phase>,
    ) -> Result<Arc<Self>> {
        let shared_planes = ResidentPlanes::new();
        Self::new_sharing(
            index,
            files,
            ranks,
            max_tokens,
            context,
            device,
            storage,
            false,
            cache_bytes,
            workers,
            resident_scales,
            prefetch,
            thp,
            progress,
            &shared_planes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn new_sharing(
        index: Index,
        files: &[Arc<std::fs::File>],
        ranks: usize,
        max_tokens: usize,
        context: usize,
        device: i32,
        storage: Storage,
        map_weights: bool,
        cache_bytes: u64,
        workers: usize,
        resident_scales: bool,
        prefetch: bool,
        thp: ThpAdvice,
        progress: Option<&Phase>,
        shared_planes: &ResidentPlanes,
    ) -> Result<Arc<Self>> {
        if (storage == Storage::Ram || map_weights) && cache_bytes != 0 {
            return Err("embedding row cache requires disk table storage".into());
        }
        let table_bytes: u128 = index
            .tables
            .iter()
            .map(|table| table.planes.total_nbytes())
            .sum();
        let plans = if cache_bytes == 0 || table_bytes == 0 {
            vec![TableCachePlan::Disabled; index.tables.len()]
        } else {
            index
                .tables
                .iter()
                .map(|table| {
                    let bytes = table.planes.total_nbytes();
                    let budget = usize::try_from(cache_bytes as u128 * bytes / table_bytes)
                        .map_err(|_| "embedding row cache exceeds host address range")?;
                    Ok(if budget == 0 {
                        TableCachePlan::Disabled
                    } else {
                        TableCachePlan::Private {
                            total_budget: budget,
                        }
                    })
                })
                .collect::<Result<Vec<_>>>()?
        };
        Self::new_sharing_with_plans(
            index,
            files,
            ranks,
            max_tokens,
            context,
            device,
            storage,
            map_weights,
            &plans,
            workers,
            resident_scales,
            prefetch,
            thp,
            progress,
            shared_planes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(any(feature = "runtime-core", test)), allow(dead_code))]
    pub(crate) fn new_sharing_with_plans(
        index: Index,
        files: &[Arc<std::fs::File>],
        ranks: usize,
        max_tokens: usize,
        context: usize,
        device: i32,
        storage: Storage,
        map_weights: bool,
        table_plans: &[TableCachePlan],
        workers: usize,
        resident_scales: bool,
        prefetch: bool,
        thp: ThpAdvice,
        progress: Option<&Phase>,
        shared_planes: &ResidentPlanes,
    ) -> Result<Arc<Self>> {
        if table_plans.len() != index.tables.len() {
            return Err("embedding row cache plan count differs from table count".into());
        }
        if (storage == Storage::Ram || map_weights)
            && table_plans.iter().any(|plan| plan.is_enabled())
        {
            return Err("embedding row cache requires disk table storage".into());
        }
        let index = Arc::new(index);
        let stats = Arc::new(Stats::default());
        let readers = index
            .tables
            .iter()
            .zip(table_plans.iter().copied())
            .map(|(table, cache_plan)| {
                let rows = max_tokens
                    .checked_mul(table.heads)
                    .ok_or("embedding row capacity exceeds host range")?;
                reader::Reader::from_files_sharing_planned(
                    files,
                    &table.planes,
                    storage == Storage::Ram,
                    map_weights,
                    cache_plan,
                    rows,
                    stats.clone(),
                    workers,
                    resident_scales,
                    thp,
                    progress,
                    shared_planes,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Self::with_readers(
            index,
            readers,
            ranks,
            max_tokens,
            context,
            device,
            stats,
            prefetch,
        )
    }

    fn with_readers(
        index: Arc<Index>,
        readers: Vec<reader::Reader>,
        ranks: usize,
        max_tokens: usize,
        context: usize,
        device: i32,
        stats: Arc<Stats>,
        prefetch: bool,
    ) -> Result<Arc<Self>> {
        if ranks == 0 || ranks > 16 || max_tokens == 0 || readers.len() != index.tables.len() {
            return Err("invalid embedding delivery geometry".into());
        }
        #[cfg(target_os = "linux")]
        let mapped_planes: Vec<Arc<reader::MappedPlane>> = readers
            .iter()
            .filter_map(reader::Reader::mapped_plane)
            .collect();
        let stream = Stream::open(context, device)?;
        #[cfg(target_os = "linux")]
        let pin_cpus = numa::resolve_device_target(crate::cuda::device_host_numa_id(device))
            .map(|target| target.cpus);
        let mut layers = Vec::new();
        for (table, mut reader) in index.tables.iter().zip(readers) {
            let staging_bytes = table.staging_payload_bytes(max_tokens)?;
            let mut staging = Vec::with_capacity(STAGING_FRAMES);
            for _ in 0..STAGING_FRAMES {
                staging.push(Staging {
                    data: stream.mapped_host_buffer(staging_bytes)?,
                    ready: stream.mapped_host_buffer(4)?,
                    error: Mutex::new(None),
                });
            }
            let staging: Arc<[Staging; STAGING_FRAMES]> = Arc::new(
                staging
                    .try_into()
                    .map_err(|_| "invalid Engram staging frame count")?,
            );
            let (sender, receiver) = mpsc::sync_channel::<Job>(STAGING_FRAMES);
            let buffers = staging.clone();
            let planes = table.planes.clone();
            let cancelled = Arc::new(AtomicBool::new(false));
            let stop = cancelled.clone();
            let prefetch_cap = if prefetch {
                table.prefetch.as_ref().map_or(0, |&(_, cap)| cap)
            } else {
                0
            };
            let warm_batch = WARM_BATCH_ROWS
                .min(max_tokens.saturating_mul(table.heads))
                .max(1);
            #[cfg(target_os = "linux")]
            let worker_cpus = pin_cpus.clone();
            let worker = thread::Builder::new()
                .name(format!("flare-{}", table.event))
                .spawn(move || {
                    #[cfg(target_os = "linux")]
                    if let Some(cpus) = &worker_cpus {
                        numa::pin_current_thread(cpus);
                    }
                    let frames = std::array::from_fn(|i| buffers[i].worker_frame(staging_bytes));
                    run_reader_worker(
                        &mut reader,
                        planes,
                        prefetch_cap,
                        warm_batch,
                        frames,
                        &receiver,
                        &stop,
                    );
                })
                .map_err(|e| format!("start Engram reader: {e}"))?;
            layers.push(Layer {
                staging,
                cancelled,
                sender: Some(sender),
                worker: Some(worker),
                state: Mutex::new(std::array::from_fn(|_| State::default())),
            });
        }
        Ok(Arc::new(Self {
            index,
            layers,
            ranks,
            max_tokens,
            stats,
            #[cfg(target_os = "linux")]
            mapped_planes,
        }))
    }

    #[cfg(feature = "server")]
    pub(crate) fn stats(&self) -> Arc<Stats> {
        self.stats.clone()
    }

    pub(crate) fn cache_bytes(&self) -> u64 {
        self.stats.cache_bytes.load(Ordering::Relaxed)
    }
    fn validate_start(&self, table: usize, rank: usize, sequence: u64, rows: usize) -> Result<()> {
        if rows > self.max_tokens * self.index.tables[table].heads {
            return Err("Engram input exceeds staged capacity".into());
        }
        let layer = &self.layers[table];
        let states = layer.state.lock().unwrap();
        for staging in layer.staging.iter() {
            if let Some(error) = staging.error.lock().unwrap().as_ref() {
                return Err(error.clone());
            }
        }
        let mut state = states[sequence as usize % STAGING_FRAMES];
        state.prepare(rank, sequence, rows, self.ranks)?;
        Ok(())
    }

    fn start(
        &self,
        table: usize,
        rank: usize,
        sequence: u64,
        requests: Requests,
    ) -> Result<(usize, u32)> {
        let rows = requests.rows();
        if rows > self.max_tokens * self.index.tables[table].heads {
            return Err("Engram input exceeds staged capacity".into());
        }
        let layer = &self.layers[table];
        let mut states = layer.state.lock().unwrap();
        for staging in layer.staging.iter() {
            if let Some(error) = staging.error.lock().unwrap().as_ref() {
                return Err(error.clone());
            }
        }
        let frame = sequence as usize % STAGING_FRAMES;
        let mut state = states[frame];
        let fresh = state.prepare(rank, sequence, rows, self.ranks)?;
        if fresh {
            layer
                .sender
                .as_ref()
                .unwrap()
                .send(Job {
                    frame,
                    generation: state.generation,
                    requests,
                })
                .map_err(|_| "Engram reader disconnected")?;
        }
        states[frame] = state;
        Ok((rows, state.generation))
    }
    fn finish(&self, rank: usize, sequence: u64) -> Result<()> {
        let mut error = None;
        for layer in &self.layers {
            let mut states = layer.state.lock().unwrap();
            let frame = sequence as usize % STAGING_FRAMES;
            states[frame].finish(rank, sequence)?;
            error = error.or_else(|| layer.staging[frame].error.lock().unwrap().clone());
        }
        error.map_or(Ok(()), Err)
    }
}

/// Returns unique host-mapped Engram weight bytes that are not yet reflected as locked
/// in Linux `MemAvailable`, deduplicating shared `MappedPlane` instances across ranks and
/// delivery groups by pointer identity.
#[cfg_attr(not(any(feature = "server", feature = "runtime-core", test)), allow(dead_code))]
pub(crate) fn pending_mapped_weight_bytes_from_shared<'a>(
    shared: impl IntoIterator<Item = &'a Shared>,
) -> u64 {
    #[cfg(target_os = "linux")]
    {
        let mut seen: Vec<usize> = Vec::new();
        let mut total = 0u64;
        for group in shared {
            for plane in &group.mapped_planes {
                let ptr = Arc::as_ptr(plane) as usize;
                if !seen.contains(&ptr) {
                    seen.push(ptr);
                    total = total.saturating_add(plane.pending_unaccounted_bytes());
                }
            }
        }
        total
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = shared;
        0
    }
}

/// Returns unique unaccounted host-mapped Engram weight bytes across rank `Binding`s,
/// deduplicating shared planes so multi-rank DP-EP boots count each weight plane once.
#[cfg_attr(not(any(feature = "server", test)), allow(dead_code))]
pub(crate) fn pending_mapped_weight_bytes<'a>(
    bindings: impl IntoIterator<Item = &'a Binding>,
) -> u64 {
    pending_mapped_weight_bytes_from_shared(bindings.into_iter().map(|b| b.shared.as_ref()))
}

#[derive(Clone)]
pub struct Binding {
    pub(crate) shared: Arc<Shared>,
    pub(crate) rank: usize,
    pub(crate) events: Vec<usize>,
}
impl std::fmt::Debug for Binding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngramBinding")
            .field("rank", &self.rank)
            .finish()
    }
}
struct Transfer {
    stream: Stream,
    flags: [usize; STAGING_FRAMES],
    mapped_data: [usize; STAGING_FRAMES],
    weights: usize,
    scales: Option<usize>,
    event: usize,
    request: Option<(usize, usize)>,
    prefetch: Option<AdvisoryMailbox>,
}
pub(crate) struct Transfers {
    binding: Binding,
    layers: Vec<Transfer>,
}
impl Transfers {
    pub fn new(binding: Binding, manifest: &ExecutionManifest, map_data: bool) -> Result<Self> {
        if let Some(buffer) = manifest
            .buffers
            .iter()
            .find(|buffer| buffer.name == "readiness_timestamps")
        {
            if buffer.shape[1] / 3 != binding.shared.index.tables.len() {
                return Err(
                    "readiness interval count differs from the embedding table catalog".into(),
                );
            }
        }
        let mut layers = Vec::new();
        for (i, table) in binding.shared.index.tables.iter().enumerate() {
            let stream = Stream::open(manifest.context, manifest.device)?;
            let mut flags = [0; STAGING_FRAMES];
            let mut mapped_data = [0; STAGING_FRAMES];
            for (frame, staging) in binding.shared.layers[i].staging.iter().enumerate() {
                flags[frame] = stream.mapped_address(&staging.ready)?;
                if map_data {
                    mapped_data[frame] = stream.mapped_address(&staging.data)?;
                }
            }
            let resolve_mailbox = |name: &str| -> Result<(usize, usize)> {
                let buffer = manifest.buffer(name)?;
                let address = stream.host_address(buffer.address, buffer.nbytes)?;
                Ok((address, buffer.nbytes))
            };
            let request = table
                .request
                .as_deref()
                .map(|name| {
                    let (address, nbytes) = resolve_mailbox(name)?;
                    let required = binding
                        .shared
                        .max_tokens
                        .checked_mul(table.heads)
                        .and_then(|rows| rows.checked_add(1))
                        .and_then(|slots| slots.checked_mul(std::mem::size_of::<i64>()))
                        .ok_or("n-gram request mailbox exceeds host range")?;
                    if nbytes < required {
                        return Err("n-gram request mailbox is smaller than staged capacity".into());
                    }
                    Ok::<_, Error>((address, address + nbytes - 8))
                })
                .transpose()?;
            let prefetch = table
                .prefetch
                .as_ref()
                .map(|(name, max_rows)| {
                    let (address, nbytes) = resolve_mailbox(name)?;
                    let required = max_rows
                        .checked_add(2)
                        .and_then(|slots| slots.checked_mul(std::mem::size_of::<i64>()))
                        .ok_or("n-gram prefetch mailbox exceeds host range")?;
                    if nbytes < required {
                        return Err(
                            "n-gram prefetch mailbox is smaller than declared capacity".into(),
                        );
                    }
                    Ok::<_, Error>(AdvisoryMailbox {
                        address,
                        count: address + nbytes - 16,
                        flag: address + nbytes - 8,
                        max_rows: *max_rows,
                    })
                })
                .transpose()?;
            layers.push(Transfer {
                stream,
                flags,
                mapped_data,
                weights: manifest.buffer(&table.weights)?.address,
                scales: table
                    .scales
                    .as_deref()
                    .map(|name| Ok::<_, Error>(manifest.buffer(name)?.address))
                    .transpose()?,
                event: binding.events[i],
                request,
                prefetch,
            });
        }
        Ok(Self { binding, layers })
    }
    pub fn validate(&self, sequence: u64, tokens: usize, uploads: &[Upload<'_>]) -> Result<()> {
        for (i, (transfer, table)) in self
            .layers
            .iter()
            .zip(&self.binding.shared.index.tables)
            .enumerate()
        {
            let rows = if transfer.request.is_some() {
                tokens
                    .checked_mul(table.heads)
                    .ok_or("Engram row count overflow")?
            } else {
                let upload = uploads
                    .iter()
                    .find(|u| u.buffer == table.hashes)
                    .ok_or("step lacks n-gram hash IDs")?;
                if upload.offset != 0 || upload.bytes.len() % (table.heads * 8) != 0 {
                    return Err("invalid n-gram hash upload".into());
                }
                upload.bytes.len() / 8
            };
            self.binding
                .shared
                .validate_start(i, self.binding.rank, sequence, rows)?;
        }
        Ok(())
    }

    pub fn enqueue(
        &self,
        sequence: u64,
        tokens: usize,
        uploads: &[Upload<'_>],
        inputs_ready: &Event,
        compute: Option<&crate::queued_copy::QueuedCopy>,
    ) -> Result<()> {
        self.validate(sequence, tokens, uploads)?;
        for (i, (transfer, table)) in self
            .layers
            .iter()
            .zip(&self.binding.shared.index.tables)
            .enumerate()
        {
            let heads = table.heads;
            let requests = if let Some((address, flag)) = transfer.request {
                Requests::Device {
                    address,
                    flag,
                    sequence,
                    rows: tokens * heads,
                    advisory: transfer.prefetch,
                }
            } else {
                let upload = uploads
                    .iter()
                    .find(|u| u.buffer == table.hashes)
                    .ok_or("step lacks n-gram hash IDs")?;
                if upload.offset != 0 || upload.bytes.len() % (heads * 8) != 0 {
                    return Err("invalid n-gram hash upload".into());
                }
                #[cfg(target_endian = "little")]
                let host_ids = {
                    let count = upload.bytes.len() / 8;
                    let mut ids = vec![0i64; count];
                    // SAFETY: `upload.bytes.len() == count * 8` and target is little-endian.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            upload.bytes.as_ptr(),
                            ids.as_mut_ptr().cast::<u8>(),
                            upload.bytes.len(),
                        );
                    }
                    ids
                };
                #[cfg(not(target_endian = "little"))]
                let host_ids = upload
                    .bytes
                    .chunks_exact(8)
                    .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                Requests::Host(host_ids)
            };
            let (rows, generation) =
                self.binding
                    .shared
                    .start(i, self.binding.rank, sequence, requests)?;
            let frame = sequence as usize % STAGING_FRAMES;
            let staging = &self.binding.shared.layers[i].staging[frame];
            // The model stream records inputs_ready after the preceding graph, so the upload
            // cannot overwrite tables still consumed by that graph. Each graph waits for
            // its host gather before the following graph can overwrite the mailbox.
            transfer.stream.wait(inputs_ready)?;
            unsafe {
                // The reader publishes each staging generation on both success and failure.
                // A queued stream memory wait can block the expert uploads the previous graph needs.
                match compute {
                    Some(kernel) => {
                        kernel.wait_for_rows(&transfer.stream, transfer.flags[frame], generation)?
                    }
                    None => transfer.stream.wait_value(transfer.flags[frame], generation)?,
                }
                let upload = |dst, offset, bytes| match compute {
                    Some(kernel) => kernel.copy(
                        &transfer.stream, dst, transfer.mapped_data[frame] + offset, bytes,
                    ),
                    None => transfer.stream.upload(dst, &staging.data, offset, bytes),
                };
                upload(transfer.weights, 0, rows * table.planes.weights.row_bytes)?;
                if let (Some(scales_dst), Some(scales_plane)) =
                    (transfer.scales, &table.planes.scales)
                {
                    upload(
                        scales_dst,
                        rows * table.planes.weights.row_bytes,
                        rows * scales_plane.row_bytes,
                    )?;
                }
                // The consumer is enqueued before a following submission re-records this event.
                transfer.stream.record_borrowed(transfer.event)?;
            }
        }
        Ok(())
    }
    pub fn finish(&self, sequence: u64) -> Result<()> {
        self.binding.shared.finish(self.binding.rank, sequence)
    }
    pub fn cancel(&self) {
        for layer in &self.binding.shared.layers {
            layer.cancelled.store(true, Ordering::Release);
        }
    }
    pub fn drain(&self) -> Result<()> {
        let mut error = None;
        for transfer in &self.layers {
            error = error.or(transfer.stream.synchronize().err());
        }
        error.map_or(Ok(()), Err)
    }
}

pub(crate) fn consumes(kind: GraphKind) -> bool {
    matches!(
        kind,
        GraphKind::Prefill
            | GraphKind::TerminalPrefill
            | GraphKind::ScoredPrefill
            | GraphKind::Decode
            | GraphKind::Speculative
            | GraphKind::Mixed
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staging_budget_covers_two_payloads_and_ready_flags_per_table() {
        let table = Table {
            planes: Planes::two(
                Plane::single(0, 0, 1024, 64),
                Plane::single(0, 1024, 128, 8),
            ),
            partition: None,
            heads: 4, weights: "weights".into(), scales: Some("scales".into()),
            hashes: "hashes".into(), event: "ready".into(), request: None,
            prefetch: None,
        };
        let index = Index { tables: vec![table.clone(), table] };
        assert_eq!(staging_bytes(&index, 128).unwrap(), 2 * 2 * (128 * 4 * (64 + 8) + 4));
        assert!(staging_bytes(&index, usize::MAX).is_err());
    }

    #[test]
    fn plan_group_row_cache_budgets_shares_dp_ep_tables_and_keeps_single_group_private() {
        let gib = 1u64 << 30;
        let make_table = |file: usize, offset: u64, partition: Option<usize>| Table {
            planes: Planes::two(
                Plane::single(file, offset, 100_000 * 256, 256),
                Plane::single(file, offset + 100_000 * 256, 100_000 * 8, 8),
            ),
            partition,
            heads: 8,
            weights: "w".into(),
            scales: Some("s".into()),
            hashes: "h".into(),
            event: "e".into(),
            request: None,
            prefetch: None,
        };
        let t0 = make_table(0, 0, None);
        let t1 = make_table(1, 0, None);
        let single_index = Index {
            tables: vec![t0.clone(), t1.clone()],
        };

        // 1. Disabled when total budget == 0.
        let disabled = plan_group_row_cache_budgets(&[(&single_index, 4096)], 0).unwrap();
        assert_eq!(
            disabled,
            vec![vec![TableCachePlan::Disabled, TableCachePlan::Disabled]]
        );

        // 2. Single delivery group (TP4 / TP1): keeps Private zero-lock RowCache with 2 GiB/table.
        let single = plan_group_row_cache_budgets(&[(&single_index, 4096)], 4 * gib).unwrap();
        assert_eq!(
            single,
            vec![vec![
                TableCachePlan::Private {
                    total_budget: (2 * gib) as usize,
                },
                TableCachePlan::Private {
                    total_budget: (2 * gib) as usize,
                },
            ]]
        );

        // 3. DP4-EP4 (4 delivery groups sharing the same 2 tables): allocates ONE SharedRowCache
        //    per table using the full 2 GiB/table share minus 4x bounded workspaces (~1.96 GiB
        //    shared payload vs ~0.50 GiB legacy split = ~3.9x unique cached rows within 4 GiB).
        let dp_indices: Vec<Index> = (0..4)
            .map(|rank| Index {
                tables: vec![make_table(0, 0, Some(rank)), make_table(1, 0, Some(rank))],
            })
            .collect();
        let dp_specs: Vec<(&Index, usize)> = dp_indices.iter().map(|idx| (idx, 4096)).collect();
        let dp_plans = plan_group_row_cache_budgets(&dp_specs, 4 * gib).unwrap();
        assert_eq!(dp_plans.len(), 4);
        let ws = reader::cached_reader_shared_workspace_bytes(4096 * 8, 264).unwrap();
        let expected_shared_payload = (2 * gib) as usize - 4 * ws;
        for group_plan in &dp_plans {
            assert_eq!(
                group_plan,
                &vec![
                    TableCachePlan::Shared {
                        shared_payload_budget: expected_shared_payload,
                    },
                    TableCachePlan::Shared {
                        shared_payload_budget: expected_shared_payload,
                    },
                ]
            );
        }
        // Aggregate host RAM across all 4 ranks (2 shared payloads + 8 workspaces) equals 4 GiB.
        assert_eq!(2 * expected_shared_payload + 8 * ws, (4 * gib) as usize);

        // 4. Mixed topology (1 shared table + 1 rank-distinct table per rank): shared table uses
        //    SharedRowCache while distinct per-rank tables keep Private zero-lock RowCache.
        let mixed_indices: Vec<Index> = (0..2)
            .map(|rank| Index {
                tables: vec![
                    make_table(0, 0, Some(rank)),
                    make_table(rank + 1, 0, Some(rank)),
                ],
            })
            .collect();
        let mixed_specs: Vec<(&Index, usize)> =
            mixed_indices.iter().map(|idx| (idx, 1024)).collect();
        let mixed = plan_group_row_cache_budgets(&mixed_specs, 3 * gib).unwrap();
        assert!(matches!(mixed[0][0], TableCachePlan::Shared { .. }));
        assert!(matches!(mixed[1][0], TableCachePlan::Shared { .. }));
        assert_eq!(mixed[0][0], mixed[1][0]);
        assert!(matches!(mixed[0][1], TableCachePlan::Private { .. }));
        assert!(matches!(mixed[1][1], TableCachePlan::Private { .. }));

        // 5. Budget too small for 4x shared workspaces fails cleanly.
        assert!(plan_group_row_cache_budgets(&dp_specs, (ws * 4) as u64).is_err());
    }

    #[test]
    fn two_frames_require_all_rank_retirement_before_reuse() {
        let mut states: [State; STAGING_FRAMES] = std::array::from_fn(|_| State::default());
        for sequence in 1..=2 {
            let state = &mut states[sequence as usize % STAGING_FRAMES];
            assert!(state.prepare(0, sequence, 24, 2).unwrap());
            assert!(!state.prepare(1, sequence, 24, 2).unwrap());
        }
        let first = &mut states[1];
        first.finish(0, 1).unwrap();
        assert!(first.prepare(0, 3, 48, 2).is_err());
        assert_eq!(first.sequence, 1);
        first.finish(1, 1).unwrap();
        assert!(first.prepare(0, 3, 48, 2).unwrap());
        assert_eq!(first.generation, 2);
        assert_eq!(first.rows, 48);
        assert_eq!(states[0].sequence, 2);
        assert_eq!(states[0].completed, 0);
    }

    #[test]
    fn frame_rejects_stale_duplicate_and_mismatched_rank_work() {
        let mut state = State::default();
        assert!(state.prepare(0, 0, 24, 2).is_err());
        assert!(state.prepare(2, 1, 24, 2).is_err());
        state.prepare(0, 1, 24, 2).unwrap();
        assert!(state.prepare(0, 1, 24, 2).is_err());
        assert!(state.prepare(1, 1, 48, 2).is_err());
        assert!(state.finish(1, 1).is_err());
        assert!(state.finish(0, 3).is_err());
        state.prepare(1, 1, 24, 2).unwrap();
        state.finish(0, 1).unwrap();
        assert!(state.finish(0, 1).is_err());
        state.finish(1, 1).unwrap();
        state.prepare(0, 3, 24, 2).unwrap();
        assert!(state.prepare(1, 1, 24, 2).is_err());
    }

    #[test]
    fn device_request_wait_observes_publication_and_cancellation() {
        let ids = [17i64, 31, 47];
        let flag = AtomicU64::new(0);
        let cancelled = AtomicBool::new(false);
        let request = || Requests::Device {
            address: ids.as_ptr() as usize,
            flag: &flag as *const AtomicU64 as usize,
            sequence: 7,
            rows: ids.len(),
            advisory: None,
        };
        thread::scope(|scope| {
            let worker = scope.spawn(|| request().read(&cancelled));
            flag.store(7, Ordering::Release);
            assert_eq!(worker.join().unwrap().unwrap(), ids);
        });
        flag.store(0, Ordering::Release);
        cancelled.store(true, Ordering::Release);
        assert!(request().read(&cancelled).is_err());
    }

    #[test]
    fn device_request_mailbox_double_read_recovers_from_torn_reads_and_fails_closed() {
        let cancelled = AtomicBool::new(false);
        let mut wait_since = None;
        let mut out = Vec::new();

        // 1. Torn first snapshot (pass 0 sees stale tail, pass 1 sees fresh tail) retries
        //    and succeeds once two consecutive snapshots agree.
        let mut calls = 0usize;
        read_device_mailbox(4, &cancelled, &mut wait_since, &mut out, |idx| {
            let pass = calls / 4;
            calls += 1;
            match pass {
                0 => [10, 11, 2, 3][idx], // torn prefix/tail
                _ => [10, 11, 12, 13][idx],
            }
        })
        .unwrap();
        assert_eq!(out, vec![10, 11, 12, 13]);
        assert!(calls >= 12, "expected retry after torn attempt");

        // 2. Persistent disagreement across the retry bound fails closed.
        let mut step = 0i64;
        let mut wait_since = None;
        let err = read_device_mailbox(4, &cancelled, &mut wait_since, &mut out, |idx| {
            step += 1;
            step + idx as i64
        })
        .unwrap_err();
        assert!(err.to_string().contains("failed to settle"), "{err}");

        // 3. Cancellation aborts retries immediately.
        cancelled.store(true, Ordering::Release);
        let mut step = 0i64;
        let mut wait_since = None;
        let err = read_device_mailbox(4, &cancelled, &mut wait_since, &mut out, |idx| {
            step += 1;
            step + idx as i64
        })
        .unwrap_err();
        assert!(err.to_string().contains("cancelled"), "{err}");
    }

    #[test]
    fn advisory_mailbox_snapshot_validates_sequence_and_clamps_row_count() {
        let storage = [11i64, 22, 33, 44, 3, 9];
        let mailbox = AdvisoryMailbox {
            address: storage.as_ptr() as usize,
            count: unsafe { storage.as_ptr().add(4) } as usize,
            flag: unsafe { storage.as_ptr().add(5) } as usize,
            max_rows: 4,
        };
        let mut out = vec![99];
        // Mismatched sequence yields empty snapshot.
        mailbox.snapshot(8, &mut out);
        assert!(out.is_empty());
        // Matching sequence copies exact count.
        mailbox.snapshot(9, &mut out);
        assert_eq!(out, vec![11, 22, 33]);
        // Excessive count is clamped to max_rows.
        unsafe { std::ptr::write_volatile(mailbox.count as *mut i64, 999) };
        mailbox.snapshot(9, &mut out);
        assert_eq!(out, vec![11, 22, 33, 44]);
        // Non-positive count yields empty snapshot.
        unsafe { std::ptr::write_volatile(mailbox.count as *mut i64, 0) };
        mailbox.snapshot(9, &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn reader_action_prefers_ready_or_cancelled_gather_over_advisory_warming() {
        let ids = [3i64, 7];
        let flag = AtomicU64::new(0);
        let cancelled = AtomicBool::new(false);
        let (sender, receiver) = mpsc::sync_channel::<Job>(STAGING_FRAMES);
        let mut held = None;

        // Idle with advisory work warms immediately.
        assert_eq!(
            next_reader_action(&mut held, &receiver, true, &cancelled),
            ReaderAction::Warm
        );
        // Enqueue an unpublished device job: reader holds it and yields to warming.
        sender
            .send(Job {
                frame: 0,
                generation: 1,
                requests: Requests::Device {
                    address: ids.as_ptr() as usize,
                    flag: &flag as *const AtomicU64 as usize,
                    sequence: 5,
                    rows: ids.len(),
                    advisory: None,
                },
            })
            .unwrap();
        assert_eq!(
            next_reader_action(&mut held, &receiver, true, &cancelled),
            ReaderAction::Warm
        );
        assert!(held.is_some());
        // Once published, the held gather immediately outranks warming.
        flag.store(5, Ordering::Release);
        assert_eq!(
            next_reader_action(&mut held, &receiver, true, &cancelled),
            ReaderAction::Gather
        );
        held = None;

        // An unpublished held job must still yield Gather when cancelled so its frame releases.
        flag.store(0, Ordering::Release);
        sender
            .send(Job {
                frame: 1,
                generation: 2,
                requests: Requests::Device {
                    address: ids.as_ptr() as usize,
                    flag: &flag as *const AtomicU64 as usize,
                    sequence: 6,
                    rows: ids.len(),
                    advisory: None,
                },
            })
            .unwrap();
        assert_eq!(
            next_reader_action(&mut held, &receiver, false, &cancelled),
            ReaderAction::WaitReady
        );
        cancelled.store(true, Ordering::Release);
        assert_eq!(
            next_reader_action(&mut held, &receiver, true, &cancelled),
            ReaderAction::Gather
        );
        held = None;
        // Disconnecting with nothing held exits cleanly.
        drop(sender);
        assert_eq!(
            next_reader_action(&mut held, &receiver, true, &cancelled),
            ReaderAction::Exit
        );
    }

    #[test]
    fn deferred_commit_populates_output_before_cache_insertion() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-deferred-{}.bin",
            std::process::id()
        ));
        let rows = 64;
        let bytes: Vec<u8> = (0..rows * (80 + 10))
            .map(|i| ((i * 29 + 7) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, 0, rows * 80, 80),
            Plane::single(0, (rows * 80) as u64, rows * 10, 10),
        );
        let stats = Arc::new(Stats::default());
        let file = Arc::new(crate::os::direct_file(&path, false).unwrap());
        let mut reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            4096,
            16,
            stats.clone(),
            1,
            false,
        )
        .unwrap();
        let mut reference = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            1 << 20,
            16,
            Arc::default(),
            1,
            false,
        )
        .unwrap();
        let ids = [3i64, 17, 3, -1];
        let mut output = vec![0xa5u8; ids.len() * 90];
        let pending = reader
            .gather_into_output(&planes, &ids, &mut output)
            .unwrap();
        assert!(pending);
        assert_eq!(stats.gathers.load(Ordering::Relaxed), 1);
        let gather_ns_before_commit = stats.gather_ns.load(Ordering::Relaxed);
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 0);
        let mut ref_output = vec![0x3cu8; ids.len() * 90];
        reference.gather(&planes, &ids, &mut ref_output).unwrap();
        assert_eq!(output, ref_output);
        drop(reference);
        assert_eq!(&output[..80], &bytes[3 * 80..4 * 80]);
        assert_eq!(&output[80..160], &bytes[17 * 80..18 * 80]);
        assert_eq!(&output[160..240], &bytes[3 * 80..4 * 80]);
        assert_eq!(&output[240..320], &[0u8; 80]);
        assert_eq!(&output[320..330], &bytes[rows * 80 + 3 * 10..rows * 80 + 4 * 10]);
        assert_eq!(&output[330..340], &bytes[rows * 80 + 17 * 10..rows * 80 + 18 * 10]);
        assert_eq!(&output[340..350], &bytes[rows * 80 + 3 * 10..rows * 80 + 4 * 10]);
        assert_eq!(&output[350..360], &[0u8; 10]);

        reader.commit_misses();
        assert_eq!(stats.gathers.load(Ordering::Relaxed), 1);
        assert_eq!(
            stats.gather_ns.load(Ordering::Relaxed),
            gather_ns_before_commit
        );
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 2);
        #[cfg(feature = "server")]
        {
            let mut rendered = String::new();
            stats.render(&mut rendered);
            assert!(rendered.contains(
                "# HELP flare_engram_gather_nanoseconds_total Wall time staging embedding row gathers before signaling readiness, excluding deferred row-cache insertion."
            ));
        }

        let reads_after_first = stats.disk_reads.load(Ordering::Relaxed);
        let mut second = vec![0x5au8; ids.len() * 90];
        assert!(
            !reader
                .gather_into_output(&planes, &ids, &mut second)
                .unwrap()
        );
        assert_eq!(second, output);
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads_after_first);

        // Overflow the bounded 4-way sets across batches to verify batched added/evicted counts.
        let capacity = stats.capacity_rows.load(Ordering::Relaxed) as usize;
        assert!(capacity > 0 && capacity < rows);
        let mut sweep_out = vec![0u8; 16 * 90];
        for chunk in (0..rows as i64).collect::<Vec<_>>().chunks(16) {
            if reader
                .gather_into_output(&planes, chunk, &mut sweep_out[..chunk.len() * 90])
                .unwrap()
            {
                reader.commit_misses();
            }
        }
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), capacity as u64);
        assert!(stats.evictions.load(Ordering::Relaxed) > 0);
        drop(reader);

        let mut uncached = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            0,
            16,
            Arc::default(),
            1,
            false,
        )
        .unwrap();
        let mut padding_only = vec![0xffu8; 90];
        assert!(
            !uncached
                .gather_into_output(&planes, &[-1], &mut padding_only)
                .unwrap()
        );
        assert_eq!(padding_only, vec![0u8; 90]);
        let mut uncached_out = vec![0u8; ids.len() * 90];
        assert!(
            !uncached
                .gather_into_output(&planes, &ids, &mut uncached_out)
                .unwrap()
        );
        assert_eq!(uncached_out, output);

        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn pending_commit_clears_across_validation_errors_disk_errors_and_warming() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-pending-commit-{}.bin",
            std::process::id()
        ));
        let rows = 64;
        let bytes: Vec<u8> = (0..rows * 90)
            .map(|i| ((i * 19 + 11) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, 0, rows * 80, 80),
            Plane::single(0, (rows * 80) as u64, rows * 10, 10),
        );
        let stats = Arc::new(Stats::default());
        let file = Arc::new(crate::os::direct_file(&path, false).unwrap());
        let mut reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            1 << 20,
            4,
            stats.clone(),
            1,
            false,
        )
        .unwrap();

        // 1. Staging size mismatch in Reader::gather_into_output clears prior pending_commit.
        let mut out = vec![0u8; 2 * 90];
        assert!(reader.gather_into_output(&planes, &[3, 17], &mut out).unwrap());
        assert!(reader.gather_into_output(&planes, &[3], &mut out).is_err());
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 0);

        // 2. Out-of-range row ID in Reader::gather_into_output clears prior pending_commit.
        assert!(reader.gather_into_output(&planes, &[3, 17], &mut out).unwrap());
        let mut one = vec![0u8; 90];
        assert!(
            reader
                .gather_into_output(&planes, &[rows as i64], &mut one)
                .is_err()
        );
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 0);

        // 3. Workspace max_rows overflow in CachedReader::gather_into_output clears prior pending_commit.
        assert!(reader.gather_into_output(&planes, &[3, 17], &mut out).unwrap());
        let mut five = vec![0u8; 5 * 90];
        assert!(
            reader
                .gather_into_output(&planes, &[1, 2, 3, 4, 5], &mut five)
                .is_err()
        );
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 0);

        // 4. Advisory warm (including multi-chunk batches past max_rows) clears prior
        // uncommitted misses and never leaves stale commit state.
        assert!(reader.gather_into_output(&planes, &[3, 17], &mut out).unwrap());
        assert_eq!(reader.warm(&planes, &[42, 43, 44, 45, 46]).unwrap(), 5);
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 5);
        assert_eq!(stats.prefetch_rows_loaded.load(Ordering::Relaxed), 5);
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 5);
        let reads_before_probe = stats.disk_reads.load(Ordering::Relaxed);
        assert!(!reader.gather_into_output(&planes, &[42, 46], &mut out).unwrap());
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads_before_probe);
        assert!(reader.gather_into_output(&planes, &[3], &mut one).unwrap());
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 6);

        // 5. Disk read failures in gather_into_output and warm clear pending state so
        // truncated bytes never enter RowCache.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(0)
            .unwrap();
        assert!(reader.gather_into_output(&planes, &[25], &mut one).is_err());
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 6);
        assert!(reader.warm(&planes, &[26]).is_err());
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 6);

        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn worker_catches_commit_panic_and_drains_pipelined_frame_or_skips_on_stop() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-commit-panic-{}.bin",
            std::process::id()
        ));
        let rows = 64;
        let bytes: Vec<u8> = (0..rows * 90)
            .map(|i| ((i * 37 + 5) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, 0, rows * 80, 80),
            Plane::single(0, (rows * 80) as u64, rows * 10, 10),
        );
        let file = Arc::new(crate::os::direct_file(&path, false).unwrap());

        // Teardown path: when `stop` is already set after staging, `commit_gathered_misses`
        // skips `commit_misses` (even if `RowCache` payload is truncated) and clears state.
        let teardown_stats = Arc::new(Stats::default());
        let mut teardown_reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            1 << 20,
            8,
            teardown_stats.clone(),
            1,
            false,
        )
        .unwrap();
        let mut staged = vec![0u8; 2 * 90];
        assert!(
            teardown_reader
                .gather_into_output(&planes, &[3, 17], &mut staged)
                .unwrap()
        );
        teardown_reader.truncate_cache_payload_for_test();
        let teardown_ready = AtomicU32::new(0);
        let teardown_error = Mutex::new(None);
        let teardown_frame = WorkerFrame {
            data: staged.as_mut_ptr() as usize,
            data_bytes: staged.len(),
            ready: &teardown_ready,
            error: &teardown_error,
        };
        let teardown_stop = AtomicBool::new(true);
        let mut pending_warm = vec![19i64, 23];
        let mut warm_cursor = 0usize;
        commit_gathered_misses(
            &mut teardown_reader,
            &teardown_frame,
            &teardown_stop,
            &mut pending_warm,
            &mut warm_cursor,
        );
        assert!(teardown_error.lock().unwrap().is_none());
        assert_eq!(teardown_stats.resident_rows.load(Ordering::Relaxed), 0);
        teardown_reader.commit_misses();
        assert_eq!(teardown_stats.resident_rows.load(Ordering::Relaxed), 0);
        drop(teardown_reader);

        // Worker panic path (`STAGING_FRAMES = 2`): frame 0 stages misses and signals ready = 1,
        // then panics inside `commit_misses`. The worker must catch the panic, record the error,
        // set `stop = true`, and release pipelined frame 1 (whose device flag is still 0) instead
        // of unwinding and leaving frame 1 hung.
        let worker_stats = Arc::new(Stats::default());
        let mut worker_reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            1 << 20,
            8,
            worker_stats.clone(),
            1,
            false,
        )
        .unwrap();
        worker_reader.truncate_cache_payload_for_test();

        let mut frame0_bytes = vec![0xa5u8; 2 * 90];
        let mut frame1_bytes = vec![0x5au8; 2 * 90];
        let frame0_ptr = frame0_bytes.as_mut_ptr() as usize;
        let frame0_len = frame0_bytes.len();
        let frame1_ptr = frame1_bytes.as_mut_ptr() as usize;
        let frame1_len = frame1_bytes.len();
        let ready = [AtomicU32::new(0), AtomicU32::new(0)];
        let errors: [Mutex<Option<Error>>; STAGING_FRAMES] =
            std::array::from_fn(|_| Mutex::new(None));
        let stop = AtomicBool::new(false);

        let frame0_ids = [3i64, 17];
        let frame0_flag = AtomicU64::new(1);
        let advisory_storage = [19i64, 23, 2, 1];
        let advisory = AdvisoryMailbox {
            address: advisory_storage.as_ptr() as usize,
            count: unsafe { advisory_storage.as_ptr().add(2) } as usize,
            flag: unsafe { advisory_storage.as_ptr().add(3) } as usize,
            max_rows: 2,
        };
        let frame1_ids = [7i64, 11];
        let frame1_flag = AtomicU64::new(0);

        let (sender, receiver) = mpsc::sync_channel::<Job>(STAGING_FRAMES);
        sender
            .send(Job {
                frame: 0,
                generation: 1,
                requests: Requests::Device {
                    address: frame0_ids.as_ptr() as usize,
                    flag: &frame0_flag as *const AtomicU64 as usize,
                    sequence: 1,
                    rows: frame0_ids.len(),
                    advisory: Some(advisory),
                },
            })
            .unwrap();
        sender
            .send(Job {
                frame: 1,
                generation: 2,
                requests: Requests::Device {
                    address: frame1_ids.as_ptr() as usize,
                    flag: &frame1_flag as *const AtomicU64 as usize,
                    sequence: 2,
                    rows: frame1_ids.len(),
                    advisory: None,
                },
            })
            .unwrap();
        drop(sender);

        thread::scope(|scope| {
            let stop_ref = &stop;
            let frames = [
                WorkerFrame {
                    data: frame0_ptr,
                    data_bytes: frame0_len,
                    ready: &ready[0],
                    error: &errors[0],
                },
                WorkerFrame {
                    data: frame1_ptr,
                    data_bytes: frame1_len,
                    ready: &ready[1],
                    error: &errors[1],
                },
            ];
            let handle = scope.spawn(move || {
                run_reader_worker(&mut worker_reader, planes, 2, 2, frames, &receiver, stop_ref);
            });
            handle.join().unwrap();
        });

        assert!(stop.load(Ordering::Acquire));
        assert_eq!(ready[0].load(Ordering::Acquire), 1);
        assert_eq!(ready[1].load(Ordering::Acquire), 2);
        assert_eq!(&frame0_bytes[..80], &bytes[3 * 80..4 * 80]);
        assert_eq!(&frame0_bytes[80..160], &bytes[17 * 80..18 * 80]);
        assert_eq!(frame1_bytes, vec![0u8; 2 * 90]);
        assert!(
            errors[0]
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|e| e.to_string().contains("panicked"))
        );
        assert!(
            errors[1]
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|e| e.to_string().contains("cancelled"))
        );
        assert_eq!(worker_stats.prefetch_rows_loaded.load(Ordering::Relaxed), 0);

        std::fs::remove_file(path).unwrap();
    }

    #[cfg(feature = "server")]
    #[test]
    fn render_all_sums_distinct_stores_and_matches_single_store_render() {
        let mut empty = String::new();
        Stats::render_all(&[], &mut empty);
        assert!(empty.is_empty());

        let stores: Vec<Arc<Stats>> = (1u64..=4)
            .map(|rank| {
                let s = Arc::new(Stats::default());
                s.gathers.store(rank * 10, Ordering::Relaxed);
                s.gather_ns.store(rank * 100, Ordering::Relaxed);
                s.hits.store(rank * 3, Ordering::Relaxed);
                s.misses.store(rank * 5, Ordering::Relaxed);
                s.evictions.store(rank * 7, Ordering::Relaxed);
                s.resident_rows.store(rank * 11, Ordering::Relaxed);
                s.capacity_rows.store(rank * 13, Ordering::Relaxed);
                s.cache_bytes.store(rank * 1024, Ordering::Relaxed);
                s.resident_scale_bytes.store(rank * 256, Ordering::Relaxed);
                s.disk_reads.store(rank * 17, Ordering::Relaxed);
                s.disk_bytes.store(rank * 4096, Ordering::Relaxed);
                s.disk_plan_ns.store(rank * 19, Ordering::Relaxed);
                s.disk_submit_ns.store(rank * 23, Ordering::Relaxed);
                s.disk_wait_ns.store(rank * 29, Ordering::Relaxed);
                s.disk_complete_ns.store(rank * 31, Ordering::Relaxed);
                s.prefetch_rows_loaded.store(rank * 37, Ordering::Relaxed);
                s.prefetch_errors.store(rank * 2, Ordering::Relaxed);
                s.coalesced_wait_timeouts.store(rank * 4, Ordering::Relaxed);
                s
            })
            .collect();

        let mut single = String::new();
        stores[0].render(&mut single);
        let mut single_all = String::new();
        Stats::render_all(&stores[..1], &mut single_all);
        assert_eq!(single_all, single);

        let mut aggregated = String::new();
        Stats::render_all(&stores, &mut aggregated);
        let expected_metrics = [
            ("flare_engram_gathers_total", "counter", 100u64),
            ("flare_engram_gather_nanoseconds_total", "counter", 1000),
            ("flare_engram_row_cache_hits_total", "counter", 30),
            ("flare_engram_row_cache_misses_total", "counter", 50),
            ("flare_engram_row_cache_evictions_total", "counter", 70),
            ("flare_engram_row_cache_resident_rows", "gauge", 110),
            ("flare_engram_row_cache_capacity_rows", "gauge", 130),
            ("flare_engram_row_cache_bytes", "gauge", 10240),
            ("flare_engram_resident_scale_bytes", "gauge", 2560),
            ("flare_engram_disk_reads_total", "counter", 170),
            ("flare_engram_disk_bytes_total", "counter", 40960),
            ("flare_engram_disk_plan_nanoseconds_total", "counter", 190),
            ("flare_engram_disk_submit_nanoseconds_total", "counter", 230),
            ("flare_engram_disk_wait_nanoseconds_total", "counter", 290),
            (
                "flare_engram_disk_complete_nanoseconds_total",
                "counter",
                310,
            ),
            ("flare_engram_prefetch_rows_loaded_total", "counter", 370),
            ("flare_engram_prefetch_errors_total", "counter", 20),
            ("flare_engram_coalesced_wait_timeouts_total", "counter", 40),
        ];
        assert_eq!(aggregated.lines().count(), expected_metrics.len() * 3);
        let mut prev_pos = 0usize;
        for (metric, kind, expected) in expected_metrics {
            let type_line = format!("# TYPE {metric} {kind}\n");
            let val_line = format!("{metric} {expected}\n");
            let pos = aggregated[prev_pos..]
                .find(&type_line)
                .unwrap_or_else(|| panic!("missing `{type_line}` in order:\n{aggregated}"));
            prev_pos += pos + type_line.len();
            assert!(
                aggregated[prev_pos..].starts_with(&val_line),
                "expected `{val_line}` after `{type_line}` in:\n{aggregated}"
            );
            prev_pos += val_line.len();
        }

        // Saturating addition avoids wrapping on extreme counter values.
        let a = Arc::new(Stats::default());
        let b = Arc::new(Stats::default());
        a.disk_bytes.store(u64::MAX - 5, Ordering::Relaxed);
        b.disk_bytes.store(100, Ordering::Relaxed);
        let mut sat = String::new();
        Stats::render_all(&[a, b], &mut sat);
        assert!(sat.contains(&format!("flare_engram_disk_bytes_total {}\n", u64::MAX)));
    }

    #[test]
    fn four_rank_partitioned_workers_warm_advisory_mailboxes_and_aggregate_metrics() {
        use std::io::Write as _;

        struct TempFile(std::path::PathBuf);
        impl Drop for TempFile {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }

        // Ensures worker threads wake and exit cleanly even if an assertion panics inside
        // `thread::scope` before the normal shutdown point.
        struct SenderGuard<'a> {
            senders: Vec<mpsc::SyncSender<Job>>,
            stops: &'a [AtomicBool],
        }
        impl Drop for SenderGuard<'_> {
            fn drop(&mut self) {
                for stop in self.stops {
                    stop.store(true, Ordering::Release);
                }
                self.senders.clear();
            }
        }

        const RANKS: usize = 4;
        const ROWS: usize = 64;
        const W_BYTES: usize = 80;
        const S_BYTES: usize = 10;
        const ROW_BYTES: usize = W_BYTES + S_BYTES;

        static UNIQUE_ID: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let run_id = UNIQUE_ID.fetch_add(1, Ordering::Relaxed);
        // Declared before `rank_readers` so readers close handles before temp files unlink.
        let mut files_guard = Vec::with_capacity(RANKS);
        let mut rank_bytes = Vec::with_capacity(RANKS);
        let mut rank_readers = Vec::with_capacity(RANKS);
        let mut rank_stats = Vec::with_capacity(RANKS);
        let planes = Planes::two(
            Plane::single(0, 0, ROWS * W_BYTES, W_BYTES),
            Plane::single(0, (ROWS * W_BYTES) as u64, ROWS * S_BYTES, S_BYTES),
        );

        for rank in 0..RANKS {
            let mut attempt = 0u64;
            let (path, mut created) = loop {
                let candidate = std::env::temp_dir().join(format!(
                    "helios-engram-4rank-warm-{pid}-{run_id}-{attempt}-r{rank}.bin"
                ));
                match std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&candidate)
                {
                    Ok(file) => break (candidate, file),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => attempt += 1,
                    Err(e) => panic!("create temp file {}: {e}", candidate.display()),
                }
            };
            // Register cleanup guard immediately after exclusive creation, before writing or
            // opening the direct reader, so any later failure still unlinks the file.
            files_guard.push(TempFile(path.clone()));
            let bytes: Vec<u8> = (0..ROWS * ROW_BYTES)
                .map(|i| ((i * 31 + rank * 17 + 5) & 0xff) as u8)
                .collect();
            created.write_all(&bytes).unwrap();
            drop(created);
            let file = Arc::new(crate::os::direct_file(&path, false).unwrap());
            let stats = Arc::new(Stats::default());
            let reader = reader::Reader::from_files_with_depth(
                std::slice::from_ref(&file),
                &planes,
                false,
                1 << 20,
                16,
                stats.clone(),
                1,
                false,
                4,
            )
            .unwrap();
            rank_bytes.push(bytes);
            rank_readers.push(reader);
            rank_stats.push(stats);
        }

        // Run four independent rank worker threads: step 1 gathers rank-local demand rows and
        // publishes rank-local advisory lookahead IDs for step 2; step 2 gathers those warmed
        // rows with zero additional misses across all four ranks; step 3 triggers an advisory
        // disk read failure on rank 2 only and verifies fault isolation.
        let mut rank_frame0 = vec![vec![0xa5u8; 2 * ROW_BYTES]; RANKS];
        let mut rank_frame1 = vec![vec![0x5au8; 2 * ROW_BYTES]; RANKS];
        let ready: [[AtomicU32; STAGING_FRAMES]; RANKS] =
            std::array::from_fn(|_| [AtomicU32::new(0), AtomicU32::new(0)]);
        let errors: [[Mutex<Option<Error>>; STAGING_FRAMES]; RANKS] =
            std::array::from_fn(|_| std::array::from_fn(|_| Mutex::new(None)));
        let stops: [AtomicBool; RANKS] = std::array::from_fn(|_| AtomicBool::new(false));

        let step1_ids: [[i64; 2]; RANKS] = [[1, 2], [5, 6], [9, 10], [13, 14]];
        let step2_ids: [[i64; 2]; RANKS] = [[21, 22], [25, 26], [29, 30], [33, 34]];
        let step3_fault_advisory: [i64; 4] = [49, 50, 2, 3];
        let step1_flags: [AtomicU64; RANKS] = std::array::from_fn(|_| AtomicU64::new(1));
        let step2_flags: [AtomicU64; RANKS] = std::array::from_fn(|_| AtomicU64::new(2));
        let step3_flag_r2 = AtomicU64::new(3);
        let step1_advisory: [[i64; 4]; RANKS] =
            std::array::from_fn(|r| [step2_ids[r][0], step2_ids[r][1], 2, 1]);

        let frame_ptrs: [(usize, usize, usize, usize); RANKS] = std::array::from_fn(|r| {
            (
                rank_frame0[r].as_mut_ptr() as usize,
                rank_frame0[r].len(),
                rank_frame1[r].as_mut_ptr() as usize,
                rank_frame1[r].len(),
            )
        });

        let wait_until = |cond: &dyn Fn() -> bool, label: &str| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !cond() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "timed out waiting for {label}"
                );
                thread::sleep(std::time::Duration::from_millis(1));
            }
        };

        thread::scope(|scope| {
            let mut senders = Vec::with_capacity(RANKS);
            let mut receivers = Vec::with_capacity(RANKS);
            for _ in 0..RANKS {
                let (tx, rx) = mpsc::sync_channel::<Job>(STAGING_FRAMES);
                senders.push(tx);
                receivers.push(rx);
            }
            let mut handles = Vec::with_capacity(RANKS);
            for (rank, (mut reader, rx)) in rank_readers
                .into_iter()
                .zip(receivers.into_iter())
                .enumerate()
            {
                let stop_ref = &stops[rank];
                let ready_ref = &ready[rank];
                let err_ref = &errors[rank];
                let (p0, l0, p1, l1) = frame_ptrs[rank];
                let rank_planes = planes.clone();
                handles.push(scope.spawn(move || {
                    let frames = [
                        WorkerFrame {
                            data: p0,
                            data_bytes: l0,
                            ready: &ready_ref[0],
                            error: &err_ref[0],
                        },
                        WorkerFrame {
                            data: p1,
                            data_bytes: l1,
                            ready: &ready_ref[1],
                            error: &err_ref[1],
                        },
                    ];
                    run_reader_worker(&mut reader, rank_planes, 4, 2, frames, &rx, stop_ref);
                }));
            }
            let sender_guard = SenderGuard {
                senders,
                stops: &stops,
            };

            for (rank, sender) in sender_guard.senders.iter().enumerate() {
                let adv = AdvisoryMailbox {
                    address: step1_advisory[rank].as_ptr() as usize,
                    count: unsafe { step1_advisory[rank].as_ptr().add(2) } as usize,
                    flag: unsafe { step1_advisory[rank].as_ptr().add(3) } as usize,
                    max_rows: 2,
                };
                sender
                    .send(Job {
                        frame: 0,
                        generation: 1,
                        requests: Requests::Device {
                            address: step1_ids[rank].as_ptr() as usize,
                            flag: &step1_flags[rank] as *const AtomicU64 as usize,
                            sequence: 1,
                            rows: 2,
                            advisory: Some(adv),
                        },
                    })
                    .unwrap();
            }

            for (rank, (rank_ready, stats)) in ready.iter().zip(&rank_stats).enumerate() {
                wait_until(
                    &|| {
                        rank_ready[0].load(Ordering::Acquire) == 1
                            && stats.prefetch_rows_loaded.load(Ordering::Relaxed) == 2
                    },
                    &format!("rank {rank} step 1 advisory warm"),
                );
                assert_eq!(stats.misses.load(Ordering::Relaxed), 2);
                assert_eq!(stats.hits.load(Ordering::Relaxed), 0);
            }

            for (rank, sender) in sender_guard.senders.iter().enumerate() {
                sender
                    .send(Job {
                        frame: 1,
                        generation: 2,
                        requests: Requests::Device {
                            address: step2_ids[rank].as_ptr() as usize,
                            flag: &step2_flags[rank] as *const AtomicU64 as usize,
                            sequence: 2,
                            rows: 2,
                            advisory: None,
                        },
                    })
                    .unwrap();
            }
            for (rank, ((rank_ready, stats), rank_err)) in
                ready.iter().zip(&rank_stats).zip(&errors).enumerate()
            {
                wait_until(
                    &|| rank_ready[1].load(Ordering::Acquire) == 2,
                    &format!("rank {rank} step 2 cached gather"),
                );
                assert_eq!(stats.gathers.load(Ordering::Relaxed), 2);
                assert_eq!(stats.misses.load(Ordering::Relaxed), 2);
                assert_eq!(stats.hits.load(Ordering::Relaxed), 2);
                assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 4);
                assert!(rank_err[0].lock().unwrap().is_none());
                assert!(rank_err[1].lock().unwrap().is_none());
            }

            // Fault isolation: truncate rank 2's file after its cached rows are warm, then run
            // a cached gather on rank 2 with uncached advisory rows [49, 50]. Advisory warming
            // must record prefetch_errors == 1 without stopping or poisoning frame 0, while
            // ranks 0, 1, and 3 remain unaffected.
            std::fs::OpenOptions::new()
                .write(true)
                .open(&files_guard[2].0)
                .unwrap()
                .set_len(0)
                .unwrap();
            let fault_adv = AdvisoryMailbox {
                address: step3_fault_advisory.as_ptr() as usize,
                count: unsafe { step3_fault_advisory.as_ptr().add(2) } as usize,
                flag: unsafe { step3_fault_advisory.as_ptr().add(3) } as usize,
                max_rows: 2,
            };
            sender_guard.senders[2]
                .send(Job {
                    frame: 0,
                    generation: 3,
                    requests: Requests::Device {
                        address: step1_ids[2].as_ptr() as usize,
                        flag: &step3_flag_r2 as *const AtomicU64 as usize,
                        sequence: 3,
                        rows: 2,
                        advisory: Some(fault_adv),
                    },
                })
                .unwrap();
            wait_until(
                &|| {
                    ready[2][0].load(Ordering::Acquire) == 3
                        && rank_stats[2].prefetch_errors.load(Ordering::Relaxed) == 1
                },
                "rank 2 advisory error recording",
            );
            assert!(!stops[2].load(Ordering::Acquire));
            assert!(errors[2][0].lock().unwrap().is_none());

            drop(sender_guard);
            for handle in handles {
                handle.join().unwrap();
            }
        });

        for ((bytes, frame1), ids) in rank_bytes.iter().zip(&rank_frame1).zip(&step2_ids) {
            let [r0, r1] = [ids[0] as usize, ids[1] as usize];
            assert_eq!(&frame1[..W_BYTES], &bytes[r0 * W_BYTES..(r0 + 1) * W_BYTES]);
            assert_eq!(
                &frame1[W_BYTES..2 * W_BYTES],
                &bytes[r1 * W_BYTES..(r1 + 1) * W_BYTES]
            );
            assert_eq!(
                &frame1[2 * W_BYTES..2 * W_BYTES + S_BYTES],
                &bytes[ROWS * W_BYTES + r0 * S_BYTES..ROWS * W_BYTES + (r0 + 1) * S_BYTES]
            );
            assert_eq!(
                &frame1[2 * W_BYTES + S_BYTES..2 * ROW_BYTES],
                &bytes[ROWS * W_BYTES + r1 * S_BYTES..ROWS * W_BYTES + (r1 + 1) * S_BYTES]
            );
        }

        #[cfg(feature = "server")]
        {
            assert_eq!(rank_stats[0].prefetch_errors.load(Ordering::Relaxed), 0);
            let mut text = String::new();
            Stats::render_all(&rank_stats, &mut text);
            let expected_cache_bytes: u64 = rank_stats
                .iter()
                .map(|s| s.cache_bytes.load(Ordering::Relaxed))
                .sum();
            let expected_capacity: u64 = rank_stats
                .iter()
                .map(|s| s.capacity_rows.load(Ordering::Relaxed))
                .sum();
            assert!(expected_cache_bytes > 0 && expected_capacity > 0);
            assert!(text.contains("flare_engram_gathers_total 9\n"), "{text}");
            assert!(
                text.contains("flare_engram_row_cache_hits_total 10\n"),
                "{text}"
            );
            assert!(
                text.contains("flare_engram_row_cache_misses_total 8\n"),
                "{text}"
            );
            assert!(
                text.contains("flare_engram_row_cache_resident_rows 16\n"),
                "{text}"
            );
            assert!(
                text.contains(&format!(
                    "flare_engram_row_cache_capacity_rows {expected_capacity}\n"
                )),
                "{text}"
            );
            assert!(
                text.contains(&format!(
                    "flare_engram_row_cache_bytes {expected_cache_bytes}\n"
                )),
                "{text}"
            );
            assert!(
                text.contains("flare_engram_prefetch_rows_loaded_total 8\n"),
                "{text}"
            );
            assert!(
                text.contains("flare_engram_prefetch_errors_total 1\n"),
                "{text}"
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pending_mapped_weight_bytes_deduplicates_shared_planes_across_dp_ep_ranks_and_tracks_mlock() {
        let gib = 1u64 << 30;
        let table0 = Arc::new(MappedPlane::for_accounting_test(91 * gib, 0));
        let table1 = Arc::new(MappedPlane::for_accounting_test(92 * gib, 0));
        let index = Index { tables: Vec::new() };

        // Four DP4-EP4 delivery groups sharing the same two mapped weight planes must count
        // each unique plane once (`183 GiB`), never 4x (`732 GiB`).
        let bindings: Vec<Binding> = (0..4)
            .map(|rank| {
                let shared = Shared::layout_fixture_with_mapped_planes(
                    index.clone(),
                    1,
                    vec![Arc::clone(&table0), Arc::clone(&table1)],
                );
                Binding {
                    shared,
                    rank,
                    events: Vec::new(),
                }
            })
            .collect();
        assert_eq!(pending_mapped_weight_bytes(&bindings), 183 * gib);

        // Partial Phase-2 mlock progress reduces unaccounted bytes monotonically.
        table0.set_mlocked_bytes_for_test(45 * gib);
        table1.set_mlocked_bytes_for_test(45 * gib);
        assert_eq!(pending_mapped_weight_bytes(&bindings), 93 * gib);

        // Once all mapped pages are mlocked, Linux `MemAvailable` already reflects them,
        // so pending unaccounted bytes reaches 0 (no double-subtraction).
        table0.set_mlocked_bytes_for_test(91 * gib);
        table1.set_mlocked_bytes_for_test(92 * gib + 4096);
        assert_eq!(pending_mapped_weight_bytes(&bindings), 0);

        // Distinct unshared planes still sum accurately; non-mapped fixtures contribute 0.
        let distinct = Arc::new(MappedPlane::for_accounting_test(12 * gib, 2 * gib));
        let s_distinct =
            Shared::layout_fixture_with_mapped_planes(index.clone(), 1, vec![distinct]);
        let s_plain = Shared::layout_fixture(index.clone(), 1);
        assert_eq!(
            pending_mapped_weight_bytes_from_shared([s_distinct.as_ref(), s_plain.as_ref()]),
            10 * gib
        );

        // When `mlock` admission was denied (`mlock_reserved == 0`), the mapping remains
        // reclaimable file-backed page cache already reflected in Linux `MemAvailable` and
        // must report 0 pending unaccounted bytes instead of permanently over-subtracting.
        let unadmitted = Arc::new(MappedPlane::for_unadmitted_accounting_test(91 * gib));
        assert_eq!(unadmitted.pending_unaccounted_bytes(), 0);
        let s_unadmitted =
            Shared::layout_fixture_with_mapped_planes(index, 1, vec![unadmitted]);
        assert_eq!(
            pending_mapped_weight_bytes_from_shared([s_unadmitted.as_ref()]),
            0
        );
    }

    #[test]
    fn plan_group_row_cache_budgets_disables_zero_share_table() {
        let make_table = |nbytes: usize, row_bytes: usize, file: usize, offset: u64| Table {
            planes: Planes {
                weights: Plane {
                    nbytes,
                    row_bytes,
                    segments: vec![PlaneSegment {
                        file,
                        offset,
                        nbytes,
                    }],
                },
                scales: None,
            },
            partition: None,
            heads: 1,
            weights: "w".into(),
            scales: None,
            hashes: "h".into(),
            event: "e".into(),
            request: None,
            prefetch: None,
        };
        // Table 0 is 64 B next to a 1 GiB table 1 with a 1 MiB total cache budget:
        // proportional share = 1 MiB * 64 / (1 GiB + 64) = 0 -> Disabled, not Private(0).
        let index = Index {
            tables: vec![
                make_table(64, 64, 0, 0),
                make_table(1 << 30, 256, 0, 4096),
            ],
        };
        let plans = plan_group_row_cache_budgets(&[(&index, 16)], 1 << 20).unwrap();
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0][0], TableCachePlan::Disabled);
        assert_eq!(
            plans[0][1],
            TableCachePlan::Private {
                total_budget: ((1u128 << 20) * (1u128 << 30) / ((1u128 << 30) + 64)) as usize
            }
        );
    }

    #[cfg(unix)]
    #[test]
    fn dp_ep_remapped_group_indexes_wire_through_shared_plan_to_one_shared_row_cache() {
        let weights_row = 256usize;
        let scales_row = 32usize;
        let num_rows = 4096usize;
        let make_index = |orig_file: usize| Index {
            tables: vec![Table {
                planes: Planes {
                    weights: Plane {
                        nbytes: num_rows * weights_row,
                        row_bytes: weights_row,
                        segments: vec![PlaneSegment {
                            file: orig_file,
                            offset: 4096,
                            nbytes: num_rows * weights_row,
                        }],
                    },
                    scales: Some(Plane {
                        nbytes: num_rows * scales_row,
                        row_bytes: scales_row,
                        segments: vec![PlaneSegment {
                            file: orig_file,
                            offset: (4096 + num_rows * weights_row) as u64,
                            nbytes: num_rows * scales_row,
                        }],
                    }),
                },
                partition: None,
                heads: 1,
                weights: "w".into(),
                scales: Some("s".into()),
                hashes: "h".into(),
                event: "e".into(),
                request: None,
                prefetch: None,
            }],
        };

        // Four DP4-EP4 delivery groups referencing the same shared Engram container file #7
        // remap through the production `compact_file_indices` helper called by `model.rs`.
        let mut groups: Vec<(Index, usize)> = (0..4).map(|_| (make_index(7), 128)).collect();
        let opened = compact_file_indices(
            groups.iter_mut().map(|(index, _)| index),
            |orig_file| Ok::<usize, std::convert::Infallible>(orig_file),
        )
        .unwrap();
        // All four ranks' remapped `Planes` must be byte-identical so deduplication engages,
        // and container #7 must be opened exactly once.
        assert_eq!(opened, vec![7]);
        for rank in 1..4 {
            assert_eq!(groups[rank].0.tables[0].planes, groups[0].0.tables[0].planes);
        }

        let total_budget = 4u64 << 20;
        let refs: Vec<(&Index, usize)> = groups.iter().map(|(idx, mr)| (idx, *mr)).collect();
        let plans = plan_group_row_cache_budgets(&refs, total_budget).unwrap();
        assert_eq!(plans.len(), 4);
        for rank in 0..4 {
            assert!(
                matches!(plans[rank][0], TableCachePlan::Shared { .. }),
                "rank {rank} must select Shared plan, got {:?}",
                plans[rank][0]
            );
        }

        // Wire all four groups through `reader::Reader::from_test_disk_with_plan` sharing one
        // `ResidentPlanes` registry (production `CachedReader::new_shared` path).
        let shared_planes = ResidentPlanes::new();
        let stats = Arc::new(Stats::default());
        let readers: Vec<reader::Reader> = (0..4)
            .map(|rank| {
                reader::Reader::from_test_disk_with_plan(
                    &groups[rank].0.tables[0].planes,
                    plans[rank][0],
                    128,
                    Arc::clone(&stats),
                    &shared_planes,
                )
                .unwrap()
            })
            .collect();

        // All four readers must share the exact same `SharedRowCache` instance (`Arc::ptr_eq`).
        let first_cache = readers[0]
            .shared_row_cache_arc()
            .expect("rank 0 must hold SharedRowCache");
        for (rank, reader) in readers.iter().enumerate().skip(1) {
            let other = reader
                .shared_row_cache_arc()
                .expect("shared rank must hold SharedRowCache");
            assert!(
                Arc::ptr_eq(&first_cache, &other),
                "rank {rank} did not deduplicate onto rank 0's SharedRowCache"
            );
        }
        // Capacity is counted once and total committed cache + 4x workspaces stays <= budget.
        assert_eq!(
            stats.capacity_rows.load(Ordering::Relaxed) as usize,
            first_cache.capacity()
        );
        let total_committed = stats.cache_bytes.load(Ordering::Relaxed);
        assert!(
            total_committed > 0 && total_committed <= total_budget,
            "committed {total_committed} exceeds budget {total_budget}"
        );
    }

    #[cfg(all(test, unix))]
    pub(crate) fn verify_plan_budget_wiring(
        num_rows: usize,
        weights_row: usize,
        scales_row: usize,
        max_rows: usize,
        groups: usize,
        total_cache_bytes: u64,
    ) -> Result<u64> {
        let table = Table {
            planes: Planes {
                weights: Plane {
                    nbytes: num_rows * weights_row,
                    row_bytes: weights_row,
                    segments: vec![PlaneSegment {
                        file: 0,
                        offset: 0,
                        nbytes: num_rows * weights_row,
                    }],
                },
                scales: Some(Plane {
                    nbytes: num_rows * scales_row,
                    row_bytes: scales_row,
                    segments: vec![PlaneSegment {
                        file: 0,
                        offset: (num_rows * weights_row) as u64,
                        nbytes: num_rows * scales_row,
                    }],
                }),
            },
            partition: None,
            heads: 1,
            weights: "w".into(),
            scales: Some("s".into()),
            hashes: "h".into(),
            event: "e".into(),
            request: None,
            prefetch: None,
        };
        let index = Index { tables: vec![table] };
        let refs: Vec<(&Index, usize)> = (0..groups).map(|_| (&index, max_rows)).collect();
        let plans = plan_group_row_cache_budgets(&refs, total_cache_bytes)?;
        let stats = Arc::new(Stats::default());
        let shared_planes = ResidentPlanes::new();
        let mut readers = Vec::with_capacity(groups);
        for plan in plans.iter().take(groups) {
            readers.push(reader::Reader::from_test_disk_with_plan(
                &index.tables[0].planes,
                plan[0],
                max_rows,
                Arc::clone(&stats),
                &shared_planes,
            )?);
        }
        if groups > 1 && total_cache_bytes > 0 {
            let first = readers[0]
                .shared_row_cache_arc()
                .ok_or("expected SharedRowCache for multi-group wiring")?;
            for reader in &readers[1..] {
                let other = reader
                    .shared_row_cache_arc()
                    .ok_or("expected SharedRowCache for sibling group")?;
                if !Arc::ptr_eq(&first, &other) {
                    return Err("sibling groups did not share one SharedRowCache".into());
                }
            }
        }
        Ok(stats.cache_bytes.load(Ordering::Relaxed))
    }
}

#[cfg(all(test, unix))]
pub(crate) fn verify_plan_budget_wiring(
    num_rows: usize,
    weights_row: usize,
    scales_row: usize,
    max_rows: usize,
    groups: usize,
    total_cache_bytes: u64,
) -> Result<u64> {
    tests::verify_plan_budget_wiring(
        num_rows,
        weights_row,
        scales_row,
        max_rows,
        groups,
        total_cache_bytes,
    )
}
