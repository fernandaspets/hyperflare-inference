/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Bounded, direct-I/O row gathering into the same buffers used by resident tables.

use super::{
    Stats,
    cache::{INFLIGHT_WAIT_TIMEOUT, InflightRow, RowCache, SharedRowCache, WaitCopyOutcome},
};
use crate::{Result, os::ThpAdvice, startup::Phase};
#[cfg(unix)]
use io_uring::{EnterFlags, IoUring, opcode, types};
use std::{
    fs::File,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

#[cfg(unix)]
use std::os::fd::{AsRawFd, FromRawFd};

#[cfg(test)]
use std::path::Path;

#[cfg(windows)]
mod windows;

const BLOCK: usize = 4096;
const CHUNK: usize = 64 << 10;
const DEPTH: usize = 128;
const LOAD_CHUNK: usize = 4 << 20;
const LOAD_READERS: usize = 4;
const PARALLEL_GATHER_MIN_ROWS: usize = 2048;
/// Minimum total byte volume before offloading resident scale gathers to `GatherPool`.
/// 8-byte scale rows take ~0.7 ns/row single-threaded, so waves under 64 KiB (8,192 rows)
/// finish faster inline than a pool wakeup barrier.
const PARALLEL_RESIDENT_SCALE_MIN_BYTES: usize = 64 << 10;
const GATHER_POOL_SLOTS: usize = 16;
const GATHER_POOL_MIN_PARALLEL_ROWS: usize = 512;
const GATHER_POOL_MIN_CHUNK_ROWS: usize = 256;
const GATHER_POOL_MAX_WORKERS: usize = 12;
const GATHER_POOL_SPIN_MICROS: u64 = 100;
const PREFETCH_DISTANCE: usize = 16;
#[cfg(target_os = "linux")]
const MAPPED_WARM_CHUNK_BYTES: usize = 4 << 20;
#[cfg(target_os = "linux")]
const MAPPED_WARM_STRIPE_BYTES: usize = 64 << 20;
#[cfg(target_os = "linux")]
const MAPPED_WARM_MAX_WORKERS: usize = 8;

/// Returns `(active_lanes, reads_per_lane)` when a read batch exceeds one lane's queue depth.
/// Each worker owns `DEPTH / lanes` slots, so fanning out once `reads > lane_depth` preserves
/// full multi-worker queue depth for batches up to `DEPTH` reads.
fn lane_fanout(reads: usize, lanes: usize) -> Option<(usize, usize)> {
    if lanes <= 1 {
        return None;
    }
    let lane_depth = DEPTH / lanes;
    if reads <= lane_depth {
        return None;
    }
    let active_lanes = reads.div_ceil(lane_depth).min(lanes);
    Some((active_lanes, reads.div_ceil(active_lanes)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PlaneSegment {
    pub file: usize,
    pub offset: u64,
    pub nbytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Plane {
    pub segments: Vec<PlaneSegment>,
    pub nbytes: usize,
    pub row_bytes: usize,
}

enum PlaneEntry {
    Loading,
    Loaded(Arc<Resident>),
    Failed(String),
}

enum SharedCacheEntry {
    Creating,
    Ready(Arc<SharedRowCache>),
    Failed(String),
}

#[cfg(target_os = "linux")]
enum MappedPlaneEntry {
    Loading,
    Loaded(Arc<MappedPlane>),
    Failed(String),
}

/// Read-only `MAP_PRIVATE` file-backed embedding weight plane with asynchronous
/// background page-table population (`MADV_POPULATE_READ`) and best-effort `mlock`.
///
/// Shared once across all DP-EP ranks through [`ResidentPlanes`] so multi-rank
/// deployments hold a single physical copy in host RAM without blocking startup.
#[cfg(target_os = "linux")]
const MLOCK_MIN_HEADROOM_RESERVE_BYTES: u64 = 16 << 30;
#[cfg(target_os = "linux")]
static MLOCK_RESERVED_BYTES: AtomicU64 = AtomicU64::new(0);
#[cfg(target_os = "linux")]
static MLOCK_ADMISSION: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(target_os = "linux")]
fn parse_proc_status_vm_lck_and_cap_ipc_lock(status: &str) -> (u64, bool) {
    let mut vm_lck_bytes = 0u64;
    let mut has_cap_ipc_lock = false;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmLck:") {
            if let Some(kb) = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
            {
                vm_lck_bytes = kb.saturating_mul(1024);
            }
        } else if let Some(rest) = line.strip_prefix("CapEff:") {
            if let Ok(mask) = u64::from_str_radix(rest.trim(), 16) {
                // CAP_IPC_LOCK is capability bit 14 on Linux.
                has_cap_ipc_lock = (mask & (1u64 << 14)) != 0;
            }
        }
    }
    (vm_lck_bytes, has_cap_ipc_lock)
}

#[cfg(target_os = "linux")]
fn mlock_admission_allowed(
    bytes: u64,
    rlim_cur: u64,
    rlim_unlimited: bool,
    vm_lck_bytes: u64,
    reserved_bytes: u64,
    has_cap_ipc_lock: bool,
    live_available_bytes: Option<u64>,
) -> bool {
    if bytes == 0 {
        return false;
    }
    if !has_cap_ipc_lock && !rlim_unlimited {
        let already_locked = vm_lck_bytes.max(reserved_bytes);
        if already_locked.checked_add(bytes).is_none_or(|total| total > rlim_cur) {
            return false;
        }
    }
    let Some(available) = live_available_bytes else {
        return false;
    };
    let reserve = (available / 8).max(MLOCK_MIN_HEADROOM_RESERVE_BYTES);
    // Account for in-flight reservations that may not have faulted into VmLck yet.
    let inflight = reserved_bytes.saturating_sub(vm_lck_bytes);
    bytes
        .checked_add(inflight)
        .and_then(|total| total.checked_add(reserve))
        .is_some_and(|needed| available >= needed)
}

#[cfg(target_os = "linux")]
struct MappedSegment {
    address: usize,
    map_len: usize,
    skip: usize,
    nbytes: usize,
    start_row: usize,
    rows: usize,
}

#[cfg(target_os = "linux")]
impl Drop for MappedSegment {
    fn drop(&mut self) {
        if self.map_len > 0 {
            // SAFETY: Every `MappedSegment` exclusively owns `[address, address + map_len)`.
            unsafe { libc::munmap(self.address as *mut libc::c_void, self.map_len) };
        }
    }
}

#[cfg(target_os = "linux")]
pub(crate) struct MappedPlane {
    segments: Vec<MappedSegment>,
    row_bytes: usize,
    total_rows: usize,
    total_nbytes: u64,
    mlock_reserved: u64,
    mlocked_bytes: Arc<AtomicU64>,
    warm_stop: Arc<AtomicBool>,
    warm_threads: std::sync::Mutex<Vec<std::thread::JoinHandle<()>>>,
}

#[cfg(target_os = "linux")]
unsafe impl Send for MappedPlane {}
#[cfg(target_os = "linux")]
unsafe impl Sync for MappedPlane {}

#[cfg(target_os = "linux")]
impl MappedPlane {
    fn map_plane(
        files: &[Arc<File>],
        plane: &Plane,
        numa: Option<&super::numa::NumaTarget>,
        warm_cpus: Option<&[usize]>,
    ) -> Result<Self> {
        if plane.row_bytes == 0 || !plane.nbytes.is_multiple_of(plane.row_bytes) {
            return Err("invalid mapped embedding plane geometry".into());
        }
        let page = crate::os::page_size().max(BLOCK);
        let mut segments: Vec<MappedSegment> = Vec::with_capacity(plane.segments.len());
        let mut rehome_files: Vec<Arc<File>> = Vec::new();
        let mut file_map: Vec<(usize, usize)> = Vec::new();
        let mut rehome_extents: Vec<(usize, u64, u64)> = Vec::with_capacity(plane.segments.len());
        let mut start_row = 0usize;
        let mut total_nbytes = 0usize;
        let mut total_map_bytes = 0usize;
        for seg in &plane.segments {
            if seg.nbytes == 0 || !seg.nbytes.is_multiple_of(plane.row_bytes) {
                return Err("mapped embedding segment size is not aligned to row width".into());
            }
            let file = files
                .get(seg.file)
                .ok_or("embedding plane references an unknown file")?;
            let file_len = file
                .metadata()
                .map_err(|e| format!("stat embedding plane file: {e}"))?
                .len();
            let seg_end = seg
                .offset
                .checked_add(seg.nbytes as u64)
                .ok_or("mapped embedding segment offset overflow")?;
            if seg_end > file_len {
                return Err(format!(
                    "mapped embedding segment ({seg_end} B) exceeds backing file size ({file_len} B)"
                )
                .into());
            }
            let skip = (seg.offset % page as u64) as usize;
            let aligned_offset = seg.offset - skip as u64;
            let raw_len = skip
                .checked_add(seg.nbytes)
                .ok_or("mapped embedding segment exceeds host range")?;
            let map_len = raw_len
                .checked_add(page - 1)
                .map(|n| (n / page) * page)
                .filter(|&n| n > 0)
                .ok_or("mapped embedding segment alignment overflow")?;
            let off = libc::off_t::try_from(aligned_offset)
                .map_err(|_| "mapped embedding offset exceeds off_t")?;
            // SAFETY: Mapping read-only private view of an immutable weight segment.
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    map_len,
                    libc::PROT_READ,
                    libc::MAP_PRIVATE,
                    file.as_raw_fd(),
                    off,
                )
            };
            if ptr == libc::MAP_FAILED {
                let err = std::io::Error::last_os_error();
                return Err(format!("mmap resident embedding plane: {err}").into());
            }
            let address = ptr as usize;
            let local_file_idx = match file_map.iter().find(|&&(orig, _)| orig == seg.file) {
                Some(&(_, mapped_idx)) => mapped_idx,
                None => {
                    let mapped_idx = rehome_files.len();
                    rehome_files.push(Arc::clone(file));
                    file_map.push((seg.file, mapped_idx));
                    mapped_idx
                }
            };
            rehome_extents.push((local_file_idx, aligned_offset, map_len as u64));
            let rows = seg.nbytes / plane.row_bytes;
            segments.push(MappedSegment {
                address,
                map_len,
                skip,
                nbytes: seg.nbytes,
                start_row,
                rows,
            });
            start_row = start_row.saturating_add(rows);
            total_nbytes = total_nbytes
                .checked_add(seg.nbytes)
                .ok_or("mapped embedding plane size overflow")?;
            total_map_bytes = total_map_bytes.saturating_add(map_len);
        }
        if total_nbytes != plane.nbytes {
            return Err("mapped embedding segment lengths do not match plane size".into());
        }
        let mlock_reserved = Self::try_reserve_mlock_bytes(total_map_bytes as u64);
        let mlocked_bytes = Arc::new(AtomicU64::new(0));
        let warm_stop = Arc::new(AtomicBool::new(false));
        let warm_threads = Self::spawn_background_warm(
            &segments,
            total_map_bytes,
            mlock_reserved > 0,
            &mlocked_bytes,
            &warm_stop,
            rehome_files,
            rehome_extents,
            numa.cloned(),
            warm_cpus.map(|cpus| cpus.to_vec()),
        );
        Ok(Self {
            segments,
            row_bytes: plane.row_bytes,
            total_rows: start_row,
            total_nbytes: total_nbytes as u64,
            mlock_reserved,
            mlocked_bytes,
            warm_stop,
            warm_threads: std::sync::Mutex::new(warm_threads),
        })
    }

    /// Bytes of this mapped weight plane that are admitted for background `mlock` warming but
    /// not yet reflected as locked/unevictable in Linux `MemAvailable`. When `mlock` admission
    /// was denied (`mlock_reserved == 0`), the mapping remains reclaimable file-backed page cache
    /// already accounted for by `MemAvailable`, so it reports `0`.
    #[cfg_attr(not(any(feature = "server", feature = "runtime-core", test)), allow(dead_code))]
    pub(super) fn pending_unaccounted_bytes(&self) -> u64 {
        if self.mlock_reserved == 0 {
            return 0;
        }
        self.total_nbytes
            .saturating_sub(self.mlocked_bytes.load(Ordering::Acquire))
    }

    #[cfg(test)]
    pub(crate) fn for_accounting_test(total_nbytes: u64, mlocked_bytes: u64) -> Self {
        Self {
            segments: Vec::new(),
            row_bytes: 0,
            total_rows: 0,
            total_nbytes,
            mlock_reserved: total_nbytes,
            mlocked_bytes: Arc::new(AtomicU64::new(mlocked_bytes)),
            warm_stop: Arc::new(AtomicBool::new(true)),
            warm_threads: std::sync::Mutex::new(Vec::new()),
        }
    }

    #[cfg(test)]
    pub(crate) fn for_unadmitted_accounting_test(total_nbytes: u64) -> Self {
        Self {
            segments: Vec::new(),
            row_bytes: 0,
            total_rows: 0,
            total_nbytes,
            mlock_reserved: 0,
            mlocked_bytes: Arc::new(AtomicU64::new(0)),
            warm_stop: Arc::new(AtomicBool::new(true)),
            warm_threads: std::sync::Mutex::new(Vec::new()),
        }
    }

    #[cfg(test)]
    pub(crate) fn set_mlocked_bytes_for_test(&self, bytes: u64) {
        self.mlocked_bytes.store(bytes, Ordering::Release);
    }

    fn try_reserve_mlock_bytes(bytes: u64) -> u64 {
        if bytes == 0 {
            return 0;
        }
        let _guard = MLOCK_ADMISSION.lock().unwrap_or_else(|e| e.into_inner());
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        if unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut limit) } != 0 {
            return 0;
        }
        let (vm_lck_bytes, has_cap_ipc_lock) = std::fs::read_to_string("/proc/self/status")
            .map(|status| parse_proc_status_vm_lck_and_cap_ipc_lock(&status))
            .unwrap_or((0, false));
        let live_available =
            flare_selene::offload::host_pool_budget_and_total_with_reserve(0, false)
                .ok()
                .map(|(free, _)| free);
        let reserved = MLOCK_RESERVED_BYTES.load(Ordering::Acquire);
        if mlock_admission_allowed(
            bytes,
            limit.rlim_cur as u64,
            limit.rlim_cur == libc::RLIM_INFINITY,
            vm_lck_bytes,
            reserved,
            has_cap_ipc_lock,
            live_available,
        ) {
            MLOCK_RESERVED_BYTES.fetch_add(bytes, Ordering::AcqRel);
            bytes
        } else {
            0
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_background_warm(
        segments: &[MappedSegment],
        total_map_bytes: usize,
        try_mlock: bool,
        mlocked_bytes: &Arc<AtomicU64>,
        stop: &Arc<AtomicBool>,
        rehome_files: Vec<Arc<File>>,
        rehome_extents: Vec<(usize, u64, u64)>,
        numa: Option<super::numa::NumaTarget>,
        warm_cpus: Option<Vec<usize>>,
    ) -> Vec<std::thread::JoinHandle<()>> {
        if total_map_bytes == 0 {
            return Vec::new();
        }
        let effective_cpus = numa
            .as_ref()
            .map(|target| target.cpus.clone())
            .filter(|cpus| !cpus.is_empty())
            .or_else(|| warm_cpus.filter(|cpus| !cpus.is_empty()));
        let stripe_count = total_map_bytes.div_ceil(MAPPED_WARM_STRIPE_BYTES);
        let available_cpus = effective_cpus
            .as_ref()
            .map(Vec::len)
            .filter(|&n| n > 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(usize::from)
                    .unwrap_or(4)
            });
        let workers = available_cpus
            .clamp(1, MAPPED_WARM_MAX_WORKERS)
            .min(stripe_count.max(1));
        let ranges: Arc<Vec<(usize, usize)>> = Arc::new(
            segments
                .iter()
                .map(|seg| (seg.address, seg.map_len))
                .collect(),
        );
        let mut handles = Vec::with_capacity(1);
        let stop_coord = Arc::clone(stop);
        let mlocked_coord = Arc::clone(mlocked_bytes);
        let ranges_coord = Arc::clone(&ranges);
        if let Ok(handle) = std::thread::Builder::new()
            .name("flare-engram-warm".to_owned())
            .spawn(move || {
                // Pin coordinator before spawning scoped warm workers so every worker
                // runs on the shared GPU NUMA node when uniform, or restores the
                // process-baseline allowed CPU mask on multi-NUMA topologies rather
                // than inheriting whichever single rank thread won the spawn race.
                if let Some(cpus) = &effective_cpus {
                    super::numa::pin_current_thread(cpus);
                }
                if let Some(target) = &numa {
                    // Drop any clean remote-NUMA page-cache windows before MADV_POPULATE_READ
                    // installs page-table entries so the pinned walk brings them onto the
                    // GPUs' local node.
                    let _ = super::numa::rehome_file_extents(
                        &rehome_files,
                        &rehome_extents,
                        target.node,
                        &stop_coord,
                    );
                }
                drop(rehome_files);
                if stop_coord.load(Ordering::Acquire) {
                    return;
                }
                // Phase 1: 8-way interleaved 64 MiB stripes with 4 MiB MADV_POPULATE_READ chunks
                // (read-only mmap_lock) to saturate NVMe read-ahead and parallel PTE installation.
                std::thread::scope(|scope| {
                    for worker_id in 0..workers {
                        let stop = &stop_coord;
                        let ranges = &ranges_coord;
                        let _ = std::thread::Builder::new()
                            .name(format!("flare-engram-warm-{worker_id}"))
                            .spawn_scoped(scope, move || {
                                for &(base, map_len) in ranges.iter() {
                                    let mut stripe_offset = worker_id * MAPPED_WARM_STRIPE_BYTES;
                                    while stripe_offset < map_len {
                                        let stripe_end =
                                            (stripe_offset + MAPPED_WARM_STRIPE_BYTES).min(map_len);
                                        let mut off = stripe_offset;
                                        while off < stripe_end {
                                            if stop.load(Ordering::Acquire) {
                                                return;
                                            }
                                            let chunk =
                                                (stripe_end - off).min(MAPPED_WARM_CHUNK_BYTES);
                                            let ptr = (base + off) as *mut libc::c_void;
                                            // SAFETY: `[base .. base + map_len]` stays mapped
                                            // until `Drop` joins the coordinator thread.
                                            unsafe {
                                                libc::madvise(
                                                    ptr,
                                                    chunk,
                                                    libc::MADV_POPULATE_READ,
                                                );
                                            }
                                            off += chunk;
                                        }
                                        stripe_offset = stripe_offset
                                            .saturating_add(workers * MAPPED_WARM_STRIPE_BYTES);
                                    }
                                }
                            });
                    }
                });
                // Phase 2: Best-effort single-threaded sequential mlock in 256 MiB batches so
                // resident pages stay pinned without cross-thread mmap_lock write contention
                // or VMA fragmentation.
                if try_mlock && !stop_coord.load(Ordering::Acquire) {
                    const MLOCK_BATCH_BYTES: usize = 256 * 1024 * 1024;
                    'mlock: for &(base, map_len) in ranges_coord.iter() {
                        let mut off = 0usize;
                        while off < map_len {
                            if stop_coord.load(Ordering::Acquire) {
                                break 'mlock;
                            }
                            let chunk = (map_len - off).min(MLOCK_BATCH_BYTES);
                            let ptr = (base + off) as *const libc::c_void;
                            if unsafe { libc::mlock(ptr, chunk) } != 0 {
                                break 'mlock;
                            }
                            mlocked_coord.fetch_add(chunk as u64, Ordering::Release);
                            off += chunk;
                        }
                    }
                }
            })
        {
            handles.push(handle);
        }
        handles
    }

    #[inline]
    fn contiguous_bytes(&self) -> Option<&[u8]> {
        let [seg] = self.segments.as_slice() else {
            return None;
        };
        // SAFETY: `seg.address + seg.skip .. + seg.nbytes` is mapped read-only for `self`'s lifetime.
        Some(unsafe {
            std::slice::from_raw_parts((seg.address + seg.skip) as *const u8, seg.nbytes)
        })
    }

    #[inline(always)]
    fn row_ptr(&self, id: usize) -> *const u8 {
        if let Some(first) = self.segments.first()
            && id < first.rows
        {
            return (first.address + first.skip + id * self.row_bytes) as *const u8;
        }
        for seg in self.segments.iter().skip(1) {
            if id < seg.start_row + seg.rows {
                let local = id - seg.start_row;
                return (seg.address + seg.skip + local * self.row_bytes) as *const u8;
            }
        }
        unreachable!("validated Engram row ID exceeded mapped segments")
    }
}

#[cfg(target_os = "linux")]
impl Drop for MappedPlane {
    fn drop(&mut self) {
        self.warm_stop.store(true, Ordering::Release);
        let handles: Vec<_> = self
            .warm_threads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain(..)
            .collect();
        for handle in handles {
            let _ = handle.join();
        }
        // Explicitly drop mapped segments (calling `munmap`) before releasing the
        // process-wide `mlock` reservation so concurrent admissions never see freed
        // budget while pages are still pinned.
        self.segments.clear();
        if self.mlock_reserved > 0 {
            MLOCK_RESERVED_BYTES.fetch_sub(self.mlock_reserved, Ordering::AcqRel);
        }
    }
}

#[repr(align(64))]
struct GatherPoolSlot {
    /// Bit 0 = active job callable; bits 1.. = count of helper workers inside the slot.
    state: AtomicUsize,
    claimed: AtomicBool,
    work: AtomicUsize,
    ctx: AtomicUsize,
    total_chunks: AtomicUsize,
    next_chunk: AtomicUsize,
    panicked: AtomicBool,
}

impl GatherPoolSlot {
    fn new() -> Self {
        Self {
            state: AtomicUsize::new(0),
            claimed: AtomicBool::new(false),
            work: AtomicUsize::new(0),
            ctx: AtomicUsize::new(0),
            total_chunks: AtomicUsize::new(0),
            next_chunk: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
        }
    }
}

struct GatherPoolState {
    slots: [GatherPoolSlot; GATHER_POOL_SLOTS],
    epoch: AtomicU64,
    parked: AtomicUsize,
    stop: AtomicBool,
    wake_lock: Mutex<()>,
    wake_cv: Condvar,
}

/// Persistent shared worker pool for resident and mapped embedding gathers.
///
/// Workers are spawned lazily on the first parallel gather, optionally pinned
/// to the GPUs' shared host NUMA node, spin briefly between waves for
/// microsecond wakeups, and sleep cleanly on a condvar when idle.
pub(crate) struct GatherPool {
    state: Arc<GatherPoolState>,
    started: AtomicBool,
    workers: Mutex<Vec<std::thread::JoinHandle<()>>>,
    worker_count: usize,
    #[cfg(target_os = "linux")]
    pin_cpus: Option<Vec<usize>>,
}

impl GatherPool {
    #[cfg(unix)]
    pub(super) fn for_current_process() -> Self {
        #[cfg(target_os = "linux")]
        {
            Self::new(super::numa::allowed_cpus().filter(|cpus| !cpus.is_empty()))
        }
        #[cfg(not(target_os = "linux"))]
        {
            Self::new()
        }
    }

    fn new(#[cfg(target_os = "linux")] pin_cpus: Option<Vec<usize>>) -> Self {
        #[cfg(target_os = "linux")]
        let avail = pin_cpus
            .as_ref()
            .map(|cpus| cpus.len())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(usize::from)
                    .unwrap_or(1)
            });
        #[cfg(not(target_os = "linux"))]
        let avail = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);
        let worker_count = avail.saturating_sub(1).min(GATHER_POOL_MAX_WORKERS);
        Self {
            state: Arc::new(GatherPoolState {
                slots: std::array::from_fn(|_| GatherPoolSlot::new()),
                epoch: AtomicU64::new(0),
                parked: AtomicUsize::new(0),
                stop: AtomicBool::new(false),
                wake_lock: Mutex::new(()),
                wake_cv: Condvar::new(),
            }),
            started: AtomicBool::new(false),
            workers: Mutex::new(Vec::new()),
            worker_count,
            #[cfg(target_os = "linux")]
            pin_cpus,
        }
    }

    fn ensure_started(&self) {
        if self.worker_count == 0 || self.started.load(Ordering::Acquire) {
            return;
        }
        let mut guard = self.workers.lock().unwrap_or_else(|e| e.into_inner());
        if self.started.load(Ordering::Acquire) {
            return;
        }
        for worker_id in 0..self.worker_count {
            let state = Arc::clone(&self.state);
            #[cfg(target_os = "linux")]
            let cpus = self.pin_cpus.clone();
            if let Ok(handle) = std::thread::Builder::new()
                .name(format!("flare-engram-gather-{worker_id}"))
                .spawn(move || {
                    #[cfg(target_os = "linux")]
                    if let Some(cpus) = &cpus {
                        super::numa::pin_current_thread(cpus);
                    }
                    Self::worker_loop(worker_id, state);
                })
            {
                guard.push(handle);
            }
        }
        self.started.store(true, Ordering::Release);
    }

    fn worker_loop(worker_id: usize, state: Arc<GatherPoolState>) {
        struct HelperGuard<'a>(&'a GatherPoolSlot);
        impl Drop for HelperGuard<'_> {
            fn drop(&mut self) {
                self.0.state.fetch_sub(2, Ordering::Release);
            }
        }

        let spin_budget = Duration::from_micros(GATHER_POOL_SPIN_MICROS);
        let mut last_epoch = state.epoch.load(Ordering::Acquire);
        let mut idle_since: Option<Instant> = None;
        loop {
            let mut did_work = false;
            for offset in 0..GATHER_POOL_SLOTS {
                let slot = &state.slots[(worker_id + offset) % GATHER_POOL_SLOTS];
                let mut cur = slot.state.load(Ordering::Relaxed);
                if cur & 1 == 0
                    || slot.next_chunk.load(Ordering::Relaxed)
                        >= slot.total_chunks.load(Ordering::Relaxed)
                {
                    continue;
                }
                let entered = loop {
                    if cur & 1 == 0
                        || slot.next_chunk.load(Ordering::Relaxed)
                            >= slot.total_chunks.load(Ordering::Relaxed)
                    {
                        break false;
                    }
                    match slot.state.compare_exchange_weak(
                        cur,
                        cur + 2,
                        Ordering::Acquire,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => break true,
                        Err(actual) => cur = actual,
                    }
                };
                if !entered {
                    continue;
                }
                let _guard = HelperGuard(slot);
                let total = slot.total_chunks.load(Ordering::Relaxed);
                let work_addr = slot.work.load(Ordering::Relaxed);
                let ctx = slot.ctx.load(Ordering::Relaxed) as *const ();
                // SAFETY: `work_addr` was written as `fn(*const (), usize)` before
                // setting bit 0 of `slot.state` with Release ordering.
                let work: fn(*const (), usize) = unsafe { std::mem::transmute(work_addr) };
                loop {
                    let idx = slot.next_chunk.fetch_add(1, Ordering::Relaxed);
                    if idx >= total {
                        break;
                    }
                    did_work = true;
                    if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                        || {
                            work(ctx, idx);
                        },
                    )) {
                        slot.panicked.store(true, Ordering::Release);
                        drop(payload);
                    }
                }
            }
            if did_work {
                idle_since = None;
                last_epoch = state.epoch.load(Ordering::Acquire);
                continue;
            }
            if state.stop.load(Ordering::Acquire) {
                break;
            }
            let current_epoch = state.epoch.load(Ordering::Acquire);
            if current_epoch != last_epoch {
                last_epoch = current_epoch;
                idle_since = None;
                continue;
            }
            let start = *idle_since.get_or_insert_with(Instant::now);
            if start.elapsed() < spin_budget {
                std::hint::spin_loop();
                continue;
            }
            let mut guard = state.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
            state.parked.fetch_add(1, Ordering::SeqCst);
            while !state.stop.load(Ordering::Acquire)
                && state.epoch.load(Ordering::SeqCst) == last_epoch
            {
                guard = state.wake_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            state.parked.fetch_sub(1, Ordering::Release);
            last_epoch = state.epoch.load(Ordering::Acquire);
            idle_since = None;
        }
    }

    fn parallel_for<F>(&self, total_items: usize, min_chunk: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if total_items < GATHER_POOL_MIN_PARALLEL_ROWS || self.worker_count == 0 {
            f(0, total_items);
            return;
        }
        let min_chunk = min_chunk.max(1);
        let max_chunks = (total_items / min_chunk).max(1);
        if max_chunks <= 1 {
            f(0, total_items);
            return;
        }
        let total_chunks = max_chunks.min((self.worker_count + 1).saturating_mul(2));
        let chunk_size = total_items.div_ceil(total_chunks);
        let total_chunks = total_items.div_ceil(chunk_size);
        if total_chunks <= 1 {
            f(0, total_items);
            return;
        }
        self.ensure_started();

        let slot_idx = (0..GATHER_POOL_SLOTS).find(|&i| {
            self.state.slots[i]
                .claimed
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
        });
        let Some(slot_idx) = slot_idx else {
            f(0, total_items);
            return;
        };

        struct Dispatch<'a, F: Fn(usize, usize) + Sync> {
            f: &'a F,
            total_items: usize,
            chunk_size: usize,
        }
        fn run_chunk<F: Fn(usize, usize) + Sync>(ctx: *const (), chunk_idx: usize) {
            // SAFETY: Caller's `SlotGuard` blocks until `slot.state == 0`, so `ctx`
            // remains valid for the entire duration any helper holds the slot.
            let dispatch = unsafe { &*(ctx as *const Dispatch<'_, F>) };
            let start = chunk_idx * dispatch.chunk_size;
            if start < dispatch.total_items {
                let end = start
                    .saturating_add(dispatch.chunk_size)
                    .min(dispatch.total_items);
                (dispatch.f)(start, end);
            }
        }

        struct OwnerGuard<'a> {
            slot: &'a GatherPoolSlot,
            panicked: &'a mut bool,
        }
        impl Drop for OwnerGuard<'_> {
            fn drop(&mut self) {
                self.slot.state.fetch_and(!1usize, Ordering::AcqRel);
                while self.slot.state.load(Ordering::Acquire) != 0 {
                    std::hint::spin_loop();
                }
                *self.panicked = self.slot.panicked.load(Ordering::Acquire);
                self.slot.claimed.store(false, Ordering::Release);
            }
        }

        let dispatch = Dispatch {
            f: &f,
            total_items,
            chunk_size,
        };
        let slot = &self.state.slots[slot_idx];
        let work_fn: fn(*const (), usize) = run_chunk::<F>;
        slot.work.store(work_fn as usize, Ordering::Relaxed);
        slot.ctx
            .store(&dispatch as *const Dispatch<'_, F> as usize, Ordering::Relaxed);
        slot.total_chunks.store(total_chunks, Ordering::Relaxed);
        slot.next_chunk.store(0, Ordering::Relaxed);
        slot.panicked.store(false, Ordering::Relaxed);
        slot.state.store(1, Ordering::Release);

        let mut worker_panicked = false;
        {
            let _guard = OwnerGuard {
                slot,
                panicked: &mut worker_panicked,
            };
            self.state.epoch.fetch_add(1, Ordering::SeqCst);
            if self.state.parked.load(Ordering::SeqCst) > 0 {
                let _lock = self
                    .state
                    .wake_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                self.state.wake_cv.notify_all();
            }
            let ctx = &dispatch as *const Dispatch<'_, F> as *const ();
            loop {
                let idx = slot.next_chunk.fetch_add(1, Ordering::Relaxed);
                if idx >= total_chunks {
                    break;
                }
                run_chunk::<F>(ctx, idx);
            }
        }
        if worker_panicked {
            panic!("Engram gather worker panicked");
        }
    }
}

impl Drop for GatherPool {
    fn drop(&mut self) {
        self.state.stop.store(true, Ordering::Release);
        {
            let _lock = self
                .state
                .wake_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.state.wake_cv.notify_all();
        }
        let handles: Vec<_> = self
            .workers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain(..)
            .collect();
        for handle in handles {
            let _ = handle.join();
        }
    }
}

/// Thread-safe single-flight cache deduplicating identical read-only resident
/// embedding planes while allowing distinct shard planes to load concurrently.
pub(crate) struct ResidentPlanes {
    entries: std::sync::Mutex<std::collections::HashMap<Plane, PlaneEntry>>,
    ready: std::sync::Condvar,
    shared_caches: std::sync::Mutex<std::collections::HashMap<Planes, SharedCacheEntry>>,
    shared_caches_ready: std::sync::Condvar,
    #[cfg(target_os = "linux")]
    mapped: std::sync::Mutex<std::collections::HashMap<Plane, MappedPlaneEntry>>,
    #[cfg(target_os = "linux")]
    mapped_ready: std::sync::Condvar,
    #[cfg(target_os = "linux")]
    numa_target: Option<super::numa::NumaTarget>,
    #[cfg(target_os = "linux")]
    baseline_cpus: Option<Vec<usize>>,
    gather_pool: Arc<GatherPool>,
}

impl Default for ResidentPlanes {
    fn default() -> Self {
        Self::new()
    }
}

impl ResidentPlanes {
    pub(crate) fn new() -> Self {
        #[cfg(target_os = "linux")]
        {
            Self::with_numa_target(None)
        }
        #[cfg(not(target_os = "linux"))]
        {
            Self {
                entries: std::sync::Mutex::new(std::collections::HashMap::new()),
                ready: std::sync::Condvar::new(),
                shared_caches: std::sync::Mutex::new(std::collections::HashMap::new()),
                shared_caches_ready: std::sync::Condvar::new(),
                gather_pool: Arc::new(GatherPool::new()),
            }
        }
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn with_numa_target(numa_target: Option<super::numa::NumaTarget>) -> Self {
        let baseline_cpus = super::numa::allowed_cpus().filter(|cpus| !cpus.is_empty());
        let pin_cpus = numa_target
            .as_ref()
            .map(|target| target.cpus.clone())
            .filter(|cpus| !cpus.is_empty())
            .or_else(|| baseline_cpus.clone());
        Self {
            entries: std::sync::Mutex::new(std::collections::HashMap::new()),
            ready: std::sync::Condvar::new(),
            shared_caches: std::sync::Mutex::new(std::collections::HashMap::new()),
            shared_caches_ready: std::sync::Condvar::new(),
            mapped: std::sync::Mutex::new(std::collections::HashMap::new()),
            mapped_ready: std::sync::Condvar::new(),
            numa_target,
            baseline_cpus,
            gather_pool: Arc::new(GatherPool::new(pin_cpus)),
        }
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn numa_target(&self) -> Option<&super::numa::NumaTarget> {
        self.numa_target.as_ref()
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn warm_cpus(&self) -> Option<&[usize]> {
        self.numa_target
            .as_ref()
            .map(|target| target.cpus.as_slice())
            .filter(|cpus| !cpus.is_empty())
            .or(self.baseline_cpus.as_deref())
    }

    pub(crate) fn gather_pool(&self) -> Arc<GatherPool> {
        Arc::clone(&self.gather_pool)
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter(|entry| matches!(entry, PlaneEntry::Loaded(_)))
            .count()
    }

    #[cfg(all(test, target_os = "linux"))]
    pub(crate) fn mapped_len(&self) -> usize {
        self.mapped
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter(|entry| matches!(entry, MappedPlaneEntry::Loaded(_)))
            .count()
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn map_or_share(
        &self,
        plane: &Plane,
        map: impl FnOnce() -> Result<MappedPlane>,
    ) -> Result<(Arc<MappedPlane>, bool)> {
        {
            let mut entries = self.mapped.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                match entries.get(plane) {
                    Some(MappedPlaneEntry::Loaded(existing)) => {
                        return Ok((Arc::clone(existing), false));
                    }
                    Some(MappedPlaneEntry::Failed(message)) => {
                        return Err(message.clone().into());
                    }
                    Some(MappedPlaneEntry::Loading) => {
                        entries = self
                            .mapped_ready
                            .wait(entries)
                            .unwrap_or_else(|e| e.into_inner());
                    }
                    None => {
                        entries.insert(plane.clone(), MappedPlaneEntry::Loading);
                        break;
                    }
                }
            }
        }
        struct PanicGuard<'a> {
            planes: &'a ResidentPlanes,
            plane: Plane,
            armed: bool,
        }
        impl Drop for PanicGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    let mut entries = self
                        .planes
                        .mapped
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    entries.insert(
                        self.plane.clone(),
                        MappedPlaneEntry::Failed("mapped embedding plane loader panicked".into()),
                    );
                    drop(entries);
                    self.planes.mapped_ready.notify_all();
                }
            }
        }
        let mut guard = PanicGuard {
            planes: self,
            plane: plane.clone(),
            armed: true,
        };
        let result = map();
        let mut entries = self.mapped.lock().unwrap_or_else(|e| e.into_inner());
        match result {
            Ok(mapped) => {
                let loaded = Arc::new(mapped);
                entries.insert(plane.clone(), MappedPlaneEntry::Loaded(Arc::clone(&loaded)));
                guard.armed = false;
                drop(entries);
                self.mapped_ready.notify_all();
                Ok((loaded, true))
            }
            Err(error) => {
                entries.insert(plane.clone(), MappedPlaneEntry::Failed(error.to_string()));
                guard.armed = false;
                drop(entries);
                self.mapped_ready.notify_all();
                Err(error)
            }
        }
    }

    pub(crate) fn load_or_share(
        &self,
        plane: &Plane,
        load: impl FnOnce() -> Result<Resident>,
    ) -> Result<(Arc<Resident>, bool)> {
        {
            let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                match entries.get(plane) {
                    Some(PlaneEntry::Loaded(existing)) => {
                        return Ok((Arc::clone(existing), false));
                    }
                    Some(PlaneEntry::Failed(message)) => {
                        return Err(message.clone().into());
                    }
                    Some(PlaneEntry::Loading) => {
                        entries = self.ready.wait(entries).unwrap_or_else(|e| e.into_inner());
                    }
                    None => {
                        entries.insert(plane.clone(), PlaneEntry::Loading);
                        break;
                    }
                }
            }
        }
        struct PanicGuard<'a> {
            planes: &'a ResidentPlanes,
            plane: Plane,
            armed: bool,
        }
        impl Drop for PanicGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    let mut entries = self
                        .planes
                        .entries
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    entries.insert(
                        self.plane.clone(),
                        PlaneEntry::Failed("resident embedding plane loader panicked".into()),
                    );
                    drop(entries);
                    self.planes.ready.notify_all();
                }
            }
        }
        let mut guard = PanicGuard {
            planes: self,
            plane: plane.clone(),
            armed: true,
        };
        let result = load();
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        match result {
            Ok(resident) => {
                let loaded = Arc::new(resident);
                entries.insert(plane.clone(), PlaneEntry::Loaded(Arc::clone(&loaded)));
                guard.armed = false;
                drop(entries);
                self.ready.notify_all();
                Ok((loaded, true))
            }
            Err(error) => {
                entries.insert(plane.clone(), PlaneEntry::Failed(error.to_string()));
                guard.armed = false;
                drop(entries);
                self.ready.notify_all();
                Err(error)
            }
        }
    }
    #[cfg(test)]
    pub(crate) fn shared_cache_len(&self) -> usize {
        self.shared_caches
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter(|entry| matches!(entry, SharedCacheEntry::Ready(_)))
            .count()
    }

    /// Creates or shares one [`SharedRowCache`] for identical immutable `planes` across
    /// concurrent DP-EP rank loaders. Returns `(cache, fresh)` where `fresh == true` only for
    /// the rank that allocated the cache (used to charge `stats.capacity_rows` and payload
    /// `stats.cache_bytes` once).
    pub(super) fn get_or_create_row_cache(
        &self,
        planes: &Planes,
        payload_budget: usize,
        rows: usize,
        row_bytes: usize,
    ) -> Result<(Arc<SharedRowCache>, bool)> {
        {
            let mut entries = self
                .shared_caches
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            loop {
                match entries.get(planes) {
                    Some(SharedCacheEntry::Ready(existing)) => {
                        return Ok((Arc::clone(existing), false));
                    }
                    Some(SharedCacheEntry::Failed(message)) => {
                        return Err(message.clone().into());
                    }
                    Some(SharedCacheEntry::Creating) => {
                        entries = self
                            .shared_caches_ready
                            .wait(entries)
                            .unwrap_or_else(|e| e.into_inner());
                    }
                    None => {
                        entries.insert(planes.clone(), SharedCacheEntry::Creating);
                        break;
                    }
                }
            }
        }
        struct PanicGuard<'a> {
            owner: &'a ResidentPlanes,
            planes: Planes,
            armed: bool,
        }
        impl Drop for PanicGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    let mut entries = self
                        .owner
                        .shared_caches
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    entries.insert(
                        self.planes.clone(),
                        SharedCacheEntry::Failed(
                            "shared embedding row cache allocator panicked".into(),
                        ),
                    );
                    drop(entries);
                    self.owner.shared_caches_ready.notify_all();
                }
            }
        }
        let mut guard = PanicGuard {
            owner: self,
            planes: planes.clone(),
            armed: true,
        };
        let result = SharedRowCache::new(payload_budget, rows, row_bytes);
        let mut entries = self
            .shared_caches
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        match result {
            Ok(cache) => {
                let shared = Arc::new(cache);
                entries.insert(planes.clone(), SharedCacheEntry::Ready(Arc::clone(&shared)));
                guard.armed = false;
                drop(entries);
                self.shared_caches_ready.notify_all();
                Ok((shared, true))
            }
            Err(error) => {
                entries.insert(planes.clone(), SharedCacheEntry::Failed(error.to_string()));
                guard.armed = false;
                drop(entries);
                self.shared_caches_ready.notify_all();
                Err(error)
            }
        }
    }
}

/// Loads or shares a resident scale plane for a disk-backed Engram reader,
/// charging `stats.resident_scale_bytes` only on the first loader.
fn load_resident_scale_plane(
    files: &[Arc<File>],
    scale_plane: &Plane,
    thp: ThpAdvice,
    progress: Option<&Phase>,
    shared_planes: &ResidentPlanes,
    stats: &Stats,
) -> Result<Arc<Resident>> {
    let (scales, fresh) = shared_planes
        .load_or_share(scale_plane, || Resident::load_plane(files, scale_plane, thp, progress))?;
    if fresh {
        stats.resident_scale_bytes.fetch_add(
            scale_plane.resident_bytes()? as u64,
            Ordering::Relaxed,
        );
    }
    Ok(scales)
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Planes {
    pub weights: Plane,
    pub scales: Option<Plane>,
}

impl Planes {
    #[cfg(test)]
    pub(crate) fn single(weights: Plane) -> Self {
        Self {
            weights,
            scales: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn two(weights: Plane, scales: Plane) -> Self {
        Self {
            weights,
            scales: Some(scales),
        }
    }

    pub(crate) fn row_bytes(&self) -> usize {
        self.weights.row_bytes + self.scales.as_ref().map_or(0, |plane| plane.row_bytes)
    }

    pub(crate) fn scale_row_bytes(&self) -> usize {
        self.scales.as_ref().map_or(0, |plane| plane.row_bytes)
    }

    pub(crate) fn total_nbytes(&self) -> u128 {
        self.weights.nbytes as u128 + self.scales.as_ref().map_or(0, |plane| plane.nbytes as u128)
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &Plane> {
        std::iter::once(&self.weights).chain(self.scales.as_ref())
    }

    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = &mut Plane> {
        std::iter::once(&mut self.weights).chain(self.scales.as_mut())
    }
}

impl Plane {
    pub(crate) fn single(file: usize, offset: u64, nbytes: usize, row_bytes: usize) -> Self {
        Self {
            segments: vec![PlaneSegment {
                file,
                offset,
                nbytes,
            }],
            nbytes,
            row_bytes,
        }
    }

    pub(crate) fn from_segments(segments: Vec<PlaneSegment>, row_bytes: usize) -> Result<Self> {
        if segments.is_empty() || row_bytes == 0 {
            return Err("embedding plane requires at least one non-empty row segment".into());
        }
        let mut nbytes = 0usize;
        for seg in &segments {
            if seg.nbytes == 0 || seg.nbytes % row_bytes != 0 {
                return Err("embedding plane segment length must be a positive multiple of row width".into());
            }
            nbytes = nbytes
                .checked_add(seg.nbytes)
                .ok_or("embedding plane exceeds host range")?;
        }
        Ok(Self {
            segments,
            nbytes,
            row_bytes,
        })
    }

    pub(crate) fn resident_skip(&self) -> usize {
        if let [seg] = self.segments.as_slice() {
            (seg.offset % BLOCK as u64) as usize
        } else {
            0
        }
    }

    pub(crate) fn locate_row(&self, id: u64) -> Option<(usize, u64)> {
        let mut byte_offset = id.checked_mul(self.row_bytes as u64)?;
        if let [seg] = self.segments.as_slice() {
            if byte_offset.checked_add(self.row_bytes as u64)? > seg.nbytes as u64 {
                return None;
            }
            return Some((seg.file, seg.offset.checked_add(byte_offset)?));
        }
        for seg in &self.segments {
            if byte_offset < seg.nbytes as u64 {
                if byte_offset.checked_add(self.row_bytes as u64)? > seg.nbytes as u64 {
                    return None;
                }
                return Some((seg.file, seg.offset.checked_add(byte_offset)?));
            }
            byte_offset -= seg.nbytes as u64;
        }
        None
    }

    pub(crate) fn resident_bytes(&self) -> Result<usize> {
        self.resident_skip()
            .checked_add(self.nbytes)
            .and_then(|n| n.checked_add(BLOCK - 1))
            .map(|n| (n / BLOCK * BLOCK).max(BLOCK))
            .ok_or_else(|| "resident embedding allocation exceeds host range".into())
    }
}

#[derive(Clone, Copy)]
struct Fragment {
    file: usize,
    source: u64,
    destination: usize,
    nbytes: usize,
}

struct Read {
    file: usize,
    offset: u64,
    nbytes: usize,
    required: usize,
    fragments: std::ops::Range<usize>,
}

struct Aligned(usize, usize);
impl Aligned {
    fn new(nbytes: usize) -> Result<Self> {
        Ok(Self(
            crate::os::allocate_aligned(nbytes).map_err(|e| format!("Engram allocation: {e}"))?,
            nbytes,
        ))
    }
    fn at(&self, slot: usize) -> *mut u8 {
        (self.0 + slot * CHUNK) as *mut u8
    }
}

#[cfg(test)]
pub(super) fn open_file(path: &Path) -> Result<File> {
    crate::os::direct_file(path, false).map_err(|e| format!("open Engram core: {e}").into())
}

pub(crate) struct Resident {
    #[cfg(unix)]
    storage: ResidentMapping,
    #[cfg(windows)]
    storage: Aligned,
    #[cfg(unix)]
    file: File,
    skip: usize,
    nbytes: usize,
}

#[cfg(unix)]
struct ResidentMapping {
    address: usize,
    nbytes: usize,
}

#[cfg(unix)]
impl ResidentMapping {
    #[cfg(target_os = "linux")]
    fn open_readonly_view(file: &File) -> std::io::Result<File> {
        File::open(format!("/proc/self/fd/{}", file.as_raw_fd()))
    }

    fn map_fd(fd: std::os::fd::RawFd, nbytes: usize, protection: i32) -> std::io::Result<usize> {
        let address = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                nbytes,
                protection,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        if address == libc::MAP_FAILED {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(address as usize)
        }
    }

    fn new(file: &File, nbytes: usize, writable: bool, thp: ThpAdvice) -> Result<Self> {
        let protection = libc::PROT_READ | if writable { libc::PROT_WRITE } else { 0 };
        // Linux kernels prior to 6.7 refuse `MAP_SHARED | PROT_READ` on a write-sealed
        // memfd through an `O_RDWR` descriptor because the VMA retains `VM_MAYWRITE`.
        // Reopening `/proc/self/fd/<fd>` read-only yields a file description without
        // write permission so the mapping succeeds on every kernel while referencing
        // the same sealed backing pages.
        #[cfg(target_os = "linux")]
        let (readonly_view, reopen_error) = if !writable {
            match Self::open_readonly_view(file) {
                Ok(ro) => (Some(ro), None),
                Err(error) => (None, Some(error)),
            }
        } else {
            (None, None)
        };
        #[cfg(target_os = "linux")]
        let map_fd = readonly_view
            .as_ref()
            .map_or(file.as_raw_fd(), |ro| ro.as_raw_fd());
        #[cfg(not(target_os = "linux"))]
        let map_fd = file.as_raw_fd();

        let address = Self::map_fd(map_fd, nbytes, protection).map_err(|error| {
            #[cfg(target_os = "linux")]
            if !writable && error.raw_os_error() == Some(libc::EPERM) {
                return match &reopen_error {
                    Some(reopen) => format!(
                        "map resident embedding table: {error} (/proc/self/fd reopen failed: {reopen}; kernels older than 6.7 require a read-only fd to map a write-sealed memfd)"
                    ),
                    None => format!(
                        "map resident embedding table: {error} (kernels older than 6.7 require /proc/self/fd to map a write-sealed memfd read-only)"
                    ),
                };
            }
            format!("map resident embedding table: {error}")
        })?;
        let mapping = Self { address, nbytes };
        #[cfg(target_os = "linux")]
        if writable {
            let advice = match thp {
                ThpAdvice::Default => None,
                ThpAdvice::Huge => Some(libc::MADV_HUGEPAGE),
                ThpAdvice::NoHuge => Some(libc::MADV_NOHUGEPAGE),
            };
            if let Some(advice) = advice {
                unsafe {
                    libc::madvise(address as *mut libc::c_void, nbytes, advice);
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = thp;
        // The sealed read-only remap has its own page tables, even after loading
        // populated the backing RAM. Prepare them before row delivery starts.
        if !writable
            && unsafe {
                libc::madvise(
                    address as *mut libc::c_void,
                    nbytes,
                    libc::MADV_POPULATE_READ,
                )
            } != 0
        {
            let error = std::io::Error::last_os_error();
            return Err(format!("populate resident embedding page tables: {error}").into());
        }
        Ok(mapping)
    }
}

#[cfg(unix)]
impl Drop for ResidentMapping {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.address as *mut libc::c_void, self.nbytes) };
    }
}

#[cfg(unix)]
const RESIDENT_SEALS: i32 =
    libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;

// F_SEAL_FUTURE_WRITE requires Linux 5.1+. The read-only resident mapping also
// uses MADV_POPULATE_READ (Linux 5.14), so this does not raise the existing
// minimum kernel dependency.
#[cfg(target_os = "linux")]
const RESIDENT_FUTURE_SEALS: i32 =
    libc::F_SEAL_FUTURE_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;

#[cfg(unix)]
fn seal_resident_seals(file: &File, seals: i32) -> Result<()> {
    // Kernel-held page references can still make the write seal temporarily busy.
    // Publish only after every required seal succeeds; persistent busy state fails.
    for attempt in 0..4 {
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, seals) } == 0 {
            return Ok(());
        }
        let error = std::io::Error::last_os_error();
        if error.raw_os_error() != Some(libc::EBUSY) || attempt == 3 {
            return Err(format!("seal resident embedding table: {error}").into());
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    unreachable!()
}

#[cfg(all(unix, any(test, not(target_os = "linux"))))]
fn seal_resident(file: &File) -> Result<()> {
    seal_resident_seals(file, RESIDENT_SEALS)
}

#[cfg(unix)]
fn has_resident_seals(seals: i32) -> bool {
    if seals & RESIDENT_SEALS == RESIDENT_SEALS {
        return true;
    }
    #[cfg(target_os = "linux")]
    {
        seals & RESIDENT_FUTURE_SEALS == RESIDENT_FUTURE_SEALS
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

impl Resident {
    pub(super) fn load_plane(
        files: &[Arc<File>],
        plane: &Plane,
        thp: ThpAdvice,
        progress: Option<&Phase>,
    ) -> Result<Self> {
        if let [seg] = plane.segments.as_slice() {
            return Self::load_with_progress(&files[seg.file], plane, thp, progress);
        }
        Self::initialize(plane, thp, |address, _, _| {
            let mut destination = 0usize;
            for seg in &plane.segments {
                let end = destination
                    .checked_add(seg.nbytes)
                    .filter(|end| *end <= plane.nbytes)
                    .ok_or("embedding plane segments exceed plane length")?;
                let file = &files[seg.file];
                let seg_offset = seg.offset;
                let seg_nbytes = seg.nbytes;
                let seg_dst = address + destination;
                std::thread::scope(|scope| -> Result<()> {
                    let mut workers = Vec::new();
                    for reader in 0..LOAD_READERS.min(seg_nbytes.div_ceil(LOAD_CHUNK)).max(1) {
                        workers.push(
                            std::thread::Builder::new()
                                .name(format!("flare-table-loader-{reader}"))
                                .spawn_scoped(scope, move || -> Result<()> {
                                    // Direct I/O requires BLOCK-aligned buffers, offsets, and read lengths.
                                    let bounce = Aligned::new(LOAD_CHUNK + 2 * BLOCK)?;
                                    for begin in (reader * LOAD_CHUNK..seg_nbytes)
                                        .step_by(LOAD_READERS * LOAD_CHUNK)
                                    {
                                        let needed = LOAD_CHUNK.min(seg_nbytes - begin);
                                        let raw_start = seg_offset
                                            .checked_add(begin as u64)
                                            .ok_or("resident Engram file offset exceeds range")?;
                                        let lead = (raw_start % BLOCK as u64) as usize;
                                        let aligned_start = raw_start - lead as u64;
                                        let aligned_len = (lead + needed).div_ceil(BLOCK) * BLOCK;
                                        // SAFETY: `bounce` is BLOCK-aligned with length >= LOAD_CHUNK + 2 * BLOCK >= aligned_len.
                                        let count = unsafe {
                                            crate::os::read_at_raw(
                                                file,
                                                bounce.0 as *mut u8,
                                                aligned_len,
                                                aligned_start,
                                            )
                                        }
                                        .map_err(|e| format!("resident Engram read at {aligned_start}: {e}"))?;
                                        let required_bytes = lead + needed;
                                        if count < required_bytes {
                                            return Err(format!(
                                                "resident Engram read at {aligned_start} returned {count}, requires {required_bytes} bytes"
                                            )
                                            .into());
                                        }
                                        // SAFETY: Each worker writes a disjoint `[seg_dst + begin .. + needed]` range.
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                (bounce.0 + lead) as *const u8,
                                                (seg_dst + begin) as *mut u8,
                                                needed,
                                            );
                                        }
                                        if let Some(phase) = progress {
                                            phase.advance_bytes(needed as u64);
                                        }
                                    }
                                    Ok(())
                                })
                                .map_err(|e| format!("start resident Engram loader: {e}"))?,
                        );
                    }
                    for worker in workers {
                        worker
                            .join()
                            .map_err(|_| "resident Engram loader panicked")??;
                    }
                    Ok(())
                })?;
                destination = end;
            }
            if destination != plane.nbytes {
                return Err("embedding plane segments do not fill their plane".into());
            }
            Ok(())
        })
    }

    #[cfg(test)]
    pub(super) fn load(file: &File, plane: &Plane) -> Result<Self> {
        Self::load_with_progress(file, plane, ThpAdvice::Default, None)
    }

    fn load_with_progress(
        file: &File,
        plane: &Plane,
        thp: ThpAdvice,
        progress: Option<&Phase>,
    ) -> Result<Self> {
        let [seg] = plane.segments.as_slice() else {
            return Err("single-file resident load requires a single-segment plane".into());
        };
        let seg_offset = seg.offset;
        Self::initialize(plane, thp, |address, extent, required| {
            let skip = (seg_offset % BLOCK as u64) as usize;
            let offset = seg_offset - skip as u64;
            std::thread::scope(|scope| -> Result<()> {
                let mut workers = Vec::new();
                for reader in 0..LOAD_READERS.min(extent.div_ceil(LOAD_CHUNK)) {
                    workers.push(
                        std::thread::Builder::new()
                            .name(format!("flare-table-loader-{reader}"))
                            .spawn_scoped(scope, move || -> Result<()> {
                                for begin in (reader * LOAD_CHUNK..extent)
                                    .step_by(LOAD_READERS * LOAD_CHUNK)
                                {
                                    let nbytes = LOAD_CHUNK.min(extent - begin);
                                    let source = offset
                                        .checked_add(begin as u64)
                                        .ok_or("resident Engram file offset exceeds range")?;
                                    // SAFETY: Each reader initializes a disjoint aligned allocation range.
                                    let count = unsafe { crate::os::read_at_raw(file, (address + begin) as *mut u8, nbytes, source) }
                                        .map_err(|e| format!("resident Engram read at {source}: {e}"))?;
                                    let needed = nbytes.min(required - begin);
                                    if count < needed {
                                        return Err(format!(
                                            "resident Engram read at {source} returned {count}, requires {needed} bytes"
                                        ).into());
                                    }
                                    if let Some(phase) = progress {
                                        phase.advance_bytes(nbytes as u64);
                                    }
                                }
                                Ok(())
                            })
                            .map_err(|e| format!("start resident Engram loader: {e}"))?,
                    );
                }
                for worker in workers {
                    worker
                        .join()
                        .map_err(|_| "resident Engram loader panicked")??;
                }
                Ok(())
            })
        })
    }

    #[cfg(unix)]
    pub(super) fn load_segments(plane: &Plane, segments: &[(File, u64, usize)]) -> Result<Self> {
        if plane.resident_skip() != 0 {
            return Err("assembled embedding planes must start at offset zero".into());
        }
        Self::initialize(plane, ThpAdvice::Default, |address, _, _| {
            let mut destination = 0usize;
            for (file, offset, nbytes) in segments {
                let end = destination
                    .checked_add(*nbytes)
                    .filter(|end| *end <= plane.nbytes)
                    .ok_or("embedding source segments exceed their plane")?;
                let mut copied = 0;
                while copied < *nbytes {
                    let count = (*nbytes - copied).min(LOAD_CHUNK);
                    // SAFETY: Source segments initialize consecutive, disjoint ranges
                    // inside the resident allocation before it becomes immutable.
                    let read = unsafe {
                        crate::os::read_at_raw(
                            file,
                            (address + destination + copied) as *mut u8,
                            count,
                            offset + copied as u64,
                        )
                    }
                    .map_err(|error| format!("read embedding source segment: {error}"))?;
                    if read == 0 {
                        return Err(
                            "embedding source segment ended before its declared size".into()
                        );
                    }
                    copied += read;
                }
                destination = end;
            }
            if destination != plane.nbytes {
                return Err("embedding source segments do not fill their plane".into());
            }
            Ok(())
        })
    }

    fn initialize(
        plane: &Plane,
        thp: ThpAdvice,
        fill: impl FnOnce(usize, usize, usize) -> Result<()>,
    ) -> Result<Self> {
        #[cfg(windows)]
        let _ = thp;
        let skip = plane.resident_skip();
        let required = skip
            .checked_add(plane.nbytes)
            .ok_or("resident Engram plane exceeds host range")?;
        let extent = plane.resident_bytes()?;
        #[cfg(unix)]
        let backing = {
            let descriptor = unsafe {
                libc::memfd_create(
                    c"flare-embedding-table".as_ptr(),
                    libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
                )
            };
            if descriptor < 0 {
                return Err(format!(
                    "create resident embedding table: {}",
                    std::io::Error::last_os_error()
                )
                .into());
            }
            // The descriptor is newly created and owned exclusively until published.
            let backing = unsafe { File::from_raw_fd(descriptor) };
            backing
                .set_len(extent as u64)
                .map_err(|e| format!("size resident embedding table: {e}"))?;
            backing
        };
        #[cfg(unix)]
        let storage = ResidentMapping::new(&backing, extent, true, thp)?;
        #[cfg(unix)]
        let address = storage.address;
        #[cfg(windows)]
        let storage = Aligned::new(extent)?;
        #[cfg(windows)]
        let address = storage.0;
        fill(address, extent, required)?;
        #[cfg(target_os = "linux")]
        {
            // Keep the populated mapping and make it read-only before sealing.
            // Remapping a sealed file would discard every populated page table,
            // requiring a second full populate pass over the resident tables.
            if unsafe { libc::mprotect(address as *mut libc::c_void, extent, libc::PROT_READ) } != 0
            {
                return Err(format!(
                    "make resident embedding table read-only: {}",
                    std::io::Error::last_os_error()
                )
                .into());
            }
            seal_resident_seals(&backing, RESIDENT_FUTURE_SEALS)?;
            Ok(Self {
                storage,
                file: backing,
                skip,
                nbytes: plane.nbytes,
            })
        }
        #[cfg(all(unix, not(target_os = "linux")))]
        {
            drop(storage);
            seal_resident(&backing)?;
            Self::from_shared(backing, plane)
        }
        #[cfg(windows)]
        {
            Ok(Self {
                storage,
                skip,
                nbytes: plane.nbytes,
            })
        }
    }

    #[cfg(unix)]
    pub(super) fn from_shared(file: File, plane: &Plane) -> Result<Self> {
        let seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
        if seals < 0 || !has_resident_seals(seals) {
            return Err("resident embedding table must have immutable size and contents".into());
        }
        let skip = plane.resident_skip();
        let extent = plane.resident_bytes()?;
        if file
            .metadata()
            .map_err(|e| format!("inspect resident embedding table: {e}"))?
            .len()
            != extent as u64
        {
            return Err("shared resident embedding table extent differs from its plane".into());
        }
        Ok(Self {
            storage: ResidentMapping::new(&file, extent, false, ThpAdvice::Default)?,
            file,
            skip,
            nbytes: plane.nbytes,
        })
    }

    #[cfg(unix)]
    pub(super) fn descriptor(&self) -> i32 {
        self.file.as_raw_fd()
    }

    fn bytes(&self) -> &[u8] {
        #[cfg(unix)]
        let address = self.storage.address;
        #[cfg(windows)]
        let address = self.storage.0;
        // SAFETY: Every logical byte was initialized by successful reads, and
        // scoped readers joined before this immutable view becomes available.
        unsafe { std::slice::from_raw_parts((address + self.skip) as *const u8, self.nbytes) }
    }
}
impl Drop for Aligned {
    fn drop(&mut self) {
        unsafe { crate::os::free_aligned(self.0, self.1) };
    }
}

#[cfg(unix)]
struct UnixLane {
    // Drop the ring before releasing the registered staging allocation.
    ring: IoUring,
    staging: Aligned,
    free_slots: Vec<u16>,
    slot_read: Vec<usize>,
    in_flight: usize,
    /// Set after a hard `io_uring_enter` failure or a panic inside `read`. A
    /// broken lane is never reused, keeping unconsumed or kernel-held slots
    /// quarantined until `ring` drops before `staging`.
    broken: Option<String>,
}

#[cfg(unix)]
#[derive(Clone, Copy)]
struct UnixOutput {
    address: usize,
    len: usize,
}

#[cfg(unix)]
impl UnixOutput {
    // SAFETY: The planner assigns each destination byte to exactly one fragment,
    // and each read (with its fragments) belongs to one worker lane. The scoped
    // join finishes every worker before the caller accesses or releases output.
    unsafe fn copy(self, fragment: &Fragment, source: *const u8) {
        assert!(fragment.destination <= self.len);
        assert!(fragment.nbytes <= self.len - fragment.destination);
        unsafe {
            std::ptr::copy_nonoverlapping(
                source,
                (self.address as *mut u8).add(fragment.destination),
                fragment.nbytes,
            );
        }
    }
}

#[cfg(unix)]
impl Drop for UnixLane {
    fn drop(&mut self) {
        // Synchronously release registered fixed-buffer memlock accounting before
        // closing the ring fd so teardown does not queue locked pages behind
        // deferred io_uring exit work under RLIMIT_MEMLOCK.
        let _ = self.ring.submitter().unregister_buffers();
    }
}

#[cfg(unix)]
impl UnixLane {
    fn new(depth: usize, files: &[Arc<File>]) -> Result<Self> {
        let staging = Aligned::new(depth * CHUNK)?;
        let ring = IoUring::new(depth as u32).map_err(|e| format!("Engram io_uring: {e}"))?;
        let buffers: Vec<_> = (0..depth)
            .map(|i| libc::iovec {
                iov_base: staging.at(i).cast(),
                iov_len: CHUNK,
            })
            .collect();
        // SAFETY: Each descriptor addresses `CHUNK` bytes inside `staging`, which
        // is declared after `ring` so the kernel releases registered buffers first.
        unsafe { ring.submitter().register_buffers(&buffers) }
            .map_err(|e| format!("register Engram staging: {e}"))?;
        let raw_fds: Vec<_> = files.iter().map(|file| file.as_raw_fd()).collect();
        ring.submitter()
            .register_files(&raw_fds)
            .map_err(|e| format!("register Engram files: {e}"))?;
        Ok(Self {
            ring,
            staging,
            free_slots: (0..depth as u16).rev().collect(),
            slot_read: vec![0; depth],
            in_flight: 0,
            broken: None,
        })
    }

    fn gather(
        &mut self,
        reads: &[Read],
        fragments: &[Fragment],
        output: UnixOutput,
        stats: &Stats,
    ) -> Result<()> {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.read(reads, fragments, output, stats)
        }))
        .unwrap_or_else(|_| {
            let reason = "embedding read worker panicked".to_string();
            self.broken.get_or_insert_with(|| reason.clone());
            Err(reason.into())
        });
        if self.broken.is_some() {
            self.drain_held();
        }
        result
    }

    /// Wait for every completion already consumed by the kernel without
    /// resubmitting entries still sitting in the submission queue.
    fn drain_held(&mut self) {
        let unconsumed = self.ring.submission().len();
        let mut held = self.in_flight.saturating_sub(unconsumed);
        while held > 0 {
            let mut completed = 0usize;
            for entry in self.ring.completion() {
                self.in_flight = self.in_flight.saturating_sub(1);
                self.free_slots.push(entry.user_data() as u16);
                completed += 1;
            }
            held = held.saturating_sub(completed);
            if held == 0 {
                break;
            }
            // SAFETY: Submits nothing and passes no pointer; waits for one CQE.
            let waited = unsafe {
                self.ring.submitter().enter::<libc::sigset_t>(
                    0,
                    1,
                    EnterFlags::GETEVENTS.bits(),
                    None,
                )
            };
            if let Err(error) = waited {
                if matches!(
                    error.raw_os_error(),
                    Some(libc::EINTR | libc::EAGAIN | libc::EBUSY)
                ) {
                    std::thread::yield_now();
                } else {
                    break;
                }
            }
        }
    }

    fn read(
        &mut self,
        reads: &[Read],
        fragments: &[Fragment],
        output: UnixOutput,
        stats: &Stats,
    ) -> Result<()> {
        if let Some(reason) = &self.broken {
            return Err(format!("Engram io_uring lane failed earlier: {reason}").into());
        }
        let mut timing = DiskTimings {
            stats,
            plan: 0,
            submit: 0,
            wait: 0,
            complete: 0,
        };
        let mut next_read = 0usize;
        let mut queued_reads = 0u64;
        let mut queued_bytes = 0u64;
        let mut failure: Option<String> = None;

        while (failure.is_none() && next_read < reads.len()) || self.in_flight > 0 {
            let mut now = Instant::now();
            if failure.is_none() && next_read < reads.len() && !self.free_slots.is_empty() {
                {
                    let mut sq = self.ring.submission();
                    while next_read < reads.len() && !sq.is_full() {
                        let Some(slot) = self.free_slots.pop() else {
                            break;
                        };
                        let read = &reads[next_read];
                        let entry = opcode::ReadFixed::new(
                            types::Fixed(read.file as u32),
                            self.staging.at(slot as usize),
                            read.nbytes as u32,
                            slot,
                        )
                        .offset(read.offset)
                        .build()
                        .user_data(slot as u64);
                        // SAFETY: `slot` came from `free_slots`, so no in-flight read
                        // references its registered buffer.
                        if unsafe { sq.push(&entry) }.is_err() {
                            self.free_slots.push(slot);
                            failure = Some("Engram submission queue full".to_string());
                            break;
                        }
                        self.slot_read[slot as usize] = next_read;
                        next_read += 1;
                        self.in_flight += 1;
                        queued_reads += 1;
                        queued_bytes += read.nbytes as u64;
                    }
                }
                let after_submit = Instant::now();
                timing.submit += after_submit.duration_since(now).as_nanos() as u64;
                now = after_submit;
            }
            if self.in_flight == 0 {
                break;
            }
            let result = self.ring.submit_and_wait(1);
            let after_wait = Instant::now();
            timing.wait += after_wait.duration_since(now).as_nanos() as u64;
            match result {
                Ok(_) => {}
                Err(error)
                    if matches!(
                        error.raw_os_error(),
                        Some(libc::EINTR | libc::EAGAIN | libc::EBUSY)
                    ) =>
                {
                    std::thread::yield_now();
                    continue;
                }
                Err(error) => {
                    let reason = format!("submit Engram reads: {error}");
                    self.broken = Some(reason.clone());
                    stats.disk_reads.fetch_add(queued_reads, Ordering::Relaxed);
                    stats.disk_bytes.fetch_add(queued_bytes, Ordering::Relaxed);
                    return Err(reason.into());
                }
            }
            for entry in self.ring.completion() {
                self.in_flight -= 1;
                let slot = entry.user_data() as usize;
                let read = &reads[self.slot_read[slot]];
                let count = entry.result();
                if count < 0 || (count as usize) < read.required {
                    failure.get_or_insert_with(|| {
                        format!(
                            "Engram read at {} returned {count}, requires {} bytes",
                            read.offset, read.required
                        )
                    });
                } else if failure.is_none() {
                    for fragment in &fragments[read.fragments.clone()] {
                        // SAFETY: This lane exclusively owns each fragment; the
                        // staging slot stays untouched until returned to `free_slots`.
                        unsafe {
                            output.copy(
                                fragment,
                                self.staging
                                    .at(slot)
                                    .add((fragment.source - read.offset) as usize),
                            );
                        }
                    }
                }
                self.free_slots.push(slot as u16);
            }
            timing.complete += after_wait.elapsed().as_nanos() as u64;
        }
        // Flush once per lane to avoid cross-worker atomic contention while keeping
        // the metric aligned with armed direct-I/O requests.
        stats.disk_reads.fetch_add(queued_reads, Ordering::Relaxed);
        stats.disk_bytes.fetch_add(queued_bytes, Ordering::Relaxed);
        if let Some(error) = failure {
            return Err(error.into());
        }
        Ok(())
    }
}

pub(crate) struct DiskReader {
    // Destroying each lane drops its io_uring before its registered staging buffer
    // and backing file descriptors.
    #[cfg(unix)]
    lanes: Vec<UnixLane>,
    #[cfg(windows)]
    windows: windows::Readers,
    #[cfg(unix)]
    _files: Vec<Arc<File>>,
    fragments: Vec<Fragment>,
    reads: Vec<Read>,
    resident_scales: Option<Arc<Resident>>,
    stats: Arc<Stats>,
}

// Accumulate locally so timing does not add atomic operations to each completion.
// Drop also records completed phases when a gather exits with an I/O error.
struct DiskTimings<'a> {
    stats: &'a Stats,
    plan: u64,
    submit: u64,
    wait: u64,
    complete: u64,
}

impl Drop for DiskTimings<'_> {
    fn drop(&mut self) {
        for (counter, value) in [
            (&self.stats.disk_plan_ns, self.plan),
            (&self.stats.disk_submit_ns, self.submit),
            (&self.stats.disk_wait_ns, self.wait),
            (&self.stats.disk_complete_ns, self.complete),
        ] {
            counter.fetch_add(value, Ordering::Relaxed);
        }
    }
}

impl DiskReader {
    fn from_files_with_depth(
        files: &[Arc<File>],
        stats: Arc<Stats>,
        workers: usize,
        #[cfg_attr(windows, allow(unused_variables))] total_depth: usize,
    ) -> Result<Self> {
        if !matches!(workers, 1 | 2 | 4 | 8) {
            return Err("embedding table workers must be 1, 2, 4, or 8".into());
        }
        #[cfg(unix)]
        let lanes = {
            let depth = (total_depth / workers).max(1);
            let mut lanes = Vec::with_capacity(workers);
            for _ in 0..workers {
                lanes.push(UnixLane::new(depth, files)?);
            }
            lanes
        };
        #[cfg(windows)]
        let windows = windows::Readers::new(files, workers)?;
        Ok(Self {
            #[cfg(windows)]
            windows,
            #[cfg(unix)]
            lanes,
            #[cfg(unix)]
            _files: files.to_vec(),
            fragments: Vec::new(),
            reads: Vec::new(),
            resident_scales: None,
            stats,
        })
    }

    #[cfg(all(test, unix))]
    fn empty_for_test(stats: Arc<Stats>) -> Self {
        Self {
            lanes: Vec::new(),
            _files: Vec::new(),
            fragments: Vec::new(),
            reads: Vec::new(),
            resident_scales: None,
            stats,
        }
    }

    pub fn gather(
        &mut self,
        pool: &GatherPool,
        planes: &Planes,
        ids: &[i64],
        output: &mut [u8],
    ) -> Result<()> {
        let mut timing = DiskTimings {
            stats: &self.stats,
            plan: 0,
            submit: 0,
            wait: 0,
            complete: 0,
        };
        let begin = Instant::now();
        self.fragments.clear();
        let mut base = 0;
        for (ordinal, plane) in planes.iter().enumerate() {
            if ordinal == 1 {
                if let Some(scales) = &self.resident_scales {
                    let scale_bytes = ids.len() * plane.row_bytes;
                    gather_resident_scales(
                        pool,
                        scales,
                        plane.row_bytes,
                        ids,
                        &mut output[base..base + scale_bytes],
                    );
                    base += scale_bytes;
                    continue;
                }
            }
            for (row, id) in ids.iter().copied().enumerate() {
                let destination = base + row * plane.row_bytes;
                if id < 0 {
                    output[destination..destination + plane.row_bytes].fill(0);
                    continue;
                }
                let (file, source) = plane
                    .locate_row(id as u64)
                    .ok_or("Engram row exceeds its table")?;
                let mut copied = 0;
                while copied < plane.row_bytes {
                    let address = source + copied as u64;
                    let nbytes = (plane.row_bytes - copied).min(BLOCK - address as usize % BLOCK);
                    self.fragments.push(Fragment {
                        file,
                        source: address,
                        destination: destination + copied,
                        nbytes,
                    });
                    copied += nbytes;
                }
            }
            base += ids.len() * plane.row_bytes;
        }
        self.fragments.sort_unstable_by_key(|f| (f.file, f.source));
        self.reads.clear();
        for (i, fragment) in self.fragments.iter().enumerate() {
            let block = fragment.source / BLOCK as u64 * BLOCK as u64;
            if let Some(read) = self.reads.last_mut().filter(|r| {
                r.file == fragment.file
                    && block <= r.offset + r.nbytes as u64
                    && block + BLOCK as u64 <= r.offset + CHUNK as u64
            }) {
                read.nbytes = (block - read.offset) as usize + BLOCK;
                read.required = read
                    .required
                    .max((fragment.source - read.offset) as usize + fragment.nbytes);
                read.fragments.end = i + 1;
            } else {
                self.reads.push(Read {
                    file: fragment.file,
                    offset: block,
                    nbytes: BLOCK,
                    required: (fragment.source - block) as usize + fragment.nbytes,
                    fragments: i..i + 1,
                });
            }
        }
        timing.plan = begin.elapsed().as_nanos() as u64;
        #[cfg(unix)]
        {
            let output = UnixOutput {
                address: output.as_mut_ptr() as usize,
                len: output.len(),
            };
            if let Some((active_lanes, chunk)) = lane_fanout(self.reads.len(), self.lanes.len()) {
                let fragments = &self.fragments;
                let stats = &self.stats;
                std::thread::scope(|scope| {
                    let (local, helpers) = self.lanes[..active_lanes].split_first_mut().unwrap();
                    let mut jobs = self.reads.chunks(chunk);
                    let first = jobs.next().unwrap();
                    let mut joins = Vec::with_capacity(helpers.len());
                    for (index, (lane, reads)) in helpers.iter_mut().zip(jobs).enumerate() {
                        joins.push(
                            std::thread::Builder::new()
                                .name(format!("flare-table-io-{}", index + 1))
                                .spawn_scoped(scope, move || {
                                    lane.gather(reads, fragments, output, stats)
                                })
                                .map_err(|e| format!("start embedding read worker: {e}"))?,
                        );
                    }
                    let mut result = local.gather(first, fragments, output, stats);
                    for worker in joins {
                        let next = worker
                            .join()
                            .unwrap_or_else(|_| Err("embedding read worker panicked".into()));
                        if result.is_ok() {
                            result = next;
                        }
                    }
                    result
                })?;
            } else {
                self.lanes[0].gather(&self.reads, &self.fragments, output, &self.stats)?;
            }
        }
        #[cfg(windows)]
        self.windows
            .gather(&self.reads, &self.fragments, output, &self.stats)?;

        Ok(())
    }
}

#[inline]
fn prefetch_read(ptr: *const u8) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{ptr}]",
            ptr = in(reg) ptr,
            options(nostack, readonly, preserves_flags)
        );
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = ptr;
}

/// Locate the exclusive end of the contiguous run in `requests[begin..]` whose row ID
/// equals `id` (requires `requests` sorted by row ID and `requests[begin].0 == id`).
///
/// Uses a 2-step L1-local probe followed by exponential galloping search (`2, 4, 8, ...`)
/// into a bounded `partition_point`, taking `O(1)` for unique/pair runs and `O(log run_len)`
/// L1-local steps for long duplicate runs instead of `O(log remaining)`.
#[inline]
fn sorted_run_end(requests: &[(i64, usize)], begin: usize, id: i64) -> usize {
    let len = requests.len();
    let mut lo = begin + 1;
    if lo >= len || requests[lo].0 != id {
        return lo;
    }
    lo += 1;
    if lo >= len || requests[lo].0 != id {
        return lo;
    }
    let mut step = 2usize;
    loop {
        let probe = lo.saturating_add(step);
        if probe >= len {
            return lo + requests[lo..len].partition_point(|&(next, _)| next == id);
        }
        if requests[probe].0 != id {
            return lo + requests[lo..probe].partition_point(|&(next, _)| next == id);
        }
        lo = probe + 1;
        step <<= 1;
    }
}

/// Per-table row-cache sizing plan selected for one delivery group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TableCachePlan {
    /// No row cache (RAM, auto-mapped, or `--embedding-table-cache-size 0`).
    Disabled,
    /// Single delivery group owns this table: private zero-lock [`RowCache`] with `total_budget`
    /// covering both workspace and payload bytes.
    Private { total_budget: usize },
    /// Multiple delivery groups share this exact [`Planes`]: one [`SharedRowCache`] with
    /// `shared_payload_budget` allocated once in [`ResidentPlanes`], plus each group's own
    /// bounded miss workspace (already deducted across all sharing groups).
    Shared { shared_payload_budget: usize },
}

impl TableCachePlan {
    pub(super) fn is_enabled(self) -> bool {
        !matches!(self, Self::Disabled)
    }
}

enum CacheBackend {
    Private(RowCache),
    Shared(Arc<SharedRowCache>),
}

impl CacheBackend {
    #[cfg(test)]
    fn truncate_payload_for_test(&mut self) {
        match self {
            Self::Private(cache) => cache.truncate_payload_for_test(),
            Self::Shared(cache) => cache.truncate_payload_for_test(),
        }
    }
}

/// Bounded per-rank gather/miss scratch workspace for [`CachedReader`].
///
/// Factored out of `DiskReader` so both production direct-I/O paths and pure-CPU multi-rank
/// unit tests execute the exact same shared-cache probe, publish-before-wait, fallback,
/// deferred-commit, and advisory-warm logic.
struct CachedScratch {
    requests: Vec<(i64, usize)>,
    miss_ids: Vec<i64>,
    miss_groups: Vec<(usize, usize)>,
    hit_groups: Vec<(usize, usize, usize)>,
    bucketed_runs: Vec<(i64, usize, usize)>,
    coalesced_waits: Vec<(i64, usize, usize, Arc<InflightRow>)>,
    miss_output: Vec<u8>,
    wait_row_buf: Vec<u8>,
    pending_commit: Option<[usize; 2]>,
    max_rows: usize,
}

/// Workspace bytes reserved per delivery group for one [`CachedReader`] using a
/// [`SharedRowCache`]. Deducted once per sharing group from the table's total host budget
/// before sizing the shared payload pool so aggregate host memory stays within budget.
pub(crate) fn cached_reader_shared_workspace_bytes(max_rows: usize, row_bytes: usize) -> Result<usize> {
    if max_rows == 0 {
        return Err("embedding row cache requires a nonzero gather capacity".into());
    }
    max_rows
        .checked_mul(
            size_of::<(i64, usize)>()
                + size_of::<i64>()
                + size_of::<(usize, usize)>()
                + size_of::<(i64, usize, usize)>()
                + size_of::<(i64, usize, usize, Arc<InflightRow>)>()
                + row_bytes,
        )
        .and_then(|n| n.checked_add(row_bytes))
        .and_then(|n| n.checked_add(size_of::<CachedReader>()))
        .ok_or_else(|| "embedding row cache workspace size overflow".into())
}

fn allocated_workspace_vec<T: Copy>(len: usize, value: T) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|e| format!("embedding row cache workspace: {e}"))?;
    data.resize(len, value);
    // Touch the entire workspace before KV sizing, including vectors
    // whose length is cleared after allocation.
    for index in (0..len).step_by((4096 / size_of::<T>()).max(1)) {
        unsafe { data.as_mut_ptr().add(index).write_volatile(data[index]) };
    }
    Ok(data)
}

impl CachedScratch {
    fn new_private(max_rows: usize, row_bytes: usize) -> Result<(Self, usize)> {
        if max_rows == 0 {
            return Err("embedding row cache requires a nonzero gather capacity".into());
        }
        let workspace = max_rows
            .checked_mul(
                size_of::<(i64, usize)>()
                    + size_of::<i64>()
                    + size_of::<(usize, usize)>()
                    + size_of::<(usize, usize, usize)>()
                    + row_bytes,
            )
            .and_then(|n| n.checked_add(size_of::<CachedReader>()))
            .ok_or("embedding row cache workspace size overflow")?;
        let mut requests = allocated_workspace_vec(max_rows, (0i64, 0usize))?;
        let mut miss_ids = allocated_workspace_vec(max_rows, 0i64)?;
        let mut miss_groups = allocated_workspace_vec(max_rows, (0usize, 0usize))?;
        let mut hit_groups = allocated_workspace_vec(max_rows, (0usize, 0usize, 0usize))?;
        requests.clear();
        miss_ids.clear();
        miss_groups.clear();
        hit_groups.clear();
        let miss_output = allocated_workspace_vec(max_rows * row_bytes, 0u8)?;
        Ok((
            Self {
                requests,
                miss_ids,
                miss_groups,
                hit_groups,
                bucketed_runs: Vec::new(),
                coalesced_waits: Vec::new(),
                miss_output,
                wait_row_buf: Vec::new(),
                pending_commit: None,
                max_rows,
            },
            workspace,
        ))
    }

    fn new_shared(max_rows: usize, row_bytes: usize) -> Result<(Self, usize)> {
        let workspace = cached_reader_shared_workspace_bytes(max_rows, row_bytes)?;
        let mut requests = allocated_workspace_vec(max_rows, (0i64, 0usize))?;
        let mut miss_ids = allocated_workspace_vec(max_rows, 0i64)?;
        let mut miss_groups = allocated_workspace_vec(max_rows, (0usize, 0usize))?;
        let mut bucketed_runs = allocated_workspace_vec(max_rows, (0i64, 0usize, 0usize))?;
        requests.clear();
        miss_ids.clear();
        miss_groups.clear();
        bucketed_runs.clear();
        let mut coalesced_waits = Vec::new();
        coalesced_waits
            .try_reserve_exact(max_rows)
            .map_err(|e| format!("embedding row cache workspace: {e}"))?;
        let miss_output = allocated_workspace_vec(max_rows * row_bytes, 0u8)?;
        let wait_row_buf = allocated_workspace_vec(row_bytes, 0u8)?;
        Ok((
            Self {
                requests,
                miss_ids,
                miss_groups,
                hit_groups: Vec::new(),
                bucketed_runs,
                coalesced_waits,
                miss_output,
                wait_row_buf,
                pending_commit: None,
                max_rows,
            },
            workspace,
        ))
    }

    fn clear_pending_commit(&mut self) {
        self.pending_commit = None;
        self.miss_ids.clear();
    }

    fn gather_shared_with_fetch(
        &mut self,
        shared: &SharedRowCache,
        stats: &Stats,
        planes: &Planes,
        ids: &[i64],
        output: &mut [u8],
        fetch: impl FnMut(&[i64], &mut [u8]) -> Result<()>,
    ) -> Result<bool> {
        self.gather_shared_with_fetch_timeout(
            shared,
            stats,
            planes,
            ids,
            output,
            INFLIGHT_WAIT_TIMEOUT,
            fetch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gather_shared_with_fetch_timeout(
        &mut self,
        shared: &SharedRowCache,
        stats: &Stats,
        planes: &Planes,
        ids: &[i64],
        output: &mut [u8],
        wait_timeout: Duration,
        mut fetch: impl FnMut(&[i64], &mut [u8]) -> Result<()>,
    ) -> Result<bool> {
        self.clear_pending_commit();
        if ids.len() > self.max_rows {
            return Err("embedding gather exceeds the row cache workspace capacity".into());
        }
        let weights = planes.weights.row_bytes;
        let scales = planes.scale_row_bytes();
        let row_bytes = weights + scales;
        let scale_base = ids.len() * weights;
        self.requests.clear();
        for (row, &id) in ids.iter().enumerate() {
            if id < 0 {
                output[row * weights..(row + 1) * weights].fill(0);
                if scales > 0 {
                    output[scale_base + row * scales..scale_base + (row + 1) * scales].fill(0);
                }
            } else {
                self.requests.push((id, row));
            }
        }
        self.requests.sort_unstable_by_key(|&(id, _)| id);

        let (hits, owned_guard) = shared.probe_and_claim_batch(
            &self.requests,
            output,
            weights,
            scales,
            scale_base,
            &mut self.bucketed_runs,
            &mut self.miss_ids,
            &mut self.miss_groups,
            &mut self.coalesced_waits,
        );
        let owned_count = self.miss_ids.len();
        let coalesced_count = self.coalesced_waits.len();
        stats.hits.fetch_add(hits, Ordering::Relaxed);
        stats
            .misses
            .fetch_add((owned_count + coalesced_count) as u64, Ordering::Relaxed);

        // Step A (strict publish-before-wait): fetch and publish all misses owned by this rank
        // before waiting on any sibling rank's in-flight misses so cyclic wait deadlocks cannot
        // occur when concurrent batches overlap on multiple row IDs.
        if owned_count > 0 {
            if let Err(error) = fetch(&self.miss_ids, &mut self.miss_output[..owned_count * row_bytes])
            {
                drop(owned_guard);
                self.coalesced_waits.clear();
                self.clear_pending_commit();
                return Err(error);
            }
            for (index, &(begin, end)) in self.miss_groups.iter().enumerate() {
                let w = &self.miss_output[index * weights..(index + 1) * weights];
                let s = &self.miss_output[owned_count * weights + index * scales
                    ..owned_count * weights + (index + 1) * scales];
                for &(_, row) in &self.requests[begin..end] {
                    output[row * weights..(row + 1) * weights].copy_from_slice(w);
                    if scales > 0 {
                        output[scale_base + row * scales..scale_base + (row + 1) * scales]
                            .copy_from_slice(s);
                    }
                }
            }
            owned_guard.publish_all(&self.miss_output, owned_count, weights, scales);
        } else {
            drop(owned_guard);
        }

        // Step B: wait on coalesced misses owned by sibling ranks. If an owner failed, panicked,
        // or timed out, fall back to fetching those rows directly through our own `fetch`,
        // reusing the pre-reserved tail of `miss_ids`, `miss_groups`, and `miss_output` so no
        // transient heap allocation exceeds `cached_reader_shared_workspace_bytes`.
        if !self.coalesced_waits.is_empty() {
            for (id, begin, end, inflight) in self.coalesced_waits.drain(..) {
                match inflight.wait_copy_timeout(&mut self.wait_row_buf[..row_bytes], wait_timeout)
                {
                    WaitCopyOutcome::Ready => {
                        let w = &self.wait_row_buf[..weights];
                        let s = &self.wait_row_buf[weights..row_bytes];
                        for &(_, row) in &self.requests[begin..end] {
                            output[row * weights..(row + 1) * weights].copy_from_slice(w);
                            if scales > 0 {
                                output[scale_base + row * scales..scale_base + (row + 1) * scales]
                                    .copy_from_slice(s);
                            }
                        }
                    }
                    WaitCopyOutcome::Failed => {
                        self.miss_ids.push(id);
                        self.miss_groups.push((begin, end));
                    }
                    WaitCopyOutcome::TimedOut => {
                        stats.coalesced_wait_timeouts.fetch_add(1, Ordering::Relaxed);
                        self.miss_ids.push(id);
                        self.miss_groups.push((begin, end));
                    }
                }
            }
            let fb_count = self.miss_ids.len() - owned_count;
            if fb_count > 0 {
                let fb_start = owned_count * row_bytes;
                let fb_end = (owned_count + fb_count) * row_bytes;
                let fb_ids = &self.miss_ids[owned_count..];
                let fb_out = &mut self.miss_output[fb_start..fb_end];
                if let Err(error) = fetch(fb_ids, fb_out) {
                    self.miss_groups.truncate(owned_count);
                    self.clear_pending_commit();
                    return Err(error);
                }
                for (index, &(begin, end)) in self.miss_groups[owned_count..].iter().enumerate() {
                    let w = &fb_out[index * weights..(index + 1) * weights];
                    let s = &fb_out[fb_count * weights + index * scales
                        ..fb_count * weights + (index + 1) * scales];
                    for &(_, row) in &self.requests[begin..end] {
                        output[row * weights..(row + 1) * weights].copy_from_slice(w);
                        if scales > 0 {
                            output[scale_base + row * scales..scale_base + (row + 1) * scales]
                                .copy_from_slice(s);
                        }
                    }
                }
                let (added, evicted) = shared.commit_batch(fb_ids, fb_out, weights, scales);
                stats.resident_rows.fetch_add(added, Ordering::Relaxed);
                stats.evictions.fetch_add(evicted, Ordering::Relaxed);
                self.miss_ids.truncate(owned_count);
                self.miss_groups.truncate(owned_count);
            }
        }

        if owned_count > 0 {
            self.pending_commit = Some([weights, scales]);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn commit_shared_misses(&mut self, shared: &SharedRowCache, stats: &Stats) {
        let Some([weights, scales]) = self.pending_commit.take() else {
            self.miss_ids.clear();
            return;
        };
        let count = self.miss_ids.len();
        if count == 0 {
            return;
        }
        let (added, evicted) = shared.commit_batch(&self.miss_ids, &self.miss_output, weights, scales);
        self.miss_ids.clear();
        stats.resident_rows.fetch_add(added, Ordering::Relaxed);
        stats.evictions.fetch_add(evicted, Ordering::Relaxed);
    }

    fn warm_shared_with_fetch(
        &mut self,
        shared: &SharedRowCache,
        stats: &Stats,
        planes: &Planes,
        ids: &[i64],
        mut fetch: impl FnMut(&[i64], &mut [u8]) -> Result<()>,
    ) -> Result<usize> {
        self.clear_pending_commit();
        let weights = planes.weights.row_bytes;
        let scales = planes.scale_row_bytes();
        let limit = planes.weights.nbytes / weights;
        let mut total_loaded = 0usize;
        let mut candidates: Vec<i64> = Vec::new();
        for chunk in ids.chunks(self.max_rows) {
            candidates.clear();
            for &id in chunk {
                if id >= 0 && (id as usize) < limit {
                    candidates.push(id);
                }
            }
            if candidates.is_empty() {
                continue;
            }
            candidates.sort_unstable();
            candidates.dedup();
            let guard = shared.claim_warm_batch(&candidates, &mut self.miss_ids);
            if self.miss_ids.is_empty() {
                drop(guard);
                continue;
            }
            let count = self.miss_ids.len();
            if let Err(error) = fetch(
                &self.miss_ids,
                &mut self.miss_output[..count * (weights + scales)],
            ) {
                drop(guard);
                self.miss_ids.clear();
                return Err(error);
            }
            let (added, evicted) =
                guard.publish_and_insert_advisory(&self.miss_output, count, weights, scales);
            self.miss_ids.clear();
            stats.resident_rows.fetch_add(added, Ordering::Relaxed);
            stats.evictions.fetch_add(evicted, Ordering::Relaxed);
            stats
                .prefetch_rows_loaded
                .fetch_add(count as u64, Ordering::Relaxed);
            total_loaded += count;
        }
        Ok(total_loaded)
    }
}

struct CachedReader {
    disk: DiskReader,
    cache: CacheBackend,
    scratch: CachedScratch,
}

fn copy_cached_hits_slice(
    hits: &[(usize, usize, usize)],
    requests: &[(i64, usize)],
    output_base: usize,
    scale_base: usize,
    weights: usize,
    scales: usize,
) {
    let row_bytes = weights + scales;
    for (index, &(source, begin, end)) in hits.iter().enumerate() {
        if let Some(&(next_source, _, _)) = hits.get(index + PREFETCH_DISTANCE) {
            prefetch_row_lines(next_source as *const u8, row_bytes);
        }
        // SAFETY: `source` addresses one immutable cached row of `weights + scales`
        // bytes while no thread mutates `RowCache`.
        let row = unsafe { std::slice::from_raw_parts(source as *const u8, row_bytes) };
        for &(_, target) in &requests[begin..end] {
            // SAFETY: Request groups partition `requests` by unique row ID, so each
            // `target` output row is written by at most one thread.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    row.as_ptr(),
                    (output_base + target * weights) as *mut u8,
                    weights,
                );
                if scales > 0 {
                    std::ptr::copy_nonoverlapping(
                        row.as_ptr().add(weights),
                        (output_base + scale_base + target * scales) as *mut u8,
                        scales,
                    );
                }
            }
        }
    }
}

fn copy_cached_hits(
    pool: &GatherPool,
    hits: &[(usize, usize, usize)],
    requests: &[(i64, usize)],
    output: &mut [u8],
    weights: usize,
    scales: usize,
    total_rows: usize,
) {
    let scale_base = total_rows * weights;
    let output_base = output.as_mut_ptr() as usize;
    if hits.len() < PARALLEL_GATHER_MIN_ROWS {
        copy_cached_hits_slice(hits, requests, output_base, scale_base, weights, scales);
        return;
    }
    pool.parallel_for(hits.len(), GATHER_POOL_MIN_CHUNK_ROWS, |start, end| {
        copy_cached_hits_slice(
            &hits[start..end],
            requests,
            output_base,
            scale_base,
            weights,
            scales,
        );
    });
}

impl CachedReader {
    fn new(disk: DiskReader, planes: &Planes, budget: usize, max_rows: usize) -> Result<Self> {
        let row_bytes = planes.row_bytes();
        let (scratch, workspace) = CachedScratch::new_private(max_rows, row_bytes)?;
        let payload_budget = budget
            .checked_sub(workspace)
            .ok_or("embedding row cache budget cannot hold its bounded miss workspace")?;
        let cache = RowCache::new(
            payload_budget,
            planes.weights.nbytes / planes.weights.row_bytes,
            row_bytes,
        )?;
        let bytes = cache.bytes() + workspace;
        disk.stats
            .capacity_rows
            .fetch_add(cache.capacity() as u64, Ordering::Relaxed);
        disk.stats
            .cache_bytes
            .fetch_add(bytes as u64, Ordering::Relaxed);
        Ok(Self {
            disk,
            cache: CacheBackend::Private(cache),
            scratch,
        })
    }

    fn new_shared(
        disk: DiskReader,
        planes: &Planes,
        shared_payload_budget: usize,
        max_rows: usize,
        shared_planes: &ResidentPlanes,
    ) -> Result<Self> {
        let row_bytes = planes.row_bytes();
        let (scratch, workspace) = CachedScratch::new_shared(max_rows, row_bytes)?;
        let (shared_cache, fresh) = shared_planes.get_or_create_row_cache(
            planes,
            shared_payload_budget,
            planes.weights.nbytes / planes.weights.row_bytes,
            row_bytes,
        )?;
        if fresh {
            disk.stats
                .capacity_rows
                .fetch_add(shared_cache.capacity() as u64, Ordering::Relaxed);
            disk.stats.cache_bytes.fetch_add(
                (shared_cache.bytes() + workspace) as u64,
                Ordering::Relaxed,
            );
        } else {
            disk.stats
                .cache_bytes
                .fetch_add(workspace as u64, Ordering::Relaxed);
        }
        Ok(Self {
            disk,
            cache: CacheBackend::Shared(shared_cache),
            scratch,
        })
    }

    fn clear_pending_commit(&mut self) {
        self.scratch.clear_pending_commit();
    }

    /// Populate `output` from cached hits and direct-I/O misses without inserting
    /// misses into the row cache yet. Returns `true` when [`Self::commit_misses`]
    /// must insert the fetched misses after the caller signals the consumer.
    fn gather_into_output(
        &mut self,
        pool: &GatherPool,
        planes: &Planes,
        ids: &[i64],
        output: &mut [u8],
    ) -> Result<bool> {
        let cache = match &mut self.cache {
            CacheBackend::Shared(shared) => {
                let disk = &mut self.disk;
                let stats = Arc::clone(&disk.stats);
                return self.scratch.gather_shared_with_fetch(
                    shared,
                    &stats,
                    planes,
                    ids,
                    output,
                    |miss_ids, out| disk.gather(pool, planes, miss_ids, out),
                );
            }
            CacheBackend::Private(cache) => cache,
        };
        let scratch = &mut self.scratch;
        scratch.clear_pending_commit();
        if ids.len() > scratch.max_rows {
            return Err("embedding gather exceeds the row cache workspace capacity".into());
        }
        let weights = planes.weights.row_bytes;
        let scales = planes.scale_row_bytes();
        let scale_base = ids.len() * weights;
        scratch.requests.clear();
        scratch.miss_groups.clear();
        scratch.hit_groups.clear();
        for (row, &id) in ids.iter().enumerate() {
            if id < 0 {
                output[row * weights..(row + 1) * weights].fill(0);
                if scales > 0 {
                    output[scale_base + row * scales..scale_base + (row + 1) * scales].fill(0);
                }
            } else {
                scratch.requests.push((id, row));
            }
        }
        scratch.requests.sort_unstable_by_key(|&(id, _)| id);
        let mut begin = 0;
        let mut hits = 0;
        while begin < scratch.requests.len() {
            let id = scratch.requests[begin].0;
            let end = sorted_run_end(&scratch.requests, begin, id);
            if let Some(payload) = cache.get(id) {
                hits += 1;
                scratch
                    .hit_groups
                    .push((payload.as_ptr() as usize, begin, end));
            } else {
                scratch.miss_ids.push(id);
                scratch.miss_groups.push((begin, end));
            }
            begin = end;
        }
        copy_cached_hits(
            pool,
            &scratch.hit_groups,
            &scratch.requests,
            output,
            weights,
            scales,
            ids.len(),
        );
        self.disk.stats.hits.fetch_add(hits, Ordering::Relaxed);
        self.disk
            .stats
            .misses
            .fetch_add(scratch.miss_ids.len() as u64, Ordering::Relaxed);
        if scratch.miss_ids.is_empty() {
            return Ok(false);
        }
        let count = scratch.miss_ids.len();
        if let Err(error) = self.disk.gather(
            pool,
            planes,
            &scratch.miss_ids,
            &mut scratch.miss_output[..count * (weights + scales)],
        ) {
            scratch.clear_pending_commit();
            return Err(error);
        }
        for (index, &(begin, end)) in scratch.miss_groups.iter().enumerate() {
            let w = &scratch.miss_output[index * weights..(index + 1) * weights];
            let s = &scratch.miss_output
                [count * weights + index * scales..count * weights + (index + 1) * scales];
            for &(_, row) in &scratch.requests[begin..end] {
                output[row * weights..(row + 1) * weights].copy_from_slice(w);
                if scales > 0 {
                    output[scale_base + row * scales..scale_base + (row + 1) * scales]
                        .copy_from_slice(s);
                }
            }
        }
        scratch.pending_commit = Some([weights, scales]);
        Ok(true)
    }

    /// Insert misses fetched by the preceding successful [`Self::gather_into_output`]
    /// into the row cache after the staging frame has been signaled.
    fn commit_misses(&mut self) {
        let cache = match &mut self.cache {
            CacheBackend::Shared(shared) => {
                self.scratch.commit_shared_misses(shared, &self.disk.stats);
                return;
            }
            CacheBackend::Private(cache) => cache,
        };
        let scratch = &mut self.scratch;
        let Some([weights, scales]) = scratch.pending_commit.take() else {
            scratch.miss_ids.clear();
            return;
        };
        let count = scratch.miss_ids.len();
        if count == 0 {
            return;
        }
        let mut added = 0u64;
        let mut evicted = 0u64;
        for (index, &id) in scratch.miss_ids.iter().enumerate() {
            let w = &scratch.miss_output[index * weights..(index + 1) * weights];
            let s = &scratch.miss_output
                [count * weights + index * scales..count * weights + (index + 1) * scales];
            // Only complete successful disk gathers enter the immutable cache.
            let inserted = cache.insert(id, w, s);
            added += u64::from(inserted.added);
            evicted += u64::from(inserted.evicted);
        }
        scratch.miss_ids.clear();
        self.disk
            .stats
            .resident_rows
            .fetch_add(added, Ordering::Relaxed);
        self.disk
            .stats
            .evictions
            .fetch_add(evicted, Ordering::Relaxed);
    }

    fn warm(&mut self, pool: &GatherPool, planes: &Planes, ids: &[i64]) -> Result<usize> {
        let cache = match &mut self.cache {
            CacheBackend::Shared(shared) => {
                let disk = &mut self.disk;
                let stats = Arc::clone(&disk.stats);
                return self.scratch.warm_shared_with_fetch(
                    shared,
                    &stats,
                    planes,
                    ids,
                    |miss_ids, out| disk.gather(pool, planes, miss_ids, out),
                );
            }
            CacheBackend::Private(cache) => cache,
        };
        let scratch = &mut self.scratch;
        scratch.clear_pending_commit();
        let weights = planes.weights.row_bytes;
        let scales = planes.scale_row_bytes();
        let limit = planes.weights.nbytes / weights;
        let mut total_loaded = 0usize;
        for chunk in ids.chunks(scratch.max_rows) {
            scratch.miss_ids.clear();
            for &id in chunk {
                if id >= 0 && (id as usize) < limit {
                    scratch.miss_ids.push(id);
                }
            }
            if scratch.miss_ids.is_empty() {
                continue;
            }
            scratch.miss_ids.sort_unstable();
            scratch.miss_ids.dedup();
            let mut misses = 0usize;
            for index in 0..scratch.miss_ids.len() {
                let id = scratch.miss_ids[index];
                if !cache.pin_if_present(id) {
                    scratch.miss_ids[misses] = id;
                    misses += 1;
                }
            }
            scratch.miss_ids.truncate(misses);
            if scratch.miss_ids.is_empty() {
                continue;
            }
            let count = scratch.miss_ids.len();
            if let Err(error) = self.disk.gather(
                pool,
                planes,
                &scratch.miss_ids,
                &mut scratch.miss_output[..count * (weights + scales)],
            ) {
                scratch.miss_ids.clear();
                return Err(error);
            }
            let mut added = 0u64;
            let mut evicted = 0u64;
            for (index, &id) in scratch.miss_ids.iter().enumerate() {
                let w = &scratch.miss_output[index * weights..(index + 1) * weights];
                let s = &scratch.miss_output
                    [count * weights + index * scales..count * weights + (index + 1) * scales];
                let inserted = cache.insert_advisory(id, w, s);
                added += u64::from(inserted.added);
                evicted += u64::from(inserted.evicted);
            }
            scratch.miss_ids.clear();
            self.disk
                .stats
                .resident_rows
                .fetch_add(added, Ordering::Relaxed);
            self.disk
                .stats
                .evictions
                .fetch_add(evicted, Ordering::Relaxed);
            self.disk
                .stats
                .prefetch_rows_loaded
                .fetch_add(count as u64, Ordering::Relaxed);
            total_loaded += count;
        }
        Ok(total_loaded)
    }
}

enum Data {
    Disk(DiskReader),
    Ram(Arc<Resident>, Option<Arc<Resident>>),
    #[cfg(target_os = "linux")]
    Mapped(Arc<MappedPlane>, Option<Arc<Resident>>),
    Cached(Box<CachedReader>),
}

#[inline]
fn prefetch_row_lines(ptr: *const u8, row_bytes: usize) {
    let limit = row_bytes.min(256);
    let mut off = 0usize;
    while off < limit {
        // SAFETY: Caller verified `ptr..ptr + row_bytes` lies within the mapped plane.
        prefetch_read(unsafe { ptr.add(off) });
        off += 64;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn stream_copy_row_avx2(src: *const u8, dst: *mut u8, row_bytes: usize) {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_stream_si256};
    let mut off = 0usize;
    while off < row_bytes {
        let v = unsafe { _mm256_loadu_si256(src.add(off).cast::<__m256i>()) };
        unsafe { _mm256_stream_si256(dst.add(off).cast::<__m256i>(), v) };
        off += 32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn stream_zero_row_avx2(dst: *mut u8, row_bytes: usize) {
    use std::arch::x86_64::{__m256i, _mm256_setzero_si256, _mm256_stream_si256};
    let zero = _mm256_setzero_si256();
    let mut off = 0usize;
    while off < row_bytes {
        unsafe { _mm256_stream_si256(dst.add(off).cast::<__m256i>(), zero) };
        off += 32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gather_bytes_slice_avx2(data: &[u8], row_bytes: usize, ids: &[i64], output: &mut [u8]) {
    let base = data.as_ptr();
    let out_base = output.as_mut_ptr();
    for (row, &id) in ids.iter().enumerate() {
        if let Some(&next_id) = ids.get(row + PREFETCH_DISTANCE)
            && next_id >= 0
        {
            prefetch_row_lines(unsafe { base.add(next_id as usize * row_bytes) }, row_bytes);
        }
        let dst = unsafe { out_base.add(row * row_bytes) };
        if id < 0 {
            unsafe { stream_zero_row_avx2(dst, row_bytes) };
        } else {
            let src = unsafe { base.add(id as usize * row_bytes) };
            unsafe { stream_copy_row_avx2(src, dst, row_bytes) };
        }
    }
    std::arch::x86_64::_mm_sfence();
}

fn gather_resident_slice(data: &[u8], row_bytes: usize, ids: &[i64], output: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if row_bytes >= 32
        && row_bytes.is_multiple_of(32)
        && (output.as_ptr() as usize).is_multiple_of(32)
        && std::is_x86_feature_detected!("avx2")
    {
        // SAFETY: `avx2` feature checked, `output` and `row_bytes` are 32-byte aligned,
        // and all `ids` were validated in-bounds before entering gather.
        unsafe { gather_bytes_slice_avx2(data, row_bytes, ids, output) };
        return;
    }
    let base = data.as_ptr();
    for (row, &id) in ids.iter().enumerate() {
        if let Some(&next_id) = ids.get(row + PREFETCH_DISTANCE) {
            if next_id >= 0 {
                // SAFETY: Every nonnegative ID in `ids` was validated against the plane extent.
                prefetch_row_lines(unsafe { base.add(next_id as usize * row_bytes) }, row_bytes);
            }
        }
        let target = &mut output[row * row_bytes..(row + 1) * row_bytes];
        if id < 0 {
            target.fill(0);
        } else {
            let start = id as usize * row_bytes;
            target.copy_from_slice(&data[start..start + row_bytes]);
        }
    }
}

fn gather_scales_slice(data: &[u8], row_bytes: usize, ids: &[i64], output: &mut [u8]) {
    if row_bytes == 8 {
        let base = data.as_ptr();
        let out_base = output.as_mut_ptr();
        for (row, &id) in ids.iter().enumerate() {
            if let Some(&next_id) = ids.get(row + PREFETCH_DISTANCE)
                && next_id >= 0
            {
                prefetch_read(unsafe { base.add(next_id as usize * 8) });
            }
            let val = if id < 0 {
                0u64
            } else {
                // SAFETY: `id` was validated against the scale plane row count.
                unsafe { (base.add(id as usize * 8) as *const u64).read_unaligned() }
            };
            // SAFETY: `output.len() == ids.len() * 8`.
            unsafe { (out_base.add(row * 8) as *mut u64).write_unaligned(val) };
        }
        return;
    }
    gather_resident_slice(data, row_bytes, ids, output);
}

fn gather_resident_scales(
    pool: &GatherPool,
    data: &Resident,
    row_bytes: usize,
    ids: &[i64],
    output: &mut [u8],
) {
    let bytes = data.bytes();
    let needed = ids
        .len()
        .checked_mul(row_bytes)
        .expect("resident scale output byte length overflow");
    assert!(
        output.len() >= needed,
        "resident scale output slice too short: {} < {needed}",
        output.len()
    );
    let active_output = &mut output[..needed];
    if needed < PARALLEL_RESIDENT_SCALE_MIN_BYTES {
        gather_scales_slice(bytes, row_bytes, ids, active_output);
        return;
    }
    let out_addr = active_output.as_mut_ptr() as usize;
    pool.parallel_for(ids.len(), GATHER_POOL_MIN_CHUNK_ROWS, |start, end| {
        let count = end - start;
        let id_chunk = &ids[start..end];
        // SAFETY:
        // 1. `pool.parallel_for` partitions `0..ids.len()` into strictly disjoint `[start..end)`
        //    ranges, so `[start * row_bytes .. end * row_bytes)` lies inside `active_output`
        //    (`len == needed`) and never aliases another worker's slice.
        // 2. When `row_bytes != 8`, `gather_scales_slice` delegates to `gather_resident_slice`,
        //    which verifies `row_bytes >= 32 && row_bytes.is_multiple_of(32)` and
        //    `(out_chunk.as_ptr() as usize).is_multiple_of(32)` dynamically per chunk before
        //    entering `gather_bytes_slice_avx2` (`_mm256_stream_si256` requires 32-byte aligned
        //    destinations); whenever `row_bytes` is a multiple of 32, `start * row_bytes`
        //    preserves 32-byte alignment of `out_addr`, and any unaligned base/stride falls back
        //    to scalar copies.
        let out_chunk = unsafe {
            std::slice::from_raw_parts_mut(
                (out_addr + start * row_bytes) as *mut u8,
                count * row_bytes,
            )
        };
        gather_scales_slice(bytes, row_bytes, id_chunk, out_chunk);
    });
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn gather_mapped_segments_slice_avx2(plane: &MappedPlane, ids: &[i64], output: &mut [u8]) {
    let row_bytes = plane.row_bytes;
    let out_base = output.as_mut_ptr();
    for (row, &id) in ids.iter().enumerate() {
        if let Some(&next_id) = ids.get(row + PREFETCH_DISTANCE)
            && next_id >= 0
        {
            prefetch_row_lines(plane.row_ptr(next_id as usize), row_bytes);
        }
        let dst = unsafe { out_base.add(row * row_bytes) };
        if id < 0 {
            unsafe { stream_zero_row_avx2(dst, row_bytes) };
        } else {
            let src = plane.row_ptr(id as usize);
            unsafe { stream_copy_row_avx2(src, dst, row_bytes) };
        }
    }
    std::arch::x86_64::_mm_sfence();
}

#[cfg(target_os = "linux")]
fn gather_mapped_segments_slice(plane: &MappedPlane, ids: &[i64], output: &mut [u8]) {
    let row_bytes = plane.row_bytes;
    #[cfg(target_arch = "x86_64")]
    if row_bytes >= 32
        && row_bytes.is_multiple_of(32)
        && (output.as_ptr() as usize).is_multiple_of(32)
        && std::is_x86_feature_detected!("avx2")
    {
        // SAFETY: `avx2` feature checked, `output` and `row_bytes` are 32-byte aligned,
        // and all `ids` were validated in-bounds against `plane.total_rows` before gather.
        unsafe { gather_mapped_segments_slice_avx2(plane, ids, output) };
        return;
    }
    for (row, &id) in ids.iter().enumerate() {
        if let Some(&next_id) = ids.get(row + PREFETCH_DISTANCE)
            && next_id >= 0
        {
            prefetch_row_lines(plane.row_ptr(next_id as usize), row_bytes);
        }
        let target = &mut output[row * row_bytes..(row + 1) * row_bytes];
        if id < 0 {
            target.fill(0);
        } else {
            let src = plane.row_ptr(id as usize);
            // SAFETY: `src..src + row_bytes` lies within a mapped read-only segment.
            let slice = unsafe { std::slice::from_raw_parts(src, row_bytes) };
            target.copy_from_slice(slice);
        }
    }
}

fn gather_resident_fused(
    pool: &GatherPool,
    weights: &Resident,
    weight_row: usize,
    scales: Option<(&Resident, usize)>,
    ids: &[i64],
    output: &mut [u8],
) {
    let weight_bytes = weights.bytes();
    let scale_bytes = scales.map(|(s, r)| (s.bytes(), r));
    let scale_base = ids.len() * weight_row;
    let out_addr = output.as_mut_ptr() as usize;
    pool.parallel_for(ids.len(), GATHER_POOL_MIN_CHUNK_ROWS, |start, end| {
        let count = end - start;
        let id_chunk = &ids[start..end];
        // SAFETY: Chunks `[start..end)` partition `0..ids.len()` disjointly.
        let w_out = unsafe {
            std::slice::from_raw_parts_mut(
                (out_addr + start * weight_row) as *mut u8,
                count * weight_row,
            )
        };
        gather_resident_slice(weight_bytes, weight_row, id_chunk, w_out);
        if let Some((s_bytes, s_row)) = scale_bytes {
            let s_out = unsafe {
                std::slice::from_raw_parts_mut(
                    (out_addr + scale_base + start * s_row) as *mut u8,
                    count * s_row,
                )
            };
            gather_scales_slice(s_bytes, s_row, id_chunk, s_out);
        }
    });
}

#[cfg(target_os = "linux")]
fn gather_mapped_fused(
    pool: &GatherPool,
    weights: &MappedPlane,
    scales: Option<(&Resident, usize)>,
    ids: &[i64],
    output: &mut [u8],
) {
    let weight_row = weights.row_bytes;
    let contiguous = weights.contiguous_bytes();
    let scale_bytes = scales.map(|(s, r)| (s.bytes(), r));
    let scale_base = ids.len() * weight_row;
    let out_addr = output.as_mut_ptr() as usize;
    pool.parallel_for(ids.len(), GATHER_POOL_MIN_CHUNK_ROWS, |start, end| {
        let count = end - start;
        let id_chunk = &ids[start..end];
        // SAFETY: Chunks `[start..end)` partition `0..ids.len()` disjointly.
        let w_out = unsafe {
            std::slice::from_raw_parts_mut(
                (out_addr + start * weight_row) as *mut u8,
                count * weight_row,
            )
        };
        if let Some(bytes) = contiguous {
            gather_resident_slice(bytes, weight_row, id_chunk, w_out);
        } else {
            gather_mapped_segments_slice(weights, id_chunk, w_out);
        }
        if let Some((s_bytes, s_row)) = scale_bytes {
            let s_out = unsafe {
                std::slice::from_raw_parts_mut(
                    (out_addr + scale_base + start * s_row) as *mut u8,
                    count * s_row,
                )
            };
            gather_scales_slice(s_bytes, s_row, id_chunk, s_out);
        }
    });
}

pub(crate) struct Reader {
    data: Data,
    stats: Arc<Stats>,
    gather_pool: Arc<GatherPool>,
}
impl Reader {
    #[cfg(test)]
    fn open(
        path: &Path,
        planes: &Planes,
        resident: bool,
        cache_bytes: usize,
        max_rows: usize,
        stats: Arc<Stats>,
    ) -> Result<Self> {
        Self::from_files(
            &[Arc::new(open_file(path)?)],
            planes,
            resident,
            cache_bytes,
            max_rows,
            stats,
            1,
            false,
        )
    }
    #[cfg(test)]
    pub fn from_files(
        files: &[Arc<File>],
        planes: &Planes,
        resident: bool,
        cache_bytes: usize,
        max_rows: usize,
        stats: Arc<Stats>,
        workers: usize,
        resident_scales: bool,
    ) -> Result<Self> {
        let shared_planes = ResidentPlanes::new();
        let cache_plan = if cache_bytes == 0 {
            TableCachePlan::Disabled
        } else {
            TableCachePlan::Private {
                total_budget: cache_bytes,
            }
        };
        Self::from_files_impl(
            files,
            planes,
            resident,
            false,
            cache_plan,
            max_rows,
            stats,
            workers,
            resident_scales,
            DEPTH,
            ThpAdvice::Default,
            None,
            &shared_planes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn from_files_sharing(
        files: &[Arc<File>],
        planes: &Planes,
        resident: bool,
        cache_bytes: usize,
        max_rows: usize,
        stats: Arc<Stats>,
        workers: usize,
        resident_scales: bool,
        thp: ThpAdvice,
        progress: Option<&Phase>,
        shared_planes: &ResidentPlanes,
    ) -> Result<Self> {
        Self::from_files_sharing_mapped(
            files,
            planes,
            resident,
            false,
            cache_bytes,
            max_rows,
            stats,
            workers,
            resident_scales,
            thp,
            progress,
            shared_planes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn from_files_sharing_mapped(
        files: &[Arc<File>],
        planes: &Planes,
        resident: bool,
        map_weights: bool,
        cache_bytes: usize,
        max_rows: usize,
        stats: Arc<Stats>,
        workers: usize,
        resident_scales: bool,
        thp: ThpAdvice,
        progress: Option<&Phase>,
        shared_planes: &ResidentPlanes,
    ) -> Result<Self> {
        let cache_plan = if cache_bytes == 0 {
            TableCachePlan::Disabled
        } else {
            TableCachePlan::Private {
                total_budget: cache_bytes,
            }
        };
        Self::from_files_sharing_planned(
            files,
            planes,
            resident,
            map_weights,
            cache_plan,
            max_rows,
            stats,
            workers,
            resident_scales,
            thp,
            progress,
            shared_planes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_files_sharing_planned(
        files: &[Arc<File>],
        planes: &Planes,
        resident: bool,
        map_weights: bool,
        cache_plan: TableCachePlan,
        max_rows: usize,
        stats: Arc<Stats>,
        workers: usize,
        resident_scales: bool,
        thp: ThpAdvice,
        progress: Option<&Phase>,
        shared_planes: &ResidentPlanes,
    ) -> Result<Self> {
        Self::from_files_impl(
            files,
            planes,
            resident,
            map_weights,
            cache_plan,
            max_rows,
            stats,
            workers,
            resident_scales,
            DEPTH,
            thp,
            progress,
            shared_planes,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_files_with_depth(
        files: &[Arc<File>],
        planes: &Planes,
        resident: bool,
        cache_bytes: usize,
        max_rows: usize,
        stats: Arc<Stats>,
        workers: usize,
        resident_scales: bool,
        total_depth: usize,
    ) -> Result<Self> {
        let shared_planes = ResidentPlanes::new();
        let cache_plan = if cache_bytes == 0 {
            TableCachePlan::Disabled
        } else {
            TableCachePlan::Private {
                total_budget: cache_bytes,
            }
        };
        Self::from_files_impl(
            files,
            planes,
            resident,
            false,
            cache_plan,
            max_rows,
            stats,
            workers,
            resident_scales,
            total_depth,
            ThpAdvice::Default,
            None,
            &shared_planes,
        )
    }

    fn from_disk_with_plan(
        disk: DiskReader,
        planes: &Planes,
        cache_plan: TableCachePlan,
        max_rows: usize,
        stats: Arc<Stats>,
        shared_planes: &ResidentPlanes,
    ) -> Result<Self> {
        let data = match cache_plan {
            TableCachePlan::Disabled => Data::Disk(disk),
            TableCachePlan::Private { total_budget } => Data::Cached(Box::new(
                CachedReader::new(disk, planes, total_budget, max_rows)?,
            )),
            TableCachePlan::Shared {
                shared_payload_budget,
            } => Data::Cached(Box::new(CachedReader::new_shared(
                disk,
                planes,
                shared_payload_budget,
                max_rows,
                shared_planes,
            )?)),
        };
        Ok(Self {
            data,
            stats,
            gather_pool: shared_planes.gather_pool(),
        })
    }

    #[cfg(all(test, unix))]
    pub(crate) fn from_test_disk_with_plan(
        planes: &Planes,
        cache_plan: TableCachePlan,
        max_rows: usize,
        stats: Arc<Stats>,
        shared_planes: &ResidentPlanes,
    ) -> Result<Self> {
        let disk = DiskReader::empty_for_test(Arc::clone(&stats));
        Self::from_disk_with_plan(disk, planes, cache_plan, max_rows, stats, shared_planes)
    }

    #[cfg(test)]
    pub(crate) fn shared_row_cache_arc(&self) -> Option<Arc<SharedRowCache>> {
        match &self.data {
            Data::Cached(cached) => match &cached.cache {
                CacheBackend::Shared(shared) => Some(Arc::clone(shared)),
                CacheBackend::Private(_) => None,
            },
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn from_files_impl(
        files: &[Arc<File>],
        planes: &Planes,
        resident: bool,
        map_weights: bool,
        cache_plan: TableCachePlan,
        max_rows: usize,
        stats: Arc<Stats>,
        workers: usize,
        resident_scales: bool,
        total_depth: usize,
        thp: ThpAdvice,
        progress: Option<&Phase>,
        shared_planes: &ResidentPlanes,
    ) -> Result<Self> {
        #[cfg(not(target_os = "linux"))]
        let _ = map_weights;
        if (resident || map_weights) && cache_plan.is_enabled() {
            return Err("embedding row cache requires disk table storage".into());
        }
        if planes
            .iter()
            .flat_map(|plane| &plane.segments)
            .any(|seg| seg.file >= files.len())
        {
            return Err("embedding plane references an unknown file".into());
        }
        let load_shared = |plane: &Plane| -> Result<(Arc<Resident>, bool)> {
            shared_planes.load_or_share(plane, || Resident::load_plane(files, plane, thp, progress))
        };
        let gather_pool = shared_planes.gather_pool();
        let data = if resident {
            let (weights, _) = load_shared(&planes.weights)?;
            let scales = planes
                .scales
                .as_ref()
                .map(|plane| load_shared(plane).map(|(r, _)| r))
                .transpose()?;
            Data::Ram(weights, scales)
        } else {
            #[cfg(target_os = "linux")]
            if map_weights {
                if planes.scales.is_some() && !resident_scales {
                    return Err("mapped embedding weight planes require resident scale planes".into());
                }
                let numa = shared_planes.numa_target();
                let warm_cpus = shared_planes.warm_cpus();
                let (weights, _) = shared_planes.map_or_share(&planes.weights, || {
                    MappedPlane::map_plane(files, &planes.weights, numa, warm_cpus)
                })?;
                let scales = if let Some(scale_plane) = &planes.scales {
                    Some(load_resident_scale_plane(
                        files,
                        scale_plane,
                        thp,
                        progress,
                        shared_planes,
                        &stats,
                    )?)
                } else {
                    None
                };
                return Ok(Self {
                    data: Data::Mapped(weights, scales),
                    stats,
                    gather_pool,
                });
            }
            let mut disk =
                DiskReader::from_files_with_depth(files, stats.clone(), workers, total_depth)?;
            if resident_scales {
                if let Some(scale_plane) = &planes.scales {
                    disk.resident_scales = Some(load_resident_scale_plane(
                        files,
                        scale_plane,
                        thp,
                        progress,
                        shared_planes,
                        &stats,
                    )?);
                }
            }
            return Self::from_disk_with_plan(
                disk,
                planes,
                cache_plan,
                max_rows,
                stats,
                shared_planes,
            );
        };
        Ok(Self {
            data,
            stats,
            gather_pool,
        })
    }
    #[cfg(target_os = "linux")]
    #[cfg_attr(not(any(feature = "server", feature = "runtime-core", test)), allow(dead_code))]
    pub(super) fn mapped_plane(&self) -> Option<Arc<MappedPlane>> {
        match &self.data {
            Data::Mapped(plane, _) => Some(Arc::clone(plane)),
            _ => None,
        }
    }

    #[cfg(unix)]
    pub(super) fn resident_with_pool(
        weights: Arc<Resident>,
        scales: Option<Arc<Resident>>,
        stats: Arc<Stats>,
        gather_pool: Arc<GatherPool>,
    ) -> Self {
        Self {
            data: Data::Ram(weights, scales),
            stats,
            gather_pool,
        }
    }

    #[cfg(all(unix, test))]
    pub(super) fn resident(
        weights: Arc<Resident>,
        scales: Option<Arc<Resident>>,
        stats: Arc<Stats>,
    ) -> Self {
        Self::resident_with_pool(
            weights,
            scales,
            stats,
            Arc::new(GatherPool::for_current_process()),
        )
    }
    #[cfg(test)]
    pub fn gather(&mut self, planes: &Planes, ids: &[i64], output: &mut [u8]) -> Result<()> {
        if self.gather_into_output(planes, ids, output)? {
            self.commit_misses();
        }
        Ok(())
    }

    /// Gather rows into `output` without inserting row-cache misses yet.
    /// Records pre-signal staging duration in `flare_engram_gather_nanoseconds_total`;
    /// call [`Self::commit_misses`] after signaling the consumer when this returns `Ok(true)`.
    pub fn gather_into_output(
        &mut self,
        planes: &Planes,
        ids: &[i64],
        output: &mut [u8],
    ) -> Result<bool> {
        self.clear_pending_commit();
        if ids.len().checked_mul(planes.row_bytes()) != Some(output.len()) {
            return Err("Engram staging size differs from row count".into());
        }
        for plane in planes.iter() {
            if plane.row_bytes == 0 {
                return Err("Engram plane has zero row width".into());
            }
        }
        let max_rows = planes
            .iter()
            .map(|plane| plane.nbytes / plane.row_bytes)
            .min()
            .unwrap_or(0);
        if ids
            .iter()
            .any(|&id| id < -1 || (id >= 0 && id as usize >= max_rows))
        {
            return Err("Engram row exceeds its table".into());
        }
        let begin = Instant::now();
        let result = match &mut self.data {
            Data::Disk(reader) => reader
                .gather(&self.gather_pool, planes, ids, output)
                .map(|()| false),
            Data::Cached(reader) => {
                reader.gather_into_output(&self.gather_pool, planes, ids, output)
            }
            Data::Ram(weights, scales) => {
                if planes.scales.is_some() != scales.is_some() {
                    return Err("Engram scale plane differs from resident storage".into());
                }
                if weights.bytes().len() < planes.weights.nbytes {
                    return Err("Engram resident weight buffer is smaller than its plane".into());
                }
                if let (Some(plane), Some(data)) = (&planes.scales, scales.as_deref())
                    && data.bytes().len() < plane.nbytes
                {
                    return Err("Engram resident scale buffer is smaller than its plane".into());
                }
                let scale_arg = match (&planes.scales, scales.as_deref()) {
                    (Some(plane), Some(data)) => Some((data, plane.row_bytes)),
                    _ => None,
                };
                gather_resident_fused(
                    &self.gather_pool,
                    weights,
                    planes.weights.row_bytes,
                    scale_arg,
                    ids,
                    output,
                );
                Ok(false)
            }
            #[cfg(target_os = "linux")]
            Data::Mapped(weights, scales) => {
                if planes.scales.is_some() != scales.is_some() {
                    return Err("Engram scale plane differs from resident storage".into());
                }
                if weights.row_bytes != planes.weights.row_bytes
                    || weights.total_rows < planes.weights.nbytes / planes.weights.row_bytes
                {
                    return Err("Engram mapped weight plane differs from request geometry".into());
                }
                if let (Some(plane), Some(data)) = (&planes.scales, scales.as_deref())
                    && data.bytes().len() < plane.nbytes
                {
                    return Err("Engram resident scale buffer is smaller than its plane".into());
                }
                let scale_arg = match (&planes.scales, scales.as_deref()) {
                    (Some(plane), Some(data)) => Some((data, plane.row_bytes)),
                    _ => None,
                };
                gather_mapped_fused(&self.gather_pool, weights, scale_arg, ids, output);
                Ok(false)
            }
        };
        self.stats.gathers.fetch_add(1, Ordering::Relaxed);
        self.stats.gather_ns.fetch_add(
            begin.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            Ordering::Relaxed,
        );
        result
    }

    /// Fetch missing advisory row IDs into the host row cache without staging GPU output.
    pub fn warm(&mut self, planes: &Planes, ids: &[i64]) -> Result<usize> {
        let Data::Cached(reader) = &mut self.data else {
            return Ok(0);
        };
        match reader.warm(&self.gather_pool, planes, ids) {
            Ok(loaded) => Ok(loaded),
            Err(error) => {
                self.stats.prefetch_errors.fetch_add(1, Ordering::Relaxed);
                Err(error)
            }
        }
    }

    pub fn clear_pending_commit(&mut self) {
        if let Data::Cached(reader) = &mut self.data {
            reader.clear_pending_commit();
        }
    }

    /// Insert misses fetched by the preceding successful [`Self::gather_into_output`]
    /// into the host row cache without adding to `flare_engram_gather_nanoseconds_total`.
    pub fn commit_misses(&mut self) {
        if let Data::Cached(reader) = &mut self.data {
            reader.commit_misses();
        }
    }

    #[cfg(test)]
    pub(super) fn truncate_cache_payload_for_test(&mut self) {
        if let Data::Cached(reader) = &mut self.data {
            reader.cache.truncate_payload_for_test();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::OpenOptions;

    #[test]
    fn resident_scales_preserve_bytes_and_cache_hits_without_reading_the_scale_file() {
        for (weight_row_bytes, scale_row_bytes) in [(256, 8), (80, 10)] {
            check_resident_scale_rows(weight_row_bytes, scale_row_bytes);
        }
    }

    fn check_resident_scale_rows(weight_row_bytes: usize, scale_row_bytes: usize) {
        let root = std::env::temp_dir().join(format!("helios-engram-scales-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let rows = 4097;
        let planes = Planes::two(
            Plane::single(0, 4093, rows * weight_row_bytes, weight_row_bytes),
            Plane::single(1, 4093, rows * scale_row_bytes, scale_row_bytes),
        );
        let row_bytes = weight_row_bytes + scale_row_bytes;
        let data: Vec<Vec<u8>> = planes.iter().map(|plane| {
            (0..plane.segments[0].offset as usize + plane.nbytes).map(|i| (i * 19 + i / 257) as u8).collect()
        }).collect();
        for cache in [0, 65536] {
            let mut files = Vec::new();
            for (i, bytes) in data.iter().enumerate() {
                let path = root.join(i.to_string());
                std::fs::write(&path, bytes).unwrap();
                files.push(Arc::new(open_file(&path).unwrap()));
            }
            let stats = Arc::new(Stats::default());
            let mut reader = Reader::from_files(&files, &planes, false, cache, 8, stats.clone(), 1, true).unwrap();
            assert_eq!(stats.resident_scale_bytes.load(Ordering::Relaxed), planes.scales.as_ref().unwrap().resident_bytes().unwrap() as u64);
            OpenOptions::new().write(true).open(root.join("1")).unwrap().set_len(0).unwrap();
            for ids in [vec![0, 4096, -1, 0], vec![4096, 0, -1, 0], vec![17, -1, 19]] {
                let mut expected = Vec::new();
                for (plane, bytes) in planes.iter().zip(&data) {
                    for &id in &ids {
                        if id < 0 {
                            expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                        } else {
                            let start = plane.segments[0].offset as usize + id as usize * plane.row_bytes;
                            expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                        }
                    }
                }
                let mut output = vec![0xa5; expected.len()];
                reader.gather(&planes, &ids, &mut output).unwrap();
                assert_eq!(output, expected);
            }
            assert!(stats.disk_reads.load(Ordering::Relaxed) > 0);
            if cache > 0 {
                assert_eq!(stats.hits.load(Ordering::Relaxed), 2);
                assert_eq!(stats.misses.load(Ordering::Relaxed), 4);
                let reads = stats.disk_reads.load(Ordering::Relaxed);
                reader.gather(&planes, &[17, 19], &mut vec![0; row_bytes * 2]).unwrap();
                assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads);
            }
            assert!(reader.gather(&planes, &[rows as i64], &mut vec![0; row_bytes]).is_err());
            assert!(reader.gather(&planes, &[-2], &mut vec![0; row_bytes]).is_err());
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(target_os = "linux")]
    fn unsealed_resident_file() -> File {
        let descriptor = unsafe {
            libc::memfd_create(
                c"helios-resident-seal-test".as_ptr(),
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            )
        };
        assert!(descriptor >= 0);
        let file = unsafe { File::from_raw_fd(descriptor) };
        file.set_len(BLOCK as u64).unwrap();
        file
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn resident_sealing_waits_for_unmapped_pages_held_by_io() {
        use std::io::Read;
        use std::sync::mpsc::{self, RecvTimeoutError};
        use std::time::Duration;

        let file = unsealed_resident_file();
        let mapping = ResidentMapping::new(&file, BLOCK, true, ThpAdvice::Default).unwrap();
        unsafe { std::ptr::write_bytes(mapping.address as *mut u8, 0x39, BLOCK) };
        let mut descriptors = [-1; 2];
        assert_eq!(
            unsafe { libc::pipe2(descriptors.as_mut_ptr(), libc::O_CLOEXEC) },
            0
        );
        let mut reader = unsafe { File::from_raw_fd(descriptors[0]) };
        let writer = unsafe { File::from_raw_fd(descriptors[1]) };
        let vector = libc::iovec {
            iov_base: mapping.address as *mut libc::c_void,
            iov_len: BLOCK,
        };
        assert_eq!(
            unsafe { libc::vmsplice(writer.as_raw_fd(), &vector, 1, 0) },
            BLOCK as isize
        );
        drop(mapping);
        assert_eq!(
            unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, RESIDENT_SEALS) },
            -1
        );
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::EBUSY)
        );

        std::thread::scope(|scope| {
            let (send, receive) = mpsc::channel();
            let file = &file;
            scope.spawn(move || send.send(seal_resident(file)).unwrap());
            // The I/O reference remains live beyond the kernel's initial pin wait.
            assert!(matches!(
                receive.recv_timeout(Duration::from_millis(250)),
                Err(RecvTimeoutError::Timeout)
            ));
            let mut bytes = [0; BLOCK];
            reader.read_exact(&mut bytes).unwrap();
            assert_eq!(bytes, [0x39; BLOCK]);
            receive.recv_timeout(Duration::from_secs(2)).unwrap().unwrap();
        });
        assert_eq!(
            unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) } & RESIDENT_SEALS,
            RESIDENT_SEALS
        );
        assert!(file.set_len(1).is_err());
        let value = 0u8;
        assert_eq!(
            unsafe { libc::pwrite(file.as_raw_fd(), (&value as *const u8).cast(), 1, 0) },
            -1
        );
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::EPERM)
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn resident_sealing_rejects_a_retained_writable_mapping() {
        let file = unsealed_resident_file();
        let initial_seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
        let mapping = ResidentMapping::new(&file, BLOCK, true, ThpAdvice::Default).unwrap();
        assert!(seal_resident(&file).is_err());
        assert_eq!(
            unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) },
            initial_seals
        );
        drop(mapping);
        seal_resident(&file).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn shared_resident_rows_are_readable_without_first_access_page_faults() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-populated-{}.bin",
            std::process::id()
        ));
        let rows = 65536;
        let second = rows * 256;
        let bytes: Vec<_> = (0..second + rows * 8)
            .map(|i| (i * 19 + i / 7) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, 0, second, 256),
            Plane::single(0, second as u64, rows * 8, 8),
        );
        let file = open_file(&path).unwrap();
        let original = (
            Arc::new(Resident::load(&file, &planes.weights).unwrap()),
            Some(Arc::new(
                Resident::load(&file, planes.scales.as_ref().unwrap()).unwrap(),
            )),
        );
        let shared = (
            Arc::new(
                Resident::from_shared(original.0.file.try_clone().unwrap(), &planes.weights)
                    .unwrap(),
            ),
            Some(Arc::new(
                Resident::from_shared(
                    original.1.as_ref().unwrap().file.try_clone().unwrap(),
                    planes.scales.as_ref().unwrap(),
                )
                .unwrap(),
            )),
        );
        std::fs::remove_file(path).unwrap();
        let ids: Vec<_> = (0..128).map(|i| ((i * 509 + 17) % rows) as i64).collect();
        let mut output = vec![0; ids.len() * 264];
        let mut expected = Vec::with_capacity(output.len());
        for plane in planes.iter() {
            for &id in &ids {
                let first = plane.segments[0].offset as usize + id as usize * plane.row_bytes;
                expected.extend_from_slice(&bytes[first..first + plane.row_bytes]);
            }
        }
        for (weights, scales) in [original, shared] {
            let mut reader = Reader::resident(weights, scales, Arc::default());
            // Prime the copy code and output storage without touching the selected table pages.
            reader.gather(&planes, &[0], &mut output[..264]).unwrap();
            output.fill(0xA5);
            let mut before = unsafe { std::mem::zeroed::<libc::rusage>() };
            let mut after = unsafe { std::mem::zeroed::<libc::rusage>() };
            assert_eq!(
                unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut before) },
                0
            );
            reader.gather(&planes, &ids, &mut output).unwrap();
            assert_eq!(
                unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut after) },
                0
            );
            assert_eq!(
                after.ru_minflt, before.ru_minflt,
                "row gathering faulted resident pages"
            );
            assert_eq!(after.ru_majflt, before.ru_majflt);
            assert_eq!(output, expected);
        }
    }

    #[test]
    #[cfg(unix)]
    fn shared_resident_plane_outlives_source_and_loader_and_rejects_mutation() {
        let path =
            std::env::temp_dir().join(format!("helios-engram-shared-{}.bin", std::process::id()));
        let bytes: Vec<_> = (0..12345).map(|i| (i * 19 + i / 7) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let plane = Plane::single(0, 97, 8192, 128);
        let original = Resident::load(&open_file(&path).unwrap(), &plane).unwrap();
        let peer = Resident::from_shared(original.file.try_clone().unwrap(), &plane).unwrap();
        use std::os::unix::fs::MetadataExt;
        assert_eq!(
            original.file.metadata().unwrap().ino(),
            peer.file.metadata().unwrap().ino()
        );
        assert!(original.file.set_len(1).is_err());
        let value = 255u8;
        assert_eq!(
            unsafe { libc::pwrite(original.descriptor(), (&value as *const u8).cast(), 1, 97) },
            -1
        );
        let wrong = Plane::single(0, 97, plane.nbytes + BLOCK, 128);
        assert!(Resident::from_shared(original.file.try_clone().unwrap(), &wrong).is_err());
        std::fs::remove_file(path).unwrap();
        drop(original);
        assert_eq!(peer.bytes(), &bytes[97..97 + 8192]);
    }

    #[test]
    fn resident_load_covers_parallel_chunks_and_rejects_truncated_planes() {
        let path =
            std::env::temp_dir().join(format!("helios-engram-bulk-{}.bin", std::process::id()));
        let rows = LOAD_CHUNK * 5 / 80 + 1;
        let first = 123;
        let second = first + rows * 80 + 37;
        let bytes: Vec<_> = (0..second + rows * 10)
            .map(|i| (i * 13 + i / 257) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 80, 80),
            Plane::single(0, second as u64, rows * 10, 10),
        );
        let file = open_file(&path).unwrap();
        for plane in planes.iter() {
            let data = Resident::load(&file, plane).unwrap();
            let begin = plane.segments[0].offset as usize;
            assert_eq!(data.bytes(), &bytes[begin..begin + plane.nbytes]);
        }
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len((first + LOAD_CHUNK + 17) as u64)
            .unwrap();
        assert!(
            Resident::load(&file, &planes.weights)
                .err()
                .unwrap()
                .to_string()
                .contains("requires")
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn warm_rows_avoid_disk_and_failed_misses_never_enter_the_cache() {
        let path =
            std::env::temp_dir().join(format!("helios-engram-cache-{}.bin", std::process::id()));
        let rows = 128;
        let first = 4093;
        let second = first + rows * 80 + 7;
        let bytes: Vec<u8> = (0..second + rows * 10)
            .map(|i| (i * 13 + i / 257) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 80, 80),
            Plane::single(0, second as u64, rows * 10, 10),
        );
        let stats = Arc::new(Stats::default());
        let mut reader = Reader::open(&path, &planes, false, 65536, 32, stats.clone()).unwrap();
        assert!(stats.cache_bytes.load(Ordering::Relaxed) <= 65536);
        fn check(reader: &mut Reader, planes: &Planes, bytes: &[u8], ids: &[i64]) {
            let mut expected = Vec::new();
            for plane in planes.iter() {
                for &id in ids {
                    if id < 0 {
                        expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                    } else {
                        let start = plane.segments[0].offset as usize + id as usize * plane.row_bytes;
                        expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                    }
                }
            }
            let mut output = vec![0xa5; ids.len() * 90];
            reader.gather(planes, ids, &mut output).unwrap();
            assert_eq!(output, expected);
        }
        check(&mut reader, &planes, &bytes, &[2, 9, 2, -1, 17]);
        assert_eq!(stats.misses.load(Ordering::Relaxed), 3);
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 3);
        let reads = stats.disk_reads.load(Ordering::Relaxed);
        assert!(reads > 0);
        check(&mut reader, &planes, &bytes, &[17, 9, -1, 2, 17]);
        assert_eq!(stats.hits.load(Ordering::Relaxed), 3);
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads);
        assert!(reader.gather(&planes, &[128], &mut [0; 90]).is_err());
        assert!(reader.gather(&planes, &[-2], &mut [0; 90]).is_err());
        assert!(reader.gather(&planes, &[2; 33], &mut [0; 33 * 90]).is_err());
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(0)
            .unwrap();
        check(&mut reader, &planes, &bytes, &[9, 2]);
        assert!(reader.gather(&planes, &[20], &mut [0; 90]).is_err());
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 3);
        std::fs::write(&path, &bytes).unwrap();
        check(&mut reader, &planes, &bytes, &[20]);
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 4);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn disk_and_ram_gather_identical_rows_across_unaligned_planes() {
        let path = std::env::temp_dir().join(format!("helios-engram-{}.bin", std::process::id()));
        let rows = 4097;
        let first = 4093;
        let second = first + rows * 256 + 7;
        let bytes: Vec<_> = (0..second + rows * 8)
            .map(|i| (i * 13 + i / 257) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 256, 256),
            Plane::single(0, second as u64, rows * 8, 8),
        );
        let ids: Vec<_> = (0..8192)
            .map(|i| {
                if i % 19 == 0 {
                    -1
                } else {
                    (i * 101 % rows) as i64
                }
            })
            .collect();
        let mut expected = Vec::new();
        for plane in planes.iter() {
            for id in &ids {
                if *id == -1 {
                    expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                } else {
                    let offset = plane.segments[0].offset as usize + *id as usize * plane.row_bytes;
                    expected.extend_from_slice(&bytes[offset..offset + plane.row_bytes]);
                }
            }
        }
        for (resident, cache_bytes) in [(false, 0), (true, 0), (false, 3 << 20)] {
            let mut reader = Reader::open(
                &path,
                &planes,
                resident,
                cache_bytes,
                ids.len(),
                Arc::default(),
            )
            .unwrap();
            for _ in 0..3 {
                let mut actual = vec![0xA5; expected.len()];
                reader.gather(&planes, &ids, &mut actual).unwrap();
                assert_eq!(actual, expected);
            }
            assert!(
                reader
                    .gather(&planes, &[rows as i64], &mut [0; 264])
                    .is_err()
            );
        }
        let mut reader = Reader::open(&path, &planes, false, 0, ids.len(), Arc::default()).unwrap();
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(4096)
            .unwrap();
        assert!(reader.gather(&planes, &[100], &mut [0; 264]).is_err());
        std::fs::remove_file(&path).unwrap();
    }
    #[test]
    fn equal_offsets_in_separate_files_never_coalesce() {
        let root = std::env::temp_dir().join(format!("helios-engram-files-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let planes = Planes::two(
            Plane::single(0, 4093, 80 * 128, 80),
            Plane::single(1, 4093, 10 * 128, 10),
        );
        let mut files = Vec::new();
        for (i, plane) in planes.iter().enumerate() {
            let path = root.join(i.to_string());
            std::fs::write(
                &path,
                vec![i as u8 + 1; plane.segments[0].offset as usize + plane.nbytes],
            )
            .unwrap();
            files.push(Arc::new(open_file(&path).unwrap()));
        }
        for (resident, cache) in [(false, 0), (false, 65536), (true, 0)] {
            let mut reader =
                Reader::from_files(&files, &planes, resident, cache, 16, Arc::default(), 1, false).unwrap();
            for _ in 0..3 {
                let mut output = vec![0xa5; 4 * 90];
                reader
                    .gather(&planes, &[17, 2, -1, 17], &mut output)
                    .unwrap();
                assert_eq!(&output[..80], &[1; 80]);
                assert_eq!(&output[160..240], &[0; 80]);
                assert_eq!(&output[320..340], &[2; 20]);
                assert_eq!(&output[340..350], &[0; 10]);
                assert_eq!(&output[350..360], &[2; 10]);
            }
        }
        drop(files);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn parallel_resident_gather_matches_sequential_with_padding_rows() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-parallel-ram-{}.bin",
            std::process::id()
        ));
        let rows = 8192;
        let first = 123;
        let second = first + rows * 256 + 17;
        let bytes: Vec<u8> = (0..second + rows * 8)
            .map(|i| (i * 31 + i / 127) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 256, 256),
            Plane::single(0, second as u64, rows * 8, 8),
        );
        let ids: Vec<i64> = (0..PARALLEL_GATHER_MIN_ROWS * 3 + 77)
            .map(|i| {
                if i % 23 == 0 {
                    -1
                } else {
                    ((i * 197 + 13) % rows) as i64
                }
            })
            .collect();
        let mut expected = vec![0u8; ids.len() * 264];
        let file = open_file(&path).unwrap();
        let resident = [
            Arc::new(Resident::load(&file, &planes.weights).unwrap()),
            Arc::new(Resident::load(&file, planes.scales.as_ref().unwrap()).unwrap()),
        ];
        gather_resident_slice(
            resident[0].bytes(),
            256,
            &ids,
            &mut expected[..ids.len() * 256],
        );
        gather_resident_slice(
            resident[1].bytes(),
            8,
            &ids,
            &mut expected[ids.len() * 256..],
        );
        let mut reader = Reader::open(&path, &planes, true, 0, ids.len(), Arc::default()).unwrap();
        let mut actual = vec![0xA5u8; expected.len()];
        reader.gather(&planes, &ids, &mut actual).unwrap();
        assert_eq!(actual, expected);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn parallel_cached_hit_gather_matches_disk_across_padding_and_duplicates() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-parallel-cache-{}.bin",
            std::process::id()
        ));
        let rows = 4096;
        let first = 4093;
        let second = first + rows * 256 + 11;
        let bytes: Vec<u8> = (0..second + rows * 8)
            .map(|i| (i * 17 + i / 131) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 256, 256),
            Plane::single(0, second as u64, rows * 8, 8),
        );
        // Exceed PARALLEL_GATHER_MIN_ROWS unique cached hits with duplicates and -1 padding.
        let ids: Vec<i64> = (0..PARALLEL_GATHER_MIN_ROWS * 2 + 113)
            .map(|i| {
                if i % 29 == 0 {
                    -1
                } else {
                    ((i * 37) % 3072) as i64
                }
            })
            .collect();
        let mut expected = Vec::with_capacity(ids.len() * 264);
        for plane in planes.iter() {
            for &id in &ids {
                if id < 0 {
                    expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                } else {
                    let start = plane.segments[0].offset as usize + id as usize * plane.row_bytes;
                    expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                }
            }
        }
        let stats = Arc::new(Stats::default());
        let mut reader =
            Reader::open(&path, &planes, false, 64 << 20, ids.len(), stats.clone()).unwrap();
        // Warm cache on first pass so the follow-up gather exercises parallel copy_cached_hits.
        let mut warm = vec![0u8; expected.len()];
        reader.gather(&planes, &ids, &mut warm).unwrap();
        assert_eq!(warm, expected);
        let hits_before = stats.hits.load(Ordering::Relaxed);
        let mut actual = vec![0x5Au8; expected.len()];
        reader.gather(&planes, &ids, &mut actual).unwrap();
        assert_eq!(actual, expected);
        assert!(
            stats.hits.load(Ordering::Relaxed) - hits_before >= PARALLEL_GATHER_MIN_ROWS as u64
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn parallel_unix_disk_workers_preserve_rows_and_propagate_truncation() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-unix-workers-{}.bin",
            std::process::id()
        ));
        // Space rows more than CHUNK (64 KiB) apart so reads cannot coalesce below DEPTH (128).
        let rows = 48000;
        let first = 4093;
        let second = first + rows * 256 + 7;
        let bytes: Vec<u8> = (0..second + rows * 8)
            .map(|i| (i * 19 + i / 257) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 256, 256),
            Plane::single(0, second as u64, rows * 8, 8),
        );
        // Stride 300 rows = 76.8 KiB (> 64 KiB CHUNK), producing 150+ distinct disk reads (> DEPTH).
        let ids: Vec<i64> = (0..160)
            .flat_map(|i| {
                let row = (i * 300) as i64;
                if i % 13 == 0 {
                    vec![-1, row, row]
                } else {
                    vec![row]
                }
            })
            .collect();
        let mut expected = Vec::with_capacity(ids.len() * 264);
        for plane in planes.iter() {
            for &id in &ids {
                if id < 0 {
                    expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                } else {
                    let start = plane.segments[0].offset as usize + id as usize * plane.row_bytes;
                    expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                }
            }
        }
        let files = [Arc::new(open_file(&path).unwrap())];
        for workers in [1, 2, 4, 8] {
            let stats = Arc::new(Stats::default());
            let mut reader = Reader::from_files(
                &files,
                &planes,
                false,
                0,
                ids.len(),
                stats.clone(),
                workers,
                false,
            )
            .unwrap();
            let mut actual = vec![0xA5u8; expected.len()];
            reader.gather(&planes, &ids, &mut actual).unwrap();
            assert_eq!(actual, expected, "worker count {workers} corrupted rows");
            assert!(stats.disk_reads.load(Ordering::Relaxed) > DEPTH as u64);
        }
        assert!(Reader::from_files(&files, &planes, false, 0, ids.len(), Arc::default(), 3, false).is_err());
        let mut reader =
            Reader::from_files(&files, &planes, false, 0, ids.len(), Arc::default(), 4, false)
                .unwrap();
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(4096)
            .unwrap();
        assert!(reader.gather(&planes, &ids, &mut vec![0u8; expected.len()]).is_err());
        // A gather after the truncation error must return correct rows, exercising
        // slot reuse after the error drain.
        std::fs::write(&path, &bytes).unwrap();
        let mut recovered = vec![0xA5u8; expected.len()];
        reader.gather(&planes, &ids, &mut recovered).unwrap();
        assert_eq!(recovered, expected);
        reader.gather(&planes, &[], &mut []).unwrap();
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn unix_lane_fixed_files_and_mid_window_panic_drain_and_poison() {
        let root = std::env::temp_dir().join(format!(
            "helios-engram-unix-drain-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let paths: Vec<_> = (0..2).map(|i| root.join(format!("{i}.bin"))).collect();
        let data: Vec<Vec<u8>> = (0..2)
            .map(|file| {
                (0..64 * BLOCK)
                    .map(|i| ((i * 17 + file * 53) % 251) as u8)
                    .collect()
            })
            .collect();
        for (path, bytes) in paths.iter().zip(&data) {
            std::fs::write(path, bytes).unwrap();
        }
        let files: Vec<_> = paths
            .iter()
            .map(|p| Arc::new(open_file(p).unwrap()))
            .collect();
        let stats = Arc::new(Stats::default());
        let mut lane = UnixLane::new(8, &files).unwrap();
        let reads: Vec<Read> = (0..64)
            .map(|i| Read {
                file: i % 2,
                offset: (i * BLOCK) as u64,
                nbytes: BLOCK,
                required: BLOCK,
                fragments: i..i + 1,
            })
            .collect();
        let fragments: Vec<Fragment> = (0..64)
            .map(|i| Fragment {
                file: i % 2,
                source: (i * BLOCK) as u64,
                destination: i * BLOCK,
                nbytes: BLOCK,
            })
            .collect();

        // First verify multi-file registered `types::Fixed` indices across > depth reads.
        let mut ok_out = vec![0u8; 64 * BLOCK];
        let output = UnixOutput {
            address: ok_out.as_mut_ptr() as usize,
            len: ok_out.len(),
        };
        lane.gather(&reads, &fragments, output, &stats).unwrap();
        for i in 0..64 {
            assert_eq!(
                &ok_out[i * BLOCK..(i + 1) * BLOCK],
                &data[i % 2][i * BLOCK..(i + 1) * BLOCK]
            );
        }
        assert_eq!(lane.in_flight, 0);
        assert_eq!(lane.free_slots.len(), 8);
        assert!(lane.broken.is_none());

        // Trigger a panic inside `output.copy` on the first completion while the
        // remaining 7 slots of the depth-8 window are still in flight in the kernel.
        let bad_output = UnixOutput {
            address: ok_out.as_mut_ptr() as usize,
            len: 0,
        };
        assert!(lane.gather(&reads, &fragments, bad_output, &stats).is_err());
        assert!(lane.broken.is_some());
        assert_eq!(lane.in_flight, 0);
        // A poisoned lane must refuse subsequent gathers instead of reusing slots.
        assert!(lane.gather(&reads, &fragments, output, &stats).is_err());

        // An unconsumed SQE left behind after a hard submit failure must not block
        // `drain_held` waiting for a completion the kernel never received.
        let entry = opcode::Nop::new().build().user_data(0);
        unsafe { lane.ring.submission().push(&entry) }.unwrap();
        lane.in_flight += 1;
        lane.drain_held();
        assert_eq!(lane.in_flight, 1);
        assert!(lane.gather(&reads, &fragments, output, &stats).is_err());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn advisory_warm_populates_row_cache_and_swallows_disk_errors_without_poisoning() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-warm-{}.bin",
            std::process::id()
        ));
        let rows = 128;
        let first = 4093;
        let second = first + rows * 80 + 7;
        let bytes: Vec<u8> = (0..second + rows * 10)
            .map(|i| (i * 23 + i / 97) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 80, 80),
            Plane::single(0, second as u64, rows * 10, 10),
        );
        let stats = Arc::new(Stats::default());
        let mut reader = Reader::open(&path, &planes, false, 65536, 32, stats.clone()).unwrap();
        // Warm deduplicates, ignores out-of-range/negative sentinels, and loads misses into cache.
        let loaded = reader.warm(&planes, &[-1, 5, 19, 5, 999, 42]).unwrap();
        assert_eq!(loaded, 3);
        assert_eq!(stats.prefetch_rows_loaded.load(Ordering::Relaxed), 3);
        let reads_after_warm = stats.disk_reads.load(Ordering::Relaxed);
        assert!(reads_after_warm > 0);
        // Subsequent real gather hits 100% in RowCache with zero additional disk reads.
        let ids = [42, -1, 5, 19, 5];
        let mut expected = Vec::new();
        for plane in planes.iter() {
            for &id in &ids {
                if id < 0 {
                    expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                } else {
                    let start = plane.segments[0].offset as usize + id as usize * plane.row_bytes;
                    expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                }
            }
        }
        let mut actual = vec![0x5Au8; expected.len()];
        reader.gather(&planes, &ids, &mut actual).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads_after_warm);
        assert_eq!(stats.hits.load(Ordering::Relaxed), 3);
        // A truncated file fails warm and bumps prefetch_errors without dropping warmed rows.
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(0)
            .unwrap();
        assert!(reader.warm(&planes, &[77]).is_err());
        assert_eq!(stats.prefetch_errors.load(Ordering::Relaxed), 1);
        let mut still_warm = vec![0u8; expected.len()];
        reader.gather(&planes, &ids, &mut still_warm).unwrap();
        assert_eq!(still_warm, expected);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn advisory_warm_chunks_ids_exceeding_workspace_max_rows() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-warm-chunked-{}.bin",
            std::process::id()
        ));
        let rows = 64;
        let first = 4096;
        let second = first + rows * 80;
        let bytes: Vec<u8> = (0..second + rows * 10)
            .map(|i| (i * 29 + i / 61) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 80, 80),
            Plane::single(0, second as u64, rows * 10, 10),
        );
        let stats = Arc::new(Stats::default());
        // Workspace max_rows = 8, but warm receives 24 unique IDs (3 workspace chunks).
        let mut reader = Reader::open(&path, &planes, false, 128 << 10, 8, stats.clone()).unwrap();
        let ids: Vec<i64> = (0..24).collect();
        let loaded = reader.warm(&planes, &ids).unwrap();
        assert_eq!(loaded, 24);
        assert_eq!(stats.prefetch_rows_loaded.load(Ordering::Relaxed), 24);
        let reads_after_warm = stats.disk_reads.load(Ordering::Relaxed);
        for chunk in ids.chunks(8) {
            let mut output = vec![0u8; chunk.len() * 90];
            reader.gather(&planes, chunk, &mut output).unwrap();
        }
        // Every chunk after the first 8 rows must hit the cache with zero extra disk reads.
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads_after_warm);
        assert_eq!(stats.hits.load(Ordering::Relaxed), 24);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn lane_fanout_scales_workers_from_per_lane_depth() {
        assert_eq!(lane_fanout(0, 1), None);
        assert_eq!(lane_fanout(256, 1), None);
        assert_eq!(lane_fanout(64, 2), None);
        assert_eq!(lane_fanout(65, 2), Some((2, 33)));
        assert_eq!(lane_fanout(32, 4), None);
        assert_eq!(lane_fanout(33, 4), Some((2, 17)));
        assert_eq!(lane_fanout(65, 4), Some((3, 22)));
        assert_eq!(lane_fanout(128, 4), Some((4, 32)));
        assert_eq!(lane_fanout(16, 8), None);
        assert_eq!(lane_fanout(17, 8), Some((2, 9)));
        assert_eq!(lane_fanout(80, 8), Some((5, 16)));
        assert_eq!(lane_fanout(256, 8), Some((8, 32)));
    }

    #[test]
    #[cfg(unix)]
    fn unix_disk_reader_fans_out_when_reads_exceed_single_lane_depth_below_total_depth() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-qd-fanout-{}.bin",
            std::process::id()
        ));
        let rows = 28000;
        let first = 4096;
        let second = first + rows * 256;
        let bytes: Vec<u8> = (0..second + rows * 8)
            .map(|i| (i * 17 + i / 251) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 256, 256),
            Plane::single(0, second as u64, rows * 8, 8),
        );
        // Stride 300 rows = 76.8 KiB (> 64 KiB CHUNK). With resident scales, 80 IDs
        // produce 80 reads: above lane_depth = 32 (workers = 4) and 16 (workers = 8),
        // yet <= DEPTH (128).
        let ids: Vec<i64> = (0..80).map(|i| (i * 300) as i64).collect();
        let mut expected = Vec::with_capacity(ids.len() * 264);
        for plane in planes.iter() {
            for &id in &ids {
                let start = plane.segments[0].offset as usize + id as usize * plane.row_bytes;
                expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
            }
        }
        let files = [Arc::new(open_file(&path).unwrap())];
        for workers in [2, 4, 8] {
            let stats = Arc::new(Stats::default());
            let mut reader = Reader::from_files(
                &files,
                &planes,
                false,
                0,
                ids.len(),
                stats.clone(),
                workers,
                true,
            )
            .unwrap();
            let mut actual = vec![0xA5u8; expected.len()];
            reader.gather(&planes, &ids, &mut actual).unwrap();
            assert_eq!(actual, expected, "worker count {workers} corrupted rows");
            assert_eq!(stats.disk_reads.load(Ordering::Relaxed), 80);
            // Helper lanes must have executed reads (their slot_read table was populated).
            if let Data::Disk(disk) = &reader.data {
                let used_lanes = disk
                    .lanes
                    .iter()
                    .filter(|lane| lane.slot_read.iter().any(|&idx| idx > 0))
                    .count();
                let lane_depth = DEPTH / workers;
                let expected_lanes = 80usize.div_ceil(lane_depth).min(workers);
                assert_eq!(
                    used_lanes, expected_lanes,
                    "workers={workers} should fan out across {expected_lanes} lanes for 80 reads"
                );
            }
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn retained_resident_mapping_is_read_only_and_future_seal_rejects_writable_mapping() {
        let file = unsealed_resident_file();
        let plane = Plane::single(0, 0, BLOCK, 64);
        let resident = Resident::load(&file, &plane).unwrap();
        let seals = unsafe { libc::fcntl(resident.file.as_raw_fd(), libc::F_GET_SEALS) };
        assert_eq!(seals & RESIDENT_FUTURE_SEALS, RESIDENT_FUTURE_SEALS);

        let writable = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                BLOCK,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                resident.file.as_raw_fd(),
                0,
            )
        };
        assert_eq!(writable, libc::MAP_FAILED);
        assert!(matches!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::EACCES | libc::EPERM)
        ));

        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        let prefix = format!("{:x}-", resident.storage.address);
        let line = maps.lines().find(|line| line.starts_with(&prefix)).unwrap();
        let permissions = line.split_whitespace().nth(1).unwrap();
        assert!(permissions.starts_with("r--"), "{permissions}");
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn sealed_resident_readonly_mapping_drops_write_capability_via_proc_reopen() {
        let file = unsealed_resident_file();
        {
            let writable = ResidentMapping::new(&file, BLOCK, true, ThpAdvice::Default).unwrap();
            unsafe { std::ptr::write_bytes(writable.address as *mut u8, 0x5C, BLOCK) };
        }
        seal_resident(&file).unwrap();

        let ro = ResidentMapping::open_readonly_view(&file).unwrap();
        let flags = unsafe { libc::fcntl(ro.as_raw_fd(), libc::F_GETFL) };
        assert_eq!(flags & libc::O_ACCMODE, libc::O_RDONLY);

        let mapping = ResidentMapping::new(&file, BLOCK, false, ThpAdvice::Default).unwrap();
        let slice = unsafe { std::slice::from_raw_parts(mapping.address as *const u8, BLOCK) };
        assert_eq!(slice, &[0x5C; BLOCK]);
        // Without VM_MAYWRITE, upgrading the mapping to PROT_WRITE fails with EACCES.
        let rc = unsafe {
            libc::mprotect(
                mapping.address as *mut libc::c_void,
                BLOCK,
                libc::PROT_READ | libc::PROT_WRITE,
            )
        };
        assert_eq!(rc, -1);
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::EACCES)
        );
    }

    #[test]
    fn single_plane_bf16_gathers_across_disk_cache_ram_and_warm() {
        let path =
            std::env::temp_dir().join(format!("helios-engram-single-{}.bin", std::process::id()));
        let rows = 32;
        let row_bytes = 17920; // 8960 BF16 elements
        let offset = 4093usize;
        let bytes: Vec<u8> = (0..offset + rows * row_bytes)
            .map(|i| ((i * 29 + i / 251) & 0xFF) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::single(Plane::single(0, offset as u64, rows * row_bytes, row_bytes));
        let ids = [0i64, 31, -1, 7, 31, 0];
        let mut expected = Vec::with_capacity(ids.len() * row_bytes);
        for &id in &ids {
            if id < 0 {
                expected.extend(std::iter::repeat_n(0u8, row_bytes));
            } else {
                let start = offset + id as usize * row_bytes;
                expected.extend_from_slice(&bytes[start..start + row_bytes]);
            }
        }

        let files = [Arc::new(open_file(&path).unwrap())];
        for resident_scales in [false, true] {
            let stats = Arc::new(Stats::default());
            let mut reader =
                Reader::from_files(&files, &planes, false, 0, 8, stats.clone(), 2, resident_scales)
                    .unwrap();
            assert_eq!(stats.resident_scale_bytes.load(Ordering::Relaxed), 0);
            let mut actual = vec![0xA5u8; expected.len()];
            reader.gather(&planes, &ids, &mut actual).unwrap();
            assert_eq!(actual, expected);
            assert!(reader.gather(&planes, &[rows as i64], &mut vec![0; row_bytes]).is_err());
            assert!(reader.gather(&planes, &[-2], &mut vec![0; row_bytes]).is_err());
        }

        let stats = Arc::new(Stats::default());
        let mut cached =
            Reader::from_files(&files, &planes, false, 2 << 20, 8, stats.clone(), 1, false)
                .unwrap();
        assert_eq!(cached.warm(&planes, &[-1, 7, 31, 999]).unwrap(), 2);
        let mut actual = vec![0xA5u8; expected.len()];
        cached.gather(&planes, &ids, &mut actual).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(stats.hits.load(Ordering::Relaxed), 2);
        assert_eq!(stats.misses.load(Ordering::Relaxed), 1);
        let misses_before = stats.misses.load(Ordering::Relaxed);
        cached.gather(&planes, &ids, &mut actual).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(stats.misses.load(Ordering::Relaxed), misses_before);

        let mut ram =
            Reader::from_files(&files, &planes, true, 0, 8, Arc::default(), 1, false).unwrap();
        let mut actual = vec![0xA5u8; expected.len()];
        ram.gather(&planes, &ids, &mut actual).unwrap();
        assert_eq!(actual, expected);

        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn multi_segment_planes_gather_identically_across_disk_cache_ram_and_resident_scales() {
        let root = std::env::temp_dir().join(format!(
            "helios-engram-multiseg-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        // Four separate files with non-4 KiB offsets and unequal row counts, matching
        // TP1 reading four LCM canonical shard companions (weights + scales).
        let row_counts = [17usize, 31, 64, 29];
        let offsets = [112u64, 4093, 128, 8189];
        let total_rows: usize = row_counts.iter().sum();
        let mut files = Vec::new();
        let mut weight_segments = Vec::new();
        let mut scale_segments = Vec::new();
        let mut all_weights = Vec::with_capacity(total_rows * 256);
        let mut all_scales = Vec::with_capacity(total_rows * 8);
        for (i, (&rows, &off)) in row_counts.iter().zip(&offsets).enumerate() {
            let w_data: Vec<u8> = (0..rows * 256)
                .map(|j| ((i * 53 + j * 13 + j / 19) & 0xFF) as u8)
                .collect();
            let s_data: Vec<u8> = (0..rows * 8)
                .map(|j| ((i * 97 + j * 7 + 3) & 0xFF) as u8)
                .collect();
            all_weights.extend_from_slice(&w_data);
            all_scales.extend_from_slice(&s_data);

            let mut w_file = vec![0xAAu8; off as usize];
            w_file.extend_from_slice(&w_data);
            let w_path = root.join(format!("w-{i}.bin"));
            std::fs::write(&w_path, &w_file).unwrap();
            let w_idx = files.len();
            files.push(Arc::new(open_file(&w_path).unwrap()));
            weight_segments.push(PlaneSegment {
                file: w_idx,
                offset: off,
                nbytes: w_data.len(),
            });

            let mut s_file = vec![0x55u8; off as usize];
            s_file.extend_from_slice(&s_data);
            let s_path = root.join(format!("s-{i}.bin"));
            std::fs::write(&s_path, &s_file).unwrap();
            let s_idx = files.len();
            files.push(Arc::new(open_file(&s_path).unwrap()));
            scale_segments.push(PlaneSegment {
                file: s_idx,
                offset: off,
                nbytes: s_data.len(),
            });
        }

        let planes = Planes::two(
            Plane::from_segments(weight_segments, 256).unwrap(),
            Plane::from_segments(scale_segments, 8).unwrap(),
        );
        // Probe every segment boundary (0, 16, 17, 47, 48, 111, 112, 140) plus -1 sentinels.
        let ids: Vec<i64> = vec![
            0, 16, 17, 18, -1, 47, 48, 49, 111, 112, 140, 17, -1, 0, 140, 80,
        ];
        let mut expected = Vec::with_capacity(ids.len() * (256 + 8));
        for &id in &ids {
            if id < 0 {
                expected.extend(std::iter::repeat_n(0u8, 256));
            } else {
                let s = id as usize * 256;
                expected.extend_from_slice(&all_weights[s..s + 256]);
            }
        }
        for &id in &ids {
            if id < 0 {
                expected.extend(std::iter::repeat_n(0u8, 8));
            } else {
                let s = id as usize * 8;
                expected.extend_from_slice(&all_scales[s..s + 8]);
            }
        }

        for (resident, cache_bytes, resident_scales, workers) in [
            (false, 0, false, 1),
            (false, 0, true, 2),
            (false, 256 << 10, true, 2),
            (false, 256 << 10, false, 1),
            (true, 0, false, 1),
        ] {
            let mut reader = Reader::from_files(
                &files,
                &planes,
                resident,
                cache_bytes,
                ids.len(),
                Arc::default(),
                workers,
                resident_scales,
            )
            .unwrap();
            for _ in 0..2 {
                let mut actual = vec![0xA5u8; expected.len()];
                reader.gather(&planes, &ids, &mut actual).unwrap();
                assert_eq!(
                    actual, expected,
                    "mismatch for resident={resident} cache={cache_bytes} resident_scales={resident_scales}"
                );
            }
            assert!(
                reader
                    .gather(&planes, &[total_rows as i64], &mut [0; 264])
                    .is_err()
            );
        }
        // Plane::locate_row returns None on out-of-range and overflowing row IDs for both
        // single-segment and multi-segment planes instead of panicking or advancing past end.
        assert_eq!(planes.weights.locate_row(total_rows as u64), None);
        assert_eq!(planes.weights.locate_row(u64::MAX), None);
        let single_plane = Plane::single(0, 4096, 8 * 256, 256);
        assert_eq!(single_plane.locate_row(0), Some((0, 4096)));
        assert_eq!(single_plane.locate_row(7), Some((0, 4096 + 7 * 256)));
        assert_eq!(single_plane.locate_row(8), None);
        assert_eq!(single_plane.locate_row(u64::MAX), None);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn from_files_sharing_deduplicates_resident_ram_planes() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-shared-ram-{}.bin",
            std::process::id()
        ));
        let mut bytes = vec![0u8; 4096 * 3];
        for (idx, b) in bytes[4096..8192].iter_mut().enumerate() {
            *b = (idx % 251) as u8;
        }
        for (idx, b) in bytes[8192..12288].iter_mut().enumerate() {
            *b = ((idx * 7) % 251) as u8;
        }
        std::fs::write(&path, &bytes).unwrap();
        let files = [Arc::new(open_file(&path).unwrap())];
        let planes = Planes::two(
            Plane::single(0, 4096, 16 * 256, 256),
            Plane::single(0, 8192, 16 * 8, 8),
        );

        let shared_ram = ResidentPlanes::new();
        let r0 = Reader::from_files_sharing(
            &files,
            &planes,
            true,
            0,
            4,
            Arc::default(),
            1,
            false,
            ThpAdvice::Default,
            None,
            &shared_ram,
        )
        .unwrap();
        let r1 = Reader::from_files_sharing(
            &files,
            &planes,
            true,
            0,
            4,
            Arc::default(),
            1,
            false,
            ThpAdvice::Default,
            None,
            &shared_ram,
        )
        .unwrap();
        assert_eq!(shared_ram.len(), 2);
        match (&r0.data, &r1.data) {
            (Data::Ram(w0, Some(s0)), Data::Ram(w1, Some(s1))) => {
                assert!(Arc::ptr_eq(w0, w1));
                assert!(Arc::ptr_eq(s0, s1));
            }
            _ => panic!("expected Data::Ram readers"),
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn resident_planes_single_flight_loads_once_and_propagates_errors_and_panics() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-shared-concurrent-{}.bin",
            std::process::id()
        ));
        let bytes = vec![0xA5u8; 4096 * 2];
        std::fs::write(&path, &bytes).unwrap();
        let files = [Arc::new(open_file(&path).unwrap())];
        let plane = Plane::single(0, 4096, 16 * 256, 256);

        let shared = Arc::new(ResidentPlanes::new());
        let start = Arc::new(std::sync::Barrier::new(4));
        let loads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let results: Vec<_> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..4 {
                let shared = Arc::clone(&shared);
                let start = Arc::clone(&start);
                let loads = Arc::clone(&loads);
                let files = &files;
                let plane = &plane;
                handles.push(scope.spawn(move || {
                    start.wait();
                    shared
                        .load_or_share(plane, || {
                            loads.fetch_add(1, Ordering::AcqRel);
                            Resident::load_plane(files, plane, ThpAdvice::Default, None)
                        })
                        .unwrap()
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(loads.load(Ordering::Acquire), 1);
        assert_eq!(results.iter().filter(|(_, fresh)| *fresh).count(), 1);
        for (resident, _) in &results[1..] {
            assert!(Arc::ptr_eq(&results[0].0, resident));
        }

        // Error from the single-flight loader wakes all waiting peers without re-reading.
        let failing = Arc::new(ResidentPlanes::new());
        let err_loads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let entered = Arc::new(std::sync::Barrier::new(2));
        std::thread::scope(|scope| {
            let f0 = Arc::clone(&failing);
            let e0 = Arc::clone(&entered);
            let c0 = Arc::clone(&err_loads);
            let p = &plane;
            let h0 = scope.spawn(move || {
                f0.load_or_share(p, || {
                    c0.fetch_add(1, Ordering::AcqRel);
                    e0.wait();
                    std::thread::sleep(std::time::Duration::from_millis(10));
                    Err("injected plane read failure".into())
                })
            });
            entered.wait();
            let r1 = failing.load_or_share(p, || {
                err_loads.fetch_add(1, Ordering::AcqRel);
                Err("unexpected retry".into())
            });
            assert!(h0.join().unwrap().is_err());
            assert!(r1.is_err());
        });
        assert_eq!(err_loads.load(Ordering::Acquire), 1);

        // Panic in the loader releases waiting peers via PanicGuard instead of deadlocking.
        let panicking = Arc::new(ResidentPlanes::new());
        let entered = Arc::new(std::sync::Barrier::new(2));
        std::thread::scope(|scope| {
            let p0 = Arc::clone(&panicking);
            let e0 = Arc::clone(&entered);
            let plane_ref = &plane;
            let h0 = scope.spawn(move || {
                let _ = p0.load_or_share(plane_ref, || {
                    e0.wait();
                    std::thread::sleep(std::time::Duration::from_millis(10));
                    panic!("injected loader panic");
                });
            });
            entered.wait();
            let waiter = panicking.load_or_share(plane_ref, || unreachable!());
            assert!(h0.join().is_err());
            assert!(waiter.is_err());
        });

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn from_files_sharing_deduplicates_resident_scale_planes_on_disk_reader() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-shared-scales-{}.bin",
            std::process::id()
        ));
        let mut bytes = vec![0u8; 4096 * 3];
        for (idx, b) in bytes[4096..8192].iter_mut().enumerate() {
            *b = (idx % 251) as u8;
        }
        for (idx, b) in bytes[8192..12288].iter_mut().enumerate() {
            *b = ((idx * 7) % 251) as u8;
        }
        std::fs::write(&path, &bytes).unwrap();
        let files = [Arc::new(open_file(&path).unwrap())];
        let planes = Planes::two(
            Plane::single(0, 4096, 16 * 256, 256),
            Plane::single(0, 8192, 16 * 8, 8),
        );

        let shared_scales = ResidentPlanes::new();
        let stats0 = Arc::new(Stats::default());
        let stats1 = Arc::new(Stats::default());
        let d0 = Reader::from_files_sharing(
            &files,
            &planes,
            false,
            0,
            4,
            stats0.clone(),
            1,
            true,
            ThpAdvice::Default,
            None,
            &shared_scales,
        )
        .unwrap();
        let d1 = Reader::from_files_sharing(
            &files,
            &planes,
            false,
            0,
            4,
            stats1.clone(),
            1,
            true,
            ThpAdvice::Default,
            None,
            &shared_scales,
        )
        .unwrap();
        assert_eq!(shared_scales.len(), 1);
        match (&d0.data, &d1.data) {
            (Data::Disk(a), Data::Disk(b)) => {
                assert!(Arc::ptr_eq(
                    a.resident_scales.as_ref().unwrap(),
                    b.resident_scales.as_ref().unwrap(),
                ));
            }
            _ => panic!("expected Data::Disk readers"),
        }
        assert_eq!(
            stats0.resident_scale_bytes.load(Ordering::Relaxed),
            planes.scales.as_ref().unwrap().resident_bytes().unwrap() as u64
        );
        assert_eq!(stats1.resident_scale_bytes.load(Ordering::Relaxed), 0);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn load_resident_scale_plane_deduplicates_and_charges_stats_once() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-scale-helper-{}.bin",
            std::process::id()
        ));
        let mut bytes = vec![0u8; 4096 * 2];
        for (idx, b) in bytes[4096..8192].iter_mut().enumerate() {
            *b = ((idx * 11) % 251) as u8;
        }
        std::fs::write(&path, &bytes).unwrap();
        let files = [Arc::new(open_file(&path).unwrap())];
        let scale_plane = Plane::single(0, 4096, 16 * 8, 8);

        let shared_scales = ResidentPlanes::new();
        let stats0 = Stats::default();
        let stats1 = Stats::default();
        let s0 = load_resident_scale_plane(
            &files,
            &scale_plane,
            ThpAdvice::Default,
            None,
            &shared_scales,
            &stats0,
        )
        .unwrap();
        let s1 = load_resident_scale_plane(
            &files,
            &scale_plane,
            ThpAdvice::Default,
            None,
            &shared_scales,
            &stats1,
        )
        .unwrap();
        assert_eq!(shared_scales.len(), 1);
        assert!(Arc::ptr_eq(&s0, &s1));
        assert_eq!(
            stats0.resident_scale_bytes.load(Ordering::Relaxed),
            scale_plane.resident_bytes().unwrap() as u64
        );
        assert_eq!(stats1.resident_scale_bytes.load(Ordering::Relaxed), 0);

        let _ = std::fs::remove_file(&path);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn from_files_sharing_mapped_deduplicates_and_gathers_single_and_multi_segment() {
        let dir = std::env::temp_dir().join(format!(
            "helios-engram-mapped-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let w_bytes = 256usize;
        let s_bytes = 8usize;
        let rows_a = 1200usize;
        let rows_b = 1100usize;
        let total_rows = rows_a + rows_b; // 2300 >= PARALLEL_GATHER_MIN_ROWS (2048)
        let pad_off = 4096 + 128; // intentionally non-page-aligned offset

        let mut file0_data = vec![0u8; pad_off + total_rows * w_bytes + 4096];
        for row in 0..total_rows {
            let start = pad_off + row * w_bytes;
            for b in 0..w_bytes {
                file0_data[start + b] = ((row * 31 + b * 7) % 251) as u8;
            }
        }
        let mut file1_data = vec![0u8; 4096 + total_rows * s_bytes + 4096];
        for row in 0..total_rows {
            let start = 4096 + row * s_bytes;
            for b in 0..s_bytes {
                file1_data[start + b] = ((row * 17 + b * 13 + 5) % 241) as u8;
            }
        }
        let p0 = dir.join("weights.bin");
        let p1 = dir.join("scales.bin");
        std::fs::write(&p0, &file0_data).unwrap();
        std::fs::write(&p1, &file1_data).unwrap();

        // Open with O_DIRECT (matching production Model::load handles) to confirm Linux mmap
        // serves page-cached reads cleanly over O_DIRECT descriptors.
        let files = [
            Arc::new(open_file(&p0).unwrap()),
            Arc::new(open_file(&p1).unwrap()),
        ];

        // 1. Single-segment mapped weights + resident scales deduplicated across 4 ranks.
        let single_planes = Planes::two(
            Plane::single(0, pad_off as u64, total_rows * w_bytes, w_bytes),
            Plane::single(1, 4096, total_rows * s_bytes, s_bytes),
        );
        let shared = ResidentPlanes::new();
        let mut readers = Vec::new();
        let mut stats_list = Vec::new();
        for _ in 0..4 {
            let stats = Arc::new(Stats::default());
            let r = Reader::from_files_sharing_mapped(
                &files,
                &single_planes,
                false,
                true,
                0,
                total_rows,
                stats.clone(),
                1,
                true,
                ThpAdvice::Default,
                None,
                &shared,
            )
            .unwrap();
            readers.push(r);
            stats_list.push(stats);
        }
        assert_eq!(shared.mapped_len(), 1);
        assert_eq!(shared.len(), 1);
        assert_eq!(
            stats_list[0].resident_scale_bytes.load(Ordering::Relaxed),
            single_planes.scales.as_ref().unwrap().resident_bytes().unwrap() as u64
        );
        for s in &stats_list[1..] {
            assert_eq!(s.resident_scale_bytes.load(Ordering::Relaxed), 0);
        }

        // Gather 2300 rows (triggers parallel + AVX2 streaming on 32B-aligned buffer) with -1 sentinels.
        let ids: Vec<i64> = (0..total_rows)
            .map(|i| if i % 19 == 0 { -1 } else { ((i * 997) % total_rows) as i64 })
            .collect();
        let out_bytes = ids.len() * (w_bytes + s_bytes);
        let aligned_raw = Aligned::new(out_bytes + 64).unwrap();
        let aligned_out = unsafe { std::slice::from_raw_parts_mut(aligned_raw.0 as *mut u8, out_bytes) };
        let pending = readers[0]
            .gather_into_output(&single_planes, &ids, aligned_out)
            .unwrap();
        assert!(!pending);
        assert_eq!(stats_list[0].disk_reads.load(Ordering::Relaxed), 0);
        assert_eq!(stats_list[0].cache_bytes.load(Ordering::Relaxed), 0);

        let scale_base = ids.len() * w_bytes;
        for (pos, &id) in ids.iter().enumerate() {
            let w_got = &aligned_out[pos * w_bytes..(pos + 1) * w_bytes];
            let s_got = &aligned_out[scale_base + pos * s_bytes..scale_base + (pos + 1) * s_bytes];
            if id < 0 {
                assert!(w_got.iter().all(|&v| v == 0));
                assert!(s_got.iter().all(|&v| v == 0));
            } else {
                let row = id as usize;
                assert_eq!(w_got, &file0_data[pad_off + row * w_bytes..pad_off + (row + 1) * w_bytes]);
                assert_eq!(s_got, &file1_data[4096 + row * s_bytes..4096 + (row + 1) * s_bytes]);
            }
        }

        // 2. Multi-segment mapped weights parity check (including unaligned output slice).
        let multi_planes = Planes::two(
            Plane::from_segments(
                vec![
                    PlaneSegment {
                        file: 0,
                        offset: pad_off as u64,
                        nbytes: rows_a * w_bytes,
                    },
                    PlaneSegment {
                        file: 0,
                        offset: (pad_off + rows_a * w_bytes) as u64,
                        nbytes: rows_b * w_bytes,
                    },
                ],
                w_bytes,
            )
            .unwrap(),
            Plane::single(1, 4096, total_rows * s_bytes, s_bytes),
        );
        let mut multi_reader = Reader::from_files_sharing_mapped(
            &files,
            &multi_planes,
            false,
            true,
            0,
            total_rows,
            Arc::new(Stats::default()),
            1,
            true,
            ThpAdvice::Default,
            None,
            &shared,
        )
        .unwrap();
        let mut unaligned_buf = vec![0u8; out_bytes + 7];
        multi_reader
            .gather_into_output(&multi_planes, &ids, &mut unaligned_buf[3..3 + out_bytes])
            .unwrap();
        assert_eq!(&unaligned_buf[3..3 + out_bytes], aligned_out);

        drop(readers);
        drop(multi_reader);
        drop(shared);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn mapped_plane_pending_unaccounted_bytes_tracks_mlock_progress_and_saturates_at_zero() {
        // Synthetic accounting: tracks partial, full, and page-rounded (> total_nbytes) mlock.
        let total = 91u64 << 30;
        let plane = MappedPlane::for_accounting_test(total, 0);
        assert_eq!(plane.pending_unaccounted_bytes(), total);
        plane.set_mlocked_bytes_for_test(40u64 << 30);
        assert_eq!(plane.pending_unaccounted_bytes(), 51u64 << 30);
        plane.set_mlocked_bytes_for_test(total);
        assert_eq!(plane.pending_unaccounted_bytes(), 0);
        // Page-aligned `map_len` can slightly exceed `total_nbytes`; saturates cleanly at 0.
        plane.set_mlocked_bytes_for_test(total + 4096);
        assert_eq!(plane.pending_unaccounted_bytes(), 0);

        // Live `Reader::from_files_sharing_mapped`: shares one `Arc<MappedPlane>` across 4 ranks
        // and exposes bounded unaccounted bytes (`<= plane.nbytes`).
        let dir = std::env::temp_dir().join(format!(
            "helios-engram-mapped-pending-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let w_bytes = 256usize;
        let rows = 64usize;
        let nbytes = rows * w_bytes;
        let p0 = dir.join("weights.bin");
        std::fs::write(&p0, vec![0x3Cu8; nbytes]).unwrap();
        let files = [Arc::new(open_file(&p0).unwrap())];
        let planes = Planes::single(Plane::single(0, 0, nbytes, w_bytes));
        let shared = ResidentPlanes::new();
        let readers: Vec<_> = (0..4)
            .map(|_| {
                Reader::from_files_sharing_mapped(
                    &files,
                    &planes,
                    false,
                    true,
                    0,
                    rows,
                    Arc::new(Stats::default()),
                    1,
                    false,
                    ThpAdvice::Default,
                    None,
                    &shared,
                )
                .unwrap()
            })
            .collect();
        let p_ref = readers[0]
            .mapped_plane()
            .expect("mapped reader must expose MappedPlane");
        for r in &readers[1..] {
            let other = r.mapped_plane().expect("rank reader must share MappedPlane");
            assert!(Arc::ptr_eq(&p_ref, &other));
        }
        assert!(p_ref.pending_unaccounted_bytes() <= nbytes as u64);
        drop(readers);
        drop(p_ref);
        drop(shared);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn mapped_plane_rejects_truncated_file_disabled_scales_and_mismatched_geometry() {
        let dir = std::env::temp_dir().join(format!(
            "helios-engram-mapped-checks-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let w_bytes = 256usize;
        let s_bytes = 8usize;
        let rows = 64usize;
        let p0 = dir.join("weights.bin");
        let p1 = dir.join("scales.bin");
        // Write weights file short by one row to exercise truncation check.
        std::fs::write(&p0, vec![0x5Au8; (rows - 1) * w_bytes]).unwrap();
        std::fs::write(&p1, vec![0xA5u8; rows * s_bytes]).unwrap();
        let files = [
            Arc::new(open_file(&p0).unwrap()),
            Arc::new(open_file(&p1).unwrap()),
        ];

        // 1. Truncated backing file is rejected before mmap (preventing SIGBUS).
        let planes = Planes::two(
            Plane::single(0, 0, rows * w_bytes, w_bytes),
            Plane::single(1, 0, rows * s_bytes, s_bytes),
        );
        let err = MappedPlane::map_plane(&files, &planes.weights, None, None)
            .err()
            .expect("truncated file must be rejected");
        assert!(
            err.to_string().contains("exceeds backing file size"),
            "unexpected truncation error: {err}"
        );

        // Extend weights file to full length and re-open.
        std::fs::write(&p0, vec![0x5Au8; rows * w_bytes]).unwrap();
        let files = [
            Arc::new(open_file(&p0).unwrap()),
            Arc::new(open_file(&p1).unwrap()),
        ];

        // 2. Mapped weights with scale plane reject `resident_scales = false`.
        let shared = ResidentPlanes::new();
        let err = Reader::from_files_sharing_mapped(
            &files,
            &planes,
            false,
            true,
            0,
            rows,
            Arc::new(Stats::default()),
            1,
            false,
            ThpAdvice::Default,
            None,
            &shared,
        )
        .err()
        .expect("map_weights with scales and resident_scales=false must be rejected");
        assert!(
            err.to_string().contains("resident scale"),
            "unexpected resident_scales error: {err}"
        );

        // 3. Mapped weights without scale plane still allow `resident_scales = false`.
        let no_scale_planes = Planes::single(Plane::single(0, 0, rows * w_bytes, w_bytes));
        let mut reader = Reader::from_files_sharing_mapped(
            &files,
            &no_scale_planes,
            false,
            true,
            0,
            rows,
            Arc::new(Stats::default()),
            1,
            false,
            ThpAdvice::Default,
            None,
            &shared,
        )
        .unwrap();

        // 4. Local precondition checks reject mismatched row width or oversized plane geometry.
        let wrong_width = Planes::single(Plane::single(0, 0, rows * 128, 128));
        let mut out = vec![0u8; 128];
        assert!(reader.gather_into_output(&wrong_width, &[0], &mut out).is_err());

        let too_many_rows = Planes::single(Plane::single(0, 0, (rows + 1) * w_bytes, w_bytes));
        let mut out = vec![0u8; w_bytes];
        assert!(reader.gather_into_output(&too_many_rows, &[0], &mut out).is_err());

        drop(reader);
        drop(shared);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn mlock_admission_enforces_rlimit_vmlck_cumulative_reservation_cap_and_headroom() {
        let status_no_cap = "\
Name:\tflare-cli
VmSize:\t  102400 kB
VmLck:\t  524288 kB
CapEff:\t0000000000000000
";
        assert_eq!(
            parse_proc_status_vm_lck_and_cap_ipc_lock(status_no_cap),
            (512 << 20, false)
        );

        let status_with_cap = "\
VmLck:\t   1024 kB
CapEff:\t0000000000004000
";
        assert_eq!(
            parse_proc_status_vm_lck_and_cap_ipc_lock(status_with_cap),
            (1 << 20, true)
        );

        const GIB: u64 = 1 << 30;
        // Missing live headroom always refuses mlock.
        assert!(!mlock_admission_allowed(
            10 * GIB,
            u64::MAX,
            true,
            0,
            0,
            true,
            None,
        ));
        // Finite RLIMIT_MEMLOCK respects both VmLck and cumulative in-flight reservations.
        assert!(mlock_admission_allowed(
            4 * GIB,
            10 * GIB,
            false,
            2 * GIB,
            4 * GIB,
            false,
            Some(64 * GIB),
        ));
        assert!(!mlock_admission_allowed(
            7 * GIB,
            10 * GIB,
            false,
            2 * GIB,
            4 * GIB,
            false,
            Some(64 * GIB),
        ));
        // CAP_IPC_LOCK bypasses finite RLIMIT_MEMLOCK, but still enforces live headroom reserve.
        assert!(mlock_admission_allowed(
            10 * GIB,
            64 << 10,
            false,
            0,
            0,
            true,
            Some(64 * GIB),
        ));
        // Live headroom reserve = max(available / 8, 16 GiB). With 100 GiB available and
        // 80 GiB in-flight reservation (0 VmLck yet), 10 GiB more leaves < 16 GiB reserve.
        assert!(!mlock_admission_allowed(
            10 * GIB,
            u64::MAX,
            true,
            0,
            80 * GIB,
            true,
            Some(100 * GIB),
        ));
        // With 256 GiB available (reserve = 32 GiB), 183 GiB + 0 in-flight + 32 GiB = 215 GiB <= 256 GiB.
        assert!(mlock_admission_allowed(
            183 * GIB,
            u64::MAX,
            true,
            0,
            0,
            false,
            Some(256 * GIB),
        ));
        // Second 183 GiB plane cannot also lock on 256 GiB host once first 183 GiB is reserved.
        assert!(!mlock_admission_allowed(
            183 * GIB,
            u64::MAX,
            true,
            0,
            183 * GIB,
            false,
            Some(256 * GIB),
        ));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn gather_pool_handles_concurrent_multirank_fused_gathers_and_reuses_workers() {
        let dir = std::env::temp_dir().join(format!(
            "helios-engram-pool-concurrent-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let w_bytes = 256usize;
        let s_bytes = 8usize;
        let total_rows = 4096usize;
        let mut weights_data = vec![0u8; total_rows * w_bytes];
        for row in 0..total_rows {
            for b in 0..w_bytes {
                weights_data[row * w_bytes + b] = ((row * 37 + b * 11) % 251) as u8;
            }
        }
        let mut scales_data = vec![0u8; total_rows * s_bytes];
        for row in 0..total_rows {
            for b in 0..s_bytes {
                scales_data[row * s_bytes + b] = ((row * 19 + b * 3 + 7) % 241) as u8;
            }
        }
        let pw = dir.join("weights.bin");
        let ps = dir.join("scales.bin");
        std::fs::write(&pw, &weights_data).unwrap();
        std::fs::write(&ps, &scales_data).unwrap();
        let files = [
            Arc::new(open_file(&pw).unwrap()),
            Arc::new(open_file(&ps).unwrap()),
        ];
        let planes = Planes::two(
            Plane::from_segments(
                vec![
                    PlaneSegment {
                        file: 0,
                        offset: 0,
                        nbytes: 2048 * w_bytes,
                    },
                    PlaneSegment {
                        file: 0,
                        offset: (2048 * w_bytes) as u64,
                        nbytes: 2048 * w_bytes,
                    },
                ],
                w_bytes,
            )
            .unwrap(),
            Plane::single(1, 0, total_rows * s_bytes, s_bytes),
        );
        let shared = ResidentPlanes::new();
        let mut readers: Vec<Reader> = (0..4)
            .map(|_| {
                Reader::from_files_sharing_mapped(
                    &files,
                    &planes,
                    false,
                    true,
                    0,
                    total_rows,
                    Arc::new(Stats::default()),
                    1,
                    true,
                    ThpAdvice::Default,
                    None,
                    &shared,
                )
                .unwrap()
            })
            .collect();

        let weights_ref = &weights_data;
        let scales_ref = &scales_data;
        let planes_ref = &planes;
        std::thread::scope(|scope| {
            for (rank, reader) in readers.iter_mut().enumerate() {
                scope.spawn(move || {
                    let gather_rows = 3072usize;
                    let ids: Vec<i64> = (0..gather_rows)
                        .map(|i| {
                            if (i + rank) % 23 == 0 {
                                -1
                            } else {
                                ((i * 73 + rank * 19) % total_rows) as i64
                            }
                        })
                        .collect();
                    let out_bytes = gather_rows * (w_bytes + s_bytes);
                    let aligned_raw = Aligned::new(out_bytes + 64).unwrap();
                    let out = unsafe {
                        std::slice::from_raw_parts_mut(aligned_raw.0 as *mut u8, out_bytes)
                    };
                    for _ in 0..20 {
                        assert!(!reader.gather_into_output(planes_ref, &ids, out).unwrap());
                    }
                    let scale_base = gather_rows * w_bytes;
                    for (pos, &id) in ids.iter().enumerate() {
                        let w_got = &out[pos * w_bytes..(pos + 1) * w_bytes];
                        let s_got =
                            &out[scale_base + pos * s_bytes..scale_base + (pos + 1) * s_bytes];
                        if id < 0 {
                            assert!(w_got.iter().all(|&v| v == 0));
                            assert!(s_got.iter().all(|&v| v == 0));
                        } else {
                            let row = id as usize;
                            assert_eq!(w_got, &weights_ref[row * w_bytes..(row + 1) * w_bytes]);
                            assert_eq!(s_got, &scales_ref[row * s_bytes..(row + 1) * s_bytes]);
                        }
                    }
                });
            }
        });
        drop(readers);
        drop(shared);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gather_pool_propagates_worker_panic_and_recovers_cleanly() {
        let pool = GatherPool::new(
            #[cfg(target_os = "linux")]
            None,
        );
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.parallel_for(2048, 256, |start, end| {
                if (start..end).contains(&512) {
                    panic!("synthetic gather panic");
                }
            });
        }));
        assert!(panicked.is_err());

        // Subsequent jobs on the same pool must complete cleanly without deadlocking.
        let sum = AtomicU64::new(0);
        pool.parallel_for(2048, 256, |start, end| {
            let local: u64 = (start..end).map(|i| i as u64).sum();
            sum.fetch_add(local, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 2047 * 2048 / 2);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn resident_planes_none_numa_target_does_not_inherit_caller_single_cpu_pin() {
        let Some(baseline) = crate::engram::numa::allowed_cpus() else {
            return;
        };
        if baseline.len() < 2 {
            return;
        }
        // Construct `ResidentPlanes` on the unpinned process thread (multi-NUMA `None`).
        let shared = ResidentPlanes::with_numa_target(None);
        assert_eq!(shared.warm_cpus(), Some(baseline.as_slice()));
        let pool = shared.gather_pool();
        let single_cpu = vec![baseline[0]];
        // Simulate a rank worker thread pinned to a single CPU lazily starting the shared pool.
        let helper_masks = Mutex::new(Vec::<Vec<usize>>::new());
        std::thread::scope(|scope| {
            let pool_ref = &pool;
            let masks_ref = &helper_masks;
            let single_ref = &single_cpu;
            scope.spawn(move || {
                assert!(crate::engram::numa::pin_current_thread(single_ref));
                let caller_tid = std::thread::current().id();
                for _ in 0..8 {
                    pool_ref.parallel_for(4096, 256, |_start, _end| {
                        if std::thread::current().id() == caller_tid {
                            std::thread::sleep(Duration::from_millis(2));
                        } else if let Some(cpus) = crate::engram::numa::allowed_cpus() {
                            masks_ref.lock().unwrap().push(cpus);
                        }
                    });
                    if !masks_ref.lock().unwrap().is_empty() {
                        break;
                    }
                }
            });
        });
        let observed = helper_masks.into_inner().unwrap();
        assert!(
            !observed.is_empty(),
            "expected at least one helper worker to participate in parallel gather"
        );
        for cpus in observed {
            assert_eq!(
                cpus, baseline,
                "shared gather worker must restore process-baseline CPUs instead of inheriting caller pin"
            );
        }
    }

    #[test]
    fn sorted_run_end_matches_partition_point_across_run_lengths() {
        let mut requests = Vec::new();
        let mut row = 0usize;
        for (idx, run_len) in [1usize, 1, 2, 3, 7, 8, 9, 10, 16, 1, 64, 512, 1, 8, 9]
            .into_iter()
            .enumerate()
        {
            let id = idx as i64 * 17;
            for _ in 0..run_len {
                requests.push((id, row));
                row += 1;
            }
        }
        let mut begin = 0usize;
        while begin < requests.len() {
            let id = requests[begin].0;
            let expected = begin + requests[begin..].partition_point(|&(next, _)| next == id);
            let actual = sorted_run_end(&requests, begin, id);
            assert_eq!(actual, expected, "mismatch at begin={begin} id={id}");
            begin = actual;
        }
    }

    #[test]
    fn cached_gather_and_resident_scales_parity_across_pool_thresholds() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-pool-parity-{}.bin",
            std::process::id()
        ));
        let total_rows = 4096usize;
        let w_bytes = 256usize;
        let s_bytes = 8usize;
        let row_bytes = w_bytes + s_bytes;
        let weights_data: Vec<u8> = (0..total_rows * w_bytes)
            .map(|i| (i.wrapping_mul(37).wrapping_add(i / 97)) as u8)
            .collect();
        let scales_data: Vec<u8> = (0..total_rows * s_bytes)
            .map(|i| (i.wrapping_mul(53).wrapping_add(i / 41)) as u8)
            .collect();
        std::fs::write(&path, &scales_data).unwrap();
        let scale_file = open_file(&path).unwrap();
        let scale_plane = Plane::single(0, 0, scales_data.len(), s_bytes);
        let resident_scales = Resident::load(&scale_file, &scale_plane).unwrap();

        let pool = GatherPool::for_current_process();
        // Size cache at 25% load (`total_rows * 4` slots) so every row lands without collision eviction.
        let mut cache = RowCache::new(64 << 20, total_rows * 4, row_bytes).unwrap();
        for row in 0..total_rows {
            let w = &weights_data[row * w_bytes..(row + 1) * w_bytes];
            let s = &scales_data[row * s_bytes..(row + 1) * s_bytes];
            let ins = cache.insert(row as i64, w, s);
            assert!(ins.added && !ins.evicted);
        }

        for &batch_rows in &[128usize, 512, 1024, 2048, 3072, 10_000] {
            let ids: Vec<i64> = (0..batch_rows)
                .map(|i| {
                    if i % 31 == 0 {
                        -1
                    } else if i % 19 == 0 {
                        7
                    } else {
                        ((i * 53 + 11) % total_rows) as i64
                    }
                })
                .collect();

            let scale_base = batch_rows * w_bytes;
            let mut expected = vec![0u8; batch_rows * row_bytes];
            for (pos, &id) in ids.iter().enumerate() {
                if id >= 0 {
                    let r = id as usize;
                    expected[pos * w_bytes..(pos + 1) * w_bytes]
                        .copy_from_slice(&weights_data[r * w_bytes..(r + 1) * w_bytes]);
                    expected[scale_base + pos * s_bytes..scale_base + (pos + 1) * s_bytes]
                        .copy_from_slice(&scales_data[r * s_bytes..(r + 1) * s_bytes]);
                }
            }

            // 1. Pooled `copy_cached_hits` driven by `sorted_run_end` + `RowCache::get`.
            let mut actual = vec![0x5Au8; batch_rows * row_bytes];
            let mut requests = Vec::with_capacity(batch_rows);
            for (pos, &id) in ids.iter().enumerate() {
                if id < 0 {
                    actual[pos * w_bytes..(pos + 1) * w_bytes].fill(0);
                    actual[scale_base + pos * s_bytes..scale_base + (pos + 1) * s_bytes].fill(0);
                } else {
                    requests.push((id, pos));
                }
            }
            requests.sort_unstable_by_key(|&(id, _)| id);
            let mut hit_groups = Vec::with_capacity(requests.len());
            let mut begin = 0usize;
            while begin < requests.len() {
                let id = requests[begin].0;
                let end = sorted_run_end(&requests, begin, id);
                let payload = cache.get(id).expect("pre-populated row must hit");
                hit_groups.push((payload.as_ptr() as usize, begin, end));
                begin = end;
            }
            copy_cached_hits(
                &pool,
                &hit_groups,
                &requests,
                &mut actual,
                w_bytes,
                s_bytes,
                batch_rows,
            );
            assert_eq!(
                actual, expected,
                "copy_cached_hits mismatch at {batch_rows}"
            );

            // 2. Pooled `gather_resident_scales` matches scalar `gather_scales_slice`
            //    and leaves any trailing padded slice bytes untouched.
            let mut actual_scales = vec![0x3Cu8; batch_rows * s_bytes];
            gather_resident_scales(&pool, &resident_scales, s_bytes, &ids, &mut actual_scales);
            assert_eq!(
                actual_scales,
                &expected[scale_base..],
                "gather_resident_scales mismatch at {batch_rows}"
            );
            let pad_bytes = 64usize;
            let mut padded_scales = vec![0xA5u8; batch_rows * s_bytes + pad_bytes];
            gather_resident_scales(&pool, &resident_scales, s_bytes, &ids, &mut padded_scales);
            assert_eq!(
                &padded_scales[..batch_rows * s_bytes],
                &expected[scale_base..],
                "padded gather_resident_scales payload mismatch at {batch_rows}"
            );
            assert!(
                padded_scales[batch_rows * s_bytes..]
                    .iter()
                    .all(|&b| b == 0xA5),
                "padded gather_resident_scales clobbered trailing bytes at {batch_rows}"
            );
        }
        std::fs::remove_file(&path).unwrap();

        // 3. `sorted_run_end` galloping search matches `partition_point` across run lengths
        //    from 1 through 1024 (covering every power-of-two gallop boundary).
        let run_lengths = [
            1usize, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257, 1024,
        ];
        let mut reqs = Vec::new();
        for (key, &run_len) in run_lengths.iter().enumerate() {
            for copy in 0..run_len {
                reqs.push((key as i64, copy));
            }
        }
        let mut begin = 0usize;
        while begin < reqs.len() {
            let id = reqs[begin].0;
            let expected_end = begin + reqs[begin..].partition_point(|&(next, _)| next == id);
            let actual_end = sorted_run_end(&reqs, begin, id);
            assert_eq!(
                actual_end, expected_end,
                "sorted_run_end mismatch at id={id}"
            );
            begin = actual_end;
        }

        // 4. Verify 32-byte scale rows (AVX2 streaming path) with padded tail and both
        //    32-byte-aligned and intentionally unaligned output slices.
        let wide_path = std::env::temp_dir().join(format!(
            "helios-engram-pool-parity-wide-{}.bin",
            std::process::id()
        ));
        let wide_s_bytes = 32usize;
        let wide_rows = 256usize;
        let wide_data: Vec<u8> = (0..wide_rows * wide_s_bytes)
            .map(|i| (i.wrapping_mul(31) ^ 0x5A) as u8)
            .collect();
        std::fs::write(&wide_path, &wide_data).unwrap();
        let wide_file = open_file(&wide_path).unwrap();
        let wide_plane = Plane::single(0, 0, wide_data.len(), wide_s_bytes);
        let wide_resident = Resident::load(&wide_file, &wide_plane).unwrap();
        let wide_ids: Vec<i64> = (0..2560usize)
            .map(|i| {
                if i % 17 == 0 {
                    -1
                } else {
                    (i % wide_rows) as i64
                }
            })
            .collect();
        let wide_needed = wide_ids.len() * wide_s_bytes; // 81,920 B >= PARALLEL_RESIDENT_SCALE_MIN_BYTES
        for offset in [0usize, 1usize] {
            let mut raw = vec![0x7Eu8; 32 + offset + wide_needed + 77];
            let base_align = (32 - (raw.as_ptr() as usize % 32)) % 32;
            let start = base_align + offset;
            let end = start + wide_needed + 77;
            if offset == 0 {
                #[cfg(target_arch = "x86_64")]
                let has_avx2 = std::is_x86_feature_detected!("avx2");
                #[cfg(not(target_arch = "x86_64"))]
                let has_avx2 = false;
                if has_avx2 {
                    assert_eq!(
                        raw[start..end].as_ptr() as usize % 32,
                        0,
                        "offset=0 wide test slice must be 32-byte aligned to exercise AVX2 _mm256_stream_si256"
                    );
                } else {
                    assert_eq!(
                        raw[start..end].as_ptr() as usize % 32,
                        0,
                        "offset=0 wide test slice must be 32-byte aligned (scalar gather path on non-AVX2 host)"
                    );
                }
            } else {
                assert_ne!(
                    raw[start..end].as_ptr() as usize % 32,
                    0,
                    "offset=1 wide test slice must be unaligned to exercise scalar fallback"
                );
            }
            gather_resident_scales(
                &pool,
                &wide_resident,
                wide_s_bytes,
                &wide_ids,
                &mut raw[start..end],
            );
            for (pos, &id) in wide_ids.iter().enumerate() {
                let dst = &raw[start + pos * wide_s_bytes..start + (pos + 1) * wide_s_bytes];
                if id < 0 {
                    assert!(dst.iter().all(|&b| b == 0));
                } else {
                    let r = id as usize;
                    assert_eq!(dst, &wide_data[r * wide_s_bytes..(r + 1) * wide_s_bytes]);
                }
            }
            assert!(raw[start + wide_needed..end].iter().all(|&b| b == 0x7E));
            assert!(raw[..start].iter().all(|&b| b == 0x7E));
        }
        std::fs::remove_file(&wide_path).unwrap();
    }

    #[test]
    #[ignore = "CPU release microbenchmark for GatherPool copy_cached_hits, resident scales, and sorted_run_end A/B"]
    fn bench_cached_hit_gather_and_run_grouping_ab() {
        use std::hint::black_box;

        fn legacy_thread_count(work_items: usize) -> usize {
            if work_items < PARALLEL_GATHER_MIN_ROWS {
                return 1;
            }
            std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1)
                .clamp(1, 16)
                .min(work_items.div_ceil(PARALLEL_GATHER_MIN_ROWS / 2))
        }

        fn legacy_copy_cached_hits(
            hits: &[(usize, usize, usize)],
            requests: &[(i64, usize)],
            output: &mut [u8],
            weights: usize,
            scales: usize,
            total_rows: usize,
        ) {
            let scale_base = total_rows * weights;
            let output_base = output.as_mut_ptr() as usize;
            let threads = legacy_thread_count(hits.len());
            if threads <= 1 {
                copy_cached_hits_slice(hits, requests, output_base, scale_base, weights, scales);
                return;
            }
            let chunk = hits.len().div_ceil(threads);
            std::thread::scope(|scope| {
                let mut parts = hits.chunks(chunk);
                let first = parts.next().unwrap_or(&[]);
                for part in parts {
                    scope.spawn(move || {
                        copy_cached_hits_slice(
                            part,
                            requests,
                            output_base,
                            scale_base,
                            weights,
                            scales,
                        );
                    });
                }
                copy_cached_hits_slice(first, requests, output_base, scale_base, weights, scales);
            });
        }

        fn legacy_gather_scales(data: &[u8], row_bytes: usize, ids: &[i64], output: &mut [u8]) {
            let threads = legacy_thread_count(ids.len());
            if threads <= 1 {
                gather_scales_slice(data, row_bytes, ids, output);
                return;
            }
            let chunk_rows = ids.len().div_ceil(threads);
            std::thread::scope(|scope| {
                let mut id_chunks = ids.chunks(chunk_rows);
                let mut out_chunks = output.chunks_mut(chunk_rows * row_bytes);
                let first_ids = id_chunks.next().unwrap_or(&[]);
                let first_out = out_chunks.next().unwrap_or(&mut []);
                for (id_chunk, out_chunk) in id_chunks.zip(out_chunks) {
                    scope.spawn(move || gather_scales_slice(data, row_bytes, id_chunk, out_chunk));
                }
                gather_scales_slice(data, row_bytes, first_ids, first_out);
            });
        }

        // Part A: sorted_run_end vs partition_point across 4096-row sorted request arrays.
        for (label, unique_keys) in [
            ("run_group_unique_heavy_3072u", 3072usize),
            ("run_group_mixed_1024u", 1024usize),
            ("run_group_dup_heavy_64u", 64usize),
        ] {
            let mut requests: Vec<(i64, usize)> = (0..4096usize)
                .map(|r| (((r * 197 + 13) % unique_keys) as i64, r))
                .collect();
            requests.sort_unstable_by_key(|&(id, _)| id);

            let iters = 2_000usize;
            let mut ref_runs = [0u128; 3];
            let mut opt_runs = [0u128; 3];
            for run in 0..3 {
                let t0 = Instant::now();
                let mut acc = 0usize;
                for _ in 0..iters {
                    let mut begin = 0usize;
                    while begin < requests.len() {
                        let id = requests[begin].0;
                        let end =
                            begin + requests[begin..].partition_point(|&(next, _)| next == id);
                        acc = acc.wrapping_add(end);
                        begin = end;
                    }
                }
                black_box(acc);
                ref_runs[run] = t0.elapsed().as_nanos();

                let t1 = Instant::now();
                let mut acc2 = 0usize;
                for _ in 0..iters {
                    let mut begin = 0usize;
                    while begin < requests.len() {
                        let id = requests[begin].0;
                        let end = sorted_run_end(&requests, begin, id);
                        acc2 = acc2.wrapping_add(end);
                        begin = end;
                    }
                }
                black_box(acc2);
                opt_runs[run] = t1.elapsed().as_nanos();
                assert_eq!(acc, acc2);
            }
            ref_runs.sort_unstable();
            opt_runs.sort_unstable();
            let ref_us = ref_runs[1] as f64 / (iters as f64 * 1_000.0);
            let opt_us = opt_runs[1] as f64 / (iters as f64 * 1_000.0);
            eprintln!(
                "BENCH_ENGRAM {label}: ref_med={ref_us:.2}us opt_med={opt_us:.2}us speedup={:.2}x",
                ref_us / opt_us
            );
        }

        // Part B: copy_cached_hits (GatherPool vs std::thread::scope) across wave sizes.
        let pool = GatherPool::for_current_process();
        // Warm pool threads so steady-state dispatch latency is measured.
        pool.parallel_for(4096, GATHER_POOL_MIN_CHUNK_ROWS, |_, _| {});
        let weights = 256usize;
        let scales = 8usize;
        let row_bytes = weights + scales;
        let cache_rows = 8192usize;
        let cache_payload: Vec<u8> = (0..cache_rows * row_bytes)
            .map(|i| (i * 17) as u8)
            .collect();

        for &batch_rows in &[512usize, 1024, 2048, 4096] {
            let mut requests: Vec<(i64, usize)> = (0..batch_rows)
                .map(|r| (((r * 131 + 7) % cache_rows) as i64, r))
                .collect();
            requests.sort_unstable_by_key(|&(id, _)| id);
            let mut hits = Vec::with_capacity(batch_rows);
            let mut begin = 0usize;
            while begin < requests.len() {
                let id = requests[begin].0;
                let end = sorted_run_end(&requests, begin, id);
                let ptr = cache_payload[id as usize * row_bytes..].as_ptr() as usize;
                hits.push((ptr, begin, end));
                begin = end;
            }
            let mut out_ref = vec![0u8; batch_rows * row_bytes];
            let mut out_opt = vec![0u8; batch_rows * row_bytes];
            legacy_copy_cached_hits(&hits, &requests, &mut out_ref, weights, scales, batch_rows);
            copy_cached_hits(
                &pool,
                &hits,
                &requests,
                &mut out_opt,
                weights,
                scales,
                batch_rows,
            );
            assert_eq!(out_ref, out_opt);

            let iters = (400 * 1024 / batch_rows).max(100);
            for _ in 0..8 {
                legacy_copy_cached_hits(
                    black_box(&hits),
                    black_box(&requests),
                    black_box(&mut out_ref),
                    weights,
                    scales,
                    batch_rows,
                );
                copy_cached_hits(
                    &pool,
                    black_box(&hits),
                    black_box(&requests),
                    black_box(&mut out_opt),
                    weights,
                    scales,
                    batch_rows,
                );
            }
            let mut ref_runs = [0u128; 3];
            let mut opt_runs = [0u128; 3];
            for run in 0..3 {
                let t0 = Instant::now();
                for _ in 0..iters {
                    legacy_copy_cached_hits(
                        black_box(&hits),
                        black_box(&requests),
                        black_box(&mut out_ref),
                        black_box(weights),
                        black_box(scales),
                        black_box(batch_rows),
                    );
                }
                ref_runs[run] = t0.elapsed().as_nanos();

                let t1 = Instant::now();
                for _ in 0..iters {
                    copy_cached_hits(
                        &pool,
                        black_box(&hits),
                        black_box(&requests),
                        black_box(&mut out_opt),
                        black_box(weights),
                        black_box(scales),
                        black_box(batch_rows),
                    );
                }
                opt_runs[run] = t1.elapsed().as_nanos();
            }
            ref_runs.sort_unstable();
            opt_runs.sort_unstable();
            let ref_us = ref_runs[1] as f64 / (iters as f64 * 1_000.0);
            let opt_us = opt_runs[1] as f64 / (iters as f64 * 1_000.0);
            eprintln!(
                "BENCH_ENGRAM copy_cached_hits_n{batch_rows}: ref_med={ref_us:.2}us opt_med={opt_us:.2}us speedup={:.2}x",
                ref_us / opt_us
            );
        }

        // Part C: resident scale gather (byte-gated GatherPool vs std::thread::scope).
        let scale_table: Vec<u8> = (0..cache_rows * scales).map(|i| (i * 29) as u8).collect();
        for &batch_rows in &[512usize, 2048, 4096, 16_384] {
            let ids: Vec<i64> = (0..batch_rows)
                .map(|r| ((r * 131 + 7) % cache_rows) as i64)
                .collect();
            let mut out_ref = vec![0u8; batch_rows * scales];
            let mut out_opt = vec![0u8; batch_rows * scales];
            let iters = (400 * 1024 / batch_rows).max(50);
            let mut ref_runs = [0u128; 3];
            let mut opt_runs = [0u128; 3];
            for run in 0..3 {
                let t0 = Instant::now();
                for _ in 0..iters {
                    legacy_gather_scales(
                        black_box(&scale_table),
                        scales,
                        black_box(&ids),
                        black_box(&mut out_ref),
                    );
                }
                ref_runs[run] = t0.elapsed().as_nanos();

                let out_addr = out_opt.as_mut_ptr() as usize;
                let t1 = Instant::now();
                for _ in 0..iters {
                    if out_opt.len() < PARALLEL_RESIDENT_SCALE_MIN_BYTES {
                        gather_scales_slice(&scale_table, scales, &ids, &mut out_opt);
                    } else {
                        pool.parallel_for(ids.len(), GATHER_POOL_MIN_CHUNK_ROWS, |start, end| {
                            let count = end - start;
                            let id_chunk = &ids[start..end];
                            let out_chunk = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (out_addr + start * scales) as *mut u8,
                                    count * scales,
                                )
                            };
                            gather_scales_slice(&scale_table, scales, id_chunk, out_chunk);
                        });
                    }
                }
                opt_runs[run] = t1.elapsed().as_nanos();
            }
            assert_eq!(out_ref, out_opt);
            ref_runs.sort_unstable();
            opt_runs.sort_unstable();
            let ref_us = ref_runs[1] as f64 / (iters as f64 * 1_000.0);
            let opt_us = opt_runs[1] as f64 / (iters as f64 * 1_000.0);
            eprintln!(
                "BENCH_ENGRAM resident_scales_n{batch_rows}: ref_med={ref_us:.2}us opt_med={opt_us:.2}us speedup={:.2}x",
                ref_us / opt_us
            );
        }
    }

    #[test]
    fn resident_planes_get_or_create_row_cache_deduplicates_across_four_ranks_and_recovers_from_error()
    {
        use std::sync::{
            Barrier,
            atomic::{AtomicUsize, Ordering},
        };

        let planes = Planes::two(
            Plane::single(0, 0, 100_000 * 256, 256),
            Plane::single(1, 0, 100_000 * 8, 8),
        );
        let shared = Arc::new(ResidentPlanes::new());
        let bar = Arc::new(Barrier::new(4));
        let fresh_count = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..4 {
            let shared = Arc::clone(&shared);
            let planes = planes.clone();
            let bar = Arc::clone(&bar);
            let fresh_count = Arc::clone(&fresh_count);
            handles.push(std::thread::spawn(move || {
                bar.wait();
                let (cache, fresh) = shared
                    .get_or_create_row_cache(&planes, 2 << 20, 100_000, 264)
                    .unwrap();
                if fresh {
                    fresh_count.fetch_add(1, Ordering::Relaxed);
                }
                cache
            }));
        }
        let caches: Vec<Arc<SharedRowCache>> =
            handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(shared.shared_cache_len(), 1);
        assert_eq!(fresh_count.load(Ordering::Relaxed), 1);
        for c in &caches[1..] {
            assert!(Arc::ptr_eq(&caches[0], c));
        }

        // Error propagation: impossible budget fails cleanly without hanging sibling loaders.
        let bad_planes = Planes::single(Plane::single(0, 4096, 1000 * 256, 256));
        let err_bar = Arc::new(Barrier::new(2));
        let mut err_handles = Vec::new();
        for _ in 0..2 {
            let shared = Arc::clone(&shared);
            let bad_planes = bad_planes.clone();
            let err_bar = Arc::clone(&err_bar);
            err_handles.push(std::thread::spawn(move || {
                err_bar.wait();
                shared
                    .get_or_create_row_cache(&bad_planes, 64, 1000, 256)
                    .is_err()
            }));
        }
        for h in err_handles {
            assert!(h.join().unwrap());
        }
    }

    #[test]
    fn cached_scratch_shared_four_rank_gather_fallback_commit_and_warm_parity() {
        use std::sync::{
            Barrier,
            atomic::{AtomicUsize, Ordering},
        };

        let weights = 64usize;
        let scales = 8usize;
        let row_bytes = weights + scales;
        let total_rows = 4096usize;
        let planes = Planes::two(
            Plane::single(0, 0, total_rows * weights, weights),
            Plane::single(1, 0, total_rows * scales, scales),
        );
        let shared_planes = ResidentPlanes::new();
        let (shared_cache, fresh) = shared_planes
            .get_or_create_row_cache(&planes, 2 << 20, total_rows, row_bytes)
            .unwrap();
        assert!(fresh);

        let make_row = |id: i64| -> (Vec<u8>, Vec<u8>) {
            let w: Vec<u8> = (0..weights)
                .map(|j| ((id as usize * 31 + j * 7 + 3) & 0xFF) as u8)
                .collect();
            let s: Vec<u8> = (0..scales)
                .map(|j| ((id as usize * 17 + j * 13 + 5) & 0xFF) as u8)
                .collect();
            (w, s)
        };
        let fill_fetch = |miss_ids: &[i64], out: &mut [u8]| {
            let count = miss_ids.len();
            for (idx, &id) in miss_ids.iter().enumerate() {
                let (w, s) = make_row(id);
                out[idx * weights..(idx + 1) * weights].copy_from_slice(&w);
                out[count * weights + idx * scales..count * weights + (idx + 1) * scales]
                    .copy_from_slice(&s);
            }
        };

        // 1. Narrow 4-rank concurrent gather via `CachedScratch::gather_shared_with_fetch`:
        //    proves 4x -> 1x fetch deduplication, deferred commit, and 100% cache hit on wave 2.
        let ids: Vec<i64> = (0..64)
            .map(|i| if i % 11 == 0 { -1 } else { (i % 40) as i64 })
            .collect();
        let mut expected = vec![0u8; ids.len() * row_bytes];
        let scale_base = ids.len() * weights;
        for (pos, &id) in ids.iter().enumerate() {
            if id >= 0 {
                let (w, s) = make_row(id);
                expected[pos * weights..(pos + 1) * weights].copy_from_slice(&w);
                expected[scale_base + pos * scales..scale_base + (pos + 1) * scales]
                    .copy_from_slice(&s);
            }
        }
        let mut unique_ids: Vec<i64> = ids.iter().copied().filter(|&id| id >= 0).collect();
        unique_ids.sort_unstable();
        unique_ids.dedup();

        let disk_rows = Arc::new(AtomicUsize::new(0));
        let owner_entered = Arc::new(AtomicUsize::new(0));
        let after_commit = Arc::new(Barrier::new(4));
        let stats_per_rank: Vec<Arc<Stats>> = (0..4).map(|_| Arc::new(Stats::default())).collect();

        std::thread::scope(|scope| {
            for rank in 0..4usize {
                let shared_cache = Arc::clone(&shared_cache);
                let planes = &planes;
                let ids = &ids;
                let expected = &expected;
                let disk_rows = Arc::clone(&disk_rows);
                let owner_entered = Arc::clone(&owner_entered);
                let after_commit = Arc::clone(&after_commit);
                let stats = Arc::clone(&stats_per_rank[rank]);
                scope.spawn(move || {
                    let (mut scratch, ws) = CachedScratch::new_shared(256, row_bytes).unwrap();
                    assert_eq!(
                        ws,
                        cached_reader_shared_workspace_bytes(256, row_bytes).unwrap()
                    );
                    if rank != 0 {
                        while owner_entered.load(Ordering::Acquire) == 0 {
                            std::thread::yield_now();
                        }
                    }
                    let mut out = vec![0u8; ids.len() * row_bytes];
                    let pending = scratch
                        .gather_shared_with_fetch(
                            &shared_cache,
                            &stats,
                            planes,
                            ids,
                            &mut out,
                            |miss_ids, mout| {
                                if rank == 0 {
                                    owner_entered.store(1, Ordering::Release);
                                    // Brief hold so ranks 1..3 observe in-flight claims and coalesce.
                                    std::thread::sleep(Duration::from_millis(15));
                                }
                                disk_rows.fetch_add(miss_ids.len(), Ordering::Relaxed);
                                fill_fetch(miss_ids, mout);
                                Ok(())
                            },
                        )
                        .unwrap();
                    assert_eq!(&out, expected, "rank {rank} wave 1 output mismatch");
                    if pending {
                        scratch.commit_shared_misses(&shared_cache, &stats);
                    }
                    after_commit.wait();

                    // Wave 2: 100% shared cache hit with zero fetches.
                    out.fill(0);
                    let pending2 = scratch
                        .gather_shared_with_fetch(
                            &shared_cache,
                            &stats,
                            planes,
                            ids,
                            &mut out,
                            |_, _| panic!("wave 2 must hit 100% in SharedRowCache"),
                        )
                        .unwrap();
                    assert!(!pending2);
                    assert_eq!(&out, expected, "rank {rank} wave 2 output mismatch");
                });
            }
        });
        assert_eq!(
            disk_rows.load(Ordering::Relaxed),
            unique_ids.len(),
            "4-rank narrow gather via CachedScratch must fetch each unique ID once"
        );

        // 2. Owner error fallback: rank 0 fails its fetch while rank 1 coalesces onto the same
        //    uncached IDs; rank 1 wakes cleanly, falls back to its own fetch, and populates exact
        //    output bytes + shared cache.
        let fb_ids: Vec<i64> = (500..516).collect();
        let mut fb_expected = vec![0u8; fb_ids.len() * row_bytes];
        let fb_scale_base = fb_ids.len() * weights;
        for (pos, &id) in fb_ids.iter().enumerate() {
            let (w, s) = make_row(id);
            fb_expected[pos * weights..(pos + 1) * weights].copy_from_slice(&w);
            fb_expected[fb_scale_base + pos * scales..fb_scale_base + (pos + 1) * scales]
                .copy_from_slice(&s);
        }
        let fb_owner_in_fetch = Arc::new(AtomicUsize::new(0));
        let fb_r1_fell_back = Arc::new(AtomicUsize::new(0));
        std::thread::scope(|scope| {
            let sc0 = Arc::clone(&shared_cache);
            let st0 = Arc::new(Stats::default());
            let in_fetch0 = Arc::clone(&fb_owner_in_fetch);
            let planes_ref = &planes;
            let fb_ids_ref = &fb_ids;
            scope.spawn(move || {
                let (mut scratch0, _) = CachedScratch::new_shared(256, row_bytes).unwrap();
                let mut out0 = vec![0u8; fb_ids_ref.len() * row_bytes];
                let res = scratch0.gather_shared_with_fetch(
                    &sc0,
                    &st0,
                    planes_ref,
                    fb_ids_ref,
                    &mut out0,
                    |_, _| {
                        in_fetch0.store(1, Ordering::Release);
                        std::thread::sleep(Duration::from_millis(15));
                        Err("simulated owner disk error".into())
                    },
                );
                assert!(res.is_err());
            });

            let sc1 = Arc::clone(&shared_cache);
            let st1 = Arc::new(Stats::default());
            let in_fetch1 = Arc::clone(&fb_owner_in_fetch);
            let fell_back = Arc::clone(&fb_r1_fell_back);
            let fb_expected_ref = &fb_expected;
            scope.spawn(move || {
                while in_fetch1.load(Ordering::Acquire) == 0 {
                    std::thread::yield_now();
                }
                let (mut scratch1, _) = CachedScratch::new_shared(256, row_bytes).unwrap();
                let mut out1 = vec![0u8; fb_ids_ref.len() * row_bytes];
                let pending = scratch1
                    .gather_shared_with_fetch(
                        &sc1,
                        &st1,
                        planes_ref,
                        fb_ids_ref,
                        &mut out1,
                        |miss_ids, mout| {
                            fell_back.fetch_add(miss_ids.len(), Ordering::Relaxed);
                            fill_fetch(miss_ids, mout);
                            Ok(())
                        },
                    )
                    .unwrap();
                assert!(!pending, "fallback rows commit immediately during fallback");
                assert_eq!(&out1, fb_expected_ref);
            });
        });
        assert_eq!(fb_r1_fell_back.load(Ordering::Relaxed), fb_ids.len());

        // 3. Advisory warm via `CachedScratch::warm_shared_with_fetch` populates SharedRowCache
        //    so a subsequent gather on another rank hits 100% with zero disk fetches.
        let warm_ids: Vec<i64> = (900..924).collect();
        let (mut warm_scratch, _) = CachedScratch::new_shared(256, row_bytes).unwrap();
        let warm_stats = Stats::default();
        let loaded = warm_scratch
            .warm_shared_with_fetch(&shared_cache, &warm_stats, &planes, &warm_ids, |ids, out| {
                fill_fetch(ids, out);
                Ok(())
            })
            .unwrap();
        assert_eq!(loaded, warm_ids.len());
        assert_eq!(
            warm_stats.prefetch_rows_loaded.load(Ordering::Relaxed) as usize,
            warm_ids.len()
        );
        // Second warm on the same IDs loads 0 rows (all already resident & pinned).
        let loaded_again = warm_scratch
            .warm_shared_with_fetch(&shared_cache, &warm_stats, &planes, &warm_ids, |_, _| {
                panic!("already-resident rows must not be re-fetched by advisory warm")
            })
            .unwrap();
        assert_eq!(loaded_again, 0);
        // Subsequent live gather on another scratch hits 100% with zero disk reads.
        let (mut check_scratch, _) = CachedScratch::new_shared(256, row_bytes).unwrap();
        let mut check_out = vec![0u8; warm_ids.len() * row_bytes];
        let pending = check_scratch
            .gather_shared_with_fetch(
                &shared_cache,
                &warm_stats,
                &planes,
                &warm_ids,
                &mut check_out,
                |_, _| panic!("warmed rows must hit 100% in SharedRowCache"),
            )
            .unwrap();
        assert!(!pending);
        for (pos, &id) in warm_ids.iter().enumerate() {
            let (ew, es) = make_row(id);
            assert_eq!(&check_out[pos * weights..(pos + 1) * weights], &ew[..]);
            assert_eq!(
                &check_out
                    [warm_ids.len() * weights + pos * scales..warm_ids.len() * weights + (pos + 1) * scales],
                &es[..]
            );
        }
    }

    #[test]
    fn shared_gather_mixed_owned_and_failed_sibling_reuses_reserved_workspace_without_allocating() {
        let weights = 64usize;
        let scales = 8usize;
        let row_bytes = weights + scales;
        let max_rows = 32usize;
        let total_rows = 256usize;
        let planes = Planes {
            weights: Plane {
                nbytes: total_rows * weights,
                row_bytes: weights,
                segments: vec![PlaneSegment {
                    file: 0,
                    offset: 0,
                    nbytes: total_rows * weights,
                }],
            },
            scales: Some(Plane {
                nbytes: total_rows * scales,
                row_bytes: scales,
                segments: vec![PlaneSegment {
                    file: 0,
                    offset: (total_rows * weights) as u64,
                    nbytes: total_rows * scales,
                }],
            }),
        };
        let shared = Arc::new(SharedRowCache::new(64 * 1024, total_rows, row_bytes).unwrap());
        let make_row = |id: i64| -> (Vec<u8>, Vec<u8>) {
            let w = (0..weights)
                .map(|j| ((id as usize * 17 + j * 5) & 0xff) as u8)
                .collect();
            let s = (0..scales)
                .map(|j| ((id as usize * 13 + j * 3 + 7) & 0xff) as u8)
                .collect();
            (w, s)
        };
        let fill_fetch = |ids: &[i64], out: &mut [u8]| {
            let n = ids.len();
            for (idx, &id) in ids.iter().enumerate() {
                let (w, s) = make_row(id);
                out[idx * weights..(idx + 1) * weights].copy_from_slice(&w);
                out[n * weights + idx * scales..n * weights + (idx + 1) * scales]
                    .copy_from_slice(&s);
            }
        };

        // Rank 0 owns rows [10, 11] and fails; Rank 1 requests [10, 11, 20, 21] so it owns
        // [20, 21] (pending deferred commit) AND falls back on [10, 11] in the same gather.
        let (mut scratch1, _) = CachedScratch::new_shared(max_rows, row_bytes).unwrap();
        let cap_ids_before = scratch1.miss_ids.capacity();
        let cap_groups_before = scratch1.miss_groups.capacity();
        let cap_out_before = scratch1.miss_output.capacity();
        let ids_base = scratch1.miss_ids.as_ptr() as usize;
        let ids_end = ids_base + cap_ids_before * std::mem::size_of::<i64>();
        let out_base = scratch1.miss_output.as_ptr() as usize;
        let out_end = out_base + cap_out_before;
        let mut fetch_calls = 0usize;

        let in_fetch = Arc::new(AtomicUsize::new(0));
        let stats = Arc::new(Stats::default());
        let r0_ids = [10i64, 11i64];
        let r1_ids = [10i64, 20i64, 11i64, 21i64, 20i64];
        let mut r1_out = vec![0u8; r1_ids.len() * row_bytes];
        let mut r1_pending = false;

        std::thread::scope(|scope| {
            let sc0 = Arc::clone(&shared);
            let st0 = Arc::clone(&stats);
            let inf0 = Arc::clone(&in_fetch);
            let planes_ref = &planes;
            scope.spawn(move || {
                let (mut s0, _) = CachedScratch::new_shared(max_rows, row_bytes).unwrap();
                let mut out0 = vec![0u8; r0_ids.len() * row_bytes];
                let res = s0.gather_shared_with_fetch(
                    &sc0,
                    &st0,
                    planes_ref,
                    &r0_ids,
                    &mut out0,
                    |_, _| {
                        inf0.store(1, Ordering::Release);
                        std::thread::sleep(std::time::Duration::from_millis(15));
                        Err("simulated sibling I/O error".into())
                    },
                );
                assert!(res.is_err());
            });

            while in_fetch.load(Ordering::Acquire) == 0 {
                std::thread::yield_now();
            }
            r1_pending = scratch1
                .gather_shared_with_fetch(
                    &shared,
                    &stats,
                    &planes,
                    &r1_ids,
                    &mut r1_out,
                    |ids, out| {
                        fetch_calls += 1;
                        // Both the owned fetch and the fallback fetch must slice directly inside
                        // `scratch1`'s pre-reserved `miss_ids` / `miss_output` buffers rather than
                        // allocating transient fallback vectors.
                        let ids_ptr = ids.as_ptr() as usize;
                        let ids_last = ids_ptr + ids.len() * std::mem::size_of::<i64>();
                        assert!(
                            ids_ptr >= ids_base && ids_last <= ids_end,
                            "fetch #{fetch_calls} received ids outside pre-reserved miss_ids buffer"
                        );
                        let out_ptr = out.as_ptr() as usize;
                        let out_last = out_ptr + out.len();
                        assert!(
                            out_ptr >= out_base && out_last <= out_end,
                            "fetch #{fetch_calls} received output outside pre-reserved miss_output buffer"
                        );
                        fill_fetch(ids, out);
                        Ok(())
                    },
                )
                .unwrap();
        });

        assert_eq!(fetch_calls, 2, "must run one owned fetch and one fallback fetch");
        assert_eq!(
            stats.coalesced_wait_timeouts.load(Ordering::Relaxed),
            0,
            "sibling error wakes waiters as Failed rather than TimedOut"
        );

        // Pre-reserved workspace capacities must never grow during mixed owned + fallback gather.
        assert_eq!(scratch1.miss_ids.capacity(), cap_ids_before);
        assert_eq!(scratch1.miss_groups.capacity(), cap_groups_before);
        assert_eq!(scratch1.miss_output.capacity(), cap_out_before);
        assert!(r1_pending, "owned rows [20, 21] must remain pending for deferred commit");
        let mut owned_sorted = scratch1.miss_ids.clone();
        owned_sorted.sort_unstable();
        assert_eq!(owned_sorted, vec![20i64, 21i64]);

        // Every output row (both owned and fallback, including duplicate 20) must match oracle.
        for (pos, &id) in r1_ids.iter().enumerate() {
            let (ew, es) = make_row(id);
            assert_eq!(&r1_out[pos * weights..(pos + 1) * weights], &ew[..]);
            assert_eq!(
                &r1_out[r1_ids.len() * weights + pos * scales
                    ..r1_ids.len() * weights + (pos + 1) * scales],
                &es[..]
            );
        }

        // Deferred commit must insert the intact owned rows [20, 21] cleanly so a follow-up
        // gather hits 100% across [10, 11, 20, 21] with zero disk fetches.
        scratch1.commit_shared_misses(&shared, &stats);
        let all_ids = [10i64, 11i64, 20i64, 21i64];
        let mut verify_out = vec![0u8; all_ids.len() * row_bytes];
        let pending2 = scratch1
            .gather_shared_with_fetch(
                &shared,
                &stats,
                &planes,
                &all_ids,
                &mut verify_out,
                |_, _| panic!("all owned and fallback rows must now be cached"),
            )
            .unwrap();
        assert!(!pending2);
        for (pos, &id) in all_ids.iter().enumerate() {
            let (ew, es) = make_row(id);
            assert_eq!(&verify_out[pos * weights..(pos + 1) * weights], &ew[..]);
            assert_eq!(
                &verify_out[all_ids.len() * weights + pos * scales
                    ..all_ids.len() * weights + (pos + 1) * scales],
                &es[..]
            );
        }
    }

    #[test]
    fn shared_gather_coalesced_wait_timeout_increments_metric_and_falls_back() {
        let weights = 64usize;
        let scales = 8usize;
        let row_bytes = weights + scales;
        let max_rows = 16usize;
        let total_rows = 128usize;
        let planes = Planes {
            weights: Plane {
                nbytes: total_rows * weights,
                row_bytes: weights,
                segments: vec![PlaneSegment {
                    file: 0,
                    offset: 0,
                    nbytes: total_rows * weights,
                }],
            },
            scales: Some(Plane {
                nbytes: total_rows * scales,
                row_bytes: scales,
                segments: vec![PlaneSegment {
                    file: 0,
                    offset: (total_rows * weights) as u64,
                    nbytes: total_rows * scales,
                }],
            }),
        };
        let shared = Arc::new(SharedRowCache::new(64 * 1024, total_rows, row_bytes).unwrap());
        let make_row = |id: i64| -> (Vec<u8>, Vec<u8>) {
            let w = (0..weights)
                .map(|j| ((id as usize * 19 + j * 7) & 0xff) as u8)
                .collect();
            let s = (0..scales)
                .map(|j| ((id as usize * 11 + j * 3 + 5) & 0xff) as u8)
                .collect();
            (w, s)
        };
        let fill_fetch = |ids: &[i64], out: &mut [u8]| {
            let n = ids.len();
            for (idx, &id) in ids.iter().enumerate() {
                let (w, s) = make_row(id);
                out[idx * weights..(idx + 1) * weights].copy_from_slice(&w);
                out[n * weights + idx * scales..n * weights + (idx + 1) * scales]
                    .copy_from_slice(&s);
            }
        };

        let in_fetch = Arc::new(AtomicUsize::new(0));
        let release_owner = Arc::new(AtomicBool::new(false));
        let stats = Arc::new(Stats::default());
        let row_ids = [42i64, 43i64];
        let mut r1_out = vec![0u8; row_ids.len() * row_bytes];
        let (mut scratch1, _) = CachedScratch::new_shared(max_rows, row_bytes).unwrap();
        let out_base = scratch1.miss_output.as_ptr() as usize;
        let out_end = out_base + scratch1.miss_output.capacity();
        let mut fallback_calls = 0usize;

        std::thread::scope(|scope| {
            let sc0 = Arc::clone(&shared);
            let st0 = Arc::clone(&stats);
            let inf0 = Arc::clone(&in_fetch);
            let rel0 = Arc::clone(&release_owner);
            let planes_ref = &planes;
            scope.spawn(move || {
                let (mut s0, _) = CachedScratch::new_shared(max_rows, row_bytes).unwrap();
                let mut out0 = vec![0u8; row_ids.len() * row_bytes];
                let res = s0.gather_shared_with_fetch(
                    &sc0,
                    &st0,
                    planes_ref,
                    &row_ids,
                    &mut out0,
                    |ids, out| {
                        inf0.store(1, Ordering::Release);
                        while !rel0.load(Ordering::Acquire) {
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        fill_fetch(ids, out);
                        Ok(())
                    },
                );
                assert!(res.is_ok());
            });

            while in_fetch.load(Ordering::Acquire) == 0 {
                std::thread::yield_now();
            }
            let pending = scratch1
                .gather_shared_with_fetch_timeout(
                    &shared,
                    &stats,
                    &planes,
                    &row_ids,
                    &mut r1_out,
                    Duration::from_millis(20),
                    |ids, out| {
                        fallback_calls += 1;
                        let out_ptr = out.as_ptr() as usize;
                        assert!(out_ptr >= out_base && out_ptr + out.len() <= out_end);
                        fill_fetch(ids, out);
                        Ok(())
                    },
                )
                .unwrap();
            assert!(!pending);
            release_owner.store(true, Ordering::Release);
        });

        assert_eq!(fallback_calls, 1);
        assert_eq!(
            stats.coalesced_wait_timeouts.load(Ordering::Relaxed),
            row_ids.len() as u64,
            "every timed-out coalesced wait must increment flare_engram_coalesced_wait_timeouts_total"
        );
        for (pos, &id) in row_ids.iter().enumerate() {
            let (ew, es) = make_row(id);
            assert_eq!(&r1_out[pos * weights..(pos + 1) * weights], &ew[..]);
            assert_eq!(
                &r1_out[row_ids.len() * weights + pos * scales
                    ..row_ids.len() * weights + (pos + 1) * scales],
                &es[..]
            );
        }
    }
}
