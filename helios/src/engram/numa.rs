/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Linux NUMA locality helpers and unprivileged page-cache re-homing for mapped
//! embedding weight planes.
//!
//! When all serving GPUs sit on one host NUMA node on a multi-node machine,
//! keeping mapped weight pages, resident scale planes, staging buffers, and
//! gather threads on that node avoids remote-socket interconnect stalls.
//! Because containers commonly block `mbind`/`move_pages` via seccomp, clean
//! page-cache pages residing on a remote node are re-homed by sampling
//! `/proc/self/numa_maps` per 64 MiB window, dropping off-node windows with
//! `posix_fadvise(POSIX_FADV_DONTNEED)`, and letting the NUMA-pinned warm pass
//! fault them back in locally.

use std::{
    fs::File,
    io::{BufRead, BufReader},
    os::fd::AsRawFd,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

const WINDOW_BYTES: u64 = 64 << 20;
const BATCH_WINDOWS: usize = 256;
const MAX_DROP_SPAN_BYTES: u64 = 1 << 30;
const CLASSIFY_MAX_WORKERS: usize = 8;
const SAMPLE_STRIDE_PAGES: usize = 64;

/// A resolved host NUMA node and the subset of its CPUs allowed by the current
/// process CPU affinity mask.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NumaTarget {
    pub(crate) node: u32,
    pub(crate) cpus: Vec<usize>,
}

/// Best-effort summary of one page-cache re-home pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RehomeStats {
    pub(crate) windows: usize,
    pub(crate) off_node_windows: usize,
    pub(crate) off_node_bytes: u64,
    pub(crate) drop_spans: usize,
}

/// Parse a Linux sysfs CPU/node range list (e.g. `"8-15,24-31"` or `"0-1"`).
pub(crate) fn parse_cpulist(text: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in text.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((start, end)) = part.split_once('-') {
            if let (Ok(lo), Ok(hi)) = (start.trim().parse::<usize>(), end.trim().parse::<usize>())
                && lo <= hi
            {
                out.extend(lo..=hi);
            }
        } else if let Ok(cpu) = part.parse::<usize>() {
            out.push(cpu);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Return the sorted list of logical CPUs currently allowed for this thread.
pub(crate) fn allowed_cpus() -> Option<Vec<usize>> {
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    // SAFETY: `set` is valid writable storage of `size_of::<libc::cpu_set_t>()`.
    if unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) } != 0
    {
        return None;
    }
    let max_cpus = std::mem::size_of::<libc::cpu_set_t>() * 8;
    let mut cpus = Vec::new();
    for cpu in 0..max_cpus {
        if unsafe { libc::CPU_ISSET(cpu, &set) } {
            cpus.push(cpu);
        }
    }
    Some(cpus)
}

/// Pin the current thread to `cpus` (which child threads inherit on Linux).
pub(crate) fn pin_current_thread(cpus: &[usize]) -> bool {
    if cpus.is_empty() {
        return false;
    }
    let max_cpus = std::mem::size_of::<libc::cpu_set_t>() * 8;
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    let mut added = false;
    for &cpu in cpus {
        if cpu < max_cpus {
            unsafe { libc::CPU_SET(cpu, &mut set) };
            added = true;
        }
    }
    if !added {
        return false;
    }
    // SAFETY: `set` is initialized with at least one valid CPU index.
    unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0 }
}

/// Return `true` when the host exposes more than one online NUMA node.
pub(crate) fn has_multiple_numa_nodes() -> bool {
    has_multiple_numa_nodes_at(Path::new("/sys"))
}

fn has_multiple_numa_nodes_at(sysfs: &Path) -> bool {
    let path = sysfs.join("devices/system/node/online");
    std::fs::read_to_string(path)
        .map(|text| parse_cpulist(&text).len() > 1)
        .unwrap_or(false)
}

/// Resolve the allowed CPUs belonging to `node` using `sysfs`.
pub(crate) fn resolve_device_target(node: Option<u32>) -> Option<NumaTarget> {
    let node = node?;
    let allowed = allowed_cpus()?;
    resolve_device_target_at(node, Path::new("/sys"), &allowed)
}

fn resolve_device_target_at(node: u32, sysfs: &Path, allowed: &[usize]) -> Option<NumaTarget> {
    let cpulist_path = sysfs.join(format!("devices/system/node/node{node}/cpulist"));
    let text = std::fs::read_to_string(cpulist_path).ok()?;
    let node_cpus = parse_cpulist(&text);
    let cpus: Vec<usize> = node_cpus
        .into_iter()
        .filter(|cpu| allowed.binary_search(cpu).is_ok())
        .collect();
    if cpus.is_empty() {
        return None;
    }
    Some(NumaTarget { node, cpus })
}

/// Resolve a single shared NUMA target when every device maps to the same NUMA
/// node and that node has at least one CPU allowed by our affinity mask.
#[cfg(feature = "runtime-core")]
pub(crate) fn resolve_common_target(device_nodes: &[Option<u32>]) -> Option<NumaTarget> {
    let allowed = allowed_cpus()?;
    resolve_common_target_at(device_nodes, Path::new("/sys"), &allowed)
}

#[cfg(any(test, feature = "runtime-core"))]
fn resolve_common_target_at(
    device_nodes: &[Option<u32>],
    sysfs: &Path,
    allowed: &[usize],
) -> Option<NumaTarget> {
    let first = (*device_nodes.first()?)?;
    if device_nodes.iter().any(|&node| node != Some(first)) {
        return None;
    }
    resolve_device_target_at(first, sysfs, allowed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WindowEstimate {
    file: usize,
    offset: u64,
    len: u64,
    cached_bytes: u64,
    off_node_bytes: u64,
}

fn windows_of(file: usize, offset: u64, bytes: u64, page: u64) -> Vec<WindowEstimate> {
    let mut windows = Vec::new();
    let Some(end) = offset.checked_add(bytes) else {
        return windows;
    };
    let Some(hi) = end.checked_next_multiple_of(page) else {
        return windows;
    };
    let mut at = (offset / page) * page;
    while at < hi {
        let next = ((at / WINDOW_BYTES + 1) * WINDOW_BYTES).min(hi);
        windows.push(WindowEstimate {
            file,
            offset: at,
            len: next - at,
            cached_bytes: 0,
            off_node_bytes: 0,
        });
        at = next;
    }
    windows
}

fn collect_sampled_resident_pages(
    mincore: &[u8],
    stride: usize,
    samples: &mut Vec<usize>,
) -> usize {
    samples.clear();
    let stride = stride.max(1);
    let mut cached = 0usize;
    for (page_index, &state) in mincore.iter().enumerate() {
        if state & 1 != 0 {
            if cached.is_multiple_of(stride) {
                samples.push(page_index);
            }
            cached += 1;
        }
    }
    cached
}

fn parse_numa_maps_addr(line: &str) -> Option<(usize, &str)> {
    let split = line.find(char::is_whitespace)?;
    let addr = usize::from_str_radix(&line[..split], 16).ok()?;
    Some((addr, &line[split..]))
}

fn parse_numa_maps_on_off(rest: &str, target_node: u32) -> (u64, u64) {
    let mut on = 0u64;
    let mut off = 0u64;
    for word in rest.split_whitespace() {
        let Some(tail) = word.strip_prefix('N') else {
            continue;
        };
        let Some((node_str, pages_str)) = tail.split_once('=') else {
            continue;
        };
        let (Ok(node), Ok(pages)) = (node_str.parse::<u32>(), pages_str.parse::<u64>()) else {
            continue;
        };
        if node == target_node {
            on = on.saturating_add(pages);
        } else {
            off = off.saturating_add(pages);
        }
    }
    (on, off)
}

fn scan_numa_maps<R: BufRead>(
    mut reader: R,
    first_addr: usize,
    stride: usize,
    target_node: u32,
    split: &mut [(u64, u64)],
) -> std::io::Result<()> {
    if split.is_empty() || stride == 0 {
        return Ok(());
    }
    let end_addr = first_addr.saturating_add(split.len().saturating_mul(stride));
    let mut raw = Vec::new();
    loop {
        raw.clear();
        if reader.read_until(b'\n', &mut raw)? == 0 {
            break;
        }
        let line = String::from_utf8_lossy(&raw);
        let Some((addr, rest)) = parse_numa_maps_addr(&line) else {
            continue;
        };
        if addr >= end_addr {
            break;
        }
        if addr < first_addr {
            continue;
        }
        let rel = addr - first_addr;
        if !rel.is_multiple_of(stride) {
            continue;
        }
        let index = rel / stride;
        if index < split.len() {
            let (on, off) = parse_numa_maps_on_off(rest, target_node);
            split[index].0 = split[index].0.saturating_add(on);
            split[index].1 = split[index].1.saturating_add(off);
        }
    }
    Ok(())
}

fn estimate_off_node(cached_bytes: u64, on_pages: u64, off_pages: u64) -> u64 {
    let sampled = u128::from(on_pages) + u128::from(off_pages);
    if sampled == 0 || off_pages == 0 {
        return 0;
    }
    (u128::from(cached_bytes) * u128::from(off_pages) / sampled) as u64
}

fn coalesce_drop_spans(
    windows: &mut [WindowEstimate],
    max_span_bytes: u64,
) -> Vec<(usize, u64, u64)> {
    if windows.is_empty() {
        return Vec::new();
    }
    windows.sort_unstable_by_key(|w| (w.file, w.offset));
    let mut spans: Vec<(usize, u64, u64)> = Vec::new();
    for window in windows.iter() {
        if window.len == 0 {
            continue;
        }
        if let Some((file, offset, len)) = spans.last_mut() {
            let contiguous =
                *file == window.file && offset.checked_add(*len) == Some(window.offset);
            let within_cap = len
                .checked_add(window.len)
                .is_some_and(|next| next <= max_span_bytes);
            if contiguous && within_cap {
                *len += window.len;
                continue;
            }
        }
        spans.push((window.file, window.offset, window.len));
    }
    spans
}

struct MappingGuard {
    base: usize,
    len: usize,
}

impl Drop for MappingGuard {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.base as *mut libc::c_void, self.len) };
    }
}

enum BatchError {
    NoMem,
    Other,
}

fn classify_batch(
    files: &[Arc<File>],
    windows: &mut [WindowEstimate],
    target_node: u32,
    page: u64,
    stop: &AtomicBool,
) -> Result<(), BatchError> {
    if windows.is_empty() {
        return Ok(());
    }
    let stride = WINDOW_BYTES.saturating_add(page);
    let reserve = usize::try_from(
        (windows.len() as u64)
            .saturating_mul(stride)
            .saturating_add(page),
    )
    .map_err(|_| BatchError::NoMem)?;
    let base_ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            reserve,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
            -1,
            0,
        )
    };
    if base_ptr == libc::MAP_FAILED {
        let err = std::io::Error::last_os_error();
        return Err(if err.raw_os_error() == Some(libc::ENOMEM) {
            BatchError::NoMem
        } else {
            BatchError::Other
        });
    }
    let reservation = MappingGuard {
        base: base_ptr as usize,
        len: reserve,
    };
    let page_usize = page as usize;
    let stride_usize = stride as usize;
    let first_addr = reservation.base + page_usize;

    // Install each window as a distinct VMA separated by a PROT_NONE guard page so
    // the kernel does not merge adjacent file offsets in `/proc/self/numa_maps`.
    for (index, window) in windows.iter().enumerate() {
        let Some(file) = files.get(window.file) else {
            return Err(BatchError::Other);
        };
        let Ok(off) = libc::off_t::try_from(window.offset) else {
            return Err(BatchError::Other);
        };
        let addr = first_addr + index * stride_usize;
        let ptr = unsafe {
            libc::mmap(
                addr as *mut libc::c_void,
                window.len as usize,
                libc::PROT_READ,
                libc::MAP_PRIVATE | libc::MAP_FIXED,
                file.as_raw_fd(),
                off,
            )
        };
        if ptr == libc::MAP_FAILED {
            let err = std::io::Error::last_os_error();
            return Err(if err.raw_os_error() == Some(libc::ENOMEM) {
                BatchError::NoMem
            } else {
                BatchError::Other
            });
        }
        unsafe {
            libc::madvise(ptr, window.len as usize, libc::MADV_RANDOM);
        }
    }

    let cached_pages: Vec<AtomicUsize> = (0..windows.len()).map(|_| AtomicUsize::new(0)).collect();
    let failed = AtomicBool::new(false);
    let next_index = AtomicUsize::new(0);
    let workers = windows.len().min(CLASSIFY_MAX_WORKERS).max(1);
    let run_worker = || {
        let mut vec_buf = Vec::<u8>::new();
        let mut samples = Vec::<usize>::new();
        loop {
            if stop.load(Ordering::Acquire) || failed.load(Ordering::Acquire) {
                return;
            }
            let index = next_index.fetch_add(1, Ordering::Relaxed);
            if index >= windows.len() {
                return;
            }
            let len = windows[index].len as usize;
            let pages = len.div_ceil(page_usize);
            if vec_buf.len() < pages {
                vec_buf.resize(pages, 0);
            }
            let addr = first_addr + index * stride_usize;
            // SAFETY: `addr..addr+len` is a valid mapped VMA owned by `reservation`.
            if unsafe { libc::mincore(addr as *mut libc::c_void, len, vec_buf.as_mut_ptr()) } != 0 {
                failed.store(true, Ordering::Release);
                return;
            }
            let resident =
                collect_sampled_resident_pages(&vec_buf[..pages], SAMPLE_STRIDE_PAGES, &mut samples);
            cached_pages[index].store(resident, Ordering::Relaxed);
            for &page_idx in &samples {
                let byte_ptr = (addr + page_idx * page_usize) as *const u8;
                // SAFETY: `page_idx` is inside the mapped PROT_READ window and
                // was reported resident by `mincore`.
                let _ = unsafe { std::ptr::read_volatile(byte_ptr) };
            }
        }
    };
    std::thread::scope(|scope| {
        for worker_id in 1..workers {
            let _ = std::thread::Builder::new()
                .name(format!("flare-numa-scan-{worker_id}"))
                .spawn_scoped(scope, run_worker);
        }
        run_worker();
    });
    if failed.load(Ordering::Acquire) {
        return Err(BatchError::Other);
    }
    if stop.load(Ordering::Acquire) {
        return Ok(());
    }

    let mut split = vec![(0u64, 0u64); windows.len()];
    let numa_maps = File::open("/proc/self/numa_maps").map_err(|_| BatchError::Other)?;
    scan_numa_maps(
        BufReader::new(numa_maps),
        first_addr,
        stride_usize,
        target_node,
        &mut split,
    )
    .map_err(|_| BatchError::Other)?;

    for (index, window) in windows.iter_mut().enumerate() {
        let cached = (cached_pages[index].load(Ordering::Relaxed) as u64).saturating_mul(page);
        window.cached_bytes = cached;
        let (on_pages, off_pages) = split[index];
        window.off_node_bytes = estimate_off_node(cached, on_pages, off_pages);
    }
    drop(reservation);
    Ok(())
}

/// Best-effort unprivileged page-cache re-homing for mapped weight extents.
///
/// Must run BEFORE `MADV_POPULATE_READ` installs page-table entries on the
/// live weight mapping (clean page-cache pages with active PTEs are skipped by
/// `POSIX_FADV_DONTNEED`). Runs only on multi-node systems and returns
/// silently on any unsupported syscall or cancellation.
pub(crate) fn rehome_file_extents(
    files: &[Arc<File>],
    extents: &[(usize, u64, u64)],
    target_node: u32,
    stop: &AtomicBool,
) -> RehomeStats {
    if extents.is_empty() || !has_multiple_numa_nodes() {
        return RehomeStats::default();
    }
    rehome_file_extents_unconditional(files, extents, target_node, stop)
}

fn rehome_file_extents_unconditional(
    files: &[Arc<File>],
    extents: &[(usize, u64, u64)],
    target_node: u32,
    stop: &AtomicBool,
) -> RehomeStats {
    let page = crate::os::page_size().max(4096) as u64;
    let mut sorted: Vec<(usize, u64, u64)> =
        extents.iter().copied().filter(|&(_, _, n)| n > 0).collect();
    sorted.sort_unstable();
    let mut merged: Vec<(usize, u64, u64)> = Vec::with_capacity(sorted.len());
    for (file_idx, offset, len) in sorted {
        let Some(end) = offset.checked_add(len) else {
            continue;
        };
        if let Some((last_file, last_off, last_len)) = merged.last_mut()
            && *last_file == file_idx
            && let Some(last_end) = last_off.checked_add(*last_len)
            && offset <= last_end
        {
            *last_len = last_end.max(end) - *last_off;
            continue;
        }
        merged.push((file_idx, offset, len));
    }

    let mut windows = Vec::new();
    for (file_idx, offset, len) in merged {
        windows.extend(windows_of(file_idx, offset, len, page));
    }
    let mut batch_size = BATCH_WINDOWS;
    let mut classified = 0usize;
    while classified < windows.len() {
        if stop.load(Ordering::Acquire) {
            return RehomeStats::default();
        }
        let end = (classified + batch_size).min(windows.len());
        match classify_batch(files, &mut windows[classified..end], target_node, page, stop) {
            Ok(()) => classified = end,
            Err(BatchError::NoMem) if end - classified > 1 => {
                batch_size = ((end - classified) / 2).max(1);
            }
            Err(_) => return RehomeStats::default(),
        }
    }

    let total_windows = windows.len();
    let mut off_windows: Vec<WindowEstimate> = windows
        .into_iter()
        .filter(|w| w.off_node_bytes > 0)
        .collect();
    let off_node_windows = off_windows.len();
    let off_node_bytes: u64 = off_windows.iter().map(|w| w.off_node_bytes).sum();
    let spans = coalesce_drop_spans(&mut off_windows, MAX_DROP_SPAN_BYTES);
    let mut dropped_spans = 0usize;
    for &(file_idx, offset, len) in &spans {
        if stop.load(Ordering::Acquire) {
            break;
        }
        let Some(file) = files.get(file_idx) else {
            continue;
        };
        let (Ok(off), Ok(length)) = (libc::off_t::try_from(offset), libc::off_t::try_from(len))
        else {
            continue;
        };
        // SAFETY: `file` is a valid open descriptor and `off`/`length` fit `off_t`.
        if unsafe { libc::posix_fadvise(file.as_raw_fd(), off, length, libc::POSIX_FADV_DONTNEED) }
            == 0
        {
            dropped_spans += 1;
        }
    }
    RehomeStats {
        windows: total_windows,
        off_node_windows,
        off_node_bytes,
        drop_spans: dropped_spans,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn parse_cpulist_handles_ranges_singles_and_duplicates() {
        assert_eq!(parse_cpulist("8-11,24-25,9,24\n"), vec![8, 9, 10, 11, 24, 25]);
        assert_eq!(parse_cpulist("0"), vec![0]);
        assert!(parse_cpulist("  \n").is_empty());
    }

    #[test]
    fn resolve_common_target_handles_uniform_and_heterogeneous_nodes() {
        let root = std::env::temp_dir().join(format!(
            "helios-numa-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let node1 = root.join("devices/system/node/node1");
        std::fs::create_dir_all(&node1).unwrap();
        std::fs::write(node1.join("cpulist"), "8-15,24-31\n").unwrap();

        let allowed: Vec<usize> = (0..32).filter(|&c| c != 15 && c != 31).collect();
        let target = resolve_common_target_at(&[Some(1), Some(1), Some(1)], &root, &allowed)
            .expect("common node 1 target");
        assert_eq!(target.node, 1);
        assert_eq!(
            target.cpus,
            vec![8, 9, 10, 11, 12, 13, 14, 24, 25, 26, 27, 28, 29, 30]
        );

        // Heterogeneous nodes or missing node return None.
        assert!(resolve_common_target_at(&[Some(1), Some(0)], &root, &allowed).is_none());
        assert!(resolve_common_target_at(&[Some(1), None], &root, &allowed).is_none());
        assert!(resolve_common_target_at(&[], &root, &allowed).is_none());

        // Disjoint cpuset returns None.
        let node0_only: Vec<usize> = (0..8).collect();
        assert!(resolve_common_target_at(&[Some(1)], &root, &node0_only).is_none());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn scan_numa_maps_parses_strided_windows_and_stops_early() {
        let first = 0x1000_0000usize;
        let stride = 0x0400_1000usize;
        let addr0 = first;
        let addr1 = first + stride;
        let addr_misaligned = first + 0x2000;
        let addr_past = first + 2 * stride;
        let body = format!(
            "{:x} default file=/a mapped=4 N0=4\n\
             {:x} default file=/b mapped=10 N0=7 N1=3\n\
             {:x} default file=/c mapped=2 N0=2\n\
             {:x} default file=/d mapped=8 N1=8\n\
             {:x} default file=/e mapped=16 N0=16\n",
            first - 0x1000,
            addr0,
            addr_misaligned,
            addr1,
            addr_past,
        );
        let mut split = [(0u64, 0u64); 2];
        scan_numa_maps(Cursor::new(body), first, stride, 1, &mut split).unwrap();
        assert_eq!(split[0], (3, 7));
        assert_eq!(split[1], (8, 0));
    }

    #[test]
    fn collect_sampled_and_coalesce_drop_spans_work() {
        let mut mincore = vec![0u8; 200];
        for i in (0..200).step_by(2) {
            mincore[i] = 1;
        }
        let mut samples = Vec::new();
        let cached = collect_sampled_resident_pages(&mincore, 10, &mut samples);
        assert_eq!(cached, 100);
        assert_eq!(samples, vec![0, 20, 40, 60, 80, 100, 120, 140, 160, 180]);

        let mut windows = vec![
            WindowEstimate {
                file: 0,
                offset: WINDOW_BYTES,
                len: WINDOW_BYTES,
                cached_bytes: WINDOW_BYTES,
                off_node_bytes: WINDOW_BYTES / 2,
            },
            WindowEstimate {
                file: 0,
                offset: 0,
                len: WINDOW_BYTES,
                cached_bytes: WINDOW_BYTES,
                off_node_bytes: WINDOW_BYTES,
            },
            WindowEstimate {
                file: 0,
                offset: 3 * WINDOW_BYTES,
                len: WINDOW_BYTES,
                cached_bytes: WINDOW_BYTES,
                off_node_bytes: WINDOW_BYTES,
            },
        ];
        let spans = coalesce_drop_spans(&mut windows, MAX_DROP_SPAN_BYTES);
        assert_eq!(
            spans,
            vec![
                (0, 0, 2 * WINDOW_BYTES),
                (0, 3 * WINDOW_BYTES, WINDOW_BYTES),
            ]
        );
    }

    #[test]
    fn pin_current_thread_sets_and_inherits_affinity() {
        let allowed = allowed_cpus().expect("sched_getaffinity");
        let target_cpu = allowed[0];
        let observed = std::thread::spawn(move || {
            assert!(pin_current_thread(&[target_cpu]));
            let mine = allowed_cpus().unwrap();
            let child = std::thread::spawn(|| allowed_cpus().unwrap())
                .join()
                .unwrap();
            (mine, child)
        })
        .join()
        .unwrap();
        assert_eq!(observed.0, vec![target_cpu]);
        assert_eq!(observed.1, vec![target_cpu]);
    }

    #[test]
    fn rehome_unconditional_classifies_real_cached_file_without_error() {
        let path = std::env::temp_dir().join(format!(
            "helios-rehome-smoke-{}.bin",
            std::process::id()
        ));
        let payload = vec![0x5au8; 256 * 1024];
        std::fs::write(&path, &payload).unwrap();
        let file = Arc::new(File::open(&path).unwrap());
        let stop = AtomicBool::new(false);
        // Use a synthetic remote target node so resident pages on node 0 look off-node.
        let stats = rehome_file_extents_unconditional(
            std::slice::from_ref(&file),
            &[(0, 0, payload.len() as u64)],
            999,
            &stop,
        );
        assert_eq!(stats.windows, 1);
        assert!(stats.off_node_windows <= 1);
        let _ = std::fs::remove_file(&path);
    }
}
