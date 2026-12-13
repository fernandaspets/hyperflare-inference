/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The window assembly pass: the one place the manager hashes payload for multi-process
//! instances.
//!
//! A multi-process instance's ranks move only their own slices of a window, each with a
//! transfer checksum; records at rest keep one checksum per whole page and one for the
//! row. When a window is assembled from rank slices, or is handed on to rank slices, the
//! manager verifies what the sender stated and computes what the receiver needs in one
//! pass over the window, page by page, on several cores, off the pool actor.

use crate::regions::LocalRegions;
use flare_selene::shared::region::Region;
use flare_selene::shared::{SliceLayout, SliceSums};
use std::{
    sync::{Arc, OnceLock},
    thread,
};

/// Minimum payload bytes per worker thread before spawning OS threads pays for
/// `thread::scope` spawn/join overhead against AVX-accelerated `XxHash3_64`
/// (each pass hashes both the whole page and per-rank slices, i.e. 2x window bytes).
const PARALLEL_BYTES_PER_THREAD: usize = 4 * 1024 * 1024;
const MAX_THREADS: usize = 8;

static MAX_PASS_THREADS: OnceLock<usize> = OnceLock::new();

#[inline]
fn max_pass_threads() -> usize {
    *MAX_PASS_THREADS.get_or_init(|| {
        thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(MAX_THREADS)
    })
}

/// What to check and what to produce for one window.
pub struct PassJob {
    pub regions: Arc<LocalRegions>,
    pub region: Region,
    pub offset: u64,
    pub pages: u32,
    pub row: bool,
    pub layout: Arc<SliceLayout>,
    /// The slice transfer checksums the source's ranks stated, by rank (a multi-process
    /// source). Every rank must have stated them.
    pub stated_slices: Option<Vec<SliceSums>>,
    /// The whole-page and row checksums a single-process source or the store stated; checked.
    pub stated_whole: Option<SliceSums>,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct PassOut {
    pub whole: SliceSums,
    /// By rank.
    pub slices: Vec<SliceSums>,
}

/// Why a pass failed. A mismatch is the sender's bytes disagreeing with its checksums.
#[derive(Debug, PartialEq, Eq)]
pub enum PassError {
    Mismatch(String),
    Io(String),
}

fn pass_threads(pages: usize, window_len: usize, max_threads: usize) -> usize {
    if pages < 2 {
        1
    } else {
        (window_len / PARALLEL_BYTES_PER_THREAD).clamp(1, max_threads.min(pages))
    }
}

fn compute(job: &PassJob, window: &[u8]) -> Result<PassOut, PassError> {
    let pages = job.pages as usize;
    let threads = pass_threads(pages, window.len(), max_pass_threads());
    compute_with_threads(job, window, threads)
}

fn compute_with_threads(
    job: &PassJob,
    window: &[u8],
    threads: usize,
) -> Result<PassOut, PassError> {
    let layout = &*job.layout;
    let pages = job.pages as usize;
    let world = layout.world();
    if let Some(stated) = &job.stated_slices {
        let ok = stated.len() == world
            && stated
                .iter()
                .all(|s| s.pages.len() == pages && s.row.is_some() == job.row);
        if !ok {
            return Err(PassError::Mismatch(
                "the source's slice checksums do not fit the window".into(),
            ));
        }
    }
    if let Some(stated) = &job.stated_whole
        && (stated.pages.len() != pages || stated.row.is_some() != job.row)
    {
        return Err(PassError::Mismatch(
            "the stated checksums do not fit the window".into(),
        ));
    }
    let record_bytes = layout.page_record_bytes() as usize;
    let hash_row = || -> (Option<u64>, Vec<u64>) {
        if !job.row {
            return (None, Vec::new());
        }
        let whole = Some(flare_selene::shared::record::checksum(
            &window[pages * record_bytes..],
        ));
        let slices = (0..world)
            .map(|r| layout.row_sum(r, window, job.pages))
            .collect();
        (whole, slices)
    };

    let (whole_pages, mut slice_by_rank, row_whole, row_slices) = if threads <= 1 || pages < 2 {
        let mut whole_pages = Vec::with_capacity(pages);
        let mut slice_by_rank: Vec<Vec<u64>> = (0..world)
            .map(|_| Vec::with_capacity(pages))
            .collect();
        for page in 0..pages {
            let page_off = page * record_bytes;
            whole_pages.push(flare_selene::shared::record::checksum(
                &window[page_off..page_off + record_bytes],
            ));
            let page_u32 = page as u32;
            for (rank, rank_pages) in slice_by_rank.iter_mut().enumerate() {
                rank_pages.push(layout.page_sum(rank, window, page_u32));
            }
        }
        let (row_whole, row_slices) = hash_row();
        (whole_pages, slice_by_rank, row_whole, row_slices)
    } else {
        let mut whole_pages = vec![0u64; pages];
        let mut slice_pages = vec![0u64; pages * world];
        let hash_page_range = |start_page: usize, whole_out: &mut [u64], slice_out: &mut [u64]| {
            // `SliceLayout::new` rejects empty rank lists, so `world >= 1`.
            for (i, (whole_slot, rank_slots)) in whole_out
                .iter_mut()
                .zip(slice_out.chunks_exact_mut(world))
                .enumerate()
            {
                let page = start_page + i;
                let page_off = page * record_bytes;
                *whole_slot = flare_selene::shared::record::checksum(
                    &window[page_off..page_off + record_bytes],
                );
                let page_u32 = page as u32;
                for (rank, slot) in rank_slots.iter_mut().enumerate() {
                    *slot = layout.page_sum(rank, window, page_u32);
                }
            }
        };
        let chunk = pages.div_ceil(threads);
        let row_bytes = window.len().saturating_sub(pages * record_bytes);
        let spawn_row = job.row && row_bytes >= PARALLEL_BYTES_PER_THREAD;
        let mut row_res = (None, Vec::new());
        thread::scope(|scope| {
            let mut whole_iter = whole_pages.chunks_mut(chunk);
            let mut slice_iter = slice_pages.chunks_mut(chunk * world);
            let first_whole = whole_iter.next();
            let first_slice = slice_iter.next();
            let mut start = chunk;
            for (w_chunk, s_chunk) in whole_iter.zip(slice_iter) {
                let chunk_start = start;
                start += w_chunk.len();
                let hash_page_range = &hash_page_range;
                scope.spawn(move || hash_page_range(chunk_start, w_chunk, s_chunk));
            }
            let row_handle = spawn_row.then(|| scope.spawn(&hash_row));
            if let (Some(w0), Some(s0)) = (first_whole, first_slice) {
                hash_page_range(0, w0, s0);
            }
            if !spawn_row {
                row_res = hash_row();
            }
            if let Some(handle) = row_handle {
                row_res = handle.join().expect("a hashing thread panicked");
            }
        });
        let mut slice_by_rank = Vec::with_capacity(world);
        for rank in 0..world {
            let mut rank_pages = Vec::with_capacity(pages);
            for page in 0..pages {
                rank_pages.push(slice_pages[page * world + rank]);
            }
            slice_by_rank.push(rank_pages);
        }
        (whole_pages, slice_by_rank, row_res.0, row_res.1)
    };

    if let Some(stated) = &job.stated_slices {
        for (rank, said) in stated.iter().enumerate() {
            for (page, sum) in said.pages.iter().enumerate() {
                if slice_by_rank[rank][page] != *sum {
                    return Err(PassError::Mismatch(format!(
                        "rank {rank}'s slice of page {page} failed its checksum"
                    )));
                }
            }
            if job.row && said.row != Some(row_slices[rank]) {
                return Err(PassError::Mismatch(format!(
                    "rank {rank}'s slice of the row failed its checksum"
                )));
            }
        }
    }
    if let Some(stated) = &job.stated_whole {
        for (page, sum) in stated.pages.iter().enumerate() {
            if whole_pages[page] != *sum {
                return Err(PassError::Mismatch(format!(
                    "page {page} failed its checksum"
                )));
            }
        }
        if job.row && stated.row != row_whole {
            return Err(PassError::Mismatch("the row failed its checksum".into()));
        }
    }
    let whole = SliceSums {
        pages: whole_pages,
        row: row_whole,
    };
    let slices = slice_by_rank
        .drain(..)
        .enumerate()
        .map(|(rank, rank_pages)| SliceSums {
            pages: rank_pages,
            row: job.row.then(|| row_slices[rank]),
        })
        .collect();
    Ok(PassOut { whole, slices })
}

/// Run the pass. Blocks: call it from a blocking thread.
pub fn run(job: PassJob) -> Result<PassOut, PassError> {
    let length = job.layout.window_bytes(job.pages, job.row);
    // SAFETY: the pool retains this window unchanged until the pass completes.
    let window = unsafe { job.regions.bytes_read(job.region, job.offset, length) }
        .map_err(|error| PassError::Io(error.to_string()))?;
    compute(&job, window)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::Arena;
    use flare_selene::shared::{Geometry, RankPlanes};

    fn layout(world: usize) -> Arc<SliceLayout> {
        let rank = RankPlanes {
            plane_bytes: vec![4096, 8192],
            row_bytes: 4096,
        };
        Arc::new(
            SliceLayout::new(&Geometry {
                page_tokens: 64,
                ranks: vec![rank; world],
                page_record_bytes: world as u64 * 12288,
                row_record_bytes: world as u64 * 4096,
            })
            .unwrap(),
        )
    }

    struct Fixture {
        regions: Arc<LocalRegions>,
        layout: Arc<SliceLayout>,
        pages: u32,
        row: bool,
    }

    impl Fixture {
        fn new(world: usize, pages: u32, row: bool) -> Self {
            Self::new_with_staging(world, pages, row, 8 << 20)
        }

        fn new_with_staging(world: usize, pages: u32, row: bool, staging_bytes: usize) -> Self {
            let regions = Arc::new(LocalRegions::new(
                Arena::new(1 << 20).unwrap(),
                Arena::new(staging_bytes).unwrap(),
            ));
            let layout = layout(world);
            let length = layout.window_bytes(pages, row) as usize;
            let bytes: Vec<u8> = (0..length)
                .map(|i| (i.wrapping_mul(2654435761) >> 7) as u8)
                .collect();
            // SAFETY: the test owns this window for the borrow.
            unsafe {
                let w = regions.bytes(Region::Staging, 4096, length as u64).unwrap();
                w.copy_from_slice(&bytes);
            }
            Self {
                regions,
                layout,
                pages,
                row,
            }
        }

        fn job(&self) -> PassJob {
            PassJob {
                regions: self.regions.clone(),
                region: Region::Staging,
                offset: 4096,
                pages: self.pages,
                row: self.row,
                layout: self.layout.clone(),
                stated_slices: None,
                stated_whole: None,
            }
        }

        fn window(&self) -> Vec<u8> {
            // SAFETY: the test owns this window for the borrow.
            unsafe {
                self.regions
                    .bytes(
                        Region::Staging,
                        4096,
                        self.layout.window_bytes(self.pages, self.row),
                    )
                    .unwrap()
                    .to_vec()
            }
        }

        fn flip(&self, at: usize) {
            // SAFETY: the test owns this window for the borrow.
            unsafe {
                let w = self
                    .regions
                    .bytes(Region::Staging, 4096 + at as u64, 1)
                    .unwrap();
                w[0] ^= 0xFF;
            }
        }
    }

    #[test]
    fn a_single_process_source_into_a_multi_process_requester_verifies_whole_and_produces_slices() {
        for (world, pages, row) in [(2, 3, true), (4, 1, false), (3, 0, true), (2, 70, true)] {
            let f = Fixture::new(world, pages, row);
            let window = f.window();
            let whole = f.layout.whole_sums(&window, pages, row).unwrap();
            let mut job = f.job();
            job.stated_whole = Some(whole);
            let out = run(job).unwrap();
            let slices = out.slices;
            assert_eq!(out.whole, f.layout.whole_sums(&window, pages, row).unwrap());
            for (rank, got) in slices.iter().enumerate() {
                assert_eq!(
                    *got,
                    f.layout.slice_sums(rank, &window, pages, row).unwrap(),
                    "world {world} pages {pages}"
                );
            }
        }
    }

    #[test]
    fn a_multi_process_source_into_a_single_process_requester_verifies_slices_and_produces_whole() {
        let f = Fixture::new(3, 70, true);
        let window = f.window();
        let stated: Vec<_> = (0..3)
            .map(|r| f.layout.slice_sums(r, &window, 70, true).unwrap())
            .collect();
        let mut job = f.job();
        job.stated_slices = Some(stated);
        let out = run(job).unwrap();
        assert_eq!(out.whole, f.layout.whole_sums(&window, 70, true).unwrap());
        assert_eq!(out.slices.len(), 3);
    }

    #[test]
    fn multi_to_multi_verifies_slices_and_produces_both_checksum_forms() {
        let f = Fixture::new(2, 5, false);
        let window = f.window();
        let stated: Vec<_> = (0..2)
            .map(|r| f.layout.slice_sums(r, &window, 5, false).unwrap())
            .collect();
        let mut job = f.job();
        job.stated_slices = Some(stated.clone());
        let out = run(job).unwrap();
        assert_eq!(out.slices, stated);
        assert_eq!(out.whole, f.layout.whole_sums(&window, 5, false).unwrap());
    }

    #[test]
    fn one_flipped_byte_is_a_mismatch_naming_what_failed() {
        let f = Fixture::new(2, 4, true);
        let window = f.window();
        let whole = f.layout.whole_sums(&window, 4, true).unwrap();
        let stated: Vec<_> = (0..2)
            .map(|r| f.layout.slice_sums(r, &window, 4, true).unwrap())
            .collect();
        // Rank 1's slice of page 2.
        let at = f.layout.page_at(1, 2) as usize + 17;
        f.flip(at);
        let mut job = f.job();
        job.stated_slices = Some(stated);
        let Err(PassError::Mismatch(why)) = run(job) else {
            panic!("expected a mismatch");
        };
        assert!(why.contains("rank 1") && why.contains("page 2"), "{why}");
        let mut job = f.job();
        job.stated_whole = Some(whole.clone());
        let Err(PassError::Mismatch(why)) = run(job) else {
            panic!("expected a mismatch");
        };
        assert!(why.contains("page 2"), "{why}");
        // The row.
        f.flip(at);
        let row_at = f.layout.row_at(0, 4) as usize + 3;
        f.flip(row_at);
        let mut job = f.job();
        job.stated_whole = Some(whole);
        let Err(PassError::Mismatch(why)) = run(job) else {
            panic!("expected a mismatch");
        };
        assert!(why.contains("row"), "{why}");
    }

    #[test]
    fn sums_that_do_not_fit_the_window_are_refused_and_a_bad_range_is_an_io_error() {
        let f = Fixture::new(2, 2, true);
        let mut job = f.job();
        job.stated_whole = Some(SliceSums {
            pages: vec![1],
            row: Some(2),
        });
        assert!(matches!(run(job), Err(PassError::Mismatch(_))));
        let mut job = f.job();
        job.stated_slices = Some(vec![SliceSums::default()]);
        assert!(matches!(run(job), Err(PassError::Mismatch(_))));
        let mut job = f.job();
        job.offset = 64 << 20;
        assert!(matches!(run(job), Err(PassError::Io(_))));
    }

    #[test]
    fn pass_threads_respects_parallel_byte_threshold_and_bounds() {
        assert_eq!(pass_threads(0, 16 << 20, 8), 1);
        assert_eq!(pass_threads(1, 16 << 20, 8), 1);
        assert_eq!(pass_threads(64, (2 * PARALLEL_BYTES_PER_THREAD) - 1, 8), 1);
        assert_eq!(pass_threads(64, 2 * PARALLEL_BYTES_PER_THREAD, 8), 2);
        assert_eq!(pass_threads(64, 4 * PARALLEL_BYTES_PER_THREAD, 8), 4);
        assert_eq!(pass_threads(3, 16 * PARALLEL_BYTES_PER_THREAD, 8), 3);
        assert_eq!(pass_threads(64, 16 * PARALLEL_BYTES_PER_THREAD, 4), 4);
        assert_eq!(pass_threads(64, 16 * PARALLEL_BYTES_PER_THREAD, 1), 1);
    }

    #[test]
    fn the_parallel_result_equals_the_serial_one() {
        // Large enough (>= 2 * PARALLEL_BYTES_PER_THREAD = 8 MiB) for `compute()`
        // to split across worker threads when the host exposes >= 2 CPUs.
        let pages = 342;
        let f = Fixture::new_with_staging(2, pages, true, 9 << 20);
        let window = f.window();
        assert!(
            window.len() >= 2 * PARALLEL_BYTES_PER_THREAD,
            "fixture window ({} B) must meet parallel threshold ({} B)",
            window.len(),
            2 * PARALLEL_BYTES_PER_THREAD,
        );
        assert!(pass_threads(pages as usize, window.len(), 4) >= 2);
        if max_pass_threads() >= 2 {
            assert!(pass_threads(pages as usize, window.len(), max_pass_threads()) >= 2);
        }
        let job = f.job();
        let serial = compute_with_threads(&job, &window, 1).unwrap();
        let out = run(job).unwrap();
        assert_eq!(out.whole, serial.whole);
        assert_eq!(out.slices, serial.slices);
        assert_eq!(out.whole, f.layout.whole_sums(&window, pages, true).unwrap());
        let slices = out.slices;
        for (rank, got) in slices.iter().enumerate() {
            assert_eq!(*got, f.layout.slice_sums(rank, &window, pages, true).unwrap());
        }
    }

    fn reference_compute(job: &PassJob, window: &[u8]) -> Result<PassOut, PassError> {
        let layout = &*job.layout;
        let pages = job.pages as usize;
        let world = layout.world();
        if let Some(stated) = &job.stated_slices {
            let ok = stated.len() == world
                && stated
                    .iter()
                    .all(|s| s.pages.len() == pages && s.row.is_some() == job.row);
            if !ok {
                return Err(PassError::Mismatch(
                    "the source's slice checksums do not fit the window".into(),
                ));
            }
        }
        if let Some(stated) = &job.stated_whole
            && (stated.pages.len() != pages || stated.row.is_some() != job.row)
        {
            return Err(PassError::Mismatch(
                "the stated checksums do not fit the window".into(),
            ));
        }
        let threads = if window.len() < 512 * 1024 || pages < 2 {
            1
        } else {
            thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(MAX_THREADS)
                .min(pages)
        };
        let per_page = |page: u32| -> (u64, Vec<u64>) {
            let whole = {
                let record = layout.page_record_bytes() as usize;
                flare_selene::shared::record::checksum(
                    &window[page as usize * record..(page as usize + 1) * record],
                )
            };
            let slices = (0..world)
                .map(|r| layout.page_sum(r, window, page))
                .collect();
            (whole, slices)
        };
        let mut results: Vec<(u64, Vec<u64>)> = Vec::with_capacity(pages);
        if threads <= 1 {
            results.extend((0..job.pages).map(per_page));
        } else {
            let chunk = pages.div_ceil(threads);
            let mut parts: Vec<Vec<(u64, Vec<u64>)>> = Vec::new();
            thread::scope(|scope| {
                let handles: Vec<_> = (0..threads)
                    .map(|t| {
                        let (from, to) = (t * chunk, ((t + 1) * chunk).min(pages));
                        let per_page = &per_page;
                        scope.spawn(move || {
                            (from as u32..to as u32).map(per_page).collect::<Vec<_>>()
                        })
                    })
                    .collect();
                for handle in handles {
                    parts.push(handle.join().expect("a hashing thread panicked"));
                }
            });
            results.extend(parts.into_iter().flatten());
        }
        let row_whole = job.row.then(|| {
            flare_selene::shared::record::checksum(
                &window[pages * layout.page_record_bytes() as usize..],
            )
        });
        let row_slices: Vec<u64> = if job.row {
            (0..world)
                .map(|r| layout.row_sum(r, window, job.pages))
                .collect()
        } else {
            Vec::new()
        };
        if let Some(stated) = &job.stated_slices {
            for (rank, said) in stated.iter().enumerate() {
                for (page, sum) in said.pages.iter().enumerate() {
                    if results[page].1[rank] != *sum {
                        return Err(PassError::Mismatch(format!(
                            "rank {rank}'s slice of page {page} failed its checksum"
                        )));
                    }
                }
                if job.row && said.row != Some(row_slices[rank]) {
                    return Err(PassError::Mismatch(format!(
                        "rank {rank}'s slice of the row failed its checksum"
                    )));
                }
            }
        }
        if let Some(stated) = &job.stated_whole {
            for (page, sum) in stated.pages.iter().enumerate() {
                if results[page].0 != *sum {
                    return Err(PassError::Mismatch(format!(
                        "page {page} failed its checksum"
                    )));
                }
            }
            if job.row && stated.row != row_whole {
                return Err(PassError::Mismatch("the row failed its checksum".into()));
            }
        }
        let whole = SliceSums {
            pages: results.iter().map(|r| r.0).collect(),
            row: row_whole,
        };
        let slices = (0..world)
            .map(|rank| SliceSums {
                pages: results.iter().map(|r| r.1[rank]).collect(),
                row: job.row.then(|| row_slices[rank]),
            })
            .collect();
        Ok(PassOut { whole, slices })
    }

    #[test]
    fn flat_buffer_compute_matches_reference_across_chunk_edge_cases_and_mismatches() {
        // Covers serial (< PARALLEL_BYTES), empty pages with row, uneven parallel chunks
        // (11 pages across 8 threads -> chunk=2, 6 active chunks vs 8), and multi-rank 4x64.
        for (world, pages, row) in [
            (2, 0, true),
            (4, 1, false),
            (4, 11, true),
            (4, 13, false),
            (4, 64, true),
            (8, 10, true),
        ] {
            let f = Fixture::new(world, pages, row);
            let window = f.window();
            let job = f.job();
            let expected = reference_compute(&job, &window);
            let actual = compute(&job, &window);
            assert_eq!(actual, expected, "world={world} pages={pages} row={row}");
            // Explicitly exercise the multi-thread flat-buffer path even on small fixtures.
            for forced_threads in [1usize, 4, 8] {
                assert_eq!(
                    compute_with_threads(&job, &window, forced_threads),
                    expected,
                    "world={world} pages={pages} row={row} threads={forced_threads}"
                );
            }
        }

        // Verify exact mismatch precedence when multiple ranks/pages/row are corrupted at once.
        let f = Fixture::new(4, 11, true);
        let orig_window = f.window();
        let good_slices: Vec<_> = (0..4)
            .map(|r| f.layout.slice_sums(r, &orig_window, 11, true).unwrap())
            .collect();
        let good_whole = f.layout.whole_sums(&orig_window, 11, true).unwrap();
        let mut corrupt = orig_window.clone();
        // Corrupt rank 2 page 7 and rank 1 page 9 and row -> rank 1 page 9 must win for slices.
        corrupt[f.layout.page_at(2, 7) as usize] ^= 0x55;
        corrupt[f.layout.page_at(1, 9) as usize] ^= 0xAA;
        corrupt[f.layout.row_at(0, 11) as usize] ^= 0xFF;

        let mut slice_job = f.job();
        slice_job.stated_slices = Some(good_slices);
        assert_eq!(
            compute(&slice_job, &corrupt),
            reference_compute(&slice_job, &corrupt)
        );
        let mut whole_job = f.job();
        whole_job.stated_whole = Some(good_whole);
        assert_eq!(
            compute(&whole_job, &corrupt),
            reference_compute(&whole_job, &corrupt)
        );
    }

    #[test]
    #[ignore]
    fn bench_pass_compute_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        for (label, world, pages, row, iters) in [
            ("uneven_4r_11p_row", 4usize, 11u32, true, 1_500usize),
            ("medium_4r_32p_row", 4usize, 32u32, true, 500usize),
            ("large_4r_192p_row", 4usize, 192u32, true, 200usize),
            ("serial_4r_10p_norow", 4usize, 10u32, false, 1_500usize),
        ] {
            let layout = layout(world);
            let length = layout.window_bytes(pages, row) as usize;
            let arena_bytes = (length + 65536).next_power_of_two().max(8 << 20);
            let regions = Arc::new(LocalRegions::new(
                Arena::new(1 << 20).unwrap(),
                Arena::new(arena_bytes).unwrap(),
            ));
            let window: Vec<u8> = (0..length)
                .map(|i| (i.wrapping_mul(2654435761) >> 7) as u8)
                .collect();
            let job = PassJob {
                regions,
                region: Region::Staging,
                offset: 4096,
                pages,
                row,
                layout,
                stated_slices: None,
                stated_whole: None,
            };
            // Warm OnceLock once before timed runs.
            let _ = compute(&job, &window).unwrap();

            let mut base_ms = [0.0f64; 3];
            let mut opt_ms = [0.0f64; 3];
            let mut base_chk = 0u64;
            let mut opt_chk = 0u64;
            for run in 0..3 {
                let t0 = Instant::now();
                let mut acc = 0u64;
                for _ in 0..iters {
                    let out = reference_compute(black_box(&job), black_box(&window)).unwrap();
                    acc = acc.wrapping_add(
                        out.whole.pages.first().copied().unwrap_or(0)
                            ^ out.slices[0].pages.last().copied().unwrap_or(0)
                            ^ out.whole.row.unwrap_or(0),
                    );
                }
                base_ms[run] = t0.elapsed().as_secs_f64() * 1e3;
                base_chk = acc;

                let t1 = Instant::now();
                let mut acc = 0u64;
                for _ in 0..iters {
                    let out = compute(black_box(&job), black_box(&window)).unwrap();
                    acc = acc.wrapping_add(
                        out.whole.pages.first().copied().unwrap_or(0)
                            ^ out.slices[0].pages.last().copied().unwrap_or(0)
                            ^ out.whole.row.unwrap_or(0),
                    );
                }
                opt_ms[run] = t1.elapsed().as_secs_f64() * 1e3;
                opt_chk = acc;
            }
            assert_eq!(base_chk, opt_chk);
            base_ms.sort_by(|a, b| a.total_cmp(b));
            opt_ms.sort_by(|a, b| a.total_cmp(b));
            println!(
                "pass_compute[{}] ({} KiB, {} iters): base median={:.2}ms (min={:.2} max={:.2}) opt median={:.2}ms (min={:.2} max={:.2}) speedup={:.2}x chk={}",
                label,
                window.len() / 1024,
                iters,
                base_ms[1],
                base_ms[0],
                base_ms[2],
                opt_ms[1],
                opt_ms[0],
                opt_ms[2],
                base_ms[1] / opt_ms[1],
                opt_chk,
            );
        }
    }
}
