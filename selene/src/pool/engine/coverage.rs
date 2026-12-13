/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Exact coverage of a claim or export by its windows.

use super::{super::wire, requester::ExpectedRecord};

/// Tracks which pages and row the windows issued so far have covered. A window
/// is accepted only if it extends the coverage exactly: ordinal order, inside the
/// record being filled, the row only in the window that completes the last
/// record's pages or in a window of its own after them (the manager keeps a row
/// out of a window that its pages already fill), and a length that matches its
/// pages.
pub(crate) struct Coverage {
    pub(crate) expected: Vec<ExpectedRecord>,
    packed: Vec<Option<crate::shared::packed::Layout>>,
    pub(crate) channel_rank: Option<u32>,
    cursor: usize,
    cursor_taken: u32,
    pages_before_cursor: u64,
    windows: u32,
}

impl Coverage {
    pub(crate) fn new(expected: Vec<ExpectedRecord>) -> Self {
        Self {
            packed: vec![None; expected.len()],
            channel_rank: None,
            expected,
            cursor: 0,
            cursor_taken: 0,
            pages_before_cursor: 0,
            windows: 0,
        }
    }

    pub(crate) fn select_packed(
        &mut self,
        records: &[wire::Record],
        caps: Option<&wire::CodecCaps>,
        page_tokens: u64,
        ranks: impl FnOnce() -> Vec<crate::record::RankSizes>,
    ) -> Result<(), &'static str> {
        if records.iter().all(|r| r.packed.is_none()) {
            return Ok(());
        }
        let caps = caps.ok_or("packed selection requires a negotiated profile")?;
        let ranks = ranks();
        for (i, r) in records.iter().enumerate() {
            let Some(offer) = &r.packed else { continue };
            let first = (self.expected[i].key.consumed_tokens / page_tokens)
                .checked_sub(r.pages.into())
                .ok_or("invalid packed first page")?;
            let layout = crate::shared::packed::Layout::new(offer.clone(), &ranks, first, r.pages)
                .map_err(|_| "invalid packed selection")?;
            if !crate::shared::packed::permits(Some(caps), &layout.required_profiles(r.row))
                || r.row != (layout.row_bytes() != 0)
            {
                return Err("incompatible packed selection");
            }
            self.packed[i] = Some(layout);
        }
        Ok(())
    }

    pub(crate) fn set_packed_layout(&mut self, record: usize, layout: crate::shared::packed::Layout) {
        if let Some(slot) = self.packed.get_mut(record) {
            *slot = Some(layout);
        }
    }

    fn pinned_unit_slice<'a>(
        &'a self,
        layout: &'a crate::shared::packed::Layout,
        spec: &wire::WindowSpec,
    ) -> Option<&'a [wire::PackedUnit]> {
        let r = spec.record as usize;
        let first = if spec.page_count == 0 && spec.row {
            layout.page_count()
        } else {
            spec.first_page.checked_sub(self.expected[r].first_page)? as usize
        };
        layout.units(first, spec.page_count as usize, spec.row)
    }

    pub(crate) fn pinned_units(&self, spec: &wire::WindowSpec) -> Option<Vec<wire::PackedUnit>> {
        let r = spec.record as usize;
        let layout = self.packed.get(r)?.as_ref()?;
        let slice = self.pinned_unit_slice(layout, spec)?;
        Some(match self.channel_rank {
            None => slice.to_vec(),
            Some(rank) => slice
                .iter()
                .filter(|u| rank == u.stored_rank || u.replicas.contains(&rank))
                .cloned()
                .collect(),
        })
    }

    /// Validates `window.units` against the pinned packed selection in one zero-allocation
    /// pass and returns the expected total `stored_length` in bytes.
    fn validate_packed_window(
        &self,
        layout: &crate::shared::packed::Layout,
        spec: &wire::WindowSpec,
        window: &wire::PackedWindow,
    ) -> Result<u64, &'static str> {
        let slice = self
            .pinned_unit_slice(layout, spec)
            .ok_or("window outside packed selection")?;
        if let Some(rank) = self.channel_rank {
            let mut expected_iter = slice
                .iter()
                .filter(|u| rank == u.stored_rank || u.replicas.contains(&rank));
            let mut stored_bytes = 0u64;
            for actual in &window.units {
                let Some(expected_unit) = expected_iter.next() else {
                    return Err("window differs from pinned selection");
                };
                if expected_unit != actual {
                    return Err("window differs from pinned selection");
                }
                stored_bytes += expected_unit.stored_length;
            }
            if expected_iter.next().is_some() {
                return Err("window differs from pinned selection");
            }
            Ok(stored_bytes)
        } else {
            if slice.len() != window.units.len() {
                return Err("window differs from pinned selection");
            }
            let mut stored_bytes = 0u64;
            for (expected_unit, actual) in slice.iter().zip(&window.units) {
                if expected_unit != actual {
                    return Err("window differs from pinned selection");
                }
                stored_bytes += expected_unit.stored_length;
            }
            Ok(stored_bytes)
        }
    }

    /// Every record, page and the row has been covered once.
    pub(crate) fn complete(&self) -> bool {
        self.cursor == self.expected.len()
    }

    /// Accept `spec` as the next window and return the claim-order index of
    /// its first page.
    pub(crate) fn accept(
        &mut self,
        spec: &wire::WindowSpec,
        page_bytes: u64,
        row_bytes: u64,
    ) -> Result<u64, String> {
        if spec.index != self.windows {
            return Err(format!("window {} out of order or repeated", spec.index));
        }
        let record = spec.record as usize;
        if self.cursor >= self.expected.len() || record != self.cursor {
            return Err(format!(
                "window {} names record {record}, expected {}",
                spec.index, self.cursor
            ));
        }
        let expected = &self.expected[record];
        let taken = self.cursor_taken;
        let last = record + 1 == self.expected.len();
        let remaining = expected.pages - taken;
        // A window without pages carries only the row, once every page is in.
        let row_alone = spec.page_count == 0 && spec.row && last && expected.row && remaining == 0;
        // A row alone names no page, so no first page is checked for it.
        if (!row_alone && spec.first_page != expected.first_page + taken)
            || spec.page_count > remaining
            || (spec.page_count == 0 && !row_alone)
        {
            return Err(format!(
                "window {} does not extend the coverage",
                spec.index
            ));
        }
        let completes = spec.page_count == remaining;
        if spec.row && !(last && completes && expected.row) {
            return Err(format!("window {} carries the row wrongly", spec.index));
        }
        let row = if spec.row { row_bytes } else { 0 };
        let length = match (&self.packed[record], &spec.packed) {
            (None, None) => u64::from(spec.page_count) * page_bytes + row,
            (Some(layout), Some(window)) => self.validate_packed_window(layout, spec, window)?,
            _ => return Err("window representation differs from pinned selection".into()),
        };
        if spec.length != length {
            return Err(format!("window {} has the wrong length", spec.index));
        }
        let before = self.pages_before_cursor;
        let expected_pages = u64::from(expected.pages);
        let expected_row = expected.row;
        self.cursor_taken += spec.page_count;
        // The record is covered when its pages are in and, for the last, its row too.
        if completes && (!(last && expected_row) || spec.row) {
            self.pages_before_cursor += expected_pages;
            self.cursor += 1;
            self.cursor_taken = 0;
        }
        self.windows += 1;
        Ok(before + u64::from(taken))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PrefixKey;

    const PAGE: u64 = 100;
    const ROW: u64 = 40;

    fn record(first_page: u32, pages: u32, row: bool) -> ExpectedRecord {
        ExpectedRecord {
            key: PrefixKey {
                consumed_tokens: 64,
                digest: [1; 16],
            },
            first_page,
            pages,
            row,
        }
    }

    fn window(index: u32, record: u32, first_page: u32, pages: u32, row: bool) -> wire::WindowSpec {
        wire::WindowSpec {
            index,
            record,
            first_page,
            page_count: pages,
            row,
            length: u64::from(pages) * PAGE + if row { ROW } else { 0 },
            ..Default::default()
        }
    }

    #[test]
    fn the_row_rides_with_the_last_pages_or_follows_in_a_window_of_its_own() {
        let mut together = Coverage::new(vec![record(0, 2, true)]);
        together
            .accept(&window(0, 0, 0, 2, true), PAGE, ROW)
            .unwrap();
        assert!(together.complete());

        let mut apart = Coverage::new(vec![record(0, 2, true)]);
        apart.accept(&window(0, 0, 0, 2, false), PAGE, ROW).unwrap();
        assert!(!apart.complete());
        // The manager names no page for a window that carries only the row.
        apart.accept(&window(1, 0, 0, 0, true), PAGE, ROW).unwrap();
        assert!(apart.complete());
    }

    #[test]
    fn a_misplaced_row_or_an_empty_window_is_refused() {
        let mut early = Coverage::new(vec![record(0, 2, true)]);
        assert!(early.accept(&window(0, 0, 0, 1, true), PAGE, ROW).is_err());
        // Pages cannot follow a record's row, and an ancestor never carries one.
        let mut ancestor = Coverage::new(vec![record(0, 1, true), record(1, 1, true)]);
        assert!(
            ancestor
                .accept(&window(0, 0, 0, 1, true), PAGE, ROW)
                .is_err()
        );
        let mut empty = Coverage::new(vec![record(0, 2, true)]);
        assert!(empty.accept(&window(0, 0, 0, 0, true), PAGE, ROW).is_err());
        // A row-only window needs a row to carry.
        let mut rowless = Coverage::new(vec![record(0, 2, false)]);
        rowless
            .accept(&window(0, 0, 0, 2, false), PAGE, ROW)
            .unwrap();
        assert!(rowless.complete());
        let mut without = Coverage::new(vec![record(0, 1, false), record(1, 1, false)]);
        without
            .accept(&window(0, 0, 0, 1, false), PAGE, ROW)
            .unwrap();
        assert!(
            without
                .accept(&window(1, 1, 1, 0, true), PAGE, ROW)
                .is_err()
        );
    }

    #[test]
    fn a_row_only_tail_is_one_window_with_no_pages() {
        let mut tail = Coverage::new(vec![record(3, 0, true)]);
        tail.accept(&window(0, 0, 3, 0, true), PAGE, ROW).unwrap();
        assert!(tail.complete());
    }

    fn make_packed_layout(
        first_page: u64,
        pages: u32,
        include_row: bool,
        num_ranks: usize,
        replicate_pairs: bool,
    ) -> crate::shared::packed::Layout {
        let ranks: Vec<crate::record::RankSizes> = (0..num_ranks)
            .map(|_| crate::record::RankSizes {
                planes: vec![4096],
                row_bytes: 4096,
            })
            .collect();
        let mut units = Vec::new();
        let mut push_group = |kind: i32, logical_index: u64| {
            let mut r = 0u32;
            while (r as usize) < num_ranks {
                let replicas = if replicate_pairs && ((r + 1) as usize) < num_ranks {
                    vec![r + 1]
                } else {
                    Vec::new()
                };
                let step = 1 + replicas.len() as u32;
                units.push(wire::PackedUnit {
                    kind,
                    logical_index,
                    stored_rank: r,
                    representation: wire::packed_unit::Representation::Packet as i32,
                    profile: vec![(0x10u8).wrapping_add(r as u8); 32],
                    original_length: 4096,
                    stored_length: 1024 + u64::from(r) * 64,
                    replicas,
                    stored_crc: 0xdead_0000 + r,
                    original_crc: 0xbeef_0000 + r,
                    raw_xxh3: 0,
                });
                r += step;
            }
        };
        for p in first_page..(first_page + u64::from(pages)) {
            push_group(wire::packed_unit::Kind::Page as i32, p);
        }
        if include_row {
            push_group(wire::packed_unit::Kind::Row as i32, 0);
        }
        let offer = wire::PackedOffer { first_page, units };
        crate::shared::packed::Layout::new(offer, &ranks, first_page, pages).unwrap()
    }

    fn reference_validate_packed_window(
        coverage: &Coverage,
        spec: &wire::WindowSpec,
        window: &wire::PackedWindow,
    ) -> Result<u64, &'static str> {
        let pinned = coverage
            .pinned_units(spec)
            .ok_or("window outside packed selection")?;
        if pinned != window.units {
            return Err("window differs from pinned selection");
        }
        Ok(pinned.iter().map(|u| u.stored_length).sum())
    }

    #[test]
    fn packed_window_validation_and_multi_record_offsets_match_reference() {
        // Multi-record plain coverage: verify O(1) pages_before_cursor matches exact prefix sum.
        let mut expected_records = Vec::new();
        let mut next_page = 10u32;
        for i in 0..64u32 {
            let pages = (i % 5) + 1;
            expected_records.push(record(next_page, pages, i == 63));
            next_page += pages;
        }
        let mut plain = Coverage::new(expected_records.clone());
        let mut win_idx = 0u32;
        let mut running_claim_page = 0u64;
        for (r_idx, rec) in expected_records.iter().enumerate() {
            let mut taken = 0u32;
            while taken < rec.pages {
                let chunk = (rec.pages - taken).min(2);
                let is_last_chunk = taken + chunk == rec.pages;
                let carries_row = rec.row && is_last_chunk;
                let spec = window(
                    win_idx,
                    r_idx as u32,
                    rec.first_page + taken,
                    chunk,
                    carries_row,
                );
                let got_offset = plain.accept(&spec, PAGE, ROW).unwrap();
                assert_eq!(got_offset, running_claim_page);
                running_claim_page += u64::from(chunk);
                taken += chunk;
                win_idx += 1;
            }
        }
        assert!(plain.complete());

        // Packed window validation parity across channel_rank = None / Some(0..4) and replicas.
        for replicate_pairs in [false, true] {
            for channel_rank in [None, Some(0), Some(1), Some(2), Some(3)] {
                let layout = make_packed_layout(12, 16, true, 4, replicate_pairs);
                let mut cov = Coverage::new(vec![record(12, 16, true)]);
                cov.channel_rank = channel_rank;
                cov.set_packed_layout(0, layout.clone());

                // Stream pages in two 8-page windows, then a row-only tail window.
                let steps = [
                    (0u32, 12u32, 8u32, false, 0u64),
                    (1, 20, 8, false, 8),
                    (2, 0, 0, true, 16),
                ];
                for (index, first_page, page_count, row, expected_claim_offset) in steps {
                    let mut probe = wire::WindowSpec {
                        index,
                        record: 0,
                        first_page,
                        page_count,
                        row,
                        ..Default::default()
                    };
                    let units = cov.pinned_units(&probe).unwrap();
                    let length: u64 = units.iter().map(|u| u.stored_length).sum();
                    let packed = wire::PackedWindow { units };
                    probe.length = length;
                    probe.packed = Some(packed.clone());

                    // Parity against reference helper on valid window.
                    let ref_res = reference_validate_packed_window(&cov, &probe, &packed);
                    let fast_res = cov.validate_packed_window(&layout, &probe, &packed);
                    assert_eq!(fast_res, ref_res);

                    // Parity on mutated (wrong unit), truncated (missing unit), and extra unit.
                    let mut truncated = packed.clone();
                    truncated.units.pop();
                    assert_eq!(
                        cov.validate_packed_window(&layout, &probe, &truncated),
                        reference_validate_packed_window(&cov, &probe, &truncated)
                    );
                    assert!(
                        cov.validate_packed_window(&layout, &probe, &truncated)
                            .is_err()
                    );

                    let mut extra = packed.clone();
                    extra.units.push(packed.units[0].clone());
                    assert_eq!(
                        cov.validate_packed_window(&layout, &probe, &extra),
                        reference_validate_packed_window(&cov, &probe, &extra)
                    );
                    assert!(cov.validate_packed_window(&layout, &probe, &extra).is_err());

                    let mut mutated = packed.clone();
                    mutated.units[0].stored_crc ^= 1;
                    assert_eq!(
                        cov.validate_packed_window(&layout, &probe, &mutated),
                        reference_validate_packed_window(&cov, &probe, &mutated)
                    );
                    assert!(
                        cov.validate_packed_window(&layout, &probe, &mutated)
                            .is_err()
                    );

                    // Representation mismatch (missing packed payload) must be refused.
                    let mut missing_packed = probe.clone();
                    missing_packed.packed = None;
                    assert!(cov.accept(&missing_packed, PAGE, ROW).is_err());

                    // Wrong declared byte length must be refused without advancing cursor.
                    let mut wrong_len = probe.clone();
                    wrong_len.length += 1;
                    assert!(cov.accept(&wrong_len, PAGE, ROW).is_err());

                    // Valid window advances coverage and returns exact claim-order page index.
                    let got = cov.accept(&probe, PAGE, ROW).unwrap();
                    assert_eq!(got, expected_claim_offset);
                }
                assert!(cov.complete());
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_coverage_accept_packed_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        let layout = make_packed_layout(0, 128, true, 4, false);
        let mut cov = Coverage::new(vec![record(0, 128, true)]);
        cov.set_packed_layout(0, layout.clone());
        let probe = wire::WindowSpec {
            index: 0,
            record: 0,
            first_page: 0,
            page_count: 128,
            row: true,
            ..Default::default()
        };
        let units = cov.pinned_units(&probe).unwrap();
        let packed = wire::PackedWindow { units };

        let iters = 20_000usize;
        let mut base_ms = [0.0f64; 3];
        let mut opt_ms = [0.0f64; 3];
        let mut base_chk = 0u64;
        let mut opt_chk = 0u64;

        for run in 0..3 {
            let t0 = Instant::now();
            let mut acc = 0u64;
            for _ in 0..iters {
                acc = acc.wrapping_add(
                    reference_validate_packed_window(
                        black_box(&cov),
                        black_box(&probe),
                        black_box(&packed),
                    )
                    .unwrap(),
                );
            }
            base_ms[run] = t0.elapsed().as_secs_f64() * 1e3;
            base_chk = acc;

            let t1 = Instant::now();
            let mut acc = 0u64;
            for _ in 0..iters {
                acc = acc.wrapping_add(
                    cov.validate_packed_window(
                        black_box(&layout),
                        black_box(&probe),
                        black_box(&packed),
                    )
                    .unwrap(),
                );
            }
            opt_ms[run] = t1.elapsed().as_secs_f64() * 1e3;
            opt_chk = acc;
        }
        assert_eq!(base_chk, opt_chk);
        base_ms.sort_by(|a, b| a.total_cmp(b));
        opt_ms.sort_by(|a, b| a.total_cmp(b));
        println!(
            "coverage_validate_packed_window (128p x 4r = {} units, {} iters): base median={:.2}ms (min={:.2} max={:.2}) opt median={:.2}ms (min={:.2} max={:.2}) speedup={:.2}x chk={}",
            packed.units.len(),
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
