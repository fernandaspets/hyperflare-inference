/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Exports of host-tier holdings: pinned record chains that fill windows from
//! slots in memory or from record files.

use std::{
    fs::File,
    path::{Path, PathBuf},
    sync::Arc,
};

use flare_eos::FileReadAt;

use crate::{Error, PrefixKey, Result, disk::ReadAhead, geometry::BLOCK_BYTES, record::Header};

use super::{
    exporter::{Checksums, HostChain, HostPin, HostRecord, HostWindow},
    tiers::{RecordSums, Releases},
};

/// The records of an export: the nodes from the one holding the page that
/// contains `begin_tokens` to the endpoint, each with the pages and first page
/// it supplies. `nodes` are ascending `(key, tail pages)`; the
/// endpoint carries the row when `want_row`.
#[cfg(test)]
pub(crate) fn host_chain(
    page_tokens: u64,
    begin_tokens: u64,
    want_row: bool,
    nodes: &[(PrefixKey, usize)],
) -> HostChain {
    host_chain_kept(page_tokens, begin_tokens, want_row, nodes).0
}

/// Build the export chain and the positions of the records it kept, in order. A
/// node that supplies no page is not a record unless it is the last, so whatever
/// is held per node must be cut to these before windows name records by index.
pub(crate) fn host_chain_kept(
    page_tokens: u64,
    begin_tokens: u64,
    want_row: bool,
    nodes: &[(PrefixKey, usize)],
) -> (HostChain, Vec<usize>) {
    let start_page = begin_tokens / page_tokens;
    let mut records = Vec::with_capacity(nodes.len());
    let mut kept = Vec::with_capacity(nodes.len());
    let mut total_pages = 0u64;
    for (index, (key, tail)) in nodes.iter().enumerate() {
        let end = key.consumed_tokens / page_tokens;
        let start = end.saturating_sub(*tail as u64);
        let from = start.max(start_page);
        let pages = end.saturating_sub(from);
        let last = index + 1 == nodes.len();
        if pages == 0 && !last {
            continue;
        }
        kept.push(index);
        total_pages += pages;
        records.push(HostRecord {
            key: *key,
            first_page: (from - start) as u32,
            pages: pages as u32,
            row: last && want_row,
        });
    }
    let chain = HostChain {
        total_pages,
        row: want_row,
        records,
    };
    (chain, kept)
}

fn check_window(
    chain: &HostChain,
    window: &HostWindow,
    dst: &[u8],
    page: u64,
    row: u64,
) -> Result<()> {
    let record = chain
        .records
        .get(window.record as usize)
        .ok_or_else(|| Error::new("window names no record"))?;
    let end = u64::from(record.first_page) + u64::from(record.pages);
    if window.first_page < record.first_page
        || u64::from(window.first_page) + u64::from(window.page_count) > end
        || (window.row && !record.row)
        || u64::from(window.page_count)
            .checked_mul(page)
            .and_then(|n| n.checked_add(if window.row { row } else { 0 }))
            != Some(dst.len() as u64)
    {
        return Err(Error::new("window does not fit the pinned record"));
    }
    Ok(())
}

/// One pinned record in memory.
pub(crate) struct MemorySpan {
    /// Addresses of every tail page slab of the record.
    pub pages: Vec<usize>,
    pub row: Option<Vec<usize>>,
    pub sums: Arc<RecordSums>,
    pub packed: Option<Arc<crate::memory::PackedMemory>>,
    pub slab_bytes: usize,
}

/// A chain of records in registered host memory, held in place by pins that
/// the store releases once this is dropped.
pub struct MemoryPin {
    pub(crate) chain: HostChain,
    pub(crate) spans: Vec<MemorySpan>,
    pub(crate) layout: Arc<crate::Layout>,
    pub(crate) keys: Vec<PrefixKey>,
    pub(crate) releases: Releases,
}

/// Slice the packed page units covering `[start, end)` in `O(log U)` via `partition_point`.
/// `PackedMemory::pages` is built in non-decreasing `logical_index` order (verified once per
/// pinned record in `MemoryPin::packed_offer_for`, while keeping window slicing strictly
/// `O(log U)` in debug builds via `O(1)` boundary assertions).
#[inline]
fn packed_page_slice(
    pages: &[(crate::shared::wire::PackedUnit, usize)],
    start: u64,
    end: u64,
) -> &[(crate::shared::wire::PackedUnit, usize)] {
    if start >= end || pages.is_empty() {
        return &[];
    }
    let lo = pages.partition_point(|(u, _)| u.logical_index < start);
    let hi = lo + pages[lo..].partition_point(|(u, _)| u.logical_index < end);
    debug_assert!(
        lo == 0 || pages[lo - 1].0.logical_index < start,
        "PackedMemory::pages must be sorted by logical_index"
    );
    debug_assert!(
        lo == hi || (pages[lo].0.logical_index >= start && pages[hi - 1].0.logical_index < end),
        "PackedMemory::pages must be sorted by logical_index"
    );
    debug_assert!(
        hi == pages.len() || pages[hi].0.logical_index >= end,
        "PackedMemory::pages must be sorted by logical_index"
    );
    &pages[lo..hi]
}

fn copy_packed_units(
    slabs: &[usize],
    slab_bytes: usize,
    units: &[(crate::shared::wire::PackedUnit, usize)],
    dst: &mut [u8],
    written: &mut usize,
) -> Result<()> {
    if units.is_empty() {
        return Ok(());
    }
    let start_off = units[0].1;
    let mut total_len = 0usize;
    let mut contiguous = true;
    for (u, byte_off) in units {
        let len = usize::try_from(u.stored_length)
            .map_err(|_| Error::new("packed put window buffer too small"))?;
        let expected_off = start_off
            .checked_add(total_len)
            .ok_or_else(|| Error::new("packed put unit offset overflow"))?;
        if *byte_off != expected_off {
            contiguous = false;
            break;
        }
        total_len = total_len
            .checked_add(len)
            .ok_or_else(|| Error::new("packed put window buffer too small"))?;
    }
    if contiguous {
        let end = written
            .checked_add(total_len)
            .ok_or_else(|| Error::new("packed put window buffer too small"))?;
        let out = dst
            .get_mut(*written..end)
            .ok_or_else(|| Error::new("packed put window buffer too small"))?;
        crate::memory::read_from_slabs(slabs, slab_bytes, start_off, out);
        *written = end;
        return Ok(());
    }
    for (u, byte_off) in units {
        let len = usize::try_from(u.stored_length)
            .map_err(|_| Error::new("packed put window buffer too small"))?;
        let end = written
            .checked_add(len)
            .ok_or_else(|| Error::new("packed put window buffer too small"))?;
        let out = dst
            .get_mut(*written..end)
            .ok_or_else(|| Error::new("packed put window buffer too small"))?;
        crate::memory::read_from_slabs(slabs, slab_bytes, *byte_off, out);
        *written = end;
    }
    Ok(())
}

impl HostPin for MemoryPin {
    fn chain(&self) -> &HostChain {
        &self.chain
    }

    fn is_packed(&self, record: usize) -> bool {
        self.spans.get(record).is_some_and(|s| s.packed.is_some())
    }

    fn packed_offer_for(&self, record: usize) -> Option<crate::shared::wire::PackedOffer> {
        let rec = self.chain.records.get(record)?;
        let packed = self.spans.get(record)?.packed.as_ref()?;
        debug_assert!(
            packed
                .pages
                .windows(2)
                .all(|w| w[0].0.logical_index <= w[1].0.logical_index),
            "PackedMemory::pages must be sorted by logical_index"
        );
        let start = packed.first_page + u64::from(rec.first_page);
        let end = start + u64::from(rec.pages);
        let page_units = packed_page_slice(&packed.pages, start, end);
        let row_units = if rec.row {
            Some(packed.row.as_deref()?)
        } else {
            None
        };
        let mut units = Vec::with_capacity(page_units.len() + row_units.map_or(0, |r| r.len()));
        for (u, _) in page_units {
            units.push(u.clone());
        }
        if let Some(row_units) = row_units {
            for (u, _) in row_units {
                units.push(u.clone());
            }
        }
        Some(crate::shared::wire::PackedOffer {
            first_page: start,
            units,
        })
    }

    // Packed units have variable compressed lengths, so callers bound reads by destination
    // capacity rather than raw `check_window` (`page_count * raw_page_bytes == dst.len()`).
    fn read_packed(&mut self, window: &HostWindow, dst: &mut [u8]) -> Result<usize> {
        let span = self
            .spans
            .get(window.record as usize)
            .ok_or_else(|| Error::new("window names no record"))?;
        let packed = span
            .packed
            .as_ref()
            .ok_or_else(|| Error::new("record is not stored packed"))?;
        let start = packed.first_page + u64::from(window.first_page);
        let end = start + u64::from(window.page_count);
        let page_units = packed_page_slice(&packed.pages, start, end);
        let mut written = 0usize;
        copy_packed_units(&span.pages, span.slab_bytes, page_units, dst, &mut written)?;
        if window.row {
            let row_slots = span
                .row
                .as_ref()
                .ok_or_else(|| Error::new("the record has no row"))?;
            let row_units = packed
                .row
                .as_ref()
                .ok_or_else(|| Error::new("the record has no packed row"))?;
            copy_packed_units(row_slots, span.slab_bytes, row_units, dst, &mut written)?;
        }
        Ok(written)
    }

    fn read(&mut self, window: &HostWindow, dst: &mut [u8]) -> Result<Checksums> {
        check_window(
            &self.chain,
            window,
            dst,
            self.layout.page_record_bytes,
            self.layout.row_record_bytes,
        )?;
        let page_bytes = self.layout.page_record_bytes as usize;
        let span = &self.spans[window.record as usize];
        if span.packed.is_some() {
            return Err(Error::new("cannot raw-read a packed host record"));
        }
        let mut offset = 0;
        let mut pages = Vec::with_capacity(window.page_count as usize);
        for page in window.first_page..window.first_page + window.page_count {
            let source = span.pages[page as usize];
            // The record is pinned, so its slot is mapped and unchanged.
            let bytes = unsafe { std::slice::from_raw_parts(source as *const u8, page_bytes) };
            dst[offset..offset + page_bytes].copy_from_slice(bytes);
            offset += page_bytes;
            pages.push(span.sums.pages[page as usize]);
        }
        let row = if window.row {
            let slots = span
                .row
                .as_ref()
                .ok_or_else(|| Error::new("the record has no row"))?;
            for (address, record_offset, len) in crate::slab::row_pieces(&self.layout, slots) {
                let bytes = unsafe { std::slice::from_raw_parts(address as *const u8, len) };
                let start = offset + record_offset as usize;
                dst[start..start + len].copy_from_slice(bytes);
            }
            span.sums.row
        } else {
            None
        };
        Ok(Checksums { pages, row })
    }
}

impl Drop for MemoryPin {
    fn drop(&mut self) {
        self.releases.push(&self.keys);
    }
}

/// Records of fewer bytes than this are read through the page cache.
const MIN_AHEAD_BYTES: u64 = 2 * 4 << 20;

/// One pinned record file.
pub(crate) struct FileSpan {
    pub path: PathBuf,
    pub header: Header,
    open: Option<OpenSpan>,
}

impl FileSpan {
    pub(crate) fn new(path: PathBuf, header: Header) -> Self {
        Self {
            path,
            header,
            open: None,
        }
    }
}

/// A span's file as the export reads it.
struct OpenSpan {
    /// Page-cache reads, for the checksums and whatever cannot be read directly.
    file: File,
    /// The pages' read-ahead, then the row's, from the file past the page cache, if the
    /// filesystem allows it and the range is aligned for it.
    ahead: Option<ReadAhead>,
}

/// A chain of record files, held in place by pins that the store releases once
/// this is dropped. Pages are read from the files and the checksums served are
/// the ones the files persist.
///
/// A cold record read through the page cache a window at a time runs at a fraction of the
/// device's rate: readahead is a few requests deep, and each window waits for the device
/// before the next is asked for. The pages of a record are therefore read ahead directly
/// from the device, the same way the disk tier restores them, with several blocks in flight
/// while earlier windows are copied out. The row, last in the record, is read the same way.
pub struct FilePin {
    pub(crate) chain: HostChain,
    pub(crate) spans: Vec<FileSpan>,
    pub(crate) page_bytes: u64,
    pub(crate) row_bytes: u64,
    pub(crate) keys: Vec<PrefixKey>,
    pub(crate) releases: Releases,
}

impl HostPin for FilePin {
    fn chain(&self) -> &HostChain {
        &self.chain
    }

    fn is_packed(&self, record: usize) -> bool {
        self.spans
            .get(record)
            .is_some_and(|s| s.header.packed.is_some())
    }

    fn packed_offer_for(&self, record: usize) -> Option<crate::shared::wire::PackedOffer> {
        let rec = self.chain.records.get(record)?;
        let layout = self.spans.get(record)?.header.packed.as_ref()?;
        let start = layout.offer().first_page + u64::from(rec.first_page);
        let units = layout
            .units(rec.first_page as usize, rec.pages as usize, rec.row)?
            .to_vec();
        Some(crate::shared::wire::PackedOffer {
            first_page: start,
            units,
        })
    }

    // Packed file windows have variable compressed byte lengths, so page bounds are checked
    // against `PackedLayout::page_count` and output capacity against `dst.len()`.
    fn read_packed(&mut self, window: &HostWindow, dst: &mut [u8]) -> Result<usize> {
        let rec_idx = window.record as usize;
        let (page_segment, start_rel, len) = {
            let span = self
                .spans
                .get(rec_idx)
                .ok_or_else(|| Error::new("window names no record"))?;
            let layout = span
                .header
                .packed
                .as_ref()
                .ok_or_else(|| Error::new("record file is not stored packed"))?;
            let first = window.first_page as usize;
            let count = window.page_count as usize;
            if first
                .checked_add(count)
                .is_none_or(|end| end > layout.page_count())
            {
                return Err(Error::new("packed put window exceeds record pages"));
            }
            let start_rel = if count == 0 && window.row {
                layout.page_offset(layout.page_count())
            } else {
                layout.page_offset(first)
            };
            let end_rel = if window.row {
                layout.physical_bytes()
            } else {
                layout.page_offset(first + count)
            };
            let len = end_rel
                .checked_sub(start_rel)
                .ok_or_else(|| Error::new("packed put window range is inverted"))?
                as usize;
            (span.header.page_segment, start_rel, len)
        };
        let out = dst
            .get_mut(..len)
            .ok_or_else(|| Error::new("packed put window buffer too small"))?;
        let span = &mut self.spans[rec_idx];
        if span.open.is_none() {
            let file = File::open(&span.path)
                .map_err(|e| Error::caused_by(format!("cannot open {}", span.path.display()), e))?;
            span.open = Some(OpenSpan { file, ahead: None });
        }
        if len > 0 {
            let open = span.open.as_mut().expect("opened");
            open.file
                .read_exact_at(out, page_segment + start_rel)
                .map_err(|e| {
                    Error::caused_by(
                        format!("cannot read packed window of {}", span.path.display()),
                        e,
                    )
                })?;
        }
        let record = &self.chain.records[rec_idx];
        if window.first_page + window.page_count >= record.first_page + record.pages
            && (window.row || !record.row)
        {
            span.open = None;
        }
        Ok(len)
    }

    fn read(&mut self, window: &HostWindow, dst: &mut [u8]) -> Result<Checksums> {
        let rec_idx = window.record as usize;
        if self
            .spans
            .get(rec_idx)
            .is_some_and(|s| s.header.packed.is_some())
        {
            return Err(Error::new(
                "cannot serve a raw export window from a v4 packed record file",
            ));
        }
        check_window(&self.chain, window, dst, self.page_bytes, self.row_bytes)?;
        let (record_first, record_pages) = {
            let record = &self.chain.records[rec_idx];
            (record.first_page, record.pages)
        };
        let span = &mut self.spans[rec_idx];
        let page_segment = span.header.page_segment;
        let checksum_segment = span.header.checksum_segment();
        let row_segment = span.header.row_segment;
        if span.open.is_none() {
            let file = File::open(&span.path)
                .map_err(|e| Error::caused_by(format!("cannot open {}", span.path.display()), e))?;
            span.open = Some(OpenSpan { file, ahead: None });
        }
        let page_bytes = self.page_bytes;
        let count = window.page_count as usize;
        let pages_bytes = count * page_bytes as usize;
        let first = u64::from(window.first_page);
        let pages_at = page_segment + first * page_bytes;
        let open = span.open.as_mut().expect("opened");
        if count > 0 {
            let end = page_segment + u64::from(record_first + record_pages) * page_bytes;
            // Reading ahead starts at the first window read of a record and runs to the end
            // of the pages this export takes. It pays for the thread and ring only on a
            // record of several blocks; a window that does not follow the last, a record
            // too small to gain from it and a filesystem that refuses direct I/O are read
            // through the cache.
            read_range(&span.path, open, &mut dst[..pages_bytes], pages_at, end).map_err(|e| {
                Error::caused_by(format!("cannot read pages of {}", span.path.display()), e)
            })?;
        }
        let mut stack_sums = [0u8; crate::slab::WINDOW_PAGES * 8];
        let mut heap_sums;
        let stored: &mut [u8] = if count <= crate::slab::WINDOW_PAGES {
            &mut stack_sums[..count * 8]
        } else {
            heap_sums = vec![0u8; count * 8];
            &mut heap_sums
        };
        if !stored.is_empty() {
            open.file
                .read_exact_at(stored, checksum_segment + first * 8)
                .map_err(|e| {
                    Error::caused_by(
                        format!("cannot read checksums of {}", span.path.display()),
                        e,
                    )
                })?;
        }
        let mut pages = Vec::with_capacity(count);
        for chunk in stored.chunks_exact(8) {
            pages.push(u64::from_le_bytes(chunk.try_into().expect("eight bytes")));
        }
        let row = if window.row {
            // The row, often 100 MiB or more, is read ahead like the pages: drop the pages'
            // read-ahead, which ends at their last page, so the row gets its own.
            let at = row_segment;
            open.ahead = None;
            let dst = &mut dst[pages_bytes..pages_bytes + self.row_bytes as usize];
            read_range(&span.path, open, dst, at, at + self.row_bytes).map_err(|e| {
                Error::caused_by(format!("cannot read the row of {}", span.path.display()), e)
            })?;
            // The persisted row checksum is in the file's own header.
            let mut block = [0u8; crate::record::HEADER_BYTES];
            open.file.read_exact_at(&mut block, 0).map_err(|e| {
                Error::caused_by(
                    format!("cannot read the header of {}", span.path.display()),
                    e,
                )
            })?;
            Some(Header::decode(&block)?.row_checksum)
        } else {
            None
        };
        // The record's pages are all served: its file, thread and ring are not kept for the
        // rest of the export. A chain of many records otherwise holds a descriptor or two and
        // a thread for each until the export ends.
        if window.first_page + window.page_count >= record_first + record_pages {
            span.open = None;
        }
        Ok(Checksums { pages, row })
    }
}

/// Reads `dst` from `at` in the open file, ahead of the consumer past the page cache when the
/// range `at..end` is block aligned and long enough, and through the cache otherwise.
fn read_range(
    path: &Path,
    open: &mut OpenSpan,
    dst: &mut [u8],
    at: u64,
    end: u64,
) -> std::io::Result<()> {
    let direct = at.is_multiple_of(BLOCK_BYTES)
        && end.is_multiple_of(BLOCK_BYTES)
        && end - at >= MIN_AHEAD_BYTES;
    if open.ahead.is_none() && direct {
        open.ahead = flare_eos::direct_file(path, false)
            .ok()
            .and_then(|direct| ReadAhead::start(direct, at, end).ok());
    }
    match open.ahead.as_mut().filter(|ahead| ahead.at(at)) {
        Some(ahead) => ahead
            .read(dst)
            .map_err(|e| std::io::Error::other(e.to_string())),
        None => {
            open.ahead = None;
            open.file.read_exact_at(dst, at)
        }
    }
}

impl Drop for FilePin {
    fn drop(&mut self) {
        self.releases.push(&self.keys);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(tokens: u64, salt: u8) -> PrefixKey {
        PrefixKey {
            consumed_tokens: tokens,
            digest: [salt; 16],
        }
    }

    #[test]
    fn a_node_with_no_page_is_not_a_record_and_the_kept_positions_say_which_nodes_are() {
        // b ends in the page a ended in, so it holds none; c holds pages 50..100.
        let nodes = [(key(800, 1), 50), (key(805, 2), 0), (key(1600, 3), 50)];
        let (chain, kept) = host_chain_kept(16, 0, true, &nodes);
        assert_eq!(kept, [0, 2]);
        assert_eq!(
            chain.records.iter().map(|r| r.key).collect::<Vec<_>>(),
            [key(800, 1), key(1600, 3)]
        );
        // The last node stays whatever it supplies: its row is the claim.
        let tail = [(key(800, 1), 50), (key(805, 2), 0)];
        let (chain, kept) = host_chain_kept(16, 0, true, &tail);
        assert_eq!(kept, [0, 1]);
        assert!(chain.records[1].row && chain.records[1].pages == 0);
    }

    #[test]
    fn records_start_where_the_split_falls_and_a_split_in_the_last_page_leaves_a_row_only_tail() {
        // Pages of 16 tokens: a covers pages 0..50, b pages 50..100.
        let nodes = [(key(800, 1), 50), (key(1600, 2), 50)];
        let chain = host_chain(16, 0, true, &nodes);
        assert_eq!(chain.total_pages, 100);
        assert_eq!(chain.records[0].first_page, 0);
        assert!(!chain.records[0].row && chain.records[1].row);
        // Starting inside b skips a entirely.
        let chain = host_chain(16, 1000, true, &nodes);
        assert_eq!(chain.records.len(), 1);
        assert_eq!(chain.records[0].key, key(1600, 2));
        assert_eq!(
            (chain.records[0].first_page, chain.records[0].pages),
            (12, 38)
        );
        // Starting at the page the endpoint ends in: its row alone.
        let chain = host_chain(16, 1600, true, &nodes);
        assert_eq!(chain.total_pages, 0);
        assert_eq!(
            (chain.records[0].first_page, chain.records[0].pages),
            (50, 0)
        );
        assert!(chain.records[0].row);
        // Without the row, no record carries one.
        assert!(
            host_chain(16, 0, false, &nodes)
                .records
                .iter()
                .all(|r| !r.row)
        );
    }

    #[test]
    fn a_memory_pin_copies_pages_and_serves_the_checksums_it_was_given_and_releases_on_drop() {
        let page = 64usize;
        let data: Vec<u8> = (0..3 * page + 32).map(|i| (i * 7) as u8).collect();
        let base = data.as_ptr() as usize;
        let releases = Releases::default();
        let sums = Arc::new(RecordSums {
            pages: vec![11, 22, 33],
            row: Some(44),
        });
        let nodes = [(key(48, 1), 3)];
        let mut pin = MemoryPin {
            chain: host_chain(16, 16, true, &nodes),
            spans: vec![MemorySpan {
                pages: vec![base, base + page, base + 2 * page],
                row: Some(vec![base + 3 * page]),
                sums,
                packed: None,
                slab_bytes: page,
            }],
            layout: Arc::new(crate::Layout {
                page_tokens: 16,
                page_record_bytes: page as u64,
                row_record_bytes: 32,
                ranks: vec![crate::geometry::RankLayout {
                    page_offset: 0,
                    plane_offsets: vec![0],
                    plane_bytes: vec![64],
                    row_bytes: 64,
                    row_offset: 0,
                }],
            }),
            keys: vec![key(48, 1)],
            releases: releases.clone(),
        };
        assert_eq!(
            (
                pin.chain().records[0].first_page,
                pin.chain().records[0].pages
            ),
            (1, 2)
        );
        let window = HostWindow {
            record: 0,
            first_page: 1,
            page_count: 2,
            row: true,
        };
        let mut dst = vec![0u8; 2 * page + 32];
        let sums = pin.read(&window, &mut dst).unwrap();
        assert_eq!(dst, data[page..]);
        assert_eq!((sums.pages, sums.row), (vec![22, 33], Some(44)));
        // A window outside what was pinned is refused.
        let outside = HostWindow {
            record: 0,
            first_page: 0,
            page_count: 1,
            row: false,
        };
        assert!(pin.read(&outside, &mut vec![0u8; page]).is_err());
        assert!(pin.read(&window, &mut [0u8; 5]).is_err());
        drop(pin);
        assert_eq!(releases.drain(), [key(48, 1)]);
    }

    /// Writes a record file: the header, `pages` pages of `pattern` with their checksums, the row.
    fn write_record(
        directory: &Path,
        header: &Header,
        page: usize,
        pages: u32,
        pattern: &dyn Fn(u32) -> Vec<u8>,
        row: &[u8],
    ) -> PathBuf {
        let mut file = vec![0u8; header.length_with_row() as usize];
        file[..crate::record::HEADER_BYTES].copy_from_slice(&header.encode().unwrap());
        for p in 0..pages {
            let at = header.page_segment as usize + p as usize * page;
            file[at..at + page].copy_from_slice(&pattern(p));
            let sum = header.checksum_segment() as usize + p as usize * 8;
            file[sum..sum + 8].copy_from_slice(&crate::record::checksum(&pattern(p)).to_le_bytes());
        }
        let at = header.row_segment as usize;
        file[at..at + row.len()].copy_from_slice(row);
        let path = directory.join("record");
        std::fs::write(&path, &file).unwrap();
        path
    }

    #[test]
    fn a_file_pin_serves_windows_in_order_and_out_of_order_with_the_persisted_checksums() {
        use crate::testing::geometry;
        let base = std::env::var_os("FLARE_OFFLOAD_TEST_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let directory = base.join(format!("flare-file-pin-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        let geometry = [geometry(16, &[("k", 4096), ("v", 4096)], 4096)];
        let pages = 40u32;
        let mut header = Header::new(
            &geometry,
            [1; 32],
            [2; 16],
            key(16 * u64::from(pages), 9),
            None,
            [3; 16],
            pages,
            std::time::SystemTime::now(),
        )
        .unwrap();
        let page = 8192usize;
        let pattern =
            |p: u32| -> Vec<u8> { (0..page).map(|i| (i as u32 * 3 + p * 11) as u8).collect() };
        let stored_row = vec![5u8; 4096];
        header.row_checksum = crate::record::checksum(&stored_row);
        let path = write_record(&directory, &header, page, pages, &pattern, &stored_row);
        // The export starts at page 4 and takes the row.
        let nodes = [(header.key, pages as usize)];
        let mut pin = FilePin {
            chain: host_chain(16, 4 * 16, true, &nodes),
            spans: vec![FileSpan::new(path, header.clone())],
            page_bytes: page as u64,
            row_bytes: 4096,
            keys: vec![header.key],
            releases: Releases::default(),
        };
        // Windows of 5 pages in order, a window skipped (read later), then the tail.
        let mut check = |first: u32, count: u32, row: bool| {
            let mut dst = vec![0u8; count as usize * page + if row { 4096 } else { 0 }];
            let window = HostWindow {
                record: 0,
                first_page: first,
                page_count: count,
                row,
            };
            let sums = pin.read(&window, &mut dst).unwrap();
            for i in 0..count {
                let at = i as usize * page;
                assert_eq!(
                    dst[at..at + page],
                    pattern(first + i)[..],
                    "page {}",
                    first + i
                );
                assert_eq!(
                    sums.pages[i as usize],
                    crate::record::checksum(&pattern(first + i))
                );
            }
            if row {
                assert_eq!(dst[count as usize * page..], stored_row[..]);
                assert_eq!(sums.row, Some(crate::record::checksum(&stored_row)));
            }
        };
        check(4, 5, false);
        check(9, 5, false);
        check(19, 5, false);
        check(14, 5, false);
        check(24, 16, true);
        std::fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn a_row_of_several_blocks_read_ahead_directly_follows_pages_read_ahead_in_the_same_window() {
        let base = std::env::var_os("FLARE_OFFLOAD_TEST_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let directory = base.join(format!("flare-file-pin-row-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        // 1024 pages of 8 KiB are MIN_AHEAD_BYTES: they are read ahead, then the row is.
        let (page, pages) = (8192usize, 1024u32);
        let row_bytes = 3 * MIN_AHEAD_BYTES as usize;
        let geometry = [crate::testing::geometry(
            16,
            &[("k", 4096), ("v", 4096)],
            row_bytes as u64,
        )];
        let mut header = Header::new(
            &geometry,
            [1; 32],
            [2; 16],
            key(16 * u64::from(pages), 9),
            None,
            [3; 16],
            pages,
            std::time::SystemTime::now(),
        )
        .unwrap();
        let pattern =
            |p: u32| -> Vec<u8> { (0..page).map(|i| (i as u32 * 3 + p * 11) as u8).collect() };
        let stored_row: Vec<u8> = (0..row_bytes).map(|i| (i * 7 + i / 4093) as u8).collect();
        header.row_checksum = crate::record::checksum(&stored_row);
        let path = write_record(&directory, &header, page, pages, &pattern, &stored_row);
        let nodes = [(header.key, pages as usize)];
        let mut pin = FilePin {
            chain: host_chain(16, 0, true, &nodes),
            spans: vec![FileSpan::new(path, header.clone())],
            page_bytes: page as u64,
            row_bytes: row_bytes as u64,
            keys: vec![header.key],
            releases: Releases::default(),
        };
        let mut dst = vec![0u8; pages as usize * page + row_bytes];
        let window = HostWindow {
            record: 0,
            first_page: 0,
            page_count: pages,
            row: true,
        };
        let sums = pin.read(&window, &mut dst).unwrap();
        for p in 0..pages {
            let at = p as usize * page;
            assert!(dst[at..at + page] == pattern(p)[..], "page {p}");
            assert_eq!(sums.pages[p as usize], crate::record::checksum(&pattern(p)));
        }
        assert!(dst[pages as usize * page..] == stored_row[..]);
        assert_eq!(sums.row, Some(crate::record::checksum(&stored_row)));
        std::fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn a_pin_over_many_records_keeps_open_only_the_record_it_is_reading() {
        let base = std::env::var_os("FLARE_OFFLOAD_TEST_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let directory = base.join(format!("flare-file-pin-many-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        let geometry = [crate::testing::geometry(
            16,
            &[("k", 4096), ("v", 4096)],
            4096,
        )];
        let page = 8192u64;
        // One record file stands for every record of a long chain; a record of 1500 pages
        // (12 MiB) is read ahead, the small ones are not.
        let shape = |pages: u32| {
            let mut header = Header::new(
                &geometry,
                [1; 32],
                [2; 16],
                key(16 * u64::from(pages), 9),
                None,
                [3; 16],
                pages,
                std::time::SystemTime::now(),
            )
            .unwrap();
            header.row_checksum = 0;
            let mut file = vec![0u8; header.length_with_row() as usize];
            file[..crate::record::HEADER_BYTES].copy_from_slice(&header.encode().unwrap());
            (header, file)
        };
        let (small, small_file) = shape(4);
        let (large, large_file) = shape(1500);
        let small_path = directory.join("small");
        let large_path = directory.join("large");
        std::fs::write(&small_path, small_file).unwrap();
        std::fs::write(&large_path, large_file).unwrap();
        let mut records = Vec::new();
        let mut spans = Vec::new();
        for index in 0..400u32 {
            let (path, header, pages) = if index % 100 == 99 {
                (&large_path, &large, 1500)
            } else {
                (&small_path, &small, 4)
            };
            records.push(HostRecord {
                key: key(1000 + u64::from(index), 1),
                first_page: 0,
                pages,
                row: false,
            });
            spans.push(FileSpan::new(path.clone(), header.clone()));
        }
        let mut pin = FilePin {
            chain: HostChain {
                total_pages: records.iter().map(|r| u64::from(r.pages)).sum(),
                row: false,
                records,
            },
            spans,
            page_bytes: page,
            row_bytes: 4096,
            keys: Vec::new(),
            releases: Releases::default(),
        };
        let mut dst = vec![0u8; 500 * page as usize];
        for record in 0..400u32 {
            let pages = pin.chain.records[record as usize].pages;
            let mut first = 0;
            while first < pages {
                let count = (pages - first).min(500);
                let window = HostWindow {
                    record,
                    first_page: first,
                    page_count: count,
                    row: false,
                };
                pin.read(&window, &mut dst[..count as usize * page as usize])
                    .unwrap();
                first += count;
                let open = pin.spans.iter().filter(|span| span.open.is_some()).count();
                assert!(open <= 1, "{open} records held open at record {record}");
            }
            assert!(
                pin.spans.iter().all(|span| span.open.is_none()),
                "record {record} was left open once its pages were read"
            );
        }
        std::fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn memory_and_file_packed_pins_match_linear_reference_across_contiguous_and_gapped_slabs() {
        use crate::shared::{
            packed::Layout as PackedLayout,
            wire::{
                PackedOffer, PackedUnit,
                packed_unit::{Kind, Representation},
            },
        };

        let slab_bytes = 512usize;
        let num_ranks = 3u32;
        let pages = 24u32;
        let first_page_base = 10u64;
        let profile = vec![0x5Au8; 32];

        for gapped in [false, true] {
            let mut mem_pages = Vec::new();
            let mut file_units = Vec::new();
            let mut byte_off = 0usize;
            for p in 0..u64::from(pages) {
                for r in 0..num_ranks {
                    let stored_len = 90 + ((p * 13 + u64::from(r) * 29) % 120);
                    let u = PackedUnit {
                        kind: Kind::Page as i32,
                        logical_index: first_page_base + p,
                        stored_rank: r,
                        replicas: Vec::new(),
                        representation: Representation::Packet as i32,
                        profile: profile.clone(),
                        original_length: 4096,
                        stored_length: stored_len,
                        stored_crc: 1,
                        original_crc: 2,
                        raw_xxh3: 0,
                    };
                    mem_pages.push((u.clone(), byte_off));
                    file_units.push(u);
                    byte_off += stored_len as usize + if gapped { 17 } else { 0 };
                }
            }
            let mut mem_row = Vec::new();
            let mut row_off = 0usize;
            for r in 0..num_ranks {
                let stored_len = 110 + u64::from(r) * 19;
                let u = PackedUnit {
                    kind: Kind::Row as i32,
                    logical_index: 0,
                    stored_rank: r,
                    replicas: Vec::new(),
                    representation: Representation::Packet as i32,
                    profile: profile.clone(),
                    original_length: 4096,
                    stored_length: stored_len,
                    stored_crc: 3,
                    original_crc: 4,
                    raw_xxh3: 0,
                };
                mem_row.push((u.clone(), row_off));
                file_units.push(u);
                row_off += stored_len as usize + if gapped { 11 } else { 0 };
            }

            let page_slab_count = byte_off.div_ceil(slab_bytes);
            let backing_pages: Vec<u8> = (0..page_slab_count * slab_bytes)
                .map(|i| (i.wrapping_mul(37).wrapping_add(i >> 5)) as u8)
                .collect();
            let page_slabs: Vec<usize> = (0..page_slab_count)
                .map(|s| backing_pages.as_ptr() as usize + s * slab_bytes)
                .collect();
            let row_slab_count = row_off.div_ceil(slab_bytes).max(1);
            let backing_row: Vec<u8> = (0..row_slab_count * slab_bytes)
                .map(|i| (i.wrapping_mul(19).wrapping_add(7)) as u8)
                .collect();
            let row_slabs: Vec<usize> = (0..row_slab_count)
                .map(|s| backing_row.as_ptr() as usize + s * slab_bytes)
                .collect();

            let packed_mem = Arc::new(crate::memory::PackedMemory {
                first_page: first_page_base,
                page_count: pages as usize,
                pages: mem_pages.clone(),
                row: Some(mem_row.clone()),
            });

            for &(rec_first, rec_pages, rec_row) in &[
                (0u32, pages, true),
                (0, 7, false),
                (5, 11, true),
                (pages, 0, true),
                (pages, 0, false),
            ] {
                let mut pin = MemoryPin {
                    chain: HostChain {
                        total_pages: u64::from(rec_pages),
                        row: rec_row,
                        records: vec![HostRecord {
                            key: key(16 * (first_page_base + u64::from(pages)), 1),
                            first_page: rec_first,
                            pages: rec_pages,
                            row: rec_row,
                        }],
                    },
                    spans: vec![MemorySpan {
                        pages: page_slabs.clone(),
                        row: Some(row_slabs.clone()),
                        sums: Arc::new(RecordSums {
                            pages: Vec::new(),
                            row: None,
                        }),
                        packed: Some(packed_mem.clone()),
                        slab_bytes,
                    }],
                    layout: Arc::new(crate::Layout {
                        page_tokens: 16,
                        page_record_bytes: 4096 * u64::from(num_ranks),
                        row_record_bytes: 4096 * u64::from(num_ranks),
                        ranks: Vec::new(),
                    }),
                    keys: Vec::new(),
                    releases: Releases::default(),
                };

                // Verify packed_offer_for matches linear reference.
                let start = first_page_base + u64::from(rec_first);
                let end = start + u64::from(rec_pages);
                let mut expected_units: Vec<PackedUnit> = mem_pages
                    .iter()
                    .filter(|(u, _)| u.logical_index >= start && u.logical_index < end)
                    .map(|(u, _)| u.clone())
                    .collect();
                if rec_row {
                    expected_units.extend(mem_row.iter().map(|(u, _)| u.clone()));
                }
                let got_offer = pin.packed_offer_for(0).unwrap();
                assert_eq!(got_offer.first_page, start);
                assert_eq!(got_offer.units, expected_units);

                // Verify read_packed matches linear byte-by-byte reference (both contiguous & gapped).
                let mut expected_bytes = Vec::new();
                for (u, off) in &mem_pages {
                    if u.logical_index >= start && u.logical_index < end {
                        expected_bytes.extend_from_slice(
                            &backing_pages[*off..*off + u.stored_length as usize],
                        );
                    }
                }
                if rec_row {
                    for (u, off) in &mem_row {
                        expected_bytes
                            .extend_from_slice(&backing_row[*off..*off + u.stored_length as usize]);
                    }
                }
                let window = HostWindow {
                    record: 0,
                    first_page: rec_first,
                    page_count: rec_pages,
                    row: rec_row,
                };
                let mut dst = vec![0xEEu8; expected_bytes.len() + 32];
                let n = pin.read_packed(&window, &mut dst).unwrap();
                assert_eq!(n, expected_bytes.len());
                assert_eq!(&dst[..n], expected_bytes.as_slice());

                // Undersized destination must return Err without panicking.
                if !expected_bytes.is_empty() {
                    let mut short = vec![0u8; expected_bytes.len() - 1];
                    assert!(pin.read_packed(&window, &mut short).is_err());
                }
            }

            // Also verify FilePin::read_packed for non-gapped contiguous layout.
            if !gapped {
                let dir =
                    std::env::temp_dir().join(format!("flare-pins-oracle-{}", std::process::id()));
                let _ = std::fs::remove_dir_all(&dir);
                std::fs::create_dir_all(&dir).unwrap();
                let rank_sizes = vec![
                    crate::record::RankSizes {
                        planes: vec![4096],
                        row_bytes: 4096,
                    };
                    num_ranks as usize
                ];
                let packed_layout = PackedLayout::new(
                    PackedOffer {
                        first_page: first_page_base,
                        units: file_units,
                    },
                    &rank_sizes,
                    first_page_base,
                    pages,
                )
                .unwrap();
                let geom: Vec<_> = (0..num_ranks)
                    .map(|_| crate::testing::geometry(16, &[("k", 4096)], 4096))
                    .collect();
                let mut header = Header::new(
                    &geom,
                    [1; 32],
                    [2; 16],
                    key(16 * (first_page_base + u64::from(pages)), 2),
                    Some(key(16 * first_page_base, 1)),
                    [3; 16],
                    pages,
                    std::time::SystemTime::now(),
                )
                .unwrap();
                header.packed = Some(Arc::new(packed_layout));
                let file_path = dir.join("packed.ckpt");
                let mut file_buf = vec![0u8; header.page_segment as usize + byte_off + row_off];
                file_buf[header.page_segment as usize..header.page_segment as usize + byte_off]
                    .copy_from_slice(&backing_pages[..byte_off]);
                file_buf[header.page_segment as usize + byte_off..]
                    .copy_from_slice(&backing_row[..row_off]);
                std::fs::write(&file_path, &file_buf).unwrap();

                let mut fpin = FilePin {
                    chain: HostChain {
                        total_pages: u64::from(pages),
                        row: true,
                        records: vec![HostRecord {
                            key: header.key,
                            first_page: 0,
                            pages,
                            row: true,
                        }],
                    },
                    spans: vec![FileSpan::new(file_path, header)],
                    page_bytes: 4096 * u64::from(num_ranks),
                    row_bytes: 4096 * u64::from(num_ranks),
                    keys: Vec::new(),
                    releases: Releases::default(),
                };
                // Multi-window sequential read + row-only tail + out-of-bounds rejection.
                let mut assembled = Vec::new();
                for w in 0..(pages / 6) {
                    let mut out = vec![0u8; byte_off + row_off];
                    let n = fpin
                        .read_packed(
                            &HostWindow {
                                record: 0,
                                first_page: w * 6,
                                page_count: 6,
                                row: false,
                            },
                            &mut out,
                        )
                        .unwrap();
                    assembled.extend_from_slice(&out[..n]);
                }
                // Row-only tail closes the file descriptor.
                let mut row_buf = vec![0u8; row_off];
                let rn = fpin
                    .read_packed(
                        &HostWindow {
                            record: 0,
                            first_page: pages,
                            page_count: 0,
                            row: true,
                        },
                        &mut row_buf,
                    )
                    .unwrap();
                assert_eq!(rn, row_off);
                assert_eq!(&row_buf[..rn], &backing_row[..row_off]);
                assert_eq!(assembled.as_slice(), &backing_pages[..byte_off]);
                assert!(fpin.spans[0].open.is_none());
                // Out-of-bounds window and tiny buffer must return Err.
                assert!(
                    fpin.read_packed(
                        &HostWindow {
                            record: 0,
                            first_page: pages,
                            page_count: 1,
                            row: false,
                        },
                        &mut row_buf,
                    )
                    .is_err()
                );
                assert!(
                    fpin.read_packed(
                        &HostWindow {
                            record: 0,
                            first_page: 0,
                            page_count: 1,
                            row: false,
                        },
                        &mut [0u8; 4],
                    )
                    .is_err()
                );
                std::fs::remove_dir_all(&dir).unwrap();
            }
        }
    }

    #[test]
    fn copy_packed_units_rejects_offset_overflow() {
        use crate::shared::wire::{
            PackedUnit,
            packed_unit::{Kind, Representation},
        };

        let unit = |stored_length: u64| PackedUnit {
            kind: Kind::Page as i32,
            logical_index: 0,
            stored_rank: 0,
            replicas: Vec::new(),
            representation: Representation::Literal as i32,
            profile: Vec::new(),
            original_length: 4096,
            stored_length,
            stored_crc: 0,
            original_crc: 0,
            raw_xxh3: 1,
        };
        let units = [(unit(64), usize::MAX - 32), (unit(32), 0)];
        let mut dst = vec![0u8; 128];
        let mut written = 0usize;
        let err = copy_packed_units(&[], 4096, &units, &mut dst, &mut written).unwrap_err();
        assert!(
            err.to_string().contains("offset overflow"),
            "unexpected error: {err}"
        );
        assert_eq!(written, 0);
    }

    #[test]
    fn file_pin_read_packed_compacted_and_deduplicated_directory() {
        use crate::shared::{
            packed::Layout as PackedLayout,
            wire::{
                PackedOffer, PackedUnit,
                packed_unit::{Kind, Representation},
            },
        };

        // Exercises a compacted, multi-rank deduplicated packed file directory (matching
        // `dedup_and_compact_slabs` / `take_direct` output): mixed `Packet` and `Literal`
        // units, non-uniform per-page physical byte lengths, deduplicated `replicas` across
        // 4 ranks, and multi-window + tail + row-only reads.
        let num_ranks = 4u32;
        let first_page_base = 7u64;
        let pages = 12u32;
        let profile = vec![0x5Au8; 32];
        let mut units = Vec::new();
        let mut page_payloads: Vec<Vec<u8>> = Vec::with_capacity(pages as usize);
        let mut seed = 0x11u8;

        for p in 0..pages {
            let mut page_bytes = Vec::new();
            if p % 3 == 0 {
                // Fully deduplicated across all 4 ranks into 1 stored unit (`replicas = [1, 2, 3]`).
                let len = 192 + (p as usize) * 19;
                let data: Vec<u8> = (0..len)
                    .map(|i| seed.wrapping_add((i * 13 + p as usize) as u8))
                    .collect();
                seed = seed.wrapping_add(29);
                page_bytes.extend_from_slice(&data);
                units.push(PackedUnit {
                    kind: Kind::Page as i32,
                    logical_index: first_page_base + u64::from(p),
                    stored_rank: 0,
                    replicas: vec![1, 2, 3],
                    representation: Representation::Packet as i32,
                    profile: profile.clone(),
                    original_length: 4096,
                    stored_length: len as u64,
                    stored_crc: 10 + p,
                    original_crc: 20 + p,
                    raw_xxh3: 0,
                });
            } else if p % 3 == 1 {
                // Paired deduplication: rank 0 covers [2] (Packet), rank 1 covers [3] (Literal).
                let len0 = 311 + (p as usize) * 7;
                let data0: Vec<u8> = (0..len0)
                    .map(|i| seed.wrapping_add((i * 7 + 3) as u8))
                    .collect();
                seed = seed.wrapping_add(17);
                page_bytes.extend_from_slice(&data0);
                units.push(PackedUnit {
                    kind: Kind::Page as i32,
                    logical_index: first_page_base + u64::from(p),
                    stored_rank: 0,
                    replicas: vec![2],
                    representation: Representation::Packet as i32,
                    profile: profile.clone(),
                    original_length: 4096,
                    stored_length: len0 as u64,
                    stored_crc: 30 + p,
                    original_crc: 40 + p,
                    raw_xxh3: 0,
                });
                let data1: Vec<u8> = (0..4096)
                    .map(|i| seed.wrapping_add((i * 5 + p as usize) as u8))
                    .collect();
                seed = seed.wrapping_add(23);
                page_bytes.extend_from_slice(&data1);
                units.push(PackedUnit {
                    kind: Kind::Page as i32,
                    logical_index: first_page_base + u64::from(p),
                    stored_rank: 1,
                    replicas: vec![3],
                    representation: Representation::Literal as i32,
                    profile: Vec::new(),
                    original_length: 4096,
                    stored_length: 4096,
                    stored_crc: 0,
                    original_crc: 0,
                    raw_xxh3: 0xDEAD_BEEF_0000 + u64::from(p),
                });
            } else {
                // Distinct per-rank variable-length packets.
                for r in 0..num_ranks {
                    let len = 100 + (p as usize) * 11 + (r as usize) * 37;
                    let data: Vec<u8> = (0..len)
                        .map(|i| seed.wrapping_add((i * 3 + r as usize * 17) as u8))
                        .collect();
                    seed = seed.wrapping_add(11);
                    page_bytes.extend_from_slice(&data);
                    units.push(PackedUnit {
                        kind: Kind::Page as i32,
                        logical_index: first_page_base + u64::from(p),
                        stored_rank: r,
                        replicas: Vec::new(),
                        representation: Representation::Packet as i32,
                        profile: profile.clone(),
                        original_length: 4096,
                        stored_length: len as u64,
                        stored_crc: 100 + p * 4 + r,
                        original_crc: 200 + p * 4 + r,
                        raw_xxh3: 0,
                    });
                }
            }
            page_payloads.push(page_bytes);
        }

        // Deduplicated row units: rank 0 covers [1, 3], rank 2 is distinct.
        let row0: Vec<u8> = (0..537).map(|i| (i * 19 + 5) as u8).collect();
        let row2: Vec<u8> = (0..289).map(|i| (i * 23 + 9) as u8).collect();
        let mut row_payload = Vec::new();
        row_payload.extend_from_slice(&row0);
        row_payload.extend_from_slice(&row2);
        units.push(PackedUnit {
            kind: Kind::Row as i32,
            logical_index: 0,
            stored_rank: 0,
            replicas: vec![1, 3],
            representation: Representation::Packet as i32,
            profile: profile.clone(),
            original_length: 4096,
            stored_length: row0.len() as u64,
            stored_crc: 701,
            original_crc: 702,
            raw_xxh3: 0,
        });
        units.push(PackedUnit {
            kind: Kind::Row as i32,
            logical_index: 0,
            stored_rank: 2,
            replicas: Vec::new(),
            representation: Representation::Packet as i32,
            profile,
            original_length: 4096,
            stored_length: row2.len() as u64,
            stored_crc: 703,
            original_crc: 704,
            raw_xxh3: 0,
        });

        let rank_sizes = vec![
            crate::record::RankSizes {
                planes: vec![4096],
                row_bytes: 4096,
            };
            num_ranks as usize
        ];
        let packed_layout = PackedLayout::new(
            PackedOffer {
                first_page: first_page_base,
                units,
            },
            &rank_sizes,
            first_page_base,
            pages,
        )
        .unwrap();
        let geom: Vec<_> = (0..num_ranks)
            .map(|_| crate::testing::geometry(16, &[("k", 4096)], 4096))
            .collect();
        let mut header = Header::new(
            &geom,
            [1; 32],
            [2; 16],
            key(16 * (first_page_base + u64::from(pages)), 42),
            Some(key(16 * first_page_base, 41)),
            [3; 16],
            pages,
            std::time::SystemTime::now(),
        )
        .unwrap();
        header.packed = Some(Arc::new(packed_layout));

        let all_pages_bytes: Vec<u8> = page_payloads.iter().flatten().copied().collect();
        let dir =
            std::env::temp_dir().join(format!("flare-pins-compacted-file-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file_path = dir.join("compacted.ckpt");
        let seg = header.page_segment as usize;
        let mut file_buf = vec![0u8; seg + all_pages_bytes.len() + row_payload.len()];
        file_buf[seg..seg + all_pages_bytes.len()].copy_from_slice(&all_pages_bytes);
        file_buf[seg + all_pages_bytes.len()..].copy_from_slice(&row_payload);
        std::fs::write(&file_path, &file_buf).unwrap();

        let mut fpin = FilePin {
            chain: HostChain {
                total_pages: u64::from(pages),
                row: true,
                records: vec![HostRecord {
                    key: header.key,
                    first_page: 0,
                    pages,
                    row: true,
                }],
            },
            spans: vec![FileSpan::new(file_path, header)],
            page_bytes: 4096 * u64::from(num_ranks),
            row_bytes: 4096 * u64::from(num_ranks),
            keys: Vec::new(),
            releases: Releases::default(),
        };

        // Read irregular multi-page windows, combined tail+row, and standalone row-only reads.
        for &(first, count, want_row) in &[
            (0u32, 1u32, false),
            (1, 3, false),
            (4, 5, false),
            (9, 3, true),
            (pages, 0, true),
            (2, 4, false),
        ] {
            let mut expected = Vec::new();
            for p in first..first + count {
                expected.extend_from_slice(&page_payloads[p as usize]);
            }
            if want_row {
                expected.extend_from_slice(&row_payload);
            }
            let mut dst = vec![0xCCu8; expected.len() + 16];
            let n = fpin
                .read_packed(
                    &HostWindow {
                        record: 0,
                        first_page: first,
                        page_count: count,
                        row: want_row,
                    },
                    &mut dst,
                )
                .unwrap();
            assert_eq!(n, expected.len());
            assert_eq!(&dst[..n], expected.as_slice());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    #[ignore = "CPU release microbenchmark for pool::pins A/B"]
    fn bench_pool_pins_packed_and_raw_ab() {
        use crate::shared::{
            packed::Layout as PackedLayout,
            wire::{
                PackedOffer, PackedUnit,
                packed_unit::{Kind, Representation},
            },
        };
        use std::hint::black_box;
        use std::time::Instant;

        let num_ranks = 4u32;
        let pages = 1024u32;
        let unit_stored_len = 256u64;
        let slab_bytes = 4096usize;
        let page_orig = 4096u64;
        let row_orig = 4096u64;
        let profile = vec![0x42u8; 32];

        // Build a 1,024-page + row packed directory (4,100 units, 4 ranks).
        let mut units = Vec::with_capacity((pages as usize + 1) * num_ranks as usize);
        let mut mem_pages = Vec::with_capacity(pages as usize * num_ranks as usize);
        let mut byte_off = 0usize;
        for p in 0..u64::from(pages) {
            for r in 0..num_ranks {
                let u = PackedUnit {
                    kind: Kind::Page as i32,
                    logical_index: p,
                    stored_rank: r,
                    replicas: Vec::new(),
                    representation: Representation::Packet as i32,
                    profile: profile.clone(),
                    original_length: page_orig,
                    stored_length: unit_stored_len,
                    stored_crc: 0x1111_2222,
                    original_crc: 0x3333_4444,
                    raw_xxh3: 0,
                };
                mem_pages.push((u.clone(), byte_off));
                units.push(u);
                byte_off += unit_stored_len as usize;
            }
        }
        let mut mem_row = Vec::with_capacity(num_ranks as usize);
        let mut row_off = 0usize;
        for r in 0..num_ranks {
            let u = PackedUnit {
                kind: Kind::Row as i32,
                logical_index: 0,
                stored_rank: r,
                replicas: Vec::new(),
                representation: Representation::Packet as i32,
                profile: profile.clone(),
                original_length: row_orig,
                stored_length: unit_stored_len,
                stored_crc: 0x5555_6666,
                original_crc: 0x7777_8888,
                raw_xxh3: 0,
            };
            mem_row.push((u.clone(), row_off));
            units.push(u);
            row_off += unit_stored_len as usize;
        }

        let total_page_bytes = byte_off;
        let slab_count = total_page_bytes.div_ceil(slab_bytes);
        let backing_pages: Vec<u8> = (0..slab_count * slab_bytes)
            .map(|i| (i.wrapping_mul(31) ^ (i >> 7)) as u8)
            .collect();
        let page_slabs: Vec<usize> = (0..slab_count)
            .map(|s| backing_pages.as_ptr() as usize + s * slab_bytes)
            .collect();
        let backing_row: Vec<u8> = (0..slab_bytes)
            .map(|i| (i.wrapping_mul(17)) as u8)
            .collect();
        let row_slabs = vec![backing_row.as_ptr() as usize];

        let packed_mem = Arc::new(crate::memory::PackedMemory {
            first_page: 0,
            page_count: pages as usize,
            pages: mem_pages,
            row: Some(mem_row),
        });
        let dummy_layout = Arc::new(crate::Layout {
            page_tokens: 16,
            page_record_bytes: page_orig * u64::from(num_ranks),
            row_record_bytes: row_orig * u64::from(num_ranks),
            ranks: (0..num_ranks)
                .map(|r| crate::geometry::RankLayout {
                    page_offset: u64::from(r) * page_orig,
                    plane_offsets: vec![0],
                    plane_bytes: vec![page_orig],
                    row_bytes: row_orig,
                    row_offset: u64::from(r) * row_orig,
                })
                .collect(),
        });
        let mut mem_pin = MemoryPin {
            chain: HostChain {
                total_pages: 64,
                row: true,
                records: vec![HostRecord {
                    key: key(16 * u64::from(pages), 1),
                    first_page: pages - 64,
                    pages: 64,
                    row: true,
                }],
            },
            spans: vec![MemorySpan {
                pages: page_slabs,
                row: Some(row_slabs),
                sums: Arc::new(RecordSums {
                    pages: Vec::new(),
                    row: None,
                }),
                packed: Some(packed_mem),
                slab_bytes,
            }],
            layout: dummy_layout,
            keys: Vec::new(),
            releases: Releases::default(),
        };

        // 1. MemoryPin::packed_offer_for (tail 64 pages of 1,024-page packed record)
        let mut chk_offer = 0usize;
        let t0 = Instant::now();
        for _ in 0..2_000 {
            let offer = black_box(&mem_pin).packed_offer_for(0).unwrap();
            chk_offer = chk_offer.wrapping_add(offer.units.len() + offer.first_page as usize);
        }
        let mem_offer_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // 2. MemoryPin::read_packed (64 windows of 16 pages across full 1,024 pages + row, x20)
        let win_bytes = 16 * num_ranks as usize * unit_stored_len as usize;
        let mut dst = vec![0u8; win_bytes + row_off];
        let mut chk_mem_read = 0u64;
        let t1 = Instant::now();
        for _ in 0..20 {
            for w in 0..(pages / 16) {
                let is_last = w + 1 == pages / 16;
                let window = HostWindow {
                    record: 0,
                    first_page: w * 16,
                    page_count: 16,
                    row: is_last,
                };
                let n = mem_pin.read_packed(black_box(&window), &mut dst).unwrap();
                chk_mem_read =
                    chk_mem_read.wrapping_add(n as u64 + u64::from(dst[0]) + u64::from(dst[n - 1]));
            }
        }
        let mem_read_ms = t1.elapsed().as_secs_f64() * 1000.0;

        // 3. FilePin::read_packed (4,100-unit packed file, 64 windows of 16 pages, x5)
        let base_dir =
            std::env::temp_dir().join(format!("flare-pins-bench-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base_dir);
        std::fs::create_dir_all(&base_dir).unwrap();
        let rank_sizes = vec![
            crate::record::RankSizes {
                planes: vec![page_orig],
                row_bytes: row_orig,
            };
            num_ranks as usize
        ];
        let packed_layout = PackedLayout::new(
            PackedOffer {
                first_page: 0,
                units,
            },
            &rank_sizes,
            0,
            pages,
        )
        .unwrap();
        let geom: Vec<_> = (0..num_ranks)
            .map(|_| crate::testing::geometry(16, &[("k", page_orig)], row_orig))
            .collect();
        let mut header = Header::new(
            &geom,
            [1; 32],
            [2; 16],
            key(16 * u64::from(pages), 9),
            None,
            [3; 16],
            pages,
            std::time::SystemTime::now(),
        )
        .unwrap();
        header.packed = Some(Arc::new(packed_layout));
        let packed_path = base_dir.join("packed.ckpt");
        let file_len = header.page_segment as usize + total_page_bytes + row_off;
        let mut file_bytes = vec![0u8; file_len];
        file_bytes[header.page_segment as usize..header.page_segment as usize + total_page_bytes]
            .copy_from_slice(&backing_pages[..total_page_bytes]);
        file_bytes[header.page_segment as usize + total_page_bytes..file_len]
            .copy_from_slice(&backing_row[..row_off]);
        std::fs::write(&packed_path, &file_bytes).unwrap();

        let mut file_pin = FilePin {
            chain: HostChain {
                total_pages: u64::from(pages),
                row: true,
                records: vec![HostRecord {
                    key: header.key,
                    first_page: 0,
                    pages,
                    row: true,
                }],
            },
            spans: vec![FileSpan::new(packed_path, header)],
            page_bytes: page_orig * u64::from(num_ranks),
            row_bytes: row_orig * u64::from(num_ranks),
            keys: Vec::new(),
            releases: Releases::default(),
        };
        let mut chk_file_packed = 0u64;
        let t2 = Instant::now();
        for _ in 0..5 {
            for w in 0..(pages / 16) {
                let is_last = w + 1 == pages / 16;
                let window = HostWindow {
                    record: 0,
                    first_page: w * 16,
                    page_count: 16,
                    row: is_last,
                };
                let n = file_pin.read_packed(black_box(&window), &mut dst).unwrap();
                chk_file_packed = chk_file_packed
                    .wrapping_add(n as u64 + u64::from(dst[0]) + u64::from(dst[n - 1]));
            }
        }
        let file_packed_ms = t2.elapsed().as_secs_f64() * 1000.0;

        // 4. FilePin::read raw (4 ranks x 80 planes, 64 pages in 4-page windows x 50)
        let raw_pages = 64u32;
        let raw_geom: Vec<_> = (0..num_ranks)
            .map(|_| {
                let planes: Vec<(&str, u64)> = (0..80).map(|_| ("k", 4096)).collect();
                crate::testing::geometry(16, &planes, 4096)
            })
            .collect();
        let raw_page_bytes = 80 * 4096 * u64::from(num_ranks);
        let raw_row_bytes = 4096 * u64::from(num_ranks);
        let mut raw_header = Header::new(
            &raw_geom,
            [1; 32],
            [2; 16],
            key(16 * u64::from(raw_pages), 7),
            None,
            [3; 16],
            raw_pages,
            std::time::SystemTime::now(),
        )
        .unwrap();
        raw_header.row_checksum = 0x9999_AAAA;
        let raw_path = base_dir.join("raw.ckpt");
        let mut raw_file = vec![0u8; raw_header.length_with_row() as usize];
        raw_file[..crate::record::HEADER_BYTES].copy_from_slice(&raw_header.encode().unwrap());
        std::fs::write(&raw_path, &raw_file).unwrap();
        let mut raw_pin = FilePin {
            chain: HostChain {
                total_pages: u64::from(raw_pages),
                row: true,
                records: vec![HostRecord {
                    key: raw_header.key,
                    first_page: 0,
                    pages: raw_pages,
                    row: true,
                }],
            },
            spans: vec![FileSpan::new(raw_path, raw_header)],
            page_bytes: raw_page_bytes,
            row_bytes: raw_row_bytes,
            keys: Vec::new(),
            releases: Releases::default(),
        };
        let mut raw_dst = vec![0u8; 4 * raw_page_bytes as usize + raw_row_bytes as usize];
        let mut chk_file_raw = 0u64;
        let t3 = Instant::now();
        for _ in 0..20 {
            for w in 0..(raw_pages / 4) {
                let is_last = w + 1 == raw_pages / 4;
                let window = HostWindow {
                    record: 0,
                    first_page: w * 4,
                    page_count: 4,
                    row: is_last,
                };
                let slice_len =
                    4 * raw_page_bytes as usize + if is_last { raw_row_bytes as usize } else { 0 };
                let sums = raw_pin
                    .read(black_box(&window), &mut raw_dst[..slice_len])
                    .unwrap();
                chk_file_raw =
                    chk_file_raw.wrapping_add(sums.pages.len() as u64 + sums.row.unwrap_or(0));
            }
        }
        let file_raw_ms = t3.elapsed().as_secs_f64() * 1000.0;
        let _ = std::fs::remove_dir_all(&base_dir);

        let expected_offer =
            2_000usize.wrapping_mul((64 * num_ranks + num_ranks + (pages - 64)) as usize);
        let mut one_pass_packed = 0u64;
        for w in 0..(pages / 16) {
            let is_last = w + 1 == pages / 16;
            let start = w as usize * win_bytes;
            let n = win_bytes + if is_last { row_off } else { 0 };
            let first_byte = backing_pages[start];
            let last_byte = if is_last {
                backing_row[row_off - 1]
            } else {
                backing_pages[start + win_bytes - 1]
            };
            one_pass_packed = one_pass_packed
                .wrapping_add(n as u64 + u64::from(first_byte) + u64::from(last_byte));
        }
        let expected_file_packed = one_pass_packed.wrapping_mul(5);
        let expected_mem_read = one_pass_packed.wrapping_mul(20);
        let expected_file_raw = 20u64.wrapping_mul(u64::from(raw_pages) + 0x9999_AAAAu64);
        assert_eq!(chk_offer, expected_offer);
        assert_eq!(chk_file_packed, expected_file_packed);
        assert_eq!(chk_mem_read, expected_mem_read);
        assert_eq!(chk_file_raw, expected_file_raw);

        eprintln!(
            "PINS_BENCH mem_offer_ms={mem_offer_ms:.3} mem_read_ms={mem_read_ms:.3} file_packed_ms={file_packed_ms:.3} file_raw_ms={file_raw_ms:.3} chk=({chk_offer},{chk_mem_read},{chk_file_packed},{chk_file_raw})"
        );
    }
}
