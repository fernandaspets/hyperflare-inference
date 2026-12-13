/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Shared request-row validation and host staging for captured graph inputs.

use crate::{
    Result,
    execution::{GraphKind, LaneMask, OwnedUpload, Upload},
    model::{Admission, ModelConfig},
    scheduler::{LiveRequest, RequestScheduler, ScheduledStep},
};

pub struct InputStep<'a> {
    pub config: &'a ModelConfig,
    pub scheduler: &'a RequestScheduler,
    pub step: &'a ScheduledStep,
    pub graph_index: Option<usize>,
    pub admissions: &'a [Option<Admission>],
    pub slots: Vec<i32>,
    pub generations: Vec<i64>,
    pub lengths: Vec<i32>,
    pub samples: Vec<i32>,
}

/// Pack after the scheduler reserves every page referenced by the submission.
pub fn pack_inputs(
    inputs: &mut crate::model::Inputs,
    config: &ModelConfig,
    scheduler: &RequestScheduler,
    step: &ScheduledStep,
    admissions: &[Option<Admission>],
) -> Result<()> {
    inputs.pack_validated_step(config, scheduler, step, admissions, None, &[])
}

/// Pack inputs bound explicitly to `graph_index` in `manifest.graphs`.
///
/// Required whenever a manifest carries equal-shape wide and `narrow-*` graphs so input
/// staging and mask-cache invalidation always follow the selected graph's own contract.
pub fn pack_inputs_for_graph(
    inputs: &mut crate::model::Inputs,
    config: &ModelConfig,
    scheduler: &RequestScheduler,
    step: &ScheduledStep,
    admissions: &[Option<Admission>],
    graph_index: usize,
) -> Result<()> {
    pack_inputs_for_graph_with_packed_grammar(
        inputs,
        config,
        scheduler,
        step,
        admissions,
        graph_index,
        &[],
    )
}

/// Pack inputs bound explicitly to `graph_index` with optional per-position packed grammar rows.
pub fn pack_inputs_for_graph_with_packed_grammar(
    inputs: &mut crate::model::Inputs,
    config: &ModelConfig,
    scheduler: &RequestScheduler,
    step: &ScheduledStep,
    admissions: &[Option<Admission>],
    graph_index: usize,
    packed_grammar_rows: &[crate::model::PackedGrammarRow<'_>],
) -> Result<()> {
    inputs.pack_validated_step(
        config,
        scheduler,
        step,
        admissions,
        Some(graph_index),
        packed_grammar_rows,
    )
}

pub(crate) fn validate_step_samples(
    config: &ModelConfig,
    scheduler: &RequestScheduler,
    step: &ScheduledStep,
    admissions: &[Option<Admission>],
    samples: &mut Vec<i32>,
) -> Result<()> {
    step.validate_mixed()?;
    if let Some(mixed) = &step.mixed {
        if mixed.speculative != !config.speculative_widths.is_empty()
            || mixed.prefill_capacity > config.limits.prefill_chunk_size
        {
            return Err("mixed graph mode exceeds the loaded model configuration".into());
        }
    }
    if step.lanes.is_empty()
        || step.lanes.len() > step.batch_capacity
        || step.batch_capacity > config.limits.request_capacity()
    {
        return Err("invalid model lane count".into());
    }
    samples.clear();
    samples.resize(step.lanes.len(), 0);
    let mut seen = LaneMask::EMPTY;
    for (row, lane) in step.lanes.iter().enumerate() {
        let slot = lane.request.slot as usize;
        if slot >= config.limits.max_active
            || slot >= admissions.len()
            || seen.contains(slot)
        {
            return Err("model rows require unique physical slots".into());
        }
        seen.insert(slot);
        admissions[slot]
            .as_ref()
            .filter(|admission| admission.handle == lane.request)
            .ok_or("missing or stale native request admission")?;
        let live = scheduler.request(lane.request)?;
        if step.kind == GraphKind::Mixed
            && live.phase
                != if step.lane_kind(row).is_prefill() {
                    crate::scheduler::RequestPhase::Prefill
                } else {
                    crate::scheduler::RequestPhase::Decode
                }
        {
            return Err("mixed row phase does not match its request".into());
        }
        i32::try_from(lane.tokens).map_err(|_| "model row exceeds token capacity")?;
        samples[row] = i32::from(
            !step.lane_kind(row).is_prefill()
                || lane.start_position.checked_add(lane.tokens as u64)
                    == Some(live.prompt_tokens as u64),
        );
    }
    Ok(())
}

pub fn append_pages(
    staging: &mut UploadBatch,
    counts: &mut [(u64, usize)],
    name: &str,
    request: &LiveRequest,
    capacity: usize,
    pages: std::ops::Range<usize>,
) -> Result<()> {
    let slot = request.handle.slot as usize;
    let previous = counts[slot];
    let count = if previous.0 == request.handle.generation {
        previous.1
    } else {
        0
    };
    let available = pages
        .end
        .checked_sub(pages.start)
        .ok_or("invalid page-table window")?;
    if available > capacity || available < count {
        return Err("page table does not match its request capacity".into());
    }
    if available > count {
        if pages.end > request.pages().count() {
            return Err("page-table window exceeds reserved pages".into());
        }
        staging.i32(
            name,
            (slot * capacity + count) * 4,
            request
                .pages()
                .skip(pages.start + count)
                .take(available - count)
                .map(|page| page.0 as i32),
        );
        counts[slot] = (request.handle.generation, available);
    }
    Ok(())
}

/// Upper bound on coalescing a contiguous write onto a non-empty preceding upload so
/// adjacent `ActiveRow`, `PackedToken`, and `RequestRow` writes collapse into one copy
/// descriptor without merging large per-request buffers (such as 512+ KiB
/// `PromptHistogram` tables). A single standalone write — or one starting on a zero-length
/// prior slot — stays intact even when larger than this cap.
const MAX_COALESCED_UPLOAD_BYTES: usize = 256 * 1024;

/// Graph execution copies active staging bytes before submit returns.
#[derive(Default)]
pub struct UploadBatch {
    uploads: Vec<OwnedUpload>,
    used: usize,
}

impl UploadBatch {
    pub fn clear(&mut self) {
        self.used = 0;
    }

    #[cfg(test)]
    pub(crate) fn slot_capacity(&self, index: usize) -> usize {
        self.uploads[index].bytes.capacity()
    }

    /// Prepares the target byte vector for a write of `incoming_len` bytes at `(name, offset)`.
    ///
    /// When the immediately preceding upload targets the same buffer and ends exactly at
    /// `offset` with `prev.len() + incoming_len <= MAX_COALESCED_UPLOAD_BYTES` (checked),
    /// appends directly to that upload so contiguous `ActiveRow`, `PackedToken`, and adjacent
    /// `RequestRow` writes collapse into a single host-to-device copy descriptor. Returns
    /// `(coalesced, prev_len)` so fallible writers can roll back cleanly on error and
    /// `finish_slot` can split any write whose realized length overshot the cap.
    fn begin_slot(&mut self, name: &str, offset: usize, incoming_len: usize) -> (bool, usize) {
        if self.used > 0 {
            let prev = &self.uploads[self.used - 1];
            if prev.buffer == name
                && prev.offset.checked_add(prev.bytes.len()) == Some(offset)
                && prev
                    .bytes
                    .len()
                    .checked_add(incoming_len)
                    .is_some_and(|total| total <= MAX_COALESCED_UPLOAD_BYTES)
            {
                return (true, prev.bytes.len());
            }
        }
        if self.used == self.uploads.len() {
            self.uploads.push(OwnedUpload {
                buffer: String::new(),
                offset: 0,
                bytes: Vec::new(),
            });
        }
        let upload = &mut self.uploads[self.used];
        upload.buffer.clear();
        upload.buffer.push_str(name);
        upload.offset = offset;
        upload.bytes.clear();
        self.used += 1;
        (false, 0)
    }

    /// Finalizes a write begun with `begin_slot`, enforcing the non-empty-prefix coalesce
    /// ceiling in one place across all writers.
    ///
    /// If a coalesced write onto a non-empty slot (`prev_len > 0`) exceeded
    /// `MAX_COALESCED_UPLOAD_BYTES` (for example from an iterator that under-reported its
    /// `size_hint().1`), the newly written suffix is split out into the next upload slot at
    /// `(name, offset)` and any oversized capacity on `prev.bytes` is trimmed back to
    /// `MAX_COALESCED_UPLOAD_BYTES`. Like a standalone non-coalesced write, the split suffix
    /// itself stays intact as one upload even when larger than `MAX_COALESCED_UPLOAD_BYTES`.
    #[inline]
    fn finish_slot(&mut self, name: &str, offset: usize, coalesced: bool, prev_len: usize) {
        if !coalesced
            || prev_len == 0
            || self.uploads[self.used - 1].bytes.len() <= MAX_COALESCED_UPLOAD_BYTES
        {
            return;
        }
        self.split_overshot_slot(name, offset, prev_len);
    }

    #[cold]
    fn split_overshot_slot(&mut self, name: &str, offset: usize, prev_len: usize) {
        if self.used == self.uploads.len() {
            self.uploads.push(OwnedUpload {
                buffer: String::new(),
                offset: 0,
                bytes: Vec::new(),
            });
        }
        let prev_idx = self.used - 1;
        let (head, tail) = self.uploads.split_at_mut(self.used);
        let prev = &mut head[prev_idx];
        let next = &mut tail[0];
        next.buffer.clear();
        next.buffer.push_str(name);
        next.offset = offset;
        let tail_len = prev.bytes.len() - prev_len;
        if next.bytes.capacity() >= tail_len {
            next.bytes.clear();
            next.bytes.extend_from_slice(&prev.bytes[prev_len..]);
            prev.bytes.truncate(prev_len);
        } else {
            next.bytes = prev.bytes.split_off(prev_len);
        }
        if prev.bytes.capacity() > MAX_COALESCED_UPLOAD_BYTES {
            prev.bytes.shrink_to(MAX_COALESCED_UPLOAD_BYTES);
        }
        self.used += 1;
    }

    #[allow(dead_code)]
    pub fn put(&mut self, name: &str, offset: usize, bytes: impl Iterator<Item = u8>) {
        let incoming = bytes
            .size_hint()
            .1
            .unwrap_or(MAX_COALESCED_UPLOAD_BYTES.saturating_add(1));
        let (coalesced, prev_len) = self.begin_slot(name, offset, incoming);
        self.uploads[self.used - 1].bytes.extend(bytes);
        self.finish_slot(name, offset, coalesced, prev_len);
    }

    pub fn put_bytes(&mut self, name: &str, offset: usize, bytes: &[u8]) {
        let (coalesced, prev_len) = self.begin_slot(name, offset, bytes.len());
        self.uploads[self.used - 1].bytes.extend_from_slice(bytes);
        self.finish_slot(name, offset, coalesced, prev_len);
    }

    pub fn put_fill(&mut self, name: &str, offset: usize, byte: u8, len: usize) {
        let (coalesced, prev_len) = self.begin_slot(name, offset, len);
        // `begin_slot` already established `prev_len.checked_add(len)` on the coalesced path
        // and `prev_len == 0` on the fresh-slot path.
        let new_len = prev_len
            .checked_add(len)
            .expect("upload batch length overflow");
        self.uploads[self.used - 1].bytes.resize(new_len, byte);
        self.finish_slot(name, offset, coalesced, prev_len);
    }

    pub fn put_zeroed_mut(&mut self, name: &str, offset: usize, len: usize) -> &mut [u8] {
        let (coalesced, prev_len) = self.begin_slot(name, offset, len);
        let new_len = prev_len
            .checked_add(len)
            .expect("upload batch length overflow");
        self.uploads[self.used - 1].bytes.resize(new_len, 0);
        self.finish_slot(name, offset, coalesced, prev_len);
        &mut self.uploads[self.used - 1].bytes[prev_len..]
    }

    pub fn put_i32_slice(&mut self, name: &str, offset: usize, values: &[i32]) {
        let incoming = values.len().saturating_mul(size_of::<i32>());
        let (coalesced, prev_len) = self.begin_slot(name, offset, incoming);
        let buf = &mut self.uploads[self.used - 1].bytes;
        buf.reserve(incoming);
        buf.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        self.finish_slot(name, offset, coalesced, prev_len);
    }

    pub fn put_f32_slice(&mut self, name: &str, offset: usize, values: &[f32]) {
        let incoming = values.len().saturating_mul(size_of::<f32>());
        let (coalesced, prev_len) = self.begin_slot(name, offset, incoming);
        let buf = &mut self.uploads[self.used - 1].bytes;
        buf.reserve(incoming);
        buf.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        self.finish_slot(name, offset, coalesced, prev_len);
    }

    pub fn put_i64_slice(&mut self, name: &str, offset: usize, values: &[i64]) {
        let incoming = values.len().saturating_mul(size_of::<i64>());
        let (coalesced, prev_len) = self.begin_slot(name, offset, incoming);
        let buf = &mut self.uploads[self.used - 1].bytes;
        buf.reserve(incoming);
        buf.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        self.finish_slot(name, offset, coalesced, prev_len);
    }

    pub(crate) fn try_put_u32_as_i32(
        &mut self,
        name: &str,
        offset: usize,
        values: &[u32],
    ) -> Result<()> {
        // Every `u32` fits in `i32` iff bit 31 is clear across all elements.
        let or_all = values.iter().fold(0u32, |acc, &v| acc | v);
        if (or_all as i32) < 0 {
            return Err("input value exceeds int32".into());
        }
        let incoming = values.len().saturating_mul(size_of::<i32>());
        let (coalesced, prev_len) = self.begin_slot(name, offset, incoming);
        let buf = &mut self.uploads[self.used - 1].bytes;
        buf.reserve(incoming);
        buf.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        self.finish_slot(name, offset, coalesced, prev_len);
        Ok(())
    }

    pub(crate) fn put_u32_as_i64(&mut self, name: &str, offset: usize, values: &[u32]) {
        let incoming = values.len().saturating_mul(size_of::<i64>());
        let (coalesced, prev_len) = self.begin_slot(name, offset, incoming);
        let buf = &mut self.uploads[self.used - 1].bytes;
        buf.reserve(incoming);
        buf.extend(values.iter().flat_map(|&v| (v as i64).to_le_bytes()));
        self.finish_slot(name, offset, coalesced, prev_len);
    }

    pub(crate) fn try_put_i32_from_i64(
        &mut self,
        name: &str,
        offset: usize,
        values: &[i64],
        value_offset: i64,
    ) -> Result<()> {
        if value_offset == 0 {
            let diff = values
                .iter()
                .fold(0i64, |acc, &v| acc | (v ^ ((v as i32) as i64)));
            if diff != 0 {
                return Err("input value exceeds int32".into());
            }
            let incoming = values.len().saturating_mul(size_of::<i32>());
            let (coalesced, prev_len) = self.begin_slot(name, offset, incoming);
            let buf = &mut self.uploads[self.used - 1].bytes;
            buf.reserve(incoming);
            buf.extend(values.iter().flat_map(|&v| (v as i32).to_le_bytes()));
            self.finish_slot(name, offset, coalesced, prev_len);
            return Ok(());
        }
        for &value in values {
            let shifted = value
                .checked_add(value_offset)
                .ok_or("input value overflow")?;
            i32::try_from(shifted).map_err(|_| "input value exceeds int32")?;
        }
        let incoming = values.len().saturating_mul(size_of::<i32>());
        let (coalesced, prev_len) = self.begin_slot(name, offset, incoming);
        let buf = &mut self.uploads[self.used - 1].bytes;
        buf.reserve(incoming);
        buf.extend(
            values
                .iter()
                .flat_map(|&v| (v.wrapping_add(value_offset) as i32).to_le_bytes()),
        );
        self.finish_slot(name, offset, coalesced, prev_len);
        Ok(())
    }

    pub(crate) fn try_put_i64_offset(
        &mut self,
        name: &str,
        offset: usize,
        values: &[i64],
        value_offset: i64,
    ) -> Result<()> {
        if value_offset == 0 {
            self.put_i64_slice(name, offset, values);
            return Ok(());
        }
        for &value in values {
            value
                .checked_add(value_offset)
                .ok_or("input value overflow")?;
        }
        let incoming = values.len().saturating_mul(size_of::<i64>());
        let (coalesced, prev_len) = self.begin_slot(name, offset, incoming);
        let buf = &mut self.uploads[self.used - 1].bytes;
        buf.reserve(incoming);
        buf.extend(
            values
                .iter()
                .flat_map(|&v| v.wrapping_add(value_offset).to_le_bytes()),
        );
        self.finish_slot(name, offset, coalesced, prev_len);
        Ok(())
    }

    pub(crate) fn put_owned_slice(&mut self, templates: &[OwnedUpload]) {
        for template in templates {
            self.put_bytes(&template.buffer, template.offset, &template.bytes);
        }
    }

    pub(crate) fn snapshot_owned(&self) -> Vec<OwnedUpload> {
        self.uploads[..self.used]
            .iter()
            .map(|upload| OwnedUpload {
                buffer: upload.buffer.clone(),
                offset: upload.offset,
                bytes: upload.bytes.clone(),
            })
            .collect()
    }

    pub fn i32(&mut self, name: &str, offset: usize, values: impl IntoIterator<Item = i32>) {
        let iter = values.into_iter();
        let incoming = iter
            .size_hint()
            .1
            .map_or(MAX_COALESCED_UPLOAD_BYTES.saturating_add(1), |n| {
                n.saturating_mul(size_of::<i32>())
            });
        let (coalesced, prev_len) = self.begin_slot(name, offset, incoming);
        let buf = &mut self.uploads[self.used - 1].bytes;
        buf.reserve(iter.size_hint().0.saturating_mul(size_of::<i32>()));
        buf.extend(iter.flat_map(i32::to_le_bytes));
        self.finish_slot(name, offset, coalesced, prev_len);
    }

    #[allow(dead_code)]
    pub fn i64(&mut self, name: &str, offset: usize, values: impl IntoIterator<Item = i64>) {
        let iter = values.into_iter();
        let incoming = iter
            .size_hint()
            .1
            .map_or(MAX_COALESCED_UPLOAD_BYTES.saturating_add(1), |n| {
                n.saturating_mul(size_of::<i64>())
            });
        let (coalesced, prev_len) = self.begin_slot(name, offset, incoming);
        let buf = &mut self.uploads[self.used - 1].bytes;
        buf.reserve(iter.size_hint().0.saturating_mul(size_of::<i64>()));
        buf.extend(iter.flat_map(i64::to_le_bytes));
        self.finish_slot(name, offset, coalesced, prev_len);
    }

    pub fn uploads(&self) -> Vec<Upload<'_>> {
        self.uploads[..self.used]
            .iter()
            .map(|upload| Upload {
                buffer: &upload.buffer,
                offset: upload.offset,
                bytes: &upload.bytes,
            })
            .collect()
    }
}

#[cfg(test)]
mod bulk_writer_tests {
    use super::*;

    #[test]
    fn bulk_writers_preserve_bytes_and_error_isolation() {
        let mut batch = UploadBatch::default();
        batch.put_i32_slice("a", 0, &[1, -2, i32::MAX, i32::MIN]);
        batch.put_f32_slice("b", 0, &[0.0, -0.0, 1.5, f32::from_bits(0x7fc0_1234)]);
        batch.put_i64_slice("c", 0, &[0, -1, i64::MAX, i64::MIN]);
        batch.try_put_u32_as_i32("d", 0, &[0, 42, i32::MAX as u32]).unwrap();
        batch.put_u32_as_i64("e", 0, &[0, u32::MAX]);
        batch.try_put_i32_from_i64("f", 0, &[i32::MIN as i64, 0, i32::MAX as i64], 0).unwrap();
        batch.try_put_i32_from_i64("g", 0, &[-10, 10], 5).unwrap();
        batch.try_put_i64_offset("h", 0, &[-10, 10], 5).unwrap();
        let before_count = batch.uploads().len();

        // Errors must leave previous uploads untouched.
        assert!(batch.try_put_u32_as_i32("d", 12, &[1, (i32::MAX as u32) + 1]).is_err());
        assert_eq!(batch.uploads().len(), before_count);
        assert_eq!(batch.uploads()[3].bytes.len(), 12);

        let err = batch.try_put_i32_from_i64("f", 12, &[i64::MAX], 1).unwrap_err();
        assert!(err.to_string().contains("overflow"), "{err}");
        let err = batch.try_put_i32_from_i64("f", 12, &[i32::MAX as i64 + 1], 0).unwrap_err();
        assert!(err.to_string().contains("int32"), "{err}");
        let err = batch.try_put_i64_offset("h", 16, &[i64::MAX], 1).unwrap_err();
        assert!(err.to_string().contains("overflow"), "{err}");
        assert_eq!(batch.uploads().len(), before_count);
    }

    #[test]
    #[ignore = "microbenchmark; run with --release -- --ignored --nocapture"]
    fn bench_upload_batch_bulk_writers() {
        use std::hint::black_box;
        use std::time::Instant;

        let grammar_row: Vec<i32> = (0..32_320).map(|i| (i * 31) ^ 0x5555_5555).collect();
        let prompt_u32: Vec<u32> = (0..4_096).map(|i| (i * 17) % 129_280).collect();
        let pixels_4k: Vec<f32> = (0..9_216 * 588)
            .map(|i| ((i % 256) as f32) * (1.0 / 255.0) - 0.5)
            .collect();

        let mut warm = UploadBatch::default();
        // Legacy loop reference
        let legacy_i32 = |buf: &mut Vec<u8>, vals: &[i32]| {
            buf.clear();
            buf.reserve(vals.len() * 4);
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        };
        let legacy_u32_i32 = |buf: &mut Vec<u8>, vals: &[u32]| {
            buf.clear();
            buf.reserve(vals.len() * 4);
            for &v in vals {
                let n = i32::try_from(v).unwrap();
                buf.extend_from_slice(&n.to_le_bytes());
            }
        };
        let legacy_f32 = |buf: &mut Vec<u8>, vals: &[f32]| {
            buf.clear();
            buf.reserve(vals.len() * 4);
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        };

        let mut leg_buf = Vec::new();
        // Warmup
        for _ in 0..2 {
            legacy_i32(&mut leg_buf, &grammar_row);
            warm.clear();
            warm.put_i32_slice("packed_grammar_mask", 0, &grammar_row);
        }
        let rounds = 8;
        let iters_small = 500;
        let (mut g_b, mut g_n, mut p_b, mut p_n, mut v_b, mut v_n) = (0u128, 0, 0, 0, 0, 0);
        for r in 0..rounds {
            if r % 2 == 0 {
                let t = Instant::now();
                for _ in 0..iters_small {
                    legacy_i32(&mut leg_buf, black_box(&grammar_row));
                    black_box(&leg_buf);
                }
                g_b += t.elapsed().as_nanos();
                let t = Instant::now();
                for _ in 0..iters_small {
                    warm.clear();
                    warm.put_i32_slice("packed_grammar_mask", 0, black_box(&grammar_row));
                    black_box(warm.uploads());
                }
                g_n += t.elapsed().as_nanos();

                let t = Instant::now();
                for _ in 0..iters_small {
                    legacy_u32_i32(&mut leg_buf, black_box(&prompt_u32));
                    black_box(&leg_buf);
                }
                p_b += t.elapsed().as_nanos();
                let t = Instant::now();
                for _ in 0..iters_small {
                    warm.clear();
                    warm.try_put_u32_as_i32("tokens", 0, black_box(&prompt_u32)).unwrap();
                    black_box(warm.uploads());
                }
                p_n += t.elapsed().as_nanos();
            } else {
                let t = Instant::now();
                for _ in 0..iters_small {
                    warm.clear();
                    warm.put_i32_slice("packed_grammar_mask", 0, black_box(&grammar_row));
                    black_box(warm.uploads());
                }
                g_n += t.elapsed().as_nanos();
                let t = Instant::now();
                for _ in 0..iters_small {
                    legacy_i32(&mut leg_buf, black_box(&grammar_row));
                    black_box(&leg_buf);
                }
                g_b += t.elapsed().as_nanos();

                let t = Instant::now();
                for _ in 0..iters_small {
                    warm.clear();
                    warm.try_put_u32_as_i32("tokens", 0, black_box(&prompt_u32)).unwrap();
                    black_box(warm.uploads());
                }
                p_n += t.elapsed().as_nanos();
                let t = Instant::now();
                for _ in 0..iters_small {
                    legacy_u32_i32(&mut leg_buf, black_box(&prompt_u32));
                    black_box(&leg_buf);
                }
                p_b += t.elapsed().as_nanos();
            }
        }
        // 4K vision pixel upload warm
        let mut warm_v = UploadBatch::default();
        let mut leg_v = Vec::new();
        for _ in 0..2 {
            legacy_f32(&mut leg_v, &pixels_4k);
            warm_v.clear();
            warm_v.put_f32_slice("vision_pixel_values", 0, &pixels_4k);
        }
        for r in 0..rounds {
            if r % 2 == 0 {
                let t = Instant::now();
                legacy_f32(&mut leg_v, black_box(&pixels_4k));
                black_box(&leg_v);
                v_b += t.elapsed().as_nanos();
                let t = Instant::now();
                warm_v.clear();
                warm_v.put_f32_slice("vision_pixel_values", 0, black_box(&pixels_4k));
                black_box(warm_v.uploads());
                v_n += t.elapsed().as_nanos();
            } else {
                let t = Instant::now();
                warm_v.clear();
                warm_v.put_f32_slice("vision_pixel_values", 0, black_box(&pixels_4k));
                black_box(warm_v.uploads());
                v_n += t.elapsed().as_nanos();
                let t = Instant::now();
                legacy_f32(&mut leg_v, black_box(&pixels_4k));
                black_box(&leg_v);
                v_b += t.elapsed().as_nanos();
            }
        }
        let denom = (rounds * iters_small) as f64 * 1e3;
        eprintln!(
            "BENCH upload_put_i32_32320 (126 KiB): base={:.2} us new={:.2} us speedup={:.2}x",
            g_b as f64 / denom,
            g_n as f64 / denom,
            g_b as f64 / g_n as f64
        );
        eprintln!(
            "BENCH upload_try_u32_as_i32_4096 (16 KiB): base={:.2} us new={:.2} us speedup={:.2}x",
            p_b as f64 / denom,
            p_n as f64 / denom,
            p_b as f64 / p_n as f64
        );
        eprintln!(
            "BENCH upload_put_f32_4k (20.7 MiB): base={:.3} ms new={:.3} ms speedup={:.2}x",
            v_b as f64 / rounds as f64 / 1e6,
            v_n as f64 / rounds as f64 / 1e6,
            v_b as f64 / v_n as f64
        );
    }
}
