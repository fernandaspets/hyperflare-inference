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

    fn rollback_slot(&mut self, coalesced: bool, prev_len: usize) {
        if coalesced {
            self.uploads[self.used - 1].bytes.truncate(prev_len);
        } else {
            self.used -= 1;
        }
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
        for &value in values {
            buf.extend_from_slice(&value.to_le_bytes());
        }
        self.finish_slot(name, offset, coalesced, prev_len);
    }

    pub fn put_f32_slice(&mut self, name: &str, offset: usize, values: &[f32]) {
        let incoming = values.len().saturating_mul(size_of::<f32>());
        let (coalesced, prev_len) = self.begin_slot(name, offset, incoming);
        let buf = &mut self.uploads[self.used - 1].bytes;
        buf.reserve(incoming);
        for &value in values {
            buf.extend_from_slice(&value.to_le_bytes());
        }
        self.finish_slot(name, offset, coalesced, prev_len);
    }

    pub fn put_i64_slice(&mut self, name: &str, offset: usize, values: &[i64]) {
        let incoming = values.len().saturating_mul(size_of::<i64>());
        let (coalesced, prev_len) = self.begin_slot(name, offset, incoming);
        let buf = &mut self.uploads[self.used - 1].bytes;
        buf.reserve(incoming);
        for &value in values {
            buf.extend_from_slice(&value.to_le_bytes());
        }
        self.finish_slot(name, offset, coalesced, prev_len);
    }

    pub(crate) fn try_put_u32_as_i32(
        &mut self,
        name: &str,
        offset: usize,
        values: &[u32],
    ) -> Result<()> {
        let incoming = values.len().saturating_mul(size_of::<i32>());
        let (coalesced, prev_len) = self.begin_slot(name, offset, incoming);
        let result: Result<()> = (|| {
            let buf = &mut self.uploads[self.used - 1].bytes;
            buf.reserve(incoming);
            for &value in values {
                let narrowed = i32::try_from(value).map_err(|_| "input value exceeds int32")?;
                buf.extend_from_slice(&narrowed.to_le_bytes());
            }
            Ok(())
        })();
        if result.is_err() {
            self.rollback_slot(coalesced, prev_len);
        } else {
            self.finish_slot(name, offset, coalesced, prev_len);
        }
        result
    }

    pub(crate) fn put_u32_as_i64(&mut self, name: &str, offset: usize, values: &[u32]) {
        let incoming = values.len().saturating_mul(size_of::<i64>());
        let (coalesced, prev_len) = self.begin_slot(name, offset, incoming);
        let buf = &mut self.uploads[self.used - 1].bytes;
        buf.reserve(incoming);
        for &value in values {
            buf.extend_from_slice(&(value as i64).to_le_bytes());
        }
        self.finish_slot(name, offset, coalesced, prev_len);
    }

    pub(crate) fn try_put_i32_from_i64(
        &mut self,
        name: &str,
        offset: usize,
        values: &[i64],
        value_offset: i64,
    ) -> Result<()> {
        let incoming = values.len().saturating_mul(size_of::<i32>());
        let (coalesced, prev_len) = self.begin_slot(name, offset, incoming);
        let result: Result<()> = (|| {
            let buf = &mut self.uploads[self.used - 1].bytes;
            buf.reserve(incoming);
            for &value in values {
                let shifted = value
                    .checked_add(value_offset)
                    .ok_or("input value overflow")?;
                let narrowed = i32::try_from(shifted).map_err(|_| "input value exceeds int32")?;
                buf.extend_from_slice(&narrowed.to_le_bytes());
            }
            Ok(())
        })();
        if result.is_err() {
            self.rollback_slot(coalesced, prev_len);
        } else {
            self.finish_slot(name, offset, coalesced, prev_len);
        }
        result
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
        let incoming = values.len().saturating_mul(size_of::<i64>());
        let (coalesced, prev_len) = self.begin_slot(name, offset, incoming);
        let result: Result<()> = (|| {
            let buf = &mut self.uploads[self.used - 1].bytes;
            buf.reserve(incoming);
            for &value in values {
                let shifted = value
                    .checked_add(value_offset)
                    .ok_or("input value overflow")?;
                buf.extend_from_slice(&shifted.to_le_bytes());
            }
            Ok(())
        })();
        if result.is_err() {
            self.rollback_slot(coalesced, prev_len);
        } else {
            self.finish_slot(name, offset, coalesced, prev_len);
        }
        result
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
        for value in iter {
            buf.extend_from_slice(&value.to_le_bytes());
        }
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
        for value in iter {
            buf.extend_from_slice(&value.to_le_bytes());
        }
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
