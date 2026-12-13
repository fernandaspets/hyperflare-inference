/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Reusable rendered-prompt prefix handles for incremental multi-turn tokenization.

use serde_json::Value as Json;
use std::ops::Range;

/// Cached rendered prompt prefix enabling delta-only tokenization on chained turns.
#[derive(Clone, Debug)]
pub struct RenderedPrefix {
    pub(super) kind: PrefixKind,
}

#[derive(Clone, Debug)]
pub(super) struct TextCut {
    pub byte_end: usize,
    pub token_end: usize,
    pub last_token_id: u32,
    pub last_token_span: (usize, usize),
    pub after_closing_token: bool,
}

#[derive(Clone, Debug)]
pub(super) enum PrefixKind {
    JinjaText {
        text: String,
        token_ids: Vec<u32>,
        ordinary: Vec<Range<usize>>,
        cuts: Vec<TextCut>,
        /// Sorted `(byte_pos, Option<token_end>)` for every template mark in `text`.
        mark_ends: Vec<(usize, Option<usize>)>,
        has_images: bool,
    },
    JinjaSegments {
        text: String,
        token_ids: Vec<u32>,
        /// Per-segment `(byte_end, token_end, allow_special)`.
        segments: Vec<(usize, usize, bool)>,
        mark_ends: Vec<(usize, Option<usize>)>,
    },
    Deepseek {
        text: String,
        token_ids: Vec<u32>,
        /// Per-special-token `(byte_start, byte_end, token_end_after_special, is_image)`.
        special_cuts: Vec<(usize, usize, usize, bool)>,
        mark_ends: Vec<(usize, Option<usize>)>,
    },
    Tml {
        preamble_key: String,
        messages: Vec<Json>,
        /// Cumulative `(text_byte_end, token_end, image_count, boundary_count)` after each message.
        message_ends: Vec<(usize, usize, usize, usize)>,
        /// `(message_index, call_id, tool_name)` bindings accumulated while rendering.
        call_bindings: Vec<(usize, String, String)>,
        text: String,
        token_ids: Vec<u32>,
        boundaries: Vec<usize>,
        image_sources: Vec<String>,
        first_turn: usize,
    },
}

impl RenderedPrefix {
    /// Approximate heap bytes retained by this prefix handle.
    pub fn estimated_bytes(&self) -> usize {
        let base = std::mem::size_of::<Self>();
        match &self.kind {
            PrefixKind::JinjaText {
                text,
                token_ids,
                ordinary,
                cuts,
                mark_ends,
                ..
            } => {
                base + text.len()
                    + token_ids.len() * std::mem::size_of::<u32>()
                    + ordinary.len() * std::mem::size_of::<Range<usize>>()
                    + cuts.len() * std::mem::size_of::<TextCut>()
                    + mark_ends.len() * std::mem::size_of::<(usize, Option<usize>)>()
            }
            PrefixKind::JinjaSegments {
                text,
                token_ids,
                segments,
                mark_ends,
            } => {
                base + text.len()
                    + token_ids.len() * std::mem::size_of::<u32>()
                    + segments.len() * std::mem::size_of::<(usize, usize, bool)>()
                    + mark_ends.len() * std::mem::size_of::<(usize, Option<usize>)>()
            }
            PrefixKind::Deepseek {
                text,
                token_ids,
                special_cuts,
                mark_ends,
            } => {
                base + text.len()
                    + token_ids.len() * std::mem::size_of::<u32>()
                    + special_cuts.len() * std::mem::size_of::<(usize, usize, usize, bool)>()
                    + mark_ends.len() * std::mem::size_of::<(usize, Option<usize>)>()
            }
            PrefixKind::Tml {
                preamble_key,
                messages,
                message_ends,
                call_bindings,
                text,
                token_ids,
                boundaries,
                image_sources,
                ..
            } => {
                let messages_bytes: usize = messages.iter().map(estimate_json_bytes).sum();
                let bindings_bytes: usize = call_bindings
                    .iter()
                    .map(|(_, id, name)| {
                        std::mem::size_of::<(usize, String, String)>() + id.len() + name.len()
                    })
                    .sum();
                let image_bytes: usize = image_sources
                    .iter()
                    .map(|s| std::mem::size_of::<String>() + s.len())
                    .sum();
                base + preamble_key.len()
                    + messages_bytes
                    + message_ends.len() * std::mem::size_of::<(usize, usize, usize, usize)>()
                    + bindings_bytes
                    + text.len()
                    + token_ids.len() * std::mem::size_of::<u32>()
                    + boundaries.len() * std::mem::size_of::<usize>()
                    + image_bytes
            }
        }
    }
}

pub(super) fn estimate_json_bytes(value: &Json) -> usize {
    match value {
        Json::Null | Json::Bool(_) => 8,
        Json::Number(_) => 16,
        Json::String(s) => std::mem::size_of::<String>() + s.len(),
        Json::Array(items) => {
            std::mem::size_of::<Vec<Json>>() + items.iter().map(estimate_json_bytes).sum::<usize>()
        }
        Json::Object(map) => {
            std::mem::size_of::<serde_json::Map<String, Json>>()
                + map
                    .iter()
                    .map(|(k, v)| std::mem::size_of::<String>() + k.len() + estimate_json_bytes(v))
                    .sum::<usize>()
        }
    }
}

/// Computes `(byte, Option<token_end>)` for every byte mark in `bytes`, including
/// marks at `text_len` that can become interior boundaries when a later turn appends text.
pub(super) fn record_mark_ends(
    bytes: &[usize],
    offsets: &[(usize, usize)],
    text_len: usize,
) -> Vec<(usize, Option<usize>)> {
    if bytes.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(bytes.len());
    let mut tokens = 0usize;
    let mut prefix_end = 0usize;
    let mut nondecreasing_starts = true;
    let mut prev_start = 0usize;
    for &raw_byte in bytes {
        let byte = raw_byte.min(text_len);
        while tokens < offsets.len() && prefix_end.max(offsets[tokens].1) <= byte {
            let (start, end) = offsets[tokens];
            if start < prev_start {
                nondecreasing_starts = false;
            }
            prev_start = start;
            prefix_end = prefix_end.max(end);
            tokens += 1;
        }
        if out.last().is_none_or(|(prev, _)| *prev != byte) {
            out.push((byte, (tokens > 0).then_some(tokens)));
        }
    }
    if nondecreasing_starts {
        for &(start, _) in &offsets[tokens..] {
            if start < prev_start {
                nondecreasing_starts = false;
                break;
            }
            prev_start = start;
        }
    }
    if nondecreasing_starts {
        for &mut (byte, ref mut slot) in &mut out {
            if let Some(tok) = *slot {
                let min_start = offsets
                    .get(tok)
                    .map_or(text_len, |&(start, _)| start.min(text_len));
                if min_start < byte {
                    *slot = None;
                }
            }
        }
    } else {
        // Non-monotonic offsets fallback: single reverse scalar scan over `offsets`,
        // avoiding an O(offsets.len()) heap allocation.
        // Invariant: because the forward pass above only advances `tokens` monotonically
        // over sorted `bytes`, `Some(tok)` values in `out` are non-decreasing forward
        // (hence non-increasing in reverse), keeping `offset_idx >= tok` valid.
        let mut min_start = text_len;
        let mut offset_idx = offsets.len();
        for &mut (byte, ref mut slot) in out.iter_mut().rev() {
            if let Some(tok) = *slot {
                debug_assert!(
                    tok <= offset_idx,
                    "record_mark_ends reverse scan requires non-increasing Some(tok) values"
                );
                while offset_idx > tok {
                    offset_idx -= 1;
                    min_start = min_start.min(offsets[offset_idx].0);
                }
                if min_start < byte {
                    *slot = None;
                }
            }
        }
    }
    out
}

/// Checks whether `left` and `right` (both sorted, disjoint byte ranges) match identically
/// when clipped to `0..limit`.
pub(super) fn ordinary_prefix_matches(
    left: &[Range<usize>],
    right: &[Range<usize>],
    limit: usize,
) -> bool {
    let left_iter = left
        .iter()
        .take_while(|r| r.start < limit)
        .map(|r| r.start..r.end.min(limit));
    let right_iter = right
        .iter()
        .take_while(|r| r.start < limit)
        .map(|r| r.start..r.end.min(limit));
    left_iter.eq(right_iter)
}

/// Clips and shifts `ordinary` to the suffix starting at `offset`.
pub(super) fn shift_ordinary_suffix(ordinary: &[Range<usize>], offset: usize) -> Vec<Range<usize>> {
    let first = ordinary.partition_point(|r| r.end <= offset);
    ordinary[first..]
        .iter()
        .map(|r| r.start.saturating_sub(offset)..r.end.saturating_sub(offset))
        .collect()
}

/// Returns the length of the longest common byte prefix of `left` and `right`.
pub(super) fn longest_common_prefix(left: &[u8], right: &[u8]) -> usize {
    let len = left.len().min(right.len());
    let left = &left[..len];
    let right = &right[..len];
    let mut i = 0usize;
    while i + 64 <= len {
        if left[i..i + 64] != right[i..i + 64] {
            break;
        }
        i += 64;
    }
    while i + 8 <= len {
        let a = u64::from_ne_bytes(left[i..i + 8].try_into().unwrap());
        let b = u64::from_ne_bytes(right[i..i + 8].try_into().unwrap());
        let diff = a ^ b;
        if diff != 0 {
            #[cfg(target_endian = "little")]
            let off = (diff.trailing_zeros() / 8) as usize;
            #[cfg(target_endian = "big")]
            let off = (diff.leading_zeros() / 8) as usize;
            return i + off;
        }
        i += 8;
    }
    while i < len && left[i] == right[i] {
        i += 1;
    }
    i
}

/// Compares two JSON values while requiring identical object key insertion order
/// (relevant when encoders serialize nested tool-call arguments in input key order).
pub(super) fn json_eq_ordered(left: &Json, right: &Json) -> bool {
    match (left, right) {
        (Json::Null, Json::Null) => true,
        (Json::Bool(a), Json::Bool(b)) => a == b,
        (Json::Number(a), Json::Number(b)) => a == b,
        (Json::String(a), Json::String(b)) => a == b,
        (Json::Array(a), Json::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| json_eq_ordered(x, y))
        }
        (Json::Object(a), Json::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b.iter())
                    .all(|((ak, av), (bk, bv))| ak == bk && json_eq_ordered(av, bv))
        }
        _ => false,
    }
}

/// Appends non-closing template mark boundaries whose containing region had no spelled controls.
pub(super) fn add_clean_mark_cuts(
    cuts: &mut Vec<TextCut>,
    mark_ends: &[(usize, Option<usize>)],
    token_ids: &[u32],
    offsets: &[(usize, usize)],
    dirty_ranges: &[Range<usize>],
) {
    if mark_ends.is_empty() {
        return;
    }
    let existing_len = cuts.len();
    let existing_sorted = cuts.windows(2).all(|w| w[0].byte_end <= w[1].byte_end);
    let marks_sorted = mark_ends.windows(2).all(|w| w[0].0 <= w[1].0);
    let dirty_sorted = dirty_ranges
        .windows(2)
        .all(|w| w[0].start <= w[1].start && w[0].end <= w[1].end);

    let mut added = false;
    let mut last_added_byte: Option<usize> = None;
    for &(byte, tok) in mark_ends {
        let Some(tok) = tok else { continue };
        if byte == 0 || tok == 0 || tok > token_ids.len() {
            continue;
        }
        let target = tok - 1;
        let is_dirty = if dirty_sorted {
            let idx = dirty_ranges.partition_point(|r| r.end <= target);
            dirty_ranges
                .get(idx)
                .is_some_and(|r| r.start <= target && target < r.end)
        } else {
            dirty_ranges.iter().any(|r| r.contains(&target))
        };
        if is_dirty {
            continue;
        }
        let duplicate = if existing_sorted {
            cuts[..existing_len]
                .binary_search_by_key(&byte, |c| c.byte_end)
                .is_ok()
                || if marks_sorted {
                    last_added_byte == Some(byte)
                } else {
                    cuts[existing_len..].iter().any(|c| c.byte_end == byte)
                }
        } else {
            cuts.iter().any(|c| c.byte_end == byte)
        };
        if duplicate {
            continue;
        }
        cuts.push(TextCut {
            byte_end: byte,
            token_end: tok,
            last_token_id: token_ids[target],
            last_token_span: offsets[target],
            after_closing_token: false,
        });
        last_added_byte = Some(byte);
        added = true;
    }
    if added && !cuts.windows(2).all(|w| w[0].byte_end <= w[1].byte_end) {
        cuts.sort_by_key(|c| c.byte_end);
    }
}

/// Resolves prefix `byte_boundaries` (`< cut_byte`) from `mark_ends`. Returns `None` if a
/// requested byte mark inside the prefix was not recorded in `mark_ends`.
pub(super) fn resolve_prefix_marks(
    byte_boundaries: &[usize],
    cut_byte: usize,
    cut_tok: usize,
    total_tokens: usize,
    mark_ends: &[(usize, Option<usize>)],
) -> Option<(Vec<usize>, Vec<usize>)> {
    let boundaries_sorted = byte_boundaries.windows(2).all(|w| w[0] <= w[1]);
    let (prefix_cap, suffix_cap) = if boundaries_sorted {
        let split = byte_boundaries.partition_point(|&b| b <= cut_byte);
        (split, byte_boundaries.len() - split)
    } else {
        (byte_boundaries.len(), 0)
    };
    let mut prefix_tokens = Vec::with_capacity(prefix_cap);
    let mut suffix_bytes = Vec::with_capacity(suffix_cap);
    let mut mark_cursor = 0usize;
    let mut prev_byte = 0usize;
    let mut has_prev_prefix = false;
    for &byte in byte_boundaries {
        if byte < cut_byte {
            let idx = if has_prev_prefix && byte == prev_byte {
                // Repeated byte boundary below `cut_byte` (such as un-deduped `{% mark %}`
                // entries or consecutive zero-byte DeepSeek message ends): reuse the exact
                // slot just resolved in O(1) without advancing past it.
                mark_cursor - 1
            } else if byte >= prev_byte {
                if mark_ends.get(mark_cursor).is_some_and(|&(b, _)| b == byte) {
                    mark_cursor
                } else {
                    let rel = mark_ends[mark_cursor..]
                        .binary_search_by_key(&byte, |(b, _)| *b)
                        .ok()?;
                    mark_cursor + rel
                }
            } else {
                mark_ends.binary_search_by_key(&byte, |(b, _)| *b).ok()?
            };
            mark_cursor = idx + 1;
            prev_byte = byte;
            has_prev_prefix = true;
            if let Some(tok) = mark_ends[idx].1
                && tok > 0
                && tok < total_tokens
                && prefix_tokens.last() != Some(&tok)
            {
                prefix_tokens.push(tok);
            }
        } else if byte == cut_byte {
            prev_byte = byte;
            has_prev_prefix = false;
            if cut_tok > 0 && cut_tok < total_tokens && prefix_tokens.last() != Some(&cut_tok) {
                prefix_tokens.push(cut_tok);
            }
        } else {
            prev_byte = byte;
            has_prev_prefix = false;
            suffix_bytes.push(byte - cut_byte);
        }
    }
    Some((prefix_tokens, suffix_bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_record_mark_ends(
        bytes: &[usize],
        offsets: &[(usize, usize)],
        text_len: usize,
    ) -> Vec<(usize, Option<usize>)> {
        if bytes.is_empty() {
            return Vec::new();
        }
        let mut suffix_start = vec![text_len; offsets.len() + 1];
        for i in (0..offsets.len()).rev() {
            suffix_start[i] = suffix_start[i + 1].min(offsets[i].0);
        }
        let mut out = Vec::with_capacity(bytes.len());
        let mut tokens = 0;
        let mut prefix_end = 0;
        for &raw_byte in bytes {
            let byte = raw_byte.min(text_len);
            while tokens < offsets.len() && prefix_end.max(offsets[tokens].1) <= byte {
                prefix_end = prefix_end.max(offsets[tokens].1);
                tokens += 1;
            }
            let end = (tokens > 0 && suffix_start[tokens] >= byte).then_some(tokens);
            if out.last().is_none_or(|(prev, _)| *prev != byte) {
                out.push((byte, end));
            }
        }
        out
    }

    fn reference_longest_common_prefix(left: &[u8], right: &[u8]) -> usize {
        left.iter()
            .zip(right.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(left.len().min(right.len()))
    }

    fn reference_add_clean_mark_cuts(
        cuts: &mut Vec<TextCut>,
        mark_ends: &[(usize, Option<usize>)],
        token_ids: &[u32],
        offsets: &[(usize, usize)],
        dirty_ranges: &[Range<usize>],
    ) {
        let mut added = false;
        for &(byte, tok) in mark_ends {
            let Some(tok) = tok else { continue };
            if byte == 0 || tok == 0 || tok > token_ids.len() {
                continue;
            }
            if dirty_ranges.iter().any(|r| r.contains(&(tok - 1))) {
                continue;
            }
            if cuts.iter().any(|c| c.byte_end == byte) {
                continue;
            }
            cuts.push(TextCut {
                byte_end: byte,
                token_end: tok,
                last_token_id: token_ids[tok - 1],
                last_token_span: offsets[tok - 1],
                after_closing_token: false,
            });
            added = true;
        }
        if added {
            cuts.sort_by_key(|c| c.byte_end);
        }
    }

    fn reference_resolve_prefix_marks(
        byte_boundaries: &[usize],
        cut_byte: usize,
        cut_tok: usize,
        total_tokens: usize,
        mark_ends: &[(usize, Option<usize>)],
    ) -> Option<(Vec<usize>, Vec<usize>)> {
        let mut prefix_tokens = Vec::new();
        let mut suffix_bytes = Vec::new();
        for &byte in byte_boundaries {
            if byte < cut_byte {
                let idx = mark_ends.binary_search_by_key(&byte, |(b, _)| *b).ok()?;
                if let Some(tok) = mark_ends[idx].1
                    && tok > 0
                    && tok < total_tokens
                    && prefix_tokens.last() != Some(&tok)
                {
                    prefix_tokens.push(tok);
                }
            } else if byte == cut_byte {
                if cut_tok > 0 && cut_tok < total_tokens && prefix_tokens.last() != Some(&cut_tok) {
                    prefix_tokens.push(cut_tok);
                }
            } else {
                suffix_bytes.push(byte - cut_byte);
            }
        }
        Some((prefix_tokens, suffix_bytes))
    }

    #[test]
    fn record_mark_ends_matches_reference_across_monotonic_and_arbitrary_offsets() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 32) as usize
        };
        for trial in 0..400 {
            let text_len = 1 + (next() % 128);
            let n_tok = next() % 48;
            let mut offsets = Vec::with_capacity(n_tok);
            let mode = trial % 5;
            let mut pos = 0usize;
            for _ in 0..n_tok {
                let (s, e) = match mode {
                    0 => {
                        let s = (pos + (next() % 3)).min(text_len);
                        let e = (s + (next() % 5)).min(text_len);
                        pos = e;
                        (s, e)
                    }
                    1 => {
                        let s = (pos + (next() % 2)).min(text_len);
                        let e = (s + (next() % 7)).min(text_len);
                        pos = s;
                        (s, e)
                    }
                    2 => {
                        let a = next() % (text_len + 1);
                        let b = next() % (text_len + 1);
                        (a.min(b), a.max(b))
                    }
                    3 => {
                        let s = (pos + (next() % 2)).min(text_len);
                        let e = (s + (next() % 4)).min(text_len);
                        pos = e;
                        (s, e)
                    }
                    // Include offsets with start > text_len to verify clamping parity.
                    _ => {
                        let s = pos + (next() % 3);
                        let e = s + (next() % 4);
                        pos = e;
                        (s, e)
                    }
                };
                offsets.push((s, e));
            }
            if mode == 3 && offsets.len() >= 2 {
                let last = offsets.len() - 1;
                offsets[last] = (0, offsets[last].1);
            }
            let n_bytes = next() % 24;
            let mut bytes: Vec<usize> = (0..n_bytes).map(|_| next() % (text_len + 8)).collect();
            if trial % 7 != 0 {
                bytes.sort_unstable();
            }
            assert_eq!(
                record_mark_ends(&bytes, &offsets, text_len),
                reference_record_mark_ends(&bytes, &offsets, text_len),
                "trial={trial} mode={mode}"
            );
        }
    }

    #[test]
    fn longest_common_prefix_matches_reference_at_every_length_and_mismatch_offset() {
        for len in [0usize, 1, 7, 8, 9, 15, 16, 63, 64, 65, 127, 128, 129, 257] {
            let base: Vec<u8> = (0..len)
                .map(|i| (i.wrapping_mul(37) ^ 0x5a) as u8)
                .collect();
            assert_eq!(
                longest_common_prefix(&base, &base),
                reference_longest_common_prefix(&base, &base)
            );
            if len > 0 {
                assert_eq!(
                    longest_common_prefix(&base, &base[..len - 1]),
                    reference_longest_common_prefix(&base, &base[..len - 1])
                );
                assert_eq!(
                    longest_common_prefix(&base[..len - 1], &base),
                    reference_longest_common_prefix(&base[..len - 1], &base)
                );
            }
            for diff_pos in 0..len {
                let mut mutated = base.clone();
                mutated[diff_pos] ^= 0x01;
                assert_eq!(
                    longest_common_prefix(&base, &mutated),
                    diff_pos,
                    "len={len} diff_pos={diff_pos}"
                );
                mutated[diff_pos] = base[diff_pos] ^ 0x80;
                assert_eq!(
                    longest_common_prefix(&base, &mutated),
                    diff_pos,
                    "len={len} diff_pos={diff_pos} msb"
                );
            }
        }
    }

    #[test]
    fn add_clean_mark_cuts_and_resolve_prefix_marks_match_reference() {
        let mut seed = 0xfeed_face_0102_0304u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 32) as usize
        };
        for trial in 0..200 {
            let n_tok = 1 + (next() % 64);
            let token_ids: Vec<u32> = (0..n_tok).map(|i| i as u32 + 10).collect();
            let offsets: Vec<(usize, usize)> = (0..n_tok).map(|i| (i * 4, i * 4 + 4)).collect();
            let mut mark_ends: Vec<(usize, Option<usize>)> = (0..(next() % 20))
                .map(|_| {
                    let t = next() % (n_tok + 2);
                    let opt = if next() % 5 == 0 { None } else { Some(t) };
                    (t * 4, opt)
                })
                .collect();
            if trial % 4 != 0 {
                mark_ends.sort_by_key(|&(b, _)| b);
                mark_ends.dedup_by_key(|(b, _)| *b);
            }
            let mut dirty_ranges: Vec<Range<usize>> = (0..(next() % 8))
                .map(|_| {
                    let s = next() % n_tok;
                    let e = (s + (next() % 5)).min(n_tok);
                    s..e
                })
                .collect();
            if trial % 3 != 0 {
                dirty_ranges.sort_by_key(|r| (r.start, r.end));
            }
            let mut base_cuts: Vec<TextCut> = (0..(next() % 8))
                .map(|_| {
                    let t = 1 + (next() % n_tok);
                    TextCut {
                        byte_end: t * 4,
                        token_end: t,
                        last_token_id: token_ids[t - 1],
                        last_token_span: offsets[t - 1],
                        after_closing_token: true,
                    }
                })
                .collect();
            if trial % 5 != 0 {
                base_cuts.sort_by_key(|c| c.byte_end);
                base_cuts.dedup_by_key(|c| c.byte_end);
            }
            let mut got_cuts = base_cuts.clone();
            let mut ref_cuts = base_cuts;
            add_clean_mark_cuts(
                &mut got_cuts,
                &mark_ends,
                &token_ids,
                &offsets,
                &dirty_ranges,
            );
            reference_add_clean_mark_cuts(
                &mut ref_cuts,
                &mark_ends,
                &token_ids,
                &offsets,
                &dirty_ranges,
            );
            assert_eq!(got_cuts.len(), ref_cuts.len(), "trial={trial}");
            for (g, r) in got_cuts.iter().zip(ref_cuts.iter()) {
                assert_eq!(
                    (
                        g.byte_end,
                        g.token_end,
                        g.last_token_id,
                        g.last_token_span,
                        g.after_closing_token
                    ),
                    (
                        r.byte_end,
                        r.token_end,
                        r.last_token_id,
                        r.last_token_span,
                        r.after_closing_token
                    ),
                    "trial={trial}"
                );
            }

            let mut sorted_marks = mark_ends.clone();
            sorted_marks.sort_by_key(|&(b, _)| b);
            sorted_marks.dedup_by_key(|(b, _)| *b);
            let cut_tok = next() % (n_tok + 1);
            let cut_byte = cut_tok * 4;
            let mut boundaries: Vec<usize> = sorted_marks
                .iter()
                .filter(|_| next() % 2 == 0)
                .map(|&(b, _)| b)
                .collect();
            if next() % 4 == 0 {
                boundaries.push(cut_byte + 12);
            }
            if next() % 2 == 0 {
                // Duplicate an existing prefix boundary (< cut_byte) to exercise repeated
                // marks (e.g., un-deduped `{% mark %}` or zero-byte DeepSeek message ends).
                if let Some(&dup) = boundaries.iter().find(|&&b| b < cut_byte) {
                    boundaries.push(dup);
                }
            }
            if next() % 6 == 0 {
                // Deliberately insert a missing mark inside prefix to verify None parity.
                boundaries.push(3);
            }
            if trial % 3 != 0 {
                boundaries.sort_unstable();
            }
            assert_eq!(
                resolve_prefix_marks(&boundaries, cut_byte, cut_tok, n_tok, &sorted_marks),
                reference_resolve_prefix_marks(
                    &boundaries,
                    cut_byte,
                    cut_tok,
                    n_tok,
                    &sorted_marks
                ),
                "resolve trial={trial} boundaries={boundaries:?} cut_byte={cut_byte}"
            );
        }
    }

    #[test]
    fn resolve_prefix_marks_preserves_repeated_boundaries_below_cut_byte() {
        // Explicit regressions for repeated byte boundaries below `cut_byte` (reachable from
        // un-deduped `{% mark %}` tags and zero-byte DeepSeek message ends).
        let marks = [(4, Some(1)), (12, Some(3))];
        let got = resolve_prefix_marks(&[4, 4, 12], 8, 0, 4, &marks);
        let expected = reference_resolve_prefix_marks(&[4, 4, 12], 8, 0, 4, &marks);
        assert_eq!(got, Some((vec![1], vec![4])));
        assert_eq!(got, expected);

        // Unsorted sequence with suffix, cut_byte, and repeated zero boundary below cut_byte.
        let zero_marks = [(0, None), (8, Some(2)), (24, Some(6))];
        let got_unsorted = resolve_prefix_marks(&[28, 24, 0, 0], 24, 6, 8, &zero_marks);
        let expected_unsorted =
            reference_resolve_prefix_marks(&[28, 24, 0, 0], 24, 6, 8, &zero_marks);
        assert_eq!(got_unsorted, Some((vec![6], vec![4])));
        assert_eq!(got_unsorted, expected_unsorted);

        // Consecutive zero-byte marks at index 0 followed by ascending and repeated marks.
        let multi_marks = [(0, None), (4, Some(1)), (8, Some(2)), (16, Some(4))];
        for boundaries in [
            &[0, 0, 4, 4, 8, 8, 12, 16][..],
            &[8, 4, 4, 8, 0, 0, 12][..],
            &[16, 4, 4, 12, 8, 8][..],
        ] {
            assert_eq!(
                resolve_prefix_marks(boundaries, 12, 3, 6, &multi_marks),
                reference_resolve_prefix_marks(boundaries, 12, 3, 6, &multi_marks),
                "boundaries={boundaries:?}"
            );
        }
    }

    #[test]
    #[ignore]
    fn bench_prefix_helpers_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        for (label, n_tok, n_marks) in [
            ("18k_tok_32m", 18_000usize, 32usize),
            ("65k_tok_64m", 65_536, 64),
            ("165k_tok_96m", 165_000, 96),
        ] {
            let offsets: Vec<(usize, usize)> = (0..n_tok).map(|i| (i * 4, i * 4 + 4)).collect();
            let text_len = n_tok * 4;
            let bytes: Vec<usize> = (1..=n_marks).map(|m| (m * text_len) / n_marks).collect();
            assert_eq!(
                record_mark_ends(&bytes, &offsets, text_len),
                reference_record_mark_ends(&bytes, &offsets, text_len)
            );
            let iters = 200u32;
            let t0 = Instant::now();
            for _ in 0..iters {
                black_box(reference_record_mark_ends(
                    black_box(&bytes),
                    black_box(&offsets),
                    text_len,
                ));
            }
            let ref_us = t0.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
            let t1 = Instant::now();
            for _ in 0..iters {
                black_box(record_mark_ends(
                    black_box(&bytes),
                    black_box(&offsets),
                    text_len,
                ));
            }
            let opt_us = t1.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
            eprintln!(
                "BENCH record_mark_ends {label}: ref={ref_us:.2}us opt={opt_us:.2}us speedup={:.2}x",
                ref_us / opt_us
            );
        }

        for (label, len) in [
            ("lcp_72kB", 72_000usize),
            ("lcp_260kB", 260_000),
            ("lcp_660kB", 660_000),
        ] {
            let left = vec![b'a'; len];
            let mut right = left.clone();
            right[len - 13] = b'b';
            assert_eq!(
                longest_common_prefix(&left, &right),
                reference_longest_common_prefix(&left, &right)
            );
            let iters = 1_000u32;
            let t0 = Instant::now();
            for _ in 0..iters {
                black_box(reference_longest_common_prefix(
                    black_box(&left),
                    black_box(&right),
                ));
            }
            let ref_us = t0.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
            let t1 = Instant::now();
            for _ in 0..iters {
                black_box(longest_common_prefix(black_box(&left), black_box(&right)));
            }
            let opt_us = t1.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
            eprintln!(
                "BENCH longest_common_prefix {label}: ref={ref_us:.2}us opt={opt_us:.2}us speedup={:.2}x",
                ref_us / opt_us
            );
        }

        // Clean mark cuts on 256-turn prompt with 128 special cuts and 64 dirty ranges.
        let n_tok = 65_536usize;
        let token_ids: Vec<u32> = (0..n_tok).map(|i| i as u32).collect();
        let offsets: Vec<(usize, usize)> = (0..n_tok).map(|i| (i * 4, i * 4 + 4)).collect();
        let mark_ends: Vec<(usize, Option<usize>)> =
            (1..=256).map(|m| (m * 1024, Some(m * 256))).collect();
        let dirty_ranges: Vec<Range<usize>> = (0..64).map(|d| (d * 1024)..(d * 1024 + 8)).collect();
        let base_cuts: Vec<TextCut> = (1..=128)
            .map(|c| {
                let tok = c * 512;
                TextCut {
                    byte_end: tok * 4,
                    token_end: tok,
                    last_token_id: token_ids[tok - 1],
                    last_token_span: offsets[tok - 1],
                    after_closing_token: true,
                }
            })
            .collect();
        let iters = 2_000u32;
        let t0 = Instant::now();
        for _ in 0..iters {
            let mut cuts = base_cuts.clone();
            reference_add_clean_mark_cuts(
                black_box(&mut cuts),
                black_box(&mark_ends),
                black_box(&token_ids),
                black_box(&offsets),
                black_box(&dirty_ranges),
            );
            black_box(cuts);
        }
        let ref_us = t0.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
        let t1 = Instant::now();
        for _ in 0..iters {
            let mut cuts = base_cuts.clone();
            add_clean_mark_cuts(
                black_box(&mut cuts),
                black_box(&mark_ends),
                black_box(&token_ids),
                black_box(&offsets),
                black_box(&dirty_ranges),
            );
            black_box(cuts);
        }
        let opt_us = t1.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
        eprintln!(
            "BENCH add_clean_mark_cuts 256m_128c_64d: ref={ref_us:.2}us opt={opt_us:.2}us speedup={:.2}x",
            ref_us / opt_us
        );
    }
}
