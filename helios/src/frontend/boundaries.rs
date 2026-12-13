/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use tokenizers::{Tokenizer, processors::PostProcessorWrapper};

use super::deepseek::invalid;
use crate::Result;

pub(super) fn preserve_offsets(tokenizer: &mut Tokenizer) {
    fn untrim(processor: &mut PostProcessorWrapper) {
        match processor {
            PostProcessorWrapper::ByteLevel(p) => p.trim_offsets = false,
            PostProcessorWrapper::Roberta(p) => p.trim_offsets = false,
            PostProcessorWrapper::Sequence(p) => p.as_mut().iter_mut().for_each(untrim),
            _ => {}
        }
    }
    if let Some(mut processor) = tokenizer.get_post_processor().cloned() {
        untrim(&mut processor);
        tokenizer.with_post_processor(Some(processor));
    }
}

pub(super) fn token_ends(
    bytes: &[usize],
    hints: &[usize],
    offsets: &[(usize, usize)],
    text_len: usize,
) -> Result<Vec<usize>> {
    if bytes.windows(2).any(|w| w[0] > w[1]) {
        return Err(invalid("chat template marks must be in output order"));
    }
    let mut nondecreasing_starts = true;
    let mut nondecreasing_ends = true;
    let mut prev_start = 0usize;
    let mut prev_end = 0usize;
    for &(start, end) in offsets {
        if start > end || end > text_len {
            return Err(invalid(
                "tokenizer returned offsets outside the rendered prompt",
            ));
        }
        if start < prev_start {
            nondecreasing_starts = false;
        }
        if end < prev_end {
            nondecreasing_ends = false;
        }
        prev_start = start;
        prev_end = end;
    }
    if offsets.is_empty() || (bytes.is_empty() && hints.is_empty()) {
        return Ok(Vec::new());
    }

    if nondecreasing_starts && nondecreasing_ends {
        if hints.is_empty() {
            let mut result = Vec::with_capacity(bytes.len());
            let mut tokens = 0usize;
            for &raw_byte in bytes {
                let byte = raw_byte.min(text_len);
                tokens += offsets[tokens..].partition_point(|&(_, end)| end <= byte);
                if tokens > 0
                    && tokens < offsets.len()
                    && offsets[tokens].0 >= byte
                    && result.last() != Some(&tokens)
                {
                    result.push(tokens);
                }
            }
            return Ok(result);
        }
        let mut cuts = Vec::with_capacity(bytes.len() + hints.len());
        for &byte in bytes {
            cuts.push((byte, false));
        }
        for &byte in hints {
            if byte <= text_len {
                cuts.push((byte, true));
            }
        }
        cuts.sort_unstable();
        let mut result = Vec::with_capacity(cuts.len());
        let mut tokens = 0usize;
        for (raw_byte, hint) in cuts {
            let byte = raw_byte.min(text_len);
            tokens += offsets[tokens..].partition_point(|&(_, end)| end <= byte);
            let boundary = if hint {
                if tokens == 0 {
                    0
                } else {
                    offsets[tokens - 1].1
                }
            } else {
                byte
            };
            if tokens > 0
                && tokens < offsets.len()
                && offsets[tokens].0 >= boundary
                && result.last() != Some(&tokens)
            {
                result.push(tokens);
            }
        }
        return Ok(result);
    }

    // General path for non-monotonic or overlapping tokenizer offsets:
    // collect only the O(cuts) `(tokens, boundary)` candidates in a forward pass,
    // then resolve `suffix_start[tokens] >= boundary` in one reverse scalar pass
    // without allocating an O(offsets.len()) suffix table.
    let mut candidates: Vec<(usize, usize)> = Vec::with_capacity(bytes.len() + hints.len());
    let mut tokens = 0usize;
    let mut prefix_end = 0usize;
    if hints.is_empty() {
        for &raw_byte in bytes {
            let byte = raw_byte.min(text_len);
            while tokens < offsets.len() && prefix_end.max(offsets[tokens].1) <= byte {
                prefix_end = prefix_end.max(offsets[tokens].1);
                tokens += 1;
            }
            if tokens > 0 && tokens < offsets.len() {
                candidates.push((tokens, byte));
            }
        }
    } else {
        let mut cuts = Vec::with_capacity(bytes.len() + hints.len());
        for &byte in bytes {
            cuts.push((byte, false));
        }
        for &byte in hints {
            if byte <= text_len {
                cuts.push((byte, true));
            }
        }
        cuts.sort_unstable();
        for (raw_byte, hint) in cuts {
            let byte = raw_byte.min(text_len);
            while tokens < offsets.len() && prefix_end.max(offsets[tokens].1) <= byte {
                prefix_end = prefix_end.max(offsets[tokens].1);
                tokens += 1;
            }
            // Hints may floor a crossing token; overlapping Unicode spans still cannot split.
            let boundary = if hint { prefix_end } else { byte };
            if tokens > 0 && tokens < offsets.len() {
                candidates.push((tokens, boundary));
            }
        }
    }

    let mut min_start = text_len;
    let mut offset_idx = offsets.len();
    for candidate in candidates.iter_mut().rev() {
        let tok = candidate.0;
        while offset_idx > tok {
            offset_idx -= 1;
            min_start = min_start.min(offsets[offset_idx].0);
        }
        candidate.1 = usize::from(min_start >= candidate.1);
    }
    let mut result = Vec::with_capacity(candidates.len());
    for (tok, keep) in candidates {
        if keep != 0 && result.last() != Some(&tok) {
            result.push(tok);
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_token_ends(
        bytes: &[usize],
        hints: &[usize],
        offsets: &[(usize, usize)],
        text_len: usize,
    ) -> Result<Vec<usize>> {
        if bytes.windows(2).any(|w| w[0] > w[1]) {
            return Err(invalid("chat template marks must be in output order"));
        }
        if offsets
            .iter()
            .any(|&(start, end)| start > end || end > text_len)
        {
            return Err(invalid(
                "tokenizer returned offsets outside the rendered prompt",
            ));
        }
        let mut suffix_start = vec![text_len; offsets.len() + 1];
        for i in (0..offsets.len()).rev() {
            suffix_start[i] = suffix_start[i + 1].min(offsets[i].0);
        }
        let mut cuts = Vec::with_capacity(bytes.len() + hints.len());
        for &byte in bytes {
            cuts.push((byte, false));
        }
        for &byte in hints {
            if byte <= text_len {
                cuts.push((byte, true));
            }
        }
        if !hints.is_empty() {
            cuts.sort_unstable();
        }
        let mut result = Vec::with_capacity(cuts.len());
        let mut tokens = 0;
        let mut prefix_end = 0;
        for (byte, hint) in cuts {
            let byte = byte.min(text_len);
            while tokens < offsets.len() && prefix_end.max(offsets[tokens].1) <= byte {
                prefix_end = prefix_end.max(offsets[tokens].1);
                tokens += 1;
            }
            let boundary = if hint { prefix_end } else { byte };
            if tokens > 0
                && tokens < offsets.len()
                && suffix_start[tokens] >= boundary
                && result.last() != Some(&tokens)
            {
                result.push(tokens);
            }
        }
        Ok(result)
    }

    #[test]
    fn cuts_require_all_tokens_on_their_respective_side() {
        assert_eq!(
            token_ends(
                &[0, 1, 2, 3, 4, 6],
                &[],
                &[(0, 2), (2, 4), (2, 4), (4, 6)],
                6
            )
            .unwrap(),
            vec![1, 3]
        );
        assert_eq!(
            token_ends(&[2, 3, 4, 5], &[], &[(0, 2), (4, 5), (2, 4), (5, 6)], 6).unwrap(),
            vec![1, 3]
        );
        assert_eq!(
            token_ends(&[2, 3, 4, 100], &[], &[(0, 2), (4, 6)], 6).unwrap(),
            vec![1]
        );
        assert!(token_ends(&[4, 2], &[], &[(0, 2), (2, 6)], 6).is_err());
        assert!(token_ends(&[2], &[], &[(0, 7)], 6).is_err());
    }

    #[test]
    fn only_hint_cuts_floor_crossing_tokens() {
        assert_eq!(
            token_ends(&[3], &[3], &[(0, 2), (2, 5), (5, 6)], 6).unwrap(),
            [1]
        );
        assert!(
            token_ends(&[3], &[], &[(0, 2), (2, 5), (5, 6)], 6)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            token_ends(&[], &[3, 7], &[(0, 2), (2, 4), (2, 4), (4, 6)], 6).unwrap(),
            [1]
        );
    }

    #[test]
    fn token_ends_matches_reference_across_monotonic_and_arbitrary_offsets() {
        let mut seed = 0x5eed_cafe_1234_5678u64;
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
            let mode = trial % 4;
            let mut pos = 0usize;
            for _ in 0..n_tok {
                let (s, e) = match mode {
                    // Strictly monotonic contiguous/gapped tokens.
                    0 => {
                        let s = (pos + (next() % 3)).min(text_len);
                        let e = (s + (next() % 5)).min(text_len);
                        pos = e;
                        (s, e)
                    }
                    // Monotonic starts with overlapping/duplicate spans.
                    1 => {
                        let s = (pos + (next() % 2)).min(text_len);
                        let e = (s + (next() % 7)).min(text_len);
                        pos = s;
                        (s, e)
                    }
                    // Non-monotonic starts/ends (out-of-order Unicode / synthetic spans).
                    2 => {
                        let a = next() % (text_len + 1);
                        let b = next() % (text_len + 1);
                        (a.min(b), a.max(b))
                    }
                    // Mostly monotonic with one trailing out-of-order span.
                    _ => {
                        let s = (pos + (next() % 2)).min(text_len);
                        let e = (s + (next() % 4)).min(text_len);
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
            bytes.sort_unstable();
            let n_hints = if trial % 2 == 0 { 0 } else { next() % 16 };
            let hints: Vec<usize> = (0..n_hints).map(|_| next() % (text_len + 8)).collect();

            let expected = reference_token_ends(&bytes, &hints, &offsets, text_len).unwrap();
            let got = token_ends(&bytes, &hints, &offsets, text_len).unwrap();
            assert_eq!(got, expected, "trial={trial} mode={mode}");
        }
    }

    #[test]
    #[ignore]
    fn bench_token_ends_long_prompt_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        for (label, n_tok, n_marks) in [
            ("18k_tok_32m", 18_000usize, 32usize),
            ("65k_tok_64m", 65_536, 64),
            ("165k_tok_96m", 165_000, 96),
        ] {
            let mut offsets = Vec::with_capacity(n_tok);
            for i in 0..n_tok {
                offsets.push((i * 4, i * 4 + 4));
            }
            let text_len = n_tok * 4;
            let bytes: Vec<usize> = (1..=n_marks).map(|m| (m * text_len) / n_marks).collect();
            let expected = reference_token_ends(&bytes, &[], &offsets, text_len).unwrap();
            let got = token_ends(&bytes, &[], &offsets, text_len).unwrap();
            assert_eq!(got, expected);

            let iters = 200u32;
            let t0 = Instant::now();
            for _ in 0..iters {
                black_box(
                    reference_token_ends(black_box(&bytes), &[], black_box(&offsets), text_len)
                        .unwrap(),
                );
            }
            let ref_us = t0.elapsed().as_secs_f64() * 1e6 / f64::from(iters);

            let t1 = Instant::now();
            for _ in 0..iters {
                black_box(
                    token_ends(black_box(&bytes), &[], black_box(&offsets), text_len).unwrap(),
                );
            }
            let opt_us = t1.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
            eprintln!(
                "BENCH token_ends {label}: ref={ref_us:.2}us opt={opt_us:.2}us speedup={:.2}x",
                ref_us / opt_us
            );
        }
    }
}
