/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Attribute delayed decoder text to its tokens without retaining prefix copies.

use crate::{Result, execution::TokenLogprobs, frontend::{Frontend, IncrementalDecoder}};

#[derive(Clone, Debug, PartialEq)]
pub struct ReturnedLogprob {
    pub value: TokenLogprobs,
    pub start: usize,
    pub text_offset: usize,
    pub silent: bool,
}

pub(super) struct SpanToken {
    pub token: u32,
    pub start: usize,
    pub logprob: Option<ReturnedLogprob>,
}
pub(super) struct Span {
    pub text: String,
    pub tokens: Vec<SpanToken>,
}
struct Pending<'a> {
    token: u32,
    value: Option<TokenLogprobs>,
    start: usize,
    bytes: &'a [u8],
    silent: bool,
}
pub(super) struct TokenSpans<'a> {
    frontend: &'a Frontend,
    decoder: IncrementalDecoder<'a>,
    pending: Vec<Pending<'a>>,
    provisional: String,
    bytes: usize,
    chars: usize,
    raw_scratch: Vec<u8>,
    ranges_scratch: Vec<(usize, usize, usize)>,
}
impl<'a> TokenSpans<'a> {
    pub fn new(frontend: &'a Frontend) -> Self {
        Self {
            frontend,
            decoder: frontend.incremental_decoder(false),
            pending: Vec::new(),
            provisional: String::new(),
            bytes: 0,
            chars: 0,
            raw_scratch: Vec::new(),
            ranges_scratch: Vec::new(),
        }
    }
    pub fn push(&mut self, token: u32, value: Option<TokenLogprobs>) -> Result<Option<Span>> {
        let bytes = self.frontend.token_bytes(token)?;
        if self.pending.is_empty() {
            debug_assert!(self.provisional.is_empty());
            match self.decoder.push(&[token])? {
                Some(text) => {
                    return Ok(Some(self.single_span(
                        Pending {
                            token,
                            value,
                            start: 0,
                            bytes,
                            silent: false,
                        },
                        text,
                    )));
                }
                None => {
                    self.pending.push(Pending {
                        token,
                        value,
                        start: 0,
                        bytes,
                        silent: false,
                    });
                    self.provisional = self.decoder.pending_text()?;
                    return Ok(None);
                }
            }
        }
        self.pending.push(Pending {
            token,
            value,
            start: self.provisional.len(),
            bytes,
            silent: false,
        });
        match self.decoder.push(&[token])? {
            Some(text) => {
                self.revise(&text);
                Ok(Some(self.span(text)))
            }
            None => {
                let text = self.decoder.pending_text()?;
                self.revise(&text);
                self.provisional = text;
                Ok(None)
            }
        }
    }
    pub fn silent(&mut self, token: u32, value: Option<TokenLogprobs>) -> Option<Span> {
        if self.pending.is_empty() {
            debug_assert!(self.provisional.is_empty());
            return Some(self.single_span(
                Pending {
                    token,
                    value,
                    start: 0,
                    bytes: &[],
                    silent: true,
                },
                String::new(),
            ));
        }
        self.pending.push(Pending {
            token,
            value,
            start: self.provisional.len(),
            bytes: &[],
            silent: true,
        });
        None
    }
    pub fn finish(&mut self) -> Result<Span> {
        let text = self.decoder.finish()?;
        self.revise(&text);
        Ok(self.span(text))
    }
    fn revise(&mut self, text: &str) {
        if self.provisional.is_empty() {
            debug_assert!(self.pending.iter().all(|p| p.start == 0));
            return;
        }
        let common = self.provisional.chars().zip(text.chars()).take_while(|(a,b)| a == b)
            .map(|(c,_)| c.len_utf8()).sum::<usize>();
        if common < self.provisional.len() {
            for pending in &mut self.pending {
                pending.start = pending.start.min(common);
            }
        }
    }
    fn single_span(&mut self, pending: Pending<'a>, text: String) -> Span {
        let text_chars = char_len(&text);
        let (start, silent) = single_token_start_and_silent(&pending, &text);
        let characters = if start == 0 {
            0
        } else {
            char_len(&text[..start])
        };
        let token = SpanToken {
            token: pending.token,
            start,
            logprob: pending.value.map(|value| ReturnedLogprob {
                value,
                start: self.bytes + start,
                text_offset: self.chars + characters,
                silent,
            }),
        };
        self.provisional.clear();
        self.bytes += text.len();
        self.chars += text_chars;
        Span {
            text,
            tokens: vec![token],
        }
    }
    fn span(&mut self, text: String) -> Span {
        if self.pending.len() == 1 {
            let pending = self.pending.pop().unwrap();
            return self.single_span(pending, text);
        }
        let text_chars = char_len(&text);

        // Multi-token path (e.g., split multi-byte UTF-8 sequences): reuse scratch
        // buffers to avoid per-span `raw`, `ranges`, and `mapped` heap allocations.
        let mapped_meta = build_byte_ranges(
            &self.pending,
            &text,
            &mut self.raw_scratch,
            &mut self.ranges_scratch,
        );
        let mut previous = 0;
        let mut characters = 0;
        let mut source = 0usize;
        let mut range = 0usize;
        let mut tokens = Vec::with_capacity(self.pending.len());
        for pending in self.pending.drain(..) {
            let (start, silent) = if let Some((decoded_len, removed, stripped)) = mapped_meta {
                while range < self.ranges_scratch.len() && self.ranges_scratch[range].0 <= source {
                    range += 1;
                }
                let start = self
                    .ranges_scratch
                    .get(range)
                    .map_or(decoded_len, |r| r.1)
                    .saturating_sub(removed);
                source += pending.bytes.len();
                (
                    start,
                    pending.silent || pending.bytes.is_empty() || source <= stripped,
                )
            } else {
                (pending.start, pending.silent)
            };
            characters += char_len(&text[previous..start]);
            previous = start;
            tokens.push(SpanToken {
                token: pending.token,
                start,
                logprob: pending.value.map(|value| ReturnedLogprob {
                    value,
                    start: self.bytes + start,
                    text_offset: self.chars + characters,
                    silent,
                }),
            });
        }
        self.provisional.clear();
        self.bytes += text.len();
        self.chars += text_chars;
        Span { text, tokens }
    }
}

#[inline]
fn char_len(s: &str) -> usize {
    if s.is_ascii() {
        s.len()
    } else {
        s.chars().count()
    }
}

#[inline]
fn single_token_start_and_silent(pending: &Pending<'_>, text: &str) -> (usize, bool) {
    if pending.bytes == text.as_bytes() {
        return (0, pending.silent || pending.bytes.is_empty());
    }
    let decoded = String::from_utf8_lossy(pending.bytes);
    let Some(removed) = decoded.len().checked_sub(text.len()) else {
        return (pending.start, pending.silent);
    };
    if decoded.get(removed..) != Some(text)
        || !decoded[..removed].chars().all(char::is_whitespace)
    {
        return (pending.start, pending.silent);
    }
    (0, pending.silent || pending.bytes.is_empty() || text.is_empty())
}

fn build_byte_ranges(
    pending: &[Pending<'_>],
    text: &str,
    raw: &mut Vec<u8>,
    ranges: &mut Vec<(usize, usize, usize)>,
) -> Option<(usize, usize, usize)> {
    raw.clear();
    let total_raw: usize = pending.iter().map(|p| p.bytes.len()).sum();
    raw.reserve(total_raw);
    for p in pending {
        raw.extend_from_slice(p.bytes);
    }
    let decoded = String::from_utf8_lossy(raw);
    let removed = decoded.len().checked_sub(text.len())?;
    if decoded.get(removed..)? != text || !decoded[..removed].chars().all(char::is_whitespace) {
        return None;
    }
    // Each range is (raw end, decoded start, decoded end). Invalid byte groups
    // occupy one replacement character, exactly as the matched decoded text.
    ranges.clear();
    let (mut source, mut output) = (0, 0);
    while source < raw.len() {
        let error = std::str::from_utf8(&raw[source..]).err();
        let valid = error.map_or(raw.len() - source, |e| e.valid_up_to());
        for character in std::str::from_utf8(&raw[source..source + valid]).ok()?.chars() {
            source += character.len_utf8();
            ranges.push((source, output, output + character.len_utf8()));
            output += character.len_utf8();
        }
        if let Some(error) = error {
            source += error.error_len().unwrap_or(raw.len() - source);
            ranges.push((source, output, output + char::REPLACEMENT_CHARACTER.len_utf8()));
            output += char::REPLACEMENT_CHARACTER.len_utf8();
        }
    }
    let stripped = ranges
        .iter()
        .take_while(|(_, _, end)| *end <= removed)
        .last()
        .map_or(0, |r| r.0);
    Some((decoded.len(), removed, stripped))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_byte_starts(pending: &[Pending<'_>], text: &str) -> Option<Vec<(usize, bool)>> {
        let raw: Vec<u8> = pending.iter().flat_map(|p| p.bytes.iter().copied()).collect();
        let decoded = String::from_utf8_lossy(&raw);
        let removed = decoded.len().checked_sub(text.len())?;
        if decoded.get(removed..)? != text || !decoded[..removed].chars().all(char::is_whitespace) {
            return None;
        }
        let mut ranges = Vec::new();
        let (mut source, mut output) = (0, 0);
        while source < raw.len() {
            let error = std::str::from_utf8(&raw[source..]).err();
            let valid = error.map_or(raw.len() - source, |e| e.valid_up_to());
            for character in std::str::from_utf8(&raw[source..source + valid]).ok()?.chars() {
                source += character.len_utf8();
                ranges.push((source, output, output + character.len_utf8()));
                output += character.len_utf8();
            }
            if let Some(error) = error {
                source += error.error_len().unwrap_or(raw.len() - source);
                ranges.push((source, output, output + char::REPLACEMENT_CHARACTER.len_utf8()));
                output += char::REPLACEMENT_CHARACTER.len_utf8();
            }
        }
        let stripped = ranges
            .iter()
            .take_while(|(_, _, end)| *end <= removed)
            .last()
            .map_or(0, |r| r.0);
        let (mut source, mut range) = (0, 0);
        Some(
            pending
                .iter()
                .map(|pending| {
                    while range < ranges.len() && ranges[range].0 <= source {
                        range += 1;
                    }
                    let start = ranges
                        .get(range)
                        .map_or(decoded.len(), |r| r.1)
                        .saturating_sub(removed);
                    source += pending.bytes.len();
                    (start, pending.silent || pending.bytes.is_empty() || source <= stripped)
                })
                .collect(),
        )
    }

    #[test]
    fn single_token_and_scratch_paths_match_reference_byte_starts() {
        let cases: &[(&[(&[u8], bool, usize)], &str)] = &[
            (&[(b"hello", false, 0)], "hello"),
            (&[(b"   hello", false, 0)], "hello"),
            (&[(b"   ", false, 0)], ""),
            (&[(b"", false, 0)], ""),
            (&[(b"", true, 0)], ""),
            (&[(b"hello", true, 0)], "hello"),
            (&[("café 🚀".as_bytes(), false, 0)], "café 🚀"),
            (&[(b"\xff", false, 0)], "\u{FFFD}"),
            (&[(b" \xff", false, 0)], "\u{FFFD}"),
            (&[(b"abc", false, 2)], "different"),
            (&[(b"abc", true, 1)], "different"),
            (&[(b" ", false, 0), (b"hello", false, 0)], "hello"),
            (&[(b"\xe4", false, 0), (b"\xb8", false, 0), (b"\xad", false, 0)], "中"),
            (&[(b"\xe4", false, 0), (b"x", false, 0)], "\u{FFFD}x"),
            (&[(b"  ", false, 0), (b"\xe4", false, 0), (b"\xb8\xad", false, 0)], "中"),
        ];

        let mut raw_scratch = Vec::new();
        let mut ranges_scratch = Vec::new();
        for (idx, &(entries, text)) in cases.iter().enumerate() {
            let pending: Vec<Pending<'_>> = entries
                .iter()
                .enumerate()
                .map(|(i, &(bytes, silent, start))| Pending {
                    token: i as u32,
                    value: None,
                    start,
                    bytes,
                    silent,
                })
                .collect();
            let expected: Vec<(usize, bool)> = reference_byte_starts(&pending, text)
                .unwrap_or_else(|| pending.iter().map(|p| (p.start, p.silent)).collect());

            if pending.len() == 1 {
                let got = vec![single_token_start_and_silent(&pending[0], text)];
                assert_eq!(got, expected, "single-token case {idx} text={text:?}");
            }
            let meta = build_byte_ranges(&pending, text, &mut raw_scratch, &mut ranges_scratch);
            let mut source = 0usize;
            let mut range = 0usize;
            let got_multi: Vec<(usize, bool)> = pending
                .iter()
                .map(|p| {
                    if let Some((decoded_len, removed, stripped)) = meta {
                        while range < ranges_scratch.len() && ranges_scratch[range].0 <= source {
                            range += 1;
                        }
                        let start = ranges_scratch
                            .get(range)
                            .map_or(decoded_len, |r| r.1)
                            .saturating_sub(removed);
                        source += p.bytes.len();
                        (start, p.silent || p.bytes.is_empty() || source <= stripped)
                    } else {
                        (p.start, p.silent)
                    }
                })
                .collect();
            assert_eq!(got_multi, expected, "scratch case {idx} text={text:?}");
        }
    }

    #[test]
    #[ignore = "manual release benchmark (--release -- --ignored --nocapture)"]
    fn bench_token_spans_100k_tokens() {
        use std::hint::black_box;
        use std::time::Instant;

        let pieces = [
            " the",
            " function",
            " returns",
            " value",
            " café",
            " ==",
            " 42",
            " 世界\n",
        ];
        let frontend = crate::server::output::tests::frontend(&pieces);
        let value = |token: u32| TokenLogprobs {
            token,
            logprob: -0.25,
            top: vec![(token, -0.25)],
        };
        const TOKENS: usize = 100_000;

        for with_logprobs in [false, true] {
            let mut spans = TokenSpans::new(&frontend);
            let mut total_bytes = 0usize;
            let t0 = Instant::now();
            for i in 0..TOKENS {
                let tok = (i & 7) as u32;
                let lp = with_logprobs.then(|| value(tok));
                if let Some(span) = spans.push(tok, lp).unwrap() {
                    total_bytes += black_box(span.text.len());
                    black_box(span.tokens);
                }
            }
            let tail = spans.finish().unwrap();
            total_bytes += tail.text.len();
            let elapsed_ns = t0.elapsed().as_nanos() as f64 / TOKENS as f64;
            eprintln!(
                "BENCH token_spans push (100k mixed ASCII+UTF-8, logprobs={with_logprobs}): {elapsed_ns:.1} ns/tok total_bytes={total_bytes}"
            );
        }

        // Direct isolated attribution A/B: single-token fast path vs legacy reference_byte_starts
        let single_cases: Vec<(Pending<'_>, &str)> = pieces
            .iter()
            .enumerate()
            .map(|(i, p)| {
                (
                    Pending {
                        token: i as u32,
                        value: None,
                        start: 0,
                        bytes: p.as_bytes(),
                        silent: false,
                    },
                    *p,
                )
            })
            .collect();
        let t_ref = Instant::now();
        let mut acc_ref = 0usize;
        for i in 0..TOKENS {
            let (ref p, text) = single_cases[i & 7];
            if let Some(v) = reference_byte_starts(std::slice::from_ref(p), text) {
                acc_ref += black_box(v[0].0 + usize::from(v[0].1));
            }
        }
        let ref_ns = t_ref.elapsed().as_nanos() as f64 / TOKENS as f64;

        let t_fast = Instant::now();
        let mut acc_fast = 0usize;
        for i in 0..TOKENS {
            let (ref p, text) = single_cases[i & 7];
            let (start, silent) = single_token_start_and_silent(p, text);
            acc_fast += black_box(start + usize::from(silent));
        }
        let fast_ns = t_fast.elapsed().as_nanos() as f64 / TOKENS as f64;
        assert_eq!(acc_ref, acc_fast);
        eprintln!(
            "BENCH token_spans attribution single-token (100k): ref={ref_ns:.1} ns/tok fast={fast_ns:.1} ns/tok speedup={:.2}x",
            ref_ns / fast_ns
        );

        // Multi-token split UTF-8 attribution A/B: scratch reuse vs legacy reference_byte_starts
        let split_pending = [
            Pending { token: 0, value: None, start: 0, bytes: b"\xe4", silent: false },
            Pending { token: 1, value: None, start: 0, bytes: b"\xb8", silent: false },
            Pending { token: 2, value: None, start: 0, bytes: b"\xad", silent: false },
        ];
        let mut raw_scratch = Vec::new();
        let mut ranges_scratch = Vec::new();
        let t_mref = Instant::now();
        let mut acc_mref = 0usize;
        for _ in 0..TOKENS {
            if let Some(v) = reference_byte_starts(&split_pending, "中") {
                acc_mref += black_box(v.len());
            }
        }
        let mref_ns = t_mref.elapsed().as_nanos() as f64 / TOKENS as f64;

        let t_mfast = Instant::now();
        let mut acc_mfast = 0usize;
        for _ in 0..TOKENS {
            if let Some((decoded_len, _, _)) =
                build_byte_ranges(&split_pending, "中", &mut raw_scratch, &mut ranges_scratch)
            {
                acc_mfast += black_box(decoded_len);
            }
        }
        let mfast_ns = t_mfast.elapsed().as_nanos() as f64 / TOKENS as f64;
        eprintln!(
            "BENCH token_spans attribution multi-token split-UTF8 (100k): ref={mref_ns:.1} ns/tok scratch={mfast_ns:.1} ns/tok speedup={:.2}x (acc={acc_mref}/{acc_mfast})",
            mref_ns / mfast_ns
        );
    }
}
