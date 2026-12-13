/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use crate::{AdmissionError, Error, Result};

pub(super) struct TokenStops {
    sequences: Vec<Vec<u32>>,
    /// Single-token stop IDs (`seq.len() == 1`) checked via a bounded linear scan
    /// (<= 16 sequences) without touching `held`.
    single_tokens: Vec<u32>,
    /// First token ID of every multi-token stop sequence (`seq.len() >= 2`) so unbuffered
    /// non-prefix tokens bypass `held` push/drain and suffix scans.
    multi_starts: Vec<u32>,
    held: Vec<u32>,
}
impl TokenStops {
    pub fn validate(sequences: &[Vec<u32>], vocabulary: usize) -> Result<()> {
        if sequences.len() > 16
            || sequences.iter().any(|sequence| {
                sequence.is_empty()
                    || sequence.len() > 64
                    || sequence.iter().any(|token| *token as usize >= vocabulary)
            })
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "token stops allow at most sixteen nonempty sequences of at most 64 vocabulary IDs",
            ));
        }
        Ok(())
    }
    pub fn new(sequences: Vec<Vec<u32>>, vocabulary: usize) -> Result<Self> {
        Self::validate(&sequences, vocabulary)?;
        let mut single_tokens = Vec::new();
        let mut multi_starts = Vec::new();
        for sequence in &sequences {
            if sequence.len() == 1 {
                if !single_tokens.contains(&sequence[0]) {
                    single_tokens.push(sequence[0]);
                }
            } else if !multi_starts.contains(&sequence[0]) {
                multi_starts.push(sequence[0]);
            }
        }
        let held_cap = if multi_starts.is_empty() { 0 } else { 64 };
        Ok(Self {
            sequences,
            single_tokens,
            multi_starts,
            held: Vec::with_capacity(held_cap),
        })
    }
    pub fn push(&mut self, token: u32) -> (Vec<u32>, bool) {
        if self.sequences.is_empty() {
            return (vec![token], false);
        }
        if self.held.is_empty() {
            if self.single_tokens.contains(&token) {
                return (Vec::new(), true);
            }
            if !self.multi_starts.contains(&token) {
                return (vec![token], false);
            }
        }
        self.held.push(token);
        if let Some(length) = self
            .sequences
            .iter()
            .filter(|sequence| self.held.ends_with(sequence))
            .map(Vec::len)
            .max()
        {
            let visible = self.held.drain(..self.held.len() - length).collect();
            self.held.clear();
            return (visible, true);
        }
        let retain = self
            .sequences
            .iter()
            .filter(|sequence| sequence.len() > 1)
            .flat_map(|sequence| {
                (1..sequence.len().min(self.held.len() + 1))
                    .rev()
                    .filter(|length| self.held.ends_with(&sequence[..*length]))
                    .take(1)
            })
            .max()
            .unwrap_or(0);
        if retain == 0 {
            return (self.held.drain(..).collect(), false);
        }
        (self.held.drain(..self.held.len() - retain).collect(), false)
    }
    pub fn finish(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.held)
    }
}

pub(super) fn validate_strings(strings: &[String], token_stops: bool) -> Result<()> {
    if strings.len() > 4
        || strings.iter().any(String::is_empty)
        || strings.iter().map(String::len).sum::<usize>() > 4096
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "stop allows at most four nonempty strings totaling at most 4096 UTF-8 bytes",
        ));
    }
    if !strings.is_empty() && token_stops {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "stop cannot be combined with stop_token_ids or stop_token_sequences",
        ));
    }
    Ok(())
}

#[inline]
fn set_byte_bit(mask: &mut [u64; 4], byte: u8) {
    mask[(byte >> 6) as usize] |= 1u64 << (byte & 63);
}

#[inline]
fn has_byte_bit(mask: &[u64; 4], byte: u8) -> bool {
    (mask[(byte >> 6) as usize] & (1u64 << (byte & 63))) != 0
}

struct StringStops {
    strings: Vec<String>,
    /// 256-bit bitmap of the first UTF-8 byte of each stop string.
    first_bytes: [u64; 4],
    /// 256-bit bitmap of every byte that terminates a proper non-empty char-boundary prefix
    /// of any stop string.
    prefix_last_bytes: [u64; 4],
    /// Whether any stop string has a proper non-empty char-boundary prefix.
    has_prefixes: bool,
    held: String,
    matched: Option<String>,
}
impl StringStops {
    fn new(strings: Vec<String>) -> Result<Self> {
        validate_strings(&strings, false)?;
        let mut first_bytes = [0u64; 4];
        let mut prefix_last_bytes = [0u64; 4];
        let mut has_prefixes = false;
        for stop in &strings {
            if let Some(&first) = stop.as_bytes().first() {
                set_byte_bit(&mut first_bytes, first);
            }
            let bytes = stop.as_bytes();
            for (len, _) in stop.char_indices().skip(1) {
                set_byte_bit(&mut prefix_last_bytes, bytes[len - 1]);
                has_prefixes = true;
            }
        }
        Ok(Self {
            strings,
            first_bytes,
            prefix_last_bytes,
            has_prefixes,
            held: String::new(),
            matched: None,
        })
    }

    fn push_impl(&mut self, text: &str, out: Option<&mut String>) -> (usize, bool) {
        if self.matched.is_some() {
            return (0, true);
        }
        if self.strings.is_empty() {
            if let Some(buf) = out {
                buf.push_str(text);
            }
            return (text.len(), false);
        }
        // Fast path: when no prefix is buffered and `text` contains no stop start byte, neither
        // a full stop nor a proper stop prefix can begin anywhere in `text`.
        if self.held.is_empty()
            && !text
                .as_bytes()
                .iter()
                .any(|&b| has_byte_bit(&self.first_bytes, b))
        {
            if let Some(buf) = out {
                buf.push_str(text);
            }
            return (text.len(), false);
        }
        self.held.push_str(text);
        if let Some((_, at, matched)) = self
            .strings
            .iter()
            .enumerate()
            .filter_map(|(i, stop)| self.held.find(stop).map(|at| (at + stop.len(), at, i)))
            .min()
        {
            if let Some(buf) = out {
                buf.push_str(&self.held[..at]);
            }
            self.held.clear();
            self.matched = Some(self.strings[matched].clone());
            return (at, true);
        }
        let retain = if !self.has_prefixes
            || !self
                .held
                .as_bytes()
                .last()
                .is_some_and(|&b| has_byte_bit(&self.prefix_last_bytes, b))
        {
            0
        } else {
            let held_len = self.held.len();
            let last_byte = self.held.as_bytes()[held_len - 1];
            let mut best = 0usize;
            for stop in &self.strings {
                let limit = held_len.min(stop.len().saturating_sub(1));
                if limit <= best {
                    continue;
                }
                let mut boundary = limit;
                while boundary > best && !stop.is_char_boundary(boundary) {
                    boundary -= 1;
                }
                if boundary <= best {
                    continue;
                }
                let stop_bytes = stop.as_bytes();
                if stop_bytes[boundary - 1] == last_byte && self.held.ends_with(&stop[..boundary]) {
                    best = boundary;
                    continue;
                }
                for (length, _) in stop[..boundary].char_indices().rev() {
                    if length <= best {
                        break;
                    }
                    if stop_bytes[length - 1] == last_byte && self.held.ends_with(&stop[..length]) {
                        best = length;
                        break;
                    }
                }
            }
            best
        };
        let visible_len = self.held.len() - retain;
        if let Some(buf) = out {
            buf.push_str(&self.held[..visible_len]);
        }
        if retain == 0 {
            self.held.clear();
        } else {
            self.held.drain(..visible_len);
        }
        (visible_len, false)
    }

    #[inline]
    fn push_len(&mut self, text: &str) -> (usize, bool) {
        self.push_impl(text, None)
    }

    #[inline]
    fn finish_len(&mut self) -> usize {
        let len = self.held.len();
        self.held.clear();
        len
    }

    #[cfg(test)]
    fn push(&mut self, text: &str) -> (String, bool) {
        let mut visible = String::new();
        let (_, matched) = self.push_impl(text, Some(&mut visible));
        (visible, matched)
    }

    #[cfg(test)]
    fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

struct Span {
    tokens: Vec<u32>,
    text: String,
    entries: Vec<(usize, super::token_spans::ReturnedLogprob)>,
}

pub(super) struct TextStops<'a> {
    decoder: crate::frontend::IncrementalDecoder<'a>,
    tracked: Option<super::token_spans::TokenSpans<'a>>,
    pending_entries: Vec<(usize, super::token_spans::ReturnedLogprob)>,
    stops: StringStops,
    pending_tokens: Vec<u32>,
    spans: std::collections::VecDeque<Span>,
    visible_bytes: usize,
}
impl<'a> TextStops<'a> {
    pub fn matched(&self) -> Option<&str> {
        self.stops.matched.as_deref()
    }
    pub fn new(frontend: &'a crate::frontend::Frontend, strings: Vec<String>) -> Result<Self> {
        Ok(Self {
            decoder: frontend.incremental_decoder(false),
            tracked: None,
            pending_entries: vec![],
            stops: StringStops::new(strings)?,
            pending_tokens: Vec::new(),
            spans: std::collections::VecDeque::new(),
            visible_bytes: 0,
        })
    }
    pub fn track(&mut self, frontend: &'a crate::frontend::Frontend) {
        self.tracked = Some(super::token_spans::TokenSpans::new(frontend));
    }
    pub fn push_logprob(
        &mut self,
        token: u32,
        value: crate::execution::TokenLogprobs,
        silent: bool,
    ) -> Result<(Vec<crate::output::Piece>, bool)> {
        self.push_tracked(token, Some(value), silent)
    }
    fn push_tracked(
        &mut self,
        token: u32,
        value: Option<crate::execution::TokenLogprobs>,
        silent: bool,
    ) -> Result<(Vec<crate::output::Piece>, bool)> {
        let tracked = self
            .tracked
            .as_mut()
            .ok_or("logprob stop decoder was not initialized")?;
        let span = if silent {
            tracked.silent(token, value)
        } else {
            tracked.push(token, value)?
        };
        Ok(span.map_or((vec![], false), |span| self.accept_span(span, false)))
    }
    fn accept_span(&mut self, span: super::token_spans::Span, finish: bool) -> (Vec<crate::output::Piece>, bool) {
        let silent = !span.tokens.is_empty()
            && span.tokens.iter().all(|token| token.logprob.as_ref().is_some_and(|e| e.silent));
        for token in span.tokens {
            self.pending_tokens.push(token.token);
            if let Some(entry) = token.logprob {
                self.pending_entries.push((token.start, entry));
            }
        }
        if silent && span.text.is_empty() {
            self.spans.push_back(Span {
                text: String::new(), tokens: std::mem::take(&mut self.pending_tokens),
                entries: std::mem::take(&mut self.pending_entries),
            });
        }
        self.accept_text(span.text, finish)
    }
    pub fn push(&mut self, token: u32) -> Result<(Vec<crate::output::Piece>, bool)> {
        if self.tracked.is_some() {
            return self.push_tracked(token, None, false);
        }
        self.pending_tokens.push(token);
        let text = self.decoder.push(&[token])?;
        Ok(self.accept_text(text.unwrap_or_default(), false))
    }
    pub fn finish(&mut self, eos: Option<u32>) -> Result<(Vec<crate::output::Piece>, bool)> {
        let (mut pieces, matched) = if let Some(tracked) = &mut self.tracked {
            let span = tracked.finish()?;
            self.accept_span(span, true)
        } else {
            let text = self.decoder.finish()?;
            self.accept_text(text, true)
        };
        if !matched {
            pieces.extend(self.pending_entries.drain(..).map(|(_, entry)| crate::output::Piece::Logprob(entry)));
            pieces.extend(
                self.pending_tokens
                    .drain(..)
                    .map(crate::output::Piece::Token),
            );
            pieces.extend(eos.map(crate::output::Piece::Token));
        }
        Ok((pieces, matched))
    }
    fn accept_text(&mut self, text: String, finish: bool) -> (Vec<crate::output::Piece>, bool) {
        use crate::output::Piece;
        let (visible_len, matched) = self.stops.push_len(&text);
        // Fast path: no buffered spans/prefixes and this entire chunk is immediately visible.
        // Emit directly without pushing/popping `self.spans` or stealing `pending_tokens`'s buffer.
        if !matched
            && self.spans.is_empty()
            && self.visible_bytes == 0
            && self.stops.held.is_empty()
            && visible_len == text.len()
        {
            if text.is_empty() {
                return (Vec::new(), false);
            }
            let mut pieces =
                Vec::with_capacity(self.pending_entries.len() + self.pending_tokens.len() + 1);
            pieces.extend(
                self.pending_entries
                    .drain(..)
                    .map(|(_, entry)| Piece::Logprob(entry)),
            );
            pieces.extend(self.pending_tokens.drain(..).map(Piece::Token));
            pieces.push(Piece::Text(text));
            return (pieces, false);
        }
        self.visible_bytes += visible_len;
        if !text.is_empty() {
            self.spans.push_back(Span {
                tokens: std::mem::take(&mut self.pending_tokens),
                entries: std::mem::take(&mut self.pending_entries),
                text,
            });
        }
        if finish && !matched {
            self.visible_bytes += self.stops.finish_len();
        }
        let mut pieces = Vec::new();
        while self
            .spans
            .front()
            .is_some_and(|span| span.text.len() <= self.visible_bytes)
        {
            let span = self.spans.pop_front().unwrap();
            self.visible_bytes -= span.text.len();
            pieces.extend(span.entries.into_iter().map(|(_, entry)| Piece::Logprob(entry)));
            pieces.extend(span.tokens.into_iter().map(Piece::Token));
            pieces.push(Piece::Text(span.text));
        }
        if matched {
            // A clipped token cannot act as a whole-token protocol control.
            if let Some(span) = self.spans.front() {
                let mut discarded = false;
                for (start, entry) in &span.entries {
                    if *start < self.visible_bytes || (entry.silent && !discarded) {
                        pieces.push(Piece::Logprob(entry.clone()));
                    } else {
                        discarded = true;
                    }
                }
                if self.visible_bytes != 0 {
                    pieces.push(Piece::Text(span.text[..self.visible_bytes].to_owned()));
                }
            }
            self.visible_bytes = 0;
            self.pending_tokens.clear();
            self.pending_entries.clear();
            self.spans.clear();
        }
        (pieces, matched)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_stop_admission_has_typed_errors() {
        assert!(matches!(
            TokenStops::new(vec![vec![]], 10).err().unwrap(),
            Error::Admission(AdmissionError::Invalid(_))
        ));
        assert!(matches!(
            validate_strings(&[String::new()], false).unwrap_err(),
            Error::Admission(AdmissionError::Invalid(_))
        ));
        assert!(matches!(
            validate_strings(&["end".into()], true).unwrap_err(),
            Error::Admission(AdmissionError::Invalid(_))
        ));
    }

    #[test]
    fn overlapping_stop_prefixes_are_held_without_losing_ordinary_tokens() {
        let mut stops = TokenStops::new(vec![vec![1, 2, 3], vec![2, 4]], 248320).unwrap();
        assert_eq!(stops.push(9), (vec![9], false));
        assert_eq!(stops.push(1), (vec![], false));
        assert_eq!(stops.push(2), (vec![], false));
        assert_eq!(stops.push(4), (vec![1], true));
        assert!(stops.finish().is_empty());
    }
    #[test]
    fn terminal_flush_preserves_an_unfinished_stop_prefix() {
        let mut stops = TokenStops::new(vec![vec![1, 2, 3]], 248320).unwrap();
        assert_eq!(stops.push(1), (vec![], false));
        assert_eq!(stops.finish(), vec![1]);
    }
}

#[cfg(test)]
pub(super) mod string_tests {
    use super::*;
    use crate::frontend::{Asset, Frontend, FrontendAssets};
    use sha2::{Digest, Sha256};

    pub(crate) fn frontend() -> Frontend {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "flare-stop-tokenizer-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        let vocab: tokenizers::models::bpe::Vocab = [
            "before", "ENDafter", "<0xE4>", "<0xB8>", "<0x96>", "<0xE7>", "<0x95>", "<0x8C>", "x",
            "ST", "OP", "<0xEF>", "<0xBF>", "<0xBD>",
        ]
        .into_iter()
        .enumerate()
        .map(|(i, t)| (t.to_owned(), i as u32))
        .collect();
        let model = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap();
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer.with_decoder(Some(tokenizers::decoders::sequence::Sequence::new(vec![
            tokenizers::decoders::byte_fallback::ByteFallback::default().into(),
            tokenizers::decoders::fuse::Fuse::default().into(),
        ])));
        let asset = |name: &str, bytes: &[u8]| {
            let path = root.join(name);
            std::fs::write(&path, bytes).unwrap();
            Asset {
                range: None,
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
            }
        };
        let result = Frontend::load(
            FrontendAssets {
                tokenizer: asset(
                    "tokenizer.json",
                    tokenizer.to_string(false).unwrap().as_bytes(),
                ),
                tokens: Default::default(),
                chat_template: Some(asset("chat_template.jinja", b"{% mark %}{{ messages[0].content }}")),
            },
            Default::default(),
        )
        .unwrap();
        std::fs::remove_dir_all(root).unwrap();
        result
    }

    #[test]
    fn first_stop_wins_inside_a_token_and_overlapping_prefixes_are_held() {
        for splits in [vec!["abcSTOPtailEND"], vec!["a", "bcST", "OPtailEND"]] {
            let mut stops =
                StringStops::new(vec!["END".into(), "STOP".into(), "STORK".into()]).unwrap();
            let mut visible = String::new();
            let mut matched = false;
            for piece in splits {
                let (text, hit) = stops.push(piece);
                visible.push_str(&text);
                matched |= hit;
            }
            assert_eq!(visible, "abc");
            assert!(matched);
            assert_eq!(stops.matched.as_deref(), Some("STOP"));
            assert_eq!(stops.push("more"), (String::new(), true));
            assert_eq!(stops.finish(), "");
        }
        let mut stops = StringStops::new(vec!["abc".into(), "bX".into()]).unwrap();
        assert_eq!(stops.push("ab"), (String::new(), false));
        assert_eq!(stops.push("Xafter"), ("a".into(), true));
    }

    #[test]
    fn every_utf8_chunk_boundary_preserves_visible_prefix_and_unmatched_suffix() {
        let full = "café 世界ENDdiscard";
        for split in full.char_indices().map(|(at, _)| at) {
            let mut stops = StringStops::new(vec!["世界END".into(), "é!".into()]).unwrap();
            let (a, _) = stops.push(&full[..split]);
            let (b, hit) = stops.push(&full[split..]);
            assert!(hit);
            assert_eq!(a + &b, "café ");
            assert_eq!(stops.matched.as_deref(), Some("世界END"));
        }
        let mut stops = StringStops::new(vec!["世界END".into()]).unwrap();
        assert_eq!(stops.push("ok世界EN"), ("ok".into(), false));
        assert_eq!(stops.finish(), "世界EN");
    }

    fn text(pieces: Vec<crate::output::Piece>) -> String {
        pieces
            .into_iter()
            .filter_map(|piece| match piece {
                crate::output::Piece::Text(text) => Some(text),
                _ => None,
            })
            .collect()
    }
    fn push_text(stops: &mut TextStops<'_>, token: u32) -> (String, bool) {
        let (pieces, matched) = stops.push(token).unwrap();
        (text(pieces), matched)
    }
    fn finish_text(stops: &mut TextStops<'_>) -> (String, bool) {
        let (pieces, matched) = stops.finish(None).unwrap();
        (text(pieces), matched)
    }

    #[test]
    fn incremental_decoder_handles_split_utf8_and_subtoken_stops() {
        let frontend = frontend();
        let mut stops = TextStops::new(&frontend, vec!["世界".into()]).unwrap();
        assert_eq!(push_text(&mut stops, 0), ("before".into(), false));
        for token in [2, 3, 4, 5, 6] {
            assert_eq!(push_text(&mut stops, token), (String::new(), false));
        }
        assert_eq!(push_text(&mut stops, 7), (String::new(), true));
        assert_eq!(finish_text(&mut stops), (String::new(), true));
        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        assert_eq!(push_text(&mut stops, 0), ("before".into(), false));
        assert_eq!(push_text(&mut stops, 1), (String::new(), true));
        let mut stops = TextStops::new(&frontend, vec!["STOP".into()]).unwrap();
        assert_eq!(push_text(&mut stops, 9), (String::new(), false));
        assert_eq!(finish_text(&mut stops), ("ST".into(), false));
        let mut stops = TextStops::new(&frontend, vec!["\u{fffd}".into()]).unwrap();
        assert_eq!(push_text(&mut stops, 2), (String::new(), false));
        assert_eq!(finish_text(&mut stops), (String::new(), true));
    }

    #[test]
    fn invalid_or_incompatible_stop_contracts_are_rejected() {
        for values in [
            vec![String::new()],
            vec!["a".into(); 5],
            vec!["x".repeat(4097)],
        ] {
            assert!(validate_strings(&values, false).is_err());
        }
        assert!(validate_strings(&["STOP".into()], true).is_err());
        assert!(validate_strings(&["STOP".into()], false).is_ok());
        assert!(validate_strings(&[], true).is_ok());
    }
    #[test]
    fn held_spans_release_before_later_token_controls_and_clipped_tokens_have_no_control() {
        use crate::output::Piece::{Text, Token};
        let frontend =
            crate::server::output::tests::frontend(&["beforeST", "<control>", "visibleENDhidden"]);
        let mut stops = TextStops::new(&frontend, vec!["STOP".into()]).unwrap();
        assert_eq!(stops.push(0).unwrap(), (vec![], false));
        assert_eq!(
            stops.push(1).unwrap(),
            (
                vec![
                    Token(0),
                    Text("beforeST".into()),
                    Token(1),
                    Text("<control>".into())
                ],
                false
            )
        );
        assert_eq!(stops.finish(Some(99)).unwrap(), (vec![Token(99)], false));
        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        assert_eq!(stops.push(2).unwrap(), (vec![Text("visible".into())], true));
        assert_eq!(stops.finish(Some(99)).unwrap(), (vec![], true));
    }
    #[test]
    fn first_completed_overlap_is_independent_of_every_chunk_partition() {
        let input = "abcdef";
        for split_bits in 0..(1 << (input.len() - 1)) {
            let mut stops = StringStops::new(vec!["abcdef".into(), "bc".into()]).unwrap();
            let mut start = 0;
            let mut output = String::new();
            let mut matched = false;
            for end in 1..=input.len() {
                if end == input.len() || split_bits & (1 << (end - 1)) != 0 {
                    let (text, hit) = stops.push(&input[start..end]);
                    output.push_str(&text);
                    matched |= hit;
                    start = end;
                }
            }
            assert!(matched);
            assert_eq!(output, "a", "partition {split_bits}");
        }
        let mut stops = StringStops::new(vec!["bc".into(), "abc".into()]).unwrap();
        assert_eq!(stops.push("abc"), (String::new(), true));
    }

    #[test]
    fn token_stops_fast_paths_match_reference_across_empty_single_and_multi_sequences() {
        let reference = |seqs: &[Vec<u32>], input: &[u32]| -> (Vec<u32>, bool) {
            let mut held = Vec::new();
            let mut out = Vec::new();
            for &tok in input {
                held.push(tok);
                if let Some(len) = seqs
                    .iter()
                    .filter(|s| held.ends_with(s))
                    .map(Vec::len)
                    .max()
                {
                    out.extend(held.drain(..held.len() - len));
                    held.clear();
                    return (out, true);
                }
                let retain = seqs
                    .iter()
                    .flat_map(|s| {
                        (1..s.len())
                            .rev()
                            .filter(|l| held.ends_with(&s[..*l]))
                            .take(1)
                    })
                    .max()
                    .unwrap_or(0);
                out.extend(held.drain(..held.len() - retain));
            }
            out.extend(held);
            (out, false)
        };

        let cases: &[(&[Vec<u32>], &[u32])] = &[
            (&[], &[1, 2, 3, 4, 5]),
            (&[vec![7], vec![9]], &[1, 2, 7, 3]),
            (&[vec![7], vec![7, 8]], &[1, 7, 8]),
            (&[vec![1, 2, 3], vec![2, 4], vec![5]], &[9, 1, 2, 9, 1, 2, 4, 5]),
            (&[vec![1, 2, 3], vec![1, 2, 4]], &[1, 2, 5, 1, 2]),
        ];
        for &(seqs, input) in cases {
            let mut stops = TokenStops::new(seqs.to_vec(), 100).unwrap();
            let mut out = Vec::new();
            let mut hit = false;
            for &tok in input {
                let (vis, m) = stops.push(tok);
                out.extend(vis);
                if m {
                    hit = true;
                    break;
                }
            }
            if !hit {
                out.extend(stops.finish());
            }
            assert_eq!((out, hit), reference(seqs, input), "mismatch for seqs={seqs:?}");
        }
    }

    #[test]
    fn string_stops_fast_paths_match_reference_on_long_unicode_and_overlapping_stops() {
        let long_stop = "x".repeat(512) + "END";
        let stop_sets = [
            vec![],
            vec!["a".into()],
            vec!["\nObservation:".into(), "\nUser:".into(), "```".into(), "<|eot|>".into()],
            vec!["世界END".into(), "世界".into(), "é!".into()],
            vec![long_stop, "xx!".into()],
        ];
        let chunks = [
            "plain ", "text ", "with ", "no ", "matches\n", "Us", "er", " nope ",
            "``", "x", "世界", "E", "N", "D", " tail", "\nUser:", "after",
        ];
        for set in stop_sets {
            // Reference implementation (unoptimized linear scan).
            let mut ref_held = String::new();
            let mut ref_matched: Option<String> = None;
            let mut ref_out = String::new();
            let mut ref_hit = false;

            let mut fast = StringStops::new(set.clone()).unwrap();
            let mut fast_out = String::new();
            let mut fast_hit = false;

            for chunk in chunks {
                let (fv, fh) = fast.push(chunk);
                fast_out.push_str(&fv);
                fast_hit |= fh;

                if ref_matched.is_some() {
                    ref_hit = true;
                    continue;
                }
                ref_held.push_str(chunk);
                if let Some((_, at, idx)) = set
                    .iter()
                    .enumerate()
                    .filter_map(|(i, s)| ref_held.find(s).map(|at| (at + s.len(), at, i)))
                    .min()
                {
                    ref_out.push_str(&ref_held[..at]);
                    ref_held.clear();
                    ref_matched = Some(set[idx].clone());
                    ref_hit = true;
                } else {
                    let retain = set
                        .iter()
                        .flat_map(|s| {
                            s.char_indices()
                                .skip(1)
                                .map(|(l, _)| l)
                                .filter(|l| ref_held.ends_with(&s[..*l]))
                        })
                        .max()
                        .unwrap_or(0);
                    let drained: String = ref_held.drain(..ref_held.len() - retain).collect();
                    ref_out.push_str(&drained);
                }
            }
            fast_out.push_str(&fast.finish());
            ref_out.push_str(&ref_held);
            assert_eq!(fast_out, ref_out, "visible mismatch for set={set:?}");
            assert_eq!(fast_hit, ref_hit, "hit mismatch for set={set:?}");
            assert_eq!(fast.matched, ref_matched, "matched mismatch for set={set:?}");
        }
    }

    #[test]
    fn text_stops_accept_text_fast_path_matches_span_path_with_pending_entries() {
        use crate::execution::TokenLogprobs;
        use crate::output::Piece;
        use crate::server::token_spans::ReturnedLogprob;

        fn accept_text_span_path(
            ts: &mut TextStops<'_>,
            text: String,
            finish: bool,
        ) -> (Vec<Piece>, bool) {
            let (visible_len, matched) = ts.stops.push_len(&text);
            ts.visible_bytes += visible_len;
            if !text.is_empty() {
                ts.spans.push_back(Span {
                    tokens: std::mem::take(&mut ts.pending_tokens),
                    entries: std::mem::take(&mut ts.pending_entries),
                    text,
                });
            }
            if finish && !matched {
                ts.visible_bytes += ts.stops.finish_len();
            }
            let mut pieces = Vec::new();
            while ts
                .spans
                .front()
                .is_some_and(|span| span.text.len() <= ts.visible_bytes)
            {
                let span = ts.spans.pop_front().unwrap();
                ts.visible_bytes -= span.text.len();
                pieces.extend(span.entries.into_iter().map(|(_, entry)| Piece::Logprob(entry)));
                pieces.extend(span.tokens.into_iter().map(Piece::Token));
                pieces.push(Piece::Text(span.text));
            }
            if matched {
                if let Some(span) = ts.spans.front() {
                    let mut discarded = false;
                    for (start, entry) in &span.entries {
                        if *start < ts.visible_bytes || (entry.silent && !discarded) {
                            pieces.push(Piece::Logprob(entry.clone()));
                        } else {
                            discarded = true;
                        }
                    }
                    if ts.visible_bytes != 0 {
                        pieces.push(Piece::Text(span.text[..ts.visible_bytes].to_owned()));
                    }
                }
                ts.visible_bytes = 0;
                ts.pending_tokens.clear();
                ts.pending_entries.clear();
                ts.spans.clear();
            }
            (pieces, matched)
        }

        let frontend = frontend();
        let mk_entry = |tok: u32, start: usize, silent: bool| ReturnedLogprob {
            value: TokenLogprobs {
                token: tok,
                logprob: -0.5,
                top: vec![(tok, -0.5)],
            },
            start,
            text_offset: start,
            silent,
        };

        let scripts: &[(&[&str], &[(&[u32], &[(usize, u32, bool)], &str, bool)])] = &[
            // Exercises fast path with queued pending_entries + pending_tokens, empty chunks,
            // partial prefix hold, flush, and finish.
            (
                &["END", "café", "\nUser:"],
                &[
                    (&[10], &[(0, 10, false)], "hello ", false),
                    (&[11], &[(0, 11, true)], "", false),
                    (&[12], &[(0, 12, false)], "world", false),
                    (&[13], &[(0, 13, false)], "E", false),
                    (&[14], &[(0, 14, false)], "x", false),
                    (&[15], &[(0, 15, false)], "caf", false),
                    (&[], &[], "", true),
                ],
            ),
            // Exercises fast path -> partial hold -> match with logprob clipping.
            (
                &["END", "STOP"],
                &[
                    (&[1, 2], &[(0, 1, true), (0, 2, false)], "alpha ", false),
                    (&[3], &[(0, 3, false)], "EN", false),
                    (&[4], &[(0, 4, false)], "D!", false),
                    (&[5], &[(0, 5, false)], "after", false),
                ],
            ),
            // Exercises clean fast path terminating directly on finish=true.
            (
                &["ZZZ"],
                &[
                    (&[7], &[(0, 7, false)], "clean", false),
                    (&[8], &[(0, 8, false)], " tail", true),
                ],
            ),
        ];

        for (case_idx, &(stops, steps)) in scripts.iter().enumerate() {
            let stop_vec: Vec<String> = stops.iter().map(|s| (*s).to_owned()).collect();
            let mut fast = TextStops::new(&frontend, stop_vec.clone()).unwrap();
            let mut slow = TextStops::new(&frontend, stop_vec).unwrap();
            for (step_idx, &(toks, entries, text, finish)) in steps.iter().enumerate() {
                fast.pending_tokens.extend_from_slice(toks);
                slow.pending_tokens.extend_from_slice(toks);
                for &(start, tok, silent) in entries {
                    fast.pending_entries.push((start, mk_entry(tok, start, silent)));
                    slow.pending_entries.push((start, mk_entry(tok, start, silent)));
                }
                let fast_out = fast.accept_text(text.to_owned(), finish);
                let slow_out = accept_text_span_path(&mut slow, text.to_owned(), finish);
                assert_eq!(
                    fast_out, slow_out,
                    "accept_text output mismatch case={case_idx} step={step_idx}"
                );
                assert_eq!(fast.visible_bytes, slow.visible_bytes);
                assert_eq!(fast.stops.held, slow.stops.held);
                assert_eq!(fast.stops.matched, slow.stops.matched);
                assert_eq!(fast.spans.len(), slow.spans.len());
                assert_eq!(fast.pending_tokens, slow.pending_tokens);
                assert_eq!(fast.pending_entries, slow.pending_entries);
            }
        }
    }

    #[test]
    #[ignore = "manual release benchmark (--release -- --ignored --nocapture)"]
    fn bench_stops_100k_tokens() {
        use std::hint::black_box;
        use std::time::Instant;

        const N: usize = 100_000;

        // 1. TokenStops: empty (99% of requests), single-token stops, and multi-token stops.
        let mut ts_empty = TokenStops::new(vec![], 129_280).unwrap();
        let t0 = Instant::now();
        for i in 0..N {
            let (v, m) = ts_empty.push((i % 1000) as u32 + 100);
            black_box((v.len(), m));
        }
        let ts_empty_ns = t0.elapsed().as_nanos() as f64 / N as f64;

        let mut ts_single = TokenStops::new(vec![vec![1], vec![2], vec![3], vec![4]], 129_280).unwrap();
        let t1 = Instant::now();
        for i in 0..N {
            let (v, m) = ts_single.push((i % 1000) as u32 + 100);
            black_box((v.len(), m));
        }
        let ts_single_ns = t1.elapsed().as_nanos() as f64 / N as f64;

        let mut ts_multi = TokenStops::new(
            vec![vec![10, 20, 30], vec![11, 21, 31], vec![12, 22], vec![13, 23, 33, 43]],
            129_280,
        )
        .unwrap();
        let t2 = Instant::now();
        for i in 0..N {
            let (v, m) = ts_multi.push((i % 1000) as u32 + 100);
            black_box((v.len(), m));
        }
        let ts_multi_ns = t2.elapsed().as_nanos() as f64 / N as f64;

        // 2. TextStops with 4 realistic agentic stop strings across 100k tokens.
        let pieces = [
            "fn ", "solve", "(input: ", "&str", ") -> ", "String", " {\n",
            "    let ", "out = ", "input", ".trim()", ".to_owned();\n",
            "    out\n", "}\n", "The ", "patch ", "passes ", "every ", "check. ",
            "``", "x ", "<div", "> ", "\nNote: ", "done ",
        ];
        let frontend = crate::server::output::tests::frontend(&pieces);
        let agent_stops = vec![
            "\nObservation:".to_owned(),
            "\nUser:".to_owned(),
            "```".to_owned(),
            "<|endoftext|>".to_owned(),
        ];
        let mut text_stops = TextStops::new(&frontend, agent_stops).unwrap();
        let mut total_pieces = 0usize;
        let t3 = Instant::now();
        for i in 0..N {
            let (pcs, matched) = text_stops.push((i % pieces.len()) as u32).unwrap();
            assert!(!matched);
            total_pieces += pcs.len();
        }
        let text_stops_ns = t3.elapsed().as_nanos() as f64 / N as f64;
        black_box(total_pieces);

        // 3. TextStops with 4 long (1000-byte) stop strings (valid up to 4096 bytes total).
        let long_stops = vec![
            format!("\n{}", "a".repeat(999)),
            format!("`{}", "b".repeat(999)),
            format!("<{}", "c".repeat(999)),
            format!("|{}", "d".repeat(999)),
        ];
        let mut long_text_stops = TextStops::new(&frontend, long_stops).unwrap();
        let t4 = Instant::now();
        for i in 0..20_000usize {
            let (pcs, matched) = long_text_stops.push((i % pieces.len()) as u32).unwrap();
            assert!(!matched);
            black_box(pcs.len());
        }
        let long_stops_ns = t4.elapsed().as_nanos() as f64 / 20_000.0;

        eprintln!(
            "BENCH stops: token_empty={ts_empty_ns:.1} ns/tok | token_single4={ts_single_ns:.1} ns/tok | token_multi4={ts_multi_ns:.1} ns/tok | text_agent4={text_stops_ns:.1} ns/tok (pieces={total_pieces}) | text_long4x1k={long_stops_ns:.1} ns/tok"
        );
    }
}
