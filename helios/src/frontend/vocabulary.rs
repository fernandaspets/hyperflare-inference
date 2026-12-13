/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Token bytes before UTF-8 replacement and stream-boundary whitespace cleanup.

use crate::Result;
use tokenizers::{AddedVocabulary, Decoder, Model, Tokenizer, decoders::DecoderWrapper};

/// Flat packed byte table for every token ID in `0..vocab_size`.
///
/// Stores all token payloads contiguously in `bytes` indexed by `offsets` (`vocab_size + 1`
/// entries), replacing `vocab_size` individual heap `Vec<u8>` allocations with two dense
/// buffers for faster lazy initialization and better lookup cache locality.
pub(super) struct VocabularyBytes {
    bytes: Vec<u8>,
    /// Length `vocab_size + 1`: token `id` spans `bytes[offsets[id]..offsets[id + 1]]`.
    offsets: Vec<u32>,
}

/// Maximum dense token ID space eligible for [`ByteLevelDecoderTable`].
const MAX_BYTE_LEVEL_TABLE_TOKENS: usize = 4_000_000;

/// Compact flat lookup table for pure `ByteLevel` tokenizers (`DeepSeek`, `Qwen`,
/// `Llama-3`, `GPT-2`) that decodes token IDs directly to raw bytes without calling
/// `tokenizers::Tokenizer::decode` twice per streaming step.
///
/// Built lazily once per [`super::Frontend`] and shared immutably across all active
/// decoding streams. Exact byte-for-byte parity with `tokenizers::decoders::byte_level::ByteLevel`
/// is preserved for every token ID, including non-alphabet added tokens (falling back
/// to raw UTF-8 bytes when any character is outside GPT-2's 256-char alphabet),
/// special-token filtering, and out-of-vocabulary IDs.
pub(super) struct ByteLevelDecoderTable {
    bytes: Vec<u8>,
    /// Length `table_len + 1`: token `id` spans `bytes[offsets[id]..offsets[id + 1]]`.
    offsets: Vec<u32>,
    /// Bitset marking token IDs whose string is flagged special in `AddedVocabulary`.
    special: Vec<u64>,
    has_special: bool,
}

/// Sound length + first-byte pre-filter for `AddedVocabulary::is_special_token`.
///
/// Every entry in `AddedVocabulary::special_tokens_set` is non-empty and corresponds to the
/// `content` of an `AddedToken` present in `get_added_tokens_decoder()`, so rejecting tokens
/// outside `[min_len, max_len]` or whose leading byte is absent skips >99% of hash probes on
/// full vocabularies with zero false negatives.
struct SpecialTokenFilter {
    has_any: bool,
    min_len: usize,
    max_len: usize,
    first_bytes: [u64; 4],
}

impl SpecialTokenFilter {
    fn from_added(added: &AddedVocabulary) -> Self {
        let mut filter = Self {
            has_any: false,
            min_len: usize::MAX,
            max_len: 0,
            first_bytes: [0u64; 4],
        };
        for token in added.get_added_tokens_decoder().values() {
            if !token.content.is_empty() && added.is_special_token(&token.content) {
                filter.has_any = true;
                let len = token.content.len();
                filter.min_len = filter.min_len.min(len);
                filter.max_len = filter.max_len.max(len);
                let b = token.content.as_bytes()[0];
                filter.first_bytes[(b >> 6) as usize] |= 1u64 << (b & 63);
            }
        }
        filter
    }

    #[inline]
    fn may_be_special(&self, token: &str) -> bool {
        if !self.has_any {
            return false;
        }
        let len = token.len();
        if len < self.min_len || len > self.max_len {
            return false;
        }
        let b = token.as_bytes()[0];
        ((self.first_bytes[(b >> 6) as usize] >> (b & 63)) & 1) != 0
    }
}

/// Returns `Some((min_id, max_id))` across all keys in `added_decoder`, or `None` when empty.
fn added_id_bounds(added: &AddedVocabulary) -> Option<(u32, u32)> {
    let mut min_id = u32::MAX;
    let mut max_id = 0u32;
    let mut any = false;
    for &id in added.get_added_tokens_decoder().keys() {
        any = true;
        min_id = min_id.min(id);
        max_id = max_id.max(id);
    }
    any.then_some((min_id, max_id))
}

#[inline]
fn shrink_if_excess(bytes: &mut Vec<u8>) {
    if bytes.capacity().saturating_sub(bytes.len()) > bytes.len() / 4 {
        bytes.shrink_to_fit();
    }
}

impl ByteLevelDecoderTable {
    pub(super) fn from_tokenizer(tokenizer: &Tokenizer) -> Option<Self> {
        if !is_pure_byte_level_decoder(tokenizer.get_decoder()) {
            return None;
        }
        let added = tokenizer.get_added_vocabulary();
        let added_decoder = added.get_added_tokens_decoder();
        let added_bounds = added_id_bounds(added);
        let added_max_plus_one = added_bounds
            .and_then(|(_, max_id)| (max_id as usize).checked_add(1))
            .unwrap_or(0);
        let dense_len = tokenizer.get_vocab_size(true).max(added_max_plus_one);
        if dense_len > MAX_BYTE_LEVEL_TABLE_TOKENS {
            return None;
        }

        let char_to_byte = build_byte_level_reverse_lut();
        let special_filter = SpecialTokenFilter::from_added(added);
        let model = tokenizer.get_model();
        let expected_model = model.get_vocab_size();

        // Fast dense streaming pass: avoids cloning `tokenizer.get_vocab(false)`'s full
        // `HashMap<String, u32>` and allocating a `Vec<Option<String>>` table when all base
        // model IDs fall inside `0..dense_len` (standard for DeepSeek, Qwen, Llama, GPT-2).
        let mut bytes = Vec::with_capacity(dense_len.saturating_mul(8));
        let mut offsets = Vec::with_capacity(dense_len + 1);
        let mut special = vec![0u64; dense_len.div_ceil(64)];
        let mut has_special = false;
        let mut model_found = 0usize;
        offsets.push(0);

        for idx in 0..dense_len {
            let id = idx as u32;
            let in_added = added_bounds.is_some_and(|(lo, hi)| {
                id >= lo && id <= hi && added_decoder.contains_key(&id)
            });
            let token = if in_added {
                let base = model.id_to_token(id);
                if base.is_some() {
                    model_found += 1;
                }
                // Mirror `tokenizers::Tokenizer::decode`: resolve added tokens through
                // `simple_id_to_token` so `normalized: true` added tokens use their cached
                // normalized text for both GPT-2 byte decoding and `is_special_token` checks,
                // leaving any base-model entry untouched if `simple_id_to_token` returns `None`.
                added.simple_id_to_token(id).or(base)
            } else {
                let base = model.id_to_token(id);
                if base.is_some() {
                    model_found += 1;
                }
                base
            };
            if let Some(token) = token {
                if special_filter.may_be_special(&token) && added.is_special_token(&token) {
                    special[idx / 64] |= 1u64 << (idx % 64);
                    has_special = true;
                }
                append_byte_level_token(&token, &char_to_byte, &mut bytes);
            }
            let end = u32::try_from(bytes.len()).ok()?;
            offsets.push(end);
        }

        if model_found == expected_model {
            shrink_if_excess(&mut bytes);
            return Some(Self {
                bytes,
                offsets,
                special,
                has_special,
            });
        }

        // Sparse-ID fallback: some base model token ID lies at `>= dense_len` (or shares an ID).
        Self::from_tokenizer_sparse(tokenizer, added, &char_to_byte, &special_filter)
    }

    fn from_tokenizer_sparse(
        tokenizer: &Tokenizer,
        added: &AddedVocabulary,
        char_to_byte: &[u16; 324],
        special_filter: &SpecialTokenFilter,
    ) -> Option<Self> {
        let added_decoder = added.get_added_tokens_decoder();
        let vocab = tokenizer.get_vocab(false);
        let max_id_plus_one = vocab
            .values()
            .copied()
            .chain(added_decoder.keys().copied())
            .max()
            .and_then(|id| (id as usize).checked_add(1))
            .unwrap_or(0);
        let table_len = tokenizer.get_vocab_size(true).max(max_id_plus_one);
        if table_len > MAX_BYTE_LEVEL_TABLE_TOKENS {
            return None;
        }
        let mut by_id: Vec<Option<String>> = vec![None; table_len];
        for (token, id) in vocab {
            by_id[id as usize] = Some(token);
        }
        for &id in added_decoder.keys() {
            if let Some(resolved) = added.simple_id_to_token(id) {
                by_id[id as usize] = Some(resolved);
            }
        }
        let mut bytes = Vec::with_capacity(table_len.saturating_mul(8));
        let mut offsets = Vec::with_capacity(table_len + 1);
        let mut special = vec![0u64; table_len.div_ceil(64)];
        let mut has_special = false;
        offsets.push(0);
        for (idx, token) in by_id.into_iter().enumerate() {
            if let Some(token) = token {
                if special_filter.may_be_special(&token) && added.is_special_token(&token) {
                    special[idx / 64] |= 1u64 << (idx % 64);
                    has_special = true;
                }
                append_byte_level_token(&token, char_to_byte, &mut bytes);
            }
            let end = u32::try_from(bytes.len()).ok()?;
            offsets.push(end);
        }
        shrink_if_excess(&mut bytes);
        Some(Self {
            bytes,
            offsets,
            special,
            has_special,
        })
    }

    #[inline]
    pub(super) fn token_bytes(&self, id: u32, skip_special_tokens: bool) -> &[u8] {
        let idx = id as usize;
        if idx + 1 >= self.offsets.len() {
            return &[];
        }
        if skip_special_tokens
            && self.has_special
            && ((self.special[idx / 64] >> (idx % 64)) & 1) != 0
        {
            return &[];
        }
        let start = self.offsets[idx] as usize;
        let end = self.offsets[idx + 1] as usize;
        &self.bytes[start..end]
    }

    pub(super) fn decode_batch(&self, token_ids: &[u32], skip_special_tokens: bool) -> String {
        if token_ids.is_empty() {
            return String::new();
        }
        let table_len = self.offsets.len().saturating_sub(1);
        let avg_bytes = self.bytes.len().div_ceil(table_len.max(1)).clamp(4, 16);
        let mut raw = Vec::with_capacity(token_ids.len().saturating_mul(avg_bytes));
        if skip_special_tokens && self.has_special {
            for &id in token_ids {
                let idx = id as usize;
                if idx < table_len && ((self.special[idx / 64] >> (idx % 64)) & 1) == 0 {
                    let start = self.offsets[idx] as usize;
                    let end = self.offsets[idx + 1] as usize;
                    raw.extend_from_slice(&self.bytes[start..end]);
                }
            }
        } else {
            for &id in token_ids {
                let idx = id as usize;
                if idx < table_len {
                    let start = self.offsets[idx] as usize;
                    let end = self.offsets[idx + 1] as usize;
                    raw.extend_from_slice(&self.bytes[start..end]);
                }
            }
        }
        match String::from_utf8(raw) {
            Ok(text) => text,
            Err(err) => String::from_utf8_lossy(err.as_bytes()).into_owned(),
        }
    }
}

fn is_pure_byte_level_decoder(decoder: Option<&DecoderWrapper>) -> bool {
    match decoder {
        Some(DecoderWrapper::ByteLevel(_)) => true,
        Some(DecoderWrapper::Sequence(sequence)) => matches!(
            sequence.get_decoders(),
            [DecoderWrapper::ByteLevel(_)]
                | [DecoderWrapper::ByteLevel(_), DecoderWrapper::Fuse(_)]
        ),
        _ => false,
    }
}

/// Returns true iff `decoder` applies `ByteLevel` exactly once and only no-op stream
/// wrappers (`Fuse` / `Strip`) otherwise.
fn is_single_byte_level_vocab_decoder(decoder: &DecoderWrapper) -> bool {
    match decoder {
        DecoderWrapper::ByteLevel(_) => true,
        DecoderWrapper::Sequence(sequence) => {
            let mut byte_level_count = 0usize;
            for step in sequence.get_decoders() {
                match step {
                    DecoderWrapper::ByteLevel(_) => byte_level_count += 1,
                    DecoderWrapper::Fuse(_) | DecoderWrapper::Strip(_) => {}
                    _ => return false,
                }
            }
            byte_level_count == 1
        }
        _ => false,
    }
}

/// Sentinel stored in the compact GPT-2 byte-level reverse table for unmapped code points.
const UNMAPPED_BYTE: u16 = 0x100;

/// GPT-2 byte-level alphabet spans Unicode scalar values `0..324` (`0x21..=0x7E`,
/// `0xA1..=0xAC`, `0xAE..=0xFF`, and `0x100..=0x143`).
fn build_byte_level_reverse_lut() -> [u16; 324] {
    let mut lut = [UNMAPPED_BYTE; 324];
    let mut extension = 256usize;
    for byte in 0..=u8::MAX {
        let visible = matches!(byte, 33..=126 | 161..=172 | 174..=255);
        let code = if visible {
            usize::from(byte)
        } else {
            let slot = extension;
            extension += 1;
            slot
        };
        lut[code] = u16::from(byte);
    }
    lut
}

/// Mirrors `tokenizers::decoders::byte_level::ByteLevel::decode_chain`:
/// decodes every character via the GPT-2 byte map if all characters belong to the
/// map, or falls back to the token's raw UTF-8 bytes if any character is outside it.
#[inline]
fn append_byte_level_token(token: &str, lut: &[u16; 324], out: &mut Vec<u8>) {
    // Every ASCII byte 33..=126 maps to itself, while control bytes (< 33 or 127) are
    // unmapped and trigger the raw-UTF-8 fallback, so all ASCII strings are identity-copied.
    if token.is_ascii() {
        out.extend_from_slice(token.as_bytes());
        return;
    }
    let start = out.len();
    for ch in token.chars() {
        let code = ch as usize;
        if code < lut.len() && lut[code] != UNMAPPED_BYTE {
            out.push(lut[code] as u8);
        } else {
            out.truncate(start);
            out.extend_from_slice(token.as_bytes());
            return;
        }
    }
}

/// Decodes one `ByteLevel` vocabulary piece character-by-character directly into `out`,
/// preserving raw UTF-8 bytes for non-alphabet code points without per-character allocations.
#[inline]
fn append_vocab_byte_level_token(token: &str, lut: &[u16; 324], out: &mut Vec<u8>) {
    if token.is_ascii() {
        out.extend_from_slice(token.as_bytes());
        return;
    }
    let mut utf8 = [0u8; 4];
    for ch in token.chars() {
        let code = ch as usize;
        if code < lut.len() && lut[code] != UNMAPPED_BYTE {
            out.push(lut[code] as u8);
        } else {
            out.extend_from_slice(ch.encode_utf8(&mut utf8).as_bytes());
        }
    }
}

impl VocabularyBytes {
    pub fn new(tokenizer: &Tokenizer) -> Result<Self> {
        let vocab_size = tokenizer.get_vocab_size(true);
        let added = tokenizer.get_added_vocabulary();
        let added_bounds = added_id_bounds(added);
        let model = tokenizer.get_model();

        let mut bytes = Vec::with_capacity(vocab_size.saturating_mul(8));
        let mut offsets = Vec::with_capacity(vocab_size + 1);
        offsets.push(0);

        let resolve_token = |id: u32| -> Option<String> {
            if added_bounds.is_some_and(|(lo, hi)| id >= lo && id <= hi) {
                added.simple_id_to_token(id).or_else(|| model.id_to_token(id))
            } else {
                model.id_to_token(id)
            }
        };

        match tokenizer.get_decoder() {
            None => {
                for id in 0..vocab_size as u32 {
                    if let Some(token) = resolve_token(id) {
                        bytes.extend_from_slice(token.as_bytes());
                    }
                    let end = u32::try_from(bytes.len())
                        .map_err(|_| "vocabulary byte table exceeds 4 GiB")?;
                    offsets.push(end);
                }
            }
            Some(decoder) if is_single_byte_level_vocab_decoder(decoder) => {
                let lut = build_byte_level_reverse_lut();
                for id in 0..vocab_size as u32 {
                    if let Some(token) = resolve_token(id) {
                        append_vocab_byte_level_token(&token, &lut, &mut bytes);
                    }
                    let end = u32::try_from(bytes.len())
                        .map_err(|_| "vocabulary byte table exceeds 4 GiB")?;
                    offsets.push(end);
                }
            }
            Some(decoder) => {
                let lut = build_byte_level_reverse_lut();
                for id in 0..vocab_size as u32 {
                    let token = resolve_token(id).unwrap_or_default().into_bytes();
                    let decoded = decode_piece(decoder, token, &lut)?;
                    bytes.extend_from_slice(&decoded);
                    let end = u32::try_from(bytes.len())
                        .map_err(|_| "vocabulary byte table exceeds 4 GiB")?;
                    offsets.push(end);
                }
            }
        }

        shrink_if_excess(&mut bytes);
        Ok(Self { bytes, offsets })
    }

    #[inline]
    pub fn get(&self, token: u32) -> Result<&[u8]> {
        let idx = token as usize;
        if idx + 1 >= self.offsets.len() {
            return Err("token ID exceeds tokenizer vocabulary".into());
        }
        let start = self.offsets[idx] as usize;
        let end = self.offsets[idx + 1] as usize;
        Ok(&self.bytes[start..end])
    }
}

fn decode_piece(
    decoder: &DecoderWrapper,
    mut bytes: Vec<u8>,
    lut: &[u16; 324],
) -> Result<Vec<u8>> {
    match decoder {
        DecoderWrapper::Sequence(sequence) => {
            for decoder in sequence.get_decoders() {
                bytes = decode_piece(decoder, bytes, lut)?;
            }
            Ok(bytes)
        }
        // These act on the stream; they do not change a token's own bytes.
        DecoderWrapper::Fuse(_) | DecoderWrapper::Strip(_) => Ok(bytes),
        DecoderWrapper::ByteFallback(_) => {
            if let Ok(token) = std::str::from_utf8(&bytes) {
                // Byte fallback tokens use the six-byte spelling "<0xHH>".
                if token.len() == 6 && token.starts_with("<0x") && token.ends_with('>') {
                    if let Ok(byte) = u8::from_str_radix(&token[3..5], 16) {
                        return Ok(vec![byte]);
                    }
                }
            }
            Ok(bytes)
        }
        DecoderWrapper::ByteLevel(_) => {
            let text = String::from_utf8(bytes)
                .map_err(|_| "byte-level decoder requires encoded Unicode pieces")?;
            let mut output = Vec::with_capacity(text.len());
            append_vocab_byte_level_token(&text, lut, &mut output);
            Ok(output)
        }
        DecoderWrapper::Metaspace(space) => {
            let text = String::from_utf8(bytes)
                .map_err(|_| "metaspace precedes byte decoding")?;
            Ok(text.replace(space.get_replacement(), " ").into_bytes())
        }
        DecoderWrapper::WordPiece(piece) => {
            let text = String::from_utf8(bytes)
                .map_err(|_| "wordpiece requires Unicode pieces")?;
            Ok(text.strip_prefix(&piece.prefix).unwrap_or(&text)
                .as_bytes().to_vec())
        }
        DecoderWrapper::BPE(piece) => {
            let text = String::from_utf8(bytes)
                .map_err(|_| "BPE suffix decoding requires Unicode pieces")?;
            Ok(text.replace(&piece.suffix, " ").into_bytes())
        }
        _ => {
            let text = String::from_utf8(bytes)
                .map_err(|_| "text decoder follows a partial UTF-8 byte token")?;
            Ok(decoder.decode_chain(vec![text]).map_err(|e| e.to_string())?
                .concat().into_bytes())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::models::bpe::{BPE, Vocab};
    #[test]
    fn byte_level_and_byte_fallback_preserve_partial_utf8_and_sentencepiece_spaces() {
        for (pieces, decoder, expected) in [
            (
                vec!["ä", "¸", "Ġword"],
                serde_json::json!({
                    "type": "ByteLevel", "add_prefix_space": false,
                    "trim_offsets": false, "use_regex": false,
                }),
                vec![vec![0xe4], vec![0xb8], b" word".to_vec()],
            ),
            (
                vec!["<0xE4>", "<0xB8>", "▁word"],
                serde_json::json!({"type": "Sequence", "decoders": [
                    {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                    {"type": "ByteFallback"}, {"type": "Fuse"},
                    {"type": "Strip", "content": " ", "start": 1, "stop": 0},
                ]}),
                vec![vec![0xe4], vec![0xb8], b" word".to_vec()],
            ),
        ] {
            let vocab: Vocab = pieces.iter().enumerate()
                .map(|(i, p)| ((*p).to_owned(), i as u32)).collect();
            let mut tokenizer = Tokenizer::new(
                BPE::builder().vocab_and_merges(vocab, vec![]).build().unwrap(),
            );
            tokenizer.with_decoder(Some(serde_json::from_value::<DecoderWrapper>(decoder).unwrap()));
            let bytes = VocabularyBytes::new(&tokenizer).unwrap();
            for (id, expected) in expected.iter().enumerate() {
                assert_eq!(bytes.get(id as u32).unwrap(), expected);
            }
        }
    }

    /// True copied-binary release A/B benchmark for `VocabularyBytes::new`,
    /// `VocabularyBytes::get`, `ByteLevelDecoderTable::from_tokenizer`, and
    /// `ByteLevelDecoderTable::decode_batch` on a 129,280-token ByteLevel BPE vocabulary.
    /// Run with:
    /// `<bin> frontend::vocabulary::tests::bench_vocabulary_bytes_and_byte_level_129k --exact --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore = "manual release benchmark (--release -- --ignored --nocapture)"]
    fn bench_vocabulary_bytes_and_byte_level_129k() {
        use std::hint::black_box;
        use std::time::Instant;
        use tokenizers::AddedToken;

        const BASE_VOCAB: usize = 128_800;
        const ADDED_TOKENS: usize = 480;
        let mut vocab = Vocab::with_capacity(BASE_VOCAB);
        for i in 0..BASE_VOCAB {
            let piece = match i % 5 {
                0 => format!("Ġtoken_{i}"),
                1 => format!("Ċline_{i}_val"),
                2 => format!("ä¸Ń_{i}"),
                3 => format!("fn_arg_{i:06}"),
                _ => format!("Ġ{i:x}_end"),
            };
            vocab.insert(piece, i as u32);
        }
        let mut tokenizer = Tokenizer::new(
            BPE::builder().vocab_and_merges(vocab, vec![]).build().unwrap(),
        );
        tokenizer.with_decoder(Some(
            serde_json::from_value::<DecoderWrapper>(serde_json::json!({
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false,
            }))
            .unwrap(),
        ));
        let added: Vec<AddedToken> = (0..ADDED_TOKENS)
            .map(|i| AddedToken::from(format!("<｜special_{i}｜>"), true))
            .collect();
        let _ = tokenizer.add_special_tokens(added);
        let vocab_size = tokenizer.get_vocab_size(true);
        assert_eq!(vocab_size, BASE_VOCAB + ADDED_TOKENS);

        // 1. `VocabularyBytes::new` (15 cold builds of 129,280 tokens).
        let t0 = Instant::now();
        let mut build_chk = 0u64;
        let mut last_vb = None;
        for _ in 0..15 {
            let vb = VocabularyBytes::new(black_box(&tokenizer)).unwrap();
            build_chk += vb.get(0).unwrap().len() as u64
                + vb.get((vocab_size - 1) as u32).unwrap().len() as u64;
            last_vb = Some(vb);
        }
        let dt_vb_new = t0.elapsed().as_secs_f64() * 1e3;
        let vb = last_vb.unwrap();

        // 2. Random `VocabularyBytes::get` across 129,280 tokens (2,000,000 lookups).
        let mut query_ids = Vec::with_capacity(65_536);
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..65_536 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            query_ids.push(((rng >> 32) as usize % vocab_size) as u32);
        }
        let t1 = Instant::now();
        let mut get_chk = 0u64;
        for _ in 0..32 {
            for &id in &query_ids {
                let slice = vb.get(black_box(id)).unwrap();
                get_chk = get_chk.wrapping_add(slice.len() as u64 + u64::from(slice[0]));
            }
        }
        let dt_vb_get = t1.elapsed().as_secs_f64() * 1e3;

        // 3. `ByteLevelDecoderTable::from_tokenizer` (15 cold builds of 129,280 tokens).
        let t2 = Instant::now();
        let mut bl_chk = 0u64;
        let mut last_bl = None;
        for _ in 0..15 {
            let bl = ByteLevelDecoderTable::from_tokenizer(black_box(&tokenizer)).unwrap();
            bl_chk += bl.token_bytes(0, false).len() as u64
                + bl.token_bytes((vocab_size - 1) as u32, false).len() as u64;
            last_bl = Some(bl);
        }
        let dt_bl_new = t2.elapsed().as_secs_f64() * 1e3;
        let bl = last_bl.unwrap();

        // 4. `ByteLevelDecoderTable::decode_batch` on 65,536 tokens (40 iters).
        let t3 = Instant::now();
        let mut dec_chk = 0u64;
        for _ in 0..40 {
            let s = bl.decode_batch(black_box(&query_ids), true);
            dec_chk += s.len() as u64;
        }
        let dt_bl_dec = t3.elapsed().as_secs_f64() * 1e3;

        eprintln!(
            "BENCH vocab_129k: vb_new={dt_vb_new:.2}ms(c={build_chk}) \
            | vb_get={dt_vb_get:.2}ms(c={get_chk}) \
            | bl_new={dt_bl_new:.2}ms(c={bl_chk}) \
            | bl_dec={dt_bl_dec:.2}ms(b={dec_chk})"
        );
    }

    #[test]
    fn vocabulary_bytes_flat_arena_matches_reference_across_all_decoders() {
        use std::collections::HashMap;
        use tokenizers::AddedToken;

        fn reference_vocab_bytes(tokenizer: &Tokenizer) -> Result<Vec<Vec<u8>>> {
            let mut mapping = HashMap::new();
            let mut extension = 256u32;
            for byte in 0..=255u32 {
                let visible = (33..=126).contains(&byte)
                    || (161..=172).contains(&byte)
                    || (174..=255).contains(&byte);
                let code = if visible {
                    byte
                } else {
                    let n = extension;
                    extension += 1;
                    n
                };
                mapping.insert(char::from_u32(code).unwrap(), byte as u8);
            }
            fn ref_decode(
                decoder: &DecoderWrapper,
                mut bytes: Vec<u8>,
                mapping: &HashMap<char, u8>,
            ) -> Result<Vec<u8>> {
                match decoder {
                    DecoderWrapper::Sequence(seq) => {
                        for d in seq.get_decoders() {
                            bytes = ref_decode(d, bytes, mapping)?;
                        }
                        Ok(bytes)
                    }
                    DecoderWrapper::Fuse(_) | DecoderWrapper::Strip(_) => Ok(bytes),
                    DecoderWrapper::ByteFallback(_) => {
                        if let Ok(token) = std::str::from_utf8(&bytes)
                            && token.len() == 6
                            && token.starts_with("<0x")
                            && token.ends_with('>')
                            && let Ok(b) = u8::from_str_radix(&token[3..5], 16)
                        {
                            return Ok(vec![b]);
                        }
                        Ok(bytes)
                    }
                    DecoderWrapper::ByteLevel(_) => {
                        let text = String::from_utf8(bytes)
                            .map_err(|_| "byte-level decoder requires encoded Unicode pieces")?;
                        let mut out = Vec::new();
                        for ch in text.chars() {
                            if let Some(&b) = mapping.get(&ch) {
                                out.push(b);
                            } else {
                                out.extend(ch.to_string().bytes());
                            }
                        }
                        Ok(out)
                    }
                    DecoderWrapper::Metaspace(space) => Ok(String::from_utf8(bytes)
                        .map_err(|_| "metaspace precedes byte decoding")?
                        .replace(space.get_replacement(), " ")
                        .into_bytes()),
                    DecoderWrapper::WordPiece(piece) => {
                        let text = String::from_utf8(bytes)
                            .map_err(|_| "wordpiece requires Unicode pieces")?;
                        Ok(text
                            .strip_prefix(&piece.prefix)
                            .unwrap_or(&text)
                            .as_bytes()
                            .to_vec())
                    }
                    DecoderWrapper::BPE(piece) => Ok(String::from_utf8(bytes)
                        .map_err(|_| "BPE suffix decoding requires Unicode pieces")?
                        .replace(&piece.suffix, " ")
                        .into_bytes()),
                    _ => {
                        let text = String::from_utf8(bytes)
                            .map_err(|_| "text decoder follows a partial UTF-8 byte token")?;
                        Ok(decoder
                            .decode_chain(vec![text])
                            .map_err(|e| e.to_string())?
                            .concat()
                            .into_bytes())
                    }
                }
            }
            (0..tokenizer.get_vocab_size(true) as u32)
                .map(|id| {
                    let raw = tokenizer.id_to_token(id).unwrap_or_default().into_bytes();
                    match tokenizer.get_decoder() {
                        Some(d) => ref_decode(d, raw, &mapping),
                        None => Ok(raw),
                    }
                })
                .collect()
        }

        // Cover every GPT-2 byte-level mapped scalar (0..324), ASCII control bytes, empty token,
        // non-alphabet Unicode, ByteFallback hex, Metaspace, WordPiece, and BPE suffix.
        let mut pieces: Vec<String> = vec![
            String::new(),
            "plain_ascii".into(),
            "ctrl\x00\x0a\x1f\x7f".into(),
            "Ġhello".into(),
            "Ċworld".into(),
            "ä¸Ń".into(),
            "<｜DSML｜>".into(),
            "東京🚀".into(),
            "<0xE4>".into(),
            "<0x00>".into(),
            "<0xZZ>".into(),
            "▁sentencepiece".into(),
            "##subword".into(),
            "word</w>".into(),
        ];
        // Add every single Unicode scalar in 0..=330 so every ByteLevel LUT slot is hit.
        for code in 0..=330u32 {
            if let Some(ch) = char::from_u32(code) {
                pieces.push(format!("p_{ch}_s"));
            }
        }

        let decoders: Vec<Option<serde_json::Value>> = vec![
            None,
            Some(serde_json::json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false})),
            Some(serde_json::json!({"type": "Sequence", "decoders": [
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
                {"type": "Fuse"},
                {"type": "Strip", "content": " ", "start": 1, "stop": 0}
            ]})),
            Some(serde_json::json!({"type": "Sequence", "decoders": [
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
            ]})),
            Some(serde_json::json!({"type": "Sequence", "decoders": [
                {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"},
                {"type": "Strip", "content": " ", "start": 1, "stop": 0}
            ]})),
            Some(serde_json::json!({"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always"})),
            Some(serde_json::json!({"type": "WordPiece", "prefix": "##", "cleanup": false})),
            Some(serde_json::json!({"type": "BPEDecoder", "suffix": "</w>"})),
        ];

        for decoder_json in decoders {
            let vocab: Vocab = pieces
                .iter()
                .enumerate()
                .map(|(i, p)| (p.clone(), i as u32))
                .collect();
            let mut tokenizer = Tokenizer::new(
                BPE::builder().vocab_and_merges(vocab, vec![]).build().unwrap(),
            );
            if let Some(d) = decoder_json {
                tokenizer.with_decoder(Some(serde_json::from_value::<DecoderWrapper>(d).unwrap()));
            }
            let _ = tokenizer.add_special_tokens([
                AddedToken::from("<|eot|>", true),
                AddedToken::from("Ġadded_plain", false),
            ]);

            match (reference_vocab_bytes(&tokenizer), VocabularyBytes::new(&tokenizer)) {
                (Ok(expected), Ok(actual)) => {
                    for (id, exp) in expected.iter().enumerate() {
                        assert_eq!(actual.get(id as u32).unwrap(), exp.as_slice(), "id={id}");
                    }
                    assert!(actual.get(expected.len() as u32).is_err());
                    assert!(actual.get(u32::MAX).is_err());
                }
                (Err(e), Err(a)) => assert_eq!(a.to_string(), e.to_string()),
                (e, a) => panic!("result mismatch: expected {}, got {}", e.is_ok(), a.is_ok()),
            }
        }

        // Also exercise the general `decode_piece` `ByteLevel` arm on a valid multi-step sequence.
        let mut seq_vocab = Vocab::new();
        for (i, p) in ["Ġhello", "Ċworld", "plain", "<｜tag｜>"].iter().enumerate() {
            seq_vocab.insert((*p).to_owned(), i as u32);
        }
        let mut seq_tok = Tokenizer::new(
            BPE::builder()
                .vocab_and_merges(seq_vocab, vec![])
                .build()
                .unwrap(),
        );
        seq_tok.with_decoder(Some(
            serde_json::from_value::<DecoderWrapper>(serde_json::json!({
                "type": "Sequence",
                "decoders": [
                    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
                    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
                ]
            }))
            .unwrap(),
        ));
        let expected = reference_vocab_bytes(&seq_tok).unwrap();
        let actual = VocabularyBytes::new(&seq_tok).unwrap();
        for (id, exp) in expected.iter().enumerate() {
            assert_eq!(actual.get(id as u32).unwrap(), exp.as_slice());
        }
    }

    #[test]
    fn byte_level_decoder_table_dense_and_sparse_match_tokenizer_decode() {
        use tokenizers::AddedToken;

        // 1. Dense vocabulary with mixed ASCII, UTF-8, non-alphabet, special, and
        //    special-overwritten-to-non-special tokens.
        let mut vocab = Vocab::new();
        for (i, tok) in [
            "hello",
            "Ġworld",
            "Ċnext",
            "ä",
            "¸",
            "Ń",
            "ctrl\x01x",
            "Ġ<｜tag｜>",
            "plain_123",
        ]
        .iter()
        .enumerate()
        {
            vocab.insert((*tok).to_owned(), i as u32);
        }
        let mut dense = Tokenizer::new(
            BPE::builder().vocab_and_merges(vocab, vec![]).build().unwrap(),
        );
        dense.with_decoder(Some(
            serde_json::from_value::<DecoderWrapper>(serde_json::json!({
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false,
            }))
            .unwrap(),
        ));
        let _ = dense.add_special_tokens([
            AddedToken::from("<|bos|>", true),
            AddedToken::from("<|flip|>", true),
        ]);
        // Re-add `<|flip|>` as non-special: `tokenizers` leaves it in `special_tokens_set`
        // while updating `added_tokens_map_r[id].special = false`.
        let _ = dense.add_tokens([AddedToken::from("<|flip|>", false)]);

        let table = ByteLevelDecoderTable::from_tokenizer(&dense).unwrap();
        let n = dense.get_vocab_size(true) as u32;
        for skip_special in [false, true] {
            for id in 0..=n + 2 {
                let ref_str = dense.decode(&[id], skip_special).unwrap();
                let got_str = table.decode_batch(&[id], skip_special);
                assert_eq!(got_str, ref_str, "dense single id={id} skip={skip_special}");
            }
            let seq: Vec<u32> = (0..n).chain([9999u32, 3, 4, 5, 10, 9, 1, 2]).collect();
            assert_eq!(
                table.decode_batch(&seq, skip_special),
                dense.decode(&seq, skip_special).unwrap(),
                "dense batch skip={skip_special}"
            );
        }
        // Invalid UTF-8 lone lead byte (id 3 = 0xe4) produces replacement character identically.
        assert_eq!(table.decode_batch(&[3], true), dense.decode(&[3], true).unwrap());
        assert_eq!(table.decode_batch(&[], true), "");

        // 2. Sparse vocabulary with an ID gap (`id = 0` and `id = 500`) exercises the sparse fallback.
        let mut sparse_vocab = Vocab::new();
        sparse_vocab.insert("Ġzero".to_owned(), 0);
        sparse_vocab.insert("Ġfive_hundred".to_owned(), 500);
        let mut sparse = Tokenizer::new(
            BPE::builder()
                .vocab_and_merges(sparse_vocab, vec![])
                .build()
                .unwrap(),
        );
        sparse.with_decoder(Some(
            serde_json::from_value::<DecoderWrapper>(serde_json::json!({
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false,
            }))
            .unwrap(),
        ));
        let sparse_table = ByteLevelDecoderTable::from_tokenizer(&sparse).unwrap();
        assert_eq!(sparse_table.token_bytes(0, false), b" zero");
        assert_eq!(sparse_table.token_bytes(1, false), b"");
        assert_eq!(sparse_table.token_bytes(500, false), b" five_hundred");
        assert_eq!(
            sparse_table.decode_batch(&[0, 1, 500], true),
            sparse.decode(&[0, 1, 500], true).unwrap()
        );
    }
}
