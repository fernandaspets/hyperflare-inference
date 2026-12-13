/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Token bytes before UTF-8 replacement and stream-boundary whitespace cleanup.

use crate::Result;
use tokenizers::{Decoder, Tokenizer, decoders::DecoderWrapper};

pub(super) struct VocabularyBytes(Vec<Vec<u8>>);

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
}

impl ByteLevelDecoderTable {
    pub(super) fn from_tokenizer(tokenizer: &Tokenizer) -> Option<Self> {
        if !is_pure_byte_level_decoder(tokenizer.get_decoder()) {
            return None;
        }
        let added = tokenizer.get_added_vocabulary();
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
        // Populate dense ID slots in a single pass with exact `id_to_token` precedence:
        // model vocabulary first, then `added_vocabulary` overrides.
        let mut by_id: Vec<Option<String>> = vec![None; table_len];
        for (token, id) in vocab {
            by_id[id as usize] = Some(token);
        }
        for &id in added_decoder.keys() {
            // Mirror `tokenizers::Tokenizer::decode`: resolve added tokens through
            // `simple_id_to_token` so `normalized: true` added tokens use their cached
            // normalized text for both GPT-2 byte decoding and `is_special_token` checks,
            // leaving any base-model entry untouched if `simple_id_to_token` returns `None`.
            if let Some(resolved) = added.simple_id_to_token(id) {
                by_id[id as usize] = Some(resolved);
            }
        }
        let char_to_byte = build_byte_level_reverse_lut();
        let mut bytes = Vec::with_capacity(table_len.saturating_mul(6));
        let mut offsets = Vec::with_capacity(table_len + 1);
        let mut special = vec![0u64; table_len.div_ceil(64)];
        offsets.push(0);
        for (idx, token) in by_id.into_iter().enumerate() {
            if let Some(token) = token {
                if added.is_special_token(&token) {
                    special[idx / 64] |= 1u64 << (idx % 64);
                }
                append_byte_level_token(&token, &char_to_byte, &mut bytes);
            }
            let end = u32::try_from(bytes.len()).ok()?;
            offsets.push(end);
        }
        bytes.shrink_to_fit();
        Some(Self {
            bytes,
            offsets,
            special,
        })
    }

    #[inline]
    pub(super) fn token_bytes(&self, id: u32, skip_special_tokens: bool) -> &[u8] {
        let idx = id as usize;
        if idx + 1 >= self.offsets.len() {
            return &[];
        }
        if skip_special_tokens && ((self.special[idx / 64] >> (idx % 64)) & 1) != 0 {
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
        let mut raw = Vec::with_capacity(token_ids.len().saturating_mul(4));
        for &id in token_ids {
            raw.extend_from_slice(self.token_bytes(id, skip_special_tokens));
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
fn append_byte_level_token(token: &str, lut: &[u16; 324], out: &mut Vec<u8>) {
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

impl VocabularyBytes {
    pub fn new(tokenizer: &Tokenizer) -> Result<Self> {
        let mut mapping = std::collections::HashMap::new();
        let mut extension = u32::from(u8::MAX) + 1;
        for byte in 0..=u32::from(u8::MAX) {
            // GPT-2 byte-level encoding preserves these visible Latin-1 ranges.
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
        let mut result = Vec::with_capacity(tokenizer.get_vocab_size(true));
        for id in 0..tokenizer.get_vocab_size(true) as u32 {
            let token = tokenizer.id_to_token(id).unwrap_or_default().into_bytes();
            result.push(match tokenizer.get_decoder() {
                Some(decoder) => decode_piece(decoder, token, &mapping)?,
                None => token,
            });
        }
        Ok(Self(result))
    }
    pub fn get(&self, token: u32) -> Result<&[u8]> {
        self.0.get(token as usize).map(Vec::as_slice)
            .ok_or_else(|| "token ID exceeds tokenizer vocabulary".into())
    }
}

fn decode_piece(
    decoder: &DecoderWrapper,
    mut bytes: Vec<u8>,
    mapping: &std::collections::HashMap<char, u8>,
) -> Result<Vec<u8>> {
    match decoder {
        DecoderWrapper::Sequence(sequence) => {
            for decoder in sequence.get_decoders() {
                bytes = decode_piece(decoder, bytes, mapping)?;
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
            let mut output = Vec::new();
            for character in text.chars() {
                if let Some(byte) = mapping.get(&character) {
                    output.push(*byte);
                } else {
                    output.extend(character.to_string().bytes());
                }
            }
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
}
