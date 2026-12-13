/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native tokenization and rendering over verified Hugging Face assets.

mod deepseek;
mod boundaries;
mod prefix;
pub use prefix::RenderedPrefix;
pub(crate) mod tml;
mod templates;
#[cfg(feature = "images")]
pub mod images;
mod json;
mod jinja;

mod vocabulary;

use std::fs;
use std::path::PathBuf;

use serde_json::{Map, Value as Json};
use sha2::{Digest, Sha256};
use tokenizers::{PostProcessor, Tokenizer};

use crate::{Error, Failure, FrontendError, Result};

pub(crate) fn validate_chat_template(source: &str) -> Result<()> {
    templates::compile(source).map(|_| ()).map_err(|error| {
        Error::frontend(FrontendError::Template(Failure::caused_by(error.to_string(), error)))
    })
}

pub struct Asset {
    pub path: PathBuf,
    pub sha256: String,
    pub range: Option<(u64, usize)>,
}

impl Asset {
    pub(crate) fn read(&self) -> Result<Vec<u8>> {
        if !self.path.is_absolute() {
            return Err(Error::frontend(FrontendError::Asset(Failure::new(
                format!(
                    "frontend asset path must be absolute: {}",
                    self.path.display()
                ),
            ))));
        }
        if self.sha256.len() != 64 || !self.sha256.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(Error::frontend(FrontendError::Asset(Failure::new(
                format!("invalid expected SHA256 for {}", self.path.display()),
            ))));
        }
        let bytes = (|| -> std::io::Result<Vec<u8>> {
            if let Some((offset, size)) = self.range {
                use crate::os::FileReadAt;
                let file = fs::File::open(&self.path)?;
                if offset
                    .checked_add(size as u64)
                    .is_none_or(|end| end > file.metadata().map_or(0, |m| m.len()))
                {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "frontend asset exceeds core",
                    ));
                }
                let mut bytes = vec![0; size];
                file.read_exact_at(&mut bytes, offset)?;
                Ok(bytes)
            } else {
                fs::read(&self.path)
            }
        })()
        .map_err(|error| {
            Error::frontend(FrontendError::Asset(Failure::caused_by(
                format!("cannot read {}: {error}", self.path.display()),
                error,
            )))
        })?;
        let actual = format!("{:x}", Sha256::digest(&bytes));
        if !actual.eq_ignore_ascii_case(&self.sha256) {
            return Err(Error::frontend(FrontendError::Asset(Failure::new(
                format!(
                    "frontend asset SHA256 mismatch for {}: expected {}, received {actual}",
                    self.path.display(),
                    self.sha256
                ),
            ))));
        }
        Ok(bytes)
    }
}

pub struct FrontendAssets {
    pub tokenizer: Asset,
    pub tokens: TokenizerSettings,
    pub chat_template: Option<Asset>,
}

#[cfg(any(test, feature = "test-tools"))]
#[path = "../../tests/support/frontend.rs"]
pub mod test_support;

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenizerSettings {
    pub bos_token: Option<String>,
    pub eos_token: Option<String>,
    pub unk_token: Option<String>,
    pub sep_token: Option<String>,
    pub pad_token: Option<String>,
    pub cls_token: Option<String>,
    pub mask_token: Option<String>,
    pub additional_special_tokens: Option<TokenList>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenList {
    pub values: Vec<String>,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrontendSettings {
    #[serde(default)]
    pub prompt_encoder: PromptEncoder,
    #[serde(default)]
    pub image_placeholder_token_id: Option<u32>,
    pub tokenizer: TokenizerSettings,
    pub eos_token_ids: Vec<u32>,
    #[serde(default)]
    pub template_encoding: TemplateEncoding,
    #[cfg(feature = "images")]
    pub image: Option<images::ImageSettings>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "i32", into = "i32")]
pub enum PromptEncoder {
    #[default]
    Jinja = 0,
    DeepseekV4 = 1,
    DeepseekV41 = 2,
    /// TMLv0 message frames: role and content-kind control tokens around ordinary text.
    TmlV0 = 3,
}

impl PromptEncoder {
    /// Whether the encoder renders `tool_choice` and JSON response formats in its
    /// own syntax. Other encoders receive the shared instruction messages instead.
    pub fn renders_tool_choice(self) -> bool {
        matches!(self, Self::DeepseekV4 | Self::DeepseekV41)
    }

    /// Whether the encoder renders failed tool results in its own syntax. Other
    /// encoders receive them prefixed with a text part saying the tool failed.
    pub fn renders_tool_errors(self) -> bool {
        matches!(self, Self::TmlV0)
    }
}

impl From<PromptEncoder> for i32 {
    fn from(value: PromptEncoder) -> Self {
        value as i32
    }
}
impl TryFrom<i32> for PromptEncoder {
    type Error = &'static str;
    fn try_from(value: i32) -> std::result::Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Jinja),
            1 => Ok(Self::DeepseekV4),
            2 => Ok(Self::DeepseekV41),
            3 => Ok(Self::TmlV0),
            _ => Err("unsupported prompt encoder"),
        }
    }
}

#[derive(Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "i32", into = "i32")]
pub enum TemplateEncoding {
    #[default]
    Text = 0,
    TokenSegments = 1,
}

impl From<TemplateEncoding> for i32 {
    fn from(value: TemplateEncoding) -> Self {
        value as i32
    }
}

impl TryFrom<i32> for TemplateEncoding {
    type Error = &'static str;
    fn try_from(value: i32) -> std::result::Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Text),
            1 => Ok(Self::TokenSegments),
            _ => Err("unsupported chat template encoding"),
        }
    }
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct TokenSegment {
    text: String,
    allow_special: bool,
    #[serde(default)]
    image_index: Option<usize>,
}

fn order_segment_images(
    segments: &[TokenSegment],
    sources: &mut Vec<String>,
    hints: &mut [usize],
) -> Result<()> {
    let order: Vec<_> = segments.iter().filter_map(|segment| segment.image_index).collect();
    if order.is_empty() {
        return Ok(());
    }
    if order.len() != sources.len() {
        return Err(deepseek::invalid("image segment indices must include each image source exactly once"));
    }
    let mut positions = vec![None; sources.len()];
    for (position, &index) in order.iter().enumerate() {
        let Some(slot) = positions.get_mut(index) else {
            return Err(deepseek::invalid("image segment index exceeds the image source count"));
        };
        if slot.replace(position).is_some() {
            return Err(deepseek::invalid("image segment indices must not repeat an image source"));
        }
    }
    for hint in hints {
        *hint = positions[*hint].unwrap();
    }
    let mut original: Vec<_> = std::mem::take(sources).into_iter().map(Some).collect();
    *sources = order.into_iter().map(|index| original[index].take().unwrap()).collect();
    Ok(())
}

fn token_segments(text: &str, hints: &mut Vec<usize>) -> serde_json::Result<Vec<TokenSegment>> {
    if hints.is_empty() {
        return serde_json::from_str(text);
    }
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct RawSegment<'a> {
        #[serde(borrow)]
        text: &'a serde_json::value::RawValue,
        allow_special: bool,
        #[serde(default)]
        image_index: Option<usize>,
    }
    let raw_segments: Vec<RawSegment<'_>> = serde_json::from_str(text)?;
    let mut segments = Vec::with_capacity(raw_segments.len());
    let mut positions = Vec::new();
    let mut byte_start = 0;
    for segment in raw_segments {
        let raw = segment.text.get();
        let start = raw.as_ptr() as usize - text.as_ptr() as usize;
        let decoded: String = serde_json::from_str(raw)?;
        for &hint in hints.iter() {
            if hint > start && hint < start + raw.len() {
                // The hint ends inside this JSON string, before its closing quote.
                let mut prefix = raw[..hint - start].to_owned();
                prefix.push('"');
                let prefix: String = serde_json::from_str(&prefix)?;
                positions.push(byte_start + prefix.len());
            }
        }
        byte_start += decoded.len();
        segments.push(TokenSegment {
            text: decoded,
            allow_special: segment.allow_special,
            image_index: segment.image_index,
        });
    }
    *hints = positions;
    Ok(segments)
}

pub struct RenderedPrompt {
    pub image_sources: Vec<String>,
    /// Indices in image_sources whose expanded spans end at requested checkpoints.
    pub image_checkpoint_hints: Vec<usize>,
    pub text: String,
    pub token_ids: Vec<u32>,
    pub message_boundaries: Vec<usize>,
    /// Sorted, disjoint byte ranges of `text` that came from the request. A token whose bytes
    /// overlap one is request text; an output marker is skipped only when one range holds all of
    /// it. Empty for prompts that are not rendered from a Jinja text template.
    pub ordinary: Vec<std::ops::Range<usize>>,
}

/// Whether `ordinary`, sorted and disjoint, overlaps the byte range `start..end`.
pub(crate) fn overlaps_ordinary(ordinary: &[std::ops::Range<usize>], start: usize, end: usize) -> bool {
    let first = ordinary.partition_point(|range| range.end <= start);
    ordinary.get(first).is_some_and(|range| range.start < end)
}

/// Whether one range of `ordinary` holds all of the byte range `start..end`. Ranges are sorted,
/// disjoint and merged where they touch, so a match that the request spelled completely lies in
/// one range, and a match with any template-written byte does not.
#[cfg(feature = "server")]
pub(crate) fn within_ordinary(ordinary: &[std::ops::Range<usize>], start: usize, end: usize) -> bool {
    let first = ordinary.partition_point(|range| range.end < end);
    ordinary.get(first).is_some_and(|range| range.start <= start)
}

/// Whether `token` occurs in a string of `value`, nested arrays and objects included.
fn json_names(value: &Json, token: &str) -> bool {
    match value {
        Json::String(text) => text.contains(token),
        Json::Array(items) => items.iter().any(|item| json_names(item, token)),
        Json::Object(map) => map.values().any(|item| json_names(item, token)),
        _ => false,
    }
}

const PARALLEL_ENCODE_MIN_BYTES: usize = 32 * 1024;
const PARALLEL_ENCODE_TARGET_CHUNK_BYTES: usize = 16 * 1024;
const PARALLEL_ENCODE_MIN_CHUNK_BYTES: usize = 4 * 1024;
const PARALLEL_ENCODE_SEARCH_WINDOW_BYTES: usize = 8 * 1024;
const PARALLEL_ENCODE_MAX_THREADS: usize = 16;
const PARALLEL_ENCODE_MIN_STRADDLE_BYTES: usize = 256;
const PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES: usize = 4 * 1024;
const DIRTY_WINDOW_MIN_REGION_BYTES: usize = PARALLEL_ENCODE_MIN_CHUNK_BYTES;
const DIRTY_WINDOW_MIN_EDGE_KEEP_BYTES: usize = PARALLEL_ENCODE_MIN_CHUNK_BYTES;
const DIRTY_WINDOW_MIN_INTERIOR_KEEP_BYTES: usize = PARALLEL_ENCODE_TARGET_CHUNK_BYTES;
const DIRTY_WINDOW_SEARCH_BYTES: usize = PARALLEL_ENCODE_SEARCH_WINDOW_BYTES;
const DIRTY_WINDOW_MAX_VERIFY_ATTEMPTS: usize = 4;

fn default_parallel_encode_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(PARALLEL_ENCODE_MAX_THREADS)
}

/// Shared non-blocking thread budget bounding concurrent parallel tokenization
/// workers across requests sharing a [`Frontend`]. Each active encode call
/// accounts for its own calling thread (1) and may claim helper threads only
/// while total active tokenization threads stay within `max_threads`.
struct EncodeThreadBudget {
    max_threads: usize,
    active_threads: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    active_helpers: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    peak_helpers: std::sync::atomic::AtomicUsize,
}

struct EncodeThreadPermit<'a> {
    budget: &'a EncodeThreadBudget,
    held: usize,
}

impl EncodeThreadPermit<'_> {
    fn threads(&self) -> usize {
        self.held
    }

    fn shrink_to(&mut self, threads: usize) {
        debug_assert!(threads >= 1 && threads <= self.held);
        let release = self.held - threads;
        if release > 0 {
            self.budget
                .active_threads
                .fetch_sub(release, std::sync::atomic::Ordering::AcqRel);
            self.held = threads;
        }
    }
}

impl Drop for EncodeThreadPermit<'_> {
    fn drop(&mut self) {
        if self.held > 0 {
            self.budget
                .active_threads
                .fetch_sub(self.held, std::sync::atomic::Ordering::AcqRel);
        }
    }
}

#[cfg(test)]
struct ActiveHelperGuard<'a>(&'a EncodeThreadBudget);

#[cfg(test)]
impl Drop for ActiveHelperGuard<'_> {
    fn drop(&mut self) {
        self.0
            .active_helpers
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

impl EncodeThreadBudget {
    fn new(max_threads: usize) -> Self {
        Self {
            max_threads: max_threads.clamp(1, PARALLEL_ENCODE_MAX_THREADS),
            active_threads: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            active_helpers: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            peak_helpers: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn max_threads(&self) -> usize {
        self.max_threads
    }

    fn acquire(&self, desired_threads: usize) -> EncodeThreadPermit<'_> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let desired = desired_threads.clamp(1, self.max_threads);
        let mut current = self.active_threads.load(Acquire);
        loop {
            let helpers = self
                .max_threads
                .saturating_sub(current.saturating_add(1))
                .min(desired - 1);
            let claim = 1 + helpers;
            match self.active_threads.compare_exchange_weak(
                current,
                current + claim,
                AcqRel,
                Acquire,
            ) {
                Ok(_) => {
                    return EncodeThreadPermit {
                        budget: self,
                        held: claim,
                    };
                }
                Err(actual) => current = actual,
            }
        }
    }

    #[cfg(test)]
    fn active_threads(&self) -> usize {
        self.active_threads.load(std::sync::atomic::Ordering::Acquire)
    }

    #[cfg(test)]
    fn peak_helpers(&self) -> usize {
        self.peak_helpers.load(std::sync::atomic::Ordering::Acquire)
    }

    #[cfg(test)]
    fn enter_helper(&self) -> ActiveHelperGuard<'_> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let now = self.active_helpers.fetch_add(1, AcqRel) + 1;
        let mut peak = self.peak_helpers.load(Acquire);
        while now > peak {
            match self
                .peak_helpers
                .compare_exchange_weak(peak, now, AcqRel, Acquire)
            {
                Ok(_) => break,
                Err(actual) => peak = actual,
            }
        }
        ActiveHelperGuard(self)
    }
}

fn floor_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn ceil_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index < text.len() && !text.is_char_boundary(index) {
        index += 1;
    }
    index
}

fn normalizer_is_noop(normalizer: Option<&tokenizers::NormalizerWrapper>) -> bool {
    match normalizer {
        None => true,
        Some(tokenizers::NormalizerWrapper::Sequence(seq)) => seq.as_ref().is_empty(),
        _ => false,
    }
}

fn pre_tokenizer_is_chunk_safe(pre: Option<&tokenizers::PreTokenizerWrapper>) -> bool {
    use tokenizers::PreTokenizerWrapper as P;
    match pre {
        None => false,
        Some(P::ByteLevel(bl)) => !bl.add_prefix_space,
        Some(P::Split(_))
        | Some(P::Whitespace(_))
        | Some(P::WhitespaceSplit(_))
        | Some(P::Delimiter(_))
        | Some(P::Punctuation(_))
        | Some(P::Digits(_))
        | Some(P::UnicodeScripts(_))
        | Some(P::BertPreTokenizer(_)) => true,
        Some(P::Metaspace(m)) => {
            m.prepend_scheme == tokenizers::pre_tokenizers::metaspace::PrependScheme::Never
        }
        Some(P::Sequence(seq)) => {
            !seq.as_ref().is_empty()
                && seq
                    .as_ref()
                    .iter()
                    .all(|child| pre_tokenizer_is_chunk_safe(Some(child)))
        }
        Some(P::FixedLength(_)) => false,
    }
}

fn tokenizer_is_parallel_eligible(tokenizer: &Tokenizer, add_special_tokens: bool) -> bool {
    if !normalizer_is_noop(tokenizer.get_normalizer())
        || !pre_tokenizer_is_chunk_safe(tokenizer.get_pre_tokenizer())
    {
        return false;
    }
    if add_special_tokens
        && tokenizer
            .get_post_processor()
            .is_some_and(|p| p.added_tokens(false) > 0)
    {
        return false;
    }
    true
}

/// Verifies that splitting `text` at `cut` produces identical token IDs and byte
/// offsets to sequential encoding over a straddling window.
///
/// The window extends past any contiguous Unicode whitespace run touching `cut`
/// on either side (up to `PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES`) plus
/// `straddle_half` bytes beyond the whitespace run, so added tokens with
/// `lstrip`/`rstrip` or whitespace-spanning pre-tokenizers cannot interact
/// across `cut` outside the verified slice. Cuts touching a whitespace run
/// longer than that bound are rejected.
fn verify_split_boundary(
    tokenizer: &Tokenizer,
    text: &str,
    cut: usize,
    prev_cut: usize,
    straddle_half: usize,
) -> bool {
    verify_split_boundary_detail(tokenizer, text, cut, prev_cut, straddle_half).is_some()
}

fn verify_split_boundary_detail(
    tokenizer: &Tokenizer,
    text: &str,
    cut: usize,
    prev_cut: usize,
    straddle_half: usize,
) -> Option<(u32, (usize, usize))> {
    if cut <= prev_cut || cut >= text.len() || !text.is_char_boundary(cut) {
        return None;
    }
    let mut left_ws_start = cut;
    for ch in text[prev_cut..cut].chars().rev() {
        if !ch.is_whitespace() {
            break;
        }
        left_ws_start -= ch.len_utf8();
        if cut - left_ws_start > PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES {
            return None;
        }
    }
    if prev_cut > 0 && left_ws_start.saturating_sub(straddle_half) < prev_cut {
        return None;
    }
    let mut right_ws_end = cut;
    for ch in text[cut..].chars() {
        if !ch.is_whitespace() {
            break;
        }
        right_ws_end += ch.len_utf8();
        if right_ws_end - cut > PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES {
            return None;
        }
    }
    let win_start = floor_char_boundary(text, left_ws_start.saturating_sub(straddle_half));
    let win_end = ceil_char_boundary(
        text,
        right_ws_end.saturating_add(straddle_half).min(text.len()),
    );
    if win_start >= cut || win_end <= cut {
        return None;
    }
    let (Ok(full), Ok(left), Ok(right)) = (
        tokenizer.encode(&text[win_start..win_end], false),
        tokenizer.encode(&text[win_start..cut], false),
        tokenizer.encode(&text[cut..win_end], false),
    ) else {
        return None;
    };
    let (l_ids, r_ids, f_ids) = (left.get_ids(), right.get_ids(), full.get_ids());
    if l_ids.len() < 2 || r_ids.len() < 2 || l_ids.len() + r_ids.len() != f_ids.len() {
        return None;
    }
    if !l_ids.iter().chain(r_ids.iter()).eq(f_ids.iter()) {
        return None;
    }
    let rel_cut = cut - win_start;
    let l_off = left.get_offsets();
    if !l_off
        .iter()
        .copied()
        .chain(
            right
                .get_offsets()
                .iter()
                .map(|&(start, end)| (rel_cut + start, rel_cut + end)),
        )
        .eq(full.get_offsets().iter().copied())
    {
        return None;
    }
    let last_id = *l_ids.last()?;
    let last_off = *l_off.last()?;
    Some((last_id, (win_start + last_off.0, win_start + last_off.1)))
}

/// Verifies that `cut` (a byte offset in `text` strictly inside `gap_bytes`) is an exact
/// split point for `ordinary_tokenizer` whose straddling verification window stays within
/// `[min_win_start..gap_bytes.end]`, and that pass 1's tokens in `gap_tokens` agree with
/// `ordinary_tokenizer` immediately flanking `cut`.
///
/// Returns `Some((tok_idx, win_end))` where `tok_idx` splits `gap_tokens` at `cut` and
/// `win_end` is the exclusive byte end of the verified window.
#[allow(clippy::too_many_arguments)]
fn verify_gap_cut(
    ordinary_tokenizer: &Tokenizer,
    text: &str,
    gap_bytes: std::ops::Range<usize>,
    gap_tokens: std::ops::Range<usize>,
    ids: &[u32],
    offsets: &[(usize, usize)],
    cut: usize,
    min_win_start: usize,
    straddle_half: usize,
) -> Option<(usize, usize)> {
    if cut <= min_win_start || cut >= gap_bytes.end || !text.is_char_boundary(cut) {
        return None;
    }
    let mut left_ws_start = cut;
    for ch in text[min_win_start..cut].chars().rev() {
        if !ch.is_whitespace() {
            break;
        }
        left_ws_start -= ch.len_utf8();
        if cut - left_ws_start > PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES {
            return None;
        }
    }
    if left_ws_start < min_win_start.saturating_add(straddle_half) {
        return None;
    }
    let mut right_ws_end = cut;
    for ch in text[cut..gap_bytes.end].chars() {
        if !ch.is_whitespace() {
            break;
        }
        right_ws_end += ch.len_utf8();
        if right_ws_end - cut > PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES {
            return None;
        }
    }
    if right_ws_end.saturating_add(straddle_half) > gap_bytes.end {
        return None;
    }
    let win_start = floor_char_boundary(text, left_ws_start - straddle_half).max(min_win_start);
    let win_end = ceil_char_boundary(text, right_ws_end + straddle_half).min(gap_bytes.end);
    if win_start >= cut || win_end <= cut {
        return None;
    }
    let rel = offsets[gap_tokens.clone()].partition_point(|&(_, end)| end <= cut);
    let tok_idx = gap_tokens.start + rel;
    if tok_idx <= gap_tokens.start || tok_idx >= gap_tokens.end {
        return None;
    }
    if offsets[tok_idx - 1].1 > cut || offsets[tok_idx].0 < cut {
        return None;
    }
    let (Ok(full), Ok(left), Ok(right)) = (
        ordinary_tokenizer.encode(&text[win_start..win_end], false),
        ordinary_tokenizer.encode(&text[win_start..cut], false),
        ordinary_tokenizer.encode(&text[cut..win_end], false),
    ) else {
        return None;
    };
    let (l_ids, r_ids, f_ids) = (left.get_ids(), right.get_ids(), full.get_ids());
    if l_ids.len() < 2 || r_ids.len() < 2 || l_ids.len() + r_ids.len() != f_ids.len() {
        return None;
    }
    if !l_ids.iter().chain(r_ids.iter()).eq(f_ids.iter()) {
        return None;
    }
    let rel_cut = cut - win_start;
    let (l_off, r_off) = (left.get_offsets(), right.get_offsets());
    if !l_off
        .iter()
        .copied()
        .chain(r_off.iter().map(|&(s, e)| (rel_cut + s, rel_cut + e)))
        .eq(full.get_offsets().iter().copied())
    {
        return None;
    }
    let last_l_off = *l_off.last()?;
    let first_r_off = *r_off.first()?;
    if ids[tok_idx - 1] != *l_ids.last()?
        || offsets[tok_idx - 1] != (win_start + last_l_off.0, win_start + last_l_off.1)
        || ids[tok_idx] != r_ids[0]
        || offsets[tok_idx] != (cut + first_r_off.0, cut + first_r_off.1)
    {
        return None;
    }
    Some((tok_idx, win_end))
}

/// Searches `search_range` inside a clean gap for a verified split boundary, preferring
/// positions immediately after a newline run and falling back to positions before an ASCII
/// space preceded by non-whitespace. When `reverse` is true, prefers the cut closest to the
/// end of `search_range`; otherwise prefers the cut closest to its start.
#[allow(clippy::too_many_arguments)]
fn find_gap_cut(
    ordinary_tokenizer: &Tokenizer,
    text: &str,
    gap_bytes: std::ops::Range<usize>,
    gap_tokens: std::ops::Range<usize>,
    ids: &[u32],
    offsets: &[(usize, usize)],
    search_range: std::ops::Range<usize>,
    min_win_start: usize,
    straddle_half: usize,
    reverse: bool,
) -> Option<(usize, usize, usize)> {
    if search_range.start >= search_range.end
        || !text.is_char_boundary(gap_bytes.start)
        || !text.is_char_boundary(gap_bytes.end)
    {
        return None;
    }
    let bytes = text.as_bytes();
    let try_predicate = |matches: fn(&str, &[u8], usize) -> bool| -> Option<(usize, usize, usize)> {
        let mut attempts = 0usize;
        if reverse {
            for pos in search_range.clone().rev() {
                if !matches(text, bytes, pos) {
                    continue;
                }
                if let Some((tok_idx, win_end)) = verify_gap_cut(
                    ordinary_tokenizer,
                    text,
                    gap_bytes.clone(),
                    gap_tokens.clone(),
                    ids,
                    offsets,
                    pos,
                    min_win_start,
                    straddle_half,
                ) {
                    return Some((pos, tok_idx, win_end));
                }
                attempts += 1;
                if attempts >= DIRTY_WINDOW_MAX_VERIFY_ATTEMPTS {
                    break;
                }
            }
        } else {
            for pos in search_range.clone() {
                if !matches(text, bytes, pos) {
                    continue;
                }
                if let Some((tok_idx, win_end)) = verify_gap_cut(
                    ordinary_tokenizer,
                    text,
                    gap_bytes.clone(),
                    gap_tokens.clone(),
                    ids,
                    offsets,
                    pos,
                    min_win_start,
                    straddle_half,
                ) {
                    return Some((pos, tok_idx, win_end));
                }
                attempts += 1;
                if attempts >= DIRTY_WINDOW_MAX_VERIFY_ATTEMPTS {
                    break;
                }
            }
        }
        None
    };

    fn is_after_newline(text: &str, bytes: &[u8], pos: usize) -> bool {
        pos > 0
            && bytes[pos - 1] == b'\n'
            && bytes[pos] != b'\n'
            && bytes[pos] != b'\r'
            && text.is_char_boundary(pos)
    }

    fn is_before_space(text: &str, bytes: &[u8], pos: usize) -> bool {
        bytes[pos] == b' '
            && text.is_char_boundary(pos)
            && !text[..pos]
                .chars()
                .next_back()
                .is_some_and(char::is_whitespace)
    }

    try_predicate(is_after_newline).or_else(|| try_predicate(is_before_space))
}

/// Selects verified UTF-8 split ranges for up to `max_threads` concurrent workers.
///
/// Targets are spaced at least `PARALLEL_ENCODE_TARGET_CHUNK_BYTES` (16 KiB)
/// apart. Each candidate cut is searched within `PARALLEL_ENCODE_SEARCH_WINDOW_BYTES`
/// (8 KiB) after its target and kept at least `PARALLEL_ENCODE_MIN_CHUNK_BYTES`
/// (4 KiB) from the previous cut and from the end of `text`, so interior chunks
/// can be as small as ~8 KiB and every chunk is at least 4 KiB.
fn find_parallel_chunks_with_threads(
    tokenizer: &Tokenizer,
    text: &str,
    add_special_tokens: bool,
    max_threads: usize,
) -> Option<Vec<std::ops::Range<usize>>> {
    if text.len() < PARALLEL_ENCODE_MIN_BYTES
        || !tokenizer_is_parallel_eligible(tokenizer, add_special_tokens)
    {
        return None;
    }
    let threads = max_threads
        .min(PARALLEL_ENCODE_MAX_THREADS)
        .min(text.len() / PARALLEL_ENCODE_TARGET_CHUNK_BYTES);
    if threads < 2 {
        return None;
    }
    let max_added_len = tokenizer
        .get_added_vocabulary()
        .get_vocab()
        .keys()
        .map(String::len)
        .max()
        .unwrap_or(0);
    // Reserve space beyond the longest added token so single-word boundary checks
    // (one character before/after the match) also fit inside the verified window.
    let straddle_half = max_added_len
        .saturating_add(16)
        .max(PARALLEL_ENCODE_MIN_STRADDLE_BYTES);
    let bytes = text.as_bytes();
    let mut cuts = Vec::with_capacity(threads - 1);
    let mut prev_cut = 0usize;
    for i in 1..threads {
        let target = (text.len() * i) / threads;
        let lo = target.max(prev_cut + PARALLEL_ENCODE_MIN_CHUNK_BYTES);
        let hi = (target + PARALLEL_ENCODE_SEARCH_WINDOW_BYTES)
            .min(text.len().saturating_sub(PARALLEL_ENCODE_MIN_CHUNK_BYTES));
        if lo >= hi {
            continue;
        }
        // Prefer splitting right after a newline run; fall back to before an ASCII space
        // preceded by non-whitespace for single-line payloads (e.g. minified JSON).
        let mut candidate = None;
        for pos in lo..hi {
            if bytes[pos - 1] == b'\n'
                && bytes[pos] != b'\n'
                && bytes[pos] != b'\r'
                && text.is_char_boundary(pos)
            {
                candidate = Some(pos);
                break;
            }
        }
        if candidate.is_none() {
            for pos in lo..hi {
                if bytes[pos] == b' '
                    && text.is_char_boundary(pos)
                    && !text[..pos].chars().next_back().is_some_and(char::is_whitespace)
                {
                    candidate = Some(pos);
                    break;
                }
            }
        }
        if let Some(cut) = candidate
            && verify_split_boundary(tokenizer, text, cut, prev_cut, straddle_half)
        {
            cuts.push(cut);
            prev_cut = cut;
        }
    }
    if cuts.is_empty() {
        return None;
    }
    let mut ranges = Vec::with_capacity(cuts.len() + 1);
    let mut start = 0;
    for cut in cuts {
        ranges.push(start..cut);
        start = cut;
    }
    ranges.push(start..text.len());
    Some(ranges)
}

fn map_tokenizer_error(error: tokenizers::Error) -> Error {
    Error::frontend(FrontendError::Tokenizer(Failure::boxed(
        error.to_string(),
        error,
    )))
}

fn encode_with_budget(
    tokenizer: &Tokenizer,
    text: &str,
    add_special_tokens: bool,
    budget: &EncodeThreadBudget,
) -> Result<(Vec<u32>, Vec<(usize, usize)>)> {
    let desired = text.len() / PARALLEL_ENCODE_TARGET_CHUNK_BYTES;
    if text.len() < PARALLEL_ENCODE_MIN_BYTES
        || desired < 2
        || budget.max_threads() < 2
        || !tokenizer_is_parallel_eligible(tokenizer, add_special_tokens)
    {
        let encoding = tokenizer
            .encode(text, add_special_tokens)
            .map_err(map_tokenizer_error)?;
        return Ok((encoding.get_ids().to_vec(), encoding.get_offsets().to_vec()));
    }
    let mut permit = budget.acquire(desired);
    let Some(ranges) =
        find_parallel_chunks_with_threads(tokenizer, text, add_special_tokens, permit.threads())
    else {
        permit.shrink_to(1);
        let encoding = tokenizer
            .encode(text, add_special_tokens)
            .map_err(map_tokenizer_error)?;
        return Ok((encoding.get_ids().to_vec(), encoding.get_offsets().to_vec()));
    };
    permit.shrink_to(ranges.len());
    let encode_chunk = |range: std::ops::Range<usize>| -> Result<(Vec<u32>, Vec<(usize, usize)>)> {
        let start = range.start;
        let encoding = tokenizer
            .encode(&text[range], false)
            .map_err(map_tokenizer_error)?;
        let ids = encoding.get_ids().to_vec();
        let offsets = encoding
            .get_offsets()
            .iter()
            .map(|&(a, b)| (start + a, start + b))
            .collect();
        Ok((ids, offsets))
    };
    let parts = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(ranges.len() - 1);
        for range in ranges[1..].iter().cloned() {
            handles.push(scope.spawn(move || {
                #[cfg(test)]
                let _helper = budget.enter_helper();
                encode_chunk(range)
            }));
        }
        let mut results = Vec::with_capacity(ranges.len());
        results.push(encode_chunk(ranges[0].clone()));
        for handle in handles {
            results.push(handle.join().unwrap());
        }
        results
    });
    let mut total = 0usize;
    let mut decoded = Vec::with_capacity(parts.len());
    for part in parts {
        let (ids, offsets) = part?;
        total += ids.len();
        decoded.push((ids, offsets));
    }
    let mut ids = Vec::with_capacity(total);
    let mut offsets = Vec::with_capacity(total);
    for (part_ids, part_offsets) in decoded {
        ids.extend_from_slice(&part_ids);
        offsets.extend_from_slice(&part_offsets);
    }
    Ok((ids, offsets))
}

const TOKEN_NORMAL: u8 = 0;
const TOKEN_ADDED_LEXICAL: u8 = 1;
const TOKEN_ADDED_CONTROL: u8 = 2;
const TOKEN_CLASS_DENSE_SPAN_LIMIT: u64 = 524_288;

/// Immutable added-token and control-token classifier precomputed from a
/// `Tokenizer`'s added vocabulary and `Frontend::controls`.
///
/// Ordinary vocabulary tokens outside `min_added..=max_added` resolve in a
/// single unsigned range check with zero memory accesses; tokens inside the
/// added-ID span use a compact 2-bit-per-token bitset (falling back to binary
/// search on a sorted sparse table only when added IDs span more than
/// `TOKEN_CLASS_DENSE_SPAN_LIMIT`).
#[derive(Clone, Debug)]
struct TokenClassTable {
    min_added: u32,
    max_added: u32,
    dense_bits: Vec<u64>,
    sparse: Vec<(u32, u8)>,
}

impl TokenClassTable {
    #[cfg(test)]
    fn empty() -> Self {
        Self {
            min_added: 1,
            max_added: 0,
            dense_bits: Vec::new(),
            sparse: Vec::new(),
        }
    }

    fn from_added_and_controls(
        added_ids: impl IntoIterator<Item = u32>,
        controls: &std::collections::HashSet<u32>,
    ) -> Self {
        let mut entries: Vec<(u32, u8)> = Vec::new();
        let mut min_id = u32::MAX;
        let mut max_id = 0u32;
        for id in added_ids {
            let class = if controls.contains(&id) {
                TOKEN_ADDED_CONTROL
            } else {
                TOKEN_ADDED_LEXICAL
            };
            min_id = min_id.min(id);
            max_id = max_id.max(id);
            entries.push((id, class));
        }
        if entries.is_empty() {
            return Self {
                min_added: 1,
                max_added: 0,
                dense_bits: Vec::new(),
                sparse: Vec::new(),
            };
        }
        let span = u64::from(max_id) - u64::from(min_id) + 1;
        if span <= TOKEN_CLASS_DENSE_SPAN_LIMIT {
            let words = (span as usize).div_ceil(32);
            let mut dense_bits = vec![0u64; words];
            for (id, class) in entries {
                let off = (id - min_id) as usize;
                let word = &mut dense_bits[off >> 5];
                let shift = (off & 31) << 1;
                *word = (*word & !(3u64 << shift)) | (u64::from(class) << shift);
            }
            Self {
                min_added: min_id,
                max_added: max_id,
                dense_bits,
                sparse: Vec::new(),
            }
        } else {
            entries.sort_unstable_by_key(|&(id, _)| id);
            entries.dedup_by_key(|entry| entry.0);
            Self {
                min_added: min_id,
                max_added: max_id,
                dense_bits: Vec::new(),
                sparse: entries,
            }
        }
    }

    fn build(tokenizer: &Tokenizer, controls: &std::collections::HashSet<u32>) -> Self {
        let added = tokenizer.get_added_vocabulary().get_added_tokens_decoder();
        Self::from_added_and_controls(added.keys().copied(), controls)
    }

    #[inline]
    fn classify(&self, id: u32) -> u8 {
        if id < self.min_added || id > self.max_added {
            return TOKEN_NORMAL;
        }
        if !self.dense_bits.is_empty() {
            let off = (id - self.min_added) as usize;
            ((self.dense_bits[off >> 5] >> ((off & 31) << 1)) & 3) as u8
        } else {
            self.sparse
                .binary_search_by_key(&id, |&(k, _)| k)
                .map_or(TOKEN_NORMAL, |idx| self.sparse[idx].1)
        }
    }
}

pub struct Frontend {
    prompt_encoder: PromptEncoder,
    image_placeholder_token_id: Option<u32>,
    tokenizer: Tokenizer,
    /// The tokenizer without its added vocabulary, for text that must not spell controls.
    ordinary_tokenizer: Tokenizer,
    /// The added tokens that request text may not spell: the special tokens, the ones the chat
    /// template or the image settings name, and the ones the prepared syntax names (see
    /// `with_controls`). Other added tokens, such as `/nothink`, are lexical: request text that
    /// spells one tokenizes to that token.
    controls: std::collections::HashSet<u32>,
    /// Precomputed classifier synchronizing `tokenizer`'s added vocabulary and `controls`.
    token_classes: TokenClassTable,
    /// The control that request text positions images with, when the image layout allows it.
    spelled_image_placeholder: Option<u32>,
    template_encoding: TemplateEncoding,
    template: Option<jinja::CompiledTemplate>,
    template_source: String,
    bos_token_id: Option<u32>,
    effort_levels: std::sync::OnceLock<Vec<String>>,
    vocabulary_bytes: std::sync::OnceLock<Result<vocabulary::VocabularyBytes>>,
    byte_level_decoder: std::sync::OnceLock<Option<vocabulary::ByteLevelDecoderTable>>,
    inline_system_messages: std::sync::OnceLock<bool>,
    defaults: Map<String, Json>,
    encode_threads: EncodeThreadBudget,
}

impl Frontend {
    pub fn prompt_encoder(&self) -> PromptEncoder {
        self.prompt_encoder
    }
    pub fn with_template_encoding(mut self, encoding: TemplateEncoding) -> Self {
        self.template_encoding = encoding;
        self
    }
    #[cfg(any(test, feature = "server"))]
    pub(crate) fn max_encode_threads(&self) -> usize {
        self.encode_threads.max_threads()
    }
    #[cfg(any(test, feature = "server"))]
    pub(crate) fn with_max_encode_threads(mut self, max_threads: usize) -> Self {
        self.encode_threads = EncodeThreadBudget::new(max_threads);
        self
    }
    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    /// Resolves advisory effort against the vocabulary accepted by the prepared template.
    pub fn resolve_effort<'a>(&self, candidates: &'a [&str]) -> Result<&'a str> {
        if self.prompt_encoder == PromptEncoder::TmlV0 {
            return candidates
                .iter()
                .copied()
                .find(|level| tml::effort_level(level))
                .ok_or_else(|| deepseek::invalid("unsupported reasoning effort"));
        }
        if self.prompt_encoder != PromptEncoder::Jinja {
            return candidates
                .iter()
                .copied()
                .find(|level| matches!(*level, "low" | "high" | "xhigh" | "max"))
                .ok_or_else(|| deepseek::invalid("unsupported reasoning effort"));
        }
        let accepted = self.effort_levels.get_or_init(|| {
            let mut context = self.defaults.clone();
            context.insert(
                "messages".into(),
                serde_json::json!([{"role":"user","content":"Hello"}]),
            );
            context.insert("enable_thinking".into(), true.into());
            context.insert("thinking_mode".into(), "thinking".into());
            context.insert("add_generation_prompt".into(), true.into());
            context.insert("continue_final_message".into(), false.into());
            let render = |effort: &str| {
                let mut probe = context.clone();
                probe.insert("reasoning_effort".into(), effort.into());
                self.template
                    .as_ref()
                    .unwrap()
                    .render(&probe, &[])
                    .ok()
                    .map(|rendered| rendered.text)
            };
            let fallback = render("__flare_unknown_effort__");
            let rendered: Vec<(&str, String)> = ["low", "medium", "high", "xhigh", "max"]
                .into_iter()
                .filter_map(|effort| render(effort).map(|out| (effort, out)))
                .collect();
            let has_distinct = fallback
                .as_deref()
                .is_some_and(|fb| rendered.iter().any(|(_, out)| out != fb));
            rendered
                .into_iter()
                .filter(|(effort, out)| {
                    !has_distinct
                        || *effort != "medium"
                        || fallback.as_deref() != Some(out.as_str())
                })
                .map(|(effort, _)| effort.to_owned())
                .collect()
        });
        candidates
            .iter()
            .copied()
            .find(|candidate| accepted.iter().any(|level| level == candidate))
            .ok_or_else(|| {
                Error::admission(
                    crate::AdmissionError::Feature,
                    "prepared chat template does not accept the requested reasoning effort",
                )
            })
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }
    pub fn template_default(&self, name: &str) -> Option<&Json> {
        self.defaults.get(name)
    }

    pub fn normalize_inline_system_messages(&self, messages: &mut [Json]) -> Result<()> {
        if self.prompt_encoder != PromptEncoder::Jinja {
            return Ok(());
        }
        if !messages.iter().skip(1).any(|m| m["role"] == "system") {
            return Ok(());
        }
        let supported = self.inline_system_messages.get_or_init(|| {
            let marker = "FLARE_INLINE_SYSTEM_PROBE";
            let mut context = self.defaults.clone();
            context.insert(
                "messages".into(),
                serde_json::json!([
                    {"role":"system","content":"Instructions"},
                    {"role":"user","content":"Hello"},
                    {"role":"system","content":marker},
                    {"role":"user","content":"Continue"}
                ]),
            );
            context.insert("add_generation_prompt".into(), false.into());
            context.insert("continue_final_message".into(), false.into());
            self.template
                .as_ref()
                .unwrap()
                .render(&context, &[])
                .is_ok_and(|rendered| rendered.text.contains(marker))
        });
        if *supported {
            return Ok(());
        }
        for message in messages.iter_mut().skip(1) {
            if message["role"] != "system" {
                continue;
            }
            let invalid = || {
                Error::frontend(FrontendError::Input(Failure::new(
                    "inline system messages require text content",
                )))
            };
            let text = match &message["content"] {
                Json::String(text) => text.clone(),
                Json::Array(parts) => parts
                    .iter()
                    .map(|part| {
                        if part["type"] != "text" {
                            return Err(invalid());
                        }
                        part["text"].as_str().ok_or_else(invalid)
                    })
                    .collect::<Result<Vec<_>>>()?
                    .join("\n\n"),
                _ => return Err(invalid()),
            };
            message["role"] = "user".into();
            message["content"] = format!("<system>{text}</system>").into();
        }
        Ok(())
    }

    pub fn load(assets: FrontendAssets, template_defaults: Map<String, Json>) -> Result<Self> {
        Self::load_encoder(assets, template_defaults, PromptEncoder::Jinja, None)
    }

    pub fn load_with_settings(
        assets: FrontendAssets,
        template_defaults: Map<String, Json>,
        settings: &FrontendSettings,
    ) -> Result<Self> {
        if settings.prompt_encoder != PromptEncoder::Jinja && assets.chat_template.is_some() {
            return Err(deepseek::invalid(
                "official prompt encoding does not use a chat template asset",
            ));
        }
        if settings.prompt_encoder != PromptEncoder::Jinja
            && matches!(settings.template_encoding, TemplateEncoding::TokenSegments)
        {
            return Err(deepseek::invalid(
                "official prompt encoding requires text template encoding",
            ));
        }
        Self::load_encoder(
            assets,
            template_defaults,
            settings.prompt_encoder,
            settings.image_placeholder_token_id,
        )
        .map(|frontend| {
            frontend
                .with_template_encoding(settings.template_encoding)
                .with_image_placeholder_text(settings)
        })
    }

    /// Records the token that request text may spell to position images.
    fn with_image_placeholder_text(mut self, settings: &FrontendSettings) -> Self {
        #[cfg(feature = "images")]
        let text = settings
            .image
            .as_ref()
            .and_then(images::ImageSettings::spelled_placeholder);
        #[cfg(not(feature = "images"))]
        let text = {
            let _ = settings;
            None::<&str>
        };
        self.spelled_image_placeholder = text.and_then(|text| self.tokenizer.token_to_id(text));
        self.controls.extend(self.spelled_image_placeholder);
        self.token_classes = TokenClassTable::build(&self.tokenizer, &self.controls);
        self
    }

    /// Adds the tokens that the prepared syntax names as markers (reasoning and tool-call
    /// delimiters, image tokens) to the controls. Such a marker is a control even when the
    /// tokenizer does not mark it special and the chat template does not name it. Tokens outside
    /// the added vocabulary, and whitespace, are ignored.
    pub fn with_controls(mut self, tokens: impl IntoIterator<Item = u32>) -> Self {
        let added = self.tokenizer.get_added_vocabulary().get_added_tokens_decoder();
        self.controls.extend(
            tokens
                .into_iter()
                .filter(|id| added.get(id).is_some_and(|token| !token.content.trim().is_empty())),
        );
        self.token_classes = TokenClassTable::build(&self.tokenizer, &self.controls);
        self
    }

    fn load_encoder(
        assets: FrontendAssets,
        template_defaults: Map<String, Json>,
        prompt_encoder: PromptEncoder,
        image_placeholder_token_id: Option<u32>,
    ) -> Result<Self> {
        let mut tokenizer = Tokenizer::from_bytes(assets.tokenizer.read()?).map_err(|error| {
            Error::frontend(FrontendError::Tokenizer(Failure::boxed(
                format!("invalid tokenizer: {error}"),
                error,
            )))
        })?;
        tokenizer.with_truncation(None).map_err(|error| {
            Error::frontend(FrontendError::Tokenizer(Failure::boxed(
                error.to_string(),
                error,
            )))
        })?;
        tokenizer.with_padding(None);
        boundaries::preserve_offsets(&mut tokenizer);
        if prompt_encoder != PromptEncoder::Jinja
            && image_placeholder_token_id.is_some_and(|id| tokenizer.id_to_token(id).is_none())
        {
            return Err(deepseek::invalid(
                "image placeholder token ID is absent from the checkpoint tokenizer",
            ));
        }
        let template_bytes = match assets.chat_template {
            Some(asset) if prompt_encoder == PromptEncoder::Jinja => asset.read()?,
            _ if prompt_encoder != PromptEncoder::Jinja => Vec::new(),
            _ => {
                return Err(deepseek::invalid(
                    "Jinja prompt encoding requires a chat template asset",
                ));
            }
        };
        let template_source = String::from_utf8(template_bytes).map_err(|error| {
            Error::frontend(FrontendError::Template(Failure::caused_by(
                format!("chat template is not UTF-8: {error}"),
                error,
            )))
        })?;
        let template = if prompt_encoder == PromptEncoder::Jinja {
            Some(templates::compile(&template_source).map_err(|error| {
                Error::frontend(FrontendError::Template(Failure::caused_by(error.to_string(), error)))
            })?)
        } else { None };
        let bos_token_id = assets
            .tokens
            .bos_token
            .as_deref()
            .and_then(|token| tokenizer.token_to_id(token));
        let mut defaults = Map::new();
        for (name, value) in [
            ("bos_token", assets.tokens.bos_token),
            ("eos_token", assets.tokens.eos_token),
            ("unk_token", assets.tokens.unk_token),
            ("sep_token", assets.tokens.sep_token),
            ("pad_token", assets.tokens.pad_token),
            ("cls_token", assets.tokens.cls_token),
            ("mask_token", assets.tokens.mask_token),
        ] {
            if let Some(value) = value {
                defaults.insert(name.into(), Json::String(value));
            }
        }
        if let Some(tokens) = assets.tokens.additional_special_tokens {
            defaults.insert(
                "additional_special_tokens".into(),
                Json::Array(tokens.values.into_iter().map(Json::String).collect()),
            );
        }
        defaults.insert(
            "add_generation_prompt".into(),
            Json::Bool(prompt_encoder != PromptEncoder::Jinja),
        );
        defaults.insert("tools".into(), Json::Null);
        defaults.insert("documents".into(), Json::Null);
        defaults.extend(template_defaults);
        let mut ordinary_tokenizer = tokenizer.clone();
        ordinary_tokenizer.with_added_vocabulary(tokenizers::AddedVocabulary::new());
        // A token the template names in its text or writes through a default (a special-token
        // string of the tokenizer config, a recipe default, nested ones included) is a control.
        // Whitespace alone is never a marker, however often a template writes it.
        let controls = tokenizer
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .iter()
            .filter(|(_, token)| {
                token.special
                    || (!token.content.trim().is_empty()
                        && (template_source.contains(&token.content)
                            || defaults.values().any(|value| json_names(value, &token.content))))
            })
            .map(|(&id, _)| id)
            .chain(image_placeholder_token_id)
            .collect();
        let token_classes = TokenClassTable::build(&tokenizer, &controls);
        let frontend = Self {
            prompt_encoder,
            image_placeholder_token_id,
            bos_token_id,
            vocabulary_bytes: Default::default(),
            byte_level_decoder: Default::default(),
            effort_levels: Default::default(),
            inline_system_messages: Default::default(),
            tokenizer,
            ordinary_tokenizer,
            controls,
            token_classes,
            spelled_image_placeholder: None,
            template_encoding: TemplateEncoding::Text,
            template,
            template_source,
            defaults,
            encode_threads: EncodeThreadBudget::new(default_parallel_encode_threads()),
        };
        match prompt_encoder {
            PromptEncoder::Jinja => {}
            PromptEncoder::TmlV0 => tml::validate_defaults(&frontend)?,
            PromptEncoder::DeepseekV4 | PromptEncoder::DeepseekV41 => deepseek::validate_defaults(&frontend)?,
        }
        // Pre-warm the compact ByteLevel decode table at startup so the first
        // streaming request pays zero table-construction latency.
        let _ = frontend.byte_level_decoder();
        Ok(frontend)
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        Ok(encode_with_budget(&self.tokenizer, text, add_special_tokens, &self.encode_threads)?.0)
    }

    /// Encodes `text` without the added vocabulary, so a spelled control stays ordinary text.
    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>> {
        Ok(encode_with_budget(&self.ordinary_tokenizer, text, false, &self.encode_threads)?.0)
    }

    pub fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        if let Some(table) = self.byte_level_decoder() {
            return Ok(table.decode_batch(token_ids, skip_special_tokens));
        }
        self.tokenizer
            .decode(token_ids, skip_special_tokens)
            .map_err(|error| {
                Error::frontend(FrontendError::Tokenizer(Failure::boxed(
                    error.to_string(),
                    error,
                )))
            })
    }

    fn byte_level_decoder(&self) -> Option<&vocabulary::ByteLevelDecoderTable> {
        self.byte_level_decoder
            .get_or_init(|| vocabulary::ByteLevelDecoderTable::from_tokenizer(&self.tokenizer))
            .as_ref()
    }

    pub fn render_chat(
        &self,
        messages: &[Json],
        options: &Map<String, Json>,
    ) -> Result<RenderedPrompt> {
        match self.prompt_encoder {
            PromptEncoder::Jinja => {}
            PromptEncoder::TmlV0 => return tml::render(self, messages, options),
            PromptEncoder::DeepseekV4 | PromptEncoder::DeepseekV41 => {
                return deepseek::render(self, messages, options);
            }
        }
        if messages.is_empty() {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "Cannot apply chat template to an empty conversation. Provide at least one message.",
            ))));
        }
        Ok(self.render_jinja_inner(messages, options, None, false)?.0)
    }

    /// Renders `messages` while reusing verified tokenized prefixes from `previous` when
    /// available, returning `(rendered_prompt, next_prefix, reused_prefix_tokens)`.
    pub fn render_chat_with_prefix(
        &self,
        messages: &[Json],
        options: &Map<String, Json>,
        previous: Option<&RenderedPrefix>,
    ) -> Result<(RenderedPrompt, Option<RenderedPrefix>, usize)> {
        match self.prompt_encoder {
            PromptEncoder::Jinja => {}
            PromptEncoder::TmlV0 => {
                return tml::render_with_prefix(self, messages, options, previous, true);
            }
            PromptEncoder::DeepseekV4 | PromptEncoder::DeepseekV41 => {
                return deepseek::render_with_prefix(self, messages, options, previous, true);
            }
        }
        if messages.is_empty() {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "Cannot apply chat template to an empty conversation. Provide at least one message.",
            ))));
        }
        self.render_jinja_inner(messages, options, previous, true)
    }

    fn render_jinja_inner(
        &self,
        messages: &[Json],
        options: &Map<String, Json>,
        previous: Option<&RenderedPrefix>,
        build_prefix: bool,
    ) -> Result<(RenderedPrompt, Option<RenderedPrefix>, usize)> {
        let mut context = self.defaults.clone();
        context.extend(options.clone());
        let continuation = match context.remove("continue_final_message") {
            None | Some(Json::Null | Json::Bool(false)) => None,
            Some(Json::Bool(true)) => Some("content".to_owned()),
            Some(Json::String(field)) if field.is_empty() => None,
            Some(Json::String(field)) => Some(field),
            _ => {
                return Err(Error::frontend(FrontendError::Input(Failure::new(
                    "continue_final_message must be a boolean or field name",
                ))));
            }
        };
        if continuation.is_some() && context.get("add_generation_prompt") == Some(&Json::Bool(true))
        {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "continue_final_message and add_generation_prompt are not compatible. Use continue_final_message when you want the model to continue the final message, and add_generation_prompt when you want to add a header that will prompt it to start a new assistant message instead.",
            ))));
        }
        if let Some(tools) = context.get("tools").filter(|value| !value.is_null()) {
            if !tools
                .as_array()
                .is_some_and(|values| values.iter().all(Json::is_object))
            {
                return Err(Error::frontend(FrontendError::Input(Failure::new(
                    "Tools should either be a JSON schema, or a callable function with type hints and a docstring suitable for auto-conversion to a schema.",
                ))));
            }
        }
        if let Some(documents) = context.get("documents").filter(|value| !value.is_null()) {
            if !documents
                .as_array()
                .is_some_and(|values| values.iter().all(Json::is_object))
            {
                return Err(Error::frontend(FrontendError::Input(Failure::new(
                    "Documents should be a list of dicts with 'title' and 'text' keys!",
                ))));
            }
        }
        let mut messages = messages.to_vec();
        let mut image_sources = Vec::new();
        let mut image_checkpoint_hints = Vec::new();
        let mut checkpoint_hints = Vec::new();
        for (index, message) in messages.iter_mut().enumerate() {
            if !message.is_object() {
                return Err(deepseek::invalid("messages must contain objects"));
            }
            let msg_hints_start = checkpoint_hints.len();
            if let Some(Json::Array(hints)) =
                message.as_object_mut().unwrap().remove("_checkpoint_hints")
            {
                checkpoint_hints.extend(
                    hints
                        .iter()
                        .filter_map(|hint| hint.as_u64().map(|count| (index, count as usize))),
                );
            }
            if let Some(parts) = message.get_mut("content").and_then(Json::as_array_mut) {
                for (part_index, part) in parts.iter_mut().enumerate() {
                    let kind = part
                        .get("type")
                        .and_then(Json::as_str)
                        .ok_or_else(|| deepseek::invalid("message content part requires type"))?;
                    if kind == "text" && !part.get("text").is_some_and(Json::is_string) {
                        return Err(deepseek::invalid("text content must be a string"));
                    }
                    if kind == "image_url" {
                        let url = part["image_url"]["url"]
                            .as_str()
                            .ok_or_else(|| deepseek::invalid("image_url.url must be a string"))?;
                        if checkpoint_hints[msg_hints_start..]
                            .contains(&(index, part_index + 1))
                        {
                            image_checkpoint_hints.push(image_sources.len());
                        }
                        let image_index = image_sources.len();
                        image_sources.push(url.to_owned());
                        *part = serde_json::json!({"type":"image", "image_index":image_index});
                    }
                }
            }
        }
        let final_text = continuation
            .map(|field| self.mark_continuation(&mut messages, &field))
            .transpose()?;
        context.insert("messages".into(), Json::Array(messages));
        let default_names: Vec<_> = self
            .defaults
            .keys()
            .filter(|name| !options.contains_key(*name) && name.as_str() != "messages")
            .map(String::as_str)
            .collect();
        let rendered = self
            .template
            .as_ref()
            .unwrap()
            .render_with_defaults(&context, &checkpoint_hints, &default_names)
            .map_err(|error| {
                Error::frontend(FrontendError::Template(Failure::caused_by(
                    error.message.clone(),
                    error,
                )))
            })?;
        let ordinary = rendered.ordinary;
        let marks = rendered.marks;
        let rendered = rendered.text;
        let mut hint_bytes = marks
            .iter()
            .filter_map(|mark| match mark {
                jinja::Mark::Hint(byte) => Some(*byte),
                _ => None,
            })
            .collect();
        let segmented = matches!(self.template_encoding, TemplateEncoding::TokenSegments);
        let (mut segments, mut text, byte_boundaries) = if segmented {
            let segments = token_segments(&rendered, &mut hint_bytes).map_err(|error| {
                Error::frontend(FrontendError::Template(Failure::caused_by(
                    "chat template must render an array of text and allow_special segments",
                    error,
                )))
            })?;
            order_segment_images(&segments, &mut image_sources, &mut image_checkpoint_hints)?;
            let mut segment_ends = Vec::with_capacity(segments.len() + 1);
            segment_ends.push(0usize);
            for segment in &segments {
                segment_ends.push(segment_ends.last().unwrap() + segment.text.len());
            }
            let total_bytes = *segment_ends.last().unwrap();
            let mut byte_boundaries = Vec::with_capacity(marks.len());
            for mark in marks {
                match mark {
                    jinja::Mark::Hint(_) => {}
                    jinja::Mark::Position(count) => {
                        byte_boundaries.push(*segment_ends.get(count).ok_or_else(|| {
                            deepseek::invalid("mark position exceeds the rendered segment count")
                        })?);
                    }
                    _ => {
                        return Err(deepseek::invalid(
                            "text templates require byte marks; segmented templates require segment-count marks",
                        ));
                    }
                }
            }
            let mut text = String::with_capacity(total_bytes);
            for segment in &segments {
                text.push_str(&segment.text);
            }
            (segments, text, byte_boundaries)
        } else {
            let total_bytes = rendered.len();
            let mut byte_boundaries = Vec::with_capacity(marks.len());
            for mark in marks {
                match mark {
                    jinja::Mark::Hint(_) => {}
                    jinja::Mark::Byte(byte) if byte <= total_bytes => {
                        byte_boundaries.push(byte);
                    }
                    _ => {
                        return Err(deepseek::invalid(
                            "text templates require byte marks; segmented templates require segment-count marks",
                        ));
                    }
                }
            }
            (Vec::new(), rendered, byte_boundaries)
        };
        let continued = final_text.is_some();
        if let Some(final_text) = final_text {
            let marker = "CONTINUE_FINAL_MESSAGE_TAG";
            let index = text.rfind(marker).filter(|_| text.contains(final_text.trim())).ok_or_else(|| Error::frontend(FrontendError::Input(Failure::new("continue_final_message is set but the final message does not appear in the chat after applying the chat template!"))))?;
            let preserved_space = text[index + marker.len()..].starts_with(' ');
            text.truncate(index);
            if !preserved_space {
                text.truncate(text.trim_end().len());
            }
        }
        let marks_monotonic = !byte_boundaries.windows(2).any(|w| w[0] > w[1]);
        if !segmented && !continued && hint_bytes.is_empty() && marks_monotonic
            && let Some(RenderedPrefix {
                kind:
                    prefix::PrefixKind::JinjaText {
                        text: prev_text,
                        token_ids: prev_ids,
                        ordinary: prev_ordinary,
                        cuts: prev_cuts,
                        mark_ends: prev_marks,
                        has_images: prev_images,
                    },
            }) = previous
            && (self.spelled_image_placeholder.is_none()
                || (!*prev_images && image_sources.is_empty()))
            && tokenizer_is_parallel_eligible(&self.tokenizer, false)
        {
            if let Some((token_ids, message_boundaries, next_prefix, reused)) =
                self.try_reuse_jinja_text_prefix(
                    &text,
                    &ordinary,
                    &byte_boundaries,
                    image_sources.len(),
                    prev_text,
                    prev_ids,
                    prev_ordinary,
                    prev_cuts,
                    prev_marks,
                    build_prefix,
                )?
            {
                return Ok((
                    RenderedPrompt {
                        message_boundaries,
                        text,
                        token_ids,
                        image_sources,
                        image_checkpoint_hints,
                        ordinary,
                    },
                    next_prefix,
                    reused,
                ));
            }
        }
        if segmented && !continued && hint_bytes.is_empty() && marks_monotonic
            && let Some(RenderedPrefix {
                kind:
                    prefix::PrefixKind::JinjaSegments {
                        text: prev_text,
                        token_ids: prev_ids,
                        segments: prev_segs,
                        mark_ends: prev_marks,
                    },
            }) = previous
        {
            if let Some((token_ids, message_boundaries, next_prefix, reused)) =
                self.try_reuse_jinja_segments_prefix(
                    &text,
                    &segments,
                    &byte_boundaries,
                    prev_text,
                    prev_ids,
                    prev_segs,
                    prev_marks,
                    build_prefix,
                )?
            {
                return Ok((
                    RenderedPrompt {
                        message_boundaries,
                        text,
                        token_ids,
                        image_sources,
                        image_checkpoint_hints,
                        ordinary: Vec::new(),
                    },
                    next_prefix,
                    reused,
                ));
            }
        }
        let mut token_ids = Vec::new();
        let mut offsets = Vec::new();
        let mut text_cuts = Vec::new();
        let mut dirty_tokens = Vec::new();
        let mut seg_meta = Vec::new();
        if segmented {
            let mut remaining = text.len();
            let mut byte_start = 0usize;
            for segment in &mut segments {
                segment.text.truncate(remaining.min(segment.text.len()));
                remaining -= segment.text.len();
                let tokenizer = if segment.allow_special {
                    &self.tokenizer
                } else {
                    &self.ordinary_tokenizer
                };
                let (seg_ids, seg_offsets) = encode_with_budget(
                    tokenizer,
                    &segment.text,
                    false,
                    &self.encode_threads,
                )?;
                let first = token_ids.len();
                token_ids.extend_from_slice(&seg_ids);
                offsets.extend_from_slice(&seg_offsets);
                if byte_start != 0 {
                    for span in &mut offsets[first..] {
                        *span = (byte_start + span.0, byte_start + span.1);
                    }
                }
                byte_start += segment.text.len();
                if build_prefix {
                    seg_meta.push((byte_start, token_ids.len(), segment.allow_special));
                }
                if remaining == 0 {
                    break;
                }
            }
        } else {
            let (seg_ids, seg_offsets) = encode_with_budget(
                &self.tokenizer,
                &text,
                false,
                &self.encode_threads,
            )?;
            token_ids.reserve(seg_ids.len().saturating_add(64));
            offsets.reserve(seg_offsets.len().saturating_add(64));
            self.push_segment(
                &text,
                &ordinary,
                &seg_ids,
                &seg_offsets,
                image_sources.len(),
                &mut token_ids,
                &mut offsets,
                build_prefix.then_some(&mut text_cuts),
                build_prefix.then_some(&mut dirty_tokens),
            )?;
        }
        let message_boundaries =
            boundaries::token_ends(&byte_boundaries, &hint_bytes, &offsets, text.len())?;
        let next_prefix = build_prefix.then(|| {
            let mark_ends = prefix::record_mark_ends(&byte_boundaries, &offsets, text.len());
            if segmented {
                RenderedPrefix {
                    kind: prefix::PrefixKind::JinjaSegments {
                        text: text.clone(),
                        token_ids: token_ids.clone(),
                        segments: seg_meta,
                        mark_ends,
                    },
                }
            } else {
                prefix::add_clean_mark_cuts(&mut text_cuts, &mark_ends, &token_ids, &offsets, &dirty_tokens);
                RenderedPrefix {
                    kind: prefix::PrefixKind::JinjaText {
                        text: text.clone(),
                        token_ids: token_ids.clone(),
                        ordinary: ordinary.clone(),
                        cuts: text_cuts,
                        mark_ends,
                        has_images: !image_sources.is_empty(),
                    },
                }
            }
        });
        Ok((
            RenderedPrompt {
                message_boundaries,
                text,
                token_ids,
                image_sources,
                image_checkpoint_hints,
                // Segmented text is not the template output the ranges index.
                ordinary: if segmented { Vec::new() } else { ordinary },
            },
            next_prefix,
            0,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn try_reuse_jinja_text_prefix(
        &self,
        text: &str,
        ordinary: &[std::ops::Range<usize>],
        byte_boundaries: &[usize],
        images: usize,
        prev_text: &str,
        prev_ids: &[u32],
        prev_ordinary: &[std::ops::Range<usize>],
        prev_cuts: &[prefix::TextCut],
        prev_marks: &[(usize, Option<usize>)],
        build_prefix: bool,
    ) -> Result<Option<(Vec<u32>, Vec<usize>, Option<RenderedPrefix>, usize)>> {
        let lcp = prefix::longest_common_prefix(text.as_bytes(), prev_text.as_bytes());
        let cuts_sorted = prev_cuts.windows(2).all(|w| w[0].byte_end <= w[1].byte_end);
        let candidate_slice = if cuts_sorted {
            let end = prev_cuts.partition_point(|c| c.byte_end <= lcp);
            &prev_cuts[..end]
        } else {
            prev_cuts
        };
        for cut in candidate_slice.iter().rev() {
            if !cuts_sorted && cut.byte_end > lcp {
                continue;
            }
            if cut.byte_end == 0
                || cut.byte_end >= text.len()
                || cut.byte_end > prev_text.len()
                || cut.token_end == 0
                || cut.token_end > prev_ids.len()
            {
                continue;
            }
            if !prefix::ordinary_prefix_matches(ordinary, prev_ordinary, cut.byte_end) {
                continue;
            }
            let Some((last_id, last_span)) = verify_split_boundary_detail(
                &self.tokenizer,
                text,
                cut.byte_end,
                0,
                PARALLEL_ENCODE_MIN_STRADDLE_BYTES,
            ) else {
                continue;
            };
            if last_id != cut.last_token_id || last_span != cut.last_token_span {
                continue;
            }
            // Verify every byte mark strictly inside the prefix is known before encoding suffix.
            // Callers guarantee `byte_boundaries` is monotonic (`marks_monotonic`) and `prev_marks`
            // is sorted ascending by byte position, so a two-pointer scan is `O(prefix + marks)`.
            let prefix_bounds = byte_boundaries.partition_point(|&b| b < cut.byte_end);
            let mut mark_cursor = 0usize;
            let mut missing_mark = false;
            for &b in &byte_boundaries[..prefix_bounds] {
                while mark_cursor < prev_marks.len() && prev_marks[mark_cursor].0 < b {
                    mark_cursor += 1;
                }
                if mark_cursor >= prev_marks.len() || prev_marks[mark_cursor].0 != b {
                    missing_mark = true;
                    break;
                }
            }
            if missing_mark {
                continue;
            }
            let suffix = &text[cut.byte_end..];
            let suffix_ordinary = prefix::shift_ordinary_suffix(ordinary, cut.byte_end);
            let (seg_ids, seg_offsets) =
                encode_with_budget(&self.tokenizer, suffix, false, &self.encode_threads)?;
            let mut suffix_ids = Vec::with_capacity(seg_ids.len().saturating_add(64));
            let mut suffix_offsets = Vec::with_capacity(seg_offsets.len().saturating_add(64));
            let mut suffix_cuts = Vec::new();
            let mut suffix_dirty = Vec::new();
            let first_region_dirty = self.push_segment(
                suffix,
                &suffix_ordinary,
                &seg_ids,
                &seg_offsets,
                images,
                &mut suffix_ids,
                &mut suffix_offsets,
                build_prefix.then_some(&mut suffix_cuts),
                build_prefix.then_some(&mut suffix_dirty),
            )?;
            if !cut.after_closing_token && first_region_dirty {
                continue;
            }
            let total_tokens = cut.token_end + suffix_ids.len();
            let Some((mut message_boundaries, suffix_byte_marks)) = prefix::resolve_prefix_marks(
                byte_boundaries,
                cut.byte_end,
                cut.token_end,
                total_tokens,
                prev_marks,
            ) else {
                continue;
            };
            let suffix_boundary_tokens =
                boundaries::token_ends(&suffix_byte_marks, &[], &suffix_offsets, suffix.len())?;
            for tok in suffix_boundary_tokens {
                let shifted = cut.token_end + tok;
                if shifted < total_tokens && message_boundaries.last() != Some(&shifted) {
                    message_boundaries.push(shifted);
                }
            }
            let mut token_ids = Vec::with_capacity(total_tokens);
            token_ids.extend_from_slice(&prev_ids[..cut.token_end]);
            token_ids.extend_from_slice(&suffix_ids);
            let next_prefix = build_prefix.then(|| {
                let suffix_marks =
                    prefix::record_mark_ends(&suffix_byte_marks, &suffix_offsets, suffix.len());
                prefix::add_clean_mark_cuts(
                    &mut suffix_cuts,
                    &suffix_marks,
                    &suffix_ids,
                    &suffix_offsets,
                    &suffix_dirty,
                );
                let mut cuts = if cuts_sorted {
                    let keep = prev_cuts.partition_point(|c| c.byte_end <= cut.byte_end);
                    let mut out = Vec::with_capacity(keep + suffix_cuts.len());
                    out.extend_from_slice(&prev_cuts[..keep]);
                    out
                } else {
                    prev_cuts
                        .iter()
                        .filter(|c| c.byte_end <= cut.byte_end)
                        .cloned()
                        .collect()
                };
                for mut sc in suffix_cuts {
                    sc.byte_end += cut.byte_end;
                    sc.token_end += cut.token_end;
                    sc.last_token_span = (
                        sc.last_token_span.0 + cut.byte_end,
                        sc.last_token_span.1 + cut.byte_end,
                    );
                    if cuts.last().is_none_or(|c| c.byte_end < sc.byte_end) {
                        cuts.push(sc);
                    }
                }
                let keep_marks = prev_marks.partition_point(|&(b, _)| b < cut.byte_end);
                let has_cut_boundary = byte_boundaries.binary_search(&cut.byte_end).is_ok();
                let mut mark_ends =
                    Vec::with_capacity(keep_marks + usize::from(has_cut_boundary) + suffix_marks.len());
                mark_ends.extend_from_slice(&prev_marks[..keep_marks]);
                if has_cut_boundary {
                    mark_ends.push((cut.byte_end, Some(cut.token_end)));
                }
                for (b, tok) in suffix_marks {
                    mark_ends.push((b + cut.byte_end, tok.map(|t| t + cut.token_end)));
                }
                RenderedPrefix {
                    kind: prefix::PrefixKind::JinjaText {
                        text: text.to_owned(),
                        token_ids: token_ids.clone(),
                        ordinary: ordinary.to_vec(),
                        cuts,
                        mark_ends,
                        has_images: images > 0,
                    },
                }
            });
            return Ok(Some((token_ids, message_boundaries, next_prefix, cut.token_end)));
        }
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_reuse_jinja_segments_prefix(
        &self,
        text: &str,
        segments: &[TokenSegment],
        byte_boundaries: &[usize],
        prev_text: &str,
        prev_ids: &[u32],
        prev_segs: &[(usize, usize, bool)],
        prev_marks: &[(usize, Option<usize>)],
        build_prefix: bool,
    ) -> Result<Option<(Vec<u32>, Vec<usize>, Option<RenderedPrefix>, usize)>> {
        let mut matched = 0usize;
        let mut prev_byte_start = 0usize;
        let mut cut_byte = 0usize;
        let mut cut_tok = 0usize;
        for (segment, &(seg_byte_end, seg_tok_end, seg_special)) in
            segments.iter().zip(prev_segs.iter())
        {
            if segment.allow_special != seg_special
                || seg_byte_end > prev_text.len()
                || seg_tok_end > prev_ids.len()
                || segment.text.as_bytes() != &prev_text.as_bytes()[prev_byte_start..seg_byte_end]
            {
                break;
            }
            matched += 1;
            prev_byte_start = seg_byte_end;
            cut_byte = seg_byte_end;
            cut_tok = seg_tok_end;
        }
        if matched == 0 || cut_tok == 0 {
            return Ok(None);
        }
        if byte_boundaries
            .iter()
            .filter(|&&b| b < cut_byte)
            .any(|&b| prev_marks.binary_search_by_key(&b, |(m, _)| *m).is_err())
        {
            return Ok(None);
        }
        let mut suffix_ids = Vec::new();
        let mut suffix_offsets = Vec::new();
        let mut suffix_byte_start = 0usize;
        let mut seg_meta = if build_prefix {
            prev_segs[..matched].to_vec()
        } else {
            Vec::new()
        };
        for segment in &segments[matched..] {
            let tokenizer = if segment.allow_special {
                &self.tokenizer
            } else {
                &self.ordinary_tokenizer
            };
            let (seg_ids, seg_offsets) =
                encode_with_budget(tokenizer, &segment.text, false, &self.encode_threads)?;
            let first = suffix_offsets.len();
            suffix_ids.extend_from_slice(&seg_ids);
            suffix_offsets.extend_from_slice(&seg_offsets);
            for span in &mut suffix_offsets[first..] {
                *span = (suffix_byte_start + span.0, suffix_byte_start + span.1);
            }
            suffix_byte_start += segment.text.len();
            if build_prefix {
                seg_meta.push((
                    cut_byte + suffix_byte_start,
                    cut_tok + suffix_ids.len(),
                    segment.allow_special,
                ));
            }
        }
        let total_tokens = cut_tok + suffix_ids.len();
        let Some((mut message_boundaries, suffix_byte_marks)) = prefix::resolve_prefix_marks(
            byte_boundaries,
            cut_byte,
            cut_tok,
            total_tokens,
            prev_marks,
        ) else {
            return Ok(None);
        };
        let suffix_len = text.len() - cut_byte;
        let suffix_boundary_tokens =
            boundaries::token_ends(&suffix_byte_marks, &[], &suffix_offsets, suffix_len)?;
        for tok in suffix_boundary_tokens {
            let shifted = cut_tok + tok;
            if shifted < total_tokens && message_boundaries.last() != Some(&shifted) {
                message_boundaries.push(shifted);
            }
        }
        let mut token_ids = Vec::with_capacity(total_tokens);
        token_ids.extend_from_slice(&prev_ids[..cut_tok]);
        token_ids.extend_from_slice(&suffix_ids);
        let next_prefix = build_prefix.then(|| {
            let suffix_marks =
                prefix::record_mark_ends(&suffix_byte_marks, &suffix_offsets, suffix_len);
            let keep_marks = prev_marks.partition_point(|&(b, _)| b < cut_byte);
            let has_cut_boundary = byte_boundaries.binary_search(&cut_byte).is_ok();
            let mut mark_ends =
                Vec::with_capacity(keep_marks + usize::from(has_cut_boundary) + suffix_marks.len());
            mark_ends.extend_from_slice(&prev_marks[..keep_marks]);
            if has_cut_boundary {
                mark_ends.push((cut_byte, Some(cut_tok)));
            }
            for (b, tok) in suffix_marks {
                mark_ends.push((b + cut_byte, tok.map(|t| t + cut_tok)));
            }
            RenderedPrefix {
                kind: prefix::PrefixKind::JinjaSegments {
                    text: text.to_owned(),
                    token_ids: token_ids.clone(),
                    segments: seg_meta,
                    mark_ends,
                },
            }
        });
        Ok(Some((token_ids, message_boundaries, next_prefix, cut_tok)))
    }

    /// Appends the tokens of a prompt segment to `ids_out` and `offsets_out`, with byte spans
    /// relative to `text`, so that request text spelling a control stays ordinary. `ids` and
    /// `offsets` are the segment encoded with the added vocabulary. Added tokens other than
    /// spelled controls (template controls and lexical tokens such as `/nothink`) delimit
    /// regions; only a region that holds a spelled control is encoded again without the added
    /// vocabulary.
    ///
    /// For chunk-safe tokenizers, large clean spans within a dirty region are retained from pass 1
    /// across verified split boundaries so only narrow windows around spelled controls are
    /// re-encoded, falling back to full-region re-encoding whenever verified cuts are unavailable
    /// or spelled controls are dense. Any second encoding allocates host memory after the host
    /// cache is sized, drawing on the headroom `host_pool_budget` (`selene/src/offload.rs`) leaves
    /// unallocated: `host_service_headroom_bytes(total)` plus one twentieth of total memory.
    #[allow(clippy::too_many_arguments)]
    fn push_segment(
        &self,
        text: &str,
        ordinary: &[std::ops::Range<usize>],
        ids: &[u32],
        offsets: &[(usize, usize)],
        images: usize,
        ids_out: &mut Vec<u32>,
        offsets_out: &mut Vec<(usize, usize)>,
        mut cuts_out: Option<&mut Vec<prefix::TextCut>>,
        mut dirty_ranges_out: Option<&mut Vec<std::ops::Range<usize>>>,
    ) -> Result<bool> {
        let added = self
            .tokenizer
            .get_added_vocabulary()
            .get_added_tokens_decoder();
        // An added token with lstrip or rstrip also covers adjacent whitespace, which may be
        // request text. Only the token's own bytes decide whether the request spelled it.
        let spelled = |at: usize| {
            let (start, end) = offsets[at];
            let own = added.get(&ids[at]).and_then(|token| {
                let found = text.get(start..end)?.find(token.content.as_str())?;
                Some(start + found..start + found + token.content.len())
            });
            let own = own.unwrap_or(start..end);
            overlaps_ordinary(ordinary, own.start, own.end)
        };
        // The request positions images by spelling their placeholder when the spelled and
        // template-written placeholders together account for every attached image.
        // Skip the token scan entirely when `images == 0` (`requested > 0 && total == 0` is
        // impossible), and fuse total + spelled counts into one pass when `images > 0`.
        let positional = if images == 0 {
            None
        } else {
            self.spelled_image_placeholder.filter(|&id| {
                let mut total = 0usize;
                let mut requested = 0usize;
                for (at, &tok) in ids.iter().enumerate() {
                    if tok == id {
                        total += 1;
                        if spelled(at) {
                            requested += 1;
                        }
                    }
                }
                requested > 0 && total == images
            })
        };
        let (mut from, mut from_byte, mut dirty) = (0, 0, false);
        let mut first_region = true;
        let mut first_region_dirty = false;
        let classes = &self.token_classes;
        for at in 0..=ids.len() {
            if at < ids.len() {
                let id = ids[at];
                let class = classes.classify(id);
                let is_pos = positional == Some(id);
                if class == TOKEN_NORMAL && !is_pos {
                    continue;
                }
                if class == TOKEN_ADDED_CONTROL && !is_pos && spelled(at) {
                    dirty = true;
                    continue;
                }
                // Otherwise: `TOKEN_ADDED_LEXICAL`, unspelled `TOKEN_ADDED_CONTROL`,
                // or `positional == Some(id)` — closes the current region.
            }
            if first_region {
                first_region_dirty = dirty;
                first_region = false;
            }
            let out_start = ids_out.len();
            if dirty {
                let end = offsets.get(at).map_or(text.len(), |span| span.0);
                self.push_dirty_region(
                    text,
                    ids,
                    offsets,
                    from..at,
                    from_byte..end,
                    |idx| classes.classify(ids[idx]) == TOKEN_ADDED_CONTROL,
                    ids_out,
                    offsets_out,
                )?;
                if let Some(ranges) = dirty_ranges_out.as_deref_mut()
                    && ids_out.len() > out_start
                {
                    ranges.push(out_start..ids_out.len());
                }
            } else {
                ids_out.extend_from_slice(&ids[from..at]);
                offsets_out.extend_from_slice(&offsets[from..at]);
            }
            if at < ids.len() {
                ids_out.push(ids[at]);
                offsets_out.push(offsets[at]);
                from_byte = offsets[at].1;
                if let Some(cuts) = cuts_out.as_deref_mut()
                    && offsets[at].1 > 0
                {
                    cuts.push(prefix::TextCut {
                        byte_end: offsets[at].1,
                        token_end: ids_out.len(),
                        last_token_id: ids[at],
                        last_token_span: offsets[at],
                        after_closing_token: true,
                    });
                }
            }
            from = at + 1;
            dirty = false;
        }
        Ok(first_region_dirty)
    }

    /// Re-encodes a dirty region (`region_tokens`, covering `region_bytes`) without the added
    /// vocabulary while preserving clean spans from pass 1 across verified split boundaries.
    ///
    /// `is_spelled_control` identifies the spelled controls in `region_tokens` (all other added
    /// tokens close the region in `push_segment`). Clean gaps between those controls were encoded
    /// by pass 1 without added-token matches, so splitting a gap at a verified
    /// `ordinary_tokenizer` boundary whose straddling window stays inside the gap yields exact
    /// token and offset parity with re-encoding the entire region.
    #[allow(clippy::too_many_arguments)]
    fn push_dirty_region(
        &self,
        text: &str,
        ids: &[u32],
        offsets: &[(usize, usize)],
        region_tokens: std::ops::Range<usize>,
        region_bytes: std::ops::Range<usize>,
        is_spelled_control: impl Fn(usize) -> bool,
        ids_out: &mut Vec<u32>,
        offsets_out: &mut Vec<(usize, usize)>,
    ) -> Result<()> {
        if region_bytes.end.saturating_sub(region_bytes.start) < DIRTY_WINDOW_MIN_REGION_BYTES
            || !tokenizer_is_parallel_eligible(&self.ordinary_tokenizer, false)
        {
            return self.push_ordinary(text, region_bytes, ids_out, offsets_out);
        }

        let straddle = PARALLEL_ENCODE_MIN_STRADDLE_BYTES;

        let mut dirty_byte_start: Option<usize> = None;
        let mut gap_tok_start = region_tokens.start;
        let mut gap_byte_start = region_bytes.start;

        for idx in region_tokens.clone() {
            if !is_spelled_control(idx) {
                continue;
            }
            let gap_tok_end = idx;
            let gap_byte_end = offsets[idx].0;
            let gap_len = gap_byte_end.saturating_sub(gap_byte_start);

            if let Some(open_dirty) = dirty_byte_start {
                // Interior clean gap between consecutive spelled controls: keep a verified clean
                // middle slice only if it saves at least `DIRTY_WINDOW_MIN_INTERIOR_KEEP_BYTES`,
                // so dense controls coalesce into one parallelizable `push_ordinary` call.
                if gap_len >= DIRTY_WINDOW_MIN_INTERIOR_KEEP_BYTES + 2 * straddle {
                    let start_lo = gap_byte_start.saturating_add(straddle);
                    let start_hi = start_lo.saturating_add(DIRTY_WINDOW_SEARCH_BYTES).min(
                        gap_byte_end
                            .saturating_sub(DIRTY_WINDOW_MIN_INTERIOR_KEEP_BYTES + straddle),
                    );
                    if let Some((cut_r, tok_r, win_r_end)) = find_gap_cut(
                        &self.ordinary_tokenizer,
                        text,
                        gap_byte_start..gap_byte_end,
                        gap_tok_start..gap_tok_end,
                        ids,
                        offsets,
                        start_lo..start_hi,
                        gap_byte_start,
                        straddle,
                        false,
                    ) {
                        let end_hi = gap_byte_end.saturating_sub(straddle);
                        let end_lo = end_hi
                            .saturating_sub(DIRTY_WINDOW_SEARCH_BYTES)
                            .max(cut_r.saturating_add(DIRTY_WINDOW_MIN_INTERIOR_KEEP_BYTES))
                            .max(win_r_end.saturating_add(straddle));
                        if let Some((cut_l, tok_l, _)) = find_gap_cut(
                            &self.ordinary_tokenizer,
                            text,
                            gap_byte_start..gap_byte_end,
                            gap_tok_start..gap_tok_end,
                            ids,
                            offsets,
                            end_lo..end_hi,
                            win_r_end,
                            straddle,
                            true,
                        ) && tok_l > tok_r
                        {
                            self.push_ordinary(text, open_dirty..cut_r, ids_out, offsets_out)?;
                            ids_out.extend_from_slice(&ids[tok_r..tok_l]);
                            offsets_out.extend_from_slice(&offsets[tok_r..tok_l]);
                            dirty_byte_start = Some(cut_l);
                        }
                    }
                }
            } else {
                // Leading clean gap before the first spelled control in the region.
                let mut opened = region_bytes.start;
                if gap_len >= DIRTY_WINDOW_MIN_EDGE_KEEP_BYTES + straddle {
                    let end_hi = gap_byte_end.saturating_sub(straddle);
                    let end_lo = end_hi
                        .saturating_sub(DIRTY_WINDOW_SEARCH_BYTES)
                        .max(gap_byte_start.saturating_add(DIRTY_WINDOW_MIN_EDGE_KEEP_BYTES))
                        .max(gap_byte_start.saturating_add(straddle));
                    if let Some((cut_l, tok_l, _)) = find_gap_cut(
                        &self.ordinary_tokenizer,
                        text,
                        gap_byte_start..gap_byte_end,
                        gap_tok_start..gap_tok_end,
                        ids,
                        offsets,
                        end_lo..end_hi,
                        gap_byte_start,
                        straddle,
                        true,
                    ) {
                        ids_out.extend_from_slice(&ids[region_tokens.start..tok_l]);
                        offsets_out.extend_from_slice(&offsets[region_tokens.start..tok_l]);
                        opened = cut_l;
                    }
                }
                dirty_byte_start = Some(opened);
            }

            gap_tok_start = idx + 1;
            gap_byte_start = offsets[idx].1;
        }

        let Some(open_dirty) = dirty_byte_start else {
            return self.push_ordinary(text, region_bytes, ids_out, offsets_out);
        };

        // Trailing clean gap after the last spelled control in the region.
        let tail_len = region_bytes.end.saturating_sub(gap_byte_start);
        if tail_len >= DIRTY_WINDOW_MIN_EDGE_KEEP_BYTES + straddle {
            let start_lo = gap_byte_start.saturating_add(straddle);
            let start_hi = start_lo
                .saturating_add(DIRTY_WINDOW_SEARCH_BYTES)
                .min(region_bytes.end.saturating_sub(DIRTY_WINDOW_MIN_EDGE_KEEP_BYTES))
                .min(region_bytes.end.saturating_sub(straddle));
            if let Some((cut_r, tok_r, _)) = find_gap_cut(
                &self.ordinary_tokenizer,
                text,
                gap_byte_start..region_bytes.end,
                gap_tok_start..region_tokens.end,
                ids,
                offsets,
                start_lo..start_hi,
                gap_byte_start,
                straddle,
                false,
            ) {
                self.push_ordinary(text, open_dirty..cut_r, ids_out, offsets_out)?;
                ids_out.extend_from_slice(&ids[tok_r..region_tokens.end]);
                offsets_out.extend_from_slice(&offsets[tok_r..region_tokens.end]);
                return Ok(());
            }
        }

        self.push_ordinary(text, open_dirty..region_bytes.end, ids_out, offsets_out)
    }

    /// Appends the encoding of `text[range]` without the added vocabulary, with byte spans
    /// relative to `text`.
    fn push_ordinary(
        &self,
        text: &str,
        range: std::ops::Range<usize>,
        ids: &mut Vec<u32>,
        offsets: &mut Vec<(usize, usize)>,
    ) -> Result<()> {
        if range.start > range.end || range.end > text.len() {
            return Err(Error::frontend(FrontendError::Tokenizer(Failure::new(
                format!(
                    "invalid ordinary text span {}..{} for length {}",
                    range.start,
                    range.end,
                    text.len()
                ),
            ))));
        }
        if range.start == range.end {
            return Ok(());
        }
        let (part_ids, part_offsets) = encode_with_budget(
            &self.ordinary_tokenizer,
            &text[range.clone()],
            false,
            &self.encode_threads,
        )?;
        ids.extend_from_slice(&part_ids);
        offsets.extend(
            part_offsets
                .into_iter()
                .map(|(a, b)| (range.start + a, range.start + b)),
        );
        Ok(())
    }

    /// Encodes independent ordinary text slices of `text` without the added vocabulary,
    /// returning one `(ids, offsets)` pair per input span with offsets relative to `text`.
    ///
    /// Empty spans skip tokenizer invocation immediately. When a multi-turn prompt splits
    /// `>= PARALLEL_ENCODE_MIN_BYTES` of ordinary text across multiple segments (each
    /// individually below the intra-span parallel threshold), non-empty spans are
    /// load-balanced across helper threads within `self.encode_threads`.
    ///
    /// Unlike `encode_with_budget`, this path intentionally does not gate on
    /// `tokenizer_is_parallel_eligible`: that predicate checks whether an arbitrary
    /// byte cut inside a single ordinary span is safe against normalizer/pre-tokenizer
    /// cross-boundary effects, whereas each span passed here is already a pre-delimited
    /// whole segment between special tokens that sequential `push_ordinary` encodes via
    /// an independent `self.ordinary_tokenizer.encode(&text[span], false)` call.
    fn encode_ordinary_spans(
        &self,
        text: &str,
        spans: &[std::ops::Range<usize>],
    ) -> Result<Vec<(Vec<u32>, Vec<(usize, usize)>)>> {
        let mut results: Vec<(Vec<u32>, Vec<(usize, usize)>)> =
            vec![(Vec::new(), Vec::new()); spans.len()];
        let mut non_empty: Vec<(usize, std::ops::Range<usize>)> = Vec::new();
        let mut total_bytes = 0usize;
        let mut max_span_bytes = 0usize;
        for (idx, span) in spans.iter().enumerate() {
            if span.start > span.end || span.end > text.len() {
                return Err(Error::frontend(FrontendError::Tokenizer(Failure::new(
                    format!(
                        "invalid ordinary span {}..{} for length {}",
                        span.start,
                        span.end,
                        text.len()
                    ),
                ))));
            }
            if span.start != span.end {
                let len = span.end - span.start;
                non_empty.push((idx, span.clone()));
                total_bytes += len;
                max_span_bytes = max_span_bytes.max(len);
            }
        }
        if non_empty.is_empty() {
            return Ok(results);
        }

        // Only fan out across segments when multiple spans carry meaningful work and no
        // single giant span dominates the prompt; when one span is >= PARALLEL_ENCODE_MIN_BYTES
        // and exceeds half of `total_bytes`, let sequential `encode_with_budget` give that
        // span intra-span chunk parallelism across the full thread budget.
        let use_inter_span_parallel = non_empty.len() >= 2
            && total_bytes >= PARALLEL_ENCODE_MIN_BYTES
            && total_bytes.saturating_sub(max_span_bytes) >= PARALLEL_ENCODE_MIN_CHUNK_BYTES
            && (max_span_bytes < PARALLEL_ENCODE_MIN_BYTES
                || max_span_bytes.saturating_mul(2) <= total_bytes)
            && self.encode_threads.max_threads() >= 2;

        if use_inter_span_parallel {
            let desired = (total_bytes / PARALLEL_ENCODE_TARGET_CHUNK_BYTES)
                .max(2)
                .min(non_empty.len());
            let mut permit = self.encode_threads.acquire(desired);
            let workers = permit.threads().min(non_empty.len());
            permit.shrink_to(workers);
            if workers >= 2 {
                // Longest-processing-time-first greedy assignment balances skewed turn sizes.
                non_empty.sort_unstable_by_key(|&(_, ref r)| std::cmp::Reverse(r.len()));
                let mut buckets: Vec<Vec<(usize, std::ops::Range<usize>)>> =
                    (0..workers).map(|_| Vec::new()).collect();
                let mut loads = vec![0usize; workers];
                for item in non_empty {
                    let target = loads
                        .iter()
                        .enumerate()
                        .min_by_key(|&(_, &load)| load)
                        .map_or(0, |(i, _)| i);
                    loads[target] += item.1.len();
                    buckets[target].push(item);
                }

                let encode_bucket = |bucket: Vec<(usize, std::ops::Range<usize>)>| -> Result<
                    Vec<(usize, Vec<u32>, Vec<(usize, usize)>)>,
                > {
                    let mut out = Vec::with_capacity(bucket.len());
                    for (idx, range) in bucket {
                        let start = range.start;
                        let encoding = self
                            .ordinary_tokenizer
                            .encode(&text[range], false)
                            .map_err(map_tokenizer_error)?;
                        let ids = encoding.get_ids().to_vec();
                        let offsets = encoding
                            .get_offsets()
                            .iter()
                            .map(|&(a, b)| (start + a, start + b))
                            .collect();
                        out.push((idx, ids, offsets));
                    }
                    Ok(out)
                };

                let mut bucket_iter = buckets.into_iter();
                let first_bucket = bucket_iter.next().unwrap();
                let worker_results = std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(workers - 1);
                    for bucket in bucket_iter {
                        handles.push(scope.spawn(move || {
                            #[cfg(test)]
                            let _helper = self.encode_threads.enter_helper();
                            encode_bucket(bucket)
                        }));
                    }
                    let mut all = Vec::with_capacity(workers);
                    all.push(encode_bucket(first_bucket));
                    for handle in handles {
                        all.push(handle.join().unwrap());
                    }
                    all
                });
                for part in worker_results {
                    for (idx, ids, offsets) in part? {
                        results[idx] = (ids, offsets);
                    }
                }
                return Ok(results);
            }
        }

        for (idx, range) in non_empty {
            let start = range.start;
            let (part_ids, mut part_offsets) = encode_with_budget(
                &self.ordinary_tokenizer,
                &text[range],
                false,
                &self.encode_threads,
            )?;
            for (a, b) in &mut part_offsets {
                *a += start;
                *b += start;
            }
            results[idx] = (part_ids, part_offsets);
        }
        Ok(results)
    }

    fn mark_continuation(&self, messages: &mut [Json], field: &str) -> Result<String> {
        let message = messages.last_mut().ok_or_else(|| {
            Error::frontend(FrontendError::Input(Failure::new(
                "list index out of range",
            )))
        })?;
        let value = message.get_mut(field).filter(|value| !value.is_null()).ok_or_else(|| Error::frontend(FrontendError::Input(Failure::new(format!("continue_final_message is set but the final message has no \"{field}\" to continue!")))))?;
        if !self.template_source.contains(field) {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                format!(
                    "continue_final_message is set to \"{field}\" but this is not an accepted field in the chat_template"
                ),
            ))));
        }
        let text = if let Some(blocks) = value.as_array_mut() {
            blocks
                .iter_mut()
                .rev()
                .find_map(|block| block.get_mut("text"))
                .and_then(|value| value.as_str())
                .map(str::to_owned)
        } else {
            value.as_str().map(str::to_owned)
        };
        let original = text.ok_or_else(|| Error::frontend(FrontendError::Input(Failure::new("continue_final_message is set but we could not find any text to continue in the final message!"))))?;
        let target = if let Some(blocks) = value.as_array_mut() {
            blocks
                .iter_mut()
                .rev()
                .find_map(|block| block.get_mut("text"))
                .unwrap()
        } else {
            value
        };
        *target = Json::String(format!("{original}CONTINUE_FINAL_MESSAGE_TAG "));
        Ok(original)
    }

    #[cfg(feature = "server")]
    pub(crate) fn prepare_token_bytes(&self) -> Result<()> {
        self.vocabulary_bytes.get_or_init(|| vocabulary::VocabularyBytes::new(&self.tokenizer))
            .as_ref().map(|_| ()).map_err(Clone::clone)
    }

    pub fn token_bytes(&self, token: u32) -> Result<&[u8]> {
        self.vocabulary_bytes.get_or_init(|| vocabulary::VocabularyBytes::new(&self.tokenizer))
            .as_ref().map_err(Clone::clone)?.get(token)
    }

    pub fn incremental_decoder(&self, skip_special_tokens: bool) -> IncrementalDecoder<'_> {
        let backend = match self.byte_level_decoder() {
            Some(table) => IncrementalDecoderBackend::ByteLevel {
                table,
                pending: Vec::new(),
            },
            None => IncrementalDecoderBackend::Tokenizer {
                tokenizer: &self.tokenizer,
                ids: Vec::new(),
                prefix: String::new(),
                prefix_index: 0,
            },
        };
        IncrementalDecoder {
            backend,
            skip_special_tokens,
            finished: false,
        }
    }
}

enum IncrementalDecoderBackend<'a> {
    ByteLevel {
        table: &'a vocabulary::ByteLevelDecoderTable,
        pending: Vec<u8>,
    },
    Tokenizer {
        tokenizer: &'a Tokenizer,
        ids: Vec<u32>,
        prefix: String,
        prefix_index: usize,
    },
}

/// Incremental UTF-8 token decoder backed either by [`vocabulary::ByteLevelDecoderTable`]
/// (for pure `ByteLevel` decoders) or the generic `tokenizers::Tokenizer` stream decoder.
///
/// On the `ByteLevel` backend, decoding is strictly byte-concatenative and cannot produce
/// the `DecodeStreamError::InvalidPrefix` or final-prefix mismatch errors that the generic
/// backend may raise on non-monotonic decoders; `push` still returns an error if called
/// after `finish`.
pub struct IncrementalDecoder<'a> {
    backend: IncrementalDecoderBackend<'a>,
    skip_special_tokens: bool,
    finished: bool,
}

impl IncrementalDecoder<'_> {
    pub fn push(&mut self, token_ids: &[u32]) -> Result<Option<String>> {
        if self.finished {
            return Err(Error::frontend(FrontendError::Tokenizer(Failure::new(
                "incremental decoder is finished",
            ))));
        }
        if token_ids.is_empty() {
            return Ok(None);
        }
        match &mut self.backend {
            IncrementalDecoderBackend::ByteLevel { table, pending } => {
                if token_ids.len() == 1 && pending.is_empty() {
                    let slice = table.token_bytes(token_ids[0], self.skip_special_tokens);
                    if slice.is_empty() {
                        return Ok(None);
                    }
                    if let Ok(text) = std::str::from_utf8(slice)
                        && !text.ends_with('\u{FFFD}')
                    {
                        return Ok(Some(text.to_owned()));
                    }
                    pending.extend_from_slice(slice);
                } else {
                    for &id in token_ids {
                        pending.extend_from_slice(table.token_bytes(id, self.skip_special_tokens));
                    }
                }
                if pending.is_empty() {
                    return Ok(None);
                }
                match std::str::from_utf8(pending) {
                    Ok(text) => {
                        if text.ends_with('\u{FFFD}') {
                            Ok(None)
                        } else {
                            let bytes = std::mem::take(pending);
                            Ok(Some(
                                String::from_utf8(bytes)
                                    .expect("bytes were just validated as UTF-8"),
                            ))
                        }
                    }
                    Err(_) => {
                        let decoded = String::from_utf8_lossy(pending);
                        if decoded.is_empty() || decoded.ends_with('\u{FFFD}') {
                            Ok(None)
                        } else {
                            let emitted = decoded.into_owned();
                            pending.clear();
                            Ok(Some(emitted))
                        }
                    }
                }
            }
            IncrementalDecoderBackend::Tokenizer {
                tokenizer,
                ids,
                prefix,
                prefix_index,
            } => tokenizers::tokenizer::step_decode_stream(
                tokenizer,
                token_ids.to_vec(),
                self.skip_special_tokens,
                ids,
                prefix,
                prefix_index,
            )
            .map_err(|error| {
                Error::frontend(FrontendError::Tokenizer(Failure::boxed(
                    error.to_string(),
                    error,
                )))
            }),
        }
    }

    #[cfg(feature = "server")]
    pub(crate) fn pending_text(&self) -> Result<String> {
        match &self.backend {
            IncrementalDecoderBackend::ByteLevel { pending, .. } => {
                Ok(String::from_utf8_lossy(pending).into_owned())
            }
            IncrementalDecoderBackend::Tokenizer {
                tokenizer,
                ids,
                prefix,
                ..
            } => {
                let text = tokenizer
                    .decode(ids, self.skip_special_tokens)
                    .map_err(|e| e.to_string())?;
                Ok(text
                    .strip_prefix(prefix)
                    .ok_or("decoder changed its emitted prefix")?
                    .to_owned())
            }
        }
    }

    pub fn finish(&mut self) -> Result<String> {
        if self.finished {
            return Ok(String::new());
        }
        let suffix = match &mut self.backend {
            IncrementalDecoderBackend::ByteLevel { pending, .. } => {
                String::from_utf8_lossy(pending).into_owned()
            }
            IncrementalDecoderBackend::Tokenizer {
                tokenizer,
                ids,
                prefix,
                ..
            } => {
                let remainder = tokenizer
                    .decode(ids, self.skip_special_tokens)
                    .map_err(|error| {
                        Error::frontend(FrontendError::Tokenizer(Failure::boxed(
                            error.to_string(),
                            error,
                        )))
                    })?;
                remainder
                    .strip_prefix(prefix.as_str())
                    .ok_or_else(|| {
                        Error::frontend(FrontendError::Tokenizer(Failure::new(
                            "incremental decoder final text changed its emitted prefix",
                        )))
                    })?
                    .to_owned()
            }
        };
        self.finished = true;
        Ok(suffix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontend_is_shareable_between_native_request_workers() {
        fn require_send_sync<T: Send + Sync>() {}
        require_send_sync::<Frontend>();
    }

    fn role_frontend(guard: &str) -> Frontend {
        let source = format!(
            "{{% for message in messages %}}{guard}{{{{ message.role }}}}:{{{{ message.content }}}}\n{{% endfor %}}"
        );
        let template = Some(jinja::CompiledTemplate::compile(&source).unwrap());
        Frontend {
            prompt_encoder: PromptEncoder::Jinja,
            image_placeholder_token_id: None,
            ordinary_tokenizer: Tokenizer::new(tokenizers::models::bpe::BPE::default()),
            controls: Default::default(),
            token_classes: TokenClassTable::empty(),
            spelled_image_placeholder: None,
            template_encoding: TemplateEncoding::Text,
            tokenizer: Tokenizer::new(tokenizers::models::bpe::BPE::default()),
            template,
            template_source: source,
            bos_token_id: None,
            vocabulary_bytes: Default::default(),
            byte_level_decoder: Default::default(),
            effort_levels: Default::default(),
            inline_system_messages: Default::default(),
            defaults: Map::new(),
            encode_threads: EncodeThreadBudget::new(1),
        }
    }

    #[test]
    fn inline_system_roles_follow_template_capability() {
        let source = serde_json::json!([
            {"role":"system","content":"Initial instructions"},
            {"role":"user","content":"Hello"},
            {"role":"system","content":[
                {"type":"text","text":"Environment"},
                {"type":"text","text":"Use the repository"}
            ]},
            {"role":"assistant","content":"Ready"},
            {"role":"user","content":"Continue"}
        ]);
        let original = source.as_array().unwrap();
        for (guard, supported) in [
            ("", true),
            (
                "{% if message.role == 'system' and not loop.first %}{{ raise_exception('system must be first') }}{% endif %}",
                false,
            ),
            (
                "{% if message.role == 'system' and not loop.first %}{% continue %}{% endif %}",
                false,
            ),
        ] {
            let frontend = role_frontend(guard);
            let mut messages = original.clone();
            frontend
                .normalize_inline_system_messages(&mut messages)
                .unwrap();
            assert_eq!(&messages[..2], &original[..2]);
            assert_eq!(&messages[3..], &original[3..]);
            if supported {
                assert_eq!(messages, *original);
            } else {
                assert_eq!(
                    messages[2],
                    serde_json::json!({
                        "role":"user","content":"<system>Environment\n\nUse the repository</system>"
                    })
                );
                frontend.render_chat(&messages, &Map::new()).unwrap();
            }
            let once = messages.clone();
            frontend
                .normalize_inline_system_messages(&mut messages)
                .unwrap();
            assert_eq!(messages, once);
        }
    }

    #[test]
    fn inline_system_conversion_preserves_text_and_rejects_nontext() {
        let frontend = role_frontend(
            "{% if message.role == 'system' and not loop.first %}{{ raise_exception('system must be first') }}{% endif %}",
        );
        let mut messages = vec![
            serde_json::json!({"role":"user","content":"Hello"}),
            serde_json::json!({"role":"system","content":"\nUse <tag> & café.\n"}),
        ];
        frontend
            .normalize_inline_system_messages(&mut messages)
            .unwrap();
        assert_eq!(
            messages[1]["content"],
            "<system>\nUse <tag> & café.\n</system>"
        );
        messages[1] = serde_json::json!({"role":"system","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]});
        assert!(
            frontend
                .normalize_inline_system_messages(&mut messages)
                .is_err()
        );
    }

    #[test]
    fn advisory_effort_uses_the_prepared_templates_vocabulary() {
        for (levels, expected) in [
            ("['low','medium','xhigh']", ["low", "medium", "xhigh"]),
            ("['low','high','max']", ["low", "high", "max"]),
        ] {
            let source = format!(
                "{{% if reasoning_effort not in {levels} %}}{{{{ raise_exception('unsupported effort') }}}}{{% endif %}}"
            );
            let template = Some(jinja::CompiledTemplate::compile(&source).unwrap());
            let frontend = Frontend {
                prompt_encoder: PromptEncoder::Jinja,
                image_placeholder_token_id: None,
                ordinary_tokenizer: Tokenizer::new(tokenizers::models::bpe::BPE::default()),
                controls: Default::default(),
                token_classes: TokenClassTable::empty(),
                spelled_image_placeholder: None,
                template_encoding: TemplateEncoding::Text,
                tokenizer: Tokenizer::new(tokenizers::models::bpe::BPE::default()),
                template,
                template_source: source,
                bos_token_id: None,
                vocabulary_bytes: Default::default(),
                byte_level_decoder: Default::default(),
                effort_levels: Default::default(),
                inline_system_messages: Default::default(),
                defaults: Map::new(),
                encode_threads: EncodeThreadBudget::new(1),
            };
            for (candidates, expected) in [
                (&["low"][..], expected[0]),
                (&["high", "medium"][..], expected[1]),
                (&["max", "xhigh", "high", "medium"][..], expected[2]),
            ] {
                assert_eq!(frontend.resolve_effort(candidates).unwrap(), expected);
            }
            assert!(frontend.resolve_effort(&["unsupported"]).is_err());
        }
    }

    #[test]
    fn missing_asset_retains_io_failure() {
        use std::error::Error as _;

        let asset = Asset {
            range: None,
            path: std::env::temp_dir()
                .join(format!("flare-missing-asset-{}", std::process::id()))
                .join("tokenizer.json"),
            sha256: "0".repeat(64),
        };
        let error = asset.read().unwrap_err();
        assert!(matches!(error, Error::Frontend(FrontendError::Asset(_))));
        let cause = error
            .source()
            .unwrap()
            .downcast_ref::<std::io::Error>()
            .unwrap();
        assert_eq!(cause.kind(), std::io::ErrorKind::NotFound);
        let cloned = error.clone();
        assert_eq!(cloned.to_string(), error.to_string());
        assert!(std::ptr::eq(
            error.source().unwrap(),
            cloned.source().unwrap()
        ));
    }

    #[test]
    fn render_failure_retains_template_cause_and_detail() {
        use std::error::Error as _;

        let source = "{{ raise_exception('fixture rejection') }}";
        let template = Some(jinja::CompiledTemplate::compile(source).unwrap());
        let frontend = Frontend {
            prompt_encoder: PromptEncoder::Jinja,
            image_placeholder_token_id: None,
            bos_token_id: None,
            vocabulary_bytes: Default::default(),
            byte_level_decoder: Default::default(),
            effort_levels: Default::default(),
            inline_system_messages: Default::default(),
            ordinary_tokenizer: Tokenizer::new(tokenizers::models::bpe::BPE::default()),
            controls: Default::default(),
            token_classes: TokenClassTable::empty(),
            spelled_image_placeholder: None,
            template_encoding: TemplateEncoding::Text,
            tokenizer: Tokenizer::new(tokenizers::models::bpe::BPE::default()),
            template,
            template_source: source.to_owned(),
            defaults: Map::new(),
            encode_threads: EncodeThreadBudget::new(1),
        };
        let error = frontend
            .render_chat(
                &[serde_json::json!({"role":"user","content":"x"})],
                &Map::new(),
            )
            .err()
            .unwrap();
        assert!(matches!(error, Error::Frontend(FrontendError::Template(_))));
        assert_eq!(error.to_string(), "fixture rejection");
        let cause = error
            .source()
            .unwrap()
            .downcast_ref::<jinja::Error>()
            .unwrap();
        assert_eq!(cause.message, "fixture rejection");
        let input = frontend.render_chat(&[], &Map::new()).err().unwrap();
        assert!(matches!(input, Error::Frontend(FrontendError::Input(_))));
        assert!(input.source().is_none());
    }

    #[test]
    fn verified_asset_rejects_content_changed_after_fingerprinting() {
        let directory = std::env::temp_dir().join(format!("flare-asset-{}", std::process::id()));
        fs::create_dir(&directory).unwrap();
        let path = directory.join("tokenizer_config.json");
        let original = b"{\"eos_token\":\"<eos>\"}";
        fs::write(&path, original).unwrap();
        let asset = Asset {
            range: None,
            path: path.clone(),
            sha256: format!("{:x}", Sha256::digest(original)),
        };
        assert_eq!(asset.read().unwrap(), original);
        fs::write(&path, b"{\"eos_token\":\"changed\"}").unwrap();
        assert!(matches!(
            asset.read().unwrap_err(),
            Error::Frontend(FrontendError::Asset(_))
        ));
        fs::remove_file(path).unwrap();
        fs::remove_dir(directory).unwrap();
    }

    #[test]
    fn image_segment_indices_reorder_sources_and_hints_and_reject_ambiguity() {
        let mut hints = Vec::new();
        let segments = token_segments(r#"[{"text":"second","allow_special":true,"image_index":1},{"text":"first","allow_special":true,"image_index":0}]"#, &mut hints).unwrap();
        let mut sources = vec!["first".into(), "second".into()];
        let mut checkpoints = vec![0];
        order_segment_images(&segments, &mut sources, &mut checkpoints).unwrap();
        assert_eq!(sources, ["second", "first"]);
        assert_eq!(checkpoints, [1]);
        for indices in [vec![0,0], vec![0,2], vec![1]] {
            let segments = indices.into_iter().map(|index| TokenSegment {
                text: "image".into(), allow_special:true, image_index:Some(index),
            }).collect::<Vec<_>>();
            assert!(order_segment_images(&segments, &mut sources, &mut checkpoints).is_err());
        }
        let segments = token_segments(r#"[{"text":"legacy","allow_special":true}]"#, &mut hints).unwrap();
        order_segment_images(&segments, &mut sources, &mut checkpoints).unwrap();
        assert_eq!(sources, ["second", "first"]);
        assert_eq!(checkpoints, [1]);
    }

    #[test]
    fn segment_hints_survive_json_escapes_key_order_and_nested_serialization() {
        use jinja::{CompiledTemplate, Mark};
        use serde_json::json;
        let context = json!({"messages":[{"content":[{"text":"é\n\"\\😀"}]}]});
        for ascii in ["true", "false"] {
            for sort in ["true", "false"] {
                let source = format!(
                    concat!(
                        "{{% set history = messages[0].content[0].text %}}",
                        "{{% set segments = [{{'text': 'prefix' + history + 'tail', 'allow_special': false}},",
                        "{{'text': history | tojson(ensure_ascii={0}), 'allow_special': true}}] %}}",
                        "{{{{ segments | tojson(ensure_ascii={0}, sort_keys={1}, indent=2) }}}}",
                    ),
                    ascii, sort
                );
                let template = CompiledTemplate::compile(&source).unwrap();
                let plain = template.render(context.as_object().unwrap(), &[]).unwrap();
                let marked = template
                    .render(context.as_object().unwrap(), &[(0, 1)])
                    .unwrap();
                assert_eq!(plain.text, marked.text);
                let mut hints = marked
                    .marks
                    .into_iter()
                    .map(|mark| match mark {
                        Mark::Hint(byte) => byte,
                        _ => panic!("unexpected mark"),
                    })
                    .collect();
                let segments = token_segments(&marked.text, &mut hints).unwrap();
                assert_eq!(segments[0].text, "prefixé\n\"\\😀tail");
                assert!(!segments[0].allow_special);
                assert!(segments[1].allow_special);
                assert_eq!(
                    hints,
                    [
                        "prefixé\n\"\\😀".len(),
                        segments[0].text.len() + segments[1].text.len() - 1
                    ]
                );
            }
        }
        let template = CompiledTemplate::compile(
            "{{ {'text': messages[0].content[0].text, 'text': 'x'} | tojson }}",
        )
        .unwrap();
        let rendered = template
            .render(context.as_object().unwrap(), &[(0, 1)])
            .unwrap();
        assert_eq!(rendered.text, "{\"text\": \"x\"}");
        assert!(rendered.marks.is_empty());
    }

    fn byte_level_bpe_tokenizer(extra_merges: &[(&str, &str)]) -> Tokenizer {
        use tokenizers::models::bpe::{BPE, Vocab};
        use tokenizers::pre_tokenizers::byte_level::ByteLevel;
        use tokenizers::pre_tokenizers::sequence::Sequence;
        use tokenizers::pre_tokenizers::split::Split;
        use tokenizers::SplitDelimiterBehavior;

        let mut vocab = Vocab::default();
        let mut next_id = 0u32;
        for ch in ByteLevel::alphabet() {
            let key = ch.to_string();
            if !vocab.contains_key(&key) {
                vocab.insert(key, next_id);
                next_id += 1;
            }
        }
        let mut merges = vec![
            ("Ġ".to_string(), "t".to_string()),
            ("Ġt".to_string(), "h".to_string()),
            ("Ġth".to_string(), "e".to_string()),
            ("Ċ".to_string(), "Ċ".to_string()),
            ("1".to_string(), "2".to_string()),
            ("12".to_string(), "3".to_string()),
        ];
        for &(left, right) in extra_merges {
            merges.push((left.to_string(), right.to_string()));
        }
        for (left, right) in &merges {
            let merged = format!("{left}{right}");
            if !vocab.contains_key(&merged) {
                vocab.insert(merged, next_id);
                next_id += 1;
            }
        }
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(bpe);
        let pre = Sequence::new(vec![
            Split::new(
                r"\s*[\r\n]+|\s+(?!\S)|\s+",
                SplitDelimiterBehavior::Isolated,
                false,
            )
            .unwrap()
            .into(),
            ByteLevel::new(false, false, false).into(),
        ]);
        tokenizer.with_pre_tokenizer(Some(pre));
        tokenizer
    }

    fn char_bpe_tokenizer() -> Tokenizer {
        use tokenizers::models::bpe::{BPE, Vocab};

        let mut vocab = Vocab::default();
        let mut next_id = 0u32;
        for byte in 0x20u8..=0x7eu8 {
            vocab.insert((byte as char).to_string(), next_id);
            next_id += 1;
        }
        for ch in ['\n', '\r', '\t', '▁', 'é'] {
            vocab.insert(ch.to_string(), next_id);
            next_id += 1;
        }
        let merges = vec![
            ("t".to_string(), "h".to_string()),
            ("th".to_string(), "e".to_string()),
            ("▁".to_string(), "t".to_string()),
            ("▁t".to_string(), "h".to_string()),
            ("1".to_string(), "2".to_string()),
            ("12".to_string(), "3".to_string()),
        ];
        for (left, right) in &merges {
            let merged = format!("{left}{right}");
            if !vocab.contains_key(&merged) {
                vocab.insert(merged, next_id);
                next_id += 1;
            }
        }
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .build()
            .unwrap();
        Tokenizer::new(bpe)
    }

    fn assert_parallel_matches_sequential(
        tokenizer: &Tokenizer,
        text: &str,
        add_special_tokens: bool,
        budget: &EncodeThreadBudget,
    ) {
        let seq = tokenizer.encode(text, add_special_tokens).unwrap();
        let (par_ids, par_offsets) =
            encode_with_budget(tokenizer, text, add_special_tokens, budget).unwrap();
        assert_eq!(par_ids, seq.get_ids());
        assert_eq!(par_offsets, seq.get_offsets());
    }

    #[test]
    fn parallel_encode_matches_sequential_ids_and_offsets_exactly() {
        use tokenizers::normalizers::NFC;
        use tokenizers::pre_tokenizers::byte_level::ByteLevel;
        use tokenizers::processors::template::TemplateProcessing;
        use tokenizers::AddedToken;

        let tokenizer = byte_level_bpe_tokenizer(&[]);
        let budget = EncodeThreadBudget::new(4);

        // 1. Multi-paragraph text exceeding PARALLEL_ENCODE_MIN_BYTES (32 KiB) with Unicode & CRLF.
        let para = "The quick brown fox jumps over 123 lazy dogs! café 😀\n\nSecond line with\r\nCRLF and punctuation...\n";
        let multi_para = para.repeat(900); // ~85 KiB
        assert!(multi_para.len() > PARALLEL_ENCODE_MIN_BYTES * 2);
        let chunks = find_parallel_chunks_with_threads(&tokenizer, &multi_para, false, 4).unwrap();
        assert!(chunks.len() >= 2);
        assert!(chunks
            .iter()
            .all(|range| range.len() >= PARALLEL_ENCODE_MIN_CHUNK_BYTES));
        assert!(find_parallel_chunks_with_threads(&tokenizer, &multi_para, false, 1).is_none());
        assert_parallel_matches_sequential(&tokenizer, &multi_para, false, &budget);
        assert_parallel_matches_sequential(
            &tokenizer,
            &multi_para,
            false,
            &EncodeThreadBudget::new(1),
        );

        // 2. Single-line minified text (no newlines — exercises ASCII space fallback).
        let single_line = "the quick brown fox 123 json payload item ".repeat(2200);
        assert!(single_line.len() > PARALLEL_ENCODE_MIN_BYTES * 2);
        assert!(find_parallel_chunks_with_threads(&tokenizer, &single_line, false, 4).is_some());
        assert_parallel_matches_sequential(&tokenizer, &single_line, false, &budget);

        // 3. Added vocabulary token near split boundaries must remain bit-identical.
        let mut with_added = tokenizer.clone();
        let _ = with_added.add_special_tokens([AddedToken::from("<|special|>", true)]);
        let with_ctrl = format!("{}\n<|special|>\n{}", para.repeat(450), para.repeat(450));
        assert_parallel_matches_sequential(&with_added, &with_ctrl, false, &budget);

        // 4. add_prefix_space=true must disable chunk splitting and stay exact.
        let mut prefixed = tokenizer.clone();
        prefixed.with_pre_tokenizer(Some(ByteLevel::new(true, false, false)));
        assert!(find_parallel_chunks_with_threads(&prefixed, &multi_para, false, 4).is_none());
        assert_parallel_matches_sequential(&prefixed, &multi_para, false, &budget);

        // 5. Post-processor that adds special tokens disables splitting only when
        //    add_special_tokens is true.
        let mut with_bos = tokenizer.clone();
        let _ = with_bos.add_special_tokens([AddedToken::from("<|bos|>", true)]);
        let bos_id = with_bos.token_to_id("<|bos|>").unwrap();
        let processor = TemplateProcessing::builder()
            .try_single("<|bos|> $A")
            .unwrap()
            .special_tokens(vec![("<|bos|>", bos_id)])
            .build()
            .unwrap();
        with_bos.with_post_processor(Some(processor));
        assert!(find_parallel_chunks_with_threads(&with_bos, &multi_para, true, 4).is_none());
        assert!(find_parallel_chunks_with_threads(&with_bos, &multi_para, false, 4).is_some());
        assert_parallel_matches_sequential(&with_bos, &multi_para, true, &budget);
        assert_parallel_matches_sequential(&with_bos, &multi_para, false, &budget);

        // 6. Non-noop normalizer disables chunk splitting and stays exact.
        let mut normalized = tokenizer.clone();
        normalized.with_normalizer(Some(NFC)).unwrap();
        assert!(find_parallel_chunks_with_threads(&normalized, &multi_para, false, 4).is_none());
        assert_parallel_matches_sequential(&normalized, &multi_para, false, &budget);
    }

    #[test]
    fn parallel_encode_handles_stripping_tokens_across_long_whitespace() {
        use tokenizers::AddedToken;

        let mut tokenizer = byte_level_bpe_tokenizer(&[]);
        let _ = tokenizer.add_special_tokens([
            AddedToken::from("<|rstrip|>", true).rstrip(true),
            AddedToken::from("<|lstrip|>", true).lstrip(true),
        ]);
        let budget = EncodeThreadBudget::new(4);
        let straddle_half = PARALLEL_ENCODE_MIN_STRADDLE_BYTES;
        let filler = "The quick brown fox jumps over 123 lazy dogs!\n".repeat(450); // ~20 KiB

        // 512 spaces (> 256-byte straddle window) between <|rstrip|> and a newline cut
        // followed by trailing spaces: <|rstrip|> absorbs whitespace across the cut.
        let spaces_512 = " ".repeat(512);
        let rstrip_prefix = format!("{filler}<|rstrip|>{spaces_512}\n");
        let rstrip_cut = rstrip_prefix.len();
        let rstrip_text = format!("{rstrip_prefix}{spaces_512}{filler}");
        assert!(!verify_split_boundary(
            &tokenizer,
            &rstrip_text,
            rstrip_cut,
            0,
            straddle_half,
        ));
        assert_parallel_matches_sequential(&tokenizer, &rstrip_text, false, &budget);

        // 512 spaces (> 256-byte straddle window) between a newline cut and <|lstrip|>:
        // <|lstrip|> absorbs whitespace across the cut.
        let lstrip_prefix = format!("{filler}{spaces_512}\n");
        let lstrip_cut = lstrip_prefix.len();
        let lstrip_text = format!("{lstrip_prefix}{spaces_512}<|lstrip|>{filler}");
        assert!(!verify_split_boundary(
            &tokenizer,
            &lstrip_text,
            lstrip_cut,
            0,
            straddle_half,
        ));
        assert_parallel_matches_sequential(&tokenizer, &lstrip_text, false, &budget);

        // Both <|rstrip|> and <|lstrip|> flanking a 1024-byte whitespace run around the cut:
        // token IDs match across split vs full, but offsets differ.
        let both_prefix = format!("{filler}<|rstrip|>{spaces_512}\n");
        let both_cut = both_prefix.len();
        let both_text = format!("{both_prefix}{spaces_512}<|lstrip|>{filler}");
        assert!(!verify_split_boundary(
            &tokenizer,
            &both_text,
            both_cut,
            0,
            straddle_half,
        ));
        assert_parallel_matches_sequential(&tokenizer, &both_text, false, &budget);

        // Whitespace runs longer than PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES (4 KiB)
        // touching the cut are rejected unconditionally without unbounded window growth.
        let spaces_5000 = " ".repeat(PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES + 904);
        let huge_prefix = format!("{filler}<|rstrip|>{spaces_5000}\n");
        let huge_cut = huge_prefix.len();
        let huge_text = format!("{huge_prefix}{spaces_5000}{filler}");
        assert!(!verify_split_boundary(
            &tokenizer,
            &huge_text,
            huge_cut,
            0,
            straddle_half,
        ));
        assert_parallel_matches_sequential(&tokenizer, &huge_text, false, &budget);
    }

    #[test]
    fn parallel_encode_falls_back_when_verify_split_boundary_rejects_cuts() {
        use tokenizers::pre_tokenizers::byte_level::ByteLevel;

        // ByteLevel with use_regex=false does not split on newlines, so merging
        // "Ċ" + "a" spans every "\n" -> "a" candidate boundary and forces
        // verify_split_boundary to reject every cut.
        let mut tokenizer = byte_level_bpe_tokenizer(&[("Ċ", "a")]);
        tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, false, false)));

        let text = "aaaaaa\n".repeat(6000); // ~42 KiB
        assert!(text.len() > PARALLEL_ENCODE_MIN_BYTES);
        let cut = text[20_000..].find('\n').unwrap() + 20_000 + 1;
        assert!(!verify_split_boundary(
            &tokenizer,
            &text,
            cut,
            0,
            PARALLEL_ENCODE_MIN_STRADDLE_BYTES,
        ));
        assert!(find_parallel_chunks_with_threads(&tokenizer, &text, false, 4).is_none());
        assert_parallel_matches_sequential(&tokenizer, &text, false, &EncodeThreadBudget::new(4));
    }

    #[test]
    fn parallel_encode_supports_whitelisted_pre_tokenizers_and_rejects_disallowed() {
        use tokenizers::pre_tokenizers::bert::BertPreTokenizer;
        use tokenizers::pre_tokenizers::byte_level::ByteLevel;
        use tokenizers::pre_tokenizers::delimiter::CharDelimiterSplit;
        use tokenizers::pre_tokenizers::digits::Digits;
        use tokenizers::pre_tokenizers::fixed_length::FixedLength;
        use tokenizers::pre_tokenizers::metaspace::{Metaspace, PrependScheme};
        use tokenizers::pre_tokenizers::punctuation::Punctuation;
        use tokenizers::pre_tokenizers::sequence::Sequence;
        use tokenizers::pre_tokenizers::split::Split;
        use tokenizers::pre_tokenizers::unicode_scripts::UnicodeScripts;
        use tokenizers::pre_tokenizers::whitespace::{Whitespace, WhitespaceSplit};
        use tokenizers::{PreTokenizerWrapper, SplitDelimiterBehavior};

        let budget = EncodeThreadBudget::new(4);
        let ascii_text = "the quick brown fox 123, lazy dogs! cafe\nsecond line 123.\n".repeat(1200);
        assert!(ascii_text.len() > PARALLEL_ENCODE_MIN_BYTES * 2);

        let allowed: Vec<(&str, PreTokenizerWrapper)> = vec![
            ("ByteLevel(use_regex=true)", ByteLevel::new(false, false, true).into()),
            (
                "Split",
                Split::new(r"\s+", SplitDelimiterBehavior::Isolated, false)
                    .unwrap()
                    .into(),
            ),
            ("Whitespace", Whitespace {}.into()),
            ("WhitespaceSplit", WhitespaceSplit {}.into()),
            ("Delimiter", CharDelimiterSplit::new('\n').into()),
            ("Punctuation", Punctuation::new(SplitDelimiterBehavior::Isolated).into()),
            ("Digits", Digits::new(true).into()),
            ("UnicodeScripts", UnicodeScripts {}.into()),
            ("BertPreTokenizer", BertPreTokenizer {}.into()),
            (
                "Metaspace(Never)",
                Metaspace::new('▁', PrependScheme::Never, true).into(),
            ),
            (
                "Sequence([WhitespaceSplit, Digits])",
                Sequence::new(vec![WhitespaceSplit {}.into(), Digits::new(true).into()]).into(),
            ),
        ];

        for (label, pre) in allowed {
            let mut tokenizer = if label.starts_with("ByteLevel") {
                byte_level_bpe_tokenizer(&[])
            } else {
                char_bpe_tokenizer()
            };
            tokenizer.with_pre_tokenizer(Some(pre));
            assert!(
                pre_tokenizer_is_chunk_safe(tokenizer.get_pre_tokenizer()),
                "{label} should be chunk-safe"
            );
            let chunks =
                find_parallel_chunks_with_threads(&tokenizer, &ascii_text, false, 4);
            assert!(
                chunks.as_ref().is_some_and(|c| c.len() >= 2),
                "{label} should split into >= 2 verified chunks"
            );
            assert_parallel_matches_sequential(&tokenizer, &ascii_text, false, &budget);
        }

        let disallowed: Vec<(&str, Option<PreTokenizerWrapper>)> = vec![
            ("None", None),
            ("EmptySequence", Some(Sequence::new(vec![]).into())),
            ("FixedLength", Some(FixedLength::new(16).into())),
            (
                "Metaspace(Always)",
                Some(Metaspace::new('▁', PrependScheme::Always, true).into()),
            ),
            (
                "Metaspace(First)",
                Some(Metaspace::new('▁', PrependScheme::First, true).into()),
            ),
            (
                "Sequence([Whitespace, FixedLength])",
                Some(Sequence::new(vec![Whitespace {}.into(), FixedLength::new(16).into()]).into()),
            ),
        ];

        for (label, pre) in disallowed {
            let mut tokenizer = char_bpe_tokenizer();
            tokenizer.with_pre_tokenizer(pre);
            assert!(
                !pre_tokenizer_is_chunk_safe(tokenizer.get_pre_tokenizer()),
                "{label} must not be chunk-safe"
            );
            assert!(
                find_parallel_chunks_with_threads(&tokenizer, &ascii_text, false, 4).is_none(),
                "{label} must fall back to sequential"
            );
            assert_parallel_matches_sequential(&tokenizer, &ascii_text, false, &budget);
        }
    }

    #[test]
    fn parallel_encode_thread_budget_bounds_concurrent_workers() {
        // 1. Deterministic permit accounting.
        let budget = EncodeThreadBudget::new(4);
        assert_eq!(budget.max_threads(), 4);
        assert_eq!(budget.active_threads(), 0);

        let mut p1 = budget.acquire(8);
        assert_eq!(p1.threads(), 4);
        assert_eq!(budget.active_threads(), 4);

        // Budget saturated: concurrent caller gets 1 (its own thread, 0 helpers).
        let p2 = budget.acquire(8);
        assert_eq!(p2.threads(), 1);
        assert_eq!(budget.active_threads(), 5);

        // Shrinking releases unused slots immediately.
        p1.shrink_to(2);
        assert_eq!(p1.threads(), 2);
        assert_eq!(budget.active_threads(), 3);

        // Dropping p1 leaves active_threads = 1, so next caller can claim 3 (1 + 2 helpers).
        drop(p1);
        assert_eq!(budget.active_threads(), 1);
        let p3 = budget.acquire(8);
        assert_eq!(p3.threads(), 3);
        assert_eq!(budget.active_threads(), 4);

        drop(p2);
        drop(p3);
        assert_eq!(budget.active_threads(), 0);

        // 2. Concurrent long-prompt encoding never exceeds max_threads - 1 helper threads.
        let tokenizer = byte_level_bpe_tokenizer(&[]);
        let text = "The quick brown fox jumps over 123 lazy dogs! café 😀\n".repeat(3000); // ~165 KiB
        let expected = tokenizer.encode(text.as_str(), false).unwrap();

        for cap in [1usize, 4usize] {
            let shared_budget = EncodeThreadBudget::new(cap);
            let barrier = std::sync::Barrier::new(8);
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for _ in 0..8 {
                    handles.push(scope.spawn(|| {
                        barrier.wait();
                        for _ in 0..3 {
                            let (ids, offsets) = encode_with_budget(
                                &tokenizer,
                                &text,
                                false,
                                &shared_budget,
                            )
                            .unwrap();
                            assert_eq!(ids, expected.get_ids());
                            assert_eq!(offsets, expected.get_offsets());
                        }
                    }));
                }
                for handle in handles {
                    handle.join().unwrap();
                }
            });
            assert_eq!(shared_budget.active_threads(), 0);
            assert!(
                shared_budget.peak_helpers() <= cap - 1,
                "cap={cap}: observed {} concurrent helpers, expected <= {}",
                shared_budget.peak_helpers(),
                cap - 1
            );
        }

        // 3. Frontend::with_max_encode_threads clamps to 1..=PARALLEL_ENCODE_MAX_THREADS.
        let frontend = role_frontend("").with_max_encode_threads(0);
        assert_eq!(frontend.max_encode_threads(), 1);
        let frontend = frontend.with_max_encode_threads(4);
        assert_eq!(frontend.max_encode_threads(), 4);
        let frontend = frontend.with_max_encode_threads(64);
        assert_eq!(frontend.max_encode_threads(), PARALLEL_ENCODE_MAX_THREADS);
    }

    #[test]
    fn verify_gap_cut_checks_pass1_agreement_and_whitespace_limit() {
        let tokenizer = byte_level_bpe_tokenizer(&[]);
        let line = "the quick brown fox jumps over 123 lazy dogs!\n";
        let gap = line.repeat(200);
        let enc = tokenizer.encode(gap.as_str(), false).unwrap();
        let mut ids = enc.get_ids().to_vec();
        let offsets = enc.get_offsets().to_vec();

        // A newline boundary well inside the gap verifies and maps to an exact token split.
        let cut = gap[4000..].find('\n').unwrap() + 4000 + 1;
        let (tok_idx, win_end) = verify_gap_cut(
            &tokenizer,
            &gap,
            0..gap.len(),
            0..ids.len(),
            &ids,
            &offsets,
            cut,
            0,
            PARALLEL_ENCODE_MIN_STRADDLE_BYTES,
        )
        .expect("clean newline boundary should verify");
        assert_eq!(offsets[tok_idx - 1].1, cut);
        assert_eq!(offsets[tok_idx].0, cut);
        assert!(win_end > cut && win_end <= gap.len());

        // Perturbing a pass-1 token flanking the cut must cause rejection.
        ids[tok_idx] ^= 1;
        assert!(
            verify_gap_cut(
                &tokenizer,
                &gap,
                0..gap.len(),
                0..ids.len(),
                &ids,
                &offsets,
                cut,
                0,
                PARALLEL_ENCODE_MIN_STRADDLE_BYTES,
            )
            .is_none(),
            "mismatched pass-1 token flanking cut must be rejected"
        );

        // A whitespace run exceeding PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES must be rejected.
        let long_ws = format!(
            "{}{}\n{}",
            line.repeat(40),
            " ".repeat(PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES + 128),
            line.repeat(40)
        );
        let ws_enc = tokenizer.encode(long_ws.as_str(), false).unwrap();
        let ws_cut = long_ws.find("  \n").unwrap() + 3;
        assert!(
            verify_gap_cut(
                &tokenizer,
                &long_ws,
                0..long_ws.len(),
                0..ws_enc.get_ids().len(),
                ws_enc.get_ids(),
                ws_enc.get_offsets(),
                ws_cut,
                0,
                PARALLEL_ENCODE_MIN_STRADDLE_BYTES,
            )
            .is_none(),
            "whitespace run beyond verification bound must be rejected"
        );
    }

    fn build_prefix_test_frontend(
        encoder: PromptEncoder,
        template: Option<&str>,
        encoding: TemplateEncoding,
        extra_specials: &[&str],
    ) -> Frontend {
        let mut specials = vec![
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "<｜begin▁of▁sentence｜>",
            "<｜end▁of▁sentence｜>",
            "<｜System｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "<｜deepseek_image｜>",
            "<|message_user|>",
            "<|message_model|>",
            "<|message_system|>",
            "<|message_tool|>",
            "<|content_text|>",
            "<|content_thinking|>",
            "<|content_xml|>",
            "<|content_image|>",
            "<|content_invoke_tool_json|>",
            "<|content_tool_error|>",
            "<|end_message|>",
            "<|content_model_end_sampling|>",
        ];
        specials.extend_from_slice(extra_specials);
        let mut tokenizer = byte_level_bpe_tokenizer(&[]);
        let _ = tokenizer.add_special_tokens(
            specials
                .iter()
                .map(|&s| tokenizers::AddedToken::from(s, true))
                .collect::<Vec<_>>(),
        );
        let _ = tokenizer.add_tokens([tokenizers::AddedToken::from("｜DSML｜", false)]);
        let eos = tokenizer.token_to_id("<|im_end|>").unwrap();
        let tok_json = tokenizer.to_string(false).unwrap();
        let dir = std::env::temp_dir().join(format!(
            "flare-prefix-reuse-{}-{:?}-{}",
            std::process::id(),
            std::thread::current().id(),
            encoder as i32
        ));
        let _ = std::fs::create_dir_all(&dir);
        let tok_path = dir.join("tokenizer.json");
        std::fs::write(&tok_path, &tok_json).unwrap();
        let chat_template = template.map(|src| {
            let tpl_path = dir.join(format!("template-{}.jinja", encoding as i32));
            std::fs::write(&tpl_path, src).unwrap();
            Asset {
                path: tpl_path,
                range: None,
                sha256: format!("{:x}", Sha256::digest(src.as_bytes())),
            }
        });
        let settings = FrontendSettings {
            prompt_encoder: encoder,
            image_placeholder_token_id: tokenizer.token_to_id("<｜deepseek_image｜>"),
            tokenizer: TokenizerSettings::default(),
            eos_token_ids: vec![eos],
            template_encoding: encoding,
            #[cfg(feature = "images")]
            image: None,
        };
        Frontend::load_with_settings(
            FrontendAssets {
                tokenizer: Asset {
                    path: tok_path,
                    range: None,
                    sha256: format!("{:x}", Sha256::digest(tok_json.as_bytes())),
                },
                tokens: TokenizerSettings::default(),
                chat_template,
            },
            Map::new(),
            &settings,
        )
        .unwrap()
    }

    #[test]
    fn incremental_prefix_reuse_matches_cold_render_across_all_encoders() {
        // 1. JinjaText with special closing tokens and spelled controls in request text.
        let chatml = concat!(
            "{% for m in messages %}<|im_start|>{{ m.role }}\n",
            "{% if m.reasoning_content %}<think>{{ m.reasoning_content }}</think>{% endif %}",
            "{{ m.content }}<|im_end|>\n{% mark %}{% endfor %}<|im_start|>assistant\n"
        );
        let jinja = build_prefix_test_frontend(
            PromptEncoder::Jinja,
            Some(chatml),
            TemplateEncoding::Text,
            &[],
        );
        let opts = Map::new();
        let turn1 = vec![
            serde_json::json!({"role": "system", "content": "You are a precise coding assistant."}),
            serde_json::json!({"role": "user", "content": format!("Analyze this file: {} literal <|im_end|> marker.", "alpha beta gamma\n".repeat(40))}),
        ];
        let (p1, pref1, reused1) = jinja.render_chat_with_prefix(&turn1, &opts, None).unwrap();
        assert_eq!(reused1, 0);
        let pref1 = pref1.expect("prefix handle should be captured");
        assert!(pref1.estimated_bytes() > p1.token_ids.len() * 4);

        let mut turn2 = turn1.clone();
        turn2.push(serde_json::json!({"role": "assistant", "reasoning_content": "plan", "content": "Checking details."}));
        turn2.push(serde_json::json!({"role": "user", "content": "Now run tests and report literal <think> text."}));
        let cold2 = jinja.render_chat(&turn2, &opts).unwrap();
        let (inc2, pref2, reused2) = jinja
            .render_chat_with_prefix(&turn2, &opts, Some(&pref1))
            .unwrap();
        assert!(reused2 > 100, "expected large prefix reuse, got {reused2}");
        assert_eq!(inc2.token_ids, cold2.token_ids);
        assert_eq!(inc2.message_boundaries, cold2.message_boundaries);
        assert_eq!(inc2.text, cold2.text);
        assert_eq!(inc2.ordinary, cold2.ordinary);

        // Changing system prompt forces divergence cleanly with exact parity.
        let mut diverged = turn2.clone();
        diverged[0] = serde_json::json!({"role": "system", "content": "Different system prompt."});
        let cold_div = jinja.render_chat(&diverged, &opts).unwrap();
        let (inc_div, _, reused_div) = jinja
            .render_chat_with_prefix(&diverged, &opts, pref2.as_ref())
            .unwrap();
        assert_eq!(reused_div, 0);
        assert_eq!(inc_div.token_ids, cold_div.token_ids);
        assert_eq!(inc_div.message_boundaries, cold_div.message_boundaries);

        // 2. JinjaSegments (TokenSegments).
        let segmented_tpl = concat!(
            "[",
            "{% for m in messages %}",
            "{\"text\":\"<|im_start|>\",\"allow_special\":true},",
            "{\"text\":{{ (m.role ~ ':' ~ m.content) | tojson }},\"allow_special\":false},",
            "{\"text\":\"<|im_end|>\",\"allow_special\":true}{% mark loop.index * 3 %},",
            "{% endfor %}",
            "{\"text\":\"<|im_start|>assistant\",\"allow_special\":true}",
            "]"
        );
        let jinja_seg = build_prefix_test_frontend(
            PromptEncoder::Jinja,
            Some(segmented_tpl),
            TemplateEncoding::TokenSegments,
            &[],
        );
        let (_, seg_pref1, _) = jinja_seg.render_chat_with_prefix(&turn1, &opts, None).unwrap();
        let cold_seg2 = jinja_seg.render_chat(&turn2, &opts).unwrap();
        let (inc_seg2, _, reused_seg2) = jinja_seg
            .render_chat_with_prefix(&turn2, &opts, seg_pref1.as_ref())
            .unwrap();
        assert!(reused_seg2 > 100, "expected segmented prefix reuse, got {reused_seg2}");
        assert_eq!(inc_seg2.token_ids, cold_seg2.token_ids);
        assert_eq!(inc_seg2.message_boundaries, cold_seg2.message_boundaries);

        // 3. DeepSeek V4 native encoder.
        let deepseek = build_prefix_test_frontend(
            PromptEncoder::DeepseekV4,
            None,
            TemplateEncoding::Text,
            &[],
        );
        let mut ds_opts = Map::new();
        ds_opts.insert("add_generation_prompt".into(), serde_json::json!(true));
        let (_, ds_pref1, _) = deepseek
            .render_chat_with_prefix(&turn1, &ds_opts, None)
            .unwrap();
        let cold_ds2 = deepseek.render_chat(&turn2, &ds_opts).unwrap();
        let (inc_ds2, _, reused_ds2) = deepseek
            .render_chat_with_prefix(&turn2, &ds_opts, ds_pref1.as_ref())
            .unwrap();
        assert!(reused_ds2 > 100, "expected DeepSeek prefix reuse, got {reused_ds2}");
        assert_eq!(inc_ds2.token_ids, cold_ds2.token_ids);
        assert_eq!(inc_ds2.message_boundaries, cold_ds2.message_boundaries);

        // 4. TMLv0 native encoder with tool call -> tool result name resolution across turns.
        let tml = build_prefix_test_frontend(
            PromptEncoder::TmlV0,
            None,
            TemplateEncoding::Text,
            &[],
        );
        let tml_turn1 = vec![
            serde_json::json!({"role": "system", "content": "Be brief."}),
            serde_json::json!({"role": "user", "content": "Check repo status."}),
            serde_json::json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "git_status", "arguments": {"short": true}}}]
            }),
        ];
        let (_, tml_pref1, _) = tml.render_chat_with_prefix(&tml_turn1, &opts, None).unwrap();
        let mut tml_turn2 = tml_turn1.clone();
        tml_turn2.push(serde_json::json!({"role": "tool", "tool_call_id": "call_1", "content": "clean"}));
        let cold_tml2 = tml.render_chat(&tml_turn2, &opts).unwrap();
        let (inc_tml2, _, reused_tml2) = tml
            .render_chat_with_prefix(&tml_turn2, &opts, tml_pref1.as_ref())
            .unwrap();
        assert!(reused_tml2 > 10, "expected TMLv0 prefix reuse, got {reused_tml2}");
        assert_eq!(inc_tml2.token_ids, cold_tml2.token_ids);
        assert_eq!(inc_tml2.message_boundaries, cold_tml2.message_boundaries);
        assert_eq!(inc_tml2.text, cold_tml2.text);
    }

    #[test]
    fn incremental_prefix_reuse_edge_cases_match_cold_render() {
        let opts = Map::new();

        // 1. Non-monotonic TokenSegments marks on Turn 2+ return an error matching cold render.
        let bad_seg_tpl = concat!(
            "[",
            "{% for m in messages %}",
            "{\"text\":\"<|im_start|>\",\"allow_special\":true},",
            "{\"text\":{{ (m.role ~ ':' ~ m.content) | tojson }},\"allow_special\":false},",
            "{\"text\":\"<|im_end|>\",\"allow_special\":true}{% mark loop.index * 3 %},",
            "{% if loop.last and messages|length > 2 %}{% mark 1 %}{% endif %}",
            "{% endfor %}",
            "{\"text\":\"<|im_start|>assistant\",\"allow_special\":true}",
            "]"
        );
        let jinja_seg = build_prefix_test_frontend(
            PromptEncoder::Jinja,
            Some(bad_seg_tpl),
            TemplateEncoding::TokenSegments,
            &[],
        );
        let seg_t1 = vec![
            serde_json::json!({"role": "system", "content": "System."}),
            serde_json::json!({"role": "user", "content": "Hello."}),
        ];
        let (_, seg_pref1, _) = jinja_seg
            .render_chat_with_prefix(&seg_t1, &opts, None)
            .unwrap();
        let mut seg_t2 = seg_t1.clone();
        seg_t2.push(serde_json::json!({"role": "assistant", "content": "Hi."}));
        assert!(jinja_seg.render_chat(&seg_t2, &opts).is_err());
        assert!(
            jinja_seg
                .render_chat_with_prefix(&seg_t2, &opts, seg_pref1.as_ref())
                .is_err(),
            "non-monotonic TokenSegments marks on Turn 2+ must fail identically to cold render"
        );

        // 2. DeepSeek V4 same-length later edit preserves prefix reuse before the edited message.
        let deepseek = build_prefix_test_frontend(
            PromptEncoder::DeepseekV4,
            None,
            TemplateEncoding::Text,
            &[],
        );
        let mut ds_opts = Map::new();
        ds_opts.insert("add_generation_prompt".into(), serde_json::json!(true));
        let ds_t1 = vec![
            serde_json::json!({"role": "system", "content": "Keep instructions stable across turns."}),
            serde_json::json!({"role": "user", "content": "First user message with enough tokens to reuse."}),
            serde_json::json!({"role": "assistant", "content": "AAAA"}),
            serde_json::json!({"role": "user", "content": "Follow-up."}),
        ];
        let (_, ds_pref1, _) = deepseek
            .render_chat_with_prefix(&ds_t1, &ds_opts, None)
            .unwrap();
        let mut ds_t2 = ds_t1.clone();
        ds_t2[2] = serde_json::json!({"role": "assistant", "content": "BBBB"});
        let cold_ds = deepseek.render_chat(&ds_t2, &ds_opts).unwrap();
        let (inc_ds, _, reused_ds) = deepseek
            .render_chat_with_prefix(&ds_t2, &ds_opts, ds_pref1.as_ref())
            .unwrap();
        assert!(
            reused_ds > 20,
            "same-length edit in message 2 must still reuse prefix from messages 0..2, got {reused_ds}"
        );
        assert_eq!(inc_ds.token_ids, cold_ds.token_ids);
        assert_eq!(inc_ds.message_boundaries, cold_ds.message_boundaries);

        // 3. TMLv0 reordered nested tool-call argument keys invalidate prefix at the changed message.
        let tml = build_prefix_test_frontend(
            PromptEncoder::TmlV0,
            None,
            TemplateEncoding::Text,
            &[],
        );
        let mut nested1 = serde_json::Map::new();
        nested1.insert("alpha".into(), serde_json::json!(1));
        nested1.insert("beta".into(), serde_json::json!(2));
        let mut nested2 = serde_json::Map::new();
        nested2.insert("beta".into(), serde_json::json!(2));
        nested2.insert("alpha".into(), serde_json::json!(1));
        let tml_t1 = vec![
            serde_json::json!({"role": "system", "content": "Be brief."}),
            serde_json::json!({"role": "user", "content": "Run tool."}),
            serde_json::json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "check", "arguments": {"nested": serde_json::Value::Object(nested1)}}}]
            }),
        ];
        let tml_t2 = vec![
            serde_json::json!({"role": "system", "content": "Be brief."}),
            serde_json::json!({"role": "user", "content": "Run tool."}),
            serde_json::json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "check", "arguments": {"nested": serde_json::Value::Object(nested2)}}}]
            }),
        ];
        let (cold_tml1, tml_pref1, _) = tml
            .render_chat_with_prefix(&tml_t1, &opts, None)
            .unwrap();
        let cold_tml2 = tml.render_chat(&tml_t2, &opts).unwrap();
        assert_ne!(
            cold_tml1.text, cold_tml2.text,
            "preserve_order must distinguish key ordering in serialized TML tool arguments"
        );
        let (inc_tml2, _, reused_tml2) = tml
            .render_chat_with_prefix(&tml_t2, &opts, tml_pref1.as_ref())
            .unwrap();
        assert!(
            reused_tml2 > 0 && reused_tml2 < cold_tml2.token_ids.len(),
            "TML should reuse messages 0..2 and re-encode message 2, got reused={reused_tml2}"
        );
        assert_eq!(inc_tml2.token_ids, cold_tml2.token_ids);
        assert_eq!(inc_tml2.text, cold_tml2.text);
        assert_eq!(inc_tml2.message_boundaries, cold_tml2.message_boundaries);
    }

    #[test]
    fn fast_byte_level_incremental_and_batch_decoder_matches_tokenizers_bit_for_bit() {
        use tokenizers::AddedToken;
        use tokenizers::decoders::{
            DecoderWrapper, byte_level::ByteLevel as ByteLevelDecoder, fuse::Fuse,
            metaspace::Metaspace, sequence::Sequence as SeqDecoder,
        };
        use tokenizers::models::bpe::{BPE, Vocab};

        // Helper matching GPT-2 byte-to-char mapping so we can construct tokens with
        // arbitrary single/multi-byte UTF-8 fragments, invalid bytes, and literal U+FFFD.
        let mut byte_to_char = ['\0'; 256];
        let mut ext = 256u32;
        for b in 0..=255u32 {
            let visible = matches!(b, 33..=126 | 161..=172 | 174..=255);
            let cp = if visible {
                b
            } else {
                let c = ext;
                ext += 1;
                c
            };
            byte_to_char[b as usize] = char::from_u32(cp).unwrap();
        }
        let enc_bytes = |bs: &[u8]| -> String { bs.iter().map(|&b| byte_to_char[b as usize]).collect() };

        let pieces: Vec<String> = vec![
            enc_bytes(b"hello"),                     // 0: plain ASCII
            enc_bytes(b" world"),                    // 1: leading space
            enc_bytes(b""),                          // 2: empty piece
            enc_bytes(&[0xC3]),                      // 3: 2-byte UTF-8 lead ('é' = C3 A9)
            enc_bytes(&[0xA9]),                      // 4: 2-byte UTF-8 cont
            enc_bytes(&[0xE4]),                      // 5: 3-byte UTF-8 lead ('中' = E4 B8 AD)
            enc_bytes(&[0xB8]),                      // 6: 3-byte UTF-8 mid
            enc_bytes(&[0xAD]),                      // 7: 3-byte UTF-8 tail
            enc_bytes(&[0xF0, 0x9F]),                // 8: 4-byte emoji lead ('🚀' = F0 9F 9A 80)
            enc_bytes(&[0x9A]),                      // 9: 4-byte emoji mid
            enc_bytes(&[0x80]),                      // 10: 4-byte emoji tail
            enc_bytes(&[0xFF]),                      // 11: invalid UTF-8 byte
            enc_bytes(b"hi\xE4"),                    // 12: valid prefix + dangling lead byte
            enc_bytes(&[0xB8, 0xAD, b'!']),          // 13: completion + trailing ASCII
            enc_bytes("\u{FFFD}".as_bytes()),        // 14: literal U+FFFD
            enc_bytes("ok\u{FFFD}".as_bytes()),      // 15: text ending with literal U+FFFD
            enc_bytes(b"\n\t\"json\": 1"),           // 16: whitespace + JSON
        ];
        let vocab: Vocab = pieces
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i as u32))
            .collect();

        let make_frontend = |decoder: Option<DecoderWrapper>| {
            let mut tokenizer =
                Tokenizer::new(BPE::builder().vocab_and_merges(vocab.clone(), vec![]).build().unwrap());
            tokenizer.with_decoder(decoder);
            // Add both special and non-special added tokens containing non-alphabet Unicode chars
            // (like DeepSeek's fullwidth vertical bars `<｜begin▁of▁sentence｜>`).
            tokenizer
                .add_special_tokens([
                    AddedToken::from("<｜begin▁of▁sentence｜>", true), // 17: special non-alphabet
                    AddedToken::from("<|eot|>", true),                 // 18: special ASCII alphabet
                ])
                .unwrap();
            tokenizer
                .add_tokens([
                    AddedToken::from("<｜DSML｜call>", false), // 19: non-special non-alphabet
                ])
                .unwrap();
            Frontend {
                prompt_encoder: PromptEncoder::Jinja,
                image_placeholder_token_id: None,
                ordinary_tokenizer: tokenizer.clone(),
                controls: Default::default(),
                token_classes: TokenClassTable::build(&tokenizer, &Default::default()),
                spelled_image_placeholder: None,
                template_encoding: TemplateEncoding::Text,
                tokenizer,
                template: None,
                template_source: String::new(),
                bos_token_id: None,
                vocabulary_bytes: Default::default(),
                byte_level_decoder: Default::default(),
                effort_levels: Default::default(),
                inline_system_messages: Default::default(),
                defaults: Map::new(),
                encode_threads: EncodeThreadBudget::new(1),
            }
        };

        let streams: &[&[&[u32]]] = &[
            &[&[0], &[1], &[16]],
            &[&[3], &[4], &[5], &[6], &[7], &[8], &[9], &[10]],
            &[&[11], &[0], &[11], &[11], &[1]],
            &[&[12], &[13], &[14], &[0], &[15], &[1]],
            &[&[17], &[0], &[18], &[19], &[2], &[999], &[1]],
            &[&[5], &[11], &[6], &[7]], // invalid mid-sequence, truncated at finish
            &[&[5], &[6]],              // dangling incomplete UTF-8 at finish
            &[&[14]],                   // dangling literal U+FFFD at finish
            &[&[0, 3], &[4, 5, 6], &[7, 17, 19, 1]], // multi-token push batches
            &[&[17], &[18]],            // special-only stream
            &[&[2], &[999]],            // empty + OOV only
        ];

        for decoder in [
            Some(DecoderWrapper::ByteLevel(ByteLevelDecoder::default())),
            Some(DecoderWrapper::Sequence(SeqDecoder::new(vec![
                DecoderWrapper::ByteLevel(ByteLevelDecoder::default()),
            ]))),
            Some(DecoderWrapper::Sequence(SeqDecoder::new(vec![
                DecoderWrapper::ByteLevel(ByteLevelDecoder::default()),
                DecoderWrapper::Fuse(Fuse::default()),
            ]))),
        ] {
            let frontend = make_frontend(decoder);
            assert!(
                frontend.byte_level_decoder().is_some(),
                "pure ByteLevel decoder must engage fast table"
            );

            for skip_special in [false, true] {
                for &chunks in streams {
                    let flat: Vec<u32> = chunks.iter().flat_map(|c| c.iter().copied()).collect();
                    let ref_batch = frontend.tokenizer.decode(&flat, skip_special).unwrap();
                    let fast_batch = frontend.decode(&flat, skip_special).unwrap();
                    assert_eq!(fast_batch, ref_batch, "batch mismatch for {flat:?} skip={skip_special}");

                    let mut fast = frontend.incremental_decoder(skip_special);
                    let mut ref_dec = IncrementalDecoder {
                        backend: IncrementalDecoderBackend::Tokenizer {
                            tokenizer: &frontend.tokenizer,
                            ids: Vec::new(),
                            prefix: String::new(),
                            prefix_index: 0,
                        },
                        skip_special_tokens: skip_special,
                        finished: false,
                    };
                    for &chunk in chunks {
                        let got = fast.push(chunk).unwrap();
                        let exp = ref_dec.push(chunk).unwrap();
                        assert_eq!(
                            got, exp,
                            "step mismatch on chunk {chunk:?} in stream {chunks:?} skip={skip_special}"
                        );
                        #[cfg(feature = "server")]
                        assert_eq!(
                            fast.pending_text().unwrap(),
                            ref_dec.pending_text().unwrap(),
                            "pending_text mismatch on chunk {chunk:?} in stream {chunks:?} skip={skip_special}"
                        );
                    }
                    assert_eq!(
                        fast.finish().unwrap(),
                        ref_dec.finish().unwrap(),
                        "finish mismatch on stream {chunks:?} skip={skip_special}"
                    );
                    assert_eq!(fast.finish().unwrap(), "");
                    assert!(fast.push(&[0]).is_err());
                }
            }
        }

        // Non-ByteLevel decoders (Metaspace, None) must transparently stay on the generic backend.
        let meta_fe = make_frontend(Some(DecoderWrapper::Metaspace(Metaspace::default())));
        assert!(meta_fe.byte_level_decoder().is_none());
        let none_fe = make_frontend(None);
        assert!(none_fe.byte_level_decoder().is_none());
    }

    #[test]
    fn byte_level_decoder_matches_reference_for_normalized_added_and_special_tokens() {
        use tokenizers::AddedToken;
        use tokenizers::decoders::{DecoderWrapper, byte_level::ByteLevel as ByteLevelDecoder};
        use tokenizers::models::bpe::{BPE, Vocab};
        use tokenizers::normalizers::{ByteLevel as ByteLevelNormalizer, Lowercase, Sequence as NormSeq};

        let build = |normalizer: tokenizers::NormalizerWrapper| -> (Frontend, Vec<u32>) {
            let mut vocab: Vocab = Vocab::new();
            vocab.insert("hello".to_owned(), 0);
            vocab.insert("Ġworld".to_owned(), 1);
            let mut tokenizer =
                Tokenizer::new(BPE::builder().vocab_and_merges(vocab, vec![]).build().unwrap());
            tokenizer.with_normalizer(Some(normalizer)).unwrap();
            tokenizer.with_decoder(Some(DecoderWrapper::ByteLevel(ByteLevelDecoder::default())));
            tokenizer
                .add_tokens([
                    AddedToken::from("café", false).normalized(true),
                    AddedToken::from("Ġ", false).normalized(true),
                    AddedToken::from("raw_unnorm", false).normalized(false),
                ])
                .unwrap();
            tokenizer
                .add_special_tokens([
                    AddedToken::from("CAFÉ_SPEC", true).normalized(true),
                    AddedToken::from("<|eos|>", true).normalized(false),
                ])
                .unwrap();
            let ids: Vec<u32> = (0..=6).collect();
            let frontend = Frontend {
                prompt_encoder: PromptEncoder::Jinja,
                image_placeholder_token_id: None,
                ordinary_tokenizer: tokenizer.clone(),
                controls: Default::default(),
                token_classes: TokenClassTable::build(&tokenizer, &Default::default()),
                spelled_image_placeholder: None,
                template_encoding: TemplateEncoding::Text,
                tokenizer,
                template: None,
                template_source: String::new(),
                bos_token_id: None,
                vocabulary_bytes: Default::default(),
                byte_level_decoder: Default::default(),
                effort_levels: Default::default(),
                inline_system_messages: Default::default(),
                defaults: Map::new(),
                encode_threads: EncodeThreadBudget::new(1),
            };
            (frontend, ids)
        };

        for normalizer in [
            tokenizers::NormalizerWrapper::ByteLevel(ByteLevelNormalizer::default()),
            tokenizers::NormalizerWrapper::Sequence(NormSeq::new(vec![
                Lowercase.into(),
                ByteLevelNormalizer::default().into(),
            ])),
        ] {
            let (frontend, ids) = build(normalizer);
            assert!(
                frontend.byte_level_decoder().is_some(),
                "pure ByteLevel decoder with normalizer must engage fast table"
            );
            for skip_special in [false, true] {
                // Single-ID exact parity (specifically catches normalized `café`, `Ġ`, and
                // normalized special token `CAFÉ_SPEC`).
                for &id in &ids {
                    let ref_single = frontend.tokenizer.decode(&[id], skip_special).unwrap();
                    let fast_single = frontend.decode(&[id], skip_special).unwrap();
                    assert_eq!(
                        fast_single, ref_single,
                        "single-id mismatch for id={id} skip_special={skip_special}"
                    );
                }
                // Full batch + incremental parity.
                let ref_batch = frontend.tokenizer.decode(&ids, skip_special).unwrap();
                let fast_batch = frontend.decode(&ids, skip_special).unwrap();
                assert_eq!(fast_batch, ref_batch, "batch mismatch skip={skip_special}");

                let mut fast = frontend.incremental_decoder(skip_special);
                let mut ref_dec = IncrementalDecoder {
                    backend: IncrementalDecoderBackend::Tokenizer {
                        tokenizer: &frontend.tokenizer,
                        ids: Vec::new(),
                        prefix: String::new(),
                        prefix_index: 0,
                    },
                    skip_special_tokens: skip_special,
                    finished: false,
                };
                for &id in &ids {
                    assert_eq!(
                        fast.push(&[id]).unwrap(),
                        ref_dec.push(&[id]).unwrap(),
                        "incremental push mismatch id={id} skip={skip_special}"
                    );
                    #[cfg(feature = "server")]
                    assert_eq!(
                        fast.pending_text().unwrap(),
                        ref_dec.pending_text().unwrap(),
                        "pending_text mismatch id={id} skip={skip_special}"
                    );
                }
                assert_eq!(fast.finish().unwrap(), ref_dec.finish().unwrap());
            }
        }
    }

    #[test]
    #[ignore = "microbenchmark: run with --release -- --ignored --nocapture"]
    fn bench_byte_level_129k_incremental_and_batch_decode() {
        use std::time::Instant;
        use tokenizers::AddedToken;
        use tokenizers::decoders::{DecoderWrapper, byte_level::ByteLevel as ByteLevelDecoder};
        use tokenizers::models::bpe::{BPE, Vocab};

        let vocab_size = 129_280usize;
        let mut vocab: Vocab = Vocab::with_capacity(vocab_size);
        for i in 0..vocab_size {
            let tok = if i % 4 == 0 {
                format!("Ġtok{i}")
            } else {
                format!("w{i}")
            };
            vocab.insert(tok, i as u32);
        }
        let mut tokenizer =
            Tokenizer::new(BPE::builder().vocab_and_merges(vocab, vec![]).build().unwrap());
        tokenizer.with_decoder(Some(DecoderWrapper::ByteLevel(ByteLevelDecoder::default())));
        tokenizer
            .add_special_tokens([
                AddedToken::from("<｜begin▁of▁sentence｜>", true),
                AddedToken::from("<｜end▁of▁sentence｜>", true),
            ])
            .unwrap();
        let frontend = Frontend {
            prompt_encoder: PromptEncoder::Jinja,
            image_placeholder_token_id: None,
            ordinary_tokenizer: tokenizer.clone(),
            controls: Default::default(),
            token_classes: TokenClassTable::build(&tokenizer, &Default::default()),
            spelled_image_placeholder: None,
            template_encoding: TemplateEncoding::Text,
            tokenizer,
            template: None,
            template_source: String::new(),
            bos_token_id: None,
            vocabulary_bytes: Default::default(),
            byte_level_decoder: Default::default(),
            effort_levels: Default::default(),
            inline_system_messages: Default::default(),
            defaults: Map::new(),
            encode_threads: EncodeThreadBudget::new(1),
        };

        let t_build = Instant::now();
        assert!(frontend.byte_level_decoder().is_some());
        let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;

        let n_tokens = 100_000usize;
        let stream: Vec<u32> = (0..n_tokens).map(|i| ((i * 7919) % vocab_size) as u32).collect();

        // Incremental 1-token-at-a-time streaming decode: baseline vs fast.
        let t_ref = Instant::now();
        let mut ref_dec = IncrementalDecoder {
            backend: IncrementalDecoderBackend::Tokenizer {
                tokenizer: &frontend.tokenizer,
                ids: Vec::new(),
                prefix: String::new(),
                prefix_index: 0,
            },
            skip_special_tokens: false,
            finished: false,
        };
        let mut ref_bytes = 0usize;
        for &id in &stream {
            if let Some(s) = ref_dec.push(&[id]).unwrap() {
                ref_bytes += s.len();
            }
        }
        ref_bytes += ref_dec.finish().unwrap().len();
        let ref_s = t_ref.elapsed().as_secs_f64();

        let t_fast = Instant::now();
        let mut fast_dec = frontend.incremental_decoder(false);
        let mut fast_bytes = 0usize;
        for &id in &stream {
            if let Some(s) = fast_dec.push(&[id]).unwrap() {
                fast_bytes += s.len();
            }
        }
        fast_bytes += fast_dec.finish().unwrap().len();
        let fast_s = t_fast.elapsed().as_secs_f64();
        assert_eq!(fast_bytes, ref_bytes);

        // Batch decode (20 x 4096 tokens): baseline vs fast.
        let batch = &stream[..4096];
        let t_bref = Instant::now();
        let mut bref_bytes = 0usize;
        for _ in 0..20 {
            bref_bytes += frontend.tokenizer.decode(batch, false).unwrap().len();
        }
        let bref_s = t_bref.elapsed().as_secs_f64();

        let t_bfast = Instant::now();
        let mut bfast_bytes = 0usize;
        for _ in 0..20 {
            bfast_bytes += frontend.decode(batch, false).unwrap().len();
        }
        let bfast_s = t_bfast.elapsed().as_secs_f64();
        assert_eq!(bfast_bytes, bref_bytes);

        println!(
            "BYTE_LEVEL_129K_BENCH build_ms={build_ms:.2} inc_ref_ns={:.1} inc_fast_ns={:.1} inc_speedup={:.2}x batch_ref_us={:.1} batch_fast_us={:.1} batch_speedup={:.2}x",
            ref_s * 1e9 / n_tokens as f64,
            fast_s * 1e9 / n_tokens as f64,
            ref_s / fast_s,
            bref_s * 1e6 / 20.0,
            bfast_s * 1e6 / 20.0,
            bref_s / bfast_s,
        );
    }

    fn build_deepseek_v41_multiturn_messages(turns: usize) -> Vec<Json> {
        use serde_json::json;
        let mut messages = Vec::with_capacity(turns * 2 + 2);
        messages.push(json!({
            "role": "system",
            "content": "You are a precise coding assistant. Follow instructions carefully and keep responses concise."
        }));
        for turn in 0..turns {
            let user_body = format!(
                "Turn {turn}: analyze module_{turn}.rs with café/世界 UTF-8 markers and explain why the scheduler loop at line {} allocates buffers. {}",
                100 + turn * 7,
                "context payload token sequence ".repeat(48)
            );
            messages.push(json!({"role": "user", "content": user_body}));
            if turn + 1 < turns {
                let reasoning = format!(
                    "Checking turn {turn} invariants across {} entries. {}",
                    turn + 1,
                    "reasoning step detail ".repeat(24)
                );
                let answer = format!(
                    "Turn {turn} summary: verified path_{turn} with zero regressions. {}",
                    "assistant explanation sentence ".repeat(24)
                );
                messages.push(json!({
                    "role": "assistant",
                    "reasoning_content": reasoning,
                    "content": answer
                }));
            }
        }
        messages
    }

    #[test]
    fn deepseek_parallel_ordinary_spans_match_sequential_and_engage_helpers() {
        use serde_json::json;
        let extra = ["<｜reasoning_effort｜>"];
        let mut fe = build_prefix_test_frontend(
            PromptEncoder::DeepseekV41,
            None,
            TemplateEncoding::Text,
            &extra,
        )
        .with_max_encode_threads(1);

        let mut opts = Map::new();
        opts.insert("add_generation_prompt".into(), json!(true));
        opts.insert("thinking_mode".into(), json!("thinking"));

        // 1. Cold 36-turn conversation (~120 KiB split across ~70 segments, each < 32 KiB).
        let messages = build_deepseek_v41_multiturn_messages(36);
        let (seq_prompt, seq_prefix, seq_reused) =
            fe.render_chat_with_prefix(&messages, &opts, None).unwrap();
        fe = fe.with_max_encode_threads(8);
        let (par_prompt, par_prefix, par_reused) =
            fe.render_chat_with_prefix(&messages, &opts, None).unwrap();
        assert_eq!(seq_reused, 0);
        assert_eq!(par_reused, 0);
        assert_eq!(par_prompt.text, seq_prompt.text);
        assert_eq!(par_prompt.token_ids, seq_prompt.token_ids);
        assert_eq!(par_prompt.message_boundaries, seq_prompt.message_boundaries);
        assert!(
            fe.encode_threads
                .peak_helpers
                .load(std::sync::atomic::Ordering::Relaxed)
                >= 1,
            "expected multi-turn DeepSeek tokenization to engage parallel helper threads"
        );

        // 2. Incremental suffix with 16 newly appended turns (> 32 KiB suffix across many spans).
        let mut extended = messages;
        extended.push(json!({
            "role": "assistant",
            "reasoning_content": "Extending session.",
            "content": "Ready for the next batch."
        }));
        for extra_turn in 36..52 {
            extended.push(json!({
                "role": "user",
                "content": format!("Follow-up {extra_turn}: {}", "suffix payload text ".repeat(56))
            }));
            if extra_turn + 1 < 52 {
                extended.push(json!({
                    "role": "assistant",
                    "reasoning_content": format!("Plan {extra_turn}. {}", "step ".repeat(20)),
                    "content": format!("Done {extra_turn}. {}", "result ".repeat(20))
                }));
            }
        }
        fe = fe.with_max_encode_threads(1);
        let (seq_ext, _, seq_ext_reused) = fe
            .render_chat_with_prefix(&extended, &opts, seq_prefix.as_ref())
            .unwrap();
        fe = fe.with_max_encode_threads(8);
        let (par_ext, _, par_ext_reused) = fe
            .render_chat_with_prefix(&extended, &opts, par_prefix.as_ref())
            .unwrap();
        assert!(seq_ext_reused > 1000, "expected DeepSeek prefix reuse");
        assert_eq!(par_ext_reused, seq_ext_reused);
        assert_eq!(par_ext.token_ids, seq_ext.token_ids);
        assert_eq!(par_ext.message_boundaries, seq_ext.message_boundaries);

        // 3. Dominant single-span prompt (one 48 KiB user turn + > 4 KiB across small turns)
        //    falls through to sequential `encode_with_budget` so the giant span keeps full
        //    intra-span parallelism instead of being serialized on one inter-span worker.
        let mut single_big = vec![
            json!({"role": "system", "content": "System rules. ".repeat(180)}),
            json!({"role": "user", "content": "Prior small turn. ".repeat(180)}),
            json!({"role": "assistant", "content": "Acknowledged. ".repeat(180)}),
            json!({"role": "user", "content": "large document segment ".repeat(2200)}),
        ];
        fe = fe.with_max_encode_threads(1);
        let seq_big = fe.render_chat(&single_big, &opts).unwrap();
        fe = fe.with_max_encode_threads(8);
        let par_big = fe.render_chat(&single_big, &opts).unwrap();
        assert_eq!(par_big.token_ids, seq_big.token_ids);
        assert_eq!(par_big.message_boundaries, seq_big.message_boundaries);
        // Also verify empty/adjacent-special spans (empty assistant content) stay bit-exact.
        single_big.push(json!({"role": "assistant", "content": ""}));
        single_big.push(json!({"role": "user", "content": "ok"}));
        fe = fe.with_max_encode_threads(1);
        let seq_empty = fe.render_chat(&single_big, &opts).unwrap();
        fe = fe.with_max_encode_threads(8);
        let par_empty = fe.render_chat(&single_big, &opts).unwrap();
        assert_eq!(par_empty.token_ids, seq_empty.token_ids);
        assert_eq!(par_empty.message_boundaries, seq_empty.message_boundaries);
    }

    #[test]
    #[ignore = "manual release benchmark (--release -- --ignored --nocapture)"]
    fn bench_deepseek_multiturn_cold_tokenization() {
        use serde_json::json;
        use std::hint::black_box;
        use std::time::Instant;

        let extra = ["<｜reasoning_effort｜>"];
        let mut fe = build_prefix_test_frontend(
            PromptEncoder::DeepseekV41,
            None,
            TemplateEncoding::Text,
            &extra,
        )
        .with_max_encode_threads(1);

        let mut opts = Map::new();
        opts.insert("add_generation_prompt".into(), json!(true));
        opts.insert("thinking_mode".into(), json!("thinking"));

        let messages = build_deepseek_v41_multiturn_messages(64);
        let ref_out = fe.render_chat(&messages, &opts).unwrap();

        const ITERS: usize = 10;
        let t0 = Instant::now();
        for _ in 0..ITERS {
            let out = fe.render_chat(&messages, &opts).unwrap();
            black_box(out.token_ids.len());
        }
        let seq_ms = t0.elapsed().as_secs_f64() * 1e3 / ITERS as f64;

        fe = fe.with_max_encode_threads(8);
        let par_out = fe.render_chat(&messages, &opts).unwrap();
        assert_eq!(par_out.token_ids, ref_out.token_ids);
        assert_eq!(par_out.message_boundaries, ref_out.message_boundaries);

        let t1 = Instant::now();
        for _ in 0..ITERS {
            let out = fe.render_chat(&messages, &opts).unwrap();
            black_box(out.token_ids.len());
        }
        let par_ms = t1.elapsed().as_secs_f64() * 1e3 / ITERS as f64;

        eprintln!(
            "BENCH deepseek_v41_64turn (bytes={} tokens={}): seq_1t={seq_ms:.2} ms par_8t={par_ms:.2} ms speedup={:.2}x",
            ref_out.text.len(),
            ref_out.token_ids.len(),
            seq_ms / par_ms,
        );
    }

    #[test]
    #[ignore = "requires FLARE_DEEPSEEK_TEST_SNAPSHOT pointing to DeepSeek-V4.1-Flash-1017"]
    fn deepseek_snapshot_parallel_ordinary_spans_match_sequential() {
        use serde_json::json;
        use sha2::{Digest, Sha256};

        let root = std::path::PathBuf::from(
            std::env::var_os("FLARE_DEEPSEEK_TEST_SNAPSHOT")
                .expect("FLARE_DEEPSEEK_TEST_SNAPSHOT is required"),
        );
        let tok_path = root.join("tokenizer.json");
        let tok_bytes = std::fs::read(&tok_path).unwrap();
        let cfg_bytes = std::fs::read(root.join("tokenizer_config.json")).unwrap();
        let cfg_val: serde_json::Value = serde_json::from_slice(&cfg_bytes).unwrap();
        let content = |v: &serde_json::Value| v.get("content").unwrap_or(v).clone();
        let mut tok_settings_map = serde_json::Map::new();
        for name in [
            "bos_token",
            "eos_token",
            "unk_token",
            "sep_token",
            "pad_token",
            "cls_token",
            "mask_token",
        ] {
            if let Some(value) = cfg_val.get(name).filter(|v| !v.is_null()) {
                tok_settings_map.insert(name.into(), content(value));
            }
        }
        if let Some(values) = cfg_val
            .get("additional_special_tokens")
            .and_then(serde_json::Value::as_array)
        {
            tok_settings_map.insert(
                "additional_special_tokens".into(),
                json!({"values": values.iter().map(content).collect::<Vec<_>>()}),
            );
        }
        let tokens: TokenizerSettings =
            serde_json::from_value(serde_json::Value::Object(tok_settings_map)).unwrap();
        let settings = FrontendSettings {
            prompt_encoder: PromptEncoder::DeepseekV41,
            image_placeholder_token_id: None,
            tokenizer: tokens.clone(),
            eos_token_ids: vec![],
            template_encoding: Default::default(),
            #[cfg(feature = "images")]
            image: None,
        };
        let mut fe = Frontend::load_with_settings(
            FrontendAssets {
                tokenizer: Asset {
                    path: tok_path,
                    range: None,
                    sha256: format!("{:x}", Sha256::digest(&tok_bytes)),
                },
                tokens,
                chat_template: None,
            },
            Map::new(),
            &settings,
        )
        .unwrap()
        .with_max_encode_threads(1);

        let mut opts = Map::new();
        opts.insert("add_generation_prompt".into(), json!(true));
        opts.insert("thinking_mode".into(), json!("thinking"));

        let messages = build_deepseek_v41_multiturn_messages(36);
        let (seq_prompt, seq_prefix, seq_reused) =
            fe.render_chat_with_prefix(&messages, &opts, None).unwrap();
        fe = fe.with_max_encode_threads(8);
        let (par_prompt, par_prefix, par_reused) =
            fe.render_chat_with_prefix(&messages, &opts, None).unwrap();
        assert_eq!(seq_reused, 0);
        assert_eq!(par_reused, 0);
        assert_eq!(par_prompt.text, seq_prompt.text);
        assert_eq!(par_prompt.token_ids, seq_prompt.token_ids);
        assert_eq!(par_prompt.message_boundaries, seq_prompt.message_boundaries);
        assert!(
            fe.encode_threads
                .peak_helpers
                .load(std::sync::atomic::Ordering::Relaxed)
                >= 1,
            "expected multi-turn DeepSeek snapshot tokenization to engage parallel helpers"
        );

        let mut extended = messages;
        for extra_turn in 36..52 {
            extended.push(json!({
                "role": "assistant",
                "reasoning_content": format!("Plan {extra_turn}. {}", "step ".repeat(20)),
                "content": format!("Done {extra_turn}. {}", "result ".repeat(20))
            }));
            extended.push(json!({
                "role": "user",
                "content": format!("Follow-up {extra_turn}: {}", "suffix payload text ".repeat(56))
            }));
        }
        fe = fe.with_max_encode_threads(1);
        let (seq_ext, _, seq_ext_reused) = fe
            .render_chat_with_prefix(&extended, &opts, seq_prefix.as_ref())
            .unwrap();
        fe = fe.with_max_encode_threads(8);
        let (par_ext, _, par_ext_reused) = fe
            .render_chat_with_prefix(&extended, &opts, par_prefix.as_ref())
            .unwrap();
        assert!(
            seq_ext_reused > 0,
            "expected incremental snapshot render to reuse prior prefix"
        );
        assert_eq!(par_ext_reused, seq_ext_reused);
        assert_eq!(par_ext.text, seq_ext.text);
        assert_eq!(par_ext.token_ids, seq_ext.token_ids);
        assert_eq!(par_ext.message_boundaries, seq_ext.message_boundaries);
    }

    #[test]
    fn ordinary_span_helpers_reject_inverted_and_oob_ranges_without_panicking() {
        let frontend = role_frontend("");
        let mut ids = Vec::new();
        let mut offsets = Vec::new();
        assert!(frontend.push_ordinary("hello", 4..2, &mut ids, &mut offsets).is_err());
        assert!(frontend.push_ordinary("hello", 0..9, &mut ids, &mut offsets).is_err());
        assert!(frontend.encode_ordinary_spans("hello", &[4..2]).is_err());
        assert!(frontend.encode_ordinary_spans("hello", &[0..9]).is_err());
        assert!(ids.is_empty() && offsets.is_empty());
    }

    /// Verbatim pre-change reference `push_segment` for differential parity checks.
    #[allow(clippy::too_many_arguments)]
    fn legacy_push_segment(
        frontend: &Frontend,
        text: &str,
        ordinary: &[std::ops::Range<usize>],
        ids: &[u32],
        offsets: &[(usize, usize)],
        images: usize,
        ids_out: &mut Vec<u32>,
        offsets_out: &mut Vec<(usize, usize)>,
        mut cuts_out: Option<&mut Vec<prefix::TextCut>>,
        mut dirty_ranges_out: Option<&mut Vec<std::ops::Range<usize>>>,
    ) -> Result<bool> {
        let added = frontend
            .tokenizer
            .get_added_vocabulary()
            .get_added_tokens_decoder();
        let spelled = |at: usize| {
            let (start, end) = offsets[at];
            let own = added.get(&ids[at]).and_then(|token| {
                let found = text.get(start..end)?.find(token.content.as_str())?;
                Some(start + found..start + found + token.content.len())
            });
            let own = own.unwrap_or(start..end);
            overlaps_ordinary(ordinary, own.start, own.end)
        };
        let positional = frontend.spelled_image_placeholder.filter(|id| {
            let requested = (0..ids.len())
                .filter(|&at| ids[at] == *id && spelled(at))
                .count();
            let written = ids.iter().filter(|token| *token == id).count() - requested;
            requested > 0 && written + requested == images
        });
        let closes = |at: usize| {
            let id = ids[at];
            (added.contains_key(&id) && !(frontend.controls.contains(&id) && spelled(at)))
                || positional == Some(id)
        };
        let (mut from, mut from_byte, mut dirty) = (0, 0, false);
        let mut first_region = true;
        let mut first_region_dirty = false;
        for at in 0..=ids.len() {
            if at < ids.len() && !closes(at) {
                dirty |= frontend.controls.contains(&ids[at]) && added.contains_key(&ids[at]);
                continue;
            }
            if first_region {
                first_region_dirty = dirty;
                first_region = false;
            }
            let out_start = ids_out.len();
            if dirty {
                let end = offsets.get(at).map_or(text.len(), |span| span.0);
                frontend.push_dirty_region(
                    text,
                    ids,
                    offsets,
                    from..at,
                    from_byte..end,
                    |idx| frontend.controls.contains(&ids[idx]) && added.contains_key(&ids[idx]),
                    ids_out,
                    offsets_out,
                )?;
                if let Some(ranges) = dirty_ranges_out.as_deref_mut()
                    && ids_out.len() > out_start
                {
                    ranges.push(out_start..ids_out.len());
                }
            } else {
                ids_out.extend_from_slice(&ids[from..at]);
                offsets_out.extend_from_slice(&offsets[from..at]);
            }
            if at < ids.len() {
                ids_out.push(ids[at]);
                offsets_out.push(offsets[at]);
                from_byte = offsets[at].1;
                if let Some(cuts) = cuts_out.as_deref_mut()
                    && offsets[at].1 > 0
                {
                    cuts.push(prefix::TextCut {
                        byte_end: offsets[at].1,
                        token_end: ids_out.len(),
                        last_token_id: ids[at],
                        last_token_span: offsets[at],
                        after_closing_token: true,
                    });
                }
            }
            from = at + 1;
            dirty = false;
        }
        Ok(first_region_dirty)
    }

    fn build_jinja_parity_frontend(
        vocab_size: usize,
        with_placeholder: bool,
        template: &str,
    ) -> Frontend {
        use tokenizers::AddedToken;

        let mut tokenizer = byte_level_bpe_tokenizer(&[]);
        if vocab_size > 256 {
            let extra: Vec<AddedToken> = (0..vocab_size.min(64))
                .map(|i| AddedToken::from(format!("<|extra_{i}|>"), false))
                .collect();
            let _ = tokenizer.add_tokens(extra);
        }
        let _ = tokenizer.add_special_tokens([
            AddedToken::from("<|im_start|>", true),
            AddedToken::from("<|im_end|>", true),
            AddedToken::from("<|think|>", true),
            AddedToken::from("<|img|>", true),
        ]);
        let _ = tokenizer.add_tokens([
            AddedToken::from("/nothink", false),
            AddedToken::from("<|lstrip_ctrl|>", true).lstrip(true).rstrip(true),
        ]);
        let tok_bytes = tokenizer.to_string(false).unwrap().into_bytes();
        let tpl_bytes = template.as_bytes().to_vec();
        let dir = std::env::temp_dir().join(format!(
            "flare-frontend-parity-{}-{:?}-{vocab_size}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let tok_path = dir.join("tokenizer.json");
        let tpl_path = dir.join("template.jinja");
        std::fs::write(&tok_path, &tok_bytes).unwrap();
        std::fs::write(&tpl_path, &tpl_bytes).unwrap();
        let assets = FrontendAssets {
            tokenizer: Asset {
                path: tok_path,
                sha256: format!("{:x}", Sha256::digest(&tok_bytes)),
                range: None,
            },
            tokens: TokenizerSettings::default(),
            chat_template: Some(Asset {
                path: tpl_path,
                sha256: format!("{:x}", Sha256::digest(&tpl_bytes)),
                range: None,
            }),
        };
        let mut fe = Frontend::load(assets, Map::new()).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let lstrip_id = fe.tokenizer.token_to_id("<|lstrip_ctrl|>").unwrap();
        fe = fe.with_controls([lstrip_id]);
        if with_placeholder {
            fe.spelled_image_placeholder = fe.tokenizer.token_to_id("<|img|>");
            fe.controls.extend(fe.spelled_image_placeholder);
            fe.token_classes = TokenClassTable::build(&fe.tokenizer, &fe.controls);
        }
        fe
    }

    #[test]
    fn token_class_table_and_push_segment_match_legacy_reference_across_regimes() {
        // 1. TokenClassTable dense (`span <= 524_288`) and sparse (`span > 524_288`) parity.
        let mut controls = std::collections::HashSet::new();
        controls.insert(128_001);
        controls.insert(128_064);
        controls.insert(999_999);
        let dense_ids = [128_000u32, 128_001, 128_031, 128_032, 128_064, 128_511];
        let dense = TokenClassTable::from_added_and_controls(dense_ids, &controls);
        assert!(!dense.dense_bits.is_empty() && dense.sparse.is_empty());
        for probe in [
            0u32, 1, 127_999, 128_000, 128_001, 128_002, 128_031, 128_032, 128_064, 128_511,
            128_512, 999_999, u32::MAX,
        ] {
            let expected = if !dense_ids.contains(&probe) {
                TOKEN_NORMAL
            } else if controls.contains(&probe) {
                TOKEN_ADDED_CONTROL
            } else {
                TOKEN_ADDED_LEXICAL
            };
            assert_eq!(dense.classify(probe), expected, "dense mismatch for {probe}");
        }

        let sparse_ids = [5u32, 128_001, 2_000_000];
        let sparse = TokenClassTable::from_added_and_controls(sparse_ids, &controls);
        assert!(sparse.dense_bits.is_empty() && !sparse.sparse.is_empty());
        for probe in [0u32, 4, 5, 6, 128_000, 128_001, 1_999_999, 2_000_000, 2_000_001] {
            let expected = if !sparse_ids.contains(&probe) {
                TOKEN_NORMAL
            } else if controls.contains(&probe) {
                TOKEN_ADDED_CONTROL
            } else {
                TOKEN_ADDED_LEXICAL
            };
            assert_eq!(sparse.classify(probe), expected, "sparse mismatch for {probe}");
        }

        let empty = TokenClassTable::from_added_and_controls(std::iter::empty(), &controls);
        assert_eq!(empty.classify(0), TOKEN_NORMAL);
        assert_eq!(empty.classify(128_001), TOKEN_NORMAL);

        // 2. Differential parity of `push_segment` across clean, lexical added, template
        // control, spelled control, lstrip/rstrip control, and positional image placeholder
        // (`images == 0`, `images == 1`, `images == 2`, mismatching count).
        let template = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% mark %}{% endfor %}";
        let fe = build_jinja_parity_frontend(512, true, template);
        let text = "<|im_start|>user\nhello /nothink world <|im_end|> spelled <|lstrip_ctrl|> <|img|> tail <|img|><|im_end|>\n";
        let ordinary_ranges = vec![
            17..text.len() - 10, // covers `/nothink`, spelled `<|im_end|>`, `<|lstrip_ctrl|>`, both `<|img|>`
        ];
        let (seg_ids, seg_offsets) =
            encode_with_budget(&fe.tokenizer, text, false, &fe.encode_threads).unwrap();
        for images in [0usize, 1, 2, 3] {
            let (mut opt_ids, mut opt_off, mut opt_cuts, mut opt_dirty) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let (mut ref_ids, mut ref_off, mut ref_cuts, mut ref_dirty) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let opt_first = fe
                .push_segment(
                    text,
                    &ordinary_ranges,
                    &seg_ids,
                    &seg_offsets,
                    images,
                    &mut opt_ids,
                    &mut opt_off,
                    Some(&mut opt_cuts),
                    Some(&mut opt_dirty),
                )
                .unwrap();
            let ref_first = legacy_push_segment(
                &fe,
                text,
                &ordinary_ranges,
                &seg_ids,
                &seg_offsets,
                images,
                &mut ref_ids,
                &mut ref_off,
                Some(&mut ref_cuts),
                Some(&mut ref_dirty),
            )
            .unwrap();
            assert_eq!(opt_first, ref_first, "first_region_dirty mismatch at images={images}");
            assert_eq!(opt_ids, ref_ids, "ids mismatch at images={images}");
            assert_eq!(opt_off, ref_off, "offsets mismatch at images={images}");
            assert_eq!(opt_dirty, ref_dirty, "dirty ranges mismatch at images={images}");
            assert_eq!(opt_cuts.len(), ref_cuts.len(), "cuts len mismatch at images={images}");
            for (a, b) in opt_cuts.iter().zip(&ref_cuts) {
                assert_eq!(
                    (a.byte_end, a.token_end, a.last_token_id, a.last_token_span, a.after_closing_token),
                    (b.byte_end, b.token_end, b.last_token_id, b.last_token_span, b.after_closing_token)
                );
            }
        }

        // 3. Multi-turn Jinja text prefix reuse parity against full cold render across 24 turns
        // with checkpoint hints, spelled controls, and lexical added tokens.
        let template_marked = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% mark %}{% endfor %}";
        let fe_reuse = build_jinja_parity_frontend(512, false, template_marked);
        let mut msgs = Vec::new();
        let mut prev_prefix: Option<RenderedPrefix> = None;
        for turn in 0..16usize {
            msgs.push(serde_json::json!({
                "role": if turn % 2 == 0 { "user" } else { "assistant" },
                "content": format!("Turn {turn}: alpha beta /nothink payload {}", "text ".repeat(24))
            }));
            let cold = fe_reuse.render_chat(&msgs, &Map::new()).unwrap();
            let (warm, next_prefix, reused) = fe_reuse
                .render_chat_with_prefix(&msgs, &Map::new(), prev_prefix.as_ref())
                .unwrap();
            if turn > 0 {
                assert!(reused > 0, "expected prefix reuse at turn {turn}");
            }
            assert_eq!(warm.text, cold.text);
            assert_eq!(warm.token_ids, cold.token_ids);
            assert_eq!(warm.message_boundaries, cold.message_boundaries);
            assert_eq!(warm.ordinary, cold.ordinary);
            prev_prefix = next_prefix;
        }
    }

    #[test]
    #[ignore = "manual high-concurrency CPU A/B benchmark for frontend push_segment and prefix reuse"]
    fn bench_frontend_push_segment_and_prefix_reuse_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        let template = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% mark %}{% endfor %}";
        let fe = build_jinja_parity_frontend(4096, true, template);
        let im_start = fe.tokenizer.token_to_id("<|im_start|>").unwrap();
        let im_end = fe.tokenizer.token_to_id("<|im_end|>").unwrap();
        let nothink = fe.tokenizer.token_to_id("/nothink").unwrap();

        // Synthesize realistic 16k, 64k, and 128k token segments (with periodic template controls
        // and lexical tokens, matching high-concurrency agent prompts).
        for &(label, tok_count, iters) in &[
            ("push_segment_16k_vision_no_img", 16_384usize, 400usize),
            ("push_segment_64k_vision_no_img", 65_536usize, 120usize),
            ("push_segment_128k_vision_no_img", 131_072usize, 60usize),
        ] {
            let mut text = String::with_capacity(tok_count * 4);
            let mut ids = Vec::with_capacity(tok_count);
            let mut offsets = Vec::with_capacity(tok_count);
            let mut ordinary = Vec::new();
            for i in 0..tok_count {
                let start = text.len();
                let id = if i % 512 == 0 {
                    text.push_str("<|im_start|>");
                    im_start
                } else if i % 512 == 511 {
                    text.push_str("<|im_end|>");
                    im_end
                } else if i % 1024 == 10 {
                    text.push_str("/nothink");
                    nothink
                } else {
                    text.push_str("ab ");
                    ((i % 80) + 1) as u32
                };
                let end = text.len();
                if i % 512 == 1 {
                    ordinary.push(start..start + 1);
                } else if i % 512 > 1 && i % 512 < 511 {
                    ordinary.last_mut().unwrap().end = end;
                }
                ids.push(id);
                offsets.push((start, end));
            }

            // Pre-timing bit-exact parity assertion against verbatim legacy_push_segment.
            let (mut opt_ids, mut opt_off, mut opt_cuts, mut opt_dirty) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let (mut ref_ids, mut ref_off, mut ref_cuts, mut ref_dirty) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let opt_f = fe
                .push_segment(
                    &text,
                    &ordinary,
                    &ids,
                    &offsets,
                    0,
                    &mut opt_ids,
                    &mut opt_off,
                    Some(&mut opt_cuts),
                    Some(&mut opt_dirty),
                )
                .unwrap();
            let ref_f = legacy_push_segment(
                &fe,
                &text,
                &ordinary,
                &ids,
                &offsets,
                0,
                &mut ref_ids,
                &mut ref_off,
                Some(&mut ref_cuts),
                Some(&mut ref_dirty),
            )
            .unwrap();
            assert_eq!(opt_f, ref_f);
            assert_eq!(opt_ids, ref_ids);
            assert_eq!(opt_off, ref_off);
            assert_eq!(opt_cuts.len(), ref_cuts.len());
            assert_eq!(opt_dirty, ref_dirty);

            let mut chk = 0u64;
            let t0 = Instant::now();
            for _ in 0..iters {
                opt_ids.clear();
                opt_off.clear();
                opt_cuts.clear();
                opt_dirty.clear();
                let f = fe
                    .push_segment(
                        &text,
                        &ordinary,
                        &ids,
                        &offsets,
                        0,
                        &mut opt_ids,
                        &mut opt_off,
                        Some(&mut opt_cuts),
                        Some(&mut opt_dirty),
                    )
                    .unwrap();
                chk = chk
                    .wrapping_add(opt_ids.len() as u64)
                    .wrapping_add(opt_cuts.len() as u64)
                    .wrapping_add(u64::from(f));
            }
            let opt_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let mut ref_chk = 0u64;
            let t1 = Instant::now();
            for _ in 0..iters {
                ref_ids.clear();
                ref_off.clear();
                ref_cuts.clear();
                ref_dirty.clear();
                let f = legacy_push_segment(
                    &fe,
                    &text,
                    &ordinary,
                    &ids,
                    &offsets,
                    0,
                    &mut ref_ids,
                    &mut ref_off,
                    Some(&mut ref_cuts),
                    Some(&mut ref_dirty),
                )
                .unwrap();
                ref_chk = ref_chk
                    .wrapping_add(ref_ids.len() as u64)
                    .wrapping_add(ref_cuts.len() as u64)
                    .wrapping_add(u64::from(f));
            }
            let ref_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            assert_eq!(chk, ref_chk);
            black_box((chk, ref_chk));
            println!(
                "BENCH {label}: opt_us={opt_us:.3} inline_ref_us={ref_us:.3} ratio={:.2}x chk={chk}",
                ref_us / opt_us
            );
        }

        // Multi-turn Jinja text prefix reuse benchmark (120 turns -> turn 121 delta).
        let fe_reuse = build_jinja_parity_frontend(512, false, template);
        let mut msgs = Vec::with_capacity(122);
        for t in 0..120usize {
            msgs.push(serde_json::json!({
                "role": if t % 2 == 0 { "user" } else { "assistant" },
                "content": format!("Turn {t}: {}", "context payload words ".repeat(16))
            }));
        }
        let (_, base_prefix, _) = fe_reuse
            .render_chat_with_prefix(&msgs, &Map::new(), None)
            .unwrap();
        let base_prefix = base_prefix.unwrap();
        msgs.push(serde_json::json!({
            "role": "user",
            "content": "Final turn follow-up question for prefix reuse benchmark."
        }));
        let iters = 80usize;
        let mut chk = 0u64;
        let (first_prompt, _, first_reused) = fe_reuse
            .render_chat_with_prefix(&msgs, &Map::new(), Some(&base_prefix))
            .unwrap();
        assert!(first_reused > 0, "expected real prefix reuse in benchmark");
        assert_eq!(
            first_prompt.token_ids,
            fe_reuse.render_chat(&msgs, &Map::new()).unwrap().token_ids
        );
        let t0 = Instant::now();
        for _ in 0..iters {
            let (prompt, next_prefix, reused) = fe_reuse
                .render_chat_with_prefix(&msgs, &Map::new(), Some(&base_prefix))
                .unwrap();
            chk = chk
                .wrapping_add(prompt.token_ids.len() as u64)
                .wrapping_add(reused as u64)
                .wrapping_add(u64::from(next_prefix.is_some()));
        }
        let opt_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        black_box(chk);
        println!("BENCH jinja_text_prefix_reuse_120_turns: opt_us={opt_us:.3} chk={chk}");
    }
}
