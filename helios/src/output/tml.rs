/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! TMLv0 output frames: content-kind headers with named JSON tool invocations.
//!
//! A frame is an optional role header with an optional author or tool name, one
//! content-kind token, a body, and `<|end_message|>`. Framing tokens take effect
//! only when generated as control tokens; inside a body every control token other
//! than the frame and turn ends is literal text, as tml-renderers parses it.
//! Output that TMLv0 rejects stays visible: ordinary text at a frame boundary is
//! model text, and a JSON invocation that is malformed, unregistered or names a
//! different tool than its header is shown as its payload text.

use super::{
    Event, Input, Termination,
    tagged::{OutputConfig, OutputStart},
};
use crate::Result;
use serde::Deserialize;
use serde_json::{Value, value::RawValue};
use std::collections::VecDeque;

const MAX_CONTROL_MARKER_LEN: usize = TURN_END.len();
const _: () = {
    let mut i = 0;
    while i < CONTROL_MARKERS.len() {
        assert!(CONTROL_MARKERS[i].len() <= MAX_CONTROL_MARKER_LEN);
        i += 1;
    }
};

#[inline]
const fn swar_splat(byte: u8) -> u64 {
    u64::from_ne_bytes([byte; 8])
}

#[inline]
const fn swar_has_zero_byte(x: u64) -> bool {
    (x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080) != 0
}

#[inline]
fn find_byte_swar(bytes: &[u8], needle: u8) -> Option<usize> {
    let splat = swar_splat(needle);
    let mut offset = 0usize;
    for chunk in bytes.chunks_exact(8) {
        let word = u64::from_ne_bytes(chunk.try_into().expect("8-byte chunk"));
        if swar_has_zero_byte(word ^ splat) {
            for (i, &b) in chunk.iter().enumerate() {
                if b == needle {
                    return Some(offset + i);
                }
            }
        }
        offset += 8;
    }
    for (i, &b) in bytes[offset..].iter().enumerate() {
        if b == needle {
            return Some(offset + i);
        }
    }
    None
}

#[inline]
fn find_escape_byte_swar(bytes: &[u8]) -> Option<usize> {
    const AMP_SPLAT: u64 = swar_splat(b'&');
    const LT_SPLAT: u64 = swar_splat(b'<');
    let mut offset = 0usize;
    for chunk in bytes.chunks_exact(8) {
        let word = u64::from_ne_bytes(chunk.try_into().expect("8-byte chunk"));
        if swar_has_zero_byte(word ^ AMP_SPLAT) || swar_has_zero_byte(word ^ LT_SPLAT) {
            for (i, &b) in chunk.iter().enumerate() {
                if b == b'&' || b == b'<' {
                    return Some(offset + i);
                }
            }
        }
        offset += 8;
    }
    for (i, &b) in bytes[offset..].iter().enumerate() {
        if b == b'&' || b == b'<' {
            return Some(offset + i);
        }
    }
    None
}

/// Single-pass streaming equivalent of `text.replace('&', "&amp;").replace('<', "&lt;")`.
#[inline]
fn escape_into(out: &mut String, text: &str) {
    let bytes = text.as_bytes();
    let Some(first_esc) = find_escape_byte_swar(bytes) else {
        out.push_str(text);
        return;
    };
    out.reserve(text.len() + 8);
    let mut start = 0usize;
    let mut idx = first_esc;
    loop {
        out.push_str(&text[start..idx]);
        if bytes[idx] == b'&' {
            out.push_str("&amp;");
        } else {
            out.push_str("&lt;");
        }
        start = idx + 1;
        match find_escape_byte_swar(&bytes[start..]) {
            Some(rel) => idx = start + rel,
            None => {
                out.push_str(&text[start..]);
                break;
            }
        }
    }
}

/// Exact byte length of `text.replace("&lt;", "<").replace("&amp;", "&")` without allocating.
#[inline]
fn unescaped_len(text: &str) -> usize {
    let bytes = text.as_bytes();
    let Some(mut idx) = find_byte_swar(bytes, b'&') else {
        return bytes.len();
    };
    let mut saved = 0usize;
    loop {
        let rest = &bytes[idx..];
        let next_start = if rest.starts_with(b"&lt;") {
            saved += 3;
            idx + 4
        } else if rest.starts_with(b"&amp;") {
            saved += 4;
            idx + 5
        } else {
            idx + 1
        };
        match find_byte_swar(&bytes[next_start..], b'&') {
            Some(rel) => idx = next_start + rel,
            None => break,
        }
    }
    bytes.len() - saved
}

/// Single-pass equivalent of `text.replace("&lt;", "<").replace("&amp;", "&")`.
#[inline]
fn unescape_to_string(text: &str) -> String {
    let bytes = text.as_bytes();
    let Some(mut idx) = find_byte_swar(bytes, b'&') else {
        return text.to_owned();
    };
    let mut out = String::with_capacity(text.len());
    let mut start = 0usize;
    loop {
        let rest = &bytes[idx..];
        if rest.starts_with(b"&lt;") {
            out.push_str(&text[start..idx]);
            out.push('<');
            start = idx + 4;
        } else if rest.starts_with(b"&amp;") {
            out.push_str(&text[start..idx]);
            out.push('&');
            start = idx + 5;
        } else {
            let next_search = idx + 1;
            match find_byte_swar(&bytes[next_search..], b'&') {
                Some(rel) => {
                    idx = next_search + rel;
                    continue;
                }
                None => {
                    out.push_str(&text[start..]);
                    return out;
                }
            }
        }
        match find_byte_swar(&bytes[start..], b'&') {
            Some(rel) => idx = start + rel,
            None => {
                out.push_str(&text[start..]);
                return out;
            }
        }
    }
}

#[inline]
fn match_control_marker_at(rest: &[u8]) -> Option<&'static str> {
    if rest.len() < 15 || rest[0] != b'<' || rest[1] != b'|' {
        return None;
    }
    match rest[2] {
        b'm' => {
            for marker in [MODEL, USER, SYSTEM, TOOL] {
                if rest.starts_with(marker.as_bytes()) {
                    return Some(marker);
                }
            }
            None
        }
        b'c' => {
            for marker in [
                TEXT, THINK, JSON_CALL, TEXT_CALL, TOOL_ERROR, XML, IMAGE, TURN_END,
            ] {
                if rest.starts_with(marker.as_bytes()) {
                    return Some(marker);
                }
            }
            None
        }
        b'e' => rest.starts_with(END.as_bytes()).then_some(END),
        b'b' => rest.starts_with(BEGIN.as_bytes()).then_some(BEGIN),
        _ => None,
    }
}

#[inline]
fn find_first_control_marker(bytes: &[u8]) -> Option<(usize, &'static str)> {
    let mut pos = 0usize;
    while let Some(rel) = find_byte_swar(&bytes[pos..], b'<') {
        let at = pos + rel;
        if let Some(marker) = match_control_marker_at(&bytes[at..]) {
            return Some((at, marker));
        }
        pos = at + 1;
    }
    None
}

#[inline]
fn find_first_end_marker(bytes: &[u8]) -> Option<(usize, &'static str)> {
    let mut pos = 0usize;
    while let Some(rel) = find_byte_swar(&bytes[pos..], b'<') {
        let at = pos + rel;
        let rest = &bytes[at..];
        if rest.len() >= END.len() && rest[1] == b'|' {
            if rest[2] == b'e' && rest.starts_with(END.as_bytes()) {
                return Some((at, END));
            }
            if rest[2] == b'c' && rest.starts_with(TURN_END.as_bytes()) {
                return Some((at, TURN_END));
            }
        }
        pos = at + 1;
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CallBodyMarker {
    End,
    TurnEnd,
    JsonCall,
}

#[inline]
fn find_first_call_body_marker(bytes: &[u8]) -> Option<(usize, CallBodyMarker)> {
    let mut pos = 0usize;
    while let Some(rel) = find_byte_swar(&bytes[pos..], b'<') {
        let at = pos + rel;
        let rest = &bytes[at..];
        if rest.len() >= END.len() && rest[1] == b'|' {
            if rest[2] == b'e' && rest.starts_with(END.as_bytes()) {
                return Some((at, CallBodyMarker::End));
            }
            if rest[2] == b'c' {
                if rest.starts_with(TURN_END.as_bytes()) {
                    return Some((at, CallBodyMarker::TurnEnd));
                }
                if rest.starts_with(JSON_CALL.as_bytes()) {
                    return Some((at, CallBodyMarker::JsonCall));
                }
            }
        }
        pos = at + 1;
    }
    None
}

const MODEL: &str = "<|message_model|>";
const USER: &str = "<|message_user|>";
const SYSTEM: &str = "<|message_system|>";
const TOOL: &str = "<|message_tool|>";
const TEXT: &str = "<|content_text|>";
const THINK: &str = "<|content_thinking|>";
const JSON_CALL: &str = "<|content_invoke_tool_json|>";
const TEXT_CALL: &str = "<|content_invoke_tool_text|>";
const TOOL_ERROR: &str = "<|content_tool_error|>";
const XML: &str = "<|content_xml|>";
const IMAGE: &str = "<|content_image|>";
const END: &str = "<|end_message|>";
const TURN_END: &str = "<|content_model_end_sampling|>";
const BEGIN: &str = "<|begin_of_text|>";

/// Framing markers; each must be one tokenizer token and frames output only as that token.
pub(crate) const CONTROL_MARKERS: [&str; 14] = [
    MODEL, USER, SYSTEM, TOOL, TEXT, THINK, JSON_CALL, TEXT_CALL, TOOL_ERROR, XML, IMAGE, END,
    TURN_END, BEGIN,
];

/// Returns `[<|message_model|>, <|content_text|>]` from validated single-token control markers.
pub(crate) fn text_frame_opener(control_tokens: &[(u32, String)]) -> Option<[u32; 2]> {
    let model = control_tokens
        .iter()
        .find(|(_, marker)| marker == MODEL)
        .map(|(id, _)| *id)?;
    let text = control_tokens
        .iter()
        .find(|(_, marker)| marker == TEXT)
        .map(|(id, _)| *id)?;
    Some([model, text])
}

#[derive(Clone, Copy, PartialEq)]
enum Body {
    Text,
    Thinking,
    Call,
    /// Tool errors, text invocations and other content kinds, shown as text.
    Visible,
}

fn body_kind(marker: &str) -> Option<Body> {
    match marker {
        TEXT => Some(Body::Text),
        THINK => Some(Body::Thinking),
        JSON_CALL => Some(Body::Call),
        TEXT_CALL | TOOL_ERROR | XML | IMAGE => Some(Body::Visible),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum State {
    /// Between frames.
    Frame,
    /// After a leading control token that frames nothing; text waits for a header.
    Skip,
    /// Ordinary text generated at a frame boundary, ended by the next control token.
    Unframed,
    Header { model: bool },
    Body { kind: Body, model: bool },
    Closed,
}

/// The parser start after a prompt, from the last framing control token in it.
pub(crate) fn prompt_start(prompt: &[u32], control_tokens: &[(u32, String)]) -> OutputStart {
    // Collect valid control tokens once into a stack table preserving first-match-per-ID
    // semantics so long prompts skip non-control tokens via O(1) min/max bounds.
    let mut table: [(u32, &'static str); 14] = [(0, ""); 14];
    let mut count = 0usize;
    let mut min_id = u32::MAX;
    let mut max_id = 0u32;
    let mut overflow = false;
    for (token, marker) in control_tokens {
        let Some(&canonical) = CONTROL_MARKERS.iter().find(|&&m| m == marker.as_str()) else {
            continue;
        };
        if table[..count].iter().any(|&(id, _)| id == *token) {
            continue;
        }
        if count == table.len() {
            overflow = true;
            break;
        }
        table[count] = (*token, canonical);
        count += 1;
        min_id = min_id.min(*token);
        max_id = max_id.max(*token);
    }

    let marker = if overflow {
        prompt.iter().rev().find_map(|id| {
            control_tokens
                .iter()
                .find(|(token, marker)| token == id && CONTROL_MARKERS.contains(&marker.as_str()))
                .map(|(_, marker)| marker.as_str())
        })
    } else if count == 0 {
        None
    } else {
        let entries = &table[..count];
        prompt.iter().rev().find_map(|&id| {
            if id < min_id || id > max_id {
                return None;
            }
            entries.iter().find(|&&(tok, _)| tok == id).map(|&(_, m)| m)
        })
    };
    match marker {
        Some(MODEL | USER | SYSTEM | TOOL) => OutputStart::RecipientHeader,
        Some(THINK) => OutputStart::Reasoning,
        Some(JSON_CALL) => OutputStart::ToolBody,
        Some(TEXT | TEXT_CALL | TOOL_ERROR | XML | IMAGE) => OutputStart::Content,
        _ => OutputStart::RecipientFrame,
    }
}

pub struct TmlOutput {
    state: State,
    /// Escaped generated text with framing markers inserted only for control tokens.
    buffer: String,
    /// Read cursor into `buffer` avoiding front-drain memmoves.
    buf_pos: usize,
    /// Exact unescaped byte length of `&buffer[buf_pos..]` (maintained in O(1) when `!controls_have_amp`).
    buf_unescaped_len: usize,
    /// High-water scan offset (relative to `buf_pos`) for incremental Header/Call scanning.
    scan_pos: usize,
    name: Option<String>,
    /// Pre-extracted allowed tool names from `OutputConfig::tools`.
    tool_names: Vec<String>,
    calls: usize,
    received: usize,
    spans: Vec<Option<std::ops::Range<usize>>>,
    control_tokens: Vec<(u32, String)>,
    /// Sorted `(token_id, first_index_in_control_tokens)` for O(1)-bounded / O(log K) token lookup.
    control_index: Vec<(u32, usize)>,
    ctrl_min_id: u32,
    ctrl_max_id: u32,
    /// True only if any caller-supplied control token string contains `'&'` (never true for standard TML).
    controls_have_amp: bool,
    /// Indices into `control_tokens` waiting to match in `pending_text` (zero `String` clones).
    pending_controls: VecDeque<usize>,
    pending_text: String,
    /// Read cursor into `pending_text` avoiding front-drain memmoves.
    pending_pos: usize,
}

fn partial(text: &str, marker: &str) -> usize {
    let max = marker.len().saturating_sub(1).min(text.len());
    let text_bytes = text.as_bytes();
    let marker_bytes = marker.as_bytes();
    for n in (1..=max).rev() {
        if text_bytes[text_bytes.len() - n..] == marker_bytes[..n] {
            return n;
        }
    }
    0
}

impl TmlOutput {
    pub fn new(config: OutputConfig, control_tokens: Vec<(u32, String)>) -> Self {
        let mut control_index: Vec<(u32, usize)> = control_tokens
            .iter()
            .enumerate()
            .map(|(idx, (id, _))| (*id, idx))
            .collect();
        // Sort by (token_id, original_idx) and deduplicate keeping the first entry per ID,
        // matching `control_tokens.iter().find(|(token, _)| *token == id)`.
        control_index.sort_unstable();
        control_index.dedup_by_key(|entry| entry.0);
        let (ctrl_min_id, ctrl_max_id) = match (control_index.first(), control_index.last()) {
            (Some(&(min, _)), Some(&(max, _))) => (min, max),
            _ => (u32::MAX, 0),
        };
        let controls_have_amp = control_tokens.iter().any(|(_, m)| m.as_bytes().contains(&b'&'));
        let tool_names = config
            .tools
            .iter()
            .filter_map(|tool| {
                tool.get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .collect();
        Self {
            state: match config.start {
                OutputStart::RecipientHeader => State::Header { model: true },
                OutputStart::RecipientFrame => State::Frame,
                OutputStart::Content => State::Body { kind: Body::Text, model: true },
                OutputStart::Reasoning => State::Body { kind: Body::Thinking, model: true },
                OutputStart::ToolBody => State::Body { kind: Body::Call, model: true },
            },
            buffer: String::new(),
            buf_pos: 0,
            buf_unescaped_len: 0,
            scan_pos: 0,
            name: None,
            tool_names,
            calls: 0,
            received: 0,
            spans: vec![],
            control_tokens,
            control_index,
            ctrl_min_id,
            ctrl_max_id,
            controls_have_amp,
            pending_controls: VecDeque::new(),
            pending_text: String::new(),
            pending_pos: 0,
        }
    }

    #[inline]
    fn active_buf(&self) -> &str {
        &self.buffer[self.buf_pos..]
    }

    #[inline]
    fn active_pending(&self) -> &str {
        &self.pending_text[self.pending_pos..]
    }

    #[inline]
    fn clear_buf(&mut self) {
        self.buffer.clear();
        self.buf_pos = 0;
        self.buf_unescaped_len = 0;
        self.scan_pos = 0;
    }

    #[inline]
    fn clear_pending(&mut self) {
        self.pending_text.clear();
        self.pending_pos = 0;
    }

    #[inline]
    fn consume_pending(&mut self, n: usize) {
        self.pending_pos += n;
        if self.pending_pos == self.pending_text.len() {
            self.pending_text.clear();
            self.pending_pos = 0;
        } else if self.pending_pos >= 4096 && self.pending_pos * 2 >= self.pending_text.len() {
            self.pending_text.drain(..self.pending_pos);
            self.pending_pos = 0;
        }
    }

    #[inline]
    fn push_escaped_to_buf(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        escape_into(&mut self.buffer, text);
        if !self.controls_have_amp {
            self.buf_unescaped_len += text.len();
            debug_assert_eq!(self.buf_unescaped_len, unescaped_len(self.active_buf()));
        }
    }

    #[inline]
    fn consume_buf(&mut self, n: usize, unescaped_consumed: usize) {
        self.buf_pos += n;
        self.scan_pos = 0;
        if self.buf_pos == self.buffer.len() {
            self.buffer.clear();
            self.buf_pos = 0;
            self.buf_unescaped_len = 0;
        } else {
            if !self.controls_have_amp {
                self.buf_unescaped_len -= unescaped_consumed;
            }
            if self.buf_pos >= 4096 && self.buf_pos * 2 >= self.buffer.len() {
                self.buffer.drain(..self.buf_pos);
                self.buf_pos = 0;
            }
            if !self.controls_have_amp {
                debug_assert_eq!(self.buf_unescaped_len, unescaped_len(self.active_buf()));
            }
        }
    }

    #[inline]
    fn lookup_control_token(&self, id: u32) -> Option<usize> {
        if id < self.ctrl_min_id || id > self.ctrl_max_id {
            return None;
        }
        self.control_index
            .binary_search_by_key(&id, |&(tok, _)| tok)
            .ok()
            .map(|pos| self.control_index[pos].1)
    }

    pub fn reasoning_open(&self) -> bool {
        self.state == State::Body { kind: Body::Thinking, model: true }
    }
    pub fn content_spans(&self) -> Vec<Option<std::ops::Range<usize>>> {
        self.spans.clone()
    }
    pub fn consumed_bytes(&self) -> usize {
        let buf_len = if self.controls_have_amp {
            unescaped_len(self.active_buf())
        } else {
            debug_assert_eq!(self.buf_unescaped_len, unescaped_len(self.active_buf()));
            self.buf_unescaped_len
        };
        self.received
            .saturating_sub(buf_len + self.active_pending().len())
    }

    pub fn push(&mut self, input: Input<'_>) -> Result<Vec<Event>> {
        self.spans.clear();
        let text = match input {
            Input::Token(id) => {
                if let Some(idx) = self.lookup_control_token(id) {
                    self.pending_controls.push_back(idx);
                }
                return Ok(vec![]);
            }
            Input::Text(text) => text,
        };
        self.received += text.len();

        // Steady-state zero-escape fast path: no pending control markers, no buffered
        // text, and ordinary text carries no control markers (any `<`/`&` would escape
        // and immediately unescape back to `text` verbatim).
        if self.pending_controls.is_empty() && self.active_pending().is_empty() {
            if self.active_buf().is_empty() {
                if text.is_empty() {
                    return Ok(vec![]);
                }
                match self.state {
                    State::Closed | State::Skip => return Ok(vec![]),
                    State::Body {
                        kind: kind @ (Body::Text | Body::Thinking | Body::Visible),
                        model,
                    } => {
                        if !model {
                            return Ok(vec![]);
                        }
                        return if kind == Body::Thinking {
                            Ok(vec![Event::Reasoning(text.to_owned())])
                        } else {
                            let start = self.received - text.len();
                            self.spans.push(Some(start..self.received));
                            Ok(vec![Event::Content(text.to_owned())])
                        };
                    }
                    State::Frame | State::Unframed => {
                        self.state = State::Unframed;
                        let start = self.received - text.len();
                        self.spans.push(Some(start..self.received));
                        return Ok(vec![Event::Content(text.to_owned())]);
                    }
                    State::Header { .. } | State::Body { kind: Body::Call, .. } => {}
                }
            }
            self.push_escaped_to_buf(text);
            return self.drain();
        }

        self.pending_text.push_str(text);
        while let Some(&ctrl_idx) = self.pending_controls.front() {
            let marker = self.control_tokens[ctrl_idx].1.as_str();
            let pending = &self.pending_text[self.pending_pos..];
            if let Some(at) = pending.find(marker) {
                let marker_len = marker.len();
                let pre_start = self.pending_pos;
                let pre_end = pre_start + at;
                if pre_end > pre_start {
                    escape_into(&mut self.buffer, &self.pending_text[pre_start..pre_end]);
                    if !self.controls_have_amp {
                        self.buf_unescaped_len += at;
                    }
                }
                self.buffer.push_str(self.control_tokens[ctrl_idx].1.as_str());
                if !self.controls_have_amp {
                    self.buf_unescaped_len += marker_len;
                    debug_assert_eq!(self.buf_unescaped_len, unescaped_len(self.active_buf()));
                }
                self.consume_pending(at + marker_len);
                self.pending_controls.pop_front();
            } else {
                let n = pending.len() - partial(pending, marker);
                if n > 0 {
                    let pre_start = self.pending_pos;
                    escape_into(&mut self.buffer, &self.pending_text[pre_start..pre_start + n]);
                    if !self.controls_have_amp {
                        self.buf_unescaped_len += n;
                        debug_assert_eq!(self.buf_unescaped_len, unescaped_len(self.active_buf()));
                    }
                    self.consume_pending(n);
                }
                break;
            }
        }
        if self.pending_controls.is_empty() && self.pending_pos < self.pending_text.len() {
            let rem_len = self.pending_text.len() - self.pending_pos;
            escape_into(&mut self.buffer, &self.pending_text[self.pending_pos..]);
            if !self.controls_have_amp {
                self.buf_unescaped_len += rem_len;
                debug_assert_eq!(self.buf_unescaped_len, unescaped_len(self.active_buf()));
            }
            self.clear_pending();
        }
        self.drain()
    }

    /// Takes `visible` buffered body bytes and emits them for a model frame.
    fn emit(&mut self, kind: Body, model: bool, visible: usize, events: &mut Vec<Event>) {
        if visible == 0 {
            return;
        }
        if !model {
            let unescaped = if self.controls_have_amp {
                0
            } else {
                unescaped_len(&self.buffer[self.buf_pos..self.buf_pos + visible])
            };
            self.consume_buf(visible, unescaped);
            return;
        }
        let start = self.consumed_bytes();
        let text = unescape_to_string(&self.buffer[self.buf_pos..self.buf_pos + visible]);
        let unescaped = text.len();
        self.consume_buf(visible, unescaped);
        if kind == Body::Thinking {
            events.push(Event::Reasoning(text));
        } else {
            self.spans.push(Some(start..start + text.len()));
            events.push(Event::Content(text));
        }
    }

    fn drain(&mut self) -> Result<Vec<Event>> {
        let mut events = vec![];
        loop {
            match self.state {
                State::Closed => {
                    // Generation ends at the turn end; later text has no frame.
                    self.clear_buf();
                    break;
                }
                State::Frame | State::Skip => {
                    let skipping = self.state == State::Skip;
                    let active = self.active_buf();
                    let Some((at, marker)) = find_first_control_marker(active.as_bytes()) else {
                        if !skipping && !active.is_empty() {
                            self.state = State::Unframed;
                            continue;
                        }
                        self.clear_buf();
                        break;
                    };
                    if at > 0 && !skipping {
                        self.state = State::Unframed;
                        continue;
                    }
                    let unescaped = if self.controls_have_amp {
                        0
                    } else {
                        unescaped_len(&active[..at]) + marker.len()
                    };
                    self.consume_buf(at + marker.len(), unescaped);
                    self.name = None;
                    self.state = match marker {
                        MODEL => State::Header { model: true },
                        USER | SYSTEM | TOOL => State::Header { model: false },
                        TURN_END => State::Closed,
                        // A frame end between frames closes nothing.
                        END => self.state,
                        other => body_kind(other)
                            .map_or(State::Skip, |kind| State::Body { kind, model: true }),
                    };
                }
                State::Unframed => {
                    let active = self.active_buf();
                    let end = find_first_control_marker(active.as_bytes());
                    let visible = end.map_or(active.len(), |(at, _)| at);
                    self.emit(Body::Text, true, visible, &mut events);
                    match end {
                        Some((_, END)) => {
                            self.consume_buf(END.len(), END.len());
                            self.state = State::Frame;
                        }
                        Some(_) => self.state = State::Frame,
                        None => break,
                    }
                }
                State::Header { model } => {
                    let active = self.active_buf();
                    let scan_from = self
                        .scan_pos
                        .min(active.len())
                        .saturating_sub(MAX_CONTROL_MARKER_LEN - 1);
                    let Some((rel, marker)) =
                        find_first_control_marker(&active.as_bytes()[scan_from..])
                    else {
                        if active.len() > 1 << 20 {
                            return Err("TML header exceeds the 1 MiB parser bound".into());
                        }
                        self.scan_pos = active.len();
                        break;
                    };
                    let at = scan_from + rel;
                    let name = unescape_to_string(&active[..at]);
                    let unescaped = name.len() + marker.len();
                    self.consume_buf(at + marker.len(), unescaped);
                    self.state = match marker {
                        MODEL => State::Header { model: true },
                        USER | SYSTEM | TOOL => State::Header { model: false },
                        END => State::Frame,
                        TURN_END => State::Closed,
                        other => match body_kind(other) {
                            Some(kind) => {
                                self.name = (!name.is_empty()).then_some(name);
                                State::Body { kind, model }
                            }
                            None => State::Header { model },
                        },
                    };
                }
                State::Body { kind, model } => {
                    if kind == Body::Call {
                        let active = self.active_buf();
                        if active.len() > 1 << 20 {
                            return Err("TML tool call exceeds the 1 MiB parser bound".into());
                        }
                        let scan_from = self
                            .scan_pos
                            .min(active.len())
                            .saturating_sub(MAX_CONTROL_MARKER_LEN - 1);
                        let found = find_first_call_body_marker(&active.as_bytes()[scan_from..]);
                        let (at, marker) = match found {
                            Some((_, CallBodyMarker::JsonCall)) => {
                                return Err(
                                    "TML tool call received repeated invocation marker".into(),
                                );
                            }
                            Some((rel, CallBodyMarker::End)) => (scan_from + rel, END),
                            Some((rel, CallBodyMarker::TurnEnd)) => (scan_from + rel, TURN_END),
                            None => {
                                self.scan_pos = active.len();
                                break;
                            }
                        };
                        let start = self.consumed_bytes();
                        let body = unescape_to_string(&self.buffer[self.buf_pos..self.buf_pos + at]);
                        let unescaped = body.len() + marker.len();
                        self.consume_buf(at + marker.len(), unescaped);
                        if model {
                            self.call_or_text_into(&body, start, &mut events);
                        }
                        self.state = if marker == END {
                            State::Frame
                        } else {
                            State::Closed
                        };
                    } else {
                        let active = self.active_buf();
                        let end = find_first_end_marker(active.as_bytes());
                        let visible = end.map_or(active.len(), |(at, _)| at);
                        self.emit(kind, model, visible, &mut events);
                        let Some((_, marker)) = end else { break };
                        self.consume_buf(marker.len(), marker.len());
                        self.state = if marker == END {
                            State::Frame
                        } else {
                            State::Closed
                        };
                    }
                }
            }
        }
        Ok(events)
    }

    /// A registered invocation, or its payload as visible text when TMLv0 rejects it.
    fn call_or_text_into(&mut self, body: &str, start: usize, events: &mut Vec<Event>) {
        if self.try_emit_call(body, events) {
            return;
        }
        if body.is_empty() {
            return;
        }
        self.spans.push(Some(start..start + body.len()));
        events.push(Event::Content(body.to_owned()));
    }

    fn try_emit_call(&mut self, body: &str, events: &mut Vec<Event>) -> bool {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct RawCall<'a> {
            name: String,
            #[serde(borrow)]
            args: &'a RawValue,
        }

        let Ok(parsed) = serde_json::from_str::<RawCall<'_>>(body) else {
            return false;
        };
        let args = parsed.args.get().trim();
        if !args.starts_with('{')
            || !self.tool_names.iter().any(|name| name == &parsed.name)
            || self.name.as_ref().is_some_and(|header| header != &parsed.name)
        {
            return false;
        }
        let index = self.calls;
        self.calls += 1;
        events.push(Event::ToolBegin {
            index,
            name: parsed.name,
            id: None,
        });
        events.push(Event::ToolArguments {
            index,
            text: args.to_owned(),
        });
        events.push(Event::ToolEnd { index });
        true
    }

    pub fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
        self.spans.clear();
        if matches!(cause, Termination::Cancelled | Termination::ExecutionError) {
            self.clear_buf();
            self.clear_pending();
            self.pending_controls.clear();
            return Ok(vec![]);
        }
        if self.pending_pos < self.pending_text.len() {
            let rem_len = self.pending_text.len() - self.pending_pos;
            escape_into(&mut self.buffer, &self.pending_text[self.pending_pos..]);
            if !self.controls_have_amp {
                self.buf_unescaped_len += rem_len;
                debug_assert_eq!(self.buf_unescaped_len, unescaped_len(self.active_buf()));
            }
            self.clear_pending();
        }
        self.pending_controls.clear();
        let mut events = self.drain()?;
        if let State::Body { kind: Body::Call, model: true } = self.state {
            let start = self.consumed_bytes();
            let body = unescape_to_string(self.active_buf());
            self.clear_buf();
            // A call cut off by the output limit, a stop string, or a protocol stop is never executed.
            if cause == Termination::Eos {
                self.call_or_text_into(&body, start, &mut events);
            }
        }
        // An unterminated header carries no content.
        self.clear_buf();
        self.state = State::Closed;
        Ok(events)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TmlGuardBody {
    Text,
    Thinking,
    Call,
    Unframed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TmlGuardState {
    FrameBoundary,
    ModelHeaderStart,
    ModelHeaderName,
    InBody { kind: TmlGuardBody, has_visible: bool },
    Closed,
}

/// Decision returned by [`TmlFrameGuard::check`] before a generated token is published.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum TmlGuardDecision {
    /// Token obeys the TMLv0 frame protocol and the guard DFA has advanced.
    Allow,
    /// Legal continuation set is a singleton: roll back before this token and inject `token`.
    InjectToken(u32),
    /// Legal continuation set has multiple tokens: roll back before this token and sample
    /// one token with the provided int32 vocabulary bitmask, then return to unconstrained mode.
    MaskSingleStep(Vec<i32>),
    /// Empty-frame spin or intervention cap reached: cleanly terminate generation.
    Terminate,
}

/// Lazy O(1) TMLv0 frame-protocol guard for unconstrained (`grammar.is_none()`) requests.
///
/// Keeps the common path completely unconstrained (`grammar_constrained = false`, preserving
/// two-frame pipelining and full speculative width) and intervenes only when a generated token
/// violates the TMLv0 frame grammar (e.g., an undeclared tool header when `tools=[]`, a
/// `<|content_thinking|>` frame when `effort == 0`, a repeated `<|content_invoke_tool_json|>`
/// inside a call body, or a spoofed non-model role header).
#[derive(Clone, Debug)]
pub(crate) struct TmlFrameGuard {
    model: u32,
    user: Option<u32>,
    system: Option<u32>,
    tool: Option<u32>,
    text: u32,
    think: u32,
    json_call: u32,
    end: u32,
    turn_end: u32,
    text_call: Option<u32>,
    tool_error: Option<u32>,
    xml: Option<u32>,
    image: Option<u32>,
    begin: Option<u32>,
    eos_ids: Vec<u32>,
    vocab_size: usize,
    allow_tools: bool,
    allow_thinking: bool,
    state: TmlGuardState,
    consecutive_empty_frames: u8,
    interventions: u8,
}

impl TmlFrameGuard {
    const MAX_EMPTY_FRAMES: u8 = 8;
    const MAX_INTERVENTIONS: u8 = 32;

    pub(crate) fn new(
        start: OutputStart,
        control_tokens: &[(u32, String)],
        eos_ids: &[u32],
        vocab_size: usize,
        allow_tools: bool,
        allow_thinking: bool,
    ) -> Option<Self> {
        let find = |marker: &str| {
            control_tokens
                .iter()
                .find(|(_, m)| m == marker)
                .map(|(id, _)| *id)
        };
        let state = match start {
            OutputStart::RecipientFrame => TmlGuardState::FrameBoundary,
            OutputStart::RecipientHeader => TmlGuardState::ModelHeaderStart,
            OutputStart::Content => TmlGuardState::InBody {
                kind: TmlGuardBody::Text,
                has_visible: true,
            },
            OutputStart::Reasoning => TmlGuardState::InBody {
                kind: TmlGuardBody::Thinking,
                has_visible: true,
            },
            OutputStart::ToolBody => TmlGuardState::InBody {
                kind: TmlGuardBody::Call,
                has_visible: true,
            },
        };
        Some(Self {
            model: find(MODEL)?,
            user: find(USER),
            system: find(SYSTEM),
            tool: find(TOOL),
            text: find(TEXT)?,
            think: find(THINK)?,
            json_call: find(JSON_CALL)?,
            end: find(END)?,
            turn_end: find(TURN_END)?,
            text_call: find(TEXT_CALL),
            tool_error: find(TOOL_ERROR),
            xml: find(XML),
            image: find(IMAGE),
            begin: find(BEGIN),
            eos_ids: eos_ids.to_vec(),
            vocab_size,
            allow_tools,
            allow_thinking,
            state,
            consecutive_empty_frames: 0,
            interventions: 0,
        })
    }

    #[cfg(test)]
    pub(crate) fn allows_thinking(&self) -> bool {
        self.allow_thinking
    }

    #[cfg(test)]
    pub(crate) fn allows_tools(&self) -> bool {
        self.allow_tools
    }

    fn is_eos(&self, token: u32) -> bool {
        token == self.turn_end || self.eos_ids.contains(&token)
    }

    fn is_non_model_role(&self, token: u32) -> bool {
        Some(token) == self.user || Some(token) == self.system || Some(token) == self.tool
    }

    fn is_other_visible_content(&self, token: u32) -> bool {
        Some(token) == self.text_call
            || Some(token) == self.tool_error
            || Some(token) == self.xml
            || Some(token) == self.image
    }

    fn is_any_control(&self, token: u32) -> bool {
        token == self.model
            || token == self.text
            || token == self.think
            || token == self.json_call
            || token == self.end
            || token == self.turn_end
            || self.is_non_model_role(token)
            || self.is_other_visible_content(token)
            || Some(token) == self.begin
    }

    fn enter_body(&mut self, kind: TmlGuardBody) -> TmlGuardDecision {
        self.state = TmlGuardState::InBody {
            kind,
            has_visible: false,
        };
        TmlGuardDecision::Allow
    }

    fn mask_only(&self, allowed: &[u32]) -> Vec<i32> {
        let mut mask = vec![0i32; self.vocab_size.div_ceil(32)];
        for &tok in allowed {
            let idx = tok as usize;
            if idx < self.vocab_size {
                mask[idx / 32] |= (1u32 << (idx % 32)) as i32;
            }
        }
        mask
    }

    fn mask_ban(&self, banned: &[u32]) -> Vec<i32> {
        let mut mask = vec![-1i32; self.vocab_size.div_ceil(32)];
        let rem = self.vocab_size % 32;
        if rem != 0 {
            if let Some(last) = mask.last_mut() {
                *last = ((1u32 << rem) - 1) as i32;
            }
        }
        for &tok in banned {
            let idx = tok as usize;
            if idx < self.vocab_size {
                mask[idx / 32] &= !((1u32 << (idx % 32)) as i32);
            }
        }
        mask
    }

    fn banned_controls(&self, extra: &[u32]) -> Vec<u32> {
        let mut banned = Vec::with_capacity(14 + extra.len());
        banned.extend_from_slice(extra);
        for tok in [
            self.user,
            self.system,
            self.tool,
            self.text_call,
            self.tool_error,
            self.xml,
            self.image,
            self.begin,
        ]
        .into_iter()
        .flatten()
        {
            banned.push(tok);
        }
        banned
    }

    fn intervene(&mut self, decision: impl FnOnce(&Self) -> TmlGuardDecision) -> TmlGuardDecision {
        self.interventions = self.interventions.saturating_add(1);
        if self.interventions > Self::MAX_INTERVENTIONS {
            self.state = TmlGuardState::Closed;
            TmlGuardDecision::Terminate
        } else {
            decision(self)
        }
    }

    fn record_empty_frame(&mut self, next: TmlGuardState) -> TmlGuardDecision {
        self.consecutive_empty_frames = self.consecutive_empty_frames.saturating_add(1);
        if self.consecutive_empty_frames >= Self::MAX_EMPTY_FRAMES {
            self.state = TmlGuardState::Closed;
            TmlGuardDecision::Terminate
        } else {
            self.state = next;
            TmlGuardDecision::Allow
        }
    }

    fn no_tool_header_recovery(&mut self) -> TmlGuardDecision {
        if self.allow_thinking {
            self.intervene(|g| TmlGuardDecision::MaskSingleStep(g.mask_only(&[g.text, g.think])))
        } else {
            self.intervene(|g| TmlGuardDecision::InjectToken(g.text))
        }
    }

    /// Advances the DFA for a token injected by the runtime (e.g., `InjectToken` or `reasoning_cut`).
    pub(crate) fn advance_injected(&mut self, token: u32) {
        let _ = self.step(token, false);
    }

    /// Evaluates a candidate generated token before publication.
    ///
    /// On [`TmlGuardDecision::Allow`], the DFA has already transitioned.
    /// On [`TmlGuardDecision::InjectToken`] or [`TmlGuardDecision::MaskSingleStep`],
    /// the DFA state stays at the pre-token position so the caller can roll back
    /// and either inject the token (calling [`Self::advance_injected`]) or sample
    /// one masked token and pass it back through [`Self::check`].
    pub(crate) fn check(&mut self, token: u32) -> TmlGuardDecision {
        self.step(token, true)
    }

    fn step(&mut self, token: u32, enforce: bool) -> TmlGuardDecision {
        if self.is_eos(token) {
            self.state = TmlGuardState::Closed;
            return TmlGuardDecision::Allow;
        }
        match self.state {
            TmlGuardState::Closed => TmlGuardDecision::Allow,
            TmlGuardState::FrameBoundary => {
                if token == self.model {
                    self.state = TmlGuardState::ModelHeaderStart;
                    TmlGuardDecision::Allow
                } else if token == self.text || self.is_other_visible_content(token) {
                    self.enter_body(TmlGuardBody::Text)
                } else if token == self.think {
                    if !enforce || self.allow_thinking {
                        self.enter_body(TmlGuardBody::Thinking)
                    } else if !self.allow_tools {
                        self.intervene(|g| TmlGuardDecision::InjectToken(g.text))
                    } else {
                        self.intervene(|g| {
                            let banned = g.banned_controls(&[g.think]);
                            TmlGuardDecision::MaskSingleStep(g.mask_ban(&banned))
                        })
                    }
                } else if token == self.json_call {
                    if !enforce || self.allow_tools {
                        self.enter_body(TmlGuardBody::Call)
                    } else {
                        self.no_tool_header_recovery()
                    }
                } else if token == self.end {
                    if enforce {
                        self.record_empty_frame(TmlGuardState::FrameBoundary)
                    } else {
                        TmlGuardDecision::Allow
                    }
                } else if self.is_non_model_role(token) {
                    if enforce {
                        self.intervene(|g| {
                            TmlGuardDecision::MaskSingleStep(g.mask_only(&[g.model, g.turn_end]))
                        })
                    } else {
                        TmlGuardDecision::Allow
                    }
                } else if Some(token) == self.begin {
                    TmlGuardDecision::Allow
                } else {
                    self.consecutive_empty_frames = 0;
                    self.state = TmlGuardState::InBody {
                        kind: TmlGuardBody::Unframed,
                        has_visible: true,
                    };
                    TmlGuardDecision::Allow
                }
            }
            TmlGuardState::ModelHeaderStart => {
                if token == self.text || self.is_other_visible_content(token) {
                    self.enter_body(TmlGuardBody::Text)
                } else if Some(token) == self.begin {
                    TmlGuardDecision::Allow
                } else if token == self.think {
                    if !enforce || self.allow_thinking {
                        self.enter_body(TmlGuardBody::Thinking)
                    } else if !self.allow_tools {
                        self.intervene(|g| TmlGuardDecision::InjectToken(g.text))
                    } else {
                        self.intervene(|g| {
                            let banned = g.banned_controls(&[
                                g.think,
                                g.model,
                                g.end,
                                g.turn_end,
                                g.json_call,
                            ]);
                            TmlGuardDecision::MaskSingleStep(g.mask_ban(&banned))
                        })
                    }
                } else if token == self.json_call {
                    if !enforce || self.allow_tools {
                        self.enter_body(TmlGuardBody::Call)
                    } else {
                        self.no_tool_header_recovery()
                    }
                } else if token == self.end {
                    if enforce {
                        self.record_empty_frame(TmlGuardState::FrameBoundary)
                    } else {
                        self.state = TmlGuardState::FrameBoundary;
                        TmlGuardDecision::Allow
                    }
                } else if !enforce {
                    if token == self.model {
                        self.state = TmlGuardState::ModelHeaderStart;
                    } else if !self.is_non_model_role(token) {
                        self.state = TmlGuardState::ModelHeaderName;
                    }
                    TmlGuardDecision::Allow
                } else if !self.allow_tools {
                    // Undeclared tool/recipient name or invalid control token when no tools exist.
                    self.no_tool_header_recovery()
                } else if self.is_non_model_role(token) || token == self.model {
                    self.intervene(|g| {
                        let mut extra = vec![g.model, g.end, g.turn_end];
                        if !g.allow_thinking {
                            extra.push(g.think);
                        }
                        let banned = g.banned_controls(&extra);
                        TmlGuardDecision::MaskSingleStep(g.mask_ban(&banned))
                    })
                } else {
                    self.state = TmlGuardState::ModelHeaderName;
                    TmlGuardDecision::Allow
                }
            }
            TmlGuardState::ModelHeaderName => {
                if token == self.json_call {
                    self.enter_body(TmlGuardBody::Call)
                } else if token == self.text || self.is_other_visible_content(token) {
                    self.enter_body(TmlGuardBody::Text)
                } else if token == self.think {
                    if !enforce || self.allow_thinking {
                        self.enter_body(TmlGuardBody::Thinking)
                    } else {
                        self.intervene(|g| {
                            TmlGuardDecision::MaskSingleStep(g.mask_only(&[g.text, g.json_call]))
                        })
                    }
                } else if token == self.end {
                    if enforce {
                        self.record_empty_frame(TmlGuardState::FrameBoundary)
                    } else {
                        self.state = TmlGuardState::FrameBoundary;
                        TmlGuardDecision::Allow
                    }
                } else if token == self.model {
                    if enforce {
                        self.record_empty_frame(TmlGuardState::ModelHeaderStart)
                    } else {
                        self.state = TmlGuardState::ModelHeaderStart;
                        TmlGuardDecision::Allow
                    }
                } else if enforce && (self.is_non_model_role(token) || Some(token) == self.begin) {
                    self.intervene(|g| {
                        TmlGuardDecision::MaskSingleStep(
                            g.mask_only(&[g.json_call, g.text, g.end]),
                        )
                    })
                } else {
                    TmlGuardDecision::Allow
                }
            }
            TmlGuardState::InBody { kind, has_visible } => {
                if token == self.end {
                    if has_visible || !enforce {
                        if has_visible {
                            self.consecutive_empty_frames = 0;
                        }
                        self.state = TmlGuardState::FrameBoundary;
                        TmlGuardDecision::Allow
                    } else {
                        self.record_empty_frame(TmlGuardState::FrameBoundary)
                    }
                } else if enforce && kind == TmlGuardBody::Call && token == self.json_call {
                    self.intervene(|g| {
                        let banned = g.banned_controls(&[g.json_call, g.model, g.text, g.think]);
                        TmlGuardDecision::MaskSingleStep(g.mask_ban(&banned))
                    })
                } else if kind == TmlGuardBody::Unframed && self.is_any_control(token) {
                    let saved = self.state;
                    self.state = TmlGuardState::FrameBoundary;
                    let decision = self.step(token, enforce);
                    if matches!(
                        decision,
                        TmlGuardDecision::InjectToken(_) | TmlGuardDecision::MaskSingleStep(_)
                    ) {
                        self.state = saved;
                    }
                    decision
                } else {
                    self.state = TmlGuardState::InBody {
                        kind,
                        has_visible: true,
                    };
                    TmlGuardDecision::Allow
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn test_controls() -> Vec<(u32, String)> {
        CONTROL_MARKERS
            .iter()
            .enumerate()
            .map(|(i, s)| (i as u32 + 1, (*s).to_owned()))
            .collect()
    }

    fn ctrl_id(controls: &[(u32, String)], marker: &str) -> u32 {
        controls.iter().find(|(_, m)| m == marker).unwrap().0
    }

    fn parser(start: OutputStart) -> TmlOutput {
        TmlOutput::new(
            OutputConfig {
                structured: false,
                start,
                tools: vec![json!({"type":"function","function":{"name":"lookup"}})],
            },
            test_controls(),
        )
    }

    fn feed(p: &mut TmlOutput, marker: &str, fragmented: bool) -> Result<Vec<Event>> {
        let id = p
            .control_tokens
            .iter()
            .find(|(_, m)| m == marker)
            .unwrap()
            .0;
        let mut events = p.push(Input::Token(id))?;
        if fragmented {
            for c in marker.chars() {
                events.extend(p.push(Input::Text(&c.to_string()))?);
            }
        } else {
            events.extend(p.push(Input::Text(marker))?);
        }
        Ok(events)
    }

    type Parsed = (String, String, Vec<(String, String)>);

    /// Feeds framing markers as control tokens and other pieces as ordinary text.
    fn run(start: OutputStart, pieces: &[&str], cause: Termination) -> Parsed {
        let mut p = parser(start);
        let mut events = vec![];
        for piece in pieces {
            if CONTROL_MARKERS.contains(piece) {
                events.extend(feed(&mut p, piece, true).unwrap());
            } else {
                events.extend(p.push(Input::Text(piece)).unwrap());
            }
        }
        events.extend(p.finish(cause).unwrap());
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), vec![]);
        for event in events {
            match event {
                Event::Reasoning(text) => reasoning.push_str(&text),
                Event::Content(text) => content.push_str(&text),
                Event::ToolBegin { name, .. } => calls.push((name, String::new())),
                Event::ToolArguments { text, .. } => calls.last_mut().unwrap().1.push_str(&text),
                _ => {}
            }
        }
        (reasoning, content, calls)
    }

    #[test]
    fn content_headers_stream_reasoning_content_and_parallel_tools() {
        for fragmented in [false, true] {
            let mut p = parser(OutputStart::RecipientHeader);
            assert!(feed(&mut p, THINK, fragmented).unwrap().is_empty());
            assert!(p.reasoning_open());
            assert_eq!(
                p.push(Input::Text("Plan 世界")).unwrap(),
                vec![Event::Reasoning("Plan 世界".into())]
            );
            feed(&mut p, END, fragmented).unwrap();
            for index in 0..2 {
                feed(&mut p, MODEL, fragmented).unwrap();
                p.push(Input::Text("lookup")).unwrap();
                feed(&mut p, JSON_CALL, fragmented).unwrap();
                p.push(Input::Text(
                    r#"{"name":"lookup","args":{"q":"世界 <|end_message|>","n":3}}"#,
                ))
                .unwrap();
                assert_eq!(
                    feed(&mut p, END, fragmented).unwrap(),
                    vec![
                        Event::ToolBegin {
                            index,
                            name: "lookup".into(),
                            id: None
                        },
                        Event::ToolArguments {
                            index,
                            text: r#"{"q":"世界 <|end_message|>","n":3}"#.into()
                        },
                        Event::ToolEnd { index },
                    ]
                );
            }
            feed(&mut p, MODEL, fragmented).unwrap();
            feed(&mut p, TEXT, fragmented).unwrap();
            let before = p.received;
            assert_eq!(
                p.push(Input::Text("Answer & café")).unwrap(),
                vec![Event::Content("Answer & café".into())]
            );
            assert_eq!(
                p.content_spans(),
                vec![Some(before..before + "Answer & café".len())]
            );
            feed(&mut p, END, fragmented).unwrap();
            assert!(p.finish(Termination::Eos).unwrap().is_empty());
        }
    }

    #[test]
    fn ordinary_delimiter_spellings_remain_content() {
        let mut p = parser(OutputStart::Content);
        let text = "literal <|end_message|><|message_model|><|content_thinking|> &lt;|";
        let mut result = String::new();
        for c in text.chars() {
            for event in p.push(Input::Text(&c.to_string())).unwrap() {
                let Event::Content(value) = event else {
                    panic!("ordinary text changed framing")
                };
                result.push_str(&value);
            }
        }
        assert_eq!(result, text);
        assert!(p.finish(Termination::OutputLimit).unwrap().is_empty());
    }

    #[test]
    fn frames_without_headers_and_frames_of_other_authors() {
        let frame = OutputStart::RecipientFrame;
        let call = r#"{"name":"lookup","args":{}}"#;
        assert_eq!(
            run(frame, &[THINK, "t", END, TEXT, "a", END, JSON_CALL, call, END], Termination::Eos),
            ("t".into(), "a".into(), vec![("lookup".into(), "{}".into())])
        );
        assert_eq!(
            run(frame, &[USER, TEXT, "echo", END, MODEL, "bob", TEXT, "hi", END, TOOL, "lookup", TEXT, "x", END],
                Termination::Eos),
            (String::new(), "hi".into(), vec![])
        );
        let skipped = [BEGIN, "noise", END, "echo", MODEL, TEXT, "x", END];
        assert_eq!(run(frame, &skipped, Termination::Eos).1, "x");
        assert_eq!(run(frame, &["plain", END, MODEL, TEXT, " more", END], Termination::Eos).1, "plain more");
        assert_eq!(
            run(frame, &["plain", MODEL, THINK, "t", END], Termination::Eos),
            ("t".into(), "plain".into(), vec![])
        );
        let visible = [MODEL, TOOL_ERROR, "bad", END, MODEL, "lookup", TEXT_CALL, "raw", END, MODEL, TEXT, "a",
                       MODEL, "b", END];
        assert_eq!(run(frame, &visible, Termination::Eos).1, "badrawa<|message_model|>b");
    }

    #[test]
    fn rejected_invocations_surface_as_text_and_open_calls_complete_only_at_eos() {
        let frame = OutputStart::RecipientFrame;
        for body in [
            r#"{"name":"other","args":{}}"#,
            r#"{"name":"lookup","args":[]}"#,
            r#"{"name":"lookup","args":{},"extra":1}"#,
            r#"{"name":7,"args":{}}"#,
            "incomplete",
        ] {
            assert_eq!(run(frame, &[MODEL, JSON_CALL, body, END], Termination::Eos).1, body);
            assert_eq!(run(OutputStart::ToolBody, &[body], Termination::Eos).1, body);
        }
        assert_eq!(
            run(frame, &[MODEL, "other", JSON_CALL, r#"{"name":"lookup","args":{}}"#, END], Termination::Eos).1,
            r#"{"name":"lookup","args":{}}"#
        );
        let open = [MODEL, "lookup", JSON_CALL, r#"{"name":"lookup","args":{"ok":true}}"#];
        assert_eq!(run(frame, &open, Termination::Eos).2, vec![("lookup".into(), r#"{"ok":true}"#.into())]);
        for cause in [Termination::OutputLimit, Termination::UserStop, Termination::Cancelled, Termination::ExecutionError] {
            assert_eq!(run(frame, &open, cause), Parsed::default());
        }
        assert_eq!(run(frame, &[MODEL, "lookup"], Termination::Eos), Parsed::default());
    }

    #[test]
    fn prompt_tail_selects_the_parser_start() {
        let controls = test_controls();
        let id = |marker: &str| ctrl_id(&controls, marker);
        for (tail, start) in [
            (vec![id(TEXT), 100, id(END)], OutputStart::RecipientFrame),
            (vec![id(END), id(TURN_END)], OutputStart::RecipientFrame),
            (vec![id(MODEL)], OutputStart::RecipientHeader),
            (vec![id(MODEL), id(TEXT), 100, 101], OutputStart::Content),
            (vec![id(MODEL), id(THINK), 100], OutputStart::Reasoning),
            (vec![id(MODEL), 100, id(JSON_CALL)], OutputStart::ToolBody),
            (vec![100], OutputStart::RecipientFrame),
        ] {
            assert_eq!(prompt_start(&tail, &controls), start);
        }
    }

    #[test]
    fn header_buffer_enforces_one_mib_bound() {
        let mut p = parser(OutputStart::RecipientHeader);
        let oversized = "x".repeat((1 << 20) + 1);
        let error = p
            .push(Input::Text(&oversized))
            .err()
            .expect("oversized TML header must fail");
        assert!(error.to_string().contains("1 MiB"), "{error}");
    }

    #[test]
    fn call_preserves_raw_json_arguments_including_arbitrary_precision_integers() {
        let big = "123456789012345678901234567890";
        let args = format!(r#"{{"z":{big},"a":-999999999999999999999999999999,"nested":{{"id":{big}}}}}"#);
        let payload = format!(r#"{{"args":{args},"name":"lookup"}}"#);
        let parsed = run(
            OutputStart::RecipientFrame,
            &[MODEL, "lookup", JSON_CALL, &payload, END],
            Termination::Eos,
        );
        assert_eq!(parsed.2, vec![("lookup".into(), args)]);

        let duplicate = r#"{"name":"lookup","name":"lookup","args":{}}"#;
        assert_eq!(
            run(
                OutputStart::RecipientFrame,
                &[MODEL, "lookup", JSON_CALL, duplicate, END],
                Termination::Eos,
            )
            .1,
            duplicate
        );
    }

    #[test]
    fn repeated_invocation_marker_in_call_body_fails_immediately() {
        let mut p = parser(OutputStart::RecipientFrame);
        feed(&mut p, MODEL, false).unwrap();
        p.push(Input::Text("Bash")).unwrap();
        feed(&mut p, JSON_CALL, false).unwrap();
        let error = feed(&mut p, JSON_CALL, false)
            .err()
            .expect("second JSON_CALL control token inside Body::Call must fail immediately");
        assert!(error.to_string().contains("repeated invocation marker"), "{error}");

        // Coalesced JSON_CALL + END in a single Input::Text chunk must also fail immediately.
        let mut coalesced = parser(OutputStart::RecipientFrame);
        feed(&mut coalesced, MODEL, false).unwrap();
        coalesced.push(Input::Text("Bash")).unwrap();
        feed(&mut coalesced, JSON_CALL, false).unwrap();
        let controls = test_controls();
        coalesced.push(Input::Token(ctrl_id(&controls, JSON_CALL))).unwrap();
        coalesced.push(Input::Token(ctrl_id(&controls, END))).unwrap();
        let coalesced_err = coalesced
            .push(Input::Text(&format!("prefix 世界 {JSON_CALL}{END}")))
            .err()
            .expect("coalesced repeated JSON_CALL + END in one chunk must fail");
        assert!(
            coalesced_err.to_string().contains("repeated invocation marker"),
            "{coalesced_err}"
        );

        // Literal marker text inside a JSON string argument remains escaped and valid.
        let mut ok = parser(OutputStart::RecipientFrame);
        feed(&mut ok, MODEL, false).unwrap();
        ok.push(Input::Text("lookup")).unwrap();
        feed(&mut ok, JSON_CALL, false).unwrap();
        ok.push(Input::Text("{\"name\":\"lookup\",\"args\":{\"raw\":\"世界 "))
            .unwrap();
        ok.push(Input::Text("<|content_invoke_tool_json|>\"}}"))
            .unwrap();
        let events = feed(&mut ok, END, false).unwrap();
        assert!(matches!(events.first(), Some(Event::ToolBegin { name, .. }) if name == "lookup"));
    }

    fn mask_allows(mask: &[i32], token: u32) -> bool {
        let idx = token as usize;
        ((mask[idx / 32] as u32) >> (idx % 32)) & 1 == 1
    }

    #[test]
    fn frame_guard_catches_bash_header_when_no_tools_and_injects_text() {
        let controls = test_controls();
        let id = |m| ctrl_id(&controls, m);
        let vocab = 128;
        let mut guard = TmlFrameGuard::new(
            OutputStart::RecipientFrame,
            &controls,
            &[id(TURN_END)],
            vocab,
            false,
            false,
        )
        .unwrap();

        assert_eq!(guard.check(id(MODEL)), TmlGuardDecision::Allow);
        // Attempted thinking on frame 1 when effort=0 -> exact singleton InjectToken(TEXT).
        assert_eq!(guard.check(id(THINK)), TmlGuardDecision::InjectToken(id(TEXT)));
        guard.advance_injected(id(TEXT));
        // Normal text preface + END + MODEL.
        assert_eq!(guard.check(50), TmlGuardDecision::Allow);
        assert_eq!(guard.check(51), TmlGuardDecision::Allow);
        assert_eq!(guard.check(id(END)), TmlGuardDecision::Allow);
        assert_eq!(guard.check(id(MODEL)), TmlGuardDecision::Allow);
        // Hallucinated 'Bash' token (id 99) -> caught immediately before JSON_CALL!
        assert_eq!(guard.check(99), TmlGuardDecision::InjectToken(id(TEXT)));
        guard.advance_injected(id(TEXT));
        assert_eq!(guard.check(52), TmlGuardDecision::Allow);
        assert_eq!(guard.check(id(END)), TmlGuardDecision::Allow);
        assert_eq!(guard.check(id(TURN_END)), TmlGuardDecision::Allow);
    }

    #[test]
    fn frame_guard_masks_text_or_think_when_no_tools_and_thinking_allowed() {
        let controls = test_controls();
        let id = |m| ctrl_id(&controls, m);
        let mut guard = TmlFrameGuard::new(
            OutputStart::RecipientFrame,
            &controls,
            &[id(TURN_END)],
            100,
            false,
            true,
        )
        .unwrap();

        assert_eq!(guard.check(id(MODEL)), TmlGuardDecision::Allow);
        match guard.check(77) {
            TmlGuardDecision::MaskSingleStep(mask) => {
                assert_eq!(mask.len(), 100usize.div_ceil(32));
                assert!(mask_allows(&mask, id(TEXT)));
                assert!(mask_allows(&mask, id(THINK)));
                assert!(!mask_allows(&mask, 77));
                assert!(!mask_allows(&mask, id(JSON_CALL)));
            }
            other => panic!("expected MaskSingleStep, got {other:?}"),
        }
        // Masked GPU step returns TEXT; DFA advances cleanly.
        assert_eq!(guard.check(id(TEXT)), TmlGuardDecision::Allow);
        assert_eq!(guard.check(60), TmlGuardDecision::Allow);
    }

    #[test]
    fn frame_guard_bans_thinking_and_repeated_invoke_when_tools_allowed() {
        let controls = test_controls();
        let id = |m| ctrl_id(&controls, m);
        let vocab = 100;
        let mut guard = TmlFrameGuard::new(
            OutputStart::RecipientFrame,
            &controls,
            &[id(TURN_END)],
            vocab,
            true,
            false,
        )
        .unwrap();

        assert_eq!(guard.check(id(MODEL)), TmlGuardDecision::Allow);
        // THINK forbidden even with tools enabled; TEXT and ordinary tool-name tokens stay allowed.
        match guard.check(id(THINK)) {
            TmlGuardDecision::MaskSingleStep(mask) => {
                assert!(!mask_allows(&mask, id(THINK)));
                assert!(!mask_allows(&mask, id(JSON_CALL)));
                assert!(mask_allows(&mask, id(TEXT)));
                assert!(mask_allows(&mask, 77)); // tool name token
                // Padding bits above vocab_size must be zero.
                let pad_bits = (mask[3] as u32) >> (vocab % 32);
                assert_eq!(pad_bits, 0);
            }
            other => panic!("expected MaskSingleStep, got {other:?}"),
        }
        // Tool name + JSON_CALL allowed.
        assert_eq!(guard.check(77), TmlGuardDecision::Allow);
        assert_eq!(guard.check(id(JSON_CALL)), TmlGuardDecision::Allow);
        // Second JSON_CALL inside Body::Call is caught and banned while '{' (token 88) stays allowed.
        match guard.check(id(JSON_CALL)) {
            TmlGuardDecision::MaskSingleStep(mask) => {
                assert!(!mask_allows(&mask, id(JSON_CALL)));
                assert!(mask_allows(&mask, 88));
                assert!(mask_allows(&mask, id(END)));
            }
            other => panic!("expected MaskSingleStep, got {other:?}"),
        }
        assert_eq!(guard.check(88), TmlGuardDecision::Allow);
        assert_eq!(guard.check(id(END)), TmlGuardDecision::Allow);
    }

    #[test]
    fn frame_guard_caps_empty_frame_spin_and_blocks_role_spoofing() {
        let controls = test_controls();
        let id = |m| ctrl_id(&controls, m);
        let mut guard = TmlFrameGuard::new(
            OutputStart::RecipientFrame,
            &controls,
            &[id(TURN_END)],
            100,
            false,
            false,
        )
        .unwrap();

        match guard.check(id(USER)) {
            TmlGuardDecision::MaskSingleStep(mask) => {
                assert!(mask_allows(&mask, id(MODEL)));
                assert!(mask_allows(&mask, id(TURN_END)));
                assert!(!mask_allows(&mask, id(USER)));
            }
            other => panic!("expected MaskSingleStep for USER role spoof, got {other:?}"),
        }

        for i in 0..TmlFrameGuard::MAX_EMPTY_FRAMES {
            assert_eq!(guard.check(id(MODEL)), TmlGuardDecision::Allow);
            assert_eq!(guard.check(id(TEXT)), TmlGuardDecision::Allow);
            let decision = guard.check(id(END));
            if i + 1 < TmlFrameGuard::MAX_EMPTY_FRAMES {
                assert_eq!(decision, TmlGuardDecision::Allow);
            } else {
                assert_eq!(decision, TmlGuardDecision::Terminate);
            }
        }
        assert_eq!(guard.state, TmlGuardState::Closed);
        assert_eq!(guard.check(id(USER)), TmlGuardDecision::Allow);
    }

    #[test]
    fn frame_guard_matches_tml_output_for_all_states_and_control_markers() {
        let controls = test_controls();
        let id = |m| ctrl_id(&controls, m);

        // Regression test: when allow_tools == false, ModelHeaderStart must still allow
        // other visible content markers (XML/IMAGE/TEXT_CALL/TOOL_ERROR) and BEGIN no-op,
        // matching TmlOutput::drain, while still catching undeclared tool names and JSON_CALL.
        for allow_thinking in [false, true] {
            for marker in [TEXT, TEXT_CALL, TOOL_ERROR, XML, IMAGE] {
                let mut guard = TmlFrameGuard::new(
                    OutputStart::RecipientHeader,
                    &controls,
                    &[id(TURN_END)],
                    128,
                    false,
                    allow_thinking,
                )
                .unwrap();
                assert_eq!(
                    guard.check(id(marker)),
                    TmlGuardDecision::Allow,
                    "ModelHeaderStart must allow {marker} when allow_tools=false"
                );
                assert_eq!(
                    guard.state,
                    TmlGuardState::InBody { kind: TmlGuardBody::Text, has_visible: false }
                );
                // Verify TmlOutput accepts the same sequence as visible content.
                assert_eq!(
                    run(OutputStart::RecipientHeader, &[marker, "ok", END], Termination::Eos).1,
                    "ok"
                );
            }

            let mut begin_guard = TmlFrameGuard::new(
                OutputStart::RecipientHeader,
                &controls,
                &[id(TURN_END)],
                128,
                false,
                allow_thinking,
            )
            .unwrap();
            assert_eq!(begin_guard.check(id(BEGIN)), TmlGuardDecision::Allow);
            assert_eq!(begin_guard.state, TmlGuardState::ModelHeaderStart);
            assert_eq!(
                run(OutputStart::RecipientHeader, &[BEGIN, TEXT, "ok", END], Termination::Eos).1,
                "ok"
            );
        }

        // Cross-check every guard state x control marker: any marker allowed by TmlFrameGuard
        // must also be accepted without error by TmlOutput from the matching parser state.
        let states: &[(OutputStart, &[&str])] = &[
            (OutputStart::RecipientFrame, &[]),
            (OutputStart::RecipientHeader, &[]),
            (OutputStart::RecipientHeader, &["lookup"]),
            (OutputStart::Content, &[]),
            (OutputStart::Reasoning, &[]),
            (OutputStart::ToolBody, &[]),
        ];
        for &(start, prefix) in states {
            for marker in CONTROL_MARKERS {
                let mut guard = TmlFrameGuard::new(
                    start,
                    &controls,
                    &[id(TURN_END)],
                    128,
                    true,
                    true,
                )
                .unwrap();
                let mut out = parser(start);
                for piece in prefix {
                    assert_eq!(guard.check(77), TmlGuardDecision::Allow);
                    out.push(Input::Text(piece)).unwrap();
                }
                if guard.check(id(marker)) == TmlGuardDecision::Allow {
                    feed(&mut out, marker, false).unwrap_or_else(|e| {
                        panic!("TmlOutput rejected guard-allowed {marker} from {start:?}/{prefix:?}: {e}")
                    });
                }
            }
        }
    }

    #[test]
    fn frame_guard_edge_cases_continue_body_unframed_rollback_and_long_headers() {
        let controls = test_controls();
        let id = |m| ctrl_id(&controls, m);

        // Continue-final-message starts with has_visible=true, so an immediate END is not empty.
        for start in [OutputStart::Content, OutputStart::Reasoning, OutputStart::ToolBody] {
            let mut guard =
                TmlFrameGuard::new(start, &controls, &[id(TURN_END)], 128, false, false).unwrap();
            assert_eq!(guard.check(id(END)), TmlGuardDecision::Allow);
            assert_eq!(guard.consecutive_empty_frames, 0);
        }

        // Unframed body rollback must preserve InBody::Unframed when an intervening control fails.
        let mut unframed = TmlFrameGuard::new(
            OutputStart::RecipientFrame,
            &controls,
            &[id(TURN_END)],
            128,
            false,
            false,
        )
        .unwrap();
        assert_eq!(unframed.check(50), TmlGuardDecision::Allow);
        let saved = unframed.state;
        assert_eq!(
            saved,
            TmlGuardState::InBody { kind: TmlGuardBody::Unframed, has_visible: true }
        );
        assert_eq!(
            unframed.check(id(THINK)),
            TmlGuardDecision::InjectToken(id(TEXT))
        );
        assert_eq!(unframed.state, saved);

        // Long model header (> 64 tokens) remains legal when allow_tools == true.
        let mut long_hdr = TmlFrameGuard::new(
            OutputStart::RecipientHeader,
            &controls,
            &[id(TURN_END)],
            128,
            true,
            true,
        )
        .unwrap();
        for _ in 0..80 {
            assert_eq!(long_hdr.check(77), TmlGuardDecision::Allow);
        }
        assert_eq!(long_hdr.check(id(JSON_CALL)), TmlGuardDecision::Allow);

        // Exceeding MAX_INTERVENTIONS transitions directly to Closed.
        let mut capped = TmlFrameGuard::new(
            OutputStart::RecipientHeader,
            &controls,
            &[id(TURN_END)],
            128,
            false,
            false,
        )
        .unwrap();
        for _ in 0..TmlFrameGuard::MAX_INTERVENTIONS {
            assert_eq!(capped.check(99), TmlGuardDecision::InjectToken(id(TEXT)));
        }
        assert_eq!(capped.check(99), TmlGuardDecision::Terminate);
        assert_eq!(capped.state, TmlGuardState::Closed);
    }

    #[test]
    fn tml_output_protocol_stop_drops_unclosed_call_without_executing_or_leaking() {
        // First emit a completed tool call, then open a second call that never closes
        // before a guard ProtocolStop arrives: only the prior closed call executes.
        let (reasoning, content, calls) = run(
            OutputStart::RecipientFrame,
            &[
                MODEL,
                "lookup",
                JSON_CALL,
                r#"{"name":"lookup","args":{"q":"a"}}"#,
                END,
                MODEL,
                "lookup",
                JSON_CALL,
                r#"{"name":"lookup","args":{"q":"b"}}"#,
            ],
            Termination::ProtocolStop,
        );
        assert!(reasoning.is_empty());
        assert!(content.is_empty(), "unclosed call must not leak as content: {content:?}");
        assert_eq!(calls.len(), 1, "only the prior closed call may execute: {calls:?}");
        assert_eq!(calls[0].0, "lookup");

        // Truncated JSON inside an unclosed call is also dropped rather than leaked.
        let (reasoning2, content2, calls2) = run(
            OutputStart::RecipientFrame,
            &[MODEL, "lookup", JSON_CALL, r#"{"name":"lookup","args":{"q":"#],
            Termination::ProtocolStop,
        );
        assert!(reasoning2.is_empty());
        assert!(content2.is_empty(), "truncated unclosed call must not leak: {content2:?}");
        assert!(calls2.is_empty(), "truncated unclosed call must not execute: {calls2:?}");
    }

    /// Verbatim pre-change reference `TmlOutput` for randomized differential parity.
    struct LegacyTmlOutput {
        state: State,
        buffer: String,
        name: Option<String>,
        tools: Vec<Value>,
        calls: usize,
        received: usize,
        spans: Vec<Option<std::ops::Range<usize>>>,
        control_tokens: Vec<(u32, String)>,
        pending_controls: VecDeque<String>,
        pending_text: String,
        call_scan_pos: usize,
    }

    impl LegacyTmlOutput {
        fn escape(text: &str) -> String {
            text.replace('&', "&amp;").replace('<', "&lt;")
        }
        fn unescape(text: &str) -> String {
            text.replace("&lt;", "<").replace("&amp;", "&")
        }
        fn partial(text: &str, marker: &str) -> usize {
            (1..marker.len())
                .rev()
                .find(|&n| text.ends_with(&marker[..n]))
                .unwrap_or(0)
        }
        fn first(buffer: &str, markers: &[&'static str]) -> Option<(usize, &'static str)> {
            markers
                .iter()
                .filter_map(|&marker| buffer.find(marker).map(|at| (at, marker)))
                .min_by_key(|(at, _)| *at)
        }
        fn new(config: OutputConfig, control_tokens: Vec<(u32, String)>) -> Self {
            Self {
                state: match config.start {
                    OutputStart::RecipientHeader => State::Header { model: true },
                    OutputStart::RecipientFrame => State::Frame,
                    OutputStart::Content => State::Body { kind: Body::Text, model: true },
                    OutputStart::Reasoning => State::Body { kind: Body::Thinking, model: true },
                    OutputStart::ToolBody => State::Body { kind: Body::Call, model: true },
                },
                buffer: String::new(),
                name: None,
                tools: config.tools,
                calls: 0,
                received: 0,
                spans: vec![],
                control_tokens,
                pending_controls: VecDeque::new(),
                pending_text: String::new(),
                call_scan_pos: 0,
            }
        }
        fn reasoning_open(&self) -> bool {
            self.state == State::Body { kind: Body::Thinking, model: true }
        }
        fn content_spans(&self) -> Vec<Option<std::ops::Range<usize>>> {
            self.spans.clone()
        }
        fn consumed_bytes(&self) -> usize {
            self.received
                .saturating_sub(Self::unescape(&self.buffer).len() + self.pending_text.len())
        }
        fn push(&mut self, input: Input<'_>) -> Result<Vec<Event>> {
            self.spans.clear();
            let text = match input {
                Input::Token(id) => {
                    if let Some((_, marker)) =
                        self.control_tokens.iter().find(|(token, _)| *token == id)
                    {
                        self.pending_controls.push_back(marker.clone());
                    }
                    return Ok(vec![]);
                }
                Input::Text(text) => text,
            };
            self.received += text.len();
            self.pending_text.push_str(text);
            while let Some(marker) = self.pending_controls.front() {
                if let Some(at) = self.pending_text.find(marker) {
                    self.buffer.push_str(&Self::escape(&self.pending_text[..at]));
                    self.buffer.push_str(marker);
                    self.pending_text.drain(..at + marker.len());
                    self.pending_controls.pop_front();
                } else {
                    let n = self.pending_text.len() - Self::partial(&self.pending_text, marker);
                    self.buffer.push_str(&Self::escape(&self.pending_text[..n]));
                    self.pending_text.drain(..n);
                    break;
                }
            }
            if self.pending_controls.is_empty() {
                self.buffer
                    .push_str(&Self::escape(&std::mem::take(&mut self.pending_text)));
            }
            self.drain()
        }
        fn emit(&mut self, kind: Body, model: bool, visible: usize, events: &mut Vec<Event>) {
            if visible == 0 {
                return;
            }
            let start = self.consumed_bytes();
            let text = Self::unescape(&self.buffer[..visible]);
            self.buffer.drain(..visible);
            if !model {
                return;
            }
            if kind == Body::Thinking {
                events.push(Event::Reasoning(text));
            } else {
                self.spans.push(Some(start..start + text.len()));
                events.push(Event::Content(text));
            }
        }
        fn drain(&mut self) -> Result<Vec<Event>> {
            let mut events = vec![];
            loop {
                match self.state {
                    State::Closed => {
                        self.buffer.clear();
                        break;
                    }
                    State::Frame | State::Skip => {
                        let skipping = self.state == State::Skip;
                        let Some((at, marker)) = Self::first(&self.buffer, &CONTROL_MARKERS) else {
                            if !skipping && !self.buffer.is_empty() {
                                self.state = State::Unframed;
                                continue;
                            }
                            self.buffer.clear();
                            break;
                        };
                        if at > 0 && !skipping {
                            self.state = State::Unframed;
                            continue;
                        }
                        self.buffer.drain(..at + marker.len());
                        self.name = None;
                        self.state = match marker {
                            MODEL => State::Header { model: true },
                            USER | SYSTEM | TOOL => State::Header { model: false },
                            TURN_END => State::Closed,
                            END => self.state,
                            other => body_kind(other)
                                .map_or(State::Skip, |kind| State::Body { kind, model: true }),
                        };
                    }
                    State::Unframed => {
                        let end = Self::first(&self.buffer, &CONTROL_MARKERS);
                        let visible = end.map_or(self.buffer.len(), |(at, _)| at);
                        self.emit(Body::Text, true, visible, &mut events);
                        match end {
                            Some((_, END)) => {
                                self.buffer.drain(..END.len());
                                self.state = State::Frame;
                            }
                            Some(_) => self.state = State::Frame,
                            None => break,
                        }
                    }
                    State::Header { model } => {
                        let Some((at, marker)) = Self::first(&self.buffer, &CONTROL_MARKERS) else {
                            if self.buffer.len() > 1 << 20 {
                                return Err("TML header exceeds the 1 MiB parser bound".into());
                            }
                            break;
                        };
                        let name = Self::unescape(&self.buffer[..at]);
                        self.buffer.drain(..at + marker.len());
                        self.state = match marker {
                            MODEL => State::Header { model: true },
                            USER | SYSTEM | TOOL => State::Header { model: false },
                            END => State::Frame,
                            TURN_END => State::Closed,
                            other => match body_kind(other) {
                                Some(kind) => {
                                    self.name = (!name.is_empty()).then_some(name);
                                    State::Body { kind, model }
                                }
                                None => State::Header { model },
                            },
                        };
                    }
                    State::Body { kind, model } => {
                        let end = Self::first(&self.buffer, &[END, TURN_END]);
                        if kind == Body::Call {
                            if self.buffer.len() > 1 << 20 {
                                return Err("TML tool call exceeds the 1 MiB parser bound".into());
                            }
                            let body_slice =
                                end.map_or(self.buffer.as_str(), |(at, _)| &self.buffer[..at]);
                            let mut scan_from = self
                                .call_scan_pos
                                .min(body_slice.len())
                                .saturating_sub(JSON_CALL.len() - 1);
                            while scan_from > 0 && !body_slice.is_char_boundary(scan_from) {
                                scan_from -= 1;
                            }
                            if body_slice[scan_from..].contains(JSON_CALL) {
                                return Err(
                                    "TML tool call received repeated invocation marker".into(),
                                );
                            }
                            let Some((at, marker)) = end else {
                                self.call_scan_pos = self.buffer.len();
                                break;
                            };
                            self.call_scan_pos = 0;
                            let start = self.consumed_bytes();
                            let body = Self::unescape(&self.buffer[..at]);
                            self.buffer.drain(..at + marker.len());
                            if model {
                                events.extend(self.call_or_text(&body, start));
                            }
                        } else {
                            let visible = end.map_or(self.buffer.len(), |(at, _)| at);
                            self.emit(kind, model, visible, &mut events);
                            let Some((_, marker)) = end else { break };
                            self.buffer.drain(..marker.len());
                        }
                        self.state = if end.is_some_and(|(_, marker)| marker == END) {
                            State::Frame
                        } else {
                            State::Closed
                        };
                    }
                }
            }
            Ok(events)
        }
        fn call_or_text(&mut self, body: &str, start: usize) -> Vec<Event> {
            if let Some(events) = self.call(body) {
                return events;
            }
            if body.is_empty() {
                return vec![];
            }
            self.spans.push(Some(start..start + body.len()));
            vec![Event::Content(body.to_owned())]
        }
        fn call(&mut self, body: &str) -> Option<Vec<Event>> {
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct RawCall<'a> {
                name: String,
                #[serde(borrow)]
                args: &'a RawValue,
            }
            let parsed: RawCall<'_> = serde_json::from_str(body).ok()?;
            let args = parsed.args.get().trim();
            if !args.starts_with('{')
                || !self
                    .tools
                    .iter()
                    .any(|tool| tool["function"]["name"] == parsed.name)
                || self.name.as_ref().is_some_and(|header| header != &parsed.name)
            {
                return None;
            }
            let index = self.calls;
            self.calls += 1;
            Some(vec![
                Event::ToolBegin {
                    index,
                    name: parsed.name,
                    id: None,
                },
                Event::ToolArguments {
                    index,
                    text: args.to_owned(),
                },
                Event::ToolEnd { index },
            ])
        }
        fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
            self.spans.clear();
            if matches!(cause, Termination::Cancelled | Termination::ExecutionError) {
                self.buffer.clear();
                self.pending_text.clear();
                self.pending_controls.clear();
                self.call_scan_pos = 0;
                return Ok(vec![]);
            }
            self.buffer
                .push_str(&Self::escape(&std::mem::take(&mut self.pending_text)));
            self.pending_controls.clear();
            let mut events = self.drain()?;
            if let State::Body { kind: Body::Call, model: true } = self.state {
                let start = self.consumed_bytes();
                let body = Self::unescape(&std::mem::take(&mut self.buffer));
                if cause == Termination::Eos {
                    events.extend(self.call_or_text(&body, start));
                }
            }
            self.buffer.clear();
            self.call_scan_pos = 0;
            self.state = State::Closed;
            Ok(events)
        }
    }

    #[test]
    fn swar_escape_unescape_and_prompt_start_match_reference_on_edge_cases() {
        let long_ascii = "a".repeat(31);
        let samples = [
            "",
            "plain ascii",
            "01234567",
            "012345678",
            "&",
            "<",
            "&lt;",
            "&amp;",
            "&amp;lt;",
            "&lt;amp;",
            "&&lt;&amp;&&",
            "<|end_message|>&amp;lt;世界 café 🚀<|content_model_end_sampling|>",
            long_ascii.as_str(),
        ];
        for s in samples {
            let mut escaped = String::new();
            escape_into(&mut escaped, s);
            let leg_esc = LegacyTmlOutput::escape(s);
            assert_eq!(escaped, leg_esc, "escape mismatch on {s:?}");
            assert_eq!(
                unescape_to_string(&escaped),
                LegacyTmlOutput::unescape(&escaped),
                "unescape(escape) mismatch on {s:?}"
            );
            assert_eq!(
                unescape_to_string(s),
                LegacyTmlOutput::unescape(s),
                "unescape mismatch on {s:?}"
            );
            assert_eq!(
                unescaped_len(s),
                LegacyTmlOutput::unescape(s).len(),
                "unescaped_len mismatch on {s:?}"
            );
            assert_eq!(
                unescaped_len(&escaped),
                s.len(),
                "unescaped_len(escape) mismatch on {s:?}"
            );
        }

        // Duplicate control token IDs and >14 control entries fallback in prompt_start.
        let mut dup_controls = test_controls();
        dup_controls.insert(0, (1, "non_control_marker".to_owned()));
        dup_controls.push((1, THINK.to_owned()));
        let mut extra_controls = test_controls();
        for i in 0..10u32 {
            extra_controls.push((1000 + i, TEXT.to_owned()));
        }
        let legacy_prompt_start = |prompt: &[u32], ctrls: &[(u32, String)]| {
            let marker = prompt.iter().rev().find_map(|id| {
                ctrls
                    .iter()
                    .find(|(token, marker)| token == id && CONTROL_MARKERS.contains(&marker.as_str()))
                    .map(|(_, marker)| marker.as_str())
            });
            match marker {
                Some(MODEL | USER | SYSTEM | TOOL) => OutputStart::RecipientHeader,
                Some(THINK) => OutputStart::Reasoning,
                Some(JSON_CALL) => OutputStart::ToolBody,
                Some(TEXT | TEXT_CALL | TOOL_ERROR | XML | IMAGE) => OutputStart::Content,
                _ => OutputStart::RecipientFrame,
            }
        };
        for ctrls in [&test_controls()[..], &dup_controls[..], &extra_controls[..]] {
            for prompt in [
                vec![],
                vec![99999, 88888, 1, 5000],
                vec![1000, 50, 2, 1005],
                vec![500, 7, 12, 999999],
            ] {
                assert_eq!(
                    prompt_start(&prompt, ctrls),
                    legacy_prompt_start(&prompt, ctrls),
                    "prompt_start mismatch for {prompt:?}"
                );
            }
        }
    }

    #[test]
    fn tml_output_randomized_differential_parity_matches_legacy_oracle() {
        let mut seed: u64 = 0x544D_4C5F_5041_5249;
        let mut next = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let controls = test_controls();
        let mut controls_with_amp = controls.clone();
        controls_with_amp.push((99, "&custom<|tag".to_owned()));

        let tools = vec![
            json!({"type":"function","function":{"name":"lookup"}}),
            json!({"type":"function","function":{"name":"read_file"}}),
            json!({"type":"function","function":{"name": 42}}),
        ];
        let starts = [
            OutputStart::RecipientFrame,
            OutputStart::RecipientHeader,
            OutputStart::Content,
            OutputStart::Reasoning,
            OutputStart::ToolBody,
        ];
        let causes = [
            Termination::Eos,
            Termination::OutputLimit,
            Termination::UserStop,
            Termination::ProtocolStop,
            Termination::Cancelled,
            Termination::ExecutionError,
        ];
        let chunks = [
            "",
            "hello world ",
            "a&b<c>&lt;&amp;&amp;lt;",
            "世界 café 🚀 ",
            "lookup",
            "read_file",
            "other",
            "<|end_message|>",
            "<|content_invoke_tool_json|>",
            "<|message_model|>",
            r#"{"name":"lookup","args":{"q":"<|end_message|> & café","n":7}}"#,
            r#"{"name":"read_file","args":{"path":"a/b.rs"}}"#,
            r#"{"name":"other","args":{}}"#,
            r#"{"name":"lookup","args":[]}"#,
            "{bad json",
        ];

        for trial in 0..2000usize {
            let start = starts[(next() as usize) % starts.len()];
            let use_amp_controls = (trial % 40) == 0;
            let ctrls = if use_amp_controls {
                controls_with_amp.clone()
            } else {
                controls.clone()
            };
            let cfg = OutputConfig {
                structured: false,
                start,
                tools: tools.clone(),
            };
            let mut opt = TmlOutput::new(cfg.clone(), ctrls.clone());
            let mut leg = LegacyTmlOutput::new(cfg, ctrls.clone());

            let steps = 4 + ((next() as usize) % 24);
            let mut errored = false;
            for step in 0..steps {
                let kind = (next() as usize) % 10;
                if kind < 3 {
                    // Emit a real control token + text (sometimes fragmented, sometimes coalesced).
                    let c_idx = (next() as usize) % ctrls.len();
                    let (id, marker) = &ctrls[c_idx];
                    let r_opt = opt.push(Input::Token(*id));
                    let r_leg = leg.push(Input::Token(*id));
                    assert_eq!(r_opt.is_ok(), r_leg.is_ok(), "trial {trial} step {step}");
                    assert_eq!(r_opt.unwrap(), r_leg.unwrap());

                    let mode = (next() as usize) % 4;
                    if mode == 0 {
                        // Fragmented char-by-char.
                        for ch in marker.chars() {
                            let mut buf = [0u8; 4];
                            let s = ch.encode_utf8(&mut buf);
                            let ro = opt.push(Input::Text(s));
                            let rl = leg.push(Input::Text(s));
                            assert_eq!(ro.is_ok(), rl.is_ok(), "trial {trial} step {step}");
                            if let (Ok(eo), Ok(el)) = (ro, rl) {
                                assert_eq!(eo, el, "trial {trial} step {step} frag events");
                                assert_eq!(opt.content_spans(), leg.content_spans());
                                assert_eq!(opt.reasoning_open(), leg.reasoning_open());
                                assert_eq!(opt.consumed_bytes(), leg.consumed_bytes());
                            } else {
                                errored = true;
                                break;
                            }
                        }
                    } else if mode == 1 {
                        // Coalesced prefix + marker + suffix in one push.
                        let pre = chunks[(next() as usize) % chunks.len()];
                        let suf = chunks[(next() as usize) % chunks.len()];
                        let combined = format!("{pre}{marker}{suf}");
                        let ro = opt.push(Input::Text(&combined));
                        let rl = leg.push(Input::Text(&combined));
                        assert_eq!(ro.is_ok(), rl.is_ok(), "trial {trial} step {step} coalesced");
                        if let (Ok(eo), Ok(el)) = (ro, rl) {
                            assert_eq!(eo, el, "trial {trial} step {step} coalesced events");
                            assert_eq!(opt.content_spans(), leg.content_spans());
                            assert_eq!(opt.reasoning_open(), leg.reasoning_open());
                            assert_eq!(opt.consumed_bytes(), leg.consumed_bytes());
                        } else {
                            errored = true;
                        }
                    } else if mode == 2 {
                        // Two back-to-back tokens before text arrives.
                        let c2 = (next() as usize) % ctrls.len();
                        let (id2, marker2) = &ctrls[c2];
                        let _ = opt.push(Input::Token(*id2)).unwrap();
                        let _ = leg.push(Input::Token(*id2)).unwrap();
                        let combined = format!("{marker}mid&<{marker2}");
                        let ro = opt.push(Input::Text(&combined));
                        let rl = leg.push(Input::Text(&combined));
                        assert_eq!(ro.is_ok(), rl.is_ok(), "trial {trial} step {step} pair");
                        if let (Ok(eo), Ok(el)) = (ro, rl) {
                            assert_eq!(eo, el, "trial {trial} step {step} pair events");
                            assert_eq!(opt.content_spans(), leg.content_spans());
                            assert_eq!(opt.reasoning_open(), leg.reasoning_open());
                            assert_eq!(opt.consumed_bytes(), leg.consumed_bytes());
                        } else {
                            errored = true;
                        }
                    } else {
                        // Whole marker in one push.
                        let ro = opt.push(Input::Text(marker));
                        let rl = leg.push(Input::Text(marker));
                        assert_eq!(ro.is_ok(), rl.is_ok(), "trial {trial} step {step} whole");
                        if let (Ok(eo), Ok(el)) = (ro, rl) {
                            assert_eq!(eo, el, "trial {trial} step {step} whole events");
                            assert_eq!(opt.content_spans(), leg.content_spans());
                            assert_eq!(opt.reasoning_open(), leg.reasoning_open());
                            assert_eq!(opt.consumed_bytes(), leg.consumed_bytes());
                        } else {
                            errored = true;
                        }
                    }
                } else if kind == 3 {
                    // Non-control token ID.
                    let non_ctrl = 500 + ((next() as u32) % 50_000);
                    assert_eq!(
                        opt.push(Input::Token(non_ctrl)).unwrap(),
                        leg.push(Input::Token(non_ctrl)).unwrap()
                    );
                } else {
                    // Ordinary text chunk (sometimes split across UTF-8 chars).
                    let piece = chunks[(next() as usize) % chunks.len()];
                    if (next() % 5) == 0 && piece.len() > 2 {
                        let mid = piece
                            .char_indices()
                            .nth(piece.chars().count() / 2)
                            .map_or(0, |(i, _)| i);
                        for sub in [&piece[..mid], &piece[mid..]] {
                            let ro = opt.push(Input::Text(sub));
                            let rl = leg.push(Input::Text(sub));
                            assert_eq!(ro.is_ok(), rl.is_ok(), "trial {trial} step {step}");
                            if let (Ok(eo), Ok(el)) = (ro, rl) {
                                assert_eq!(eo, el, "trial {trial} step {step} split events");
                                assert_eq!(opt.content_spans(), leg.content_spans());
                                assert_eq!(opt.reasoning_open(), leg.reasoning_open());
                                assert_eq!(opt.consumed_bytes(), leg.consumed_bytes());
                            } else {
                                errored = true;
                                break;
                            }
                        }
                    } else {
                        let ro = opt.push(Input::Text(piece));
                        let rl = leg.push(Input::Text(piece));
                        assert_eq!(ro.is_ok(), rl.is_ok(), "trial {trial} step {step}");
                        if let (Ok(eo), Ok(el)) = (ro, rl) {
                            assert_eq!(eo, el, "trial {trial} step {step} text events");
                            assert_eq!(opt.content_spans(), leg.content_spans());
                            assert_eq!(opt.reasoning_open(), leg.reasoning_open());
                            assert_eq!(opt.consumed_bytes(), leg.consumed_bytes());
                        } else {
                            errored = true;
                        }
                    }
                }
                if errored {
                    break;
                }
            }
            if !errored {
                let cause = causes[(next() as usize) % causes.len()];
                let fo = opt.finish(cause);
                let fl = leg.finish(cause);
                assert_eq!(fo.is_ok(), fl.is_ok(), "trial {trial} finish");
                if let (Ok(eo), Ok(el)) = (fo, fl) {
                    assert_eq!(eo, el, "trial {trial} finish events ({cause:?})");
                    assert_eq!(opt.content_spans(), leg.content_spans());
                    assert_eq!(opt.reasoning_open(), leg.reasoning_open());
                    assert_eq!(opt.consumed_bytes(), leg.consumed_bytes());
                }
            }
        }
    }

    #[test]
    #[ignore = "manual release A/B benchmark (--release -- --ignored --nocapture --test-threads=1)"]
    fn bench_tml_output_streaming_and_tool_call_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        let controls = test_controls();
        let id = |m: &str| ctrl_id(&controls, m);
        let tools = vec![
            json!({"type":"function","function":{"name":"lookup"}}),
            json!({"type":"function","function":{"name":"edit_file"}}),
            json!({"type":"function","function":{"name":"run_cmd"}}),
            json!({"type":"function","function":{"name":"search"}}),
        ];

        let mut checksum: u64 = 0;

        // 1. Steady-state Body::Text streaming (4,000 tokens x 200 turns).
        let text_tokens = [
            "The ", "scheduler ", "packs ", "decode ", "lanes ", "with ", "a < b & c ", "café\n",
        ];
        let t0 = Instant::now();
        for _ in 0..200usize {
            let mut p = TmlOutput::new(
                OutputConfig {
                    structured: false,
                    start: OutputStart::Content,
                    tools: tools.clone(),
                },
                controls.clone(),
            );
            for i in 0..4000usize {
                let _ = p.push(Input::Token(1000 + (i as u32 % 500))).unwrap();
                let evs = p.push(Input::Text(text_tokens[i & 7])).unwrap();
                for ev in evs {
                    if let Event::Content(s) = ev {
                        checksum = checksum.wrapping_add(s.len() as u64);
                    }
                }
            }
            let _ = p.finish(Termination::Eos).unwrap();
        }
        let steady_text_ns = t0.elapsed().as_nanos() as f64 / (200.0 * 4000.0);

        // 2. Large 64 KiB JSON tool call streamed in 8-byte chunks (8,192 chunks x 8 calls).
        let mut call_payload = String::from(r#"{"name":"edit_file","args":{"content":""#);
        for i in 0..4096usize {
            call_payload.push_str(if i % 8 == 0 {
                "if a < b && c; "
            } else {
                "fn step(x: u32);"
            });
        }
        call_payload.push_str(r#""}}"#);
        let call_chunks: Vec<&str> = call_payload
            .as_bytes()
            .chunks(8)
            .map(|c| std::str::from_utf8(c).unwrap())
            .collect();
        let t1 = Instant::now();
        for _ in 0..8usize {
            let mut p = TmlOutput::new(
                OutputConfig {
                    structured: false,
                    start: OutputStart::RecipientFrame,
                    tools: tools.clone(),
                },
                controls.clone(),
            );
            let _ = p.push(Input::Token(id(MODEL))).unwrap();
            let _ = p.push(Input::Text(MODEL)).unwrap();
            let _ = p.push(Input::Text("edit_file")).unwrap();
            let _ = p.push(Input::Token(id(JSON_CALL))).unwrap();
            let _ = p.push(Input::Text(JSON_CALL)).unwrap();
            for (i, ch) in call_chunks.iter().enumerate() {
                let _ = p.push(Input::Token(2000 + (i as u32 % 500))).unwrap();
                let _ = p.push(Input::Text(ch)).unwrap();
            }
            let _ = p.push(Input::Token(id(END))).unwrap();
            let evs = p.push(Input::Text(END)).unwrap();
            for ev in evs {
                if let Event::ToolArguments { text, .. } = ev {
                    checksum = checksum.wrapping_add(text.len() as u64);
                }
            }
            let _ = p.finish(Termination::Eos).unwrap();
        }
        let large_call_us = t1.elapsed().as_nanos() as f64 / (8.0 * 1000.0);

        // 3. Long 16 KiB header streamed in 8-byte chunks (2,048 chunks x 16 headers).
        let long_hdr = "tool_name_segment_".repeat(900);
        let hdr_chunks: Vec<&str> = long_hdr
            .as_bytes()
            .chunks(8)
            .map(|c| std::str::from_utf8(c).unwrap())
            .collect();
        let t2 = Instant::now();
        for _ in 0..16usize {
            let mut p = TmlOutput::new(
                OutputConfig {
                    structured: false,
                    start: OutputStart::RecipientHeader,
                    tools: tools.clone(),
                },
                controls.clone(),
            );
            for (i, ch) in hdr_chunks.iter().enumerate() {
                let _ = p.push(Input::Token(3000 + (i as u32 % 500))).unwrap();
                let _ = p.push(Input::Text(ch)).unwrap();
            }
            let _ = p.push(Input::Token(id(TEXT))).unwrap();
            let _ = p.push(Input::Text(TEXT)).unwrap();
            let evs = p.push(Input::Text("ok")).unwrap();
            checksum = checksum.wrapping_add(evs.len() as u64);
            let _ = p.finish(Termination::Eos).unwrap();
        }
        let long_header_us = t2.elapsed().as_nanos() as f64 / (16.0 * 1000.0);

        // 4. prompt_start over a 32,768-token prompt (2,000 calls).
        let mut prompt = vec![40_000u32; 32_768];
        prompt[10] = id(MODEL);
        let t3 = Instant::now();
        for _ in 0..2000usize {
            let s = prompt_start(black_box(&prompt), &controls);
            checksum = checksum.wrapping_add(matches!(s, OutputStart::RecipientHeader) as u64);
        }
        let prompt_start_us = t3.elapsed().as_nanos() as f64 / (2000.0 * 1000.0);

        println!(
            "BENCH_TML checksum={checksum} steady_text_ns_per_tok={steady_text_ns:.2} \
             large_call_64k_us={large_call_us:.2} long_header_16k_us={long_header_us:.2} \
             prompt_start_32k_us={prompt_start_us:.2}"
        );
        black_box(checksum);
    }
}
