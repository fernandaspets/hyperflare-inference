/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! XTML reasoning, response channels, and typed tool arguments.

use super::{Event, Input, Termination, tagged::OutputConfig};
use crate::Result;
use serde_json::{Map, Value};
use std::borrow::Cow;
use std::collections::VecDeque;

pub const THINK_OPEN: &str = "<|open|>think<|sep|>";
pub const THINK_CLOSE: &str = "<|close|>think<|sep|>";
pub const RESPONSE_OPEN: &str = "<|open|>response<|sep|>";
pub const RESPONSE_CLOSE: &str = "<|close|>response<|sep|>";
pub const TOOLS_OPEN: &str = "<|open|>tools<|sep|>";
pub const TOOLS_CLOSE: &str = "<|close|>tools<|sep|>";
const CALL_CLOSE: &str = "<|close|>call<|sep|>";
pub(crate) const MESSAGE_CLOSE: &str = "<|close|>message<|sep|>";

#[derive(Clone, Copy)]
enum Channel {
    Reasoning,
    Response,
    Envelope,
    Tools,
    Closed,
}

pub struct XtmlOutput {
    received: usize,
    spans: Vec<Option<std::ops::Range<usize>>>,
    channel: Channel,
    buffer: String,
    buffer_unescaped_len: usize,
    buffer_has_amp: bool,
    tool_scan_pos: usize,
    tools_enabled: bool,
    calls: usize,
    control_tokens: Vec<(u32, String)>,
    pending_controls: VecDeque<String>,
    pending_text: String,
}

impl XtmlOutput {
    pub fn new(config: OutputConfig, control_tokens: Vec<(u32, String)>) -> Self {
        Self {
            received: 0,
            spans: vec![],
            channel: if config.start == crate::output::tagged::OutputStart::Reasoning {
                Channel::Reasoning
            } else {
                Channel::Response
            },
            buffer: String::new(),
            buffer_unescaped_len: 0,
            buffer_has_amp: false,
            tool_scan_pos: 0,
            tools_enabled: !config.tools.is_empty(),
            calls: 0,
            control_tokens,
            pending_controls: VecDeque::new(),
            pending_text: String::new(),
        }
    }

    pub fn reasoning_open(&self) -> bool {
        matches!(self.channel, Channel::Reasoning)
    }

    pub fn content_spans(&self) -> Vec<Option<std::ops::Range<usize>>> {
        self.spans.clone()
    }
    pub fn consumed_bytes(&self) -> usize {
        debug_assert_eq!(self.buffer_unescaped_len, unescaped_len(&self.buffer));
        self.received
            - if matches!(self.channel, Channel::Response) {
                self.buffer_unescaped_len
            } else {
                0
            }
    }

    #[inline]
    fn clear_buffer(&mut self) {
        self.buffer.clear();
        self.buffer_unescaped_len = 0;
        self.buffer_has_amp = false;
        self.tool_scan_pos = 0;
    }

    /// Adjusts `buffer_unescaped_len` for any `&lt;` / `&amp;` entity formed across
    /// `old_len` when appending into `self.buffer`.
    #[inline]
    fn adjust_unescaped_seam_after_append(&mut self, old_len: usize) {
        if !self.buffer_has_amp || old_len == 0 {
            return;
        }
        let bytes = self.buffer.as_bytes();
        let scan_start = old_len.saturating_sub(4);
        // Find the last `&` before `old_len`; because `&lt;` and `&amp;` contain no
        // internal `&`, only this byte can start an entity spanning `old_len`.
        let mut amp = None;
        let mut idx = old_len;
        while idx > scan_start {
            idx -= 1;
            if bytes[idx] == b'&' {
                amp = Some(idx);
                break;
            }
        }
        let Some(pos) = amp else {
            return;
        };
        let old_tail = &bytes[pos..old_len];
        if old_tail == b"&lt;" {
            return;
        }
        let new_tail = &bytes[pos..];
        if new_tail.starts_with(b"&lt;") {
            self.buffer_unescaped_len -= 3;
        } else if new_tail.starts_with(b"&amp;") {
            self.buffer_unescaped_len -= 4;
        }
    }

    #[inline]
    fn append_raw_escaped(&mut self, raw: &str) {
        if raw.is_empty() {
            return;
        }
        let old_len = self.buffer.len();
        escape_into(raw, &mut self.buffer);
        self.received += raw.len();
        self.buffer_unescaped_len += raw.len();
        self.adjust_unescaped_seam_after_append(old_len);
        if self.buffer.len() > old_len + raw.len() {
            self.buffer_has_amp = true;
        }
    }

    #[inline]
    fn append_encoded_fragment(&mut self, encoded: &str) {
        if encoded.is_empty() {
            return;
        }
        let old_len = self.buffer.len();
        let has_amp = encoded.as_bytes().contains(&b'&');
        let frag_unesc = if has_amp {
            unescaped_len(encoded)
        } else {
            encoded.len()
        };
        self.buffer.push_str(encoded);
        self.received += frag_unesc;
        self.buffer_unescaped_len += frag_unesc;
        self.adjust_unescaped_seam_after_append(old_len);
        if has_amp {
            self.buffer_has_amp = true;
        }
    }

    #[inline]
    fn drain_buffer_prefix(&mut self, n: usize) {
        if n == 0 {
            return;
        }
        if n >= self.buffer.len() {
            self.clear_buffer();
            return;
        }
        if !self.buffer_has_amp {
            self.buffer.drain(..n);
            self.buffer_unescaped_len -= n;
            return;
        }
        // Account for any `&lt;` / `&amp;` entity straddling cut `n`.
        let mut split_fix = 0usize;
        let bytes = self.buffer.as_bytes();
        let scan_start = n.saturating_sub(4);
        let mut idx = n;
        while idx > scan_start {
            idx -= 1;
            if bytes[idx] == b'&' {
                let tail = &bytes[idx..];
                if tail.starts_with(b"&lt;") && idx + 4 > n {
                    split_fix = 3;
                } else if tail.starts_with(b"&amp;") && idx + 5 > n {
                    split_fix = 4;
                }
                break;
            }
        }
        let removed_unesc = unescaped_len(&self.buffer[..n]);
        self.buffer.drain(..n);
        self.buffer_unescaped_len = self.buffer_unescaped_len + split_fix - removed_unesc;
        if self.buffer.is_empty() {
            self.buffer_has_amp = false;
        }
    }

    pub fn push(&mut self, input: Input<'_>) -> Result<Vec<Event>> {
        self.spans.clear();
        let text = match input {
            Input::Token(token) => {
                if let Some((_, marker)) = self.control_tokens.iter().find(|(id, _)| *id == token) {
                    self.pending_controls.push_back(marker.clone());
                }
                return Ok(vec![]);
            }
            Input::Text(text) => text,
        };
        // Fast path: steady-state Reasoning/Response streaming with no queued control
        // tokens and empty staging buffers. Escaped ordinary text never contains `<`,
        // so it cannot match or partially match any XTML delimiter and round-trips
        // through `escape` -> `unescape` verbatim with zero intermediate allocations.
        if self.pending_controls.is_empty()
            && self.pending_text.is_empty()
            && self.buffer.is_empty()
            && matches!(self.channel, Channel::Reasoning | Channel::Response)
        {
            if text.is_empty() {
                return Ok(Vec::new());
            }
            let start = self.received;
            self.received += text.len();
            let owned = text.to_owned();
            return Ok(vec![if matches!(self.channel, Channel::Reasoning) {
                Event::Reasoning(owned)
            } else {
                self.spans.push(Some(start..start + text.len()));
                Event::Content(owned)
            }]);
        }

        if self.pending_controls.is_empty() {
            if !self.pending_text.is_empty() {
                // Flush any leftover pending text while keeping `pending_text`'s capacity.
                let pending = std::mem::take(&mut self.pending_text);
                self.append_raw_escaped(&pending);
                self.pending_text = pending;
                self.pending_text.clear();
            }
            self.append_raw_escaped(text);
            return self.drain_channel();
        }

        self.pending_text.push_str(text);
        while let Some(marker) = self.pending_controls.front() {
            if let Some(index) = self.pending_text.find(marker.as_str()) {
                let marker_len = marker.len();
                let before_len = index;
                // Escape prefix and push raw control marker directly into `self.buffer`.
                if before_len > 0 {
                    let old_len = self.buffer.len();
                    escape_into(&self.pending_text[..before_len], &mut self.buffer);
                    self.received += before_len;
                    self.buffer_unescaped_len += before_len;
                    self.adjust_unescaped_seam_after_append(old_len);
                    if self.buffer.len() > old_len + before_len {
                        self.buffer_has_amp = true;
                    }
                }
                let marker_str = self.pending_controls.pop_front().expect("checked front");
                self.append_encoded_fragment(&marker_str);
                self.pending_text.drain(..before_len + marker_len);
            } else {
                let held = partial(&self.pending_text, marker);
                let visible = self.pending_text.len() - held;
                if visible > 0 {
                    let old_len = self.buffer.len();
                    escape_into(&self.pending_text[..visible], &mut self.buffer);
                    self.received += visible;
                    self.buffer_unescaped_len += visible;
                    self.adjust_unescaped_seam_after_append(old_len);
                    if self.buffer.len() > old_len + visible {
                        self.buffer_has_amp = true;
                    }
                    self.pending_text.drain(..visible);
                }
                break;
            }
        }
        if self.pending_controls.is_empty() && !self.pending_text.is_empty() {
            let pending = std::mem::take(&mut self.pending_text);
            self.append_raw_escaped(&pending);
            self.pending_text = pending;
            self.pending_text.clear();
        }
        self.drain_channel()
    }

    #[cfg(test)]
    fn push_encoded(&mut self, text: &str) -> Result<Vec<Event>> {
        self.append_encoded_fragment(text);
        self.drain_channel()
    }

    fn drain_channel(&mut self) -> Result<Vec<Event>> {
        debug_assert_eq!(self.buffer_unescaped_len, unescaped_len(&self.buffer));
        let mut events = Vec::new();
        loop {
            match self.channel {
                Channel::Reasoning | Channel::Response => {
                    let reasoning = matches!(self.channel, Channel::Reasoning);
                    let close = if reasoning {
                        THINK_CLOSE
                    } else {
                        RESPONSE_CLOSE
                    };
                    // Reasoning consumes the first close delimiter. A later one that
                    // arrives as its control tokens is protocol markup as well, so it is
                    // dropped instead of becoming answer text. Ordinary text escapes
                    // its `<` bytes, so only control-token text matches a raw marker.
                    let has_lt = self.buffer.as_bytes().contains(&b'<');
                    let (cut, stray) = if !has_lt {
                        (None, None)
                    } else {
                        let stray = (!reasoning)
                            .then(|| self.buffer.find(THINK_CLOSE))
                            .flatten();
                        let boundary = self.buffer.find(close);
                        let cut = match (boundary, stray) {
                            (Some(boundary), Some(stray)) => Some(boundary.min(stray)),
                            (boundary, stray) => boundary.or(stray),
                        };
                        (cut, stray)
                    };
                    let visible = cut.unwrap_or_else(|| {
                        if !has_lt {
                            return self.buffer.len();
                        }
                        let held = partial(&self.buffer, close);
                        let held = if reasoning {
                            held
                        } else {
                            held.max(partial(&self.buffer, THINK_CLOSE))
                        };
                        self.buffer.len() - held
                    });
                    if visible > 0 {
                        let start = self.consumed_bytes();
                        let decoded = if self.buffer_has_amp {
                            unescape_cow(&self.buffer[..visible]).into_owned()
                        } else {
                            self.buffer[..visible].to_owned()
                        };
                        self.drain_buffer_prefix(visible);
                        if !reasoning {
                            self.spans.push(Some(start..start + decoded.len()));
                            events.push(Event::Content(decoded));
                        } else {
                            events.push(Event::Reasoning(decoded));
                        }
                    }
                    let Some(cut) = cut else {
                        break;
                    };
                    if stray == Some(cut) {
                        self.drain_buffer_prefix(THINK_CLOSE.len());
                        continue;
                    }
                    self.drain_buffer_prefix(close.len());
                    self.channel = Channel::Envelope;
                }
                Channel::Envelope => {
                    let trimmed = self.buffer.trim_start().len();
                    let lead = self.buffer.len() - trimmed;
                    if lead > 0 {
                        self.drain_buffer_prefix(lead);
                    }
                    let markers = [
                        (THINK_OPEN, Channel::Reasoning),
                        (RESPONSE_OPEN, Channel::Response),
                        (TOOLS_OPEN, Channel::Tools),
                        (MESSAGE_CLOSE, Channel::Closed),
                        ("<|end_of_msg|>", Channel::Closed),
                    ];
                    if let Some((marker, channel)) = markers
                        .iter()
                        .find(|(marker, _)| self.buffer.starts_with(marker))
                    {
                        self.drain_buffer_prefix(marker.len());
                        self.tool_scan_pos = 0;
                        self.channel = *channel;
                    } else if markers
                        .iter()
                        .any(|(marker, _)| marker.starts_with(&self.buffer))
                    {
                        break;
                    } else {
                        return Err("expected an XTML response, tools, or message delimiter".into());
                    }
                }
                Channel::Tools => {
                    if self.buffer.len() > 1024 * 1024 && self.buffer_unescaped_len > 1024 * 1024 {
                        return Err("XTML tool call exceeds the 1 MiB parser bound".into());
                    }
                    if self.buffer.starts_with(TOOLS_CLOSE) {
                        self.drain_buffer_prefix(TOOLS_CLOSE.len());
                        self.tool_scan_pos = 0;
                        self.channel = Channel::Envelope;
                        continue;
                    }
                    let search_from = self.tool_scan_pos.min(self.buffer.len());
                    let Some(rel_end) = self.buffer[search_from..].find(CALL_CLOSE) else {
                        let next_pos = self.buffer.len().saturating_sub(CALL_CLOSE.len() - 1);
                        self.tool_scan_pos = floor_char_boundary(&self.buffer, next_pos);
                        break;
                    };
                    let call_end = search_from + rel_end + CALL_CLOSE.len();
                    if !self.tools_enabled {
                        self.drain_buffer_prefix(call_end);
                        self.tool_scan_pos = 0;
                        return Err("tool calling is disabled without declared tools".into());
                    }
                    let parsed = parse_call(&self.buffer[..call_end]);
                    self.drain_buffer_prefix(call_end);
                    self.tool_scan_pos = 0;
                    let (name, arguments, index) = parsed?;
                    if index != self.calls + 1 {
                        return Err(
                            "XTML tool call indices must be consecutive and start at one".into(),
                        );
                    }
                    events.extend([
                        Event::ToolBegin {
                            index: self.calls,
                            name,
                            id: None,
                        },
                        Event::ToolArguments {
                            index: self.calls,
                            text: arguments,
                        },
                        Event::ToolEnd { index: self.calls },
                    ]);
                    self.calls += 1;
                }
                Channel::Closed => {
                    if self.buffer == "<|end_of_msg|>" {
                        self.clear_buffer();
                        break;
                    }
                    if self.buffer.is_empty() || "<|end_of_msg|>".starts_with(&self.buffer) {
                        break;
                    }
                    return Err("unexpected content after the XTML message".into());
                }
            }
        }
        debug_assert_eq!(self.buffer_unescaped_len, unescaped_len(&self.buffer));
        Ok(events)
    }

    pub fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
        self.spans.clear();
        if matches!(cause, Termination::Cancelled | Termination::ExecutionError) {
            self.clear_buffer();
            self.pending_text.clear();
            self.pending_controls.clear();
            return Ok(Vec::new());
        }
        if matches!(self.channel, Channel::Tools | Channel::Envelope) {
            if cause == Termination::Eos
                && (!self.buffer.is_empty() || matches!(self.channel, Channel::Tools))
            {
                return Err("incomplete XTML output envelope".into());
            }
            self.clear_buffer();
            return Ok(Vec::new());
        }
        if !self.pending_text.is_empty() {
            let pending = std::mem::take(&mut self.pending_text);
            self.append_raw_escaped(&pending);
            self.pending_text = pending;
            self.pending_text.clear();
        }
        self.pending_controls.clear();
        let start = self.consumed_bytes();
        let text = if self.buffer_has_amp {
            unescape_cow(&self.buffer).into_owned()
        } else {
            self.buffer.clone()
        };
        self.clear_buffer();
        if text.is_empty() || matches!(self.channel, Channel::Closed) {
            Ok(Vec::new())
        } else {
            Ok(vec![if matches!(self.channel, Channel::Reasoning) {
                Event::Reasoning(text)
            } else {
                self.spans.push(Some(start..start + text.len()));
                Event::Content(text)
            }])
        }
    }
}

#[inline]
fn floor_char_boundary(s: &str, mut index: usize) -> usize {
    if index >= s.len() {
        return s.len();
    }
    while index > 0 && !s.is_char_boundary(index) {
        index -= 1;
    }
    index
}

#[inline]
fn escape_into(text: &str, out: &mut String) {
    let bytes = text.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let repl = match bytes[i] {
            b'&' => "&amp;",
            b'<' => "&lt;",
            _ => {
                i += 1;
                continue;
            }
        };
        if i > start {
            out.push_str(&text[start..i]);
        }
        out.push_str(repl);
        i += 1;
        start = i;
    }
    if start < bytes.len() {
        out.push_str(&text[start..]);
    }
}

#[inline]
fn unescaped_len(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut len = bytes.len();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'&' {
            let tail = &bytes[i..];
            if tail.starts_with(b"&lt;") {
                len -= 3;
                i += 4;
                continue;
            }
            if tail.starts_with(b"&amp;") {
                len -= 4;
                i += 5;
                continue;
            }
        }
        i += 1;
    }
    len
}

#[inline]
fn unescape_cow(text: &str) -> Cow<'_, str> {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut out: Option<String> = None;
    let mut start = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'&' {
            let tail = &bytes[i..];
            let (repl, step) = if tail.starts_with(b"&lt;") {
                ("<", 4usize)
            } else if tail.starts_with(b"&amp;") {
                ("&", 5usize)
            } else {
                i += 1;
                continue;
            };
            let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
            if i > start {
                buf.push_str(&text[start..i]);
            }
            buf.push_str(repl);
            i += step;
            start = i;
            continue;
        }
        i += 1;
    }
    match out {
        Some(mut buf) => {
            if start < bytes.len() {
                buf.push_str(&text[start..]);
            }
            Cow::Owned(buf)
        }
        None => Cow::Borrowed(text),
    }
}

#[inline]
fn unescape_attr_cow(text: &str) -> Cow<'_, str> {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut out: Option<String> = None;
    let mut start = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'&' {
            let tail = &bytes[i..];
            let (repl, step) = if tail.starts_with(b"&quot;") {
                ("\"", 6usize)
            } else if tail.starts_with(b"&amp;") {
                ("&", 5usize)
            } else {
                i += 1;
                continue;
            };
            let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
            if i > start {
                buf.push_str(&text[start..i]);
            }
            buf.push_str(repl);
            i += step;
            start = i;
            continue;
        }
        i += 1;
    }
    match out {
        Some(mut buf) => {
            if start < bytes.len() {
                buf.push_str(&text[start..]);
            }
            Cow::Owned(buf)
        }
        None => Cow::Borrowed(text),
    }
}

#[inline]
fn partial(text: &str, marker: &str) -> usize {
    let tb = text.as_bytes();
    let mb = marker.as_bytes();
    let max_len = mb.len().saturating_sub(1).min(tb.len());
    if max_len == 0 {
        return 0;
    }
    let tail = &tb[tb.len() - max_len..];
    let first = mb[0];
    let mut i = 0usize;
    while i < tail.len() {
        if tail[i] == first {
            let len = tail.len() - i;
            if tail[i..] == mb[..len] {
                return len;
            }
        }
        i += 1;
    }
    0
}

fn attributes<'a>(text: &'a str, tag: &str) -> Result<(Map<String, Value>, &'a str)> {
    let text = text
        .strip_prefix("<|open|>")
        .and_then(|s| s.strip_prefix(tag))
        .ok_or("invalid XTML opening tag")?;
    let (header, rest) = text
        .split_once("<|sep|>")
        .ok_or("unterminated XTML opening tag")?;
    let decoded = unescape_cow(header);
    let mut header = decoded.as_ref();
    let mut attributes = Map::new();
    while !header.is_empty() {
        header = header
            .strip_prefix(' ')
            .ok_or("XTML attributes require spaces")?;
        let (key, tail) = header
            .split_once("=\"")
            .ok_or("XTML attributes require quoted values")?;
        let (value, tail) = tail.split_once('"').ok_or("unterminated XTML attribute")?;
        if key.is_empty()
            || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            || attributes.contains_key(key)
        {
            return Err("invalid or repeated XTML attribute".into());
        }
        attributes.insert(
            key.into(),
            Value::String(unescape_attr_cow(value).into_owned()),
        );
        header = tail;
    }
    Ok((attributes, rest))
}

fn parse_typed_argument(kind: &str, text: String) -> Result<Value> {
    let expected: fn(&Value) -> bool = match kind {
        "string" => return Ok(Value::String(text)),
        "number" => Value::is_number,
        "boolean" => Value::is_boolean,
        "object" => Value::is_object,
        "array" => Value::is_array,
        "null" => Value::is_null,
        _ => return Err("XTML argument types must match values and keys must be unique".into()),
    };
    match serde_json::from_str::<Value>(&text) {
        Ok(value) if expected(&value) => Ok(value),
        Ok(_) => Err("XTML argument types must match values and keys must be unique".into()),
        // Retain non-JSON text as a string so clients receive a well-formed argument object
        // and can return a tool error, matching tagged and DeepSeek string="false" parameters.
        Err(_) => Ok(Value::String(text)),
    }
}

fn parse_call(body: &str) -> Result<(String, String, usize)> {
    let (attrs, rest) = attributes(body, "call")?;
    let name = attrs
        .get("tool")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .ok_or("XTML call requires a nonempty tool name")?;
    let index = attrs
        .get("index")
        .and_then(Value::as_str)
        .and_then(|s| s.parse().ok())
        .ok_or("XTML call requires a positive integer index")?;
    let mut rest = rest
        .strip_suffix(CALL_CLOSE)
        .ok_or("unterminated XTML call")?;
    let mut arguments = Map::new();
    if rest.starts_with("<|open|>json") {
        let (attrs, raw) = attributes(rest, "json")?;
        if attrs.get("type").and_then(Value::as_str) != Some("object") {
            return Err("XTML JSON call arguments must have type object".into());
        }
        let raw = raw
            .strip_suffix("<|close|>json<|sep|>")
            .ok_or("unterminated XTML JSON arguments")?;
        let decoded = unescape_cow(raw);
        arguments = serde_json::from_str(decoded.as_ref())
            .map_err(|error| format!("invalid XTML JSON arguments: {error}"))?;
    } else {
        while !rest.is_empty() {
            let (attrs, raw) = attributes(rest, "argument")?;
            let key = attrs
                .get("key")
                .and_then(Value::as_str)
                .ok_or("XTML argument requires a key")?;
            let kind = attrs
                .get("type")
                .and_then(Value::as_str)
                .ok_or("XTML argument requires a type")?;
            let (raw, tail) = raw
                .split_once("<|close|>argument<|sep|>")
                .ok_or("unterminated XTML argument")?;
            let value = parse_typed_argument(kind, unescape_cow(raw).into_owned())?;
            if arguments.insert(key.into(), value).is_some() {
                return Err("XTML argument types must match values and keys must be unique".into());
            }
            rest = tail;
        }
    }
    Ok((name.into(), Value::Object(arguments).to_string(), index))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::output::Accumulator;
    use serde_json::json;

    #[test]
    fn only_control_tokens_delimit_literal_marker_text() {
        let markers = [(101, "<|open|>"), (102, "<|close|>"), (103, "<|sep|>")];
        let mut parser = XtmlOutput::new(
            OutputConfig {
                structured: false,
                start: crate::output::tagged::OutputStart::Content,
                tools: vec![json!({"function":{"name":"lookup"}})],
            },
            markers
                .iter()
                .map(|(id, text)| (*id, (*text).into()))
                .collect(),
        );
        let mut output = Accumulator::new("literal".into());
        let protocol = |parser: &mut XtmlOutput, output: &mut Accumulator, mut text: &str| {
            while !text.is_empty() {
                if let Some((offset, id, marker)) = markers
                    .iter()
                    .filter_map(|(id, marker)| {
                        text.find(marker).map(|offset| (offset, *id, *marker))
                    })
                    .min_by_key(|(offset, _, _)| *offset)
                {
                    output
                        .apply(parser.push(Input::Text(&text[..offset])).unwrap())
                        .unwrap();
                    output
                        .apply(parser.push(Input::Token(id)).unwrap())
                        .unwrap();
                    output
                        .apply(parser.push(Input::Text(&marker[..3])).unwrap())
                        .unwrap();
                    output
                        .apply(parser.push(Input::Text(&marker[3..])).unwrap())
                        .unwrap();
                    text = &text[offset + marker.len()..];
                } else {
                    output
                        .apply(parser.push(Input::Text(text)).unwrap())
                        .unwrap();
                    break;
                }
            }
        };
        let literal = "<|close|>response<|sep|> &amp; 東京";
        for character in literal.chars() {
            output
                .apply(parser.push(Input::Text(&character.to_string())).unwrap())
                .unwrap();
        }
        protocol(
            &mut parser,
            &mut output,
            concat!(
                "<|close|>response<|sep|><|open|>tools<|sep|>",
                "<|open|>call tool=\"lookup\" index=\"1\"<|sep|>",
                "<|open|>argument key=\"query\" type=\"string\"<|sep|>"
            ),
        );
        let argument = "<|close|>argument<|sep|><|close|>call<|sep|> &lt; &amp; 東京";
        output.apply(parser.push(Input::Token(9)).unwrap()).unwrap();
        output
            .apply(parser.push(Input::Text(argument)).unwrap())
            .unwrap();
        protocol(
            &mut parser,
            &mut output,
            concat!(
                "<|close|>argument<|sep|><|close|>call<|sep|>",
                "<|close|>tools<|sep|><|close|>message<|sep|>"
            ),
        );
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        let message = output.message();
        assert_eq!(message["content"], literal);
        let arguments: Value = serde_json::from_str(
            message["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(arguments["query"], argument);
    }

    #[test]
    fn utf8_splits_preserve_channels_and_typed_arguments() {
        let text = concat!(
            "Consider 東京.<|close|>think<|sep|><|open|>response<|sep|>Searching.",
            "<|close|>response<|sep|><|open|>tools<|sep|>",
            "<|open|>call tool=\"lookup\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"city\" type=\"string\"<|sep|>東京<|close|>argument<|sep|>",
            "<|open|>argument key=\"count\" type=\"number\"<|sep|>3<|close|>argument<|sep|>",
            "<|open|>argument key=\"active\" type=\"boolean\"<|sep|>true<|close|>argument<|sep|>",
            "<|close|>call<|sep|><|open|>call tool=\"lookup\" index=\"2\"<|sep|>",
            "<|open|>json type=\"object\"<|sep|>{\"items\":[1,null]}<|close|>json<|sep|>",
            "<|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>"
        );
        for split in text.char_indices().map(|(offset, _)| offset) {
            let mut parser = XtmlOutput::new(
                OutputConfig {
                    structured: false,
                    start: crate::output::tagged::OutputStart::Reasoning,
                    tools: vec![json!({"function":{"name":"lookup"}})],
                },
                vec![],
            );
            let mut output = Accumulator::new("request".into());
            output
                .apply(parser.push_encoded(&text[..split]).unwrap())
                .unwrap();
            output
                .apply(parser.push_encoded(&text[split..]).unwrap())
                .unwrap();
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let message = output.message();
            assert_eq!(message["reasoning_content"], "Consider 東京.");
            assert_eq!(message["content"], "Searching.");
            assert_eq!(message["tool_calls"].as_array().unwrap().len(), 2);
            let first: Value = serde_json::from_str(
                message["tool_calls"][0]["function"]["arguments"]
                    .as_str()
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(first, json!({"city":"東京", "count":3, "active":true}));
            let second: Value = serde_json::from_str(
                message["tool_calls"][1]["function"]["arguments"]
                    .as_str()
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(second, json!({"items":[1,null]}));
        }
    }

    #[test]
    fn argument_types_and_tool_names_are_validated() {
        let call = |kind: &str, value: &str| {
            format!(
                "<|open|>call tool=\"lookup\" index=\"1\"<|sep|><|open|>argument key=\"x\" type=\"{kind}\"<|sep|>{value}<|close|>argument<|sep|>{CALL_CLOSE}"
            )
        };
        for (kind, value) in [
            ("number", "false"),
            ("array", "{}"),
            ("object", "[]"),
            ("null", "0"),
            ("unknown", "1"),
        ] {
            assert!(parse_call(&call(kind, value)).is_err());
        }
        assert!(parse_call(&call("number", "3").replace("lookup", "")).is_err());
        assert_eq!(
            parse_call(&call("string", "&quot;literal\"")).unwrap().1,
            "{\"x\":\"&quot;literal\\\"\"}"
        );
    }

    #[test]
    fn complete_calls_require_tool_parsing_to_be_enabled() {
        let mut parser = XtmlOutput::new(
            OutputConfig {
                structured: false,
                start: crate::output::tagged::OutputStart::Content,
                tools: vec![],
            },
            vec![],
        );
        assert!(
            parser
                .push_encoded(concat!(
                    "<|close|>response<|sep|><|open|>tools<|sep|>",
                    "<|open|>call tool=\"lookup\" index=\"1\"<|sep|>",
                    "<|close|>call<|sep|><|close|>tools<|sep|>"
                ))
                .unwrap_err()
                .to_string()
                .contains("tool calling is disabled")
        );
    }

    #[test]
    fn output_limits_allow_incomplete_tools_but_eos_rejects_them() {
        for cause in [
            Termination::OutputLimit,
            Termination::UserStop,
            Termination::Eos,
        ] {
            let mut parser = XtmlOutput::new(
                OutputConfig {
                    structured: false,
                    start: crate::output::tagged::OutputStart::Content,
                    tools: vec![],
                },
                vec![],
            );
            parser
                .push_encoded("<|close|>response<|sep|><|open|>tools<|sep|><|open|>call")
                .unwrap();
            assert_eq!(parser.finish(cause).is_err(), cause == Termination::Eos);
        }
    }

    #[test]
    fn non_json_typed_arguments_are_retained_as_strings() {
        let call = |args: &str| {
            format!("<|open|>call tool=\"lookup\" index=\"1\"<|sep|>{args}{CALL_CLOSE}")
        };
        let arg = |key: &str, kind: &str, value: &str| {
            format!(
                "<|open|>argument key=\"{key}\" type=\"{kind}\"<|sep|>{value}<|close|>argument<|sep|>"
            )
        };
        for (kind, raw) in [
            ("number", "12px"),
            ("boolean", "yes"),
            ("object", r#"{"cmd":"echo "hi""}"#),
            ("object", r#"{"path":"C:\users\app"}"#),
            ("array", "[1, 2"),
            ("null", ""),
        ] {
            let (name, args, index) = parse_call(&call(&arg("x", kind, raw))).unwrap();
            assert_eq!(name, "lookup");
            assert_eq!(index, 1);
            let parsed: Value = serde_json::from_str(&args).unwrap();
            assert_eq!(parsed, json!({"x": raw}), "kind={kind} raw={raw:?}");
        }

        // Mix valid typed values, malformed non-JSON typed values across all five non-string
        // XTML kinds, and a following string argument across every character split and
        // character-by-character streaming.
        let body = format!(
            concat!(
                "<|close|>response<|sep|><|open|>tools<|sep|>{}",
                "<|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>"
            ),
            call(&format!(
                "{}{}{}{}{}{}{}{}{}{}",
                arg("ok_num", "number", "42"),
                arg("bad_num", "number", "42px"),
                arg("ok_bool", "boolean", "true"),
                arg("bad_bool", "boolean", "yes"),
                arg("bad_obj", "object", r#"{"cmd":"echo "hi""}"#),
                arg("bad_arr", "array", "[1, 2"),
                arg("ok_null", "null", "null"),
                arg("bad_null", "null", ""),
                arg("bad_escape", "object", r#"{"p":"C:\users\app"}"#),
                arg("tail", "string", "after &amp; ok"),
            ))
        );
        let expected = json!({
            "ok_num": 42,
            "bad_num": "42px",
            "ok_bool": true,
            "bad_bool": "yes",
            "bad_obj": r#"{"cmd":"echo "hi""}"#,
            "bad_arr": "[1, 2",
            "ok_null": null,
            "bad_null": "",
            "bad_escape": r#"{"p":"C:\users\app"}"#,
            "tail": "after & ok",
        });
        let run = |chunks: Vec<&str>| {
            let mut parser = XtmlOutput::new(
                OutputConfig {
                    structured: false,
                    start: crate::output::tagged::OutputStart::Content,
                    tools: vec![json!({"function":{"name":"lookup"}})],
                },
                vec![],
            );
            let mut output = Accumulator::new("request".into());
            for chunk in chunks {
                output.apply(parser.push_encoded(chunk).unwrap()).unwrap();
            }
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let message = output.message();
            assert_eq!(message["tool_calls"].as_array().unwrap().len(), 1);
            serde_json::from_str::<Value>(
                message["tool_calls"][0]["function"]["arguments"]
                    .as_str()
                    .unwrap(),
            )
            .unwrap()
        };

        assert_eq!(run(vec![&body]), expected);
        for split in body.char_indices().map(|(offset, _)| offset) {
            assert_eq!(run(vec![&body[..split], &body[split..]]), expected);
        }
        let chars: Vec<&str> = body
            .char_indices()
            .map(|(i, c)| &body[i..i + c.len_utf8()])
            .collect();
        assert_eq!(run(chars), expected);
    }

    #[test]
    fn non_json_typed_arguments_preserve_literal_markers_through_token_framing() {
        let markers = [(101, "<|open|>"), (102, "<|close|>"), (103, "<|sep|>")];
        let mut parser = XtmlOutput::new(
            OutputConfig {
                structured: false,
                start: crate::output::tagged::OutputStart::Content,
                tools: vec![json!({"function":{"name":"run"}})],
            },
            markers
                .iter()
                .map(|(id, text)| (*id, (*text).into()))
                .collect(),
        );
        let mut output = Accumulator::new("request".into());
        let mut push = |control: Option<u32>, text: &str| {
            if let Some(id) = control {
                output
                    .apply(parser.push(Input::Token(id)).unwrap())
                    .unwrap();
            }
            output
                .apply(parser.push(Input::Text(text)).unwrap())
                .unwrap();
        };

        // Close response, open tools, open call.
        push(Some(102), "<|close|>");
        push(None, "response");
        push(Some(103), "<|sep|>");
        push(Some(101), "<|open|>");
        push(None, "tools");
        push(Some(103), "<|sep|>");
        push(Some(101), "<|open|>");
        push(None, r#"call tool="run" index="1""#);
        push(Some(103), "<|sep|>");

        // Malformed object argument containing literal `<`, `&`, and `<|close|>argument<|sep|>`.
        let literal_malformed = r#"{"cmd":"a < b && echo "hi" <|close|>argument<|sep|>"}"#;
        push(Some(101), "<|open|>");
        push(None, r#"argument key="spec" type="object""#);
        push(Some(103), "<|sep|>");
        push(None, literal_malformed);
        push(Some(102), "<|close|>");
        push(None, "argument");
        push(Some(103), "<|sep|>");

        // Trailing string argument to verify stream framing stays intact.
        push(Some(101), "<|open|>");
        push(None, r#"argument key="note" type="string""#);
        push(Some(103), "<|sep|>");
        push(None, "done");
        push(Some(102), "<|close|>");
        push(None, "argument");
        push(Some(103), "<|sep|>");

        // Close call, tools, message.
        push(Some(102), "<|close|>");
        push(None, "call");
        push(Some(103), "<|sep|>");
        push(Some(102), "<|close|>");
        push(None, "tools");
        push(Some(103), "<|sep|>");
        push(Some(102), "<|close|>");
        push(None, "message");
        push(Some(103), "<|sep|>");

        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        let message = output.message();
        let args: Value = serde_json::from_str(
            message["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(args, json!({"spec": literal_malformed, "note": "done"}));
    }

    #[test]
    fn non_json_retention_still_rejects_unknown_type_duplicates_and_bad_json_doc() {
        let call = |args: &str| {
            format!("<|open|>call tool=\"lookup\" index=\"1\"<|sep|>{args}{CALL_CLOSE}")
        };
        let arg = |key: &str, kind: &str, value: &str| {
            format!(
                "<|open|>argument key=\"{key}\" type=\"{kind}\"<|sep|>{value}<|close|>argument<|sep|>"
            )
        };
        // Unknown type with non-JSON text must still fail.
        assert!(parse_call(&call(&arg("x", "unknown", "not-json"))).is_err());
        // Duplicate keys must still fail even when values are retained non-JSON strings.
        assert!(
            parse_call(&call(&format!(
                "{}{}",
                arg("x", "object", "{bad"),
                arg("x", "number", "also-bad")
            )))
            .is_err()
        );
        // Invalid JSON in a whole `<|open|>json` argument document must still fail.
        let bad_doc = call("<|open|>json type=\"object\"<|sep|>{not-json}<|close|>json<|sep|>");
        assert!(
            parse_call(&bad_doc)
                .unwrap_err()
                .to_string()
                .contains("invalid XTML JSON arguments")
        );
    }

    /// Verbatim pre-optimization reference `XtmlOutput` for randomized differential parity.
    struct LegacyXtmlOutput {
        received: usize,
        spans: Vec<Option<std::ops::Range<usize>>>,
        channel: Channel,
        buffer: String,
        tools_enabled: bool,
        calls: usize,
        control_tokens: Vec<(u32, String)>,
        pending_controls: VecDeque<String>,
        pending_text: String,
    }

    impl LegacyXtmlOutput {
        fn escape(text: &str) -> String {
            text.replace('&', "&amp;").replace('<', "&lt;")
        }
        fn unescape(text: &str) -> String {
            text.replace("&lt;", "<").replace("&amp;", "&")
        }
        fn partial(text: &str, marker: &str) -> usize {
            (1..marker.len())
                .rev()
                .find(|&length| text.ends_with(&marker[..length]))
                .unwrap_or(0)
        }
        fn new(config: OutputConfig, control_tokens: Vec<(u32, String)>) -> Self {
            Self {
                received: 0,
                spans: vec![],
                channel: if config.start == crate::output::tagged::OutputStart::Reasoning {
                    Channel::Reasoning
                } else {
                    Channel::Response
                },
                buffer: String::new(),
                tools_enabled: !config.tools.is_empty(),
                calls: 0,
                control_tokens,
                pending_controls: VecDeque::new(),
                pending_text: String::new(),
            }
        }
        fn consumed_bytes(&self) -> usize {
            self.received
                - if matches!(self.channel, Channel::Response) {
                    Self::unescape(&self.buffer).len()
                } else {
                    0
                }
        }
        fn push(&mut self, input: Input<'_>) -> Result<Vec<Event>> {
            self.spans.clear();
            let text = match input {
                Input::Token(token) => {
                    if let Some((_, marker)) =
                        self.control_tokens.iter().find(|(id, _)| *id == token)
                    {
                        self.pending_controls.push_back(marker.clone());
                    }
                    return Ok(vec![]);
                }
                Input::Text(text) => text,
            };
            self.pending_text.push_str(text);
            let mut encoded = String::new();
            while let Some(marker) = self.pending_controls.front() {
                if let Some(index) = self.pending_text.find(marker) {
                    encoded.push_str(&Self::escape(&self.pending_text[..index]));
                    encoded.push_str(marker);
                    self.pending_text.drain(..index + marker.len());
                    self.pending_controls.pop_front();
                } else {
                    let visible =
                        self.pending_text.len() - Self::partial(&self.pending_text, marker);
                    encoded.push_str(&Self::escape(&self.pending_text[..visible]));
                    self.pending_text.drain(..visible);
                    break;
                }
            }
            if self.pending_controls.is_empty() {
                encoded.push_str(&Self::escape(&std::mem::take(&mut self.pending_text)));
            }
            self.push_encoded(&encoded)
        }
        fn push_encoded(&mut self, text: &str) -> Result<Vec<Event>> {
            self.received += Self::unescape(text).len();
            self.buffer.push_str(text);
            let mut events = Vec::new();
            loop {
                match self.channel {
                    Channel::Reasoning | Channel::Response => {
                        let reasoning = matches!(self.channel, Channel::Reasoning);
                        let close = if reasoning {
                            THINK_CLOSE
                        } else {
                            RESPONSE_CLOSE
                        };
                        let stray = (!reasoning)
                            .then(|| self.buffer.find(THINK_CLOSE))
                            .flatten();
                        let boundary = self.buffer.find(close);
                        let cut = match (boundary, stray) {
                            (Some(boundary), Some(stray)) => Some(boundary.min(stray)),
                            (boundary, stray) => boundary.or(stray),
                        };
                        let visible = cut.unwrap_or_else(|| {
                            let held = Self::partial(&self.buffer, close);
                            let held = if reasoning {
                                held
                            } else {
                                held.max(Self::partial(&self.buffer, THINK_CLOSE))
                            };
                            self.buffer.len() - held
                        });
                        let start = self.consumed_bytes();
                        let text: String = self.buffer.drain(..visible).collect();
                        if !text.is_empty() {
                            if !reasoning {
                                self.spans
                                    .push(Some(start..start + Self::unescape(&text).len()));
                            }
                            events.push(if reasoning {
                                Event::Reasoning(Self::unescape(&text))
                            } else {
                                Event::Content(Self::unescape(&text))
                            });
                        }
                        let Some(cut) = cut else {
                            break;
                        };
                        if stray == Some(cut) {
                            self.buffer.drain(..THINK_CLOSE.len());
                            continue;
                        }
                        self.buffer.drain(..close.len());
                        self.channel = Channel::Envelope;
                    }
                    Channel::Envelope => {
                        let trimmed = self.buffer.trim_start().len();
                        self.buffer.drain(..self.buffer.len() - trimmed);
                        let markers = [
                            (THINK_OPEN, Channel::Reasoning),
                            (RESPONSE_OPEN, Channel::Response),
                            (TOOLS_OPEN, Channel::Tools),
                            (MESSAGE_CLOSE, Channel::Closed),
                            ("<|end_of_msg|>", Channel::Closed),
                        ];
                        if let Some((marker, channel)) = markers
                            .iter()
                            .find(|(marker, _)| self.buffer.starts_with(marker))
                        {
                            self.buffer.drain(..marker.len());
                            self.channel = *channel;
                        } else if markers
                            .iter()
                            .any(|(marker, _)| marker.starts_with(&self.buffer))
                        {
                            break;
                        } else {
                            return Err(
                                "expected an XTML response, tools, or message delimiter".into()
                            );
                        }
                    }
                    Channel::Tools => {
                        if self.buffer.len() > 1024 * 1024
                            && Self::unescape(&self.buffer).len() > 1024 * 1024
                        {
                            return Err("XTML tool call exceeds the 1 MiB parser bound".into());
                        }
                        if self.buffer.starts_with(TOOLS_CLOSE) {
                            self.buffer.drain(..TOOLS_CLOSE.len());
                            self.channel = Channel::Envelope;
                            continue;
                        }
                        let Some(end) = self.buffer.find(CALL_CLOSE) else {
                            break;
                        };
                        let body: String = self.buffer.drain(..end + CALL_CLOSE.len()).collect();
                        if !self.tools_enabled {
                            return Err("tool calling is disabled without declared tools".into());
                        }
                        let (name, arguments, index) = parse_call(&body)?;
                        if index != self.calls + 1 {
                            return Err(
                                "XTML tool call indices must be consecutive and start at one"
                                    .into(),
                            );
                        }
                        events.extend([
                            Event::ToolBegin {
                                index: self.calls,
                                name,
                                id: None,
                            },
                            Event::ToolArguments {
                                index: self.calls,
                                text: arguments,
                            },
                            Event::ToolEnd { index: self.calls },
                        ]);
                        self.calls += 1;
                    }
                    Channel::Closed => {
                        if self.buffer == "<|end_of_msg|>" {
                            self.buffer.clear();
                            break;
                        }
                        if self.buffer.is_empty() || "<|end_of_msg|>".starts_with(&self.buffer) {
                            break;
                        }
                        return Err("unexpected content after the XTML message".into());
                    }
                }
            }
            Ok(events)
        }
        fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
            self.spans.clear();
            if matches!(cause, Termination::Cancelled | Termination::ExecutionError) {
                self.buffer.clear();
                self.pending_text.clear();
                self.pending_controls.clear();
                return Ok(Vec::new());
            }
            if matches!(self.channel, Channel::Tools | Channel::Envelope) {
                if cause == Termination::Eos
                    && (!self.buffer.is_empty() || matches!(self.channel, Channel::Tools))
                {
                    return Err("incomplete XTML output envelope".into());
                }
                self.buffer.clear();
                return Ok(Vec::new());
            }
            self.received += self.pending_text.len();
            self.buffer
                .push_str(&Self::escape(&std::mem::take(&mut self.pending_text)));
            self.pending_controls.clear();
            let start = self.consumed_bytes();
            let text = Self::unescape(&std::mem::take(&mut self.buffer));
            if text.is_empty() || matches!(self.channel, Channel::Closed) {
                Ok(Vec::new())
            } else {
                Ok(vec![if matches!(self.channel, Channel::Reasoning) {
                    Event::Reasoning(text)
                } else {
                    self.spans.push(Some(start..start + text.len()));
                    Event::Content(text)
                }])
            }
        }
    }

    #[test]
    fn escape_unescape_and_partial_match_legacy_identically() {
        let samples = [
            "",
            "plain ascii text",
            "a < b & c > d",
            "&lt;&amp;&amp;lt;&amp;&lt;&quot;&amp;quot;",
            "東京 & <tag> &lt; &amp; <|close|>think<|sep|>",
            "&&&&<<<<&lt;&lt;&amp;&amp;",
            "<|close|>res",
            "prefix <|close|>call<|sep",
        ];
        for &s in &samples {
            let mut esc = String::new();
            escape_into(s, &mut esc);
            assert_eq!(esc, LegacyXtmlOutput::escape(s), "escape({s:?})");
            assert_eq!(
                unescape_cow(s).as_ref(),
                LegacyXtmlOutput::unescape(s),
                "unescape({s:?})"
            );
            assert_eq!(
                unescaped_len(s),
                LegacyXtmlOutput::unescape(s).len(),
                "unescaped_len({s:?})"
            );
            assert_eq!(
                unescape_attr_cow(s).as_ref(),
                s.replace("&quot;", "\"").replace("&amp;", "&"),
                "unescape_attr({s:?})"
            );
            for &m in &[
                THINK_CLOSE,
                RESPONSE_CLOSE,
                TOOLS_CLOSE,
                CALL_CLOSE,
                MESSAGE_CLOSE,
            ] {
                assert_eq!(partial(s, m), LegacyXtmlOutput::partial(s, m));
            }
        }
    }

    #[test]
    fn differential_parity_against_legacy_xtml_across_all_splits_and_escapes() {
        let controls = vec![
            (1, "<|open|>".into()),
            (2, "<|close|>".into()),
            (3, "<|sep|>".into()),
        ];
        let cfg = OutputConfig {
            structured: false,
            start: crate::output::tagged::OutputStart::Reasoning,
            tools: vec![json!({"function":{"name":"lookup"}})],
        };
        // Feed token-gated markers mixed with literal `<`, `&`, `&lt;`, `&amp;`, UTF-8,
        // stray think-close, typed + JSON tool calls, and every Termination variant.
        let steps: Vec<(Option<u32>, &str)> = vec![
            (None, "Plan: a < b & c &lt; &amp; 東京 "),
            (None, "<|close|>think<|sep|> literal!"),
            (Some(2), "<|close|>"),
            (None, "think"),
            (Some(3), "<|sep|>"),
            (Some(1), "<|open|>"),
            (None, "response"),
            (Some(3), "<|sep|>"),
            (None, "Answer: 1 < 2 & 3 > 2 &amp;lt; "),
            (Some(2), "<|close|>"),
            (None, "think"),
            (Some(3), "<|sep|>"),
            (None, "after stray think close "),
            (Some(2), "<|close|>"),
            (None, "response"),
            (Some(3), "<|sep|>"),
            (Some(1), "<|open|>"),
            (None, "tools"),
            (Some(3), "<|sep|>"),
            (Some(1), "<|open|>"),
            (None, "call tool=\"lookup\" index=\"1\""),
            (Some(3), "<|sep|>"),
            (Some(1), "<|open|>"),
            (None, "argument key=\"q\" type=\"string\""),
            (Some(3), "<|sep|>"),
            (None, "x < y & z &lt; 東京"),
            (Some(2), "<|close|>"),
            (None, "argument"),
            (Some(3), "<|sep|>"),
            (Some(2), "<|close|>"),
            (None, "call"),
            (Some(3), "<|sep|>"),
            (Some(2), "<|close|>"),
            (None, "tools"),
            (Some(3), "<|sep|>"),
            (Some(2), "<|close|>"),
            (None, "message"),
            (Some(3), "<|sep|>"),
        ];

        for chunk_chars in [1usize, 2, 3, 7, 19] {
            for cause in [
                Termination::Eos,
                Termination::OutputLimit,
                Termination::Cancelled,
            ] {
                let mut fast = XtmlOutput::new(cfg.clone(), controls.clone());
                let mut legacy = LegacyXtmlOutput::new(cfg.clone(), controls.clone());
                for &(tok, text) in &steps {
                    if let Some(id) = tok {
                        let a = fast.push(Input::Token(id)).unwrap();
                        let b = legacy.push(Input::Token(id)).unwrap();
                        assert_eq!(a, b);
                    }
                    let mut start = 0usize;
                    let indices: Vec<usize> = text
                        .char_indices()
                        .map(|(i, _)| i)
                        .chain([text.len()])
                        .collect();
                    let mut pos = 0usize;
                    while pos + 1 < indices.len() {
                        let next_pos = (pos + chunk_chars).min(indices.len() - 1);
                        let end = indices[next_pos];
                        let piece = &text[start..end];
                        let a = fast.push(Input::Text(piece)).unwrap();
                        let b = legacy.push(Input::Text(piece)).unwrap();
                        assert_eq!(a, b, "events mismatch chunk={chunk_chars}");
                        assert_eq!(fast.content_spans(), legacy.spans, "spans mismatch");
                        assert_eq!(
                            fast.consumed_bytes(),
                            legacy.consumed_bytes(),
                            "consumed_bytes mismatch"
                        );
                        start = end;
                        pos = next_pos;
                    }
                }
                let fa = fast.finish(cause).unwrap();
                let fb = legacy.finish(cause).unwrap();
                assert_eq!(fa, fb);
                assert_eq!(fast.content_spans(), legacy.spans);
                assert_eq!(fast.consumed_bytes(), legacy.consumed_bytes());
            }
        }

        // Also verify `push_encoded` with arbitrary mid-entity splits (`&l` + `t;`, `&am` + `p;`).
        let encoded_stream = "a &lt; b &amp; c <|close|>think<|sep|><|open|>response<|sep|>r &lt; &amp;lt; x<|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool=\"lookup\" index=\"1\"<|sep|><|open|>argument key=\"k\" type=\"string\"<|sep|>v &lt; &amp;<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>";
        for split in encoded_stream.char_indices().map(|(i, _)| i) {
            let mut fast = XtmlOutput::new(cfg.clone(), vec![]);
            let mut legacy = LegacyXtmlOutput::new(cfg.clone(), vec![]);
            assert_eq!(
                fast.push_encoded(&encoded_stream[..split]).unwrap(),
                legacy.push_encoded(&encoded_stream[..split]).unwrap()
            );
            assert_eq!(fast.consumed_bytes(), legacy.consumed_bytes());
            assert_eq!(fast.content_spans(), legacy.spans);
            assert_eq!(
                fast.push_encoded(&encoded_stream[split..]).unwrap(),
                legacy.push_encoded(&encoded_stream[split..]).unwrap()
            );
            assert_eq!(fast.consumed_bytes(), legacy.consumed_bytes());
            assert_eq!(fast.content_spans(), legacy.spans);
            assert_eq!(
                fast.finish(Termination::Eos).unwrap(),
                legacy.finish(Termination::Eos).unwrap()
            );
            assert_eq!(fast.consumed_bytes(), legacy.consumed_bytes());
        }
    }

    #[test]
    fn xtml_64kib_tool_call_streams_linearly_and_enforces_1mib_bound() {
        let controls = vec![
            (1, "<|open|>".into()),
            (2, "<|close|>".into()),
            (3, "<|sep|>".into()),
        ];
        let cfg = OutputConfig {
            structured: false,
            start: crate::output::tagged::OutputStart::Content,
            tools: vec![json!({"function":{"name":"write_file"}})],
        };
        let mut parser = XtmlOutput::new(cfg.clone(), controls.clone());
        for &(tok, text) in &[
            (Some(2), "<|close|>"),
            (None, "response"),
            (Some(3), "<|sep|>"),
            (Some(1), "<|open|>"),
            (None, "tools"),
            (Some(3), "<|sep|>"),
            (Some(1), "<|open|>"),
            (None, "call tool=\"write_file\" index=\"1\""),
            (Some(3), "<|sep|>"),
            (Some(1), "<|open|>"),
            (None, "argument key=\"body\" type=\"string\""),
            (Some(3), "<|sep|>"),
        ] {
            if let Some(id) = tok {
                parser.push(Input::Token(id)).unwrap();
            }
            parser.push(Input::Text(text)).unwrap();
        }
        // Stream 64 KiB in 4-byte chunks including UTF-8 and `<`/`&` bytes.
        let unit = "a<b&";
        for _ in 0..16_384 {
            assert!(parser.push(Input::Text(unit)).unwrap().is_empty());
        }
        let mut events = Vec::new();
        for &(tok, text) in &[
            (Some(2), "<|close|>"),
            (None, "argument"),
            (Some(3), "<|sep|>"),
            (Some(2), "<|close|>"),
            (None, "call"),
            (Some(3), "<|sep|>"),
        ] {
            if let Some(id) = tok {
                events.extend(parser.push(Input::Token(id)).unwrap());
            }
            events.extend(parser.push(Input::Text(text)).unwrap());
        }
        assert_eq!(events.len(), 3);
        let Event::ToolArguments { text: args, .. } = &events[1] else {
            panic!("expected ToolArguments");
        };
        let parsed: Value = serde_json::from_str(args).unwrap();
        assert_eq!(parsed["body"].as_str().unwrap().len(), 65_536);

        // Escaped `>` 1 MiB encoded length whose unescaped length stays <= 1 MiB must succeed,
        // while unescaped > 1 MiB must error cleanly.
        let mut bounded = XtmlOutput::new(cfg, controls);
        bounded
            .push_encoded("<|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool=\"write_file\" index=\"1\"<|sep|>")
            .unwrap();
        // 300k `<` bytes escape to 1.2 MB encoded, but only 300 KiB unescaped -> allowed!
        let lt_chunk = "<".repeat(4096);
        for _ in 0..75 {
            bounded.push(Input::Text(&lt_chunk)).unwrap();
        }
        assert!(bounded.buffer.len() > 1024 * 1024);
        assert!(bounded.buffer_unescaped_len <= 1024 * 1024);
        // Pushing 800 KiB more plain text crosses 1 MiB unescaped -> rejected.
        let plain_chunk = "x".repeat(8192);
        let mut hit_err = false;
        for _ in 0..110 {
            if bounded.push(Input::Text(&plain_chunk)).is_err() {
                hit_err = true;
                break;
            }
        }
        assert!(hit_err, "unescaped > 1 MiB tool call must fail");
    }

    #[test]
    #[ignore = "release-only host microbenchmark for copied-binary A/B verification"]
    fn bench_xtml_streaming_and_tool_calls() {
        use std::hint::black_box;
        use std::time::Instant;

        fn fnv_mix(h: u64, bytes: &[u8]) -> u64 {
            let mut x = h;
            for &b in bytes {
                x = (x ^ u64::from(b)).wrapping_mul(0x1000_0000_01b3);
            }
            x
        }
        fn hash_events(mut h: u64, events: &[Event]) -> u64 {
            for ev in events {
                match ev {
                    Event::Reasoning(s) => h = fnv_mix(h ^ 1, s.as_bytes()),
                    Event::Content(s) => h = fnv_mix(h ^ 2, s.as_bytes()),
                    Event::ToolBegin { index, name, .. } => {
                        h = fnv_mix(h ^ (*index as u64).wrapping_mul(31), name.as_bytes());
                    }
                    Event::ToolArguments { index, text } => {
                        h = fnv_mix(h ^ (*index as u64).wrapping_mul(37), text.as_bytes());
                    }
                    Event::ToolEnd { index } => h ^= (*index as u64).wrapping_mul(41),
                    _ => {}
                }
            }
            h
        }

        let controls = vec![
            (1, "<|open|>".into()),
            (2, "<|close|>".into()),
            (3, "<|sep|>".into()),
        ];
        let cfg_resp = OutputConfig {
            structured: false,
            start: crate::output::tagged::OutputStart::Content,
            tools: vec![json!({"function":{"name":"write_file"}})],
        };
        let cfg_reason = OutputConfig {
            structured: false,
            start: crate::output::tagged::OutputStart::Reasoning,
            tools: vec![json!({"function":{"name":"write_file"}})],
        };

        // 1. Steady 4,000-token response stream (4-byte ASCII tokens).
        let run_steady_resp = || -> u64 {
            let mut p = XtmlOutput::new(cfg_resp.clone(), controls.clone());
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for _ in 0..4_000 {
                let ev = p.push(Input::Text("tok ")).unwrap();
                h = hash_events(h, &ev);
            }
            let ev = p.finish(Termination::Eos).unwrap();
            hash_events(h, &ev)
        };
        // 2. Reasoning + response 4,000-token stream with `<` & `&` characters.
        let run_reason_resp = || -> u64 {
            let mut p = XtmlOutput::new(cfg_reason.clone(), controls.clone());
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for _ in 0..2_000 {
                let ev = p.push(Input::Text("a<b&")).unwrap();
                h = hash_events(h, &ev);
            }
            for &(tok, t) in &[
                (Some(2), "<|close|>"),
                (None, "think"),
                (Some(3), "<|sep|>"),
                (Some(1), "<|open|>"),
                (None, "response"),
                (Some(3), "<|sep|>"),
            ] {
                if let Some(id) = tok {
                    p.push(Input::Token(id)).unwrap();
                }
                let ev = p.push(Input::Text(t)).unwrap();
                h = hash_events(h, &ev);
            }
            for _ in 0..2_000 {
                let ev = p.push(Input::Text("out ")).unwrap();
                h = hash_events(h, &ev);
            }
            let ev = p.finish(Termination::Eos).unwrap();
            hash_events(h, &ev)
        };
        // 3. 16 KiB tool call in 4-byte chunks.
        let run_tool_chunks = |chunks: usize| -> u64 {
            let mut p = XtmlOutput::new(cfg_resp.clone(), controls.clone());
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &(tok, t) in &[
                (Some(2), "<|close|>"),
                (None, "response"),
                (Some(3), "<|sep|>"),
                (Some(1), "<|open|>"),
                (None, "tools"),
                (Some(3), "<|sep|>"),
                (Some(1), "<|open|>"),
                (None, "call tool=\"write_file\" index=\"1\""),
                (Some(3), "<|sep|>"),
                (Some(1), "<|open|>"),
                (None, "argument key=\"code\" type=\"string\""),
                (Some(3), "<|sep|>"),
            ] {
                if let Some(id) = tok {
                    p.push(Input::Token(id)).unwrap();
                }
                let ev = p.push(Input::Text(t)).unwrap();
                h = hash_events(h, &ev);
            }
            for _ in 0..chunks {
                let ev = p.push(Input::Text("line")).unwrap();
                h = hash_events(h, &ev);
            }
            for &(tok, t) in &[
                (Some(2), "<|close|>"),
                (None, "argument"),
                (Some(3), "<|sep|>"),
                (Some(2), "<|close|>"),
                (None, "call"),
                (Some(3), "<|sep|>"),
                (Some(2), "<|close|>"),
                (None, "tools"),
                (Some(3), "<|sep|>"),
                (Some(2), "<|close|>"),
                (None, "message"),
                (Some(3), "<|sep|>"),
            ] {
                if let Some(id) = tok {
                    p.push(Input::Token(id)).unwrap();
                }
                let ev = p.push(Input::Text(t)).unwrap();
                h = hash_events(h, &ev);
            }
            let ev = p.finish(Termination::Eos).unwrap();
            hash_events(h, &ev)
        };

        let cases: Vec<(&str, usize, Box<dyn Fn() -> u64>)> = vec![
            ("steady_response_4k_tok", 200, Box::new(run_steady_resp)),
            ("reason_and_resp_4k_escaped", 200, Box::new(run_reason_resp)),
            (
                "tool_call_16kib_4b",
                100,
                Box::new(move || run_tool_chunks(4_096)),
            ),
            (
                "tool_call_64kib_4b",
                15,
                Box::new(move || run_tool_chunks(16_384)),
            ),
        ];
        for (name, iters, f) in cases {
            let hash = f();
            for _ in 0..3 {
                black_box(f());
            }
            let start = Instant::now();
            let mut sink = 0u64;
            for _ in 0..iters {
                sink ^= black_box(f());
            }
            let us = start.elapsed().as_secs_f64() * 1e6 / iters as f64;
            eprintln!("BENCH {name}: {us:.3} us/stream hash=0x{hash:016x} sink=0x{sink:016x}");
        }
    }
}
