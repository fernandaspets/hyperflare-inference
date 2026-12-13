/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Recipient headers with internal message boundaries and ATEM function arguments.

use super::{Event, Input, Termination, tagged::OutputConfig};
use crate::Result;
use serde_json::{Map, Value};
use std::borrow::Cow;
use std::collections::VecDeque;

const START: &str = "<|start|>";
const MESSAGE: &str = "<|message|>";
const END: &str = "<|eom|>";
const TURN_END: &str = "<|eot|>";

#[derive(Clone, Copy)]
enum State {
    Header,
    Reasoning,
    Content,
    Tool,
    Closed,
}

pub struct RecipientOutput {
    buffer: String,
    buffer_unescaped_len: usize,
    buffer_has_amp: bool,
    scan_pos: usize,
    header: String,
    state: State,
    tools: Vec<Value>,
    calls: usize,
    recipient: Option<String>,
    received: usize,
    spans: Vec<Option<std::ops::Range<usize>>>,
    control_tokens: Vec<(u32, String)>,
    pending_controls: VecDeque<String>,
    pending_text: String,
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
        let (repl, step) = if bytes[i] == b'&' {
            ("&amp;", 1usize)
        } else if bytes[i] == b'<' && i + 1 < bytes.len() && bytes[i + 1] == b'|' {
            ("&lt;|", 2usize)
        } else {
            i += 1;
            continue;
        };
        if i > start {
            out.push_str(&text[start..i]);
        }
        out.push_str(repl);
        i += step;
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
            if tail.starts_with(b"&lt;|") {
                len -= 3;
                i += 5;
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
            let (repl, step) = if tail.starts_with(b"&lt;|") {
                ("<|", 5usize)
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

impl RecipientOutput {
    pub fn new(config: OutputConfig, control_tokens: Vec<(u32, String)>) -> Self {
        Self {
            buffer: String::new(),
            buffer_unescaped_len: 0,
            buffer_has_amp: false,
            scan_pos: 0,
            header: if config.start == super::tagged::OutputStart::RecipientFrame {
                String::new()
            } else {
                "assistant".into()
            },
            state: match config.start {
                super::tagged::OutputStart::RecipientHeader
                | super::tagged::OutputStart::RecipientFrame => State::Header,
                super::tagged::OutputStart::Reasoning => State::Reasoning,
                super::tagged::OutputStart::Content => State::Content,
                super::tagged::OutputStart::ToolBody => State::Tool,
            },
            tools: config.tools,
            calls: 0,
            recipient: None,
            received: 0,
            spans: vec![],
            control_tokens,
            pending_controls: VecDeque::new(),
            pending_text: String::new(),
        }
    }
    pub fn reasoning_open(&self) -> bool {
        matches!(self.state, State::Reasoning)
    }

    pub fn content_spans(&self) -> Vec<Option<std::ops::Range<usize>>> {
        self.spans.clone()
    }
    pub fn consumed_bytes(&self) -> usize {
        debug_assert_eq!(self.buffer_unescaped_len, unescaped_len(&self.buffer));
        self.received
            .saturating_sub(self.buffer_unescaped_len + self.pending_text.len())
    }

    #[inline]
    fn clear_buffer(&mut self) {
        self.buffer.clear();
        self.buffer_unescaped_len = 0;
        self.buffer_has_amp = false;
        self.scan_pos = 0;
    }

    /// Adjusts `buffer_unescaped_len` for any `&lt;|` or `&amp;` entity formed across `old_len`.
    #[inline]
    fn adjust_unescaped_seam_after_append(&mut self, old_len: usize) {
        if !self.buffer_has_amp || old_len == 0 {
            return;
        }
        let bytes = self.buffer.as_bytes();
        let scan_start = old_len.saturating_sub(4);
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
        let new_tail = &bytes[pos..];
        if new_tail.starts_with(b"&lt;|") {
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
        self.buffer_unescaped_len += raw.len();
        self.adjust_unescaped_seam_after_append(old_len);
        if self.buffer.len() > old_len + raw.len() {
            self.buffer_has_amp = true;
        }
    }

    #[inline]
    fn append_control_marker(&mut self, marker: &str) {
        if marker.is_empty() {
            return;
        }
        let old_len = self.buffer.len();
        let has_amp = marker.as_bytes().contains(&b'&');
        let frag_unesc = if has_amp {
            unescaped_len(marker)
        } else {
            marker.len()
        };
        self.buffer.push_str(marker);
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
        let mut split_fix = 0usize;
        let bytes = self.buffer.as_bytes();
        let scan_start = n.saturating_sub(4);
        let mut idx = n;
        while idx > scan_start {
            idx -= 1;
            if bytes[idx] == b'&' {
                let tail = &bytes[idx..];
                if tail.starts_with(b"&lt;|") && idx + 5 > n {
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
        // Fast path: steady-state Reasoning/Content streaming with no queued control
        // tokens, empty staging buffers, and no trailing bare `<`. Escaped ordinary
        // text never contains `<|`, so when `!text.ends_with('<')` it cannot match or
        // partially match `<|eom|>` / `<|eot|>` and round-trips through `escape` ->
        // `unescape` verbatim with zero intermediate allocations.
        if self.pending_controls.is_empty()
            && self.pending_text.is_empty()
            && self.buffer.is_empty()
            && matches!(self.state, State::Reasoning | State::Content)
            && !text.ends_with('<')
        {
            if text.is_empty() {
                return Ok(Vec::new());
            }
            let start = self.received;
            self.received += text.len();
            let owned = text.to_owned();
            return Ok(vec![if matches!(self.state, State::Reasoning) {
                Event::Reasoning(owned)
            } else {
                self.spans.push(Some(start..start + text.len()));
                Event::Content(owned)
            }]);
        }

        self.received += text.len();
        if self.pending_controls.is_empty() {
            if !self.pending_text.is_empty() {
                let pending = std::mem::take(&mut self.pending_text);
                self.append_raw_escaped(&pending);
                self.pending_text = pending;
                self.pending_text.clear();
            }
            self.append_raw_escaped(text);
            return self.drain(false);
        }

        self.pending_text.push_str(text);
        while let Some(marker) = self.pending_controls.front() {
            if let Some(at) = self.pending_text.find(marker.as_str()) {
                let marker_len = marker.len();
                if at > 0 {
                    let old_len = self.buffer.len();
                    escape_into(&self.pending_text[..at], &mut self.buffer);
                    self.buffer_unescaped_len += at;
                    self.adjust_unescaped_seam_after_append(old_len);
                    if self.buffer.len() > old_len + at {
                        self.buffer_has_amp = true;
                    }
                }
                let marker_str = self.pending_controls.pop_front().expect("checked front");
                self.append_control_marker(&marker_str);
                self.pending_text.drain(..at + marker_len);
            } else {
                let visible = self.pending_text.len() - partial(&self.pending_text, marker);
                if visible > 0 {
                    let old_len = self.buffer.len();
                    escape_into(&self.pending_text[..visible], &mut self.buffer);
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
        self.drain(false)
    }
    fn drain(&mut self, finishing: bool) -> Result<Vec<Event>> {
        debug_assert_eq!(self.buffer_unescaped_len, unescaped_len(&self.buffer));
        let mut events = vec![];
        loop {
            match self.state {
                State::Header => {
                    let search_from = self.scan_pos.min(self.buffer.len());
                    let Some(rel_at) = self.buffer[search_from..].find(MESSAGE) else {
                        if self.buffer.len() + self.header.len() > 1 << 20 {
                            return Err("recipient header exceeds the 1 MiB parser bound".into());
                        }
                        let next_pos = self.buffer.len().saturating_sub(MESSAGE.len() - 1);
                        self.scan_pos = floor_char_boundary(&self.buffer, next_pos);
                        break;
                    };
                    let at = search_from + rel_at;
                    if self.buffer.starts_with(START) {
                        self.header.clear();
                    }
                    let decoded_hdr = unescape_cow(&self.buffer[..at]);
                    self.header.push_str(decoded_hdr.as_ref());
                    self.drain_buffer_prefix(at + MESSAGE.len());
                    self.scan_pos = 0;
                    let header = self.header.strip_prefix(START).unwrap_or(&self.header);
                    let header = header
                        .strip_prefix("assistant")
                        .ok_or("recipient frame requires assistant role")?;
                    let recipient = header.trim().strip_prefix("to=").unwrap_or("user").trim();
                    self.recipient = None;
                    if !matches!(recipient, "self" | "user" | "commentary") {
                        if self.tools.is_empty()
                            || (recipient != "tool"
                                && !self
                                    .tools
                                    .iter()
                                    .any(|tool| tool["function"]["name"] == recipient))
                        {
                            return Err("recipient names an unavailable tool".into());
                        }
                        if recipient != "tool" {
                            self.recipient = Some(recipient.to_owned());
                        }
                    }
                    self.state = match recipient {
                        "self" => State::Reasoning,
                        "user" | "commentary" => State::Content,
                        "" => return Err("recipient header is empty".into()),
                        _ => State::Tool,
                    };
                    self.header.clear();
                }
                State::Tool => {
                    if self.buffer.len() > 1 << 20 {
                        return Err("recipient tool call exceeds the 1 MiB parser bound".into());
                    }
                    let search_from = self.scan_pos.min(self.buffer.len());
                    let tail = &self.buffer[search_from..];
                    let boundary = match (tail.find(END), tail.find(TURN_END)) {
                        (Some(a), Some(b)) => {
                            if a <= b {
                                Some((search_from + a, END))
                            } else {
                                Some((search_from + b, TURN_END))
                            }
                        }
                        (Some(a), None) => Some((search_from + a, END)),
                        (None, Some(b)) => Some((search_from + b, TURN_END)),
                        (None, None) => None,
                    };
                    let Some((at, marker)) = boundary else {
                        let max_marker = END.len().max(TURN_END.len());
                        let next_pos = self.buffer.len().saturating_sub(max_marker - 1);
                        self.scan_pos = floor_char_boundary(&self.buffer, next_pos);
                        break;
                    };
                    let body = unescape_cow(&self.buffer[..at]);
                    let calls = self.parse_calls(body.as_ref())?;
                    for (name, arguments) in calls {
                        let index = self.calls;
                        self.calls += 1;
                        events.extend([
                            Event::ToolBegin {
                                index,
                                name,
                                id: None,
                            },
                            Event::ToolArguments {
                                index,
                                text: arguments,
                            },
                            Event::ToolEnd { index },
                        ]);
                    }
                    self.drain_buffer_prefix(at + marker.len());
                    self.scan_pos = 0;
                    self.state = if marker == TURN_END {
                        State::Closed
                    } else {
                        State::Header
                    };
                    continue;
                }
                State::Reasoning | State::Content => {
                    let has_lt = self.buffer.as_bytes().contains(&b'<');
                    let boundary = if !has_lt {
                        None
                    } else {
                        match (self.buffer.find(END), self.buffer.find(TURN_END)) {
                            (Some(a), Some(b)) => {
                                if a <= b {
                                    Some((a, END))
                                } else {
                                    Some((b, TURN_END))
                                }
                            }
                            (Some(a), None) => Some((a, END)),
                            (None, Some(b)) => Some((b, TURN_END)),
                            (None, None) => None,
                        }
                    };
                    let visible = boundary.map(|(at, _)| at).unwrap_or_else(|| {
                        if finishing || !has_lt {
                            self.buffer.len()
                        } else {
                            let held =
                                partial(&self.buffer, END).max(partial(&self.buffer, TURN_END));
                            self.buffer.len() - held
                        }
                    });
                    if visible > 0 {
                        let start = self.consumed_bytes();
                        let text = if self.buffer_has_amp {
                            unescape_cow(&self.buffer[..visible]).into_owned()
                        } else {
                            self.buffer[..visible].to_owned()
                        };
                        self.drain_buffer_prefix(visible);
                        if matches!(self.state, State::Reasoning) {
                            events.push(Event::Reasoning(text));
                        } else {
                            self.spans.push(Some(start..start + text.len()));
                            events.push(Event::Content(text));
                        }
                    }
                    if let Some((_, marker)) = boundary {
                        self.drain_buffer_prefix(marker.len());
                        self.scan_pos = 0;
                        self.state = if marker == TURN_END {
                            State::Closed
                        } else {
                            State::Header
                        };
                    } else {
                        break;
                    }
                }
                State::Closed => {
                    self.clear_buffer();
                    break;
                }
            }
        }
        debug_assert_eq!(self.buffer_unescaped_len, unescaped_len(&self.buffer));
        Ok(events)
    }
    fn parse_calls(&self, body: &str) -> Result<Vec<(String, String)>> {
        let calls = parse_atem(body, &self.tools)?;
        if calls.len() != 1 {
            return Err("recipient frames require exactly one ATEM invocation".into());
        }
        if calls.iter().any(|(name, _)| {
            self.recipient
                .as_ref()
                .is_some_and(|recipient| recipient != name)
                || !self
                    .tools
                    .iter()
                    .any(|tool| tool["function"]["name"] == *name)
        }) {
            return Err("ATEM invocation does not match its registered tool recipient".into());
        }
        Ok(calls)
    }

    pub fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
        self.spans.clear();
        if !self.pending_text.is_empty() {
            let pending = std::mem::take(&mut self.pending_text);
            self.append_raw_escaped(&pending);
            self.pending_text = pending;
            self.pending_text.clear();
        }
        self.pending_controls.clear();
        self.scan_pos = 0;
        let mut events = self.drain(true)?;
        if matches!(self.state, State::Tool) && cause == Termination::Eos {
            // EOS is suppressed before presentation, so it closes the final tool frame.
            let body = unescape_cow(&self.buffer);
            for (name, arguments) in self.parse_calls(body.as_ref())? {
                let index = self.calls;
                self.calls += 1;
                events.extend([
                    Event::ToolBegin {
                        index,
                        name,
                        id: None,
                    },
                    Event::ToolArguments {
                        index,
                        text: arguments,
                    },
                    Event::ToolEnd { index },
                ]);
            }
            self.clear_buffer();
        } else if matches!(self.state, State::Header)
            && !self.buffer.is_empty()
            && cause == Termination::Eos
        {
            return Err("unterminated recipient header".into());
        }
        Ok(events)
    }
}

#[inline]
fn attribute_cow(value: &str) -> Cow<'_, str> {
    let bytes = value.as_bytes();
    let mut i = 0usize;
    let mut out: Option<String> = None;
    let mut start = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'&' {
            let tail = &bytes[i..];
            let (repl, step) = if tail.starts_with(b"&quot;") {
                ("\"", 6usize)
            } else if tail.starts_with(b"&#39;") {
                ("'", 5usize)
            } else if tail.starts_with(b"&lt;") {
                ("<", 4usize)
            } else if tail.starts_with(b"&gt;") {
                (">", 4usize)
            } else if tail.starts_with(b"&amp;") {
                ("&", 5usize)
            } else {
                i += 1;
                continue;
            };
            let buf = out.get_or_insert_with(|| String::with_capacity(value.len()));
            if i > start {
                buf.push_str(&value[start..i]);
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
                buf.push_str(&value[start..]);
            }
            Cow::Owned(buf)
        }
        None => Cow::Borrowed(value),
    }
}

fn parse_atem(text: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
    let mut rest = text
        .trim()
        .strip_prefix("<atem:function_calls>")
        .ok_or("tool recipient requires ATEM function calls")?;
    let mut calls = vec![];
    loop {
        rest = rest.trim_start();
        if let Some(tail) = rest.strip_prefix("</atem:function_calls>") {
            if !tail.trim().is_empty() {
                return Err("unexpected content after ATEM calls".into());
            }
            break;
        }
        let tail = rest
            .strip_prefix("<atem:invoke name=\"")
            .ok_or("ATEM call requires invoke name")?;
        let (name, tail) = tail
            .split_once("\">")
            .ok_or("unterminated ATEM invoke name")?;
        let name = attribute_cow(name).into_owned();
        if name.is_empty() {
            return Err("ATEM function name is empty".into());
        }
        rest = tail;
        let function = tools
            .iter()
            .filter_map(|t| t.get("function"))
            .find(|f| f["name"] == name);
        let parameters = function.and_then(|f| f.get("parameters"));
        let properties = parameters.and_then(|p| p.get("properties"));
        let additional_properties = parameters
            .and_then(|p| p.get("additionalProperties"))
            .filter(|v| v.is_object() || v.as_bool() == Some(true));
        let mut args = Map::new();
        loop {
            rest = rest.trim_start();
            if let Some(tail) = rest.strip_prefix("</atem:invoke>") {
                rest = tail;
                break;
            }
            let tail = rest
                .strip_prefix("<atem:parameter name=\"")
                .ok_or("ATEM invoke requires parameter or closing tag")?;
            let (key, tail) = tail
                .split_once("\">")
                .ok_or("unterminated ATEM parameter name")?;
            let key = attribute_cow(key);
            if key.is_empty() || args.contains_key(key.as_ref()) {
                return Err("ATEM parameter names must be nonempty and unique".into());
            }
            let (raw, tail) = tail
                .split_once("</atem:parameter>")
                .ok_or("unterminated ATEM parameter")?;
            let schema = properties
                .and_then(|p| p.get(key.as_ref()))
                .or(additional_properties);
            let value = super::chatml::parameter_value(raw, schema)?;
            args.insert(key.into_owned(), value);
            rest = tail;
        }
        calls.push((
            name,
            serde_json::to_string(&args).map_err(|e| e.to_string())?,
        ));
    }
    if calls.is_empty() {
        return Err("ATEM block contains no calls".into());
    }
    Ok(calls)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::tagged::OutputStart;
    use serde_json::json;

    fn parser() -> RecipientOutput {
        parser_with_start(OutputStart::RecipientHeader)
    }

    fn parser_with_start(start: OutputStart) -> RecipientOutput {
        RecipientOutput::new(
            OutputConfig {
                structured: false,
                start,
                tools: vec![
                    json!({"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{
                "text":{"type":"string"},"n":{"type":"integer"},"ok":{"type":"boolean"},"list":{"type":"array","items":{"type":"integer"}},"obj":{"type":"object","properties":{"n":{"type":"integer"}}},"maybe":{"type":["string","null"]}}}}}),
                ],
            },
            vec![
                (1, START.into()),
                (2, MESSAGE.into()),
                (3, END.into()),
                (4, TURN_END.into()),
            ],
        )
    }

    fn feed(parser: &mut RecipientOutput, text: &str, split: usize) -> Vec<Event> {
        let mut events = vec![];
        // Token observations precede their decoded bytes, including a decoder
        // delta that completes several previously observed tokens.
        let mut at = 0;
        for (offset, _) in text.match_indices('<') {
            let id = [(1, START), (2, MESSAGE), (3, END), (4, TURN_END)]
                .into_iter()
                .find(|(_, marker)| text[offset..].starts_with(marker));
            if let Some((id, marker)) = id {
                for cut in [split, offset] {
                    if cut > at && cut <= offset {
                        events.extend(parser.push(Input::Text(&text[at..cut])).unwrap());
                        at = cut;
                    }
                }
                events.extend(parser.push(Input::Token(id)).unwrap());
                let end = offset + marker.len();
                if split > at && split < end {
                    events.extend(parser.push(Input::Text(&text[at..split])).unwrap());
                    at = split;
                }
                events.extend(parser.push(Input::Text(&text[at..end])).unwrap());
                at = end;
            }
        }
        if split > at {
            events.extend(parser.push(Input::Text(&text[at..split])).unwrap());
            at = split;
        }
        events.extend(parser.push(Input::Text(&text[at..])).unwrap());
        events.extend(parser.finish(Termination::Eos).unwrap());
        events
    }

    #[test]
    fn recipient_channels_and_calls_survive_every_utf8_split() {
        let text = concat!(
            " to=self<|message|>Plan café 世界<|eom|>",
            "<|start|>assistant to=commentary<|message|>Checking.\n<|eom|>",
            "<|start|>assistant to=lookup<|message|><atem:function_calls>\n<atem:invoke name=\"lookup\">\n",
            "<atem:parameter name=\"text\">  café 世界\n</atem:parameter>\n",
            "<atem:parameter name=\"n\">0003</atem:parameter>\n",
            "<atem:parameter name=\"ok\">true</atem:parameter>\n",
            "<atem:parameter name=\"list\">[1,2]</atem:parameter>\n",
            "<atem:parameter name=\"obj\">{\"n\":\"4\"}</atem:parameter>\n",
            "<atem:parameter name=\"maybe\">null</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls><|eom|>",
            "<|start|>assistant to=self<|message|>Done thinking.<|eom|>",
            "<|start|>assistant to=user<|message|>{\"answer\":\"世界\"}"
        );
        for split in text
            .char_indices()
            .map(|(at, _)| at)
            .chain(std::iter::once(text.len()))
        {
            let mut parser = parser();
            let events = feed(&mut parser, text, split);
            let content = events
                .iter()
                .filter_map(|e| {
                    if let Event::Content(s) = e {
                        Some(s.as_str())
                    } else {
                        None
                    }
                })
                .collect::<String>();
            let reasoning = events
                .iter()
                .filter_map(|e| {
                    if let Event::Reasoning(s) = e {
                        Some(s.as_str())
                    } else {
                        None
                    }
                })
                .collect::<String>();
            assert_eq!(content, "Checking.\n{\"answer\":\"世界\"}", "split {split}");
            assert_eq!(reasoning, "Plan café 世界Done thinking.", "split {split}");
            let args = events
                .iter()
                .find_map(|e| {
                    if let Event::ToolArguments { text, .. } = e {
                        Some(serde_json::from_str::<Value>(text).unwrap())
                    } else {
                        None
                    }
                })
                .unwrap();
            assert_eq!(
                args,
                json!({"text":"  café 世界\n","n":3,"ok":true,"list":[1,2],"obj":{"n":4},"maybe":null})
            );
            assert_eq!(
                events
                    .iter()
                    .filter(|e| matches!(e, Event::ToolBegin { .. }))
                    .count(),
                1
            );
        }
    }

    #[test]
    fn literal_boundary_spellings_do_not_close_content() {
        let mut parser = parser();
        parser.state = State::Content;
        let text = "Literal <|eom|><|start|>assistant to=self<|message|> text &amp; café";
        let events = parser.push(Input::Text(text)).unwrap();
        assert_eq!(events, vec![Event::Content(text.into())]);
        assert_eq!(parser.content_spans(), vec![Some(0..text.len())]);
    }

    #[test]
    fn final_tool_frame_closes_at_suppressed_eos() {
        let text = " to=lookup<|message|><atem:function_calls><atem:invoke name=\"lookup\"><atem:parameter name=\"text\">abc</atem:parameter></atem:invoke></atem:function_calls>";
        let events = feed(&mut parser(), text, text.len());
        assert!(
            events
                .iter()
                .any(|e| matches!(e, Event::ToolEnd { index: 0 }))
        );
    }

    #[test]
    fn incomplete_calls_fail_at_eos_and_remain_incomplete_at_limits() {
        for cause in [
            Termination::Eos,
            Termination::OutputLimit,
            Termination::Cancelled,
            Termination::ExecutionError,
            Termination::UserStop,
        ] {
            let mut parser = parser();
            parser.state = State::Tool;
            parser
                .push(Input::Text(
                    "<atem:function_calls><atem:invoke name=\"lookup\">",
                ))
                .unwrap();
            assert_eq!(parser.finish(cause).is_err(), cause == Termination::Eos);
        }
    }

    #[test]
    fn atem_attributes_decode_entities_and_preserve_scalar_strings() {
        let calls=parse_atem("<atem:function_calls><atem:invoke name=\"a&amp;&quot;&#39;&lt;&gt;\"><atem:parameter name=\"p&amp;\">  3\n</atem:parameter></atem:invoke></atem:function_calls>",&[]).unwrap();
        assert_eq!(calls[0].0, "a&\"'<>");
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].1).unwrap(),
            json!({"p&":"  3\n"})
        );
    }
    #[test]
    fn recipient_and_invocation_must_name_the_selected_tool() {
        for (recipient, invoke) in [("other", "lookup"), ("lookup", "other")] {
            let text = format!(
                " to={recipient}<|message|><atem:function_calls><atem:invoke name=\"{invoke}\"></atem:invoke></atem:function_calls>"
            );
            let mut parser = parser();
            let (header, body) = text.split_once(MESSAGE).unwrap();
            parser.push(Input::Text(header)).unwrap();
            parser.push(Input::Token(2)).unwrap();
            let header_result = parser.push(Input::Text(MESSAGE));
            if recipient == "other" {
                assert!(header_result.is_err());
            } else {
                header_result.unwrap();
                parser.push(Input::Text(body)).unwrap();
                assert!(parser.finish(Termination::Eos).is_err());
            }
        }
    }
    #[test]
    fn complete_assistant_frames_parse_after_a_closed_prompt() {
        let mut parser = parser_with_start(OutputStart::RecipientFrame);
        let events = feed(
            &mut parser,
            "<|start|>assistant to=self<|message|>Plan<|eom|><|start|>assistant to=user<|message|>Done",
            0,
        );
        assert_eq!(
            events,
            vec![
                Event::Reasoning("Plan".into()),
                Event::Content("Done".into())
            ]
        );
    }
    #[test]
    fn generic_tool_recipient_uses_one_registered_invocation_per_frame() {
        let call = "<atem:function_calls><atem:invoke name=\"lookup\"></atem:invoke></atem:function_calls>";
        let text = format!(
            " to=tool<|message|>{call}<|eom|><|start|>assistant to=lookup<|message|>{call}"
        );
        let events = feed(&mut parser(), &text, 0);
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, Event::ToolBegin { .. }))
                .count(),
            2
        );
        let mut parser = parser();
        parser.push(Input::Text(" to=tool")).unwrap();
        parser.push(Input::Token(2)).unwrap();
        parser.push(Input::Text("<|message|><atem:function_calls><atem:invoke name=\"lookup\"></atem:invoke><atem:invoke name=\"lookup\"></atem:invoke></atem:function_calls>")).unwrap();
        assert!(parser.finish(Termination::Eos).is_err());
    }

    #[test]
    fn header_and_tool_buffers_enforce_one_mib_bound() {
        let oversized = "x".repeat((1 << 20) + 1);
        let mut header_parser = parser();
        let error = header_parser
            .push(Input::Text(&oversized))
            .err()
            .expect("oversized recipient header must fail");
        assert!(error.to_string().contains("1 MiB"), "{error}");

        let mut tool_parser = parser();
        tool_parser.push(Input::Text(" to=tool")).unwrap();
        tool_parser.push(Input::Token(2)).unwrap();
        tool_parser.push(Input::Text("<|message|>")).unwrap();
        let error = tool_parser
            .push(Input::Text(&oversized))
            .err()
            .expect("oversized recipient tool call must fail");
        assert!(error.to_string().contains("1 MiB"), "{error}");
    }

    #[test]
    fn atem_unconstrained_schemas_preserve_nested_and_top_level_json_values() {
        let tools = [json!({
            "type": "function",
            "function": {
                "name": "apply_filters",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filters": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "column": {"type": "string"},
                                    "value": {}
                                }
                            }
                        },
                        "payload": {},
                        "label": {"type": "string"}
                    },
                    "additionalProperties": true
                }
            }
        })];
        let body = concat!(
            "<atem:function_calls><atem:invoke name=\"apply_filters\">",
            "<atem:parameter name=\"filters\">",
            r#"[{"column":"name","value":["user_input"]},{"column":"type","value":["SPAN"]}]"#,
            "</atem:parameter>",
            "<atem:parameter name=\"payload\">[\"x\"]</atem:parameter>",
            "<atem:parameter name=\"label\">[\"keep_string\"]</atem:parameter>",
            "<atem:parameter name=\"extra\">plain text</atem:parameter>",
            "</atem:invoke></atem:function_calls>"
        );
        let calls = parse_atem(body, &tools).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].1).unwrap(),
            json!({
                "filters": [
                    {"column": "name", "value": ["user_input"]},
                    {"column": "type", "value": ["SPAN"]}
                ],
                "payload": ["x"],
                "label": "[\"keep_string\"]",
                "extra": "plain text"
            })
        );
    }

    /// Verbatim pre-optimization reference `RecipientOutput` for differential parity.
    struct LegacyRecipientOutput {
        buffer: String,
        header: String,
        state: State,
        tools: Vec<Value>,
        calls: usize,
        recipient: Option<String>,
        received: usize,
        spans: Vec<Option<std::ops::Range<usize>>>,
        control_tokens: Vec<(u32, String)>,
        pending_controls: VecDeque<String>,
        pending_text: String,
    }

    impl LegacyRecipientOutput {
        fn escape(text: &str) -> String {
            text.replace('&', "&amp;").replace("<|", "&lt;|")
        }
        fn unescape(text: &str) -> String {
            text.replace("&lt;|", "<|").replace("&amp;", "&")
        }
        fn partial(text: &str, marker: &str) -> usize {
            (1..marker.len())
                .rev()
                .find(|&n| text.ends_with(&marker[..n]))
                .unwrap_or(0)
        }
        fn new(config: OutputConfig, control_tokens: Vec<(u32, String)>) -> Self {
            Self {
                buffer: String::new(),
                header: if config.start == OutputStart::RecipientFrame {
                    String::new()
                } else {
                    "assistant".into()
                },
                state: match config.start {
                    OutputStart::RecipientHeader | OutputStart::RecipientFrame => State::Header,
                    OutputStart::Reasoning => State::Reasoning,
                    OutputStart::Content => State::Content,
                    OutputStart::ToolBody => State::Tool,
                },
                tools: config.tools,
                calls: 0,
                recipient: None,
                received: 0,
                spans: vec![],
                control_tokens,
                pending_controls: VecDeque::new(),
                pending_text: String::new(),
            }
        }
        fn consumed_bytes(&self) -> usize {
            self.received
                .saturating_sub(Self::unescape(&self.buffer).len() + self.pending_text.len())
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
            self.received += text.len();
            self.pending_text.push_str(text);
            let mut encoded = String::new();
            while let Some(marker) = self.pending_controls.front() {
                if let Some(at) = self.pending_text.find(marker) {
                    encoded.push_str(&Self::escape(&self.pending_text[..at]));
                    encoded.push_str(marker);
                    self.pending_text.drain(..at + marker.len());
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
            self.buffer.push_str(&encoded);
            self.drain(false)
        }
        fn drain(&mut self, finishing: bool) -> Result<Vec<Event>> {
            let mut events = vec![];
            loop {
                match self.state {
                    State::Header => {
                        let Some(at) = self.buffer.find(MESSAGE) else {
                            if self.buffer.len() + self.header.len() > 1 << 20 {
                                return Err(
                                    "recipient header exceeds the 1 MiB parser bound".into()
                                );
                            }
                            break;
                        };
                        if self.buffer.starts_with(START) {
                            self.header.clear();
                        }
                        self.header.push_str(&Self::unescape(&self.buffer[..at]));
                        self.buffer.drain(..at + MESSAGE.len());
                        let header = self.header.strip_prefix(START).unwrap_or(&self.header);
                        let header = header
                            .strip_prefix("assistant")
                            .ok_or("recipient frame requires assistant role")?;
                        let recipient = header.trim().strip_prefix("to=").unwrap_or("user").trim();
                        self.recipient = None;
                        if !matches!(recipient, "self" | "user" | "commentary") {
                            if self.tools.is_empty()
                                || (recipient != "tool"
                                    && !self
                                        .tools
                                        .iter()
                                        .any(|tool| tool["function"]["name"] == recipient))
                            {
                                return Err("recipient names an unavailable tool".into());
                            }
                            if recipient != "tool" {
                                self.recipient = Some(recipient.to_owned());
                            }
                        }
                        self.state = match recipient {
                            "self" => State::Reasoning,
                            "user" | "commentary" => State::Content,
                            "" => return Err("recipient header is empty".into()),
                            _ => State::Tool,
                        };
                        self.header.clear();
                    }
                    State::Reasoning | State::Content | State::Tool => {
                        let boundary = [END, TURN_END]
                            .into_iter()
                            .filter_map(|m| self.buffer.find(m).map(|at| (at, m)))
                            .min_by_key(|(at, _)| *at);
                        if matches!(self.state, State::Tool) {
                            if self.buffer.len() > 1 << 20 {
                                return Err(
                                    "recipient tool call exceeds the 1 MiB parser bound".into()
                                );
                            }
                            let Some((at, marker)) = boundary else { break };
                            let body = Self::unescape(&self.buffer[..at]);
                            for (name, arguments) in self.parse_calls(&body)? {
                                let index = self.calls;
                                self.calls += 1;
                                events.extend([
                                    Event::ToolBegin {
                                        index,
                                        name,
                                        id: None,
                                    },
                                    Event::ToolArguments {
                                        index,
                                        text: arguments,
                                    },
                                    Event::ToolEnd { index },
                                ]);
                            }
                            self.buffer.drain(..at + marker.len());
                            self.state = if marker == TURN_END {
                                State::Closed
                            } else {
                                State::Header
                            };
                            continue;
                        }
                        let visible = boundary.map(|(at, _)| at).unwrap_or_else(|| {
                            if finishing {
                                self.buffer.len()
                            } else {
                                self.buffer.len()
                                    - [END, TURN_END]
                                        .into_iter()
                                        .map(|m| Self::partial(&self.buffer, m))
                                        .max()
                                        .unwrap_or(0)
                            }
                        });
                        if visible > 0 {
                            let start = self.consumed_bytes();
                            let text = Self::unescape(&self.buffer[..visible]);
                            self.buffer.drain(..visible);
                            if matches!(self.state, State::Reasoning) {
                                events.push(Event::Reasoning(text));
                            } else {
                                self.spans.push(Some(start..start + text.len()));
                                events.push(Event::Content(text));
                            }
                        }
                        if let Some((_, marker)) = boundary {
                            self.buffer.drain(..marker.len());
                            self.state = if marker == TURN_END {
                                State::Closed
                            } else {
                                State::Header
                            };
                        } else {
                            break;
                        }
                    }
                    State::Closed => {
                        self.buffer.clear();
                        break;
                    }
                }
            }
            Ok(events)
        }
        fn parse_calls(&self, body: &str) -> Result<Vec<(String, String)>> {
            let calls = parse_atem(body, &self.tools)?;
            if calls.len() != 1 {
                return Err("recipient frames require exactly one ATEM invocation".into());
            }
            if calls.iter().any(|(name, _)| {
                self.recipient
                    .as_ref()
                    .is_some_and(|recipient| recipient != name)
                    || !self
                        .tools
                        .iter()
                        .any(|tool| tool["function"]["name"] == *name)
            }) {
                return Err("ATEM invocation does not match its registered tool recipient".into());
            }
            Ok(calls)
        }
        fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
            self.spans.clear();
            self.buffer
                .push_str(&Self::escape(&std::mem::take(&mut self.pending_text)));
            self.pending_controls.clear();
            let mut events = self.drain(true)?;
            if matches!(self.state, State::Tool) && cause == Termination::Eos {
                for (name, arguments) in self.parse_calls(&Self::unescape(&self.buffer))? {
                    let index = self.calls;
                    self.calls += 1;
                    events.extend([
                        Event::ToolBegin {
                            index,
                            name,
                            id: None,
                        },
                        Event::ToolArguments {
                            index,
                            text: arguments,
                        },
                        Event::ToolEnd { index },
                    ]);
                }
                self.buffer.clear();
            } else if matches!(self.state, State::Header)
                && !self.buffer.is_empty()
                && cause == Termination::Eos
            {
                return Err("unterminated recipient header".into());
            }
            Ok(events)
        }
    }

    #[test]
    fn escape_unescape_attribute_and_partial_match_legacy_identically() {
        let samples = [
            "",
            "plain text",
            "a < b & c <|eom|> &lt;| &amp; &amp;lt;|",
            "x <",
            "&quot;&#39;&lt;&gt;&amp;&amp;quot;&amp;#39;&amp;lt;&amp;gt;",
            "東京 <|start|>assistant to=lookup<|message|>",
            "tail <|eo",
            "tail <|mess",
        ];
        for &s in &samples {
            let mut esc = String::new();
            escape_into(s, &mut esc);
            assert_eq!(esc, LegacyRecipientOutput::escape(s), "escape({s:?})");
            assert_eq!(
                unescape_cow(s).as_ref(),
                LegacyRecipientOutput::unescape(s),
                "unescape({s:?})"
            );
            assert_eq!(
                unescaped_len(s),
                LegacyRecipientOutput::unescape(s).len(),
                "unescaped_len({s:?})"
            );
            let legacy_attr = s
                .replace("&quot;", "\"")
                .replace("&#39;", "'")
                .replace("&lt;", "<")
                .replace("&gt;", ">")
                .replace("&amp;", "&");
            assert_eq!(attribute_cow(s).as_ref(), legacy_attr, "attribute({s:?})");
            for &m in &[START, MESSAGE, END, TURN_END] {
                assert_eq!(partial(s, m), LegacyRecipientOutput::partial(s, m));
            }
        }
    }

    #[test]
    fn differential_parity_against_legacy_recipient_across_splits_and_trailing_lt() {
        let controls = vec![
            (1, START.into()),
            (2, MESSAGE.into()),
            (3, END.into()),
            (4, TURN_END.into()),
        ];
        let cfg = OutputConfig {
            structured: false,
            start: OutputStart::RecipientHeader,
            tools: vec![json!({
                "type": "function",
                "function": {
                    "name": "lookup",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"},
                            "n": {"type": "integer"}
                        }
                    }
                }
            })],
        };

        let steps: Vec<(Option<u32>, &str)> = vec![
            (None, " to=self"),
            (Some(2), MESSAGE),
            (None, "Think: a < b & c literal &lt;| &amp; <"),
            (None, " still reasoning 東京"),
            (Some(3), END),
            (Some(1), START),
            (None, "assistant to=user"),
            (Some(2), MESSAGE),
            (None, "Hello <"),
            (None, " world & literal &amp;lt;|"),
            (Some(3), END),
            (Some(1), START),
            (None, "assistant to=lookup"),
            (Some(2), MESSAGE),
            (
                None,
                "<atem:function_calls><atem:invoke name=\"lookup\"><atem:parameter name=\"text\">x &lt;| y &amp; 東京</atem:parameter><atem:parameter name=\"n\">42</atem:parameter></atem:invoke></atem:function_calls>",
            ),
            (Some(4), TURN_END),
        ];

        for chunk_chars in [1usize, 2, 3, 5, 13] {
            for cause in [Termination::Eos, Termination::OutputLimit] {
                let mut fast = RecipientOutput::new(cfg.clone(), controls.clone());
                let mut legacy = LegacyRecipientOutput::new(cfg.clone(), controls.clone());
                for &(tok, text) in &steps {
                    if let Some(id) = tok {
                        assert_eq!(
                            fast.push(Input::Token(id)).unwrap(),
                            legacy.push(Input::Token(id)).unwrap()
                        );
                    }
                    let indices: Vec<usize> = text
                        .char_indices()
                        .map(|(i, _)| i)
                        .chain([text.len()])
                        .collect();
                    let mut pos = 0usize;
                    while pos + 1 < indices.len() {
                        let next_pos = (pos + chunk_chars).min(indices.len() - 1);
                        let piece = &text[indices[pos]..indices[next_pos]];
                        assert_eq!(
                            fast.push(Input::Text(piece)).unwrap(),
                            legacy.push(Input::Text(piece)).unwrap(),
                            "events mismatch chunk={chunk_chars}"
                        );
                        assert_eq!(fast.content_spans(), legacy.spans);
                        assert_eq!(fast.consumed_bytes(), legacy.consumed_bytes());
                        pos = next_pos;
                    }
                }
                assert_eq!(fast.finish(cause).unwrap(), legacy.finish(cause).unwrap());
                assert_eq!(fast.content_spans(), legacy.spans);
                assert_eq!(fast.consumed_bytes(), legacy.consumed_bytes());
            }
        }

        // Verify whole-piece literal marker text (fast path) and split `<` + `|eom|>`
        // both match legacy behavior identically.
        {
            let mut fast = RecipientOutput::new(cfg.clone(), controls.clone());
            let mut legacy = LegacyRecipientOutput::new(cfg.clone(), controls.clone());
            for &(tok, text) in &[
                (None, " to=user"),
                (Some(2), MESSAGE),
                (None, "literal <|eom|> and <|eot|> stay text"),
                (None, "trailing <"),
                (None, " continued"),
            ] {
                if let Some(id) = tok {
                    assert_eq!(
                        fast.push(Input::Token(id)).unwrap(),
                        legacy.push(Input::Token(id)).unwrap()
                    );
                }
                assert_eq!(
                    fast.push(Input::Text(text)).unwrap(),
                    legacy.push(Input::Text(text)).unwrap()
                );
                assert_eq!(fast.content_spans(), legacy.spans);
                assert_eq!(fast.consumed_bytes(), legacy.consumed_bytes());
            }
            assert_eq!(
                fast.finish(Termination::Eos).unwrap(),
                legacy.finish(Termination::Eos).unwrap()
            );
        }
    }

    #[test]
    fn recipient_64kib_tool_call_and_header_stream_linearly() {
        let mut p = parser_with_start(OutputStart::RecipientFrame);
        p.push(Input::Token(1)).unwrap();
        p.push(Input::Text(START)).unwrap();
        p.push(Input::Text("assistant")).unwrap();
        // Stream 16 KiB of whitespace inside the header in 4-byte chunks.
        for _ in 0..4_096 {
            assert!(p.push(Input::Text("    ")).unwrap().is_empty());
        }
        p.push(Input::Text("to=lookup")).unwrap();
        p.push(Input::Token(2)).unwrap();
        p.push(Input::Text(MESSAGE)).unwrap();
        p.push(Input::Text(
            "<atem:function_calls><atem:invoke name=\"lookup\"><atem:parameter name=\"text\">",
        ))
        .unwrap();
        for _ in 0..16_384 {
            assert!(p.push(Input::Text("a<|&")).unwrap().is_empty());
        }
        p.push(Input::Text(
            "</atem:parameter></atem:invoke></atem:function_calls>",
        ))
        .unwrap();
        p.push(Input::Token(4)).unwrap();
        let events = p.push(Input::Text(TURN_END)).unwrap();
        assert_eq!(events.len(), 3);
        let Event::ToolArguments { text, .. } = &events[1] else {
            panic!("expected ToolArguments");
        };
        let parsed: Value = serde_json::from_str(text).unwrap();
        assert_eq!(parsed["text"].as_str().unwrap().len(), 65_536);
    }

    #[test]
    #[ignore = "release-only host microbenchmark for copied-binary A/B verification"]
    fn bench_recipient_streaming_and_tool_calls() {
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

        let run_steady_content = || -> u64 {
            let mut p = parser_with_start(OutputStart::Content);
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for _ in 0..4_000 {
                let ev = p.push(Input::Text("tok ")).unwrap();
                h = hash_events(h, &ev);
            }
            let ev = p.finish(Termination::Eos).unwrap();
            hash_events(h, &ev)
        };
        let run_reason_and_content = || -> u64 {
            let mut p = parser_with_start(OutputStart::Reasoning);
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for _ in 0..2_000 {
                let ev = p.push(Input::Text("a<|&")).unwrap();
                h = hash_events(h, &ev);
            }
            p.push(Input::Token(3)).unwrap();
            h = hash_events(h, &p.push(Input::Text(END)).unwrap());
            p.push(Input::Token(1)).unwrap();
            h = hash_events(h, &p.push(Input::Text(START)).unwrap());
            h = hash_events(h, &p.push(Input::Text("assistant to=user")).unwrap());
            p.push(Input::Token(2)).unwrap();
            h = hash_events(h, &p.push(Input::Text(MESSAGE)).unwrap());
            for _ in 0..2_000 {
                let ev = p.push(Input::Text("out ")).unwrap();
                h = hash_events(h, &ev);
            }
            let ev = p.finish(Termination::Eos).unwrap();
            hash_events(h, &ev)
        };
        let run_tool_chunks = |chunks: usize| -> u64 {
            let mut p = parser_with_start(OutputStart::ToolBody);
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            h = hash_events(
                h,
                &p.push(Input::Text(
                    "<atem:function_calls><atem:invoke name=\"lookup\"><atem:parameter name=\"text\">",
                ))
                .unwrap(),
            );
            for _ in 0..chunks {
                h = hash_events(h, &p.push(Input::Text("line")).unwrap());
            }
            h = hash_events(
                h,
                &p.push(Input::Text(
                    "</atem:parameter></atem:invoke></atem:function_calls>",
                ))
                .unwrap(),
            );
            p.push(Input::Token(4)).unwrap();
            h = hash_events(h, &p.push(Input::Text(TURN_END)).unwrap());
            hash_events(h, &p.finish(Termination::Eos).unwrap())
        };
        let run_long_header_16k = || -> u64 {
            let mut p = parser_with_start(OutputStart::RecipientFrame);
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            p.push(Input::Token(1)).unwrap();
            h = hash_events(h, &p.push(Input::Text(START)).unwrap());
            h = hash_events(h, &p.push(Input::Text("assistant")).unwrap());
            for _ in 0..4_096 {
                h = hash_events(h, &p.push(Input::Text("    ")).unwrap());
            }
            h = hash_events(h, &p.push(Input::Text("to=user")).unwrap());
            p.push(Input::Token(2)).unwrap();
            h = hash_events(h, &p.push(Input::Text(MESSAGE)).unwrap());
            h = hash_events(h, &p.push(Input::Text("ok")).unwrap());
            hash_events(h, &p.finish(Termination::Eos).unwrap())
        };

        let cases: Vec<(&str, usize, Box<dyn Fn() -> u64>)> = vec![
            ("steady_content_4k_tok", 200, Box::new(run_steady_content)),
            (
                "reason_and_content_4k_escaped",
                200,
                Box::new(run_reason_and_content),
            ),
            ("long_header_16kib_4b", 60, Box::new(run_long_header_16k)),
            (
                "tool_call_16kib_4b",
                80,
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
