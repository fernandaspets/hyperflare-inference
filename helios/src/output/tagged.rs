/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Incremental think/tool envelopes with statically selected model payload syntax.

use super::{Event, Input, ModelOutput, Progress, ReasoningParser, Termination, ToolCallParser};
use crate::Result;
use serde_json::Value;
use std::collections::VecDeque;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputStart {
    RecipientHeader,
    RecipientFrame,
    Content,
    Reasoning,
    ToolBody,
}

#[derive(Clone)]
pub struct OutputConfig {
    pub structured: bool,
    pub start: OutputStart,
    pub tools: Vec<Value>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Candidate {
    Complete(Vec<(String, String)>),
    InJsonString,
    /// Apparent closing tag appeared inside an open non-JSON argument value.
    IncompleteValue,
}

pub trait ToolDialect {
    const NAME: &'static str;
    const TRIM_NEWLINES: bool;
    const OPEN: &'static str;
    const CLOSE: &'static str;
    const FUNCTION: Option<(&'static str, &'static str)> = None;
    const TOOL_ENDS_REASONING: bool = false;
    /// True when the entire tool body is a single JSON value, so `TaggedTools` tracks
    /// JSON string boundaries incrementally in O(n) rather than rescanning from byte 0.
    const JSON_BODY: bool = false;
    fn parse(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>>;
    /// Evaluates whether `body` before a candidate closing tag completes a call,
    /// sits inside an open JSON string (`Candidate::InJsonString`), or sits inside
    /// an open non-JSON argument value (`Candidate::IncompleteValue`).
    fn parse_candidate(body: &str, tools: &[Value]) -> Result<Candidate> {
        Self::parse(body, tools).map(Candidate::Complete)
    }
    /// Advances linearly across an open non-JSON argument value after
    /// `Candidate::IncompleteValue`. Returns `Ok(advance)` when a value-ending
    /// boundary appears at `tail[..advance]` (resuming closer scanning at
    /// `tail[advance..]`), or `Err(safe_advance)` to advance `search_from` past
    /// bytes that cannot start a value-ending boundary and wait for more input.
    fn scan_value_end(_tail: &str) -> std::result::Result<usize, usize> {
        Ok(0)
    }
    /// Parse an unclosed call body at natural end-of-sequence (`Termination::Eos`).
    /// Accepts only structurally complete, self-delimited, non-strict calls.
    fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>>;
    /// Whether text beginning with `OPEN` or the function opener starts a call
    /// rather than mentioning the tag in prose; `None` until more text decides.
    fn starts_call(_text: &str) -> Option<bool> {
        Some(true)
    }
}

pub struct ThinkReasoning<D: ToolDialect> {
    dialect: std::marker::PhantomData<D>,
    buffer: String,
    open: String,
    close: String,
    newline_close: String,
    tool_open: String,
    trim_newlines: usize,
    tools: bool,
    trim_wrap: bool,
    tool_ends_reasoning: bool,
    tool_undecided: bool,
    finishing: bool,
    /// Delimiters with a token count only at `offsets`; other spellings are text.
    open_token: bool,
    close_token: bool,
    /// Ascending byte offsets, in the composer's concatenated text, where a
    /// delimiter token's text begins. Buffers hold plain text because tool dialects
    /// and logprob spans index it directly, so token identity sits beside the text
    /// instead of as an escaped sentinel in it. Every unparsed byte lies at or after
    /// `received` minus the three buffer lengths; offsets below that are dropped.
    offsets: Vec<usize>,
    /// Composer byte offset of the end of `buffer`.
    end: usize,
}
impl<D: ToolDialect> ThinkReasoning<D> {
    fn find_delimiter(&self, text: &str, start: usize, close: bool) -> Option<usize> {
        let (marker, token) = if close {
            (&self.close, self.close_token)
        } else {
            (&self.open, self.open_token)
        };
        if !token {
            return text.find(marker.as_str());
        }
        self.offsets
            .iter()
            .filter_map(|offset| offset.checked_sub(start))
            .find(|&at| {
                text.get(at..)
                    .is_some_and(|rest| rest.starts_with(marker.as_str()))
            })
    }
    fn without_open(&self, text: &str, start: usize) -> String {
        if !self.tool_ends_reasoning {
            return text.to_owned();
        }
        if !self.open_token {
            return text.replace(&self.open, "");
        }
        let mut kept = String::with_capacity(text.len());
        let mut from = 0;
        for at in self
            .offsets
            .iter()
            .filter_map(|offset| offset.checked_sub(start))
        {
            if at >= from
                && text
                    .get(at..)
                    .is_some_and(|rest| rest.starts_with(&self.open))
            {
                kept.push_str(&text[from..at]);
                from = at + self.open.len();
            }
        }
        kept.push_str(&text[from..]);
        kept
    }
    fn without_open_owned(&self, text: String, start: usize) -> String {
        if !self.tool_ends_reasoning {
            return text;
        }
        if !self.open_token && !text.contains(self.open.as_str()) {
            return text;
        }
        if self.open_token && self.offsets.is_empty() {
            return text;
        }
        self.without_open(&text, start)
    }
    fn push_text_into(&mut self, mut text: &str, output: &mut Vec<Event>) -> Result<Option<String>> {
        if self.buffer.is_empty() {
            while self.trim_newlines > 0 && !text.is_empty() {
                if let Some(rest) = text.strip_prefix('\n') {
                    text = rest;
                    self.trim_newlines -= 1;
                } else {
                    self.trim_newlines = 0;
                }
            }
            if text.is_empty() {
                self.tool_undecided = false;
                return Ok(None);
            }
            let start = self.end - text.len();
            let mut boundary = self
                .find_delimiter(text, start, true)
                .map(|at| (at, self.close.len()));
            let mut undecided = None;
            if self.tools && self.tool_ends_reasoning && !self.tool_open.is_empty() {
                for (at, _) in text.match_indices(self.tool_open.as_str()) {
                    if boundary.is_some_and(|(end, _)| end < at) {
                        break;
                    }
                    match D::starts_call(&text[at..]) {
                        Some(false) => continue,
                        None if !self.finishing => {
                            undecided = Some(at);
                            boundary = None;
                        }
                        _ => boundary = Some((at, 0)),
                    }
                    break;
                }
            }
            self.tool_undecided = undecided.is_some();
            if let Some((end, consumed)) = boundary {
                let prefix = &text[..end];
                let prefix = if self.trim_wrap {
                    prefix.strip_suffix('\n').unwrap_or(prefix)
                } else {
                    prefix
                };
                let emitted = self.without_open(prefix, start);
                if !emitted.is_empty() {
                    output.push(Event::Reasoning(emitted));
                }
                return Ok(Some(text[end + consumed..].to_owned()));
            }
            let mut hold = if self.close_token {
                usize::from(self.trim_wrap && text.ends_with('\n'))
            } else {
                partial_marker(text, &[self.close.as_str(), self.newline_close.as_str()])
            };
            if self.tool_ends_reasoning {
                if !self.open_token {
                    hold = hold.max(partial_marker(text, &[self.open.as_str()]));
                }
                if self.tools && !self.tool_open.is_empty() {
                    hold = hold.max(partial_marker(text, &[self.tool_open.as_str()]));
                }
            }
            if let Some(at) = undecided {
                let line = text[..at].trim_end_matches('\n').len();
                hold = hold.max(text.len() - line);
            }
            let visible = text.len() - hold;
            if visible > 0 {
                let emitted = self.without_open(&text[..visible], start);
                if !emitted.is_empty() {
                    output.push(Event::Reasoning(emitted));
                }
            }
            if hold > 0 {
                self.buffer.push_str(&text[visible..]);
            }
            return Ok(None);
        }

        self.buffer.push_str(text);
        if self.trim_newlines > 0 {
            let mut trim = 0;
            let bytes = self.buffer.as_bytes();
            while self.trim_newlines > 0 && trim < bytes.len() {
                if bytes[trim] == b'\n' {
                    trim += 1;
                    self.trim_newlines -= 1;
                } else {
                    self.trim_newlines = 0;
                }
            }
            if trim > 0 {
                self.buffer.drain(..trim);
            }
        }
        let start = self.end - self.buffer.len();
        let mut boundary = self
            .find_delimiter(&self.buffer, start, true)
            .map(|at| (at, self.close.len()));
        let mut undecided = None;
        if self.tools && self.tool_ends_reasoning && !self.tool_open.is_empty() {
            for (at, _) in self.buffer.match_indices(self.tool_open.as_str()) {
                if boundary.is_some_and(|(end, _)| end < at) {
                    break;
                }
                match D::starts_call(&self.buffer[at..]) {
                    Some(false) => continue,
                    None if !self.finishing => {
                        undecided = Some(at);
                        boundary = None;
                    }
                    _ => boundary = Some((at, 0)),
                }
                break;
            }
        }
        self.tool_undecided = undecided.is_some();
        if let Some((end, consumed)) = boundary {
            let prefix = &self.buffer[..end];
            let prefix = if self.trim_wrap {
                prefix.strip_suffix('\n').unwrap_or(prefix)
            } else {
                prefix
            };
            let emitted = self.without_open(prefix, start);
            if !emitted.is_empty() {
                output.push(Event::Reasoning(emitted));
            }
            self.buffer.drain(..end + consumed);
            Ok(Some(std::mem::take(&mut self.buffer)))
        } else {
            // Token delimiters arrive whole; only the newline they would trim is held.
            let mut hold = if self.close_token {
                usize::from(self.trim_wrap && self.buffer.ends_with('\n'))
            } else {
                partial_marker(
                    &self.buffer,
                    &[self.close.as_str(), self.newline_close.as_str()],
                )
            };
            if self.tool_ends_reasoning {
                if !self.open_token {
                    hold = hold.max(partial_marker(&self.buffer, &[self.open.as_str()]));
                }
                if self.tools && !self.tool_open.is_empty() {
                    hold = hold.max(partial_marker(&self.buffer, &[self.tool_open.as_str()]));
                }
            }
            if let Some(at) = undecided {
                let line = self.buffer[..at].trim_end_matches('\n').len();
                hold = hold.max(self.buffer.len() - line);
            }
            let visible = self.buffer.len() - hold;
            if visible > 0 {
                let emitted = if hold == 0 {
                    let owned = std::mem::take(&mut self.buffer);
                    self.without_open_owned(owned, start)
                } else {
                    let s = self.without_open(&self.buffer[..visible], start);
                    self.buffer.drain(..visible);
                    s
                };
                if !emitted.is_empty() {
                    output.push(Event::Reasoning(emitted));
                }
            }
            Ok(None)
        }
    }
}
impl<D: ToolDialect> ReasoningParser for ThinkReasoning<D> {
    fn push(&mut self, input: Input<'_>) -> Result<Progress> {
        let Input::Text(text) = input else {
            return Ok(Progress::default());
        };
        let mut progress = Progress::default();
        progress.remainder = self.push_text_into(text, &mut progress.events)?;
        Ok(progress)
    }
    fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
        let text = std::mem::take(&mut self.buffer);
        Ok(
            if text.is_empty()
                || matches!(cause, Termination::Cancelled | Termination::ExecutionError)
            {
                vec![]
            } else {
                vec![Event::Reasoning(text)]
            },
        )
    }
}

pub struct TaggedTools<D: ToolDialect> {
    dialect: std::marker::PhantomData<D>,
    buffer: String,
    close: String,
    search_from: usize,
    in_json_string: bool,
    in_value: bool,
    escaped: bool,
    confirmed: bool,
    outer_closed: bool,
    tools: Arc<[Value]>,
    index: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EosDecision {
    Omit,
    Reject,
    ParseEos,
}

#[inline]
fn has_zero_byte_u64(v: u64) -> bool {
    ((v.wrapping_sub(0x0101_0101_0101_0101)) & !v & 0x8080_8080_8080_8080) != 0
}

#[inline]
fn skip_until_quote(bytes: &[u8]) -> usize {
    let mut i = 0;
    for chunk in bytes.chunks_exact(8) {
        let word = u64::from_ne_bytes(chunk.try_into().unwrap());
        if has_zero_byte_u64(word ^ 0x2222_2222_2222_2222) {
            break;
        }
        i += 8;
    }
    while i < bytes.len() && bytes[i] != b'"' {
        i += 1;
    }
    i
}

#[inline]
fn skip_until_quote_or_backslash(bytes: &[u8]) -> usize {
    let mut i = 0;
    for chunk in bytes.chunks_exact(8) {
        let word = u64::from_ne_bytes(chunk.try_into().unwrap());
        if has_zero_byte_u64(word ^ 0x2222_2222_2222_2222)
            || has_zero_byte_u64(word ^ 0x5c5c_5c5c_5c5c_5c5c)
        {
            break;
        }
        i += 8;
    }
    while i < bytes.len() && bytes[i] != b'"' && bytes[i] != b'\\' {
        i += 1;
    }
    i
}

fn advance_json_string(bytes: &[u8], in_string: &mut bool, escaped: &mut bool) {
    let mut i = 0;
    let len = bytes.len();
    while i < len {
        if *escaped {
            *escaped = false;
            i += 1;
            continue;
        }
        if !*in_string {
            i += skip_until_quote(&bytes[i..]);
            if i < len {
                *in_string = true;
                i += 1;
            }
        } else {
            i += skip_until_quote_or_backslash(&bytes[i..]);
            if i < len {
                let b = bytes[i];
                i += 1;
                if b == b'\\' {
                    *escaped = true;
                } else {
                    *in_string = false;
                }
            }
        }
    }
}

fn select_candidate(
    outer: Option<usize>,
    outer_len: usize,
    inner: Option<usize>,
    inner_len: usize,
) -> Option<(usize, usize, bool)> {
    let mut candidate = outer.map(|at| (at, at + outer_len, true));
    if let Some(at) = inner
        && candidate.is_none_or(|(end, _, _)| at < end)
    {
        candidate = Some((at + inner_len, at + inner_len, false));
    }
    candidate
}

impl<D: ToolDialect> TaggedTools<D> {
    fn eos_decision(&self, cause: Termination) -> EosDecision {
        if matches!(
            cause,
            Termination::Cancelled
                | Termination::ExecutionError
                | Termination::UserStop
                | Termination::ProtocolStop
                | Termination::OutputLimit
        ) {
            EosDecision::Omit
        } else if !self.confirmed || self.in_json_string || self.in_value {
            EosDecision::Reject
        } else {
            EosDecision::ParseEos
        }
    }
    fn emit_calls_into(&self, calls: Vec<(String, String)>, events: &mut Vec<Event>) -> usize {
        let count = calls.len();
        events.reserve(count * 3);
        for (offset, (name, arguments)) in calls.into_iter().enumerate() {
            let index = self.index + offset;
            events.push(Event::ToolBegin {
                index,
                name,
                id: None,
            });
            events.push(Event::ToolArguments {
                index,
                text: arguments,
            });
            events.push(Event::ToolEnd { index });
        }
        count
    }
    fn emit_calls(&self, calls: Vec<(String, String)>) -> Vec<Event> {
        let mut events = Vec::with_capacity(calls.len() * 3);
        self.emit_calls_into(calls, &mut events);
        events
    }
    fn incomplete_error() -> crate::Error {
        let mut message = String::with_capacity(21 + D::NAME.len());
        message.push_str("incomplete ");
        message.push_str(D::NAME);
        message.push_str(" tool call");
        message.into()
    }
    fn push_text_into(
        &mut self,
        text: &str,
        output: &mut Vec<Event>,
    ) -> Result<Option<(usize, String)>> {
        self.buffer.push_str(text);
        if self.buffer.len() > 1024 * 1024 {
            return Err("tool call exceeds the 1 MiB parser bound".into());
        }
        let calls = loop {
            if self.in_json_string {
                let bytes = self.buffer.as_bytes();
                while self.search_from < bytes.len() {
                    if self.escaped {
                        self.escaped = false;
                        self.search_from += 1;
                        continue;
                    }
                    self.search_from += skip_until_quote_or_backslash(&bytes[self.search_from..]);
                    if self.search_from >= bytes.len() {
                        break;
                    }
                    let b = bytes[self.search_from];
                    self.search_from += 1;
                    if b == b'\\' {
                        self.escaped = true;
                    } else {
                        self.in_json_string = false;
                        break;
                    }
                }
                if self.in_json_string {
                    return Ok(None);
                }
            }
            if self.in_value {
                match D::scan_value_end(&self.buffer[self.search_from..]) {
                    Ok(advance) => {
                        self.search_from += advance;
                        self.in_value = false;
                    }
                    Err(advance) => {
                        self.search_from += advance;
                        return Ok(None);
                    }
                }
            }
            let tail = &self.buffer[self.search_from..];
            let (inner, inner_len) = match D::FUNCTION {
                Some((_, close)) => (tail.find(close), close.len()),
                None => (None, 0),
            };
            let Some((end, consumed, outer_closed)) = select_candidate(
                tail.find(self.close.as_str()),
                self.close.len(),
                inner,
                inner_len,
            ) else {
                // No complete closer exists in `self.buffer[self.search_from..]`, so no closer
                // can begin earlier than `len - (max_close_len - 1)` on future pushes. Advance
                // `search_from` linearly so streaming large tool payloads stays O(L) overall.
                let max_close_len = self.close.len().max(inner_len);
                let mut safe = self
                    .buffer
                    .len()
                    .saturating_sub(max_close_len.saturating_sub(1));
                while safe > self.search_from && !self.buffer.is_char_boundary(safe) {
                    safe -= 1;
                }
                if safe > self.search_from {
                    let prev = self.search_from;
                    self.search_from = safe;
                    if D::JSON_BODY {
                        advance_json_string(
                            &self.buffer.as_bytes()[prev..safe],
                            &mut self.in_json_string,
                            &mut self.escaped,
                        );
                        if self.in_json_string {
                            // Resume the top-of-loop string scanner over `safe..len` so
                            // `in_json_string` reflects the full buffer before EOS.
                            continue;
                        }
                    }
                }
                return Ok(None);
            };
            let prev = self.search_from;
            let end = prev + end;
            self.search_from = prev + consumed;
            if D::JSON_BODY {
                advance_json_string(
                    &self.buffer.as_bytes()[prev..end],
                    &mut self.in_json_string,
                    &mut self.escaped,
                );
                if self.in_json_string {
                    // Advance across the skipped delimiter bytes too so `(in_json_string, escaped)`
                    // remains exact at `self.search_from` even if `self.close` contains `\` or `"`.
                    advance_json_string(
                        &self.buffer.as_bytes()[end..self.search_from],
                        &mut self.in_json_string,
                        &mut self.escaped,
                    );
                    continue;
                }
            }
            match D::parse_candidate(&self.buffer[..end], &self.tools)? {
                Candidate::Complete(calls) => {
                    self.buffer.drain(..self.search_from);
                    self.search_from = 0;
                    self.in_json_string = false;
                    self.in_value = false;
                    self.escaped = false;
                    self.outer_closed = outer_closed;
                    break calls;
                }
                Candidate::InJsonString => self.in_json_string = true,
                Candidate::IncompleteValue => self.in_value = true,
            }
        };
        let emitted = self.emit_calls_into(calls, output);
        Ok(Some((emitted, std::mem::take(&mut self.buffer))))
    }
}
impl<D: ToolDialect> ToolCallParser for TaggedTools<D> {
    fn push(&mut self, input: Input<'_>) -> Result<Progress> {
        let Input::Text(text) = input else {
            return Ok(Progress::default());
        };
        let mut progress = Progress::default();
        if let Some((_, remainder)) = self.push_text_into(text, &mut progress.events)? {
            progress.remainder = Some(remainder);
        }
        Ok(progress)
    }
    fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
        let decision = self.eos_decision(cause);
        let body = std::mem::take(&mut self.buffer);
        self.search_from = 0;
        self.in_json_string = false;
        self.in_value = false;
        self.escaped = false;
        match decision {
            EosDecision::Omit => Ok(vec![]),
            EosDecision::Reject => Err(Self::incomplete_error()),
            EosDecision::ParseEos => {
                let calls = D::parse_eos(&body, &self.tools)?;
                Ok(self.emit_calls(calls))
            }
        }
    }
}

enum Mode {
    Verbatim,
    Content,
    Reasoning,
    Tool,
}

pub struct TaggedOutput<D: ToolDialect> {
    received: usize,
    spans: Vec<Option<std::ops::Range<usize>>>,
    reasoning_enabled: bool,
    initial_close: bool,
    mode: Mode,
    structured: bool,
    outer_tool_pending: bool,
    buffer: String,
    trim_newlines: usize,
    tools: Arc<[Value]>,
    tool_open: String,
    newline_tool_open: String,
    double_newline_tool_open: String,
    tool_close: String,
    reasoning: ThinkReasoning<D>,
    tool: Option<TaggedTools<D>>,
    calls: usize,
    finishing: bool,
    delimiter_tokens: Vec<(u32, String)>,
    pending_delimiters: VecDeque<String>,
    pending_text: String,
}
impl<D: ToolDialect> TaggedOutput<D> {
    pub fn reasoning_open(&self) -> bool {
        matches!(self.mode, Mode::Reasoning) && !self.reasoning.tool_undecided
    }

    /// Override the tool envelope delimiters for dialects whose tags come from the contract.
    pub fn with_tool_delimiters(mut self, open: &str, close: &str) -> Self {
        self.tool_open = open.to_owned();
        self.newline_tool_open.clear();
        self.newline_tool_open.push('\n');
        self.newline_tool_open.push_str(open);
        self.double_newline_tool_open.clear();
        self.double_newline_tool_open.push_str("\n\n");
        self.double_newline_tool_open.push_str(open);
        self.tool_close = close.to_owned();
        self.reasoning.tool_open = open.to_owned();
        if let Some(tool) = &mut self.tool {
            tool.close = close.to_owned();
        }
        self
    }

    /// `control_tokens` lists delimiters that occupy one tokenizer token; those
    /// count only where generated as that token.
    pub fn with_reasoning(
        mut self,
        syntax: Option<&crate::model::contract::ReasoningParser>,
        control_tokens: &[(u32, String)],
    ) -> Self {
        self.reasoning_enabled = syntax.is_some();
        if let Some(syntax) = syntax {
            self.reasoning.open.clone_from(&syntax.open);
            self.reasoning.close.clone_from(&syntax.close);
            self.reasoning.newline_close.clear();
            self.reasoning.newline_close.push('\n');
            self.reasoning.newline_close.push_str(&syntax.close);
            self.initial_close = matches!(self.mode, Mode::Content)
                && syntax.kind == crate::model::contract::ReasoningParserKind::MmThink;
            self.delimiter_tokens = control_tokens
                .iter()
                .filter(|(_, marker)| *marker == syntax.open || *marker == syntax.close)
                .cloned()
                .collect();
            self.reasoning.open_token =
                self.delimiter_tokens.iter().any(|(_, m)| *m == syntax.open);
            self.reasoning.close_token = self
                .delimiter_tokens
                .iter()
                .any(|(_, m)| *m == syntax.close);
        }
        self.reasoning.trim_wrap = syntax.is_some_and(|s| s.wrapping_newlines > 0);
        self.reasoning.tool_ends_reasoning = !self.tool_open.is_empty()
            && syntax.is_some_and(|s| s.terminal_markers.iter().any(|m| m == &self.tool_open));
        self
    }
}
impl<D: ToolDialect> ModelOutput for TaggedOutput<D> {
    type Config = OutputConfig;
    fn new(config: OutputConfig) -> Self {
        let tools = !config.tools.is_empty();
        let definitions: Arc<[Value]> = config.tools.into();
        let mut newline_tool_open = String::with_capacity(1 + D::OPEN.len());
        newline_tool_open.push('\n');
        newline_tool_open.push_str(D::OPEN);
        let mut double_newline_tool_open = String::with_capacity(2 + D::OPEN.len());
        double_newline_tool_open.push_str("\n\n");
        double_newline_tool_open.push_str(D::OPEN);
        Self {
            received: 0,
            spans: vec![],
            reasoning_enabled: true,
            initial_close: false,
            mode: match config.start {
                OutputStart::Content
                | OutputStart::RecipientHeader
                | OutputStart::RecipientFrame => Mode::Content,
                OutputStart::Reasoning => Mode::Reasoning,
                OutputStart::ToolBody => Mode::Tool,
            },
            structured: config.structured,
            outer_tool_pending: false,
            buffer: String::new(),
            trim_newlines: 0,
            tools: definitions.clone(),
            tool_open: D::OPEN.to_owned(),
            newline_tool_open,
            double_newline_tool_open,
            tool_close: D::CLOSE.to_owned(),
            reasoning: ThinkReasoning {
                buffer: String::new(),
                open: "<think>".into(),
                close: "</think>".into(),
                newline_close: "\n</think>".into(),
                tool_open: D::OPEN.to_owned(),
                trim_newlines: 0,
                tools,
                trim_wrap: D::TRIM_NEWLINES,
                tool_ends_reasoning: D::TOOL_ENDS_REASONING,
                tool_undecided: false,
                finishing: false,
                dialect: std::marker::PhantomData,
                open_token: false,
                close_token: false,
                offsets: vec![],
                end: 0,
            },
            tool: (config.start == OutputStart::ToolBody).then(|| TaggedTools {
                dialect: std::marker::PhantomData,
                buffer: String::new(),
                close: D::CLOSE.to_owned(),
                search_from: 0,
                in_json_string: false,
                in_value: false,
                escaped: false,
                confirmed: true,
                outer_closed: false,
                tools: definitions,
                index: 0,
            }),
            calls: 0,
            finishing: false,
            delimiter_tokens: vec![],
            pending_delimiters: VecDeque::new(),
            pending_text: String::new(),
        }
    }
    #[cfg(feature = "server")]
    fn grammar_envelope(config: &Self::Config) -> Option<crate::grammar::OutputEnvelope> {
        Some(crate::grammar::OutputEnvelope {
            recipient: None,
            reasoning_end: (config.start == OutputStart::Reasoning).then_some("</think>".into()),
            tool: (!config.tools.is_empty()).then_some((D::OPEN.into(), D::CLOSE.into())),
            function: D::FUNCTION,
            tool_ends_reasoning: D::TOOL_ENDS_REASONING,
            response: None,
            message_close: None,
            tool_body_start: config.start == OutputStart::ToolBody,
        })
    }
    fn content_spans(&self) -> Vec<Option<std::ops::Range<usize>>> {
        self.spans.clone()
    }
    fn consumed_bytes(&self) -> usize {
        // Nested reasoning/tool buffers cannot become content, even before their close marker.
        self.received - self.buffer.len()
    }
    fn push(&mut self, input: Input<'_>) -> Result<Vec<Event>> {
        self.spans.clear();
        let text = match input {
            Input::Token(token) => {
                if let Some((_, marker)) = self.delimiter_tokens.iter().find(|(id, _)| *id == token)
                {
                    self.pending_delimiters.push_back(marker.clone());
                    return Ok(vec![]);
                }
                return match self.mode {
                    Mode::Reasoning => self.reasoning.push(input).map(|p| p.events),
                    Mode::Tool => self.tool.as_mut().unwrap().push(input).map(|p| p.events),
                    _ => Ok(vec![]),
                };
            }
            Input::Text(text) => text,
        };
        let mut output = Vec::new();
        if self.pending_delimiters.is_empty() && self.pending_text.is_empty() {
            self.parse_into(text, &mut output)?;
        } else {
            // A token precedes its text, possibly by several pushes.
            self.pending_text.push_str(text);
            while let Some(marker) = self.pending_delimiters.front() {
                let Some(at) = self.pending_text.find(marker.as_str()) else {
                    let visible =
                        self.pending_text.len() - partial_marker(&self.pending_text, &[marker]);
                    if visible > 0 {
                        let chunk = if visible == self.pending_text.len() {
                            std::mem::take(&mut self.pending_text)
                        } else {
                            let s = self.pending_text[..visible].to_owned();
                            self.pending_text.drain(..visible);
                            s
                        };
                        self.parse_into(&chunk, &mut output)?;
                    } else {
                        self.parse_into("", &mut output)?;
                    }
                    return Ok(output);
                };
                let end = at + marker.len();
                self.reasoning.offsets.push(self.received + at);
                self.pending_delimiters.pop_front();
                let chunk = if end == self.pending_text.len() {
                    std::mem::take(&mut self.pending_text)
                } else {
                    let s = self.pending_text[..end].to_owned();
                    self.pending_text.drain(..end);
                    s
                };
                self.parse_into(&chunk, &mut output)?;
            }
            let rest = std::mem::take(&mut self.pending_text);
            self.parse_into(&rest, &mut output)?;
        }
        if !self.reasoning.offsets.is_empty() {
            let unparsed = self.buffer.len()
                + self.reasoning.buffer.len()
                + self.tool.as_ref().map_or(0, |tool| tool.buffer.len());
            let floor = self.received.saturating_sub(unparsed);
            self.reasoning.offsets.retain(|&offset| offset >= floor);
        }
        Ok(output)
    }
    fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
        self.pending_delimiters.clear();
        if matches!(cause, Termination::Cancelled | Termination::ExecutionError) {
            self.pending_text.clear();
            self.buffer.clear();
            return match self.mode {
                Mode::Reasoning => self.reasoning.finish(cause),
                Mode::Tool => self.tool.as_mut().unwrap().finish(cause),
                _ => Ok(vec![]),
            };
        }
        self.finishing = true;
        self.reasoning.finishing = true;
        let mut output = self.push(Input::Text(""))?;
        match self.mode {
            Mode::Reasoning => output.extend(self.reasoning.finish(cause)?),
            Mode::Tool => {
                let events = self.tool.as_mut().unwrap().finish(cause)?;
                self.calls += events
                    .iter()
                    .filter(|event| matches!(event, Event::ToolBegin { .. }))
                    .count();
                output.extend(events);
            }
            _ => {
                let start = self.received - self.buffer.len();
                let text = std::mem::take(&mut self.buffer);
                if !text.is_empty() {
                    self.spans.push(Some(start..start + text.len()));
                    output.push(Event::Content(text));
                }
            }
        }
        Ok(output)
    }
}

impl<D: ToolDialect> TaggedOutput<D> {
    /// Zero-allocation sorted opener scan matching `match_indices(tool_open)` merged with
    /// optional `match_indices(D::FUNCTION.0)` in ascending `(offset, opener)` order.
    fn scan_tool_opener(
        &self,
        buf: &str,
        mut marker: Option<(usize, bool)>,
    ) -> (Option<(usize, bool)>, bool, bool, Option<usize>) {
        let mut bare_function = false;
        let mut confirmed = true;
        let mut undecided = None;
        if self.tools.is_empty() || self.tool_open.is_empty() {
            return (marker, bare_function, confirmed, undecided);
        }
        let tool_open = self.tool_open.as_str();
        if let Some((func_open, _)) = D::FUNCTION {
            let mut a = buf.match_indices(tool_open).peekable();
            let mut b = buf.match_indices(func_open).peekable();
            loop {
                let next = match (a.peek().copied(), b.peek().copied()) {
                    (Some(x), Some(y)) => {
                        if x <= y {
                            a.next()
                        } else {
                            b.next()
                        }
                    }
                    (Some(_), None) => a.next(),
                    (None, Some(_)) => b.next(),
                    (None, None) => None,
                };
                let Some((at, opener)) = next else {
                    break;
                };
                if marker.is_some_and(|(first, _)| first < at) {
                    break;
                }
                match D::starts_call(&buf[at..]) {
                    Some(false) => continue,
                    None if !self.finishing => undecided = Some(at),
                    decision => {
                        marker = Some((at, true));
                        bare_function = opener != tool_open;
                        confirmed = decision == Some(true);
                    }
                }
                break;
            }
        } else {
            for (at, _) in buf.match_indices(tool_open) {
                if marker.is_some_and(|(first, _)| first < at) {
                    break;
                }
                match D::starts_call(&buf[at..]) {
                    Some(false) => continue,
                    None if !self.finishing => undecided = Some(at),
                    decision => {
                        marker = Some((at, true));
                        bare_function = false;
                        confirmed = decision == Some(true);
                    }
                }
                break;
            }
        }
        (marker, bare_function, confirmed, undecided)
    }

    fn content_hold(&self, buf: &str, undecided: Option<usize>) -> usize {
        let mut markers = [""; 4];
        let mut markers_len = 0;
        if self.reasoning_enabled && !self.reasoning.open_token {
            markers[markers_len] = self.reasoning.open.as_str();
            markers_len += 1;
        }
        if !self.tools.is_empty() && !self.tool_open.is_empty() {
            markers[markers_len] = self.tool_open.as_str();
            markers[markers_len + 1] = self.double_newline_tool_open.as_str();
            markers[markers_len + 2] = self.newline_tool_open.as_str();
            markers_len += 3;
        }
        let mut hold = partial_marker(buf, &markers[..markers_len]);
        if self.reasoning.tool_ends_reasoning && !self.reasoning.close_token {
            hold = hold.max(partial_marker(buf, &[self.reasoning.close.as_str()]));
        }
        if !self.tools.is_empty()
            && let Some((open, _)) = D::FUNCTION
        {
            hold = hold.max(partial_marker(buf, &[open, self.tool_close.as_str()]));
        }
        if let Some(at) = undecided {
            hold = hold.max(buf.len() - buf[..at].trim_end_matches('\n').len());
        }
        hold
    }

    fn parse_into(&mut self, mut text: &str, output: &mut Vec<Event>) -> Result<()> {
        self.received += text.len();
        loop {
            if self.trim_newlines > 0 {
                if !self.buffer.is_empty() {
                    let mut trim = 0;
                    let bytes = self.buffer.as_bytes();
                    while self.trim_newlines > 0 && trim < bytes.len() {
                        if bytes[trim] == b'\n' {
                            trim += 1;
                            self.trim_newlines -= 1;
                        } else {
                            self.trim_newlines = 0;
                        }
                    }
                    if trim > 0 {
                        self.buffer.drain(..trim);
                    }
                }
                if self.buffer.is_empty() {
                    while self.trim_newlines > 0 && !text.is_empty() {
                        if let Some(rest) = text.strip_prefix('\n') {
                            text = rest;
                            self.trim_newlines -= 1;
                        } else {
                            self.trim_newlines = 0;
                        }
                    }
                    if self.trim_newlines > 0 {
                        return Ok(());
                    }
                }
            }
            match self.mode {
                Mode::Verbatim => {
                    if self.buffer.is_empty() {
                        if !text.is_empty() {
                            let start = self.received - text.len();
                            self.spans.push(Some(start..self.received));
                            output.push(Event::Content(text.to_owned()));
                        }
                        return Ok(());
                    }
                    self.buffer.push_str(text);
                    let start = self.received - self.buffer.len();
                    let owned = std::mem::take(&mut self.buffer);
                    if !owned.is_empty() {
                        self.spans.push(Some(start..start + owned.len()));
                        output.push(Event::Content(owned));
                    }
                    return Ok(());
                }
                Mode::Reasoning | Mode::Tool => {
                    let reasoning = matches!(self.mode, Mode::Reasoning);
                    let remainder = if self.buffer.is_empty() {
                        if reasoning {
                            self.reasoning.end = self.received;
                            self.reasoning.push_text_into(text, output)?
                        } else if let Some((emitted, rem)) =
                            self.tool.as_mut().unwrap().push_text_into(text, output)?
                        {
                            self.calls += emitted;
                            Some(rem)
                        } else {
                            None
                        }
                    } else {
                        self.buffer.push_str(text);
                        let owned = std::mem::take(&mut self.buffer);
                        if reasoning {
                            self.reasoning.end = self.received;
                            self.reasoning.push_text_into(&owned, output)?
                        } else if let Some((emitted, rem)) =
                            self.tool.as_mut().unwrap().push_text_into(&owned, output)?
                        {
                            self.calls += emitted;
                            Some(rem)
                        } else {
                            None
                        }
                    };
                    text = "";
                    let Some(remainder) = remainder else {
                        return Ok(());
                    };
                    self.buffer = remainder;
                    self.mode = Mode::Content;
                    if reasoning {
                        self.trim_newlines = if self.reasoning.trim_wrap { 2 } else { 0 };
                    } else {
                        let outer_closed =
                            self.tool.as_ref().is_some_and(|tool| tool.outer_closed);
                        self.tool = None;
                        self.outer_tool_pending = D::FUNCTION.is_some() && !outer_closed;
                    }
                }
                Mode::Content => {
                    // Fast path when `self.buffer` is empty and no header/wrapper state is active:
                    // inspect `text` directly so steady-state tokens emit without copying into
                    // `self.buffer` and draining char-by-char.
                    if self.buffer.is_empty()
                        && !self.initial_close
                        && !self.outer_tool_pending
                        && !self.structured
                    {
                        let start = self.received - text.len();
                        let drop_close = (self.reasoning.tool_ends_reasoning
                            || self.reasoning.close_token)
                            && self.reasoning.find_delimiter(text, start, true).is_some();
                        if !drop_close {
                            let initial_marker = self
                                .reasoning_enabled
                                .then(|| self.reasoning.find_delimiter(text, start, false))
                                .flatten()
                                .map(|at| (at, false));
                            let (marker, _, _, undecided) =
                                self.scan_tool_opener(text, initial_marker);
                            if marker.is_none() {
                                let hold = self.content_hold(text, undecided);
                                let visible = text.len() - hold;
                                if visible > 0 {
                                    self.spans.push(Some(start..start + visible));
                                    output.push(Event::Content(text[..visible].to_owned()));
                                }
                                if hold > 0 {
                                    self.buffer.push_str(&text[visible..]);
                                }
                                return Ok(());
                            }
                        }
                    }
                    if !text.is_empty() {
                        self.buffer.push_str(text);
                        text = "";
                    }
                    if self.initial_close {
                        let start = self.received - self.buffer.len();
                        if self.buffer.is_empty()
                            || (!self.reasoning.close_token
                                && self.reasoning.close.starts_with(&self.buffer)
                                && self.buffer.len() < self.reasoning.close.len())
                        {
                            return Ok(());
                        }
                        self.initial_close = false;
                        if self.reasoning.find_delimiter(&self.buffer, start, true) == Some(0) {
                            self.buffer.drain(..self.reasoning.close.len());
                            continue;
                        }
                    }
                    if self.outer_tool_pending {
                        let trimmed = self.buffer.trim_start();
                        if trimmed.is_empty()
                            || (self.tool_close.starts_with(trimmed)
                                && trimmed.len() < self.tool_close.len())
                            || D::FUNCTION.is_some_and(|(open, _)| {
                                open.starts_with(trimmed) && trimmed.len() < open.len()
                            })
                        {
                            return Ok(());
                        }
                        self.outer_tool_pending = false;
                        if !self.tool_close.is_empty()
                            && trimmed.starts_with(self.tool_close.as_str())
                        {
                            let at = self.buffer.find(self.tool_close.as_str()).unwrap();
                            self.buffer.drain(..at + self.tool_close.len());
                            continue;
                        }
                        if D::FUNCTION.is_some_and(|(open, _)| trimmed.starts_with(open)) {
                            let whitespace = self.buffer.len() - trimmed.len();
                            self.buffer.drain(..whitespace);
                        }
                    }
                    let start = self.received - self.buffer.len();
                    if self.structured {
                        let trimmed = self.buffer.trim_start();
                        if trimmed.is_empty() {
                            return Ok(());
                        }
                        let markers = [
                            self.tool_open.as_str(),
                            self.tool_close.as_str(),
                            D::FUNCTION.map_or(self.tool_open.as_str(), |(open, _)| open),
                            if self.reasoning.close_token {
                                ""
                            } else {
                                self.reasoning.close.as_str()
                            },
                        ];
                        let control = markers
                            .iter()
                            .filter(|marker| !marker.is_empty())
                            .any(|marker| trimmed.starts_with(marker) || marker.starts_with(trimmed))
                            || (self.reasoning.close_token
                                && self.reasoning.find_delimiter(&self.buffer, start, true)
                                    == Some(self.buffer.len() - trimmed.len()));
                        if !control {
                            self.mode = Mode::Verbatim;
                            continue;
                        }
                    }
                    // Reasoning consumes the first close delimiter. A later one that
                    // arrives as its delimiter token is protocol markup as well, so it
                    // is dropped instead of becoming answer text. An opener before it
                    // takes precedence because that envelope owns the delimiter.
                    if (self.reasoning.tool_ends_reasoning || self.reasoning.close_token)
                        && let Some(at) = self.reasoning.find_delimiter(&self.buffer, start, true)
                    {
                        let earlier = self
                            .reasoning
                            .find_delimiter(&self.buffer, start, false)
                            .is_some_and(|opener| opener < at)
                            || (!self.tools.is_empty()
                                && [
                                    self.tool_open.as_str(),
                                    D::FUNCTION.map_or(self.tool_open.as_str(), |(open, _)| open),
                                ]
                                .iter()
                                .filter(|marker| !marker.is_empty())
                                .flat_map(|marker| self.buffer[..at].match_indices(marker))
                                .any(|(open, _)| {
                                    D::starts_call(&self.buffer[open..]) != Some(false)
                                }));
                        if !earlier {
                            if at > 0 {
                                let prefix = self.buffer[..at].to_owned();
                                self.spans.push(Some(start..start + prefix.len()));
                                output.push(Event::Content(prefix));
                            }
                            self.buffer.drain(..at + self.reasoning.close.len());
                            continue;
                        }
                    }
                    let initial_marker = self
                        .reasoning_enabled
                        .then(|| self.reasoning.find_delimiter(&self.buffer, start, false))
                        .flatten()
                        .map(|at| (at, false));
                    let (marker, bare_function, confirmed, undecided) =
                        self.scan_tool_opener(&self.buffer, initial_marker);
                    if let Some((at, tool)) = marker {
                        let prefix = &self.buffer[..at];
                        let prefix = if tool && D::TRIM_NEWLINES {
                            if self.calls == 0 {
                                prefix.strip_suffix("\n\n").unwrap_or(prefix)
                            } else {
                                prefix.strip_suffix('\n').unwrap_or(prefix)
                            }
                        } else {
                            prefix
                        };
                        if !prefix.is_empty() {
                            let start = self.received - self.buffer.len();
                            self.spans.push(Some(start..start + prefix.len()));
                            output.push(Event::Content(prefix.to_owned()));
                        }
                        self.buffer.drain(
                            ..at + if bare_function {
                                0
                            } else if tool {
                                self.tool_open.len()
                            } else {
                                self.reasoning.open.len()
                            },
                        );
                        self.mode = if tool { Mode::Tool } else { Mode::Reasoning };
                        if tool {
                            self.tool = Some(TaggedTools {
                                dialect: std::marker::PhantomData,
                                buffer: String::new(),
                                close: self.tool_close.clone(),
                                search_from: 0,
                                in_json_string: false,
                                in_value: false,
                                escaped: false,
                                confirmed,
                                outer_closed: false,
                                tools: self.tools.clone(),
                                index: self.calls,
                            });
                        } else {
                            self.reasoning.buffer.clear();
                            self.reasoning.trim_newlines =
                                u8::from(self.reasoning.trim_wrap) as usize;
                            self.reasoning.tool_undecided = false;
                            self.reasoning.finishing = self.finishing;
                            self.reasoning.end = self.received;
                        }
                    } else {
                        let hold = self.content_hold(&self.buffer, undecided);
                        let start = self.received - self.buffer.len();
                        let visible = self.buffer.len() - hold;
                        if visible > 0 {
                            let emitted = if hold == 0 {
                                std::mem::take(&mut self.buffer)
                            } else {
                                let s = self.buffer[..visible].to_owned();
                                self.buffer.drain(..visible);
                                s
                            };
                            self.spans.push(Some(start..start + emitted.len()));
                            output.push(Event::Content(emitted));
                        }
                        return Ok(());
                    }
                }
            }
        }
    }
}

pub(super) fn partial_marker(text: &str, markers: &[&str]) -> usize {
    let text_bytes = text.as_bytes();
    let Some(&last) = text_bytes.last() else {
        return 0;
    };
    let mut best = 0;
    for marker in markers {
        let marker_bytes = marker.as_bytes();
        let mut len = text_bytes.len().min(marker_bytes.len().saturating_sub(1));
        while len > best {
            if marker_bytes[len - 1] == last
                && marker.is_char_boundary(len)
                && text_bytes.ends_with(&marker_bytes[..len])
            {
                best = len;
                break;
            }
            len -= 1;
        }
    }
    best
}

/// Insertion-ordered argument map that preserves raw JSON tokens.
pub(super) struct RawArguments(Vec<(String, Box<serde_json::value::RawValue>)>);

impl RawArguments {
    pub(super) fn new() -> Self {
        Self(Vec::new())
    }
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub(super) fn contains_key(&self, key: &str) -> bool {
        self.0.iter().any(|(k, _)| k == key)
    }
    pub(super) fn insert(&mut self, key: String, value: Box<serde_json::value::RawValue>) {
        self.0.push((key, value));
    }
    pub(super) fn insert_value(&mut self, key: String, value: &Value) -> Result<()> {
        let raw = serde_json::value::to_raw_value(value).map_err(|error| {
            crate::FrontendError::Input(crate::Failure::caused_by(error.to_string(), error))
        })?;
        self.0.push((key, raw));
        Ok(())
    }
    pub(super) fn to_json_string(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|error| {
            crate::FrontendError::Input(crate::Failure::caused_by(error.to_string(), error)).into()
        })
    }
}

impl serde::Serialize for RawArguments {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (k, v) in &self.0 {
            map.serialize_entry(k, v)?;
        }
        map.end()
    }
}

/// Preserve exact raw JSON tokens (such as >64-bit integers) on strict non-string scalars.
pub(super) fn strict_nonstring_raw(
    raw: &str,
    schema: Option<&Value>,
) -> Option<Box<serde_json::value::RawValue>> {
    let kinds = schema?.get("type")?;
    let is_nonstring = kinds.as_str().is_some_and(|t| t != "string")
        || kinds
            .as_array()
            .is_some_and(|a| !a.is_empty() && !a.iter().any(|k| k.as_str() == Some("string")));
    if !is_nonstring {
        return None;
    }
    serde_json::from_str::<Box<serde_json::value::RawValue>>(raw.trim()).ok()
}

/// Parse a declared JSON container before interpreting tag text inside it.
/// Raw strings and malformed non-strict values retain their dialect's fallback.
pub(super) fn container_parameter<'a>(
    raw: &'a str,
    schema: Option<&Value>,
) -> std::result::Result<Option<(Box<serde_json::value::RawValue>, &'a str)>, InJsonString> {
    let trimmed = raw.trim_start();
    let first = trimmed.as_bytes().first().copied();
    let expected = match first {
        Some(b'[') => "array",
        Some(b'{') => "object",
        _ => return Ok(None),
    };
    let kinds = schema.and_then(|s| s.get("type"));
    if !kinds.is_some_and(|t| {
        t.as_str() == Some(expected)
            || t.as_array().is_some_and(|a| {
                a.iter().any(|k| k.as_str() == Some(expected))
                    && !a.iter().any(|k| k.as_str() == Some("string"))
            })
    }) {
        return Ok(None);
    }
    let mut stream =
        serde_json::Deserializer::from_str(trimmed).into_iter::<Box<serde_json::value::RawValue>>();
    match stream.next() {
        Some(Ok(value)) => Ok(Some((value, trimmed[stream.byte_offset()..].trim_start()))),
        Some(Err(e)) if e.is_eof() => {
            let (mut quoted, mut escaped) = (false, false);
            advance_json_string(trimmed.as_bytes(), &mut quoted, &mut escaped);
            if quoted { Err(InJsonString) } else { Ok(None) }
        }
        _ => Ok(None),
    }
}

pub(super) struct InJsonString;

pub(crate) fn parameter_value(raw: &str, schema: Option<&Value>) -> Result<Value> {
    // Tool schemas guide tag-to-JSON conversion; non-strict calls retain invalid values.
    Ok(match declared_value(raw, schema, 0)? {
        Declared::Value(value) => value,
        Declared::Unconstrained | Declared::NoMatch => {
            serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.into()))
        }
    })
}

enum Declared {
    Value(Value),
    Unconstrained,
    NoMatch,
}

fn matches_json_kind(value: &Value, kind: &str) -> bool {
    match kind {
        "null" => value.is_null(),
        "boolean" => value.is_boolean(),
        "integer" => value.as_i64().is_some() || value.as_u64().is_some(),
        "number" => value.is_number(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        _ => false,
    }
}

fn declared_value(raw: &str, schema: Option<&Value>, depth: usize) -> Result<Declared> {
    let Some(schema) = schema else {
        return Ok(Declared::Value(Value::String(raw.into())));
    };
    if depth >= 128 {
        return Ok(Declared::Unconstrained);
    }
    if let Some(allowed) = schema.as_bool() {
        return Ok(if allowed {
            Declared::Unconstrained
        } else {
            Declared::NoMatch
        });
    }
    let types = schema.get("type");
    if types == Some(&Value::String("string".into())) {
        return Ok(Declared::Value(Value::String(raw.into())));
    }
    if types.is_none() {
        if let Some(constant) = schema.get("const") {
            return Ok(if constant.is_string() {
                Declared::Value(Value::String(raw.into()))
            } else {
                Declared::NoMatch
            });
        }
        if let Some(values) = schema.get("enum").and_then(Value::as_array) {
            if !values.is_empty() && values.iter().all(Value::is_string) {
                return Ok(Declared::Value(Value::String(raw.into())));
            }
            return Ok(Declared::NoMatch);
        }
        for key in ["anyOf", "oneOf"] {
            if let Some(branches) = schema.get(key).and_then(Value::as_array) {
                let mut string_fallback = None;
                let mut unconstrained = false;
                let mut invalid = None;
                for branch in branches {
                    match declared_value(raw, Some(branch), depth + 1) {
                        Ok(Declared::Value(value)) if !value.is_string() => {
                            return Ok(Declared::Value(value));
                        }
                        Ok(Declared::Value(value)) => {
                            string_fallback.get_or_insert(value);
                        }
                        Ok(Declared::Unconstrained) => unconstrained = true,
                        Ok(Declared::NoMatch) => {}
                        Err(error) => invalid = invalid.or(Some(error)),
                    }
                }
                if unconstrained {
                    return Ok(Declared::Unconstrained);
                }
                if let Some(value) = string_fallback {
                    return Ok(Declared::Value(value));
                }
                return invalid.map_or(Ok(Declared::NoMatch), Err);
            }
        }
        if let Some(branches) = schema.get("allOf").and_then(Value::as_array) {
            let mut string_fallback = None;
            let mut all_unconstrained = true;
            let mut invalid = None;
            for branch in branches {
                match declared_value(raw, Some(branch), depth + 1) {
                    Ok(Declared::Value(value)) if !value.is_string() => {
                        return Ok(Declared::Value(value));
                    }
                    Ok(Declared::Value(value)) => {
                        all_unconstrained = false;
                        string_fallback.get_or_insert(value);
                    }
                    Ok(Declared::Unconstrained) => {}
                    Ok(Declared::NoMatch) => all_unconstrained = false,
                    Err(error) => {
                        all_unconstrained = false;
                        invalid = invalid.or(Some(error));
                    }
                }
            }
            if let Some(value) = string_fallback {
                return Ok(Declared::Value(value));
            }
            if all_unconstrained {
                return Ok(Declared::Unconstrained);
            }
            return invalid.map_or(Ok(Declared::NoMatch), Err);
        }
        return Ok(Declared::Unconstrained);
    }
    let kinds: Vec<_> = match types {
        Some(Value::String(kind)) => vec![kind.as_str()],
        Some(Value::Array(kinds)) => kinds.iter().filter_map(Value::as_str).collect(),
        _ => return Err("invalid tool parameter type declaration".into()),
    };
    let parsed: std::result::Result<Value, _> = serde_json::from_str(raw);
    let mut allow_string = false;
    for kind in kinds {
        if kind == "string" {
            allow_string = true;
            continue;
        }
        if let Ok(value) = &parsed
            && matches_json_kind(value, kind)
        {
            return Ok(Declared::Value(value.clone()));
        }
    }
    if allow_string {
        return Ok(Declared::Value(Value::String(raw.into())));
    }
    Ok(Declared::NoMatch)
}

#[cfg(kani)]
mod kani_proofs;

#[cfg(test)]
mod tests {
    use super::*;

    struct MultiCallDialect;
    impl ToolDialect for MultiCallDialect {
        const NAME: &'static str = "multi";
        const TRIM_NEWLINES: bool = false;
        const OPEN: &'static str = "<T>";
        const CLOSE: &'static str = "</T>";
        fn parse(body: &str, _tools: &[Value]) -> Result<Vec<(String, String)>> {
            Ok(body
                .split(',')
                .map(|name| (name.to_owned(), "{}".to_owned()))
                .collect())
        }
        fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
            Self::parse(body, tools)
        }
        fn starts_call(text: &str) -> Option<bool> {
            let rest = text.strip_prefix(Self::OPEN).unwrap_or(text);
            if rest.is_empty() || rest == "maybe" {
                None
            } else {
                Some(true)
            }
        }
    }

    #[test]
    fn emit_calls_and_finish_track_call_indices_and_reject_unconfirmed_or_json_string() {
        let mut parser = TaggedOutput::<MultiCallDialect>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: vec![serde_json::json!({"function": {"name": "a"}})],
        });
        let first = parser.push(Input::Text("<T>a</T><T>b,c")).unwrap();
        assert_eq!(parser.calls, 1);
        assert!(matches!(first[0], Event::ToolBegin { index: 0, .. }));
        let rest = parser.finish(Termination::Eos).unwrap();
        assert_eq!(parser.calls, 3);
        let indices: Vec<_> = rest
            .iter()
            .filter_map(|e| match e {
                Event::ToolBegin { index, .. } => Some(*index),
                _ => None,
            })
            .collect();
        assert_eq!(indices, vec![1, 2]);

        // Unconfirmed opener promoted at finish is rejected even if parse_eos would succeed.
        let mut undecided = TaggedOutput::<MultiCallDialect>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: vec![serde_json::json!({"function": {"name": "maybe"}})],
        });
        assert!(undecided.push(Input::Text("<T>maybe")).unwrap().is_empty());
        assert!(undecided.finish(Termination::Eos).is_err());

        // Unfinished JSON string inside TaggedTools is rejected at EOS even if confirmed.
        let mut tools = TaggedTools::<MultiCallDialect> {
            dialect: std::marker::PhantomData,
            buffer: "a".into(),
            close: MultiCallDialect::CLOSE.into(),
            search_from: 0,
            in_json_string: true,
            in_value: false,
            escaped: false,
            confirmed: true,
            outer_closed: false,
            tools: Arc::from([]),
            index: 0,
        };
        assert!(tools.finish(Termination::Eos).is_err());
    }

    // Verbatim pre-optimization reference parser used for exhaustive differential parity
    // verification across dialects, chunk boundaries, token-gated delimiters, and EOS paths.
    mod reference {
        use super::*;

        fn ref_partial_marker(text: &str, markers: &[&str]) -> usize {
            let mut best = 0;
            for marker in markers {
                let mut len = text.len().min(marker.len().saturating_sub(1));
                while len > best {
                    if marker.is_char_boundary(len) && text.ends_with(&marker[..len]) {
                        best = len;
                        break;
                    }
                    len -= 1;
                }
            }
            best
        }

        fn ref_advance_json_string(bytes: &[u8], in_string: &mut bool, escaped: &mut bool) {
            for &b in bytes {
                if *escaped {
                    *escaped = false;
                } else if *in_string && b == b'\\' {
                    *escaped = true;
                } else if b == b'"' {
                    *in_string = !*in_string;
                }
            }
        }

        struct RefThinkReasoning<D: ToolDialect> {
            dialect: std::marker::PhantomData<D>,
            buffer: String,
            open: String,
            close: String,
            tool_open: String,
            trim_newlines: usize,
            tools: bool,
            trim_wrap: bool,
            tool_ends_reasoning: bool,
            tool_undecided: bool,
            finishing: bool,
            open_token: bool,
            close_token: bool,
            offsets: Vec<usize>,
            end: usize,
        }

        impl<D: ToolDialect> RefThinkReasoning<D> {
            fn find_delimiter(&self, text: &str, start: usize, close: bool) -> Option<usize> {
                let (marker, token) = if close {
                    (&self.close, self.close_token)
                } else {
                    (&self.open, self.open_token)
                };
                if !token {
                    return text.find(marker.as_str());
                }
                self.offsets
                    .iter()
                    .filter_map(|offset| offset.checked_sub(start))
                    .find(|&at| {
                        text.get(at..)
                            .is_some_and(|rest| rest.starts_with(marker.as_str()))
                    })
            }

            fn without_open(&self, text: &str, start: usize) -> String {
                if !self.tool_ends_reasoning {
                    return text.to_owned();
                }
                if !self.open_token {
                    return text.replace(&self.open, "");
                }
                let mut kept = String::with_capacity(text.len());
                let mut from = 0;
                for at in self
                    .offsets
                    .iter()
                    .filter_map(|offset| offset.checked_sub(start))
                {
                    if at >= from
                        && text
                            .get(at..)
                            .is_some_and(|rest| rest.starts_with(&self.open))
                    {
                        kept.push_str(&text[from..at]);
                        from = at + self.open.len();
                    }
                }
                kept.push_str(&text[from..]);
                kept
            }

            fn push(&mut self, input: Input<'_>) -> Result<Progress> {
                let Input::Text(text) = input else {
                    return Ok(Progress::default());
                };
                self.buffer.push_str(text);
                while self.trim_newlines > 0 && !self.buffer.is_empty() {
                    if self.buffer.starts_with('\n') {
                        self.buffer.remove(0);
                        self.trim_newlines -= 1;
                    } else {
                        self.trim_newlines = 0;
                    }
                }
                let start = self.end - self.buffer.len();
                let mut progress = Progress::default();
                let mut boundary = self
                    .find_delimiter(&self.buffer, start, true)
                    .map(|at| (at, self.close.len()));
                let mut undecided = None;
                if self.tools && self.tool_ends_reasoning && !self.tool_open.is_empty() {
                    for (at, _) in self.buffer.match_indices(self.tool_open.as_str()) {
                        if boundary.is_some_and(|(end, _)| end < at) {
                            break;
                        }
                        match D::starts_call(&self.buffer[at..]) {
                            Some(false) => continue,
                            None if !self.finishing => {
                                undecided = Some(at);
                                boundary = None;
                            }
                            _ => boundary = Some((at, 0)),
                        }
                        break;
                    }
                }
                self.tool_undecided = undecided.is_some();
                if let Some((end, consumed)) = boundary {
                    let text = &self.buffer[..end];
                    let text = if self.trim_wrap {
                        text.strip_suffix('\n').unwrap_or(text)
                    } else {
                        text
                    };
                    let text = self.without_open(text, start);
                    if !text.is_empty() {
                        progress.events.push(Event::Reasoning(text));
                    }
                    self.buffer.drain(..end + consumed);
                    progress.remainder = Some(std::mem::take(&mut self.buffer));
                } else {
                    let mut hold = if self.close_token {
                        usize::from(self.trim_wrap && self.buffer.ends_with('\n'))
                    } else {
                        ref_partial_marker(&self.buffer, &[&self.close, &format!("\n{}", self.close)])
                    };
                    if self.tool_ends_reasoning {
                        if !self.open_token {
                            hold = hold.max(ref_partial_marker(&self.buffer, &[&self.open]));
                        }
                        if self.tools && !self.tool_open.is_empty() {
                            hold = hold
                                .max(ref_partial_marker(&self.buffer, &[self.tool_open.as_str()]));
                        }
                    }
                    if let Some(at) = undecided {
                        let line = self.buffer[..at].trim_end_matches('\n').len();
                        hold = hold.max(self.buffer.len() - line);
                    }
                    let visible = self.buffer.len() - hold;
                    let text = self.without_open(&self.buffer[..visible], start);
                    self.buffer.drain(..visible);
                    if !text.is_empty() {
                        progress.events.push(Event::Reasoning(text));
                    }
                }
                Ok(progress)
            }

            fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
                let text = std::mem::take(&mut self.buffer);
                Ok(
                    if text.is_empty()
                        || matches!(cause, Termination::Cancelled | Termination::ExecutionError)
                    {
                        vec![]
                    } else {
                        vec![Event::Reasoning(text)]
                    },
                )
            }
        }

        struct RefTaggedTools<D: ToolDialect> {
            dialect: std::marker::PhantomData<D>,
            buffer: String,
            close: String,
            search_from: usize,
            in_json_string: bool,
            in_value: bool,
            escaped: bool,
            confirmed: bool,
            outer_closed: bool,
            tools: Arc<[Value]>,
            index: usize,
        }

        impl<D: ToolDialect> RefTaggedTools<D> {
            fn eos_decision(&self, cause: Termination) -> EosDecision {
                if matches!(
                    cause,
                    Termination::Cancelled
                        | Termination::ExecutionError
                        | Termination::UserStop
                        | Termination::ProtocolStop
                        | Termination::OutputLimit
                ) {
                    EosDecision::Omit
                } else if !self.confirmed || self.in_json_string || self.in_value {
                    EosDecision::Reject
                } else {
                    EosDecision::ParseEos
                }
            }

            fn emit_calls(&self, calls: Vec<(String, String)>) -> Vec<Event> {
                let mut events = Vec::with_capacity(calls.len() * 3);
                for (offset, (name, arguments)) in calls.into_iter().enumerate() {
                    let index = self.index + offset;
                    events.push(Event::ToolBegin {
                        index,
                        name,
                        id: None,
                    });
                    events.push(Event::ToolArguments {
                        index,
                        text: arguments,
                    });
                    events.push(Event::ToolEnd { index });
                }
                events
            }

            fn push(&mut self, input: Input<'_>) -> Result<Progress> {
                let Input::Text(text) = input else {
                    return Ok(Progress::default());
                };
                self.buffer.push_str(text);
                if self.buffer.len() > 1024 * 1024 {
                    return Err("tool call exceeds the 1 MiB parser bound".into());
                }
                let calls = loop {
                    if self.in_json_string {
                        while self.search_from < self.buffer.len() {
                            let b = self.buffer.as_bytes()[self.search_from];
                            self.search_from += 1;
                            if self.escaped {
                                self.escaped = false;
                            } else if b == b'\\' {
                                self.escaped = true;
                            } else if b == b'"' {
                                self.in_json_string = false;
                                break;
                            }
                        }
                        if self.in_json_string {
                            return Ok(Progress::default());
                        }
                    }
                    if self.in_value {
                        match D::scan_value_end(&self.buffer[self.search_from..]) {
                            Ok(advance) => {
                                self.search_from += advance;
                                self.in_value = false;
                            }
                            Err(advance) => {
                                self.search_from += advance;
                                return Ok(Progress::default());
                            }
                        }
                    }
                    let tail = &self.buffer[self.search_from..];
                    let (inner, inner_len) = match D::FUNCTION {
                        Some((_, close)) => (tail.find(close), close.len()),
                        None => (None, 0),
                    };
                    let Some((end, consumed, outer_closed)) = select_candidate(
                        tail.find(self.close.as_str()),
                        self.close.len(),
                        inner,
                        inner_len,
                    ) else {
                        return Ok(Progress::default());
                    };
                    let prev = self.search_from;
                    let end = prev + end;
                    self.search_from = prev + consumed;
                    if D::JSON_BODY {
                        ref_advance_json_string(
                            &self.buffer.as_bytes()[prev..end],
                            &mut self.in_json_string,
                            &mut self.escaped,
                        );
                        if self.in_json_string {
                            ref_advance_json_string(
                                &self.buffer.as_bytes()[end..self.search_from],
                                &mut self.in_json_string,
                                &mut self.escaped,
                            );
                            continue;
                        }
                    }
                    match D::parse_candidate(&self.buffer[..end], &self.tools)? {
                        Candidate::Complete(calls) => {
                            self.buffer.drain(..self.search_from);
                            self.search_from = 0;
                            self.in_json_string = false;
                            self.in_value = false;
                            self.escaped = false;
                            self.outer_closed = outer_closed;
                            break calls;
                        }
                        Candidate::InJsonString => self.in_json_string = true,
                        Candidate::IncompleteValue => self.in_value = true,
                    }
                };
                Ok(Progress {
                    events: self.emit_calls(calls),
                    remainder: Some(std::mem::take(&mut self.buffer)),
                })
            }

            fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
                let decision = self.eos_decision(cause);
                let body = std::mem::take(&mut self.buffer);
                self.search_from = 0;
                self.in_json_string = false;
                self.in_value = false;
                self.escaped = false;
                match decision {
                    EosDecision::Omit => Ok(vec![]),
                    EosDecision::Reject => Err(TaggedTools::<D>::incomplete_error()),
                    EosDecision::ParseEos => {
                        let calls = D::parse_eos(&body, &self.tools)?;
                        Ok(self.emit_calls(calls))
                    }
                }
            }
        }

        pub(super) struct RefTaggedOutput<D: ToolDialect> {
            received: usize,
            spans: Vec<Option<std::ops::Range<usize>>>,
            reasoning_enabled: bool,
            initial_close: bool,
            mode: Mode,
            structured: bool,
            outer_tool_pending: bool,
            buffer: String,
            trim_newlines: usize,
            tools: Arc<[Value]>,
            tool_open: String,
            tool_close: String,
            reasoning: RefThinkReasoning<D>,
            tool: Option<RefTaggedTools<D>>,
            calls: usize,
            finishing: bool,
            delimiter_tokens: Vec<(u32, String)>,
            pending_delimiters: VecDeque<String>,
            pending_text: String,
        }

        impl<D: ToolDialect> RefTaggedOutput<D> {
            pub(super) fn new(config: OutputConfig) -> Self {
                let tools = !config.tools.is_empty();
                let definitions: Arc<[Value]> = config.tools.into();
                Self {
                    received: 0,
                    spans: vec![],
                    reasoning_enabled: true,
                    initial_close: false,
                    mode: match config.start {
                        OutputStart::Content
                        | OutputStart::RecipientHeader
                        | OutputStart::RecipientFrame => Mode::Content,
                        OutputStart::Reasoning => Mode::Reasoning,
                        OutputStart::ToolBody => Mode::Tool,
                    },
                    structured: config.structured,
                    outer_tool_pending: false,
                    buffer: String::new(),
                    trim_newlines: 0,
                    tools: definitions.clone(),
                    tool_open: D::OPEN.to_owned(),
                    tool_close: D::CLOSE.to_owned(),
                    reasoning: RefThinkReasoning {
                        buffer: String::new(),
                        open: "<think>".into(),
                        close: "</think>".into(),
                        tool_open: D::OPEN.to_owned(),
                        trim_newlines: 0,
                        tools,
                        trim_wrap: D::TRIM_NEWLINES,
                        tool_ends_reasoning: D::TOOL_ENDS_REASONING,
                        tool_undecided: false,
                        finishing: false,
                        dialect: std::marker::PhantomData,
                        open_token: false,
                        close_token: false,
                        offsets: vec![],
                        end: 0,
                    },
                    tool: (config.start == OutputStart::ToolBody).then(|| RefTaggedTools {
                        dialect: std::marker::PhantomData,
                        buffer: String::new(),
                        close: D::CLOSE.to_owned(),
                        search_from: 0,
                        in_json_string: false,
                        in_value: false,
                        escaped: false,
                        confirmed: true,
                        outer_closed: false,
                        tools: definitions,
                        index: 0,
                    }),
                    calls: 0,
                    finishing: false,
                    delimiter_tokens: vec![],
                    pending_delimiters: VecDeque::new(),
                    pending_text: String::new(),
                }
            }

            pub(super) fn with_tool_delimiters(mut self, open: &str, close: &str) -> Self {
                self.tool_open = open.to_owned();
                self.tool_close = close.to_owned();
                self.reasoning.tool_open = open.to_owned();
                if let Some(tool) = &mut self.tool {
                    tool.close = close.to_owned();
                }
                self
            }

            pub(super) fn with_reasoning(
                mut self,
                syntax: Option<&crate::model::contract::ReasoningParser>,
                control_tokens: &[(u32, String)],
            ) -> Self {
                self.reasoning_enabled = syntax.is_some();
                if let Some(syntax) = syntax {
                    self.reasoning.open.clone_from(&syntax.open);
                    self.reasoning.close.clone_from(&syntax.close);
                    self.initial_close = matches!(self.mode, Mode::Content)
                        && syntax.kind == crate::model::contract::ReasoningParserKind::MmThink;
                    self.delimiter_tokens = control_tokens
                        .iter()
                        .filter(|(_, marker)| *marker == syntax.open || *marker == syntax.close)
                        .cloned()
                        .collect();
                    self.reasoning.open_token =
                        self.delimiter_tokens.iter().any(|(_, m)| *m == syntax.open);
                    self.reasoning.close_token = self
                        .delimiter_tokens
                        .iter()
                        .any(|(_, m)| *m == syntax.close);
                }
                self.reasoning.trim_wrap = syntax.is_some_and(|s| s.wrapping_newlines > 0);
                self.reasoning.tool_ends_reasoning = !self.tool_open.is_empty()
                    && syntax
                        .is_some_and(|s| s.terminal_markers.iter().any(|m| m == &self.tool_open));
                self
            }

            pub(super) fn reasoning_open(&self) -> bool {
                matches!(self.mode, Mode::Reasoning) && !self.reasoning.tool_undecided
            }

            pub(super) fn content_spans(&self) -> Vec<Option<std::ops::Range<usize>>> {
                self.spans.clone()
            }

            pub(super) fn consumed_bytes(&self) -> usize {
                self.received - self.buffer.len()
            }

            pub(super) fn push(&mut self, input: Input<'_>) -> Result<Vec<Event>> {
                self.spans.clear();
                let text = match input {
                    Input::Token(token) => {
                        if let Some((_, marker)) =
                            self.delimiter_tokens.iter().find(|(id, _)| *id == token)
                        {
                            self.pending_delimiters.push_back(marker.clone());
                            return Ok(vec![]);
                        }
                        return match self.mode {
                            Mode::Reasoning => self.reasoning.push(input).map(|p| p.events),
                            Mode::Tool => self.tool.as_mut().unwrap().push(input).map(|p| p.events),
                            _ => Ok(vec![]),
                        };
                    }
                    Input::Text(text) => text,
                };
                self.pending_text.push_str(text);
                let mut output = Vec::new();
                while let Some(marker) = self.pending_delimiters.front() {
                    let Some(at) = self.pending_text.find(marker.as_str()) else {
                        let visible = self.pending_text.len()
                            - ref_partial_marker(&self.pending_text, &[marker]);
                        let text: String = self.pending_text.drain(..visible).collect();
                        output.extend(self.parse(&text)?);
                        return Ok(output);
                    };
                    let end = at + marker.len();
                    self.reasoning.offsets.push(self.received + at);
                    self.pending_delimiters.pop_front();
                    let text: String = self.pending_text.drain(..end).collect();
                    output.extend(self.parse(&text)?);
                }
                let text = std::mem::take(&mut self.pending_text);
                output.extend(self.parse(&text)?);
                let unparsed = self.buffer.len()
                    + self.reasoning.buffer.len()
                    + self.tool.as_ref().map_or(0, |tool| tool.buffer.len());
                let floor = self.received.saturating_sub(unparsed);
                self.reasoning.offsets.retain(|&offset| offset >= floor);
                Ok(output)
            }

            pub(super) fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
                self.pending_delimiters.clear();
                if matches!(cause, Termination::Cancelled | Termination::ExecutionError) {
                    self.pending_text.clear();
                    self.buffer.clear();
                    return match self.mode {
                        Mode::Reasoning => self.reasoning.finish(cause),
                        Mode::Tool => self.tool.as_mut().unwrap().finish(cause),
                        _ => Ok(vec![]),
                    };
                }
                self.finishing = true;
                self.reasoning.finishing = true;
                let mut output = self.push(Input::Text(""))?;
                match self.mode {
                    Mode::Reasoning => output.extend(self.reasoning.finish(cause)?),
                    Mode::Tool => {
                        let events = self.tool.as_mut().unwrap().finish(cause)?;
                        self.calls += events
                            .iter()
                            .filter(|event| matches!(event, Event::ToolBegin { .. }))
                            .count();
                        output.extend(events);
                    }
                    _ => {
                        let start = self.received - self.buffer.len();
                        let text = std::mem::take(&mut self.buffer);
                        if !text.is_empty() {
                            self.spans.push(Some(start..start + text.len()));
                            output.push(Event::Content(text));
                        }
                    }
                }
                Ok(output)
            }

            fn parse(&mut self, text: &str) -> Result<Vec<Event>> {
                self.received += text.len();
                self.buffer.push_str(text);
                let mut output = Vec::new();
                loop {
                    while self.trim_newlines > 0 {
                        if self.buffer.is_empty() {
                            return Ok(output);
                        }
                        if self.buffer.starts_with('\n') {
                            self.buffer.remove(0);
                            self.trim_newlines -= 1;
                        } else {
                            self.trim_newlines = 0;
                        }
                    }
                    match self.mode {
                        Mode::Verbatim => {
                            let start = self.received - self.buffer.len();
                            let text = std::mem::take(&mut self.buffer);
                            if !text.is_empty() {
                                self.spans.push(Some(start..start + text.len()));
                                output.push(Event::Content(text));
                            }
                            return Ok(output);
                        }
                        Mode::Reasoning | Mode::Tool => {
                            let text = std::mem::take(&mut self.buffer);
                            let reasoning = matches!(self.mode, Mode::Reasoning);
                            let progress = if reasoning {
                                self.reasoning.end = self.received;
                                self.reasoning.push(Input::Text(&text))?
                            } else {
                                self.tool.as_mut().unwrap().push(Input::Text(&text))?
                            };
                            self.calls += progress
                                .events
                                .iter()
                                .filter(|event| matches!(event, Event::ToolBegin { .. }))
                                .count();
                            output.extend(progress.events);
                            let Some(remainder) = progress.remainder else {
                                return Ok(output);
                            };
                            self.buffer = remainder;
                            self.mode = Mode::Content;
                            if reasoning {
                                self.trim_newlines = if self.reasoning.trim_wrap { 2 } else { 0 };
                            } else {
                                let outer_closed =
                                    self.tool.as_ref().is_some_and(|tool| tool.outer_closed);
                                self.tool = None;
                                self.outer_tool_pending = D::FUNCTION.is_some() && !outer_closed;
                            }
                        }
                        Mode::Content => {
                            if self.initial_close {
                                let start = self.received - self.buffer.len();
                                if self.buffer.is_empty()
                                    || (!self.reasoning.close_token
                                        && self.reasoning.close.starts_with(&self.buffer)
                                        && self.buffer.len() < self.reasoning.close.len())
                                {
                                    return Ok(output);
                                }
                                self.initial_close = false;
                                if self.reasoning.find_delimiter(&self.buffer, start, true)
                                    == Some(0)
                                {
                                    self.buffer.drain(..self.reasoning.close.len());
                                    continue;
                                }
                            }
                            if self.outer_tool_pending {
                                let text = self.buffer.trim_start();
                                if text.is_empty()
                                    || (self.tool_close.starts_with(text)
                                        && text.len() < self.tool_close.len())
                                    || D::FUNCTION.is_some_and(|(open, _)| {
                                        open.starts_with(text) && text.len() < open.len()
                                    })
                                {
                                    return Ok(output);
                                }
                                self.outer_tool_pending = false;
                                if !self.tool_close.is_empty()
                                    && text.starts_with(self.tool_close.as_str())
                                {
                                    let at = self.buffer.find(self.tool_close.as_str()).unwrap();
                                    self.buffer.drain(..at + self.tool_close.len());
                                    continue;
                                }
                                if D::FUNCTION.is_some_and(|(open, _)| text.starts_with(open)) {
                                    let whitespace = self.buffer.len() - text.len();
                                    self.buffer.drain(..whitespace);
                                }
                            }
                            let start = self.received - self.buffer.len();
                            if self.structured {
                                let text = self.buffer.trim_start();
                                if text.is_empty() {
                                    return Ok(output);
                                }
                                let markers = [
                                    self.tool_open.as_str(),
                                    self.tool_close.as_str(),
                                    D::FUNCTION.map_or(self.tool_open.as_str(), |(open, _)| open),
                                    if self.reasoning.close_token {
                                        ""
                                    } else {
                                        self.reasoning.close.as_str()
                                    },
                                ];
                                let control = markers
                                    .iter()
                                    .filter(|marker| !marker.is_empty())
                                    .any(|marker| {
                                        text.starts_with(marker) || marker.starts_with(text)
                                    })
                                    || (self.reasoning.close_token
                                        && self.reasoning.find_delimiter(&self.buffer, start, true)
                                            == Some(self.buffer.len() - text.len()));
                                if !control {
                                    self.mode = Mode::Verbatim;
                                    continue;
                                }
                            }
                            if (self.reasoning.tool_ends_reasoning || self.reasoning.close_token)
                                && let Some(at) =
                                    self.reasoning.find_delimiter(&self.buffer, start, true)
                            {
                                let earlier = self
                                    .reasoning
                                    .find_delimiter(&self.buffer, start, false)
                                    .is_some_and(|opener| opener < at)
                                    || (!self.tools.is_empty()
                                        && [
                                            self.tool_open.as_str(),
                                            D::FUNCTION
                                                .map_or(self.tool_open.as_str(), |(open, _)| open),
                                        ]
                                        .iter()
                                        .filter(|marker| !marker.is_empty())
                                        .flat_map(|marker| self.buffer[..at].match_indices(marker))
                                        .any(|(open, _)| {
                                            D::starts_call(&self.buffer[open..]) != Some(false)
                                        }));
                                if !earlier {
                                    let prefix: String = self.buffer.drain(..at).collect();
                                    self.buffer.drain(..self.reasoning.close.len());
                                    if !prefix.is_empty() {
                                        self.spans.push(Some(start..start + prefix.len()));
                                        output.push(Event::Content(prefix));
                                    }
                                    continue;
                                }
                            }
                            let mut marker = self
                                .reasoning_enabled
                                .then(|| self.reasoning.find_delimiter(&self.buffer, start, false))
                                .flatten()
                                .map(|at| (at, false));
                            let mut bare_function = false;
                            let mut confirmed = true;
                            let mut undecided = None;
                            if !self.tools.is_empty() && !self.tool_open.is_empty() {
                                let mut openers: Vec<_> = self
                                    .buffer
                                    .match_indices(self.tool_open.as_str())
                                    .chain(
                                        D::FUNCTION
                                            .into_iter()
                                            .flat_map(|(open, _)| self.buffer.match_indices(open)),
                                    )
                                    .collect();
                                openers.sort_unstable();
                                for (at, opener) in openers {
                                    if marker.is_some_and(|(first, _)| first < at) {
                                        break;
                                    }
                                    match D::starts_call(&self.buffer[at..]) {
                                        Some(false) => continue,
                                        None if !self.finishing => undecided = Some(at),
                                        decision => {
                                            marker = Some((at, true));
                                            bare_function = opener != self.tool_open.as_str();
                                            confirmed = decision == Some(true);
                                        }
                                    }
                                    break;
                                }
                            }
                            if let Some((at, tool)) = marker {
                                let prefix = &self.buffer[..at];
                                let prefix = if tool && D::TRIM_NEWLINES {
                                    if self.calls == 0 {
                                        prefix.strip_suffix("\n\n").unwrap_or(prefix)
                                    } else {
                                        prefix.strip_suffix('\n').unwrap_or(prefix)
                                    }
                                } else {
                                    prefix
                                };
                                if !prefix.is_empty() {
                                    let start = self.received - self.buffer.len();
                                    self.spans.push(Some(start..start + prefix.len()));
                                    output.push(Event::Content(prefix.to_owned()));
                                }
                                self.buffer.drain(
                                    ..at + if bare_function {
                                        0
                                    } else if tool {
                                        self.tool_open.len()
                                    } else {
                                        self.reasoning.open.len()
                                    },
                                );
                                self.mode = if tool { Mode::Tool } else { Mode::Reasoning };
                                if tool {
                                    self.tool = Some(RefTaggedTools {
                                        dialect: std::marker::PhantomData,
                                        buffer: String::new(),
                                        close: self.tool_close.clone(),
                                        search_from: 0,
                                        in_json_string: false,
                                        in_value: false,
                                        escaped: false,
                                        confirmed,
                                        outer_closed: false,
                                        tools: self.tools.clone(),
                                        index: self.calls,
                                    });
                                } else {
                                    self.reasoning = RefThinkReasoning {
                                        dialect: std::marker::PhantomData,
                                        buffer: String::new(),
                                        open: self.reasoning.open.clone(),
                                        close: self.reasoning.close.clone(),
                                        tool_open: self.tool_open.clone(),
                                        trim_newlines: u8::from(self.reasoning.trim_wrap) as usize,
                                        trim_wrap: self.reasoning.trim_wrap,
                                        tool_ends_reasoning: self.reasoning.tool_ends_reasoning,
                                        tool_undecided: false,
                                        tools: !self.tools.is_empty(),
                                        finishing: self.finishing,
                                        open_token: self.reasoning.open_token,
                                        close_token: self.reasoning.close_token,
                                        offsets: std::mem::take(&mut self.reasoning.offsets),
                                        end: self.received,
                                    };
                                }
                            } else {
                                let newline = format!("\n{}", self.tool_open);
                                let double_newline = format!("\n\n{}", self.tool_open);
                                let mut markers = vec![];
                                if self.reasoning_enabled && !self.reasoning.open_token {
                                    markers.push(self.reasoning.open.as_str());
                                }
                                if !self.tools.is_empty() && !self.tool_open.is_empty() {
                                    markers.extend([
                                        self.tool_open.as_str(),
                                        &double_newline,
                                        &newline,
                                    ]);
                                }
                                let mut hold = ref_partial_marker(&self.buffer, &markers);
                                if self.reasoning.tool_ends_reasoning && !self.reasoning.close_token
                                {
                                    hold = hold.max(ref_partial_marker(
                                        &self.buffer,
                                        &[self.reasoning.close.as_str()],
                                    ));
                                }
                                if !self.tools.is_empty()
                                    && let Some((open, _)) = D::FUNCTION
                                {
                                    hold = hold.max(ref_partial_marker(
                                        &self.buffer,
                                        &[open, self.tool_close.as_str()],
                                    ));
                                }
                                if let Some(at) = undecided {
                                    hold = hold.max(
                                        self.buffer.len()
                                            - self.buffer[..at].trim_end_matches('\n').len(),
                                    );
                                }
                                let start = self.received - self.buffer.len();
                                let text: String =
                                    self.buffer.drain(..self.buffer.len() - hold).collect();
                                if !text.is_empty() {
                                    self.spans.push(Some(start..start + text.len()));
                                    output.push(Event::Content(text));
                                }
                                return Ok(output);
                            }
                        }
                    }
                }
            }
        }
    }

    fn split_utf8_chunks<'a>(s: &'a str, rng: &mut u64, mode: usize) -> Vec<&'a str> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < s.len() {
            let step = match mode {
                0 => 1,
                1 => 2,
                2 => 5,
                3 => {
                    *rng = rng
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    1 + ((*rng as usize) % 11)
                }
                _ => s.len() - i,
            };
            let mut end = (i + step).min(s.len());
            while end < s.len() && !s.is_char_boundary(end) {
                end += 1;
            }
            out.push(&s[i..end]);
            i = end;
        }
        out
    }

    fn assert_parsers_match<D: ToolDialect>(
        mut opt: TaggedOutput<D>,
        mut reference: reference::RefTaggedOutput<D>,
        inputs: &[Input<'_>],
        cause: Termination,
        label: &str,
    ) {
        for (idx, &inp) in inputs.iter().enumerate() {
            let got = opt.push(inp);
            let exp = reference.push(inp);
            match (got, exp) {
                (Ok(g), Ok(e)) => {
                    assert_eq!(g, e, "{label} push #{idx} events mismatch");
                    assert_eq!(
                        opt.content_spans(),
                        reference.content_spans(),
                        "{label} push #{idx} spans mismatch"
                    );
                    assert_eq!(
                        opt.consumed_bytes(),
                        reference.consumed_bytes(),
                        "{label} push #{idx} consumed_bytes mismatch"
                    );
                    assert_eq!(
                        opt.reasoning_open(),
                        reference.reasoning_open(),
                        "{label} push #{idx} reasoning_open mismatch"
                    );
                }
                (Err(_), Err(_)) => return,
                (g, e) => panic!("{label} push #{idx} result mismatch: opt={g:?} ref={e:?}"),
            }
        }
        let got_end = opt.finish(cause);
        let exp_end = reference.finish(cause);
        match (got_end, exp_end) {
            (Ok(g), Ok(e)) => {
                assert_eq!(g, e, "{label} finish({cause:?}) events mismatch");
                assert_eq!(
                    opt.content_spans(),
                    reference.content_spans(),
                    "{label} finish({cause:?}) spans mismatch"
                );
                assert_eq!(
                    opt.consumed_bytes(),
                    reference.consumed_bytes(),
                    "{label} finish({cause:?}) consumed_bytes mismatch"
                );
            }
            (Err(_), Err(_)) => {}
            (g, e) => panic!("{label} finish({cause:?}) result mismatch: opt={g:?} ref={e:?}"),
        }
    }

    struct LocalJsonDialect;
    impl ToolDialect for LocalJsonDialect {
        const NAME: &'static str = "local json";
        const TRIM_NEWLINES: bool = false;
        const OPEN: &'static str = "<call>";
        const CLOSE: &'static str = "</call>";
        const JSON_BODY: bool = true;
        fn parse(body: &str, _tools: &[Value]) -> Result<Vec<(String, String)>> {
            let v: Value = serde_json::from_str(body.trim())
                .map_err(|e| format!("invalid json: {e}"))?;
            let name = v
                .get("name")
                .and_then(Value::as_str)
                .ok_or("missing name")?
                .to_owned();
            Ok(vec![(name, v.to_string())])
        }
        fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
            Self::parse(body, tools)
        }
    }

    struct LocalFuncDialect;
    impl ToolDialect for LocalFuncDialect {
        const NAME: &'static str = "local func";
        const TRIM_NEWLINES: bool = true;
        const OPEN: &'static str = "<tool_call>";
        const CLOSE: &'static str = "</tool_call>";
        const FUNCTION: Option<(&'static str, &'static str)> =
            Some(("<function=", "</function>"));
        const TOOL_ENDS_REASONING: bool = true;
        fn parse(body: &str, _tools: &[Value]) -> Result<Vec<(String, String)>> {
            Ok(vec![("fn".into(), body.trim().to_owned())])
        }
        fn parse_candidate(body: &str, tools: &[Value]) -> Result<Candidate> {
            if body.contains("<open_val>") && !body.contains("</open_val>") {
                return Ok(Candidate::IncompleteValue);
            }
            Self::parse(body, tools).map(Candidate::Complete)
        }
        fn scan_value_end(tail: &str) -> std::result::Result<usize, usize> {
            let end_tag = "</open_val>";
            if let Some(at) = tail.find(end_tag) {
                Ok(at + end_tag.len())
            } else {
                let mut safe = tail.len().saturating_sub(end_tag.len() - 1);
                while safe > 0 && !tail.is_char_boundary(safe) {
                    safe -= 1;
                }
                Err(safe)
            }
        }
        fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
            Self::parse(body, tools)
        }
    }

    #[test]
    fn swar_advance_json_string_matches_bytewise_oracle() {
        let mut rng: u64 = 0x517C_C1B7_2722_0A95;
        let alphabet = [b'a', b' ', b'"', b'\\', b'{', b'}', b'x', b'\n', 0xC3, 0xA9];
        for trial in 0..500usize {
            let len = trial % 97;
            let mut bytes = Vec::with_capacity(len);
            for _ in 0..len {
                rng = rng
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                bytes.push(alphabet[(rng as usize) % alphabet.len()]);
            }
            for init_in_string in [false, true] {
                for init_escaped in [false, true] {
                    let (mut a_in, mut a_esc) = (init_in_string, init_escaped);
                    let (mut b_in, mut b_esc) = (init_in_string, init_escaped);
                    advance_json_string(&bytes, &mut a_in, &mut a_esc);
                    for &b in &bytes {
                        if b_esc {
                            b_esc = false;
                        } else if b_in && b == b'\\' {
                            b_esc = true;
                        } else if b == b'"' {
                            b_in = !b_in;
                        }
                    }
                    assert_eq!((a_in, a_esc), (b_in, b_esc), "trial={trial}");
                }
            }
        }
    }

    #[test]
    fn optimized_tagged_output_matches_verbatim_reference_across_core_dialects() {
        let mut rng: u64 = 0xD1B5_4A32_D192_ED03;
        let tool_defs = vec![serde_json::json!({"function": {"name": "a"}})];

        let multi_streams = [
            "plain text with unicode café 🚀 and newlines\n\nstill content",
            "<think>\nreasoning step 1\nstep 2\n</think>\n\nfinal answer<T>a,b</T>tail",
            "<T>maybe</T>after",
            "<T>maybe",
            "<think>unclosed reasoning with <T>a",
        ];
        for (si, &stream) in multi_streams.iter().enumerate() {
            for mode in 0..5usize {
                for cause in [Termination::Eos, Termination::Cancelled, Termination::OutputLimit] {
                    let chunks = split_utf8_chunks(stream, &mut rng, mode);
                    let inputs: Vec<Input<'_>> =
                        chunks.iter().map(|&c| Input::Text(c)).collect();
                    let cfg = OutputConfig {
                        structured: false,
                        start: OutputStart::Content,
                        tools: tool_defs.clone(),
                    };
                    assert_parsers_match(
                        TaggedOutput::<MultiCallDialect>::new(cfg.clone()),
                        reference::RefTaggedOutput::<MultiCallDialect>::new(cfg),
                        &inputs,
                        cause,
                        &format!("multi[{si}] mode={mode}"),
                    );
                }
            }
        }

        let json_streams = [
            r#"pre<call>{"name":"echo","text":"has </call> and \\\"</call>\\\" inside café"}</call>post"#,
            r#"<call>{"name":"ping","x":"ok"}"#,
            r#"<call>{"name":"broken","x":"unclosed string at eos"#,
            r#"<call>{"name":"x","s":"aaaaaaaaaaaaaaaaaaaa\"</call>bbbbbbbbbbbbbbbbbbbb"}</call>"#,
            r#"<think>thinking about </think> then <call>{"name":"ok","k":"v"}</call> done"#,
        ];
        for (si, &stream) in json_streams.iter().enumerate() {
            for mode in 0..5usize {
                for start in [OutputStart::Content, OutputStart::Reasoning] {
                    let chunks = split_utf8_chunks(stream, &mut rng, mode);
                    let inputs: Vec<Input<'_>> =
                        chunks.iter().map(|&c| Input::Text(c)).collect();
                    let cfg = OutputConfig {
                        structured: false,
                        start,
                        tools: tool_defs.clone(),
                    };
                    assert_parsers_match(
                        TaggedOutput::<LocalJsonDialect>::new(cfg.clone())
                            .with_tool_delimiters("<call>", "</call>"),
                        reference::RefTaggedOutput::<LocalJsonDialect>::new(cfg)
                            .with_tool_delimiters("<call>", "</call>"),
                        &inputs,
                        Termination::Eos,
                        &format!("json[{si}] mode={mode} start={start:?}"),
                    );
                }
            }
        }

        let func_streams = [
            "<think>\nthinking <think>nested\n<tool_call><function=f><open_val>ignored </function></open_val></function></tool_call>done",
            "hello\n\n<tool_call><function=f>arg1</function>\n<function=g>arg2</function></tool_call>\ntail",
            "prefix</think>after<function=f>bare</function>end",
        ];
        let reasoning_cfg = crate::model::contract::ReasoningParser {
            kind: crate::model::contract::ReasoningParserKind::ThinkTags,
            open: "<think>".into(),
            close: "</think>".into(),
            wrapping_newlines: 2,
            terminal_markers: vec!["<tool_call>".into()],
        };
        let mm_reasoning_cfg = crate::model::contract::ReasoningParser {
            kind: crate::model::contract::ReasoningParserKind::MmThink,
            open: "<think>".into(),
            close: "</think>".into(),
            wrapping_newlines: 2,
            terminal_markers: vec!["<tool_call>".into()],
        };
        for (si, &stream) in func_streams.iter().enumerate() {
            for mode in 0..5usize {
                for structured in [false, true] {
                    let chunks = split_utf8_chunks(stream, &mut rng, mode);
                    let inputs: Vec<Input<'_>> =
                        chunks.iter().map(|&c| Input::Text(c)).collect();
                    let cfg = OutputConfig {
                        structured,
                        start: OutputStart::Content,
                        tools: tool_defs.clone(),
                    };
                    assert_parsers_match(
                        TaggedOutput::<LocalFuncDialect>::new(cfg.clone())
                            .with_reasoning(Some(&reasoning_cfg), &[]),
                        reference::RefTaggedOutput::<LocalFuncDialect>::new(cfg.clone())
                            .with_reasoning(Some(&reasoning_cfg), &[]),
                        &inputs,
                        Termination::Eos,
                        &format!("func[{si}] mode={mode} structured={structured}"),
                    );
                    assert_parsers_match(
                        TaggedOutput::<LocalFuncDialect>::new(cfg.clone())
                            .with_reasoning(Some(&mm_reasoning_cfg), &[]),
                        reference::RefTaggedOutput::<LocalFuncDialect>::new(cfg)
                            .with_reasoning(Some(&mm_reasoning_cfg), &[]),
                        &inputs,
                        Termination::Eos,
                        &format!("func_mm[{si}] mode={mode} structured={structured}"),
                    );
                }
            }
        }

        // Token-gated delimiter parity (Input::Token interleaved before split text pushes).
        let control_tokens = vec![(100u32, "<think>".to_owned()), (101u32, "</think>".to_owned())];
        let gated_inputs = [
            Input::Text("literal <think> ignored "),
            Input::Token(100),
            Input::Text("pre<th"),
            Input::Text("ink>\nreal thought\nliteral </think> "),
            Input::Token(101),
            Input::Text("end</thi"),
            Input::Text("nk>\n\nanswer"),
        ];
        let cfg = OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: tool_defs,
        };
        assert_parsers_match(
            TaggedOutput::<LocalFuncDialect>::new(cfg.clone())
                .with_reasoning(Some(&reasoning_cfg), &control_tokens),
            reference::RefTaggedOutput::<LocalFuncDialect>::new(cfg)
                .with_reasoning(Some(&reasoning_cfg), &control_tokens),
            &gated_inputs,
            Termination::Eos,
            "token_gated",
        );
    }

    #[test]
    fn tagged_tools_large_payload_advances_search_cursor_linearly() {
        let payload_len = 64 * 1024;
        let big_body: String = "a".repeat(payload_len);
        let json_stream = format!(r#"{{"name":"write","body":"{big_body}"}}</call>rest"#);
        let mut json_tools = TaggedTools::<LocalJsonDialect> {
            dialect: std::marker::PhantomData,
            buffer: String::new(),
            close: "</call>".into(),
            search_from: 0,
            in_json_string: false,
            in_value: false,
            escaped: false,
            confirmed: true,
            outer_closed: false,
            tools: Arc::from([]),
            index: 0,
        };
        let mut got_events = Vec::new();
        let mut saw_midstream = false;
        for chunk in json_stream.as_bytes().chunks(4) {
            let s = std::str::from_utf8(chunk).unwrap();
            let progress = json_tools.push(Input::Text(s)).unwrap();
            if progress.remainder.is_none() && json_tools.buffer.len() > 1024 {
                saw_midstream = true;
                assert!(
                    json_tools.buffer.len() - json_tools.search_from <= json_tools.close.len(),
                    "JSON search_from must track near buffer end linearly (len={}, search_from={})",
                    json_tools.buffer.len(),
                    json_tools.search_from
                );
            }
            got_events.extend(progress.events);
        }
        assert!(saw_midstream);
        assert_eq!(got_events.len(), 3);
        assert!(matches!(&got_events[0], Event::ToolBegin { name, .. } if name == "write"));

        let xml_stream = format!("<function=write>{big_body}</function>rest");
        let mut xml_tools = TaggedTools::<LocalFuncDialect> {
            dialect: std::marker::PhantomData,
            buffer: String::new(),
            close: "</tool_call>".into(),
            search_from: 0,
            in_json_string: false,
            in_value: false,
            escaped: false,
            confirmed: true,
            outer_closed: false,
            tools: Arc::from([]),
            index: 0,
        };
        let mut xml_events = Vec::new();
        let mut saw_xml_mid = false;
        for chunk in xml_stream.as_bytes().chunks(4) {
            let s = std::str::from_utf8(chunk).unwrap();
            let progress = xml_tools.push(Input::Text(s)).unwrap();
            if progress.remainder.is_none() && xml_tools.buffer.len() > 1024 {
                saw_xml_mid = true;
                assert!(
                    xml_tools.buffer.len() - xml_tools.search_from <= xml_tools.close.len(),
                    "non-JSON search_from must track near buffer end linearly (len={}, search_from={})",
                    xml_tools.buffer.len(),
                    xml_tools.search_from
                );
            }
            xml_events.extend(progress.events);
        }
        assert!(saw_xml_mid);
        assert_eq!(xml_events.len(), 3);
    }

    #[cfg(feature = "server")]
    #[test]
    fn optimized_tagged_output_matches_reference_across_all_server_dialects() {
        use super::super::{
            argument_tags::ArgumentTags, chatml::FunctionTags, gemma_call::GemmaCall,
            minimax_xml::MiniMaxXml, tagged_json::TaggedJson,
        };

        let mut rng: u64 = 0xCAFE_BABE_1234_9876;
        let tools = vec![serde_json::json!({
            "function": {
                "name": "search",
                "parameters": {
                    "type": "object",
                    "properties": { "q": { "type": "string" } },
                    "required": ["q"]
                }
            }
        })];

        // TaggedJson
        let s_json = r#"hi<ctrl3>{"name":"search","arguments":{"q":"café <ctrl4> \"ok\""}}</ctrl4>bye"#;
        for mode in 0..4usize {
            let chunks = split_utf8_chunks(s_json, &mut rng, mode);
            let inputs: Vec<_> = chunks.iter().map(|&c| Input::Text(c)).collect();
            let cfg = OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            };
            assert_parsers_match(
                TaggedOutput::<TaggedJson>::new(cfg.clone())
                    .with_tool_delimiters("<ctrl3>", "<ctrl4>"),
                reference::RefTaggedOutput::<TaggedJson>::new(cfg)
                    .with_tool_delimiters("<ctrl3>", "<ctrl4>"),
                &inputs,
                Termination::Eos,
                &format!("TaggedJson mode={mode}"),
            );
        }

        // FunctionTags<true> and FunctionTags<false>
        let s_chatml = "<think>\nplan\n</think>\n\n<tool_call>\n<function=search>\n<parameter=q>\nhello world\n</parameter>\n</function>\n</tool_call>\ndone";
        for mode in 0..4usize {
            let chunks = split_utf8_chunks(s_chatml, &mut rng, mode);
            let inputs: Vec<_> = chunks.iter().map(|&c| Input::Text(c)).collect();
            let cfg = OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            };
            assert_parsers_match(
                TaggedOutput::<FunctionTags<true>>::new(cfg.clone()),
                reference::RefTaggedOutput::<FunctionTags<true>>::new(cfg.clone()),
                &inputs,
                Termination::Eos,
                &format!("FunctionTags<true> mode={mode}"),
            );
            assert_parsers_match(
                TaggedOutput::<FunctionTags<false>>::new(cfg.clone()),
                reference::RefTaggedOutput::<FunctionTags<false>>::new(cfg),
                &inputs,
                Termination::Eos,
                &format!("FunctionTags<false> mode={mode}"),
            );
        }

        // ArgumentTags
        let s_glm = "<think>ok</think><tool_call>search<arg_key>q</arg_key><arg_value>rust</arg_value></tool_call>tail";
        for mode in 0..4usize {
            let chunks = split_utf8_chunks(s_glm, &mut rng, mode);
            let inputs: Vec<_> = chunks.iter().map(|&c| Input::Text(c)).collect();
            let cfg = OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            };
            assert_parsers_match(
                TaggedOutput::<ArgumentTags>::new(cfg.clone()),
                reference::RefTaggedOutput::<ArgumentTags>::new(cfg),
                &inputs,
                Termination::Eos,
                &format!("ArgumentTags mode={mode}"),
            );
        }

        // MiniMaxXml
        let s_mm = "<think>m</think><minimax:tool_call><invoke name=\"search\"><parameter name=\"q\">hello</parameter></invoke></minimax:tool_call>end";
        for mode in 0..4usize {
            let chunks = split_utf8_chunks(s_mm, &mut rng, mode);
            let inputs: Vec<_> = chunks.iter().map(|&c| Input::Text(c)).collect();
            let cfg = OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            };
            assert_parsers_match(
                TaggedOutput::<MiniMaxXml>::new(cfg.clone()),
                reference::RefTaggedOutput::<MiniMaxXml>::new(cfg),
                &inputs,
                Termination::Eos,
                &format!("MiniMaxXml mode={mode}"),
            );
        }

        // GemmaCall
        let s_gemma = "pre<|tool_call>call:search{q:<|\"|>value<|\"|>}<tool_call|>post";
        for mode in 0..4usize {
            let chunks = split_utf8_chunks(s_gemma, &mut rng, mode);
            let inputs: Vec<_> = chunks.iter().map(|&c| Input::Text(c)).collect();
            let cfg = OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            };
            assert_parsers_match(
                TaggedOutput::<GemmaCall>::new(cfg.clone()),
                reference::RefTaggedOutput::<GemmaCall>::new(cfg),
                &inputs,
                Termination::Eos,
                &format!("GemmaCall mode={mode}"),
            );
        }
    }

    #[cfg(feature = "server")]
    #[test]
    #[ignore = "off-card CPU A/B microbenchmark for TaggedOutput streaming and large tool payloads"]
    fn bench_tagged_output_streaming_ab() {
        use super::super::{
            chatml::FunctionTags, minimax_xml::MiniMaxXml, tagged_json::TaggedJson,
        };

        let tools = vec![serde_json::json!({
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "content": { "type": "string" }
                    },
                    "required": ["path", "content"]
                }
            }
        })];

        let hash_events = |events: &[Event], h: &mut u64| {
            let mix = |h: &mut u64, v: u64| {
                *h ^= v;
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            };
            let mix_str = |h: &mut u64, s: &str| {
                mix(h, s.len() as u64);
                for &b in s.as_bytes() {
                    mix(h, b as u64);
                }
            };
            for ev in events {
                match ev {
                    Event::Content(t) => {
                        mix(h, 1);
                        mix_str(h, t);
                    }
                    Event::Reasoning(t) => {
                        mix(h, 2);
                        mix_str(h, t);
                    }
                    Event::ToolBegin { index, name, .. } => {
                        mix(h, 3);
                        mix(h, *index as u64);
                        mix_str(h, name);
                    }
                    Event::ToolArguments { index, text } => {
                        mix(h, 4);
                        mix(h, *index as u64);
                        mix_str(h, text);
                    }
                    Event::ToolEnd { index } => {
                        mix(h, 5);
                        mix(h, *index as u64);
                    }
                    _ => {}
                }
            }
        };

        // 1. Plain content streaming (4,096 4-byte tokens, FunctionTags<true> with tools enabled)
        let content_tokens: Vec<&str> = (0..4_096)
            .map(|i| match i % 8 {
                0 => "the ",
                1 => "fast",
                2 => " ser",
                3 => "ver ",
                4 => "runs",
                5 => " ok.",
                6 => "1234",
                _ => " hi ",
            })
            .collect();
        let run_content = || {
            let mut p = TaggedOutput::<FunctionTags<true>>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            });
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &tok in &content_tokens {
                let ev = p.push(Input::Text(std::hint::black_box(tok))).unwrap();
                hash_events(&ev, &mut h);
            }
            let ev = p.finish(Termination::Eos).unwrap();
            hash_events(&ev, &mut h);
            h
        };

        // 2. Reasoning + Content streaming (2,048 reasoning + </think> + 2,048 content tokens)
        let run_reasoning_content = || {
            let mut p = TaggedOutput::<FunctionTags<true>>::new(OutputConfig {
                structured: false,
                start: OutputStart::Reasoning,
                tools: tools.clone(),
            });
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &tok in &content_tokens[..2_048] {
                let ev = p.push(Input::Text(std::hint::black_box(tok))).unwrap();
                hash_events(&ev, &mut h);
            }
            let ev = p.push(Input::Text(std::hint::black_box("\n</think>\n\n"))).unwrap();
            hash_events(&ev, &mut h);
            for &tok in &content_tokens[2_048..] {
                let ev = p.push(Input::Text(std::hint::black_box(tok))).unwrap();
                hash_events(&ev, &mut h);
            }
            let ev = p.finish(Termination::Eos).unwrap();
            hash_events(&ev, &mut h);
            h
        };

        // 3. 16 KiB TaggedJson tool call streamed in 4-byte chunks (with embedded closers)
        let json_body_16k = format!(
            r#"<ctrl3>{{"name":"write_file","arguments":{{"path":"a.rs","content":"{}<ctrl4>{}"}}}}<ctrl4>"#,
            "line_of_code_0123456789abcdef\\n".repeat(256),
            "tail_of_code_0123456789abcdef\\n".repeat(256),
        );
        let json_16k_chunks: Vec<&str> = json_body_16k
            .as_bytes()
            .chunks(4)
            .map(|c| std::str::from_utf8(c).unwrap())
            .collect();
        let run_json_16k = || {
            let mut p = TaggedOutput::<TaggedJson>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            })
            .with_tool_delimiters("<ctrl3>", "<ctrl4>");
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &tok in &json_16k_chunks {
                let ev = p.push(Input::Text(std::hint::black_box(tok))).unwrap();
                hash_events(&ev, &mut h);
            }
            let ev = p.finish(Termination::Eos).unwrap();
            hash_events(&ev, &mut h);
            h
        };

        // 4. 64 KiB TaggedJson tool call streamed in 4-byte chunks
        let json_body_64k = format!(
            r#"<ctrl3>{{"name":"write_file","arguments":{{"path":"big.rs","content":"{}"}}}}<ctrl4>"#,
            "fn step(x: usize) -> usize {{ x + 1 }}\\n".repeat(1_700),
        );
        let json_64k_chunks: Vec<&str> = json_body_64k
            .as_bytes()
            .chunks(4)
            .map(|c| std::str::from_utf8(c).unwrap())
            .collect();
        let run_json_64k = || {
            let mut p = TaggedOutput::<TaggedJson>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            })
            .with_tool_delimiters("<ctrl3>", "<ctrl4>");
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &tok in &json_64k_chunks {
                let ev = p.push(Input::Text(std::hint::black_box(tok))).unwrap();
                hash_events(&ev, &mut h);
            }
            let ev = p.finish(Termination::Eos).unwrap();
            hash_events(&ev, &mut h);
            h
        };

        // 5. 64 KiB MiniMaxXml tool call streamed in 4-byte chunks (non-JSON dialect)
        let xml_body_64k = format!(
            "<minimax:tool_call><invoke name=\"write_file\"><parameter name=\"path\">big.rs</parameter><parameter name=\"content\">{}</parameter></invoke></minimax:tool_call>",
            "fn step(x: usize) -> usize {{ x + 1 }}\n".repeat(1_700),
        );
        let xml_64k_chunks: Vec<&str> = xml_body_64k
            .as_bytes()
            .chunks(4)
            .map(|c| std::str::from_utf8(c).unwrap())
            .collect();
        let run_xml_64k = || {
            let mut p = TaggedOutput::<MiniMaxXml>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            });
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &tok in &xml_64k_chunks {
                let ev = p.push(Input::Text(std::hint::black_box(tok))).unwrap();
                hash_events(&ev, &mut h);
            }
            let ev = p.finish(Termination::Eos).unwrap();
            hash_events(&ev, &mut h);
            h
        };

        let run_case = |name: &str, iters: usize, f: &dyn Fn() -> u64| {
            let expected = f();
            let _ = f();
            let t0 = std::time::Instant::now();
            let mut checksum = 0u64;
            for _ in 0..iters {
                checksum = checksum.wrapping_add(f());
            }
            let us_per_stream = t0.elapsed().as_secs_f64() * 1_000_000.0 / iters as f64;
            eprintln!(
                "BENCH_TAGGED_OUTPUT case={name} iters={iters} us_per_stream={us_per_stream:.3} single_hash={expected:#018x} checksum={checksum:#018x}"
            );
            assert_eq!(checksum, expected.wrapping_mul(iters as u64));
        };

        run_case("tool_enabled_content_4k_tok", 200, &run_content);
        run_case("reasoning_then_content_4k_tok", 200, &run_reasoning_content);
        run_case("tagged_json_tool_16kib_4b", 40, &run_json_16k);
        run_case("tagged_json_tool_64kib_4b", 10, &run_json_64k);
        run_case("minimax_xml_tool_64kib_4b", 10, &run_xml_64k);
    }
}
