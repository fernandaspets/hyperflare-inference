/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Translate the official DeepSeek parser's actions into shared output events.

use super::{
    Event, Input, ModelOutput, Termination,
    tagged::{OutputConfig, OutputStart},
};
use crate::Result;
use deepseek_recipe::stream::{
    ParsingOptions, ThinkingInitialStage,
    output_parser::{ArgumentsLabel, ChunkKind, OutputAction, OutputActionSegment, OutputParser},
};
use serde::de::{Deserialize, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
#[cfg(test)]
use serde_json::Value;
use std::borrow::Cow;
use std::collections::HashSet;

const BUFFER_LIMIT: usize = 1024 * 1024;

pub(crate) const CONTROL_MARKERS: [&str; 2] = [
    deepseek_recipe_core::special_tokens::SpecialToken::ThinkingEnd.default_str(),
    deepseek_recipe_core::special_tokens::SpecialToken::Dsml.default_str(),
];

/// Finds the first byte in `bytes` that requires RFC 8259 JSON string escaping
/// (`< 0x20`, `'"'`, or `'\\'`), scanning 8 bytes per word in safe Rust.
#[inline]
fn find_json_escape_byte(bytes: &[u8]) -> Option<usize> {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const CTRL: u64 = 0x2020_2020_2020_2020;
    const QUOTE: u64 = 0x2222_2222_2222_2222;
    const BSLASH: u64 = 0x5c5c_5c5c_5c5c_5c5c;

    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        // Invariant: in each term, a lane can borrow into a higher lane only when that lower
        // lane itself sets its own 0x80 bit (`< 0x20` for `ctrl`, or `== 0` after XOR for
        // `quote`/`bslash`). Therefore `hit == 0` iff none of the 8 bytes need escaping, and
        // when `hit != 0`, `hit.trailing_zeros() >> 3` always names the exact lowest matching
        // lane (any borrow false positive sits strictly above an already-set lower lane bit).
        let ctrl = w.wrapping_sub(CTRL) & !w & HI;
        let q = w ^ QUOTE;
        let quote = q.wrapping_sub(LO) & !q & HI;
        let bs = w ^ BSLASH;
        let bslash = bs.wrapping_sub(LO) & !bs & HI;
        let hit = ctrl | quote | bslash;
        if hit != 0 {
            return Some(i + (hit.trailing_zeros() >> 3) as usize);
        }
        i += 8;
    }
    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x20 || b == b'"' || b == b'\\' {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Appends `text` with RFC 8259 / `serde_json` string-body escaping (without outer quotes).
#[inline]
fn push_json_escaped(out: &mut String, text: &str) {
    let bytes = text.as_bytes();
    let Some(mut i) = find_json_escape_byte(bytes) else {
        out.push_str(text);
        return;
    };
    let mut start = 0usize;
    loop {
        if start < i {
            out.push_str(&text[start..i]);
        }
        let b = bytes[i];
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            0x08 => out.push_str("\\b"),
            0x0c => out.push_str("\\f"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            _ => {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                let seq = [
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX[(b >> 4) as usize],
                    HEX[(b & 0x0f) as usize],
                ];
                out.push_str(std::str::from_utf8(&seq).expect("ASCII hex escape is valid UTF-8"));
            }
        }
        start = i + 1;
        if start >= bytes.len() {
            return;
        }
        let Some(rel) = find_json_escape_byte(&bytes[start..]) else {
            out.push_str(&text[start..]);
            return;
        };
        i = start + rel;
    }
}

#[derive(Default)]
struct Call {
    name: String,
    arguments: String,
    strict: bool,
    /// Where the current `string="false"` value starts in `arguments`.
    literal: Option<usize>,
    literal_quoted: bool,
    literal_escaped: bool,
    published_argument_bytes: usize,
}

impl Call {
    fn check_size(&self) -> Result<()> {
        if self.name.len().saturating_add(self.arguments.len()) > BUFFER_LIMIT {
            return Err("DeepSeek tool call exceeds the 1 MiB buffer bound".into());
        }
        Ok(())
    }

    /// Publishes argument bytes appended since the previous call.
    ///
    /// A value whose `string="false"` text may still be rewritten stays private
    /// until `close_literal` decides, so published text never changes afterwards.
    fn publish(&mut self, index: usize, events: &mut Vec<Event>) -> Result<()> {
        self.check_size()?;
        if self.literal.is_some() || self.published_argument_bytes == self.arguments.len() {
            return Ok(());
        }
        events.push(Event::ToolArguments {
            index,
            text: self.arguments[self.published_argument_bytes..].to_owned(),
        });
        self.published_argument_bytes = self.arguments.len();
        Ok(())
    }

    /// Retain the model's text when it cannot be decoded as a value in the argument object.
    fn close_literal(&mut self) {
        let Some(start) = self.literal.take() else {
            return;
        };
        self.literal_quoted = false;
        self.literal_escaped = false;
        let text = &self.arguments[start..];
        // A one-element array consumes the same nesting level as the argument object
        // and requires the parameter to contain exactly one JSON value.
        if !is_valid_json_literal(text) {
            let retained = serde_json::to_string(text).expect("serializing a string cannot fail");
            self.arguments.replace_range(start.., &retained);
        }
    }
}

pub struct DsmlOutput<const SPACED: bool> {
    consumed: usize,
    reasoning_open: bool,
    spans: Vec<Option<std::ops::Range<usize>>>,
    machine: Option<OutputParser>,
    pending: String,
    last_action: OutputAction,
    call: Option<Call>,
    strict_tools: HashSet<String>,
    calls: usize,
    structured: bool,
    verbatim: bool,
    special_tokens: Vec<(u32, String)>,
    last_token: Option<u32>,
}

impl<const SPACED: bool> DsmlOutput<SPACED> {
    /// Applies parser `actions` directly against `buffer` without mutating `self.pending`,
    /// returning the number of bytes consumed from `buffer`.
    fn apply_from_slice(
        &mut self,
        buffer: &str,
        actions: Vec<OutputActionSegment>,
        events: &mut Vec<Event>,
    ) -> Result<usize> {
        let mut consumed = 0;
        for segment in actions {
            let end = consumed + segment.byte_len;
            let source = buffer
                .get(consumed..end)
                .ok_or("DeepSeek parser returned an invalid source span")?;
            // The upstream parser skips leading newlines; other non-reasoning actions end reasoning.
            if self.reasoning_open
                && segment.action != OutputAction::Reasoning
                && !(segment.action == OutputAction::Skip && source.bytes().all(|b| b == b'\n'))
            {
                self.reasoning_open = false;
            }
            let repeated = self.last_action == segment.action;
            self.last_action = segment.action;
            match segment.action {
                OutputAction::Content => {
                    if !source.is_empty() {
                        self.spans
                            .push(Some(self.consumed + consumed..self.consumed + end));
                        events.push(Event::Content(source.to_owned()));
                        self.verbatim = self.structured && !source.trim().is_empty();
                    }
                }
                OutputAction::Reasoning => {
                    if !source.is_empty() {
                        events.push(Event::Reasoning(source.to_owned()));
                    }
                }
                OutputAction::ToolCallBegin if !repeated => {
                    if self.call.is_some() {
                        return Err(
                            "DeepSeek parser began a tool call before completing its predecessor"
                                .into(),
                        );
                    }
                    self.call = Some(Call::default());
                }
                OutputAction::ToolName => {
                    self.call
                        .as_mut()
                        .ok_or("DeepSeek tool name has no call")?
                        .name
                        .push_str(source);
                }
                OutputAction::ToolNameEnd if !repeated => {
                    let call = self.call.as_mut().ok_or("DeepSeek tool name has no call")?;
                    call.strict = self.strict_tools.contains(&call.name);
                    if call.name.is_empty() {
                        return Err("tool function name is empty".into());
                    }
                    events.push(Event::ToolBegin {
                        index: self.calls,
                        name: call.name.clone(),
                        id: None,
                    });
                }
                OutputAction::LabelToolCallArguments(label) if !repeated => {
                    let call = self
                        .call
                        .as_mut()
                        .ok_or("DeepSeek tool arguments have no call")?;
                    if label == ArgumentsLabel::ArgumentSeparator {
                        call.close_literal();
                    }
                    call.arguments.push_str(label.as_str());
                    // The parser labels a string value's opening quote; other values follow bare.
                    call.literal = match label {
                        ArgumentsLabel::KeyValueSeparator => Some(call.arguments.len()),
                        ArgumentsLabel::StringOpen => None,
                        _ => call.literal,
                    };
                }
                OutputAction::ToolCallArgumentsText {
                    is_string_value: string,
                } => {
                    let call = self.call.as_mut().ok_or("DeepSeek tool arguments have no call")?;
                    if string {
                        push_json_escaped(&mut call.arguments, source);
                    } else {
                        if call.strict && call.literal.is_some() {
                            for b in source.bytes() {
                                if call.literal_escaped { call.literal_escaped = false; }
                                else if call.literal_quoted && b == b'\\' { call.literal_escaped = true; }
                                else if b == b'"' { call.literal_quoted = !call.literal_quoted; }
                            }
                        }
                        call.arguments.push_str(source);
                    }
                    call.publish(self.calls, events)?;
                }
                OutputAction::ToolCallArgumentsEnd { closing_text } if !repeated => {
                    let mut call = self
                        .call
                        .take()
                        .ok_or("DeepSeek tool arguments have no call")?;
                    call.close_literal();
                    call.arguments.push_str(closing_text);
                    validate_arguments(&call.arguments)?;
                    call.publish(self.calls, events)?;
                    events.push(Event::ToolEnd { index: self.calls });
                    self.calls += 1;
                }
                OutputAction::Label(label) if !repeated => {
                    self.spans.push(None);
                    events.push(Event::Content(label.into()))
                }
                OutputAction::ToSpace => {
                    self.spans
                        .push(Some(self.consumed + consumed..self.consumed + end));
                    events.push(Event::Content(" ".into()));
                }
                _ => {}
            }
            if let Some(call) = &self.call {
                call.check_size()?;
            }
            consumed = end;
            if self.verbatim {
                break;
            }
        }
        self.consumed += consumed;
        Ok(consumed)
    }

    fn apply(&mut self, actions: Vec<OutputActionSegment>, events: &mut Vec<Event>) -> Result<()> {
        let mut buf = std::mem::take(&mut self.pending);
        let consumed = match self.apply_from_slice(&buf, actions, events) {
            Ok(consumed) => consumed,
            Err(err) => {
                self.pending = buf;
                return Err(err);
            }
        };
        if consumed == buf.len() {
            buf.clear();
            self.pending = buf;
            return Ok(());
        }
        if self.verbatim {
            let tail_len = buf.len() - consumed;
            self.spans
                .push(Some(self.consumed..self.consumed + tail_len));
            self.consumed += tail_len;
            if consumed > 0 {
                buf.drain(..consumed);
            }
            events.push(Event::Content(buf));
            return Ok(());
        }
        if consumed > 0 {
            buf.drain(..consumed);
        }
        if buf.len() > BUFFER_LIMIT {
            self.pending = buf;
            return Err("DeepSeek parser exceeds the 1 MiB buffer bound".into());
        }
        self.pending = buf;
        Ok(())
    }

    pub fn reasoning_open(&self) -> bool {
        self.reasoning_open
    }

    pub fn with_special_tokens(mut self, tokens: Vec<(u32, String)>) -> Self {
        self.special_tokens = tokens;
        self
    }

    fn present(&mut self, text: &str, kind: ChunkKind, events: &mut Vec<Event>) -> Result<()> {
        let mut rest = text;
        while self.structured
            && !self.verbatim
            && !rest.is_empty()
            && kind != ChunkKind::SpecialToken
        {
            let length = rest.chars().next().unwrap().len_utf8();
            self.feed(&rest[..length], kind, events)?;
            rest = &rest[length..];
        }
        if !rest.is_empty() {
            if self.verbatim {
                self.spans
                    .push(Some(self.consumed..self.consumed + rest.len()));
                self.consumed += rest.len();
                events.push(Event::Content(rest.to_owned()));
            } else {
                self.feed(rest, kind, events)?;
            }
        }
        Ok(())
    }

    fn feed(&mut self, text: &str, kind: ChunkKind, events: &mut Vec<Event>) -> Result<()> {
        if self.pending.is_empty() {
            let actions = self.machine.as_mut().unwrap().feed(text, kind);
            let consumed = self.apply_from_slice(text, actions, events)?;
            if consumed < text.len() {
                let tail = &text[consumed..];
                if self.verbatim {
                    self.spans
                        .push(Some(self.consumed..self.consumed + tail.len()));
                    self.consumed += tail.len();
                    events.push(Event::Content(tail.to_owned()));
                } else {
                    self.pending.push_str(tail);
                    if self.pending.len() > BUFFER_LIMIT {
                        return Err("DeepSeek parser exceeds the 1 MiB buffer bound".into());
                    }
                }
            }
            return Ok(());
        }
        self.pending.push_str(text);
        let actions = self.machine.as_mut().unwrap().feed(text, kind);
        self.apply(actions, events)
    }
}

impl<const SPACED: bool> ModelOutput for DsmlOutput<SPACED> {
    type Config = OutputConfig;

    fn new(config: OutputConfig) -> Self {
        Self {
            consumed: 0,
            reasoning_open: config.start == OutputStart::Reasoning,
            spans: vec![],
            machine: Some(OutputParser::new(ParsingOptions {
                parse_tool_calls: !config.tools.is_empty(),
                starts_in_tool_calls: config.start == OutputStart::ToolBody,
                // Helios grammars also support scalar JSON and non-JSON languages.
                parse_json_output: false,
                thinking_initial_stage: (config.start == OutputStart::Reasoning)
                    .then_some(ThinkingInitialStage::ReasoningStart),
                ..ParsingOptions::default()
            })),
            pending: String::new(),
            last_action: OutputAction::Skip,
            call: None,
            strict_tools: config.tools.iter().filter_map(|tool| {
                let f = tool.get("function")?;
                (f["strict"].as_bool() == Some(true)).then(|| f["name"].as_str()).flatten().map(str::to_owned)
            }).collect(),
            calls: 0,
            structured: config.structured,
            verbatim: false,
            special_tokens: Vec::new(),
            last_token: None,
        }
    }

    fn grammar_envelope(config: &Self::Config) -> Option<crate::grammar::OutputEnvelope> {
        Some(crate::grammar::OutputEnvelope {
            recipient: None,
            reasoning_end: (config.start == OutputStart::Reasoning).then_some("</think>".into()),
            tool: (!config.tools.is_empty()).then_some(if SPACED {
                ("<｜DSML｜ calls>".into(), "</｜DSML｜ calls>".into())
            } else {
                ("<｜DSML｜tool_calls>".into(), "</｜DSML｜tool_calls>".into())
            }),
            function: None,
            tool_ends_reasoning: false,
            response: None,
            message_close: None,
            tool_body_start: config.start == OutputStart::ToolBody,
        })
    }

    fn content_spans(&self) -> Vec<Option<std::ops::Range<usize>>> {
        self.spans.clone()
    }
    fn consumed_bytes(&self) -> usize {
        self.consumed
    }
    fn push(&mut self, input: Input<'_>) -> Result<Vec<Event>> {
        self.spans.clear();
        if self.machine.is_none() {
            return Err("output presentation is finished".into());
        }
        let text = match input {
            Input::Token(token) => {
                self.last_token = Some(token);
                return Ok(vec![]);
            }
            Input::Text(text) => text,
        };
        // A completed control token ends its decoded span; clipped stop spans carry no token ID.
        let special = self.last_token.take().and_then(|token| {
            self.special_tokens
                .iter()
                .position(|(id, _)| *id == token)
        });
        let plain_kind = if self.special_tokens.is_empty() {
            ChunkKind::Text
        } else {
            ChunkKind::PlainTokens
        };
        let mut events = Vec::new();
        if let Some(idx) = special {
            let marker = self.special_tokens[idx].1.as_str();
            if !text.ends_with(marker) {
                return Err("DeepSeek control token does not match decoded text".into());
            }
            let end = text.len() - marker.len();
            let is_dsml_marker = marker == "｜DSML｜";
            self.present(&text[..end], plain_kind, &mut events)?;
            let kind = if is_dsml_marker && self.call.as_ref().is_some_and(|call| call.literal_quoted) {
                ChunkKind::PlainTokens
            } else { ChunkKind::SpecialToken };
            self.present(&text[end..], kind, &mut events)?;
        } else {
            self.present(text, plain_kind, &mut events)?;
        }
        Ok(events)
    }

    fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
        self.spans.clear();
        let machine = self
            .machine
            .take()
            .ok_or("output presentation is finished")?;
        if matches!(cause, Termination::Cancelled | Termination::ExecutionError) {
            self.pending.clear();
            self.call = None;
            return Ok(vec![]);
        }
        let mut events = Vec::new();
        if !self.verbatim {
            self.apply(machine.finish(), &mut events)?;
        }
        if self.call.take().is_some() && cause == Termination::Eos {
            return Err("incomplete DeepSeek tool call at end of response".into());
        }
        Ok(events)
    }
}

/// Zero-allocation JSON string key validator for nested objects inside `ValidateJsonValue`.
struct DiscardJsonKey;

impl<'de> Deserialize<'de> for DiscardJsonKey {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct DiscardStr;
        impl Visitor<'_> for DiscardStr {
            type Value = DiscardJsonKey;
            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a JSON object key string")
            }
            fn visit_str<E: serde::de::Error>(self, _v: &str) -> std::result::Result<Self::Value, E> {
                Ok(DiscardJsonKey)
            }
        }
        deserializer.deserialize_str(DiscardStr)
    }
}

/// Zero-DOM streaming JSON value validator backed by `serde_json::Deserializer::deserialize_any`.
///
/// Unlike `serde::de::IgnoredAny` (which skips float range parsing), driving `deserialize_any`
/// executes the exact same number range, escape, surrogate, and nesting-depth validation as
/// `serde_json::Value` while allocating zero `String`, `Vec`, or `Map` DOM nodes.
#[derive(Clone, Copy)]
struct ValidateJsonValue {
    /// Remaining container nesting budget matching `serde_json`'s 128-level limit
    /// (`127` after an enclosing object/array consumes one level).
    remaining: u8,
}

impl<'de> DeserializeSeed<'de> for ValidateJsonValue {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> std::result::Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for ValidateJsonValue {
    type Value = ();
    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("any valid JSON value")
    }
    fn visit_bool<E: serde::de::Error>(self, _v: bool) -> std::result::Result<(), E> {
        Ok(())
    }
    fn visit_i64<E: serde::de::Error>(self, _v: i64) -> std::result::Result<(), E> {
        Ok(())
    }
    fn visit_u64<E: serde::de::Error>(self, _v: u64) -> std::result::Result<(), E> {
        Ok(())
    }
    fn visit_f64<E: serde::de::Error>(self, _v: f64) -> std::result::Result<(), E> {
        Ok(())
    }
    fn visit_str<E: serde::de::Error>(self, _v: &str) -> std::result::Result<(), E> {
        Ok(())
    }
    fn visit_borrowed_str<E: serde::de::Error>(self, _v: &'de str) -> std::result::Result<(), E> {
        Ok(())
    }
    fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<(), E> {
        Ok(())
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> std::result::Result<(), A::Error> {
        let Some(next) = self.remaining.checked_sub(1).filter(|&n| n > 0) else {
            return Err(serde::de::Error::custom("recursion limit exceeded"));
        };
        while seq
            .next_element_seed(ValidateJsonValue { remaining: next })?
            .is_some()
        {}
        Ok(())
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<(), A::Error> {
        let Some(next) = self.remaining.checked_sub(1).filter(|&n| n > 0) else {
            return Err(serde::de::Error::custom("recursion limit exceeded"));
        };
        while map.next_key::<DiscardJsonKey>()?.is_some() {
            map.next_value_seed(ValidateJsonValue { remaining: next })?;
        }
        Ok(())
    }
}

/// Validates that `text` is exactly one JSON value fitting inside a 1-level enclosing
/// container (matching `serde_json::from_str::<[Value; 1]>(&format!("[{text}]")).is_ok()`),
/// without allocating a formatted wrapper string or a `serde_json::Value` DOM.
fn is_valid_json_literal(text: &str) -> bool {
    let mut decoder = serde_json::Deserializer::from_str(text);
    ValidateJsonValue { remaining: 127 }
        .deserialize(&mut decoder)
        .is_ok()
        && decoder.end().is_ok()
}

/// Borrowed-when-unescaped top-level argument key, avoiding `String` allocation on plain keys
/// while still unescaping escaped keys identically to `String` for duplicate detection.
struct BorrowedKey<'de>(Cow<'de, str>);

impl<'de> Deserialize<'de> for BorrowedKey<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct KeyVisitor;
        impl<'de> Visitor<'de> for KeyVisitor {
            type Value = BorrowedKey<'de>;
            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a JSON string key")
            }
            fn visit_borrowed_str<E: serde::de::Error>(
                self,
                v: &'de str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(BorrowedKey(Cow::Borrowed(v)))
            }
            fn visit_str<E: serde::de::Error>(
                self,
                v: &str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(BorrowedKey(Cow::Owned(v.to_owned())))
            }
            fn visit_string<E: serde::de::Error>(
                self,
                v: String,
            ) -> std::result::Result<Self::Value, E> {
                Ok(BorrowedKey(Cow::Owned(v)))
            }
        }
        deserializer.deserialize_str(KeyVisitor)
    }
}

fn validate_arguments(arguments: &str) -> Result<()> {
    struct Arguments;
    impl<'de> Visitor<'de> for Arguments {
        type Value = ();
        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("a tool argument object with nonempty, unique keys")
        }
        fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> std::result::Result<(), M::Error> {
            const INLINE_KEYS: usize = 8;
            let mut inline: [Option<Cow<'de, str>>; INLINE_KEYS] = Default::default();
            let mut inline_len = 0usize;
            let mut overflow: Option<HashSet<Cow<'de, str>>> = None;
            while let Some(BorrowedKey(key)) = map.next_key::<BorrowedKey<'de>>()? {
                if key.is_empty() {
                    return Err(serde::de::Error::custom(
                        "tool argument names must be nonempty and unique",
                    ));
                }
                let unique = if let Some(set) = &mut overflow {
                    set.insert(key)
                } else if inline[..inline_len]
                    .iter()
                    .any(|seen| seen.as_deref() == Some(key.as_ref()))
                {
                    false
                } else if inline_len < INLINE_KEYS {
                    inline[inline_len] = Some(key);
                    inline_len += 1;
                    true
                } else {
                    let mut set = HashSet::with_capacity(INLINE_KEYS * 2);
                    for slot in &mut inline {
                        if let Some(prev) = slot.take() {
                            set.insert(prev);
                        }
                    }
                    let inserted = set.insert(key);
                    overflow = Some(set);
                    inserted
                };
                if !unique {
                    return Err(serde::de::Error::custom(
                        "tool argument names must be nonempty and unique",
                    ));
                }
                map.next_value_seed(ValidateJsonValue { remaining: 127 })?;
            }
            Ok(())
        }
    }
    let mut decoder = serde_json::Deserializer::from_str(arguments);
    decoder
        .deserialize_map(Arguments)
        .map_err(|error| format!("invalid DeepSeek tool arguments: {error}"))?;
    decoder
        .end()
        .map_err(|error| format!("invalid DeepSeek tool arguments: {error}"))?;
    Ok(())
}

#[cfg(feature = "server")]
mod guard {
    use std::{
        borrow::Cow,
        collections::{HashMap, HashSet},
        fmt,
        sync::{Arc, OnceLock},
    };

    use llguidance::toktrie::{TokEnv, TokTrie};

    use crate::output::{tagged::OutputStart, tml::TmlGuardDecision};

    const MAX_INTERVENTIONS: u8 = 16;
    const TAIL_LIMIT: usize = 64;
    const MAX_KEY_BYTES: usize = 256;
    /// Internal non-printable marker byte used to tag genuine registered `｜DSML｜` control tokens
    /// so plain-text occurrences of `｜DSML｜` in Markdown/code examples can never spoof DSML tags.
    const DSML_SENTINEL: &str = "\x1e";
    const DSML_SENTINEL_BYTE: u8 = 0x1e;

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum ParamSubState {
        WaitTag,
        InParamAttr { buf: String },
        InParamName { key_buf: String },
        InParamBody { depth: usize },
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum GuardState {
        OutsideCalls,
        InCalls,
        InInvokeHeader {
            buf: String,
        },
        InInvoke {
            tool_name: String,
            seen_keys: Vec<String>,
            sub: ParamSubState,
        },
    }

    #[derive(Clone, Debug)]
    struct DsmlDelimiters {
        calls_open: String,
        calls_close: String,
        invoke_open: String,
        invoke_close: String,
        param_open: String,
        param_open_prefix: String,
        param_close: String,
    }

    impl DsmlDelimiters {
        /// Returns the cached immutable delimiter table for `(spaced, use_sentinel)`.
        ///
        /// The 4-slot `OnceLock` cache is valid because `Self::new` depends exclusively
        /// on `(spaced, use_sentinel)` and the fixed static `DSML_SENTINEL` /
        /// `CONTROL_MARKERS[1]` constants — never on per-request configuration.
        fn get(spaced: bool, use_sentinel: bool) -> &'static Self {
            static SPACED_SENTINEL: OnceLock<DsmlDelimiters> = OnceLock::new();
            static COMPACT_SENTINEL: OnceLock<DsmlDelimiters> = OnceLock::new();
            static SPACED_PLAIN: OnceLock<DsmlDelimiters> = OnceLock::new();
            static COMPACT_PLAIN: OnceLock<DsmlDelimiters> = OnceLock::new();
            let slot = match (spaced, use_sentinel) {
                (true, true) => &SPACED_SENTINEL,
                (false, true) => &COMPACT_SENTINEL,
                (true, false) => &SPACED_PLAIN,
                (false, false) => &COMPACT_PLAIN,
            };
            slot.get_or_init(|| Self::new(spaced, use_sentinel))
        }

        fn new(spaced: bool, use_sentinel: bool) -> Self {
            let m = if use_sentinel {
                DSML_SENTINEL
            } else {
                super::CONTROL_MARKERS[1]
            };
            if spaced {
                Self {
                    calls_open: format!("<{m} calls>"),
                    calls_close: format!("</{m} calls>"),
                    invoke_open: format!("<{m} invoke"),
                    invoke_close: format!("</{m} invoke>"),
                    param_open: format!("<{m} parameter"),
                    param_open_prefix: format!("<{m}"),
                    param_close: format!("</{m} parameter>"),
                }
            } else {
                Self {
                    calls_open: format!("<{m}tool_calls>"),
                    calls_close: format!("</{m}tool_calls>"),
                    invoke_open: format!("<{m}invoke"),
                    invoke_close: format!("</{m}invoke>"),
                    param_open: format!("<{m}parameter"),
                    param_open_prefix: format!("<{m}"),
                    param_close: format!("</{m}parameter>"),
                }
            }
        }
    }

    /// Lazy zero-DMA-outside-invoke DSML parameter guard for unconstrained requests.
    ///
    /// Keeps normal reasoning, text, and valid tool calls completely unconstrained
    /// (`grammar_constrained = false`, preserving full split speculation), and intervenes
    /// with a single-step vocabulary bitmask only if the model attempts to emit an empty,
    /// duplicate, or (for closed-schema `additionalProperties: false` tools) undeclared
    /// `<｜DSML｜ parameter name="...">` inside an active calls/invoke envelope.
    #[derive(Clone)]
    pub(crate) struct DsmlParameterGuard {
        tok_env: TokEnv,
        trie_vocab: usize,
        vocab_size: usize,
        declared_params: Arc<HashMap<String, Vec<String>>>,
        closed_schema_tools: Arc<HashSet<String>>,
        think_end_tokens: Vec<u32>,
        dsml_tokens: Vec<u32>,
        delims: &'static DsmlDelimiters,
        in_reasoning: bool,
        state: GuardState,
        tail: Vec<u8>,
        utf8_buf: Vec<u8>,
        interventions: u8,
    }

    impl fmt::Debug for DsmlParameterGuard {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("DsmlParameterGuard")
                .field("vocab_size", &self.vocab_size)
                .field("in_reasoning", &self.in_reasoning)
                .field("state", &self.state)
                .field("interventions", &self.interventions)
                .finish()
        }
    }

    #[inline]
    fn token_text_bytes<'a>(trie: &'a TokTrie, token: u32) -> &'a [u8] {
        let raw = trie.token(token);
        if raw.first() == Some(&TokTrie::SPECIAL_TOKEN_MARKER) {
            &raw[1..]
        } else {
            raw
        }
    }

    /// Finds the byte index immediately following an anchored `name="` attribute (at start of
    /// string or preceded by ASCII whitespace), avoiding false matches like `xname="foo"`.
    fn find_name_attr_value_start(s: &str) -> Option<usize> {
        let bytes = s.as_bytes();
        let mut search_from = 0usize;
        while let Some(rel) = s[search_from..].find("name=\"") {
            let pos = search_from + rel;
            if pos == 0 || bytes[pos - 1].is_ascii_whitespace() {
                return Some(pos + 6);
            }
            search_from = pos + 1;
        }
        None
    }

    fn extract_name_attr(header: &str) -> String {
        let Some(start) = find_name_attr_value_start(header) else {
            return String::new();
        };
        let after = &header[start..];
        let end = after.find('"').unwrap_or(after.len());
        after[..end].to_owned()
    }

    fn push_tail(tail: &mut Vec<u8>, bytes: &[u8]) {
        if bytes.len() >= TAIL_LIMIT {
            tail.clear();
            tail.extend_from_slice(&bytes[bytes.len() - TAIL_LIMIT..]);
        } else {
            tail.extend_from_slice(bytes);
            if tail.len() > TAIL_LIMIT {
                let drop_n = tail.len() - TAIL_LIMIT;
                tail.drain(..drop_n);
            }
        }
    }

    /// Appends raw bytes to `utf8_buf` and decodes every complete UTF-8 scalar (replacing invalid
    /// non-trailing bytes with `U+FFFD`), leaving any incomplete trailing 1..3-byte UTF-8 prefix
    /// buffered in `utf8_buf` for the next token.
    fn decode_utf8_stream(utf8_buf: &mut Vec<u8>, incoming: &[u8]) -> String {
        utf8_buf.extend_from_slice(incoming);
        let mut out = String::with_capacity(utf8_buf.len());
        let mut idx = 0usize;
        while idx < utf8_buf.len() {
            match std::str::from_utf8(&utf8_buf[idx..]) {
                Ok(valid) => {
                    out.push_str(valid);
                    idx = utf8_buf.len();
                    break;
                }
                Err(err) => {
                    let valid_len = err.valid_up_to();
                    if valid_len > 0 {
                        out.push_str(
                            std::str::from_utf8(&utf8_buf[idx..idx + valid_len]).unwrap(),
                        );
                        idx += valid_len;
                    }
                    match err.error_len() {
                        Some(bad_len) => {
                            out.push('\u{FFFD}');
                            idx += bad_len;
                        }
                        None => {
                            // Incomplete trailing UTF-8 sequence — keep in `utf8_buf`.
                            break;
                        }
                    }
                }
            }
        }
        if idx > 0 {
            utf8_buf.drain(..idx);
        }
        out
    }

    /// Sanitizes raw sentinel bytes from plain-text pieces when `use_dsml_sentinel` is active.
    fn push_tail_sanitized(tail: &mut Vec<u8>, bytes: &[u8], sanitize_sentinel: bool) {
        if !sanitize_sentinel || !bytes.contains(&DSML_SENTINEL_BYTE) {
            push_tail(tail, bytes);
            return;
        }
        let cleaned: Vec<u8> = bytes
            .iter()
            .map(|&b| if b == DSML_SENTINEL_BYTE { b' ' } else { b })
            .collect();
        push_tail(tail, &cleaned);
    }

    /// Builds a vocabulary bitmask allowing only valid trie token IDs `0..trie_vocab` while
    /// keeping padded slots `trie_vocab..vocab_size` and trailing bits masked to `0`.
    fn full_trie_vocab_mask(trie_vocab: usize, vocab_size: usize) -> Vec<i32> {
        let words = vocab_size.div_ceil(32);
        let mut mask = vec![0i32; words];
        let full_words = trie_vocab / 32;
        for w in &mut mask[..full_words] {
            *w = -1i32;
        }
        let rem = trie_vocab % 32;
        if rem != 0 && full_words < words {
            mask[full_words] = ((1u32 << rem) - 1) as i32;
        }
        mask
    }

    /// Stack-backed copy of one token's byte slice to avoid per-token heap allocation while
    /// releasing the immutable borrow on `self.tok_env`.
    enum TokenBytes {
        Inline { buf: [u8; 64], len: u8 },
        Heap(Vec<u8>),
    }

    impl TokenBytes {
        #[inline]
        fn copy_from_slice(bytes: &[u8]) -> Self {
            if bytes.len() <= 64 {
                let mut buf = [0u8; 64];
                buf[..bytes.len()].copy_from_slice(bytes);
                Self::Inline {
                    buf,
                    len: bytes.len() as u8,
                }
            } else {
                Self::Heap(bytes.to_vec())
            }
        }

        #[inline]
        fn as_slice(&self) -> &[u8] {
            match self {
                Self::Inline { buf, len } => &buf[..usize::from(*len)],
                Self::Heap(vec) => vec.as_slice(),
            }
        }
    }

    #[inline]
    fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        if needle.is_empty() {
            return Some(0);
        }
        if needle.len() > haystack.len() {
            return None;
        }
        let first = needle[0];
        let last_start = haystack.len() - needle.len();
        let mut i = 0;
        while i <= last_start {
            if let Some(rel) = haystack[i..=last_start].iter().position(|&b| b == first) {
                let pos = i + rel;
                if &haystack[pos..pos + needle.len()] == needle {
                    return Some(pos);
                }
                i = pos + 1;
            } else {
                return None;
            }
        }
        None
    }

    #[inline]
    pub(super) fn earliest_tag_bytes<'a>(
        haystack: &[u8],
        tags: &[&'a str],
    ) -> Option<(usize, usize, &'a str)> {
        if let Some(first_tag) = tags.first()
            && let Some(&first_byte) = first_tag.as_bytes().first()
            && tags.iter().all(|t| t.as_bytes().first() == Some(&first_byte))
        {
            // All DSML delimiter tags begin with `b'<'`: scan `haystack` once for `first_byte`
            // and test tags in slice order at each hit, preserving lowest-position then
            // lowest-index tie-breaking.
            let mut i = 0usize;
            while i < haystack.len() {
                let Some(rel) = haystack[i..].iter().position(|&b| b == first_byte) else {
                    return None;
                };
                let pos = i + rel;
                let rem = &haystack[pos..];
                for (idx, &needle) in tags.iter().enumerate() {
                    if rem.starts_with(needle.as_bytes()) {
                        return Some((pos, idx, needle));
                    }
                }
                i = pos + 1;
            }
            return None;
        }
        let mut best: Option<(usize, usize, &'a str)> = None;
        for (idx, &needle) in tags.iter().enumerate() {
            if let Some(pos) = find_bytes(haystack, needle.as_bytes()) {
                match best {
                    Some((bpos, _, _)) if bpos <= pos => {}
                    _ => best = Some((pos, idx, needle)),
                }
            }
        }
        best
    }

    #[inline]
    fn decode_utf8_stream_cow<'a>(utf8_buf: &mut Vec<u8>, incoming: &'a [u8]) -> Cow<'a, str> {
        if utf8_buf.is_empty()
            && let Ok(valid) = std::str::from_utf8(incoming)
        {
            return Cow::Borrowed(valid);
        }
        Cow::Owned(decode_utf8_stream(utf8_buf, incoming))
    }

    /// Zero-allocation fast path when `use_sentinel` is active, the current token is not a
    /// registered DSML control token, and `tail` contains no `DSML_SENTINEL_BYTE`.
    ///
    /// Because every sentinel delimiter requires `DSML_SENTINEL_BYTE` preceded only by `<`
    /// (or `</` when `allow_slash`), no delimiter can match on this token and only the minimal
    /// trailing `<` or `</` prefix needs to remain in `tail`. Returns `false` only for tokens
    /// ending in an incomplete/invalid non-ASCII byte sequence that must flow through
    /// `decode_utf8_stream`.
    #[inline]
    fn fast_advance_sentinel_prefix(
        tail: &mut Vec<u8>,
        utf8_buf: &mut Vec<u8>,
        raw: &[u8],
        allow_slash: bool,
    ) -> bool {
        let Some(&last) = raw.last() else {
            return true;
        };
        if last < 0x80 {
            let prev_ended_lt = tail.last() == Some(&b'<');
            let had_empty_utf8 = utf8_buf.is_empty();
            utf8_buf.clear();
            tail.clear();
            if allow_slash
                && (raw.ends_with(b"</") || (raw == b"/" && prev_ended_lt && had_empty_utf8))
            {
                tail.extend_from_slice(b"</");
            } else if last == b'<' {
                tail.push(b'<');
            }
            return true;
        }
        if utf8_buf.is_empty() && std::str::from_utf8(raw).is_ok() {
            tail.clear();
            return true;
        }
        false
    }

    /// Returns `true` iff `declared` has at least one unseen parameter and `key` matches none
    /// of them (exact match when `prefix_match == false`, prefix match when `true`), without
    /// allocating a temporary `Vec<String>`.
    #[inline]
    fn closed_key_rejected(
        declared: Option<&Vec<String>>,
        seen_keys: &[String],
        key: &str,
        prefix_match: bool,
    ) -> bool {
        let Some(params) = declared else {
            return false;
        };
        let mut has_remaining = false;
        for param in params {
            if seen_keys.iter().any(|seen| seen == param) {
                continue;
            }
            has_remaining = true;
            let matched = if prefix_match {
                param.starts_with(key)
            } else {
                param == key
            };
            if matched {
                return false;
            }
        }
        has_remaining
    }

    fn remaining_closed_refs<'a>(
        declared_params: &'a HashMap<String, Vec<String>>,
        closed_schema_tools: &HashSet<String>,
        tool_name: &str,
        seen_keys: &[String],
    ) -> Vec<&'a str> {
        if !closed_schema_tools.contains(tool_name) {
            return Vec::new();
        }
        let Some(params) = declared_params.get(tool_name) else {
            return Vec::new();
        };
        params
            .iter()
            .filter(|k| !seen_keys.iter().any(|seen| seen == *k))
            .map(String::as_str)
            .collect()
    }

    #[inline]
    fn clear_mask_bit(mask: &mut [i32], tid: usize) {
        mask[tid / 32] &= !(1i32 << (tid % 32));
    }

    #[inline]
    fn set_byte_bitmap(bitmap: &mut [u64; 4], b: u8) {
        bitmap[(b >> 6) as usize] |= 1u64 << (b & 63);
    }

    #[inline]
    fn byte_bitmap_has(bitmap: &[u64; 4], b: u8) -> bool {
        (bitmap[(b >> 6) as usize] & (1u64 << (b & 63))) != 0
    }

    #[cfg(test)]
    pub(super) fn test_build_param_name_mask(
        tok_env: &TokEnv,
        vocab_size: usize,
        key_buf: &str,
        pending_utf8: &[u8],
        seen_keys: &[String],
        remaining_closed: &[&str],
        rejected_token: u32,
    ) -> Option<Vec<i32>> {
        build_param_name_mask(
            tok_env,
            vocab_size,
            key_buf,
            pending_utf8,
            seen_keys,
            remaining_closed,
            rejected_token,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn test_build_attr_opening_mask(
        tok_env: &TokEnv,
        vocab_size: usize,
        attr_buf: &str,
        pending_utf8: &[u8],
        seen_keys: &[String],
        remaining_closed: &[&str],
        is_closed: bool,
        rejected_token: u32,
    ) -> Option<Vec<i32>> {
        build_attr_opening_mask(
            tok_env,
            vocab_size,
            attr_buf,
            pending_utf8,
            seen_keys,
            remaining_closed,
            is_closed,
            rejected_token,
        )
    }

    #[cfg(test)]
    pub(super) fn test_build_exhausted_wait_tag_mask(
        tok_env: &TokEnv,
        vocab_size: usize,
        dsml_tokens: &[u32],
        spaced: bool,
        pre_tail: &[u8],
        pending_utf8: &[u8],
        rejected_token: u32,
    ) -> Option<Vec<i32>> {
        let delims = DsmlDelimiters::get(spaced, !dsml_tokens.is_empty());
        build_exhausted_wait_tag_mask(
            tok_env,
            vocab_size,
            dsml_tokens,
            delims,
            pre_tail,
            pending_utf8,
            rejected_token,
        )
    }

    #[cfg(test)]
    pub(super) fn test_delims_for_exhausted(spaced: bool, use_sentinel: bool) -> [&'static str; 3] {
        let d = DsmlDelimiters::get(spaced, use_sentinel);
        [
            d.calls_close.as_str(),
            d.invoke_close.as_str(),
            d.param_open_prefix.as_str(),
        ]
    }

    fn build_single_token_exclusion_mask(
        tok_env: &TokEnv,
        vocab_size: usize,
        rejected_token: u32,
    ) -> Option<Vec<i32>> {
        let trie = tok_env.tok_trie();
        let trie_vocab = trie.vocab_size().min(vocab_size);
        let mut mask = full_trie_vocab_mask(trie_vocab, vocab_size);
        if (rejected_token as usize) < trie_vocab {
            clear_mask_bit(&mut mask, rejected_token as usize);
        }
        mask.iter().any(|&w| w != 0).then_some(mask)
    }

    fn build_param_name_mask(
        tok_env: &TokEnv,
        vocab_size: usize,
        key_buf: &str,
        pending_utf8: &[u8],
        seen_keys: &[String],
        remaining_closed: &[&str],
        rejected_token: u32,
    ) -> Option<Vec<i32>> {
        let trie = tok_env.tok_trie();
        let trie_vocab = trie.vocab_size().min(vocab_size);
        let words = vocab_size.div_ceil(32);

        // For closed-schema tools (`additionalProperties: false`), restrict strictly to
        // tokens that complete or advance toward an unseen declared parameter name.
        if pending_utf8.is_empty() && !remaining_closed.is_empty() {
            let matching_suffixes: Vec<&str> = remaining_closed
                .iter()
                .filter_map(|k| k.strip_prefix(key_buf))
                .collect();
            if !matching_suffixes.is_empty() {
                // Any accepted non-empty token either starts with `'"'` (only when `""` is a
                // matching suffix) or begins with the first byte of a non-empty matching suffix.
                let mut first_byte_mask = [0u64; 4];
                for &s in &matching_suffixes {
                    if let Some(&b0) = s.as_bytes().first() {
                        set_byte_bitmap(&mut first_byte_mask, b0);
                    } else {
                        set_byte_bitmap(&mut first_byte_mask, b'"');
                    }
                }
                let mut mask = vec![0i32; words];
                let mut allowed = 0usize;
                for tid in 0..trie_vocab {
                    if tid as u32 == rejected_token {
                        continue;
                    }
                    let piece_bytes = token_text_bytes(trie, tid as u32);
                    let Some(&b0) = piece_bytes.first() else {
                        continue;
                    };
                    if !byte_bitmap_has(&first_byte_mask, b0) {
                        continue;
                    }
                    let Ok(piece) = std::str::from_utf8(piece_bytes) else {
                        continue;
                    };
                    let ok = if let Some(q) = piece.find('"') {
                        let before = &piece[..q];
                        matching_suffixes.contains(&before)
                    } else {
                        matching_suffixes
                            .iter()
                            .any(|s| !s.is_empty() && s.starts_with(piece))
                    };
                    if ok {
                        mask[tid / 32] |= 1i32 << (tid % 32);
                        allowed += 1;
                    }
                }
                if allowed > 0 {
                    return Some(mask);
                }
            }
        }

        // Fallback (and all open-schema tools): allow all valid trie tokens except
        // `rejected_token` and any token that closes an empty or already-seen parameter name.
        let mut mask = full_trie_vocab_mask(trie_vocab, vocab_size);
        if (rejected_token as usize) < trie_vocab {
            clear_mask_bit(&mut mask, rejected_token as usize);
        }
        let seen_suffixes: Vec<&str> = seen_keys
            .iter()
            .filter_map(|k| k.strip_prefix(key_buf))
            .collect();
        if !key_buf.is_empty() && seen_suffixes.is_empty() {
            return mask.iter().any(|&w| w != 0).then_some(mask);
        }
        let pending_has_quote = pending_utf8.contains(&b'"');
        let mut scratch = Vec::with_capacity(pending_utf8.len() + 32);
        scratch.extend_from_slice(pending_utf8);
        let prefix_len = scratch.len();
        for tid in 0..trie_vocab {
            if tid as u32 == rejected_token {
                continue;
            }
            let piece_bytes = token_text_bytes(trie, tid as u32);
            if !pending_has_quote && !piece_bytes.contains(&b'"') {
                continue;
            }
            let decoded_opt: Option<&str> = if prefix_len == 0 {
                std::str::from_utf8(piece_bytes).ok()
            } else {
                scratch.truncate(prefix_len);
                scratch.extend_from_slice(piece_bytes);
                std::str::from_utf8(&scratch).ok()
            };
            if let Some(piece) = decoded_opt
                && let Some(q) = piece.find('"')
            {
                let before = &piece[..q];
                if (key_buf.is_empty() && before.is_empty()) || seen_suffixes.contains(&before) {
                    clear_mask_bit(&mut mask, tid);
                }
            }
        }
        mask.iter().any(|&w| w != 0).then_some(mask)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_attr_opening_mask(
        tok_env: &TokEnv,
        vocab_size: usize,
        attr_buf: &str,
        pending_utf8: &[u8],
        seen_keys: &[String],
        remaining_closed: &[&str],
        is_closed: bool,
        rejected_token: u32,
    ) -> Option<Vec<i32>> {
        let trie = tok_env.tok_trie();
        let trie_vocab = trie.vocab_size().min(vocab_size);
        let mut mask = full_trie_vocab_mask(trie_vocab, vocab_size);
        if (rejected_token as usize) < trie_vocab {
            clear_mask_bit(&mut mask, rejected_token as usize);
        }
        let enforce_closed = is_closed && !remaining_closed.is_empty();
        let attr_has_name = find_name_attr_value_start(attr_buf).is_some();
        let pending_has_quote = pending_utf8.contains(&b'"');
        let prefix_has_eq =
            attr_buf.as_bytes().contains(&b'=') || pending_utf8.contains(&b'=');
        let mut scratch = Vec::with_capacity(attr_buf.len() + pending_utf8.len() + 32);
        scratch.extend_from_slice(attr_buf.as_bytes());
        scratch.extend_from_slice(pending_utf8);
        let prefix_len = scratch.len();

        for tid in 0..trie_vocab {
            if tid as u32 == rejected_token {
                continue;
            }
            let piece_bytes = token_text_bytes(trie, tid as u32);
            // If `attr_buf` does not already contain `name="` and `pending_utf8` has no `'"'`,
            // any match of `name="` in `attr_buf + pending_utf8 + piece_bytes` requires `'"'`
            // in `piece_bytes` (and `'='` as well when absent from `attr_buf + pending_utf8`).
            if !attr_has_name && !pending_has_quote {
                if !piece_bytes.contains(&b'"') {
                    continue;
                }
                if !prefix_has_eq && !piece_bytes.contains(&b'=') {
                    continue;
                }
            }
            scratch.truncate(prefix_len);
            scratch.extend_from_slice(piece_bytes);
            if let Ok(combined) = std::str::from_utf8(&scratch)
                && let Some(val_start) = find_name_attr_value_start(combined)
            {
                let after = &combined[val_start..];
                let forbid = if let Some(q) = after.find('"') {
                    let key = &after[..q];
                    key.is_empty()
                        || seen_keys.iter().any(|k| k == key)
                        || (enforce_closed && !remaining_closed.contains(&key))
                } else if enforce_closed && !after.is_empty() {
                    !remaining_closed.iter().any(|r| r.starts_with(after))
                } else {
                    false
                };
                if forbid {
                    clear_mask_bit(&mut mask, tid);
                }
            }
        }
        mask.iter().any(|&w| w != 0).then_some(mask)
    }

    fn build_exhausted_wait_tag_mask(
        tok_env: &TokEnv,
        vocab_size: usize,
        dsml_tokens: &[u32],
        delims: &DsmlDelimiters,
        pre_tail: &[u8],
        pending_utf8: &[u8],
        rejected_token: u32,
    ) -> Option<Vec<i32>> {
        let trie = tok_env.tok_trie();
        let trie_vocab = trie.vocab_size().min(vocab_size);
        let use_sentinel = !dsml_tokens.is_empty();
        let mut mask = full_trie_vocab_mask(trie_vocab, vocab_size);
        if (rejected_token as usize) < trie_vocab {
            clear_mask_bit(&mut mask, rejected_token as usize);
        }
        let tags = [
            delims.calls_close.as_str(),
            delims.invoke_close.as_str(),
            delims.param_open_prefix.as_str(),
        ];
        let mut scratch = Vec::with_capacity(pre_tail.len() + pending_utf8.len() + 32);

        // Registered DSML control tokens all append `DSML_SENTINEL` directly to `pre_tail`
        // (without `pending_utf8`), so evaluate them once in O(|dsml_tokens|).
        if use_sentinel {
            scratch.extend_from_slice(pre_tail);
            scratch.extend_from_slice(DSML_SENTINEL.as_bytes());
            if matches!(earliest_tag_bytes(&scratch, &tags), Some((_, 2, _))) {
                for &tid in dsml_tokens {
                    if (tid as usize) < trie_vocab {
                        clear_mask_bit(&mut mask, tid as usize);
                    }
                }
            }
        }

        scratch.clear();
        scratch.extend_from_slice(pre_tail);
        scratch.extend_from_slice(pending_utf8);
        let prefix_len = scratch.len();
        let param_prefix = delims.param_open_prefix.as_bytes();
        let base_has_param = find_bytes(&scratch, param_prefix).is_some();

        // Fast path 1 (sentinel mode without `param_open_prefix` already in `pre_tail + pending_utf8`):
        // Non-DSML tokens sanitize all `DSML_SENTINEL_BYTE` bytes to `' '`, so they can never form
        // `"<\x1e"`. Only `rejected_token` and `dsml_tokens` (already handled above) can be masked.
        if use_sentinel && !base_has_param {
            return mask.iter().any(|&w| w != 0).then_some(mask);
        }

        // Fast path 2 (plain-text mode without `param_open_prefix` already in `base_prefix`):
        // A non-DSML token can introduce `param_open_prefix` only by continuing a suffix overlap
        // of `base_prefix` or containing the full `param_open_prefix` internally.
        let mut straddle_first_mask = [0u64; 4];
        let mut has_straddle = false;
        if !base_has_param {
            let max_overlap = prefix_len.min(param_prefix.len().saturating_sub(1));
            for k in 1..=max_overlap {
                if scratch[prefix_len - k..prefix_len] == param_prefix[..k] {
                    set_byte_bitmap(&mut straddle_first_mask, param_prefix[k]);
                    has_straddle = true;
                }
            }
        }
        let p_len = param_prefix.len();
        let p_first = param_prefix[0];
        // O(1) lookup for registered DSML control tokens (already evaluated above): zero heap
        // allocation when <= 1 token, and a compact per-token bitmap otherwise to avoid
        // O(vocab * |dsml_tokens|) linear scans.
        let dsml_single = (use_sentinel && dsml_tokens.len() == 1).then(|| dsml_tokens[0]);
        let dsml_bitmap: Option<Vec<u64>> = (use_sentinel && dsml_tokens.len() > 1).then(|| {
            let mut bits = vec![0u64; trie_vocab.div_ceil(64)];
            for &tid in dsml_tokens {
                let idx = tid as usize;
                if idx < trie_vocab {
                    bits[idx / 64] |= 1u64 << (idx % 64);
                }
            }
            bits
        });

        for tid in 0..trie_vocab {
            let tid_u32 = tid as u32;
            if tid_u32 == rejected_token
                || dsml_single == Some(tid_u32)
                || dsml_bitmap
                    .as_ref()
                    .is_some_and(|bits| (bits[tid / 64] & (1u64 << (tid % 64))) != 0)
            {
                continue;
            }
            let piece_bytes = token_text_bytes(trie, tid_u32);
            if !base_has_param {
                let can_straddle = has_straddle
                    && piece_bytes
                        .first()
                        .is_some_and(|&b| byte_bitmap_has(&straddle_first_mask, b));
                let can_contain = piece_bytes.len() >= p_len && piece_bytes.contains(&p_first);
                if !can_straddle && !can_contain {
                    continue;
                }
            }
            scratch.truncate(prefix_len);
            if use_sentinel && piece_bytes.contains(&DSML_SENTINEL_BYTE) {
                scratch.extend(piece_bytes.iter().map(|&b| {
                    if b == DSML_SENTINEL_BYTE { b' ' } else { b }
                }));
            } else {
                scratch.extend_from_slice(piece_bytes);
            }
            if matches!(earliest_tag_bytes(&scratch, &tags), Some((_, 2, _))) {
                clear_mask_bit(&mut mask, tid);
            }
        }
        mask.iter().any(|&w| w != 0).then_some(mask)
    }

    impl DsmlParameterGuard {
        #[cfg(test)]
        pub(super) fn tail_bytes(&self) -> &[u8] {
            &self.tail
        }

        pub(crate) fn new(
            tok_env: TokEnv,
            vocab_size: usize,
            declared_params: HashMap<String, Vec<String>>,
            closed_schema_tools: HashSet<String>,
            start: OutputStart,
            control_tokens: &[(u32, String)],
            spaced: bool,
        ) -> Self {
            let think_end_tokens: Vec<u32> = control_tokens
                .iter()
                .filter(|(_, text)| text == super::CONTROL_MARKERS[0])
                .map(|&(id, _)| id)
                .collect();
            let dsml_tokens: Vec<u32> = control_tokens
                .iter()
                .filter(|(_, text)| text == super::CONTROL_MARKERS[1])
                .map(|&(id, _)| id)
                .collect();
            let delims = DsmlDelimiters::get(spaced, !dsml_tokens.is_empty());
            let trie_vocab = tok_env.tok_trie().vocab_size();
            let in_reasoning = start == OutputStart::Reasoning;
            let state = if start == OutputStart::ToolBody {
                GuardState::InCalls
            } else {
                GuardState::OutsideCalls
            };
            Self {
                tok_env,
                trie_vocab,
                vocab_size,
                declared_params: Arc::new(declared_params),
                closed_schema_tools: Arc::new(closed_schema_tools),
                think_end_tokens,
                dsml_tokens,
                delims,
                in_reasoning,
                state,
                tail: Vec::with_capacity(TAIL_LIMIT),
                utf8_buf: Vec::with_capacity(8),
                interventions: 0,
            }
        }

        /// Advances guard state when the server injects a closing reasoning delimiter token
        /// (for example on `thinking_token_budget` exhaustion).
        pub(crate) fn advance_injected(&mut self, token: u32) {
            if !self.in_reasoning {
                return;
            }
            let matches_registered = self.think_end_tokens.contains(&token);
            let matches_text = self.think_end_tokens.is_empty() && {
                let trie = self.tok_env.tok_trie();
                (token as usize) < trie.vocab_size()
                    && std::str::from_utf8(token_text_bytes(trie, token))
                        .is_ok_and(|s| s.contains(super::CONTROL_MARKERS[0]))
            };
            if matches_registered || matches_text {
                self.in_reasoning = false;
                self.tail.clear();
                self.utf8_buf.clear();
            }
        }

        /// Checks one candidate generated token BEFORE publication. Returns
        /// `TmlGuardDecision::Allow` on the fast path or `MaskSingleStep` / `Terminate` when a
        /// token would complete an empty or duplicate DSML parameter name.
        ///
        /// Rollback contract: on `MaskSingleStep`, `check` restores `tail` and `utf8_buf` from
        /// stack snapshots while each `process_*` handler is responsible for restoring
        /// `self.state` transactionally (verified by `debug_assert_eq!` in debug builds).
        /// Only the incremented `interventions` counter is retained.
        pub(crate) fn check(&mut self, token: u32) -> TmlGuardDecision {
            if token as usize >= self.trie_vocab {
                return TmlGuardDecision::Allow;
            }

            // While reasoning is open with registered `</think>` control tokens, remain
            // completely inactive with zero trie lookup and zero heap allocation.
            if self.in_reasoning && !self.think_end_tokens.is_empty() {
                if self.think_end_tokens.contains(&token) {
                    self.in_reasoning = false;
                    self.tail.clear();
                    self.utf8_buf.clear();
                }
                return TmlGuardDecision::Allow;
            }

            let use_sentinel = !self.dsml_tokens.is_empty();
            let is_dsml_control = use_sentinel && self.dsml_tokens.contains(&token);

            // Sentinel fast paths across the three high-volume generation states
            // (`OutsideCalls`, `InCalls`, and `InInvoke::InParamBody`): avoid heap state
            // snapshots, UTF-8 decoding, and delimiter scans when `tail` holds no sentinel
            // byte and this token is not a registered DSML control token.
            if !self.in_reasoning
                && use_sentinel
                && !is_dsml_control
                && !self.tail.contains(&DSML_SENTINEL_BYTE)
            {
                let allow_slash = match self.state {
                    GuardState::OutsideCalls => Some(false),
                    GuardState::InCalls
                    | GuardState::InInvoke {
                        sub: ParamSubState::InParamBody { .. },
                        ..
                    } => Some(true),
                    _ => None,
                };
                if let Some(allow_slash) = allow_slash {
                    let raw = token_text_bytes(self.tok_env.tok_trie(), token);
                    if fast_advance_sentinel_prefix(
                        &mut self.tail,
                        &mut self.utf8_buf,
                        raw,
                        allow_slash,
                    ) {
                        return TmlGuardDecision::Allow;
                    }
                }
            }

            let token_bytes = TokenBytes::copy_from_slice(token_text_bytes(
                self.tok_env.tok_trie(),
                token,
            ));

            // Reasoning without a registered `</think>` control token: scan rolling UTF-8 tail.
            if self.in_reasoning {
                let decoded = decode_utf8_stream_cow(&mut self.utf8_buf, token_bytes.as_slice());
                if !decoded.is_empty() {
                    push_tail(&mut self.tail, decoded.as_bytes());
                    if let Some(pos) = find_bytes(&self.tail, super::CONTROL_MARKERS[0].as_bytes())
                    {
                        let after_start = pos + super::CONTROL_MARKERS[0].len();
                        let after_tail = &self.tail[after_start..];
                        // `push_tail` caps `self.tail.len()` at `TAIL_LIMIT`; clamp the slice
                        // to its suffix defensively so a future writer cannot trigger an index panic.
                        let copy_len = after_tail.len().min(TAIL_LIMIT);
                        debug_assert_eq!(copy_len, after_tail.len());
                        let mut after_buf = [0u8; TAIL_LIMIT];
                        after_buf[..copy_len]
                            .copy_from_slice(&after_tail[after_tail.len() - copy_len..]);
                        self.in_reasoning = false;
                        self.tail.clear();
                        if copy_len > 0 {
                            push_tail_sanitized(
                                &mut self.tail,
                                &after_buf[..copy_len],
                                use_sentinel,
                            );
                        }
                    }
                }
                return TmlGuardDecision::Allow;
            }

            // Stack-snapshot `tail` and `utf8_buf` so transactional `MaskSingleStep` rollback
            // needs zero heap allocations on steady-state tokens across all states.
            debug_assert!(self.tail.len() <= TAIL_LIMIT);
            let pre_tail_len = self.tail.len().min(TAIL_LIMIT);
            let mut pre_tail_buf = [0u8; TAIL_LIMIT];
            pre_tail_buf[..pre_tail_len]
                .copy_from_slice(&self.tail[self.tail.len() - pre_tail_len..]);
            debug_assert!(self.utf8_buf.len() <= 8);
            let pre_utf8_len = self.utf8_buf.len().min(8);
            let mut pre_utf8_buf = [0u8; 8];
            pre_utf8_buf[..pre_utf8_len]
                .copy_from_slice(&self.utf8_buf[self.utf8_buf.len() - pre_utf8_len..]);
            let pre_tail = &pre_tail_buf[..pre_tail_len];
            let pre_utf8 = &pre_utf8_buf[..pre_utf8_len];

            // Fast path outside any calls envelope: scan rolling tail for `calls_open` with
            // zero heap allocations even when `use_sentinel` is false.
            if matches!(self.state, GuardState::OutsideCalls) {
                if is_dsml_control {
                    self.utf8_buf.clear();
                    push_tail(&mut self.tail, DSML_SENTINEL.as_bytes());
                } else {
                    let decoded =
                        decode_utf8_stream_cow(&mut self.utf8_buf, token_bytes.as_slice());
                    if !decoded.is_empty() {
                        push_tail_sanitized(&mut self.tail, decoded.as_bytes(), use_sentinel);
                    }
                }
                if let Some(pos) = find_bytes(&self.tail, self.delims.calls_open.as_bytes()) {
                    let rest_start = pos + self.delims.calls_open.len();
                    if rest_start < self.tail.len() {
                        let rest =
                            String::from_utf8_lossy(&self.tail[rest_start..]).into_owned();
                        self.tail.clear();
                        self.state = GuardState::InCalls;
                        let decision =
                            self.process_in_calls(&rest, token, true, pre_tail, pre_utf8);
                        if matches!(decision, TmlGuardDecision::MaskSingleStep(_)) {
                            self.state = GuardState::OutsideCalls;
                            self.tail.clear();
                            self.tail.extend_from_slice(pre_tail);
                            self.utf8_buf.clear();
                            self.utf8_buf.extend_from_slice(pre_utf8);
                        }
                        return decision;
                    }
                    self.tail.clear();
                    self.state = GuardState::InCalls;
                }
                return TmlGuardDecision::Allow;
            }

            let piece: Cow<'_, str> = if is_dsml_control {
                self.utf8_buf.clear();
                Cow::Borrowed(DSML_SENTINEL)
            } else {
                let decoded = decode_utf8_stream_cow(&mut self.utf8_buf, token_bytes.as_slice());
                if decoded.is_empty() {
                    return TmlGuardDecision::Allow;
                }
                if use_sentinel && decoded.as_bytes().contains(&DSML_SENTINEL_BYTE) {
                    Cow::Owned(decoded.replace(DSML_SENTINEL, " "))
                } else {
                    decoded
                }
            };

            #[cfg(debug_assertions)]
            let debug_pre_state = self.state.clone();

            let decision = match self.state {
                GuardState::OutsideCalls => unreachable!(),
                GuardState::InCalls => {
                    self.process_in_calls(&piece, token, false, pre_tail, pre_utf8)
                }
                GuardState::InInvokeHeader { .. } => {
                    self.process_in_invoke_header(&piece, token, false, pre_tail, pre_utf8)
                }
                GuardState::InInvoke { .. } => {
                    self.process_in_invoke(&piece, token, false, pre_tail, pre_utf8)
                }
            };

            if matches!(decision, TmlGuardDecision::MaskSingleStep(_)) {
                // `self.state` is already restored transactionally by each `process_*` handler.
                #[cfg(debug_assertions)]
                debug_assert_eq!(
                    self.state, debug_pre_state,
                    "MaskSingleStep handler failed to restore GuardState transactionally"
                );
                self.tail.clear();
                self.tail.extend_from_slice(pre_tail);
                self.utf8_buf.clear();
                self.utf8_buf.extend_from_slice(pre_utf8);
            }
            decision
        }

        /// Rollback contract: restores `self.state` to `GuardState::InCalls` on `MaskSingleStep`.
        fn process_in_calls(
            &mut self,
            piece: &str,
            token: u32,
            crossed_boundary: bool,
            pre_tail: &[u8],
            pre_utf8: &[u8],
        ) -> TmlGuardDecision {
            let _ = crossed_boundary;
            push_tail(&mut self.tail, piece.as_bytes());
            let tags = [
                self.delims.calls_close.as_str(),
                self.delims.invoke_open.as_str(),
            ];
            let Some((pos, which, needle)) = earliest_tag_bytes(&self.tail, &tags) else {
                return TmlGuardDecision::Allow;
            };
            let rest_start = pos + needle.len();
            if which == 0 {
                // `calls_close`
                self.state = GuardState::OutsideCalls;
                self.tail.drain(..rest_start);
                return TmlGuardDecision::Allow;
            }
            // `invoke_open`
            if rest_start == self.tail.len() {
                self.tail.clear();
                self.state = GuardState::InInvokeHeader { buf: String::new() };
                return TmlGuardDecision::Allow;
            }
            let rest = String::from_utf8_lossy(&self.tail[rest_start..]).into_owned();
            self.tail.clear();
            self.state = GuardState::InInvokeHeader { buf: String::new() };
            let decision = self.process_in_invoke_header(&rest, token, true, pre_tail, pre_utf8);
            if matches!(decision, TmlGuardDecision::MaskSingleStep(_)) {
                self.state = GuardState::InCalls;
            }
            decision
        }

        /// Rollback contract: restores `self.state` (and truncates `buf` to `orig_len`) on
        /// `MaskSingleStep`.
        fn process_in_invoke_header(
            &mut self,
            piece: &str,
            token: u32,
            crossed_boundary: bool,
            pre_tail: &[u8],
            pre_utf8: &[u8],
        ) -> TmlGuardDecision {
            let _ = crossed_boundary;
            let GuardState::InInvokeHeader { buf } = &mut self.state else {
                return TmlGuardDecision::Allow;
            };
            let orig_len = buf.len();
            buf.push_str(piece);
            if buf.len() > 512 {
                self.state = GuardState::InCalls;
                self.tail.clear();
                return TmlGuardDecision::Allow;
            }
            if let Some(gt) = buf.find('>') {
                let tool_name = extract_name_attr(&buf[..gt]);
                if gt + 1 == buf.len() {
                    self.state = GuardState::InInvoke {
                        tool_name,
                        seen_keys: Vec::new(),
                        sub: ParamSubState::WaitTag,
                    };
                    return TmlGuardDecision::Allow;
                }
                let after = buf[gt + 1..].to_owned();
                let mut prev = std::mem::replace(
                    &mut self.state,
                    GuardState::InInvoke {
                        tool_name,
                        seen_keys: Vec::new(),
                        sub: ParamSubState::WaitTag,
                    },
                );
                let decision = self.process_in_invoke(&after, token, true, pre_tail, pre_utf8);
                if matches!(decision, TmlGuardDecision::MaskSingleStep(_)) {
                    if let GuardState::InInvokeHeader { buf } = &mut prev {
                        buf.truncate(orig_len);
                    }
                    self.state = prev;
                }
                return decision;
            }
            TmlGuardDecision::Allow
        }

        /// Rollback contract: truncates `seen_keys` to `orig_seen_len` and restores `saved_sub`
        /// (or restores the full `InInvoke` enum on cross-invoke hops) on `MaskSingleStep`.
        fn process_in_invoke(
            &mut self,
            piece: &str,
            token: u32,
            crossed_boundary: bool,
            pre_tail: &[u8],
            pre_utf8: &[u8],
        ) -> TmlGuardDecision {
            let orig_seen_len = match &self.state {
                GuardState::InInvoke { seen_keys, .. } => seen_keys.len(),
                _ => return TmlGuardDecision::Allow,
            };
            let mut saved_sub: Option<ParamSubState> = None;
            let decision = self.process_in_invoke_inner(
                piece,
                token,
                crossed_boundary,
                pre_tail,
                pre_utf8,
                &mut saved_sub,
            );
            if matches!(decision, TmlGuardDecision::MaskSingleStep(_))
                && let GuardState::InInvoke { seen_keys, sub, .. } = &mut self.state
            {
                seen_keys.truncate(orig_seen_len);
                if let Some(prev_sub) = saved_sub {
                    *sub = prev_sub;
                }
            }
            decision
        }

        fn process_in_invoke_inner(
            &mut self,
            piece: &str,
            token: u32,
            mut crossed_boundary: bool,
            pre_tail: &[u8],
            pre_utf8: &[u8],
            saved_sub: &mut Option<ParamSubState>,
        ) -> TmlGuardDecision {
            let mut rest: Cow<'_, str> = Cow::Borrowed(piece);
            while !rest.is_empty() {
                let GuardState::InInvoke {
                    tool_name,
                    seen_keys,
                    sub,
                } = &mut self.state
                else {
                    return TmlGuardDecision::Allow;
                };
                match sub {
                    ParamSubState::WaitTag => {
                        let closed_exhausted = !self.closed_schema_tools.is_empty()
                            && self.closed_schema_tools.contains(tool_name.as_str())
                            && self.declared_params.get(tool_name.as_str()).is_none_or(
                                |params| {
                                    !params
                                        .iter()
                                        .any(|k| !seen_keys.iter().any(|seen| seen == k))
                                },
                            );
                        push_tail(&mut self.tail, rest.as_bytes());
                        let tags = [
                            self.delims.calls_close.as_str(),
                            self.delims.invoke_close.as_str(),
                            if closed_exhausted {
                                self.delims.param_open_prefix.as_str()
                            } else {
                                self.delims.param_open.as_str()
                            },
                        ];
                        let Some((pos, which, needle)) = earliest_tag_bytes(&self.tail, &tags)
                        else {
                            return TmlGuardDecision::Allow;
                        };
                        let after_start = pos + needle.len();
                        match which {
                            0 => {
                                // `calls_close`
                                self.tail.drain(..after_start);
                                self.state = GuardState::OutsideCalls;
                                return TmlGuardDecision::Allow;
                            }
                            1 => {
                                // `invoke_close`
                                if after_start == self.tail.len() {
                                    self.tail.clear();
                                    self.state = GuardState::InCalls;
                                    return TmlGuardDecision::Allow;
                                }
                                let after = String::from_utf8_lossy(&self.tail[after_start..])
                                    .into_owned();
                                self.tail.clear();
                                let prev = std::mem::replace(&mut self.state, GuardState::InCalls);
                                let decision = self.process_in_calls(
                                    &after, token, true, pre_tail, pre_utf8,
                                );
                                if matches!(decision, TmlGuardDecision::MaskSingleStep(_)) {
                                    self.state = prev;
                                }
                                return decision;
                            }
                            _ if closed_exhausted => {
                                self.tail.clear();
                                if self.interventions >= MAX_INTERVENTIONS {
                                    return TmlGuardDecision::Terminate;
                                }
                                let mask = if crossed_boundary {
                                    build_single_token_exclusion_mask(
                                        &self.tok_env,
                                        self.vocab_size,
                                        token,
                                    )
                                } else {
                                    build_exhausted_wait_tag_mask(
                                        &self.tok_env,
                                        self.vocab_size,
                                        &self.dsml_tokens,
                                        self.delims,
                                        pre_tail,
                                        pre_utf8,
                                        token,
                                    )
                                };
                                self.interventions += 1;
                                return mask.map_or(
                                    TmlGuardDecision::Terminate,
                                    TmlGuardDecision::MaskSingleStep,
                                );
                            }
                            _ => {
                                // `param_open`
                                let after = if after_start < self.tail.len() {
                                    Cow::Owned(
                                        String::from_utf8_lossy(&self.tail[after_start..])
                                            .into_owned(),
                                    )
                                } else {
                                    Cow::Borrowed("")
                                };
                                self.tail.clear();
                                let old = std::mem::replace(
                                    sub,
                                    ParamSubState::InParamAttr { buf: String::new() },
                                );
                                if saved_sub.is_none() {
                                    *saved_sub = Some(old);
                                }
                                crossed_boundary = true;
                                rest = after;
                            }
                        }
                    }
                    ParamSubState::InParamAttr { buf } => {
                        let orig_len = buf.len();
                        buf.push_str(&rest);
                        if let Some(val_start) = find_name_attr_value_start(buf) {
                            let after_quote = &buf[val_start..];
                            let is_closed = !self.closed_schema_tools.is_empty()
                                && self.closed_schema_tools.contains(tool_name.as_str());
                            if let Some(q) = after_quote.find('"') {
                                let key_end = val_start + q;
                                if q > MAX_KEY_BYTES {
                                    *sub = ParamSubState::InParamBody { depth: 1 };
                                    return TmlGuardDecision::Allow;
                                }
                                let key = &buf[val_start..key_end];
                                let closed_undeclared = is_closed
                                    && closed_key_rejected(
                                        self.declared_params.get(tool_name.as_str()),
                                        seen_keys,
                                        key,
                                        false,
                                    );
                                if key.is_empty()
                                    || seen_keys.iter().any(|k| k == key)
                                    || closed_undeclared
                                {
                                    buf.truncate(orig_len);
                                    if self.interventions >= MAX_INTERVENTIONS {
                                        return TmlGuardDecision::Terminate;
                                    }
                                    let mask = if crossed_boundary {
                                        build_single_token_exclusion_mask(
                                            &self.tok_env,
                                            self.vocab_size,
                                            token,
                                        )
                                    } else {
                                        let remaining_closed = if is_closed {
                                            remaining_closed_refs(
                                                &self.declared_params,
                                                &self.closed_schema_tools,
                                                tool_name.as_str(),
                                                seen_keys,
                                            )
                                        } else {
                                            Vec::new()
                                        };
                                        build_attr_opening_mask(
                                            &self.tok_env,
                                            self.vocab_size,
                                            buf.as_str(),
                                            pre_utf8,
                                            seen_keys,
                                            &remaining_closed,
                                            is_closed,
                                            token,
                                        )
                                    };
                                    self.interventions += 1;
                                    return mask.map_or(
                                        TmlGuardDecision::Terminate,
                                        TmlGuardDecision::MaskSingleStep,
                                    );
                                }
                                let owned_key = key.to_owned();
                                let tail_after = if key_end + 1 < buf.len() {
                                    Cow::Owned(buf[key_end + 1..].to_owned())
                                } else {
                                    Cow::Borrowed("")
                                };
                                buf.truncate(orig_len);
                                seen_keys.push(owned_key);
                                let old = std::mem::replace(
                                    sub,
                                    ParamSubState::InParamBody { depth: 1 },
                                );
                                if saved_sub.is_none() {
                                    *saved_sub = Some(old);
                                }
                                crossed_boundary = true;
                                rest = tail_after;
                                continue;
                            }
                            let key_prefix_len = buf.len() - val_start;
                            if key_prefix_len > MAX_KEY_BYTES {
                                *sub = ParamSubState::WaitTag;
                                return TmlGuardDecision::Allow;
                            }
                            if is_closed
                                && key_prefix_len > 0
                                && closed_key_rejected(
                                    self.declared_params.get(tool_name.as_str()),
                                    seen_keys,
                                    &buf[val_start..],
                                    true,
                                )
                            {
                                buf.truncate(orig_len);
                                if self.interventions >= MAX_INTERVENTIONS {
                                    return TmlGuardDecision::Terminate;
                                }
                                let mask = if crossed_boundary {
                                    build_single_token_exclusion_mask(
                                        &self.tok_env,
                                        self.vocab_size,
                                        token,
                                    )
                                } else {
                                    let remaining_closed = remaining_closed_refs(
                                        &self.declared_params,
                                        &self.closed_schema_tools,
                                        tool_name.as_str(),
                                        seen_keys,
                                    );
                                    build_attr_opening_mask(
                                        &self.tok_env,
                                        self.vocab_size,
                                        buf.as_str(),
                                        pre_utf8,
                                        seen_keys,
                                        &remaining_closed,
                                        true,
                                        token,
                                    )
                                };
                                self.interventions += 1;
                                return mask.map_or(
                                    TmlGuardDecision::Terminate,
                                    TmlGuardDecision::MaskSingleStep,
                                );
                            }
                            buf.drain(..val_start);
                            let key_buf = std::mem::take(buf);
                            *sub = ParamSubState::InParamName { key_buf };
                            return TmlGuardDecision::Allow;
                        }
                        if buf.contains('>') || buf.len() > MAX_KEY_BYTES {
                            *sub = ParamSubState::InParamBody { depth: 1 };
                            return TmlGuardDecision::Allow;
                        }
                        return TmlGuardDecision::Allow;
                    }
                    ParamSubState::InParamName { key_buf } => {
                        let is_closed = !self.closed_schema_tools.is_empty()
                            && self.closed_schema_tools.contains(tool_name.as_str());
                        if let Some(q) = rest.find('"') {
                            let cand_len = key_buf.len() + q;
                            if cand_len > MAX_KEY_BYTES {
                                *sub = ParamSubState::WaitTag;
                                return TmlGuardDecision::Allow;
                            }
                            let mut cand_stack = [0u8; MAX_KEY_BYTES];
                            cand_stack[..key_buf.len()].copy_from_slice(key_buf.as_bytes());
                            cand_stack[key_buf.len()..cand_len]
                                .copy_from_slice(&rest.as_bytes()[..q]);
                            let candidate = std::str::from_utf8(&cand_stack[..cand_len])
                                .expect("concatenation of valid UTF-8 slices is valid UTF-8");
                            let closed_undeclared = is_closed
                                && closed_key_rejected(
                                    self.declared_params.get(tool_name.as_str()),
                                    seen_keys,
                                    candidate,
                                    false,
                                );
                            if candidate.is_empty()
                                || seen_keys.iter().any(|k| k == candidate)
                                || closed_undeclared
                            {
                                if self.interventions >= MAX_INTERVENTIONS {
                                    return TmlGuardDecision::Terminate;
                                }
                                let mask = if crossed_boundary {
                                    build_single_token_exclusion_mask(
                                        &self.tok_env,
                                        self.vocab_size,
                                        token,
                                    )
                                } else {
                                    let remaining_closed = if is_closed {
                                        remaining_closed_refs(
                                            &self.declared_params,
                                            &self.closed_schema_tools,
                                            tool_name.as_str(),
                                            seen_keys,
                                        )
                                    } else {
                                        Vec::new()
                                    };
                                    build_param_name_mask(
                                        &self.tok_env,
                                        self.vocab_size,
                                        key_buf.as_str(),
                                        pre_utf8,
                                        seen_keys,
                                        &remaining_closed,
                                        token,
                                    )
                                };
                                self.interventions += 1;
                                return mask.map_or(
                                    TmlGuardDecision::Terminate,
                                    TmlGuardDecision::MaskSingleStep,
                                );
                            }
                            if q + 1 == rest.len() {
                                key_buf.push_str(&rest[..q]);
                                seen_keys.push(std::mem::take(key_buf));
                                *sub = ParamSubState::InParamBody { depth: 1 };
                                return TmlGuardDecision::Allow;
                            }
                            seen_keys.push(candidate.to_owned());
                            let after = Cow::Owned(rest[q + 1..].to_owned());
                            let old = std::mem::replace(
                                sub,
                                ParamSubState::InParamBody { depth: 1 },
                            );
                            if saved_sub.is_none() {
                                *saved_sub = Some(old);
                            }
                            crossed_boundary = true;
                            rest = after;
                            continue;
                        }
                        let next_len = key_buf.len() + rest.len();
                        if next_len > MAX_KEY_BYTES
                            || rest
                                .as_bytes()
                                .iter()
                                .any(|&b| b == b'<' || b == b'>' || b == b'\n')
                        {
                            *sub = ParamSubState::WaitTag;
                            return TmlGuardDecision::Allow;
                        }
                        if is_closed {
                            let mut next_stack = [0u8; MAX_KEY_BYTES];
                            next_stack[..key_buf.len()].copy_from_slice(key_buf.as_bytes());
                            next_stack[key_buf.len()..next_len].copy_from_slice(rest.as_bytes());
                            let next_str = std::str::from_utf8(&next_stack[..next_len])
                                .expect("concatenation of valid UTF-8 slices is valid UTF-8");
                            if closed_key_rejected(
                                self.declared_params.get(tool_name.as_str()),
                                seen_keys,
                                next_str,
                                true,
                            ) {
                                if self.interventions >= MAX_INTERVENTIONS {
                                    return TmlGuardDecision::Terminate;
                                }
                                let mask = if crossed_boundary {
                                    build_single_token_exclusion_mask(
                                        &self.tok_env,
                                        self.vocab_size,
                                        token,
                                    )
                                } else {
                                    let remaining_closed = remaining_closed_refs(
                                        &self.declared_params,
                                        &self.closed_schema_tools,
                                        tool_name.as_str(),
                                        seen_keys,
                                    );
                                    build_param_name_mask(
                                        &self.tok_env,
                                        self.vocab_size,
                                        key_buf.as_str(),
                                        pre_utf8,
                                        seen_keys,
                                        &remaining_closed,
                                        token,
                                    )
                                };
                                self.interventions += 1;
                                return mask.map_or(
                                    TmlGuardDecision::Terminate,
                                    TmlGuardDecision::MaskSingleStep,
                                );
                            }
                        }
                        key_buf.push_str(&rest);
                        return TmlGuardDecision::Allow;
                    }
                    ParamSubState::InParamBody { depth } => {
                        let orig_depth = *depth;
                        push_tail(&mut self.tail, rest.as_bytes());
                        let mut consumed = 0usize;
                        let tags = [
                            self.delims.calls_close.as_str(),
                            self.delims.invoke_close.as_str(),
                            self.delims.param_open.as_str(),
                            self.delims.param_close.as_str(),
                        ];
                        loop {
                            let slice = &self.tail[consumed..];
                            let Some((pos, which, needle)) = earliest_tag_bytes(slice, &tags)
                            else {
                                break;
                            };
                            consumed += pos + needle.len();
                            match which {
                                0 => {
                                    // `calls_close` overrides any unclosed nested parameter tags.
                                    self.tail.drain(..consumed);
                                    self.state = GuardState::OutsideCalls;
                                    return TmlGuardDecision::Allow;
                                }
                                1 => {
                                    // `invoke_close` resets parameter depth cleanly.
                                    if consumed == self.tail.len() {
                                        self.tail.clear();
                                        self.state = GuardState::InCalls;
                                        return TmlGuardDecision::Allow;
                                    }
                                    let leftover = String::from_utf8_lossy(&self.tail[consumed..])
                                        .into_owned();
                                    self.tail.clear();
                                    if saved_sub.is_none() {
                                        *saved_sub =
                                            Some(ParamSubState::InParamBody { depth: orig_depth });
                                    }
                                    let prev =
                                        std::mem::replace(&mut self.state, GuardState::InCalls);
                                    let decision = self.process_in_calls(
                                        &leftover, token, true, pre_tail, pre_utf8,
                                    );
                                    if matches!(decision, TmlGuardDecision::MaskSingleStep(_)) {
                                        self.state = prev;
                                    }
                                    return decision;
                                }
                                2 => {
                                    // `param_open`
                                    *depth = depth.saturating_add(1);
                                }
                                _ => {
                                    // `param_close`
                                    *depth = depth.saturating_sub(1);
                                    if *depth == 0 {
                                        let leftover = if consumed < self.tail.len() {
                                            Cow::Owned(
                                                String::from_utf8_lossy(&self.tail[consumed..])
                                                    .into_owned(),
                                            )
                                        } else {
                                            Cow::Borrowed("")
                                        };
                                        self.tail.clear();
                                        if saved_sub.is_none() {
                                            *saved_sub = Some(ParamSubState::InParamBody {
                                                depth: orig_depth,
                                            });
                                        }
                                        *sub = ParamSubState::WaitTag;
                                        crossed_boundary = true;
                                        rest = leftover;
                                        break;
                                    }
                                }
                            }
                        }
                        if matches!(
                            self.state,
                            GuardState::InInvoke {
                                sub: ParamSubState::WaitTag,
                                ..
                            }
                        ) {
                            continue;
                        }
                        if consumed > 0 {
                            self.tail.drain(..consumed);
                        }
                        return TmlGuardDecision::Allow;
                    }
                }
            }
            TmlGuardDecision::Allow
        }
    }
}

#[cfg(feature = "server")]
pub(crate) use guard::DsmlParameterGuard;

#[cfg(test)]
mod deepseek41_syntax_tests {
    use super::*;
    use crate::output::tagged::OutputConfig;
    type DeepSeekOutput = DsmlOutput<true>;
    use crate::output::{Input, ModelOutput, Termination};
    use crate::server::output::Accumulator;
    use serde_json::json;

    #[test]
    fn every_utf8_split_preserves_multiple_calls_and_typed_values() {
        let text = "thought</think><｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">東京</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"lookup\"><｜DSML｜ parameter name=\"n\" string=\"false\">3</｜DSML｜ parameter></｜DSML｜ invoke>\n</｜DSML｜ calls>";
        for split in text.char_indices().map(|(offset, _)| offset) {
            let mut parser = DeepSeekOutput::new(OutputConfig {
                structured: false,
                start: crate::output::tagged::OutputStart::Reasoning,
                tools: vec![json!({"type":"function", "function":{"name":"lookup"}})],
            });
            let mut output = Accumulator::new("request".into());
            output
                .apply(parser.push(Input::Text(&text[..split])).unwrap())
                .unwrap();
            output
                .apply(parser.push(Input::Text(&text[split..])).unwrap())
                .unwrap();
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let message = output.message();
            assert_eq!(message["reasoning_content"], "thought");
            assert_eq!(message["tool_calls"].as_array().unwrap().len(), 2);
            assert_eq!(
                message["tool_calls"][0]["function"]["arguments"],
                "{\"city\": \"東京\"}"
            );
            assert_eq!(
                message["tool_calls"][1]["function"]["arguments"],
                "{\"n\": 3}"
            );
        }
    }
}

#[cfg(test)]
mod deepseek4_syntax_tests {
    use super::*;
    use crate::output::tagged::OutputConfig;
    type DeepSeekOutput = DsmlOutput<false>;
    use crate::output::{Input, ModelOutput, Termination};
    use crate::server::output::Accumulator;
    use serde_json::json;

    #[test]
    fn every_utf8_split_preserves_multiple_calls_and_typed_values() {
        let text = "thought</think><｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"lookup\">\n<｜DSML｜parameter name=\"city\" string=\"true\">東京</｜DSML｜parameter>\n</｜DSML｜invoke>\n<｜DSML｜invoke name=\"lookup\"><｜DSML｜parameter name=\"n\" string=\"false\">3</｜DSML｜parameter></｜DSML｜invoke>\n</｜DSML｜tool_calls>";
        for split in text.char_indices().map(|(offset, _)| offset) {
            let mut parser = DeepSeekOutput::new(OutputConfig {
                structured: false,
                start: crate::output::tagged::OutputStart::Reasoning,
                tools: vec![json!({"type":"function", "function":{"name":"lookup"}})],
            });
            let mut output = Accumulator::new("request".into());
            output
                .apply(parser.push(Input::Text(&text[..split])).unwrap())
                .unwrap();
            output
                .apply(parser.push(Input::Text(&text[split..])).unwrap())
                .unwrap();
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let message = output.message();
            assert_eq!(message["reasoning_content"], "thought");
            assert_eq!(message["tool_calls"].as_array().unwrap().len(), 2);
            assert_eq!(
                message["tool_calls"][0]["function"]["arguments"],
                "{\"city\": \"東京\"}"
            );
            assert_eq!(
                message["tool_calls"][1]["function"]["arguments"],
                "{\"n\": 3}"
            );
        }
    }
}

#[cfg(test)]
mod reasoning_close_tests {
    use super::*;
    use crate::output::tagged::OutputConfig;
    use crate::output::{Input, ModelOutput, Termination};
    use crate::server::output::Accumulator;

    /// The reported shape: reasoning, its close delimiter token, a short answer, a
    /// second close delimiter token, and the rest of the answer. The DeepSeek
    /// parser skips a thinking-end token outside reasoning, so no close delimiter
    /// reaches content. A plain-text spelling is plain tokens and stays content.
    fn check<const SPACED: bool>(feed: usize, spelled: bool) {
        let close = (128822, "</think>".to_owned());
        let mut parser = DsmlOutput::<SPACED>::new(OutputConfig {
            structured: false,
            start: OutputStart::Reasoning,
            tools: vec![],
        })
        .with_special_tokens(vec![(128821, "<think>".to_owned()), close.clone()]);
        let mut output = Accumulator::new("close".into());
        let second = if spelled { None } else { Some(close.0) };
        let pieces = [
            (None, "Reason."),
            (Some(close.0), close.1.as_str()),
            (None, "Answer."),
            (second, close.1.as_str()),
            (None, "More."),
        ];
        for (token, text) in pieces {
            if let Some(token) = token {
                output
                    .apply(parser.push(Input::Token(token)).unwrap())
                    .unwrap();
                output
                    .apply(parser.push(Input::Text(text)).unwrap())
                    .unwrap();
            } else if feed == 0 {
                output
                    .apply(parser.push(Input::Text(text)).unwrap())
                    .unwrap();
            } else {
                for character in text.chars() {
                    output
                        .apply(parser.push(Input::Text(&character.to_string())).unwrap())
                        .unwrap();
                }
            }
        }
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        let message = output.message();
        assert_eq!(message["reasoning_content"], "Reason.");
        assert_eq!(
            message["content"],
            if spelled { "Answer.</think>More." } else { "Answer.More." }
        );
    }

    #[test]
    fn compact_close_delimiter_tokens_after_reasoning_never_become_content() {
        for feed in 0..2 {
            check::<false>(feed, false);
            check::<false>(feed, true);
        }
    }

    #[test]
    fn spaced_close_delimiter_tokens_after_reasoning_never_become_content() {
        for feed in 0..2 {
            check::<true>(feed, false);
            check::<true>(feed, true);
        }
    }
}

#[cfg(test)]
mod prefixed_tool_tests {
    use super::*;
    use crate::output::tagged::{OutputConfig, OutputStart};
    use crate::output::{Input, ModelOutput, Termination};
    use crate::server::output::Accumulator;
    use serde_json::json;

    fn check<const SPACED: bool>() {
        let separator = if SPACED { " " } else { "" };
        let close = if SPACED {
            "</｜DSML｜ calls>"
        } else {
            "</｜DSML｜tool_calls>"
        };
        let text = format!(
            "\n<｜DSML｜{separator}invoke name=\"lookup\"><｜DSML｜{separator}parameter name=\"city\" string=\"true\">東京</｜DSML｜{separator}parameter></｜DSML｜{separator}invoke>{close}"
        );
        for split in text
            .char_indices()
            .map(|(offset, _)| offset)
            .chain([text.len()])
        {
            let mut parser = DsmlOutput::<SPACED>::new(OutputConfig {
                structured: true,
                start: OutputStart::ToolBody,
                tools: vec![json!({"type":"function", "function":{"name":"lookup"}})],
            });
            let mut output = Accumulator::new("request".into());
            output
                .apply(parser.push(Input::Text(&text[..split])).unwrap())
                .unwrap();
            output
                .apply(parser.push(Input::Text(&text[split..])).unwrap())
                .unwrap();
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let message = output.message();
            assert_eq!(message["tool_calls"][0]["function"]["name"], "lookup");
            assert_eq!(
                message["tool_calls"][0]["function"]["arguments"],
                "{\"city\": \"東京\"}"
            );
            assert!(message.get("reasoning_content").is_none_or(Value::is_null));
        }
    }

    #[test]
    fn compact_tool_body_accepts_every_utf8_split() {
        check::<false>();
    }

    #[test]
    fn spaced_tool_body_accepts_every_utf8_split() {
        check::<true>();
    }
}

#[cfg(test)]
mod retained_literal_tests {
    use super::*;
    use crate::output::tagged::{OutputConfig, OutputStart};
    use crate::output::{Input, ModelOutput, Termination};
    use crate::server::output::Accumulator;
    use serde_json::json;

    /// One call whose `string="false"` values are, in order, `values`, between two
    /// `string="true"` parameters. The output is fed in two pieces split at every
    /// character boundary, and then one character at a time.
    fn arguments<const SPACED: bool>(values: &[&str]) -> Result<Vec<Value>> {
        let separator = if SPACED { " " } else { "" };
        let calls = if SPACED { "calls" } else { "tool_calls" };
        let mut text = format!(
            "thought</think><｜DSML｜{separator}{calls}>\n<｜DSML｜{separator}invoke name=\"run\">\n<｜DSML｜{separator}parameter name=\"label\" string=\"true\">a \"b\" \\.</｜DSML｜{separator}parameter>\n"
        );
        for (index, value) in values.iter().enumerate() {
            text.push_str(&format!(
                "<｜DSML｜{separator}parameter name=\"v{index}\" string=\"false\">{value}</｜DSML｜{separator}parameter>\n"
            ));
        }
        text.push_str(&format!(
            "<｜DSML｜{separator}parameter name=\"tail\" string=\"true\">[\"kept\\.\"</｜DSML｜{separator}parameter>\n</｜DSML｜{separator}invoke>\n</｜DSML｜{separator}{calls}>"
        ));
        let characters: Vec<_> = text
            .char_indices()
            .map(|(offset, character)| &text[offset..offset + character.len_utf8()])
            .collect();
        let mut feeds: Vec<Vec<&str>> = text
            .char_indices()
            .map(|(offset, _)| vec![&text[..offset], &text[offset..]])
            .collect();
        feeds.push(characters);
        let mut results = Vec::new();
        for feed in feeds {
            let mut parser = DsmlOutput::<SPACED>::new(OutputConfig {
                structured: false,
                start: OutputStart::Reasoning,
                tools: vec![json!({"type":"function", "function":{"name":"run"}})],
            });
            let mut output = Accumulator::new("request".into());
            for piece in feed {
                output.apply(parser.push(Input::Text(piece))?)?;
            }
            output.apply(parser.finish(Termination::Eos)?)?;
            output.finish()?;
            let message = output.message();
            assert_eq!(message["tool_calls"].as_array().unwrap().len(), 1);
            let text = message["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap();
            results.push(serde_json::from_str(text).expect("arguments are a JSON object"));
        }
        results.dedup();
        assert_eq!(results.len(), 1, "every feed parses alike");
        Ok(results)
    }

    fn check<const SPACED: bool>() {
        // Shell text written as JSON by hand: an invalid escape, an unescaped
        // quote, an unterminated string, trailing text, and an empty value.
        let invalid = [
            r#"["grep -E '[0-9]+\.[0-9]+' a.log"]"#,
            r#"{"command": "sed 's/"old"/new/g'"}"#,
            r#""echo unterminated"#,
            "3 apples",
            "",
        ];
        let parsed = arguments::<SPACED>(&invalid).unwrap();
        assert_eq!(parsed[0]["label"], "a \"b\" \\.");
        for (index, raw) in invalid.iter().enumerate() {
            assert_eq!(parsed[0][format!("v{index}")], json!(raw));
        }
        // A string parameter after a retained value is escaped as before.
        assert_eq!(parsed[0]["tail"], "[\"kept\\.\"");
        // Valid JSON values keep their type, also between and after retained ones.
        let mixed = ["[1, \"a\\\\.b\"]", "nope", " {\"k\": null} ", "true"];
        let parsed = arguments::<SPACED>(&mixed).unwrap();
        assert_eq!(
            parsed[0],
            json!({"label": "a \"b\" \\.", "v0": [1, "a\\.b"], "v1": "nope", "v2": {"k": null}, "v3": true, "tail": "[\"kept\\.\""})
        );
    }

    #[test]
    fn compact_invalid_json_values_are_retained_as_strings() {
        check::<false>();
    }

    #[test]
    fn spaced_invalid_json_values_are_retained_as_strings() {
        check::<true>();
    }
}

#[cfg(test)]
mod streaming_tests {
    use super::*;
    use crate::output::tagged::{OutputConfig, OutputStart};
    use crate::output::{Input, ModelOutput, Termination};
    use crate::server::output::Accumulator;
    use serde_json::json;

    fn config() -> OutputConfig {
        OutputConfig {
            structured: false,
            start: OutputStart::Reasoning,
            tools: vec![json!({"type":"function", "function":{"name":"write"}})],
        }
    }

    fn envelope(parameters: &str) -> String {
        format!("thought</think><｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"write\">\n{parameters}</｜DSML｜invoke>\n</｜DSML｜tool_calls>")
    }

    fn string_parameter(name: &str, value: &str) -> String {
        format!(
            "<｜DSML｜parameter name=\"{name}\" string=\"true\">{value}</｜DSML｜parameter>\n"
        )
    }

    fn arguments(events: &[Event]) -> String {
        events
            .iter()
            .filter_map(|event| match event {
                Event::ToolArguments { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    fn finish_arguments(parser: &mut DsmlOutput<false>, output: &mut Accumulator) {
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
    }

    #[test]
    fn a_call_opens_and_publishes_arguments_before_its_envelope_closes() {
        let content = "x".repeat(64);
        let text = envelope(&format!(
            "{}{}",
            string_parameter("path", "a.txt"),
            string_parameter("content", &content)
        ));
        let expected = format!("{{\"path\": \"a.txt\", \"content\": \"{content}\"}}");
        let envelope_close = text.find("</｜DSML｜invoke>").unwrap();
        let mut parser = DsmlOutput::<false>::new(config());
        let mut output = Accumulator::new("stream".into());
        let mut published = String::new();
        let mut began = false;
        let mut ended = false;
        for (at, character) in text.char_indices() {
            let before_close = at < envelope_close;
            for event in parser.push(Input::Text(&character.to_string())).unwrap() {
                if before_close {
                    assert!(
                        !matches!(event, Event::ToolEnd { .. }),
                        "the call ended before its envelope closed"
                    );
                    match &event {
                        Event::ToolBegin { index, name, .. } => {
                            assert_eq!((*index, name.as_str()), (0, "write"));
                            assert!(published.is_empty(), "arguments preceded the call header");
                            began = true;
                        }
                        Event::ToolArguments { text, .. } => published.push_str(text),
                        _ => {}
                    }
                } else if matches!(event, Event::ToolEnd { .. }) {
                    ended = true;
                }
                output.apply(vec![event]).unwrap();
            }
        }
        assert!(began, "the call was announced only when its envelope closed");
        assert!(
            expected.starts_with(&published),
            "published fragments are not a prefix of the arguments: {published}"
        );
        assert!(ended, "the completed call never ended");
        finish_arguments(&mut parser, &mut output);
        let stored = output.message()["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .unwrap()
            .to_owned();
        assert_eq!(stored, expected);
    }

    #[test]
    fn published_fragments_reconstruct_the_stored_arguments_at_every_split() {
        let content = "é".repeat(24);
        let text = envelope(&format!(
            "{}{}{}",
            string_parameter("path", "a.txt"),
            string_parameter("content", &content),
            "<｜DSML｜parameter name=\"count\" string=\"false\">42</｜DSML｜parameter>\n"
        ));
        let expected = format!("{{\"path\": \"a.txt\", \"content\": \"{content}\", \"count\": 42}}");
        let invoke_close = text.find("</｜DSML｜invoke>").unwrap();
        for split in text
            .char_indices()
            .map(|(at, _)| at)
            .chain([text.len(), invoke_close])
        {
            let mut parser = DsmlOutput::<false>::new(config());
            let mut output = Accumulator::new("split".into());
            let mut events = parser.push(Input::Text(&text[..split])).unwrap();
            events.extend(parser.push(Input::Text(&text[split..])).unwrap());
            let fragments = arguments(&events);
            let begins = events
                .iter()
                .filter(|event| matches!(event, Event::ToolBegin { .. }))
                .count();
            let ends = events
                .iter()
                .filter(|event| matches!(event, Event::ToolEnd { .. }))
                .count();
            output.apply(events).unwrap();
            finish_arguments(&mut parser, &mut output);
            let stored = output.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap()
                .to_owned();
            assert_eq!((begins, ends), (1, 1), "split {split}");
            assert_eq!(fragments, expected, "split {split}");
            assert_eq!(stored, expected, "split {split}");
        }
        // A push that stops before the invoke close already published a prefix.
        let mut parser = DsmlOutput::<false>::new(config());
        let published = arguments(&parser.push(Input::Text(&text[..invoke_close])).unwrap());
        assert!(!published.is_empty(), "nothing was published before the envelope closed");
        assert!(expected.starts_with(&published), "{published}");
    }

    #[test]
    fn a_rewritten_literal_value_publishes_only_its_final_text() {
        let text = envelope(&format!(
            "{}{}{}",
            string_parameter("label", "a \"b\""),
            "<｜DSML｜parameter name=\"v\" string=\"false\">3 apples</｜DSML｜parameter>\n",
            string_parameter("tail", "x")
        ));
        let tail = text.find("<｜DSML｜parameter name=\"tail\"").unwrap();
        let cut = tail + text[tail..].find('>').unwrap() + 1;
        let mut parser = DsmlOutput::<false>::new(config());
        let mut events = parser.push(Input::Text(&text[..cut])).unwrap();
        let published = arguments(&events);
        assert!(
            published.contains("\"v\": \"3 apples\""),
            "the retained value was not published when the next parameter opened: {published}"
        );
        assert!(!published.contains("\"v\": 3 apples"), "{published}");
        assert!(!events.iter().any(|event| matches!(event, Event::ToolEnd { .. })));
        events.extend(parser.push(Input::Text(&text[cut..])).unwrap());
        assert_eq!(
            serde_json::from_str::<Value>(&arguments(&events)).unwrap(),
            json!({"label": "a \"b\"", "v": "3 apples", "tail": "x"})
        );
    }

    #[test]
    fn a_truncated_announced_call_is_omitted_from_the_stored_message() {
        for (parameters, cut_at, publishes) in [
            (
                string_parameter("content", &"x".repeat(32)),
                "</｜DSML｜parameter>",
                true,
            ),
            (String::new(), ">\n</｜DSML｜invoke>", false),
        ] {
            let text = envelope(&parameters);
            let cut = text.find(cut_at).unwrap();
            for cause in [
                Termination::OutputLimit,
                Termination::UserStop,
                Termination::ExecutionError,
            ] {
                let mut parser = DsmlOutput::<false>::new(config());
                let mut output = Accumulator::new("truncated".into());
                let events = parser.push(Input::Text(&text[..cut])).unwrap();
                assert!(
                    events.iter().any(|event| matches!(event, Event::ToolBegin { index: 0, name, .. } if name == "write")),
                    "the call name was never announced"
                );
                assert_eq!(!arguments(&events).is_empty(), publishes, "{cut_at}");
                assert!(
                    !events
                        .iter()
                        .any(|event| matches!(event, Event::ToolEnd { .. }))
                );
                output.apply(events).unwrap();
                output.apply(parser.finish(cause).unwrap()).unwrap();
                output.discard_unfinished_call();
                output.finish().unwrap();
                assert!(output.message().get("tool_calls").is_none(), "{cause:?}");
            }
        }
    }

    #[test]
    fn dsml_truncated_second_call_keeps_the_completed_first_call() {
        let text = "thought</think><｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"write\"><｜DSML｜parameter name=\"path\" string=\"true\">a.txt</｜DSML｜parameter></｜DSML｜invoke>\n<｜DSML｜invoke name=\"write\"><｜DSML｜parameter name=\"path\" string=\"true\">b";
        for cause in [
            Termination::OutputLimit,
            Termination::UserStop,
            Termination::ExecutionError,
        ] {
            let mut parser = DsmlOutput::<false>::new(config());
            let mut output = Accumulator::new("two_calls".into());
            output.apply(parser.push(Input::Text(text)).unwrap()).unwrap();
            output
                .apply(parser.finish(cause).unwrap())
                .unwrap();
            output.discard_unfinished_call();
            output.finish().unwrap();
            let message = output.message();
            assert_eq!(message["reasoning_content"], "thought", "{cause:?}");
            let calls = message["tool_calls"].as_array().unwrap();
            assert_eq!(calls.len(), 1, "{cause:?}");
            assert_eq!(calls[0]["function"]["arguments"], "{\"path\": \"a.txt\"}");
        }
    }
}

#[cfg(test)]
mod rejection_tests {
    use super::*;
    use crate::output::tagged::{OutputConfig, OutputStart};
    use crate::output::{Input, ModelOutput, Termination};
    use serde_json::json;

    fn parser() -> DsmlOutput<false> {
        DsmlOutput::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: vec![json!({"type":"function", "function":{"name":"write"}})],
        })
    }

    #[test]
    fn end_of_sequence_inside_an_announced_call_is_an_error() {
        let mut parser = parser();
        let events = parser.push(Input::Text(
            "<｜DSML｜tool_calls><｜DSML｜invoke name=\"write\"><｜DSML｜parameter name=\"q\" string=\"true\">par",
        )).unwrap();
        assert!(events.iter().any(|event| matches!(event, Event::ToolBegin { .. })));
        assert!(events.iter().any(|event| matches!(event, Event::ToolArguments { .. })));
        assert!(parser.finish(Termination::Eos).is_err());
    }

    #[test]
    fn a_rejected_argument_object_fails_after_its_fragments_are_published() {
        let text = "<｜DSML｜tool_calls><｜DSML｜invoke name=\"write\"><｜DSML｜parameter name=\"q\" string=\"true\">a</｜DSML｜parameter><｜DSML｜parameter name=\"q\" string=\"true\">b</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>";
        let first_value = text.find("</｜DSML｜parameter>").unwrap() + "</｜DSML｜parameter>".len();
        let mut parser = parser();
        let events = parser.push(Input::Text(&text[..first_value])).unwrap();
        assert!(
            events
                .iter()
                .any(|event| matches!(event, Event::ToolBegin { index: 0, name, .. } if name == "write")),
            "the call name was never announced"
        );
        assert!(
            events.iter().any(|event| matches!(event, Event::ToolArguments { text, .. } if !text.is_empty())),
            "no argument fragment was published before the rejection"
        );
        let err = parser.push(Input::Text(&text[first_value..])).unwrap_err();
        assert!(err.to_string().contains("unique"), "{err}");
    }

    #[cfg(feature = "server")]
    #[test]
    fn dsml_parameter_guard_allows_valid_calls_and_blocks_duplicate_or_empty_keys() {
        use std::collections::{HashMap, HashSet};
        use crate::output::tml::TmlGuardDecision;

        let tok = crate::grammar::tests::byte_tokenizer();
        let compiler =
            crate::grammar::GrammarCompiler::new(&tok, 320, &[256, 257], &[]).unwrap();
        let mut declared = HashMap::new();
        declared.insert(
            "edit".to_owned(),
            vec!["path".to_owned(), "old".to_owned(), "new".to_owned()],
        );
        let closed: HashSet<String> = ["edit".to_owned()].into_iter().collect();
        let encode = |text: &str| -> Vec<u32> {
            text.as_bytes().iter().map(|&b| u32::from(b)).collect()
        };
        let mask_allows = |mask: &[i32], id: u32| -> bool {
            (mask[id as usize / 32] & (1i32 << (id as usize % 32))) != 0
        };

        // 1. Reasoning (including quoted DSML with empty/dup keys) + valid multi-parameter call
        //    (with nested DSML parameter tag inside string value) must pass unconstrained.
        let mut guard = DsmlParameterGuard::new(
            compiler.tok_env(),
            320,
            declared.clone(),
            closed.clone(),
            OutputStart::Reasoning,
            &[],
            true,
        );
        let valid = "reasoning <｜DSML｜ calls><｜DSML｜ invoke name=\"edit\">\
            <｜DSML｜ parameter name=\"\"></｜DSML｜ invoke></｜DSML｜ calls>\
            </think>plain text <｜DSML｜ invoke name=\"edit\"><｜DSML｜ parameter name=\"\"></｜DSML｜ invoke>\
            <｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"edit\">\n\
            <｜DSML｜ parameter name=\"path\" string=\"true\">a<｜DSML｜ parameter name=\"path\">inner</｜DSML｜ parameter>.rs</｜DSML｜ parameter>\n\
            <｜DSML｜ parameter name=\"old\" string=\"true\">x</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n</｜DSML｜ calls>";
        for id in encode(valid) {
            assert_eq!(guard.check(id), TmlGuardDecision::Allow);
        }

        // 2. Duplicate parameter name on a closed-schema tool (`additionalProperties: false`)
        //    is intercepted before publication with a MaskSingleStep forbidding the duplicate
        //    prefix while allowing unseen declared prefixes (`o` for `old`, `n` for `new`).
        let mut dup_guard = DsmlParameterGuard::new(
            compiler.tok_env(),
            320,
            declared.clone(),
            closed.clone(),
            OutputStart::Content,
            &[],
            true,
        );
        let prefix = "<｜DSML｜ calls><｜DSML｜ invoke name=\"edit\">\
            <｜DSML｜ parameter name=\"path\" string=\"true\">a.rs</｜DSML｜ parameter>\
            <｜DSML｜ parameter name=\"";
        for id in encode(prefix) {
            assert_eq!(dup_guard.check(id), TmlGuardDecision::Allow);
        }
        match dup_guard.check(u32::from(b'p')) {
            TmlGuardDecision::MaskSingleStep(mask) => {
                assert!(!mask_allows(&mask, u32::from(b'p')));
                assert!(mask_allows(&mask, u32::from(b'o')));
                assert!(mask_allows(&mask, u32::from(b'n')));
                // Padded vocab slots beyond trie_vocab (258..320) must be masked to 0.
                for pad_id in 258..320u32 {
                    assert!(!mask_allows(&mask, pad_id));
                }
            }
            other => panic!("expected MaskSingleStep on duplicate key prefix, got {other:?}"),
        }

        // 3. Open-schema tool (not in `closed_schema_tools`): extra keys sharing a prefix with
        //    a seen key (e.g. "id_v2" after "id") must be allowed without premature narrowing.
        let mut open_decl = HashMap::new();
        open_decl.insert("open".to_owned(), vec!["id".to_owned(), "name".to_owned()]);
        let mut open_guard = DsmlParameterGuard::new(
            compiler.tok_env(),
            320,
            open_decl,
            HashSet::new(),
            OutputStart::Content,
            &[],
            true,
        );
        let open_call = "<｜DSML｜ calls><｜DSML｜ invoke name=\"open\">\
            <｜DSML｜ parameter name=\"id\" string=\"true\">1</｜DSML｜ parameter>\
            <｜DSML｜ parameter name=\"id_v2\" string=\"true\">2</｜DSML｜ parameter>\
            </｜DSML｜ invoke></｜DSML｜ calls>";
        for id in encode(open_call) {
            assert_eq!(open_guard.check(id), TmlGuardDecision::Allow);
        }

        // 4. Empty parameter name (`name=""`) is intercepted and padded vocab bits stay 0.
        let mut empty_guard = DsmlParameterGuard::new(
            compiler.tok_env(),
            320,
            HashMap::new(),
            HashSet::new(),
            OutputStart::Content,
            &[],
            true,
        );
        for id in encode("<｜DSML｜ calls><｜DSML｜ invoke name=\"free\"><｜DSML｜ parameter name=\"") {
            assert_eq!(empty_guard.check(id), TmlGuardDecision::Allow);
        }
        match empty_guard.check(u32::from(b'"')) {
            TmlGuardDecision::MaskSingleStep(mask) => {
                assert!(!mask_allows(&mask, u32::from(b'"')));
                assert!(mask_allows(&mask, u32::from(b'k')));
                for pad_id in 258..320u32 {
                    assert!(!mask_allows(&mask, pad_id));
                }
            }
            other => panic!("expected MaskSingleStep on empty parameter name, got {other:?}"),
        }

        // 5. Split non-UTF-8 byte-level BPE tokens ("é" = [0xC3, 0xA9], "aé", "aè" = [0xC3, 0xA8])
        //    must be decoded into InParamName without collapsing to empty or ASCII prefixes.
        let mut utf8_guard = DsmlParameterGuard::new(
            compiler.tok_env(),
            320,
            HashMap::new(),
            HashSet::new(),
            OutputStart::Content,
            &[],
            true,
        );
        let utf8_valid = "<｜DSML｜ calls><｜DSML｜ invoke name=\"u\">\
            <｜DSML｜ parameter name=\"é\" string=\"true\">1</｜DSML｜ parameter>\
            <｜DSML｜ parameter name=\"aé\" string=\"true\">2</｜DSML｜ parameter>\
            <｜DSML｜ parameter name=\"aè\" string=\"true\">3</｜DSML｜ parameter>\
            <｜DSML｜ parameter name=\"aé";
        for id in encode(utf8_valid) {
            assert_eq!(utf8_guard.check(id), TmlGuardDecision::Allow);
        }
        // Closing duplicate "aé" must now be intercepted.
        assert!(matches!(
            utf8_guard.check(u32::from(b'"')),
            TmlGuardDecision::MaskSingleStep(_)
        ));

        // 6. Control-token identity + reasoning budget injection + unmatched nested param depth
        //    reset across `</｜DSML｜ invoke>` + anchored `name=` (ignoring `xname="`).
        let control_tokens = vec![(256u32, "</think>".to_owned()), (257u32, "｜DSML｜".to_owned())];
        let mut ctrl_guard = DsmlParameterGuard::new(
            compiler.tok_env(),
            320,
            HashMap::new(),
            HashSet::new(),
            OutputStart::Reasoning,
            &control_tokens,
            true,
        );
        // Literal `</think>` plain bytes do not close reasoning when token 256 is registered.
        for id in encode("thinking</think><｜DSML｜ calls><｜DSML｜ invoke name=\"t\"><｜DSML｜ parameter name=\"\"") {
            assert_eq!(ctrl_guard.check(id), TmlGuardDecision::Allow);
        }
        // Injected closing reasoning token 256 activates the guard.
        ctrl_guard.advance_injected(256);
        // Plain-text UTF-8 `｜DSML｜` (not token 257) inside Markdown must still be ignored.
        for id in encode("```xml\n<｜DSML｜ calls><｜DSML｜ invoke name=\"t\"><｜DSML｜ parameter name=\"\">\n```") {
            assert_eq!(ctrl_guard.check(id), TmlGuardDecision::Allow);
        }
        // Genuine control-token sequence using token 257 opens calls/invoke; unmatched nested
        // `<｜DSML｜ parameter` inside param body resets on `</｜DSML｜ invoke>`, and `xname="`
        // does not alias `name="`.
        let feed_ctrl = |g: &mut DsmlParameterGuard, parts: &[&str]| {
            for &part in parts {
                if part == "｜DSML｜" {
                    assert_eq!(g.check(257), TmlGuardDecision::Allow);
                } else {
                    for id in encode(part) {
                        assert_eq!(g.check(id), TmlGuardDecision::Allow);
                    }
                }
            }
        };
        feed_ctrl(
            &mut ctrl_guard,
            &[
                "<", "｜DSML｜", " calls><", "｜DSML｜", " invoke name=\"t\"><", "｜DSML｜",
                " parameter xname=\"\" name=\"k\" string=\"true\">unclosed <", "｜DSML｜",
                " parameter body</", "｜DSML｜", " invoke><", "｜DSML｜", " invoke name=\"t\"><",
                "｜DSML｜", " parameter name=\"k\" string=\"true\">ok</", "｜DSML｜",
                " parameter><", "｜DSML｜", " parameter name=\"k",
            ],
        );
        assert!(matches!(
            ctrl_guard.check(u32::from(b'"')),
            TmlGuardDecision::MaskSingleStep(_)
        ));
    }

    #[cfg(feature = "server")]
    #[test]
    fn dsml_parameter_guard_rolls_back_mid_token_boundary_crossings() {
        use std::collections::{HashMap, HashSet};
        use crate::output::tml::TmlGuardDecision;

        let compound = "<｜DSML｜ parameter name=\"path\"";
        let compound_id = 258u32;
        let tok = crate::grammar::tests::byte_tokenizer_with(&[compound]);
        let compiler =
            crate::grammar::GrammarCompiler::new(&tok, 260, &[256, 257], &[]).unwrap();
        let encode = |text: &str| -> Vec<u32> {
            text.as_bytes().iter().map(|&b| u32::from(b)).collect()
        };
        let mask_allows = |mask: &[i32], id: u32| -> bool {
            (mask[id as usize / 32] & (1i32 << (id as usize % 32))) != 0
        };

        let mut guard = DsmlParameterGuard::new(
            compiler.tok_env(),
            260,
            HashMap::new(),
            HashSet::new(),
            OutputStart::Content,
            &[],
            true,
        );
        let setup = "<｜DSML｜ calls><｜DSML｜ invoke name=\"edit\">\
            <｜DSML｜ parameter name=\"path\" string=\"true\">a.rs</｜DSML｜ parameter>";
        for id in encode(setup) {
            assert_eq!(guard.check(id), TmlGuardDecision::Allow);
        }
        // Now in WaitTag with seen_keys = ["path"]. Feeding `compound_id` crosses into InParamAttr
        // and immediately hits duplicate `"path"`: guard MUST roll back to WaitTag and exclude
        // `compound_id` while still allowing `<` (to open a valid param or `</｜DSML｜ invoke>`).
        match guard.check(compound_id) {
            TmlGuardDecision::MaskSingleStep(mask) => {
                assert!(!mask_allows(&mask, compound_id));
                assert!(mask_allows(&mask, u32::from(b'<')));
            }
            other => panic!("expected MaskSingleStep on compound duplicate token, got {other:?}"),
        }
        // Guard rolled back to WaitTag cleanly: closing the invoke and emitting a fresh invoke
        // with `name="path"` must now succeed without desync!
        let follow = "</｜DSML｜ invoke><｜DSML｜ invoke name=\"edit\">\
            <｜DSML｜ parameter name=\"path\" string=\"true\">b.rs</｜DSML｜ parameter>\
            </｜DSML｜ invoke></｜DSML｜ calls>";
        for id in encode(follow) {
            assert_eq!(guard.check(id), TmlGuardDecision::Allow);
        }
    }

    #[cfg(feature = "server")]
    #[test]
    fn dsml_parameter_guard_enforces_closed_schema_declared_parameters() {
        use std::collections::{HashMap, HashSet};
        use crate::output::tml::TmlGuardDecision;

        let tok_pattern = "pattern";
        let tok_pattern_quote = "pattern\"";
        let tok_attr_pattern = " name=\"pattern";
        let tok_attr_pattern_quote = " name=\"pattern\"";
        let tok_attr_path_quote = " name=\"path\"";
        let tok_path_quote = "path\"";
        let tok_pat = "pat";
        let tok_tern = "tern";
        let tok_h_quote = "h\"";
        let extra = [
            tok_pattern,
            tok_pattern_quote,
            tok_attr_pattern,
            tok_attr_pattern_quote,
            tok_attr_path_quote,
            tok_path_quote,
            tok_pat,
            tok_tern,
            tok_h_quote,
        ];
        let id_pattern = 258u32;
        let id_pattern_quote = 259u32;
        let id_attr_pattern = 260u32;
        let id_attr_pattern_quote = 261u32;
        let id_attr_path_quote = 262u32;
        let id_path_quote = 263u32;
        let id_pat = 264u32;
        let id_tern = 265u32;
        let id_h_quote = 266u32;

        let tok = crate::grammar::tests::byte_tokenizer_with(&extra);
        let vocab_size = 288usize;
        let compiler =
            crate::grammar::GrammarCompiler::new(&tok, vocab_size, &[256, 257], &[]).unwrap();
        let control_tokens = vec![(256u32, "</think>".to_owned()), (257u32, "｜DSML｜".to_owned())];
        let encode = |text: &str| -> Vec<u32> {
            text.as_bytes().iter().map(|&b| u32::from(b)).collect()
        };
        let mask_allows = |mask: &[i32], id: u32| -> bool {
            (mask[id as usize / 32] & (1i32 << (id as usize % 32))) != 0
        };
        let feed_ctrl = |g: &mut DsmlParameterGuard, parts: &[&str]| {
            for &part in parts {
                if part == "｜DSML｜" {
                    assert_eq!(g.check(257), TmlGuardDecision::Allow);
                } else {
                    for id in encode(part) {
                        assert_eq!(g.check(id), TmlGuardDecision::Allow);
                    }
                }
            }
        };

        let mut declared = HashMap::new();
        declared.insert(
            "glob".to_owned(),
            vec![
                "i".to_owned(),
                "path".to_owned(),
                "hidden".to_owned(),
                "gitignore".to_owned(),
                "limit".to_owned(),
            ],
        );
        declared.insert(
            "eval".to_owned(),
            vec!["language".to_owned(), "code".to_owned()],
        );
        declared.insert("read".to_owned(), vec!["i".to_owned(), "path".to_owned()]);
        declared.insert("ping".to_owned(), Vec::new());
        let closed: HashSet<String> = ["glob", "eval", "read", "ping"]
            .into_iter()
            .map(str::to_owned)
            .collect();

        // 1. Closed-schema `glob`: undeclared `pattern` (both single-token and split `pat`+`tern`,
        //    both in InParamName and in InParamAttr) is intercepted and steered to `path`.
        let mut g1 = DsmlParameterGuard::new(
            compiler.tok_env(),
            vocab_size,
            declared.clone(),
            closed.clone(),
            OutputStart::Content,
            &control_tokens,
            true,
        );
        feed_ctrl(
            &mut g1,
            &[
                "<", "｜DSML｜", " calls><", "｜DSML｜", " invoke name=\"glob\"><", "｜DSML｜",
                " parameter name=\"i\" string=\"true\">find</", "｜DSML｜", " parameter><",
                "｜DSML｜", " parameter",
            ],
        );
        // Compound InParamAttr token ` name="pattern` (no closing quote) is rejected immediately.
        match g1.check(id_attr_pattern) {
            TmlGuardDecision::MaskSingleStep(mask) => {
                assert!(!mask_allows(&mask, id_attr_pattern));
                assert!(!mask_allows(&mask, id_attr_pattern_quote));
                assert!(mask_allows(&mask, id_attr_path_quote));
            }
            other => panic!("expected MaskSingleStep on InParamAttr dead prefix, got {other:?}"),
        }
        // Compound InParamAttr token ` name="pattern"` (with closing quote) is rejected too.
        match g1.check(id_attr_pattern_quote) {
            TmlGuardDecision::MaskSingleStep(mask) => {
                assert!(!mask_allows(&mask, id_attr_pattern_quote));
                assert!(!mask_allows(&mask, id_attr_pattern));
                assert!(mask_allows(&mask, id_attr_path_quote));
            }
            other => panic!("expected MaskSingleStep on InParamAttr undeclared key, got {other:?}"),
        }
        // Enter InParamName cleanly (` name="`), then test single-token `pattern` and `pattern"`.
        feed_ctrl(&mut g1, &[" name=\""]);
        match g1.check(id_pattern) {
            TmlGuardDecision::MaskSingleStep(mask) => {
                assert!(!mask_allows(&mask, id_pattern));
                assert!(!mask_allows(&mask, id_pattern_quote));
                assert!(mask_allows(&mask, id_path_quote));
                assert!(mask_allows(&mask, id_pat));
                assert!(!mask_allows(&mask, u32::from(b'i'))); // already seen
            }
            other => panic!("expected MaskSingleStep on InParamName undeclared prefix, got {other:?}"),
        }
        match g1.check(id_pattern_quote) {
            TmlGuardDecision::MaskSingleStep(mask) => {
                assert!(!mask_allows(&mask, id_pattern_quote));
                assert!(mask_allows(&mask, id_path_quote));
            }
            other => panic!("expected MaskSingleStep on InParamName undeclared key, got {other:?}"),
        }
        // Multi-token shared prefix `pat` is allowed; diverging `tern` forces `h` / `h"`.
        assert_eq!(g1.check(id_pat), TmlGuardDecision::Allow);
        // Premature closing quote `"` on `pat` (not a full key) is also rejected.
        match g1.check(u32::from(b'"')) {
            TmlGuardDecision::MaskSingleStep(mask) => {
                assert!(!mask_allows(&mask, u32::from(b'"')));
                assert!(mask_allows(&mask, u32::from(b'h')));
                assert!(mask_allows(&mask, id_h_quote));
            }
            other => panic!("expected MaskSingleStep on premature quote of `pat`, got {other:?}"),
        }
        match g1.check(id_tern) {
            TmlGuardDecision::MaskSingleStep(mask) => {
                assert!(!mask_allows(&mask, id_tern));
                assert!(mask_allows(&mask, u32::from(b'h')));
                assert!(mask_allows(&mask, id_h_quote));
            }
            other => panic!("expected MaskSingleStep on `pat`+`tern`, got {other:?}"),
        }
        // Recover cleanly with `h"` -> completes `path`.
        assert_eq!(g1.check(id_h_quote), TmlGuardDecision::Allow);
        feed_ctrl(&mut g1, &[" string=\"true\">src</", "｜DSML｜", " parameter></", "｜DSML｜", " invoke></", "｜DSML｜", " calls>"]);

        // 2. Closed-schema `eval`: first parameter (`seen_keys` empty) trying undeclared `i` is
        //    rejected and masked strictly to `language` / `code`.
        let mut g2 = DsmlParameterGuard::new(
            compiler.tok_env(),
            vocab_size,
            declared.clone(),
            closed.clone(),
            OutputStart::Content,
            &control_tokens,
            true,
        );
        feed_ctrl(
            &mut g2,
            &[
                "<", "｜DSML｜", " calls><", "｜DSML｜", " invoke name=\"eval\"><", "｜DSML｜",
                " parameter name=\"",
            ],
        );
        match g2.check(u32::from(b'i')) {
            TmlGuardDecision::MaskSingleStep(mask) => {
                assert!(!mask_allows(&mask, u32::from(b'i')));
                assert!(mask_allows(&mask, u32::from(b'l')));
                assert!(mask_allows(&mask, u32::from(b'c')));
            }
            other => panic!("expected MaskSingleStep on eval undeclared first param `i`, got {other:?}"),
        }

        // 3. Exact declared key `i` extended into undeclared `id` must allow closing `"` while
        //    forbidding `d` and other non-quote characters.
        let mut g3 = DsmlParameterGuard::new(
            compiler.tok_env(),
            vocab_size,
            declared.clone(),
            closed.clone(),
            OutputStart::Content,
            &control_tokens,
            true,
        );
        feed_ctrl(
            &mut g3,
            &[
                "<", "｜DSML｜", " calls><", "｜DSML｜", " invoke name=\"glob\"><", "｜DSML｜",
                " parameter name=\"i",
            ],
        );
        match g3.check(u32::from(b'd')) {
            TmlGuardDecision::MaskSingleStep(mask) => {
                assert!(mask_allows(&mask, u32::from(b'"')));
                assert!(!mask_allows(&mask, u32::from(b'd')));
                assert!(!mask_allows(&mask, u32::from(b'p')));
            }
            other => panic!("expected MaskSingleStep forcing quote after exact key `i`, got {other:?}"),
        }

        // 4. Exhausted closed-schema tool (`read` after both `i` and `path`, and 0-arg `ping`):
        //    opening another `<｜DSML｜` parameter in WaitTag is blocked at token 257 while `/`
        //    remains allowed so `</｜DSML｜ invoke>` closes cleanly.
        let mut g4 = DsmlParameterGuard::new(
            compiler.tok_env(),
            vocab_size,
            declared.clone(),
            closed.clone(),
            OutputStart::Content,
            &control_tokens,
            true,
        );
        feed_ctrl(
            &mut g4,
            &[
                "<", "｜DSML｜", " calls><", "｜DSML｜", " invoke name=\"read\"><", "｜DSML｜",
                " parameter name=\"i\" string=\"true\">read</", "｜DSML｜", " parameter><",
                "｜DSML｜", " parameter name=\"path\" string=\"true\">a.rs</", "｜DSML｜",
                " parameter>\n<",
            ],
        );
        match g4.check(257) {
            TmlGuardDecision::MaskSingleStep(mask) => {
                assert!(!mask_allows(&mask, 257));
                assert!(mask_allows(&mask, u32::from(b'/')));
            }
            other => panic!("expected MaskSingleStep on exhausted WaitTag param open, got {other:?}"),
        }
        // Complete `</｜DSML｜ invoke>` then call 0-arg closed-schema `ping` and verify it also
        // blocks opening a parameter while allowing `</｜DSML｜ invoke>`.
        feed_ctrl(
            &mut g4,
            &[
                "/", "｜DSML｜", " invoke><", "｜DSML｜", " invoke name=\"ping\">\n<",
            ],
        );
        match g4.check(257) {
            TmlGuardDecision::MaskSingleStep(mask) => {
                assert!(!mask_allows(&mask, 257));
                assert!(mask_allows(&mask, u32::from(b'/')));
            }
            other => panic!("expected MaskSingleStep on 0-arg closed tool param open, got {other:?}"),
        }
        feed_ctrl(&mut g4, &["/", "｜DSML｜", " invoke></", "｜DSML｜", " calls>"]);

        // 5. Open-schema tool (`glob` NOT in closed_schema_tools): undeclared `pattern` stays
        //    completely unconstrained.
        let mut g5 = DsmlParameterGuard::new(
            compiler.tok_env(),
            vocab_size,
            declared,
            HashSet::new(),
            OutputStart::Content,
            &control_tokens,
            true,
        );
        feed_ctrl(
            &mut g5,
            &[
                "<", "｜DSML｜", " calls><", "｜DSML｜", " invoke name=\"glob\"><", "｜DSML｜",
                " parameter name=\"pattern\" string=\"true\">*.rs</", "｜DSML｜",
                " parameter></", "｜DSML｜", " invoke></", "｜DSML｜", " calls>",
            ],
        );
    }

    #[test]
    fn push_json_escaped_matches_serde_json_for_all_ascii_and_utf8() {
        for byte in 0u8..=127u8 {
            let s = String::from(byte as char);
            let expected = serde_json::to_string(&s).unwrap();
            let mut actual = String::new();
            push_json_escaped(&mut actual, &s);
            assert_eq!(
                actual,
                &expected[1..expected.len() - 1],
                "mismatch for ASCII byte 0x{byte:02x}"
            );
        }
        for sample in [
            "",
            "plain ascii text 12345",
            "line1\nline2\r\t\"quoted\"\\backslash\x08\x0c\x00\x1f\x7f",
            "fn main() { println!(\"hello 中文 🚀 \\n\"); }",
            "<｜DSML｜ parameter name=\"a\">\"x\"</｜DSML｜ parameter>",
        ] {
            let expected = serde_json::to_string(sample).unwrap();
            let mut actual = String::new();
            push_json_escaped(&mut actual, sample);
            assert_eq!(
                actual,
                &expected[1..expected.len() - 1],
                "mismatch for sample {sample:?}"
            );
        }
    }

    #[cfg(feature = "server")]
    #[test]
    fn dsml_guard_sentinel_fast_paths_preserve_split_utf8_two_token_close_and_oob_tokens() {
        use crate::output::tml::TmlGuardDecision;
        use std::collections::{HashMap, HashSet};

        // Include multi-byte compound tokens (`"foo</"`, `"中文"`, `"hello\x1e<"`, `"/"`, `"<"`).
        let extras = ["foo</", "中文", "hello\x1e<", "abc\x1e</", "plain text "];
        let tok = crate::grammar::tests::byte_tokenizer_with(&extras);
        let vocab_size = 320usize;
        let compiler =
            crate::grammar::GrammarCompiler::new(&tok, vocab_size, &[256, 257], &[]).unwrap();
        let control_tokens = vec![(256u32, "</think>".to_owned()), (257u32, "｜DSML｜".to_owned())];
        let mut declared = HashMap::new();
        declared.insert("edit".to_owned(), vec!["path".to_owned(), "content".to_owned()]);
        let closed: HashSet<String> = ["edit".to_owned()].into_iter().collect();
        let encode = |text: &str| -> Vec<u32> {
            text.as_bytes().iter().map(|&b| u32::from(b)).collect()
        };

        let id_foo_close = 258u32;
        let id_cjk = 259u32;
        let id_sentinel_lt = 260u32;
        let id_sentinel_close = 261u32;
        let id_plain = 262u32;

        // 1. Out-of-vocab token during reasoning must return Allow without clearing `in_reasoning`,
        //    and `<` followed by incomplete UTF-8 lead byte `[0xE2]` then control token `257`
        //    must still open `InCalls` (`is_dsml_control` clears incomplete `utf8_buf`).
        let mut g = DsmlParameterGuard::new(
            compiler.tok_env(),
            vocab_size,
            declared.clone(),
            closed.clone(),
            OutputStart::Reasoning,
            &control_tokens,
            true,
        );
        assert_eq!(g.check(999), TmlGuardDecision::Allow); // out-of-vocab
        assert_eq!(g.check(id_plain), TmlGuardDecision::Allow);
        assert_eq!(g.check(256), TmlGuardDecision::Allow); // closes reasoning
        assert_eq!(g.check(id_plain), TmlGuardDecision::Allow);
        assert_eq!(g.tail_bytes(), b"");
        assert_eq!(g.check(id_cjk), TmlGuardDecision::Allow);
        // Literal 0x1e inside plain token must never spoof calls_open, while trailing `<` survives.
        assert_eq!(g.check(id_sentinel_lt), TmlGuardDecision::Allow);
        assert_eq!(g.tail_bytes(), b"<");
        // Incomplete UTF-8 lead byte `[0xE2]` leaves trailing `<` intact in `tail`, then `257`
        // clears `utf8_buf` and forms `<\x1e`.
        assert_eq!(g.check(0xE2), TmlGuardDecision::Allow);
        assert_eq!(g.check(257), TmlGuardDecision::Allow);
        for id in encode(" calls>") {
            assert_eq!(g.check(id), TmlGuardDecision::Allow);
        }

        // Open invoke + `path` param, exercise CJK + plain + incomplete UTF-8 between `<` and `/`
        // (must NOT falsely close `InParamBody`!), then close via 1-token `foo</` + `257`.
        assert_eq!(g.check(u32::from(b'<')), TmlGuardDecision::Allow);
        assert_eq!(g.check(257), TmlGuardDecision::Allow);
        for id in encode(" invoke name=\"edit\"><") {
            assert_eq!(g.check(id), TmlGuardDecision::Allow);
        }
        assert_eq!(g.check(257), TmlGuardDecision::Allow);
        for id in encode(" parameter name=\"path\" string=\"true\">") {
            assert_eq!(g.check(id), TmlGuardDecision::Allow);
        }
        assert_eq!(g.check(id_plain), TmlGuardDecision::Allow);
        assert_eq!(g.tail_bytes(), b"");
        assert_eq!(g.check(id_cjk), TmlGuardDecision::Allow);
        // `<` + incomplete `[0xE2]` + `/` produces `<\u{FFFD}/`, NOT `</`, so `257` + ` parameter>`
        // must NOT close `InParamBody`!
        assert_eq!(g.check(u32::from(b'<')), TmlGuardDecision::Allow);
        assert_eq!(g.tail_bytes(), b"<");
        assert_eq!(g.check(0xE2), TmlGuardDecision::Allow);
        assert_eq!(g.check(u32::from(b'/')), TmlGuardDecision::Allow);
        assert_eq!(g.check(257), TmlGuardDecision::Allow);
        for id in encode(" parameter>") {
            assert_eq!(g.check(id), TmlGuardDecision::Allow);
        }
        // Still inside `InParamBody` (`path`), with `0x1e` in `tail` so the sentinel fast path
        // yields to the full rolling tail; 1-token `foo</` + `257` + ` parameter>` closes cleanly.
        assert_eq!(g.check(id_foo_close), TmlGuardDecision::Allow);
        assert!(g.tail_bytes().ends_with(b"foo</"));
        assert_eq!(g.check(257), TmlGuardDecision::Allow);
        for id in encode(" parameter>") {
            assert_eq!(g.check(id), TmlGuardDecision::Allow);
        }

        // Now in `WaitTag` after `path`: attempting duplicate `path` must be blocked!
        assert_eq!(g.check(u32::from(b'<')), TmlGuardDecision::Allow);
        assert_eq!(g.check(257), TmlGuardDecision::Allow);
        for id in encode(" parameter name=\"") {
            assert_eq!(g.check(id), TmlGuardDecision::Allow);
        }
        assert!(
            matches!(g.check(u32::from(b'p')), TmlGuardDecision::MaskSingleStep(_)),
            "expected duplicate `path` rejection after 1-token `foo</` close"
        );

        // Open `content`, exercise 2-token `<` + `/` + `257` + ` parameter>` close and
        // `abc\x1e</` + `257` + ` invoke>` close!
        for id in encode("content\" string=\"true\">") {
            assert_eq!(g.check(id), TmlGuardDecision::Allow);
        }
        assert_eq!(g.check(id_plain), TmlGuardDecision::Allow);
        assert_eq!(g.tail_bytes(), b"");
        assert_eq!(g.check(id_cjk), TmlGuardDecision::Allow);
        assert_eq!(g.check(u32::from(b'<')), TmlGuardDecision::Allow);
        assert_eq!(g.tail_bytes(), b"<");
        assert_eq!(g.check(u32::from(b'/')), TmlGuardDecision::Allow);
        assert_eq!(g.tail_bytes(), b"</");
        assert_eq!(g.check(257), TmlGuardDecision::Allow);
        for id in encode(" parameter>") {
            assert_eq!(g.check(id), TmlGuardDecision::Allow);
        }
        // Both declared params (`path`, `content`) are now seen -> exhausted `WaitTag` must block
        // opening another `<｜DSML｜` parameter while allowing `</｜DSML｜ invoke>`.
        assert_eq!(g.check(u32::from(b'<')), TmlGuardDecision::Allow);
        assert!(
            matches!(g.check(257), TmlGuardDecision::MaskSingleStep(_)),
            "expected exhausted WaitTag rejection after 2-token `<` + `/` close"
        );
        // Close invoke via `id_sentinel_close` (`abc\x1e</`) + `257` + ` invoke>` and close calls.
        assert_eq!(g.check(id_sentinel_close), TmlGuardDecision::Allow);
        assert_eq!(g.check(257), TmlGuardDecision::Allow);
        for id in encode(" invoke>") {
            assert_eq!(g.check(id), TmlGuardDecision::Allow);
        }
        assert_eq!(g.check(id_cjk), TmlGuardDecision::Allow);
        assert_eq!(g.check(u32::from(b'<')), TmlGuardDecision::Allow);
        assert_eq!(g.check(u32::from(b'/')), TmlGuardDecision::Allow);
        assert_eq!(g.check(257), TmlGuardDecision::Allow);
        for id in encode(" calls>") {
            assert_eq!(g.check(id), TmlGuardDecision::Allow);
        }
        // Back in OutsideCalls: plain text + CJK remains Allow.
        assert_eq!(g.check(id_plain), TmlGuardDecision::Allow);
        assert_eq!(g.check(id_cjk), TmlGuardDecision::Allow);
    }

    #[cfg(feature = "server")]
    #[test]
    #[ignore = "manual release benchmark (--release -- --ignored --nocapture)"]
    fn bench_dsml_guard_and_output_100k_tokens() {
        use crate::output::tml::TmlGuardDecision;
        use std::collections::{HashMap, HashSet};
        use std::hint::black_box;
        use std::time::Instant;

        let pieces = [
            "fn ", "compute", "(x: ", "usize", ") -> ", "Result", "<usize>", " {\n",
            "    let ", "val = ", "x * 2", ";\n", "    Ok(", "val", ")\n}\n",
            "The ", "result ", "looks ", "clean ", "and ", "ready ", "for ", "use. ",
            "\"quoted\"", "\\path\\", "line\n", "中文",
        ];
        let tok = crate::grammar::tests::byte_tokenizer_with(&pieces);
        let vocab_size = 320usize;
        let compiler =
            crate::grammar::GrammarCompiler::new(&tok, vocab_size, &[256, 257], &[]).unwrap();
        let control_tokens = vec![(256u32, "</think>".to_owned()), (257u32, "｜DSML｜".to_owned())];
        let mut declared = HashMap::new();
        declared.insert("edit".to_owned(), vec!["path".to_owned(), "content".to_owned()]);
        let closed: HashSet<String> = ["edit".to_owned()].into_iter().collect();
        let token_ids: Vec<u32> = (0..pieces.len()).map(|i| 258 + i as u32).collect();
        let encode = |text: &str| -> Vec<u32> {
            text.as_bytes().iter().map(|&b| u32::from(b)).collect()
        };

        const N: usize = 100_000;

        // 1. Reasoning phase (registered `</think>` control token).
        let mut g_reason = DsmlParameterGuard::new(
            compiler.tok_env(),
            vocab_size,
            declared.clone(),
            closed.clone(),
            OutputStart::Reasoning,
            &control_tokens,
            true,
        );
        let t0 = Instant::now();
        for i in 0..N {
            black_box(g_reason.check(token_ids[i % token_ids.len()]));
        }
        let reason_ns = t0.elapsed().as_nanos() as f64 / N as f64;

        // 2. OutsideCalls (normal assistant prose with registered DSML control token).
        let mut g_outside = DsmlParameterGuard::new(
            compiler.tok_env(),
            vocab_size,
            declared.clone(),
            closed.clone(),
            OutputStart::Content,
            &control_tokens,
            true,
        );
        let t1 = Instant::now();
        for i in 0..N {
            black_box(g_outside.check(token_ids[i % token_ids.len()]));
        }
        let outside_ns = t1.elapsed().as_nanos() as f64 / N as f64;

        // 3. OutsideCalls (non-sentinel fallback).
        let mut g_outside_plain = DsmlParameterGuard::new(
            compiler.tok_env(),
            vocab_size,
            declared.clone(),
            closed.clone(),
            OutputStart::Content,
            &[],
            true,
        );
        let t2 = Instant::now();
        for i in 0..N {
            black_box(g_outside_plain.check(token_ids[i % token_ids.len()]));
        }
        let outside_plain_ns = t2.elapsed().as_nanos() as f64 / N as f64;

        // 4. InParamBody (writing code/text inside a tool parameter with 1 seen key).
        let mut g_body = DsmlParameterGuard::new(
            compiler.tok_env(),
            vocab_size,
            declared.clone(),
            closed.clone(),
            OutputStart::Content,
            &control_tokens,
            true,
        );
        for part in [
            "<", "｜DSML｜", " calls><", "｜DSML｜", " invoke name=\"edit\"><", "｜DSML｜",
            " parameter name=\"path\" string=\"true\">src/lib.rs</", "｜DSML｜", " parameter><",
            "｜DSML｜", " parameter name=\"content\" string=\"true\">",
        ] {
            if part == "｜DSML｜" {
                assert_eq!(g_body.check(257), TmlGuardDecision::Allow);
            } else {
                for id in encode(part) {
                    assert_eq!(g_body.check(id), TmlGuardDecision::Allow);
                }
            }
        }
        let t3 = Instant::now();
        for i in 0..N {
            black_box(g_body.check(token_ids[i % token_ids.len()]));
        }
        let body_ns = t3.elapsed().as_nanos() as f64 / N as f64;

        // 5. DsmlParameterGuard::new admission throughput (10,000 admissions).
        const ADMITS: usize = 10_000;
        let t4 = Instant::now();
        for _ in 0..ADMITS {
            let g = DsmlParameterGuard::new(
                compiler.tok_env(),
                vocab_size,
                declared.clone(),
                closed.clone(),
                OutputStart::Reasoning,
                &control_tokens,
                true,
            );
            black_box(g);
        }
        let admit_ns = t4.elapsed().as_nanos() as f64 / ADMITS as f64;

        // 6. DsmlOutput<true>::push streaming string tool-argument escaping (50,000 chunks).
        const OUT_N: usize = 50_000;
        let mut out_bytes = 0usize;
        let t5 = Instant::now();
        for _ in 0..50 {
            let mut parser = DsmlOutput::<true>::new(OutputConfig {
                tools: vec![serde_json::json!({"type": "function", "function": {"name": "edit"}})],
                start: OutputStart::Content,
                structured: false,
            })
            .with_special_tokens(control_tokens.clone());
            parser.push(Input::Text("<")).unwrap();
            parser.push(Input::Token(257)).unwrap();
            parser.push(Input::Text("｜DSML｜")).unwrap();
            parser.push(Input::Text(" calls><")).unwrap();
            parser.push(Input::Token(257)).unwrap();
            parser.push(Input::Text("｜DSML｜")).unwrap();
            parser.push(Input::Text(" invoke name=\"edit\"><")).unwrap();
            parser.push(Input::Token(257)).unwrap();
            parser.push(Input::Text("｜DSML｜")).unwrap();
            parser.push(Input::Text(" parameter name=\"content\" string=\"true\">")).unwrap();
            for i in 0..(OUT_N / 50) {
                let evs = parser.push(Input::Text(pieces[i % pieces.len()])).unwrap();
                for ev in evs {
                    if let Event::ToolArguments { text, .. } = ev {
                        out_bytes += text.len();
                    }
                }
            }
            parser.push(Input::Text("</")).unwrap();
            parser.push(Input::Token(257)).unwrap();
            parser.push(Input::Text("｜DSML｜")).unwrap();
            parser.push(Input::Text(" parameter></")).unwrap();
            parser.push(Input::Token(257)).unwrap();
            parser.push(Input::Text("｜DSML｜")).unwrap();
            parser.push(Input::Text(" invoke></")).unwrap();
            parser.push(Input::Token(257)).unwrap();
            parser.push(Input::Text("｜DSML｜")).unwrap();
            parser.push(Input::Text(" calls>")).unwrap();
            parser.finish(Termination::Eos).unwrap();
        }
        let output_ns = t5.elapsed().as_nanos() as f64 / OUT_N as f64;
        black_box(out_bytes);

        eprintln!(
            "BENCH dsml: reasoning={reason_ns:.2} ns/tok | outside_sentinel={outside_ns:.2} ns/tok | outside_plain={outside_plain_ns:.2} ns/tok | in_param_body={body_ns:.2} ns/tok | guard_new={admit_ns:.1} ns/req | output_tool_arg={output_ns:.2} ns/tok (bytes={out_bytes})"
        );
    }
}

#[cfg(test)]
mod zero_dom_validation_tests {
    use super::*;
    use crate::output::{Event, Input, ModelOutput, Termination, tagged::{OutputConfig, OutputStart}};

    /// Verbatim pre-change `validate_arguments` using `HashSet<String>` + `serde_json::Value`.
    fn old_validate_arguments(arguments: &str) -> Result<()> {
        struct OldArguments;
        impl<'de> Visitor<'de> for OldArguments {
            type Value = ();
            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a tool argument object with nonempty, unique keys")
            }
            fn visit_map<M: MapAccess<'de>>(
                self,
                mut map: M,
            ) -> std::result::Result<(), M::Error> {
                let mut keys = HashSet::new();
                while let Some(key) = map.next_key::<String>()? {
                    if key.is_empty() || !keys.insert(key) {
                        return Err(serde::de::Error::custom(
                            "tool argument names must be nonempty and unique",
                        ));
                    }
                    map.next_value::<Value>()?;
                }
                Ok(())
            }
        }
        let mut decoder = serde_json::Deserializer::from_str(arguments);
        decoder
            .deserialize_map(OldArguments)
            .map_err(|error| format!("invalid DeepSeek tool arguments: {error}"))?;
        decoder
            .end()
            .map_err(|error| format!("invalid DeepSeek tool arguments: {error}"))?;
        Ok(())
    }

    #[test]
    fn validate_arguments_and_literal_match_dom_across_edge_cases() {
        // 1. Differential parity for `is_valid_json_literal` vs `[Value; 1]`.
        let mut literal_cases: Vec<String> = [
            "null",
            "true",
            "false",
            "0",
            "-0",
            "-0.0",
            "-9223372036854775808",
            "9223372036854775807",
            "18446744073709551615",
            "18446744073709551616",
            "1e308",
            "1e309",
            "1e400",
            "-1e400",
            "\"plain\"",
            "\"esc\\n\\t\\\"\\\\\\/\\u0041\\uD83D\\uDE00\"",
            "\"\"",
            "[]",
            "{}",
            "[1, {\"a\": [true, null, \"x\"]}]",
            "",
            "   ",
            "1, 2",
            "1], [2",
            "123 trailing",
            "[1,]",
            "{\"a\":}",
            "\"\\uD800\"",
            "\"\\uDEAD\"",
            "NaN",
            "Infinity",
            "+1",
            "01",
            "1.",
            "1e",
            "1]",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        for depth in [125usize, 126, 127, 128] {
            literal_cases.push(format!("{}0{}", "[".repeat(depth), "]".repeat(depth)));
            literal_cases.push(format!("{}{}", "[".repeat(depth), "]".repeat(depth)));
            literal_cases.push(format!(
                "{}0{}",
                "{\"a\":".repeat(depth),
                "}".repeat(depth)
            ));
        }
        for case in &literal_cases {
            let expected = serde_json::from_str::<[Value; 1]>(&format!("[{case}]")).is_ok();
            let actual = is_valid_json_literal(case);
            assert_eq!(actual, expected, "is_valid_json_literal mismatch on {case:?}");
        }
        // Explicit boundary checks: 126 nested containers fit inside enclosing `[...]`/`{...}`,
        // 127 hit serde_json's 128-level recursion cap.
        assert!(is_valid_json_literal(&format!(
            "{}0{}",
            "[".repeat(126),
            "]".repeat(126)
        )));
        assert!(!is_valid_json_literal(&format!(
            "{}0{}",
            "[".repeat(127),
            "]".repeat(127)
        )));

        // 2. Differential parity for `validate_arguments` vs `old_validate_arguments`.
        let mut arg_cases: Vec<String> = vec![
            "{}".into(),
            r#"{"a":1,"b":"hello\nworld","c":[true,false,null,{"k":3.5}]}"#.into(),
            // Exactly 8 keys (inline stack array) and 9..16 keys (overflow HashSet).
            (0..8)
                .map(|i| format!("\"k{i}\":{i}"))
                .collect::<Vec<_>>()
                .join(",")
                .pipe(|s| format!("{{{s}}}")),
            (0..9)
                .map(|i| format!("\"k{i}\":{i}"))
                .collect::<Vec<_>>()
                .join(",")
                .pipe(|s| format!("{{{s}}}")),
            (0..16)
                .map(|i| format!("\"k{i}\":{i}"))
                .collect::<Vec<_>>()
                .join(",")
                .pipe(|s| format!("{{{s}}}")),
            // Duplicate plain keys (inline & across 8->9 spill boundary).
            r#"{"a":1,"a":2}"#.into(),
            format!(
                "{{{}}}",
                (0..8)
                    .map(|i| format!("\"k{i}\":{i}"))
                    .chain(std::iter::once("\"k0\":99".into()))
                    .collect::<Vec<_>>()
                    .join(",")
            ),
            format!(
                "{{{}}}",
                (0..10)
                    .map(|i| format!("\"k{i}\":{i}"))
                    .chain(std::iter::once("\"k9\":99".into()))
                    .collect::<Vec<_>>()
                    .join(",")
            ),
            // Duplicate escaped keys (`\n` vs `\u000a`).
            r#"{"a\nb":1,"a\u000ab":2}"#.into(),
            // Unique escaped keys.
            r#"{"a\nb":1,"a\tb":2}"#.into(),
            // Empty key, non-object, trailing tokens, bad float, invalid surrogate.
            r#"{"":1}"#.into(),
            r#"[1,2]"#.into(),
            r#""str""#.into(),
            r#"123"#.into(),
            r#"null"#.into(),
            r#"{"a":1} trailing"#.into(),
            r#"{"a":1e400}"#.into(),
            r#"{"a":"\uD800"}"#.into(),
            r#"{"a":1,"b":[1,2,]}"#.into(),
        ];
        for depth in [125usize, 126, 127, 128] {
            arg_cases.push(format!(
                "{{\"a\":{}0{}}}",
                "[".repeat(depth),
                "]".repeat(depth)
            ));
            arg_cases.push(format!(
                "{{\"a\":{}0{}}}",
                "{\"b\":".repeat(depth),
                "}".repeat(depth)
            ));
        }
        for case in &arg_cases {
            let expected = old_validate_arguments(case).is_ok();
            let actual = validate_arguments(case).is_ok();
            assert_eq!(actual, expected, "validate_arguments mismatch on {case:?}");
        }
    }

    trait Pipe: Sized {
        fn pipe<T>(self, f: impl FnOnce(Self) -> T) -> T {
            f(self)
        }
    }
    impl<S> Pipe for S {}

    #[test]
    fn zero_copy_feed_preserves_spans_verbatim_and_partial_delimiters() {
        // 1. Normal content tokens keep `pending` empty and track exact spans/consumed bytes.
        let mut plain = DsmlOutput::<true>::new(OutputConfig {
            tools: vec![serde_json::json!({"type": "function", "function": {"name": "edit"}})],
            start: OutputStart::Content,
            structured: false,
        });
        let ev1 = plain.push(Input::Text("hello ")).unwrap();
        assert_eq!(ev1, vec![Event::Content("hello ".into())]);
        assert!(plain.pending.is_empty());
        assert_eq!(plain.content_spans(), vec![Some(0..6)]);
        assert_eq!(plain.consumed_bytes(), 6);

        // Partial `<` buffers into `pending`, then resolves cleanly back to empty `pending`.
        let ev2 = plain.push(Input::Text("world<")).unwrap();
        assert_eq!(ev2, vec![Event::Content("world".into())]);
        assert_eq!(plain.pending, "<");
        let ev3 = plain.push(Input::Text("not_a_tag")).unwrap();
        assert_eq!(ev3, vec![Event::Content("<not_a_tag".into())]);
        assert!(plain.pending.is_empty());
        assert_eq!(plain.consumed_bytes(), 21);
        assert!(plain.finish(Termination::Eos).unwrap().is_empty());

        // 2. Structured `verbatim` flip preserves trailing text and byte offsets.
        let mut structured = DsmlOutput::<true>::new(OutputConfig {
            tools: vec![],
            start: OutputStart::Content,
            structured: true,
        });
        let evs = structured.push(Input::Text("  {\"ok\":true}")).unwrap();
        let joined: String = evs
            .into_iter()
            .filter_map(|e| match e {
                Event::Content(s) => Some(s),
                _ => None,
            })
            .collect();
        assert_eq!(joined, "  {\"ok\":true}");
        assert!(structured.verbatim);
        assert!(structured.pending.is_empty());
        assert_eq!(structured.consumed_bytes(), 13);
    }

    /// Manual release A/B microbenchmark for zero-DOM `validate_arguments`, zero-alloc
    /// `is_valid_json_literal`, and zero-`pending`-copy `DsmlOutput::feed`.
    /// Run 3 times: `cargo test --locked --release --manifest-path helios/Cargo.toml --lib --no-default-features --features "server runtime-core frontend" -- output::dsml::zero_dom_validation_tests::bench_dsml_zero_dom_validation_and_feed --exact --ignored --nocapture`
    #[test]
    #[ignore = "manual release benchmark (--release -- --ignored --nocapture)"]
    fn bench_dsml_zero_dom_validation_and_feed() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1. 32 KiB file-edit tool arguments JSON (`validate_arguments` A/B).
        let mut code = String::with_capacity(32 * 1024);
        for line in 0..420 {
            code.push_str(&format!(
                "pub fn process_row_{line}(input: &str) -> Result<String> {{ Ok(format!(\"row={{input}}:{line}\")) }}\n"
            ));
        }
        let edit_args = serde_json::json!({
            "path": "crates/runtime/src/handler.rs",
            "old_string": &code[..code.len() / 2],
            "new_string": &code,
            "replace_all": false,
        })
        .to_string();

        // 2. 12-parameter nested JSON tool arguments (`validate_arguments` A/B with HashSet spill).
        let mut nested_map = serde_json::Map::new();
        for i in 0..12 {
            nested_map.insert(
                format!("param_{i}"),
                serde_json::json!({
                    "enabled": i % 2 == 0,
                    "threshold": (i as f64) * 0.25 + 1.0,
                    "tags": ["alpha", "beta", "gamma", "delta"],
                    "filters": { "include": ["*.rs", "*.toml"], "exclude": ["target/**"], "depth": i }
                }),
            );
        }
        let nested_args = Value::Object(nested_map).to_string();

        // 3. `string="false"` nested JSON literal (`is_valid_json_literal` A/B).
        let literal_json = serde_json::json!({
            "files": (0..64).map(|i| format!("src/mod_{i}/file_{i}.rs")).collect::<Vec<_>>(),
            "options": { "strict": true, "retries": 3, "timeout_ms": 1500.5, "tags": ["a", "b", "c"] }
        })
        .to_string();

        const EDIT_ITERS: usize = 5_000;
        let t0 = Instant::now();
        let mut ok0 = 0usize;
        for _ in 0..EDIT_ITERS {
            ok0 += usize::from(old_validate_arguments(black_box(&edit_args)).is_ok());
        }
        let old_edit_us = t0.elapsed().as_micros() as f64 / EDIT_ITERS as f64;
        let t1 = Instant::now();
        let mut ok1 = 0usize;
        for _ in 0..EDIT_ITERS {
            ok1 += usize::from(validate_arguments(black_box(&edit_args)).is_ok());
        }
        let new_edit_us = t1.elapsed().as_micros() as f64 / EDIT_ITERS as f64;
        assert_eq!(ok0, EDIT_ITERS);
        assert_eq!(ok1, EDIT_ITERS);

        const NESTED_ITERS: usize = 20_000;
        let t2 = Instant::now();
        let mut ok2 = 0usize;
        for _ in 0..NESTED_ITERS {
            ok2 += usize::from(old_validate_arguments(black_box(&nested_args)).is_ok());
        }
        let old_nested_us = t2.elapsed().as_micros() as f64 / NESTED_ITERS as f64;
        let t3 = Instant::now();
        let mut ok3 = 0usize;
        for _ in 0..NESTED_ITERS {
            ok3 += usize::from(validate_arguments(black_box(&nested_args)).is_ok());
        }
        let new_nested_us = t3.elapsed().as_micros() as f64 / NESTED_ITERS as f64;
        assert_eq!(ok2, NESTED_ITERS);
        assert_eq!(ok3, NESTED_ITERS);

        const LIT_ITERS: usize = 20_000;
        let t4 = Instant::now();
        let mut ok4 = 0usize;
        for _ in 0..LIT_ITERS {
            let s = black_box(literal_json.as_str());
            ok4 += usize::from(serde_json::from_str::<[Value; 1]>(&format!("[{s}]")).is_ok());
        }
        let old_lit_us = t4.elapsed().as_micros() as f64 / LIT_ITERS as f64;
        let t5 = Instant::now();
        let mut ok5 = 0usize;
        for _ in 0..LIT_ITERS {
            ok5 += usize::from(is_valid_json_literal(black_box(literal_json.as_str())));
        }
        let new_lit_us = t5.elapsed().as_micros() as f64 / LIT_ITERS as f64;
        assert_eq!(ok4, LIT_ITERS);
        assert_eq!(ok5, LIT_ITERS);

        eprintln!(
            "BENCH dsml_zero_dom: edit_args_32k({}B) {old_edit_us:.2}->{new_edit_us:.2}us ({:.2}x) | nested_12params({}B) {old_nested_us:.2}->{new_nested_us:.2}us ({:.2}x) | close_literal({}B) {old_lit_us:.2}->{new_lit_us:.2}us ({:.2}x)",
            edit_args.len(),
            old_edit_us / new_edit_us,
            nested_args.len(),
            old_nested_us / new_nested_us,
            literal_json.len(),
            old_lit_us / new_lit_us,
        );
    }
}

#[cfg(all(test, feature = "server"))]
mod guard_and_escape_bench_tests {
    use super::*;
    use crate::output::tagged::OutputStart;
    use crate::output::tml::TmlGuardDecision;
    use llguidance::toktrie::{TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};
    use std::collections::{HashMap, HashSet};
    use std::hint::black_box;
    use std::sync::Arc;
    use std::time::Instant;

    struct SyntheticTokEnv {
        trie: TokTrie,
    }

    impl TokenizerEnv for SyntheticTokEnv {
        fn tok_trie(&self) -> &TokTrie {
            &self.trie
        }

        fn tokenize_bytes(&self, _bytes: &[u8]) -> Vec<TokenId> {
            Vec::new()
        }
    }

    fn build_large_vocab_env(vocab_size: usize) -> (TokEnv, HashMap<&'static str, u32>) {
        let mut words: Vec<Vec<u8>> = Vec::with_capacity(vocab_size);
        for b in 0u8..=255 {
            words.push(vec![b]);
        }
        // 256: </think>, 257: ｜DSML｜
        let mut special_think = vec![TokTrie::SPECIAL_TOKEN_MARKER];
        special_think.extend_from_slice(b"</think>");
        words.push(special_think);
        let mut special_dsml = vec![TokTrie::SPECIAL_TOKEN_MARKER];
        special_dsml.extend_from_slice("｜DSML｜".as_bytes());
        words.push(special_dsml);

        let named: [&'static str; 24] = [
            " calls>",
            "</",
            " invoke name=\"",
            "edit",
            "\">",
            " parameter",
            " name=\"",
            "path",
            "old_string",
            "new_string",
            "replace_all",
            "mode",
            "\" string=\"true\">",
            "\" string=\"false\">",
            " parameter>",
            " invoke>",
            " calls>\n",
            "pattern",
            "pattern\"",
            "path\"",
            " name=\"pattern\"",
            " name=\"path\"",
            "<｜DSML｜",
            "fn process_row(x: &str) -> Result<()> { Ok(()) }\n",
        ];
        let mut ids = HashMap::with_capacity(named.len());
        for &tok in &named {
            let id = words.len() as u32;
            words.push(tok.as_bytes().to_vec());
            ids.insert(tok, id);
        }
        let mut idx = 0usize;
        while words.len() < vocab_size {
            let piece = match idx % 64 {
                0 => format!("key_{idx}\""),
                1 => format!(" name=\"p{idx}\""),
                2 => format!("<tag_{idx}>"),
                3 => format!("値_{idx}"),
                _ => format!("tok_{idx:05}"),
            };
            words.push(piece.into_bytes());
            idx += 1;
        }
        let trie = TokTrie::from(&TokRxInfo::new(vocab_size as u32, 256), &words);
        (Arc::new(SyntheticTokEnv { trie }), ids)
    }

    fn declared_and_closed() -> (HashMap<String, Vec<String>>, HashSet<String>) {
        let mut declared = HashMap::new();
        declared.insert(
            "edit".to_owned(),
            vec![
                "path".to_owned(),
                "old_string".to_owned(),
                "new_string".to_owned(),
                "replace_all".to_owned(),
                "mode".to_owned(),
            ],
        );
        declared.insert("ping".to_owned(), Vec::new());
        let closed: HashSet<String> = ["edit", "ping"].into_iter().map(str::to_owned).collect();
        (declared, closed)
    }

    fn mask_ones(mask: &[i32]) -> u64 {
        mask.iter().map(|&w| u64::from((w as u32).count_ones())).sum()
    }

    /// Manual release A/B benchmark for `DsmlParameterGuard::check`, 129,280-token vocabulary
    /// mask builders, and `push_json_escaped`.
    /// Run with:
    /// `cargo test --locked --offline --release --manifest-path helios/Cargo.toml --lib --features "runtime-core server" -- output::dsml::guard_and_escape_bench_tests::bench_dsml_guard_masks_and_escape --exact --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore = "manual release benchmark (--release -- --ignored --nocapture)"]
    fn bench_dsml_guard_masks_and_escape() {
        const VOCAB_SIZE: usize = 129_280;
        let (tok_env, ids) = build_large_vocab_env(VOCAB_SIZE);
        let (declared, closed) = declared_and_closed();
        let control_tokens = vec![(256u32, "</think>".to_owned()), (257u32, "｜DSML｜".to_owned())];

        let encode_bytes = |s: &str| -> Vec<u32> { s.bytes().map(u32::from).collect() };

        // Build one realistic 2-invoke, 5-parameter tool-call token stream (both sentinel and plain).
        let build_call_stream = |use_sentinel: bool| -> Vec<u32> {
            let mut toks = Vec::with_capacity(512);
            let push_dsml = |out: &mut Vec<u32>| {
                if use_sentinel {
                    out.push(257);
                } else {
                    out.extend(encode_bytes("｜DSML｜"));
                }
            };
            toks.push(u32::from(b'<'));
            push_dsml(&mut toks);
            toks.push(ids[" calls>"]);
            for _invoke in 0..2 {
                toks.push(u32::from(b'<'));
                push_dsml(&mut toks);
                toks.push(ids[" invoke name=\""]);
                toks.push(ids["edit"]);
                toks.push(ids["\">"]);
                for param in ["path", "old_string", "new_string", "replace_all", "mode"] {
                    toks.push(u32::from(b'<'));
                    push_dsml(&mut toks);
                    toks.push(ids[" parameter"]);
                    toks.push(ids[" name=\""]);
                    toks.push(ids[param]);
                    toks.push(ids["\" string=\"true\">"]);
                    for _ in 0..4 {
                        toks.push(ids["fn process_row(x: &str) -> Result<()> { Ok(()) }\n"]);
                    }
                    // Include an incomplete UTF-8 sequence split + `<` inside body.
                    toks.extend(encode_bytes("x < y && 東京"));
                    toks.push(ids["</"]);
                    push_dsml(&mut toks);
                    toks.push(ids[" parameter>"]);
                }
                toks.push(ids["</"]);
                push_dsml(&mut toks);
                toks.push(ids[" invoke>"]);
            }
            toks.push(ids["</"]);
            push_dsml(&mut toks);
            toks.push(ids[" calls>\n"]);
            toks
        };

        let stream_sentinel = build_call_stream(true);
        let stream_plain = build_call_stream(false);

        // 1. Guard steady-state tool-call streaming (use_sentinel = true).
        const STREAM_ITERS: usize = 200;
        let t0 = Instant::now();
        let mut allow_sentinel = 0u64;
        for _ in 0..STREAM_ITERS {
            let mut g = DsmlParameterGuard::new(
                tok_env.clone(),
                VOCAB_SIZE,
                declared.clone(),
                closed.clone(),
                OutputStart::Content,
                &control_tokens,
                true,
            );
            for &tid in &stream_sentinel {
                if matches!(g.check(black_box(tid)), TmlGuardDecision::Allow) {
                    allow_sentinel += 1;
                }
            }
        }
        let dt_stream_sentinel_ms = t0.elapsed().as_secs_f64() * 1e3;

        // 2. Guard steady-state tool-call streaming (use_sentinel = false).
        let t1 = Instant::now();
        let mut allow_plain = 0u64;
        for _ in 0..STREAM_ITERS {
            let mut g = DsmlParameterGuard::new(
                tok_env.clone(),
                VOCAB_SIZE,
                declared.clone(),
                closed.clone(),
                OutputStart::Content,
                &[],
                true,
            );
            for &tid in &stream_plain {
                if matches!(g.check(black_box(tid)), TmlGuardDecision::Allow) {
                    allow_plain += 1;
                }
            }
        }
        let dt_stream_plain_ms = t1.elapsed().as_secs_f64() * 1e3;

        // Helper to position a guard in a specific invoke state for mask benchmarks.
        let make_guard_in_param_name = |closed_tool: bool| -> DsmlParameterGuard {
            let mut g = DsmlParameterGuard::new(
                tok_env.clone(),
                VOCAB_SIZE,
                declared.clone(),
                if closed_tool { closed.clone() } else { HashSet::new() },
                OutputStart::Content,
                &control_tokens,
                true,
            );
            for tid in [
                u32::from(b'<'),
                257,
                ids[" calls>"],
                u32::from(b'<'),
                257,
                ids[" invoke name=\""],
                ids["edit"],
                ids["\">"],
                u32::from(b'<'),
                257,
                ids[" parameter"],
                ids[" name=\""],
                ids["path"],
                ids["\" string=\"true\">"],
                u32::from(b'a'),
                ids["</"],
                257,
                ids[" parameter>"],
                u32::from(b'<'),
                257,
                ids[" parameter"],
                ids[" name=\""],
            ] {
                assert_eq!(g.check(tid), TmlGuardDecision::Allow);
            }
            g
        };

        // 3. Closed-schema `build_param_name_mask` over 129,280 tokens.
        const MASK_ITERS: usize = 60;
        let t2 = Instant::now();
        let mut bits_closed_param = 0u64;
        for batch in 0..(MASK_ITERS / 10) {
            let mut g = make_guard_in_param_name(true);
            for _ in 0..10 {
                match g.check(black_box(ids["pattern"])) {
                    TmlGuardDecision::MaskSingleStep(m) => bits_closed_param += mask_ones(&m),
                    other => panic!("batch {batch}: expected MaskSingleStep, got {other:?}"),
                }
            }
        }
        let dt_mask_closed_ms = t2.elapsed().as_secs_f64() * 1e3;

        // 4. Open-schema `build_param_name_mask` over 129,280 tokens (duplicate key `"path\""`).
        let t3 = Instant::now();
        let mut bits_open_param = 0u64;
        for batch in 0..(MASK_ITERS / 10) {
            let mut g = make_guard_in_param_name(false);
            for _ in 0..10 {
                match g.check(black_box(ids["path\""])) {
                    TmlGuardDecision::MaskSingleStep(m) => bits_open_param += mask_ones(&m),
                    other => panic!("batch {batch}: expected MaskSingleStep, got {other:?}"),
                }
            }
        }
        let dt_mask_open_ms = t3.elapsed().as_secs_f64() * 1e3;

        // 5. `build_attr_opening_mask` over 129,280 tokens.
        let make_guard_in_param_attr = || -> DsmlParameterGuard {
            let mut g = DsmlParameterGuard::new(
                tok_env.clone(),
                VOCAB_SIZE,
                declared.clone(),
                closed.clone(),
                OutputStart::Content,
                &control_tokens,
                true,
            );
            for tid in [
                u32::from(b'<'),
                257,
                ids[" calls>"],
                u32::from(b'<'),
                257,
                ids[" invoke name=\""],
                ids["edit"],
                ids["\">"],
                u32::from(b'<'),
                257,
                ids[" parameter"],
            ] {
                assert_eq!(g.check(tid), TmlGuardDecision::Allow);
            }
            g
        };
        let t4 = Instant::now();
        let mut bits_attr = 0u64;
        for batch in 0..(MASK_ITERS / 10) {
            let mut g = make_guard_in_param_attr();
            for _ in 0..10 {
                match g.check(black_box(ids[" name=\"pattern\""])) {
                    TmlGuardDecision::MaskSingleStep(m) => bits_attr += mask_ones(&m),
                    other => panic!("batch {batch}: expected MaskSingleStep, got {other:?}"),
                }
            }
        }
        let dt_mask_attr_ms = t4.elapsed().as_secs_f64() * 1e3;

        // 6. `build_exhausted_wait_tag_mask` over 129,280 tokens (use_sentinel = true).
        let make_guard_exhausted = |use_sentinel: bool| -> DsmlParameterGuard {
            let mut g = DsmlParameterGuard::new(
                tok_env.clone(),
                VOCAB_SIZE,
                declared.clone(),
                closed.clone(),
                OutputStart::Content,
                if use_sentinel { &control_tokens } else { &[] },
                true,
            );
            let mut seq = Vec::new();
            let push_dsml = |out: &mut Vec<u32>| {
                if use_sentinel {
                    out.push(257);
                } else {
                    out.extend(encode_bytes("｜DSML｜"));
                }
            };
            seq.push(u32::from(b'<'));
            push_dsml(&mut seq);
            seq.push(ids[" calls>"]);
            seq.push(u32::from(b'<'));
            push_dsml(&mut seq);
            seq.push(ids[" invoke name=\""]);
            seq.extend(encode_bytes("ping"));
            seq.push(ids["\">"]);
            // Advance `<` so the next token `257` or `<｜DSML｜` triggers exhausted WaitTag.
            if use_sentinel {
                seq.push(u32::from(b'<'));
            }
            for tid in seq {
                assert_eq!(g.check(tid), TmlGuardDecision::Allow);
            }
            g
        };
        let t5 = Instant::now();
        let mut bits_exhausted_sentinel = 0u64;
        for batch in 0..(MASK_ITERS / 10) {
            let mut g = make_guard_exhausted(true);
            for _ in 0..10 {
                match g.check(black_box(257)) {
                    TmlGuardDecision::MaskSingleStep(m) => bits_exhausted_sentinel += mask_ones(&m),
                    other => panic!("batch {batch}: expected MaskSingleStep, got {other:?}"),
                }
            }
        }
        let dt_mask_exhausted_sentinel_ms = t5.elapsed().as_secs_f64() * 1e3;

        // 7. `build_exhausted_wait_tag_mask` over 129,280 tokens (use_sentinel = false).
        let t6 = Instant::now();
        let mut bits_exhausted_plain = 0u64;
        for batch in 0..(MASK_ITERS / 10) {
            let mut g = make_guard_exhausted(false);
            for _ in 0..10 {
                match g.check(black_box(ids["<｜DSML｜"])) {
                    TmlGuardDecision::MaskSingleStep(m) => bits_exhausted_plain += mask_ones(&m),
                    other => panic!("batch {batch}: expected MaskSingleStep, got {other:?}"),
                }
            }
        }
        let dt_mask_exhausted_plain_ms = t6.elapsed().as_secs_f64() * 1e3;

        // 8. `push_json_escaped` on 32 KiB realistic Rust source + 1 KiB clean prose.
        let mut code_32k = String::with_capacity(34 * 1024);
        for line in 0..380 {
            code_32k.push_str(&format!(
                "pub fn process_row_{line}(input: &str) -> Result<String> {{ let s = \"val\\\\{line}\"; Ok(format!(\"row={{input}}:{{s}}\")) }} // 東京\n"
            ));
        }
        let clean_1k = "The quick brown fox jumps over the lazy dog 0123456789 without any quotes or control characters. ".repeat(11);
        let mut out = String::with_capacity(code_32k.len() + 4096);
        const ESC_CODE_ITERS: usize = 3_000;
        let t7 = Instant::now();
        let mut esc_code_bytes = 0u64;
        for _ in 0..ESC_CODE_ITERS {
            out.clear();
            push_json_escaped(&mut out, black_box(&code_32k));
            esc_code_bytes += out.len() as u64;
        }
        let dt_esc_code_ms = t7.elapsed().as_secs_f64() * 1e3;

        const ESC_CLEAN_ITERS: usize = 80_000;
        let t8 = Instant::now();
        let mut esc_clean_bytes = 0u64;
        for _ in 0..ESC_CLEAN_ITERS {
            out.clear();
            push_json_escaped(&mut out, black_box(&clean_1k));
            esc_clean_bytes += out.len() as u64;
        }
        let dt_esc_clean_ms = t8.elapsed().as_secs_f64() * 1e3;

        eprintln!(
            "BENCH dsml_guard_escape: stream_sentinel={dt_stream_sentinel_ms:.2}ms(ok={allow_sentinel}) \
            | stream_plain={dt_stream_plain_ms:.2}ms(ok={allow_plain}) \
            | mask_closed={dt_mask_closed_ms:.2}ms(bits={bits_closed_param}) \
            | mask_open={dt_mask_open_ms:.2}ms(bits={bits_open_param}) \
            | mask_attr={dt_mask_attr_ms:.2}ms(bits={bits_attr}) \
            | mask_exh_sent={dt_mask_exhausted_sentinel_ms:.2}ms(bits={bits_exhausted_sentinel}) \
            | mask_exh_plain={dt_mask_exhausted_plain_ms:.2}ms(bits={bits_exhausted_plain}) \
            | esc_32k={dt_esc_code_ms:.2}ms(bytes={esc_code_bytes}) \
            | esc_clean1k={dt_esc_clean_ms:.2}ms(bytes={esc_clean_bytes})"
        );
    }

    #[test]
    fn swar_push_json_escaped_matches_reference_across_all_bytes_and_alignments() {
        fn reference_push_json_escaped(out: &mut String, text: &str) {
            let bytes = text.as_bytes();
            let mut start = 0usize;
            for (i, &b) in bytes.iter().enumerate() {
                let esc = match b {
                    b'"' => "\\\"",
                    b'\\' => "\\\\",
                    0x08 => "\\b",
                    0x0c => "\\f",
                    b'\n' => "\\n",
                    b'\r' => "\\r",
                    b'\t' => "\\t",
                    0x00..=0x1f => {
                        if start < i {
                            out.push_str(&text[start..i]);
                        }
                        const HEX: &[u8; 16] = b"0123456789abcdef";
                        let seq = [
                            b'\\',
                            b'u',
                            b'0',
                            b'0',
                            HEX[(b >> 4) as usize],
                            HEX[(b & 0x0f) as usize],
                        ];
                        out.push_str(std::str::from_utf8(&seq).unwrap());
                        start = i + 1;
                        continue;
                    }
                    _ => continue,
                };
                if start < i {
                    out.push_str(&text[start..i]);
                }
                out.push_str(esc);
                start = i + 1;
            }
            if start < bytes.len() {
                out.push_str(&text[start..]);
            }
        }

        let check = |s: &str| {
            let mut actual = String::new();
            let mut expected = String::new();
            push_json_escaped(&mut actual, s);
            reference_push_json_escaped(&mut expected, s);
            assert_eq!(actual, expected, "mismatch vs reference for {s:?}");
            let via_serde = serde_json::to_string(s).unwrap();
            assert_eq!(
                actual,
                &via_serde[1..via_serde.len() - 1],
                "mismatch vs serde_json for {s:?}"
            );
        };

        // 1. Every ASCII char + multi-byte UTF-8 across every 8-byte lane alignment 0..=16.
        let mut chars: Vec<char> = (0u8..=0x7f).map(char::from).collect();
        chars.extend(['é', 'λ', '東', '京', '｜', '🚀']);
        for &c in &chars {
            for pre in 0..=16 {
                for post in [0usize, 1, 7, 8, 9] {
                    let mut s = "a".repeat(pre);
                    s.push(c);
                    s.push_str(&"z".repeat(post));
                    check(&s);
                }
            }
        }

        // 2. Exhaustive adjacent pairs across critical borrow-boundary bytes in every lane 0..=8.
        let boundary_chars = [
            '\x00', '\x01', '\x08', '\x0a', '\x1f', ' ', '!', '"', '#', '[', '\\', ']', '\x7f',
            'é', '東',
        ];
        for &a in &boundary_chars {
            for &b in &boundary_chars {
                for pre in 0..=8 {
                    let mut s = "x".repeat(pre);
                    s.push(a);
                    s.push(b);
                    s.push_str("tail01234567");
                    check(&s);
                }
            }
        }

        // 3. Clean strings of lengths 0..=65 without any escapable bytes.
        for len in 0..=65 {
            check(&"AbcDef0123456789".repeat(5)[..len]);
        }
    }

    #[test]
    fn mask_builders_and_earliest_tag_match_reference_bit_for_bit() {
        // Build a tricky vocabulary with invalid UTF-8, partial attributes, sentinel bytes,
        // UTF-8 parameter fragments, and plain-text DSML prefixes.
        let mut words: Vec<Vec<u8>> = (0u8..=255).map(|b| vec![b]).collect();
        let mut special_think = vec![TokTrie::SPECIAL_TOKEN_MARKER];
        special_think.extend_from_slice(b"</think>");
        words.push(special_think); // 256
        let mut special_dsml = vec![TokTrie::SPECIAL_TOKEN_MARKER];
        special_dsml.extend_from_slice("｜DSML｜".as_bytes());
        words.push(special_dsml); // 257

        let extra_raw: &[&[u8]] = &[
            b"",
            b"\"",
            b"\" ",
            b"path",
            b"path\"",
            b"path\" string=\"true\">",
            b"pat",
            b"pattern",
            b"pattern\"",
            b"h\"",
            b"p",
            b" name=\"",
            b" name=\"path\"",
            b" name=\"pattern\"",
            b" name=\"pat",
            b" name=\"\"",
            b"=\"path\"",
            b"=\"pattern",
            b"me=\"path\"",
            b"xname=\"pattern\"",
            b" string=\"true\" name=\"path\"",
            b" string=\"true\"",
            b"\xff\"",
            b"\x80name=\"path\"",
            b"\x1e",
            b"<\x1e",
            b"</\x1e invoke>",
            b"a\x1eb",
            "東京\"".as_bytes(),
            &"東京\"".as_bytes()[1..], // completes pending 0xe6 byte into "東京\""
            "<｜DSML｜".as_bytes(),
            "｜DSML｜".as_bytes(),
            &"<｜DSML｜".as_bytes()[1..],
            &"<｜DSML｜".as_bytes()[2..],
            &"<｜DSML｜".as_bytes()[4..],
            "</｜DSML｜ invoke>".as_bytes(),
            "</｜DSML｜ calls><｜DSML｜".as_bytes(),
            "<｜DSML｜</｜DSML｜ invoke>".as_bytes(),
        ];
        for &raw in extra_raw {
            words.push(raw.to_vec());
        }
        let vocab_size = words.len() + 17; // non-multiple-of-32 padded vocab
        let trie = TokTrie::from(&TokRxInfo::new(words.len() as u32, 256), &words);
        let tok_env: TokEnv = Arc::new(SyntheticTokEnv { trie });
        let trie_ref = tok_env.tok_trie();
        let trie_vocab = trie_ref.vocab_size().min(vocab_size);

        let token_bytes = |tid: u32| -> &[u8] {
            let raw = trie_ref.token(tid);
            if raw.first() == Some(&TokTrie::SPECIAL_TOKEN_MARKER) {
                &raw[1..]
            } else {
                raw
            }
        };
        let full_mask = || -> Vec<i32> {
            let words_n = vocab_size.div_ceil(32);
            let mut m = vec![0i32; words_n];
            for tid in 0..trie_vocab {
                m[tid / 32] |= 1i32 << (tid % 32);
            }
            m
        };
        let find_name_ref = |s: &str| -> Option<usize> {
            let bytes = s.as_bytes();
            let mut from = 0usize;
            while let Some(rel) = s[from..].find("name=\"") {
                let pos = from + rel;
                if pos == 0 || bytes[pos - 1].is_ascii_whitespace() {
                    return Some(pos + 6);
                }
                from = pos + 1;
            }
            None
        };
        let earliest_str_ref = |haystack: &str, tags: &[&str]| -> Option<(usize, usize)> {
            let mut best: Option<(usize, usize)> = None;
            for (idx, &needle) in tags.iter().enumerate() {
                if let Some(pos) = haystack.find(needle) {
                    match best {
                        Some((bpos, _)) if bpos <= pos => {}
                        _ => best = Some((pos, idx)),
                    }
                }
            }
            best
        };

        // 1. Differential parity for `build_param_name_mask`.
        let ref_param_name_mask = |key_buf: &str,
                                   pending_utf8: &[u8],
                                   seen_keys: &[String],
                                   remaining_closed: &[&str],
                                   rejected_token: u32|
         -> Option<Vec<i32>> {
            if pending_utf8.is_empty() && !remaining_closed.is_empty() {
                let suffixes: Vec<&str> = remaining_closed
                    .iter()
                    .filter_map(|k| k.strip_prefix(key_buf))
                    .collect();
                if !suffixes.is_empty() {
                    let mut mask = vec![0i32; vocab_size.div_ceil(32)];
                    let mut allowed = 0usize;
                    for tid in 0..trie_vocab {
                        if tid as u32 == rejected_token {
                            continue;
                        }
                        let Ok(piece) = std::str::from_utf8(token_bytes(tid as u32)) else {
                            continue;
                        };
                        if piece.is_empty() {
                            continue;
                        }
                        let ok = if let Some(q) = piece.find('"') {
                            suffixes.contains(&&piece[..q])
                        } else {
                            suffixes.iter().any(|s| !s.is_empty() && s.starts_with(piece))
                        };
                        if ok {
                            mask[tid / 32] |= 1i32 << (tid % 32);
                            allowed += 1;
                        }
                    }
                    if allowed > 0 {
                        return Some(mask);
                    }
                }
            }
            let mut mask = full_mask();
            let mut scratch = Vec::new();
            for tid in 0..trie_vocab {
                let forbid = if tid as u32 == rejected_token {
                    true
                } else {
                    let pb = token_bytes(tid as u32);
                    let dec = if pending_utf8.is_empty() {
                        std::str::from_utf8(pb).ok()
                    } else {
                        scratch.clear();
                        scratch.extend_from_slice(pending_utf8);
                        scratch.extend_from_slice(pb);
                        std::str::from_utf8(&scratch).ok()
                    };
                    if let Some(piece) = dec
                        && let Some(q) = piece.find('"')
                    {
                        let before = &piece[..q];
                        (key_buf.is_empty() && before.is_empty())
                            || seen_keys.iter().any(|k| {
                                k.len() == key_buf.len() + before.len()
                                    && k.starts_with(key_buf)
                                    && k[key_buf.len()..] == *before
                            })
                    } else {
                        false
                    }
                };
                if forbid {
                    mask[tid / 32] &= !(1i32 << (tid % 32));
                }
            }
            mask.iter().any(|&w| w != 0).then_some(mask)
        };

        let seen = vec!["path".to_owned(), "東京".to_owned()];
        for (key_buf, pending, remaining, rej) in [
            ("", &[][..], &["path", "mode"][..], 265u32),
            ("pat", &[][..], &["path", "mode"][..], 266u32),
            ("path", &[][..], &["path", "mode"][..], u32::from(b'x')),
            ("zzz", &[][..], &["path"][..], u32::from(b'"')),
            ("", &[][..], &[][..], u32::from(b'"')),
            ("pat", &[][..], &[][..], 268u32),
            ("nomatch", &[][..], &[][..], u32::from(b'"')),
            ("", &[0xe6u8][..], &[][..], 260u32),
            ("", &[0xe6u8][..], &["path"][..], 260u32),
        ] {
            let actual = guard::test_build_param_name_mask(
                &tok_env, vocab_size, key_buf, pending, &seen, remaining, rej,
            );
            let expected = ref_param_name_mask(key_buf, pending, &seen, remaining, rej);
            assert_eq!(
                actual, expected,
                "param_name_mask mismatch key_buf={key_buf:?} pending={pending:?} rem={remaining:?}"
            );
        }

        // 2. Differential parity for `build_attr_opening_mask`.
        let ref_attr_mask = |attr_buf: &str,
                             pending_utf8: &[u8],
                             seen_keys: &[String],
                             remaining_closed: &[&str],
                             is_closed: bool,
                             rejected_token: u32|
         -> Option<Vec<i32>> {
            let mut mask = full_mask();
            let mut scratch = Vec::new();
            let enforce = is_closed && !remaining_closed.is_empty();
            for tid in 0..trie_vocab {
                let forbid = if tid as u32 == rejected_token {
                    true
                } else {
                    scratch.clear();
                    scratch.extend_from_slice(attr_buf.as_bytes());
                    scratch.extend_from_slice(pending_utf8);
                    scratch.extend_from_slice(token_bytes(tid as u32));
                    if let Ok(combined) = std::str::from_utf8(&scratch)
                        && let Some(vs) = find_name_ref(combined)
                    {
                        let after = &combined[vs..];
                        if let Some(q) = after.find('"') {
                            let key = &after[..q];
                            key.is_empty()
                                || seen_keys.iter().any(|k| k == key)
                                || (enforce && !remaining_closed.contains(&key))
                        } else if enforce && !after.is_empty() {
                            !remaining_closed.iter().any(|r| r.starts_with(after))
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                };
                if forbid {
                    mask[tid / 32] &= !(1i32 << (tid % 32));
                }
            }
            mask.iter().any(|&w| w != 0).then_some(mask)
        };

        for attr_buf in [
            "",
            " ",
            " string=\"true\" ",
            " name",
            " name=",
            " name=\"",
            " name=\"pa",
        ] {
            for pending in [&[][..], &[0xe6u8][..]] {
                for (is_closed, remaining) in [
                    (true, &["path", "mode"][..]),
                    (true, &[][..]),
                    (false, &[][..]),
                ] {
                    let actual = guard::test_build_attr_opening_mask(
                        &tok_env, vocab_size, attr_buf, pending, &seen, remaining, is_closed, 270,
                    );
                    let expected =
                        ref_attr_mask(attr_buf, pending, &seen, remaining, is_closed, 270);
                    assert_eq!(
                        actual, expected,
                        "attr_opening_mask mismatch attr={attr_buf:?} pending={pending:?} closed={is_closed}"
                    );
                }
            }
        }

        // 3. Differential parity for `build_exhausted_wait_tag_mask`.
        let ref_exhausted_mask = |dsml_tokens: &[u32],
                                  spaced: bool,
                                  pre_tail: &[u8],
                                  pending_utf8: &[u8],
                                  rejected_token: u32|
         -> Option<Vec<i32>> {
            let use_sentinel = !dsml_tokens.is_empty();
            let tags = guard::test_delims_for_exhausted(spaced, use_sentinel);
            let mut mask = full_mask();
            let mut scratch = Vec::new();
            for tid in 0..trie_vocab {
                let tid_u32 = tid as u32;
                let forbid = if tid_u32 == rejected_token {
                    true
                } else {
                    scratch.clear();
                    scratch.extend_from_slice(pre_tail);
                    if dsml_tokens.contains(&tid_u32) {
                        scratch.push(0x1e);
                    } else {
                        let pb = token_bytes(tid_u32);
                        scratch.extend_from_slice(pending_utf8);
                        if use_sentinel && pb.contains(&0x1e) {
                            scratch.extend(pb.iter().map(|&b| if b == 0x1e { b' ' } else { b }));
                        } else {
                            scratch.extend_from_slice(pb);
                        }
                    }
                    let view = String::from_utf8_lossy(&scratch);
                    matches!(earliest_str_ref(&view, &tags), Some((_, 2)))
                };
                if forbid {
                    mask[tid / 32] &= !(1i32 << (tid % 32));
                }
            }
            mask.iter().any(|&w| w != 0).then_some(mask)
        };

        let plain_prefix = "<｜DSML｜".as_bytes();
        let mut pre_tails: Vec<Vec<u8>> = vec![
            b"".to_vec(),
            b"\n".to_vec(),
            b"<".to_vec(),
            b"</".to_vec(),
            b"<\x1e".to_vec(),
            b"</\x1e".to_vec(),
            b"</\x1e invoke><\x1e".to_vec(),
            b"\x80\x9c<".to_vec(),
            b"\x80\x9c<\x1e".to_vec(),
            "</｜DSML｜ invoke>".as_bytes().to_vec(),
            "<｜DSML｜".as_bytes().to_vec(),
        ];
        for k in 1..plain_prefix.len() {
            pre_tails.push(plain_prefix[..k].to_vec());
        }
        for spaced in [true, false] {
            for dsml_tokens in [&[257u32][..], &[][..]] {
                for pre_tail in &pre_tails {
                    for pending in [&[][..], &[0xe6u8][..]] {
                        let actual = guard::test_build_exhausted_wait_tag_mask(
                            &tok_env,
                            vocab_size,
                            dsml_tokens,
                            spaced,
                            pre_tail,
                            pending,
                            257,
                        );
                        let expected =
                            ref_exhausted_mask(dsml_tokens, spaced, pre_tail, pending, 257);
                        assert_eq!(
                            actual, expected,
                            "exhausted_wait_tag_mask mismatch spaced={spaced} dsml={dsml_tokens:?} pre_tail={pre_tail:?} pending={pending:?}"
                        );
                    }
                }
            }
        }

        // 4. `earliest_tag_bytes` tie-breaking when two tags match at the same offset.
        let same_start = ["</a", "</ab", "<"];
        assert_eq!(
            guard::earliest_tag_bytes(b"xx</ab", &same_start),
            Some((2, 0, "</a"))
        );
        let diff_start = ["xyz", "abc"];
        assert_eq!(
            guard::earliest_tag_bytes(b"00abc11xyz", &diff_start),
            Some((2, 1, "abc"))
        );
    }

    #[test]
    fn transactional_guard_rollback_restores_exact_state_on_multi_hop_compound_tokens() {
        let compound_in_calls = "<｜DSML｜ invoke name=\"edit\"><｜DSML｜ parameter name=\"\"";
        let compound_hdr_tail = "it\"><｜DSML｜ parameter name=\"\"";
        let compound_name_then_dup =
            "string\" string=\"true\">v</｜DSML｜ parameter><｜DSML｜ parameter name=\"path\"";
        // Compact (`spaced = false`) multi-hop tokens kept <= `TAIL_LIMIT` (64 B) so every
        // tag fits in the rolling tail buffer inside `InParamBody`:
        // Case 4 tail after `name="mode"`: `></｜DSML｜invoke><｜DSML｜invoke name="p"><｜DSML｜` = 58 B.
        let compound_attr_cross_invoke =
            "name=\"mode\"></｜DSML｜invoke><｜DSML｜invoke name=\"p\"><｜DSML｜";
        // Case 5 (`depth = 2` -> `1` -> `0` -> exhausted `WaitTag`): 22 + 22 + 11 = 55 B.
        let compound_body_depth2_exhausted =
            "</｜DSML｜parameter></｜DSML｜parameter><｜DSML｜";

        let extra = [
            compound_in_calls,
            compound_hdr_tail,
            compound_name_then_dup,
            compound_attr_cross_invoke,
            compound_body_depth2_exhausted,
        ];
        let id_in_calls = 258u32;
        let id_hdr_tail = 259u32;
        let id_name_then_dup = 260u32;
        let id_attr_cross_invoke = 261u32;
        let id_body_depth2 = 262u32;

        let tok = crate::grammar::tests::byte_tokenizer_with(&extra);
        let vocab_size = 288usize;
        let compiler =
            crate::grammar::GrammarCompiler::new(&tok, vocab_size, &[256, 257], &[]).unwrap();
        let (mut declared, mut closed) = declared_and_closed();
        declared.insert("p".to_owned(), Vec::new());
        declared.insert("r".to_owned(), vec!["path".to_owned()]);
        closed.insert("p".to_owned());
        closed.insert("r".to_owned());
        let encode = |s: &str| -> Vec<u32> { s.as_bytes().iter().map(|&b| u32::from(b)).collect() };
        let feed = |g: &mut DsmlParameterGuard, s: &str| {
            for id in encode(s) {
                assert_eq!(
                    g.check(id),
                    TmlGuardDecision::Allow,
                    "unexpected block in {s:?}"
                );
            }
        };

        // Case 1: InCalls -> compound invoke+empty-param -> rolls back to InCalls.
        let mut g1 = DsmlParameterGuard::new(
            compiler.tok_env(),
            vocab_size,
            declared.clone(),
            closed.clone(),
            OutputStart::Content,
            &[],
            true,
        );
        feed(&mut g1, "<｜DSML｜ calls>");
        assert!(matches!(
            g1.check(id_in_calls),
            TmlGuardDecision::MaskSingleStep(_)
        ));
        feed(
            &mut g1,
            "<｜DSML｜ invoke name=\"edit\"><｜DSML｜ parameter name=\"path\" string=\"true\">a</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
        );

        // Case 2: InInvokeHeader partial `" name=\"ed"` -> compound `it">...name=""` ->
        // rolls back `buf` to `" name=\"ed"` so feeding `it">` still extracts tool `"edit"`!
        let mut g2 = DsmlParameterGuard::new(
            compiler.tok_env(),
            vocab_size,
            declared.clone(),
            closed.clone(),
            OutputStart::Content,
            &[],
            true,
        );
        feed(&mut g2, "<｜DSML｜ calls><｜DSML｜ invoke name=\"ed");
        assert!(matches!(
            g2.check(id_hdr_tail),
            TmlGuardDecision::MaskSingleStep(_)
        ));
        // Finish header `"it\">"` -> tool must be `"edit"` (closed schema rejecting `"z"`).
        feed(&mut g2, "it\"><｜DSML｜ parameter name=\"");
        assert!(matches!(
            g2.check(u32::from(b'z')),
            TmlGuardDecision::MaskSingleStep(_)
        ));
        feed(
            &mut g2,
            "path\" string=\"true\">ok</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
        );

        // Case 3: InParamName (`key_buf = "old_"`, `seen_keys = ["path"]`) -> compound token
        // completes `"old_string"`, closes param, and hits duplicate `"path"` -> MUST roll back
        // both `seen_keys` (removing `"old_string"`) AND `InParamName { key_buf: "old_" }`!
        let mut g3 = DsmlParameterGuard::new(
            compiler.tok_env(),
            vocab_size,
            declared.clone(),
            closed.clone(),
            OutputStart::Content,
            &[],
            true,
        );
        feed(
            &mut g3,
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"edit\">\
             <｜DSML｜ parameter name=\"path\" string=\"true\">a.rs</｜DSML｜ parameter>\
             <｜DSML｜ parameter name=\"old_",
        );
        assert!(matches!(
            g3.check(id_name_then_dup),
            TmlGuardDecision::MaskSingleStep(_)
        ));
        // If rollback left `"old_string"` in `seen_keys` or corrupted `key_buf`, finishing
        // `string"` would either fail as duplicate or fail closed-schema matching!
        feed(
            &mut g3,
            "string\" string=\"true\">b</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
        );

        // Case 4: InParamAttr (`buf = " "`, `seen_keys = ["path"]`) -> compound token finishes
        // `"mode"`, closes invoke 1, opens exhausted invoke 2 (`"p"`), hits `<｜DSML｜` ->
        // MUST roll back across the invoke boundary to invoke 1's `InParamAttr { buf: " " }`
        // with `seen_keys = ["path"]` (NOT including `"mode"`).
        let mut g4 = DsmlParameterGuard::new(
            compiler.tok_env(),
            vocab_size,
            declared.clone(),
            closed.clone(),
            OutputStart::Content,
            &[],
            false,
        );
        feed(
            &mut g4,
            "<｜DSML｜tool_calls><｜DSML｜invoke name=\"edit\">\
             <｜DSML｜parameter name=\"path\" string=\"true\">a.rs</｜DSML｜parameter>\
             <｜DSML｜parameter ",
        );
        assert!(matches!(
            g4.check(id_attr_cross_invoke),
            TmlGuardDecision::MaskSingleStep(_)
        ));
        // Must still be in invoke 1 (`"mode"` was rolled back and is valid; `"path"` still seen).
        feed(
            &mut g4,
            "name=\"mode\" string=\"true\">v</｜DSML｜parameter>",
        );
        feed(&mut g4, "<｜DSML｜parameter name=\"");
        assert!(matches!(
            g4.check(u32::from(b'p')),
            TmlGuardDecision::MaskSingleStep(_)
        ));

        // Case 5: InParamBody (`depth = 2`) -> compound token closes nested param twice
        // (`2 -> 1 -> 0`) and immediately hits `<｜DSML｜` in exhausted `WaitTag` for `"r"` ->
        // MUST roll back `depth` to `2` (NOT `1` or `WaitTag`).
        let mut g5 = DsmlParameterGuard::new(
            compiler.tok_env(),
            vocab_size,
            declared.clone(),
            closed.clone(),
            OutputStart::Content,
            &[],
            false,
        );
        feed(
            &mut g5,
            "<｜DSML｜tool_calls><｜DSML｜invoke name=\"r\">\
             <｜DSML｜parameter name=\"path\" string=\"true\">outer<｜DSML｜parameter>inner",
        );
        assert!(matches!(
            g5.check(id_body_depth2),
            TmlGuardDecision::MaskSingleStep(_)
        ));
        // Still at depth=2: first `</｜DSML｜parameter>` drops depth 2 -> 1 (still in body!),
        // so literal `<｜DSML｜` text inside the body must be Allowed.
        feed(&mut g5, "</｜DSML｜parameter>still body<｜DSML｜");
        // Second `</｜DSML｜parameter>` drops depth 1 -> 0 into exhausted `WaitTag`:
        // `<｜DSML｜` now triggers `MaskSingleStep`.
        feed(&mut g5, "</｜DSML｜parameter><｜DSML");
        let last_bar = "｜".as_bytes();
        for &b in &last_bar[..last_bar.len() - 1] {
            assert_eq!(g5.check(u32::from(b)), TmlGuardDecision::Allow);
        }
        assert!(matches!(
            g5.check(u32::from(*last_bar.last().unwrap())),
            TmlGuardDecision::MaskSingleStep(_)
        ));
    }

    #[test]
    fn swar_find_json_escape_byte_matches_scalar_on_random_and_borrow_stress_u64_words() {
        let scalar = |bytes: &[u8]| -> Option<usize> {
            bytes
                .iter()
                .position(|&b| b < 0x20 || b == b'"' || b == b'\\')
        };

        // 1. 100,000 deterministic SplitMix64 random raw 8-byte words directly testing the
        //    SWAR borrow-propagation invariant on arbitrary byte combinations (including high
        //    bytes 0x80..=0xff).
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..100_000 {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let w = z ^ (z >> 31);
            let bytes = w.to_le_bytes();
            assert_eq!(
                find_json_escape_byte(&bytes),
                scalar(&bytes),
                "SWAR mismatch on word {w:#018x} ({bytes:02x?})"
            );
        }

        // 2. Targeted borrow-boundary triples placed at every 3-lane window across critical
        //    fill bytes (0x00, 0x20, 0x21, 0x7f, 0x80, 0xff).
        let edge_bytes: [u8; 13] = [
            0x00, 0x01, 0x1f, 0x20, 0x21, b'"', 0x23, 0x5b, b'\\', 0x5d, 0x7f, 0x80, 0xff,
        ];
        for fill in [0x20u8, 0x21, 0x7f, 0x80, 0xff] {
            for pos in 0..=5 {
                for &a in &edge_bytes {
                    for &b in &edge_bytes {
                        for &c in &edge_bytes {
                            let mut bytes = [fill; 8];
                            bytes[pos] = a;
                            bytes[pos + 1] = b;
                            bytes[pos + 2] = c;
                            assert_eq!(
                                find_json_escape_byte(&bytes),
                                scalar(&bytes),
                                "borrow-stress mismatch at pos={pos} fill={fill:#04x} bytes={bytes:02x?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn mask_builders_match_reference_across_multibyte_utf8_prefixes_and_multi_dsml_tokens() {
        // Vocabulary with all 256 single bytes, 2 registered DSML control tokens, and rich
        // 2-byte / multi-byte UTF-8 fragments completing 2-, 3-, and 4-byte UTF-8 scalars
        // (`é` = c3 a9, `東` = e6 9d b1, `｜` = ef bd 9c, `🚀` = f0 9f 9a 80).
        let mut words: Vec<Vec<u8>> = (0u8..=255).map(|b| vec![b]).collect();
        let mut special_think = vec![TokTrie::SPECIAL_TOKEN_MARKER];
        special_think.extend_from_slice(b"</think>");
        words.push(special_think); // 256
        let mut special_dsml_1 = vec![TokTrie::SPECIAL_TOKEN_MARKER];
        special_dsml_1.extend_from_slice("｜DSML｜".as_bytes());
        words.push(special_dsml_1); // 257
        let mut special_dsml_2 = vec![TokTrie::SPECIAL_TOKEN_MARKER];
        special_dsml_2.extend_from_slice("｜DSML｜".as_bytes());
        words.push(special_dsml_2); // 258

        let two_byte_and_frag_raw: &[&[u8]] = &[
            b"\xa9\"",                // completes 2-byte `é"`
            b"\xa9",                  // completes 2-byte `é`
            b"\x9d\xb1",              // 2-byte continuation completing 3-byte `東`
            b"\x9d\xb1\"",            // completes `東"`
            b"\x9d\xb1x",             // completes `東x`
            b"\xb1\"",                // 1-byte tail completing `[e6, 9d] -> 東"`
            b"\xb1",                  // 1-byte tail completing `[e6, 9d] -> 東`
            b"\x9f\x9a",              // 2-byte middle of 4-byte `🚀`
            b"\x9f\x9a\x80\"",        // 3-byte tail completing `[f0] -> 🚀"`
            b"\x9a\x80\"",            // 2-byte tail completing `[f0, 9f] -> 🚀"`
            b"\x80\"",                // 1-byte tail completing `[f0, 9f, 9a] -> 🚀"`
            b"\x80",                  // continuation byte
            b"\xbd\x9c",              // 2-byte tail completing `[ef] -> ｜`
            b"\xbd\x9cDSML\xef\xbd\x9c", // completes `<[ef] -> <｜DSML｜`
            b"\x9cDSML\xef\xbd\x9c",  // completes `<[ef, bd] -> <｜DSML｜`
            b"\xbd\x9c invoke>",      // completes `</[ef] -> </｜ invoke>`
            b"\xa9 name=\"path\"",    // completes 2-byte `é` + attr
            b"\x9d\xb1 name=\"\xc3\xa9\"", // completes `東` + attr `é`
            b"\x9a\x80 name=\"\xf0\x9f\x9a\x80\"", // completes `🚀` + attr `🚀`
            b" name=\"\xc3\xa9\"",
            b" name=\"\xe6\x9d\xb1\"",
            b" name=\"\xf0\x9f\x9a\x80\"",
            b"<\x1e",
            b"</\x1e invoke>",
            b"a\x1eb",
        ];
        for &raw in two_byte_and_frag_raw {
            words.push(raw.to_vec());
        }
        let vocab_size = words.len() + 13;
        let trie = TokTrie::from(&TokRxInfo::new(words.len() as u32, 256), &words);
        let tok_env: TokEnv = Arc::new(SyntheticTokEnv { trie });
        let trie_ref = tok_env.tok_trie();
        let trie_vocab = trie_ref.vocab_size().min(vocab_size);

        let token_bytes = |tid: u32| -> &[u8] {
            let raw = trie_ref.token(tid);
            if raw.first() == Some(&TokTrie::SPECIAL_TOKEN_MARKER) {
                &raw[1..]
            } else {
                raw
            }
        };
        let full_mask = || -> Vec<i32> {
            let mut m = vec![0i32; vocab_size.div_ceil(32)];
            for tid in 0..trie_vocab {
                m[tid / 32] |= 1i32 << (tid % 32);
            }
            m
        };
        let find_name_ref = |s: &str| -> Option<usize> {
            let bytes = s.as_bytes();
            let mut from = 0usize;
            while let Some(rel) = s[from..].find("name=\"") {
                let pos = from + rel;
                if pos == 0 || bytes[pos - 1].is_ascii_whitespace() {
                    return Some(pos + 6);
                }
                from = pos + 1;
            }
            None
        };
        let earliest_str_ref = |haystack: &str, tags: &[&str]| -> Option<(usize, usize)> {
            let mut best: Option<(usize, usize)> = None;
            for (idx, &needle) in tags.iter().enumerate() {
                if let Some(pos) = haystack.find(needle) {
                    match best {
                        Some((bpos, _)) if bpos <= pos => {}
                        _ => best = Some((pos, idx)),
                    }
                }
            }
            best
        };

        // Sweep all 1..=3-byte incomplete UTF-8 lead/prefix states plus invalid lead bytes.
        let pending_states: &[&[u8]] = &[
            &[],
            &[0xc3],             // 1-of-2 (`é`)
            &[0xe6],             // 1-of-3 (`東`)
            &[0xe6, 0x9d],       // 2-of-3 (`東`)
            &[0xef],             // 1-of-3 (`｜`)
            &[0xef, 0xbd],       // 2-of-3 (`｜`)
            &[0xf0],             // 1-of-4 (`🚀`)
            &[0xf0, 0x9f],       // 2-of-4 (`🚀`)
            &[0xf0, 0x9f, 0x9a], // 3-of-4 (`🚀`)
            &[0x80],             // stray continuation
            &[0xff],             // invalid lead
        ];
        let seen = vec!["é".to_owned(), "東".to_owned(), "🚀".to_owned(), "path".to_owned()];

        // 1. `build_param_name_mask` across every pending UTF-8 prefix state.
        for &pending in pending_states {
            for (key_buf, remaining) in [
                ("", &["path", "mode"][..]),
                ("", &[][..]),
                ("pa", &["path"][..]),
            ] {
                let actual = guard::test_build_param_name_mask(
                    &tok_env, vocab_size, key_buf, pending, &seen, remaining, 260,
                );
                // Direct reference scan
                let expected = if pending.is_empty() && !remaining.is_empty() {
                    let suffixes: Vec<&str> = remaining
                        .iter()
                        .filter_map(|k| k.strip_prefix(key_buf))
                        .collect();
                    let mut m = vec![0i32; vocab_size.div_ceil(32)];
                    let mut allowed = 0usize;
                    for tid in 0..trie_vocab {
                        if tid as u32 == 260 {
                            continue;
                        }
                        if let Ok(piece) = std::str::from_utf8(token_bytes(tid as u32))
                            && !piece.is_empty()
                        {
                            let ok = if let Some(q) = piece.find('"') {
                                suffixes.contains(&&piece[..q])
                            } else {
                                suffixes.iter().any(|s| !s.is_empty() && s.starts_with(piece))
                            };
                            if ok {
                                m[tid / 32] |= 1i32 << (tid % 32);
                                allowed += 1;
                            }
                        }
                    }
                    if allowed > 0 { Some(m) } else { None }
                } else {
                    None
                }
                .unwrap_or_else(|| {
                    let mut m = full_mask();
                    let mut scratch = Vec::new();
                    for tid in 0..trie_vocab {
                        let forbid = if tid as u32 == 260 {
                            true
                        } else {
                            let pb = token_bytes(tid as u32);
                            scratch.clear();
                            scratch.extend_from_slice(pending);
                            scratch.extend_from_slice(pb);
                            if let Ok(piece) = std::str::from_utf8(&scratch)
                                && let Some(q) = piece.find('"')
                            {
                                let before = &piece[..q];
                                (key_buf.is_empty() && before.is_empty())
                                    || seen.iter().any(|k| {
                                        k.len() == key_buf.len() + before.len()
                                            && k.starts_with(key_buf)
                                            && k[key_buf.len()..] == *before
                                    })
                            } else {
                                false
                            }
                        };
                        if forbid {
                            m[tid / 32] &= !(1i32 << (tid % 32));
                        }
                    }
                    m
                });
                let expected = expected.iter().any(|&w| w != 0).then_some(expected);
                assert_eq!(
                    actual, expected,
                    "param_name_mask mismatch key_buf={key_buf:?} pending={pending:02x?} rem={remaining:?}"
                );
            }
        }

        // 2. `build_attr_opening_mask` across every pending UTF-8 prefix state.
        for &pending in pending_states {
            for attr_buf in ["", " ", " name=\""] {
                for (is_closed, remaining) in [(true, &["path", "mode"][..]), (false, &[][..])] {
                    let actual = guard::test_build_attr_opening_mask(
                        &tok_env, vocab_size, attr_buf, pending, &seen, remaining, is_closed, 261,
                    );
                    let mut expected = full_mask();
                    let mut scratch = Vec::new();
                    let enforce = is_closed && !remaining.is_empty();
                    for tid in 0..trie_vocab {
                        let forbid = if tid as u32 == 261 {
                            true
                        } else {
                            scratch.clear();
                            scratch.extend_from_slice(attr_buf.as_bytes());
                            scratch.extend_from_slice(pending);
                            scratch.extend_from_slice(token_bytes(tid as u32));
                            if let Ok(combined) = std::str::from_utf8(&scratch)
                                && let Some(vs) = find_name_ref(combined)
                            {
                                let after = &combined[vs..];
                                if let Some(q) = after.find('"') {
                                    let key = &after[..q];
                                    key.is_empty()
                                        || seen.iter().any(|k| k == key)
                                        || (enforce && !remaining.contains(&key))
                                } else if enforce && !after.is_empty() {
                                    !remaining.iter().any(|r| r.starts_with(after))
                                } else {
                                    false
                                }
                            } else {
                                false
                            }
                        };
                        if forbid {
                            expected[tid / 32] &= !(1i32 << (tid % 32));
                        }
                    }
                    let expected = expected.iter().any(|&w| w != 0).then_some(expected);
                    assert_eq!(
                        actual, expected,
                        "attr_opening_mask mismatch attr={attr_buf:?} pending={pending:02x?} closed={is_closed}"
                    );
                }
            }
        }

        // 3. `build_exhausted_wait_tag_mask` across every pending UTF-8 prefix state AND
        //    `dsml_tokens` sizes 0 (plain), 1 (single-id fast path), and 3 (O(1) bitmap path).
        let dsml_sets: &[&[u32]] = &[&[], &[257], &[257, 258, 265]];
        let pre_tails: &[&[u8]] = &[b"", b"<", b"<\x1e", b"</\x1e invoke><\x1e", b"\xff<"];
        for &dsml_tokens in dsml_sets {
            let use_sentinel = !dsml_tokens.is_empty();
            for spaced in [true, false] {
                let tags = guard::test_delims_for_exhausted(spaced, use_sentinel);
                for &pre_tail in pre_tails {
                    for &pending in pending_states {
                        let actual = guard::test_build_exhausted_wait_tag_mask(
                            &tok_env,
                            vocab_size,
                            dsml_tokens,
                            spaced,
                            pre_tail,
                            pending,
                            257,
                        );
                        let mut expected = full_mask();
                        let mut scratch = Vec::new();
                        for tid in 0..trie_vocab {
                            let tid_u32 = tid as u32;
                            let forbid = if tid_u32 == 257 {
                                true
                            } else {
                                scratch.clear();
                                scratch.extend_from_slice(pre_tail);
                                if dsml_tokens.contains(&tid_u32) {
                                    scratch.push(0x1e);
                                } else {
                                    let pb = token_bytes(tid_u32);
                                    scratch.extend_from_slice(pending);
                                    if use_sentinel && pb.contains(&0x1e) {
                                        scratch.extend(
                                            pb.iter().map(|&b| if b == 0x1e { b' ' } else { b }),
                                        );
                                    } else {
                                        scratch.extend_from_slice(pb);
                                    }
                                }
                                let view = String::from_utf8_lossy(&scratch);
                                matches!(earliest_str_ref(&view, &tags), Some((_, 2)))
                            };
                            if forbid {
                                expected[tid / 32] &= !(1i32 << (tid % 32));
                            }
                        }
                        let expected = expected.iter().any(|&w| w != 0).then_some(expected);
                        assert_eq!(
                            actual, expected,
                            "exhausted_wait_tag_mask mismatch dsml={dsml_tokens:?} spaced={spaced} pre_tail={pre_tail:02x?} pending={pending:02x?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn check_and_earliest_tag_match_lossy_reference_with_invalid_utf8_adjacent_to_delimiters() {
        // 1. Direct lossy-vs-raw differential check on `earliest_tag_bytes` with invalid UTF-8
        //    bytes immediately preceding, interleaving, and following ASCII DSML delimiters.
        let earliest_lossy = |haystack: &[u8], tags: &[&str]| -> Option<(usize, String)> {
            let lossy = String::from_utf8_lossy(haystack);
            let mut best: Option<(usize, usize, &str)> = None;
            for (idx, &needle) in tags.iter().enumerate() {
                if let Some(pos) = lossy.find(needle) {
                    match best {
                        Some((bpos, _, _)) if bpos <= pos => {}
                        _ => best = Some((pos, idx, needle)),
                    }
                }
            }
            best.map(|(pos, idx, needle)| (idx, lossy[pos + needle.len()..].to_owned()))
        };

        let tag_sets: &[&[&str]] = &[
            &["</\x1e calls>", "<\x1e invoke"],
            &["</\x1e calls>", "</\x1e invoke>", "<\x1e parameter", "</\x1e parameter>"],
            &["</｜DSML｜ calls>", "<｜DSML｜ invoke"],
            &["</｜DSML｜ calls>", "</｜DSML｜ invoke>", "<｜DSML｜ parameter", "</｜DSML｜ parameter>"],
        ];
        let bad_seqs: &[&[u8]] = &[b"\x80", b"\xc0", b"\xe0", b"\xfe", b"\xff", b"\x80\xff\xc1"];
        for &tags in tag_sets {
            for &bad_pre in bad_seqs {
                for &bad_post in bad_seqs {
                    for &tag in tags {
                        let mut buf = Vec::new();
                        buf.extend_from_slice(bad_pre);
                        buf.extend_from_slice(tag.as_bytes());
                        buf.extend_from_slice(bad_post);
                        let raw_res = guard::earliest_tag_bytes(&buf, tags).map(|(pos, idx, needle)| {
                            (
                                idx,
                                String::from_utf8_lossy(&buf[pos + needle.len()..]).into_owned(),
                            )
                        });
                        assert_eq!(
                            raw_res,
                            earliest_lossy(&buf, tags),
                            "lossy-vs-raw delimiter drift on {buf:02x?}"
                        );
                    }
                    // Invalid byte immediately between `<` and the rest of the delimiter must
                    // prevent a false match in both raw and lossy views.
                    let mut broken = Vec::new();
                    broken.push(b'<');
                    broken.extend_from_slice(bad_pre);
                    broken.extend_from_slice(&tags[0].as_bytes()[1..]);
                    broken.extend_from_slice(bad_post);
                    let raw_res = guard::earliest_tag_bytes(&broken, tags)
                        .map(|(pos, idx, needle)| (idx, String::from_utf8_lossy(&broken[pos + needle.len()..]).into_owned()));
                    assert_eq!(raw_res, earliest_lossy(&broken, tags));
                }
            }
        }

        // 2. End-to-end `DsmlParameterGuard::check()` parity across sentinel and plain-text modes
        //    when invalid UTF-8 bytes sit directly adjacent to `<`, `/`, and `｜DSML｜` delimiters.
        let tok = crate::grammar::tests::byte_tokenizer_with(&["｜DSML｜"]);
        let vocab_size = 288usize;
        let dsml_tid = 258u32;
        let compiler =
            crate::grammar::GrammarCompiler::new(&tok, vocab_size, &[256, 257], &[]).unwrap();
        let (declared, closed) = declared_and_closed();

        for use_sentinel in [false, true] {
            let control_tokens: Vec<(u32, String)> = if use_sentinel {
                vec![(dsml_tid, "｜DSML｜".to_owned())]
            } else {
                Vec::new()
            };
            let mut g = DsmlParameterGuard::new(
                compiler.tok_env(),
                vocab_size,
                declared.clone(),
                closed.clone(),
                OutputStart::Content,
                &control_tokens,
                true,
            );
            let push_str = |g: &mut DsmlParameterGuard, s: &str| {
                let marker = "｜DSML｜";
                let mut rest = s;
                while let Some(pos) = rest.find(marker) {
                    for &b in rest[..pos].as_bytes() {
                        assert_eq!(g.check(u32::from(b)), TmlGuardDecision::Allow);
                    }
                    if use_sentinel {
                        assert_eq!(g.check(dsml_tid), TmlGuardDecision::Allow);
                    } else {
                        for &b in marker.as_bytes() {
                            assert_eq!(g.check(u32::from(b)), TmlGuardDecision::Allow);
                        }
                    }
                    rest = &rest[pos + marker.len()..];
                }
                for &b in rest.as_bytes() {
                    assert_eq!(g.check(u32::from(b)), TmlGuardDecision::Allow);
                }
            };
            let push_raw = |g: &mut DsmlParameterGuard, bytes: &[u8]| {
                for &b in bytes {
                    assert_eq!(g.check(u32::from(b)), TmlGuardDecision::Allow);
                }
            };

            // Invalid UTF-8 bytes immediately adjacent to calls/invoke/param open delimiters.
            push_raw(&mut g, &[0xff, 0x80]);
            push_str(&mut g, "<｜DSML｜ calls>");
            push_raw(&mut g, &[0xc0, 0xfe]);
            push_str(&mut g, "<｜DSML｜ invoke name=\"edit\">");
            push_raw(&mut g, &[0x80, 0xff]);
            push_str(&mut g, "<｜DSML｜ parameter name=\"path\" string=\"true\">a.rs");
            push_raw(&mut g, &[0xfe, 0x80]);
            push_str(&mut g, "</｜DSML｜ parameter>");
            push_raw(&mut g, &[0xff]);
            push_str(&mut g, "<｜DSML｜ parameter name=\"");

            // Duplicate/closed prefix `'p'` (`"path"` already seen) must be blocked cleanly after
            // invalid-UTF-8-adjacent tags and roll `key_buf` back to `""`.
            assert!(matches!(
                g.check(u32::from(b'p')),
                TmlGuardDecision::MaskSingleStep(_)
            ));

            // After rollback, finish a valid parameter (`"old_string"`) and close with invalid
            // UTF-8 adjacent to closing tags.
            push_str(&mut g, "old_string\" string=\"true\">ok");
            push_raw(&mut g, &[0x80, 0xc1]);
            push_str(&mut g, "</｜DSML｜ parameter>");
            push_raw(&mut g, &[0xff]);
            push_str(&mut g, "</｜DSML｜ invoke>");
            push_raw(&mut g, &[0xfe]);
            push_str(&mut g, "</｜DSML｜ calls>");
        }
    }

    #[test]
    fn transactional_guard_rollback_preserves_deep_nested_param_body_depth_three_and_four() {
        // Compact (`spaced = false`) compound token <= `TAIL_LIMIT` (64 B):
        // `</｜DSML｜invoke>` (19 B) + `<｜DSML｜invoke name="p">` (27 B) + `<｜DSML｜` (11 B) = 57 B.
        let compound_cross_invoke_exhausted =
            "</｜DSML｜invoke><｜DSML｜invoke name=\"p\"><｜DSML｜";
        // `depth = 2` -> `1` -> `0` -> exhausted `WaitTag` (55 B <= 64 B).
        let compound_close_two_exhausted = "</｜DSML｜parameter></｜DSML｜parameter><｜DSML｜";

        let extra = [
            compound_cross_invoke_exhausted,
            compound_close_two_exhausted,
        ];
        let id_cross_invoke = 258u32;
        let id_close_two = 259u32;

        let tok = crate::grammar::tests::byte_tokenizer_with(&extra);
        let vocab_size = 288usize;
        let compiler =
            crate::grammar::GrammarCompiler::new(&tok, vocab_size, &[256, 257], &[]).unwrap();
        let (mut declared, mut closed) = declared_and_closed();
        declared.insert("p".to_owned(), Vec::new());
        declared.insert("r".to_owned(), vec!["path".to_owned()]);
        closed.insert("p".to_owned());
        closed.insert("r".to_owned());

        let feed = |g: &mut DsmlParameterGuard, s: &str| {
            for &b in s.as_bytes() {
                assert_eq!(
                    g.check(u32::from(b)),
                    TmlGuardDecision::Allow,
                    "unexpected block in {s:?}"
                );
            }
        };

        // 1. Nest to `depth = 3`, trigger cross-invoke `MaskSingleStep`, and verify `depth = 3`
        //    is restored verbatim (first two closes remain inside `InParamBody`; only the third
        //    close transitions to exhausted `WaitTag`).
        let mut g3 = DsmlParameterGuard::new(
            compiler.tok_env(),
            vocab_size,
            declared.clone(),
            closed.clone(),
            OutputStart::Content,
            &[],
            false,
        );
        feed(
            &mut g3,
            "<｜DSML｜tool_calls><｜DSML｜invoke name=\"r\">\
             <｜DSML｜parameter name=\"path\" string=\"true\">d1\
             <｜DSML｜parameter>d2\
             <｜DSML｜parameter>d3",
        );
        assert!(matches!(
            g3.check(id_cross_invoke),
            TmlGuardDecision::MaskSingleStep(_)
        ));
        // Close 1 (3 -> 2) and close 2 (2 -> 1): both stay inside body so `<｜DSML｜` is Allowed.
        feed(&mut g3, "</｜DSML｜parameter>at_d2<｜DSML｜");
        feed(&mut g3, "</｜DSML｜parameter>at_d1<｜DSML｜");
        // Close 3 (1 -> 0): enters exhausted `WaitTag`, so `<｜DSML｜` now triggers `MaskSingleStep`.
        feed(&mut g3, "</｜DSML｜parameter><｜DSML");
        let last_bar = "｜".as_bytes();
        for &b in &last_bar[..last_bar.len() - 1] {
            assert_eq!(g3.check(u32::from(b)), TmlGuardDecision::Allow);
        }
        assert!(matches!(
            g3.check(u32::from(*last_bar.last().unwrap())),
            TmlGuardDecision::MaskSingleStep(_)
        ));

        // 2. Nest to `depth = 4`, roll back cross-invoke `MaskSingleStep` at `depth = 4`, step
        //    down to `depth = 2`, roll back `id_close_two` (`2 -> 1 -> 0 -> MaskSingleStep`),
        //    and verify the remaining 2 closes are still required before exhausted `WaitTag`.
        let mut g4 = DsmlParameterGuard::new(
            compiler.tok_env(),
            vocab_size,
            declared,
            closed,
            OutputStart::Content,
            &[],
            false,
        );
        feed(
            &mut g4,
            "<｜DSML｜tool_calls><｜DSML｜invoke name=\"r\">\
             <｜DSML｜parameter name=\"path\" string=\"true\">d1\
             <｜DSML｜parameter>d2\
             <｜DSML｜parameter>d3\
             <｜DSML｜parameter>d4",
        );
        assert!(matches!(
            g4.check(id_cross_invoke),
            TmlGuardDecision::MaskSingleStep(_)
        ));
        // Still at depth=4: close twice (4 -> 3 -> 2).
        feed(&mut g4, "</｜DSML｜parameter>at_d3<｜DSML｜");
        feed(&mut g4, "</｜DSML｜parameter>at_d2<｜DSML｜");
        // At depth=2: compound close-two + `<｜DSML｜` triggers `MaskSingleStep` and rolls back to 2.
        assert!(matches!(
            g4.check(id_close_two),
            TmlGuardDecision::MaskSingleStep(_)
        ));
        feed(&mut g4, "</｜DSML｜parameter>still_d1<｜DSML｜");
        feed(&mut g4, "</｜DSML｜parameter><｜DSML");
        for &b in &last_bar[..last_bar.len() - 1] {
            assert_eq!(g4.check(u32::from(b)), TmlGuardDecision::Allow);
        }
        assert!(matches!(
            g4.check(u32::from(*last_bar.last().unwrap())),
            TmlGuardDecision::MaskSingleStep(_)
        ));
    }
}
