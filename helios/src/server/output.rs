/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native token decoding and protocol-neutral output, with a Chat formatter.

use crate::{
    Result,
    frontend::{Frontend, IncrementalDecoder},
    output::{Event, Input, ModelOutput, Termination},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

/// OpenAI Chat Completions enforces a 40-character maximum on `tool_calls[].id`,
/// the strictest limit among Chat Completions (40), Responses (64), and
/// Anthropic Messages (64).
const MAX_SYNTHESIZED_TOOL_CALL_ID_LEN: usize = 40;
const SYNTHESIZED_TOOL_CALL_ID_LEN: usize = 37;
const _: () = assert!(SYNTHESIZED_TOOL_CALL_ID_LEN <= MAX_SYNTHESIZED_TOOL_CALL_ID_LEN);

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

/// Derives a deterministic, fixed-length ASCII tool-call identifier (`call_`
/// followed by 32 lowercase hexadecimal digits) from a scope identifier and
/// call index.
///
/// The length-delimited SHA-256 input makes the `(scope_id, index)` encoding
/// injective and bounds the identifier at 37 characters regardless of request
/// counter magnitude or call index.
fn synthesize_tool_call_id(scope_id: &str, index: usize) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"flare-tool-call-id-v1\0");
    hasher.update((scope_id.len() as u64).to_le_bytes());
    hasher.update(scope_id.as_bytes());
    hasher.update((index as u64).to_le_bytes());
    let digest = hasher.finalize();

    let mut buf = [0u8; SYNTHESIZED_TOOL_CALL_ID_LEN];
    buf[..5].copy_from_slice(b"call_");
    for (i, &byte) in digest[..16].iter().enumerate() {
        buf[5 + i * 2] = HEX_LOWER[(byte >> 4) as usize];
        buf[5 + i * 2 + 1] = HEX_LOWER[(byte & 0x0f) as usize];
    }
    let id = std::str::from_utf8(&buf)
        .expect("ASCII hexadecimal tool call ID")
        .to_owned();
    debug_assert_eq!(id.len(), SYNTHESIZED_TOOL_CALL_ID_LEN);
    debug_assert!(id.len() <= MAX_SYNTHESIZED_TOOL_CALL_ID_LEN);
    id
}

#[derive(Debug)]
enum JsonObjectError {
    InvalidJson(serde_json::Error),
    NotObject,
}

/// Validates any JSON value through `serde_json`'s full scalar, string-escape,
/// number-range, and recursion-depth checks without materializing a DOM tree.
struct ValidJsonValue;

impl<'de> serde::Deserialize<'de> for ValidJsonValue {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct ValueVisitor;

        impl<'de> serde::de::Visitor<'de> for ValueVisitor {
            type Value = ValidJsonValue;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("any valid JSON value")
            }

            fn visit_bool<E>(self, _v: bool) -> std::result::Result<Self::Value, E> {
                Ok(ValidJsonValue)
            }
            fn visit_i64<E>(self, _v: i64) -> std::result::Result<Self::Value, E> {
                Ok(ValidJsonValue)
            }
            fn visit_u64<E>(self, _v: u64) -> std::result::Result<Self::Value, E> {
                Ok(ValidJsonValue)
            }
            fn visit_f64<E>(self, _v: f64) -> std::result::Result<Self::Value, E> {
                Ok(ValidJsonValue)
            }
            fn visit_str<E>(self, _v: &str) -> std::result::Result<Self::Value, E> {
                Ok(ValidJsonValue)
            }
            fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
                Ok(ValidJsonValue)
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                while seq.next_element::<ValidJsonValue>()?.is_some() {}
                Ok(ValidJsonValue)
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                while map.next_entry::<ValidJsonKey, ValidJsonValue>()?.is_some() {}
                Ok(ValidJsonValue)
            }
        }

        deserializer.deserialize_any(ValueVisitor)
    }
}

struct ValidJsonKey;

impl<'de> serde::Deserialize<'de> for ValidJsonKey {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct KeyVisitor;

        impl<'de> serde::de::Visitor<'de> for KeyVisitor {
            type Value = ValidJsonKey;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a string key")
            }

            fn visit_str<E>(self, _v: &str) -> std::result::Result<Self::Value, E> {
                Ok(ValidJsonKey)
            }
        }

        deserializer.deserialize_str(KeyVisitor)
    }
}

/// Validates that `input` is a single complete JSON document whose top-level
/// value is an object, preserving `serde_json::from_str::<Value>` syntax-vs-type
/// error precedence without allocating DOM nodes.
fn validate_json_object(input: &str) -> std::result::Result<(), JsonObjectError> {
    enum TopKind {
        Object,
        NonObject,
    }

    struct TopVisitor;

    impl<'de> serde::de::Visitor<'de> for TopVisitor {
        type Value = TopKind;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("any valid JSON value")
        }

        fn visit_bool<E>(self, _v: bool) -> std::result::Result<Self::Value, E> {
            Ok(TopKind::NonObject)
        }
        fn visit_i64<E>(self, _v: i64) -> std::result::Result<Self::Value, E> {
            Ok(TopKind::NonObject)
        }
        fn visit_u64<E>(self, _v: u64) -> std::result::Result<Self::Value, E> {
            Ok(TopKind::NonObject)
        }
        fn visit_f64<E>(self, _v: f64) -> std::result::Result<Self::Value, E> {
            Ok(TopKind::NonObject)
        }
        fn visit_str<E>(self, _v: &str) -> std::result::Result<Self::Value, E> {
            Ok(TopKind::NonObject)
        }
        fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
            Ok(TopKind::NonObject)
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            while seq.next_element::<ValidJsonValue>()?.is_some() {}
            Ok(TopKind::NonObject)
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            while map.next_entry::<ValidJsonKey, ValidJsonValue>()?.is_some() {}
            Ok(TopKind::Object)
        }
    }

    let mut deserializer = serde_json::Deserializer::from_str(input);
    let kind = serde::Deserializer::deserialize_any(&mut deserializer, TopVisitor)
        .map_err(JsonObjectError::InvalidJson)?;
    deserializer.end().map_err(JsonObjectError::InvalidJson)?;
    match kind {
        TopKind::Object => Ok(()),
        TopKind::NonObject => Err(JsonObjectError::NotObject),
    }
}

struct Call {
    id: String,
    name: String,
    arguments: String,
    ended: bool,
}

pub(crate) struct Accumulator {
    id: String,
    content: String,
    reasoning: String,
    calls: Vec<Call>,
}
impl Accumulator {
    pub(crate) fn new(id: String) -> Self {
        Self {
            id,
            content: String::new(),
            reasoning: String::new(),
            calls: Vec::new(),
        }
    }
    pub(crate) fn has_tools(&self) -> bool {
        !self.calls.is_empty()
    }
    pub(crate) fn ensure_no_open_tool(&self) -> Result<()> {
        if self.calls.last().is_some_and(|call| !call.ended) {
            return Err("incomplete emitted tool call".into());
        }
        Ok(())
    }
    pub(crate) fn push_content(&mut self, text: &str) -> Result<()> {
        if !text.is_empty() {
            self.ensure_no_open_tool()?;
            self.content.push_str(text);
        }
        Ok(())
    }
    pub(crate) fn push_reasoning(&mut self, text: &str) -> Result<()> {
        if !text.is_empty() {
            self.ensure_no_open_tool()?;
            self.reasoning.push_str(text);
        }
        Ok(())
    }
    pub(crate) fn record_tool_begin(
        &mut self,
        index: usize,
        name: &str,
        id: Option<&str>,
    ) -> Result<String> {
        if index != self.calls.len() || name.is_empty() {
            return Err(
                "tool call must begin once with a sequential index and nonempty name".into(),
            );
        }
        let id = id
            .map(str::to_owned)
            .unwrap_or_else(|| synthesize_tool_call_id(&self.id, index));
        if id.is_empty() || self.calls.iter().any(|call| call.id == id) {
            return Err("tool call IDs must be nonempty and unique".into());
        }
        self.ensure_no_open_tool()?;
        self.calls.push(Call {
            id: id.clone(),
            name: name.to_owned(),
            arguments: String::new(),
            ended: false,
        });
        Ok(id)
    }
    pub(crate) fn push_tool_arguments(&mut self, index: usize, text: &str) -> Result<()> {
        let call = self
            .calls
            .get_mut(index)
            .filter(|call| !call.ended)
            .ok_or("tool arguments require an open call")?;
        if call.arguments.len().saturating_add(text.len()) > 8 * 1024 * 1024 {
            return Err("tool arguments exceed the 8 MiB response bound".into());
        }
        call.arguments.push_str(text);
        Ok(())
    }
    pub(crate) fn record_tool_end(&mut self, index: usize) -> Result<()> {
        let call = self
            .calls
            .get_mut(index)
            .filter(|call| !call.ended)
            .ok_or("tool end requires an open call")?;
        validate_json_object(&call.arguments).map_err(|error| -> crate::Error {
            match error {
                JsonObjectError::InvalidJson(error) => {
                    crate::ExecutionError::State(crate::Failure::caused_by(
                        format!("tool arguments are not valid JSON: {error}"),
                        error,
                    ))
                    .into()
                }
                JsonObjectError::NotObject => "tool arguments must encode a JSON object".into(),
            }
        })?;
        call.ended = true;
        Ok(())
    }
    pub(crate) fn apply(&mut self, events: Vec<Event>) -> Result<Vec<Value>> {
        let mut deltas: Vec<Value> = Vec::new();
        for event in events {
            match event {
                Event::TokenLogprobs(_) | Event::ContentLogprobs(_) => {}
                Event::Content(text) => {
                    if !text.is_empty() {
                        self.push_content(&text)?;
                        deltas.push(json!({"content":text}));
                    }
                }
                Event::Reasoning(text) => {
                    if !text.is_empty() {
                        self.push_reasoning(&text)?;
                        deltas.push(json!({"reasoning_content":text}));
                    }
                }
                Event::ToolBegin { index, name, id } => {
                    let id = self.record_tool_begin(index, &name, id.as_deref())?;
                    deltas.push(json!({"tool_calls":[{"index":index,"id":id,"type":"function","function":{"name":name,"arguments":""}}]}));
                }
                Event::ToolArguments { index, text } => {
                    self.push_tool_arguments(index, &text)?;
                    if let Some(previous) = deltas
                        .last_mut()
                        .and_then(|v| v.get_mut("tool_calls"))
                        .and_then(Value::as_array_mut)
                        .and_then(|calls| (calls.len() == 1).then(|| &mut calls[0]))
                        .filter(|call| call["index"].as_u64() == Some(index as u64))
                    {
                        if let Some(Value::String(args)) = previous
                            .get_mut("function")
                            .and_then(|f| f.get_mut("arguments"))
                        {
                            args.push_str(&text);
                        } else {
                            previous["function"]["arguments"] = Value::String(text);
                        }
                    } else {
                        deltas.push(
                            json!({"tool_calls":[{"index":index,"function":{"arguments":text}}]}),
                        );
                    }
                }
                Event::ToolEnd { index } => {
                    self.record_tool_end(index)?;
                }
            }
        }
        Ok(deltas)
    }
    pub(crate) fn finish(&self) -> Result<()> {
        if self.calls.iter().any(|call| !call.ended) {
            return Err("incomplete emitted tool call".into());
        }
        Ok(())
    }
    /// Forget the last call when it was announced but never completed.
    pub(crate) fn discard_unfinished_call(&mut self) {
        if self.calls.last().is_some_and(|call| !call.ended) {
            self.calls.pop();
        }
    }
    pub(crate) fn message(&self) -> Value {
        let mut message = json!({"role":"assistant","content":if self.content.is_empty(){Value::Null}else{Value::String(self.content.clone())}});
        if !self.reasoning.is_empty() {
            message["reasoning_content"] = Value::String(self.reasoning.clone());
        }
        if !self.calls.is_empty() {
            message["tool_calls"] = Value::Array(self.calls.iter().map(|call| json!({"id":call.id,"type":"function","function":{"name":call.name,"arguments":call.arguments}})).collect());
        }
        message
    }
}

#[inline]
fn extend_events(dst: &mut Vec<Event>, src: Vec<Event>) {
    if dst.is_empty() {
        *dst = src;
    } else if !src.is_empty() {
        dst.extend(src);
    }
}

pub(super) struct Decoder<'a, P: ModelOutput> {
    decoder: IncrementalDecoder<'a>,
    tracking: Option<super::token_spans::TokenSpans<'a>>,
    attribute_content: bool,
    next_entries: Vec<super::token_spans::ReturnedLogprob>,
    pending_entries: Vec<super::token_spans::ReturnedLogprob>,
    text_bytes: usize,
    reasoning_tokens: u32,
    unattributed_tokens: u32,

    parser: Option<P>,
    eos: &'a [u32],
    finished: bool,
    worker_decoded: bool,
    local_decoded: bool,
}
impl Decoder<'_, crate::output::OutputPipeline> {
    pub fn reasoning_open(&self) -> bool {
        self.parser
            .as_ref()
            .is_some_and(|parser| parser.reasoning_open())
    }
}

impl<'a, P: ModelOutput> Decoder<'a, P> {
    pub fn new(frontend: &'a Frontend, eos: &'a [u32], config: Option<P::Config>) -> Self {
        Self {
            decoder: frontend.incremental_decoder(false),
            tracking: None,
            attribute_content: false,
            next_entries: vec![],
            pending_entries: vec![],
            text_bytes: 0,
            reasoning_tokens: 0,
            unattributed_tokens: 0,
            parser: config.map(P::new),
            eos,
            finished: false,
            worker_decoded: false,
            local_decoded: false,
        }
    }
    pub fn track_logprobs(&mut self, frontend: &'a Frontend, attribute_content: bool) {
        self.attribute_content = attribute_content;
        self.tracking = Some(super::token_spans::TokenSpans::new(frontend));
    }
    fn entries(&mut self, entries: impl IntoIterator<Item = super::token_spans::ReturnedLogprob>) {
        for entry in entries {
            // Both `Event::TokenLogprobs` and `Event::ContentLogprobs` carry owned
            // `ReturnedLogprob` values, so content-attributed decoding retains a copy
            // until the event boundary shares ownership.
            if self.attribute_content && !entry.silent {
                self.pending_entries.push(entry.clone());
            }
            self.next_entries.push(entry);
        }
    }
    pub fn push_logprob(&mut self, value: crate::execution::TokenLogprobs) -> Result<Vec<Event>> {
        if self.finished || self.worker_decoded {
            return Err("invalid token decoding state".into());
        }
        self.local_decoded = true;
        let token = value.token;
        let is_end_of_turn = self.eos.contains(&token);
        let mut events = self.parse(Input::Token(token))?;
        let tracking = self
            .tracking
            .as_mut()
            .ok_or("logprob decoder was not initialized")?;
        if is_end_of_turn {
            if let Some(span) = tracking.silent(token, Some(value)) {
                self.entries(span.tokens.into_iter().filter_map(|t| t.logprob));
                extend_events(&mut events, self.parse_owned_text(String::new())?);
            }
        } else if let Some(span) = tracking.push(token, Some(value))? {
            self.entries(span.tokens.into_iter().filter_map(|t| t.logprob));
            extend_events(&mut events, self.parse_owned_text(span.text)?);
        }
        self.attribute(u32::from(!is_end_of_turn), &events);
        Ok(events)
    }
    pub fn push(&mut self, token: u32) -> Result<Vec<Event>> {
        if self.finished {
            return Err("output presentation is finished".into());
        }
        if self.worker_decoded {
            return Err("cannot mix worker-decoded protocol pieces with token decoding".into());
        }
        self.local_decoded = true;
        let is_end_of_turn = self.eos.contains(&token);
        let mut events = self.parse(Input::Token(token))?;
        if !is_end_of_turn {
            if let Some(tracking) = &mut self.tracking {
                if let Some(span) = tracking.push(token, None)? {
                    self.entries(span.tokens.into_iter().filter_map(|token| token.logprob));
                    extend_events(&mut events, self.parse_owned_text(span.text)?);
                }
            } else if let Some(text) = self.decoder.push(&[token])? {
                extend_events(&mut events, self.parse_owned_text(text)?);
            }
        }
        // The end-of-turn token publishes nothing in any region, so it stays
        // out of the pool that a withheld span later joins.
        self.attribute(u32::from(!is_end_of_turn), &events);
        Ok(events)
    }
    pub fn push_protocol(&mut self, pieces: Vec<crate::output::Piece>) -> Result<Vec<Event>> {
        if self.finished {
            return Err("output presentation is finished".into());
        }
        if self.local_decoded {
            return Err("cannot mix token decoding with worker-decoded protocol pieces".into());
        }
        self.worker_decoded = true;
        let mut events = Vec::new();
        for piece in pieces {
            match piece {
                crate::output::Piece::Logprob(entry) => self.entries([entry]),
                crate::output::Piece::Token(token) => {
                    let parsed = self.parse(Input::Token(token))?;
                    self.attribute(1, &parsed);
                    extend_events(&mut events, parsed);
                }
                crate::output::Piece::Text(text) => {
                    let parsed = self.parse_owned_text(text)?;
                    self.attribute(0, &parsed);
                    extend_events(&mut events, parsed);
                }
            }
        }
        Ok(events)
    }
    /// Credit generated tokens to the region whose spans the pipeline published.
    ///
    /// A token's decoded text can stay in a parser buffer while the parser is
    /// still ruling out a delimiter, so a token that published nothing joins the
    /// region of the next published span. A span that carries both regions
    /// credits reasoning, which is the region it opens. Tokens that never
    /// publish, such as the end-of-turn token, stay uncredited, and a span
    /// published only from `finish()` credits the pool the same way. Worker-decoded
    /// pieces are credited one piece at a time, so a batch that closes reasoning
    /// and opens content credits only the pieces whose spans published
    /// reasoning.
    fn attribute(&mut self, tokens: u32, events: &[Event]) {
        self.unattributed_tokens += tokens;
        let mut reasoning = false;
        let mut content = false;
        for event in events {
            match event {
                Event::Reasoning(text) if !text.is_empty() => reasoning = true,
                Event::Content(text) if !text.is_empty() => content = true,
                _ => {}
            }
        }
        if reasoning {
            self.reasoning_tokens += self.unattributed_tokens;
            self.unattributed_tokens = 0;
        } else if content {
            self.unattributed_tokens = 0;
        }
    }
    /// Generated tokens the pipeline published as reasoning content.
    pub fn reasoning_tokens(&self) -> u32 {
        self.reasoning_tokens
    }
    pub fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
        if self.finished {
            return Err("output presentation is finished".into());
        }
        if matches!(cause, Termination::Cancelled | Termination::ExecutionError) {
            self.abort(cause);
            return Ok(vec![]);
        }
        let final_text = if let Some(tracking) = &mut self.tracking {
            if self.worker_decoded {
                Ok(vec![])
            } else {
                let span = tracking.finish()?;
                self.entries(span.tokens.into_iter().filter_map(|t| t.logprob));
                self.parse_owned_text(span.text)
            }
        } else if self.worker_decoded {
            Ok(vec![])
        } else {
            self.decoder
                .finish()
                .and_then(|text| self.parse_owned_text(text))
        };
        let mut events = match final_text {
            Ok(events) => events,
            Err(error) => {
                self.abort(Termination::ExecutionError);
                return Err(error);
            }
        };
        self.finished = true;
        if let Some(parser) = &mut self.parser {
            let final_events = parser.finish(cause)?;
            let spans = if self.attribute_content {
                parser.content_spans()
            } else {
                vec![]
            };
            let consumed = parser.consumed_bytes();
            extend_events(&mut events, self.decorate(final_events, spans, consumed));
        }
        // A parser may withhold a span until termination and publish it from
        // finish(), including the flush of the incremental decoder. Credit the
        // pool to the region those final events opened, exactly as an
        // in-stream span would; the end-of-turn token is already outside it.
        self.attribute(0, &events);
        Ok(events)
    }
    pub fn abort(&mut self, cause: Termination) {
        debug_assert!(matches!(
            cause,
            Termination::Cancelled | Termination::ExecutionError
        ));
        if !self.finished {
            self.finished = true;
            // Failed or dropped responses cannot publish additional output.
            if let Some(parser) = &mut self.parser {
                let _ = parser.finish(cause);
            }
        }
    }
    fn parse(&mut self, input: Input<'_>) -> Result<Vec<Event>> {
        if self.tracking.is_none() {
            return if let Some(parser) = &mut self.parser {
                parser.push(input)
            } else {
                Ok(match input {
                    Input::Text(text) if !text.is_empty() => vec![Event::Content(text.into())],
                    _ => vec![],
                })
            };
        }
        if self.parser.is_some() {
            if let Input::Text(text) = input {
                self.text_bytes += text.len();
            }
            let parser = self.parser.as_mut().expect("checked parser.is_some()");
            let events = parser.push(input)?;
            let spans = if self.attribute_content {
                parser.content_spans()
            } else {
                vec![]
            };
            let consumed = parser.consumed_bytes();
            return Ok(self.decorate(events, spans, consumed));
        }
        let (text_len, events) = match input {
            Input::Text(text) if !text.is_empty() => (text.len(), vec![Event::Content(text.into())]),
            Input::Text(text) => (text.len(), vec![]),
            Input::Token(_) => (0, vec![]),
        };
        Ok(self.finish_no_parser_text(text_len, events))
    }
    /// Text-specialized counterpart of `parse` that transfers ownership of `text` directly
    /// into `Event::Content` when no structured parser is configured.
    fn parse_owned_text(&mut self, text: String) -> Result<Vec<Event>> {
        if self.parser.is_some() {
            return self.parse(Input::Text(&text));
        }
        let text_len = text.len();
        let events = if text.is_empty() {
            vec![]
        } else {
            vec![Event::Content(text)]
        };
        if self.tracking.is_none() {
            return Ok(events);
        }
        Ok(self.finish_no_parser_text(text_len, events))
    }
    /// Shared no-parser tail for `parse` and `parse_owned_text`: advances `text_bytes` and
    /// decorates `events` with a zero-allocation optional content span.
    fn finish_no_parser_text(&mut self, text_len: usize, events: Vec<Event>) -> Vec<Event> {
        let start = self.text_bytes;
        self.text_bytes += text_len;
        let span = (self.attribute_content && !events.is_empty())
            .then(|| Some(start..self.text_bytes));
        self.decorate(events, span, self.text_bytes)
    }
    fn decorate(
        &mut self,
        events: Vec<Event>,
        spans: impl IntoIterator<Item = Option<std::ops::Range<usize>>>,
        consumed: usize,
    ) -> Vec<Event> {
        if self.tracking.is_none() {
            return events;
        }
        if self.next_entries.is_empty() && (!self.attribute_content || events.is_empty()) {
            if !self.pending_entries.is_empty() {
                self.pending_entries.retain(|entry| entry.start >= consumed);
            }
            return events;
        }
        let content_events = if self.attribute_content {
            events
                .iter()
                .filter(|event| matches!(event, Event::Content(_)))
                .count()
        } else {
            0
        };
        let mut result = Vec::with_capacity(
            events.len() + usize::from(!self.next_entries.is_empty()) + content_events,
        );
        if !self.next_entries.is_empty() {
            result.push(Event::TokenLogprobs(std::mem::take(&mut self.next_entries)));
        }
        let mut spans = spans.into_iter();
        for event in events {
            if self.attribute_content && matches!(event, Event::Content(_)) {
                let range = spans.next().flatten();
                let entries = if let Some(r) = range {
                    if self.pending_entries.is_empty() {
                        Vec::new()
                    } else if self.pending_entries.iter().all(|e| r.contains(&e.start)) {
                        std::mem::take(&mut self.pending_entries)
                    } else {
                        let prev = std::mem::take(&mut self.pending_entries);
                        let mut matched = Vec::with_capacity(prev.len());
                        for entry in prev {
                            if r.contains(&entry.start) {
                                matched.push(entry);
                            } else {
                                self.pending_entries.push(entry);
                            }
                        }
                        matched
                    }
                } else {
                    Vec::new()
                };
                result.push(Event::ContentLogprobs(entries));
            }
            result.push(event);
        }
        if !self.pending_entries.is_empty() {
            self.pending_entries.retain(|entry| entry.start >= consumed);
        }
        result
    }

}

impl<P: ModelOutput> Drop for Decoder<'_, P> {
    fn drop(&mut self) {
        self.abort(Termination::Cancelled);
    }
}

/// Whether a termination cause drops a tool call that was announced but never
/// completed, instead of reporting it as an incomplete call.
pub(crate) fn drops_unfinished_call(cause: Termination) -> bool {
    cause != Termination::Eos
}

#[cfg(test)]
struct Presentation<'a, P: ModelOutput> {
    decoder: Decoder<'a, P>,
    output: Accumulator,
}
#[cfg(test)]
impl<'a, P: ModelOutput> Presentation<'a, P> {
    fn new(frontend: &'a Frontend, eos: &'a [u32], config: P::Config, id: String) -> Self {
        Self {
            decoder: Decoder::new(frontend, eos, Some(config)),
            output: Accumulator::new(id),
        }
    }
    fn push(&mut self, token: u32) -> Result<Vec<Value>> {
        self.output.apply(self.decoder.push(token)?)
    }
    fn push_protocol(&mut self, pieces: Vec<crate::output::Piece>) -> Result<Vec<Value>> {
        self.output.apply(self.decoder.push_protocol(pieces)?)
    }
    fn finish(&mut self, cause: Termination) -> Result<Vec<Value>> {
        let deltas = self.output.apply(self.decoder.finish(cause)?)?;
        if drops_unfinished_call(cause) {
            self.output.discard_unfinished_call();
        }
        self.output.finish()?;
        Ok(deltas)
    }
    fn abort(&mut self, cause: Termination) {
        self.decoder.abort(cause)
    }
    fn message(&self) -> Value {
        self.output.message()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{
        frontend::{Asset, FrontendAssets},
        output::chatml::{ChatMlOutput, OutputConfig},
        output::{Progress, ReasoningParser, ToolCallParser},
    };
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    pub(crate) fn frontend(pieces: &[&str]) -> Frontend {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "flare-output-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        let vocab: tokenizers::models::bpe::Vocab = pieces
            .iter()
            .enumerate()
            .map(|(i, s)| ((*s).to_owned(), i as u32))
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

    fn reconstruct(deltas: &[Value]) -> Value {
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut calls: Vec<Value> = vec![];
        for delta in deltas {
            if let Some(text) = delta["content"].as_str() {
                content.push_str(text);
            }
            if let Some(text) = delta["reasoning_content"].as_str() {
                reasoning.push_str(text);
            }
            for call in delta["tool_calls"].as_array().into_iter().flatten() {
                let index = call["index"].as_u64().unwrap() as usize;
                if index == calls.len() {
                    calls.push(json!({"id":call["id"],"type":call["type"],"function":{"name":call["function"]["name"],"arguments":""}}));
                }
                if let Some(args) = call["function"]["arguments"].as_str() {
                    let prior = calls[index]["function"]["arguments"]
                        .as_str()
                        .unwrap()
                        .to_owned();
                    calls[index]["function"]["arguments"] = json!(prior + args);
                }
            }
        }
        let mut result = json!({"role":"assistant","content":if content.is_empty(){Value::Null}else{json!(content)}});
        if !reasoning.is_empty() {
            result["reasoning_content"] = json!(reasoning);
        }
        if !calls.is_empty() {
            result["tool_calls"] = json!(calls);
        }
        result
    }

    #[test]
    fn content_header_streams_reconstruct_the_collected_message() {
        use crate::model::contract::{ReasoningParser, ReasoningParserKind, ToolParser, ToolParserKind};
        use crate::output::{OutputPipeline, tagged::OutputStart};
        let pieces = ["<|content_thinking|>", "Plan 世界", "<|end_message|>",
            "<|message_model|>", "lookup", "<|content_invoke_tool_json|>",
            r#"{"name":"lookup","args":{"q":"café","n":1}}"#,
            r#"{"name":"lookup","args":{"q":"世界","n":2}}"#,
            "<|content_text|>", "Answer & café"];
        let frontend = frontend(&pieces);
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.tools = Some(ToolParser { kind: ToolParserKind::TmlJson,
            wrapping_newlines: 0, tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
        });
        syntax.reasoning = Some(ReasoningParser { kind: ReasoningParserKind::ContentHeaders,
            open: pieces[0].into(), close: pieces[2].into(), wrapping_newlines: 0, terminal_markers: vec![] });
        let config = crate::output::OutputConfig { syntax,
            control_tokens: [0,2,3,5,8].map(|id| (id, pieces[id as usize].into())).to_vec(),
            content: OutputConfig { start: OutputStart::RecipientHeader, structured: false,
                tools: vec![json!({"function":{"name":"lookup"}})] },
        };
        let mut streamed = Presentation::<OutputPipeline>::new(&frontend, &[99], config.clone(), "tml".into());
        let mut collected = Presentation::<OutputPipeline>::new(&frontend, &[99], config, "tml".into());
        let mut deltas = vec![];
        for token in [0,1,2,3,4,5,6,2,3,4,5,7,2,3,8,9,2,99] {
            deltas.extend(streamed.push(token).unwrap());
            collected.push(token).unwrap();
        }
        deltas.extend(streamed.finish(Termination::Eos).unwrap());
        collected.finish(Termination::Eos).unwrap();
        assert_eq!(reconstruct(&deltas), collected.message());
        assert_eq!(streamed.message()["reasoning_content"], "Plan 世界");
        assert_eq!(streamed.message()["content"], "Answer & café");
        assert_eq!(streamed.message()["tool_calls"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn json_and_stream_reconstruction_share_incremental_reasoning_and_multiple_calls() {
        let pieces = [
            "<thi",
            "nk>\nwhy\n</th",
            "ink>\n\nanswer\n\n<tool_",
            "call><function=lookup><parameter=query>",
            "quoted \"é\" <think>literal</think>",
            "</parameter><parameter=data>{\"a\":[1,true,null]}</parameter></function></tool_call>",
            "\n<tool_call><function=lookup><parameter=query>second</parameter></function></tool_call>",
        ];
        let frontend = frontend(&pieces);
        let config = OutputConfig {
            start: crate::output::tagged::OutputStart::Content,
            structured: false,
            tools: vec![
                json!({"function":{"name":"lookup","parameters":{"properties":{"query":{"type":"string"},"data":{"type":"object"}}}}}),
            ],
        };
        let mut streamed =
            Presentation::<ChatMlOutput>::new(&frontend, &[99], config.clone(), "test".into());
        let mut collected =
            Presentation::<ChatMlOutput>::new(&frontend, &[99], config, "test".into());
        let mut deltas = Vec::new();
        for token in (0..pieces.len() as u32).chain([99]) {
            deltas.extend(streamed.push(token).unwrap());
            collected.push(token).unwrap();
        }
        deltas.extend(streamed.finish(Termination::Eos).unwrap());
        collected.finish(Termination::Eos).unwrap();
        assert_eq!(reconstruct(&deltas), collected.message());
        assert_eq!(streamed.message(), collected.message());
        assert_eq!(streamed.message()["reasoning_content"], "why");
        assert_eq!(streamed.message()["content"], "answer");
        assert_eq!(
            streamed.message()["tool_calls"].as_array().unwrap().len(),
            2
        );
        assert_eq!(
            deltas
                .iter()
                .filter(|delta| delta.get("tool_calls").is_some())
                .count(),
            2
        );
        let args: Value = serde_json::from_str(
            streamed.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            args,
            json!({"query":"quoted \"é\" <think>literal</think>","data":{"a":[1,true,null]}})
        );
    }

    #[test]
    fn append_only_argument_fragments_are_rendered_without_reencoding_or_retraction() {
        let mut output = Accumulator::new("x".into());
        let mut deltas = output
            .apply(vec![Event::ToolBegin {
                index: 0,
                name: "synthetic".into(),
                id: Some("model-id".into()),
            }])
            .unwrap();
        for text in ["{\"value\":\"a\\", "\"b\",\"nested\":", "[true,null]}"] {
            deltas.extend(
                output
                    .apply(vec![Event::ToolArguments {
                        index: 0,
                        text: text.into(),
                    }])
                    .unwrap(),
            );
        }
        assert!(output.finish().is_err());
        output.apply(vec![Event::ToolEnd { index: 0 }]).unwrap();
        output.finish().unwrap();
        assert_eq!(reconstruct(&deltas), output.message());
        assert_eq!(output.message()["tool_calls"][0]["id"], "model-id");
        assert!(
            output
                .apply(vec![Event::ToolArguments {
                    index: 0,
                    text: "extra".into()
                }])
                .is_err()
        );
        assert!(
            output
                .apply(vec![Event::ToolBegin {
                    index: 1,
                    name: "x".into(),
                    id: Some("model-id".into())
                }])
                .is_err()
        );
    }

    #[test]
    fn tool_end_requires_object_arguments_and_open_call() {
        for text in ["[1]", "null", "{broken"] {
            let mut output = Accumulator::new("x".into());
            output
                .apply(vec![
                    Event::ToolBegin {
                        index: 0,
                        name: "x".into(),
                        id: None,
                    },
                    Event::ToolArguments {
                        index: 0,
                        text: text.into(),
                    },
                ])
                .unwrap();
            assert!(output.apply(vec![Event::ToolEnd { index: 0 }]).is_err());
        }
        assert!(
            Accumulator::new("x".into())
                .apply(vec![Event::ToolEnd { index: 0 }])
                .is_err()
        );
    }

    struct ControlReasoning;
    impl ReasoningParser for ControlReasoning {
        fn push(&mut self, input: Input<'_>) -> Result<Progress> {
            Ok(Progress {
                events: if matches!(input, Input::Token(0)) {
                    vec![Event::Reasoning("control".into())]
                } else {
                    vec![]
                },
                remainder: None,
            })
        }
        fn finish(&mut self, _: Termination) -> Result<Vec<Event>> {
            Ok(vec![])
        }
    }
    struct ControlTools;
    impl ToolCallParser for ControlTools {
        fn push(&mut self, input: Input<'_>) -> Result<Progress> {
            Ok(Progress {
                events: if matches!(input, Input::Token(98)) {
                    vec![
                        Event::ToolBegin {
                            index: 0,
                            name: "partial".into(),
                            id: None,
                        },
                        Event::ToolArguments {
                            index: 0,
                            text: "{\"value\":".into(),
                        },
                    ]
                } else if matches!(input, Input::Token(99)) {
                    vec![
                        Event::ToolBegin {
                            index: 0,
                            name: "control-tool".into(),
                            id: None,
                        },
                        Event::ToolArguments {
                            index: 0,
                            text: "{}".into(),
                        },
                        Event::ToolEnd { index: 0 },
                    ]
                } else {
                    vec![]
                },
                remainder: None,
            })
        }
        fn finish(&mut self, _: Termination) -> Result<Vec<Event>> {
            Ok(vec![])
        }
    }
    struct Controls {
        content: bool,
        observed: Arc<Mutex<Vec<String>>>,
        reasoning: ControlReasoning,
        tools: ControlTools,
    }
    impl ModelOutput for Controls {
        fn content_spans(&self) -> Vec<Option<std::ops::Range<usize>>> {
            if self.content {
                vec![None]
            } else {
                vec![]
            }
        }
        fn consumed_bytes(&self) -> usize {
            0
        }
        type Config = Arc<Mutex<Vec<String>>>;
        fn new(observed: Self::Config) -> Self {
            Self {
                content: false,
                observed,
                reasoning: ControlReasoning,
                tools: ControlTools,
            }
        }
        fn push(&mut self, input: Input<'_>) -> Result<Vec<Event>> {
            self.content = false;
            self.observed.lock().unwrap().push(format!("{input:?}"));
            let mut events = self.tools.push(input)?.events;
            events.extend(self.reasoning.push(input)?.events);
            if let Input::Text(text) = input {
                if !text.is_empty() {
                    self.content = true;
                    events.push(Event::Content(text.into()));
                }
            }
            Ok(events)
        }
        fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
            self.content = false;
            self.observed
                .lock()
                .unwrap()
                .push(format!("finish:{cause:?}"));
            Ok(vec![])
        }
    }

    /// Publishes each decoded span as reasoning or content by its leading
    /// character, and withholds a span that could still be a delimiter the
    /// way a real parser does while it rules one out.
    struct Regions {
        held: String,
    }
    impl ModelOutput for Regions {
        type Config = ();
        fn new(_: Self::Config) -> Self {
            Self { held: String::new() }
        }
        fn content_spans(&self) -> Vec<Option<std::ops::Range<usize>>> {
            vec![]
        }
        fn consumed_bytes(&self) -> usize {
            0
        }
        fn push(&mut self, input: Input<'_>) -> Result<Vec<Event>> {
            let Input::Text(text) = input else {
                return Ok(vec![]);
            };
            let span = std::mem::take(&mut self.held) + text;
            if span.is_empty() {
                return Ok(vec![]);
            }
            if span.ends_with('?') {
                self.held = span;
                return Ok(vec![]);
            }
            Ok(if span.starts_with('R') {
                vec![Event::Reasoning(span)]
            } else {
                vec![Event::Content(span)]
            })
        }
        fn finish(&mut self, _: Termination) -> Result<Vec<Event>> {
            Ok(vec![])
        }
    }

    #[test]
    fn reasoning_count_credits_tokens_to_the_region_their_spans_publish_in() {
        let frontend = frontend(&["Ra", "R?", "x", "Ca"]);
        let mut decoder = Decoder::<Regions>::new(&frontend, &[99], Some(()));
        assert_eq!(decoder.reasoning_tokens(), 0, "no token has published yet");
        for token in [0, 1, 2, 3] {
            decoder.push(token).unwrap();
        }
        // "Ra" and "x" publish as reasoning; the withheld "R?" token joins the
        // span its text completed, so it credits reasoning too. "Ca" is content.
        assert_eq!(decoder.reasoning_tokens(), 3);
        decoder.push(99).unwrap();
        decoder.finish(Termination::Eos).unwrap();
        assert_eq!(decoder.reasoning_tokens(), 3, "the end-of-turn token publishes nothing");
    }

    #[test]
    fn protocol_pieces_batch_splits_attribution_between_regions() {
        use crate::output::Piece;
        let frontend = frontend(&["Ra", "R?", "x", "Ca"]);
        let mut decoder = Decoder::<Regions>::new(&frontend, &[99], Some(()));
        // One batch that closes reasoning and immediately opens content. Batch-
        // level attribution would credit the whole batch to reasoning because
        // the batch carries a reasoning span; per-piece attribution follows the
        // region each piece's spans published in.
        decoder
            .push_protocol(vec![
                Piece::Token(0),
                Piece::Text("Ra".to_string()),
                Piece::Token(1),
                Piece::Text("R?".to_string()),
                Piece::Token(2),
                Piece::Text("x".to_string()),
                Piece::Token(3),
                Piece::Text("Ca".to_string()),
            ])
            .unwrap();
        assert_eq!(
            decoder.reasoning_tokens(),
            3,
            "the content piece's token credits content, not reasoning"
        );
        decoder.push_protocol(vec![Piece::Token(99)]).unwrap();
        decoder.finish(Termination::Eos).unwrap();
        assert_eq!(decoder.reasoning_tokens(), 3, "the unpublished end-of-turn token stays uncredited");
    }

    /// Withholds every span until termination, publishing them together as
    /// reasoning the way a real parser flushes a buffer it still considered a
    /// possible delimiter.
    struct HoldUntilFinish {
        held: String,
    }
    impl ModelOutput for HoldUntilFinish {
        type Config = ();
        fn new(_: Self::Config) -> Self {
            Self { held: String::new() }
        }
        fn content_spans(&self) -> Vec<Option<std::ops::Range<usize>>> {
            vec![]
        }
        fn consumed_bytes(&self) -> usize {
            0
        }
        fn push(&mut self, input: Input<'_>) -> Result<Vec<Event>> {
            if let Input::Text(text) = input {
                self.held.push_str(text);
            }
            Ok(vec![])
        }
        fn finish(&mut self, _: Termination) -> Result<Vec<Event>> {
            let held = std::mem::take(&mut self.held);
            if held.is_empty() {
                Ok(vec![])
            } else {
                Ok(vec![Event::Reasoning(held)])
            }
        }
    }

    #[test]
    fn reasoning_published_only_at_termination_is_credited() {
        let frontend = frontend(&["Th", "ink"]);
        let mut decoder = Decoder::<HoldUntilFinish>::new(&frontend, &[99], Some(()));
        for token in [0, 1] {
            decoder.push(token).unwrap();
        }
        assert_eq!(
            decoder.reasoning_tokens(),
            0,
            "the parser withholds every span until termination"
        );
        let events = decoder.finish(Termination::Eos).unwrap();
        assert!(
            matches!(events.as_slice(), [Event::Reasoning(text)] if text == "Think"),
            "the terminal flush publishes the withheld reasoning"
        );
        assert_eq!(
            decoder.reasoning_tokens(),
            2,
            "tokens withheld until the terminal flush still credit reasoning"
        );
    }

    #[test]
    fn end_of_turn_token_never_joins_a_reasoning_flush() {
        let frontend = frontend(&["Th", "ink"]);
        let mut decoder = Decoder::<HoldUntilFinish>::new(&frontend, &[99], Some(()));
        for token in [0, 1, 99] {
            decoder.push(token).unwrap();
        }
        let events = decoder.finish(Termination::Eos).unwrap();
        assert!(
            matches!(events.as_slice(), [Event::Reasoning(_)]),
            "the terminal flush publishes reasoning"
        );
        assert_eq!(
            decoder.reasoning_tokens(),
            2,
            "the end-of-turn token stays outside every region even when a terminal flush credits the pool"
        );
    }

    /// Publishes reasoning and content from a single span, as a parser does
    /// when one withheld buffer turns out to close reasoning and open content.
    struct BothRegions;
    impl ModelOutput for BothRegions {
        type Config = ();
        fn new(_: Self::Config) -> Self {
            Self
        }
        fn content_spans(&self) -> Vec<Option<std::ops::Range<usize>>> {
            vec![]
        }
        fn consumed_bytes(&self) -> usize {
            0
        }
        fn push(&mut self, input: Input<'_>) -> Result<Vec<Event>> {
            match input {
                Input::Text(text) if text == "B" => Ok(vec![
                    Event::Reasoning("R".into()),
                    Event::Content("C".into()),
                ]),
                Input::Text(_) | Input::Token(_) => Ok(vec![]),
            }
        }
        fn finish(&mut self, _: Termination) -> Result<Vec<Event>> {
            Ok(vec![])
        }
    }

    #[test]
    fn a_span_publishing_both_regions_credits_reasoning() {
        let frontend = frontend(&["B"]);
        let mut decoder = Decoder::<BothRegions>::new(&frontend, &[99], Some(()));
        decoder.push(0).unwrap();
        assert_eq!(
            decoder.reasoning_tokens(),
            1,
            "a span that carries reasoning and content alike is credited to the region it opens"
        );
    }

    #[test]
    fn real_parser_terminal_flush_credits_every_generated_token_to_reasoning() {
        use crate::output::tagged::OutputStart;
        let frontend = frontend(&["thin", "k<|im_", "\n"]);
        let mut decoder = Decoder::<ChatMlOutput>::new(
            &frontend,
            &[99],
            Some(OutputConfig {
                structured: false,
                start: OutputStart::Reasoning,
                tools: vec![],
            }),
        );
        for token in [0, 1, 2] {
            decoder.push(token).unwrap();
        }
        let events = decoder.finish(Termination::OutputLimit).unwrap();
        let published: String = events
            .iter()
            .filter_map(|event| match event {
                Event::Reasoning(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            decoder.reasoning_tokens(),
            3,
            "tokens withheld while a delimiter is ruled out join reasoning at the terminal flush; published reasoning: {published:?}"
        );
    }

    #[test]
    fn token_only_controls_and_split_utf8_reach_model_protocol_without_qwen_syntax() {
        let frontend = frontend(&["<0xE4>", "<0xB8>", "<0x96>"]);
        let observed = Arc::new(Mutex::new(Vec::new()));
        let mut presentation =
            Presentation::<Controls>::new(&frontend, &[99], observed.clone(), "control".into());
        for token in [0, 1, 2, 99] {
            presentation.push(token).unwrap();
        }
        presentation.finish(Termination::Eos).unwrap();
        assert_eq!(
            *observed.lock().unwrap(),
            vec![
                "Token(0)",
                "Token(1)",
                "Token(2)",
                "Text(\"世\")",
                "Token(99)",
                "Text(\"\")",
                "finish:Eos"
            ]
        );
        assert_eq!(presentation.message()["content"], "世");
        assert_eq!(presentation.message()["reasoning_content"], "control");
        assert_eq!(
            presentation.message()["tool_calls"][0]["function"]["name"],
            "control-tool"
        );
        assert!(presentation.push(0).is_err());
        assert!(presentation.finish(Termination::Eos).is_err());
    }

    #[test]
    fn aborts_deliver_exactly_one_cause_without_flushing_incomplete_utf8() {
        let frontend = frontend(&["<0xE4>"]);
        for cause in [Termination::Cancelled, Termination::ExecutionError] {
            let observed = Arc::new(Mutex::new(Vec::new()));
            {
                let mut presentation = Presentation::<Controls>::new(
                    &frontend,
                    &[99],
                    observed.clone(),
                    "abort".into(),
                );
                presentation.push(0).unwrap();
                assert!(presentation.finish(cause).unwrap().is_empty());
                presentation.abort(cause);
            }
            assert_eq!(
                *observed.lock().unwrap(),
                vec!["Token(0)".to_owned(), format!("finish:{cause:?}")]
            );
        }
        let observed = Arc::new(Mutex::new(Vec::new()));
        {
            let mut presentation =
                Presentation::<Controls>::new(&frontend, &[99], observed.clone(), "dropped".into());
            presentation.push(0).unwrap();
        }
        assert_eq!(
            *observed.lock().unwrap(),
            vec!["Token(0)", "finish:Cancelled"]
        );
    }
    #[test]
    fn string_stop_preserves_complete_calls_and_json_stream_equality() {
        let pieces = [
            "<think>reason</think>\n\nanswer\n\n<tool_call><function=lookup><parameter=query>first</parameter></function></tool_call>",
            "\n<tool_call><function=lookup><parameter=query>partialST",
            "OPdiscard</parameter></function></tool_call>",
        ];
        let frontend = frontend(&pieces);
        let config = OutputConfig {
            start: crate::output::tagged::OutputStart::Content,
            structured: false,
            tools: vec![
                json!({"function":{"name":"lookup","parameters":{"properties":{"query":{"type":"string"}}}}}),
            ],
        };
        let mut streamed =
            Presentation::<ChatMlOutput>::new(&frontend, &[99], config.clone(), "stop".into());
        let mut collected =
            Presentation::<ChatMlOutput>::new(&frontend, &[99], config.clone(), "stop".into());
        let mut filter =
            super::super::stops::TextStops::new(&frontend, vec!["STOP".into()]).unwrap();
        let mut deltas = vec![];
        for token in 0..3 {
            let (visible, matched) = filter.push(token).unwrap();
            deltas.extend(streamed.push_protocol(visible.clone()).unwrap());
            collected.push_protocol(visible).unwrap();
            assert_eq!(matched, token == 2);
        }
        deltas.extend(streamed.finish(Termination::UserStop).unwrap());
        collected.finish(Termination::UserStop).unwrap();
        assert_eq!(reconstruct(&deltas), collected.message());
        assert_eq!(collected.message()["content"], "answer");
        assert_eq!(collected.message()["reasoning_content"], "reason");
        assert_eq!(
            collected.message()["tool_calls"].as_array().unwrap().len(),
            1
        );
        assert_eq!(
            collected.message()["tool_calls"][0]["function"]["arguments"],
            "{\"query\":\"first\"}"
        );
        for cause in [Termination::Eos, Termination::OutputLimit] {
            let mut presentation = Presentation::<ChatMlOutput>::new(
                &frontend,
                &[99],
                config.clone(),
                "invalid".into(),
            );
            presentation
                .push_protocol(vec![crate::output::Piece::Text(
                    "<tool_call><function=lookup>".into(),
                )])
                .unwrap();
            if cause == Termination::Eos {
                assert!(presentation.finish(cause).is_err());
            } else {
                assert!(presentation.finish(cause).unwrap().is_empty());
                assert!(presentation.message().get("tool_calls").is_none());
            }
        }
    }

    #[test]
    fn worker_decoded_spans_do_not_reorder_a_later_control_before_held_text() {
        let frontend = frontend(&["beforeST", "<control>"]);
        let observed = Arc::new(Mutex::new(Vec::new()));
        let mut presentation =
            Presentation::<Controls>::new(&frontend, &[99], observed.clone(), "ordered".into());
        let mut stops =
            super::super::stops::TextStops::new(&frontend, vec!["STOP".into()]).unwrap();
        for token in [0, 1] {
            let (pieces, matched) = stops.push(token).unwrap();
            assert!(!matched);
            presentation.push_protocol(pieces).unwrap();
        }
        let (pieces, matched) = stops.finish(Some(99)).unwrap();
        assert!(!matched);
        presentation.push_protocol(pieces).unwrap();
        presentation.finish(Termination::Eos).unwrap();
        assert_eq!(
            *observed.lock().unwrap(),
            vec![
                "Token(0)",
                "Text(\"beforeST\")",
                "Token(1)",
                "Text(\"<control>\")",
                "Token(99)",
                "finish:Eos"
            ]
        );
    }
    #[test]
    fn user_stop_omits_an_already_emitted_partial_tool_call() {
        let frontend = frontend(&["x"]);
        let observed = Arc::new(Mutex::new(Vec::new()));
        let mut presentation =
            Presentation::<Controls>::new(&frontend, &[98], observed, "partial".into());
        let deltas = presentation.push(98).unwrap();
        assert_eq!(deltas[0]["tool_calls"][0]["function"]["name"], "partial");
        presentation.finish(Termination::UserStop).unwrap();
        assert!(presentation.message().get("tool_calls").is_none());
    }
    #[test]
    fn decoding_sources_cannot_be_mixed_in_either_order() {
        let frontend = frontend(&["x"]);
        for worker_first in [false, true] {
            let config = OutputConfig {
                start: crate::output::tagged::OutputStart::Content,
                structured: false,
                tools: vec![],
            };
            let mut presentation =
                Presentation::<ChatMlOutput>::new(&frontend, &[99], config, "mixed".into());
            if worker_first {
                presentation
                    .push_protocol(vec![crate::output::Piece::Text("x".into())])
                    .unwrap();
                assert!(presentation.push(0).is_err());
            } else {
                presentation.push(0).unwrap();
                assert!(
                    presentation
                        .push_protocol(vec![crate::output::Piece::Text("x".into())])
                        .is_err()
                );
            }
        }
    }

    fn assert_synthesized_tool_call_id(id: &str) {
        assert_eq!(id.len(), SYNTHESIZED_TOOL_CALL_ID_LEN);
        assert!(id.len() <= MAX_SYNTHESIZED_TOOL_CALL_ID_LEN);
        let hex = id
            .strip_prefix("call_")
            .expect("synthesized tool-call ID must start with call_");
        assert_eq!(hex.len(), 32);
        assert!(hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
        assert!(
            id.bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        );
    }

    #[test]
    fn synthesized_tool_call_ids_are_bounded_deterministic_and_distinct() {
        use std::collections::HashSet;

        let run_a = "0123456789abcdef";
        let run_b = "fedcba9876543210";
        let long_scope = format!("chatcmpl-{run_a}-{}", "9".repeat(256));

        let mut chat_ids = HashSet::new();
        let mut response_ids = HashSet::new();
        for seq in [0u64, 99_999, 100_000, u64::MAX] {
            for run in [run_a, run_b] {
                let req_id = format!("chatcmpl-{run}-{seq}");
                for choice in [0usize, 1] {
                    let scope = format!("{req_id}_{choice}");
                    let mut acc = Accumulator::new(scope.clone());
                    let deltas = acc
                        .apply(vec![
                            Event::ToolBegin {
                                index: 0,
                                name: "lookup".into(),
                                id: None,
                            },
                            Event::ToolArguments {
                                index: 0,
                                text: "{}".into(),
                            },
                            Event::ToolEnd { index: 0 },
                        ])
                        .unwrap();
                    acc.finish().unwrap();
                    let delta_id = deltas[0]["tool_calls"][0]["id"].as_str().unwrap().to_owned();
                    let msg_id = acc.message()["tool_calls"][0]["id"]
                        .as_str()
                        .unwrap()
                        .to_owned();
                    assert_eq!(delta_id, msg_id);
                    assert_synthesized_tool_call_id(&msg_id);
                    assert_eq!(msg_id, synthesize_tool_call_id(&scope, 0));
                    assert!(chat_ids.insert(msg_id));
                }

                let resp_req_id = format!("resp-{run}-{seq}");
                let mut out = ResponseOutput::default();
                out.apply(
                    Event::ToolBegin {
                        index: 0,
                        name: "lookup".into(),
                        id: None,
                    },
                    &resp_req_id,
                )
                .unwrap();
                out.apply(
                    Event::ToolArguments {
                        index: 0,
                        text: "{}".into(),
                    },
                    &resp_req_id,
                )
                .unwrap();
                out.apply(Event::ToolEnd { index: 0 }, &resp_req_id)
                    .unwrap();
                out.finish(Termination::Eos).unwrap();
                let Block::Tool { id, .. } = &out.blocks[0] else {
                    panic!("expected tool block");
                };
                assert_synthesized_tool_call_id(id);
                assert_eq!(id, &synthesize_tool_call_id(&resp_req_id, 0));
                assert!(response_ids.insert(id.clone()));
            }
        }

        // Multi-digit call indices (0..128) and arbitrarily long scopes stay fixed at 37 chars.
        for scope in [
            format!("chatcmpl-{run_a}-100000_0"),
            format!("resp-{run_a}-{}", u64::MAX),
            long_scope,
        ] {
            let mut acc = Accumulator::new(scope.clone());
            let mut out = ResponseOutput::default();
            let mut seen = HashSet::new();
            for index in 0..128usize {
                acc.apply(vec![
                    Event::ToolBegin {
                        index,
                        name: "lookup".into(),
                        id: None,
                    },
                    Event::ToolArguments {
                        index,
                        text: "{}".into(),
                    },
                    Event::ToolEnd { index },
                ])
                .unwrap();
                out.apply(
                    Event::ToolBegin {
                        index,
                        name: "lookup".into(),
                        id: None,
                    },
                    &scope,
                )
                .unwrap();
                out.apply(
                    Event::ToolArguments {
                        index,
                        text: "{}".into(),
                    },
                    &scope,
                )
                .unwrap();
                out.apply(Event::ToolEnd { index }, &scope).unwrap();
            }
            acc.finish().unwrap();
            out.finish(Termination::Eos).unwrap();
            let acc_calls = acc.message()["tool_calls"].as_array().unwrap().clone();
            assert_eq!(acc_calls.len(), 128);
            assert_eq!(out.blocks.len(), 128);
            for index in 0..128 {
                let acc_id = acc_calls[index]["id"].as_str().unwrap();
                let Block::Tool { id: out_id, .. } = &out.blocks[index] else {
                    panic!("expected tool block");
                };
                assert_eq!(acc_id, out_id);
                assert_synthesized_tool_call_id(acc_id);
                assert_eq!(acc_id, synthesize_tool_call_id(&scope, index));
                assert!(seen.insert(acc_id.to_owned()));
            }
        }

        // Length-delimited hashing prevents suffix-concatenation collisions.
        assert_ne!(
            synthesize_tool_call_id("scope_1", 23),
            synthesize_tool_call_id("scope_12", 3)
        );
        assert_ne!(
            synthesize_tool_call_id("a", 10),
            synthesize_tool_call_id("a1", 0)
        );

        // Explicit model-supplied tool-call IDs are preserved unchanged.
        let explicit = "explicit_provider_id_42";
        let mut acc = Accumulator::new(format!("chatcmpl-{run_a}-100000_0"));
        let deltas = acc
            .apply(vec![
                Event::ToolBegin {
                    index: 0,
                    name: "lookup".into(),
                    id: Some(explicit.into()),
                },
                Event::ToolArguments {
                    index: 0,
                    text: "{}".into(),
                },
                Event::ToolEnd { index: 0 },
            ])
            .unwrap();
        assert_eq!(deltas[0]["tool_calls"][0]["id"], explicit);
        assert_eq!(acc.message()["tool_calls"][0]["id"], explicit);

        let mut out = ResponseOutput::default();
        out.apply(
            Event::ToolBegin {
                index: 0,
                name: "lookup".into(),
                id: Some(explicit.into()),
            },
            &format!("resp-{run_a}-100000"),
        )
        .unwrap();
        let Block::Tool { id, .. } = &out.blocks[0] else {
            panic!("expected tool block");
        };
        assert_eq!(id, explicit);
    }

    #[test]
    fn response_output_rejects_invalid_tool_begin_and_unclosed_close_without_partial_mutation() {
        let req_id = "resp-0123456789abcdef-100000";

        // Rejecting empty and duplicate Event::ToolBegin leaves an open Text or Reasoning block intact.
        for reasoning in [false, true] {
            let mut out = ResponseOutput::default();
            let open_event = |text: &str| {
                if reasoning {
                    Event::Reasoning(text.into())
                } else {
                    Event::Content(text.into())
                }
            };
            out.apply(open_event("first "), req_id).unwrap();
            let blocks_before = out.blocks.clone();
            let calls_before = out.calls.clone();
            assert_eq!(out.open, Some(0));

            let err = out
                .apply(
                    Event::ToolBegin {
                        index: 0,
                        name: "lookup".into(),
                        id: Some(String::new()),
                    },
                    req_id,
                )
                .unwrap_err();
            assert_eq!(err.to_string(), "tool IDs must be unique and nonempty");
            assert_eq!(out.open, Some(0));
            assert_eq!(out.blocks, blocks_before);
            assert_eq!(out.calls, calls_before);

            // Original open block remains active and absorbs subsequent deltas.
            out.apply(open_event("part"), req_id).unwrap();
            assert_eq!(out.blocks.len(), 1);
            assert_eq!(out.open, Some(0));
            let expected_block = if reasoning {
                Block::Reasoning("first part".into())
            } else {
                Block::Text("first part".into())
            };
            assert_eq!(out.blocks[0], expected_block);

            // Emit one synthesized tool call, open a second text/reasoning block, then reject a duplicate ID.
            out.apply(
                Event::ToolBegin {
                    index: 0,
                    name: "lookup".into(),
                    id: None,
                },
                req_id,
            )
            .unwrap();
            out.apply(
                Event::ToolArguments {
                    index: 0,
                    text: "{}".into(),
                },
                req_id,
            )
            .unwrap();
            out.apply(Event::ToolEnd { index: 0 }, req_id).unwrap();
            let Block::Tool { id: first_id, .. } = &out.blocks[1] else {
                panic!("expected tool block");
            };
            let first_id = first_id.clone();

            out.apply(open_event("more "), req_id).unwrap();
            assert_eq!(out.open, Some(2));
            let blocks_before = out.blocks.clone();
            let calls_before = out.calls.clone();

            let err = out
                .apply(
                    Event::ToolBegin {
                        index: 1,
                        name: "lookup".into(),
                        id: Some(first_id),
                    },
                    req_id,
                )
                .unwrap_err();
            assert_eq!(err.to_string(), "tool IDs must be unique and nonempty");
            assert_eq!(out.open, Some(2));
            assert_eq!(out.blocks, blocks_before);
            assert_eq!(out.calls, calls_before);

            out.apply(open_event("tail"), req_id).unwrap();
            assert_eq!(out.blocks.len(), 3);
            assert_eq!(out.open, Some(2));
            let expected_tail = if reasoning {
                Block::Reasoning("more tail".into())
            } else {
                Block::Text("more tail".into())
            };
            assert_eq!(out.blocks[2], expected_tail);
        }

        // Accumulator also rejects empty and duplicate IDs without mutating calls.
        let mut acc = Accumulator::new("chatcmpl-0123456789abcdef-100000_0".into());
        assert!(
            acc.apply(vec![Event::ToolBegin {
                index: 0,
                name: "lookup".into(),
                id: Some(String::new()),
            }])
            .is_err()
        );
        assert!(!acc.has_tools());
        acc.apply(vec![
            Event::ToolBegin {
                index: 0,
                name: "lookup".into(),
                id: None,
            },
            Event::ToolArguments {
                index: 0,
                text: "{}".into(),
            },
            Event::ToolEnd { index: 0 },
        ])
        .unwrap();
        let existing = acc.message()["tool_calls"][0]["id"]
            .as_str()
            .unwrap()
            .to_owned();
        assert!(
            acc.apply(vec![Event::ToolBegin {
                index: 1,
                name: "lookup".into(),
                id: Some(existing),
            }])
            .is_err()
        );
        assert_eq!(acc.message()["tool_calls"].as_array().unwrap().len(), 1);

        // ResponseOutput::finish and close on an unclosed tool block reject without clearing self.open.
        let mut unclosed = ResponseOutput::default();
        unclosed
            .apply(
                Event::ToolBegin {
                    index: 0,
                    name: "lookup".into(),
                    id: None,
                },
                req_id,
            )
            .unwrap();
        assert_eq!(unclosed.open, Some(0));
        let blocks_before = unclosed.blocks.clone();
        let calls_before = unclosed.calls.clone();

        let err = unclosed.finish(Termination::Eos).unwrap_err();
        assert_eq!(err.to_string(), "incomplete emitted tool call");
        assert_eq!(unclosed.open, Some(0));
        assert_eq!(unclosed.blocks, blocks_before);
        assert_eq!(unclosed.calls, calls_before);

        let err = unclosed
            .apply(Event::Content("trailing".into()), req_id)
            .unwrap_err();
        assert_eq!(err.to_string(), "incomplete emitted tool call");
        assert_eq!(unclosed.open, Some(0));
        assert_eq!(unclosed.blocks, blocks_before);
        assert_eq!(unclosed.calls, calls_before);

        // Because self.open remained intact, completing the tool call still closes it cleanly.
        unclosed
            .apply(
                Event::ToolArguments {
                    index: 0,
                    text: "{}".into(),
                },
                req_id,
            )
            .unwrap();
        unclosed
            .apply(Event::ToolEnd { index: 0 }, req_id)
            .unwrap();
        assert_eq!(unclosed.open, None);
        assert!(unclosed.finish(Termination::Eos).unwrap().is_empty());
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum Block {
    Text(String),
    Reasoning(String),
    Tool {
        index: usize,
        id: String,
        name: String,
        arguments: String,
        ended: bool,
    },
}
#[derive(Clone, Debug)]
pub(super) enum Change {
    Start(usize),
    Delta(usize, String),
    End(usize),
}
#[derive(Default)]
pub(super) struct ResponseOutput {
    pub blocks: Vec<Block>,
    open: Option<usize>,
    calls: Vec<usize>,
    abandoned: Option<usize>,
}
impl ResponseOutput {
    pub fn has_tools(&self) -> bool {
        !self.calls.is_empty()
    }
    pub fn text(&self) -> String {
        self.blocks
            .iter()
            .filter_map(|b| {
                if let Block::Text(text) = b {
                    Some(text.as_str())
                } else {
                    None
                }
            })
            .collect()
    }
    fn close(&mut self, changes: &mut Vec<Change>) -> Result<()> {
        if let Some(index) = self.open {
            if let Block::Tool { ended: false, .. } = &self.blocks[index] {
                return Err("incomplete emitted tool call".into());
            }
            self.open = None;
            changes.push(Change::End(index));
        }
        Ok(())
    }
    pub fn finish(&mut self, cause: Termination) -> Result<Vec<Change>> {
        let mut changes = vec![];
        if drops_unfinished_call(cause)
            && let Some(index) = self.open
            && matches!(self.blocks[index], Block::Tool { ended: false, .. })
        {
            changes.push(Change::End(index));
            self.abandoned = Some(index);
            self.open = None;
        }
        self.close(&mut changes)?;
        Ok(changes)
    }
    /// Whether `finish` closed the tool block at `index` to send its closing
    /// frame for a call that never completed. The block stays present until
    /// `discard_abandoned`.
    pub fn is_abandoned(&self, index: usize) -> bool {
        self.abandoned == Some(index)
    }
    /// Remove the block `finish` closed for a truncated call, once its
    /// closing frame has been rendered.
    pub fn discard_abandoned(&mut self) {
        if self.abandoned.take().is_some() {
            self.blocks.pop();
            self.calls.pop();
        }
    }
    pub fn apply(&mut self, event: Event, request_id: &str) -> Result<Vec<Change>> {
        let mut changes = vec![];
        match event {
            Event::TokenLogprobs(_) | Event::ContentLogprobs(_) => {},
            Event::Content(text) | Event::Reasoning(text) if text.is_empty() => {}
            event @ (Event::Content(_) | Event::Reasoning(_)) => {
                let reasoning = matches!(event, Event::Reasoning(_));
                let text = match event {
                    Event::Content(t) | Event::Reasoning(t) => t,
                    _ => unreachable!(),
                };
                let same = self.open.is_some_and(|i| {
                    matches!(
                        (&self.blocks[i], reasoning),
                        (Block::Text(_), false) | (Block::Reasoning(_), true)
                    )
                });
                if !same {
                    self.close(&mut changes)?;
                    let i = self.blocks.len();
                    self.blocks.push(if reasoning {
                        Block::Reasoning(String::new())
                    } else {
                        Block::Text(String::new())
                    });
                    self.open = Some(i);
                    changes.push(Change::Start(i));
                }
                let i = self.open.unwrap();
                match &mut self.blocks[i] {
                    Block::Text(t) | Block::Reasoning(t) => t.push_str(&text),
                    _ => unreachable!(),
                }
                changes.push(Change::Delta(i, text));
            }
            Event::ToolBegin { index, name, id } => {
                if index != self.calls.len() || name.is_empty() {
                    return Err("tool calls require sequential indices and names".into());
                }
                let id = id.unwrap_or_else(|| synthesize_tool_call_id(request_id, index));
                if id.is_empty()
                    || self
                        .blocks
                        .iter()
                        .any(|b| matches!(b, Block::Tool { id: existing, .. } if existing == &id))
                {
                    return Err("tool IDs must be unique and nonempty".into());
                }
                self.close(&mut changes)?;
                let i = self.blocks.len();
                self.blocks.push(Block::Tool {
                    index,
                    id,
                    name,
                    arguments: String::new(),
                    ended: false,
                });
                self.calls.push(i);
                self.open = Some(i);
                changes.push(Change::Start(i));
            }
            Event::ToolArguments { index, text } => {
                let i = *self
                    .calls
                    .get(index)
                    .ok_or("tool arguments require an open call")?;
                let Block::Tool {
                    arguments,
                    ended: false,
                    ..
                } = &mut self.blocks[i]
                else {
                    return Err("tool arguments require an open call".into());
                };
                if arguments.len().saturating_add(text.len()) > 8 * 1024 * 1024 {
                    return Err("tool arguments exceed the 8 MiB response bound".into());
                }
                arguments.push_str(&text);
                changes.push(Change::Delta(i, text));
            }
            Event::ToolEnd { index } => {
                let i = *self
                    .calls
                    .get(index)
                    .ok_or("tool end requires an open call")?;
                let Block::Tool {
                    arguments, ended, ..
                } = &mut self.blocks[i]
                else {
                    unreachable!()
                };
                if *ended {
                    return Err("tool already ended".into());
                }
                validate_json_object(arguments).map_err(|error| match error {
                    JsonObjectError::InvalidJson(e) => format!("invalid tool arguments: {e}").into(),
                    JsonObjectError::NotObject => {
                        crate::Error::from("tool arguments must encode a JSON object")
                    }
                })?;
                *ended = true;
                self.close(&mut changes)?;
            }
        }
        Ok(changes)
    }
}

#[cfg(test)]
mod logprob_retention_tests {
    use super::*;
    use crate::{execution::TokenLogprobs, output::{OutputConfig, OutputPipeline, tagged::{OutputConfig as Tags, OutputStart}}};
    #[test]
    fn forced_reasoning_close_preserves_decoding_and_sampled_logprob_offsets() {
        let frontend = super::tests::frontend(&["plan", "</think>", "answer", "tail"]);
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.reasoning = Some(crate::model::contract::ReasoningParser {
            kind: crate::model::contract::ReasoningParserKind::ThinkTags,
            open: "<think>".into(),
            close: "</think>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        });
        let config = OutputConfig {
            syntax,
            control_tokens: vec![(1, "</think>".into())],
            content: Tags {
                structured: false,
                start: OutputStart::Reasoning,
                tools: vec![],
            },
        };
        let mut decoder = Decoder::<OutputPipeline>::new(&frontend, &[], Some(config));
        decoder.track_logprobs(&frontend, true);
        let mut events = decoder
            .push_logprob(TokenLogprobs {
                token: 0,
                logprob: -1.,
                top: vec![],
            })
            .unwrap();
        events.extend(decoder.push(1).unwrap());
        for token in [2, 3] {
            events.extend(
                decoder
                    .push_logprob(TokenLogprobs {
                        token,
                        logprob: -1.,
                        top: vec![],
                    })
                    .unwrap(),
            );
        }
        events.extend(decoder.finish(Termination::OutputLimit).unwrap());
        let (mut reasoning, mut content, mut entries) = (String::new(), String::new(), vec![]);
        for event in &events {
            match event {
                Event::Reasoning(text) => reasoning.push_str(text),
                Event::Content(text) => content.push_str(text),
                Event::TokenLogprobs(values) => entries.extend(values),
                _ => {}
            }
        }
        assert_eq!(reasoning, "plan");
        assert_eq!(content, "answertail");
        assert_eq!(
            entries
                .iter()
                .map(|entry| entry.value.token)
                .collect::<Vec<_>>(),
            vec![0, 2, 3]
        );
        assert_eq!(
            entries.iter().map(|entry| entry.start).collect::<Vec<_>>(),
            vec![0, 12, 18]
        );
    }

    #[test]
    fn responses_discard_unfinished_tool_body_entries_as_the_body_arrives() {
        let frontend = super::tests::frontend(&["<tool_call>", "<function=lookup>", "<parameter=q>", "xxxxxxxx"]);
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.tools = Some(crate::model::contract::ToolParser {
            kind: crate::model::contract::ToolParserKind::QwenCoder,
            wrapping_newlines: 0, tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
        });
        let config = OutputConfig { syntax, control_tokens: vec![], content: Tags {
            structured: false, start: OutputStart::Content,
            tools: vec![json!({"type":"function","function":{"name":"lookup"}})],
        } };
        let mut decoder = Decoder::<OutputPipeline>::new(&frontend, &[], Some(config));
        decoder.track_logprobs(&frontend, true);
        for (index, token) in [vec![0,1,2],vec![3;1024]].concat().into_iter().enumerate() {
            decoder.push_logprob(TokenLogprobs { token, logprob: -1., top: vec![] }).unwrap();
            // The opener and header stay pending until the parameter tag confirms the call.
            assert_eq!(decoder.pending_entries.is_empty(), index >= 2);
        }
        assert!(decoder.finish(Termination::OutputLimit).unwrap().is_empty());
    }

    fn byte_level_test_frontend(pieces: &[&str]) -> Frontend {
        use crate::frontend::{Asset, FrontendAssets};
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "flare-output-bl-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        let _cleanup = TempDirGuard(root.clone());
        let vocab: tokenizers::models::bpe::Vocab = pieces
            .iter()
            .enumerate()
            .map(|(i, s)| ((*s).to_owned(), i as u32))
            .collect();
        let model = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap();
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        let asset = |name: &str, bytes: &[u8]| {
            let path = root.join(name);
            std::fs::write(&path, bytes).unwrap();
            Asset {
                range: None,
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
            }
        };
        Frontend::load(
            FrontendAssets {
                tokenizer: asset(
                    "tokenizer.json",
                    tokenizer.to_string(false).unwrap().as_bytes(),
                ),
                tokens: Default::default(),
                chat_template: Some(asset(
                    "chat_template.jinja",
                    b"{% mark %}{{ messages[0].content }}",
                )),
            },
            Default::default(),
        )
        .unwrap()
    }

    #[test]
    fn decoder_fast_paths_preserve_exact_events_and_logprobs_attribution() {
        let frontend = byte_level_test_frontend(&["hello", "Ġworld", "!", "Ġend"]);
        assert_eq!(frontend.decode(&[0, 1, 2], false).unwrap(), "hello world!");

        // 1. Plain push and push_protocol emit identical Event::Content sequences.
        let mut plain = Decoder::<OutputPipeline>::new(&frontend, &[3], None);
        let mut proto = Decoder::<OutputPipeline>::new(&frontend, &[3], None);
        let mut plain_events = Vec::new();
        let mut proto_events = Vec::new();
        for (tok, txt) in [(0u32, "hello"), (1, " world"), (2, "!")] {
            plain_events.extend(plain.push(tok).unwrap());
            proto_events.extend(
                proto
                    .push_protocol(vec![
                        crate::output::Piece::Token(tok),
                        crate::output::Piece::Text(txt.to_owned()),
                    ])
                    .unwrap(),
            );
        }
        plain_events.extend(plain.push(3).unwrap());
        plain_events.extend(plain.finish(Termination::Eos).unwrap());
        proto_events.extend(proto.finish(Termination::Eos).unwrap());
        assert_eq!(plain_events, proto_events);

        // 2. Partial pending_entries extraction preserves order and drops only matched entries.
        let mut lp_dec = Decoder::<OutputPipeline>::new(&frontend, &[], None);
        lp_dec.track_logprobs(&frontend, true);
        let mk_entry = |tok: u32, start: usize| crate::server::token_spans::ReturnedLogprob {
            value: TokenLogprobs {
                token: tok,
                logprob: -(tok as f32),
                top: vec![(tok, -(tok as f32)), (tok + 1, -1.5)],
            },
            start,
            text_offset: start,
            silent: false,
        };
        lp_dec.pending_entries = vec![mk_entry(10, 0), mk_entry(11, 5), mk_entry(12, 12)];
        let decorated = lp_dec.decorate(
            vec![Event::Content("hello".into())],
            vec![Some(0..5)],
            5,
        );
        assert_eq!(decorated.len(), 2);
        match &decorated[0] {
            Event::ContentLogprobs(matched) => {
                assert_eq!(matched.len(), 1);
                assert_eq!(matched[0].value.token, 10);
            }
            other => panic!("expected ContentLogprobs, got {other:?}"),
        }
        assert_eq!(
            lp_dec
                .pending_entries
                .iter()
                .map(|e| e.value.token)
                .collect::<Vec<_>>(),
            vec![11, 12]
        );

        // 3. Accumulator::apply coalesces adjacent ToolArguments fragments in place.
        let mut acc = Accumulator::new("acc-1".into());
        let deltas = acc
            .apply(vec![
                Event::ToolBegin {
                    index: 0,
                    name: "search".into(),
                    id: Some("call_1".into()),
                },
                Event::ToolArguments {
                    index: 0,
                    text: "{\"q\":".into(),
                },
                Event::ToolArguments {
                    index: 0,
                    text: "\"rust\"}".into(),
                },
                Event::ToolEnd { index: 0 },
            ])
            .unwrap();
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0]["tool_calls"][0]["function"]["arguments"], "{\"q\":\"rust\"}");

        // 4. `!attribute_content` early return with non-empty events and no logprob values:
        //    preserves `Event::Content`, emits no `TokenLogprobs`/`ContentLogprobs`, and still
        //    retains only `pending_entries` at or past `consumed`.
        let mut no_attr = Decoder::<OutputPipeline>::new(&frontend, &[], None);
        no_attr.track_logprobs(&frontend, false);
        no_attr.pending_entries = vec![mk_entry(20, 0), mk_entry(21, 5), mk_entry(22, 12)];
        let emitted = no_attr.push(0).unwrap();
        assert_eq!(emitted, vec![Event::Content("hello".into())]);
        assert_eq!(no_attr.text_bytes, 5);
        assert_eq!(
            no_attr
                .pending_entries
                .iter()
                .map(|e| e.value.token)
                .collect::<Vec<_>>(),
            vec![21, 22],
            "non-attributed early return must prune consumed pending entries"
        );
        let emitted_next = no_attr.push(1).unwrap();
        assert_eq!(emitted_next, vec![Event::Content(" world".into())]);
        assert_eq!(no_attr.text_bytes, 11);
        assert_eq!(
            no_attr
                .pending_entries
                .iter()
                .map(|e| e.value.token)
                .collect::<Vec<_>>(),
            vec![22],
        );

        // 5. Multiple `Event::Content` events in one `decorate` call allocate exact capacity
        //    and attribute each content span without dropping or misordering entries.
        let mut multi = Decoder::<OutputPipeline>::new(&frontend, &[], None);
        multi.track_logprobs(&frontend, true);
        multi.pending_entries = vec![mk_entry(30, 0), mk_entry(31, 5), mk_entry(32, 11)];
        let multi_events = multi.decorate(
            vec![
                Event::Content("hello".into()),
                Event::Reasoning("thought".into()),
                Event::Content(" world".into()),
            ],
            vec![Some(0..5), Some(5..11)],
            11,
        );
        assert_eq!(multi_events.len(), 5);
        assert!(matches!(&multi_events[0], Event::ContentLogprobs(v) if v.len() == 1 && v[0].value.token == 30));
        assert_eq!(multi_events[1], Event::Content("hello".into()));
        assert_eq!(multi_events[2], Event::Reasoning("thought".into()));
        assert!(matches!(&multi_events[3], Event::ContentLogprobs(v) if v.len() == 1 && v[0].value.token == 31));
        assert_eq!(multi_events[4], Event::Content(" world".into()));
        assert_eq!(multi.pending_entries.len(), 1);
        assert_eq!(multi.pending_entries[0].value.token, 32);
    }

    /// Manual throughput microbenchmark for `Decoder::push`, `Decoder::push_protocol`, and
    /// `Decoder::push_logprob`. For a base-vs-head A/B against an earlier commit that does not
    /// yet contain this benchmark, transplant `byte_level_test_frontend` and this test verbatim
    /// onto the base commit, run `--locked --release -- --exact --ignored --nocapture` at least
    /// three times on both trees, and compare min/median of N.
    #[test]
    #[ignore = "manual release benchmark (--release -- --ignored --nocapture)"]
    fn bench_decoder_100k_tokens() {
        use std::hint::black_box;
        use std::time::Instant;

        let pieces = [
            "Ġthe", "Ġfunction", "Ġreturns", "Ġvalue", "Ġresult", "Ġ==", "Ġ42", "Ċ",
        ];
        let frontend = byte_level_test_frontend(&pieces);
        assert_eq!(frontend.decode(&[0, 1], false).unwrap(), " the function");
        const N: usize = 100_000;

        // 1. Plain Decoder::push (no parser, no tracking).
        let mut plain = Decoder::<OutputPipeline>::new(&frontend, &[], None);
        let t0 = Instant::now();
        let mut n0 = 0usize;
        for i in 0..N {
            let ev = plain.push((i & 7) as u32).unwrap();
            n0 += black_box(ev.len());
        }
        let plain_ns = t0.elapsed().as_nanos() as f64 / N as f64;

        // 2. DSML OutputPipeline Decoder::push.
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.tools = Some(crate::model::contract::ToolParser {
            kind: crate::model::contract::ToolParserKind::Dsml,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
        });
        let cfg = OutputConfig {
            syntax,
            control_tokens: vec![],
            content: Tags {
                structured: false,
                start: OutputStart::Content,
                tools: vec![json!({"type":"function","function":{"name":"lookup"}})],
            },
        };
        let mut dsml = Decoder::<OutputPipeline>::new(&frontend, &[], Some(cfg));
        let t1 = Instant::now();
        let mut n1 = 0usize;
        for i in 0..N {
            let ev = dsml.push((i & 7) as u32).unwrap();
            n1 += black_box(ev.len());
        }
        let dsml_ns = t1.elapsed().as_nanos() as f64 / N as f64;

        // 3. Plain Decoder::push_protocol (worker-decoded Token + Text pieces).
        let decoded_pieces = [" the", " function", " returns", " value", " result", " ==", " 42", "\n"];
        let mut proto = Decoder::<OutputPipeline>::new(&frontend, &[], None);
        let t2 = Instant::now();
        let mut n2 = 0usize;
        for i in 0..N {
            let idx = i & 7;
            let ev = proto
                .push_protocol(vec![
                    crate::output::Piece::Token(idx as u32),
                    crate::output::Piece::Text(decoded_pieces[idx].to_owned()),
                ])
                .unwrap();
            n2 += black_box(ev.len());
        }
        let proto_ns = t2.elapsed().as_nanos() as f64 / N as f64;

        // 4. Decoder::push_logprob with attribute_content=true and top_logprobs=5.
        let mut lp = Decoder::<OutputPipeline>::new(&frontend, &[], None);
        lp.track_logprobs(&frontend, true);
        let t3 = Instant::now();
        let mut n3 = 0usize;
        for i in 0..N {
            let tok = (i & 7) as u32;
            let ev = lp
                .push_logprob(TokenLogprobs {
                    token: tok,
                    logprob: -0.25,
                    top: vec![
                        (tok, -0.25),
                        ((tok + 1) & 7, -1.0),
                        ((tok + 2) & 7, -1.5),
                        ((tok + 3) & 7, -2.0),
                        ((tok + 4) & 7, -2.5),
                    ],
                })
                .unwrap();
            n3 += black_box(ev.len());
        }
        let lp_ns = t3.elapsed().as_nanos() as f64 / N as f64;

        eprintln!(
            "BENCH decoder_output (100k ByteLevel tokens): plain_push={plain_ns:.1} ns/tok (ev={n0}) | dsml_push={dsml_ns:.1} ns/tok (ev={n1}) | push_protocol={proto_ns:.1} ns/tok (ev={n2}) | logprob_attr_top5={lp_ns:.1} ns/tok (ev={n3})"
        );
    }

    #[test]
    fn validate_json_object_matches_dom_value_validation_on_all_edge_cases() {
        let deep_valid = format!("{}{}", "{\"a\":".repeat(64), "1".to_owned() + &"}".repeat(64));
        let deep_overflow = format!(
            "{}{}",
            "{\"a\":".repeat(140),
            "1".to_owned() + &"}".repeat(140)
        );
        let cases: Vec<String> = vec![
            "{}".into(),
            r#"{"a":1,"b":-2,"c":3.5,"d":true,"e":false,"f":null,"g":[1,"x",{"k":"v\n\t\"\\\u0041\uD83D\uDE80"}]}"#.into(),
            "  \n\t { \"k\" : [ ] } \r\n ".into(),
            r#"{"dup":1,"dup":2}"#.into(),
            r#"{"big_u64":18446744073709551615,"big_i64":-9223372036854775808}"#.into(),
            // Non-object valid JSON values.
            "null".into(),
            "true".into(),
            "false".into(),
            "0".into(),
            "-42".into(),
            "3.14".into(),
            r#""hello""#.into(),
            "[]".into(),
            r#"[1,{"a":2},true,null]"#.into(),
            // Syntax errors inside objects and non-objects, trailing tokens, bad escapes, overflow.
            "".into(),
            "{".into(),
            r#"{"a":1,}"#.into(),
            r#"{a:1}"#.into(),
            r#"{"a":01}"#.into(),
            r#"{"a":1} trailing"#.into(),
            r#"[1, broken]"#.into(),
            r#"[1, 2] trailing"#.into(),
            r#"42 trailing"#.into(),
            r#"{"bad_surrogate":"\uD800"}"#.into(),
            r#"{"overflow":1e99999}"#.into(),
            r#"[1e99999]"#.into(),
            deep_valid,
            deep_overflow,
        ];

        for input in &cases {
            let dom_res: std::result::Result<(), (bool, String)> =
                match serde_json::from_str::<Value>(input) {
                    Ok(v) if v.is_object() => Ok(()),
                    Ok(_) => Err((false, "not_object".into())),
                    Err(e) => Err((true, e.to_string())),
                };
            let fast_res: std::result::Result<(), (bool, String)> =
                match validate_json_object(input) {
                    Ok(()) => Ok(()),
                    Err(JsonObjectError::NotObject) => Err((false, "not_object".into())),
                    Err(JsonObjectError::InvalidJson(e)) => Err((true, e.to_string())),
                };
            assert_eq!(fast_res, dom_res, "validation mismatch on input={input:?}");
        }
    }

    #[test]
    fn synthesize_tool_call_id_matches_sha256_hex_format() {
        let id = synthesize_tool_call_id("chatcmpl-test-scope", 3);
        let mut hasher = Sha256::new();
        hasher.update(b"flare-tool-call-id-v1\0");
        hasher.update(("chatcmpl-test-scope".len() as u64).to_le_bytes());
        hasher.update(b"chatcmpl-test-scope");
        hasher.update((3u64).to_le_bytes());
        let digest = hasher.finalize();
        let expected = format!(
            "call_{}",
            digest[..16]
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        );
        assert_eq!(id, expected);
        assert_eq!(id.len(), SYNTHESIZED_TOOL_CALL_ID_LEN);
    }

    #[test]
    #[ignore = "manual release benchmark (--release -- --ignored --nocapture)"]
    fn bench_tool_argument_validation_zero_dom() {
        use std::hint::black_box;
        use std::time::Instant;

        // Representative ~8 KiB agentic multi-edit tool payload (files, diffs, nested metadata).
        let mut payload = String::from(r#"{"path":"crates/ember-cli/src/serve/dp_ep_wave.rs","edits":["#);
        for i in 0..48 {
            if i > 0 {
                payload.push(',');
            }
            payload.push_str(&format!(
                r#"{{"line":{},"old":"let value_{i} = compute_slot(lane, token_id);","new":"let value_{i} = compute_slot_fast(lane, token_id, &scratch);","tags":["perf","zero-alloc","lane-{i}"]}}"#,
                i * 17 + 10
            ));
        }
        payload.push_str(r#"],"dry_run":false,"context":{"attempt":2,"notes":"line1\nline2\t\"quoted\""}}"#);

        const ITERS: usize = 5_000;
        let t0 = Instant::now();
        let mut dom_ok = 0usize;
        for _ in 0..ITERS {
            let v: Value = serde_json::from_str(black_box(&payload)).unwrap();
            dom_ok += usize::from(v.is_object());
        }
        let dom_ns = t0.elapsed().as_nanos() as f64 / ITERS as f64;

        let t1 = Instant::now();
        let mut fast_ok = 0usize;
        for _ in 0..ITERS {
            validate_json_object(black_box(&payload)).unwrap();
            fast_ok += 1;
        }
        let fast_ns = t1.elapsed().as_nanos() as f64 / ITERS as f64;
        assert_eq!(dom_ok, ITERS);
        assert_eq!(fast_ok, ITERS);

        eprintln!(
            "BENCH tool_arg_validate ({} B payload, {ITERS} iters): dom={dom_ns:.1} ns/call fast={fast_ns:.1} ns/call speedup={:.2}x",
            payload.len(),
            dom_ns / fast_ns
        );
    }
}
