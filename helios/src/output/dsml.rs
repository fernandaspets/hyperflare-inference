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
use serde::de::{Deserializer, MapAccess, Visitor};
use serde_json::Value;
use std::collections::HashSet;

const BUFFER_LIMIT: usize = 1024 * 1024;

pub(crate) const CONTROL_MARKERS: [&str; 2] = [
    deepseek_recipe_core::special_tokens::SpecialToken::ThinkingEnd.default_str(),
    deepseek_recipe_core::special_tokens::SpecialToken::Dsml.default_str(),
];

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
        if serde_json::from_str::<[Value; 1]>(&format!("[{text}]")).is_err() {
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
    fn apply(&mut self, actions: Vec<OutputActionSegment>, events: &mut Vec<Event>) -> Result<()> {
        let mut consumed = 0;
        for segment in actions {
            let end = consumed + segment.byte_len;
            let source = self
                .pending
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
                        let escaped = serde_json::to_string(source)
                            .expect("serializing a string cannot fail");
                        call.arguments.push_str(&escaped[1..escaped.len() - 1]);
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
        self.pending.drain(..consumed);
        self.consumed += consumed;
        if self.verbatim && !self.pending.is_empty() {
            self.spans
                .push(Some(self.consumed..self.consumed + self.pending.len()));
            self.consumed += self.pending.len();
            events.push(Event::Content(std::mem::take(&mut self.pending)));
        }
        if self.pending.len() > BUFFER_LIMIT {
            return Err("DeepSeek parser exceeds the 1 MiB buffer bound".into());
        }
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
                .find(|(id, _)| *id == token)
                .map(|(_, text)| text.clone())
        });
        let plain_kind = if self.special_tokens.is_empty() {
            ChunkKind::Text
        } else {
            ChunkKind::PlainTokens
        };
        let mut events = Vec::new();
        if let Some(marker) = special {
            if !text.ends_with(&marker) {
                return Err("DeepSeek control token does not match decoded text".into());
            }
            let end = text.len() - marker.len();
            self.present(&text[..end], plain_kind, &mut events)?;
            let kind = if marker == "｜DSML｜" && self.call.as_ref().is_some_and(|call| call.literal_quoted) {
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

fn validate_arguments(arguments: &str) -> Result<()> {
    struct Arguments;
    impl<'de> Visitor<'de> for Arguments {
        type Value = ();
        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("a tool argument object with nonempty, unique keys")
        }
        fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> std::result::Result<(), M::Error> {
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
        collections::{HashMap, HashSet},
        fmt,
        sync::Arc,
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
        vocab_size: usize,
        declared_params: Arc<HashMap<String, Vec<String>>>,
        closed_schema_tools: Arc<HashSet<String>>,
        think_end_tokens: Vec<u32>,
        dsml_tokens: Vec<u32>,
        delims: DsmlDelimiters,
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

    fn earliest_tag<'a>(haystack: &str, tags: &[&'a str]) -> Option<(usize, usize, &'a str)> {
        let mut best: Option<(usize, usize, &'a str)> = None;
        for (idx, &needle) in tags.iter().enumerate() {
            if let Some(pos) = haystack.find(needle) {
                match best {
                    Some((bpos, _, _)) if bpos <= pos => {}
                    _ => best = Some((pos, idx, needle)),
                }
            }
        }
        best
    }

    impl DsmlParameterGuard {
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
            let delims = DsmlDelimiters::new(spaced, !dsml_tokens.is_empty());
            let in_reasoning = start == OutputStart::Reasoning;
            let state = if start == OutputStart::ToolBody {
                GuardState::InCalls
            } else {
                GuardState::OutsideCalls
            };
            Self {
                tok_env,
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

        fn remaining_closed_declared(&self, tool_name: &str, seen_keys: &[String]) -> Vec<String> {
            if !self.closed_schema_tools.contains(tool_name) {
                return Vec::new();
            }
            let Some(params) = self.declared_params.get(tool_name) else {
                return Vec::new();
            };
            params
                .iter()
                .filter(|k| !seen_keys.iter().any(|seen| seen == *k))
                .cloned()
                .collect()
        }

        fn build_single_token_exclusion_mask(&self, rejected_token: u32) -> Option<Vec<i32>> {
            let trie = self.tok_env.tok_trie();
            let trie_vocab = trie.vocab_size().min(self.vocab_size);
            let mut mask = full_trie_vocab_mask(trie_vocab, self.vocab_size);
            if (rejected_token as usize) < trie_vocab {
                mask[rejected_token as usize / 32] &= !(1i32 << (rejected_token as usize % 32));
            }
            mask.iter().any(|&w| w != 0).then_some(mask)
        }

        fn build_param_name_mask(
            &self,
            key_buf: &str,
            pending_utf8: &[u8],
            seen_keys: &[String],
            remaining_closed: &[String],
            rejected_token: u32,
        ) -> Option<Vec<i32>> {
            let trie = self.tok_env.tok_trie();
            let trie_vocab = trie.vocab_size().min(self.vocab_size);
            let words = self.vocab_size.div_ceil(32);

            // For closed-schema tools (`additionalProperties: false`), restrict strictly to
            // tokens that complete or advance toward an unseen declared parameter name.
            if pending_utf8.is_empty() && !remaining_closed.is_empty() {
                let matching_suffixes: Vec<&str> = remaining_closed
                    .iter()
                    .filter_map(|k| k.strip_prefix(key_buf))
                    .collect();
                if !matching_suffixes.is_empty() {
                    let mut mask = vec![0i32; words];
                    let mut allowed = 0usize;
                    for tid in 0..trie_vocab {
                        if tid as u32 == rejected_token {
                            continue;
                        }
                        let piece_bytes = token_text_bytes(trie, tid as u32);
                        let Ok(piece) = std::str::from_utf8(piece_bytes) else {
                            continue;
                        };
                        if piece.is_empty() {
                            continue;
                        }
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
            let mut mask = full_trie_vocab_mask(trie_vocab, self.vocab_size);
            let mut scratch = Vec::with_capacity(pending_utf8.len() + 32);
            for tid in 0..trie_vocab {
                let forbid = if tid as u32 == rejected_token {
                    true
                } else {
                    let piece_bytes = token_text_bytes(trie, tid as u32);
                    let decoded_opt: Option<&str> = if pending_utf8.is_empty() {
                        std::str::from_utf8(piece_bytes).ok()
                    } else {
                        scratch.clear();
                        scratch.extend_from_slice(pending_utf8);
                        scratch.extend_from_slice(piece_bytes);
                        std::str::from_utf8(&scratch).ok()
                    };
                    if let Some(piece) = decoded_opt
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
        }

        fn build_attr_opening_mask(
            &self,
            attr_buf: &str,
            pending_utf8: &[u8],
            seen_keys: &[String],
            remaining_closed: &[String],
            is_closed: bool,
            rejected_token: u32,
        ) -> Option<Vec<i32>> {
            let trie = self.tok_env.tok_trie();
            let trie_vocab = trie.vocab_size().min(self.vocab_size);
            let mut mask = full_trie_vocab_mask(trie_vocab, self.vocab_size);
            let mut scratch = Vec::with_capacity(attr_buf.len() + pending_utf8.len() + 32);
            let enforce_closed = is_closed && !remaining_closed.is_empty();
            for tid in 0..trie_vocab {
                let forbid = if tid as u32 == rejected_token {
                    true
                } else {
                    let piece_bytes = token_text_bytes(trie, tid as u32);
                    scratch.clear();
                    scratch.extend_from_slice(attr_buf.as_bytes());
                    scratch.extend_from_slice(pending_utf8);
                    scratch.extend_from_slice(piece_bytes);
                    if let Ok(combined) = std::str::from_utf8(&scratch)
                        && let Some(val_start) = find_name_attr_value_start(combined)
                    {
                        let after = &combined[val_start..];
                        if let Some(q) = after.find('"') {
                            let key = &after[..q];
                            key.is_empty()
                                || seen_keys.iter().any(|k| k == key)
                                || (enforce_closed && !remaining_closed.iter().any(|r| r == key))
                        } else if enforce_closed && !after.is_empty() {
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
        }

        fn build_exhausted_wait_tag_mask(
            &self,
            pre_tail: &[u8],
            pending_utf8: &[u8],
            rejected_token: u32,
        ) -> Option<Vec<i32>> {
            let trie = self.tok_env.tok_trie();
            let trie_vocab = trie.vocab_size().min(self.vocab_size);
            let use_sentinel = !self.dsml_tokens.is_empty();
            let mut mask = full_trie_vocab_mask(trie_vocab, self.vocab_size);
            let mut scratch = Vec::with_capacity(pre_tail.len() + pending_utf8.len() + 32);
            let tags = [
                self.delims.calls_close.as_str(),
                self.delims.invoke_close.as_str(),
                self.delims.param_open_prefix.as_str(),
            ];
            for tid in 0..trie_vocab {
                let tid_u32 = tid as u32;
                let forbid = if tid_u32 == rejected_token {
                    true
                } else {
                    scratch.clear();
                    scratch.extend_from_slice(pre_tail);
                    if self.dsml_tokens.contains(&tid_u32) {
                        scratch.extend_from_slice(DSML_SENTINEL.as_bytes());
                    } else {
                        let piece_bytes = token_text_bytes(trie, tid_u32);
                        scratch.extend_from_slice(pending_utf8);
                        if use_sentinel && piece_bytes.contains(&DSML_SENTINEL_BYTE) {
                            scratch.extend(piece_bytes.iter().map(|&b| {
                                if b == DSML_SENTINEL_BYTE { b' ' } else { b }
                            }));
                        } else {
                            scratch.extend_from_slice(piece_bytes);
                        }
                    }
                    let view = String::from_utf8_lossy(&scratch);
                    matches!(earliest_tag(&view, &tags), Some((_, 2, _)))
                };
                if forbid {
                    mask[tid / 32] &= !(1i32 << (tid % 32));
                }
            }
            mask.iter().any(|&w| w != 0).then_some(mask)
        }

        /// Checks one candidate generated token BEFORE publication. Returns
        /// `TmlGuardDecision::Allow` on the fast path or `MaskSingleStep` / `Terminate` when a
        /// token would complete an empty or duplicate DSML parameter name.
        ///
        /// On `MaskSingleStep`, all state/buffer mutations from this candidate token are rolled
        /// back (retaining only the incremented `interventions` count) so the guard remains
        /// synchronized with the rolled-back generation stream.
        pub(crate) fn check(&mut self, token: u32) -> TmlGuardDecision {
            let is_dsml_control = self.dsml_tokens.contains(&token);
            let is_think_end = self.think_end_tokens.contains(&token);
            let owned_bytes = {
                let trie = self.tok_env.tok_trie();
                if token as usize >= trie.vocab_size() {
                    return TmlGuardDecision::Allow;
                }
                token_text_bytes(trie, token).to_vec()
            };

            // While reasoning is open, remain completely inactive until `</think>` closes it.
            if self.in_reasoning {
                if !self.think_end_tokens.is_empty() {
                    if is_think_end {
                        self.in_reasoning = false;
                        self.tail.clear();
                        self.utf8_buf.clear();
                    }
                    return TmlGuardDecision::Allow;
                }
                let decoded = decode_utf8_stream(&mut self.utf8_buf, &owned_bytes);
                if !decoded.is_empty() {
                    push_tail(&mut self.tail, decoded.as_bytes());
                    let tail_str = String::from_utf8_lossy(&self.tail);
                    if let Some(pos) = tail_str.find(super::CONTROL_MARKERS[0]) {
                        let after = tail_str[pos + super::CONTROL_MARKERS[0].len()..].to_owned();
                        self.in_reasoning = false;
                        self.tail.clear();
                        if !after.is_empty() {
                            push_tail_sanitized(
                                &mut self.tail,
                                after.as_bytes(),
                                !self.dsml_tokens.is_empty(),
                            );
                        }
                    }
                }
                return TmlGuardDecision::Allow;
            }

            // Fast path outside any calls envelope: scan rolling tail for `calls_open` without
            // snapshotting heap state unless the calls envelope actually opens on this token.
            if matches!(self.state, GuardState::OutsideCalls) {
                let use_sentinel = !self.dsml_tokens.is_empty();
                let pre_tail = self.tail.clone();
                let pre_utf8 = self.utf8_buf.clone();
                if is_dsml_control {
                    self.utf8_buf.clear();
                    push_tail(&mut self.tail, DSML_SENTINEL.as_bytes());
                } else {
                    let decoded = decode_utf8_stream(&mut self.utf8_buf, &owned_bytes);
                    if !decoded.is_empty() {
                        push_tail_sanitized(&mut self.tail, decoded.as_bytes(), use_sentinel);
                    }
                }
                let tail_owned = String::from_utf8_lossy(&self.tail).into_owned();
                if let Some(pos) = tail_owned.find(&self.delims.calls_open) {
                    let rest = tail_owned[pos + self.delims.calls_open.len()..].to_owned();
                    self.tail.clear();
                    self.state = GuardState::InCalls;
                    if !rest.is_empty() {
                        let decision = self.process_in_calls(&rest, token, true, &pre_utf8);
                        if matches!(decision, TmlGuardDecision::MaskSingleStep(_)) {
                            self.state = GuardState::OutsideCalls;
                            self.tail = pre_tail;
                            self.utf8_buf = pre_utf8;
                        }
                        return decision;
                    }
                }
                return TmlGuardDecision::Allow;
            }

            // Snapshot pre-token state so any `MaskSingleStep` rolls back transactionally.
            let pre_state = self.state.clone();
            let pre_tail = self.tail.clone();
            let pre_utf8 = self.utf8_buf.clone();
            let use_sentinel = !self.dsml_tokens.is_empty();

            let piece = if is_dsml_control {
                self.utf8_buf.clear();
                DSML_SENTINEL.to_owned()
            } else {
                let decoded = decode_utf8_stream(&mut self.utf8_buf, &owned_bytes);
                if decoded.is_empty() {
                    return TmlGuardDecision::Allow;
                }
                if use_sentinel && decoded.contains(DSML_SENTINEL) {
                    decoded.replace(DSML_SENTINEL, " ")
                } else {
                    decoded
                }
            };

            let decision = match self.state {
                GuardState::OutsideCalls => unreachable!(),
                GuardState::InCalls => self.process_in_calls(&piece, token, false, &pre_utf8),
                GuardState::InInvokeHeader { .. } => {
                    self.process_in_invoke_header(&piece, token, false, &pre_utf8)
                }
                GuardState::InInvoke { .. } => {
                    self.process_in_invoke(&piece, token, false, &pre_utf8)
                }
            };

            if matches!(decision, TmlGuardDecision::MaskSingleStep(_)) {
                self.state = pre_state;
                self.tail = pre_tail;
                self.utf8_buf = pre_utf8;
            }
            decision
        }

        fn process_in_calls(
            &mut self,
            piece: &str,
            token: u32,
            crossed_boundary: bool,
            pre_utf8: &[u8],
        ) -> TmlGuardDecision {
            push_tail(&mut self.tail, piece.as_bytes());
            let tail_owned = String::from_utf8_lossy(&self.tail).into_owned();
            let tags = [
                self.delims.calls_close.as_str(),
                self.delims.invoke_open.as_str(),
            ];
            let Some((pos, which, needle)) = earliest_tag(&tail_owned, &tags) else {
                return TmlGuardDecision::Allow;
            };
            let rest = tail_owned[pos + needle.len()..].to_owned();
            self.tail.clear();
            if which == 0 {
                // `calls_close`
                self.state = GuardState::OutsideCalls;
                if !rest.is_empty() {
                    push_tail(&mut self.tail, rest.as_bytes());
                }
                return TmlGuardDecision::Allow;
            }
            // `invoke_open`
            self.state = GuardState::InInvokeHeader { buf: String::new() };
            if !rest.is_empty() {
                return self.process_in_invoke_header(&rest, token, true, pre_utf8);
            }
            let _ = crossed_boundary;
            TmlGuardDecision::Allow
        }

        fn process_in_invoke_header(
            &mut self,
            piece: &str,
            token: u32,
            crossed_boundary: bool,
            pre_utf8: &[u8],
        ) -> TmlGuardDecision {
            let GuardState::InInvokeHeader { buf } = &mut self.state else {
                return TmlGuardDecision::Allow;
            };
            buf.push_str(piece);
            if buf.len() > 512 {
                self.state = GuardState::InCalls;
                self.tail.clear();
                return TmlGuardDecision::Allow;
            }
            if let Some(gt) = buf.find('>') {
                let tool_name = extract_name_attr(&buf[..gt]);
                let after = buf[gt + 1..].to_owned();
                self.state = GuardState::InInvoke {
                    tool_name,
                    seen_keys: Vec::new(),
                    sub: ParamSubState::WaitTag,
                };
                if !after.is_empty() {
                    return self.process_in_invoke(&after, token, true, pre_utf8);
                }
            }
            let _ = crossed_boundary;
            TmlGuardDecision::Allow
        }

        fn process_in_invoke(
            &mut self,
            piece: &str,
            token: u32,
            mut crossed_boundary: bool,
            pre_utf8: &[u8],
        ) -> TmlGuardDecision {
            let mut rest = piece.to_owned();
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
                        let closed_exhausted =
                            self.closed_schema_tools.contains(tool_name.as_str())
                                && self.declared_params.get(tool_name.as_str()).is_none_or(
                                    |params| {
                                        !params
                                            .iter()
                                            .any(|k| !seen_keys.iter().any(|seen| seen == k))
                                    },
                                );
                        let pre_wait_tail = if closed_exhausted && !crossed_boundary {
                            Some(self.tail.clone())
                        } else {
                            None
                        };
                        push_tail(&mut self.tail, rest.as_bytes());
                        let tail_owned = String::from_utf8_lossy(&self.tail).into_owned();
                        let tags = [
                            self.delims.calls_close.as_str(),
                            self.delims.invoke_close.as_str(),
                            if closed_exhausted {
                                self.delims.param_open_prefix.as_str()
                            } else {
                                self.delims.param_open.as_str()
                            },
                        ];
                        let Some((pos, which, needle)) = earliest_tag(&tail_owned, &tags) else {
                            return TmlGuardDecision::Allow;
                        };
                        let after = tail_owned[pos + needle.len()..].to_owned();
                        self.tail.clear();
                        match which {
                            0 => {
                                // `calls_close`
                                self.state = GuardState::OutsideCalls;
                                if !after.is_empty() {
                                    push_tail(&mut self.tail, after.as_bytes());
                                }
                                return TmlGuardDecision::Allow;
                            }
                            1 => {
                                // `invoke_close`
                                self.state = GuardState::InCalls;
                                if !after.is_empty() {
                                    return self.process_in_calls(&after, token, true, pre_utf8);
                                }
                                return TmlGuardDecision::Allow;
                            }
                            _ if closed_exhausted => {
                                if self.interventions >= MAX_INTERVENTIONS {
                                    return TmlGuardDecision::Terminate;
                                }
                                let mask = if crossed_boundary {
                                    self.build_single_token_exclusion_mask(token)
                                } else {
                                    self.build_exhausted_wait_tag_mask(
                                        pre_wait_tail.as_deref().unwrap_or(&[]),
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
                                *sub = ParamSubState::InParamAttr { buf: String::new() };
                                crossed_boundary = true;
                                rest = after;
                            }
                        }
                    }
                    ParamSubState::InParamAttr { buf } => {
                        let prev_buf = buf.clone();
                        let combined = format!("{prev_buf}{rest}");
                        if let Some(val_start) = find_name_attr_value_start(&combined) {
                            let after_quote = &combined[val_start..];
                            let is_closed = self.closed_schema_tools.contains(tool_name.as_str());
                            if let Some(q) = after_quote.find('"') {
                                let key = &after_quote[..q];
                                if key.len() > MAX_KEY_BYTES {
                                    *sub = ParamSubState::InParamBody { depth: 1 };
                                    return TmlGuardDecision::Allow;
                                }
                                let remaining_closed = if is_closed {
                                    self.declared_params
                                        .get(tool_name.as_str())
                                        .map(|params| {
                                            params
                                                .iter()
                                                .filter(|k| {
                                                    !seen_keys.iter().any(|seen| seen == *k)
                                                })
                                                .cloned()
                                                .collect::<Vec<_>>()
                                        })
                                        .unwrap_or_default()
                                } else {
                                    Vec::new()
                                };
                                let closed_undeclared = is_closed
                                    && !remaining_closed.is_empty()
                                    && !remaining_closed.iter().any(|r| r == key);
                                if key.is_empty()
                                    || seen_keys.iter().any(|k| k == key)
                                    || closed_undeclared
                                {
                                    if self.interventions >= MAX_INTERVENTIONS {
                                        return TmlGuardDecision::Terminate;
                                    }
                                    let seen_clone = seen_keys.clone();
                                    let mask = if crossed_boundary {
                                        self.build_single_token_exclusion_mask(token)
                                    } else {
                                        self.build_attr_opening_mask(
                                            &prev_buf,
                                            pre_utf8,
                                            &seen_clone,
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
                                seen_keys.push(key.to_owned());
                                let tail_after = after_quote[q + 1..].to_owned();
                                *sub = ParamSubState::InParamBody { depth: 1 };
                                crossed_boundary = true;
                                rest = tail_after;
                                continue;
                            }
                            let key_prefix = after_quote.to_owned();
                            if key_prefix.len() > MAX_KEY_BYTES {
                                *sub = ParamSubState::WaitTag;
                                return TmlGuardDecision::Allow;
                            }
                            if is_closed && !key_prefix.is_empty() {
                                let remaining_closed = self
                                    .declared_params
                                    .get(tool_name.as_str())
                                    .map(|params| {
                                        params
                                            .iter()
                                            .filter(|k| !seen_keys.iter().any(|seen| seen == *k))
                                            .cloned()
                                            .collect::<Vec<_>>()
                                    })
                                    .unwrap_or_default();
                                if !remaining_closed.is_empty()
                                    && !remaining_closed.iter().any(|r| r.starts_with(&key_prefix))
                                {
                                    if self.interventions >= MAX_INTERVENTIONS {
                                        return TmlGuardDecision::Terminate;
                                    }
                                    let seen_clone = seen_keys.clone();
                                    let mask = if crossed_boundary {
                                        self.build_single_token_exclusion_mask(token)
                                    } else {
                                        self.build_attr_opening_mask(
                                            &prev_buf,
                                            pre_utf8,
                                            &seen_clone,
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
                            }
                            *sub = ParamSubState::InParamName {
                                key_buf: key_prefix,
                            };
                            return TmlGuardDecision::Allow;
                        }
                        if combined.contains('>') || combined.len() > MAX_KEY_BYTES {
                            *sub = ParamSubState::InParamBody { depth: 1 };
                            return TmlGuardDecision::Allow;
                        }
                        *buf = combined;
                        return TmlGuardDecision::Allow;
                    }
                    ParamSubState::InParamName { key_buf } => {
                        let is_closed = self.closed_schema_tools.contains(tool_name.as_str());
                        if let Some(q) = rest.find('"') {
                            let candidate = format!("{key_buf}{}", &rest[..q]);
                            if candidate.len() > MAX_KEY_BYTES {
                                *sub = ParamSubState::WaitTag;
                                return TmlGuardDecision::Allow;
                            }
                            let remaining_closed = if is_closed {
                                self.declared_params
                                    .get(tool_name.as_str())
                                    .map(|params| {
                                        params
                                            .iter()
                                            .filter(|k| !seen_keys.iter().any(|seen| seen == *k))
                                            .cloned()
                                            .collect::<Vec<_>>()
                                    })
                                    .unwrap_or_default()
                            } else {
                                Vec::new()
                            };
                            let closed_undeclared = is_closed
                                && !remaining_closed.is_empty()
                                && !remaining_closed.iter().any(|r| r == &candidate);
                            if candidate.is_empty()
                                || seen_keys.iter().any(|k| k == &candidate)
                                || closed_undeclared
                            {
                                if self.interventions >= MAX_INTERVENTIONS {
                                    return TmlGuardDecision::Terminate;
                                }
                                let kb = key_buf.clone();
                                let seen_clone = seen_keys.clone();
                                let mask = if crossed_boundary {
                                    self.build_single_token_exclusion_mask(token)
                                } else {
                                    self.build_param_name_mask(
                                        &kb,
                                        pre_utf8,
                                        &seen_clone,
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
                            seen_keys.push(candidate);
                            let after = rest[q + 1..].to_owned();
                            *sub = ParamSubState::InParamBody { depth: 1 };
                            crossed_boundary = true;
                            rest = after;
                            continue;
                        }
                        let next_len = key_buf.len() + rest.len();
                        if next_len > MAX_KEY_BYTES
                            || rest.contains('<')
                            || rest.contains('>')
                            || rest.contains('\n')
                        {
                            *sub = ParamSubState::WaitTag;
                            return TmlGuardDecision::Allow;
                        }
                        let next_buf = format!("{key_buf}{rest}");
                        if is_closed {
                            let kb = key_buf.clone();
                            let seen_clone = seen_keys.clone();
                            let tool_clone = tool_name.clone();
                            let remaining_closed =
                                self.remaining_closed_declared(&tool_clone, &seen_clone);
                            if !remaining_closed.is_empty()
                                && !remaining_closed.iter().any(|r| r.starts_with(&next_buf))
                            {
                                if self.interventions >= MAX_INTERVENTIONS {
                                    return TmlGuardDecision::Terminate;
                                }
                                let mask = if crossed_boundary {
                                    self.build_single_token_exclusion_mask(token)
                                } else {
                                    self.build_param_name_mask(
                                        &kb,
                                        pre_utf8,
                                        &seen_clone,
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
                        if let GuardState::InInvoke {
                            sub: ParamSubState::InParamName { key_buf },
                            ..
                        } = &mut self.state
                        {
                            *key_buf = next_buf;
                        }
                        return TmlGuardDecision::Allow;
                    }
                    ParamSubState::InParamBody { depth } => {
                        push_tail(&mut self.tail, rest.as_bytes());
                        let mut view = String::from_utf8_lossy(&self.tail).into_owned();
                        let mut consumed = 0usize;
                        let tags = [
                            self.delims.calls_close.as_str(),
                            self.delims.invoke_close.as_str(),
                            self.delims.param_open.as_str(),
                            self.delims.param_close.as_str(),
                        ];
                        loop {
                            let slice = &view[consumed..];
                            let Some((pos, which, needle)) = earliest_tag(slice, &tags) else {
                                break;
                            };
                            consumed += pos + needle.len();
                            match which {
                                0 => {
                                    // `calls_close` overrides any unclosed nested parameter tags.
                                    let leftover = view[consumed..].to_owned();
                                    self.tail.clear();
                                    self.state = GuardState::OutsideCalls;
                                    if !leftover.is_empty() {
                                        push_tail(&mut self.tail, leftover.as_bytes());
                                    }
                                    return TmlGuardDecision::Allow;
                                }
                                1 => {
                                    // `invoke_close` resets parameter depth cleanly.
                                    let leftover = view[consumed..].to_owned();
                                    self.tail.clear();
                                    self.state = GuardState::InCalls;
                                    if !leftover.is_empty() {
                                        return self.process_in_calls(
                                            &leftover, token, true, pre_utf8,
                                        );
                                    }
                                    return TmlGuardDecision::Allow;
                                }
                                2 => {
                                    // `param_open`
                                    *depth = depth.saturating_add(1);
                                }
                                _ => {
                                    // `param_close`
                                    *depth = depth.saturating_sub(1);
                                    if *depth == 0 {
                                        let leftover = view[consumed..].to_owned();
                                        self.tail.clear();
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
                            view.drain(..consumed);
                            self.tail = view.into_bytes();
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
}
