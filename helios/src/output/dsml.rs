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
    use std::{collections::HashMap, fmt, sync::Arc};

    use llguidance::toktrie::{TokEnv, TokTrie};

    use crate::output::tml::TmlGuardDecision;

    const MAX_INTERVENTIONS: u8 = 16;
    const TAIL_LIMIT: usize = 64;
    const MAX_KEY_BYTES: usize = 256;

    const INVOKE_OPENS: &[&str] = &["<｜DSML｜ invoke", "<｜DSML｜invoke"];
    const INVOKE_CLOSES: &[&str] = &["</｜DSML｜ invoke>", "</｜DSML｜invoke>"];
    const PARAM_OPENS: &[&str] = &["<｜DSML｜ parameter", "<｜DSML｜parameter"];
    const PARAM_CLOSES: &[&str] = &["</｜DSML｜ parameter>", "</｜DSML｜parameter>"];

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum ParamSubState {
        WaitTag,
        InParamAttr { buf: String },
        InParamName { key_buf: String },
        InParamBody { depth: usize },
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum GuardState {
        Outside,
        InInvokeHeader {
            buf: String,
        },
        InInvoke {
            tool_name: String,
            seen_keys: Vec<String>,
            sub: ParamSubState,
        },
    }

    /// Lazy zero-DMA-outside-invoke DSML parameter guard for unconstrained requests.
    ///
    /// Keeps normal reasoning, text, and valid tool calls completely unconstrained
    /// (`grammar_constrained = false`, preserving full split speculation), and intervenes
    /// with a single-step vocabulary bitmask only if the model attempts to emit an empty or
    /// duplicate `<｜DSML｜ parameter name="...">` inside an active `<｜DSML｜ invoke>` block.
    #[derive(Clone)]
    pub(crate) struct DsmlParameterGuard {
        tok_env: TokEnv,
        vocab_size: usize,
        declared_params: Arc<HashMap<String, Vec<String>>>,
        state: GuardState,
        tail: Vec<u8>,
        interventions: u8,
    }

    impl fmt::Debug for DsmlParameterGuard {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("DsmlParameterGuard")
                .field("vocab_size", &self.vocab_size)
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

    fn extract_name_attr(header: &str) -> String {
        let Some(pos) = header.find("name=\"") else {
            return String::new();
        };
        let after = &header[pos + 6..];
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

    fn find_any<'a>(haystack: &str, needles: &'a [&'a str]) -> Option<(usize, &'a str)> {
        let mut best: Option<(usize, &'a str)> = None;
        for &needle in needles {
            if let Some(pos) = haystack.find(needle) {
                match best {
                    Some((bpos, _)) if bpos <= pos => {}
                    _ => best = Some((pos, needle)),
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
        ) -> Self {
            Self {
                tok_env,
                vocab_size,
                declared_params: Arc::new(declared_params),
                state: GuardState::Outside,
                tail: Vec::with_capacity(TAIL_LIMIT),
                interventions: 0,
            }
        }

        fn remaining_declared(&self, tool_name: &str, seen_keys: &[String]) -> Vec<String> {
            let Some(params) = self.declared_params.get(tool_name) else {
                return Vec::new();
            };
            params
                .iter()
                .filter(|k| !seen_keys.iter().any(|seen| seen == *k))
                .cloned()
                .collect()
        }

        fn build_param_name_mask(
            &self,
            key_buf: &str,
            seen_keys: &[String],
            remaining: &[String],
            rejected_token: u32,
        ) -> Option<Vec<i32>> {
            let trie = self.tok_env.tok_trie();
            let trie_vocab = trie.vocab_size().min(self.vocab_size);
            let words = self.vocab_size.div_ceil(32);

            // First try restricting strictly to tokens that advance toward an unseen declared
            // parameter name for this tool.
            let matching_suffixes: Vec<&str> = remaining
                .iter()
                .filter_map(|k| k.strip_prefix(key_buf))
                .filter(|s| !s.is_empty())
                .collect();
            if !matching_suffixes.is_empty() {
                let mut mask = vec![0i32; words];
                let mut allowed = 0usize;
                for tid in 0..trie_vocab {
                    if tid as u32 == rejected_token {
                        continue;
                    }
                    let Ok(piece) = std::str::from_utf8(token_text_bytes(trie, tid as u32)) else {
                        continue;
                    };
                    if piece.is_empty() {
                        continue;
                    }
                    let ok = if let Some(q) = piece.find('"') {
                        let before = &piece[..q];
                        matching_suffixes.contains(&before)
                    } else {
                        matching_suffixes.iter().any(|s| s.starts_with(piece))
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

            // Fallback: allow all tokens except `rejected_token` and any token that closes
            // an empty or already-seen parameter name.
            let mut mask = vec![-1i32; words];
            let trailing_bits = self.vocab_size % 32;
            if trailing_bits != 0 {
                mask[words - 1] = (1u32 << trailing_bits).wrapping_sub(1) as i32;
            }
            for tid in 0..trie_vocab {
                let forbid = if tid as u32 == rejected_token {
                    true
                } else if let Ok(piece) = std::str::from_utf8(token_text_bytes(trie, tid as u32)) {
                    if let Some(q) = piece.find('"') {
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
                } else {
                    false
                };
                if forbid {
                    mask[tid / 32] &= !(1i32 << (tid % 32));
                }
            }
            if mask.iter().any(|&w| w != 0) {
                Some(mask)
            } else {
                None
            }
        }

        fn build_attr_opening_mask(
            &self,
            attr_buf: &str,
            seen_keys: &[String],
            rejected_token: u32,
        ) -> Option<Vec<i32>> {
            let trie = self.tok_env.tok_trie();
            let trie_vocab = trie.vocab_size().min(self.vocab_size);
            let words = self.vocab_size.div_ceil(32);
            let mut mask = vec![-1i32; words];
            let trailing_bits = self.vocab_size % 32;
            if trailing_bits != 0 {
                mask[words - 1] = (1u32 << trailing_bits).wrapping_sub(1) as i32;
            }
            for tid in 0..trie_vocab {
                let forbid = if tid as u32 == rejected_token {
                    true
                } else if let Ok(piece) = std::str::from_utf8(token_text_bytes(trie, tid as u32)) {
                    let combined = format!("{attr_buf}{piece}");
                    if let Some(pos) = combined.find("name=\"") {
                        let after = &combined[pos + 6..];
                        if let Some(q) = after.find('"') {
                            let key = &after[..q];
                            key.is_empty() || seen_keys.iter().any(|k| k == key)
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                };
                if forbid {
                    mask[tid / 32] &= !(1i32 << (tid % 32));
                }
            }
            if mask.iter().any(|&w| w != 0) {
                Some(mask)
            } else {
                None
            }
        }

        /// Checks one candidate generated token BEFORE publication. Returns
        /// `TmlGuardDecision::Allow` on the fast path or `MaskSingleStep` / `Terminate` when a
        /// token would complete an empty or duplicate DSML parameter name.
        pub(crate) fn check(&mut self, token: u32) -> TmlGuardDecision {
            let owned_bytes = {
                let trie = self.tok_env.tok_trie();
                if token as usize >= trie.vocab_size() {
                    return TmlGuardDecision::Allow;
                }
                token_text_bytes(trie, token).to_vec()
            };
            let Ok(piece) = std::str::from_utf8(&owned_bytes) else {
                push_tail(&mut self.tail, &owned_bytes);
                return TmlGuardDecision::Allow;
            };

            // Fast path when outside any invoke: scan rolling tail for invoke open tag.
            if matches!(self.state, GuardState::Outside) {
                push_tail(&mut self.tail, &owned_bytes);
                if let Ok(tail_str) = std::str::from_utf8(&self.tail)
                    && let Some((pos, needle)) = find_any(tail_str, INVOKE_OPENS)
                {
                    let rest = tail_str[pos + needle.len()..].to_owned();
                    self.tail.clear();
                    if let Some(gt) = rest.find('>') {
                        let tool_name = extract_name_attr(&rest[..gt]);
                        let after = rest[gt + 1..].to_owned();
                        self.state = GuardState::InInvoke {
                            tool_name,
                            seen_keys: Vec::new(),
                            sub: ParamSubState::WaitTag,
                        };
                        if !after.is_empty() {
                            return self.process_in_invoke(&after, token);
                        }
                    } else {
                        self.state = GuardState::InInvokeHeader { buf: rest };
                    }
                }
                return TmlGuardDecision::Allow;
            }

            if let GuardState::InInvokeHeader { buf } = &mut self.state {
                buf.push_str(piece);
                if buf.len() > 512 {
                    self.state = GuardState::Outside;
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
                        return self.process_in_invoke(&after, token);
                    }
                }
                return TmlGuardDecision::Allow;
            }

            self.process_in_invoke(piece, token)
        }

        fn process_in_invoke(&mut self, piece: &str, token: u32) -> TmlGuardDecision {
            let mut rest = piece;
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
                        push_tail(&mut self.tail, rest.as_bytes());
                        let tail_owned = String::from_utf8_lossy(&self.tail).into_owned();
                        if let Some((cpos, cneedle)) = find_any(&tail_owned, INVOKE_CLOSES) {
                            let param_before = find_any(&tail_owned[..cpos], PARAM_OPENS);
                            if param_before.is_none() {
                                let after_len = tail_owned.len() - (cpos + cneedle.len());
                                self.state = GuardState::Outside;
                                self.tail.clear();
                                if after_len > 0 && after_len <= rest.len() {
                                    let tail_slice = &rest[rest.len() - after_len..];
                                    push_tail(&mut self.tail, tail_slice.as_bytes());
                                }
                                return TmlGuardDecision::Allow;
                            }
                        }
                        if let Some((ppos, pneedle)) = find_any(&tail_owned, PARAM_OPENS) {
                            let after = tail_owned[ppos + pneedle.len()..].to_owned();
                            self.tail.clear();
                            *sub = ParamSubState::InParamAttr { buf: String::new() };
                            if after.is_empty() {
                                return TmlGuardDecision::Allow;
                            }
                            // Re-enter loop with the remaining bytes after the open tag.
                            return self.process_in_invoke(&after, token);
                        }
                        return TmlGuardDecision::Allow;
                    }
                    ParamSubState::InParamAttr { buf } => {
                        let prev_buf = buf.clone();
                        let combined = format!("{prev_buf}{rest}");
                        if let Some(pos) = combined.find("name=\"") {
                            let after_quote = &combined[pos + 6..];
                            if let Some(q) = after_quote.find('"') {
                                let key = &after_quote[..q];
                                if key.is_empty() || seen_keys.iter().any(|k| k == key) {
                                    if self.interventions >= MAX_INTERVENTIONS {
                                        return TmlGuardDecision::Terminate;
                                    }
                                    let seen_clone = seen_keys.clone();
                                    let mask = self.build_attr_opening_mask(
                                        &prev_buf,
                                        &seen_clone,
                                        token,
                                    );
                                    self.interventions += 1;
                                    return mask.map_or(
                                        TmlGuardDecision::Terminate,
                                        TmlGuardDecision::MaskSingleStep,
                                    );
                                }
                                seen_keys.push(key.to_owned());
                                let tail_after = after_quote[q + 1..].to_owned();
                                *sub = ParamSubState::InParamBody { depth: 1 };
                                if !tail_after.is_empty() {
                                    return self.process_in_invoke(&tail_after, token);
                                }
                                return TmlGuardDecision::Allow;
                            }
                            let key_prefix = after_quote.to_owned();
                            *sub = ParamSubState::InParamName {
                                key_buf: key_prefix,
                            };
                            return TmlGuardDecision::Allow;
                        }
                        if combined.contains('>') || combined.len() > 256 {
                            *sub = ParamSubState::InParamBody { depth: 1 };
                            return TmlGuardDecision::Allow;
                        }
                        *buf = combined;
                        return TmlGuardDecision::Allow;
                    }
                    ParamSubState::InParamName { key_buf } => {
                        if let Some(q) = rest.find('"') {
                            let candidate = format!("{key_buf}{}", &rest[..q]);
                            if candidate.is_empty() || seen_keys.iter().any(|k| k == &candidate) {
                                if self.interventions >= MAX_INTERVENTIONS {
                                    return TmlGuardDecision::Terminate;
                                }
                                let kb = key_buf.clone();
                                let seen_clone = seen_keys.clone();
                                let tool_clone = tool_name.clone();
                                let remaining = self.remaining_declared(&tool_clone, &seen_clone);
                                let mask = self.build_param_name_mask(
                                    &kb,
                                    &seen_clone,
                                    &remaining,
                                    token,
                                );
                                self.interventions += 1;
                                return mask.map_or(
                                    TmlGuardDecision::Terminate,
                                    TmlGuardDecision::MaskSingleStep,
                                );
                            }
                            seen_keys.push(candidate);
                            let after = &rest[q + 1..];
                            *sub = ParamSubState::InParamBody { depth: 1 };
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
                        if !seen_keys.is_empty() {
                            let kb = key_buf.clone();
                            let seen_clone = seen_keys.clone();
                            let tool_clone = tool_name.clone();
                            let remaining = self.remaining_declared(&tool_clone, &seen_clone);
                            if !remaining.is_empty()
                                && !remaining.iter().any(|r| r.starts_with(&next_buf))
                                && seen_clone.iter().any(|s| s.starts_with(&next_buf))
                            {
                                if self.interventions >= MAX_INTERVENTIONS {
                                    return TmlGuardDecision::Terminate;
                                }
                                if let Some(mask) = self.build_param_name_mask(
                                    &kb,
                                    &seen_clone,
                                    &remaining,
                                    token,
                                ) {
                                    self.interventions += 1;
                                    return TmlGuardDecision::MaskSingleStep(mask);
                                }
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
                        loop {
                            let slice = &view[consumed..];
                            let next_open = find_any(slice, PARAM_OPENS);
                            let next_close = find_any(slice, PARAM_CLOSES);
                            match (next_open, next_close) {
                                (Some((op, on)), Some((cp, _cn))) if op < cp => {
                                    *depth += 1;
                                    consumed += op + on.len();
                                }
                                (_, Some((cp, cn))) => {
                                    *depth = depth.saturating_sub(1);
                                    consumed += cp + cn.len();
                                    if *depth == 0 {
                                        let leftover = view[consumed..].to_owned();
                                        self.tail.clear();
                                        *sub = ParamSubState::WaitTag;
                                        if !leftover.is_empty() {
                                            return self.process_in_invoke(&leftover, token);
                                        }
                                        return TmlGuardDecision::Allow;
                                    }
                                }
                                (Some((op, on)), None) => {
                                    *depth += 1;
                                    consumed += op + on.len();
                                }
                                (None, None) => break,
                            }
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
        use std::collections::HashMap;
        use crate::output::tml::TmlGuardDecision;

        let tok = crate::grammar::tests::byte_tokenizer();
        let compiler =
            crate::grammar::GrammarCompiler::new(&tok, 320, &[256, 257], &[]).unwrap();
        let mut declared = HashMap::new();
        declared.insert(
            "edit".to_owned(),
            vec!["path".to_owned(), "old".to_owned(), "new".to_owned()],
        );
        let encode = |text: &str| -> Vec<u32> {
            text.as_bytes().iter().map(|&b| u32::from(b)).collect()
        };
        let mask_allows = |mask: &[i32], id: u32| -> bool {
            (mask[id as usize / 32] & (1i32 << (id as usize % 32))) != 0
        };

        // 1. Reasoning + valid multi-parameter call (with nested DSML parameter tag inside
        //    string value) must pass every token unconstrained with Allow.
        let mut guard = DsmlParameterGuard::new(compiler.tok_env(), 320, declared.clone());
        let valid = "reasoning</think><｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"edit\">\n\
            <｜DSML｜ parameter name=\"path\" string=\"true\">a<｜DSML｜ parameter name=\"path\">inner</｜DSML｜ parameter>.rs</｜DSML｜ parameter>\n\
            <｜DSML｜ parameter name=\"old\" string=\"true\">x</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n</｜DSML｜ calls>";
        for id in encode(valid) {
            assert_eq!(guard.check(id), TmlGuardDecision::Allow);
        }

        // 2. Duplicate parameter name (`path` emitted twice in one invoke) must be intercepted
        //    before publication with a MaskSingleStep forbidding the duplicate prefix/key while
        //    allowing unseen declared parameter prefixes (`o` for `old`, `n` for `new`).
        let mut dup_guard = DsmlParameterGuard::new(compiler.tok_env(), 320, declared.clone());
        let prefix = "<｜DSML｜ calls><｜DSML｜ invoke name=\"edit\">\
            <｜DSML｜ parameter name=\"path\" string=\"true\">a.rs</｜DSML｜ parameter>\
            <｜DSML｜ parameter name=\"";
        for id in encode(prefix) {
            assert_eq!(dup_guard.check(id), TmlGuardDecision::Allow);
        }
        // First byte 'p' starts already-seen "path" and matches no unseen declared parameter.
        match dup_guard.check(u32::from(b'p')) {
            TmlGuardDecision::MaskSingleStep(mask) => {
                assert!(!mask_allows(&mask, u32::from(b'p')));
                assert!(mask_allows(&mask, u32::from(b'o')));
                assert!(mask_allows(&mask, u32::from(b'n')));
            }
            other => panic!("expected MaskSingleStep on duplicate key prefix, got {other:?}"),
        }

        // 3. Empty parameter name (`name=""`) is also intercepted before publication.
        let mut empty_guard = DsmlParameterGuard::new(compiler.tok_env(), 320, HashMap::new());
        for id in encode("<｜DSML｜ calls><｜DSML｜ invoke name=\"free\"><｜DSML｜ parameter name=\"") {
            assert_eq!(empty_guard.check(id), TmlGuardDecision::Allow);
        }
        match empty_guard.check(u32::from(b'"')) {
            TmlGuardDecision::MaskSingleStep(mask) => {
                assert!(!mask_allows(&mask, u32::from(b'"')));
                assert!(mask_allows(&mask, u32::from(b'k')));
            }
            other => panic!("expected MaskSingleStep on empty parameter name, got {other:?}"),
        }
    }
}
