/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::Protocol;
use crate::{
    Result,
    output::{Event, Termination},
    server::{
        inference::{Tool, ToolChoice},
        logprobs::{push_json_string, push_u64},
        output::{Accumulator, Block, Change, ResponseOutput, drops_unfinished_call},
    },
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

fn push_thinking_signature(out: &mut String, text: &str) {
    let digest = Sha256::digest(text.as_bytes());
    let mut hex = [0u8; 64];
    for (i, &byte) in digest.iter().enumerate() {
        hex[i * 2] = HEX_LOWER[(byte >> 4) as usize];
        hex[i * 2 + 1] = HEX_LOWER[(byte & 0x0f) as usize];
    }
    out.push_str("flare-thinking-v1:");
    out.push_str(std::str::from_utf8(&hex).expect("ASCII hexadecimal SHA-256 digest"));
}

pub(super) fn thinking_signature(text: &str) -> String {
    let mut out = String::with_capacity("flare-thinking-v1:".len() + 64);
    push_thinking_signature(&mut out, text);
    out
}

fn responses_tool_entry(tool: &Tool) -> Value {
    let mut entry = if tool.custom {
        let format = match &tool.grammar {
            Some(grammar) => json!({
                "type": "grammar",
                "syntax": grammar.syntax,
                "definition": grammar.source,
            }),
            None => json!({"type": "text"}),
        };
        json!({
            "type": "custom",
            "name": tool.name,
            "format": format,
        })
    } else {
        json!({
            "type": "function",
            "name": tool.name,
            "parameters": if tool.declared_parameters {
                tool.parameters.clone()
            } else {
                Value::Null
            },
            "strict": tool.strict,
        })
    };
    if !tool.description.is_empty() {
        entry["description"] = json!(tool.description);
    }
    entry
}
fn build_responses_tools(tools: &[Tool]) -> Value {
    let mut out: Vec<Value> = Vec::new();
    let mut namespaces: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for tool in tools {
        let entry = responses_tool_entry(tool);
        if let Some(ns) = tool.namespace.as_deref() {
            if let Some(&index) = namespaces.get(ns) {
                out[index]["tools"].as_array_mut().unwrap().push(entry);
            } else {
                namespaces.insert(ns, out.len());
                out.push(json!({
                    "type": "namespace",
                    "name": ns,
                    "description": tool.namespace_description.as_deref().unwrap_or(""),
                    "tools": [entry],
                }));
            }
        } else {
            out.push(entry);
        }
    }
    Value::Array(out)
}

#[derive(Clone, Debug)]
pub(crate) struct Frame {
    pub event: Option<String>,
    data: Value,
    /// Pre-serialized JSON text for hot streaming frames, avoiding intermediate
    /// `serde_json::Value` DOM construction and tree serialization.
    raw_json: Option<String>,
    /// Pre-computed `latency::stream_text` classification for `raw_json` frames.
    stream_text: Option<bool>,
    /// Pre-computed `sequence_number` for `Protocol::Responses` `raw_json` frames.
    sequence_number: Option<u64>,
    pub done: bool,
}
impl Frame {
    pub(crate) fn json(data: Value) -> Self {
        Self {
            event: None,
            data,
            raw_json: None,
            stream_text: None,
            sequence_number: None,
            done: false,
        }
    }
    fn named(name: &str, data: Value) -> Self {
        Self {
            event: Some(name.into()),
            data,
            raw_json: None,
            stream_text: None,
            sequence_number: None,
            done: false,
        }
    }
    fn raw_json(raw: String, stream_text: bool) -> Self {
        Self {
            event: None,
            data: Value::Null,
            raw_json: Some(raw),
            stream_text: Some(stream_text),
            sequence_number: None,
            done: false,
        }
    }
    fn raw_named(
        name: &str,
        raw: String,
        stream_text: bool,
        sequence_number: Option<u64>,
    ) -> Self {
        Self {
            event: Some(name.into()),
            data: Value::Null,
            raw_json: Some(raw),
            stream_text: Some(stream_text),
            sequence_number,
            done: false,
        }
    }
    fn done() -> Self {
        Self {
            event: None,
            data: Value::Null,
            raw_json: None,
            stream_text: Some(false),
            sequence_number: None,
            done: true,
        }
    }
    /// Returns the DOM JSON payload for a non-raw frame.
    ///
    /// # Panics
    /// Panics if called on a raw pre-serialized streaming frame, preventing
    /// callers from silently observing `Value::Null`.
    #[inline]
    pub(crate) fn data(&self) -> &Value {
        assert!(
            self.raw_json.is_none(),
            "cannot access DOM data on a raw pre-serialized streaming frame"
        );
        &self.data
    }
    /// Returns a mutable reference to the DOM JSON payload for a non-raw frame.
    ///
    /// # Panics
    /// Panics if called on a raw pre-serialized streaming frame.
    #[inline]
    pub(crate) fn data_mut(&mut self) -> &mut Value {
        assert!(
            self.raw_json.is_none(),
            "cannot access DOM data on a raw pre-serialized streaming frame"
        );
        &mut self.data
    }
    #[inline]
    pub fn has_stream_text(&self) -> bool {
        self.stream_text
            .unwrap_or_else(|| crate::server::latency::stream_text(&self.data))
    }
    #[inline]
    pub fn sequence_number(&self) -> Option<u64> {
        self.sequence_number.or_else(|| {
            if self.raw_json.is_some() {
                None
            } else {
                self.data.get("sequence_number").and_then(Value::as_u64)
            }
        })
    }
    #[inline]
    pub fn event_type(&self) -> Option<&str> {
        self.event.as_deref().or_else(|| {
            if self.raw_json.is_some() {
                None
            } else {
                self.data.get("type").and_then(Value::as_str)
            }
        })
    }
    pub fn into_json_text(self) -> String {
        if let Some(raw) = self.raw_json {
            raw
        } else {
            self.data.to_string()
        }
    }
    pub fn sse(self) -> axum::response::sse::Event {
        let mut event = axum::response::sse::Event::default();
        if let Some(name) = self.event {
            event = event.event(name);
        }
        event.data(if self.done {
            "[DONE]".into()
        } else if let Some(raw) = self.raw_json {
            raw
        } else {
            self.data.to_string()
        })
    }
}
#[derive(Clone, Default)]
struct Usage {
    generated: u32,
    cached: u64,
    reasoning: u32,
}
#[derive(Clone, Copy, Default)]
pub(crate) struct PromptUsage {
    pub tokens: usize,
    pub image_tokens: usize,
}
/// Frame delivery mode for [`Encoder`].
///
/// Consolidating streaming, HTTP frame-suppression, and raw SSE serialization
/// into one enum prevents setter-ordering bugs (for example between
/// [`Encoder::set_logprobs`] and [`Encoder::set_stream_mode`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamMode {
    /// Default DOM-frame mode for direct `Encoder` callers: emits DOM frames
    /// for content/tool events and buffers logprobs into `response()`.
    Dom,
    /// HTTP/WebSocket streaming mode: emits raw pre-serialized frames on hot
    /// paths and streams logprob chunks immediately.
    HttpStreaming,
    /// HTTP/WebSocket non-streaming mode: suppresses streaming frame
    /// construction and buffers logprobs into the final `response()`.
    HttpNonStreaming,
}

impl StreamMode {
    #[inline]
    fn is_streaming(self) -> bool {
        matches!(self, Self::HttpStreaming)
    }
    #[inline]
    fn is_http(self) -> bool {
        matches!(self, Self::HttpStreaming | Self::HttpNonStreaming)
    }
    #[inline]
    fn emits_frames(self) -> bool {
        !matches!(self, Self::HttpNonStreaming)
    }
    #[inline]
    fn raw_sse_frames(self) -> bool {
        matches!(self, Self::HttpStreaming)
    }
}

pub(crate) struct Encoder {
    logprob_format: Option<(crate::server::inference::LogprobOptions, std::sync::Arc<crate::frontend::Frontend>)>,
    logprob_entries: Vec<Vec<crate::server::logprobs::Formatted>>,
    part_logprobs: Vec<Vec<Value>>,
    prompt_format: Option<(usize, std::sync::Arc<crate::frontend::Frontend>)>,
    prompt_values: Vec<Vec<Value>>,
    prompt_legacy: Vec<Value>,
    prompt_positions: Vec<usize>,
    prompt_offsets: Vec<usize>,
    echo_offsets: Vec<usize>,
    echo_logprobs: bool,
    stream_mode: StreamMode,
    chunk_prefix: String,
    responses_item_prefix: String,
    pub protocol: Protocol,
    pub id: String,
    pub model: String,
    pub created: u64,
    pub include_usage: bool,
    continuous_usage: bool,
    pub outputs: Vec<ResponseOutput>,
    chats: Vec<Accumulator>,
    tools: Vec<Tool>,
    tool_choice: ToolChoice,
    parallel_tool_calls: bool,
    pub tool_limit_reached: bool,
    tool_grammars: std::collections::HashMap<String, crate::grammar::TextGrammar>,
    strict_validators: std::collections::HashMap<String, crate::grammar::TextGrammar>,
    pending_strict_calls: Vec<Option<(usize, String, Option<String>, String)>>,
    prompts: Vec<PromptUsage>,
    choices_per_prompt: usize,
    usage: Vec<Usage>,
    reasons: Vec<Option<&'static str>>,
    stop: Option<String>,
    sequence: u64,
    metadata: Value,
    responses_tools: Value,
    text_format: Option<Value>,
    incomplete_item: Option<usize>,
    previous_response_id: Option<String>,
}
impl Encoder {
    pub fn new(
        protocol: Protocol,
        id: String,
        model: String,
        created: u64,
        choices_per_prompt: usize,
        prompts: Vec<PromptUsage>,
        tools: Vec<Tool>,
        tool_choice: ToolChoice,
        parallel_tool_calls: bool,
        include_usage: bool,
        metadata: Value,
    ) -> Self {
        let choices = prompts.len() * choices_per_prompt;
        let responses_tools = if protocol == Protocol::Responses {
            build_responses_tools(&tools)
        } else {
            Value::Null
        };
        let chunk_prefix = match protocol {
            Protocol::Chat | Protocol::Completions => {
                let object = if protocol == Protocol::Completions {
                    "text_completion"
                } else {
                    "chat.completion.chunk"
                };
                let mut prefix = String::with_capacity(96 + id.len() + model.len());
                prefix.push_str(r#"{"id":"#);
                push_json_string(&mut prefix, &id);
                prefix.push_str(r#","object":""#);
                prefix.push_str(object);
                prefix.push_str(r#"","created":"#);
                push_u64(&mut prefix, created);
                prefix.push_str(r#","model":"#);
                push_json_string(&mut prefix, &model);
                prefix.push_str(r#","choices":[{"index":"#);
                prefix
            }
            Protocol::Messages | Protocol::Responses => String::new(),
        };
        let responses_item_prefix = if protocol == Protocol::Responses {
            let mut prefix = String::with_capacity(24 + id.len());
            prefix.push_str(r#"{"item_id":"#);
            let mut item_base = String::with_capacity(6 + id.len());
            item_base.push_str("item_");
            item_base.push_str(&id);
            item_base.push('_');
            push_json_string(&mut prefix, &item_base);
            // Strip closing quote so callers can append `<output_index>"` directly.
            prefix.pop();
            prefix
        } else {
            String::new()
        };
        let chats = if protocol == Protocol::Chat {
            (0..choices)
                .map(|i| Accumulator::new(format!("{id}_{i}")))
                .collect()
        } else {
            Vec::new()
        };
        Self {
            protocol,
            logprob_format: None,
            logprob_entries: vec![vec![]; choices],
            part_logprobs: vec![],
            prompt_format: None,
            prompt_values: vec![],
            prompt_legacy: vec![],
            prompt_positions: vec![],
            prompt_offsets: vec![],
            echo_offsets: vec![],
            echo_logprobs: false,
            stream_mode: StreamMode::Dom,
            chunk_prefix,
            responses_item_prefix,
            chats,
            outputs: (0..choices).map(|_| ResponseOutput::default()).collect(),
            usage: vec![Usage::default(); choices],
            reasons: vec![None; choices],
            id,
            model,
            created,
            tools,
            tool_choice,
            parallel_tool_calls,
            tool_limit_reached: false,
            tool_grammars: Default::default(),
            strict_validators: Default::default(),
            pending_strict_calls: vec![None; choices],
            prompts,
            choices_per_prompt,
            include_usage,
            continuous_usage: false,
            stop: None,
            sequence: 0,
            metadata,
            responses_tools,
            text_format: None,
            incomplete_item: None,
            previous_response_id: None,
        }
    }
    /// Configures HTTP/WebSocket stream delivery mode.
    ///
    /// This is the single authority for whether the encoder streams chunks
    /// (including logprob and prompt-logprob chunks) or buffers into the final
    /// `response()`, independent of when [`Encoder::set_logprobs`] is called:
    ///
    /// - `streaming = true`: serializes hot per-token frames directly into JSON
    ///   strings without building intermediate `serde_json::Value` DOM trees,
    ///   streams logprob chunks immediately, and avoids accumulating duplicate
    ///   full-response text for protocols whose streaming lifecycle never
    ///   renders `response()` (`Chat`, `Completions`).
    /// - `streaming = false`: suppresses per-token streaming frame construction
    ///   while preserving all validation, buffered logprob capture, and final
    ///   `response()` state.
    pub fn set_stream_mode(&mut self, streaming: bool) {
        self.stream_mode = if streaming {
            StreamMode::HttpStreaming
        } else {
            StreamMode::HttpNonStreaming
        };
    }
    #[inline]
    fn choice_has_tools(&self, index: usize) -> bool {
        if self.protocol == Protocol::Chat && self.stream_mode.is_http() {
            self.chats[index].has_tools()
        } else {
            self.outputs[index].has_tools()
        }
    }
    pub fn set_previous_response_id(&mut self, previous_response_id: Option<String>) {
        self.previous_response_id = previous_response_id;
    }
    pub fn assistant_message(&self) -> Option<crate::server::inference::Message> {
        use crate::server::inference::{Message, Part, Role};
        let mut parts = Vec::new();
        for block in &self.outputs[0].blocks {
            match block {
                Block::Text(text) => parts.push(Part::Text(text.clone())),
                Block::Reasoning(text) => parts.push(Part::Reasoning(text.clone())),
                Block::Tool {
                    id,
                    name,
                    arguments,
                    ..
                } => {
                    let parsed = serde_json::from_str::<Value>(arguments)
                        .ok()
                        .filter(Value::is_object)
                        .unwrap_or_else(|| json!({}));
                    let is_custom = self.tool(name).is_some_and(|t| t.custom);
                    parts.push(Part::ToolCall {
                        id: Some(id.clone()),
                        name: name.clone(),
                        arguments: parsed,
                        arguments_source: (!is_custom).then(|| arguments.clone()),
                    });
                }
            }
        }
        (!parts.is_empty()).then_some(Message {
            role: Role::Assistant,
            parts,
            phase: None,
        })
    }
    pub fn set_text_format(&mut self, format: Option<Value>) {
        self.text_format = format;
    }
    pub fn set_tool_grammars(
        &mut self,
        grammars: std::collections::HashMap<String, crate::grammar::TextGrammar>,
    ) {
        self.tool_grammars = grammars;
    }
    pub(crate) fn set_strict_validators(
        &mut self,
        validators: std::collections::HashMap<String, crate::grammar::TextGrammar>,
    ) {
        self.strict_validators = validators;
    }
    pub fn set_logprobs(
        &mut self,
        options: Option<crate::server::inference::LogprobOptions>,
        frontend: std::sync::Arc<crate::frontend::Frontend>,
    ) {
        self.logprob_format = options.map(|options| (options, frontend));
    }
    pub fn set_prompt_logprobs(&mut self, top: Option<usize>, frontend: std::sync::Arc<crate::frontend::Frontend>,
        echo: bool, echo_offsets: Vec<usize>) {
        if top.is_none() { return; }
        let choices = self.outputs.len();
        self.prompt_values = vec![vec![]; choices];
        self.prompt_positions = vec![0; choices];
        self.prompt_offsets = vec![0; choices];
        if echo {
            self.prompt_legacy = vec![json!({"tokens":[],"token_logprobs":[],"top_logprobs":[],"text_offset":[]}); choices];
        }
        self.prompt_format = top.map(|top| (top, frontend));
        self.echo_logprobs = echo;
        self.echo_offsets = echo_offsets;
    }

    pub fn prompt_logprobs(&mut self, index: usize, start: usize, tokens: &[u32],
        values: &[Option<crate::execution::PromptLogprobs>]) -> Result<Vec<Frame>> {
        if self.prompt_positions[index] != start { return Err("prompt logprob chunks are out of order".into()); }
        let (top, frontend) = self.prompt_format.as_ref().ok_or("unexpected prompt logprobs")?;
        let token_ids = self.logprob_format.as_ref().is_some_and(|(o, _)| o.token_ids);
        let (dictionaries, mut legacy) = crate::server::logprobs::prompt(tokens, values, *top,
            token_ids, frontend, &mut self.prompt_offsets[index], self.echo_logprobs)?;
        self.prompt_positions[index] += tokens.len();
        if self.echo_logprobs {
            let requested = self.logprob_format.as_ref().unwrap().0.top;
            if requested != *top {
                let mut offset = legacy["text_offset"][0].as_u64().unwrap_or(0) as usize;
                legacy = crate::server::logprobs::prompt(tokens, values, requested, token_ids, frontend, &mut offset, true)?.1;
            }
        }
        if !self.stream_mode.is_streaming() {
            self.prompt_values[index].extend(dictionaries);
            if self.echo_logprobs { crate::server::logprobs::append_legacy(&mut self.prompt_legacy[index], legacy); }
            return Ok(vec![]);
        }
        let mut frame = self.chunk(index, json!(""), Value::Null);
        frame.data_mut()["choices"][0]["logprobs"] = legacy;
        Ok(vec![frame])
    }

    pub fn set_continuous_usage(&mut self, enabled: bool) {
        self.continuous_usage = self.include_usage && enabled;
    }

    /// Count raw generated tokens before text decoding can merge or hide them.
    pub fn observe_generated_token(&mut self, index: usize) {
        self.usage[index].generated += 1;
    }
    /// Record the reused prompt tokens finalized when a choice produces its
    /// first token so streaming usage reports cache hits before `finish`.
    pub fn report_cached_tokens(&mut self, index: usize, cached: u64) {
        self.usage[index].cached = cached;
    }
    /// Record how many of a choice's generated tokens the output pipeline
    /// published as reasoning. The count is absolute, so streaming usage can
    /// refresh it with the decoder's running total on every chunk.
    pub fn report_reasoning_tokens(&mut self, index: usize, tokens: u32) {
        self.usage[index].reasoning = tokens;
    }
    fn push_chat_usage_json(&self, out: &mut String) {
        let prompt_tokens: usize = self.prompts.iter().map(|p| p.tokens).sum();
        let image_tokens: usize = self.prompts.iter().map(|p| p.image_tokens).sum();
        let generated: u64 = self.usage.iter().map(|u| u.generated as u64).sum();
        let reasoning: u64 = self.usage.iter().map(|u| u.reasoning as u64).sum();
        let cached: u64 = self
            .usage
            .iter()
            .step_by(self.choices_per_prompt)
            .map(|u| u.cached)
            .sum();
        out.push_str(r#"{"prompt_tokens":"#);
        push_u64(out, prompt_tokens as u64);
        out.push_str(r#","completion_tokens":"#);
        push_u64(out, generated);
        out.push_str(r#","total_tokens":"#);
        push_u64(out, prompt_tokens as u64 + generated);
        out.push_str(r#","prompt_tokens_details":{"cached_tokens":"#);
        push_u64(out, cached);
        if image_tokens > 0 {
            out.push_str(r#","multimodal_tokens":{"image":"#);
            push_u64(out, image_tokens as u64);
            out.push('}');
        }
        out.push('}');
        if self.protocol == Protocol::Chat {
            out.push_str(r#","completion_tokens_details":{"reasoning_tokens":"#);
            push_u64(out, reasoning);
            out.push('}');
        }
        out.push('}');
    }
    fn push_chat_chunk_tail(&self, out: &mut String) {
        if self.include_usage {
            if self.continuous_usage {
                out.push_str(r#","usage":"#);
                self.push_chat_usage_json(out);
            } else {
                out.push_str(r#","usage":null"#);
            }
        }
        out.push('}');
    }
    fn raw_chat_text_chunk(&self, index: usize, field: &str, text: &str) -> Frame {
        let extra = if self.continuous_usage { 256 } else { 64 };
        let mut out = String::with_capacity(self.chunk_prefix.len() + field.len() + text.len() + extra);
        out.push_str(&self.chunk_prefix);
        push_u64(&mut out, index as u64);
        out.push_str(r#","delta":{""#);
        out.push_str(field);
        out.push_str(r#"":"#);
        push_json_string(&mut out, text);
        out.push_str(r#"},"finish_reason":null}]"#);
        self.push_chat_chunk_tail(&mut out);
        Frame::raw_json(out, !text.is_empty())
    }
    fn raw_chat_tool_begin_chunk(
        &self,
        index: usize,
        call_idx: usize,
        id: &str,
        name: &str,
    ) -> Frame {
        let extra = if self.continuous_usage { 288 } else { 128 };
        let mut out = String::with_capacity(self.chunk_prefix.len() + id.len() + name.len() + extra);
        out.push_str(&self.chunk_prefix);
        push_u64(&mut out, index as u64);
        out.push_str(r#","delta":{"tool_calls":[{"index":"#);
        push_u64(&mut out, call_idx as u64);
        out.push_str(r#","id":"#);
        push_json_string(&mut out, id);
        out.push_str(r#","type":"function","function":{"name":"#);
        push_json_string(&mut out, name);
        out.push_str(r#","arguments":""}}]},"finish_reason":null}]"#);
        self.push_chat_chunk_tail(&mut out);
        Frame::raw_json(out, false)
    }
    fn raw_chat_tool_args_chunk(&self, index: usize, call_idx: usize, text: &str) -> Frame {
        let extra = if self.continuous_usage { 288 } else { 96 };
        let mut out = String::with_capacity(self.chunk_prefix.len() + text.len() + extra);
        out.push_str(&self.chunk_prefix);
        push_u64(&mut out, index as u64);
        out.push_str(r#","delta":{"tool_calls":[{"index":"#);
        push_u64(&mut out, call_idx as u64);
        out.push_str(r#","function":{"arguments":"#);
        push_json_string(&mut out, text);
        out.push_str(r#"}}]},"finish_reason":null}]"#);
        self.push_chat_chunk_tail(&mut out);
        Frame::raw_json(out, false)
    }
    fn raw_completions_text_chunk(&self, index: usize, text: &str) -> Frame {
        let extra = if self.continuous_usage { 256 } else { 64 };
        let mut out = String::with_capacity(self.chunk_prefix.len() + text.len() + extra);
        out.push_str(&self.chunk_prefix);
        push_u64(&mut out, index as u64);
        out.push_str(r#","text":"#);
        push_json_string(&mut out, text);
        out.push_str(r#","logprobs":null,"finish_reason":null}]"#);
        self.push_chat_chunk_tail(&mut out);
        Frame::raw_json(out, !text.is_empty())
    }
    fn raw_completions_finish_chunk(&self, index: usize, reason: &str) -> Frame {
        let extra = if self.continuous_usage { 256 } else { 96 };
        let mut out = String::with_capacity(self.chunk_prefix.len() + reason.len() + extra);
        out.push_str(&self.chunk_prefix);
        push_u64(&mut out, index as u64);
        out.push_str(r#","text":"","logprobs":null,"finish_reason":"#);
        push_json_string(&mut out, reason);
        out.push_str("}]");
        self.push_chat_chunk_tail(&mut out);
        Frame::raw_json(out, false)
    }
    fn raw_completions_usage_chunk(&self) -> Frame {
        const CHOICE_OPEN: &str = r#"{"index":"#;
        let Some(prefix) = self.chunk_prefix.strip_suffix(CHOICE_OPEN) else {
            return Frame::json(json!({
                "id": self.id,
                "object": "text_completion",
                "created": self.created,
                "model": self.model,
                "choices": [],
                "usage": self.usage_value(),
            }));
        };
        let mut out = String::with_capacity(prefix.len() + 256);
        out.push_str(prefix);
        out.push_str(r#"],"usage":"#);
        self.push_chat_usage_json(&mut out);
        out.push('}');
        Frame::raw_json(out, false)
    }
    fn raw_logprobs_chunk(
        &self,
        index: usize,
        entries: &[crate::server::token_spans::ReturnedLogprob],
        options: &crate::server::inference::LogprobOptions,
        frontend: &crate::frontend::Frontend,
        echo_offset: usize,
    ) -> Result<Frame> {
        if !matches!(self.protocol, Protocol::Chat | Protocol::Completions)
            || self.chunk_prefix.is_empty()
        {
            return Err("streaming logprobs chunks require Chat or Completions protocol".into());
        }
        let top_hint = if options.ids.is_empty() {
            options.top
        } else {
            options.ids.len()
        };
        let extra = if self.continuous_usage { 256 } else { 64 };
        let per_entry = 96 + top_hint.saturating_mul(64);
        let mut out = String::with_capacity(
            self.chunk_prefix.len() + entries.len().saturating_mul(per_entry) + extra,
        );
        out.push_str(&self.chunk_prefix);
        push_u64(&mut out, index as u64);
        if self.protocol == Protocol::Completions {
            out.push_str(r#","text":"","logprobs":"#);
            crate::server::logprobs::write_legacy_json(
                &mut out,
                entries,
                options,
                frontend,
                echo_offset,
            )?;
            out.push_str(r#","finish_reason":null}]"#);
        } else {
            out.push_str(r#","delta":{},"finish_reason":null,"logprobs":"#);
            crate::server::logprobs::write_chat_json(&mut out, entries, options, frontend)?;
            out.push_str("}]");
        }
        self.push_chat_chunk_tail(&mut out);
        Ok(Frame::raw_json(out, false))
    }
    #[inline]
    fn messages_stop_reason(&self) -> Option<&'static str> {
        self.reasons[0].map(|r| {
            if r == "length" {
                "max_tokens"
            } else if r == "tool_calls" {
                "tool_use"
            } else if self.stop.is_some() {
                "stop_sequence"
            } else {
                "end_turn"
            }
        })
    }
    fn push_messages_usage_json(&self, out: &mut String) {
        let prompt_tokens: usize = self.prompts.iter().map(|p| p.tokens).sum();
        let generated: u64 = self.usage.iter().map(|u| u.generated as u64).sum();
        let cached: u64 = self
            .usage
            .iter()
            .step_by(self.choices_per_prompt)
            .map(|u| u.cached)
            .sum();
        out.push_str(r#"{"input_tokens":"#);
        push_u64(out, prompt_tokens as u64 - cached);
        out.push_str(r#","output_tokens":"#);
        push_u64(out, generated);
        out.push_str(r#","cache_creation_input_tokens":0,"cache_read_input_tokens":"#);
        push_u64(out, cached);
        out.push('}');
    }
    fn raw_messages_block_start(&self, index: usize) -> Frame {
        let mut out = match &self.outputs[0].blocks[index] {
            Block::Text(_) => {
                let mut out = String::with_capacity(96);
                out.push_str(r#"{"index":"#);
                push_u64(&mut out, index as u64);
                out.push_str(r#","content_block":{"type":"text","text":""}"#);
                out
            }
            Block::Reasoning(_) => {
                let mut out = String::with_capacity(128);
                out.push_str(r#"{"index":"#);
                push_u64(&mut out, index as u64);
                out.push_str(r#","content_block":{"type":"thinking","thinking":"","signature":""}"#);
                out
            }
            Block::Tool { id, name, .. } => {
                let mut out = String::with_capacity(112 + id.len() + name.len());
                out.push_str(r#"{"index":"#);
                push_u64(&mut out, index as u64);
                out.push_str(r#","content_block":{"type":"tool_use","id":"#);
                push_json_string(&mut out, id);
                out.push_str(r#","name":"#);
                push_json_string(&mut out, name);
                out.push_str(r#","input":{}}"#);
                out
            }
        };
        out.push_str(r#","type":"content_block_start"}"#);
        Frame::raw_named("content_block_start", out, false, None)
    }
    fn raw_messages_signature_delta(&self, index: usize, text: &str) -> Frame {
        let mut out = String::with_capacity(176);
        out.push_str(r#"{"index":"#);
        push_u64(&mut out, index as u64);
        out.push_str(r#","delta":{"type":"signature_delta","signature":""#);
        push_thinking_signature(&mut out, text);
        out.push_str(r#""},"type":"content_block_delta"}"#);
        Frame::raw_named("content_block_delta", out, false, None)
    }
    fn raw_messages_block_stop(&self, index: usize) -> Frame {
        let mut out = String::with_capacity(48);
        out.push_str(r#"{"index":"#);
        push_u64(&mut out, index as u64);
        out.push_str(r#","type":"content_block_stop"}"#);
        Frame::raw_named("content_block_stop", out, false, None)
    }
    fn raw_messages_finish_delta(&self) -> Frame {
        let stop_reason = self.messages_stop_reason();
        let mut out = String::with_capacity(224 + self.stop.as_ref().map_or(0, String::len));
        out.push_str(r#"{"delta":{"stop_reason":"#);
        match stop_reason {
            Some(reason) => push_json_string(&mut out, reason),
            None => out.push_str("null"),
        }
        out.push_str(r#","stop_sequence":"#);
        match self.stop.as_deref() {
            Some(stop) => push_json_string(&mut out, stop),
            None => out.push_str("null"),
        }
        out.push_str(r#"},"usage":"#);
        self.push_messages_usage_json(&mut out);
        out.push_str(r#","type":"message_delta"}"#);
        Frame::raw_named("message_delta", out, false, None)
    }
    fn raw_messages_delta(&self, index: usize, text: &str) -> Frame {
        let (kind, field, is_text) = match &self.outputs[0].blocks[index] {
            Block::Text(_) => ("text_delta", "text", !text.is_empty()),
            Block::Reasoning(_) => ("thinking_delta", "thinking", !text.is_empty()),
            Block::Tool { .. } => ("input_json_delta", "partial_json", false),
        };
        let mut out = String::with_capacity(96 + text.len());
        out.push_str(r#"{"index":"#);
        push_u64(&mut out, index as u64);
        out.push_str(r#","delta":{"type":""#);
        out.push_str(kind);
        out.push_str(r#"",""#);
        out.push_str(field);
        out.push_str(r#"":"#);
        push_json_string(&mut out, text);
        out.push_str(r#"},"type":"content_block_delta"}"#);
        Frame::raw_named("content_block_delta", out, is_text, None)
    }
    fn push_responses_item_id_quoted(&self, out: &mut String, index: usize) {
        const PREFIX: &str = r#"{"item_id":"#;
        if let Some(id_prefix) = self.responses_item_prefix.strip_prefix(PREFIX) {
            out.push_str(id_prefix);
            push_u64(out, index as u64);
            out.push('"');
        } else {
            push_json_string(out, &format!("item_{}_{index}", self.id));
        }
    }
    fn push_responses_item_json(&self, out: &mut String, index: usize, complete: bool) -> bool {
        let status = if self.incomplete_item == Some(index) {
            "incomplete"
        } else if complete {
            "completed"
        } else {
            "in_progress"
        };
        match &self.outputs[0].blocks[index] {
            Block::Text(text) => {
                if complete && self.logprob_format.is_some() {
                    return false;
                }
                out.push_str(r#"{"id":"#);
                self.push_responses_item_id_quoted(out, index);
                out.push_str(r#","type":"message","role":"assistant","status":""#);
                out.push_str(status);
                out.push_str(r#"","content":["#);
                if complete {
                    out.push_str(r#"{"type":"output_text","text":"#);
                    push_json_string(out, text);
                    out.push_str(r#","annotations":[]}"#);
                }
                out.push_str("]}");
                true
            }
            Block::Reasoning(text) => {
                out.push_str(r#"{"id":"#);
                self.push_responses_item_id_quoted(out, index);
                out.push_str(r#","type":"reasoning","status":""#);
                out.push_str(status);
                out.push_str(r#"","summary":[],"content":["#);
                if complete {
                    out.push_str(r#"{"type":"reasoning_text","text":"#);
                    push_json_string(out, text);
                    out.push('}');
                }
                out.push_str("]}");
                true
            }
            Block::Tool {
                id: call_id,
                name,
                arguments,
                ..
            } => {
                let tool = self.tool(name);
                if tool.is_some_and(|t| t.custom) {
                    return false;
                }
                let display_name = tool.map(|t| t.name.as_str()).unwrap_or(name);
                out.push_str(r#"{"id":"#);
                self.push_responses_item_id_quoted(out, index);
                out.push_str(r#","type":"function_call","status":""#);
                out.push_str(status);
                out.push_str(r#"","call_id":"#);
                push_json_string(out, call_id);
                out.push_str(r#","name":"#);
                push_json_string(out, display_name);
                out.push_str(r#","arguments":"#);
                push_json_string(out, if complete { arguments.as_str() } else { "" });
                if let Some(namespace) = tool.and_then(|t| t.namespace.as_ref()) {
                    out.push_str(r#","namespace":"#);
                    push_json_string(out, namespace);
                }
                out.push('}');
                true
            }
        }
    }
    fn raw_responses_change_start(&mut self, index: usize) -> Option<Vec<Frame>> {
        let mut added = String::with_capacity(self.responses_item_prefix.len() + 192);
        added.push_str(r#"{"output_index":"#);
        push_u64(&mut added, index as u64);
        added.push_str(r#","item":"#);
        if !self.push_responses_item_json(&mut added, index, false) {
            return None;
        }
        let seq = self.sequence;
        self.sequence += 1;
        added.push_str(r#","type":"response.output_item.added","sequence_number":"#);
        push_u64(&mut added, seq);
        added.push('}');
        let mut frames = Vec::with_capacity(2);
        frames.push(Frame::raw_named(
            "response.output_item.added",
            added,
            false,
            Some(seq),
        ));
        let part_json = match &self.outputs[0].blocks[index] {
            Block::Text(_) if self.logprob_format.is_some() => {
                Some(r#"{"type":"output_text","text":"","annotations":[],"logprobs":[]}"#)
            }
            Block::Text(_) => Some(r#"{"type":"output_text","text":"","annotations":[]}"#),
            Block::Reasoning(_) => Some(r#"{"type":"reasoning_text","text":""}"#),
            Block::Tool { .. } => None,
        };
        if let Some(part_json) = part_json {
            let seq = self.sequence;
            self.sequence += 1;
            let mut out =
                String::with_capacity(self.responses_item_prefix.len() + part_json.len() + 128);
            out.push_str(&self.responses_item_prefix);
            push_u64(&mut out, index as u64);
            out.push_str(r#"","output_index":"#);
            push_u64(&mut out, index as u64);
            out.push_str(r#","content_index":0,"part":"#);
            out.push_str(part_json);
            out.push_str(r#","type":"response.content_part.added","sequence_number":"#);
            push_u64(&mut out, seq);
            out.push('}');
            frames.push(Frame::raw_named(
                "response.content_part.added",
                out,
                false,
                Some(seq),
            ));
        }
        Some(frames)
    }
    fn raw_responses_change_end(&mut self, index: usize) -> Option<Vec<Frame>> {
        match &self.outputs[0].blocks[index] {
            Block::Text(_) if self.logprob_format.is_some() => return None,
            Block::Tool { name, .. } if self.tool(name).is_some_and(|t| t.custom) => return None,
            _ => {}
        }
        let mut frames = Vec::with_capacity(3);
        match &self.outputs[0].blocks[index] {
            Block::Text(text) => {
                let seq = self.sequence;
                self.sequence += 1;
                let mut done =
                    String::with_capacity(self.responses_item_prefix.len() + text.len() + 128);
                done.push_str(&self.responses_item_prefix);
                push_u64(&mut done, index as u64);
                done.push_str(r#"","output_index":"#);
                push_u64(&mut done, index as u64);
                done.push_str(r#","content_index":0,"text":"#);
                push_json_string(&mut done, text);
                done.push_str(r#","type":"response.output_text.done","sequence_number":"#);
                push_u64(&mut done, seq);
                done.push('}');
                frames.push(Frame::raw_named(
                    "response.output_text.done",
                    done,
                    false,
                    Some(seq),
                ));

                let seq = self.sequence;
                self.sequence += 1;
                let mut part =
                    String::with_capacity(self.responses_item_prefix.len() + text.len() + 176);
                part.push_str(&self.responses_item_prefix);
                push_u64(&mut part, index as u64);
                part.push_str(r#"","output_index":"#);
                push_u64(&mut part, index as u64);
                part.push_str(r#","content_index":0,"part":{"type":"output_text","text":"#);
                push_json_string(&mut part, text);
                part.push_str(
                    r#","annotations":[]},"type":"response.content_part.done","sequence_number":"#,
                );
                push_u64(&mut part, seq);
                part.push('}');
                frames.push(Frame::raw_named(
                    "response.content_part.done",
                    part,
                    false,
                    Some(seq),
                ));
            }
            Block::Reasoning(text) => {
                let seq = self.sequence;
                self.sequence += 1;
                let mut done =
                    String::with_capacity(self.responses_item_prefix.len() + text.len() + 128);
                done.push_str(&self.responses_item_prefix);
                push_u64(&mut done, index as u64);
                done.push_str(r#"","output_index":"#);
                push_u64(&mut done, index as u64);
                done.push_str(r#","content_index":0,"text":"#);
                push_json_string(&mut done, text);
                done.push_str(r#","type":"response.reasoning_text.done","sequence_number":"#);
                push_u64(&mut done, seq);
                done.push('}');
                frames.push(Frame::raw_named(
                    "response.reasoning_text.done",
                    done,
                    false,
                    Some(seq),
                ));

                let seq = self.sequence;
                self.sequence += 1;
                let mut part =
                    String::with_capacity(self.responses_item_prefix.len() + text.len() + 160);
                part.push_str(&self.responses_item_prefix);
                push_u64(&mut part, index as u64);
                part.push_str(r#"","output_index":"#);
                push_u64(&mut part, index as u64);
                part.push_str(r#","content_index":0,"part":{"type":"reasoning_text","text":"#);
                push_json_string(&mut part, text);
                part.push_str(r#"},"type":"response.content_part.done","sequence_number":"#);
                push_u64(&mut part, seq);
                part.push('}');
                frames.push(Frame::raw_named(
                    "response.content_part.done",
                    part,
                    false,
                    Some(seq),
                ));
            }
            Block::Tool { arguments, .. } => {
                let seq = self.sequence;
                self.sequence += 1;
                let mut args =
                    String::with_capacity(self.responses_item_prefix.len() + arguments.len() + 128);
                args.push_str(&self.responses_item_prefix);
                push_u64(&mut args, index as u64);
                args.push_str(r#"","output_index":"#);
                push_u64(&mut args, index as u64);
                args.push_str(r#","arguments":"#);
                push_json_string(&mut args, arguments);
                args.push_str(
                    r#","type":"response.function_call_arguments.done","sequence_number":"#,
                );
                push_u64(&mut args, seq);
                args.push('}');
                frames.push(Frame::raw_named(
                    "response.function_call_arguments.done",
                    args,
                    false,
                    Some(seq),
                ));
            }
        }
        let body_hint = match &self.outputs[0].blocks[index] {
            Block::Text(text) | Block::Reasoning(text) => text.len(),
            Block::Tool {
                id,
                name,
                arguments,
                ..
            } => id.len() + name.len() + arguments.len(),
        };
        let mut item_done =
            String::with_capacity(self.responses_item_prefix.len() + body_hint + 192);
        item_done.push_str(r#"{"output_index":"#);
        push_u64(&mut item_done, index as u64);
        item_done.push_str(r#","item":"#);
        let ok = self.push_responses_item_json(&mut item_done, index, true);
        debug_assert!(ok);
        let seq = self.sequence;
        self.sequence += 1;
        item_done.push_str(r#","type":"response.output_item.done","sequence_number":"#);
        push_u64(&mut item_done, seq);
        item_done.push('}');
        frames.push(Frame::raw_named(
            "response.output_item.done",
            item_done,
            false,
            Some(seq),
        ));
        Some(frames)
    }
    fn raw_responses_delta(&mut self, index: usize, text: &str) -> Option<Frame> {
        let (name, has_content_index, is_text) = match &self.outputs[0].blocks[index] {
            Block::Text(_) => ("response.output_text.delta", true, !text.is_empty()),
            Block::Reasoning(_) => ("response.reasoning_text.delta", true, !text.is_empty()),
            Block::Tool { name, .. } => {
                if self.tool(name).is_some_and(|t| t.custom) {
                    return None;
                }
                ("response.function_call_arguments.delta", false, false)
            }
        };
        let seq = self.sequence;
        self.sequence += 1;
        let mut out =
            String::with_capacity(self.responses_item_prefix.len() + name.len() + text.len() + 96);
        out.push_str(&self.responses_item_prefix);
        push_u64(&mut out, index as u64);
        out.push_str(r#"","output_index":"#);
        push_u64(&mut out, index as u64);
        out.push_str(r#","delta":"#);
        push_json_string(&mut out, text);
        if has_content_index {
            out.push_str(r#","content_index":0"#);
        }
        out.push_str(r#","type":""#);
        out.push_str(name);
        out.push_str(r#"","sequence_number":"#);
        push_u64(&mut out, seq);
        out.push('}');
        Some(Frame::raw_named(name, out, is_text, Some(seq)))
    }
    fn validate_responses_custom_tool(&self, i: usize, abandoned: bool) -> Result<bool> {
        if let Block::Tool { name, arguments, .. } = &self.outputs[0].blocks[i]
            && self.tool(name).is_some_and(|tool| tool.custom)
        {
            if !abandoned {
                let value: Value = serde_json::from_str(arguments)
                    .map_err(|e| format!("invalid custom tool arguments: {e}"))?;
                if !value.get("input").is_some_and(Value::is_string) {
                    return Err("custom tool input must be text".into());
                }
                if let Some(grammar) = self.tool_grammars.get(name) {
                    grammar.validate(value["input"].as_str().unwrap())?;
                }
            }
            return Ok(true);
        }
        Ok(false)
    }
    fn named(&mut self, name: &str, mut data: Value) -> Frame {
        data["type"] = json!(name);
        if self.protocol == Protocol::Responses {
            data["sequence_number"] = json!(self.sequence);
            self.sequence += 1;
        }
        Frame::named(name, data)
    }
    fn chunk(&self, index: usize, delta: Value, finish: Value) -> Frame {
        let mut data = if self.protocol == Protocol::Completions {
            json!({"id":self.id,"object":"text_completion","created":self.created,"model":self.model,"choices":[{"index":index,"text":delta.as_str().unwrap_or(""),"logprobs":null,"finish_reason":finish}]})
        } else {
            json!({"id":self.id,"object":"chat.completion.chunk","created":self.created,"model":self.model,"choices":[{"index":index,"delta":delta,"finish_reason":finish}]})
        };
        if self.include_usage {
            data["usage"] = if self.continuous_usage { self.usage_value() } else { Value::Null };
        }
        Frame::json(data)
    }
    pub fn start(&mut self) -> Vec<Frame> {
        if !self.stream_mode.emits_frames() {
            return Vec::new();
        }
        match self.protocol {
            Protocol::Chat => vec![self.chunk(0, json!({"role":"assistant","content":""}), Value::Null)],
            Protocol::Completions => vec![],
            Protocol::Messages => {
                let mut message = self.response();
                message["content"] = json!([]);
                message["stop_reason"] = Value::Null;
                message["usage"]["output_tokens"] = json!(0);
                vec![self.named("message_start", json!({"message":message}))]
            }
            Protocol::Responses => {
                let response = self.response();
                vec![
                    self.named("response.created", json!({"response": response.clone()})),
                    self.named("response.in_progress", json!({"response": response})),
                ]
            }
        }
    }
    fn tool(&self, name: &str) -> Option<&Tool> {
        self.tools.iter().find(|t| t.native_name() == name)
    }
    fn item_id(&self, index: usize) -> String {
        format!("item_{}_{index}", self.id)
    }
    fn item(&self, index: usize, complete: bool) -> Value {
        let status = if self.incomplete_item == Some(index) {
            "incomplete"
        } else if complete {
            "completed"
        } else {
            "in_progress"
        };
        let id = self.item_id(index);
        match &self.outputs[0].blocks[index] {
            Block::Text(text) => {
                let mut part = json!({"type":"output_text","text":text,"annotations":[]});
                if self.logprob_format.is_some() {
                    part["logprobs"] = json!(self.part_logprobs.get(index).cloned().unwrap_or_default());
                }
                json!({"id":id,"type":"message","role":"assistant","status":status,"content":if complete{json!([part])}else{json!([])}})
            }
            Block::Reasoning(text) => {
                json!({"id":id,"type":"reasoning","status":status,"summary":[],"content":if complete{json!([{"type":"reasoning_text","text":text}])}else{json!([])}})
            }
            Block::Tool {
                id: call_id,
                name,
                arguments,
                ..
            } => {
                let tool = self.tool(name);
                if tool.is_some_and(|t| t.custom) {
                    let input = if complete {
                        serde_json::from_str::<Value>(arguments)
                            .ok()
                            .and_then(|v| v.get("input").cloned())
                            .unwrap_or(Value::Null)
                    } else {
                        json!("")
                    };
                    let mut item = json!({"id":id,"type":"custom_tool_call","status":status,"call_id":call_id,"name":tool.unwrap().name,"input":input});
                    if let Some(namespace) = tool.and_then(|t| t.namespace.as_ref()) {
                        item["namespace"] = json!(namespace);
                    }
                    item
                } else {
                    let mut item = json!({"id":id,"type":"function_call","status":status,"call_id":call_id,"name":tool.map(|t|t.name.as_str()).unwrap_or(name),"arguments":if complete{arguments.as_str()}else{""}});
                    if let Some(namespace) = tool.and_then(|t| t.namespace.as_ref()) {
                        item["namespace"] = json!(namespace);
                    }
                    item
                }
            }
        }
    }
    fn anthropic_block(&self, index: usize, complete: bool) -> Value {
        match &self.outputs[0].blocks[index] {
            Block::Text(text) => json!({"type":"text","text":if complete{text.as_str()}else{""}}),
            Block::Reasoning(text) => {
                json!({"type":"thinking","thinking":if complete{text.as_str()}else{""},"signature":if complete{thinking_signature(text)}else{String::new()}})
            }
            Block::Tool {
                id,
                name,
                arguments,
                ..
            } => {
                json!({"type":"tool_use","id":id,"name":name,"input":if complete{serde_json::from_str::<Value>(arguments).unwrap_or(json!({}))}else{json!({})}})
            }
        }
    }
    fn change(&mut self, change: Change) -> Result<Vec<Frame>> {
        let mut frames = vec![];
        match (self.protocol, change) {
            (Protocol::Messages, Change::Start(i)) => {
                if self.stream_mode.raw_sse_frames() {
                    frames.push(self.raw_messages_block_start(i));
                } else {
                    let block = self.anthropic_block(i, false);
                    frames.push(self.named(
                        "content_block_start",
                        json!({"index":i,"content_block":block}),
                    ));
                }
            }
            (Protocol::Messages, Change::Delta(i, text)) => {
                if self.stream_mode.raw_sse_frames() {
                    frames.push(self.raw_messages_delta(i, &text));
                } else {
                    let delta = match &self.outputs[0].blocks[i] {
                        Block::Text(_) => json!({"type":"text_delta","text":text}),
                        Block::Reasoning(_) => json!({"type":"thinking_delta","thinking":text}),
                        Block::Tool { .. } => json!({"type":"input_json_delta","partial_json":text}),
                    };
                    frames.push(self.named("content_block_delta", json!({"index":i,"delta":delta})));
                }
            }
            (Protocol::Messages, Change::End(i)) => {
                if self.stream_mode.raw_sse_frames() {
                    if let Block::Reasoning(text) = &self.outputs[0].blocks[i] {
                        frames.push(self.raw_messages_signature_delta(i, text));
                    }
                    frames.push(self.raw_messages_block_stop(i));
                } else {
                    if let Block::Reasoning(text) = &self.outputs[0].blocks[i] {
                        frames.push(self.named("content_block_delta",json!({"index":i,"delta":{"type":"signature_delta","signature":thinking_signature(text)}})));
                    }
                    frames.push(self.named("content_block_stop", json!({"index":i})));
                }
            }
            (Protocol::Responses, Change::Start(i)) => {
                if self.stream_mode.raw_sse_frames()
                    && let Some(raw_frames) = self.raw_responses_change_start(i)
                {
                    frames.extend(raw_frames);
                } else {
                    frames.push(self.named(
                        "response.output_item.added",
                        json!({"output_index":i,"item":self.item(i,false)}),
                    ));
                    if matches!(
                        &self.outputs[0].blocks[i],
                        Block::Text(_) | Block::Reasoning(_)
                    ) {
                        let kind = if matches!(&self.outputs[0].blocks[i], Block::Text(_)) {
                            "output_text"
                        } else {
                            "reasoning_text"
                        };
                        let mut part = if kind == "output_text" {
                            json!({"type":kind,"text":"","annotations":[]})
                        } else {
                            json!({"type":kind,"text":""})
                        };
                        if kind == "output_text" && self.logprob_format.is_some() { part["logprobs"] = json!([]); }
                        frames.push(self.named("response.content_part.added",json!({"item_id":self.item_id(i),"output_index":i,"content_index":0,"part":part})));
                    }
                }
            }
            (Protocol::Responses, Change::Delta(i, text)) => {
                // Responses text deltas with logprobs attach `frame.data_mut()["logprobs"]`
                // in `apply()`, so they deliberately stay on the DOM path rather than
                // raw pre-serialized frames.
                let needs_value = self.logprob_format.is_some()
                    && matches!(self.outputs[0].blocks[i], Block::Text(_));
                if self.stream_mode.raw_sse_frames() && !needs_value {
                    if let Some(frame) = self.raw_responses_delta(i, &text) {
                        frames.push(frame);
                    }
                } else {
                    let name = match &self.outputs[0].blocks[i] {
                        Block::Text(_) => "response.output_text.delta",
                        Block::Reasoning(_) => "response.reasoning_text.delta",
                        Block::Tool { name, .. } => {
                            if self.tool(name).is_some_and(|t| t.custom) {
                                return Ok(frames);
                            }
                            "response.function_call_arguments.delta"
                        }
                    };
                    let mut data = json!({"item_id":self.item_id(i),"output_index":i,"delta":text});
                    if !matches!(&self.outputs[0].blocks[i], Block::Tool { .. }) {
                        data["content_index"] = json!(0);
                    }
                    frames.push(self.named(name, data));
                }
            }
            (Protocol::Responses, Change::End(i)) => {
                let abandoned = self.outputs[0].is_abandoned(i);
                let custom = self.validate_responses_custom_tool(i, abandoned)?;
                if !custom
                    && self.stream_mode.raw_sse_frames()
                    && let Some(raw_frames) = self.raw_responses_change_end(i)
                {
                    frames.extend(raw_frames);
                } else {
                    // A truncated custom call has no complete input, so its item
                    // reports an empty string instead of the partial arguments.
                    let complete = !(abandoned && custom);
                    let item = self.item(i, complete);
                    match &self.outputs[0].blocks[i] {
                        Block::Text(text) | Block::Reasoning(text) => {
                            let name = if matches!(&self.outputs[0].blocks[i], Block::Text(_)) {
                                "response.output_text.done"
                            } else {
                                "response.reasoning_text.done"
                            };
                            let mut data = json!({"item_id":self.item_id(i),"output_index":i,"content_index":0,"text":text});
                            if name == "response.output_text.done" && self.logprob_format.is_some() {
                                data["logprobs"] = item["content"][0]["logprobs"].clone();
                            }
                            frames.push(self.named(name, data));
                            frames.push(self.named("response.content_part.done",json!({"item_id":self.item_id(i),"output_index":i,"content_index":0,"part":item["content"][0]})));
                        }
                        Block::Tool { .. } => {
                            if item["type"] == "custom_tool_call" {
                                if !item["input"].is_string() {
                                    return Err("custom tool input must be text".into());
                                }
                                if !abandoned {
                                    frames.push(self.named("response.custom_tool_call_input.delta",json!({"item_id":self.item_id(i),"output_index":i,"delta":item["input"]})));
                                    frames.push(self.named("response.custom_tool_call_input.done",json!({"item_id":self.item_id(i),"output_index":i,"input":item["input"]})));
                                }
                            } else {
                                frames.push(self.named("response.function_call_arguments.done",json!({"item_id":self.item_id(i),"output_index":i,"arguments":item["arguments"]})));
                            }
                        }
                    }
                    frames.push(self.named(
                        "response.output_item.done",
                        json!({"output_index":i,"item":item}),
                    ));
                }
            }
            _ => {}
        }
        Ok(frames)
    }
    pub fn apply(&mut self, index: usize, events: Vec<Event>) -> Result<Vec<Frame>> {
        let mut frames = vec![];
        let mut content_logprobs = Vec::new();
        for event in events {
            if self.tool_limit_reached {
                break;
            }
            if matches!(self.tool_choice, ToolChoice::Named(_))
                && matches!(&event, Event::Content(_) | Event::ContentLogprobs(_))
            {
                continue;
            }
            match &event {
                Event::TokenLogprobs(entries) => {
                    if self.protocol != Protocol::Responses {
                        let (options, frontend) = self
                            .logprob_format
                            .as_ref()
                            .ok_or("unexpected logprob entries")?;
                        let echo_offset = self.echo_offsets.get(index).copied().unwrap_or(0);
                        if self.stream_mode.is_streaming() {
                            if !entries.is_empty() {
                                frames.push(self.raw_logprobs_chunk(
                                    index,
                                    entries,
                                    options,
                                    frontend,
                                    echo_offset,
                                )?);
                            }
                        } else {
                            let formatted = entries
                                .iter()
                                .map(|e| {
                                    let mut value =
                                        crate::server::logprobs::format(e, options, frontend)?;
                                    value.offset += echo_offset;
                                    Ok(value)
                                })
                                .collect::<Result<Vec<_>>>()?;
                            self.logprob_entries[index].extend(formatted);
                        }
                    }
                    continue;
                }
                Event::ContentLogprobs(entries) => {
                    if self.protocol == Protocol::Responses {
                        let (options, frontend) = self.logprob_format.as_ref().ok_or("unexpected content logprobs")?;
                        content_logprobs = entries.iter().map(|e| crate::server::logprobs::format(e, options, frontend).map(|e| e.entry))
                            .collect::<Result<_>>()?;
                    }
                    continue;
                }
                _ => {}
            }
            if let Event::ToolBegin {
                index: call_idx,
                name,
                id,
            } = &event
            {
                if self.pending_strict_calls[index].is_some() {
                    return Err("tool call began before the pending strict call ended".into());
                }
                if !self.parallel_tool_calls && self.choice_has_tools(index) {
                    self.tool_limit_reached = true;
                    break;
                }
                if let ToolChoice::Named(selected) = &self.tool_choice {
                    if name != selected {
                        return Err(format!("model emitted tool {name:?}, but tool_choice selects {selected:?}").into());
                    }
                }
                if self.tool_choice != ToolChoice::Auto && self.tool(name).is_none() {
                    return Err(format!("model emitted undeclared tool {name}").into());
                }
                if self.tool(name).is_some_and(|t| t.strict) {
                    self.pending_strict_calls[index] =
                        Some((*call_idx, name.clone(), id.clone(), String::new()));
                    continue;
                }
            }
            if let Event::ToolArguments { index: arg_idx, text } = &event
                && let Some((call_idx, _, _, pending_args)) = &mut self.pending_strict_calls[index]
            {
                if arg_idx != call_idx {
                    return Err("argument index does not match the pending strict call".into());
                }
                pending_args.push_str(text);
                continue;
            }
            let (single, group) = if let Event::ToolEnd { index: end_idx } = &event
                && let Some((pending_idx, ..)) = &self.pending_strict_calls[index]
            {
                if end_idx != pending_idx {
                    return Err("end index does not match the pending strict call".into());
                }
                let (call_idx, name, id, arguments) = self.pending_strict_calls[index].take().unwrap();
                self.strict_validators.get(&name)
                    .ok_or_else(|| format!("missing compiled strict validator for tool {name:?}"))?
                    .validate(&arguments)?;
                (None, Some([
                    Event::ToolBegin {
                        index: call_idx,
                        name,
                        id,
                    },
                    Event::ToolArguments {
                        index: call_idx,
                        text: arguments,
                    },
                    Event::ToolEnd { index: call_idx },
                ]))
            } else {
                (Some(event), None)
            };
            for event in single.into_iter().chain(group.into_iter().flatten()) {
                if self.protocol == Protocol::Chat && self.stream_mode.is_http() {
                    if self.stream_mode.raw_sse_frames() {
                        match event {
                            Event::Content(text) => {
                                if !text.is_empty() {
                                    self.chats[index].ensure_no_open_tool()?;
                                    frames.push(self.raw_chat_text_chunk(index, "content", &text));
                                }
                            }
                            Event::Reasoning(text) => {
                                if !text.is_empty() {
                                    self.chats[index].ensure_no_open_tool()?;
                                    frames.push(self.raw_chat_text_chunk(
                                        index,
                                        "reasoning_content",
                                        &text,
                                    ));
                                }
                            }
                            Event::ToolBegin {
                                index: call_idx,
                                name,
                                id,
                            } => {
                                let id = self.chats[index].record_tool_begin(
                                    call_idx,
                                    &name,
                                    id.as_deref(),
                                )?;
                                frames.push(self.raw_chat_tool_begin_chunk(
                                    index,
                                    call_idx,
                                    &id,
                                    &name,
                                ));
                            }
                            Event::ToolArguments {
                                index: call_idx,
                                text,
                            } => {
                                self.chats[index].push_tool_arguments(call_idx, &text)?;
                                frames.push(self.raw_chat_tool_args_chunk(index, call_idx, &text));
                            }
                            Event::ToolEnd { index: call_idx } => {
                                self.chats[index].record_tool_end(call_idx)?;
                            }
                            Event::TokenLogprobs(_) | Event::ContentLogprobs(_) => {}
                        }
                    } else {
                        match event {
                            Event::Content(text) => self.chats[index].push_content(&text)?,
                            Event::Reasoning(text) => self.chats[index].push_reasoning(&text)?,
                            Event::ToolBegin {
                                index: call_idx,
                                name,
                                id,
                            } => {
                                let _ = self.chats[index].record_tool_begin(
                                    call_idx,
                                    &name,
                                    id.as_deref(),
                                )?;
                            }
                            Event::ToolArguments {
                                index: call_idx,
                                text,
                            } => {
                                self.chats[index].push_tool_arguments(call_idx, &text)?;
                            }
                            Event::ToolEnd { index: call_idx } => {
                                self.chats[index].record_tool_end(call_idx)?;
                            }
                            Event::TokenLogprobs(_) | Event::ContentLogprobs(_) => {}
                        }
                    }
                    continue;
                }
                if self.protocol == Protocol::Completions && self.stream_mode.is_http() {
                    if self.stream_mode.raw_sse_frames() {
                        if let Event::Content(text) = &event {
                            frames.push(self.raw_completions_text_chunk(index, text));
                            continue;
                        }
                        let _ = self.outputs[index].apply(event, &self.id)?;
                    } else {
                        let _ = self.outputs[index].apply(event, &self.id)?;
                    }
                    continue;
                }
                if self.protocol == Protocol::Chat {
                    for delta in self.chats[index].apply(vec![event.clone()])? {
                        frames.push(self.chunk(index, delta, Value::Null));
                    }
                } else if self.protocol == Protocol::Completions {
                    if let Event::Content(text) = &event {
                        frames.push(self.chunk(index, json!(text), Value::Null));
                    }
                }
                for change in self.outputs[index].apply(event, &self.id)? {
                    if let Change::Delta(part, _) = &change {
                        if self.protocol == Protocol::Responses
                            && self.logprob_format.is_some()
                            && matches!(self.outputs[index].blocks[*part], Block::Text(_))
                        {
                            self.part_logprobs
                                .resize_with(self.outputs[index].blocks.len(), Vec::new);
                            self.part_logprobs[*part].extend(content_logprobs.iter().cloned());
                            if self.stream_mode.emits_frames() {
                                let mut deltas = self.change(change)?;
                                for frame in &mut deltas {
                                    if frame.data()["type"] == "response.output_text.delta" {
                                        frame.data_mut()["logprobs"] = json!(content_logprobs);
                                    }
                                }
                                frames.extend(deltas);
                            }
                            content_logprobs.clear();
                            continue;
                        }
                    }
                    if self.stream_mode.emits_frames() {
                        frames.extend(self.change(change)?);
                    } else if self.protocol == Protocol::Responses
                        && let Change::End(i) = change
                    {
                        let _ = self
                            .validate_responses_custom_tool(i, self.outputs[0].is_abandoned(i))?;
                    }
                }
            }
        }
        Ok(frames)
    }
    pub fn finish_warmup(&mut self) -> Vec<Frame> {
        self.reasons[0] = Some("stop");
        self.usage[0] = Usage::default();
        if !self.stream_mode.emits_frames() {
            return Vec::new();
        }
        let response = self.response();
        vec![self.named("response.completed", json!({"response": response}))]
    }
    pub fn finish(
        &mut self,
        index: usize,
        cause: Termination,
        generated: u32,
        cached: u64,
        stop: Option<String>,
    ) -> Result<Vec<Frame>> {
        let cause = if self.tool_limit_reached { Termination::Cancelled } else { cause };
        if let Some((_, name, _, _)) = self.pending_strict_calls[index].take()
            && cause == Termination::Eos
        {
            return Err(format!("incomplete strict tool call {name:?} at end of generation").into());
        }
        let stop = if self.tool_limit_reached { None } else { stop };
        let mut frames = vec![];
        if self.protocol == Protocol::Chat {
            if drops_unfinished_call(cause) {
                self.chats[index].discard_unfinished_call();
            }
            self.chats[index].finish()?;
        }
        let mut abandoned = false;
        if !(self.protocol == Protocol::Chat && self.stream_mode.is_http()) {
            for change in self.outputs[index].finish(cause)? {
                if self.protocol == Protocol::Responses
                    && let Change::End(i) = &change
                {
                    // An abandoned block is incomplete whatever ended it. Any other
                    // block is incomplete only when the output limit cut it short.
                    let truncated = self.outputs[index].is_abandoned(*i);
                    if truncated || cause == Termination::OutputLimit {
                        self.incomplete_item = Some(*i);
                    }
                    abandoned |= truncated;
                }
                if self.stream_mode.emits_frames() {
                    frames.extend(self.change(change)?);
                } else if self.protocol == Protocol::Responses
                    && let Change::End(i) = change
                {
                    let _ = self
                        .validate_responses_custom_tool(i, self.outputs[0].is_abandoned(i))?;
                }
            }
            self.outputs[index].discard_abandoned();
        }
        // The buffered response is rendered after this returns, so the marking
        // outlives the change that set it unless the item is gone.
        if abandoned {
            self.incomplete_item = None;
        }
        if matches!(self.tool_choice, ToolChoice::Required | ToolChoice::Named(_))
            && !self.choice_has_tools(index)
        {
            return Err("required tool choice was not satisfied: the model did not produce a completed tool call".into());
        }
        let reason = if cause == Termination::OutputLimit {
            "length"
        } else if cause != Termination::UserStop && self.choice_has_tools(index) {
            "tool_calls"
        } else {
            "stop"
        };
        self.reasons[index] = Some(reason);
        self.usage[index] = Usage {
            generated,
            cached,
            reasoning: self.usage[index].reasoning,
        };
        self.stop = stop;
        if !self.stream_mode.emits_frames() {
            return Ok(frames);
        }
        // Chat finish frames remain DOM-backed because `server::http` inspects
        // and mutates finish chunks (`frame.data()` / `frame.data_mut()`) for
        // request-level observation metadata. Completions finish chunks do not
        // undergo DOM post-processing and serialize directly in HTTP streaming.
        if self.protocol == Protocol::Chat {
            frames.push(self.chunk(index, json!({}), json!(reason)));
        } else if self.protocol == Protocol::Completions {
            if self.stream_mode.raw_sse_frames() {
                frames.push(self.raw_completions_finish_chunk(index, reason));
            } else {
                frames.push(self.chunk(index, json!(""), json!(reason)));
            }
        }
        if self.reasons.iter().all(Option::is_some) {
            match self.protocol {
                Protocol::Chat => {
                    if self.include_usage {
                        let mut frame = self.chunk(0, Value::Null, Value::Null);
                        frame.data_mut()["choices"] = json!([]);
                        frame.data_mut()["usage"] = self.usage_value();
                        frames.push(frame);
                    }
                    frames.push(Frame::done());
                }
                Protocol::Completions => {
                    if self.include_usage {
                        if self.stream_mode.raw_sse_frames() {
                            frames.push(self.raw_completions_usage_chunk());
                        } else {
                            let mut frame = self.chunk(0, Value::Null, Value::Null);
                            frame.data_mut()["choices"] = json!([]);
                            frame.data_mut()["usage"] = self.usage_value();
                            frames.push(frame);
                        }
                    }
                    frames.push(Frame::done());
                }
                Protocol::Messages => {
                    if self.stream_mode.raw_sse_frames() {
                        frames.push(self.raw_messages_finish_delta());
                        frames.push(Frame::raw_named(
                            "message_stop",
                            r#"{"type":"message_stop"}"#.to_owned(),
                            false,
                            None,
                        ));
                    } else {
                        frames.push(self.named(
                            "message_delta",
                            json!({
                                "delta": {
                                    "stop_reason": self.messages_stop_reason(),
                                    "stop_sequence": self.stop,
                                },
                                "usage": self.usage_value(),
                            }),
                        ));
                        frames.push(self.named("message_stop", json!({})));
                    }
                }
                Protocol::Responses => {
                    let response = self.response();
                    frames.push(self.named(
                        if reason == "length" {
                            "response.incomplete"
                        } else {
                            "response.completed"
                        },
                        json!({"response":response}),
                    ));
                }
            }
        }
        Ok(frames)
    }
    pub fn usage_value(&self) -> Value {
        let prompt_tokens: usize = self.prompts.iter().map(|p| p.tokens).sum();
        let image_tokens: usize = self.prompts.iter().map(|p| p.image_tokens).sum();
        let generated: u64 = self.usage.iter().map(|u| u.generated as u64).sum();
        let reasoning: u64 = self.usage.iter().map(|u| u.reasoning as u64).sum();
        // Prompt usage counts each input once even with n > 1. Use its first
        // choice's admission lookup, independent of completion order or reuse
        // by later siblings after that choice has published a checkpoint.
        let cached: u64 = self
            .usage
            .iter()
            .step_by(self.choices_per_prompt)
            .map(|u| u.cached)
            .sum();
        match self.protocol {
            Protocol::Chat | Protocol::Completions => {
                let mut details = json!({"cached_tokens":cached});
                if image_tokens > 0 {
                    details["multimodal_tokens"] = json!({"image":image_tokens});
                }
                let mut usage = json!({"prompt_tokens":prompt_tokens,"completion_tokens":generated,"total_tokens":prompt_tokens as u64+generated,"prompt_tokens_details":details});
                if self.protocol == Protocol::Chat {
                    usage["completion_tokens_details"] = json!({"reasoning_tokens":reasoning});
                }
                usage
            }
            Protocol::Messages => {
                json!({"input_tokens":prompt_tokens as u64-cached,"output_tokens":generated,"cache_creation_input_tokens":0,"cache_read_input_tokens":cached})
            }
            Protocol::Responses => {
                json!({"input_tokens":prompt_tokens,"output_tokens":generated,"total_tokens":prompt_tokens as u64+generated,"input_tokens_details":{"cached_tokens":cached},"output_tokens_details":{"reasoning_tokens":reasoning}})
            }
        }
    }
    pub fn response(&self) -> Value {
        match self.protocol {
            Protocol::Chat => {
                let mut response = json!({"id":self.id,"object":"chat.completion","created":self.created,"model":self.model,"choices":[{"index":0,"message":self.chats[0].message(),"finish_reason":self.reasons[0]}],"usage":self.usage_value()});
                if self.logprob_format.is_some() {
                    response["choices"][0]["logprobs"] = crate::server::logprobs::chat(&self.logprob_entries[0]);
                }
                if self.prompt_format.is_some() { response["prompt_logprobs"] = json!(self.prompt_values[0]); }
                response
            }
            Protocol::Completions => {
                json!({"id":self.id,"object":"text_completion","created":self.created,"model":self.model,"choices":self.outputs.iter().enumerate().map(|(i,o)| {
                    let logprobs = if self.logprob_format.is_some() {
                        let generated = crate::server::logprobs::legacy(&self.logprob_entries[i]);
                        if self.echo_logprobs {
                            let mut prompt = self.prompt_legacy[i].clone();
                            crate::server::logprobs::append_legacy(&mut prompt, generated);
                            prompt
                        } else { generated }
                    } else { Value::Null };
                    let mut choice = json!({"index":i,"text":o.text(),"logprobs":logprobs,"finish_reason":self.reasons[i]});
                    if self.prompt_format.is_some() { choice["prompt_logprobs"] = json!(self.prompt_values[i]); }
                    choice
                }).collect::<Vec<_>>(),"usage":self.usage_value()})
            }
            Protocol::Messages => {
                json!({"id":self.id,"type":"message","role":"assistant","model":self.model,"content":(0..self.outputs[0].blocks.len()).map(|i|self.anthropic_block(i,true)).collect::<Vec<_>>(),"stop_reason":self.messages_stop_reason(),"stop_sequence":self.stop,"usage":self.usage_value()})
            }
            Protocol::Responses => {
                let complete = self.reasons[0].is_some();
                let incomplete = self.reasons[0] == Some("length");
                let tool_choice = match &self.tool_choice {
                    ToolChoice::Auto => json!("auto"),
                    ToolChoice::None => json!("none"),
                    ToolChoice::Required => json!("required"),
                    ToolChoice::Named(name) => json!({
                        "type": if self.tool(name).is_some_and(|tool| tool.custom) { "custom" } else { "function" },
                        "name": name,
                    }),
                };
                let text_format = self
                    .text_format
                    .clone()
                    .unwrap_or_else(|| json!({"type": "text"}));
                json!({"id":self.id,"object":"response","created_at":self.created,"model":self.model,"status":if !complete{"in_progress"}else if incomplete{"incomplete"}else{"completed"},"error":null,"incomplete_details":if incomplete{json!({"reason":"max_output_tokens"})}else{Value::Null},"output":(0..self.outputs[0].blocks.len()).map(|i|self.item(i,complete)).collect::<Vec<_>>(),"usage":if complete{self.usage_value()}else{Value::Null},"store":false,"previous_response_id":self.previous_response_id,"metadata":self.metadata,"parallel_tool_calls":self.parallel_tool_calls,"tool_choice":tool_choice,"tools":self.responses_tools,"text":{"format":text_format}})
            }
        }
    }
    pub fn failure(&mut self, error: &crate::Error) -> Frame {
        let body = self.protocol.failure(error);
        match self.protocol {
            Protocol::Messages => Frame::named("error", body),
            Protocol::Responses => {
                let mut response = self.response();
                response["status"] = json!("failed");
                response["error"] =
                    json!({"code":body["error"]["code"],"message":body["error"]["message"]});
                self.named("response.failed", json!({"response":response}))
            }
            _ => Frame::json(body),
        }
    }
}

#[cfg(test)]
mod fast_encode_tests {
    use super::*;

    fn test_tool(name: &str, custom: bool) -> Tool {
        Tool {
            name: name.to_owned(),
            namespace: None,
            namespace_description: None,
            description: String::new(),
            parameters: json!({"type": "object"}),
            raw_parameters: None,
            declared_parameters: true,
            strict: false,
            custom,
            grammar: None,
        }
    }

    fn new_encoder(
        protocol: Protocol,
        id: &str,
        model: &str,
        choices: usize,
        prompts: Vec<PromptUsage>,
        tools: Vec<Tool>,
        include_usage: bool,
        continuous_usage: bool,
    ) -> Encoder {
        let mut enc = Encoder::new(
            protocol,
            id.to_owned(),
            model.to_owned(),
            1_765_432_100,
            choices,
            prompts,
            tools,
            ToolChoice::Auto,
            true,
            include_usage,
            json!({}),
        );
        enc.set_continuous_usage(continuous_usage);
        enc
    }

    fn assert_frames_byte_exact(label: &str, legacy: Vec<Frame>, fast: Vec<Frame>) {
        assert!(
            !legacy.is_empty(),
            "{label}: expected at least one frame to compare"
        );
        assert_eq!(
            legacy.len(),
            fast.len(),
            "{label}: frame count mismatch ({} vs {})",
            legacy.len(),
            fast.len()
        );
        for (idx, (a, b)) in legacy.into_iter().zip(fast.into_iter()).enumerate() {
            assert_eq!(a.event, b.event, "{label}[{idx}]: event mismatch");
            assert_eq!(a.done, b.done, "{label}[{idx}]: done mismatch");
            assert_eq!(
                a.has_stream_text(),
                b.has_stream_text(),
                "{label}[{idx}]: has_stream_text mismatch"
            );
            assert_eq!(
                a.sequence_number(),
                b.sequence_number(),
                "{label}[{idx}]: sequence_number mismatch"
            );
            assert_eq!(
                a.event_type(),
                b.event_type(),
                "{label}[{idx}]: event_type mismatch"
            );
            assert_eq!(
                a.into_json_text(),
                b.into_json_text(),
                "{label}[{idx}]: serialized JSON differs"
            );
        }
    }

    #[test]
    fn push_json_string_and_u64_match_serde_json_byte_for_byte() {
        for n in [0u64, 1, 7, 9, 10, 42, 99, 100, 123_456_789, u32::MAX as u64, u64::MAX] {
            let mut out = String::new();
            push_u64(&mut out, n);
            assert_eq!(out, n.to_string(), "u64 mismatch for {n}");
        }

        // Every ASCII code point 0x00..=0x7f individually.
        for b in 0u8..=0x7f {
            let s = (b as char).to_string();
            let mut out = String::new();
            push_json_string(&mut out, &s);
            assert_eq!(
                out,
                serde_json::to_string(&s).unwrap(),
                "byte 0x{b:02x} mismatch"
            );
        }

        // Empty, plain ASCII, escapes, CJK, emoji, line/paragraph separators, replacement char.
        for sample in [
            "",
            "hello world",
            "line1\nline2\r\n\t\"quoted\"\\slash\x08\x0c\x00\x1fend",
            "café 世界 🚀 \u{2028}\u{2029}\u{FEFF}\u{FFFD}",
            "{\"key\":\"value\\nwith \\\"quotes\\\"\",\"n\":42}",
        ] {
            let mut out = String::new();
            push_json_string(&mut out, sample);
            assert_eq!(out, serde_json::to_string(sample).unwrap(), "sample={sample:?}");
        }
    }

    #[test]
    fn raw_streaming_frames_match_dom_encoder_byte_for_byte_across_all_protocols() {
        let events = vec![
            Event::Reasoning("plan \"step 1\"\nline 2 世界".into()),
            Event::Reasoning(String::new()),
            Event::Content("answer 🚀\t\\ok\x07".into()),
            Event::Content(String::new()),
            Event::ToolBegin {
                index: 0,
                name: "lookup".into(),
                id: Some("call_abc".into()),
            },
            Event::ToolArguments {
                index: 0,
                text: "{\"q\":\"hello\\n".into(),
            },
            Event::ToolArguments {
                index: 0,
                text: "world\"}".into(),
            },
            Event::ToolEnd { index: 0 },
        ];

        // 1. Chat: include_usage=false, include_usage=true (null usage), and continuous_usage=true (with image + cached + reasoning).
        for (include_usage, continuous_usage, image_tokens) in [
            (false, false, 0usize),
            (true, false, 0usize),
            (true, true, 0usize),
            (true, true, 256usize),
        ] {
            let prompts = vec![PromptUsage {
                tokens: 512,
                image_tokens,
            }];
            let mut legacy = new_encoder(
                Protocol::Chat,
                "chatcmpl-\"test\"\\1",
                "deepseek/v4.1-flash",
                1,
                prompts.clone(),
                vec![test_tool("lookup", false)],
                include_usage,
                continuous_usage,
            );
            let mut fast = new_encoder(
                Protocol::Chat,
                "chatcmpl-\"test\"\\1",
                "deepseek/v4.1-flash",
                1,
                prompts,
                vec![test_tool("lookup", false)],
                include_usage,
                continuous_usage,
            );
            fast.set_stream_mode(true);
            legacy.report_cached_tokens(0, 128);
            fast.report_cached_tokens(0, 128);

            let mut l_frames = legacy.start();
            let mut f_frames = fast.start();
            for (step, ev) in events.iter().enumerate() {
                legacy.observe_generated_token(0);
                fast.observe_generated_token(0);
                legacy.report_reasoning_tokens(0, (step as u32).min(2));
                fast.report_reasoning_tokens(0, (step as u32).min(2));
                l_frames.extend(legacy.apply(0, vec![ev.clone()]).unwrap());
                f_frames.extend(fast.apply(0, vec![ev.clone()]).unwrap());
            }
            l_frames.extend(legacy.finish(0, Termination::Eos, 8, 128, None).unwrap());
            f_frames.extend(fast.finish(0, Termination::Eos, 8, 128, None).unwrap());
            assert_frames_byte_exact(
                &format!("chat inc={include_usage} cont={continuous_usage} img={image_tokens}"),
                l_frames,
                f_frames,
            );
        }

        // 1b. Multi-choice (n = 2) Chat streaming parity across choices 0 and 1.
        for (include_usage, continuous_usage) in [(false, false), (true, true)] {
            let prompts = vec![PromptUsage {
                tokens: 256,
                image_tokens: 0,
            }];
            let mut legacy = new_encoder(
                Protocol::Chat,
                "chatcmpl-multi-\"n2\"",
                "deepseek/v4.1-flash",
                2,
                prompts.clone(),
                vec![test_tool("lookup", false)],
                include_usage,
                continuous_usage,
            );
            let mut fast = new_encoder(
                Protocol::Chat,
                "chatcmpl-multi-\"n2\"",
                "deepseek/v4.1-flash",
                2,
                prompts,
                vec![test_tool("lookup", false)],
                include_usage,
                continuous_usage,
            );
            fast.set_stream_mode(true);
            legacy.report_cached_tokens(0, 64);
            fast.report_cached_tokens(0, 64);

            let mut l_frames = legacy.start();
            let mut f_frames = fast.start();
            for choice in 0..2 {
                for (step, ev) in events.iter().enumerate() {
                    legacy.observe_generated_token(choice);
                    fast.observe_generated_token(choice);
                    legacy.report_reasoning_tokens(choice, (step as u32).min(2));
                    fast.report_reasoning_tokens(choice, (step as u32).min(2));
                    l_frames.extend(legacy.apply(choice, vec![ev.clone()]).unwrap());
                    f_frames.extend(fast.apply(choice, vec![ev.clone()]).unwrap());
                }
                l_frames.extend(legacy.finish(choice, Termination::Eos, 8, 64, None).unwrap());
                f_frames.extend(fast.finish(choice, Termination::Eos, 8, 64, None).unwrap());
            }
            assert_frames_byte_exact(
                &format!("chat-n2 inc={include_usage} cont={continuous_usage}"),
                l_frames,
                f_frames,
            );
        }

        // 2. Completions (multi-choice + empty chunk + continuous usage).
        let comp_events = vec![
            Event::Content("hello ".into()),
            Event::Content(String::new()),
            Event::Content("world\n\"quoted\"".into()),
        ];
        for (include_usage, continuous_usage) in [(false, false), (true, true)] {
            let prompts = vec![PromptUsage {
                tokens: 64,
                image_tokens: 0,
            }];
            let mut legacy = new_encoder(
                Protocol::Completions,
                "cmpl-42",
                "deepseek-v4.1",
                2,
                prompts.clone(),
                vec![],
                include_usage,
                continuous_usage,
            );
            let mut fast = new_encoder(
                Protocol::Completions,
                "cmpl-42",
                "deepseek-v4.1",
                2,
                prompts,
                vec![],
                include_usage,
                continuous_usage,
            );
            fast.set_stream_mode(true);
            let mut l_frames = legacy.start();
            let mut f_frames = fast.start();
            for choice in 0..2 {
                for ev in &comp_events {
                    legacy.observe_generated_token(choice);
                    fast.observe_generated_token(choice);
                    l_frames.extend(legacy.apply(choice, vec![ev.clone()]).unwrap());
                    f_frames.extend(fast.apply(choice, vec![ev.clone()]).unwrap());
                }
                l_frames.extend(legacy.finish(choice, Termination::Eos, 3, 16, None).unwrap());
                f_frames.extend(fast.finish(choice, Termination::Eos, 3, 16, None).unwrap());
            }
            assert_frames_byte_exact(
                &format!("completions inc={include_usage} cont={continuous_usage}"),
                l_frames,
                f_frames,
            );
        }

        // 3. Messages & 4. Responses (reasoning + text + tool arguments + custom tool).
        for protocol in [Protocol::Messages, Protocol::Responses] {
            let prompts = vec![PromptUsage {
                tokens: 100,
                image_tokens: 0,
            }];
            let tools = vec![test_tool("lookup", false), test_tool("sql_exec", true)];
            let mut proto_events = events.clone();
            proto_events.extend([
                Event::ToolBegin {
                    index: 1,
                    name: "sql_exec".into(),
                    id: Some("call_custom".into()),
                },
                Event::ToolArguments {
                    index: 1,
                    text: "{\"input\":\"SELECT 1\"}".into(),
                },
                Event::ToolEnd { index: 1 },
            ]);
            let mut legacy = new_encoder(
                protocol,
                "resp-\"id\"\\9",
                "deepseek-v4.1",
                1,
                prompts.clone(),
                tools.clone(),
                false,
                false,
            );
            let mut fast = new_encoder(
                protocol,
                "resp-\"id\"\\9",
                "deepseek-v4.1",
                1,
                prompts,
                tools,
                false,
                false,
            );
            fast.set_stream_mode(true);
            let mut l_frames = legacy.start();
            let mut f_frames = fast.start();
            for ev in &proto_events {
                l_frames.extend(legacy.apply(0, vec![ev.clone()]).unwrap());
                f_frames.extend(fast.apply(0, vec![ev.clone()]).unwrap());
            }
            l_frames.extend(legacy.finish(0, Termination::Eos, 12, 32, None).unwrap());
            f_frames.extend(fast.finish(0, Termination::Eos, 12, 32, None).unwrap());
            assert_frames_byte_exact(&format!("{protocol:?}"), l_frames, f_frames);
            assert_eq!(legacy.response(), fast.response());
            if protocol == Protocol::Responses {
                assert_eq!(legacy.assistant_message(), fast.assistant_message());
            }
        }
    }

    #[test]
    fn non_streaming_mode_skips_all_frames_and_matches_response_and_validation() {
        let events = vec![
            Event::Reasoning("thought".into()),
            Event::Content("hello 世界".into()),
            Event::ToolBegin {
                index: 0,
                name: "lookup".into(),
                id: Some("call_1".into()),
            },
            Event::ToolArguments {
                index: 0,
                text: "{\"a\":1}".into(),
            },
            Event::ToolEnd { index: 0 },
        ];

        for protocol in [
            Protocol::Chat,
            Protocol::Completions,
            Protocol::Messages,
            Protocol::Responses,
        ] {
            let prompts = vec![PromptUsage {
                tokens: 128,
                image_tokens: 0,
            }];
            let tools = if protocol == Protocol::Completions {
                vec![]
            } else {
                vec![test_tool("lookup", false)]
            };
            let used_events: Vec<Event> = if protocol == Protocol::Completions {
                vec![Event::Content("hello ".into()), Event::Content("world".into())]
            } else {
                events.clone()
            };
            let mut legacy = new_encoder(
                protocol,
                "nonstream-1",
                "deepseek-v4.1",
                1,
                prompts.clone(),
                tools.clone(),
                true,
                false,
            );
            let mut fast = new_encoder(
                protocol,
                "nonstream-1",
                "deepseek-v4.1",
                1,
                prompts,
                tools,
                true,
                false,
            );
            fast.set_stream_mode(false);

            assert!(fast.start().is_empty(), "{protocol:?} start must emit 0 frames");
            let _ = legacy.start();
            for ev in &used_events {
                let _ = legacy.apply(0, vec![ev.clone()]).unwrap();
                let frames = fast.apply(0, vec![ev.clone()]).unwrap();
                assert!(
                    frames.is_empty(),
                    "{protocol:?} non-streaming apply must emit 0 frames"
                );
            }
            let _ = legacy.finish(0, Termination::Eos, 5, 64, None).unwrap();
            let fin_frames = fast.finish(0, Termination::Eos, 5, 64, None).unwrap();
            assert!(
                fin_frames.is_empty(),
                "{protocol:?} non-streaming finish must emit 0 frames"
            );
            assert_eq!(legacy.response(), fast.response(), "{protocol:?} response mismatch");
        }

        // Verify non-streaming Responses still rejects invalid custom tool arguments!
        let mut resp_ns = new_encoder(
            Protocol::Responses,
            "resp-bad-custom",
            "deepseek-v4.1",
            1,
            vec![PromptUsage {
                tokens: 16,
                image_tokens: 0,
            }],
            vec![test_tool("sql_exec", true)],
            false,
            false,
        );
        resp_ns.set_stream_mode(false);
        resp_ns
            .apply(
                0,
                vec![
                    Event::ToolBegin {
                        index: 0,
                        name: "sql_exec".into(),
                        id: Some("call_bad".into()),
                    },
                    Event::ToolArguments {
                        index: 0,
                        text: "{\"input\":123}".into(),
                    },
                ],
            )
            .unwrap();
        let err = resp_ns.apply(0, vec![Event::ToolEnd { index: 0 }]).unwrap_err();
        assert!(
            err.to_string().contains("custom tool input must be text"),
            "unexpected error: {err}"
        );
    }

    #[test]
    #[should_panic(expected = "cannot access DOM data on a raw pre-serialized streaming frame")]
    fn raw_streaming_frame_data_accessor_panics() {
        let mut enc = new_encoder(
            Protocol::Chat,
            "chatcmpl-raw-guard",
            "deepseek-v4.1",
            1,
            vec![PromptUsage {
                tokens: 16,
                image_tokens: 0,
            }],
            vec![],
            false,
            false,
        );
        enc.set_stream_mode(true);
        let frames = enc
            .apply(0, vec![Event::Content("hello".into())])
            .unwrap();
        assert_eq!(frames.len(), 1);
        let _ = frames[0].data();
    }

    #[test]
    #[should_panic(expected = "cannot access DOM data on a raw pre-serialized streaming frame")]
    fn raw_streaming_frame_data_mut_accessor_panics() {
        let mut enc = new_encoder(
            Protocol::Chat,
            "chatcmpl-raw-guard-mut",
            "deepseek-v4.1",
            1,
            vec![PromptUsage {
                tokens: 16,
                image_tokens: 0,
            }],
            vec![],
            false,
            false,
        );
        enc.set_stream_mode(true);
        let mut frames = enc
            .apply(0, vec![Event::Content("hello".into())])
            .unwrap();
        assert_eq!(frames.len(), 1);
        let _ = frames[0].data_mut();
    }

    #[test]
    fn chat_http_modes_reject_content_reasoning_and_nested_tool_while_tool_open() {
        for mode in [None, Some(true), Some(false)] {
            let mut enc = new_encoder(
                Protocol::Chat,
                "chatcmpl-open-tool",
                "deepseek-v4.1",
                1,
                vec![PromptUsage {
                    tokens: 16,
                    image_tokens: 0,
                }],
                vec![test_tool("lookup", false)],
                false,
                false,
            );
            if let Some(streaming) = mode {
                enc.set_stream_mode(streaming);
            }
            enc.apply(
                0,
                vec![Event::ToolBegin {
                    index: 0,
                    name: "lookup".into(),
                    id: Some("call_0".into()),
                }],
            )
            .unwrap();

            // Empty Content/Reasoning stays a no-op, matching ResponseOutput::apply.
            assert!(enc.apply(0, vec![Event::Content(String::new())]).unwrap().is_empty());
            assert!(enc.apply(0, vec![Event::Reasoning(String::new())]).unwrap().is_empty());

            // Non-empty Content, non-empty Reasoning, and overlapping ToolBegin must fail.
            for bad_event in [
                Event::Content("trailing".into()),
                Event::Reasoning("thought".into()),
                Event::ToolBegin {
                    index: 1,
                    name: "lookup".into(),
                    id: Some("call_1".into()),
                },
            ] {
                let err = enc.apply(0, vec![bad_event]).unwrap_err();
                assert_eq!(
                    err.to_string(),
                    "incomplete emitted tool call",
                    "mode={mode:?}"
                );
            }

            // Because state was left intact, completing the open tool call still succeeds.
            enc.apply(
                0,
                vec![
                    Event::ToolArguments {
                        index: 0,
                        text: "{\"q\":\"ok\"}".into(),
                    },
                    Event::ToolEnd { index: 0 },
                ],
            )
            .unwrap();
            enc.apply(0, vec![Event::Content("done".into())]).unwrap();
            enc.finish(0, Termination::Eos, 4, 0, None).unwrap();
            if mode != Some(true) {
                let msg = &enc.response()["choices"][0]["message"];
                assert_eq!(msg["content"], "done");
                assert_eq!(msg["tool_calls"].as_array().unwrap().len(), 1);
            }
        }
    }

    #[test]
    fn set_stream_mode_and_set_logprobs_are_order_independent() {
        let frontend = std::sync::Arc::new(crate::server::output::tests::frontend(&["hello"]));
        let opts = Some(crate::server::inference::LogprobOptions {
            top: 1,
            token_ids: true,
            ids: vec![],
        });
        let entry = crate::server::token_spans::ReturnedLogprob {
            value: crate::execution::TokenLogprobs {
                token: 0,
                logprob: -0.5,
                top: vec![(0, -0.5)],
            },
            start: 0,
            text_offset: 0,
            silent: false,
        };
        let events = vec![
            Event::TokenLogprobs(vec![entry]),
            Event::Content("hello".into()),
        ];

        for streaming in [false, true] {
            let mut logprobs_first = new_encoder(
                Protocol::Chat,
                "chatcmpl-order",
                "deepseek-v4.1",
                1,
                vec![PromptUsage {
                    tokens: 8,
                    image_tokens: 0,
                }],
                vec![],
                false,
                false,
            );
            logprobs_first.set_logprobs(opts.clone(), frontend.clone());
            logprobs_first.set_stream_mode(streaming);

            let mut stream_first = new_encoder(
                Protocol::Chat,
                "chatcmpl-order",
                "deepseek-v4.1",
                1,
                vec![PromptUsage {
                    tokens: 8,
                    image_tokens: 0,
                }],
                vec![],
                false,
                false,
            );
            stream_first.set_stream_mode(streaming);
            stream_first.set_logprobs(opts.clone(), frontend.clone());

            let f_a = logprobs_first.apply(0, events.clone()).unwrap();
            let f_b = stream_first.apply(0, events.clone()).unwrap();
            let fin_a = logprobs_first
                .finish(0, Termination::Eos, 1, 0, None)
                .unwrap();
            let fin_b = stream_first
                .finish(0, Termination::Eos, 1, 0, None)
                .unwrap();
            if streaming {
                assert_frames_byte_exact("order-apply", f_a, f_b);
                assert_frames_byte_exact("order-finish", fin_a, fin_b);
            } else {
                assert!(f_a.is_empty() && f_b.is_empty());
                assert!(fin_a.is_empty() && fin_b.is_empty());
                assert_eq!(logprobs_first.response(), stream_first.response());
                assert_eq!(
                    logprobs_first.response()["choices"][0]["logprobs"]["content"]
                        .as_array()
                        .unwrap()
                        .len(),
                    1
                );
            }
        }
    }

    #[test]
    #[ignore = "manual release benchmark (--release -- --ignored --nocapture)"]
    fn bench_protocol_encoder_100k_streaming_and_nonstreaming() {
        use std::hint::black_box;
        use std::time::Instant;

        const TOKENS: usize = 100_000;
        let samples = [
            " the",
            " function",
            " returns",
            " \"value\"\n",
            " café",
            " ==",
            " 42",
            " // 世界\n",
        ];

        // 1. Chat streaming (standard)
        let mut legacy_frames = Vec::with_capacity(TOKENS);
        let t0 = Instant::now();
        {
            let mut enc = new_encoder(
                Protocol::Chat,
                "chatcmpl-bench-0001",
                "deepseek-ai/DeepSeek-V4.1-Flash",
                1,
                vec![PromptUsage {
                    tokens: 2048,
                    image_tokens: 0,
                }],
                vec![],
                true,
                false,
            );
            for i in 0..TOKENS {
                let text = samples[i & 7];
                for frame in enc.apply(0, vec![Event::Content(text.to_owned())]).unwrap() {
                    let _ = black_box(frame.has_stream_text());
                    legacy_frames.push(black_box(frame.into_json_text()));
                }
            }
        }
        let legacy_chat_stream_ns = t0.elapsed().as_nanos() as f64 / TOKENS as f64;

        let mut fast_frames = Vec::with_capacity(TOKENS);
        let t1 = Instant::now();
        {
            let mut enc = new_encoder(
                Protocol::Chat,
                "chatcmpl-bench-0001",
                "deepseek-ai/DeepSeek-V4.1-Flash",
                1,
                vec![PromptUsage {
                    tokens: 2048,
                    image_tokens: 0,
                }],
                vec![],
                true,
                false,
            );
            enc.set_stream_mode(true);
            for i in 0..TOKENS {
                let text = samples[i & 7];
                for frame in enc.apply(0, vec![Event::Content(text.to_owned())]).unwrap() {
                    let _ = black_box(frame.has_stream_text());
                    fast_frames.push(black_box(frame.into_json_text()));
                }
            }
        }
        let fast_chat_stream_ns = t1.elapsed().as_nanos() as f64 / TOKENS as f64;
        assert_eq!(legacy_frames, fast_frames);
        drop(legacy_frames);
        drop(fast_frames);

        // 2. Chat streaming (continuous_usage=true)
        let mut legacy_cu_frames = Vec::with_capacity(TOKENS);
        let t2 = Instant::now();
        {
            let mut enc = new_encoder(
                Protocol::Chat,
                "chatcmpl-bench-0002",
                "deepseek-ai/DeepSeek-V4.1-Flash",
                1,
                vec![PromptUsage {
                    tokens: 2048,
                    image_tokens: 0,
                }],
                vec![],
                true,
                true,
            );
            for i in 0..TOKENS {
                enc.observe_generated_token(0);
                let text = samples[i & 7];
                for frame in enc.apply(0, vec![Event::Content(text.to_owned())]).unwrap() {
                    legacy_cu_frames.push(black_box(frame.into_json_text()));
                }
            }
        }
        let legacy_chat_cu_ns = t2.elapsed().as_nanos() as f64 / TOKENS as f64;

        let mut fast_cu_frames = Vec::with_capacity(TOKENS);
        let t3 = Instant::now();
        {
            let mut enc = new_encoder(
                Protocol::Chat,
                "chatcmpl-bench-0002",
                "deepseek-ai/DeepSeek-V4.1-Flash",
                1,
                vec![PromptUsage {
                    tokens: 2048,
                    image_tokens: 0,
                }],
                vec![],
                true,
                true,
            );
            enc.set_stream_mode(true);
            for i in 0..TOKENS {
                enc.observe_generated_token(0);
                let text = samples[i & 7];
                for frame in enc.apply(0, vec![Event::Content(text.to_owned())]).unwrap() {
                    fast_cu_frames.push(black_box(frame.into_json_text()));
                }
            }
        }
        let fast_chat_cu_ns = t3.elapsed().as_nanos() as f64 / TOKENS as f64;
        assert_eq!(legacy_cu_frames, fast_cu_frames);
        drop(legacy_cu_frames);
        drop(fast_cu_frames);

        // 3. Chat non-streaming (frames dropped on floor in HTTP handler)
        let t4 = Instant::now();
        let legacy_ns_resp = {
            let mut enc = new_encoder(
                Protocol::Chat,
                "chatcmpl-bench-0003",
                "deepseek-ai/DeepSeek-V4.1-Flash",
                1,
                vec![PromptUsage {
                    tokens: 2048,
                    image_tokens: 0,
                }],
                vec![],
                true,
                false,
            );
            for i in 0..TOKENS {
                let text = samples[i & 7];
                let _ = black_box(enc.apply(0, vec![Event::Content(text.to_owned())]).unwrap());
            }
            let _ = enc.finish(0, Termination::Eos, TOKENS as u32, 0, None).unwrap();
            enc.response()
        };
        let legacy_chat_nonstream_ns = t4.elapsed().as_nanos() as f64 / TOKENS as f64;

        let t5 = Instant::now();
        let fast_ns_resp = {
            let mut enc = new_encoder(
                Protocol::Chat,
                "chatcmpl-bench-0003",
                "deepseek-ai/DeepSeek-V4.1-Flash",
                1,
                vec![PromptUsage {
                    tokens: 2048,
                    image_tokens: 0,
                }],
                vec![],
                true,
                false,
            );
            enc.set_stream_mode(false);
            for i in 0..TOKENS {
                let text = samples[i & 7];
                let _ = black_box(enc.apply(0, vec![Event::Content(text.to_owned())]).unwrap());
            }
            let _ = enc.finish(0, Termination::Eos, TOKENS as u32, 0, None).unwrap();
            enc.response()
        };
        let fast_chat_nonstream_ns = t5.elapsed().as_nanos() as f64 / TOKENS as f64;
        assert_eq!(legacy_ns_resp, fast_ns_resp);

        // 4. Responses streaming (WebSocket / SSE)
        let mut legacy_resp_frames = Vec::with_capacity(TOKENS + 4);
        let t6 = Instant::now();
        {
            let mut enc = new_encoder(
                Protocol::Responses,
                "resp-bench-0004",
                "deepseek-ai/DeepSeek-V4.1-Flash",
                1,
                vec![PromptUsage {
                    tokens: 2048,
                    image_tokens: 0,
                }],
                vec![],
                false,
                false,
            );
            for i in 0..TOKENS {
                let text = samples[i & 7];
                for frame in enc.apply(0, vec![Event::Content(text.to_owned())]).unwrap() {
                    let _ = black_box(frame.sequence_number());
                    legacy_resp_frames.push(black_box(frame.into_json_text()));
                }
            }
        }
        let legacy_resp_stream_ns = t6.elapsed().as_nanos() as f64 / TOKENS as f64;

        let mut fast_resp_frames = Vec::with_capacity(TOKENS + 4);
        let t7 = Instant::now();
        {
            let mut enc = new_encoder(
                Protocol::Responses,
                "resp-bench-0004",
                "deepseek-ai/DeepSeek-V4.1-Flash",
                1,
                vec![PromptUsage {
                    tokens: 2048,
                    image_tokens: 0,
                }],
                vec![],
                false,
                false,
            );
            enc.set_stream_mode(true);
            for i in 0..TOKENS {
                let text = samples[i & 7];
                for frame in enc.apply(0, vec![Event::Content(text.to_owned())]).unwrap() {
                    let _ = black_box(frame.sequence_number());
                    fast_resp_frames.push(black_box(frame.into_json_text()));
                }
            }
        }
        let fast_resp_stream_ns = t7.elapsed().as_nanos() as f64 / TOKENS as f64;
        assert_eq!(legacy_resp_frames, fast_resp_frames);

        eprintln!(
            "BENCH chat_stream:      legacy={legacy_chat_stream_ns:.1} ns/tok fast={fast_chat_stream_ns:.1} ns/tok speedup={:.2}x",
            legacy_chat_stream_ns / fast_chat_stream_ns
        );
        eprintln!(
            "BENCH chat_stream_cu:   legacy={legacy_chat_cu_ns:.1} ns/tok fast={fast_chat_cu_ns:.1} ns/tok speedup={:.2}x",
            legacy_chat_cu_ns / fast_chat_cu_ns
        );
        eprintln!(
            "BENCH chat_nonstream:   legacy={legacy_chat_nonstream_ns:.1} ns/tok fast={fast_chat_nonstream_ns:.1} ns/tok speedup={:.2}x",
            legacy_chat_nonstream_ns / fast_chat_nonstream_ns
        );
        eprintln!(
            "BENCH responses_stream: legacy={legacy_resp_stream_ns:.1} ns/tok fast={fast_resp_stream_ns:.1} ns/tok speedup={:.2}x",
            legacy_resp_stream_ns / fast_resp_stream_ns
        );
    }

    #[test]
    fn raw_logprobs_chunk_matches_dom_frame_byte_for_byte_and_rejects_messages() {
        use crate::execution::TokenLogprobs;
        use crate::server::inference::LogprobOptions;
        use crate::server::token_spans::ReturnedLogprob;
        use std::sync::Arc;

        let frontend = Arc::new(crate::server::stops::string_tests::frontend());
        let entries = vec![
            ReturnedLogprob {
                value: TokenLogprobs {
                    token: 0,
                    logprob: -0.0,
                    top: vec![(0, -0.0), (1, f32::MIN_POSITIVE), (2, f32::NEG_INFINITY), (3, 1e20)],
                },
                start: 0,
                text_offset: 0,
                silent: false,
            },
            ReturnedLogprob {
                value: TokenLogprobs {
                    token: 2,
                    logprob: -1.25,
                    top: vec![(2, -1.25), (3, -2.5), (1, -3.75)],
                },
                start: 1,
                text_offset: 1,
                silent: false,
            },
        ];

        for protocol in [Protocol::Chat, Protocol::Completions] {
            for token_ids in [false, true] {
                for (top, ids) in [(0usize, vec![]), (1, vec![]), (4, vec![]), (0, vec![0, 2])] {
                    for (include_usage, continuous_usage) in
                        [(false, false), (true, false), (true, true)]
                    {
                        for echo_offset in [0usize, 7] {
                            let options = LogprobOptions {
                                top,
                                token_ids,
                                ids: ids.clone(),
                            };
                            let mut enc = new_encoder(
                                protocol,
                                "lp-byte-exact",
                                "deepseek-v4.1",
                                1,
                                vec![PromptUsage {
                                    tokens: 16,
                                    image_tokens: 0,
                                }],
                                vec![],
                                include_usage,
                                continuous_usage,
                            );
                            enc.set_logprobs(Some(options.clone()), frontend.clone());
                            enc.set_stream_mode(true);
                            if echo_offset > 0 {
                                enc.set_prompt_logprobs(
                                    Some(1),
                                    frontend.clone(),
                                    protocol == Protocol::Completions,
                                    vec![echo_offset],
                                );
                            }

                            // Reference DOM path: pre-PR chunk + chat/legacy(format(..)).
                            let mut formatted: Vec<_> = entries
                                .iter()
                                .map(|entry| {
                                    let mut f = crate::server::logprobs::format(
                                        entry, &options, &frontend,
                                    )
                                    .unwrap();
                                    f.offset += echo_offset;
                                    f
                                })
                                .collect();
                            let dom_logprobs = if protocol == Protocol::Completions {
                                crate::server::logprobs::legacy(&formatted)
                            } else {
                                crate::server::logprobs::chat(&formatted)
                            };
                            formatted.clear();
                            let mut dom_data = enc
                                .chunk(
                                    0,
                                    if protocol == Protocol::Completions {
                                        json!("")
                                    } else {
                                        json!({})
                                    },
                                    Value::Null,
                                )
                                .data()
                                .clone();
                            dom_data["choices"][0]["logprobs"] = dom_logprobs;
                            let dom_frame = Frame::json(dom_data);

                            let raw_frames = enc
                                .apply(0, vec![Event::TokenLogprobs(entries.clone())])
                                .unwrap();
                            assert_frames_byte_exact(
                                &format!(
                                    "logprobs proto={protocol:?} token_ids={token_ids} top={top} ids={ids:?} usage=({include_usage},{continuous_usage}) echo={echo_offset}"
                                ),
                                vec![dom_frame],
                                raw_frames,
                            );
                        }
                    }
                }
            }
        }

        // Direct Encoder caller with Protocol::Messages must fail closed rather than emit malformed JSON.
        let mut msg_enc = new_encoder(
            Protocol::Messages,
            "lp-msg-guard",
            "deepseek-v4.1",
            1,
            vec![PromptUsage {
                tokens: 8,
                image_tokens: 0,
            }],
            vec![],
            false,
            false,
        );
        msg_enc.set_stream_mode(true);
        let options = LogprobOptions {
            top: 1,
            token_ids: false,
            ids: vec![],
        };
        msg_enc.set_logprobs(Some(options.clone()), frontend.clone());
        let err = msg_enc
            .apply(0, vec![Event::TokenLogprobs(entries.clone())])
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("streaming logprobs chunks require Chat or Completions protocol"),
            "unexpected Messages logprobs error: {err}"
        );
        assert!(
            msg_enc
                .raw_logprobs_chunk(0, &entries, &options, &frontend, 0)
                .is_err()
        );
    }

    #[test]
    fn raw_lifecycle_frames_match_dom_across_stop_reasons_namespaces_and_truncation() {
        // 1. Messages: all stop_reason branches (end_turn, stop_sequence, tool_use, max_tokens),
        //    escaped stop sequences, reasoning signatures, and raw-frame verification.
        let msg_cases = [
            (
                "end_turn",
                vec![
                    Event::Reasoning("plan \"step\"\nline".into()),
                    Event::Content("answer".into()),
                ],
                Termination::Eos,
                None,
            ),
            (
                "stop_sequence",
                vec![Event::Content("partial".into())],
                Termination::UserStop,
                Some("</end>\"\\\n".to_owned()),
            ),
            (
                "tool_use",
                vec![
                    Event::ToolBegin {
                        index: 0,
                        name: "lookup\"tool".into(),
                        id: Some("call_\"1\"".into()),
                    },
                    Event::ToolArguments {
                        index: 0,
                        text: r#"{"q":"ok"}"#.into(),
                    },
                    Event::ToolEnd { index: 0 },
                ],
                Termination::Eos,
                None,
            ),
            (
                "max_tokens",
                vec![
                    Event::Reasoning("cut short".into()),
                    Event::Content("truncated".into()),
                ],
                Termination::OutputLimit,
                None,
            ),
        ];
        for (label, case_events, cause, stop) in msg_cases {
            let prompts = vec![PromptUsage {
                tokens: 512,
                image_tokens: 0,
            }];
            let tools = vec![test_tool("lookup\"tool", false)];
            let mut legacy = new_encoder(
                Protocol::Messages,
                "msg-\"1\"",
                "deepseek-v4.1",
                1,
                prompts.clone(),
                tools.clone(),
                false,
                false,
            );
            let mut fast = new_encoder(
                Protocol::Messages,
                "msg-\"1\"",
                "deepseek-v4.1",
                1,
                prompts,
                tools,
                false,
                false,
            );
            fast.set_stream_mode(true);
            let mut l_frames = legacy.start();
            let mut f_frames = fast.start();
            // `start()` stays DOM-backed because `server::http` may attach `prompt_token_ids`.
            assert!(f_frames[0].raw_json.is_none());
            for ev in &case_events {
                let lf = legacy.apply(0, vec![ev.clone()]).unwrap();
                let ff = fast.apply(0, vec![ev.clone()]).unwrap();
                assert!(ff.iter().all(|f| f.raw_json.is_some()), "{label}: expected raw apply frames");
                l_frames.extend(lf);
                f_frames.extend(ff);
            }
            let lfin = legacy.finish(0, cause, 17, 128, stop.clone()).unwrap();
            let ffin = fast.finish(0, cause, 17, 128, stop).unwrap();
            assert!(ffin.iter().all(|f| f.raw_json.is_some()), "{label}: expected raw finish frames");
            l_frames.extend(lfin);
            f_frames.extend(ffin);
            assert_frames_byte_exact(&format!("messages-{label}"), l_frames, f_frames);
            assert_eq!(legacy.response(), fast.response());
        }

        // 2. Responses: namespaced function tool, custom tool fallback, incomplete item truncation,
        //    and logprobs-enabled `content_part.added` parity.
        let mut ns_tool = test_tool("search", false);
        ns_tool.namespace = Some("docs\"ns".into());
        let custom_tool = test_tool("sql_exec", true);
        let resp_events = vec![
            Event::Reasoning("think \"hard\"".into()),
            Event::ToolBegin {
                index: 0,
                name: "docs\"ns.search".into(),
                id: Some("call_ns_0".into()),
            },
            Event::ToolArguments {
                index: 0,
                text: r#"{"query":"hi"}"#.into(),
            },
            Event::ToolEnd { index: 0 },
            Event::ToolBegin {
                index: 1,
                name: "sql_exec".into(),
                id: Some("call_custom_1".into()),
            },
            Event::ToolArguments {
                index: 1,
                text: r#"{"input":"SELECT 1"}"#.into(),
            },
            Event::ToolEnd { index: 1 },
            Event::Content("incomplete tail".into()),
        ];
        for with_logprobs in [false, true] {
            let prompts = vec![PromptUsage {
                tokens: 200,
                image_tokens: 0,
            }];
            let tools = vec![ns_tool.clone(), custom_tool.clone()];
            let mut legacy = new_encoder(
                Protocol::Responses,
                "resp-\"ns\"\\7",
                "deepseek-v4.1",
                1,
                prompts.clone(),
                tools.clone(),
                false,
                false,
            );
            let mut fast = new_encoder(
                Protocol::Responses,
                "resp-\"ns\"\\7",
                "deepseek-v4.1",
                1,
                prompts,
                tools,
                false,
                false,
            );
            if with_logprobs {
                let frontend = std::sync::Arc::new(crate::server::stops::string_tests::frontend());
                let opts = Some(crate::server::inference::LogprobOptions {
                    top: 1,
                    token_ids: false,
                    ids: vec![],
                });
                legacy.set_logprobs(opts.clone(), frontend.clone());
                fast.set_logprobs(opts, frontend);
            }
            fast.set_stream_mode(true);
            let mut l_frames = legacy.start();
            let mut f_frames = fast.start();
            for ev in &resp_events {
                l_frames.extend(legacy.apply(0, vec![ev.clone()]).unwrap());
                f_frames.extend(fast.apply(0, vec![ev.clone()]).unwrap());
            }
            l_frames.extend(legacy.finish(0, Termination::OutputLimit, 15, 32, None).unwrap());
            f_frames.extend(fast.finish(0, Termination::OutputLimit, 15, 32, None).unwrap());
            assert_frames_byte_exact(
                &format!("responses-ns-trunc lp={with_logprobs}"),
                l_frames,
                f_frames,
            );
            assert_eq!(legacy.response(), fast.response());
        }

        // 3. Chat: ToolBegin uses raw frame with byte-exact DOM parity across all four
        //    `(include_usage, continuous_usage)` combinations, escaped `id`/`model`, and
        //    multimodal tokens; `start()` and `finish()` stay DOM-backed for `server::http`
        //    `prompt_token_ids` and `observation.finish(...)` post-processing.
        for &(include_usage, continuous_usage) in &[
            (false, false),
            (false, true),
            (true, false),
            (true, true),
        ] {
            let mut chat_legacy = new_encoder(
                Protocol::Chat,
                "chatcmpl-\"esc\"\\1",
                "deepseek-\"v4.1\"\nmodel",
                1,
                vec![PromptUsage {
                    tokens: 64,
                    image_tokens: 16,
                }],
                vec![test_tool("lookup", false)],
                include_usage,
                continuous_usage,
            );
            let mut chat_fast = new_encoder(
                Protocol::Chat,
                "chatcmpl-\"esc\"\\1",
                "deepseek-\"v4.1\"\nmodel",
                1,
                vec![PromptUsage {
                    tokens: 64,
                    image_tokens: 16,
                }],
                vec![test_tool("lookup", false)],
                include_usage,
                continuous_usage,
            );
            chat_fast.set_stream_mode(true);
            let start_legacy = chat_legacy.start();
            let start_fast = chat_fast.start();
            assert!(start_fast[0].raw_json.is_none());
            let _ = start_fast[0].data();
            assert_frames_byte_exact(
                &format!("chat-start inc={include_usage} cont={continuous_usage}"),
                start_legacy,
                start_fast,
            );
            let begin_ev = vec![Event::ToolBegin {
                index: 0,
                name: "lookup".into(),
                id: Some("call_\"0\"\\x".into()),
            }];
            let begin_legacy = chat_legacy.apply(0, begin_ev.clone()).unwrap();
            let begin_fast = chat_fast.apply(0, begin_ev).unwrap();
            assert_eq!(begin_fast.len(), 1);
            assert!(begin_fast[0].raw_json.is_some());
            assert_eq!(begin_fast[0].has_stream_text(), begin_legacy[0].has_stream_text());
            assert_frames_byte_exact(
                &format!("chat-tool-begin inc={include_usage} cont={continuous_usage}"),
                begin_legacy,
                begin_fast,
            );
            let rest_ev = vec![
                Event::ToolArguments {
                    index: 0,
                    text: "{}".into(),
                },
                Event::ToolEnd { index: 0 },
            ];
            let rest_legacy = chat_legacy.apply(0, rest_ev.clone()).unwrap();
            let rest_fast = chat_fast.apply(0, rest_ev).unwrap();
            assert_frames_byte_exact(
                &format!("chat-tool-rest inc={include_usage} cont={continuous_usage}"),
                rest_legacy,
                rest_fast,
            );
            let finish_legacy = chat_legacy.finish(0, Termination::Eos, 2, 16, None).unwrap();
            let finish_fast = chat_fast.finish(0, Termination::Eos, 2, 16, None).unwrap();
            for frame in &finish_fast {
                if !frame.done {
                    assert!(frame.raw_json.is_none());
                    let _ = frame.data();
                }
            }
            assert_frames_byte_exact(
                &format!("chat-finish inc={include_usage} cont={continuous_usage}"),
                finish_legacy,
                finish_fast,
            );
        }

        // 4. Completions: finish and usage frames serialize directly without DOM trees and match
        //    the DOM path byte-for-byte across all four `(include_usage, continuous_usage)`
        //    combinations, escaped `id`/`model`, `multimodal_tokens`, and `"usage":null`.
        for &(include_usage, continuous_usage) in &[
            (false, false),
            (false, true),
            (true, false),
            (true, true),
        ] {
            let mut comp_legacy = new_encoder(
                Protocol::Completions,
                "cmpl-\"esc\"\\fin",
                "deepseek-\"v4.1\"\nmodel",
                1,
                vec![PromptUsage {
                    tokens: 64,
                    image_tokens: 16,
                }],
                vec![],
                include_usage,
                continuous_usage,
            );
            let mut comp_fast = new_encoder(
                Protocol::Completions,
                "cmpl-\"esc\"\\fin",
                "deepseek-\"v4.1\"\nmodel",
                1,
                vec![PromptUsage {
                    tokens: 64,
                    image_tokens: 16,
                }],
                vec![],
                include_usage,
                continuous_usage,
            );
            comp_fast.set_stream_mode(true);
            let fin_legacy = comp_legacy
                .finish(0, Termination::OutputLimit, 5, 8, None)
                .unwrap();
            let fin_fast = comp_fast
                .finish(0, Termination::OutputLimit, 5, 8, None)
                .unwrap();
            let expected_len = if include_usage { 3 } else { 2 };
            assert_eq!(fin_fast.len(), expected_len);
            assert!(fin_fast[0].raw_json.is_some());
            if include_usage {
                assert!(fin_fast[1].raw_json.is_some());
            }
            assert!(fin_fast[expected_len - 1].done);
            assert_frames_byte_exact(
                &format!("completions-finish inc={include_usage} cont={continuous_usage}"),
                fin_legacy,
                fin_fast,
            );
        }

        // 4b. Fail-safe fallbacks if precomputed prefix templates ever mismatch: never slice
        //     unsafely or emit truncated JSON in release builds.
        let mut comp_fallback = new_encoder(
            Protocol::Completions,
            "cmpl-fallback",
            "deepseek-v4.1",
            1,
            vec![PromptUsage {
                tokens: 32,
                image_tokens: 4,
            }],
            vec![],
            true,
            false,
        );
        comp_fallback.set_stream_mode(true);
        let expected_usage = comp_fallback.raw_completions_usage_chunk();
        comp_fallback.chunk_prefix = "mismatched-prefix".to_string();
        let fallback_usage = comp_fallback.raw_completions_usage_chunk();
        assert!(fallback_usage.raw_json.is_none());
        assert_eq!(
            serde_json::to_string(fallback_usage.data()).unwrap(),
            expected_usage.raw_json.unwrap(),
        );

        let mut resp_fallback = new_encoder(
            Protocol::Responses,
            "resp-\"fb\"",
            "deepseek-v4.1",
            1,
            vec![PromptUsage {
                tokens: 16,
                image_tokens: 0,
            }],
            vec![],
            false,
            false,
        );
        let mut expected_id = String::new();
        resp_fallback.push_responses_item_id_quoted(&mut expected_id, 7);
        resp_fallback.responses_item_prefix = "mismatched-prefix".to_string();
        let mut fallback_id = String::new();
        resp_fallback.push_responses_item_id_quoted(&mut fallback_id, 7);
        assert_eq!(fallback_id, expected_id);

        // 5. `thinking_signature` matches standard lowercase hex SHA-256 formatting.
        for sample in ["", "plan step 1", "unicode 世界 🚀\n\"quoted\""] {
            assert_eq!(
                thinking_signature(sample),
                format!("flare-thinking-v1:{:x}", Sha256::digest(sample.as_bytes()))
            );
        }
    }

    #[test]
    #[ignore = "manual release benchmark (--release -- --ignored --nocapture)"]
    fn bench_messages_and_responses_lifecycle_zero_dom() {
        use std::hint::black_box;
        use std::time::Instant;

        let reasoning = "Step-by-step analysis of cache residency and slot allocation.\n".repeat(64);
        let answer = "Here is the complete refactored implementation and summary.\n".repeat(64);
        let mut tool_args = String::from(r#"{"path":"src/server.rs","edits":["#);
        for i in 0..32 {
            if i > 0 {
                tool_args.push(',');
            }
            tool_args.push_str(&format!(
                r#"{{"line":{},"old":"old_line_{i}","new":"new_line_{i}"}}"#,
                i * 10 + 1
            ));
        }
        tool_args.push_str("]}");

        const ITERS: usize = 2_000;

        // 1. Messages finish() cost: legacy self.response() DOM rebuild vs zero-DOM HttpStreaming finish.
        let build_messages = |streaming: bool| {
            let mut enc = new_encoder(
                Protocol::Messages,
                "msg-bench-0001",
                "deepseek-ai/DeepSeek-V4.1-Flash",
                1,
                vec![PromptUsage {
                    tokens: 2048,
                    image_tokens: 0,
                }],
                vec![test_tool("edit_file", false)],
                false,
                false,
            );
            if streaming {
                enc.set_stream_mode(true);
            }
            enc.apply(
                0,
                vec![
                    Event::Reasoning(reasoning.clone()),
                    Event::Content(answer.clone()),
                    Event::ToolBegin {
                        index: 0,
                        name: "edit_file".into(),
                        id: Some("call_bench_0".into()),
                    },
                    Event::ToolArguments {
                        index: 0,
                        text: tool_args.clone(),
                    },
                    Event::ToolEnd { index: 0 },
                ],
            )
            .unwrap();
            enc
        };

        let mut dom_msg_template = build_messages(false);
        dom_msg_template.reasons[0] = Some("tool_calls");
        dom_msg_template.usage[0] = Usage {
            generated: 512,
            cached: 1024,
            reasoning: 256,
        };
        let t0 = Instant::now();
        let mut legacy_msg_bytes = 0usize;
        for _ in 0..ITERS {
            let response = dom_msg_template.response();
            let f0 = dom_msg_template.named(
                "message_delta",
                json!({
                    "delta": {
                        "stop_reason": response["stop_reason"],
                        "stop_sequence": response["stop_sequence"],
                    },
                    "usage": dom_msg_template.usage_value(),
                }),
            );
            let f1 = dom_msg_template.named("message_stop", json!({}));
            legacy_msg_bytes += black_box(f0.into_json_text().len() + f1.into_json_text().len());
        }
        let legacy_msg_finish_ns = t0.elapsed().as_nanos() as f64 / ITERS as f64;

        let mut fast_msg_template = build_messages(true);
        fast_msg_template.reasons[0] = Some("tool_calls");
        fast_msg_template.usage[0] = Usage {
            generated: 512,
            cached: 1024,
            reasoning: 256,
        };
        let t1 = Instant::now();
        let mut fast_msg_bytes = 0usize;
        for _ in 0..ITERS {
            let f0 = fast_msg_template.raw_messages_finish_delta();
            let f1 = Frame::raw_named(
                "message_stop",
                r#"{"type":"message_stop"}"#.to_owned(),
                false,
                None,
            );
            fast_msg_bytes += black_box(f0.into_json_text().len() + f1.into_json_text().len());
        }
        let fast_msg_finish_ns = t1.elapsed().as_nanos() as f64 / ITERS as f64;
        assert_eq!(legacy_msg_bytes, fast_msg_bytes);

        // 2. Responses block start/end lifecycle (reasoning + text + function tool): DOM vs HttpStreaming.
        let mut resp_dom_bytes = 0usize;
        let t2 = Instant::now();
        for _ in 0..ITERS {
            let mut enc = new_encoder(
                Protocol::Responses,
                "resp-bench-lifecycle",
                "deepseek-ai/DeepSeek-V4.1-Flash",
                1,
                vec![PromptUsage {
                    tokens: 2048,
                    image_tokens: 0,
                }],
                vec![test_tool("edit_file", false)],
                false,
                false,
            );
            for frame in enc
                .apply(
                    0,
                    vec![
                        Event::Reasoning(reasoning.clone()),
                        Event::Content(answer.clone()),
                        Event::ToolBegin {
                            index: 0,
                            name: "edit_file".into(),
                            id: Some("call_bench_0".into()),
                        },
                        Event::ToolArguments {
                            index: 0,
                            text: tool_args.clone(),
                        },
                        Event::ToolEnd { index: 0 },
                    ],
                )
                .unwrap()
            {
                resp_dom_bytes += black_box(frame.into_json_text().len());
            }
        }
        let resp_dom_ns = t2.elapsed().as_nanos() as f64 / ITERS as f64;

        let mut resp_fast_bytes = 0usize;
        let t3 = Instant::now();
        for _ in 0..ITERS {
            let mut enc = new_encoder(
                Protocol::Responses,
                "resp-bench-lifecycle",
                "deepseek-ai/DeepSeek-V4.1-Flash",
                1,
                vec![PromptUsage {
                    tokens: 2048,
                    image_tokens: 0,
                }],
                vec![test_tool("edit_file", false)],
                false,
                false,
            );
            enc.set_stream_mode(true);
            for frame in enc
                .apply(
                    0,
                    vec![
                        Event::Reasoning(reasoning.clone()),
                        Event::Content(answer.clone()),
                        Event::ToolBegin {
                            index: 0,
                            name: "edit_file".into(),
                            id: Some("call_bench_0".into()),
                        },
                        Event::ToolArguments {
                            index: 0,
                            text: tool_args.clone(),
                        },
                        Event::ToolEnd { index: 0 },
                    ],
                )
                .unwrap()
            {
                resp_fast_bytes += black_box(frame.into_json_text().len());
            }
        }
        let resp_fast_ns = t3.elapsed().as_nanos() as f64 / ITERS as f64;
        assert_eq!(resp_dom_bytes, resp_fast_bytes);

        // 3. Chat ToolBegin + ToolArguments + ToolEnd lifecycle: DOM vs HttpStreaming.
        let mut chat_dom_bytes = 0usize;
        let t4 = Instant::now();
        for _ in 0..ITERS {
            let mut enc = new_encoder(
                Protocol::Chat,
                "chatcmpl-bench-tool",
                "deepseek-ai/DeepSeek-V4.1-Flash",
                1,
                vec![PromptUsage {
                    tokens: 2048,
                    image_tokens: 0,
                }],
                vec![test_tool("edit_file", false)],
                true,
                false,
            );
            for frame in enc
                .apply(
                    0,
                    vec![
                        Event::ToolBegin {
                            index: 0,
                            name: "edit_file".into(),
                            id: Some("call_bench_0".into()),
                        },
                        Event::ToolArguments {
                            index: 0,
                            text: tool_args.clone(),
                        },
                        Event::ToolEnd { index: 0 },
                    ],
                )
                .unwrap()
            {
                chat_dom_bytes += black_box(frame.into_json_text().len());
            }
        }
        let chat_dom_ns = t4.elapsed().as_nanos() as f64 / ITERS as f64;

        let mut chat_fast_bytes = 0usize;
        let t5 = Instant::now();
        for _ in 0..ITERS {
            let mut enc = new_encoder(
                Protocol::Chat,
                "chatcmpl-bench-tool",
                "deepseek-ai/DeepSeek-V4.1-Flash",
                1,
                vec![PromptUsage {
                    tokens: 2048,
                    image_tokens: 0,
                }],
                vec![test_tool("edit_file", false)],
                true,
                false,
            );
            enc.set_stream_mode(true);
            for frame in enc
                .apply(
                    0,
                    vec![
                        Event::ToolBegin {
                            index: 0,
                            name: "edit_file".into(),
                            id: Some("call_bench_0".into()),
                        },
                        Event::ToolArguments {
                            index: 0,
                            text: tool_args.clone(),
                        },
                        Event::ToolEnd { index: 0 },
                    ],
                )
                .unwrap()
            {
                chat_fast_bytes += black_box(frame.into_json_text().len());
            }
        }
        let chat_fast_ns = t5.elapsed().as_nanos() as f64 / ITERS as f64;
        assert_eq!(chat_dom_bytes, chat_fast_bytes);

        eprintln!(
            "BENCH messages_finish:   legacy_dom_response={legacy_msg_finish_ns:.1} ns/req fast_raw={fast_msg_finish_ns:.1} ns/req speedup={:.2}x",
            legacy_msg_finish_ns / fast_msg_finish_ns
        );
        eprintln!(
            "BENCH responses_life:    dom={resp_dom_ns:.1} ns/req fast_raw={resp_fast_ns:.1} ns/req speedup={:.2}x",
            resp_dom_ns / resp_fast_ns
        );
        eprintln!(
            "BENCH chat_tool_life:    dom={chat_dom_ns:.1} ns/req fast_raw={chat_fast_ns:.1} ns/req speedup={:.2}x",
            chat_dom_ns / chat_fast_ns
        );
    }
}
