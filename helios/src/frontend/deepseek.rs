/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Official DeepSeek conversation encoding with normalized message positions.

use std::sync::{LazyLock, OnceLock};

use super::{Frontend, Json, Map, PromptEncoder, RenderedPrompt};
use crate::{Error, Failure, FrontendError, Result};
use deepseek_recipe_core::{
    conversation::{Conversation, ReasoningEffort, ResponseFormat},
    messages::{InputMessage, ToolCall},
    multimodal::{ImageDetail, ImageSource},
    prompt::Prompt,
    special_tokens::{DefaultSpecialTokens, SpecialToken, SpecialTokens},
    tools::{ToolChoice, ToolDefinition},
};
use deepseek_recipe_encoding::{
    PromptEncoding, dsv4::DeepseekV4Encoding, dsv41::DeepseekV41Encoding,
};

const DEFAULT_SPECIAL_TOKENS: DefaultSpecialTokens = DefaultSpecialTokens;
const IMAGE_SPECIAL_TOKEN: &str = SpecialToken::Image.default_str();
const GROUNDING_PREFIX: &str = "<｜";
const GROUNDING_SPECIAL_TOKENS: [&str; 8] = [
    SpecialToken::Ref.default_str(),
    SpecialToken::RefEnd.default_str(),
    SpecialToken::Box.default_str(),
    SpecialToken::BoxEnd.default_str(),
    SpecialToken::Point.default_str(),
    SpecialToken::PointEnd.default_str(),
    SpecialToken::Polygon.default_str(),
    SpecialToken::PolygonEnd.default_str(),
];
const MAX_FAST_TOOL_ARG_KEYS: usize = 16;
const MAX_FAST_TOOL_ARG_DEPTH: usize = 32;

/// Cached official encoders constructed once with `DEFAULT_SPECIAL_TOKENS` so
/// each request avoids rebuilding the internal `AhoCorasick` matcher and
/// `strip_leading_bos_boundary` stays paired with the exact token table
/// installed on the encoder.
///
/// Storing `&'static str` for the BOS spelling is sound because
/// `DEFAULT_SPECIAL_TOKENS` is a zero-sized `const` promoted to `'static`;
/// wiring a runtime-owned `SpecialTokensMap` into `official()` would switch
/// this field to an owned `String` (or `Cow<'static, str>`).
static DEEPSEEK_V4_ENCODING: LazyLock<(DeepseekV4Encoding, &'static str)> = LazyLock::new(|| {
    let bos = DEFAULT_SPECIAL_TOKENS.token(SpecialToken::Bos);
    (
        DeepseekV4Encoding::new().with_special_tokens(DEFAULT_SPECIAL_TOKENS),
        bos,
    )
});

static DEEPSEEK_V41_ENCODING: LazyLock<(DeepseekV41Encoding, &'static str)> = LazyLock::new(|| {
    let bos = DEFAULT_SPECIAL_TOKENS.token(SpecialToken::Bos);
    (
        DeepseekV41Encoding::new().with_special_tokens(DEFAULT_SPECIAL_TOKENS),
        bos,
    )
});

/// Cached numeric `reasoning_effort` (`1..=100`) V4.1 encoders, lazily populated
/// from [`DEEPSEEK_V41_ENCODING`] so repeated scored requests reuse a shared
/// static encoder handle instead of cloning it on every call.
static DEEPSEEK_V41_SCORED_ENCODINGS: [OnceLock<DeepseekV41Encoding>; 100] =
    [const { OnceLock::new() }; 100];

pub(super) fn invalid(message: impl Into<String>) -> Error {
    Error::frontend(FrontendError::Input(Failure::new(message.into())))
}

fn content(value: &Json, hints: &[Json]) -> Result<(Prompt, Vec<ImageSource>)> {
    let mut prompt = Prompt::new();
    let mut images = Vec::new();
    if value.is_null() {
        return Ok((prompt, images));
    }
    if let Some(text) = value.as_str() {
        prompt.push_plain(text);
        for _ in hints {
            prompt.mark_checkpoint(text.len());
        }
        return Ok((prompt, images));
    }
    let parts = value
        .as_array()
        .ok_or_else(|| invalid("message content must be text or content blocks"))?;
    for (index, part) in parts.iter().enumerate() {
        if index != 0 {
            prompt.push_plain("\n\n");
        }
        match part["type"].as_str() {
            Some("text") => prompt.push_plain(
                part["text"]
                    .as_str()
                    .ok_or_else(|| invalid("text content must be a string"))?,
            ),
            Some("image_url") => {
                let url = part["image_url"]["url"]
                    .as_str()
                    .ok_or_else(|| invalid("image_url.url must be a string"))?;
                if !url.starts_with("data:image/") {
                    return Err(invalid("image input requires a data URL"));
                }
                prompt.push_special(IMAGE_SPECIAL_TOKEN);
                images.push(ImageSource::DataUrl {
                    data_url: url.to_owned(),
                    detail: ImageDetail::Auto,
                    path: String::new(),
                });
            }
            _ => return Err(invalid("unsupported DeepSeek content block")),
        }
        if hints.contains(&Json::from(index + 1))
            || (hints == [Json::from(0)] && index + 1 == parts.len())
        {
            prompt.mark_checkpoint(prompt.as_str().len());
        }
    }
    Ok((prompt, images))
}

/// Returns `true` only when `text` is guaranteed byte-for-byte identical to
/// `serde_json::to_string(&serde_json::from_str::<Json>(text)?)` for a JSON
/// object. Any non-canonical formatting (insignificant whitespace, floats,
/// `\/` or `\uXXXX` escapes, duplicate object keys, objects with more than
/// `MAX_FAST_TOOL_ARG_KEYS` keys, or nesting at least `MAX_FAST_TOOL_ARG_DEPTH`
/// levels deep) returns `false` so the caller falls back to `serde_json`.
fn is_canonical_compact_json_object(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut pos = 0;
    parse_canonical_object(bytes, &mut pos, 0) && pos == bytes.len()
}

fn parse_canonical_object(bytes: &[u8], pos: &mut usize, depth: usize) -> bool {
    if depth >= MAX_FAST_TOOL_ARG_DEPTH || bytes.get(*pos) != Some(&b'{') {
        return false;
    }
    *pos += 1;
    if bytes.get(*pos) == Some(&b'}') {
        *pos += 1;
        return true;
    }
    let mut keys: [&[u8]; MAX_FAST_TOOL_ARG_KEYS] = [&[]; MAX_FAST_TOOL_ARG_KEYS];
    let mut key_count = 0usize;
    loop {
        if key_count >= MAX_FAST_TOOL_ARG_KEYS {
            return false;
        }
        let key_start = *pos;
        if !parse_canonical_string(bytes, pos) {
            return false;
        }
        // Canonical strings have a unique byte representation, so equal decoded
        // keys always have equal raw byte slices.
        let key = &bytes[key_start..*pos];
        if keys[..key_count].contains(&key) {
            return false;
        }
        keys[key_count] = key;
        key_count += 1;
        if bytes.get(*pos) != Some(&b':') {
            return false;
        }
        *pos += 1;
        if !parse_canonical_value(bytes, pos, depth + 1) {
            return false;
        }
        match bytes.get(*pos) {
            Some(&b',') => {
                *pos += 1;
            }
            Some(&b'}') => {
                *pos += 1;
                return true;
            }
            _ => return false,
        }
    }
}

fn parse_canonical_array(bytes: &[u8], pos: &mut usize, depth: usize) -> bool {
    if depth >= MAX_FAST_TOOL_ARG_DEPTH || bytes.get(*pos) != Some(&b'[') {
        return false;
    }
    *pos += 1;
    if bytes.get(*pos) == Some(&b']') {
        *pos += 1;
        return true;
    }
    loop {
        if !parse_canonical_value(bytes, pos, depth + 1) {
            return false;
        }
        match bytes.get(*pos) {
            Some(&b',') => {
                *pos += 1;
            }
            Some(&b']') => {
                *pos += 1;
                return true;
            }
            _ => return false,
        }
    }
}

fn parse_canonical_value(bytes: &[u8], pos: &mut usize, depth: usize) -> bool {
    match bytes.get(*pos) {
        Some(&b'"') => parse_canonical_string(bytes, pos),
        Some(&b'{') => parse_canonical_object(bytes, pos, depth),
        Some(&b'[') => parse_canonical_array(bytes, pos, depth),
        Some(&b't') => {
            if bytes[*pos..].starts_with(b"true") {
                *pos += 4;
                true
            } else {
                false
            }
        }
        Some(&b'f') => {
            if bytes[*pos..].starts_with(b"false") {
                *pos += 5;
                true
            } else {
                false
            }
        }
        Some(&b'n') => {
            if bytes[*pos..].starts_with(b"null") {
                *pos += 4;
                true
            } else {
                false
            }
        }
        Some(&b'-') | Some(b'0'..=b'9') => parse_canonical_integer(bytes, pos),
        _ => false,
    }
}

/// Finds the first byte in `bytes` that terminates or requires validation inside a
/// canonical JSON string (`< 0x20`, `'"'`, or `'\\'`), scanning 8 bytes per word in safe Rust.
#[inline]
fn find_canonical_string_special(bytes: &[u8]) -> Option<usize> {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const CTRL: u64 = 0x2020_2020_2020_2020;
    const QUOTE: u64 = 0x2222_2222_2222_2222;
    const BSLASH: u64 = 0x5c5c_5c5c_5c5c_5c5c;

    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        // Invariant: in each term, a lane borrows into a higher lane only when that lower
        // lane itself sets its own 0x80 bit, so `hit == 0` iff none of the 8 bytes is
        // `< 0x20`, `'"'`, or `'\\'`, and `hit.trailing_zeros() >> 3` always names the
        // exact lowest matching lane.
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

fn parse_canonical_string(bytes: &[u8], pos: &mut usize) -> bool {
    if bytes.get(*pos) != Some(&b'"') {
        return false;
    }
    let mut i = *pos + 1;
    while let Some(rel) = find_canonical_string_special(&bytes[i..]) {
        i += rel;
        match bytes[i] {
            b'"' => {
                *pos = i + 1;
                return true;
            }
            b'\\' => {
                i += 1;
                match bytes.get(i) {
                    // Only escapes that `serde_json::to_string` emits verbatim.
                    // Reject `\/` (unescaped to `/`) and `\uXXXX` (may normalize).
                    Some(b'"' | b'\\' | b'b' | b'f' | b'n' | b'r' | b't') => {
                        i += 1;
                    }
                    _ => return false,
                }
            }
            _ => return false,
        }
    }
    false
}

fn parse_canonical_integer(bytes: &[u8], pos: &mut usize) -> bool {
    let start = *pos;
    let negative = bytes.get(*pos) == Some(&b'-');
    if negative {
        *pos += 1;
    }
    match bytes.get(*pos) {
        Some(&b'0') => {
            // `serde_json` parses `-0` as `-0.0` (f64); route through fallback.
            if negative {
                return false;
            }
            *pos += 1;
            !bytes
                .get(*pos)
                .is_some_and(|b| b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E'))
        }
        Some(b'1'..=b'9') => {
            *pos += 1;
            while bytes.get(*pos).is_some_and(u8::is_ascii_digit) {
                *pos += 1;
            }
            if bytes
                .get(*pos)
                .is_some_and(|b| matches!(b, b'.' | b'e' | b'E'))
            {
                return false;
            }
            let slice = &bytes[start..*pos];
            // Up to 19 positive digits or `-` + 18 negative digits always fit
            // inside `u64`/`i64` without widening to `f64`.
            if negative {
                if slice.len() > 19 {
                    let Ok(s) = std::str::from_utf8(slice) else {
                        return false;
                    };
                    if s.parse::<i64>().is_err() {
                        return false;
                    }
                }
            } else if slice.len() > 19 {
                let Ok(s) = std::str::from_utf8(slice) else {
                    return false;
                };
                if s.parse::<u64>().is_err() {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

fn tool_arguments(value: &Json) -> Result<String> {
    if let Some(text) = value.as_str() {
        if is_canonical_compact_json_object(text) {
            return Ok(text.to_owned());
        }
        let parsed = serde_json::from_str::<Json>(text)
            .map_err(|_| invalid("tool arguments must contain a JSON object"))?;
        if !parsed.is_object() {
            return Err(invalid("tool arguments must contain a JSON object"));
        }
        return serde_json::to_string(&parsed).map_err(|e| invalid(e.to_string()));
    }
    if !value.is_object() {
        return Err(invalid("tool arguments must contain a JSON object"));
    }
    serde_json::to_string(value).map_err(|e| invalid(e.to_string()))
}

fn is_supported_deepseek_option_key(key: &str) -> bool {
    matches!(
        key,
        "thinking_mode"
            | "enable_thinking"
            | "reasoning_effort"
            | "add_generation_prompt"
            | "continue_final_message"
            | "drop_thinking"
            | "tools"
            | "tool_choice"
            | "response_format"
            | "documents"
            | "bos_token"
            | "eos_token"
            | "unk_token"
            | "sep_token"
            | "pad_token"
            | "cls_token"
            | "mask_token"
            | "additional_special_tokens"
    )
}

fn resolve_option<'a>(
    defaults: &'a Map<String, Json>,
    options: &'a Map<String, Json>,
    key: &str,
) -> Option<&'a Json> {
    if let Some(value) = options.get(key) {
        return Some(value);
    }
    // Caller-supplied `thinking_mode` suppresses a default `enable_thinking`,
    // and caller-supplied `enable_thinking` suppresses a default `thinking_mode`.
    if (key == "thinking_mode" && options.contains_key("enable_thinking"))
        || (key == "enable_thinking" && options.contains_key("thinking_mode"))
    {
        return None;
    }
    defaults.get(key)
}

fn conversation(
    frontend: &Frontend,
    messages: &[Json],
    options: &Map<String, Json>,
) -> Result<(Conversation, Vec<(String, Vec<usize>)>, Option<u8>)> {
    if messages.is_empty() {
        return Err(invalid("cannot encode an empty conversation"));
    }
    for key in options.keys() {
        if matches!(
            key.as_str(),
            "bos_token"
                | "eos_token"
                | "unk_token"
                | "sep_token"
                | "pad_token"
                | "cls_token"
                | "mask_token"
                | "additional_special_tokens"
        ) {
            return Err(invalid(format!(
                "unsupported DeepSeek prompt option: {key}"
            )));
        }
    }
    for key in frontend.defaults.keys().chain(options.keys()) {
        if !is_supported_deepseek_option_key(key.as_str()) {
            return Err(invalid(format!(
                "unsupported DeepSeek prompt option: {key}"
            )));
        }
    }
    let option = |key: &str| resolve_option(&frontend.defaults, options, key);
    if let Some(value) = option("continue_final_message") {
        if !matches!(value, Json::Null | Json::Bool(false)) && value.as_str() != Some("") {
            return Err(invalid(
                "DeepSeek prompt encoding does not support continue_final_message",
            ));
        }
    }
    if option("add_generation_prompt") != Some(&Json::Bool(true)) {
        return Err(invalid(
            "DeepSeek prompt encoding requires add_generation_prompt=true",
        ));
    }
    if option("drop_thinking").is_some() {
        return Err(invalid(
            "DeepSeek prompt encoding does not support drop_thinking",
        ));
    }
    if option("documents").is_some_and(|v| !v.is_null()) {
        return Err(invalid(
            "DeepSeek prompt encoding does not support documents",
        ));
    }
    let thinking_mode = match option("thinking_mode").filter(|v| !v.is_null()) {
        Some(Json::String(value)) if value == "thinking" => true,
        Some(Json::String(value)) if value == "chat" => false,
        Some(_) => return Err(invalid("thinking_mode must be thinking or chat")),
        None => match option("enable_thinking").filter(|v| !v.is_null()) {
            None => true,
            Some(Json::Bool(value)) => *value,
            _ => return Err(invalid("enable_thinking must be a boolean")),
        },
    };
    let effort_error = || {
        invalid(if frontend.prompt_encoder == PromptEncoder::DeepseekV41 {
            "reasoning_effort must be an integer from 1 through 100 or low, high, xhigh, or max"
        } else {
            "reasoning_effort must be low, high, xhigh, or max for DeepSeek V4"
        })
    };
    let (reasoning_effort, reasoning_effort_score) =
        match option("reasoning_effort").filter(|v| !v.is_null()) {
            None => (Some(ReasoningEffort::High), None),
            Some(Json::String(value)) => (
                Some(match value.as_str() {
                    "low" => ReasoningEffort::Low,
                    "high" => ReasoningEffort::High,
                    "xhigh" => ReasoningEffort::Xhigh,
                    "max" => ReasoningEffort::Max,
                    _ => return Err(effort_error()),
                }),
                None,
            ),
            Some(Json::Number(value)) if frontend.prompt_encoder == PromptEncoder::DeepseekV41 => {
                let score = value
                    .as_u64()
                    .filter(|score| (1..=100).contains(score))
                    .ok_or_else(effort_error)?;
                (None, Some(score as u8))
            }
            _ => return Err(effort_error()),
        };
    let tool_choice = match option("tool_choice")
        .filter(|v| !v.is_null())
        .map(|v| {
            v.as_str()
                .ok_or_else(|| invalid("tool_choice must be a string"))
        })
        .transpose()?
        .unwrap_or("auto")
    {
        "auto" => ToolChoice::Auto,
        "none" => ToolChoice::None,
        "required" => ToolChoice::Required,
        _ => return Err(invalid("unsupported tool_choice")),
    };
    let mut tools = Vec::new();
    if let Some(value) = option("tools").filter(|v| !v.is_null()) {
        let tool_list = value
            .as_array()
            .ok_or_else(|| invalid("tools must be an array"))?;
        tools.reserve(tool_list.len());
        for tool in tool_list {
            let function = tool.get("function").unwrap_or(tool);
            tools.push(ToolDefinition {
                name: function["name"]
                    .as_str()
                    .ok_or_else(|| invalid("tool requires a name"))?
                    .to_owned(),
                description: function
                    .get("description")
                    .filter(|v| !v.is_null())
                    .map(|v| {
                        v.as_str()
                            .map(str::to_owned)
                            .ok_or_else(|| invalid("tool description must be text"))
                    })
                    .transpose()?,
                parameters: function
                    .get("parameters")
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({"type":"object","properties":{}})),
                defer_loading: false,
                strict: function
                    .get("strict")
                    .filter(|v| !v.is_null())
                    .map(|v| {
                        v.as_bool()
                            .ok_or_else(|| invalid("tool strict must be a boolean"))
                    })
                    .transpose()?,
            });
        }
    }
    if tool_choice == ToolChoice::Required && tools.is_empty() {
        return Err(invalid("required tool choice needs at least one tool"));
    }
    // Required calls are checked at completion; thinking starts before the tool block.
    let tool_choice = if tool_choice == ToolChoice::Required && thinking_mode {
        ToolChoice::Auto
    } else {
        tool_choice
    };
    let response_format = match option("response_format").filter(|v| !v.is_null()) {
        None => ResponseFormat::Text,
        Some(value) if value == "text" || value["type"] == "text" => ResponseFormat::Text,
        Some(value) if value == "json_object" || value["type"] == "json_object" => {
            ResponseFormat::JsonObject
        }
        _ => return Err(invalid("unsupported DeepSeek response_format")),
    };
    let mut converted = Vec::with_capacity(messages.len());
    let mut assistant_hints = Vec::new();
    for message in messages {
        if message.get("task").is_some() || message.get("prefix").is_some() {
            return Err(invalid(
                "DeepSeek task and assistant-prefill fields are unsupported",
            ));
        }
        let block_hints = message["_checkpoint_hints"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let (prompt, image_sources) = content(&message["content"], block_hints)?;
        let role = message["role"]
            .as_str()
            .ok_or_else(|| invalid("message requires a role"))?;
        if !image_sources.is_empty() && !matches!(role, "user" | "tool") {
            return Err(invalid("images require user or tool messages"));
        }
        converted.push(match role {
            "system" | "developer" => InputMessage::System {
                content: prompt,
                image_sources,
                tools: None,
            },
            "user" => InputMessage::User {
                content: prompt,
                image_sources,
            },
            "tool" => InputMessage::Tool {
                content: prompt,
                image_sources,
                tool_call_id: Some(
                    message["tool_call_id"]
                        .as_str()
                        .ok_or_else(|| invalid("tool message requires tool_call_id"))?
                        .to_owned(),
                ),
            },
            "assistant" => {
                // Keep a 1-to-1 slot per assistant message so `render_with_prefix`
                // aligns hinted messages with rendered assistant spans, while
                // skipping the content clone whenever no checkpoint hints exist.
                let hints = prompt.checkpoint_hints();
                assistant_hints.push(if hints.is_empty() {
                    (String::new(), Vec::new())
                } else {
                    (prompt.as_str().to_owned(), hints.to_vec())
                });
                let reasoning_content = message
                    .get("reasoning_content")
                    .or_else(|| message.get("thinking"))
                    .filter(|v| !v.is_null())
                    .map(|v| {
                        v.as_str()
                            .map(str::to_owned)
                            .ok_or_else(|| invalid("assistant reasoning must be text"))
                    })
                    .transpose()?;
                let tool_calls = message
                    .get("tool_calls")
                    .filter(|v| !v.is_null())
                    .map(|calls| {
                        calls
                            .as_array()
                            .ok_or_else(|| invalid("tool_calls must be an array"))?
                            .iter()
                            .map(|call| {
                                let function = &call["function"];
                                Ok(ToolCall {
                                    id: call["id"].as_str().unwrap_or("").to_owned(),
                                    name: function["name"]
                                        .as_str()
                                        .ok_or_else(|| invalid("tool call requires a name"))?
                                        .to_owned(),
                                    arguments: tool_arguments(&function["arguments"])?,
                                })
                            })
                            .collect::<Result<Vec<_>>>()
                    })
                    .transpose()?;
                InputMessage::Assistant {
                    content: prompt.as_str().to_owned(),
                    reasoning_content,
                    tool_calls,
                    prefix: false,
                }
            }
            _ => return Err(invalid("unsupported DeepSeek message role")),
        });
    }
    Ok((
        Conversation {
            messages: converted,
            thinking_mode,
            tools,
            tool_choice,
            reasoning_effort,
            response_format,
        },
        assistant_hints,
        reasoning_effort_score,
    ))
}

pub(super) fn validate_defaults(frontend: &Frontend) -> Result<()> {
    conversation(
        frontend,
        &[serde_json::json!({"role":"user","content":""})],
        &Map::new(),
    )
    .map(|_| ())
}

fn official(
    encoder: PromptEncoder,
    conversation: &Conversation,
    reasoning_effort_score: Option<u8>,
) -> Result<(deepseek_recipe_encoding::RenderedPrompt, &'static str)> {
    match encoder {
        PromptEncoder::DeepseekV4 => {
            let (encoding, bos) = &*DEEPSEEK_V4_ENCODING;
            Ok((encoding.render_conversation(conversation), *bos))
        }
        PromptEncoder::DeepseekV41 => {
            let (encoding, bos) = &*DEEPSEEK_V41_ENCODING;
            let rendered = if let Some(score) = reasoning_effort_score {
                if let Some(slot) = score
                    .checked_sub(1)
                    .and_then(|idx| DEEPSEEK_V41_SCORED_ENCODINGS.get(idx as usize))
                {
                    let scored = if let Some(cached) = slot.get() {
                        cached
                    } else {
                        let built = encoding
                            .clone()
                            .with_reasoning_effort_score(score)
                            .map_err(|error| invalid(error.to_string()))?;
                        slot.get_or_init(|| built)
                    };
                    scored.render_conversation(conversation)
                } else {
                    encoding
                        .clone()
                        .with_reasoning_effort_score(score)
                        .map_err(|error| invalid(error.to_string()))?
                        .render_conversation(conversation)
                }
            } else {
                encoding.render_conversation(conversation)
            };
            Ok((rendered, *bos))
        }
        PromptEncoder::Jinja | PromptEncoder::TmlV0 => unreachable!(),
    }
}

/// Tokenizes `prompt[start_byte..]` interleaved with `special_ranges`, batching non-empty
/// ordinary segments through [`Frontend::encode_ordinary_spans`] so multi-turn prompts can
/// parallelize across segments while skipping empty adjacent-special spans.
#[allow(clippy::too_many_arguments)]
fn encode_deepseek_tail(
    frontend: &Frontend,
    prompt: &str,
    start_byte: usize,
    special_ranges: &[std::ops::Range<usize>],
    prefix_token_offset: usize,
    prefix_images: usize,
    expected_images: usize,
    mut special_cuts: Option<&mut Vec<(usize, usize, usize, bool)>>,
) -> Result<(Vec<u32>, Vec<(usize, usize)>)> {
    let added_vocab = frontend.tokenizer.get_added_vocabulary().get_vocab();
    // DeepSeek conversations repeat up to 16 fixed special tokens (structure + grounding);
    // a small stack cache avoids repeated `HashMap<String, u32>` probes across multi-turn prompts.
    let mut special_cache: [(&str, u32); 16] = [("", 0); 16];
    let mut special_cache_len = 0usize;

    // Tuple: `(token_id, range_start, range_end, is_image, has_preceding_ordinary_span)`.
    let mut special_ids: Vec<(u32, usize, usize, bool, bool)> =
        Vec::with_capacity(special_ranges.len());
    let mut ordinary_spans: Vec<std::ops::Range<usize>> = Vec::new();
    let mut start = start_byte;
    let mut image_count = prefix_images;

    for range in special_ranges {
        let has_preceding = if start != range.start {
            ordinary_spans.push(start..range.start);
            true
        } else {
            false
        };
        let special = &prompt[range.clone()];
        let is_image = special == IMAGE_SPECIAL_TOKEN;
        let id = if is_image {
            image_count += 1;
            frontend.image_placeholder_token_id.ok_or_else(|| {
                invalid("image inputs require a prepared image placeholder token ID")
            })?
        } else if let Some(&(_, cached_id)) = special_cache[..special_cache_len]
            .iter()
            .find(|&&(tok, _)| tok == special)
        {
            cached_id
        } else {
            let id = added_vocab
                .get(special)
                .copied()
                .ok_or_else(|| invalid(format!("missing DeepSeek special token: {special}")))?;
            if special_cache_len < special_cache.len() {
                special_cache[special_cache_len] = (special, id);
                special_cache_len += 1;
            }
            id
        };
        special_ids.push((id, range.start, range.end, is_image, has_preceding));
        start = range.end;
    }
    let has_tail = if start != prompt.len() {
        ordinary_spans.push(start..prompt.len());
        true
    } else {
        false
    };

    if image_count != expected_images {
        return Err(invalid(
            "image placeholder count does not match image sources",
        ));
    }

    let encoded_spans = if ordinary_spans.is_empty() {
        Vec::new()
    } else {
        frontend.encode_ordinary_spans(prompt, &ordinary_spans)?
    };
    debug_assert_eq!(
        encoded_spans.len(),
        ordinary_spans.len(),
        "encode_ordinary_spans must return one encoded span per non-empty input span"
    );
    let total_tokens: usize = special_ids.len()
        + encoded_spans
            .iter()
            .map(|(ids, _)| ids.len())
            .sum::<usize>();
    let mut token_ids = Vec::with_capacity(total_tokens);
    let mut offsets = Vec::with_capacity(total_tokens);

    let mut span_iter = encoded_spans.into_iter();
    for (id, r_start, r_end, is_image, has_preceding) in special_ids {
        if has_preceding {
            let (part_ids, part_offsets) = span_iter.next().expect(
                "encode_ordinary_spans preserves one output per non-empty ordinary span",
            );
            token_ids.extend_from_slice(&part_ids);
            offsets.extend_from_slice(&part_offsets);
        }
        token_ids.push(id);
        offsets.push((r_start, r_end));
        if let Some(cuts) = special_cuts.as_deref_mut() {
            cuts.push((
                r_start,
                r_end,
                prefix_token_offset + token_ids.len(),
                is_image,
            ));
        }
    }
    if has_tail {
        let (tail_ids, tail_offsets) = span_iter
            .next()
            .expect("encode_ordinary_spans preserves trailing non-empty span");
        token_ids.extend_from_slice(&tail_ids);
        offsets.extend_from_slice(&tail_offsets);
    }

    Ok((token_ids, offsets))
}

/// Appends assistant checkpoint byte offsets into `checkpoint_hints` in O(M + S) time
/// when `message_boundaries` and `special_ranges` are sorted (the invariant produced by
/// the official encoders), falling back to a full scan otherwise.
fn append_assistant_checkpoint_hints(
    prompt: &str,
    message_boundaries: &[usize],
    special_ranges: &[std::ops::Range<usize>],
    assistant_hints: &[(String, Vec<usize>)],
    checkpoint_hints: &mut Vec<usize>,
) -> Result<()> {
    if !assistant_hints.iter().any(|(_, hints)| !hints.is_empty()) {
        return Ok(());
    }
    let assistant = SpecialToken::Assistant.default_str();
    let thinking_end = SpecialToken::ThinkingEnd.default_str();
    let mut messages = assistant_hints.iter();

    let sorted = message_boundaries.windows(2).all(|w| w[0] <= w[1])
        && special_ranges.windows(2).all(|w| w[0].start <= w[1].start);

    if sorted {
        let mut cursor = 0usize;
        for bounds in message_boundaries.windows(2) {
            let (b0, b1) = (bounds[0], bounds[1]);
            while cursor < special_ranges.len() && special_ranges[cursor].start < b0 {
                cursor += 1;
            }
            let mut window_end = cursor;
            while window_end < special_ranges.len() && special_ranges[window_end].start <= b1 {
                window_end += 1;
            }
            let window = &special_ranges[cursor..window_end];
            let Some(marker) = window.iter().find(|r| {
                r.end <= b1 && r.len() == assistant.len() && &prompt[(*r).clone()] == assistant
            }) else {
                continue;
            };
            let Some((content, hints)) = messages.next() else {
                return Err(invalid("unexpected rendered assistant message"));
            };
            if hints.is_empty() {
                continue;
            }
            let end = window
                .iter()
                .find(|r| {
                    r.start >= marker.end
                        && r.end <= b1
                        && r.len() == thinking_end.len()
                        && &prompt[(*r).clone()] == thinking_end
                })
                .ok_or_else(|| invalid("rendered assistant message lacks a thinking delimiter"))?
                .end;
            if prompt.get(end..end + content.len()) != Some(content.as_str()) {
                return Err(invalid(
                    "rendered assistant content does not match checkpoint hints",
                ));
            }
            checkpoint_hints.extend(hints.iter().map(|&offset| end + offset));
        }
    } else {
        for bounds in message_boundaries.windows(2) {
            let ranges = special_ranges
                .iter()
                .filter(|r| r.start >= bounds[0] && r.end <= bounds[1]);
            let Some(marker) = ranges
                .clone()
                .find(|r| &prompt[(*r).clone()] == assistant)
            else {
                continue;
            };
            let Some((content, hints)) = messages.next() else {
                return Err(invalid("unexpected rendered assistant message"));
            };
            if hints.is_empty() {
                continue;
            }
            let end = ranges
                .filter(|r| r.start >= marker.end)
                .find(|r| &prompt[(*r).clone()] == thinking_end)
                .ok_or_else(|| invalid("rendered assistant message lacks a thinking delimiter"))?
                .end;
            if prompt.get(end..end + content.len()) != Some(content.as_str()) {
                return Err(invalid(
                    "rendered assistant content does not match checkpoint hints",
                ));
            }
            checkpoint_hints.extend(hints.iter().map(|&offset| end + offset));
        }
    }
    if messages.next().is_some() {
        return Err(invalid("rendered assistant message is missing"));
    }
    Ok(())
}

/// Checks that every `message_end_bytes` mark strictly below `cut_byte` is present in
/// `prev_marks`, using an O(M + P) linear merge pass when both slices are non-decreasing
/// and falling back to an order-independent scan otherwise.
#[inline]
fn all_prefix_marks_present(
    message_end_bytes: &[usize],
    cut_byte: usize,
    prev_marks: &[(usize, Option<usize>)],
) -> bool {
    if message_end_bytes.windows(2).all(|w| w[0] <= w[1])
        && prev_marks.windows(2).all(|w| w[0].0 <= w[1].0)
    {
        let mut cursor = 0usize;
        for &b in message_end_bytes {
            if b >= cut_byte {
                break;
            }
            while cursor < prev_marks.len() && prev_marks[cursor].0 < b {
                cursor += 1;
            }
            if prev_marks.get(cursor).is_none_or(|&(m, _)| m != b) {
                return false;
            }
        }
        true
    } else {
        message_end_bytes
            .iter()
            .filter(|&&b| b < cut_byte)
            .all(|&b| prev_marks.iter().any(|&(m, _)| m == b))
    }
}

/// Scans `slice` (located at `base` bytes inside a rendered prompt) for the eight
/// DeepSeek grounding tokens and appends their prompt-relative byte ranges to `out`.
fn push_grounding_ranges(slice: &str, base: usize, out: &mut Vec<std::ops::Range<usize>>) {
    let mut cursor = 0usize;
    while let Some(rel) = slice[cursor..].find(GROUNDING_PREFIX) {
        let pos = cursor + rel;
        let tail = &slice[pos..];
        if let Some(tok) = GROUNDING_SPECIAL_TOKENS
            .iter()
            .find(|&&tok| tail.starts_with(tok))
        {
            out.push((base + pos)..(base + pos + tok.len()));
            cursor = pos + tok.len();
        } else {
            cursor = pos + GROUNDING_PREFIX.len();
        }
    }
}

/// Promotes the eight DeepSeek grounding tokens (`<｜ref｜>`..`<｜/polygon｜>`) inside
/// assistant DSML parameter keys and values into `rendered.special_ranges`.
///
/// `deepseek-recipe-encoding` promotes grounding tokens inside assistant `content` and
/// `reasoning_content`, whereas DeepSeek-V4.1-Flash-1214's reference encoder also preserves
/// them inside DSML tool-call parameter keys and values. Restricting promotion to spans
/// bounded by consecutive template-emitted `｜DSML｜` parameter open/close ranges inside
/// assistant messages keeps user, system, tool-result, and non-grounding control spellings
/// ordinary while maintaining strictly sorted, non-overlapping `special_ranges`.
fn promote_assistant_tool_arg_grounding_spans(
    encoder: PromptEncoder,
    conversation: &Conversation,
    rendered: &mut deepseek_recipe_encoding::RenderedPrompt,
) {
    let (param_open_prefix, param_close_suffix) = match encoder {
        PromptEncoder::DeepseekV41 => (" parameter name=\"", " parameter>"),
        PromptEncoder::DeepseekV4 => ("parameter name=\"", "parameter>"),
        PromptEncoder::Jinja | PromptEncoder::TmlV0 => return,
    };
    let has_grounding_candidate = conversation.messages.iter().any(|message| {
        matches!(
            message,
            InputMessage::Assistant {
                tool_calls: Some(calls),
                ..
            } if calls.iter().any(|call| call.arguments.contains(GROUNDING_PREFIX))
        )
    });
    if !has_grounding_candidate {
        return;
    }

    let dsml = DEFAULT_SPECIAL_TOKENS.token(SpecialToken::Dsml);
    let assistant = DEFAULT_SPECIAL_TOKENS.token(SpecialToken::Assistant);
    let eos = DEFAULT_SPECIAL_TOKENS.token(SpecialToken::Eos);
    let user = DEFAULT_SPECIAL_TOKENS.token(SpecialToken::User);
    let system = DEFAULT_SPECIAL_TOKENS.token(SpecialToken::System);
    let prompt = rendered.prompt.as_str();
    let ranges = rendered.special_ranges.as_slice();
    let mut in_assistant = false;
    let mut merged: Option<Vec<std::ops::Range<usize>>> = None;
    let mut scratch: Vec<std::ops::Range<usize>> = Vec::new();

    for (idx, range) in ranges.iter().enumerate() {
        let token = prompt.get(range.clone());
        if token == Some(assistant) {
            in_assistant = true;
        } else if token == Some(eos) || token == Some(user) || token == Some(system) {
            in_assistant = false;
        }
        if let Some(out) = &mut merged {
            out.push(range.clone());
        }
        if !in_assistant || token != Some(dsml) {
            continue;
        }
        let Some(close_r) = ranges.get(idx + 1) else {
            continue;
        };
        if prompt.get(close_r.clone()) != Some(dsml) {
            continue;
        }
        if !prompt[..range.start].ends_with('<')
            || !prompt[range.end..].starts_with(param_open_prefix)
        {
            continue;
        }
        let body_start = range.end + param_open_prefix.len();
        if close_r.start < body_start + 2
            || !prompt[..close_r.start].ends_with("</")
            || !prompt[close_r.end..].starts_with(param_close_suffix)
        {
            continue;
        }
        let body_end = close_r.start - 2;
        scratch.clear();
        push_grounding_ranges(&prompt[body_start..body_end], body_start, &mut scratch);
        if scratch.is_empty() {
            continue;
        }
        let out = merged.get_or_insert_with(|| {
            let mut v = Vec::with_capacity(ranges.len() + scratch.len() + 8);
            v.extend_from_slice(&ranges[..=idx]);
            v
        });
        out.extend(scratch.drain(..));
    }

    if let Some(merged) = merged {
        rendered.special_ranges = merged;
    }
}

pub(super) fn render(
    frontend: &Frontend,
    messages: &[Json],
    options: &Map<String, Json>,
) -> Result<RenderedPrompt> {
    Ok(render_with_prefix(frontend, messages, options, None, false)?.0)
}

pub(super) fn render_with_prefix(
    frontend: &Frontend,
    messages: &[Json],
    options: &Map<String, Json>,
    previous: Option<&super::RenderedPrefix>,
    build_prefix: bool,
) -> Result<(RenderedPrompt, Option<super::RenderedPrefix>, usize)> {
    let (conversation, assistant_hints, reasoning_effort_score) =
        conversation(frontend, messages, options)?;
    let (mut rendered, bos) = official(
        frontend.prompt_encoder,
        &conversation,
        reasoning_effort_score,
    )?;
    promote_assistant_tool_arg_grounding_spans(
        frontend.prompt_encoder,
        &conversation,
        &mut rendered,
    );
    let image_sources = rendered
        .image_sources
        .into_iter()
        .map(|source| match source {
            ImageSource::DataUrl { data_url, .. } => Ok(data_url),
            _ => Err(invalid("image input requires a data URL")),
        })
        .collect::<Result<Vec<_>>>()?;
    let mut checkpoint_hints = rendered.checkpoint_hints;
    append_assistant_checkpoint_hints(
        &rendered.prompt,
        &rendered.message_boundaries,
        &rendered.special_ranges,
        &assistant_hints,
        &mut checkpoint_hints,
    )?;
    let message_end_bytes =
        strip_leading_bos_boundary(&rendered.prompt, &rendered.message_boundaries, bos)?;
    if checkpoint_hints.is_empty()
        && !message_end_bytes.windows(2).any(|w| w[0] > w[1])
        && let Some(super::RenderedPrefix {
            kind:
                super::prefix::PrefixKind::Deepseek {
                    text: prev_text,
                    token_ids: prev_ids,
                    special_cuts: prev_cuts,
                    mark_ends: prev_marks,
                },
        }) = previous
    {
        let lcp =
            super::prefix::longest_common_prefix(rendered.prompt.as_bytes(), prev_text.as_bytes());
        let mut matched = 0usize;
        let mut cut_byte = 0usize;
        let mut cut_tok = 0usize;
        let mut prefix_images = 0usize;
        for (range, &(s_start, s_end, tok_end, is_image)) in
            rendered.special_ranges.iter().zip(prev_cuts.iter())
        {
            if range.start != s_start
                || range.end != s_end
                || s_end > lcp
                || tok_end > prev_ids.len()
            {
                break;
            }
            matched += 1;
            cut_byte = s_end;
            cut_tok = tok_end;
            if is_image {
                prefix_images += 1;
            }
        }
        if matched > 0
            && cut_tok > 0
            && all_prefix_marks_present(message_end_bytes, cut_byte, prev_marks)
        {
            let mut special_cuts = if build_prefix {
                let mut cuts = Vec::with_capacity(rendered.special_ranges.len());
                cuts.extend_from_slice(&prev_cuts[..matched]);
                cuts
            } else {
                Vec::new()
            };
            let (suffix_ids, mut suffix_offsets) = encode_deepseek_tail(
                frontend,
                &rendered.prompt,
                cut_byte,
                &rendered.special_ranges[matched..],
                cut_tok,
                prefix_images,
                image_sources.len(),
                build_prefix.then_some(&mut special_cuts),
            )?;
            // `encode_deepseek_tail` starts encoding at `cut_byte`, so every returned
            // prompt-relative byte offset is >= `cut_byte` and can be rebased to the suffix.
            for span in &mut suffix_offsets {
                debug_assert!(
                    span.0 >= cut_byte && span.1 >= cut_byte,
                    "suffix offset {span:?} precedes cut_byte {cut_byte}"
                );
                *span = (span.0 - cut_byte, span.1 - cut_byte);
            }
            let total_tokens = cut_tok + suffix_ids.len();
            if let Some((mut message_boundaries, suffix_byte_marks)) =
                super::prefix::resolve_prefix_marks(
                    message_end_bytes,
                    cut_byte,
                    cut_tok,
                    total_tokens,
                    prev_marks,
                )
            {
                let suffix_len = rendered.prompt.len() - cut_byte;
                let suffix_boundary_tokens = super::boundaries::token_ends(
                    &suffix_byte_marks,
                    &[],
                    &suffix_offsets,
                    suffix_len,
                )?;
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
                    let suffix_marks = super::prefix::record_mark_ends(
                        &suffix_byte_marks,
                        &suffix_offsets,
                        suffix_len,
                    );
                    let prefix_mark_count = prev_marks.partition_point(|&(b, _)| b < cut_byte);
                    let has_cut_mark = message_end_bytes.binary_search(&cut_byte).is_ok();
                    let mut mark_ends = Vec::with_capacity(
                        prefix_mark_count + usize::from(has_cut_mark) + suffix_marks.len(),
                    );
                    mark_ends.extend_from_slice(&prev_marks[..prefix_mark_count]);
                    if has_cut_mark {
                        mark_ends.push((cut_byte, Some(cut_tok)));
                    }
                    for (b, tok) in suffix_marks {
                        mark_ends.push((b + cut_byte, tok.map(|t| t + cut_tok)));
                    }
                    super::RenderedPrefix {
                        kind: super::prefix::PrefixKind::Deepseek {
                            text: rendered.prompt.clone(),
                            token_ids: token_ids.clone(),
                            special_cuts,
                            mark_ends,
                        },
                    }
                });
                return Ok((
                    RenderedPrompt {
                        text: rendered.prompt,
                        token_ids,
                        image_sources,
                        image_checkpoint_hints: Vec::new(),
                        ordinary: Vec::new(),
                        message_boundaries,
                    },
                    next_prefix,
                    cut_tok,
                ));
            }
        }
    }
    let mut special_cuts = Vec::with_capacity(if build_prefix {
        rendered.special_ranges.len()
    } else {
        0
    });
    let (token_ids, offsets) = encode_deepseek_tail(
        frontend,
        &rendered.prompt,
        0,
        &rendered.special_ranges,
        0,
        0,
        image_sources.len(),
        build_prefix.then_some(&mut special_cuts),
    )?;
    let message_boundaries = super::boundaries::token_ends(
        message_end_bytes,
        &checkpoint_hints,
        &offsets,
        rendered.prompt.len(),
    )?;
    let next_prefix = build_prefix.then(|| {
        let mark_ends =
            super::prefix::record_mark_ends(message_end_bytes, &offsets, rendered.prompt.len());
        super::RenderedPrefix {
            kind: super::prefix::PrefixKind::Deepseek {
                text: rendered.prompt.clone(),
                token_ids: token_ids.clone(),
                special_cuts,
                mark_ends,
            },
        }
    });
    Ok((
        RenderedPrompt {
            text: rendered.prompt,
            token_ids,
            image_sources,
            image_checkpoint_hints: Vec::new(),
            ordinary: Vec::new(),
            message_boundaries,
        },
        next_prefix,
        0,
    ))
}

/// Strip the leading post-BOS byte offset emitted by `deepseek-recipe-encoding`
/// (pinned at rev `5a548e5` in `helios/Cargo.toml`: `dsv4.rs` and `dsv41.rs` both
/// start the rendered prompt with `SpecialToken::Bos` and push its post-BOS byte
/// offset at `message_boundaries[0]` so `windows(2)` yields per-message spans).
///
/// Only offsets strictly beyond that BOS end terminate non-empty messages; keeping
/// index 0 (or zero-byte leading messages at the same offset) would emit a 1-token
/// BOS boundary on every DeepSeek prompt. Verifies the leading BOS offset explicitly
/// so an upstream encoder change cannot silently drop the first real message boundary.
fn strip_leading_bos_boundary<'a>(
    prompt: &str,
    message_boundaries: &'a [usize],
    bos: &str,
) -> Result<&'a [usize]> {
    if bos.is_empty()
        || !prompt.starts_with(bos)
        || message_boundaries.first().copied() != Some(bos.len())
    {
        return Err(invalid(
            "rendered DeepSeek prompt did not place the post-BOS offset at message_boundaries[0]",
        ));
    }
    let rest = &message_boundaries[1..];
    let skip = rest.iter().take_while(|&&b| b <= bos.len()).count();
    Ok(&rest[skip..])
}

impl Frontend {
    pub fn image_placeholder_token_id(&self) -> Result<u32> {
        if let Some(id) = self.image_placeholder_token_id {
            return Ok(id);
        }
        let ids = self.encode("<｜deepseek_image｜>", false)?;
        if ids.len() != 1 {
            return Err(invalid("image placeholder must encode to one token"));
        }
        Ok(ids[0])
    }
}

#[cfg(test)]
mod tests {
    use super::{
        is_canonical_compact_json_object, is_supported_deepseek_option_key, official,
        resolve_option, strip_leading_bos_boundary, tool_arguments,
    };
    use crate::frontend::PromptEncoder;
    use deepseek_recipe_core::{
        conversation::{Conversation, ReasoningEffort, ResponseFormat},
        messages::{InputMessage, ToolCall},
        prompt::Prompt,
        special_tokens::SpecialToken,
        tools::{ToolChoice, ToolDefinition},
    };
    use deepseek_recipe_encoding::{
        PromptEncoding, dsv4::DeepseekV4Encoding, dsv41::DeepseekV41Encoding,
    };
    use serde_json::{Value as Json, json};
    use std::hint::black_box;
    use std::time::Instant;

    fn legacy_tool_arguments(value: &Json) -> Result<String, &'static str> {
        let parsed = if let Some(text) = value.as_str() {
            serde_json::from_str::<Json>(text)
                .map_err(|_| "tool arguments must contain a JSON object")?
        } else {
            value.clone()
        };
        if !parsed.is_object() {
            return Err("tool arguments must contain a JSON object");
        }
        serde_json::to_string(&parsed).map_err(|_| "serialize error")
    }

    // Unit tests here exercise `strip_leading_bos_boundary` invariants on
    // synthetic prompts (including custom and empty BOS edge cases). End-to-end
    // coverage against the real `DeepseekV4Encoding`/`DeepseekV41Encoding` BOS
    // spellings lives in `helios/tests/deepseek_encoder.rs`
    // (`deepseek_message_boundaries_omit_bos_offset_on_cold_and_incremental_renders`).
    #[test]
    fn strip_leading_bos_boundary_drops_bos_and_zero_byte_duplicates() {
        let bos = SpecialToken::Bos.default_str();
        let system_prefix = SpecialToken::System.default_str();
        let user_prefix = SpecialToken::User.default_str();
        let system_msg = format!("{system_prefix}hi");
        let prompt = format!("{bos}{system_msg}{user_prefix}yo");
        let bos_len = bos.len();
        let system_end = bos_len + system_msg.len();
        assert_eq!(
            strip_leading_bos_boundary(
                &prompt,
                &[bos_len, bos_len, system_end, prompt.len()],
                bos,
            )
            .unwrap(),
            &[system_end, prompt.len()]
        );
        assert!(
            strip_leading_bos_boundary(&prompt, &[bos_len], bos)
                .unwrap()
                .is_empty()
        );

        let custom_bos = "<custom_bos>";
        let custom_msg = "<custom_sys>hi";
        let custom_prompt = format!("{custom_bos}{custom_msg}<custom_user>yo");
        let custom_bos_len = custom_bos.len();
        let custom_end = custom_bos_len + custom_msg.len();
        assert_eq!(
            strip_leading_bos_boundary(
                &custom_prompt,
                &[custom_bos_len, custom_end, custom_prompt.len()],
                custom_bos,
            )
            .unwrap(),
            &[custom_end, custom_prompt.len()]
        );
    }

    #[test]
    fn strip_leading_bos_boundary_rejects_missing_or_mismatched_bos_offset() {
        let bos = SpecialToken::Bos.default_str();
        let user_prefix = SpecialToken::User.default_str();
        let prompt = format!("{bos}{user_prefix}hello");
        let bos_len = bos.len();
        assert!(strip_leading_bos_boundary(&prompt, &[], bos).is_err());
        assert!(strip_leading_bos_boundary(&prompt, &[bos_len + 4, prompt.len()], bos).is_err());
        assert!(
            strip_leading_bos_boundary(&format!("{user_prefix}hello"), &[bos_len], bos).is_err()
        );
        assert!(strip_leading_bos_boundary(&prompt, &[0], "").is_err());
    }

    #[test]
    fn tool_arguments_fast_path_matches_serde_json_oracle() {
        // Inputs that MUST take the fast path (`is_canonical_compact_json_object == true`).
        let fast_cases = [
            "{}",
            r#"{"path":"src/main.rs","line":42,"ok":true,"dry":false,"extra":null}"#,
            r#"{"a":0,"b":-1,"c":18446744073709551615,"d":-9223372036854775808}"#,
            r#"{"escaped":"a\"b\\c\bd\fe\nf\rg\th","utf8":"héllo 世界 🚀"}"#,
            r#"{"nested":{"arr":[1,2,{"k":"v"},[],{}]},"empty":[]}"#,
            "{\"del\":\"\x7f\",\"ls\":\"\u{2028}\",\"ps\":\"\u{2029}\",\"slash\":\"a/b\"}",
        ];
        for text in fast_cases {
            assert!(
                is_canonical_compact_json_object(text),
                "expected fast path for canonical compact object: {text}"
            );
            let input = Json::String(text.to_owned());
            assert_eq!(
                tool_arguments(&input).unwrap(),
                legacy_tool_arguments(&input).unwrap(),
                "mismatch on fast-path input: {text}"
            );
        }

        // Inputs that MUST fall back to `serde_json` (non-canonical or invalid),
        // and still produce exact Ok/Err parity with the legacy oracle.
        let fallback_cases = [
            // Whitespace / pretty-printed
            r#"{ "a": 1 }"#,
            " {\"a\":1}",
            "{\"a\":1}\n",
            // Duplicate keys (top-level and nested)
            r#"{"a":1,"a":2}"#,
            r#"{"items":[{"k":1,"k":2}]}"#,
            // Escapes that `serde_json::to_string` normalizes
            r#"{"slash":"a\/b"}"#,
            r#"{"unicode":"\u0041"}"#,
            r#"{"ctrl":"\u0000"}"#,
            // Numbers routed to fallback (-0, floats, exponents, integer overflow, leading zeros)
            r#"{"neg_zero":-0}"#,
            r#"{"float":1.0}"#,
            r#"{"exp":1e2}"#,
            r#"{"big_pos":18446744073709551616}"#,
            r#"{"big_neg":-9223372036854775809}"#,
            r#"{"leading_zero":01}"#,
            // > 16 keys
            r#"{"k0":0,"k1":1,"k2":2,"k3":3,"k4":4,"k5":5,"k6":6,"k7":7,"k8":8,"k9":9,"k10":10,"k11":11,"k12":12,"k13":13,"k14":14,"k15":15,"k16":16}"#,
            // Non-objects & malformed JSON
            "",
            "[1,2,3]",
            "\"hello\"",
            "42",
            "null",
            "{",
            r#"{"a":1,}"#,
            r#"{"a":true1}"#,
            "{\"ctrl\":\"\x01\"}",
            r#"{"a":1}trailing"#,
        ];
        for text in fallback_cases {
            assert!(
                !is_canonical_compact_json_object(text),
                "expected fallback for non-canonical/invalid input: {text:?}"
            );
            let input = Json::String(text.to_owned());
            assert_eq!(
                tool_arguments(&input).ok(),
                legacy_tool_arguments(&input).ok(),
                "parity mismatch on fallback string input: {text:?}"
            );
        }

        // Non-string JSON inputs (direct object serialization without clone + rejections).
        let non_string_cases = [
            json!({"path": "a.rs", "lines": [1, 2, 3]}),
            json!({}),
            json!([1, 2]),
            json!(42),
            json!(null),
            json!(true),
        ];
        for input in &non_string_cases {
            assert_eq!(
                tool_arguments(input).ok(),
                legacy_tool_arguments(input).ok(),
                "parity mismatch on non-string input: {input}"
            );
        }
    }

    #[test]
    fn cached_official_encoders_match_fresh_construction() {
        let mut sys = Prompt::new();
        sys.push_plain("You are a coding assistant.");
        let mut usr = Prompt::new();
        usr.push_plain("Inspect the build.");
        let conv = Conversation {
            messages: vec![
                InputMessage::System {
                    content: sys,
                    image_sources: Vec::new(),
                    tools: None,
                },
                InputMessage::User {
                    content: usr,
                    image_sources: Vec::new(),
                },
                InputMessage::Assistant {
                    content: "Checked.".to_owned(),
                    reasoning_content: Some("Checking files.".to_owned()),
                    tool_calls: Some(vec![ToolCall {
                        id: "call_1".to_owned(),
                        name: "read_file".to_owned(),
                        arguments: r#"{"path":"Cargo.toml"}"#.to_owned(),
                    }]),
                    prefix: false,
                },
            ],
            thinking_mode: true,
            tools: vec![ToolDefinition {
                name: "read_file".to_owned(),
                description: Some("Read a file".to_owned()),
                parameters: json!({"type":"object","properties":{"path":{"type":"string"}}}),
                defer_loading: false,
                strict: Some(true),
            }],
            tool_choice: ToolChoice::Auto,
            reasoning_effort: Some(ReasoningEffort::High),
            response_format: ResponseFormat::Text,
        };

        let (v4_cached, v4_bos) = official(PromptEncoder::DeepseekV4, &conv, None).unwrap();
        let v4_fresh = DeepseekV4Encoding::new().render_conversation(&conv);
        assert_eq!(v4_bos, SpecialToken::Bos.default_str());
        assert_eq!(v4_cached.prompt, v4_fresh.prompt);
        assert_eq!(v4_cached.special_ranges, v4_fresh.special_ranges);
        assert_eq!(v4_cached.message_boundaries, v4_fresh.message_boundaries);

        for score in [None, Some(50u8), Some(100u8)] {
            let (v41_cached, v41_bos) = official(PromptEncoder::DeepseekV41, &conv, score).unwrap();
            let mut fresh = DeepseekV41Encoding::new();
            if let Some(s) = score {
                fresh = fresh.with_reasoning_effort_score(s).unwrap();
            }
            let v41_fresh = fresh.render_conversation(&conv);
            assert_eq!(v41_bos, SpecialToken::Bos.default_str());
            assert_eq!(v41_cached.prompt, v41_fresh.prompt);
            assert_eq!(v41_cached.special_ranges, v41_fresh.special_ranges);
            assert_eq!(v41_cached.message_boundaries, v41_fresh.message_boundaries);
        }
    }

    #[test]
    fn resolve_option_matches_legacy_map_merge_across_all_thinking_combinations() {
        fn legacy_thinking_mode(
            defaults: &serde_json::Map<String, Json>,
            options: &serde_json::Map<String, Json>,
        ) -> Result<bool, &'static str> {
            let mut merged = defaults.clone();
            if options.contains_key("enable_thinking") && !options.contains_key("thinking_mode") {
                merged.remove("thinking_mode");
            }
            if options.contains_key("thinking_mode") {
                merged.remove("enable_thinking");
            }
            merged.extend(options.clone());
            if !merged.contains_key("thinking_mode") && !merged.contains_key("enable_thinking") {
                merged.insert("thinking_mode".into(), "thinking".into());
            }
            match merged.get("thinking_mode").filter(|v| !v.is_null()) {
                Some(Json::String(v)) if v == "thinking" => Ok(true),
                Some(Json::String(v)) if v == "chat" => Ok(false),
                Some(_) => Err("bad thinking_mode"),
                None => match merged.get("enable_thinking").filter(|v| !v.is_null()) {
                    None => Ok(true),
                    Some(Json::Bool(v)) => Ok(*v),
                    _ => Err("bad enable_thinking"),
                },
            }
        }

        let tm_vals = [
            None,
            Some(json!(null)),
            Some(json!("thinking")),
            Some(json!("chat")),
            Some(json!("bad")),
        ];
        let et_vals = [
            None,
            Some(json!(null)),
            Some(json!(true)),
            Some(json!(false)),
            Some(json!(123)),
        ];
        for d_tm in &tm_vals {
            for d_et in &et_vals {
                let mut defaults = serde_json::Map::new();
                if let Some(v) = d_tm {
                    defaults.insert("thinking_mode".into(), v.clone());
                }
                if let Some(v) = d_et {
                    defaults.insert("enable_thinking".into(), v.clone());
                }
                for o_tm in &tm_vals {
                    for o_et in &et_vals {
                        let mut options = serde_json::Map::new();
                        if let Some(v) = o_tm {
                            options.insert("thinking_mode".into(), v.clone());
                        }
                        if let Some(v) = o_et {
                            options.insert("enable_thinking".into(), v.clone());
                        }
                        let actual = match resolve_option(&defaults, &options, "thinking_mode")
                            .filter(|v| !v.is_null())
                        {
                            Some(Json::String(v)) if v == "thinking" => Ok(true),
                            Some(Json::String(v)) if v == "chat" => Ok(false),
                            Some(_) => Err("bad thinking_mode"),
                            None => match resolve_option(&defaults, &options, "enable_thinking")
                                .filter(|v| !v.is_null())
                            {
                                None => Ok(true),
                                Some(Json::Bool(v)) => Ok(*v),
                                _ => Err("bad enable_thinking"),
                            },
                        };
                        assert_eq!(
                            actual,
                            legacy_thinking_mode(&defaults, &options),
                            "mismatch for defaults={defaults:?} options={options:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "manual release microbenchmark for DeepSeek prompt-prep fast paths"]
    fn bench_deepseek_prompt_prep_ab() {
        let mut defaults = serde_json::Map::new();
        defaults.insert("add_generation_prompt".into(), json!(true));
        defaults.insert("thinking_mode".into(), json!("thinking"));

        let tools: Vec<Json> = (0..20)
            .map(|i| {
                json!({
                    "type": "function",
                    "function": {
                        "name": format!("tool_{i}"),
                        "description": format!("Perform repository action #{i} with structured parameters."),
                        "strict": true,
                        "parameters": {
                            "type": "object",
                            "additionalProperties": false,
                            "properties": {
                                "path": {"type": "string", "description": "Absolute file path"},
                                "start_line": {"type": "integer", "description": "1-based start line"},
                                "end_line": {"type": "integer", "description": "1-based end line"},
                                "content": {"type": "string", "description": "Replacement body"},
                                "dry_run": {"type": "boolean"}
                            },
                            "required": ["path", "content"]
                        }
                    }
                })
            })
            .collect();
        let mut options = serde_json::Map::new();
        options.insert("tools".into(), Json::Array(tools));
        options.insert("reasoning_effort".into(), json!(75));

        let big_code: String = (0..40)
            .map(|i| {
                format!("pub fn helper_{i}(x: usize) -> usize {{ x.wrapping_mul(31) + {i} }}\n")
            })
            .collect();
        let tool_args_samples: Vec<Json> = (0..24)
            .map(|i| {
                Json::String(
                    serde_json::to_string(&json!({
                        "path": format!("crates/helios/src/module_{i}.rs"),
                        "start_line": i * 10 + 1,
                        "end_line": i * 10 + 40,
                        "content": big_code,
                        "dry_run": false
                    }))
                    .unwrap(),
                )
            })
            .collect();
        let assistant_bodies: Vec<String> = (0..12)
            .map(|i| format!("Updated module_{i}.rs:\n```rust\n{big_code}```\n"))
            .collect();

        let mut sys = Prompt::new();
        sys.push_plain("System instructions for coding agent.");
        let mut usr = Prompt::new();
        usr.push_plain("Refactor module_12.rs cleanly.");
        let conv = Conversation {
            messages: vec![
                InputMessage::System {
                    content: sys,
                    image_sources: Vec::new(),
                    tools: None,
                },
                InputMessage::User {
                    content: usr,
                    image_sources: Vec::new(),
                },
            ],
            thinking_mode: true,
            tools: Vec::new(),
            tool_choice: ToolChoice::Auto,
            reasoning_effort: None,
            response_format: ResponseFormat::Text,
        };

        // Warm lazy encoders once before timing.
        let _ = official(PromptEncoder::DeepseekV41, &conv, Some(75)).unwrap();

        let iters = 2_000usize;

        // 1. Options validation + lookup (like-for-like key validation in both arms)
        let t0 = Instant::now();
        let mut acc = 0usize;
        for _ in 0..iters {
            let mut merged = black_box(&defaults).clone();
            if options.contains_key("enable_thinking") && !options.contains_key("thinking_mode") {
                merged.remove("thinking_mode");
            }
            if options.contains_key("thinking_mode") {
                merged.remove("enable_thinking");
            }
            merged.extend(black_box(&options).clone());
            assert!(merged.keys().all(|k| is_supported_deepseek_option_key(k)));
            acc += merged
                .get("tools")
                .and_then(Json::as_array)
                .map_or(0, Vec::len);
        }
        let legacy_opt_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t1 = Instant::now();
        let mut acc2 = 0usize;
        for _ in 0..iters {
            let opts = black_box(&options);
            let defs = black_box(&defaults);
            assert!(
                defs.keys()
                    .chain(opts.keys())
                    .all(|k| is_supported_deepseek_option_key(k))
            );
            acc2 += resolve_option(defs, opts, "tools")
                .and_then(Json::as_array)
                .map_or(0, Vec::len);
        }
        let opt_opt_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        assert_eq!(acc, acc2);

        // 2. Tool arguments (24 compact JSON calls: legacy serde_json DOM vs fast canonical scan)
        let arg_iters = 500usize;
        let t2 = Instant::now();
        let mut len_a = 0usize;
        for _ in 0..arg_iters {
            for sample in &tool_args_samples {
                len_a += legacy_tool_arguments(black_box(sample)).unwrap().len();
            }
        }
        let legacy_args_us = t2.elapsed().as_secs_f64() * 1e6 / arg_iters as f64;

        let t3 = Instant::now();
        let mut len_b = 0usize;
        for _ in 0..arg_iters {
            for sample in &tool_args_samples {
                len_b += tool_arguments(black_box(sample)).unwrap().len();
            }
        }
        let opt_args_us = t3.elapsed().as_secs_f64() * 1e6 / arg_iters as f64;
        assert_eq!(len_a, len_b);

        // 3. Official V4.1 encoder render (fresh DeepseekV41Encoding::new() vs cached LazyLock)
        let enc_iters = 2_000usize;
        let t4 = Instant::now();
        let mut plen_a = 0usize;
        for _ in 0..enc_iters {
            let rendered = DeepseekV41Encoding::new()
                .with_reasoning_effort_score(75)
                .unwrap()
                .render_conversation(black_box(&conv));
            plen_a += rendered.prompt.len();
        }
        let legacy_enc_us = t4.elapsed().as_secs_f64() * 1e6 / enc_iters as f64;

        let t5 = Instant::now();
        let mut plen_b = 0usize;
        for _ in 0..enc_iters {
            let (rendered, _) =
                official(PromptEncoder::DeepseekV41, black_box(&conv), Some(75)).unwrap();
            plen_b += rendered.prompt.len();
        }
        let opt_enc_us = t5.elapsed().as_secs_f64() * 1e6 / enc_iters as f64;
        assert_eq!(plen_a, plen_b);

        // 4. Combined per-request DeepSeek V4.1 prompt prep (20 tools + 12 assistant msgs + 24 calls + official)
        let comb_iters = 400usize;
        let t6 = Instant::now();
        let mut comb_a = 0usize;
        for _ in 0..comb_iters {
            let mut merged = black_box(&defaults).clone();
            merged.extend(black_box(&options).clone());
            assert!(merged.keys().all(|k| is_supported_deepseek_option_key(k)));
            let mut hints: Vec<(String, Vec<usize>)> = Vec::new();
            for body in &assistant_bodies {
                hints.push((black_box(body).clone(), Vec::new()));
            }
            for sample in &tool_args_samples {
                comb_a += legacy_tool_arguments(black_box(sample)).unwrap().len();
            }
            let rendered = DeepseekV41Encoding::new()
                .with_reasoning_effort_score(75)
                .unwrap()
                .render_conversation(black_box(&conv));
            comb_a += rendered.prompt.len() + hints.len();
        }
        let legacy_comb_us = t6.elapsed().as_secs_f64() * 1e6 / comb_iters as f64;

        let t7 = Instant::now();
        let mut comb_b = 0usize;
        for _ in 0..comb_iters {
            let opts = black_box(&options);
            let defs = black_box(&defaults);
            assert!(
                defs.keys()
                    .chain(opts.keys())
                    .all(|k| is_supported_deepseek_option_key(k))
            );
            let _ = resolve_option(defs, opts, "tools");
            let mut hints: Vec<(String, Vec<usize>)> = Vec::new();
            for _ in &assistant_bodies {
                hints.push((String::new(), Vec::new()));
            }
            for sample in &tool_args_samples {
                comb_b += tool_arguments(black_box(sample)).unwrap().len();
            }
            let (rendered, _) =
                official(PromptEncoder::DeepseekV41, black_box(&conv), Some(75)).unwrap();
            comb_b += rendered.prompt.len() + hints.len();
        }
        let opt_comb_us = t7.elapsed().as_secs_f64() * 1e6 / comb_iters as f64;
        assert_eq!(comb_a, comb_b);

        eprintln!(
            "BENCH_OPTIONS_20TOOLS: legacy={legacy_opt_us:.2}us opt={opt_opt_us:.2}us speedup={:.2}x",
            legacy_opt_us / opt_opt_us.max(1e-6)
        );
        eprintln!(
            "BENCH_TOOL_ARGS_24CALLS: legacy={legacy_args_us:.2}us opt={opt_args_us:.2}us speedup={:.2}x",
            legacy_args_us / opt_args_us.max(1e-6)
        );
        eprintln!(
            "BENCH_OFFICIAL_V41_RENDER: legacy={legacy_enc_us:.2}us opt={opt_enc_us:.2}us speedup={:.2}x",
            legacy_enc_us / opt_enc_us.max(1e-6)
        );
        eprintln!(
            "BENCH_COMBINED_20T_12A_24C: legacy={legacy_comb_us:.2}us opt={opt_comb_us:.2}us speedup={:.2}x",
            legacy_comb_us / opt_comb_us.max(1e-6)
        );
    }

    fn test_deepseek_frontend(encoder: PromptEncoder) -> (crate::frontend::Frontend, std::path::PathBuf) {
        use crate::frontend::{Asset, Frontend, FrontendAssets, FrontendSettings, TokenizerSettings};
        use sha2::{Digest, Sha256};
        use tokenizers::{AddedToken, Tokenizer};

        let model = tokenizers::models::wordlevel::WordLevel::builder()
            .vocab([("[UNK]".into(), 0)].into_iter().collect())
            .unk_token("[UNK]".into())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::whitespace::Whitespace));
        tokenizer
            .add_special_tokens(
                [
                    "<｜begin▁of▁sentence｜>",
                    "<｜System｜>",
                    "<｜User｜>",
                    "<｜Assistant｜>",
                    "<think>",
                    "</think>",
                    "<｜end▁of▁sentence｜>",
                    "<｜deepseek_image｜>",
                    "｜DSML｜",
                ]
                .map(|s| AddedToken::from(s, true)),
            )
            .unwrap();
        let bytes = tokenizer.to_string(false).unwrap().into_bytes();
        let path = std::env::temp_dir().join(format!(
            "flare-ds-bench-{}-{:?}.json",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, &bytes).unwrap();
        let settings: FrontendSettings = serde_json::from_value(json!({
            "tokenizer": {},
            "eos_token_ids": [],
            "prompt_encoder": i32::from(encoder),
            "image_placeholder_token_id": 8,
            "template_encoding": 0
        }))
        .unwrap();
        let mut defaults = serde_json::Map::new();
        defaults.insert("add_generation_prompt".into(), json!(true));
        let frontend = Frontend::load_with_settings(
            FrontendAssets {
                tokenizer: Asset {
                    path: path.clone(),
                    sha256: format!("{:x}", Sha256::digest(&bytes)),
                    range: None,
                },
                tokens: TokenizerSettings::default(),
                chat_template: None,
            },
            defaults,
            &settings,
        )
        .unwrap();
        (frontend, path)
    }

    /// True copied-binary release A/B benchmark for `official()` numeric reasoning effort,
    /// `is_canonical_compact_json_object` SWAR scanning, `assistant_hints` resolution,
    /// `encode_deepseek_tail` special-token lookups, and `render_with_prefix` mark checks.
    /// Run with:
    /// `<test-binary> frontend::deepseek::tests::bench_deepseek_v41_hot_paths --exact --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore = "manual release benchmark (--release -- --ignored --nocapture)"]
    fn bench_deepseek_v41_hot_paths() {
        let (frontend, tmp_path) = test_deepseek_frontend(PromptEncoder::DeepseekV41);

        // 1. Numeric `reasoning_effort` (`Some(75)`) calls to `official()`.
        let mut sys = Prompt::new();
        sys.push_plain("You are a coding assistant.");
        let mut usr = Prompt::new();
        usr.push_plain("Inspect crates/helios/src/frontend/deepseek.rs.");
        let conv = Conversation {
            messages: vec![
                InputMessage::System {
                    content: sys,
                    image_sources: Vec::new(),
                    tools: None,
                },
                InputMessage::User {
                    content: usr,
                    image_sources: Vec::new(),
                },
            ],
            thinking_mode: true,
            tools: Vec::new(),
            tool_choice: ToolChoice::Auto,
            reasoning_effort: None,
            response_format: ResponseFormat::Text,
        };
        // Warm cache once before timing.
        let _ = official(PromptEncoder::DeepseekV41, &conv, Some(75)).unwrap();

        const SCORED_ITERS: usize = 4_000;
        let t0 = Instant::now();
        let mut scored_bytes = 0usize;
        for _ in 0..SCORED_ITERS {
            let (r, _) = official(PromptEncoder::DeepseekV41, black_box(&conv), Some(75)).unwrap();
            scored_bytes += r.prompt.len();
        }
        let dt_scored_ms = t0.elapsed().as_secs_f64() * 1e3;

        // 2. Large canonical compact JSON tool arguments (`is_canonical_compact_json_object`).
        let big_code: String = (0..64)
            .map(|i| {
                format!("pub fn helper_{i}(x: usize, label: &str) -> Result<usize> {{ Ok(x.wrapping_mul(31) + {i}) }} // line\n")
            })
            .collect();
        let tool_args_strings: Vec<String> = (0..24)
            .map(|i| {
                serde_json::to_string(&json!({
                    "path": format!("crates/helios/src/module_{i}.rs"),
                    "start_line": i * 10 + 1,
                    "end_line": i * 10 + 64,
                    "old_string": &big_code[..big_code.len() / 2],
                    "new_string": &big_code,
                    "dry_run": false
                }))
                .unwrap()
            })
            .collect();
        const SWAR_ITERS: usize = 800;
        let t1 = Instant::now();
        let mut swar_hits = 0usize;
        for _ in 0..SWAR_ITERS {
            for s in &tool_args_strings {
                if is_canonical_compact_json_object(black_box(s.as_str())) {
                    swar_hits += s.len();
                }
            }
        }
        let dt_swar_ms = t1.elapsed().as_secs_f64() * 1e3;

        // 3. 80-turn multi-turn conversation with assistant checkpoint hints + scored effort.
        let mut msgs_hinted = vec![json!({"role": "system", "content": "Coding agent."})];
        for turn in 0..80 {
            msgs_hinted.push(json!({"role": "user", "content": format!("Check step {turn}.") }));
            msgs_hinted.push(json!({
                "role": "assistant",
                "reasoning_content": format!("Thinking step {turn}."),
                "content": format!("Completed step {turn} cleanly."),
                "_checkpoint_hints": [0]
            }));
        }
        msgs_hinted.push(json!({"role": "user", "content": "Final check."}));
        let mut opts_scored = serde_json::Map::new();
        opts_scored.insert("reasoning_effort".into(), json!(75));

        const HINTS_ITERS: usize = 60;
        let t2 = Instant::now();
        let mut hints_check = 0usize;
        for _ in 0..HINTS_ITERS {
            let (rp, _, _) = super::render_with_prefix(
                &frontend,
                black_box(&msgs_hinted),
                black_box(&opts_scored),
                None,
                false,
            )
            .unwrap();
            hints_check += rp.token_ids.len() + rp.message_boundaries.len();
        }
        let dt_hints_ms = t2.elapsed().as_secs_f64() * 1e3;

        // 4. 120-turn multi-turn incremental prefix reuse (`build_prefix = true`) with scored effort.
        let mut msgs_120 = vec![json!({"role": "system", "content": "Coding agent."})];
        for turn in 0..120 {
            msgs_120.push(json!({"role": "user", "content": format!("Run task {turn}.") }));
            msgs_120.push(json!({
                "role": "assistant",
                "reasoning_content": format!("Planning task {turn}."),
                "content": format!("Done task {turn}.")
            }));
        }
        msgs_120.push(json!({"role": "user", "content": "Next turn."}));
        let (_, prev_prefix, _) =
            super::render_with_prefix(&frontend, &msgs_120, &opts_scored, None, true).unwrap();
        let prev_prefix = prev_prefix.unwrap();
        let mut msgs_120_next = msgs_120.clone();
        msgs_120_next.push(json!({
            "role": "assistant",
            "reasoning_content": "Finishing.",
            "content": "Ready."
        }));
        msgs_120_next.push(json!({"role": "user", "content": "Ship it."}));

        const PREFIX_ITERS: usize = 80;
        let t3 = Instant::now();
        let mut prefix_check = 0usize;
        for _ in 0..PREFIX_ITERS {
            let (rp, next_p, cut) = super::render_with_prefix(
                &frontend,
                black_box(&msgs_120_next),
                black_box(&opts_scored),
                Some(&prev_prefix),
                true,
            )
            .unwrap();
            prefix_check += rp.token_ids.len() + rp.message_boundaries.len() + cut
                + usize::from(next_p.is_some());
        }
        let dt_prefix_ms = t3.elapsed().as_secs_f64() * 1e3;

        let _ = std::fs::remove_file(&tmp_path);
        eprintln!(
            "BENCH deepseek_v41_frontend: scored75={dt_scored_ms:.2}ms(bytes={scored_bytes}) \
            | tool_args_swar={dt_swar_ms:.2}ms(bytes={swar_hits}) \
            | hints_80t={dt_hints_ms:.2}ms(chk={hints_check}) \
            | prefix_120t={dt_prefix_ms:.2}ms(chk={prefix_check})"
        );
    }

    #[test]
    fn swar_parse_canonical_string_matches_byte_reference_across_alignments_and_pairs() {
        fn ref_parse_canonical_string(bytes: &[u8], pos: &mut usize) -> bool {
            if bytes.get(*pos) != Some(&b'"') {
                return false;
            }
            let mut i = *pos + 1;
            while i < bytes.len() {
                let b = bytes[i];
                if b == b'"' {
                    *pos = i + 1;
                    return true;
                }
                if b < 0x20 {
                    return false;
                }
                if b == b'\\' {
                    i += 1;
                    match bytes.get(i) {
                        Some(b'"' | b'\\' | b'b' | b'f' | b'n' | b'r' | b't') => i += 1,
                        _ => return false,
                    }
                } else {
                    i += 1;
                }
            }
            false
        }

        let check = |raw: &str| {
            let bytes = raw.as_bytes();
            let mut p_actual = 0usize;
            let mut p_ref = 0usize;
            let ok_actual = super::parse_canonical_string(bytes, &mut p_actual);
            let ok_ref = ref_parse_canonical_string(bytes, &mut p_ref);
            assert_eq!(ok_actual, ok_ref, "ok mismatch on {raw:?}");
            if ok_ref {
                assert_eq!(p_actual, p_ref, "pos mismatch on {raw:?}");
            }
        };

        // 1. Every ASCII char + multi-byte UTF-8 across lane alignments 0..=16.
        let mut chars: Vec<char> = (0u8..=0x7f).map(char::from).collect();
        chars.extend(['é', 'λ', '東', '｜', '🚀']);
        for &c in &chars {
            for pre in 0..=16 {
                let mut s = String::with_capacity(pre + 16);
                s.push('"');
                s.push_str(&"a".repeat(pre));
                s.push(c);
                s.push_str("tail\"");
                check(&s);
            }
        }

        // 2. Exhaustive adjacent pairs across SWAR borrow-boundary bytes in lanes 0..=8.
        let boundary = [
            '\x00', '\x01', '\x1f', ' ', '"', '\\', 'n', 't', '/', 'u', '\x7f', 'é',
        ];
        for &a in &boundary {
            for &b in &boundary {
                for pre in 0..=8 {
                    let mut s = String::new();
                    s.push('"');
                    s.push_str(&"x".repeat(pre));
                    s.push(a);
                    s.push(b);
                    s.push_str("01234567\"");
                    check(&s);
                }
            }
        }

        // 3. Valid and invalid escape endings + unterminated strings.
        for case in [
            "\"\"",
            "\"\\\"\\\\\\b\\f\\n\\r\\t\"",
            "\"\\/\"",
            "\"\\u0041\"",
            "\"\\x\"",
            "\"unterminated\\",
            "\"unterminated",
            "noquote\"",
        ] {
            check(case);
        }
        for len in 0..=65 {
            let body = &"AbcDef0123456789".repeat(5)[..len];
            check(&format!("\"{body}\""));
        }
    }

    #[test]
    fn scored_deepseek_v41_cache_matches_fresh_across_bounds_and_rejects_out_of_range() {
        let mut usr = Prompt::new();
        usr.push_plain("Check score caching.");
        let conv = Conversation {
            messages: vec![InputMessage::User {
                content: usr,
                image_sources: Vec::new(),
            }],
            thinking_mode: true,
            tools: Vec::new(),
            tool_choice: ToolChoice::Auto,
            reasoning_effort: None,
            response_format: ResponseFormat::Text,
        };
        for score in [1u8, 25, 50, 75, 100] {
            let expected = DeepseekV41Encoding::new()
                .with_reasoning_effort_score(score)
                .unwrap()
                .render_conversation(&conv);
            // Call twice to exercise both cold `OnceLock` fill and warm cache hit.
            for _ in 0..2 {
                let (got, bos) = official(PromptEncoder::DeepseekV41, &conv, Some(score)).unwrap();
                assert!(
                    super::DEEPSEEK_V41_SCORED_ENCODINGS[usize::from(score) - 1]
                        .get()
                        .is_some(),
                    "score {score} should populate DEEPSEEK_V41_SCORED_ENCODINGS"
                );
                assert_eq!(bos, SpecialToken::Bos.default_str());
                assert_eq!(got.prompt, expected.prompt);
                assert_eq!(got.special_ranges, expected.special_ranges);
                assert_eq!(got.message_boundaries, expected.message_boundaries);
            }
        }
        assert!(official(PromptEncoder::DeepseekV41, &conv, Some(0)).is_err());
        assert!(official(PromptEncoder::DeepseekV41, &conv, Some(101)).is_err());
    }

    #[test]
    fn linear_assistant_hints_and_prefix_marks_match_reference_and_error_paths() {
        let a = SpecialToken::Assistant.default_str();
        let te = SpecialToken::ThinkingEnd.default_str();
        let u = SpecialToken::User.default_str();

        // Build a 3-turn synthetic prompt with sorted special_ranges and mixed hinted/unhinted turns.
        let mut prompt = String::new();
        let mut bounds = vec![0usize];
        let mut ranges = Vec::new();

        // Turn 0: user
        let s = prompt.len();
        prompt.push_str(u);
        ranges.push(s..prompt.len());
        prompt.push_str("q0");
        bounds.push(prompt.len());

        // Turn 1: assistant (unhinted)
        let s = prompt.len();
        prompt.push_str(a);
        ranges.push(s..prompt.len());
        prompt.push_str("r0");
        let s = prompt.len();
        prompt.push_str(te);
        ranges.push(s..prompt.len());
        prompt.push_str("ans0");
        bounds.push(prompt.len());

        // Turn 2: assistant (hinted at offsets 2 and 4)
        let s = prompt.len();
        prompt.push_str(a);
        ranges.push(s..prompt.len());
        prompt.push_str("r1");
        let s = prompt.len();
        prompt.push_str(te);
        ranges.push(s..prompt.len());
        let expected_end_2 = prompt.len();
        prompt.push_str("ans1!");
        bounds.push(prompt.len());

        let hints = vec![
            (String::new(), Vec::new()),
            ("ans1!".to_owned(), vec![2, 5]),
        ];

        // Sorted fast path matches expected offsets.
        let mut out_sorted = vec![7usize];
        super::append_assistant_checkpoint_hints(&prompt, &bounds, &ranges, &hints, &mut out_sorted)
            .unwrap();
        assert_eq!(out_sorted, vec![7, expected_end_2 + 2, expected_end_2 + 5]);

        // Unsorted `special_ranges` exercises fallback and produces identical offsets.
        let mut reversed_ranges = ranges.clone();
        reversed_ranges.reverse();
        let mut out_unsorted = vec![7usize];
        super::append_assistant_checkpoint_hints(
            &prompt,
            &bounds,
            &reversed_ranges,
            &hints,
            &mut out_unsorted,
        )
        .unwrap();
        assert_eq!(out_unsorted, out_sorted);

        // Error paths: mismatched content, missing assistant hint, extra assistant hint.
        let bad_content = vec![
            (String::new(), Vec::new()),
            ("wrong".to_owned(), vec![1]),
        ];
        assert!(
            super::append_assistant_checkpoint_hints(
                &prompt,
                &bounds,
                &ranges,
                &bad_content,
                &mut Vec::new()
            )
            .is_err()
        );
        let too_few = vec![("ans0".to_owned(), vec![1])];
        assert!(
            super::append_assistant_checkpoint_hints(
                &prompt,
                &bounds,
                &ranges,
                &too_few,
                &mut Vec::new()
            )
            .is_err()
        );
        let too_many = vec![
            (String::new(), Vec::new()),
            ("ans1!".to_owned(), vec![1]),
            ("extra".to_owned(), vec![1]),
        ];
        assert!(
            super::append_assistant_checkpoint_hints(
                &prompt,
                &bounds,
                &ranges,
                &too_many,
                &mut Vec::new()
            )
            .is_err()
        );

        // `all_prefix_marks_present` differential check vs `binary_search_by_key`.
        let prev_marks = vec![
            (10usize, Some(3usize)),
            (25, Some(7)),
            (40, None),
            (60, Some(15)),
        ];
        let cases: &[(&[usize], usize)] = &[
            (&[], 50),
            (&[10, 25, 40, 60], 60),
            (&[10, 10, 25, 25, 40, 80], 50),
            (&[10, 20, 40], 50),
            (&[10, 25, 70], 60),
            (&[5, 10], 50),
            (&[10, 25, 40], 0),
        ];
        for &(ends, cut) in cases {
            let expected = !ends
                .iter()
                .filter(|&&b| b < cut)
                .any(|&b| prev_marks.binary_search_by_key(&b, |(m, _)| *m).is_err());
            let actual = super::all_prefix_marks_present(ends, cut, &prev_marks);
            assert_eq!(actual, expected, "ends={ends:?} cut={cut}");
        }

        // Unsorted `message_end_bytes` and unsorted `prev_marks` exercise the fail-safe fallback
        // without panicking or returning stale merge results.
        let unsorted_prev_marks = vec![
            (40usize, None),
            (10, Some(3)),
            (60, Some(15)),
            (25, Some(7)),
        ];
        assert!(super::all_prefix_marks_present(
            &[40, 10, 80, 25],
            50,
            &prev_marks
        ));
        assert!(!super::all_prefix_marks_present(
            &[40, 20, 10],
            50,
            &prev_marks
        ));
        assert!(super::all_prefix_marks_present(
            &[10, 25, 40, 80],
            50,
            &unsorted_prev_marks
        ));
        assert!(!super::all_prefix_marks_present(
            &[25, 20, 10],
            50,
            &unsorted_prev_marks
        ));
    }

    #[test]
    fn encode_deepseek_tail_handles_adjacent_specials_and_image_placeholders() {
        use sha2::{Digest, Sha256};
        use tokenizers::{AddedToken, Tokenizer, models::wordlevel::WordLevel};

        let bos = SpecialToken::Bos.default_str();
        let user = SpecialToken::User.default_str();
        let assistant = SpecialToken::Assistant.default_str();
        let think_end = SpecialToken::ThinkingEnd.default_str();
        let image = super::IMAGE_SPECIAL_TOKEN;

        let model = WordLevel::builder()
            .vocab(
                [("[UNK]", 0), ("alpha", 1), ("beta", 2), ("gamma", 3)]
                    .into_iter()
                    .map(|(w, id)| (w.to_owned(), id))
                    .collect(),
            )
            .unk_token("[UNK]".to_owned())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::whitespace::Whitespace));
        tokenizer
            .add_special_tokens(
                [bos, user, assistant, think_end, image]
                    .map(|s| AddedToken::from(s, true)),
            )
            .unwrap();
        let tokenizer_bytes = tokenizer.to_string(false).unwrap().into_bytes();
        let tokenizer_path = std::env::temp_dir().join(format!(
            "flare-dsv41-adj-{}-{:?}.json",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&tokenizer_path, &tokenizer_bytes).unwrap();
        let settings: crate::frontend::FrontendSettings = serde_json::from_value(serde_json::json!({
            "tokenizer": {},
            "eos_token_ids": [],
            "prompt_encoder": i32::from(PromptEncoder::DeepseekV41),
            "image_placeholder_token_id": 8,
            "template_encoding": 0,
        }))
        .unwrap();
        let frontend = super::Frontend::load_with_settings(
            crate::frontend::FrontendAssets {
                tokenizer: crate::frontend::Asset {
                    path: tokenizer_path.clone(),
                    sha256: format!("{:x}", Sha256::digest(&tokenizer_bytes)),
                    range: None,
                },
                tokens: crate::frontend::TokenizerSettings::default(),
                chat_template: None,
            },
            super::Map::new(),
            &settings,
        )
        .unwrap();
        let _ = std::fs::remove_file(&tokenizer_path);

        // Reference uncompacted path (passes empty adjacent spans to `encode_ordinary_spans`).
        let reference_encode = |prompt: &str,
                                start_byte: usize,
                                ranges: &[std::ops::Range<usize>],
                                prefix_tok: usize,
                                prefix_imgs: usize|
         -> (Vec<u32>, Vec<(usize, usize)>, Vec<(usize, usize, usize, bool)>) {
            let added = frontend.tokenizer.get_added_vocabulary().get_vocab();
            let mut spans = Vec::with_capacity(ranges.len() + 1);
            let mut specials = Vec::with_capacity(ranges.len());
            let mut start = start_byte;
            let mut imgs = prefix_imgs;
            for r in ranges {
                spans.push(start..r.start);
                let sp = &prompt[r.clone()];
                let is_img = sp == image;
                let id = if is_img {
                    imgs += 1;
                    frontend.image_placeholder_token_id.unwrap()
                } else {
                    added[sp]
                };
                specials.push((id, r.start, r.end, is_img));
                start = r.end;
            }
            spans.push(start..prompt.len());
            let _ = imgs;
            let encoded = frontend.encode_ordinary_spans(prompt, &spans).unwrap();
            let mut ids = Vec::new();
            let mut offs = Vec::new();
            let mut cuts = Vec::new();
            let mut iter = encoded.into_iter();
            for (id, rs, re, is_img) in specials {
                let (pi, po) = iter.next().unwrap();
                ids.extend_from_slice(&pi);
                offs.extend_from_slice(&po);
                ids.push(id);
                offs.push((rs, re));
                cuts.push((rs, re, prefix_tok + ids.len(), is_img));
            }
            let (ti, to) = iter.next().unwrap();
            ids.extend_from_slice(&ti);
            offs.extend_from_slice(&to);
            (ids, offs, cuts)
        };

        // Case 1: Leading adjacent specials (`has_preceding == false`), back-to-back images,
        // middle ordinary text, and trailing adjacent specials (`has_tail == false`).
        let mut prompt1 = String::new();
        let mut ranges1 = Vec::new();
        let push_sp = |p: &mut String, rs: &mut Vec<std::ops::Range<usize>>, s: &str| {
            let a = p.len();
            p.push_str(s);
            rs.push(a..p.len());
        };
        push_sp(&mut prompt1, &mut ranges1, bos);
        push_sp(&mut prompt1, &mut ranges1, user);
        push_sp(&mut prompt1, &mut ranges1, image);
        push_sp(&mut prompt1, &mut ranges1, image);
        prompt1.push_str("alpha beta");
        push_sp(&mut prompt1, &mut ranges1, assistant);
        push_sp(&mut prompt1, &mut ranges1, think_end);

        let mut actual_cuts1 = Vec::new();
        let (actual_ids1, actual_offs1) = super::encode_deepseek_tail(
            &frontend,
            &prompt1,
            0,
            &ranges1,
            10,
            0,
            2,
            Some(&mut actual_cuts1),
        )
        .unwrap();
        let (exp_ids1, exp_offs1, exp_cuts1) = reference_encode(&prompt1, 0, &ranges1, 10, 0);
        assert_eq!(actual_ids1, exp_ids1);
        assert_eq!(actual_offs1, exp_offs1);
        assert_eq!(actual_cuts1, exp_cuts1);

        // Case 2: All-special prompt (zero ordinary spans at all; `has_preceding == false` and
        // `has_tail == false` everywhere).
        let mut prompt2 = String::new();
        let mut ranges2 = Vec::new();
        push_sp(&mut prompt2, &mut ranges2, bos);
        push_sp(&mut prompt2, &mut ranges2, image);
        push_sp(&mut prompt2, &mut ranges2, assistant);
        let mut actual_cuts2 = Vec::new();
        let (actual_ids2, actual_offs2) = super::encode_deepseek_tail(
            &frontend,
            &prompt2,
            0,
            &ranges2,
            0,
            0,
            1,
            Some(&mut actual_cuts2),
        )
        .unwrap();
        let (exp_ids2, exp_offs2, exp_cuts2) = reference_encode(&prompt2, 0, &ranges2, 0, 0);
        assert_eq!(actual_ids2, exp_ids2);
        assert_eq!(actual_offs2, exp_offs2);
        assert_eq!(actual_cuts2, exp_cuts2);

        // Case 3: Trailing non-empty ordinary tail (`has_tail == true`) with prefix offset.
        let mut prompt3 = prompt1.clone();
        prompt3.push_str("gamma");
        let start_byte = ranges1[2].start;
        let mut actual_cuts3 = Vec::new();
        let (actual_ids3, actual_offs3) = super::encode_deepseek_tail(
            &frontend,
            &prompt3,
            start_byte,
            &ranges1[2..],
            2,
            1,
            3,
            Some(&mut actual_cuts3),
        )
        .unwrap();
        let (exp_ids3, exp_offs3, exp_cuts3) =
            reference_encode(&prompt3, start_byte, &ranges1[2..], 2, 1);
        assert_eq!(actual_ids3, exp_ids3);
        assert_eq!(actual_offs3, exp_offs3);
        assert_eq!(actual_cuts3, exp_cuts3);

        // Image count mismatch still fails closed.
        assert!(
            super::encode_deepseek_tail(&frontend, &prompt1, 0, &ranges1, 0, 0, 1, None).is_err()
        );
    }

    #[test]
    fn promote_assistant_tool_arg_grounding_spans_covers_keys_values_nested_json_and_fake_dsml() {
        let grounding_all = "<｜ref｜>r<｜/ref｜><｜box｜>b<｜/box｜><｜point｜>p<｜/point｜><｜polygon｜>g<｜/polygon｜>";
        let fake_close = "</｜DSML｜ parameter></｜DSML｜parameter>";
        let tricky = format!(
            "prefix {fake_close} <｜<｜ref｜><｜/ref｜> <think> ｜DSML｜ <｜User｜> {grounding_all}"
        );
        for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
            let mut user_prompt = Prompt::new();
            user_prompt.push_plain(format!(
                "user {grounding_all} <｜DSML｜ parameter name=\"k\" string=\"true\"><｜ref｜>u<｜/ref｜></｜DSML｜ parameter>"
            ));
            let mut tool_prompt = Prompt::new();
            tool_prompt.push_plain(format!("tool {grounding_all}"));
            let conv = Conversation {
                messages: vec![
                    InputMessage::User {
                        content: user_prompt,
                        image_sources: Vec::new(),
                    },
                    InputMessage::Assistant {
                        content: "<｜box｜>1,2<｜/box｜>".to_owned(),
                        reasoning_content: Some("<｜point｜>0,0<｜/point｜>".to_owned()),
                        tool_calls: Some(vec![
                            ToolCall {
                                id: "c1".to_owned(),
                                name: "annotate_<｜ref｜>".to_owned(),
                                arguments: serde_json::to_string(&json!({
                                    "<｜ref｜>key<｜/ref｜>": tricky,
                                    "nested": {
                                        "poly": ["<｜polygon｜>1,2<｜/polygon｜>"],
                                        "pt": "<｜point｜>3,4<｜/point｜>"
                                    },
                                    "plain": "<｜not_a_grounding_token｜>"
                                }))
                                .unwrap(),
                            },
                            ToolCall {
                                id: "c2".to_owned(),
                                name: "ping".to_owned(),
                                arguments: "{}".to_owned(),
                            },
                        ]),
                        prefix: false,
                    },
                    InputMessage::Tool {
                        content: tool_prompt,
                        image_sources: Vec::new(),
                        tool_call_id: Some("c1".to_owned()),
                    },
                ],
                thinking_mode: true,
                tools: vec![ToolDefinition {
                    name: "annotate".to_owned(),
                    description: Some("Annotate".to_owned()),
                    parameters: json!({"type": "object", "properties": {}}),
                    defer_loading: false,
                    strict: None,
                }],
                tool_choice: ToolChoice::Auto,
                reasoning_effort: Some(ReasoningEffort::High),
                response_format: ResponseFormat::Text,
            };

            let (mut rendered, _) = official(encoder, &conv, None).unwrap();
            let before_prompt = rendered.prompt.clone();
            super::promote_assistant_tool_arg_grounding_spans(encoder, &conv, &mut rendered);
            assert_eq!(rendered.prompt, before_prompt, "{encoder:?}");

            // Ranges must remain strictly sorted and non-overlapping.
            for pair in rendered.special_ranges.windows(2) {
                assert!(
                    pair[0].end <= pair[1].start,
                    "{encoder:?}: overlapping or unsorted ranges {pair:?}"
                );
            }

            let special_texts: Vec<&str> = rendered
                .special_ranges
                .iter()
                .map(|r| &rendered.prompt[r.clone()])
                .collect();
            let count = |tok: &str| special_texts.iter().filter(|&&t| t == tok).count();
            // `<｜ref｜>` / `<｜/ref｜>`: 1 in key, 2 in `tricky` (including `<｜<｜ref｜><｜/ref｜>`),
            // 0 from tool name `annotate_<｜ref｜>`, 0 from user/tool messages => 3 each.
            assert_eq!(count("<｜ref｜>"), 3, "{encoder:?}");
            assert_eq!(count("<｜/ref｜>"), 3, "{encoder:?}");
            // `<｜box｜>` / `<｜/box｜>`: 1 in assistant content + 1 in `tricky` => 2 each.
            assert_eq!(count("<｜box｜>"), 2, "{encoder:?}");
            assert_eq!(count("<｜/box｜>"), 2, "{encoder:?}");
            // `<｜point｜>` / `<｜/point｜>`: 1 in reasoning + 1 in `tricky` + 1 in nested JSON => 3 each.
            assert_eq!(count("<｜point｜>"), 3, "{encoder:?}");
            assert_eq!(count("<｜/point｜>"), 3, "{encoder:?}");
            // `<｜polygon｜>` / `<｜/polygon｜>`: 1 in `tricky` + 1 in nested JSON => 2 each.
            assert_eq!(count("<｜polygon｜>"), 2, "{encoder:?}");
            assert_eq!(count("<｜/polygon｜>"), 2, "{encoder:?}");
            // Non-grounding tokens inside `tricky` (`<think>`, `<｜User｜>`, literal `｜DSML｜`)
            // must not be promoted.
            assert_eq!(count("<｜not_a_grounding_token｜>"), 0, "{encoder:?}");
            assert_eq!(
                count(SpecialToken::User.default_str()),
                2,
                "{encoder:?}: only the template user + tool turn boundaries"
            );
            assert_eq!(
                count(SpecialToken::ThinkingStart.default_str()),
                4,
                "{encoder:?}: 2 in ## Tools instructions + 1 in assistant turn + 1 in generation header"
            );
        }
    }

    #[test]
    fn promote_assistant_tool_arg_grounding_spans_skips_non_grounding_prompts() {
        let conv = Conversation {
            messages: vec![
                InputMessage::User {
                    content: Prompt::plain("<｜ref｜>user<｜/ref｜>"),
                    image_sources: Vec::new(),
                },
                InputMessage::Assistant {
                    content: "ok".to_owned(),
                    reasoning_content: None,
                    tool_calls: Some(vec![ToolCall {
                        id: "c1".to_owned(),
                        name: "lookup".to_owned(),
                        arguments: r#"{"query":"<｜unknown｜>"}"#.to_owned(),
                    }]),
                    prefix: false,
                },
            ],
            thinking_mode: false,
            tools: Vec::new(),
            tool_choice: ToolChoice::Auto,
            reasoning_effort: Some(ReasoningEffort::High),
            response_format: ResponseFormat::Text,
        };
        let (mut rendered, _) = official(PromptEncoder::DeepseekV41, &conv, None).unwrap();
        let before_ranges = rendered.special_ranges.clone();
        super::promote_assistant_tool_arg_grounding_spans(
            PromptEncoder::DeepseekV41,
            &conv,
            &mut rendered,
        );
        assert_eq!(rendered.special_ranges, before_ranges);
    }
}
