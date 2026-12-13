/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Official DeepSeek conversation encoding with normalized message positions.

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

fn tool_arguments(value: &Json) -> Result<String> {
    let parsed = if let Some(text) = value.as_str() {
        serde_json::from_str::<Json>(text)
            .map_err(|_| invalid("tool arguments must contain a JSON object"))?
    } else {
        value.clone()
    };
    if !parsed.is_object() {
        return Err(invalid("tool arguments must contain a JSON object"));
    }
    serde_json::to_string(&parsed).map_err(|e| invalid(e.to_string()))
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
    let mut options = {
        let mut merged = frontend.defaults.clone();
        if options.contains_key("enable_thinking") && !options.contains_key("thinking_mode") {
            merged.remove("thinking_mode");
        }
        if options.contains_key("thinking_mode") {
            merged.remove("enable_thinking");
        }
        merged.extend(options.clone());
        merged
    };
    for key in options.keys() {
        if !matches!(
            key.as_str(),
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
        ) {
            return Err(invalid(format!(
                "unsupported DeepSeek prompt option: {key}"
            )));
        }
    }
    if !options.contains_key("thinking_mode") && !options.contains_key("enable_thinking") {
        options.insert("thinking_mode".into(), "thinking".into());
    }
    if let Some(value) = options.get("continue_final_message") {
        if !matches!(value, Json::Null | Json::Bool(false)) && value.as_str() != Some("") {
            return Err(invalid(
                "DeepSeek prompt encoding does not support continue_final_message",
            ));
        }
    }
    if options.get("add_generation_prompt") != Some(&Json::Bool(true)) {
        return Err(invalid(
            "DeepSeek prompt encoding requires add_generation_prompt=true",
        ));
    }
    if options.contains_key("drop_thinking") {
        return Err(invalid(
            "DeepSeek prompt encoding does not support drop_thinking",
        ));
    }
    if options.get("documents").is_some_and(|v| !v.is_null()) {
        return Err(invalid(
            "DeepSeek prompt encoding does not support documents",
        ));
    }
    let thinking_mode = match options.get("thinking_mode").filter(|v| !v.is_null()) {
        Some(Json::String(value)) if value == "thinking" => true,
        Some(Json::String(value)) if value == "chat" => false,
        Some(_) => return Err(invalid("thinking_mode must be thinking or chat")),
        None => match options.get("enable_thinking").filter(|v| !v.is_null()) {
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
        match options.get("reasoning_effort").filter(|v| !v.is_null()) {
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
    let tool_choice = match options
        .get("tool_choice")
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
    if let Some(value) = options.get("tools").filter(|v| !v.is_null()) {
        for tool in value
            .as_array()
            .ok_or_else(|| invalid("tools must be an array"))?
        {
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
    let response_format = match options.get("response_format").filter(|v| !v.is_null()) {
        None => ResponseFormat::Text,
        Some(value) if value == "text" || value["type"] == "text" => ResponseFormat::Text,
        Some(value) if value == "json_object" || value["type"] == "json_object" => {
            ResponseFormat::JsonObject
        }
        _ => return Err(invalid("unsupported DeepSeek response_format")),
    };
    let mut converted = Vec::new();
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
                assistant_hints.push((
                    prompt.as_str().to_owned(),
                    prompt.checkpoint_hints().to_vec(),
                ));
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
    // Both `DeepseekV4Encoding::new()` and `DeepseekV41Encoding::new()` use
    // `DefaultSpecialTokens`. Returning the matching BOS spelling here keeps
    // `strip_leading_bos_boundary` tied to the configured token table if custom
    // special tokens are ever wired into `official()`.
    let bos = DEFAULT_SPECIAL_TOKENS.token(SpecialToken::Bos);
    let rendered = match encoder {
        PromptEncoder::DeepseekV4 => DeepseekV4Encoding::new().render_conversation(conversation),
        PromptEncoder::DeepseekV41 => {
            let mut encoder = DeepseekV41Encoding::new();
            if let Some(score) = reasoning_effort_score {
                encoder = encoder
                    .with_reasoning_effort_score(score)
                    .map_err(|error| invalid(error.to_string()))?;
            }
            encoder.render_conversation(conversation)
        }
        PromptEncoder::Jinja | PromptEncoder::TmlV0 => unreachable!(),
    };
    Ok((rendered, bos))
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
    let mut special_ids: Vec<(u32, usize, usize, bool)> = Vec::with_capacity(special_ranges.len());
    let mut ordinary_spans: Vec<std::ops::Range<usize>> =
        Vec::with_capacity(special_ranges.len() + 1);
    let mut start = start_byte;
    let mut image_count = prefix_images;

    for range in special_ranges {
        ordinary_spans.push(start..range.start);
        let special = &prompt[range.clone()];
        let is_image = special == IMAGE_SPECIAL_TOKEN;
        let id = if is_image {
            image_count += 1;
            frontend.image_placeholder_token_id.ok_or_else(|| {
                invalid("image inputs require a prepared image placeholder token ID")
            })?
        } else {
            added_vocab
                .get(special)
                .copied()
                .ok_or_else(|| invalid(format!("missing DeepSeek special token: {special}")))?
        };
        special_ids.push((id, range.start, range.end, is_image));
        start = range.end;
    }
    ordinary_spans.push(start..prompt.len());

    if image_count != expected_images {
        return Err(invalid(
            "image placeholder count does not match image sources",
        ));
    }

    let encoded_spans = frontend.encode_ordinary_spans(prompt, &ordinary_spans)?;
    if encoded_spans.len() != ordinary_spans.len() {
        return Err(invalid(
            "encoded ordinary span count does not match input spans",
        ));
    }
    let total_tokens: usize = special_ids.len()
        + encoded_spans
            .iter()
            .map(|(ids, _)| ids.len())
            .sum::<usize>();
    let mut token_ids = Vec::with_capacity(total_tokens);
    let mut offsets = Vec::with_capacity(total_tokens);

    let mut span_iter = encoded_spans.into_iter();
    for (id, r_start, r_end, is_image) in special_ids {
        let (part_ids, part_offsets) = span_iter
            .next()
            .ok_or_else(|| invalid("missing encoded ordinary span before special token"))?;
        token_ids.extend_from_slice(&part_ids);
        offsets.extend_from_slice(&part_offsets);
        token_ids.push(id);
        offsets.push((r_start, r_end));
        if let Some(cuts) = special_cuts.as_deref_mut() {
            cuts.push((r_start, r_end, prefix_token_offset + token_ids.len(), is_image));
        }
    }
    if let Some((tail_ids, tail_offsets)) = span_iter.next() {
        token_ids.extend_from_slice(&tail_ids);
        offsets.extend_from_slice(&tail_offsets);
    }

    Ok((token_ids, offsets))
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
    let (rendered, bos) = official(
        frontend.prompt_encoder,
        &conversation,
        reasoning_effort_score,
    )?;
    let image_sources = rendered
        .image_sources
        .into_iter()
        .map(|source| match source {
            ImageSource::DataUrl { data_url, .. } => Ok(data_url),
            _ => Err(invalid("image input requires a data URL")),
        })
        .collect::<Result<Vec<_>>>()?;
    let mut checkpoint_hints = rendered.checkpoint_hints.clone();
    if assistant_hints.iter().any(|(_, hints)| !hints.is_empty()) {
        let assistant = SpecialToken::Assistant.default_str();
        let thinking_end = SpecialToken::ThinkingEnd.default_str();
        let mut messages = assistant_hints.iter();
        for bounds in rendered.message_boundaries.windows(2) {
            let ranges = rendered
                .special_ranges
                .iter()
                .filter(|r| r.start >= bounds[0] && r.end <= bounds[1]);
            let Some(marker) = ranges
                .clone()
                .find(|r| &rendered.prompt[(*r).clone()] == assistant)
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
                .find(|r| &rendered.prompt[(*r).clone()] == thinking_end)
                .ok_or_else(|| invalid("rendered assistant message lacks a thinking delimiter"))?
                .end;
            if rendered.prompt.get(end..end + content.len()) != Some(content.as_str()) {
                return Err(invalid(
                    "rendered assistant content does not match checkpoint hints",
                ));
            }
            checkpoint_hints.extend(hints.iter().map(|&offset| end + offset));
        }
        if messages.next().is_some() {
            return Err(invalid("rendered assistant message is missing"));
        }
    }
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
        let lcp = super::prefix::longest_common_prefix(
            rendered.prompt.as_bytes(),
            prev_text.as_bytes(),
        );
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
            && !message_end_bytes
                .iter()
                .filter(|&&b| b < cut_byte)
                .any(|&b| prev_marks.binary_search_by_key(&b, |(m, _)| *m).is_err())
        {
            let mut special_cuts = if build_prefix {
                prev_cuts[..matched].to_vec()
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
                    let mut mark_ends: Vec<(usize, Option<usize>)> = prev_marks
                        .iter()
                        .copied()
                        .filter(|&(b, _)| b < cut_byte)
                        .collect();
                    if message_end_bytes.contains(&cut_byte) {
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
    let mut special_cuts = Vec::new();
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
        let mark_ends = super::prefix::record_mark_ends(
            message_end_bytes,
            &offsets,
            rendered.prompt.len(),
        );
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
    use super::strip_leading_bos_boundary;
    use deepseek_recipe_core::special_tokens::SpecialToken;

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
}
