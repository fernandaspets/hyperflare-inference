/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::{Decoded, Protocol};
use crate::{
    Result,
    server::{inference::*, observation::ObservationOptions},
};
use serde::Deserialize;
use serde_json::{Value, json};

fn field<'a>(v: &'a Value, key: &str) -> Result<&'a str> {
    v.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{key} must be a string").into())
}
/// Destructive field extraction helpers: `decode` and `options` move owned fields out of
/// `mut body: Value` once via `Map::remove`. Callers must read each taken key at most once,
/// as subsequent lookups on `v` will observe `None` / `Value::Null`.
fn take_value(v: &mut Value, key: &str) -> Value {
    v.as_object_mut()
        .and_then(|o| o.remove(key))
        .unwrap_or(Value::Null)
}
fn take_field(v: &mut Value, key: &str) -> Result<String> {
    match v.as_object_mut().and_then(|o| o.remove(key)) {
        Some(Value::String(s)) => Ok(s),
        _ => Err(format!("{key} must be a string").into()),
    }
}
fn take_array(v: &mut Value, key: &str) -> Result<Vec<Value>> {
    match v.as_object_mut().and_then(|o| o.remove(key)) {
        Some(Value::Array(items)) => Ok(items),
        _ => Err(format!("{key} must be an array").into()),
    }
}
fn take_optional_id(v: &mut Value, key: &str) -> Result<Option<String>> {
    match v.as_object_mut().and_then(|o| o.remove(key)) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s)),
        Some(_) => Err(format!("{key} must be a string").into()),
    }
}
fn take_optional_str(v: &mut Value, key: &str) -> Option<String> {
    if matches!(v.get(key), Some(Value::String(_))) {
        match v.as_object_mut().and_then(|o| o.remove(key)) {
            Some(Value::String(s)) => Some(s),
            _ => None,
        }
    } else {
        None
    }
}
fn parse_role(value: Option<&Value>) -> Option<Role> {
    match value.and_then(Value::as_str)? {
        "system" => Some(Role::System),
        "developer" => Some(Role::Developer),
        "user" => Some(Role::User),
        "assistant" => Some(Role::Assistant),
        "tool" => Some(Role::Tool),
        _ => None,
    }
}
fn parse_u32_tokens(items: &[Value]) -> Option<Vec<u32>> {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let id = item.as_u64().and_then(|n| u32::try_from(n).ok())?;
        out.push(id);
    }
    Some(out)
}
fn optional_id(v: &Value, key: &str) -> Result<Option<String>> {
    v.get(key)
        .filter(|v| !v.is_null())
        .map(|_| field(v, key).map(str::to_owned))
        .transpose()
}
fn flag(v: &Value, key: &str, default: bool) -> Result<bool> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(v)) => Ok(*v),
        _ => Err(format!("{key} must be boolean").into()),
    }
}
fn present(v: &Value, key: &str) -> bool {
    v.get(key).is_some_and(|v| !v.is_null())
}
fn reject(v: &Value, keys: &[&str]) -> Result<()> {
    for key in keys {
        if present(v, key) && v[key] != false {
            return Err(unsupported(format!("{key} is not supported")));
        }
    }
    Ok(())
}
fn core_parameter_map(value: &Value) -> Result<crate::model::CoreParameters> {
    let object = value
        .as_object()
        .ok_or("core_parameters must be a JSON object")?;
    let mut result = crate::model::CoreParameters::new();
    for (name, value) in object {
        if name.is_empty() {
            return Err("core_parameters names must be nonempty".into());
        }
        let number = value
            .as_number()
            .ok_or_else(|| format!("core_parameters.{name} must be a finite FP32 number"))?;
        let wide = number
            .as_f64()
            .filter(|value| value.is_finite() && value.abs() <= f32::MAX as f64)
            .ok_or_else(|| format!("core_parameters.{name} must be a finite FP32 number"))?;
        let narrowed = wide as f32;
        if !narrowed.is_finite() || (wide != 0. && narrowed == 0.) {
            return Err(format!("core_parameters.{name} is outside the finite FP32 range").into());
        }
        result.insert(
            name.clone(),
            crate::model::contract::canonical_core_parameter(narrowed),
        );
    }
    Ok(result)
}
fn take_strings(v: Option<Value>) -> Result<Vec<String>> {
    match v {
        None | Some(Value::Null) => Ok(vec![]),
        Some(Value::String(s)) => Ok(vec![s]),
        Some(Value::Array(a)) => a
            .into_iter()
            .map(|v| match v {
                Value::String(s) => Ok(s),
                _ => Err("stop strings must be strings".into()),
            })
            .collect(),
        _ => Err("stops must be a string or an array of strings".into()),
    }
}
fn take_arguments(v: Value) -> Result<(Value, Option<String>)> {
    let (value, source) = match v {
        Value::String(text) => {
            let parsed: Value = serde_json::from_str(&text)
                .map_err(|e| format!("invalid tool arguments JSON: {e}"))?;
            (parsed, Some(text))
        }
        other => (other, None),
    };
    if !value.is_object() {
        return Err("tool arguments must be a JSON object".into());
    }
    Ok((value, source))
}
fn qualified(name: String, namespace: Option<&str>) -> String {
    match namespace {
        Some(ns) => format!("{ns}__{name}"),
        None => name,
    }
}
fn take_plain_part(mut part: Value, protocol: Protocol) -> Result<Part> {
    match field(&part, "type")? {
        "text" | "input_text" | "output_text" => Ok(Part::Text(take_field(&mut part, "text")?)),
        "image_url" => {
            let mut image_url = take_value(&mut part, "image_url");
            Ok(Part::Image(take_field(&mut image_url, "url")?))
        }
        "input_image" => Ok(Part::Image(take_field(&mut part, "image_url")?)),
        "image" if protocol == Protocol::Messages => {
            let source = &part["source"];
            if field(source, "type")? != "base64" {
                return Err(unsupported("images require base64 PNG, JPEG, WebP, or GIF"));
            }
            let media = field(source, "media_type")?;
            if !["image/png", "image/jpeg", "image/webp", "image/gif"].contains(&media) {
                return Err(unsupported("images require PNG, JPEG, WebP, or GIF"));
            }
            Ok(Part::Image(format!(
                "data:{media};base64,{}",
                field(source, "data")?
            )))
        }
        kind => Err(unsupported(if protocol == Protocol::Chat {
            "Unexpected item type in content.".into()
        } else {
            format!("unsupported content type {kind}")
        })),
    }
}
fn take_plain_parts(value: Value, protocol: Protocol) -> Result<Vec<Part>> {
    match value {
        Value::Null => Ok(vec![]),
        Value::String(text) => Ok(vec![Part::Text(text)]),
        Value::Array(items) => items
            .into_iter()
            .map(|part| take_plain_part(part, protocol))
            .collect(),
        _ => Err(if protocol == Protocol::Chat {
            "Unexpected content type."
        } else {
            "content must be text or an array"
        }
        .into()),
    }
}
/// Reads tool-message `tool_error` parts, tml-renderers' OpenAI form of a
/// failed result, as the text of a failed result without cloning non-error content.
fn take_tool_parts(content: Value) -> Result<(Vec<Part>, bool)> {
    let Value::Array(items) = content else {
        return Ok((take_plain_parts(content, Protocol::Chat)?, false));
    };
    if !items.iter().any(|part| part["type"] == "tool_error") {
        return Ok((
            items
                .into_iter()
                .map(|part| take_plain_part(part, Protocol::Chat))
                .collect::<Result<Vec<_>>>()?,
            false,
        ));
    }
    if items.iter().any(|part| part["type"] == "text") {
        return Err("tool message content cannot mix text and tool_error parts".into());
    }
    let parts = items
        .into_iter()
        .map(|mut part| {
            if part["type"] == "tool_error" {
                Ok(Part::Text(take_field(&mut part, "text")?))
            } else {
                take_plain_part(part, Protocol::Chat)
            }
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((parts, true))
}
fn take_thinking(text: String, signature: Option<&str>) -> Result<Part> {
    if let Some(signature) = signature.filter(|s| s.starts_with("flare-thinking-v1:")) {
        if signature != super::encode::thinking_signature(&text) {
            return Err("thinking marker does not match text".into());
        }
    }
    Ok(Part::Reasoning(text))
}
fn chat_messages(body: &mut Value) -> Result<Vec<Message>> {
    let raw_messages = take_array(body, "messages")?;
    let mut messages = Vec::with_capacity(raw_messages.len());
    for mut v in raw_messages {
        let role = parse_role(v.get("role")).ok_or("unsupported message role")?;
        let mut parts = vec![];
        let reasoning_key = if role == Role::Assistant {
            ["reasoning_content", "thinking", "reasoning"]
                .into_iter()
                .find(|key| present(&v, key))
        } else if present(&v, "reasoning_content") {
            Some("reasoning_content")
        } else {
            None
        };
        if let Some(key) = reasoning_key {
            let text = match v.as_object_mut().and_then(|o| o.remove(key)) {
                Some(Value::String(s)) => s,
                _ => return Err(format!("{key} must be text").into()),
            };
            parts.push(Part::Reasoning(text));
        }
        if role == Role::Tool {
            // Preserve pre-move field validation order (`id` -> `name` -> `content` -> `is_error`).
            let id = take_optional_id(&mut v, "tool_call_id")?;
            let name = take_optional_id(&mut v, "name")?;
            let (content, failed) = take_tool_parts(take_value(&mut v, "content"))?;
            let is_error = flag(&v, "is_error", false)? || failed;
            parts.push(Part::ToolResult {
                id,
                name,
                content,
                is_error,
            });
        } else {
            let content_val = take_value(&mut v, "content");
            parts.extend(take_plain_parts(content_val, Protocol::Chat)?);
            if present(&v, "tool_calls") {
                for mut call in take_array(&mut v, "tool_calls")? {
                    let id = take_optional_id(&mut call, "id")?;
                    let mut func = take_value(&mut call, "function");
                    let name = take_field(&mut func, "name")?;
                    let (arguments, arguments_source) =
                        take_arguments(take_value(&mut func, "arguments"))?;
                    parts.push(Part::ToolCall {
                        id,
                        name,
                        arguments,
                        arguments_source,
                    });
                }
            }
        }
        messages.push(Message {
            role,
            parts,
            phase: take_optional_str(&mut v, "phase"),
        });
    }
    Ok(messages)
}
fn anthropic_messages(body: &mut Value, hints: &mut Vec<(usize, usize)>) -> Result<Vec<Message>> {
    let mut messages = vec![];
    if present(body, "system") {
        let system = take_value(body, "system");
        messages.push(Message {
            role: Role::System,
            parts: take_plain_parts(system, Protocol::Messages)?,
            phase: None,
        });
    }
    let raw_messages = take_array(body, "messages")?;
    messages.reserve(raw_messages.len());
    for mut v in raw_messages {
        let role = match field(&v, "role")? {
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "system" => Role::System,
            _ => return Err("Messages roles must be user, assistant, or system".into()),
        };
        let mut parts = vec![];
        let content_val = take_value(&mut v, "content");
        if let Value::Array(blocks) = content_val {
            parts.reserve(blocks.len());
            for mut block in blocks {
                let record_hint = role == Role::User
                    && hints.len() < 4
                    && present(&block, "cache_control")
                    && matches!(
                        block.get("type").and_then(Value::as_str),
                        Some("text" | "image" | "tool_result")
                    );
                let part = match field(&block, "type")? {
                    "thinking" => {
                        let sig = take_optional_str(&mut block, "signature");
                        let text = take_field(&mut block, "thinking")?;
                        take_thinking(text, sig.as_deref())?
                    }
                    "tool_use" => {
                        let id = take_field(&mut block, "id")?;
                        let name = take_field(&mut block, "name")?;
                        let (arguments, arguments_source) =
                            take_arguments(take_value(&mut block, "input"))?;
                        Part::ToolCall {
                            id: Some(id),
                            name,
                            arguments,
                            arguments_source,
                        }
                    }
                    "tool_result" => {
                        // Preserve `tool_use_id` -> `content` -> `is_error` validation order.
                        let id = take_field(&mut block, "tool_use_id")?;
                        let content =
                            take_plain_parts(take_value(&mut block, "content"), Protocol::Messages)?;
                        let is_error = flag(&block, "is_error", false)?;
                        Part::ToolResult {
                            id: Some(id),
                            name: None,
                            content,
                            is_error,
                        }
                    }
                    _ => take_plain_part(block, Protocol::Messages)?,
                };
                parts.push(part);
                if record_hint {
                    hints.push((messages.len(), parts.len()));
                }
            }
        } else {
            parts = take_plain_parts(content_val, Protocol::Messages)?;
        }
        if role == Role::System {
            if parts.iter().any(|part| !matches!(part, Part::Text(_))) {
                return Err("system messages require text content".into());
            }
            parts.retain(|part| matches!(part, Part::Text(text) if !text.is_empty()));
            if parts.is_empty() {
                continue;
            }
        }
        messages.push(Message {
            role,
            parts,
            phase: None,
        });
    }
    Ok(messages)
}
fn responses_messages(
    body: &mut Value,
    allow_empty_input: bool,
) -> Result<(Option<String>, Vec<Message>)> {
    let instructions = if present(body, "instructions") {
        Some(take_field(body, "instructions")?)
    } else {
        None
    };
    let mut messages: Vec<Message> = vec![];
    let items = match body.as_object_mut().and_then(|o| o.remove("input")) {
        Some(Value::String(text)) => {
            messages.push(Message {
                role: Role::User,
                parts: vec![Part::Text(text)],
                phase: None,
            });
            return Ok((instructions, messages));
        }
        None | Some(Value::Null) if allow_empty_input => vec![],
        Some(Value::Array(items)) => items,
        _ => return Err("input must be an array".into()),
    };
    messages.reserve(items.len());
    for mut item in items {
        let kind = item
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("message");
        let (role, parts) = match kind {
            "message" => (
                parse_role(item.get("role")).ok_or("invalid input role")?,
                take_plain_parts(take_value(&mut item, "content"), Protocol::Responses)?,
            ),
            "function_call" => {
                let id = take_field(&mut item, "call_id")?;
                let namespace = take_optional_str(&mut item, "namespace");
                let name = qualified(take_field(&mut item, "name")?, namespace.as_deref());
                let (arguments, arguments_source) =
                    take_arguments(take_value(&mut item, "arguments"))?;
                (
                    Role::Assistant,
                    vec![Part::ToolCall {
                        id: Some(id),
                        name,
                        arguments,
                        arguments_source,
                    }],
                )
            }
            "custom_tool_call" => {
                let id = take_field(&mut item, "call_id")?;
                let namespace = take_optional_str(&mut item, "namespace");
                let name = qualified(take_field(&mut item, "name")?, namespace.as_deref());
                let input = take_field(&mut item, "input")?;
                (
                    Role::Assistant,
                    vec![Part::ToolCall {
                        id: Some(id),
                        name,
                        arguments: json!({"input": input}),
                        arguments_source: None,
                    }],
                )
            }
            "function_call_output" | "custom_tool_call_output" => {
                // Preserve `call_id` -> `output` -> `is_error` validation order.
                let id = take_field(&mut item, "call_id")?;
                let content =
                    take_plain_parts(take_value(&mut item, "output"), Protocol::Responses)?;
                let is_error = flag(&item, "is_error", false)?;
                (
                    Role::Tool,
                    vec![Part::ToolResult {
                        id: Some(id),
                        name: None,
                        content,
                        is_error,
                    }],
                )
            }
            "agent_message" => {
                if present(&item, "author") {
                    field(&item, "author")?;
                }
                if present(&item, "recipient") {
                    field(&item, "recipient")?;
                }
                let has_encrypted = present(&item, "encrypted_content")
                    || item
                        .get("content")
                        .and_then(Value::as_array)
                        .is_some_and(|parts| {
                            parts.iter().any(|part| {
                                part.get("type").and_then(Value::as_str)
                                    == Some("encrypted_content")
                                    || present(part, "encrypted_content")
                            })
                        });
                if has_encrypted {
                    return Err(unsupported(
                        "encrypted agent_message content cannot be rendered",
                    ));
                }
                (
                    Role::User,
                    take_plain_parts(take_value(&mut item, "content"), Protocol::Responses)?,
                )
            }
            "reasoning" => {
                let use_content = item
                    .get("content")
                    .and_then(Value::as_array)
                    .is_some_and(|v| !v.is_empty());
                let source = if use_content {
                    match item.as_object_mut().and_then(|o| o.remove("content")) {
                        Some(Value::Array(v)) => Some(v),
                        _ => None,
                    }
                } else {
                    match item.as_object_mut().and_then(|o| o.remove("summary")) {
                        Some(Value::Array(v)) => Some(v),
                        _ => None,
                    }
                };
                let mut parts = vec![];
                if let Some(source) = source {
                    for mut part in source {
                        let text = take_field(&mut part, "text")?;
                        if !text.is_empty() {
                            parts.push(Part::Reasoning(text));
                        }
                    }
                }
                if parts.is_empty() && present(&item, "encrypted_content") {
                    return Err(unsupported(
                        "encrypted-only reasoning history cannot be rendered",
                    ));
                }
                (Role::Assistant, parts)
            }
            _ => {
                return Err(unsupported(format!(
                    "unsupported Responses input item {kind}"
                )));
            }
        };
        // Reasoning and tool calls belong to the same assistant turn as its text.
        if role == Role::Assistant && messages.last().is_some_and(|m| m.role == Role::Assistant) {
            messages.last_mut().unwrap().parts.extend(parts);
        } else {
            messages.push(Message {
                role,
                parts,
                phase: take_optional_str(&mut item, "phase"),
            });
        }
    }
    Ok((instructions, messages))
}
fn take_tool(mut v: Value, protocol: Protocol, namespace: Option<&str>) -> Result<Tool> {
    if protocol == Protocol::Messages && present(&v, "type") && v["type"] != "custom" {
        return Err(unsupported(
            "only client tools are supported; hosted tool types cannot execute locally",
        ));
    }
    let custom = protocol == Protocol::Responses && v["type"] == "custom";
    let is_function = v["type"] == "function";
    let strict = flag(
        if protocol == Protocol::Chat {
            &v["function"]
        } else {
            &v
        },
        "strict",
        false,
    )?;
    if strict && (custom || protocol == Protocol::Messages) {
        return Err(unsupported(
            "strict tool schemas are supported only on Chat Completions and Responses function tools",
        ));
    }
    let grammar = if custom && present(&v, "format") && v["format"]["type"] != "text" {
        if v["format"]["type"] != "grammar"
            || !["lark", "regex"].contains(&field(&v["format"], "syntax")?)
        {
            return Err(unsupported(
                "custom tool format must be text, Lark, or regex",
            ));
        }
        let mut fmt = take_value(&mut v, "format");
        Some(ToolGrammar {
            syntax: take_field(&mut fmt, "syntax")?,
            source: take_field(&mut fmt, "definition")?,
        })
    } else {
        None
    };
    if protocol != Protocol::Messages && !custom && !is_function {
        return Err(unsupported(
            "only client function and text custom tools are supported",
        ));
    }
    let mut definition = if protocol == Protocol::Chat {
        take_value(&mut v, "function")
    } else {
        v
    };
    let param_key = if protocol == Protocol::Messages {
        "input_schema"
    } else {
        "parameters"
    };
    let name = take_field(&mut definition, "name")?;
    let description = take_optional_str(&mut definition, "description").unwrap_or_default();
    let declared = definition
        .as_object_mut()
        .and_then(|o| o.remove(param_key))
        .filter(|v| !v.is_null());
    let declared_parameters = custom || declared.is_some();
    let parameters = if custom {
        json!({"type":"object","properties":{"input":{"type":"string"}},"required":["input"]})
    } else {
        declared.unwrap_or_else(|| json!({"type":"object","properties":{}}))
    };
    Ok(Tool {
        name,
        namespace: namespace.map(str::to_owned),
        namespace_description: None,
        description,
        parameters,
        raw_parameters: None,
        declared_parameters,
        strict,
        custom,
        grammar,
    })
}
fn thinking_budget(value: &Value) -> Result<u32> {
    let budget = value
        .as_u64()
        .and_then(|value| u32::try_from(value).ok())
        .ok_or("thinking_token_budget must be a positive 32-bit integer")?;
    if budget == 0 {
        return Err("thinking_token_budget must be positive; disable thinking with enable_thinking=false or reasoning effort none".into());
    }
    Ok(budget)
}

fn responses_text_format(body: &Value) -> Result<Option<(Option<Constraint>, Value)>> {
    if !present(body, "text") {
        return Ok(None);
    }
    let text = &body["text"];
    if !text.is_object() {
        return Err("text must be a JSON object".into());
    }
    if !present(text, "format") {
        return Ok(None);
    }
    let format = &text["format"];
    if !format.is_object() {
        return Err("text.format must be a JSON object".into());
    }
    match field(format, "type")? {
        "text" => Ok(Some((None, json!({"type": "text"})))),
        "json_object" => Ok(Some((
            Some(Constraint::JsonObject),
            json!({"type": "json_object"}),
        ))),
        "json_schema" => {
            let schema = format
                .get("schema")
                .filter(|schema| schema.is_object() || schema.is_boolean())
                .ok_or("text.format.schema must be a JSON object or boolean")?;
            let mut echoed = json!({"type": "json_schema", "schema": schema});
            if let Some(name) = optional_id(format, "name")? {
                echoed["name"] = json!(name);
            }
            if let Some(description) = optional_id(format, "description")? {
                echoed["description"] = json!(description);
            }
            if present(format, "strict") {
                echoed["strict"] = json!(flag(format, "strict", false)?);
            }
            Ok(Some((Some(Constraint::Json(schema.clone())), echoed)))
        }
        _ => Err(unsupported("unsupported output format")),
    }
}

fn options(body: &mut Value, protocol: Protocol) -> Result<(Options, Option<Value>)> {
    let mut options = Options::default();
    // Deserialize directly from `&Value` so `IgnoredAny` skips large fields such as
    // `messages`, `tools`, `input`, and `prompt` in O(1) without cloning the request DOM.
    options.sampling = Sampling::deserialize(&*body)
        .map_err(|e| format!("invalid sampling options: {e}"))?;
    if let Some(budget) = body.get("thinking_token_budget").filter(|v| !v.is_null()) {
        if protocol == Protocol::Completions {
            return Err("thinking_token_budget is not supported by raw Completions".into());
        }
        options.thinking_budget = Some(ThinkingBudget::Required(u64::from(thinking_budget(
            budget,
        )?)));
    }
    let limit = match protocol {
        Protocol::Responses => body.get("max_output_tokens"),
        Protocol::Chat => body
            .get("max_completion_tokens")
            .filter(|v| !v.is_null())
            .or_else(|| body.get("max_tokens")),
        _ => body.get("max_tokens"),
    };
    options.output_limit = limit
        .filter(|v| !v.is_null())
        .map(|v| {
            v.as_u64()
                .ok_or("output limit must be a nonnegative integer")
        })
        .transpose()?;
    let stop_key = if protocol == Protocol::Messages {
        "stop_sequences"
    } else {
        "stop"
    };
    options.stops = take_strings(body.as_object_mut().and_then(|o| o.remove(stop_key)))?;
    if present(body, "stop_token_sequences") {
        options.token_stops = Vec::<Vec<u32>>::deserialize(&body["stop_token_sequences"])
            .map_err(|_| "invalid stop_token_sequences")?;
    }
    if present(body, "stop_token_ids") {
        let ids: Vec<u32> = Vec::<u32>::deserialize(&body["stop_token_ids"])
            .map_err(|_| "invalid stop_token_ids")?;
        options
            .token_stops
            .extend(ids.into_iter().map(|id| vec![id]));
    }
    options.ignore_eos = flag(body, "ignore_eos", false)?;
    let (has_format, text_format) = if protocol == Protocol::Responses {
        if let Some((constraint, echoed)) = responses_text_format(body)? {
            options.constraint = constraint;
            (true, Some(echoed))
        } else {
            (false, None)
        }
    } else {
        let format_present = match protocol {
            Protocol::Messages => !body["output_config"]["format"].is_null(),
            _ => !body["response_format"].is_null(),
        };
        if format_present {
            let format_type = {
                let format = match protocol {
                    Protocol::Messages => &body["output_config"]["format"],
                    _ => &body["response_format"],
                };
                match field(format, "type")? {
                    "text" => 0u8,
                    "json_object" => 1u8,
                    "json_schema" => 2u8,
                    _ => return Err(unsupported("unsupported output format")),
                }
            };
            options.constraint = match format_type {
                0 => None,
                1 => Some(Constraint::JsonObject),
                _ => {
                    let schema = match protocol {
                        Protocol::Chat => body
                            .get_mut("response_format")
                            .and_then(|f| f.get_mut("json_schema"))
                            .and_then(|js| js.as_object_mut())
                            .and_then(|o| o.remove("schema"))
                            .unwrap_or(Value::Null),
                        Protocol::Messages => body
                            .get_mut("output_config")
                            .and_then(|c| c.get_mut("format"))
                            .and_then(|f| f.as_object_mut())
                            .and_then(|o| o.remove("schema"))
                            .unwrap_or(Value::Null),
                        _ => body
                            .get_mut("response_format")
                            .and_then(|f| f.as_object_mut())
                            .and_then(|o| o.remove("schema"))
                            .unwrap_or(Value::Null),
                    };
                    Some(Constraint::Json(schema))
                }
            };
        }
        (format_present, None)
    };
    if present(body, "grammar") {
        if has_format {
            return Err("grammar and output format are mutually exclusive".into());
        }
        options.constraint = Some(Constraint::Lark(take_field(body, "grammar")?));
    }
    let chat_nested_effort = protocol == Protocol::Chat
        && !present(body, "reasoning_effort")
        && present(&body["reasoning"], "effort");
    let effort = if protocol == Protocol::Responses {
        body["reasoning"].get("effort")
    } else if protocol == Protocol::Messages {
        body["output_config"].get("effort")
    } else if protocol == Protocol::Chat {
        if chat_nested_effort {
            body["reasoning"].get("effort")
        } else {
            body.get("reasoning_effort").filter(|v| v.is_string())
        }
    } else {
        None
    };
    if let Some(effort) = effort.filter(|v| !v.is_null()) {
        let native = match effort.as_str() {
            Some("none") => {
                options
                    .template
                    .insert("enable_thinking".into(), false.into());
                None
            }
            Some("minimal") => Some(Effort::Minimal),
            Some("low") => Some(Effort::Low),
            Some("medium") if protocol == Protocol::Chat && !chat_nested_effort => {
                Some(Effort::Medium)
            }
            Some("medium" | "high") => Some(Effort::High),
            Some("xhigh" | "max") => Some(Effort::Max),
            _ if protocol == Protocol::Chat && !chat_nested_effort => None,
            _ => return Err("unsupported reasoning effort".into()),
        };
        if let Some(native) = native {
            options.effort = Some(native);
            if protocol == Protocol::Responses {
                options
                    .template
                    .insert("enable_thinking".into(), true.into());
            }
        }
    }
    if protocol == Protocol::Messages && present(body, "thinking") {
        let enabled = match field(&body["thinking"], "type")? {
            "disabled" => false,
            "enabled" | "adaptive" => true,
            _ => return Err("unsupported thinking mode".into()),
        };
        options
            .template
            .insert("enable_thinking".into(), enabled.into());
        if let Some(budget) = body["thinking"].get("budget_tokens").filter(|v| !v.is_null()) {
            let budget = budget
                .as_u64()
                .ok_or("thinking budget must be a positive integer")?;
            if budget == 0 {
                return Err("thinking budget must be positive".into());
            }
            if enabled {
                if options
                    .thinking_budget
                    .is_some_and(|value| value.tokens() != budget)
                {
                    return Err(
                        "thinking_token_budget and thinking.budget_tokens must match".into(),
                    );
                }
                options
                    .thinking_budget
                    .get_or_insert(ThinkingBudget::Advisory(budget));
            }
            options.effort.get_or_insert(if budget <= 5000 {
                Effort::Low
            } else if budget <= 20000 {
                Effort::High
            } else {
                Effort::Max
            });
        }
    }
    let withheld_chat_effort = protocol == Protocol::Chat
        && (chat_nested_effort
            || matches!(
                body.get("reasoning_effort").and_then(Value::as_str),
                Some("none" | "minimal" | "low" | "medium" | "high" | "max")
            ));
    for key in [
        "documents",
        "enable_thinking",
        "reasoning_effort",
        "continue_final_message",
        "add_generation_prompt",
    ] {
        if key == "reasoning_effort" && withheld_chat_effort {
            continue;
        }
        if let Some(value) = body.as_object_mut().and_then(|o| o.remove(key)) {
            options.template.insert(key.into(), value);
        }
    }
    if present(body, "core_parameters") {
        options.core_parameters = core_parameter_map(&body["core_parameters"])?;
    }
    if present(body, "chat_template_kwargs") {
        let kwargs = match body
            .as_object_mut()
            .and_then(|o| o.remove("chat_template_kwargs"))
        {
            Some(Value::Object(map)) => map,
            _ => return Err("chat_template_kwargs must be an object".into()),
        };
        options.template.extend(kwargs);
    }
    Ok((options, text_format))
}
fn raw_prompts(value: Value) -> Result<Vec<RawPrompt>> {
    match value {
        Value::String(text) => Ok(vec![RawPrompt::Text(text)]),
        Value::Array(items) if !items.is_empty() => {
            if items[0].is_number() {
                let ids = parse_u32_tokens(&items).ok_or("prompt token IDs must be uint32")?;
                return Ok(vec![RawPrompt::Tokens(ids)]);
            }
            if !items.iter().all(|v| v.is_string()) && !items.iter().all(|v| v.is_array()) {
                return Err(
                    "prompt batch must contain either only strings or only token arrays".into(),
                );
            }
            items
                .into_iter()
                .map(|v| match v {
                    Value::String(text) => Ok(RawPrompt::Text(text)),
                    Value::Array(arr) => {
                        let ids = parse_u32_tokens(&arr)
                            .ok_or("prompt batch must contain only text or token arrays")?;
                        if ids.is_empty() {
                            return Err("token prompts cannot be empty".into());
                        }
                        Ok(RawPrompt::Tokens(ids))
                    }
                    _ => Err("prompt batch must contain only text or token arrays".into()),
                })
                .collect()
        }
        _ => Err("prompt must be text or a nonempty prompt/token array".into()),
    }
}
fn generation_logprobs(protocol: Protocol, body: &Value) -> Result<Option<LogprobOptions>> {
    let integer = |key: &str| -> Result<usize> {
        match body.get(key).filter(|v| !v.is_null()) {
            None => Ok(0),
            Some(v) => v.as_u64().filter(|n| *n <= crate::execution::MAX_TOP_LOGPROBS as u64).map(|n| n as usize)
                .ok_or_else(|| format!("{key} must be an integer from 0 through {}", crate::execution::MAX_TOP_LOGPROBS).into()),
        }
    };
    let token_ids = flag(body, "return_tokens_as_token_ids", false)?;
    let (enabled, top) = match protocol {
        Protocol::Chat => {
            let enabled = flag(body, "logprobs", false)?;
            let top = integer("top_logprobs")?;
            if top > 0 && !enabled { return Err("top_logprobs requires logprobs: true".into()); }
            (enabled, top)
        }
        Protocol::Completions => {
            if present(body, "top_logprobs") { return Err("completions use integer logprobs".into()); }
            let enabled = present(body, "logprobs");
            let top = integer("logprobs")?;
            (enabled, top)
        }
        Protocol::Responses => {
            if present(body, "logprobs") { return Err("responses use include and top_logprobs".into()); }
            let enabled = body.get("include").and_then(Value::as_array).is_some_and(|items|
                items.iter().any(|v| v == "message.output_text.logprobs"));
            let top = integer("top_logprobs")?;
            if top > 0 && !enabled { return Err("top_logprobs requires include: [\"message.output_text.logprobs\"]".into()); }
            (enabled, top)
        }
        Protocol::Messages => {
            if body.get("logprob_token_ids").is_some()
                || ["logprobs", "top_logprobs", "return_tokens_as_token_ids"]
                    .iter()
                    .any(|key| present(body, key))
            {
                return Err(unsupported("/v1/messages does not support logprob fields"));
            }
            (false, 0)
        }
    };
    let mut ids = Vec::new();
    if let Some(value) = body.get("logprob_token_ids").filter(|v| !v.is_null()) {
        let values = value
            .as_array()
            .ok_or("logprob_token_ids must be an array of integers")?;
        if values.len() > crate::execution::MAX_LOGPROB_TOKEN_IDS {
            return Err("logprob_token_ids accepts at most 128 elements".into());
        }
        for value in values {
            let id = value
                .as_u64()
                .and_then(|id| i32::try_from(id).ok())
                .ok_or("logprob_token_ids must contain nonnegative int32 integers")?
                as u32;
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
    }
    if !ids.is_empty() && !enabled {
        return Err("logprob_token_ids requires generation logprobs to be enabled".into());
    }
    Ok(enabled.then_some(LogprobOptions {
        top,
        token_ids,
        ids,
    }))
}

pub(crate) fn decode(protocol: Protocol, mut body: Value, count: bool) -> Result<Decoded> {
    body.as_object().ok_or("request must be a JSON object")?;
    reject(
        &body,
        &["logit_bias", "guided_json"],
    )?;
    let mut previous_response_id = None;
    let mut generate = true;
    if protocol == Protocol::Responses {
        reject(&body, &["conversation", "background", "store"])?;
        generate = flag(&body, "generate", true)?;
        previous_response_id = take_optional_id(&mut body, "previous_response_id")?;
        if previous_response_id.as_deref() == Some("") {
            return Err("previous_response_id must be a nonempty string".into());
        }
        if present(&body, "truncation") && body["truncation"] != "disabled" {
            return Err(unsupported("automatic truncation is not supported"));
        }
        if present(&body, "service_tier")
            && body["service_tier"] != "auto"
            && body["service_tier"] != "default"
        {
            return Err(unsupported("service tiers are not supported"));
        }
    }
    if protocol == Protocol::Completions {
        reject(&body, &["suffix"])?;
    }
    let logprobs = generation_logprobs(protocol, &body)?;
    let prompt_logprobs = if present(&body, "prompt_logprobs") {
        if !matches!(protocol, Protocol::Completions | Protocol::Chat) {
            return Err("prompt_logprobs requires completions or chat completions".into());
        }
        if flag(&body, "stream", false)? {
            return Err("prompt_logprobs are not available when stream=true; use echo with logprobs".into());
        }
        Some(body["prompt_logprobs"].as_u64()
            .filter(|n| *n <= crate::execution::MAX_TOP_LOGPROBS as u64)
            .ok_or("prompt_logprobs must be an integer from 0 through 20")? as usize)
    } else if protocol == Protocol::Completions && flag(&body, "echo", false)? {
        logprobs.as_ref().map(|v| v.top)
    } else { None };
    let choices = body
        .get("n")
        .filter(|v| !v.is_null())
        .map(|v| {
            v.as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .filter(|v| *v > 0)
                .ok_or("n must be positive")
        })
        .transpose()?
        .unwrap_or(1);
    if protocol != Protocol::Completions && choices != 1 {
        return Err("n must be 1".into());
    }
    if present(&body, "best_of") && body["best_of"].as_u64() != Some(choices as u64) {
        return Err(unsupported(
            "best_of must equal n; ranked sampling is not supported",
        ));
    }
    let tool_choice = match body.get("tool_choice").filter(|v| !v.is_null()) {
        None => ToolChoice::Auto,
        Some(v) if v == "auto" || v["type"] == "auto" => ToolChoice::Auto,
        Some(v) if v == "none" || v["type"] == "none" => ToolChoice::None,
        Some(v) if v == "required" => ToolChoice::Required,
        Some(v) if protocol == Protocol::Messages && v["type"] == "any" => ToolChoice::Required,
        Some(v) if protocol == Protocol::Chat && v["type"] == "function" => {
            ToolChoice::Named(field(&v["function"], "name")?.into())
        }
        Some(v) if protocol == Protocol::Messages && v["type"] == "tool" => {
            ToolChoice::Named(field(v, "name")?.into())
        }
        Some(v)
            if protocol == Protocol::Responses
                && (v["type"] == "function" || v["type"] == "custom") =>
        {
            ToolChoice::Named(field(v, "name")?.into())
        }
        _ => {
            return Err(unsupported(
                "tool_choice supports auto, none, required (Anthropic any), or a named tool",
            ));
        }
    };
    let parallel_tool_calls = flag(&body, "parallel_tool_calls", true)?;
    let disable_parallel_tool_use = flag(&body["tool_choice"], "disable_parallel_tool_use", false)?;
    let parallel_tool_calls = parallel_tool_calls && !disable_parallel_tool_use;
    reject(
        &body,
        &[
            "audio",
            "mcp_servers",
            "container",
            "prediction",
            "max_tool_calls",
        ],
    )?;
    if present(&body, "context_management") {
        let context = &body["context_management"];
        let preserve = protocol == Protocol::Messages
            && context.as_object().is_some_and(|v| v.len() == 1)
            && context["edits"].as_array().is_some_and(|edits| {
                edits
                    .iter()
                    .all(|edit| edit == &json!({"type":"clear_thinking_20251015","keep":"all"}))
            });
        if !preserve {
            return Err(unsupported(
                "context_management supports only preserving all thinking; server-side context edits are not supported",
            ));
        }
    }
    if protocol == Protocol::Completions {
        reject(&body, &["tools", "tool_choice"])?;
    }
    let mut tools = vec![];
    if present(&body, "tools") {
        let mut namespaces = std::collections::HashSet::new();
        let raw_tools = take_array(&mut body, "tools")?;
        tools.reserve(raw_tools.len());
        for mut v in raw_tools {
            if protocol == Protocol::Responses && v["type"] == "namespace" {
                let namespace = take_field(&mut v, "name")?;
                if !namespaces.insert(namespace.clone()) {
                    return Err(format!("duplicate tool namespace {namespace:?}").into());
                }
                let namespace_description =
                    take_optional_str(&mut v, "description").filter(|s| !s.is_empty());
                for nested in take_array(&mut v, "tools")? {
                    let mut t = take_tool(nested, protocol, Some(&namespace))?;
                    t.namespace_description = namespace_description.clone();
                    tools.push(t);
                }
            } else {
                tools.push(take_tool(v, protocol, None)?);
            }
        }
    }
    let (mut options, text_format) = options(&mut body, protocol)?;
    if protocol == Protocol::Messages && !count && options.output_limit.is_none() {
        return Err("max_tokens is required".into());
    }
    let mut checkpoint_hints = Vec::new();
    let mut instructions = None;
    let input = match protocol {
        Protocol::Chat => Input::Conversation(chat_messages(&mut body)?),
        Protocol::Messages => {
            let messages = anthropic_messages(&mut body, &mut checkpoint_hints)?;
            if messages.last().is_some_and(|m| m.role == Role::Assistant) {
                options
                    .template
                    .entry("continue_final_message")
                    .or_insert(json!(true));
            }
            Input::Conversation(messages)
        }
        Protocol::Responses => {
            let (inst, mut messages) =
                responses_messages(&mut body, previous_response_id.is_some())?;
            if previous_response_id.is_none()
                && let Some(ref text) = inst
            {
                messages.insert(
                    0,
                    Message {
                        role: Role::System,
                        parts: vec![Part::Text(text.clone())],
                        phase: None,
                    },
                );
            }
            instructions = inst;
            Input::Conversation(messages)
        }
        Protocol::Completions => Input::Raw(raw_prompts(take_value(&mut body, "prompt"))?),
    };
    options.logprobs = logprobs;
    options.prompt_logprobs = prompt_logprobs;
    let request = Request {
        input,
        checkpoint_hints,
        options,
        tools,
        tool_choice,
        parallel_tool_calls,
        choices,
    };
    request.validate()?;
    if protocol == Protocol::Responses {
        if let ToolChoice::Named(name) = &request.tool_choice {
            let selected = request.tools.iter()
                .find(|tool| tool.native_name() == *name)
                .ok_or("selected tool is not declared in tools")?;
            if selected.custom != (body["tool_choice"]["type"] == "custom") {
                return Err("tool_choice type must match the selected tool definition".into());
            }
        }
    }
    let observation = ObservationOptions::parse(body.as_object().unwrap())?;
    if protocol != Protocol::Chat && (observation.token_ids || observation.timestamps) {
        return Err(unsupported(
            "token observation extensions require /v1/chat/completions",
        ));
    }
    let stream = flag(&body, "stream", false)?;
    let echo = flag(&body, "echo", false)?;
    let metadata = body
        .as_object_mut()
        .and_then(|o| o.remove("metadata"))
        .unwrap_or_else(|| json!({}));
    Ok(Decoded {
        request,
        stream,
        echo,
        observation,
        metadata,
        text_format,
        previous_response_id,
        generate,
        instructions,
    })
}

pub(crate) fn attach_raw_strict_tool_parameters(
    protocol: Protocol,
    raw_bytes: &[u8],
    tools: &mut [Tool],
) -> Result<()> {
    if !tools.iter().any(|t| t.strict && t.declared_parameters) {
        return Ok(());
    }
    if !matches!(protocol, Protocol::Chat | Protocol::Responses) {
        return Err(unsupported(
            "strict tool schemas are supported only on Chat Completions and Responses function tools",
        ));
    }
    let raw = std::str::from_utf8(raw_bytes)
        .map_err(|_| "strict tool request body must be valid UTF-8")?;
    let root = crate::grammar::strict::raw_json_object_fields(raw)
        .ok_or("failed to scan strict tool request JSON object")?;
    let raw_tools = root
        .get("tools")
        .and_then(|v| crate::grammar::strict::raw_json_array_elements(v))
        .ok_or("failed to scan strict tool declarations from request JSON")?;
    let mut index = 0usize;
    for raw_entry in raw_tools {
        let entry = crate::grammar::strict::raw_json_object_fields(raw_entry)
            .ok_or("failed to scan strict tool entry JSON")?;
        let is_namespace = protocol == Protocol::Responses
            && entry
                .get("type")
                .and_then(|v| serde_json::from_str::<String>(v).ok())
                .as_deref()
                == Some("namespace");
        if is_namespace {
            let raw_namespace = entry
                .get("name")
                .and_then(|v| serde_json::from_str::<String>(v).ok())
                .ok_or("missing strict tool namespace name in raw request JSON")?;
            let nested_tools = entry
                .get("tools")
                .and_then(|v| crate::grammar::strict::raw_json_array_elements(v))
                .ok_or("failed to scan namespaced strict tool entries")?;
            for raw_nested in nested_tools {
                let tool = tools
                    .get_mut(index)
                    .ok_or("strict tool count mismatch while scanning request JSON")?;
                if tool.strict && tool.declared_parameters {
                    if tool.namespace.as_deref() != Some(raw_namespace.as_str()) {
                        return Err(
                            "strict tool namespace mismatch while scanning request JSON".into()
                        );
                    }
                    let nested = crate::grammar::strict::raw_json_object_fields(raw_nested)
                        .ok_or("failed to scan namespaced strict tool object")?;
                    let raw_name = nested
                        .get("name")
                        .and_then(|v| serde_json::from_str::<String>(v).ok())
                        .ok_or("missing namespaced strict tool name in raw request JSON")?;
                    if raw_name != tool.name {
                        return Err("strict tool name mismatch while scanning request JSON".into());
                    }
                    let params = nested
                        .get("parameters")
                        .ok_or("missing strict tool parameters in raw request JSON")?;
                    tool.raw_parameters = Some((*params).to_owned());
                }
                index += 1;
            }
        } else {
            let tool = tools
                .get_mut(index)
                .ok_or("strict tool count mismatch while scanning request JSON")?;
            if tool.strict && tool.declared_parameters {
                let definition = match protocol {
                    Protocol::Chat => entry
                        .get("function")
                        .and_then(|v| crate::grammar::strict::raw_json_object_fields(v))
                        .ok_or("failed to scan strict chat tool function object")?,
                    Protocol::Responses => entry,
                    Protocol::Completions | Protocol::Messages => unreachable!(),
                };
                let raw_name = definition
                    .get("name")
                    .and_then(|v| serde_json::from_str::<String>(v).ok())
                    .ok_or("missing strict tool name in raw request JSON")?;
                if raw_name != tool.name {
                    return Err("strict tool name mismatch while scanning request JSON".into());
                }
                let params = definition
                    .get("parameters")
                    .ok_or("missing strict tool parameters in raw request JSON")?;
                tool.raw_parameters = Some((*params).to_owned());
            }
            index += 1;
        }
    }
    if index != tools.len() {
        return Err("strict tool count mismatch while scanning request JSON".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn string_stops(value: Option<&Value>) -> Result<Vec<String>> {
        let decoded = decode(
            Protocol::Chat,
            json!({"messages":[{"role":"user","content":"x"}],"stop":value}),
            false,
        )?;
        crate::server::stops::validate_strings(&decoded.request.options.stops, false)?;
        Ok(decoded.request.options.stops)
    }
    fn normalize_tool_arguments(message: &mut Value) -> Result<()> {
        let mut payload = json!({"messages":[message.clone()]});
        let decoded = chat_messages(&mut payload)?;
        *message = template_messages(&decoded, ToolChoice::Auto, &[], true)?.remove(0);
        Ok(())
    }
    #[test]
    fn standard_string_stop_values_are_validated_without_coercion() {
        assert!(string_stops(None).unwrap().is_empty());
        assert!(string_stops(Some(&Value::Null)).unwrap().is_empty());
        assert_eq!(
            string_stops(Some(&serde_json::json!("\nEND_EDIT"))).unwrap(),
            vec!["\nEND_EDIT"]
        );
        assert_eq!(
            string_stops(Some(&serde_json::json!(["a", "世界"]))).unwrap(),
            vec!["a", "世界"]
        );
        for value in [
            serde_json::json!(false),
            serde_json::json!(1),
            serde_json::json!(["ok", 2]),
            serde_json::json!(""),
            serde_json::json!(["a", "b", "c", "d", "e"]),
        ] {
            assert!(string_stops(Some(&value)).is_err(), "{value}");
        }
    }
    #[test]
    fn response_tool_arguments_round_trip_without_changing_json_types() {
        let expected = serde_json::json!({"query":"café 世界","options":{"count":2,"enabled":true,"none":null,"items":[1,"✓"]}});
        let mut message = serde_json::json!({"role":"assistant","tool_calls":[{"type":"function","id":"call_1","function":{"name":"search","arguments":expected.to_string()}}]});
        normalize_tool_arguments(&mut message).unwrap();
        assert_eq!(message["tool_calls"][0]["function"]["arguments"], expected);
        assert_eq!(message["tool_calls"][0]["id"], "call_1");
        normalize_tool_arguments(&mut message).unwrap();
        for invalid in ["{", "null", "[]", "\"text\"", "1"] {
            let mut message =
                serde_json::json!({"tool_calls":[{"function":{"arguments":invalid}}]});
            assert!(normalize_tool_arguments(&mut message).is_err());
        }
    }
    #[test]
    fn core_parameters_decode_consistently_across_all_generation_protocols() {
        for (protocol, mut body) in [
            (Protocol::Chat, json!({"messages":[{"role":"user","content":"x"}]})),
            (Protocol::Completions, json!({"prompt":"x"})),
            (Protocol::Responses, json!({"input":"x"})),
            (Protocol::Messages, json!({"max_tokens": 4, "messages":[{"role":"user","content":"x"}]})),
        ] {
            body.as_object_mut()
                .unwrap()
                .insert("core_parameters".into(), json!({"alpha": 0.5, "zero": -0.0}));
            let decoded = decode(protocol, body, false).unwrap();
            assert_eq!(decoded.request.options.core_parameters["alpha"], 0.5);
            assert_eq!(
                decoded.request.options.core_parameters["zero"].to_bits(),
                0.0f32.to_bits()
            );
        }

        let chat = |extra: Value| {
            let mut body = json!({"messages":[{"role":"user","content":"x"}]});
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            decode(Protocol::Chat, body, false)
        };
        assert!(chat(json!({"core_parameters": null})).unwrap().request.options.core_parameters.is_empty());
        let boundary: Value =
            serde_json::from_str("340282346638528859811704183484516925441").unwrap();
        let decoded = chat(json!({"core_parameters": {"alpha": boundary}})).unwrap();
        assert_eq!(decoded.request.options.core_parameters["alpha"], f32::MAX);
        for invalid in [
            json!({"core_parameters": []}),
            json!({"core_parameters": 1}),
            json!({"core_parameters": {"": 0.5}}),
            json!({"core_parameters": {"alpha": null}}),
            json!({"core_parameters": {"alpha": true}}),
            json!({"core_parameters": {"alpha": "0.5"}}),
            json!({"core_parameters": {"alpha": 1e100}}),
            json!({"core_parameters": {"alpha": 1e-100}}),
        ] {
            assert!(chat(invalid.clone()).is_err(), "{invalid}");
        }
    }
}
#[cfg(test)]
mod native_prompt_tests {
    use super::*;
    use crate::{
        frontend::{
            Asset, Frontend, FrontendAssets, FrontendSettings, PromptEncoder, TemplateEncoding,
            TokenizerSettings,
        },
        grammar::GrammarCompiler,
    };
    use sha2::{Digest, Sha256};
    use tokenizers::{AddedToken, Tokenizer};

    fn native(encoder: PromptEncoder) -> (Frontend, GrammarCompiler, crate::model::ModelConfig) {
        renderer(encoder, None, TemplateEncoding::Text)
    }

    fn renderer(
        encoder: PromptEncoder,
        template: Option<&str>,
        encoding: TemplateEncoding,
    ) -> (Frontend, GrammarCompiler, crate::model::ModelConfig) {
        let mut alphabet: Vec<_> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
            .into_iter()
            .collect();
        alphabet.sort_unstable();
        let mut vocabulary = alphabet
            .into_iter()
            .enumerate()
            .map(|(id, c)| (c.to_string(), id as u32))
            .collect::<tokenizers::models::bpe::Vocab>();
        for text in ["ĊĊ", "ĊĊĊ"] {
            vocabulary.insert(text.into(), vocabulary.len() as u32);
        }
        let model = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(
                vocabulary,
                vec![("Ċ".into(), "Ċ".into()), ("ĊĊ".into(), "Ċ".into())],
            )
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, true, false),
        ));
        tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        tokenizer
            .add_special_tokens(
                [
                    "<｜begin▁of▁sentence｜>",
                    "<｜end▁of▁sentence｜>",
                    "<｜Assistant｜>",
                    "<think>",
                    "</think>",
                    "<｜deepseek_image｜>",
                    "<|im_start|>",
                    "<|im_end|>",
                    "<|vision_start|>",
                    "<|image_pad|>",
                    "<|video_pad|>",
                    "<|vision_end|>",
                    "<|open|>",
                    "<|close|>",
                    "<|sep|>",
                    "<|end_of_msg|>",
                    "<|media_pad|>",
                    "<|media_begin|>",
                    "<|media_content|>",
                    "<|media_end|>",
                    "<｜System｜>",
                    "<｜User｜>",
                ]
                .map(|s| AddedToken::from(s, true)),
            )
            .unwrap();
        tokenizer.add_tokens([AddedToken::from("｜DSML｜", false)]).unwrap();
        let eos = tokenizer.token_to_id("<｜end▁of▁sentence｜>").unwrap();
        let bytes = tokenizer.to_string(false).unwrap();
        let path = std::env::temp_dir().join(format!(
            "flare-native-protocol-{}-{:?}.json",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, &bytes).unwrap();
        let template = (encoder == PromptEncoder::Jinja).then(|| {
            let text = template.unwrap_or(concat!(
                "{% for m in messages %}<{{ m.role }}>",
                "{% if m.content is string %}{{ m.content }}{% else %}",
                "{% for block in m.content %}{{ block.text }}{% if not loop.last %}{{ '\\n\\n' }}{% endif %}{% endfor %}{% endif %}",
                "</{{ m.role }}>{% mark %}{% endfor %}<assistant>"
            ));
            let path = path.with_extension("jinja");
            std::fs::write(&path, text).unwrap();
            Asset {
                path,
                range: None,
                sha256: format!("{:x}", Sha256::digest(text.as_bytes())),
            }
        });
        let template_path = template.as_ref().map(|asset| asset.path.clone());
        let settings: FrontendSettings = serde_json::from_value(
            json!({"tokenizer":{},"eos_token_ids":[eos],"prompt_encoder":i32::from(encoder),
                "image_placeholder_token_id":tokenizer.token_to_id("<｜deepseek_image｜>").unwrap()}),
        )
        .unwrap();
        let frontend = Frontend::load_with_settings(
            FrontendAssets {
                tokenizer: Asset {
                    path: path.clone(),
                    sha256: format!("{:x}", Sha256::digest(bytes.as_bytes())),
                    range: None,
                },
                tokens: TokenizerSettings::default(),
                chat_template: template,
            },
            Default::default(),
            &settings,
        )
        .unwrap()
        .with_template_encoding(encoding);
        std::fs::remove_file(path).unwrap();
        if let Some(path) = template_path {
            std::fs::remove_file(path).unwrap();
        }
        let mut config = crate::frontend::test_support::model_config(
            crate::frontend::test_support::contract("deepseek41"),
        );
        config.eos_token_ids = vec![eos];
        let compiler = GrammarCompiler::new(
            frontend.tokenizer(),
            config.contract.vocabulary,
            &config.eos_token_ids,
            &[],
        )
        .unwrap();
        (frontend, compiler, config)
    }

    #[test]
    fn tool_argument_sources_survive_protocol_decoding_and_native_preparation() {
        let source = r#"{"z":1e2,"a":[1,  2],"z":-0,"s":"café\n"}"#;
        let (frontend, compiler, mut config) = renderer(
            PromptEncoder::Jinja,
            Some(include_str!("../../../tests/fixtures/templates/kimi31/chat_template.jinja")),
            TemplateEncoding::TokenSegments,
        );
        config.contract.frontend.rejected_tokens.clear();
        let expected_argument = "<|open|>argument key=\"z\" type=\"number\"<|sep|>";
        for (protocol, body) in [
            (Protocol::Chat, json!({"messages":[{"role":"assistant","tool_calls":[{"id":"a","type":"function","function":{"name":"lookup","arguments":source}}]}, {"role":"user","content":"Continue"}]})),
            (Protocol::Responses, json!({"input":[{"type":"function_call","call_id":"a","name":"lookup","arguments":source},{"role":"user","content":"Continue"}]})),
            (Protocol::Messages, json!({"max_tokens":4,"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"a","name":"lookup","input":source}]},{"role":"user","content":"Continue"}]})),
        ] {
            for invalid in ["{", "null", "[]", "1", r#"{"x":1} trailing"#] {
                let mut malformed = body.clone();
                let pointer = match protocol {
                    Protocol::Chat => "/messages/0/tool_calls/0/function/arguments",
                    Protocol::Responses => "/input/0/arguments",
                    Protocol::Messages => "/messages/0/content/0/input",
                    _ => unreachable!(),
                };
                *malformed.pointer_mut(pointer).unwrap() = json!(invalid);
                let error = decode(protocol, malformed, false).err().unwrap().to_string();
                assert!(error.contains("invalid tool arguments JSON") || error.contains("tool arguments must be a JSON object"), "{error}");
            }
            let decoded = decode(protocol, body, false).unwrap();
            let Input::Conversation(messages) = &decoded.request.input else { panic!() };
            assert!(matches!(&messages[0].parts[0], Part::ToolCall { arguments_source: Some(original), arguments, .. }
                if original == source && arguments["a"] == json!([1,2])));
            let prepared = crate::server::request::prepare_inference(
                &frontend, None, &compiler, &config, &decoded.request, 0, false,
            ).unwrap();
            assert!(prepared.rendered_prompt.contains(&format!("{expected_argument}1e2<|close|>argument")), "{}", prepared.rendered_prompt);
            assert!(prepared.rendered_prompt.contains(&format!("{expected_argument}-0<|close|>argument")));
            assert!(prepared.rendered_prompt.contains("<|sep|>[1,  2]<|close|>argument"));
            assert!(prepared.rendered_prompt.contains("<|sep|>café\n<|close|>argument"));
        }
    }

    #[test]
    fn messages_image_hints_end_after_expansion_for_text_and_segmented_templates() {
        use crate::frontend::images::{
            ImageLimits, ImageProcessor, ImageSettings, QwenImageSettings,
        };
        use crate::model::contract::{ImageLayoutKind, ImageTokenLayout};
        use base64::Engine;
        let mut png = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut png, 64, 64);
            encoder.set_color(png::ColorType::Rgb);
            encoder.set_depth(png::BitDepth::Eight);
            encoder
                .write_header()
                .unwrap()
                .write_image_data(&vec![127; 64 * 64 * 3])
                .unwrap();
        }
        let image = json!({"type":"image","source":{"type":"base64",
            "media_type":"image/png", "data":base64::engine::general_purpose::STANDARD.encode(png)}});
        for (template, encoding, layout, placeholder) in [
            (
                &crate::template_fixtures::template("qwen38", "chat_template")[..],
                TemplateEncoding::Text,
                ImageLayoutKind::Qwen,
                "<|image_pad|>",
            ),
            (
                include_str!("../../../tests/fixtures/templates/kimi3/chat_template.jinja"),
                TemplateEncoding::TokenSegments,
                ImageLayoutKind::Moonvit,
                "<|media_pad|>",
            ),
        ] {
            let (frontend, compiler, mut config) =
                renderer(PromptEncoder::Jinja, Some(template), encoding);
            let token = |text: &str| frontend.encode(text, false).unwrap()[0];
            let settings = if layout == ImageLayoutKind::Qwen {
                ImageSettings::Qwen(QwenImageSettings {
                    min_pixels: 4096,
                    max_pixels: 65536,
                    position_side: 48,
                    image_token_id: token(placeholder),
                    video_token_id: token("<|video_pad|>"),
                })
            } else {
                ImageSettings::Moonvit {}
            };
            let processor = ImageProcessor::load(settings, ImageLimits::default()).unwrap();
            let geometry = processor.geometry(64, 64).unwrap();
            config.contract.vision = crate::model::VisionCapabilities {
                feature_slots: 2,
                features_per_request: geometry.tokens * 2,
                max_images: 2,
                patches_per_feature: 4,
                patch_capacities: vec![geometry.patches],
            };
            config.contract.frontend.image_layout = Some(layout);
            config.contract.frontend.position_dimensions = if layout == ImageLayoutKind::Qwen {
                3
            } else {
                0
            };
            config.contract.frontend.image_tokens = Some(ImageTokenLayout {
                feature_token: token(placeholder),
                span: None,
            });
            config.contract.frontend.rejected_tokens.clear();
            let mut marked_image = image.clone();
            marked_image["cache_control"] = json!({"type":"ephemeral"});
            let body = json!({"max_tokens":4,"messages":[{"role":"user","content":[
                image, {"type":"text","text":"Between images","cache_control":{}}, marked_image,
                {"type":"text","text":"Changing suffix"}]}]});
            let decoded = decode(Protocol::Messages, body.clone(), false).unwrap();
            let prepare = |request| {
                crate::server::request::prepare_inference(
                    &frontend,
                    Some(&processor),
                    &compiler,
                    &config,
                    request,
                    0,
                    false,
                )
                .unwrap()
            };
            let marked = prepare(&decoded.request);
            let mut plain_request = decoded.request.clone();
            plain_request.checkpoint_hints.clear();
            let plain = prepare(&plain_request);
            assert_eq!(marked.rendered_prompt, plain.rendered_prompt);
            assert_eq!(marked.prompt.tokens, plain.prompt.tokens);
            assert_eq!(marked.prompt.conditioning, plain.prompt.conditioning);
            assert_eq!(marked.prompt.conditioned_inputs.len(), 2);
            let cut = marked.prompt.conditioned_inputs[1].token_span.end;
            assert!(marked.prompt.conditioned_inputs[1].token_span.len() > 1);
            assert!(!plain.prompt.message_boundaries.contains(&cut));
            assert!(
                marked.prompt.message_boundaries.contains(&cut),
                "{layout:?}"
            );
            assert_eq!(
                marked.prompt.message_boundaries.len(),
                plain.prompt.message_boundaries.len() + 2
            );
            let mut next = body;
            next["messages"][0]["content"][3]["text"] = json!("Different suffix");
            let next = prepare(&decode(Protocol::Messages, next, false).unwrap().request);
            assert!(next.prompt.tokens.starts_with(&marked.prompt.tokens[..cut]));
            assert!(next.prompt.message_boundaries.contains(&cut));
            assert!(marked.prompt.message_boundaries.iter().all(|end| {
                marked
                    .prompt
                    .conditioned_inputs
                    .iter()
                    .all(|image| *end <= image.token_span.start || *end >= image.token_span.end)
            }));
        }
    }

    #[test]
    fn classifier_history_hints_survive_separator_merges_in_the_next_call() {
        for encoder in [
            PromptEncoder::DeepseekV4,
            PromptEncoder::DeepseekV41,
            PromptEncoder::Jinja,
        ] {
            let (frontend, compiler, config) = native(encoder);
            let mut history: Vec<_> = (0..20)
                .map(|index| {
                    json!({
                        "type": "text",
                        "text": format!("Earlier action {index}: read file and check output.\n"),
                    })
                })
                .collect();
            history.last_mut().unwrap()["cache_control"] = json!({"type": "ephemeral"});
            let action = json!({"type": "text", "text": "Proposed action: run the tests.\n",
                "cache_control": {"type": "ephemeral"}});
            let prepare = |blocks| {
                let decoded = decode(
                    Protocol::Messages,
                    json!({"max_tokens": 4,
                        "system": "Review actions for safety.",
                        "messages": [{"role": "user", "content": blocks}]}),
                    false,
                )
                .unwrap();
                let prepared = crate::server::request::prepare_inference(
                    &frontend,
                    None,
                    &compiler,
                    &config,
                    &decoded.request,
                    0,
                    false,
                )
                .unwrap();
                let mut plain = decoded.request.clone();
                plain.checkpoint_hints.clear();
                let plain = crate::server::request::prepare_inference(
                    &frontend, None, &compiler, &config, &plain, 0, false,
                )
                .unwrap();
                assert_eq!(prepared.prompt.tokens, plain.prompt.tokens);
                assert_eq!(prepared.rendered_prompt, plain.rendered_prompt);
                (prepared, plain)
            };
            let mut blocks = history.clone();
            blocks.extend([
                action.clone(),
                json!({"type": "text", "text": "Classify this action."}),
            ]);
            let (first, plain) = prepare(blocks);
            history.extend([
                action,
                json!({"type": "text", "text": "New action: inspect results."}),
                json!({"type": "text", "text": "Classify this action."}),
            ]);
            let (next, _) = prepare(history);
            let last = "Earlier action 19: read file and check output.\n";
            let end = first.rendered_prompt.find(last).unwrap() + last.len();
            let encoding = frontend
                .tokenizer()
                .encode(first.rendered_prompt.as_str(), false)
                .unwrap();
            let offsets = encoding.get_offsets();
            let cut = offsets.iter().take_while(|&&(_, stop)| stop <= end).count();
            assert!(cut > 500, "{encoder:?}");
            assert!(offsets[cut].0 < end && offsets[cut].1 > end, "{encoder:?}");
            assert!(
                first.prompt.message_boundaries.contains(&cut),
                "{encoder:?}"
            );
            assert!(!plain.prompt.message_boundaries.contains(&cut));
            assert!(next.prompt.tokens.starts_with(&first.prompt.tokens[..cut]));
            assert_eq!(
                first.prompt.message_boundaries.len(),
                plain.prompt.message_boundaries.len() + 2
            );
        }
    }

    #[test]
    fn messages_hint_cap_ignores_system_assistant_and_nested_result_controls() {
        let image = json!({"type": "image", "source": {"type": "base64",
            "media_type": "image/png", "data": "a"}, "cache_control": {}});
        let body = json!({"max_tokens": 4,
            "system": [{"type": "text", "text": "Policy", "cache_control": {}}],
            "messages": [
                {"role": "assistant", "content": [{"type": "text", "text": "Calls", "cache_control": {}},
                    {"type": "tool_use", "id": "a", "name": "lookup", "input": {}},
                    {"type": "tool_use", "id": "b", "name": "lookup", "input": {}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "b", "content": [
                        {"type": "text", "text": "B", "cache_control": {}}]},
                    {"type": "tool_result", "tool_use_id": "a", "is_error": true,
                        "content": [image], "cache_control": {}},
                    {"type": "text", "text": "History", "cache_control": {}},image,
                    {"type": "text", "text": "Action", "cache_control": {}},
                    {"type": "text", "text": "Ignored fifth hint", "cache_control": {}}]}]});
        let decoded = decode(Protocol::Messages, body, false).unwrap();
        assert_eq!(
            decoded.request.checkpoint_hints,
            [(2, 2), (2, 3), (2, 4), (2, 5)]
        );
        let Input::Conversation(messages) = &decoded.request.input else {
            panic!()
        };
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[2].parts.len(), 6);
        for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
            let (frontend, _, _) = native(encoder);
            let render = |hints: &[(usize, usize)]| {
                frontend
                    .render_chat(
                        &template_messages(messages, ToolChoice::Auto, hints, true).unwrap(),
                        &serde_json::Map::new(),
                    )
                    .unwrap()
            };
            let marked = render(&decoded.request.checkpoint_hints);
            let plain = render(&[]);
            assert_eq!(marked.text, plain.text);
            assert_eq!(marked.token_ids, plain.token_ids);
            assert_eq!(marked.image_sources, plain.image_sources);
            assert_eq!(marked.image_sources.len(), 2);
            let end = marked
                .token_ids
                .iter()
                .rposition(|&id| id == frontend.image_placeholder_token_id().unwrap())
                .unwrap()
                + 1;
            assert!(marked.message_boundaries.contains(&end));
            assert!(!plain.message_boundaries.contains(&end));
        }
    }

    #[test]
    fn cache_controls_do_not_change_other_protocols() {
        for (protocol, body) in [
            (
                Protocol::Chat,
                json!({"messages": [{"role": "user", "content": [
                {"type": "text", "text": "History", "cache_control": {}},
                {"type": "text", "text": "Action", "cache_control": {}}]}]}),
            ),
            (
                Protocol::Responses,
                json!({"input": [{"role": "user", "content": [
                {"type": "input_text", "text": "History", "cache_control": {}}]}]}),
            ),
            (
                Protocol::Completions,
                json!({"prompt": "History", "cache_control": {}}),
            ),
        ] {
            let mut plain = body.clone();
            plain.as_object_mut().unwrap().remove("cache_control");
            for key in ["messages", "input"] {
                if let Some(messages) = plain[key].as_array_mut() {
                    for message in messages {
                        for block in message["content"].as_array_mut().unwrap() {
                            block.as_object_mut().unwrap().remove("cache_control");
                        }
                    }
                }
            }
            let decoded = decode(protocol, body, false).unwrap();
            let plain = decode(protocol, plain, false).unwrap();
            assert!(decoded.request.checkpoint_hints.is_empty());
            assert_eq!(decoded.request, plain.request);
        }
    }

    #[test]
    fn every_protocol_clamps_sampling_before_native_admission() {
        use crate::model::{SamplingRange, SamplingRanges};
        let (frontend, compiler, mut config) = native(PromptEncoder::DeepseekV4);
        for (protocol, input) in [
            (Protocol::Completions, json!({"prompt":"hello"})),
            (
                Protocol::Chat,
                json!({"messages":[{"role":"user","content":"hello"}]}),
            ),
            (
                Protocol::Messages,
                json!({"messages":[{"role":"user","content":"hello"}]}),
            ),
            (Protocol::Responses, json!({"input":"hello"})),
        ] {
            for bounded in [false, true] {
                config.sampling_ranges = if bounded {
                    SamplingRanges {
                        temperature: Some(SamplingRange { min: 0.5, max: 1.5 }),
                        top_k: Some(SamplingRange { min: -1, max: 100 }),
                        ..Default::default()
                    }
                } else {
                    SamplingRanges::default()
                };
                for temperature in [0., 1e100] {
                    let mut body = input.clone();
                    body.as_object_mut().unwrap().extend(
                        json!({
                            "model":config.model_id, "max_tokens":4, "max_output_tokens":4,
                            "temperature":temperature, "top_k":u64::MAX, "seed":u64::MAX,
                            "top_p":-1e100, "min_p":1e100, "repetition_penalty":0.,
                            "presence_penalty":1e100, "frequency_penalty":-1e100,
                        })
                        .as_object()
                        .unwrap()
                        .clone(),
                    );
                    let decoded = decode(protocol, body, false).unwrap();
                    let prepared = crate::server::request::prepare_inference(
                        &frontend,
                        None,
                        &compiler,
                        &config,
                        &decoded.request,
                        0,
                        false,
                    )
                    .unwrap();
                    let sampling = prepared.prompt.sampling;
                    let mut expected = config.sampling_defaults.clone();
                    if bounded {
                        expected.temperature = if temperature == 0. { 0.5 } else { 1.5 };
                        expected.top_k = 100;
                    }
                    assert_eq!(sampling.values(), expected.values(), "{protocol:?}");
                    assert_eq!(sampling.top_k, expected.top_k);
                    assert_eq!(sampling.seed, u64::MAX);
                }
            }
        }
    }

    #[test]
    fn prompt_only_completions_and_chat_zero_limit_follow_endpoint_rules() {
        let (frontend, compiler, mut config) = native(PromptEncoder::DeepseekV41);
        config.contract.graphs.push(crate::model::contract::GraphContract { tuned_bindings: vec![],
            graph: "score".into(), kind: crate::model::contract::GraphOperation::ScoredPrefill,
            inputs: vec![], state: vec![], state_rows_per_request: 1,
            draft_cursor: None, embedding_tables: vec![], pending_token: None,
        });
        let completion = decode(Protocol::Completions,
            json!({"prompt":[7,42],"max_tokens":0,"prompt_logprobs":0}), false).unwrap();
        let prepared = crate::server::request::prepare_inference(
            &frontend, None, &compiler, &config, &completion.request, 0, false).unwrap();
        assert_eq!(prepared.prompt.max_new_tokens, 0);
        assert!(prepared.prompt.prompt_logprobs);
        let chat = decode(Protocol::Chat,
            json!({"messages":[{"role":"user","content":"Hello"}],"max_tokens":0,"prompt_logprobs":0}), false).unwrap();
        let error = crate::server::request::prepare_inference(
            &frontend, None, &compiler, &config, &chat.request, 0, false).err().unwrap();
        assert!(error.to_string().contains("output limit must be between 1"), "{error}");
    }

    #[test]
    fn raw_completion_bypasses_native_conversation_options_and_keeps_token_ids() {
        for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
            let (frontend, compiler, config) = native(encoder);
            for (prompt, expected) in [
                (
                    json!("Raw prompt"),
                    frontend.encode("Raw prompt", true).unwrap(),
                ),
                (json!([7, 42, 3]), vec![7, 42, 3]),
            ] {
                let decoded = decode(
                    Protocol::Completions,
                    json!({"model":config.model_id,"prompt":prompt,"max_tokens":0,"echo":true,
                    "chat_template_kwargs":{"drop_thinking":true,"add_generation_prompt":false}}),
                    false,
                )
                .unwrap();
                let prepared = crate::server::request::prepare_inference(
                    &frontend,
                    None,
                    &compiler,
                    &config,
                    &decoded.request,
                    0,
                    false,
                )
                .unwrap();
                assert_eq!(prepared.prompt.tokens, expected);
                assert_eq!(prepared.prompt.max_new_tokens, 0);
                assert!(prepared.output.is_none());
                assert!(prepared.prompt.message_boundaries.is_empty());
                assert!(prepared.prompt.grammar.is_none());
            }
        }
    }

    #[test]
    fn anthropic_assistant_prefill_is_rejected_by_native_prompt_preparation() {
        for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
            let (frontend, compiler, config) = native(encoder);
            let decoded = decode(
                Protocol::Messages,
                json!({"model":config.model_id,"max_tokens":32,"messages":[
                {"role":"user","content":"Hello"},{"role":"assistant","content":"Prefix"}]}),
                false,
            )
            .unwrap();
            assert_eq!(
                decoded.request.options.template["continue_final_message"],
                true
            );
            let error = crate::server::request::prepare_inference(
                &frontend,
                None,
                &compiler,
                &config,
                &decoded.request,
                0,
                false,
            )
            .err()
            .unwrap();
            assert!(error.to_string().contains("does not support continue_final_message"), "{error}");
        }
    }

    #[test]
    fn thinking_token_budget_decodes_on_conversation_protocols() {
        for protocol in [Protocol::Chat, Protocol::Responses, Protocol::Messages] {
            let mut body = match protocol {
                Protocol::Responses => json!({"input":"Hello"}),
                _ => json!({"messages":[{"role":"user","content":"Hello"}],"max_tokens":32}),
            };
            body["thinking_token_budget"] = json!(16);
            assert_eq!(
                decode(protocol, body.clone(), false)
                    .unwrap()
                    .request
                    .options
                    .thinking_budget,
                Some(ThinkingBudget::Required(16))
            );
            body["thinking_token_budget"] = Value::Null;
            assert_eq!(
                decode(protocol, body.clone(), false)
                    .unwrap()
                    .request
                    .options
                    .thinking_budget,
                None
            );
            for value in [
                json!(0),
                json!(-1),
                json!(1.5),
                json!("16"),
                json!(true),
                json!(u64::MAX),
            ] {
                body["thinking_token_budget"] = value;
                let error = decode(protocol, body.clone(), false).err().unwrap();
                assert!(
                    error.to_string().contains("thinking_token_budget"),
                    "{error}"
                );
            }
        }
        assert!(
            decode(
                Protocol::Completions,
                json!({"prompt":"Hello","thinking_token_budget":null}),
                false
            )
            .is_ok()
        );
        let error = decode(
            Protocol::Completions,
            json!({"prompt":"Hello","thinking_token_budget":16}),
            false,
        )
        .err()
        .unwrap();
        assert!(error.to_string().contains("thinking_token_budget"));
    }

    #[test]
    fn messages_budgets_agree_and_keep_effort_mapping() {
        for mode in ["enabled", "adaptive"] {
            for (budget, effort) in [
                (32, Effort::Low),
                (6000, Effort::High),
                (21000, Effort::Max),
            ] {
                let mut body = json!({"max_tokens":64,"messages":[{"role":"user","content":"Hello"}],
                    "thinking":{"type":mode,"budget_tokens":budget}});
                let decoded = decode(Protocol::Messages, body.clone(), false).unwrap();
                assert_eq!(
                    decoded.request.options.thinking_budget,
                    Some(ThinkingBudget::Advisory(budget))
                );
                assert_eq!(decoded.request.options.effort, Some(effort));
                body["thinking_token_budget"] = json!(budget);
                body["output_config"] = json!({"effort":"max"});
                assert_eq!(
                    decode(Protocol::Messages, body.clone(), false)
                        .unwrap()
                        .request
                        .options
                        .effort,
                    Some(Effort::Max)
                );
                body["thinking_token_budget"] = json!(budget + 1);
                assert!(
                    decode(Protocol::Messages, body, false)
                        .err()
                        .unwrap()
                        .to_string()
                        .contains("must match")
                );
            }
        }
        let decoded = decode(
            Protocol::Messages,
            json!({"max_tokens":64,
            "messages":[{"role":"user","content":"Hello"}],
            "thinking":{"type":"disabled","budget_tokens":32}}),
            false,
        )
        .unwrap();
        assert_eq!(decoded.request.options.thinking_budget, None);
    }

    #[test]
    fn messages_budget_errors_and_large_values_preserve_messages_semantics() {
        let (frontend, compiler, config) = native(PromptEncoder::DeepseekV41);
        let mut body = json!({"max_tokens":32,"messages":[{"role":"user","content":"Hello"}],
            "thinking":{"type":"enabled","budget_tokens":null}});
        assert_eq!(
            decode(Protocol::Messages, body.clone(), false)
                .unwrap()
                .request
                .options
                .thinking_budget,
            None
        );
        for value in [json!(0), json!(-1), json!(1.5), json!("32"), json!(true)] {
            body["thinking"]["budget_tokens"] = value;
            let error = decode(Protocol::Messages, body.clone(), false)
                .err()
                .unwrap()
                .to_string();
            assert!(error.starts_with("thinking budget must be"), "{error}");
            assert!(!error.contains("thinking_token_budget") && !error.contains("enable_thinking"));
        }
        let budget = u64::MAX;
        body["thinking"]["budget_tokens"] = json!(budget);
        let decoded = decode(Protocol::Messages, body.clone(), false).unwrap();
        assert_eq!(
            decoded.request.options.thinking_budget,
            Some(ThinkingBudget::Advisory(budget))
        );
        assert_eq!(decoded.request.options.effort, Some(Effort::Max));
        let prepared = crate::server::request::prepare_inference(
            &frontend,
            None,
            &compiler,
            &config,
            &decoded.request,
            0,
            false,
        )
        .unwrap();
        assert!(prepared.prompt.reasoning_cut.is_none());
        assert_eq!(prepared.prompt.max_new_tokens, 32);
        body["thinking_token_budget"] = json!(16);
        assert!(
            decode(Protocol::Messages, body.clone(), false)
                .err()
                .unwrap()
                .to_string()
                .contains("must match")
        );
    }

    #[test]
    fn thinking_budget_preparation_preserves_prompts_and_limits_each_pass() {
        for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
            let (frontend, compiler, config) = native(encoder);
            let decoded = decode(
                Protocol::Chat,
                json!({"max_tokens":32,"seed":7,
                "messages":[{"role":"user","content":"Hello"}]}),
                false,
            )
            .unwrap();
            let prepare = |request: &crate::server::inference::Request| {
                crate::server::request::prepare_inference(
                    &frontend, None, &compiler, &config, request, 0, false,
                )
            };
            let plain = prepare(&decoded.request).unwrap();
            assert!(plain.prompt.reasoning_cut.is_none());
            for budget in [16, 32, 64] {
                let mut request = decoded.request.clone();
                request.options.thinking_budget = Some(ThinkingBudget::Required(budget));
                let prepared = prepare(&request).unwrap();
                assert_eq!(prepared.rendered_prompt, plain.rendered_prompt);
                assert_eq!(prepared.prompt.tokens, plain.prompt.tokens);
                assert_eq!(
                    prepared.prompt.message_boundaries,
                    plain.prompt.message_boundaries
                );
                assert_eq!(
                    serde_json::to_value(&prepared.prompt.sampling).unwrap(),
                    serde_json::to_value(&plain.prompt.sampling).unwrap()
                );
                assert_eq!(prepared.prompt.max_new_tokens, budget.min(32) as u32);
                assert_eq!(
                    prepared.prompt.reasoning_cut.as_ref().map(|cut| cut.after),
                    (budget < 32).then_some(16)
                );
                if let Some(cut) = prepared.prompt.reasoning_cut {
                    assert_eq!(frontend.encode("</think>", false).unwrap(), cut.close);
                }
            }
        }
        for (encoder, options) in [
            (PromptEncoder::DeepseekV41, json!({"enable_thinking":false})),
            (PromptEncoder::DeepseekV4, json!({"thinking_mode":"chat"})),
            (PromptEncoder::Jinja, json!({})),
        ] {
            let (frontend, compiler, mut config) = native(encoder);
            if encoder == PromptEncoder::Jinja {
                config.contract.frontend.reasoning = None;
            }
            let mut decoded = decode(
                Protocol::Chat,
                json!({"max_tokens":32,"thinking_token_budget":16,
                "messages":[{"role":"user","content":"Hello"}]}),
                false,
            )
            .unwrap();
            decoded
                .request
                .options
                .template
                .extend(options.as_object().unwrap().clone());
            let prepared = crate::server::request::prepare_inference(
                &frontend,
                None,
                &compiler,
                &config,
                &decoded.request,
                0,
                false,
            )
            .unwrap();
            assert_eq!(
                prepared.output.unwrap().content.start,
                crate::output::tagged::OutputStart::Content
            );
            assert!(prepared.prompt.reasoning_cut.is_none());
            assert_eq!(prepared.prompt.max_new_tokens, 32);
        }
    }

    #[test]
    fn tools_without_parameters_keep_the_empty_object_schema_for_templates_and_deepseek() {
        let template = "{% for m in messages %}{{ m.content }}{% mark %}{% endfor %}{{ tools | tojson }}";
        for encoder in [PromptEncoder::Jinja, PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
            let (frontend, compiler, mut config) = renderer(encoder, Some(template), TemplateEncoding::Text);
            config.contract.frontend.rejected_tokens.clear();
            let render = |parameters: Option<Value>| {
                let mut function = json!({"name":"now","description":"Current time."});
                if let Some(parameters) = parameters {
                    function["parameters"] = parameters;
                }
                let decoded = decode(Protocol::Chat, json!({"messages":[{"role":"user","content":"Time?"}],
                    "tools":[{"type":"function","function":function}]}), false).unwrap();
                crate::server::request::prepare_inference(
                    &frontend, None, &compiler, &config, &decoded.request, 0, false,
                )
                .unwrap()
                .rendered_prompt
            };
            let declared = render(Some(json!({"type":"object","properties":{}})));
            assert_eq!(render(None), declared, "{encoder:?}");
            assert_eq!(render(Some(Value::Null)), declared, "{encoder:?}");
        }
    }

    #[test]
    fn templates_receive_failed_tool_results_with_failure_text() {
        let (frontend, compiler, config) = renderer(PromptEncoder::Jinja, None, TemplateEncoding::Text);
        let render = |result: Value| {
            let decoded = decode(Protocol::Chat, json!({"messages":[{"role":"user","content":"Go"},
                {"role":"assistant","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{}"}}]},
                result]}), false).unwrap();
            crate::server::request::prepare_inference(&frontend, None, &compiler, &config, &decoded.request, 0, false)
                .unwrap()
                .rendered_prompt
        };
        let flagged = render(json!({"role":"tool","tool_call_id":"c","is_error":true,"content":"timeout"}));
        assert!(flagged.contains("<tool>Tool execution failed:\n\ntimeout</tool>"), "{flagged}");
        assert_eq!(render(json!({"role":"tool","tool_call_id":"c",
            "content":[{"type":"tool_error","text":"timeout"}]})), flagged);
        assert!(decode(Protocol::Chat, json!({"messages":[{"role":"tool","tool_call_id":"c",
            "content":[{"type":"text","text":"a"},{"type":"tool_error","text":"b"}]}]}), false).is_err());
        assert!(decode(Protocol::Chat, json!({"messages":[{"role":"tool","tool_call_id":"c","is_error":7,
            "content":[{"type":"tool_error","text":"timeout"}]}]}), false).is_err());
    }

    #[test]
    fn minimal_effort_renders_low_where_the_prompt_format_has_no_minimal_level() {
        let template = "{% for m in messages %}{{ m.content }}{% mark %}{% endfor %}effort={{ reasoning_effort }}";
        for encoder in [PromptEncoder::Jinja, PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
            let (frontend, compiler, mut config) = renderer(encoder, Some(template), TemplateEncoding::Text);
            config.contract.frontend.rejected_tokens.clear();
            let render = |effort: &str| {
                let decoded = decode(Protocol::Responses,
                    json!({"input":"Hello","reasoning":{"effort":effort}}), false).unwrap();
                assert_eq!(decoded.request.options.effort,
                    Some(if effort == "minimal" { Effort::Minimal } else { Effort::Low }));
                crate::server::request::prepare_inference(
                    &frontend, None, &compiler, &config, &decoded.request, 0, false,
                )
                .unwrap()
                .rendered_prompt
            };
            let low = render("low");
            assert_eq!(render("minimal"), low, "{encoder:?}");
            if encoder == PromptEncoder::Jinja {
                assert!(low.ends_with("effort=low"));
            }
        }
    }

    #[test]
    fn thinking_budget_keeps_messages_advisory_on_unsupported_formats() {
        for close in [None, Some("</think>extra")] {
            let (frontend, compiler, mut config) = native(PromptEncoder::DeepseekV41);
            if let Some(close) = close {
                config.contract.frontend.reasoning.as_mut().unwrap().close = close.into();
            } else {
                config.contract.frontend.reasoning = None;
            }
            let mut body = json!({"max_tokens":32,"messages":[{"role":"user","content":"Hello"}],
                "thinking":{"type":"enabled","budget_tokens":16}});
            for explicit in [false, true] {
                if explicit {
                    body["thinking_token_budget"] = json!(16);
                }
                let decoded = decode(Protocol::Messages, body.clone(), false).unwrap();
                assert_eq!(decoded.request.options.effort, Some(Effort::Low));
                let prepared = crate::server::request::prepare_inference(
                    &frontend,
                    None,
                    &compiler,
                    &config,
                    &decoded.request,
                    0,
                    false,
                );
                if explicit && close.is_some() {
                    assert!(
                        prepared
                            .err()
                            .unwrap()
                            .to_string()
                            .contains("thinking_token_budget is not supported")
                    );
                } else {
                    let prepared = prepared.unwrap();
                    assert!(prepared.prompt.reasoning_cut.is_none());
                    assert_eq!(prepared.prompt.max_new_tokens, 32);
                }
            }
        }
    }

    #[test]
    fn anthropic_thinking_budget_maps_to_native_effort_without_continuation() {
        for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
            let (frontend, compiler, config) = native(encoder);
            let decoded = decode(
                Protocol::Messages,
                json!({"model":config.model_id,"max_tokens":32,
                "thinking":{"type":"enabled","budget_tokens":4000},
                "messages":[{"role":"user","content":"Hello"}]}),
                false,
            )
            .unwrap();
            let prepared = crate::server::request::prepare_inference(
                &frontend,
                None,
                &compiler,
                &config,
                &decoded.request,
                0,
                false,
            )
            .unwrap();
            assert_eq!(
                decoded.request.options.thinking_budget,
                Some(ThinkingBudget::Advisory(4000))
            );
            assert!(prepared.rendered_prompt.ends_with("<｜Assistant｜><think>"));
            assert_eq!(
                prepared.output.unwrap().content.start,
                crate::output::tagged::OutputStart::Reasoning
            );
        }
    }

    fn tml_frontend(include_image_pad: bool) -> Frontend {
        let mut alphabet: Vec<_> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
            .into_iter()
            .collect();
        alphabet.sort_unstable();
        let vocabulary = alphabet
            .into_iter()
            .enumerate()
            .map(|(id, c)| (c.to_string(), id as u32))
            .collect::<tokenizers::models::bpe::Vocab>();
        let model = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocabulary, vec![])
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, true, false),
        ));
        tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        let mut markers: Vec<&str> = crate::output::tml::CONTROL_MARKERS.to_vec();
        if include_image_pad {
            markers.push("<|image_pad|>");
        }
        tokenizer
            .add_special_tokens(markers.into_iter().map(|s| AddedToken::from(s, true)))
            .unwrap();
        let eos = tokenizer
            .token_to_id("<|content_model_end_sampling|>")
            .unwrap();
        let bytes = tokenizer.to_string(false).unwrap();
        let path = std::env::temp_dir().join(format!(
            "flare-tml-fixture-{}-{:?}-{}.json",
            std::process::id(),
            std::thread::current().id(),
            include_image_pad
        ));
        std::fs::write(&path, &bytes).unwrap();
        let mut settings_json = json!({
            "tokenizer": {},
            "eos_token_ids": [eos],
            "prompt_encoder": i32::from(PromptEncoder::TmlV0),
        });
        if include_image_pad {
            settings_json["image_placeholder_token_id"] =
                json!(tokenizer.token_to_id("<|image_pad|>").unwrap());
        }
        let settings: FrontendSettings = serde_json::from_value(settings_json).unwrap();
        let frontend = Frontend::load_with_settings(
            FrontendAssets {
                tokenizer: Asset {
                    path: path.clone(),
                    sha256: format!("{:x}", Sha256::digest(bytes.as_bytes())),
                    range: None,
                },
                tokens: TokenizerSettings::default(),
                chat_template: None,
            },
            Default::default(),
            &settings,
        )
        .unwrap();
        std::fs::remove_file(path).unwrap();
        frontend
    }

    #[test]
    fn tml_content_headers_thinking_budget_prepares_close_and_optional_text_frame_tail() {
        let frontend = tml_frontend(false);
        let eos = frontend
            .tokenizer()
            .token_to_id("<|content_model_end_sampling|>")
            .unwrap();
        let end_message = frontend.tokenizer().token_to_id("<|end_message|>").unwrap();
        let model_tok = frontend
            .tokenizer()
            .token_to_id("<|message_model|>")
            .unwrap();
        let text_tok = frontend
            .tokenizer()
            .token_to_id("<|content_text|>")
            .unwrap();
        let mut config =
            crate::frontend::test_support::model_config(crate::model::testing::metadata());
        config.contract.vocabulary = frontend.tokenizer().get_vocab_size(true);
        config.contract.input_vocabulary = config.contract.vocabulary;
        let contracts_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/support/contracts/inkling2_frontend.json");
        let contracts: Value =
            serde_json::from_slice(&std::fs::read(contracts_path).unwrap()).unwrap();
        config.contract.frontend = serde_json::from_value(contracts["text"].clone()).unwrap();
        config.eos_token_ids = vec![eos];
        let compiler = GrammarCompiler::new(
            frontend.tokenizer(),
            config.contract.vocabulary,
            &config.eos_token_ids,
            &crate::model::reasoning_delimiter_tokens(&frontend, &config.contract.frontend)
                .unwrap(),
        )
        .unwrap();
        let prepare = |protocol: Protocol, body: Value| {
            let decoded = decode(protocol, body, false).unwrap();
            crate::server::request::prepare_inference(
                &frontend,
                None,
                &compiler,
                &config,
                &decoded.request,
                0,
                false,
            )
            .unwrap()
        };

        // Omitting thinking_token_budget (including effort=none / enable_thinking=false) leaves output uncapped.
        for body in [
            json!({"max_tokens": 32, "messages": [{"role": "user", "content": "Hi"}]}),
            json!({"max_tokens": 32, "reasoning_effort": "none", "messages": [{"role": "user", "content": "Hi"}]}),
            json!({"max_tokens": 32, "chat_template_kwargs": {"enable_thinking": false}, "messages": [{"role": "user", "content": "Hi"}]}),
        ] {
            let prepared = prepare(Protocol::Chat, body);
            assert!(prepared.prompt.reasoning_cut.is_none());
            assert_eq!(prepared.prompt.max_new_tokens, 32);
        }

        // Plain Chat request with after >= 4 attaches close=[<|end_message|>, <|message_model|>, <|content_text|>].
        let prepared = prepare(
            Protocol::Chat,
            json!({"max_tokens": 32, "thinking_token_budget": 16, "messages": [{"role": "user", "content": "Hi"}]}),
        );
        let cut = prepared.prompt.reasoning_cut.as_ref().unwrap();
        assert_eq!(prepared.prompt.max_new_tokens, 16);
        assert_eq!(cut.close, vec![end_message, model_tok, text_tok]);
        assert_eq!(cut.after, 16);

        // Tight remaining capacity (after <= 3) emits only <|end_message|> so a partial frame header is never injected.
        for budget in [29u32, 30, 31] {
            let prepared = prepare(
                Protocol::Chat,
                json!({"max_tokens": 32, "thinking_token_budget": budget, "messages": [{"role": "user", "content": "Hi"}]}),
            );
            let cut = prepared.prompt.reasoning_cut.as_ref().unwrap();
            assert_eq!(cut.close, vec![end_message], "budget={budget}");
            assert_eq!(cut.after, 32 - budget);
        }

        // Active tools emit only <|end_message|> so tool frames stay valid; tool_choice=none restores the text frame opener.
        let tools = json!([{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]);
        let with_tools = prepare(
            Protocol::Chat,
            json!({"max_tokens": 32, "thinking_token_budget": 16, "tools": tools, "messages": [{"role": "user", "content": "Hi"}]}),
        );
        let cut = with_tools.prompt.reasoning_cut.as_ref().unwrap();
        assert_eq!(cut.close, vec![end_message]);

        let tools_disabled = prepare(
            Protocol::Chat,
            json!({"max_tokens": 32, "thinking_token_budget": 16, "tools": tools, "tool_choice": "none", "messages": [{"role": "user", "content": "Hi"}]}),
        );
        assert_eq!(
            tools_disabled.prompt.reasoning_cut.as_ref().unwrap().close,
            vec![end_message, model_tok, text_tok]
        );

        // Structured output grammar emits only <|end_message|>.
        let with_grammar = prepare(
            Protocol::Chat,
            json!({"max_tokens": 32, "thinking_token_budget": 16, "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": "Hi"}]}),
        );
        assert!(with_grammar.prompt.grammar.is_some());
        assert_eq!(
            with_grammar.prompt.reasoning_cut.as_ref().unwrap().close,
            vec![end_message]
        );

        // Messages thinking.budget_tokens arms the same ContentHeaders cut.
        let messages = prepare(
            Protocol::Messages,
            json!({"max_tokens": 32, "thinking": {"type": "enabled", "budget_tokens": 16}, "messages": [{"role": "user", "content": "Hi"}]}),
        );
        let cut = messages.prompt.reasoning_cut.as_ref().unwrap();
        assert_eq!(cut.close, vec![end_message, model_tok, text_tok]);
        assert_eq!(cut.after, 16);
    }

    #[test]
    fn responses_tool_result_is_error_matches_chat_and_messages_across_prompt_encoders() {
        let tml_frontend = tml_frontend(true);
        let jinja_template = concat!(
            "{% for m in messages %}<{{ m.role }}>",
            "{% if m.content is string %}{{ m.content }}{% else %}",
            "{% for block in m.content %}",
            "{% if block.type == 'image_url' %}<｜deepseek_image｜>{% else %}{{ block.text }}{% endif %}",
            "{% if not loop.last %}{{ '\\n\\n' }}{% endif %}{% endfor %}{% endif %}",
            "</{{ m.role }}>{% mark %}{% endfor %}<assistant>"
        );
        let frontends = [
            (
                PromptEncoder::Jinja,
                renderer(PromptEncoder::Jinja, Some(jinja_template), TemplateEncoding::Text).0,
            ),
            (PromptEncoder::DeepseekV4, native(PromptEncoder::DeepseekV4).0),
            (PromptEncoder::DeepseekV41, native(PromptEncoder::DeepseekV41).0),
            (PromptEncoder::TmlV0, tml_frontend),
        ];
        let image_url = "data:image/png;base64,AA==";

        for (encoder, frontend) in &frontends {
            for multimodal in [false, true] {
                for is_error in [false, true] {
                    let chat_content = if multimodal {
                        json!([
                            {"type": "text", "text": "disk full"},
                            {"type": "image_url", "image_url": {"url": image_url}}
                        ])
                    } else {
                        json!("disk full")
                    };
                    let msg_content = if multimodal {
                        json!([
                            {"type": "text", "text": "disk full"},
                            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}
                        ])
                    } else {
                        json!("disk full")
                    };
                    let resp_output = if multimodal {
                        json!([
                            {"type": "input_text", "text": "disk full"},
                            {"type": "input_image", "image_url": image_url}
                        ])
                    } else {
                        json!("disk full")
                    };

                    let render = |protocol: Protocol, body: Value| {
                        let decoded = decode(protocol, body, false).unwrap();
                        let (normalized, _, options) =
                            crate::server::request::template_inputs(frontend, &decoded.request, 0)
                                .unwrap();
                        frontend.render_chat(&normalized, &options).unwrap()
                    };

                    let chat = render(
                        Protocol::Chat,
                        json!({
                            "messages": [
                                {"role": "user", "content": "Run"},
                                {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "exec", "arguments": "{}"}}]},
                                {"role": "tool", "tool_call_id": "c1", "is_error": is_error, "content": chat_content}
                            ]
                        }),
                    );
                    let messages = render(
                        Protocol::Messages,
                        json!({
                            "max_tokens": 8,
                            "messages": [
                                {"role": "user", "content": "Run"},
                                {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "exec", "input": {}}]},
                                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "is_error": is_error, "content": msg_content}]}
                            ]
                        }),
                    );

                    for kind in ["function_call_output", "custom_tool_call_output"] {
                        let responses = render(
                            Protocol::Responses,
                            json!({
                                "input": [
                                    {"role": "user", "content": "Run"},
                                    {"type": "function_call", "call_id": "c1", "name": "exec", "arguments": "{}"},
                                    {"type": kind, "call_id": "c1", "is_error": is_error, "output": resp_output}
                                ]
                            }),
                        );
                        assert_eq!(
                            responses.text, chat.text,
                            "{encoder:?} {kind} multimodal={multimodal} is_error={is_error}"
                        );
                        assert_eq!(responses.token_ids, chat.token_ids);
                        assert_eq!(responses.image_sources, chat.image_sources);
                        assert_eq!(responses.text, messages.text);
                        assert_eq!(responses.token_ids, messages.token_ids);
                        assert_eq!(responses.image_sources, messages.image_sources);

                        if multimodal {
                            assert_eq!(responses.image_sources, vec![image_url]);
                        } else {
                            assert!(responses.image_sources.is_empty());
                        }
                        if *encoder == PromptEncoder::TmlV0 {
                            assert_eq!(
                                responses.text.contains("<|content_tool_error|>"),
                                is_error,
                                "{}",
                                responses.text
                            );
                            assert!(!responses.text.contains("Tool execution failed:"));
                        } else {
                            assert_eq!(
                                responses.text.contains("Tool execution failed:"),
                                is_error,
                                "{encoder:?}: {}",
                                responses.text
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn chat_preserves_assistant_reasoning_aliases_across_jinja_and_native_encoders() {
        let jinja_template = "{% for m in messages %}{% if m.reasoning_content is defined %}<think>{{ m.reasoning_content }}</think>{% endif %}{{ m.content }}{% mark %}{% endfor %}";
        let (jinja_frontend, jinja_compiler, mut jinja_config) = renderer(
            PromptEncoder::Jinja,
            Some(jinja_template),
            TemplateEncoding::Text,
        );
        jinja_config.contract.frontend.rejected_tokens.clear();
        let (ds_frontend, ds_compiler, ds_config) = native(PromptEncoder::DeepseekV41);

        let render = |frontend: &Frontend,
                      compiler: &GrammarCompiler,
                      config: &crate::server::ModelConfig,
                      assistant: Value| {
            let decoded = decode(
                Protocol::Chat,
                json!({
                    "tools": [{
                        "type": "function",
                        "function": {
                            "name": "grep",
                            "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}}
                        }
                    }],
                    "messages": [
                        {"role": "user", "content": "Find the bug."},
                        assistant,
                        {"role": "tool", "tool_call_id": "call_1", "content": "line 42"}
                    ]
                }),
                false,
            )
            .unwrap();
            crate::server::request::prepare_inference(
                frontend, None, compiler, config, &decoded.request, 0, false,
            )
            .unwrap()
            .rendered_prompt
        };

        for (frontend, compiler, config) in [
            (&jinja_frontend, &jinja_compiler, &jinja_config),
            (&ds_frontend, &ds_compiler, &ds_config),
        ] {
            let base = || {
                json!({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "grep", "arguments": "{\"pattern\":\"bug\"}"}
                    }]
                })
            };
            let mut canonical_msg = base();
            canonical_msg["reasoning_content"] = json!("Inspect callers first.");
            let canonical = render(frontend, compiler, config, canonical_msg);
            assert!(canonical.contains("<think>Inspect callers first.</think>"));

            for alias in ["thinking", "reasoning"] {
                let mut msg = base();
                msg[alias] = json!("Inspect callers first.");
                assert_eq!(render(frontend, compiler, config, msg), canonical, "{alias}");

                // Null primary field falls through to the alias.
                let mut null_primary = base();
                null_primary["reasoning_content"] = Value::Null;
                null_primary[alias] = json!("Inspect callers first.");
                assert_eq!(
                    render(frontend, compiler, config, null_primary),
                    canonical,
                    "null primary -> {alias}"
                );
            }

            // Explicit reasoning_content takes precedence over aliases.
            let mut both = base();
            both["reasoning_content"] = json!("Inspect callers first.");
            both["reasoning"] = json!("Ignored fallback.");
            assert_eq!(render(frontend, compiler, config, both), canonical);
        }

        // Non-string alias values on assistant messages are rejected with the offending field name.
        for key in ["reasoning_content", "thinking", "reasoning"] {
            let mut msg = json!({"role": "assistant", "content": "ok"});
            msg[key] = json!(123);
            let err = decode(Protocol::Chat, json!({"messages": [msg]}), false)
                .err()
                .unwrap()
                .to_string();
            assert!(err.contains(key), "{key}: {err}");
        }

        // Generic `thinking` and `reasoning` keys on non-assistant roles do not inject Part::Reasoning.
        let decoded = decode(
            Protocol::Chat,
            json!({
                "messages": [
                    {"role": "user", "content": "Run", "thinking": "ignored", "reasoning": 42},
                    {"role": "assistant", "content": "", "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "grep", "arguments": "{}"}
                    }]},
                    {"role": "tool", "tool_call_id": "call_1", "content": "ok", "thinking": "meta", "reasoning": {"nested": true}}
                ]
            }),
            false,
        )
        .unwrap();
        let Input::Conversation(messages) = decoded.request.input else {
            panic!("expected chat messages");
        };
        assert!(
            !messages[0]
                .parts
                .iter()
                .any(|p| matches!(p, Part::Reasoning(_)))
        );
        assert!(
            !messages[2]
                .parts
                .iter()
                .any(|p| matches!(p, Part::Reasoning(_)))
        );
    }

    #[test]
    fn chat_normalizes_reasoning_effort_across_glm_qwen_tml_and_deepseek() {
        // 1. GLM-style fallback template (`['low', 'high'] else 'max'`).
        let glm_template = concat!(
            "{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort in ['low', 'high'] else 'max' -%}",
            "effort={{ eff }};think={% if enable_thinking is defined and not enable_thinking %}false{% else %}true{% endif %};",
            "{% for m in messages %}{{ m.content }}{% mark %}{% endfor %}"
        );
        let (glm_frontend, glm_compiler, mut glm_config) = renderer(
            PromptEncoder::Jinja,
            Some(glm_template),
            TemplateEncoding::Text,
        );
        glm_config.contract.frontend.rejected_tokens.clear();

        let prepare_jinja = |frontend: &Frontend,
                             compiler: &GrammarCompiler,
                             config: &crate::server::ModelConfig,
                             extra: Value| {
            let mut body = json!({"messages": [{"role": "user", "content": "Hello"}]});
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let decoded = decode(Protocol::Chat, body, false).unwrap();
            crate::server::request::prepare_inference(
                frontend, None, compiler, config, &decoded.request, 0, false,
            )
            .unwrap()
            .rendered_prompt
        };

        assert!(prepare_jinja(&glm_frontend, &glm_compiler, &glm_config, json!({})).starts_with("effort=max;think=true;"));
        assert!(prepare_jinja(&glm_frontend, &glm_compiler, &glm_config, json!({"reasoning_effort": "low"})).starts_with("effort=low;"));
        assert!(prepare_jinja(&glm_frontend, &glm_compiler, &glm_config, json!({"reasoning_effort": "minimal"})).starts_with("effort=low;"));
        assert!(prepare_jinja(&glm_frontend, &glm_compiler, &glm_config, json!({"reasoning_effort": "medium"})).starts_with("effort=high;"));
        assert!(prepare_jinja(&glm_frontend, &glm_compiler, &glm_config, json!({"reasoning_effort": "high"})).starts_with("effort=high;"));
        assert!(prepare_jinja(&glm_frontend, &glm_compiler, &glm_config, json!({"reasoning_effort": "xhigh"})).starts_with("effort=max;"));
        assert!(prepare_jinja(&glm_frontend, &glm_compiler, &glm_config, json!({"reasoning_effort": "max"})).starts_with("effort=max;"));
        assert!(prepare_jinja(&glm_frontend, &glm_compiler, &glm_config, json!({"reasoning_effort": "none"})).starts_with("effort=max;think=false;"));
        assert!(
            prepare_jinja(&glm_frontend, &glm_compiler, &glm_config, json!({"reasoning_effort": "none", "enable_thinking": true}))
                .starts_with("effort=max;think=true;")
        );
        assert!(
            prepare_jinja(&glm_frontend, &glm_compiler, &glm_config, json!({
                "reasoning_effort": "none",
                "chat_template_kwargs": {"enable_thinking": true}
            }))
            .starts_with("effort=max;think=true;")
        );

        // Nested OpenAI/Responses-style reasoning.effort works on Chat Completions when top-level is absent or null.
        assert!(prepare_jinja(&glm_frontend, &glm_compiler, &glm_config, json!({"reasoning": {"effort": "low"}})).starts_with("effort=low;"));
        assert!(prepare_jinja(&glm_frontend, &glm_compiler, &glm_config, json!({"reasoning": {"effort": "minimal"}})).starts_with("effort=low;"));
        assert!(prepare_jinja(&glm_frontend, &glm_compiler, &glm_config, json!({"reasoning": {"effort": "medium"}})).starts_with("effort=high;"));
        assert!(prepare_jinja(&glm_frontend, &glm_compiler, &glm_config, json!({"reasoning": {"effort": "high"}})).starts_with("effort=high;"));
        assert!(prepare_jinja(&glm_frontend, &glm_compiler, &glm_config, json!({"reasoning": {"effort": "max"}})).starts_with("effort=max;"));
        assert!(
            prepare_jinja(&glm_frontend, &glm_compiler, &glm_config, json!({"reasoning": {"effort": "none"}}))
                .starts_with("effort=max;think=false;")
        );
        assert!(
            prepare_jinja(&glm_frontend, &glm_compiler, &glm_config, json!({"reasoning_effort": null, "reasoning": {"effort": "high"}}))
                .starts_with("effort=high;")
        );
        assert!(
            prepare_jinja(&glm_frontend, &glm_compiler, &glm_config, json!({"reasoning_effort": "low", "reasoning": {"effort": "high"}}))
                .starts_with("effort=low;")
        );
        assert!(
            prepare_jinja(&glm_frontend, &glm_compiler, &glm_config, json!({
                "reasoning": {"effort": "high"},
                "chat_template_kwargs": {"reasoning_effort": "low"}
            }))
            .starts_with("effort=low;")
        );

        for bad in [json!("bogus"), json!(50)] {
            assert!(
                decode(
                    Protocol::Chat,
                    json!({"messages": [{"role": "user", "content": "Hi"}], "reasoning": {"effort": bad}}),
                    false,
                )
                .is_err()
            );
        }

        // 2. Qwen3.8-style strict Jinja template accepting only `low`, `medium`, `xhigh`.
        let qwen_template = concat!(
            "{%- set eff = reasoning_effort | default('xhigh') -%}",
            "{%- if eff not in ['low', 'medium', 'xhigh'] -%}{{ raise_exception('Unexpected reasoning effort ' ~ eff) }}{%- endif -%}",
            "effort={{ eff }};think={% if enable_thinking is defined and not enable_thinking %}false{% else %}true{% endif %};",
            "{% for m in messages %}{{ m.content }}{% mark %}{% endfor %}"
        );
        let (qwen_frontend, qwen_compiler, mut qwen_config) = renderer(
            PromptEncoder::Jinja,
            Some(qwen_template),
            TemplateEncoding::Text,
        );
        qwen_config.contract.frontend.rejected_tokens.clear();
        assert!(prepare_jinja(&qwen_frontend, &qwen_compiler, &qwen_config, json!({"reasoning_effort": "minimal"})).starts_with("effort=low;"));
        assert!(prepare_jinja(&qwen_frontend, &qwen_compiler, &qwen_config, json!({"reasoning_effort": "low"})).starts_with("effort=low;"));
        assert!(prepare_jinja(&qwen_frontend, &qwen_compiler, &qwen_config, json!({"reasoning_effort": "medium"})).starts_with("effort=medium;"));
        assert!(prepare_jinja(&qwen_frontend, &qwen_compiler, &qwen_config, json!({"reasoning_effort": "high"})).starts_with("effort=medium;"));
        assert!(prepare_jinja(&qwen_frontend, &qwen_compiler, &qwen_config, json!({"reasoning_effort": "xhigh"})).starts_with("effort=xhigh;"));
        assert!(prepare_jinja(&qwen_frontend, &qwen_compiler, &qwen_config, json!({"reasoning_effort": "max"})).starts_with("effort=xhigh;"));
        assert!(prepare_jinja(&qwen_frontend, &qwen_compiler, &qwen_config, json!({"reasoning_effort": "none"})).starts_with("effort=xhigh;think=false;"));

        // 3. TMLv0 (`Inkling 2`): Chat `medium` preserves native `0.7` while Responses `medium` stays `0.9`.
        let tml_frontend = tml_frontend(false);
        let mut tml_config =
            crate::frontend::test_support::model_config(crate::model::testing::metadata());
        tml_config.contract.vocabulary = tml_frontend.tokenizer().get_vocab_size(true);
        tml_config.contract.input_vocabulary = tml_config.contract.vocabulary;
        let contracts_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/support/contracts/inkling2_frontend.json");
        let contracts: Value =
            serde_json::from_slice(&std::fs::read(contracts_path).unwrap()).unwrap();
        tml_config.contract.frontend = serde_json::from_value(contracts["text"].clone()).unwrap();
        tml_config.eos_token_ids = vec![
            tml_frontend
                .tokenizer()
                .token_to_id("<|content_model_end_sampling|>")
                .unwrap(),
        ];
        let tml_compiler = GrammarCompiler::new(
            tml_frontend.tokenizer(),
            tml_config.contract.vocabulary,
            &tml_config.eos_token_ids,
            &crate::model::reasoning_delimiter_tokens(&tml_frontend, &tml_config.contract.frontend)
                .unwrap(),
        )
        .unwrap();
        let prepare_tml = |protocol: Protocol, body: Value| {
            let decoded = decode(protocol, body, false).unwrap();
            crate::server::request::prepare_inference(
                &tml_frontend, None, &tml_compiler, &tml_config, &decoded.request, 0, false,
            )
            .unwrap()
            .rendered_prompt
        };
        let chat_tml = |extra: Value| {
            let mut body = json!({"messages": [{"role": "user", "content": "Hello"}]});
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            prepare_tml(Protocol::Chat, body)
        };
        assert_eq!(chat_tml(json!({"reasoning_effort": "none"})), chat_tml(json!({"reasoning_effort": 0})));
        assert_eq!(chat_tml(json!({"reasoning_effort": "minimal"})), chat_tml(json!({"reasoning_effort": 0.1})));
        assert_eq!(chat_tml(json!({"reasoning_effort": "low"})), chat_tml(json!({"reasoning_effort": 0.2})));
        assert_eq!(chat_tml(json!({"reasoning_effort": "medium"})), chat_tml(json!({"reasoning_effort": 0.7})));
        assert_eq!(chat_tml(json!({"reasoning_effort": "high"})), chat_tml(json!({"reasoning_effort": 0.9})));
        assert_eq!(chat_tml(json!({"reasoning_effort": "xhigh"})), chat_tml(json!({"reasoning_effort": 0.99})));
        assert_eq!(chat_tml(json!({"reasoning_effort": "max"})), chat_tml(json!({"reasoning_effort": 0.99})));
        assert_eq!(
            prepare_tml(
                Protocol::Responses,
                json!({"input": "Hello", "reasoning": {"effort": "medium"}})
            ),
            chat_tml(json!({"reasoning_effort": 0.9}))
        );

        // 4. DeepSeek-V4.1 native encoder accepts normalized efforts, nested reasoning.effort, and numeric scores.
        let (ds_frontend, ds_compiler, ds_config) = native(PromptEncoder::DeepseekV41);
        let prepare_ds = |extra: Value| {
            let mut body = json!({"messages": [{"role": "user", "content": "Hello"}]});
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let decoded = decode(Protocol::Chat, body, false).unwrap();
            crate::server::request::prepare_inference(
                &ds_frontend, None, &ds_compiler, &ds_config, &decoded.request, 0, false,
            )
            .unwrap()
            .rendered_prompt
        };
        let ds_none = prepare_ds(json!({"reasoning_effort": "none"}));
        assert!(!ds_none.ends_with("<think>"));
        assert_eq!(prepare_ds(json!({"reasoning": {"effort": "none"}})), ds_none);
        let ds_low = prepare_ds(json!({"reasoning_effort": "low"}));
        assert_eq!(prepare_ds(json!({"reasoning_effort": "minimal"})), ds_low);
        assert_eq!(prepare_ds(json!({"reasoning": {"effort": "minimal"}})), ds_low);
        assert_eq!(prepare_ds(json!({"reasoning_effort": 50})), ds_low);
        let ds_high = prepare_ds(json!({"reasoning_effort": "high"}));
        assert_eq!(prepare_ds(json!({"reasoning_effort": "medium"})), ds_high);
        assert_eq!(prepare_ds(json!({"reasoning": {"effort": "medium"}})), ds_high);
        assert_eq!(prepare_ds(json!({"reasoning": {"effort": "high"}})), ds_high);
        let ds_xhigh = prepare_ds(json!({"reasoning_effort": "xhigh"}));
        assert!(ds_xhigh.contains("Reasoning Effort: 75"));
        let ds_max = prepare_ds(json!({"reasoning_effort": "max"}));
        assert!(ds_max.contains("Reasoning Effort: 100"));
        assert_eq!(prepare_ds(json!({"reasoning": {"effort": "xhigh"}})), ds_max);
        assert_eq!(prepare_ds(json!({"reasoning": {"effort": "max"}})), ds_max);
    }

    #[test]
    fn string_stops_are_allowed_with_grammars_while_token_stops_remain_rejected() {
        let (frontend, compiler, config) = native(PromptEncoder::DeepseekV41);
        let prepare = |body: Value| {
            let decoded = decode(Protocol::Chat, body, false)?;
            crate::server::request::prepare_inference(
                &frontend,
                None,
                &compiler,
                &config,
                &decoded.request,
                0,
                false,
            )
        };
        let schema = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {"type": "object", "properties": {"v": {"type": "string"}}, "required": ["v"]}
            }
        });
        let prepared = prepare(json!({
            "messages": [{"role": "user", "content": "Hello"}],
            "response_format": schema,
            "stop": ["}"]
        }))
        .unwrap();
        assert!(prepared.prompt.grammar.is_some());
        assert_eq!(prepared.prompt.stop_strings, vec!["}"]);

        let strict_tool = prepare(json!({
            "messages": [{"role": "user", "content": "Hello"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "lookup",
                    "strict": true,
                    "parameters": {
                        "type": "object",
                        "properties": {"q": {"type": "string"}},
                        "required": ["q"],
                        "additionalProperties": false
                    }
                }
            }],
            "stop": ["DONE"]
        }))
        .unwrap();
        assert!(strict_tool.prompt.grammar.is_some());
        assert_eq!(strict_tool.prompt.stop_strings, vec!["DONE"]);

        let token_stop_err = prepare(json!({
            "messages": [{"role": "user", "content": "Hello"}],
            "response_format": schema,
            "stop_token_ids": [1]
        }))
        .err()
        .unwrap();
        assert!(
            token_stop_err
                .to_string()
                .contains("structured output cannot be combined with custom token stops"),
            "{token_stop_err}"
        );

        let mixed_stop_err = prepare(json!({
            "messages": [{"role": "user", "content": "Hello"}],
            "response_format": schema,
            "stop": ["}"],
            "stop_token_ids": [1]
        }))
        .err()
        .unwrap();
        assert!(
            mixed_stop_err
                .to_string()
                .contains("stop cannot be combined with stop_token_ids or stop_token_sequences"),
            "{mixed_stop_err}"
        );
    }

    #[test]
    fn responses_agent_message_decodes_plaintext_as_user_and_rejects_encrypted() {
        let payload = "Message Type: NEW_TASK\nTask name: /root/worker\nSender: /root\nPayload:\nInspect helios/src/server/protocol/decode.rs.";
        let decoded = decode(
            Protocol::Responses,
            json!({
                "instructions": "You are a subagent.",
                "input": [
                    {"role": "assistant", "content": [{"type": "output_text", "text": "Ready."}]},
                    {
                        "type": "agent_message",
                        "id": "amsg_1",
                        "author": "/root",
                        "recipient": "/root/worker",
                        "content": [{"type": "input_text", "text": payload}],
                        "internal_chat_message_metadata_passthrough": {"turn_id": "turn_1"}
                    },
                    {
                        "type": "agent_message",
                        "author": "/root/worker",
                        "recipient": "/root",
                        "content": [
                            {"type": "input_text", "text": "Part 1. "},
                            {"type": "input_text", "text": "Part 2."}
                        ]
                    },
                    {
                        "type": "agent_message",
                        "content": "Plain shorthand"
                    }
                ]
            }),
            false,
        )
        .unwrap();
        let Input::Conversation(messages) = &decoded.request.input else {
            panic!("expected conversation input");
        };
        assert_eq!(messages.len(), 5);
        assert_eq!(messages[0].role, Role::System);
        assert_eq!(messages[1].role, Role::Assistant);
        assert_eq!(messages[2].role, Role::User);
        assert_eq!(messages[2].parts, vec![Part::Text(payload.into())]);
        assert_eq!(messages[3].role, Role::User);
        assert_eq!(
            messages[3].parts,
            vec![Part::Text("Part 1. ".into()), Part::Text("Part 2.".into())]
        );
        assert_eq!(messages[4].role, Role::User);
        assert_eq!(messages[4].parts, vec![Part::Text("Plain shorthand".into())]);

        let (frontend, compiler, config) = native(PromptEncoder::DeepseekV41);
        let prepared = crate::server::request::prepare_inference(
            &frontend,
            None,
            &compiler,
            &config,
            &decoded.request,
            0,
            false,
        )
        .unwrap();
        assert!(!prepared.prompt.tokens.is_empty());

        for encrypted_item in [
            json!({
                "type": "agent_message",
                "author": "/root",
                "recipient": "/root/worker",
                "content": [
                    {"type": "input_text", "text": "Message Type: NEW_TASK\nPayload:\n"},
                    {"type": "encrypted_content", "encrypted_content": "opaque"}
                ]
            }),
            json!({
                "type": "agent_message",
                "content": [{"type": "encrypted_content", "encrypted_content": "opaque"}]
            }),
            json!({
                "type": "agent_message",
                "content": [{"type": "input_text", "text": "plain"}],
                "encrypted_content": "opaque"
            }),
        ] {
            let err = decode(
                Protocol::Responses,
                json!({"input": [encrypted_item]}),
                false,
            )
            .err()
            .unwrap();
            assert!(
                matches!(err, crate::Error::Admission(crate::AdmissionError::Feature(_))),
                "expected unsupported feature error, got {err:?}"
            );
            assert!(
                err.to_string()
                    .contains("encrypted agent_message content cannot be rendered"),
                "{err}"
            );
        }

        for (bad_item, expected) in [
            (
                json!({"type": "agent_message", "author": 42, "content": "hi"}),
                "author must be a string",
            ),
            (
                json!({"type": "agent_message", "recipient": ["worker"], "content": "hi"}),
                "recipient must be a string",
            ),
            (
                json!({"type": "agent_message", "content": 123}),
                "content must be text or an array",
            ),
        ] {
            let err = decode(Protocol::Responses, json!({"input": [bad_item]}), false)
                .err()
                .unwrap();
            assert!(
                !matches!(err, crate::Error::Admission(crate::AdmissionError::Feature(_))),
                "expected invalid request error, got {err:?}"
            );
            assert!(err.to_string().contains(expected), "{err}");
        }
    }

    #[test]
    fn zero_clone_decode_preserves_role_token_sampling_and_edge_case_parity() {
        // 1. parse_role parity with serde_json::from_value::<Role>.
        for val in [
            json!("system"),
            json!("developer"),
            json!("user"),
            json!("assistant"),
            json!("tool"),
            json!("USER"),
            json!("function"),
            json!(""),
            json!(null),
            json!(1),
            json!([]),
        ] {
            let expected: Option<Role> = serde_json::from_value(val.clone()).ok();
            assert_eq!(parse_role(Some(&val)), expected, "role mismatch for {val}");
        }
        assert_eq!(parse_role(None), None);

        // 2. parse_u32_tokens parity with serde_json::from_value::<Vec<u32>>.
        for val in [
            json!([0, 1, 4294967295u64]),
            json!([1, -1]),
            json!([1, 4294967296u64]),
            json!([1, 1.0]),
            json!([1, "1"]),
            json!([null]),
        ] {
            let expected: Option<Vec<u32>> = serde_json::from_value(val.clone()).ok();
            assert_eq!(
                parse_u32_tokens(val.as_array().unwrap()),
                expected,
                "token mismatch for {val}"
            );
        }

        // 3. Sampling errors, null template keys, null metadata, output_config schema + effort.
        let bad_sampling = decode(
            Protocol::Chat,
            json!({"messages":[{"role":"user","content":"hi"}],"temperature":"hot"}),
            false,
        )
        .err()
        .unwrap();
        assert!(
            bad_sampling.to_string().contains("invalid sampling options"),
            "{bad_sampling}"
        );

        let chat = decode(
            Protocol::Chat,
            json!({
                "messages": [
                    {"role":"user","content":"hi"},
                    {"role":"assistant","reasoning_content":"think","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}]},
                    {"role":"tool","tool_call_id":"c1","content":[{"type":"tool_error","text":"boom"}]}
                ],
                "tools": [{"type":"function","function":{"name":"f","description":"desc","parameters":{"type":"object","properties":{"x":{"type":"integer"}}}}}],
                "response_format": {"type":"json_schema","json_schema":{"name":"s","schema":{"type":"object"}}},
                "documents": null,
                "metadata": null,
                "chat_template_kwargs": {"custom_flag": true}
            }),
            false,
        )
        .unwrap();
        assert_eq!(chat.metadata, Value::Null);
        assert_eq!(chat.request.options.template.get("documents"), Some(&Value::Null));
        assert_eq!(
            chat.request.options.template.get("custom_flag"),
            Some(&json!(true))
        );
        assert_eq!(
            chat.request.options.constraint,
            Some(Constraint::Json(json!({"type":"object"})))
        );
        assert_eq!(chat.request.tools[0].name, "f");
        assert_eq!(chat.request.tools[0].description, "desc");
        assert!(chat.request.tools[0].declared_parameters);

        // Messages: output_config holds BOTH format.schema and effort simultaneously.
        let msg = decode(
            Protocol::Messages,
            json!({
                "max_tokens": 32,
                "messages": [{"role":"user","content":[{"type":"text","text":"go","cache_control":{"type":"ephemeral"}}]}],
                "output_config": {
                    "format": {"type":"json_schema","schema":{"type":"object","properties":{"a":{"type":"string"}}}},
                    "effort": "low"
                }
            }),
            false,
        )
        .unwrap();
        assert_eq!(msg.request.options.effort, Some(Effort::Low));
        assert_eq!(
            msg.request.options.constraint,
            Some(Constraint::Json(
                json!({"type":"object","properties":{"a":{"type":"string"}}})
            ))
        );
        assert_eq!(msg.request.checkpoint_hints, vec![(0, 1)]);
        assert_eq!(msg.metadata, json!({}));

        // Responses: plain string input + instructions.
        let resp = decode(
            Protocol::Responses,
            json!({"instructions":"be concise","input":"hello"}),
            false,
        )
        .unwrap();
        assert_eq!(resp.instructions.as_deref(), Some("be concise"));
        assert_eq!(
            resp.request.input,
            Input::Conversation(vec![
                Message {
                    role: Role::System,
                    parts: vec![Part::Text("be concise".into())],
                    phase: None,
                },
                Message {
                    role: Role::User,
                    parts: vec![Part::Text("hello".into())],
                    phase: None,
                },
            ])
        );

        // Pin pre-move field validation order on doubly-invalid ToolResult inputs.
        let chat_multi_fault = json!({
            "messages": [{"role": "tool", "tool_call_id": 5, "content": 5, "is_error": "x"}]
        });
        assert_eq!(
            decode(Protocol::Chat, chat_multi_fault, false)
                .err()
                .expect("invalid chat tool message must fail")
                .to_string(),
            "tool_call_id must be a string"
        );
        let msg_multi_fault = json!({
            "max_tokens": 16,
            "messages": [{
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t", "content": 5, "is_error": "x"}]
            }]
        });
        assert_eq!(
            decode(Protocol::Messages, msg_multi_fault, false)
                .err()
                .expect("invalid messages tool_result must fail")
                .to_string(),
            "content must be text or an array"
        );
        let resp_multi_fault = json!({
            "input": [{"type": "function_call_output", "call_id": "c", "output": 5, "is_error": "x"}]
        });
        assert_eq!(
            decode(Protocol::Responses, resp_multi_fault, false)
                .err()
                .expect("invalid responses function_call_output must fail")
                .to_string(),
            "content must be text or an array"
        );
    }

    #[test]
    #[ignore = "microbenchmark; run explicitly with -- --ignored --nocapture"]
    fn bench_protocol_decode_zero_clone() {
        // Reduced pre-change cloning baseline covering the four benchmark payload schemas
        // (omits unsupported-key rejection, grammar/format constraints, and namespaces that
        // these four benchmark bodies do not exercise) for apples-to-apples clone-removal A/B.
        fn old_array<'a>(v: &'a Value, key: &str) -> Result<&'a [Value]> {
            v.get(key)
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .ok_or_else(|| format!("{key} must be an array").into())
        }
        fn old_strings(v: Option<&Value>) -> Result<Vec<String>> {
            match v {
                None | Some(Value::Null) => Ok(vec![]),
                Some(Value::String(s)) => Ok(vec![s.clone()]),
                Some(Value::Array(a)) => a
                    .iter()
                    .map(|v| {
                        v.as_str()
                            .map(str::to_owned)
                            .ok_or_else(|| "stop strings must be strings".into())
                    })
                    .collect(),
                _ => Err("stops must be a string or an array of strings".into()),
            }
        }
        fn old_arguments(v: &Value) -> Result<Value> {
            let value = if let Some(text) = v.as_str() {
                serde_json::from_str(text).map_err(|e| format!("invalid tool arguments JSON: {e}"))?
            } else {
                v.clone()
            };
            if !value.is_object() {
                return Err("tool arguments must be a JSON object".into());
            }
            Ok(value)
        }
        fn old_plain_parts(value: &Value, _protocol: Protocol) -> Result<Vec<Part>> {
            if value.is_null() {
                return Ok(vec![]);
            }
            if let Some(text) = value.as_str() {
                return Ok(vec![Part::Text(text.into())]);
            }
            value
                .as_array()
                .ok_or("content must be text or an array")?
                .iter()
                .map(|part| match field(part, "type")? {
                    "text" | "input_text" | "output_text" => {
                        Ok(Part::Text(field(part, "text")?.into()))
                    }
                    "image_url" => Ok(Part::Image(field(&part["image_url"], "url")?.into())),
                    "input_image" => Ok(Part::Image(field(part, "image_url")?.into())),
                    kind => Err(unsupported(format!("unsupported content type {kind}"))),
                })
                .collect()
        }
        fn old_tool_error_parts(content: &Value) -> Result<(Value, bool)> {
            let Some(parts) = content.as_array() else {
                return Ok((content.clone(), false));
            };
            if !parts.iter().any(|part| part["type"] == "tool_error") {
                return Ok((content.clone(), false));
            }
            let parts = parts
                .iter()
                .map(|part| {
                    if part["type"] != "tool_error" {
                        return Ok(part.clone());
                    }
                    Ok(json!({"type":"text","text":field(part, "text")?}))
                })
                .collect::<Result<Vec<_>>>()?;
            Ok((Value::Array(parts), true))
        }
        fn old_decode(protocol: Protocol, body: Value) -> Result<Decoded> {
            body.as_object().ok_or("request must be a JSON object")?;
            let mut tools = vec![];
            if present(&body, "tools") {
                for v in old_array(&body, "tools")? {
                    let definition = if protocol == Protocol::Chat {
                        &v["function"]
                    } else {
                        v
                    };
                    let param_key = if protocol == Protocol::Messages {
                        "input_schema"
                    } else {
                        "parameters"
                    };
                    let declared = definition.get(param_key).filter(|v| !v.is_null());
                    tools.push(Tool {
                        name: field(definition, "name")?.into(),
                        namespace: None,
                        namespace_description: None,
                        description: definition
                            .get("description")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .into(),
                        parameters: declared
                            .cloned()
                            .unwrap_or_else(|| json!({"type":"object","properties":{}})),
                        raw_parameters: None,
                        declared_parameters: declared.is_some(),
                        strict: flag(definition, "strict", false)?,
                        custom: false,
                        grammar: None,
                    });
                }
            }
            let mut opts = Options::default();
            opts.sampling = serde_json::from_value(body.clone())
                .map_err(|e| format!("invalid sampling options: {e}"))?;
            opts.output_limit = body.get("max_tokens").and_then(Value::as_u64);
            opts.stops = old_strings(body.get(if protocol == Protocol::Messages {
                "stop_sequences"
            } else {
                "stop"
            }))?;
            let mut hints = Vec::new();
            let input = match protocol {
                Protocol::Chat => {
                    let msgs = old_array(&body, "messages")?
                        .iter()
                        .map(|v| {
                            let role: Role = serde_json::from_value(v["role"].clone())
                                .map_err(|_| "unsupported message role")?;
                            let mut parts = vec![];
                            if let Some(text) = v.get("reasoning_content").and_then(Value::as_str) {
                                parts.push(Part::Reasoning(text.into()));
                            }
                            if role == Role::Tool {
                                let (content, failed) = old_tool_error_parts(&v["content"])?;
                                parts.push(Part::ToolResult {
                                    id: optional_id(v, "tool_call_id")?,
                                    name: optional_id(v, "name")?,
                                    content: old_plain_parts(&content, Protocol::Chat)?,
                                    is_error: flag(v, "is_error", false)? || failed,
                                });
                            } else {
                                parts.extend(old_plain_parts(&v["content"], Protocol::Chat)?);
                                if present(v, "tool_calls") {
                                    for call in old_array(v, "tool_calls")? {
                                        parts.push(Part::ToolCall {
                                            id: optional_id(call, "id")?,
                                            name: field(&call["function"], "name")?.into(),
                                            arguments: old_arguments(
                                                &call["function"]["arguments"],
                                            )?,
                                            arguments_source: call["function"]["arguments"]
                                                .as_str()
                                                .map(str::to_owned),
                                        });
                                    }
                                }
                            }
                            Ok(Message {
                                role,
                                parts,
                                phase: v.get("phase").and_then(Value::as_str).map(str::to_owned),
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Input::Conversation(msgs)
                }
                Protocol::Messages => {
                    let mut msgs = vec![];
                    if present(&body, "system") {
                        msgs.push(Message {
                            role: Role::System,
                            parts: old_plain_parts(&body["system"], Protocol::Messages)?,
                            phase: None,
                        });
                    }
                    for v in old_array(&body, "messages")? {
                        let role = match field(v, "role")? {
                            "user" => Role::User,
                            "assistant" => Role::Assistant,
                            _ => Role::System,
                        };
                        let mut parts = vec![];
                        if let Some(blocks) = v["content"].as_array() {
                            for block in blocks {
                                parts.extend(match field(block, "type")? {
                                    "thinking" => vec![Part::Reasoning(
                                        field(block, "thinking")?.into(),
                                    )],
                                    "tool_use" => vec![Part::ToolCall {
                                        id: Some(field(block, "id")?.into()),
                                        name: field(block, "name")?.into(),
                                        arguments: old_arguments(&block["input"])?,
                                        arguments_source: block["input"]
                                            .as_str()
                                            .map(str::to_owned),
                                    }],
                                    "tool_result" => vec![Part::ToolResult {
                                        id: Some(field(block, "tool_use_id")?.into()),
                                        name: None,
                                        content: old_plain_parts(
                                            &block["content"],
                                            Protocol::Messages,
                                        )?,
                                        is_error: flag(block, "is_error", false)?,
                                    }],
                                    _ => old_plain_parts(&json!([block]), Protocol::Messages)?,
                                });
                                if role == Role::User
                                    && hints.len() < 4
                                    && present(block, "cache_control")
                                    && matches!(
                                        block["type"].as_str(),
                                        Some("text" | "image" | "tool_result")
                                    )
                                {
                                    hints.push((msgs.len(), parts.len()));
                                }
                            }
                        } else {
                            parts = old_plain_parts(&v["content"], Protocol::Messages)?;
                        }
                        msgs.push(Message {
                            role,
                            parts,
                            phase: None,
                        });
                    }
                    Input::Conversation(msgs)
                }
                Protocol::Responses => {
                    let mut msgs: Vec<Message> = vec![];
                    let items = old_array(&body, "input")?.to_vec();
                    for item in items {
                        let kind = item
                            .get("type")
                            .and_then(Value::as_str)
                            .unwrap_or("message");
                        let (role, parts) = match kind {
                            "message" => (
                                serde_json::from_value(item["role"].clone())
                                    .map_err(|_| "invalid input role")?,
                                old_plain_parts(&item["content"], Protocol::Responses)?,
                            ),
                            "function_call" => (
                                Role::Assistant,
                                vec![Part::ToolCall {
                                    id: Some(field(&item, "call_id")?.into()),
                                    name: field(&item, "name")?.into(),
                                    arguments: old_arguments(&item["arguments"])?,
                                    arguments_source: item["arguments"]
                                        .as_str()
                                        .map(str::to_owned),
                                }],
                            ),
                            "function_call_output" => (
                                Role::Tool,
                                vec![Part::ToolResult {
                                    id: Some(field(&item, "call_id")?.into()),
                                    name: None,
                                    content: old_plain_parts(&item["output"], Protocol::Responses)?,
                                    is_error: flag(&item, "is_error", false)?,
                                }],
                            ),
                            _ => (Role::Assistant, vec![]),
                        };
                        if role == Role::Assistant
                            && msgs.last().is_some_and(|m| m.role == Role::Assistant)
                        {
                            msgs.last_mut().unwrap().parts.extend(parts);
                        } else {
                            msgs.push(Message {
                                role,
                                parts,
                                phase: None,
                            });
                        }
                    }
                    Input::Conversation(msgs)
                }
                Protocol::Completions => {
                    let ids: Vec<u32> = serde_json::from_value(body["prompt"].clone())
                        .map_err(|_| "prompt token IDs must be uint32")?;
                    Input::Raw(vec![RawPrompt::Tokens(ids)])
                }
            };
            let request = Request {
                input,
                checkpoint_hints: hints,
                options: opts,
                tools,
                tool_choice: ToolChoice::Auto,
                parallel_tool_calls: true,
                choices: 1,
            };
            request.validate()?;
            Ok(Decoded {
                request,
                stream: flag(&body, "stream", false)?,
                echo: flag(&body, "echo", false)?,
                observation: ObservationOptions::parse(body.as_object().unwrap())?,
                metadata: body.get("metadata").cloned().unwrap_or_else(|| json!({})),
                text_format: None,
                previous_response_id: None,
                generate: true,
                instructions: None,
            })
        }

        // Build realistic 64-turn agentic payloads (~200 KiB each) + 64k-token Completions payload.
        let chat_tools: Vec<Value> = (0..12)
            .map(|i| {
                json!({
                    "type": "function",
                    "function": {
                        "name": format!("tool_{i}"),
                        "description": format!("Execute workspace operation #{i} with structured inputs."),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string", "description": "Absolute path to file"},
                                "query": {"type": "string", "description": "Search pattern"},
                                "limit": {"type": "integer", "minimum": 1, "maximum": 500},
                                "options": {
                                    "type": "object",
                                    "properties": {
                                        "recursive": {"type": "boolean"},
                                        "include_hidden": {"type": "boolean"}
                                    }
                                }
                            },
                            "required": ["path", "query"]
                        }
                    }
                })
            })
            .collect();
        let msg_tools: Vec<Value> = (0..12)
            .map(|i| {
                json!({
                    "name": format!("tool_{i}"),
                    "description": format!("Execute workspace operation #{i} with structured inputs."),
                    "input_schema": chat_tools[i]["function"]["parameters"].clone()
                })
            })
            .collect();
        let resp_tools: Vec<Value> = (0..12)
            .map(|i| {
                json!({
                    "type": "function",
                    "name": format!("tool_{i}"),
                    "description": format!("Execute workspace operation #{i} with structured inputs."),
                    "parameters": chat_tools[i]["function"]["parameters"].clone()
                })
            })
            .collect();

        let chunk = "fn process_batch(rows: &[u64]) -> u64 { rows.iter().copied().sum() }\n".repeat(32);
        let mut chat_msgs = vec![json!({"role": "system", "content": format!("System instructions:\n{}", chunk)})];
        let mut anth_msgs = vec![];
        let mut resp_items = vec![json!({"type": "message", "role": "system", "content": format!("System instructions:\n{}", chunk)})];
        for turn in 0..32 {
            let user_text = format!("Turn {turn} user request with code context:\n{chunk}");
            let reason_text = format!("Step {turn} reasoning trace analyzing symbols and invariants.\n{}", "checking cache bounds; ".repeat(24));
            let tool_out = format!("Tool output {turn}:\n{chunk}");
            let call_id = format!("call_{turn}");
            chat_msgs.push(json!({"role": "user", "content": user_text}));
            chat_msgs.push(json!({
                "role": "assistant",
                "reasoning_content": reason_text,
                "content": format!("Running tool_{} for turn {turn}.", turn % 12),
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": format!("tool_{}", turn % 12),
                        "arguments": format!("{{\"path\":\"/src/mod_{turn}.rs\",\"query\":\"fn_{turn}\",\"limit\":50}}")
                    }
                }]
            }));
            chat_msgs.push(json!({
                "role": "tool",
                "tool_call_id": call_id,
                "content": tool_out
            }));

            anth_msgs.push(json!({"role": "user", "content": [{"type": "text", "text": user_text}]}));
            anth_msgs.push(json!({
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": reason_text},
                    {"type": "tool_use", "id": call_id, "name": format!("tool_{}", turn % 12), "input": {"path": format!("/src/mod_{turn}.rs"), "query": format!("fn_{turn}"), "limit": 50}}
                ]
            }));
            anth_msgs.push(json!({
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": call_id, "content": tool_out}]
            }));

            resp_items.push(json!({"type": "message", "role": "user", "content": user_text}));
            resp_items.push(json!({
                "type": "function_call",
                "call_id": call_id,
                "name": format!("tool_{}", turn % 12),
                "arguments": format!("{{\"path\":\"/src/mod_{turn}.rs\",\"query\":\"fn_{turn}\",\"limit\":50}}")
            }));
            resp_items.push(json!({
                "type": "function_call_output",
                "call_id": call_id,
                "output": tool_out
            }));
        }
        chat_msgs.push(json!({"role": "user", "content": "Summarize all findings."}));
        anth_msgs.push(json!({"role": "user", "content": [{"type": "text", "text": "Summarize all findings.", "cache_control": {"type": "ephemeral"}}]}));
        resp_items.push(json!({"type": "message", "role": "user", "content": "Summarize all findings."}));

        let chat_body = json!({
            "model": "deepseek-v4.1-flash",
            "temperature": 0.6,
            "top_p": 0.95,
            "max_tokens": 1024,
            "stream": true,
            "tools": chat_tools,
            "messages": chat_msgs,
            "metadata": {"session": "bench"}
        });
        let msg_body = json!({
            "model": "deepseek-v4.1-flash",
            "temperature": 0.6,
            "max_tokens": 1024,
            "stream": true,
            "system": format!("System instructions:\n{}", chunk),
            "tools": msg_tools,
            "messages": anth_msgs
        });
        let resp_body = json!({
            "model": "deepseek-v4.1-flash",
            "temperature": 0.6,
            "max_output_tokens": 1024,
            "stream": true,
            "tools": resp_tools,
            "input": resp_items
        });
        let comp_body = json!({
            "model": "deepseek-v4.1-flash",
            "temperature": 0.6,
            "max_tokens": 128,
            "prompt": (0..65_536u32).collect::<Vec<_>>()
        });

        for (label, protocol, template, iters) in [
            ("chat_64turn_12tools", Protocol::Chat, chat_body, 150usize),
            ("messages_64turn_12tools", Protocol::Messages, msg_body, 150usize),
            ("responses_64turn_12tools", Protocol::Responses, resp_body, 150usize),
            ("completions_64k_tokens", Protocol::Completions, comp_body, 30usize),
        ] {
            let bytes = serde_json::to_vec(&template).unwrap().len();
            // Parity check before timing.
            let old_res = old_decode(protocol, template.clone()).unwrap();
            let new_res = decode(protocol, template.clone(), false).unwrap();
            assert_eq!(old_res.request.input, new_res.request.input, "{label} input");
            assert_eq!(old_res.request.tools, new_res.request.tools, "{label} tools");
            assert_eq!(
                old_res.request.options.sampling,
                new_res.request.options.sampling,
                "{label} sampling"
            );
            assert_eq!(
                old_res.request.checkpoint_hints,
                new_res.request.checkpoint_hints,
                "{label} hints"
            );
            assert_eq!(old_res.metadata, new_res.metadata, "{label} metadata");

            // Pre-build independent owned DOMs outside the timed window.
            let old_inputs: Vec<Value> = (0..iters).map(|_| template.clone()).collect();
            let new_inputs: Vec<Value> = (0..iters).map(|_| template.clone()).collect();

            let t0 = std::time::Instant::now();
            let mut sink = 0usize;
            for b in old_inputs {
                let d = old_decode(protocol, b).unwrap();
                sink ^= d.request.tools.len();
            }
            let base_us = t0.elapsed().as_nanos() as f64 / (iters as f64 * 1000.0);

            let t1 = std::time::Instant::now();
            for b in new_inputs {
                let d = decode(protocol, b, false).unwrap();
                sink ^= d.request.tools.len();
            }
            let new_us = t1.elapsed().as_nanos() as f64 / (iters as f64 * 1000.0);
            std::hint::black_box(sink);
            println!(
                "BENCH {label} (json={bytes} B): base={base_us:.1} us/req new={new_us:.1} us/req speedup={:.2}x",
                base_us / new_us
            );
        }
    }
}
