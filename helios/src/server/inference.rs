/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Protocol-neutral inputs lowered only at the model frontend boundary.

use crate::{AdmissionError, Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

#[derive(Clone, Debug, PartialEq)]
pub enum Input {
    Conversation(Vec<Message>),
    Raw(Vec<RawPrompt>),
}
#[derive(Clone, Debug, PartialEq)]
pub enum RawPrompt {
    Text(String),
    Tokens(Vec<u32>),
}
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    Developer,
    User,
    Assistant,
    Tool,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub role: Role,
    pub parts: Vec<Part>,
    pub phase: Option<String>,
}
#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    Text(String),
    Image(String),
    Reasoning(String),
    ToolCall {
        id: Option<String>,
        name: String,
        arguments: Value,
        arguments_source: Option<String>,
    },
    ToolResult {
        id: Option<String>,
        /// The tool name a client gave the result, independent of its call.
        name: Option<String>,
        content: Vec<Part>,
        is_error: bool,
    },
}
#[derive(Clone, Debug, PartialEq)]
pub struct Tool {
    pub name: String,
    pub namespace: Option<String>,
    pub namespace_description: Option<String>,
    pub description: String,
    pub parameters: Value,
    /// Raw JSON text of `parameters` for `strict: true` tools when decoded from
    /// wire bytes, preserving exact decimal tokens prior to binary64 parsing.
    pub raw_parameters: Option<String>,
    /// Whether the client declared `parameters`; `parameters` holds an empty
    /// object schema otherwise.
    pub declared_parameters: bool,
    pub strict: bool,
    pub custom: bool,
    pub grammar: Option<ToolGrammar>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ToolGrammar {
    pub syntax: String,
    pub source: String,
}
#[derive(Clone, Debug, PartialEq)]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}
impl Tool {
    pub fn native_name(&self) -> String {
        match &self.namespace {
            Some(ns) => format!("{ns}__{}", self.name),
            None => self.name.clone(),
        }
    }
}
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct Sampling {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<serde_json::Number>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f64>,
}
#[derive(Clone, Debug, PartialEq)]
pub enum Constraint {
    JsonObject,
    Json(Value),
    Lark(String),
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Effort {
    /// Below low. Prompt formats without a minimal level render low effort.
    Minimal,
    Low,
    /// Between low and high. Prompt formats without a distinct medium level render high effort.
    Medium,
    High,
    Max,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LogprobOptions {
    pub ids: Vec<u32>,
    pub top: usize,
    pub token_ids: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ThinkingBudget {
    Required(u64),
    Advisory(u64),
}
impl ThinkingBudget {
    pub fn tokens(self) -> u64 {
        match self {
            Self::Required(tokens) | Self::Advisory(tokens) => tokens,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Options {
    pub sampling: Sampling,
    pub core_parameters: crate::model::CoreParameters,
    pub logprobs: Option<LogprobOptions>,
    pub prompt_logprobs: Option<usize>,
    pub effort: Option<Effort>,
    pub output_limit: Option<u64>,
    pub thinking_budget: Option<ThinkingBudget>,
    pub stops: Vec<String>,
    pub token_stops: Vec<Vec<u32>>,
    pub constraint: Option<Constraint>,
    pub ignore_eos: bool,
    pub template: Map<String, Value>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    pub input: Input,
    // Message index and exclusive content-part end.
    pub checkpoint_hints: Vec<(usize, usize)>,
    pub options: Options,
    pub tools: Vec<Tool>,
    pub tool_choice: ToolChoice,
    pub parallel_tool_calls: bool,
    pub choices: usize,
}
impl Request {
    pub fn validate(&self) -> Result<()> {
        let mut names = std::collections::HashSet::new();
        for tool in &self.tools {
            if tool.name.is_empty()
                || !tool.parameters.is_object()
                || !names.insert(tool.native_name())
            {
                return Err(
                    "tool names must be nonempty and unambiguous, with object schemas".into(),
                );
            }
            if tool.strict && (tool.custom || !tool.declared_parameters) {
                return Err(
                    "strict function tools must declare an explicit object parameters schema"
                        .into(),
                );
            }
        }
        if self.tool_choice == ToolChoice::Required && self.tools.is_empty() {
            return Err("required tool choice needs at least one tool".into());
        }
        if let ToolChoice::Named(name) = &self.tool_choice {
            if !names.contains(name) {
                return Err(format!("selected tool {name:?} is not declared in tools").into());
            }
        }
        Ok(())
    }
    pub fn generation_count(&self) -> Result<usize> {
        let prompts = match &self.input {
            Input::Raw(prompts) => prompts.len(),
            _ => 1,
        };
        prompts
            .checked_mul(self.choices)
            .filter(|n| *n > 0)
            .ok_or_else(|| {
                Error::from("prompt and choice counts must be positive and fit in memory")
            })
    }
}
pub fn unsupported(message: impl Into<String>) -> Error {
    Error::admission(AdmissionError::Feature, message.into())
}

#[inline]
fn role_str(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::Developer => "developer",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

#[inline]
fn text_part_value(text: String) -> Value {
    let mut map = Map::with_capacity(2);
    map.insert("type".into(), Value::String("text".into()));
    map.insert("text".into(), Value::String(text));
    Value::Object(map)
}

#[inline]
fn image_part_value(url: &str) -> Value {
    let mut inner = Map::with_capacity(1);
    inner.insert("url".into(), Value::String(url.to_owned()));
    let mut map = Map::with_capacity(2);
    map.insert("type".into(), Value::String("image_url".into()));
    map.insert("image_url".into(), Value::Object(inner));
    Value::Object(map)
}

fn content_from_iter<'a, I>(parts: I, prepend_failure: bool) -> Result<Value>
where
    I: ExactSizeIterator<Item = &'a Part>,
{
    let total = parts.len() + usize::from(prepend_failure);
    if total == 0 {
        return Ok(Value::String(String::new()));
    }
    let mut iter = parts;
    if total == 1 {
        if prepend_failure {
            return Ok(Value::String("Tool execution failed:".into()));
        }
        return match iter.next().expect("checked ExactSizeIterator len == 1") {
            Part::Text(text) => Ok(Value::String(text.clone())),
            Part::Image(url) => Ok(Value::Array(vec![image_part_value(url)])),
            _ => Err("tool result content must contain text or images".into()),
        };
    }
    let mut values = Vec::with_capacity(total);
    if prepend_failure {
        values.push(text_part_value("Tool execution failed:".into()));
    }
    for part in iter {
        match part {
            Part::Text(text) => values.push(text_part_value(text.clone())),
            Part::Image(url) => values.push(image_part_value(url)),
            _ => return Err("tool result content must contain text or images".into()),
        }
    }
    Ok(Value::Array(values))
}

/// Converts semantic parts to the message context consumed by prepared templates.
/// `failure_text` begins each failed tool result with a text part saying it
/// failed, for prompt formats that have no tool-error syntax; every result keeps
/// its `is_error` flag.
pub fn template_messages(
    messages: &[Message],
    tool_choice: ToolChoice,
    hints: &[(usize, usize)],
    failure_text: bool,
) -> Result<Vec<Value>> {
    let mut out = Vec::with_capacity(messages.len());
    let lower_instructions = messages
        .iter()
        .any(|message| message.role == Role::Developer);
    if lower_instructions {
        let instructions: Vec<_> = messages
            .iter()
            .filter(|m| matches!(m.role, Role::System | Role::Developer))
            .collect();
        if !instructions.is_empty() {
            let labeled = instructions.len() > 1 || instructions[0].role == Role::Developer;
            let mut sections = Vec::with_capacity(instructions.len());
            for instruction in instructions {
                let mut text = String::new();
                for part in &instruction.parts {
                    let Part::Text(value) = part else {
                        return Err("system and developer instructions require text".into());
                    };
                    text.push_str(value);
                }
                if labeled {
                    let role = if instruction.role == Role::System {
                        "System"
                    } else {
                        "Developer"
                    };
                    sections.push(format!("{role} instructions:\n{text}"));
                } else {
                    sections.push(text);
                }
            }
            let mut sys = Map::with_capacity(2);
            sys.insert("role".into(), Value::String("system".into()));
            sys.insert("content".into(), Value::String(sections.join("\n\n")));
            out.push(Value::Object(sys));
        }
    }
    let mut assistant_start = None;
    let mut ordinary: Vec<&Part> = Vec::new();
    let mut ordinary_hints: Vec<usize> = Vec::new();
    for (message_index, message) in messages.iter().enumerate() {
        if lower_instructions && matches!(message.role, Role::System | Role::Developer) {
            continue;
        }
        if message.role == Role::Assistant {
            if let Some(start) = assistant_start {
                order_tool_result_batch(&mut out[start..]);
            }
            assistant_start = Some(out.len());
        }
        let before = out.len();
        let role = role_str(message.role);
        ordinary.clear();
        ordinary_hints.clear();
        let mut reasoning: Option<String> = None;
        let mut tool_calls: Vec<Value> = Vec::new();
        let flush = |ordinary: &mut Vec<&Part>,
                     reasoning: &mut Option<String>,
                     tool_calls: &mut Vec<Value>,
                     msg_hints: &mut Vec<usize>,
                     out: &mut Vec<Value>|
         -> Result<()> {
            if ordinary.is_empty() && reasoning.is_none() && tool_calls.is_empty() {
                msg_hints.clear();
                return Ok(());
            }
            let content_val = content_from_iter(ordinary.iter().copied(), false)?;
            ordinary.clear();
            let has_content = !matches!(&content_val, Value::String(s) if s.is_empty());
            let has_reasoning = reasoning.is_some();
            let has_tool_calls = !tool_calls.is_empty();
            if has_content || has_reasoning || has_tool_calls {
                let cap = 2
                    + usize::from(has_reasoning)
                    + usize::from(has_tool_calls)
                    + usize::from(!msg_hints.is_empty());
                let mut map = Map::with_capacity(cap);
                map.insert("role".into(), Value::String(role.into()));
                map.insert("content".into(), content_val);
                if let Some(r) = reasoning.take() {
                    map.insert("reasoning_content".into(), Value::String(r));
                }
                if has_tool_calls {
                    map.insert(
                        "tool_calls".into(),
                        Value::Array(std::mem::take(tool_calls)),
                    );
                }
                if !msg_hints.is_empty() {
                    map.insert(
                        "_checkpoint_hints".into(),
                        Value::Array(
                            msg_hints
                                .drain(..)
                                .map(|h| Value::Number((h as u64).into()))
                                .collect(),
                        ),
                    );
                }
                out.push(Value::Object(map));
            } else {
                msg_hints.clear();
            }
            Ok(())
        };
        for (part_index, part) in message.parts.iter().enumerate() {
            match part {
                Part::Text(_) | Part::Image(_) => {
                    if !tool_calls.is_empty() {
                        flush(
                            &mut ordinary,
                            &mut reasoning,
                            &mut tool_calls,
                            &mut ordinary_hints,
                            &mut out,
                        )?;
                    }
                    ordinary.push(part);
                    if !hints.is_empty() && hints.contains(&(message_index, part_index + 1)) {
                        ordinary_hints.push(ordinary.len());
                    }
                }
                Part::Reasoning(text) => {
                    if !ordinary.is_empty() || !tool_calls.is_empty() {
                        flush(
                            &mut ordinary,
                            &mut reasoning,
                            &mut tool_calls,
                            &mut ordinary_hints,
                            &mut out,
                        )?;
                    }
                    match &mut reasoning {
                        Some(buf) => buf.push_str(text),
                        None => reasoning = Some(text.clone()),
                    }
                }
                Part::ToolCall {
                    id,
                    name,
                    arguments,
                    arguments_source,
                } => {
                    let mut func = Map::with_capacity(2 + usize::from(arguments_source.is_some()));
                    func.insert("name".into(), Value::String(name.clone()));
                    func.insert("arguments".into(), arguments.clone());
                    if let Some(source) = arguments_source {
                        func.insert("arguments_source".into(), Value::String(source.clone()));
                    }
                    let mut call = Map::with_capacity(2 + usize::from(id.is_some()));
                    call.insert("type".into(), Value::String("function".into()));
                    call.insert("function".into(), Value::Object(func));
                    if let Some(id) = id {
                        call.insert("id".into(), Value::String(id.clone()));
                    }
                    tool_calls.push(Value::Object(call));
                }
                Part::ToolResult {
                    id,
                    name,
                    content: parts,
                    is_error,
                } => {
                    flush(
                        &mut ordinary,
                        &mut reasoning,
                        &mut tool_calls,
                        &mut ordinary_hints,
                        &mut out,
                    )?;
                    let content_val = content_from_iter(parts.iter(), *is_error && failure_text)?;
                    let has_hint =
                        !hints.is_empty() && hints.contains(&(message_index, part_index + 1));
                    let mut result = Map::with_capacity(
                        3 + usize::from(id.is_some())
                            + usize::from(name.is_some())
                            + usize::from(has_hint),
                    );
                    result.insert("role".into(), Value::String("tool".into()));
                    result.insert("content".into(), content_val);
                    result.insert("is_error".into(), Value::Bool(*is_error));
                    if let Some(id) = id {
                        result.insert("tool_call_id".into(), Value::String(id.clone()));
                    }
                    if let Some(name) = name {
                        result.insert("name".into(), Value::String(name.clone()));
                    }
                    if has_hint {
                        // Zero denotes a complete tool result, including its wrapper.
                        result.insert(
                            "_checkpoint_hints".into(),
                            Value::Array(vec![Value::from(0)]),
                        );
                    }
                    out.push(Value::Object(result));
                }
            }
        }
        flush(
            &mut ordinary,
            &mut reasoning,
            &mut tool_calls,
            &mut ordinary_hints,
            &mut out,
        )?;
        if before == out.len() {
            let mut empty = Map::with_capacity(2);
            empty.insert("role".into(), Value::String(role.into()));
            empty.insert("content".into(), Value::String(String::new()));
            out.push(Value::Object(empty));
        }
    }
    if let Some(start) = assistant_start {
        order_tool_result_batch(&mut out[start..]);
    }
    if tool_choice == ToolChoice::Required {
        let instruction = "You must call at least one of the provided tools in your next response. Choose the appropriate tool and arguments.";
        append_system_instruction(&mut out, instruction)?;
    }
    Ok(out)
}

/// Keeps result payloads in call order before templates can reorder their markers.
fn order_tool_result_batch(messages: &mut [Value]) {
    if messages.len() < 3 {
        return;
    }
    let mut tool_count = 0usize;
    for message in &messages[1..] {
        if message["role"] == "tool" {
            tool_count += 1;
            if tool_count >= 2 {
                break;
            }
        }
    }
    if tool_count < 2 {
        return;
    }
    let mut ranks = std::collections::HashMap::new();
    // One semantic assistant turn can lower to several template messages when
    // text follows a call. All of its calls belong to the same result batch.
    for call in messages
        .iter()
        .filter(|message| message["role"] == "assistant")
        .filter_map(|message| message.get("tool_calls").and_then(Value::as_array))
        .flatten()
    {
        let Some(id) = call
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
        else {
            return;
        };
        if ranks.insert(id, ranks.len()).is_some() {
            return;
        }
    }
    let mut slots = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for (index, message) in messages.iter().enumerate().skip(1) {
        if message["role"] != "tool" {
            continue;
        }
        let Some(id) = message.get("tool_call_id").and_then(Value::as_str) else {
            return;
        };
        let Some(&rank) = ranks.get(id) else {
            return;
        };
        if !seen.insert(id) {
            return;
        }
        slots.push((index, rank));
    }
    if slots.len() < 2 || slots.windows(2).all(|w| w[0].1 < w[1].1) {
        return;
    }
    // ID-less or ambiguous histories retain their template-defined behavior.
    // Only complete messages move; intervening text and each payload stay intact.
    let mut results: Vec<_> = slots
        .iter()
        .map(|&(index, rank)| (rank, std::mem::take(&mut messages[index])))
        .collect();
    results.sort_by_key(|&(rank, _)| rank);
    for ((index, _), (_, result)) in slots.into_iter().zip(results) {
        messages[index] = result;
    }
}

pub(super) fn append_system_instruction(
    messages: &mut Vec<Value>,
    instruction: &str,
) -> Result<()> {
    if let Some(message) = messages.first_mut().filter(|m| m["role"] == "system") {
        match &mut message["content"] {
            Value::String(text) => {
                text.push_str("\n\n");
                text.push_str(instruction);
            }
            Value::Array(parts) => parts.push(json!({"type":"text","text":instruction})),
            _ => return Err("system instructions require text".into()),
        }
    } else {
        messages.insert(0, json!({"role":"system","content":instruction}));
    }
    Ok(())
}

#[cfg(test)]
mod tool_result_order_tests {
    use super::*;

    fn calls(ids: &[Option<&str>]) -> Message {
        Message {
            role: Role::Assistant,
            parts: ids
                .iter()
                .enumerate()
                .map(|(index, id)| Part::ToolCall {
                    id: id.map(str::to_owned),
                    name: format!("lookup_{index}"),
                    arguments: json!({}),
                    arguments_source: None,
                })
                .collect(),
            phase: None,
        }
    }

    fn result(id: Option<&str>, label: &str) -> Message {
        Message {
            role: Role::Tool,
            parts: vec![Part::ToolResult {
                id: id.map(str::to_owned),
                name: None,
                content: vec![
                    Part::Text(label.into()),
                    Part::Image(format!("image:{label}:1")),
                    Part::Image(format!("image:{label}:2")),
                ],
                is_error: false,
            }],
            phase: None,
        }
    }

    fn user(text: &str) -> Message {
        Message {
            role: Role::User,
            parts: vec![Part::Text(text.into())],
            phase: None,
        }
    }

    fn lower(messages: &[Message]) -> Vec<Value> {
        template_messages(messages, ToolChoice::Auto, &[], true).unwrap()
    }

    #[test]
    fn complete_payloads_follow_call_order_across_fixed_text_slots() {
        let assistant = calls(&[Some("a"), Some("b")]);
        let a = result(Some("a"), "alpha");
        let b = result(Some("b"), "beta");
        let text = Message {
            role: Role::User,
            parts: vec![
                Part::Text("between".into()),
                Part::Image("image:user".into()),
            ],
            phase: None,
        };
        let reversed = lower(&[assistant.clone(), b, text.clone(), a]);
        let expected = lower(&[
            assistant,
            result(Some("a"), "alpha"),
            text,
            result(Some("b"), "beta"),
        ]);
        assert_eq!(reversed, expected);
        assert_eq!(
            reversed[1]["content"][1]["image_url"]["url"],
            "image:alpha:1"
        );
        assert_eq!(
            reversed[1]["content"][2]["image_url"]["url"],
            "image:alpha:2"
        );
        assert_eq!(reversed[2]["content"][1]["image_url"]["url"], "image:user");
        assert_eq!(reversed[3]["content"][0]["text"], "beta");
    }

    #[test]
    fn reused_ids_are_bound_to_their_own_assistant_batch() {
        let messages = lower(&[
            calls(&[Some("a"), Some("b")]),
            result(Some("b"), "first beta"),
            result(Some("a"), "first alpha"),
            calls(&[Some("b"), Some("a")]),
            result(Some("a"), "second alpha"),
            result(Some("b"), "second beta"),
        ]);
        assert_eq!(messages[1]["content"][0]["text"], "first alpha");
        assert_eq!(messages[2]["content"][0]["text"], "first beta");
        assert_eq!(messages[4]["content"][0]["text"], "second beta");
        assert_eq!(messages[5]["content"][0]["text"], "second alpha");
    }

    #[test]
    fn partial_batches_sort_without_requiring_all_results() {
        let messages = lower(&[
            calls(&[Some("a"), Some("b"), Some("c")]),
            result(Some("c"), "gamma"),
            user("fixed"),
            result(Some("a"), "alpha"),
        ]);
        assert_eq!(messages[1]["tool_call_id"], "a");
        assert_eq!(messages[2]["content"], "fixed");
        assert_eq!(messages[3]["tool_call_id"], "c");
    }

    #[test]
    fn split_assistant_fragments_share_the_originating_call_batch() {
        let mut assistant = calls(&[Some("a"), Some("b"), Some("c")]);
        assistant.parts.insert(1, Part::Text("continuing".into()));
        let messages = lower(&[
            assistant,
            result(Some("c"), "gamma"),
            result(Some("a"), "alpha"),
            result(Some("b"), "beta"),
        ]);
        assert_eq!(messages[0]["tool_calls"][0]["id"], "a");
        assert_eq!(messages[1]["tool_calls"][0]["id"], "b");
        assert_eq!(messages[2]["tool_call_id"], "a");
        assert_eq!(messages[3]["tool_call_id"], "b");
        assert_eq!(messages[4]["tool_call_id"], "c");
    }

    #[test]
    fn ambiguous_batches_retain_every_message_in_arrival_order() {
        let valid = json!({"role":"assistant", "tool_calls":[{"id":"a"},{"id":"b"}]});
        for (assistant, results) in [
            (
                json!({"role":"assistant","tool_calls":[{}, {"id":"b"}]}),
                vec![
                    json!({"role":"tool","tool_call_id":"b"}),
                    json!({"role":"tool"}),
                ],
            ),
            (
                json!({"role":"assistant","tool_calls":[{"id":"a"},{"id":"a"}]}),
                vec![
                    json!({"role":"tool","tool_call_id":"a"}),
                    json!({"role":"tool","tool_call_id":"a"}),
                ],
            ),
            (
                valid.clone(),
                vec![
                    json!({"role":"tool","tool_call_id":"b"}),
                    json!({"role":"tool"}),
                ],
            ),
            (
                valid.clone(),
                vec![
                    json!({"role":"tool","tool_call_id":"b"}),
                    json!({"role":"tool","tool_call_id":"unknown"}),
                ],
            ),
            (
                valid,
                vec![
                    json!({"role":"tool","tool_call_id":"b"}),
                    json!({"role":"tool","tool_call_id":"a"}),
                    json!({"role":"tool","tool_call_id":"b"}),
                ],
            ),
        ] {
            let mut messages = vec![assistant];
            messages.extend(results);
            let original = messages.clone();
            order_tool_result_batch(&mut messages);
            assert_eq!(messages, original);
        }
    }

    #[test]
    fn assistant_without_calls_ends_the_binding_scope() {
        let messages = lower(&[
            calls(&[Some("a"), Some("b")]),
            Message {
                role: Role::Assistant,
                parts: vec![Part::Text("done".into())],
                phase: None,
            },
            result(Some("b"), "beta"),
            result(Some("a"), "alpha"),
        ]);
        assert_eq!(messages[2]["tool_call_id"], "b");
        assert_eq!(messages[3]["tool_call_id"], "a");
    }

    #[test]
    fn normalized_messages_keep_image_payload_and_marker_order() {
        let ordered = vec![
            calls(&[Some("a"), Some("b")]),
            result(Some("a"), "alpha"),
            result(Some("b"), "beta"),
        ];
        let mut reversed = ordered.clone();
        reversed.swap(1, 2);
        let render = |messages: &[Message]| {
            let mut normalized = lower(messages);
            let mut images = Vec::new();
            for message in &mut normalized {
                if let Some(parts) = message["content"].as_array_mut() {
                    for part in parts {
                        if part["type"] == "image_url" {
                            images.push(part["image_url"]["url"].as_str().unwrap().to_owned());
                            *part = json!({"type":"image"});
                        }
                    }
                }
            }
            let rendered = normalized.iter().map(|message| message["content"].to_string())
                .collect::<Vec<_>>().join("\n");
            (rendered, images)
        };
        let expected = render(&ordered);
        assert_eq!(render(&reversed), expected);
        assert_eq!(
            expected.1,
            [
                "image:alpha:1",
                "image:alpha:2",
                "image:beta:1",
                "image:beta:2"
            ]
        );
        assert_eq!(expected.0.matches("\"type\":\"image\"").count(), 4);
        assert!(expected.0.find("alpha").unwrap() < expected.0.find("beta").unwrap());
    }

    // Verbatim pre-change reference implementation for byte-exact parity and A/B timing.
    fn reference_content(parts: &[Part]) -> Result<Value> {
        let mut values = Vec::new();
        for part in parts {
            match part {
                Part::Text(text) => values.push(json!({"type":"text","text":text})),
                Part::Image(url) => {
                    values.push(json!({"type":"image_url","image_url":{"url":url}}))
                }
                _ => return Err("tool result content must contain text or images".into()),
            }
        }
        if values.is_empty() {
            Ok(Value::String(String::new()))
        } else if values.len() == 1 && values[0]["type"] == "text" {
            Ok(values[0]["text"].clone())
        } else {
            Ok(Value::Array(values))
        }
    }

    fn reference_order_tool_result_batch(messages: &mut [Value]) {
        let mut ranks = std::collections::HashMap::new();
        for call in messages
            .iter()
            .filter(|message| message["role"] == "assistant")
            .filter_map(|message| message.get("tool_calls").and_then(Value::as_array))
            .flatten()
        {
            let Some(id) = call
                .get("id")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
            else {
                return;
            };
            if ranks.insert(id, ranks.len()).is_some() {
                return;
            }
        }
        let mut slots = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for (index, message) in messages.iter().enumerate().skip(1) {
            if message["role"] != "tool" {
                continue;
            }
            let Some(id) = message.get("tool_call_id").and_then(Value::as_str) else {
                return;
            };
            let Some(&rank) = ranks.get(id) else {
                return;
            };
            if !seen.insert(id) {
                return;
            }
            slots.push((index, rank));
        }
        let mut results: Vec<_> = slots
            .iter()
            .map(|&(index, rank)| (rank, std::mem::take(&mut messages[index])))
            .collect();
        results.sort_by_key(|&(rank, _)| rank);
        for ((index, _), (_, result)) in slots.into_iter().zip(results) {
            messages[index] = result;
        }
    }

    fn reference_template_messages(
        messages: &[Message],
        tool_choice: ToolChoice,
        hints: &[(usize, usize)],
        failure_text: bool,
    ) -> Result<Vec<Value>> {
        let mut out = Vec::new();
        let lower_instructions = messages
            .iter()
            .any(|message| message.role == Role::Developer);
        let instructions: Vec<_> = messages
            .iter()
            .filter(|m| lower_instructions && matches!(m.role, Role::System | Role::Developer))
            .collect();
        if !instructions.is_empty() {
            let labeled = instructions.len() > 1 || instructions[0].role == Role::Developer;
            let mut sections = Vec::new();
            for instruction in instructions {
                let mut text = String::new();
                for part in &instruction.parts {
                    let Part::Text(value) = part else {
                        return Err("system and developer instructions require text".into());
                    };
                    text.push_str(value);
                }
                if labeled {
                    let role = if instruction.role == Role::System {
                        "System"
                    } else {
                        "Developer"
                    };
                    sections.push(format!("{role} instructions:\n{text}"));
                } else {
                    sections.push(text);
                }
            }
            out.push(json!({"role":"system","content":sections.join("\n\n")}));
        }
        let mut assistant_start = None;
        for (message_index, message) in messages.iter().enumerate() {
            if lower_instructions && matches!(message.role, Role::System | Role::Developer) {
                continue;
            }
            if message.role == Role::Assistant {
                if let Some(start) = assistant_start {
                    reference_order_tool_result_batch(&mut out[start..]);
                }
                assistant_start = Some(out.len());
            }
            let before = out.len();
            let mut current = json!({"role": message.role, "content": ""});
            let mut ordinary = Vec::new();
            let mut ordinary_hints = Vec::new();
            let flush = |current: &mut Value,
                         ordinary: &mut Vec<Part>,
                         hints: &mut Vec<usize>,
                         out: &mut Vec<Value>|
             -> Result<()> {
                current["content"] = reference_content(ordinary)?;
                ordinary.clear();
                if !hints.is_empty() {
                    current["_checkpoint_hints"] = json!(hints);
                    hints.clear();
                }
                if current["content"] != ""
                    || current.get("reasoning_content").is_some()
                    || current.get("tool_calls").is_some()
                {
                    out.push(current.clone());
                }
                *current = json!({"role": message.role, "content":""});
                Ok(())
            };
            for (part_index, part) in message.parts.iter().enumerate() {
                match part {
                    Part::Text(_) | Part::Image(_) => {
                        if current.get("tool_calls").is_some() {
                            flush(&mut current, &mut ordinary, &mut ordinary_hints, &mut out)?;
                        }
                        ordinary.push(part.clone());
                        if hints.contains(&(message_index, part_index + 1)) {
                            ordinary_hints.push(ordinary.len());
                        }
                    }
                    Part::Reasoning(text) => {
                        if !ordinary.is_empty() || current.get("tool_calls").is_some() {
                            flush(&mut current, &mut ordinary, &mut ordinary_hints, &mut out)?;
                        }
                        let previous = current
                            .get("reasoning_content")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        current["reasoning_content"] = json!(format!("{previous}{text}"));
                    }
                    Part::ToolCall {
                        id,
                        name,
                        arguments,
                        arguments_source,
                    } => {
                        if current.get("tool_calls").is_none() {
                            current["tool_calls"] = json!([]);
                        }
                        let mut call = json!({"type":"function","function":{"name":name,"arguments":arguments}});
                        if let Some(source) = arguments_source {
                            call["function"]["arguments_source"] = json!(source);
                        }
                        if let Some(id) = id {
                            call["id"] = json!(id);
                        }
                        current["tool_calls"].as_array_mut().unwrap().push(call);
                    }
                    Part::ToolResult {
                        id,
                        name,
                        content: parts,
                        is_error,
                    } => {
                        flush(&mut current, &mut ordinary, &mut ordinary_hints, &mut out)?;
                        let mut parts = parts.clone();
                        if *is_error && failure_text {
                            parts.insert(0, Part::Text("Tool execution failed:".into()));
                        }
                        let mut result = json!({"role":"tool","content":reference_content(&parts)?,"is_error":is_error});
                        if let Some(id) = id {
                            result["tool_call_id"] = json!(id);
                        }
                        if let Some(name) = name {
                            result["name"] = json!(name);
                        }
                        if hints.contains(&(message_index, part_index + 1)) {
                            result["_checkpoint_hints"] = json!([0]);
                        }
                        out.push(result);
                    }
                }
            }
            flush(&mut current, &mut ordinary, &mut ordinary_hints, &mut out)?;
            if before == out.len() {
                out.push(json!({"role":message.role,"content":""}));
            }
        }
        if let Some(start) = assistant_start {
            reference_order_tool_result_batch(&mut out[start..]);
        }
        if tool_choice == ToolChoice::Required {
            let instruction = "You must call at least one of the provided tools in your next response. Choose the appropriate tool and arguments.";
            append_system_instruction(&mut out, instruction)?;
        }
        Ok(out)
    }

    #[test]
    fn template_messages_fast_path_matches_reference_byte_for_byte() {
        let messages = vec![
            Message {
                role: Role::System,
                parts: vec![Part::Text("sys prompt".into())],
                phase: None,
            },
            Message {
                role: Role::Developer,
                parts: vec![Part::Text("dev rules".into())],
                phase: None,
            },
            Message {
                role: Role::User,
                parts: vec![
                    Part::Text("first".into()),
                    Part::Image("data:image/png;base64,AAA".into()),
                ],
                phase: None,
            },
            Message {
                role: Role::User,
                parts: vec![Part::Text(String::new())],
                phase: None,
            },
            Message {
                role: Role::Assistant,
                parts: vec![
                    Part::Reasoning("step 1; ".into()),
                    Part::Reasoning("step 2".into()),
                    Part::Text("calling tools".into()),
                    Part::ToolCall {
                        id: Some("c1".into()),
                        name: "read".into(),
                        arguments: json!({"path": "/a"}),
                        arguments_source: Some("{\"path\":\"/a\"}".into()),
                    },
                    Part::ToolCall {
                        id: Some("c2".into()),
                        name: "grep".into(),
                        arguments: json!({"pattern": "fn"}),
                        arguments_source: None,
                    },
                    Part::Text("after call".into()),
                ],
                phase: None,
            },
            Message {
                role: Role::Tool,
                parts: vec![Part::ToolResult {
                    id: Some("c2".into()),
                    name: Some("grep".into()),
                    content: vec![],
                    is_error: true,
                }],
                phase: None,
            },
            Message {
                role: Role::Tool,
                parts: vec![Part::ToolResult {
                    id: Some("c1".into()),
                    name: None,
                    content: vec![Part::Text("file body".into())],
                    is_error: true,
                }],
                phase: None,
            },
            // Single-image tool result content exercises the 1-element `Part::Image` branch.
            Message {
                role: Role::Tool,
                parts: vec![Part::ToolResult {
                    id: Some("c3".into()),
                    name: None,
                    content: vec![Part::Image("data:image/png;base64,BBB".into())],
                    is_error: false,
                }],
                phase: None,
            },
            Message {
                role: Role::Assistant,
                parts: vec![],
                phase: None,
            },
        ];
        // Include `(4, 6)` to pin a checkpoint hint on assistant text emitted after tool calls.
        let hints = vec![(2, 1), (3, 1), (4, 6), (5, 1), (6, 1)];
        for role in [
            Role::System,
            Role::Developer,
            Role::User,
            Role::Assistant,
            Role::Tool,
        ] {
            assert_eq!(
                Value::String(role_str(role).into()),
                serde_json::to_value(role).unwrap(),
                "role_str must match serde serialization for {role:?}"
            );
        }
        for failure_text in [false, true] {
            for tool_choice in [ToolChoice::Auto, ToolChoice::Required] {
                let expected = reference_template_messages(
                    &messages,
                    tool_choice.clone(),
                    &hints,
                    failure_text,
                )
                .unwrap();
                let actual =
                    template_messages(&messages, tool_choice.clone(), &hints, failure_text)
                        .unwrap();
                assert_eq!(actual, expected);
                // Preserve exact serde_json key insertion order as well.
                assert_eq!(
                    serde_json::to_string(&actual).unwrap(),
                    serde_json::to_string(&expected).unwrap(),
                    "key-order JSON mismatch failure_text={failure_text} tool_choice={tool_choice:?}"
                );
            }
        }
    }

    #[test]
    #[ignore = "microbenchmark; run explicitly with -- --ignored --nocapture"]
    fn bench_template_messages_zero_clone() {
        let chunk = "fn process_batch(rows: &[u64]) -> u64 { rows.iter().copied().sum() }\n"
            .repeat(32);

        // 1. 64-turn agentic conversation with reasoning + tool calls + tool results.
        let mut agentic = vec![Message {
            role: Role::System,
            parts: vec![Part::Text(format!("System instructions:\n{chunk}"))],
            phase: None,
        }];
        for turn in 0..32 {
            let call_id = format!("call_{turn}");
            agentic.push(Message {
                role: Role::User,
                parts: vec![Part::Text(format!("Turn {turn} prompt:\n{chunk}"))],
                phase: None,
            });
            agentic.push(Message {
                role: Role::Assistant,
                parts: vec![
                    Part::Reasoning(format!("Reasoning {turn}: {}", "analyze ".repeat(48))),
                    Part::Text(format!("Invoking tool_{} on turn {turn}.", turn % 8)),
                    Part::ToolCall {
                        id: Some(call_id.clone()),
                        name: format!("tool_{}", turn % 8),
                        arguments: json!({"path": format!("/src/m{turn}.rs"), "limit": 50}),
                        arguments_source: Some(format!(
                            "{{\"path\":\"/src/m{turn}.rs\",\"limit\":50}}"
                        )),
                    },
                ],
                phase: None,
            });
            agentic.push(Message {
                role: Role::Tool,
                parts: vec![Part::ToolResult {
                    id: Some(call_id),
                    name: None,
                    content: vec![Part::Text(format!("Tool output {turn}:\n{chunk}"))],
                    is_error: false,
                }],
                phase: None,
            });
        }

        // 2. 64-turn plain user/assistant conversation.
        let mut plain = vec![Message {
            role: Role::System,
            parts: vec![Part::Text(format!("System prompt:\n{chunk}"))],
            phase: None,
        }];
        for turn in 0..32 {
            plain.push(Message {
                role: Role::User,
                parts: vec![Part::Text(format!("User turn {turn}:\n{chunk}"))],
                phase: None,
            });
            plain.push(Message {
                role: Role::Assistant,
                parts: vec![Part::Text(format!("Assistant turn {turn}:\n{chunk}"))],
                phase: None,
            });
        }

        // 3. 32 turns with 3 parallel in-order tool calls + results per turn.
        let mut parallel = Vec::new();
        for turn in 0..32 {
            let mut assistant_parts = Vec::new();
            for k in 0..3 {
                assistant_parts.push(Part::ToolCall {
                    id: Some(format!("t{turn}_{k}")),
                    name: format!("tool_{k}"),
                    arguments: json!({"idx": k}),
                    arguments_source: None,
                });
            }
            parallel.push(Message {
                role: Role::Assistant,
                parts: assistant_parts,
                phase: None,
            });
            for k in 0..3 {
                parallel.push(Message {
                    role: Role::Tool,
                    parts: vec![Part::ToolResult {
                        id: Some(format!("t{turn}_{k}")),
                        name: None,
                        content: vec![Part::Text(format!(
                            "Result {turn}/{k}:\n{}",
                            "ok ".repeat(80)
                        ))],
                        is_error: false,
                    }],
                    phase: None,
                });
            }
        }

        for (label, msgs, iters) in [
            ("agentic_64turn", &agentic, 400usize),
            ("plain_64turn", &plain, 400usize),
            ("parallel_3x32turn", &parallel, 400usize),
        ] {
            let expected =
                reference_template_messages(msgs, ToolChoice::Auto, &[], true).unwrap();
            let actual = template_messages(msgs, ToolChoice::Auto, &[], true).unwrap();
            assert_eq!(
                serde_json::to_string(&actual).unwrap(),
                serde_json::to_string(&expected).unwrap(),
                "{label} parity mismatch"
            );

            // Warm both paths and alternate order across rounds to avoid warm-up bias.
            let mut sink = 0usize;
            for _ in 0..32 {
                sink ^= reference_template_messages(msgs, ToolChoice::Auto, &[], true)
                    .unwrap()
                    .len();
                sink ^= template_messages(msgs, ToolChoice::Auto, &[], true)
                    .unwrap()
                    .len();
            }
            let mut base_total_ns = 0u128;
            let mut new_total_ns = 0u128;
            const ROUNDS: usize = 4;
            let per_round = iters / ROUNDS;
            for round in 0..ROUNDS {
                if round % 2 == 0 {
                    let t0 = std::time::Instant::now();
                    for _ in 0..per_round {
                        sink ^= reference_template_messages(msgs, ToolChoice::Auto, &[], true)
                            .unwrap()
                            .len();
                    }
                    base_total_ns += t0.elapsed().as_nanos();
                    let t1 = std::time::Instant::now();
                    for _ in 0..per_round {
                        sink ^= template_messages(msgs, ToolChoice::Auto, &[], true)
                            .unwrap()
                            .len();
                    }
                    new_total_ns += t1.elapsed().as_nanos();
                } else {
                    let t1 = std::time::Instant::now();
                    for _ in 0..per_round {
                        sink ^= template_messages(msgs, ToolChoice::Auto, &[], true)
                            .unwrap()
                            .len();
                    }
                    new_total_ns += t1.elapsed().as_nanos();
                    let t0 = std::time::Instant::now();
                    for _ in 0..per_round {
                        sink ^= reference_template_messages(msgs, ToolChoice::Auto, &[], true)
                            .unwrap()
                            .len();
                    }
                    base_total_ns += t0.elapsed().as_nanos();
                }
            }
            let total_iters = (per_round * ROUNDS) as f64;
            let base_us = base_total_ns as f64 / (total_iters * 1000.0);
            let new_us = new_total_ns as f64 / (total_iters * 1000.0);
            std::hint::black_box(sink);
            println!(
                "BENCH {label} (msgs={}): base={base_us:.1} us/call new={new_us:.1} us/call speedup={:.2}x",
                msgs.len(),
                base_us / new_us
            );
        }
    }
}
