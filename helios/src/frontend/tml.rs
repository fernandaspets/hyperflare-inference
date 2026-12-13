/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! TMLv0 prompt encoding: typed message frames delimited by control tokens.
//!
//! Each frame is a role header, an optional author or tool name, one content-kind
//! token, an ordinary-text body and `<|end_message|>`. Bodies are encoded without
//! the added vocabulary, so control-token spellings in conversation text stay
//! ordinary text. The reference is Thinking Machines' tml-renderers 0.4.1
//! `renderers.Inkling2` over OpenAI Chat messages, recorded in
//! tests/frontend/inkling2_tml.json.

use super::{Frontend, Json, Map, RenderedPrompt, deepseek::invalid};
use crate::Result;
use std::collections::HashMap;
use std::fmt::Write as _;

/// Named efforts accepted by the checkpoint chat template; TMLv0 encodes the number.
const EFFORTS: [(&str, f64); 7] = [
    ("none", 0.0),
    ("minimal", 0.1),
    ("low", 0.2),
    ("medium", 0.7),
    ("high", 0.9),
    ("xhigh", 0.99),
    ("max", 0.99),
];
const DEFAULT_EFFORT: f64 = 0.9;
const MAX_EFFORT: f64 = 1.0;
const EFFORT_ERROR: &str =
    "reasoning_effort must be none, minimal, low, medium, high, xhigh, max, or a number from 0 through 1";

pub(super) fn effort_level(name: &str) -> bool {
    EFFORTS.iter().any(|(level, _)| *level == name)
}

#[inline]
fn effort_hundredths(effort: f64) -> u32 {
    let thousandths = (effort * 1000.0).round_ties_even();
    (thousandths / 1000.0 * 100.0).round_ties_even() as u32
}

/// The effort as TMLv0 displays it: thousandths, then hundredths, both rounded
/// half to even in binary floating point, without trailing zeros.
#[cfg(test)]
pub(crate) fn effort_text(effort: f64) -> String {
    match effort_hundredths(effort) {
        0 => "0".into(),
        100 => "1".into(),
        hundredths if hundredths % 10 == 0 => format!("0.{}", hundredths / 10),
        hundredths => format!("0.{hundredths:02}"),
    }
}

/// Formats `"Thinking effort level: <effort>"` on the stack with zero heap allocation
/// for validated efforts in `0.0..=1.0`.
struct ThinkingLabel {
    buf: [u8; 32],
    len: usize,
}

impl ThinkingLabel {
    fn new(effort: f64) -> Self {
        const PREFIX: &[u8] = b"Thinking effort level: ";
        let mut buf = [0u8; 32];
        buf[..PREFIX.len()].copy_from_slice(PREFIX);
        let mut len = PREFIX.len();
        let hundredths = effort_hundredths(effort);
        debug_assert!(hundredths <= 100);
        match hundredths {
            0 => {
                buf[len] = b'0';
                len += 1;
            }
            100 => {
                buf[len] = b'1';
                len += 1;
            }
            h if h % 10 == 0 => {
                buf[len] = b'0';
                buf[len + 1] = b'.';
                buf[len + 2] = b'0' + (h / 10) as u8;
                len += 3;
            }
            h => {
                buf[len] = b'0';
                buf[len + 1] = b'.';
                buf[len + 2] = b'0' + (h / 10) as u8;
                buf[len + 3] = b'0' + (h % 10) as u8;
                len += 4;
            }
        }
        Self { buf, len }
    }

    #[inline]
    fn as_str(&self) -> &str {
        std::str::from_utf8(&self.buf[..self.len]).expect("thinking label is ASCII")
    }
}

/// Returns whether TMLv0 thinking frames are enabled for `options` merged over `frontend.defaults`.
pub(crate) fn thinking_enabled(frontend: &Frontend, options: &Map<String, Json>) -> bool {
    MergedOptions::new(frontend, options)
        .and_then(|merged| effort(&merged))
        .map_or(true, |value| effort_hundredths(value) != 0)
}

fn effort(options: &MergedOptions<'_>) -> Result<f64> {
    match options.get("enable_thinking").filter(|v| !v.is_null()) {
        Some(Json::Bool(false)) => return Ok(0.0),
        Some(Json::Bool(true)) | None => {}
        Some(_) => return Err(invalid("enable_thinking must be a boolean")),
    }
    let value = match options.get("reasoning_effort").filter(|v| !v.is_null()) {
        None => DEFAULT_EFFORT,
        Some(Json::String(name)) => EFFORTS
            .iter()
            .find(|(level, _)| *level == name.trim())
            .map(|(_, value)| *value)
            .ok_or_else(|| invalid(EFFORT_ERROR))?,
        Some(Json::Number(number)) => number.as_f64().ok_or_else(|| invalid(EFFORT_ERROR))?,
        Some(_) => return Err(invalid(EFFORT_ERROR)),
    };
    if !(0.0..=MAX_EFFORT).contains(&value) {
        return Err(invalid(EFFORT_ERROR));
    }
    Ok(value)
}

/// Finds the first byte in `bytes` that requires JSON escaping (`< 0x20`, `'"'`, or `'\\'`),
/// scanning 8 bytes per word in safe Rust.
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
        // In each term, a lane borrows into a higher lane only when that lower lane sets
        // its own 0x80 bit, so `hit == 0` iff none of the 8 bytes requires escaping and
        // `hit.trailing_zeros() >> 3` names the exact lowest matching byte.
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

/// Appends a JSON-quoted string directly to `output` with zero intermediate heap allocation,
/// matching `serde_json::to_string` byte-for-byte.
#[inline]
fn write_json_string(value: &str, output: &mut String) {
    output.push('"');
    let mut rest = value;
    while let Some(pos) = find_json_escape_byte(rest.as_bytes()) {
        if pos > 0 {
            output.push_str(&rest[..pos]);
        }
        let b = rest.as_bytes()[pos];
        match b {
            b'"' => output.push_str("\\\""),
            b'\\' => output.push_str("\\\\"),
            0x08 => output.push_str("\\b"),
            0x0c => output.push_str("\\f"),
            b'\n' => output.push_str("\\n"),
            b'\r' => output.push_str("\\r"),
            b'\t' => output.push_str("\\t"),
            _ => {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                let esc = [
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX[(b >> 4) as usize],
                    HEX[(b & 0x0f) as usize],
                ];
                output.push_str(std::str::from_utf8(&esc).expect("hex escape is ASCII"));
            }
        }
        rest = &rest[pos + 1..];
    }
    output.push_str(rest);
    output.push('"');
}

#[inline]
fn write_u64(mut value: u64, output: &mut String) {
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (value % 10) as u8;
        value /= 10;
        if value == 0 {
            break;
        }
    }
    output.push_str(std::str::from_utf8(&buf[pos..]).expect("ASCII decimal digits"));
}

#[inline]
fn write_i64(value: i64, output: &mut String) {
    if value < 0 {
        output.push('-');
        write_u64(value.unsigned_abs(), output);
    } else {
        write_u64(value as u64, output);
    }
}

#[inline]
fn object_keys_sorted(values: &Map<String, Json>) -> bool {
    let mut prev: Option<&str> = None;
    for key in values.keys() {
        if let Some(p) = prev
            && p > key.as_str()
        {
            return false;
        }
        prev = Some(key.as_str());
    }
    true
}

/// Compact JSON as tml-renderers writes it. Tool declarations sort object keys
/// recursively and spell floats with an explicit sign on positive exponents
/// (`1e+20`); call arguments keep request key order and spell floats as `1e20`.
/// Both use the shortest round-trip digits.
fn write_json_inner<'a, const SORT_KEYS: bool, const EXPONENT_SIGN: bool>(
    value: &'a Json,
    output: &mut String,
    scratch: &mut Vec<(&'a str, &'a Json)>,
) {
    match value {
        Json::Null => output.push_str("null"),
        Json::Bool(true) => output.push_str("true"),
        Json::Bool(false) => output.push_str("false"),
        Json::Number(number) if number.is_f64() => {
            let mut buffer = ryu::Buffer::new();
            let text = buffer.format_finite(number.as_f64().unwrap());
            if EXPONENT_SIGN
                && let Some((mantissa, exponent)) = text.split_once('e')
                && !exponent.starts_with('-')
            {
                output.push_str(mantissa);
                output.push_str("e+");
                output.push_str(exponent);
            } else {
                output.push_str(text);
            }
        }
        Json::Number(number) => {
            if let Some(v) = number.as_u64() {
                write_u64(v, output);
            } else if let Some(v) = number.as_i64() {
                write_i64(v, output);
            } else {
                let _ = write!(output, "{number}");
            }
        }
        Json::String(text) => write_json_string(text, output),
        Json::Array(values) => {
            output.push('[');
            for (index, item) in values.iter().enumerate() {
                if index != 0 {
                    output.push(',');
                }
                write_json_inner::<SORT_KEYS, EXPONENT_SIGN>(item, output, scratch);
            }
            output.push(']');
        }
        Json::Object(values) => {
            write_json_object::<SORT_KEYS, EXPONENT_SIGN>(values, output, scratch);
        }
    }
}

fn write_json_object<'a, const SORT_KEYS: bool, const EXPONENT_SIGN: bool>(
    values: &'a Map<String, Json>,
    output: &mut String,
    scratch: &mut Vec<(&'a str, &'a Json)>,
) {
    output.push('{');
    if !SORT_KEYS || values.len() <= 1 || object_keys_sorted(values) {
        for (index, (key, value)) in values.iter().enumerate() {
            if index != 0 {
                output.push(',');
            }
            write_json_string(key, output);
            output.push(':');
            write_json_inner::<SORT_KEYS, EXPONENT_SIGN>(value, output, scratch);
        }
    } else {
        let base = scratch.len();
        scratch.extend(values.iter().map(|(k, v)| (k.as_str(), v)));
        scratch[base..].sort_unstable_by_key(|&(k, _)| k);
        let end = scratch.len();
        for i in base..end {
            if i != base {
                output.push(',');
            }
            let (key, value) = scratch[i];
            write_json_string(key, output);
            output.push(':');
            write_json_inner::<SORT_KEYS, EXPONENT_SIGN>(value, output, scratch);
        }
        scratch.truncate(base);
    }
    output.push('}');
}

/// Streams tool declarations directly in canonical sorted key order
/// (`description`, `name`, `parameters`, `type`) without cloning parameter schemas
/// or building intermediate `serde_json::Value` trees.
fn declarations(tools: &[Json]) -> Result<String> {
    let mut output = String::with_capacity(tools.len().saturating_mul(256).max(2));
    let mut scratch: Vec<(&str, &Json)> = Vec::new();
    output.push('[');
    for (index, tool) in tools.iter().enumerate() {
        let function = tool
            .get("function")
            .filter(|v| v.is_object())
            .ok_or_else(|| invalid("TMLv0 tools must declare a function object"))?;
        let name = function["name"]
            .as_str()
            .ok_or_else(|| invalid("tool requires a name"))?;
        let description = match function.get("description").filter(|v| !v.is_null()) {
            None => "",
            Some(Json::String(text)) => text,
            Some(_) => return Err(invalid("tool description must be text")),
        };
        let parameters = match function.get("parameters").filter(|v| !v.is_null()) {
            None => None,
            Some(Json::Object(map)) => Some(map),
            Some(_) => return Err(invalid("tool parameters must be a JSON object")),
        };
        if index != 0 {
            output.push(',');
        }
        output.push_str("{\"description\":");
        write_json_string(description, &mut output);
        output.push_str(",\"name\":");
        write_json_string(name, &mut output);
        output.push_str(",\"parameters\":");
        match parameters {
            None => output.push_str("{}"),
            Some(map) => write_json_object::<true, true>(map, &mut output, &mut scratch),
        }
        output.push_str(",\"type\":\"function\"}");
    }
    output.push(']');
    Ok(output)
}

/// Call arguments with sorted top-level keys and nested values in request order,
/// streamed directly into `output` without intermediate key/value allocations.
fn write_arguments_into(name: &str, value: &Json, output: &mut String) -> Result<()> {
    const INLINE_TOP_KEYS: usize = 16;

    let parsed;
    let object = match value {
        Json::String(text) => {
            parsed = serde_json::from_str::<Json>(text)
                .map_err(|_| invalid("tool arguments must contain a JSON object"))?;
            &parsed
        }
        other => other,
    }
    .as_object()
    .ok_or_else(|| invalid("tool arguments must contain a JSON object"))?;

    output.clear();
    output.push_str("{\"name\":");
    write_json_string(name, output);
    output.push_str(",\"args\":{");
    let mut scratch = Vec::new();
    if object.len() <= 1 || object_keys_sorted(object) {
        for (index, (key, val)) in object.iter().enumerate() {
            if index != 0 {
                output.push(',');
            }
            write_json_string(key, output);
            output.push(':');
            write_json_inner::<false, false>(val, output, &mut scratch);
        }
    } else if object.len() <= INLINE_TOP_KEYS {
        let mut entries = [("", &Json::Null); INLINE_TOP_KEYS];
        let len = object.len();
        for (dst, (k, v)) in entries[..len].iter_mut().zip(object.iter()) {
            *dst = (k.as_str(), v);
        }
        entries[..len].sort_unstable_by_key(|&(k, _)| k);
        for (index, &(key, val)) in entries[..len].iter().enumerate() {
            if index != 0 {
                output.push(',');
            }
            write_json_string(key, output);
            output.push(':');
            write_json_inner::<false, false>(val, output, &mut scratch);
        }
    } else {
        let mut entries: Vec<(&str, &Json)> = object.iter().map(|(k, v)| (k.as_str(), v)).collect();
        entries.sort_unstable_by_key(|&(k, _)| k);
        for (index, (key, val)) in entries.into_iter().enumerate() {
            if index != 0 {
                output.push(',');
            }
            write_json_string(key, output);
            output.push(':');
            write_json_inner::<false, false>(val, output, &mut scratch);
        }
    }
    output.push_str("}}");
    Ok(())
}

#[cfg(test)]
fn arguments(name: &str, value: &Json) -> Result<String> {
    let mut output = String::with_capacity(64);
    write_arguments_into(name, value, &mut output)?;
    Ok(output)
}

#[derive(Clone, Copy)]
#[repr(usize)]
enum Control {
    User = 0,
    Model = 1,
    System = 2,
    Tool = 3,
    Text = 4,
    Thinking = 5,
    Xml = 6,
    Image = 7,
    Invoke = 8,
    ToolError = 9,
    End = 10,
    EndSampling = 11,
}

const CONTROL_COUNT: usize = 12;

struct Tokens {
    ids: [u32; CONTROL_COUNT],
}

impl Tokens {
    fn new(frontend: &Frontend) -> Result<Self> {
        let vocabulary = frontend.tokenizer.get_added_vocabulary().get_vocab();
        let id = |name: &str| {
            vocabulary
                .get(name)
                .copied()
                .ok_or_else(|| invalid(format!("TMLv0 tokenizer lacks the {name} control token")))
        };
        Ok(Self {
            ids: [
                id("<|message_user|>")?,
                id("<|message_model|>")?,
                id("<|message_system|>")?,
                id("<|message_tool|>")?,
                id("<|content_text|>")?,
                id("<|content_thinking|>")?,
                id("<|content_xml|>")?,
                id("<|content_image|>")?,
                id("<|content_invoke_tool_json|>")?,
                id("<|content_tool_error|>")?,
                id("<|end_message|>")?,
                id("<|content_model_end_sampling|>")?,
            ],
        })
    }

    #[inline]
    fn id(&self, control: Control) -> u32 {
        self.ids[control as usize]
    }
}

struct Prompt<'a> {
    frontend: &'a Frontend,
    tokens: Tokens,
    control_text: [Option<String>; CONTROL_COUNT],
    placeholder_text: Option<(u32, String)>,
    empty_ordinary: Option<Vec<u32>>,
    token_ids: Vec<u32>,
    text: String,
    boundaries: Vec<usize>,
    image_sources: Vec<String>,
}

impl<'a> Prompt<'a> {
    fn new(frontend: &'a Frontend, tokens: Tokens) -> Self {
        Self {
            frontend,
            tokens,
            control_text: std::array::from_fn(|_| None),
            placeholder_text: None,
            empty_ordinary: None,
            token_ids: Vec::new(),
            text: String::new(),
            boundaries: Vec::new(),
            image_sources: Vec::new(),
        }
    }

    fn control(&mut self, control: Control) -> Result<()> {
        let idx = control as usize;
        let id = self.tokens.ids[idx];
        self.token_ids.push(id);
        let text = match &self.control_text[idx] {
            Some(cached) => cached.as_str(),
            None => {
                let decoded = self.frontend.decode(&[id], false)?;
                self.control_text[idx].insert(decoded).as_str()
            }
        };
        self.text.push_str(text);
        Ok(())
    }

    fn control_placeholder(&mut self, id: u32) -> Result<()> {
        self.token_ids.push(id);
        let text = match &self.placeholder_text {
            Some((cached_id, cached)) if *cached_id == id => cached.as_str(),
            _ => {
                let decoded = self.frontend.decode(&[id], false)?;
                &self.placeholder_text.insert((id, decoded)).1
            }
        };
        self.text.push_str(text);
        Ok(())
    }

    fn end_token_text_len(&mut self) -> Result<usize> {
        let idx = Control::End as usize;
        if let Some(cached) = &self.control_text[idx] {
            Ok(cached.len())
        } else {
            let decoded = self.frontend.decode(&[self.tokens.id(Control::End)], false)?;
            Ok(self.control_text[idx].insert(decoded).len())
        }
    }

    fn ordinary(&mut self, text: &str) -> Result<()> {
        if text.is_empty() {
            let ids = match &self.empty_ordinary {
                Some(cached) => cached.as_slice(),
                None => {
                    let encoded = self.frontend.encode_ordinary("")?;
                    self.empty_ordinary.insert(encoded).as_slice()
                }
            };
            if !ids.is_empty() {
                self.token_ids.extend_from_slice(ids);
            }
            return Ok(());
        }
        self.token_ids.extend(self.frontend.encode_ordinary(text)?);
        self.text.push_str(text);
        Ok(())
    }

    fn frame(&mut self, role: Control, name: &str, kind: Control, body: &str) -> Result<()> {
        self.control(role)?;
        self.ordinary(name)?;
        self.control(kind)?;
        self.ordinary(body)?;
        self.control(Control::End)
    }

    fn boundary(&mut self) {
        self.boundaries.push(self.token_ids.len());
    }

    /// Frames for message content: text parts and image placeholders, one frame each.
    /// `text_kind` is the content-kind token of the text frames.
    fn content(
        &mut self,
        role: Control,
        name: &str,
        text_kind: Control,
        content: &Json,
        hints: &[Json],
    ) -> Result<()> {
        let parts = match content {
            Json::Null => return Ok(()),
            Json::String(text) => {
                self.frame(role, name, text_kind, text)?;
                if hints.iter().any(|h| h.as_u64() == Some(1)) {
                    self.boundary();
                }
                return Ok(());
            }
            Json::Array(parts) => parts,
            _ => return Err(invalid("message content must be text or content blocks")),
        };
        for (index, part) in parts.iter().enumerate() {
            match part["type"].as_str() {
                Some("text") => {
                    let text = part["text"]
                        .as_str()
                        .ok_or_else(|| invalid("text content must be a string"))?;
                    self.frame(role, name, text_kind, text)?;
                }
                Some("image_url") => {
                    let url = part["image_url"]["url"]
                        .as_str()
                        .ok_or_else(|| invalid("image_url.url must be a string"))?;
                    let placeholder = self.frontend.image_placeholder_token_id.ok_or_else(|| {
                        invalid("image inputs require a prepared image placeholder token ID")
                    })?;
                    self.control(role)?;
                    self.ordinary(name)?;
                    self.control(Control::Image)?;
                    self.control_placeholder(placeholder)?;
                    self.control(Control::End)?;
                    self.image_sources.push(url.to_owned());
                }
                _ => return Err(invalid("unsupported TMLv0 content block")),
            }
            let target = (index + 1) as u64;
            if hints.iter().any(|h| h.as_u64() == Some(target)) {
                self.boundary();
            }
        }
        Ok(())
    }
}

fn text_field<'a>(message: &'a Json, field: &str) -> Result<Option<&'a str>> {
    match message.get(field).filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(Json::String(text)) => Ok(Some(text)),
        Some(_) => Err(invalid(format!("{field} must be text"))),
    }
}

fn continuation(options: &MergedOptions<'_>) -> Result<Option<&'static str>> {
    match options.get("continue_final_message") {
        None | Some(Json::Null | Json::Bool(false)) => Ok(None),
        Some(Json::Bool(true)) => Ok(Some("content")),
        Some(Json::String(field)) if field.is_empty() => Ok(None),
        Some(Json::String(field)) if field == "content" => Ok(Some("content")),
        Some(Json::String(field)) if field == "reasoning_content" => Ok(Some("reasoning_content")),
        Some(_) => Err(invalid(
            "continue_final_message must be a boolean, content, or reasoning_content",
        )),
    }
}

const OPTIONS: [&str; 7] = [
    "reasoning_effort", "enable_thinking", "add_generation_prompt", "continue_final_message", "tools",
    "tool_choice", "documents",
];
const TOKEN_DEFAULTS: [&str; 8] = [
    "bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token",
    "additional_special_tokens",
];

/// Zero-clone borrowed view of request `options` overlaid onto `frontend.defaults`.
struct MergedOptions<'a> {
    defaults: &'a Map<String, Json>,
    options: &'a Map<String, Json>,
}

impl<'a> MergedOptions<'a> {
    fn new(frontend: &'a Frontend, options: &'a Map<String, Json>) -> Result<Self> {
        if let Some(key) = options.keys().find(|key| !OPTIONS.contains(&key.as_str())) {
            return Err(invalid(format!("unsupported TMLv0 prompt option: {key}")));
        }
        if let Some(key) = frontend
            .defaults
            .keys()
            .find(|key| !OPTIONS.contains(&key.as_str()) && !TOKEN_DEFAULTS.contains(&key.as_str()))
        {
            return Err(invalid(format!("unsupported TMLv0 prompt option: {key}")));
        }
        let merged = Self {
            defaults: &frontend.defaults,
            options,
        };
        if merged.get("documents").is_some_and(|v| !v.is_null()) {
            return Err(invalid("TMLv0 prompt encoding does not support documents"));
        }
        match merged.get("tool_choice").filter(|v| !v.is_null()) {
            None => {}
            Some(Json::String(choice))
                if matches!(choice.as_str(), "auto" | "none" | "required") => {}
            Some(_) => return Err(invalid("tool_choice must be auto, none, or required")),
        }
        if !matches!(
            merged.get("add_generation_prompt"),
            None | Some(Json::Null | Json::Bool(_))
        ) {
            return Err(invalid("add_generation_prompt must be a boolean"));
        }
        Ok(merged)
    }

    #[inline]
    fn get(&self, key: &str) -> Option<&'a Json> {
        self.options.get(key).or_else(|| self.defaults.get(key))
    }
}

#[inline]
fn preamble_key_matches(prev_key: &str, thinking: &str, declaration: Option<&str>) -> bool {
    let decl = declaration.unwrap_or("");
    prev_key.len() == thinking.len() + 1 + decl.len()
        && prev_key.as_bytes()[thinking.len()] == 0
        && prev_key.starts_with(thinking)
        && prev_key.ends_with(decl)
}

pub(super) fn validate_defaults(frontend: &Frontend) -> Result<()> {
    Tokens::new(frontend)?;
    render(frontend, &[serde_json::json!({"role":"user","content":""})], &Map::new()).map(|_| ())
}

pub(super) fn render(
    frontend: &Frontend,
    messages: &[Json],
    options: &Map<String, Json>,
) -> Result<RenderedPrompt> {
    Ok(render_with_prefix(frontend, messages, options, None, false)?.0)
}

pub(super) fn render_with_prefix<'a>(
    frontend: &Frontend,
    messages: &'a [Json],
    options: &Map<String, Json>,
    previous: Option<&'a super::RenderedPrefix>,
    build_prefix: bool,
) -> Result<(RenderedPrompt, Option<super::RenderedPrefix>, usize)> {
    if messages.is_empty() {
        return Err(invalid("cannot encode an empty conversation"));
    }
    let options = MergedOptions::new(frontend, options)?;
    let effort = effort(&options)?;
    let continued = continuation(&options)?;
    if continued.is_some() && options.get("add_generation_prompt") == Some(&Json::Bool(true)) {
        return Err(invalid(
            "continue_final_message and add_generation_prompt are not compatible",
        ));
    }
    if continued.is_some() && messages.last().is_none_or(|m| m["role"] != "assistant") {
        return Err(invalid("continue_final_message requires a final assistant message"));
    }
    let tools = match options.get("tools").filter(|v| !v.is_null()) {
        None => &[][..],
        Some(Json::Array(tools)) => tools.as_slice(),
        Some(_) => return Err(invalid("tools must be an array")),
    };
    let mut prompt = Prompt::new(frontend, Tokens::new(frontend)?);
    let declaration = (!tools.is_empty()).then(|| declarations(tools)).transpose()?;
    let first_turn = messages
        .iter()
        .position(|m| m["role"] != "system")
        .unwrap_or(messages.len());
    let thinking = ThinkingLabel::new(effort);
    let thinking_str = thinking.as_str();
    // The leading system messages come first so that a shared system prompt stays a
    // reusable prefix when the tools differ; SGLang and tinker-cookbook use this order.
    let preamble = |prompt: &mut Prompt<'_>| -> Result<()> {
        if let Some(body) = &declaration {
            prompt.frame(Control::System, "tool_declare", Control::Xml, body)?;
            prompt.boundary();
        }
        prompt.frame(Control::System, "", Control::Text, thinking_str)?;
        prompt.boundary();
        Ok(())
    };
    // A tool result without a name takes the most recent preceding call with its ID.
    let mut calls: HashMap<&'a str, &'a str> = HashMap::new();
    let mut message_ends = if build_prefix {
        Vec::with_capacity(messages.len())
    } else {
        Vec::new()
    };
    let mut call_bindings = Vec::new();
    let mut arg_buf = String::new();
    let mut start_index = 0usize;
    let mut reused_tokens = 0usize;
    if continued.is_none()
        && let Some(super::RenderedPrefix {
            kind: super::prefix::PrefixKind::Tml {
                preamble_key: prev_key,
                messages: prev_messages,
                message_ends: prev_ends,
                call_bindings: prev_bindings,
                text: prev_text,
                token_ids: prev_ids,
                boundaries: prev_boundaries,
                image_sources: prev_images,
                first_turn: prev_first_turn,
            },
        }) = previous
        && preamble_key_matches(prev_key, thinking_str, declaration.as_deref())
        && *prev_first_turn == first_turn
        && prev_messages.len() == prev_ends.len()
    {
        let matched = messages
            .iter()
            .zip(prev_messages.iter())
            .take_while(|(a, b)| super::prefix::json_eq_ordered(a, b))
            .count();
        if matched > 0 {
            let (text_end, tok_end, img_end, bnd_end) = prev_ends[matched - 1];
            prompt.text.reserve(text_end);
            prompt.text.push_str(&prev_text[..text_end]);
            prompt.token_ids.reserve(tok_end);
            prompt.token_ids.extend_from_slice(&prev_ids[..tok_end]);
            prompt.image_sources.extend_from_slice(&prev_images[..img_end]);
            prompt.boundaries.extend_from_slice(&prev_boundaries[..bnd_end]);
            if build_prefix {
                message_ends.extend_from_slice(&prev_ends[..matched]);
                if !prev_bindings.is_empty() {
                    call_bindings.reserve(prev_bindings.len());
                }
            }
            for (msg_idx, id, name) in prev_bindings {
                if *msg_idx < matched {
                    calls.insert(id.as_str(), name.as_str());
                    if build_prefix {
                        call_bindings.push((*msg_idx, id.clone(), name.clone()));
                    }
                }
            }
            start_index = matched;
            reused_tokens = tok_end;
        }
    }
    for (index, message) in messages.iter().enumerate().skip(start_index) {
        if index == first_turn {
            preamble(&mut prompt)?;
        }
        let role = message["role"]
            .as_str()
            .ok_or_else(|| invalid("message requires a role"))?;
        let hints = message["_checkpoint_hints"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let content = message.get("content").unwrap_or(&Json::Null);
        match role {
            "system" | "user" => {
                let header = if role == "system" {
                    Control::System
                } else {
                    Control::User
                };
                prompt.content(header, "", Control::Text, content, hints)?;
            }
            "tool" => {
                // A result's own name wins over the name of its call, as in tml-renderers.
                let name = match text_field(message, "name")?.filter(|name| !name.is_empty()) {
                    Some(name) => name,
                    None => text_field(message, "tool_call_id")?
                        .and_then(|id| calls.get(id).copied())
                        .unwrap_or(""),
                };
                // A failed result's text frames carry the tool-error content kind.
                let kind = match message.get("is_error").filter(|v| !v.is_null()) {
                    None | Some(Json::Bool(false)) => Control::Text,
                    Some(Json::Bool(true)) => Control::ToolError,
                    Some(_) => return Err(invalid("is_error must be a boolean")),
                };
                prompt.content(Control::Tool, name, kind, content, hints)?;
            }
            "assistant" => {
                let last = index + 1 == messages.len();
                let open = continued.filter(|_| last);
                let reasoning =
                    text_field(message, "reasoning_content")?.filter(|text| !text.is_empty());
                let tool_calls = match message.get("tool_calls").filter(|v| !v.is_null()) {
                    None => &[][..],
                    Some(Json::Array(calls)) => calls.as_slice(),
                    Some(_) => return Err(invalid("tool_calls must be an array")),
                };
                let has_content = match content {
                    Json::Null => false,
                    Json::String(s) => !s.is_empty(),
                    Json::Array(parts) => !parts.is_empty(),
                    _ => true,
                };
                match open {
                    Some("reasoning_content") if has_content || !tool_calls.is_empty() => {
                        return Err(invalid(
                            "continue_final_message=reasoning_content requires a final assistant message without content or tool calls",
                        ));
                    }
                    Some("content") if !tool_calls.is_empty() => {
                        return Err(invalid(
                            "continue_final_message requires a final assistant message without tool calls",
                        ));
                    }
                    _ => {}
                }
                if let Some(text) =
                    reasoning.or(open.filter(|f| *f == "reasoning_content").map(|_| ""))
                {
                    prompt.frame(Control::Model, "", Control::Thinking, text)?;
                }
                let text_frame = match open {
                    Some("content") => true,
                    Some(_) => false,
                    None => has_content || (reasoning.is_none() && tool_calls.is_empty()),
                };
                if text_frame {
                    if has_content {
                        if open == Some("content")
                            && content.as_array().is_some_and(|parts| {
                                parts.last().is_none_or(|part| part["type"] != "text")
                            })
                        {
                            return Err(invalid(
                                "continue_final_message requires the final assistant content to end in text",
                            ));
                        }
                        prompt.content(Control::Model, "", Control::Text, content, hints)?;
                    } else {
                        prompt.frame(Control::Model, "", Control::Text, "")?;
                        if hints.iter().any(|h| h.as_u64() == Some(1)) {
                            prompt.boundary();
                        }
                    }
                }
                for call in tool_calls {
                    let function = &call["function"];
                    let name = function["name"]
                        .as_str()
                        .ok_or_else(|| invalid("tool call requires a name"))?;
                    write_arguments_into(name, &function["arguments"], &mut arg_buf)?;
                    prompt.frame(Control::Model, name, Control::Invoke, &arg_buf)?;
                    if let Some(id) = call["id"].as_str() {
                        calls.insert(id, name);
                        if build_prefix {
                            call_bindings.push((index, id.to_owned(), name.to_owned()));
                        }
                    }
                }
                if open.is_some() {
                    // The final frame stays open for the continuation.
                    let end_len = prompt.end_token_text_len()?;
                    prompt.token_ids.pop();
                    prompt.text.truncate(prompt.text.len() - end_len);
                    break;
                }
                prompt.control(Control::EndSampling)?;
            }
            _ => return Err(invalid("unsupported TMLv0 message role")),
        }
        prompt.boundary();
        if build_prefix {
            message_ends.push((
                prompt.text.len(),
                prompt.token_ids.len(),
                prompt.image_sources.len(),
                prompt.boundaries.len(),
            ));
        }
    }
    if first_turn == messages.len() {
        preamble(&mut prompt)?;
    }
    let next_prefix =
        (build_prefix && continued.is_none() && message_ends.len() == messages.len()).then(|| {
            let decl = declaration.as_deref().unwrap_or("");
            let mut preamble_key = String::with_capacity(thinking_str.len() + 1 + decl.len());
            preamble_key.push_str(thinking_str);
            preamble_key.push('\0');
            preamble_key.push_str(decl);
            super::RenderedPrefix {
                kind: super::prefix::PrefixKind::Tml {
                    preamble_key,
                    messages: messages.to_vec(),
                    message_ends,
                    call_bindings,
                    text: prompt.text.clone(),
                    token_ids: prompt.token_ids.clone(),
                    boundaries: prompt.boundaries.clone(),
                    image_sources: prompt.image_sources.clone(),
                    first_turn,
                },
            }
        });
    let length = prompt.token_ids.len();
    let mut boundaries = std::mem::take(&mut prompt.boundaries);
    boundaries.retain(|&boundary| 0 < boundary && boundary < length);
    if !boundaries.is_sorted() {
        boundaries.sort_unstable();
    }
    boundaries.dedup();
    Ok((
        RenderedPrompt {
            text: prompt.text,
            token_ids: prompt.token_ids,
            image_sources: prompt.image_sources,
            image_checkpoint_hints: Vec::new(),
            ordinary: Vec::new(),
            message_boundaries: boundaries,
        },
        next_prefix,
        reused_tokens,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effort_display_rounds_thousandths_then_hundredths_half_to_even() {
        for (value, text) in [
            (0.0, "0"), (-0.0, "0"), (0.005, "0"), (0.0145, "0.01"), (0.015, "0.02"), (0.1, "0.1"),
            (0.123, "0.12"), (0.125, "0.12"), (0.545, "0.55"), (0.575, "0.57"), (0.9, "0.9"),
            (0.99, "0.99"), (0.995, "1"),
        ] {
            assert_eq!(effort_text(value), text, "{value}");
        }
    }

    #[test]
    fn effort_display_matches_the_reference_table() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/frontend/inkling2_tml.json");
        let golden: Json = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let efforts = golden["efforts"].as_array().unwrap();
        assert!(efforts.len() > 2000);
        for entry in efforts {
            let value = entry[0].as_f64().unwrap();
            let expected = entry[1].as_str().unwrap();
            assert_eq!(effort_text(value), expected, "{entry}");
            assert_eq!(
                ThinkingLabel::new(value).as_str(),
                format!("Thinking effort level: {expected}"),
                "{entry}"
            );
        }
    }

    #[test]
    fn declarations_sort_keys_recursively_and_sign_positive_exponents() {
        let tools = serde_json::json!([{"type":"function","function":{"name":"g","description":null,
            "parameters":{"z":{"b":1e20,"a":1e-7},"y":[0.00001,1e16,2.0,-0.0,3]}}}]);
        assert_eq!(
            declarations(tools.as_array().unwrap()).unwrap(),
            r#"[{"description":"","name":"g","parameters":{"y":[0.00001,1e+16,2.0,-0.0,3],"z":{"a":1e-7,"b":1e+20}},"type":"function"}]"#
        );
    }

    #[test]
    fn call_arguments_sort_only_top_level_keys() {
        assert_eq!(
            arguments("f", &serde_json::json!(r#"{"b":{"z":1,"y":1e20},"a":[1.50]}"#)).unwrap(),
            r#"{"name":"f","args":{"a":[1.5],"b":{"z":1,"y":1e20}}}"#
        );
        assert!(arguments("f", &serde_json::json!("[]")).is_err());
    }

    struct TempTokenizerFile(std::path::PathBuf);

    impl Drop for TempTokenizerFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn build_synthetic_tml_frontend(defaults: Map<String, Json>) -> (Frontend, TempTokenizerFile) {
        use sha2::{Digest, Sha256};
        use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
        use tokenizers::models::bpe::BPE;
        use tokenizers::pre_tokenizers::byte_level::ByteLevel as ByteLevelPre;
        use tokenizers::{AddedToken, DecoderWrapper, PreTokenizerWrapper, Tokenizer};

        let mut vocab = tokenizers::models::bpe::Vocab::default();
        // ByteLevel printable alphabet plus common ASCII tokens so synthetic text encodes cleanly.
        let mut next_id = 0u32;
        for byte in 0x20u8..=0x7eu8 {
            let ch = if byte == b' ' {
                "Ġ".to_string()
            } else {
                (byte as char).to_string()
            };
            vocab.entry(ch).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            });
        }
        for tok in [
            "Ċ", "ĉ", "č", "Ġthe", "Ġfunction", "Ġtool", "Ġcall", "Ġresult", "Ġthinking",
            "Ġeffort", "Ġlevel", "Thinking", "Ġfile", "Ġpath", "Ġline", "Ġsearch", "Ġerror",
            "Ġvalue", "Ġstring", "Ġobject", "Ġtrue", "Ġfalse", "Ġnull", "description", "parameters",
            "properties", "required", "type", "name", "args",
        ] {
            vocab.entry(tok.to_string()).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            });
        }
        let mut tokenizer = Tokenizer::new(
            BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .unk_token("<|unk|>".into())
                .build()
                .unwrap(),
        );
        tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::ByteLevel(
            ByteLevelPre::new(false, true, false),
        )));
        tokenizer.with_decoder(Some(DecoderWrapper::ByteLevel(ByteLevelDecoder::default())));
        let control_names = [
            "<|unk|>",
            "<|message_user|>",
            "<|message_model|>",
            "<|message_system|>",
            "<|message_tool|>",
            "<|content_text|>",
            "<|content_thinking|>",
            "<|content_xml|>",
            "<|content_image|>",
            "<|content_invoke_tool_json|>",
            "<|content_tool_error|>",
            "<|end_message|>",
            "<|content_model_end_sampling|>",
            "<|image_placeholder|>",
        ];
        tokenizer
            .add_special_tokens(
                control_names
                    .iter()
                    .map(|&name| AddedToken::from(name, true))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let placeholder_id = tokenizer.token_to_id("<|image_placeholder|>").unwrap();
        let bytes = tokenizer.to_string(false).unwrap().into_bytes();
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "flare-tml-test-{}-{seq}.json",
            std::process::id()
        ));
        std::fs::write(&path, &bytes).unwrap();
        let settings: super::super::FrontendSettings = serde_json::from_value(serde_json::json!({
            "tokenizer": {},
            "eos_token_ids": [],
            "prompt_encoder": 3,
            "image_placeholder_token_id": placeholder_id,
            "template_encoding": 0
        }))
        .unwrap();
        let frontend = Frontend::load_with_settings(
            super::super::FrontendAssets {
                tokenizer: super::super::Asset {
                    path: path.clone(),
                    sha256: format!("{:x}", Sha256::digest(&bytes)),
                    range: None,
                },
                tokens: Default::default(),
                chat_template: None,
            },
            defaults,
            &settings,
        )
        .unwrap();
        (frontend, TempTokenizerFile(path))
    }

    fn build_bench_tools(count: usize) -> Vec<Json> {
        let mut tools = Vec::with_capacity(count);
        for i in 0..count {
            tools.push(serde_json::json!({
                "type": "function",
                "function": {
                    "name": format!("workspace_tool_{i:02}"),
                    "description": format!("Inspect and update resource #{i} with \"quoted\" paths\\lines\nand bounds."),
                    "parameters": {
                        "type": "object",
                        "required": ["path", "mode", "limit"],
                        "additionalProperties": false,
                        "properties": {
                            "z_threshold": {"type": "number", "default": 1e20, "minimum": 1e-7, "maximum": 1e16},
                            "path": {"type": "string", "description": "Absolute file path inside the workspace"},
                            "mode": {"type": "string", "enum": ["read", "patch", "verify", "summarize"]},
                            "limit": {"type": "integer", "default": 256, "minimum": 1, "maximum": 4096},
                            "options": {
                                "type": "object",
                                "properties": {
                                    "recursive": {"type": "boolean", "default": true},
                                    "scale": {"type": "number", "default": 2.0},
                                    "neg_zero": {"type": "number", "default": -0.0},
                                    "tags": {"type": "array", "items": {"type": "string"}}
                                }
                            }
                        }
                    }
                }
            }));
        }
        tools
    }

    fn build_bench_messages(turns: usize) -> Vec<Json> {
        let mut messages = Vec::with_capacity(turns * 3 + 2);
        messages.push(serde_json::json!({
            "role": "system",
            "content": "You are a systems engineer optimizing an inference serving engine."
        }));
        for t in 0..turns {
            messages.push(serde_json::json!({
                "role": "user",
                "content": format!("Turn {t}: inspect file src/mod_{t}.rs around line {} and check bounds.", t * 17 + 5)
            }));
            messages.push(serde_json::json!({
                "role": "assistant",
                "reasoning_content": format!("Checking file layout and verifying constraints for step {t}."),
                "content": "",
                "tool_calls": [{
                    "id": format!("call_{t}"),
                    "type": "function",
                    "function": {
                        "name": format!("workspace_tool_{:02}", t % 32),
                        "arguments": format!(
                            r#"{{"z_threshold":1e20,"path":"src/mod_{t}.rs","mode":"read","limit":{},"options":{{"tags":["alpha","beta"],"recursive":true,"scale":1.50}}}}"#,
                            (t % 16) + 16
                        )
                    }
                }]
            }));
            messages.push(serde_json::json!({
                "role": "tool",
                "tool_call_id": format!("call_{t}"),
                "is_error": t % 7 == 6,
                "content": format!("Read {} lines from src/mod_{t}.rs; status ok={}.", (t % 16) + 16, t % 7 != 6)
            }));
        }
        messages.push(serde_json::json!({
            "role": "user",
            "content": "Summarize all findings and propose the next step."
        }));
        messages
    }

    fn fnv1a_bytes(mut h: u64, bytes: &[u8]) -> u64 {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
        h
    }

    fn fnv1a_u64(h: u64, v: u64) -> u64 {
        fnv1a_bytes(h, &v.to_le_bytes())
    }

    #[test]
    #[ignore = "microbenchmark for copied-binary 3-run A/B comparison"]
    fn bench_tml_frontend_hot_paths() {
        use std::hint::black_box;
        use std::time::Instant;

        let mut defaults = Map::new();
        defaults.insert("add_generation_prompt".into(), Json::Bool(true));
        defaults.insert("reasoning_effort".into(), Json::String("high".into()));
        let (frontend, _guard) = build_synthetic_tml_frontend(defaults);

        let tools_32 = build_bench_tools(32);
        let mut options = Map::new();
        options.insert("tools".into(), Json::Array(tools_32.clone()));
        options.insert("tool_choice".into(), Json::String("auto".into()));
        options.insert("reasoning_effort".into(), Json::String("high".into()));

        let arg_cases: Vec<(String, Json)> = (0..64)
            .map(|i| {
                let name = format!("workspace_tool_{:02}", i % 32);
                let val = if i % 2 == 0 {
                    Json::String(format!(
                        r#"{{"z_last":{{"b":1e20,"a":1e-7}},"path":"dir\\file_{i}.rs","limit":{i},"flags":[true,false,null,1.50],"msg":"line1\n\"quoted\""}}"#
                    ))
                } else {
                    serde_json::json!({
                        "z_last": {"b": 1e20, "a": 1e-7},
                        "path": format!("dir\\file_{i}.rs"),
                        "limit": i,
                        "flags": [true, false, null, 1.5],
                        "msg": "line1\n\"quoted\""
                    })
                };
                (name, val)
            })
            .collect();

        let messages_full = build_bench_messages(13); // 41 messages
        let mut messages_next = messages_full.clone();
        messages_next.push(serde_json::json!({
            "role": "assistant",
            "reasoning_content": "Reviewing prior tool outputs before answering.",
            "content": "All checked modules pass their invariants."
        }));
        messages_next.push(serde_json::json!({
            "role": "user",
            "content": "Now write the follow-up verification plan."
        }));
        let (_, prev_prefix, _) =
            render_with_prefix(&frontend, &messages_full, &options, None, true).unwrap();
        let prev_prefix = prev_prefix.unwrap();

        // Warmup
        for _ in 0..5 {
            black_box(thinking_enabled(&frontend, &options));
            black_box(declarations(&tools_32).unwrap());
            for (name, val) in &arg_cases {
                black_box(arguments(name, val).unwrap());
            }
            black_box(render(&frontend, &messages_full, &options).unwrap());
            black_box(
                render_with_prefix(&frontend, &messages_next, &options, Some(&prev_prefix), true)
                    .unwrap(),
            );
        }

        // 1. thinking_enabled with 32 tools in options
        let iters_think = 20_000usize;
        let t0 = Instant::now();
        let mut h_think = 0xcbf2_9ce4_8422_2325u64;
        for _ in 0..iters_think {
            let v = thinking_enabled(black_box(&frontend), black_box(&options));
            h_think = fnv1a_u64(h_think, u64::from(v));
        }
        let us_think = t0.elapsed().as_secs_f64() * 1e6 / iters_think as f64;
        eprintln!("BENCH thinking_enabled_32_tools us={us_think:.4} hash={h_think:016x}");

        // 2. declarations(32 tools)
        let iters_decl = 2_000usize;
        let t0 = Instant::now();
        let mut h_decl = 0xcbf2_9ce4_8422_2325u64;
        for _ in 0..iters_decl {
            let s = declarations(black_box(&tools_32)).unwrap();
            h_decl = fnv1a_bytes(h_decl, s.as_bytes());
        }
        let us_decl = t0.elapsed().as_secs_f64() * 1e6 / iters_decl as f64;
        eprintln!("BENCH declarations_32_tools us={us_decl:.4} hash={h_decl:016x}");

        // 3. arguments(64 calls)
        let iters_args = 1_500usize;
        let t0 = Instant::now();
        let mut h_args = 0xcbf2_9ce4_8422_2325u64;
        for _ in 0..iters_args {
            for (name, val) in black_box(&arg_cases) {
                let s = arguments(name, val).unwrap();
                h_args = fnv1a_bytes(h_args, s.as_bytes());
            }
        }
        let us_args = t0.elapsed().as_secs_f64() * 1e6 / iters_args as f64;
        eprintln!("BENCH arguments_64_calls us={us_args:.4} hash={h_args:016x}");

        // 4. render full 41-message conversation with 32 tools
        let iters_full = 200usize;
        let t0 = Instant::now();
        let mut h_full = 0xcbf2_9ce4_8422_2325u64;
        for _ in 0..iters_full {
            let r = render(black_box(&frontend), black_box(&messages_full), black_box(&options)).unwrap();
            h_full = fnv1a_bytes(h_full, r.text.as_bytes());
            for &id in &r.token_ids {
                h_full = fnv1a_u64(h_full, u64::from(id));
            }
            for &b in &r.message_boundaries {
                h_full = fnv1a_u64(h_full, b as u64);
            }
        }
        let us_full = t0.elapsed().as_secs_f64() * 1e6 / iters_full as f64;
        eprintln!("BENCH render_full_32t_41m us={us_full:.4} hash={h_full:016x}");

        // 5. render_with_prefix reusing 41 messages + appending 2 messages with 32 tools
        let iters_prefix = 500usize;
        let t0 = Instant::now();
        let mut h_prefix = 0xcbf2_9ce4_8422_2325u64;
        for _ in 0..iters_prefix {
            let (r, next, reused) = render_with_prefix(
                black_box(&frontend),
                black_box(&messages_next),
                black_box(&options),
                Some(black_box(&prev_prefix)),
                true,
            )
            .unwrap();
            h_prefix = fnv1a_u64(h_prefix, reused as u64);
            h_prefix = fnv1a_u64(h_prefix, u64::from(next.is_some()));
            h_prefix = fnv1a_bytes(h_prefix, r.text.as_bytes());
            for &id in &r.token_ids {
                h_prefix = fnv1a_u64(h_prefix, u64::from(id));
            }
            for &b in &r.message_boundaries {
                h_prefix = fnv1a_u64(h_prefix, b as u64);
            }
        }
        let us_prefix = t0.elapsed().as_secs_f64() * 1e6 / iters_prefix as f64;
        eprintln!("BENCH render_prefix_reuse_32t_43m us={us_prefix:.4} hash={h_prefix:016x}");
    }

    /// Verbatim pre-optimization TMLv0 prompt encoder used as the differential parity oracle.
    mod legacy {
        use super::super::{
            DEFAULT_EFFORT, EFFORT_ERROR, EFFORTS, Frontend, Json, MAX_EFFORT, Map, OPTIONS,
            RenderedPrompt, TOKEN_DEFAULTS, effort_text, invalid, text_field,
        };
        use crate::Result;

        pub(super) fn thinking_enabled(frontend: &Frontend, options: &Map<String, Json>) -> bool {
            merged_options(frontend, options)
                .and_then(|merged| effort(&merged))
                .map_or(true, |value| effort_text(value) != "0")
        }

        fn effort(options: &Map<String, Json>) -> Result<f64> {
            match options.get("enable_thinking").filter(|v| !v.is_null()) {
                Some(Json::Bool(false)) => return Ok(0.0),
                Some(Json::Bool(true)) | None => {}
                Some(_) => return Err(invalid("enable_thinking must be a boolean")),
            }
            let value = match options.get("reasoning_effort").filter(|v| !v.is_null()) {
                None => DEFAULT_EFFORT,
                Some(Json::String(name)) => EFFORTS
                    .iter()
                    .find(|(level, _)| *level == name.trim())
                    .map(|(_, value)| *value)
                    .ok_or_else(|| invalid(EFFORT_ERROR))?,
                Some(Json::Number(number)) => {
                    number.as_f64().ok_or_else(|| invalid(EFFORT_ERROR))?
                }
                Some(_) => return Err(invalid(EFFORT_ERROR)),
            };
            if !(0.0..=MAX_EFFORT).contains(&value) {
                return Err(invalid(EFFORT_ERROR));
            }
            Ok(value)
        }

        pub(super) fn write_json(
            value: &Json,
            sort_keys: bool,
            exponent_sign: bool,
            output: &mut String,
        ) {
            match value {
                Json::Number(number) if number.is_f64() => {
                    let mut buffer = ryu::Buffer::new();
                    let text = buffer.format_finite(number.as_f64().unwrap());
                    match text.split_once('e') {
                        Some((mantissa, exponent))
                            if exponent_sign && !exponent.starts_with('-') =>
                        {
                            output.push_str(mantissa);
                            output.push_str("e+");
                            output.push_str(exponent);
                        }
                        _ => output.push_str(text),
                    }
                }
                Json::Array(values) => {
                    output.push('[');
                    for (index, value) in values.iter().enumerate() {
                        if index != 0 {
                            output.push(',');
                        }
                        write_json(value, sort_keys, exponent_sign, output);
                    }
                    output.push(']');
                }
                Json::Object(values) => {
                    let mut entries: Vec<_> = values.iter().collect();
                    if sort_keys {
                        entries.sort_by(|left, right| left.0.cmp(right.0));
                    }
                    output.push('{');
                    for (index, (key, value)) in entries.into_iter().enumerate() {
                        if index != 0 {
                            output.push(',');
                        }
                        output.push_str(&serde_json::to_string(key).expect("strings serialize"));
                        output.push(':');
                        write_json(value, sort_keys, exponent_sign, output);
                    }
                    output.push('}');
                }
                other => output.push_str(&other.to_string()),
            }
        }

        pub(super) fn declarations(tools: &[Json]) -> Result<String> {
            let mut specs = Vec::with_capacity(tools.len());
            for tool in tools {
                let function = tool
                    .get("function")
                    .filter(|v| v.is_object())
                    .ok_or_else(|| invalid("TMLv0 tools must declare a function object"))?;
                let name = function["name"]
                    .as_str()
                    .ok_or_else(|| invalid("tool requires a name"))?;
                let description = match function.get("description").filter(|v| !v.is_null()) {
                    None => "",
                    Some(Json::String(text)) => text,
                    Some(_) => return Err(invalid("tool description must be text")),
                };
                let parameters = match function.get("parameters").filter(|v| !v.is_null()) {
                    None => Json::Object(Map::new()),
                    Some(value @ Json::Object(_)) => value.clone(),
                    Some(_) => return Err(invalid("tool parameters must be a JSON object")),
                };
                specs.push(serde_json::json!({
                    "description": description, "name": name, "parameters": parameters, "type": "function",
                }));
            }
            let mut output = String::new();
            write_json(&Json::Array(specs), true, true, &mut output);
            Ok(output)
        }

        pub(super) fn arguments(name: &str, value: &Json) -> Result<String> {
            let parsed;
            let object = match value {
                Json::String(text) => {
                    parsed = serde_json::from_str::<Json>(text)
                        .map_err(|_| invalid("tool arguments must contain a JSON object"))?;
                    &parsed
                }
                other => other,
            }
            .as_object()
            .ok_or_else(|| invalid("tool arguments must contain a JSON object"))?;
            let mut entries: Vec<_> = object.iter().collect();
            entries.sort_by(|left, right| left.0.cmp(right.0));
            let mut output = format!(
                "{{\"name\":{},\"args\":{{",
                serde_json::to_string(name).unwrap()
            );
            for (index, (key, value)) in entries.into_iter().enumerate() {
                if index != 0 {
                    output.push(',');
                }
                output.push_str(&serde_json::to_string(key).unwrap());
                output.push(':');
                write_json(value, false, false, &mut output);
            }
            output.push_str("}}");
            Ok(output)
        }

        struct LegacyTokens {
            user: u32,
            model: u32,
            system: u32,
            tool: u32,
            text: u32,
            thinking: u32,
            xml: u32,
            image: u32,
            invoke: u32,
            tool_error: u32,
            end: u32,
            end_sampling: u32,
        }

        impl LegacyTokens {
            fn new(frontend: &Frontend) -> Result<Self> {
                let vocabulary = frontend.tokenizer.get_added_vocabulary().get_vocab();
                let id = |name: &str| {
                    vocabulary.get(name).copied().ok_or_else(|| {
                        invalid(format!("TMLv0 tokenizer lacks the {name} control token"))
                    })
                };
                Ok(Self {
                    user: id("<|message_user|>")?,
                    model: id("<|message_model|>")?,
                    system: id("<|message_system|>")?,
                    tool: id("<|message_tool|>")?,
                    text: id("<|content_text|>")?,
                    thinking: id("<|content_thinking|>")?,
                    xml: id("<|content_xml|>")?,
                    image: id("<|content_image|>")?,
                    invoke: id("<|content_invoke_tool_json|>")?,
                    tool_error: id("<|content_tool_error|>")?,
                    end: id("<|end_message|>")?,
                    end_sampling: id("<|content_model_end_sampling|>")?,
                })
            }
        }

        struct LegacyPrompt<'a> {
            frontend: &'a Frontend,
            tokens: LegacyTokens,
            token_ids: Vec<u32>,
            text: String,
            boundaries: Vec<usize>,
            image_sources: Vec<String>,
        }

        impl LegacyPrompt<'_> {
            fn control(&mut self, id: u32) -> Result<()> {
                self.token_ids.push(id);
                self.text.push_str(&self.frontend.decode(&[id], false)?);
                Ok(())
            }

            fn ordinary(&mut self, text: &str) -> Result<()> {
                self.token_ids.extend(self.frontend.encode_ordinary(text)?);
                self.text.push_str(text);
                Ok(())
            }

            fn frame(&mut self, role: u32, name: &str, kind: u32, body: &str) -> Result<()> {
                self.control(role)?;
                self.ordinary(name)?;
                self.control(kind)?;
                self.ordinary(body)?;
                self.control(self.tokens.end)
            }

            fn boundary(&mut self) {
                self.boundaries.push(self.token_ids.len());
            }

            fn content(
                &mut self,
                role: u32,
                name: &str,
                text_kind: u32,
                content: &Json,
                hints: &[Json],
            ) -> Result<()> {
                let parts = match content {
                    Json::Null => return Ok(()),
                    Json::String(text) => {
                        self.frame(role, name, text_kind, text)?;
                        if hints.contains(&Json::from(1)) {
                            self.boundary();
                        }
                        return Ok(());
                    }
                    Json::Array(parts) => parts,
                    _ => return Err(invalid("message content must be text or content blocks")),
                };
                for (index, part) in parts.iter().enumerate() {
                    match part["type"].as_str() {
                        Some("text") => {
                            let text = part["text"]
                                .as_str()
                                .ok_or_else(|| invalid("text content must be a string"))?;
                            self.frame(role, name, text_kind, text)?;
                        }
                        Some("image_url") => {
                            let url = part["image_url"]["url"]
                                .as_str()
                                .ok_or_else(|| invalid("image_url.url must be a string"))?;
                            let placeholder =
                                self.frontend.image_placeholder_token_id.ok_or_else(|| {
                                    invalid(
                                        "image inputs require a prepared image placeholder token ID",
                                    )
                                })?;
                            self.control(role)?;
                            self.ordinary(name)?;
                            self.control(self.tokens.image)?;
                            self.control(placeholder)?;
                            self.control(self.tokens.end)?;
                            self.image_sources.push(url.to_owned());
                        }
                        _ => return Err(invalid("unsupported TMLv0 content block")),
                    }
                    if hints.contains(&Json::from(index + 1)) {
                        self.boundary();
                    }
                }
                Ok(())
            }
        }

        fn continuation(options: &Map<String, Json>) -> Result<Option<String>> {
            match options.get("continue_final_message") {
                None | Some(Json::Null | Json::Bool(false)) => Ok(None),
                Some(Json::Bool(true)) => Ok(Some("content".into())),
                Some(Json::String(field)) if field.is_empty() => Ok(None),
                Some(Json::String(field))
                    if field == "content" || field == "reasoning_content" =>
                {
                    Ok(Some(field.clone()))
                }
                Some(_) => Err(invalid(
                    "continue_final_message must be a boolean, content, or reasoning_content",
                )),
            }
        }

        fn merged_options(
            frontend: &Frontend,
            options: &Map<String, Json>,
        ) -> Result<Map<String, Json>> {
            if let Some(key) = options.keys().find(|key| !OPTIONS.contains(&key.as_str())) {
                return Err(invalid(format!("unsupported TMLv0 prompt option: {key}")));
            }
            let mut merged = frontend.defaults.clone();
            if let Some(key) = merged.keys().find(|key| {
                !OPTIONS.contains(&key.as_str()) && !TOKEN_DEFAULTS.contains(&key.as_str())
            }) {
                return Err(invalid(format!("unsupported TMLv0 prompt option: {key}")));
            }
            merged.extend(options.clone());
            if merged.get("documents").is_some_and(|v| !v.is_null()) {
                return Err(invalid("TMLv0 prompt encoding does not support documents"));
            }
            match merged.get("tool_choice").filter(|v| !v.is_null()) {
                None => {}
                Some(Json::String(choice))
                    if matches!(choice.as_str(), "auto" | "none" | "required") => {}
                Some(_) => return Err(invalid("tool_choice must be auto, none, or required")),
            }
            if !matches!(
                merged.get("add_generation_prompt"),
                None | Some(Json::Null | Json::Bool(_))
            ) {
                return Err(invalid("add_generation_prompt must be a boolean"));
            }
            Ok(merged)
        }

        pub(super) fn render_with_prefix(
            frontend: &Frontend,
            messages: &[Json],
            options: &Map<String, Json>,
            previous: Option<&super::super::super::RenderedPrefix>,
            build_prefix: bool,
        ) -> Result<(RenderedPrompt, Option<super::super::super::RenderedPrefix>, usize)> {
            if messages.is_empty() {
                return Err(invalid("cannot encode an empty conversation"));
            }
            let options = merged_options(frontend, options)?;
            let effort = effort(&options)?;
            let continued = continuation(&options)?;
            if continued.is_some() && options.get("add_generation_prompt") == Some(&Json::Bool(true))
            {
                return Err(invalid(
                    "continue_final_message and add_generation_prompt are not compatible",
                ));
            }
            if continued.is_some() && messages.last().is_none_or(|m| m["role"] != "assistant") {
                return Err(invalid(
                    "continue_final_message requires a final assistant message",
                ));
            }
            let tools = match options.get("tools").filter(|v| !v.is_null()) {
                None => &[][..],
                Some(Json::Array(tools)) => tools.as_slice(),
                Some(_) => return Err(invalid("tools must be an array")),
            };
            let mut prompt = LegacyPrompt {
                frontend,
                tokens: LegacyTokens::new(frontend)?,
                token_ids: Vec::new(),
                text: String::new(),
                boundaries: Vec::new(),
                image_sources: Vec::new(),
            };
            let declaration = (!tools.is_empty()).then(|| declarations(tools)).transpose()?;
            let first_turn = messages
                .iter()
                .position(|m| m["role"] != "system")
                .unwrap_or(messages.len());
            let thinking = format!("Thinking effort level: {}", effort_text(effort));
            let preamble_key = format!("{thinking}\0{}", declaration.as_deref().unwrap_or(""));
            let preamble = |prompt: &mut LegacyPrompt<'_>| -> Result<()> {
                if let Some(body) = &declaration {
                    prompt.frame(prompt.tokens.system, "tool_declare", prompt.tokens.xml, body)?;
                    prompt.boundary();
                }
                prompt.frame(prompt.tokens.system, "", prompt.tokens.text, &thinking)?;
                prompt.boundary();
                Ok(())
            };
            let mut calls: std::collections::HashMap<String, String> = Default::default();
            let mut message_ends = Vec::with_capacity(messages.len());
            let mut call_bindings = Vec::new();
            let mut start_index = 0usize;
            let mut reused_tokens = 0usize;
            if continued.is_none()
                && let Some(super::super::super::RenderedPrefix {
                    kind:
                        super::super::super::prefix::PrefixKind::Tml {
                            preamble_key: prev_key,
                            messages: prev_messages,
                            message_ends: prev_ends,
                            call_bindings: prev_bindings,
                            text: prev_text,
                            token_ids: prev_ids,
                            boundaries: prev_boundaries,
                            image_sources: prev_images,
                            first_turn: prev_first_turn,
                        },
                }) = previous
                && *prev_key == preamble_key
                && *prev_first_turn == first_turn
                && prev_messages.len() == prev_ends.len()
            {
                let matched = messages
                    .iter()
                    .zip(prev_messages.iter())
                    .take_while(|(a, b)| super::super::super::prefix::json_eq_ordered(a, b))
                    .count();
                if matched > 0 {
                    let (text_end, tok_end, img_end, bnd_end) = prev_ends[matched - 1];
                    prompt.text.push_str(&prev_text[..text_end]);
                    prompt.token_ids.extend_from_slice(&prev_ids[..tok_end]);
                    prompt.image_sources.extend_from_slice(&prev_images[..img_end]);
                    prompt.boundaries.extend_from_slice(&prev_boundaries[..bnd_end]);
                    if build_prefix {
                        message_ends.extend_from_slice(&prev_ends[..matched]);
                    }
                    for (msg_idx, id, name) in prev_bindings {
                        if *msg_idx < matched {
                            calls.insert(id.clone(), name.clone());
                            if build_prefix {
                                call_bindings.push((*msg_idx, id.clone(), name.clone()));
                            }
                        }
                    }
                    start_index = matched;
                    reused_tokens = tok_end;
                }
            }
            for (index, message) in messages.iter().enumerate().skip(start_index) {
                if index == first_turn {
                    preamble(&mut prompt)?;
                }
                let role = message["role"]
                    .as_str()
                    .ok_or_else(|| invalid("message requires a role"))?;
                let hints = message["_checkpoint_hints"]
                    .as_array()
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let content = message.get("content").unwrap_or(&Json::Null);
                match role {
                    "system" | "user" => {
                        let header = if role == "system" {
                            prompt.tokens.system
                        } else {
                            prompt.tokens.user
                        };
                        prompt.content(header, "", prompt.tokens.text, content, hints)?;
                    }
                    "tool" => {
                        let name =
                            match text_field(message, "name")?.filter(|name| !name.is_empty()) {
                                Some(name) => name,
                                None => text_field(message, "tool_call_id")?
                                    .and_then(|id| calls.get(id).map(String::as_str))
                                    .unwrap_or(""),
                            };
                        let kind = match message.get("is_error").filter(|v| !v.is_null()) {
                            None | Some(Json::Bool(false)) => prompt.tokens.text,
                            Some(Json::Bool(true)) => prompt.tokens.tool_error,
                            Some(_) => return Err(invalid("is_error must be a boolean")),
                        };
                        prompt.content(prompt.tokens.tool, name, kind, content, hints)?;
                    }
                    "assistant" => {
                        let last = index + 1 == messages.len();
                        let open = continued.as_deref().filter(|_| last);
                        let reasoning = text_field(message, "reasoning_content")?
                            .filter(|text| !text.is_empty());
                        let tool_calls = match message.get("tool_calls").filter(|v| !v.is_null()) {
                            None => &[][..],
                            Some(Json::Array(calls)) => calls.as_slice(),
                            Some(_) => return Err(invalid("tool_calls must be an array")),
                        };
                        let has_content = !matches!(content, Json::Null)
                            && content != &Json::String(String::new())
                            && content.as_array().is_none_or(|parts| !parts.is_empty());
                        match open {
                            Some("reasoning_content") if has_content || !tool_calls.is_empty() => {
                                return Err(invalid(
                                    "continue_final_message=reasoning_content requires a final assistant message without content or tool calls",
                                ));
                            }
                            Some("content") if !tool_calls.is_empty() => {
                                return Err(invalid(
                                    "continue_final_message requires a final assistant message without tool calls",
                                ));
                            }
                            _ => {}
                        }
                        if let Some(text) =
                            reasoning.or(open.filter(|f| *f == "reasoning_content").map(|_| ""))
                        {
                            prompt.frame(prompt.tokens.model, "", prompt.tokens.thinking, text)?;
                        }
                        let text_frame = match open {
                            Some("content") => true,
                            Some(_) => false,
                            None => has_content || (reasoning.is_none() && tool_calls.is_empty()),
                        };
                        if text_frame {
                            let content = if has_content {
                                content
                            } else {
                                &Json::String(String::new())
                            };
                            if open == Some("content")
                                && content.as_array().is_some_and(|parts| {
                                    parts.last().is_none_or(|part| part["type"] != "text")
                                })
                            {
                                return Err(invalid(
                                    "continue_final_message requires the final assistant content to end in text",
                                ));
                            }
                            prompt.content(
                                prompt.tokens.model,
                                "",
                                prompt.tokens.text,
                                content,
                                hints,
                            )?;
                        }
                        for call in tool_calls {
                            let function = &call["function"];
                            let name = function["name"]
                                .as_str()
                                .ok_or_else(|| invalid("tool call requires a name"))?;
                            let body = arguments(name, &function["arguments"])?;
                            prompt.frame(prompt.tokens.model, name, prompt.tokens.invoke, &body)?;
                            if let Some(id) = call["id"].as_str() {
                                calls.insert(id.to_owned(), name.to_owned());
                                if build_prefix {
                                    call_bindings.push((index, id.to_owned(), name.to_owned()));
                                }
                            }
                        }
                        if open.is_some() {
                            let end = frontend.decode(&[prompt.tokens.end], false)?;
                            prompt.token_ids.pop();
                            prompt.text.truncate(prompt.text.len() - end.len());
                            break;
                        }
                        prompt.control(prompt.tokens.end_sampling)?;
                    }
                    _ => return Err(invalid("unsupported TMLv0 message role")),
                }
                prompt.boundary();
                if build_prefix {
                    message_ends.push((
                        prompt.text.len(),
                        prompt.token_ids.len(),
                        prompt.image_sources.len(),
                        prompt.boundaries.len(),
                    ));
                }
            }
            if first_turn == messages.len() {
                preamble(&mut prompt)?;
            }
            let next_prefix =
                (build_prefix && continued.is_none() && message_ends.len() == messages.len()).then(
                    || super::super::super::RenderedPrefix {
                        kind: super::super::super::prefix::PrefixKind::Tml {
                            preamble_key,
                            messages: messages.to_vec(),
                            message_ends,
                            call_bindings,
                            text: prompt.text.clone(),
                            token_ids: prompt.token_ids.clone(),
                            boundaries: prompt.boundaries.clone(),
                            image_sources: prompt.image_sources.clone(),
                            first_turn,
                        },
                    },
                );
            let length = prompt.token_ids.len();
            let mut boundaries = std::mem::take(&mut prompt.boundaries);
            boundaries.retain(|&boundary| 0 < boundary && boundary < length);
            boundaries.sort_unstable();
            boundaries.dedup();
            Ok((
                RenderedPrompt {
                    text: prompt.text,
                    token_ids: prompt.token_ids,
                    image_sources: prompt.image_sources,
                    image_checkpoint_hints: Vec::new(),
                    ordinary: Vec::new(),
                    message_boundaries: boundaries,
                },
                next_prefix,
                reused_tokens,
            ))
        }
    }

    fn assert_rendered_eq(a: &RenderedPrompt, b: &RenderedPrompt, ctx: &str) {
        assert_eq!(a.text, b.text, "text mismatch: {ctx}");
        assert_eq!(a.token_ids, b.token_ids, "token_ids mismatch: {ctx}");
        assert_eq!(a.image_sources, b.image_sources, "image_sources mismatch: {ctx}");
        assert_eq!(
            a.message_boundaries, b.message_boundaries,
            "message_boundaries mismatch: {ctx}"
        );
    }

    #[test]
    fn differential_parity_json_swar_escapes_numbers_and_large_objects() {
        // Exhaustively verify all ASCII bytes 0x00..=0x7f across all 8 SWAR lane alignments
        // plus multi-byte UTF-8 and numeric edge cases.
        for pad in 0..16 {
            let prefix = "a".repeat(pad);
            for b in 0u8..=0x7fu8 {
                let mut s = prefix.clone();
                s.push(b as char);
                s.push_str("tail");
                let mut got = String::new();
                write_json_string(&s, &mut got);
                let expected = serde_json::to_string(&s).unwrap();
                assert_eq!(got, expected, "pad={pad} byte=0x{b:02x}");
            }
        }
        for sample in [
            "",
            "plain_ascii_key_without_escapes",
            "\"quotes\"\\slash\n\r\t\u{08}\u{0c}\u{00}\u{1f}\u{7f}",
            "q\"uote\n é </x> \u{2028}\u{001f}/ 😀 日本語 \u{10ffff}",
        ] {
            let mut got = String::new();
            write_json_string(sample, &mut got);
            assert_eq!(got, serde_json::to_string(sample).unwrap());
        }

        // Build deeply nested unsorted objects + >16-key top-level object + extreme ints/floats.
        let mut wide_obj = Map::new();
        for i in (0..24).rev() {
            wide_obj.insert(
                format!("k_{i:02}"),
                serde_json::json!({
                    "z": i64::MIN,
                    "a": u64::MAX,
                    "m": [0, -1, 1, i64::MAX, -0.0, 0.0, 1.0, 2.5, 1e-7, 1e16, 1e20, true, false, null],
                    "nested": {"b": "x\"y\\z\n", "a": {"d": 1e20, "c": 1e-9}}
                }),
            );
        }
        let wide_val = Json::Object(wide_obj);
        for (sort_keys, exp_sign) in [(true, true), (false, false)] {
            let mut got = String::new();
            let mut scratch = Vec::new();
            if sort_keys {
                write_json_inner::<true, true>(&wide_val, &mut got, &mut scratch);
            } else {
                write_json_inner::<false, false>(&wide_val, &mut got, &mut scratch);
            }
            let mut expected = String::new();
            legacy::write_json(&wide_val, sort_keys, exp_sign, &mut expected);
            assert_eq!(got, expected, "sort_keys={sort_keys} exp_sign={exp_sign}");
        }

        // Arguments with >16 keys (heap spill), <=16 unsorted keys (stack sort), pre-sorted keys,
        // and invalid inputs.
        assert_eq!(
            arguments("tool_big", &wide_val).unwrap(),
            legacy::arguments("tool_big", &wide_val).unwrap()
        );
        let small_unsorted = serde_json::json!({"z": 1, "a": 2, "m": {"z": 1e20, "a": -0.0}});
        assert_eq!(
            arguments("tool_small", &small_unsorted).unwrap(),
            legacy::arguments("tool_small", &small_unsorted).unwrap()
        );
        let small_sorted = serde_json::json!({"a": 1, "b": 2, "c": 3});
        assert_eq!(
            arguments("tool_sorted", &small_sorted).unwrap(),
            legacy::arguments("tool_sorted", &small_sorted).unwrap()
        );
        let tools_bench = build_bench_tools(32);
        assert_eq!(
            declarations(&tools_bench).unwrap(),
            legacy::declarations(&tools_bench).unwrap()
        );
        for bad_tool in [
            serde_json::json!([{"type": "function"}]),
            serde_json::json!([{"type": "function", "function": {}}]),
            serde_json::json!([{"type": "function", "function": {"name": "x", "description": 5}}]),
            serde_json::json!([{"type": "function", "function": {"name": "x", "parameters": []}}]),
        ] {
            let e_opt = declarations(bad_tool.as_array().unwrap()).unwrap_err();
            let e_ref = legacy::declarations(bad_tool.as_array().unwrap()).unwrap_err();
            assert_eq!(e_opt.to_string(), e_ref.to_string());
        }
    }

    #[test]
    fn differential_parity_against_inkling2_golden_cases_and_options_overlay() {
        let mut defaults = Map::new();
        defaults.insert("add_generation_prompt".into(), Json::Bool(true));
        defaults.insert("bos_token".into(), Json::String("<|bos|>".into()));
        let (frontend, _guard) = build_synthetic_tml_frontend(defaults);

        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/frontend/inkling2_tml.json");
        let golden: Json = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();

        for case in golden["prompts"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let reference = &case["reference"];
            let messages = reference["messages"].as_array().unwrap();
            // Skip cases whose reference messages contain roles lowered before tml::render
            // (e.g., "developer") if any; otherwise verify exact parity.
            let mut opts = Map::new();
            if let Some(tools) = reference.get("tools")
                && !tools.is_null()
            {
                opts.insert("tools".into(), tools.clone());
            }
            if let Some(effort_val) = reference.get("effort")
                && !effort_val.is_null()
            {
                opts.insert("reasoning_effort".into(), effort_val.clone());
            }
            if reference.get("continuation") == Some(&Json::Bool(true)) {
                opts.insert("add_generation_prompt".into(), Json::Bool(false));
                let last = messages.last().unwrap();
                let field = if last.get("content").is_some_and(|c| c != "" && !c.is_null()) {
                    "content"
                } else {
                    "reasoning_content"
                };
                opts.insert("continue_final_message".into(), Json::String(field.into()));
            }

            assert_eq!(
                thinking_enabled(&frontend, &opts),
                legacy::thinking_enabled(&frontend, &opts),
                "thinking_enabled mismatch on {name}"
            );

            let res_opt = render_with_prefix(&frontend, messages, &opts, None, true);
            let res_ref = legacy::render_with_prefix(&frontend, messages, &opts, None, true);
            match (res_opt, res_ref) {
                (Ok((p_opt, pref_opt, r_opt)), Ok((p_ref, pref_ref, r_ref))) => {
                    assert_rendered_eq(&p_opt, &p_ref, name);
                    assert_eq!(r_opt, r_ref, "reused_tokens mismatch on {name}");
                    assert_eq!(pref_opt.is_some(), pref_ref.is_some(), "prefix presence on {name}");
                    // Also test incremental prefix reuse step-by-step across the conversation.
                    if messages.len() >= 2 && opts.get("continue_final_message").is_none() {
                        let (_, first_opt, _) =
                            render_with_prefix(&frontend, &messages[..1], &opts, None, true)
                                .unwrap();
                        let (_, first_ref, _) =
                            legacy::render_with_prefix(&frontend, &messages[..1], &opts, None, true)
                                .unwrap();
                        let (inc_opt, _, inc_reused_opt) = render_with_prefix(
                            &frontend,
                            messages,
                            &opts,
                            first_opt.as_ref(),
                            true,
                        )
                        .unwrap();
                        let (inc_ref, _, inc_reused_ref) = legacy::render_with_prefix(
                            &frontend,
                            messages,
                            &opts,
                            first_ref.as_ref(),
                            true,
                        )
                        .unwrap();
                        assert_rendered_eq(&inc_opt, &inc_ref, &format!("{name}[prefix-reuse]"));
                        assert_eq!(inc_reused_opt, inc_reused_ref, "inc reused on {name}");
                    }
                }
                (Err(e_opt), Err(e_ref)) => {
                    assert_eq!(e_opt.to_string(), e_ref.to_string(), "err mismatch on {name}");
                }
                (Ok(_), Err(e_ref)) => {
                    panic!("polarity mismatch on {name}: opt=Ok ref=Err({e_ref})")
                }
                (Err(e_opt), Ok(_)) => {
                    panic!("polarity mismatch on {name}: opt=Err({e_opt}) ref=Ok")
                }
            }
        }

        // Verify MergedOptions override-with-null semantics, unsupported keys, and error paths.
        let mut defaults_override = Map::new();
        defaults_override.insert("add_generation_prompt".into(), Json::Bool(true));
        defaults_override.insert("enable_thinking".into(), Json::Bool(false));
        defaults_override.insert("reasoning_effort".into(), Json::String("low".into()));
        defaults_override.insert("tool_choice".into(), Json::String("required".into()));
        let (fe_docs, _guard2) = build_synthetic_tml_frontend(defaults_override);
        let msgs = build_bench_messages(4);
        let option_cases = [
            serde_json::json!({}),
            serde_json::json!({"enable_thinking": null}),
            serde_json::json!({"enable_thinking": true, "reasoning_effort": null}),
            serde_json::json!({"tool_choice": null, "documents": null}),
            serde_json::json!({"documents": ["a"]}),
            serde_json::json!({"documents": null, "tool_choice": "required"}),
            serde_json::json!({"tool_choice": "invalid"}),
            serde_json::json!({"add_generation_prompt": "yes"}),
            serde_json::json!({"unknown_opt": 1}),
            serde_json::json!({"enable_thinking": false, "reasoning_effort": "xhigh"}),
            serde_json::json!({"enable_thinking": "nope"}),
            serde_json::json!({"reasoning_effort": 1.5}),
            serde_json::json!({"reasoning_effort": "   medium  "}),
            serde_json::json!({"continue_final_message": true, "add_generation_prompt": true}),
            serde_json::json!({"continue_final_message": true, "add_generation_prompt": false}),
            serde_json::json!({"tools": "not_an_array"}),
        ];
        for case in &option_cases {
            let map = case.as_object().unwrap();
            assert_eq!(
                thinking_enabled(&fe_docs, map),
                legacy::thinking_enabled(&fe_docs, map),
                "thinking_enabled mismatch for {case}"
            );
            let r_opt = render_with_prefix(&fe_docs, &msgs, map, None, false);
            let r_ref = legacy::render_with_prefix(&fe_docs, &msgs, map, None, false);
            match (r_opt, r_ref) {
                (Ok((p1, _, _)), Ok((p2, _, _))) => {
                    assert_rendered_eq(&p1, &p2, &format!("{case}"));
                }
                (Err(e1), Err(e2)) => assert_eq!(e1.to_string(), e2.to_string(), "{case}"),
                (Ok(_), Err(e_ref)) => {
                    panic!("mismatch on {case}: opt=Ok ref=Err({e_ref})")
                }
                (Err(e_opt), Ok(_)) => {
                    panic!("mismatch on {case}: opt=Err({e_opt}) ref=Ok")
                }
            }
        }
    }
}
