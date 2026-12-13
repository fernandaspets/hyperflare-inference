/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! ChatML reasoning delimiters and function/parameter-tag tool calls.

pub use crate::output::tagged::OutputConfig;
use crate::{
    Result,
    output::tagged::{Candidate, RawArguments, TaggedOutput, ToolDialect, strict_nonstring_raw},
};
use serde_json::Value;

const LO_BITS: u64 = 0x0101_0101_0101_0101;
const HI_BITS: u64 = 0x8080_8080_8080_8080;
const LT_MASK: u64 = LO_BITS * (b'<' as u64);

const TYPE_NULL: u8 = 1 << 0;
const TYPE_INTEGER: u8 = 1 << 1;
const TYPE_NUMBER: u8 = 1 << 2;
const TYPE_BOOLEAN: u8 = 1 << 3;
const TYPE_OBJECT: u8 = 1 << 4;
const TYPE_ARRAY: u8 = 1 << 5;
const TYPE_STRING: u8 = 1 << 6;
/// Sentinel bit recorded for non-standard/unknown JSON Schema `"type"` names.
/// Never consulted for scalar coercion in `scalar_parameter_value_with_mask`,
/// but marks the schema as explicitly constrained (`mask != 0`) so an unknown
/// type string is not misclassified as an unconstrained `{}` schema.
const TYPE_OTHER: u8 = 1 << 7;

#[inline]
fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

/// ASCII-fast equivalent of `str::trim_start`, falling back to `str::trim_start`
/// only when a non-ASCII UTF-8 byte (`>= 0x80`) is encountered.
#[inline]
fn trim_start_fast(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if is_ascii_ws(b) {
            i += 1;
        } else if b < 0x80 {
            return &s[i..];
        } else {
            return s[i..].trim_start();
        }
    }
    ""
}

/// Zero-`unsafe` 8-byte SWAR scanner for ASCII `'<'` (`0x3c`).
/// Because `'<' < 0x80`, every matched byte offset is a valid UTF-8 char boundary.
#[inline]
fn find_lt(bytes: &[u8], mut pos: usize) -> Option<usize> {
    let len = bytes.len();
    while pos + 8 <= len {
        let word = u64::from_le_bytes([
            bytes[pos],
            bytes[pos + 1],
            bytes[pos + 2],
            bytes[pos + 3],
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]);
        let x = word ^ LT_MASK;
        let hit = x.wrapping_sub(LO_BITS) & !x & HI_BITS;
        if hit != 0 {
            return Some(pos + (hit.trailing_zeros() as usize >> 3));
        }
        pos += 8;
    }
    while pos < len {
        if bytes[pos] == b'<' {
            return Some(pos);
        }
        pos += 1;
    }
    None
}

/// Fast ASCII prefilter rejecting `'<'` sites that cannot begin `<parameter=...`,
/// `</parameter>`, `</function>`, or any incomplete streaming prefix thereof.
///
/// Grammar lockstep invariant: this prefilter hard-codes the leading ASCII bytes
/// accepted by `parameter_start`, `parameter_end`, `possible_parameter_start`,
/// `possible_parameter_end`, and `</function>`. Any new tag spelling added to
/// those parsers must extend both `lt_can_be_tag_or_prefix` and
/// `lt_can_be_complete_tag` in lockstep, or `scan_value_end` and
/// `parse_tool_candidate` will silently skip the new tag.
#[inline]
fn lt_can_be_tag_or_prefix(bytes: &[u8], at: usize) -> bool {
    let Some(&next) = bytes.get(at + 1) else {
        return true; // trailing "<" is a valid incomplete prefix
    };
    if next == b'/' {
        let Some(&b2) = bytes.get(at + 2) else {
            return true; // trailing "</" is a valid incomplete prefix
        };
        return b2 == b'p' || b2 == b'f' || is_ascii_ws(b2) || b2 >= 0x80;
    }
    if next == b'p' {
        let Some(&b2) = bytes.get(at + 2) else {
            return true; // trailing "<p" is a valid incomplete prefix
        };
        return b2 == b'a';
    }
    is_ascii_ws(next) || next >= 0x80
}

/// Fast ASCII prefilter rejecting `'<'` sites that cannot begin a complete
/// `<parameter=...>`, `</parameter>`, or `</function>` closing tag.
///
/// Grammar lockstep invariant: must stay in lockstep with `parameter_start`,
/// `parameter_end`, `</function>`, and `lt_can_be_tag_or_prefix` whenever the
/// tag grammar changes.
#[inline]
fn lt_can_be_complete_tag(bytes: &[u8], at: usize) -> bool {
    let Some(&next) = bytes.get(at + 1) else {
        return false;
    };
    if next == b'/' {
        let Some(&b2) = bytes.get(at + 2) else {
            return false;
        };
        return b2 == b'p' || b2 == b'f' || is_ascii_ws(b2) || b2 >= 0x80;
    }
    if next == b'p' {
        return bytes.get(at + 2) == Some(&b'a');
    }
    is_ascii_ws(next) || next >= 0x80
}

pub struct FunctionTags<const WRAPPING_NEWLINES: bool>;
impl<const WRAPPING_NEWLINES: bool> ToolDialect for FunctionTags<WRAPPING_NEWLINES> {
    const NAME: &'static str = "function-tag";
    const TRIM_NEWLINES: bool = WRAPPING_NEWLINES;
    const OPEN: &'static str = "<tool_call>";
    const CLOSE: &'static str = "</tool_call>";
    const FUNCTION: Option<(&'static str, &'static str)> = Some(("<function=", "</function>"));
    const TOOL_ENDS_REASONING: bool = true;
    fn parse(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        parse_tool(body, tools, WRAPPING_NEWLINES, false)
    }
    fn parse_candidate(body: &str, tools: &[Value]) -> Result<Candidate> {
        parse_tool_candidate(body, tools, WRAPPING_NEWLINES, true)
    }
    fn scan_value_end(tail: &str) -> std::result::Result<usize, usize> {
        let bytes = tail.as_bytes();
        let mut pos = 0usize;
        while let Some(at) = find_lt(bytes, pos) {
            if lt_can_be_tag_or_prefix(bytes, at) {
                let suffix = &tail[at..];
                if let Some(rest) = parameter_end(suffix) {
                    return Ok(at + suffix.len() - rest.len());
                }
                if parameter_start(suffix).is_some() || suffix.starts_with("</function>") {
                    return Ok(at);
                }
                if possible_parameter_end(suffix)
                    || possible_parameter_start(suffix)
                    || "</function>".starts_with(suffix)
                {
                    return Err(at);
                }
            }
            pos = at + 1;
        }
        Err(tail.len())
    }
    fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        parse_tool(body, tools, WRAPPING_NEWLINES, true)
    }
    fn starts_call(text: &str) -> Option<bool> {
        // Calls continue with `<function=NAME>` and a parameter or closing tag; quoted
        // or inline tags followed by prose remain text.
        let text = text.strip_prefix(Self::OPEN).map_or(text, trim_start_fast);
        let Some(header) = text.strip_prefix("<function=") else {
            return if "<function=".starts_with(text) {
                None
            } else {
                Some(false)
            };
        };
        let end = header.find(|c: char| c == '>' || c == '<' || c.is_whitespace())?;
        if end == 0 {
            return Some(false);
        }
        let Some(body) = header[end..].strip_prefix('>') else {
            return Some(false);
        };
        let body = trim_start_fast(body);
        if body.is_empty() {
            return None;
        }
        if parameter_start(body).is_some() || body.starts_with("</function>") {
            Some(true)
        } else if possible_parameter_start(body) || "</function>".starts_with(body) {
            None
        } else {
            Some(false)
        }
    }
}

/// Whether incomplete `text` can still become a parameter opener accepted by
/// `parameter_start`.
fn possible_parameter_start(text: &str) -> bool {
    let Some(text) = text.strip_prefix('<') else {
        return false;
    };
    let text = trim_start_fast(text);
    if "parameter".starts_with(text) {
        return true;
    }
    let Some(text) = text.strip_prefix("parameter") else {
        return false;
    };
    let text = trim_start_fast(text);
    text.is_empty() || text.starts_with('=')
}

fn possible_parameter_end(text: &str) -> bool {
    let Some(text) = text.strip_prefix('<') else {
        return false;
    };
    let text = trim_start_fast(text);
    if text.is_empty() {
        return true;
    }
    let Some(text) = text.strip_prefix('/') else {
        return false;
    };
    let text = trim_start_fast(text);
    if "parameter".starts_with(text) {
        return true;
    }
    let Some(text) = text.strip_prefix("parameter") else {
        return false;
    };
    trim_start_fast(text).is_empty()
}

pub type ChatMlOutput = TaggedOutput<FunctionTags<true>>;
pub type CompactChatMlOutput = TaggedOutput<FunctionTags<false>>;

fn parse_tool(
    body: &str,
    tools: &[Value],
    wrapped_parameters: bool,
    allow_unclosed_function: bool,
) -> Result<Vec<(String, String)>> {
    match parse_tool_candidate(body, tools, wrapped_parameters, allow_unclosed_function)? {
        Candidate::Complete(calls) => Ok(calls),
        Candidate::InJsonString => Err("incomplete JSON parameter".into()),
        Candidate::IncompleteValue => Err("unterminated tool parameter value".into()),
    }
}

fn parse_tool_candidate(
    body: &str,
    tools: &[Value],
    wrapped_parameters: bool,
    allow_unclosed_function: bool,
) -> Result<Candidate> {
    let body = body
        .trim()
        .strip_prefix("<function=")
        .ok_or("tool call requires a function tag")?;
    let (name, mut rest) = body.split_once('>').ok_or("unterminated function name")?;
    if name.is_empty() {
        return Err("tool function name is empty".into());
    }
    let function = tools
        .iter()
        .filter_map(|tool| tool.get("function"))
        .find(|function| function.get("name").and_then(Value::as_str) == Some(name));
    let strict = function.is_some_and(|f| f["strict"].as_bool() == Some(true));
    let parameters = function.and_then(|function| function.get("parameters"));
    let properties = parameters
        .and_then(|parameters| parameters.get("properties"))
        .and_then(Value::as_object);
    let additional_properties = parameters
        .and_then(|parameters| parameters.get("additionalProperties"))
        .filter(|v| v.is_object() || v.as_bool() == Some(true));
    let mut arguments = RawArguments::new();
    loop {
        rest = rest.trim_start();
        if let Some(tail) = rest.strip_prefix("</function>") {
            if !tail.trim().is_empty() {
                return Err("unexpected content after tool function".into());
            }
            break;
        }
        if allow_unclosed_function && !strict && !arguments.is_empty() && rest.is_empty() {
            break;
        }
        let (parameter, tail) =
            parameter_start(rest).ok_or("tool function requires parameter or closing tag")?;
        if parameter.is_empty() || arguments.contains_key(parameter) {
            return Err("tool parameter names must be nonempty and unique".into());
        }
        let schema = properties
            .and_then(|properties| properties.get(parameter))
            .or(additional_properties);
        let Ok(container) = super::tagged::container_parameter(tail, schema.filter(|_| strict))
        else {
            return Ok(Candidate::InJsonString);
        };
        if let Some((value, remaining)) = container
            && let Some(next) = parameter_end(remaining).or_else(|| {
                (remaining.starts_with("</function>") || parameter_start(remaining).is_some())
                    .then_some(remaining)
            })
        {
            arguments.insert(parameter.into(), value);
            rest = next;
            continue;
        }
        let Some((end, consumed)) = find_complete_tag_end(tail) else {
            return Ok(Candidate::IncompleteValue);
        };
        let (value, tail) = (&tail[..end], &tail[end + consumed..]);
        let value = if wrapped_parameters {
            let value = value.strip_prefix('\n').unwrap_or(value);
            value.strip_suffix('\n').unwrap_or(value)
        } else {
            value
        };
        if let Some(raw_json) = strict_nonstring_raw(value, schema.filter(|_| strict)) {
            arguments.insert(parameter.into(), raw_json);
        } else {
            arguments.insert_value(parameter.into(), &parameter_value(value, schema)?)?;
        }
        rest = tail;
    }
    Ok(Candidate::Complete(vec![(
        name.into(),
        arguments.to_json_string()?,
    )]))
}

/// Finds the byte offset and consumed delimiter length of the first complete
/// `</parameter>`, `<parameter=...>`, or `</function>` boundary in `tail`.
fn find_complete_tag_end(tail: &str) -> Option<(usize, usize)> {
    let tail_bytes = tail.as_bytes();
    let mut pos = 0usize;
    while let Some(at) = find_lt(tail_bytes, pos) {
        if lt_can_be_complete_tag(tail_bytes, at) {
            let suffix = &tail[at..];
            if let Some(rest) = parameter_end(suffix) {
                return Some((at, suffix.len() - rest.len()));
            }
            if parameter_start(suffix).is_some() || suffix.starts_with("</function>") {
                return Some((at, 0));
            }
        }
        pos = at + 1;
    }
    None
}

fn parameter_start(text: &str) -> Option<(&str, &str)> {
    let rest = trim_start_fast(text.strip_prefix('<')?);
    let rest = trim_start_fast(rest.strip_prefix("parameter")?);
    let rest = trim_start_fast(rest.strip_prefix('=')?);
    rest.split_once('>')
}

fn parameter_end(text: &str) -> Option<&str> {
    let rest = trim_start_fast(text.strip_prefix('<')?);
    let rest = trim_start_fast(rest.strip_prefix('/')?);
    let rest = trim_start_fast(rest.strip_prefix("parameter")?);
    rest.strip_prefix('>')
}

#[inline]
fn type_bit(kind: &str) -> u8 {
    match kind {
        "null" => TYPE_NULL,
        "integer" => TYPE_INTEGER,
        "number" => TYPE_NUMBER,
        "boolean" => TYPE_BOOLEAN,
        "object" => TYPE_OBJECT,
        "array" => TYPE_ARRAY,
        "string" => TYPE_STRING,
        _ => TYPE_OTHER,
    }
}

#[inline]
fn json_type_bit(value: &Value) -> u8 {
    match value {
        Value::Null => TYPE_NULL,
        Value::Bool(_) => TYPE_BOOLEAN,
        Value::Number(n) if n.is_i64() || n.is_u64() => TYPE_INTEGER,
        Value::Number(_) => TYPE_NUMBER,
        Value::String(_) => TYPE_STRING,
        Value::Array(_) => TYPE_ARRAY,
        Value::Object(_) => TYPE_OBJECT,
    }
}

#[inline]
fn parameter_type_mask(schema: Option<&Value>) -> (u8, bool) {
    let Some(schema) = schema else {
        return (TYPE_STRING, false);
    };
    declared_schema_type_mask(schema, 0)
}

/// Returns `(allowed_type_mask, unconstrained)` without allocating.
/// Single-pass over the schema object's keys avoids repeated map lookups.
fn declared_schema_type_mask(schema: &Value, depth: usize) -> (u8, bool) {
    if depth >= 128 {
        return (0, true);
    }
    if let Some(allowed) = schema.as_bool() {
        return (0, allowed);
    }
    let Some(obj) = schema.as_object() else {
        return (0, false);
    };
    let mut mask = 0u8;
    let mut has_obj_kw = false;
    let mut has_arr_kw = false;
    let mut any_of: Option<&Vec<Value>> = None;
    let mut one_of: Option<&Vec<Value>> = None;
    let mut all_of: Option<&Vec<Value>> = None;
    for (k, v) in obj {
        match k.as_str() {
            "type" => match v {
                Value::String(kind) => mask |= type_bit(kind),
                Value::Array(types) => {
                    for t in types {
                        if let Some(kind) = t.as_str() {
                            mask |= type_bit(kind);
                        }
                    }
                }
                _ => {}
            },
            "const" => mask |= json_type_bit(v),
            "enum" => {
                if let Some(values) = v.as_array() {
                    for value in values {
                        mask |= json_type_bit(value);
                    }
                }
            }
            "properties" | "additionalProperties" => has_obj_kw = true,
            "items" | "prefixItems" => has_arr_kw = true,
            "anyOf" => any_of = v.as_array(),
            "oneOf" => one_of = v.as_array(),
            "allOf" => all_of = v.as_array(),
            _ => {}
        }
    }
    if mask == 0 {
        if has_obj_kw {
            mask |= TYPE_OBJECT;
        }
        if has_arr_kw {
            mask |= TYPE_ARRAY;
        }
    }
    // `explicit` is true whenever any declared type (including `TYPE_OTHER` for
    // unknown/custom type strings) or structural keyword was seen on this node.
    // `TYPE_OTHER` intentionally does not trigger coercion in
    // `scalar_parameter_value_with_mask`, but keeping `mask != 0` ensures an
    // unknown type string counts as explicitly constrained rather than
    // unconstrained (matching legacy `declared_schema_types` behavior).
    let explicit = mask != 0;
    let mut union_unconstrained = false;
    for branches in [any_of, one_of].into_iter().flatten() {
        for branch in branches {
            let (branch_mask, branch_unconstrained) = declared_schema_type_mask(branch, depth + 1);
            mask |= branch_mask;
            if branch_unconstrained {
                union_unconstrained = true;
            }
        }
    }
    if let Some(branches) = all_of {
        for branch in branches {
            let (branch_mask, _) = declared_schema_type_mask(branch, depth + 1);
            mask |= branch_mask;
        }
    }
    let unconstrained = (!explicit && union_unconstrained) || mask == 0;
    (mask, unconstrained)
}

#[inline]
fn is_canonical_json_integer(trimmed: &str) -> bool {
    let bytes = trimmed.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    let (neg, digits) = if bytes[0] == b'-' {
        (true, &bytes[1..])
    } else {
        (false, bytes)
    };
    match digits {
        [] => false,
        [b'0'] => !neg,
        [b'1'..=b'9', rest @ ..] => rest.iter().all(u8::is_ascii_digit),
        _ => false,
    }
}

#[inline]
fn lazy_parse_json<'a>(slot: &'a mut Option<Option<Value>>, raw: &str) -> Option<&'a Value> {
    slot.get_or_insert_with(|| serde_json::from_str::<Value>(raw).ok())
        .as_ref()
}

fn scalar_parameter_value_with_mask(raw: &str, mask: u8, unconstrained: bool) -> Value {
    if unconstrained {
        return serde_json::from_str::<Value>(raw).unwrap_or_else(|_| Value::String(raw.into()));
    }
    if mask == TYPE_STRING {
        return Value::String(raw.into());
    }

    let mut parsed: Option<Option<Value>> = None;

    if (mask & TYPE_NULL) != 0 && raw.eq_ignore_ascii_case("null") {
        return Value::Null;
    }
    if (mask & TYPE_INTEGER) != 0
        && let Some(v) = integer_value(raw)
    {
        return v;
    }
    if (mask & TYPE_NUMBER) != 0 {
        let trimmed = raw.trim();
        if is_canonical_json_integer(trimmed)
            && let Some(v) = integer_value(trimmed)
        {
            return v;
        }
        if lazy_parse_json(&mut parsed, raw).is_some_and(Value::is_number) {
            return parsed.take().flatten().unwrap();
        }
        if let Some(v) = integer_value(trimmed) {
            return v;
        }
        if let Some(v) = trimmed
            .parse::<f64>()
            .ok()
            .and_then(serde_json::Number::from_f64)
            .map(Value::Number)
        {
            return v;
        }
    }
    if (mask & TYPE_BOOLEAN) != 0 {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("true") || trimmed == "1" {
            return Value::Bool(true);
        }
        if trimmed.eq_ignore_ascii_case("false") || trimmed == "0" {
            return Value::Bool(false);
        }
    }
    if (mask & TYPE_OBJECT) != 0 && lazy_parse_json(&mut parsed, raw).is_some_and(Value::is_object)
    {
        return parsed.take().flatten().unwrap();
    }
    if (mask & TYPE_ARRAY) != 0 && lazy_parse_json(&mut parsed, raw).is_some_and(Value::is_array) {
        return parsed.take().flatten().unwrap();
    }
    if (mask & TYPE_STRING) != 0 {
        return Value::String(raw.into());
    }
    // Tool schemas guide tag-to-JSON conversion; non-strict calls retain invalid values.
    let _ = lazy_parse_json(&mut parsed, raw);
    parsed
        .take()
        .flatten()
        .unwrap_or_else(|| Value::String(raw.into()))
}

pub(super) fn scalar_parameter_value(raw: &str, schema: Option<&Value>) -> Value {
    let (mask, unconstrained) = parameter_type_mask(schema);
    scalar_parameter_value_with_mask(raw, mask, unconstrained)
}

pub(super) fn parameter_value(raw: &str, schema: Option<&Value>) -> Result<Value> {
    let (mask, unconstrained) = parameter_type_mask(schema);
    if !unconstrained && mask == TYPE_STRING {
        return Ok(Value::String(raw.into()));
    }
    let mut value = scalar_parameter_value_with_mask(raw, mask, unconstrained);
    if let Some(schema) = schema {
        match &value {
            Value::Object(_) | Value::Array(_) => coerce_nested(&mut value, schema, 0),
            Value::String(text)
                if !unconstrained && (mask & TYPE_STRING) == 0 && text.as_str() != raw =>
            {
                coerce_nested(&mut value, schema, 0);
            }
            _ => {}
        }
    }
    Ok(value)
}

fn coerce_nested(value: &mut Value, schema: &Value, depth: usize) {
    if depth >= 128 {
        return;
    }
    match value {
        Value::Object(fields) => {
            let properties = schema.get("properties").and_then(Value::as_object);
            let additional = schema
                .get("additionalProperties")
                .filter(|v| v.is_object() || v.as_bool() == Some(true));
            if properties.is_none() && additional.is_none() {
                return;
            }
            for (key, child) in fields {
                if let Some(property) = properties.and_then(|p| p.get(key)).or(additional) {
                    coerce_nested(child, property, depth + 1);
                }
            }
        }
        Value::Array(items) => {
            let prefix = schema.get("prefixItems").and_then(Value::as_array);
            let item_schema = schema
                .get("items")
                .filter(|v| v.is_object() || v.as_bool() == Some(true));
            if prefix.is_none() && item_schema.is_none() {
                return;
            }
            for (index, child) in items.iter_mut().enumerate() {
                if let Some(child_schema) = prefix
                    .and_then(|p| p.get(index))
                    .filter(|v| v.is_object() || v.as_bool() == Some(true))
                    .or(item_schema)
                {
                    coerce_nested(child, child_schema, depth + 1);
                }
            }
        }
        Value::String(text) => {
            // Inside an already-parsed JSON container, keep quoted strings when
            // the subschema is unconstrained or allows strings; only coerce
            // strings for schemas that require a non-string JSON type.
            let (mask, unconstrained) = declared_schema_type_mask(schema, 0);
            if !unconstrained && (mask & TYPE_STRING) == 0 {
                *value = scalar_parameter_value_with_mask(text, mask, false);
                if value.is_object() || value.is_array() {
                    coerce_nested(value, schema, depth + 1);
                }
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

fn integer_value(raw: &str) -> Option<Value> {
    let raw = raw.trim();
    raw.parse::<i64>()
        .ok()
        .map(Value::from)
        .or_else(|| raw.parse::<u64>().ok().map(Value::from))
}

/// Collects the standard JSON types permitted by `schema` into `kinds`, derived
/// directly from [`parameter_type_mask`] so [`declared_schema_type_mask`] is the
/// single source of truth for schema type resolution.
///
/// Returns `true` when `schema` is a present, unconstrained JSON Schema (such
/// as `{}` or `true`) that accepts any JSON value. When `schema` is `None`
/// (undeclared parameter or tool), pushes `"string"` and returns `false`.
#[cfg(test)]
pub(super) fn parameter_types<'a>(schema: Option<&'a Value>, kinds: &mut Vec<&'a str>) -> bool {
    let (mask, unconstrained) = parameter_type_mask(schema);
    for (bit, name) in [
        (TYPE_NULL, "null"),
        (TYPE_INTEGER, "integer"),
        (TYPE_NUMBER, "number"),
        (TYPE_BOOLEAN, "boolean"),
        (TYPE_OBJECT, "object"),
        (TYPE_ARRAY, "array"),
        (TYPE_STRING, "string"),
    ] {
        if (mask & bit) != 0 {
            kinds.push(name);
        }
    }
    unconstrained
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::{Input, ModelOutput, Termination};
    use crate::server::output::Accumulator;
    use serde_json::json;
    struct Harness {
        parser: ChatMlOutput,
        output: Accumulator,
    }
    impl Harness {
        fn new(config: OutputConfig, id: String) -> Self {
            Self {
                parser: ChatMlOutput::new(config),
                output: Accumulator::new(id),
            }
        }
        fn push(&mut self, text: &str) -> Result<Vec<Value>> {
            self.output.apply(self.parser.push(Input::Text(text))?)
        }
        fn finish(&mut self) -> Result<Vec<Value>> {
            let result = self.output.apply(self.parser.finish(Termination::Eos)?)?;
            self.output.finish()?;
            Ok(result)
        }
        fn message(&self) -> Value {
            self.output.message()
        }
        fn has_tools(&self) -> bool {
            self.output.has_tools()
        }
    }

    fn config() -> OutputConfig {
        OutputConfig {
            structured: false,
            start: crate::output::tagged::OutputStart::Reasoning,
            tools: vec![
                json!({"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"city":{"type":"string"},"n":{"type":"integer"},"data":{"type":"object"}}}}}),
            ],
        }
    }
    fn sample() -> &'static str {
        "café 世界\n</think>\n\nSearching.\n\n<tool_call>\n<function=lookup>\n<parameter=city>\n Paris \n</parameter>\n<parameter=n>\n3\n</parameter>\n<parameter=data>\n{\"flag\":true,\"nothing\":null}\n</parameter>\n</function>\n</tool_call>"
    }
    #[test]
    fn every_utf8_split_preserves_reasoning_tools_and_parameter_types() {
        let mut whole = Harness::new(config(), "x".into());
        whole.push(sample()).unwrap();
        whole.finish().unwrap();
        let expected = whole.message();
        assert_eq!(expected["reasoning_content"], "café 世界");
        assert_eq!(expected["content"], "Searching.");
        let args: Value = serde_json::from_str(
            expected["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            args,
            json!({"city":" Paris ","n":3,"data":{"flag":true,"nothing":null}})
        );
        for split in sample().char_indices().map(|(at, _)| at) {
            let mut parser = Harness::new(config(), "x".into());
            parser.push(&sample()[..split]).unwrap();
            parser.push(&sample()[split..]).unwrap();
            parser.finish().unwrap();
            assert_eq!(parser.message(), expected, "split {split}");
        }
        let mut parser = Harness::new(config(), "x".into());
        for ch in sample().chars() {
            parser.push(&ch.to_string()).unwrap();
        }
        parser.finish().unwrap();
        assert_eq!(parser.message(), expected);
    }
    #[test]
    fn incomplete_empty_and_duplicate_calls_fail() {
        let mut parser = Harness::new(
            OutputConfig {
                structured: false,
                start: crate::output::tagged::OutputStart::Content,
                ..config()
            },
            "x".into(),
        );
        parser.push("<tool_call><function=lookup>").unwrap();
        assert!(parser.finish().is_err());
        assert!(parse_tool("<function=></function>", &config().tools, true, false).is_err());
        assert!(
            parse_tool(
                "<function=lookup><parameter=n>1</parameter><parameter=n>2</parameter></function>",
                &config().tools,
                true,
                false,
            )
            .is_err()
        );
    }

    #[test]
    fn qwen_function_boundaries_match_vllm_recovery_cases_at_every_split() {
        for text in [
            "<function=lookup><parameter=city>Paris</parameter></function>",
            "<tool_call><function=lookup><parameter=city>Paris</function></tool_call>",
            "<tool_call><function=lookup><parameter=city>Paris<parameter=n>3</function></tool_call>",
            "<tool_call><function=lookup>< parameter = city>Paris< / parameter ></function></tool_call>",
            "<tool_call><function=lookup><parameter=city>Paris</parameter></function><tool_call><function=lookup><parameter=city>Paris</parameter></function></tool_call>",
        ] {
            for split in text.char_indices().map(|(index, _)| index) {
                let mut parser = Harness::new(
                    OutputConfig {
                        start: crate::output::tagged::OutputStart::Content,
                        ..config()
                    },
                    "quirk".into(),
                );
                parser.push(&text[..split]).unwrap();
                parser.push(&text[split..]).unwrap();
                parser.finish().unwrap();
                let message = parser.message();
                let calls = message["tool_calls"].as_array().unwrap();
                assert_eq!(
                    calls.len(),
                    text.matches("<function=").count(),
                    "{text} at {split}"
                );
                for call in calls {
                    let args: Value =
                        serde_json::from_str(call["function"]["arguments"].as_str().unwrap())
                            .unwrap();
                    assert_eq!(args["city"], "Paris");
                    if text.contains("<parameter=n>") {
                        assert_eq!(args["n"], 3);
                    }
                }
            }
        }
    }

    #[test]
    fn qwen_tools_end_reasoning_and_duplicate_think_markers_do_not_leak() {
        for text in [
            "<think>Look up Paris.<tool_call><function=lookup><parameter=city>Paris</parameter></function></tool_call>",
            "Look up Paris.</think></think><tool_call><function=lookup><parameter=city>Paris</parameter></function></tool_call>",
        ] {
            for split in text.char_indices().map(|(index, _)| index) {
                let mut parser = Harness::new(config(), "implicit".into());
                parser.push(&text[..split]).unwrap();
                parser.push(&text[split..]).unwrap();
                parser.finish().unwrap();
                let message = parser.message();
                assert_eq!(
                    message["reasoning_content"], "Look up Paris.",
                    "{text} at {split}"
                );
                assert!(message["content"].is_null() || message["content"] == "");
                assert_eq!(message["tool_calls"].as_array().unwrap().len(), 1);
            }
        }
    }

    #[test]
    fn qwen_parameter_conversion_prioritizes_types_and_preserves_invalid_values() {
        for (raw, schema, expected) in [
            (
                "3",
                json!({"anyOf":[{"type":"string"},{"type":"integer"}]}),
                json!(3),
            ),
            ("null", json!({"type":["string","null"]}), Value::Null),
            ("TRUE", json!({"type":"boolean"}), json!(true)),
            ("1", json!({"type":"boolean"}), json!(true)),
            ("0003", json!({"type":"integer"}), json!(3)),
            ("wrong", json!({"type":"integer"}), json!("wrong")),
            ("inf", json!({"type":"number"}), json!("inf")),
            ("3", json!({"enum":[1,2,3]}), json!(3)),
            (
                "  exact \\n",
                json!({"type":"string"}),
                json!("  exact \\n"),
            ),
            (
                r#"{"count":"3"}"#,
                json!({"type":"object","properties":{"count":{"type":"integer"}}}),
                json!({"count":3}),
            ),
            ("25000", json!({"type":"number"}), json!(25000)),
            ("1.5", json!({"type":"number"}), json!(1.5)),
            ("2.0", json!({"type":"number"}), json!(2.0)),
            ("1e3", json!({"type":"number"}), json!(1000.0)),
            ("0003", json!({"type":"number"}), json!(3)),
            (
                r#"{"n":25000}"#,
                json!({"type":"object","properties":{"n":{"type":"number"}}}),
                json!({"n":25000}),
            ),
            (
                r#"[1,2.5]"#,
                json!({"type":"array","items":{"type":"number"}}),
                json!([1, 2.5]),
            ),
        ] {
            assert_eq!(
                parameter_value(raw, Some(&schema)).unwrap(),
                expected,
                "{raw} / {schema}"
            );
        }
    }

    #[test]
    fn integral_number_arguments_serialize_without_fraction() {
        let mut parser = Harness::new(
            OutputConfig {
                structured: false,
                start: crate::output::tagged::OutputStart::Content,
                tools: vec![
                    json!({"type":"function","function":{"name":"shell","parameters":{"type":"object","properties":{"command":{"type":"string"},"yield_time_ms":{"type":"number"}}}}}),
                ],
            },
            "number".into(),
        );
        parser
            .push("<tool_call>\n<function=shell>\n<parameter=command>\nsleep 25\n</parameter>\n<parameter=yield_time_ms>\n25000\n</parameter>\n</function>\n</tool_call>")
            .unwrap();
        parser.finish().unwrap();
        let arguments = parser.message()["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .unwrap()
            .to_owned();
        assert!(
            arguments.contains(r#""yield_time_ms":25000"#),
            "{arguments}"
        );
        assert!(!arguments.contains("25000.0"), "{arguments}");
    }

    #[test]
    fn compact_envelopes_preserve_newlines_and_indentation() {
        let text = "\nreason\n</think>\n\nContent\n<tool_call><function=lookup><parameter=city>\n    café\n\n</parameter></function></tool_call>";
        for split in text.char_indices().map(|(at, _)| at) {
            let mut parser = CompactChatMlOutput::new(config());
            let mut output = Accumulator::new("compact".into());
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
            assert_eq!(message["reasoning_content"], "\nreason\n", "split {split}");
            assert_eq!(message["content"], "\n\nContent\n", "split {split}");
            let args: Value = serde_json::from_str(
                message["tool_calls"][0]["function"]["arguments"]
                    .as_str()
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(args["city"], "\n    café\n\n", "split {split}");
        }
    }
    #[test]
    fn prose_tool_tag_mentions_remain_text_with_registered_tools() {
        let call = "<tool_call>\n<function=lookup>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
        for (start, text, reasoning, content, calls) in [
            (
                crate::output::tagged::OutputStart::Content,
                "The parser chokes on a literal `<tool_call>` tag in normal text. END".to_owned(),
                None,
                "The parser chokes on a literal `<tool_call>` tag in normal text. END",
                0,
            ),
            (
                crate::output::tagged::OutputStart::Content,
                "Write `<function=lookup>` or <tool_call>\nliterally, or `<tool_call><function=shell>` inline.".to_owned(),
                None,
                "Write `<function=lookup>` or <tool_call>\nliterally, or `<tool_call><function=shell>` inline.",
                0,
            ),
            (
                crate::output::tagged::OutputStart::Content,
                format!("Quote `<tool_call>` first.\n\n{call}"),
                None,
                "Quote `<tool_call>` first.",
                1,
            ),
            (
                crate::output::tagged::OutputStart::Reasoning,
                format!("Mention `<tool_call>` here.\n</think>\n\nThen `<function=x>`.\n\n{call}"),
                Some("Mention `<tool_call>` here."),
                "Then `<function=x>`.",
                1,
            ),
        ] {
            for split in text.char_indices().map(|(at, _)| at) {
                let mut parser = Harness::new(OutputConfig { start, ..config() }, "x".into());
                parser.push(&text[..split]).unwrap();
                parser.push(&text[split..]).unwrap();
                parser.finish().unwrap();
                let message = parser.message();
                assert_eq!(message["content"], content, "{text:?} at {split}");
                assert_eq!(
                    message.get("reasoning_content").and_then(Value::as_str),
                    reasoning,
                    "{text:?} at {split}"
                );
                assert_eq!(
                    message["tool_calls"].as_array().map_or(0, Vec::len),
                    calls,
                    "{text:?} at {split}"
                );
            }
        }
    }
    #[test]
    fn parameterized_tag_after_function_mention_remains_prose() {
        let prose = "Use <function=weather> <parameterized> literally.";
        for split in prose.char_indices().map(|(at, _)| at).chain([prose.len()]) {
            let mut parser = Harness::new(
                OutputConfig {
                    start: crate::output::tagged::OutputStart::Content,
                    ..config()
                },
                "prose".into(),
            );
            parser.push(&prose[..split]).unwrap();
            parser.push(&prose[split..]).unwrap();
            parser.finish().unwrap();
            assert_eq!(parser.message()["content"], prose, "split {split}");
            assert!(!parser.has_tools(), "split {split}");
        }

        let call = "<function=lookup> <parameter=city>Paris</parameter></function>";
        let mut parser = Harness::new(
            OutputConfig {
                start: crate::output::tagged::OutputStart::Content,
                ..config()
            },
            "call".into(),
        );
        parser.push(call).unwrap();
        parser.finish().unwrap();
        let arguments: Value = serde_json::from_str(
            parser.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(arguments, json!({"city":"Paris"}));
    }
    #[test]
    fn qwen_call_detection_keeps_unknown_prefixes_distinct_from_prose() {
        type Dialect = FunctionTags<true>;
        for (text, expected) in [
            ("<function=>", Some(false)),
            ("<function=weather extra>", Some(false)),
            ("<function=weather> <parameter name=q>", Some(false)),
            ("<function=weather> <parameterized>", Some(false)),
            ("<function=weather> <3", Some(false)),
            ("<tool_call><3", Some(false)),
            ("<function=weather> <param", None),
            ("<function=weather> <parameter=q", None),
            ("<function=weather> <parameter=bad literally.", None),
            ("<function=weather> <parameter=q>", Some(true)),
            ("<function=weather> < parameter =q>", Some(true)),
            ("<function=weather> </function>", Some(true)),
        ] {
            assert_eq!(
                <Dialect as ToolDialect>::starts_call(text),
                expected,
                "{text}"
            );
        }

        for prose in [
            "<function=>",
            "<function=weather extra>",
            "<function=weather> <parameter name=q>",
            "<function=weather> <parameterized>",
            "<function=weather> <3",
            "<tool_call><3",
        ] {
            let mut parser = ChatMlOutput::new(OutputConfig {
                start: crate::output::tagged::OutputStart::Content,
                ..config()
            });
            let mut events = parser.push(Input::Text(prose)).unwrap();
            events.extend(parser.finish(Termination::OutputLimit).unwrap());
            assert_eq!(events, [crate::output::Event::Content(prose.into())]);
        }

        for partial in [
            "<function=lookup>",
            "<tool_call>",
            "<function=lookup><param",
            "<function=lookup><parameter=q",
            "<function=lookup><parameter=bad literally.",
            "<function=lookup><parameter=city>Paris",
        ] {
            let make = || {
                ChatMlOutput::new(OutputConfig {
                    start: crate::output::tagged::OutputStart::Content,
                    ..config()
                })
            };
            let mut parser = make();
            assert!(parser.push(Input::Text(partial)).unwrap().is_empty());
            assert!(parser.finish(Termination::OutputLimit).unwrap().is_empty());

            let mut parser = make();
            assert!(parser.push(Input::Text(partial)).unwrap().is_empty());
            assert!(parser.finish(Termination::Eos).is_err());
        }
    }
    #[test]
    fn compact_calls_directly_after_text_still_parse() {
        let text = "Checking.<tool_call><function=lookup><parameter=city>Paris</parameter></function></tool_call>";
        for split in text.char_indices().map(|(at, _)| at) {
            let mut parser = CompactChatMlOutput::new(OutputConfig {
                start: crate::output::tagged::OutputStart::Content,
                ..config()
            });
            let mut output = Accumulator::new("compact".into());
            for part in [&text[..split], &text[split..]] {
                output
                    .apply(parser.push(Input::Text(part)).unwrap())
                    .unwrap();
            }
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let message = output.message();
            assert_eq!(message["content"], "Checking.", "split {split}");
            assert_eq!(message["tool_calls"][0]["function"]["name"], "lookup");
        }
    }
    #[test]
    fn tag_like_text_is_preserved_without_registered_tools() {
        let mut parser = Harness::new(
            OutputConfig {
                structured: false,
                start: crate::output::tagged::OutputStart::Content,
                tools: vec![],
            },
            "x".into(),
        );
        parser.push("Use <tool_call> as an example.\n").unwrap();
        parser.finish().unwrap();
        assert_eq!(
            parser.message()["content"],
            "Use <tool_call> as an example.\n"
        );
    }
    #[test]
    fn canonical_checkpoint_template_tool_record_preserves_nested_arguments() {
        let fixture: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/frontend/qwen38.json"
        )))
        .unwrap();
        let case = fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["name"] == "tool_calls")
            .unwrap();
        let rendered = case["rendered"].as_str().unwrap();
        let assistant = rendered.rsplit_once("<|im_start|>assistant\n").unwrap().1;
        let end = assistant.find("</tool_call>").unwrap() + "</tool_call>".len();
        let mut parser = Harness::new(
            OutputConfig {
                start: crate::output::tagged::OutputStart::Content,
                tools: case["options"]["tools"].as_array().unwrap().clone(),
                structured: false,
            },
            "canonical".into(),
        );
        for character in assistant[..end].chars() {
            parser.push(&character.to_string()).unwrap();
        }
        parser.finish().unwrap();
        let message = parser.message();
        assert_eq!(message["reasoning_content"], "Need two sources.");
        let arguments: Value = serde_json::from_str(
            message["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        let expected = &case["messages"]
            .as_array()
            .unwrap()
            .iter()
            .find(|message| message.get("tool_calls").is_some())
            .unwrap()["tool_calls"][0]["function"]["arguments"];
        assert_eq!(&arguments, expected);
    }
    #[test]
    fn structured_content_preserves_literal_reasoning_and_tool_tags() {
        let text = r#"{"literal":"<think>café 世界</think><tool_call><function=lookup></function></tool_call>"}"#;
        for split in text.char_indices().map(|(index, _)| index) {
            let mut parser = Harness::new(
                OutputConfig {
                    structured: true,
                    start: crate::output::tagged::OutputStart::Content,
                    ..config()
                },
                "json".into(),
            );
            parser.push(&text[..split]).unwrap();
            parser.push(&text[split..]).unwrap();
            parser.finish().unwrap();
            assert_eq!(parser.message()["content"], text);
            assert!(parser.message().get("reasoning_content").is_none());
            assert!(!parser.has_tools());
        }
    }
    #[test]
    fn structured_answers_follow_reasoning_and_tools_without_parsing_literal_tags() {
        let answer = r#"{"literal":"<think>世界</think><tool_call>literal</tool_call>"}"#;
        let text = format!(
            "Check sources.</think>\n\n<tool_call><function=lookup><parameter=query>alpha</parameter></function></tool_call>\n{answer}"
        );
        for split in text.char_indices().map(|(index, _)| index) {
            let mut parser = Harness::new(
                OutputConfig {
                    structured: true,
                    start: crate::output::tagged::OutputStart::Reasoning,
                    ..config()
                },
                "structured".into(),
            );
            parser.push(&text[..split]).unwrap();
            parser.push(&text[split..]).unwrap();
            parser.finish().unwrap();
            let message = parser.message();
            assert_eq!(message["reasoning_content"], "Check sources.");
            assert_eq!(message["content"].as_str().unwrap().trim(), answer);
            assert_eq!(message["tool_calls"].as_array().unwrap().len(), 1);
            assert_eq!(message["tool_calls"][0]["function"]["name"], "lookup");
        }
    }
    #[test]
    fn terminal_cause_preserves_incomplete_call_errors_and_never_fabricates_calls() {
        for cause in [Termination::Eos, Termination::OutputLimit] {
            let mut parser = ChatMlOutput::new(OutputConfig {
                start: crate::output::tagged::OutputStart::Content,
                ..config()
            });
            assert!(
                parser
                    .push(Input::Text("<tool_call><function=lookup>"))
                    .unwrap()
                    .is_empty()
            );
            if cause == Termination::Eos {
                assert!(parser.finish(cause).is_err());
            } else {
                assert!(parser.finish(cause).unwrap().is_empty());
            }
        }
        for cause in [
            Termination::Cancelled,
            Termination::ExecutionError,
            Termination::UserStop,
        ] {
            let mut parser = ChatMlOutput::new(OutputConfig {
                start: crate::output::tagged::OutputStart::Content,
                ..config()
            });
            parser
                .push(Input::Text("<tool_call><function=lookup>"))
                .unwrap();
            assert!(parser.finish(cause).unwrap().is_empty());
        }
    }

    #[test]
    fn unclosed_function_tags_recover_complete_parameters_at_eos_or_tool_close() {
        let cases: &[(
            &str,
            crate::output::tagged::OutputStart,
            Option<&str>,
            Option<&str>,
            &[(&str, Value)],
        )] = &[
            (
                "<tool_call>\n<function=lookup>\n<parameter=city>\nParis\n</parameter>\n",
                crate::output::tagged::OutputStart::Content,
                None,
                None,
                &[("lookup", json!({"city":"Paris"}))],
            ),
            (
                "<tool_call><function=lookup><parameter=city>Paris<parameter=n>3</parameter>",
                crate::output::tagged::OutputStart::Content,
                None,
                None,
                &[("lookup", json!({"city":"Paris","n":3}))],
            ),
            (
                "<tool_call><function=lookup><parameter=city></parameter>",
                crate::output::tagged::OutputStart::Content,
                None,
                None,
                &[("lookup", json!({"city":""}))],
            ),
            (
                "<function=lookup><parameter=city>Paris</parameter>",
                crate::output::tagged::OutputStart::Content,
                None,
                None,
                &[("lookup", json!({"city":"Paris"}))],
            ),
            (
                "<tool_call><function=lookup><parameter=city>Paris</parameter></tool_call>Done.",
                crate::output::tagged::OutputStart::Content,
                None,
                Some("Done."),
                &[("lookup", json!({"city":"Paris"}))],
            ),
            (
                "<tool_call><function=lookup><parameter=city>Paris</parameter></tool_call></tool_call>",
                crate::output::tagged::OutputStart::Content,
                None,
                Some("</tool_call>"),
                &[("lookup", json!({"city":"Paris"}))],
            ),
            (
                "<tool_call><function=lookup><parameter=city>Paris</parameter></tool_call><tool_call><function=lookup><parameter=city>Lyon</parameter></tool_call>",
                crate::output::tagged::OutputStart::Content,
                None,
                None,
                &[
                    ("lookup", json!({"city":"Paris"})),
                    ("lookup", json!({"city":"Lyon"})),
                ],
            ),
            (
                "Plan.<tool_call><function=lookup><parameter=city>Paris</parameter>",
                crate::output::tagged::OutputStart::Reasoning,
                Some("Plan."),
                None,
                &[("lookup", json!({"city":"Paris"}))],
            ),
            (
                "<tool_call><function=lookup><parameter=city>Paris</parameter></function>\n<tool_call><function=lookup><parameter=city>Lyon</parameter>",
                crate::output::tagged::OutputStart::Content,
                None,
                None,
                &[
                    ("lookup", json!({"city":"Paris"})),
                    ("lookup", json!({"city":"Lyon"})),
                ],
            ),
        ];
        for &(text, start, reasoning, content, expected_calls) in cases {
            for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
                let mut parser = Harness::new(OutputConfig { start, ..config() }, "eos".into());
                parser.push(&text[..split]).unwrap();
                parser.push(&text[split..]).unwrap();
                parser.finish().unwrap();
                let message = parser.message();
                assert_eq!(
                    message.get("reasoning_content").and_then(Value::as_str),
                    reasoning,
                    "{text:?} split {split}"
                );
                assert_eq!(
                    message.get("content").and_then(Value::as_str),
                    content,
                    "{text:?} split {split}"
                );
                let calls = message["tool_calls"].as_array().unwrap();
                assert_eq!(calls.len(), expected_calls.len(), "{text:?} split {split}");
                for ((name, expected_args), call) in expected_calls.iter().zip(calls.iter()) {
                    assert_eq!(call["function"]["name"], *name, "{text:?} split {split}");
                    let args: Value =
                        serde_json::from_str(call["function"]["arguments"].as_str().unwrap())
                            .unwrap();
                    assert_eq!(&args, expected_args, "{text:?} split {split}");
                }
            }
        }
        // Compact dialect preserves wrapping newlines verbatim on EOS recovery too.
        let compact = "<tool_call><function=lookup><parameter=city>\n  café\n</parameter>\n";
        for split in compact.char_indices().map(|(at, _)| at) {
            let mut parser = CompactChatMlOutput::new(OutputConfig {
                start: crate::output::tagged::OutputStart::Content,
                ..config()
            });
            let mut output = Accumulator::new("compact-eos".into());
            for part in [&compact[..split], &compact[split..]] {
                output
                    .apply(parser.push(Input::Text(part)).unwrap())
                    .unwrap();
            }
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let args: Value = serde_json::from_str(
                output.message()["tool_calls"][0]["function"]["arguments"]
                    .as_str()
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(args, json!({"city":"\n  café\n"}), "split {split}");
        }
    }

    #[test]
    fn unclosed_function_tags_reject_partial_values_strict_and_non_eos() {
        for invalid in [
            "<tool_call><function=lookup>",
            "<tool_call><function=lookup><parameter=city>Paris",
            "<tool_call><function=lookup><parameter=city>Paris</tool_call>",
            "<tool_call><function=lookup><parameter=city>Paris</parameter><parameter=n>3",
            "<tool_call><function=lookup><parameter=city>Paris</parameter></func",
            "<tool_call><function=lookup><parameter=city>Paris</parameter>trailing",
            "<tool_call><function=lookup><parameter=city>Paris</parameter><parameter=n>3</tool_call>",
        ] {
            for split in invalid.char_indices().map(|(at, _)| at) {
                let mut parser = ChatMlOutput::new(OutputConfig {
                    start: crate::output::tagged::OutputStart::Content,
                    ..config()
                });
                let pushed = parser
                    .push(Input::Text(&invalid[..split]))
                    .and_then(|_| parser.push(Input::Text(&invalid[split..])));
                assert!(
                    pushed.is_err() || parser.finish(Termination::Eos).is_err(),
                    "{invalid:?} at split {split}"
                );
            }
        }
        // Strict function tools still require explicit `</function>`.
        let strict_config = OutputConfig {
            structured: false,
            start: crate::output::tagged::OutputStart::Content,
            tools: vec![json!({"type":"function","function":{
                "name":"lookup","strict":true,
                "parameters":{"type":"object","additionalProperties":false,"required":["city"],
                    "properties":{"city":{"type":"string"}}}
            }})],
        };
        for strict_missing in [
            "<tool_call><function=lookup><parameter=city>Paris</parameter>",
            "<tool_call><function=lookup><parameter=city>Paris</parameter></tool_call>",
        ] {
            let mut parser = ChatMlOutput::new(strict_config.clone());
            let pushed = parser.push(Input::Text(strict_missing));
            assert!(
                pushed.is_err() || parser.finish(Termination::Eos).is_err(),
                "{strict_missing:?}"
            );
        }
        // Direct ToolDialect::parse / parse_eos and OutputStart::ToolBody enforce closing rules.
        assert_eq!(
            FunctionTags::<true>::parse(
                "<function=lookup><parameter=city>Paris</parameter></function>",
                &config().tools,
            )
            .unwrap(),
            vec![("lookup".into(), r#"{"city":"Paris"}"#.into())]
        );
        assert!(
            FunctionTags::<true>::parse(
                "<function=lookup><parameter=city>Paris</parameter>",
                &config().tools,
            )
            .is_err()
        );
        assert!(FunctionTags::<true>::parse_eos("<function=lookup>", &config().tools).is_err());
        let mut tool_body = ChatMlOutput::new(OutputConfig {
            start: crate::output::tagged::OutputStart::ToolBody,
            ..config()
        });
        tool_body.push(Input::Text("<function=lookup>")).unwrap();
        assert!(tool_body.finish(Termination::Eos).is_err());

        // Non-EOS termination causes always omit unclosed calls.
        for cause in [
            Termination::OutputLimit,
            Termination::UserStop,
            Termination::Cancelled,
            Termination::ExecutionError,
        ] {
            let mut parser = ChatMlOutput::new(OutputConfig {
                start: crate::output::tagged::OutputStart::Content,
                ..config()
            });
            parser
                .push(Input::Text(
                    "<tool_call><function=lookup><parameter=city>Paris</parameter>",
                ))
                .unwrap();
            assert!(parser.finish(cause).unwrap().is_empty(), "{cause:?}");
        }
    }

    #[test]
    fn starts_call_is_prefix_monotonic_and_possible_parameter_start_covers_all_prefixes() {
        // Every whitespace-padded `< parameter = name >` prefix before `>` must keep
        // `possible_parameter_start` true so streaming never misclassifies it as prose.
        for sp1 in ["", " ", "\n\t"] {
            for sp2 in ["", " ", "\n"] {
                for sp3 in ["", " ", "\t"] {
                    for name in ["k", "city", "α_1"] {
                        let full = format!("<{sp1}parameter{sp2}={sp3}{name}>");
                        assert_eq!(parameter_start(&full), Some((name, "")), "{full:?}");
                        for (at, _) in full.char_indices() {
                            if at == 0 {
                                continue;
                            }
                            let prefix = &full[..at];
                            assert!(parameter_start(prefix).is_none(), "{prefix:?}");
                            assert!(possible_parameter_start(prefix), "{prefix:?}");
                        }
                    }
                }
            }
        }
        // Exhaustively check prefix monotonicity of `FunctionTags::starts_call` across
        // `<tool_call>` and bare `<function=` openers and every UTF-8 prefix boundary.
        const TOKENS: [&str; 10] = [
            "<function=",
            "f",
            ">",
            " ",
            "\n",
            "<parameter=",
            "< param",
            "</function>",
            "ized>",
            "α",
        ];
        let (mut saw_true, mut saw_false, mut saw_none) = (false, false, false);
        for opener in ["<tool_call>", "<function="] {
            for &a in &TOKENS {
                for &b in &TOKENS {
                    for &c in &TOKENS {
                        let full = format!("{opener}{a}{b}{c}");
                        let mut prev: Option<bool> = None;
                        for (at, _) in full.char_indices().chain([(full.len(), '\0')]) {
                            if at < opener.len() {
                                continue;
                            }
                            let prefix = &full[..at];
                            let decision = FunctionTags::<true>::starts_call(prefix);
                            match decision {
                                Some(true) => saw_true = true,
                                Some(false) => saw_false = true,
                                None => saw_none = true,
                            }
                            if let Some(settled) = prev {
                                assert_eq!(
                                    decision,
                                    Some(settled),
                                    "non-monotonic starts_call transition on {full:?} at {at} ({prefix:?})"
                                );
                            }
                            prev = prev.or(decision);
                        }
                    }
                }
            }
        }
        assert!(saw_true && saw_false && saw_none);
    }

    #[test]
    fn unconstrained_nested_and_top_level_schemas_preserve_json_types() {
        let apply_filters = json!({
            "type": "function",
            "function": {
                "name": "apply_filters",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filters": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "column": {"type": "string"},
                                    "operator": {"type": "string"},
                                    "value": {},
                                    "type": {"type": "string"}
                                },
                                "required": ["column", "operator", "value"],
                                "additionalProperties": false
                            }
                        },
                        "payload": {},
                        "described": {"description": "Any JSON value"},
                        "union_any": {"anyOf": [{"type": "string"}, {}]},
                        "all_string": {"allOf": [{"description": "code"}, {"type": "string"}]},
                        "obj_or_str": {"anyOf": [{"type": "object"}, {"type": "string"}]},
                        "raw_text": {"type": "string"}
                    },
                    "additionalProperties": true
                }
            }
        });
        let call = concat!(
            "<tool_call>\n<function=apply_filters>\n",
            "<parameter=filters>\n",
            r#"[{"column":"name","operator":"any of","value":["user_input"]},{"column":"type","operator":"any of","value":["SPAN"]},{"column":"meta","operator":"eq","value":{"k":1}},{"column":"count","operator":"eq","value":42},{"column":"flag","operator":"eq","value":true},{"column":"empty","operator":"eq","value":null},{"column":"literal","operator":"eq","value":"42"}]"#,
            "\n</parameter>\n",
            "<parameter=payload>\n[\"a\",\"b\"]\n</parameter>\n",
            "<parameter=described>\n{\"x\":true}\n</parameter>\n",
            "<parameter=union_any>\n[1,2]\n</parameter>\n",
            "<parameter=all_string>\n[1,2]\n</parameter>\n",
            "<parameter=obj_or_str>\n3\n</parameter>\n",
            "<parameter=raw_text>\n[\"stay_string\"]\n</parameter>\n",
            "<parameter=extra>\n[\"from_additional\"]\n</parameter>\n",
            "</function>\n</tool_call>"
        );
        let mut parser = Harness::new(
            OutputConfig {
                structured: false,
                start: crate::output::tagged::OutputStart::Content,
                tools: vec![apply_filters],
            },
            "untyped".into(),
        );
        parser.push(call).unwrap();
        parser.finish().unwrap();
        let args: Value = serde_json::from_str(
            parser.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            args,
            json!({
                "filters": [
                    {"column": "name", "operator": "any of", "value": ["user_input"]},
                    {"column": "type", "operator": "any of", "value": ["SPAN"]},
                    {"column": "meta", "operator": "eq", "value": {"k": 1}},
                    {"column": "count", "operator": "eq", "value": 42},
                    {"column": "flag", "operator": "eq", "value": true},
                    {"column": "empty", "operator": "eq", "value": null},
                    {"column": "literal", "operator": "eq", "value": "42"}
                ],
                "payload": ["a", "b"],
                "described": {"x": true},
                "union_any": [1, 2],
                "all_string": "[1,2]",
                "obj_or_str": "3",
                "raw_text": "[\"stay_string\"]",
                "extra": ["from_additional"]
            })
        );

        // Plain non-JSON text remains a string under unconstrained schemas,
        // undeclared parameters remain strings, and typeless container schemas
        // still coerce typed nested leaves.
        assert_eq!(
            parameter_value("plain text", Some(&json!({}))).unwrap(),
            json!("plain text")
        );
        assert_eq!(parameter_value("42", None).unwrap(), json!("42"));
        assert_eq!(
            parameter_value(
                r#"{"items":["3","4"],"const_num":"5","nested":"[{\"n\":\"6\"}]"}"#,
                Some(&json!({
                    "properties": {
                        "items": {"items": {"type": "integer"}},
                        "const_num": {"const": 5},
                        "nested": {
                            "type": "array",
                            "items": {"properties": {"n": {"type": "integer"}}}
                        }
                    }
                })),
            )
            .unwrap(),
            json!({"items": [3, 4], "const_num": 5, "nested": [{"n": 6}]})
        );
    }

    #[test]
    fn literal_closing_tool_tag_inside_parameter_value_parses_across_every_split() {
        let cases: &[(&str, &[(&str, Value)])] = &[
            (
                "</think><tool_call><function=lookup><parameter=city>grep </tool_call> pattern</parameter></function></tool_call>",
                &[("lookup", json!({"city": "grep </tool_call> pattern"}))],
            ),
            (
                "</think><tool_call><function=lookup><parameter=city>a</tool_call>b</function></tool_call>",
                &[("lookup", json!({"city": "a</tool_call>b"}))],
            ),
            (
                "</think><tool_call><function=lookup><parameter=city>a</tool_call>b</ parameter ></function></tool_call>",
                &[("lookup", json!({"city": "a</tool_call>b"}))],
            ),
            (
                "</think><tool_call><function=lookup><parameter=city>a</tool_call>b</parameter></function></tool_call><tool_call><function=lookup><parameter=city>c</parameter></function></tool_call>",
                &[
                    ("lookup", json!({"city": "a</tool_call>b"})),
                    ("lookup", json!({"city": "c"})),
                ],
            ),
        ];
        for &(text, expected_calls) in cases {
            for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
                for compact in [false, true] {
                    let mut output = Accumulator::new("chatml-literal-close".into());
                    if compact {
                        let mut parser = CompactChatMlOutput::new(config());
                        for part in [&text[..split], &text[split..]] {
                            output
                                .apply(parser.push(Input::Text(part)).unwrap())
                                .unwrap();
                        }
                        output
                            .apply(parser.finish(Termination::Eos).unwrap())
                            .unwrap();
                    } else {
                        let mut parser = ChatMlOutput::new(config());
                        for part in [&text[..split], &text[split..]] {
                            output
                                .apply(parser.push(Input::Text(part)).unwrap())
                                .unwrap();
                        }
                        output
                            .apply(parser.finish(Termination::Eos).unwrap())
                            .unwrap();
                    }
                    output.finish().unwrap();
                    let message = output.message();
                    let calls = message["tool_calls"].as_array().unwrap();
                    assert_eq!(
                        calls.len(),
                        expected_calls.len(),
                        "split {split} compact {compact}"
                    );
                    for ((name, expected_args), call) in expected_calls.iter().zip(calls.iter()) {
                        assert_eq!(
                            call["function"]["name"], *name,
                            "split {split} compact {compact}"
                        );
                        let args: Value =
                            serde_json::from_str(call["function"]["arguments"].as_str().unwrap())
                                .unwrap();
                        assert_eq!(&args, expected_args, "split {split} compact {compact}");
                    }
                }
            }
        }

        // Single-character streaming handles literal `</tool_call>` inside `<parameter>`.
        let mut parser = ChatMlOutput::new(config());
        let mut output = Accumulator::new("chatml-char-by-char".into());
        let mut char_buf = [0u8; 4];
        for ch in cases[0].0.chars() {
            let s = ch.encode_utf8(&mut char_buf);
            output.apply(parser.push(Input::Text(s)).unwrap()).unwrap();
        }
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        let args: Value = serde_json::from_str(
            output.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(args, json!({"city": "grep </tool_call> pattern"}));

        // Unterminated `<parameter>` followed by `</tool_call>` and EOS still fails.
        let mut parser = ChatMlOutput::new(config());
        let pushed = parser.push(Input::Text(
            "</think><tool_call><function=lookup><parameter=city>unfinished</tool_call>",
        ));
        assert!(pushed.is_err() || parser.finish(Termination::Eos).is_err());

        // Strict tool with literal `</tool_call>` succeeds when closed and fails when unclosed at EOS.
        let strict_tools = vec![json!({"type":"function", "function": {
            "name":"strict_lookup", "strict":true,
            "parameters":{"type":"object", "additionalProperties":false, "required":["city"],
                "properties":{"city":{"type":"string"}}}
        }})];
        let mut parser = ChatMlOutput::new(OutputConfig {
            tools: strict_tools.clone(),
            ..config()
        });
        let mut output = Accumulator::new("chatml-strict-closed".into());
        output
            .apply(
                parser
                    .push(Input::Text(
                        "</think><tool_call><function=strict_lookup><parameter=city>a</tool_call>b</parameter></function></tool_call>",
                    ))
                    .unwrap(),
            )
            .unwrap();
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        assert_eq!(
            output.message()["tool_calls"][0]["function"]["arguments"],
            r#"{"city":"a</tool_call>b"}"#
        );

        let mut parser = ChatMlOutput::new(OutputConfig {
            tools: strict_tools,
            ..config()
        });
        parser
            .push(Input::Text(
                "</think><tool_call><function=strict_lookup><parameter=city>a</tool_call>b</parameter>",
            ))
            .unwrap();
        assert!(parser.finish(Termination::Eos).is_err());

        // Many literal `</tool_call>` markers inside one `<parameter>` scan linearly.
        let repeated = "</tool_call>".repeat(40_000);
        let large = format!(
            "</think><tool_call><function=lookup><parameter=city>{repeated}</parameter></function></tool_call>"
        );
        let mut parser = ChatMlOutput::new(config());
        let mut output = Accumulator::new("chatml-linear".into());
        for chunk in large.as_bytes().chunks(4096) {
            let s = std::str::from_utf8(chunk).unwrap();
            output.apply(parser.push(Input::Text(s)).unwrap()).unwrap();
        }
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        let args: Value = serde_json::from_str(
            output.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(args["city"].as_str().unwrap(), repeated);
    }

    /// Differential oracle frozen verbatim from the pre-`#411` implementation in
    /// `helios/src/output/chatml.rs` at commit `708be5b6` (merge-base `deb67c12`
    /// prior to `853627a6`). Keep unmodified so regressions in the SWAR scanner,
    /// `lt_can_be_*` prefilters, `declared_schema_type_mask`, or `coerce_nested`
    /// early-return fast paths are caught against the original semantics.
    #[test]
    fn differential_parity_against_legacy_scanner_and_coercion() {
        fn legacy_json_type_name(value: &Value) -> &'static str {
            match value {
                Value::Null => "null",
                Value::Bool(_) => "boolean",
                Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
                Value::Number(_) => "number",
                Value::String(_) => "string",
                Value::Array(_) => "array",
                Value::Object(_) => "object",
            }
        }

        fn legacy_declared_schema_types<'a>(
            schema: &'a Value,
            kinds: &mut Vec<&'a str>,
            depth: usize,
        ) -> bool {
            if depth >= 128 {
                return true;
            }
            if let Some(allowed) = schema.as_bool() {
                return allowed;
            }
            if !schema.is_object() {
                return false;
            }
            let start = kinds.len();
            match schema.get("type") {
                Some(Value::String(kind)) => kinds.push(kind),
                Some(Value::Array(types)) => kinds.extend(types.iter().filter_map(Value::as_str)),
                _ => {}
            }
            if let Some(constant) = schema.get("const") {
                kinds.push(legacy_json_type_name(constant));
            }
            if let Some(values) = schema.get("enum").and_then(Value::as_array) {
                kinds.extend(values.iter().map(|value| legacy_json_type_name(value)));
            }
            if kinds.len() == start {
                if schema.get("properties").is_some()
                    || schema.get("additionalProperties").is_some()
                {
                    kinds.push("object");
                }
                if schema.get("items").is_some() || schema.get("prefixItems").is_some() {
                    kinds.push("array");
                }
            }
            let explicit = kinds.len() > start;
            let mut union_unconstrained = false;
            for key in ["anyOf", "oneOf"] {
                if let Some(branches) = schema.get(key).and_then(Value::as_array) {
                    for branch in branches {
                        if legacy_declared_schema_types(branch, kinds, depth + 1) {
                            union_unconstrained = true;
                        }
                    }
                }
            }
            if let Some(branches) = schema.get("allOf").and_then(Value::as_array) {
                for branch in branches {
                    let _ = legacy_declared_schema_types(branch, kinds, depth + 1);
                }
            }
            (!explicit && union_unconstrained) || kinds.len() == start
        }

        fn legacy_parameter_types<'a>(schema: Option<&'a Value>, kinds: &mut Vec<&'a str>) -> bool {
            let Some(schema) = schema else {
                kinds.push("string");
                return false;
            };
            legacy_declared_schema_types(schema, kinds, 0)
        }

        fn legacy_parameter_start(text: &str) -> Option<(&str, &str)> {
            text.strip_prefix('<')?
                .trim_start()
                .strip_prefix("parameter")?
                .trim_start()
                .strip_prefix('=')?
                .trim_start()
                .split_once('>')
        }

        fn legacy_parameter_end(text: &str) -> Option<&str> {
            text.strip_prefix('<')?
                .trim_start()
                .strip_prefix('/')?
                .trim_start()
                .strip_prefix("parameter")?
                .trim_start()
                .strip_prefix('>')
        }

        fn legacy_possible_parameter_start(text: &str) -> bool {
            let Some(text) = text.strip_prefix('<') else {
                return false;
            };
            let text = text.trim_start();
            if "parameter".starts_with(text) {
                return true;
            }
            let Some(text) = text.strip_prefix("parameter") else {
                return false;
            };
            let text = text.trim_start();
            text.is_empty() || text.starts_with('=')
        }

        fn legacy_possible_parameter_end(text: &str) -> bool {
            let Some(text) = text.strip_prefix('<') else {
                return false;
            };
            let text = text.trim_start();
            if text.is_empty() {
                return true;
            }
            let Some(text) = text.strip_prefix('/') else {
                return false;
            };
            let text = text.trim_start();
            if "parameter".starts_with(text) {
                return true;
            }
            let Some(text) = text.strip_prefix("parameter") else {
                return false;
            };
            text.trim_start().is_empty()
        }

        fn legacy_scan_value_end(tail: &str) -> std::result::Result<usize, usize> {
            for (at, _) in tail.match_indices('<') {
                let suffix = &tail[at..];
                if let Some(rest) = legacy_parameter_end(suffix) {
                    return Ok(at + suffix.len() - rest.len());
                }
                if legacy_parameter_start(suffix).is_some() || suffix.starts_with("</function>") {
                    return Ok(at);
                }
                if legacy_possible_parameter_end(suffix)
                    || legacy_possible_parameter_start(suffix)
                    || "</function>".starts_with(suffix)
                {
                    return Err(at);
                }
            }
            Err(tail.len())
        }

        fn legacy_find_complete_tag_end(tail: &str) -> Option<(usize, usize)> {
            for (at, _) in tail.match_indices('<') {
                let suffix = &tail[at..];
                if let Some(rest) = legacy_parameter_end(suffix) {
                    return Some((at, suffix.len() - rest.len()));
                }
                if legacy_parameter_start(suffix).is_some() || suffix.starts_with("</function>") {
                    return Some((at, 0));
                }
            }
            None
        }

        fn legacy_scalar_parameter_value(raw: &str, schema: Option<&Value>) -> Value {
            let parsed = serde_json::from_str::<Value>(raw);
            let mut kinds = Vec::new();
            if legacy_parameter_types(schema, &mut kinds) {
                return parsed.unwrap_or_else(|_| Value::String(raw.into()));
            }
            let mut value = None;
            for kind in [
                "null", "integer", "number", "boolean", "object", "array", "string",
            ] {
                if !kinds.contains(&kind) {
                    continue;
                }
                value = match kind {
                    "null" if raw.eq_ignore_ascii_case("null") => Some(Value::Null),
                    "integer" => integer_value(raw),
                    "number" => parsed
                        .as_ref()
                        .ok()
                        .filter(|value| value.is_number())
                        .cloned()
                        .or_else(|| integer_value(raw))
                        .or_else(|| {
                            raw.trim()
                                .parse::<f64>()
                                .ok()
                                .and_then(serde_json::Number::from_f64)
                                .map(Value::Number)
                        }),
                    "boolean" => match raw.trim().to_ascii_lowercase().as_str() {
                        "true" | "1" => Some(Value::Bool(true)),
                        "false" | "0" => Some(Value::Bool(false)),
                        _ => None,
                    },
                    "object" => parsed.as_ref().ok().filter(|v| v.is_object()).cloned(),
                    "array" => parsed.as_ref().ok().filter(|v| v.is_array()).cloned(),
                    "string" => Some(Value::String(raw.into())),
                    _ => None,
                };
                if value.is_some() {
                    break;
                }
            }
            value
                .or_else(|| parsed.ok())
                .unwrap_or_else(|| Value::String(raw.into()))
        }

        fn legacy_coerce_nested(value: &mut Value, schema: &Value, depth: usize) {
            if depth >= 128 {
                return;
            }
            match value {
                Value::Object(fields) => {
                    let properties = schema.get("properties").and_then(Value::as_object);
                    let additional = schema
                        .get("additionalProperties")
                        .filter(|v| v.is_object() || v.as_bool() == Some(true));
                    for (key, child) in fields {
                        if let Some(property) = properties.and_then(|p| p.get(key)).or(additional) {
                            legacy_coerce_nested(child, property, depth + 1);
                        }
                    }
                }
                Value::Array(items) => {
                    let prefix = schema.get("prefixItems").and_then(Value::as_array);
                    let item_schema = schema
                        .get("items")
                        .filter(|v| v.is_object() || v.as_bool() == Some(true));
                    for (index, child) in items.iter_mut().enumerate() {
                        if let Some(child_schema) = prefix
                            .and_then(|p| p.get(index))
                            .filter(|v| v.is_object() || v.as_bool() == Some(true))
                            .or(item_schema)
                        {
                            legacy_coerce_nested(child, child_schema, depth + 1);
                        }
                    }
                }
                Value::String(text) => {
                    let mut kinds = Vec::new();
                    let unconstrained = legacy_parameter_types(Some(schema), &mut kinds);
                    if !unconstrained && !kinds.contains(&"string") {
                        *value = legacy_scalar_parameter_value(text, Some(schema));
                        if value.is_object() || value.is_array() {
                            legacy_coerce_nested(value, schema, depth + 1);
                        }
                    }
                }
                Value::Null | Value::Bool(_) | Value::Number(_) => {}
            }
        }

        fn legacy_parameter_value(raw: &str, schema: Option<&Value>) -> Value {
            let mut value = legacy_scalar_parameter_value(raw, schema);
            if let Some(schema) = schema {
                legacy_coerce_nested(&mut value, schema, 0);
            }
            value
        }

        // 1. Exhaustive scan_value_end, find_complete_tag_end (lt_can_be_complete_tag
        //    gate in parse_tool_candidate), and tag-parser parity across ASCII/UTF-8
        //    whitespace, SWAR 8-byte alignment offsets (0..17), HTML/generics `<`,
        //    and partial prefixes.
        let fragments = [
            "plain text without tags",
            "a < b && Vec<u8> && <div><span><p><pre></p></div>",
            "prefix</parameter>rest",
            "prefix<parameter=x>rest",
            "prefix</function>rest",
            "prefix< \t\x0b\x0c\u{00A0}\u{3000}/\u{00A0}parameter\u{3000}>rest",
            "prefix<\u{00A0}parameter\u{3000}=\u{00A0}foo>rest",
            "prefix<",
            "prefix</",
            "prefix<p",
            "prefix<pa",
            "prefix<param",
            "prefix<parameter",
            "prefix<parameter=",
            "prefix</p",
            "prefix</f",
            "prefix</func",
            "prefix</functio",
            "prefix< \u{00A0}",
            "prefix</ \u{00A0}param",
            "prefix<p>not param</p>and<parameter=k>v",
            "prefix</foo>and</bar>and</parameter>",
            "prefix<parameterized>keep</parameter>",
            "café 世界 <\u{2003}/\u{2003}parameter>",
        ];
        for pad in 0..=17 {
            let lead = "a".repeat(pad);
            for frag in fragments {
                let sample = format!("{lead}{frag}");
                for (at, _) in sample.char_indices().chain([(sample.len(), '\0')]) {
                    let prefix = &sample[..at];
                    assert_eq!(
                        FunctionTags::<true>::scan_value_end(prefix),
                        legacy_scan_value_end(prefix),
                        "scan_value_end mismatch on {prefix:?}"
                    );
                    assert_eq!(
                        find_complete_tag_end(prefix),
                        legacy_find_complete_tag_end(prefix),
                        "find_complete_tag_end mismatch on {prefix:?}"
                    );
                }
            }
        }

        // End-to-end parse_tool_candidate parity on complete and incomplete envelopes
        // exercising `lt_can_be_complete_tag` across ASCII/UTF-8 whitespace and HTML `<`.
        let parse_tools = vec![json!({
            "type": "function",
            "function": {
                "name": "edit",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "string"},
                        "n": {"type": "integer"}
                    }
                }
            }
        })];
        for (body, expected_code, expected_n) in [
            (
                "<function=edit><parameter=code>a < b && <p>x</p> && </foo><\u{00A0}/\u{00A0}parameter><parameter=n>7</parameter></function>",
                "a < b && <p>x</p> && </foo>",
                Some(7),
            ),
            (
                "<function=edit><parameter=code>Vec<u8> <parameterized>x<\u{3000}parameter\u{3000}=\u{3000}n>9</function>",
                "Vec<u8> <parameterized>x",
                Some(9),
            ),
            (
                "<function=edit><parameter=code>trailing < and </ and <p and </f</function>",
                "trailing < and </ and <p and </f",
                None,
            ),
        ] {
            let Candidate::Complete(calls) =
                parse_tool_candidate(body, &parse_tools, false, false).unwrap()
            else {
                panic!("expected complete tool call for {body:?}");
            };
            let args: Value = serde_json::from_str(&calls[0].1).unwrap();
            assert_eq!(args["code"], expected_code);
            if let Some(n) = expected_n {
                assert_eq!(args["n"], n);
            }
        }
        // Unterminated trailing prefixes must report IncompleteValue via `lt_can_be_complete_tag`.
        for incomplete in [
            "<function=edit><parameter=code>abc<",
            "<function=edit><parameter=code>abc</",
            "<function=edit><parameter=code>abc<p",
            "<function=edit><parameter=code>abc</param",
            "<function=edit><parameter=code>abc<\u{00A0}/",
        ] {
            assert!(
                matches!(
                    parse_tool_candidate(incomplete, &parse_tools, false, false).unwrap(),
                    Candidate::IncompleteValue
                ),
                "expected IncompleteValue for {incomplete:?}"
            );
        }

        // 2. Exhaustive scalar_parameter_value & parameter_value parity across tricky
        //    values and schema combinations (including double-quoted scalars, `-0`,
        //    leading zeros, non-standard type names, unions, allOf, const, enum, nested).
        let schemas: Vec<Option<Value>> = vec![
            None,
            Some(json!(true)),
            Some(json!(false)),
            Some(json!({})),
            Some(json!({"type": "string"})),
            Some(json!({"type": "string", "description": "text"})),
            Some(json!({"type": "integer"})),
            Some(json!({"type": "number"})),
            Some(json!({"type": "boolean"})),
            Some(json!({"type": "null"})),
            Some(json!({"type": "object"})),
            Some(json!({"type": "object", "additionalProperties": false})),
            Some(json!({"type": "object", "additionalProperties": true})),
            Some(json!({"type": "array"})),
            Some(json!({"type": "array", "items": false})),
            Some(json!({"type": "array", "items": true})),
            Some(json!({"type": "array", "items": {"type": "integer"}})),
            Some(json!({"type": "custom_unknown"})),
            Some(json!({"type": []})),
            Some(json!({"type": ["string", "null"]})),
            Some(json!({"type": ["integer", "boolean"]})),
            Some(json!({"type": ["number", "string"]})),
            Some(json!({"type": ["object", "array", "string"]})),
            Some(json!({"const": 5})),
            Some(json!({"const": "5"})),
            Some(json!({"const": true})),
            Some(json!({"const": null})),
            Some(json!({"enum": []})),
            Some(json!({"enum": [1, 2, 3]})),
            Some(json!({"enum": ["a", 1.5, null]})),
            Some(json!({"anyOf": [{"type": "string"}, {"type": "integer"}]})),
            Some(json!({"anyOf": [{"type": "string"}, {}]})),
            Some(json!({"anyOf": [false]})),
            Some(json!({"oneOf": [{"type": "boolean"}, {"type": "null"}]})),
            Some(json!({"allOf": [{"description": "d"}, {"type": "integer"}]})),
            Some(json!({"type": "custom", "anyOf": [{}]})),
            Some(json!({
                "properties": {
                    "count": {"type": "integer"},
                    "flag": {"type": "boolean"},
                    "label": {"type": "string"},
                    "any": {},
                    "nested": {
                        "type": "array",
                        "prefixItems": [{"type": "integer"}],
                        "items": {"properties": {"n": {"type": "number"}}}
                    }
                },
                "additionalProperties": {"type": "integer"}
            })),
        ];

        let raws = [
            "",
            " ",
            "null",
            "NULL",
            "Null",
            "0",
            "-0",
            "1",
            "-1",
            "42",
            "0003",
            " -42 ",
            "18446744073709551615",
            "-9223372036854775808",
            "999999999999999999999999999999",
            "1.5",
            "2.0",
            "-0.0",
            "1e3",
            "inf",
            "NaN",
            "true",
            "TRUE",
            "false",
            "False",
            " true ",
            "\"42\"",
            "\"true\"",
            "\"null\"",
            "\"hello\"",
            "plain text",
            "[1, 2, \"3\"]",
            r#"{"count":"42","flag":"TRUE","label":"123","any":"42","extra":"7","nested":["1",{"n":"2.5"}]}"#,
            r#""{\"count\":\"9\"}""#,
            "{bad json",
        ];

        for schema in &schemas {
            // Assert `parameter_types` (derived from `declared_schema_type_mask`) matches
            // the frozen legacy `legacy_parameter_types` oracle on every schema shape.
            let mut got_kinds = Vec::new();
            let got_unconstrained = parameter_types(schema.as_ref(), &mut got_kinds);
            let mut want_kinds = Vec::new();
            let want_unconstrained = legacy_parameter_types(schema.as_ref(), &mut want_kinds);
            assert_eq!(
                got_unconstrained, want_unconstrained,
                "unconstrained mismatch for schema={schema:?}"
            );
            for kind in [
                "null", "integer", "number", "boolean", "object", "array", "string",
            ] {
                assert_eq!(
                    got_kinds.contains(&kind),
                    want_kinds.contains(&kind),
                    "type-set mismatch for kind={kind} schema={schema:?}"
                );
            }

            for &raw in &raws {
                let s_ref = schema.as_ref();
                let got_scalar = scalar_parameter_value(raw, s_ref);
                let want_scalar = legacy_scalar_parameter_value(raw, s_ref);
                assert_eq!(
                    got_scalar, want_scalar,
                    "scalar_parameter_value mismatch for raw={raw:?} schema={schema:?}"
                );
                // Also assert JSON serialization equality (distinguishes 25000 vs 25000.0 and -0).
                assert_eq!(
                    got_scalar.to_string(),
                    want_scalar.to_string(),
                    "scalar JSON repr mismatch for raw={raw:?} schema={schema:?}"
                );

                let got = parameter_value(raw, s_ref).unwrap();
                let want = legacy_parameter_value(raw, s_ref);
                assert_eq!(
                    got, want,
                    "parameter_value mismatch for raw={raw:?} schema={schema:?}"
                );
                assert_eq!(
                    got.to_string(),
                    want.to_string(),
                    "parameter_value JSON repr mismatch for raw={raw:?} schema={schema:?}"
                );
            }
        }

        // 3. Explicit differential coverage for `coerce_nested`'s early-return fast paths
        //    (object without `properties`/`additionalProperties`, `additionalProperties: false`,
        //    array without `prefixItems`/`items`, `items: false`, plus nested containers).
        let early_return_schemas = [
            json!({"type": "object"}),
            json!({"type": "object", "additionalProperties": false}),
            json!({"type": "object", "additionalProperties": true}),
            json!({"type": "array"}),
            json!({"type": "array", "items": false}),
            json!({"type": "array", "items": true}),
            json!({"type": "array", "prefixItems": [false, {"type": "integer"}], "items": false}),
            json!({"type": "object", "properties": {"a": {"type": "object"}, "b": {"type": "array"}}}),
        ];
        let container_inputs = [
            json!({"a": "123", "b": ["1", "true", {"c": "42"}]}),
            json!(["1", "2", "true", {"k": "9"}]),
            json!({"a": {"inner": "42"}, "b": ["7", "false"]}),
        ];
        for schema in &early_return_schemas {
            for input in &container_inputs {
                let mut got = input.clone();
                let mut want = input.clone();
                coerce_nested(&mut got, schema, 0);
                legacy_coerce_nested(&mut want, schema, 0);
                assert_eq!(
                    got, want,
                    "coerce_nested mismatch for input={input:?} schema={schema:?}"
                );
                assert_eq!(got.to_string(), want.to_string());
            }
        }
    }

    /// Host-specific, non-gating CPU microbenchmark for ChatML scanning, streaming,
    /// tool parsing, and schema coercion. Numbers vary by CPU and are not gated by CI.
    #[test]
    #[ignore = "host-specific non-gating CPU A/B benchmark; run with --release --ignored --nocapture --test-threads=1"]
    fn bench_chatml_tool_parse_and_coercion_ab() {
        use std::time::Instant;

        fn fnv1a64(bytes: &[u8]) -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325_u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            h
        }

        let tools = vec![
            json!({
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "target file path"},
                            "content": {"type": "string", "description": "replacement file contents"},
                            "line": {"type": "integer", "description": "start line"},
                            "dry_run": {"type": "boolean", "description": "preview only"},
                            "timeout_ms": {"type": "number", "description": "timeout"},
                            "meta": {
                                "type": "object",
                                "properties": {
                                    "count": {"type": "integer"},
                                    "tag": {"type": "string"},
                                    "enabled": {"type": "boolean"}
                                }
                            }
                        }
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "search",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                            "limit": {"type": "integer"},
                            "case_sensitive": {"type": "boolean"},
                            "filters": {
                                "type": "array",
                                "items": {"type": "string"}
                            }
                        }
                    }
                }
            }),
        ];

        // Build a 16 KiB Rust/HTML code payload containing many `<` tokens (generics, comparisons, HTML).
        let mut code_body = String::with_capacity(16_800);
        for i in 0..220 {
            code_body.push_str(&format!(
                "fn step_{i}<T: Into<Vec<u8>>>(a: usize, b: usize) -> Option<String> {{ if a < b && b < 4096 {{ Some(\"<div class=\\\"x\\\">ok</div>\".into()) }} else {{ None }} }}\n"
            ));
        }

        // Scenario 1: scan_value_end on 16 KiB code-heavy payload.
        let scan_payload = format!("{code_body}</parameter></function>");
        let t0 = Instant::now();
        let mut crc_scan = 0_u64;
        for _ in 0..8_000 {
            match FunctionTags::<true>::scan_value_end(&scan_payload) {
                Ok(end) => crc_scan = crc_scan.wrapping_add(end as u64),
                Err(hold) => crc_scan ^= hold as u64,
            }
        }
        let scan_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // Scenario 2: streaming large code-edit tool call through ChatMlOutput in 64B chunks.
        let stream_call = format!(
            "Thinking through edit.\n</think>\n<tool_call>\n<function=edit_file>\n\
             <parameter=path>\nsrc/engine/worker.rs\n</parameter>\n\
             <parameter=line>\n128\n</parameter>\n\
             <parameter=dry_run>\nFALSE\n</parameter>\n\
             <parameter=timeout_ms>\n25000\n</parameter>\n\
             <parameter=content>\n{code_body}\n</parameter>\n\
             </function>\n</tool_call>"
        );
        let t1 = Instant::now();
        let mut crc_stream = 0_u64;
        for _ in 0..300 {
            let mut parser = ChatMlOutput::new(OutputConfig {
                structured: false,
                start: crate::output::tagged::OutputStart::Reasoning,
                tools: tools.clone(),
            });
            for chunk in stream_call.as_bytes().chunks(64) {
                let s = std::str::from_utf8(chunk).unwrap();
                for ev in parser.push(Input::Text(s)).unwrap() {
                    match ev {
                        crate::output::Event::ToolBegin { name, .. } => {
                            crc_stream = crc_stream.wrapping_add(fnv1a64(name.as_bytes()));
                        }
                        crate::output::Event::ToolArguments { text, .. } => {
                            crc_stream = crc_stream.wrapping_add(fnv1a64(text.as_bytes()));
                        }
                        _ => {}
                    }
                }
            }
            for ev in parser.finish(Termination::Eos).unwrap() {
                match ev {
                    crate::output::Event::ToolBegin { name, .. } => {
                        crc_stream = crc_stream.wrapping_add(fnv1a64(name.as_bytes()));
                    }
                    crate::output::Event::ToolArguments { text, .. } => {
                        crc_stream = crc_stream.wrapping_add(fnv1a64(text.as_bytes()));
                    }
                    _ => {}
                }
            }
        }
        let stream_ms = t1.elapsed().as_secs_f64() * 1000.0;

        // Scenario 3: parse_tool on multi-parameter coding-agent calls.
        let multi_body = concat!(
            "<function=edit_file>\n",
            "<parameter=path>\ncrates/ember-cli/src/serve/digest.rs\n</parameter>\n",
            "<parameter=line>\n291\n</parameter>\n",
            "<parameter=dry_run>\nTrue\n</parameter>\n",
            "<parameter=timeout_ms>\n15000\n</parameter>\n",
            "<parameter=meta>\n{\"count\":\"42\",\"tag\":\"fast\",\"enabled\":\"true\"}\n</parameter>\n",
            "<parameter=content>\nfn foo<T>(x: &[T]) -> usize { if x.len() < 10 { 1 } else { 2 } }\n</parameter>\n",
            "</function>"
        );
        let t2 = Instant::now();
        let mut crc_parse = 0_u64;
        for _ in 0..15_000 {
            let calls = FunctionTags::<true>::parse(multi_body, &tools).unwrap();
            for (name, args) in calls {
                crc_parse =
                    crc_parse.wrapping_add(fnv1a64(name.as_bytes()) ^ fnv1a64(args.as_bytes()));
            }
        }
        let parse_ms = t2.elapsed().as_secs_f64() * 1000.0;

        // Scenario 4: parameter_value across common coding-agent schemas (string/int/bool/num/union/nested).
        let s_str = json!({"type": "string", "description": "command text"});
        let s_int = json!({"type": "integer", "description": "line number"});
        let s_bool = json!({"type": "boolean", "description": "dry run flag"});
        let s_num = json!({"type": "number", "description": "yield timeout ms"});
        let s_union = json!({"anyOf": [{"type": "string"}, {"type": "integer"}]});
        let s_nested = json!({
            "type": "object",
            "properties": {
                "count": {"type": "integer"},
                "label": {"type": "string"},
                "active": {"type": "boolean"}
            }
        });
        let long_cmd = "cargo test --locked --offline --release -p flare-helios --lib output::chatml:: && echo done";
        let nested_json = r#"{"count":"17","label":"worker-0","active":"TRUE"}"#;
        let t3 = Instant::now();
        let mut crc_coerce = 0_u64;
        for _ in 0..40_000 {
            for (raw, schema) in [
                (long_cmd, Some(&s_str)),
                ("25000", Some(&s_int)),
                ("TRUE", Some(&s_bool)),
                ("15000", Some(&s_num)),
                ("lookup-key-alpha", Some(&s_union)),
                (nested_json, Some(&s_nested)),
                ("plain undeclared arg", None),
            ] {
                let v = parameter_value(raw, schema).unwrap();
                crc_coerce = crc_coerce.wrapping_add(fnv1a64(v.to_string().as_bytes()));
            }
        }
        let coerce_ms = t3.elapsed().as_secs_f64() * 1000.0;

        println!(
            "BENCH scan_value_end_16k={scan_ms:.3}ms crc={crc_scan:#018x} \
             stream_large_tool_call={stream_ms:.3}ms crc={crc_stream:#018x} \
             parse_multi_param={parse_ms:.3}ms crc={crc_parse:#018x} \
             parameter_value_coercion={coerce_ms:.3}ms crc={crc_coerce:#018x}"
        );
    }
}
