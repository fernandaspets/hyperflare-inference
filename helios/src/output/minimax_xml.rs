/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Namespace-delimited invocations with recursively typed XML arguments.

use crate::Result;
use serde_json::{Map, Value};
use std::{borrow::Cow, collections::HashSet};

const NAMESPACE: &str = "]<]minimax[>[";
const ELEMENT: &str = "]<]minimax[>[<";
const INVOKE: &str = "]<]minimax[>[<invoke name=";
const INVOKE_END: &str = "]<]minimax[>[</invoke>";

#[inline]
fn find_byte(bytes: &[u8], needle: u8) -> Option<usize> {
    let mask = u64::from_ne_bytes([needle; 8]);
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let word = u64::from_ne_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        let x = word ^ mask;
        let has_zero = x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080;
        if has_zero != 0 {
            let lane = if cfg!(target_endian = "little") {
                (has_zero.trailing_zeros() >> 3) as usize
            } else {
                (has_zero.leading_zeros() >> 3) as usize
            };
            return Some(i + lane);
        }
        i += 8;
    }
    while i < bytes.len() {
        if bytes[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn find_json_escape_byte(bytes: &[u8]) -> Option<usize> {
    let m_quote = u64::from_ne_bytes([b'"'; 8]);
    let m_slash = u64::from_ne_bytes([b'\\'; 8]);
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let word = u64::from_ne_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        let xq = word ^ m_quote;
        let xs = word ^ m_slash;
        let hq = xq.wrapping_sub(0x0101_0101_0101_0101) & !xq;
        let hs = xs.wrapping_sub(0x0101_0101_0101_0101) & !xs;
        let hctrl = !((word | 0x8080_8080_8080_8080).wrapping_sub(0x2020_2020_2020_2020)) & !word;
        let hits = (hq | hs | hctrl) & 0x8080_8080_8080_8080;
        if hits != 0 {
            let lane = if cfg!(target_endian = "little") {
                (hits.trailing_zeros() >> 3) as usize
            } else {
                (hits.leading_zeros() >> 3) as usize
            };
            return Some(i + lane);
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

#[inline]
fn push_json_quoted(out: &mut String, text: &str) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.reserve(text.len() + 2 + (text.len() >> 5));
    out.push('"');
    let bytes = text.as_bytes();
    let mut start = 0usize;
    while let Some(rel) = find_json_escape_byte(&bytes[start..]) {
        let idx = start + rel;
        if idx > start {
            out.push_str(&text[start..idx]);
        }
        match bytes[idx] {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            0x08 => out.push_str("\\b"),
            0x0c => out.push_str("\\f"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            b => {
                let esc = [
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX[(b >> 4) as usize],
                    HEX[(b & 0x0f) as usize],
                ];
                out.push_str(std::str::from_utf8(&esc).unwrap());
            }
        }
        start = idx + 1;
    }
    if start < text.len() {
        out.push_str(&text[start..]);
    }
    out.push('"');
}

#[inline]
fn push_value_compact(out: &mut String, value: &Value) {
    let mut buf = std::mem::take(out).into_bytes();
    let _ = serde_json::to_writer(&mut buf, value);
    *out = String::from_utf8(buf).expect("serde_json writes valid UTF-8");
}

#[inline]
fn trim_start_fast(s: &str) -> &str {
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        match b[i] {
            b' ' | b'\t' | b'\n' | b'\r' => i += 1,
            c if c < 0x80 => return &s[i..],
            _ => return s[i..].trim_start(),
        }
    }
    ""
}

#[inline]
fn trim_fast(s: &str) -> &str {
    let s = trim_start_fast(s);
    let b = s.as_bytes();
    let mut end = b.len();
    while end > 0 {
        match b[end - 1] {
            b' ' | b'\t' | b'\n' | b'\r' => end -= 1,
            c if c < 0x80 => return &s[..end],
            _ => return s[..end].trim_end(),
        }
    }
    ""
}

#[inline]
fn strip_close_tag<'a>(rest: &'a str, name: &str) -> Option<&'a str> {
    rest.strip_prefix(NAMESPACE)?
        .strip_prefix("</")?
        .strip_prefix(name)?
        .strip_prefix('>')
}

enum Element<'a> {
    Text(Cow<'a, str>),
    Children(Vec<(Cow<'a, str>, Element<'a>)>),
}

fn element<'a>(text: &'a str, depth: usize) -> Option<(Cow<'a, str>, Element<'a>, &'a str)> {
    if depth > 128 {
        return None;
    }
    let after_prefix = text.strip_prefix(ELEMENT)?;
    let gt = find_byte(after_prefix.as_bytes(), b'>')?;
    let name = &after_prefix[..gt];
    let mut rest = &after_prefix[gt + 1..];
    if trim_fast(name).is_empty() || name.starts_with('/') {
        return None;
    }
    let mut children: Vec<(Cow<'a, str>, Element<'a>)> = Vec::new();
    let mut first_chunk: Option<&'a str> = None;
    let mut body_owned: Option<String> = None;
    loop {
        let at = rest.find(NAMESPACE)?;
        let chunk = &rest[..at];
        if !chunk.is_empty() {
            if let Some(buf) = body_owned.as_mut() {
                buf.push_str(chunk);
            } else if let Some(prev) = first_chunk {
                let mut buf = String::with_capacity(prev.len() + chunk.len());
                buf.push_str(prev);
                buf.push_str(chunk);
                body_owned = Some(buf);
            } else {
                first_chunk = Some(chunk);
            }
        }
        rest = &rest[at..];
        if let Some(tail) = strip_close_tag(rest, name) {
            rest = tail;
            break;
        }
        let (child_name, child, tail) = element(rest, depth + 1)?;
        children.push((child_name, child));
        rest = tail;
    }
    let body: Cow<'a, str> = match body_owned {
        Some(owned) => Cow::Owned(owned),
        None => Cow::Borrowed(first_chunk.unwrap_or("")),
    };
    let value = if children.is_empty() {
        Element::Text(body)
    } else {
        if !trim_fast(&body).is_empty() {
            let mut key = Cow::Borrowed("$text");
            while children
                .iter()
                .any(|(child_name, _)| child_name.as_ref() == key.as_ref())
            {
                let mut owned = String::with_capacity(key.len() + 1);
                owned.push('$');
                owned.push_str(&key);
                key = Cow::Owned(owned);
            }
            children.push((key, Element::Text(body)));
        }
        Element::Children(children)
    };
    Some((Cow::Borrowed(name), value, rest))
}

fn container(schema: &Value) -> Option<(&str, &Value)> {
    for kind in ["array", "object"] {
        if schema.get("type").and_then(Value::as_str) == Some(kind)
            || schema
                .get("type")
                .and_then(Value::as_array)
                .is_some_and(|types| types.iter().any(|v| v.as_str() == Some(kind)))
        {
            return Some((kind, schema));
        }
    }
    if schema.get("type").is_none() {
        if schema.get("items").is_some() {
            return Some(("array", schema));
        }
        if schema.get("properties").is_some() || schema.get("additionalProperties").is_some() {
            return Some(("object", schema));
        }
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(choices) = schema.get(key).and_then(Value::as_array) {
            for choice in choices {
                if let Some(found) = container(choice) {
                    return Some(found);
                }
            }
        }
    }
    None
}

/// Zero-allocation equivalent of `chatml::parameter_types` answering whether `schema` is
/// unconstrained or permits `"string"`, matching `chatml::declared_schema_types` identically.
fn schema_allows_string_or_unconstrained(schema: Option<&Value>) -> bool {
    fn walk(schema: &Value, depth: usize, has_any: &mut bool, allows_string: &mut bool) -> bool {
        if depth >= 128 {
            return true;
        }
        if let Some(allowed) = schema.as_bool() {
            return allowed;
        }
        let Some(obj) = schema.as_object() else {
            return false;
        };
        let mut local_explicit = false;
        match obj.get("type") {
            Some(Value::String(kind)) => {
                local_explicit = true;
                *has_any = true;
                if kind == "string" {
                    *allows_string = true;
                }
            }
            Some(Value::Array(types)) => {
                for t in types.iter().filter_map(Value::as_str) {
                    local_explicit = true;
                    *has_any = true;
                    if t == "string" {
                        *allows_string = true;
                    }
                }
            }
            _ => {}
        }
        if let Some(constant) = obj.get("const") {
            local_explicit = true;
            *has_any = true;
            if constant.is_string() {
                *allows_string = true;
            }
        }
        if let Some(values) = obj.get("enum").and_then(Value::as_array) {
            for v in values {
                local_explicit = true;
                *has_any = true;
                if v.is_string() {
                    *allows_string = true;
                }
            }
        }
        if !local_explicit {
            if obj.contains_key("properties")
                || obj.contains_key("additionalProperties")
                || obj.contains_key("items")
                || obj.contains_key("prefixItems")
            {
                local_explicit = true;
                *has_any = true;
            }
        }
        let mut child_any = local_explicit;
        let mut union_unconstrained = false;
        for key in ["anyOf", "oneOf"] {
            if let Some(branches) = obj.get(key).and_then(Value::as_array) {
                for branch in branches {
                    if walk(branch, depth + 1, &mut child_any, allows_string) {
                        union_unconstrained = true;
                    }
                }
            }
        }
        if let Some(branches) = obj.get("allOf").and_then(Value::as_array) {
            for branch in branches {
                let _ = walk(branch, depth + 1, &mut child_any, allows_string);
            }
        }
        if child_any {
            *has_any = true;
        }
        (!local_explicit && union_unconstrained) || !child_any
    }

    let Some(schema) = schema else {
        return true;
    };
    let mut has_any = false;
    let mut allows_string = false;
    let unconstrained = walk(schema, 0, &mut has_any, &mut allows_string);
    unconstrained || allows_string
}

/// Fast check for a simple single-type schema object (no `const`/`enum`/`anyOf`/`oneOf`/`allOf`).
#[inline]
fn simple_schema_type(schema: Option<&Value>) -> Option<&str> {
    let obj = schema?.as_object()?;
    let ty = obj.get("type")?.as_str()?;
    if obj.contains_key("const")
        || obj.contains_key("enum")
        || obj.contains_key("anyOf")
        || obj.contains_key("oneOf")
        || obj.contains_key("allOf")
    {
        return None;
    }
    Some(ty)
}

#[inline]
fn emit_scalar_text(text: &str, schema: Option<&Value>, out: &mut String) {
    if schema.is_none() || simple_schema_type(schema) == Some("string") {
        push_json_quoted(out, text);
        return;
    }
    if let Some(ty) = simple_schema_type(schema) {
        match ty {
            "integer" => {
                let t = trim_fast(text);
                if let Ok(n) = t.parse::<i64>() {
                    let mut buf = std::mem::take(out).into_bytes();
                    let _ = serde_json::to_writer(&mut buf, &n);
                    *out = String::from_utf8(buf).expect("valid UTF-8");
                    return;
                }
                if let Ok(n) = t.parse::<u64>() {
                    let mut buf = std::mem::take(out).into_bytes();
                    let _ = serde_json::to_writer(&mut buf, &n);
                    *out = String::from_utf8(buf).expect("valid UTF-8");
                    return;
                }
            }
            "boolean" => {
                let t = trim_fast(text);
                if t.eq_ignore_ascii_case("true") || t == "1" {
                    out.push_str("true");
                    return;
                }
                if t.eq_ignore_ascii_case("false") || t == "0" {
                    out.push_str("false");
                    return;
                }
            }
            "null" => {
                if text.eq_ignore_ascii_case("null") {
                    out.push_str("null");
                    return;
                }
            }
            _ => {}
        }
    }
    let val = super::chatml::scalar_parameter_value(text, schema);
    push_value_compact(out, &val);
}

fn convert(value: Element<'_>, schema: Option<&Value>) -> Value {
    let schema = schema.filter(|s| s.is_object() || s.as_bool() == Some(true));
    let shape = schema.and_then(container);
    match value {
        Element::Text(text) => {
            if trim_fast(&text).is_empty()
                && shape.is_some()
                && !schema_allows_string_or_unconstrained(schema)
            {
                match shape {
                    Some(("array", _)) => return Value::Array(Vec::new()),
                    Some(("object", _)) => return Value::Object(Map::new()),
                    _ => {}
                }
            }
            if schema.is_none() || simple_schema_type(schema) == Some("string") {
                return Value::String(text.into_owned());
            }
            super::chatml::scalar_parameter_value(&text, schema)
        }
        Element::Children(children) => match shape {
            Some(("array", schema)) => Value::Array(
                children
                    .into_iter()
                    .map(|(_, value)| convert(value, schema.get("items")))
                    .collect(),
            ),
            _ => object(children, shape.map(|(_, schema)| schema)),
        },
    }
}

fn object(elements: Vec<(Cow<'_, str>, Element<'_>)>, schema: Option<&Value>) -> Value {
    let mut fields = Map::with_capacity(elements.len());
    let mut repeated: Option<HashSet<String>> = None;
    let properties = schema
        .and_then(|s| s.get("properties"))
        .and_then(Value::as_object);
    let additional = schema.and_then(|s| s.get("additionalProperties"));
    for (name, element) in elements {
        let property = properties.and_then(|p| p.get(name.as_ref())).or(additional);
        let value = convert(element, property);
        if let Some(previous) = fields.get_mut(name.as_ref()) {
            let set = repeated.get_or_insert_with(HashSet::new);
            if set.insert(name.into_owned()) {
                *previous = Value::Array(vec![std::mem::take(previous), value]);
            } else {
                previous.as_array_mut().unwrap().push(value);
            }
        } else {
            fields.insert(name.into_owned(), value);
        }
    }
    Value::Object(fields)
}

#[inline]
fn has_duplicate_keys(elements: &[(Cow<'_, str>, Element<'_>)]) -> bool {
    if elements.len() <= 1 {
        return false;
    }
    if elements.len() <= 16 {
        for i in 1..elements.len() {
            let k = elements[i].0.as_ref();
            if elements[..i].iter().any(|(prev, _)| prev.as_ref() == k) {
                return true;
            }
        }
        return false;
    }
    let mut seen = HashSet::with_capacity(elements.len());
    for (name, _) in elements {
        if !seen.insert(name.as_ref()) {
            return true;
        }
    }
    false
}

fn emit_element(value: Element<'_>, schema: Option<&Value>, out: &mut String) {
    let schema = schema.filter(|s| s.is_object() || s.as_bool() == Some(true));
    let shape = schema.and_then(container);
    match value {
        Element::Text(text) => {
            if trim_fast(&text).is_empty()
                && shape.is_some()
                && !schema_allows_string_or_unconstrained(schema)
            {
                match shape {
                    Some(("array", _)) => {
                        out.push_str("[]");
                        return;
                    }
                    Some(("object", _)) => {
                        out.push_str("{}");
                        return;
                    }
                    _ => {}
                }
            }
            emit_scalar_text(&text, schema, out);
        }
        Element::Children(children) => match shape {
            Some(("array", arr_schema)) => {
                let item_schema = arr_schema.get("items");
                out.push('[');
                for (idx, (_, child)) in children.into_iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    emit_element(child, item_schema, out);
                }
                out.push(']');
            }
            _ => emit_object(children, shape.map(|(_, s)| s), out),
        },
    }
}

fn emit_object(
    elements: Vec<(Cow<'_, str>, Element<'_>)>,
    schema: Option<&Value>,
    out: &mut String,
) {
    if has_duplicate_keys(&elements) {
        let dom = object(elements, schema);
        push_value_compact(out, &dom);
        return;
    }
    let properties = schema
        .and_then(|s| s.get("properties"))
        .and_then(Value::as_object);
    let additional = schema.and_then(|s| s.get("additionalProperties"));
    out.push('{');
    for (idx, (name, child)) in elements.into_iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_json_quoted(out, &name);
        out.push(':');
        let property = properties.and_then(|p| p.get(name.as_ref())).or(additional);
        emit_element(child, property, out);
    }
    out.push('}');
}

pub struct MiniMaxXml;
impl MiniMaxXml {
    fn parse_body(
        body: &str,
        tools: &[Value],
        allow_unclosed_invoke: bool,
    ) -> Result<Vec<(String, String)>> {
        let mut rest = trim_fast(body);
        let mut calls = Vec::new();
        while !rest.is_empty() {
            let invoke = rest
                .strip_prefix(INVOKE)
                .ok_or("XML tool call requires an invoke tag")?;
            let gt = find_byte(invoke.as_bytes(), b'>').ok_or("unterminated XML function name")?;
            let name = trim_fast(&invoke[..gt]).trim_matches(['\'', '"']);
            let tail = &invoke[gt + 1..];
            if name.is_empty() {
                return Err("tool function name is empty".into());
            }
            let function = tools
                .iter()
                .filter_map(|tool| tool.get("function"))
                .find(|function| function.get("name").and_then(Value::as_str) == Some(name));
            let strict =
                function.is_some_and(|f| f.get("strict").and_then(Value::as_bool) == Some(true));
            let schema = function.and_then(|tool| tool.get("parameters"));
            let (mut parameters, next, closed) = match tail.find(INVOKE_END) {
                Some(at) => (&tail[..at], &tail[at + INVOKE_END.len()..], true),
                None if allow_unclosed_invoke && !strict => (tail, "", false),
                None => return Err("unterminated XML invocation".into()),
            };
            let param_len_hint = parameters.len();
            let mut values = Vec::new();
            while let Some((child_name, value, next_tail)) = element(trim_start_fast(parameters), 1)
            {
                values.push((child_name, value));
                parameters = next_tail;
            }
            if !closed && (values.is_empty() || !trim_fast(parameters).is_empty()) {
                return Err("unterminated XML invocation".into());
            }
            let mut json_args =
                String::with_capacity(param_len_hint.min(64 * 1024).saturating_add(16));
            emit_object(values, schema, &mut json_args);
            calls.push((name.to_owned(), json_args));
            rest = trim_start_fast(next);
        }
        if allow_unclosed_invoke && calls.is_empty() {
            return Err("XML tool call requires an invoke tag".into());
        }
        Ok(calls)
    }
}
impl super::tagged::ToolDialect for MiniMaxXml {
    const NAME: &'static str = "namespace XML";
    const TRIM_NEWLINES: bool = false;
    const OPEN: &'static str = "]<]minimax[>[<tool_call>";
    const CLOSE: &'static str = "]<]minimax[>[</tool_call>";
    const FUNCTION: Option<(&'static str, &'static str)> = Some((INVOKE, INVOKE_END));

    fn parse(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        Self::parse_body(body, tools, false)
    }
    fn parse_candidate(body: &str, tools: &[Value]) -> Result<super::tagged::Candidate> {
        Self::parse_body(body, tools, true).map(super::tagged::Candidate::Complete)
    }
    fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        Self::parse_body(body, tools, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::tagged::ToolDialect;
    use serde_json::json;

    fn parse(parameters: &str, schema: Value) -> Value {
        let body = format!("{INVOKE}'lookup'>{parameters}{INVOKE_END}");
        let tools = [json!({"function":{"name":"lookup","parameters":schema}})];
        serde_json::from_str(&MiniMaxXml::parse(&body, &tools).unwrap()[0].1).unwrap()
    }

    #[test]
    fn nested_arrays_objects_empty_containers_and_repeated_fields() {
        let args = parse(
            &format!(
                "{ELEMENT}items>{ELEMENT}item>{ELEMENT}n>007{NAMESPACE}</n>{NAMESPACE}</item>{NAMESPACE}</items>\
             {ELEMENT}empty>{NAMESPACE}</empty>{ELEMENT}tag>one{NAMESPACE}</tag>\
             {ELEMENT}tag>two{NAMESPACE}</tag>{ELEMENT}tag>three{NAMESPACE}</tag>"
            ),
            json!({"properties":{
                "items":{"type":"array","items":{"type":"object","properties":{"n":{"type":"integer"}}}},
                "empty":{"anyOf":[{"type":"array"},{"type":"null"}]}
            }}),
        );
        assert_eq!(
            args,
            json!({"items":[{"n":7}],"empty":[],"tag":["one","two","three"]})
        );
    }

    #[test]
    fn mixed_text_keeps_literal_markup_and_does_not_overwrite_children() {
        let args = parse(
            &format!(
                "{ELEMENT}data>before<b>literal</b>{ELEMENT}$text>child{NAMESPACE}</$text>after{NAMESPACE}</data>"
            ),
            json!({}),
        );
        assert_eq!(
            args,
            json!({"data":{"$text":"child","$$text":"before<b>literal</b>after"}})
        );
    }

    #[test]
    fn incomplete_parameter_retains_completed_arguments_without_partial_emission() {
        let args = parse(
            &format!("{ELEMENT}a>1{NAMESPACE}</a>{ELEMENT}b>broken"),
            json!({}),
        );
        assert_eq!(args, json!({"a":"1"}));
        let nested = format!(
            "{}{}",
            format!("{ELEMENT}x>").repeat(129),
            format!("{NAMESPACE}</x>").repeat(129)
        );
        assert!(element(&nested, 1).is_none());
    }

    #[test]
    fn function_name_quotes_undeclared_and_empty_calls() {
        for name in ["lookup", "'lookup'", "\"lookup\""] {
            let body = format!("{INVOKE}{name}>{INVOKE_END}");
            assert_eq!(
                MiniMaxXml::parse(&body, &[json!({"function":{"name":"lookup"}})]).unwrap(),
                vec![("lookup".into(), "{}".into())]
            );
            assert_eq!(
                MiniMaxXml::parse(&body, &[]).unwrap(),
                vec![("lookup".into(), "{}".into())]
            );
        }
        let body = format!("{INVOKE}search>{ELEMENT}n>3{NAMESPACE}</n>{INVOKE_END}");
        let tools = [
            json!({"function":{"name":"lookup","parameters":{"properties":{"n":{"type":"integer"}}}}}),
        ];
        assert_eq!(
            MiniMaxXml::parse(&body, &tools).unwrap(),
            vec![("search".into(), "{\"n\":\"3\"}".into())]
        );
        for name in ["", "''", "\"\""] {
            let body = format!("{INVOKE}{name}>{INVOKE_END}");
            assert!(MiniMaxXml::parse(&body, &tools).is_err());
        }
    }

    #[test]
    fn unclosed_minimax_invocations_recover_complete_elements_at_eos_or_tool_close() {
        use crate::output::{
            Input, ModelOutput, Termination,
            tagged::{OutputConfig, OutputStart, TaggedOutput},
        };
        use crate::server::output::Accumulator;

        let tools = vec![json!({"function":{"name":"lookup","parameters":{"properties":{
            "n":{"type":"integer"},
            "items":{"type":"array","items":{"type":"string"}}
        }}}})];
        let open = MiniMaxXml::OPEN;
        let close = MiniMaxXml::CLOSE;
        for (text, content, expected_calls) in [
            (
                format!("{open}\n{INVOKE}'lookup'>{ELEMENT}n>3{NAMESPACE}</n>\n"),
                None,
                vec![("lookup", json!({"n":3}))],
            ),
            (
                format!("{open}{INVOKE}'lookup'>{ELEMENT}items>{ELEMENT}item>café{NAMESPACE}</item>{NAMESPACE}</items>"),
                None,
                vec![("lookup", json!({"items":["café"]}))],
            ),
            (
                format!("{open}{INVOKE}'lookup'>{ELEMENT}n>3{NAMESPACE}</n>{close}Done."),
                Some("Done."),
                vec![("lookup", json!({"n":3}))],
            ),
            (
                format!("{open}{INVOKE}'lookup'>{ELEMENT}n>1{NAMESPACE}</n>{INVOKE_END}\n{INVOKE}'search'>{ELEMENT}q>7{NAMESPACE}</q>"),
                None,
                vec![("lookup", json!({"n":1})), ("search", json!({"q":"7"}))],
            ),
        ] {
            for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
                let mut parser = TaggedOutput::<MiniMaxXml>::new(OutputConfig {
                    structured: false,
                    start: OutputStart::Content,
                    tools: tools.clone(),
                });
                let mut output = Accumulator::new("minimax-eos".into());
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
        for invalid in [
            open.to_owned(),
            format!("{open}{close}"),
            format!("{open}{INVOKE}'lookup'>"),
            format!("{open}{INVOKE}'lookup'>{close}"),
            format!("{open}{INVOKE}'lookup'>{ELEMENT}n>3"),
            format!("{open}{INVOKE}'lookup'>{ELEMENT}n>3{NAMESPACE}</n>{ELEMENT}b>broken"),
            format!("{open}{INVOKE}'lookup'>{ELEMENT}n>3{NAMESPACE}</n>{NAMESPACE}</inv"),
            format!("{open}{INVOKE}'lookup'>{ELEMENT}n>1{NAMESPACE}</n>{INVOKE}'search'>{ELEMENT}q>2{NAMESPACE}</q>"),
        ] {
            let mut parser = TaggedOutput::<MiniMaxXml>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            });
            let pushed = parser.push(Input::Text(&invalid));
            assert!(
                pushed.is_err() || parser.finish(Termination::Eos).is_err(),
                "{invalid:?}"
            );
        }
        // Strict tool requires explicit `</invoke>`.
        let mut strict_parser = TaggedOutput::<MiniMaxXml>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: vec![json!({"function":{"name":"lookup","strict":true,"parameters":{
                "type":"object","additionalProperties":false,"required":["n"],
                "properties":{"n":{"type":"integer"}}
            }}})],
        });
        strict_parser
            .push(Input::Text(&format!(
                "{open}{INVOKE}'lookup'>{ELEMENT}n>3{NAMESPACE}</n>"
            )))
            .unwrap();
        assert!(strict_parser.finish(Termination::Eos).is_err());

        // Non-EOS termination causes always omit unclosed calls.
        for cause in [
            Termination::OutputLimit,
            Termination::UserStop,
            Termination::Cancelled,
            Termination::ExecutionError,
        ] {
            let mut parser = TaggedOutput::<MiniMaxXml>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            });
            parser
                .push(Input::Text(&format!(
                    "{open}{INVOKE}'lookup'>{ELEMENT}n>3{NAMESPACE}</n>"
                )))
                .unwrap();
            assert!(parser.finish(cause).unwrap().is_empty(), "{cause:?}");
        }
    }

    #[test]
    fn unconstrained_and_typeless_container_schemas_preserve_json_values() {
        let args = parse(
            &format!(
                "{ELEMENT}value>[\"user_input\"]{NAMESPACE}</value>\
                 {ELEMENT}plain>hello{NAMESPACE}</plain>\
                 {ELEMENT}empty_list>{NAMESPACE}</empty_list>"
            ),
            json!({
                "properties": {
                    "value": {},
                    "plain": {},
                    "empty_list": {"items": {"type": "integer"}}
                }
            }),
        );
        assert_eq!(
            args,
            json!({"value": ["user_input"], "plain": "hello", "empty_list": []})
        );
    }

    #[test]
    fn plain_closing_tool_tag_in_element_text_parses_without_matching_namespaced_closer() {
        use crate::output::{
            Input, ModelOutput, Termination,
            tagged::{OutputConfig, OutputStart, TaggedOutput},
        };
        use crate::server::output::Accumulator;

        let open = MiniMaxXml::OPEN;
        let close = MiniMaxXml::CLOSE;
        let text = format!(
            "{open}{INVOKE}'lookup'>{ELEMENT}q>grep </tool_call> pattern{NAMESPACE}</q>{INVOKE_END}{close}"
        );
        let tools = vec![json!({"function":{"name":"lookup","parameters":{"properties":{
            "q":{"type":"string"}
        }}}})];
        for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
            let mut parser = TaggedOutput::<MiniMaxXml>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            });
            let mut output = Accumulator::new("minimax-plain-close".into());
            for part in [&text[..split], &text[split..]] {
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
            assert_eq!(args, json!({"q": "grep </tool_call> pattern"}), "split {split}");
        }
    }

    enum LegacyElement {
        Text(String),
        Children(Vec<(String, LegacyElement)>),
    }

    fn legacy_element(text: &str, depth: usize) -> Option<(String, LegacyElement, &str)> {
        if depth > 128 {
            return None;
        }
        let (name, mut rest) = text.strip_prefix(ELEMENT)?.split_once('>')?;
        if name.trim().is_empty() || name.starts_with('/') {
            return None;
        }
        let close = format!("{NAMESPACE}</{name}>");
        let mut children = Vec::new();
        let mut body = String::new();
        loop {
            let at = rest.find(NAMESPACE)?;
            body.push_str(&rest[..at]);
            rest = &rest[at..];
            if let Some(tail) = rest.strip_prefix(&close) {
                rest = tail;
                break;
            }
            let (child_name, child, tail) = legacy_element(rest, depth + 1)?;
            children.push((child_name, child));
            rest = tail;
        }
        let value = if children.is_empty() {
            LegacyElement::Text(body)
        } else {
            if !body.trim().is_empty() {
                let mut key = "$text".to_owned();
                while children.iter().any(|(name, _)| name == &key) {
                    key.insert(0, '$');
                }
                children.push((key, LegacyElement::Text(body)));
            }
            LegacyElement::Children(children)
        };
        Some((name.to_owned(), value, rest))
    }

    fn legacy_convert(value: LegacyElement, schema: Option<&Value>) -> Value {
        let schema = schema.filter(|s| s.is_object() || s.as_bool() == Some(true));
        let shape = schema.and_then(container);
        match value {
            LegacyElement::Text(text) => {
                let mut types = Vec::new();
                let unconstrained = super::super::chatml::parameter_types(schema, &mut types);
                if text.trim().is_empty() && !unconstrained && !types.contains(&"string") {
                    match shape {
                        Some(("array", _)) => return Value::Array(Vec::new()),
                        Some(("object", _)) => return Value::Object(Map::new()),
                        _ => {}
                    }
                }
                super::super::chatml::scalar_parameter_value(&text, schema)
            }
            LegacyElement::Children(children) => match shape {
                Some(("array", schema)) => Value::Array(
                    children
                        .into_iter()
                        .map(|(_, value)| legacy_convert(value, schema.get("items")))
                        .collect(),
                ),
                _ => legacy_object(children, shape.map(|(_, schema)| schema)),
            },
        }
    }

    fn legacy_object(elements: Vec<(String, LegacyElement)>, schema: Option<&Value>) -> Value {
        let mut fields = Map::new();
        let mut repeated = HashSet::new();
        for (name, element) in elements {
            let property = schema.and_then(|s| {
                s.get("properties")
                    .and_then(|p| p.get(&name))
                    .or_else(|| s.get("additionalProperties"))
            });
            let value = legacy_convert(element, property);
            if let Some(previous) = fields.get_mut(&name) {
                if repeated.insert(name.clone()) {
                    *previous = Value::Array(vec![std::mem::take(previous), value]);
                } else {
                    previous.as_array_mut().unwrap().push(value);
                }
            } else {
                fields.insert(name, value);
            }
        }
        Value::Object(fields)
    }

    fn legacy_parse_body(
        body: &str,
        tools: &[Value],
        allow_unclosed_invoke: bool,
    ) -> Result<Vec<(String, String)>> {
        let mut rest = body.trim();
        let mut calls = Vec::new();
        while !rest.is_empty() {
            let invoke = rest
                .strip_prefix(INVOKE)
                .ok_or("XML tool call requires an invoke tag")?;
            let (name, tail) = invoke
                .split_once('>')
                .ok_or("unterminated XML function name")?;
            let name = name.trim().trim_matches(['\'', '"']);
            if name.is_empty() {
                return Err("tool function name is empty".into());
            }
            let function = tools
                .iter()
                .filter_map(|tool| tool.get("function"))
                .find(|function| function.get("name").and_then(Value::as_str) == Some(name));
            let strict = function.is_some_and(|f| f["strict"].as_bool() == Some(true));
            let schema = function.and_then(|tool| tool.get("parameters"));
            let (mut parameters, next, closed) = match tail.split_once(INVOKE_END) {
                Some((parameters, next)) => (parameters, next, true),
                None if allow_unclosed_invoke && !strict => (tail, "", false),
                None => return Err("unterminated XML invocation".into()),
            };
            let mut values = Vec::new();
            while let Some((name, value, tail)) = legacy_element(parameters.trim_start(), 1) {
                values.push((name, value));
                parameters = tail;
            }
            if !closed && (values.is_empty() || !parameters.trim().is_empty()) {
                return Err("unterminated XML invocation".into());
            }
            calls.push((name.to_owned(), legacy_object(values, schema).to_string()));
            rest = next.trim_start();
        }
        if allow_unclosed_invoke && calls.is_empty() {
            return Err("XML tool call requires an invoke tag".into());
        }
        Ok(calls)
    }

    #[test]
    fn streaming_minimax_xml_matches_legacy_dom_oracle_bit_for_bit() {
        // Cross-check schema_allows_string_or_unconstrained against chatml::parameter_types.
        let schema_cases = [
            None,
            Some(json!({})),
            Some(json!(true)),
            Some(json!(false)),
            Some(json!({"type": "string"})),
            Some(json!({"type": "integer"})),
            Some(json!({"type": ["integer", "string"]})),
            Some(json!({"type": ["integer", "null"]})),
            Some(json!({"properties": {"a": {"type": "string"}}})),
            Some(json!({"items": {"type": "integer"}})),
            Some(json!({"const": "x"})),
            Some(json!({"const": 7})),
            Some(json!({"enum": [1, 2]})),
            Some(json!({"enum": [1, "two"]})),
            Some(json!({"anyOf": [{"type": "array"}, {"type": "string"}]})),
            Some(json!({"anyOf": [{"type": "array"}, {}]})),
            Some(json!({"oneOf": [{"type": "object"}, {"type": "integer"}]})),
            Some(
                json!({"allOf": [{"type": "object"}, {"properties": {"x": {"type": "integer"}}}]}),
            ),
        ];
        for s in &schema_cases {
            let mut kinds = Vec::new();
            let unconstrained = super::super::chatml::parameter_types(s.as_ref(), &mut kinds);
            let expected = unconstrained || kinds.contains(&"string");
            assert_eq!(
                schema_allows_string_or_unconstrained(s.as_ref()),
                expected,
                "schema check mismatch for {s:?}"
            );
        }

        let tools = vec![
            json!({"function": {"name": "search", "parameters": {"type": "object", "properties": {
                "q": {"type": "string"},
                "limit": {"type": "integer"},
                "active": {"type": "boolean"},
                "nil": {"type": "null"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "nums": {"type": "array", "items": {"type": "integer"}},
                "cfg": {"type": "object", "properties": {"k": {"type": "string"}, "v": {"type": "integer"}}},
                "empty_arr": {"type": "array"},
                "empty_obj": {"type": "object"},
                "any_val": {}
            }}}}),
            json!({"function": {"name": "strict_op", "strict": true, "parameters": {"type": "object"}}}),
        ];

        let mut wide_xml = format!("{INVOKE}'search'>");
        for i in 0..20 {
            wide_xml.push_str(&format!(
                "{ELEMENT}f{i}>val_{i}_\"x\"\ncafé{NAMESPACE}</f{i}>"
            ));
        }
        wide_xml.push_str(INVOKE_END);

        let cases = vec![
            format!(
                "{INVOKE}'search'>{ELEMENT}q>hello \"world\"\n\t\\café{NAMESPACE}</q>{ELEMENT}limit>42{NAMESPACE}</limit>{ELEMENT}active>TRUE{NAMESPACE}</active>{ELEMENT}nil>NULL{NAMESPACE}</nil>{ELEMENT}empty_arr>  {NAMESPACE}</empty_arr>{ELEMENT}empty_obj>\n{NAMESPACE}</empty_obj>{INVOKE_END}"
            ),
            format!(
                "{INVOKE}'search'>{ELEMENT}limit>-0{NAMESPACE}</limit>{ELEMENT}active>0{NAMESPACE}</active>{ELEMENT}any_val>123{NAMESPACE}</any_val>{ELEMENT}undeclared>456{NAMESPACE}</undeclared>{INVOKE_END}"
            ),
            format!(
                "{INVOKE}'search'>{ELEMENT}tags>{ELEMENT}i>a{NAMESPACE}</i>{ELEMENT}i>b{NAMESPACE}</i>{NAMESPACE}</tags>{ELEMENT}nums>{ELEMENT}n>1{NAMESPACE}</n>{ELEMENT}n>2{NAMESPACE}</n>{NAMESPACE}</nums>{INVOKE_END}"
            ),
            format!(
                "{INVOKE}'search'>{ELEMENT}rep>first{NAMESPACE}</rep>{ELEMENT}rep>second{NAMESPACE}</rep>{ELEMENT}rep>third{NAMESPACE}</rep>{INVOKE_END}"
            ),
            format!(
                "{INVOKE}'search'>{ELEMENT}mix>pre{ELEMENT}$text>inner{NAMESPACE}</$text>post{NAMESPACE}</mix>{INVOKE_END}"
            ),
            format!("{INVOKE}'search'>{ELEMENT}q>unclosed{NAMESPACE}</q>"),
            format!("{INVOKE}'strict_op'>{ELEMENT}q>unclosed{NAMESPACE}</q>"),
            wide_xml,
            "".to_owned(),
            "not_an_invoke".to_owned(),
        ];

        for body in &cases {
            for allow_unclosed in [false, true] {
                let got = MiniMaxXml::parse_body(body, &tools, allow_unclosed);
                let expected = legacy_parse_body(body, &tools, allow_unclosed);
                match (&got, &expected) {
                    (Ok(g), Ok(e)) => {
                        assert_eq!(g, e, "mismatch unclosed={allow_unclosed} body={body:?}")
                    }
                    (Err(_), Err(_)) => {}
                    _ => panic!(
                        "outcome mismatch unclosed={allow_unclosed} body={body:?}: got={got:?} expected={expected:?}"
                    ),
                }
            }
        }
    }

    #[test]
    #[ignore = "A/B microbenchmark: run with --release -- --ignored --nocapture --test-threads=1"]
    fn bench_minimax_xml_hot_paths() {
        use std::hint::black_box;
        use std::time::Instant;

        let tools = vec![
            json!({"function": {"name": "write_file", "parameters": {"type": "object", "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "line": {"type": "integer"},
                "overwrite": {"type": "boolean"}
            }}}}),
        ];
        let code_body = "fn step(x: usize) -> usize { x.wrapping_mul(31) ^ 0x55aa }\n".repeat(400);
        let large_call = format!(
            "{INVOKE}'write_file'>{ELEMENT}path>crates/ember-cli/src/serve/pages.rs{NAMESPACE}</path>{ELEMENT}line>128{NAMESPACE}</line>{ELEMENT}overwrite>true{NAMESPACE}</overwrite>{ELEMENT}content>{code_body}{NAMESPACE}</content>{INVOKE_END}"
        );
        let mut wide_call = format!("{INVOKE}'write_file'>");
        for i in 0..24 {
            wide_call.push_str(&format!(
                "{ELEMENT}field_{i}>value_payload_{i}_abcdef0123456789{NAMESPACE}</field_{i}>"
            ));
        }
        wide_call.push_str(INVOKE_END);

        let mut checksum = 0usize;
        let t0 = Instant::now();
        for _ in 0..500 {
            let res = MiniMaxXml::parse_body(black_box(&large_call), &tools, false).unwrap();
            checksum = checksum.wrapping_add(res[0].1.len());
        }
        let large_us = t0.elapsed().as_secs_f64() * 1e6 / 500.0;

        let t1 = Instant::now();
        for _ in 0..5_000 {
            let res = MiniMaxXml::parse_body(black_box(&wide_call), &tools, false).unwrap();
            checksum = checksum.wrapping_add(res[0].1.len());
        }
        let wide_us = t1.elapsed().as_secs_f64() * 1e6 / 5_000.0;

        println!(
            "BENCH minimax_xml large_24k={large_us:.3}us wide_24k={wide_us:.3}us chk={checksum}"
        );
    }
}
