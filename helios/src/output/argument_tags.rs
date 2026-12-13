/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! GLM think envelopes and raw-string/JSON argument tags from the chat template.

use crate::{
    Result,
    output::tagged::{Candidate, ToolDialect, parameter_value, strict_nonstring_raw},
};
use serde_json::Value;
use std::collections::HashSet;

#[cfg(test)]
use crate::output::tagged::{OutputConfig, TaggedOutput};

/// The argument tags that `ArgumentTags::parse` reads. They are markers of the parser that
/// `ToolDialect` does not carry; `OutputPipeline::declared_markers` lists them.
pub(crate) const ARGUMENT_MARKERS: [&str; 4] =
    ["<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"];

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
fn is_canonical_json_int(raw: &str) -> bool {
    let b = raw.as_bytes();
    if b.is_empty() || b.len() > 19 {
        return false;
    }
    if b == b"0" {
        return true;
    }
    let digits = if b[0] == b'-' { &b[1..] } else { b };
    !digits.is_empty()
        && matches!(digits[0], b'1'..=b'9')
        && digits[1..].iter().all(u8::is_ascii_digit)
}

#[inline]
fn emit_parameter_value(value: &str, schema: Option<&Value>, out: &mut String) -> Result<()> {
    let Some(schema_val) = schema else {
        push_json_quoted(out, value);
        return Ok(());
    };
    if let Some(ty) = schema_val.get("type").and_then(Value::as_str) {
        match ty {
            "string" => {
                push_json_quoted(out, value);
                return Ok(());
            }
            "integer" => {
                let t = value.trim_matches([' ', '\t', '\n', '\r']);
                if is_canonical_json_int(t) {
                    out.push_str(t);
                    return Ok(());
                }
            }
            "boolean" => {
                let t = value.trim_matches([' ', '\t', '\n', '\r']);
                if t == "true" || t == "false" {
                    out.push_str(t);
                    return Ok(());
                }
            }
            "null" => {
                let t = value.trim_matches([' ', '\t', '\n', '\r']);
                if t == "null" {
                    out.push_str("null");
                    return Ok(());
                }
            }
            _ => {}
        }
    }
    let parsed = parameter_value(value, schema)?;
    let mut buf = std::mem::take(out).into_bytes();
    serde_json::to_writer(&mut buf, &parsed).map_err(|error| {
        crate::FrontendError::Input(crate::Failure::caused_by(error.to_string(), error))
    })?;
    *out = String::from_utf8(buf).expect("serde_json writes valid UTF-8");
    Ok(())
}

pub struct ArgumentTags;
impl ArgumentTags {
    fn parse_body(body: &str, tools: &[Value], eos: bool) -> Result<Candidate> {
        let body = trim_fast(body);
        let split = body.find("<arg_key>").unwrap_or(body.len());
        let name = trim_fast(&body[..split]);
        if name.is_empty() {
            return Err("tool function name is empty".into());
        }
        if eos
            && name
                .chars()
                .any(|c| c == '<' || c == '>' || c.is_whitespace())
        {
            return Err("incomplete GLM tool call".into());
        }
        let mut rest = &body[split..];
        let function = tools
            .iter()
            .filter_map(|tool| tool.get("function"))
            .find(|function| function.get("name").and_then(Value::as_str) == Some(name));
        let strict =
            function.is_some_and(|f| f.get("strict").and_then(Value::as_bool) == Some(true));
        if eos && strict {
            return Err("incomplete strict GLM tool call".into());
        }
        if eos && trim_start_fast(rest).is_empty() {
            return Err("incomplete GLM tool call".into());
        }
        let parameters = function.and_then(|function| function.get("parameters"));
        let properties = parameters
            .and_then(|parameters| parameters.get("properties"))
            .and_then(Value::as_object);
        let additional_properties = parameters
            .and_then(|parameters| parameters.get("additionalProperties"))
            .filter(|v| v.is_object() || v.as_bool() == Some(true));

        let mut out = String::with_capacity(rest.len().saturating_add(16));
        out.push('{');
        const INLINE_KEYS: usize = 16;
        let mut inline_keys = [""; INLINE_KEYS];
        let mut key_count = 0usize;
        let mut extra_keys: Option<HashSet<&str>> = None;

        loop {
            rest = trim_start_fast(rest);
            if rest.is_empty() {
                break;
            }
            let after_key_open = rest
                .strip_prefix("<arg_key>")
                .ok_or("GLM tool call requires an argument key")?;
            let key_end = after_key_open
                .find("</arg_key>")
                .ok_or("unterminated GLM argument key")?;
            let key = &after_key_open[..key_end];
            let tail = &after_key_open[key_end + "</arg_key>".len()..];
            if key.is_empty() {
                return Err("GLM argument names must be nonempty and unique".into());
            }
            let dup = if key_count < INLINE_KEYS {
                inline_keys[..key_count].contains(&key)
            } else {
                let set = extra_keys.get_or_insert_with(|| {
                    let mut set = HashSet::with_capacity(INLINE_KEYS * 2);
                    for &k in &inline_keys {
                        set.insert(k);
                    }
                    set
                });
                !set.insert(key)
            };
            if dup {
                return Err("GLM argument names must be nonempty and unique".into());
            }
            if key_count < INLINE_KEYS {
                inline_keys[key_count] = key;
            }
            let value = trim_start_fast(tail)
                .strip_prefix("<arg_value>")
                .ok_or("GLM argument requires a value tag")?;
            let schema = properties
                .and_then(|p| p.get(key))
                .or(additional_properties);
            let strict_schema = schema.filter(|_| strict);
            let Ok(container) = super::tagged::container_parameter(value, strict_schema) else {
                return Ok(Candidate::InJsonString);
            };
            if let Some((parsed, remaining)) = container
                && let Some(next) = remaining.strip_prefix("</arg_value>")
            {
                if key_count > 0 {
                    out.push(',');
                }
                push_json_quoted(&mut out, key);
                out.push(':');
                out.push_str(parsed.get());
                key_count += 1;
                rest = next;
                continue;
            }
            let Some(val_end) = value.find("</arg_value>") else {
                return Ok(Candidate::IncompleteValue);
            };
            let raw_val = &value[..val_end];
            let after_val = &value[val_end + "</arg_value>".len()..];
            if key_count > 0 {
                out.push(',');
            }
            push_json_quoted(&mut out, key);
            out.push(':');
            if let Some(raw_json) = strict_nonstring_raw(raw_val, strict_schema) {
                out.push_str(raw_json.get());
            } else {
                emit_parameter_value(raw_val, schema, &mut out)?;
            }
            key_count += 1;
            rest = after_val;
        }
        out.push('}');
        Ok(Candidate::Complete(vec![(name.to_owned(), out)]))
    }
}
impl ToolDialect for ArgumentTags {
    const NAME: &'static str = "GLM";
    const TRIM_NEWLINES: bool = false;
    const OPEN: &'static str = "<tool_call>";
    const CLOSE: &'static str = "</tool_call>";

    fn parse(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        match Self::parse_body(body, tools, false)? {
            Candidate::Complete(calls) => Ok(calls),
            Candidate::InJsonString => Err("incomplete JSON argument".into()),
            Candidate::IncompleteValue => Err("unterminated GLM argument value".into()),
        }
    }
    fn parse_candidate(body: &str, tools: &[Value]) -> Result<Candidate> {
        Self::parse_body(body, tools, false)
    }
    fn scan_value_end(tail: &str) -> std::result::Result<usize, usize> {
        const CLOSE: &str = "</arg_value>";
        match tail.find(CLOSE) {
            Some(at) => Ok(at + CLOSE.len()),
            None => Err(tail.len() - super::tagged::partial_marker(tail, &[CLOSE])),
        }
    }
    fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        match Self::parse_body(body, tools, true)? {
            Candidate::Complete(calls) => Ok(calls),
            Candidate::InJsonString | Candidate::IncompleteValue => {
                Err("incomplete GLM tool call".into())
            }
        }
    }
    fn starts_call(text: &str) -> Option<bool> {
        // Calls continue with the function name and an argument key or closing tag;
        // quoted tags followed by prose remain text.
        let text = trim_start_fast(text.strip_prefix(Self::OPEN).unwrap_or(text));
        if text.is_empty() {
            return None;
        }
        let end = text.find(|c: char| c == '<' || c == '>' || c.is_whitespace())?;
        if end == 0 {
            return Some(false);
        }
        let next = trim_start_fast(&text[end..]);
        if next.starts_with("<arg_key>") || next.starts_with("</tool_call>") {
            Some(true)
        } else if "<arg_key>".starts_with(next) || "</tool_call>".starts_with(next) {
            None
        } else {
            Some(false)
        }
    }
}

#[cfg(test)]
type ArgumentTagOutput = TaggedOutput<ArgumentTags>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        output::{Input, ModelOutput, Termination},
        server::output::Accumulator,
    };
    use serde_json::json;

    fn config() -> OutputConfig {
        OutputConfig {
            structured: false,
            start: crate::output::tagged::OutputStart::Reasoning,
            tools: vec![json!({"type":"function", "function": {
            "name":"run", "parameters":{"type":"object", "properties":{
                "text":{"type":"string"}, "count":{"type":"integer"}, "enabled":{"type":"boolean"},
                "items":{"type":"array"}, "options":{"type":"object"}, "empty":{"type":"null"}
            }}}})],
        }
    }

    #[test]
    fn declared_markers_are_the_tags_the_parser_reads() {
        let [key, key_end, value, value_end] = ARGUMENT_MARKERS;
        let parsed = ArgumentTags::parse(
            &format!("run{key}text{key_end}{value}hello{value_end}"),
            &config().tools,
        )
        .unwrap();
        assert_eq!(
            parsed,
            [("run".to_owned(), r#"{"text":"hello"}"#.to_owned())]
        );
        let syntax = serde_json::from_str::<crate::model::PreparedContract>(include_str!(
            "../../tests/support/contracts/glm53.json"
        ))
        .unwrap()
        .frontend;
        let declared = crate::output::OutputPipeline::declared_markers(&syntax);
        assert!(
            ARGUMENT_MARKERS.iter().all(|tag| declared.contains(tag)),
            "{declared:?}"
        );
    }

    #[test]
    fn split_streams_preserve_reasoning_and_decode_typed_tool_arguments() {
        let text = "\nreason α\n</think>\nAnswer\n<tool_call>run<arg_key>text</arg_key><arg_value>\nhello α\n</arg_value><arg_key>count</arg_key><arg_value>2</arg_value><arg_key>enabled</arg_key><arg_value>true</arg_value><arg_key>items</arg_key><arg_value>[1,2]</arg_value><arg_key>options</arg_key><arg_value>{\"x\":1}</arg_value><arg_key>empty</arg_key><arg_value>null</arg_value></tool_call><tool_call>run</tool_call>\nend";
        for boundary in text
            .char_indices()
            .map(|(index, _)| index)
            .chain([text.len()])
        {
            let mut parser = ArgumentTagOutput::new(config());
            let mut output = Accumulator::new("test".into());
            output
                .apply(parser.push(Input::Text(&text[..boundary])).unwrap())
                .unwrap();
            output
                .apply(parser.push(Input::Text(&text[boundary..])).unwrap())
                .unwrap();
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let message = output.message();
            assert_eq!(message["reasoning_content"], "\nreason α\n");
            assert_eq!(message["content"], "\nAnswer\n\nend");
            let calls = message["tool_calls"].as_array().unwrap();
            assert_eq!(calls.len(), 2);
            assert_eq!(calls[0]["function"]["name"], "run");
            let arguments: Value =
                serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(
                arguments,
                json!({"text":"\nhello α\n", "count":2, "enabled":true, "items":[1,2], "options":{"x":1}, "empty":null})
            );
            assert_eq!(calls[1]["function"]["arguments"], "{}");
        }
    }

    #[test]
    fn malformed_calls_fail() {
        for body in [
            "",
            "run<arg_key></arg_key><arg_value>x</arg_value>",
            "run<arg_key>text</arg_key><arg_value>a</arg_value><arg_key>text</arg_key><arg_value>b</arg_value>",
            "run<arg_key>text</arg_key><arg_value>unfinished",
            "run<arg_key>x</arg_key>text",
        ] {
            assert!(
                ArgumentTags::parse(body, &config().tools).is_err(),
                "{body}"
            );
        }
    }

    #[test]
    fn invalid_type_declarations_fail_unless_a_valid_branch_matches() {
        let tools = vec![json!({"type":"function", "function": {
        "name":"run", "parameters":{"type":"object", "properties":{
            "bad":{"type":42}, "union":{"anyOf":[{"type":42}]},
            "mixed":{"oneOf":[{"type":42},{"type":"integer"}]}
        }}}})];
        let call = |key: &str, value: &str| {
            ArgumentTags::parse(
                &format!("run<arg_key>{key}</arg_key><arg_value>{value}</arg_value>"),
                &tools,
            )
        };
        for (key, value) in [("bad", "123"), ("union", "123"), ("mixed", "two")] {
            assert!(call(key, value).is_err(), "{key}={value}");
        }
        assert_eq!(call("mixed", "123").unwrap()[0].1, "{\"mixed\":123}");
    }

    #[test]
    fn mismatched_argument_types_retain_generated_values_without_coercion() {
        let tools = vec![json!({"type":"function", "function": {
        "name":"run", "parameters":{"type":"object", "properties":{
            "count":{"type":"integer"}, "enabled":{"type":"boolean"},
            "items":{"type":"array"}, "choice":{"anyOf":[{"type":"integer"},{"type":"null"}]},
            "listed":{"anyOf":[{"type":"object"},{"type":"string"}]}
        }}}})];
        let text = "</think><tool_call>run<arg_key>enabled</arg_key><arg_value>\"true\"</arg_value><arg_key>count</arg_key><arg_value>two</arg_value><arg_key>items</arg_key><arg_value>2.5</arg_value><arg_key>choice</arg_key><arg_value>false</arg_value><arg_key>listed</arg_key><arg_value>3</arg_value></tool_call>";
        for split in text.char_indices().map(|(at, _)| at) {
            let mut parser = ArgumentTagOutput::new(OutputConfig {
                tools: tools.clone(),
                ..config()
            });
            let mut output = Accumulator::new("test".into());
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
            let arguments: Value = serde_json::from_str(
                message["tool_calls"][0]["function"]["arguments"]
                    .as_str()
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(
                arguments,
                json!({"enabled":"true", "count":"two", "items":2.5, "choice":false, "listed":"3"}),
                "split {split}"
            );
        }
    }

    #[test]
    fn prose_tool_tag_mentions_remain_answer_text() {
        let call = "<tool_call>run<arg_key>text</arg_key><arg_value>x</arg_value></tool_call>";
        for (text, content, calls) in [
            (
                "</think>The `<tool_call>` tag wraps calls. END".to_owned(),
                "The `<tool_call>` tag wraps calls. END",
                0,
            ),
            (
                "</think>Write <tool_call> or `<tool_call>run` literally.".to_owned(),
                "Write <tool_call> or `<tool_call>run` literally.",
                0,
            ),
            (
                format!("</think>Quote `<tool_call>` here.\n{call}"),
                "Quote `<tool_call>` here.\n",
                1,
            ),
        ] {
            for split in text.char_indices().map(|(at, _)| at) {
                let mut parser = ArgumentTagOutput::new(config());
                let mut output = Accumulator::new("test".into());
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
                assert_eq!(message["content"], content, "{text:?} at {split}");
                let tools = message["tool_calls"]
                    .as_array()
                    .map_or(&[][..], Vec::as_slice);
                assert_eq!(tools.len(), calls, "{text:?} at {split}");
                if let Some(tool) = tools.first() {
                    assert_eq!(tool["function"]["name"], "run");
                    assert_eq!(tool["function"]["arguments"], "{\"text\":\"x\"}");
                }
            }
        }
    }

    #[test]
    fn truncation_and_structured_output_keep_protocol_semantics() {
        let mut parser = ArgumentTagOutput::new(config());
        parser
            .push(Input::Text("</think><tool_call>run<arg_key>text</arg_key>"))
            .unwrap();
        assert!(parser.finish(Termination::OutputLimit).unwrap().is_empty());
        let mut parser = ArgumentTagOutput::new(OutputConfig {
            structured: true,
            start: crate::output::tagged::OutputStart::Content,
            ..config()
        });
        assert_eq!(
            parser
                .push(Input::Text("<think>{\"x\":1}</think>"))
                .unwrap(),
            vec![crate::output::Event::Content(
                "<think>{\"x\":1}</think>".into()
            )]
        );
    }

    #[test]
    fn unclosed_eos_calls_recover_complete_arguments_across_every_utf8_split() {
        let cases: &[(&str, crate::output::tagged::OutputStart, Option<&str>, Option<&str>, &[(&str, Value)])] = &[
            (
                "\nreason α\n</think><tool_call>run<arg_key>text</arg_key><arg_value>\nhello α\n</arg_value><arg_key>count</arg_key><arg_value>2</arg_value><arg_key>enabled</arg_key><arg_value>true</arg_value><arg_key>items</arg_key><arg_value>[1,2]</arg_value><arg_key>options</arg_key><arg_value>{\"x\":1}</arg_value><arg_key>empty</arg_key><arg_value>null</arg_value>",
                crate::output::tagged::OutputStart::Reasoning,
                Some("\nreason α\n"),
                None,
                &[(
                    "run",
                    json!({"text":"\nhello α\n", "count":2, "enabled":true, "items":[1,2], "options":{"x":1}, "empty":null}),
                )],
            ),
            (
                "</think>\nChecking.\n<tool_call>run\n<arg_key>text</arg_key>\n<arg_value></arg_value>\n",
                crate::output::tagged::OutputStart::Reasoning,
                None,
                Some("\nChecking.\n"),
                &[("run", json!({"text":""}))],
            ),
            (
                "</think><tool_call>run<arg_key>text</arg_key><arg_value>literal <arg_key>k</arg_key> value</arg_value>",
                crate::output::tagged::OutputStart::Reasoning,
                None,
                None,
                &[("run", json!({"text":"literal <arg_key>k</arg_key> value"}))],
            ),
            (
                "</think><tool_call>undeclared_fn<arg_key>count</arg_key><arg_value>7</arg_value>",
                crate::output::tagged::OutputStart::Reasoning,
                None,
                None,
                &[("undeclared_fn", json!({"count":"7"}))],
            ),
            (
                "</think>First.\n<tool_call>run<arg_key>count</arg_key><arg_value>1</arg_value></tool_call>\nSecond.\n<tool_call>run<arg_key>count</arg_key><arg_value>2</arg_value>",
                crate::output::tagged::OutputStart::Reasoning,
                None,
                Some("First.\n\nSecond.\n"),
                &[
                    ("run", json!({"count":1})),
                    ("run", json!({"count":2})),
                ],
            ),
            (
                "run<arg_key>text</arg_key><arg_value>prefilled</arg_value>\n",
                crate::output::tagged::OutputStart::ToolBody,
                None,
                None,
                &[("run", json!({"text":"prefilled"}))],
            ),
        ];
        for &(text, start, reasoning, content, expected_calls) in cases {
            for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
                let mut parser = ArgumentTagOutput::new(OutputConfig { start, ..config() });
                let mut output = Accumulator::new("eos".into());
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
                for (index, ((name, expected_args), call)) in
                    expected_calls.iter().zip(calls.iter()).enumerate()
                {
                    assert_eq!(call["function"]["name"], *name, "{text:?} split {split}");
                    let args: Value =
                        serde_json::from_str(call["function"]["arguments"].as_str().unwrap())
                            .unwrap();
                    assert_eq!(&args, expected_args, "{text:?} split {split} call {index}");
                }
            }
        }
        // Implicit reasoning end when `<tool_call>` is declared as a terminal marker.
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.tools = Some(crate::model::contract::ToolParser {
            kind: crate::model::contract::ToolParserKind::GlmArgumentTags,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
        });
        syntax.reasoning = Some(crate::model::contract::ReasoningParser {
            kind: crate::model::contract::ReasoningParserKind::ThinkTags,
            open: "<think>".into(),
            close: "</think>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec!["<tool_call>".into()],
        });
        let implicit = "Need to run.<tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value>";
        for split in implicit.char_indices().map(|(at, _)| at) {
            let mut parser = crate::output::OutputPipeline::new(crate::output::OutputConfig {
                syntax: syntax.clone(),
                control_tokens: vec![],
                content: config(),
            });
            let mut output = Accumulator::new("implicit".into());
            for part in [&implicit[..split], &implicit[split..]] {
                output
                    .apply(parser.push(Input::Text(part)).unwrap())
                    .unwrap();
            }
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let message = output.message();
            assert_eq!(message["reasoning_content"], "Need to run.", "split {split}");
            assert_eq!(message["tool_calls"][0]["function"]["name"], "run");
            assert_eq!(
                message["tool_calls"][0]["function"]["arguments"],
                r#"{"text":"ok"}"#
            );
        }
        // Undecided opener during implicit reasoning end still errors and never fabricates.
        let mut parser = crate::output::OutputPipeline::new(crate::output::OutputConfig {
            syntax,
            control_tokens: vec![],
            content: config(),
        });
        parser
            .push(Input::Text("Need to run.<tool_call>run"))
            .unwrap();
        assert!(parser.finish(Termination::Eos).is_err());
    }

    #[test]
    fn unclosed_eos_calls_reject_incomplete_truncated_strict_and_undecided_inputs() {
        for incomplete in [
            "</think><tool_call>",
            "</think><tool_call>   ",
            "</think><tool_call>run",
            "</think><tool_call>run   ",
            "</think><tool_call>run<arg",
            "</think><tool_call>run</tool",
            "</think>Write <tool_call>run",
            "</think><tool_call>run<arg_key>text</arg_key>",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>unfinished",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value></tool",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value>trailing",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value><arg_key>count",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value><arg_key>count</arg_key><arg_value>2",
            "</think><tool_call>run<arg_key></arg_key><arg_value>a</arg_value>",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>a</arg_value><arg_key>text</arg_key><arg_value>b</arg_value>",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>a</arg_value><tool_call>run<arg_key>text</arg_key><arg_value>b</arg_value>",
        ] {
            for split in incomplete.char_indices().map(|(at, _)| at) {
                let mut parser = ArgumentTagOutput::new(config());
                let pushed = parser
                    .push(Input::Text(&incomplete[..split]))
                    .and_then(|_| parser.push(Input::Text(&incomplete[split..])));
                assert!(
                    pushed.is_err() || parser.finish(Termination::Eos).is_err(),
                    "{incomplete:?} at split {split}"
                );
            }
        }
        // OutputStart::ToolBody rejects bare or malformed function names at EOS.
        for body in [
            "run",
            "run<arg",
            "bad name<arg_key>text</arg_key><arg_value>x</arg_value>",
            "bad<name<arg_key>text</arg_key><arg_value>x</arg_value>",
            "bad>name<arg_key>text</arg_key><arg_value>x</arg_value>",
        ] {
            let mut parser = ArgumentTagOutput::new(OutputConfig {
                start: crate::output::tagged::OutputStart::ToolBody,
                ..config()
            });
            parser.push(Input::Text(body)).unwrap();
            assert!(parser.finish(Termination::Eos).is_err(), "{body:?}");
        }
        // Strict tools still require explicit `</tool_call>` at EOS while non-strict siblings recover.
        let mixed_tools = vec![
            json!({"type":"function", "function": {
                "name":"strict_run", "strict":true,
                "parameters":{"type":"object", "additionalProperties":false, "required":["text"],
                    "properties":{"text":{"type":"string"}}}
            }}),
            json!({"type":"function", "function": {
                "name":"loose_run",
                "parameters":{"type":"object", "properties":{"text":{"type":"string"}}}
            }}),
        ];
        let mut strict_parser = ArgumentTagOutput::new(OutputConfig {
            tools: mixed_tools.clone(),
            ..config()
        });
        strict_parser
            .push(Input::Text(
                "</think><tool_call>strict_run<arg_key>text</arg_key><arg_value>ok</arg_value>",
            ))
            .unwrap();
        assert!(strict_parser.finish(Termination::Eos).is_err());

        let mut loose_parser = ArgumentTagOutput::new(OutputConfig {
            tools: mixed_tools,
            ..config()
        });
        loose_parser
            .push(Input::Text(
                "</think><tool_call>loose_run<arg_key>text</arg_key><arg_value>ok</arg_value>",
            ))
            .unwrap();
        let events = loose_parser.finish(Termination::Eos).unwrap();
        assert_eq!(
            events,
            vec![
                crate::output::Event::ToolBegin {
                    index: 0,
                    name: "loose_run".into(),
                    id: None,
                },
                crate::output::Event::ToolArguments {
                    index: 0,
                    text: r#"{"text":"ok"}"#.into(),
                },
                crate::output::Event::ToolEnd { index: 0 },
            ]
        );
        // Non-EOS termination causes always omit unclosed calls, even when arguments are closed.
        for cause in [
            Termination::OutputLimit,
            Termination::UserStop,
            Termination::Cancelled,
            Termination::ExecutionError,
        ] {
            let mut parser = ArgumentTagOutput::new(config());
            parser
                .push(Input::Text(
                    "</think><tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value>",
                ))
                .unwrap();
            assert!(parser.finish(cause).unwrap().is_empty(), "{cause:?}");
        }
    }

    #[test]
    fn starts_call_is_prefix_monotonic_and_never_confirms_bare_names() {
        const TOKENS: [&str; 10] = [
            "run",
            " ",
            "\n",
            "<arg_key>",
            "</tool_call>",
            "<arg",
            "</tool",
            "<",
            ">",
            "α",
        ];
        // Exhaustively check all 1..=3 token sequences after `<tool_call>` at every
        // UTF-8 prefix/extension boundary pair.
        let mut samples = Vec::new();
        for &a in &TOKENS {
            samples.push(format!("<tool_call>{a}"));
            for &b in &TOKENS {
                samples.push(format!("<tool_call>{a}{b}"));
                for &c in &TOKENS {
                    samples.push(format!("<tool_call>{a}{b}{c}"));
                }
            }
        }
        let (mut saw_true, mut saw_false, mut saw_none) = (false, false, false);
        for full in &samples {
            let mut prev: Option<bool> = None;
            for (at, _) in full.char_indices().chain([(full.len(), '\0')]) {
                if at < ArgumentTags::OPEN.len() {
                    continue;
                }
                let prefix = &full[..at];
                let decision = ArgumentTags::starts_call(prefix);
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
                if !prefix.contains("<arg_key>") && !prefix.contains("</tool_call>") {
                    assert_ne!(
                        decision,
                        Some(true),
                        "confirmed without delimiter on {prefix:?}"
                    );
                }
                prev = prev.or(decision);
            }
        }
        assert!(saw_true && saw_false && saw_none);
    }

    #[test]
    fn unconstrained_and_union_schemas_preserve_json_values() {
        let tools = [json!({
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
                                    "value": {}
                                }
                            }
                        },
                        "any_val": {},
                        "described": {"description": "Any value"},
                        "str_or_any": {"anyOf": [{"type": "string"}, {}]},
                        "str_or_arr": {"anyOf": [{"type": "string"}, {"type": "array"}]},
                        "type_list": {"type": ["string", "array"]},
                        "all_str": {"allOf": [{"description": "text"}, {"type": "string"}]},
                        "str_enum": {"enum": ["1", "2"]},
                        "str_const": {"const": "1"},
                        "plain": {}
                    },
                    "additionalProperties": true
                }
            }
        })];
        let body = concat!(
            "apply_filters",
            "<arg_key>filters</arg_key><arg_value>[{\"column\":\"name\",\"value\":[\"user_input\"]}]</arg_value>",
            "<arg_key>any_val</arg_key><arg_value>[\"user_input\"]</arg_value>",
            "<arg_key>described</arg_key><arg_value>{\"k\":1}</arg_value>",
            "<arg_key>str_or_any</arg_key><arg_value>[1,2]</arg_value>",
            "<arg_key>str_or_arr</arg_key><arg_value>[\"a\"]</arg_value>",
            "<arg_key>type_list</arg_key><arg_value>[\"b\"]</arg_value>",
            "<arg_key>all_str</arg_key><arg_value>[1,2]</arg_value>",
            "<arg_key>str_enum</arg_key><arg_value>1</arg_value>",
            "<arg_key>str_const</arg_key><arg_value>1</arg_value>",
            "<arg_key>plain</arg_key><arg_value>plain text</arg_value>",
            "<arg_key>extra</arg_key><arg_value>[\"from_additional\"]</arg_value>"
        );
        let calls = ArgumentTags::parse(body, &tools).unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].1).unwrap(),
            json!({
                "filters": [{"column": "name", "value": ["user_input"]}],
                "any_val": ["user_input"],
                "described": {"k": 1},
                "str_or_any": [1, 2],
                "str_or_arr": ["a"],
                "type_list": ["b"],
                "all_str": "[1,2]",
                "str_enum": "1",
                "str_const": "1",
                "plain": "plain text",
                "extra": ["from_additional"]
            })
        );
    }

    #[test]
    fn literal_closing_tool_tag_inside_argument_values_parses_across_every_split() {
        let cases: &[(&str, &[(&str, Value)])] = &[
            (
                "</think><tool_call>run<arg_key>text</arg_key><arg_value>grep </tool_call> pattern</arg_value></tool_call>",
                &[("run", json!({"text": "grep </tool_call> pattern"}))],
            ),
            (
                "</think><tool_call>run<arg_key>text</arg_key><arg_value></tool_call></arg_value></tool_call>",
                &[("run", json!({"text": "</tool_call>"}))],
            ),
            (
                r#"</think><tool_call>run<arg_key>text</arg_key><arg_value>match "</tool_call>" and '</tool_call>'</arg_value></tool_call>"#,
                &[(
                    "run",
                    json!({"text": r#"match "</tool_call>" and '</tool_call>'"#}),
                )],
            ),
            (
                r#"</think><tool_call>run<arg_key>count</arg_key><arg_value>3</arg_value><arg_key>options</arg_key><arg_value>{"end":"</tool_call>"}</arg_value><arg_key>text</arg_key><arg_value>after </tool_call> end</arg_value></tool_call>"#,
                &[(
                    "run",
                    json!({"count": 3, "options": {"end": "</tool_call>"}, "text": "after </tool_call> end"}),
                )],
            ),
            (
                "</think><tool_call>run<arg_key>text</arg_key><arg_value>a</tool_call>b</arg_value></tool_call><tool_call>run<arg_key>count</arg_key><arg_value>2</arg_value></tool_call>",
                &[
                    ("run", json!({"text": "a</tool_call>b"})),
                    ("run", json!({"count": 2})),
                ],
            ),
            (
                "</think><tool_call>run<arg_key>text</arg_key><arg_value>a</tool_call>b</arg_value>",
                &[("run", json!({"text": "a</tool_call>b"}))],
            ),
        ];
        for &(text, expected_calls) in cases {
            for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
                let mut parser = ArgumentTagOutput::new(config());
                let mut output = Accumulator::new("literal-close".into());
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

        // Unterminated `<arg_value>` followed by `</tool_call>` and EOS still fails.
        let unterminated = "</think><tool_call>run<arg_key>text</arg_key><arg_value>unfinished</tool_call>";
        for split in unterminated.char_indices().map(|(at, _)| at) {
            let mut parser = ArgumentTagOutput::new(config());
            let pushed = parser
                .push(Input::Text(&unterminated[..split]))
                .and_then(|_| parser.push(Input::Text(&unterminated[split..])));
            assert!(
                pushed.is_err() || parser.finish(Termination::Eos).is_err(),
                "{unterminated:?} split {split}"
            );
        }

        // Strict tool with literal `</tool_call>` succeeds when closed, fails when outer `</tool_call>` is missing at EOS.
        let strict_tools = vec![json!({"type":"function", "function": {
            "name":"strict_run", "strict":true,
            "parameters":{"type":"object", "additionalProperties":false, "required":["text"],
                "properties":{"text":{"type":"string"}}}
        }})];
        let strict_closed =
            "</think><tool_call>strict_run<arg_key>text</arg_key><arg_value>a</tool_call>b</arg_value></tool_call>";
        let mut parser = ArgumentTagOutput::new(OutputConfig {
            tools: strict_tools.clone(),
            ..config()
        });
        let mut output = Accumulator::new("strict-closed".into());
        output
            .apply(parser.push(Input::Text(strict_closed)).unwrap())
            .unwrap();
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        assert_eq!(
            output.message()["tool_calls"][0]["function"]["arguments"],
            r#"{"text":"a</tool_call>b"}"#
        );

        let mut parser = ArgumentTagOutput::new(OutputConfig {
            tools: strict_tools,
            ..config()
        });
        parser
            .push(Input::Text(
                "</think><tool_call>strict_run<arg_key>text</arg_key><arg_value>a</tool_call>b</arg_value>",
            ))
            .unwrap();
        assert!(parser.finish(Termination::Eos).is_err());

        // Single-character streaming handles literal `</tool_call>` inside `<arg_value>`.
        let single_char_case =
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>grep </tool_call> α</arg_value></tool_call>";
        let mut parser = ArgumentTagOutput::new(config());
        let mut output = Accumulator::new("char-by-char".into());
        let mut char_buf = [0u8; 4];
        for ch in single_char_case.chars() {
            let s = ch.encode_utf8(&mut char_buf);
            output.apply(parser.push(Input::Text(s)).unwrap()).unwrap();
        }
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        assert_eq!(
            output.message()["tool_calls"][0]["function"]["arguments"],
            r#"{"text":"grep </tool_call> α"}"#
        );

        // Non-EOS termination omits an incomplete call buffered past an inner `</tool_call>`.
        for cause in [
            Termination::OutputLimit,
            Termination::UserStop,
            Termination::Cancelled,
            Termination::ExecutionError,
        ] {
            let mut parser = ArgumentTagOutput::new(config());
            parser
                .push(Input::Text(
                    "</think><tool_call>run<arg_key>text</arg_key><arg_value>grep </tool_call> cut",
                ))
                .unwrap();
            assert!(parser.finish(cause).unwrap().is_empty(), "{cause:?}");
        }

        // Many literal `</tool_call>` markers inside one `<arg_value>` scan linearly without quadratic reparsing.
        let repeated = "</tool_call>".repeat(40_000);
        let large = format!(
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>{repeated}</arg_value></tool_call>"
        );
        let mut parser = ArgumentTagOutput::new(config());
        let mut output = Accumulator::new("linear-scan".into());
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
        assert_eq!(args["text"].as_str().unwrap(), repeated);
    }

    /// Verbatim pre-optimization `ArgumentTags::parse_body` oracle for differential parity.
    fn legacy_parse_body(body: &str, tools: &[Value], eos: bool) -> Result<Candidate> {
        let body = body.trim();
        let split = body.find("<arg_key>").unwrap_or(body.len());
        let name = body[..split].trim();
        if name.is_empty() {
            return Err("tool function name is empty".into());
        }
        if eos
            && name
                .chars()
                .any(|c| c == '<' || c == '>' || c.is_whitespace())
        {
            return Err("incomplete GLM tool call".into());
        }
        let mut rest = &body[split..];
        let function = tools
            .iter()
            .filter_map(|tool| tool.get("function"))
            .find(|function| function.get("name").and_then(Value::as_str) == Some(name));
        let strict = function.is_some_and(|f| f["strict"].as_bool() == Some(true));
        if eos && strict {
            return Err("incomplete strict GLM tool call".into());
        }
        if eos && rest.trim().is_empty() {
            return Err("incomplete GLM tool call".into());
        }
        let parameters = function.and_then(|function| function.get("parameters"));
        let properties = parameters
            .and_then(|parameters| parameters.get("properties"))
            .and_then(Value::as_object);
        let additional_properties = parameters
            .and_then(|parameters| parameters.get("additionalProperties"))
            .filter(|v| v.is_object() || v.as_bool() == Some(true));
        let mut arguments = super::super::tagged::RawArguments::new();
        while !rest.trim().is_empty() {
            let key = rest
                .trim_start()
                .strip_prefix("<arg_key>")
                .ok_or("GLM tool call requires an argument key")?;
            let (key, tail) = key
                .split_once("</arg_key>")
                .ok_or("unterminated GLM argument key")?;
            if key.is_empty() || arguments.contains_key(key) {
                return Err("GLM argument names must be nonempty and unique".into());
            }
            let value = tail
                .trim_start()
                .strip_prefix("<arg_value>")
                .ok_or("GLM argument requires a value tag")?;
            let schema = properties
                .and_then(|p| p.get(key))
                .or(additional_properties);
            let Ok(container) =
                super::super::tagged::container_parameter(value, schema.filter(|_| strict))
            else {
                return Ok(Candidate::InJsonString);
            };
            if let Some((parsed, remaining)) = container
                && let Some(next) = remaining.strip_prefix("</arg_value>")
            {
                arguments.insert(key.to_owned(), parsed);
                rest = next;
                continue;
            }
            let Some((value, tail)) = value.split_once("</arg_value>") else {
                return Ok(Candidate::IncompleteValue);
            };
            if let Some(raw_json) = strict_nonstring_raw(value, schema.filter(|_| strict)) {
                arguments.insert(key.to_owned(), raw_json);
            } else {
                arguments.insert_value(key.to_owned(), &parameter_value(value, schema)?)?;
            }
            rest = tail;
        }
        Ok(Candidate::Complete(vec![(
            name.to_owned(),
            arguments.to_json_string()?,
        )]))
    }

    #[test]
    fn streaming_argument_tags_matches_legacy_oracle_bit_for_bit() {
        let tools = vec![
            json!({"function": {"name": "edit", "parameters": {"type": "object", "properties": {
                "path": {"type": "string"},
                "line": {"type": "integer"},
                "ok": {"type": "boolean"},
                "nil": {"type": "null"},
                "ratio": {"type": "number"},
                "arr": {"type": "array"}
            }}}}),
            json!({"function": {"name": "strict_edit", "strict": true, "parameters": {"type": "object", "properties": {
                "big": {"type": "integer"},
                "obj": {"type": "object"},
                "text": {"type": "string"}
            }}}}),
        ];

        let mut wide_call = String::from("edit");
        for i in 0..24 {
            wide_call.push_str(&format!(
                "<arg_key>k{i}</arg_key><arg_value>val_{i}_\"q\"\n\tcafé</arg_value>"
            ));
        }
        let mut wide_dup = wide_call.clone();
        wide_dup.push_str("<arg_key>k5</arg_key><arg_value>dup</arg_value>");

        let cases = vec![
            "edit".to_owned(),
            "edit<arg_key>path</arg_key><arg_value>a/b.rs</arg_value><arg_key>line</arg_key><arg_value> 42 </arg_value><arg_key>ok</arg_key><arg_value>true</arg_value><arg_key>nil</arg_key><arg_value>null</arg_value><arg_key>ratio</arg_key><arg_value>-0</arg_value><arg_key>arr</arg_key><arg_value>[1,2]</arg_value>".to_owned(),
            "edit<arg_key>line</arg_key><arg_value>-0</arg_value><arg_key>ok</arg_key><arg_value>not_bool</arg_value><arg_key>undecl</arg_key><arg_value>123</arg_value>".to_owned(),
            "strict_edit<arg_key>big</arg_key><arg_value>99999999999999999999999</arg_value><arg_key>obj</arg_key><arg_value>{\"x\":\"</arg_value>\"}</arg_value><arg_key>text</arg_key><arg_value>raw \"text\"</arg_value>".to_owned(),
            "strict_edit<arg_key>obj</arg_key><arg_value>{\"x\":\"open".to_owned(),
            "edit<arg_key>path</arg_key><arg_value>unclosed".to_owned(),
            "edit<arg_key>path</arg_key><arg_value>a</arg_value><arg_key>path</arg_key><arg_value>b</arg_value>".to_owned(),
            "edit<arg_key></arg_key><arg_value>a</arg_value>".to_owned(),
            wide_call,
            wide_dup,
        ];

        for body in &cases {
            for eos in [false, true] {
                let got = ArgumentTags::parse_body(body, &tools, eos);
                let expected = legacy_parse_body(body, &tools, eos);
                match (&got, &expected) {
                    (Ok(Candidate::Complete(g)), Ok(Candidate::Complete(e))) => {
                        assert_eq!(g, e, "mismatch eos={eos} body={body:?}")
                    }
                    (Ok(Candidate::IncompleteValue), Ok(Candidate::IncompleteValue)) => {}
                    (Ok(Candidate::InJsonString), Ok(Candidate::InJsonString)) => {}
                    (Err(_), Err(_)) => {}
                    _ => panic!(
                        "outcome mismatch eos={eos} body={body:?}: got={:?} expected={:?}",
                        got.as_ref().map(|_| "ok"),
                        expected.as_ref().map(|_| "ok")
                    ),
                }
            }
            let close = "</arg_value>";
            let legacy_scan = match body.find(close) {
                Some(at) => Ok(at + close.len()),
                None => Err(body.len() - super::super::tagged::partial_marker(body, &[close])),
            };
            assert_eq!(ArgumentTags::scan_value_end(body), legacy_scan);
        }
    }

    #[test]
    #[ignore = "A/B microbenchmark: run with --release -- --ignored --nocapture --test-threads=1"]
    fn bench_argument_tags_hot_paths() {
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
            "write_file<arg_key>path</arg_key><arg_value>crates/ember-cli/src/serve/pages.rs</arg_value><arg_key>line</arg_key><arg_value>128</arg_value><arg_key>overwrite</arg_key><arg_value>true</arg_value><arg_key>content</arg_key><arg_value>{code_body}</arg_value>"
        );
        let mut wide_call = String::from("write_file");
        for i in 0..24 {
            wide_call.push_str(&format!(
                "<arg_key>field_{i}</arg_key><arg_value>value_payload_{i}_abcdef0123456789</arg_value>"
            ));
        }
        let scan_tail = format!("{}</arg_value>rest", "x".repeat(32_768));

        let mut checksum = 0usize;
        let t0 = Instant::now();
        for _ in 0..500 {
            let res = ArgumentTags::parse_body(black_box(&large_call), &tools, false).unwrap();
            if let Candidate::Complete(v) = res {
                checksum = checksum.wrapping_add(v[0].1.len());
            }
        }
        let large_us = t0.elapsed().as_secs_f64() * 1e6 / 500.0;

        let t1 = Instant::now();
        for _ in 0..5_000 {
            let res = ArgumentTags::parse_body(black_box(&wide_call), &tools, false).unwrap();
            if let Candidate::Complete(v) = res {
                checksum = checksum.wrapping_add(v[0].1.len());
            }
        }
        let wide_us = t1.elapsed().as_secs_f64() * 1e6 / 5_000.0;

        let t2 = Instant::now();
        for _ in 0..5_000 {
            let at = ArgumentTags::scan_value_end(black_box(&scan_tail)).unwrap();
            checksum = checksum.wrapping_add(at);
        }
        let scan_us = t2.elapsed().as_secs_f64() * 1e6 / 5_000.0;

        println!(
            "BENCH argument_tags large_24k={large_us:.3}us wide_24k={wide_us:.3}us scan_32k={scan_us:.3}us chk={checksum}"
        );
    }
}
