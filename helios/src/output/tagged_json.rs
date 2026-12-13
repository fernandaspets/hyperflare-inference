/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Generic delimited JSON tool-call dialect (`<open>{"name":...,"arguments":...}<close>`).

use crate::Result;
use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::Value;
use std::{borrow::Cow, collections::HashSet, fmt};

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
fn push_json_quoted_bytes(out: &mut Vec<u8>, text: &str) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.reserve(text.len() + 2 + (text.len() >> 5));
    out.push(b'"');
    let bytes = text.as_bytes();
    let mut start = 0usize;
    while let Some(rel) = find_json_escape_byte(&bytes[start..]) {
        let idx = start + rel;
        if idx > start {
            out.extend_from_slice(&bytes[start..idx]);
        }
        match bytes[idx] {
            b'"' => out.extend_from_slice(b"\\\""),
            b'\\' => out.extend_from_slice(b"\\\\"),
            0x08 => out.extend_from_slice(b"\\b"),
            0x0c => out.extend_from_slice(b"\\f"),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            b => {
                out.extend_from_slice(&[
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX[(b >> 4) as usize],
                    HEX[(b & 0x0f) as usize],
                ]);
            }
        }
        start = idx + 1;
    }
    if start < bytes.len() {
        out.extend_from_slice(&bytes[start..]);
    }
    out.push(b'"');
}

/// Zero-allocation JSON value validator used to skip unrelated top-level fields while preserving
/// exact syntax-error reporting.
struct DiscardValue;

impl<'de> de::Deserialize<'de> for DiscardValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct DiscardVisitor;
        impl<'de> Visitor<'de> for DiscardVisitor {
            type Value = DiscardValue;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any valid JSON value")
            }
            fn visit_bool<E>(self, _: bool) -> std::result::Result<Self::Value, E> {
                Ok(DiscardValue)
            }
            fn visit_i64<E>(self, _: i64) -> std::result::Result<Self::Value, E> {
                Ok(DiscardValue)
            }
            fn visit_u64<E>(self, _: u64) -> std::result::Result<Self::Value, E> {
                Ok(DiscardValue)
            }
            fn visit_f64<E>(self, _: f64) -> std::result::Result<Self::Value, E> {
                Ok(DiscardValue)
            }
            fn visit_str<E>(self, _: &str) -> std::result::Result<Self::Value, E> {
                Ok(DiscardValue)
            }
            fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
                Ok(DiscardValue)
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                while seq.next_element::<DiscardValue>()?.is_some() {}
                Ok(DiscardValue)
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                while map.next_entry::<Cow<'de, str>, DiscardValue>()?.is_some() {}
                Ok(DiscardValue)
            }
        }
        deserializer.deserialize_any(DiscardVisitor)
    }
}

struct NameSeed;

impl<'de> DeserializeSeed<'de> for NameSeed {
    type Value = Option<Cow<'de, str>>;

    fn deserialize<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        struct NameVisitor;
        impl<'de> Visitor<'de> for NameVisitor {
            type Value = Option<Cow<'de, str>>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any valid JSON value")
            }
            fn visit_borrowed_str<E>(self, v: &'de str) -> std::result::Result<Self::Value, E> {
                Ok(Some(Cow::Borrowed(v)))
            }
            fn visit_str<E>(self, v: &str) -> std::result::Result<Self::Value, E> {
                Ok(Some(Cow::Owned(v.to_owned())))
            }
            fn visit_string<E>(self, v: String) -> std::result::Result<Self::Value, E> {
                Ok(Some(Cow::Owned(v)))
            }
            fn visit_bool<E>(self, _: bool) -> std::result::Result<Self::Value, E> {
                Ok(None)
            }
            fn visit_i64<E>(self, _: i64) -> std::result::Result<Self::Value, E> {
                Ok(None)
            }
            fn visit_u64<E>(self, _: u64) -> std::result::Result<Self::Value, E> {
                Ok(None)
            }
            fn visit_f64<E>(self, _: f64) -> std::result::Result<Self::Value, E> {
                Ok(None)
            }
            fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
                Ok(None)
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                while seq.next_element::<DiscardValue>()?.is_some() {}
                Ok(None)
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                while map.next_entry::<Cow<'de, str>, DiscardValue>()?.is_some() {}
                Ok(None)
            }
        }
        deserializer.deserialize_any(NameVisitor)
    }
}

enum ParsedArgs<'de> {
    Null,
    CompactObject(String),
    RawString(Cow<'de, str>),
    InvalidType,
}

struct ArgsSeed<'a> {
    saw_dup_key: &'a mut bool,
    cap_hint: usize,
}

impl<'de, 'a> DeserializeSeed<'de> for ArgsSeed<'a> {
    type Value = ParsedArgs<'de>;

    fn deserialize<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de, 'a> Visitor<'de> for ArgsSeed<'a> {
    type Value = ParsedArgs<'de>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any valid JSON value")
    }

    fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
        Ok(ParsedArgs::Null)
    }

    fn visit_borrowed_str<E>(self, v: &'de str) -> std::result::Result<Self::Value, E> {
        Ok(ParsedArgs::RawString(Cow::Borrowed(v)))
    }

    fn visit_str<E>(self, v: &str) -> std::result::Result<Self::Value, E> {
        Ok(ParsedArgs::RawString(Cow::Owned(v.to_owned())))
    }

    fn visit_string<E>(self, v: String) -> std::result::Result<Self::Value, E> {
        Ok(ParsedArgs::RawString(Cow::Owned(v)))
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> std::result::Result<Self::Value, A::Error> {
        let mut buf = Vec::with_capacity(self.cap_hint);
        StreamCompact {
            out: &mut buf,
            saw_dup_key: self.saw_dup_key,
        }
        .visit_map(map)?;
        Ok(ParsedArgs::CompactObject(
            String::from_utf8(buf).expect("compact JSON writer emits valid UTF-8"),
        ))
    }

    fn visit_bool<E>(self, _: bool) -> std::result::Result<Self::Value, E> {
        Ok(ParsedArgs::InvalidType)
    }

    fn visit_i64<E>(self, _: i64) -> std::result::Result<Self::Value, E> {
        Ok(ParsedArgs::InvalidType)
    }

    fn visit_u64<E>(self, _: u64) -> std::result::Result<Self::Value, E> {
        Ok(ParsedArgs::InvalidType)
    }

    fn visit_f64<E>(self, _: f64) -> std::result::Result<Self::Value, E> {
        Ok(ParsedArgs::InvalidType)
    }

    fn visit_seq<A: SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        while seq.next_element::<DiscardValue>()?.is_some() {}
        Ok(ParsedArgs::InvalidType)
    }
}

enum TopParsed<'de> {
    Object {
        name: Option<Cow<'de, str>>,
        arguments: Option<ParsedArgs<'de>>,
    },
    NonObject,
}

struct TopLevelVisitor<'a> {
    saw_dup_key: &'a mut bool,
    cap_hint: usize,
}

impl<'de, 'a> Visitor<'de> for TopLevelVisitor<'a> {
    type Value = TopParsed<'de>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_bool<E>(self, _: bool) -> std::result::Result<Self::Value, E> {
        Ok(TopParsed::NonObject)
    }
    fn visit_i64<E>(self, _: i64) -> std::result::Result<Self::Value, E> {
        Ok(TopParsed::NonObject)
    }
    fn visit_u64<E>(self, _: u64) -> std::result::Result<Self::Value, E> {
        Ok(TopParsed::NonObject)
    }
    fn visit_f64<E>(self, _: f64) -> std::result::Result<Self::Value, E> {
        Ok(TopParsed::NonObject)
    }
    fn visit_str<E>(self, _: &str) -> std::result::Result<Self::Value, E> {
        Ok(TopParsed::NonObject)
    }
    fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
        Ok(TopParsed::NonObject)
    }
    fn visit_seq<A: SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        while seq.next_element::<DiscardValue>()?.is_some() {}
        Ok(TopParsed::NonObject)
    }
    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut name: Option<Cow<'de, str>> = None;
        let mut arguments: Option<ParsedArgs<'de>> = None;
        while let Some(key) = map.next_key::<Cow<'de, str>>()? {
            match key.as_ref() {
                "name" => {
                    name = map.next_value_seed(NameSeed)?;
                }
                "arguments" => {
                    arguments = Some(map.next_value_seed(ArgsSeed {
                        saw_dup_key: &mut *self.saw_dup_key,
                        cap_hint: self.cap_hint,
                    })?);
                }
                _ => {
                    let _ = map.next_value::<DiscardValue>()?;
                }
            }
        }
        Ok(TopParsed::Object { name, arguments })
    }
}

/// Streaming compact JSON writer that pipes tokens directly from `serde_json::Deserializer` into
/// a single output `Vec<u8>` without building intermediate `Value`/`Map`/`Vec` DOM nodes.
struct StreamCompact<'a> {
    out: &'a mut Vec<u8>,
    saw_dup_key: &'a mut bool,
}

impl<'de, 'a> DeserializeSeed<'de> for StreamCompact<'a> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de, 'a> Visitor<'de> for StreamCompact<'a> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any valid JSON value")
    }

    fn visit_bool<E>(self, v: bool) -> std::result::Result<(), E> {
        self.out
            .extend_from_slice(if v { b"true" } else { b"false" });
        Ok(())
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> std::result::Result<(), E> {
        serde_json::to_writer(&mut *self.out, &v).map_err(de::Error::custom)
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> std::result::Result<(), E> {
        serde_json::to_writer(&mut *self.out, &v).map_err(de::Error::custom)
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> std::result::Result<(), E> {
        serde_json::to_writer(&mut *self.out, &v).map_err(de::Error::custom)
    }

    fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<(), E> {
        push_json_quoted_bytes(self.out, v);
        Ok(())
    }

    fn visit_unit<E>(self) -> std::result::Result<(), E> {
        self.out.extend_from_slice(b"null");
        Ok(())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> std::result::Result<(), A::Error> {
        self.out.push(b'[');
        let mut first = true;
        while seq
            .next_element_seed(SeqElemSeed {
                out: &mut *self.out,
                saw_dup_key: &mut *self.saw_dup_key,
                first: &mut first,
            })?
            .is_some()
        {}
        self.out.push(b']');
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<(), A::Error> {
        const INLINE_KEYS: usize = 16;
        let mut inline_keys: [Cow<'de, str>; INLINE_KEYS] =
            std::array::from_fn(|_| Cow::Borrowed(""));
        let mut key_count = 0usize;
        let mut extra_keys: Option<HashSet<Cow<'de, str>>> = None;

        self.out.push(b'{');
        while let Some(key) = map.next_key::<Cow<'de, str>>()? {
            let dup = if key_count < INLINE_KEYS {
                inline_keys[..key_count]
                    .iter()
                    .any(|k| k.as_ref() == key.as_ref())
            } else {
                let set = extra_keys.get_or_insert_with(|| {
                    let mut set = HashSet::with_capacity(INLINE_KEYS * 2);
                    for k in &mut inline_keys {
                        set.insert(std::mem::replace(k, Cow::Borrowed("")));
                    }
                    set
                });
                !set.insert(key.clone())
            };
            if dup {
                *self.saw_dup_key = true;
                return Err(de::Error::custom("duplicate JSON object key"));
            }
            if key_count > 0 {
                self.out.push(b',');
            }
            push_json_quoted_bytes(self.out, key.as_ref());
            self.out.push(b':');
            if key_count < INLINE_KEYS {
                inline_keys[key_count] = key;
            }
            key_count += 1;
            map.next_value_seed(StreamCompact {
                out: &mut *self.out,
                saw_dup_key: &mut *self.saw_dup_key,
            })?;
        }
        self.out.push(b'}');
        Ok(())
    }
}

struct SeqElemSeed<'a> {
    out: &'a mut Vec<u8>,
    saw_dup_key: &'a mut bool,
    first: &'a mut bool,
}

impl<'de, 'a> DeserializeSeed<'de> for SeqElemSeed<'a> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<(), D::Error> {
        if !*self.first {
            self.out.push(b',');
        }
        *self.first = false;
        StreamCompact {
            out: self.out,
            saw_dup_key: self.saw_dup_key,
        }
        .deserialize(deserializer)
    }
}

/// Compacts and validates a JSON object string directly into a single UTF-8 `String` without
/// building an intermediate `serde_json::Value` DOM unless a repeated key is encountered.
fn compact_json_object(raw: &str) -> std::result::Result<String, serde_json::Error> {
    let mut buf = Vec::with_capacity(raw.len());
    let mut saw_dup_key = false;
    let mut de = serde_json::Deserializer::from_str(raw);
    match (StreamCompact {
        out: &mut buf,
        saw_dup_key: &mut saw_dup_key,
    })
    .deserialize(&mut de)
    {
        Ok(()) => {
            de.end()?;
            Ok(String::from_utf8(buf).expect("serde_json writes valid UTF-8"))
        }
        Err(_) if saw_dup_key => {
            let parsed: Value = serde_json::from_str(raw)?;
            Ok(parsed.to_string())
        }
        Err(err) => Err(err),
    }
}

fn parse_body_dom_fallback(
    trimmed: &str,
    tools: &[Value],
    eos: bool,
) -> Result<Vec<(String, String)>> {
    let value: Value = serde_json::from_str(trimmed)
        .map_err(|error| format!("invalid tagged JSON tool call: {error}"))?;
    let object = value
        .as_object()
        .ok_or("tagged JSON tool call must be a JSON object")?;
    let name = object
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .ok_or("tagged JSON tool call requires a nonempty string name")?;
    let function = tools
        .iter()
        .filter_map(|tool| tool.get("function"))
        .find(|function| function.get("name").and_then(Value::as_str) == Some(name));
    if eos && function.is_some_and(|f| f["strict"].as_bool() == Some(true)) {
        return Err("incomplete strict tagged JSON tool call".into());
    }
    let arguments = match object.get("arguments") {
        None | Some(Value::Null) => "{}".to_owned(),
        Some(Value::Object(_)) => object["arguments"].to_string(),
        Some(Value::String(raw)) => {
            let parsed: Value = serde_json::from_str(raw.trim()).map_err(|error| {
                format!("tagged JSON tool call arguments string is invalid JSON: {error}")
            })?;
            if !parsed.is_object() {
                return Err("tagged JSON tool call arguments must be a JSON object".into());
            }
            parsed.to_string()
        }
        Some(_) => return Err("tagged JSON tool call arguments must be a JSON object".into()),
    };
    Ok(vec![(name.to_owned(), arguments)])
}

pub struct TaggedJson;

impl TaggedJson {
    fn parse_body(body: &str, tools: &[Value], eos: bool) -> Result<Vec<(String, String)>> {
        let trimmed = body.trim();
        let mut saw_dup_key = false;
        let mut de = serde_json::Deserializer::from_str(trimmed);
        let parsed = match de
            .deserialize_any(TopLevelVisitor {
                saw_dup_key: &mut saw_dup_key,
                cap_hint: trimmed.len(),
            })
            .and_then(|v| {
                de.end()?;
                Ok(v)
            }) {
            Ok(v) => v,
            Err(_) if saw_dup_key => return parse_body_dom_fallback(trimmed, tools, eos),
            Err(error) => return Err(format!("invalid tagged JSON tool call: {error}").into()),
        };
        let TopParsed::Object { name, arguments } = parsed else {
            return Err("tagged JSON tool call must be a JSON object".into());
        };
        let name = name
            .as_deref()
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .ok_or("tagged JSON tool call requires a nonempty string name")?;
        let function = tools
            .iter()
            .filter_map(|tool| tool.get("function"))
            .find(|function| function.get("name").and_then(Value::as_str) == Some(name));
        if eos && function.is_some_and(|f| f.get("strict").and_then(Value::as_bool) == Some(true)) {
            return Err("incomplete strict tagged JSON tool call".into());
        }
        let arguments = match arguments {
            None | Some(ParsedArgs::Null) => "{}".to_owned(),
            Some(ParsedArgs::CompactObject(compact)) => compact,
            Some(ParsedArgs::RawString(decoded)) => {
                let inner = decoded.trim();
                if !inner.starts_with('{') {
                    let mut inner_de = serde_json::Deserializer::from_str(inner);
                    let mut dummy_dup = false;
                    inner_de
                        .deserialize_any(TopLevelVisitor {
                            saw_dup_key: &mut dummy_dup,
                            cap_hint: 0,
                        })
                        .and_then(|_| inner_de.end())
                        .map_err(|error| {
                            format!(
                                "tagged JSON tool call arguments string is invalid JSON: {error}"
                            )
                        })?;
                    return Err("tagged JSON tool call arguments must be a JSON object".into());
                }
                compact_json_object(inner).map_err(|error| {
                    format!("tagged JSON tool call arguments string is invalid JSON: {error}")
                })?
            }
            Some(ParsedArgs::InvalidType) => {
                return Err("tagged JSON tool call arguments must be a JSON object".into());
            }
        };
        Ok(vec![(name.to_owned(), arguments)])
    }
}

impl super::tagged::ToolDialect for TaggedJson {
    const NAME: &'static str = "tagged JSON";
    const TRIM_NEWLINES: bool = false;
    const OPEN: &'static str = "";
    const CLOSE: &'static str = "";
    const JSON_BODY: bool = true;

    fn parse(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        Self::parse_body(body, tools, false)
    }

    fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        Self::parse_body(body, tools, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::tagged::{OutputConfig, OutputStart, TaggedOutput, ToolDialect};
    use crate::output::{Event, Input, ModelOutput, Termination};
    use serde_json::json;

    #[test]
    fn parses_object_string_and_omitted_arguments() {
        assert_eq!(
            TaggedJson::parse(r#"{"name":"search","arguments":{"q":"café","n":2}}"#, &[]).unwrap(),
            vec![("search".into(), r#"{"q":"café","n":2}"#.into())]
        );
        assert_eq!(
            TaggedJson::parse(r#"{"name":"ping","arguments":"{\"ok\":true}"}"#, &[]).unwrap(),
            vec![("ping".into(), r#"{"ok":true}"#.into())]
        );
        assert_eq!(
            TaggedJson::parse(r#"{"name":"ping"}"#, &[]).unwrap(),
            vec![("ping".into(), "{}".into())]
        );
        assert_eq!(
            TaggedJson::parse(r#"{"name":"ping","arguments":null}"#, &[]).unwrap(),
            vec![("ping".into(), "{}".into())]
        );
    }

    #[test]
    fn rejects_malformed_or_non_object_payloads() {
        for body in [
            "",
            "[]",
            r#"{"name":""}"#,
            r#"{"arguments":{}}"#,
            r#"{"name":"f","arguments":[1,2]}"#,
            r#"{"name":"f","arguments":"not json"}"#,
            r#"{"name":"f","arguments":"[]"}"#,
            r#"{"name":"f","arguments":{}} trailing"#,
        ] {
            assert!(TaggedJson::parse(body, &[]).is_err(), "{body}");
        }
    }

    #[test]
    fn streams_custom_delimiters_and_allows_closing_tag_inside_json_string() {
        let tools = vec![json!({"function":{"name":"echo","parameters":{"type":"object"}}})];
        let mut parser = TaggedOutput::<TaggedJson>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools,
        })
        .with_tool_delimiters("<ctrl3>", "<ctrl4>");
        let stream = r#"before<ctrl3>{"name":"echo","arguments":{"text":"use <ctrl4> literally"}}<ctrl4>after"#;
        let mut events = Vec::new();
        for ch in stream.chars() {
            events.extend(parser.push(Input::Text(&ch.to_string())).unwrap());
        }
        events.extend(parser.finish(Termination::Eos).unwrap());
        let mut content = String::new();
        let mut calls = Vec::new();
        for event in events {
            match event {
                Event::Content(text) => content.push_str(&text),
                Event::ToolBegin { name, .. } => calls.push((name, String::new())),
                Event::ToolArguments { text, .. } => calls.last_mut().unwrap().1.push_str(&text),
                _ => {}
            }
        }
        assert_eq!(content, "beforeafter");
        assert_eq!(
            calls,
            vec![("echo".into(), r#"{"text":"use <ctrl4> literally"}"#.into())]
        );
    }

    #[test]
    fn eos_accepts_complete_non_strict_and_rejects_strict_calls() {
        let non_strict = vec![json!({"function":{"name":"ping"}})];
        let strict = vec![json!({"function":{"name":"ping","strict":true}})];
        assert_eq!(
            TaggedJson::parse_eos(r#"{"name":"ping","arguments":{}}"#, &non_strict).unwrap(),
            vec![("ping".into(), "{}".into())]
        );
        assert!(TaggedJson::parse_eos(r#"{"name":"ping","arguments":{}}"#, &strict).is_err());
    }

    #[test]
    fn incremental_json_scan_handles_escapes_and_many_embedded_closers() {
        let tools = vec![json!({"function":{"name":"batch","parameters":{"type":"object"}}})];
        let mut parser = TaggedOutput::<TaggedJson>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools,
        })
        .with_tool_delimiters("<ctrl3>", "<ctrl4>");
        let mut items = vec![r#"quote \"<ctrl4>\" and slash \\<ctrl4>"#.to_owned()];
        items.extend(std::iter::repeat_n("<ctrl4>".to_owned(), 2_000));
        let args = json!({ "items": items });
        let stream = format!(r#"<ctrl3>{{"name":"batch","arguments":{args}}}<ctrl4>"#);
        let mut events = Vec::new();
        for chunk in stream.as_bytes().chunks(13) {
            events.extend(
                parser
                    .push(Input::Text(std::str::from_utf8(chunk).unwrap()))
                    .unwrap(),
            );
        }
        events.extend(parser.finish(Termination::Eos).unwrap());
        let mut parsed_args = String::new();
        let mut name = String::new();
        for event in events {
            match event {
                Event::ToolBegin { name: n, .. } => name = n,
                Event::ToolArguments { text, .. } => parsed_args.push_str(&text),
                _ => {}
            }
        }
        assert_eq!(name, "batch");
        assert_eq!(serde_json::from_str::<Value>(&parsed_args).unwrap(), args);
    }

    /// Verbatim pre-optimization DOM parser for differential parity testing.
    fn legacy_parse_body(body: &str, tools: &[Value], eos: bool) -> Result<Vec<(String, String)>> {
        let trimmed = body.trim();
        let value: Value = serde_json::from_str(trimmed)
            .map_err(|error| format!("invalid tagged JSON tool call: {error}"))?;
        let object = value
            .as_object()
            .ok_or("tagged JSON tool call must be a JSON object")?;
        let name = object
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .ok_or("tagged JSON tool call requires a nonempty string name")?;
        let function = tools
            .iter()
            .filter_map(|tool| tool.get("function"))
            .find(|function| function.get("name").and_then(Value::as_str) == Some(name));
        if eos && function.is_some_and(|f| f["strict"].as_bool() == Some(true)) {
            return Err("incomplete strict tagged JSON tool call".into());
        }
        let arguments = match object.get("arguments") {
            None | Some(Value::Null) => "{}".to_owned(),
            Some(Value::Object(_)) => object["arguments"].to_string(),
            Some(Value::String(raw)) => {
                let parsed: Value = serde_json::from_str(raw.trim()).map_err(|error| {
                    format!("tagged JSON tool call arguments string is invalid JSON: {error}")
                })?;
                if !parsed.is_object() {
                    return Err("tagged JSON tool call arguments must be a JSON object".into());
                }
                parsed.to_string()
            }
            Some(_) => return Err("tagged JSON tool call arguments must be a JSON object".into()),
        };
        Ok(vec![(name.to_owned(), arguments)])
    }

    #[test]
    fn streaming_tagged_json_matches_legacy_dom_oracle_bit_for_bit() {
        let tools = vec![
            json!({"function": {"name": "edit", "parameters": {"type": "object"}}}),
            json!({"function": {"name": "strict_op", "strict": true, "parameters": {"type": "object"}}}),
        ];
        let mut wide_obj = String::from(r#"{"name":"edit","arguments":{"#);
        for i in 0..24 {
            if i > 0 {
                wide_obj.push(',');
            }
            wide_obj.push_str(&format!(r#""k{i}":"val_{i}_\"q\"\ncafé""#));
        }
        wide_obj.push_str("}}");

        let cases = vec![
            r#"{"name":"edit","arguments":{"a": 1, "b": [true, false, null, -0, 1.5, 1e30], "s": "\u0041\/café"}}"#.to_owned(),
            r#"{"name":"edit","arguments":{"a":1,"b":2,"a":3}}"#.to_owned(),
            r#"{"name":"edit","arguments":{"outer":{"x":1,"y":2,"x":9}}}"#.to_owned(),
            r#"{"name":"edit","arguments":"{\"ok\": true, \"dup\": 1, \"dup\": 2}"}"#.to_owned(),
            r#"{"name":"first","name":"edit","extra":{"ignored":[1,2,3]},"arguments":{"k":"v"}}"#.to_owned(),
            r#"{"name":"edit","name":123,"arguments":{}}"#.to_owned(),
            r#"{"name":"edit","arguments":null}"#.to_owned(),
            r#"{"name":"edit"}"#.to_owned(),
            r#"{"name":"strict_op","arguments":{"x":1}}"#.to_owned(),
            wide_obj,
            r#"{"name":"edit","arguments":"broken","arguments":{"x":1}}"#.to_owned(),
            r#"{"name":"edit","arguments":{"a":1,"a":2},"arguments":{"x":1}}"#.to_owned(),
            r#"{"name":"edit","arguments":{"x":1},"arguments":null}"#.to_owned(),
            r#"{"name":"edit","arguments":"[]"}"#.to_owned(),
            r#"{"name":"edit","arguments":"broken"}"#.to_owned(),
            r#"{"name":"edit","arguments":[1,2]}"#.to_owned(),
            r#"{"name":"edit","extra":broken,"arguments":{}}"#.to_owned(),
            r#"{"name":"edit","arguments":{"a":1,"a":2,broken}}"#.to_owned(),
            "[]".to_owned(),
            "".to_owned(),
        ];

        for body in &cases {
            for eos in [false, true] {
                let got = TaggedJson::parse_body(body, &tools, eos);
                let expected = legacy_parse_body(body, &tools, eos);
                match (&got, &expected) {
                    (Ok(g), Ok(e)) => assert_eq!(g, e, "mismatch eos={eos} body={body:?}"),
                    (Err(_), Err(_)) => {}
                    _ => panic!(
                        "outcome mismatch eos={eos} body={body:?}: got={got:?} expected={expected:?}"
                    ),
                }
            }
        }
    }

    #[test]
    #[ignore = "A/B microbenchmark: run with --release -- --ignored --nocapture --test-threads=1"]
    fn bench_tagged_json_hot_paths() {
        use std::hint::black_box;
        use std::time::Instant;

        let tools =
            vec![json!({"function": {"name": "write_file", "parameters": {"type": "object"}}})];
        let code_body = "fn step(x: usize) -> usize { x.wrapping_mul(31) ^ 0x55aa }\n".repeat(400);
        let obj_call = serde_json::to_string(&json!({
            "name": "write_file",
            "arguments": {
                "path": "crates/ember-cli/src/serve/pages.rs",
                "line": 128,
                "overwrite": true,
                "content": code_body,
            }
        }))
        .unwrap();
        let mut wide_map = serde_json::Map::new();
        for i in 0..24 {
            wide_map.insert(
                format!("field_{i}"),
                Value::String(format!("value_payload_{i}_abcdef0123456789")),
            );
        }
        let wide_call = serde_json::to_string(&json!({
            "name": "write_file",
            "arguments": Value::Object(wide_map),
        }))
        .unwrap();
        let str_args_call = serde_json::to_string(&json!({
            "name": "write_file",
            "arguments": serde_json::to_string(&json!({
                "path": "crates/ember-cli/src/serve/pages.rs",
                "content": code_body,
            }))
            .unwrap()
        }))
        .unwrap();

        let mut checksum = 0usize;
        let t0 = Instant::now();
        for _ in 0..500 {
            let res = TaggedJson::parse_body(black_box(&obj_call), &tools, false).unwrap();
            checksum = checksum.wrapping_add(res[0].1.len());
        }
        let obj_us = t0.elapsed().as_secs_f64() * 1e6 / 500.0;

        let t1 = Instant::now();
        for _ in 0..5_000 {
            let res = TaggedJson::parse_body(black_box(&wide_call), &tools, false).unwrap();
            checksum = checksum.wrapping_add(res[0].1.len());
        }
        let wide_us = t1.elapsed().as_secs_f64() * 1e6 / 5_000.0;

        let t2 = Instant::now();
        for _ in 0..500 {
            let res = TaggedJson::parse_body(black_box(&str_args_call), &tools, false).unwrap();
            checksum = checksum.wrapping_add(res[0].1.len());
        }
        let str_us = t2.elapsed().as_secs_f64() * 1e6 / 500.0;

        println!(
            "BENCH tagged_json obj_24k={obj_us:.3}us wide_24={wide_us:.3}us str_args_24k={str_us:.3}us chk={checksum}"
        );
    }
}
