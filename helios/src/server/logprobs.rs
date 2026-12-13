/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use crate::{Result, frontend::Frontend};
use serde_json::{Value, json};
use std::borrow::Cow;

#[inline]
pub(in crate::server) fn push_u64(out: &mut String, mut n: u64) {
    if n < 10 {
        out.push((b'0' + n as u8) as char);
        return;
    }
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    for &b in &buf[i..] {
        out.push(b as char);
    }
}

/// Appends a JSON-quoted string matching `serde_json::ser::CompactFormatter` byte for byte.
#[inline]
pub(in crate::server) fn push_json_string(out: &mut String, s: &str) {
    out.push('"');
    let bytes = s.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let escaped = match b {
            b'"' => Some("\\\""),
            b'\\' => Some("\\\\"),
            0x08 => Some("\\b"),
            0x0c => Some("\\f"),
            b'\n' => Some("\\n"),
            b'\r' => Some("\\r"),
            b'\t' => Some("\\t"),
            0x00..=0x1f => None,
            _ => continue,
        };
        if start < i {
            out.push_str(&s[start..i]);
        }
        if let Some(esc) = escaped {
            out.push_str(esc);
        } else {
            const HEX: &[u8; 16] = b"0123456789abcdef";
            out.push_str("\\u00");
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        start = i + 1;
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
    out.push('"');
}

#[inline]
fn push_u8_ascii(out: &mut String, b: u8) {
    if b >= 100 {
        out.push((b'0' + b / 100) as char);
        out.push((b'0' + (b / 10) % 10) as char);
        out.push((b'0' + b % 10) as char);
    } else if b >= 10 {
        out.push((b'0' + b / 10) as char);
        out.push((b'0' + b % 10) as char);
    } else {
        out.push((b'0' + b) as char);
    }
}

/// Appends `value` formatted identically to `serde_json::json!(value)` (`Number::from_f64(f64::from(value))`,
/// or `null` for non-finite values), using a 32-byte stack buffer on the fast path with a
/// `serde_json::to_string` fallback.
#[inline]
fn push_f32_json(out: &mut String, value: f32) {
    struct StackBuf {
        buf: [u8; 32],
        len: usize,
    }
    impl std::io::Write for StackBuf {
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            let space = self.buf.len().saturating_sub(self.len);
            let n = data.len().min(space);
            self.buf[self.len..self.len + n].copy_from_slice(&data[..n]);
            self.len += n;
            Ok(n)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let d = f64::from(value);
    if !d.is_finite() {
        out.push_str("null");
        return;
    }
    let mut sb = StackBuf {
        buf: [0u8; 32],
        len: 0,
    };
    let wrote = serde_json::to_writer(&mut sb, &d);
    debug_assert!(
        wrote.is_ok() && sb.len <= sb.buf.len(),
        "32-byte stack buffer failed to format finite f64 {d:?}"
    );
    if wrote.is_ok()
        && let Ok(s) = std::str::from_utf8(&sb.buf[..sb.len])
    {
        out.push_str(s);
    } else if let Ok(s) = serde_json::to_string(&d) {
        out.push_str(&s);
    } else {
        out.push_str("null");
    }
}

#[inline]
fn push_token_label_json(out: &mut String, id: u32, bytes: &[u8], token_ids: bool) {
    if token_ids {
        out.push_str("\"token_id:");
        push_u64(out, u64::from(id));
        out.push('"');
    } else if let Ok(s) = std::str::from_utf8(bytes) {
        push_json_string(out, s);
    } else {
        let lossy = String::from_utf8_lossy(bytes);
        push_json_string(out, &lossy);
    }
}

#[inline]
fn push_bytes_array_json(out: &mut String, bytes: &[u8]) {
    out.push('[');
    for (i, &b) in bytes.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        push_u8_ascii(out, b);
    }
    out.push(']');
}

#[inline]
fn push_token_fields_json(
    out: &mut String,
    id: u32,
    logprob: f32,
    options: &super::inference::LogprobOptions,
    frontend: &Frontend,
) -> Result<()> {
    let bytes = frontend.token_bytes(id)?;
    out.push_str(r#""token":"#);
    push_token_label_json(out, id, bytes, options.token_ids);
    out.push_str(r#","logprob":"#);
    push_f32_json(out, logprob);
    out.push_str(r#","bytes":"#);
    push_bytes_array_json(out, bytes);
    Ok(())
}

/// Serializes the Chat Completions `logprobs` object (`{"content":[...]}`) directly into `out`
/// without constructing intermediate `serde_json::Value` DOM trees.
pub(super) fn write_chat_json(
    out: &mut String,
    entries: &[super::token_spans::ReturnedLogprob],
    options: &super::inference::LogprobOptions,
    frontend: &Frontend,
) -> Result<()> {
    out.push_str(r#"{"content":["#);
    for (idx, entry) in entries.iter().enumerate() {
        if idx != 0 {
            out.push(',');
        }
        out.push('{');
        push_token_fields_json(out, entry.value.token, entry.value.logprob, options, frontend)?;
        out.push_str(r#","top_logprobs":["#);
        let top = if options.ids.is_empty() {
            options.top
        } else {
            entry.value.top.len()
        };
        for (ti, &(id, lp)) in entry.value.top.iter().take(top).enumerate() {
            if ti != 0 {
                out.push(',');
            }
            out.push('{');
            push_token_fields_json(out, id, lp, options, frontend)?;
            out.push('}');
        }
        out.push_str("]}");
    }
    out.push_str("]}");
    Ok(())
}

/// Serializes the legacy Completions `logprobs` object directly into `out` without building
/// intermediate `serde_json::Value` DOM trees, preserving first-wins deduplication on
/// `top_logprobs` keys.
pub(super) fn write_legacy_json(
    out: &mut String,
    entries: &[super::token_spans::ReturnedLogprob],
    options: &super::inference::LogprobOptions,
    frontend: &Frontend,
    echo_offset: usize,
) -> Result<()> {
    out.push_str(r#"{"tokens":["#);
    for (idx, entry) in entries.iter().enumerate() {
        if idx != 0 {
            out.push(',');
        }
        let bytes = frontend.token_bytes(entry.value.token)?;
        push_token_label_json(out, entry.value.token, bytes, options.token_ids);
    }
    out.push_str(r#"],"token_logprobs":["#);
    for (idx, entry) in entries.iter().enumerate() {
        if idx != 0 {
            out.push(',');
        }
        push_f32_json(out, entry.value.logprob);
    }
    out.push_str(r#"],"top_logprobs":["#);
    let mut seen_ids: Vec<u32> = Vec::new();
    let mut seen_labels: Vec<Cow<'_, str>> = Vec::new();
    for (idx, entry) in entries.iter().enumerate() {
        if idx != 0 {
            out.push(',');
        }
        out.push('{');
        let top = if options.ids.is_empty() {
            options.top
        } else {
            entry.value.top.len()
        };
        let mut wrote = 0usize;
        if options.token_ids {
            seen_ids.clear();
            for &(id, lp) in entry.value.top.iter().take(top) {
                let _ = frontend.token_bytes(id)?;
                if seen_ids.contains(&id) {
                    continue;
                }
                seen_ids.push(id);
                if wrote != 0 {
                    out.push(',');
                }
                out.push_str("\"token_id:");
                push_u64(out, u64::from(id));
                out.push_str("\":");
                push_f32_json(out, lp);
                wrote += 1;
            }
        } else {
            seen_labels.clear();
            for &(id, lp) in entry.value.top.iter().take(top) {
                let bytes = frontend.token_bytes(id)?;
                let label = String::from_utf8_lossy(bytes);
                if seen_labels.iter().any(|prev| prev.as_ref() == label.as_ref()) {
                    continue;
                }
                if wrote != 0 {
                    out.push(',');
                }
                push_json_string(out, label.as_ref());
                out.push(':');
                push_f32_json(out, lp);
                seen_labels.push(label);
                wrote += 1;
            }
        }
        out.push('}');
    }
    out.push_str(r#"],"text_offset":["#);
    for (idx, entry) in entries.iter().enumerate() {
        if idx != 0 {
            out.push(',');
        }
        push_u64(out, (entry.text_offset + echo_offset) as u64);
    }
    out.push_str("]}");
    Ok(())
}

#[derive(Clone)]
pub(super) struct Formatted {
    pub entry: Value,
    pub offset: usize,
}

pub(super) fn format(
    entry: &super::token_spans::ReturnedLogprob,
    options: &super::inference::LogprobOptions,
    frontend: &Frontend,
) -> Result<Formatted> {
    let token = |id: u32, logprob: f32| -> Result<Value> {
        let bytes = frontend.token_bytes(id)?;
        Ok(json!({"token":if options.token_ids { format!("token_id:{id}") }
            else { String::from_utf8_lossy(bytes).into_owned() }, "logprob":logprob, "bytes":bytes}))
    };
    let mut value = token(entry.value.token, entry.value.logprob)?;
    let top = if options.ids.is_empty() {
        options.top
    } else {
        entry.value.top.len()
    };
    value["top_logprobs"] = Value::Array(
        entry
            .value
            .top
            .iter()
            .take(top)
            .map(|&(id, lp)| token(id, lp))
            .collect::<Result<_>>()?,
    );
    Ok(Formatted {
        entry: value,
        offset: entry.text_offset,
    })
}

pub(super) fn chat(entries: &[Formatted]) -> Value {
    json!({"content":entries.iter().map(|e| &e.entry).collect::<Vec<_>>()})
}
pub(super) fn legacy(entries: &[Formatted]) -> Value {
    let top: Vec<Value> = entries.iter().map(|e| {
        let mut map = serde_json::Map::new();
        for alternative in e.entry["top_logprobs"].as_array().unwrap() {
            map.entry(alternative["token"].as_str().unwrap().to_owned())
                .or_insert_with(|| alternative["logprob"].clone());
        }
        Value::Object(map)
    }).collect();
    json!({"tokens":entries.iter().map(|e| &e.entry["token"]).collect::<Vec<_>>(),
        "token_logprobs":entries.iter().map(|e| &e.entry["logprob"]).collect::<Vec<_>>(),
        "top_logprobs":top, "text_offset":entries.iter().map(|e| e.offset).collect::<Vec<_>>()})
}

pub(super) fn prompt(
    tokens: &[u32], values: &[Option<crate::execution::PromptLogprobs>], top: usize,
    token_ids: bool, frontend: &Frontend, offset: &mut usize, echo: bool,
) -> Result<(Vec<Value>, Value)> {
    if tokens.len() != values.len() { return Err("prompt logprob token count mismatch".into()); }
    let mut dictionaries = Vec::with_capacity(tokens.len());
    let (mut texts, mut probabilities, mut alternatives, mut offsets) = (vec![], vec![], vec![], vec![]);
    let text = |id| -> Result<String> {
        Ok(String::from_utf8_lossy(frontend.token_bytes(id)?).into_owned())
    };
    let displayed = |id, decoded: &str| if token_ids { format!("token_id:{id}") } else { decoded.to_owned() };
    let number = |lp: f32| if lp.is_finite() { lp } else { -9999. };
    for (&token, value) in tokens.iter().zip(values) {
        let decoded = if value.is_none() { text(token).unwrap_or_default() } else { text(token)? };
        let shown = displayed(token, &decoded);
        if echo {
            texts.push(json!(shown));
            offsets.push(json!(*offset));
            *offset += shown.chars().count();
        }
        let Some(value) = value else {
            if echo {
                probabilities.push(Value::Null);
                alternatives.push(Value::Null);
            }
            dictionaries.push(Value::Null);
            continue;
        };
        let mut dictionary = serde_json::Map::new();
        let mut legacy = serde_json::Map::new();
        let mut rank = 1;
        for (index, &(id, lp)) in value.value.top.iter().take(top).enumerate() {
            if index > 0 && lp < value.value.top[index - 1].1 {
                rank = index + 1;
            }
            let decoded = text(id)?;
            dictionary.insert(id.to_string(), json!({"logprob":number(lp),"rank":rank,"decoded_token":decoded}));
            if echo {
                legacy.entry(displayed(id, &decoded)).or_insert_with(|| json!(number(lp)));
            }
        }
        dictionary.insert(token.to_string(), json!({"logprob":number(value.value.logprob),"rank":value.rank,"decoded_token":decoded}));
        dictionaries.push(Value::Object(dictionary));
        if echo {
            legacy.entry(shown).or_insert_with(|| json!(number(value.value.logprob)));
            probabilities.push(json!(number(value.value.logprob)));
            alternatives.push(Value::Object(legacy));
        }
    }
    Ok((dictionaries, json!({"tokens":texts,"token_logprobs":probabilities,
        "top_logprobs":alternatives,"text_offset":offsets})))
}

pub(super) fn append_legacy(output: &mut Value, following: Value) {
    for key in ["tokens", "token_logprobs", "top_logprobs", "text_offset"] {
        output[key].as_array_mut().unwrap().extend(following[key].as_array().unwrap().iter().cloned());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{execution::TokenLogprobs, output::{Event, OutputConfig, OutputPipeline, Termination, tagged::{OutputConfig as Tags, OutputStart}}};
    use crate::server::{output::Decoder, inference::LogprobOptions, protocol::{Encoder, Protocol, PromptUsage}};
    use std::sync::Arc;

    fn value(token: u32) -> TokenLogprobs {
        TokenLogprobs {
            token,
            logprob: -2.,
            top: vec![(0, -1.)],
        }
    }
    fn entries(events: &[Event]) -> Vec<super::super::token_spans::ReturnedLogprob> {
        events.iter().filter_map(|e| if let Event::TokenLogprobs(v) = e { Some(v.clone()) } else { None }).flatten().collect()
    }
    fn config(reasoning: bool) -> OutputConfig {
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.reasoning = reasoning.then_some(crate::model::contract::ReasoningParser {
            kind: crate::model::contract::ReasoningParserKind::ThinkTags,
            open: "<think>".into(), close: "</think>".into(), wrapping_newlines: 0, terminal_markers: vec![],
        });
        OutputConfig { syntax, control_tokens: vec![], content: Tags { structured: false,
            start: if reasoning { OutputStart::Reasoning } else { OutputStart::Content }, tools: vec![] } }
    }
    fn encoder(protocol: Protocol, frontend: Arc<Frontend>, streaming: bool) -> Encoder {
        let mut encoder = Encoder::new(protocol, "lp".into(), "model".into(), 1, 1,
            vec![PromptUsage { tokens: 1, image_tokens: 0 }], vec![], crate::server::inference::ToolChoice::Auto,
            true, false, json!({}));
        encoder.set_logprobs(
            Some(LogprobOptions {
                top: 1,
                token_ids: true,
                ids: vec![],
            }),
            frontend,
        );
        encoder.set_stream_mode(streaming);
        encoder
    }

    #[test]
    fn buffered_utf8_offsets_and_exact_bytes_match_local_and_worker_decoding() {
        let frontend = Arc::new(crate::server::stops::string_tests::frontend());
        assert_eq!(frontend.token_bytes(2).unwrap(), &[0xe4]);
        for worker in [false, true] {
            let mut decoder = Decoder::<OutputPipeline>::new(&frontend, &[], None);
            decoder.track_logprobs(&frontend, false);
            let mut events = vec![];
            if worker {
                let mut stops = crate::server::stops::TextStops::new(&frontend, vec!["UNMATCHED".into()]).unwrap();
                stops.track(&frontend);
                for token in [2, 8] {
                    let (pieces, matched) = stops.push_logprob(token, value(token), false).unwrap();
                    assert!(!matched);
                    events.extend(decoder.push_protocol(pieces).unwrap());
                }
                let (pieces, _) = stops.finish(None).unwrap();
                events.extend(decoder.push_protocol(pieces).unwrap());
            } else {
                for token in [2, 8] {
                    events.extend(decoder.push_logprob(value(token)).unwrap());
                }
            }
            events.extend(decoder.finish(Termination::OutputLimit).unwrap());
            let entries = entries(&events);
            assert_eq!(entries.iter().map(|e| e.text_offset).collect::<Vec<_>>(), [0, 1]);
            let formatted = format(
                &entries[0],
                &LogprobOptions {
                    top: 1,
                    token_ids: false,
                    ids: vec![],
                },
                &frontend,
            )
            .unwrap();
            assert_eq!(formatted.entry["bytes"], json!([228]));
            assert_eq!(formatted.entry["token"], "�");
            let mut encoder = encoder(Protocol::Completions, frontend.clone(), false);
            encoder.apply(0, events).unwrap();
            let response = encoder.response();
            assert_eq!(response["choices"][0]["text"], "�x");
            assert_eq!(response["choices"][0]["logprobs"]["tokens"], json!(["token_id:2", "token_id:8"]));
            assert_eq!(response["choices"][0]["logprobs"]["text_offset"], json!([0,1]));
        }
    }

    #[test]
    fn stop_inside_a_multi_token_span_discards_only_tokens_starting_at_the_stop() {
        let frontend = crate::server::stops::string_tests::frontend();
        let mut stops = crate::server::stops::TextStops::new(&frontend, vec!["END".into()]).unwrap();
        stops.track(&frontend);
        assert!(stops.push_logprob(2, value(2), false).unwrap().0.is_empty());
        let (pieces, matched) = stops.push_logprob(1, value(1), false).unwrap();
        assert!(matched);
        let values: Vec<_> = pieces.iter().filter_map(|p| if let crate::output::Piece::Logprob(e) = p { Some(e.value.token) } else { None }).collect();
        assert_eq!(values, [2]);
        assert_eq!(pieces.last(), Some(&crate::output::Piece::Text("�".into())));
    }

    #[test]
    fn native_syntax_logprobs_exclude_reasoning_and_channel_markers() {
        use crate::model::contract::{ToolParser, ToolParserKind};
        for (kind, separator, boundary) in [
            (ToolParserKind::Dsml, "", "</think>"),
            (ToolParserKind::Dsml, " ", "</think>"),
            (ToolParserKind::Xtml, "", "<|close|>think<|sep|><|open|>response<|sep|>"),
        ] {
            let frontend = crate::server::output::tests::frontend(&["plan", boundary, "answer"]);
            let mut config = config(true);
            config.syntax.tools = Some(ToolParser { kind, wrapping_newlines: 0, tag_separator: separator.into(), open: String::new(), close: String::new() });
            config.control_tokens = vec![(1, boundary.into())];
            for worker in [false, true] {
                let mut decoder = Decoder::<OutputPipeline>::new(&frontend, &[], Some(config.clone()));
                decoder.track_logprobs(&frontend, true);
                let mut events = Vec::new();
                if worker {
                    let mut stops = crate::server::stops::TextStops::new(&frontend, vec!["UNMATCHED".into()]).unwrap();
                    stops.track(&frontend);
                    for token in 0..3 {
                        let (pieces, matched) = stops.push_logprob(token, value(token), false).unwrap();
                        assert!(!matched);
                        events.extend(decoder.push_protocol(pieces).unwrap());
                    }
                    let (pieces, _) = stops.finish(None).unwrap();
                    events.extend(decoder.push_protocol(pieces).unwrap());
                } else {
                    for token in 0..3 {
                        events.extend(decoder.push_logprob(value(token)).unwrap());
                    }
                }
                events.extend(decoder.finish(Termination::Eos).unwrap());
                let content: Vec<_> = events.iter().filter_map(|e| match e {
                    Event::ContentLogprobs(entries) => Some(entries.iter().map(|e| e.value.token)),
                    _ => None,
                }).flatten().collect();
                assert_eq!(content, [2], "{kind:?} {separator:?} worker={worker}");
            }
        }
    }

    #[test]
    fn responses_attribute_the_tokens_first_byte_and_stream_the_same_entries() {
        let frontend = Arc::new(crate::server::output::tests::frontend(&["plan", "</", "think>OK", "fine"]));
        let mut expected = None;
        for streaming in [false, true] {
            let mut decoder = Decoder::<OutputPipeline>::new(&frontend, &[], Some(config(true)));
            decoder.track_logprobs(&frontend, true);
            let mut encoder = encoder(Protocol::Responses, frontend.clone(), streaming);
            let mut streamed = Vec::new();
            for token in 0..4 {
                for frame in encoder.apply(0, decoder.push_logprob(value(token)).unwrap()).unwrap() {
                    if frame.event_type() == Some("response.output_text.delta") {
                        streamed.extend(frame.data()["logprobs"].as_array().unwrap().iter().cloned());
                    }
                }
            }
            encoder.apply(0, decoder.finish(Termination::OutputLimit).unwrap()).unwrap();
            encoder.finish(0, Termination::OutputLimit, 4, 0, None).unwrap();
            let response = encoder.response();
            let part = &response["output"][1]["content"][0];
            assert_eq!(part["text"], "OKfine");
            assert_eq!(part["logprobs"].as_array().unwrap().len(), 1);
            assert_eq!(part["logprobs"][0]["token"], "token_id:3");
            if streaming {
                assert_eq!(json!(streamed), part["logprobs"]);
            } else {
                assert!(streamed.is_empty());
            }
            if let Some(expected) = &expected { assert_eq!(part, expected); }
            expected = Some(part.clone());
        }
    }

    #[test]
    fn spelled_reasoning_delimiter_in_the_answer_receives_output_text_logprobs() {
        let frontend = Arc::new(crate::server::output::tests::frontend(&[
            "plan", "</think>", "Use ", "</", "think>", ".",
        ]));
        for (worker, streaming) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut config = config(true);
            config.control_tokens = vec![(1, "</think>".into())];
            let mut decoder = Decoder::<OutputPipeline>::new(&frontend, &[], Some(config));
            decoder.track_logprobs(&frontend, true);
            let mut encoder = encoder(Protocol::Responses, frontend.clone(), streaming);
            let mut streamed = Vec::new();
            let mut stops =
                crate::server::stops::TextStops::new(&frontend, vec!["UNMATCHED".into()]).unwrap();
            stops.track(&frontend);
            for token in 0..6 {
                let events = if worker {
                    let (pieces, matched) = stops.push_logprob(token, value(token), false).unwrap();
                    assert!(!matched);
                    decoder.push_protocol(pieces).unwrap()
                } else {
                    decoder.push_logprob(value(token)).unwrap()
                };
                for frame in encoder.apply(0, events).unwrap() {
                    if frame.event_type() == Some("response.output_text.delta") {
                        streamed.extend(frame.data()["logprobs"].as_array().unwrap().iter().cloned());
                    }
                }
            }
            if worker {
                let (pieces, _) = stops.finish(None).unwrap();
                encoder
                    .apply(0, decoder.push_protocol(pieces).unwrap())
                    .unwrap();
            }
            for frame in encoder
                .apply(0, decoder.finish(Termination::Eos).unwrap())
                .unwrap()
            {
                if frame.event_type() == Some("response.output_text.delta") {
                    streamed.extend(frame.data()["logprobs"].as_array().unwrap().iter().cloned());
                }
            }
            encoder.finish(0, Termination::Eos, 6, 0, None).unwrap();
            let response = encoder.response();
            let part = &response["output"][1]["content"][0];
            assert_eq!(
                part["text"], "Use </think>.",
                "worker {worker} streaming {streaming}"
            );
            let tokens: Vec<_> = part["logprobs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| e["token"].clone())
                .collect();
            assert_eq!(
                tokens,
                ["token_id:2", "token_id:3", "token_id:4", "token_id:5"],
                "worker {worker} streaming {streaming}"
            );
            if streaming {
                assert_eq!(json!(streamed), part["logprobs"]);
            }
        }
    }

    #[test]
    fn unclosed_glm_tool_call_at_eos_preserves_content_logprobs_and_reasoning_tokens() {
        use crate::model::contract::{ReasoningParser, ReasoningParserKind, ToolParser, ToolParserKind};
        let pieces = [
            "plan",
            "</think>",
            "Answer.",
            "<tool_call>",
            "run",
            "<arg_key>",
            "text",
            "</arg_key>",
            "<arg_value>",
            "ok",
            "</arg_value>",
        ];
        let frontend = Arc::new(crate::server::output::tests::frontend(&pieces));
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::ThinkTags,
            open: "<think>".into(),
            close: "</think>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        });
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::GlmArgumentTags,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
        });
        let cfg = OutputConfig {
            syntax,
            control_tokens: vec![(1, "</think>".into())],
            content: Tags {
                structured: false,
                start: OutputStart::Reasoning,
                tools: vec![json!({"type":"function","function":{
                    "name":"run","parameters":{"type":"object","properties":{"text":{"type":"string"}}}
                }})],
            },
        };
        for (worker, streaming) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut decoder = Decoder::<OutputPipeline>::new(&frontend, &[], Some(cfg.clone()));
            decoder.track_logprobs(&frontend, true);
            let mut encoder = encoder(Protocol::Responses, frontend.clone(), streaming);
            let mut streamed = Vec::new();
            let mut stops =
                crate::server::stops::TextStops::new(&frontend, vec!["UNMATCHED".into()]).unwrap();
            stops.track(&frontend);
            for token in 0..pieces.len() as u32 {
                let events = if worker {
                    let (p, matched) = stops.push_logprob(token, value(token), false).unwrap();
                    assert!(!matched);
                    decoder.push_protocol(p).unwrap()
                } else {
                    decoder.push_logprob(value(token)).unwrap()
                };
                for frame in encoder.apply(0, events).unwrap() {
                    if frame.event_type() == Some("response.output_text.delta") {
                        streamed.extend(frame.data()["logprobs"].as_array().unwrap().iter().cloned());
                    }
                }
            }
            if worker {
                let (p, _) = stops.finish(None).unwrap();
                encoder
                    .apply(0, decoder.push_protocol(p).unwrap())
                    .unwrap();
            }
            let tail = decoder.finish(Termination::Eos).unwrap();
            encoder.apply(0, tail).unwrap();
            encoder.report_reasoning_tokens(0, decoder.reasoning_tokens());
            encoder
                .finish(0, Termination::Eos, pieces.len() as u32, 0, None)
                .unwrap();
            let response = encoder.response();
            assert_eq!(response["status"], "completed");
            assert_eq!(response["output"][0]["content"][0]["text"], "plan");
            let part = &response["output"][1]["content"][0];
            assert_eq!(part["text"], "Answer.");
            let tokens: Vec<_> = part["logprobs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| e["token"].clone())
                .collect();
            assert_eq!(tokens, ["token_id:2"], "worker {worker} streaming {streaming}");
            assert_eq!(response["output"][2]["type"], "function_call");
            assert_eq!(response["output"][2]["name"], "run");
            assert_eq!(response["output"][2]["arguments"], r#"{"text":"ok"}"#);
            assert_eq!(
                response["usage"]["output_tokens_details"]["reasoning_tokens"],
                1,
                "worker {worker} streaming {streaming}"
            );
            if streaming {
                assert_eq!(json!(streamed), part["logprobs"]);
            }
        }
    }

    #[test]
    fn streamed_token_suffix_at_finish_reuses_its_previously_delivered_entry() {
        for (reasoning, token_text) in [(true, "tail\n"), (false, "tail<")] {
            for worker in [false, true] {
                let frontend = Arc::new(crate::server::output::tests::frontend(&[token_text]));
                let mut config = config(true);
                if !reasoning {
                    config.content.start = OutputStart::Content;
                }
                let mut decoder = Decoder::<OutputPipeline>::new(&frontend, &[], Some(config));
                decoder.track_logprobs(&frontend, false);
                let events = if worker {
                    let mut stops = crate::server::stops::TextStops::new(&frontend, vec!["UNMATCHED".into()]).unwrap();
                    stops.track(&frontend);
                    let (mut pieces, matched) = stops.push_logprob(0, value(0), false).unwrap();
                    assert!(!matched);
                    pieces.extend(stops.finish(None).unwrap().0);
                    decoder.push_protocol(pieces).unwrap()
                } else {
                    decoder.push_logprob(value(0)).unwrap()
                };
                let mut encoder = encoder(Protocol::Chat, frontend.clone(), true);
                let mut frames = encoder.apply(0, events).unwrap();
                let final_frames = encoder.apply(0, decoder.finish(Termination::OutputLimit).unwrap()).unwrap();
                let channel = if reasoning { "reasoning_content" } else { "content" };
                assert_eq!(final_frames.len(), 1);
                let final_json: Value =
                    serde_json::from_str(&final_frames[0].clone().into_json_text()).unwrap();
                assert_eq!(final_json["choices"][0]["delta"][channel], &token_text[4..]);
                frames.extend(final_frames);
                frames.extend(encoder.finish(0, Termination::OutputLimit, 1, 0, None).unwrap());

                let mut available = Vec::new();
                let (mut consumed, mut entries, mut pending, mut loader_missing) = (0, 0, 0, 0);
                for frame in frames {
                    if frame.done {
                        continue;
                    }
                    let payload: Value = serde_json::from_str(&frame.into_json_text()).unwrap();
                    let choice = &payload["choices"][0];
                    for entry in choice["logprobs"]["content"].as_array().into_iter().flatten() {
                        assert_eq!(entry["token"], "token_id:0");
                        available.extend(entry["bytes"].as_array().unwrap().iter().map(|b| b.as_u64().unwrap() as u8));
                        entries += 1;
                        pending += 1;
                    }
                    if let Some(text) = choice["delta"][channel].as_str().filter(|s| !s.is_empty()) {
                        // Check source bytes cumulatively, including an earlier token's held suffix.
                        assert!(available[consumed..].starts_with(text.as_bytes()));
                        consumed += text.len();
                        loader_missing += usize::from(pending == 0);
                        pending = 0;
                    }
                }
                assert_eq!(entries, 1);
                assert_eq!(available, token_text.as_bytes());
                assert_eq!(consumed, available.len());
                assert_eq!(loader_missing, 1);
            }
        }
    }
}

#[cfg(test)]
mod stop_entry_tests {
    use crate::{execution::TokenLogprobs, output::Piece, server::stops::TextStops};
    fn value(token: u32) -> TokenLogprobs {
        TokenLogprobs {
            token,
            logprob: -2.,
            top: vec![(0, -1.)],
        }
    }
    fn tokens(pieces: &[Piece]) -> Vec<u32> {
        pieces.iter().filter_map(|p| if let Piece::Logprob(e) = p { Some(e.value.token) } else { None }).collect()
    }
    #[test]
    fn ignored_eos_survives_unmatched_stops_and_precedes_a_later_string_stop() {
        let frontend = crate::server::stops::string_tests::frontend();
        for matched in [false, true] {
            let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
            stops.track(&frontend);
            assert_eq!(tokens(&stops.push_logprob(0,value(0),false).unwrap().0), [0]);
            assert_eq!(tokens(&stops.push_logprob(10,value(10),true).unwrap().0), [10]);
            if matched {
                let (pieces, hit) = stops.push_logprob(1,value(1),false).unwrap();
                assert!(hit);
                assert!(tokens(&pieces).is_empty());
            } else {
                let (pieces, hit) = stops.push_logprob(8,value(8),false).unwrap();
                assert!(!hit);
                assert_eq!(tokens(&pieces), [8]);
            }
            assert!(tokens(&stops.finish(None).unwrap().0).is_empty());
        }
    }
    #[test]
    fn partially_clipped_token_retains_full_bytes_and_excludes_later_tokens() {
        let frontend = crate::server::output::tests::frontend(&["beforeENDafter", "later"]);
        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        stops.track(&frontend);
        let (pieces, hit) = stops.push_logprob(0,value(0),false).unwrap();
        assert!(hit);
        assert_eq!(tokens(&pieces),[0]);
        assert_eq!(pieces.last(),Some(&Piece::Text("before".into())));
        assert_eq!(frontend.token_bytes(0).unwrap(),b"beforeENDafter");
        assert!(stops.push_logprob(1,value(1),false).unwrap().0.is_empty());
    }
}

#[cfg(test)]
mod silent_stream_tests {
    use crate::{execution::TokenLogprobs, output::{Event, OutputPipeline, Termination}, server::output::Decoder};
    #[test]
    fn ignored_eos_without_text_streams_entries_without_waiting_for_finish() {
        let frontend = crate::server::stops::string_tests::frontend();
        let mut decoder = Decoder::<OutputPipeline>::new(&frontend, &[10], None);
        decoder.track_logprobs(&frontend, false);
        for _ in 0..1024 {
            let events = decoder
                .push_logprob(TokenLogprobs {
                    token: 10,
                    logprob: -1.,
                    top: vec![],
                })
                .unwrap();
            assert!(matches!(&events[..], [Event::TokenLogprobs(entries)] if entries.len() == 1 && entries[0].value.token == 10));
        }
        assert!(decoder.finish(Termination::OutputLimit).unwrap().is_empty());
    }
}

#[cfg(test)]
mod utf8_entry_tests {
    use crate::{execution::TokenLogprobs, output::{Event, OutputPipeline, Termination}, server::output::Decoder};
    #[test]
    fn valid_replacement_character_and_long_invalid_spans_keep_each_tokens_position() {
        let frontend = crate::server::stops::string_tests::frontend();
        for tokens in [vec![11,12,13,8], [vec![2;64],vec![8]].concat()] {
            let mut decoder = Decoder::<OutputPipeline>::new(&frontend, &[], None);
            decoder.track_logprobs(&frontend, true);
            let mut offsets = Vec::new();
            let mut attributed = 0;
            for token in &tokens {
                for event in decoder
                    .push_logprob(TokenLogprobs {
                        token: *token,
                        logprob: -1.,
                        top: vec![],
                    })
                    .unwrap()
                {
                    match event {
                        Event::TokenLogprobs(entries) => offsets.extend(entries.iter().map(|e| e.text_offset)),
                        Event::ContentLogprobs(entries) => attributed += entries.len(),
                        _ => {}
                    }
                }
            }
            assert!(decoder.finish(Termination::OutputLimit).unwrap().is_empty());
            assert_eq!(attributed, tokens.len());
            assert_eq!(offsets, if tokens.len() == 4 { vec![0,0,0,1] } else { (0..65).collect() });
        }
    }
}

#[cfg(test)]
mod prompt_tests {
    use super::*;
    use crate::{execution::{PromptLogprobs, TokenLogprobs}, server::{inference::ToolChoice, protocol::{Encoder, Protocol, PromptUsage}}};
    use std::sync::Arc;

    #[test]
    fn tied_prompt_tokens_have_the_same_competition_rank() {
        let frontend = crate::server::output::tests::frontend(&["A", "B", "C", "D"]);
        for token in [1, 2, 3] {
            let mut top = vec![(0, 0.); 4];
            top[..4].copy_from_slice(&[(0, -1.), (1, -2.), (2, -2.), (3, -2.)]);
            let values = [Some(PromptLogprobs { value: TokenLogprobs {
                token, logprob: -2., top,
            }, rank: 2 })];
            let (dictionary, _) = prompt(&[token], &values, 4, false, &frontend, &mut 0, true).unwrap();
            assert_eq!(dictionary[0]["0"]["rank"], 1);
            for id in ["1", "2", "3"] {
                assert_eq!(dictionary[0][id]["rank"], 2);
            }
        }
    }

    #[test]
    fn prompt_formats_nulls_actual_rank_echo_streams_and_chat_placement() {
        let frontend = Arc::new(crate::server::output::tests::frontend(&["A", " B", " C"]));
        let values = [None, Some(PromptLogprobs { value: TokenLogprobs { token: 1, logprob: -3.,
            top: vec![(2, -1.)] }, rank: 8 })];
        let (dictionary, legacy) = prompt(&[0, 1], &values, 1, true, &frontend, &mut 0, true).unwrap();
        assert_eq!(dictionary[1]["1"]["decoded_token"], " B");
        assert_eq!(dictionary[1]["2"]["decoded_token"], " C");
        assert_eq!(legacy["tokens"], json!(["token_id:0", "token_id:1"]));
        for protocol in [Protocol::Completions, Protocol::Chat] {
            let mut encoder = Encoder::new(protocol, "id".into(), "model".into(), 0, 1,
                vec![PromptUsage { tokens: 2, image_tokens: 0 }], vec![], ToolChoice::Auto, true, false, json!({}));
            encoder.set_logprobs(Some(crate::server::inference::LogprobOptions { top: 1, token_ids: false, ids: vec![] }), frontend.clone());
            encoder.set_stream_mode(false);
            encoder.set_prompt_logprobs(Some(1), frontend.clone(), protocol == Protocol::Completions, vec![3]);
            encoder.prompt_logprobs(0, 0, &[0, 1], &values).unwrap();
            let response = encoder.response();
            let prompt = if protocol == Protocol::Chat { &response["prompt_logprobs"] } else { &response["choices"][0]["prompt_logprobs"] };
            assert!(prompt[0].is_null());
            assert_eq!(prompt[1]["1"]["rank"], 8);
            assert_eq!(prompt[1]["2"]["rank"], 1);
            assert_eq!(prompt[1]["1"]["decoded_token"], " B");
            if protocol == Protocol::Completions {
                let logprobs = &response["choices"][0]["logprobs"];
                assert_eq!(logprobs["tokens"], json!(["A", " B"]));
                assert_eq!(logprobs["token_logprobs"], json!([null, -3.]));
                assert_eq!(logprobs["text_offset"], json!([0, 1]));
            }
        }
        let mut encoder = Encoder::new(Protocol::Completions, "id".into(), "model".into(), 0, 1,
            vec![PromptUsage { tokens: 2, image_tokens: 0 }], vec![], ToolChoice::Auto, true, false, json!({}));
        encoder.set_logprobs(Some(crate::server::inference::LogprobOptions { top: 1, token_ids: false, ids: vec![] }), frontend.clone());
        encoder.set_stream_mode(true);
        encoder.set_prompt_logprobs(Some(1), frontend, true, vec![3]);
        let frames = encoder.prompt_logprobs(0, 0, &[0, 1], &values).unwrap();
        assert_eq!(frames[0].data()["choices"][0]["logprobs"]["token_logprobs"], json!([null, -3.]));
        assert!(encoder.prompt_logprobs(0, 0, &[0], &[None]).is_err());
        assert!(encoder.response()["choices"][0]["prompt_logprobs"].as_array().unwrap().is_empty());
    }

    #[test]
    fn streaming_raw_logprobs_json_matches_dom_for_chat_and_completions() {
        use crate::execution::TokenLogprobs;
        use crate::output::Event;
        use crate::server::inference::{LogprobOptions, ToolChoice};
        use crate::server::protocol::{Encoder, PromptUsage, Protocol};
        use crate::server::token_spans::ReturnedLogprob;
        use std::sync::Arc;

        // 1. Verify f32 JSON formatting parity across finite, subnormal, -0.0, and non-finite inputs.
        for v in [
            0.0f32,
            -0.0,
            -0.1,
            -0.25,
            -2.0,
            -1e-30,
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NAN,
        ] {
            let mut raw = String::new();
            super::push_f32_json(&mut raw, v);
            assert_eq!(
                raw,
                serde_json::to_string(&json!(v)).unwrap(),
                "f32 formatting mismatch for {v:?}"
            );
        }

        // 2. Verify Chat and Completions raw streaming chunks match DOM format+chat/legacy+chunk
        //    across ASCII, JSON-escaped chars, multi-byte UTF-8, invalid UTF-8 (including
        //    duplicate U+FFFD dedupe in legacy top_logprobs), token_ids, echo_offset, and usage.
        let frontend = Arc::new(crate::server::stops::string_tests::frontend());
        let entries = vec![
            ReturnedLogprob {
                value: TokenLogprobs {
                    token: 0,
                    logprob: -0.1,
                    top: vec![(0, -0.1), (2, -1.25), (3, -2.5), (2, -9.0)],
                },
                start: 0,
                text_offset: 0,
                silent: false,
            },
            ReturnedLogprob {
                value: TokenLogprobs {
                    token: 2,
                    logprob: f32::NEG_INFINITY,
                    top: vec![(2, -0.5), (8, -0.75), (1, -3.0)],
                },
                start: 4,
                text_offset: 3,
                silent: false,
            },
        ];

        for protocol in [Protocol::Chat, Protocol::Completions] {
            for token_ids in [false, true] {
                for include_usage in [false, true] {
                    for echo_offset in [0usize, 7] {
                        let options = LogprobOptions {
                            top: 4,
                            token_ids,
                            ids: vec![],
                        };
                        // Reference DOM serialization.
                        let formatted: Vec<super::Formatted> = entries
                            .iter()
                            .map(|e| {
                                let mut f = super::format(e, &options, &frontend).unwrap();
                                f.offset += echo_offset;
                                f
                            })
                            .collect();
                        let expected_logprobs = if protocol == Protocol::Completions {
                            super::legacy(&formatted)
                        } else {
                            super::chat(&formatted)
                        };

                        let mut raw_obj = String::new();
                        if protocol == Protocol::Completions {
                            super::write_legacy_json(
                                &mut raw_obj,
                                &entries,
                                &options,
                                &frontend,
                                echo_offset,
                            )
                            .unwrap();
                        } else {
                            super::write_chat_json(&mut raw_obj, &entries, &options, &frontend)
                                .unwrap();
                        }
                        let parsed_raw: Value = serde_json::from_str(&raw_obj).unwrap();
                        assert_eq!(
                            parsed_raw, expected_logprobs,
                            "raw logprobs mismatch proto={protocol:?} token_ids={token_ids} echo={echo_offset}"
                        );

                        // End-to-end Encoder streaming frame parity + non-streaming response parity.
                        let mut enc = Encoder::new(
                            protocol,
                            "lp-id".into(),
                            "deepseek-v4.1".into(),
                            1700000000,
                            1,
                            vec![PromptUsage {
                                tokens: 12,
                                image_tokens: 0,
                            }],
                            vec![],
                            ToolChoice::Auto,
                            true,
                            include_usage,
                            json!({}),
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
                        let frames = enc
                            .apply(0, vec![Event::TokenLogprobs(entries.clone())])
                            .unwrap();
                        assert_eq!(frames.len(), 1);
                        assert!(!frames[0].has_stream_text());
                        let frame_json: Value =
                            serde_json::from_str(&frames[0].clone().into_json_text()).unwrap();
                        assert_eq!(frame_json["choices"][0]["logprobs"], expected_logprobs);
                        if include_usage {
                            assert!(frame_json["usage"].is_null());
                        } else {
                            assert!(frame_json.get("usage").is_none());
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "manual release benchmark (--release -- --ignored --nocapture)"]
    fn bench_streaming_logprobs_100k_tokens() {
        use crate::execution::TokenLogprobs;
        use crate::server::inference::LogprobOptions;
        use crate::server::token_spans::ReturnedLogprob;
        use std::hint::black_box;
        use std::time::Instant;

        let pieces: Vec<String> = (0..32).map(|i| format!(" tok_{i}_value")).collect();
        let piece_refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
        let frontend = crate::server::output::tests::frontend(&piece_refs);
        const N: usize = 50_000;

        for top_k in [5usize, 20] {
            let options = LogprobOptions {
                top: top_k,
                token_ids: false,
                ids: vec![],
            };
            let samples: Vec<ReturnedLogprob> = (0..8u32)
                .map(|i| ReturnedLogprob {
                    value: TokenLogprobs {
                        token: i,
                        logprob: -0.15 - i as f32 * 0.05,
                        top: (0..top_k as u32)
                            .map(|k| ((i + k) & 31, -0.15 - k as f32 * 0.25))
                            .collect(),
                    },
                    start: i as usize * 8,
                    text_offset: i as usize * 8,
                    silent: false,
                })
                .collect();

            // Chat DOM vs Raw
            let t_cdom = Instant::now();
            let mut b_cdom = 0usize;
            for i in 0..N {
                let f = super::format(&samples[i & 7], &options, &frontend).unwrap();
                let v = super::chat(std::slice::from_ref(&f));
                let s = serde_json::to_string(&v).unwrap();
                b_cdom += black_box(s.len());
            }
            let cdom_ns = t_cdom.elapsed().as_nanos() as f64 / N as f64;

            let t_craw = Instant::now();
            let mut b_craw = 0usize;
            for i in 0..N {
                let mut buf = String::with_capacity(96 + top_k * 64);
                super::write_chat_json(
                    &mut buf,
                    std::slice::from_ref(&samples[i & 7]),
                    &options,
                    &frontend,
                )
                .unwrap();
                b_craw += black_box(buf.len());
            }
            let craw_ns = t_craw.elapsed().as_nanos() as f64 / N as f64;

            // Completions (legacy) DOM vs Raw
            let t_ldom = Instant::now();
            let mut b_ldom = 0usize;
            for i in 0..N {
                let f = super::format(&samples[i & 7], &options, &frontend).unwrap();
                let v = super::legacy(std::slice::from_ref(&f));
                let s = serde_json::to_string(&v).unwrap();
                b_ldom += black_box(s.len());
            }
            let ldom_ns = t_ldom.elapsed().as_nanos() as f64 / N as f64;

            let t_lraw = Instant::now();
            let mut b_lraw = 0usize;
            for i in 0..N {
                let mut buf = String::with_capacity(96 + top_k * 64);
                super::write_legacy_json(
                    &mut buf,
                    std::slice::from_ref(&samples[i & 7]),
                    &options,
                    &frontend,
                    0,
                )
                .unwrap();
                b_lraw += black_box(buf.len());
            }
            let lraw_ns = t_lraw.elapsed().as_nanos() as f64 / N as f64;

            assert_eq!(b_cdom, b_craw);
            assert_eq!(b_ldom, b_lraw);
            eprintln!(
                "BENCH streaming_logprobs top={top_k} (50k tokens): chat dom={cdom_ns:.1} -> raw={craw_ns:.1} ns/tok ({:.2}x) | legacy dom={ldom_ns:.1} -> raw={lraw_ns:.1} ns/tok ({:.2}x)",
                cdom_ns / craw_ns,
                ldom_ns / lraw_ns
            );
        }
    }
}
