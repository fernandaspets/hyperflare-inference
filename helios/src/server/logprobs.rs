/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use crate::{Result, frontend::Frontend};
use serde_json::{Value, json};
use std::borrow::Cow;

const DEC_DIGITS_STR: &str = "00010203040506070809\
    10111213141516171819\
    20212223242526272829\
    30313233343536373839\
    40414243444546474849\
    50515253545556575859\
    60616263646566676869\
    70717273747576777879\
    80818283848586878889\
    90919293949596979899";

const fn build_dec_pair_strs() -> [&'static str; 100] {
    let mut out = [""; 100];
    let mut rest = DEC_DIGITS_STR;
    let mut i = 0usize;
    while i < 100 {
        let (pair, next) = rest.split_at(2);
        out[i] = pair;
        rest = next;
        i += 1;
    }
    out
}

const DEC_PAIR_STRS: [&'static str; 100] = build_dec_pair_strs();

#[inline]
pub(in crate::server) fn push_u64(out: &mut String, mut n: u64) {
    if n < 10 {
        out.push((b'0' + n as u8) as char);
        return;
    }
    if n < 100 {
        out.push_str(DEC_PAIR_STRS[n as usize]);
        return;
    }
    if n < 10_000 {
        let hi = (n / 100) as usize;
        let lo = (n % 100) as usize;
        if hi >= 10 {
            out.push_str(DEC_PAIR_STRS[hi]);
        } else {
            out.push((b'0' + hi as u8) as char);
        }
        out.push_str(DEC_PAIR_STRS[lo]);
        return;
    }
    // Collect base-100 chunks (at most 10 for u64::MAX) and emit directly from static
    // `&'static str` digit pairs with zero runtime UTF-8 validation.
    let mut pairs = [0u8; 10];
    let mut len = 0usize;
    while n >= 100 {
        pairs[len] = (n % 100) as u8;
        n /= 100;
        len += 1;
    }
    if n >= 10 {
        out.push_str(DEC_PAIR_STRS[n as usize]);
    } else {
        out.push((b'0' + n as u8) as char);
    }
    while len > 0 {
        len -= 1;
        out.push_str(DEC_PAIR_STRS[pairs[len] as usize]);
    }
}

#[inline]
fn u32_to_string(n: u32) -> String {
    if n < 256 {
        return U8_STR_TABLES.0[n as usize].to_owned();
    }
    let mut s = String::with_capacity(10);
    push_u64(&mut s, u64::from(n));
    s
}

#[inline]
fn token_id_label(id: u32) -> String {
    let mut s = String::with_capacity(19);
    s.push_str("token_id:");
    push_u64(&mut s, u64::from(id));
    s
}

/// Finds the first byte in `bytes` that requires RFC 8259 JSON string escaping
/// (`< 0x20`, `'"'`, or `'\\'`), scanning 8 bytes per word in safe Rust.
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
        // Invariant: in each term, a lane borrows into a higher lane only when that lower
        // lane itself sets its own 0x80 bit, so `hit == 0` iff none of the 8 bytes needs
        // escaping and `hit.trailing_zeros() >> 3` always names the exact lowest matching lane.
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

/// Appends a JSON-quoted string matching `serde_json::ser::CompactFormatter` byte for byte.
#[inline]
pub(in crate::server) fn push_json_string(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let Some(mut i) = find_json_escape_byte(bytes) else {
        if bytes.len() >= 32 {
            out.reserve(s.len() + 2);
        }
        out.push('"');
        out.push_str(s);
        out.push('"');
        return;
    };
    if bytes.len() >= 32 {
        out.reserve(s.len() + 8);
    }
    out.push('"');
    let mut start = 0usize;
    loop {
        if start < i {
            out.push_str(&s[start..i]);
        }
        let b = bytes[i];
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            0x08 => out.push_str("\\b"),
            0x0c => out.push_str("\\f"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            _ => {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                let seq = [
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX[(b >> 4) as usize],
                    HEX[(b & 0x0f) as usize],
                ];
                out.push_str(std::str::from_utf8(&seq).expect("ASCII hex escape"));
            }
        }
        start = i + 1;
        if start >= bytes.len() {
            break;
        }
        let Some(rel) = find_json_escape_byte(&bytes[start..]) else {
            out.push_str(&s[start..]);
            break;
        };
        i = start + rel;
    }
    out.push('"');
}

const fn build_u8_comma_table() -> ([u8; 256 * 4], [u8; 256]) {
    let mut buf = [b'0'; 256 * 4];
    let mut lens = [0u8; 256];
    let mut v = 0usize;
    while v < 256 {
        let base = v * 4;
        buf[base] = b',';
        if v >= 100 {
            buf[base + 1] = b'0' + (v / 100) as u8;
            buf[base + 2] = b'0' + ((v / 10) % 10) as u8;
            buf[base + 3] = b'0' + (v % 10) as u8;
            lens[v] = 4;
        } else if v >= 10 {
            buf[base + 1] = b'0' + (v / 10) as u8;
            buf[base + 2] = b'0' + (v % 10) as u8;
            lens[v] = 3;
        } else {
            buf[base + 1] = b'0' + v as u8;
            lens[v] = 2;
        }
        v += 1;
    }
    (buf, lens)
}

const U8_COMMA_BYTES: ([u8; 256 * 4], [u8; 256]) = build_u8_comma_table();
const U8_COMMA_STR: &str = match std::str::from_utf8(&U8_COMMA_BYTES.0) {
    Ok(s) => s,
    Err(_) => unreachable!(),
};

const fn build_u8_str_tables() -> ([&'static str; 256], [&'static str; 256]) {
    let mut plain = [""; 256];
    let mut with_comma = [""; 256];
    let mut rest = U8_COMMA_STR;
    let mut v = 0usize;
    while v < 256 {
        let (slot, next) = rest.split_at(4);
        let len = U8_COMMA_BYTES.1[v] as usize;
        let (wc, _) = slot.split_at(len);
        let (_, p) = wc.split_at(1);
        plain[v] = p;
        with_comma[v] = wc;
        rest = next;
        v += 1;
    }
    (plain, with_comma)
}

const U8_STR_TABLES: ([&'static str; 256], [&'static str; 256]) = build_u8_str_tables();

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
    if let Some((&first, rest)) = bytes.split_first() {
        out.push_str(U8_STR_TABLES.0[first as usize]);
        for &b in rest {
            out.push_str(U8_STR_TABLES.1[b as usize]);
        }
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
    let top_hint: usize = if options.ids.is_empty() {
        entries
            .iter()
            .map(|e| e.value.top.len().min(options.top))
            .sum()
    } else {
        entries.iter().map(|e| e.value.top.len()).sum()
    };
    out.reserve(
        16usize
            .saturating_add(entries.len().saturating_mul(64))
            .saturating_add(top_hint.saturating_mul(56)),
    );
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
    const INLINE_TOP: usize = 8;
    let top_hint: usize = if options.ids.is_empty() {
        entries
            .iter()
            .map(|e| e.value.top.len().min(options.top))
            .sum()
    } else {
        entries.iter().map(|e| e.value.top.len()).sum()
    };
    out.reserve(
        64usize
            .saturating_add(entries.len().saturating_mul(48))
            .saturating_add(top_hint.saturating_mul(24)),
    );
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
    let mut overflow_ids: Vec<u32> = Vec::new();
    let mut overflow_labels: Vec<Cow<'_, str>> = Vec::new();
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
            let mut inline_ids = [0u32; INLINE_TOP];
            let mut inline_len = 0usize;
            overflow_ids.clear();
            for &(id, lp) in entry.value.top.iter().take(top) {
                let _ = frontend.token_bytes(id)?;
                if inline_ids[..inline_len].contains(&id) || overflow_ids.contains(&id) {
                    continue;
                }
                if inline_len < INLINE_TOP {
                    inline_ids[inline_len] = id;
                    inline_len += 1;
                } else {
                    overflow_ids.push(id);
                }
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
            let mut inline_labels: [Option<Cow<'_, str>>; INLINE_TOP] = Default::default();
            let mut inline_len = 0usize;
            overflow_labels.clear();
            for &(id, lp) in entry.value.top.iter().take(top) {
                let bytes = frontend.token_bytes(id)?;
                let label = String::from_utf8_lossy(bytes);
                let seen = inline_labels[..inline_len]
                    .iter()
                    .any(|prev| prev.as_deref() == Some(label.as_ref()))
                    || overflow_labels
                        .iter()
                        .any(|prev| prev.as_ref() == label.as_ref());
                if seen {
                    continue;
                }
                if wrote != 0 {
                    out.push(',');
                }
                push_json_string(out, label.as_ref());
                out.push(':');
                push_f32_json(out, lp);
                if inline_len < INLINE_TOP {
                    inline_labels[inline_len] = Some(label);
                    inline_len += 1;
                } else {
                    overflow_labels.push(label);
                }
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

#[inline]
fn f32_to_json_value(lp: f32) -> Value {
    let clamped = if lp.is_finite() { lp } else { -9999.0 };
    serde_json::Number::from_f64(f64::from(clamped))
        .map(Value::Number)
        .unwrap_or(Value::Null)
}

#[inline]
fn prompt_entry_value(lp: f32, rank: u64, decoded: String) -> Value {
    let mut entry = serde_json::Map::with_capacity(3);
    entry.insert("logprob".to_owned(), f32_to_json_value(lp));
    entry.insert("rank".to_owned(), Value::from(rank));
    entry.insert("decoded_token".to_owned(), Value::String(decoded));
    Value::Object(entry)
}

pub(super) fn prompt(
    tokens: &[u32],
    values: &[Option<crate::execution::PromptLogprobs>],
    top: usize,
    token_ids: bool,
    frontend: &Frontend,
    offset: &mut usize,
    echo: bool,
) -> Result<(Vec<Value>, Value)> {
    if tokens.len() != values.len() {
        return Err("prompt logprob token count mismatch".into());
    }
    let mut dictionaries = Vec::with_capacity(tokens.len());
    let echo_cap = if echo { tokens.len() } else { 0 };
    let mut texts = Vec::with_capacity(echo_cap);
    let mut probabilities = Vec::with_capacity(echo_cap);
    let mut alternatives = Vec::with_capacity(echo_cap);
    let mut offsets = Vec::with_capacity(echo_cap);

    let text = |id| -> Result<String> {
        Ok(String::from_utf8_lossy(frontend.token_bytes(id)?).into_owned())
    };
    let displayed = |id, decoded: &str| {
        if token_ids {
            token_id_label(id)
        } else {
            decoded.to_owned()
        }
    };

    for (&token, value) in tokens.iter().zip(values) {
        let Some(value) = value else {
            if echo {
                let shown = if token_ids {
                    token_id_label(token)
                } else {
                    text(token).unwrap_or_default()
                };
                let char_count = if shown.is_ascii() {
                    shown.len()
                } else {
                    shown.chars().count()
                };
                texts.push(Value::String(shown));
                offsets.push(Value::from(*offset));
                *offset += char_count;
                probabilities.push(Value::Null);
                alternatives.push(Value::Null);
            }
            dictionaries.push(Value::Null);
            continue;
        };

        let mut actual_decoded = Some(text(token)?);
        let shown = if echo {
            let s = displayed(token, actual_decoded.as_deref().unwrap());
            let char_count = if s.is_ascii() {
                s.len()
            } else {
                s.chars().count()
            };
            texts.push(Value::String(s.clone()));
            offsets.push(Value::from(*offset));
            *offset += char_count;
            Some(s)
        } else {
            None
        };

        let top_n = value.value.top.len().min(top);
        let mut dictionary = serde_json::Map::with_capacity(top_n + 1);
        let mut legacy = if echo {
            serde_json::Map::with_capacity(top_n + 1)
        } else {
            serde_json::Map::new()
        };
        let mut rank = 1usize;
        for (index, &(id, lp)) in value.value.top.iter().take(top).enumerate() {
            if index > 0 && lp < value.value.top[index - 1].1 {
                rank = index + 1;
            }
            if id == token {
                if let Some(ref s) = shown
                    && !legacy.contains_key(s.as_str())
                {
                    legacy.insert(s.clone(), f32_to_json_value(lp));
                }
                if let Some(decoded) = actual_decoded.take() {
                    dictionary.insert(
                        u32_to_string(token),
                        prompt_entry_value(value.value.logprob, u64::from(value.rank), decoded),
                    );
                }
                continue;
            }
            let alt_decoded = text(id)?;
            if echo {
                let key = displayed(id, &alt_decoded);
                legacy.entry(key).or_insert_with(|| f32_to_json_value(lp));
            }
            dictionary.insert(
                u32_to_string(id),
                prompt_entry_value(lp, rank as u64, alt_decoded),
            );
        }
        if let Some(decoded) = actual_decoded {
            dictionary.insert(
                u32_to_string(token),
                prompt_entry_value(value.value.logprob, u64::from(value.rank), decoded),
            );
        }
        dictionaries.push(Value::Object(dictionary));
        if let Some(shown) = shown {
            let lp_val = f32_to_json_value(value.value.logprob);
            legacy.entry(shown).or_insert_with(|| lp_val.clone());
            probabilities.push(lp_val);
            alternatives.push(Value::Object(legacy));
        }
    }

    let mut legacy_obj = serde_json::Map::with_capacity(4);
    legacy_obj.insert("tokens".to_owned(), Value::Array(texts));
    legacy_obj.insert("token_logprobs".to_owned(), Value::Array(probabilities));
    legacy_obj.insert("top_logprobs".to_owned(), Value::Array(alternatives));
    legacy_obj.insert("text_offset".to_owned(), Value::Array(offsets));
    Ok((dictionaries, Value::Object(legacy_obj)))
}

pub(super) fn append_legacy(output: &mut Value, mut following: Value) {
    let out_obj = output.as_object_mut().unwrap();
    let next_obj = following.as_object_mut().unwrap();
    for key in ["tokens", "token_logprobs", "top_logprobs", "text_offset"] {
        let dst = out_obj.get_mut(key).and_then(Value::as_array_mut).unwrap();
        let Some(Value::Array(src)) = next_obj.remove(key) else {
            panic!("legacy logprobs field {key} must be an array");
        };
        if dst.is_empty() {
            *dst = src;
        } else {
            dst.extend(src);
        }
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

    /// True copied-binary release A/B benchmark for `push_json_string`, `push_u64`,
    /// `write_chat_json`, `write_legacy_json`, `append_legacy`, and `prompt`.
    /// Run with:
    /// `<test-binary> server::logprobs::tests::bench_logprobs_primitives_and_append --exact --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore = "manual release benchmark (--release -- --ignored --nocapture)"]
    fn bench_logprobs_primitives_and_append() {
        use crate::execution::{PromptLogprobs, TokenLogprobs};
        use crate::server::inference::LogprobOptions;
        use crate::server::token_spans::ReturnedLogprob;
        use std::hint::black_box;
        use std::time::Instant;

        // 1. `push_json_string` on 1 KiB clean prose chunks.
        let clean_1k = "The quick brown fox jumps over the lazy dog 0123456789 without quotes or control bytes. ".repeat(12);
        let mut buf = String::with_capacity(40 * 1024);
        const CLEAN_ITERS: usize = 80_000;
        let t0 = Instant::now();
        let mut clean_bytes = 0u64;
        for _ in 0..CLEAN_ITERS {
            buf.clear();
            super::push_json_string(&mut buf, black_box(&clean_1k));
            clean_bytes += buf.len() as u64;
        }
        let dt_clean_ms = t0.elapsed().as_secs_f64() * 1e3;

        // 2. `push_json_string` on 32 KiB Rust tool-argument strings.
        let mut code_32k = String::with_capacity(34 * 1024);
        for line in 0..380 {
            code_32k.push_str(&format!(
                "pub fn process_row_{line}(input: &str) -> Result<String> {{ let s = \"val\\\\{line}\"; Ok(format!(\"row={{input}}:{{s}}\")) }} // 東京\n"
            ));
        }
        const CODE_ITERS: usize = 3_000;
        let t1 = Instant::now();
        let mut code_bytes = 0u64;
        for _ in 0..CODE_ITERS {
            buf.clear();
            super::push_json_string(&mut buf, black_box(&code_32k));
            code_bytes += buf.len() as u64;
        }
        let dt_code_ms = t1.elapsed().as_secs_f64() * 1e3;

        // 3. `push_u64` across realistic 1-to-10-digit server counters.
        let nums: [u64; 16] = [
            0, 1, 7, 12, 64, 256, 1024, 4096, 32768, 129280, 131072, 1700000000, 1765612345,
            99999999, 42, 8192,
        ];
        const U64_ITERS: usize = 200_000;
        let t2 = Instant::now();
        let mut u64_bytes = 0u64;
        for _ in 0..U64_ITERS {
            buf.clear();
            for &n in &nums {
                super::push_u64(&mut buf, black_box(n));
                buf.push(',');
            }
            u64_bytes += buf.len() as u64;
        }
        let dt_u64_ms = t2.elapsed().as_secs_f64() * 1e3;

        // 4 & 5. `write_chat_json` and `write_legacy_json` (50k tokens, top=5).
        let pieces: Vec<String> = (0..32)
            .map(|i| match i % 4 {
                0 => format!(" tok_{i}_value"),
                1 => format!(" \"arg_{i}\""),
                2 => format!(" 東京_{i}"),
                _ => format!(" line_{i}\n"),
            })
            .collect();
        let piece_refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
        let frontend = crate::server::output::tests::frontend(&piece_refs);
        let options = LogprobOptions {
            top: 5,
            token_ids: false,
            ids: vec![],
        };
        let samples: Vec<ReturnedLogprob> = (0..8u32)
            .map(|i| ReturnedLogprob {
                value: TokenLogprobs {
                    token: i,
                    logprob: -0.15 - i as f32 * 0.05,
                    top: (0..5u32)
                        .map(|k| ((i + k) & 31, -0.15 - k as f32 * 0.25))
                        .collect(),
                },
                start: i as usize * 8,
                text_offset: i as usize * 8,
                silent: false,
            })
            .collect();
        const STREAM_N: usize = 50_000;
        let t3 = Instant::now();
        let mut chat_bytes = 0u64;
        for i in 0..STREAM_N {
            buf.clear();
            super::write_chat_json(
                &mut buf,
                std::slice::from_ref(&samples[i & 7]),
                &options,
                &frontend,
            )
            .unwrap();
            chat_bytes += black_box(buf.len()) as u64;
        }
        let dt_chat_ms = t3.elapsed().as_secs_f64() * 1e3;

        let t4 = Instant::now();
        let mut legacy_bytes = 0u64;
        for i in 0..STREAM_N {
            buf.clear();
            super::write_legacy_json(
                &mut buf,
                std::slice::from_ref(&samples[i & 7]),
                &options,
                &frontend,
                128,
            )
            .unwrap();
            legacy_bytes += black_box(buf.len()) as u64;
        }
        let dt_legacy_ms = t4.elapsed().as_secs_f64() * 1e3;

        // 6. `append_legacy` merging 4 chunks of 1,024 echoed prompt-logprob entries.
        let chunk_tokens: Vec<u32> = (0..1024u32).map(|i| i & 31).collect();
        let chunk_vals: Vec<Option<PromptLogprobs>> = (0..1024u32)
            .map(|i| {
                Some(PromptLogprobs {
                    value: TokenLogprobs {
                        token: i & 31,
                        logprob: -0.2,
                        top: (0..5u32).map(|k| ((i + k) & 31, -0.2 - k as f32 * 0.1)).collect(),
                    },
                    rank: 1,
                })
            })
            .collect();
        let mut off_tmp = 0usize;
        let (_, template_chunk) =
            super::prompt(&chunk_tokens, &chunk_vals, 5, false, &frontend, &mut off_tmp, true)
                .unwrap();

        const APPEND_ITERS: usize = 80;
        // Pre-clone owned chunks outside timed loop so only `append_legacy` itself is timed.
        let mut batches: Vec<Vec<Value>> = (0..APPEND_ITERS)
            .map(|_| (0..4).map(|_| template_chunk.clone()).collect())
            .collect();
        let t5 = Instant::now();
        let mut append_len = 0u64;
        for batch in &mut batches {
            let mut it = batch.drain(..);
            let mut acc = it.next().unwrap();
            for next in it {
                super::append_legacy(&mut acc, black_box(next));
            }
            append_len += acc["tokens"].as_array().unwrap().len() as u64;
        }
        let dt_append_ms = t5.elapsed().as_secs_f64() * 1e3;

        // 7. `prompt()` on 4,096 tokens (`echo = false`, sparse + dense prompt logprobs).
        let prompt_tokens: Vec<u32> = (0..4096u32).map(|i| i & 31).collect();
        let prompt_vals_sparse: Vec<Option<PromptLogprobs>> = (0..4096u32)
            .map(|i| {
                (i % 8 == 0).then(|| PromptLogprobs {
                    value: TokenLogprobs {
                        token: i & 31,
                        logprob: -0.2,
                        top: (0..5u32).map(|k| ((i + k) & 31, -0.2 - k as f32 * 0.1)).collect(),
                    },
                    rank: 1,
                })
            })
            .collect();
        const PROMPT_ITERS: usize = 40;
        let t6 = Instant::now();
        let mut prompt_chk = 0u64;
        for _ in 0..PROMPT_ITERS {
            let mut off = 0usize;
            let (dicts, _) = super::prompt(
                black_box(&prompt_tokens),
                black_box(&prompt_vals_sparse),
                5,
                false,
                &frontend,
                &mut off,
                false,
            )
            .unwrap();
            prompt_chk += dicts.len() as u64;
        }
        let dt_prompt_ms = t6.elapsed().as_secs_f64() * 1e3;

        eprintln!(
            "BENCH logprobs_all: json_clean1k={dt_clean_ms:.2}ms(b={clean_bytes}) \
            | json_code32k={dt_code_ms:.2}ms(b={code_bytes}) \
            | push_u64={dt_u64_ms:.2}ms(b={u64_bytes}) \
            | chat_raw50k={dt_chat_ms:.2}ms(b={chat_bytes}) \
            | legacy_raw50k={dt_legacy_ms:.2}ms(b={legacy_bytes}) \
            | append_legacy={dt_append_ms:.2}ms(n={append_len}) \
            | prompt_sparse={dt_prompt_ms:.2}ms(n={prompt_chk})"
        );
    }

    #[test]
    fn swar_push_json_string_and_numeric_luts_match_reference_exhaustively() {
        let mut out = String::new();

        // 1. `push_json_string` across all 128 ASCII chars + UTF-8 at every alignment 0..=16.
        let mut chars: Vec<char> = (0u8..=0x7f).map(char::from).collect();
        chars.extend(['é', 'λ', '東', '京', '｜', '🚀']);
        for &c in &chars {
            for pre in 0..=16 {
                let mut s = "a".repeat(pre);
                s.push(c);
                s.push_str("tail0123");
                out.clear();
                super::push_json_string(&mut out, &s);
                assert_eq!(out, serde_json::to_string(&s).unwrap(), "char={c:?} pre={pre}");
            }
        }
        // Adjacent SWAR borrow-boundary pairs in lanes 0..=8.
        let boundary = [
            '\x00', '\x01', '\x08', '\x0a', '\x1f', ' ', '"', '\\', '\x7f', 'é', '東',
        ];
        for &a in &boundary {
            for &b in &boundary {
                for pre in 0..=8 {
                    let mut s = "x".repeat(pre);
                    s.push(a);
                    s.push(b);
                    s.push_str("01234567");
                    out.clear();
                    super::push_json_string(&mut out, &s);
                    assert_eq!(out, serde_json::to_string(&s).unwrap(), "a={a:?} b={b:?} pre={pre}");
                }
            }
        }
        for len in 0..=65 {
            let s = &"AbcDef0123456789".repeat(5)[..len];
            out.clear();
            super::push_json_string(&mut out, s);
            assert_eq!(out, serde_json::to_string(s).unwrap(), "clean len={len}");
        }

        // 2. `push_u64` across 0..=1005, every power of 10 boundary, and u64::MAX.
        let mut nums: Vec<u64> = (0..=1005).collect();
        let mut p = 10u64;
        for _ in 1..=19 {
            nums.push(p - 1);
            nums.push(p);
            nums.push(p + 1);
            p = p.saturating_mul(10);
        }
        nums.push(u64::MAX);
        for n in nums {
            out.clear();
            super::push_u64(&mut out, n);
            assert_eq!(out, n.to_string(), "push_u64 mismatch for {n}");
        }

        // 3. `push_bytes_array_json` across all 256 bytes and lengths 0..=20 (stack + fallback).
        for b in 0u8..=255 {
            out.clear();
            super::push_bytes_array_json(&mut out, &[b]);
            assert_eq!(out, format!("[{b}]"));
        }
        for len in 0..=20 {
            let slice: Vec<u8> = (0..len).map(|i| ((i * 37) & 0xff) as u8).collect();
            out.clear();
            super::push_bytes_array_json(&mut out, &slice);
            assert_eq!(out, serde_json::to_string(&slice).unwrap(), "len={len}");
        }
    }

    #[test]
    fn write_legacy_json_inline_and_overflow_dedupe_match_dom() {
        use crate::execution::TokenLogprobs;
        use crate::server::inference::LogprobOptions;
        use crate::server::token_spans::ReturnedLogprob;

        // Include duplicate token text ("dup") at distinct token IDs (0 and 12) plus > 8 entries
        // to exercise both the inline stack dedupe (<= 8) and Vec overflow (> 8) paths.
        let pieces: Vec<String> = (0..20)
            .map(|i| if i == 12 { "dup".to_owned() } else if i == 0 { "dup".to_owned() } else { format!("t_{i}") })
            .collect();
        let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
        let frontend = crate::server::output::tests::frontend(&refs);

        let top_list: Vec<(u32, f32)> = vec![
            (0, -0.1),
            (1, -0.2),
            (2, -0.3),
            (1, -0.4), // duplicate id in inline range
            (3, -0.5),
            (4, -0.6),
            (5, -0.7),
            (6, -0.8),
            (7, -0.9),
            (8, -1.0),
            (9, -1.1),
            (10, -1.2),
            (12, -1.3), // duplicate label of id 0 in overflow range
            (9, -1.4),  // duplicate id in overflow range
            (11, -1.5),
        ];
        let entry = ReturnedLogprob {
            value: TokenLogprobs {
                token: 0,
                logprob: -0.1,
                top: top_list,
            },
            start: 0,
            text_offset: 5,
            silent: false,
        };

        for top in [1usize, 5, 8, 9, 15] {
            for token_ids in [false, true] {
                for ids in [vec![], vec![0u32, 1, 2]] {
                    let options = LogprobOptions {
                        top,
                        token_ids,
                        ids,
                    };
                    let formatted = super::format(&entry, &options, &frontend).unwrap();
                    let expected_chat = super::chat(std::slice::from_ref(&formatted));
                    let mut raw_chat = String::new();
                    super::write_chat_json(
                        &mut raw_chat,
                        std::slice::from_ref(&entry),
                        &options,
                        &frontend,
                    )
                    .unwrap();
                    let actual_chat: Value = serde_json::from_str(&raw_chat).unwrap();
                    assert_eq!(
                        actual_chat, expected_chat,
                        "write_chat_json mismatch for top={top} token_ids={token_ids} ids={:?}",
                        options.ids
                    );

                    let expected = super::legacy(std::slice::from_ref(&formatted));
                    let mut raw = String::new();
                    super::write_legacy_json(
                        &mut raw,
                        std::slice::from_ref(&entry),
                        &options,
                        &frontend,
                        0,
                    )
                    .unwrap();
                    let actual: Value = serde_json::from_str(&raw).unwrap();
                    assert_eq!(
                        actual, expected,
                        "write_legacy_json mismatch for top={top} token_ids={token_ids} ids={:?}",
                        options.ids
                    );
                }
            }
        }
    }

    #[test]
    fn prompt_and_append_legacy_match_reference_across_sparse_echo_and_token_ids() {
        use crate::execution::{PromptLogprobs, TokenLogprobs};

        // Frozen pre-optimization `prompt()` implementation for exact behavioral parity,
        // including `None`-slot lookup-error swallowing and `Some`-slot error propagation.
        fn frozen_base_prompt(
            tokens: &[u32],
            values: &[Option<PromptLogprobs>],
            top: usize,
            token_ids: bool,
            frontend: &crate::frontend::Frontend,
            offset: &mut usize,
            echo: bool,
        ) -> crate::Result<(Vec<Value>, Value)> {
            if tokens.len() != values.len() {
                return Err("prompt logprob token count mismatch".into());
            }
            let mut dictionaries = Vec::with_capacity(tokens.len());
            let (mut texts, mut probabilities, mut alternatives, mut offsets) =
                (vec![], vec![], vec![], vec![]);
            let text = |id| -> crate::Result<String> {
                Ok(String::from_utf8_lossy(frontend.token_bytes(id)?).into_owned())
            };
            let displayed = |id, decoded: &str| {
                if token_ids {
                    format!("token_id:{id}")
                } else {
                    decoded.to_owned()
                }
            };
            let number = |lp: f32| if lp.is_finite() { lp } else { -9999. };
            for (&token, value) in tokens.iter().zip(values) {
                let decoded = if value.is_none() {
                    text(token).unwrap_or_default()
                } else {
                    text(token)?
                };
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
                    dictionary.insert(
                        id.to_string(),
                        json!({"logprob":number(lp),"rank":rank,"decoded_token":decoded}),
                    );
                    if echo {
                        legacy
                            .entry(displayed(id, &decoded))
                            .or_insert_with(|| json!(number(lp)));
                    }
                }
                dictionary.insert(
                    token.to_string(),
                    json!({"logprob":number(value.value.logprob),"rank":value.rank,"decoded_token":decoded}),
                );
                dictionaries.push(Value::Object(dictionary));
                if echo {
                    legacy
                        .entry(shown)
                        .or_insert_with(|| json!(number(value.value.logprob)));
                    probabilities.push(json!(number(value.value.logprob)));
                    alternatives.push(Value::Object(legacy));
                }
            }
            Ok((
                dictionaries,
                json!({"tokens":texts,"token_logprobs":probabilities,
                    "top_logprobs":alternatives,"text_offset":offsets}),
            ))
        }

        let pieces = ["hello", " 東京", "\"quoted\"", "world"];
        let frontend = crate::server::output::tests::frontend(&pieces);

        // Cover: known None, unknown-token-id None (swallowed lookup error), token at top[0],
        // None, token in middle with distinct top lp + duplicate, token absent from top, and
        // non-finite logprob clamping.
        let tokens = [0u32, 999_999, 1, 2, 3, 1, 2];
        let values = [
            None,
            None,
            Some(PromptLogprobs {
                value: TokenLogprobs {
                    token: 1,
                    logprob: -0.25,
                    top: vec![(1, -0.25), (2, -0.25), (3, -1.5)],
                },
                rank: 1,
            }),
            None,
            Some(PromptLogprobs {
                value: TokenLogprobs {
                    token: 3,
                    logprob: f32::NEG_INFINITY,
                    top: vec![(0, -0.5), (3, -0.9), (3, -1.2), (1, -2.0)],
                },
                rank: 2,
            }),
            Some(PromptLogprobs {
                value: TokenLogprobs {
                    token: 1,
                    logprob: -0.75,
                    top: vec![(0, -0.1), (2, -0.4)],
                },
                rank: 3,
            }),
            Some(PromptLogprobs {
                value: TokenLogprobs {
                    token: 2,
                    logprob: -0.3,
                    top: vec![(0, -0.1), (2, -0.3), (1, -0.5)],
                },
                rank: 2,
            }),
        ];

        for echo in [false, true] {
            for token_ids in [false, true] {
                let mut off_ref = 0usize;
                let (dicts_ref, leg_ref) =
                    frozen_base_prompt(&tokens, &values, 4, token_ids, &frontend, &mut off_ref, echo)
                        .unwrap();
                let mut off_all = 0usize;
                let (dicts_all, leg_all) =
                    super::prompt(&tokens, &values, 4, token_ids, &frontend, &mut off_all, echo)
                        .unwrap();
                assert_eq!(off_all, off_ref);
                // Compare serialized JSON strings so `serde_json` preserve_order key ordering is checked verbatim.
                assert_eq!(
                    serde_json::to_string(&dicts_all).unwrap(),
                    serde_json::to_string(&dicts_ref).unwrap(),
                    "prompt dicts mismatch for echo={echo} token_ids={token_ids}"
                );
                assert_eq!(
                    serde_json::to_string(&leg_all).unwrap(),
                    serde_json::to_string(&leg_ref).unwrap(),
                    "prompt legacy mismatch for echo={echo} token_ids={token_ids}"
                );

                // Unknown token ID in a `Some` slot must still fail with an error in both base and head.
                let bad_tokens = [999_999u32];
                let bad_values = [Some(PromptLogprobs {
                    value: TokenLogprobs {
                        token: 999_999,
                        logprob: -0.5,
                        top: vec![],
                    },
                    rank: 1,
                })];
                let mut off_bad_ref = 0usize;
                let mut off_bad_head = 0usize;
                assert!(
                    frozen_base_prompt(
                        &bad_tokens,
                        &bad_values,
                        4,
                        token_ids,
                        &frontend,
                        &mut off_bad_ref,
                        echo
                    )
                    .is_err()
                );
                assert!(
                    super::prompt(
                        &bad_tokens,
                        &bad_values,
                        4,
                        token_ids,
                        &frontend,
                        &mut off_bad_head,
                        echo
                    )
                    .is_err()
                );

                let mut off_split = 0usize;
                let (mut dicts_a, mut leg_a) = super::prompt(
                    &tokens[..4],
                    &values[..4],
                    4,
                    token_ids,
                    &frontend,
                    &mut off_split,
                    echo,
                )
                .unwrap();
                let (dicts_b, leg_b) = super::prompt(
                    &tokens[4..],
                    &values[4..],
                    4,
                    token_ids,
                    &frontend,
                    &mut off_split,
                    echo,
                )
                .unwrap();
                dicts_a.extend(dicts_b);
                super::append_legacy(&mut leg_a, leg_b);
                assert_eq!(off_split, off_all);
                assert_eq!(
                    serde_json::to_string(&dicts_a).unwrap(),
                    serde_json::to_string(&dicts_all).unwrap()
                );
                assert_eq!(
                    serde_json::to_string(&leg_a).unwrap(),
                    serde_json::to_string(&leg_all).unwrap()
                );

                // Also verify appending into an empty initial legacy container.
                let mut empty = json!({"tokens":[],"token_logprobs":[],"top_logprobs":[],"text_offset":[]});
                super::append_legacy(&mut empty, leg_all.clone());
                assert_eq!(
                    serde_json::to_string(&empty).unwrap(),
                    serde_json::to_string(&leg_all).unwrap()
                );
            }
        }
    }
}
