/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::borrow::Cow;
use std::fmt::Write;

#[cfg(test)]
use minijinja::value::{Kwargs, ViaDeserialize};
#[cfg(test)]
use minijinja::{Error, ErrorKind, Value};
use serde_json::Value as Json;

pub(super) struct Formatting<'a> {
    pub(super) ascii: bool,
    pub(super) indent: Option<Cow<'a, str>>,
    pub(super) item_separator: &'a str,
    pub(super) key_separator: &'a str,
    pub(super) sort_keys: bool,
}

#[cfg(test)]
#[allow(dead_code)]
pub(super) fn format_json_hinted(
    value: &Json,
    kwargs: &serde_json::Map<String, Json>,
    hints: &[(&str, Vec<usize>)],
) -> Result<(String, Vec<usize>), String> {
    let indent = match kwargs.get("indent") {
        None | Some(Json::Null) => None,
        Some(Json::String(s)) => Some(Cow::Borrowed(s.as_str())),
        Some(v) => Some(Cow::Owned(
            " ".repeat(
                usize::try_from(
                    v.as_i64()
                        .ok_or("indent must be an integer or string")?
                        .max(0),
                )
                .map_err(|_| "indent is too large")?,
            ),
        )),
    };
    let (item_separator, key_separator) = match kwargs.get("separators") {
        None => (if indent.is_some() { "," } else { ", " }, ": "),
        Some(Json::Array(v)) if v.len() == 2 => (
            v[0].as_str().ok_or("invalid separators")?,
            v[1].as_str().ok_or("invalid separators")?,
        ),
        _ => return Err("invalid separators".into()),
    };
    for key in kwargs.keys() {
        if !matches!(
            key.as_str(),
            "indent" | "separators" | "ensure_ascii" | "sort_keys"
        ) {
            return Err(format!("unknown keyword argument {key}"));
        }
    }
    let formatting = Formatting {
        ascii: kwargs
            .get("ensure_ascii")
            .and_then(Json::as_bool)
            .unwrap_or(false),
        indent,
        item_separator,
        key_separator,
        sort_keys: kwargs
            .get("sort_keys")
            .and_then(Json::as_bool)
            .unwrap_or(false),
    };
    let mut output = String::new();
    let mut positions = Vec::new();
    formatting.write(value, 0, &mut output, hints, &mut positions);
    Ok((output, positions))
}

#[cfg(test)]
fn invalid(message: &str) -> Error {
    Error::new(ErrorKind::InvalidOperation, message.to_owned())
}

#[cfg(test)]
pub(super) fn tojson(
    ViaDeserialize(value): ViaDeserialize<Json>,
    kwargs: Kwargs,
) -> Result<String, Error> {
    let indent = kwargs.get::<Option<Value>>("indent")?;
    let indent = match indent {
        None => None,
        Some(value) if value.is_none() => None,
        Some(value) if value.as_str().is_some() => Some(value.as_str().unwrap().to_owned()),
        Some(value) => {
            let width = value
                .as_i64()
                .ok_or_else(|| invalid("indent must be an integer or string"))?;
            let width =
                usize::try_from(width.max(0)).map_err(|_| invalid("indent is too large"))?;
            Some(" ".repeat(width))
        }
    };
    let separators = kwargs.get::<Option<ViaDeserialize<(String, String)>>>("separators")?;
    let (item_separator, key_separator) = match separators {
        Some(value) => value.0,
        None => (
            if indent.is_some() { "," } else { ", " }.into(),
            ": ".into(),
        ),
    };
    let formatting = Formatting {
        ascii: kwargs.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false),
        indent: indent.map(Cow::Owned),
        item_separator: item_separator.as_str(),
        key_separator: key_separator.as_str(),
        sort_keys: kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false),
    };
    kwargs.assert_all_used()?;
    let mut output = String::new();
    formatting.write(&value, 0, &mut output, &[], &mut Vec::new());
    Ok(output)
}

/// Appends a JSON-quoted string directly to `output` without allocating a
/// temporary `serde_json::to_string` buffer.
pub(super) fn write_json_string(value: &str, ascii: bool, output: &mut String) {
    output.push('"');
    let bytes = value.as_bytes();
    let mut start = 0usize;
    if !ascii {
        for (i, &b) in bytes.iter().enumerate() {
            let esc = match b {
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
                output.push_str(&value[start..i]);
            }
            if let Some(s) = esc {
                output.push_str(s);
            } else {
                let _ = write!(output, "\\u{b:04x}");
            }
            start = i + 1;
        }
        if start < bytes.len() {
            output.push_str(&value[start..]);
        }
    } else {
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if (0x20..=0x7e).contains(&b) && b != b'"' && b != b'\\' {
                i += 1;
                continue;
            }
            if start < i {
                output.push_str(&value[start..i]);
            }
            if b < 0x80 {
                match b {
                    b'"' => output.push_str("\\\""),
                    b'\\' => output.push_str("\\\\"),
                    0x08 => output.push_str("\\b"),
                    0x0c => output.push_str("\\f"),
                    b'\n' => output.push_str("\\n"),
                    b'\r' => output.push_str("\\r"),
                    b'\t' => output.push_str("\\t"),
                    _ => {
                        let _ = write!(output, "\\u{b:04x}");
                    }
                }
                i += 1;
            } else {
                let ch = value[i..].chars().next().unwrap();
                for unit in ch.encode_utf16(&mut [0; 2]) {
                    let _ = write!(output, "\\u{unit:04x}");
                }
                i += ch.len_utf8();
            }
            start = i;
        }
        if start < bytes.len() {
            output.push_str(&value[start..]);
        }
    }
    output.push('"');
}

/// Byte length that [`write_json_string`] writes for `value`, including both
/// surrounding quotes.
pub(super) fn escaped_json_string_len(value: &str, ascii: bool) -> usize {
    let mut len = 2usize; // opening and closing quotes
    let bytes = value.as_bytes();
    if !ascii {
        for &b in bytes {
            len += match b {
                b'"' | b'\\' | 0x08 | 0x0c | b'\n' | b'\r' | b'\t' => 2,
                0x00..=0x1f => 6,
                _ => 1,
            };
        }
    } else {
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if b < 0x80 {
                len += match b {
                    b'"' | b'\\' | 0x08 | 0x0c | b'\n' | b'\r' | b'\t' => 2,
                    0x00..=0x1f | 0x7f => 6,
                    _ => 1,
                };
                i += 1;
            } else {
                let ch = value[i..].chars().next().unwrap();
                len += ch.len_utf16() * 6;
                i += ch.len_utf8();
            }
        }
    }
    len
}

impl Formatting<'_> {
    pub(super) fn newline(&self, depth: usize, output: &mut String) {
        if let Some(indent) = &self.indent {
            output.push('\n');
            for _ in 0..depth {
                output.push_str(indent);
            }
        }
    }

    #[inline]
    pub(super) fn string(&self, value: &str, output: &mut String) {
        write_json_string(value, self.ascii, output);
    }

    pub(super) fn write_json_array(
        &self,
        values: &[Json],
        depth: usize,
        output: &mut String,
        hints: &[(&str, Vec<usize>)],
        positions: &mut Vec<usize>,
    ) {
        output.push('[');
        for (index, value) in values.iter().enumerate() {
            if index != 0 {
                output.push_str(self.item_separator);
            }
            self.newline(depth + 1, output);
            self.write(value, depth + 1, output, hints, positions);
        }
        if !values.is_empty() {
            self.newline(depth, output);
        }
        output.push(']');
    }

    pub(super) fn write_json_object(
        &self,
        values: &serde_json::Map<String, Json>,
        depth: usize,
        output: &mut String,
        hints: &[(&str, Vec<usize>)],
        positions: &mut Vec<usize>,
    ) {
        output.push('{');
        if self.sort_keys {
            let mut entries: Vec<_> = values.iter().collect();
            entries.sort_by(|left, right| left.0.cmp(right.0));
            for (index, (key, value)) in entries.into_iter().enumerate() {
                if index != 0 {
                    output.push_str(self.item_separator);
                }
                self.newline(depth + 1, output);
                self.string(key, output);
                output.push_str(self.key_separator);
                self.write(value, depth + 1, output, hints, positions);
            }
        } else {
            for (index, (key, value)) in values.iter().enumerate() {
                if index != 0 {
                    output.push_str(self.item_separator);
                }
                self.newline(depth + 1, output);
                self.string(key, output);
                output.push_str(self.key_separator);
                self.write(value, depth + 1, output, hints, positions);
            }
        }
        if !values.is_empty() {
            self.newline(depth, output);
        }
        output.push('}');
    }

    pub(super) fn write(
        &self,
        value: &Json,
        depth: usize,
        output: &mut String,
        hints: &[(&str, Vec<usize>)],
        positions: &mut Vec<usize>,
    ) {
        match value {
            Json::Null => output.push_str("null"),
            Json::Bool(true) => output.push_str("true"),
            Json::Bool(false) => output.push_str("false"),
            Json::Number(number) if number.is_f64() => {
                write_python_float(number.as_f64().unwrap(), output)
            }
            Json::Number(number) => {
                write!(output, "{number}").expect("writing to a string succeeds")
            }
            Json::String(value) => {
                let start = output.len();
                self.string(value, output);
                if !hints.is_empty() {
                    for (_, ends) in hints
                        .iter()
                        .filter(|(text, _)| std::ptr::eq(*text, value.as_str()))
                    {
                        for &end in ends {
                            positions.push(
                                start + escaped_json_string_len(&value[..end], self.ascii) - 1,
                            );
                        }
                    }
                }
            }
            Json::Array(values) => self.write_json_array(values, depth, output, hints, positions),
            Json::Object(values) => self.write_json_object(values, depth, output, hints, positions),
        }
    }
}

pub(super) fn write_python_float(value: f64, output: &mut String) {
    let negative = value.is_sign_negative();
    if value == 0.0 {
        output.push_str(if negative { "-0.0" } else { "0.0" });
        return;
    }
    let mut buffer = ryu::Buffer::new();
    let text = buffer.format_finite(value.abs());
    let (mantissa, exponent) = text
        .split_once('e')
        .map_or((text, 0), |(m, e)| (m, e.parse::<i32>().unwrap()));
    let decimal = mantissa.find('.').unwrap_or(mantissa.len()) as i32;
    let mut digits = [0u8; 32];
    let mut len = 0usize;
    for &b in mantissa.as_bytes() {
        if b != b'.' {
            digits[len] = b;
            len += 1;
        }
    }
    let leading = digits[..len].iter().take_while(|&&b| b == b'0').count();
    let exponent = exponent + decimal - leading as i32 - 1;
    let mut end = len;
    while end > leading && digits[end - 1] == b'0' {
        end -= 1;
    }
    let sig = std::str::from_utf8(&digits[leading..end]).expect("ryu emits ASCII digits");
    if negative {
        output.push('-');
    }
    if !(-4..16).contains(&exponent) {
        output.push_str(&sig[..1]);
        if sig.len() > 1 {
            output.push('.');
            output.push_str(&sig[1..]);
        }
        let _ = write!(output, "e{exponent:+03}");
    } else if exponent < 0 {
        output.push_str("0.");
        for _ in 0..(-exponent - 1) as usize {
            output.push('0');
        }
        output.push_str(sig);
    } else {
        let point = (exponent + 1) as usize;
        if point >= sig.len() {
            output.push_str(sig);
            for _ in 0..(point - sig.len()) {
                output.push('0');
            }
            output.push_str(".0");
        } else {
            output.push_str(&sig[..point]);
            output.push('.');
            output.push_str(&sig[point..]);
        }
    }
}

#[cfg(test)]
pub(super) fn python_float(value: f64) -> String {
    let mut out = String::with_capacity(24);
    write_python_float(value, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use minijinja::Environment;
    use serde_json::json;

    #[test]
    fn python_number_spelling_keeps_precision_and_exponent_conventions() {
        for (value, expected) in [
            (1e-6, "1e-06"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (0.0001, "0.0001"),
            (-0.0, "-0.0"),
            (123.125, "123.125"),
        ] {
            assert_eq!(python_float(value), expected);
        }
    }

    #[test]
    fn hf_json_preserves_object_order_unicode_and_python_spacing() {
        let mut environment = Environment::new();
        environment.add_filter("tojson", tojson);
        let value = json!({"z": "<é>😀", "a": [1e-6, false, null]});
        assert_eq!(
            environment
                .render_str("{{ value|tojson }}", json!({"value": value}))
                .unwrap(),
            "{\"z\": \"<é>😀\", \"a\": [1e-06, false, null]}"
        );
        assert_eq!(
            environment
                .render_str(
                    "{{ value|tojson(ensure_ascii=true, sort_keys=true, separators=[',', ':']) }}",
                    json!({"value": value})
                )
                .unwrap(),
            "{\"a\":[1e-06,false,null],\"z\":\"<\\u00e9>\\ud83d\\ude00\"}"
        );
    }

    #[test]
    fn hf_json_indent_and_custom_separators() {
        let mut environment = Environment::new();
        environment.add_filter("tojson", tojson);
        assert_eq!(
            environment
                .render_str(
                    "{{ value|tojson(indent=2) }}",
                    json!({"value": [1, {"x": 2}]})
                )
                .unwrap(),
            "[\n  1,\n  {\n    \"x\": 2\n  }\n]"
        );
    }

    #[test]
    fn write_json_string_and_len_match_serde_json_across_all_ascii_and_unicode() {
        let mut all_ascii = String::new();
        for b in 0u8..=0x7f {
            all_ascii.push(b as char);
        }
        let samples = [
            "",
            "plain ascii 123",
            "\"quotes\" \\slashes\\ \n\r\t\u{08}\u{0c}\u{00}\u{1f}\u{7f}",
            &all_ascii,
            "<é>😀 日本語 \u{7f} \"a\\b\" \u{10ffff}",
        ];
        for sample in samples {
            for ascii in [false, true] {
                let mut got = String::new();
                write_json_string(sample, ascii, &mut got);
                let mut expected = serde_json::to_string(sample).unwrap();
                if ascii {
                    let mut escaped = String::new();
                    for ch in expected.chars() {
                        if ch <= '\u{7e}' {
                            escaped.push(ch);
                        } else {
                            for unit in ch.encode_utf16(&mut [0; 2]) {
                                write!(escaped, "\\u{unit:04x}").unwrap();
                            }
                        }
                    }
                    expected = escaped;
                }
                assert_eq!(got, expected, "sample={sample:?} ascii={ascii}");
                assert_eq!(
                    escaped_json_string_len(sample, ascii),
                    expected.len(),
                    "len mismatch sample={sample:?} ascii={ascii}"
                );
            }
        }
    }
}
