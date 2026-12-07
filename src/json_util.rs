use std::collections::BTreeMap;
use std::fmt::Write;

use num_bigint::BigInt;
use serde_json::Value;

use crate::error::{Result, RvcsError};

/// Encode a `serde_json::Value` identically to Python's
/// `json.dumps(value, sort_keys=True, separators=(",", ":"))` (which has `ensure_ascii=True`).
pub fn encoded(value: &Value) -> Vec<u8> {
    let mut out = String::new();
    write_canonical(&mut out, value);
    out.into_bytes()
}

/// Format a `serde_json::Value` with 2-space indentation, preserving object key order
/// as stored in `serde_json::Map` (matching `json.dumps(..., indent=2)` when `ensure_ascii=True`).
pub fn pretty_ascii(value: &Value) -> String {
    let mut out = String::new();
    write_pretty(&mut out, value, 0);
    out
}

fn write_canonical(out: &mut String, value: &Value) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => write_python_json_str(out, s),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(out, item);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            for (i, key) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_python_json_str(out, key);
                out.push(':');
                write_canonical(out, &map[*key]);
            }
            out.push('}');
        }
    }
}

fn write_pretty(out: &mut String, value: &Value, indent: usize) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => write_python_json_str(out, s),
        Value::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push_str("[\n");
            let next = indent + 2;
            for (i, item) in items.iter().enumerate() {
                for _ in 0..next {
                    out.push(' ');
                }
                write_pretty(out, item, next);
                if i + 1 < items.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            for _ in 0..indent {
                out.push(' ');
            }
            out.push(']');
        }
        Value::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push_str("{\n");
            let next = indent + 2;
            let len = map.len();
            for (i, (key, val)) in map.iter().enumerate() {
                for _ in 0..next {
                    out.push(' ');
                }
                write_python_json_str(out, key);
                out.push_str(": ");
                write_pretty(out, val, next);
                if i + 1 < len {
                    out.push(',');
                }
                out.push('\n');
            }
            for _ in 0..indent {
                out.push(' ');
            }
            out.push('}');
        }
    }
}

pub fn write_python_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if (c as u32) <= 0x7e => {
                out.push(c);
            }
            c => {
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    let _ = write!(out, "\\u{:04x}", unit);
                }
            }
        }
    }
    out.push('"');
}

/// Exact JSON value tree preserving integer vs float distinction, arbitrary-precision decimal text,
/// and rejecting duplicate object keys and non-finite constants (`NaN`, `Infinity`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StrictJson {
    Null,
    Bool(bool),
    Int(BigInt),
    Decimal(String),
    Str(String),
    Array(Vec<StrictJson>),
    Object(BTreeMap<String, StrictJson>),
}

impl StrictJson {
    pub fn as_object(&self) -> Option<&BTreeMap<String, StrictJson>> {
        if let Self::Object(m) = self {
            Some(m)
        } else {
            None
        }
    }

    pub fn as_array(&self) -> Option<&[StrictJson]> {
        if let Self::Array(a) = self {
            Some(a)
        } else {
            None
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        if let Self::Str(s) = self {
            Some(s)
        } else {
            None
        }
    }

    pub fn as_exact_i64(&self) -> Option<i64> {
        if let Self::Int(n) = self {
            n.try_into().ok()
        } else {
            None
        }
    }

    pub fn as_exact_u64(&self) -> Option<u64> {
        if let Self::Int(n) = self {
            n.try_into().ok()
        } else {
            None
        }
    }
}

pub fn parse_strict_json(bytes: &[u8], dup_error: &str) -> Result<StrictJson> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| RvcsError::msg("expected UTF-8 JSON artifact"))?;
    // Strip UTF-8 BOM if present, matching Python json.loads(bytes).
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut p = Parser {
        src: text.as_bytes(),
        text,
        pos: 0,
        dup_error,
    };
    let val = p.parse_value(0)?;
    p.skip_ws();
    if p.pos != p.src.len() {
        return Err(RvcsError::msg("trailing data in JSON artifact"));
    }
    Ok(val)
}

struct Parser<'a> {
    src: &'a [u8],
    text: &'a str,
    pos: usize,
    dup_error: &'a str,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.src.len() {
            match self.src[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn parse_value(&mut self, depth: usize) -> Result<StrictJson> {
        if depth > 512 {
            return Err(RvcsError::msg("JSON nesting exceeded recursion limit"));
        }
        self.skip_ws();
        match self.peek() {
            None => Err(RvcsError::msg("unexpected end of JSON input")),
            Some(b'n') => {
                self.expect_bytes(b"null")?;
                Ok(StrictJson::Null)
            }
            Some(b't') => {
                self.expect_bytes(b"true")?;
                Ok(StrictJson::Bool(true))
            }
            Some(b'f') => {
                self.expect_bytes(b"false")?;
                Ok(StrictJson::Bool(false))
            }
            Some(b'"') => self.parse_string().map(StrictJson::Str),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(b'N') if self.src[self.pos..].starts_with(b"NaN") => {
                Err(RvcsError::msg("nonfinite JSON number: NaN"))
            }
            Some(b'I') if self.src[self.pos..].starts_with(b"Infinity") => {
                Err(RvcsError::msg("nonfinite JSON number: Infinity"))
            }
            Some(_) => Err(RvcsError::msg("invalid JSON syntax")),
        }
    }

    fn expect_bytes(&mut self, expected: &[u8]) -> Result<()> {
        if self.src[self.pos..].starts_with(expected) {
            self.pos += expected.len();
            Ok(())
        } else {
            Err(RvcsError::msg("invalid JSON literal"))
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<StrictJson> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(StrictJson::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(StrictJson::Array(items));
                }
                _ => return Err(RvcsError::msg("expected ',' or ']' in JSON array")),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<StrictJson> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(StrictJson::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(RvcsError::msg("expected string key in JSON object"));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(RvcsError::msg("expected ':' after key in JSON object"));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            if map.insert(key, val).is_some() {
                return Err(RvcsError::msg(self.dup_error));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(StrictJson::Object(map));
                }
                _ => return Err(RvcsError::msg("expected ',' or '}' in JSON object")),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String> {
        self.pos += 1; // '"'
        let mut out = String::new();
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .src
                    .get(self.pos)
                    .ok_or_else(|| RvcsError::msg("unterminated escape in JSON string"))?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hi = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&hi) {
                            if self.src.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(RvcsError::msg("unpaired UTF-16 surrogate in JSON string"));
                            }
                            self.pos += 2;
                            let lo = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&lo) {
                                return Err(RvcsError::msg("invalid UTF-16 surrogate pair in JSON string"));
                            }
                            let code = 0x10000 + (((hi as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00));
                            let ch = char::from_u32(code)
                                .ok_or_else(|| RvcsError::msg("invalid Unicode scalar in JSON string"))?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&hi) {
                            return Err(RvcsError::msg("unpaired low UTF-16 surrogate in JSON string"));
                        } else {
                            let ch = char::from_u32(hi as u32)
                                .ok_or_else(|| RvcsError::msg("invalid Unicode scalar in JSON string"))?;
                            out.push(ch);
                        }
                    }
                    _ => return Err(RvcsError::msg("invalid escape in JSON string")),
                }
            } else if b < 0x20 {
                return Err(RvcsError::msg("unescaped control character in JSON string"));
            } else {
                let ch = self.text[self.pos..]
                    .chars()
                    .next()
                    .ok_or_else(|| RvcsError::msg("invalid UTF-8 in JSON string"))?;
                self.pos += ch.len_utf8();
                out.push(ch);
            }
        }
        Err(RvcsError::msg("unterminated JSON string"))
    }

    fn parse_hex4(&mut self) -> Result<u16> {
        let slice = self
            .text
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| RvcsError::msg("truncated \\uXXXX escape in JSON string"))?;
        if !slice.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(RvcsError::msg("invalid \\uXXXX escape in JSON string"));
        }
        self.pos += 4;
        u16::from_str_radix(slice, 16).map_err(|_| RvcsError::msg("invalid hex escape"))
    }

    fn parse_number(&mut self) -> Result<StrictJson> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
            if self.src.get(self.pos..).is_some_and(|s| s.starts_with(b"Infinity")) {
                return Err(RvcsError::msg("nonfinite JSON number: -Infinity"));
            }
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(RvcsError::msg("leading zeros are not allowed in JSON numbers"));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(RvcsError::msg("invalid JSON number")),
        }
        let mut is_decimal = false;
        if self.peek() == Some(b'.') {
            is_decimal = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(RvcsError::msg("expected digit after decimal point in JSON number"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_decimal = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(RvcsError::msg("expected digit in JSON exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let token = &self.text[start..self.pos];
        if is_decimal {
            Ok(StrictJson::Decimal(token.to_string()))
        } else {
            let int: BigInt = token
                .parse()
                .map_err(|_| RvcsError::msg("invalid JSON integer"))?;
            Ok(StrictJson::Int(int))
        }
    }
}
