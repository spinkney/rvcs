use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Value, json};

use crate::error::{Result, RvcsError};
use crate::store::{self, TreeMap};

/// `G(b) = 256**len(b) + value(b)`, including the empty string.
pub fn natural_hex(payload: &[u8]) -> String {
    let mut out = String::with_capacity(3 + payload.len() * 2);
    out.push_str("0x1");
    out.push_str(&hex::encode(payload));
    out
}

pub fn inverse_hex(number: &str) -> Result<Vec<u8>> {
    let Some(rest) = number.strip_prefix("0x1") else {
        return Err(RvcsError::msg("expected a canonical rvcs Gödel numeral"));
    };
    if rest.len() % 2 != 0
        || !rest
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(RvcsError::msg("expected a canonical rvcs Gödel numeral"));
    }
    hex::decode(rest).map_err(|_| RvcsError::msg("expected a canonical rvcs Gödel numeral"))
}

/// Canonical unsigned base-128 length, low seven bits first.
pub fn length_code(mut n: usize) -> Vec<u8> {
    let mut parts = Vec::new();
    while n >= 128 {
        parts.push(((n & 127) | 128) as u8);
        n >>= 7;
    }
    parts.push(n as u8);
    parts
}

pub fn decode(number: &str) -> Result<Value> {
    let data = inverse_hex(number)?;
    if data.first() == Some(&b'F') {
        return Ok(json!({
            "kind": "file-or-span",
            "data_hex": hex::encode(&data[1..]),
        }));
    }
    if data.first() != Some(&b'T') {
        return Err(RvcsError::msg("expected a file or tree numeral"));
    }
    let mut pos: usize = 1;

    let take = |pos: &mut usize, n: usize| -> Result<&[u8]> {
        if n > data.len().saturating_sub(*pos) {
            return Err(RvcsError::msg("truncated tree encoding"));
        }
        let slice = &data[*pos..*pos + n];
        *pos += n;
        Ok(slice)
    };

    let read_length = |pos: &mut usize| -> Result<usize> {
        let mut n: usize = 0;
        let mut shift: u32 = 0;
        let start = *pos;
        loop {
            let octet = take(pos, 1)?[0];
            if shift >= usize::BITS {
                return Err(RvcsError::msg("noncanonical tree length"));
            }
            let chunk = (octet & 127) as usize;
            let shifted = chunk
                .checked_shl(shift)
                .ok_or_else(|| RvcsError::msg("noncanonical tree length"))?;
            n |= shifted;
            if octet < 128 {
                if &data[start..*pos] != length_code(n).as_slice() {
                    return Err(RvcsError::msg("noncanonical tree length"));
                }
                return Ok(n);
            }
            shift += 7;
        }
    };

    let count = read_length(&mut pos)?;
    let mut records = Vec::new();
    let mut previous: &[u8] = b"";
    for _ in 0..count {
        let name_len = read_length(&mut pos)?;
        let name = take(&mut pos, name_len)?;
        let mode = take(&mut pos, 1)?[0];
        if mode > 1 || name <= previous {
            return Err(RvcsError::msg("invalid mode or path order in tree encoding"));
        }
        previous = name;
        let body_len = read_length(&mut pos)?;
        let body = take(&mut pos, body_len)?;
        records.push(json!({
            "path_hex": hex::encode(name),
            "executable": mode != 0,
            "data_hex": hex::encode(body),
        }));
    }
    if pos != data.len() {
        return Err(RvcsError::msg("trailing bytes in tree encoding"));
    }
    Ok(json!({
        "kind": "tree",
        "files": records,
    }))
}

pub fn revision_tree(db: &Connection, revision: &str) -> Result<String> {
    let raw = store::get(db, revision, "commit")?;
    let commit: Value = serde_json::from_slice(&raw)
        .map_err(|_| RvcsError::msg(format!("corrupt commit JSON {revision}")))?;
    commit
        .get("tree")
        .and_then(|v| v.as_str())
        .map(ToOwned::to_owned)
        .ok_or_else(|| RvcsError::msg(format!("corrupt commit tree {revision}")))
}

pub fn resolve_tree(db: &Connection, reference: &str) -> Result<String> {
    if store::is_hex_range(reference, 64, 64) {
        let exists: Option<i64> = db
            .query_row(
                "SELECT 1 FROM objects WHERE id=?1 AND kind='tree'",
                params![reference],
                |r| r.get(0),
            )
            .optional()?;
        if exists.is_some() {
            return Ok(reference.to_string());
        }
    }
    let rev = store::resolve(db, reference)?;
    revision_tree(db, &rev)
}

pub fn entries(db: &Connection, tree_id: &str) -> Result<TreeMap> {
    let raw = store::get(db, tree_id, "tree")?;
    serde_json::from_slice(&raw).map_err(|_| RvcsError::msg(format!("corrupt tree JSON {tree_id}")))
}

pub fn write_numeral<W: std::io::Write>(
    db: &Connection,
    tree_id: &str,
    path: Option<&str>,
    start: Option<usize>,
    end: Option<usize>,
    mut out: W,
) -> Result<()> {
    let tree = entries(db, tree_id)?;
    if let Some(raw_path) = path {
        let key = store::path_key(raw_path)?;
        let entry = tree
            .get(&key)
            .ok_or_else(|| RvcsError::msg(format!("absent from tree: {key}")))?;
        let data = store::get(db, &entry.blob, "blob")?;
        let s = start.unwrap_or(0);
        let e = end.unwrap_or(data.len());
        if !(s <= e && e <= data.len()) {
            return Err(RvcsError::msg("byte span is outside the file"));
        }
        write!(out, "0x1{}", hex::encode(b"F"))?;
        write!(out, "{}", hex::encode(&data[s..e]))?;
        writeln!(out)?;
        return Ok(());
    }
    if start.is_some() || end.is_some() {
        return Err(RvcsError::msg("a byte span needs a file path"));
    }
    write!(out, "0x1{}", hex::encode(b"T"))?;
    write!(out, "{}", hex::encode(length_code(tree.len())))?;
    // `BTreeMap<String, _>` iterates in UTF-8 byte order, identical to `sorted(tree, key=os.fsencode)` for valid UTF-8 paths.
    for (key, entry) in &tree {
        let name = key.as_bytes();
        let data = store::get(db, &entry.blob, "blob")?;
        write!(out, "{}", hex::encode(length_code(name.len())))?;
        write!(out, "{}", hex::encode(name))?;
        write!(out, "{}", hex::encode([u8::from(entry.executable)]))?;
        write!(out, "{}", hex::encode(length_code(data.len())))?;
        write!(out, "{}", hex::encode(&data))?;
    }
    writeln!(out)?;
    Ok(())
}
