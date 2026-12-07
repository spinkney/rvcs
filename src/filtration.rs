use std::collections::{BTreeMap, HashMap, HashSet};

use num_bigint::BigInt;
use num_traits::Zero;
use rusqlite::Connection;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::error::{Result, RvcsError};
use crate::json_util::{StrictJson, encoded, parse_strict_json};
use crate::numbering;
use crate::rational::{Rat, rat_frac, rat_int, rat_str};
use crate::store;

/// Canonical typed JSON categories with exact decimal values and unordered object keys.
pub fn symbol(value: Option<&StrictJson>) -> Result<Vec<u8>> {
    let tagged = match value {
        None => json!(["atom", null]),
        Some(v) => tag_value(v)?,
    };
    Ok(encoded(&tagged))
}

fn tag_value(item: &StrictJson) -> Result<Value> {
    match item {
        StrictJson::Object(map) => {
            let mut entries = Vec::with_capacity(map.len());
            for (k, v) in map {
                entries.push(json!([k, tag_value(v)?]));
            }
            Ok(json!(["object", entries]))
        }
        StrictJson::Array(arr) => {
            let mut entries = Vec::with_capacity(arr.len());
            for v in arr {
                entries.push(tag_value(v)?);
            }
            Ok(json!(["array", entries]))
        }
        StrictJson::Int(n) => normalize_decimal_str(&n.to_string()),
        StrictJson::Decimal(s) => normalize_decimal_str(s),
        StrictJson::Null => Ok(json!(["atom", null])),
        StrictJson::Bool(b) => Ok(json!(["atom", b])),
        StrictJson::Str(s) => Ok(json!(["atom", s])),
    }
}

fn normalize_decimal_str(raw_str: &str) -> Result<Value> {
    let s = raw_str.trim();
    let (sign, rest) = if let Some(r) = s.strip_prefix('-') {
        (1u8, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (0u8, r)
    } else {
        (0u8, s)
    };
    let (mantissa, exp_s) = if let Some(idx) = rest.find(['e', 'E']) {
        (&rest[..idx], Some(&rest[idx + 1..]))
    } else {
        (rest, None)
    };
    let exp: i64 = match exp_s {
        Some(es) => es
            .parse()
            .map_err(|_| RvcsError::msg("trace values must be finite"))?,
        None => 0,
    };
    let (int_part, frac_part) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let combined = format!("{int_part}{frac_part}");
    let no_leading = combined.trim_start_matches('0');
    if no_leading.is_empty() {
        return Ok(json!(["number", 0]));
    }
    let compact = no_leading.trim_end_matches('0');
    let trailing = (no_leading.len() - compact.len()) as i64;
    let power = exp - (frac_part.len() as i64) + trailing;
    Ok(json!(["number", sign, compact, power]))
}

pub fn site_profile(raw_rows: Option<&StrictJson>, names: &[String]) -> Result<Value> {
    let Some(rows_arr) = raw_rows.and_then(|v| v.as_array()) else {
        return Err(RvcsError::msg("a finite trace law needs nonempty rows"));
    };
    if rows_arr.is_empty() {
        return Err(RvcsError::msg("a finite trace law needs nonempty rows"));
    }

    struct TraceRow {
        context: Vec<u8>,
        values: Vec<Vec<u8>>,
        outcome: Vec<u8>,
        count: BigInt,
    }

    let mut rows = Vec::with_capacity(rows_arr.len());
    let mut total = BigInt::zero();

    for raw in rows_arr {
        let obj = raw
            .as_object()
            .ok_or_else(|| RvcsError::msg("each trace row needs an outcome"))?;
        let outcome_json = obj
            .get("outcome")
            .ok_or_else(|| RvcsError::msg("each trace row needs an outcome"))?;
        let values_arr = obj
            .get("values")
            .and_then(|v| v.as_array())
            .ok_or_else(|| RvcsError::msg("trace values must align with the declared site order"))?;
        if values_arr.len() != names.len() {
            return Err(RvcsError::msg(
                "trace values must align with the declared site order",
            ));
        }
        let count: BigInt = match obj.get("count") {
            None => BigInt::from(1u8),
            Some(StrictJson::Int(n)) if n >= &BigInt::from(1u8) => n.clone(),
            _ => return Err(RvcsError::msg("trace counts must be positive integers")),
        };
        let context = symbol(obj.get("context"))?;
        let mut values = Vec::with_capacity(values_arr.len());
        for v in values_arr {
            values.push(symbol(Some(v))?);
        }
        let outcome = symbol(Some(outcome_json))?;
        total += &count;
        rows.push(TraceRow {
            context,
            values,
            outcome,
            count,
        });
    }

    let purity = |indices: &[usize], use_context: bool, overlap_site: Option<usize>| -> (Rat, Rat) {
        let mut groups: HashMap<Vec<Vec<u8>>, HashMap<Vec<u8>, BigInt>> = HashMap::new();
        let mut support: HashMap<Vec<Vec<u8>>, HashSet<Vec<u8>>> = HashMap::new();

        for row in &rows {
            let mut key = Vec::with_capacity(usize::from(use_context) + indices.len());
            if use_context {
                key.push(row.context.clone());
            }
            for &idx in indices {
                key.push(row.values[idx].clone());
            }
            if let Some(site_idx) = overlap_site {
                support
                    .entry(key.clone())
                    .or_default()
                    .insert(row.values[site_idx].clone());
            }
            *groups
                .entry(key)
                .or_default()
                .entry(row.outcome.clone())
                .or_default() += &row.count;
        }

        let mut norm = Rat::zero();
        let mut overlap = BigInt::zero();
        for (key, frequencies) in &groups {
            let mass: BigInt = frequencies.values().sum();
            let sq_sum: BigInt = frequencies.values().map(|n| n * n).sum();
            norm += rat_frac(sq_sum, &mass);
            if overlap_site.is_some() && support.get(key).is_some_and(|s| s.len() > 1) {
                overlap += mass;
            }
        }
        (norm / rat_int(total.clone()), rat_frac(overlap, &total))
    };

    let levels: Vec<usize> = (0..names.len()).collect();
    let (initial, _) = purity(&[], false, None);
    let (after_context, _) = purity(&[], true, None);
    let (full, _) = purity(&levels, true, None);
    let mut previous = after_context.clone();
    let mut result = Vec::with_capacity(names.len());

    for (i, name) in names.iter().enumerate() {
        let (next_value, _) = purity(&levels[..=i], true, None);
        let mut other_levels = Vec::with_capacity(names.len() - 1);
        other_levels.extend_from_slice(&levels[..i]);
        other_levels.extend_from_slice(&levels[i + 1..]);
        let (without, overlap) = purity(&other_levels, true, Some(i));
        let given_other = &full - &without;
        result.push(json!({
            "name": name,
            "ordered_increment": rat_str(&(&next_value - &previous)),
            "given_other_sites": rat_str(&given_other),
            "conditionally_independent_on_table": full == without,
            "mass_with_site_variation_given_others": rat_str(&overlap),
        }));
        previous = next_value;
    }

    let one = rat_int(1);
    let total_val: Value = if let Ok(v) = u64::try_from(&total) {
        json!(v)
    } else {
        serde_json::from_str(&total.to_string()).unwrap_or(json!(0))
    };

    Ok(json!({
        "total_frequency": total_val,
        "context_energy": rat_str(&(&after_context - &initial)),
        "sites": result,
        "unexplained_after_all_sites": rat_str(&(&one - &full)),
        "total_variance": rat_str(&(&one - &initial)),
    }))
}

pub fn from_revision(db: &Connection, rev: &str, path: &str) -> Result<(String, Value)> {
    let revision = store::resolve(db, rev)?;
    let key = store::path_key(path)?;
    let (table_blob, data) = store::read_file(db, &revision, &key)?;
    let table_json = parse_strict_json(&data, "duplicate key in JSON artifact")?;
    let table = table_json
        .as_object()
        .ok_or_else(|| RvcsError::msg("trace table must declare source paths and their SHA-256 byte digests"))?;
    let sources = table
        .get("sources")
        .and_then(|v| v.as_object())
        .ok_or_else(|| RvcsError::msg("trace table must declare source paths and their SHA-256 byte digests"))?;

    let mut files: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut source_digests = serde_json::Map::new();
    for (raw_source_path, expected_val) in sources {
        let expected = expected_val
            .as_str()
            .ok_or_else(|| RvcsError::msg(format!("trace source fingerprint differs for {raw_source_path}")))?;
        source_digests.insert(raw_source_path.clone(), Value::String(expected.to_string()));
        let source_path = store::path_key(raw_source_path)?;
        let (_, raw) = store::read_file(db, &revision, &source_path)?;
        let actual = hex::encode(Sha256::digest(&raw));
        if actual != expected {
            return Err(RvcsError::msg(format!(
                "trace source fingerprint differs for {source_path}"
            )));
        }
        files.insert(source_path, raw);
    }

    let sites = table
        .get("sites")
        .and_then(|v| v.as_array())
        .ok_or_else(|| RvcsError::msg("declare at least one code site"))?;
    if sites.is_empty() {
        return Err(RvcsError::msg("declare at least one code site"));
    }

    let mut names: Vec<String> = Vec::with_capacity(sites.len());
    let mut descriptors = Vec::with_capacity(sites.len());

    for site_val in sites {
        let site = site_val
            .as_object()
            .ok_or_else(|| RvcsError::msg("each code site needs a name and source path"))?;
        let name = site
            .get("name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| RvcsError::msg("each code site needs a name and source path"))?;
        let raw_site_path = site
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| RvcsError::msg("each code site needs a name and source path"))?;
        let source_path = store::path_key(raw_site_path)?;
        if name.is_empty() || names.iter().any(|n| n == name) || !files.contains_key(&source_path) {
            return Err(RvcsError::msg(
                "sites require unique names and fingerprinted source files",
            ));
        }
        let raw = &files[&source_path];
        let start = match site.get("start") {
            None => 0usize,
            Some(v) => v
                .as_exact_i64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| RvcsError::msg("invalid code site byte span"))?,
        };
        let end = match site.get("end") {
            None => raw.len(),
            Some(v) => v
                .as_exact_i64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| RvcsError::msg("invalid code site byte span"))?,
        };
        if !(start < end && end <= raw.len()) {
            return Err(RvcsError::msg("invalid code site byte span"));
        }
        let mut payload = Vec::with_capacity(1 + (end - start));
        payload.push(b'F');
        payload.extend_from_slice(&raw[start..end]);
        names.push(name.to_string());
        descriptors.push((
            source_path,
            start,
            end,
            numbering::natural_hex(&payload),
        ));
    }

    let mut measures = site_profile(table.get("rows"), &names)?;
    if let Some(site_rows) = measures.get_mut("sites").and_then(|v| v.as_array_mut()) {
        for (row, (source_path, start, end, fragment_number)) in
            site_rows.iter_mut().zip(descriptors)
        {
            if let Some(obj) = row.as_object_mut() {
                obj.insert("path".to_string(), Value::String(source_path));
                obj.insert("start".to_string(), json!(start));
                obj.insert("end".to_string(), json!(end));
                obj.insert(
                    "fragment_number".to_string(),
                    Value::String(fragment_number),
                );
            }
        }
    }

    let mut report = serde_json::Map::new();
    report.insert("operation".to_string(), json!("site-filtration"));
    report.insert("revision".to_string(), json!(revision));
    report.insert("table_path".to_string(), json!(key));
    report.insert("table_blob".to_string(), json!(table_blob));
    report.insert("source_digests".to_string(), Value::Object(source_digests));
    report.insert("law".to_string(), json!("weighted supplied trace table"));
    if let Value::Object(m) = measures {
        for (k, v) in m {
            report.insert(k, v);
        }
    }
    let report_val = Value::Object(report);
    let eid = store::save_report(db, &report_val, std::slice::from_ref(&revision))?;
    Ok((eid, report_val))
}
