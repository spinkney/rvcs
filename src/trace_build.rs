use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::Read;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread;
use std::time::{Duration, Instant};

use num_bigint::BigInt;
use rusqlite::Connection;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::editplan;
use crate::error::{Result, RvcsError};
use crate::filtration;
use crate::json_util::{StrictJson, parse_strict_json};
use crate::numbering;
use crate::semantics;
use crate::store;

#[derive(Debug, Clone)]
struct ResolvedSite {
    name: String,
    path: String,
    start: usize,
    end: usize,
}

/// Return 0-based byte start offsets for each 1-based line, plus `data.len()` as sentinel.
fn line_byte_offsets(data: &[u8]) -> Vec<usize> {
    let mut starts = vec![0usize];
    for (idx, &b) in data.iter().enumerate() {
        if b == b'\n' && idx + 1 < data.len() {
            starts.push(idx + 1);
        }
    }
    starts
}

fn line_window(data: &[u8], start_line: usize, end_line: usize) -> Result<(usize, usize)> {
    if start_line == 0 || end_line < start_line || data.is_empty() {
        return Err(RvcsError::msg("invalid 1-based line range in site anchor"));
    }
    let starts = line_byte_offsets(data);
    let line_count = starts.len();
    if end_line > line_count {
        return Err(RvcsError::msg(format!(
            "site line range {start_line}..={end_line} exceeds file length ({line_count} lines)"
        )));
    }
    let byte_start = starts[start_line - 1];
    let byte_end = if end_line < line_count {
        starts[end_line]
    } else {
        data.len()
    };
    if byte_start >= byte_end {
        return Err(RvcsError::msg("empty byte range for site line anchor"));
    }
    Ok((byte_start, byte_end))
}

fn resolve_sites(
    db: &Connection,
    revision: &str,
    sites_val: Option<&StrictJson>,
) -> Result<(serde_json::Map<String, Value>, Vec<ResolvedSite>)> {
    let Some(sites_arr) = sites_val.and_then(|v| v.as_array()) else {
        return Err(RvcsError::msg("declare a nonempty sites list"));
    };
    if sites_arr.is_empty() {
        return Err(RvcsError::msg("declare a nonempty sites list"));
    }

    let allowed: HashSet<&str> = ["name", "path", "start", "end", "line", "lines", "match"]
        .into_iter()
        .collect();

    let mut file_cache: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut sources = serde_json::Map::new();
    let mut seen_names = HashSet::new();
    let mut resolved = Vec::with_capacity(sites_arr.len());

    for item in sites_arr {
        let obj = item
            .as_object()
            .ok_or_else(|| RvcsError::msg("each site needs a name, path and anchor"))?;
        if obj.keys().any(|k| !allowed.contains(k.as_str())) {
            return Err(RvcsError::msg("unknown field in site specification"));
        }
        let name = obj
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| RvcsError::msg("each site needs a unique nonempty name"))?;
        if !seen_names.insert(name.to_string()) {
            return Err(RvcsError::msg(format!("duplicate site name {name:?}")));
        }
        let raw_path = obj
            .get("path")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| RvcsError::msg("each site needs a source path"))?;
        let path = store::path_key(raw_path)?;

        if !file_cache.contains_key(&path) {
            let (_, bytes) = store::read_file(db, revision, &path)?;
            let digest = hex::encode(Sha256::digest(&bytes));
            sources.insert(path.clone(), Value::String(digest));
            file_cache.insert(path.clone(), bytes);
        }
        let raw = &file_cache[&path];

        let has_span = obj.contains_key("start") || obj.contains_key("end");
        let has_line = obj.contains_key("line");
        let has_lines = obj.contains_key("lines");
        let has_match = obj.contains_key("match");

        if has_span && (has_line || has_lines || has_match) {
            return Err(RvcsError::msg(format!(
                "site {name:?}: combine match with optional line/lines, or give explicit start and end"
            )));
        }
        if has_line && has_lines {
            return Err(RvcsError::msg(format!(
                "site {name:?}: specify either line or lines, not both"
            )));
        }

        let (start, end) = if has_span {
            let s = obj
                .get("start")
                .and_then(|v| v.as_exact_u64())
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| RvcsError::msg(format!("invalid start offset on site {name:?}")))?;
            let e = obj
                .get("end")
                .and_then(|v| v.as_exact_u64())
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| RvcsError::msg(format!("invalid end offset on site {name:?}")))?;
            if !(s < e && e <= raw.len()) {
                return Err(RvcsError::msg(format!(
                    "invalid byte span {s}..{e} on site {name:?} in {path}"
                )));
            }
            (s, e)
        } else {
            let (win_start, win_end) = if has_line {
                let ln = obj
                    .get("line")
                    .and_then(|v| v.as_exact_u64())
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| RvcsError::msg(format!("invalid line number on site {name:?}")))?;
                line_window(raw, ln, ln)?
            } else if has_lines {
                let arr = obj
                    .get("lines")
                    .and_then(|v| v.as_array())
                    .filter(|a| a.len() == 2)
                    .ok_or_else(|| {
                        RvcsError::msg(format!("lines on site {name:?} must be [start, end]"))
                    })?;
                let l1 = arr[0]
                    .as_exact_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| RvcsError::msg(format!("invalid lines on site {name:?}")))?;
                let l2 = arr[1]
                    .as_exact_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| RvcsError::msg(format!("invalid lines on site {name:?}")))?;
                line_window(raw, l1, l2)?
            } else if has_match {
                (0, raw.len())
            } else {
                return Err(RvcsError::msg(format!(
                    "site {name:?} needs match, line, lines, or start/end"
                )));
            };

            if let Some(m_val) = obj.get("match") {
                let needle_str = m_val
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        RvcsError::msg(format!("match on site {name:?} must be nonempty text"))
                    })?;
                let needle = needle_str.as_bytes();
                let window_slice = &raw[win_start..win_end];
                let first = window_slice
                    .windows(needle.len())
                    .position(|w| w == needle)
                    .ok_or_else(|| {
                        RvcsError::msg(format!(
                            "site {name:?} match {needle_str:?} does not occur in {path}"
                        ))
                    })?;
                let second = window_slice[first + 1..]
                    .windows(needle.len())
                    .position(|w| w == needle);
                if second.is_some() {
                    return Err(RvcsError::msg(format!(
                        "site {name:?} match {needle_str:?} occurs more than once in {path}; narrow it with line or lines"
                    )));
                }
                (win_start + first, win_start + first + needle.len())
            } else {
                (win_start, win_end)
            }
        };

        resolved.push(ResolvedSite {
            name: name.to_string(),
            path,
            start,
            end,
        });
    }

    Ok((sources, resolved))
}

fn parse_observations_payload(raw: &[u8]) -> Result<Vec<StrictJson>> {
    let trimmed = std::str::from_utf8(raw)
        .map_err(|_| RvcsError::msg("expected UTF-8 trace observations"))?
        .strip_prefix('\u{feff}')
        .unwrap_or_else(|| std::str::from_utf8(raw).unwrap())
        .trim();
    if trimmed.is_empty() {
        return Err(RvcsError::msg("trace observations cannot be empty"));
    }
    if trimmed.starts_with('[') {
        let parsed = parse_strict_json(trimmed.as_bytes(), "duplicate key in trace observations")?;
        return parsed
            .as_array()
            .map(|a| a.to_vec())
            .ok_or_else(|| RvcsError::msg("expected a JSON array of trace observations"));
    }
    let mut rows = Vec::new();
    for (idx, line) in trimmed.lines().enumerate() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        let item = parse_strict_json(
            l.as_bytes(),
            &format!("duplicate key on observation line {}", idx + 1),
        )?;
        rows.push(item);
    }
    Ok(rows)
}

fn strict_to_serde(item: &StrictJson) -> Value {
    match item {
        StrictJson::Null => Value::Null,
        StrictJson::Bool(b) => Value::Bool(*b),
        StrictJson::Int(n) => {
            if let Ok(u) = u64::try_from(n) {
                json!(u)
            } else if let Ok(i) = i64::try_from(n) {
                json!(i)
            } else {
                serde_json::from_str(&n.to_string()).unwrap_or(json!(0))
            }
        }
        StrictJson::Decimal(s) => serde_json::from_str(s).unwrap_or(json!(0)),
        StrictJson::Str(s) => Value::String(s.clone()),
        StrictJson::Array(arr) => Value::Array(arr.iter().map(strict_to_serde).collect()),
        StrictJson::Object(map) => {
            let mut out = serde_json::Map::new();
            for (k, v) in map {
                out.insert(k.clone(), strict_to_serde(v));
            }
            Value::Object(out)
        }
    }
}

fn aggregate_and_build_table(
    sources: serde_json::Map<String, Value>,
    sites: &[ResolvedSite],
    observations: &[StrictJson],
    allow_missing_sites: bool,
) -> Result<Value> {
    if observations.is_empty() {
        return Err(RvcsError::msg("a finite trace law needs nonempty rows"));
    }

    let allowed_obs: HashSet<&str> = ["values", "sites", "outcome", "context", "count"]
        .into_iter()
        .collect();
    let site_names: Vec<String> = sites.iter().map(|s| s.name.clone()).collect();
    let known_sites: HashSet<&str> = site_names.iter().map(String::as_str).collect();

    #[derive(Hash, PartialEq, Eq)]
    struct RowKey {
        has_context: bool,
        context_sym: Vec<u8>,
        value_syms: Vec<Vec<u8>>,
        outcome_sym: Vec<u8>,
    }

    struct AggRow {
        context: Option<StrictJson>,
        values: Vec<StrictJson>,
        outcome: StrictJson,
        count: BigInt,
    }

    let mut groups: Vec<AggRow> = Vec::new();
    let mut index_by_key: HashMap<RowKey, usize> = HashMap::new();

    for raw_obs in observations {
        let obj = raw_obs
            .as_object()
            .ok_or_else(|| RvcsError::msg("each trace observation must be a JSON object"))?;
        if obj.keys().any(|k| !allowed_obs.contains(k.as_str())) {
            return Err(RvcsError::msg("unknown field in trace observation"));
        }
        let outcome = obj
            .get("outcome")
            .ok_or_else(|| RvcsError::msg("each trace observation needs an outcome"))?
            .clone();
        let count: BigInt = match obj.get("count") {
            None => BigInt::from(1u8),
            Some(StrictJson::Int(n)) if n >= &BigInt::from(1u8) => n.clone(),
            _ => return Err(RvcsError::msg("trace counts must be positive integers")),
        };

        if obj.contains_key("values") && obj.contains_key("sites") {
            return Err(RvcsError::msg(
                "an observation must supply either positional values or named sites, not both",
            ));
        }

        let values: Vec<StrictJson> = if let Some(v_val) = obj.get("values") {
            let arr = v_val.as_array().ok_or_else(|| {
                RvcsError::msg("trace values must align with the declared site order")
            })?;
            if arr.len() != sites.len() {
                return Err(RvcsError::msg(
                    "trace values must align with the declared site order",
                ));
            }
            arr.to_vec()
        } else if let Some(s_val) = obj.get("sites") {
            let map = s_val
                .as_object()
                .ok_or_else(|| RvcsError::msg("observation sites must be an object"))?;
            for k in map.keys() {
                if !known_sites.contains(k.as_str()) {
                    return Err(RvcsError::msg(format!(
                        "observation names undeclared site {k:?}"
                    )));
                }
            }
            let mut ordered = Vec::with_capacity(sites.len());
            for site in sites {
                match map.get(&site.name) {
                    Some(val) => ordered.push(val.clone()),
                    None if allow_missing_sites => ordered.push(StrictJson::Null),
                    None => {
                        return Err(RvcsError::msg(format!(
                            "observation is missing value for site {:?}",
                            site.name
                        )));
                    }
                }
            }
            ordered
        } else {
            return Err(RvcsError::msg(
                "each observation needs values or named sites",
            ));
        };

        let context_opt = obj.get("context").cloned();
        let context_sym = filtration::symbol(context_opt.as_ref())?;
        let mut value_syms = Vec::with_capacity(values.len());
        for v in &values {
            value_syms.push(filtration::symbol(Some(v))?);
        }
        let outcome_sym = filtration::symbol(Some(&outcome))?;

        let key = RowKey {
            has_context: context_opt.is_some(),
            context_sym,
            value_syms,
            outcome_sym,
        };
        if let Some(&slot) = index_by_key.get(&key) {
            groups[slot].count += count;
        } else {
            let slot = groups.len();
            index_by_key.insert(key, slot);
            groups.push(AggRow {
                context: context_opt,
                values,
                outcome,
                count,
            });
        }
    }

    let mut strict_rows = Vec::with_capacity(groups.len());
    let mut json_rows = Vec::with_capacity(groups.len());
    for row in groups {
        let mut s_map = BTreeMap::new();
        let mut j_map = serde_json::Map::new();
        if let Some(ctx) = row.context {
            j_map.insert("context".to_string(), strict_to_serde(&ctx));
            s_map.insert("context".to_string(), ctx);
        }
        let j_vals: Vec<Value> = row.values.iter().map(strict_to_serde).collect();
        j_map.insert("values".to_string(), Value::Array(j_vals));
        s_map.insert("values".to_string(), StrictJson::Array(row.values));

        j_map.insert("outcome".to_string(), strict_to_serde(&row.outcome));
        s_map.insert("outcome".to_string(), row.outcome);

        let count_strict = StrictJson::Int(row.count);
        j_map.insert("count".to_string(), strict_to_serde(&count_strict));
        s_map.insert("count".to_string(), count_strict);

        strict_rows.push(StrictJson::Object(s_map));
        json_rows.push(Value::Object(j_map));
    }

    // Validate compatibility with filtration::site_profile before emitting.
    let strict_rows_arr = StrictJson::Array(strict_rows);
    let _ = filtration::site_profile(Some(&strict_rows_arr), &site_names)?;

    let json_sites: Vec<Value> = sites
        .iter()
        .map(|s| {
            json!({
                "name": s.name,
                "path": s.path,
                "start": s.start,
                "end": s.end,
            })
        })
        .collect();

    Ok(json!({
        "sources": sources,
        "sites": json_sites,
        "rows": json_rows,
    }))
}

pub fn compile_trace(
    db: &Connection,
    rev: &str,
    spec_bytes: &[u8],
    obs_bytes: Option<&[u8]>,
) -> Result<Value> {
    let revision = store::resolve(db, rev)?;
    let spec_json = parse_strict_json(spec_bytes, "duplicate key in trace specification")?;
    let spec = spec_json
        .as_object()
        .ok_or_else(|| RvcsError::msg("expected a trace specification object"))?;

    let allowed: HashSet<&str> = [
        "sites",
        "observations",
        "rows",
        "allow_missing_sites",
    ]
    .into_iter()
    .collect();
    if spec.keys().any(|k| !allowed.contains(k.as_str())) {
        return Err(RvcsError::msg("unknown field in trace specification"));
    }

    let allow_missing = match spec.get("allow_missing_sites") {
        None => false,
        Some(StrictJson::Bool(b)) => *b,
        _ => return Err(RvcsError::msg("allow_missing_sites must be a Boolean")),
    };

    let (sources, sites) = resolve_sites(db, &revision, spec.get("sites"))?;
    let observations: Vec<StrictJson> = if let Some(external) = obs_bytes {
        if spec.contains_key("observations") || spec.contains_key("rows") {
            return Err(RvcsError::msg(
                "supply observations either in the specification or via --observations, not both",
            ));
        }
        parse_observations_payload(external)?
    } else if let Some(inline) = spec.get("observations").or_else(|| spec.get("rows")) {
        inline
            .as_array()
            .map(|a| a.to_vec())
            .ok_or_else(|| RvcsError::msg("inline observations must be a JSON array"))?
    } else {
        return Err(RvcsError::msg(
            "supply observations via --observations or an inline observations list",
        ));
    };

    aggregate_and_build_table(sources, &sites, &observations, allow_missing)
}

const PYTHON_RUNTIME_MODULE: &str = r#"import json

_num_sites = 0
_current = []

def reset(n):
    global _num_sites, _current
    _num_sites = n
    _current = [["unreached"] for _ in range(n)]

def _sanitize(val, depth=0):
    if depth > 16:
        return repr(val)
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        if val != val or val in (float("inf"), float("-inf")):
            return repr(val)
        return val
    if isinstance(val, (bytes, bytearray)):
        return {"bytes_hex": bytes(val).hex()}
    if isinstance(val, (list, tuple)):
        return [_sanitize(x, depth + 1) for x in val]
    if isinstance(val, dict) and all(isinstance(k, str) for k in val):
        return {k: _sanitize(v, depth + 1) for k, v in val.items()}
    return repr(val)

def hit(idx, val):
    _current[idx] = ["reached", _sanitize(val)]
    return val

def snapshot():
    return list(_current)

def sanitize(val):
    return _sanitize(val)
"#;

const PYTHON_RUNNER_SCRIPT: &str = r#"import ast
import importlib.util
import io
import itertools
import json
import os
import runpy
import sys

import _rvcs_rt

def line_starts(raw):
    starts = [0]
    for i, b in enumerate(raw):
        if b == 10 and i + 1 < len(raw):
            starts.append(i + 1)
    return starts

def trim_span(raw, s, e):
    while s < e and raw[s] in (9, 10, 13, 32):
        s += 1
    while e > s and raw[e - 1] in (9, 10, 13, 32):
        e -= 1
    return s, e

class SiteInstrumenter(ast.NodeTransformer):
    def __init__(self, raw, targets):
        self.raw = raw
        self.starts = line_starts(raw)
        self.targets = targets
        self.matched = set()

    def node_span(self, node):
        if not getattr(node, "lineno", None) or not getattr(node, "end_lineno", None):
            return None
        s = self.starts[node.lineno - 1] + node.col_offset
        e = self.starts[node.end_lineno - 1] + node.end_col_offset
        return trim_span(self.raw, s, e)

    def wrap_expr(self, idx, expr_node):
        self.matched.add(idx)
        call = ast.Call(
            func=ast.Attribute(
                value=ast.Name(id="_rvcs_rt", ctx=ast.Load()),
                attr="hit",
                ctx=ast.Load(),
            ),
            args=[ast.Constant(value=idx), expr_node],
            keywords=[],
        )
        return ast.copy_location(call, expr_node)

    def generic_visit(self, node):
        span = self.node_span(node)
        node = super().generic_visit(node)
        if span is None:
            return node
        if isinstance(node, ast.expr) and isinstance(getattr(node, "ctx", ast.Load()), ast.Load):
            for idx, target_span in self.targets:
                if idx not in self.matched and span == target_span:
                    node = self.wrap_expr(idx, node)
        elif isinstance(node, ast.Assign) and node.value is not None:
            for idx, target_span in self.targets:
                if idx not in self.matched and span == target_span:
                    node.value = self.wrap_expr(idx, node.value)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            for idx, target_span in self.targets:
                if idx not in self.matched and span == target_span:
                    node.value = self.wrap_expr(idx, node.value)
        elif isinstance(node, ast.Return) and node.value is not None:
            for idx, target_span in self.targets:
                if idx not in self.matched and span == target_span:
                    node.value = self.wrap_expr(idx, node.value)
        return node

def instrument_files(repo_dir, sites):
    by_path = {}
    for idx, site in enumerate(sites):
        by_path.setdefault(site["path"], []).append((idx, (site["start"], site["end"])))

    for rel_path, entries in by_path.items():
        full_path = os.path.join(repo_dir, rel_path)
        with open(full_path, "rb") as f:
            raw = f.read()
        targets = [(idx, trim_span(raw, s, e)) for idx, (s, e) in entries]
        tree = ast.parse(raw.decode("utf-8"), filename=rel_path)
        inst = SiteInstrumenter(raw, targets)
        tree = inst.visit(tree)
        missing = [sites[idx]["name"] for idx, _ in targets if idx not in inst.matched]
        if missing:
            raise RuntimeError(
                f"could not attach AST probe in {rel_path} for site(s): {', '.join(missing)}"
            )
        imp = ast.Import(names=[ast.alias(name="_rvcs_rt", asname=None)])
        insert_at = 1 if (
            tree.body
            and isinstance(tree.body[0], ast.Expr)
            and isinstance(getattr(tree.body[0], "value", None), ast.Constant)
            and isinstance(tree.body[0].value.value, str)
        ) else 0
        # Keep any `from __future__ import ...` statements at the top.
        while (
            insert_at < len(tree.body)
            and isinstance(tree.body[insert_at], ast.ImportFrom)
            and tree.body[insert_at].module == "__future__"
        ):
            insert_at += 1
        tree.body.insert(insert_at, imp)
        ast.fix_missing_locations(tree)
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(ast.unparse(tree) + "\n")

def main():
    cfg_path, out_path = sys.argv[1], sys.argv[2]
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    repo_dir = cfg["repo_dir"]
    sites = cfg["sites"]
    num_sites = len(sites)
    instrument_files(repo_dir, sites)
    sys.path.insert(0, repo_dir)
    os.chdir(repo_dir)

    record_ctx = cfg.get("record_inputs_as_context", False)
    records = []

    if cfg["mode"] == "function":
        mod_path = os.path.join(repo_dir, cfg["module_path"])
        spec = importlib.util.spec_from_file_location("_rvcs_target_mod", mod_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn = getattr(mod, cfg["function_name"], None)
        if not callable(fn):
            raise RuntimeError(f"callable {cfg['function_name']!r} not found in {cfg['module_path']}")

        import inspect
        sig = inspect.signature(fn)
        param_names = [
            p.name for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]

        if cfg.get("boolean_domain"):
            if len(param_names) > 16:
                raise RuntimeError("boolean_domain supports at most 16 parameters; supply explicit cases")
            cases = [list(bits) for bits in itertools.product([False, True], repeat=len(param_names))]
        else:
            cases = cfg["cases"]

        for case in cases:
            _rvcs_rt.reset(num_sites)
            if isinstance(case, list):
                res = fn(*case)
                ctx_val = dict(zip(param_names, case)) if len(case) == len(param_names) else case
            elif isinstance(case, dict):
                res = fn(**case)
                ctx_val = case
            else:
                raise RuntimeError("each function case must be a positional array or keyword object")
            rec = {
                "values": _rvcs_rt.snapshot(),
                "outcome": _rvcs_rt.sanitize(res),
            }
            if record_ctx:
                rec["context"] = _rvcs_rt.sanitize(ctx_val)
            records.append(rec)
    else:
        script_rel = cfg["script"]
        script_args = cfg["args"]
        inputs = cfg["inputs"]
        saved_stdin, saved_stdout, saved_argv = sys.stdin, sys.stdout, sys.argv
        try:
            for inp in inputs:
                _rvcs_rt.reset(num_sites)
                sys.stdin = io.StringIO(inp)
                buf = io.StringIO()
                sys.stdout = buf
                sys.argv = [script_rel] + list(script_args)
                runpy.run_path(os.path.join(repo_dir, script_rel), run_name="__main__")
                out_text = buf.getvalue()
                rec = {
                    "values": _rvcs_rt.snapshot(),
                    "outcome": out_text,
                }
                if record_ctx:
                    rec["context"] = inp
                records.append(rec)
        finally:
            sys.stdin, sys.stdout, sys.argv = saved_stdin, saved_stdout, saved_argv

    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True) + "\n")

if __name__ == "__main__":
    main()
"#;

fn drain_pipe<R: Read + Send + 'static>(mut stream: R) -> Receiver<Vec<u8>> {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stream.read_to_end(&mut buf);
        let _ = tx.send(buf);
    });
    rx
}

fn try_drained(rx: &Receiver<Vec<u8>>) -> Option<Vec<u8>> {
    match rx.try_recv() {
        Ok(b) => Some(b),
        Err(TryRecvError::Empty) => None,
        Err(TryRecvError::Disconnected) => Some(Vec::new()),
    }
}

fn waitid_exited(pid: libc::pid_t) -> std::io::Result<bool> {
    let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        libc::waitid(
            libc::P_PID,
            pid as libc::id_t,
            &mut info,
            libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
        )
    };
    if rc == 0 {
        return Ok(info.si_signo != 0);
    }
    let err = std::io::Error::last_os_error();
    if err.kind() == std::io::ErrorKind::Interrupted {
        Ok(false)
    } else {
        Err(err)
    }
}

pub fn trace_python(
    db: &Connection,
    rev: &str,
    spec_bytes: &[u8],
    cwd: &Path,
) -> Result<Value> {
    let revision = store::resolve(db, rev)?;
    let tree_id = numbering::revision_tree(db, &revision)?;
    let tree = numbering::entries(db, &tree_id)?;

    let spec_json = parse_strict_json(spec_bytes, "duplicate key in Python trace specification")?;
    let spec = spec_json
        .as_object()
        .ok_or_else(|| RvcsError::msg("expected a Python trace specification object"))?;

    let allowed: HashSet<&str> = [
        "sites",
        "function",
        "boolean_domain",
        "cases",
        "cases_path",
        "driver",
        "inputs",
        "record_inputs_as_context",
        "timeout_seconds",
    ]
    .into_iter()
    .collect();
    if spec.keys().any(|k| !allowed.contains(k.as_str())) {
        return Err(RvcsError::msg("unknown field in Python trace specification"));
    }

    let (sources, sites) = resolve_sites(db, &revision, spec.get("sites"))?;
    let timeout_secs = match spec.get("timeout_seconds") {
        None => 30u64,
        Some(v) => v
            .as_exact_u64()
            .filter(|&t| t >= 1)
            .ok_or_else(|| RvcsError::msg("timeout_seconds must be a positive integer"))?,
    };
    let record_ctx = match spec.get("record_inputs_as_context") {
        None => false,
        Some(StrictJson::Bool(b)) => *b,
        _ => return Err(RvcsError::msg("record_inputs_as_context must be a Boolean")),
    };

    let has_fn = spec.contains_key("function");
    let has_driver = spec.contains_key("driver");
    if has_fn == has_driver {
        return Err(RvcsError::msg(
            "specify either function (PATH::NAME) or driver, not both",
        ));
    }

    let python_exe = editplan::which_executable("python3")
        .ok_or_else(|| RvcsError::msg("executable unavailable: python3"))?;
    let python_exe = std::path::absolute(python_exe)?;

    let tmp = tempfile::tempdir()?;
    let repo_dir = tmp.path().join("repo");
    store::write_tree(db, &tree, &repo_dir)?;

    let sites_cfg: Vec<Value> = sites
        .iter()
        .map(|s| {
            json!({
                "name": s.name,
                "path": s.path,
                "start": s.start,
                "end": s.end,
            })
        })
        .collect();

    let runner_cfg = if has_fn {
        if spec.contains_key("inputs") {
            return Err(RvcsError::msg("inputs applies to driver mode; use cases or boolean_domain"));
        }
        let fn_spec = spec["function"]
            .as_str()
            .ok_or_else(|| RvcsError::msg("function must be PATH::FUNCTION"))?;
        let Some((raw_mod_path, raw_fn_name)) = fn_spec.rsplit_once("::") else {
            return Err(RvcsError::msg("specify function as PATH::FUNCTION"));
        };
        if raw_mod_path.is_empty() || !semantics::is_python_identifier(raw_fn_name) {
            return Err(RvcsError::msg("specify function as PATH::FUNCTION"));
        }
        let mod_key = store::path_key(raw_mod_path)?;
        if !tree.contains_key(&mod_key) {
            return Err(RvcsError::msg(format!(
                "{mod_key:?} is absent from revision {}",
                &revision[..revision.len().min(12)]
            )));
        }
        let fn_name = semantics::identifier(raw_fn_name);

        let bool_dom = match spec.get("boolean_domain") {
            None => false,
            Some(StrictJson::Bool(b)) => *b,
            _ => return Err(RvcsError::msg("boolean_domain must be a Boolean")),
        };
        let sources_count = usize::from(bool_dom)
            + usize::from(spec.contains_key("cases"))
            + usize::from(spec.contains_key("cases_path"));
        if sources_count != 1 {
            return Err(RvcsError::msg(
                "function mode requires one of boolean_domain, cases, or cases_path",
            ));
        }

        let cases_val = if bool_dom {
            Value::Null
        } else if let Some(inline) = spec.get("cases") {
            let arr = inline
                .as_array()
                .filter(|a| !a.is_empty())
                .ok_or_else(|| RvcsError::msg("cases must be a nonempty array"))?;
            Value::Array(arr.iter().map(strict_to_serde).collect())
        } else {
            let p_str = spec["cases_path"]
                .as_str()
                .ok_or_else(|| RvcsError::msg("cases_path must be a file path"))?;
            let resolved_p = if Path::new(p_str).is_absolute() {
                Path::new(p_str).to_path_buf()
            } else {
                cwd.join(p_str)
            };
            let raw_cases = fs::read(&resolved_p)?;
            let parsed_cases = parse_observations_payload(&raw_cases)?;
            Value::Array(parsed_cases.iter().map(strict_to_serde).collect())
        };

        json!({
            "mode": "function",
            "repo_dir": repo_dir,
            "sites": sites_cfg,
            "module_path": mod_key,
            "function_name": fn_name,
            "boolean_domain": bool_dom,
            "cases": cases_val,
            "record_inputs_as_context": record_ctx,
        })
    } else {
        if spec.contains_key("boolean_domain")
            || spec.contains_key("cases")
            || spec.contains_key("cases_path")
        {
            return Err(RvcsError::msg(
                "boolean_domain, cases and cases_path apply to function mode",
            ));
        }
        let drv_arr = spec["driver"]
            .as_array()
            .filter(|a| !a.is_empty())
            .ok_or_else(|| RvcsError::msg("driver must be a nonempty argv array"))?;
        let mut drv: Vec<String> = Vec::with_capacity(drv_arr.len());
        for item in drv_arr {
            let s = item
                .as_str()
                .ok_or_else(|| RvcsError::msg("driver arguments must be strings"))?;
            drv.push(s.to_string());
        }
        let (script_raw, extra_args) = if drv[0] == "python3" || drv[0] == "python" {
            if drv.len() < 2 {
                return Err(RvcsError::msg("driver needs a committed Python script path"));
            }
            (&drv[1], &drv[2..])
        } else {
            (&drv[0], &drv[1..])
        };
        let script_key = store::path_key(script_raw)?;
        if !tree.contains_key(&script_key) {
            return Err(RvcsError::msg(format!(
                "{script_key:?} is absent from revision {}",
                &revision[..revision.len().min(12)]
            )));
        }
        let inputs: Vec<String> = match spec.get("inputs") {
            None => vec![String::new()],
            Some(v) => {
                let arr = v
                    .as_array()
                    .filter(|a| !a.is_empty())
                    .ok_or_else(|| RvcsError::msg("inputs must be a nonempty list of strings"))?;
                let mut list = Vec::with_capacity(arr.len());
                for item in arr {
                    let s = item
                        .as_str()
                        .ok_or_else(|| RvcsError::msg("inputs must be a nonempty list of strings"))?;
                    list.push(s.to_string());
                }
                list
            }
        };

        json!({
            "mode": "driver",
            "repo_dir": repo_dir,
            "sites": sites_cfg,
            "script": script_key,
            "args": extra_args,
            "inputs": inputs,
            "record_inputs_as_context": record_ctx,
        })
    };

    let rt_dir = tmp.path().join("rt");
    fs::create_dir(&rt_dir)?;
    fs::write(rt_dir.join("_rvcs_rt.py"), PYTHON_RUNTIME_MODULE)?;
    let runner_py = rt_dir.join("_rvcs_runner.py");
    fs::write(&runner_py, PYTHON_RUNNER_SCRIPT)?;
    let cfg_path = tmp.path().join("config.json");
    fs::write(&cfg_path, serde_json::to_vec(&runner_cfg).unwrap())?;
    let out_jsonl = tmp.path().join("observations.jsonl");

    let mut py_path_entries = vec![rt_dir.clone()];
    if let Some(existing) = std::env::var_os("PYTHONPATH") {
        py_path_entries.extend(std::env::split_paths(&existing));
    }
    let joined_py_path = std::env::join_paths(py_path_entries)
        .map_err(|e| RvcsError::msg(format!("invalid PYTHONPATH: {e}")))?;

    let mut cmd = Command::new(&python_exe);
    cmd.arg(&runner_py)
        .arg(&cfg_path)
        .arg(&out_jsonl)
        .env("PYTHONPATH", joined_py_path)
        .current_dir(&repo_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    unsafe {
        cmd.pre_exec(|| {
            if libc::setsid() == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| RvcsError::msg(format!("could not start python3 tracer: {e}")))?;
    let pid = child.id() as libc::pid_t;
    let out_rx = drain_pipe(child.stdout.take().unwrap());
    let err_rx = drain_pipe(child.stderr.take().unwrap());

    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    let mut exited = false;
    let mut out_buf = None;
    let mut err_buf = None;
    let complete = loop {
        if !exited {
            exited = waitid_exited(pid)?;
        }
        if out_buf.is_none() {
            out_buf = try_drained(&out_rx);
        }
        if err_buf.is_none() {
            err_buf = try_drained(&err_rx);
        }
        if exited && out_buf.is_some() && err_buf.is_some() {
            break true;
        }
        if Instant::now() >= deadline {
            break false;
        }
        thread::sleep(Duration::from_millis(2));
    };

    unsafe {
        let _ = libc::killpg(pid, libc::SIGKILL);
    }
    let status = child.wait()?;
    if !complete {
        return Err(RvcsError::msg("Python trace execution timed out"));
    }
    if !status.success() {
        let code = status
            .code()
            .unwrap_or_else(|| -status.signal().unwrap_or(1));
        let err_bytes = err_buf.unwrap_or_default();
        let diag = String::from_utf8_lossy(&err_bytes);
        return Err(RvcsError::msg(format!(
            "Python trace runner exited with {code}: {}",
            diag.trim()
        )));
    }

    let produced = fs::read(&out_jsonl)?;
    let observations = parse_observations_payload(&produced)?;
    aggregate_and_build_table(sources, &sites, &observations, false)
}
