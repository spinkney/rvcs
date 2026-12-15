use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ffi::CString;
use std::fs::{self, File};
use std::io::Read;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use rusqlite::Connection;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::error::{Result, RvcsError};
use crate::json_util::{StrictJson, encoded, parse_strict_json};
use crate::martingales::Mixture;
use crate::numbering;
use crate::rational::{rat_int, rat_str, rate_from_json};
use crate::store::{self, TreeEntry, TreeMap};

fn parse_command(value: Option<&StrictJson>) -> Result<Vec<String>> {
    let Some(arr) = value.and_then(|v| v.as_array()) else {
        return Err(RvcsError::msg(
            "a command must be an argv array with an executable",
        ));
    };
    if arr.is_empty() {
        return Err(RvcsError::msg(
            "a command must be an argv array with an executable",
        ));
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(s) = item.as_str() else {
            return Err(RvcsError::msg(
                "a command must be an argv array with an executable",
            ));
        };
        out.push(s.to_string());
    }
    if out[0].is_empty() {
        return Err(RvcsError::msg(
            "a command must be an argv array with an executable",
        ));
    }
    Ok(out)
}

fn parse_strings(value: Option<&StrictJson>, label: &str) -> Result<Vec<String>> {
    let Some(v) = value else {
        return Ok(Vec::new());
    };
    let Some(arr) = v.as_array() else {
        return Err(RvcsError::msg(format!(
            "{label} must be a list of nonempty strings"
        )));
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(s) = item.as_str() else {
            return Err(RvcsError::msg(format!(
                "{label} must be a list of nonempty strings"
            )));
        };
        if s.is_empty() {
            return Err(RvcsError::msg(format!(
                "{label} must be a list of nonempty strings"
            )));
        }
        out.push(s.to_string());
    }
    Ok(out)
}

fn parse_required_strings(value: Option<&StrictJson>, label: &str) -> Result<Vec<String>> {
    if value.is_none() {
        return Err(RvcsError::msg(format!(
            "{label} must be a list of nonempty strings"
        )));
    }
    parse_strings(value, label)
}

fn is_executable_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    let Ok(cpath) = CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    // Match `shutil.which(..., mode=os.F_OK | os.X_OK)` on POSIX.
    unsafe { libc::access(cpath.as_ptr(), libc::X_OK) == 0 }
}

pub fn which_executable(name: &str) -> Option<PathBuf> {
    let candidate = Path::new(name);
    if name.contains('/') {
        return is_executable_file(candidate).then(|| candidate.to_path_buf());
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let base = if dir.as_os_str().is_empty() {
            Path::new(".")
        } else {
            dir.as_path()
        };
        let joined = base.join(name);
        if is_executable_file(&joined) {
            return Some(joined);
        }
    }
    None
}

pub fn check_tools<'a, I>(names: I, tree: &TreeMap) -> Result<Value>
where
    I: IntoIterator<Item = &'a str>,
{
    check_tools_with_build(names, tree, false)
}

pub fn check_tools_with_build<'a, I>(
    names: I,
    tree: &TreeMap,
    allow_built_artifacts: bool,
) -> Result<Value>
where
    I: IntoIterator<Item = &'a str>,
{
    let unique: BTreeSet<&str> = names.into_iter().collect();
    let mut result = serde_json::Map::new();
    for name in unique {
        if name.contains('/') && !Path::new(name).is_absolute() {
            let key = store::path_key(name)?;
            match tree.get(&key) {
                Some(entry) if entry.executable => {
                    result.insert(
                        name.to_string(),
                        json!({
                            "source": "tree",
                            "path": key,
                        }),
                    );
                }
                None if allow_built_artifacts => {
                    result.insert(
                        name.to_string(),
                        json!({
                            "source": "build",
                            "path": key,
                        }),
                    );
                }
                _ => {
                    return Err(RvcsError::msg(format!(
                        "expected a committed executable at {key}"
                    )));
                }
            }
            continue;
        }
        let found = which_executable(name)
            .ok_or_else(|| RvcsError::msg(format!("executable unavailable: {name}")))?;
        let resolved = fs::canonicalize(&found)?;
        let mut handle = File::open(&resolved)?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            let n = handle.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        let resolved_str = resolved.to_string_lossy().into_owned();
        result.insert(
            name.to_string(),
            json!({
                "source": "host",
                "path": resolved_str,
                "sha256": hex::encode(hasher.finalize()),
            }),
        );
    }
    Ok(Value::Object(result))
}

/// Match Python `bytes.splitlines(keepends=True)`.
fn splitlines_keepends(data: &[u8]) -> Vec<&[u8]> {
    let mut lines = Vec::new();
    let mut i = 0;
    let mut line_start = 0;
    while i < data.len() {
        match data[i] {
            b'\r' => {
                if data.get(i + 1) == Some(&b'\n') {
                    i += 2;
                } else {
                    i += 1;
                }
                lines.push(&data[line_start..i]);
                line_start = i;
            }
            b'\n' | 0x0b | 0x0c | 0x1c | 0x1d | 0x1e => {
                i += 1;
                lines.push(&data[line_start..i]);
                line_start = i;
            }
            _ => i += 1,
        }
    }
    if line_start < data.len() {
        lines.push(&data[line_start..]);
    }
    lines
}

fn is_nonblank_bytes(line: &[u8]) -> bool {
    line.iter()
        .any(|b| !matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c))
}

struct LiteralEdit {
    name: String,
    path: String,
    code: Vec<u8>,
    start: usize,
    end: usize,
    replacement: Vec<u8>,
}

fn literal_edits(
    db: &Connection,
    tree: &TreeMap,
    config: &BTreeMap<String, StrictJson>,
) -> Result<Vec<LiteralEdit>> {
    let mut out = Vec::new();
    let get_source = |key: &str| -> Result<Vec<u8>> {
        let entry = tree
            .get(key)
            .ok_or_else(|| RvcsError::msg(format!("untracked edit source: {key}")))?;
        store::get(db, &entry.blob, "blob")
    };

    for path in parse_strings(config.get("scan_duplicates"), "scan_duplicates")? {
        let key = store::path_key(&path)?;
        let data = get_source(&key)?;
        let mut previous: Option<&[u8]> = None;
        let mut offset = 0usize;
        for (idx, line) in splitlines_keepends(&data).into_iter().enumerate() {
            let line_number = idx + 1;
            if previous == Some(line) && is_nonblank_bytes(line) {
                out.push(LiteralEdit {
                    name: format!("delete duplicate line {line_number} in {key}"),
                    path: key.clone(),
                    code: data.clone(),
                    start: offset,
                    end: offset + line.len(),
                    replacement: Vec::new(),
                });
            }
            previous = Some(line);
            offset += line.len();
        }
    }

    if let Some(explicit_val) = config.get("edits") {
        let explicit = explicit_val
            .as_array()
            .ok_or_else(|| RvcsError::msg("edits must be a list"))?;
        let allowed_edit_fields: HashSet<&str> = [
            "name",
            "path",
            "match",
            "start",
            "end",
            "replacement",
            "replacement_hex",
        ]
        .into_iter()
        .collect();

        for item in explicit {
            let edit = item
                .as_object()
                .ok_or_else(|| RvcsError::msg("each explicit edit needs a name and path"))?;
            let name = edit
                .get("name")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| RvcsError::msg("each explicit edit needs a name and path"))?;
            let raw_path = edit
                .get("path")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| RvcsError::msg("each explicit edit needs a name and path"))?;
            if edit.keys().any(|k| !allowed_edit_fields.contains(k.as_str())) {
                return Err(RvcsError::msg("unknown field in explicit edit"));
            }
            let key = store::path_key(raw_path)?;
            let data = get_source(&key)?;

            let (start, end) = if let Some(match_val) = edit.get("match") {
                if edit.contains_key("start") || edit.contains_key("end") {
                    return Err(RvcsError::msg(
                        "an explicit edit needs a unique nonempty match or a byte span",
                    ));
                }
                let match_str = match_val
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        RvcsError::msg(
                            "an explicit edit needs a unique nonempty match or a byte span",
                        )
                    })?;
                let needle = match_str.as_bytes();
                let first = data
                    .windows(needle.len())
                    .position(|w| w == needle)
                    .ok_or_else(|| {
                        RvcsError::msg(format!("edit match must occur exactly once in {key}"))
                    })?;
                let second = data[first + 1..]
                    .windows(needle.len())
                    .position(|w| w == needle);
                if second.is_some() {
                    return Err(RvcsError::msg(format!(
                        "edit match must occur exactly once in {key}"
                    )));
                }
                (first, first + needle.len())
            } else {
                let s = edit
                    .get("start")
                    .and_then(|v| v.as_exact_i64())
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| {
                        RvcsError::msg(format!("invalid half-open byte span in {key}"))
                    })?;
                let e = edit
                    .get("end")
                    .and_then(|v| v.as_exact_i64())
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| {
                        RvcsError::msg(format!("invalid half-open byte span in {key}"))
                    })?;
                if !(s < e && e <= data.len()) {
                    return Err(RvcsError::msg(format!(
                        "invalid half-open byte span in {key}"
                    )));
                }
                (s, e)
            };

            let replacement = if let Some(hex_val) = edit.get("replacement_hex") {
                if edit.contains_key("replacement") {
                    return Err(RvcsError::msg("choose one replacement encoding"));
                }
                let hex_str = hex_val
                    .as_str()
                    .ok_or_else(|| RvcsError::msg("choose one replacement encoding"))?;
                // Python `bytes.fromhex` ignores ASCII whitespace inside hex strings.
                let stripped: String = hex_str
                    .chars()
                    .filter(|c| !c.is_ascii_whitespace())
                    .collect();
                hex::decode(&stripped)
                    .map_err(|_| RvcsError::msg("invalid hexadecimal replacement_hex"))?
            } else if let Some(rep_val) = edit.get("replacement") {
                let rep_str = rep_val.as_str().ok_or_else(|| {
                    RvcsError::msg("replacement must be UTF-8 text or use replacement_hex")
                })?;
                rep_str.as_bytes().to_vec()
            } else {
                Vec::new()
            };

            if replacement.len() >= end - start {
                return Err(RvcsError::msg(
                    "a simplification candidate must save at least one byte",
                ));
            }

            out.push(LiteralEdit {
                name: name.to_string(),
                path: key,
                code: data,
                start,
                end,
                replacement,
            });
        }
    }

    Ok(out)
}

fn revision_edits(
    db: &Connection,
    baseline: &TreeMap,
    config: &BTreeMap<String, StrictJson>,
) -> Result<Vec<(String, Value)>> {
    let Some(proposals_val) = config.get("revision_edits") else {
        return Ok(Vec::new());
    };
    let proposals = proposals_val
        .as_array()
        .ok_or_else(|| RvcsError::msg("revision_edits must be a list"))?;
    let allowed: HashSet<&str> = ["revision", "name", "paths"].into_iter().collect();
    let mut out = Vec::new();

    for item in proposals {
        let obj = item.as_object().ok_or_else(|| {
            RvcsError::msg("a revision edit needs a name, revision and source paths")
        })?;
        let name = obj
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                RvcsError::msg("a revision edit needs a name, revision and source paths")
            })?;
        let rev_spec = obj
            .get("revision")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                RvcsError::msg("a revision edit needs a name, revision and source paths")
            })?;
        if obj.keys().any(|k| !allowed.contains(k.as_str())) {
            return Err(RvcsError::msg("unknown field in revision edit"));
        }
        let rev = store::resolve(db, rev_spec)?;
        let alternate = store::snapshot(db, Some(&rev))?;
        let raw_paths = parse_required_strings(obj.get("paths"), "revision edit paths")?;
        let mut paths = BTreeSet::new();
        for p in raw_paths {
            paths.insert(store::path_key(&p)?);
        }
        let mut candidate = baseline.clone();
        let mut changes = Vec::new();
        let mut saving: i64 = 0;

        for path in paths {
            let a = baseline.get(&path);
            let b = alternate.get(&path);
            if a == b {
                continue;
            }
            if let Some(old_e) = a {
                saving += store::get(db, &old_e.blob, "blob")?.len() as i64;
            }
            if let Some(new_e) = b {
                saving -= store::get(db, &new_e.blob, "blob")?.len() as i64;
                candidate.insert(path.clone(), new_e.clone());
            } else {
                candidate.remove(&path);
            }
            changes.push(json!({
                "path": path,
                "old": a,
                "new": b,
            }));
        }

        if saving <= 0 || !store::path_collisions(candidate.keys().map(String::as_str)).is_empty() {
            return Err(RvcsError::msg(
                "the selected revision paths must form a valid tree with a positive net byte saving",
            ));
        }
        let candidate_tree = store::put(db, "tree", &encoded(&store::tree_to_value(&candidate)))?;
        out.push((
            candidate_tree.clone(),
            json!({
                "name": name,
                "source_revision": rev,
                "changes": changes,
                "bytes_saved": saving,
                "candidate_tree": candidate_tree,
            }),
        ));
    }

    Ok(out)
}

/// The same adapter, seed and tool rules apply to planned edits and Git checks.
pub(crate) fn execution_contract(
    tree: &TreeMap,
    config: &BTreeMap<String, StrictJson>,
) -> Result<Value> {
    let allowed: HashSet<&str> = [
        "build",
        "runner",
        "sampler",
        "track_tools",
        "timeout_seconds",
        "discovery_seeds",
        "epsilon",
        "alpha",
        "mixture",
        "scan_duplicates",
        "edits",
        "revision_edits",
        "observer",
        "workload",
        "environment",
    ]
    .into_iter()
    .collect();

    let mut unknown: Vec<&String> = config
        .keys()
        .filter(|k| !allowed.contains(k.as_str()))
        .collect();
    if !unknown.is_empty() {
        unknown.sort();
        return Err(RvcsError::msg(format!(
            "unknown contract fields: {unknown:?}"
        )));
    }

    for field in ["observer", "workload", "environment"] {
        if let Some(v) = config.get(field) {
            if v.as_str().is_none() {
                return Err(RvcsError::msg(
                    "observer, workload and environment descriptions must be text",
                ));
            }
        }
    }

    let build = if let Some(b_val) = config.get("build") {
        Some(parse_command(Some(b_val))?)
    } else {
        None
    };
    let runner = parse_command(config.get("runner"))?;
    let sampler = if let Some(s_val) = config.get("sampler") {
        Some(parse_command(Some(s_val))?)
    } else {
        None
    };

    if let Some(ref b) = build {
        // The build command itself runs before any artifact exists, so it must resolve now.
        check_tools(std::iter::once(b[0].as_str()), tree)?;
    }

    let mut tools = vec![runner[0].clone()];
    if let Some(ref b) = build {
        tools.push(b[0].clone());
    }
    if let Some(ref s) = sampler {
        tools.push(s[0].clone());
    }
    tools.extend(parse_strings(config.get("track_tools"), "track_tools")?);
    let fingerprints =
        check_tools_with_build(tools.iter().map(String::as_str), tree, build.is_some())?;

    let seeds = parse_strings(config.get("discovery_seeds"), "discovery_seeds")?;
    if seeds.iter().any(|seed| !store::is_hex_range(seed, 32, 32)) {
        return Err(RvcsError::msg(
            "discovery seeds must be 32 lowercase hexadecimal digits",
        ));
    }

    let timeout = match config.get("timeout_seconds") {
        None => 30u64,
        Some(v) => v
            .as_exact_u64()
            .filter(|&t| t >= 1)
            .ok_or_else(|| RvcsError::msg("timeout_seconds must be a positive integer"))?,
    };

    let observer = config
        .get("observer")
        .and_then(|v| v.as_str())
        .unwrap_or("exact adapter stdout bytes on successful execution");
    let workload = config
        .get("workload")
        .and_then(|v| v.as_str())
        .unwrap_or("uniform 128-bit tape through the pinned sampler");
    let environment = config
        .get("environment")
        .and_then(|v| v.as_str())
        .unwrap_or("local adapter environment");

    let mut execution = json!({
        "runner": runner,
        "sampler": sampler,
        "external_tools": fingerprints,
        "timeout_seconds": timeout,
        "discovery_seeds": seeds,
        "observer": observer,
        "workload": workload,
        "environment": environment,
    });
    if let Some(b) = build {
        execution["build"] = json!(b);
    }
    Ok(execution)
}

pub fn register(db: &Connection, rev: &str, config_path: &str) -> Result<(String, Value)> {
    let revision = store::resolve(db, rev)?;
    let tree_id = numbering::revision_tree(db, &revision)?;
    let tree = numbering::entries(db, &tree_id)?;
    let key = store::path_key(config_path)?;
    let (blob, data) = store::read_file(db, &revision, &key)?;
    let config_json = parse_strict_json(&data, "duplicate key in JSON artifact")?;
    let config = config_json
        .as_object()
        .ok_or_else(|| RvcsError::msg("expected an audit contract object"))?;

    let execution = execution_contract(&tree, config)?;
    let alpha = rate_from_json(config.get("alpha"), "1/20", "alpha")?;
    let epsilon = rate_from_json(config.get("epsilon"), "1/100", "epsilon")?;
    let mixture = match config.get("mixture") {
        None => Mixture::TwoPoint,
        Some(value) => Mixture::parse(value.as_str().unwrap_or(""))?,
    };

    store::with_transaction(db, true, || {
        let mut edits = Vec::new();
        let mut seen = HashSet::new();

        for le in literal_edits(db, &tree, config)? {
            let mut modified = Vec::with_capacity(
                le.code.len() - (le.end - le.start) + le.replacement.len(),
            );
            modified.extend_from_slice(&le.code[..le.start]);
            modified.extend_from_slice(&le.replacement);
            modified.extend_from_slice(&le.code[le.end..]);

            let new_blob = store::put(db, "blob", &modified)?;
            let mut candidate = tree.clone();
            let old_entry = &tree[&le.path];
            candidate.insert(
                le.path.clone(),
                TreeEntry {
                    blob: new_blob.clone(),
                    executable: old_entry.executable,
                },
            );
            let alt = store::put(db, "tree", &encoded(&store::tree_to_value(&candidate)))?;
            if !seen.insert(alt.clone()) {
                continue;
            }
            let mut old_frag = vec![b'F'];
            old_frag.extend_from_slice(&le.code[le.start..le.end]);
            let mut new_frag = vec![b'F'];
            new_frag.extend_from_slice(&le.replacement);
            let index = edits.len() + 1;
            edits.push(json!({
                "index": index,
                "name": le.name,
                "path": le.path,
                "start": le.start,
                "end": le.end,
                "old_blob": old_entry.blob,
                "new_blob": new_blob,
                "old_fragment_number": numbering::natural_hex(&old_frag),
                "new_fragment_number": numbering::natural_hex(&new_frag),
                "bytes_saved": (le.end - le.start) - le.replacement.len(),
                "candidate_tree": alt,
            }));
        }

        for (candidate_tree, mut rev_edit) in revision_edits(db, &tree, config)? {
            if seen.insert(candidate_tree) {
                let index = edits.len() + 1;
                if let Some(obj) = rev_edit.as_object_mut() {
                    obj.insert("index".to_string(), json!(index));
                }
                edits.push(rev_edit);
            }
        }

        if edits.is_empty() {
            return Err(RvcsError::msg("no shorter edit found in this contract"));
        }

        let per_candidate_alpha = &alpha / rat_int(edits.len());
        let mut plan = json!({
            "operation": "edit-plan",
            "model": "rvcs/paired-edit/v1",
            "revision": revision,
            "base_tree": tree_id,
            "contract_path": key,
            "contract_blob": blob,
            "edits": edits,
            "epsilon": rat_str(&epsilon),
            "family_alpha": rat_str(&alpha),
            "per_candidate_alpha": rat_str(&per_candidate_alpha),
        });
        for (key, value) in execution.as_object().unwrap() {
            plan[key] = value.clone();
        }
        // A plan without this field uses the two-point mixture, so existing plans and
        // contracts keep their IDs and their audit streams.
        if mixture != Mixture::TwoPoint {
            plan["mixture"] = json!(mixture.name());
        }
        let oid = store::attach_report(db, &plan, std::slice::from_ref(&revision))?;
        Ok((oid, plan))
    })
}

pub fn load(db: &Connection, reference: &str) -> Result<(String, Value)> {
    let oid = store::match_id(db, reference, "evidence")?;
    let raw = store::get(db, &oid, "evidence")?;
    let plan: Value = serde_json::from_slice(&raw)
        .map_err(|_| RvcsError::msg(format!("corrupt evidence JSON {oid}")))?;
    if plan.get("model").and_then(|v| v.as_str()) != Some("rvcs/paired-edit/v1")
        || plan.get("operation").and_then(|v| v.as_str()) != Some("edit-plan")
    {
        return Err(RvcsError::msg("expected a registered edit plan ID"));
    }
    Ok((oid, plan))
}
