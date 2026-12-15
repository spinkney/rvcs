use std::collections::{BTreeSet, HashMap};
use std::fmt::Write as FmtWrite;
use std::io::{BufRead, BufReader, Read, Write as IoWrite};
use std::path::Path;
use std::process::{Command, Stdio};
use std::thread;

use rusqlite::Connection;

use crate::error::{Result, RvcsError};
use crate::json_util::encoded;
use crate::numbering;
use crate::store::{self, TreeEntry, TreeMap};

fn run_git(work_dir: &Path, args: &[&str]) -> Result<Vec<u8>> {
    let out = Command::new("git")
        .arg("--no-replace-objects")
        .args(args)
        .current_dir(work_dir)
        .output()
        .map_err(|e| RvcsError::msg(format!("could not invoke git: {e}")))?;
    if !out.status.success() {
        let diag = String::from_utf8_lossy(&out.stderr);
        return Err(RvcsError::msg(format!("git {:?} failed: {}", args, diag.trim())));
    }
    Ok(out.stdout)
}

/// Resolve each ref once. All subsequent reads use the immutable commit ID.
pub(crate) fn resolve_commit(repo: &Path, reference: &str) -> Result<String> {
    resolve_id(repo, &format!("{reference}^{{commit}}"))
}

pub(crate) fn resolve_tree(repo: &Path, commit: &str) -> Result<String> {
    resolve_id(repo, &format!("{commit}^{{tree}}"))
}

fn resolve_id(repo: &Path, spec: &str) -> Result<String> {
    let raw = run_git(repo, &["rev-parse", "--verify", "--end-of-options", spec])?;
    let id = String::from_utf8_lossy(&raw);
    let id = id.trim();
    if !matches!(id.len(), 40 | 64) || !store::is_hex_range(id, id.len(), id.len()) {
        return Err(RvcsError::msg("invalid Git object ID"));
    }
    Ok(id.to_owned())
}

/// Read only the selected regular file. Unrelated symlinks and submodules need
/// no checkout or interpretation when comparing a self-contained policy.
pub(crate) fn read_blob(repo: &Path, tree: &str, path: &str) -> Result<(String, Vec<u8>)> {
    let raw = run_git(
        repo,
        &[
            "--literal-pathspecs",
            "ls-tree",
            "--full-tree",
            "-z",
            tree,
            "--",
            path,
        ],
    )?;
    let record = raw
        .strip_suffix(&[0])
        .and_then(|b| std::str::from_utf8(b).ok());
    let (meta, name) = record
        .and_then(|s| s.split_once('\t'))
        .ok_or_else(|| RvcsError::msg(format!("missing Git file {path:?} at {tree}")))?;
    let mut parts = meta.split_whitespace();
    if name != path
        || !matches!(parts.next(), Some("100644" | "100755"))
        || parts.next() != Some("blob")
    {
        return Err(RvcsError::msg(format!(
            "expected a regular Git file at {tree}:{path}"
        )));
    }
    let oid = parts
        .next()
        .ok_or_else(|| RvcsError::msg("missing Git blob ID"))?;
    Ok((oid.to_owned(), run_git(repo, &["cat-file", "blob", oid])?))
}

pub fn import_revision(
    db: &Connection,
    work_dir: &Path,
    git_rev: &str,
    branch: &str,
    message: Option<&str>,
    skip_unsupported: bool,
) -> Result<String> {
    if let Some(m) = message {
        if m.trim().is_empty() {
            return Err(RvcsError::msg("a commit message is required"));
        }
    }
    // Validate branch existence before running bulk git reads.
    let _ = store::tip(db, branch)?;

    let commit_sha = resolve_commit(work_dir, git_rev)?;

    let subj_raw = run_git(work_dir, &["log", "-1", "--format=%s", &commit_sha])?;
    let subject = String::from_utf8_lossy(&subj_raw).trim().to_string();

    let snapshot = read_snapshot(
        work_dir,
        &commit_sha,
        SnapshotPolicy::Import { skip_unsupported },
    )?;
    let short = &commit_sha[..commit_sha.len().min(12)];
    let default_msg = if subject.is_empty() {
        format!("Import git {short}")
    } else {
        format!("Import git {short}: {subject}")
    };
    let commit_msg = message.unwrap_or(&default_msg);

    store::with_transaction(db, true, || {
        let parent = store::tip(db, branch)?;
        let previous = store::snapshot(db, parent.as_deref())?;
        let entries = snapshot.store_files(db)?;
        if let Some(ref existing) = parent {
            if entries == previous {
                return Ok(existing.clone());
            }
        }
        store::record_tree(db, branch, &entries, commit_msg, parent.as_deref(), None)
    })
}

enum SnapshotPolicy {
    Import { skip_unsupported: bool },
    Check,
}

struct Snapshot {
    files: Vec<(String, String, bool)>,
    blobs: HashMap<String, Vec<u8>>,
}

impl Snapshot {
    fn store_files(&self, db: &Connection) -> Result<TreeMap> {
        let mut entries = TreeMap::new();
        for (key, git_oid, executable) in &self.files {
            let bytes = &self.blobs[git_oid];
            let blob = store::put(db, "blob", bytes)?;
            entries.insert(
                key.clone(),
                TreeEntry {
                    blob,
                    executable: *executable,
                },
            );
        }
        Ok(entries)
    }
}

/// A case check must stage the entire Git tree. Never omit a file or create
/// a history entry in the user's checkout.
pub(crate) fn store_checked_tree(db: &Connection, repo: &Path, tree: &str) -> Result<String> {
    let snapshot = read_snapshot(repo, tree, SnapshotPolicy::Check)?;
    store::with_transaction(db, true, || {
        let entries = snapshot.store_files(db)?;
        store::put(db, "tree", &encoded(&store::tree_to_value(&entries)))
    })
}

fn read_snapshot(work_dir: &Path, treeish: &str, policy: SnapshotPolicy) -> Result<Snapshot> {
    let ls_raw = run_git(work_dir, &["ls-tree", "--full-tree", "-r", "-z", treeish])?;
    let mut staged_meta: Vec<(String, String, bool)> = Vec::new();
    let mut unique_oids: Vec<String> = Vec::new();
    let mut seen_oids: HashMap<String, usize> = HashMap::new();

    for record in ls_raw.split(|&b| b == 0) {
        if record.is_empty() {
            continue;
        }
        let Some(tab_pos) = record.iter().position(|&b| b == b'\t') else {
            return Err(RvcsError::msg("malformed git ls-tree entry"));
        };
        let header = std::str::from_utf8(&record[..tab_pos])
            .map_err(|_| RvcsError::msg("malformed git ls-tree header"))?;
        let path_str = std::str::from_utf8(&record[tab_pos + 1..])
            .map_err(|_| RvcsError::msg("non-UTF-8 path in Git tree"))?;

        if path_str == ".rvcs" || path_str.starts_with(".rvcs/") {
            if matches!(policy, SnapshotPolicy::Check) {
                return Err(RvcsError::msg(format!(
                    "cannot stage reserved Git path {path_str:?}"
                )));
            }
            continue;
        }

        let mut parts = header.split_whitespace();
        let (Some(mode), Some(kind), Some(oid)) = (parts.next(), parts.next(), parts.next()) else {
            return Err(RvcsError::msg("malformed git ls-tree header"));
        };

        let executable = match (mode, kind) {
            ("100644", "blob") => false,
            ("100755", "blob") => true,
            ("120000", _) | ("160000", _) => {
                if matches!(
                    policy,
                    SnapshotPolicy::Import {
                        skip_unsupported: true
                    }
                ) {
                    continue;
                }
                return Err(RvcsError::msg(format!(
                    "unsupported Git entry {path_str:?} (mode {mode})"
                )));
            }
            _ => {
                return Err(RvcsError::msg(format!(
                    "unsupported Git entry {path_str:?} ({mode} {kind})"
                )));
            }
        };

        let key = store::path_key(path_str)?;
        if !seen_oids.contains_key(oid) {
            seen_oids.insert(oid.to_string(), unique_oids.len());
            unique_oids.push(oid.to_string());
        }
        staged_meta.push((key, oid.to_string(), executable));
    }

    let mut git_blobs: HashMap<String, Vec<u8>> = HashMap::with_capacity(unique_oids.len());
    if !unique_oids.is_empty() {
        let mut child = Command::new("git")
            .args(["--no-replace-objects", "cat-file", "--batch"])
            .current_dir(work_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| RvcsError::msg(format!("could not invoke git cat-file: {e}")))?;

        let mut stdin = child.stdin.take().unwrap();
        let oids_for_writer = unique_oids.clone();
        let writer = thread::spawn(move || -> std::io::Result<()> {
            for oid in &oids_for_writer {
                stdin.write_all(oid.as_bytes())?;
                stdin.write_all(b"\n")?;
            }
            Ok(())
        });

        let mut reader = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        for expected_oid in &unique_oids {
            line.clear();
            let read_n = reader.read_line(&mut line)?;
            if read_n == 0 {
                return Err(RvcsError::msg("unexpected EOF from git cat-file --batch"));
            }
            let mut hdr = line.split_whitespace();
            let (Some(got_oid), Some(got_kind), Some(size_str)) =
                (hdr.next(), hdr.next(), hdr.next())
            else {
                return Err(RvcsError::msg(format!(
                    "unexpected git cat-file header: {}",
                    line.trim()
                )));
            };
            if got_oid != expected_oid || got_kind != "blob" {
                return Err(RvcsError::msg(format!(
                    "unexpected git cat-file object: {}",
                    line.trim()
                )));
            }
            let size: usize = size_str
                .parse()
                .map_err(|_| RvcsError::msg("invalid blob size from git cat-file"))?;
            let mut payload = vec![0u8; size];
            reader.read_exact(&mut payload)?;
            let mut lf = [0u8; 1];
            reader.read_exact(&mut lf)?;
            git_blobs.insert(expected_oid.clone(), payload);
        }

        let _ = writer.join();
        let status = child.wait()?;
        if !status.success() {
            return Err(RvcsError::msg("git cat-file --batch failed"));
        }
    }

    Ok(Snapshot {
        files: staged_meta,
        blobs: git_blobs,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DiffOp {
    Equal(usize, usize),
    Delete(usize),
    Insert(usize),
}

fn split_diff_lines(text: &str) -> Vec<(&str, bool)> {
    if text.is_empty() {
        return Vec::new();
    }
    let mut lines = Vec::new();
    let bytes = text.as_bytes();
    let mut start = 0usize;
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            lines.push((&text[start..idx], true));
            start = idx + 1;
        }
    }
    if start < text.len() {
        lines.push((&text[start..], false));
    }
    lines
}

fn myers_diff<T: Eq>(old: &[T], new: &[T]) -> Vec<DiffOp> {
    let n = old.len();
    let m = new.len();
    if n == 0 && m == 0 {
        return Vec::new();
    }
    if n == 0 {
        return (0..m).map(DiffOp::Insert).collect();
    }
    if m == 0 {
        return (0..n).map(DiffOp::Delete).collect();
    }

    let max_d = n + m;
    // Fall back to a single replacement block if the edit distance space is huge.
    if max_d > 16_000 {
        let mut prefix = 0usize;
        while prefix < n && prefix < m && old[prefix] == new[prefix] {
            prefix += 1;
        }
        let mut suffix = 0usize;
        while prefix + suffix < n
            && prefix + suffix < m
            && old[n - 1 - suffix] == new[m - 1 - suffix]
        {
            suffix += 1;
        }
        let mut ops = Vec::with_capacity(n + m);
        for i in 0..prefix {
            ops.push(DiffOp::Equal(i, i));
        }
        for i in prefix..(n - suffix) {
            ops.push(DiffOp::Delete(i));
        }
        for j in prefix..(m - suffix) {
            ops.push(DiffOp::Insert(j));
        }
        for k in 0..suffix {
            ops.push(DiffOp::Equal(n - suffix + k, m - suffix + k));
        }
        return ops;
    }

    let offset = max_d as isize;
    let mut v = vec![0isize; 2 * max_d + 1];
    let mut trace: Vec<Vec<isize>> = Vec::new();
    let mut found_d = max_d;

    'outer: for d in 0..=max_d {
        trace.push(v.clone());
        let d_i = d as isize;
        let mut k = -d_i;
        while k <= d_i {
            let idx = (k + offset) as usize;
            let mut x = if k == -d_i || (k != d_i && v[idx - 1] < v[idx + 1]) {
                v[idx + 1]
            } else {
                v[idx - 1] + 1
            };
            let mut y = x - k;
            while (x as usize) < n && (y as usize) < m && old[x as usize] == new[y as usize] {
                x += 1;
                y += 1;
            }
            v[idx] = x;
            if (x as usize) >= n && (y as usize) >= m {
                found_d = d;
                break 'outer;
            }
            k += 2;
        }
    }

    let mut ops = Vec::new();
    let mut x = n as isize;
    let mut y = m as isize;
    for d in (1..=found_d).rev() {
        let prev_v = &trace[d];
        let d_i = d as isize;
        let k = x - y;
        let idx = (k + offset) as usize;
        let prev_k = if k == -d_i || (k != d_i && prev_v[idx - 1] < prev_v[idx + 1]) {
            k + 1
        } else {
            k - 1
        };
        let prev_x = prev_v[(prev_k + offset) as usize];
        let prev_y = prev_x - prev_k;

        while x > prev_x && y > prev_y {
            x -= 1;
            y -= 1;
            ops.push(DiffOp::Equal(x as usize, y as usize));
        }
        if x == prev_x {
            y -= 1;
            ops.push(DiffOp::Insert(y as usize));
        } else {
            x -= 1;
            ops.push(DiffOp::Delete(x as usize));
        }
    }
    while x > 0 && y > 0 {
        x -= 1;
        y -= 1;
        ops.push(DiffOp::Equal(x as usize, y as usize));
    }
    ops.reverse();
    ops
}

fn decode_text_blob<'a>(bytes: &'a [u8], path: &str) -> Result<&'a str> {
    if bytes.contains(&0) {
        return Err(RvcsError::msg(format!(
            "cannot format a text unified diff for binary path {path}; use rvcs proposal or rvcs export"
        )));
    }
    std::str::from_utf8(bytes).map_err(|_| {
        RvcsError::msg(format!(
            "cannot format a text unified diff for binary path {path}; use rvcs proposal or rvcs export"
        ))
    })
}

fn mode_str(executable: bool) -> &'static str {
    if executable { "100755" } else { "100644" }
}

fn emit_hunks(out: &mut String, old_lines: &[(&str, bool)], new_lines: &[(&str, bool)]) {
    const CONTEXT: usize = 3;
    let ops = myers_diff(old_lines, new_lines);
    let change_indices: Vec<usize> = ops
        .iter()
        .enumerate()
        .filter_map(|(i, op)| (!matches!(op, DiffOp::Equal(_, _))).then_some(i))
        .collect();
    if change_indices.is_empty() {
        return;
    }

    let mut groups: Vec<(usize, usize)> = Vec::new();
    for &idx in &change_indices {
        let start = idx.saturating_sub(CONTEXT);
        let end = (idx + CONTEXT + 1).min(ops.len());
        if let Some(last) = groups.last_mut() {
            if start <= last.1 {
                last.1 = end;
                continue;
            }
        }
        groups.push((start, end));
    }

    for (g_start, g_end) in groups {
        let slice = &ops[g_start..g_end];
        let mut old_count = 0usize;
        let mut new_count = 0usize;
        let mut first_old: Option<usize> = None;
        let mut first_new: Option<usize> = None;

        for op in slice {
            match *op {
                DiffOp::Equal(oi, ni) => {
                    first_old.get_or_insert(oi + 1);
                    first_new.get_or_insert(ni + 1);
                    old_count += 1;
                    new_count += 1;
                }
                DiffOp::Delete(oi) => {
                    first_old.get_or_insert(oi + 1);
                    old_count += 1;
                }
                DiffOp::Insert(ni) => {
                    first_new.get_or_insert(ni + 1);
                    new_count += 1;
                }
            }
        }

        let old_start = if old_count == 0 {
            0
        } else {
            first_old.unwrap_or(1)
        };
        let new_start = if new_count == 0 {
            0
        } else {
            first_new.unwrap_or(1)
        };

        let _ = writeln!(out, "@@ -{old_start},{old_count} +{new_start},{new_count} @@");
        for op in slice {
            let (prefix, (line, has_lf)) = match *op {
                DiffOp::Equal(oi, _) => (' ', old_lines[oi]),
                DiffOp::Delete(oi) => ('-', old_lines[oi]),
                DiffOp::Insert(ni) => ('+', new_lines[ni]),
            };
            let _ = writeln!(out, "{prefix}{line}");
            if !has_lf {
                out.push_str("\\ No newline at end of file\n");
            }
        }
    }
}

pub fn unified_patch(
    db: &Connection,
    base_tree_id: &str,
    cand_tree_id: &str,
    filter_path: Option<&str>,
) -> Result<String> {
    let base = numbering::entries(db, base_tree_id)?;
    let cand = numbering::entries(db, cand_tree_id)?;

    let chosen_key = match filter_path {
        Some(p) => {
            let k = store::path_key(p)?;
            if !base.contains_key(&k) && !cand.contains_key(&k) {
                return Err(RvcsError::msg(format!(
                    "path is absent from baseline and candidate trees: {k}"
                )));
            }
            Some(k)
        }
        None => None,
    };

    let mut all_paths: BTreeSet<&str> = BTreeSet::new();
    if let Some(ref k) = chosen_key {
        all_paths.insert(k.as_str());
    } else {
        all_paths.extend(base.keys().map(String::as_str));
        all_paths.extend(cand.keys().map(String::as_str));
    }

    let mut out = String::new();
    for path in all_paths {
        let old_entry = base.get(path);
        let new_entry = cand.get(path);
        if old_entry == new_entry {
            continue;
        }

        let _ = writeln!(out, "diff --git a/{path} b/{path}");
        match (old_entry, new_entry) {
            (None, Some(ne)) => {
                let _ = writeln!(out, "new file mode {}", mode_str(ne.executable));
                let new_bytes = store::get(db, &ne.blob, "blob")?;
                let new_text = decode_text_blob(&new_bytes, path)?;
                if !new_text.is_empty() {
                    out.push_str("--- /dev/null\n");
                    let _ = writeln!(out, "+++ b/{path}");
                    let new_lines = split_diff_lines(new_text);
                    emit_hunks(&mut out, &[], &new_lines);
                }
            }
            (Some(oe), None) => {
                let _ = writeln!(out, "deleted file mode {}", mode_str(oe.executable));
                let old_bytes = store::get(db, &oe.blob, "blob")?;
                let old_text = decode_text_blob(&old_bytes, path)?;
                if !old_text.is_empty() {
                    let _ = writeln!(out, "--- a/{path}");
                    out.push_str("+++ /dev/null\n");
                    let old_lines = split_diff_lines(old_text);
                    emit_hunks(&mut out, &old_lines, &[]);
                }
            }
            (Some(oe), Some(ne)) => {
                if oe.executable != ne.executable {
                    let _ = writeln!(out, "old mode {}", mode_str(oe.executable));
                    let _ = writeln!(out, "new mode {}", mode_str(ne.executable));
                }
                if oe.blob != ne.blob {
                    let old_bytes = store::get(db, &oe.blob, "blob")?;
                    let new_bytes = store::get(db, &ne.blob, "blob")?;
                    let old_text = decode_text_blob(&old_bytes, path)?;
                    let new_text = decode_text_blob(&new_bytes, path)?;
                    let _ = writeln!(out, "--- a/{path}");
                    let _ = writeln!(out, "+++ b/{path}");
                    let old_lines = split_diff_lines(old_text);
                    let new_lines = split_diff_lines(new_text);
                    emit_hunks(&mut out, &old_lines, &new_lines);
                }
            }
            (None, None) => {}
        }
    }
    Ok(out)
}
