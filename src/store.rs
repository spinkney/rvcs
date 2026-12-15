use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::error::{Result, RvcsError};
use crate::json_util::encoded;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TreeEntry {
    pub blob: String,
    pub executable: bool,
}

pub type TreeMap = BTreeMap<String, TreeEntry>;

pub fn object_id(kind: &str, data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(kind.as_bytes());
    hasher.update(b"\0");
    hasher.update(data);
    hex::encode(hasher.finalize())
}

pub fn with_transaction<T, F>(db: &Connection, write: bool, f: F) -> Result<T>
where
    F: FnOnce() -> Result<T>,
{
    db.execute_batch(if write { "BEGIN IMMEDIATE" } else { "BEGIN" })?;
    match f() {
        Ok(val) => {
            db.execute_batch("COMMIT")?;
            Ok(val)
        }
        Err(err) => {
            let _ = db.execute_batch("ROLLBACK");
            Err(err)
        }
    }
}

pub fn initialize(root: &Path) -> Result<()> {
    let directory = root.join(".rvcs");
    if let Ok(meta) = fs::symlink_metadata(&directory) {
        if meta.file_type().is_symlink() {
            return Err(RvcsError::msg("repository directory is a symbolic link"));
        }
    }
    fs::create_dir_all(&directory)?;
    let db = Connection::open(directory.join("store.db"))?;
    db.busy_timeout(Duration::from_secs(20))?;
    with_transaction(&db, true, || {
        let version: i64 = db.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        if version != 0 && version != 1 {
            return Err(RvcsError::msg(format!(
                "unsupported repository format {version}"
            )));
        }
        db.execute_batch(
            "CREATE TABLE IF NOT EXISTS objects (id TEXT PRIMARY KEY, kind TEXT NOT NULL, data BLOB NOT NULL);
             CREATE TABLE IF NOT EXISTS refs (name TEXT PRIMARY KEY, tip TEXT);
             CREATE TABLE IF NOT EXISTS evidence_at (revision TEXT, report TEXT, PRIMARY KEY (revision, report));
             INSERT OR IGNORE INTO refs VALUES ('main', NULL);
             PRAGMA user_version=1;",
        )?;
        Ok(())
    })
}

pub fn open_repo(root: &Path) -> Result<Connection> {
    let db_path = root.join(".rvcs").join("store.db");
    let db = Connection::open_with_flags(&db_path, OpenFlags::SQLITE_OPEN_READ_WRITE)?;
    db.busy_timeout(Duration::from_secs(20))?;
    let version: i64 = db.query_row("PRAGMA user_version", [], |r| r.get(0))?;
    if version != 1 {
        return Err(RvcsError::msg("unsupported repository format"));
    }
    Ok(db)
}

pub fn locate(start: &Path) -> Result<PathBuf> {
    for directory in start.ancestors() {
        let candidate = directory.join(".rvcs").join("store.db");
        if candidate.is_file() {
            return Ok(directory.to_path_buf());
        }
    }
    Err(RvcsError::msg(
        "no repository here or above this directory; run rvcs init",
    ))
}

pub fn path_key(raw: &str) -> Result<String> {
    if raw.is_empty() || raw.starts_with('/') || raw.contains('\\') || raw.contains('\0') {
        return Err(RvcsError::msg(format!(
            "expected a repository-relative file path, got {raw:?}"
        )));
    }
    let parts: Vec<&str> = raw
        .split('/')
        .filter(|part| !part.is_empty() && *part != ".")
        .collect();
    if parts.is_empty() || parts.contains(&"..") || parts[0] == ".rvcs" {
        return Err(RvcsError::msg(format!(
            "expected a repository-relative file path, got {raw:?}"
        )));
    }
    Ok(parts.join("/"))
}

pub fn read_working(root: &Path, key: &str) -> Result<(Vec<u8>, bool)> {
    let mut path = root.to_path_buf();
    for component in key.split('/') {
        path.push(component);
        let meta = fs::symlink_metadata(&path)?;
        if meta.file_type().is_symlink() {
            return Err(RvcsError::msg(format!(
                "symbolic links are outside this snapshot format: {key}"
            )));
        }
    }
    let meta = fs::metadata(&path)?;
    if meta.is_dir() {
        return Err(RvcsError::Io(io::Error::new(
            io::ErrorKind::IsADirectory,
            format!("expected a file, found a directory: {key}"),
        )));
    }
    if !meta.is_file() {
        return Err(RvcsError::msg(format!("expected a regular file: {key}")));
    }
    let mut stream = File::open(&path)?;
    let open_meta = stream.metadata()?;
    if !open_meta.is_file() {
        return Err(RvcsError::msg(format!("expected a regular file: {key}")));
    }
    let mut data = Vec::new();
    stream.read_to_end(&mut data)?;
    let executable = (open_meta.permissions().mode() & 0o100) != 0;
    Ok((data, executable))
}

pub fn put(db: &Connection, kind: &str, data: &[u8]) -> Result<String> {
    let oid = object_id(kind, data);
    db.execute(
        "INSERT OR IGNORE INTO objects VALUES (?1, ?2, ?3)",
        params![oid, kind, data],
    )?;
    Ok(oid)
}

pub fn get(db: &Connection, oid: &str, kind: &str) -> Result<Vec<u8>> {
    let row: Option<Vec<u8>> = db
        .query_row(
            "SELECT data FROM objects WHERE id=?1 AND kind=?2",
            params![oid, kind],
            |r| r.get(0),
        )
        .optional()?;
    let data = row.ok_or_else(|| RvcsError::msg(format!("missing {kind} object {oid}")))?;
    if object_id(kind, &data) != oid {
        return Err(RvcsError::msg(format!("corrupt {kind} object {oid}")));
    }
    Ok(data)
}

pub fn is_hex_range(s: &str, min_len: usize, max_len: usize) -> bool {
    (min_len..=max_len).contains(&s.len())
        && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub fn match_id(db: &Connection, prefix: &str, kind: &str) -> Result<String> {
    if !is_hex_range(prefix, 8, 64) {
        return Err(RvcsError::msg(format!(
            "expected a {kind} ID or unique prefix of at least eight hexadecimal digits"
        )));
    }
    let pattern = format!("{prefix}%");
    let mut stmt = db.prepare("SELECT id FROM objects WHERE kind=?1 AND id LIKE ?2 LIMIT 2")?;
    let rows: Vec<String> = stmt
        .query_map(params![kind, pattern], |r| r.get(0))?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if rows.len() != 1 {
        return Err(RvcsError::msg(format!(
            "unknown or ambiguous {kind} ID {prefix}"
        )));
    }
    Ok(rows.into_iter().next().unwrap())
}

pub fn tip(db: &Connection, name: &str) -> Result<Option<String>> {
    let row: Option<Option<String>> = db
        .query_row("SELECT tip FROM refs WHERE name=?1", params![name], |r| {
            r.get(0)
        })
        .optional()?;
    row.ok_or_else(|| RvcsError::msg(format!("unknown branch {name:?}")))
}

pub fn resolve(db: &Connection, rev: &str) -> Result<String> {
    let (raw_name, steps): (&str, usize) = if let Some((left, right)) = rev.split_once('~') {
        if left.is_empty() || right.is_empty() || !right.bytes().all(|b| b.is_ascii_digit()) {
            return Err(RvcsError::msg(format!("invalid revision {rev:?}")));
        }
        let n: usize = right
            .parse()
            .map_err(|_| RvcsError::msg(format!("invalid revision {rev:?}")))?;
        (left, n)
    } else {
        if rev.is_empty() {
            return Err(RvcsError::msg(format!("invalid revision {rev:?}")));
        }
        (rev, 0)
    };

    let name = if raw_name == "HEAD" { "main" } else { raw_name };
    let ref_row: Option<Option<String>> = db
        .query_row("SELECT tip FROM refs WHERE name=?1", params![name], |r| {
            r.get(0)
        })
        .optional()?;
    let mut oid = match ref_row {
        Some(tip_opt) => tip_opt,
        None => Some(match_id(db, name, "commit")?),
    };
    for _ in 0..steps {
        let Some(current) = oid else { break };
        let commit_bytes = get(db, &current, "commit")?;
        let commit: Value = serde_json::from_slice(&commit_bytes)
            .map_err(|_| RvcsError::msg(format!("corrupt commit JSON {current}")))?;
        oid = commit
            .get("parent")
            .and_then(|v| v.as_str())
            .map(ToOwned::to_owned);
    }
    oid.ok_or_else(|| RvcsError::msg(format!("no commit at {rev:?}")))
}

pub fn snapshot(db: &Connection, revision: Option<&str>) -> Result<TreeMap> {
    let Some(rev) = revision else {
        return Ok(TreeMap::new());
    };
    let commit_bytes = get(db, rev, "commit")?;
    let commit: Value = serde_json::from_slice(&commit_bytes)
        .map_err(|_| RvcsError::msg(format!("corrupt commit JSON {rev}")))?;
    let tree_id = commit
        .get("tree")
        .and_then(|v| v.as_str())
        .ok_or_else(|| RvcsError::msg(format!("corrupt commit tree {rev}")))?;
    let tree_bytes = get(db, tree_id, "tree")?;
    serde_json::from_slice(&tree_bytes)
        .map_err(|_| RvcsError::msg(format!("corrupt tree JSON {tree_id}")))
}

pub fn path_collisions<'a, I>(keys: I) -> BTreeSet<String>
where
    I: IntoIterator<Item = &'a str>,
{
    let set: HashSet<&str> = keys.into_iter().collect();
    let mut collisions = BTreeSet::new();
    for &key in &set {
        let mut rest = key;
        while let Some((parent, _)) = rest.rsplit_once('/') {
            if set.contains(parent) {
                collisions.insert(key.to_string());
                collisions.insert(parent.to_string());
            }
            rest = parent;
        }
    }
    collisions
}

pub fn tree_to_value(entries: &TreeMap) -> Value {
    let mut map = serde_json::Map::new();
    for (k, v) in entries {
        map.insert(
            k.clone(),
            json!({
                "blob": v.blob,
                "executable": v.executable,
            }),
        );
    }
    Value::Object(map)
}

fn time_ns() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

pub fn record_tree(
    db: &Connection,
    branch: &str,
    entries: &TreeMap,
    message: &str,
    parent: Option<&str>,
    merge_parent: Option<&str>,
) -> Result<String> {
    let collisions = path_collisions(entries.keys().map(String::as_str));
    if !collisions.is_empty() {
        let joined: Vec<String> = collisions.into_iter().collect();
        return Err(RvcsError::msg(format!(
            "conflicting file and directory entries: {}",
            joined.join(", ")
        )));
    }
    let tree = put(db, "tree", &encoded(&tree_to_value(entries)))?;
    let ns = time_ns();
    // u64 holds nanoseconds up to year 2554; serde_json::Number handles u64 natively.
    let ns_u64 = u64::try_from(ns).unwrap_or(u64::MAX);
    let mut data = serde_json::Map::new();
    data.insert("message".to_string(), Value::String(message.to_string()));
    data.insert(
        "parent".to_string(),
        match parent {
            Some(p) => Value::String(p.to_string()),
            None => Value::Null,
        },
    );
    data.insert("time_ns".to_string(), Value::Number(ns_u64.into()));
    data.insert("tree".to_string(), Value::String(tree));
    if let Some(mp) = merge_parent {
        data.insert("merge_parent".to_string(), Value::String(mp.to_string()));
    }
    let revision = put(db, "commit", &encoded(&Value::Object(data)))?;
    db.execute(
        "UPDATE refs SET tip=?1 WHERE name=?2",
        params![revision, branch],
    )?;
    Ok(revision)
}

pub fn commit_files(
    db: &Connection,
    root: &Path,
    branch: &str,
    message: &str,
    update: &[String],
    remove: &[String],
) -> Result<String> {
    if message.trim().is_empty() {
        return Err(RvcsError::msg("a commit message is required"));
    }
    let mut updates = BTreeSet::new();
    for p in update {
        updates.insert(path_key(p)?);
    }
    let mut removals = BTreeSet::new();
    for p in remove {
        removals.insert(path_key(p)?);
    }
    if !updates.is_disjoint(&removals) {
        return Err(RvcsError::msg(
            "a path cannot be updated and removed in the same commit",
        ));
    }
    with_transaction(db, true, || {
        let parent = tip(db, branch)?;
        let previous = snapshot(db, parent.as_deref())?;
        let mut current = previous.clone();
        for key in &removals {
            if current.remove(key).is_none() {
                return Err(RvcsError::msg(format!(
                    "cannot remove an untracked path: {key}"
                )));
            }
        }
        for key in &updates {
            let (data, executable) = read_working(root, key)?;
            let blob = put(db, "blob", &data)?;
            current.insert(key.clone(), TreeEntry { blob, executable });
        }
        if current == previous {
            return Err(RvcsError::msg("no changes to record"));
        }
        record_tree(db, branch, &current, message, parent.as_deref(), None)
    })
}

fn valid_branch_name(name: &str) -> bool {
    if name.is_empty() || name == "HEAD" || is_hex_range(name, 8, 64) {
        return false;
    }
    let mut bytes = name.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    first.is_ascii_alphabetic()
        && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

pub fn branch_at(db: &Connection, name: &str, rev: &str) -> Result<String> {
    if !valid_branch_name(name) {
        return Err(RvcsError::msg("invalid or reserved branch name"));
    }
    with_transaction(db, true, || {
        let base = resolve(db, rev)?;
        let exists: Option<i64> = db
            .query_row("SELECT 1 FROM refs WHERE name=?1", params![name], |r| {
                r.get(0)
            })
            .optional()?;
        if exists.is_some() {
            return Err(RvcsError::msg(format!("branch {name:?} already exists")));
        }
        db.execute("INSERT INTO refs VALUES (?1, ?2)", params![name, base])?;
        Ok(base)
    })
}

fn ancestry(db: &Connection, tip_id: &str) -> Result<HashMap<String, Vec<String>>> {
    let mut parents: HashMap<String, Vec<String>> = HashMap::new();
    let mut todo = vec![tip_id.to_string()];
    while let Some(oid) = todo.pop() {
        if parents.contains_key(&oid) {
            continue;
        }
        let raw = get(db, &oid, "commit")?;
        let data: Value = serde_json::from_slice(&raw)
            .map_err(|_| RvcsError::msg(format!("corrupt commit JSON {oid}")))?;
        let mut p_list = Vec::new();
        if let Some(p) = data.get("parent").and_then(|v| v.as_str()) {
            p_list.push(p.to_string());
        }
        if let Some(mp) = data.get("merge_parent").and_then(|v| v.as_str()) {
            p_list.push(mp.to_string());
        }
        todo.extend(p_list.iter().cloned());
        parents.insert(oid, p_list);
    }
    Ok(parents)
}

pub fn merge_into(
    db: &Connection,
    root: &Path,
    branch: &str,
    source: &str,
    message: Option<&str>,
    resolve_paths: &[String],
) -> Result<(&'static str, String)> {
    let mut resolutions = BTreeSet::new();
    for path in resolve_paths {
        resolutions.insert(path_key(path)?);
    }
    with_transaction(db, true, || {
        let left = tip(db, branch)?;
        let right = resolve(db, source)?;
        let left_graph = match left.as_deref() {
            Some(l) => ancestry(db, l)?,
            None => HashMap::new(),
        };
        let right_graph = ancestry(db, &right)?;
        let left_has_right = left_graph.contains_key(&right);
        let right_has_left = left
            .as_deref()
            .is_some_and(|l| right_graph.contains_key(l));

        if !resolutions.is_empty() && (left.is_none() || left_has_right || right_has_left) {
            return Err(RvcsError::msg(
                "there are no conflicts to resolve for these revisions",
            ));
        }
        if left_has_right {
            return Ok(("up to date", left.unwrap()));
        }
        if left.is_none() || right_has_left {
            db.execute(
                "UPDATE refs SET tip=?1 WHERE name=?2",
                params![right, branch],
            )?;
            return Ok(("fast-forward", right));
        }
        let left_id = left.unwrap();
        let common: HashSet<&String> = left_graph
            .keys()
            .filter(|k| right_graph.contains_key(*k))
            .collect();
        let mut dominated: HashSet<&String> = HashSet::new();
        for &oid in &common {
            for parent in &left_graph[oid] {
                dominated.insert(parent);
            }
        }
        let bases: Vec<&&String> = common.iter().filter(|oid| !dominated.contains(**oid)).collect();
        if bases.len() != 1 {
            return Err(RvcsError::msg(format!(
                "file merge needs one best common ancestor; found {}",
                bases.len()
            )));
        }
        let base = snapshot(db, Some(bases[0].as_str()))?;
        let ours = snapshot(db, Some(&left_id))?;
        let theirs = snapshot(db, Some(&right))?;
        let mut all_keys: BTreeSet<&String> = BTreeSet::new();
        all_keys.extend(base.keys());
        all_keys.extend(ours.keys());
        all_keys.extend(theirs.keys());

        let mut current = TreeMap::new();
        let mut conflicts = BTreeSet::new();
        for key in all_keys {
            let original = base.get(key);
            let left_entry = ours.get(key);
            let right_entry = theirs.get(key);
            let value = if left_entry == right_entry || right_entry == original {
                left_entry
            } else if left_entry == original {
                right_entry
            } else {
                conflicts.insert(key.clone());
                continue;
            };
            if let Some(entry) = value {
                current.insert(key.clone(), entry.clone());
            }
        }
        let combined: Vec<&str> = current
            .keys()
            .chain(conflicts.iter())
            .map(String::as_str)
            .collect();
        for key in path_collisions(combined) {
            current.remove(&key);
            conflicts.insert(key);
        }
        let extra: Vec<String> = resolutions.difference(&conflicts).cloned().collect();
        if !extra.is_empty() {
            return Err(RvcsError::msg(format!(
                "resolution supplied for a path without a conflict: {}",
                extra.join(", ")
            )));
        }
        let unresolved: Vec<String> = conflicts.difference(&resolutions).cloned().collect();
        if !unresolved.is_empty() {
            return Err(RvcsError::msg(format!(
                "both branches changed: {}",
                unresolved.join(", ")
            )));
        }
        for key in &resolutions {
            match read_working(root, key) {
                Ok((data, executable)) => {
                    let blob = put(db, "blob", &data)?;
                    current.insert(key.clone(), TreeEntry { blob, executable });
                }
                Err(err) if err.is_missing_regular_file() => continue,
                Err(err) => return Err(err),
            }
        }
        let default_msg = format!("Merge {source} into {branch}");
        let msg = message.unwrap_or(&default_msg);
        let revision = record_tree(db, branch, &current, msg, Some(&left_id), Some(&right))?;
        Ok(("merged", revision))
    })
}

pub fn read_file(db: &Connection, revision: &str, key: &str) -> Result<(String, Vec<u8>)> {
    let tree = snapshot(db, Some(revision))?;
    let entry = tree.get(key).ok_or_else(|| {
        let short = &revision[..revision.len().min(12)];
        RvcsError::msg(format!("{key:?} is absent from revision {short}"))
    })?;
    let data = get(db, &entry.blob, "blob")?;
    Ok((entry.blob.clone(), data))
}

pub fn file_changes(old: &TreeMap, new: &TreeMap) -> Vec<(&'static str, String)> {
    let mut keys: BTreeSet<&String> = BTreeSet::new();
    keys.extend(old.keys());
    keys.extend(new.keys());
    let mut changes = Vec::new();
    for key in keys {
        if old.get(key) != new.get(key) {
            let status = if old.contains_key(key) && new.contains_key(key) {
                "M"
            } else if new.contains_key(key) {
                "A"
            } else {
                "D"
            };
            changes.push((status, key.clone()));
        }
    }
    changes
}

pub fn working_changes(
    db: &Connection,
    root: &Path,
    branch: &str,
) -> Result<Vec<(&'static str, String)>> {
    let old = snapshot(db, tip(db, branch)?.as_deref())?;
    let mut new = TreeMap::new();
    for key in old.keys() {
        match read_working(root, key) {
            Ok((data, executable)) => {
                new.insert(
                    key.clone(),
                    TreeEntry {
                        blob: object_id("blob", &data),
                        executable,
                    },
                );
            }
            Err(err) if err.is_missing_regular_file() => {}
            Err(err) => return Err(err),
        }
    }
    Ok(file_changes(&old, &new))
}

pub fn write_tree(db: &Connection, tree: &TreeMap, stage: &Path) -> Result<()> {
    fs::create_dir(stage)?;
    let mut directories = BTreeSet::new();
    for (key, entry) in tree {
        let clean = path_key(key)?;
        let path = stage.join(&clean);
        // Create each distinct path once. Case folding or Unicode normalization
        // must not silently merge two directories or overwrite a file.
        for (end, _) in clean.match_indices('/') {
            let dir = &clean[..end];
            if directories.insert(dir.to_owned()) {
                fs::create_dir(stage.join(dir))
                    .map_err(|e| RvcsError::msg(format!("could not stage {dir:?}: {e}")))?;
            }
        }
        let mut file = File::create_new(&path)
            .map_err(|e| RvcsError::msg(format!("could not stage {clean:?}: {e}")))?;
        file.write_all(&get(db, &entry.blob, "blob")?)?;
        let mode = if entry.executable { 0o755 } else { 0o644 };
        fs::set_permissions(&path, fs::Permissions::from_mode(mode))?;
    }
    Ok(())
}

fn resolve_path_preserving_missing_tail(path: &Path) -> Result<PathBuf> {
    let mut tail = Vec::new();
    let mut cur = path;
    loop {
        if let Ok(canon) = fs::canonicalize(cur) {
            let mut out = canon;
            for part in tail.into_iter().rev() {
                out.push(part);
            }
            return Ok(out);
        }
        let Some(name) = cur.file_name() else {
            return Ok(path.to_path_buf());
        };
        tail.push(name.to_os_string());
        let Some(parent) = cur.parent() else {
            return Ok(path.to_path_buf());
        };
        cur = parent;
    }
}

pub fn export_tree(
    db: &Connection,
    tree: &TreeMap,
    destination: &Path,
    root: &Path,
) -> Result<()> {
    if destination.exists() || fs::symlink_metadata(destination).is_ok() {
        return Err(RvcsError::msg("export requires a new directory"));
    }
    let resolved_dest = resolve_path_preserving_missing_tail(destination)?;
    let rvcs_dir = fs::canonicalize(root.join(".rvcs"))?;
    if resolved_dest.starts_with(&rvcs_dir) {
        return Err(RvcsError::msg(
            "the export destination is inside the repository database",
        ));
    }
    let parent = destination
        .parent()
        .ok_or_else(|| RvcsError::msg("export destination has no parent directory"))?;
    let tmp = tempfile::Builder::new().tempdir_in(parent)?;
    let stage = tmp.path().join("tree");
    write_tree(db, tree, &stage)?;
    fs::create_dir(destination)?;
    if let Err(err) = fs::rename(&stage, destination) {
        let _ = fs::remove_dir(destination);
        return Err(err.into());
    }
    Ok(())
}

pub fn attach_report(db: &Connection, report: &Value, revisions: &[String]) -> Result<String> {
    let oid = put(db, "evidence", &encoded(report))?;
    for rev in revisions {
        db.execute(
            "INSERT OR IGNORE INTO evidence_at VALUES (?1, ?2)",
            params![rev, oid],
        )?;
    }
    Ok(oid)
}

pub fn save_report(db: &Connection, report: &Value, revisions: &[String]) -> Result<String> {
    with_transaction(db, true, || attach_report(db, report, revisions))
}
