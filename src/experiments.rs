use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::CString;
use std::fmt::Write;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write as IoWrite};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread;
use std::time::{Duration, Instant};

use rusqlite::{Connection, params};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::editplan;
use crate::error::{Result, RvcsError};
use crate::json_util::encoded;
use crate::martingales::{Mixture, RiskTest, doob_profile};
use crate::numbering;
use crate::rational::parse_fraction;
use crate::store;

#[derive(Debug, Clone)]
pub struct Observation {
    pub data: Vec<u8>,
    pub error: Option<String>,
}

impl Observation {
    pub fn ok(data: Vec<u8>) -> Self {
        Self { data, error: None }
    }

    pub fn err(msg: impl Into<String>) -> Self {
        Self {
            data: Vec::new(),
            error: Some(msg.into()),
        }
    }
}

/// Decode bytes as UTF-8, replacing invalid UTF-8 maximal subparts with `\xHH`
/// identically to Python `bytes.decode("utf-8", "backslashreplace")`.
fn decode_utf8_backslashreplace(input: &[u8]) -> String {
    let mut out = String::new();
    let mut rest = input;
    while !rest.is_empty() {
        match std::str::from_utf8(rest) {
            Ok(valid) => {
                out.push_str(valid);
                break;
            }
            Err(err) => {
                let valid_len = err.valid_up_to();
                if valid_len > 0 {
                    let valid_str = std::str::from_utf8(&rest[..valid_len]).unwrap();
                    out.push_str(valid_str);
                }
                let bad_len = err.error_len().unwrap_or(rest.len() - valid_len);
                for &b in &rest[valid_len..valid_len + bad_len] {
                    let _ = write!(out, "\\x{:02x}", b);
                }
                rest = &rest[valid_len + bad_len..];
            }
        }
    }
    out
}

pub fn describe(value: &Observation) -> Value {
    if let Some(ref err) = value.error {
        return json!({ "adapter_error": err });
    }
    let data = &value.data;
    let preview_slice = &data[..data.len().min(160)];
    let preview = decode_utf8_backslashreplace(preview_slice);
    let mut map = serde_json::Map::new();
    map.insert("bytes".to_string(), json!(data.len()));
    map.insert("preview".to_string(), Value::String(preview));
    if data.len() <= 160 {
        let mut tagged = Vec::with_capacity(1 + data.len());
        tagged.push(b'O');
        tagged.extend_from_slice(data);
        map.insert(
            "observation_number".to_string(),
            Value::String(numbering::natural_hex(&tagged)),
        );
    } else {
        map.insert(
            "sha256".to_string(),
            Value::String(hex::encode(Sha256::digest(data))),
        );
    }
    Value::Object(map)
}

pub fn default_jobs() -> usize {
    thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(1)
}

#[derive(Debug, Clone, Copy)]
pub struct AuditOptions {
    pub until_decided: bool,
    pub jobs: usize,
}

impl Default for AuditOptions {
    fn default() -> Self {
        Self {
            until_decided: false,
            jobs: default_jobs(),
        }
    }
}

fn run_parallel<T, R, F>(items: &[T], jobs: usize, f: F) -> Result<Vec<R>>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> Result<R> + Sync,
{
    let workers = jobs.max(1).min(items.len().max(1));
    if workers <= 1 || items.len() <= 1 {
        return items.iter().map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let mut slots: Vec<Option<Result<R>>> = (0..items.len()).map(|_| None).collect();
    let collected: Vec<Vec<(usize, Result<R>)>> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            handles.push(s.spawn(|| {
                let mut local = Vec::new();
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= items.len() {
                        break;
                    }
                    let res = f(&items[idx]);
                    local.push((idx, res));
                }
                local
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| vec![])
            })
            .collect()
    });
    for batch in collected {
        for (idx, res) in batch {
            slots[idx] = Some(res);
        }
    }
    slots
        .into_iter()
        .map(|opt| opt.unwrap_or_else(|| Err(RvcsError::msg("worker thread panicked"))))
        .collect()
}

fn copy_file_cow(src_path: &Path, dst_path: &Path) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        if let (Ok(src_f), Ok(dst_f)) = (
            fs::File::open(src_path),
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(dst_path),
        ) {
            let rc = unsafe {
                libc::ioctl(dst_f.as_raw_fd(), libc::FICLONE as _, src_f.as_raw_fd())
            };
            if rc != 0 {
                let mut reader = src_f;
                let mut writer = dst_f;
                std::io::copy(&mut reader, &mut writer)?;
            }
            let perms = fs::metadata(src_path)?.permissions();
            fs::set_permissions(dst_path, perms)?;
            return Ok(());
        }
    }
    fs::copy(src_path, dst_path)?;
    let perms = fs::metadata(src_path)?.permissions();
    fs::set_permissions(dst_path, perms)?;
    Ok(())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if file_type.is_dir() {
            copy_dir_recursive(&src_path, &dst_path)?;
        } else {
            copy_file_cow(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

fn clone_tree_dir(src: &Path, dst: &Path) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn clonefile(
                src: *const libc::c_char,
                dst: *const libc::c_char,
                flags: u32,
            ) -> libc::c_int;
        }
        if let (Ok(c_src), Ok(c_dst)) = (
            CString::new(src.as_os_str().as_bytes()),
            CString::new(dst.as_os_str().as_bytes()),
        ) {
            if unsafe { clonefile(c_src.as_ptr(), c_dst.as_ptr(), 0) } == 0 {
                return Ok(());
            }
        }
    }
    copy_dir_recursive(src, dst)
}

/// Read a child stream to its end on a separate thread. The thread is never joined: a
/// process that outlives the deadline may hold the stream open, and the caller must not wait.
fn drain<R: Read + Send + 'static>(mut stream: R) -> Receiver<Vec<u8>> {
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stream.read_to_end(&mut buf);
        let _ = sender.send(buf);
    });
    receiver
}

fn drained(receiver: &Receiver<Vec<u8>>) -> Option<Vec<u8>> {
    match receiver.try_recv() {
        Ok(buf) => Some(buf),
        Err(TryRecvError::Empty) => None,
        Err(TryRecvError::Disconnected) => Some(Vec::new()),
    }
}

/// Report whether the adapter process has exited, without reaping it. An unreaped process
/// keeps its ID, which is also the ID of the process group it leads, so that group can still
/// be signalled without any risk of the ID having passed to an unrelated process.
fn leader_has_exited(pid: libc::pid_t) -> std::io::Result<bool> {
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
        // With WNOHANG and nothing to report, si_signo keeps the zero it was given.
        return Ok(info.si_signo != 0);
    }
    let err = std::io::Error::last_os_error();
    if err.kind() == std::io::ErrorKind::Interrupted {
        Ok(false)
    } else {
        Err(err)
    }
}

enum PreparedTree {
    Ready(PathBuf),
    BuildFailed(Observation),
}

pub struct Harness<'a> {
    plan: &'a Value,
    directory: PathBuf,
    prepared: HashMap<String, PreparedTree>,
    invoked: HashMap<String, PathBuf>,
    timeout: Duration,
}

impl<'a> Harness<'a> {
    pub fn new(db: &Connection, plan: &'a Value, directory: &Path) -> Result<Self> {
        let mut requested = Vec::new();
        if let Some(edits) = plan.get("edits").and_then(|v| v.as_array()) {
            for edit in edits {
                if let Some(ct) = edit.get("candidate_tree").and_then(|v| v.as_str()) {
                    requested.push(ct.to_string());
                }
            }
        }
        Self::build_for_trees(db, plan, directory, &requested)
    }

    pub fn new_for_arm(
        db: &Connection,
        plan: &'a Value,
        directory: &Path,
        edit: &Value,
    ) -> Result<Self> {
        let mut requested = Vec::new();
        if let Some(ct) = edit.get("candidate_tree").and_then(|v| v.as_str()) {
            requested.push(ct.to_string());
        }
        Self::build_for_trees(db, plan, directory, &requested)
    }

    pub(crate) fn build_for_trees(
        db: &Connection,
        plan: &'a Value,
        directory: &Path,
        candidate_trees: &[String],
    ) -> Result<Self> {
        let base_tree_id = plan["base_tree"]
            .as_str()
            .ok_or_else(|| RvcsError::msg("invalid base_tree in plan"))?;
        let tree = numbering::entries(db, base_tree_id)?;
        let recorded = plan
            .get("external_tools")
            .ok_or_else(|| RvcsError::msg("missing external_tools in plan"))?;
        let recorded_obj = recorded
            .as_object()
            .ok_or_else(|| RvcsError::msg("invalid external_tools in plan"))?;
        let has_build = plan.get("build").is_some_and(|v| !v.is_null());
        let actual = editplan::check_tools_with_build(
            recorded_obj.keys().map(String::as_str),
            &tree,
            has_build,
        )?;
        if &actual != recorded {
            return Err(RvcsError::msg(
                "registered executable fingerprint changed; register the new environment separately",
            ));
        }

        // The fingerprint pins the file a host tool resolves to. Execute it through the path it
        // was found at: virtual-environment interpreters (via argv[0], or _NSGetExecutablePath on
        // macOS framework builds) and multi-call binaries depend on the link path used to start them.
        let mut invoked = HashMap::new();
        for (name, tool) in recorded_obj {
            if tool["source"].as_str() != Some("host") {
                continue;
            }
            if let Some(found) = editplan::which_executable(name) {
                invoked.insert(name.clone(), std::path::absolute(found)?);
            }
        }

        let mut alternatives = HashMap::new();
        if let Some(edits) = plan.get("edits").and_then(|v| v.as_array()) {
            for edit in edits {
                if let Some(ct) = edit.get("candidate_tree").and_then(|v| v.as_str()) {
                    alternatives.insert(ct.to_string(), edit.clone());
                }
            }
        }
        let timeout_secs = plan
            .get("timeout_seconds")
            .and_then(|v| v.as_u64())
            .unwrap_or(30);

        let mut harness = Self {
            plan,
            directory: directory.to_path_buf(),
            prepared: HashMap::new(),
            invoked,
            timeout: Duration::from_secs(timeout_secs),
        };

        let clean_base = directory.join("clean-base");
        store::write_tree(db, &tree, &clean_base)?;

        let build_argv: Option<Vec<String>> = plan
            .get("build")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                    .collect()
            });

        let mut seen = HashSet::new();
        let mut to_prepare = Vec::with_capacity(1 + candidate_trees.len());
        if seen.insert(base_tree_id.to_string()) {
            to_prepare.push(base_tree_id.to_string());
        }
        for ct in candidate_trees {
            if seen.insert(ct.clone()) {
                to_prepare.push(ct.clone());
            }
        }

        for (slot, tid) in to_prepare.into_iter().enumerate() {
            let stage = directory.join(format!("stage-{slot}"));
            if tid == base_tree_id {
                clone_tree_dir(&clean_base, &stage)?;
            } else if let Some(edit) = alternatives.get(&tid) {
                if edit.get("changes").is_some() {
                    let entries = numbering::entries(db, &tid)?;
                    store::write_tree(db, &entries, &stage)?;
                } else {
                    clone_tree_dir(&clean_base, &stage)?;
                    let edit_path = edit["path"].as_str().unwrap_or("");
                    let new_blob = edit["new_blob"].as_str().unwrap_or("");
                    fs::write(stage.join(edit_path), store::get(db, new_blob, "blob")?)?;
                }
            } else {
                let entries = numbering::entries(db, &tid)?;
                store::write_tree(db, &entries, &stage)?;
            }

            let prepared_entry = if let Some(ref b_argv) = build_argv {
                let obs = harness.run_in_dir(&stage, b_argv, &[])?;
                if let Some(err) = obs.error {
                    PreparedTree::BuildFailed(Observation::err(format!("build failed: {err}")))
                } else {
                    PreparedTree::Ready(stage)
                }
            } else {
                PreparedTree::Ready(stage)
            };
            harness.prepared.insert(tid, prepared_entry);
        }

        Ok(harness)
    }

    fn resolve_program(&self, argv0: &str) -> Result<PathBuf> {
        let tool_info = &self.plan["external_tools"][argv0];
        let source_kind = tool_info["source"].as_str().unwrap_or("host");
        let tool_path = tool_info["path"].as_str().unwrap_or(argv0);
        if source_kind == "host" {
            if let Some(found) = self.invoked.get(argv0) {
                if fs::canonicalize(found)
                    .ok()
                    .is_none_or(|resolved| resolved.to_string_lossy() != tool_path)
                {
                    return Err(RvcsError::msg(
                        "registered executable fingerprint changed; register the new environment separately",
                    ));
                }
                Ok(found.clone())
            } else {
                Ok(PathBuf::from(tool_path))
            }
        } else {
            Ok(PathBuf::from(format!("./{tool_path}")))
        }
    }

    pub fn invoke(&self, tree_id: &str, argv: &[String], input_data: &[u8]) -> Result<Observation> {
        let stage = match self.prepared.get(tree_id) {
            Some(PreparedTree::BuildFailed(obs)) => return Ok(obs.clone()),
            Some(PreparedTree::Ready(path)) => path,
            None => {
                return Err(RvcsError::msg(format!(
                    "unprepared tree in harness: {tree_id}"
                )));
            }
        };
        let scratch = tempfile::Builder::new().tempdir_in(&self.directory)?;
        let work = scratch.path().join("repo");
        clone_tree_dir(stage, &work)?;
        self.run_in_dir(&work, argv, input_data)
    }

    fn run_in_dir(&self, work: &Path, argv: &[String], input_data: &[u8]) -> Result<Observation> {
        let program = self.resolve_program(&argv[0])?;
        Self::run_process(&program, &argv[1..], work, input_data, self.timeout)
    }

    pub(crate) fn run_process(
        program: &Path,
        args: &[String],
        work: &Path,
        input_data: &[u8],
        timeout: Duration,
    ) -> Result<Observation> {
        let deadline = Instant::now()
            .checked_add(timeout)
            .ok_or_else(|| RvcsError::msg("adapter timeout is too large"))?;
        let mut cmd = Command::new(program);
        cmd.args(args)
            .current_dir(work)
            .stdin(Stdio::piped())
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

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => {
                return Ok(Observation::err(format!(
                    "could not launch adapter: {err}"
                )));
            }
        };
        let pid = child.id() as libc::pid_t;

        let mut child_stdin = child.stdin.take().unwrap();
        let stdin_payload = input_data.to_vec();
        // Not joined, for the same reason as the readers: the adapter may never read its input.
        thread::spawn(move || {
            let _ = child_stdin.write_all(&stdin_payload);
        });
        let out_reader = drain(child.stdout.take().unwrap());
        let err_reader = drain(child.stderr.take().unwrap());

        // An observation is complete when the adapter has exited and both of its output
        // streams have ended. A process it started can keep a stream open after it exits;
        // the observer cannot tell that from an adapter that is still writing, so the
        // registered deadline covers the whole observation.
        let mut exited = false;
        let mut wait_error = None;
        let mut out = None;
        let mut err = None;
        let complete = loop {
            if !exited {
                match leader_has_exited(pid) {
                    Ok(done) => exited = done,
                    Err(e) => {
                        wait_error = Some(e);
                        break false;
                    }
                }
            }
            if out.is_none() {
                out = drained(&out_reader);
            }
            if err.is_none() {
                err = drained(&err_reader);
            }
            if exited && out.is_some() && err.is_some() {
                break true;
            }
            if Instant::now() >= deadline {
                break false;
            }
            thread::sleep(Duration::from_millis(2));
        };

        // The adapter is still running or not yet reaped, so the group ID is still its own.
        // Killing the group stops an adapter that timed out and removes whatever a finished
        // one left running in its process group, so one invocation cannot disturb the next.
        unsafe {
            let _ = libc::killpg(pid, libc::SIGKILL);
        }
        let status = child.wait();
        if let Some(e) = wait_error {
            return Ok(Observation::err(format!("adapter wait failed: {e}")));
        }
        if !complete {
            return Ok(Observation::err(if exited {
                "adapter timed out: it exited but its output did not end \
                 (a process it started may still hold the stream open)"
            } else {
                "adapter timed out"
            }));
        }
        let status = match status {
            Ok(st) => st,
            Err(e) => return Ok(Observation::err(format!("adapter wait failed: {e}"))),
        };
        let out = out.unwrap_or_default();
        let err = err.unwrap_or_default();

        if !status.success() {
            let code = status
                .code()
                .unwrap_or_else(|| -status.signal().unwrap_or(1));
            let diag = String::from_utf8_lossy(&err[..err.len().min(500)]);
            return Ok(Observation::err(format!("adapter exit {code}: {diag}")));
        }
        Ok(Observation::ok(out))
    }

    pub fn input(&self, seed: &str) -> Result<Observation> {
        let tape = format!("{seed}\n").into_bytes();
        let base_tree = self.plan["base_tree"].as_str().unwrap_or("");
        if let Some(sampler_arr) = self.plan.get("sampler").and_then(|v| v.as_array()) {
            let argv: Vec<String> = sampler_arr
                .iter()
                .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                .collect();
            self.invoke(base_tree, &argv, &tape)
        } else {
            Ok(Observation::ok(tape))
        }
    }

    pub fn output(&self, tree_id: &str, case: &Observation) -> Result<Observation> {
        if case.error.is_some() {
            return Ok(case.clone());
        }
        let argv: Vec<String> = self.plan["runner"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str().map(ToOwned::to_owned))
            .collect();
        self.invoke(tree_id, &argv, &case.data)
    }

    pub fn pair(&self, edit: &Value, seed: &str) -> Result<(Observation, Observation)> {
        let case = self.input(seed)?;
        let base_tree = self.plan["base_tree"].as_str().unwrap_or("");
        let cand_tree = edit["candidate_tree"].as_str().unwrap_or("");
        Ok((self.output(base_tree, &case)?, self.output(cand_tree, &case)?))
    }
}

pub fn verdict(seed: &str, old: &Observation, new: &Observation) -> (&'static str, Option<Value>) {
    let status = if old.error.is_some() || new.error.is_some() {
        "unassessable"
    } else if old.data != new.data {
        "different"
    } else {
        return ("agree", None);
    };
    (
        status,
        Some(json!({
            "seed": seed,
            "original": describe(old),
            "candidate": describe(new),
        })),
    )
}

pub fn selected(plan: &Value, index: usize) -> Result<Value> {
    let edits = plan
        .get("edits")
        .and_then(|v| v.as_array())
        .ok_or_else(|| RvcsError::msg("invalid edits in plan"))?;
    if index < 1 || index > edits.len() {
        return Err(RvcsError::msg(format!(
            "candidate index must lie in 1..{}",
            edits.len()
        )));
    }
    Ok(edits[index - 1].clone())
}

pub fn profile(db: &Connection, oid: &str, plan: &Value) -> Result<(String, Value)> {
    profile_with_jobs(db, oid, plan, default_jobs())
}

pub fn profile_with_jobs(
    db: &Connection,
    oid: &str,
    plan: &Value,
    jobs: usize,
) -> Result<(String, Value)> {
    if jobs < 1 {
        return Err(RvcsError::msg("jobs must be a positive integer"));
    }
    let seeds_arr = plan
        .get("discovery_seeds")
        .and_then(|v| v.as_array())
        .ok_or_else(|| RvcsError::msg("this plan has no declared discovery seeds"))?;
    if seeds_arr.is_empty() {
        return Err(RvcsError::msg("this plan has no declared discovery seeds"));
    }
    let seeds: Vec<String> = seeds_arr
        .iter()
        .filter_map(|v| v.as_str().map(ToOwned::to_owned))
        .collect();
    let edits = plan["edits"]
        .as_array()
        .ok_or_else(|| RvcsError::msg("invalid edits in plan"))?;
    let base_tree = plan["base_tree"].as_str().unwrap_or("");

    let mut rows = Vec::with_capacity(edits.len());
    {
        let tmp = tempfile::tempdir()?;
        let harness = Harness::new(db, plan, tmp.path())?;
        let cases = run_parallel(&seeds, jobs, |seed| harness.input(seed))?;
        let baseline = run_parallel(&cases, jobs, |case| harness.output(base_tree, case))?;

        for edit in edits {
            let cand_tree = edit["candidate_tree"].as_str().unwrap_or("");
            let cand_outputs =
                run_parallel(&cases, jobs, |case| harness.output(cand_tree, case))?;
            let mut pairs = Vec::new();
            let mut failures = Vec::new();
            let mut first_witness: Option<Value> = None;

            for ((seed, old), new) in seeds.iter().zip(baseline.iter()).zip(cand_outputs.iter()) {
                let (status, witness) = verdict(seed, old, new);
                if status == "unassessable" {
                    failures.push(witness.unwrap());
                } else {
                    pairs.push((old.data.clone(), new.data.clone()));
                    if status == "different" && first_witness.is_none() {
                        first_witness = witness;
                    }
                }
            }

            let mut item = serde_json::Map::new();
            item.insert("index".to_string(), edit["index"].clone());
            item.insert("name".to_string(), edit["name"].clone());
            item.insert("bytes_saved".to_string(), edit["bytes_saved"].clone());
            item.insert("candidate_tree".to_string(), edit["candidate_tree"].clone());
            item.insert(
                "first_difference".to_string(),
                first_witness.unwrap_or(Value::Null),
            );

            if !failures.is_empty() {
                item.insert("status".to_string(), json!("incomplete"));
                item.insert("failed_cases".to_string(), json!(failures.len()));
                item.insert("first_error".to_string(), failures.into_iter().next().unwrap());
            } else {
                let prof = doob_profile(&pairs)?;
                let status_str = if prof["disagreements"].as_u64() == Some(0) {
                    "candidate"
                } else {
                    "witnessed change"
                };
                if let Value::Object(m) = prof {
                    for (k, v) in m {
                        item.insert(k, v);
                    }
                }
                item.insert("status".to_string(), json!(status_str));
            }
            rows.push(Value::Object(item));
        }
    }

    rows.sort_by_key(|x| {
        let status_rank = match x["status"].as_str() {
            Some("candidate") => 0,
            Some("witnessed change") => 1,
            _ => 2,
        };
        let saved = x["bytes_saved"].as_i64().unwrap_or(0);
        let idx = x["index"].as_u64().unwrap_or(0);
        (status_rank, -saved, idx)
    });

    let revision = plan["revision"].as_str().unwrap_or("").to_string();
    let report = json!({
        "operation": "edit-profile",
        "plan": oid,
        "revision": revision,
        "case_count": seeds.len(),
        "law": "uniform listed case index; independent fair code selector",
        "edits": rows,
    });
    let eid = store::save_report(db, &report, std::slice::from_ref(&revision))?;
    Ok((eid, report))
}

struct StreamLock {
    file: fs::File,
}

impl StreamLock {
    fn acquire(root: &Path, oid: &str, index: usize) -> Result<Self> {
        let dir = root.join(".rvcs").join("audit-locks");
        fs::create_dir_all(&dir)?;
        let lock_path = dir.join(format!("{oid}-{index}"));
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .mode(0o644)
            .open(lock_path)?;
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
        if rc != 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok(Self { file })
    }
}

impl Drop for StreamLock {
    fn drop(&mut self) {
        unsafe {
            let _ = libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

fn trial_table(db: &Connection) -> Result<()> {
    db.execute_batch(
        "CREATE TABLE IF NOT EXISTS edit_trials
         (plan TEXT NOT NULL, arm INTEGER NOT NULL, t INTEGER NOT NULL, seed TEXT NOT NULL,
          status TEXT CHECK(status IN ('agree','different','unassessable')), detail BLOB,
          PRIMARY KEY(plan,arm,t));",
    )?;
    Ok(())
}

fn random_seed_hex() -> Result<String> {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).map_err(|e| RvcsError::msg(format!("RNG failure: {e}")))?;
    Ok(hex::encode(bytes))
}

pub fn audit(
    db: &Connection,
    root: &Path,
    oid: &str,
    plan: &Value,
    index: i64,
    target: i64,
) -> Result<(String, Value)> {
    audit_with_options(
        db,
        root,
        oid,
        plan,
        index,
        target,
        AuditOptions::default(),
    )
}

pub fn audit_with_options(
    db: &Connection,
    root: &Path,
    oid: &str,
    plan: &Value,
    index: i64,
    target: i64,
    opts: AuditOptions,
) -> Result<(String, Value)> {
    if target < 0 {
        return Err(RvcsError::msg("trial target must be nonnegative"));
    }
    if opts.jobs < 1 {
        return Err(RvcsError::msg("jobs must be a positive integer"));
    }
    let idx_usize = usize::try_from(index)
        .ok()
        .filter(|&i| i >= 1)
        .ok_or_else(|| {
            let len = plan["edits"].as_array().map(|a| a.len()).unwrap_or(0);
            RvcsError::msg(format!("candidate index must lie in 1..{len}"))
        })?;
    let edit = selected(plan, idx_usize)?;
    let eps = parse_fraction(plan["epsilon"].as_str().unwrap_or(""))?;
    let alpha = parse_fraction(plan["per_candidate_alpha"].as_str().unwrap_or(""))?;
    let mixture = match plan.get("mixture") {
        None => Mixture::TwoPoint,
        Some(value) => Mixture::parse(value.as_str().unwrap_or(""))?,
    };
    let test = RiskTest::with_mixture(eps, alpha, mixture)?;
    let target_u64 = target as u64;

    struct AuditAccum {
        test: RiskTest,
        diff_count: u64,
        unassessable_count: u64,
        first_diff: Option<Value>,
        first_err: Option<Value>,
    }

    impl AuditAccum {
        fn observe(&mut self, status: &str, detail: Option<Value>) -> Result<()> {
            match status {
                "different" => {
                    self.diff_count += 1;
                    if self.first_diff.is_none() {
                        self.first_diff = detail;
                    }
                }
                "unassessable" => {
                    self.unassessable_count += 1;
                    if self.first_err.is_none() {
                        self.first_err = detail;
                    }
                }
                _ => {}
            }
            self.test.update(u8::from(status != "agree"))
        }
    }

    let mut acc = AuditAccum {
        test,
        diff_count: 0,
        unassessable_count: 0,
        first_diff: None,
        first_err: None,
    };
    let mut pending: VecDeque<(i64, String)> = VecDeque::new();

    let _lock = StreamLock::acquire(root, oid, idx_usize)?;
    let tmp = tempfile::tempdir()?;
    trial_table(db)?;

    {
        let mut stmt = db.prepare(
            "SELECT t,seed,status,detail FROM edit_trials WHERE plan=?1 AND arm=?2 ORDER BY t",
        )?;
        let rows = stmt.query_map(params![oid, index], |r| {
            let t: i64 = r.get(0)?;
            let seed: String = r.get(1)?;
            let status: Option<String> = r.get(2)?;
            let detail: Option<Vec<u8>> = r.get(3)?;
            Ok((t, seed, status, detail))
        })?;

        for row in rows {
            let (t, seed, status_opt, detail_opt) = row?;
            let expected_t = (acc.test.n as i64) + (pending.len() as i64) + 1;
            if t != expected_t {
                return Err(RvcsError::msg(
                    "audit stream has a gap or a nonterminal pending trial",
                ));
            }
            match status_opt {
                None => pending.push_back((t, seed)),
                Some(st) => {
                    if !pending.is_empty() {
                        return Err(RvcsError::msg(
                            "audit stream has a gap or a nonterminal pending trial",
                        ));
                    }
                    let detail_val = match detail_opt {
                        Some(bytes) => Some(
                            serde_json::from_slice(&bytes)
                                .map_err(|_| RvcsError::msg("corrupt trial detail JSON"))?,
                        ),
                        None => None,
                    };
                    acc.observe(&st, detail_val)?;
                }
            }
        }
    }

    let want_more = |acc: &AuditAccum, pending: &VecDeque<(i64, String)>| -> bool {
        !pending.is_empty()
            || (acc.test.n < target_u64 && !(opts.until_decided && acc.test.decided_at().is_some()))
    };

    let harness_opt = if want_more(&acc, &pending) {
        Some(Harness::new_for_arm(db, plan, tmp.path(), &edit)?)
    } else {
        None
    };

    let mut ramp: usize = 1;
    while want_more(&acc, &pending) {
        let batch: Vec<(i64, String)> = if !pending.is_empty() {
            pending.drain(..).collect()
        } else {
            let remaining = (target_u64 - acc.test.n) as usize;
            let count = if opts.until_decided {
                let c = ramp.min(opts.jobs).min(remaining).max(1);
                ramp = (ramp * 2).min(opts.jobs.max(1));
                c
            } else {
                (opts.jobs * 2).min(remaining).max(1)
            };
            let start_t = (acc.test.n as i64) + 1;
            let mut reserved = Vec::with_capacity(count);
            for offset in 0..count {
                reserved.push((start_t + (offset as i64), random_seed_hex()?));
            }
            store::with_transaction(db, true, || {
                for (t, seed) in &reserved {
                    db.execute(
                        "INSERT INTO edit_trials (plan,arm,t,seed) VALUES (?1,?2,?3,?4)",
                        params![oid, index, t, seed],
                    )?;
                }
                Ok(())
            })?;
            reserved
        };

        let harness = harness_opt.as_ref().unwrap();
        let outcomes = run_parallel(&batch, opts.jobs, |(_, seed)| harness.pair(&edit, seed))?;

        let mut verdicts = Vec::with_capacity(batch.len());
        for ((t, seed), (old, new)) in batch.into_iter().zip(outcomes) {
            let (status, detail) = verdict(&seed, &old, &new);
            verdicts.push((t, status, detail));
        }

        store::with_transaction(db, true, || {
            for (t, status, detail) in &verdicts {
                let detail_bytes = detail.as_ref().map(encoded);
                let updated = db.execute(
                    "UPDATE edit_trials SET status=?1,detail=?2 WHERE plan=?3 AND arm=?4 AND t=?5 AND status IS NULL",
                    params![status, detail_bytes, oid, index, t],
                )?;
                if updated != 1 {
                    return Err(RvcsError::msg(
                        "reserved trial no longer matches the audit stream",
                    ));
                }
            }
            Ok(())
        })?;

        for (_, status, detail) in verdicts {
            acc.observe(status, detail)?;
        }
    }

    let revision = plan["revision"].as_str().unwrap_or("").to_string();
    let mut report_map = serde_json::Map::new();
    report_map.insert("operation".to_string(), json!("edit-audit"));
    report_map.insert("plan".to_string(), json!(oid));
    report_map.insert("revision".to_string(), json!(revision));
    report_map.insert("base_tree".to_string(), plan["base_tree"].clone());
    report_map.insert("index".to_string(), json!(index));
    report_map.insert("name".to_string(), edit["name"].clone());
    report_map.insert("candidate_tree".to_string(), edit["candidate_tree"].clone());
    report_map.insert("bytes_saved".to_string(), edit["bytes_saved"].clone());
    report_map.insert("family_alpha".to_string(), plan["family_alpha"].clone());
    if let Value::Object(m) = acc.test.report() {
        for (k, v) in m {
            report_map.insert(k, v);
        }
    }
    report_map.insert("observed_differences".to_string(), json!(acc.diff_count));
    report_map.insert("unassessable".to_string(), json!(acc.unassessable_count));
    report_map.insert(
        "first_difference".to_string(),
        acc.first_diff.unwrap_or(Value::Null),
    );
    report_map.insert("first_error".to_string(), acc.first_err.unwrap_or(Value::Null));

    let report = Value::Object(report_map);
    let eid = store::save_report(db, &report, std::slice::from_ref(&revision))?;
    Ok((eid, report))
}
