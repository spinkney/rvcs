use std::collections::HashMap;
use std::fmt::Write;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write as IoWrite};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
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
            fs::copy(&src_path, &dst_path)?;
            let perms = fs::metadata(&src_path)?.permissions();
            fs::set_permissions(&dst_path, perms)?;
        }
    }
    Ok(())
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

pub struct Harness<'a> {
    db: &'a Connection,
    plan: &'a Value,
    directory: PathBuf,
    original: PathBuf,
    alternatives: HashMap<String, Value>,
    invoked: HashMap<String, PathBuf>,
    timeout: Duration,
}

impl<'a> Harness<'a> {
    pub fn new(db: &'a Connection, plan: &'a Value, directory: &Path) -> Result<Self> {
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
        let actual = editplan::check_tools(recorded_obj.keys().map(String::as_str), &tree)?;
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

        let original = directory.join("original");
        store::write_tree(db, &tree, &original)?;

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

        Ok(Self {
            db,
            plan,
            directory: directory.to_path_buf(),
            original,
            alternatives,
            invoked,
            timeout: Duration::from_secs(timeout_secs),
        })
    }

    pub fn invoke(&self, tree_id: &str, argv: &[String], input_data: &[u8]) -> Result<Observation> {
        let tool_info = &self.plan["external_tools"][&argv[0]];
        let source_kind = tool_info["source"].as_str().unwrap_or("host");
        let tool_path = tool_info["path"].as_str().unwrap_or(&argv[0]);
        let program = if source_kind == "host" {
            if let Some(found) = self.invoked.get(&argv[0]) {
                if fs::canonicalize(found)
                    .ok()
                    .is_none_or(|resolved| resolved.to_string_lossy() != tool_path)
                {
                    return Err(RvcsError::msg(
                        "registered executable fingerprint changed; register the new environment separately",
                    ));
                }
                found.clone()
            } else {
                PathBuf::from(tool_path)
            }
        } else {
            PathBuf::from(format!("./{tool_path}"))
        };

        let scratch = tempfile::Builder::new().tempdir_in(&self.directory)?;
        let work = scratch.path().join("repo");
        let edit_opt = self.alternatives.get(tree_id);
        if let Some(edit) = edit_opt {
            if edit.get("changes").is_some() {
                let entries = numbering::entries(self.db, tree_id)?;
                store::write_tree(self.db, &entries, &work)?;
            } else {
                copy_dir_recursive(&self.original, &work)?;
                let edit_path = edit["path"].as_str().unwrap_or("");
                let new_blob = edit["new_blob"].as_str().unwrap_or("");
                fs::write(work.join(edit_path), store::get(self.db, new_blob, "blob")?)?;
            }
        } else {
            copy_dir_recursive(&self.original, &work)?;
        }

        let mut cmd = Command::new(&program);
        cmd.args(&argv[1..])
            .current_dir(&work)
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
        let deadline = Instant::now() + self.timeout;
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

        if let Some(e) = wait_error {
            return Ok(Observation::err(format!("adapter wait failed: {e}")));
        }
        // The adapter is still running or not yet reaped, so the group ID is still its own.
        // Killing the group stops an adapter that timed out and removes whatever a finished
        // one left running in its session, so one invocation cannot disturb the next.
        unsafe {
            let _ = libc::killpg(pid, libc::SIGKILL);
        }
        let status = child.wait();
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
        let mut cases = Vec::with_capacity(seeds.len());
        for seed in &seeds {
            cases.push(harness.input(seed)?);
        }
        let mut baseline = Vec::with_capacity(cases.len());
        for case in &cases {
            baseline.push(harness.output(base_tree, case)?);
        }

        for edit in edits {
            let cand_tree = edit["candidate_tree"].as_str().unwrap_or("");
            let mut pairs = Vec::new();
            let mut failures = Vec::new();
            let mut first_witness: Option<Value> = None;

            for ((seed, case), old) in seeds.iter().zip(cases.iter()).zip(baseline.iter()) {
                let new = harness.output(cand_tree, case)?;
                let (status, witness) = verdict(seed, old, &new);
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
    if target < 0 {
        return Err(RvcsError::msg("trial target must be nonnegative"));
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
    let mut pending: Option<String> = None;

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
            if t != (acc.test.n as i64) + 1 || pending.is_some() {
                return Err(RvcsError::msg(
                    "audit stream has a gap or a nonterminal pending trial",
                ));
            }
            match status_opt {
                None => pending = Some(seed),
                Some(st) => {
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

    let harness_opt = if acc.test.n < target_u64 || pending.is_some() {
        Some(Harness::new(db, plan, tmp.path())?)
    } else {
        None
    };

    while acc.test.n < target_u64 || pending.is_some() {
        let t = (acc.test.n as i64) + 1;
        let seed = match pending.take() {
            Some(s) => s,
            None => {
                let fresh = random_seed_hex()?;
                store::with_transaction(db, true, || {
                    db.execute(
                        "INSERT INTO edit_trials (plan,arm,t,seed) VALUES (?1,?2,?3,?4)",
                        params![oid, index, t, fresh],
                    )?;
                    Ok(())
                })?;
                fresh
            }
        };
        let harness = harness_opt.as_ref().unwrap();
        let (old, new) = harness.pair(&edit, &seed)?;
        let (status, detail) = verdict(&seed, &old, &new);
        let detail_bytes = detail.as_ref().map(encoded);
        store::with_transaction(db, true, || {
            let updated = db.execute(
                "UPDATE edit_trials SET status=?1,detail=?2 WHERE plan=?3 AND arm=?4 AND t=?5 AND status IS NULL",
                params![status, detail_bytes, oid, index, t],
            )?;
            if updated != 1 {
                return Err(RvcsError::msg(
                    "reserved trial no longer matches the audit stream",
                ));
            }
            Ok(())
        })?;
        acc.observe(status, detail)?;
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
