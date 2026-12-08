use std::ffi::OsStr;
use std::fs;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use rusqlite::{Connection, params};
use serde_json::{Value, json};
use rvcs::editplan::which_executable;

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_rvcs"))
}

fn project_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

struct TestRepo {
    _tmp: tempfile::TempDir,
    root: PathBuf,
}

impl TestRepo {
    fn new() -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().to_path_buf();
        let r = Self { _tmp: tmp, root };
        r.cli(&["init"], None);
        r
    }

    fn cli(&self, args: &[&str], input: Option<&[u8]>) -> Vec<u8> {
        let mut cmd = Command::new(bin_path());
        cmd.args(args)
            .current_dir(&self.root)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if input.is_some() {
            cmd.stdin(Stdio::piped());
        }
        let mut child = cmd.spawn().unwrap();
        if let Some(bytes) = input {
            child.stdin.take().unwrap().write_all(bytes).unwrap();
        }
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "rvcs {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
        out.stdout
    }

    fn cli_env(&self, args: &[&str], vars: &[(&str, &OsStr)]) -> Value {
        let out = Command::new(bin_path())
            .args(args)
            .envs(vars.iter().copied())
            .current_dir(&self.root)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "rvcs {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    }

    fn cli_err(&self, args: &[&str]) -> String {
        let out = Command::new(bin_path())
            .args(args)
            .current_dir(&self.root)
            .output()
            .unwrap();
        assert!(!out.status.success(), "expected failure for {:?}", args);
        String::from_utf8_lossy(&out.stderr).into_owned()
    }

    fn json(&self, args: &[&str]) -> Value {
        let mut v = args.to_vec();
        v.push("--json");
        serde_json::from_slice(&self.cli(&v, None)).unwrap()
    }

    fn make_plan(&self, script: Option<&str>, extra: Option<Value>) -> Value {
        let default_script =
            "import sys\nx=int(sys.stdin.readline(),16)\nx=abs(x)\nx=abs(x)\nprint(x%2)\n";
        fs::write(self.root.join("run.py"), script.unwrap_or(default_script)).unwrap();
        let mut config = json!({
            "runner": ["python3", "run.py"],
            "scan_duplicates": ["run.py"],
            "epsilon": "1/3",
            "alpha": "1/5",
            "discovery_seeds": ["0".repeat(32), format!("{}1", "0".repeat(31))],
        });
        if let Some(Value::Object(m)) = extra {
            for (k, v) in m {
                config.as_object_mut().unwrap().insert(k, v);
            }
        }
        fs::write(
            self.root.join("audit.json"),
            serde_json::to_vec(&config).unwrap(),
        )
        .unwrap();
        self.cli(&["commit", "-m", "freeze", "run.py", "audit.json"], None);
        self.json(&["plan", "main", "audit.json"])
    }
}

#[test]
fn numbers_trees_and_binary_edits() {
    let repo = TestRepo::new();
    let mut raw = Vec::with_capacity(512);
    for _ in 0..2 {
        for b in 0..=255u8 {
            raw.push(b);
        }
    }
    let bin_file = repo.root.join("binary");
    fs::write(&bin_file, &raw).unwrap();
    fs::set_permissions(&bin_file, fs::Permissions::from_mode(0o755)).unwrap();
    repo.cli(&["commit", "-m", "binary", "binary"], None);

    let cases: [(&[&str], &[u8]); 3] = [
        (&["number", "main", "binary"], &raw),
        (&["number", "main", "binary", "--span", "0:2"], &raw[..2]),
        (&["number", "main", "binary", "--span", "2:2"], &[]),
    ];
    for (args, expected) in cases {
        let code = repo.cli(args, None);
        let decoded: Value = serde_json::from_slice(&repo.cli(&["decode"], Some(&code))).unwrap();
        assert_eq!(
            hex::decode(decoded["data_hex"].as_str().unwrap()).unwrap(),
            expected
        );
    }

    let tree_code = repo.cli(&["number", "main"], None);
    let tree: Value = serde_json::from_slice(&repo.cli(&["decode"], Some(&tree_code))).unwrap();
    assert_eq!(
        tree["files"],
        json!([{
            "data_hex": hex::encode(&raw),
            "executable": true,
            "path_hex": hex::encode(b"binary"),
        }])
    );

    let err = repo.cli_err(&["number", "main", "binary", "--span", "3:900"]);
    assert!(err.contains("outside"), "{err}");

    let plan = repo.make_plan(
        None,
        Some(json!({
            "scan_duplicates": [],
            "edits": [{
                "name": "compress span",
                "path": "binary",
                "start": 1,
                "end": 4,
                "replacement_hex": "00",
            }],
        })),
    );
    let edit = &plan["edits"][0];
    let mut expected = Vec::new();
    expected.extend_from_slice(&raw[..1]);
    expected.push(0);
    expected.extend_from_slice(&raw[4..]);

    let eid = plan["evidence_id"].as_str().unwrap();
    assert_eq!(repo.cli(&["proposal", eid, "1"], None), expected);
    let num = repo.cli(
        &["number", edit["candidate_tree"].as_str().unwrap(), "binary"],
        None,
    );
    assert_eq!(
        String::from_utf8(num).unwrap().trim(),
        format!("0x146{}", hex::encode(&expected))
    );
}

#[test]
fn one_stream_across_retries_concurrent_requests_and_discovery() {
    let repo = TestRepo::new();
    let plan = repo.make_plan(None, None);
    let plan_id = plan["evidence_id"].as_str().unwrap().to_string();

    assert_eq!(
        repo.json(&["plan", "main", "audit.json"])["evidence_id"]
            .as_str()
            .unwrap(),
        plan_id
    );
    assert_eq!(
        repo.json(&["profile", &plan_id])["edits"][0]["paired_risk"],
        "0"
    );
    assert_eq!(
        repo.json(&["audit", &plan_id, "1", "--to", "0"])["trials"],
        0
    );

    {
        let db = Connection::open(repo.root.join(".rvcs/store.db")).unwrap();
        db.execute_batch(
            "CREATE TABLE IF NOT EXISTS edit_trials
             (plan TEXT NOT NULL, arm INTEGER NOT NULL, t INTEGER NOT NULL, seed TEXT NOT NULL,
              status TEXT CHECK(status IN ('agree','different','unassessable')), detail BLOB,
              PRIMARY KEY(plan,arm,t));",
        )
        .unwrap();
        db.execute(
            "INSERT INTO edit_trials(plan,arm,t,seed) VALUES (?1,?2,?3,?4)",
            params![plan_id, 1i64, 1i64, "ab".repeat(16)],
        )
        .unwrap();
    }

    fs::write(
        repo.root.join("run.py"),
        "raise RuntimeError('uncommitted')\n",
    )
    .unwrap();

    let run_audit = |root: PathBuf, pid: String| {
        thread::spawn(move || {
            let out = Command::new(bin_path())
                .args(["audit", &pid, "1", "--to", "8", "--json"])
                .current_dir(root)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            serde_json::from_slice::<Value>(&out.stdout).unwrap()
        })
    };
    let h1 = run_audit(repo.root.clone(), plan_id.clone());
    let h2 = run_audit(repo.root.clone(), plan_id.clone());
    let r1 = h1.join().unwrap();
    let r2 = h2.join().unwrap();
    assert_eq!(r1, r2);
    assert_eq!(r1["observed_differences"], 0);
    assert_eq!(r1["unassessable"], 0);

    repo.cli(&["replay", &plan_id, "1", &"ff".repeat(16)], None);

    let db = Connection::open(repo.root.join(".rvcs/store.db")).unwrap();
    let mut stmt = db
        .prepare("SELECT t,seed,status FROM edit_trials ORDER BY t")
        .unwrap();
    let trials: Vec<(i64, String, String)> = stmt
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(trials.len(), 8);
    assert_eq!(trials[0], (1, "ab".repeat(16), "agree".to_string()));

    let reports_out = String::from_utf8(repo.cli(&["reports"], None)).unwrap();
    let audit_eid = r1["evidence_id"].as_str().unwrap();
    assert!(reports_out.contains(audit_eid));
    let fetched: Value = serde_json::from_slice(&repo.cli(&["evidence", audit_eid], None)).unwrap();
    assert_eq!(r1, fetched);
}

#[test]
fn failure_counts_as_loss_even_when_both_fail() {
    let repo = TestRepo::new();
    let plan = repo.make_plan(Some("x=0\nx=0\nraise RuntimeError('failed')\n"), None);
    let pid = plan["evidence_id"].as_str().unwrap();
    assert_eq!(
        repo.json(&["profile", pid])["edits"][0]["status"],
        "incomplete"
    );
    let report = repo.json(&["audit", pid, "1", "--to", "2"]);
    assert_eq!(report["conservative_losses"], 2);
    assert_eq!(report["unassessable"], 2);
    assert_eq!(report["observed_differences"], 0);
    assert!(report["first_difference"].is_null());
    assert!(!report["first_error"].is_null());
}

#[test]
fn registered_mixture_is_frozen_in_the_plan_and_used_by_the_audit() {
    let repo = TestRepo::new();
    let plan = repo.make_plan(None, Some(json!({ "mixture": "dyadic" })));
    assert_eq!(plan["mixture"], "dyadic");
    let report = repo.json(&[
        "audit",
        plan["evidence_id"].as_str().unwrap(),
        "1",
        "--to",
        "8",
    ]);
    assert_eq!(report["mixture"], "dyadic");

    let mut expected = rvcs::martingales::RiskTest::with_mixture(
        rvcs::rational::rat_frac(1, 3),
        rvcs::rational::rat_frac(1, 5),
        rvcs::martingales::Mixture::Dyadic,
    )
    .unwrap();
    for _ in 0..8 {
        expected.update(0).unwrap();
    }
    assert_eq!(report["first_crossing"], json!(expected.crossed_at));
    assert_eq!(
        report["e_value"].as_str().unwrap(),
        rvcs::rational::rat_str(&expected.capital())
    );

    // A contract that names no mixture produces the plan and the report it always did.
    let plain = TestRepo::new();
    let plan = plain.make_plan(None, None);
    assert!(plan.get("mixture").is_none());
    let report = plain.json(&[
        "audit",
        plan["evidence_id"].as_str().unwrap(),
        "1",
        "--to",
        "8",
    ]);
    assert!(report.get("mixture").is_none());
    assert_eq!(report["first_crossing"], 5);

    let invalid = TestRepo::new();
    fs::write(invalid.root.join("run.py"), "print(1)\nprint(1)\n").unwrap();
    fs::write(
        invalid.root.join("audit.json"),
        r#"{"runner": ["python3", "run.py"], "scan_duplicates": ["run.py"], "mixture": "triadic"}"#,
    )
    .unwrap();
    invalid.cli(&["commit", "-m", "freeze", "run.py", "audit.json"], None);
    let err = invalid.cli_err(&["plan", "main", "audit.json"]);
    assert!(err.contains("mixture must be"), "{err}");
}

#[test]
fn separate_pinned_sampler_and_fresh_filesystem_state() {
    let repo = TestRepo::new();
    fs::write(
        repo.root.join("sampler.py"),
        "import sys\nprint(int(sys.stdin.readline(),16) % 3)\n",
    )
    .unwrap();
    repo.cli(&["commit", "-m", "sampler", "sampler.py"], None);
    let script = "from pathlib import Path\nimport sys\nx=int(sys.stdin.readline())\nx=abs(x)\nx=abs(x)\np=Path('counter'); print(x, p.exists()); p.write_text('written')\n";
    let plan = repo.make_plan(
        Some(script),
        Some(json!({ "sampler": ["python3", "sampler.py"] })),
    );
    let pid = plan["evidence_id"].as_str().unwrap();
    let seed = format!("{}02", "00".repeat(15));
    let replay: Value =
        serde_json::from_slice(&repo.cli(&["replay", pid, "1", &seed], None)).unwrap();
    assert_eq!(replay["original"]["preview"], "2 False\n");
    assert_eq!(replay["candidate"]["preview"], "2 False\n");
    assert!(!repo.root.join("counter").exists());
}

#[test]
fn multi_file_revision_edit_resolves_a_single_coupled_intervention() {
    let repo = TestRepo::new();
    let original = "from pathlib import Path\nprint(Path('value').read_text().strip())\n";
    fs::write(repo.root.join("run.py"), original).unwrap();
    fs::write(repo.root.join("value"), "7\n").unwrap();
    repo.cli(&["commit", "-m", "baseline", "run.py", "value"], None);
    repo.cli(&["branch", "alternative"], None);
    fs::write(repo.root.join("run.py"), "print(7)\n").unwrap();
    repo.cli(
        &[
            "commit",
            "--branch",
            "alternative",
            "-m",
            "inline",
            "--remove",
            "value",
            "run.py",
        ],
        None,
    );
    let config = json!({
        "runner": ["python3", "run.py"],
        "revision_edits": [{
            "name": "inline constant file",
            "revision": "alternative",
            "paths": ["run.py", "value"],
        }],
        "discovery_seeds": ["0".repeat(32)],
    });
    fs::write(
        repo.root.join("contract.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    repo.cli(&["commit", "-m", "paired contract", "contract.json"], None);

    let plan = repo.json(&["plan", "main", "contract.json"]);
    let pid = plan["evidence_id"].as_str().unwrap();
    let edit = &plan["edits"][0];
    assert_eq!(repo.json(&["profile", pid])["edits"][0]["paired_risk"], "0");
    assert_eq!(
        repo.cli(&["proposal", pid, "1", "--path", "run.py"], None),
        b"print(7)\n"
    );
    let multi_prop: Value =
        serde_json::from_slice(&repo.cli(&["proposal", pid, "1"], None)).unwrap();
    assert_eq!(multi_prop["changes"].as_array().unwrap().len(), 2);
    repo.cli(
        &["export", edit["candidate_tree"].as_str().unwrap(), "alt"],
        None,
    );
    assert!(!repo.root.join("alt/value").exists());
    assert_eq!(
        String::from_utf8(repo.cli(&["show", "main", "run.py"], None)).unwrap(),
        original
    );
}

#[test]
fn real_two_language_example() {
    if which_executable("node").is_none() {
        return;
    }
    let repo = TestRepo::new();
    for name in ["main.py", "policy.js", "contract.json"] {
        fs::copy(
            project_dir().join("examples/polyglot").join(name),
            repo.root.join(name),
        )
        .unwrap();
    }
    repo.cli(
        &["commit", "-m", "polyglot", "main.py", "policy.js", "contract.json"],
        None,
    );
    let plan = repo.json(&["plan", "main", "contract.json"]);
    assert_eq!(plan["per_candidate_alpha"], "1/40");
    let prof = repo.json(&["profile", plan["evidence_id"].as_str().unwrap()]);
    let edits = prof["edits"].as_array().unwrap();
    assert_eq!(edits[0]["bytes_saved"], 21);
    assert_eq!(edits[1]["bytes_saved"], 10);
    assert_eq!(edits[0]["case_then_code"]["code_energy"], "0");
    assert_eq!(edits[1]["case_then_code"]["code_energy"], "1/2");
    assert_eq!(edits[1]["marginal_independent"], true);
    assert_eq!(edits[1]["first_difference"]["original"]["preview"], "1,0");
    assert_eq!(edits[1]["first_difference"]["candidate"]["preview"], "1,1");
}

#[test]
fn foreign_site_table_and_source_binding() {
    let repo = TestRepo::new();
    for name in ["routing.c", "traces.json"] {
        fs::copy(
            project_dir().join("examples/sites").join(name),
            repo.root.join(name),
        )
        .unwrap();
    }
    repo.cli(&["commit", "-m", "C traces", "routing.c", "traces.json"], None);
    let result = repo.json(&["filtration", "main", "traces.json"]);
    let sites = result["sites"].as_array().unwrap();
    for site in sites {
        let span = format!("{}:{}", site["start"], site["end"]);
        let num = repo.cli(&["number", "main", "routing.c", "--span", &span], None);
        assert_eq!(
            String::from_utf8(num).unwrap().trim(),
            site["fragment_number"].as_str().unwrap()
        );
    }
    assert_eq!(
        sites
            .iter()
            .map(|s| s["ordered_increment"].as_str().unwrap())
            .collect::<Vec<_>>(),
        vec!["0", "1/2"]
    );
    assert_eq!(
        sites
            .iter()
            .map(|s| s["given_other_sites"].as_str().unwrap())
            .collect::<Vec<_>>(),
        vec!["1/2", "1/2"]
    );

    let c_file = repo.root.join("routing.c");
    if which_executable("cc").is_some() {
        let driver = repo.root.join("driver.c");
        fs::write(
            &driver,
            "#include <stdio.h>\nint route(int,int);\nint main(void){for(int a=0;a<2;a++)for(int b=0;b<2;b++)printf(\"%d\",route(a,b));}\n",
        )
        .unwrap();
        let exe = repo.root.join("routing");
        let st = Command::new("cc")
            .args([c_file.to_str().unwrap(), driver.to_str().unwrap(), "-o", exe.to_str().unwrap()])
            .status()
            .unwrap();
        assert!(st.success());
        let observed = String::from_utf8(Command::new(&exe).output().unwrap().stdout).unwrap();
        let traces: Value =
            serde_json::from_slice(&fs::read(repo.root.join("traces.json")).unwrap()).unwrap();
        let expected: String = traces["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["outcome"].to_string())
            .collect();
        assert_eq!(observed, expected);
    }

    let replaced = fs::read_to_string(&c_file)
        .unwrap()
        .replace("left ^ right", "left | right");
    fs::write(&c_file, replaced).unwrap();
    repo.cli(&["commit", "-m", "changed", "routing.c"], None);
    let err = repo.cli_err(&["filtration", "main", "traces.json"]);
    assert!(err.contains("fingerprint differs"), "{err}");
}

#[test]
fn deadline_covers_output_held_open_after_the_adapter_exits() {
    let repo = TestRepo::new();
    // Both versions exit at once and leave a helper attached to standard output for far
    // longer than the registered deadline.
    let script = "import subprocess, sys\ntape = sys.stdin.readline()\nsubprocess.Popen(['sleep', '30'])\nsubprocess.Popen(['sleep', '30'])\nprint(tape[:4])\n";
    let plan = repo.make_plan(Some(script), Some(json!({ "timeout_seconds": 3 })));
    let pid = plan["evidence_id"].as_str().unwrap();

    let started = Instant::now();
    let report = repo.json(&["audit", pid, "1", "--to", "1"]);
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(25),
        "two three-second deadlines took {elapsed:?}"
    );
    assert_eq!(report["conservative_losses"], 1);
    assert_eq!(report["unassessable"], 1);
    for side in ["original", "candidate"] {
        let message = report["first_error"][side]["adapter_error"]
            .as_str()
            .unwrap();
        assert!(
            message.contains("timed out") && message.contains("did not end"),
            "{message}"
        );
    }
}

#[test]
fn nothing_an_adapter_starts_outlives_its_invocation() {
    let repo = TestRepo::new();
    let marker = repo.root.join("late-write");
    // The helper detaches from the adapter's streams, so each observation completes at once.
    // Left alone it would write the marker two seconds later.
    let script = "import subprocess, sys\ntape = sys.stdin.readline()\nsubprocess.Popen(['sh', '-c', 'sleep 2; echo late >> \"$RVCS_TEST_MARKER\"'], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\nprint(tape[:4])\nprint(tape[:4])\n";
    let plan = repo.make_plan(Some(script), None);
    let pid = plan["evidence_id"].as_str().unwrap();

    let replay = repo.cli_env(
        &["replay", pid, "1", &"0".repeat(32)],
        &[("RVCS_TEST_MARKER", marker.as_os_str())],
    );
    assert_eq!(replay["original"]["preview"], "0000\n0000\n");
    assert_eq!(replay["candidate"]["preview"], "0000\n");

    thread::sleep(Duration::from_millis(3500));
    assert!(
        !marker.exists(),
        "a process outlived the adapter that started it: {:?}",
        fs::read_to_string(&marker)
    );
}

#[test]
fn host_tools_start_under_the_name_they_were_found_by() {
    // `python3` inside a virtual environment is a symbolic link to the base interpreter, and
    // the interpreter recognizes the environment only from the path it was started through.
    let outside = tempfile::tempdir().unwrap();
    let venv = outside.path().join("venv");
    let created = Command::new("python3")
        .args(["-m", "venv", "--without-pip"])
        .arg(&venv)
        .output();
    let link = venv.join("bin").join("python3");
    if !created.is_ok_and(|out| out.status.success()) || !link.is_symlink() {
        return;
    }
    let search = std::env::join_paths(
        std::iter::once(venv.join("bin"))
            .chain(std::env::split_paths(&std::env::var_os("PATH").unwrap())),
    )
    .unwrap();
    let vars = [("PATH", search.as_os_str())];

    let repo = TestRepo::new();
    fs::write(
        repo.root.join("run.py"),
        "import sys\nsys.stdin.readline()\ninside = sys.prefix != sys.base_prefix\ninside = sys.prefix != sys.base_prefix\nprint(inside)\n",
    )
    .unwrap();
    let config = json!({
        "runner": ["python3", "run.py"],
        "scan_duplicates": ["run.py"],
    });
    fs::write(
        repo.root.join("audit.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    repo.cli(&["commit", "-m", "freeze", "run.py", "audit.json"], None);

    let plan = repo.cli_env(&["plan", "main", "audit.json", "--json"], &vars);
    // The fingerprint still names the file the link resolves to.
    let pinned = plan["external_tools"]["python3"]["path"].as_str().unwrap();
    assert_eq!(PathBuf::from(pinned), fs::canonicalize(&link).unwrap());

    let replay = repo.cli_env(
        &[
            "replay",
            plan["evidence_id"].as_str().unwrap(),
            "1",
            &"0".repeat(32),
        ],
        &vars,
    );
    assert_eq!(replay["status"], "agree");
    assert_eq!(replay["original"]["preview"], "True\n");
}

#[test]
fn until_decided_stops_early_on_acceptance_and_on_rejection() {
    let repo = TestRepo::new();
    // Candidate 1 removes the duplicate `x = abs(x)` (behavior preserved).
    // Candidate 2 removes one of the two bit-flips `y = 1 - y` (flips every output).
    let script = "import sys\nx = int(sys.stdin.readline(), 16)\nx = abs(x)\nx = abs(x)\ny = x % 2\ny = 1 - y\ny = 1 - y\nprint(y)\n";
    let plan = repo.make_plan(Some(script), Some(json!({ "epsilon": "1/3", "alpha": "2/5" })));
    let pid = plan["evidence_id"].as_str().unwrap();

    // Per-candidate alpha is (2/5)/2 = 1/5 (threshold 5).
    // Candidate 1 crosses acceptance on trial 5 and stops immediately with --until-decided.
    let acc_rep = repo.json(&["audit", pid, "1", "--to", "500", "--until-decided", "--jobs", "1"]);
    assert_eq!(acc_rep["trials"], 5);
    assert_eq!(acc_rep["first_crossing"], 5);
    assert!(acc_rep["first_rejection"].is_null());
    assert_eq!(
        acc_rep["decision"],
        "risk below tolerance under the registered law"
    );

    // Without --until-decided, --to 12 still runs to trial 12 while keeping first_crossing = 5.
    let cont_rep = repo.json(&["audit", pid, "1", "--to", "12", "--jobs", "2"]);
    assert_eq!(cont_rep["trials"], 12);
    assert_eq!(cont_rep["first_crossing"], 5);

    // Candidate 2 fails on every seed: q = 1 (half share) reaches 0.5 * 3^3 = 13.5 >= 5 by trial 3.
    let rej_rep = repo.json(&["audit", pid, "2", "--to", "500", "--until-decided", "--jobs", "1"]);
    let rej_trials = rej_rep["trials"].as_u64().unwrap();
    assert!(rej_trials <= 4, "expected rapid rejection, took {rej_trials} trials");
    assert!(rej_rep["first_crossing"].is_null());
    assert_eq!(rej_rep["first_rejection"], rej_trials);
    assert_eq!(
        rej_rep["decision"],
        "risk above tolerance under the registered law"
    );

    let human = String::from_utf8(repo.cli(&["audit", pid, "2", "--to", "0"], None)).unwrap();
    assert!(human.contains("risk above tolerance"), "{human}");
    assert!(human.contains("first rejection"), "{human}");
}

#[test]
fn build_command_runs_once_per_tree_and_parallel_jobs_recover_pending_batches() {
    let repo = TestRepo::new();
    let build_counter = repo.root.join("external-build-count");

    // `build.py` compiles an executable `./app` inside the staged tree and appends one line to
    // RVCS_BUILD_LOG so we verify it runs once per prepared tree rather than once per trial.
    let build_py = r##"import os, stat
log = os.environ.get("RVCS_BUILD_LOG")
if log:
    with open(log, "a") as f:
        f.write("built\n")
with open("source.txt") as f:
    lines = [l.strip() for l in f if l.strip()]
script = "#!/usr/bin/env python3\nimport sys\ns = sys.stdin.readline().strip()\nprint(len(s), " + repr(len(set(lines))) + ")\n"
with open("app", "w") as f:
    f.write(script)
os.chmod("app", 0o755)
"##;
    fs::write(repo.root.join("build.py"), build_py).unwrap();
    fs::write(repo.root.join("source.txt"), "keep\nkeep\n").unwrap();
    let config = json!({
        "build": ["python3", "build.py"],
        "runner": ["./app"],
        "scan_duplicates": ["source.txt"],
        "epsilon": "1/3",
        "alpha": "1/5",
    });
    fs::write(
        repo.root.join("audit.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    repo.cli(
        &["commit", "-m", "with build", "build.py", "source.txt", "audit.json"],
        None,
    );

    let plan = repo.json(&["plan", "main", "audit.json"]);
    let pid = plan["evidence_id"].as_str().unwrap();
    assert_eq!(plan["external_tools"]["./app"]["source"], "build");

    // Pre-insert 3 trailing uncommitted trials to simulate an interrupted parallel batch.
    {
        let db = Connection::open(repo.root.join(".rvcs/store.db")).unwrap();
        db.execute_batch(
            "CREATE TABLE IF NOT EXISTS edit_trials
             (plan TEXT NOT NULL, arm INTEGER NOT NULL, t INTEGER NOT NULL, seed TEXT NOT NULL,
              status TEXT CHECK(status IN ('agree','different','unassessable')), detail BLOB,
              PRIMARY KEY(plan,arm,t));",
        )
        .unwrap();
        for (t, byte) in [(1i64, "11"), (2, "22"), (3, "33")] {
            db.execute(
                "INSERT INTO edit_trials(plan,arm,t,seed) VALUES (?1,?2,?3,?4)",
                params![pid, 1i64, t, byte.repeat(16)],
            )
            .unwrap();
        }
    }

    let report = repo.cli_env(
        &["audit", pid, "1", "--to", "16", "--jobs", "4", "--json"],
        &[("RVCS_BUILD_LOG", build_counter.as_os_str())],
    );
    assert_eq!(report["trials"], 16);
    assert_eq!(report["observed_differences"], 0);
    assert_eq!(report["unassessable"], 0);
    assert_eq!(report["first_crossing"], 5);

    // Exactly 2 trees were built (baseline + selected candidate), across 16 paired trials (32 runs).
    let log_text = fs::read_to_string(&build_counter).unwrap();
    assert_eq!(log_text.lines().count(), 2, "build log: {log_text}");

    let db = Connection::open(repo.root.join(".rvcs/store.db")).unwrap();
    let mut stmt = db
        .prepare("SELECT t, seed, status FROM edit_trials ORDER BY t")
        .unwrap();
    let rows: Vec<(i64, String, String)> = stmt
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(rows.len(), 16);
    assert_eq!(rows[0], (1, "11".repeat(16), "agree".to_string()));
    assert_eq!(rows[1], (2, "22".repeat(16), "agree".to_string()));
    assert_eq!(rows[2], (3, "33".repeat(16), "agree".to_string()));
}

#[test]
fn import_git_and_proposal_patch_roundtrip_with_git_apply() {
    if which_executable("git").is_none() {
        return;
    }
    let git_tmp = tempfile::tempdir().unwrap();
    let git_root = git_tmp.path();
    let run_git = |args: &[&str]| {
        let out = Command::new("git")
            .args(args)
            .current_dir(git_root)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    };

    run_git(&["init", "-b", "main"]);
    run_git(&["config", "user.email", "test@example.com"]);
    run_git(&["config", "user.name", "Test"]);

    // Baseline tree: executable runner, a file without trailing newline, and an extra helper file.
    let runner_p = git_root.join("run.py");
    fs::write(
        &runner_p,
        "#!/usr/bin/env python3\nfrom pathlib import Path\nprint(Path('msg.txt').read_text())\n",
    )
    .unwrap();
    fs::set_permissions(&runner_p, fs::Permissions::from_mode(0o755)).unwrap();
    fs::write(git_root.join("msg.txt"), "hello-without-newline").unwrap();
    fs::write(git_root.join("unused.txt"), "redundant bytes to delete\n").unwrap();
    let contract = json!({
        "runner": ["./run.py"],
        "revision_edits": [{
            "name": "trim unused file and shorten runner",
            "revision": "slim",
            "paths": ["run.py", "msg.txt", "unused.txt"]
        }]
    });
    fs::write(
        git_root.join("contract.json"),
        serde_json::to_vec(&contract).unwrap(),
    )
    .unwrap();
    run_git(&["add", "run.py", "msg.txt", "unused.txt", "contract.json"]);
    run_git(&["commit", "-m", "baseline snapshot"]);

    // Candidate git branch `slim`: deletes `unused.txt`, modifies `run.py` and `msg.txt` (still no trailing LF).
    run_git(&["checkout", "-b", "slim"]);
    fs::write(&runner_p, "#!/usr/bin/env python3\nprint('hi')\n").unwrap();
    fs::set_permissions(&runner_p, fs::Permissions::from_mode(0o755)).unwrap();
    fs::write(git_root.join("msg.txt"), "hi").unwrap();
    run_git(&["rm", "unused.txt"]);
    run_git(&["add", "run.py", "msg.txt"]);
    run_git(&["commit", "-m", "slim branch"]);
    run_git(&["checkout", "main"]);

    let repo = TestRepo::new();
    let git_dir_str = git_root.to_str().unwrap();
    let base_rev = String::from_utf8(
        repo.cli(&["import-git", "main", "--repo", git_dir_str], None),
    )
    .unwrap();
    let base_rev = base_rev.trim();
    // Re-importing the exact same Git tree is idempotent.
    let base_again = String::from_utf8(
        repo.cli(&["import-git", "main", "--repo", git_dir_str], None),
    )
    .unwrap();
    assert_eq!(base_again.trim(), base_rev);

    repo.cli(&["branch", "slim", "main"], None);
    repo.cli(
        &["import-git", "slim", "--branch", "slim", "--repo", git_dir_str],
        None,
    );

    let plan = repo.json(&["plan", "main", "contract.json"]);
    let pid = plan["evidence_id"].as_str().unwrap();
    let cand_tree = plan["edits"][0]["candidate_tree"].as_str().unwrap();

    let patch_bytes = repo.cli(&["proposal", pid, "1", "--patch"], None);
    let patch_path = repo.root.join("candidate.patch");
    fs::write(&patch_path, &patch_bytes).unwrap();

    // Apply the generated unified diff directly to the baseline Git working tree via `git apply`.
    run_git(&["apply", patch_path.to_str().unwrap()]);

    let exported = repo.root.join("exported");
    repo.cli(&["export", cand_tree, "exported"], None);

    assert!(!git_root.join("unused.txt").exists());
    for rel in ["run.py", "msg.txt", "contract.json"] {
        assert_eq!(
            fs::read(git_root.join(rel)).unwrap(),
            fs::read(exported.join(rel)).unwrap(),
            "mismatch after git apply on {rel}"
        );
    }
    let mode = fs::metadata(git_root.join("run.py"))
        .unwrap()
        .permissions()
        .mode();
    assert_ne!(mode & 0o100, 0);
}

#[test]
fn trace_compile_and_trace_python_produce_valid_filtration_tables() {
    // 1. Language-agnostic `trace compile` on examples/sites/routing.c using substring anchors.
    let repo = TestRepo::new();
    fs::copy(
        project_dir().join("examples/sites/routing.c"),
        repo.root.join("routing.c"),
    )
    .unwrap();
    repo.cli(&["commit", "-m", "routing source", "routing.c"], None);

    let spec = json!({
        "sites": [
            { "name": "left", "path": "routing.c", "match": "int left = a & 1;" },
            { "name": "right", "path": "routing.c", "match": "int right = b & 1;" }
        ]
    });
    fs::write(
        repo.root.join("spec.json"),
        serde_json::to_vec(&spec).unwrap(),
    )
    .unwrap();
    // Supply duplicated raw JSONL observations keyed by site name; counts should merge to 2 each.
    let obs_jsonl = concat!(
        r#"{"sites":{"left":0,"right":0},"outcome":0}"#, "\n",
        r#"{"sites":{"left":0,"right":0},"outcome":0}"#, "\n",
        r#"{"sites":{"left":0,"right":1},"outcome":1,"count":2}"#, "\n",
        r#"{"sites":{"left":1,"right":0},"outcome":1,"count":2}"#, "\n",
        r#"{"sites":{"left":1,"right":1},"outcome":0,"count":2}"#, "\n",
    );
    fs::write(repo.root.join("obs.jsonl"), obs_jsonl).unwrap();

    repo.cli(
        &[
            "trace",
            "compile",
            "main",
            "spec.json",
            "--observations",
            "obs.jsonl",
            "-o",
            "compiled_traces.json",
        ],
        None,
    );
    let compiled: Value =
        serde_json::from_slice(&fs::read(repo.root.join("compiled_traces.json")).unwrap()).unwrap();
    assert_eq!(compiled["sites"][0]["start"], 30);
    assert_eq!(compiled["sites"][0]["end"], 47);
    assert_eq!(compiled["sites"][1]["start"], 52);
    assert_eq!(compiled["sites"][1]["end"], 70);
    assert_eq!(compiled["rows"].as_array().unwrap().len(), 4);

    repo.cli(&["commit", "-m", "compiled traces", "compiled_traces.json"], None);
    let filt = repo.json(&["filtration", "main", "compiled_traces.json"]);
    assert_eq!(filt["total_frequency"], 8);
    assert_eq!(filt["sites"][0]["ordered_increment"], "0");
    assert_eq!(filt["sites"][1]["ordered_increment"], "1/2");
    assert_eq!(filt["sites"][0]["given_other_sites"], "1/2");
    assert_eq!(filt["unexplained_after_all_sites"], "0");

    // 2. `trace python` on examples/policy.py::same_bucket across the full Boolean domain.
    fs::copy(
        project_dir().join("examples/policy.py"),
        repo.root.join("policy.py"),
    )
    .unwrap();
    repo.cli(&["commit", "-m", "add policy", "policy.py"], None);

    let py_spec = json!({
        "function": "policy.py::same_bucket",
        "boolean_domain": true,
        "sites": [
            { "name": "enc_left", "path": "policy.py", "line": 12 },
            { "name": "enc_right", "path": "policy.py", "line": 13 }
        ]
    });
    fs::write(
        repo.root.join("py_spec.json"),
        serde_json::to_vec(&py_spec).unwrap(),
    )
    .unwrap();
    repo.cli(
        &["trace", "python", "main", "py_spec.json", "-o", "py_traces.json"],
        None,
    );
    repo.cli(&["commit", "-m", "python traces", "py_traces.json"], None);

    let py_filt = repo.json(&["filtration", "main", "py_traces.json"]);
    assert_eq!(py_filt["total_frequency"], 8);
    assert_eq!(py_filt["sites"][0]["ordered_increment"], "0");
    assert_eq!(py_filt["sites"][1]["ordered_increment"], "1/2");
    assert_eq!(py_filt["unexplained_after_all_sites"], "0");
}
