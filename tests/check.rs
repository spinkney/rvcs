use std::fs;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::Path;
use std::process::{Command, Output};

use serde_json::{Value, json};
use tempfile::{TempDir, tempdir};

struct Git(TempDir);

impl Git {
    fn new() -> Self {
        let repo = Self(tempdir().unwrap());
        repo.git(&["init", "-b", "main"]);
        repo.git(&["config", "user.name", "Test"]);
        repo.git(&["config", "user.email", "test@example.com"]);
        repo
    }

    fn path(&self) -> &Path {
        self.0.path()
    }

    fn git(&self, args: &[&str]) -> String {
        let out = Command::new("git")
            .args(args)
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .current_dir(self.path())
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        String::from_utf8(out.stdout).unwrap().trim().to_owned()
    }

    fn write(&self, path: &str, text: &str) {
        let p = self.path().join(path);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, text).unwrap();
    }

    fn commit(&self) -> String {
        self.git(&["add", "-A"]);
        self.git(&["commit", "-m", "fixture"]);
        self.git(&["rev-parse", "HEAD"])
    }

    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_rvcs"));
        cmd.current_dir(self.path())
            .args(["check", "HEAD~1", "HEAD"]);
        cmd
    }

    fn check(&self, args: &[&str], code: i32) -> Value {
        let out = self.command().args(args).arg("--json").output().unwrap();
        let data = report(out, code);
        assert!(!self.path().join(".rvcs").exists());
        data
    }
}

fn report(out: Output, code: i32) -> Value {
    assert_eq!(out.status.code(), Some(code), "{out:?}");
    assert!(out.stderr.is_empty(), "{out:?}");
    serde_json::from_slice(&out.stdout).unwrap()
}

#[test]
fn checks_the_committed_policy_without_touching_the_index_or_worktree() {
    let repo = Git::new();
    let file = "sub dir/rules[1].py";
    let target = "sub dir/rules[1].py::route";
    repo.write(file, "def route(a, noise): return (a ^ noise) ^ noise");
    symlink(file, repo.path().join("unrelated")).unwrap();
    let base = repo.commit();
    repo.write(file, "def route(a, noise): return a");
    let candidate = repo.commit();
    repo.write(file, "def route(a, noise): return not a");
    repo.git(&["add", file]);
    repo.write(file, "broken working copy");
    let before = repo.git(&["status", "--porcelain"]);
    let out = repo
        .command()
        .current_dir(repo.path().join("sub dir"))
        .args(["--function", target, "--json"])
        .output()
        .unwrap();
    let data = report(out, 0);
    assert_eq!(data["status"], "equivalent");
    assert_eq!(data["scope"], "boolean_domain");
    assert_eq!(data["base_commit"], base);
    assert_eq!(data["candidate_commit"], candidate);
    assert_eq!(data["base_tree"], repo.git(&["rev-parse", "HEAD~1^{tree}"]));
    assert_eq!(
        data["candidate_tree"],
        repo.git(&["rev-parse", "HEAD^{tree}"])
    );
    let row = &data["functions"][0];
    assert_eq!(row["domain_size"], 4);
    assert_eq!(
        row["old_blob"],
        repo.git(&["rev-parse", &format!("HEAD~1:{file}")])
    );
    assert!(row["cpython"].is_string());
    assert_eq!(row["executed_assignments_per_revision"], 0);
    assert_eq!(repo.git(&["status", "--porcelain"]), before);
    assert_eq!(
        fs::read_to_string(repo.path().join(file)).unwrap(),
        "broken working copy"
    );
    assert!(!repo.path().join(".rvcs").exists());
    let err = repo.check(&["--function", "unrelated::route"], 2);
    assert!(
        err["functions"][0]["reason"]
            .as_str()
            .unwrap()
            .contains("regular Git file")
    );
}

#[test]
fn every_requested_function_must_match_even_outside_the_base_workload() {
    let repo = Git::new();
    repo.write("p.py", "def f(a): return a\ndef g(a): return 'hold'");
    repo.write("calls.json", r#"{"inputs":["a"],"counts":{"0":7}}"#);
    repo.commit();
    repo.write(
        "p.py",
        "def f(a): return not not a\ndef g(a): return 'ship' if a else 'hold'",
    );
    repo.write("calls.json", r#"{"inputs":["a"],"counts":{"1":7}}"#);
    repo.commit();

    let args = [
        "--function",
        "p.py::f",
        "--function",
        "p.py::g",
        "--workload",
        "calls.json",
    ];
    let data = repo.check(&args, 1);
    assert_eq!(data["status"], "changed");
    assert_eq!(
        data["workload_blob"],
        repo.git(&["rev-parse", "HEAD~1:calls.json"])
    );
    assert_eq!(data["functions"][0]["equivalent"], true);
    let row = &data["functions"][1];
    assert_eq!(row["probability_changed"], "0");
    assert_eq!(
        row["witness"],
        json!({"input":{"a":true},"old_return":"hold","new_return":"ship"})
    );
    let weighted = repo.check(&["--function", "p.py::g", "--prob", "a=1/17"], 1);
    assert_eq!(weighted["functions"][0]["probability_changed"], "1/17");
    for targets in [["g", "absent"], ["absent", "g"]] {
        let mixed = repo.check(
            &[
                "--function",
                &format!("p.py::{}", targets[0]),
                "--function",
                &format!("p.py::{}", targets[1]),
            ],
            1,
        );
        assert_eq!(mixed["status"], "changed");
    }
    let human = repo.command().args(args).output().unwrap();
    assert_eq!(human.status.code(), Some(1));
    let text = String::from_utf8(human.stdout).unwrap();
    assert!(
        text.starts_with("NO") && text.contains("ship") && text.contains("hold"),
        "{text}"
    );
}

#[test]
fn an_early_reader_exit_cannot_turn_a_failure_into_a_pass() {
    let repo = Git::new();
    repo.write("p.py", "def f(a): return a");
    repo.commit();
    repo.write("p.py", "def f(a): return not a");
    repo.commit();
    for (function, code) in [("f", 1), ("absent", 2)] {
        let (reader, writer) = std::io::pipe().unwrap();
        drop(reader);
        let out = repo
            .command()
            .args(["--function", &format!("p.py::{function}")])
            .stdout(writer)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(code));
        assert!(out.stderr.is_empty());
    }
}

#[test]
fn unsupported_behavior_cannot_approve_a_removal() {
    let repo = Git::new();
    repo.write("p.py", "def f(x): return x\ndef g(x): return x");
    repo.commit();
    repo.write("p.py", "def f(x): return x\ndef g(x): print(x); return x");
    repo.commit();
    for bad in [
        "p.py::g",
        "p.py::missing",
        "absent.py::f",
        "../p.py::f",
        "bad",
    ] {
        let data = repo.check(&["--function", "p.py::f", "--function", bad], 2);
        assert_eq!(data["status"], "unverified");
        assert!(data["functions"][1]["reason"].is_string());
    }
    let result = repo.check(&["--function", "p.py::f", "--prob", "typo=1"], 2);
    assert_eq!(result["status"], "unverified");
    let out = Command::new(env!("CARGO_BIN_EXE_rvcs"))
        .args([
            "check",
            "no-such-ref",
            "HEAD",
            "--function",
            "p.py::f",
            "--json",
        ])
        .current_dir(repo.path())
        .output()
        .unwrap();
    assert_eq!(report(out, 2)["status"], "unverified");
    for args in [
        vec![],
        vec!["--function", "p.py::f", "--contract", "policy.json"],
    ] {
        let output = repo.command().args(args).output().unwrap();
        assert_eq!(output.status.code(), Some(2));
    }
}

#[test]
fn the_default_check_rejects_sources_that_cpython_cannot_compile() {
    let repo = Git::new();
    let valid = "def f(a): return a\n";
    let invalid = [
        "def f(a): __debug__ = a; return __debug__",
        "def f(a): return a\n#\0",
        "def f(a): return a\ndef g(): break",
    ];
    for i in 0..invalid.len() {
        repo.write(&format!("{i}.py"), valid);
    }
    repo.commit();
    for (i, source) in invalid.iter().enumerate() {
        repo.write(&format!("{i}.py"), source);
    }
    repo.commit();
    for i in 0..invalid.len() {
        let result = repo.check(&["--function", &format!("{i}.py::f")], 2);
        assert_eq!(result["status"], "unverified");
        assert!(result["functions"][0]["reason"].is_string());
    }
}

#[test]
fn the_interpreter_must_confirm_the_entire_domain_when_requested() {
    let repo = Git::new();
    repo.write("p.py", "def f(a): return a");
    repo.commit();
    repo.write("p.py", "def f(a): return not not a");
    repo.commit();
    let fake = repo.path().join("python3");
    let mut paths = vec![repo.path().to_owned()];
    paths.extend(std::env::split_paths(&std::env::var_os("PATH").unwrap()));
    let path = std::env::join_paths(paths).unwrap();
    let marker = repo.path().join("called");
    for reply in ["ok", r#"{"version":"3.13","checked":1}"#] {
        repo.write(
            "python3",
            &format!(
                r#"#!/bin/sh
case "$5" in
    *'exec(code, env)'*) touch "$MARKER"; echo '{reply}' ;;
    *) echo '{{"version":"3.13","checked":0}}' ;;
esac
"#
            ),
        );
        fs::set_permissions(&fake, fs::Permissions::from_mode(0o755)).unwrap();
        let mut command = repo.command();
        command
            .env("PATH", &path)
            .env("MARKER", &marker)
            .args(["--function", "p.py::f", "--json"]);
        let plain = report(command.output().unwrap(), 0);
        assert_eq!(plain["status"], "equivalent");
        assert!(!marker.exists());
        let incomplete = report(command.arg("--trusted").output().unwrap(), 2);
        assert_eq!(incomplete["status"], "unverified");
        assert!(marker.exists());
        fs::remove_file(&marker).unwrap();
    }
}

#[test]
fn trusted_check_compares_typed_cpython_returns_and_respects_its_limit() {
    let repo = Git::new();
    let params = (0..17)
        .map(|i| format!("x{i}"))
        .collect::<Vec<_>>()
        .join(",");
    let other = format!("def large({params}): return x0\ndef zero(): return True\n");
    repo.write(
        "p.py",
        &format!("{other}def f(a): return -100 if a else 99"),
    );
    repo.commit();
    repo.write(
        "p.py",
        &format!(
            "{}def f(a): return 99 if not a else -100",
            other.replace("True", "1")
        ),
    );
    repo.commit();
    let checked = repo.check(&["--function", "p.py::f", "--trusted"], 0);
    assert!(checked["functions"][0]["cpython"].is_string());
    assert_eq!(
        checked["functions"][0]["executed_assignments_per_revision"],
        2
    );
    let mismatch = repo.check(&["--function", "p.py::zero", "--trusted"], 1);
    assert_eq!(
        mismatch["functions"][0]["witness"],
        json!({"input":{},"old_return":true,"new_return":1})
    );
    repo.check(&["--function", "p.py::large"], 0);
    let blocked = repo.check(&["--function", "p.py::large", "--trusted"], 2);
    assert!(
        blocked["functions"][0]["reason"]
            .as_str()
            .unwrap()
            .contains("16 Boolean inputs")
    );
}

const CASES: [&str; 2] = [
    "00000000000000000000000000000000",
    "00000000000000000000000000000001",
];

#[test]
fn case_check_uses_base_contract_and_sampler_on_both_complete_trees() {
    let repo = Git::new();
    let contract = json!({
        "runner": ["sh","observe.sh"],
        "build": ["sh","-c","cp value built"],
        "sampler": ["sh","sample.sh"],
        "discovery_seeds": CASES,
    });
    repo.write("spec.json", &contract.to_string());
    repo.write(
        "sample.sh",
        "read seed\ncase $seed in *0) echo first;; *) echo second;; esac\n",
    );
    repo.write("observe.sh", "test ! -f visited || exit 3\ntouch visited\nread key\nif test \"$key\" = second; then cat built; else echo first; fi\n");
    repo.write("value", "x");
    repo.commit();

    // The candidate cannot replace the cases or disable the baseline sampler.
    repo.write("spec.json", "{}");
    repo.write("sample.sh", "exit 2\n");
    repo.write("value", "longer");
    repo.commit();
    let denied = repo.check(&["--contract", "spec.json"], 2);
    assert!(denied["reason"].as_str().unwrap().contains("--trusted"));
    let elsewhere = tempdir().unwrap();
    let out = repo
        .command()
        .current_dir(elsewhere.path())
        .args(["--contract", "spec.json", "--trusted", "--repo"])
        .arg(repo.path())
        .arg("--json")
        .output()
        .unwrap();
    let changed = report(out, 1);
    assert_eq!(changed["status"], "changed");
    assert_eq!(changed["scope"], "listed_cases");
    assert_eq!(changed["case_count"], 2);
    assert_eq!(changed["cases_checked"], 2);
    assert_eq!(changed["witness"]["seed"], CASES[1]);
    assert_eq!(changed["witness"]["input"]["preview"], "second\n");
    assert_eq!(changed["witness"]["original"]["preview"], "x");
    assert_eq!(changed["witness"]["candidate"]["preview"], "longer");
    assert!(!repo.path().join("visited").exists());
    assert!(!repo.path().join("built").exists());
}

#[test]
fn a_case_match_is_explicitly_limited_to_the_list() {
    let repo = Git::new();
    let contract = json!({
        "runner":["sh","-c","cat; cat value"],
        "discovery_seeds": CASES,
        "scan_duplicates": ["value"]
    });
    repo.write("spec.json", &contract.to_string());
    repo.write("value", "constant");
    repo.write("unused", "remove me");
    repo.commit();
    fs::remove_file(repo.path().join("unused")).unwrap();
    repo.commit();
    let options = ["--contract", "spec.json", "--trusted"];
    let pass = repo.check(&options, 0);
    assert_eq!(pass["status"], "matched_cases");
    assert_eq!(pass["case_count"], 2);
    assert_eq!(pass["cases_checked"], 2);
    assert!(pass.get("equivalent").is_none());
    let out = repo.command().args(options).output().unwrap();
    assert!(out.status.success());
    assert!(
        String::from_utf8(out.stdout)
            .unwrap()
            .contains("listed cases only")
    );
}

#[test]
fn missing_cases_and_failed_adapters_are_unverified() {
    let repo = Git::new();
    let problems = [
        (
            "empty",
            json!({"discovery_seeds":[]}),
            "nonempty discovery_seeds",
        ),
        ("build", json!({"build":["false"]}), "build failed"),
        ("sampler", json!({"sampler":["false"]}), "sampler failed"),
        ("runner", json!({"runner":["false"]}), "base failed"),
        (
            "timeout",
            json!({"runner":["sleep", "5"],"timeout_seconds":1}),
            "timed out",
        ),
        (
            "oversized",
            json!({"timeout_seconds":u64::MAX}),
            "timeout is too large",
        ),
        (
            "candidate",
            json!({"runner":["sh","-c","test -f required"]}),
            "candidate failed",
        ),
    ];
    for (name, problem, _) in &problems {
        let mut contract = json!({"runner":["cat"],"discovery_seeds":CASES});
        contract
            .as_object_mut()
            .unwrap()
            .extend(problem.as_object().unwrap().clone());
        repo.write(name, &contract.to_string());
    }
    repo.write("required", "baseline");
    repo.commit();
    fs::remove_file(repo.path().join("required")).unwrap();
    repo.commit();
    for (name, _, needle) in problems {
        let blocked = repo.check(&["--contract", name, "--trusted"], 2);
        assert_eq!(blocked["status"], "unverified");
        assert!(
            blocked["reason"].as_str().unwrap().contains(needle),
            "{blocked}"
        );
        assert!(blocked.get("witness").is_none());
    }
}

#[test]
fn the_runner_cannot_silently_skip_a_tracked_path() {
    let repo = Git::new();
    let contract = json!({"runner":["cat"],"discovery_seeds":CASES});
    repo.write("spec.json", &contract.to_string());
    let base = repo.commit();
    symlink("spec.json", repo.path().join("link")).unwrap();
    let linked = repo.commit();
    fs::remove_file(repo.path().join("link")).unwrap();
    repo.write(".rvcs/hidden", "tracked data");
    let hidden = repo.commit();
    for (candidate, reason) in [
        (linked, "unsupported Git entry"),
        (hidden, "reserved Git path"),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_rvcs"))
            .current_dir(repo.path())
            .args([
                "check",
                &base,
                &candidate,
                "--contract",
                "spec.json",
                "--trusted",
                "--json",
            ])
            .output()
            .unwrap();
        let blocked = report(out, 2);
        assert_eq!(blocked["status"], "unverified");
        assert!(
            blocked["reason"].as_str().unwrap().contains(reason),
            "{blocked}"
        );
    }
    assert!(!repo.path().join(".rvcs/store.db").exists());
}

#[test]
fn local_replace_refs_cannot_hide_a_changed_git_blob() {
    let repo = Git::new();
    repo.write("p.py", "def f(a): return a");
    repo.commit();
    repo.write("p.py", "def f(a): return not a");
    repo.commit();
    let original = repo.git(&["rev-parse", "HEAD~1:p.py"]);
    let changed = repo.git(&["rev-parse", "HEAD:p.py"]);
    repo.git(&["replace", &changed, &original]);
    let result = repo.check(&["--function", "p.py::f"], 1);
    assert_eq!(result["functions"][0]["new_blob"], changed);
    assert_eq!(result["status"], "changed");
}

#[test]
fn case_folding_cannot_silently_merge_two_git_directories() {
    let repo = Git::new();
    repo.git(&["config", "core.ignorecase", "false"]);
    let contract = json!({"runner":["ls", "-1"],"discovery_seeds":CASES});
    repo.write("spec.json", &contract.to_string());
    repo.write("dir/one", "contents");
    repo.commit();

    // Add both spellings directly to Git, even on a case-insensitive volume.
    let oid = repo.git(&["rev-parse", "HEAD:dir/one"]);
    repo.git(&[
        "update-index",
        "--add",
        "--cacheinfo",
        &format!("100644,{oid},DIR/two"),
    ]);
    repo.git(&["commit", "-m", "add second directory"]);
    let args = ["--contract", "spec.json", "--trusted"];
    if repo.path().join("DIR").exists() {
        let result = repo.check(&args, 2);
        assert!(
            result["reason"]
                .as_str()
                .unwrap()
                .contains("could not stage")
        );
    } else {
        assert_eq!(repo.check(&args, 1)["status"], "changed");
    }
}
