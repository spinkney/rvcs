use std::fs;
use std::os::fd::{FromRawFd, OwnedFd};
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;

use rusqlite::Connection;
use serde_json::Value;

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_rvcs"))
}

fn project_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

struct Repo {
    _tmp: tempfile::TempDir,
    work: PathBuf,
}

impl Repo {
    fn new() -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let work = tmp.path().to_path_buf();
        let r = Self { _tmp: tmp, work };
        r.cli(&["init"]);
        r
    }

    fn cli(&self, args: &[&str]) -> Vec<u8> {
        let out = Command::new(bin_path())
            .args(args)
            .current_dir(&self.work)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "rvcs {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
        out.stdout
    }

    fn cli_err(&self, args: &[&str]) -> String {
        let out = Command::new(bin_path())
            .args(args)
            .current_dir(&self.work)
            .output()
            .unwrap();
        assert!(!out.status.success(), "expected failure for {:?}", args);
        String::from_utf8_lossy(&out.stderr).into_owned()
    }

    fn write(&self, name: &str, data: &[u8]) -> PathBuf {
        let p = self.work.join(name);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&p, data).unwrap();
        p
    }
}

#[test]
fn evidence_is_bound_to_immutable_revisions() {
    let repo = Repo::new();
    let original = fs::read(project_dir().join("examples/policy.py")).unwrap();
    let newer = fs::read(project_dir().join("examples/policy_v2.py")).unwrap();
    repo.write("policy.py", &original);
    let first = String::from_utf8(repo.cli(&["commit", "-m", "base", "policy.py"]))
        .unwrap()
        .trim()
        .to_string();

    let args = ["analyze", "main", "policy.py::same_bucket", "--json"];
    let report: Value = serde_json::from_slice(&repo.cli(&args)).unwrap();
    repo.write("policy.py", &newer);
    let report_again: Value = serde_json::from_slice(&repo.cli(&args)).unwrap();
    assert_eq!(report_again, report);
    assert_eq!(report["revision"].as_str().unwrap(), first);
    assert_eq!(repo.cli(&["status"]), b"M policy.py\n");

    let second = String::from_utf8(repo.cli(&["commit", "-m", "change policy", "policy.py"]))
        .unwrap()
        .trim()
        .to_string();
    let delta: Value = serde_json::from_slice(&repo.cli(&[
        "diff",
        "main~1",
        "main",
        "--function",
        "policy.py::release",
        "--json",
    ]))
    .unwrap();
    assert_eq!(delta["old_revision"].as_str().unwrap(), first);
    assert_eq!(delta["new_revision"].as_str().unwrap(), second);
    assert_eq!(delta["probability_changed"].as_str().unwrap(), "1/8");
    assert_eq!(repo.cli(&["diff", &first[..12], "main"]), b"M policy.py\n");

    let first_reports = String::from_utf8(repo.cli(&["reports", &first])).unwrap();
    let second_reports = String::from_utf8(repo.cli(&["reports", &second])).unwrap();
    let delta_id = delta["evidence_id"].as_str().unwrap();
    assert!(first_reports.contains(delta_id));
    assert!(second_reports.contains(delta_id));

    let rep_id = report["evidence_id"].as_str().unwrap();
    let fetched: Value = serde_json::from_slice(&repo.cli(&["evidence", &rep_id[..12]])).unwrap();
    assert_eq!(fetched, report);
    assert_eq!(repo.cli(&["show", &first, "policy.py"]), original);
}

#[test]
fn competing_writers_preserve_each_others_files() {
    let repo = Repo::new();
    repo.write("base", b"base");
    repo.cli(&["commit", "-m", "base", "base"]);
    for name in ["left", "right"] {
        repo.write(name, name.as_bytes());
    }
    let work1 = repo.work.clone();
    let work2 = repo.work.clone();
    let run_one = |work: PathBuf, name: &'static str| {
        thread::spawn(move || {
            let out = Command::new(bin_path())
                .args(["commit", "-m", name, name])
                .current_dir(work)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            out.stdout
        })
    };
    let h1 = run_one(work1, "left");
    let h2 = run_one(work2, "right");
    let r1 = h1.join().unwrap();
    let r2 = h2.join().unwrap();
    assert_ne!(r1, r2);
    for name in ["left", "right"] {
        assert_eq!(repo.cli(&["show", "main", name]), name.as_bytes());
    }
    let log = String::from_utf8(repo.cli(&["log"])).unwrap();
    assert_eq!(log.lines().count(), 3);
}

#[test]
fn joint_law_is_pinned_to_committed_inputs() {
    let repo = Repo::new();
    repo.write("source.py", b"def f(a,b): return a == b\n");
    let original = String::from_utf8(repo.cli(&["commit", "-m", "compare", "source.py"]))
        .unwrap()
        .trim()
        .to_string();
    repo.write("source.py", b"def f(a,b): return True\n");
    let wl_path = repo.write(
        "law.json",
        br#"{"inputs":["a","b"],"counts":{"00":3,"11":7}}"#,
    );
    let newer = String::from_utf8(repo.cli(&[
        "commit",
        "-m",
        "constant and law",
        "source.py",
        "law.json",
    ]))
    .unwrap()
    .trim()
    .to_string();
    fs::write(&wl_path, "this is uncommitted").unwrap();

    let report: Value = serde_json::from_slice(&repo.cli(&[
        "diff",
        &original,
        &newer,
        "--function",
        "source.py::f",
        "--workload",
        "law.json",
        "--json",
    ]))
    .unwrap();
    assert_eq!(report["workload_revision"].as_str().unwrap(), newer);
    assert_eq!(report["total_frequency"].as_u64().unwrap(), 10);
    assert_eq!(report["probability_changed"].as_str().unwrap(), "0");
    assert!(!report["equivalent"].as_bool().unwrap());

    let err = repo.cli_err(&[
        "analyze",
        &original,
        "source.py::f",
        "--workload",
        "law.json",
    ]);
    assert!(err.contains("absent"), "{err}");
}

#[test]
fn failed_commit_is_atomic_and_removal_is_explicit() {
    let repo = Repo::new();
    repo.write("first", b"abc");
    repo.cli(&["commit", "-m", "first", "first"]);
    let before = repo.cli(&["log"]);
    repo.write("a_new", b"new");
    repo.cli_err(&[
        "commit",
        "-m",
        "partial",
        "--remove",
        "first",
        "a_new",
        "missing",
    ]);
    assert_eq!(repo.cli(&["log"]), before);
    assert_eq!(repo.cli(&["show", "main", "first"]), b"abc");
    repo.cli_err(&["show", "main", "a_new"]);
    repo.cli(&["commit", "-m", "removed", "--remove", "first"]);
    assert_eq!(repo.cli(&["diff", "main~1", "main"]), b"D first\n");
    assert!(repo.work.join("first").exists());
}

#[test]
fn branch_merge_and_export() {
    let repo = Repo::new();
    let run_path = repo.write("src/run", b"\x00\xffbase\n");
    fs::set_permissions(&run_path, fs::Permissions::from_mode(0o755)).unwrap();
    repo.cli(&["commit", "-m", "base", "src/run"]);
    repo.cli(&["branch", "feature"]);
    repo.write("src/left", b"left");
    repo.cli(&["commit", "-m", "left", "src/left"]);
    repo.write("src/right", b"right");
    let side = String::from_utf8(repo.cli(&[
        "commit",
        "--branch",
        "feature",
        "-m",
        "right",
        "src/right",
    ]))
    .unwrap()
    .trim()
    .to_string();

    let line = String::from_utf8(repo.cli(&["merge", "feature"])).unwrap();
    assert!(line.starts_with("merged "));
    let log = String::from_utf8(repo.cli(&["log"])).unwrap();
    assert!(log.contains(&format!("+{}", &side[..12])));
    let up_to_date = String::from_utf8(repo.cli(&["merge", "feature"])).unwrap();
    assert!(up_to_date.starts_with("up to date "));

    repo.cli(&["export", "main", "restored"]);
    for name in ["run", "left", "right"] {
        assert_eq!(
            fs::read(repo.work.join("restored/src").join(name)).unwrap(),
            fs::read(repo.work.join("src").join(name)).unwrap()
        );
    }
    let mode = fs::metadata(repo.work.join("restored/src/run"))
        .unwrap()
        .permissions()
        .mode();
    assert_ne!(mode & 0o100, 0);
    repo.cli_err(&["export", "main~1", "restored"]);
    assert_eq!(repo.cli(&["show", "feature", "src/right"]), b"right");
    repo.cli_err(&["show", "feature", "src/left"]);
}

#[test]
fn fast_forward_and_conflicting_merge() {
    let repo = Repo::new();
    repo.write("file", b"base");
    repo.cli(&["commit", "-m", "base", "file"]);
    repo.cli(&["branch", "side"]);
    repo.write("file", b"side");
    repo.cli(&["commit", "-m", "side", "--branch", "side", "file"]);
    let ff = String::from_utf8(repo.cli(&["merge", "side"])).unwrap();
    assert!(ff.starts_with("fast-forward "));

    repo.write("file", b"main version");
    repo.cli(&["commit", "-m", "main new", "file"]);
    repo.write("file", b"side version");
    repo.cli(&["commit", "-m", "side new", "--branch", "side", "file"]);
    let before = repo.cli(&["log"]);
    let err = repo.cli_err(&["merge", "side"]);
    assert!(err.contains("both branches changed: file"), "{err}");
    assert_eq!(repo.cli(&["log"]), before);

    repo.write("file", b"reviewed version");
    repo.cli(&["merge", "side", "--resolve", "file"]);
    assert_eq!(repo.cli(&["show", "main", "file"]), b"reviewed version");
}

#[test]
fn rejects_symlinks_and_out_of_tree_paths() {
    let repo = Repo::new();
    repo.write("actual", b"abc");
    symlink(Path::new("actual"), repo.work.join("alias")).unwrap();
    for key in ["alias", "../outside", ".rvcs/store.db"] {
        repo.cli_err(&["commit", "-m", "bad", key]);
    }
    repo.cli(&["commit", "-m", "allowed", "actual"]);
    repo.cli_err(&["export", "main", ".rvcs/nested"]);
}

#[test]
fn merge_resolves_a_file_directory_collision() {
    let repo = Repo::new();
    repo.write("base", b"base");
    repo.cli(&["commit", "-m", "base", "base"]);
    repo.cli(&["branch", "side"]);
    let p = repo.write("entry", b"file");
    repo.cli(&["commit", "-m", "add flat file", "entry"]);
    fs::remove_file(p).unwrap();
    repo.write("entry/sub", b"nested");
    repo.cli(&[
        "commit",
        "-m",
        "add nested file",
        "--branch",
        "side",
        "entry/sub",
    ]);
    let err = repo.cli_err(&["merge", "side"]);
    assert!(err.contains("entry, entry/sub"), "{err}");
    repo.cli(&["merge", "side", "--resolve", "entry", "--resolve", "entry/sub"]);
    repo.cli_err(&["show", "main", "entry"]);
    assert_eq!(repo.cli(&["show", "main", "entry/sub"]), b"nested");
}

#[test]
fn unsupported_function_produces_no_evidence() {
    let repo = Repo::new();
    repo.write("code.py", b"def f(a):\n    print(a)\n    return True\n");
    repo.cli(&["commit", "-m", "effectful", "code.py"]);
    let err = repo.cli_err(&["analyze", "main", "code.py::f"]);
    assert!(err.contains("unsupported statement"), "{err}");
    assert_eq!(repo.cli(&["reports"]), b"");
}

#[test]
fn corrupt_blob_produces_no_evidence() {
    let repo = Repo::new();
    repo.write("code.py", b"def f(a): return a\n");
    repo.cli(&["commit", "-m", "base", "code.py"]);
    let db = Connection::open(repo.work.join(".rvcs/store.db")).unwrap();
    db.execute(
        "UPDATE objects SET data=?1 WHERE kind='blob'",
        [&b"def f(a): return False\n"[..]],
    )
    .unwrap();
    drop(db);
    let err = repo.cli_err(&["analyze", "main", "code.py::f"]);
    assert!(err.contains("corrupt blob"), "{err}");
    assert_eq!(repo.cli(&["reports"]), b"");
}

/// The writing end of a pipe that nobody reads, as a command sees it once `| head` has exited.
fn closed_pipe() -> Stdio {
    let mut ends = [0 as libc::c_int; 2];
    assert_eq!(unsafe { libc::pipe(ends.as_mut_ptr()) }, 0);
    unsafe {
        libc::close(ends[0]);
        Stdio::from(OwnedFd::from_raw_fd(ends[1]))
    }
}

#[test]
fn closed_output_pipe_ends_a_command_quietly() {
    let repo = Repo::new();
    repo.write("file", b"contents\n");
    repo.cli(&["commit", "-m", "base", "file"]);
    let before = repo.cli(&["log"]);

    let commands: [&[&str]; 4] = [
        &["log"],
        &["status"],
        &["show", "main", "file"],
        &["number", "main"],
    ];
    for args in commands {
        let out = Command::new(bin_path())
            .args(args)
            .current_dir(&repo.work)
            .stdout(closed_pipe())
            .stderr(Stdio::piped())
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "rvcs {args:?}: {stderr}");
        assert_eq!(stderr, "", "rvcs {args:?}");
    }
    assert_eq!(repo.cli(&["log"]), before);
}
