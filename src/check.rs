//! A read-only Git comparison. A match on listed cases has a different scope
//! from equality over a complete Boolean domain.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use clap::Args;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::cli::{parse_probabilities, parse_target, py_return_val};
use crate::error::{Result, RvcsError};
use crate::experiments::{Harness, describe};
use crate::json_util::{StrictJson, parse_strict_json, pretty_ascii};
use crate::rational::Rat;
use crate::{editplan, git_bridge, numbering, semantics, store};

#[derive(Args, Debug)]
pub struct Options {
    /// Original Git revision
    base: String,
    /// Git revision containing the proposed removal
    candidate: String,
    /// Compare typed returns on every Boolean assignment. Requires python3 for
    /// compilation. Repeat for more functions.
    #[arg(long, value_name = "PATH::NAME", required_unless_present = "contract")]
    function: Vec<String>,
    /// Compare stdout on the discovery seeds in BASE's contract. Requires --trusted.
    #[arg(long, value_name = "PATH", conflicts_with_all = ["function", "prob", "workload"])]
    contract: Option<String>,
    /// Allow local execution of both revisions. With --function, also check every
    /// assignment in CPython (up to 16 inputs). Use only with trusted code.
    #[arg(long)]
    trusted: bool,
    /// Weight changed inputs using this probability. All assignments still count for equality.
    #[arg(long, value_name = "INPUT=P", conflicts_with = "workload")]
    prob: Vec<String>,
    /// Weight changes using a histogram committed in BASE
    #[arg(long, value_name = "PATH")]
    workload: Option<String>,
    /// Source Git repository
    #[arg(long, value_name = "DIR", default_value = ".")]
    repo: PathBuf,
    /// Print the decision, scope and evidence as JSON
    #[arg(long)]
    json: bool,
}

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
enum Status {
    Equivalent,
    MatchedCases,
    Changed,
    Unverified,
}

pub(crate) fn run(opts: &Options) -> Result<()> {
    let mut report = json!({
        "model": "rvcs/git-check/v1",
        "base_ref": opts.base,
        "candidate_ref": opts.candidate,
        "scope": if opts.contract.is_some() { "listed_cases" } else { "boolean_domain" },
    });
    let status = match compare(opts, &mut report) {
        Ok(status) => status,
        Err(err) => {
            report["reason"] = json!(err.to_string());
            Status::Unverified
        }
    };
    report["status"] = json!(status);
    let output = if opts.json {
        pretty_ascii(&report)
    } else {
        display(&report, status)
    };
    // The ordinary CLI treats a broken pipe as success. A failed check must
    // retain its exit status even if the reader exits early.
    if let Err(err) = writeln!(io::stdout().lock(), "{output}")
        && err.kind() != io::ErrorKind::BrokenPipe
    {
        eprintln!("rvcs: could not write check report: {err}");
        return Err(RvcsError::Unverified);
    }
    match status {
        Status::Equivalent | Status::MatchedCases => Ok(()),
        Status::Changed => Err(RvcsError::Changed),
        Status::Unverified => Err(RvcsError::Unverified),
    }
}

fn compare(opts: &Options, report: &mut Value) -> Result<Status> {
    if opts.contract.is_some() && !opts.trusted {
        return Err(RvcsError::msg(
            "--contract executes both revisions locally. Pass --trusted only for trusted code.",
        ));
    }
    let repo = &opts.repo;
    let base = git_bridge::resolve_commit(repo, &opts.base)?;
    report["base_commit"] = json!(base);
    let candidate = git_bridge::resolve_commit(repo, &opts.candidate)?;
    report["candidate_commit"] = json!(candidate);
    let base = git_bridge::resolve_tree(repo, &base)?;
    let candidate = git_bridge::resolve_tree(repo, &candidate)?;
    report["base_tree"] = json!(base);
    report["candidate_tree"] = json!(candidate);

    if let Some(path) = &opts.contract {
        return check_cases(repo, &base, &candidate, &store::path_key(path)?, report);
    }

    let probabilities = parse_probabilities(&opts.prob)?;
    let workload = if let Some(raw_path) = &opts.workload {
        let path = store::path_key(raw_path)?;
        let (blob, bytes) = git_bridge::read_blob(repo, &base, &path)?;
        report["workload_path"] = json!(path);
        report["workload_blob"] = json!(blob);
        Some(parse_strict_json(&bytes, "duplicate key in workload JSON")?)
    } else {
        None
    };

    let mut functions = Vec::new();
    for target in &opts.function {
        let row = check_function(
            opts,
            &base,
            &candidate,
            target,
            &probabilities,
            workload.as_ref(),
        )
        .unwrap_or_else(|err| json!({"target": target, "reason": err.to_string()}));
        functions.push(row);
    }
    // One verified counterexample settles the question even if another
    // function is unsupported. Approval requires every comparison to succeed.
    let status = if functions.iter().any(|row| row["equivalent"] == false) {
        Status::Changed
    } else if !functions.is_empty() && functions.iter().all(|row| row["equivalent"] == true) {
        Status::Equivalent
    } else {
        Status::Unverified
    };
    report["functions"] = Value::Array(functions);
    Ok(status)
}

fn check_function(
    opts: &Options,
    base: &str,
    candidate: &str,
    target: &str,
    probabilities: &BTreeMap<String, Rat>,
    workload: Option<&StrictJson>,
) -> Result<Value> {
    let (path, name) = parse_target(target)?;
    let (old_id, old) = git_bridge::read_blob(&opts.repo, base, &path)?;
    let (new_id, new) = git_bridge::read_blob(&opts.repo, candidate, &path)?;
    let semantics::Comparison {
        report: mut row,
        tables,
    } = semantics::compare_with_tables(&old, &new, &name, probabilities, workload, opts.trusted)?;
    let [before, after] = tables
        .as_ref()
        .map_or([None, None], |[a, b]| [Some(a), Some(b)]);
    let original = check_python("base", &old, &name, before)?;
    if check_python("candidate", &new, &name, after)? != original {
        return Err(RvcsError::msg(
            "CPython version or coverage changed during the check",
        ));
    }
    row.insert("cpython".into(), json!(original.version));
    row.insert(
        "executed_assignments_per_revision".into(),
        json!(original.checked),
    );
    row.insert("target".into(), json!(target));
    row.insert("old_blob".into(), json!(old_id));
    row.insert("new_blob".into(), json!(new_id));
    Ok(Value::Object(row))
}

// CPython rejects some programs that have a valid RustPython AST, including
// assignments to __debug__ and break statements outside loops.
const COMPILE_PYTHON: &str = r#"
import json, sys
if sys.implementation.name != 'cpython':
    sys.exit('expected CPython')
try:
    with open('policy.py', 'rb') as source:
        code = compile(source.read(), 'policy.py', 'exec')
except SyntaxError as exc:
    sys.exit(f'{type(exc).__name__}: {exc}')
checked = 0
"#;

// Only include this part of the script with --trusted.
const EXECUTE_PYTHON: &str = r#"
import inspect, itertools
expected = json.load(sys.stdin.buffer)
env = {'__name__': 'policy'}
exec(code, env)
f = env[sys.argv[1]]
params = list(inspect.signature(f).parameters.values())
if [p.name for p in params] != expected['inputs'] or any(
    p.kind != p.POSITIONAL_OR_KEYWORD or p.default is not p.empty for p in params
):
    sys.exit('CPython signature differs from the symbolic interface')
for i, bits in enumerate(itertools.product((False, True), repeat=len(params))):
    want = expected['outcomes'][expected['indices'][i]]
    try:
        got = f(*bits)
    except Exception as exc:
        sys.exit(f'{bits} raised {type(exc).__name__}: {exc}')
    if type(got) is not type(want) or got != want:
        sys.exit(f'{bits} returned {got!r}, symbolic result was {want!r}')
    checked += 1
"#;

#[derive(Deserialize, PartialEq)]
struct Confirmation {
    version: String,
    checked: usize,
}

fn check_python(
    side: &str,
    source: &[u8],
    name: &str,
    table: Option<&semantics::TruthTable>,
) -> Result<Confirmation> {
    let python = editplan::which_executable("python3")
        .ok_or_else(|| RvcsError::msg("--function requires python3 to compile both revisions"))?;
    let tmp = tempfile::tempdir()?;
    std::fs::write(tmp.path().join("policy.py"), source)?;
    let mut script = String::from(COMPILE_PYTHON);
    let mut input = Vec::new();
    let mut count = 0;
    if let Some(table) = table {
        script.push_str(EXECUTE_PYTHON);
        input = serde_json::to_vec(table).map_err(|err| {
            RvcsError::msg(format!("could not encode symbolic truth table: {err}"))
        })?;
        count = table.indices.len();
    }
    script.push_str("print(json.dumps(dict(version=sys.version.split()[0], checked=checked)))");
    let args = ["-I", "-B", "-S", "-c", &script, name].map(String::from);
    let output = Harness::run_process(
        &std::path::absolute(python)?,
        &args,
        tmp.path(),
        &input,
        Duration::from_secs(30),
    )?;
    if let Some(err) = output.error {
        return Err(RvcsError::msg(format!(
            "{side} CPython check failed: {err}"
        )));
    }
    serde_json::from_slice::<Confirmation>(&output.data)
        .ok()
        .filter(|c| !c.version.is_empty() && count == c.checked)
        .ok_or_else(|| {
            RvcsError::msg(format!(
                "{side} CPython check did not confirm the requested coverage"
            ))
        })
}

fn check_cases(
    repo: &Path,
    base: &str,
    candidate: &str,
    path: &str,
    report: &mut Value,
) -> Result<Status> {
    let (blob, data) = git_bridge::read_blob(repo, base, path)?;
    report["contract_path"] = json!(path);
    report["contract_blob"] = json!(blob);
    let config = parse_strict_json(&data, "duplicate key in contract")?;
    let config = config
        .as_object()
        .ok_or_else(|| RvcsError::msg("expected a contract object"))?;

    let tmp = tempfile::tempdir()?;
    store::initialize(tmp.path())?;
    let db = store::open_repo(tmp.path())?;
    let original = git_bridge::store_checked_tree(&db, repo, base)?;
    let mut plan = editplan::execution_contract(&numbering::entries(&db, &original)?, config)?;
    plan["base_tree"] = json!(original);
    let seeds = plan["discovery_seeds"]
        .as_array()
        .filter(|seeds| !seeds.is_empty())
        .ok_or_else(|| RvcsError::msg("the base contract needs nonempty discovery_seeds"))?;
    report["case_count"] = json!(seeds.len());
    report["cases_checked"] = json!(0);
    report["observer"] = json!("exact stdout bytes on successful execution");
    report["external_tools"] = plan["external_tools"].clone();
    let proposed = git_bridge::store_checked_tree(&db, repo, candidate)?;
    let harness =
        Harness::build_for_trees(&db, &plan, tmp.path(), std::slice::from_ref(&proposed))?;
    for (i, value) in seeds.iter().enumerate() {
        let seed = value
            .as_str()
            .ok_or_else(|| RvcsError::msg("invalid discovery seed"))?;
        let case = harness.input(seed)?;
        if let Some(err) = case.error {
            return Err(RvcsError::msg(format!("sampler failed on {seed}: {err}")));
        }
        let old = harness.output(&original, &case)?;
        if let Some(err) = old.error {
            return Err(RvcsError::msg(format!("base failed on {seed}: {err}")));
        }
        let new = harness.output(&proposed, &case)?;
        if let Some(err) = new.error {
            return Err(RvcsError::msg(format!("candidate failed on {seed}: {err}")));
        }
        report["cases_checked"] = json!(i + 1);
        if old.data != new.data {
            report["witness"] = json!({
                "seed": seed, "input": describe(&case),
                "original": describe(&old), "candidate": describe(&new),
            });
            return Ok(Status::Changed);
        }
    }
    Ok(Status::MatchedCases)
}

fn display(report: &Value, status: Status) -> String {
    let mut out = match status {
        Status::Equivalent => "YES  Equal typed returns on every Boolean assignment.",
        Status::MatchedCases => "MATCH  Equal stdout on the listed cases only.",
        Status::Changed => "NO  The selected behavior changed.",
        Status::Unverified => "UNVERIFIED  Could not establish unchanged behavior.",
    }
    .to_owned();
    if let (Some(a), Some(b)) = (
        report["base_commit"].as_str(),
        report["candidate_commit"].as_str(),
    ) {
        let _ = write!(out, "\nGit  {} -> {}", &a[..12], &b[..12]);
        if report["base_tree"].is_string() && report["base_tree"] == report["candidate_tree"] {
            out.push_str("\nBoth commits have the same tree. Uncommitted edits are excluded.");
        }
    }
    if let Some(path) = report["contract_path"].as_str() {
        let _ = write!(out, "\nBase contract  {path}");
    }
    if let Some(rows) = report["functions"].as_array() {
        for row in rows {
            let _ = write!(out, "\n{}  ", row["target"].as_str().unwrap_or_default());
            if let Some(reason) = row["reason"].as_str() {
                let _ = write!(out, "unverified  {reason}");
                continue;
            }
            let _ = write!(out, "{} assignments", row["domain_size"]);
            if row["executed_assignments_per_revision"] == 0 {
                out.push_str("  symbolic");
            } else if let Some(version) = row["cpython"].as_str() {
                let _ = write!(out, "  symbolic + CPython {version}");
            }
            if row["equivalent"] == true {
                out.push_str("  equal");
            } else {
                let w = &row["witness"];
                let _ = write!(
                    out,
                    "  changed mass {}\n  Input {}  Return {} -> {}",
                    row["probability_changed"].as_str().unwrap_or_default(),
                    w["input"],
                    py_return_val(&w["old_return"]),
                    py_return_val(&w["new_return"])
                );
            }
        }
    }
    if let Some(n) = report["case_count"].as_u64() {
        let _ = write!(
            out,
            "\n{} of {n} listed cases checked",
            report["cases_checked"]
        );
    }
    if let Some(seed) = report["witness"]["seed"].as_str() {
        let w = &report["witness"];
        let _ = write!(out, "\nSeed {seed}");
        for (label, obs) in [
            ("Input", &w["input"]),
            ("Base", &w["original"]),
            ("Candidate", &w["candidate"]),
        ] {
            let _ = write!(
                out,
                "\n  {label} {} ({} bytes)",
                obs["preview"], obs["bytes"]
            );
            if let Some(digest) = obs["sha256"].as_str() {
                let _ = write!(out, "  SHA-256 {digest}");
            }
        }
    }
    if let Some(reason) = report["reason"].as_str() {
        let _ = write!(out, "\n{reason}");
    }
    out
}
