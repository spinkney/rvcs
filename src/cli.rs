use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use clap::{Args, Parser, Subcommand};
use rusqlite::{Connection, params};
use serde_json::{Value, json};

use crate::error::{Result, RvcsError};
use crate::json_util::{StrictJson, parse_strict_json, pretty_ascii, write_python_json_str};
use crate::rational::{Rat, parse_fraction};
use crate::{
    editplan, experiments, filtration, git_bridge, numbering, semantics, store, trace_build,
};

#[derive(Parser, Debug)]
#[command(
    name = "rvcs",
    about = "Version files, number source trees and audit concrete edits."
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Args, Debug, Clone)]
pub struct AnalysisOptions {
    /// exact probability of True under the product law (default 1/2)
    #[arg(long = "prob", value_name = "INPUT=P", conflicts_with = "workload")]
    pub prob: Vec<String>,

    /// use committed joint frequencies (from NEW in a diff)
    #[arg(long = "workload", value_name = "PATH")]
    pub workload: Option<String>,

    /// print the complete evidence record as JSON
    #[arg(long = "json")]
    pub json: bool,
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Check a proposed removal between two Git commits. Exit 0 on a match, 1 on a change,
    /// or 2 when the check cannot establish an answer.
    Check(crate::check::Options),

    /// create a local repository here
    Init,

    /// record named files, inheriting the rest of the branch snapshot
    Commit {
        #[arg(short = 'm', long = "message", required = true)]
        message: String,
        #[arg(long = "branch", default_value = "main")]
        branch: String,
        /// remove a path from the snapshot
        #[arg(long = "remove", value_name = "PATH")]
        remove: Vec<String>,
        files: Vec<String>,
    },

    /// import a Git commit snapshot into an rvcs branch
    ImportGit {
        #[arg(default_value = "HEAD")]
        git_rev: String,
        #[arg(long = "branch", default_value = "main")]
        branch: String,
        #[arg(short = 'm', long = "message")]
        message: Option<String>,
        /// path to the source Git repository (defaults to the current directory)
        #[arg(long = "repo", value_name = "DIR")]
        repo: Option<PathBuf>,
        /// omit symbolic links and submodules instead of failing
        #[arg(long = "skip-unsupported")]
        skip_unsupported: bool,
    },

    /// create a branch at a revision
    Branch {
        name: String,
        #[arg(default_value = "main")]
        revision: String,
    },

    /// merge snapshot entries into a branch
    Merge {
        source: String,
        #[arg(long = "into", default_value = "main", value_name = "BRANCH")]
        into: String,
        /// use the working file for a conflicted path; a missing path records deletion
        #[arg(long = "resolve", value_name = "PATH")]
        resolve: Vec<String>,
        #[arg(short = 'm', long = "message")]
        message: Option<String>,
    },

    /// show first-parent history and merge parent IDs
    Log {
        #[arg(default_value = "main")]
        revision: String,
    },

    /// compare tracked files on disk with a branch
    Status {
        #[arg(long = "branch", default_value = "main")]
        branch: String,
    },

    /// write a committed file to stdout
    Show {
        revision: String,
        path: String,
    },

    /// restore a snapshot into a new directory
    Export {
        #[arg(value_name = "REV_OR_TREE")]
        revision: String,
        directory: PathBuf,
    },

    /// find removable inputs and a shorter equivalent body
    Analyze {
        revision: String,
        #[arg(value_name = "PATH::FUNCTION")]
        target: String,
        #[command(flatten)]
        opts: AnalysisOptions,
    },

    /// compare snapshot paths or the behavior of a function
    Diff {
        old: String,
        new: String,
        #[arg(long = "function", value_name = "PATH::FUNCTION")]
        function: Option<String>,
        #[command(flatten)]
        opts: AnalysisOptions,
    },

    /// display a saved evidence record as JSON
    Evidence {
        id: String,
    },

    /// list evidence IDs attached to a commit
    Reports {
        #[arg(default_value = "main")]
        revision: String,
    },

    /// emit the reversible Gödel numeral of a tree, file or half-open byte span
    Number {
        #[arg(value_name = "REV_OR_TREE")]
        reference: String,
        path: Option<String>,
        #[arg(long = "span", value_name = "START:END")]
        span: Option<String>,
    },

    /// read a Gödel numeral on stdin and decode it into a lossless JSON manifest
    Decode,

    /// register a family of shorter edits and a paired-execution contract
    Plan {
        revision: String,
        #[arg(value_name = "COMMITTED_JSON")]
        contract: String,
        #[arg(long = "json")]
        json: bool,
    },

    /// measure Doob increments on the registered discovery cases
    Profile {
        plan: String,
        /// maximum parallel worker threads
        #[arg(long = "jobs", value_name = "N")]
        jobs: Option<usize>,
        #[arg(long = "json")]
        json: bool,
    },

    /// compute conditional information at numbered sites from a committed trace table
    Filtration {
        revision: String,
        table: String,
        #[arg(long = "json")]
        json: bool,
    },

    /// build a SHA-256-pinned filtration trace table from site anchors or Python execution
    Trace {
        #[command(subcommand)]
        action: TraceCommands,
    },

    /// continue a pre-registered martingale audit on fresh paired inputs
    Audit {
        plan: String,
        #[arg(value_name = "EDIT", allow_hyphen_values = true)]
        index: i64,
        #[arg(long = "to", required = true, value_name = "TOTAL_TRIALS", allow_hyphen_values = true)]
        to: i64,
        /// stop as soon as either acceptance or rejection crosses its threshold
        #[arg(long = "until-decided")]
        until_decided: bool,
        /// maximum parallel worker threads
        #[arg(long = "jobs", value_name = "N")]
        jobs: Option<usize>,
        #[arg(long = "json")]
        json: bool,
    },

    /// inspect one paired case outside the risk-test stream
    Replay {
        plan: String,
        #[arg(value_name = "EDIT", allow_hyphen_values = true)]
        index: i64,
        seed: String,
    },

    /// write the complete candidate file or a unified diff to stdout
    Proposal {
        plan: String,
        #[arg(value_name = "EDIT", allow_hyphen_values = true)]
        index: i64,
        /// print a selected file for a multi-file edit
        #[arg(long = "path")]
        path: Option<String>,
        /// emit a Git-compatible unified diff relative to the baseline tree
        #[arg(long = "patch")]
        patch: bool,
    },
}

#[derive(Subcommand, Debug)]
pub enum TraceCommands {
    /// resolve site anchors against a committed revision and aggregate raw observations
    Compile {
        revision: String,
        #[arg(value_name = "SPEC_JSON")]
        spec: String,
        /// external JSONL or JSON array of observations
        #[arg(long = "observations", value_name = "PATH")]
        observations: Option<PathBuf>,
        /// write the trace table to a file instead of stdout
        #[arg(short = 'o', long = "output", value_name = "PATH")]
        output: Option<PathBuf>,
    },

    /// instrument and run a committed Python function or driver to produce a trace table
    Python {
        revision: String,
        #[arg(value_name = "SPEC_JSON")]
        spec: String,
        /// write the trace table to a file instead of stdout
        #[arg(short = 'o', long = "output", value_name = "PATH")]
        output: Option<PathBuf>,
    },
}

/// `println!` for command output. When the reader stops early (`rvcs log | head`) the pipe
/// closes and `println!` would panic; here that is an error which `main_entry` treats as the
/// ordinary end of output.
macro_rules! outln {
    ($($arg:tt)*) => {
        writeln!(io::stdout(), $($arg)*)?
    };
}

pub(crate) fn parse_target(spec: &str) -> Result<(String, String)> {
    let Some((raw_path, name)) = spec.rsplit_once("::") else {
        return Err(RvcsError::msg("specify a function as PATH::FUNCTION"));
    };
    if raw_path.is_empty() || !semantics::is_python_identifier(name) {
        return Err(RvcsError::msg("specify a function as PATH::FUNCTION"));
    }
    Ok((store::path_key(raw_path)?, semantics::identifier(name)))
}

pub(crate) fn parse_probabilities(items: &[String]) -> Result<BTreeMap<String, Rat>> {
    let mut result = BTreeMap::new();
    for item in items {
        let Some((name, text)) = item.split_once('=') else {
            return Err(RvcsError::msg(format!(
                "expected a unique INPUT=P specification, got {item:?}"
            )));
        };
        let key = semantics::identifier(name);
        if !semantics::is_python_identifier(name) || result.contains_key(&key) {
            return Err(RvcsError::msg(format!(
                "expected a unique INPUT=P specification, got {item:?}"
            )));
        }
        let frac = parse_fraction(text)
            .map_err(|_| RvcsError::msg(format!("invalid probability {text:?}")))?;
        result.insert(key, frac);
    }
    Ok(result)
}

fn read_workload(
    db: &Connection,
    rev: &str,
    path: Option<&str>,
) -> Result<(Option<StrictJson>, serde_json::Map<String, Value>)> {
    let Some(raw_path) = path else {
        return Ok((None, serde_json::Map::new()));
    };
    let key = store::path_key(raw_path)?;
    let (blob, data) = store::read_file(db, rev, &key)?;
    let law = parse_strict_json(&data, "duplicate key in workload JSON")?;
    if law.as_object().is_none() {
        return Err(RvcsError::msg(
            "workload JSON must be an object with inputs and counts",
        ));
    }
    let mut origin = serde_json::Map::new();
    origin.insert("workload_revision".to_string(), json!(rev));
    origin.insert("workload_path".to_string(), json!(key));
    origin.insert("workload_blob".to_string(), json!(blob));
    Ok((Some(law), origin))
}

fn format_witness_map(obj: &serde_json::Map<String, Value>) -> String {
    let mut keys: Vec<&String> = obj.keys().collect();
    keys.sort();
    let mut out = String::from("{");
    for (i, k) in keys.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        write_python_json_str(&mut out, k);
        out.push_str(": ");
        match obj[*k] {
            Value::Bool(true) => out.push_str("true"),
            Value::Bool(false) => out.push_str("false"),
            ref other => out.push_str(&other.to_string()),
        }
    }
    out.push('}');
    out
}

pub(crate) fn py_return_val(v: &Value) -> String {
    match v {
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => {
            let mut out = String::new();
            write_python_json_str(&mut out, s);
            out
        }
        other => other.to_string(),
    }
}

pub fn display_report(report: &Value, oid: &str, as_json: bool) -> Result<()> {
    if as_json {
        let mut merged = serde_json::Map::new();
        merged.insert("evidence_id".to_string(), json!(oid));
        if let Some(obj) = report.as_object() {
            for (k, v) in obj {
                merged.insert(k.clone(), v.clone());
            }
        }
        outln!("{}", pretty_ascii(&Value::Object(merged)));
        return Ok(());
    }

    let op = report["operation"].as_str().unwrap_or("");
    if op == "site-filtration" {
        if let Some(sites) = report["sites"].as_array() {
            for site in sites {
                outln!(
                    "{}    ordered energy {}    energy given all other sites {}    overlap mass {}",
                    site["name"].as_str().unwrap_or(""),
                    site["ordered_increment"].as_str().unwrap_or(""),
                    site["given_other_sites"].as_str().unwrap_or(""),
                    site["mass_with_site_variation_given_others"]
                        .as_str()
                        .unwrap_or(""),
                );
            }
        }
        outln!(
            "Residual variance  {}\nEvidence  {oid}",
            report["unexplained_after_all_sites"].as_str().unwrap_or("")
        );
        return Ok(());
    }

    if op == "edit-plan" || op == "edit-profile" {
        if let Some(edits) = report["edits"].as_array() {
            for edit in edits {
                outln!(
                    "{:>3}  {}   ({} bytes saved)",
                    edit["index"].as_u64().unwrap_or(0),
                    edit["name"].as_str().unwrap_or(""),
                    edit["bytes_saved"].as_i64().unwrap_or(0),
                );
                if let Some(ctc) = edit.get("case_then_code") {
                    outln!(
                        "     code energy given case  {}    paired risk  {}    {}",
                        ctc["code_energy"].as_str().unwrap_or(""),
                        edit["paired_risk"].as_str().unwrap_or(""),
                        edit["status"].as_str().unwrap_or(""),
                    );
                } else if edit.get("status").and_then(|v| v.as_str()) == Some("incomplete") {
                    outln!(
                        "     {} unassessable discovery cases",
                        edit["failed_cases"].as_u64().unwrap_or(0)
                    );
                }
            }
        }
        let label = if op == "edit-plan" { "Plan" } else { "Evidence" };
        outln!("{label}  {oid}");
        return Ok(());
    }

    if op == "edit-audit" {
        outln!(
            "{}   |   {}",
            report["name"].as_str().unwrap_or(""),
            report["decision"].as_str().unwrap_or(""),
        );
        let boundary = match (&report["first_crossing"], report.get("first_rejection")) {
            (Value::Null, Some(rej)) if !rej.is_null() => format!("first rejection {rej}"),
            (Value::Null, _) => "first crossing None".to_string(),
            (other, _) => format!("first crossing {other}"),
        };
        outln!(
            "{} trials, {} observed differences, {} unassessable, {}",
            report["trials"].as_u64().unwrap_or(0),
            report["observed_differences"].as_u64().unwrap_or(0),
            report["unassessable"].as_u64().unwrap_or(0),
            boundary,
        );
        if let Some(seed) = report
            .get("first_difference")
            .and_then(|v| v.get("seed"))
            .and_then(|v| v.as_str())
        {
            outln!("Witness seed  {seed}");
        }
        outln!("Evidence  {oid}");
        return Ok(());
    }

    outln!(
        "{}::{}   |   {} Boolean assignments   |   {}",
        report["path"].as_str().unwrap_or(""),
        report["function"].as_str().unwrap_or(""),
        report["domain_size"],
        report["law"].as_str().unwrap_or(""),
    );
    if op == "analyze" {
        outln!(
            "{:<16} {:>15} {:>13} {:>12} {:>16}   Body use",
            "Input", "Marginal indep.", "Cond. indep.", "Pivot mass", "Best drop error"
        );
        if let Some(rows) = report["inputs"].as_array() {
            for row in rows {
                let label = if row["removable_from_body"].as_bool() == Some(true) {
                    "removable"
                } else {
                    "essential"
                };
                let marginal = if row["marginal_independent"].as_bool() == Some(true) {
                    "yes"
                } else {
                    "no"
                };
                let conditional = if row["conditionally_independent"].as_bool() == Some(true) {
                    "yes"
                } else {
                    "no"
                };
                outln!(
                    "{:<16} {:>15} {:>13} {:>12} {:>16}   {}",
                    row["input"].as_str().unwrap_or(""),
                    marginal,
                    conditional,
                    row["pivot_probability"].as_str().unwrap_or(""),
                    row["best_error_without_input"].as_str().unwrap_or(""),
                    label,
                );
            }
        }
        if let Some(proposal) = report.get("rewrite").and_then(|v| v.as_object()) {
            outln!(
                "Verified body  {}",
                proposal["return_statement"].as_str().unwrap_or("")
            );
            outln!(
                "Executable syntax nodes  {} -> {}",
                proposal["old_nodes"].as_u64().unwrap_or(0),
                proposal["new_nodes"].as_u64().unwrap_or(0),
            );
        } else {
            outln!("Rewrite search found no strictly smaller verified body.");
        }
    } else if report["equivalent"].as_bool() == Some(true) {
        outln!("Equal returns on every Boolean assignment.");
    } else if let Some(example) = report.get("witness").and_then(|v| v.as_object()) {
        outln!(
            "Changed returns on probability mass  {}",
            report["probability_changed"].as_str().unwrap_or("")
        );
        if let Some(inp) = example.get("input").and_then(|v| v.as_object()) {
            outln!("Witness  {}", format_witness_map(inp));
        }
        outln!(
            "Return  {} -> {}",
            py_return_val(&example["old_return"]),
            py_return_val(&example["new_return"]),
        );
    }
    outln!("Evidence  {oid}");
    Ok(())
}

fn read_spec_or_committed(
    db: &Connection,
    revision: &str,
    cwd: &Path,
    spec: &str,
) -> Result<Vec<u8>> {
    if spec == "-" {
        let mut buf = Vec::new();
        io::stdin().read_to_end(&mut buf)?;
        return Ok(buf);
    }
    let disk = if Path::new(spec).is_absolute() {
        PathBuf::from(spec)
    } else {
        cwd.join(spec)
    };
    if disk.is_file() {
        return Ok(fs::read(disk)?);
    }
    let rev = store::resolve(db, revision)?;
    let key = store::path_key(spec)?;
    let (_, data) = store::read_file(db, &rev, &key)?;
    Ok(data)
}

fn emit_trace_table(cwd: &Path, output: Option<PathBuf>, table: &Value) -> Result<()> {
    let rendered = pretty_ascii(table);
    if let Some(out_p) = output {
        let dest = if out_p.is_absolute() {
            out_p
        } else {
            cwd.join(out_p)
        };
        if let Some(parent) = dest.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(dest, format!("{rendered}\n"))?;
    } else {
        outln!("{rendered}");
    }
    Ok(())
}

fn parse_span(span: &str) -> Result<(usize, usize)> {
    let Some((s, e)) = span.split_once(':') else {
        return Err(RvcsError::msg("specify a half-open byte span as START:END"));
    };
    if s.is_empty()
        || e.is_empty()
        || !s.bytes().all(|b| b.is_ascii_digit())
        || !e.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(RvcsError::msg("specify a half-open byte span as START:END"));
    }
    let start: usize = s
        .parse()
        .map_err(|_| RvcsError::msg("specify a half-open byte span as START:END"))?;
    let end: usize = e
        .parse()
        .map_err(|_| RvcsError::msg("specify a half-open byte span as START:END"))?;
    Ok((start, end))
}

fn parse_edit_index(plan: &Value, index: i64) -> Result<usize> {
    let len = plan["edits"].as_array().map(|a| a.len()).unwrap_or(0);
    usize::try_from(index)
        .ok()
        .filter(|&i| (1..=len).contains(&i))
        .ok_or_else(|| RvcsError::msg(format!("candidate index must lie in 1..{len}")))
}

fn run_repo_command(db: &Connection, root: &Path, cwd: &Path, command: Commands) -> Result<()> {
    match command {
        Commands::Init | Commands::Decode | Commands::Check(_) => unreachable!(),
        Commands::Commit {
            message,
            branch,
            remove,
            files,
        } => {
            outln!(
                "{}",
                store::commit_files(db, root, &branch, &message, &files, &remove)?
            );
        }
        Commands::ImportGit {
            git_rev,
            branch,
            message,
            repo,
            skip_unsupported,
        } => {
            let git_dir = match repo {
                Some(p) if p.is_absolute() => p,
                Some(p) => cwd.join(p),
                None => cwd.to_path_buf(),
            };
            outln!(
                "{}",
                git_bridge::import_revision(
                    db,
                    &git_dir,
                    &git_rev,
                    &branch,
                    message.as_deref(),
                    skip_unsupported,
                )?
            );
        }
        Commands::Branch { name, revision } => {
            outln!("{}", store::branch_at(db, &name, &revision)?);
        }
        Commands::Merge {
            source,
            into,
            resolve,
            message,
        } => {
            let (result, revision) =
                store::merge_into(db, root, &into, &source, message.as_deref(), &resolve)?;
            outln!("{result} {revision}");
        }
        Commands::Log { revision } => {
            let mut cur = Some(store::resolve(db, &revision)?);
            while let Some(rev) = cur {
                let raw = store::get(db, &rev, "commit")?;
                let commit: Value = serde_json::from_slice(&raw)
                    .map_err(|_| RvcsError::msg(format!("corrupt commit JSON {rev}")))?;
                let extra = commit
                    .get("merge_parent")
                    .and_then(|v| v.as_str())
                    .map(|mp| format!(" (+{})", &mp[..mp.len().min(12)]))
                    .unwrap_or_default();
                let short = &rev[..rev.len().min(12)];
                let msg = commit["message"].as_str().unwrap_or("");
                outln!("{short}{extra} {msg}");
                cur = commit
                    .get("parent")
                    .and_then(|v| v.as_str())
                    .map(ToOwned::to_owned);
            }
        }
        Commands::Status { branch } => {
            let changes = store::working_changes(db, root, &branch)?;
            if changes.is_empty() {
                outln!("Tracked files match the snapshot.");
            } else {
                for (status, key) in changes {
                    outln!("{status} {key}");
                }
            }
        }
        Commands::Show { revision, path } => {
            let rev = store::resolve(db, &revision)?;
            let key = store::path_key(&path)?;
            let (_, data) = store::read_file(db, &rev, &key)?;
            let mut stdout = io::stdout().lock();
            stdout.write_all(&data)?;
            stdout.flush()?;
        }
        Commands::Export {
            revision,
            directory,
        } => {
            let tree_id = numbering::resolve_tree(db, &revision)?;
            let entries = numbering::entries(db, &tree_id)?;
            let abs_dir = if directory.is_absolute() {
                directory
            } else {
                cwd.join(directory)
            };
            store::export_tree(db, &entries, &abs_dir, root)?;
        }
        Commands::Analyze {
            revision,
            target,
            opts,
        } => {
            let rev = store::resolve(db, &revision)?;
            let (key, name) = parse_target(&target)?;
            let (blob, source) = store::read_file(db, &rev, &key)?;
            let (workload, origin) = read_workload(db, &rev, opts.workload.as_deref())?;
            let probs = parse_probabilities(&opts.prob)?;
            let analysis = semantics::analyze(&source, &name, &probs, workload.as_ref())?;

            let mut report = serde_json::Map::new();
            report.insert("operation".to_string(), json!("analyze"));
            report.insert("revision".to_string(), json!(rev));
            report.insert("blob".to_string(), json!(blob));
            report.insert("path".to_string(), json!(key));
            for (k, v) in origin {
                report.insert(k, v);
            }
            for (k, v) in analysis {
                report.insert(k, v);
            }
            let report_val = Value::Object(report);
            let oid = store::save_report(db, &report_val, std::slice::from_ref(&rev))?;
            display_report(&report_val, &oid, opts.json)?;
        }
        Commands::Diff {
            old,
            new,
            function,
            opts,
        } => {
            let (left, right) = store::with_transaction(db, false, || {
                Ok((store::resolve(db, &old)?, store::resolve(db, &new)?))
            })?;
            let Some(func_spec) = function else {
                if !opts.prob.is_empty() || opts.workload.is_some() {
                    return Err(RvcsError::msg(
                        "workload options apply to a function comparison",
                    ));
                }
                let changes = store::file_changes(
                    &store::snapshot(db, Some(&left))?,
                    &store::snapshot(db, Some(&right))?,
                );
                if opts.json {
                    let arr: Vec<Value> = changes
                        .into_iter()
                        .map(|(status, key)| json!({ "status": status, "path": key }))
                        .collect();
                    outln!("{}", pretty_ascii(&Value::Array(arr)));
                } else {
                    for (status, key) in changes {
                        outln!("{status} {key}");
                    }
                }
                return Ok(());
            };

            let (key, name) = parse_target(&func_spec)?;
            let (old_blob, old_bytes) = store::read_file(db, &left, &key)?;
            let (new_blob, new_bytes) = store::read_file(db, &right, &key)?;
            let (workload, origin) = read_workload(db, &right, opts.workload.as_deref())?;
            let probs = parse_probabilities(&opts.prob)?;
            let cmp = semantics::compare(
                &old_bytes,
                &new_bytes,
                &name,
                &probs,
                workload.as_ref(),
            )?;

            let mut report = serde_json::Map::new();
            report.insert("operation".to_string(), json!("diff"));
            report.insert("old_revision".to_string(), json!(left));
            report.insert("new_revision".to_string(), json!(right));
            report.insert("path".to_string(), json!(key));
            for (k, v) in origin {
                report.insert(k, v);
            }
            report.insert("old_blob".to_string(), json!(old_blob));
            report.insert("new_blob".to_string(), json!(new_blob));
            for (k, v) in cmp {
                report.insert(k, v);
            }
            let report_val = Value::Object(report);
            let oid = store::save_report(db, &report_val, &[left, right])?;
            display_report(&report_val, &oid, opts.json)?;
        }
        Commands::Reports { revision } => {
            let rev = store::resolve(db, &revision)?;
            let mut stmt =
                db.prepare("SELECT report FROM evidence_at WHERE revision=?1 ORDER BY report")?;
            let rows = stmt.query_map(params![rev], |r| r.get::<_, String>(0))?;
            for row in rows {
                outln!("{}", row?);
            }
        }
        Commands::Evidence { id } => {
            let oid = store::match_id(db, &id, "evidence")?;
            let raw = store::get(db, &oid, "evidence")?;
            let report: Value = serde_json::from_slice(&raw)
                .map_err(|_| RvcsError::msg(format!("corrupt evidence JSON {oid}")))?;
            display_report(&report, &oid, true)?;
        }
        Commands::Filtration {
            revision,
            table,
            json,
        } => {
            let (eid, report) = filtration::from_revision(db, &revision, &table)?;
            display_report(&report, &eid, json)?;
        }
        Commands::Trace { action } => match action {
            TraceCommands::Compile {
                revision,
                spec,
                observations,
                output,
            } => {
                let spec_bytes = read_spec_or_committed(db, &revision, cwd, &spec)?;
                let obs_bytes = match observations {
                    Some(p) => {
                        let resolved = if p.is_absolute() { p } else { cwd.join(p) };
                        Some(fs::read(resolved)?)
                    }
                    None => None,
                };
                let table =
                    trace_build::compile_trace(db, &revision, &spec_bytes, obs_bytes.as_deref())?;
                emit_trace_table(cwd, output, &table)?;
            }
            TraceCommands::Python {
                revision,
                spec,
                output,
            } => {
                let spec_bytes = read_spec_or_committed(db, &revision, cwd, &spec)?;
                let table = trace_build::trace_python(db, &revision, &spec_bytes, cwd)?;
                emit_trace_table(cwd, output, &table)?;
            }
        },
        Commands::Number {
            reference,
            path,
            span,
        } => {
            let (start, end) = match span {
                Some(ref s) => {
                    let (a, b) = parse_span(s)?;
                    (Some(a), Some(b))
                }
                None => (None, None),
            };
            let tree_id = numbering::resolve_tree(db, &reference)?;
            let stdout = io::stdout();
            numbering::write_numeral(db, &tree_id, path.as_deref(), start, end, stdout.lock())?;
        }
        Commands::Plan {
            revision,
            contract,
            json,
        } => {
            let (oid, plan) = editplan::register(db, &revision, &contract)?;
            display_report(&plan, &oid, json)?;
        }
        Commands::Profile {
            plan: plan_ref,
            jobs,
            json,
        } => {
            let (oid, plan) = editplan::load(db, &plan_ref)?;
            let worker_count = jobs.unwrap_or_else(experiments::default_jobs);
            let (eid, report) = experiments::profile_with_jobs(db, &oid, &plan, worker_count)?;
            display_report(&report, &eid, json)?;
        }
        Commands::Audit {
            plan: plan_ref,
            index,
            to,
            until_decided,
            jobs,
            json,
        } => {
            let (oid, plan) = editplan::load(db, &plan_ref)?;
            let opts = experiments::AuditOptions {
                until_decided,
                jobs: jobs.unwrap_or_else(experiments::default_jobs),
            };
            let (eid, report) =
                experiments::audit_with_options(db, root, &oid, &plan, index, to, opts)?;
            display_report(&report, &eid, json)?;
        }
        Commands::Proposal {
            plan: plan_ref,
            index,
            path,
            patch,
        } => {
            let (_, plan) = editplan::load(db, &plan_ref)?;
            let idx = parse_edit_index(&plan, index)?;
            let edit = experiments::selected(&plan, idx)?;
            let base_tree = plan["base_tree"].as_str().unwrap_or("");
            let cand_tree = edit["candidate_tree"].as_str().unwrap_or("");
            if patch {
                let diff_text =
                    git_bridge::unified_patch(db, base_tree, cand_tree, path.as_deref())?;
                let mut stdout = io::stdout().lock();
                stdout.write_all(diff_text.as_bytes())?;
                stdout.flush()?;
                return Ok(());
            }
            let tree = numbering::entries(db, cand_tree)?;
            let chosen_path = path
                .as_deref()
                .or_else(|| edit.get("path").and_then(|v| v.as_str()));
            if let Some(raw_p) = chosen_path {
                let key = store::path_key(raw_p)?;
                let entry = tree.get(&key).ok_or_else(|| {
                    RvcsError::msg(format!("path is absent from candidate tree: {key}"))
                })?;
                let bytes = store::get(db, &entry.blob, "blob")?;
                let mut stdout = io::stdout().lock();
                stdout.write_all(&bytes)?;
                stdout.flush()?;
            } else {
                let out = json!({
                    "candidate_tree": edit["candidate_tree"],
                    "changes": edit["changes"],
                });
                outln!("{}", pretty_ascii(&out));
            }
        }
        Commands::Replay {
            plan: plan_ref,
            index,
            seed,
        } => {
            let (oid, plan) = editplan::load(db, &plan_ref)?;
            if !store::is_hex_range(&seed, 32, 32) {
                return Err(RvcsError::msg(
                    "seed must have 32 lowercase hexadecimal digits",
                ));
            }
            let idx = parse_edit_index(&plan, index)?;
            let edit = experiments::selected(&plan, idx)?;
            let tmp = tempfile::tempdir()?;
            let harness = experiments::Harness::new_for_arm(db, &plan, tmp.path(), &edit)?;
            let (old, new) = harness.pair(&edit, &seed)?;
            let (status, _) = experiments::verdict(&seed, &old, &new);
            let out = json!({
                "plan": oid,
                "edit": index,
                "seed": seed,
                "status": status,
                "original": experiments::describe(&old),
                "candidate": experiments::describe(&new),
            });
            outln!("{}", pretty_ascii(&out));
        }
    }
    Ok(())
}

pub fn execute<I, T>(argv: I) -> Result<()>
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    let cli = Cli::parse_from(argv);
    match cli.command {
        Commands::Check(opts) => crate::check::run(&opts),
        Commands::Decode => {
            let mut input = String::new();
            io::stdin().read_to_string(&mut input)?;
            let decoded = numbering::decode(input.trim())?;
            outln!("{}", pretty_ascii(&decoded));
            Ok(())
        }
        Commands::Init => {
            let cwd = std::env::current_dir()?;
            store::initialize(&cwd)?;
            outln!("Initialized local rvcs repository.");
            Ok(())
        }
        other => {
            let cwd = std::env::current_dir()?;
            let root = store::locate(&cwd)?;
            let db = store::open_repo(&root)?;
            run_repo_command(&db, &root, &cwd, other)
        }
    }
}

pub fn main_entry() -> i32 {
    match execute(std::env::args_os()) {
        Ok(()) => 0,
        Err(RvcsError::Changed) => 1,
        Err(RvcsError::Unverified) => 2,
        // Only standard output is written through a pipe that the other side may close.
        Err(RvcsError::Io(err)) if err.kind() == io::ErrorKind::BrokenPipe => 0,
        Err(err) => {
            eprintln!("rvcs: {err}");
            1
        }
    }
}
