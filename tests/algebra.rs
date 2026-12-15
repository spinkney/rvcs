use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use rvcs::diagram::Diagram;
use rvcs::error::RvcsError;
use rvcs::json_util::parse_strict_json;
use rvcs::rational::{Rat, parse_fraction, rat_frac, rat_int};
use rvcs::semantics::{analyze, compare};

fn examples_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples")
}

fn truth_expression(values: &[bool], names: &[&str]) -> String {
    if names.is_empty() {
        return if values[0] { "True" } else { "False" }.to_string();
    }
    let mid = values.len() / 2;
    let low = truth_expression(&values[..mid], &names[1..]);
    let high = truth_expression(&values[mid..], &names[1..]);
    format!("({high} if {} else {low})", names[0])
}

#[test]
fn every_three_input_boolean_function_against_truth_table() {
    let names = ["a", "b", "c"];
    let weights = [rat_frac(1, 3), rat_frac(3, 4), rat_frac(1, 5)];
    let mut points = Vec::new();
    for a in [false, true] {
        for b in [false, true] {
            for c in [false, true] {
                points.push([a, b, c]);
            }
        }
    }
    let one = rat_int(1);
    let masses: Vec<Rat> = points
        .iter()
        .map(|x| {
            x.iter()
                .zip(&weights)
                .map(|(&bit, p)| if bit { p.clone() } else { &one - p })
                .fold(rat_int(1), |acc, v| acc * v)
        })
        .collect();

    let mut prob_map = BTreeMap::new();
    for (n, w) in names.iter().zip(&weights) {
        prob_map.insert((*n).to_string(), w.clone());
    }

    for code in 0u16..256 {
        let table: Vec<bool> = (0..8).map(|i| (code & (1 << i)) != 0).collect();
        let source = format!(
            "def f(a, b, c):\n    return {}",
            truth_expression(&table, &names)
        );
        let report = analyze(source.as_bytes(), "f", &prob_map, None).unwrap();

        let p_yes: Rat = (0..8)
            .filter(|&idx| table[idx])
            .map(|idx| masses[idx].clone())
            .fold(rat_int(0), |a, b| a + b);
        assert_eq!(
            parse_fraction(report["output_true_probability"].as_str().unwrap()).unwrap(),
            p_yes,
            "code={code}"
        );

        let inputs = report["inputs"].as_array().unwrap();
        for (i, row) in inputs.iter().enumerate() {
            let p_joint: Rat = (0..8)
                .filter(|&idx| points[idx][i] && table[idx])
                .map(|idx| masses[idx].clone())
                .fold(rat_int(0), |a, b| a + b);
            assert_eq!(
                row["marginal_independent"].as_bool().unwrap(),
                p_joint == &p_yes * &weights[i]
            );

            let mut pivot = rat_int(0);
            let mut best_error = rat_int(0);
            let mut expected_variance = rat_int(0);

            for o0 in [false, true] {
                for o1 in [false, true] {
                    let other = [o0, o1];
                    let mut pair_indices = [0usize; 2];
                    for (z_idx, z) in [false, true].into_iter().enumerate() {
                        let mut pt = [false; 3];
                        let mut oi = 0;
                        for pos in 0..3 {
                            if pos == i {
                                pt[pos] = z;
                            } else {
                                pt[pos] = other[oi];
                                oi += 1;
                            }
                        }
                        pair_indices[z_idx] = points.iter().position(|p| p == &pt).unwrap();
                    }
                    let total = &masses[pair_indices[0]] + &masses[pair_indices[1]];
                    let mut yes = rat_int(0);
                    for &p_idx in &pair_indices {
                        if table[p_idx] {
                            yes += &masses[p_idx];
                        }
                    }
                    let no = &total - &yes;
                    best_error += if yes <= no { yes.clone() } else { no.clone() };
                    expected_variance += (&yes * &no) / &total;
                    if table[pair_indices[0]] != table[pair_indices[1]] {
                        pivot += total;
                    }
                }
            }

            assert_eq!(
                parse_fraction(row["pivot_probability"].as_str().unwrap()).unwrap(),
                pivot
            );
            assert_eq!(
                parse_fraction(row["best_error_without_input"].as_str().unwrap()).unwrap(),
                best_error
            );
            assert_eq!(
                parse_fraction(row["expected_conditional_variance"].as_str().unwrap()).unwrap(),
                expected_variance
            );
            assert_eq!(
                row["conditionally_independent"].as_bool().unwrap(),
                expected_variance == rat_int(0)
            );
            assert_eq!(
                row["removable_from_body"].as_bool().unwrap(),
                pivot == rat_int(0)
            );

            if let Some(witness) = row["witness"].as_object() {
                let fixed = witness["fixed"].as_object().unwrap();
                let mut pair_vals = [false; 2];
                for (vi, value) in [false, true].into_iter().enumerate() {
                    let mut pt = [false; 3];
                    for (ni, &nm) in names.iter().enumerate() {
                        pt[ni] = if ni == i {
                            value
                        } else {
                            fixed[nm].as_bool().unwrap()
                        };
                    }
                    let idx = points.iter().position(|p| p == &pt).unwrap();
                    pair_vals[vi] = table[idx];
                }
                assert_ne!(pair_vals[0], pair_vals[1]);
                assert_eq!(
                    pair_vals[0],
                    witness["output_when_false"].as_bool().unwrap()
                );
                assert_eq!(pair_vals[1], witness["output_when_true"].as_bool().unwrap());
            }
        }

        if let Some(proposal) = report["rewrite"].as_object() {
            let ret_stmt = proposal["return_statement"].as_str().unwrap();
            let rewritten_fn = format!("def f(a, b, c):\n    {ret_stmt}\n");
            let cmp = compare(
                source.as_bytes(),
                rewritten_fn.as_bytes(),
                "f",
                &BTreeMap::new(),
                None,
            )
            .unwrap();
            assert!(cmp["equivalent"].as_bool().unwrap());
        }
    }
}

#[test]
fn xor_and_disappearing_shared_mask() {
    let source = fs::read(examples_dir().join("policy.py")).unwrap();
    let parity = analyze(&source, "parity", &BTreeMap::new(), None).unwrap();
    for row in parity["inputs"].as_array().unwrap() {
        assert!(row["marginal_independent"].as_bool().unwrap());
        assert!(!row["conditionally_independent"].as_bool().unwrap());
        assert_eq!(row["pivot_probability"].as_str().unwrap(), "1");
        assert_eq!(row["best_error_without_input"].as_str().unwrap(), "1/2");
    }
    let mask = analyze(&source, "same_bucket", &BTreeMap::new(), None).unwrap();
    assert_eq!(
        mask["rewrite"]["return_statement"].as_str().unwrap(),
        "return left == right"
    );
    let rem: Vec<bool> = mask["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["removable_from_body"].as_bool().unwrap())
        .collect();
    assert_eq!(rem, vec![false, false, true]);
    assert!(
        mask["inputs"]
            .as_array()
            .unwrap()
            .iter()
            .all(|r| r["marginal_independent"].as_bool().unwrap())
    );
}

#[test]
fn revision_comparison_and_product_law() {
    let old = fs::read(examples_dir().join("policy.py")).unwrap();
    let new = fs::read(examples_dir().join("policy_v2.py")).unwrap();
    for (weight, expected) in [("1/2", "1/8"), ("1/100", "1/400"), ("0", "0")] {
        let mut probs = BTreeMap::new();
        probs.insert("expedited".to_string(), parse_fraction(weight).unwrap());
        let report = compare(&old, &new, "release", &probs, None).unwrap();
        assert!(!report["equivalent"].as_bool().unwrap());
        assert_eq!(report["probability_changed"].as_str().unwrap(), expected);
        assert_eq!(
            report["witness"],
            serde_json::json!({
                "input": {"approved": true, "signed": false, "expedited": true},
                "old_return": false,
                "new_return": true,
            })
        );
    }
    let equal = compare(&old, &new, "same_bucket", &BTreeMap::new(), None).unwrap();
    assert!(equal["equivalent"].as_bool().unwrap());
    assert_eq!(equal["old_behavior_id"], equal["new_behavior_id"]);
    assert!(equal["witness"].is_null());
}

#[test]
fn zero_mass_does_not_delete_an_essential_input() {
    let mut probs = BTreeMap::new();
    probs.insert("a".to_string(), rat_int(0));
    let report = analyze(b"def f(a, b): return a and b", "f", &probs, None).unwrap();
    let inputs = report["inputs"].as_array().unwrap();
    for row in inputs {
        assert!(row["conditionally_independent"].as_bool().unwrap());
        assert!(!row["removable_from_body"].as_bool().unwrap());
        assert!(!row["witness"].is_null());
    }
    assert_eq!(inputs[1]["pivot_probability"].as_str().unwrap(), "0");
}

#[test]
fn same_output_distribution_different_returns() {
    let old = b"def f(a, b): return a";
    let new = b"def f(a, b): return b";
    assert_eq!(
        analyze(old, "f", &BTreeMap::new(), None).unwrap()["output_true_probability"],
        analyze(new, "f", &BTreeMap::new(), None).unwrap()["output_true_probability"]
    );
    assert_eq!(
        compare(old, new, "f", &BTreeMap::new(), None).unwrap()["probability_changed"],
        "1/2"
    );
}

#[test]
fn correlated_workload_risk() {
    let wl = parse_strict_json(
        br#"{"inputs":["a","b"],"counts":{"00":6,"01":1,"10":2,"11":1}}"#,
        "dup",
    )
    .unwrap();
    let report = analyze(b"def f(a,b): return a ^ b", "f", &BTreeMap::new(), Some(&wl)).unwrap();
    assert_eq!(report["output_true_probability"].as_str().unwrap(), "3/10");
    let row = &report["inputs"].as_array().unwrap()[0];
    assert!(!row["marginal_independent"].as_bool().unwrap());
    assert!(!row["conditionally_independent"].as_bool().unwrap());
    assert_eq!(row["pivot_probability"].as_str().unwrap(), "1");
    assert_eq!(row["best_error_without_input"].as_str().unwrap(), "3/10");
    assert_eq!(
        row["expected_conditional_variance"].as_str().unwrap(),
        "1/5"
    );
}

#[test]
fn all_three_input_functions_and_all_drop_predictors_on_a_joint_law() {
    let names = ["a", "b", "c"];
    let frequencies = [7i64, 1, 0, 3, 0, 2, 4, 0];
    let total: i64 = frequencies.iter().sum();
    let wl_json = serde_json::json!({
        "inputs": ["a", "b", "c"],
        "counts": {
            "000": 7, "001": 1, "010": 0, "011": 3,
            "100": 0, "101": 2, "110": 4, "111": 0
        }
    });
    let wl = parse_strict_json(&serde_json::to_vec(&wl_json).unwrap(), "dup").unwrap();

    let points: Vec<[bool; 3]> = (0..8)
        .map(|i| [(i & 4) != 0, (i & 2) != 0, (i & 1) != 0])
        .collect();
    let groups = [[false, false], [false, true], [true, false], [true, true]];

    for code in 0u16..256 {
        let output: Vec<bool> = (0..8).map(|i| (code & (1 << i)) != 0).collect();
        let func = format!("def f(a,b,c): return {}", truth_expression(&output, &names));
        let report = analyze(func.as_bytes(), "f", &BTreeMap::new(), Some(&wl)).unwrap();
        let rows = report["inputs"].as_array().unwrap();

        for (i, row) in rows.iter().enumerate() {
            let contexts: Vec<[bool; 2]> = points
                .iter()
                .map(|bits| {
                    let mut ctx = [false; 2];
                    let mut k = 0;
                    for pos in 0..3 {
                        if pos != i {
                            ctx[k] = bits[pos];
                            k += 1;
                        }
                    }
                    ctx
                })
                .collect();

            let mut min_err = i64::MAX;
            for guess_mask in 0..16 {
                let mut err = 0;
                for j in 0..8 {
                    let g_idx = groups.iter().position(|g| g == &contexts[j]).unwrap();
                    let pred = (guess_mask & (1 << g_idx)) != 0;
                    if pred != output[j] {
                        err += frequencies[j];
                    }
                }
                min_err = min_err.min(err);
            }
            assert_eq!(
                parse_fraction(row["best_error_without_input"].as_str().unwrap()).unwrap(),
                rat_frac(min_err, total)
            );

            let mut independent = true;
            for ctx in &groups {
                let mut n = 0;
                let mut ny = 0;
                let mut nz = 0;
                let mut nyz = 0;
                for j in 0..8 {
                    if &contexts[j] == ctx {
                        n += frequencies[j];
                        if output[j] {
                            ny += frequencies[j];
                        }
                        if points[j][i] {
                            nz += frequencies[j];
                        }
                        if output[j] && points[j][i] {
                            nyz += frequencies[j];
                        }
                    }
                }
                independent = independent && (n * nyz == ny * nz);
            }
            assert_eq!(
                row["conditionally_independent"].as_bool().unwrap(),
                independent
            );
        }
    }
}

#[test]
fn log_independence_with_off_support_counterexample() {
    let wl_bytes = fs::read(examples_dir().join("paired_calls.json")).unwrap();
    let wl = parse_strict_json(&wl_bytes, "dup").unwrap();
    let source = fs::read(examples_dir().join("policy.py")).unwrap();
    let report = analyze(&source, "same_bucket", &BTreeMap::new(), Some(&wl)).unwrap();
    assert_eq!(report["output_true_probability"].as_str().unwrap(), "1");
    let inputs = report["inputs"].as_array().unwrap();
    for row in inputs {
        assert!(row["conditionally_independent"].as_bool().unwrap());
        assert_eq!(row["best_error_without_input"].as_str().unwrap(), "0");
    }
    let pivots: Vec<&str> = inputs
        .iter()
        .map(|r| r["pivot_probability"].as_str().unwrap())
        .collect();
    assert_eq!(pivots, vec!["1", "1", "0"]);
    let rem: Vec<bool> = inputs
        .iter()
        .map(|r| r["removable_from_body"].as_bool().unwrap())
        .collect();
    assert_eq!(rem, vec![false, false, true]);

    let constant = b"def same_bucket(left,right,mask): return True";
    let delta = compare(&source, constant, "same_bucket", &BTreeMap::new(), Some(&wl)).unwrap();
    assert!(!delta["equivalent"].as_bool().unwrap());
    assert_eq!(delta["probability_changed"].as_str().unwrap(), "0");
    assert!(!delta["witness"].is_null());
}

#[test]
fn invalid_histograms() {
    let bad_workloads = [
        r#"{"inputs":["other"],"counts":{"0":1}}"#,
        r#"{"inputs":["a"],"counts":{}}"#,
        r#"{"inputs":["a"],"counts":{"0":-2}}"#,
        r#"{"inputs":["a"],"counts":{"0":1.2}}"#,
        r#"{"inputs":["a"],"counts":{"00":1}}"#,
        r#"{"inputs":["a"],"counts":{"x":2}}"#,
    ];
    for raw in bad_workloads {
        let wl = parse_strict_json(raw.as_bytes(), "dup").unwrap();
        assert!(analyze(b"def f(a): return a", "f", &BTreeMap::new(), Some(&wl)).is_err());
    }
}

#[test]
fn local_assignment_guard_and_branch_scope() {
    let source = b"def f(a, b, c):\n    opposite = not a\n    if c:\n        combined = (a | b) & (opposite | b)\n        return combined\n    return b\n";
    let report = analyze(source, "f", &BTreeMap::new(), None).unwrap();
    assert_eq!(
        report["rewrite"]["return_statement"].as_str().unwrap(),
        "return b"
    );
}

#[test]
fn zero_arguments_and_constant() {
    let rep = analyze(b"def f(): return True", "f", &BTreeMap::new(), None).unwrap();
    assert_eq!(rep["domain_size"].as_u64().unwrap(), 1);
    let diff = compare(
        b"def f(): return True",
        b"def f(): return False",
        "f",
        &BTreeMap::new(),
        None,
    )
    .unwrap();
    assert_eq!(diff["probability_changed"].as_str().unwrap(), "1");
    assert_eq!(diff["witness"]["input"], serde_json::json!({}));
}

#[test]
fn unsupported_code_and_interface_changes() {
    let sources: [&[u8]; 12] = [
        b"def f(a): print(a); return a",
        b"def f(a): return outer(a)",
        b"def f(a): return 1.5",
        b"def f(a) -> bool: return 1",
        b"def f(a): return 1 if a else 'one'",
        b"def f(a):\n    if a:\n        return True",
        b"def f(a): return a\nf = None",
        b"def f(a): return a\ndef f(b): return b",
        b"def f(a=True): return a",
        b"def f(a): return a\n@decorate\ndef g(): return False",
        b"def f(a): return unrelated",
        b"def f(a): a = not a; return a",
    ];
    for src in sources {
        assert!(
            analyze(src, "f", &BTreeMap::new(), None).is_err(),
            "expected error for {:?}",
            std::str::from_utf8(src)
        );
    }

    let err = compare(
        b"def f(a,b): return a",
        b"def f(b,a): return a",
        "f",
        &BTreeMap::new(),
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("interfaces differ"), "{err}");

    let mut bad_p = BTreeMap::new();
    bad_p.insert("b".to_string(), rat_int(1));
    assert!(
        analyze(b"def f(a): return a", "f", &bad_p, None)
            .unwrap_err()
            .to_string()
            .contains("unknown probability")
    );

    let mut out_of_range = BTreeMap::new();
    out_of_range.insert("a".to_string(), rat_int(2));
    assert!(
        analyze(b"def f(a): return a", "f", &out_of_range, None)
            .unwrap_err()
            .to_string()
            .contains("lie in")
    );
}

#[test]
fn resource_limit_is_an_error() {
    let err = Diagram::new(vec!["a".to_string(), "b".to_string()], 1).unwrap_err();
    assert!(matches!(err, RvcsError::DiagramLimit(_)));
}

#[test]
fn parity_64_inputs_without_enumerating_domain() {
    let names: Vec<String> = (0..64).map(|i| format!("x{i}")).collect();
    let code = format!(
        "def f({}): return {}",
        names.join(", "),
        names.join(" ^ ")
    );
    let report = analyze(code.as_bytes(), "f", &BTreeMap::new(), None).unwrap();
    assert_eq!(report["domain_size"].to_string(), "18446744073709551616");
    let inputs = report["inputs"].as_array().unwrap();
    assert!(inputs.iter().all(|r| r["pivot_probability"] == "1"));
    assert!(inputs.iter().all(|r| r["marginal_independent"] == true));
}

#[test]
fn identifiers_are_compared_in_nfkc_form_as_python_does() {
    let none = BTreeMap::new();

    // U+FB01 and "fi" are one identifier in Python, so this assignment rebinds the parameter
    // and the function returns `a`. Treating them as distinct names would certify `return ﬁ`.
    let rebinding = "def f(a, \u{fb01}):\n    fi = a\n    return \u{fb01}\n";
    let err = analyze(rebinding.as_bytes(), "f", &none, None)
        .unwrap_err()
        .to_string();
    assert!(err.contains("rebinding a parameter"), "{err}");

    // Fullwidth U+FF41 names the parameter `a`.
    let aliased = "def f(a, b):\n    return \u{ff41} ^ b\n";
    let report = analyze(aliased.as_bytes(), "f", &none, None).unwrap();
    for row in report["inputs"].as_array().unwrap() {
        assert_eq!(row["pivot_probability"].as_str().unwrap(), "1");
    }
    let plain = b"def f(a, b):\n    return a ^ b\n";
    let same = compare(aliased.as_bytes(), plain, "f", &none, None).unwrap();
    assert!(same["equivalent"].as_bool().unwrap());

    // Reports, probabilities and the selected function use the normal form.
    let ligature = "def \u{fb01}lter(\u{fb01}, other):\n    kept = \u{fb01}\n    return kept\n";
    let mut weights = BTreeMap::new();
    weights.insert("fi".to_string(), rat_frac(1, 3));
    for name in ["filter", "\u{fb01}lter"] {
        let report = analyze(ligature.as_bytes(), name, &weights, None).unwrap();
        assert_eq!(report["input_order"], serde_json::json!(["fi", "other"]));
        assert_eq!(report["output_true_probability"].as_str().unwrap(), "1/3");
        assert_eq!(
            report["rewrite"]["return_statement"].as_str().unwrap(),
            "return fi"
        );
    }

    let workload = parse_strict_json(
        "{\"inputs\":[\"\u{fb01}\",\"other\"],\"counts\":{\"00\":3,\"10\":1}}".as_bytes(),
        "dup",
    )
    .unwrap();
    let joint = analyze(ligature.as_bytes(), "filter", &none, Some(&workload)).unwrap();
    assert_eq!(joint["output_true_probability"].as_str().unwrap(), "1/4");

    // Names that collide after normalization are duplicates.
    for source in [
        "def f(\u{fb01}, fi): return fi",
        "def f(a): return a\ndef \u{ff46}(a): return a",
    ] {
        assert!(
            analyze(source.as_bytes(), "f", &none, None).is_err(),
            "{source}"
        );
    }
}

#[test]
fn intra_module_helper_calls_and_recursion_rejection() {
    let none = BTreeMap::new();
    let module = br#"
def xor_pair(x: bool, y: bool) -> bool:
    # Local variable `mask` shares its name with the caller's parameter `mask`.
    mask = x ^ y
    return mask

def tier(vip: bool, signed: bool) -> str:
    if vip and signed:
        return "gold"
    if signed:
        return "standard"
    return "guest"

def allow_fast_lane(left: bool, right: bool, mask: bool) -> bool:
    encoded_l = xor_pair(left, y=mask)
    encoded_r = xor_pair(y=mask, x=right)
    same = encoded_l == encoded_r
    return tier(vip=same, signed=True) == "gold"
"#;

    let report = analyze(module, "allow_fast_lane", &none, None).unwrap();
    assert_eq!(report["model"], "rvcs/boolean-return/v1");
    assert_eq!(report["output_true_probability"], "1/2");
    let inputs = report["inputs"].as_array().unwrap();
    assert!(!inputs[0]["removable_from_body"].as_bool().unwrap());
    assert!(!inputs[1]["removable_from_body"].as_bool().unwrap());
    assert!(inputs[2]["removable_from_body"].as_bool().unwrap());
    assert_eq!(
        report["rewrite"]["return_statement"].as_str().unwrap(),
        "return left == right"
    );

    // A rewrite that calls an essential helper directly is also verified.
    let keep_helper = br#"
def decide(flag: bool) -> str:
    return "go" if flag else "stop"

def entry(flag: bool, unused: bool) -> str:
    redundant = unused ^ unused
    if redundant:
        return "never"
    out = decide(flag)
    return out
"#;
    let helper_rep = analyze(keep_helper, "entry", &none, None).unwrap();
    assert_eq!(
        helper_rep["rewrite"]["return_statement"].as_str().unwrap(),
        "return decide(flag)"
    );

    // Direct and mutual recursion are rejected.
    let direct = b"def f(a):\n    return f(not a)\n";
    assert!(
        analyze(direct, "f", &none, None)
            .unwrap_err()
            .to_string()
            .contains("recursive")
    );
    let mutual = b"def g(x):\n    return f(x)\ndef f(a):\n    return g(not a)\n";
    assert!(
        analyze(mutual, "f", &none, None)
            .unwrap_err()
            .to_string()
            .contains("recursive")
    );
}

#[test]
fn categorical_string_and_integer_returns_match_truth_table_bayes_error() {
    let labels = ["deny", "review", "allow"];
    let points: Vec<[bool; 3]> = (0..8)
        .map(|i| [(i & 4) != 0, (i & 2) != 0, (i & 1) != 0])
        .collect();

    // 3-valued policy over 3 inputs:
    // if a and b -> "allow"
    // elif a or c -> "review"
    // else -> "deny"
    let source = br#"
def route(a: bool, b: bool, c: bool) -> str:
    if a and b:
        return "allow"
    if a or c:
        return "review"
    return "deny"
"#;

    let mut weights = BTreeMap::new();
    weights.insert("a".to_string(), rat_frac(1, 3));
    weights.insert("b".to_string(), rat_frac(1, 4));
    weights.insert("c".to_string(), rat_frac(2, 5));

    let report = analyze(source, "route", &weights, None).unwrap();
    assert_eq!(report["model"], "rvcs/categorical-return/v1");
    assert_eq!(report["observation"], "string return");

    let truth: Vec<usize> = points
        .iter()
        .map(|&[a, b, c]| {
            if a && b {
                2
            } else if a || c {
                1
            } else {
                0
            }
        })
        .collect();

    let pw = [rat_frac(1, 3), rat_frac(1, 4), rat_frac(2, 5)];
    let one = rat_int(1);
    let masses: Vec<Rat> = points
        .iter()
        .map(|pt| {
            pt.iter()
                .zip(&pw)
                .map(|(&bit, p)| if bit { p.clone() } else { &one - p })
                .fold(rat_int(1), |acc, v| acc * v)
        })
        .collect();

    for (y_idx, &label) in labels.iter().enumerate() {
        let expected_mass: Rat = (0..8)
            .filter(|&idx| truth[idx] == y_idx)
            .map(|idx| masses[idx].clone())
            .fold(rat_int(0), |acc, m| acc + m);
        assert_eq!(
            parse_fraction(report["output_distribution"][label].as_str().unwrap()).unwrap(),
            expected_mass
        );
    }

    // Check correlated joint workload Bayes error 1 - E_X[max_y P(Y=y|X)] against brute-force
    // search over all 3^4 = 81 2-input categorical predictors.
    let frequencies = [5i64, 3, 2, 1, 4, 0, 6, 2];
    let total: i64 = frequencies.iter().sum();
    let wl_json = serde_json::json!({
        "inputs": ["a", "b", "c"],
        "counts": {
            "000": 5, "001": 3, "010": 2, "011": 1,
            "100": 4, "101": 0, "110": 6, "111": 2
        }
    });
    let wl = parse_strict_json(&serde_json::to_vec(&wl_json).unwrap(), "dup").unwrap();
    let joint_rep = analyze(source, "route", &BTreeMap::new(), Some(&wl)).unwrap();
    let groups = [[false, false], [false, true], [true, false], [true, true]];

    for (i, row) in joint_rep["inputs"].as_array().unwrap().iter().enumerate() {
        let contexts: Vec<[bool; 2]> = points
            .iter()
            .map(|bits| {
                let mut ctx = [false; 2];
                let mut k = 0;
                for pos in 0..3 {
                    if pos != i {
                        ctx[k] = bits[pos];
                        k += 1;
                    }
                }
                ctx
            })
            .collect();

        let mut min_err = i64::MAX;
        for mut pred_code in 0..81usize {
            let mut pred_for_ctx = [0usize; 4];
            for slot in &mut pred_for_ctx {
                *slot = pred_code % 3;
                pred_code /= 3;
            }
            let mut err = 0i64;
            for j in 0..8 {
                let g_idx = groups.iter().position(|g| g == &contexts[j]).unwrap();
                if pred_for_ctx[g_idx] != truth[j] {
                    err += frequencies[j];
                }
            }
            min_err = min_err.min(err);
        }
        assert_eq!(
            parse_fraction(row["best_error_without_input"].as_str().unwrap()).unwrap(),
            rat_frac(min_err, total)
        );
    }

    // Integer codes, negative literals, simplification, and revision comparison.
    let old_int = b"def code(a: bool, b: bool) -> int:\n    t = -1 if a else -1\n    return 200 if b else t\n";
    let int_rep = analyze(old_int, "code", &BTreeMap::new(), None).unwrap();
    assert_eq!(int_rep["observation"], "integer return");
    assert!(int_rep["inputs"][0]["removable_from_body"].as_bool().unwrap());
    assert_eq!(
        int_rep["rewrite"]["return_statement"].as_str().unwrap(),
        "return 200 if b else -1"
    );

    let new_int = b"def code(a: bool, b: bool) -> int:\n    return 200 if (a or b) else -1\n";
    let diff = compare(old_int, new_int, "code", &BTreeMap::new(), None).unwrap();
    assert!(!diff["equivalent"].as_bool().unwrap());
    assert_eq!(diff["probability_changed"], "1/4");
    assert_eq!(diff["witness"]["old_return"], -1);
    assert_eq!(diff["witness"]["new_return"], 200);

    // Changing Boolean True (1) to integer 1 is detected as a distinct observable return.
    let bool_fn = b"def flag(a): return True";
    let int_fn = b"def flag(a): return 1";
    let type_diff = compare(bool_fn, int_fn, "flag", &BTreeMap::new(), None).unwrap();
    assert!(!type_diff["equivalent"].as_bool().unwrap());
    assert_eq!(type_diff["probability_changed"], "1");
}

#[test]
fn helper_calls_respect_function_wide_local_bindings() {
    let baseline = b"def f(x): return x\n";
    let examples = [
        "def ident(x): return x\ndef f(x):\n    y = ident(x)\n    ident = False\n    return y\n",
        "def ident(x): return x\ndef f(x):\n    if x:\n        return ident(x)\n    else:\n        ident = False\n        return ident\n",
        "def fi(x): return x\ndef f(x):\n    if x:\n        return fi(x)\n    ﬁ = False\n    return ﬁ\n",
        "def ident(x): return x\ndef g(x):\n    ident = ident(x)\n    return ident\ndef f(x): return g(x)\n",
    ];
    for source in examples {
        let err = analyze(source.as_bytes(), "f", &BTreeMap::new(), None).unwrap_err();
        assert!(err.to_string().contains("local variable"), "{err}");
        assert!(compare(baseline, source.as_bytes(), "f", &BTreeMap::new(), None).is_err());
    }
    let other_scope =
        b"def ident(x): return x\ndef g(): ident = False; return ident\ndef f(x): return ident(x)";
    let diff = compare(baseline, other_scope, "f", &BTreeMap::new(), None).unwrap();
    assert_eq!(diff["equivalent"], true);
}

#[test]
fn source_encoding_must_match_the_supported_decoder() {
    let plain = "def f(x): return 'café' if x else 'none'\n";
    for header in [
        "# coding: latin-1\n",
        "#!/usr/bin/python3\r\n# -*- coding=cp1252 -*-\r\n",
        "\n  # encoding: latin1\n",
        "\u{feff}# coding: latin-1\n",
        "\u{feff}# coding: utf8\n",
    ] {
        let text = format!("{header}{plain}");
        let err = analyze(text.as_bytes(), "f", &BTreeMap::new(), None).unwrap_err();
        assert!(err.to_string().contains("encoding"), "{err}");
        assert!(
            compare(
                plain.as_bytes(),
                text.as_bytes(),
                "f",
                &BTreeMap::new(),
                None
            )
            .is_err()
        );
    }
    for header in [
        "# coding: UTF-8\n",
        "\u{feff}# coding=utf-8\n",
        "# coding=utf8\n",
        "# comment\n# coding: utf_8\n",
    ] {
        let text = format!("{header}{plain}");
        let diff = compare(
            plain.as_bytes(),
            text.as_bytes(),
            "f",
            &BTreeMap::new(),
            None,
        )
        .unwrap();
        assert_eq!(diff["equivalent"], true);
    }
}

#[test]
fn unicode_surrogate_escapes_must_not_collapse_to_the_replacement_character() {
    let replacement = br"def f(x): return '\ufffd' if x else ''";
    for escaped in [r"\ud800", r"\uDFFF", r"\U0000dBa0", r"\U0000DFFF"] {
        let source = format!("def f(x): return '{escaped}' if x else ''");
        let err = analyze(source.as_bytes(), "f", &BTreeMap::new(), None).unwrap_err();
        assert!(err.to_string().contains("surrogate"), "{err}");
        assert!(compare(replacement, source.as_bytes(), "f", &BTreeMap::new(), None).is_err());
    }
    let raw = br"def f(x): return r'\ud800' if x else ''";
    let escaped_slash = br"def f(x): return '\\ud800' if x else ''";
    let result = compare(raw, escaped_slash, "f", &BTreeMap::new(), None).unwrap();
    assert_eq!(result["equivalent"], true);
    assert!(analyze(replacement, "f", &BTreeMap::new(), None).is_ok());
    assert!(
        analyze(
            br"def f(): return '\U0001F600'",
            "f",
            &BTreeMap::new(),
            None
        )
        .is_ok()
    );
}
