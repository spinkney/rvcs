use num_bigint::BigUint;
use rvcs::filtration::{site_profile, symbol};
use rvcs::json_util::parse_strict_json;
use rvcs::martingales::{Mixture, RiskTest, doob_profile};
use rvcs::numbering::{decode, inverse_hex, length_code, natural_hex};
use rvcs::rational::{Rat, parse_fraction, rat_frac, rat_int};

#[test]
fn injective_numerals_and_closed_form() {
    let alphabet = [0u8, 1, 127, 255];
    let mut seen = std::collections::HashSet::new();
    for n in 0..4usize {
        let total = 4usize.pow(n as u32);
        for mut idx in 0..total {
            let mut data = Vec::with_capacity(n);
            for _ in 0..n {
                data.push(alphabet[idx % 4]);
                idx /= 4;
            }
            let number = natural_hex(&data);
            assert!(seen.insert(number.clone()));
            assert_eq!(inverse_hex(&number).unwrap(), data);
            let parsed = BigUint::parse_bytes(number[2..].as_bytes(), 16).unwrap();
            let expected =
                BigUint::from(256u32).pow(n as u32) + BigUint::from_bytes_be(&data);
            assert_eq!(parsed, expected);
        }
    }

    let mut data = Vec::with_capacity(256 * 50);
    for _ in 0..50 {
        for b in 0..=255u8 {
            data.push(b);
        }
    }
    let mut payload = vec![b'F'];
    payload.extend_from_slice(&data);
    let dec = decode(&natural_hex(&payload)).unwrap();
    assert_eq!(hex::decode(dec["data_hex"].as_str().unwrap()).unwrap(), data);
    assert!(inverse_hex("0x1000").is_err());
}

#[test]
fn tree_codec_is_unambiguous() {
    let data = vec![0u8; 400];
    let mut tree = b"T\x02\x01a\x01".to_vec();
    tree.extend_from_slice(&length_code(data.len()));
    tree.extend_from_slice(&data);
    tree.extend_from_slice(b"\x02bb\x00\x00");

    let decoded = decode(&natural_hex(&tree)).unwrap();
    assert_eq!(
        decoded["files"],
        serde_json::json!([
            {"path_hex": "61", "executable": true, "data_hex": hex::encode(&data)},
            {"path_hex": "6262", "executable": false, "data_hex": ""}
        ])
    );

    let mut truncated = tree.clone();
    truncated.pop();
    let mut trailing = tree.clone();
    trailing.push(b'x');
    for invalid in [
        truncated,
        trailing,
        b"T\x80\x00".to_vec(),
        b"T\x01\x01a\x02\x00".to_vec(),
    ] {
        assert!(decode(&natural_hex(&invalid)).is_err());
    }
}

#[test]
fn all_paired_truth_tables_match_independent_projection_calculation() {
    for mask in 0..256u16 {
        let values: Vec<Vec<u8>> = (0..8)
            .map(|i| {
                if (mask & (1 << i)) != 0 {
                    b"b".to_vec()
                } else {
                    b"a".to_vec()
                }
            })
            .collect();
        let pairs: Vec<(Vec<u8>, Vec<u8>)> = (0..4)
            .map(|i| (values[2 * i].clone(), values[2 * i + 1].clone()))
            .collect();
        let report = doob_profile(&pairs).unwrap();
        let count_a = values.iter().filter(|v| v.as_slice() == b"a").count() as i64;
        let global_mean = rat_frac(count_a, 8);

        let mut energy_case = rat_int(0);
        let mut energy_arm_after_case = rat_int(0);
        for (a, b) in &pairs {
            let local_mean =
                rat_frac(i64::from(a == b"a") + i64::from(b == b"a"), 2);
            let diff_case = &local_mean - &global_mean;
            energy_case += rat_int(2) * (&diff_case * &diff_case) / rat_int(4);
            for value in [a, b] {
                let ind = rat_int(i64::from(value == b"a"));
                let diff_arm = ind - &local_mean;
                energy_arm_after_case += rat_int(2) * (&diff_arm * &diff_arm) / rat_int(8);
            }
        }
        let split = &report["case_then_code"];
        assert_eq!(
            parse_fraction(split["case_energy"].as_str().unwrap()).unwrap(),
            energy_case
        );
        assert_eq!(
            parse_fraction(split["code_energy"].as_str().unwrap()).unwrap(),
            energy_arm_after_case
        );
        assert_eq!(
            parse_fraction(report["paired_risk"].as_str().unwrap()).unwrap(),
            rat_int(2) * &energy_arm_after_case
        );
        assert_eq!(
            parse_fraction(report["total_variance"].as_str().unwrap()).unwrap(),
            energy_case + energy_arm_after_case
        );
    }
}

#[test]
fn conditional_law_and_overlap_with_multiple_sites() {
    let xor_raw = parse_strict_json(
        br#"[
            {"context":"s","values":[0,0],"outcome":0},
            {"context":"s","values":[0,1],"outcome":1},
            {"context":"s","values":[1,0],"outcome":1},
            {"context":"s","values":[1,1],"outcome":0}
        ]"#,
        "dup",
    )
    .unwrap();
    let report = site_profile(Some(&xor_raw), &["a".into(), "b".into()]).unwrap();
    let sites = report["sites"].as_array().unwrap();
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

    let aliased_raw = parse_strict_json(
        br#"[{"values":[0,0],"outcome":0},{"values":[1,1],"outcome":1}]"#,
        "dup",
    )
    .unwrap();
    let rep2 = site_profile(Some(&aliased_raw), &["a".into(), "alias".into()]).unwrap();
    let sites2 = rep2["sites"].as_array().unwrap();
    assert!(
        sites2
            .iter()
            .all(|s| s["conditionally_independent_on_table"].as_bool().unwrap())
    );
    assert!(
        sites2
            .iter()
            .all(|s| s["mass_with_site_variation_given_others"] == "0")
    );
    assert_eq!(rep2["total_variance"].as_str().unwrap(), "1/2");

    let mixed_raw = parse_strict_json(
        br#"[{"context":0,"values":[3],"outcome":"A","count":1},{"context":0,"values":[3],"outcome":"B","count":3}]"#,
        "dup",
    )
    .unwrap();
    assert_eq!(
        site_profile(Some(&mixed_raw), &["z".into()]).unwrap()["unexplained_after_all_sites"],
        "3/8"
    );
}

#[test]
fn category_encoding_preserves_information() {
    let s = |raw: &str| {
        let v = parse_strict_json(raw.as_bytes(), "dup").unwrap();
        symbol(Some(&v)).unwrap()
    };
    assert_ne!(s("false"), s("0"));
    assert_ne!(s("\"1\""), s("1"));
    assert_eq!(s(r#"{"a":1,"b":[2]}"#), s(r#"{"b":[2],"a":1.00}"#));
    assert_ne!(
        s("0.123456789012345678901"),
        s("0.123456789012345678902")
    );
    assert_ne!(s(r#"["number","123"]"#), s("123"));
}

#[test]
fn martingale_inequality_and_optional_stopping_by_path_enumeration() {
    let eps = rat_frac(2, 5);
    let alpha = rat_frac(1, 5);

    fn visit(state: &RiskTest, depth: usize, last: u8, eps: &Rat) -> Rat {
        if state.crossed_at.is_some() {
            return rat_int(1);
        }
        if depth == 9 {
            return rat_int(0);
        }
        let risk = if last == 0 {
            eps.clone()
        } else {
            rat_frac(3, 5)
        };
        let mut lo = state.clone();
        let mut hi = state.clone();
        lo.update(0).unwrap();
        hi.update(1).unwrap();
        let one = rat_int(1);
        let expected = (&one - &risk) * lo.capital() + &risk * hi.capital();
        assert!(expected <= state.capital());
        (&one - &risk) * visit(&lo, depth + 1, 0, eps) + &risk * visit(&hi, depth + 1, 1, eps)
    }

    let crossing_prob = visit(&RiskTest::new(eps.clone(), alpha.clone()).unwrap(), 0, 0, &eps);
    assert!(crossing_prob > rat_int(0));
    assert!(crossing_prob <= alpha);

    // The same enumeration for the other registrable mixture, rounding included.
    let dyadic = RiskTest::with_mixture(eps.clone(), alpha.clone(), Mixture::Dyadic).unwrap();
    assert_eq!(dyadic.capital(), rat_int(1));
    let crossing_prob = visit(&dyadic, 0, 0, &eps);
    assert!(crossing_prob > rat_int(0));
    assert!(crossing_prob <= alpha);

    // Dual enumeration for the rejecting supermartingale under an adversarial acceptable
    // process (conditional loss probability <= epsilon at every step).
    fn visit_reject(state: &RiskTest, depth: usize, last: u8, eps: &Rat) -> Rat {
        assert!(!(state.crossed_at.is_some() && state.rejected_at.is_some()));
        if state.rejected_at.is_some() {
            return rat_int(1);
        }
        if depth == 9 {
            return rat_int(0);
        }
        let risk = if last == 1 {
            eps.clone()
        } else {
            eps / rat_int(2)
        };
        let mut lo = state.clone();
        let mut hi = state.clone();
        lo.update(0).unwrap();
        hi.update(1).unwrap();
        let one = rat_int(1);
        let expected = (&one - &risk) * lo.rejection_capital() + &risk * hi.rejection_capital();
        assert!(expected <= state.rejection_capital());
        (&one - &risk) * visit_reject(&lo, depth + 1, 0, eps)
            + &risk * visit_reject(&hi, depth + 1, 1, eps)
    }

    for mixture in [Mixture::TwoPoint, Mixture::Dyadic] {
        let initial = RiskTest::with_mixture(eps.clone(), alpha.clone(), mixture).unwrap();
        assert_eq!(initial.rejection_capital(), rat_int(1));
        let reject_prob = visit_reject(&initial, 0, 1, &eps);
        assert!(reject_prob > rat_int(0));
        assert!(reject_prob <= alpha);
    }
}

#[test]
fn dyadic_mixture_certifies_a_risk_inside_the_two_point_blind_interval() {
    let eps = parse_fraction("1/10").unwrap();
    let alpha = parse_fraction("1/40").unwrap();
    let mut two_point = RiskTest::new(eps.clone(), alpha.clone()).unwrap();
    let mut dyadic = RiskTest::with_mixture(eps.clone(), alpha.clone(), Mixture::Dyadic).unwrap();

    // Two losses in every 25 trials. The rate 0.8 epsilon is acceptable under the contract
    // and above the 0.724 epsilon at which the epsilon/2 alternative stops growing.
    for trial in 1..=6000u64 {
        let loss = u8::from(trial % 25 == 12 || trial % 25 == 24);
        two_point.update(loss).unwrap();
        dyadic.update(loss).unwrap();
    }
    assert_eq!(dyadic.crossed_at, Some(2386));
    assert_eq!(dyadic.report()["mixture"], "dyadic");

    // The two-point capital has decayed to exactly zero, which no later stream can leave.
    assert_eq!(two_point.crossed_at, None);
    assert_eq!(two_point.capital(), rat_int(0));
    for _ in 0..1000 {
        two_point.update(0).unwrap();
    }
    assert_eq!(two_point.crossed_at, None);
    assert!(two_point.report().get("mixture").is_none());

    // Half the capital stays on q = 0, so a stream without losses is not delayed.
    let mut clean = RiskTest::with_mixture(eps, alpha, Mixture::Dyadic).unwrap();
    for _ in 0..45 {
        clean.update(0).unwrap();
    }
    assert_eq!(clean.crossed_at, Some(41));

    assert_eq!(Mixture::parse("two-point").unwrap(), Mixture::TwoPoint);
    assert_eq!(
        Mixture::parse(Mixture::Dyadic.name()).unwrap(),
        Mixture::Dyadic
    );
    assert!(Mixture::parse("triadic").is_err());
}

#[test]
fn mixture_survives_some_disagreements_and_stops() {
    let mut test = RiskTest::new(
        parse_fraction("1/10").unwrap(),
        parse_fraction("1/40").unwrap(),
    )
    .unwrap();
    for _ in 0..45 {
        test.update(0).unwrap();
    }
    assert_eq!(test.crossed_at, Some(41));
    let wealth = test.capital();
    test.update(1).unwrap();
    assert_eq!(test.capital(), wealth);
    assert_eq!(test.losses, 1);

    let mut with_one = RiskTest::new(
        parse_fraction("1/10").unwrap(),
        parse_fraction("1/40").unwrap(),
    )
    .unwrap();
    with_one.update(1).unwrap();
    for _ in 0..200 {
        with_one.update(0).unwrap();
    }
    assert!(with_one.crossed_at.is_some());
}

#[test]
fn rejection_process_certifies_excessive_risk_across_scales() {
    let eps = parse_fraction("1/10").unwrap();
    let alpha = parse_fraction("1/40").unwrap();

    // Two consecutive losses at epsilon = 1/10 push the q = 1 component (half share) to 50 >= 40.
    let mut broken = RiskTest::new(eps.clone(), alpha.clone()).unwrap();
    broken.update(1).unwrap();
    assert_eq!(broken.decided_at(), None);
    broken.update(1).unwrap();
    assert_eq!(broken.rejected_at, Some(2));
    assert_eq!(broken.crossed_at, None);
    let rep = broken.report();
    assert_eq!(
        rep["decision"],
        "risk above tolerance under the registered law"
    );
    assert_eq!(rep["first_rejection"], 2);

    // Once rejected, even a long run of agreements cannot flip the decision to accepted.
    let frozen_reject = broken.rejection_capital();
    let frozen_accept = broken.capital();
    for _ in 0..200 {
        broken.update(0).unwrap();
    }
    assert_eq!(broken.rejected_at, Some(2));
    assert_eq!(broken.crossed_at, None);
    assert_eq!(broken.rejection_capital(), frozen_reject);
    assert_eq!(broken.capital(), frozen_accept);

    // Moderate excess risk (3 losses in every 20 trials = 0.15 > 0.10) crosses rejection.
    let mut moderate = RiskTest::with_mixture(eps, alpha, Mixture::Dyadic).unwrap();
    for trial in 1..=2500u64 {
        let loss = u8::from(trial % 20 == 5 || trial % 20 == 12 || trial % 20 == 19);
        moderate.update(loss).unwrap();
    }
    assert!(moderate.rejected_at.is_some());
    assert_eq!(moderate.crossed_at, None);
}
