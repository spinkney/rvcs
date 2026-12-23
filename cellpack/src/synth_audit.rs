//! Path C: Synthetic-Data Bias, Adversarial Discriminator (pMSE/AUC), Small-Subgroup Calibration,
//! Upper-Tail Dependence, and Analytical-vs-Sampler Self-Consistency Audit.
//!
//! Designed to catch subtle method-induced biases in generative tabular models:
//! 1. Held-out L2 Logistic Regression propensity score (`lin_pmse`, `lin_auc`, top leaking features)
//!    over all `C` binary columns + `4` continuous targets + exact cap/zero indicators.
//! 2. Held-out Gradient-Boosted Depth-2 Decision Trees (`nl_pmse`, `nl_auc`, top interaction splits)
//!    explicitly detecting pairwise/3-way correlation drift, continuous-vs-categorical decoupling,
//!    and impossible `(STATE, PUMA)` geographic combinations (`invalid_sp_pct`).
//! 3. Small-subgroup calibration on the 10 smallest U.S. states (catching majority-group shrinkage bias)
//!    and `k_min`-compliant `(STATE, PUMA)` pairs.
//! 4. Exact right-censored cap-rate fidelity (unconditional & conditional CA) and empirical upper-tail
//!    dependence `P(B | A)` across extreme `VALP / HINCP / ELEP` tails.
//! 5. Analytical-vs-sampler self-consistency gap (`|p_sample - p_analytic|` and standardized z-score).

use std::collections::{HashMap, HashSet};

use rayon::prelude::*;

use crate::dataset::BitTable;
use crate::native_schema::{NativePerson, NativeSchema};

#[derive(Debug, Clone)]
pub struct SynthBiasReport {
    pub model_name: String,
    pub n_samples: usize,
    pub validity_pct: f64,
    // 1. Linear propensity discriminator (held-out)
    pub lin_pmse: f64,
    pub lin_auc: f64,
    pub top_lin_features: Vec<(String, f64)>,
    // 2. Nonlinear depth-2 GBDT discriminator (held-out)
    pub nl_pmse: f64,
    pub nl_auc: f64,
    pub top_nl_splits: Vec<(String, f64)>,
    // 3. Structural geography & pairwise fidelity
    pub invalid_sp_pct: f64,
    pub mean_1way_err: f64,
    pub pair_cov_rmse: f64,
    // 4. Small-state conditional calibration (10 smallest states x 6 key attrs)
    pub small_state_analytic_mae_pp: f64,
    pub small_state_sample_mae_pp: f64,
    pub sp_2way_sample_rel_pct: f64,
    // 5. Continuous tails, upper-tail dependence, and cap-rate bias
    pub uncond_cap_err_pp: [f64; 4], // PINCP, HINCP, ELEP, VALP (signed: synth - true in percentage points)
    pub cond_ca_cap_err_pp: [f64; 3], // HINCP, ELEP, VALP (signed pp)
    pub cond_ca_valp_mean_err: f64,   // signed $ error on conditional CA VALP mean
    pub cond_ca_hincp_mean_err: f64,  // signed $ error on conditional CA HINCP mean
    pub cond_ca_elep_mean_err: f64,   // signed $/mo error on conditional CA ELEP mean
    pub tail_dep_err_pp: [f64; 3],    // signed pp error on P(HINCP>=200k|VALP>=1M), P(ELEP>=400|VALP>=1M), P(VALP=cap|CA&HINCP=cap)
    pub w1_targets: [f64; 4],
    // 6. Analytical-vs-sampler self-consistency
    pub self_cons_mae: f64,
    pub self_cons_mean_z: f64,
    pub self_cons_max_gap: f64,
}

/// Compact materialized row view used uniformly for both real `BitTable` rows and synthetic `NativePerson` draws.
struct EvalRowSet {
    n: usize,
    c: usize,
    wpr: usize,
    words: Vec<u64>,
    targets: [Vec<f32>; 4], // normalized [0, 1] in BitTable target order [PINCP, HINCP, ELEP, VALP]
}

impl EvalRowSet {
    fn from_bittable(table: &BitTable, n_take: usize) -> Self {
        Self::from_bittable_offset(table, n_take, 0)
    }

    fn from_bittable_offset(table: &BitTable, n_take: usize, offset: usize) -> Self {
        let n_raw = table.num_rows;
        let stride = (n_raw / n_take.max(1)).max(1);
        let mut indices = Vec::with_capacity(n_take);
        let mut idx = offset.min(n_raw.saturating_sub(1));
        while indices.len() < n_take && idx < n_raw {
            indices.push(idx);
            idx += stride;
        }
        let n = indices.len();
        let wpr = table.words_per_row;
        let mut words = Vec::with_capacity(n * wpr);
        let mut t0 = Vec::with_capacity(n);
        let mut t1 = Vec::with_capacity(n);
        let mut t2 = Vec::with_capacity(n);
        let mut t3 = Vec::with_capacity(n);
        for &r in &indices {
            words.extend_from_slice(&table.words[r * wpr..(r + 1) * wpr]);
            t0.push(table.targets[0][r]);
            t1.push(table.targets[1][r]);
            t2.push(table.targets[2][r]);
            t3.push(table.targets[3][r]);
        }
        Self {
            n,
            c: table.num_cols,
            wpr,
            words,
            targets: [t0, t1, t2, t3],
        }
    }

    fn from_samples(schema: &NativeSchema, samples: &[NativePerson]) -> Self {
        let n = samples.len();
        let c = schema.num_cols;
        let wpr = c.div_ceil(64);
        let mut words = Vec::with_capacity(n * wpr);
        let mut t_vecs = [
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        ];
        let cpos: [usize; 4] = [
            schema.target_to_cont_pos[0].unwrap_or(0),
            schema.target_to_cont_pos[1].unwrap_or(1),
            schema.target_to_cont_pos[2].unwrap_or(2),
            schema.target_to_cont_pos[3].unwrap_or(3),
        ];
        for p in samples {
            let bw = p.to_bit_words(schema);
            words.extend_from_slice(&bw);
            for t in 0..4 {
                t_vecs[t].push(p.cont_values_norm[cpos[t]] as f32);
            }
        }
        Self {
            n,
            c,
            wpr,
            words,
            targets: t_vecs,
        }
    }

    #[inline]
    fn get_bit(&self, row: usize, col: usize) -> bool {
        ((self.words[row * self.wpr + (col >> 6)] >> (col & 63)) & 1) != 0
    }
}

/// Precomputed ground-truth context shared across all audited models (built once in ~0.3s).
pub struct AuditContext {
    real_eval: EvalRowSet,
    true_means: Vec<f64>,
    active_cov_cols: Vec<usize>,
    nl_bin_cols: Vec<usize>,
    nl_feat_names: Vec<String>,
    state_cols: Vec<usize>,
    puma_cols: Vec<usize>,
    valid_sp_pairs: HashSet<(u16, u16)>,
    small_state_cols: Vec<usize>,
    small_state_probe_cols: Vec<usize>,
    small_state_true_rates: Vec<Vec<f64>>, // [10][6] = P_true(probe | state)
    top_sp_pairs: Vec<(usize, usize, f64)>, // (state_col, puma_col, true_p_joint)
    col_valp1m: usize,
    col_hincp200k: usize,
    col_elep400: usize,
    col_ca: usize,
    true_uncond_caps: [f64; 4],
    true_cond_ca_caps: [f64; 3],
    true_cond_ca_means: [f64; 3], // HINCP ($), ELEP ($/mo), VALP ($)
    true_tail_dep: [f64; 3],
    self_cons_queries: Vec<(Vec<(usize, bool)>, String)>,
}

impl AuditContext {
    pub fn build(table: &BitTable, schema: &NativeSchema, n_eval: usize) -> Self {
        let col_map: HashMap<&str, usize> = table.columns.iter().map(|c| (c.name.as_str(), c.id)).collect();
        let get = |name: &str| -> usize { *col_map.get(name).unwrap_or_else(|| panic!("missing {name}")) };

        let real_eval = EvalRowSet::from_bittable(table, n_eval);
        let true_means = table.col_means();

        let active_cov_cols: Vec<usize> = true_means
            .iter()
            .enumerate()
            .filter(|&(_, &p)| (0.05..=0.90).contains(&p))
            .map(|(c, _)| c)
            .take(32)
            .collect();

        let st_pos = schema.find_cat_attr_pos("STATE").unwrap();
        let state_cols = schema.attributes[schema.cat_attr_indices[st_pos]].col_ids.clone();
        let pu_pos = schema.find_cat_attr_pos("PUMA").unwrap();
        let puma_cols = schema.attributes[schema.cat_attr_indices[pu_pos]].col_ids.clone();

        // Exact valid (STATE, PUMA) pairs + state counts + top (STATE, PUMA) pairs
        let n_st = state_cols.len();
        let n_pu = puma_cols.len();
        let mut st_cnt = vec![0usize; n_st];
        let mut sp_cnt = vec![0usize; n_st * n_pu];
        let mut valid_sp_pairs = HashSet::new();

        let col_valp1m = get("VALP_ge_1000000");
        let col_hincp200k = get("HINCP_ge_200000");
        let col_elep400 = get("ELEP_ge_400");
        let col_elep200 = get("ELEP_ge_200");
        let col_veh2 = get("VEH_2");
        let col_veh4 = get("VEH_4");
        let col_mar1 = get("MAR_1");
        let col_ten1 = get("TEN_1");
        let col_hfl3 = get("HFL_3");
        let col_ca = get("STATE_06");
        let col_tx = get("STATE_48");
        let col_hi = get("STATE_15");
        let col_ak = get("STATE_02");
        let col_p007 = get("PUMA_00700");
        let col_p001 = get("PUMA_00100");

        let small_state_probe_cols = vec![col_valp1m, col_elep400, col_elep200, col_hincp200k, col_veh2, col_mar1];
        let mut st_probe_cnt = vec![vec![0usize; small_state_probe_cols.len()]; n_st];

        let mut cap_cnt = [0usize; 4];
        let mut ca_cond_n = 0usize;
        let mut ca_cond_caps = [0usize; 3];
        let mut ca_cond_sums = [0.0f64; 3];

        let (mut n_v1m, mut n_v1m_h200, mut n_v1m_e400) = (0usize, 0usize, 0usize);
        let (mut n_ca_hcap, mut n_ca_hcap_vcap) = (0usize, 0usize);

        let wpr = table.words_per_row;
        for r in 0..table.num_rows {
            let words = &table.words[r * wpr..(r + 1) * wpr];
            let bit = |col: usize| ((words[col >> 6] >> (col & 63)) & 1) != 0;

            let mut si_hit = usize::MAX;
            for (si, &sc) in state_cols.iter().enumerate() {
                if bit(sc) {
                    si_hit = si;
                    st_cnt[si] += 1;
                    for (pi, &pc) in small_state_probe_cols.iter().enumerate() {
                        if bit(pc) {
                            st_probe_cnt[si][pi] += 1;
                        }
                    }
                    break;
                }
            }
            if si_hit < n_st {
                for (pi, &pc) in puma_cols.iter().enumerate() {
                    if bit(pc) {
                        sp_cnt[si_hit * n_pu + pi] += 1;
                        valid_sp_pairs.insert((si_hit as u16, pi as u16));
                        break;
                    }
                }
            }

            for t in 0..4 {
                if table.targets[t][r] >= 1.0 - 1e-5 {
                    cap_cnt[t] += 1;
                }
            }
            if bit(col_ca) && bit(col_veh2) && bit(col_elep200) && bit(col_mar1) {
                ca_cond_n += 1;
                let h = table.targets[1][r] as f64;
                let e = table.targets[2][r] as f64;
                let v = table.targets[3][r] as f64;
                ca_cond_sums[0] += h * 350_000.0;
                ca_cond_sums[1] += e * 600.0;
                ca_cond_sums[2] += v * 1_500_000.0;
                if h >= 1.0 - 1e-5 { ca_cond_caps[0] += 1; }
                if e >= 1.0 - 1e-5 { ca_cond_caps[1] += 1; }
                if v >= 1.0 - 1e-5 { ca_cond_caps[2] += 1; }
            }
            if bit(col_valp1m) {
                n_v1m += 1;
                if bit(col_hincp200k) { n_v1m_h200 += 1; }
                if bit(col_elep400) { n_v1m_e400 += 1; }
            }
            if bit(col_ca) && table.targets[1][r] >= 1.0 - 1e-5 {
                n_ca_hcap += 1;
                if table.targets[3][r] >= 1.0 - 1e-5 {
                    n_ca_hcap_vcap += 1;
                }
            }
        }

        // 10 smallest US states
        let mut st_order: Vec<(usize, usize)> = st_cnt.iter().copied().enumerate().collect();
        st_order.sort_by_key(|&(_, cnt)| cnt);
        let small_state_indices: Vec<usize> = st_order.iter().take(10).map(|&(si, _)| si).collect();
        let small_state_cols: Vec<usize> = small_state_indices.iter().map(|&si| state_cols[si]).collect();
        let small_state_true_rates: Vec<Vec<f64>> = small_state_indices
            .iter()
            .map(|&si| {
                let d = st_cnt[si].max(1) as f64;
                st_probe_cnt[si].iter().map(|&cnt| (cnt as f64) / d).collect()
            })
            .collect();

        // Top 18 (STATE, PUMA) pairs + explicitly include CA PUMA_00700 and TX PUMA_00100
        let mut sp_list: Vec<(usize, usize, usize)> = Vec::new();
        for si in 0..n_st {
            for pi in 0..n_pu {
                let cnt = sp_cnt[si * n_pu + pi];
                if cnt >= 500 {
                    sp_list.push((cnt, state_cols[si], puma_cols[pi]));
                }
            }
        }
        sp_list.sort_by(|a, b| b.0.cmp(&a.0));
        let mut top_sp_pairs: Vec<(usize, usize, f64)> = sp_list
            .iter()
            .take(18)
            .map(|&(cnt, sc, pc)| (sc, pc, (cnt as f64) / (table.num_rows as f64)))
            .collect();
        for &(sc, pc) in &[(col_ca, col_p007), (col_tx, col_p001)] {
            if !top_sp_pairs.iter().any(|&(a, b, _)| a == sc && b == pc) {
                let si = state_cols.iter().position(|&c| c == sc).unwrap();
                let pi = puma_cols.iter().position(|&c| c == pc).unwrap();
                top_sp_pairs.push((sc, pc, (sp_cnt[si * n_pu + pi] as f64) / (table.num_rows as f64)));
            }
        }

        // Nonlinear GBDT discriminator feature set (~120 binary cols + 4 cont + 4 cap + 4 zero + valid_sp)
        let mut nl_set = HashSet::new();
        let mut nl_bin_cols = Vec::new();
        let mut add_nl = |col: usize| {
            if nl_set.insert(col) {
                nl_bin_cols.push(col);
            }
        };
        for &c in &[
            col_ca, col_tx, col_hi, col_ak, col_p007, col_p001, col_valp1m, col_hincp200k,
            col_elep400, col_elep200, col_veh2, col_veh4, col_mar1, col_ten1, col_hfl3,
        ] {
            add_nl(c);
        }
        for &c in &small_state_cols {
            add_nl(c);
        }
        let mut var_cols: Vec<(f64, usize)> = true_means
            .iter()
            .enumerate()
            .map(|(c, &p)| (p * (1.0 - p), c))
            .collect();
        var_cols.sort_by(|a, b| b.0.total_cmp(&a.0));
        for &(_, c) in var_cols.iter().take(90) {
            add_nl(c);
        }

        let mut nl_feat_names: Vec<String> = nl_bin_cols.iter().map(|&c| table.columns[c].name.clone()).collect();
        for nm in ["PINCP", "HINCP", "ELEP", "VALP"] {
            nl_feat_names.push(format!("CONT_{nm}"));
        }
        for nm in ["PINCP", "HINCP", "ELEP", "VALP"] {
            nl_feat_names.push(format!("CAP_{nm}"));
        }
        for nm in ["PINCP", "HINCP", "ELEP", "VALP"] {
            nl_feat_names.push(format!("ZERO_{nm}"));
        }
        nl_feat_names.push("VALID_STATE_PUMA".into());

        // Self-consistency queries (1-way, 2-way, 3-way covering geography, housing, income, vehicles)
        let self_cons_queries: Vec<(Vec<(usize, bool)>, String)> = vec![
            (vec![(col_ca, false)], "STATE_06".into()),
            (vec![(col_tx, false)], "STATE_48".into()),
            (vec![(col_hi, false)], "STATE_15".into()),
            (vec![(col_valp1m, false)], "VALP>=1M".into()),
            (vec![(col_hincp200k, false)], "HINCP>=200k".into()),
            (vec![(col_elep400, false)], "ELEP>=400".into()),
            (vec![(col_veh2, false)], "VEH_2".into()),
            (vec![(col_veh4, false)], "VEH_4".into()),
            (vec![(col_mar1, false)], "MAR_1".into()),
            (vec![(col_ten1, false)], "TEN_1".into()),
            (vec![(col_hfl3, false)], "HFL_3".into()),
            (vec![(col_ca, false), (col_valp1m, false)], "CA&VALP1M".into()),
            (vec![(col_hi, false), (col_valp1m, false)], "HI&VALP1M".into()),
            (vec![(col_tx, false), (col_hfl3, false)], "TX&HFL3".into()),
            (vec![(col_valp1m, false), (col_hincp200k, false)], "VALP1M&HINCP200k".into()),
            (vec![(col_valp1m, false), (col_elep400, false)], "VALP1M&ELEP400".into()),
            (vec![(col_hincp200k, false), (col_elep400, false)], "HINCP200k&ELEP400".into()),
            (vec![(col_veh2, false), (col_mar1, false)], "VEH2&MAR1".into()),
            (vec![(col_veh2, false), (col_elep200, false)], "VEH2&ELEP200".into()),
            (vec![(col_ten1, false), (col_mar1, false)], "TEN1&MAR1".into()),
            (vec![(col_hfl3, false), (col_elep200, false)], "HFL3&ELEP200".into()),
            (vec![(col_ca, false), (col_p007, false)], "CA&PUMA00700".into()),
            (vec![(col_tx, false), (col_p001, false)], "TX&PUMA00100".into()),
            (vec![(col_veh2, false), (col_elep200, false), (col_mar1, false)], "VEH2&ELEP200&MAR1".into()),
            (vec![(col_ca, false), (col_valp1m, false), (col_hincp200k, false)], "CA&VALP1M&HINCP200k".into()),
            (vec![(col_tx, false), (col_hfl3, false), (col_elep200, false)], "TX&HFL3&ELEP200".into()),
            (vec![(col_ten1, false), (col_veh2, false), (col_mar1, false)], "TEN1&VEH2&MAR1".into()),
            (vec![(col_hincp200k, false), (col_valp1m, false), (col_elep400, false)], "HINCP200k&VALP1M&ELEP400".into()),
            (vec![(col_ca, false), (col_veh2, false), (col_elep200, false)], "CA&VEH2&ELEP200".into()),
            (vec![(col_hi, false), (col_valp1m, false), (col_elep400, false)], "HI&VALP1M&ELEP400".into()),
        ];

        let inv_n = 1.0 / (table.num_rows as f64);
        let true_uncond_caps = [
            cap_cnt[0] as f64 * inv_n,
            cap_cnt[1] as f64 * inv_n,
            cap_cnt[2] as f64 * inv_n,
            cap_cnt[3] as f64 * inv_n,
        ];
        let inv_ca = 1.0 / (ca_cond_n.max(1) as f64);
        let true_cond_ca_caps = [
            ca_cond_caps[0] as f64 * inv_ca,
            ca_cond_caps[1] as f64 * inv_ca,
            ca_cond_caps[2] as f64 * inv_ca,
        ];
        let true_cond_ca_means = [
            ca_cond_sums[0] * inv_ca,
            ca_cond_sums[1] * inv_ca,
            ca_cond_sums[2] * inv_ca,
        ];
        let true_tail_dep = [
            n_v1m_h200 as f64 / n_v1m.max(1) as f64,
            n_v1m_e400 as f64 / n_v1m.max(1) as f64,
            n_ca_hcap_vcap as f64 / n_ca_hcap.max(1) as f64,
        ];

        Self {
            real_eval,
            true_means,
            active_cov_cols,
            nl_bin_cols,
            nl_feat_names,
            state_cols,
            puma_cols,
            valid_sp_pairs,
            small_state_cols,
            small_state_probe_cols,
            small_state_true_rates,
            top_sp_pairs,
            col_valp1m,
            col_hincp200k,
            col_elep400,
            col_ca,
            true_uncond_caps,
            true_cond_ca_caps,
            true_cond_ca_means,
            true_tail_dep,
            self_cons_queries,
        }
    }

    /// Audit a disjoint held-out real sample (`offset = 1`) as the exact finite-sample MC noise floor!
    pub fn audit_real_reference(
        &self,
        model_name: &str,
        table: &BitTable,
        n_uncond: usize,
        n_cond: usize,
        ca_preds: &[(usize, bool)],
    ) -> SynthBiasReport {
        let real_ref = EvalRowSet::from_bittable_offset(table, n_uncond, 1);
        let wpr = table.words_per_row;
        let mut ca_rows = Vec::with_capacity(n_cond);
        let mut seen = 0usize;
        for r in 0..table.num_rows {
            let words = &table.words[r * wpr..(r + 1) * wpr];
            let ok = ca_preds
                .iter()
                .all(|&(c, neg)| (((words[c >> 6] >> (c & 63)) & 1) != 0) != neg);
            if ok {
                if seen % 2 == 1 {
                    ca_rows.push(r);
                    if ca_rows.len() >= n_cond {
                        break;
                    }
                }
                seen += 1;
            }
        }
        let ca_vals: Vec<[f64; 3]> = ca_rows
            .iter()
            .map(|&r| {
                [
                    (table.targets[1][r] as f64) * 350_000.0,
                    (table.targets[2][r] as f64) * 600.0,
                    (table.targets[3][r] as f64) * 1_500_000.0,
                ]
            })
            .collect();
        self.audit_rowset(model_name, table, &real_ref, &ca_vals, 100.0, |preds| {
            let mut cnt = 0usize;
            for r in 0..table.num_rows {
                let words = &table.words[r * wpr..(r + 1) * wpr];
                if preds
                    .iter()
                    .all(|&(c, neg)| (((words[c >> 6] >> (c & 63)) & 1) != 0) != neg)
                {
                    cnt += 1;
                }
            }
            (cnt as f64) / (table.num_rows.max(1) as f64)
        })
    }

    /// Run the complete Path C synthetic-bias and small-cell audit on one model!
    pub fn audit_model<F>(
        &self,
        model_name: &str,
        table: &BitTable,
        schema: &NativeSchema,
        uncond_samples: &[NativePerson],
        cond_ca_samples: &[NativePerson],
        eval_query_fn: F,
    ) -> SynthBiasReport
    where
        F: Fn(&[(usize, bool)]) -> f64,
    {
        let n_s = uncond_samples.len();
        let valid_cnt = uncond_samples
            .iter()
            .filter(|p| p.verify_encoding_invariants(schema))
            .count();
        let validity_pct = 100.0 * (valid_cnt as f64) / (n_s.max(1) as f64);

        let syn_eval = EvalRowSet::from_samples(schema, uncond_samples);
        let cpos_h = schema.target_to_cont_pos[1].unwrap();
        let cpos_e = schema.target_to_cont_pos[2].unwrap();
        let cpos_v = schema.target_to_cont_pos[3].unwrap();
        let ca_vals: Vec<[f64; 3]> = cond_ca_samples
            .iter()
            .map(|p| {
                [
                    p.cont_values_native[cpos_h],
                    p.cont_values_native[cpos_e],
                    p.cont_values_native[cpos_v],
                ]
            })
            .collect();

        self.audit_rowset(model_name, table, &syn_eval, &ca_vals, validity_pct, eval_query_fn)
    }

    fn audit_rowset<F>(
        &self,
        model_name: &str,
        table: &BitTable,
        syn_eval: &EvalRowSet,
        cond_ca_vals: &[[f64; 3]],
        validity_pct: f64,
        eval_query_fn: F,
    ) -> SynthBiasReport
    where
        F: Fn(&[(usize, bool)]) -> f64,
    {
        let n_s = syn_eval.n;

        // 1. Held-out L2 Logistic Regression Propensity Discriminator
        let (lin_pmse, lin_auc, top_lin_features) =
            run_linear_propensity(&self.real_eval, syn_eval, table);

        // 2. Held-out Depth-2 GBDT Nonlinear Propensity Discriminator
        let (nl_pmse, nl_auc, top_nl_splits) =
            run_gbdt_propensity(&self.real_eval, syn_eval, self);

        // 3. Structural (STATE, PUMA) validity, 1-way abs err, pairwise cov RMSE
        let (invalid_sp_pct, mean_1way_err, pair_cov_rmse) =
            compute_structural_and_cov_metrics(&self.real_eval, syn_eval, self);

        // 4. Small-state conditional calibration (10 smallest states x 6 attributes)
        let mut an_err_sum = 0.0f64;
        let mut sa_err_sum = 0.0f64;
        let mut n_cells_sm = 0usize;
        for (idx, &sc) in self.small_state_cols.iter().enumerate() {
            let p_st_an = eval_query_fn(&[(sc, false)]).max(1e-9);
            let mut st_s_cnt = 0usize;
            let mut pr_s_cnt = [0usize; 6];
            for r in 0..syn_eval.n {
                if syn_eval.get_bit(r, sc) {
                    st_s_cnt += 1;
                    for (j, &pc) in self.small_state_probe_cols.iter().enumerate() {
                        if syn_eval.get_bit(r, pc) {
                            pr_s_cnt[j] += 1;
                        }
                    }
                }
            }
            for (j, &pc) in self.small_state_probe_cols.iter().enumerate() {
                let truth = self.small_state_true_rates[idx][j];
                let p_an = (eval_query_fn(&[(sc, false), (pc, false)]) / p_st_an).clamp(0.0, 1.0);
                let p_sa = if st_s_cnt > 0 {
                    (pr_s_cnt[j] as f64) / (st_s_cnt as f64)
                } else {
                    0.0
                };
                an_err_sum += (p_an - truth).abs() * 100.0;
                sa_err_sum += (p_sa - truth).abs() * 100.0;
                n_cells_sm += 1;
            }
        }
        let small_state_analytic_mae_pp = an_err_sum / (n_cells_sm.max(1) as f64);
        let small_state_sample_mae_pp = sa_err_sum / (n_cells_sm.max(1) as f64);

        // Top 20 (STATE, PUMA) 2-way relative error in synthetic samples
        let mut sp_rel_sum = 0.0f64;
        for &(sc, pc, true_p) in &self.top_sp_pairs {
            let mut cnt = 0usize;
            for r in 0..syn_eval.n {
                if syn_eval.get_bit(r, sc) && syn_eval.get_bit(r, pc) {
                    cnt += 1;
                }
            }
            let est_p = (cnt as f64) / (syn_eval.n.max(1) as f64);
            sp_rel_sum += 100.0 * (est_p - true_p).abs() / true_p.max(1e-9);
        }
        let sp_2way_sample_rel_pct = sp_rel_sum / (self.top_sp_pairs.len().max(1) as f64);

        // 5. Unconditional & conditional cap rates, upper-tail dependence, W1
        let mut uncond_cap_err_pp = [0.0f64; 4];
        let mut w1_targets = [0.0f64; 4];
        let max_vals = [
            table.target_meta.get(0).map_or(250_000.0, |m| m.max_val),
            table.target_meta.get(1).map_or(350_000.0, |m| m.max_val),
            table.target_meta.get(2).map_or(600.0, |m| m.max_val),
            table.target_meta.get(3).map_or(1_500_000.0, |m| m.max_val),
        ];
        for t in 0..4 {
            let syn_cap = syn_eval.targets[t]
                .iter()
                .filter(|&&v| v >= 1.0 - 1e-5)
                .count() as f64
                / (syn_eval.n.max(1) as f64);
            uncond_cap_err_pp[t] = (syn_cap - self.true_uncond_caps[t]) * 100.0;

            let mut rv: Vec<f64> = self.real_eval.targets[t]
                .iter()
                .map(|&v| (v as f64) * max_vals[t])
                .collect();
            let mut sv: Vec<f64> = syn_eval.targets[t]
                .iter()
                .map(|&v| (v as f64) * max_vals[t])
                .collect();
            rv.sort_by(|a, b| a.total_cmp(b));
            sv.sort_by(|a, b| a.total_cmp(b));
            let q_n = 200usize;
            let mut w1 = 0.0;
            for q in 0..q_n {
                let frac = (q as f64 + 0.5) / (q_n as f64);
                let ri = ((frac * (rv.len() as f64)) as usize).min(rv.len() - 1);
                let si = ((frac * (sv.len() as f64)) as usize).min(sv.len() - 1);
                w1 += (rv[ri] - sv[si]).abs();
            }
            w1_targets[t] = w1 / (q_n as f64);
        }

        // Empirical upper-tail dependence in synthetic samples
        let (mut nv1m, mut nv1m_h, mut nv1m_e, mut n_cah, mut n_cahv) = (0usize, 0usize, 0usize, 0usize, 0usize);
        for r in 0..syn_eval.n {
            if syn_eval.get_bit(r, self.col_valp1m) {
                nv1m += 1;
                if syn_eval.get_bit(r, self.col_hincp200k) { nv1m_h += 1; }
                if syn_eval.get_bit(r, self.col_elep400) { nv1m_e += 1; }
            }
            if syn_eval.get_bit(r, self.col_ca) && syn_eval.targets[1][r] >= 1.0 - 1e-5 {
                n_cah += 1;
                if syn_eval.targets[3][r] >= 1.0 - 1e-5 { n_cahv += 1; }
            }
        }
        let syn_td = [
            nv1m_h as f64 / nv1m.max(1) as f64,
            nv1m_e as f64 / nv1m.max(1) as f64,
            n_cahv as f64 / n_cah.max(1) as f64,
        ];
        let tail_dep_err_pp = [
            (syn_td[0] - self.true_tail_dep[0]) * 100.0,
            (syn_td[1] - self.true_tail_dep[1]) * 100.0,
            (syn_td[2] - self.true_tail_dep[2]) * 100.0,
        ];

        // Conditional CA cap-rate & mean errors
        let nc = cond_ca_vals.len().max(1) as f64;
        let (mut sh, mut se, mut sv) = (0.0, 0.0, 0.0);
        let (mut ch, mut ce, mut cv) = (0usize, 0usize, 0usize);
        for &[vh, ve, vv] in cond_ca_vals {
            sh += vh;
            se += ve;
            sv += vv;
            if vh >= 350_000.0 - 1.0 { ch += 1; }
            if ve >= 600.0 - 1.0 { ce += 1; }
            if vv >= 1_500_000.0 - 1.0 { cv += 1; }
        }
        let cond_ca_cap_err_pp = [
            (ch as f64 / nc - self.true_cond_ca_caps[0]) * 100.0,
            (ce as f64 / nc - self.true_cond_ca_caps[1]) * 100.0,
            (cv as f64 / nc - self.true_cond_ca_caps[2]) * 100.0,
        ];
        let cond_ca_hincp_mean_err = sh / nc - self.true_cond_ca_means[0];
        let cond_ca_elep_mean_err = se / nc - self.true_cond_ca_means[1];
        let cond_ca_valp_mean_err = sv / nc - self.true_cond_ca_means[2];

        // 6. Analytical-vs-sampler self-consistency
        let mut sc_mae = 0.0f64;
        let mut sc_z = 0.0f64;
        let mut sc_max = 0.0f64;
        for (preds, _) in &self.self_cons_queries {
            let p_an = eval_query_fn(preds);
            let mut cnt = 0usize;
            for r in 0..syn_eval.n {
                if preds.iter().all(|&(c, neg)| syn_eval.get_bit(r, c) != neg) {
                    cnt += 1;
                }
            }
            let p_sa = (cnt as f64) / (syn_eval.n.max(1) as f64);
            let gap = (p_sa - p_an).abs();
            let se_mc = ((p_an * (1.0 - p_an)).max(1e-6) / (syn_eval.n.max(1) as f64)).sqrt();
            sc_mae += gap;
            sc_z += gap / se_mc;
            sc_max = sc_max.max(gap);
        }
        let nq = self.self_cons_queries.len().max(1) as f64;

        SynthBiasReport {
            model_name: model_name.to_string(),
            n_samples: n_s,
            validity_pct,
            lin_pmse,
            lin_auc,
            top_lin_features,
            nl_pmse,
            nl_auc,
            top_nl_splits,
            invalid_sp_pct,
            mean_1way_err,
            pair_cov_rmse,
            small_state_analytic_mae_pp,
            small_state_sample_mae_pp,
            sp_2way_sample_rel_pct,
            uncond_cap_err_pp,
            cond_ca_cap_err_pp,
            cond_ca_valp_mean_err,
            cond_ca_hincp_mean_err,
            cond_ca_elep_mean_err,
            tail_dep_err_pp,
            w1_targets,
            self_cons_mae: sc_mae / nq,
            self_cons_mean_z: sc_z / nq,
            self_cons_max_gap: sc_max,
        }
    }
}

fn compute_roc_auc(preds: &[(f64, bool)]) -> f64 {
    let mut sorted = preds.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut n_pos = 0u64;
    let mut n_neg = 0u64;
    for &(_, y) in &sorted {
        if y { n_pos += 1; } else { n_neg += 1; }
    }
    if n_pos == 0 || n_neg == 0 {
        return 0.5;
    }
    let mut rank_sum_pos = 0.0f64;
    let mut i = 0usize;
    while i < sorted.len() {
        let mut j = i + 1;
        while j < sorted.len() && (sorted[j].0 - sorted[i].0).abs() <= 1e-12 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1 + j) as f64);
        for k in i..j {
            if sorted[k].1 {
                rank_sum_pos += avg_rank;
            }
        }
        i = j;
    }
    let u = rank_sum_pos - (n_pos as f64) * ((n_pos + 1) as f64) * 0.5;
    u / ((n_pos as f64) * (n_neg as f64))
}

/// Held-out L2 Logistic Regression discriminator on all `C + 12` features (`C` binary + 4 cont + 4 cap + 4 zero).
fn run_linear_propensity(
    real: &EvalRowSet,
    syn: &EvalRowSet,
    table: &BitTable,
) -> (f64, f64, Vec<(String, f64)>) {
    let n_half = real.n.min(syn.n) / 2;
    let c = real.c;
    let d_tot = c + 12;

    // Pre-extract sparse active binary indices + 12 dense tail features per row for fast vectorized Adam!
    let extract_row = |src: &EvalRowSet, r: usize| -> (Vec<u16>, [f32; 12]) {
        let mut ones = Vec::with_capacity(64);
        let row_w = &src.words[r * src.wpr..(r + 1) * src.wpr];
        for (wi, &word) in row_w.iter().enumerate() {
            let mut w = word;
            let bc = wi << 6;
            while w != 0 {
                let col = bc + w.trailing_zeros() as usize;
                if col < c {
                    ones.push(col as u16);
                }
                w &= w - 1;
            }
        }
        let mut cont = [0.0f32; 12];
        for t in 0..4 {
            let v = src.targets[t][r];
            cont[t] = v;
            cont[4 + t] = if v >= 1.0 - 1e-5 { 1.0 } else { 0.0 };
            cont[8 + t] = if v <= 1e-7 { 1.0 } else { 0.0 };
        }
        (ones, cont)
    };

    let mut train_rows: Vec<(Vec<u16>, [f32; 12], f32)> = Vec::with_capacity(2 * n_half);
    let mut test_rows: Vec<(Vec<u16>, [f32; 12], bool)> = Vec::with_capacity(2 * n_half);
    for i in 0..n_half {
        let (o_r, c_r) = extract_row(real, 2 * i);
        train_rows.push((o_r, c_r, 0.0));
        let (o_s, c_s) = extract_row(syn, 2 * i);
        train_rows.push((o_s, c_s, 1.0));

        let (o_rt, c_rt) = extract_row(real, 2 * i + 1);
        test_rows.push((o_rt, c_rt, false));
        let (o_st, c_st) = extract_row(syn, 2 * i + 1);
        test_rows.push((o_st, c_st, true));
    }

    let mut w = vec![0.0f64; d_tot];
    let mut b = 0.0f64;
    let mut m_w = vec![0.0f64; d_tot];
    let mut v_w = vec![0.0f64; d_tot];
    let mut m_b = 0.0f64;
    let mut v_b = 0.0f64;
    let lr = 0.06f64;
    let l2 = 2e-4f64;
    let inv_nt = 1.0 / (train_rows.len().max(1) as f64);

    for step in 1..=70usize {
        let (g_w, g_b) = train_rows
            .par_chunks(1024)
            .map(|chunk| {
                let mut gw = vec![0.0f64; d_tot];
                let mut gb = 0.0f64;
                for (ones, cont, y) in chunk {
                    let mut z = b;
                    for &col in ones {
                        z += w[col as usize];
                    }
                    for j in 0..12 {
                        z += w[c + j] * (cont[j] as f64);
                    }
                    let p = 1.0 / (1.0 + (-z.clamp(-20.0, 20.0)).exp());
                    let err = p - (*y as f64);
                    gb += err;
                    for &col in ones {
                        gw[col as usize] += err;
                    }
                    for j in 0..12 {
                        let cv = cont[j] as f64;
                        if cv != 0.0 {
                            gw[c + j] += err * cv;
                        }
                    }
                }
                (gw, gb)
            })
            .reduce(
                || (vec![0.0f64; d_tot], 0.0f64),
                |(mut a, ba), (b_v, bb)| {
                    for i in 0..d_tot {
                        a[i] += b_v[i];
                    }
                    (a, ba + bb)
                },
            );

        let b1 = 0.9f64;
        let b2 = 0.999f64;
        let bc1 = 1.0 - b1.powi(step as i32);
        let bc2 = 1.0 - b2.powi(step as i32);
        let gb_n = g_b * inv_nt;
        m_b = b1 * m_b + (1.0 - b1) * gb_n;
        v_b = b2 * v_b + (1.0 - b2) * gb_n * gb_n;
        b -= lr * (m_b / bc1) / ((v_b / bc2).sqrt() + 1e-8);

        for j in 0..d_tot {
            let gj = g_w[j] * inv_nt + l2 * w[j];
            m_w[j] = b1 * m_w[j] + (1.0 - b1) * gj;
            v_w[j] = b2 * v_w[j] + (1.0 - b2) * gj * gj;
            w[j] -= lr * (m_w[j] / bc1) / ((v_w[j] / bc2).sqrt() + 1e-8);
        }
    }

    // Evaluate held-out pMSE and ROC-AUC
    let mut pmse_sum = 0.0f64;
    let mut auc_pairs = Vec::with_capacity(test_rows.len());
    for (ones, cont, y_syn) in &test_rows {
        let mut z = b;
        for &col in ones {
            z += w[col as usize];
        }
        for j in 0..12 {
            z += w[c + j] * (cont[j] as f64);
        }
        let p = 1.0 / (1.0 + (-z.clamp(-20.0, 20.0)).exp());
        pmse_sum += (p - 0.5) * (p - 0.5);
        auc_pairs.push((p, *y_syn));
    }
    let lin_pmse = pmse_sum / (test_rows.len().max(1) as f64);
    let lin_auc = compute_roc_auc(&auc_pairs);

    // Compute top discriminating features by `|w_j| * std_j`
    let mut mean_f = vec![0.0f64; d_tot];
    let mut m2_f = vec![0.0f64; d_tot];
    for (ones, cont, _) in &test_rows {
        for &col in ones {
            mean_f[col as usize] += 1.0;
            m2_f[col as usize] += 1.0;
        }
        for j in 0..12 {
            let v = cont[j] as f64;
            mean_f[c + j] += v;
            m2_f[c + j] += v * v;
        }
    }
    let inv_te = 1.0 / (test_rows.len().max(1) as f64);
    let tail_names = [
        "CONT_PINCP", "CONT_HINCP", "CONT_ELEP", "CONT_VALP",
        "CAP_PINCP", "CAP_HINCP", "CAP_ELEP", "CAP_VALP",
        "ZERO_PINCP", "ZERO_HINCP", "ZERO_ELEP", "ZERO_VALP",
    ];
    let mut scored: Vec<(String, f64)> = (0..d_tot)
        .map(|j| {
            let mu = mean_f[j] * inv_te;
            let sd = (m2_f[j] * inv_te - mu * mu).max(0.0).sqrt();
            let nm = if j < c {
                table.columns[j].name.clone()
            } else {
                tail_names[j - c].to_string()
            };
            (nm, w[j].abs() * sd)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.truncate(8);

    (lin_pmse, lin_auc, scored)
}

/// Held-out Gradient-Boosted Depth-2 Decision Tree Discriminator (catches 2-way/3-way & continuous-cat bias!).
fn run_gbdt_propensity(
    real: &EvalRowSet,
    syn: &EvalRowSet,
    ctx: &AuditContext,
) -> (f64, f64, Vec<(String, f64)>) {
    let n_half = real.n.min(syn.n) / 2;
    let n_tr = 2 * n_half;
    let n_te = 2 * n_half;
    let d_bin = ctx.nl_bin_cols.len();
    let d_f = ctx.nl_feat_names.len();

    // Build column-major f32 feature matrices for fast parallel split search
    let fill_feat_row = |src: &EvalRowSet, r: usize, dst: &mut [f32]| {
        for (j, &col) in ctx.nl_bin_cols.iter().enumerate() {
            dst[j] = if src.get_bit(r, col) { 1.0 } else { 0.0 };
        }
        for t in 0..4 {
            let v = src.targets[t][r];
            dst[d_bin + t] = v;
            dst[d_bin + 4 + t] = if v >= 1.0 - 1e-5 { 1.0 } else { 0.0 };
            dst[d_bin + 8 + t] = if v <= 1e-7 { 1.0 } else { 0.0 };
        }
        // Check valid (STATE, PUMA) pair
        let mut valid_sp = 1.0f32;
        let mut si_hit = None;
        for (si, &sc) in ctx.state_cols.iter().enumerate() {
            if src.get_bit(r, sc) {
                si_hit = Some(si as u16);
                break;
            }
        }
        let mut pi_hit = None;
        for (pi, &pc) in ctx.puma_cols.iter().enumerate() {
            if src.get_bit(r, pc) {
                pi_hit = Some(pi as u16);
                break;
            }
        }
        if let (Some(si), Some(pi)) = (si_hit, pi_hit) {
            if !ctx.valid_sp_pairs.contains(&(si, pi)) {
                valid_sp = 0.0;
            }
        }
        dst[d_bin + 12] = valid_sp;
    };

    let mut x_tr = vec![0.0f32; d_f * n_tr];
    let mut y_tr = vec![0.0f64; n_tr];
    let mut x_te = vec![0.0f32; d_f * n_te];
    let mut y_te = vec![false; n_te];
    let mut row_buf = vec![0.0f32; d_f];

    for i in 0..n_half {
        fill_feat_row(real, 2 * i, &mut row_buf);
        for f in 0..d_f { x_tr[f * n_tr + 2 * i] = row_buf[f]; }
        y_tr[2 * i] = 0.0;

        fill_feat_row(syn, 2 * i, &mut row_buf);
        for f in 0..d_f { x_tr[f * n_tr + 2 * i + 1] = row_buf[f]; }
        y_tr[2 * i + 1] = 1.0;

        fill_feat_row(real, 2 * i + 1, &mut row_buf);
        for f in 0..d_f { x_te[f * n_te + 2 * i] = row_buf[f]; }
        y_te[2 * i] = false;

        fill_feat_row(syn, 2 * i + 1, &mut row_buf);
        for f in 0..d_f { x_te[f * n_te + 2 * i + 1] = row_buf[f]; }
        y_te[2 * i + 1] = true;
    }

    // Candidate thresholds per feature (0.5 for binary; 7 quantile thresholds for continuous)
    let mut feat_thresh: Vec<Vec<f32>> = Vec::with_capacity(d_f);
    for f in 0..d_f {
        if f >= d_bin && f < d_bin + 4 {
            feat_thresh.push(vec![0.05, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 0.995]);
        } else {
            feat_thresh.push(vec![0.5]);
        }
    }

    let find_best_split = |indices: &[usize], grad: &[f64], hess: &[f64]| -> Option<(usize, f32, f64)> {
        if indices.len() < 80 {
            return None;
        }
        let mut tot_g = 0.0f64;
        let mut tot_h = 0.0f64;
        for &i in indices {
            tot_g += grad[i];
            tot_h += hess[i];
        }
        let reg = 2.0f64;
        let base_sc = (tot_g * tot_g) / (tot_h + reg);

        (0..d_f)
            .into_par_iter()
            .filter_map(|f| {
                let col = &x_tr[f * n_tr..(f + 1) * n_tr];
                let mut best_g = 0.0f64;
                let mut best_t = 0.5f32;
                let mut found = false;
                for &th in &feat_thresh[f] {
                    let mut lg = 0.0f64;
                    let mut lh = 0.0f64;
                    let mut lcnt = 0usize;
                    for &i in indices {
                        if col[i] <= th {
                            lg += grad[i];
                            lh += hess[i];
                            lcnt += 1;
                        }
                    }
                    let rcnt = indices.len() - lcnt;
                    if lcnt < 40 || rcnt < 40 {
                        continue;
                    }
                    let rg = tot_g - lg;
                    let rh = tot_h - lh;
                    let gain = (lg * lg) / (lh + reg) + (rg * rg) / (rh + reg) - base_sc;
                    if gain > best_g + 1e-6 {
                        best_g = gain;
                        best_t = th;
                        found = true;
                    }
                }
                if found { Some((f, best_t, best_g)) } else { None }
            })
            .max_by(|a, b| a.2.total_cmp(&b.2))
    };

    let mut f_tr = vec![0.0f64; n_tr];
    let mut f_te = vec![0.0f64; n_te];
    let mut grad = vec![0.0f64; n_tr];
    let mut hess = vec![0.0f64; n_tr];
    let all_tr: Vec<usize> = (0..n_tr).collect();
    let lr = 0.15f64;
    let reg = 2.0f64;
    let mut split_gains: HashMap<String, f64> = HashMap::new();

    for _tree in 0..60usize {
        for i in 0..n_tr {
            let p = 1.0 / (1.0 + (-f_tr[i].clamp(-18.0, 18.0)).exp());
            grad[i] = p - y_tr[i];
            hess[i] = (p * (1.0 - p)).max(1e-4);
        }
        let Some((f0, t0, g0)) = find_best_split(&all_tr, &grad, &hess) else {
            break;
        };
        let mut left_idx = Vec::with_capacity(n_tr / 2);
        let mut right_idx = Vec::with_capacity(n_tr / 2);
        let c0 = &x_tr[f0 * n_tr..(f0 + 1) * n_tr];
        for &i in &all_tr {
            if c0[i] <= t0 { left_idx.push(i); } else { right_idx.push(i); }
        }
        let sp_l = find_best_split(&left_idx, &grad, &hess);
        let sp_r = find_best_split(&right_idx, &grad, &hess);

        let leaf_val = |idxs: &[usize]| -> f64 {
            let mut sg = 0.0;
            let mut sh = 0.0;
            for &i in idxs {
                sg += grad[i];
                sh += hess[i];
            }
            -lr * sg / (sh + reg)
        };

        let mut apply_branch = |branch_tr: &[usize], go_left_root: bool, sp_opt: Option<(usize, f32, f64)>| {
            if let Some((f1, t1, g1)) = sp_opt {
                let pair_key = if f0 == f1 {
                    ctx.nl_feat_names[f0].clone()
                } else {
                    let (a, b) = if f0 < f1 { (f0, f1) } else { (f1, f0) };
                    format!("{} × {}", ctx.nl_feat_names[a], ctx.nl_feat_names[b])
                };
                *split_gains.entry(pair_key).or_insert(0.0) += g0 * 0.3 + g1;

                let mut ll = Vec::new();
                let mut lr_i = Vec::new();
                let c1 = &x_tr[f1 * n_tr..(f1 + 1) * n_tr];
                for &i in branch_tr {
                    if c1[i] <= t1 { ll.push(i); } else { lr_i.push(i); }
                }
                let v_ll = leaf_val(&ll);
                let v_lr = leaf_val(&lr_i);
                for &i in &ll { f_tr[i] += v_ll; }
                for &i in &lr_i { f_tr[i] += v_lr; }
                for i in 0..n_te {
                    let r_left = x_te[f0 * n_te + i] <= t0;
                    if r_left == go_left_root {
                        f_te[i] += if x_te[f1 * n_te + i] <= t1 { v_ll } else { v_lr };
                    }
                }
            } else {
                *split_gains.entry(ctx.nl_feat_names[f0].clone()).or_insert(0.0) += g0;
                let v = leaf_val(branch_tr);
                for &i in branch_tr { f_tr[i] += v; }
                for i in 0..n_te {
                    let r_left = x_te[f0 * n_te + i] <= t0;
                    if r_left == go_left_root {
                        f_te[i] += v;
                    }
                }
            }
        };

        apply_branch(&left_idx, true, sp_l);
        apply_branch(&right_idx, false, sp_r);
    }

    let mut pmse_sum = 0.0f64;
    let mut auc_pairs = Vec::with_capacity(n_te);
    for i in 0..n_te {
        let p = 1.0 / (1.0 + (-f_te[i].clamp(-18.0, 18.0)).exp());
        pmse_sum += (p - 0.5) * (p - 0.5);
        auc_pairs.push((p, y_te[i]));
    }
    let nl_pmse = pmse_sum / (n_te.max(1) as f64);
    let nl_auc = compute_roc_auc(&auc_pairs);

    let mut top_splits: Vec<(String, f64)> = split_gains.into_iter().collect();
    top_splits.sort_by(|a, b| b.1.total_cmp(&a.1));
    top_splits.truncate(8);

    (nl_pmse, nl_auc, top_splits)
}

fn compute_structural_and_cov_metrics(
    real: &EvalRowSet,
    syn: &EvalRowSet,
    ctx: &AuditContext,
) -> (f64, f64, f64) {
    let c = syn.c;
    let inv_ns = 1.0 / (syn.n.max(1) as f64);
    let mut counts = vec![0usize; c];
    let mut sp_total = 0usize;
    let mut sp_invalid = 0usize;

    for r in 0..syn.n {
        let row_w = &syn.words[r * syn.wpr..(r + 1) * syn.wpr];
        for (wi, &word) in row_w.iter().enumerate() {
            let mut w = word;
            let bc = wi << 6;
            while w != 0 {
                let col = bc + w.trailing_zeros() as usize;
                if col < c {
                    counts[col] += 1;
                }
                w &= w - 1;
            }
        }
        let mut si_hit = None;
        for (si, &sc) in ctx.state_cols.iter().enumerate() {
            if syn.get_bit(r, sc) {
                si_hit = Some(si as u16);
                break;
            }
        }
        let mut pi_hit = None;
        for (pi, &pc) in ctx.puma_cols.iter().enumerate() {
            if syn.get_bit(r, pc) {
                pi_hit = Some(pi as u16);
                break;
            }
        }
        if let (Some(si), Some(pi)) = (si_hit, pi_hit) {
            sp_total += 1;
            if !ctx.valid_sp_pairs.contains(&(si, pi)) {
                sp_invalid += 1;
            }
        }
    }

    let invalid_sp_pct = 100.0 * (sp_invalid as f64) / (sp_total.max(1) as f64);
    let mean_1way_err: f64 = (0..c)
        .map(|col| ((counts[col] as f64) * inv_ns - ctx.true_means[col]).abs())
        .sum::<f64>()
        / (c as f64);

    let k = ctx.active_cov_cols.len();
    let mut rc1 = vec![0.0f64; k];
    let mut rc2 = vec![0.0f64; k * k];
    for r in 0..real.n {
        let mut bits = [0.0f64; 32];
        for i in 0..k {
            if real.get_bit(r, ctx.active_cov_cols[i]) {
                bits[i] = 1.0;
                rc1[i] += 1.0;
            }
        }
        for i in 0..k {
            if bits[i] > 0.0 {
                for j in i + 1..k {
                    rc2[i * k + j] += bits[j];
                }
            }
        }
    }
    let mut sc1 = vec![0.0f64; k];
    let mut sc2 = vec![0.0f64; k * k];
    for r in 0..syn.n {
        let mut bits = [0.0f64; 32];
        for i in 0..k {
            if syn.get_bit(r, ctx.active_cov_cols[i]) {
                bits[i] = 1.0;
                sc1[i] += 1.0;
            }
        }
        for i in 0..k {
            if bits[i] > 0.0 {
                for j in i + 1..k {
                    sc2[i * k + j] += bits[j];
                }
            }
        }
    }
    let inv_nr = 1.0 / (real.n.max(1) as f64);
    let mut sq = 0.0;
    let mut np = 0usize;
    for i in 0..k {
        for j in i + 1..k {
            let r_cov = rc2[i * k + j] * inv_nr - (rc1[i] * inv_nr) * (rc1[j] * inv_nr);
            let s_cov = sc2[i * k + j] * inv_ns - (sc1[i] * inv_ns) * (sc1[j] * inv_ns);
            sq += (r_cov - s_cov).powi(2);
            np += 1;
        }
    }
    let pair_cov_rmse = (sq / (np.max(1) as f64)).sqrt();

    (invalid_sp_pct, mean_1way_err, pair_cov_rmse)
}
