use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use crate::dataset::{BitTable, ColumnMeta, SubsetMeta, TargetMeta};

#[derive(Debug, Clone)]
pub struct SynthConfig {
    pub num_rows: usize,
    pub num_cols: usize,
    pub seed: u64,
    pub latent_rank: usize,
    pub noise_scale: f32,
    pub atg_triple_states: usize,
    pub high_rank_noise_cols: usize,
}

impl Default for SynthConfig {
    fn default() -> Self {
        Self {
            num_rows: 1_000_000,
            num_cols: 1_024,
            seed: 20261222,
            latent_rank: 12,
            noise_scale: 0.45,
            atg_triple_states: 16,
            high_rank_noise_cols: 64,
        }
    }
}

const US_STATES: [&str; 50] = [
    "CA", "TX", "FL", "NY", "PA", "IL", "OH", "GA", "NC", "MI", "NJ", "VA", "WA", "AZ", "MA",
    "TN", "IN", "MD", "MO", "WI", "CO", "MN", "SC", "AL", "LA", "KY", "OR", "OK", "CT", "UT",
    "IA", "NV", "AR", "MS", "KS", "NM", "NE", "ID", "WV", "HI", "NH", "ME", "MT", "RI", "DE",
    "SD", "ND", "AK", "VT", "WY",
];

fn sample_normal(rng: &mut ChaCha8Rng) -> f32 {
    let u1: f32 = rng.gen_range(1e-7f32..1.0f32);
    let u2: f32 = rng.gen_range(0.0f32..1.0f32);
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Generate a realistic block-structured population dataset with controllable latent rank,
/// multi-way ATG couplings, demographics, attitudinal surveys, and sparse purchases.
pub fn generate_population(cfg: &SynthConfig) -> BitTable {
    assert!(cfg.num_cols >= 16, "num_cols must be at least 16");
    let c = cfg.num_cols;

    // Partition columns into 6 semantic subsets. Exact 64/256/256/256/128/64 split when c == 1024.
    let (b0, b1, b2, b3, b4, b5) = if c == 1024 {
        (64, 256, 256, 256, 128, 64)
    } else {
        let s0 = (c / 16).max(4);
        let s1 = (c / 4).max(3);
        let s2 = (c / 4).max(3);
        let s3 = (c / 4).max(3);
        let s4 = (c / 8).max(2);
        let used = s0 + s1 + s2 + s3 + s4;
        let s5 = c.saturating_sub(used);
        if used > c {
            // Small test table fallback
            let base = c / 6;
            let rem = c - 6 * base;
            (base + rem, base, base, base, base, base)
        } else {
            (s0, s1, s2, s3, s4, s5)
        }
    };

    let sizes = [b0, b1, b2, b3, b4, b5];
    let names = [
        (
            "demographics_geo",
            "State, urbanicity, age bracket, income bracket (name & street address excluded)",
        ),
        (
            "attitudes_core",
            "Core attitudinal survey items driven by latent lifestyle factors",
        ),
        (
            "attitudes_extended",
            "Extended survey battery coupled to core attitudes plus local subfactors",
        ),
        (
            "purchase_behavior",
            "Sparse retail/media purchase indicators driven by demographics and attitudes",
        ),
        (
            "atg_multiway",
            "3-way shared-index coupling with demographics & attitudes plus higher-rank tail",
        ),
        (
            "rare_tail",
            "Low-prevalence (0.5%-5%) niche demographic-attitude intersections",
        ),
    ];

    let mut subsets = Vec::with_capacity(6);
    let mut columns = Vec::with_capacity(c);
    let mut offset = 0usize;
    for (sid, (&len, &(sname, sdesc))) in sizes.iter().zip(names.iter()).enumerate() {
        subsets.push(SubsetMeta {
            id: sid,
            name: sname.to_string(),
            description: sdesc.to_string(),
            col_start: offset,
            col_end: offset + len,
        });
        for local_j in 0..len {
            let (col_name, raw_attr, raw_val) = match sid {
                0 => {
                    if len >= 64 {
                        if local_j < 50 {
                            (
                                format!("state_{}", US_STATES[local_j]),
                                "state".to_string(),
                                US_STATES[local_j].to_string(),
                            )
                        } else if local_j < 53 {
                            let u = ["urban", "suburban", "rural"][local_j - 50];
                            (format!("geo_{u}"), "urbanicity".to_string(), u.to_string())
                        } else if local_j < 59 {
                            let a = ["18_24", "25_34", "35_44", "45_54", "55_64", "65_plus"]
                                [local_j - 53];
                            (format!("age_{a}"), "age_bracket".to_string(), a.to_string())
                        } else {
                            let inc = ["lt35k", "35_65k", "65_100k", "100_175k", "175k_plus"]
                                [local_j - 59];
                            (
                                format!("inc_{inc}"),
                                "income_bracket".to_string(),
                                inc.to_string(),
                            )
                        }
                    } else {
                        (
                            format!("demo_{local_j}"),
                            "demographics".to_string(),
                            format!("v{local_j}"),
                        )
                    }
                }
                1 => (
                    format!("att_core_{local_j:03}"),
                    format!("survey_core_{}", local_j / 4),
                    format!("ge_{}", (local_j % 4) + 2),
                ),
                2 => (
                    format!("att_ext_{local_j:03}"),
                    format!("survey_ext_{}", local_j / 4),
                    format!("ge_{}", (local_j % 4) + 2),
                ),
                3 => (
                    format!("purch_{local_j:03}"),
                    format!("sku_cat_{local_j}"),
                    "bought".to_string(),
                ),
                4 => (
                    format!("atg_{local_j:03}"),
                    if local_j < len / 2 {
                        "triple_shared".to_string()
                    } else {
                        "high_rank_tail".to_string()
                    },
                    format!("bit_{local_j}"),
                ),
                _ => (
                    format!("rare_{local_j:03}"),
                    "niche_segment".to_string(),
                    format!("seg_{local_j}"),
                ),
            };
            columns.push(ColumnMeta {
                id: offset + local_j,
                name: col_name,
                subset_id: sid,
                raw_attribute: raw_attr,
                raw_value: raw_val,
            });
        }
        offset += len;
    }

    // Build deterministic factor loadings shared across all rows.
    let mut meta_rng = ChaCha8Rng::seed_from_u64(cfg.seed ^ 0x9E37_79B9_7F4A_7C15);
    let r = cfg.latent_rank.max(4);
    let r_ext = 8usize;
    let r_purch = 6usize;
    let total_r = r + r_ext + r_purch;

    // Zipf cumulative distribution over states (up to 50).
    let n_states = if b0 >= 64 { 50 } else { (b0 / 2).max(2) };
    let mut state_cdf = Vec::with_capacity(n_states);
    let mut sum_w = 0.0f64;
    for s in 0..n_states {
        sum_w += 1.0 / ((s as f64 + 1.5).powf(0.85));
        state_cdf.push(sum_w);
    }
    for v in &mut state_cdf {
        *v /= sum_w;
    }

    // State -> latent shift vectors (gives strong realistic geo-attitude coupling).
    let mut state_shifts = vec![vec![0.0f32; r]; n_states];
    for s in 0..n_states {
        let region_phase = (s % 4) as f32;
        for f in 0..r {
            state_shifts[s][f] =
                0.45 * ((region_phase * 0.9 + f as f32 * 0.7).sin()) + 0.25 * sample_normal(&mut meta_rng);
        }
    }

    // Archetype centroids (16 discrete archetypes that simultaneously couple B0, B1, B4).
    let n_arch = cfg.atg_triple_states.max(2);
    let mut arch_centers = vec![vec![0.0f32; r]; n_arch];
    for a in 0..n_arch {
        for f in 0..r {
            let bit = ((a >> (f % 4)) & 1) as f32 * 2.0 - 1.0;
            arch_centers[a][f] = 0.9 * bit + 0.35 * sample_normal(&mut meta_rng);
        }
    }

    // Column factor loadings and thresholds for subsets B1..B5.
    let mut loadings = vec![vec![0.0f32; total_r]; c];
    let mut thresholds = vec![0.0f32; c];
    let mut col_noise = vec![cfg.noise_scale; c];
    let mut col_arch_mask = vec![0usize; c];

    for col in &columns {
        let j = col.id;
        let sid = col.subset_id;
        let local_j = j - subsets[sid].col_start;
        match sid {
            1 => {
                // Core attitudes: strongly driven by first r factors + discrete archetype.
                let primary = local_j % r;
                let secondary = (local_j * 7 + 3) % r;
                loadings[j][primary] = 1.15 * if local_j % 2 == 0 { 1.0 } else { -1.0 };
                loadings[j][secondary] = 0.65 * sample_normal(&mut meta_rng).clamp(-1.5, 1.5);
                for f in 0..r {
                    loadings[j][f] += 0.18 * sample_normal(&mut meta_rng);
                }
                thresholds[j] = ((local_j % 4) as f32 - 1.5) * 0.65 + 0.2 * sample_normal(&mut meta_rng);
                col_noise[j] = cfg.noise_scale;
            }
            2 => {
                // Extended attitudes: core factors + local r_ext factors.
                let primary = (local_j * 3 + 1) % r;
                let ext_f = r + (local_j % r_ext);
                loadings[j][primary] = 0.85 * if local_j % 3 == 0 { -1.0 } else { 1.0 };
                loadings[j][ext_f] = 0.95 * if local_j % 2 == 0 { 1.0 } else { -1.0 };
                for f in 0..r {
                    loadings[j][f] += 0.12 * sample_normal(&mut meta_rng);
                }
                thresholds[j] = ((local_j % 4) as f32 - 1.5) * 0.6;
                col_noise[j] = cfg.noise_scale * 1.05;
            }
            3 => {
                // Purchase behavior: sparse (prevalence 3%..45%), coupled to income/core + purchase subfactors.
                let primary = local_j % r;
                let p_f = r + r_ext + (local_j % r_purch);
                loadings[j][primary] = 0.75 * if local_j % 2 == 0 { 1.0 } else { -1.0 };
                loadings[j][p_f] = 0.85;
                for f in 0..4.min(r) {
                    loadings[j][f] += 0.2 * sample_normal(&mut meta_rng);
                }
                // Higher threshold => sparser Zipf purchase rate.
                let rank_frac = (local_j as f32) / (b3.max(1) as f32);
                thresholds[j] = 0.2 + 2.1 * rank_frac;
                col_noise[j] = cfg.noise_scale * 1.1;
            }
            4 => {
                // ATG multi-way block: first half encodes 3-way shared index with B0 and B1;
                // second half has higher-rank noise / idiosyncratic bits.
                let half = b4 / 2;
                if local_j < half {
                    col_arch_mask[j] = (local_j % n_arch).max(1);
                    thresholds[j] = 0.0;
                    col_noise[j] = cfg.noise_scale * 0.35;
                } else {
                    let f_a = local_j % total_r;
                    let f_b = (local_j * 5 + 2) % total_r;
                    loadings[j][f_a] = 0.45;
                    loadings[j][f_b] = -0.35;
                    thresholds[j] = 0.3 * sample_normal(&mut meta_rng);
                    // Higher idiosyncratic noise to create genuine high-rank cut tail.
                    col_noise[j] = if local_j - half < cfg.high_rank_noise_cols {
                        1.45
                    } else {
                        cfg.noise_scale * 1.2
                    };
                }
            }
            5 => {
                // Rare tail: 0.5% to 5% prevalence.
                let f0 = local_j % r;
                let f1 = (local_j * 5 + 1) % r;
                loadings[j][f0] = 1.0;
                loadings[j][f1] = 0.85;
                let frac = (local_j as f32) / (b5.max(1) as f32);
                thresholds[j] = 2.0 + 1.25 * frac;
                col_noise[j] = cfg.noise_scale * 0.9;
            }
            _ => {}
        }
    }

    let target_meta = vec![
        TargetMeta {
            id: 0,
            name: "annual_spend_norm".to_string(),
            min_val: 0.0,
            max_val: 1.0,
        },
        TargetMeta {
            id: 1,
            name: "engagement_score".to_string(),
            min_val: 0.0,
            max_val: 1.0,
        },
    ];

    let mut table = BitTable::new(
        format!("synth_{}x{}", cfg.num_rows, cfg.num_cols),
        cfg.num_rows,
        columns,
        subsets,
        vec!["full_name".to_string(), "street_address".to_string()],
        target_meta,
    );

    let wpr = table.words_per_row;
    let block_rows = 4096usize;
    let num_blocks = cfg.num_rows.div_ceil(block_rows);

    let block_results: Vec<(usize, Vec<u64>, Vec<f32>, Vec<f32>)> = (0..num_blocks)
        .into_par_iter()
        .map(|blk| {
            let r_start = blk * block_rows;
            let r_end = ((blk + 1) * block_rows).min(cfg.num_rows);
            let n_local = r_end - r_start;
            let mut rng = ChaCha8Rng::seed_from_u64(
                cfg.seed.wrapping_add((blk as u64).wrapping_mul(0x517C_C1B7_2722_0A95)),
            );
            let mut words = vec![0u64; n_local * wpr];
            let mut t0 = vec![0.0f32; n_local];
            let mut t1 = vec![0.0f32; n_local];
            let mut z = vec![0.0f32; total_r];

            for local_i in 0..n_local {
                let row_words = &mut words[local_i * wpr..(local_i + 1) * wpr];

                // 1. Sample state from Zipf CDF.
                let u_state: f64 = rng.gen_range(0.0..1.0);
                let state = state_cdf
                    .binary_search_by(|p| p.partial_cmp(&u_state).unwrap())
                    .unwrap_or_else(|idx| idx.min(n_states - 1));

                // 2. Sample discrete 3-way archetype correlated with state region.
                let base_arch = (state % 4) * (n_arch / 4).max(1);
                let arch = if rng.gen_bool(0.75) {
                    (base_arch + rng.gen_range(0..(n_arch / 4).max(1))) % n_arch
                } else {
                    rng.gen_range(0..n_arch)
                };

                // 3. Urbanicity, age, income correlated with state & archetype.
                let urban = ((arch + state) % 3) as usize;
                let age_bin = (((arch >> 1) + rng.gen_range(0..3)) % 6) as usize;
                let inc_latent = 0.6 * (2 - urban) as f32
                    + 0.35 * (age_bin.min(4) as f32 - 2.0)
                    + 0.4 * ((arch & 3) as f32 - 1.5)
                    + sample_normal(&mut rng) * 0.7;
                let inc_bin = if inc_latent < -0.9 {
                    0
                } else if inc_latent < -0.15 {
                    1
                } else if inc_latent < 0.65 {
                    2
                } else if inc_latent < 1.45 {
                    3
                } else {
                    4
                };

                // Encode B0 demographics_geo.
                if b0 >= 64 {
                    set_word_bit(row_words, state);
                    set_word_bit(row_words, 50 + urban);
                    set_word_bit(row_words, 53 + age_bin);
                    set_word_bit(row_words, 59 + inc_bin);
                } else {
                    set_word_bit(row_words, state % b0);
                    set_word_bit(row_words, (n_states + urban) % b0);
                    set_word_bit(row_words, (n_states + 1 + age_bin) % b0);
                    set_word_bit(row_words, (b0 - 1).min(n_states + 2 + inc_bin));
                }

                // 4. Sample continuous latent vector z = arch_center + state_shift + demographic + noise.
                for f in 0..r {
                    let dem = match f {
                        0 => (inc_bin as f32 - 2.0) * 0.65,
                        1 => (age_bin as f32 - 2.5) * 0.55,
                        2 => (1.0 - urban as f32) * 0.7,
                        _ => 0.0,
                    };
                    z[f] = arch_centers[arch][f]
                        + 0.5 * state_shifts[state][f]
                        + dem
                        + 0.45 * sample_normal(&mut rng);
                }
                for f in r..total_r {
                    z[f] = 0.4 * z[f % r] + 0.85 * sample_normal(&mut rng);
                }

                // 5. Generate binary indicators for B1..B5.
                let mut purch_count = 0u32;
                let mut att_sum = 0u32;
                for j in b0..c {
                    let sid = table.columns[j].subset_id;
                    let on = if sid == 4 && col_arch_mask[j] != 0 {
                        // 3-way shared index bit (cleanly tracks archetype & income/attitude interaction)
                        let local_j = j - table.subsets[4].col_start;
                        let target_bit = if local_j < n_arch {
                            arch == local_j
                        } else if local_j < 2 * n_arch {
                            (arch ^ (inc_bin & 3)) == (local_j - n_arch)
                        } else {
                            ((arch & col_arch_mask[j]).count_ones() % 2) == 1
                        };
                        let flip_prob = (col_noise[j] * 0.12).clamp(0.0, 0.25) as f64;
                        target_bit ^ rng.gen_bool(flip_prob)
                    } else {
                        let mut score = 0.0f32;
                        let ld = &loadings[j];
                        for f in 0..total_r {
                            score += ld[f] * z[f];
                        }
                        if sid == 3 {
                            score += 0.35 * (inc_bin as f32 - 2.0);
                        }
                        score + col_noise[j] * sample_normal(&mut rng) > thresholds[j]
                    };

                    if on {
                        set_word_bit(row_words, j);
                        if sid == 3 {
                            purch_count += 1;
                        } else if sid == 1 {
                            att_sum += 1;
                        }
                    }
                }

                // 6. Continuous targets in [0, 1].
                let spend_raw = 0.6 * (inc_bin as f32 - 2.0)
                    + 2.2 * (purch_count as f32 / b3.max(1) as f32 - 0.15)
                    + 0.25 * z[0]
                    + 0.2 * sample_normal(&mut rng);
                t0[local_i] = sigmoid(spend_raw);
                let eng_raw = 2.0 * (att_sum as f32 / b1.max(1) as f32 - 0.5)
                    + 0.3 * z[1]
                    + 0.15 * sample_normal(&mut rng);
                t1[local_i] = sigmoid(eng_raw);
            }

            (r_start, words, t0, t1)
        })
        .collect();

    for (r_start, words, t0, t1) in block_results {
        let n_local = t0.len();
        let word_off = r_start * wpr;
        table.words[word_off..word_off + words.len()].copy_from_slice(&words);
        table.targets[0][r_start..r_start + n_local].copy_from_slice(&t0);
        table.targets[1][r_start..r_start + n_local].copy_from_slice(&t1);
    }

    table
}

/// Generate an exact 3-subset diagonal shared-index table D_{0,1,2}(d) for ATG unit verification.
pub fn generate_triple_shared_index_table(d: usize, copies_per_state: usize) -> BitTable {
    let num_rows = d * copies_per_state;
    let mut subsets = Vec::with_capacity(3);
    let mut columns = Vec::with_capacity(3 * d);
    for s in 0..3 {
        subsets.push(SubsetMeta {
            id: s,
            name: format!("vertex_{s}"),
            description: format!("Triangle vertex {s} sharing d={d} index"),
            col_start: s * d,
            col_end: (s + 1) * d,
        });
        for v in 0..d {
            columns.push(ColumnMeta {
                id: s * d + v,
                name: format!("v{s}_state_{v}"),
                subset_id: s,
                raw_attribute: format!("vertex_{s}"),
                raw_value: format!("{v}"),
            });
        }
    }
    let mut table = BitTable::new(
        format!("atg_triangle_d{d}"),
        num_rows,
        columns,
        subsets,
        vec![],
        vec![],
    );
    let mut row = 0;
    for state in 0..d {
        for _ in 0..copies_per_state {
            table.set_bit(row, state);
            table.set_bit(row, d + state);
            table.set_bit(row, 2 * d + state);
            row += 1;
        }
    }
    table
}

/// Generate an exact K-way even-parity tensor P_par^(K) on {0, 1}^K (K subsets, 2 one-hot bits each),
/// where every 2-way cut rank and unconstrained C/R CP rank is 2 while exact simplex CP rank is 2^(K-1).
pub fn generate_kway_parity_table(k_modes: usize, copies_per_state: usize) -> BitTable {
    assert!(k_modes >= 2 && k_modes <= 16, "k_modes must be in 2..=16");
    let num_even = 1usize << (k_modes - 1);
    let num_rows = num_even * copies_per_state;
    let mut subsets = Vec::with_capacity(k_modes);
    let mut columns = Vec::with_capacity(2 * k_modes);
    for s in 0..k_modes {
        subsets.push(SubsetMeta {
            id: s,
            name: format!("mode_{s}"),
            description: format!("K-way parity mode {s}"),
            col_start: 2 * s,
            col_end: 2 * s + 2,
        });
        for v in 0..2 {
            columns.push(ColumnMeta {
                id: 2 * s + v,
                name: format!("m{s}_b{v}"),
                subset_id: s,
                raw_attribute: format!("mode_{s}"),
                raw_value: format!("{v}"),
            });
        }
    }
    let mut table = BitTable::new(
        format!("parity_k{k_modes}"),
        num_rows,
        columns,
        subsets,
        vec![],
        vec![],
    );
    let mut row = 0usize;
    for mask in 0..(1usize << k_modes) {
        if mask.count_ones() % 2 != 0 {
            continue;
        }
        for _ in 0..copies_per_state {
            for s in 0..k_modes {
                let bit = (mask >> s) & 1;
                table.set_bit(row, 2 * s + bit);
            }
            row += 1;
        }
    }
    table
}

/// Generate an exact non-uniform K-way diagonal table sum_{j=0}^{d-1} p_j delta_{(j,...,j)}
/// with exact row counts `state_counts[j]` (testing Theorem 1.1 sub-threshold dilution even when d <= N/k_min).
pub fn generate_nonuniform_kway_diagonal_table(k_modes: usize, state_counts: &[usize]) -> BitTable {
    assert!(k_modes >= 2 && !state_counts.is_empty());
    let d = state_counts.len();
    let num_rows: usize = state_counts.iter().sum();
    let mut subsets = Vec::with_capacity(k_modes);
    let mut columns = Vec::with_capacity(k_modes * d);
    for s in 0..k_modes {
        subsets.push(SubsetMeta {
            id: s,
            name: format!("diag_mode_{s}"),
            description: format!("K-way diagonal mode {s}"),
            col_start: s * d,
            col_end: (s + 1) * d,
        });
        for v in 0..d {
            columns.push(ColumnMeta {
                id: s * d + v,
                name: format!("d{s}_s{v}"),
                subset_id: s,
                raw_attribute: format!("diag_mode_{s}"),
                raw_value: format!("{v}"),
            });
        }
    }
    let mut table = BitTable::new(
        format!("nonunif_diag_k{k_modes}_d{d}"),
        num_rows,
        columns,
        subsets,
        vec![],
        vec![],
    );
    let mut row = 0usize;
    for (state, &cnt) in state_counts.iter().enumerate() {
        for _ in 0..cnt {
            for s in 0..k_modes {
                table.set_bit(row, s * d + state);
            }
            row += 1;
        }
    }
    table
}

/// Generate the Theorem 3.2(2) tightness block population with analytically known mutual information:
/// - Subset 0 (`q_block`): `shared_bits` copies of latent U_shared + `q_noise_bits` independent Q-only bits E_Q,
///   so `H(Y_Q) = shared_bits + q_noise_bits`, `I(Y_Q; X_{\bar{S}}) = shared_bits`, `H(Y_Q | X_{\bar{S}}) = q_noise_bits`.
/// - Subset 1 (`sbar_shared`): `shared_bits` copies of U_shared (each optionally replicated `replicates` times).
/// - Subset 2 (`sbar_orth`): `orth_bits` independent non-Q latent bits U_orth (`I(Y_Q; X_B) = 0`, `H(X_B) = orth_bits`).
pub fn generate_pareto_q_block_table(
    num_rows: usize,
    shared_bits: usize,
    q_noise_bits: usize,
    orth_bits: usize,
    replicates: usize,
    seed: u64,
) -> BitTable {
    assert!(shared_bits <= 12 && q_noise_bits <= 12 && orth_bits <= 12);
    let rep = replicates.max(1);
    let n_q = (shared_bits + q_noise_bits).max(1);
    let n_sh = shared_bits.max(1) * rep;
    let n_orth = orth_bits.max(1) * rep;
    let total_cols = n_q + n_sh + n_orth;

    let subsets = vec![
        SubsetMeta {
            id: 0,
            name: "q_block".to_string(),
            description: "Q atomic columns (shared latent bits + independent Q-noise bits)"
                .to_string(),
            col_start: 0,
            col_end: n_q,
        },
        SubsetMeta {
            id: 1,
            name: "sbar_shared".to_string(),
            description: "Non-Q attributes coupled to Q via U_shared".to_string(),
            col_start: n_q,
            col_end: n_q + n_sh,
        },
        SubsetMeta {
            id: 2,
            name: "sbar_orth".to_string(),
            description: "Non-Q attributes orthogonal to Q (U_orth)".to_string(),
            col_start: n_q + n_sh,
            col_end: total_cols,
        },
    ];

    let mut columns = Vec::with_capacity(total_cols);
    for j in 0..n_q {
        columns.push(ColumnMeta {
            id: j,
            name: if j < shared_bits {
                format!("q_shared_{j}")
            } else {
                format!("q_noise_{}", j - shared_bits)
            },
            subset_id: 0,
            raw_attribute: format!("q_bit_{j}"),
            raw_value: "1".to_string(),
        });
    }
    for j in 0..n_sh {
        columns.push(ColumnMeta {
            id: n_q + j,
            name: format!("sbar_sh_{j}"),
            subset_id: 1,
            raw_attribute: format!("sh_{j}"),
            raw_value: "1".to_string(),
        });
    }
    for j in 0..n_orth {
        columns.push(ColumnMeta {
            id: n_q + n_sh + j,
            name: format!("sbar_orth_{j}"),
            subset_id: 2,
            raw_attribute: format!("orth_{j}"),
            raw_value: "1".to_string(),
        });
    }

    let mut table = BitTable::new(
        format!("pareto_q_sh{shared_bits}_qn{q_noise_bits}_or{orth_bits}"),
        num_rows,
        columns,
        subsets,
        vec![],
        vec![],
    );
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    for r in 0..num_rows {
        let u_sh: u32 = rng.r#gen();
        let e_q: u32 = rng.r#gen();
        let u_or: u32 = rng.r#gen();

        for b in 0..shared_bits {
            if ((u_sh >> b) & 1) == 1 {
                table.set_bit(r, b);
            }
        }
        for b in 0..q_noise_bits {
            if ((e_q >> b) & 1) == 1 {
                table.set_bit(r, shared_bits + b);
            }
        }
        if shared_bits > 0 {
            for rep_i in 0..rep {
                for b in 0..shared_bits {
                    if ((u_sh >> b) & 1) == 1 {
                        table.set_bit(r, n_q + rep_i * shared_bits + b);
                    }
                }
            }
        }
        if orth_bits > 0 {
            for rep_i in 0..rep {
                for b in 0..orth_bits {
                    if ((u_or >> b) & 1) == 1 {
                        table.set_bit(r, n_q + n_sh + rep_i * orth_bits + b);
                    }
                }
            }
        }
    }
    table
}

/// Exact uniform-grid version of `generate_pareto_q_block_table` (zero finite-sample sampling noise):
/// enumerates all `2^(shared_bits + q_noise_bits + orth_bits)` states with `copies_per_state` rows each,
/// achieving exact `I(Y_Q; X_{\bar{S}}) = shared_bits`, `H(Y_Q | X_{\bar{S}}) = q_noise_bits`,
/// `H(X_B) = orth_bits`, and `I(Y_Q; X_B) = 0`.
pub fn generate_pareto_q_block_table_exact(
    shared_bits: usize,
    q_noise_bits: usize,
    orth_bits: usize,
    replicates: usize,
    copies_per_state: usize,
) -> BitTable {
    let total_bits = shared_bits + q_noise_bits + orth_bits;
    assert!(total_bits <= 16, "exact grid supports total_bits <= 16");
    let num_states = 1usize << total_bits;
    let num_rows = num_states * copies_per_state;
    let rep = replicates.max(1);
    let n_q = (shared_bits + q_noise_bits).max(1);
    let n_sh = shared_bits.max(1) * rep;
    let n_orth = orth_bits.max(1) * rep;
    let total_cols = n_q + n_sh + n_orth;

    let subsets = vec![
        SubsetMeta {
            id: 0,
            name: "q_block".to_string(),
            description: "Q atomic columns (shared latent bits + independent Q-noise bits)"
                .to_string(),
            col_start: 0,
            col_end: n_q,
        },
        SubsetMeta {
            id: 1,
            name: "sbar_shared".to_string(),
            description: "Non-Q attributes coupled to Q via U_shared".to_string(),
            col_start: n_q,
            col_end: n_q + n_sh,
        },
        SubsetMeta {
            id: 2,
            name: "sbar_orth".to_string(),
            description: "Non-Q attributes orthogonal to Q (U_orth)".to_string(),
            col_start: n_q + n_sh,
            col_end: total_cols,
        },
    ];
    let mut columns = Vec::with_capacity(total_cols);
    for j in 0..n_q {
        columns.push(ColumnMeta {
            id: j,
            name: if j < shared_bits {
                format!("q_shared_{j}")
            } else {
                format!("q_noise_{}", j - shared_bits)
            },
            subset_id: 0,
            raw_attribute: format!("q_bit_{j}"),
            raw_value: "1".to_string(),
        });
    }
    for j in 0..n_sh {
        columns.push(ColumnMeta {
            id: n_q + j,
            name: format!("sbar_sh_{j}"),
            subset_id: 1,
            raw_attribute: format!("sh_{j}"),
            raw_value: "1".to_string(),
        });
    }
    for j in 0..n_orth {
        columns.push(ColumnMeta {
            id: n_q + n_sh + j,
            name: format!("sbar_orth_{j}"),
            subset_id: 2,
            raw_attribute: format!("orth_{j}"),
            raw_value: "1".to_string(),
        });
    }

    let mut table = BitTable::new(
        format!("pareto_q_exact_sh{shared_bits}_qn{q_noise_bits}_or{orth_bits}"),
        num_rows,
        columns,
        subsets,
        vec![],
        vec![],
    );
    let mut row = 0usize;
    for state in 0..num_states {
        let u_sh = state & ((1usize << shared_bits) - 1);
        let e_q = (state >> shared_bits) & ((1usize << q_noise_bits) - 1);
        let u_or = (state >> (shared_bits + q_noise_bits)) & ((1usize << orth_bits) - 1);
        for _ in 0..copies_per_state {
            for b in 0..shared_bits {
                if ((u_sh >> b) & 1) == 1 {
                    table.set_bit(row, b);
                }
            }
            for b in 0..q_noise_bits {
                if ((e_q >> b) & 1) == 1 {
                    table.set_bit(row, shared_bits + b);
                }
            }
            if shared_bits > 0 {
                for rep_i in 0..rep {
                    for b in 0..shared_bits {
                        if ((u_sh >> b) & 1) == 1 {
                            table.set_bit(row, n_q + rep_i * shared_bits + b);
                        }
                    }
                }
            }
            if orth_bits > 0 {
                for rep_i in 0..rep {
                    for b in 0..orth_bits {
                        if ((u_or >> b) & 1) == 1 {
                            table.set_bit(row, n_q + n_sh + rep_i * orth_bits + b);
                        }
                    }
                }
            }
            row += 1;
        }
    }
    table
}

#[inline]
fn set_word_bit(row_words: &mut [u64], col: usize) {
    row_words[col >> 6] |= 1u64 << (col & 63);
}
