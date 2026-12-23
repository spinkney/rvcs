use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};

use crate::atg::analyze_table_atg;
use crate::audit::{audit_mean_error_ucb, audit_query_exceedance};
use crate::bounds::compute_global_certificate;
use crate::cell::{CellTable, QuantMode, Tier2Config};
use crate::dataset::BitTable;
use crate::joint_opt::{
    ByteCostModel, JointBudgetConfig, JointTreeObjective, pack_joint_budgeted,
};
use crate::partition::{
    CapKCenterConfig, DoobTreeConfig, MinimaxConfig, OtAvgConfig, WorkloadQConfig,
    partition_cap_kcenter, partition_doob_tree, partition_minimax_mwu, partition_ot_avg,
    partition_workload_q,
};
use crate::pums::{PumsConfig, ingest_pums_joined_households, ingest_pums_zip};
use crate::query::{
    build_standard_eval_suite, build_workload_q_experiment, evaluate_queries_against_cells,
    extract_workload_atomic_columns, summarize_by_group,
};
use crate::report::run_full_sweep;
use crate::sketch::compute_weighted_pca_sketch;
use crate::synth::{SynthConfig, generate_population};

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum PackMethod {
    DoobTree,
    OtAvg,
    MinimaxMwu,
    CapKcenter,
    WorkloadQ,
    JointBudget,
}

#[derive(Parser)]
#[command(
    name = "cellpack",
    version,
    about = "Provable summary-only cell compression for wide tabular databases"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand)]
pub enum Commands {
    /// Generate a controllable synthetic block-structured population dataset (.cpkbin).
    Generate {
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long, default_value_t = 1_000_000)]
        rows: usize,
        #[arg(long, default_value_t = 1_024)]
        cols: usize,
        #[arg(long, default_value_t = 20261222)]
        seed: u64,
        #[arg(long, default_value_t = 12)]
        latent_rank: usize,
        #[arg(long, default_value_t = 0.45)]
        noise: f32,
    },
    /// Stream U.S. Census ACS PUMS csv_pus.zip (optionally joined with csv_hus.zip on SERIALNO) into .cpkbin.
    IngestPums {
        #[arg(long)]
        zip: PathBuf,
        #[arg(long)]
        hus_zip: Option<PathBuf>,
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long, default_value_t = 1_500_000)]
        max_rows: usize,
        #[arg(long, default_value_t = 1_024)]
        min_cols: usize,
    },
    /// Compress a .cpkbin table into a summary-only .cells archive with cell sizes >= k_min.
    Pack {
        #[arg(long)]
        input: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long, value_enum, default_value_t = PackMethod::OtAvg)]
        method: PackMethod,
        #[arg(long, default_value_t = 100)]
        k_min: usize,
        #[arg(long)]
        max_cells: Option<usize>,
        #[arg(long, default_value_t = 48)]
        sketch_dim: usize,
        #[arg(long, default_value_t = 8)]
        quant_bits: u8,
        #[arg(long, default_value_t = 0)]
        tier2_rank: usize,
        #[arg(long, default_value_t = 0.8)]
        gamma: f64,
        #[arg(long, default_value_t = false)]
        stratified: bool,
        #[arg(long)]
        byte_budget: Option<usize>,
        #[arg(long, default_value_t = true)]
        sparse_tier2: bool,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Evaluate exact vs. compressed error and deterministic certificates on a .cells file.
    Evaluate {
        #[arg(long)]
        table: PathBuf,
        #[arg(long)]
        cells: PathBuf,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Run rvcs anytime-valid dyadic supermartingale audit on a .cells file.
    Audit {
        #[arg(long)]
        table: PathBuf,
        #[arg(long)]
        cells: PathBuf,
        #[arg(long, default_value_t = 0.02)]
        eps: f64,
        #[arg(long, default_value_t = 5)]
        rho_num: u64,
        #[arg(long, default_value_t = 100)]
        rho_den: u64,
        #[arg(long, default_value_t = 5)]
        alpha_num: u64,
        #[arg(long, default_value_t = 100)]
        alpha_den: u64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Run Arithmetic Tensor Geometry cut-rank and Gaussian cut diagnostics on a .cpkbin table.
    AtgAnalyze {
        #[arg(long)]
        table: PathBuf,
        #[arg(long, default_value_t = 150_000)]
        sample_rows: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Run the full benchmark suite (k_min sweep, allocator head-to-head, Q Pareto, ATG) on a .cpkbin table.
    Sweep {
        #[arg(long)]
        table: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, default_value_t = 48)]
        sketch_dim: usize,
        #[arg(long, default_value_t = 8)]
        quant_bits: u8,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
}

pub fn run(cli: Cli) -> Result<(), String> {
    match cli.command {
        Commands::Generate {
            out,
            rows,
            cols,
            seed,
            latent_rank,
            noise,
        } => {
            let t0 = Instant::now();
            let table = generate_population(&SynthConfig {
                num_rows: rows,
                num_cols: cols,
                seed,
                latent_rank,
                noise_scale: noise,
                ..SynthConfig::default()
            });
            table.save(&out)?;
            println!(
                "Generated {} ({} x {}, {} subsets, {:.2} MB bit-packed) in {:.2}s -> {}",
                table.name,
                table.num_rows,
                table.num_cols,
                table.subsets.len(),
                table.raw_bitpacked_bytes() as f64 / (1024.0 * 1024.0),
                t0.elapsed().as_secs_f64(),
                out.display()
            );
        }
        Commands::IngestPums {
            zip,
            hus_zip,
            out,
            max_rows,
            min_cols,
        } => {
            let t0 = Instant::now();
            let cfg = PumsConfig {
                max_rows,
                target_min_cols: min_cols,
                scan_sample_rows: 120_000,
            };
            let table = match hus_zip {
                Some(hz) => ingest_pums_joined_households(&zip, &hz, &cfg)?,
                None => ingest_pums_zip(&zip, &cfg)?,
            };
            table.save(&out)?;
            println!(
                "Ingested {} ({} x {}, {} subsets, {:.2} MB bit-packed) in {:.2}s -> {}",
                table.name,
                table.num_rows,
                table.num_cols,
                table.subsets.len(),
                table.raw_bitpacked_bytes() as f64 / (1024.0 * 1024.0),
                t0.elapsed().as_secs_f64(),
                out.display()
            );
        }
        Commands::Pack {
            input,
            out,
            method,
            k_min,
            max_cells,
            sketch_dim,
            quant_bits,
            tier2_rank,
            gamma,
            stratified,
            byte_budget,
            sparse_tier2,
            seed,
        } => {
            let table = BitTable::load(&input)?;
            let t0 = Instant::now();
            let qmode = if quant_bits == 0 {
                QuantMode::ExactF32
            } else {
                QuantMode::DyadicBits(quant_bits)
            };
            if matches!(method, PackMethod::JointBudget) {
                let sk = compute_weighted_pca_sketch(&table, sketch_dim, None, 2, seed);
                let budget = byte_budget.unwrap_or(2 * 1024 * 1024);
                let r_cap = if tier2_rank == 0 { 6 } else { tier2_rank };
                let cost_model = if sparse_tier2 {
                    ByteCostModel::PureAwareSparse
                } else {
                    ByteCostModel::Dense
                };
                let (ct, sol) = pack_joint_budgeted(
                    &table,
                    &sk,
                    JointBudgetConfig {
                        k_min,
                        byte_budget: budget,
                        cost_model,
                        objective: JointTreeObjective::MultiOrderHybrid { alpha_2way: 0.6 },
                        r_max: r_cap,
                        quant_mode: qmode,
                    },
                )?;
                let storage = ct
                    .storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes());
                let cert = compute_global_certificate(&ct);
                ct.save(&out)?;
                let summary = serde_json::json!({
                    "elapsed_seconds": t0.elapsed().as_secs_f64(),
                    "joint_solution": sol,
                    "storage": storage,
                    "certificate": cert,
                    "output": out.display().to_string(),
                });
                println!(
                    "{}",
                    serde_json::to_string_pretty(&summary).map_err(|e| format!("json: {e}"))?
                );
                return Ok(());
            }
            let part = match method {
                PackMethod::JointBudget => unreachable!(),
                PackMethod::DoobTree => {
                    let sk = compute_weighted_pca_sketch(&table, sketch_dim, None, 2, seed);
                    partition_doob_tree(
                        &sk,
                        DoobTreeConfig {
                            k_min,
                            max_cells,
                            target_sketch_mse: None,
                        },
                    )
                }
                PackMethod::OtAvg => {
                    let sk = compute_weighted_pca_sketch(&table, sketch_dim, None, 2, seed);
                    partition_ot_avg(
                        &sk,
                        OtAvgConfig {
                            k_min,
                            max_cells,
                            lloyd_iters: 5,
                            dual_iters: 15,
                            seed,
                        },
                    )
                }
                PackMethod::MinimaxMwu => partition_minimax_mwu(
                    &table,
                    MinimaxConfig {
                        k_min,
                        max_cells,
                        mwu_rounds: 5,
                        eta: 1.5,
                        sketch_dim,
                        ot_refine_iters: 0,
                        seed,
                    },
                ),
                PackMethod::CapKcenter => {
                    let sk = compute_weighted_pca_sketch(&table, sketch_dim, None, 2, seed);
                    partition_cap_kcenter(
                        &sk,
                        CapKCenterConfig {
                            k_min,
                            max_cells,
                            power_p: 4.0,
                            outer_iters: 4,
                            dual_iters: 14,
                            seed,
                        },
                    )
                }
                PackMethod::WorkloadQ => {
                    let sk = compute_weighted_pca_sketch(&table, sketch_dim, None, 2, seed);
                    let (q_freq, _, _) = build_workload_q_experiment(&table, 60, 60, seed);
                    let (q_resp, q_w) = extract_workload_atomic_columns(&table, &q_freq);
                    partition_workload_q(
                        &sk,
                        &q_resp,
                        &q_w,
                        WorkloadQConfig {
                            k_min,
                            max_cells,
                            gamma,
                            stratified,
                            ot_refine_iters: 0,
                            seed,
                        },
                    )
                }
            };
            let ct = CellTable::build_from_partition(
                &table,
                part.diagnostics.method.clone(),
                k_min,
                &part.cells,
                qmode,
                Tier2Config {
                    max_rank: tier2_rank,
                    spectral_trigger: 0.0,
                },
            )?;
            let storage =
                ct.storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes());
            let cert = compute_global_certificate(&ct);
            ct.save(&out)?;
            let summary = serde_json::json!({
                "elapsed_seconds": t0.elapsed().as_secs_f64(),
                "partition": part.diagnostics,
                "storage": storage,
                "certificate": cert,
                "output": out.display().to_string(),
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&summary).map_err(|e| format!("json: {e}"))?
            );
        }
        Commands::Evaluate { table, cells, seed } => {
            let tbl = BitTable::load(&table)?;
            let ct = CellTable::load(&cells)?;
            let suite = build_standard_eval_suite(&tbl, seed);
            let res = evaluate_queries_against_cells(&tbl, &ct, &suite, None);
            let groups = summarize_by_group(&res);
            let cert = compute_global_certificate(&ct);
            let out = serde_json::json!({
                "global_certificate": cert,
                "groups": groups,
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&out).map_err(|e| format!("json: {e}"))?
            );
        }
        Commands::Audit {
            table,
            cells,
            eps,
            rho_num,
            rho_den,
            alpha_num,
            alpha_den,
            seed,
        } => {
            let tbl = BitTable::load(&table)?;
            let ct = CellTable::load(&cells)?;
            let suite = build_standard_eval_suite(&tbl, seed);
            let res = evaluate_queries_against_cells(&tbl, &ct, &suite, None);
            let use_t2 = ct.cells.iter().any(|c| c.tier2.is_some());
            let exc = audit_query_exceedance(
                &res,
                use_t2,
                eps,
                rho_num,
                rho_den,
                alpha_num,
                alpha_den,
            )?;
            let ucb = audit_mean_error_ucb(&res, use_t2, (alpha_num as f64) / (alpha_den as f64));
            let out = serde_json::json!({
                "exceedance_audit": exc,
                "mean_ucb_audit": ucb,
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&out).map_err(|e| format!("json: {e}"))?
            );
        }
        Commands::AtgAnalyze {
            table,
            sample_rows,
            seed,
        } => {
            let tbl = BitTable::load(&table)?;
            let rep = analyze_table_atg(&tbl, &[100, 250, 500, 1000, 2500, 5000], Some(sample_rows), seed);
            println!(
                "{}",
                serde_json::to_string_pretty(&rep).map_err(|e| format!("json: {e}"))?
            );
        }
        Commands::Sweep {
            table,
            out_dir,
            sketch_dim,
            quant_bits,
            seed,
        } => {
            let tbl = BitTable::load(&table)?;
            let rep = run_full_sweep(&tbl, &out_dir, sketch_dim, quant_bits, seed)?;
            println!(
                "Sweep complete for {}. Wrote reports to {}",
                rep.dataset_name,
                out_dir.display()
            );
        }
    }
    Ok(())
}
