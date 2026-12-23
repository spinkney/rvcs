use num_traits::ToPrimitive;
use rvcs::martingales::{Mixture, RiskTest};
use rvcs::rational::rat_frac;
use serde::{Deserialize, Serialize};

use crate::query::QueryEvalResult;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExceedanceAuditReport {
    pub eps_threshold: f64,
    pub violation_rate_tolerance: String,
    pub alpha: String,
    pub trials: u64,
    pub violations: u64,
    pub empirical_violation_rate: f64,
    pub decision: String,
    pub accepted_at: Option<u64>,
    pub rejected_at: Option<u64>,
    pub accept_capital: f64,
    pub reject_capital: f64,
    pub witness_query_names: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeanBettingReport {
    pub trials: usize,
    pub alpha: f64,
    pub empirical_mean_error: f64,
    pub empirical_max_error: f64,
    /// Anytime-valid (1 - alpha) upper confidence bound on E[|q_hat - q|] via Waudby-Smith & Ramdas betting.
    pub anytime_valid_mean_ucb: f64,
}

/// Run `rvcs`'s exact rational dyadic supermartingale (`rvcs::martingales::RiskTest`) over a stream
/// of evaluated queries to certify `P(|q_hat - q| > eps_threshold) < rho_num / rho_den` at error budget `alpha`.
pub fn audit_query_exceedance(
    results: &[QueryEvalResult],
    use_tier2_when_available: bool,
    eps_threshold: f64,
    rho_num: u64,
    rho_den: u64,
    alpha_num: u64,
    alpha_den: u64,
) -> Result<ExceedanceAuditReport, String> {
    let rho = rat_frac(rho_num, rho_den);
    let alpha = rat_frac(alpha_num, alpha_den);
    let mut test = RiskTest::with_mixture(rho, alpha, Mixture::Dyadic)
        .map_err(|e| format!("init RiskTest: {e}"))?;

    let mut witnesses = Vec::new();
    for r in results {
        let err = if use_tier2_when_available {
            r.tier2_abs_err.unwrap_or(r.tier1_abs_err)
        } else {
            r.tier1_abs_err
        };
        let loss = u8::from(err > eps_threshold);
        if loss == 1 && witnesses.len() < 10 {
            witnesses.push(format!("{} (err={:.5})", r.name, err));
        }
        test.update(loss)
            .map_err(|e| format!("RiskTest update: {e}"))?;
    }

    let decision = if test.crossed_at.is_some() {
        "accepted: violation rate provably below tolerance"
    } else if test.rejected_at.is_some() {
        "rejected: violation rate exceeds tolerance"
    } else {
        "inconclusive: more query trials needed"
    };

    Ok(ExceedanceAuditReport {
        eps_threshold,
        violation_rate_tolerance: format!("{rho_num}/{rho_den}"),
        alpha: format!("{alpha_num}/{alpha_den}"),
        trials: test.n,
        violations: test.losses,
        empirical_violation_rate: (test.losses as f64) / (test.n.max(1) as f64),
        decision: decision.to_string(),
        accepted_at: test.crossed_at,
        rejected_at: test.rejected_at,
        accept_capital: test.capital().to_f64().unwrap_or(0.0),
        reject_capital: test.rejection_capital().to_f64().unwrap_or(0.0),
        witness_query_names: witnesses,
    })
}

/// Waudby-Smith & Ramdas bounded-random-variable betting e-process for E[E_t] <= mu_0 on E_t in [0, 1].
/// Returns true iff H_0: E[E_t | F_{t-1}] >= mu_0 is rejected at level alpha (i.e., wealth crosses 1/alpha).
fn betting_rejects_mean_above(errors: &[f64], mu_0: f64, alpha: f64) -> bool {
    if mu_0 >= 1.0 {
        return true;
    }
    if mu_0 <= 0.0 {
        return false;
    }
    let threshold = (1.0 / alpha).ln();
    // Predictable adaptive bet (clipped empirical Kelly) mixed with a fixed dyadic grid of bets in [0, 0.9/(1-mu_0)].
    let max_lam = 0.9 / (1.0 - mu_0).max(1e-9);
    let grid: [f64; 8] = [0.02, 0.05, 0.12, 0.25, 0.45, 0.65, 0.80, 0.92];
    let mut log_wealth = vec![0.0f64; grid.len() + 1];
    let mut running_sum = 0.0f64;
    let mut running_sq = 0.0f64;

    for (t, &e_raw) in errors.iter().enumerate() {
        let e = e_raw.clamp(0.0, 1.0);
        // Predictable Kelly-style bet computed strictly from history before seeing e_t.
        let pred_lam = if t == 0 {
            0.25 * max_lam
        } else {
            let mu_hat = (running_sum + 0.5 * mu_0) / (t as f64 + 1.0);
            let var_hat = ((running_sq + 0.01) / (t as f64 + 1.0) - mu_hat * mu_hat).max(1e-4);
            let raw = (mu_0 - mu_hat) / (var_hat + (mu_0 - mu_hat).powi(2));
            raw.clamp(0.0, max_lam)
        };

        let mut max_lw = f64::NEG_INFINITY;
        for (g_idx, &frac) in grid.iter().enumerate() {
            let lam = frac * max_lam;
            let mult = (1.0 + lam * (mu_0 - e)).max(1e-300);
            log_wealth[g_idx] += mult.ln();
            if log_wealth[g_idx] > max_lw {
                max_lw = log_wealth[g_idx];
            }
        }
        let mult_p = (1.0 + pred_lam * (mu_0 - e)).max(1e-300);
        let p_idx = grid.len();
        log_wealth[p_idx] += mult_p.ln();
        if log_wealth[p_idx] > max_lw {
            max_lw = log_wealth[p_idx];
        }

        // Equal-weight mixture wealth in log-space: log(mean(exp(lw)))
        let sum_exp: f64 = log_wealth.iter().map(|&lw| (lw - max_lw).exp()).sum();
        let mix_log_wealth = max_lw + (sum_exp / (log_wealth.len() as f64)).ln();
        if mix_log_wealth >= threshold {
            return true;
        }

        running_sum += e;
        running_sq += e * e;
    }
    false
}

/// Invert the continuous bounded-mean betting e-process to compute an anytime-valid (1 - alpha)
/// upper confidence bound on E[|q_hat - q|].
pub fn audit_mean_error_ucb(
    results: &[QueryEvalResult],
    use_tier2_when_available: bool,
    alpha: f64,
) -> MeanBettingReport {
    let errors: Vec<f64> = results
        .iter()
        .map(|r| {
            if use_tier2_when_available {
                r.tier2_abs_err.unwrap_or(r.tier1_abs_err)
            } else {
                r.tier1_abs_err
            }
        })
        .collect();
    let n = errors.len();
    let emp_mean = errors.iter().sum::<f64>() / (n.max(1) as f64);
    let emp_max = errors.iter().copied().fold(0.0f64, f64::max);

    let mut lo = emp_mean;
    let mut hi = 1.0f64;
    for _ in 0..32 {
        let mid = 0.5 * (lo + hi);
        if betting_rejects_mean_above(&errors, mid, alpha) {
            hi = mid;
        } else {
            lo = mid;
        }
    }

    MeanBettingReport {
        trials: n,
        alpha,
        empirical_mean_error: emp_mean,
        empirical_max_error: emp_max,
        anytime_valid_mean_ucb: hi,
    }
}
