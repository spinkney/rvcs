use std::collections::HashMap;

use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{One, Signed, Zero};
use serde_json::{Value, json};

use crate::error::{Result, RvcsError};
use crate::rational::{Rat, rat_frac, rat_int, rat_str};

pub fn doob_profile(pairs: &[(Vec<u8>, Vec<u8>)]) -> Result<Value> {
    if pairs.is_empty() {
        return Err(RvcsError::msg("a profile needs at least one paired case"));
    }
    let n = BigInt::from(pairs.len());
    let mut old: HashMap<&[u8], BigInt> = HashMap::new();
    let mut new: HashMap<&[u8], BigInt> = HashMap::new();
    let mut pooled: HashMap<&[u8], BigInt> = HashMap::new();
    let mut differing: usize = 0;

    for (a, b) in pairs {
        *old.entry(a.as_slice()).or_default() += 1;
        *new.entry(b.as_slice()).or_default() += 1;
        *pooled.entry(a.as_slice()).or_default() += 1;
        *pooled.entry(b.as_slice()).or_default() += 1;
        if a != b {
            differing += 1;
        }
    }

    let pooled_sq: BigInt = pooled.values().map(|f| f * f).sum();
    let initial = rat_frac(pooled_sq, BigInt::from(4u8) * &n * &n);
    let diff_big = BigInt::from(differing);
    let one = rat_int(1);
    let after_case = &one - rat_frac(&diff_big, BigInt::from(2u8) * &n);
    let arm_sq: BigInt = old
        .values()
        .chain(new.values())
        .map(|f| f * f)
        .sum();
    let after_arm = rat_frac(arm_sq, BigInt::from(2u8) * &n * &n);

    Ok(json!({
        "paired_cases": pairs.len(),
        "disagreements": differing,
        "paired_risk": rat_str(&rat_frac(&diff_big, &n)),
        "case_then_code": {
            "case_energy": rat_str(&(&after_case - &initial)),
            "code_energy": rat_str(&(&one - &after_case)),
        },
        "code_then_case": {
            "code_energy": rat_str(&(&after_arm - &initial)),
            "case_energy": rat_str(&(&one - &after_arm)),
        },
        "total_variance": rat_str(&(&one - &initial)),
        "marginal_independent": old == new,
        "conditionally_independent_on_profile": differing == 0,
    }))
}

/// The alternatives `q < epsilon` whose likelihood ratios the risk test mixes. Any fixed
/// choice gives a test supermartingale under the null. The choice decides which true risks
/// the test can ever certify, so a plan registers it before validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mixture {
    /// `q = 0` and `q = epsilon / 2` with half the capital each. The `epsilon / 2` component
    /// grows only while the loss rate stays below `ln r / (ln 2 + ln r)`, where
    /// `r = (1 - epsilon / 2) / (1 - epsilon)`. That is about `0.72 epsilon`, and `q = 0`
    /// ends at the first loss. Above that rate a stream crosses only by early luck, with a
    /// probability that does not approach one as trials accumulate.
    TwoPoint,
    /// `q_k = epsilon (1 - 2^-k)` for `k = 0, ..., DYADIC_DEPTH`. Each alternative halves the
    /// distance to `epsilon` and receives half the capital of the one before it. The last
    /// receives what remains. `q_0` and `q_1` are the two-point alternatives, and half the
    /// capital stays on `q = 0`. Some component grows at every true risk below about
    /// `epsilon (1 - 2^-(DYADIC_DEPTH + 1))`.
    Dyadic,
}

impl Mixture {
    pub const DYADIC_DEPTH: u32 = 12;

    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "two-point" => Ok(Self::TwoPoint),
            "dyadic" => Ok(Self::Dyadic),
            _ => Err(RvcsError::msg(
                "mixture must be \"two-point\" or \"dyadic\"",
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::TwoPoint => "two-point",
            Self::Dyadic => "dyadic",
        }
    }

    /// Each alternative as `q / epsilon` with its integer share of the initial capital.
    fn components(self) -> Vec<(Rat, BigInt)> {
        match self {
            Self::TwoPoint => vec![
                (Rat::zero(), BigInt::one()),
                (rat_frac(1, 2), BigInt::one()),
            ],
            Self::Dyadic => (0..=Self::DYADIC_DEPTH)
                .map(|k| {
                    let ratio = Rat::one() - rat_frac(1, BigInt::one() << k);
                    let halvings = (Self::DYADIC_DEPTH - k).saturating_sub(1);
                    (ratio, BigInt::one() << halvings)
                })
                .collect(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct RiskTest {
    pub epsilon: Rat,
    pub alpha: Rat,
    pub mixture: Mixture,
    pub wealth: Vec<BigInt>,
    factors: Vec<(Rat, Rat)>,
    shares: BigInt,
    pub rejection_wealth: Vec<BigInt>,
    rejection_factors: Vec<(Rat, Rat)>,
    rejection_shares: BigInt,
    pub n: u64,
    pub losses: u64,
    pub crossed_at: Option<u64>,
    pub rejected_at: Option<u64>,
}

impl RiskTest {
    pub const SCALE: u64 = 1u64 << 48;
    pub const REJECT_DYADIC_DEPTH: u32 = 32;

    pub fn new(epsilon: Rat, alpha: Rat) -> Result<Self> {
        Self::with_mixture(epsilon, alpha, Mixture::TwoPoint)
    }

    pub fn with_mixture(epsilon: Rat, alpha: Rat, mixture: Mixture) -> Result<Self> {
        let one = Rat::one();
        if !(epsilon.is_positive() && epsilon < one && alpha.is_positive() && alpha < one) {
            return Err(RvcsError::msg(
                "epsilon and alpha must both lie strictly between 0 and 1",
            ));
        }
        let scale = BigInt::from(Self::SCALE);
        let mut wealth = Vec::new();
        let mut factors = Vec::new();
        let mut shares = BigInt::zero();
        for (ratio, share) in mixture.components() {
            let q = &epsilon * &ratio;
            factors.push(((&one - &q) / (&one - &epsilon), ratio));
            wealth.push(&scale * &share);
            shares += share;
        }

        let mut rejection_wealth =
            Vec::with_capacity((Self::REJECT_DYADIC_DEPTH as usize) + 1);
        let mut rejection_factors =
            Vec::with_capacity((Self::REJECT_DYADIC_DEPTH as usize) + 1);
        let mut rejection_shares = BigInt::zero();
        let excess_gap = &one - &epsilon;
        for k in 0..=Self::REJECT_DYADIC_DEPTH {
            let two_pow_k = BigInt::one() << k;
            let agree_factor = &one - rat_frac(1, &two_pow_k);
            let loss_factor = &one + &excess_gap / (&epsilon * rat_int(&two_pow_k));
            let halvings = (Self::REJECT_DYADIC_DEPTH - k).saturating_sub(1);
            let share = BigInt::one() << halvings;
            rejection_factors.push((agree_factor, loss_factor));
            rejection_wealth.push(&scale * &share);
            rejection_shares += share;
        }

        Ok(Self {
            epsilon,
            alpha,
            mixture,
            wealth,
            factors,
            shares,
            rejection_wealth,
            rejection_factors,
            rejection_shares,
            n: 0,
            losses: 0,
            crossed_at: None,
            rejected_at: None,
        })
    }

    pub fn capital(&self) -> Rat {
        let total: BigInt = self.wealth.iter().sum();
        rat_frac(total, BigInt::from(Self::SCALE) * &self.shares)
    }

    pub fn rejection_capital(&self) -> Rat {
        let total: BigInt = self.rejection_wealth.iter().sum();
        rat_frac(total, BigInt::from(Self::SCALE) * &self.rejection_shares)
    }

    pub fn decided_at(&self) -> Option<u64> {
        self.crossed_at.or(self.rejected_at)
    }

    pub fn is_accept_capital_dead(&self) -> bool {
        self.crossed_at.is_none() && self.wealth.iter().all(Zero::is_zero)
    }

    pub fn update(&mut self, loss: u8) -> Result<()> {
        if loss > 1 {
            return Err(RvcsError::msg("loss must be binary"));
        }
        self.n += 1;
        self.losses += u64::from(loss);
        if self.decided_at().is_some() {
            return Ok(());
        }
        for (j, choices) in self.factors.iter().enumerate() {
            let factor = if loss == 0 { &choices.0 } else { &choices.1 };
            let prod = &self.wealth[j] * factor.numer();
            self.wealth[j] = prod.div_floor(factor.denom());
        }
        for (j, choices) in self.rejection_factors.iter().enumerate() {
            let factor = if loss == 0 { &choices.0 } else { &choices.1 };
            let prod = &self.rejection_wealth[j] * factor.numer();
            self.rejection_wealth[j] = prod.div_floor(factor.denom());
        }
        if self.capital() * &self.alpha >= Rat::one() {
            self.crossed_at = Some(self.n);
        } else if self.rejection_capital() * &self.alpha >= Rat::one() {
            self.rejected_at = Some(self.n);
        }
        Ok(())
    }

    pub fn report(&self) -> Value {
        let threshold = Rat::one() / &self.alpha;
        let decision = if self.crossed_at.is_some() {
            "risk below tolerance under the registered law"
        } else if self.rejected_at.is_some() {
            "risk above tolerance under the registered law"
        } else {
            "inconclusive"
        };
        let mut report = json!({
            "trials": self.n,
            "conservative_losses": self.losses,
            "epsilon": rat_str(&self.epsilon),
            "per_candidate_alpha": rat_str(&self.alpha),
            "e_value": rat_str(&self.capital()),
            "rejection_e_value": rat_str(&self.rejection_capital()),
            "threshold": rat_str(&threshold),
            "first_crossing": self.crossed_at,
            "first_rejection": self.rejected_at,
            "decision": decision,
        });
        // The default keeps the report it has always had.
        if self.mixture != Mixture::TwoPoint {
            report["mixture"] = json!(self.mixture.name());
        }
        report
    }
}
