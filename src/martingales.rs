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

#[derive(Debug, Clone)]
pub struct RiskTest {
    pub epsilon: Rat,
    pub alpha: Rat,
    pub wealth: [BigInt; 2],
    factors: [(Rat, Rat); 2],
    pub n: u64,
    pub losses: u64,
    pub crossed_at: Option<u64>,
}

impl RiskTest {
    pub const SCALE: u64 = 1u64 << 48;

    pub fn new(epsilon: Rat, alpha: Rat) -> Result<Self> {
        let one = Rat::one();
        if !(epsilon.is_positive() && epsilon < one && alpha.is_positive() && alpha < one) {
            return Err(RvcsError::msg(
                "epsilon and alpha must both lie strictly between 0 and 1",
            ));
        }
        let scale = BigInt::from(Self::SCALE);
        let q0 = Rat::zero();
        let q1 = &epsilon / rat_int(2);
        let f0 = (
            (&one - &q0) / (&one - &epsilon),
            &q0 / &epsilon,
        );
        let f1 = (
            (&one - &q1) / (&one - &epsilon),
            &q1 / &epsilon,
        );
        Ok(Self {
            epsilon,
            alpha,
            wealth: [scale.clone(), scale],
            factors: [f0, f1],
            n: 0,
            losses: 0,
            crossed_at: None,
        })
    }

    pub fn capital(&self) -> Rat {
        let total = &self.wealth[0] + &self.wealth[1];
        rat_frac(total, BigInt::from(2u128 * (Self::SCALE as u128)))
    }

    pub fn update(&mut self, loss: u8) -> Result<()> {
        if loss > 1 {
            return Err(RvcsError::msg("loss must be binary"));
        }
        self.n += 1;
        self.losses += u64::from(loss);
        if self.crossed_at.is_some() {
            return Ok(());
        }
        for (j, choices) in self.factors.iter().enumerate() {
            let factor = if loss == 0 { &choices.0 } else { &choices.1 };
            let prod = &self.wealth[j] * factor.numer();
            self.wealth[j] = prod.div_floor(factor.denom());
        }
        if self.capital() * &self.alpha >= Rat::one() {
            self.crossed_at = Some(self.n);
        }
        Ok(())
    }

    pub fn report(&self) -> Value {
        let threshold = Rat::one() / &self.alpha;
        let decision = if self.crossed_at.is_some() {
            "risk below tolerance under the registered law"
        } else {
            "inconclusive"
        };
        json!({
            "trials": self.n,
            "conservative_losses": self.losses,
            "epsilon": rat_str(&self.epsilon),
            "per_candidate_alpha": rat_str(&self.alpha),
            "e_value": rat_str(&self.capital()),
            "threshold": rat_str(&threshold),
            "first_crossing": self.crossed_at,
            "decision": decision,
        })
    }
}
