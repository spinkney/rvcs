use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_bigint::BigInt;
use num_traits::{One, Signed, Zero};
use serde_json::{Value, json};

use crate::diagram::{Diagram, NodeRef};
use crate::error::{Result, RvcsError};
use crate::json_util::StrictJson;
use crate::rational::{Rat, rat_frac, rat_int, rat_str};
use crate::semantics::identifier;

fn metrics_json(covariance: &Rat, variance: &Rat, pivot: &Rat, risk: &Rat) -> serde_json::Map<String, Value> {
    let mut m = serde_json::Map::new();
    m.insert("marginal_independent".to_string(), json!(covariance.is_zero()));
    m.insert(
        "conditionally_independent".to_string(),
        json!(variance.is_zero()),
    );
    m.insert(
        "expected_conditional_variance".to_string(),
        json!(rat_str(variance)),
    );
    m.insert("pivot_probability".to_string(), json!(rat_str(pivot)));
    m.insert("best_error_without_input".to_string(), json!(rat_str(risk)));
    m
}

pub enum InputLaw {
    Product {
        weights: Vec<Rat>,
        memo: HashMap<NodeRef, Rat>,
        description: serde_json::Map<String, Value>,
    },
    Joint {
        rows: Vec<(String, Vec<bool>, BigInt)>,
        total: BigInt,
        memo: HashMap<NodeRef, Rat>,
        description: serde_json::Map<String, Value>,
    },
}

impl InputLaw {
    pub fn description(&self) -> &serde_json::Map<String, Value> {
        match self {
            Self::Product { description, .. } | Self::Joint { description, .. } => description,
        }
    }

    pub fn mass(&mut self, d: &Diagram, r: NodeRef) -> Rat {
        match self {
            Self::Product { weights, memo, .. } => d.weighted_mass(r, weights, memo),
            Self::Joint {
                rows, total, memo, ..
            } => {
                if let Some(cached) = memo.get(&r) {
                    return cached.clone();
                }
                let mut positive = BigInt::zero();
                for (_, bits, count) in rows.iter() {
                    if d.evaluate_bits(r, bits) {
                        positive += count;
                    }
                }
                let res = rat_frac(positive, total.clone());
                memo.insert(r, res.clone());
                res
            }
        }
    }

    pub fn measure(
        &mut self,
        d: &Diagram,
        root: NodeRef,
        level: usize,
        lo: NodeRef,
        hi: NodeRef,
        changed: NodeRef,
    ) -> serde_json::Map<String, Value> {
        match self {
            Self::Product { weights, .. } => {
                let p = weights[level].clone();
                let pivot = self.mass(d, changed);
                let hi_m = self.mass(d, hi);
                let lo_m = self.mass(d, lo);
                let one = Rat::one();
                let one_minus_p = &one - &p;
                let covariance = &p * &one_minus_p * (hi_m - lo_m);
                let variance = &p * &one_minus_p * &pivot;
                let min_p = if p <= one_minus_p { p } else { one_minus_p };
                let risk = min_p * &pivot;
                metrics_json(&covariance, &variance, &pivot, &risk)
            }
            Self::Joint { rows, total, .. } => {
                let mut by_context: HashMap<String, [BigInt; 2]> = HashMap::new();
                let mut count_z = BigInt::zero();
                let mut count_yz = BigInt::zero();
                for (bits_str, bits_vec, count) in rows.iter() {
                    let y = d.evaluate_bits(root, bits_vec);
                    let mut context = String::with_capacity(bits_str.len().saturating_sub(1));
                    context.push_str(&bits_str[..level]);
                    context.push_str(&bits_str[level + 1..]);
                    let outcomes = by_context
                        .entry(context)
                        .or_insert_with(|| [BigInt::zero(), BigInt::zero()]);
                    outcomes[usize::from(y)] += count;
                    if bits_vec[level] {
                        count_z += count;
                        if y {
                            count_yz += count;
                        }
                    }
                }
                let total_cloned = total.clone();
                let mut var_sum = Rat::zero();
                let mut risk_num = BigInt::zero();
                for [n0, n1] in by_context.values() {
                    var_sum += rat_frac(n0 * n1, n0 + n1);
                    risk_num += if n0 <= n1 { n0 } else { n1 };
                }
                let root_mass = self.mass(d, root);
                let pivot = self.mass(d, changed);
                let covariance =
                    rat_frac(count_yz, &total_cloned) - root_mass * rat_frac(count_z, &total_cloned);
                let variance = var_sum / rat_int(total_cloned.clone());
                let risk = rat_frac(risk_num, total_cloned);
                metrics_json(&covariance, &variance, &pivot, &risk)
            }
        }
    }
}

pub fn input_law(
    diagram: &Diagram,
    probabilities: &BTreeMap<String, Rat>,
    workload: Option<&StrictJson>,
) -> Result<InputLaw> {
    if let Some(wl) = workload {
        if !probabilities.is_empty() {
            return Err(RvcsError::msg(
                "choose a joint workload or individual input probabilities",
            ));
        }
        return build_joint_law(diagram, wl);
    }
    build_product_law(diagram, probabilities)
}

fn build_product_law(
    diagram: &Diagram,
    probabilities: &BTreeMap<String, Rat>,
) -> Result<InputLaw> {
    let known: BTreeSet<&str> = diagram.names.iter().map(String::as_str).collect();
    let unknown: Vec<&str> = probabilities
        .keys()
        .map(String::as_str)
        .filter(|k| !known.contains(*k))
        .collect();
    if !unknown.is_empty() {
        return Err(RvcsError::msg(format!(
            "unknown probability input: {}",
            unknown.join(", ")
        )));
    }
    let half = rat_frac(1, 2);
    let one = Rat::one();
    let mut weights = Vec::with_capacity(diagram.names.len());
    let mut prob_true = serde_json::Map::new();
    for name in &diagram.names {
        let p = probabilities.get(name).cloned().unwrap_or_else(|| half.clone());
        if p.is_negative() || p > one {
            return Err(RvcsError::msg("each input probability must lie in [0, 1]"));
        }
        prob_true.insert(name.clone(), json!(rat_str(&p)));
        weights.push(p);
    }
    let mut description = serde_json::Map::new();
    description.insert("law".to_string(), json!("independent Bernoulli inputs"));
    description.insert("probability_true".to_string(), Value::Object(prob_true));
    Ok(InputLaw::Product {
        weights,
        memo: HashMap::new(),
        description,
    })
}

fn bigint_to_json_int(n: &BigInt) -> Value {
    if let Ok(u) = u64::try_from(n) {
        json!(u)
    } else if let Ok(i) = i64::try_from(n) {
        json!(i)
    } else {
        serde_json::from_str(&n.to_string()).unwrap_or(json!(0))
    }
}

fn build_joint_law(diagram: &Diagram, workload: &StrictJson) -> Result<InputLaw> {
    let obj = workload.as_object().ok_or_else(|| {
        RvcsError::msg("workload inputs must match the complete ordered function signature")
    })?;
    let inputs_ok = obj
        .get("inputs")
        .and_then(|v| v.as_array())
        .is_some_and(|arr| {
            arr.len() == diagram.names.len()
                && arr
                    .iter()
                    .zip(&diagram.names)
                    .all(|(v, expected)| v.as_str().is_some_and(|s| identifier(s) == *expected))
        });
    if !inputs_ok {
        return Err(RvcsError::msg(
            "workload inputs must match the complete ordered function signature",
        ));
    }
    let counts = obj.get("counts").and_then(|v| v.as_object()).ok_or_else(|| {
        RvcsError::msg("workload counts must map bit strings to integer frequencies")
    })?;

    let mut rows = Vec::new();
    let mut total = BigInt::zero();
    let mut joint_counts = serde_json::Map::new();

    for (bits, count_val) in counts {
        if bits.len() != diagram.names.len() || !bits.bytes().all(|b| b == b'0' || b == b'1') {
            return Err(RvcsError::msg(format!("invalid workload bit string {bits:?}")));
        }
        let StrictJson::Int(count) = count_val else {
            return Err(RvcsError::msg(format!("invalid frequency for {bits:?}")));
        };
        if count.is_negative() {
            return Err(RvcsError::msg(format!("invalid frequency for {bits:?}")));
        }
        if !count.is_zero() {
            let bools: Vec<bool> = bits.bytes().map(|b| b == b'1').collect();
            total += count;
            joint_counts.insert(bits.clone(), bigint_to_json_int(count));
            rows.push((bits.clone(), bools, count.clone()));
        }
    }

    if rows.is_empty() {
        return Err(RvcsError::msg(
            "a workload must have positive total frequency",
        ));
    }

    let mut description = serde_json::Map::new();
    description.insert("law".to_string(), json!("finite joint workload"));
    description.insert("total_frequency".to_string(), bigint_to_json_int(&total));
    description.insert("joint_counts".to_string(), Value::Object(joint_counts));

    Ok(InputLaw::Joint {
        rows,
        total,
        memo: HashMap::new(),
        description,
    })
}
