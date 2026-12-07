use std::collections::{BTreeMap, HashMap};

use num_traits::One;
use sha2::{Digest, Sha256};

use crate::error::{Result, RvcsError};
use crate::rational::{Rat, rat_int};

pub type NodeRef = usize;

#[derive(Debug, Clone)]
pub struct Diagram {
    pub names: Vec<String>,
    pub limit: usize,
    pub nodes: Vec<(usize, NodeRef, NodeRef)>,
    unique: HashMap<(usize, NodeRef, NodeRef), NodeRef>,
    ite_cache: HashMap<(NodeRef, NodeRef, NodeRef), NodeRef>,
    restrict_cache: HashMap<(NodeRef, usize, bool), NodeRef>,
    pub variables: HashMap<String, NodeRef>,
}

impl Diagram {
    pub const DEFAULT_LIMIT: usize = 50_000;

    pub fn new(names: Vec<String>, limit: usize) -> Result<Self> {
        let mut d = Self {
            names: names.clone(),
            limit,
            nodes: vec![(0, 0, 0), (0, 1, 1)],
            unique: HashMap::new(),
            ite_cache: HashMap::new(),
            restrict_cache: HashMap::new(),
            variables: HashMap::with_capacity(names.len()),
        };
        for (i, name) in names.into_iter().enumerate() {
            let var_ref = d.make(i, 0, 1)?;
            d.variables.insert(name, var_ref);
        }
        Ok(d)
    }

    pub fn make(&mut self, level: usize, low: NodeRef, high: NodeRef) -> Result<NodeRef> {
        if low == high {
            return Ok(low);
        }
        let key = (level, low, high);
        if let Some(&existing) = self.unique.get(&key) {
            return Ok(existing);
        }
        if self.unique.len() >= self.limit {
            return Err(RvcsError::DiagramLimit(format!(
                "analysis exceeded {} decision nodes",
                self.limit
            )));
        }
        let id = self.nodes.len();
        self.nodes.push(key);
        self.unique.insert(key, id);
        Ok(id)
    }

    pub fn level(&self, r: NodeRef) -> usize {
        if r < 2 {
            self.names.len()
        } else {
            self.nodes[r].0
        }
    }

    pub fn split(&self, r: NodeRef, level: usize) -> (NodeRef, NodeRef) {
        if self.level(r) == level {
            let (_, low, high) = self.nodes[r];
            (low, high)
        } else {
            (r, r)
        }
    }

    pub fn ite(&mut self, condition: NodeRef, yes: NodeRef, no: NodeRef) -> Result<NodeRef> {
        if condition == 1 || yes == no {
            return Ok(yes);
        }
        if condition == 0 {
            return Ok(no);
        }
        if yes == 1 && no == 0 {
            return Ok(condition);
        }
        let cache_key = (condition, yes, no);
        if let Some(&cached) = self.ite_cache.get(&cache_key) {
            return Ok(cached);
        }
        let level = self
            .level(condition)
            .min(self.level(yes))
            .min(self.level(no));
        let (c0, c1) = self.split(condition, level);
        let (y0, y1) = self.split(yes, level);
        let (n0, n1) = self.split(no, level);
        let low = self.ite(c0, y0, n0)?;
        let high = self.ite(c1, y1, n1)?;
        let res = self.make(level, low, high)?;
        self.ite_cache.insert(cache_key, res);
        Ok(res)
    }

    pub fn negate(&mut self, r: NodeRef) -> Result<NodeRef> {
        self.ite(r, 0, 1)
    }

    pub fn xor(&mut self, left: NodeRef, right: NodeRef) -> Result<NodeRef> {
        if left == right {
            return Ok(0);
        }
        let neg_right = self.negate(right)?;
        self.ite(left, neg_right, right)
    }

    pub fn restrict(&mut self, r: NodeRef, level: usize, value: bool) -> Result<NodeRef> {
        let top = self.level(r);
        if top > level || r < 2 {
            return Ok(r);
        }
        let cache_key = (r, level, value);
        if let Some(&cached) = self.restrict_cache.get(&cache_key) {
            return Ok(cached);
        }
        let (_, low, high) = self.nodes[r];
        let res = if top == level {
            if value { high } else { low }
        } else {
            let nl = self.restrict(low, level, value)?;
            let nh = self.restrict(high, level, value)?;
            self.make(top, nl, nh)?
        };
        self.restrict_cache.insert(cache_key, res);
        Ok(res)
    }

    pub fn evaluate(&self, mut r: NodeRef, assignment: &BTreeMap<String, bool>) -> bool {
        while r >= 2 {
            let (level, low, high) = self.nodes[r];
            r = if assignment[&self.names[level]] {
                high
            } else {
                low
            };
        }
        r != 0
    }

    pub fn evaluate_bits(&self, mut r: NodeRef, bits: &[bool]) -> bool {
        while r >= 2 {
            let (level, low, high) = self.nodes[r];
            r = if bits[level] { high } else { low };
        }
        r != 0
    }

    pub fn witness(&self, mut r: NodeRef) -> Option<BTreeMap<String, bool>> {
        if r == 0 {
            return None;
        }
        let mut values: BTreeMap<String, bool> =
            self.names.iter().map(|n| (n.clone(), false)).collect();
        while r >= 2 {
            let (level, low, high) = self.nodes[r];
            if low != 0 {
                r = low;
            } else {
                values.insert(self.names[level].clone(), true);
                r = high;
            }
        }
        Some(values)
    }

    pub fn digest(&self, r: NodeRef) -> String {
        fn visit(d: &Diagram, node: NodeRef, memo: &mut HashMap<NodeRef, [u8; 32]>) -> [u8; 32] {
            if let Some(&cached) = memo.get(&node) {
                return cached;
            }
            let out: [u8; 32] = if node < 2 {
                let mut h = Sha256::new();
                h.update(b"bool");
                h.update([node as u8]);
                h.finalize().into()
            } else {
                let (level, low, high) = d.nodes[node];
                let lo_d = visit(d, low, memo);
                let hi_d = visit(d, high, memo);
                let mut h = Sha256::new();
                h.update(b"node\0");
                h.update(d.names[level].as_bytes());
                h.update(b"\0");
                h.update(lo_d);
                h.update(hi_d);
                h.finalize().into()
            };
            memo.insert(node, out);
            out
        }
        let mut memo = HashMap::new();
        hex::encode(visit(self, r, &mut memo))
    }

    pub fn weighted_mass(
        &self,
        r: NodeRef,
        weights: &[Rat],
        memo: &mut HashMap<NodeRef, Rat>,
    ) -> Rat {
        if r < 2 {
            return rat_int(r as i64);
        }
        if let Some(cached) = memo.get(&r) {
            return cached.clone();
        }
        let (level, low, high) = self.nodes[r];
        let p = &weights[level];
        let one = Rat::one();
        let lo_m = self.weighted_mass(low, weights, memo);
        let hi_m = self.weighted_mass(high, weights, memo);
        let res = (&one - p) * lo_m + p * hi_m;
        memo.insert(r, res.clone());
        res
    }

    pub fn expression(&mut self, r: NodeRef, max_chars: usize) -> Result<Option<String>> {
        fn emit(
            d: &mut Diagram,
            node: NodeRef,
            max_chars: usize,
            memo: &mut HashMap<NodeRef, Option<String>>,
        ) -> Result<Option<String>> {
            if node < 2 {
                return Ok(Some(if node == 0 { "False" } else { "True" }.to_string()));
            }
            if let Some(cached) = memo.get(&node) {
                return Ok(cached.clone());
            }
            let (level, low, high) = d.nodes[node];
            let name = d.names[level].clone();
            if low == 0 && high == 1 {
                memo.insert(node, Some(name.clone()));
                return Ok(Some(name));
            }
            if low == 1 && high == 0 {
                let s = format!("(not {name})");
                let res = (s.chars().count() <= max_chars).then_some(s);
                memo.insert(node, res.clone());
                return Ok(res);
            }
            let left = emit(d, low, max_chars, memo)?;
            let right = emit(d, high, max_chars, memo)?;
            let (Some(left), Some(right)) = (left, right) else {
                memo.insert(node, None);
                return Ok(None);
            };
            let neg_low = d.negate(low)?;
            let result = if low == 0 {
                format!("({name} and {right})")
            } else if high == 0 {
                format!("((not {name}) and {left})")
            } else if low == 1 {
                format!("((not {name}) or {right})")
            } else if high == 1 {
                format!("({name} or {left})")
            } else if high == neg_low {
                let f1 = format!("({name} ^ {left})");
                let f2 = format!("({name} == {right})");
                if f1.chars().count() <= f2.chars().count() {
                    f1
                } else {
                    f2
                }
            } else {
                format!("({right} if {name} else {left})")
            };
            let out = (result.chars().count() <= max_chars).then_some(result);
            memo.insert(node, out.clone());
            Ok(out)
        }
        let mut memo = HashMap::new();
        emit(self, r, max_chars, &mut memo)
    }
}
