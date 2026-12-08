use std::collections::{BTreeSet, HashMap, HashSet};

use num_bigint::BigUint;
use rustpython_ast::Ranged;
use rustpython_ast::{
    BoolOp, CmpOp, Constant, Expr, Mod, Operator, Stmt, UnaryOp,
};
use rustpython_parser::{Mode, parse};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use unicode_normalization::UnicodeNormalization;

use crate::diagram::{Diagram, NodeRef};
use crate::error::{Result, RvcsError};
use crate::json_util::StrictJson;
use crate::rational::{Rat, rat_str};
use crate::workload::{InputLaw, input_law};

pub const MODEL: &str = "rvcs/boolean-return/v1";

pub fn is_python_identifier(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first == '_' || unicode_ident::is_xid_start(first))
        && chars.all(unicode_ident::is_xid_continue)
}

/// Python compares identifiers in NFKC form (PEP 3131), so `ﬁ` and `fi` name one variable.
/// The parser returns identifiers as written; every name passes through here before it is
/// bound, looked up, printed or reported.
pub fn identifier(raw: &str) -> String {
    if raw.is_ascii() {
        raw.to_owned()
    } else {
        raw.nfkc().collect()
    }
}

fn line_of(source: &str, offset: usize) -> usize {
    let clamped = offset.min(source.len());
    1 + source.as_bytes()[..clamped]
        .iter()
        .filter(|&&b| b == b'\n')
        .count()
}

fn problem<R: Ranged>(source: &str, node: &R, message: impl AsRef<str>) -> RvcsError {
    let lineno = line_of(source, node.range().start().to_usize());
    RvcsError::msg(format!("line {lineno}: {}", message.as_ref()))
}

fn expr_type_name(expr: &Expr) -> &'static str {
    match expr {
        Expr::BoolOp(_) => "BoolOp",
        Expr::NamedExpr(_) => "NamedExpr",
        Expr::BinOp(_) => "BinOp",
        Expr::UnaryOp(_) => "UnaryOp",
        Expr::Lambda(_) => "Lambda",
        Expr::IfExp(_) => "IfExp",
        Expr::Dict(_) => "Dict",
        Expr::Set(_) => "Set",
        Expr::ListComp(_) => "ListComp",
        Expr::SetComp(_) => "SetComp",
        Expr::DictComp(_) => "DictComp",
        Expr::GeneratorExp(_) => "GeneratorExp",
        Expr::Await(_) => "Await",
        Expr::Yield(_) => "Yield",
        Expr::YieldFrom(_) => "YieldFrom",
        Expr::Compare(_) => "Compare",
        Expr::Call(_) => "Call",
        Expr::FormattedValue(_) => "FormattedValue",
        Expr::JoinedStr(_) => "JoinedStr",
        Expr::Constant(_) => "Constant",
        Expr::Attribute(_) => "Attribute",
        Expr::Subscript(_) => "Subscript",
        Expr::Starred(_) => "Starred",
        Expr::Name(_) => "Name",
        Expr::List(_) => "List",
        Expr::Tuple(_) => "Tuple",
        Expr::Slice(_) => "Slice",
    }
}

fn stmt_type_name(stmt: &Stmt) -> &'static str {
    match stmt {
        Stmt::FunctionDef(_) => "FunctionDef",
        Stmt::AsyncFunctionDef(_) => "AsyncFunctionDef",
        Stmt::ClassDef(_) => "ClassDef",
        Stmt::Return(_) => "Return",
        Stmt::Delete(_) => "Delete",
        Stmt::Assign(_) => "Assign",
        Stmt::TypeAlias(_) => "TypeAlias",
        Stmt::AugAssign(_) => "AugAssign",
        Stmt::AnnAssign(_) => "AnnAssign",
        Stmt::For(_) => "For",
        Stmt::AsyncFor(_) => "AsyncFor",
        Stmt::While(_) => "While",
        Stmt::If(_) => "If",
        Stmt::With(_) => "With",
        Stmt::AsyncWith(_) => "AsyncWith",
        Stmt::Match(_) => "Match",
        Stmt::Raise(_) => "Raise",
        Stmt::Try(_) => "Try",
        Stmt::TryStar(_) => "TryStar",
        Stmt::Assert(_) => "Assert",
        Stmt::Import(_) => "Import",
        Stmt::ImportFrom(_) => "ImportFrom",
        Stmt::Global(_) => "Global",
        Stmt::Nonlocal(_) => "Nonlocal",
        Stmt::Expr(_) => "Expr",
        Stmt::Pass(_) => "Pass",
        Stmt::Break(_) => "Break",
        Stmt::Continue(_) => "Continue",
    }
}

fn is_docstring(stmt: &Stmt) -> bool {
    matches!(
        stmt,
        Stmt::Expr(expr_stmt)
            if matches!(
                expr_stmt.value.as_ref(),
                Expr::Constant(c) if matches!(c.value, Constant::Str(_))
            )
    )
}

fn is_bool_annotation(expr: &Expr) -> bool {
    matches!(expr, Expr::Name(n) if n.id.as_str() == "bool")
}

fn decode_python_source(raw: &[u8]) -> Result<String> {
    let s = std::str::from_utf8(raw)
        .map_err(|e| RvcsError::msg(format!("invalid UTF-8 in Python source: {e}")))?;
    Ok(s.strip_prefix('\u{feff}').unwrap_or(s).to_string())
}

fn definition(source: &str, name: &str) -> Result<(Vec<String>, Vec<Stmt>)> {
    let parsed = parse(source, Mode::Module, "<rvcs-source>")
        .map_err(|e| RvcsError::msg(format!("syntax error: {e}")))?;
    let Mod::Module(module) = parsed else {
        return Err(RvcsError::msg("expected a Python module"));
    };

    let mut definitions: HashMap<String, rustpython_ast::StmtFunctionDef> = HashMap::new();
    for (i, item) in module.body.into_iter().enumerate() {
        if i == 0 && is_docstring(&item) {
            continue;
        }
        let Stmt::FunctionDef(func) = item else {
            return Err(problem(
                source,
                &item,
                "analysis modules may contain only plain function definitions and a module docstring",
            ));
        };
        let fn_name = identifier(func.name.as_str());
        if definitions.contains_key(&fn_name) {
            return Err(problem(
                source,
                &func,
                format!("duplicate definition of {fn_name:?}"),
            ));
        }
        let args = &func.args;
        let has_defaults = args.args.iter().any(|a| a.default.is_some());
        if !func.decorator_list.is_empty()
            || !args.posonlyargs.is_empty()
            || !args.kwonlyargs.is_empty()
            || args.vararg.is_some()
            || args.kwarg.is_some()
            || has_defaults
            || !func.type_params.is_empty()
        {
            return Err(problem(
                source,
                &func,
                "expected an undecorated function with ordinary parameters and no defaults",
            ));
        }
        for arg in &args.args {
            if let Some(ref ann) = arg.def.annotation {
                if !is_bool_annotation(ann) {
                    return Err(problem(source, ann.as_ref(), "the supported annotation is bool"));
                }
            }
        }
        if let Some(ref ret_ann) = func.returns {
            if !is_bool_annotation(ret_ann) {
                return Err(problem(
                    source,
                    ret_ann.as_ref(),
                    "the supported annotation is bool",
                ));
            }
        }
        definitions.insert(fn_name, func);
    }

    let Some(target) = definitions.remove(&identifier(name)) else {
        return Err(RvcsError::msg(format!(
            "function {name:?} does not occur in the selected file"
        )));
    };

    let names: Vec<String> = target
        .args
        .args
        .iter()
        .map(|a| identifier(a.def.arg.as_str()))
        .collect();
    let unique_names: HashSet<&str> = names.iter().map(String::as_str).collect();
    if unique_names.len() != names.len() {
        return Err(problem(source, &target, "duplicate parameter name"));
    }
    if names.len() > 128 {
        return Err(problem(
            source,
            &target,
            "the prototype supports at most 128 Boolean inputs",
        ));
    }
    let body = if target.body.first().is_some_and(is_docstring) {
        target.body.into_iter().skip(1).collect()
    } else {
        target.body
    };
    Ok((names, body))
}

struct Compiler<'a> {
    source: &'a str,
    diagram: &'a mut Diagram,
    expressions: Vec<(NodeRef, Expr)>,
}

impl<'a> Compiler<'a> {
    fn new(source: &'a str, diagram: &'a mut Diagram) -> Self {
        Self {
            source,
            diagram,
            expressions: Vec::new(),
        }
    }

    fn expr(&mut self, node: &Expr, env: &HashMap<String, NodeRef>) -> Result<NodeRef> {
        let r = self.eval_expr(node, env)?;
        self.expressions.push((r, node.clone()));
        Ok(r)
    }

    fn eval_expr(&mut self, node: &Expr, env: &HashMap<String, NodeRef>) -> Result<NodeRef> {
        match node {
            Expr::Constant(c) => match c.value {
                Constant::Bool(b) => Ok(usize::from(b)),
                _ => Err(problem(
                    self.source,
                    node,
                    format!("unsupported Boolean expression ({})", expr_type_name(node)),
                )),
            },
            Expr::Name(n) => {
                let id = identifier(n.id.as_str());
                env.get(&id).copied().ok_or_else(|| {
                    problem(self.source, node, format!("unknown or unbound name {id:?}"))
                })
            }
            Expr::UnaryOp(u) if matches!(u.op, UnaryOp::Not) => {
                let val = self.expr(&u.operand, env)?;
                self.diagram.negate(val)
            }
            Expr::BoolOp(b) => {
                let mut values = Vec::with_capacity(b.values.len());
                for part in &b.values {
                    values.push(self.expr(part, env)?);
                }
                let mut result = values[0];
                for &val in &values[1..] {
                    result = match b.op {
                        BoolOp::And => self.diagram.ite(result, val, 0)?,
                        BoolOp::Or => self.diagram.ite(result, 1, val)?,
                    };
                }
                Ok(result)
            }
            Expr::BinOp(b) => match b.op {
                Operator::BitAnd => {
                    let left = self.expr(&b.left, env)?;
                    let right = self.expr(&b.right, env)?;
                    self.diagram.ite(left, right, 0)
                }
                Operator::BitOr => {
                    let left = self.expr(&b.left, env)?;
                    let right = self.expr(&b.right, env)?;
                    self.diagram.ite(left, 1, right)
                }
                Operator::BitXor => {
                    let left = self.expr(&b.left, env)?;
                    let right = self.expr(&b.right, env)?;
                    self.diagram.xor(left, right)
                }
                _ => Err(problem(
                    self.source,
                    node,
                    format!("unsupported Boolean expression ({})", expr_type_name(node)),
                )),
            },
            Expr::Compare(c) if c.ops.len() == 1 && c.comparators.len() == 1 => match c.ops[0] {
                CmpOp::Eq => {
                    let left = self.expr(&c.left, env)?;
                    let right = self.expr(&c.comparators[0], env)?;
                    let x = self.diagram.xor(left, right)?;
                    self.diagram.negate(x)
                }
                CmpOp::NotEq => {
                    let left = self.expr(&c.left, env)?;
                    let right = self.expr(&c.comparators[0], env)?;
                    self.diagram.xor(left, right)
                }
                _ => Err(problem(
                    self.source,
                    node,
                    format!("unsupported Boolean expression ({})", expr_type_name(node)),
                )),
            },
            Expr::IfExp(if_exp) => {
                let cond = self.expr(&if_exp.test, env)?;
                let yes = self.expr(&if_exp.body, env)?;
                let no = self.expr(&if_exp.orelse, env)?;
                self.diagram.ite(cond, yes, no)
            }
            _ => Err(problem(
                self.source,
                node,
                format!("unsupported Boolean expression ({})", expr_type_name(node)),
            )),
        }
    }

    fn block(&mut self, body: &[Stmt], incoming: &HashMap<String, NodeRef>) -> Result<NodeRef> {
        let mut env = incoming.clone();
        for (index, statement) in body.iter().enumerate() {
            match statement {
                Stmt::Assign(assign) => {
                    if assign.targets.len() != 1 {
                        return Err(problem(
                            self.source,
                            statement,
                            "assignment requires a single local name",
                        ));
                    }
                    let Expr::Name(target_name) = &assign.targets[0] else {
                        return Err(problem(
                            self.source,
                            statement,
                            "assignment requires a single local name",
                        ));
                    };
                    let var_name = identifier(target_name.id.as_str());
                    if self.diagram.variables.contains_key(&var_name) {
                        return Err(problem(
                            self.source,
                            statement,
                            "rebinding a parameter is outside the fragment",
                        ));
                    }
                    let val = self.expr(&assign.value, &env)?;
                    env.insert(var_name, val);
                }
                Stmt::Return(ret) => {
                    if index + 1 != body.len() || ret.value.is_none() {
                        return Err(problem(
                            self.source,
                            statement,
                            "expected a final return with a Boolean value",
                        ));
                    }
                    return self.expr(ret.value.as_ref().unwrap(), &env);
                }
                Stmt::If(if_stmt) => {
                    let tail = &body[index + 1..];
                    if !if_stmt.orelse.is_empty() && !tail.is_empty() {
                        return Err(problem(
                            self.source,
                            statement,
                            "a two-arm returning if must end its block",
                        ));
                    }
                    let cond = self.expr(&if_stmt.test, &env)?;
                    let yes = self.block(&if_stmt.body, &env)?;
                    let no_stmts = if !if_stmt.orelse.is_empty() {
                        if_stmt.orelse.as_slice()
                    } else {
                        tail
                    };
                    let no = self.block(no_stmts, &env)?;
                    return self.diagram.ite(cond, yes, no);
                }
                _ => {
                    return Err(problem(
                        self.source,
                        statement,
                        format!("unsupported statement ({})", stmt_type_name(statement)),
                    ));
                }
            }
        }
        Err(RvcsError::msg(
            "all paths in a supported function must explicitly return a Boolean",
        ))
    }
}

/// Count `ast.expr` and `ast.stmt` nodes identically to Python's
/// `sum(isinstance(child, (ast.expr, ast.stmt)) for node in nodes for child in ast.walk(node))`.
fn expr_size(expr: &Expr) -> usize {
    match expr {
        Expr::Constant(_) | Expr::Name(_) => 1,
        Expr::UnaryOp(u) => 1 + expr_size(&u.operand),
        Expr::BoolOp(b) => 1 + b.values.iter().map(expr_size).sum::<usize>(),
        Expr::BinOp(b) => 1 + expr_size(&b.left) + expr_size(&b.right),
        Expr::Compare(c) => {
            1 + expr_size(&c.left) + c.comparators.iter().map(expr_size).sum::<usize>()
        }
        Expr::IfExp(i) => 1 + expr_size(&i.test) + expr_size(&i.body) + expr_size(&i.orelse),
        _ => 1,
    }
}

fn stmt_size(stmt: &Stmt) -> usize {
    match stmt {
        Stmt::Assign(a) => {
            1 + a.targets.iter().map(expr_size).sum::<usize>() + expr_size(&a.value)
        }
        Stmt::Return(r) => 1 + r.value.as_deref().map_or(0, expr_size),
        Stmt::If(i) => {
            1 + expr_size(&i.test)
                + stmts_size(&i.body)
                + stmts_size(&i.orelse)
        }
        _ => 1,
    }
}

fn stmts_size(stmts: &[Stmt]) -> usize {
    stmts.iter().map(stmt_size).sum()
}

fn all_names_in_essential(expr: &Expr, essential: &HashSet<String>) -> bool {
    match expr {
        Expr::Constant(_) => true,
        Expr::Name(n) => essential.contains(&identifier(n.id.as_str())),
        Expr::UnaryOp(u) => all_names_in_essential(&u.operand, essential),
        Expr::BoolOp(b) => b.values.iter().all(|v| all_names_in_essential(v, essential)),
        Expr::BinOp(b) => {
            all_names_in_essential(&b.left, essential)
                && all_names_in_essential(&b.right, essential)
        }
        Expr::Compare(c) => {
            all_names_in_essential(&c.left, essential)
                && c.comparators
                    .iter()
                    .all(|v| all_names_in_essential(v, essential))
        }
        Expr::IfExp(i) => {
            all_names_in_essential(&i.test, essential)
                && all_names_in_essential(&i.body, essential)
                && all_names_in_essential(&i.orelse, essential)
        }
        _ => false,
    }
}

/// Exact Python `ast.unparse` for the supported Boolean expression fragment.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Prec {
    Test = 1,
    Or = 2,
    And = 3,
    Not = 4,
    Cmp = 5,
    BitOr = 6,
    BitXor = 7,
    BitAnd = 8,
    Atom = 9,
}

impl Prec {
    fn next(self) -> Self {
        match self {
            Self::Test => Self::Or,
            Self::Or => Self::And,
            Self::And => Self::Not,
            Self::Not => Self::Cmp,
            Self::Cmp => Self::BitOr,
            Self::BitOr => Self::BitXor,
            Self::BitXor => Self::BitAnd,
            Self::BitAnd | Self::Atom => Self::Atom,
        }
    }
}

fn unparse_expr(expr: &Expr) -> String {
    let mut out = String::new();
    unparse_prec(expr, Prec::Test, &mut out);
    out
}

fn unparse_prec(expr: &Expr, ambient: Prec, out: &mut String) {
    let node_prec = match expr {
        Expr::IfExp(_) => Prec::Test,
        Expr::BoolOp(b) => match b.op {
            BoolOp::Or => Prec::Or,
            BoolOp::And => Prec::And,
        },
        Expr::UnaryOp(_) => Prec::Not,
        Expr::Compare(_) => Prec::Cmp,
        Expr::BinOp(b) => match b.op {
            Operator::BitOr => Prec::BitOr,
            Operator::BitXor => Prec::BitXor,
            Operator::BitAnd => Prec::BitAnd,
            _ => Prec::Atom,
        },
        _ => Prec::Atom,
    };

    let parens = node_prec < ambient;
    if parens {
        out.push('(');
    }

    match expr {
        Expr::Constant(c) => match c.value {
            Constant::Bool(true) => out.push_str("True"),
            Constant::Bool(false) => out.push_str("False"),
            _ => {}
        },
        Expr::Name(n) => out.push_str(&identifier(n.id.as_str())),
        Expr::UnaryOp(u) => {
            out.push_str("not ");
            unparse_prec(&u.operand, Prec::Not, out);
        }
        Expr::BoolOp(b) => {
            let op_str = match b.op {
                BoolOp::And => " and ",
                BoolOp::Or => " or ",
            };
            // Python `_ast_unparse.py` traverses BoolOp values with increasing precedence if nested same-op occurs.
            let mut req = node_prec.next();
            for (i, val) in b.values.iter().enumerate() {
                if i > 0 {
                    out.push_str(op_str);
                }
                unparse_prec(val, req, out);
                let _ = &mut req;
            }
        }
        Expr::BinOp(b) => {
            let op_str = match b.op {
                Operator::BitOr => " | ",
                Operator::BitXor => " ^ ",
                Operator::BitAnd => " & ",
                _ => " ? ",
            };
            unparse_prec(&b.left, node_prec, out);
            out.push_str(op_str);
            unparse_prec(&b.right, node_prec.next(), out);
        }
        Expr::Compare(c) => {
            let op_str = match c.ops[0] {
                CmpOp::Eq => " == ",
                CmpOp::NotEq => " != ",
                _ => " ? ",
            };
            unparse_prec(&c.left, Prec::Cmp.next(), out);
            out.push_str(op_str);
            unparse_prec(&c.comparators[0], Prec::Cmp.next(), out);
        }
        Expr::IfExp(i) => {
            unparse_prec(&i.body, Prec::Test.next(), out);
            out.push_str(" if ");
            unparse_prec(&i.test, Prec::Test.next(), out);
            out.push_str(" else ");
            unparse_prec(&i.orelse, Prec::Test, out);
        }
        _ => {}
    }

    if parens {
        out.push(')');
    }
}

fn parse_eval_expr(src: &str) -> Option<Expr> {
    match parse(src, Mode::Expression, "<eval>").ok()? {
        Mod::Expression(e) => Some(*e.body),
        _ => None,
    }
}

fn seek_rewrite(
    diagram: &mut Diagram,
    recorded_exprs: &[(NodeRef, Expr)],
    root: NodeRef,
    body: &[Stmt],
    essential: &HashSet<String>,
) -> Result<Option<Value>> {
    let mut choices: BTreeSet<String> = BTreeSet::new();
    for (r, node) in recorded_exprs {
        if *r == root && all_names_in_essential(node, essential) {
            choices.insert(unparse_expr(node));
        }
    }
    if let Some(printed) = diagram.expression(root, 3000)? {
        choices.insert(printed);
    }

    let old_size = stmts_size(body);
    let vars = diagram.variables.clone();
    let mut best: Option<(usize, usize, String)> = None;

    for candidate_src in choices {
        let Some(node) = parse_eval_expr(&candidate_src) else {
            continue;
        };
        let expression = unparse_expr(&node);
        let Some(printed) = parse_eval_expr(&expression) else {
            continue;
        };
        let new_size = 1 + expr_size(&printed);
        if new_size >= old_size {
            continue;
        }
        let mut verifier = Compiler::new(&expression, diagram);
        let Ok(compiled_ref) = verifier.expr(&printed, &vars) else {
            continue;
        };
        if compiled_ref != root {
            continue;
        }
        let score = (new_size, expression.chars().count(), expression);
        if best.as_ref().is_none_or(|b| score < *b) {
            best = Some(score);
        }
    }

    let Some((new_nodes, _, expr_str)) = best else {
        return Ok(None);
    };
    Ok(Some(json!({
        "return_statement": format!("return {expr_str}"),
        "old_nodes": old_size,
        "new_nodes": new_nodes,
        "verified_on": "all Boolean assignments",
    })))
}

fn domain_fields(d: &Diagram, distribution: &InputLaw) -> serde_json::Map<String, Value> {
    let mut m = serde_json::Map::new();
    m.insert("model".to_string(), json!(MODEL));
    m.insert("observation".to_string(), json!("Boolean return"));
    m.insert("input_order".to_string(), json!(d.names));
    let dom = BigUint::from(1u8) << d.names.len();
    let dom_val: Value = if let Ok(u) = u64::try_from(&dom) {
        json!(u)
    } else {
        serde_json::from_str(&dom.to_string()).unwrap_or(json!(0))
    };
    m.insert("domain_size".to_string(), dom_val);
    for (k, v) in distribution.description() {
        m.insert(k.clone(), v.clone());
    }
    m
}

pub fn analyze(
    raw_source: &[u8],
    name: &str,
    probabilities: &BTreeMap<String, Rat>,
    workload: Option<&StrictJson>,
) -> Result<serde_json::Map<String, Value>> {
    let source = decode_python_source(raw_source)?;
    let (names, body) = definition(&source, name)?;
    let mut d = Diagram::new(names.clone(), Diagram::DEFAULT_LIMIT)?;
    let mut distribution = input_law(&d, probabilities, workload)?;
    let vars = d.variables.clone();

    let (root, recorded_exprs) = {
        let mut compiler = Compiler::new(&source, &mut d);
        let r = compiler.block(&body, &vars)?;
        (r, compiler.expressions)
    };

    let mut inputs = Vec::with_capacity(names.len());
    let mut essential = HashSet::new();

    for (level, key) in names.iter().enumerate() {
        let lo = d.restrict(root, level, false)?;
        let hi = d.restrict(root, level, true)?;
        let changed = d.xor(lo, hi)?;
        let witness_opt = d.witness(changed);
        let example = match witness_opt {
            None => Value::Null,
            Some(ref w) => {
                let mut fixed = serde_json::Map::new();
                for (k, &v) in w {
                    if k != key {
                        fixed.insert(k.clone(), json!(v));
                    }
                }
                json!({
                    "fixed": fixed,
                    "output_when_false": d.evaluate(lo, w),
                    "output_when_true": d.evaluate(hi, w),
                })
            }
        };
        let removable = lo == hi;
        if !removable {
            essential.insert(key.clone());
        }
        let mut row = serde_json::Map::new();
        row.insert("input".to_string(), json!(key));
        row.insert("removable_from_body".to_string(), json!(removable));
        for (mk, mv) in distribution.measure(&d, root, level, lo, hi, changed) {
            row.insert(mk, mv);
        }
        row.insert("witness".to_string(), example);
        inputs.push(Value::Object(row));
    }

    let behavior_id = d.digest(root);
    let out_true_prob = rat_str(&distribution.mass(&d, root));
    let rewrite = seek_rewrite(&mut d, &recorded_exprs, root, &body, &essential)?;

    let mut report = domain_fields(&d, &distribution);
    report.insert("function".to_string(), json!(identifier(name)));
    report.insert("behavior_id".to_string(), json!(behavior_id));
    report.insert("output_true_probability".to_string(), json!(out_true_prob));
    report.insert("inputs".to_string(), Value::Array(inputs));
    report.insert("rewrite".to_string(), rewrite.unwrap_or(Value::Null));
    Ok(report)
}

pub fn compare(
    old_raw: &[u8],
    new_raw: &[u8],
    name: &str,
    probabilities: &BTreeMap<String, Rat>,
    workload: Option<&StrictJson>,
) -> Result<serde_json::Map<String, Value>> {
    let old_source = decode_python_source(old_raw)?;
    let new_source = decode_python_source(new_raw)?;
    let (old_names, old_body) = definition(&old_source, name)?;
    let (new_names, new_body) = definition(&new_source, name)?;
    if new_names != old_names {
        return Err(RvcsError::msg(format!(
            "input interfaces differ: {old_names:?} versus {new_names:?}"
        )));
    }
    let mut d = Diagram::new(old_names, Diagram::DEFAULT_LIMIT)?;
    let mut distribution = input_law(&d, probabilities, workload)?;
    let vars = d.variables.clone();

    let old_root = Compiler::new(&old_source, &mut d).block(&old_body, &vars)?;
    let new_root = Compiler::new(&new_source, &mut d).block(&new_body, &vars)?;
    let changed = d.xor(old_root, new_root)?;
    let witness = match d.witness(changed) {
        None => Value::Null,
        Some(ref assignment) => {
            json!({
                "input": assignment,
                "old_return": d.evaluate(old_root, assignment),
                "new_return": d.evaluate(new_root, assignment),
            })
        }
    };

    let mut report = domain_fields(&d, &distribution);
    report.insert("function".to_string(), json!(identifier(name)));
    report.insert("old_behavior_id".to_string(), json!(d.digest(old_root)));
    report.insert("new_behavior_id".to_string(), json!(d.digest(new_root)));
    report.insert("equivalent".to_string(), json!(old_root == new_root));
    report.insert(
        "probability_changed".to_string(),
        json!(rat_str(&distribution.mass(&d, changed))),
    );
    report.insert("witness".to_string(), witness);
    Ok(report)
}
