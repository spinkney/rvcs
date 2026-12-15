use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as FmtWrite;

use num_bigint::{BigInt, BigUint};
use num_traits::Signed;
use rustpython_ast::Ranged;
use rustpython_ast::{BoolOp, CmpOp, Constant, Expr, Mod, Operator, Stmt, UnaryOp};
use rustpython_parser::lexer::{LexicalError, LexicalErrorType, lex};
use rustpython_parser::{Mode, Tok, parse, parse_tokens};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use unicode_normalization::UnicodeNormalization;

use crate::diagram::{Diagram, NodeRef};
use crate::error::{Result, RvcsError};
use crate::json_util::StrictJson;
use crate::rational::{Rat, rat_str};
use crate::workload::{InputLaw, bigint_to_json_int, input_law};

pub const MODEL: &str = "rvcs/boolean-return/v1";
pub const CATEGORICAL_MODEL: &str = "rvcs/categorical-return/v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueKind {
    Bool,
    Int,
    Str,
}

impl ValueKind {
    fn observation_name(self) -> &'static str {
        match self {
            Self::Bool => "Boolean return",
            Self::Int => "integer return",
            Self::Str => "string return",
        }
    }

    fn type_label(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::Int => "int",
            Self::Str => "str",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Atom {
    Bool(bool),
    Int(BigInt),
    Str(String),
}

impl Atom {
    pub fn kind(&self) -> ValueKind {
        match self {
            Self::Bool(_) => ValueKind::Bool,
            Self::Int(_) => ValueKind::Int,
            Self::Str(_) => ValueKind::Str,
        }
    }

    pub fn to_json(&self) -> Value {
        match self {
            Self::Bool(b) => json!(*b),
            Self::Int(n) => bigint_to_json_int(n),
            Self::Str(s) => json!(s),
        }
    }

    pub fn distribution_key(&self) -> String {
        match self {
            Self::Bool(true) => "True".to_string(),
            Self::Bool(false) => "False".to_string(),
            Self::Int(n) => n.to_string(),
            Self::Str(s) => s.clone(),
        }
    }

    pub fn python_repr(&self) -> String {
        match self {
            Self::Bool(true) => "True".to_string(),
            Self::Bool(false) => "False".to_string(),
            Self::Int(n) => n.to_string(),
            Self::Str(s) => format_py_str(s),
        }
    }
}

fn format_py_str(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for ch in s.chars() {
        if ch == quote || ch == '\\' {
            out.push('\\');
            out.push(ch);
        } else if ch == '\n' {
            out.push_str("\\n");
        } else if ch == '\r' {
            out.push_str("\\r");
        } else if ch == '\t' {
            out.push_str("\\t");
        } else if (ch as u32) < 0x20 || (ch as u32) == 0x7f {
            let _ = write!(out, "\\x{:02x}", ch as u32);
        } else {
            out.push(ch);
        }
    }
    out.push(quote);
    out
}

fn python_atom_eq(a: &Atom, b: &Atom) -> bool {
    match (a, b) {
        (Atom::Bool(x), Atom::Bool(y)) => x == y,
        (Atom::Int(x), Atom::Int(y)) => x == y,
        (Atom::Str(x), Atom::Str(y)) => x == y,
        (Atom::Bool(x), Atom::Int(y)) | (Atom::Int(y), Atom::Bool(x)) => {
            *y == BigInt::from(u8::from(*x))
        }
        _ => false,
    }
}

#[derive(Debug, Clone)]
enum SymVal {
    Bool(NodeRef),
    /// Nonempty, sorted by `Atom`, every guard `!= 0`, pairwise disjoint and summing to `1`.
    Cases(Vec<(Atom, NodeRef)>),
}

impl SymVal {
    fn from_atom(atom: Atom) -> Self {
        match atom {
            Atom::Bool(b) => Self::Bool(usize::from(b)),
            other => Self::Cases(vec![(other, 1)]),
        }
    }

    fn from_cases(cases: Vec<(Atom, NodeRef)>) -> Self {
        if cases.iter().all(|(a, _)| matches!(a, Atom::Bool(_))) {
            let true_guard = cases
                .into_iter()
                .find_map(|(a, r)| (a == Atom::Bool(true)).then_some(r))
                .unwrap_or(0);
            Self::Bool(true_guard)
        } else {
            Self::Cases(cases)
        }
    }

    fn to_cases(&self, d: &mut Diagram) -> Result<Vec<(Atom, NodeRef)>> {
        match self {
            Self::Cases(v) => Ok(v.clone()),
            Self::Bool(0) => Ok(vec![(Atom::Bool(false), 1)]),
            Self::Bool(1) => Ok(vec![(Atom::Bool(true), 1)]),
            Self::Bool(r) => Ok(vec![
                (Atom::Bool(false), d.negate(*r)?),
                (Atom::Bool(true), *r),
            ]),
        }
    }

    fn as_bool<R: Ranged>(&self, source: &str, node: &R) -> Result<NodeRef> {
        match self {
            Self::Bool(r) => Ok(*r),
            Self::Cases(v) if v.iter().all(|(a, _)| matches!(a, Atom::Bool(_))) => Ok(v
                .iter()
                .find_map(|(a, r)| (*a == Atom::Bool(true)).then_some(*r))
                .unwrap_or(0)),
            _ => Err(problem(
                source,
                node,
                "expected a Boolean condition or operand",
            )),
        }
    }

    fn homogeneous_kind(&self) -> Option<ValueKind> {
        match self {
            Self::Bool(_) => Some(ValueKind::Bool),
            Self::Cases(v) => {
                let first = v.first()?.0.kind();
                v.iter().all(|(a, _)| a.kind() == first).then_some(first)
            }
        }
    }

    fn ite(d: &mut Diagram, cond: NodeRef, yes: &Self, no: &Self) -> Result<Self> {
        if cond == 1 {
            return Ok(yes.clone());
        }
        if cond == 0 {
            return Ok(no.clone());
        }
        if let (Self::Bool(y), Self::Bool(n)) = (yes, no) {
            return Ok(Self::Bool(d.ite(cond, *y, *n)?));
        }
        let yc = yes.to_cases(d)?;
        let nc = no.to_cases(d)?;
        let mut merged = Vec::with_capacity(yc.len() + nc.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < yc.len() && j < nc.len() {
            match yc[i].0.cmp(&nc[j].0) {
                std::cmp::Ordering::Equal => {
                    let g = d.ite(cond, yc[i].1, nc[j].1)?;
                    if g != 0 {
                        merged.push((yc[i].0.clone(), g));
                    }
                    i += 1;
                    j += 1;
                }
                std::cmp::Ordering::Less => {
                    let g = d.ite(cond, yc[i].1, 0)?;
                    if g != 0 {
                        merged.push((yc[i].0.clone(), g));
                    }
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    let g = d.ite(cond, 0, nc[j].1)?;
                    if g != 0 {
                        merged.push((nc[j].0.clone(), g));
                    }
                    j += 1;
                }
            }
        }
        while i < yc.len() {
            let g = d.ite(cond, yc[i].1, 0)?;
            if g != 0 {
                merged.push((yc[i].0.clone(), g));
            }
            i += 1;
        }
        while j < nc.len() {
            let g = d.ite(cond, 0, nc[j].1)?;
            if g != 0 {
                merged.push((nc[j].0.clone(), g));
            }
            j += 1;
        }
        Ok(Self::from_cases(merged))
    }

    fn eq_op(d: &mut Diagram, left: &Self, right: &Self) -> Result<NodeRef> {
        if let (Self::Bool(l), Self::Bool(r)) = (left, right) {
            let x = d.xor(*l, *r)?;
            return d.negate(x);
        }
        let lc = left.to_cases(d)?;
        let rc = right.to_cases(d)?;
        let mut acc: NodeRef = 0;
        for (al, gl) in &lc {
            for (ar, gr) in &rc {
                if python_atom_eq(al, ar) {
                    let both = d.ite(*gl, *gr, 0)?;
                    acc = d.ite(acc, 1, both)?;
                }
            }
        }
        Ok(acc)
    }

    fn exact_equal(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Cases(a), Self::Cases(b)) => a == b,
            _ => false,
        }
    }
}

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

fn parse_type_annotation(expr: &Expr) -> Option<ValueKind> {
    let Expr::Name(n) = expr else {
        return None;
    };
    match identifier(n.id.as_str()).as_str() {
        "bool" => Some(ValueKind::Bool),
        "int" => Some(ValueKind::Int),
        "str" => Some(ValueKind::Str),
        _ => None,
    }
}

fn decode_python_source(raw: &[u8]) -> Result<String> {
    let s = std::str::from_utf8(raw)
        .map_err(|e| RvcsError::msg(format!("invalid UTF-8 in Python source: {e}")))?;
    let bom = s.starts_with('\u{feff}');
    let s = s.strip_prefix('\u{feff}').unwrap_or(s);
    let source = s.replace("\r\n", "\n").replace('\r', "\n");
    // Python can select a different decoder even when the bytes are valid UTF-8.
    for line in source.lines().take(2) {
        let line = line.trim_start_matches([' ', '\t', '\x0c']);
        if line.is_empty() {
            continue;
        }
        if !line.starts_with('#') {
            break;
        }
        for (pos, _) in line.match_indices("coding") {
            let Some(tail) = line[pos + "coding".len()..].strip_prefix([':', '=']) else {
                continue;
            };
            let encoding = tail
                .trim_start_matches([' ', '\t'])
                .split(|c: char| !c.is_ascii_alphanumeric() && !matches!(c, '-' | '_' | '.'))
                .next()
                .unwrap_or_default();
            match encoding.to_ascii_lowercase().as_str() {
                "" | "utf-8" | "utf_8" => {}
                "utf8" if !bom => {}
                _ => {
                    return Err(RvcsError::msg(format!(
                        "unsupported source encoding {encoding:?}"
                    )));
                }
            }
        }
    }
    Ok(source)
}

// RustPython maps surrogate escapes to U+FFFD, which would merge distinct Python strings.
// Inspect the token before the parser decodes it. An escaped backslash consumes both bytes.
fn has_surrogate_escape(text: &str) -> bool {
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            continue;
        }
        let width = match chars.next() {
            Some('u') => 4,
            Some('U') => 8,
            _ => continue,
        };
        if let Some(digits) = chars.as_str().get(..width)
            && matches!(u32::from_str_radix(digits, 16), Ok(0xd800..=0xdfff))
        {
            return true;
        }
    }
    false
}

// A binding anywhere in the function makes that name local on every path.
fn collect_locals(body: &[Stmt], names: &mut HashSet<String>) {
    for stmt in body {
        match stmt {
            Stmt::Assign(assign) => {
                for target in &assign.targets {
                    if let Expr::Name(n) = target {
                        names.insert(identifier(n.id.as_str()));
                    }
                }
            }
            Stmt::If(branch) => {
                collect_locals(&branch.body, names);
                collect_locals(&branch.orelse, names);
            }
            _ => {}
        }
    }
}

#[derive(Clone)]
struct ParsedFunction {
    locals: HashSet<String>,
    params: Vec<(String, Option<ValueKind>)>,
    returns: Option<ValueKind>,
    body: Vec<Stmt>,
}

type ModuleDefs = HashMap<String, ParsedFunction>;

fn parse_module_functions(
    source: &str,
    target_name: &str,
) -> Result<(Vec<String>, ParsedFunction, ModuleDefs)> {
    let tokens = lex(source, Mode::Module).map(|item| {
        let (token, range) = item?;
        if let Tok::String { value, kind, .. } = &token
            && !kind.is_raw()
            && !kind.is_any_bytes()
            && has_surrogate_escape(value)
        {
            return Err(LexicalError::new(
                LexicalErrorType::OtherError("unsupported Unicode surrogate escape".into()),
                range.start(),
            ));
        }
        Ok((token, range))
    });
    let parsed = parse_tokens(tokens, Mode::Module, "<rvcs-source>")
        .map_err(|e| RvcsError::msg(format!("syntax error: {e}")))?;
    let Mod::Module(module) = parsed else {
        return Err(RvcsError::msg("expected a Python module"));
    };

    let normalized_target = identifier(target_name);
    let mut definitions: ModuleDefs = HashMap::new();
    let mut target_ast_for_span: Option<rustpython_ast::StmtFunctionDef> = None;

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

        let mut params = Vec::with_capacity(args.args.len());
        let mut seen_params = HashSet::with_capacity(args.args.len());
        for arg in &args.args {
            let p_name = identifier(arg.def.arg.as_str());
            if !seen_params.insert(p_name.clone()) {
                return Err(problem(source, &func, "duplicate parameter name"));
            }
            let p_kind = if let Some(ref ann) = arg.def.annotation {
                let Some(kind) = parse_type_annotation(ann) else {
                    return Err(problem(
                        source,
                        ann.as_ref(),
                        "supported annotations are bool, int and str",
                    ));
                };
                if fn_name == normalized_target && kind != ValueKind::Bool {
                    return Err(problem(
                        source,
                        ann.as_ref(),
                        "the selected entry function requires Boolean parameters",
                    ));
                }
                Some(kind)
            } else {
                None
            };
            params.push((p_name, p_kind));
        }

        let returns = if let Some(ref ret_ann) = func.returns {
            let Some(kind) = parse_type_annotation(ret_ann) else {
                return Err(problem(
                    source,
                    ret_ann.as_ref(),
                    "supported annotations are bool, int and str",
                ));
            };
            Some(kind)
        } else {
            None
        };

        let body = if func.body.first().is_some_and(is_docstring) {
            func.body.iter().skip(1).cloned().collect()
        } else {
            func.body.clone()
        };

        if fn_name == normalized_target {
            target_ast_for_span = Some(func);
        }
        let mut locals = seen_params;
        collect_locals(&body, &mut locals);
        definitions.insert(
            fn_name,
            ParsedFunction {
                locals,
                params,
                returns,
                body,
            },
        );
    }

    let Some(target) = definitions.get(&normalized_target).cloned() else {
        return Err(RvcsError::msg(format!(
            "function {target_name:?} does not occur in the selected file"
        )));
    };
    let names: Vec<String> = target.params.iter().map(|(n, _)| n.clone()).collect();
    if names.len() > 128 {
        if let Some(ref t_node) = target_ast_for_span {
            return Err(problem(
                source,
                t_node,
                "the prototype supports at most 128 Boolean inputs",
            ));
        }
        return Err(RvcsError::msg(
            "the prototype supports at most 128 Boolean inputs",
        ));
    }
    Ok((names, target, definitions))
}

struct Compiler<'a> {
    source: &'a str,
    diagram: &'a mut Diagram,
    defs: &'a ModuleDefs,
    call_stack: Vec<String>,
    active_params: HashSet<String>,
    expressions: Vec<(SymVal, Expr)>,
}

impl<'a> Compiler<'a> {
    fn new(
        source: &'a str,
        diagram: &'a mut Diagram,
        defs: &'a ModuleDefs,
        entry_name: &str,
        entry_params: &[String],
    ) -> Self {
        Self {
            source,
            diagram,
            defs,
            call_stack: vec![entry_name.to_string()],
            active_params: entry_params.iter().cloned().collect(),
            expressions: Vec::new(),
        }
    }

    fn expr(&mut self, node: &Expr, env: &HashMap<String, SymVal>) -> Result<SymVal> {
        let r = self.eval_expr(node, env)?;
        if self.call_stack.len() == 1 {
            self.expressions.push((r.clone(), node.clone()));
        }
        Ok(r)
    }

    fn eval_expr(&mut self, node: &Expr, env: &HashMap<String, SymVal>) -> Result<SymVal> {
        match node {
            Expr::Constant(c) => match &c.value {
                Constant::Bool(b) => Ok(SymVal::Bool(usize::from(*b))),
                Constant::Int(n) => Ok(SymVal::from_atom(Atom::Int(n.clone()))),
                Constant::Str(s) => Ok(SymVal::from_atom(Atom::Str(s.clone()))),
                _ => Err(problem(
                    self.source,
                    node,
                    format!("unsupported expression ({})", expr_type_name(node)),
                )),
            },
            Expr::Name(n) => {
                let id = identifier(n.id.as_str());
                env.get(&id).cloned().ok_or_else(|| {
                    problem(self.source, node, format!("unknown or unbound name {id:?}"))
                })
            }
            Expr::UnaryOp(u) => match u.op {
                UnaryOp::Not => {
                    let val = self.expr(&u.operand, env)?;
                    let b = val.as_bool(self.source, node)?;
                    Ok(SymVal::Bool(self.diagram.negate(b)?))
                }
                UnaryOp::USub | UnaryOp::UAdd => {
                    let val = self.expr(&u.operand, env)?;
                    if val.homogeneous_kind() != Some(ValueKind::Int) {
                        return Err(problem(
                            self.source,
                            node,
                            "unary +/- requires an integer operand",
                        ));
                    }
                    let SymVal::Cases(cases) = val else {
                        unreachable!()
                    };
                    if matches!(u.op, UnaryOp::UAdd) {
                        return Ok(SymVal::Cases(cases));
                    }
                    let mut negated: Vec<(Atom, NodeRef)> = cases
                        .into_iter()
                        .map(|(atom, g)| match atom {
                            Atom::Int(n) => (Atom::Int(-n), g),
                            other => (other, g),
                        })
                        .collect();
                    negated.sort_by(|a, b| a.0.cmp(&b.0));
                    Ok(SymVal::Cases(negated))
                }
                _ => Err(problem(
                    self.source,
                    node,
                    format!("unsupported expression ({})", expr_type_name(node)),
                )),
            },
            Expr::BoolOp(b) => {
                let mut values = Vec::with_capacity(b.values.len());
                for part in &b.values {
                    let v = self.expr(part, env)?;
                    values.push(v.as_bool(self.source, part)?);
                }
                let mut result = values[0];
                for &val in &values[1..] {
                    result = match b.op {
                        BoolOp::And => self.diagram.ite(result, val, 0)?,
                        BoolOp::Or => self.diagram.ite(result, 1, val)?,
                    };
                }
                Ok(SymVal::Bool(result))
            }
            Expr::BinOp(b) => match b.op {
                Operator::BitAnd => {
                    let lv = self.expr(&b.left, env)?;
                    let rv = self.expr(&b.right, env)?;
                    let left = lv.as_bool(self.source, b.left.as_ref())?;
                    let right = rv.as_bool(self.source, b.right.as_ref())?;
                    Ok(SymVal::Bool(self.diagram.ite(left, right, 0)?))
                }
                Operator::BitOr => {
                    let lv = self.expr(&b.left, env)?;
                    let rv = self.expr(&b.right, env)?;
                    let left = lv.as_bool(self.source, b.left.as_ref())?;
                    let right = rv.as_bool(self.source, b.right.as_ref())?;
                    Ok(SymVal::Bool(self.diagram.ite(left, 1, right)?))
                }
                Operator::BitXor => {
                    let lv = self.expr(&b.left, env)?;
                    let rv = self.expr(&b.right, env)?;
                    let left = lv.as_bool(self.source, b.left.as_ref())?;
                    let right = rv.as_bool(self.source, b.right.as_ref())?;
                    Ok(SymVal::Bool(self.diagram.xor(left, right)?))
                }
                _ => Err(problem(
                    self.source,
                    node,
                    format!("unsupported expression ({})", expr_type_name(node)),
                )),
            },
            Expr::Compare(c) if c.ops.len() == 1 && c.comparators.len() == 1 => match c.ops[0] {
                CmpOp::Eq => {
                    let left = self.expr(&c.left, env)?;
                    let right = self.expr(&c.comparators[0], env)?;
                    let eq = SymVal::eq_op(self.diagram, &left, &right)?;
                    Ok(SymVal::Bool(eq))
                }
                CmpOp::NotEq => {
                    let left = self.expr(&c.left, env)?;
                    let right = self.expr(&c.comparators[0], env)?;
                    let eq = SymVal::eq_op(self.diagram, &left, &right)?;
                    Ok(SymVal::Bool(self.diagram.negate(eq)?))
                }
                _ => Err(problem(
                    self.source,
                    node,
                    format!("unsupported expression ({})", expr_type_name(node)),
                )),
            },
            Expr::IfExp(if_exp) => {
                let cv = self.expr(&if_exp.test, env)?;
                let cond = cv.as_bool(self.source, if_exp.test.as_ref())?;
                let yes = self.expr(&if_exp.body, env)?;
                let no = self.expr(&if_exp.orelse, env)?;
                SymVal::ite(self.diagram, cond, &yes, &no)
            }
            Expr::Call(call) => {
                let Expr::Name(fn_ident) = call.func.as_ref() else {
                    return Err(problem(
                        self.source,
                        node,
                        "only plain calls to functions in the same module are supported",
                    ));
                };
                let callee_name = identifier(fn_ident.id.as_str());
                let current = self.call_stack.last().expect("active function");
                if self.defs[current].locals.contains(&callee_name) {
                    return Err(problem(
                        self.source,
                        node,
                        format!("{callee_name:?} names a local variable or parameter, not a function"),
                    ));
                }
                let Some(callee) = self.defs.get(&callee_name) else {
                    return Err(problem(
                        self.source,
                        node,
                        format!("unknown helper function {callee_name:?}"),
                    ));
                };
                if self.call_stack.contains(&callee_name) {
                    return Err(problem(
                        self.source,
                        node,
                        format!("recursive call to {callee_name:?} is outside the fragment"),
                    ));
                }
                if call.args.len() > callee.params.len() {
                    return Err(problem(
                        self.source,
                        node,
                        format!(
                            "{callee_name:?} expects {} arguments, got {}",
                            callee.params.len(),
                            call.args.len()
                        ),
                    ));
                }

                let mut bound: Vec<Option<SymVal>> = vec![None; callee.params.len()];
                for (pos, arg_expr) in call.args.iter().enumerate() {
                    if matches!(arg_expr, Expr::Starred(_)) {
                        return Err(problem(
                            self.source,
                            arg_expr,
                            "starred call arguments are outside the fragment",
                        ));
                    }
                    bound[pos] = Some(self.expr(arg_expr, env)?);
                }
                for kw in &call.keywords {
                    let Some(ref raw_kw) = kw.arg else {
                        return Err(problem(
                            self.source,
                            kw,
                            "keyword unpacking is outside the fragment",
                        ));
                    };
                    let kw_name = identifier(raw_kw.as_str());
                    let Some(pos) = callee.params.iter().position(|(p, _)| *p == kw_name) else {
                        return Err(problem(
                            self.source,
                            kw,
                            format!("unexpected keyword argument {kw_name:?} for {callee_name:?}"),
                        ));
                    };
                    if bound[pos].is_some() {
                        return Err(problem(
                            self.source,
                            kw,
                            format!("multiple values for parameter {kw_name:?} in {callee_name:?}"),
                        ));
                    }
                    bound[pos] = Some(self.expr(&kw.value, env)?);
                }

                let mut callee_env = HashMap::with_capacity(callee.params.len());
                let mut callee_param_names = HashSet::with_capacity(callee.params.len());
                for ((p_name, p_ann), val_opt) in callee.params.iter().zip(bound) {
                    let Some(val) = val_opt else {
                        return Err(problem(
                            self.source,
                            node,
                            format!("missing argument for parameter {p_name:?} in {callee_name:?}"),
                        ));
                    };
                    if let Some(expected_kind) = p_ann {
                        if val.homogeneous_kind() != Some(*expected_kind) {
                            return Err(problem(
                                self.source,
                                node,
                                format!(
                                    "parameter {p_name:?} of {callee_name:?} requires {}",
                                    expected_kind.type_label()
                                ),
                            ));
                        }
                    }
                    callee_param_names.insert(p_name.clone());
                    callee_env.insert(p_name.clone(), val);
                }

                let saved_params = std::mem::replace(&mut self.active_params, callee_param_names);
                self.call_stack.push(callee_name.clone());
                let call_result = self.block(&callee.body, &callee_env);
                self.call_stack.pop();
                self.active_params = saved_params;
                let ret_val = call_result?;

                if let Some(expected_ret) = callee.returns {
                    if ret_val.homogeneous_kind() != Some(expected_ret) {
                        return Err(problem(
                            self.source,
                            node,
                            format!(
                                "helper {callee_name:?} is annotated -> {}, got incompatible return",
                                expected_ret.type_label()
                            ),
                        ));
                    }
                }
                Ok(ret_val)
            }
            _ => Err(problem(
                self.source,
                node,
                format!("unsupported expression ({})", expr_type_name(node)),
            )),
        }
    }

    fn block(&mut self, body: &[Stmt], incoming: &HashMap<String, SymVal>) -> Result<SymVal> {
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
                    if self.active_params.contains(&var_name) {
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
                            "expected a final return with a value",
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
                    let cv = self.expr(&if_stmt.test, &env)?;
                    let cond = cv.as_bool(self.source, if_stmt.test.as_ref())?;
                    let yes = self.block(&if_stmt.body, &env)?;
                    let no_stmts = if !if_stmt.orelse.is_empty() {
                        if_stmt.orelse.as_slice()
                    } else {
                        tail
                    };
                    let no = self.block(no_stmts, &env)?;
                    return SymVal::ite(self.diagram, cond, &yes, &no);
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
            "all paths in a supported function must explicitly return a value",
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
        Expr::Call(c) => {
            1 + expr_size(&c.func)
                + c.args.iter().map(expr_size).sum::<usize>()
                + c.keywords.iter().map(|k| expr_size(&k.value)).sum::<usize>()
        }
        _ => 1,
    }
}

fn stmt_size(stmt: &Stmt) -> usize {
    match stmt {
        Stmt::Assign(a) => {
            1 + a.targets.iter().map(expr_size).sum::<usize>() + expr_size(&a.value)
        }
        Stmt::Return(r) => 1 + r.value.as_deref().map_or(0, expr_size),
        Stmt::If(i) => 1 + expr_size(&i.test) + stmts_size(&i.body) + stmts_size(&i.orelse),
        _ => 1,
    }
}

fn stmts_size(stmts: &[Stmt]) -> usize {
    stmts.iter().map(stmt_size).sum()
}

fn all_names_in_essential(
    expr: &Expr,
    essential: &HashSet<String>,
    all_params: &HashSet<String>,
    defs: &ModuleDefs,
) -> bool {
    match expr {
        Expr::Constant(_) => true,
        Expr::Name(n) => essential.contains(&identifier(n.id.as_str())),
        Expr::UnaryOp(u) => all_names_in_essential(&u.operand, essential, all_params, defs),
        Expr::BoolOp(b) => b
            .values
            .iter()
            .all(|v| all_names_in_essential(v, essential, all_params, defs)),
        Expr::BinOp(b) => {
            all_names_in_essential(&b.left, essential, all_params, defs)
                && all_names_in_essential(&b.right, essential, all_params, defs)
        }
        Expr::Compare(c) => {
            all_names_in_essential(&c.left, essential, all_params, defs)
                && c.comparators
                    .iter()
                    .all(|v| all_names_in_essential(v, essential, all_params, defs))
        }
        Expr::IfExp(i) => {
            all_names_in_essential(&i.test, essential, all_params, defs)
                && all_names_in_essential(&i.body, essential, all_params, defs)
                && all_names_in_essential(&i.orelse, essential, all_params, defs)
        }
        Expr::Call(c) => {
            let Expr::Name(fn_ident) = c.func.as_ref() else {
                return false;
            };
            let fn_name = identifier(fn_ident.id.as_str());
            !all_params.contains(&fn_name)
                && defs.contains_key(&fn_name)
                && c.args
                    .iter()
                    .all(|a| all_names_in_essential(a, essential, all_params, defs))
                && c.keywords
                    .iter()
                    .all(|k| k.arg.is_some() && all_names_in_essential(&k.value, essential, all_params, defs))
        }
        _ => false,
    }
}

/// Exact Python `ast.unparse` for the supported expression fragment.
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
    UnarySign = 9,
    Atom = 10,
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
            Self::BitAnd => Self::UnarySign,
            Self::UnarySign | Self::Atom => Self::Atom,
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
        Expr::UnaryOp(u) => match u.op {
            UnaryOp::Not => Prec::Not,
            UnaryOp::USub | UnaryOp::UAdd => Prec::UnarySign,
            _ => Prec::Atom,
        },
        Expr::Compare(_) => Prec::Cmp,
        Expr::BinOp(b) => match b.op {
            Operator::BitOr => Prec::BitOr,
            Operator::BitXor => Prec::BitXor,
            Operator::BitAnd => Prec::BitAnd,
            _ => Prec::Atom,
        },
        Expr::Constant(c) => match &c.value {
            Constant::Int(n) if n.is_negative() => Prec::UnarySign,
            _ => Prec::Atom,
        },
        _ => Prec::Atom,
    };

    let parens = node_prec < ambient;
    if parens {
        out.push('(');
    }

    match expr {
        Expr::Constant(c) => match &c.value {
            Constant::Bool(true) => out.push_str("True"),
            Constant::Bool(false) => out.push_str("False"),
            Constant::Int(n) => out.push_str(&n.to_string()),
            Constant::Str(s) => out.push_str(&format_py_str(s)),
            _ => {}
        },
        Expr::Name(n) => out.push_str(&identifier(n.id.as_str())),
        Expr::UnaryOp(u) => match u.op {
            UnaryOp::Not => {
                out.push_str("not ");
                unparse_prec(&u.operand, Prec::Not, out);
            }
            UnaryOp::USub => {
                out.push('-');
                unparse_prec(&u.operand, Prec::UnarySign, out);
            }
            UnaryOp::UAdd => {
                out.push('+');
                unparse_prec(&u.operand, Prec::UnarySign, out);
            }
            _ => {}
        },
        Expr::BoolOp(b) => {
            let op_str = match b.op {
                BoolOp::And => " and ",
                BoolOp::Or => " or ",
            };
            let req = node_prec.next();
            for (i, val) in b.values.iter().enumerate() {
                if i > 0 {
                    out.push_str(op_str);
                }
                unparse_prec(val, req, out);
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
        Expr::Call(c) => {
            unparse_prec(&c.func, Prec::Atom, out);
            out.push('(');
            let mut first = true;
            for arg in &c.args {
                if !first {
                    out.push_str(", ");
                }
                first = false;
                unparse_prec(arg, Prec::Test, out);
            }
            for kw in &c.keywords {
                if let Some(ref k) = kw.arg {
                    if !first {
                        out.push_str(", ");
                    }
                    first = false;
                    out.push_str(&identifier(k.as_str()));
                    out.push('=');
                    unparse_prec(&kw.value, Prec::Test, out);
                }
            }
            out.push(')');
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

fn synthesize_categorical_expr(d: &mut Diagram, cases: &[(Atom, NodeRef)]) -> Result<Option<String>> {
    if cases.is_empty() {
        return Ok(None);
    }
    if cases.len() == 1 {
        return Ok(Some(cases[0].0.python_repr()));
    }
    let mut expr = cases[0].0.python_repr();
    for (atom, guard) in &cases[1..] {
        let Some(cond_src) = d.expression(*guard, 1500)? else {
            return Ok(None);
        };
        let candidate = format!("({} if {cond_src} else {expr})", atom.python_repr());
        if candidate.chars().count() > 3000 {
            return Ok(None);
        }
        expr = candidate;
    }
    Ok(Some(expr))
}

fn seek_rewrite(
    diagram: &mut Diagram,
    defs: &ModuleDefs,
    entry_name: &str,
    entry_params: &[String],
    recorded_exprs: &[(SymVal, Expr)],
    target_val: &SymVal,
    body: &[Stmt],
    essential: &HashSet<String>,
) -> Result<Option<Value>> {
    let all_params: HashSet<String> = entry_params.iter().cloned().collect();
    let mut choices: BTreeSet<String> = BTreeSet::new();
    for (v, node) in recorded_exprs {
        if v.exact_equal(target_val) && all_names_in_essential(node, essential, &all_params, defs) {
            choices.insert(unparse_expr(node));
        }
    }
    match target_val {
        SymVal::Bool(root) => {
            if let Some(printed) = diagram.expression(*root, 3000)? {
                choices.insert(printed);
            }
        }
        SymVal::Cases(cases) => {
            if let Some(printed) = synthesize_categorical_expr(diagram, cases)? {
                choices.insert(printed);
            }
        }
    }

    let old_size = stmts_size(body);
    let vars: HashMap<String, SymVal> = diagram
        .variables
        .iter()
        .map(|(k, &r)| (k.clone(), SymVal::Bool(r)))
        .collect();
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
        let mut verifier =
            Compiler::new(&expression, diagram, defs, entry_name, entry_params);
        let Ok(compiled_val) = verifier.expr(&printed, &vars) else {
            continue;
        };
        if !compiled_val.exact_equal(target_val) {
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

fn domain_fields(
    d: &Diagram,
    distribution: &InputLaw,
    model_str: &str,
    observation_str: &str,
) -> serde_json::Map<String, Value> {
    let mut m = serde_json::Map::new();
    m.insert("model".to_string(), json!(model_str));
    m.insert("observation".to_string(), json!(observation_str));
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

fn categorical_digest(d: &Diagram, cases: &[(Atom, NodeRef)]) -> String {
    let mut h = Sha256::new();
    h.update(b"categorical\0");
    for (atom, guard) in cases {
        match atom {
            Atom::Bool(b) => {
                h.update(b"B");
                h.update([u8::from(*b)]);
            }
            Atom::Int(n) => {
                let s = n.to_string();
                h.update(b"I");
                h.update((s.len() as u64).to_be_bytes());
                h.update(s.as_bytes());
            }
            Atom::Str(s) => {
                h.update(b"S");
                h.update((s.len() as u64).to_be_bytes());
                h.update(s.as_bytes());
            }
        }
        h.update(d.digest(*guard).as_bytes());
        h.update(b"\0");
    }
    hex::encode(h.finalize())
}

fn restrict_cases(
    d: &mut Diagram,
    cases: &[(Atom, NodeRef)],
    level: usize,
    value: bool,
) -> Result<Vec<(Atom, NodeRef)>> {
    let mut out = Vec::with_capacity(cases.len());
    for (atom, guard) in cases {
        let r = d.restrict(*guard, level, value)?;
        if r != 0 {
            out.push((atom.clone(), r));
        }
    }
    Ok(out)
}

fn cases_disagreement(
    d: &mut Diagram,
    left: &[(Atom, NodeRef)],
    right: &[(Atom, NodeRef)],
) -> Result<NodeRef> {
    let mut same: NodeRef = 0;
    let (mut i, mut j) = (0usize, 0usize);
    while i < left.len() && j < right.len() {
        match left[i].0.cmp(&right[j].0) {
            std::cmp::Ordering::Equal => {
                let both = d.ite(left[i].1, right[j].1, 0)?;
                same = d.ite(same, 1, both)?;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    d.negate(same)
}

fn evaluate_cases<'a>(
    d: &Diagram,
    cases: &'a [(Atom, NodeRef)],
    assignment: &BTreeMap<String, bool>,
) -> &'a Atom {
    cases
        .iter()
        .find_map(|(atom, guard)| d.evaluate(*guard, assignment).then_some(atom))
        .unwrap_or(&cases[0].0)
}

pub fn analyze(
    raw_source: &[u8],
    name: &str,
    probabilities: &BTreeMap<String, Rat>,
    workload: Option<&StrictJson>,
) -> Result<serde_json::Map<String, Value>> {
    let source = decode_python_source(raw_source)?;
    let norm_name = identifier(name);
    let (names, target, defs) = parse_module_functions(&source, &norm_name)?;
    let mut d = Diagram::new(names.clone(), Diagram::DEFAULT_LIMIT)?;
    let mut distribution = input_law(&d, probabilities, workload)?;
    let vars: HashMap<String, SymVal> = d
        .variables
        .iter()
        .map(|(k, &r)| (k.clone(), SymVal::Bool(r)))
        .collect();

    let (result_val, recorded_exprs) = {
        let mut compiler = Compiler::new(&source, &mut d, &defs, &norm_name, &names);
        let r = compiler.block(&target.body, &vars)?;
        (r, compiler.expressions)
    };

    let Some(ret_kind) = result_val.homogeneous_kind() else {
        return Err(RvcsError::msg(
            "all return paths of an analyzed function must produce values of one type (bool, int or str)",
        ));
    };
    if let Some(expected_ret) = target.returns {
        if ret_kind != expected_ret {
            return Err(RvcsError::msg(format!(
                "function {norm_name:?} is annotated -> {}, got {} return",
                expected_ret.type_label(),
                ret_kind.type_label()
            )));
        }
    }

    if ret_kind == ValueKind::Bool {
        let root = match &result_val {
            SymVal::Bool(r) => *r,
            SymVal::Cases(v) => v
                .iter()
                .find_map(|(a, r)| (*a == Atom::Bool(true)).then_some(*r))
                .unwrap_or(0),
        };
        let norm_val = SymVal::Bool(root);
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
        let rewrite = seek_rewrite(
            &mut d,
            &defs,
            &norm_name,
            &names,
            &recorded_exprs,
            &norm_val,
            &target.body,
            &essential,
        )?;

        let mut report = domain_fields(&d, &distribution, MODEL, "Boolean return");
        report.insert("function".to_string(), json!(norm_name));
        report.insert("behavior_id".to_string(), json!(behavior_id));
        report.insert("output_true_probability".to_string(), json!(out_true_prob));
        report.insert("inputs".to_string(), Value::Array(inputs));
        report.insert("rewrite".to_string(), rewrite.unwrap_or(Value::Null));
        return Ok(report);
    }

    let cases = result_val.to_cases(&mut d)?;
    let mut inputs = Vec::with_capacity(names.len());
    let mut essential = HashSet::new();

    for (level, key) in names.iter().enumerate() {
        let lo_cases = restrict_cases(&mut d, &cases, level, false)?;
        let hi_cases = restrict_cases(&mut d, &cases, level, true)?;
        let changed = cases_disagreement(&mut d, &lo_cases, &hi_cases)?;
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
                    "output_when_false": evaluate_cases(&d, &lo_cases, w).to_json(),
                    "output_when_true": evaluate_cases(&d, &hi_cases, w).to_json(),
                })
            }
        };
        let removable = changed == 0;
        if !removable {
            essential.insert(key.clone());
        }
        let mut row = serde_json::Map::new();
        row.insert("input".to_string(), json!(key));
        row.insert("removable_from_body".to_string(), json!(removable));
        for (mk, mv) in
            distribution.measure_categorical(&d, &cases, level, &lo_cases, &hi_cases, changed)
        {
            row.insert(mk, mv);
        }
        row.insert("witness".to_string(), example);
        inputs.push(Value::Object(row));
    }

    let behavior_id = categorical_digest(&d, &cases);
    let mut out_dist = serde_json::Map::new();
    let mut outcomes = Vec::with_capacity(cases.len());
    for (atom, guard) in &cases {
        out_dist.insert(
            atom.distribution_key(),
            json!(rat_str(&distribution.mass(&d, *guard))),
        );
        outcomes.push(atom.to_json());
    }
    let rewrite = seek_rewrite(
        &mut d,
        &defs,
        &norm_name,
        &names,
        &recorded_exprs,
        &result_val,
        &target.body,
        &essential,
    )?;

    let mut report = domain_fields(
        &d,
        &distribution,
        CATEGORICAL_MODEL,
        ret_kind.observation_name(),
    );
    report.insert("function".to_string(), json!(norm_name));
    report.insert("behavior_id".to_string(), json!(behavior_id));
    report.insert("outcomes".to_string(), Value::Array(outcomes));
    report.insert("output_distribution".to_string(), Value::Object(out_dist));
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
    Ok(compare_with_tables(old_raw, new_raw, name, probabilities, workload, false)?.report)
}

pub(crate) struct Comparison {
    pub report: serde_json::Map<String, Value>,
    pub tables: Option<[TruthTable; 2]>,
}

/// The optional CPython check needs each predicted return, including off-support
/// assignments. Store each literal once, indexed in lexicographic input order.
#[derive(serde::Serialize)]
pub(crate) struct TruthTable {
    inputs: Vec<String>,
    outcomes: Vec<Value>,
    pub indices: Vec<usize>,
}

fn truth_table(d: &mut Diagram, result: &SymVal) -> Result<TruthTable> {
    let n = d.names.len();
    let cases = result.to_cases(d)?;
    let outcomes: Vec<_> = cases.iter().map(|(a, _)| a.to_json()).collect();
    let mut indices = Vec::with_capacity(1 << n);
    let mut bits = vec![false; n];
    for row in 0..(1usize << n) {
        for (i, bit) in bits.iter_mut().enumerate() {
            *bit = row & (1 << (n - 1 - i)) != 0;
        }
        let idx = cases
            .iter()
            .position(|(_, r)| d.evaluate_bits(*r, &bits))
            .ok_or_else(|| RvcsError::msg("missing return in symbolic truth table"))?;
        indices.push(idx);
    }
    Ok(TruthTable {
        inputs: d.names.clone(),
        outcomes,
        indices,
    })
}

pub(crate) fn compare_with_tables(
    old_raw: &[u8],
    new_raw: &[u8],
    name: &str,
    probabilities: &BTreeMap<String, Rat>,
    workload: Option<&StrictJson>,
    include_tables: bool,
) -> Result<Comparison> {
    let old_source = decode_python_source(old_raw)?;
    let new_source = decode_python_source(new_raw)?;
    let norm_name = identifier(name);
    let (old_names, old_target, old_defs) = parse_module_functions(&old_source, &norm_name)?;
    let (new_names, new_target, new_defs) = parse_module_functions(&new_source, &norm_name)?;
    if include_tables && old_names.len() > 16 {
        return Err(RvcsError::msg(
            "the CPython execution check supports at most 16 Boolean inputs",
        ));
    }
    if new_names != old_names {
        return Err(RvcsError::msg(format!(
            "input interfaces differ: {old_names:?} versus {new_names:?}"
        )));
    }
    let mut d = Diagram::new(old_names.clone(), Diagram::DEFAULT_LIMIT)?;
    let mut distribution = input_law(&d, probabilities, workload)?;
    let vars: HashMap<String, SymVal> = d
        .variables
        .iter()
        .map(|(k, &r)| (k.clone(), SymVal::Bool(r)))
        .collect();

    let old_val =
        Compiler::new(&old_source, &mut d, &old_defs, &norm_name, &old_names)
            .block(&old_target.body, &vars)?;
    let new_val =
        Compiler::new(&new_source, &mut d, &new_defs, &norm_name, &old_names)
            .block(&new_target.body, &vars)?;

    let Some(old_kind) = old_val.homogeneous_kind() else {
        return Err(RvcsError::msg(
            "all return paths of an analyzed function must produce values of one type (bool, int or str)",
        ));
    };
    let Some(new_kind) = new_val.homogeneous_kind() else {
        return Err(RvcsError::msg(
            "all return paths of an analyzed function must produce values of one type (bool, int or str)",
        ));
    };
    if let Some(exp) = old_target.returns {
        if old_kind != exp {
            return Err(RvcsError::msg(format!(
                "function {norm_name:?} is annotated -> {}, got {} return",
                exp.type_label(),
                old_kind.type_label()
            )));
        }
    }
    if let Some(exp) = new_target.returns {
        if new_kind != exp {
            return Err(RvcsError::msg(format!(
                "function {norm_name:?} is annotated -> {}, got {} return",
                exp.type_label(),
                new_kind.type_label()
            )));
        }
    }

    let tables = if include_tables {
        Some([
            truth_table(&mut d, &old_val)?,
            truth_table(&mut d, &new_val)?,
        ])
    } else {
        None
    };
    if old_kind == ValueKind::Bool && new_kind == ValueKind::Bool {
        let old_root = old_val.as_bool(&old_source, &old_target.body[0])?;
        let new_root = new_val.as_bool(&new_source, &new_target.body[0])?;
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

        let mut report = domain_fields(&d, &distribution, MODEL, "Boolean return");
        report.insert("function".to_string(), json!(norm_name));
        report.insert("old_behavior_id".to_string(), json!(d.digest(old_root)));
        report.insert("new_behavior_id".to_string(), json!(d.digest(new_root)));
        report.insert("equivalent".to_string(), json!(old_root == new_root));
        report.insert(
            "probability_changed".to_string(),
            json!(rat_str(&distribution.mass(&d, changed))),
        );
        report.insert("witness".to_string(), witness);
        return Ok(Comparison { report, tables });
    }

    let old_cases = old_val.to_cases(&mut d)?;
    let new_cases = new_val.to_cases(&mut d)?;
    let changed = cases_disagreement(&mut d, &old_cases, &new_cases)?;
    let witness = match d.witness(changed) {
        None => Value::Null,
        Some(ref assignment) => {
            json!({
                "input": assignment,
                "old_return": evaluate_cases(&d, &old_cases, assignment).to_json(),
                "new_return": evaluate_cases(&d, &new_cases, assignment).to_json(),
            })
        }
    };
    let obs_label = if old_kind == new_kind {
        old_kind.observation_name()
    } else {
        "categorical return"
    };

    let mut report = domain_fields(&d, &distribution, CATEGORICAL_MODEL, obs_label);
    report.insert("function".to_string(), json!(norm_name));
    report.insert(
        "old_behavior_id".to_string(),
        json!(categorical_digest(&d, &old_cases)),
    );
    report.insert(
        "new_behavior_id".to_string(),
        json!(categorical_digest(&d, &new_cases)),
    );
    report.insert("equivalent".to_string(), json!(changed == 0));
    report.insert(
        "probability_changed".to_string(),
        json!(rat_str(&distribution.mass(&d, changed))),
    );
    report.insert("witness".to_string(), witness);
    Ok(Comparison { report, tables })
}
