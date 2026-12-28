// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What must be known before a closed form may stand for a loop: the value that the accumulator
//! has when the loop starts, and that each name holds 64-bit numbers, because the closed forms
//! compute in `Z/2^64`. When the source does not show it, the loop runs as written and
//! `mindc check` reports the reason: the annotated loop always has the value of the plain one.

mod numbers;

use std::collections::{BTreeMap, BTreeSet};

use super::super::comptime::{CtFnTable, eval_const_i64};
use super::super::scev::Reject;
use crate::ast::{BinOp, Literal, Module, Node, Span, TypeAnn};
use crate::diagnostics::{Diagnostic, Severity, Span as DiagSpan};
use crate::eval::closures::node_children_ref;

/// What the names of the loops mean.
#[derive(Default)]
pub(super) struct LoopTypes {
    /// By the span of a loop: each name that it reads, with its type.
    types: BTreeMap<(usize, usize), BTreeMap<String, Option<TypeAnn>>>,
    imported: Imported,
}

/// The spans of the names of other modules. The tree has `lib.n` and `lib.f(x)` as `n` and
/// `f(x)`, like a name of this module; only the record of the parser tells them apart.
#[derive(Default)]
pub(super) struct Imported(BTreeSet<(usize, usize)>);

impl Imported {
    pub(super) fn of(module: &Module) -> Self {
        let spans = module.spelling.call_qualifiers.iter();
        Self(spans.map(|(at, _)| (at.start(), at.end())).collect())
    }

    /// Does `node` hold a name of another module?
    fn any_in(&self, node: &Node) -> bool {
        let here = match node {
            Node::Lit(Literal::Ident(_), span) | Node::Call { span, .. } => {
                self.0.contains(&(span.start(), span.end()))
            }
            _ => false,
        };
        here || node_children_ref(node).into_iter().any(|n| self.any_in(n))
    }
}

impl LoopTypes {
    #[cfg(feature = "std-surface")]
    pub(super) fn of(module: &Module) -> Self {
        Self {
            types: crate::eval::int_types::names_at(module),
            imported: Imported::of(module),
        }
    }

    /// Without the integer types of the std surface no type is known, and each loop runs.
    #[cfg(not(feature = "std-surface"))]
    pub(super) fn of(_module: &Module) -> Self {
        Self::default()
    }

    /// Does the loop compute in `Z/2^64`? The accumulator of a map is `i64`, the type that the
    /// evaluator of the map has; a sum and a power wrap the same way for `u64`. The two bounds
    /// compare with one sign: `Ok(true)` when they are unsigned.
    pub(super) fn hold(&self, node: &Node, is_map: bool) -> Result<bool, Reject> {
        let Node::For {
            var,
            start,
            end,
            body,
            span,
            inclusive,
            ..
        } = node
        else {
            return Err("not a range loop");
        };
        if *inclusive {
            return Err("its end is the last value: the closed forms count up to the end");
        }
        if body
            .iter()
            .any(|stmt| matches!(stmt, Node::Assign { name, .. } if name == var))
        {
            return Err("the accumulator has the name of the loop variable");
        }
        if [&**start, &**end]
            .into_iter()
            .chain(body)
            .any(numbers::has_open_sign)
        {
            return Err("a number above the largest `i64` makes its place unsigned");
        }
        if self.imported.any_in(node) {
            return Err("it reads a name of another module");
        }
        let Some(types) = self.types.get(&(span.start(), span.end())) else {
            return Err("the types of its names are not known");
        };
        let word = |ty: &Option<TypeAnn>| {
            ty.as_ref()
                .is_some_and(|ty| is_i64(ty) || !is_map && is_u64(ty))
        };
        if !types.iter().all(|(name, ty)| name == var || word(ty)) {
            return Err("a name in the loop has no known type of 64 bits");
        }
        let mut bounds = Vec::new();
        names_in(start, &mut bounds);
        names_in(end, &mut bounds);
        let unsigned = |name: &&String| {
            types
                .get(*name)
                .is_some_and(|ty| ty.as_ref().is_some_and(is_u64))
        };
        let any = bounds.iter().any(unsigned);
        if any && !bounds.iter().all(unsigned) {
            return Err("one bound is signed and the other one is not");
        }
        Ok(any)
    }
}

fn is_i64(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::ScalarI64 => true,
        TypeAnn::Named(name) => matches!(name.as_str(), "i64" | "isize"),
        _ => false,
    }
}

fn is_u64(ty: &TypeAnn) -> bool {
    matches!(ty, TypeAnn::Named(name) if name == "u64")
}

/// Can the evaluator of a map hold a value of type `ty`: an `i64`, or the 0 and 1 of a `bool`?
pub(in crate::opt) fn is_word(ty: &TypeAnn) -> bool {
    is_i64(ty) || *ty == TypeAnn::ScalarBool
}

/// The names that `node` reads or assigns.
fn names_in<'a>(node: &'a Node, found: &mut Vec<&'a String>) {
    match node {
        Node::Lit(Literal::Ident(name), _) | Node::Assign { name, .. } => found.push(name),
        _ => {}
    }
    for child in node_children_ref(node) {
        names_in(child, found);
    }
}

/// Snapshot every top-level `fn name(params) { body }` as `(param names, body)`. A function of
/// another width, and one that reads a name of another module, stands here with an empty body:
/// the evaluator does not hold its values, and a map that calls it runs.
pub(super) fn build_fn_table(module: &Module) -> CtFnTable {
    let imported = Imported::of(module);
    let mut table = CtFnTable::new();
    for item in &module.items {
        if let Node::FnDef(fd, _) = item {
            let held = fd.type_params.is_empty()
                && fd.ret_type.as_ref().is_some_and(is_word)
                && fd.params.iter().all(|param| is_word(&param.ty))
                && !(fd.body.iter())
                    .any(|stmt| imported.any_in(stmt) || numbers::has_open_sign(stmt));
            let body = || {
                numbers::truths(&fd.params)
                    .chain(fd.body.iter().cloned())
                    .collect()
            };
            let body = if held { body() } else { Vec::new() };
            let pnames = fd.params.iter().map(|p| p.name.clone()).collect();
            table.insert(fd.name.clone(), (pnames, body));
        }
    }
    table
}

/// What the source shows of the value of an accumulator in front of its loop.
pub(super) enum Seed {
    /// Each constant that it may have there.
    OneOf(Vec<i64>),
    /// A statement in front of the loop may give it another value, and no constant.
    Changed,
    /// It is borrowed, or its computation stops.
    Unsure,
    NotConstant,
}

/// The value of `acc` at the end of the statements `preceding`: the last binding or assignment at
/// this level of the list gives it, and each assignment behind it in a branch, a loop or a block
/// may give another one.
pub(super) fn find_const_seed(preceding: &[Node], acc: &str) -> Seed {
    for (at, stmt) in preceding.iter().enumerate().rev() {
        let (Node::Let { name, value, .. } | Node::Assign { name, value, .. }) = stmt else {
            continue;
        };
        if name != acc {
            continue;
        }
        let Some(start) = eval_const_i64(value) else {
            return if is_number(value) {
                Seed::Unsure
            } else {
                Seed::NotConstant
            };
        };
        let mut starts = vec![start];
        return match follow(&preceding[at + 1..], acc, &mut starts) {
            Some(stop) => stop,
            None => Seed::OneOf(starts),
        };
    }
    Seed::NotConstant
}

/// Take the values that `code` may give to `acc` into `starts`. `Some`: they are not known.
fn follow(code: &[Node], acc: &str, starts: &mut Vec<i64>) -> Option<Seed> {
    for stmt in code {
        if borrows(stmt, acc) {
            return Some(Seed::Unsure);
        }
        match stmt {
            // The rest of a branch names another variable.
            Node::Let { name, value, .. } if name == acc && !assigns(value, acc) => return None,
            Node::Assign { name, value, .. } if name == acc => match eval_const_i64(value) {
                Some(value) => *starts = vec![value],
                None => return Some(Seed::Changed),
            },
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } if holds(cond).is_some() => {
                let taken = match holds(cond) {
                    Some(true) => then_branch.as_slice(),
                    _ => else_branch.as_deref().unwrap_or_default(),
                };
                if let Some(stop) = follow(taken, acc, starts) {
                    return Some(stop);
                }
            }
            _ if sets(stmt, acc) && !constants(stmt, acc, starts) => return Some(Seed::Changed),
            _ => {}
        }
    }
    None
}

/// The value of a condition between two constants.
fn holds(cond: &Node) -> Option<bool> {
    match cond {
        Node::Paren(inner, _) => holds(inner),
        Node::Binary {
            op, left, right, ..
        } => {
            let (left, right) = (eval_const_i64(left)?, eval_const_i64(right)?);
            match op {
                BinOp::Lt => Some(left < right),
                BinOp::Le => Some(left <= right),
                BinOp::Gt => Some(left > right),
                BinOp::Ge => Some(left >= right),
                BinOp::Eq => Some(left == right),
                BinOp::Ne => Some(left != right),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Is `node` an expression of numbers alone? One without a value stops: it divides by zero, or
/// the least number by -1.
fn is_number(node: &Node) -> bool {
    match node {
        Node::Lit(Literal::Int(_), _) => true,
        Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => is_number(inner),
        Node::Binary { left, right, .. } => is_number(left) && is_number(right),
        _ => false,
    }
}

/// Does the statement `node` bind `acc` again, or assign the `acc` of the code around it?
fn sets(node: &Node, acc: &str) -> bool {
    match node {
        Node::Const { name, .. } => name == acc,
        Node::LetTuple { names, .. } if names.iter().any(|name| name == acc) => true,
        _ => assigns(node, acc),
    }
}

#[cfg(feature = "std-surface")]
fn assigns(node: &Node, acc: &str) -> bool {
    use crate::eval::operand_order::assigned::{Of, in_node};
    in_node(node, Of::Variable).iter().any(|name| name == acc)
}

/// The low-level profile has no walk with scopes: each assignment to the name counts.
#[cfg(not(feature = "std-surface"))]
fn assigns(node: &Node, acc: &str) -> bool {
    matches!(node, Node::Assign { name, .. } if name == acc)
        || node_children_ref(node)
            .into_iter()
            .any(|child| assigns(child, acc))
}

/// Put each constant that a part of `node` gives to `acc` in `found`. `false`: one is not constant.
fn constants(node: &Node, acc: &str, found: &mut Vec<i64>) -> bool {
    match node {
        Node::Let { name, value, .. } | Node::Assign { name, value, .. } if name == acc => {
            match eval_const_i64(value) {
                Some(start) => found.push(start),
                None => return false,
            }
        }
        Node::Const { name, .. } if name == acc => return false,
        Node::LetTuple { names, .. } if names.iter().any(|name| name == acc) => return false,
        _ => {}
    }
    node_children_ref(node)
        .into_iter()
        .all(|child| constants(child, acc, found))
}

fn borrows(node: &Node, acc: &str) -> bool {
    if let Node::Ref { inner, .. } = node {
        let mut names = Vec::new();
        names_in(inner, &mut names);
        if names.iter().any(|name| *name == acc) {
            return true;
        }
    }
    node_children_ref(node)
        .into_iter()
        .any(|child| borrows(child, acc))
}

/// The loop at `span` has no closed form: an error.
pub(super) fn collapse_error(
    source: &str,
    file: Option<&str>,
    span: Span,
    code: &'static str,
    reason: &str,
) -> Diagnostic {
    let message = format!("`#[collapse]` cannot prove a closed form: {reason}");
    explained(
        source,
        file,
        span,
        Diagnostic::error("collapse", code, message),
    )
}

/// The source does not show if a closed form has the value of the loop at `span`: the loop runs,
/// and `mindc check` says why.
pub(super) fn runs_as_written(
    source: &str,
    file: Option<&str>,
    span: Span,
    code: &'static str,
    reason: &str,
) -> Diagnostic {
    let message =
        format!("`#[collapse]` cannot prove a closed form, the loop runs as written: {reason}");
    explained(
        source,
        file,
        span,
        Diagnostic {
            severity: Severity::Warning,
            ..Diagnostic::error("collapse", code, message)
        },
    )
}

fn explained(source: &str, file: Option<&str>, span: Span, found: Diagnostic) -> Diagnostic {
    let dspan = DiagSpan::from_offsets(source, span.start(), span.end(), file);
    found.with_span(dspan).with_help(
        "`#[collapse]` requires `for i in LO..HI { acc = acc + (A*i + B) }` (affine sum), \
         `for i in LO..HI { acc = acc * R }` (geometric), or `for i in LO..HI { x = f(x) }` \
         where f is a Q16.16 contraction over qmul/qadd/qsub/qdiv/cos_q16 with const bounds \
         and a const seed (fixed-point iteration)",
    )
}
