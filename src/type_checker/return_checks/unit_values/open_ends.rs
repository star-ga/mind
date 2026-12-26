// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A function with a result type gives 0 at an end without a value. Which call takes that end
//! is not seen at the function, so the function is warned, at its closing brace, where its body
//! shows that a run can get there (`shows_open_end`). Where no way of it gives a value, a call
//! whose result is read is refused (E2001). `main` keeps its 0.

use std::collections::BTreeSet;

use super::walk::Walk;
use super::{Facts, TYPE_ERR_CODE, nerve_walk};
use crate::ast::{BinOp, FnDefData, Literal, Module, Node, Param, Span, TypeAnn};
use crate::diagnostics::{NO_VALUE_CODE, Severity};
use crate::eval::lower::collection_result::{functions, value_reads};
use crate::type_checker::{Pretty, binop_display, diag_from_span};

const READ: &str = "type mismatch: no value is read here";

/// How a body shows its open end.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Open {
    /// No line of it gives a value.
    NoValue,
    /// Its guards leave values of one parameter over.
    Guard,
}

pub(super) fn open_ends<'a>(
    facts: &Facts<'a>,
    module: &'a Module,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    let mut open = Vec::new();
    let (mut none, mut some) = (BTreeSet::new(), BTreeSet::new());
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| {
            let Node::FnDef(def, span) = node else {
                return;
            };
            let typed = def.ret_type.as_ref().is_some_and(|t| facts.has_value(t));
            let lifted = facts.lifted.contains(&(span.start(), span.end()));
            let nothing = || ends_in_nothing(facts, module, def).then_some(Open::NoValue);
            let judged = typed && !lifted && def.name != "main";
            let shape = judged
                .then(|| shows_open_end(def).or_else(nothing))
                .flatten();
            if !lifted && def.name != "main" && Walk::gives_on_some_way(facts, def) {
                some.insert(&**def as *const FnDefData);
            }
            // A function that never comes back has no end.
            let Some(shape) = shape.filter(|_| !Walk::never_returns(facts, def)) else {
                return;
            };
            open.push((span.end(), &def.name));
            if shape == Open::NoValue {
                none.insert(&**def as *const FnDefData);
            }
        });
    }
    open.sort_unstable();
    for (end, name) in open {
        let text = format!(
            "type mismatch: the function `{name}` can come to its end without a value, and such a \
             call gives 0; end it with `return <value>;` or an expression (there an `if` needs an \
             `else`)"
        );
        let brace = Span::new(end.saturating_sub(1), end);
        let mut warning = diag_from_span(src, file, text, brace, NO_VALUE_CODE);
        warning.severity = Severity::Warning;
        errs.push(warning);
    }
    reads(module, (&none, &some), src, file, errs);
}

/// Refuse each read of a function of `none`; warn at one of `some`, which has a value on one of
/// its ways, and where only some way of a function calls one of `none`.
fn reads(
    module: &Module,
    (none, some): (&BTreeSet<*const FnDefData>, &BTreeSet<*const FnDefData>),
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    if none.is_empty() && some.is_empty() {
        return;
    }
    let mut defs = Vec::new();
    functions(&module.items, &mut defs);
    let names = |of: &BTreeSet<*const FnDefData>| -> BTreeSet<String> {
        let found = defs
            .iter()
            .filter(|(_, def)| of.contains(&(*def as *const FnDefData)));
        found.map(|(name, _)| name.clone()).collect()
    };
    let (refused, doubted) = value_reads(module, names(none), names(some), &|_, _, _| false);
    for (name, span) in refused {
        let text = format!(
            "{READ}: the function `{name}` comes to its end without one; end it with \
             `return <value>;` or an expression"
        );
        errs.push(diag_from_span(src, file, text, span, TYPE_ERR_CODE));
    }
    for (name, span) in doubted {
        let text = format!(
            "`{name}(...)` may give no value here: a way of the function ends without one, and \
             such a call gives 0; end each way with a value"
        );
        let mut warning = diag_from_span(src, file, text, span, NO_VALUE_CODE);
        warning.severity = Severity::Warning;
        errs.push(warning);
    }
}

/// Does the body end in a region, or in a call of a function of the file, that gives no value?
/// A function of another file may never come back, so a call of one is judged only where its file
/// says that it does.
fn ends_in_nothing<'a>(facts: &Facts<'a>, module: &Module, def: &'a FnDefData) -> bool {
    let judged = match def.body.last() {
        Some(Node::Region { .. }) => true,
        Some(Node::Call { callee, span, .. }) => {
            if super::undeclared::ends_far(module, callee, *span) {
                let returns = |n: &Node| matches!(n, Node::Return { value: Some(_), .. });
                return !def.body.iter().any(|n| nerve_walk::any(n, &returns));
            }
            facts.fns.contains_key(&("", &**callee))
        }
        _ => false,
    };
    judged && Walk::gives_none(facts, None, &def.params, &def.body)
}

/// Is `last` a statement with no value: a binding, a store, a loop, or a block or an `if` whose
/// branches end in one?
fn gives_nothing(last: &Node) -> bool {
    let ends = |stmts: &[Node]| stmts.last().is_none_or(gives_nothing);
    match last {
        Node::Let { .. } | Node::LetTuple { .. } | Node::Print { .. } => true,
        Node::Assign { .. } | Node::IndexAssign { .. } | Node::FieldAssign { .. } => true,
        Node::While { .. } | Node::For { .. } | Node::ForEach { .. } => true,
        Node::Block { stmts, .. } => ends(stmts),
        Node::If {
            then_branch,
            else_branch,
            ..
        } => ends(then_branch) && else_branch.as_ref().is_none_or(|branch| ends(branch)),
        _ => false,
    }
}

/// Two shapes: no `return <value>` and a last statement that has none; or only `if`s without
/// `else` that return under one comparison of one `i64` parameter (`p >= 90`, then `p >= 50`),
/// which leaves values of it over, beside `let`s that neither end the run nor hide the
/// parameter. Other shapes may return on every run and are not judged.
fn shows_open_end(def: &FnDefData) -> Option<Open> {
    let returns = |n: &Node| matches!(n, Node::Return { value: Some(_), .. });
    let guard = |stmt: &Node| {
        let Node::If {
            cond,
            then_branch,
            else_branch: None,
            ..
        } = stmt
        else {
            return None;
        };
        let Node::Binary {
            op, left, right, ..
        } = &**cond
        else {
            return None;
        };
        let (Node::Lit(Literal::Ident(x), _), Node::Lit(Literal::Int(_), _)) = (&**left, &**right)
        else {
            return None;
        };
        let of_i64 = |p: &Param| p.name == *x && matches!(p.ty, TypeAnn::ScalarI64);
        let kept = then_branch.last().is_some_and(returns) && !matches!(op, BinOp::Ne);
        (kept && def.params.iter().any(of_i64)).then(|| (binop_display(op), x.clone()))
    };
    let Some(last) = def.body.last() else {
        return Some(Open::NoValue);
    };
    if gives_nothing(last) {
        let valued = def.body.iter().any(|n| nerve_walk::any(n, &returns));
        return (!valued).then_some(Open::NoValue);
    }
    let first = guard(last)?;
    let ends_run = |n: &Node| {
        !matches!(
            n,
            Node::Lit(..) | Node::Paren(..) | Node::Binary { .. } | Node::As { .. }
        )
    };
    let plain = |stmt: &Node| match stmt {
        Node::Let { name, value, .. } => *name != first.1 && !nerve_walk::any(value, &ends_run),
        _ => false,
    };
    let kept = |stmt| guard(stmt).map_or_else(|| plain(stmt), |g| g == first);
    def.body.iter().all(kept).then_some(Open::Guard)
}
