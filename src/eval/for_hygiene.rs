// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Preconditions of the range-`for` hygiene gate (the `For` arm of
//! `src/eval/lower.rs`).
//!
//! `for VAR in START..END { BODY }` keeps its byte-neutral desugar
//! (`let VAR = START; while VAR < END { BODY; VAR = VAR + 1 }`) unless that
//! form can diverge from the interpreter, which evaluates `END` once and binds
//! `VAR` fresh each iteration. These are three of the divergence tests.

use crate::ast;
use std::{cell::RefCell, collections::BTreeSet};

thread_local! {
    /// The variants of the module that is lowered, above and below the function that is lowered.
    static OWN_VARIANTS: RefCell<BTreeSet<String>> = const { RefCell::new(BTreeSet::new()) };
}

/// Install the variants of `items` for the pass that starts.
pub(super) fn set_own_variants(items: &[ast::Node]) {
    fn collect(items: &[ast::Node], names: &mut BTreeSet<String>) {
        for item in items {
            match item {
                ast::Node::EnumDef { variants, .. } => {
                    names.extend(variants.iter().map(|variant| variant.name.clone()));
                }
                ast::Node::Block { stmts, .. } => collect(stmts, names),
                _ => {}
            }
        }
    }
    let mut names = BTreeSet::new();
    collect(items, &mut names);
    OWN_VARIANTS.with(|own| *own.borrow_mut() = names);
}

/// Does the loop variable `var` hide a constant or a variant of an enum that the file sees, or
/// does `end` read `var`?
///
/// The lowering looks for a name among the variables first and among the constants and variants
/// after that. A counter under the written name leaves the loop with the exit values of an
/// enclosing branch, so each later read of the constant would find it; and `end` is lowered again
/// in the condition, where the name is the counter. The hygienic form gives the counter a made
/// name.
pub(super) fn hides_constant(var: &str, end: &ast::Node, ir: &crate::ir::IRModule) -> bool {
    #[cfg(feature = "cross-module-imports")]
    let imported = crate::project::active_module_table::owned_consts::imported(var);
    #[cfg(not(feature = "cross-module-imports"))]
    let imported = false;
    let reads = |node: &ast::Node| matches!(node, ast::Node::Lit(ast::Literal::Ident(name), _) if name == var);
    let variant = OWN_VARIANTS.with(|own| own.borrow().contains(var))
        || !matches!(
            super::resolve_bare_variant(&ir.enum_variant_tags, var),
            super::BareVariant::Unknown
        );
    crate::ir::is_own_const(var)
        || imported
        || variant
        || crate::type_checker::nerve_walk::any(end, &reads)
}

/// Does `body` re-declare `var` where the step of the counter would read it?
///
/// The step `VAR = VAR + 1` runs at the end of the body, and before each `continue`. A `let` of
/// the body itself hides the counter from the first one. A binding of a nested block, branch or
/// arm hides it from a `continue` only where it is in scope there: the loop would step the
/// shadow and never end.
pub(super) fn body_redeclares(body: &[ast::Node], var: &str) -> bool {
    body.iter().any(|stmt| lets(stmt, var)) || hidden_in_list(body, var, false)
}

fn lets(stmt: &ast::Node, var: &str) -> bool {
    match stmt {
        ast::Node::Let { name, .. } => name == var,
        ast::Node::LetTuple { names, .. } => names.iter().any(|n| n == var),
        _ => false,
    }
}

/// Is a `continue` of this loop in `stmts` reached while a binding hides `var`?
fn hidden_in_list(stmts: &[ast::Node], var: &str, mut hidden: bool) -> bool {
    stmts.iter().any(|stmt| {
        let found = hidden_at_continue(stmt, var, hidden);
        hidden |= lets(stmt, var);
        found
    })
}

fn hidden_at_continue(node: &ast::Node, var: &str, hidden: bool) -> bool {
    use ast::Node as N;
    let at = |part: &ast::Node| hidden_at_continue(part, var, hidden);
    let list = |stmts: &[ast::Node]| hidden_in_list(stmts, var, hidden);
    match node {
        N::Continue { .. } => hidden,
        N::Block { stmts, .. } | N::Region { body: stmts, .. } => list(stmts),
        N::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => at(cond) || list(then_branch) || else_branch.as_deref().is_some_and(list),
        N::Match {
            scrutinee, arms, ..
        } => {
            at(scrutinee)
                || arms.iter().any(|arm| {
                    let mut names = Vec::new();
                    super::collect_pattern_bindings(&arm.pattern, &mut names);
                    let hidden = hidden || names.iter().any(|name| name == var);
                    let mut parts = arm.guard.iter().chain([&arm.body]);
                    parts.any(|part| hidden_at_continue(part, var, hidden))
                })
        }
        // The body of a nested loop belongs to that loop; its header does not.
        N::While { cond, .. } => at(cond),
        N::For { start, end, .. } => at(start) || at(end),
        N::ForEach { collection, .. } => at(collection),
        _ => crate::eval::closures::node_children_ref(node)
            .into_iter()
            .any(at),
    }
}

/// The test and the step of the hidden counter. `a..=b` runs while `ctr <= end` and
/// leaves at `end` before the step, so the counter never passes the largest value.
#[cfg(feature = "std-surface")]
pub(super) fn counter_step(
    ctr: &str,
    end: &str,
    inclusive: bool,
    span: ast::Span,
) -> (ast::BinOp, ast::Node) {
    use ast::{BinOp, Literal, Node};
    let name = |name: &str| Box::new(Node::Lit(Literal::Ident(name.to_string()), span));
    let binary = |op, right| Node::Binary {
        op,
        left: name(ctr),
        right,
        span,
    };
    let step = Node::Assign {
        name: ctr.to_string(),
        value: Box::new(binary(
            BinOp::Add,
            Box::new(Node::Lit(Literal::Int(1), span)),
        )),
        span,
    };
    if !inclusive {
        return (BinOp::Lt, step);
    }
    let leave = Node::If {
        cond: Box::new(binary(BinOp::Eq, name(end))),
        then_branch: vec![Node::Break { span }],
        else_branch: Some(vec![step]),
        span,
    };
    (BinOp::Le, leave)
}

#[cfg(all(test, feature = "std-surface"))]
#[path = "for_hygiene_tests.rs"]
mod tests;
