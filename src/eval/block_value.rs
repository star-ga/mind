// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A block in value position, in lowering (row 193).
//!
//! `let v = { stmts; tail }` binds the tail of the block (`BlockExpression` of
//! `spec/v1.0/grammar-syntax.ebnf`). The straight-line arm of `lower_expr` carries a block
//! of `let`s and expressions. A block that assigns, loops, branches or returns is lowered
//! as the then-branch of an always-taken `if`: that lowering owns the exit-environment
//! threading of outer assignments, the scope of the block locals and the early `return`.

#[cfg(feature = "std-surface")]
use super::HashMap;
use super::ast;
use crate::ast::Literal;
#[cfg(feature = "std-surface")]
use crate::ir::{Instr, ValueId};

/// Does a value-position block hold a statement that only the branch lowering carries?
pub(super) fn needs_branch_form(stmts: &[ast::Node]) -> bool {
    use ast::Node as N;
    stmts.iter().any(|stmt| {
        matches!(
            stmt,
            N::Assign { .. }
                | N::IndexAssign { .. }
                | N::FieldAssign { .. }
                | N::For { .. }
                | N::ForEach { .. }
                | N::If { .. }
                | N::Return { .. }
        ) || {
            #[cfg(feature = "std-surface")]
            {
                matches!(stmt, N::While { .. } | N::Break { .. } | N::Continue { .. })
            }
            #[cfg(not(feature = "std-surface"))]
            {
                false
            }
        }
    })
}

/// The block as the branch of an `if` whose condition is the constant 1.
pub(super) fn taken_if(stmts: &[ast::Node], span: crate::ast::Span) -> ast::Node {
    ast::Node::If {
        cond: Box::new(ast::Node::Lit(Literal::Int(1), span)),
        then_branch: stmts.to_vec(),
        else_branch: None,
        span,
    }
}

/// Bug #209 — value-position `if` outer-mutation propagation.
///
/// A statement-position `if` is threaded back into the enclosing scope by each
/// body loop's `other =>` arm (via `last_region_exit_rebindings`). A
/// VALUE-position `if` — the initializer of a `let x = if c { outer = outer +
/// 1; a } else { b }` or the RHS of an `x = if …` — lowers through the same
/// `lower_expr` If arm, so the outer mutation IS captured as a dominating
/// merge id in `Instr::If.branch_bindings`; but the Let/Assign statement arms
/// never read it back, so the mutation was silently dropped (surfaced via
/// std/json `jv_parse_number`, where the negative-sign `pos = pos + 1` inside
/// a value-position `if` was lost).
///
/// Scan the instructions this statement pushed (from `start`) and collect, in
/// statement order, every region rebinding whose name ALREADY exists in the
/// enclosing env — outer vars only: a branch-local `let` does not leak out of
/// a value-position `if`. Later rebindings of the same name overwrite earlier
/// ones. Emits no instructions, so code without this shape lowers
/// byte-identically.
#[cfg(feature = "std-surface")]
pub(super) fn value_region_outer_rebindings(
    instrs: &[Instr],
    start: usize,
    env: &HashMap<String, ValueId>,
) -> Vec<(String, ValueId)> {
    let mut out: Vec<(String, ValueId)> = Vec::new();
    for instr in &instrs[start..] {
        for (nm, eid) in super::region_exit_rebindings(instr) {
            if !env.contains_key(&nm) {
                continue;
            }
            if let Some(slot) = out.iter_mut().find(|(n, _)| *n == nm) {
                slot.1 = eid;
            } else {
                out.push((nm, eid));
            }
        }
    }
    out
}
