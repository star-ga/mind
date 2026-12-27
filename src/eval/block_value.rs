// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A block in value position, in lowering (row 193).
//!
//! `let v = { stmts; tail }` binds the tail of the block (`BlockExpression` of
//! `spec/v1.0/grammar-syntax.ebnf`). The straight-line arm of `lower_expr` carries a block
//! of `let`s, loops, branches and expressions. A block that assigns an outer variable at its
//! own level is lowered as the then-branch of an always-taken `if`: that lowering owns the
//! exit-environment threading of the outer assignment.

use super::HashMap;
use super::ast;
use crate::ast::Literal;
#[cfg(feature = "std-surface")]
use crate::eval::operand_order::assigned::{self, Of};
#[cfg(feature = "std-surface")]
use crate::ir::IRModule;
use crate::ir::{Instr, ValueId};
#[cfg(feature = "std-surface")]
use std::collections::HashSet;

/// Does a value-position block assign a variable, at any depth? Only the branch lowering
/// threads an assignment to an outer variable out of the block, and keeps one to a local in it.
/// A block of `let`s and expressions (the shape that the `match` desugar builds) keeps the
/// straight-line arm, so its bytes do not move. A store in an array of the block is such an
/// assignment when a variable outside (`env`) has the name of the array.
#[cfg(feature = "std-surface")]
pub(super) fn needs_branch_form(stmts: &[ast::Node], env: &HashMap<String, ValueId>) -> bool {
    let reaches = |at: &assigned::Store| env.contains_key(at.name);
    !assigned::in_list(stmts, Of::VariableOrLocal).is_empty()
        || assigned::stores(stmts).iter().any(reaches)
}

/// The variables that the statement `node` of a branch assigned; `instrs` are its own. A block that
/// is a value keeps its names: only one of `env` leaves it.
#[cfg(feature = "std-surface")]
pub(super) fn exits(
    node: &ast::Node,
    instrs: &[Instr],
    env: &HashMap<String, ValueId>,
) -> Vec<(String, ValueId)> {
    let mut found = super::last_region_exit_rebindings(instrs);
    if matches!(node, ast::Node::Block { .. }) {
        found.retain(|(name, _)| env.contains_key(name));
    }
    found
}

/// What the function `name` gives for its tail `value`: a narrow result has its declared width, and
/// a `main` without a result type gives 0, the status of a program that came to its end, whatever
/// its last statement computes.
#[cfg(feature = "std-surface")]
pub(super) fn result(
    name: &str,
    declared: &Option<ast::TypeAnn>,
    value: ValueId,
    ir: &mut IRModule,
) -> ValueId {
    let given = super::mask_narrow_ret(ir, value);
    let declared = declared
        .as_ref()
        .map(crate::eval::type_aliases::resolve_active);
    let unit = match declared {
        None => true,
        Some(ast::TypeAnn::Named(ty)) => ty == "unit",
        Some(ast::TypeAnn::Tuple { elements }) => elements.is_empty(),
        Some(_) => false,
    };
    if name != "main" || !unit || gives_zero(&ir.instrs, given) {
        return given;
    }
    let zero = ir.fresh();
    ir.instrs.push(Instr::ConstI64(zero, 0));
    zero
}

/// Is `value` the 0 of a statement without a value, in each branch?
#[cfg(feature = "std-surface")]
fn gives_zero(instrs: &[Instr], value: ValueId) -> bool {
    instrs.iter().rev().any(|instr| match instr {
        Instr::ConstI64(dst, 0) => *dst == value,
        Instr::If {
            dst,
            then_instrs,
            then_result,
            else_instrs,
            else_result,
            ..
        } => {
            *dst == value
                && gives_zero(then_instrs, *then_result)
                && gives_zero(else_instrs, *else_result)
        }
        _ => false,
    })
}

/// The low-level profile has no block in value position.
#[cfg(not(feature = "std-surface"))]
pub(super) fn needs_branch_form(_stmts: &[ast::Node], _env: &HashMap<String, ValueId>) -> bool {
    false
}

/// Give `env` the variables that the value of a statement of a region assigned; `instrs` are
/// those of the value.
#[cfg(feature = "std-surface")]
pub(super) fn thread_value(instrs: &[Instr], env: &mut HashMap<String, ValueId>) {
    for (name, id) in value_region_outer_rebindings(instrs, 0, env) {
        env.insert(name, id);
    }
}

/// Bind `name` to the value `id` of a statement of a script: `instrs` are those of the value, and
/// what the value assigned is there before the name is.
pub(super) fn bind(name: &str, id: ValueId, instrs: &[Instr], env: &mut HashMap<String, ValueId>) {
    #[cfg(feature = "std-surface")]
    thread_value(instrs, env);
    #[cfg(not(feature = "std-surface"))]
    let _ = instrs;
    env.insert(name.to_owned(), id);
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

/// Record that `name` is loop-carried with the post-body value `new_id`. The first time that a
/// loop sees a variable assigned, its value before the loop is kept too (parallel to `mutated`).
#[cfg(feature = "std-surface")]
pub(super) fn record_loop_mut(
    name: &str,
    new_id: ValueId,
    mutated: &mut Vec<(String, ValueId)>,
    init_ids: &mut Vec<ValueId>,
    pre_init: Option<ValueId>,
) {
    if let Some(pos) = mutated.iter().position(|(n, _)| n == name) {
        mutated[pos].1 = new_id;
    } else {
        init_ids.push(pre_init.unwrap_or(ValueId(usize::MAX)));
        mutated.push((name.to_owned(), new_id));
    }
}

/// The same rule for a value that a `let` or an assignment of a loop body binds: each variable
/// that a branch of the value assigns has its exit value in `body_env`, and one that lives
/// outside the loop (`outer`) crosses the back edge. `instrs` are those of the value.
#[cfg(feature = "std-surface")]
pub(super) fn carry_value_region(
    instrs: &[Instr],
    outer: &HashMap<String, ValueId>,
    locals: &[String],
    body_env: &mut HashMap<String, ValueId>,
    (mutated, init_ids): (&mut Vec<(String, ValueId)>, &mut Vec<ValueId>),
) {
    for (name, id) in value_region_outer_rebindings(instrs, 0, body_env) {
        let pre_init = body_env.insert(name.clone(), id);
        if outer.contains_key(&name) && !locals.contains(&name) {
            record_loop_mut(&name, id, mutated, init_ids, pre_init);
        }
    }
}

/// The values of one branch that carry an `f64`, found at the first question by one walk. They
/// give the type of the zero that stands for a value which the other branch does not have.
#[cfg(feature = "std-surface")]
#[derive(Default)]
pub(super) struct F64Values(std::cell::OnceCell<HashSet<ValueId>>);

#[cfg(feature = "std-surface")]
impl F64Values {
    pub(super) fn has(&self, branch: &[Instr], id: ValueId, module: &IRModule) -> bool {
        self.0
            .get_or_init(|| f64_values(branch, module))
            .contains(&id)
    }
}

/// An operand stands before its use, so one walk in program order is enough.
#[cfg(feature = "std-surface")]
fn f64_values(instrs: &[Instr], module: &IRModule) -> HashSet<ValueId> {
    let mut found = HashSet::new();
    for instr in instrs {
        match instr {
            Instr::ConstF64(dst, _) => found.extend([*dst]),
            Instr::Call { dst, name, .. } => {
                let result = module
                    .fn_signatures
                    .get(name)
                    .and_then(|(_, ty)| ty.as_ref());
                let float = matches!(
                    result,
                    Some(ast::TypeAnn::ScalarF64 | ast::TypeAnn::ScalarF32)
                );
                found.extend((float || name == "__mind_bits_to_f64").then_some(*dst));
            }
            Instr::BinOp { dst, lhs, rhs, .. } => {
                let float = found.contains(lhs) || found.contains(rhs);
                found.extend(float.then_some(*dst));
            }
            // The operands of the results of a nested `if` stand in its own branches.
            Instr::If {
                dst,
                then_result,
                else_result,
                merges,
                then_instrs,
                else_instrs,
                ..
            } => {
                let of_then = f64_values(then_instrs, module);
                let of_else = f64_values(else_instrs, module);
                let value = (*dst, *then_result, *else_result);
                let all = merges.iter().chain([&value]);
                let float = all.filter(|(_, a, b)| of_then.contains(a) || of_else.contains(b));
                found.extend(float.map(|(out, _, _)| *out));
            }
            _ => {}
        }
    }
    found
}
