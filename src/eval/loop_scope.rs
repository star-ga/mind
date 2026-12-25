// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The variables that a `break` or a `continue` hands to its loop, in lowering.
//!
//! The exit names each variable that the loop carries, and the loop looks it up by that name. A
//! binding in the body may have the name of such a variable: `if c { let x = 7; continue; }`.
//! The outer `x` cannot change while it is hidden, so [`bind`] keeps its value beside the new
//! binding, and the exit hands over that value.

use super::{HashMap, LoweringContext, ValueId};
#[cfg(feature = "std-surface")]
use super::{IRModule, Instr, Of, assigned, ast};

/// Starts the key of a hidden variable. No name of a program has this character.
const HIDDEN: char = '\0';

/// Bind `name`, and keep the variable of the innermost loop that the binding is the first to hide.
pub(super) fn bind(
    env: &mut HashMap<String, ValueId>,
    name: &str,
    id: ValueId,
    context: &LoweringContext,
) {
    if context.loop_carried.iter().any(|carried| carried == name) {
        if let Some(outer) = env.get(name).copied() {
            env.entry(format!("{HIDDEN}{name}")).or_insert(outer);
        }
    }
    env.insert(name.to_string(), id);
}

/// Start the body of a loop: the names that it carries, and none of them is hidden at its head.
/// Gives the names of the loop around it, to put back after the body.
#[cfg(feature = "std-surface")]
pub(super) fn enter(
    body: &[ast::Node],
    env: &mut HashMap<String, ValueId>,
    context: &mut LoweringContext,
) -> Vec<String> {
    env.retain(|name, _| !name.starts_with(HIDDEN));
    let mut carried = assigned::in_list(body, Of::VariableOrElement);
    carried.retain(|name| env.contains_key(name));
    std::mem::replace(&mut context.loop_carried, carried)
}

/// The exit of a loop, with the value of each variable in scope, sorted by name so that the
/// bytes of the module are always the same. The compile budget of the loop exits bounds the list
/// (`loop_exit_budget`): over the budget it is empty and the lowering is refused.
///
/// The value of the statement itself, which nothing reads, comes first: the block ends with the
/// jump.
#[cfg(feature = "std-surface")]
pub(super) fn exit(
    ir: &mut IRModule,
    env: &HashMap<String, ValueId>,
    context: &mut LoweringContext,
    exit: fn(Vec<(String, ValueId)>) -> Instr,
) -> ValueId {
    let mut live = context.loop_exit_snapshot(env);
    live.retain(|(name, _)| !name.starts_with(HIDDEN));
    for (name, id) in &mut live {
        if let Some(outer) = env.get(&format!("{HIDDEN}{name}")) {
            *id = *outer;
        }
    }
    let id = ir.fresh();
    ir.instrs.push(Instr::ConstI64(id, 0));
    ir.instrs.push(exit(live));
    id
}

#[cfg(all(test, feature = "std-surface"))]
#[path = "loop_scope_tests.rs"]
mod tests;
