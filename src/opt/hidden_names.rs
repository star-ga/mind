// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The names of the variables that the compiler adds for a loop: the counter and the end of a
//! range, the array, the position and the length of a walk over an array, and the factor, the
//! exponent and the power of a closed form.
//!
//! Each ends in [`MARK`], a character that no identifier of a source has, so no written name,
//! wherever it is declared, means a variable of the compiler or is hidden by one.

#[cfg(feature = "std-surface")]
use std::collections::BTreeSet;

use crate::ast::Span;
#[cfg(feature = "std-surface")]
use crate::ir::{IRModule, Instr, ValueId};

const MARK: char = '$';

/// The variable `role` of the loop at `span`.
pub(crate) fn hidden(role: &str, span: Span) -> String {
    format!("__{role}_{}{MARK}", span.start())
}

/// Take the mark off the names that a finished module carries: the IR has the names of the loop
/// variables in its bytes, and their form is fixed. A name keeps the mark where the program has
/// the same name without it, because a `break` finds the value of a variable by its name.
#[cfg(feature = "std-surface")]
pub(crate) fn publish(ir: &mut IRModule) {
    let mut marked = BTreeSet::new();
    each_name(&mut ir.instrs, &mut |name| {
        if let Some(bare) = name.strip_suffix(MARK) {
            marked.insert(bare.to_string());
        }
    });
    if marked.is_empty() {
        return;
    }
    let mut written = BTreeSet::new();
    each_name(&mut ir.instrs, &mut |name| {
        if marked.contains(name) {
            written.insert(name.clone());
        }
    });
    each_name(&mut ir.instrs, &mut |name| {
        if name.ends_with(MARK) && !written.contains(name.trim_end_matches(MARK)) {
            name.pop();
        }
    });
}

/// Visit the name of each variable that a loop, a branch or a jump of `instrs` carries.
#[cfg(feature = "std-surface")]
fn each_name(instrs: &mut [Instr], visit: &mut dyn FnMut(&mut String)) {
    for instr in instrs {
        let (names, bodies): (Option<&mut Vec<(String, ValueId)>>, _) = match instr {
            Instr::FnDef { body, .. } | Instr::Region { body, .. } => (None, vec![body]),
            Instr::While {
                live_vars,
                cond_instrs,
                body,
                ..
            } => (Some(live_vars), vec![cond_instrs, body]),
            Instr::If {
                branch_bindings,
                cond_instrs,
                then_instrs,
                else_instrs,
                ..
            } => (
                Some(branch_bindings),
                vec![cond_instrs, then_instrs, else_instrs],
            ),
            Instr::Break { live } | Instr::Continue { live } => (Some(live), Vec::new()),
            _ => continue,
        };
        for (name, _) in names.into_iter().flatten() {
            visit(name);
        }
        for body in bodies {
            each_name(body, visit);
        }
    }
}
