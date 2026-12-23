// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What is differentiated: the body of `fn main`, or else the statements of
//! the module, and the value that is its result.
//
// Rust today; the MIND replacement is the autodiff pass of the self-hosted compiler.

use std::borrow::Cow;

use crate::ir::{IRModule, Instr, ValueId};
use crate::opt::ir_canonical::instruction_id_bound;

use super::engine::as_invalid;
use super::error::AutodiffError;

/// The module of statements to differentiate. The body of `fn main` has value
/// numbers of its own, so it becomes a module of its own.
pub(super) fn select<'a>(
    module: &'a IRModule,
    fn_name: &str,
) -> Result<Cow<'a, IRModule>, AutodiffError> {
    if fn_name != "main" {
        return Err(AutodiffError::FunctionNotFound(fn_name.to_string()));
    }
    let main = module.instrs.iter().find_map(|instr| match instr {
        Instr::FnDef {
            name, ret_id, body, ..
        } if name == fn_name => Some((*ret_id, body)),
        _ => None,
    });
    let Some((ret_id, body)) = main else {
        return Ok(Cow::Borrowed(module));
    };
    let (result, body) = match body.as_slice() {
        [body @ .., Instr::Return { value }] => (*value, body),
        body => (ret_id, body),
    };
    // A return inside of these, or before the last one, ends the function early.
    let leaves_early = |instr: &Instr| match instr {
        Instr::Return { .. } => true,
        #[cfg(feature = "std-surface")]
        Instr::If { .. } | Instr::While { .. } | Instr::Region { .. } => true,
        _ => false,
    };
    if body.iter().any(leaves_early) {
        return Err(AutodiffError::UnsupportedConstruct {
            construct: "a body of `main` with a branch, a loop, a region or an early return",
        });
    }
    let result = result.ok_or_else(|| as_invalid("`main` returns no value"))?;
    let mut own = IRModule::new();
    own.instrs.extend(body.iter().cloned());
    own.instrs.push(Instr::Output(result));
    own.next_id = own
        .instrs
        .iter()
        .map(instruction_id_bound)
        .max()
        .unwrap_or(0);
    Ok(Cow::Owned(own))
}

/// The value to differentiate: the last output in program order. A script has
/// an output for each `let` and one for its last expression.
pub(super) fn result(module: &IRModule) -> Result<ValueId, AutodiffError> {
    let last = module.instrs.iter().rev().find_map(|instr| match instr {
        Instr::Output(id) => Some(*id),
        _ => None,
    });
    let output = last.ok_or(AutodiffError::MissingOutput)?;
    // A function, a type or an import at the end of a script gives the number 0.
    let zero = |instr: &Instr| matches!(instr, Instr::ConstI64(id, 0) if *id == output);
    if module.instrs.iter().any(zero) {
        return Err(as_invalid(
            "the result is the constant 0, so there is no operation to differentiate; a program \
             that ends with a declaration has this result too: end it with the expression, or \
             return it from `fn main`",
        ));
    }
    Ok(output)
}
