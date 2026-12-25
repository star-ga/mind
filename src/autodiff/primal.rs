// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What is differentiated: the body of `fn main`, or else the statements of
//! the module, and the value that is its result.
//
// Rust today; the MIND replacement is the autodiff pass of the self-hosted compiler.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{IRModule, Instr, ValueId, instr_bodies, instruction_dst};
use crate::opt::ir_canonical::{canonicalize_module, for_each_read, instruction_id_bound};

use super::engine::as_invalid;
use super::error::AutodiffError;
#[cfg(feature = "std-surface")]
use super::unroll_reason as reason;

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
        Instr::If { .. } | Instr::Region { .. } => true,
        _ => false,
    };
    if body.iter().any(leaves_early) {
        return Err(AutodiffError::UnsupportedConstruct {
            construct: "a body of `main` with a branch, a region or an early return",
        });
    }
    // A loop passes: the reverse pass unrolls it. One with a return ends the function.
    #[cfg(feature = "std-surface")]
    if reason::holds(body, |instr| matches!(instr, Instr::Return { .. })) {
        return Err(reason::refuse(reason::RETURN));
    }
    let result = result.ok_or_else(|| as_invalid("`main` returns no value"))?;
    let mut own = IRModule::new();
    own.instrs.extend(body.iter().cloned());
    own.instrs.push(Instr::Output(result));
    own.next_id = own.instrs.iter().map(bound).max().unwrap_or(0);
    Ok(Cow::Owned(own))
}

/// The blocks that run where `instr` stands. The body of a function runs at its calls
/// and has value numbers of its own.
pub(super) fn blocks(instr: &Instr) -> [&[Instr]; 3] {
    match instr {
        Instr::FnDef { .. } => [&[]; 3],
        _ => instr_bodies(instr),
    }
}

/// One more than the highest value number in `instr`, inside of its blocks too.
fn bound(instr: &Instr) -> usize {
    let inner = blocks(instr).into_iter().flatten().map(bound);
    inner.fold(instruction_id_bound(instr), usize::max)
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

/// The statements of a script with its operations on bare numbers worked out,
/// as the build has them: `7 / 2` is the number 3. A number with a name is an
/// input, so an operation that reads it stays: `a * a` has a gradient for `a`.
pub fn fold_bare_numbers(module: &IRModule) -> IRModule {
    let mut worked_out = module.clone();
    worked_out.canonical_types = None;
    canonicalize_module(&mut worked_out);
    let numbers = worked_out.instrs.iter().filter_map(|instr| match instr {
        Instr::ConstI64(id, value) => Some((*id, *value)),
        _ => None,
    });
    let numbers: BTreeMap<ValueId, i64> = numbers.collect();
    let named = module.instrs.iter().filter_map(|instr| match instr {
        Instr::Output(id) => Some(*id),
        _ => None,
    });
    let named: BTreeSet<ValueId> = named.collect();
    let mut bare = BTreeSet::new();
    let mut folded = module.clone();
    for instr in &mut folded.instrs {
        let dst = match instr {
            Instr::ConstI64(dst, _) => *dst,
            Instr::BinOp { dst, lhs, rhs, .. } if bare.contains(lhs) && bare.contains(rhs) => *dst,
            _ => continue,
        };
        if let Some(value) = numbers.get(&dst) {
            *instr = Instr::ConstI64(dst, *value);
        }
        if !named.contains(&dst) {
            bare.insert(dst);
        }
    }
    // What only a worked out operation read is no input.
    let mut read = BTreeSet::new();
    let mut kept: Vec<Instr> = Vec::new();
    for instr in folded.instrs.into_iter().rev() {
        let unread = |id: ValueId| bare.contains(&id) && !read.contains(&id);
        if instruction_dst(&instr).is_some_and(unread) {
            continue;
        }
        for_each_read(&instr, &mut |id| {
            read.insert(id);
        });
        kept.push(instr);
    }
    kept.reverse();
    folded.instrs = kept;
    folded
}
