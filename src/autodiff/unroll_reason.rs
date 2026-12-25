// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Why a loop has no gradient. Each reason names the cause and what to write.
//
// Rust today; the MIND replacement is the loop step of the MIND autodiff pass.

use std::collections::BTreeSet;

use crate::ir::{Instr, ValueId, instruction_dst};

use super::error::AutodiffError;
use super::primal::blocks;

pub(super) const NO_COUNTER: &str = "it has no counter; write `for i in a..b`, or `while i < n` with one `i = i + 1` in each iteration";
pub(super) const NO_BOUND: &str = "its start or end is not a fixed number; write both as numbers, as in `for i in 0..8`, and do not change them in the body";
pub(super) const TWO_NAMES: &str = "two names that it changes start as one value; write `+ 0`, or `+ 0.0` for a float, behind one of them, as in `let mut y = x + 0`";
pub(super) const RETURN: &str = "its body contains return; write the `return` behind the loop";
const ARRAY: &str =
    "its body writes to an array defined outside the loop; move that write out of the loop";
const CALL: &str = "its body calls a function, reads an element or a field, or converts a number to another type; write the body of the function or the value in its place, and keep numbers i64";
pub(super) const NO_RULE: &str = "its body contains an instruction without an autodiff rule; write the body with tensor operations and scalar arithmetic";
pub(super) const TOO_MANY: &str = "unrolling it would exceed the limit of 65536 instructions; write a smaller range or a shorter body";
const BREAK: &str =
    "its body contains break; write a condition that reads only the counter and fixed numbers";
const CONTINUE: &str =
    "its body contains continue; write a condition that reads only the counter and fixed numbers";
const BRANCH: &str =
    "its body contains an if/else; write a condition that reads only the counter and fixed numbers";

pub(super) fn refuse(reason: &'static str) -> AutodiffError {
    AutodiffError::UnsupportedLoop { reason }
}

/// The first reason, in a fixed rank, that a loop with this body is refused.
pub(super) fn of_body(body: &[Instr]) -> Option<&'static str> {
    let mut found = BTreeSet::new();
    scan(body, &mut BTreeSet::new(), &mut found);
    found.first().map(|&(_, reason)| reason)
}

/// The reason for an `if` with a condition that is not known, by what its arms hold.
pub(super) fn of_branch(arms: [&[Instr]; 2]) -> &'static str {
    let holds_one = |want| arms.iter().any(|arm| holds(arm, want));
    if holds_one(|i| matches!(i, Instr::Break { .. })) {
        BREAK
    } else if holds_one(|i| matches!(i, Instr::Continue { .. })) {
        CONTINUE
    } else {
        BRANCH
    }
}

fn scan(code: &[Instr], defined: &mut BTreeSet<ValueId>, found: &mut BTreeSet<(u8, &'static str)>) {
    for instr in code {
        found.extend(match instr {
            Instr::Return { .. } => Some((3, RETURN)),
            Instr::ArrayStore { base, .. } if !defined.contains(base) => Some((4, ARRAY)),
            Instr::Call { .. } => Some((7, CALL)),
            _ => None,
        });
        defined.extend(instruction_dst(instr));
        for block in blocks(instr) {
            scan(block, defined, found);
        }
    }
}

pub(super) fn holds(code: &[Instr], want: fn(&Instr) -> bool) -> bool {
    code.iter()
        .any(|i| want(i) || blocks(i).into_iter().any(|block| holds(block, want)))
}
