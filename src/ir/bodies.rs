// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which instructions hold other instructions.

use super::Instr;

/// Step D (S2b) — the SINGLE enumeration of the sub-instruction streams an
/// instruction owns. Every consumer that walks the instruction tree (the
/// v0x03 wire-version predicate below, and any future whole-tree traversal)
/// goes through here so they can NEVER disagree about which variants carry
/// bodies: if a new body-carrying variant is added, this one function updates
/// them all. Returns a fixed `[&[Instr]; 3]` (zero-alloc; empty slices are
/// inert on recursion) covering the exact set of `Vec<Instr>` fields —
/// `FnDef.body`, `While.{cond_instrs,body}`, `If.{cond_instrs,then_instrs,
/// else_instrs}`, `Region.body`. UNLIKE the scope-local lookups, this INCLUDES
/// `FnDef.body`: the version predicate must find a `value_types` table buried
/// in any function at any nesting depth (a `FnDef` inside a `Region` inside an
/// `If` still counts), so it crosses `FnDef` boundaries the scope walks stop at.
/// Without `std-surface` only `FnDef` carries a body.
pub(crate) fn instr_bodies(instr: &Instr) -> [&[Instr]; 3] {
    const NONE: &[Instr] = &[];
    match instr {
        Instr::FnDef { body, .. } => [body.as_slice(), NONE, NONE],
        #[cfg(feature = "std-surface")]
        Instr::While {
            cond_instrs, body, ..
        } => [cond_instrs.as_slice(), body.as_slice(), NONE],
        #[cfg(feature = "std-surface")]
        Instr::If {
            cond_instrs,
            then_instrs,
            else_instrs,
            ..
        } => [
            cond_instrs.as_slice(),
            then_instrs.as_slice(),
            else_instrs.as_slice(),
        ],
        #[cfg(feature = "std-surface")]
        Instr::Region { body, .. } => [body.as_slice(), NONE, NONE],
        // Every non-body-carrying variant. WARNING to maintainers: if a NEW
        // `Vec<Instr>` body field is ever added to an `Instr` variant, add an arm
        // ABOVE — a body left under this wildcard is invisible to the version
        // predicate, so a table buried in it would derive v0x02 while non-empty.
        // The emit-side tripwire (assert!(value_types.is_empty()) in the OP_FN_DEF
        // arm at v0x02) converts that into a loud panic rather than a lossy
        // artifact, so the failure is fail-closed — but it is caught at emit time,
        // not compile time. Keep this set in lockstep with the `Vec<Instr>` fields.
        _ => [NONE, NONE, NONE],
    }
}

/// Can `instr` hold a body? The same variants as in [`instr_bodies`]: most records have none, and
/// a walk asks this for each of them.
#[inline]
pub(crate) fn has_bodies(instr: &Instr) -> bool {
    let has = match instr {
        Instr::FnDef { .. } => true,
        #[cfg(feature = "std-surface")]
        Instr::While { .. } | Instr::If { .. } | Instr::Region { .. } => true,
        _ => false,
    };
    debug_assert!(has || instr_bodies(instr).iter().all(|body| body.is_empty()));
    has
}
