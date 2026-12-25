// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Whether a module holds an aggregate `value_types` table, which selects the
//! mic@3 wire version.

use super::IRModule;
#[cfg(feature = "std-surface")]
use super::{Instr, instr_bodies};

impl IRModule {
    /// Step D (S2b) — the mic@3 wire-version predicate. Does ANY SSA scope in
    /// this module carry a non-empty aggregate `value_types` table (the module
    /// table or any `FnDef`'s, at any nesting depth)? `emit_mic3` calls this
    /// ONCE before writing the header: `true` selects the v0x03 layout (which
    /// serializes the tables in co-located sections), `false` keeps the
    /// byte-for-byte legacy v0x02 layout. The signature is unconditional so the
    /// wire path compiles in every feature configuration; under
    /// `not(feature = "std-surface")` there is no `value_types` field to carry a
    /// type at all, so the answer is trivially `false` and every module emits
    /// v0x02 exactly as before.
    pub(crate) fn has_scoped_value_types(&self) -> bool {
        #[cfg(feature = "std-surface")]
        {
            !self.value_types.is_empty() || instrs_have_scoped_value_types(&self.instrs)
        }
        #[cfg(not(feature = "std-surface"))]
        {
            false
        }
    }
}

/// Step D (S2b) — does any SSA scope reachable from `instrs` carry a non-empty
/// aggregate `value_types` table? Recurses THROUGH every body-carrying variant
/// (via [`instr_bodies`]), including `FnDef` boundaries, checking each `FnDef`'s
/// own table. Drives the mic@3 wire-version derivation in `emit_mic3`: a module
/// with every table empty stays byte-for-byte v0x02, so pipeline-produced
/// modules (which never populate a table until the S3 slice) are unaffected.
#[cfg(feature = "std-surface")]
fn instrs_have_scoped_value_types(instrs: &[Instr]) -> bool {
    for i in instrs {
        if let Instr::FnDef { value_types, .. } = i {
            if !value_types.is_empty() {
                return true;
            }
        }
        for body in instr_bodies(i) {
            if instrs_have_scoped_value_types(body) {
                return true;
            }
        }
    }
    false
}
