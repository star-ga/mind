//! Enclosing-scope operand renaming of the native optimizer (std-surface). Moved verbatim out of `native_opt.rs`: a pure move, no change of behavior.

use super::*;

/// Rename value id `from` -> `to` at every ENCLOSING-SCOPE USE in `instrs` (never at a
/// definition — `dst` fields are not visited by [`for_each_operand_mut`]). Used to alias
/// a pruned `If`'s `dst`/merge ids to the surviving branch's value without a copy or a
/// type assumption. Deterministic: one forward pass, no hashmap iteration.
#[cfg(feature = "std-surface")]
pub(super) fn remap_operands(instrs: &mut [Instr], from: ValueId, to: ValueId) {
    if from == to {
        return;
    }
    for ins in instrs.iter_mut() {
        for_each_operand_mut(ins, |op| {
            if *op == from {
                *op = to;
            }
        });
    }
}
