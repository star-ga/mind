// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The current value of a variable that a loop carries, by its name, in the MLIR text.
//!
//! The body of a loop writes such a variable as the id of its value before the loop, and
//! `id_subst` puts the block argument there. Two variables with one start value
//! (`let mut y = c; let mut x = c;`) have one id, so an id alone does not say which of them is
//! meant. An `if`, an inner loop and an exit name the variable that they hand on: [`current`]
//! takes the block argument of that name. A read in an expression has no name in the IR; there
//! `eval::lower::loop_start` gives the variables two ids, with `value + 0`; [`start_copy`] is
//! that line for a value that `addi` does not take.

use super::{LoweringContext, ValueKind, tensor_type};
use crate::ir::{BinOp, Instr, ValueId};

/// One enclosing `while` loop, for `break`, `continue` and the regions of its body.
#[derive(Clone)]
pub(super) struct LoopFrame {
    pub(super) lbl: usize,
    /// Each carried variable, in the order of the block arguments of the loop.
    pub(super) carried: Vec<Carried>,
    /// The regions that are open at the loop: a `break` or a `continue` keeps their frames.
    pub(super) regions: usize,
}

#[derive(Clone)]
pub(super) struct Carried {
    pub(super) name: String,
    /// The id of its value before the loop.
    pub(super) init: usize,
    /// Its block argument in the body of the loop, without the `%`.
    pub(super) arg: String,
}

/// The operand `id` as the value of the variable `name`, in the body of the innermost of `loops`.
pub(super) fn current(loops: &[LoopFrame], name: Option<&str>, id: ValueId) -> String {
    let mut carried = loops.last().into_iter().flat_map(|frame| &frame.carried);
    match carried.find(|slot| slot.init == id.0 && name == Some(slot.name.as_str())) {
        Some(slot) => format!("%{}", slot.arg),
        None => format!("%{}", id.0),
    }
}

/// `value` as an operand of an edge of a loop. A loop carries a `bool` in 64 bits,
/// so a comparison is widened first; its name takes a number of the loop labels.
pub(super) fn wide(ctx: &mut LoweringContext, value: String) -> String {
    let id = value
        .strip_prefix('%')
        .and_then(|n| n.parse::<usize>().ok());
    if !id.is_some_and(|n| ctx.i1_values.contains(&ValueId(n))) {
        return value;
    }
    let name = format!("%i1l_{}", ctx.while_label);
    ctx.while_label += 1;
    ctx.emit_line(&format!("    {name} = arith.extui {value} : i1 to i64"));
    name
}

/// Is the condition `cond`, which `instrs` calculate, one bit in the text? Then the branch reads it
/// as it is; any other number is compared with 0, for `trunci` tests its low bit only. The kind
/// `ScalarBool` does not say it: a `bool` parameter has 64 bits. A comparison that no set names is
/// found as the last instruction.
pub(super) fn is_bit(ctx: &LoweringContext, cond: ValueId, instrs: &[Instr]) -> bool {
    use BinOp::{Eq, Ge, Gt, Le, Lt, Ne};
    let compares = |last: &Instr| {
        matches!(
            last,
            Instr::BinOp {
                op: Lt | Le | Gt | Ge | Eq | Ne,
                ..
            }
        )
    };
    ctx.i1_values.contains(&cond) || instrs.last().is_some_and(compares)
}

/// Emit `value + 0`, the copy of a loop start, for a tensor or a float, which `addi` does not
/// take: `dst` is the value itself. It is a `select` of the value with itself, which the copies of
/// an array value count as a move. No other code adds the integer 0 to such a value.
pub(super) fn start_copy(
    ctx: &mut LoweringContext,
    op: BinOp,
    dst: ValueId,
    lhs: ValueId,
    rhs: ValueId,
) -> bool {
    if op != BinOp::Add || ctx.const_i64_map.get(&rhs) != Some(&0) {
        return false;
    }
    let Some(kind) = ctx.values.get(&lhs).cloned() else {
        return false;
    };
    let ty = match &kind {
        ValueKind::Tensor { dtype, shape } => tensor_type(shape, dtype.as_str()),
        #[cfg(feature = "std-surface")]
        ValueKind::ScalarF64 => "f64".to_string(),
        #[cfg(feature = "std-surface")]
        ValueKind::ScalarF32 => "f32".to_string(),
        _ => return false,
    };
    ctx.emit_line(&format!("    %same{} = arith.constant true", dst.0));
    ctx.emit_line(&format!(
        "    %{} = arith.select %same{}, %{}, %{} : {ty}",
        dst.0, dst.0, lhs.0, lhs.0
    ));
    ctx.values.insert(dst, kind);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(lbl: usize, names: &[(&str, usize)]) -> LoopFrame {
        let slot = |(at, (name, init)): (usize, &(&str, usize))| Carried {
            name: name.to_string(),
            init: *init,
            arg: format!("wbod_{lbl}_{at}"),
        };
        LoopFrame {
            lbl,
            carried: names.iter().enumerate().map(slot).collect(),
            regions: 0,
        }
    }

    #[test]
    fn two_names_with_one_id_have_two_values() {
        let loops = [frame(0, &[("w", 1), ("y", 0), ("x", 0)])];
        let value = |name, id| current(&loops, name, ValueId(id));
        assert_eq!(value(Some("y"), 0), "%wbod_0_1");
        assert_eq!(value(Some("x"), 0), "%wbod_0_2");
        // A value that the body made, a variable that the loop does not carry, and no name.
        assert_eq!(value(Some("x"), 7), "%7");
        assert_eq!(value(Some("z"), 0), "%0");
        assert_eq!(value(None, 0), "%0");
    }

    #[test]
    fn the_innermost_loop_counts() {
        let loops = [frame(0, &[("x", 0)]), frame(1, &[("y", 5)])];
        assert_eq!(current(&loops, Some("y"), ValueId(5)), "%wbod_1_0");
        assert_eq!(current(&loops, Some("x"), ValueId(0)), "%0");
        assert_eq!(current(&[], Some("x"), ValueId(0)), "%0");
    }
}
