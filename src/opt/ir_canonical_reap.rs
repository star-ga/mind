//! REAP dead-expert DCE and dead-value pruning of the IR canonicalizer (from `ir_canonical.rs`).

use super::*;
use crate::ir::{has_bodies, instr_bodies};

/// Returns true iff any `FnDef` in the module's top-level instruction stream carries a
/// `reap_threshold` attribute.  O(n) scan; result cached by caller.
pub(super) fn module_has_reap_threshold(module: &IRModule) -> bool {
    module.instrs.iter().any(|instr| {
        matches!(
            instr,
            Instr::FnDef {
                reap_threshold: Some(_),
                ..
            }
        )
    })
}

/// Dead-expert DCE pass (REAP-style).
///
/// For each `FnDef` with `reap_threshold = Some(t)`:
///  1. Collect all `Instr::Call` sites that reference the function anywhere in the module, at
///     any depth. A module without `main` is one file of a program and stays as it is.
///  2. If the function has zero `Instr::Call` references AND there are no other `FnDef` nodes in
///     the module that could act as implicit callers (e.g. through paths the lowerer has not yet
///     emitted `Instr::Call` for), the expert is considered dead and its body is replaced with a
///     `ConstI64(ret_id, 0)` tombstone to preserve SSA integrity.
///
/// The conservative "no other FnDefs" guard prevents false positives when the IR lowering pass
/// does not yet emit `Instr::Call` for all user-defined function invocations.  In that regime a
/// router function is represented as a `FnDef` in the module but does not produce explicit
/// `Instr::Call` entries for experts it dispatches to.
///
/// In production MoE routing, routing decisions gate expert reachability at compile time when the
/// threshold is known statically.  This pass implements the conservative baseline;
/// threshold-guided pruning (retaining top-k experts based on activation statistics) is a
/// follow-up requiring routing-function analysis.
///
/// Reference (REAP pruning).
///
/// The pass is idempotent and feature-gated (only runs when `module_has_reap_threshold` returns
/// true).
pub(super) fn prune_dead_experts(module: &mut IRModule) {
    // Without the entry this is one file of a program: another file can call each function.
    let entry = |instr: &Instr| matches!(instr, Instr::FnDef { name, .. } if name == "main");
    if !module.instrs.iter().any(entry) {
        return;
    }
    // The names of all functions that something calls, also in a loop or in a branch. The entry
    // and a function that the module exports have a caller outside of it.
    let mut all_called: BTreeSet<String> = module.exports.iter().cloned().collect();
    all_called.insert("main".to_string());
    let mut pending: Vec<&Instr> = module.instrs.iter().collect();
    while let Some(instr) = pending.pop() {
        if let Instr::Call { name, .. } = instr {
            all_called.insert(name.clone());
        }
        pending.extend(instr_bodies(instr).into_iter().flatten());
    }

    // Conservative guard: if there are any FnDef nodes WITHOUT reap_threshold
    // in the module, they could be router/caller functions that invoke experts
    // through code paths the lowerer has not yet represented as Instr::Call.
    // In that case we cannot safely prune — skip the pass entirely.
    let has_potential_callers = module.instrs.iter().any(|instr| {
        matches!(
            instr,
            Instr::FnDef {
                reap_threshold: None,
                ..
            }
        )
    });
    if has_potential_callers {
        return;
    }

    // Tombstone unreachable expert bodies.
    for instr in &mut module.instrs {
        if let Instr::FnDef {
            name,
            reap_threshold: Some(_),
            body,
            ret_id,
            ..
        } = instr
        {
            if !all_called.contains(name) {
                // Replace body with a single tombstone instruction.
                let tombstone_id = ret_id.unwrap_or(ValueId(usize::MAX));
                *body = vec![Instr::ConstI64(tombstone_id, 0)];
            }
        }
    }
}

/// Every value that `instr` reads, inside of its blocks too: a loop or a branch reads
/// values of the enclosing stream that none of its own operands name.
pub(crate) fn for_each_read(instr: &Instr, f: &mut dyn FnMut(ValueId)) {
    for_each_operand(instr, &mut *f);
    // The next value of a variable can be one from before the loop: `q = p`. So can a condition,
    // the value of a branch and that of a region: a bare name there makes no instruction.
    #[cfg(feature = "std-surface")]
    match instr {
        Instr::While {
            cond_id, live_vars, ..
        } => {
            f(*cond_id);
            live_vars.iter().for_each(|(_, next)| f(*next));
        }
        Instr::If {
            cond_id,
            then_result,
            else_result,
            ..
        } => [cond_id, then_result, else_result]
            .into_iter()
            .for_each(|id| f(*id)),
        Instr::Region { result, .. } => f(*result),
        _ => {}
    }
    if has_bodies(instr) && !matches!(instr, Instr::FnDef { .. }) {
        for inner in instr_bodies(instr).into_iter().flatten() {
            for_each_read(inner, f);
        }
    }
}

pub(super) fn prune_dead(instrs: &mut Vec<Instr>, n: usize) {
    // Flat bitset keyed by ValueId.0 (ids are minted in 0..n); the bounds-checked
    // `get`/`get_mut` read the REAP tombstone `ValueId(usize::MAX)` as unused.
    let mut used: Vec<bool> = vec![false; n];
    let is_used = |used: &[bool], id: ValueId| used.get(id.0).copied().unwrap_or(false);
    let mark =
        |used: &mut [bool], id: ValueId| used.get_mut(id.0).into_iter().for_each(|s| *s = true);
    let mut consts: Option<Vec<Option<i64>>> = None; // built on the first dead div or rem
    for instr in instrs.iter().rev() {
        if let Some(dst) = instruction_dst(instr).filter(|d| !is_used(&used, *d)) {
            if removable_when_dead(instr, |v| const_of(&mut consts, instrs, n, v)) {
                continue;
            }
            mark(&mut used, dst); // it may trap or has an effect: `retain` keeps it
        }
        for_each_read(instr, &mut |operand| mark(&mut used, operand));
    }
    instrs.retain(|instr| instruction_dst(instr).is_none_or(|dst| is_used(&used, dst)));
}

/// The `ConstI64` value of `v`; the table of the stream is built on the first call.
fn const_of(t: &mut Option<Vec<Option<i64>>>, s: &[Instr], n: usize, v: ValueId) -> Option<i64> {
    let table = t.get_or_insert_with(|| {
        let mut t = vec![None; n];
        for instr in s {
            if let Instr::ConstI64(id, c) = instr {
                if let Some(slot) = t.get_mut(id.0) {
                    *slot = Some(*c);
                }
            }
        }
        t
    });
    table.get(v.0).copied().flatten()
}

/// An instruction with an unread result is deleted only if it has no effect and cannot trap.
#[rustfmt::skip] // data table: the variants with no effect and no trap, keyed on what each denotes
fn removable_when_dead(instr: &Instr, k: impl FnOnce(ValueId) -> Option<i64>) -> bool {
    use crate::ir::{BinOp as B, Instr as I};
    match instr {
        // Div and rem stop (exit 79) on a zero divisor; -1 (`MIN / -1`) is kept too. `k`: constant.
        I::BinOp { op: B::Div | B::Mod, rhs, .. } => k(*rhs).is_some_and(|d| !matches!(d, -1 | 0)),
        I::BinOp { op: B::Add | B::Sub | B::Mul, .. }
        | I::BinOp { op: B::Lt | B::Le | B::Gt | B::Ge | B::Eq | B::Ne, .. } | I::ConstI64(..)
        | I::ConstF64(..) | I::ConstTensor(..) | I::ConstDenseTensor { .. }
        | I::Param { .. } | I::Sum { .. } | I::Mean { .. } | I::Relu { .. } | I::ReluGrad { .. }
        | I::Reshape { .. } | I::ExpandDims { .. } | I::Squeeze { .. } | I::Transpose { .. }
        | I::Dot { .. } | I::MatMul { .. } | I::Conv2d { .. } | I::Conv2dGradInput { .. }
        | I::Conv2dGradFilter { .. } | I::Index { .. } | I::Slice { .. } | I::SparseAttr { .. }
        => true,
        #[cfg(feature = "std-surface")]
        I::BinOp { op: B::BitAnd | B::BitOr | B::BitXor | B::Shl | B::Shr, .. } | I::ConstStr { .. }
        | I::ConstArray { .. } | I::VecFma { .. } | I::VecMulAddQ16 { .. } | I::VecReduceAdd { .. }
        | I::VecReduceAddI64 { .. } => true,
        // Calls, array loads and stores, gathers, vector loads, `If` and `Region` stay.
        _ => false,
    }
}
