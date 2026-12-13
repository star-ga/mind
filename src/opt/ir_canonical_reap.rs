//! REAP dead-expert DCE of the IR canonicalizer. Moved verbatim out of `ir_canonical.rs`: a pure move, no change of behavior.

use super::*;

/// Returns true iff any `FnDef` in the module's top-level instruction stream
/// carries a `reap_threshold` attribute.  O(n) scan; result cached by caller.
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
///  1. Collect all `Instr::Call` sites that reference the function anywhere in
///     the module (top-level and nested inside other `FnDef` bodies).
///  2. If the function has zero `Instr::Call` references AND there are no other
///     `FnDef` nodes in the module that could act as implicit callers (e.g.
///     through paths the lowerer has not yet emitted `Instr::Call` for), the
///     expert is considered dead and its body is replaced with a
///     `ConstI64(ret_id, 0)` tombstone to preserve SSA integrity.
///
/// The conservative "no other FnDefs" guard prevents false positives when the
/// IR lowering pass does not yet emit `Instr::Call` for all user-defined
/// function invocations.  In that regime a router function is represented as a
/// `FnDef` in the module but does not produce explicit `Instr::Call` entries
/// for experts it dispatches to.
///
/// In production MoE routing, routing decisions gate expert reachability at
/// compile time when the threshold is known statically.  This pass implements
/// the conservative baseline; threshold-guided pruning (retaining top-k experts
/// based on activation statistics) is a follow-up requiring routing-function
/// analysis.
///
/// Reference (REAP pruning).
///
/// The pass is idempotent and feature-gated (only runs when
/// `module_has_reap_threshold` returns true).
pub(super) fn prune_dead_experts(module: &mut IRModule) {
    // Collect names of all functions that are explicitly called via Instr::Call
    // — both at top-level and inside any FnDef body.
    let mut all_called: BTreeSet<String> = BTreeSet::new();
    for instr in &module.instrs {
        match instr {
            Instr::Call { name, .. } => {
                all_called.insert(name.clone());
            }
            Instr::FnDef { body, .. } => {
                for bi in body {
                    if let Instr::Call { name, .. } = bi {
                        all_called.insert(name.clone());
                    }
                }
            }
            _ => {}
        }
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

pub(super) fn prune_dead(instrs: &mut Vec<Instr>, n: usize) {
    // Flat bitset indexed by ValueId.0 — eliminates the BTreeSet red-black malloc
    // + pointer-chasing for what is a dense integer key space. The lowerer mints
    // every normal id in 0..n, so for in-range ids the marked set and visit order
    // are byte-identical to the old BTreeSet. The lone out-of-range id is the REAP
    // dead-expert tombstone `ValueId(usize::MAX)` (only when a fn carries
    // `reap_threshold`); it is never read, so the bounds-checked `get`/`get_mut`
    // treat it as unused — exactly as `BTreeSet::contains` would — instead of
    // panicking. The checks are perfectly predicted for the common in-range path.
    let mut used: Vec<bool> = vec![false; n];
    let is_used = |used: &[bool], id: ValueId| used.get(id.0).copied().unwrap_or(false);
    let mark = |used: &mut [bool], id: ValueId| {
        if let Some(slot) = used.get_mut(id.0) {
            *slot = true;
        }
    };
    for instr in instrs.iter().rev() {
        match instr {
            Instr::Output(id) => {
                mark(&mut used, *id);
            }
            other => {
                let dst = instruction_dst(other);
                // Keep instructions whose destination is either unused (None) or present
                // in the `used` set. Clippy prefers `is_none_or` over `map_or(true, ...)`.
                if dst.is_none_or(|id| is_used(&used, id)) {
                    for_each_operand(other, |operand| {
                        mark(&mut used, operand);
                    });
                }
            }
        }
    }

    // Retain in place — the predicate keeps exactly the same instructions, in the
    // same order, as the old clone-into-a-new-Vec loop, so canonical output stays
    // byte-identical while avoiding the per-instruction clone + the second Vec.
    instrs.retain(|instr| instruction_dst(instr).is_none_or(|dst| is_used(&used, dst)));
}
