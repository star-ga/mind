//! The `while` back-edge check of the SSA verifier (std-surface), and what a `region` exposes.

use super::*;

/// Validate a `While` node's loop-carried back-edge values — the soundness
/// core of the loop analog of the #24 `If` fix, SHARED by both verifiers so
/// they can never diverge.
///
/// Each `live_vars` post-body id is the value a loop-carried var holds at the
/// END of the body — the back-edge value forwarded to the loop header on the
/// next iteration. It must be an SSA value that is DEFINED and dominates the
/// back-edge: either a definition produced INSIDE the loop (`cond` ∪ `body`) or
/// a value live from the ENCLOSING (pre-loop) scope. The latter is legitimate
/// because a plain rebinding such as `a = b` re-points a carried var at another
/// already-live id without emitting a new instruction (e.g. `a`'s back-edge
/// becomes `b`'s pre-loop id), and a no-op `s = s` keeps the init id.
///
/// What is NOT legitimate — and what this check rejects — is a `live_vars`
/// back-edge id that is defined NOWHERE in `enclosing ∪ cond ∪ body`: a forged
/// or dangling id whose value the loop header would read out of thin air (a
/// use-before-def on the back-edge). Pre-fix the verifier exposed the post-body
/// ids unconditionally and never checked them, so such a forgery passed clean.
///
/// Returns `Err(offending_post_id)` on the first undefined back-edge id.
#[cfg(feature = "std-surface")]
pub(super) fn validate_while_backedges(
    cond_instrs: &[Instr],
    body: &[Instr],
    live_vars: &[(String, ValueId)],
    scope: &Scope<'_>,
    enclosing: usize,
) -> Result<(), ValueId> {
    if live_vars.is_empty() {
        return Ok(());
    }
    // Reachable = everything defined before the loop (`scope` before the mark
    // `enclosing`, never a copy of it), plus every id the cond and body expose.
    let mut exposed = BTreeSet::new();
    for instr in cond_instrs.iter().chain(body) {
        expose_region_definitions(instr, &mut exposed);
    }
    for (_name, post_id) in live_vars {
        if !scope.contains_before(enclosing, post_id) && !exposed.contains(post_id) {
            return Err(*post_id);
        }
    }
    Ok(())
}

/// What a `region` gives to the code after it: its `result`, and, when its exit id is the smaller
/// one (`eval::region_exit::ids`), the merge ids of the `if` that is its last statement. The
/// lowering binds the outer variables to them. The body runs always, so they dominate that code.
#[cfg(feature = "std-surface")]
pub(super) fn expose_region(instr: &Instr, scope: &mut impl DefSink) {
    let Instr::Region {
        body,
        result,
        enter_id,
        exit_id,
        ..
    } = instr
    else {
        return;
    };
    scope.add(*result);
    if exit_id < enter_id {
        if let Some(last @ Instr::If { .. }) = body.last() {
            expose_region_definitions(last, scope);
        }
    }
}
