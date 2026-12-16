//! The `while` back-edge check of the SSA verifier (std-surface). Moved verbatim out of `verify.rs`: a pure move, no change of behavior.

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
    enclosing: &BTreeSet<ValueId>,
) -> Result<(), ValueId> {
    // Reachable = everything defined before the loop, plus every id the cond and
    // body produce. A genuine back-edge value is reachable in this set.
    let mut reachable = enclosing.clone();
    for instr in cond_instrs {
        expose_region_definitions(instr, &mut reachable);
    }
    for instr in body {
        expose_region_definitions(instr, &mut reachable);
    }
    for (_name, post_id) in live_vars {
        if !reachable.contains(post_id) {
            return Err(*post_id);
        }
    }
    Ok(())
}
