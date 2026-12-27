//! Aggregate-set seeding and while-carry propagation of the frozen profile (std-surface). Moved verbatim out of `frozen_profile.rs`: a pure move, no change of behavior.

use super::*;

/// Seed the aggregate set for one function. ValueIds restart at each `FnDef`,
/// so this must not inherit the caller's set. A parameter is an aggregate only
/// when its declared type is an array or tensor. `bytes[N]` is `Named`, a
/// slice is `Slice`, and neither is included: their index lowering is a
/// pointer add of a scalar address.
#[cfg(feature = "std-surface")]
pub(super) fn seed_fn_aggregates(
    name: &str,
    params: &[(String, ValueId)],
    value_types: &std::collections::BTreeMap<ValueId, crate::ir::ArrayType>,
    module: &IRModule,
    aggs: &mut std::collections::BTreeSet<ValueId>,
) {
    if let Some((tys, _)) = module.fn_signatures.get(name) {
        for ((_, vid), ty) in params.iter().zip(tys.iter()) {
            if type_is_aggregate(ty) {
                aggs.insert(*vid);
            }
        }
    }
    for vid in value_types.keys() {
        aggs.insert(*vid);
    }
}

/// A loop-carried aggregate is the same value under three ids (the pre-loop
/// value, the back-edge value, and the value after the loop). If any one of
/// them is an aggregate, the other two are too, including a use inside the body.
#[cfg(feature = "std-surface")]
pub(super) fn propagate_while(
    init_ids: &[ValueId],
    live_vars: &[(String, ValueId)],
    exit_ids: &[ValueId],
    aggs: &mut std::collections::BTreeSet<ValueId>,
) -> Result<(), super::FrozenProfileRejection> {
    // An operator on two arrays is lowered as a loop over its elements.
    let of_arrays = |name: &str| name.starts_with(crate::eval::int_types::ARRAY_LOOP);
    if live_vars.iter().any(|(name, _)| of_arrays(name)) {
        return super::reject("binop.array_operand");
    }
    let n = init_ids.len().min(live_vars.len()).min(exit_ids.len());
    for i in 0..n {
        let carried = [init_ids[i], live_vars[i].1, exit_ids[i]];
        if carried.iter().any(|id| aggs.contains(id)) {
            for id in carried {
                aggs.insert(id);
            }
        }
    }
    Ok(())
}
