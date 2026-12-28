// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The type of a calculation that a generic function takes: the one that the language gives it
//! everywhere else.

use std::collections::HashMap;

use super::infer_concrete_arg_type;
use crate::ast::{Node, TypeAnn};

#[cfg(feature = "std-surface")]
use crate::eval::int_types::{Ty, arith, joined_bits, number_beside};

/// The type of `left op right` for an operator that gives the type of its operands.
pub(crate) fn calculated(
    left: &Node,
    right: &Node,
    bindings: &HashMap<String, TypeAnn>,
    fn_returns: &HashMap<String, TypeAnn>,
) -> Option<TypeAnn> {
    let of = |node| infer_concrete_arg_type(node, bindings, fn_returns);
    let (l, r) = (of(left)?, of(right)?);
    if l == r {
        return Some(l);
    }
    #[cfg(feature = "std-surface")]
    return joined((left, l), (right, r), arith);
    #[cfg(not(feature = "std-surface"))]
    None
}

/// The type of `left & right`, `left | right` or `left ^ right`: the one of the operands, also where
/// a calculation reads the value without a width.
#[cfg(feature = "std-surface")]
pub(crate) fn of_bits(
    left: &Node,
    right: &Node,
    bindings: &HashMap<String, TypeAnn>,
    fn_returns: &HashMap<String, TypeAnn>,
) -> Option<TypeAnn> {
    let of = |node| infer_concrete_arg_type(node, bindings, fn_returns);
    let (l, r) = (of(left)?, of(right)?);
    if l == r {
        return Some(l);
    }
    joined((left, l), (right, r), |l, r| joined_bits(l, r, arith))
}

/// Two integers of different types. A number that is written takes the type of the other side.
#[cfg(feature = "std-surface")]
fn joined(
    (left, l): (&Node, TypeAnn),
    (right, r): (&Node, TypeAnn),
    meet: fn(Ty, Ty) -> Ty,
) -> Option<TypeAnn> {
    use crate::eval::type_aliases::resolve_active;
    use crate::opt::fold::const_int;
    let (l, r) = (Ty::Is(resolve_active(&l)), Ty::Is(resolve_active(&r)));
    if l.int().is_none() || r.int().is_none() {
        return None;
    }
    let side = |node: &Node, own: &Ty, beside: &Ty| {
        const_int(node).map_or_else(|| own.clone(), |n| number_beside(n, beside))
    };
    match meet(side(left, &l, &r), side(right, &r, &l)) {
        Ty::Is(ty) => Some(ty),
        _ => None,
    }
}
