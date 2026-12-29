// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Which type fits the place of which other one.

use super::sums;
use super::types::{Cell, Check, Ty, reject};

impl Cell {
    /// The type of a cell as a value.
    pub(super) fn ty(self) -> Ty {
        match self {
            Cell::Record(id) => Ty::Record(id),
            Cell::Word | Cell::Empty => Ty::I64,
        }
    }
}

/// The type a value read observes: a store result reads as its defined 0.
pub(super) fn value(ty: Ty) -> Ty {
    if matches!(ty, Ty::Store | Ty::Bool) {
        Ty::I64
    } else {
        ty
    }
}

/// Width-erased IR view: i32/u32/ptr all travel in 64-bit slots, so legacy IR
/// cannot tell them apart, and a list, a record or a sum is its address. Source facts remain
/// mandatory for the real types.
pub(super) fn word(ty: Ty) -> Ty {
    match ty {
        Ty::I32 | Ty::U32 | Ty::U64 | Ty::Small(_) | Ty::Ptr => Ty::I64,
        Ty::List(_) | Ty::Record(_) | Ty::Sum(_) => Ty::I64,
        Ty::Foreign => Ty::Never,
        other => other,
    }
}

/// `ty` says which declaration the value has: only the same type fits it.
fn declared(ty: Ty) -> bool {
    matches!(ty, Ty::Record(_) | Ty::List(_) | Ty::Sum(_))
}

/// A list without an element is a list of each kind.
fn empty(actual: Ty, wanted: Ty) -> bool {
    actual == Ty::List(Cell::Empty) && matches!(wanted, Ty::List(_))
}

pub(super) fn equal(actual: Ty, wanted: Ty) -> Check<()> {
    // A store result fits a statement slot (Unit) and an i64 value slot.
    let store_fits = actual == Ty::Store && matches!(wanted, Ty::I64 | Ty::Unit);
    if actual == wanted
        || matches!((actual, wanted), (Ty::Bool, Ty::I64) | (Ty::I64, Ty::Bool))
        || actual == Ty::Never
        || wanted == Ty::Never
        || actual == Ty::Foreign && !declared(wanted)
        || wanted == Ty::Foreign && !declared(actual)
        || empty(actual, wanted)
        || store_fits
        || matches!((actual, wanted), (Ty::Sum(a), Ty::Sum(b)) if sums::fit(a, b))
    {
        Ok(())
    } else {
        reject("lane.type.mismatch")
    }
}

pub(super) fn unify(a: Ty, b: Ty) -> Check<Ty> {
    if a == Ty::Never || a == Ty::Foreign && !declared(b) || empty(a, b) {
        return Ok(b);
    }
    if b == Ty::Never || b == Ty::Foreign && !declared(a) || empty(b, a) || a == b {
        return Ok(a);
    }
    match (a, b) {
        (Ty::Bool, Ty::I64) | (Ty::I64, Ty::Bool) => Ok(Ty::Bool),
        (Ty::Store, Ty::I64) | (Ty::I64, Ty::Store) => Ok(Ty::I64),
        (Ty::Sum(a), Ty::Sum(b)) if sums::fit(a, b) || sums::fit(b, a) => {
            Ok(Ty::Sum(sums::join(a, b)))
        }
        _ => reject("lane.type.branch_mismatch"),
    }
}
