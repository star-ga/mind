// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! `Option<T>` and `Result<T, E>` in the lane. A value is the address of its tag and its payload,
//! as on the MLIR route, and the compiler marked `nbsums01` lowers each form
//! (`examples/mindc_mind/nb_sum_walk.mind`); these checks only admit the forms. The lowered module
//! has the address as an i64 and an f64 payload as its bits.

use super::names::scalar_named;
use super::records::Records;
use super::types::{Check, Ty, equal, reject};
use crate::ast::{Node, TypeAnn};
use crate::eval::sum_methods::{Family, prelude_variant};

/// The type of a payload. `Any`: the form does not say it (`Ok(1)` has no type for its error).
/// `Absent`: the second one of an `Option`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Payload {
    I64,
    Bool,
    F64,
    List,
    Any,
    Absent,
}

impl Payload {
    fn of(ty: Ty) -> Check<Payload> {
        match ty {
            Ty::I64 => Ok(Payload::I64),
            Ty::Bool => Ok(Payload::Bool),
            Ty::F64 => Ok(Payload::F64),
            Ty::List => Ok(Payload::List),
            Ty::Never => Ok(Payload::Any),
            _ => reject("lane.source.sum_payload"),
        }
    }

    fn ty(self) -> Ty {
        match self {
            Payload::I64 => Ty::I64,
            Payload::Bool => Ty::Bool,
            Payload::F64 => Ty::F64,
            Payload::List => Ty::List,
            Payload::Any | Payload::Absent => Ty::Never,
        }
    }

    fn fits(self, other: Payload) -> bool {
        match (self, other) {
            (Payload::Absent, _) | (_, Payload::Absent) => self == other,
            _ => equal(self.ty(), other.ty()).is_ok(),
        }
    }
}

/// Is a value of the payloads `a` one of the payloads `b`?
pub(super) fn fit(a: [Payload; 2], b: [Payload; 2]) -> bool {
    a[0].fits(b[0]) && a[1].fits(b[1])
}

/// A name that the prelude gives to one of the two types or to a variant of them.
fn of_prelude(name: &str) -> bool {
    matches!(name, "Option" | "Result" | "Some" | "None" | "Ok" | "Err")
}

/// Does `items` declare a name of the prelude itself? The names are then not those of the prelude
/// alone, and the image keeps each refusal.
pub(super) fn own_names(items: &[Node]) -> bool {
    items.iter().any(|item| match item {
        Node::FnDef(f, _) => of_prelude(&f.name),
        Node::StructDef { name, .. }
        | Node::Const { name, .. }
        | Node::TypeAlias { name, .. }
        | Node::TraitDef { name, .. } => of_prelude(name),
        Node::EnumDef { name, variants, .. } => {
            of_prelude(name) || variants.iter().any(|v| of_prelude(&v.name))
        }
        Node::ExternBlock { fns, .. } => fns.iter().any(|f| of_prelude(&f.name)),
        _ => false,
    })
}

/// The type of an annotation `Option<T>` or `Result<T, E>`; `None` for each other one, and for
/// these two when the compiler has no mark.
pub(super) fn named(ann: &TypeAnn, records: &Records) -> Option<Check<Ty>> {
    let TypeAnn::Generic { name, args } = ann else {
        return None;
    };
    let payload = |ann: &TypeAnn| scalar_named(ann, records).and_then(Payload::of);
    let payloads = match (name.as_str(), args.as_slice()) {
        _ if !records.sums => return None,
        ("Option", [some]) => payload(some).map(|some| [some, Payload::Absent]),
        ("Result", [ok, err]) => payload(ok).and_then(|ok| Ok([ok, payload(err)?])),
        _ => return None,
    };
    Some(payloads.map(Ty::Sum))
}

/// The value of the bare constructor `name` with the payload `given`, `None` for another name.
pub(super) fn built(name: &str, given: &[Ty], records: &Records) -> Option<Check<Ty>> {
    let (family, success) =
        prelude_variant(name).filter(|_| records.sums && !name.contains(':'))?;
    let payloads = match (family, success, given) {
        (Family::Option, false, []) => Ok([Payload::Any, Payload::Absent]),
        (Family::Option, true, [some]) => Payload::of(*some).map(|p| [p, Payload::Absent]),
        (Family::Result, true, [ok]) => Payload::of(*ok).map(|p| [p, Payload::Any]),
        (Family::Result, false, [err]) => Payload::of(*err).map(|p| [Payload::Any, p]),
        _ => reject("lane.call.arity"),
    };
    Some(payloads.map(Ty::Sum))
}

/// The value of `sum.name(args)`.
pub(super) fn method(of: [Payload; 2], name: &str, args: &[Ty]) -> Check<Ty> {
    match (name, args) {
        ("unwrap_or", [other]) => {
            equal(*other, of[0].ty())?;
            Ok(if of[0] == Payload::Any {
                *other
            } else {
                of[0].ty()
            })
        }
        _ => reject("lane.source.method_call"),
    }
}
