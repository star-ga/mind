// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The static types of the integer pass and how two of them meet.

use crate::ast::TypeAnn;
use crate::eval::declared_width::{NarrowScalar, narrow_scalar_kind};

/// What the pass knows about the type of a value.
#[derive(Clone, Debug, PartialEq)]
pub(in crate::eval) enum Ty {
    Is(TypeAnn),
    /// An integer literal: the context gives its type, `i64` without one.
    Lit,
    /// No value: the expression leaves its block.
    Never,
    /// No declaration gives the type.
    No,
}

/// An integer type, by the way that an operation on it runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Int {
    U64,
    /// 8 or 16 bits.
    Narrow(NarrowScalar),
    /// 32 bits.
    Half(NarrowScalar),
    /// A signed 64-bit integer.
    Wide,
}

/// The part of a type that no declaration gives (the error of `Ok(1)`).
pub(super) const HOLE: &str = "?";
/// The part of a type that is a literal so far (the `5` of `Some(5)`): see [`Ty::Lit`].
pub(super) const OPEN: &str = "?i";

pub(super) fn int_of(ty: &TypeAnn) -> Option<Int> {
    match (narrow_scalar_kind(ty), ty) {
        (Some(kind), _) if width(kind) < 32 => Some(Int::Narrow(kind)),
        (Some(kind), _) => Some(Int::Half(kind)),
        (None, TypeAnn::ScalarI64) => Some(Int::Wide),
        (None, TypeAnn::Named(name)) => match name.as_str() {
            "u64" => Some(Int::U64),
            "i64" | "usize" | "isize" => Some(Int::Wide),
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn width(kind: NarrowScalar) -> u32 {
    match kind {
        NarrowScalar::Signed(width) | NarrowScalar::Unsigned(width) => width,
    }
}

pub(super) fn is_float(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::ScalarF64 | TypeAnn::ScalarF32 => true,
        TypeAnn::Named(name) => matches!(name.as_str(), "f64" | "f32"),
        _ => false,
    }
}

impl Ty {
    pub(super) fn int(&self) -> Option<Int> {
        match self {
            Ty::Is(ty) => int_of(ty),
            _ => None,
        }
    }

    pub(super) fn or_i64(self) -> Ty {
        match self {
            Ty::Lit => Ty::Is(TypeAnn::ScalarI64),
            Ty::Is(mut ty) => {
                settle(&mut ty);
                Ty::Is(ty)
            }
            other => other,
        }
    }

    pub(super) fn ann(self) -> TypeAnn {
        match self {
            Ty::Is(ty) => ty,
            Ty::Lit => TypeAnn::Named(OPEN.to_string()),
            _ => TypeAnn::Named(HOLE.to_string()),
        }
    }

    pub(super) fn of(ty: &TypeAnn) -> Ty {
        match ty {
            TypeAnn::Named(name) if name == HOLE => Ty::No,
            TypeAnn::Named(name) if name == OPEN => Ty::Lit,
            ty => Ty::Is(ty.clone()),
        }
    }

    /// The name of a struct, an enum or a string, through a borrow.
    pub(super) fn name(&self) -> Option<&str> {
        let mut ty = match self {
            Ty::Is(ty) => ty,
            _ => return None,
        };
        while let TypeAnn::Ref { target, .. } = ty {
            ty = target;
        }
        match ty {
            TypeAnn::Named(name) if name != HOLE => Some(name),
            _ => None,
        }
    }

    pub(super) fn is_sum(&self) -> bool {
        matches!(self, Ty::Is(TypeAnn::Generic { name, .. }) if name == "Option" || name == "Result")
    }
}

/// Give each literal part of `ty` the type of a literal without a context.
fn settle(ty: &mut TypeAnn) {
    match ty {
        TypeAnn::Named(name) if name == OPEN => *ty = TypeAnn::ScalarI64,
        TypeAnn::Generic { args: parts, .. } | TypeAnn::Tuple { elements: parts } => {
            parts.iter_mut().for_each(settle);
        }
        _ => {}
    }
}

pub(super) fn generic(name: &str, args: Vec<TypeAnn>) -> Ty {
    Ty::Is(TypeAnn::Generic {
        name: name.to_string(),
        args,
    })
}

/// The type of payload `at` of an `Option` or a `Result`.
pub(super) fn payload(of: &Ty, at: usize) -> Ty {
    match of {
        Ty::Is(TypeAnn::Generic { args, .. }) if of.is_sum() => args.get(at).map_or(Ty::No, Ty::of),
        _ => Ty::No,
    }
}

/// The type of an element of a collection.
pub(super) fn element(of: Ty) -> Ty {
    match of {
        Ty::Is(TypeAnn::Array { element, .. } | TypeAnn::Slice { element, .. }) => Ty::of(&element),
        Ty::Is(TypeAnn::Ref { target, .. }) => element(Ty::Is(*target)),
        Ty::Is(TypeAnn::Generic { name, args }) => match name.as_str() {
            "array" | "set" | "Vec" => args.first().map_or(Ty::No, Ty::of),
            "map" => args.get(1).map_or(Ty::No, Ty::of),
            _ => Ty::No,
        },
        _ => Ty::No,
    }
}

/// The type of an arithmetic result: an unsigned 64-bit operand wins, then the widest one, the left of two that are equally wide.
pub(super) fn arith(left: Ty, right: Ty) -> Ty {
    match (left, right) {
        (Ty::Never | Ty::Lit, other) | (other, Ty::Never | Ty::Lit) => other,
        (Ty::No, other) | (other, Ty::No)
            if matches!(other.int(), Some(Int::Wide | Int::Half(_))) =>
        {
            Ty::No
        }
        (Ty::No, other) | (other, Ty::No) => other,
        (l, r) => match (l.int(), r.int()) {
            (Some(Int::U64), _) => l,
            (_, Some(Int::U64)) => r,
            (Some(Int::Wide), Some(_)) => l,
            (Some(_), Some(Int::Wide)) => r,
            // The signs differ: 64 bits hold both.
            (Some(Int::Half(a)), Some(Int::Half(b))) if a != b => Ty::Is(TypeAnn::ScalarI64),
            (Some(Int::Half(_)), Some(_)) => l,
            (Some(_), Some(Int::Half(_))) => r,
            (Some(Int::Narrow(a)), Some(Int::Narrow(b))) if width(b) > width(a) => r,
            _ => l,
        },
    }
}

/// The type of a value that has one of two sources, joined part by part.
pub(super) fn merge(a: Ty, b: Ty) -> Ty {
    let part = |(x, y): (&TypeAnn, &TypeAnn)| merge(Ty::of(x), Ty::of(y)).ann();
    match (a, b) {
        (
            Ty::Is(TypeAnn::Generic { name, args }),
            Ty::Is(TypeAnn::Generic {
                name: other,
                args: others,
            }),
        ) if name == other => generic(&name, args.iter().zip(&others).map(part).collect()),
        (Ty::Is(TypeAnn::Tuple { elements }), Ty::Is(TypeAnn::Tuple { elements: others }))
            if elements.len() == others.len() =>
        {
            let elements = elements.iter().zip(&others).map(part).collect();
            Ty::Is(TypeAnn::Tuple { elements })
        }
        (a, b) => arith(a, b),
    }
}
