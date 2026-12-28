// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The static types of the integer pass and how two of them meet.

use super::calls::CLOSURE;
use crate::ast::{Literal, Node, TypeAnn};
use crate::eval::declared_width::{NarrowScalar, narrow_scalar_kind};

/// What the pass knows about the type of a value.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Ty {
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
pub(crate) enum Int {
    U64,
    /// 8 or 16 bits.
    Narrow(NarrowScalar),
    /// 32 bits.
    Half(NarrowScalar),
    /// A signed 64-bit integer.
    Wide,
}

/// The part of a type that no declaration gives (the error of `Ok(1)`).
pub(crate) const HOLE: &str = "?";
/// The part of a type that is a literal so far (the `5` of `Some(5)`): see [`Ty::Lit`].
pub(crate) const OPEN: &str = "?i";

pub(super) fn int_of(ty: &TypeAnn) -> Option<Int> {
    match (narrow_scalar_kind(ty), ty) {
        (Some(kind), _) if width(kind) < 32 => Some(Int::Narrow(kind)),
        (Some(kind), _) => Some(Int::Half(kind)),
        (None, TypeAnn::ScalarI64) => Some(Int::Wide),
        (None, TypeAnn::Named(name)) => match name.as_str() {
            "u64" => Some(Int::U64),
            "i64" | "isize" => Some(Int::Wide),
            _ => None,
        },
        _ => None,
    }
}

impl Int {
    pub(super) fn bits(self) -> u32 {
        match self {
            Int::U64 | Int::Wide => 64,
            Int::Narrow(kind) | Int::Half(kind) => width(kind),
        }
    }

    fn is_signed(self) -> bool {
        match self {
            Int::U64 => false,
            Int::Wide => true,
            Int::Narrow(kind) | Int::Half(kind) => matches!(kind, NarrowScalar::Signed(_)),
        }
    }

    /// Does the type hold the number `n`?
    pub(super) fn holds(self, n: i128) -> bool {
        let bits = self.bits() - u32::from(self.is_signed());
        n < 1 << bits && n >= if self.is_signed() { -(1 << bits) } else { 0 }
    }

    /// The type that holds each value of `self` and of `other`; none for a `u64` beside a signed one.
    pub(super) fn join(self, other: Int) -> Option<Int> {
        let (small, large) =
            match (self.bits(), self.is_signed()) <= (other.bits(), other.is_signed()) {
                true => (self, other),
                false => (other, self),
            };
        if small.is_signed() == large.is_signed()
            || large.is_signed() && small.bits() < large.bits()
        {
            return Some(large);
        }
        (small.bits().max(large.bits()) < 64).then_some(Int::Wide)
    }
}

pub(super) fn width(kind: NarrowScalar) -> u32 {
    match kind {
        NarrowScalar::Signed(width) | NarrowScalar::Unsigned(width) => width,
    }
}

/// Does the type `a` hold each value of the type `b`?
pub(super) fn holds(a: NarrowScalar, b: NarrowScalar) -> bool {
    a == b
        || width(a) > width(b)
            && (matches!(a, NarrowScalar::Signed(_)) || matches!(b, NarrowScalar::Unsigned(_)))
}

pub(crate) fn is_float(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::ScalarF64 | TypeAnn::ScalarF32 => true,
        TypeAnn::Named(name) => matches!(name.as_str(), "f64" | "f32"),
        _ => false,
    }
}

impl Ty {
    pub(crate) fn int(&self) -> Option<Int> {
        match self {
            Ty::Is(ty) => int_of(ty),
            _ => None,
        }
    }

    pub(crate) fn or_i64(self) -> Ty {
        match self {
            Ty::Lit => Ty::Is(TypeAnn::ScalarI64),
            Ty::Is(mut ty) => {
                settle(&mut ty);
                Ty::Is(ty)
            }
            other => other,
        }
    }

    pub(crate) fn ann(self) -> TypeAnn {
        match self {
            Ty::Is(ty) => ty,
            Ty::Lit => TypeAnn::Named(OPEN.to_string()),
            _ => TypeAnn::Named(HOLE.to_string()),
        }
    }

    pub(crate) fn of(ty: &TypeAnn) -> Ty {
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

/// The type of an element of a collection. A byte of `bytes` has none: it is read as an `i64`
/// from 0 to 255, so `(b[0] << 8) | b[1]` is a number of two bytes.
pub(crate) fn element(of: Ty) -> Ty {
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

/// The type of the variable of a loop over a collection: a map gives its keys.
pub(super) fn round(of: Ty) -> Ty {
    match of {
        Ty::Is(TypeAnn::Ref { target, .. }) => round(Ty::Is(*target)),
        Ty::Is(TypeAnn::Generic { name, args }) if name == "map" => {
            args.first().map_or(Ty::No, Ty::of)
        }
        of => element(of),
    }
}

/// A literal above `i64::MAX`, also in parentheses: the parser keeps its 64 bits, so the word is
/// negative. No `i64` holds the number: a name or a part of it without a written type is a `u64`.
pub(crate) fn above_i64(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => above_i64(inner),
        Node::Lit(Literal::Int(n), _) => *n < 0,
        _ => false,
    }
}

/// The type of an integer literal without a written one, as a variable or a constant has it.
pub(super) fn literal_type(value: &Node) -> Option<TypeAnn> {
    match value {
        Node::Lit(Literal::Int(n), _) if *n < 0 => Some(TypeAnn::Named("u64".to_string())),
        Node::Lit(Literal::Int(_), _) => Some(TypeAnn::ScalarI64),
        _ => None,
    }
}

/// A borrow of an integer is that integer in an operation: it has the sign and the width.
pub(super) fn through_ref(ty: Ty) -> Ty {
    let mut of = match &ty {
        Ty::Is(of @ TypeAnn::Ref { .. }) => of,
        _ => return ty,
    };
    while let TypeAnn::Ref { target, .. } = of {
        of = target;
    }
    let int = int_of(of).map(|_| Ty::Is(of.clone()));
    int.unwrap_or(ty)
}

/// A borrow of an `Option`, a `Result` or a tuple is read as that value: its parts have the types
/// of the parts.
pub(super) fn parts_of_ref(ty: Ty) -> Ty {
    let mut of = match &ty {
        Ty::Is(of @ TypeAnn::Ref { .. }) => of,
        _ => return ty,
    };
    while let TypeAnn::Ref { target, .. } = of {
        of = target;
    }
    let target = Ty::Is(of.clone());
    let parts = target.is_sum() || matches!(of, TypeAnn::Tuple { .. });
    if parts { target } else { ty }
}

/// The type of a parameter: a borrow of an `Option` or a `Result` gives the payload of that sum,
/// and one of a float is that float.
pub(super) fn held(ty: TypeAnn) -> Ty {
    let mut of = &ty;
    while let TypeAnn::Ref { target, .. } = of {
        of = target;
    }
    let own = Ty::Is(of.clone());
    if own.is_sum() || is_float(of) {
        own
    } else {
        Ty::Is(ty)
    }
}

/// The type of an arithmetic result: an unsigned 64-bit operand wins, then the widest one, the left of two that are equally wide.
pub(crate) fn arith(left: Ty, right: Ty) -> Ty {
    match (left, right) {
        (Ty::Never | Ty::Lit, other) | (other, Ty::Never | Ty::Lit) => other,
        (Ty::No, other) | (other, Ty::No)
            if matches!(other.int(), Some(Int::Wide | Int::Half(_))) =>
        {
            Ty::No
        }
        (Ty::No, other) | (other, Ty::No) => other,
        // A `bool` beside an integer gives no width to the result, on either side.
        (Ty::Is(TypeAnn::ScalarBool), other) if other.int().is_some() => other,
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

/// The type of the written number `n` beside a value of the type `beside`. One that the 32 bits of
/// that value do not hold is an `i64`, as a constant of this value is.
pub(crate) fn number_beside(n: i64, beside: &Ty) -> Ty {
    let signed = i32::try_from(n).is_ok();
    let held = match beside.int() {
        Some(Int::Half(NarrowScalar::Signed(_))) => signed,
        Some(Int::Half(_)) => u32::try_from(n).is_ok() || n < 0 && signed,
        _ => true,
    };
    if held {
        Ty::Lit
    } else {
        Ty::Is(TypeAnn::ScalarI64)
    }
}

/// Has the `Vec` of type `ty` the element `u64`? `None` when `ty` is no `Vec`.
fn unsigned_vec(ty: &Ty) -> Option<bool> {
    match ty {
        Ty::Is(TypeAnn::Named(name)) if name == "Vec" => Some(false),
        Ty::Is(TypeAnn::Generic { name, args }) if name == "Vec" => {
            Some(args.first().and_then(int_of) == Some(Int::U64))
        }
        _ => None,
    }
}

/// The type of a value that has one of two sources, joined part by part.
pub(super) fn merge(a: Ty, b: Ty) -> Ty {
    let part = |(x, y): (&TypeAnn, &TypeAnn)| merge(Ty::of(x), Ty::of(y)).ann();
    // A `Vec` of `u64` words on one path only has no element type: a signed element stays signed.
    if matches!((unsigned_vec(&a), unsigned_vec(&b)), (Some(x), Some(y)) if x != y) {
        return Ty::Is(TypeAnn::Named("Vec".to_string()));
    }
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

/// Does a negative value of `from` stand in an unsigned place of the type `to`?
pub(super) fn loses_sign(from: Int, to: Int) -> bool {
    let signed = |int| {
        matches!(
            int,
            Int::Wide | Int::Narrow(NarrowScalar::Signed(_)) | Int::Half(NarrowScalar::Signed(_))
        )
    };
    signed(from) && !signed(to)
}

/// A type that the language writes as one word: a number or a `bool`.
pub(super) fn scalar(ty: &TypeAnn) -> bool {
    use TypeAnn as T;
    matches!(
        ty,
        T::ScalarI32 | T::ScalarI64 | T::ScalarU32 | T::ScalarF32 | T::ScalarF64 | T::ScalarBool
    )
}

/// Can a name of the type `ty` be a closure? Its record has a name of its own.
pub(super) fn callable(ty: &Ty) -> bool {
    match ty {
        Ty::No => true,
        Ty::Is(TypeAnn::Named(name)) => name.starts_with("__clenv_"),
        Ty::Is(TypeAnn::Generic { name, .. }) => name == CLOSURE,
        _ => false,
    }
}
