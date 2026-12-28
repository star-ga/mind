// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a read as an `i64` does to a value, and to a value of a written type.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::super::Facts;
use crate::ast::TypeAnn;
use crate::doc::render_type;
use crate::eval::int_types::{Int, Ty, arith};

/// What a read as an `i64` does to a value.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Read {
    /// It gives the value: an `i64`, a `bool`, a text, an enum, a record.
    Right,
    /// A written number, which takes the type of the value beside it and is an `i64` alone. Also a
    /// way that gives no value.
    Open,
    /// No line shows the type.
    Unseen,
    /// The type is made of this type parameter of the function: the argument of the call decides.
    Generic(String, Option<String>),
    /// The type is another one. The text is the type of the whole value, where it is seen.
    Changed(Option<String>),
}

impl Read {
    /// The type of an integer, and of a written number.
    pub(super) fn int(&self) -> Option<Ty> {
        let ty = match self {
            Read::Right => TypeAnn::ScalarI64,
            Read::Open => return Some(Ty::Lit),
            Read::Changed(Some(of)) if of == "usize" => TypeAnn::Named("u64".to_string()),
            Read::Changed(Some(of)) => TypeAnn::Named(of.clone()),
            _ => return None,
        };
        let ty = Ty::Is(ty);
        ty.int().is_some().then_some(ty)
    }

    /// Does an operation with an `i64`, or with a type that is not seen, still have this type? One
    /// with an integer below 64 bits may be an `i64`.
    fn decides(&self) -> bool {
        let small = |ty: Ty| ty.int() != Some(Int::U64);
        matches!(self, Read::Changed(_)) && !self.int().is_some_and(small)
    }

    /// The read of two integers in one operation, which has the type that the lowering gives it.
    fn wider(&self, other: &Read) -> Option<Read> {
        let (own, beside) = (self.int()?, other.int()?);
        let ty = arith(own.clone(), beside);
        Some(match ty.int() {
            None => Read::Open,
            Some(Int::Wide) => Read::Right,
            _ if ty == own => self.clone(),
            _ => other.clone(),
        })
    }

    /// The read of the result of an operation on these two.
    pub(super) fn beside(self, other: Read) -> Read {
        self.wider(&other).unwrap_or_else(|| self.join(other))
    }

    /// The read of a value that is one of these two. An `i64` on one way and a narrower integer on
    /// the other one have no type that both have.
    pub(super) fn join(self, other: Read) -> Read {
        match (self, other) {
            (Read::Open, read) | (read, Read::Open) => read,
            (a, b) if a == b || a.decides() => a,
            (_, b) if b.decides() => b,
            (a, b) => match a.wider(&b) {
                None | Some(Read::Right) => Read::Unseen,
                Some(read) => read,
            },
        }
    }

    /// The read of a value that holds both of these.
    pub(super) fn with(self, other: Read) -> Read {
        let rank = |read: &Read| match read {
            Read::Open => 0,
            Read::Right => 1,
            Read::Unseen => 2,
            Read::Generic(..) => 3,
            Read::Changed(_) => 4,
        };
        match (self, other) {
            (Read::Generic(a, _), Read::Generic(b, _)) if a != b => Read::Unseen,
            (a, b) if rank(&b) > rank(&a) => b,
            (a, _) => a,
        }
    }

    /// The read of one of several things that have one name: it is known where all agree.
    pub(super) fn agree(all: impl Iterator<Item = Read>) -> Read {
        let both = |a: Read, b: Read| if a == b { a } else { Read::Unseen };
        all.reduce(both).unwrap_or(Read::Unseen)
    }

    /// The read of a whole value: a written number with nothing beside it is an `i64`.
    pub(super) fn alone(self) -> Read {
        match self {
            Read::Open => Read::Right,
            read => read,
        }
    }

    /// The read of a part whose place in the value is not seen.
    pub(super) fn part(self) -> Read {
        match self {
            Read::Right | Read::Open => Read::Right,
            _ => Read::Unseen,
        }
    }

    /// The read of a value that holds this one and has the type `whole`, made of the type of it.
    pub(super) fn held(self, whole: impl Fn(String) -> Option<String>) -> Read {
        match self {
            Read::Generic(name, of) => Read::Generic(name, of.and_then(whole)),
            Read::Changed(of) => Read::Changed(of.and_then(whole)),
            read => read,
        }
    }
}

/// The part `at` of a value of the type `ty`: of a tuple, an `Option`, a list or a map.
pub(super) fn part_of<'t>(facts: &Facts<'t>, ty: &'t TypeAnn, at: usize) -> Option<&'t TypeAnn> {
    match facts.resolve(ty) {
        TypeAnn::Tuple { elements } => elements.get(at),
        TypeAnn::Generic { args, .. } => args.get(at),
        TypeAnn::Array { element, .. } | TypeAnn::Slice { element, .. } => Some(element),
        TypeAnn::Ref { target, .. } => part_of(facts, target, at),
        _ => None,
    }
}

/// What a read as an `i64` does to a value of the type `ty`, where `generic` are type parameters.
pub(super) fn typed(facts: &Facts<'_>, ty: &TypeAnn, generic: &[String]) -> Read {
    let whole = || Some(render_type(ty));
    // An operation asks for the integer behind an alias.
    let scalar = || Some(render_type(facts.resolve(ty)));
    let of = |ty: &TypeAnn| typed(facts, ty, generic);
    match facts.resolve(ty) {
        TypeAnn::ScalarI64 | TypeAnn::ScalarBool => Read::Right,
        TypeAnn::ScalarI32 | TypeAnn::ScalarU32 | TypeAnn::ScalarF32 | TypeAnn::ScalarF64 => {
            Read::Changed(scalar())
        }
        TypeAnn::Named(name) if generic.contains(name) => Read::Generic(name.clone(), whole()),
        TypeAnn::Named(name) => match name.as_str() {
            "i8" | "i16" | "i32" | "u8" | "u16" | "u32" | "u64" | "usize" | "f32" | "f64" => {
                Read::Changed(scalar())
            }
            _ => Read::Right,
        },
        TypeAnn::Generic { args, .. } | TypeAnn::Tuple { elements: args } => {
            let parts = args.iter().map(of).reduce(Read::with);
            parts.unwrap_or(Read::Right).held(|_| whole())
        }
        TypeAnn::Array { element, .. } | TypeAnn::Slice { element, .. } => {
            of(element).held(|_| whole())
        }
        TypeAnn::Ref { target, .. } => of(target),
        _ => Read::Unseen,
    }
}

/// Does the type `ty` name the type parameter `name`?
pub(super) fn mentions(ty: &TypeAnn, name: &str) -> bool {
    let generic = [name.to_string()];
    matches!(typed(&Facts::default(), ty, &generic), Read::Generic(..))
}
