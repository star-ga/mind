// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a read as an `i64` does to a value, and to a value of a written type.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::super::Facts;
use crate::ast::TypeAnn;
use crate::doc::render_type;

/// What a read as an `i64` does to a value.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Read {
    /// It gives the value: an `i64`, a `bool`, a text, an enum, a record.
    Right,
    /// No line shows the type.
    Unseen,
    /// The type is made of this type parameter of the function: the argument of the call decides.
    Generic(String, Option<String>),
    /// The type is another one. The text is the type of the whole value, where it is seen.
    Changed(Option<String>),
}

impl Read {
    fn rank(&self) -> usize {
        match self {
            Read::Right => 0,
            Read::Unseen => 1,
            Read::Generic(..) => 2,
            Read::Changed(_) => 3,
        }
    }

    /// The read of a value that is one of these two, or is made of both.
    pub(super) fn join(self, other: Read) -> Read {
        match (self, other) {
            (Read::Generic(a, _), Read::Generic(b, _)) if a != b => Read::Unseen,
            (a, b) if b.rank() > a.rank() => b,
            (a, _) => a,
        }
    }

    /// The read of one of several things that have one name: it is known where all agree.
    pub(super) fn agree(all: impl Iterator<Item = Read>) -> Read {
        let both = |a: Read, b: Read| {
            if a.rank() == b.rank() {
                a
            } else {
                Read::Unseen
            }
        };
        all.reduce(both).unwrap_or(Read::Unseen)
    }

    /// The read of a part whose place in the value is not seen.
    pub(super) fn part(self) -> Read {
        match self {
            Read::Right => Read::Right,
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
    let of = |ty: &TypeAnn| typed(facts, ty, generic);
    match facts.resolve(ty) {
        TypeAnn::ScalarI64 | TypeAnn::ScalarBool => Read::Right,
        TypeAnn::ScalarI32 | TypeAnn::ScalarU32 | TypeAnn::ScalarF32 | TypeAnn::ScalarF64 => {
            Read::Changed(whole())
        }
        TypeAnn::Named(name) if generic.contains(name) => Read::Generic(name.clone(), whole()),
        TypeAnn::Named(name) => match name.as_str() {
            "i8" | "i16" | "i32" | "u8" | "u16" | "u32" | "u64" | "usize" | "f32" | "f64" => {
                Read::Changed(whole())
            }
            _ => Read::Right,
        },
        TypeAnn::Generic { args, .. } | TypeAnn::Tuple { elements: args } => {
            let parts = args.iter().map(of).reduce(Read::join);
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
