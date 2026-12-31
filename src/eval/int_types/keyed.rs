// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The type of a set or a map literal, for a name that is bound to it with no written type.
//!
//! `let s = { 5, 6 };` gave `s` no type: a loop over it read the record as an array and ended
//! with a memory fault, and `s.len()` had no method. The keys and the values tell the type when
//! each one is a whole number or a text. Where they do not, the name stays without a type.

mod methods;
pub(super) use methods::TO_FLOAT;
pub(crate) use methods::unwritten;

use super::Typer;
use super::ty::{Int, Ty, above_i64, generic, int_of};
use crate::ast::{Literal, Node, TypeAnn};
use crate::eval::declared_width::{NarrowScalar, apply_narrow_kind, narrow_scalar_kind};
use crate::eval::string_equality::text_key;
use crate::opt::fold::const_int;

/// Is `node` a literal of a set or of a map?
pub(super) fn is_literal(node: &Node) -> bool {
    matches!(node, Node::SetLit { .. } | Node::MapLit { .. })
}

/// The type of a key or a value, and the number that is written for it.
type Word = (TypeAnn, Option<i64>);

/// The type that holds all `words`: the one that each has, or the integer type that holds the
/// types of all. A written number has the type of the others where that holds it.
fn one(words: Vec<Option<Word>>) -> Option<TypeAnn> {
    let words: Vec<Word> = words.into_iter().collect::<Option<_>>()?;
    let (numbers, typed): (Vec<_>, Vec<_>) = words.iter().partition(|(_, n)| n.is_some());
    let mut types = typed.into_iter().map(|(ty, _)| Some(ty.clone()));
    let held = types.next().unwrap_or(Some(TypeAnn::ScalarI64));
    let held = types.fold(held, |a, b| both(&a?, &b?))?;
    let fits = |n: i64| match narrow_scalar_kind(&held) {
        Some(kind) => apply_narrow_kind(n, kind) == n,
        None => int_of(&held) != Some(Int::U64) || n >= 0,
    };
    let all = numbers.iter().all(|(_, n)| n.is_some_and(fits));
    let wide = || both(&held, &TypeAnn::ScalarI64);
    if all { Some(held) } else { wide() }
}

/// The type that holds each value of `a` and of `b`. No type holds a `u64` and a signed one.
fn both(a: &TypeAnn, b: &TypeAnn) -> Option<TypeAnn> {
    if a == b {
        return Some(a.clone());
    }
    let signed = |of: Int| match of {
        Int::U64 => false,
        Int::Wide => true,
        Int::Narrow(kind) | Int::Half(kind) => matches!(kind, NarrowScalar::Signed(_)),
    };
    let (x, y) = (int_of(a)?, int_of(b)?);
    let ((small, _), (large, ty)) = match x.bits() < y.bits() {
        true => ((x, a), (y, b)),
        false => ((y, b), (x, a)),
    };
    match (signed(large), signed(small)) {
        (large, small) if large == small => Some(ty.clone()),
        (true, false) if large.bits() > small.bits() => Some(ty.clone()),
        _ => (large.bits() < 64).then_some(TypeAnn::ScalarI64),
    }
}

impl Typer<'_> {
    /// The type of the literal `node`, `set<K>` or `map<K, V>`. Nobody can tell what goes into `{}`:
    /// a name for it takes no value before its type is written, as in release 0.10.8.
    pub(super) fn keyed(&mut self, node: &mut Node) -> Ty {
        let (name, parts) = match node {
            Node::MapLit { entries, .. } if entries.is_empty() => return Ty::No,
            Node::SetLit { elements, .. } => {
                let keys = elements.iter_mut().map(|e| self.word(e)).collect();
                ("set", vec![one(keys)])
            }
            Node::MapLit { entries, .. } => {
                let pairs = entries.iter_mut();
                let pairs = pairs.map(|(key, value)| (self.word(key), self.word(value)));
                let (keys, values) = pairs.unzip();
                ("map", vec![one(keys), one(values)])
            }
            _ => return Ty::No,
        };
        let parts: Option<Vec<_>> = parts.into_iter().collect();
        parts.map_or(Ty::No, |parts| generic(name, parts))
    }

    /// Type `node`: a whole number, a text, or another value.
    fn word(&mut self, node: &mut Node) -> Option<Word> {
        let ty = self.expr(node);
        let std = |name: &str| name == "string" || self.decls.is_std(name, "std.string.String");
        // A string key arrives marked by the string analysis, which runs before this pass.
        let marked = text_key(node).is_some();
        if marked || matches!(node, Node::Lit(Literal::Str(_), _)) || ty.name().is_some_and(std) {
            return Some((TypeAnn::Named("string".to_string()), None));
        }
        if ty == Ty::Lit && above_i64(node) {
            return Some((TypeAnn::Named("u64".to_string()), None));
        }
        let number = const_int(node).filter(|_| ty == Ty::Lit);
        let ty = ty.or_i64();
        ty.int().map(|_| (ty.ann(), number))
    }
}
