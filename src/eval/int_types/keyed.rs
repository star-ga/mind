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

use super::Typer;
use super::ty::{Ty, above_i64, generic};
use crate::ast::{Literal, Node, TypeAnn};
use crate::eval::string_equality::text_key;

/// Is `node` a literal of a set or of a map?
pub(super) fn is_literal(node: &Node) -> bool {
    matches!(node, Node::SetLit { .. } | Node::MapLit { .. })
}

/// The type of all `words`, when each one has it.
fn one(words: Vec<Option<TypeAnn>>) -> Option<TypeAnn> {
    let mut words = words.into_iter();
    let first = words.next()??;
    words
        .all(|word| word.as_ref() == Some(&first))
        .then_some(first)
}

impl Typer<'_> {
    /// The type of the literal `node`, `set<K>` or `map<K, V>`.
    pub(super) fn keyed(&mut self, node: &mut Node) -> Ty {
        let (name, parts) = match node {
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
    fn word(&mut self, node: &mut Node) -> Option<TypeAnn> {
        let ty = self.expr(node);
        let std = |name: &str| name == "string" || self.decls.is_std(name, "std.string.String");
        // A string key arrives marked by the string analysis, which runs before this pass.
        let marked = text_key(node).is_some();
        if marked || matches!(node, Node::Lit(Literal::Str(_), _)) || ty.name().is_some_and(std) {
            return Some(TypeAnn::Named("string".to_string()));
        }
        if ty == Ty::Lit && above_i64(node) {
            return Some(TypeAnn::Named("u64".to_string()));
        }
        let ty = ty.or_i64();
        ty.int().map(|_| ty.ann())
    }
}
