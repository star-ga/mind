// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The layout class of a value (see [`super`]), the one rule for a value of another kind at a
//! place: a value of the class of the place may be read rightly there, so it gets at most a
//! warning. Only two classes are surely two layouts. Parts of tuples and of `Some`, `Ok` and
//! `Err` are compared by the same rule, part by part.

use crate::ast::{Node, TypeAnn};

use super::super::facts::{CLOSURE_RECORD, Decls, Env, Fact};
use super::super::kinds::Num;

/// What a value of a kind is in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    /// A whole number, a `bool`, an address or a handle of no written type.
    Word,
    Float,
    Text,
    /// A tuple of one part. It has no record: only a value of this class is judged with it part by
    /// part, and every other known class is apart from it.
    One,
    /// A tuple of more parts, or a record.
    Product,
    /// An `Option`, a `Result`, or an enum with a payload in any variant.
    Tagged,
    /// An enum without any payload: its value is its number.
    Plain,
    /// A list.
    List,
    /// A map, or `{}`. A written set type has the fact of a list.
    Map,
}

/// The class of `fact`; `None` when it is not known.
fn class(fact: &Fact) -> Option<Layout> {
    Some(match fact {
        Fact::NotStr(_) => match fact.num() {
            Num::Open | Num::NoValue(_) => return None,
            Num::Float | Num::Is("f32" | "f64") => Layout::Float,
            _ => Layout::Word,
        },
        Fact::Pointer(_) => Layout::Word,
        Fact::Tuple(parts, _) if parts.is_empty() => Layout::Word,
        Fact::Record(name) if name.starts_with(CLOSURE_RECORD) => Layout::Word,
        Fact::Str(_) => Layout::Text,
        Fact::Tuple(parts, _) if parts.len() == 1 => Layout::One,
        Fact::Tuple(..) | Fact::Record(_) => Layout::Product,
        Fact::Sum(..) | Fact::Boxed(_) => Layout::Tagged,
        Fact::Enum(..) => Layout::Plain,
        Fact::Elems(_, _) | Fact::Vec(_) => Layout::List,
        Fact::Map(..) => Layout::Map,
        Fact::Unknown | Fact::Any | Fact::MaybeStr | Fact::Mixed(_) | Fact::Enums | Fact::Never => {
            return None;
        }
    })
}

/// Are `want` and `found` surely of two layouts? A class that is not known is none, and a whole
/// number stands for a value of a plain enum.
pub(super) fn surely_apart(want: &Fact, found: &Fact) -> bool {
    use Layout::{Plain, Word};
    class(want)
        .zip(class(found))
        .is_some_and(|(a, b)| a != b && !matches!((a, b), (Word, Plain) | (Plain, Word)))
}

/// Is one of `want` and `found` surely a tuple or a record, and the other one surely an `Option`,
/// a `Result` or an enum with a payload? The type check does not name a tuple of one at an enum.
pub(super) fn product_and_tagged(want: &Fact, found: &Fact) -> bool {
    use Layout::{One, Product, Tagged};
    matches!(
        class(want).zip(class(found)),
        Some((Product | One, Tagged) | (Tagged, Product | One))
    )
}

/// [`surely_apart`] for the values or for a part of them.
fn apart_in_parts(want: &Fact, found: &Fact) -> bool {
    // `{}` may be an empty set, which a list type holds too.
    if matches!((want, found), (Fact::Elems(_, _), Fact::Map(of, _)) if **of == Fact::Unknown) {
        return false;
    }
    surely_apart(want, found)
        || match (want, found) {
            (Fact::Tuple(a, _), Fact::Tuple(b, _)) => {
                a.iter().zip(b).any(|(a, b)| apart_in_parts(a, b))
            }
            (Fact::Sum(a, e, _), Fact::Sum(b, f, _)) => {
                apart_in_parts(a, b) || apart_in_parts(e, f)
            }
            _ => false,
        }
}

impl Decls {
    /// Is what the chain of fields `path` reads of `value`, a literal of the record `b` read as
    /// one of the record `a`, of the layout class of the declared field?
    pub(super) fn reads_one_layout(
        &self,
        (a, b): (&str, &str),
        path: &[&str],
        value: &Node,
        env: &Env,
    ) -> bool {
        let fields = match value {
            Node::Paren(inner, _) => return self.reads_one_layout((a, b), path, inner, env),
            Node::StructLit { fields, .. } => fields,
            _ => return false,
        };
        let (Some(x), Some(y), Some((field, rest))) =
            (self.layout(a), self.layout(b), path.split_first())
        else {
            return false;
        };
        let at = x.iter().position(|(name, _)| name == field);
        let both = at.and_then(|at| Some((&x[at], &y[self.read_for(&x, &y, at)?])));
        let Some(((_, t), (name, u))) = both else {
            return false;
        };
        let Some(part) = fields.iter().find(|part| &part.name == name) else {
            return false;
        };
        if let (TypeAnn::Named(t), TypeAnn::Named(u), [_, ..]) = (t, u, rest) {
            if self.layout(t).is_some() && self.layout(u).is_some() {
                return self.reads_one_layout((t, u), rest, &part.value, env);
            }
        }
        let mut want = self.typed_fact(t);
        let mut found = self.value_fact(&part.value, env);
        // A read of one part of a tuple asks for that part only.
        for step in rest {
            let (Fact::Tuple(a, _), Fact::Tuple(b, _)) = (&want, &found) else {
                break;
            };
            let at = step.parse::<usize>().ok();
            let Some((a, b)) = at.and_then(|at| a.get(at).zip(b.get(at))) else {
                return false;
            };
            (want, found) = (a.clone(), b.clone());
        }
        !apart_in_parts(&want, &found)
    }
}
