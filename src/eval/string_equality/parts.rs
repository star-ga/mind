// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `==` and `!=` on a tuple, an `Option` and a `Result`.
//!
//! Each of these values is an address, so an integer comparison of two of them told equal values
//! as different. They compare by parts: from index 0 up to the first two that differ, the variant
//! before the payload. The comparison becomes the call of a function that the pass writes for the
//! type ([`super::written`]), so each side is evaluated once, left first, and the interpreter and
//! every lowering run the same source. A part that has no `==` is refused by name.

use super::borders::named;
use super::elements::holds_record;
use super::elements::open_lists::is_new;
use super::facts::{Bound, Class, Decls, Env, Fact, fact_class};
use super::kinds::{By, Family, Num};
use super::slots::{holds, stores_nothing};
use super::written_numbers::gives_number;
use super::{Refused, RefusedKind};
use crate::ast::{Literal, Node};

pub(super) mod built;

/// The type of two values that compare by parts, or of one part of them.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Shape {
    Number(&'static str),
    Str,
    Enum(String),
    Tuple(Vec<Shape>),
    Option(Box<Shape>),
    Result(Box<Shape>, Box<Shape>),
}

/// Why two values have no comparison by parts; of two reasons the first one here is reported.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Why {
    /// A part of this type has no `==`.
    NoEquality(String),
    Unknown,
    Differ(String, String),
    /// No operand gives the type of a payload.
    OpenPayload,
    /// The language has it and no backend builds it yet.
    Later(&'static str),
    /// A place of this type gets a value of another one (see [`unfit`]).
    Unfit(String),
    /// Two results without a value.
    NoValue,
}

impl Why {
    /// The refusal of the operator `symbol`, and what its message names.
    pub(super) fn refusal(self, symbol: &'static str) -> (RefusedKind, String) {
        match self {
            Why::NoEquality(name) => (RefusedKind::Operator(symbol, false), name),
            Why::Unknown => (RefusedKind::OperatorUnknown(symbol), String::new()),
            Why::Differ(a, b) => (RefusedKind::Parts(symbol), format!("{a} and {b}")),
            Why::OpenPayload => (RefusedKind::OpenPayload(symbol), String::new()),
            Why::Later(name) => (RefusedKind::Operator(symbol, true), name.to_string()),
            Why::NoValue => (RefusedKind::NoValue(symbol), String::new()),
            Why::Unfit(name) => {
                let name = format!("{name}: a place of this type gets a value of another one");
                (RefusedKind::Operator(symbol, false), name)
            }
        }
    }
}

impl Decls {
    /// The type by whose parts `left == right` compares; `None` when neither side is a tuple, an
    /// `Option`, a `Result` or one unit, and for two tuples of one element without parts.
    pub(super) fn compared(
        &self,
        left: &Node,
        right: &Node,
        env: &Env,
    ) -> Option<Result<Shape, Why>> {
        let [a, b] = [left, right].map(|node| self.value_fact(node, env));
        // Two variants compare by place and two numbers by value: one body serves both.
        let serves = |f: &Fact| matches!(f, Fact::Enum(..)) && gives_number(env);
        let two = |f: &Fact| f.by() == By::Parameter && !serves(f);
        if [&a, &b].into_iter().all(two) {
            return Some(Err(Why::NoEquality("two types".to_string())));
        }
        let block = |f: &Fact| f.num() == Num::NoValue(false) && f.by() == By::Block;
        let written = |f: &Fact| matches!(f, Fact::Tuple(parts, _) if parts.is_empty());
        if [&a, &b].into_iter().all(|f| block(f) || written(f)) {
            return None;
        }
        let nothing = |f: &Fact| matches!(f.num(), Num::NoValue(_)) || f.by() == By::Partial;
        let open = |f: &Fact| nothing(f) || f.by() == By::Learned;
        if [&a, &b].into_iter().any(nothing) && [&a, &b].into_iter().all(open) {
            return Some(Err(Why::NoValue));
        }
        // Two units are equal, and the build gives the result of a function as one.
        let unit = |f: &Fact| is_unit(f) && f.num() != Num::NoValue(true) && f.by() < By::Parameter;
        let unknown = |f: &Fact| fact_class(f) == Class::Unknown;
        if [&a, &b].into_iter().all(|f| unit(f) || unknown(f)) {
            return None;
        }
        if are_elements(&a, &b) {
            return None;
        }
        let whole = [&a, &b]
            .into_iter()
            .find(|fact| is_compound(fact) || is_unit(fact))?;
        let is = |fact: &Fact, name: &str| holds(fact, &|f| is_compound(f) && text(f) == name);
        let mut unfit = self.contradicted.unfit.iter();
        let shape = meet(&a, &b).and_then(|shape| match self.unbuilt(&shape) {
            Some(name) => Err(Why::Later(name)),
            None => match unfit.find(|name| is(&a, name) || is(&b, name)) {
                // The mark does not reach two operands that are built (see `built`).
                Some(name) if !self.both_built(left, right, &shape) => {
                    Err(Why::Unfit(name.clone()))
                }
                _ => Ok(shape),
            },
        });
        // One name on both sides is one value: the comparison of its address is right.
        if shape == Err(Why::Unknown) && same_name(left, right) {
            return None;
        }
        Some(shape.map_err(|why| match why {
            Why::NoEquality(name)
                if ![&a, &b].into_iter().any(|f| without_equality(f).is_some()) =>
            {
                Why::NoEquality(format!("{} that holds {name}", text(whole)))
            }
            why => why,
        }))
    }

    /// Note the type of a place that `declared` says and that gets a value of another shape.
    pub(super) fn note_shape(&self, declared: &Fact, value: &Fact) {
        if let Some(name) = unfit(declared, value) {
            self.unfit.borrow_mut().insert(name);
        }
    }

    /// How `left == right` is rewritten: to the comparison of two values of a type by parts, or of two
    /// strings (`Some(None)`). The border refused each other comparison by parts.
    pub(super) fn rewritten(
        &self,
        left: &Node,
        right: &Node,
        env: &Env,
    ) -> Result<Option<Option<Shape>>, RefusedKind> {
        if let Some(Ok(shape)) = self.compared(left, right, env) {
            return Ok(Some(Some(shape)));
        }
        let strings = super::decide(self.classify(left, env), self.classify(right, env))?;
        Ok(strings.then_some(None))
    }

    /// The first part of `shape` that a value cannot have in the build yet.
    fn unbuilt(&self, shape: &Shape) -> Option<&'static str> {
        match shape {
            // deferred: a slot of a tuple and a payload hold no float in the MLIR build, so the
            // value itself does not build; upgrade path: drop the row here when it does.
            Shape::Number("f32" | "f64") => Some("a tuple or a payload with a float"),
            Shape::Number(_) | Shape::Str | Shape::Enum(_) => None,
            Shape::Tuple(parts) => parts.iter().find_map(|part| self.unbuilt(part)),
            // The function names the built-in variants.
            Shape::Option(_) if self.local_enum("Option") => Some("an `Option` beside an own one"),
            Shape::Result(..) if self.local_enum("Result") => Some("a `Result` beside an own one"),
            Shape::Option(part) => self.unbuilt(part),
            Shape::Result(ok, err) => self.unbuilt(ok).or_else(|| self.unbuilt(err)),
        }
    }

    /// The first comparison by parts in the value of a constant. A module that imports the constant
    /// reads its source, which this pass did not rewrite.
    pub(super) fn constant_parts(&self, value: &Node, env: &Env) -> Option<Refused> {
        let mut pending = vec![value];
        while let Some(node) = pending.pop() {
            if let Node::Binary { left, right, .. } = node {
                if super::borders::is_equality(node)
                    && matches!(self.compared(left, right, env), Some(Ok(_)))
                {
                    let later = Why::Later("a tuple, an `Option` or a `Result` in a constant");
                    return super::borders::refused_at(node, later);
                }
            }
            pending.extend(super::children_ref(node));
        }
        None
    }
}

fn same_name(left: &Node, right: &Node) -> bool {
    matches!((left, right), (Node::Lit(Literal::Ident(a), _), Node::Lit(Literal::Ident(b), _)) if a == b)
}

pub(super) fn is_compound(fact: &Fact) -> bool {
    matches!(fact, Fact::Tuple(..) | Fact::Sum(..))
}

/// A tuple, an `Option` or a `Result` on one path, and no value on another one.
fn one_path(fact: &Fact) -> bool {
    is_compound(fact) && matches!(fact.by(), By::Path | By::Partial)
}

pub(super) fn is_unit(fact: &Fact) -> bool {
    matches!(fact, Fact::Tuple(parts, _) if parts.is_empty())
        || matches!(fact.num(), Num::Is("()") | Num::NoValue(_))
}

/// The first tuple, `Option` or `Result` in `declared` that `value` is not. The compiler builds such
/// a store, and a comparison by parts would read the parts of the declared type in it.
fn unfit(declared: &Fact, value: &Fact) -> Option<String> {
    match (declared, value) {
        // A value of an unknown type makes the place unknown (see `contradicts`).
        (_, Fact::Never | Fact::Unknown | Fact::Any | Fact::MaybeStr) => None,
        (_, value) if value.is_elsewhere() => None,
        (_, value) if one_path(value) => is_compound(declared).then(|| text(declared)),
        (Fact::Sum(a, e, family), Fact::Sum(b, f, other)) if family.0.0 == other.0.0 => {
            unfit(a, b).or_else(|| unfit(e, f))
        }
        (Fact::Tuple(a, _), Fact::Tuple(b, _)) if a.len() == b.len() => {
            a.iter().zip(b).find_map(|(a, b)| unfit(a, b))
        }
        (Fact::Elems(a, _), Fact::Elems(b, _))
        | (Fact::Map(a, _), Fact::Map(b, _))
        | (Fact::Vec(a), Fact::Vec(b)) => unfit(a, b),
        _ => is_compound(declared).then(|| text(declared)),
    }
}

/// Why a value with `fact` has no comparison, whatever the other one is.
fn without_equality(fact: &Fact) -> Option<Why> {
    let name = match fact {
        // No row of the language lets an operator read through a reference.
        fact if fact.by() == By::Reference => "a reference",
        fact if fact.by() == By::Parameter || one_path(fact) => "two types",
        fact if is_unit(fact) => "unit",
        Fact::Elems(element, _) if **element == Fact::Never => "a tensor or `bytes`",
        // deferred: the build gives an array literal three forms, one for each place, and a function
        // takes one; upgrade path: compare `[T; N]` by elements when it has one form.
        Fact::Elems(_, _) => return Some(Why::Later("an array")),
        Fact::Pointer(_) => "a function or a pointer",
        Fact::Record(_)
        | Fact::Boxed(_)
        | Fact::Vec(_)
        | Fact::Map(..)
        | Fact::Enums
        | Fact::Mixed(_) => {
            return named(fact).map(Why::NoEquality);
        }
        _ => return None,
    };
    Some(Why::NoEquality(name.to_string()))
}

/// Are both values tuples of one element of one type without parts? Each runs as its element, so
/// the comparison of the two values is the one of the elements.
fn are_elements(a: &Fact, b: &Fact) -> bool {
    let whole = [a, b].into_iter().all(|f| without_equality(f).is_none());
    let (Fact::Tuple(x, _), Fact::Tuple(y, _), true) = (a, b, whole) else {
        return false;
    };
    match (x.as_slice(), y.as_slice()) {
        ([Fact::Str(_)], [Fact::Str(_)]) => true,
        ([x @ Fact::NotStr(_)], [y @ Fact::NotStr(_)]) => !is_unit(x) && !is_unit(y),
        ([Fact::Enum(x, _)], [Fact::Enum(y, _)]) => x == y,
        ([x], [y]) => are_elements(x, y),
        _ => false,
    }
}

/// The one type of two values with the facts `a` and `b`.
fn meet(a: &Fact, b: &Fact) -> Result<Shape, Why> {
    if let Some(why) = [a, b].into_iter().filter_map(without_equality).min() {
        return Err(why);
    }
    let differ = || Err(Why::Differ(text(a), text(b)));
    match (a, b) {
        // The number beside a part that nothing types is its type, as it is beside an operator.
        (Fact::Unknown, number @ Fact::NotStr(_)) | (number @ Fact::NotStr(_), Fact::Unknown) => {
            meet(number, number)
        }
        (Fact::Unknown | Fact::Any | Fact::MaybeStr, _)
        | (_, Fact::Unknown | Fact::Any | Fact::MaybeStr) => Err(Why::Unknown),
        (Fact::Never, Fact::Never) => Err(Why::OpenPayload),
        (Fact::Never, known) | (known, Fact::Never) => meet(known, known),
        (Fact::NotStr(_), Fact::NotStr(_)) => number(a.num(), b.num()),
        (Fact::Str(_), Fact::Str(_)) => Ok(Shape::Str),
        (Fact::Enum(x, _), Fact::Enum(y, _)) if x == y => Ok(Shape::Enum(x.name.clone())),
        (Fact::Tuple(x, _), Fact::Tuple(y, _)) if x.len() == y.len() => {
            let parts: Vec<_> = x.iter().zip(y).map(|(x, y)| meet(x, y)).collect();
            all(parts).map(Shape::Tuple)
        }
        (Fact::Sum(x, e, family), Fact::Sum(y, f, other)) => match (family.0.0, other.0.0) {
            (Family::Open, _) | (_, Family::Open) => Err(Why::Unknown),
            (Family::Option, Family::Option) => {
                meet(x, y).map(|part| Shape::Option(Box::new(part)))
            }
            (Family::Result, Family::Result) => {
                let mut parts = all(vec![meet(x, y), meet(e, f)])?.into_iter();
                match (parts.next(), parts.next()) {
                    (Some(ok), Some(err)) => Ok(Shape::Result(Box::new(ok), Box::new(err))),
                    _ => Err(Why::Unknown),
                }
            }
            _ => differ(),
        },
        _ => differ(),
    }
}

/// Every part, or the reason that is reported first.
fn all(parts: Vec<Result<Shape, Why>>) -> Result<Vec<Shape>, Why> {
    let reasons = parts.iter().filter_map(|part| part.as_ref().err());
    let first = reasons.min().cloned();
    match first {
        Some(why) => Err(why),
        None => parts.into_iter().collect(),
    }
}

fn number(a: Num, b: Num) -> Result<Shape, Why> {
    // `usize` and `isize` are names of the 64-bit integer.
    let one = |name: &'static str| match name {
        "usize" | "isize" => "i64",
        name => name,
    };
    match a.join(b) {
        _ if a == Num::Open || b == Num::Open => Err(Why::Unknown),
        Num::Literal(..) | Num::Address => Ok(Shape::Number("i64")),
        Num::Float => Ok(Shape::Number("f64")),
        Num::Is(name) => Ok(Shape::Number(one(name))),
        _ => match (a, b) {
            (Num::Is(x), Num::Is(y)) if one(x) == one(y) => Ok(Shape::Number(one(x))),
            _ => Err(Why::Differ(text(&Fact::number(a)), text(&Fact::number(b)))),
        },
    }
}

/// How a message names a value with `fact`.
pub(super) fn text(fact: &Fact) -> String {
    match fact {
        Fact::NotStr(_) => match fact.num() {
            Num::Is(name) => format!("`{name}`"),
            Num::Literal(..) => "an integer literal".to_string(),
            Num::Float => "a float literal".to_string(),
            _ => "a number".to_string(),
        },
        Fact::Str(_) => "a string".to_string(),
        Fact::Tuple(parts, _) => format!("a tuple of {}", parts.len()),
        Fact::Sum(_, _, family) => match family.0.0 {
            Family::Option => "an `Option`".to_string(),
            Family::Result => "a `Result`".to_string(),
            Family::Open => "an `Option` or a `Result`".to_string(),
        },
        fact => named(fact).unwrap_or_else(|| "another type".to_string()),
    }
}

/// The fact `later` of a value that goes into the variable `bound`: where the first value gives a payload, or
/// a part of one, no type, a later one of 8, 16 or 32 bits gives its numbers and no type. In 0.10 such a
/// payload has no width (`int_types`, `later_sum`): it is an `i64`, as a literal in a name is.
/// `u = []` stores nothing, so the elements of a list of records stay these records.
pub(super) fn later_value(bound: &Bound, value: &Node, later: Fact) -> Fact {
    match (&bound.fact, bound.site) {
        (first, _) if holds_record(first) && (stores_nothing(first, value) || is_new(value)) => {
            first.clone()
        }
        (first @ Fact::Sum(..), Some((_, false))) => without_width(first, later),
        _ => later,
    }
}

pub(super) fn without_width(first: &Fact, later: Fact) -> Fact {
    let part = |first: &Fact, later: Box<Fact>| Box::new(without_width(first, *later));
    let open = *first == Fact::Never;
    match (first, later) {
        (Fact::Sum(a, e, _), Fact::Sum(b, f, family)) => Fact::Sum(part(a, b), part(e, f), family),
        (_, Fact::Sum(b, f, family)) if open => Fact::Sum(part(first, b), part(first, f), family),
        (Fact::Tuple(firsts, _), Fact::Tuple(parts, by)) if firsts.len() == parts.len() => {
            let parts = firsts.iter().zip(parts);
            Fact::Tuple(parts.map(|(a, b)| without_width(a, b)).collect(), by)
        }
        (_, Fact::Tuple(parts, by)) if open => {
            let parts = parts.into_iter().map(|part| without_width(first, part));
            Fact::Tuple(parts.collect(), by)
        }
        (first, later) => match later.num().small_range() {
            Some((low, high))
                if open || matches!(first.num(), Num::Literal(..) | Num::Is("i64")) =>
            {
                Fact::number(Num::Literal(low, high)).marked(later.by())
            }
            _ => later,
        },
    }
}
