// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which value does not fit the type of its place (see [`super::borders`]).

use super::addresses::held;
use super::borders::{named, plain, refused};
use super::elements::unseen::called;
use super::facts::{Class, Decls, Fact, fact_class};
use super::kinds::{Num, two_kinds};
use super::parts::{is_unit, text};
use super::{RefusedKind, Soon, truths};
use crate::ast::{Literal, Node, Span};

/// The exact numbers of the standard library, by their full names.
const EXACT: [&str; 2] = ["std.bignum.BigInt", "std.rational.Rat"];

/// Is it a `BigInt` or a `Rat`? They take no operator, also not beside a number: they are new,
/// with functions.
pub(super) fn is_exact(fact: &Fact) -> bool {
    matches!(fact, Fact::Record(name) if EXACT.contains(&name.as_str()))
}

/// The name of an enum or a struct as a program writes it: `a.P`, and `P` in its own module.
pub(super) fn shown(name: &str) -> String {
    if is_exact(&Fact::Record(name.to_string())) {
        return name.to_string();
    }
    let name = name.replace("::", ".");
    let mut parts = name.rsplit('.');
    match (parts.next(), parts.next()) {
        (Some(bare), Some(module)) => format!("{module}.{bare}"),
        _ => name,
    }
}

/// Does the enum `to` take a number or a value of an enum with `from`, at a place and in a cast? In
/// 0.10 a plain one does. `Err` holds a constant that is the number of no variant.
pub(super) fn takes(to: &Fact, from: &Fact, constant: Option<i64>) -> Result<bool, i64> {
    // A `bool` runs as 0 or 1: it is taken with a warning, as the number that it is.
    let kind = !two_kinds::is_no_integer(from) || truths::is_bool(from);
    let Some(count) = plain(to).filter(|_| kind) else {
        return Ok(false);
    };
    // A type that is not known is no reason for a refusal.
    if !from.is_number() && fact_class(from) != Class::Unknown {
        return Ok(plain(from).is_some_and(|from| from <= count));
    }
    let literal = match from.num() {
        Num::Literal(low, high) if low == high => Some(low),
        _ => None,
    };
    match constant.or(literal) {
        Some(value) if !(0..count).contains(&value) => Err(value),
        _ => Ok(true),
    }
}

/// The one part that `value` is made of: `x` of `Some(x)` and of `[x]`.
fn part_of(value: &Node) -> Option<&Node> {
    match value {
        Node::Paren(inner, _) => part_of(inner),
        Node::Call { callee, args, .. } if matches!(callee.as_str(), "Some" | "Ok" | "Err") => {
            args.first()
        }
        Node::ArrayLit { elements, .. } if elements.len() == 1 => elements.first(),
        _ => None,
    }
}

/// The part `at` of the tuple `value`; the value itself where the source does not show the part.
fn tuple_part(value: Option<&Node>, at: usize) -> Option<&Node> {
    match value {
        Some(Node::Paren(inner, _)) => tuple_part(Some(inner), at),
        Some(Node::Tuple { elements, .. }) => elements.get(at),
        value => value,
    }
}

/// The variant that `value` writes: `Q` of `B::Q` and of `B::Q(1)`.
fn variant(value: &Node) -> Option<&str> {
    let path = match value {
        Node::Paren(inner, _) => return variant(inner),
        Node::Lit(Literal::Ident(path), _) => path,
        Node::Call { callee, .. } => callee,
        _ => return None,
    };
    path.rsplit_once("::").map(|(_, name)| name)
}

impl Decls {
    /// Is a value with `from` no value of the enum `to`? Two modules can write one enum with two
    /// names, so the last part of the names decides. A value of another enum whose variants have
    /// the names, the numbers and the payloads of those of `to` is right today and stays.
    pub(super) fn other_enum(&self, to: &Fact, from: &Fact, value: Option<&Node>) -> bool {
        let name = |fact: &Fact| match fact {
            Fact::Enum(of, _) => Some(of.name.clone()),
            Fact::Boxed(name) => Some(name.clone()),
            _ => None,
        };
        let Some((to, from)) = name(to).zip(name(from)) else {
            return false;
        };
        if called(&to) == called(&from) {
            return false;
        }
        let payload = |of: &str, name: &str| {
            let found = self.variant_payload(&format!("{of}::{name}"));
            found.map(|payload| payload.types).unwrap_or_default()
        };
        let Some((wanted, given)) = self.numbers_of(&to).zip(self.numbers_of(&from)) else {
            return true;
        };
        let shown = value.and_then(variant);
        let mut given = given
            .iter()
            .filter(|(name, ..)| shown.is_none_or(|shown| shown == name));
        !given.all(|one| wanted.contains(one) && payload(&to, &one.0) == payload(&from, &one.0))
    }

    /// Say of the refusal at `span` that a value of another enum stands there, in `value` or in a
    /// part of it.
    pub(super) fn note_other_enum(&self, facts: (&Fact, &Fact), value: &Node, span: Span) {
        if !self.has_other_enum(facts, Some(value)) {
            return;
        }
        let at = (span.start(), span.end());
        let mut misplaced = self.misplaced.borrow_mut();
        let found = misplaced.get_mut(&at);
        if let Some(found) = found.filter(|found| found.kind == RefusedKind::Place(false)) {
            found.kind = RefusedKind::OtherEnum;
        }
    }

    /// An enum without parts takes no value of another one, also where no line reads the place.
    fn has_other_enum(&self, (declared, fact): (&Fact, &Fact), value: Option<&Node>) -> bool {
        let part = |a: &Fact, b: &Fact| self.has_other_enum((a, b), value.and_then(part_of));
        match (declared, fact) {
            _ if self.other_enum(declared, fact, value) => !matches!(declared, Fact::Enum(..)),
            (Fact::Elems(a, _), Fact::Elems(b, _))
            | (Fact::Map(a, _), Fact::Map(b, _))
            | (Fact::Vec(a), Fact::Vec(b)) => part(a, b),
            (Fact::Sum(a, e, _), Fact::Sum(b, f, _)) => part(a, b) || part(e, f),
            _ => false,
        }
    }

    /// Has the tuple `fact` the parts of the shorter tuple `declared`, and others behind them? Its
    /// place names none of those, so nobody reads them. A float in a tuple has no such place.
    pub(super) fn is_longer_tuple(&self, declared: &Fact, fact: &Fact) -> bool {
        let (Fact::Tuple(want, _), Fact::Tuple(have, _)) = (declared, fact) else {
            return false;
        };
        // A narrower part holds its number: 0.10.8 cut each other one.
        let holds = |want: &Fact, have: &Fact| match (want.num(), have.num()) {
            _ if matches!((want, have), (Fact::Str(_), Fact::Str(_))) => true,
            _ if !(want.is_number() && have.is_number()) => false,
            (Num::Is("f32" | "f64" | "bool"), _) => {
                want.num() == have.num() && truths::is_bool(want)
            }
            (Num::Is("i64"), _) => true,
            (of, Num::Literal(low, high)) => of.holds(low, high),
            (a, b) => a == b,
        };
        let float = |of: &Fact| of.is_number() && of.num().is_float();
        want.len() > 1
            && have.len() > want.len()
            && want.iter().zip(have).all(|(want, have)| holds(want, have))
            && !have.iter().any(float)
            && two_kinds::in_tuple(want, have, &|_, d, f| self.misfit(d, f, None, None)).is_none()
    }

    /// The first part of a value with `fact` that does not fit where `declared` is declared: an enum
    /// or a record where a number is, and a number or another enum where an enum is. `value` is the
    /// value itself, where the source shows it.
    pub(super) fn misfit(
        &self,
        declared: &Fact,
        fact: &Fact,
        constant: Option<i64>,
        value: Option<&Node>,
    ) -> Option<(String, bool)> {
        let inner = value.and_then(part_of);
        let names = |of: &Fact, fact: &Fact| format!("{}, and this is {}", text(of), text(fact));
        let place = |of: &Fact, fact: &Fact, value: Option<&Node>| {
            let other = || self.truth_part(of, fact, value).map(|text| (text, false));
            self.misfit(of, fact, None, value).or_else(other)
        };
        // An element and a payload keep the rule of their number: only a `bool` is judged there.
        let part = |of: &Fact, fact: &Fact| match truths::is_bool(of) {
            true => place(of, fact, inner.or(value)),
            false => self.misfit(of, fact, None, inner),
        };
        let (number, most) = match declared.num().most() {
            1 => match fact {
                Fact::Enum(of, _) => {
                    let name = shown(&of.name);
                    let text = format!("a `bool`, as `e == {name}::A` or a `match` gives");
                    (text, 1)
                }
                _ => ("a `bool`".to_string(), 1),
            },
            i64::MAX => ("a number".to_string(), i64::MAX),
            most => (format!("a number of at most {most}"), most),
        };
        match (declared, fact) {
            // Another enum has other variants, whatever its numbers are. Between two plain ones the
            // number passes in 0.10.
            (declared, fact) if self.other_enum(declared, fact, value) => {
                let by_number =
                    plain(declared).is_some() && takes(declared, fact, None) == Ok(true);
                if let Some(value) = value.filter(|_| by_number) {
                    let text = format!(
                        "a value of {}, and this is one of {}",
                        named(declared)?,
                        named(fact)?
                    );
                    let kind = RefusedKind::Soon(Soon::OtherEnum(""));
                    self.report(refused(kind, value.span(), text));
                    return None;
                }
                Some((
                    format!(
                        "a value of {}, and this is one of {}",
                        named(declared)?,
                        named(fact)?
                    ),
                    false,
                ))
            }
            // The result of a function declared `-> ()` is read as what it gives, as before.
            (Fact::NotStr(_), Fact::Tuple(parts, _)) if parts.is_empty() => None,
            (_, fact) if fact.is_elsewhere() => None,
            (to, _) if to.is_number() && plain(fact).is_some_and(|count| count - 1 <= most) => None,
            (Fact::NotStr(_), fact) if declared.num().is_wide() && fact.runs_wide() => None,
            (
                Fact::NotStr(_),
                Fact::Enum(..)
                | Fact::Record(_)
                | Fact::Boxed(_)
                | Fact::Tuple(..)
                | Fact::Sum(..)
                | Fact::Enums
                | Fact::Mixed,
            ) => {
                let text = format!("{number}, and this is a value of {}", named(fact)?);
                Some((text, matches!(fact, Fact::Enum(..)) && most > 1))
            }
            (Fact::NotStr(_), fact) if !is_unit(declared) => {
                Some((format!("{number}, and this is {}", held(fact)?), false))
            }
            (Fact::Enum(a, _), Fact::Enum(b, _)) if a == b => None,
            (Fact::Enum(..), _) => {
                let found = match (takes(declared, fact, constant), fact) {
                    (Ok(true), _) => {
                        if let Some(value) = value.filter(|_| truths::is_bool(fact)) {
                            let text =
                                format!("a value of {}, and this is a `bool`", named(declared)?);
                            let kind = RefusedKind::Soon(Soon::Number);
                            self.report(refused(kind, value.span(), text));
                        }
                        return None;
                    }
                    (Err(value), _) => format!("{value} is the number of no variant"),
                    (_, Fact::NotStr(_) | Fact::Str(_)) => "this is none".to_string(),
                    _ => format!("this is one of {}", named(fact)?),
                };
                Some((
                    format!("a value of {}, and {found}", named(declared)?),
                    false,
                ))
            }
            (Fact::Elems(d, _), Fact::Elems(f, _)) if **d != Fact::Never => part(d, f),
            (Fact::Map(d, _), Fact::Map(f, _)) | (Fact::Vec(d), Fact::Vec(f)) => part(d, f),
            (Fact::Sum(_, _, d), Fact::Sum(_, _, f)) if d.0.0.is_other(f.0.0) => {
                Some((names(declared, fact), false))
            }
            (Fact::Sum(d, e, _), Fact::Sum(f, g, _)) => part(d, f).or_else(|| part(e, g)),
            (Fact::Tuple(d, _), Fact::Tuple(f, _)) if d.len() != f.len() && f.len() > 1 => {
                let text = format!(
                    "a tuple of {} parts, and this is one of {}",
                    d.len(),
                    f.len()
                );
                Some((text, false))
            }
            (Fact::Tuple(d, _), Fact::Tuple(f, _)) => {
                two_kinds::in_tuple(d, f, &|at, d, f| place(d, f, tuple_part(value, at)))
            }
            _ => None,
        }
    }
}
