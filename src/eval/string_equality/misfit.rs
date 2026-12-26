// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which value does not fit the type of its place (see [`super::borders`]).

use super::borders::{is_struct, named, plain};
use super::facts::{Class, Fact, fact_class};
use super::kinds::Num;
use super::parts::text;
use super::refusals::is_exact;
use super::truths::{self, other_enum};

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
    let Some(count) = plain(to) else {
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

/// The first part of a value with `fact` that does not fit where `declared` is declared: an enum
/// or a record where a number is, and a number or another enum where an enum is.
pub(super) fn misfit(
    declared: &Fact,
    fact: &Fact,
    constant: Option<i64>,
) -> Option<(String, bool)> {
    let names = |of: &Fact, fact: &Fact| format!("{}, and this is {}", text(of), text(fact));
    let part = |of: &Fact, fact: &Fact| {
        let other = truths::is_bool(of) && truths::is_count(fact);
        misfit(of, fact, None).or_else(|| other.then(|| (names(of, fact), false)))
    };
    let place = |of: &Fact, fact: &Fact| {
        let other = truths::is_other_part(of, fact);
        part(of, fact).or_else(|| other.then(|| (names(of, fact), false)))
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
        // Another enum has other variants, whatever its numbers are.
        (declared, fact) if other_enum(declared, fact) => Some((
            format!(
                "a value of {}, and this is one of {}",
                named(declared)?,
                named(fact)?
            ),
            false,
        )),
        // The result of a function declared `-> ()` is read as what it gives, as before.
        (Fact::NotStr(_), Fact::Tuple(parts, _)) if parts.is_empty() => None,
        (_, fact) if fact.is_elsewhere() => None,
        (to, _) if to.is_number() && plain(fact).is_some_and(|count| count - 1 <= most) => None,
        (Fact::NotStr(_), fact) if declared.num().is_wide() && is_struct(fact) => None,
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
        (Fact::Enum(a, _), Fact::Enum(b, _)) if a == b => None,
        (Fact::Enum(..), _) => {
            let found = match (takes(declared, fact, constant), fact) {
                (Ok(true), _) => return None,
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
        (Fact::Tuple(d, _), Fact::Tuple(f, _)) => d.iter().zip(f).find_map(|(d, f)| place(d, f)),
        _ => None,
    }
}
