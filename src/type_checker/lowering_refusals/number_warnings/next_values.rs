// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The warning for a calculation with another value in release 0.11, where the result of `&`, `|` or
//! `^` of small integers and a read of a collection of std have a type of their own.
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use crate::ast::{Module, Span};
use crate::diagnostics::VALUE_CHANGE_CODE;
use crate::eval::int_types::{NextValue, next_values};
use crate::type_checker::lowering_refusals::Refusal;

/// A longer calculation is written with a name in the place of its operand.
const LONGEST: usize = 100;

/// The text from `from` to `to` on one line.
fn text(src: &str, from: usize, to: usize) -> String {
    let words = src.get(from..to).unwrap_or_default().split_whitespace();
    words.collect::<Vec<_>>().join(" ")
}

/// `written` without the parentheses around all of it.
fn bare(written: &str) -> &str {
    let inner = written
        .strip_prefix('(')
        .and_then(|of| of.strip_suffix(')'));
    let mut depth = 0i32;
    let closed = |c: char| {
        depth += i32::from(c == '(') - i32::from(c == ')');
        depth >= 0
    };
    match inner {
        Some(inner) if inner.chars().all(closed) => inner.trim(),
        _ => written,
    }
}

/// The calculation with `operand` in the place of the one that has another type.
fn with(place: &NextValue, src: &str, operand: &str) -> String {
    let (whole, at) = (place.span, place.operand);
    let written = src.get(at.start()..at.end()).unwrap_or_default();
    // The place of a name ends behind the blank that follows it.
    let end = at.start() + written.trim_end().len();
    let [before, after] = [(whole.start(), at.start()), (end, whole.end())];
    let part = |(from, to): (usize, usize)| src.get(from..to).unwrap_or_default();
    let all = [part(before), operand, part(after)].concat();
    all.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn message(place: &NextValue, src: &str) -> String {
    let (at, ty) = (place.operand, &place.ty);
    let written = text(src, at.start(), at.end());
    let long = with(place, src, &written).len() > LONGEST;
    let operand = if long { "x" } else { &written };
    let name = bare(operand);
    let one = |c: char| c.is_alphanumeric() || "_.".contains(c);
    let simple = name.chars().all(one) || name.ends_with([')', ']']) && name == operand;
    let cast = match simple || name != operand {
        true => format!("({operand} as i64)"),
        false => format!("(({operand}) as i64)"),
    };
    let value = match (place.wide, simple) {
        (false, _) => name.to_string(),
        (true, true) => format!("{name} as {ty}"),
        (true, false) => format!("({name}) as {ty}"),
    };
    let mut form = format!("`{}`", with(place, src, &cast));
    if place.small {
        form += ", with a cast of the result to the type of its place,";
    }
    if place.typed {
        let typed = with(place, src, "d");
        form += &format!(" or `let d: {ty} = {value}; {typed}`");
    }
    if let Some((variable, first)) = &place.variable {
        let first = text(src, first.start(), first.end());
        let first = if first.len() > LONGEST { ".." } else { &first };
        let typed = format!("`let mut {variable}: i64 = {first};`");
        form = match place.own {
            true => typed,
            false => format!("`{}` and {typed}", with(place, src, &cast)),
        };
    }
    format!(
        "from release 0.11 on `{name}` has the type `{ty}` of its parts, and this calculation can \
         give another value; for one value in both releases write {form}"
    )
}

/// The reports of `module`. A calculation in which `told` names a value has its text already: the cast at
/// the payload that gives the type is one for each calculation with it.
pub(super) fn all(module: &Module, src: &str, told: &[Refusal]) -> Vec<Refusal> {
    let places = next_values(module, src).into_iter();
    let is_told = |of: &NextValue| {
        let inside = |at: Span| of.span.start() <= at.start() && at.end() <= of.span.end();
        told.iter()
            .any(|one| one.code == VALUE_CHANGE_CODE && inside(one.span))
    };
    places
        .filter(|place| !is_told(place))
        .map(|place| Refusal {
            code: VALUE_CHANGE_CODE,
            message: message(&place, src),
            help: "the cast keeps the whole number, and the name with a type cuts it to that type",
            span: place.span,
        })
        .collect()
}
