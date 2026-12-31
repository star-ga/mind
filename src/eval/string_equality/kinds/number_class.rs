// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The class of a number is the class of its place: float, integer or `bool`.
//!
//! A float in the place of an integer or of a `bool` lost its fraction without a word: E2001. The
//! other ways give the right value: an integer becomes the float, and `true` 1.0; a number in the
//! place of a `bool` is `n != 0` (`int_types::truths`). They are a warning in this release and
//! refused from 0.11 on. An integer that the float does not hold is refused now.

use super::super::RefusedKind;
use super::super::borders::refused;
use super::super::facts::{Class, Decls, Env, Fact, fact_class};
use super::super::kinds::{Aside, By, Num};
use super::super::truths::{is_count, is_low_bit};
use crate::ast::{Literal, Node, Span};

const LOST: &str = "an integer, and this is a float";
const TRUTH: &str = "a `bool`, and this is a float";
pub(super) const WHOLE: &str = "a float, and this is a whole number";
const CUT: &str = "a float, and it does not hold this integer";

/// The way out of a refusal of this file that says `what`.
pub(super) fn help(what: &str) -> Option<&'static str> {
    Some(match what {
        LOST => "write the cast: `x as i64` drops the part behind the point",
        TRUTH => "write the comparison: `x != 0.0`",
        WHOLE => {
            "a name without a type holds the whole number of a calculation with a list of floats: \
             write `let k: f64 = ..` for the float, or `k as f64` for the whole number"
        }
        CUT => "keep the number in an `i64`, or write the nearest float with `n as f64`",
        _ => return None,
    })
}

/// Is `help` one of this file? A check that knows the same fault reports it with its own words.
pub(crate) fn is_way(way: &str) -> bool {
    [LOST, TRUTH, WHOLE, CUT, WARNED]
        .iter()
        .any(|what| help(what) == Some(way))
        || way == WARNED
}

/// How the warning about a number in the place of a `bool` starts.
pub(crate) const TRUTH_WANTED: &str = "a `bool` is wanted here";

pub(crate) const WARNED: &str = "write the change of the type: `n as f64` for a float, and \
                                 `n != 0` for a `bool`";

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in super::super) enum Of {
    Float,
    Integer,
    Truth,
}

impl Of {
    /// The class of a number that is known: declared, calculated or written.
    pub(in super::super) fn fact(fact: &Fact) -> Option<Of> {
        if !fact.is_number() || !matches!(fact.by(), By::Itself | By::Kept | By::Learned) {
            return None;
        }
        match fact.num() {
            Num::Float | Num::Is("f32" | "f64") => Some(Of::Float),
            Num::Is("bool") => Some(Of::Truth),
            Num::Literal(..)
            | Num::Is(
                "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64" | "isize" | "usize",
            ) => Some(Of::Integer),
            _ => None,
        }
    }
}

/// A whole number as it is written: a float place reads it as that float.
fn is_written(node: &Node) -> bool {
    match node {
        Node::Lit(Literal::Int(_), _) => true,
        Node::Neg { operand: inner, .. } | Node::Paren(inner, _) => is_written(inner),
        _ => false,
    }
}

/// Does an `f64` hold `number`?
fn is_float_number(number: i64) -> bool {
    let float = number as f64;
    float < i64::MAX as f64 && float as i64 == number
}

impl Decls {
    /// Judge the class of `value`, a number with `fact`, where `declared` is declared.
    pub(in super::super) fn one_class(
        &self,
        declared: &Fact,
        fact: &Fact,
        value: &Node,
        env: &Env,
    ) {
        if let (Fact::Elems(of, Aside(false)), Some(parts)) = (declared, listed(value)) {
            return self.float_parts(of, parts, env);
        }
        if Of::fact(declared) == Some(Of::Float) {
            self.note_float_place(value);
        }
        let Some((place, class)) = Of::fact(declared).zip(Of::fact(fact)) else {
            return;
        };
        let refuse = |what: &str| self.misplace(Some((what.to_string(), false)), value.span());
        let warn = |what: &str| self.warn_class(what, value.span());
        match (place, class) {
            (Of::Integer, Of::Float) => refuse(LOST),
            (Of::Truth, Of::Float) => refuse(TRUTH),
            (Of::Float, Of::Integer) => match self.constant(value, env) {
                _ if is_written(value) || self.holds_whole_name(value, env) => {}
                Some(number) if !is_float_number(number) => refuse(CUT),
                _ => warn("a float is wanted here, and this is an integer"),
            },
            (Of::Float, Of::Truth) => warn("a float is wanted here, and this is a `bool`"),
            (Of::Truth, Of::Integer) if is_count(fact) && !is_low_bit(value) => {
                warn(&format!(
                    "{TRUTH_WANTED}, and this is a number, read as `n != 0`"
                ));
            }
            _ => {}
        }
    }

    /// The type of a name with a float type that holds the integer `value` as it is
    /// (`int_types::float_words`); `None` for a value that is no such number.
    pub(in super::super) fn word_fact(&self, value: &Node, env: &Env) -> Option<Fact> {
        let fact = self.value_fact(value, env);
        match (Of::fact(&fact)?, fact.num()) {
            (Of::Integer, Num::Is(name)) => Some(Fact::number(Num::Is(name))),
            (Of::Truth, _) => Some(Fact::number(Num::Is("i64"))),
            _ => None,
        }
    }

    /// The warning that says `what` about the number at `span`.
    pub(in super::super) fn warn_class(&self, what: &str, span: Span) {
        let text = format!("{what}: this change is refused from 0.11 on");
        self.report(refused(RefusedKind::Said(WARNED), span, text));
    }

    /// The parts of a literal of the type `[T; N]` with floats: an integer there is written as the
    /// float of its place (`int_types::places`).
    fn float_parts(&self, of: &Fact, parts: &[Node], env: &Env) {
        if Of::fact(of) != Some(Of::Float) {
            return;
        }
        for part in parts.iter().filter(|part| !is_written(part)) {
            let fact = self.value_fact(part, env);
            let whole = matches!(Of::fact(&fact), Some(Of::Integer | Of::Truth));
            if whole && fact_class(&fact) == Class::NotStr {
                self.warn_class(
                    "a float is wanted here, and this is an integer",
                    part.span(),
                );
            }
        }
    }
}

/// The elements of a list literal.
fn listed(node: &Node) -> Option<&[Node]> {
    match node {
        Node::Paren(inner, _) => listed(inner),
        Node::ArrayLit { elements, .. } => Some(elements),
        _ => None,
    }
}
