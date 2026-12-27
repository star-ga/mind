// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `bool` is a truth value and no number, and a number is no truth value.
//!
//! Both run as an integer, so a `bool` place kept 256, and `b == true` and `b as i64` read another
//! value than `if b`: each place of the type `bool` takes a `bool` (E2001), and so do a prefix `-`
//! and `~` (E2005). A written 0 and 1 are right as truth values, and so is what a predicate of std
//! gives. The other forms have the right value for each input: a number as a condition is the
//! test `n != 0`, and a `bool` or a plain enum as a number is what its cast gives. This release
//! warns there (`value_change`), and release 0.11 refuses them.

use super::borders::{Operator, is_struct, plain, refused};
use super::facts::{Decls, Env, Fact};
use super::kinds::{By, Num};
use super::parts::text;
use super::{Refused, RefusedKind, Soon};
use crate::ast::{Node, Span};
use crate::opt::fold::const_int;

/// The functions of std that answer 1 or 0: `string_eq(a, b)` is a condition.
const PREDICATES: [&str; 17] = [
    "chan_try_send",
    "direntry_is_dir",
    "direntry_is_file",
    "is_dir",
    "is_file",
    "jv_n_is_int",
    "map_contains",
    "map_contains_key",
    "map_has",
    "rx_is_match",
    "set_contains",
    "string_contains",
    "string_ends_with",
    "string_eq",
    "string_starts_with",
    "string_is_empty",
    "vec_is_empty",
];

pub(super) fn is_bool(fact: &Fact) -> bool {
    fact.num() == Num::Is("bool")
}

/// A number type that a program writes: an integer or a float.
fn is_written(num: Num) -> bool {
    matches!(num, Num::Is(name) if !matches!(name, "bool" | "()"))
}

/// Is it a number that is no truth value? One whose type is not known is no reason for a refusal.
pub(super) fn is_count(fact: &Fact) -> bool {
    let num = fact.num();
    fact.is_number()
        && match num {
            Num::Literal(low, high) => low < 0 || high > 1,
            num => num.is_float() || is_written(num),
        }
}

/// The refusal of an index with `fact` that is a float.
pub(super) fn float_index(fact: &Fact, span: Span) -> Option<Refused> {
    let float = fact.num().is_float();
    float.then(|| refused(RefusedKind::IndexKind, span, text(fact)))
}

/// The warning for an index with `fact` that is a `bool`: it reads the element 1 or 0.
pub(super) fn truth_index(fact: &Fact, span: Span) -> Option<Refused> {
    is_bool(fact).then(|| refused(RefusedKind::Soon(Soon::Index), span, text(fact)))
}

impl Decls {
    /// What the call of the function `callee` of std gives, when it answers 1 or 0.
    pub(super) fn answer(&self, callee: &str, env: &Env) -> Option<Fact> {
        let name = callee.rsplit('.').next().unwrap_or(callee);
        let answers = PREDICATES.contains(&name) && self.is_opaque(callee, env);
        answers.then(|| Fact::number(Num::Literal(0, 1)))
    }

    /// Record `value` where `declared` is a `bool` and it is a number, or the other way round.
    pub(super) fn truth_place(&self, declared: &Fact, fact: &Fact, value: &Node) {
        let to_bool = is_bool(declared) && is_count(fact);
        let to_number = is_written(declared.num()) && is_bool(fact) && fact.by() < By::Path;
        if to_bool || to_number {
            let kind = match to_bool {
                true => RefusedKind::Truth,
                false => RefusedKind::Soon(Soon::Number),
            };
            let what = format!("{}, and this is {}", text(declared), text(fact));
            self.report(refused(kind, value.span(), what));
        }
    }

    /// Record the condition or the operand `node` when it is no truth value. A float has a rule of
    /// its own, and so have an `Option` and a `Result`.
    pub(super) fn truth(&self, node: &Node, fact: &Fact) {
        if !fact.num().is_float() && is_count(fact) || is_struct(fact) {
            let what = format!("a `bool`, and this is {}", text(fact));
            let kind = RefusedKind::Soon(Soon::Condition);
            self.report(refused(kind, node.span(), what));
        }
    }

    /// The refusal of the operator `of` that no value of its operands, with `facts`, has: a prefix
    /// `-` or `~` on a `bool`, and `==` or `!=` on two enums or on a record and a number.
    pub(super) fn on_truths(
        &self,
        (symbol, span, _): Operator<'_>,
        facts: &[Option<Fact>; 2],
    ) -> Option<Refused> {
        match (symbol, facts) {
            ("-" | "~", [Some(fact), None]) if is_bool(fact) => {
                Some(refused(RefusedKind::OnTruth(symbol), span, String::new()))
            }
            ("==" | "!=", [Some(a), Some(b)]) => {
                // No address is a number that the source writes; 0 is the null, and a number below
                // it the mark that ends a list.
                let written = |fact: &Fact| matches!(fact.num(), Num::Literal(n, m) if n == m);
                let mark = |fact: &Fact| matches!(fact.num(), Num::Literal(n, _) if n <= 0);
                let null = mark(a) || mark(b);
                let address = is_struct(a) && written(b) || is_struct(b) && written(a);
                let enums = self.other_enum(a, b, None) && self.other_enum(b, a, None);
                let names = || format!("{} and {}", text(a), text(b));
                (enums || address && !null)
                    .then(|| refused(RefusedKind::Compare(symbol), span, names()))
            }
            _ => None,
        }
    }

    /// The warning for the operator `of` on operands with `facts` that no other rule refuses.
    pub(super) fn soon(
        &self,
        (symbol, span, operands): Operator<'_>,
        facts: &[Option<Fact>; 2],
    ) -> Option<Refused> {
        let all = || facts.iter().flatten();
        let warn = |kind, what| Some(refused(RefusedKind::Soon(kind), span, what));
        match symbol {
            "!" | "&&" | "||" => {
                for (node, fact) in operands.iter().zip(facts) {
                    if let (Some(node), Some(fact)) = (node, fact) {
                        self.truth(node, fact);
                    }
                }
                None
            }
            "==" | "!=" => {
                let number = |fact: &Fact| {
                    let literal = matches!(fact.num(), Num::Literal(n, m) if n == m);
                    is_written(fact.num()) || literal
                };
                let mixed = all().any(is_bool) && all().any(number);
                mixed.then(|| warn(Soon::OnTruth(symbol), String::new()))?
            }
            _ if all().any(is_bool) => warn(Soon::OnTruth(symbol), String::new()),
            _ if all().any(|fact| plain(fact).is_some()) => {
                let fact = all().find(|fact| plain(fact).is_some())?;
                warn(Soon::OnEnum(symbol), super::borders::named(fact)?)
            }
            // `-(9223372036854775808)` is one written number.
            "-" if facts[1].is_none()
                && all().any(is_unsigned)
                && operands[0].is_some_and(|node| const_int(node).is_none()) =>
            {
                warn(Soon::Minus, text(facts[0].as_ref()?))
            }
            _ => None,
        }
    }
}

fn is_unsigned(fact: &Fact) -> bool {
    matches!(fact.num(), Num::Is("u8" | "u16" | "u32" | "u64" | "usize"))
}

/// Does the part of a tuple that is declared as `of` run in another way than `from`: one is an
/// integer and one a float, or one a number and one a `bool`?
pub(super) fn is_other_part(of: &Fact, from: &Fact) -> bool {
    let float = |fact: &Fact| fact.num().is_float();
    let integer = |fact: &Fact| is_written(fact.num()) && !float(fact);
    integer(of) && (float(from) || is_bool(from)) || float(of) && (integer(from) || is_bool(from))
}

/// The message of a refusal of this file: it names the form to write.
pub(super) fn message(refused: &Refused) -> String {
    let what = &refused.what;
    let soon = match refused.kind {
        RefusedKind::Truth => return format!("expected {what}; write a comparison, `n != 0`"),
        RefusedKind::OnTruth(symbol) => {
            return format!(
                "the operator `{symbol}` takes a number, and this is a `bool`; write `!b` for the \
                 other truth value, or the cast for a number, `{symbol}(b as i64)`"
            );
        }
        RefusedKind::IndexKind => {
            return format!(
                "an index has an integer type, and this is {what}; write a cast, `a[i as i64]`"
            );
        }
        RefusedKind::Soon(soon) => soon,
        _ => return what.clone(),
    };
    let (text, code) = match soon {
        Soon::Condition => (
            format!("expected {what}; write a comparison, `n != 0`"),
            "E2001",
        ),
        Soon::Number => (
            format!("expected {what}; write the cast, `b as i64`"),
            "E2001",
        ),
        Soon::OnTruth(symbol) => (
            format!(
                "the operator `{symbol}` takes a `bool` as the number 1 or 0 here; write the cast, \
                 `(b as i64)`, or `!b`, `a && b`, `a || b` and `a != b` for a truth value"
            ),
            if matches!(symbol, "==" | "!=") {
                "E2004"
            } else {
                "E2005"
            },
        ),
        Soon::OnEnum(symbol) => (
            format!(
                "the operator `{symbol}` takes a value of {what} as its number here; write the \
                 cast, `(e as i64)`"
            ),
            "E2005",
        ),
        Soon::Minus => (
            format!("the operator `-` wraps a value of {what} here; write `0 - x`"),
            "E2005",
        ),
        Soon::Index => (
            format!("an index has an integer type, and this is {what}; write `a[b as i64]`"),
            "E2005",
        ),
    };
    format!("{text}; release 0.11 refuses it ({code})")
}

/// Why the form of the message is needed.
pub(super) fn help(kind: RefusedKind) -> &'static str {
    match kind {
        RefusedKind::Soon(Soon::OnEnum(_)) => "only a cast reads the number of a variant",
        RefusedKind::Soon(Soon::Minus) => "no negative number has an unsigned type",
        RefusedKind::Arity => "the first element of a list is `v[0]`",
        RefusedKind::IndexKind => "a float names no element",
        _ => {
            "a `bool` is a truth value and no number; its cast gives 1 for `true` and 0 for `false`"
        }
    }
}
