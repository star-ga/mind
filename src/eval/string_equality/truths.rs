// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `bool` is a truth value and no number, and a number is no truth value.
//!
//! Both run as an integer, so a `bool` place kept 256 and one reader of it saw its low bit and
//! another one the whole number. A condition, an operand of `!`, `&&` and `||` and each place of
//! the type `bool` take a `bool` (E2001), a place of a number type takes no `bool` (E2001), and no
//! other operator takes one (E2005), but `==` and `!=` with another `bool` (E2004). A written 0
//! and 1 are right as truth values, and so is what a predicate of std gives.

use super::borders::{Operator, is_struct, plain, refused};
use super::facts::{Decls, Env, Fact};
use super::kinds::{By, Num};
use super::parts::text;
use super::{Refused, RefusedKind};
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

/// Are they values of two enums? Two modules can write one enum with two names, so the last part
/// of the names decides.
pub(super) fn other_enum(a: &Fact, b: &Fact) -> bool {
    let name = |fact: &Fact| match fact {
        Fact::Enum(of, _) => of.name.rsplit(['.', ':']).next().map(str::to_string),
        Fact::Boxed(name) => name.rsplit(['.', ':']).next().map(str::to_string),
        _ => None,
    };
    name(a).zip(name(b)).is_some_and(|(a, b)| a != b)
}

/// The refusal of an index with `fact` that is no integer.
pub(super) fn index_kind(fact: &Fact, span: Span) -> Option<Refused> {
    let kind = is_bool(fact) || fact.num().is_float();
    kind.then(|| refused(RefusedKind::IndexKind, span, text(fact)))
}

impl Decls {
    /// Is `node` the call of a predicate of std?
    fn answers(&self, node: &Node, env: &Env) -> bool {
        let callee = match node {
            Node::Paren(inner, _) => return self.answers(inner, env),
            Node::Call { callee, .. } => callee.clone(),
            Node::MethodCall {
                receiver, method, ..
            } => {
                let of = self.value_fact(receiver, env);
                let callee = self.method_callee(receiver, &of, method, env);
                callee.unwrap_or_else(|| method.to_string())
            }
            _ => return false,
        };
        let name = callee.rsplit('.').next().unwrap_or(&callee);
        let method = matches!(node, Node::MethodCall { method, .. }
            if matches!(method.as_str(), "contains" | "contains_key" | "is_empty"));
        method || PREDICATES.contains(&name) && self.is_opaque(&callee, env)
    }

    /// Is `node`, with `fact`, no truth value?
    pub(super) fn no_truth(&self, node: &Node, fact: &Fact, env: &Env) -> bool {
        is_count(fact) && !self.answers(node, env)
    }

    /// Record `value` where `declared` is a `bool` and it is a number, or the other way round.
    pub(super) fn truth_place(&self, declared: &Fact, fact: &Fact, value: &Node, env: &Env) {
        let to_bool = is_bool(declared) && self.no_truth(value, fact, env);
        let to_number = is_written(declared.num()) && is_bool(fact) && fact.by() < By::Path;
        if to_bool || to_number && !self.answers(value, env) {
            let what = format!("{}, and this is {}", text(declared), text(fact));
            self.report(refused(RefusedKind::Truth(to_bool), value.span(), what));
        }
    }

    /// Record the condition or the operand `node` when it is no truth value. A float has a rule of
    /// its own, and a struct in a condition would be the address of its record.
    pub(super) fn truth(&self, node: &Node, fact: &Fact, env: &Env) {
        if !fact.num().is_float() && self.no_truth(node, fact, env) {
            let what = format!("a `bool`, and this is {}", text(fact));
            self.report(refused(RefusedKind::Truth(true), node.span(), what));
        }
    }

    /// The refusal of the operator `of` on truth values, on two enums, on an enum without values
    /// or on a negative of an unsigned number; `facts` are those of its operands.
    pub(super) fn on_truths(
        &self,
        (symbol, span, operands): Operator<'_>,
        facts: &[Option<Fact>; 2],
        env: &Env,
    ) -> Option<Refused> {
        let all = || facts.iter().flatten();
        // What a predicate gives is 0 or 1: right as a truth value and as a number.
        let truth = |at: usize| {
            let both = operands[at].zip(facts[at].as_ref());
            both.is_some_and(|(node, fact)| is_bool(fact) && !self.answers(node, env))
        };
        match symbol {
            "!" | "&&" | "||" => {
                for (node, fact) in operands.iter().zip(facts) {
                    if let (Some(node), Some(fact)) = (node, fact) {
                        self.truth(node, fact, env);
                    }
                }
                None
            }
            "==" | "!=" => {
                let [Some(a), Some(b)] = facts else {
                    return None;
                };
                // No address is a number that the source writes; 0 is the null, and a number below
                // it the mark that ends a list.
                let written = |fact: &Fact| matches!(fact.num(), Num::Literal(n, m) if n == m);
                let mark = |fact: &Fact| matches!(fact.num(), Num::Literal(n, _) if n <= 0);
                let null = mark(a) || mark(b);
                let address = is_struct(a) && written(b) || is_struct(b) && written(a);
                let number = |fact: &Fact| is_written(fact.num()) || written(fact);
                let truth = truth(0) && number(b) || truth(1) && number(a);
                let differ = truth || other_enum(a, b) || address && !null;
                let names = || format!("{} and {}", text(a), text(b));
                differ.then(|| refused(RefusedKind::Compare(symbol), span, names()))
            }
            _ if truth(0) || truth(1) => {
                Some(refused(RefusedKind::OnTruth(symbol), span, String::new()))
            }
            _ if all().any(|fact| plain(fact).is_some()) => {
                let fact = all().find(|fact| plain(fact).is_some())?;
                let name = super::borders::named(fact)?;
                Some(refused(RefusedKind::OnEnum(symbol), span, name))
            }
            // `-(9223372036854775808)` is one written number.
            "-" if facts[1].is_none()
                && all().any(is_unsigned)
                && operands[0].is_some_and(|node| const_int(node).is_none()) =>
            {
                Some(refused(RefusedKind::Minus, span, text(facts[0].as_ref()?)))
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
    match refused.kind {
        RefusedKind::Truth(true) => format!("expected {what}; write a comparison, `n != 0`"),
        RefusedKind::Truth(false) => format!("expected {what}; write the cast, `b as i64`"),
        RefusedKind::OnTruth(symbol) => format!(
            "the operator `{symbol}` takes numbers, and an operand is a `bool`; write the cast for \
             a number, `(b as i64)`, or `!b`, `a && b`, `a || b` and `a != b` for a truth value"
        ),
        RefusedKind::OnEnum(symbol) => format!(
            "the operator `{symbol}` takes numbers, and an operand is a value of {what}; write the \
             cast to the number of the variant, `(e as i64)`"
        ),
        RefusedKind::Minus => format!(
            "the operator `-` does not negate a value of an unsigned type, and this is {what}; \
             write `0 - x`, which wraps, or `-(x as i64)`"
        ),
        RefusedKind::IndexKind => format!(
            "an index has an integer type, and this is {what}; write the number, or a cast, \
             `a[i as i64]`"
        ),
        _ => what.clone(),
    }
}

/// Why the form of the message is needed.
pub(super) fn help(kind: RefusedKind) -> &'static str {
    match kind {
        RefusedKind::Truth(_) | RefusedKind::OnTruth(_) => {
            "a `bool` is a truth value and no number; its cast gives 1 for `true` and 0 for `false`"
        }
        RefusedKind::OnEnum(_) => "only a cast reads the number of a variant",
        RefusedKind::Minus => "no negative number has an unsigned type",
        RefusedKind::Arity => "the first element of a list is `v[0]`",
        _ => "`true` and a float name no element",
    }
}
