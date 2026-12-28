// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `bool` is a truth value and no number, and a number is no truth value.
//!
//! Both run as an integer, so a `bool` place kept 256, and `b == true` and `b as i64` read another
//! value than `if b`: a written number beside 0 and 1 is refused there (E2001), and so is `-true`
//! (E2005). A written 0 and 1 are right as truth values, and so are the lowest bit `n & 1` and what
//! a predicate of std gives. Programs that are right use the other forms: a number that is not
//! written in a `bool` place, which `if b` reads as the test `n != 0`, a number as a condition, and
//! a `bool` or a plain enum as a number, which is what its cast gives. This release warns there
//! (`value_change`), and release 0.11 refuses them.

use super::borders::{Operator, is_struct, plain, refused};
use super::facts::{Decls, Env, Fact};
use super::kinds::{By, Num};
use super::parts::text;
use super::{Refused, RefusedKind, Soon};
use crate::ast::{BitOp, Literal, Node, Span};
use crate::opt::fold::const_int;

/// The form to write for a number that is asked as a truth value.
const NOT_ZERO: &str = "; write a comparison, `n != 0`";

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

/// Do the elements with `fact`, which the source writes, hold a number that is no truth value?
pub(super) fn holds_count(fact: &Fact) -> bool {
    matches!(fact.num(), Num::Literal(..)) && fact.num() != Num::WIDE && is_count(fact)
}

/// Is it a number that is no truth value whatever the program runs with?
fn is_no_truth(fact: &Fact) -> bool {
    match fact.num() {
        Num::Literal(low, high) => high < 0 || low > 1,
        num => num.is_float(),
    }
}

/// Does the bare `name` call a function of another file of the program?
#[cfg(feature = "cross-module-imports")]
fn is_of_program(name: &str) -> bool {
    let current = crate::qualified_enums::current_module_path();
    let found =
        crate::project::active_module_table::lookup_visible_fn_owned(current.as_deref(), name);
    let module = found.and_then(|(module, _)| module);
    module.is_some_and(|module| !module.starts_with("std."))
}

#[cfg(not(feature = "cross-module-imports"))]
fn is_of_program(_: &str) -> bool {
    false
}

/// Is `value` the lowest bit of a number, `n & 1`? It is 0 or 1 for each `n`.
fn is_low_bit(value: &Node) -> bool {
    match value {
        Node::Paren(inner, _) => is_low_bit(inner),
        Node::Bitwise {
            op: BitOp::And,
            left,
            right,
            ..
        } => [left, right]
            .into_iter()
            .any(|side| const_int(side) == Some(1)),
        _ => false,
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
        let (module, name) = callee.rsplit_once('.').unwrap_or(("std.", callee));
        // A function of the program can have the name of one of std.
        let own = !callee.contains('.') && is_of_program(callee);
        let of_std = module.starts_with("std.") && !own;
        let answers = PREDICATES.contains(&name) && of_std && self.is_opaque(callee, env);
        answers.then(|| Fact::number(Num::Literal(0, 1)))
    }

    /// Record `value` where `declared` is a `bool` and it is a number, or the other way round.
    pub(super) fn truth_place(&self, declared: &Fact, fact: &Fact, value: &Node) {
        if let Some(kind) = other_truth(declared, fact, value) {
            let what = format!("{}, and this is {}", text(declared), text(fact));
            self.report(refused(kind, value.span(), what));
        }
    }

    /// The same for the part `value` of a value, where it is seen. The refusal of a part that has
    /// no right value goes to the caller.
    pub(super) fn truth_part(
        &self,
        of: &Fact,
        fact: &Fact,
        value: Option<&Node>,
    ) -> Option<String> {
        let form = if is_bool(of) { NOT_ZERO } else { "" };
        let what = || format!("{}, and this is {}{form}", text(of), text(fact));
        match (is_other_part(of, fact), value) {
            (true, _) => Some(what()),
            (_, Some(value)) => {
                self.truth_place(of, fact, value);
                None
            }
            _ => None,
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
    /// `-` or `~` on `true`, and `==` or `!=` on two enums or on a record and a number.
    pub(super) fn on_truths(
        &self,
        (symbol, span, operands): Operator<'_>,
        facts: &[Option<Fact>; 2],
    ) -> Option<Refused> {
        match (symbol, facts) {
            ("-" | "~", [Some(fact), None]) if is_bool(fact) && is_written_truth(operands[0]) => {
                Some(refused(RefusedKind::OnTruth(symbol), span, String::new()))
            }
            ("==" | "!=", [Some(a), Some(b)]) => {
                // No address is a number that the source writes; 0 is the null, and a number below
                // it the mark that ends a list.
                let written = |fact: &Fact| matches!(fact.num(), Num::Literal(n, m) if n == m);
                let mark = |fact: &Fact| matches!(fact.num(), Num::Literal(n, _) if n <= 0);
                let null = mark(a) || mark(b);
                let address = is_struct(a) && written(b) || is_struct(b) && written(a);
                let numbers = plain(a).is_some() && plain(b).is_some();
                let enums = !numbers && self.are_other_enums(a, b);
                let names = || format!("{} and {}", text(a), text(b));
                (enums || address && !null)
                    .then(|| refused(RefusedKind::Compare(symbol), span, names()))
            }
            _ => None,
        }
    }

    fn are_other_enums(&self, a: &Fact, b: &Fact) -> bool {
        self.other_enum(a, b, None) && self.other_enum(b, a, None)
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
                if all().any(is_bool) && all().any(number) {
                    return warn(Soon::OnTruth(symbol), String::new());
                }
                let [Some(a), Some(b)] = facts else {
                    return None;
                };
                let names = || format!("{} and {}", text(a), text(b));
                (self.are_other_enums(a, b)).then(|| warn(Soon::OtherEnum(symbol), names()))?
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

/// Is `value` a written `true` or `false`? The parser keeps it as 1 or 0.
fn is_written_truth(value: Option<&Node>) -> bool {
    match value {
        Some(Node::Paren(inner, _)) => is_written_truth(Some(inner)),
        Some(Node::Lit(Literal::Int(_), _)) => true,
        _ => false,
    }
}

/// What a `value` with `fact` is in a place declared as `declared`, where one of them is a `bool` and
/// the other one a number.
fn other_truth(declared: &Fact, fact: &Fact, value: &Node) -> Option<RefusedKind> {
    if is_written(declared.num()) && is_bool(fact) && fact.by() < By::Path {
        return Some(RefusedKind::Soon(Soon::Number));
    }
    if !is_bool(declared) || !is_count(fact) || is_low_bit(value) {
        return None;
    }
    Some(match is_no_truth(fact) {
        true => RefusedKind::Truth,
        false => RefusedKind::Soon(Soon::Truth),
    })
}

/// Has the part of a value that is declared as `of` no right value from one with `from`: one is an
/// integer and one a float, one a `bool` and one a float, or `from` is no truth value?
fn is_other_part(of: &Fact, from: &Fact) -> bool {
    let float = |fact: &Fact| fact.num().is_float();
    let integer = |fact: &Fact| is_written(fact.num()) && !float(fact);
    integer(of) && float(from)
        || float(of) && (integer(from) || is_bool(from))
        || is_bool(of) && is_count(from) && is_no_truth(from)
}

/// The message of a refusal of this file: it names the form to write.
pub(super) fn message(refused: &Refused) -> String {
    let what = &refused.what;
    let soon = match refused.kind {
        RefusedKind::Truth => return format!("expected {what}{NOT_ZERO}"),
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
        Soon::Condition => (format!("expected {what}{NOT_ZERO}"), "E2001"),
        Soon::Number => (
            format!("expected {what}; write the cast, `b as i64`"),
            "E2001",
        ),
        Soon::Truth => (
            format!(
                "expected {what}: `b == true` and `b as i64` read the number itself; write a \
                 comparison, `n != 0`"
            ),
            "E2001",
        ),
        Soon::OtherEnum("") => (
            format!(
                "expected {what}, which counts as its number here; write a `match` that gives the variant"
            ),
            "E2001",
        ),
        Soon::OtherEnum(symbol) => (
            format!(
                "`{symbol}` compares the numbers of two types here: {what}; write the casts, \
                 `a as i64 {symbol} b as i64`"
            ),
            "E2004",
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
        RefusedKind::Soon(Soon::OnEnum(_) | Soon::OtherEnum(_)) => {
            "only a cast reads the number of a variant"
        }
        RefusedKind::Soon(Soon::Minus) => "no negative number has an unsigned type",
        RefusedKind::Arity => "the first element of a list is `v[0]`",
        RefusedKind::IndexKind => "a float names no element",
        _ => {
            "a `bool` is a truth value and no number; its cast gives 1 for `true` and 0 for `false`"
        }
    }
}
