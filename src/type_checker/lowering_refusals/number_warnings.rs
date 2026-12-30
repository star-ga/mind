// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The warnings for a number that its type does not hold, and for one that has another type in
//! release 0.11, and the refusal of a number below 0 beside an unsigned value.

use super::Refusal;
use crate::ast::{Module, Node};
use crate::diagnostics::{
    BELOW_ZERO_CODE, ONE_VALUE_CODE, SIGN_CHANGE_CODE, VALUE_CHANGE_CODE, judged,
};
use crate::eval::int_types::{self, LowRead};
use crate::eval::string_equality::refusals::TRUTH_WANTED;
use crate::parser::blank_comments;
use crate::type_checker::nerve_walk::for_each_child;

mod next_values;

/// Each report of this file.
pub(super) fn all(module: &Module, src: &str) -> Vec<Refusal> {
    let mut found = below_zero(module);
    found.extend(low_numbers(module, src));
    found.extend(cut_numbers(module));
    found.extend(kept_signs(module));
    found.extend(one_value(module, src));
    let unheld = super::unheld_numbers::refusals(module, src);
    found.extend(next_values::all(module, src, &unheld));
    found.extend(unheld);
    found
}

/// `u < 0` of an unsigned value is false for every value and `u >= 0` is true: the program asks
/// for another thing. A warning: such a guard is right beside another one (`x < 0 || x > 100`).
fn below_zero(module: &Module) -> Vec<Refusal> {
    let places = int_types::below_zero(module).into_iter();
    places
        .map(|(span, below, ty)| {
            let (message, help) = match below {
                true => (
                    format!(
                        "a `{ty}` is never below 0; the difference wraps, compare before you \
                         subtract"
                    ),
                    "compare the two values before the subtraction: write `a < b`, not \
                     `a - b < 0`",
                ),
                false => (
                    format!("a `{ty}` is always 0 or more: this condition is always true"),
                    "count in an `i64` when the value may go below 0: write `n as i64`",
                ),
            };
            Refusal {
                code: BELOW_ZERO_CODE,
                message,
                help,
                span,
            }
        })
        .collect()
}

/// `u == -1`, `u != END` with `const END = -1` and the pattern `-1` of an unsigned value. The
/// message holds the way for both programs: the mark with all bits set, and a value below 0. A constant
/// that 0.10.8 did not see as such a number has a warning until 0.11.
fn low_numbers(module: &Module, src: &str) -> Vec<Refusal> {
    let places = int_types::low_numbers(module, &|| blank_comments(src)).into_iter();
    places
        .map(|place| {
            let ty = place.ty;
            let number = place.number.and_then(|at| src.get(at.start()..at.end()));
            let number = number.map(str::trim);
            let bits = place.read == LowRead::Bits && ty == "u64";
            let message = match number {
                Some(number) if bits => format!(
                    "a `{ty}` is never below 0, and this comparison finds the value with the same \
                     64 bits: write `{number} as {ty}` for it"
                ),
                Some(number) => format!(
                    "a `{ty}` is never below 0, so this comparison has one answer for each \
                     value; for the largest number write `{number} as {ty}`, and keep a value \
                     that can be below 0 in an `i64`"
                ),
                None => format!(
                    "a `{ty}` is never below 0, so this pattern has one answer for each value; \
                     write the number that you mean, as 18446744073709551615 for a `u64`"
                ),
            };
            let (message, code) = judged(place.read == LowRead::Refused, message, "E2001");
            Refusal {
                code,
                message,
                help: "the bits of a number below 0 are those of a large number: say which one is \
                       meant",
                span: place.span,
            }
        })
        .collect()
}

/// `N + 100` of a `const N: u8 = 200` is 44, the part of 300 that a `u8` holds, and
/// `let x: f64 = 9007199254740993;` is the even number below. A warning: the program may count
/// around on purpose, or want the nearest number.
fn cut_numbers(module: &Module) -> Vec<Refusal> {
    let places = int_types::cut_numbers(module).into_iter();
    places
        .map(|(span, cut)| Refusal {
            code: VALUE_CHANGE_CODE,
            message: format!(
                "the number of this expression is {}, which `{}` does not hold: its value is {}",
                cut.number, cut.ty, cut.value
            ),
            help: match cut.ty.starts_with('f') {
                true => "write the number that the float holds, or keep it in an `i64`",
                false => "for the whole number cast the constant first: write `(N as i64) + 100`",
            },
            span,
        })
        .collect()
}

/// `let mut n = -1; n = count();` with a `u64` result: what the program asks of `n` says whether
/// it is an `i64` or a `u64`. A warning either way, for the text does not say it.
fn kept_signs(module: &Module) -> Vec<Refusal> {
    let places = int_types::kept_signs(module).into_iter();
    places
        .map(|(span, signed)| Refusal {
            code: SIGN_CHANGE_CODE,
            message: match signed {
                true => {
                    "this variable starts below zero, so it is an `i64`, and it takes this value \
                     of type `u64`: the sign changes above the largest `i64`"
                }
                false => {
                    "this variable starts at -1 and takes a value of type `u64`, so it is a \
                     `u64`: its -1 is the number 18446744073709551615 here"
                }
            }
            .to_string(),
            help: "write the type that is meant: `let mut n: i64 = -1;`, with `n = (..) as i64`, \
                   or `let mut n: u64 = 18446744073709551615;`",
            span,
        })
        .collect()
}

/// `let s = { 5 };` is the number 5 where its uses do not say that it is a set. A program can keep
/// the address of a set in an `i64`, and older releases read these braces as a set, so the number
/// would be read as an address. A warning: `{ a }` is right as a block too.
fn one_value(module: &Module, src: &str) -> Vec<Refusal> {
    let mut found = Vec::new();
    let mut work: Vec<&Node> = module.items.iter().collect();
    while let Some(node) = work.pop() {
        for_each_child(node, &mut |child| work.push(child));
        let values: Vec<&Node> = match node {
            // A written type says which of the two it is.
            Node::Let {
                ann: None, value, ..
            } => vec![&**value],
            Node::Const {
                ty: None, value, ..
            } => vec![&**value],
            Node::Return {
                value: Some(value), ..
            } => vec![&**value],
            Node::Call { args, .. } | Node::MethodCall { args, .. } => args.iter().collect(),
            _ => Vec::new(),
        };
        found.extend(values.into_iter().filter_map(|value| {
            let Node::Block { stmts, span } = value else {
                return None;
            };
            let written = src.get(span.start()..span.end())?.trim_end();
            let inner = written.strip_prefix('{')?.strip_suffix('}')?;
            let one = matches!(stmts.as_slice(), [value] if is_plain(value));
            (one && !inner.trim_end().ends_with(';')).then(|| Refusal {
                code: ONE_VALUE_CODE,
                message: "braces around one value are that value here, no set".to_string(),
                help: "a set of one element has a comma: write `{ a, }`; for the value write it \
                       without the braces",
                span: *span,
            })
        }));
    }
    found
}

/// Is `node` a value and no statement or branch? Braces around those were never a set.
fn is_plain(node: &Node) -> bool {
    matches!(
        node,
        Node::Lit(..)
            | Node::Paren(..)
            | Node::Neg { .. }
            | Node::Binary { .. }
            | Node::As { .. }
            | Node::Call { .. }
            | Node::MethodCall { .. }
            | Node::FieldAccess { .. }
            | Node::IndexAccess { .. }
    )
}

/// The warnings of `module` about a number at the place of a `bool`.
pub(crate) fn number_truths(module: &Module) -> Vec<Refusal> {
    let mut found = super::collect_collection_mutations(module);
    found.retain(|one| one.message.starts_with(TRUTH_WANTED));
    found
}
