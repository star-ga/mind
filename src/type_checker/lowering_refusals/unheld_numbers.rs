// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A written number and a value that the type beside it does not hold, where no program wrote that type: it
//! is the one of the bounds of a loop, or of the payload of another value. The number is cut with a warning
//! until 0.11 (E2408), and the value is E2001. In a variable that has the type of its first value, and in the
//! payload of one, the value of another type is a warning until 0.11.

use super::Refusal;
use crate::ast::{Module, Span};
use crate::diagnostics::{NARROWING_CODE, VALUE_CHANGE_CODE, judged};
use crate::eval::int_types::{Form, Origin, Unheld, What, unheld_places};
use crate::type_checker::slice_abi::stored::{range::number_outside, wide::LITERAL_RANGE_CODE};

/// The text at `at` with a cast to an `i64`: `(i as i64)`, or `((i + 1) as i64)`.
fn cast(src: &str, at: Span) -> String {
    let text = written(src, at);
    let whole = text
        .chars()
        .all(|c| c.is_alphanumeric() || "_.".contains(c));
    match whole || text.starts_with('(') && text.ends_with(')') {
        true => format!("({text} as i64)"),
        false => format!("(({text}) as i64)"),
    }
}

/// The text at `at` on one line.
fn written(src: &str, at: Span) -> String {
    let text = src.get(at.start()..at.end()).unwrap_or("x");
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn refusal(place: Unheld, src: &str) -> Refusal {
    let Unheld {
        span,
        what,
        ty,
        form,
        origin,
        part,
    } = place;
    // In 0.10 a later payload of fewer bits has no width: the type comes with 0.11.
    let waits = origin.waits() && !ty.ends_with("64");
    let code = match what {
        What::Compared(_) => NARROWING_CODE,
        _ if waits => VALUE_CHANGE_CODE,
        // The bits of -1 are a mark that programs keep in a `u64`.
        What::Number(n) if n < 0 && ty == "u64" && origin == Origin::First => VALUE_CHANGE_CODE,
        What::Number(_) => LITERAL_RANGE_CODE,
        What::Type(_) | What::Unknown => "E2001",
        What::Minus => "E2005",
        What::Below | What::Cut => VALUE_CHANGE_CODE,
    };
    let of = match form {
        _ if waits && origin == Origin::Default => {
            "from release 0.11 on the default of a sum without a type gives its type, here"
        }
        _ if waits => {
            "from release 0.11 on a payload that starts without a type has the one of a later value of the \
             variable, here"
        }
        Form::Payload => "another value of this variable has a payload of the type",
        _ => match origin {
            Origin::Counter => {
                "a counter and each value made of it have the type of the bounds of the loop, here"
            }
            Origin::Payload | Origin::Default => {
                "a payload that starts without a type has the one of a later value of the variable, here"
            }
            Origin::First => {
                "a variable without a written type has the one of its first value, here"
            }
        },
    };
    // A program can keep to the numbers that both types hold. A payload of two types is an `i64` until 0.11.
    let undecided = match origin {
        Origin::First => matches!(what, What::Type(_)),
        Origin::Payload => {
            matches!(what, What::Type(_) | What::Unknown | What::Minus) && !waits && !part
        }
        // The minus of a counter gives the bits of the number below 0, as release 0.10.8 did.
        Origin::Counter => matches!(what, What::Minus),
        _ => false,
    };
    let minus = matches!(what, What::Minus);
    let why = match what {
        What::Number(n) => format!("which does not hold {n}"),
        What::Compared(n) => format!("which never comes to {n}"),
        What::Type(other) => format!("and this value has the type `{other}`"),
        What::Unknown => "and nothing says the type of this one".to_string(),
        What::Minus => "which holds no number below 0".to_string(),
        What::Cut => "and a result that needs more bits is cut".to_string(),
        What::Below => "and a difference below 0 wraps to a large number".to_string(),
    };
    let write = match form {
        _ if waits && origin == Origin::Default => {
            "the cast in the default, as `unwrap_or(u as i64)`".into()
        }
        _ if waits => "the cast in the payload, as `Some(u as i64)`".into(),
        Form::Operand {
            this,
            other,
            op,
            left,
        } => {
            let (wide, here) = (cast(src, other), written(src, this));
            match left {
                true => format!("`{wide} {op} {here}`"),
                false => format!("`{here} {op} {wide}`"),
            }
        }
        Form::Beside(at) if minus || at.start() == span.start() => {
            let before = src.get(..at.start()).unwrap_or_default().trim_end();
            let sign = if before.ends_with('~') { '~' } else { '-' };
            format!("`{sign}{}`", cast(src, at))
        }
        Form::Beside(at) => format!("`{}` beside it", cast(src, at)),
        Form::Let => {
            "the type at the `let` of the variable, as `let mut m: i64 = n as i64;`".into()
        }
        Form::Payload => "a cast on one of the payloads, as `Some(x as i64)`".into(),
    };
    let message = format!("{of} `{ty}`, {why}: write {write}");
    let (message, code) = match undecided {
        true => judged(false, message, code),
        false if code == LITERAL_RANGE_CODE => {
            number_outside(message, "the number is an `i64` now, and ")
        }
        false => (message, code),
    };
    Refusal {
        code,
        message,
        help: "each number has one type: a cast to a wider one keeps the value",
        span,
    }
}

pub(super) fn refusals(module: &Module, src: &str) -> Vec<Refusal> {
    let places = unheld_places(module, src).into_iter();
    places.map(|place| refusal(place, src)).collect()
}
