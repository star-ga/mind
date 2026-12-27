// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2408 for a written number and E2001 for a value that the type beside it does not hold, where no program
//! wrote that type: it is the one of the bounds of a loop, or of the payload of another value.

use super::Refusal;
use crate::ast::{Module, Span};
use crate::diagnostics::VALUE_CHANGE_CODE;
use crate::eval::int_types::{Form, Unheld, What, unheld_places};

/// The text at `at` with a cast to an `i64`: `(i as i64)`, or `((i + 1) as i64)`.
fn cast(src: &str, at: Span) -> String {
    let text = src.get(at.start()..at.end()).unwrap_or("x").trim();
    let whole = text
        .chars()
        .all(|c| c.is_alphanumeric() || "_.".contains(c));
    match whole || text.starts_with('(') && text.ends_with(')') {
        true => format!("({text} as i64)"),
        false => format!("(({text}) as i64)"),
    }
}

fn refusal(place: Unheld, src: &str) -> Refusal {
    let Unheld {
        span,
        what,
        ty,
        form,
    } = place;
    let here = src.get(span.start()..span.end()).unwrap_or("x").trim();
    let code = match what {
        What::Number(_) => "E2408",
        What::Type(_) => "E2001",
        What::Minus => "E2005",
        What::Below => VALUE_CHANGE_CODE,
    };
    let of = match form {
        Form::Payload => "another value of this variable has a payload of the type",
        _ => "a counter and each value made of it have the type of the bounds of the loop, here",
    };
    let why = match what {
        What::Number(n) => format!("which does not hold {n}"),
        What::Type(other) => format!("and this value has the type `{other}`"),
        What::Minus => "which holds no number below 0".to_string(),
        What::Below => "and a difference below 0 wraps to a large number".to_string(),
    };
    let write = match form {
        Form::Operand { other, op, left } => {
            let space = if op == ".." { "" } else { " " };
            let wide = cast(src, other);
            match left {
                true => format!("`{wide}{space}{op}{space}{here}`"),
                false => format!("`{here}{space}{op}{space}{wide}`"),
            }
        }
        Form::Beside(at) if at.start() == span.start() => format!("`-{}`", cast(src, at)),
        Form::Beside(at) => format!("`{}` beside it", cast(src, at)),
        Form::Let => {
            "the type at the `let` of the variable, as `let mut m: i64 = i as i64;`".into()
        }
        Form::Payload => "a cast on one of the payloads, as `Some(x as i64)`".into(),
    };
    Refusal {
        code,
        message: format!("{of} `{ty}`, {why}: write {write}"),
        help: "each number has one type: a cast to a wider one keeps the value",
        span,
    }
}

pub(super) fn refusals(module: &Module, src: &str) -> Vec<Refusal> {
    let places = unheld_places(module).into_iter();
    places.map(|place| refusal(place, src)).collect()
}
