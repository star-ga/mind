// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The rows of `bool`: 0 and 1, so `true` divides as 1 and `false` is the zero divisor that traps.
//! Mutant: the division of two bits without the guard, where `true / false` gives a value.

use super::{Row, wanted};

/// The rows, the first of them with the number `first`. The operands are the parameters of a
/// function, where a `bool` is one bit, or the names of two constants.
pub(super) fn rows(first: usize) -> Vec<Row> {
    let mut rows = Vec::new();
    for bits in 0..16 {
        let (a, b) = (bits & 1, bits >> 1 & 1);
        let op = if bits & 4 == 0 { '/' } else { '%' };
        let at = first + rows.len();
        let (form, item, body) = if bits & 8 == 0 {
            (
                "parameters",
                format!("fn b{at}(a: bool, b: bool) -> bool {{ return a {op} b; }}\n"),
                format!("let q: bool = b{at}({a} + k != 0, {b} + k != 0);"),
            )
        } else {
            let (left, right) = (a == 1, b == 1);
            (
                "constants",
                String::new(),
                format!("let a: bool = {left}; let b: bool = {right}; let q: bool = a {op} b;"),
            )
        };
        rows.push(Row {
            name: format!("bool {a} {op} {b}, {form}"),
            source: format!(
                "{item}fn r{at}(k: i64) -> i64 {{ {body} if q {{ return 1; }} return 0; }}\n"
            ),
            want: wanted(op, a.into(), b.into(), 1, false),
        });
    }
    rows
}
