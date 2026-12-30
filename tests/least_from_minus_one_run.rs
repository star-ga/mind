// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `let mut m = -1` with `u64` values: in the search for the least number -1 is the largest one,
//! in the search for the greatest one it is below each of them. `x >= m` stands in both, so what
//! `m` gets behind the comparison decides, in the build and in `mindc test`. Where nothing is
//! searched, a comparison or a print has the -1, and a shift all bits set. The text says none of
//! this, so each such name has the warning `sign_change`, whichever way it goes.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test least_from_minus_one_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::legs;
use common::project_parity::{assert_both, printed_text};

/// `body` runs for each `x` of `values`; `behind` stands after the loop.
fn found(stem: &str, values: &str, body: &str, behind: &str, want: i64) {
    let src = format!(
        "fn found(v: array<u64>) -> u64 {{ let limit: u64 = 100; let mut c: u64 = 0;\n\
         let mut m = -1;\n\
         for i in 0..v.len() {{ let x: u64 = v[i]; {body} }}\n\
         {behind} }}\n\
         fn score() -> i64 {{ let v: array<u64> = {values}; let r: u64 = found(v); \
         return r as i64; }}\n"
    );
    assert_both(stem, &src, &[], want);
}

const VALUES: &str = "[40, 12, 30]";
const GIVE: &str = "return m + c * limit;";

#[test]
fn the_least_number_is_found_whatever_the_comparison_says() {
    let rows = [
        ("skip_above", "if x >= m { continue; } m = x;"),
        ("skip_turned_round", "if (m <= x) { continue; } m = x;"),
        ("not_above", "if !(x >= m) { m = x; }"),
        ("below", "if x < m { m = x; }"),
        ("below_or_the_same", "if x <= m { m = x; }"),
        ("other_branch", "if x >= m { c = 0; } else { m = x; }"),
        ("value_of_an_if", "m = if x >= m { m } else { x };"),
    ];
    for (stem, body) in rows {
        found(stem, VALUES, body, GIVE, 12);
    }
}

#[test]
fn another_question_for_the_name_does_not_change_the_least_number() {
    let below = "if x < m { m = x; }";
    let limit = "if m < limit { return m; } return 77;";
    found("limit_behind", VALUES, below, limit, 12);
    let none = "if m < 0 { return 5; } return m;";
    found("none_behind", VALUES, below, none, 12);
    let counted = "if x < m { m = x; } if x > m { c = c + 1; }";
    found("counted_above", VALUES, counted, GIVE, 112);
    let same = "if m == -1 as u64 { return 5; } return m;";
    found("no_number_was_seen", "[]", below, same, 5);
    found("a_number_was_seen", VALUES, below, same, 12);
}

/// `m` is the number before: it gets each `x`, so the first one is above the mark.
#[test]
fn a_name_that_gets_each_number_is_no_search() {
    let each = "if x > m { c = c + 1; m = x; continue; } m = x;";
    found("rises", VALUES, each, GIVE, 230);
    let rows = [
        ("in_order", "if x < m { return 0; } m = x;"),
        ("in_order_turned_round", "if m > x { return 0; } m = x;"),
        ("in_order_no_two", "if x <= m { return 0; } m = x;"),
    ];
    for (stem, body) in rows {
        found(stem, "[3, 5, 9]", body, "return 1;", 1);
        found(&format!("{stem}_not"), VALUES, body, "return 1;", 0);
    }
    let falls = "if x < m { c = c + 1; } m = x;";
    found("falls", "[3, 9, 5, 6]", falls, "return c;", 1);
}

/// The shift moves all bits set, also when the same value is printed or compared later.
#[test]
fn a_checksum_keeps_all_bits() {
    let step = "m = (m ^ x) >> 1;";
    let written = "let mut w: u64 = 18446744073709551615; w = (w ^ v[0]) >> 1; \
                   w = (w ^ v[1]) >> 1; w = (w ^ v[2]) >> 1; if w == m { return 6; } return 7;";
    found("checksum", VALUES, step, written, 6);
    let above = format!("if m > limit {{ {written} }} return 8;");
    found("checksum_compared", VALUES, step, &above, 6);
    let ones = "m = x; while m > 0 { c = c + (m & 1); m = m >> 1; }";
    found("ones", VALUES, ones, "return c;", 8);
}

/// `last` as the reader of the program sees it.
#[test]
fn a_mark_that_no_number_replaced_is_printed_as_it_is_written() {
    let src = "fn score() -> i64 { let n: u64 = 10; let mut last = -1; \
               for i in 0..n { let x: u64 = i; if x == 70 { last = x; } } print(last); return 0; }\n";
    if let Some(printed) = printed_text("nothing_found", src) {
        assert_eq!(printed.trim(), "-1");
    }
}

/// One warning for each name, at its value or where its sign is seen first. The word of the
/// message says which of the two types it has.
#[test]
fn the_warning_stands_whichever_way_it_goes() {
    const T: &str = "least_from_minus_one_run";
    let (signed, unsigned) = ("it is an `i64`", "it is a `u64`");
    let rows = [
        (
            "said_least",
            "if x < m { m = x; }",
            "return m as i64;",
            unsigned,
        ),
        (
            "said_shift",
            "m = (m ^ x) >> 1;",
            "return m as i64;",
            unsigned,
        ),
        (
            "said_float",
            "m = x;",
            "let f = m as f64; return f as i64;",
            unsigned,
        ),
        (
            "said_copy",
            "m = m ^ x;",
            "let r = m; if r > 5 { return 1; } return 0;",
            unsigned,
        ),
        (
            "said_greatest",
            "if x > m { m = x; }",
            "return m as i64;",
            signed,
        ),
        ("said_print", "m = x;", "print(m); return 0;", signed),
        (
            "said_before",
            "if x < m { return 0; } m = x;",
            "return 1;",
            signed,
        ),
    ];
    for (stem, body, behind, says) in rows {
        let src = format!(
            "fn main() -> i64 {{ let v: array<u64> = {VALUES}; let mut m = -1;\n\
             for i in 0..v.len() {{ let x: u64 = v[i]; {body} }}\n\
             {behind} }}\n"
        );
        let (rc, out) = legs::check(T, stem, &src);
        assert_eq!(rc, 0, "{stem}: {out}");
        assert_eq!(out.matches("::sign_change]").count(), 1, "{stem}: {out}");
        assert!(out.contains(says), "{stem}: {out}");
    }
    // Nothing shows the sign: no word, and both types have the same bits.
    let src = "fn give() -> u64 { return 9; }\nfn main() -> i64 { let mut m = -1; \
               if give() == 9 { m = give(); } if m == -1 as u64 { return 5; } return 0; }\n";
    let (rc, out) = legs::check(T, "same_bits", src);
    assert!(rc == 0 && !out.contains("::sign_change]"), "{out}");
    // Without the cast the name is an `i64`, which can be -1: the question is built, with the word.
    let src = src.replace("-1 as u64", "-1");
    for (stem, src, want) in [
        ("no_cast", src.clone(), 0),
        ("no_cast_kept", src.replace("== 9", "== 8"), 5),
    ] {
        let (rc, out) = legs::check(T, stem, &src);
        assert!(rc == 0 && out.contains(signed), "{stem}: {out}");
        let got = legs::mlir_exit(T, stem, &src);
        assert!(got.is_none_or(|value| value == want), "{stem}: {got:?}");
    }
}

#[test]
fn the_greatest_number_is_found_too() {
    let rows = [
        ("above", "if x > m { m = x; }"),
        ("above_or_the_same", "if x >= m { m = x; }"),
        ("greatest_value", "m = if x > m { x } else { m };"),
        ("skip_not_above", "if !(x > m) { continue; } m = x;"),
    ];
    for (stem, body) in rows {
        found(stem, VALUES, body, GIVE, 40);
    }
}

/// `m < 0` takes the first number, so -1 stays below 0, also when there is no number.
#[test]
fn a_search_that_takes_the_first_number_by_itself_keeps_its_mark() {
    let none = "if m < 0 { return 5; } return m;";
    let rows = [
        ("first", "if m < 0 { m = x; } else if x < m { m = x; }"),
        ("first_or_below", "if m < 0 || x < m { m = x; }"),
        (
            "first_and_above",
            "if m >= 0 && x >= m { continue; } m = x;",
        ),
    ];
    for (stem, body) in rows {
        found(stem, VALUES, body, none, 12);
        found(&format!("{stem}_empty"), "[]", body, none, 5);
    }
}
