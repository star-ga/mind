// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `let P { y, x } = p;` takes the fields of a struct by their names.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test record_let_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::legs;

use libmind::parser::parse_with_diagnostics;

const T: &str = "record_let_run";

const ITEMS: &str = "struct P { x: i64, y: i64 }
struct Q { p: P, n: i64 }
fn taken(p: P) -> i64 {
    let P { y, x } = p;
    x * 10 + y
}
fn renamed(p: P) -> i64 {
    let P { y: a, x: _ } = p
    a
}
fn nested(q: Q) -> i64 {
    let Q { p: P { x, y }, n } = q;
    x * 100 + y * 10 + n
}
fn once(k: i64) -> i64 {
    let mut s: i64 = 0;
    for i in 0..k {
        let P { x, y } = P { x: i, y: 1 };
        s = s + x + y;
    }
    s
}
";

#[test]
fn a_let_of_a_struct_pattern_gives_the_fields() {
    let src = format!(
        "{ITEMS}pub fn main() -> i64 {{\n    return taken(P {{ x: 3, y: 4 }}) + renamed(P {{ x: 1, y: 2 }}) + \
         nested(Q {{ p: P {{ x: 1, y: 2 }}, n: 3 }}) + once(3);\n}}\n"
    );
    let want = (34 + 2 + 123 + 6) % 256;
    let (code, said) = legs::check(T, "fields", &src);
    assert_eq!(code, 0, "{said}");
    if let Some(got) = legs::mlir_exit(T, "fields", &src) {
        assert_eq!(got, want);
    }
    let tests = format!("{ITEMS}#[test]\nfn t() {{ assert taken(P {{ x: 3, y: 4 }}) == 34; }}\n");
    let (code, said) = legs::eval_test(T, "fields_test", &tests);
    assert_eq!(code, 0, "{said}");
}

#[test]
fn a_pattern_of_let_takes_each_value() {
    for (pattern, part) in [
        ("P { x: 0, y }", "takes each value"),
        ("P { x: a, y: a }", "two times"),
        ("E::V { x }", "names a struct"),
    ] {
        let src = format!(
            "struct P {{ x: i64, y: i64 }}\nenum E {{ V {{ x: i64 }} }}\n\
             pub fn main() -> i64 {{\n    let {pattern} = P {{ x: 1, y: 2 }};\n    0\n}}\n"
        );
        let found = parse_with_diagnostics(&src).expect_err(&src);
        assert!(found.iter().any(|d| d.message.contains(part)), "{found:?}");
    }
    for (stem, pattern) in [("no_field", "P { z }"), ("other_struct", "R { x }")] {
        let src = format!(
            "struct P {{ x: i64, y: i64 }}\nstruct R {{ x: i64 }}\n\
             pub fn main() -> i64 {{\n    let {pattern} = P {{ x: 1, y: 2 }};\n    0\n}}\n"
        );
        let (code, said) = legs::check(T, stem, &src);
        assert_eq!(code, 1, "{stem}: {said}");
    }
}

/// The formatter prints the statement as a `let`.
#[test]
fn the_formatter_keeps_the_let() {
    for (stem, end) in [("kept", ";"), ("no_separator", "")] {
        let src = format!(
            "struct P {{\n    x: i64,\n}}\nfn f(p: P) -> i64 {{\n    let P {{ x }} = p{end}\n    x\n}}\n"
        );
        let (formatted, again) = legs::fmt_roundtrip(T, stem, &src);
        assert!(
            formatted.contains("    let P { x } = p;\n    x\n"),
            "{formatted}"
        );
        assert_eq!(again, 0, "{formatted}");
    }
}
