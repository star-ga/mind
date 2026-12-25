// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An address may be calculated with. It is a warning where the program can give it out as a
//! number, and nothing where the program gives out a number that is the same in each run. It is
//! E2001 only for a literal (`address_straight_line`).
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test address_leaves_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_build, check};

const DECLS: &str = "struct R { n: i64 }\n\
    const W: i64 = 8;\n\
    fn words(p: i64) -> i64 { return p / 8; }\n\
    fn low(p: i64) -> i64 { return p % 8; }\n\
    fn show(n: i64) -> i64 { print(n); return 0; }\n\
    fn tri() -> [i64; 3] { let b: [i64; 3] = [1, 2, 3]; return b; }\n\
    fn two() -> [i64; 2] { let b: [i64; 2] = [1, 2]; return b; }\n";

const TEXT: &str = "let s = \"abcdefgh\";";

fn program(body: &str) -> String {
    format!("{DECLS}fn score() -> i64 {{ {TEXT} {body} }}")
}

/// Each row builds, and `score()` has its value.
fn right(stem: &str, rows: &[(&str, i64)]) {
    for (at, (body, value)) in rows.iter().enumerate() {
        assert_build(&format!("{stem}_{at}"), &program(body), &[], *value);
    }
}

#[test]
fn arithmetic_on_an_address_is_not_refused() {
    right(
        "address_math",
        &[
            (
                "let p = s + 7; let q = p / 8 * 8; if q == s + 0 { return 5; } return 6;",
                5,
            ),
            ("let p = s + 8; return p % W;", 0),
            ("let w = 8; let p = s + 8; return p % w;", 0),
            ("let p = s + 8; let q = s + 0; return p / 8 - q / 8;", 1),
            ("let p = s + 5; return p % 8;", 5),
            (
                "let p = s + 5; if p % 7 == p % 7 { return 9; } return 0;",
                9,
            ),
            (
                "let lo = s + 0; let hi = s + 16; let mid = (lo + hi) / 2; \
                 return __mind_load_i64(mid);",
                8,
            ),
            ("return words(s + 8) - words(s);", 1),
            ("return low(s + 5);", 5),
            (
                "let p = s + 8; let m = 0 - s; let d = p + m; return d * 1;",
                8,
            ),
            ("let p = s + 8; let up = (p + 7) / 8 * 8; return up - s;", 8),
        ],
    );
}

#[test]
fn a_number_that_a_way_gives_stays() {
    right(
        "address_ways",
        &[
            (
                "let n = 1; let x = if n > 5 { s + 8 } else { 5 }; return x * 2;",
                10,
            ),
            (
                "let l = 2; let mut p = s + 8; if l > 0 { p = 7; } else { p = 8; } return p * l;",
                14,
            ),
            (
                "let mut a: array<i64> = [0, 5]; a[0] = s + 8; let mut i = 1; return a[i] * 2;",
                10,
            ),
            (
                "let mut a: array<i64> = [0, 5, 6]; a[0] = s + 8; let mut t = 0; \
                 for i in 1..3 { t = t + a[i] * 2; } return t;",
                22,
            ),
            (
                "let mut a: array<i64> = [0, 5]; a[0] = s + 8; a.set(0, 7); return a[0] * 2;",
                14,
            ),
            (
                "let c = 1; let mut a: array<i64> = [0, 5]; a[0] = s + 8; \
                 if c > 0 { a[0] = 7; } else { a[0] = 7; } return a[0] * 2;",
                14,
            ),
            (
                "let mut a: array<i64> = [0, 5]; let mut t = 0; \
                 for i in 0..3 { a[0] = s + 8; a[0] = 7; t = t + a[0] * 2; } return t;",
                42,
            ),
            (
                "let c = 1; let mut a: array<i64> = [0, 5]; a[0] = s + 8; \
                 if c > 0 { let a: array<i64> = [11]; return a[0] * 2; } return 0;",
                22,
            ),
            (
                "let k = 0; let mut a: array<i64> = [0, 5]; a[k] = s + 8; a[k] = 7; \
                 return a[k] * 2;",
                14,
            ),
        ],
    );
}

#[test]
fn a_type_parameter_hides_an_alias_of_its_name() {
    let of = |decls: &str, value: &str| {
        format!("{decls}\nfn score() -> i64 {{ let k: i64 = 2; return {value} + k; }}\n")
    };
    let same = "type T = String\nfn same<T>(x: T) -> T { return x; }";
    assert_both("param_alias", &of(same, "same(5)"), &[], 7);
    // Without a parameter of that name the alias is a text.
    let text = "type T = String\nfn give(x: T) -> T { return x; }";
    let (status, log) = check("alias_text", &of(text, "give(\"ab\")"), &[]);
    assert_eq!(status, 0, "{log}");
    assert!(log.contains("a number combined with a text"), "{log}");
}

#[test]
fn an_array_whose_written_indexes_lie_inside_stays() {
    right(
        "address_lengths",
        &[
            ("let mut a = tri(); a = two(); return a[1];", 2),
            ("let a: [i64; 3] = two(); return a[1];", 2),
        ],
    );
    let body = "let mut a = tri(); a = two(); return a[2];";
    let (status, log) = check("address_lengths_past", &program(body), &[]);
    assert_eq!(status, 1, "{log}");
    assert!(log.contains("type_check::E2001"), "{log}");
}

#[test]
fn a_computed_address_that_leaves_is_a_warning() {
    let line = DECLS.lines().count() + 1;
    for (stem, body) in [
        ("print", "let p = s + 8; print(p); return 0;"),
        ("result", "let p = s + 8; return p;"),
        ("made", "let p = s + 8; return p % 10;"),
        ("callee", "return show(s + 8);"),
        ("field", "let r = R { n: s + 8 }; print(r.n); return 0;"),
        (
            "element",
            "let p = s + 8; let mut a: array<i64> = [0, 5]; a[0] = p; print(a[0]); return 0;",
        ),
        (
            "element_by_assignment",
            "let mut p: i64 = 0; p = s + 8; let mut a: array<i64> = [0, 5]; a[0] = p; \
             print(a[0]); return 0;",
        ),
        (
            "tuple_part",
            "let t: (i64, i64) = (s + 8, 5); print(t.0); return 0;",
        ),
        ("line", "let p = s + 8; println(p); return 0;"),
        ("from_a_number", "print(1 - s); return 0;"),
        (
            "loop",
            "let mut p = 0; for i in 0..2 { p = s + i; } print(p); return 0;",
        ),
        (
            "both_ways",
            "let c = 1; let mut p = 0; if c > 0 { p = s + 8; } else { p = s + 16; } \
             print(p); return 0;",
        ),
    ] {
        let (status, log) = check(&format!("leaves_{stem}"), &program(body), &[]);
        assert_eq!(status, 0, "{stem}: {log}");
        let place = format!("main.mind:{line}:");
        assert!(log.contains(&place), "{stem}: {place} is absent\n{log}");
        assert!(log.contains("type_check::value_change"), "{stem}: {log}");
        assert!(!log.contains("E2001"), "{stem}: {log}");
    }
}

#[test]
fn an_address_that_can_leave_on_one_way_is_a_warning() {
    for (stem, body) in [
        (
            "sink",
            "let n = 0; let p = s + 8; if n > 0 { print(p); } return 0;",
        ),
        (
            "value",
            "let n = 0; let mut p = 0; if n > 0 { p = s + 8; } print(p); return 0;",
        ),
        ("sixteen", "let p = s + 5; print(p % 16); return 0;"),
        (
            "behind_a_return",
            "let d = 1; let p = s + 8; if d == 0 { return 0; } print(p); return 0;",
        ),
        (
            "last_value_behind_a_return",
            "let d = 1; if d == 0 { return 0; } s + 8",
        ),
        (
            "rounded",
            "let p = s + 8; print((p + 7) / 8 * 8); return 0;",
        ),
        (
            "rounded_by_name",
            "let p = s + 8; let up = (p + 15) / W * W; return up;",
        ),
    ] {
        let (status, log) = check(&format!("one_way_{stem}"), &program(body), &[]);
        assert_eq!(status, 0, "{stem}: {log}");
        assert!(log.contains("type_check::value_change"), "{stem}: {log}");
    }
}
