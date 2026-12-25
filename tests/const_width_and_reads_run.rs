// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! A constant of another module with a call in it: the widths of the callee, the names that are
//! in scope where it is read, and the calls that can reach a function of the same name.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test const_width_and_reads_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{Modules, assert_both, assert_build, assert_refused, check};

/// Name, `main.mind` without `main`, the modules, and `score()`.
const RIGHT: &[(&str, &str, Modules, i64)] = &[
    (
        "literal_result_times_a_constant",
        r#"import lib_k;
fn score() -> i64 { if lib_k.BIG == 8000000000 { return 1; } return 2; }"#,
        &[(
            "lib_k",
            r#"const X: i64 = 2000000000;
fn four() -> i64 { return 4; }
pub const BIG: i64 = four() * X;
"#,
        )],
        1,
    ),
    (
        "literal_result_times_a_cast_narrow_constant",
        r#"import lib_k;
fn score() -> i64 { if lib_k.BIG == 8000000000 { return 1; } return 2; }"#,
        &[(
            "lib_k",
            r#"const X: i32 = 2000000000;
fn four() -> i64 { return 4; }
pub const BIG: i64 = four() * (X as i64);
"#,
        )],
        1,
    ),
    (
        "own_function_of_the_same_effect",
        r#"import rates;
fn twice(x: i64) -> i64 { return x + x; }
fn score() -> i64 { return rates.BASE + twice(1); }"#,
        &[(
            "rates",
            r#"export { BASE }
fn twice(x: i64) -> i64 { let y: i64 = x * 2; return y; }
const BASE: i64 = twice(20);
"#,
        )],
        42,
    ),
    (
        "body_with_a_let_beside_a_third_module",
        r#"import rates;
import other;
fn score() -> i64 { return rates.BASE + other.one(); }"#,
        &[
            (
                "rates",
                r#"export { BASE }
fn twice(x: i64) -> i64 { let y: i64 = x * 2; return y; }
const BASE: i64 = twice(20);
"#,
            ),
            (
                "other",
                r#"pub fn one() -> i64 { return 1; }
pub fn twice(x: i64) -> i64 { return x + 3; }
"#,
            ),
        ],
        41,
    ),
    (
        "read_after_a_local_of_an_if",
        r#"import rates;
fn twice(x: i64) -> i64 { return x + 3; }
fn score() -> i64 { let mut t: i64 = 0; if t == 0 { let BASE: i64 = 9; t = BASE; } return t + BASE; }"#,
        &[(
            "rates",
            r#"export { BASE }
fn twice(x: i64) -> i64 { let y: i64 = x * 2; return y; }
const BASE: i64 = twice(20);
"#,
        )],
        49,
    ),
    (
        "read_after_a_loop_variable",
        r#"import rates;
fn twice(x: i64) -> i64 { return x + 3; }
fn score() -> i64 { let mut t: i64 = 0; for BASE in 0..3 { t = t + BASE; } return t + BASE; }"#,
        &[(
            "rates",
            r#"export { BASE }
fn twice(x: i64) -> i64 { let y: i64 = x * 2; return y; }
const BASE: i64 = twice(20);
"#,
        )],
        43,
    ),
    (
        "a_pattern_binds_the_name",
        r#"import lib_m;
fn twice(x: i64) -> i64 { return x + 3; }
fn pick(o: i64) -> i64 { let r: i64 = match o { 0 => 1, base => base + 1 }; return r; }
fn score() -> i64 { return pick(11) + twice(0); }"#,
        &[(
            "lib_m",
            r#"fn twice(x: i64) -> i64 { let mut y: i64 = x; y = y * 2; return y; }
pub const base: i64 = twice(20);
"#,
        )],
        15,
    ),
    (
        "a_payload_pattern_binds_the_name",
        r#"import lib_m;
enum E { A(i64), B }
fn twice(x: i64) -> i64 { return x + 3; }
fn pick(e: E) -> i64 { let r: i64 = match e { E::A(base) => base + 1, E::B => 0 }; return r; }
fn score() -> i64 { return pick(E::A(11)) + twice(0); }"#,
        &[(
            "lib_m",
            r#"fn twice(x: i64) -> i64 { let mut y: i64 = x; y = y * 2; return y; }
pub const base: i64 = twice(20);
"#,
        )],
        15,
    ),
    (
        "qualified_call_beside_a_private_one",
        r#"import rates;
import other;
fn score() -> i64 { return rates.BASE + rates.twice(1) + other.one(); }"#,
        &[
            (
                "rates",
                r#"export { BASE, twice }
pub fn twice(x: i64) -> i64 { let mut y: i64 = x; y = y * 2; return y; }
const BASE: i64 = twice(20);
"#,
            ),
            (
                "other",
                r#"pub fn one() -> i64 { return 1; }
fn twice(x: i64) -> i64 { return x + 3; }
"#,
            ),
        ],
        43,
    ),
    (
        "runtime_name_of_a_third_module",
        r#"import rates;
import other;
fn score() -> i64 { return rates.N + other.one(); }"#,
        &[
            (
                "rates",
                r#"import std.string;
pub const N: i64 = string_len("abcd");
"#,
            ),
            (
                "other",
                r#"pub fn one() -> i64 { return 1; }
fn string_len(s: i64) -> i64 { return 99; }
"#,
            ),
        ],
        5,
    ),
];

/// Name, `main.mind` without `main`, the modules, and the function that the refusal names.
const REFUSED: &[(&str, &str, Modules, &str)] = &[
    (
        "local_of_an_ended_if_hides_no_read",
        r#"import rates;
fn twice(x: i64) -> i64 { return x + 3; }
fn score() -> i64 { let mut t: i64 = 0; if t == 0 { let BASE: i64 = 9; t = BASE; } return t + BASE; }"#,
        &[(
            "rates",
            r#"export { BASE }
fn twice(x: i64) -> i64 { let mut y: i64 = x; y = y * 2; return y; }
const BASE: i64 = twice(20);
"#,
        )],
        "`twice`",
    ),
    (
        "loop_variable_hides_no_later_read",
        r#"import rates;
fn twice(x: i64) -> i64 { return x + 3; }
fn score() -> i64 { let mut t: i64 = 0; for BASE in 0..3 { t = t + BASE; } return t + BASE; }"#,
        &[(
            "rates",
            r#"export { BASE }
fn twice(x: i64) -> i64 { let mut y: i64 = x; y = y * 2; return y; }
const BASE: i64 = twice(20);
"#,
        )],
        "`twice`",
    ),
    (
        "let_that_nothing_reads_is_not_dropped",
        r#"import lib_k;
fn seven(x: i64) -> i64 { return x; }
fn score() -> i64 { return lib_k.BIG + seven(0); }"#,
        &[(
            "lib_k",
            r#"fn seven(x: i64) -> i64 { let y: i64 = 1 / x; return 7; }
pub const BIG: i64 = seven(0);
"#,
        )],
        "`seven`",
    ),
];

/// Name, the type and value of the constant `U`, further functions, the body of `h`, its argument
/// and its value where that can be said. `h` stands in a module, and as `w` over `V` in the
/// reader's file, where no constant is written out.
#[rustfmt::skip]
const WITNESSED: &[(&str, &str, &str, &str, &str, &str)] = &[
    ("i32_beside_a_literal_argument", "i32 = 2000000000", "", "return x * U;", "4", "8000000000"),
    ("u32_beside_a_literal_argument", "u32 = 4000000000", "", "return x * U;", "4", "16000000000"),
    ("u8_beside_a_literal_argument", "u8 = 200", "", "return x * U;", "4", "800"),
    ("constant_before_the_parameter", "i32 = 2000000000", "", "return U + x;", "2000000000", "4000000000"),
    ("narrow_constant_in_a_let", "i32 = 2000000000", "", "let y: i64 = x * U; return y;", "4", "8000000000"),
    ("unsigned_constant_divides", "u64 = 2", "", "return x / U;", "-8", "9223372036854775804"),
    ("unsigned_constant_takes_a_remainder", "u64 = 2", "", "return x % U;", "-7", "1"),
    ("unsigned_constant_as_a_shift_count", "u64 = 2", "", "return x >> U;", "-8", ""),
    ("part_around_an_unsigned_constant", "u64 = 2", "", "return (x + U) / 2;", "-8", "9223372036854775805"),
    ("let_without_a_type_stays_unsigned", "u64 = 2", "", "let y = x + U; return y / 2;", "-8", "9223372036854775805"),
    ("let_of_i64_is_signed", "u64 = 2", "", "let y: i64 = x + U; return y / 2;", "-8", "-3"),
    ("argument_of_i64_is_signed", "u64 = 2", "fn half(a: i64) -> i64 { return a / 2; }\n", "return half(x + U);", "-8", "-3"),
    ("narrow_sum_wraps_before_the_parameter", "i32 = 2147483647", "", "return x + (U + 1);", "-8", "-2147483656"),
    ("bool_constant_beside_the_parameter", "bool = true", "", "return x + U;", "-8", ""),
];

#[test]
fn a_written_out_constant_has_the_value_of_the_same_text_in_a_function() {
    for (name, constant, extra, body, x, value) in WITNESSED {
        let text = body.replace('U', "V");
        let check = match value.is_empty() {
            true => String::new(),
            false => format!(" if w({x}) != {value} {{ return 3; }}"),
        };
        let main = format!(
            "import lib_k;\nconst V: {constant};\n{extra}fn w(x: i64) -> i64 {{ {text} }}\n\
             fn score() -> i64 {{ if lib_k.K != w({x}) {{ return 2; }}{check} return 1; }}"
        );
        let module = format!(
            "const U: {constant};\n{extra}fn h(x: i64) -> i64 {{ {body} }}\n\
             pub const K: i64 = h({x});\n"
        );
        assert_both(name, &main, &[("lib_k", module.as_str())], 1);
    }
}

#[test]
fn a_constant_that_can_be_given_has_the_value_of_its_module() {
    for (stem, main, modules, expected) in RIGHT {
        assert_both(stem, main, modules, *expected);
    }
}

#[test]
fn a_call_that_stays_and_would_reach_another_function_is_refused() {
    for (stem, main, modules, callee) in REFUSED {
        assert_refused(stem, main, modules, &["imported_constant_call", callee]);
    }
}

// The evaluator of `mindc test` does not run `abs`, `min` and `max` in a constant: these four
// ask the build only, one test each.

#[test]
fn min_beside_an_own_min() {
    let main = r#"import lib_m;
fn min(a: i64, b: i64) -> i64 { if a < b { return a; } return b; }
fn score() -> i64 { return lib_m.M + min(10, 20); }"#;
    let modules = [(
        "lib_m",
        r#"pub const M: i64 = min(3, 4);
"#,
    )];
    assert_build("min_beside_an_own_min", main, &modules, 13);
}

#[test]
fn min_beside_another_min() {
    let main = r#"import lib_m;
fn min(a: i64, b: i64) -> i64 { return a + b; }
fn score() -> i64 { return lib_m.M * 10 + min(1, 1); }"#;
    let modules = [(
        "lib_m",
        r#"pub const M: i64 = min(3, 4);
"#,
    )];
    assert_build("min_beside_another_min", main, &modules, 32);
}

#[test]
fn abs_beside_an_own_abs() {
    let main = r#"import lib_m;
fn abs(a: i64) -> i64 { if a < 0 { return 0 - a; } return a; }
fn score() -> i64 { return lib_m.M + abs(2); }"#;
    let modules = [(
        "lib_m",
        r#"pub const M: i64 = abs(-5);
"#,
    )];
    assert_build("abs_beside_an_own_abs", main, &modules, 7);
}

/// Refused in check and build by name. The forms that build: the rows of `RIGHT` with constants of
/// `i64` and with `twice` in the `export` list, and the test of `min` beside a constant of `i64`.
#[test]
#[rustfmt::skip]
fn a_narrow_constant_beside_a_call_and_a_hidden_name_are_refused() {
    let big = "import lib_k;\nfn score() -> i64 { return lib_k.BIG; }";
    let min = "import lib_k;\nfn min(a: i64, b: i64) -> i64 { return a + b; }\nfn score() -> i64 { return lib_k.BIG + min(0, 0); }";
    let twice = "import rates;\nimport other;\nfn score() -> i64 { return rates.BASE + rates.twice(1) + other.one(); }";
    let rates = "export { BASE }\npub fn twice(x: i64) -> i64 { let mut y: i64 = x; y = y * 2; return y; }\nconst BASE: i64 = twice(20);\n";
    let other = "pub fn one() -> i64 { return 1; }\nfn twice(x: i64) -> i64 { return x + 3; }\n";
    let message = "incompatible types in binary operation";
    let binary = ("E2001", message, message);
    let unsupported = ("E2001", "unsupported call to `min`", message);
    let message = "the module does not have it or does not export it";
    let hidden = ("E2002", message, message);
    let cases: [(&str, &str, Modules, (&str, &str, &str)); 3] = [
        ("narrow_after_a_call", big, &[("lib_k", "const X: i32 = 2000000000;\nfn four() -> i64 { return 4; }\npub const BIG: i64 = four() * X;\n")], binary),
        ("narrow_after_a_built_in", min, &[("lib_k", "const U: u8 = 200;\npub const BIG: i64 = min(3, 4) * U;\n")], unsupported),
        ("call_of_a_hidden_name", twice, &[("rates", rates), ("other", other)], hidden),
    ];
    for (stem, main, modules, (code, checked, built)) in cases {
        let (status, log) = check(&format!("{stem}_check"), main, modules);
        assert_eq!(status, 1, "{stem}: {log}");
        assert!(log.contains(&format!("[type_check::{code}]")) && log.contains(checked), "{stem}: {log}");
        assert_refused(stem, main, modules, &[&format!("[{code}]"), built]);
    }
}

#[test]
fn a_built_in_beside_an_import_that_gives_no_such_name() {
    let main = r#"import lib_m;
fn max(a: i64, b: i64) -> i64 { return a + b; }
fn score() -> i64 { return lib_m.M + max(0, 0); }"#;
    let modules = [
        (
            "lib_m",
            r#"import other;
pub const M: i64 = max(3, 4);
"#,
        ),
        ("other", "pub fn one() -> i64 { return 1; }\n"),
    ];
    assert_build("built_in_beside_an_import", main, &modules, 4);
}

#[test]
fn a_written_out_call_beside_a_constant_that_keeps_its_call() {
    let main = r#"import lib_m;
fn two(x: i64) -> i64 { return x + 100; }
fn score() -> i64 { return lib_m.A + two(0); }"#;
    let modules = [(
        "lib_m",
        r#"fn two(x: i64) -> i64 { return x * 2; }
fn up(x: i64) -> i64 { let mut y: i64 = x; y = y * 2; return y; }
const B: i64 = up(1);
pub const A: i64 = two(B);
"#,
    )];
    assert_build("written_out_beside_a_kept_call", main, &modules, 104);
}
