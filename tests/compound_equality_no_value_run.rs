// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `==` and `!=` on the result of a function that gives no value.
//!
//! The function declares no result, and no path through its last statement gives a value. The MLIR
//! build then gives 0 or the last number, and `mindc test` the value of the last statement, so
//! `w(1) == w(2)` was true in one and false in the other. Beside a value of another type such a
//! result is E2005, and two of them are E2038. Each refusal stands beside the program that stays.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test compound_equality_no_value_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{
    assert_both, assert_build, assert_no_value, assert_refused, assert_wrong_program, check,
    eval_passes,
};

/// `g`, `e`, `m` and `z` end in an `if` or a `match` whose arms are statements, `j` in one whose
/// arms are calls; `half` and `early` give a value on one path, and `both` and `pick` on each path.
const DECLS: &str = "enum H { U, W }\nstruct Q { f: () }\n\
    fn yes(b: bool) -> i64 { if b { return 7; } return 8; }\n\
    fn num(n: i64) -> i64 { return n; }\n\
    fn w(n: i64) { let x: i64 = n; }\n\
    fn a(n: i64) { let mut i: i64 = 0; i = n; }\n\
    fn l(n: i64) { let mut i: i64 = 0; while i < n { i = i + 1; } }\n\
    fn c(n: i64) { w(n); }\n\
    fn d(n: i64) -> () { let x: i64 = n; }\n\
    fn j(n: i64) { if n > 0 { w(n); } else { w(0); } }\n\
    fn g(n: i64) { if n > 0 { let x: i64 = n; } }\n\
    fn e(n: i64) { if n > 0 { let x: i64 = 5; } else { let y: i64 = 6; } }\n\
    fn m(n: i64) { match n { 0 => { let x: i64 = 1; }, _ => { let x: i64 = 2; }, } }\n\
    fn z(n: i64) { g(n); }\n\
    fn half(n: i64) { if n > 0 { n } }\n\
    fn early(n: i64) { if n > 0 { return 5; } let x: i64 = n; }\n\
    fn tag(n: i64) { if n > 0 { return H::U; } let x: i64 = n; }\n\
    fn arm(n: i64) { if n > 0 { H::U } }\n\
    fn both(n: i64) { if n > 0 { 5 } else { 6 } }\n\
    fn pick(n: i64) { match n { 0 => 5, _ => 6, } }\n\
    fn units(a: (), b: ()) -> i64 { return yes(a == b); }\n";

fn score(lets: &str, value: &str) -> String {
    format!("{DECLS}fn score() -> i64 {{ {lets} return yes({value}); }}\n")
}

/// The functions that end in a statement or in a call, and those that end in an `if` or a `match`.
const PLAIN: [&str; 6] = ["w", "a", "l", "c", "d", "j"];
const BRANCH: [&str; 4] = ["g", "e", "m", "z"];

#[test]
fn a_result_without_a_value_is_no_number() {
    for name in PLAIN.iter().chain(&BRANCH) {
        for (at, value) in ["(1) == 1", "(0) == 0", "(3) != num(3)", "(1) == H::U"]
            .iter()
            .enumerate()
        {
            let main = score("", &format!("{name}{value}"));
            assert_wrong_program(&format!("eq_void_{name}_{at}"), &main, &[], "E2005");
        }
        let main = score("", &format!("{name}(1) == (1, 2)"));
        let text = "`==` does not take a value of unit";
        assert_refused(&format!("eq_void_{name}_text"), &main, &[], &[text]);
    }
    for (at, (lets, code)) in [
        ("let x = { let q: i64 = 0; };", "E2005"),
        (
            "let k: i64 = 1; let x = if k > 0 { let q: i64 = 0; };",
            "E2001",
        ),
        (
            "let k: i64 = 1; let x = if k > 0 { w(0) } else { w(1) };",
            "E2005",
        ),
    ]
    .iter()
    .enumerate()
    {
        let main = score(lets, "x == 0");
        assert_wrong_program(&format!("eq_void_value_{at}"), &main, &[], code);
    }
}

#[test]
fn two_results_without_a_value_do_not_compare() {
    for name in PLAIN.iter().chain(&BRANCH) {
        for (at, symbol) in ["==", "!="].iter().enumerate() {
            let main = score("", &format!("{name}(1) {symbol} {name}(2)"));
            let stem = format!("eq_two_void_{name}_{at}");
            assert_wrong_program(&stem, &main, &[], "E2038");
            let text = format!("`{symbol}` compares the results of two functions without a value");
            assert_refused(&stem, &main, &[], &[&text]);
        }
    }
    for (at, (lets, value)) in [
        ("let x = w(1); let y = w(2);", "x == y"),
        ("let x: () = w(1); let y: () = w(2);", "x == y"),
        ("let mut x = w(1); x = w(2);", "x == w(3)"),
        (
            "let x = Q { f: w(1) }; let y = Q { f: w(2) };",
            "x.f == y.f",
        ),
        ("", "g(1) == w(2)"),
        ("", "half(0) == half(1)"),
        ("", "early(0) == early(0 - 3)"),
        ("", "tag(0) == tag(0 - 3)"),
    ]
    .iter()
    .enumerate()
    {
        let main = score(lets, value);
        assert_wrong_program(&format!("eq_two_void_{at}"), &main, &[], "E2038");
    }
    let main = format!("{DECLS}fn score() -> i64 {{ return units(w(1), w(2)); }}\n");
    assert_wrong_program("eq_two_void_places", &main, &[], "E2038");
}

/// A block that ends in the call of a function without a value is a unit. One that ends in another
/// statement gives the last number in the build: `{ i = 5; } == { i = 6; }` was false.
#[test]
fn two_blocks_that_end_in_a_call_are_two_units() {
    for (at, (lets, value)) in [
        ("", "{ w(1); } == { w(2); }"),
        ("", "{ d(1); } == { print(2); }"),
        ("", "!({ w(1); } != { w(2); })"),
        ("", "{ w(1); } == ()"),
        ("let x = { w(1); }; let y = { print(2); };", "x == y"),
        ("let mut x = { w(1); }; x = { w(2); };", "x == { w(3); }"),
    ]
    .iter()
    .enumerate()
    {
        assert_build(&format!("eq_block_unit_{at}"), &score(lets, value), &[], 7);
    }
    for (at, value) in [
        "{ i = 5; } == { i = 6; }",
        "{ let q: i64 = 5; } == { let q: i64 = 6; }",
        "{ g(1); } == { g(2); }",
        "{ w(1); } == { i = 6; }",
    ]
    .iter()
    .enumerate()
    {
        let main = score("let mut i: i64 = 1;", value);
        assert_wrong_program(&format!("eq_block_number_{at}"), &main, &[], "E2038");
    }
}

/// `return;` gives no value either. The build has no such function, and the refusal comes first.
#[test]
fn an_empty_return_gives_no_value() {
    let decls = "fn r(n: i64) { if n == 0 { return; } r(n - 1); }\n\
        fn s(n: i64) { if n > 0 { return; } else { return; } }\n";
    for (at, (value, code)) in [
        ("r(3) == 0", "E2005"),
        ("s(1) == 0", "E2005"),
        ("r(1) == r(2)", "E2038"),
        ("s(1) != s(2)", "E2038"),
    ]
    .iter()
    .enumerate()
    {
        let main = format!("{decls}{}", score("", value));
        assert_wrong_program(&format!("eq_void_return_{at}"), &main, &[], code);
    }
}

/// The build gives a function that ends in a statement or in a call a unit. For one that ends in an
/// `if` or a `match` with statements it gives a number, so `g(1) == ()` was false.
#[test]
fn a_written_unit_beside_a_result_without_a_value() {
    for name in PLAIN {
        let main = score("", &format!("{name}(1) == ()"));
        assert_build(&format!("eq_void_unit_{name}"), &main, &[], 7);
    }
    let main = score("let x: () = w(1);", "x == ()");
    assert_build("eq_void_unit_let", &main, &[], 7);
    let main = format!("{DECLS}fn score() -> i64 {{ return units((), ()); }}\n");
    assert_build("eq_void_unit_places", &main, &[], 7);
    for name in BRANCH {
        let main = score("", &format!("{name}(1) == ()"));
        assert_wrong_program(&format!("eq_no_void_unit_{name}"), &main, &[], "E2005");
    }
}

/// A path with a value keeps the comparison with a number.
#[test]
fn a_function_without_a_declared_result_that_gives_a_value_compares() {
    for (at, value) in [
        "both(1) == 5",
        "both(1) == both(2)",
        "pick(0) == num(5)",
        "half(3) == num(3)",
        "early(1) == 5",
        "tag(1) == H::U",
        "tag(1) != H::W",
        "arm(1) == H::U",
    ]
    .iter()
    .enumerate()
    {
        assert_both(&format!("eq_void_right_{at}"), &score("", value), &[], 7);
    }
    // Both paths of the `if` give a value: these are the right forms of the refused ones below.
    for (stem, decl, value) in [
        (
            "half",
            "fn h2(n: i64) { if n > 0 { n } else { 0 } }",
            "h2(3) == num(3)",
        ),
        (
            "arm",
            "fn a2(n: i64) { if n > 0 { H::U } else { H::W } }",
            "a2(1) == H::U",
        ),
    ] {
        let main = format!("{decl}\n{}", score("", value));
        assert_both(&format!("eq_void_right_{stem}"), &main, &[], 7);
    }
    let lets = "let k: i64 = 1; let x = if k > 0 { 5 } else { 6 }; \
        let y = if k > 0 { 5 } else { 6 };";
    assert_both("eq_void_right_if", &score(lets, "x == y"), &[], 7);
    let lets = "let k: i64 = 1; let x = if k > 0 { H::U } else { H::W }; \
        let y = if k > 0 { H::U } else { H::W };";
    let main = score(lets, "(x == y) && (x == H::U) && (y == H::U)");
    assert_both("eq_void_right_enum", &main, &[], 7);
    let lets = "let k: i64 = 1; let x = if k > 0 { 5 }; let y = if k > 0 { 5 };";
    assert_wrong_program("eq_void_no_else", &score(lets, "x == y"), &[], "E2001");
    let lets =
        "let k: i64 = 1; let x = if k > 0 { H::U }; let y = if k > 0 { H::U } else { w(1) };";
    let main = score(lets, "(x == y) && (x == H::U) && (y == H::U)");
    assert_wrong_program("eq_void_no_else_enum", &main, &[], "E2001");
    // It stays an enum: a number has no variant for the pattern.
    let lets = "let t = tag(1); let r = match t { H::U => 5, _ => 6, };";
    assert_both("eq_void_right_match", &score(lets, "r == 5"), &[], 7);
    let main = score("let mut x = w(1); x = 5;", "x == 5");
    assert_both("eq_void_right_assigned", &main, &[], 7);
}

/// A function with a value on one of its ways gives it there, with a warning at the call.
/// An `if` without `else` is no value, also where the condition is true, and an `if` with one
/// branch of no value is none either: with a false condition no line of the program gives one.
#[test]
fn a_value_of_one_path_does_not_compare_with_a_number() {
    for (at, value) in ["half(3) == num(3)", "arm(1) == H::U"].iter().enumerate() {
        let (stem, main) = (format!("eq_one_path_{at}"), score("", value));
        let (status, log) = check(&stem, &main, &[]);
        assert!(
            status == 0 && log.contains("may give no value here"),
            "{log}"
        );
        assert_both(&stem, &main, &[], 7);
    }
    for (at, (lets, value)) in [
        ("let x = if k > 0 { 5 };", "x == 5"),
        ("let x = if k > 0 { H::U };", "x == H::U"),
        ("let x = if k > 0 { H::U } else { w(1) };", "x == H::U"),
    ]
    .iter()
    .enumerate()
    {
        let main = score(&format!("let k: i64 = 1; {lets}"), value);
        assert_no_value(&format!("eq_one_path_let_{at}"), &main, &[]);
    }
}

/// A type parameter takes what the call gives it. The build has no such call: `mindc test` runs it.
#[test]
fn a_type_parameter_does_not_lose_that_there_is_no_value() {
    let program = |body: &str, calls: &str| {
        // The build refuses the comparison of `p`, also where nothing calls it.
        let two = match calls.starts_with("p(") {
            true => "fn p<T>(t: T, v: T) -> i64 { return yes(t == v); }\n",
            false => "",
        };
        format!(
            "{DECLS}fn f<T>(t: T) -> i64 {{ {body} }}\n{two}\
             fn score() -> i64 {{ return {calls}; }}\n"
        )
    };
    let one = "return yes(t == 1);";
    for (at, (calls, code)) in [
        ("f(w(1))", "E2005"),
        ("f(g(1))", "E2005"),
        ("f(w(1)) + f(1)", "E2005"),
        ("p(w(1), w(2))", "E2038"),
    ]
    .iter()
    .enumerate()
    {
        let main = program(one, calls);
        assert_wrong_program(&format!("eq_void_type_{at}"), &main, &[], code);
    }
    // No call says what the operands of `p` are, so its `==` stays unknown.
    let p = "fn p<T>(t: T, v: T) -> i64 { return yes(t == v); }\n";
    let main = format!("{p}{}", program(one, "f(1) + f(2)"));
    assert_wrong_program("eq_void_type_uncalled", &main, &[], "E2038");
    let main = program("return yes(t == ());", "f(w(1)) + f(1)");
    assert_wrong_program("eq_void_type_unit", &main, &[], "E2005");
    assert_both("eq_void_type_one", &program(one, "f(1) + f(2)"), &[], 15);
    let arms = "return match t { H::U => 7, _ => 8, };";
    let main = program(arms, "f(H::U) + f(w(1))");
    let (ok, log) = eval_passes("eq_void_type_match", &main, &[], 15);
    assert!(ok, "{log}");
    assert!(!eval_passes("eq_void_type_match_no", &main, &[], 16).0);
}

/// The same for the functions of another module, also through a function of this one. A call that
/// may end the program does not change the type of the other arms.
#[test]
fn a_function_of_another_module_without_a_value() {
    let lib = "pub fn lw(n: i64) { let x: i64 = n; }\n\
        pub fn lg(n: i64) { if n > 0 { let x: i64 = n; } }\n\
        pub fn ld(n: i64) -> () { let x: i64 = n; }\n\
        pub fn lb(n: i64) { if n > 0 { 5 } else { 6 } }\n";
    let own = "fn cl(n: i64) { lib_v.lw(n); }\n\
        fn ci(n: i64) { if n > 0 { lib_v.lw(n); } else { lib_v.lw(0); } }\n";
    let main = |lets: &str, value: &str| format!("use lib_v;\n{own}{}", score(lets, value));
    for (at, (value, code)) in [
        ("lib_v.lw(1) == lib_v.lw(2)", "E2038"),
        ("lib_v.lg(1) == lib_v.lg(2)", "E2038"),
        ("lib_v.ld(1) == lib_v.ld(2)", "E2038"),
        ("lib_v.lw(1) != w(2)", "E2038"),
        ("cl(1) == cl(2)", "E2038"),
        ("lib_v.lw(1) == 1", "E2005"),
        ("lib_v.lg(3) == 3", "E2005"),
        ("cl(1) == 1", "E2005"),
        ("ci(1) == 1", "E2005"),
    ]
    .iter()
    .enumerate()
    {
        let stem = format!("eq_void_of_{at}");
        assert_wrong_program(&stem, &main("", value), &[("lib_v", lib)], code);
    }
    for (at, value) in ["lib_v.lw(1) == ()", "cl(1) == ()"].iter().enumerate() {
        let stem = format!("eq_void_of_unit_{at}");
        assert_build(&stem, &main("", value), &[("lib_v", lib)], 7);
    }
    let right = main("", "lib_v.lb(1) == 5");
    assert_both("eq_void_of_right", &right, &[("lib_v", lib)], 7);
    let lets = "let o: Option<i64> = Some(7); \
        let h = match o { Option::Some(v) => H::U, Option::None => lib_v.lw(1), };";
    let arms = main(lets, "h == H::U");
    assert_build("eq_void_of_arm", &arms, &[("lib_v", lib)], 7);
}

/// A function declared `-> ()` that gives a number on each way: its caller reads it, as 0.10.6 does.
/// It is no tuple at a place of a number. The refusal is for a later release.
#[test]
fn the_number_of_a_function_declared_unit_is_still_read() {
    let score = |g: &str| format!("fn score() -> i64 {{ let b: i64 = {g}; return b; }}\n");
    for (stem, body) in [
        ("return", "return 7"),
        ("tail", "7"),
        ("semicolon", "7;"),
        ("ways", "if n > 3 { return 8; } return 7;"),
        ("branches", "if n > 3 { return 8; } else { return 7; }"),
        ("loop", "while true { return 7; }"),
        ("call", "return s();"),
    ] {
        let g = format!("fn s() -> () {{ return 7; }}\nfn g(n: i64) -> () {{ {body} }}\n");
        let main = format!("{g}{}", score("g(1)"));
        assert_build(&format!("unit_int_{stem}"), &main, &[], 7);
    }
    let lib = "pub fn g() -> () { return 7; }\n";
    let main = format!("use lib_v;\n{}", score("lib_v.g()"));
    assert_build("unit_int_import", &main, &[("lib_v", lib)], 7);
    let main = "fn g() -> () { return 3 }\nfn num(n: i64) -> i64 { return n; }\n\
        fn score() -> i64 { return num(g()) + g() + 1; }\n";
    assert_build("unit_int_operator", main, &[], 7);
}

/// With a way that gives nothing, 0.10.6 read a 0 that no line of the program gives.
#[test]
fn a_function_declared_unit_that_gives_nothing_on_a_way_is_no_number() {
    for (stem, body) in [
        ("empty", ""),
        ("let", "let x: i64 = n;"),
        ("one_way", "if n > 3 { return 7; }"),
        ("call", "return e();"),
        ("tail_call", "e()"),
    ] {
        let main = format!(
            "fn e() -> () {{ }}\nfn g(n: i64) -> () {{ {body} }}\n\
             fn score() -> i64 {{ let b: i64 = g(1); return b; }}\n"
        );
        assert_wrong_program(&format!("unit_none_{stem}"), &main, &[], "E2001");
    }
    let lib = "fn e() -> () { }\npub fn g() -> () { return e(); }\n";
    let main = "use lib_v;\nfn score() -> i64 { let b: i64 = lib_v.g(); return b; }\n";
    assert_wrong_program("unit_none_import", main, &[("lib_v", lib)], "E2001");
}
