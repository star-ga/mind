// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An integer that is written where an `Option` has the payload type `f64` is read back as the
//! number it was: by a name, through a function of the module and through another module.
//! A float in that place is the right number or an error, never another number.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test integer_float_payload_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{Outcome, assert_both, build_outcome, can_build, eval_outcome};

#[test]
fn an_integer_that_a_name_holds_stays() {
    let main = "fn f(o: Option<f64>) -> i64 { match o { Some(x) => x as i64, None => 0 } }\n\
        fn three() -> Option<f64> { let o = Some(3); o }\n\
        fn score() -> i64 { let o = Some(4); return f(o) * 10 + f(three()); }";
    assert_both("integer_float_payload_name", main, &[], 43);
}

#[test]
fn an_integer_that_another_module_gives_or_takes_stays() {
    let lib = "pub fn three() -> Option<f64> { return Some(3); }\n\
        pub fn whole(o: Option<f64>) -> i64 {\n\
        match o { Some(v) => { return v as i64; }, None => { return 0; } } }";
    for (tag, main, want) in [
        (
            "given",
            "import lib_a;\nfn score() -> i64 {\n\
             match lib_a.three() { Some(v) => { return v as i64; }, None => { return 0; } } }",
            3,
        ),
        (
            "taken",
            "import lib_a;\nfn score() -> i64 { return lib_a.whole(Some(4)); }",
            4,
        ),
    ] {
        let stem = format!("integer_float_payload_{tag}");
        assert_both(&stem, main, &[("lib_a", lib)], want);
    }
}

#[test]
fn an_integer_is_counted_on_in_an_arm() {
    let main = "fn f() -> Option<f64> { return Some(3); }\n\
        fn g(o: Option<f64>) -> i64 {\n\
        match o { Some(v) => { return v + 1; }, None => { return 9; } } }\n\
        fn score() -> i64 { match f() { Some(v) => { return g(Some(v)); }, None => { return 9; } } }";
    assert_both("integer_float_payload_arm", main, &[], 4);
}

/// A float that is the payload itself: the right number, or an error with a name and no image.
/// Another number is a failure on either engine.
#[test]
fn a_float_payload_is_the_number_or_an_error() {
    for (tag, value, body) in [
        (
            "assigned",
            1,
            "fn got() -> i64 { let mut r = Err(3); r = Ok(1.5);\n\
             return match r { Ok(x) => x as i64, Err(e) => e }; }",
        ),
        (
            "borrowed",
            2,
            "fn pick(o: &Option<f64>) -> i64 { return o.unwrap() as i64; }\n\
             fn got() -> i64 { return pick(&Some(2.5)); }",
        ),
        (
            "in_a_list",
            2,
            "import std.vec;\n\
             fn got() -> i64 { let v: Vec<Option<f64>> = vec_new(); let w = vec_push(v, Some(2.5));\n\
             return match vec_get(w, 0) { Some(x) => x as i64, None => 0 }; }",
        ),
        (
            "taken_along",
            3,
            "fn got() -> i64 { let o: Option<f64> = Some(2.5);\n\
             let g = |o; k: i64| -> i64 { match o { Some(x) => x as i64 + k, None => 0 } };\n\
             return g(1); }",
        ),
        (
            "of_two_kinds",
            5,
            "fn pick(k: i64) -> i64 { let o = if k > 0 { Some(1.5) } else { Some(k) };\n\
             return match o { Some(x) => x as i64, None => 0 }; }\n\
             fn got() -> i64 { return pick(0 - 4) + 9; }",
        ),
    ] {
        let main = format!(
            "{body}\nfn score() -> i64 {{ if got() == {value} {{ return 1; }} return 0; }}"
        );
        let stem = format!("float_payload_{tag}");
        let mut answers = vec![("mindc test", eval_outcome(&stem, &main, &[]))];
        if can_build() {
            answers.push(("build", build_outcome(&stem, &main, &[])));
        }
        for (engine, answer) in answers {
            match answer {
                Outcome::Score(1) | Outcome::Refused(_) => {}
                Outcome::Score(n) => panic!("{tag}: {engine}: another number, score {n}"),
                Outcome::Crash(log) => panic!("{tag}: {engine}: no named error:\n{log}"),
            }
        }
    }
}
