// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2001: the result of a method, of a generic function or of `unwrap` fits its place as the
//! result of a plain function does.
//!
//! Mutants that turn these tests red: `function` in `stored/generic.rs` returns `None` (the
//! methods), `instance` returns `ret` (the generic functions), `Ty::payload` or `sum` gives no type
//! (the payloads), `Stores::method` judges no argument (the arguments),
//! `Typer::let_stmt` reads no `high` (the high number).

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{assert_both, assert_build};
use libmind::{eval, parser, type_checker};

/// The type of a value and the places that do not hold each value of it.
const PAIRS: [(&str, &[&str]); 3] = [
    ("u32", &["i8", "u8", "i16", "i32"]),
    ("u64", &["i8", "u8", "i16", "i32", "u32", "i64"]),
    ("i32", &["i8", "u8", "i16", "u32"]),
];

const CALLS: [&str; 10] = [
    "plain(x)",
    "s.big()",
    "s.low()",
    "n.s.big()",
    "same(x)",
    "same(s.big())",
    "same(same(x))",
    "opt(x).unwrap_or(1)",
    "opt(x).unwrap()",
    "Some(x).unwrap()",
];

const PLACES: [&str; 6] = [
    "let a: P = @;",
    "let mut a: P = 1; a = @;",
    "take(@);",
    "let h = H { a: @ };",
    "let a: [P; 2] = [@, 1];",
    "let mut a: [P; 2] = [1, 1]; a[0] = @;",
];

fn program(from: &str, place: &str, body: &str, result: &str) -> String {
    let text = "struct S { a: F }\nstruct N { s: S }\nstruct H { a: P }\n\
        trait Big { fn big(self) -> F }\nimpl Big for S { fn big(self) -> F { return self.a; } }\n\
        fn s_low(s: S) -> F { return s.a; }\nfn s_add(s: S, k: P) -> i64 { return 1; }\n\
        fn plain(x: F) -> F { return x; }\nfn same<T>(x: T) -> T { return x; }\n\
        fn opt(x: F) -> Option<F> { return Some(x); }\nfn take(v: P) -> i64 { return 1; }\n";
    let text = text
        .replace('F', from)
        .replace("P }", &format!("{place} }}"));
    let text = text.replace(": P)", &format!(": {place})"));
    let body = body.replace(": P", &format!(": {place}"));
    let body = body.replace("[P;", &format!("[{place};"));
    format!(
        "{text}fn go(x: {from}, s: S, n: N, w: i64) -> {result} {{\n    {body}\n    return 1;\n}}\n"
    )
}

fn codes(source: &str) -> Vec<String> {
    let mut module = parser::parse(source).unwrap_or_else(|e| panic!("{source}: {e:?}"));
    let refused = eval::desugar_traits(&mut module, source, None);
    assert!(refused.is_empty(), "{source}: {refused:?}");
    type_checker::check_module_types(&module, source, &Default::default())
        .into_iter()
        .map(|found| found.code.to_string())
        .collect()
}

/// The places of the same width and the other sign: a warning, no refusal.
const SAME: [(&str, &str); 3] = [("u32", "i32"), ("u64", "i64"), ("i32", "u32")];

/// One report, a refusal or for `SAME` a warning. A variable of 32 bits had one before this rule: E2004 for each result of 64 bits or of
/// a type that it does not know.
fn refused(source: &str, from: &str, place: &str) -> bool {
    let want = if SAME.contains(&(from, place)) {
        "sign_change"
    } else {
        "E2001"
    };
    matches!(&codes(source)[..], [one] if one == want || one == "E2004" && source.contains("32 = "))
}

#[test]
fn the_result_of_each_call_fits_its_place() {
    for (from, places) in PAIRS {
        for place in places {
            for call in CALLS {
                for form in PLACES {
                    let wide = program(from, place, &form.replace('@', call), "i64");
                    assert!(refused(&wide, from, place), "{wide}: {:?}", codes(&wide));
                    let cast = form.replace('@', &format!("{call} as {place}"));
                    let cast = program(from, place, &cast, "i64");
                    assert!(codes(&cast).is_empty(), "{cast}: {:?}", codes(&cast));
                }
                let wide = program(from, place, &format!("return {call};"), place);
                assert!(refused(&wide, from, place), "{wide}: {:?}", codes(&wide));
                let same = program(from, place, &format!("return {call};"), from);
                assert!(codes(&same).is_empty(), "{same}: {:?}", codes(&same));
            }
        }
    }
}

/// A literal gives a type parameter `i64`, as it gives a variable; a payload of it takes the type
/// of its place.
#[test]
fn an_argument_and_a_literal_are_judged() {
    for (body, fits) in [
        ("s.add(w);", false),
        ("s.add(w as i8);", true),
        ("plain(opt(x).unwrap_or(w));", false),
        ("plain(opt(x).unwrap_or(7));", true),
        ("let a: i8 = same(300);", false),
        ("let a: i64 = same(300);", true),
        ("let a: u8 = Some(5).unwrap();", true),
        ("let o = Some(x); let a: i8 = o.unwrap();", false),
        (
            "let r: Result<F, i64> = Ok(x); let a: i8 = r.unwrap();",
            false,
        ),
        ("let q = same(s); let a: i8 = q.big();", false),
        ("let q = same(s); let a: F = q.a;", true),
    ] {
        let source = program(
            "u32",
            "i8",
            &body.replace(": F", ": u32").replace("<F", "<u32"),
            "i64",
        );
        let want: &[&str] = if fits { &[] } else { &["E2001"] };
        assert_eq!(codes(&source), want, "{source}");
    }
}

/// With the cast each form gives the low bits with the sign of the place. The lowering refuses a
/// generic call inside of another one, and `mindc test` runs no trait: there the method of the
/// trait is the plain function that the trait makes of it.
#[test]
fn a_cast_result_has_the_sign_of_its_place() {
    let (mut functions, mut rows) = (String::new(), String::new());
    for (at, call) in CALLS
        .iter()
        .filter(|call| !call.starts_with("same(s"))
        .enumerate()
    {
        functions.push_str(&format!(
            "fn go_{at}(x: u32, s: S, n: N) -> i64 {{ let a: i8 = {call} as i8; return a as i64; }}\n"
        ));
        rows.push_str(&format!(
            "    if go_{at}(x, s, n) != 0 - 56 {{ return {}; }}\n",
            10 + at
        ));
    }
    let text = program("u32", "i8", "", "i64");
    let main = format!(
        "{text}{functions}fn score() -> i64 {{\n    let x: u32 = 200;\n    let s = S {{ a: 200 }};\n    \
         let n = N {{ s: s }};\n{rows}    return 1;\n}}"
    );
    assert_build("calls_cast_trait", &main, &[], 1);
    let start = main.find("trait Big").expect("the trait");
    let end = main.find("fn s_low").expect("the first function");
    let plain = "fn s_big(s: S) -> u32 { return s.a; }\n";
    let main = format!("{}{plain}{}", &main[..start], &main[end..]);
    assert_both("calls_cast", &main, &[], 1);
}

/// A variable or a tuple part of a literal above `i64::MAX` is a `u64`, so each operation reads no
/// sign.
#[test]
fn a_high_number_without_a_type_is_unsigned() {
    let main = "fn score() -> i64 {\n    let v = 9223372036854775810;\n    let y: u64 = v;\n    \
                let half: u64 = v / 2;\n    let t = (9223372036854775810, 1);\n    let z: u64 = t.0;\n    \
                let mut ok: i64 = 0;\n    if y / 2 == 4611686018427387905 { ok = ok + 1; }\n    \
                if half == 4611686018427387905 { ok = ok + 2; }\n    if v > 5 { ok = ok + 4; }\n    \
                if v % 1000 == 810 { ok = ok + 8; }\n    if z / 2 == 4611686018427387905 { ok = ok + 16; }\n    \
                if t.0 / 2 == 4611686018427387905 { ok = ok + 32; }\n    \
                let (p, q) = (9223372036854775810, 1);\n    if p / 2 == half { ok = ok + 64; }\n    \
                let s = (0 - 4, 1);\n    if s.0 / 2 != 0 - 2 { return 0; }\n    \
                return ok;\n}";
    assert_both("sign_high", main, &[], 127);
}
