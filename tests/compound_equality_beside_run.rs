// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The right programs beside the refusals of `==` and `!=` by parts, and the values that no longer
//! have the type that their place declares.
//!
//! A refusal that goes too far stops a program that was right in 0.10.6, so each one here stands
//! beside the program that must stay. `compound_equality_refusals_run` holds the other refusals.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test compound_equality_beside_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{
    assert_both_true, assert_build, assert_no_value, assert_wrong_program, eval_passes,
};

const DECLS: &str = "struct P { x: i64 }\nenum H { U, W }\nenum I { X, Y }\nfn u() { let x: i64 = 1; }\n\
    fn yes(b: bool) -> i64 { if b { return 7; } return 8; }\n";

/// Two values of one struct without fields are always equal, on each route, and none is less. A
/// struct with a field and two structs without fields stay refused: they compare addresses.
#[test]
fn two_values_of_a_struct_without_fields_are_equal() {
    let decls = "struct E { }\nstruct F { }\nstruct P { x: i64 }\n\
        fn made() -> E { return E { }; }\nfn same(a: E, b: E) -> bool { return a == b; }\n";
    let program = |body: &str| format!("{decls}fn score() -> i64 {{ {body} }}\n");
    for (stem, body) in [
        (
            "literal",
            "let e = E { }; if e == (E { }) { return 1; } return 0;",
        ),
        (
            "unequal",
            "let e = E { }; let f = E { }; if e != f { return 0; } return 1;",
        ),
        (
            "parameters",
            "if same(E { }, made()) { return 1; } return 0;",
        ),
        ("results", "if made() == made() { return 1; } return 0;"),
    ] {
        assert_both_true(&format!("eq_fieldless_{stem}"), &program(body), &[]);
    }
    // `mindc test` has no order of two records.
    let less = program("let e = E { }; if e < made() { return 0; } return 1;");
    assert_build("eq_fieldless_order", &less, &[], 1);
    for (stem, body) in [
        (
            "field",
            "let p = P { x: 1 }; if p == (P { x: 1 }) { return 1; } return 0;",
        ),
        (
            "two_structs",
            "let e = E { }; if e == (F { }) { return 1; } return 0;",
        ),
    ] {
        assert_wrong_program(
            &format!("eq_no_fieldless_{stem}"),
            &program(body),
            &[],
            "E2005",
        );
    }
}

/// The refusal looks at whose value it is and not at its type: `h` is declared `H`, and it is no
/// value of `T` when some call gives `T` an `H` too. The build has no function with an argument of
/// a type parameter that is an enum: `mindc test` runs it.
#[test]
fn a_value_of_a_declared_type_compares_beside_a_type_parameter() {
    let with_h = "fn f<T>(t: T, h: H) -> i64 { return yes(h == H::U); }\n";
    for (stem, decls, calls, value) in [
        ("enum_text", with_h, "f(H::U, H::U) + f(\"a\", H::W)", 15),
        ("enum_number", with_h, "f(H::U, H::U) + f(5, H::W)", 15),
        (
            "struct_text",
            with_h,
            "f(P { x: 1 }, H::U) + f(\"a\", H::W)",
            15,
        ),
        (
            "not_equal",
            "fn f<T>(t: T, h: H) -> i64 { return yes(h != H::U); }\n",
            "f(H::U, H::U) + f(\"a\", H::U)",
            16,
        ),
        (
            "forward",
            "fn g<T>(t: T, h: H) -> i64 { return yes(h == H::U); }\n\
             fn f<T>(t: T, h: H) -> i64 { return g(t, h); }\n",
            "f(H::U, H::U) + f(\"a\", H::W)",
            15,
        ),
        (
            "locals",
            "fn f<T>(t: T) -> i64 { let a = H::U; let b: H = H::U; return yes(a == b); }\n",
            "f(H::U) + f(\"a\")",
            14,
        ),
        (
            "loop",
            "fn f<T>(t: T, h: H) -> i64 { let mut n: i64 = 0; \
             for i in 0..7 { if h == H::W { n = n + 1; } } return n; }\n",
            "f(H::U, H::W) + f(\"a\", H::W)",
            14,
        ),
        (
            "option",
            "fn f<T>(t: T, o: Option<i64>) -> i64 { return yes(o == Some(5)); }\n",
            "f(H::U, Some(5)) + f(\"a\", None)",
            15,
        ),
        (
            "tuple",
            "fn f<T>(t: T, o: (i64, i64)) -> i64 { return yes(o == (1, 2)); }\n",
            "f((1, 2), (1, 2)) + f(\"a\", (1, 3))",
            15,
        ),
        (
            "two_enums",
            "fn f<T>(t: T) -> i64 { return yes(t == H::U); }\n",
            "f(H::U) + f(I::X)",
            15,
        ),
        (
            "two_enums_ne",
            "fn f<T>(t: T) -> i64 { return yes(t != H::U); }\n",
            "f(H::U) + f(I::X)",
            15,
        ),
    ] {
        let main = format!("{DECLS}{decls}fn score() -> i64 {{ return {calls}; }}\n");
        let (stem, control) = (format!("eq_beside_{stem}"), format!("eq_beside_{stem}_no"));
        let (ok, log) = eval_passes(&stem, &main, &[], value);
        assert!(ok, "{stem}\n{log}");
        assert!(!eval_passes(&control, &main, &[], value + 1).0, "{stem}");
    }
}

/// Around the function `f<T>` whose calls give `T` two enums.
const TWO: &str = "fn g<T>(t: T) -> i64 { return yes(t == H::U); }\n\
    fn id<T>(t: T) -> T { return t; }\nfn n(x: i64) -> i64 { return x; }\n\
    fn h(x: H) -> i64 { return 1; }\n";

fn of_two_enums(body: &str) -> String {
    let calls = "fn score() -> i64 { return f(H::U) + f(I::X); }";
    format!("{DECLS}{TWO}fn f<T>(t: T) -> i64 {{ {body} }}\n{calls}\n")
}

/// A value of one of two enums is a variant or it is not: `mindc test` runs it.
#[test]
fn a_value_of_one_of_two_enums_compares_with_a_variant() {
    for (stem, body) in [
        ("let", "let q = t; return yes(q == H::U);"),
        ("typed", "let q: T = t; return yes(q == H::U);"),
        ("left", "return yes(H::U == t);"),
        ("forward", "return g(t);"),
        ("id", "let q = id(t); return yes(q == H::U);"),
        ("match", "return match t { H::U => 7, _ => 8, };"),
        (
            "join",
            "let q = if t == H::W { H::U } else { t }; return yes(q == H::U);",
        ),
        (
            "assign",
            "let mut q = t; if q == H::U { q = H::U; } return yes(q == H::U);",
        ),
        ("part", "let p = (t, 1); return yes(p.0 == H::U);"),
        ("element", "let a = [t]; return yes(a[0] == H::U);"),
    ] {
        let (main, stem) = (of_two_enums(body), format!("eq_enums_{stem}"));
        let (ok, log) = eval_passes(&stem, &main, &[], 15);
        assert!(ok, "{stem}\n{log}");
        assert!(!eval_passes(&stem, &main, &[], 16).0, "{stem}");
    }
}

/// It is no number, no `bool` and no value of one of the enums: nothing else takes it.
#[test]
fn a_value_of_one_of_two_enums_has_no_other_operator_and_no_other_place() {
    for (stem, body, code) in [
        ("add", "return t + 1;", "E2005"),
        ("minus", "return -t;", "E2005"),
        ("less", "return yes(t < 1);", "E2005"),
        ("order", "return yes(t < t);", "E2005"),
        ("and", "return yes(t && true);", "E2005"),
        ("not", "return yes(!t);", "E2005"),
        ("number", "return yes(t == 5);", "E2005"),
        ("text", "return yes(t == \"a\");", "E2005"),
        ("itself", "return yes(t == t);", "E2005"),
        ("inside", "return yes((t, 1) == (H::U, 1));", "E2005"),
        ("index", "let a = [5, 6]; return a[t];", "E2005"),
        ("cast", "return t as i64;", "E2016"),
        ("if", "if t { return 7; } return 8;", "E2001"),
        ("while", "while t { return 7; } return 8;", "E2001"),
        ("assert", "assert t, \"t\"; return 7;", "E2001"),
        ("let", "let n: i64 = t; return n;", "E2001"),
        ("tuple", "let q: (i64, i64) = (t, 1); return q.0;", "E2001"),
        ("argument", "return n(t);", "E2001"),
        ("enum", "return h(t);", "E2001"),
        ("result", "return t;", "E2001"),
        ("field", "let q = P { x: t }; return q.x;", "E2001"),
        (
            "field_assign",
            "let mut q = P { x: 0 }; q.x = t; return q.x;",
            "E2001",
        ),
        ("pattern", "return match t { 0 => 7, _ => 8, };", "E2001"),
        // The arms of one `match` name the variants of one enum: no build ever took two.
        (
            "match_both",
            "return match t { H::U => 7, I::X => 8, _ => 1, };",
            "E2008",
        ),
    ] {
        assert_wrong_program(
            &format!("eq_no_enums_{stem}"),
            &of_two_enums(body),
            &[],
            code,
        );
    }
}

/// Unit is no part of a value that compares, and two units alone are equal in the build. Two results
/// without a value do not compare: see `compound_equality_no_value_run`.
#[test]
fn two_units_compare() {
    for (at, value) in ["() == ()", "!(() != ())", "u() == ()", "a == ()"]
        .iter()
        .enumerate()
    {
        let main = format!("{DECLS}fn score() -> i64 {{ let a: () = (); return yes({value}); }}\n");
        assert_build(&format!("eq_unit_{at}"), &main, &[], 7);
    }
    // `mindc test` has no value of a written unit to compare: it stops with a message.
    let main = format!("{DECLS}fn score() -> i64 {{ return yes(() == ()); }}\n");
    let (ok, log) = eval_passes("eq_unit_eval", &main, &[], 7);
    assert!(!ok && log.contains("unsupported operation"), "{log}");
    for (at, value) in ["((), 1) == ((), 1)", "() == 0"].iter().enumerate() {
        let main = format!("{DECLS}fn score() -> i64 {{ return yes({value}); }}\n");
        assert_wrong_program(&format!("eq_no_written_unit_{at}"), &main, &[], "E2005");
    }
    for (at, value) in [
        "u() == 0",
        "0 == u()",
        "u() != 1",
        "u() == false",
        "u() == n",
        "a == 0",
        "a == n",
    ]
    .iter()
    .enumerate()
    {
        let lets = "let a = u(); let n: i64 = 0;";
        let main = format!("{DECLS}fn score() -> i64 {{ {lets} return yes({value}); }}\n");
        assert_no_value(&format!("eq_no_unit_{at}"), &main, &[]);
    }
}

/// The function of another module that has no result gives unit too.
#[test]
fn the_unit_of_another_module_compares() {
    let lib = "pub fn w() { let x: i64 = 1; }\npub fn n() -> i64 { return 0; }\n";
    let main = |value: &str| {
        let lets = "let a = lib_u.w();";
        format!("use lib_u;\n{DECLS}fn score() -> i64 {{ {lets} return yes({value}); }}\n")
    };
    for (at, value) in ["lib_u.w() == ()", "a == ()", "lib_u.n() == 0"]
        .iter()
        .enumerate()
    {
        assert_build(
            &format!("eq_unit_of_{at}"),
            &main(value),
            &[("lib_u", lib)],
            7,
        );
    }
    assert_no_value(
        "eq_no_unit_of_call",
        &main("lib_u.w() == 0"),
        &[("lib_u", lib)],
    );
    for (at, value) in ["a == 0", "lib_u.n() == ()"].iter().enumerate() {
        let stem = format!("eq_no_unit_of_{at}");
        assert_wrong_program(&stem, &main(value), &[("lib_u", lib)], "E2005");
    }
}

/// `score()` stores `value` where `ty` is declared, and compares what stands there with `same`.
fn stored(place: &str, ty: &str, value: &str, same: &str) -> String {
    let (decls, body) = match place {
        "let" => (
            String::new(),
            format!("let a: {ty} = {value}; if a == {same}"),
        ),
        "assign" => (
            String::new(),
            format!("let mut a: {ty} = {same}; a = {value}; if a == {same}"),
        ),
        "nested" => (
            String::new(),
            format!("let a: ({ty}, i64) = ({value}, 1); if a == ({same}, 1)"),
        ),
        "parameter" => (
            format!("fn e(a: {ty}) -> bool {{ return a == {same}; }}\n"),
            format!("if e({value})"),
        ),
        "result" => (
            format!("fn e() -> {ty} {{ return {value}; }}\n"),
            format!("if e() == {same}"),
        ),
        "field" => (
            format!("struct Q {{ f: {ty} }}\n"),
            format!("let q = Q {{ f: {value} }}; if q.f == {same}"),
        ),
        _ => unreachable!("a place of the list"),
    };
    format!("{decls}fn score() -> i64 {{ {body} {{ return 1; }} return 0; }}\n")
}

/// `Ok` and `Some` have one tag, so a comparison by the parts of the declared type would call the
/// two values equal. The store is no error of its own yet; the comparison is refused, as it was
/// before `==` compared by parts.
#[test]
fn a_place_with_a_value_of_another_shape_does_not_compare() {
    let places = ["let", "assign", "nested", "parameter", "result", "field"];
    for (at, (ty, value, same)) in [
        ("Option<i64>", "Ok(2)", "Some(2)"),
        ("Option<i64>", "Err(2)", "None"),
        ("Result<i64, i64>", "Some(2)", "Ok(2)"),
        ("(i64, i64)", "(1, 2, 3)", "(1, 2)"),
        ("(i64, i64, i64)", "(1, 2)", "(1, 2, 3)"),
        ("Option<i64>", "(0, 2)", "Some(2)"),
        ("(i64, i64)", "Some(2)", "(0, 2)"),
        ("Option<i64>", "0", "None"),
    ]
    .into_iter()
    .enumerate()
    {
        for place in places {
            let wrong = stored(place, ty, value, same);
            assert_wrong_program(&format!("eq_no_shape_{at}_{place}"), &wrong, &[], "E2005");
            let right = stored(place, ty, same, same);
            assert_both_true(&format!("eq_shape_{at}_{place}"), &right, &[]);
        }
    }
}

/// A reference as a part has no `==`, whatever stands behind it. The value itself compares, and two
/// references to numbers, strings or enums compare as before.
#[test]
fn the_value_behind_a_reference_compares() {
    for (at, (ty, value)) in [
        ("i64", "5"),
        ("bool", "true"),
        ("String", "\"a\""),
        ("H", "H::W"),
    ]
    .into_iter()
    .enumerate()
    {
        let program = |parts: &str| {
            let lets = format!("let x: {ty} = {value}; let y: {ty} = {value};");
            format!("{DECLS}fn score() -> i64 {{ {lets} return yes({parts}) - 6; }}\n")
        };
        for (form, parts) in [
            "(&x, 1) == (&y, 1)",
            "Some(&x) == Some(&y)",
            "(1, (&x, 2)) != (1, (y, 2))",
        ]
        .iter()
        .enumerate()
        {
            let stem = format!("eq_no_behind_{at}_{form}");
            assert_wrong_program(&stem, &program(parts), &[], "E2005");
        }
        let declared = format!(
            "{DECLS}fn e(a: (&{ty}, i64), b: (&{ty}, i64)) -> bool {{ return a == b; }}\n\
             fn score() -> i64 {{ return 1; }}\n"
        );
        assert_wrong_program(&format!("eq_no_behind_{at}"), &declared, &[], "E2005");
        for (form, parts) in ["(x, 1) == (y, 1)", "Some(x) == Some(y)", "&x == &y"]
            .iter()
            .enumerate()
        {
            let stem = format!("eq_behind_{at}_{form}");
            assert_both_true(&stem, &program(parts), &[]);
        }
    }
}
