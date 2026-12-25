// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The value in a built-in `Ok(..)`, `Err(..)` or `Some(..)` has the type that its place writes,
//! also where another file of the program has an enum with a variant of that name: that variant
//! says nothing about it. At a place of that enum the value is judged by the variant.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test built_in_payload_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_refused};

const RESULT: &str = "pub enum Result { Ok(i64), Err(i64) }
pub fn mk(n: i64) -> Result { if n > 0 { return Result.Ok(n); } return Result.Err(0 - n); }
";
const OPTION: &str = "pub enum Option { Some(i64), None }
pub fn mk(n: i64) -> Option { if n > 0 { return Option.Some(n); } return Option.None; }
";
const EVENT: &str = "pub enum Event { Ok(i64), Err(i64) }
pub fn two() -> i64 { return 2; }
";
/// Reads a `Result<Option<i64>, i64>`.
const READ: &str = "fn read(q: Result<Option<i64>, i64>) -> i64 {
    return match q { Ok(x) => match x { Some(k) => k, None => 7, }, Err(e) => e + 40, };
}
";

#[test]
fn a_built_in_payload_has_the_type_of_its_place() {
    let made = "fn o(n: i64) -> Result<Option<i64>, i64>";
    let score = |body: &str| format!("fn score() -> i64 {{ {body} }}\n");
    let rows = [
        ("returned", format!("{made} {{ return Ok(Some(n)); }}\n"), 3),
        ("last_value", format!("{made} {{ Ok(Some(n)) }}\n"), 3),
        ("none", format!("{made} {{ return Ok(None); }}\n"), 7),
        (
            "named",
            format!("{made} {{ let s: Option<i64> = Some(n); return Ok(s); }}\n"),
            3,
        ),
        (
            "called",
            format!(
                "fn h(n: i64) -> Option<i64> {{ return Some(n); }}\n{made} {{ return Ok(h(n)); }}\n"
            ),
            3,
        ),
        (
            "branch",
            format!("{made} {{ return if n > 0 {{ Ok(Some(n)) }} else {{ Err(n) }}; }}\n"),
            3,
        ),
    ];
    for (stem, function, right) in rows {
        let main = format!("import r;\n{READ}{function}{}", score("return read(o(3));"));
        assert_both(stem, &main, &[("r", RESULT)], right);
    }
    for (stem, body, right) in [
        ("argument", "return read(Ok(Some(4)));", 4),
        (
            "let",
            "let q: Result<Option<i64>, i64> = Ok(Some(5)); return read(q);",
            5,
        ),
        (
            "field",
            "let h = H { q: Ok(Some(6)) }; return read(h.q);",
            6,
        ),
        (
            "beside_the_import",
            "let q: Result = r.mk(3); let a: i64 = match q { Ok(x) => x, Err(e) => e + 50, };
    return a * 10 + read(Ok(Some(3)));",
            33,
        ),
        (
            "error",
            "let q: Result<i64, Option<i64>> = Err(Some(6));
    return match q { Ok(x) => x, Err(e) => match e { Some(k) => k, None => 0, }, };",
            6,
        ),
        (
            "tuple",
            "let q: Result<(i64, i64), i64> = Ok((7, 2));
    return match q { Ok(x) => x.0 * 10 + x.1, Err(e) => e, };",
            72,
        ),
    ] {
        let field = "struct H { q: Result<Option<i64>, i64> }\n";
        let main = format!("import r;\n{field}{READ}{}", score(body));
        assert_both(stem, &main, &[("r", RESULT)], right);
    }
    let main = "import r;\nfn o(n: i64) -> Option<Option<i64>> { return Some(Some(n)); }\n\
        fn score() -> i64 { return match o(3) { Some(x) => match x { Some(k) => k, None => 0, }, \
        None => 9, }; }\n";
    assert_both("option", main, &[("r", OPTION)], 3);
}

#[test]
fn a_variant_of_an_enum_with_another_name_says_nothing_about_the_payload() {
    let main = format!(
        "import s;\n{READ}fn o(n: i64) -> Result<(i64, i64), string> {{
    if n > 5 {{ return Err(\"abcd\"); }}
    return Ok((n, 1));
}}
fn score() -> i64 {{
    let d: i64 = match o(3) {{ Ok(x) => x.0 * 10 + x.1, Err(e) => 9, }};
    return d + read(Ok(Some(5))) + s.two();
}}\n"
    );
    assert_both("another_enum", &main, &[("s", EVENT)], 38);
}

/// The file writes the built-in type too, so only the place says which enum `Ok` is of.
#[test]
fn at_a_place_of_the_enum_of_the_program_its_variant_judges_the_payload() {
    let take = "fn take(q: Result) -> i64 { return match q { Ok(x) => x, Err(e) => e, }; }\n";
    let wrong = [
        ("let", "", "let q: Result = Ok(Some(3)); return take(q);"),
        (
            "assigned",
            "",
            "let mut q: Result = Ok(1); q = Ok(Some(3)); return take(q);",
        ),
        ("argument", "", "return take(Ok(Some(3)));"),
        (
            "field",
            "struct H { q: Result }\n",
            "let h = H { q: Ok((1, 2)) }; return take(h.q);",
        ),
        (
            "element",
            "",
            "let v: array<Result> = [Ok(Some(3))]; return take(v[0]);",
        ),
        (
            "returned",
            "fn o(n: i64) -> Result { if n > 0 { return Ok(Some(n)); } return Err(4); }\n",
            "return take(o(2));",
        ),
        (
            "last_value",
            "fn o(n: i64) -> Result { Ok(Some(n)) }\n",
            "return take(o(2));",
        ),
        (
            "branch",
            "fn o(n: i64) -> Result { return if n > 0 { Ok(Some(n)) } else { Err(4) }; }\n",
            "return take(o(2));",
        ),
        (
            "arm",
            "fn o(n: i64) -> Result { return match n { 2 => Ok(Some(n)), _ => Err(4), }; }\n",
            "return take(o(2));",
        ),
    ];
    for (stem, function, body) in wrong {
        let main = format!("import r;\n{READ}{take}{function}fn score() -> i64 {{ {body} }}\n");
        assert_refused(
            &format!("wrong_{stem}"),
            &main,
            &[("r", RESULT)],
            &["E2001"],
        );
        // The same place with a value of the type of the variant.
        let right = main.replace("Ok(Some(3))", "Ok(3)");
        let right = right
            .replace("Ok(Some(n))", "Ok(n + 1)")
            .replace("Ok((1, 2))", "Ok(3)");
        assert_both(&format!("right_{stem}"), &right, &[("r", RESULT)], 3);
    }
}
