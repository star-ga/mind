// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A function with the name `Some`, `Ok` or `Err`, and a method behind a call of it: the call is
//! the function of the file or the `pub` one of an import, and its result has the method or the
//! program is refused.
//!
//! Mutants, each one turns its test red: `own_variant::check` that returns at once; `of_variant`
//! without `function`; `of_compiler` without the variants.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::name_rows::{gives, refused};

/// A function `main` with this body, which returns 0.
fn main_of(body: &str) -> String {
    format!("fn main() -> i64 {{ {body} return 0; }}\n")
}

/// The faces of a call `NAME(4)` whose value has a method.
const FACES: [&str; 4] = [
    "print(NAME(4).unwrap_or(1));",
    "print((NAME(4)).unwrap_or(1));",
    "print(((NAME(4))).unwrap());",
    "let o = NAME(4); print(o.unwrap_or(1));",
];

#[test]
fn a_function_with_the_name_of_a_variant_is_what_a_call_of_it_means() {
    for (name, sum, made) in [
        ("Ok", "Option<i64>", "Option::Some(9)"),
        ("Err", "Option<i64>", "Option::Some(9)"),
        ("Ok", "Result<i64, i64>", "Result::Ok(9)"),
        ("Some", "Result<i64, i64>", "Result::Ok(9)"),
    ] {
        let function = format!("fn {name}(x: i64) -> {sum} {{ return {made}; }}\n");
        let other = format!("pub {function}");
        let hidden = format!("{function}pub fn z() -> i64 {{ return 1; }}\n");
        for (at, face) in FACES.iter().enumerate() {
            let body = main_of(&face.replace("NAME", name));
            let row = format!("{name}_{}_{at}", &sum[..6]);
            gives(
                &format!("own_{row}"),
                &format!("{function}{body}"),
                &[],
                "9",
            );
            let main = format!("import a;\n{body}");
            gives(&format!("import_{row}"), &main, &[("a", &other)], "9");
            if name != "Err" {
                // Without `pub` it is no function of this file, so the call builds the variant.
                gives(&format!("hidden_{row}"), &main, &[("a", &hidden)], "4");
            }
        }
    }
}

#[test]
fn a_function_with_the_name_of_a_variant_has_the_methods_of_its_result_only() {
    let rows = [
        ("Ok", "i64", "x", "unwrap_or(1)"),
        ("Some", "i64", "x", "unwrap_or(1)"),
        ("Ok", "Option<i64>", "Option::Some(9)", "is_ok()"),
        ("Err", "Option<i64>", "Option::Some(9)", "is_err()"),
        ("Some", "Result<i64, i64>", "Result::Ok(9)", "is_some()"),
    ];
    for (at, (name, result, made, method)) in rows.into_iter().enumerate() {
        let function = format!("fn {name}(x: i64) -> {result} {{ return {made}; }}\n");
        let said = format!("the function `{name}`");
        for (face, call) in [format!("{name}(4)"), format!("({name}(4))")]
            .iter()
            .enumerate()
        {
            let body = main_of(&format!("let r = {call}.{method}; print(1);"));
            let row = format!("no_method_{at}_{face}");
            refused(&row, &format!("{function}{body}"), &[], "E2003", &said);
            let other = format!("pub {function}");
            let main = format!("import a;\n{body}");
            refused(
                &format!("{row}_import"),
                &main,
                &[("a", &other)],
                "E2003",
                &said,
            );
        }
    }
}
