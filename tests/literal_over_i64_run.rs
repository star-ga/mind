// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A decimal literal over the limit of `i64`. E2408 refuses it on each route where the program
//! computes with it as an `i64` although no type is written (`REFUSED`), and in a place with a
//! written integer type that does not hold it (`TYPED`). `ACCEPTED` are the twins: a `u64` place,
//! the smallest `i64`, the largest one, a cast, a radix literal. Mutants: without `literal_place`
//! and `wide_store` in the store rule the `TYPED` rows pass; without `wide_operands` the operand
//! rows pass; without the `E2408` filters `mindc test` and the native build keep the
//! number.
//!
//! Gate: `cargo test --features "mlir-build std-surface cross-module-imports"
//!        --test literal_over_i64_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "literal_over_i64/cut_rows.rs"]
mod cut_rows;

use common::{gate, mindc_bin};
use cut_rows::TYPED;
use std::process::{Command, Output};

const BIG: &str = "9223372036854775808";

/// Items and the body of `main`; `@` stands for 9223372036854775808.
const REFUSED: &[(&str, &str, &str)] = &[
    ("suffix", "", "let a = @i64;\nprint(a);"),
    (
        "operand_less",
        "",
        "let a: i64 = 1;\nif a < @ { print(1); }",
    ),
    ("operand_le", "", "let a: i64 = 1;\nif a <= @ { print(1); }"),
    (
        "operand_greater",
        "",
        "let a: i64 = 1;\nif a > @ { print(1); }",
    ),
    ("operand_ge", "", "let a: i64 = 1;\nif @ >= a { print(1); }"),
    (
        "operand_divide",
        "",
        "let a: i64 = 1;\nif a / @ == 0 { print(1); }",
    ),
    (
        "operand_mod",
        "",
        "let a: i64 = 1;\nif @ % a == 0 { print(1); }",
    ),
    ("constants_greater", "", "if @ > 0 { print(1); }"),
    ("untyped_divide", "", "let a = @ / 2;\nprint(a);"),
    ("untyped_minus", "", "let a = @ - 1;\nprint(a);"),
    ("below", "", "let a: i64 = -9223372036854775809;\nprint(a);"),
    (
        "below_untyped",
        "",
        "let a = -9223372036854775809;\nprint(a);",
    ),
    ("array_computed", "", "let a = [@ / 2, 1];\nprint(a[0]);"),
    (
        "generic",
        "fn id<T>(x: T) -> T { return x; }",
        "let a: i64 = id(@);\nif a > 0 { print(1); }",
    ),
    (
        "branch",
        "",
        "let c: i64 = 1;\nlet a = if c == 1 { @ } else { 0 };\nprint(a);",
    ),
    (
        "pattern",
        "",
        "let a: i64 = 0;\nlet r = match a { @ => 1, _ => 0 };\nprint(r);",
    ),
    (
        "pattern_below",
        "",
        "let a: i64 = 0;\nlet r = match a { -9223372036854775809 => 1, _ => 0 };\nprint(r);",
    ),
    (
        "loop_end",
        "",
        "let lo: i64 = -1;\nfor i in lo..@ { print(i); break; }",
    ),
    ("loop_end_below", "", "for i in -1..@ { print(i); break; }"),
];

/// Items, the body of `main` and what the program prints.
const ACCEPTED: &[(&str, &str, &str, &str)] = &[
    ("constant_let", "const K = @;", "let a = K;\nprint(a);", BIG),
    ("constant_print", "const K = @;", "print(K);", BIG),
    ("print", "", "print(@);", BIG),
    ("u64_let", "", "let a: u64 = @;\nprint(a);", BIG),
    // An element without a written type keeps the bits for the `u64` that reads it.
    (
        "u64_element",
        "",
        "let a = [1, @];\nlet b: u64 = a[1];\nprint(b);",
        BIG,
    ),
    (
        "min_from_zero",
        "",
        "let a: i64 = 0 - @;\nlet b = 0 - @;\nprint(a + (b - a));",
        "-9223372036854775808",
    ),
    (
        "suffix_cast",
        "",
        "let a: i64 = @u64 as i64;\nprint(a);",
        "-9223372036854775808",
    ),
    ("u64_untyped", "", "let a = @;\nprint(a);", BIG),
    ("u64_suffix", "", "let a = @u64;\nprint(a);", BIG),
    ("u64_argument", "fn f(x: u64) { print(x); }", "f(@);", BIG),
    ("u64_result", "fn f() -> u64 { @ }", "print(f());", BIG),
    ("u64_constant", "const K: u64 = @;", "print(K);", BIG),
    (
        "u64_constant_use",
        "const K = @;",
        "let a: u64 = K;\nprint(a);",
        BIG,
    ),
    (
        "u64_array",
        "",
        "let a: [u64; 2] = [@, 1];\nprint(a[0]);",
        BIG,
    ),
    (
        "u64_field",
        "struct S { x: u64 }",
        "let s = S { x: @ };\nprint(s.x);",
        BIG,
    ),
    ("u64_tuple", "", "let t = (@, 1);\nprint(t.0);", BIG),
    (
        "u64_operand",
        "",
        "let a: u64 = 1;\nprint(a + @);",
        "9223372036854775809",
    ),
    (
        "u64_sum",
        "",
        "let a: u64 = @ + 1;\nprint(a);",
        "9223372036854775809",
    ),
    (
        "u64_pattern",
        "",
        "let a: u64 = @;\nmatch a { @ => { print(1); } _ => { print(0); } }",
        "1",
    ),
    (
        "cast",
        "",
        "let a: i64 = @ as i64;\nprint(a);",
        "-9223372036854775808",
    ),
    (
        "hex",
        "",
        "let a: i64 = 0xFFFFFFFFFFFFFFFF;\nprint(a);",
        "-1",
    ),
    (
        "min",
        "",
        "let a: i64 = -9223372036854775808;\nprint(a);",
        "-9223372036854775808",
    ),
    (
        "min_paren",
        "",
        "let a: i64 = -(@);\nprint(a);",
        "-9223372036854775808",
    ),
    (
        "min_suffix",
        "",
        "let a: i64 = -9223372036854775808i64;\nprint(a);",
        "-9223372036854775808",
    ),
    (
        "min_untyped",
        "",
        "let a = -9223372036854775808;\nprint(a);",
        "-9223372036854775808",
    ),
    (
        "max",
        "",
        "let a: i64 = 9223372036854775807;\nprint(a);",
        "9223372036854775807",
    ),
    // A sum, a product and a mask keep the 64 bits of the number that is written, with a warning.
    (
        "operand_add",
        "",
        "let a: i64 = 1;\nprint(a + @);",
        "-9223372036854775807",
    ),
    (
        "operand_add_left",
        "",
        "let a: i64 = 1;\nprint(@ + a);",
        "-9223372036854775807",
    ),
    (
        "operand_mul",
        "",
        "let a: i64 = 3;\nprint(a * @);",
        "-9223372036854775808",
    ),
    (
        "operand_mul_left",
        "",
        "let a: i64 = 3;\nprint(@ * a);",
        "-9223372036854775808",
    ),
    (
        "operand_sub",
        "",
        "let a: i64 = 1;\nprint(a - @);",
        "-9223372036854775807",
    ),
    (
        "operand_sub_left",
        "",
        "let a: i64 = 1;\nprint(@ - a);",
        "9223372036854775807",
    ),
    (
        "operand_ne",
        "",
        "let a: i64 = 1;\nif a != @ { print(1); } else { print(0); }",
        "1",
    ),
    (
        "operand_ne_left",
        "",
        "let a: i64 = 1;\nif @ != a { print(1); } else { print(0); }",
        "1",
    ),
    (
        "typed_minus",
        "",
        "let a: i64 = @ - 1;\nprint(a);",
        "9223372036854775807",
    ),
    (
        "operand_and",
        "",
        "let a: i64 = -1;\nprint(a & @);",
        "-9223372036854775808",
    ),
    (
        "operand_and_left",
        "",
        "let a: i64 = -1;\nprint(@ & a);",
        "-9223372036854775808",
    ),
    (
        "operand_or",
        "",
        "let a: i64 = 1;\nprint(a | @);",
        "-9223372036854775807",
    ),
    (
        "operand_or_left",
        "",
        "let a: i64 = 1;\nprint(@ | a);",
        "-9223372036854775807",
    ),
    (
        "operand_xor",
        "",
        "let a: i64 = 1;\nprint(a ^ @);",
        "-9223372036854775807",
    ),
    (
        "operand_xor_left",
        "",
        "let a: i64 = 1;\nprint(@ ^ a);",
        "-9223372036854775807",
    ),
    (
        "min_pattern",
        "",
        "let a: i64 = -9223372036854775808;\nmatch a { -9223372036854775808 => { print(1); } _ => { print(0); } }",
        "1",
    ),
];

fn source(items: &str, body: &str) -> String {
    format!("{items}\n\nfn main() -> i64 {{\n{body}\nreturn 0;\n}}\n").replace('@', BIG)
}

fn mindc(dir: &std::path::Path, args: &[&str]) -> Output {
    Command::new(mindc_bin())
        .args(args)
        .current_dir(dir)
        .output()
        .expect("run mindc")
}

fn text(out: &Output) -> String {
    let both = [out.stdout.as_slice(), out.stderr.as_slice()].concat();
    String::from_utf8_lossy(&both).into_owned()
}

#[test]
fn a_literal_over_i64_is_refused_on_each_route() {
    let td = tempfile::tempdir().expect("tempdir");
    let mut wrong = Vec::new();
    for (name, items, body) in REFUSED.iter().chain(TYPED) {
        let file = format!("{name}.mind");
        // `mindc test` needs a test function; the native lane takes a program without one.
        let program = source(items, body);
        let test = format!("{program}\n#[test]\nfn t() {{\n    let x = main();\n}}\n");
        let tested = format!("{name}_t.mind");
        std::fs::write(td.path().join(&file), program).expect("write");
        std::fs::write(td.path().join(&tested), test).expect("write");
        for args in [
            &["check", "--no-fmt"][..],
            &["build", "--backend=mlir", "--emit=binary", "--out=out_mlir"][..],
            &[
                "build",
                "--backend=native",
                "--emit=binary",
                "--out=out_native",
            ][..],
            &["test"][..],
        ] {
            let mut args = args.to_vec();
            args.push(if args[0] == "test" { &tested } else { &file });
            let out = mindc(td.path(), &args);
            // A back end that does not take the form refuses it with its own reason.
            let other = args.contains(&"--backend=native") && text(&out).contains("native-lane");
            // A suffixed literal and one below `i64` are refused where they are read (E1005).
            let read =
                ["suffix", "below", "below_untyped"].contains(name) && text(&out).contains("E1005");
            if out.status.success() || !(text(&out).contains("E2408") || read || other) {
                wrong.push(format!(
                    "{name} {}: {}",
                    args[..2.min(args.len())].join(" "),
                    text(&out)
                ));
            }
        }
        assert!(
            !td.path().join("out_mlir").exists(),
            "{name} wrote an image"
        );
        assert!(
            !td.path().join("out_native").exists(),
            "{name} wrote an image"
        );
    }
    assert!(
        wrong.is_empty(),
        "{} refusals are missing:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// Each row builds and prints its value, and `mindc check` says nothing of its literal.
#[test]
fn the_values_that_fit_are_unchanged() {
    let td = tempfile::tempdir().expect("tempdir");
    let mut wrong = Vec::new();
    let mut ran = 0;
    for (name, items, body, prints) in ACCEPTED {
        let file = format!("{name}.mind");
        std::fs::write(td.path().join(&file), source(items, body)).expect("write");
        let out = mindc(td.path(), &["check", "--no-fmt", &file]);
        if !out.status.success() || text(&out).contains("E2408") {
            wrong.push(format!("{name} check: {}", text(&out)));
            continue;
        }
        for backend in ["mlir", "native"] {
            let image = td.path().join(format!("{name}_{backend}"));
            let flag = format!("--backend={backend}");
            let out_flag = format!("--out={}", image.display());
            let out = mindc(
                td.path(),
                &["build", &flag, "--emit=binary", &out_flag, &file],
            );
            // The native back end takes no module constant of this size and says so.
            let constant =
                name.starts_with("constant") && text(&out).contains("unsupported construct");
            if backend == "native" && (text(&out).contains("native-lane") || constant) {
                continue;
            }
            if backend == "mlir" && !gate::compiled("literal_over_i64_run", &out) {
                continue;
            }
            if !image.exists() {
                wrong.push(format!("{name} {backend}: {}", text(&out)));
                continue;
            }
            let run = Command::new(&image).output().expect("run the image");
            ran += 1;
            let got = String::from_utf8_lossy(&run.stdout).trim().to_string();
            if got != *prints {
                wrong.push(format!("{name} {backend}: {got} for {prints}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert!(ran > 0, "no image ran");
}
