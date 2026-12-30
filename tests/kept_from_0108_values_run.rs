// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Forms that 0.10.8 built and that release 0.11 refuses keep the value that 0.10.8 gave, with a
//! warning that names the form to write. Each wanted value was printed by an image of 0.10.8.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test kept_from_0108_values_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::name_rows::{Files, gives, said, stops, tested, warned};

const CODE: &str = "value_change";
const RAW: &str = "fn raw(x: u8) { x }";
const WIDE: &str = "fn raw(x: u64) { x }";

/// A function that declares no result and gives a value that is no `i64`: `(name, the items beside
/// main, the body of main, what the program prints, the result type that the warning names)`.
const NO_RESULT_TYPE: &[(&str, &str, &str, &str, &str)] = &[
    (
        "operator",
        RAW,
        "print(((raw(255) + 1) / 2) as i64);",
        "128",
        "u8",
    ),
    ("place", RAW, "let n: i64 = raw(7); print(n);", "7", "u8"),
    ("print", RAW, "let v: u8 = 255; print(raw(v));", "255", "u8"),
    (
        "compared",
        RAW,
        "let v: u8 = 9; if raw(v) == v { print(1); }",
        "1",
        "u8",
    ),
    ("argument", RAW, "print(raw(raw(200)));", "200", "u8"),
    ("condition", RAW, "if raw(7) { print(1); }", "1", "u8"),
    (
        "index",
        RAW,
        "let v: array<i64> = [4, 5, 6]; print(v[raw(2)]);",
        "6",
        "u8",
    ),
    (
        "pattern",
        RAW,
        "print(match raw(7) { 7 => 1, _ => 0 });",
        "1",
        "u8",
    ),
    (
        "bound",
        RAW,
        "let mut s = 0; for i in 0..raw(4) { s = s + i; } print(s);",
        "6",
        "u8",
    ),
    ("two_calls", RAW, "print(raw(200) + raw(100));", "300", "u8"),
    (
        "beside_a_u8",
        RAW,
        "let b: u8 = 100; print(raw(200) + b);",
        "44",
        "u8",
    ),
    (
        "place_of_a_u8",
        RAW,
        "let v: u8 = 200; let n: u8 = raw(v); print(n);",
        "200",
        "u8",
    ),
    (
        "sum_of_u8",
        "fn s(a: u8, b: u8) { a + b }",
        "print(s(200, 100));",
        "44",
        "u8",
    ),
    (
        "i8",
        "fn raw(x: i8) { x }",
        "let v: i8 = -5; print(0 - raw(v));",
        "5",
        "i8",
    ),
    (
        "u16",
        "fn raw(x: u16) { x }",
        "let v: u16 = 65535; print(raw(v) + 1);",
        "65536",
        "u16",
    ),
    (
        "i16",
        "fn raw(x: i16) { x }",
        "let v: i16 = -300; print(raw(v) >> 1);",
        "-150",
        "i16",
    ),
    (
        "u32",
        "fn raw(x: u32) { x }",
        "let v: u32 = 4294967295; print(raw(v) + 1);",
        "4294967296",
        "u32",
    ),
    (
        "sum_of_i32",
        "fn s(a: i32, b: i32) { a + b }",
        "print(s(2147483647, 1));",
        "-2147483648",
        "i32",
    ),
    (
        "usize",
        "fn raw(x: usize) { x }",
        "print((raw(12) + 1) / 2);",
        "6",
        "usize",
    ),
    // The read as an `i64` makes the largest u64 the number -1: the warning is the only help.
    (
        "u64_compared",
        WIDE,
        "let u: u64 = 18446744073709551615; if raw(u) > 5 { print(1); } else { print(0); }",
        "0",
        "u64",
    ),
    (
        "u64_in_a_u64",
        WIDE,
        "let n: u64 = raw(18446744073709551615); print(n);",
        "18446744073709551615",
        "u64",
    ),
    (
        "chain",
        "fn a(x: u8) { x } fn b(x: u8) { a(x) }",
        "print(b(255) + 1);",
        "256",
        "u8",
    ),
    (
        "field",
        "struct P { x: u8 } fn g(p: P) { p.x }",
        "print(g(P { x: 200 }) + 100);",
        "300",
        "u8",
    ),
    (
        "part_of_an_option",
        "fn g(x: u64) { Some(x) }",
        "let o: Option<u64> = g(18446744073709551615); print(o.unwrap_or(0) / 2);",
        "9223372036854775807",
        "Option<u64>",
    ),
    (
        "list",
        "fn g(v: array<u8>) { v }",
        "let v: array<u8> = g([200, 100]); print(v[0] + v[1]);",
        "44",
        "array<u8>",
    ),
];

/// Judge `rows` a few at a time: each child needs open files.
fn each<R: Sync>(rows: &[R], judge: impl Fn(&R) + Sync) {
    for few in rows.chunks(6) {
        std::thread::scope(|scope| {
            for row in few {
                scope.spawn(|| judge(row));
            }
        });
    }
}

fn main_of(items: &str, body: &str) -> String {
    format!("{items}\nfn main() -> i64 {{ {body} return 0; }}\n")
}

/// Also where the function is in another file, and in a test run.
#[test]
fn a_function_without_a_result_type_gives_the_value_of_0_10_8() {
    each(NO_RESULT_TYPE, |(name, items, body, prints, ty)| {
        let (row, main) = (format!("no_result_{name}"), main_of(items, body));
        gives(&row, &main, &[], prints);
        warned(&row, &main, &[], CODE, &format!(") -> {ty}`, or drop"));
    });
    let raw: Files = &[("util", "pub fn raw(x: u8) { x }\n")];
    let bodies = [
        ("with_its_module", "print(util.raw(255) + 1);"),
        ("bare", "print(raw(255) + 1);"),
        ("held", "let n = util.raw(255); print(n + 1);"),
    ];
    each(&bodies, |(name, body)| {
        let main = main_of("import util;", body);
        let row = format!("no_result_far_{name}");
        gives(&row, &main, raw, "256");
        warned(&row, &main, raw, CODE, "which declares no result");
    });
    let [(_, check), (_, mlir), _] = said("no_result_told", &main_of(RAW, "print(raw(7));"), &[]);
    for log in [check, mlir] {
        let told = log.contains(CODE) && log.contains("release 0.11 refuses it (E2001)");
        assert!(told, "the check and the build give the warning\n{log}");
    }
    let run = format!("{RAW}\n#[test]\nfn t() {{ assert raw(255) + 1 == 256; }}\n");
    tested("no_result_test", &run, &[], 1);
}

/// 0.10.8 took a float in the check and in a test run. Its MLIR build of a float that is calculated,
/// as in these rows, ended in an error of the MLIR tools, and this release names the call: the refusal
/// says what this release does. The type of the argument of a generic function is not known there.
#[test]
fn a_build_refuses_a_float_that_is_calculated() {
    const WARNS: &str = "which an MLIR build refuses";
    const REFUSES: &str = "drop the value that ends it; this release builds no float there";
    let half = "fn half(x: f64) { x * 0.5 }";
    let single = "fn half(x: f32) { x * 0.5 }";
    let near = [
        ("cast", half, "print(half(3.0) as i64);"),
        ("place", half, "let y: f64 = half(3.0); print(y);"),
        ("single", single, "let y: f32 = half(3.0); print(y);"),
    ];
    each(&near, |(name, items, body)| {
        let (row, main) = (format!("no_result_float_{name}"), main_of(items, body));
        stops(&row, &main, &[], "E2001", REFUSES);
        warned(&row, &main, &[], CODE, WARNS);
    });
    let far: Files = &[("util", "pub fn half(x: f64) { x * 0.5 }\n")];
    let main = main_of("import util;", "let y: f64 = util.half(3.0); print(y);");
    stops("no_result_float_far", &main, far, "E2001", REFUSES);
    warned("no_result_float_far", &main, far, CODE, "-> f64`");
    let run = format!("{half}\n#[test]\nfn t() {{ assert half(3.0) == 1.5; }}\n");
    tested("no_result_test_of_a_float", &run, &[], 1);

    let items = format!("{WIDE} fn id<T>(x: T) -> T {{ return x; }}");
    let main = main_of(&items, "let n: i64 = id(raw(5)); print(n);");
    let code = "lower::unresolved_generic";
    stops("no_result_generic", &main, &[], code, "`id`");
}
