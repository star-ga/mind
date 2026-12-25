// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Radix integer literals (`0x`, `0o`, `0b`) on the native lane.
//!
//! The front end parses `0x10` as 16 (`parse_number_lit`). The native compiler
//! must give the same value, also when a local is named like the literal's tail
//! (`x10`, `xFF`, `o17`, `b101`). The cases run a stage1 that the committed seed
//! mints from this checkout (`native_lane_extern_support::fresh_compiler`).

#![cfg(all(feature = "std-surface", target_os = "linux", target_arch = "x86_64"))]

mod native_lane_extern_support;

use native_lane_extern_support::{Case, run};

/// `(name, body of main, exit code the front end's value gives)`.
const CASES: &[(&str, &str, i32)] = &[
    (
        "hex with a local named like the tail",
        "    let x10: i64 = 5;\n    let a: i64 = 0x10;\n    return a;\n",
        16,
    ),
    (
        "hex operand of a bitwise and",
        "    let xFF: i64 = 3;\n    return 0xFF & 15;\n",
        15,
    ),
    ("octal", "    let o17: i64 = 1;\n    return 0o17;\n", 15),
    ("binary", "    let b101: i64 = 9;\n    return 0b101;\n", 5),
    ("a digit separator", "    return 0x1_f;\n", 31),
    (
        "hex digit e is a digit, not an exponent",
        "    return 0x1e5 - 400;\n",
        85,
    ),
    (
        "three radixes in one expression",
        "    return 0x10 + 0o10 + 0b10;\n",
        26,
    ),
    (
        "the full unsigned range wraps to i64",
        "    let v: i64 = 0xFFFF_FFFF_FFFF_FFFF;\n    if v == 0 - 1 {\n        return 9;\n    }\n    return 1;\n",
        9,
    ),
];

#[test]
fn radix_literals_give_the_front_end_value() {
    let case = Case::new(true);
    // Positive control: a decimal literal gives its value through the same path.
    let control = case.builds("fn main() -> i64 {\n    return 16;\n}\n");
    assert_eq!(run(&control).0, 16, "control: the exit-code channel");
    let mut wrong = Vec::new();
    for (name, body, want) in CASES {
        let source = format!("fn main() -> i64 {{\n{body}}}\n");
        let (build, binary) = case.build(&source);
        let got = if build.status.code() == Some(0) {
            Ok(run(&binary).0)
        } else {
            Err(build.status.code())
        };
        if got != Ok(*want) {
            wrong.push(format!("{name}: want exit {want}, got {got:?}"));
        }
    }
    // The prefix is in lower case (the language text); the other one builds nothing.
    let upper = case.build("fn main() -> i64 {\n    return 0X1f;\n}\n").0;
    assert_eq!(upper.status.code(), Some(3), "an upper-case prefix");
    assert!(wrong.is_empty(), "radix literals:\n{}", wrong.join("\n"));
}
