// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A tuple or a tagged value stored by a call of std: a part of another kind gets a warning, and
//! the help of a stored text follows the part that it stands in.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{assert_build, check};

/// What the message says of a value of another kind.
const KIND: &str = "a value of another type is stored here";

/// `(name, program, score)`: each one is built with a warning and gives its score.
const WARNED: &[(&str, &str, i64)] = &[
    (
        "array_part",
        r#"fn score() -> i64 { let a: array<i64> = [1, 2]; let mut v: array<(i64, i64)> = []; v = vec_push(v, (a, 5)); let t: (i64, i64) = v[0]; return t.1; }"#,
        5,
    ),
    (
        "number_read_as_a_text",
        r#"fn score() -> i64 { let n: i64 = 5; let mut v: array<(string, i64)> = []; v = vec_push(v, (n, 2)); let t: (string, i64) = v[0]; return t.1; }"#,
        2,
    ),
];

/// As [`WARNED`], without a warning.
const RIGHT: &[(&str, &str, i64)] = &[(
    "right_tuple",
    r#"fn score() -> i64 { let mut v: array<(i64, i64)> = []; v = vec_push(v, (3, 4)); let t: (i64, i64) = v[0]; return t.1; }"#,
    4,
)];

#[test]
fn a_part_of_another_kind_gets_a_warning() {
    for (name, program, score) in WARNED {
        let (status, log) = check(&format!("free_warn_check_{name}"), program, &[]);
        assert_eq!(status, 0, "{name}:\n{log}");
        assert!(log.contains(KIND), "{name}:\n{log}");
        assert_build(&format!("free_warned_{name}"), program, &[], *score);
    }
}

#[test]
fn a_right_value_gets_no_warning() {
    for (name, program, score) in RIGHT {
        let (status, log) = check(&format!("free_right_check_{name}"), program, &[]);
        assert_eq!(status, 0, "{name}:\n{log}");
        assert!(!log.contains(KIND), "{name}:\n{log}");
        assert_build(&format!("free_right_{name}"), program, &[], *score);
    }
}

/// `(name, program, part)`: each one is built with a warning that says `part` and gives 1. A text
/// in a part that holds a handle stands there as its handle; a part narrower than one keeps only a
/// part of it.
const HELP: &[(&str, &str, &str)] = &[
    (
        "text_beside_a_narrow_part",
        r#"fn score() -> i64 { let mut v: array<(i64, i32)> = []; v.push(("a", 2)); return v.length; }"#,
        "the place holds the handle of the text",
    ),
    (
        "text_in_a_narrow_part",
        r#"fn score() -> i64 { let mut v: array<Option<u8>> = []; v.push(Some("ab")); return v.length; }"#,
        "expected a number narrower than a handle",
    ),
];

#[test]
fn the_help_of_a_text_follows_the_part_that_it_stands_in() {
    for (name, program, help) in HELP {
        let (status, log) = check(&format!("free_help_check_{name}"), program, &[]);
        assert_eq!(status, 0, "{name}:\n{log}");
        assert!(log.contains(help), "{name}:\n{log}");
        assert_build(&format!("free_help_{name}"), program, &[], 1);
    }
}
