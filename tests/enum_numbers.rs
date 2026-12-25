// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The numbers of the variants of an enum in the parser: `enum E { A = 7, B }` has 7 and 8.

use libmind::ast::Node;
use libmind::parser::{parse, parse_with_diagnostics};

fn numbers(source: &str) -> Vec<i64> {
    let module = parse(source).unwrap_or_else(|e| panic!("{source}: {e:?}"));
    let Some(Node::EnumDef { variants, .. }) = module.items.first() else {
        panic!("{source}: the first item is no enum");
    };
    variants.iter().map(|v| v.number).collect()
}

/// The code and the message of the one error of `source`.
fn refusal(source: &str) -> (String, String) {
    let errors = parse_with_diagnostics(source).expect_err(source);
    let first = errors.first().expect("an error");
    (first.code.to_string(), first.message.clone())
}

#[test]
fn a_variant_without_a_number_goes_on_from_the_one_before() {
    for (source, expected) in [
        ("enum E { A, B, C }", &[0, 1, 2][..]),
        ("enum E { A = 5, B = 9 }", &[5, 9]),
        ("enum E { A = 7, B }", &[7, 8]),
        ("enum E { A, B = 10, C }", &[0, 10, 11]),
        ("enum E { A = -2, B, C, D = 40, F }", &[-2, -1, 0, 40, 41]),
        ("enum E { A = 9, B = 2, C }", &[9, 2, 3]),
        ("enum E { A = 0xFF, B = 0b11, C = 1_000 }", &[255, 3, 1000]),
        ("enum E { A(i64) = 4, B { x: i64 } }", &[4, 5]),
        ("enum E { A = \"a\", B = 6, C = \"c\" }", &[0, 6, 7]),
        ("enum E { A = 9223372036854775807 }", &[i64::MAX]),
        (
            "enum E { A = -9223372036854775808, B }",
            &[i64::MIN, i64::MIN + 1],
        ),
    ] {
        assert_eq!(numbers(source), expected, "{source}");
    }
}

#[test]
fn two_variants_with_one_number_are_refused() {
    for (source, text) in [
        (
            "enum E { A = 1, B = 1 }",
            "enum `E`: `B` has the number 1 of `A`",
        ),
        (
            "enum E { A, B = 0 }",
            "enum `E`: `B` has the number 0 of `A`",
        ),
        // The number that `C` gets from `B`.
        (
            "enum E { A = 6, B = 5, C }",
            "enum `E`: `C` has the number 6 of `A`",
        ),
        (
            "enum E { A = 0x10, B = 16 }",
            "enum `E`: `B` has the number 16 of `A`",
        ),
    ] {
        let (code, message) = refusal(source);
        assert_eq!(code, "E2720", "{source}: {message}");
        assert!(message.contains(text), "{source}: {message}");
    }
}

#[test]
fn a_number_is_an_integer_literal_of_the_type_i64() {
    for (source, variant) in [
        ("enum E { A = 9223372036854775808 }", "A"),
        ("enum E { A = 18446744073709551615, B = 3 }", "A"),
        ("enum E { A = 0xFFFFFFFFFFFFFFFF }", "A"),
        ("enum E { A = -9223372036854775809 }", "A"),
        // The number after the largest one.
        ("enum E { A = 9223372036854775807, B }", "B"),
    ] {
        let (code, message) = refusal(source);
        assert_eq!(code, "E2408", "{source}: {message}");
        let text = format!("enum `E`: `{variant}` has a number outside of the range of `i64`");
        assert!(message.contains(&text), "{source}: {message}");
    }
    for (source, variant) in [
        ("enum E { A, B = 1.5 }", "B"),
        ("enum E { A = -1.5 }", "A"),
        ("const Z: i64 = 4;\nenum E { A = Z }", "A"),
        ("enum E { A = 1 + 2 }", "A"),
        ("enum E { A = (5) }", "A"),
        ("enum E { A = -(5) }", "A"),
    ] {
        let (code, message) = refusal(source);
        assert_eq!(code, "E1101", "{source}: {message}");
        let text = format!("enum `E`: `{variant}` takes an integer literal as its number");
        assert!(message.contains(&text), "{source}: {message}");
    }
}

/// The table of `#[bimap]` keeps its own rule for a value that is no string.
#[test]
fn a_two_way_table_with_a_number_is_e2020() {
    for source in [
        "#[bimap]\nenum E { A = 5, B }\n",
        "#[bimap]\nenum E { A = 5, B = 5 }\n",
        "#[bimap]\nenum E { A = 1.5, B }\n",
    ] {
        assert_eq!(refusal(source).0, "E2020", "{source}");
    }
}
