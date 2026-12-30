// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The arguments of a C function. A named or computed constant that the parameter has no room
//! for is E2001. A written number is cut to the width of the parameter, and one outside of its type
//! gets a warning until release 0.11. A value of another integer type, computed while the program
//! runs, passes its low bits as before and gets one warning that names the cast.

use libmind::diagnostics::Severity;

use super::{codes, parser, type_checker};

fn program(body: &str) -> String {
    format!(
        "extern \"C\" {{ fn close(fd: i32) -> i32; fn toupper(c: u8) -> i32; \
         fn abs(x: u32) -> i32; fn labs(x: i64) -> i64; fn sum(n: i32, ...) -> i32; }}\n\
         extern \"C\" bind(.address) {{ fn at(x: i32) -> i32; }}\n\
         const BIG: i64 = 4294967296\nconst HUGE = 4294967296\n\
         fn take(n: i32) -> i64 {{ return n as i64 }}\n\
         fn main() -> i64 {{\n    {body}\n    return 0;\n}}\n"
    )
}

#[test]
fn a_c_parameter_takes_no_constant_without_room() {
    for body in [
        "close(BIG);",
        "close(HUGE);",
        "close(4294967295 + 1);",
        "close(1 << 32);",
        // An immutable `let` of a constant is that constant.
        "let big: i64 = 4294967296; close(big);",
        "let big = 4294967296; close(big);",
        "let big: i64 = 4294967296; let same = big; close(same);",
        "let x: i64 = 353; toupper(x);",
    ] {
        assert_eq!(codes(&program(body)), ["E2001"], "{body}");
    }
}

#[test]
fn a_written_number_above_a_c_parameter_is_cut_with_one_warning() {
    for body in [
        "close(4294967296);",
        "close((4294967296));",
        "close(4294967295);",
        "toupper(353);",
        "abs(4294967296);",
        "close(18446744073709551615);",
        "at(0, 4294967296);",
        // A function of the program has the same rule.
        "take(4294967296);",
    ] {
        assert_eq!(codes(&program(body)), ["narrowing"], "{body}");
    }
}

/// So is one below the smallest value: 0.10.8 cut it without a word, and release 0.11 refuses it.
#[test]
fn a_written_number_below_a_c_parameter_is_cut_with_one_warning() {
    for body in ["close(-2147483649);", "toupper(-129);"] {
        assert_eq!(codes(&program(body)), ["narrowing"], "{body}");
    }
}

/// `-1` for a parameter without a sign is a C idiom: all of its bits, with a warning.
#[test]
fn a_number_below_zero_for_a_c_parameter_without_a_sign_is_a_warning() {
    for body in ["abs(-1);", "toupper(-128);"] {
        assert_eq!(codes(&program(body)), ["value_change"], "{body}");
    }
}

#[test]
fn a_c_parameter_takes_a_value_of_another_integer_type_with_one_warning() {
    for (body, code) in [
        ("let x: i64 = 0 - 1; close(x);", "value_change"),
        ("let n: i64 = take(1); close(n);", "value_change"),
        ("let mut n: i64 = 4294967296; close(n);", "value_change"),
        (
            "let mut n: i64 = 4294967296; n = 1; close(n);",
            "value_change",
        ),
        ("for i in 0..3 { close(i); }", "value_change"),
        ("let mut n = 0; n = n + 1; close(n);", "value_change"),
        ("let n = take(1); toupper(n + 1);", "value_change"),
        ("let w: i64 = take(1); toupper(w + 1);", "value_change"),
        ("let big: i64 = 1; at(0, big);", "value_change"),
        ("let u: u32 = 1; close(u);", "sign_change"),
        ("let w: u64 = 1; labs(w);", "sign_change"),
    ] {
        assert_eq!(codes(&program(body)), [code], "{body}");
    }
}

#[test]
fn the_report_of_a_c_argument_names_the_cast() {
    for (body, severity, cast) in [
        (
            "let n: i64 = take(1); close(n);",
            Severity::Warning,
            "`(..) as i32`",
        ),
        ("close(BIG);", Severity::Error, "`as i32`"),
        (
            "close(4294967296);",
            Severity::Warning,
            "`4294967296 as i32`",
        ),
    ] {
        let source = program(body);
        let module = parser::parse(&source).expect("parses");
        let found = type_checker::check_module_types(&module, &source, &Default::default());
        assert!(
            found
                .iter()
                .any(|d| d.severity == severity && d.message.contains(cast)),
            "{body}: {found:?}"
        );
    }
}

#[test]
fn what_fits_a_c_parameter_stays_valid() {
    for body in [
        "close(-1);",
        "close(-2147483648);",
        "abs(-1 as u32);",
        "toupper(255);",
        "toupper(-128 as u8);",
        "labs(4294967296);",
        "let big: i64 = 4294967296; close(big as i32);",
        "let s: i16 = 5; close(s);",
        "let s: u8 = 1; abs(s);",
        "let u: u32 = 1; labs(u);",
        "let a: u8 = 200; toupper(a + 100);",
        "let r = close(-1); close(r);",
        // A variadic function has no type for its other arguments.
        "let big: i64 = 4294967296; sum(1, big);",
        // The code address of a `bind(.address)` call is no parameter.
        "let p: i64 = 4294967296; at(p, 1);",
    ] {
        assert_eq!(codes(&program(body)), Vec::<String>::new(), "{body}");
    }
}
