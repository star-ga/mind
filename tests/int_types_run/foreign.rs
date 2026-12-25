// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A call of a C function has its declared integer type: it wraps at its width and uses its
//! sign, in `mindc test` and in the build. `close(-1)` gives -1 and changes nothing.

use super::common::project_parity::{assert_both, assert_build};

/// A program that declares `close` with the result `ret`: `score` is 1 when `condition` holds.
fn source(ret: &str, items: &str, before: &str, condition: &str) -> String {
    format!(
        "extern \"C\" {{ fn close(fd: i32) -> {ret}; }}\n{items}\nfn score() -> i64 {{ {before} \
         if {condition} {{ return 1; }} return 0; }}"
    )
}

fn holds(ret: &str, rows: &[(&str, &str, &str)]) {
    for (name, before, condition) in rows {
        let main = source(ret, "", before, condition);
        assert_both(&format!("foreign_{name}"), &main, &[], 1);
    }
}

#[test]
fn a_narrow_result_of_a_c_function_wraps_at_its_width() {
    holds("u8", &[("u8_add", "", "close(-1) + 1 == 0")]);
    holds(
        "u8",
        &[("u8_let", "let r = close(-1); let s = r * 2;", "s == 254")],
    );
    holds("i16", &[("i16_sub", "", "close(-1) - 32767 - 2 == 32766")]);
    holds(
        "i32",
        &[
            (
                "i32_sub",
                "let s: i64 = (close(-1) - 2147483647 - 2) as i64;",
                "s == 2147483646",
            ),
            (
                "i32_mul",
                "let s: i64 = (close(-1) * 2147483647 * 2) as i64;",
                "s == 2",
            ),
            (
                "i32_inferred",
                "let r = close(-1); let s = r - 2147483647 - 2;",
                "s > 0",
            ),
        ],
    );
}

#[test]
fn an_unsigned_result_of_a_c_function_is_unsigned() {
    holds(
        "u32",
        &[
            ("u32_add", "", "close(-1) + 2 == 1"),
            ("u32_compare", "", "close(-1) > 5"),
            ("u32_divide", "", "close(-1) / 2 == 2147483647"),
            ("u32_shift", "", "close(-1) >> 31 == 1"),
            (
                "u32_widen",
                "let w: i64 = close(-1) as i64;",
                "w == 4294967295",
            ),
            (
                "u32_float",
                "let f: f64 = (close(-1) + 2) as f64;",
                "f < 2.0",
            ),
        ],
    );
}

#[test]
fn a_c_result_keeps_its_type_in_every_form() {
    holds(
        "u32",
        &[
            (
                "if_value",
                "let v = if 1 > 0 { close(-1) } else { 0 };",
                "v + 2 == 1",
            ),
            (
                "match_value",
                "let k: i64 = 1; let v = match k { 1 => close(-1), _ => 0 };",
                "v + 2 == 1",
            ),
            (
                "tuple",
                "let (a, b) = (close(-1), 1);",
                "a + 2 == 1 && b == 1",
            ),
            (
                "element",
                "let a: array<u32> = [close(-1)];",
                "a[0] + 2 == 1",
            ),
            (
                "assigned",
                "let mut k = close(-1); let mut n: i64 = 0; while k > 4294967000 && n < 9 { \
                 k = k + 1; n = n + 1; }",
                "k == 0",
            ),
        ],
    );
}

/// `value` at the width and the sign of an integer type.
fn wrapped(value: i64, bits: u32, signed: bool) -> i64 {
    let low = value & ((1 << bits) - 1);
    if signed && low >> (bits - 1) == 1 {
        low - (1 << bits)
    } else {
        low
    }
}

/// Each operator wraps at the declared width, with the C result on either side of it.
#[test]
fn an_operation_on_a_c_result_of_any_width_wraps_at_it() {
    for (ret, bits, signed) in [
        ("i8", 8, true),
        ("u8", 8, false),
        ("i16", 16, true),
        ("u16", 16, false),
        ("i32", 32, true),
        ("u32", 32, false),
    ] {
        // What `close(-1)` gives in the type, and the highest signed number of the width.
        let x = wrapped(-1, bits, signed);
        let top = (1i64 << (bits - 1)) - 1;
        let below = format!("close(-1) - {top} - 2");
        let rows = [
            ("close(-1) + 1", x + 1),
            ("100 + close(-1)", 100 + x),
            ("close(-1) * 3", x * 3),
            ("close(-1) + close(-1)", x + x),
            (below.as_str(), x - top - 2),
            ("~close(-1)", !x),
            ("close(-1) << 4", x << 4),
            ("close(-1) / 3", x / 3),
        ];
        let condition: Vec<String> = rows
            .iter()
            .map(|(text, value)| format!("({text}) as i64 == {}", wrapped(*value, bits, signed)))
            .collect();
        let condition = condition.join(" && ");
        let main = source(ret, "", "", &condition);
        assert_both(&format!("foreign_ops_{ret}"), &main, &[], 1);
        let held = format!("(r * 5) as i64 == {}", wrapped(x * 5, bits, signed));
        let main = source(ret, "", "let r = close(-1);", &held);
        assert_both(&format!("foreign_held_{ret}"), &main, &[], 1);
    }
}

/// A declared `i64` result is a wide operand, as the result of a function of the program is:
/// a narrow operand beside it does not cut the sum. `lseek` gives a 64-bit -1 here; a
/// function that returns `int` leaves the upper half of an `i64` result unwritten.
#[test]
fn a_wide_c_result_leaves_a_narrow_operand_unwrapped() {
    let main = "extern \"C\" { fn lseek(fd: i32, offset: i64, whence: i32) -> i64; }\n\
        fn score() -> i64 { let a: u8 = 200; if a + lseek(-1, 0, 0) * (0 - 1000) == 1200 \
        { return 1; } return 0; }";
    assert_both("foreign_wide", main, &[], 1);
}

/// The same for results other than -1, in a function and from an imported module. The build
/// only: `mindc test` has no stand-in for these C functions.
#[test]
fn a_c_result_wraps_in_a_function_and_in_a_project() {
    let c = "extern \"C\" { fn abs(x: i32) -> i32; fn toupper(c: i32) -> i32; }\n";
    let rows = "(abs(-2147483647) + 1) as i64 == -2147483648 \
        && (toupper(97) + 2147483647) as i64 == -2147483584 \
        && (abs(-2147483647) * 2) as i64 == -2";
    let main = format!("{c}fn score() -> i64 {{ if {rows} {{ return 1; }} return 0; }}");
    assert_build("foreign_function", &main, &[], 1);
    let lib = format!("{c}pub fn all() -> i64 {{ if {rows} {{ return 1; }} return 0; }}");
    let main = "import lib_c;\nfn score() -> i64 { return lib_c.all(); }";
    assert_build("foreign_module", main, &[("lib_c", &lib)], 1);
}

/// A function of the program hides an imported C function of its name.
#[test]
fn a_function_beside_a_c_function_keeps_its_own_type() {
    let lib = "extern \"C\" { fn abs(x: i32) -> u8; }\n\
        pub fn low() -> i64 { return (abs(-255) + 1) as i64; }";
    let main = "import lib_a;\nfn abs(x: i64) -> i64 { return x * 3000000000; }\n\
        fn score() -> i64 { if abs(2) == 6000000000 && lib_a.low() == 0 { return 1; } return 0; }";
    assert_build("foreign_beside", main, &[("lib_a", lib)], 1);
}
