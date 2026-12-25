// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! One `_` between two digits behind the point or in the exponent of a float
//! literal is part of the literal, as between the digits of an integer.

#![cfg(feature = "std-surface")]

mod common;

use libmind::ast::{Literal, Node};
use libmind::fmt::format_source;
use libmind::parser::parse;

/// The float that `src` is, when it is one float literal and nothing else.
fn one_float(src: &str) -> Option<f64> {
    match parse(src).ok()?.items.as_slice() {
        [Node::Lit(Literal::Float(v), _)] => Some(*v),
        _ => None,
    }
}

#[test]
fn a_separator_between_two_digits_is_part_of_the_literal() {
    for (src, want) in [
        ("8.3_05", 8.305),
        ("1_0.0_5", 10.05),
        ("0.1_2_3", 0.123),
        ("1.5e1_0", 1.5e10),
        ("2.5e-0_1", 0.25),
        ("2.5e+0_1", 25.0),
        ("1e1_0", 1e10),
        ("1_0e-0_1", 1.0),
    ] {
        assert_eq!(one_float(src), Some(want), "{src}");
    }
}

/// An `_` in another place ends the number, and what follows is another token,
/// as `1__0` is `1` and the name `__0`.
#[test]
fn a_separator_in_another_place_ends_the_number() {
    for src in ["1__0", "1_", "8.3__05", "8.3_", "1.0_e5", "1.0e5_", "1e5_"] {
        assert_eq!(parse(src).expect(src).items.len(), 2, "{src}");
    }
    for src in ["1.0e_5", "1.0e-_5", "1e_5"] {
        assert_ne!(parse(src).map(|m| m.items.len()).ok(), Some(1), "{src}");
    }
}

#[test]
fn the_formatter_keeps_the_spelling() {
    let src = "fn f() -> f64 {\n    let a: f64 = 8.3_05;\n    a + 1.5e1_0 + 2.5e-0_1 + 1e1_0\n}\n";
    assert_eq!(format_source(src, &Default::default()).expect(src), src);
}

#[cfg(all(
    unix,
    target_arch = "x86_64",
    feature = "mlir-build",
    feature = "cross-module-imports"
))]
mod compiled {
    use super::common::{gate, mindc_bin, scratch_dir};
    use std::process::Command;

    // Each name that a split literal would leave behind is in scope, so that a
    // parser that splits gives another value and not only a refusal.
    const HEAD: &str = "fn main() -> i64 {\n    let _0: i64 = 1;\n    let _05: i64 = 1;\n    \
                        let _5: i64 = 1;\n    let mut s: i64 = 0;\n";

    fn program(cases: &[(&str, &str)]) -> String {
        let mut src = HEAD.to_string();
        for (bit, (value, want)) in cases.iter().enumerate() {
            let add = 1 << bit;
            src += &format!(
                "    let v{bit}: f64 = {value};\n    if v{bit} == {want} {{\n        \
                 s = s + {add};\n    }}\n"
            );
        }
        src + "    return s;\n}\n"
    }

    fn status(backend: &str, src: &str) -> Option<i32> {
        let dir = scratch_dir(&format!("float_digit_separator_{backend}"));
        let (file, bin) = (dir.join("main.mind"), dir.join("main.bin"));
        std::fs::write(&file, src).expect("write src");
        let out = Command::new(mindc_bin())
            .arg("build")
            .arg(&file)
            .args(["--backend", backend, "--no-cache", "--emit=binary"])
            .arg(format!("--out={}", bin.display()))
            .output()
            .expect("run mindc");
        if !gate::compiled("float_digit_separator", &out) {
            return None;
        }
        assert!(
            out.status.success(),
            "{backend}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        Command::new(&bin).status().expect("run").code()
    }

    const CASES: &[(&str, &str)] = &[
        ("8.3_05", "8.305"),
        ("1.5e1_0", "15000000000.0"),
        ("2.5e-0_1 * 1_0.0_0", "2.5"),
        ("1e1_0", "10000000000.0"),
    ];

    // The frozen native compiler ends such a number at the `_`, so the native
    // build refuses it by name and writes nothing.
    #[test]
    fn native_refuses_the_form_by_name_and_builds_the_plain_one() {
        let dir = scratch_dir("float_digit_separator_native");
        for (value, want) in [("8.3_05", None), ("8.305", Some(5))] {
            let (file, bin) = (dir.join("main.mind"), dir.join(format!("bin{value}")));
            let src = format!(
                "fn main() -> i64 {{\n    let _05: i64 = 1;\n    let a: f64 = {value};\n    \
                 let b: f64 = a * 1000.0;\n    return b as i64 - 8300;\n}}\n"
            );
            std::fs::write(&file, src).expect("write src");
            let out = Command::new(mindc_bin())
                .arg("build")
                .arg(&file)
                .args(["--backend", "native", "--no-cache", "--emit=binary"])
                .arg(format!("--out={}", bin.display()))
                .output()
                .expect("run mindc");
            let stderr = String::from_utf8_lossy(&out.stderr);
            match want {
                Some(code) => {
                    assert!(out.status.success(), "{value}: {stderr}");
                    let run = Command::new(&bin).status().expect("run");
                    assert_eq!(run.code(), Some(code), "{value}");
                }
                None => {
                    assert_eq!(out.status.code(), Some(3), "{value}: {stderr}");
                    assert!(
                        stderr.contains("(native.float_digit_separator)"),
                        "{stderr}"
                    );
                    assert!(!bin.exists(), "{value}: an artifact was written");
                }
            }
        }
    }

    #[test]
    fn mlir_reads_the_value_also_in_a_const() {
        let body = program(CASES).replace(
            "    return s;\n",
            "    if C == 1.0005 {\n        s = s + 16;\n    }\n    return s;\n",
        );
        let src = format!("const C: f64 = 1.000_5;\n\n{body}");
        if let Some(code) = status("mlir", &src) {
            assert_eq!(code, 31);
        }
    }
}
