// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An address that leaves a program as a number is E2001 only for a literal that comes, on the
//! straight line of `main`, to a `print` or to the result. Any other way is a warning in
//! `mindc check`, `mindc build` and `mindc test`, and does not stop them.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test address_straight_line`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::{gate, require_mindc, scratch_dir};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const RECORD: &str = "struct P { a: i64 }\nfn find(k: i64) -> P { return 0 as P; }\n";

/// Each program prints this and ends with status 0.
const WARNED: &[(&str, &str, &str, &str)] = &[
    (
        "printed_record",
        RECORD,
        "let p = find(1); print(p as i64); return 0;",
        "0",
    ),
    (
        "returned_record",
        RECORD,
        "let p = find(1); return p as i64;",
        "",
    ),
    (
        "counted_down",
        "fn go(s: string) -> i64 { let mut k = s + 8; while k > 0 { k = k / 10; } return k; }\n",
        "return go(\"ab\");",
        "",
    ),
];

const ONE: &str = "struct P { a: i64 }\n";
const NESTED: &str = "struct Q { a: i64 }\nstruct P { inner: Q }\n";

/// A store has cleared the record, under its own name, another name or a nested field. Release
/// 0.10.6 reads the first one as 0; `true` where the exit status is asserted.
const CLEARED: &[(&str, &str, &str, bool)] = &[
    (
        "cleared_returned",
        ONE,
        "let mut p = P { a: 1 }; p.a = 0; return p as i64;",
        false,
    ),
    (
        "cleared_printed",
        ONE,
        "let mut p = P { a: 1 }; p.a = 0; print(p as i64); return 0;",
        true,
    ),
    (
        "cleared_by_another_name",
        ONE,
        "let p = P { a: 1 }; let mut q = p; q.a = 0; return p as i64;",
        false,
    ),
    (
        "cleared_nested",
        NESTED,
        "let mut p = P { inner: Q { a: 1 } }; p.inner.a = 0; return p as i64;",
        false,
    ),
];

fn project(stem: &str, decls: &str, body: &str) -> PathBuf {
    let dir = scratch_dir("address_straight_line").join(stem);
    std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
    let manifest =
        "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n";
    std::fs::write(dir.join("Mind.toml"), manifest).expect("write the manifest");
    let main = format!(
        "{decls}fn main() -> i64 {{ {body} }}\n#[test]\nfn runs() {{\n    \
         let got: i64 = main();\n    assert got == 0, \"main\";\n}}\n"
    );
    std::fs::write(dir.join("main.mind"), main).expect("write the program");
    dir
}

fn mindc(dir: &Path, args: &[&str]) -> (Output, String) {
    let out = Command::new(require_mindc())
        .args(args)
        .current_dir(dir)
        .output()
        .expect("start mindc");
    let text = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr);
    let text = text.into_owned();
    (out, text)
}

const BUILD: &[&str] = &[
    "build",
    "--backend",
    "mlir",
    "--emit=binary",
    "--no-cache",
    "--out=p.bin",
];

#[test]
fn an_address_off_the_straight_line_is_a_warning() {
    for &(stem, decls, body, printed) in WARNED {
        let dir = project(stem, decls, body);
        let (out, log) = mindc(&dir, &["check", "--no-fmt"]);
        assert_eq!(out.status.code(), Some(0), "{stem}: {log}");
        assert!(log.contains("value_change"), "{stem}: {log}");
        let (out, log) = mindc(&dir, &["test", "main.mind"]);
        assert!(out.status.success(), "{stem}: {log}");
        assert!(log.contains("value_change"), "{stem}: {log}");
        let (out, log) = mindc(&dir, BUILD);
        if !gate::compiled(&format!("address_straight_line::{stem}"), &out) {
            continue;
        }
        assert!(log.contains("value_change"), "{stem}: {log}");
        let ran = Command::new(dir.join("p.bin")).output().expect("run");
        assert_eq!(ran.status.code(), Some(0), "{stem}: exit status");
        assert_eq!(
            String::from_utf8_lossy(&ran.stdout).trim(),
            printed,
            "{stem}"
        );
    }
}

#[test]
fn a_record_that_a_store_has_cleared_is_built_with_a_warning() {
    for &(stem, decls, body, zero) in CLEARED {
        let dir = project(stem, decls, body);
        let (out, log) = mindc(&dir, &["check", "--no-fmt"]);
        assert_eq!(out.status.code(), Some(0), "{stem}: {log}");
        assert!(log.contains("value_change"), "{stem}: {log}");
        let (out, log) = mindc(&dir, BUILD);
        if !gate::compiled(&format!("address_straight_line::{stem}"), &out) {
            continue;
        }
        assert!(log.contains("value_change"), "{stem}: {log}");
        if zero {
            let ran = Command::new(dir.join("p.bin")).output().expect("run");
            assert_eq!(ran.status.code(), Some(0), "{stem}: exit status");
        }
    }
}

#[test]
fn a_literal_on_the_straight_line_is_refused() {
    for (stem, body) in [
        ("returned_text", "let s = \"ab\"; return s;"),
        (
            "printed_text",
            "let s = \"ab\"; let p = s + 8; print(p); return 0;",
        ),
    ] {
        let dir = project(stem, "", body);
        for args in [&["check", "--no-fmt"][..], BUILD] {
            let (out, log) = mindc(&dir, args);
            assert_eq!(out.status.code(), Some(1), "{stem}: {log}");
            assert!(log.contains("E2001"), "{stem}: {log}");
            assert!(!dir.join("p.bin").exists(), "{stem}: no image");
        }
    }
}

#[test]
fn a_printed_record_literal_is_refused_by_the_build() {
    let body = "let p = P { a: 1 }; print(p as i64); return 0;";
    let dir = project("printed_literal", "struct P { a: i64 }\n", body);
    let (out, log) = mindc(&dir, BUILD);
    assert_eq!(out.status.code(), Some(1), "{log}");
    assert!(log.contains("the address of a struct or a text"), "{log}");
}

/// A function of another module with the name of a call that writes gets the address and loads
/// from it, a product by 256 has no bit of it left in the exit status, and a float that holds it
/// is above each `u8`.
#[test]
fn a_call_or_an_even_product_does_not_surely_give_the_address() {
    for (stem, decls, body, status) in [
        (
            "imported_println",
            "import a;\n",
            "let s = \"ab\"; let p = s + 8; println(p); return 0;",
            0,
        ),
        (
            "even_product",
            "",
            "let s: i64 = \"ab\"; return s * 256;",
            0,
        ),
        (
            "float_cut_to_a_byte",
            "",
            "let s: i64 = \"ab\"; return (s as f64) as u8 as i64;",
            255,
        ),
    ] {
        let dir = project(stem, decls, body);
        let load = "pub fn println(p: i64) -> i64 { return __mind_load_i64(p); }\n";
        std::fs::write(dir.join("a.mind"), load).expect("write the module");
        let (out, log) = mindc(&dir, &["check", "--no-fmt"]);
        assert_eq!(out.status.code(), Some(0), "{stem}: {log}");
        let (out, log) = mindc(&dir, BUILD);
        if !gate::compiled(&format!("address_straight_line::{stem}"), &out) {
            continue;
        }
        let ran = Command::new(dir.join("p.bin")).output().expect("run");
        assert_eq!(ran.status.code(), Some(status), "{stem}: {log}");
    }
}
