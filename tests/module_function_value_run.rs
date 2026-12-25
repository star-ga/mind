// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A function of a module has no value: `limits.f` without a call is E2037, also where the
//! reader has a constant, a local or a parameter `f`, whose value it had before.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::{gate, require_mindc, scratch_dir, scratch_src_in};

use std::path::{Path, PathBuf};
use std::process::Command;

const TARGET: &str = "module_function_value_run";
const MANIFEST: &str =
    "[package]\nname = \"named\"\nversion = \"0.1.0\"\n\n[build]\nbackend = \"mlir\"\n";
const LIMITS: &str = "pub const K: i64 = 7;\n\npub enum E {\n    A,\n    B,\n}\n\n\
     pub enum V {\n    P(i64),\n    Q,\n}\n\npub struct S {\n    a: i64,\n}\n\n\
     pub fn f(x: i64) -> i64 {\n    return x * 1000\n}\n\n\
     fn hid(x: i64) -> i64 {\n    return x * 1000\n}\n";
/// `f` is a constant here. A program imports this module only where its row says so.
const OTHER: &str = "pub const f: i64 = 77;\n\npub const C: i64 = 78;\n";
const RECORD: &str = "struct R {\n    a: i64,\n}\n";

fn project(name: &str, items: &str, body: &str) -> PathBuf {
    let dir = scratch_dir(TARGET).join(name);
    std::fs::create_dir_all(dir.join("src")).expect("create the project");
    scratch_src_in(&dir, "Mind.toml", MANIFEST);
    scratch_src_in(&dir, "src/limits.mind", LIMITS);
    scratch_src_in(&dir, "src/other.mind", OTHER);
    let source = format!(
        "import limits;\n{items}\n\npub fn main() -> i64 {{\n{body}\n0\n}}\n\n\
         #[test]\nfn whole() -> i64 {{\n    return main()\n}}\n"
    );
    scratch_src_in(&dir, "src/main.mind", &source);
    dir
}

/// The status and the text of one command.
fn mindc(dir: &Path, args: &[&str]) -> (Option<i32>, String) {
    let out = Command::new(require_mindc())
        .current_dir(dir)
        .args(args)
        .output()
        .expect("start mindc");
    let said = [out.stdout, out.stderr].concat();
    (out.status.code(), String::from_utf8_lossy(&said).into())
}

/// Every row is refused with its code by the check, both ways to build, and `mindc test`.
fn refused(rows: &[(&str, &str, &str, &str)]) {
    let mut failed = Vec::new();
    for (code, name, items, body) in rows {
        let dir = project(name, items, body);
        for args in [
            // The rows are not formatted: the format pass is not what a row asks.
            &["check", "--no-fmt", "src/main.mind"][..],
            &["check", "--no-fmt"],
            &["run"],
            &["src/main.mind", "--emit-mlir"],
            &["test", "src/main.mind"],
        ] {
            let (status, said) = mindc(&dir, args);
            // The evaluator of `mindc test` says it in words of its own for some places.
            let named = said.contains(code) || args[0] == "test";
            if status != Some(1) || !named || said.contains("panicked") {
                failed.push(format!(
                    "{name}: {args:?}: want {code}, got {status:?} {said}"
                ));
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

#[test]
fn a_function_of_a_module_is_no_value_beside_a_name_of_the_reader() {
    let constant = "const f: i64 = 5;";
    let argument = "const f: i64 = 5;\nfn h(x: i64) -> i64 {\n    return x\n}";
    let result = "const f: i64 = 5;\nfn r() -> i64 {\n    return limits.f\n}";
    let parameter = "fn r(f: i64) -> i64 {\n    return limits.f\n}";
    refused(&[
        (
            "E2037",
            "bound",
            constant,
            "let g = limits.f;\nprint(g + 1);",
        ),
        ("E2037", "argument", argument, "print(h(limits.f));"),
        ("E2037", "result", result, "print(r());"),
        (
            "E2037",
            "compared",
            constant,
            "if limits.f == 5 { print(1); }",
        ),
        (
            "E2037",
            "matched",
            constant,
            "print(match limits.f { 5 => 1, _ => 2 });",
        ),
        ("E2037", "path", constant, "print(limits::f + 1);"),
        (
            "E2037",
            "private",
            "const hid: i64 = 5;",
            "print(limits.hid + 1);",
        ),
        (
            "E2037",
            "local",
            "",
            "let f: i64 = 5;\nprint(limits.f + 1);",
        ),
        ("E2037", "parameter", parameter, "print(r(5));"),
    ]);
}

#[test]
fn a_function_of_a_module_has_no_fields_and_no_elements() {
    let constant = &format!("{RECORD}const f: R = R {{ a: 5 }};");
    let parameter = &format!("{RECORD}fn r(f: R) -> i64 {{\n    return limits.f.a\n}}");
    refused(&[
        (
            "E2037",
            "field_of_a_constant",
            constant,
            "print(limits.f.a);",
        ),
        (
            "E2037",
            "field_of_a_local",
            RECORD,
            "let f: R = R { a: 5 };\nprint(limits.f.a);",
        ),
        (
            "E2037",
            "field_of_a_parameter",
            parameter,
            "print(r(R { a: 5 }));",
        ),
        (
            "E2037",
            "method",
            "",
            "let f: string = \"own\";\nprint(limits.f.len());",
        ),
        (
            "E2037",
            "element",
            "",
            "let f: [i64; 2] = [5, 6];\nprint(limits.f[0]);",
        ),
        // `mindc test` stored 7 in the local.
        (
            "E2037",
            "store",
            "",
            "let mut f: [i64; 2] = [5, 6];\nlimits.f[0] = 7;\nprint(f[0]);",
        ),
    ]);
}

#[test]
fn a_type_of_a_module_has_no_fields_of_the_reader() {
    let constant = &format!("{RECORD}const S: R = R {{ a: 5 }};");
    refused(&[
        ("E6009", "type_and_constant", constant, "print(limits.S.a);"),
        (
            "E2002",
            "type_and_local",
            RECORD,
            "let S: R = R { a: 5 };\nprint(limits.S.a);",
        ),
    ]);
}

#[test]
fn a_bare_function_is_not_the_constant_of_a_module_that_is_not_imported() {
    let own = "fn C(x: i64) -> i64 {\n    return x\n}";
    refused(&[
        ("E2037", "bare", "", "print(f + 1);"),
        (
            "E2037",
            "bare_item",
            "use limits::f;",
            "let g = f;\nprint(g + 1);",
        ),
        ("E2037", "bare_own", own, "let g = C;\nprint(g + 1);"),
        // `limits` gives a constant `K`; the function of the file comes first.
        (
            "E2037",
            "bare_own_first",
            "fn K() -> i64 {\n    return 1\n}",
            "print(K + 1);",
        ),
    ]);
}

#[test]
fn the_right_twins_keep_their_values() {
    let constant = "const f: i64 = 5;";
    let mut failed = Vec::new();
    for (want, name, items, body) in [
        ("1005", "call", constant, "print(limits.f(1) + f);"),
        ("12", "constants", constant, "print(limits.K + f);"),
        (
            "7",
            "constant_beside_a_function",
            "fn K() -> i64 {\n    return 1\n}",
            "print(limits.K);",
        ),
        (
            "5",
            "own_field",
            RECORD,
            "let f: R = R { a: 5 };\nprint(f.a);",
        ),
        // The receiver of a variant is a type, also beside a local of its name.
        (
            "1",
            "variant",
            "",
            "let E: i64 = 3;\nlet e = limits.E.A;\nprint(match e { E::A => 1, _ => E });",
        ),
        (
            "4",
            "payload",
            "",
            "let V: i64 = 3;\nlet e = limits.V.P(4);\nprint(match e { V::P(x) => x, _ => V });",
        ),
        // One import has the function, the other one the constant: the constant, as before.
        (
            "77",
            "imported_constant",
            "import other;",
            "let g = f;\nprint(g);",
        ),
    ] {
        let dir = project(name, items, body);
        let (status, said) = mindc(&dir, &["check", "--no-fmt"]);
        if status != Some(0) {
            failed.push(format!("{name}: the check: {status:?} {said}"));
        }
        let (status, said) = mindc(&dir, &["run"]);
        if gate::is_capability_gap(&said) {
            return gate::skipped(TARGET, "no MLIR tools");
        }
        if status != Some(0) || !said.lines().any(|line| line == want) {
            failed.push(format!("{name}: want {want}, got {status:?} {said}"));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}
