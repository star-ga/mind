// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `value.name(..)` calls the function `record_name` with the value first, and `mindc check` and
//! `mindc build` count its arguments, also where it is a plain function and no `impl` gives it.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::path::Path;
use std::process::Command;

const Q: &str = "pub struct Q { a: i64, }\n";
const MK: &str = "pub fn mk(n: i64) -> Q { return Q { a: n }; }\n";
const TWO: &str = "pub fn q_g(q: Q, k: i64) -> i64 { return k; }\n";
const ONE: &str = "pub fn q_g(q: Q) -> i64 { return q.a + 5; }\n";
const NONE: &str = "pub fn q_g() -> i64 { return 7; }\n";

/// Write the files as a project and give the answer of `check`, then that of `build`.
fn judge(dir: &Path, files: &[(&str, &str)]) -> [(bool, String); 2] {
    let _ = std::fs::remove_dir_all(dir.join("src"));
    let _ = std::fs::remove_file(dir.join("x"));
    std::fs::create_dir_all(dir.join("src")).unwrap();
    let toml = "[package]\nname = \"p\"\nversion = \"1.0.0\"\nedition = \"2026\"\n";
    std::fs::write(dir.join("Mind.toml"), toml).unwrap();
    for (name, text) in files {
        std::fs::write(dir.join(format!("src/{name}.mind")), text).unwrap();
    }
    let check = ["check", "--no-fmt", "--no-lint", "."];
    let build = ["build", "--backend", "mlir", "--no-cache", "--out", "x"];
    [&check[..], &build[..]].map(|args| {
        let out = Command::new(common::require_mindc())
            .current_dir(dir)
            .args(args)
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr);
        (out.status.success(), text.into_owned())
    })
}

/// `check` and `build` accept the project, and the program answers `value`.
fn runs(dir: &Path, files: &[(&str, &str)], value: i32) {
    for (ok, out) in judge(dir, files) {
        assert!(ok, "{files:?}\n{out}");
    }
    let ran = Command::new(dir.join("x")).status().unwrap();
    assert_eq!(ran.code(), Some(value), "{files:?}");
}

/// `check` and `build` refuse the call of `g` for its number of arguments.
fn refused(dir: &Path, files: &[(&str, &str)], want: usize, got: usize) {
    let message = format!("function `g` expects {want} argument(s); got {got}");
    for (ok, out) in judge(dir, files) {
        let named = out.contains("E2005") && out.contains(&message);
        assert!(!ok && named, "{files:?}\nwant {message}\n{out}");
    }
}

fn main_of(call: &str) -> String {
    format!(
        "import defs;\n\nfn main() -> i64 {{\n    let p = defs.mk(2);\n    return {call};\n}}\n"
    )
}

#[test]
fn a_plain_function_of_an_imported_module_has_its_number_of_arguments() {
    let dir = common::scratch_dir("method_call_arity_imported");
    let plain = format!("{Q}{TWO}{MK}");
    // No `pub`, and an export list that leaves the function out.
    let quiet = plain.replace("pub fn q_g", "fn q_g");
    let hidden = format!("export {{ mk, Q }}\n{plain}");
    for defs in [&plain, &quiet, &hidden] {
        let main = main_of("p.g(3)");
        runs(&dir, &[("defs", defs), ("main", &main)], 3);
        for (call, got) in [("p.g()", 0), ("p.g(3, 99)", 2), ("defs.mk(2).g()", 0)] {
            let main = main_of(call);
            refused(&dir, &[("defs", defs), ("main", &main)], 1, got);
        }
    }
    // The record and the function in two modules; the caller imports only that of the record.
    let defs = format!("{Q}{MK}");
    let ext = format!("import defs;\n{TWO}");
    let main = main_of("p.g()");
    refused(
        &dir,
        &[("defs", &defs), ("ext", &ext), ("main", &main)],
        1,
        0,
    );
    // The call stands in a `while`, in a module that the entry imports.
    let user = "import defs;\npub fn run() -> i64 {\n    let p = defs.mk(2);\n    let mut i: i64 = 0;\n\
                    while i < 1 {\n        i = i + 1 + p.g();\n    }\n    return i;\n}\n";
    let main = "import defs;\nimport user;\n\nfn main() -> i64 {\n    return user.run();\n}\n";
    let files = [("defs", plain.as_str()), ("user", user), ("main", main)];
    refused(&dir, &files, 1, 0);
}

#[test]
fn a_plain_function_of_the_same_module_has_its_number_of_arguments() {
    let dir = common::scratch_dir("method_call_arity_local");
    let of = |call: &str| {
        format!("{Q}{TWO}{MK}\nfn main() -> i64 {{\n    let p = mk(2);\n    return {call};\n}}\n")
    };
    runs(&dir, &[("main", &of("p.g(3)"))], 3);
    refused(&dir, &[("main", &of("p.g()"))], 1, 0);
    refused(&dir, &[("main", &of("p.g(3, 99)"))], 1, 2);
}

#[test]
fn a_value_of_an_enum_counts_the_arguments_too() {
    let dir = common::scratch_dir("method_call_arity_enum");
    let defs = format!("pub enum Q {{ A, B }}\n{TWO}pub fn mk(n: i64) -> Q {{ return Q::B; }}\n");
    let main = main_of("p.g(3)");
    runs(&dir, &[("defs", &defs), ("main", &main)], 3);
    let main = main_of("p.g()");
    refused(&dir, &[("defs", &defs), ("main", &main)], 1, 0);
}

#[test]
fn a_call_that_is_right_today_keeps_its_answer() {
    let dir = common::scratch_dir("method_call_arity_right");
    // A function of one parameter, and one of none, which takes no argument either.
    for (function, value) in [(ONE, 7), (NONE, 7)] {
        let defs = format!("{Q}{function}{MK}");
        let main = main_of("p.g()");
        runs(&dir, &[("defs", &defs), ("main", &main)], value);
        let main = main_of("p.g(3)");
        refused(&dir, &[("defs", &defs), ("main", &main)], 0, 1);
    }
    // A field with the name, beside a function of two parameters: no argument reads the field.
    let defs = format!(
        "pub struct Q {{ a: i64, g: i64, }}\n{TWO}\
         pub fn mk(n: i64) -> Q {{ return Q {{ a: n, g: 41 }}; }}\n"
    );
    for (call, value) in [("p.g()", 41), ("p.g(3)", 3)] {
        let main = main_of(call);
        runs(&dir, &[("defs", &defs), ("main", &main)], value);
    }
}

#[test]
fn a_call_on_a_slice_of_the_record_goes_to_the_vector() {
    let dir = common::scratch_dir("method_call_arity_slice");
    let defs = format!("{Q}pub fn q_len(q: Q, k: i64) -> i64 {{ return k; }}\n{MK}");
    let main = "import std.vec;\nimport defs;\n\nfn f(xs: &[Q]) -> i64 {\n    return xs.len();\n}\n\n\
                fn main() -> i64 {\n    let mut v: array<Q> = vec_new();\n    v = vec_push(v, defs.mk(1));\n    \
                return f(v);\n}\n";
    runs(&dir, &[("defs", &defs), ("main", main)], 1);
}

#[test]
fn a_method_of_std_has_the_number_of_arguments_of_its_function() {
    let dir = common::scratch_dir("method_call_arity_std");
    let of = |call: &str| {
        format!(
            "import std.vec;\n\nfn main() -> i64 {{\n    let mut v: Vec<i64> = vec_new();\n    \
             v = v.push(4);\n    return {call};\n}}\n"
        )
    };
    runs(&dir, &[("main", &of("v.len() + v.get(0)"))], 5);
    // An argument that the function does not read is warned, and the program runs.
    let unread = of("v.len(9)");
    runs(&dir, &[("main", &unread)], 1);
    let [(_, said), _] = judge(&dir, &[("main", &unread)]);
    let warned = said.contains("the first argument of `len` is not read");
    assert!(warned, "{said}");
    for (call, name, want, got) in [("v.get()", "get", 1, 0)] {
        let message = format!("function `{name}` expects {want} argument(s); got {got}");
        for (ok, out) in judge(&dir, &[("main", &of(call))]) {
            assert!(
                !ok && out.contains(&message),
                "{call}\nwant {message}\n{out}"
            );
        }
    }
}

/// `check` and `build` refuse the call of `name` for its number of arguments.
fn refused_as(dir: &Path, files: &[(&str, &str)], name: &str, want: usize, got: usize) {
    let message = format!("function `{name}` expects {want} argument(s); got {got}");
    for (ok, out) in judge(dir, files) {
        let named = out.contains("E2005") && out.contains(&message);
        assert!(!ok && named, "{files:?}\nwant {message}\n{out}");
    }
}

#[test]
fn a_call_on_the_name_of_a_type_writes_every_argument() {
    let dir = common::scratch_dir("method_call_arity_type_name");
    let defs = format!("{Q}{TWO}{MK}");
    let main = main_of("Q.g(p, 3)");
    runs(&dir, &[("defs", &defs), ("main", &main)], 3);
    let main = main_of("Q.g(3)");
    refused_as(&dir, &[("defs", &defs), ("main", &main)], "g", 2, 1);
}

#[test]
fn a_method_on_a_string_from_a_literal_has_its_number_of_arguments() {
    let dir = common::scratch_dir("method_call_arity_string");
    for bound in ["let s: String = \"abc\";", "let s = \"abc\";"] {
        let of = |result: &str| {
            format!("import std.string;\n\nfn main() -> i64 {{\n    {bound}\n    {result}\n}}\n")
        };
        let right = of("let t = s.slice(1, 3);\n    return t.len();");
        runs(&dir, &[("main", &right)], 2);
        for (call, name, want, got) in [
            ("s.slice(1).len()", "slice", 2, 1),
            ("s.starts_with()", "starts_with", 1, 0),
            ("s.len(9)", "len", 0, 1),
        ] {
            let main = of(&format!("return {call};"));
            refused_as(&dir, &[("main", &main)], name, want, got);
        }
    }
}

#[test]
fn a_let_with_a_written_type_gives_the_record_of_the_call() {
    let dir = common::scratch_dir("method_call_arity_written");
    let defs = format!("{Q}{TWO}{MK}");
    let main = "import defs;\n\nfn main() -> i64 {\n    let p: Q = match 1 {\n        1 => defs.mk(2),\n        \
                _ => defs.mk(3),\n    };\n    return p.g();\n}\n";
    refused_as(&dir, &[("defs", &defs), ("main", main)], "g", 1, 0);
}
