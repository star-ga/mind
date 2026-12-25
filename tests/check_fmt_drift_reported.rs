// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `mindc check` reports formatting drift that `mindc fmt --check` reports.
//!
//! `check` formats each file inside the project's scope, where the parser
//! rewrote an imported type `a.E` to its registry key. The printed file lost
//! `a.`, the formatter refused to write it (it would delete source), and
//! `check` read that refusal as a parse error and skipped the file: a badly
//! laid-out file passed `check` while `fmt --check` rejected it. The formatter
//! now parses without cross-module resolution, as a standalone `mindc fmt`
//! does, and a refusal that remains is reported as a warning instead of
//! passing the file unchecked.
//!
//! The `check` of 0.10.6 did not compare the layout of a file with a form that its formatter
//! did not lay out, and some forms are laid out in another way now. Until 0.11 the drift of a
//! file with one of these forms is a warning.

mod common;

use std::path::Path;
use std::process::Command;

fn project(target: &str, files: &[(&str, &str)]) -> std::path::PathBuf {
    let root = common::scratch_dir(target);
    std::fs::write(
        root.join("Mind.toml"),
        "[package]\nname = \"qenum\"\nversion = \"0.1.0\"\n",
    )
    .expect("write Mind.toml");
    for (name, text) in files {
        let path = root.join(name);
        std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
        std::fs::write(path, text).expect("write source");
    }
    root
}

fn run(root: &Path, args: &[&str]) -> (bool, String) {
    let out = Command::new(common::mindc_bin())
        .args(args)
        .current_dir(root)
        .output()
        .expect("run mindc");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.success(), text)
}

const ENUM_MODULE: &str = "enum E {\n    A,\n    B,\n}\n";
const MAIN: &str = "fn main() -> i64 {\n    return 0;\n}\n";

#[test]
fn a_badly_laid_out_file_with_an_imported_type_fails_check() {
    let bad = "import a;\n\nfn f(e: a.E) -> i64 {\n  return   1;\n}\n";
    let root = project(
        "check_fmt_drift_qualified_type",
        &[
            ("src/a.mind", ENUM_MODULE),
            ("src/main.mind", MAIN),
            ("src/en.mind", bad),
        ],
    );
    let (ok, text) = run(&root, &["check", "src/en.mind"]);
    assert!(!ok, "check must fail like `fmt --check`:\n{text}");
    assert!(text.contains("fmt::drift"), "{text}");
    // And the rewrite `check` asks for keeps `a.E`.
    let (ok, text) = run(&root, &["fmt", "src/en.mind"]);
    assert!(ok, "{text}");
    let formatted = std::fs::read_to_string(root.join("src/en.mind")).expect("read");
    assert_eq!(
        formatted,
        "import a;\n\nfn f(e: a.E) -> i64 {\n    return 1;\n}\n"
    );
    // The formatted file has no drift left. (Without `cross-module-imports`
    // the qualified type itself is a separate type-check error.)
    let (_, text) = run(&root, &["check", "src/en.mind"]);
    assert!(!text.contains("fmt::drift"), "{text}");
}

#[test]
fn a_file_the_formatter_refuses_is_reported_not_passed_silently() {
    // `pub` before a `let` has no place in the tree, so the formatter refuses the file;
    // `check` must say so, with the place.
    let lost = "fn f() -> i64 {\n  pub let b = 2;\n  b\n}\n";
    let root = project("check_fmt_unformattable", &[("lost.mind", lost)]);
    let (ok, text) = run(&root, &["check", "lost.mind"]);
    assert!(text.contains("fmt::unformattable"), "{text}");
    assert!(text.contains("lost.mind:2:3"), "{text}");
    // The refusal is a warning: a file with no other finding passes.
    assert!(ok, "{text}");
}

/// The formatter written in MIND, which `mindc fmt` runs on x86-64 Linux, does not read this form
/// yet, so the one in Rust does the run. `check` asks for that run and is content behind it.
#[cfg(all(feature = "std-surface", target_os = "linux", target_arch = "x86_64"))]
#[test]
fn a_form_that_only_the_formatter_in_rust_reads_is_drift() {
    let form = "fn f() -> i64 {\n  return invariant x { d: 1 }\n}\n";
    let root = project("check_fmt_form_not_read", &[("form.mind", form)]);
    let (ok, text) = run(&root, &["check", "form.mind"]);
    assert!(!ok && text.contains("fmt::drift"), "{text}");
    assert!(!text.contains("fmt::unformattable"), "{text}");
    let (ok, text) = run(&root, &["fmt", "form.mind"]);
    assert!(ok, "{text}");
    // Only the type error of this file is left.
    let (ok, text) = run(&root, &["check", "form.mind"]);
    assert!(!ok && text.contains("[type_check::E2002]"), "{text}");
    assert!(!text.contains("fmt::"), "{text}");
}

/// Is the drift of a file a warning until 0.11? It is when the file has a form that 0.10.6 laid
/// out in another way or not at all. Each row of `LISTED` has one of those forms; a row of
/// `OTHER` has none and stays an error. Each file ends with a function that is not in the layout.
///
/// Mutants: `other_layout_or_none_in_0_10_6` that gives `false` fails the first list, and `true`
/// the second.
#[cfg(feature = "std-surface")]
#[test]
fn drift_is_a_warning_until_0_11_in_a_file_with_a_form_of_the_list() {
    const LISTED: &[&str] = &[
        "pub const K: i64 = 3;",
        "pub type A = i64;",
        "pub export { z }",
        "pub module m {\n    const K: i64 = 1;\n}",
        "fn f() {\n    loop {\n        break;\n    }\n}",
        "invariant iv {\n    description: \"x\"\n}",
        "type P {\n    a: i64,\n}",
        "module m {\n    module q {\n        const K: i64 = 1;\n    }\n}",
        "fn id<T>(x: T) -> T {\n    return x;\n}",
        "fn f() -> i64 {\n    let m = map<i64, i64>.new();\n    return 1;\n}",
        "fn f(t: i64) -> i64 {\n    return t.T;\n}",
        "fn f() -> i64 {\n    let s = b\"abc\";\n    return 1;\n}",
        "fn f(x: Tensor[f32, (2, 3)]) -> i64 {\n    return 1;\n}",
        "fn f(x: Tensor<F32, [2]>) -> i64 {\n    return 1;\n}",
        "extern \"C\" callconv(.c) {\n    fn g(a: i64) -> i64;\n}",
        "fn f() -> i64 {\n    extern \"C\" {\n        fn g(a: i64) -> i64;\n    }\n    return 1;\n}",
        "fn f() -> i64 {\n    trait T { fn g(self) -> i64 }\n    return 1;\n}",
        "fn f(n: i64) {\n    #[collapse]\n    for i in 0..n {\n        print(i);\n    }\n}",
        "trait T {\n    fn a(self: i64) -> i64\n}",
        "fn f(b: bool) -> i64 {\n    match b {\n        true => 1,\n        _ => 0,\n    }\n}",
        "fn f(b: bool) -> i64 {\n    match b {\n        x => {\n            x\n        }\n        false => 0,\n    }\n}",
        "fn f(b: bool, c: bool) -> i64 {\n    match b {\n        true if c => 1,\n        _ => 0,\n    }\n}",
        "fn f(v: (bool, i64)) -> i64 {\n    match v {\n        (true, x) => x,\n        _ => 0,\n    }\n}",
        "fn f(p: P) -> i64 {\n    match p {\n        P { f: f } => f,\n    }\n}",
        "fn f() -> i64 {\n    return z2(x=1);\n}",
        "fn f() -> i64 {\n    let g = |; x: i64| {\n        x + 1\n    };\n    return 1;\n}",
        "fn f() -> i64 {\n    let g = |; x: i64| -> i64 {\n        x + 1\n    };\n    return 1;\n}",
        "fn f() -> i64 {\n    return 'a';\n}",
        "fn f() -> i64 {\n    return '\\n';\n}",
        "fn f(n: i64) {\n    for i in 0 .. n {\n        print(i);\n    }\n}",
        "fn f(n: u64) {\n    for i in 0u64..n {\n        print(i);\n    }\n}",
    ];
    const OTHER: &[&str] = &[
        "const K: i64 = 3;",
        "pub struct S {\n    pub a: i64,\n}",
        "pub fn g() -> i64 {\n    return 1;\n}",
        "module m {\n    const K: i64 = 1;\n}",
        "enum E {\n    V,\n    W = 2,\n}",
        "extern \"C\" {\n    fn g(a: i64) -> i64;\n}",
        "fn f(a: i64) -> bool {\n    return a <= 1 && g(a, a == 1) && a != 2;\n}",
        "fn f(a: i64, b: i64) -> i64 {\n    if a == 1 || b == 2 {\n        return a | b;\n    }\n    return 0;\n}",
        "fn f(p: &mut P) {\n    p.x = 1;\n}",
        "fn f() {\n    while true {\n        break;\n    }\n}",
        "fn f(n: i64) -> bool {\n    match n {\n        0 => true,\n        _ => false,\n    }\n}",
        "fn f(n: i64) {\n    for i in 0..n {\n        print(i);\n    }\n}",
        "fn f(x: Tensor<f32, [2]>) -> i64 {\n    return 1;\n}",
    ];
    for (forms, passes) in [(LISTED, true), (OTHER, false)] {
        for form in forms {
            let text = format!("{form}\n\nfn z() -> i64 {{\n  return 1;\n}}\n");
            let root = project("check_fmt_drift_before_0_10_7", &[("m.mind", &text)]);
            let (ok, out) = run(&root, &["check", "--no-lint", "--no-typecheck", "m.mind"]);
            assert!(out.contains("fmt::drift"), "{form}\n{out}");
            assert!(out.contains("`mindc fmt`"), "{form}\n{out}");
            assert_eq!(ok, passes, "{form}\n{out}");
            assert_eq!(out.contains("error from 0.11"), passes, "{form}\n{out}");
        }
    }
}
