// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A value whose type has the width of its place and the other sign (`u64` and `i64`, `u32` and
//! `i32`) is taken with a warning that names the cast; a later release refuses it. A narrower
//! place, and a wider type that can not hold each value, stay refused.
//!
//! One narrower place is taken too, with the warning `narrowing`: the value is an integer of a
//! `let` without a written type, or a counter of a range with no written bound.
//!
//! The warning never stands at the place of an error, and `mindc check`, `mindc build` and `mindc
//! test` print it one time and end with status 0.
//!
//! Mutants that turn these tests red: `fault` gives no warning for the same width, or gives one for
//! a narrower place; the warning is an error; `settle` keeps a second warning of a value; the
//! warnings are not printed one time each; a `let` without a type keeps no mark; a written operand of
//! the same width keeps the mark; `narrowing` is not among the warnings that refuse nothing.

#![cfg(feature = "std-surface")]

use libmind::diagnostics::{Diagnostic, Severity};
use libmind::{parser, type_checker};

/// The type of the value, the type of the place: as wide, with the other sign.
const SAME: [(&str, &str); 9] = [
    ("u64", "i64"),
    ("i64", "u64"),
    ("i64", "usize"),
    ("u32", "i32"),
    ("i32", "u32"),
    ("u16", "i16"),
    ("i16", "u16"),
    ("u8", "i8"),
    ("i8", "u8"),
];

/// A narrower place, or a wider value of the other sign: some value is lost.
const NARROW: [(&str, &str); 5] = [
    ("i64", "u8"),
    ("u64", "i32"),
    ("i32", "u16"),
    ("i32", "u64"),
    ("u16", "i8"),
];

/// Each place of the rule; the value `v` has the type `F`, the place the type `T`.
const PLACES: [&str; 13] = [
    "module m { fn f(v: F) -> T { return v; } }",
    "fn f(v: F) -> T { return v; }",
    "fn f(v: F, k: bool) -> T { if k { return v; } let z: T = 1; return z; }",
    "fn f(v: F) -> T { v }",
    "fn f(v: F) -> i64 { let n: T = v; return 1; }",
    "fn f(v: F) -> i64 { let mut n: T = 1; n = v; return 1; }",
    "struct S { a: T }\nfn f(v: F) -> i64 { let s: S = S { a: v }; return 1; }",
    "struct S { a: T }\nfn f(v: F) -> i64 { let mut s: S = S { a: 1 }; s.a = v; return 1; }",
    "fn f(v: F) -> i64 { let a: [T; 2] = [v, 1]; return 1; }",
    "fn f(v: F) -> i64 { let mut a: [T; 2] = [1, 1]; a[0] = v; return 1; }",
    "fn g(n: T) -> i64 { return 1; }\nfn f(v: F) -> i64 { return g(v); }",
    "fn f(v: F) -> i64 { let t: (T, i64) = (v, 1); return 1; }",
    "const W: F = 5\nconst A: T = W\n",
];

fn check(source: &str) -> Vec<Diagnostic> {
    let module = parser::parse(source).unwrap_or_else(|e| panic!("{source}: {e:?}"));
    type_checker::check_module_types(&module, source, &Default::default())
}

fn is_warning(found: &Diagnostic) -> bool {
    matches!(found.severity, Severity::Warning) && found.code == "sign_change"
}

#[test]
fn each_place_of_the_same_width_warns_one_time() {
    for (from, to) in SAME {
        for place in PLACES {
            let source = place.replace('F', from).replace('T', to);
            let found = check(&source);
            assert!(
                found.len() == 1 && is_warning(&found[0]),
                "{source}: {found:?}"
            );
            let said = &found[0].message;
            // `usize` is `u64` in every form, and the message has that name.
            let named = |ty: &'static str| if ty == "usize" { "u64" } else { ty };
            let cast_to = format!("write `(..) as {}`", named(to));
            assert!(said.contains(&cast_to), "{said}");
            let of = format!("type `{}`", named(from));
            assert!(said.contains(&of), "{said}");
            assert!(said.contains("a later release refuses"), "{said}");
            let cast = source
                .replace("return v;", &format!("return v as {to};"))
                .replace("{ v }", &format!("{{ v as {to} }}"))
                .replace("= v;", &format!("= v as {to};"))
                .replace("a: v }", &format!("a: v as {to} }}"))
                .replace("[v, 1]", &format!("[v as {to}, 1]"))
                .replace("g(v)", &format!("g(v as {to})"))
                .replace("(v, 1)", &format!("(v as {to}, 1)"))
                .replace("= W\n", &format!("= W as {to}\n"));
            assert_eq!(check(&cast).len(), 0, "{cast}");
        }
    }
}

#[test]
fn each_narrower_place_still_refuses() {
    // A constant is judged by its value: each of these does not fit, and `5` fits each place.
    let too_big = ["300", "3000000000", "70000", "-1", "300"];
    for ((from, to), big) in NARROW.into_iter().zip(too_big) {
        for place in PLACES {
            let source = place.replace('F', from).replace('T', to);
            // The value of a constant is read with the table of the modules.
            if source.starts_with("const") && cfg!(feature = "cross-module-imports") {
                assert_eq!(check(&source).len(), 0, "{source}");
            }
            let source = source.replace("= 5\n", &format!("= {big}\n"));
            let found = check(&source);
            let refused = matches!(&found[..], [one] if matches!(one.severity, Severity::Error)
                && matches!(one.code, "E2001" | "E2004"));
            assert!(refused, "{source}: {found:?}");
        }
    }
}

#[test]
fn a_warning_and_an_error_at_two_places_are_both_reported() {
    let source = "fn f(y: u64) -> i64 {\n    let a: u8 = y;\n    return y;\n}\n";
    let found = check(source);
    assert_eq!(found.len(), 2, "{found:?}");
    assert_eq!(
        found.iter().filter(|d| is_warning(d)).count(),
        1,
        "{found:?}"
    );
    let line = |warning: bool| {
        let mut one = found.iter().filter(|d| is_warning(d) == warning);
        one.next().and_then(|d| d.span.as_ref()).map(|s| s.line)
    };
    assert_eq!((line(false), line(true)), (Some(2), Some(3)), "{found:?}");
}

/// One function with `body` behind `x`, a `let` without a written type.
fn unwritten(body: &str) -> String {
    format!(
        "struct S {{ a: u8 }}\nfn g(n: u8) -> i64 {{ return 1; }}\nfn w() -> i64 {{ return 5; }}\n\
         fn h() -> i32 {{ return 5; }}\nfn f(p: i64) -> i64 {{\n    let mut x = 0;\n    x = x + 7;\n    \
         {body}\n    return 1;\n}}\n"
    )
}

/// An integer that no `let` gave a type goes into a `u8` place: a warning for now, one for each.
const CUT: [&str; 18] = [
    "let y: u8 = x;",
    "let mut y: u8 = 1; y = x;",
    "return g(x);",
    "let s: S = S { a: x };",
    "let mut s: S = S { a: 1 }; s.a = x;",
    "let a: [u8; 2] = [x, 1];",
    "let mut a: [u8; 2] = [1, 1]; a[0] = x;",
    "let t: (u8, i64) = (x, 1);",
    "let k: u8 = 4; let y: u8 = x + k;",
    "let y: u8 = -(x * x);",
    "let y: u8 = if p > 0 { x } else { 2 };",
    "let v = if p > 0 { 1 } else { 2 }; let y: u8 = v;",
    "let v = w(); let y: u8 = v;",
    "let (i, j) = (0, 1); let y: u8 = i;",
    "let mut i = 0; while i < 4 { let y: u8 = i; i = i + 1; }",
    "for i in 0..4 { let y: u8 = i; }",
    "for i in 0..x { let y: u8 = i; }",
    "let v = p; let y: u8 = v + x;",
];

/// A width that the program wrote, and a wider place of the other sign: refused as before.
const WRITTEN: [&str; 9] = [
    "let n: i64 = 0; let y: u8 = n;",
    "let y: u8 = p;",
    "let y: u8 = w();",
    "let y: u8 = x + p;",
    "for i in 0..p { let y: u8 = i; }",
    "let t = (0, 1); let y: u8 = t.0;",
    "let a = [0, 1]; let y: u8 = a[0];",
    "for v in [1, 2] { let y: u8 = v; }",
    "let v = h(); let y: u64 = v;",
];

#[test]
fn a_let_without_a_type_is_cut_with_a_warning() {
    for body in CUT {
        let source = unwritten(body);
        let found = check(&source);
        assert!(
            matches!(&found[..], [one] if one.code == "narrowing"
                && matches!(one.severity, Severity::Warning)
                && one.message.contains("write `(..) as u8`")),
            "{body}: {found:?}"
        );
    }
    let tail = "fn f() -> i32 { let mut x = 0\n x = x + 1\n x }\n";
    let found = check(tail);
    assert!(
        matches!(&found[..], [one] if one.code == "narrowing"),
        "{found:?}"
    );
    for body in WRITTEN {
        let found = check(&unwritten(body));
        assert!(
            matches!(&found[..], [one] if one.code == "E2001"),
            "{body}: {found:?}"
        );
    }
    // The place has the type of the value, or holds it: nothing to say.
    for body in [
        "let y: i64 = x;",
        "let y: u8 = x as u8;",
        "let n: u8 = 1; let v = n; let y: u8 = v;",
    ] {
        assert_eq!(check(&unwritten(body)).len(), 0, "{body}");
    }
    // A marked loop is one statement for the check, and gets the answer of the loop.
    for mark in ["", "#[collapse]"] {
        let source = format!(
            "fn f() -> i64 {{\n    let k = 3;\n    let mut s: i32 = 0;\n    {mark}\n    \
             for i in 0..4 {{ s = s + i * k; }}\n    return s as i64;\n}}\n"
        );
        let mut module = parser::parse(&source).expect("parse");
        // The sum has 32 bits: the marked loop runs as it is written, with one warning.
        let (told, _) = libmind::opt::collapse::collapse_module(&mut module, &source, None);
        assert_eq!(told.len(), usize::from(!mark.is_empty()), "{told:?}");
        assert!(
            told.iter()
                .all(|one| one.code == "E2201" && matches!(one.severity, Severity::Warning)),
            "{told:?}"
        );
        let found = type_checker::check_module_types(&module, &source, &Default::default());
        assert!(
            !found.is_empty() && found.iter().all(|one| one.code == "narrowing"),
            "{mark}: {found:?}"
        );
    }
}

#[cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]
mod common;

/// The programs that the compiler builds and runs.
#[cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]
mod programs {
    use super::common::{self, project_parity::assert_both};
    use std::path::Path;
    use std::process::Command;

    /// Fourteen stores with another sign, one in each function and constant.
    const DECLS: &str = "struct S { v: i64 }\n\
        fn res(y: u64) -> i64 { return y; }\n\
        fn asn(y: u64) -> i64 { let mut a: i64 = 1; a = y / 2 + y / 2; return a; }\n\
        fn fld(y: u64) -> i64 { let s: S = S { v: y }; return s.v >> 1; }\n\
        fn elm(y: u64) -> i64 { let a: [i64; 2] = [y, 1]; return a[0] / 2; }\n\
        fn take(n: i64) -> i64 { return n % 10; }\n\
        fn arg(y: u64) -> i64 { return take(y); }\n\
        const W: u64 = 18446744073709551613\n\
        const A: i64 = W\n\
        fn ulet(k: i64) -> i64 { let n: u64 = k; return (n >> 60) as i64; }\n\
        fn g(k: i64) -> u64 { return k; }\n\
        fn ures(k: i64) -> i64 { return (g(k) / 2) as i64; }\n\
        fn a32(x: u32) -> i32 { return x; }\n\
        fn b32(x: i32) -> u32 { return x; }\n\
        fn a8(x: u8) -> i8 { return x; }\n\
        fn b8(x: i8) -> u8 { return x; }\n\
        fn a16(x: u16) -> i16 { return x; }\n\
        fn b16(x: i16) -> u16 { return x; }\n";

    /// A call and the value that 0.10.6 gives for it in the MLIR executable.
    const VALUES: [(&str, &str); 14] = [
        ("res((0 - 1) as u64)", "(0 - 1)"),
        ("asn((0 - 1) as u64)", "(0 - 2)"),
        ("fld((0 - 1) as u64)", "(0 - 1)"),
        ("elm((0 - 7) as u64)", "(0 - 3)"),
        ("arg((0 - 17) as u64)", "(0 - 7)"),
        ("A", "(0 - 3)"),
        ("ulet(0 - 1)", "15"),
        ("ures(0 - 4)", "9223372036854775806"),
        ("a32(4294967295 as u32) as i64", "(0 - 1)"),
        ("b32((0 - 1) as i32) as i64", "4294967295"),
        ("a8(200 as u8) as i64", "(0 - 56)"),
        ("b8((0 - 1) as i8) as i64", "255"),
        ("a16(65535 as u16) as i64", "(0 - 1)"),
        ("b16((0 - 2) as i16) as i64", "65534"),
    ];

    /// The output of `mindc ARGS` in `dir`, which ends with status 0.
    fn said(dir: &Path, args: &[&str]) -> String {
        let out = Command::new(common::require_mindc())
            .current_dir(dir)
            .args(args)
            .output()
            .expect("spawn mindc");
        let text = String::from_utf8_lossy(&[out.stdout, out.stderr].concat()).into_owned();
        assert!(out.status.success(), "{args:?}:\n{text}");
        text
    }

    /// `check`, `build` and `test` of the project end with status 0 and name `count` warnings;
    /// `tests` are the files of each `mindc test` run.
    fn warns(name: &str, main: &str, modules: &[(&str, &str)], tests: &[&[&str]], count: usize) {
        names(name, "sign_change", main, modules, tests, count);
    }

    fn names(
        name: &str,
        code: &str,
        main: &str,
        modules: &[(&str, &str)],
        tests: &[&[&str]],
        count: usize,
    ) {
        let dir = tempfile::tempdir().expect("scratch folder");
        let put = |file: &str, text: &str| std::fs::write(dir.path().join(file), text);
        std::fs::create_dir(dir.path().join(".git")).expect("project boundary");
        let manifest =
            "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n";
        put("Mind.toml", manifest).expect("write");
        put("main.mind", main).expect("write");
        for (module, source) in modules {
            put(&format!("{module}.mind"), source).expect("write");
        }
        let mut runs = vec![
            vec!["check", "--no-fmt", "--no-lint", "."],
            vec!["build", "--backend", "mlir", "--emit=binary", "--no-cache"],
        ];
        runs.extend(tests.iter().map(|files| [&["test"][..], files].concat()));
        for args in &runs {
            let text = said(dir.path(), args);
            let found = text.matches(code).count();
            assert_eq!(found, count, "{name} {args:?}:\n{text}");
        }
    }

    #[test]
    fn the_values_are_those_of_0_10_6() {
        let mut score = String::from("fn score() -> i64 {\n");
        for (at, (call, value)) in VALUES.iter().enumerate() {
            let code = 10 + at;
            score.push_str(&format!("    if {call} != {value} {{ return {code}; }}\n"));
        }
        score.push_str("    return 1;\n}\n");
        let program = format!("{DECLS}{score}");
        assert_both("sign_warning_values", &program, &[], 1);
        let main = format!(
            "{program}fn main() -> i64 {{\n    return score();\n}}\n#[test]\nfn t() {{\n    \
             assert score() == 1, \"score\";\n}}\n"
        );
        warns("values", &main, &[], &[&["main.mind"]], VALUES.len());
    }

    /// Programs that 0.10.6 runs: a `let` without a type feeds a narrower place.
    #[test]
    fn a_let_without_a_type_gives_the_value_of_0_10_6() {
        let program = "struct S { a: i8 }\n\
            fn take(v: u8) -> i64 { return v as i64; }\n\
            fn tail() -> i32 { let mut x = 0\n x = x + 1\n x }\n\
            fn score() -> i64 {\n\
                let mut x = 0; x = x + 200; if take(x) != 200 { return 2; }\n\
                let v = -5; let s: S = S { a: v }; if s.a as i64 != v { return 3; }\n\
                let w = 40000; let mut a: [u16; 2] = [1, 2]; a[0] = w;\n\
                if a[0] as i64 != 40000 { return 4; }\n\
                let c = 300; let cut: u8 = c; if cut as i64 != 44 { return 5; }\n\
                let mut i = 0; let mut b: [u8; 4] = [0, 0, 0, 0];\n\
                while i < 4 { b[i] = i; i = i + 1; }\n\
                for j in 0..4 { b[j] = j + 1; }\n\
                if b[3] as i64 != 4 { return 6; }\n\
                if tail() as i64 != 1 { return 7; }\n\
                return 1;\n\
            }\n";
        assert_both("let_narrowing_values", program, &[], 1);
        let main = format!(
            "{program}fn main() -> i64 {{\n    return score();\n}}\n#[test]\nfn t() {{\n    \
             assert score() == 1, \"score\";\n}}\n"
        );
        names("narrowing", "narrowing", &main, &[], &[&["main.mind"]], 7);
    }

    /// Two test files read `shared`: its warning is still one.
    #[test]
    fn a_module_with_two_readers_warns_one_time() {
        let lib = "pub fn low(y: u64) -> i64 {\n    return y;\n}\n";
        let reader = |name: &str| {
            format!(
                "import shared;\npub fn {name}() -> i64 {{\n    return shared.low(3 as u64);\n}}\n\
                 #[test]\nfn t_{name}() {{\n    assert {name}() == 3, \"low\";\n}}\n"
            )
        };
        let (a, b) = (reader("fa"), reader("fb"));
        let main = "import a;\nimport b;\nfn main() -> i64 {\n    return fa() + fb();\n}\n\
                    #[test]\nfn t() {\n    assert fa() + fb() == 6, \"sum\";\n}\n";
        let modules = [("shared", lib), ("a", &a), ("b", &b)];
        let tests: [&[&str]; 2] = [&["main.mind"], &["a.mind", "b.mind"]];
        warns("two_readers", main, &modules, &tests, 1);
    }
}
