// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A variant takes exactly the parts that it declares: E2007 for a call with another number,
//! E2001 for a `match` pattern that names another number. `@` marks the place.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test parts_counted_check`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{
    Outcome, assert_both, assert_build, assert_wrong_program, build_outcome, can_build, eval_passes,
};
use std::process::Command;

const ENUM: &str = "enum S { A, B(i64, i64), C(i64), }\n";
const ARMS: &str = "match s { S::A => 9, S::B(x, y) => x * 10 + y, S::C(z) => z, }";

/// Exit status and all output of `mindc check` for one source.
fn check(stem: &str, src: &str) -> (Option<i32>, String) {
    let file = common::scratch_dir(stem).join("main.mind");
    std::fs::write(&file, src).expect("write fixture");
    let out = Command::new(common::require_mindc())
        .args(["check", "--no-fmt", "--no-lint"])
        .arg(&file)
        .output()
        .expect("spawn mindc check");
    let mut log = String::from_utf8_lossy(&out.stdout).into_owned();
    log.push_str(&String::from_utf8_lossy(&out.stderr));
    (out.status.code(), log)
}

/// One diagnostic, with `code` at the `@`; `None` when it is so.
fn missed(stem: &str, marked: &str, code: &str) -> Option<String> {
    let at = marked.find('@').expect("a mark");
    let line = marked[..at].matches('\n').count() + 1;
    let column = at - marked[..at].rfind('\n').map_or(0, |n| n + 1) + 1;
    let (status, log) = check(stem, &marked.replacen('@', "", 1));
    let errors: Vec<&str> = log.lines().filter(|l| l.contains(": error: ")).collect();
    let place = format!("main.mind:{line}:{column}: error: ");
    let good = status == Some(1)
        && errors.len() == 1
        && errors[0].contains(&place)
        && errors[0].ends_with(&format!("::{code}]"));
    (!good).then(|| format!("{stem}: want {code} at {line}:{column}, got {status:?}\n{log}"))
}

/// Every `(stem, statements of main)` behind `decls` is refused with `code`.
fn all_refused(decls: &str, code: &str, cases: &[(&str, &str)]) {
    let bad: Vec<String> = cases
        .iter()
        .filter_map(|(stem, body)| {
            let src = format!("{decls}fn main() -> i64 {{\n {body}\n}}\n");
            missed(&format!("pc_{stem}"), &src, code)
        })
        .collect();
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn a_variant_with_another_count_is_e2007() {
    all_refused(
        ENUM,
        "E2007",
        &[
            ("few", "let s = @S::B(1);\n return 0;"),
            ("many", "let s = @S::C(1, 2);\n return 0;"),
            ("empty", "let s = @S::B();\n return 0;"),
            ("unit", "let s = @S::A(1);\n return 0;"),
            ("nested", "let o = Some(@S::B(1));\n return 0;"),
            ("lines", "// S::B(1)\n let s = @S::B(\n 1\n );\n return 0;"),
            ("dead", "if false {\n let s = @S::B(1);\n }\n return 0;"),
            (
                "loop",
                "let mut c: i64 = 0;\n while c == 0 { let s = @S::B(1); c = 1; }\n return 0;",
            ),
            (
                "closure",
                "let k: i64 = 1;\n let g = |k; x: i64| -> i64 { let s = @S::B(x); 0 };\n return g(k);",
            ),
            ("bare", "let s = @B(1);\n return 0;"),
            ("some", "let o = @Some(1, 2);\n return 0;"),
            ("none", "let o: Option<i64> = @None(1);\n return 0;"),
            ("ok", "let r: Result<i64, i64> = @Ok(1, 2);\n return 0;"),
            ("err", "let r: Result<i64, i64> = @Err();\n return 0;"),
            ("full_name", "let o = @Option::Some(1, 2);\n return 0;"),
            (
                "value_of_the_name",
                "let S = 5;\n let o = @S.B();\n return 0;",
            ),
        ],
    );
    // A constant takes no variant with parts at all, so the second error stands at the same place.
    let constant = format!("{ENUM}const K: S = S::B(1);\nfn main() -> i64 {{\n return 0;\n}}\n");
    let (status, log) = check("pc_const", &constant);
    let first = log.lines().find(|line| line.contains(": error: "));
    let named = first.is_some_and(|l| l.contains("main.mind:2:14: ") && l.ends_with("::E2007]"));
    assert!(status == Some(1) && named, "{log}");
    let alias =
        format!("{ENUM}type T = S;\nfn main() -> i64 {{\n let s = @T::B(1);\n return 0;\n}}\n");
    assert_eq!(missed("pc_alias", &alias, "E2007"), None);
    // A record of the name with no such method: the call still names the variant.
    let bare = format!(
        "struct P {{ v: i64, }}\n{ENUM}fn main() -> i64 {{\n let S = P {{ v: 7 }};\n let o = @S.B();\n return 0;\n}}\n"
    );
    assert_eq!(missed("pc_no_method", &bare, "E2007"), None);
}

#[test]
fn a_pattern_with_another_count_is_e2001() {
    let bad: Vec<String> = [
        ("few", "S::B(1, 2)", "@S::B(x) => x"),
        ("many", "S::C(1)", "@S::C(x, y) => x + y"),
        ("two_arms", "S::B(1, 2)", "S::A => 1, @S::B(x) => x"),
        ("guard", "S::B(1, 2)", "S::C(x) if x > 0 => x, @S::B(x, y, z) => y"),
        ("unit", "S::A", "@S::A(x) => x"),
        ("comment", "S::A", "// S::B(x) => x\n @S::B( // S::B(x)\n x) => x"),
        ("lines", "S::B(1, 2)", "@S::B(\n x\n ) => x"),
    ]
    .iter()
    .filter_map(|(stem, value, arm)| {
        let src = format!(
            "{ENUM}fn main() -> i64 {{\n let s = {value};\n return match s {{ {arm}, _ => 9, }};\n}}\n"
        );
        missed(&format!("pc_pat_{stem}"), &src, "E2001")
    })
    .collect();
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    all_refused(
        ENUM,
        "E2001",
        &[
            (
                "pat_nested",
                "let o = Some(S::B(1, 2));\n return match o { Some(S::A) => 1, Some(@S::B(x)) => x, _ => 9, };",
            ),
            (
                "pat_some",
                "let o = Some(1);\n return match o { @Some(x, y) => x, None => 9, };",
            ),
            (
                "pat_none",
                "let o = Some(1);\n return match o { Some(x) => x, @None(y) => 9, };",
            ),
        ],
    );
}

#[test]
fn the_declared_counts_pass() {
    for (stem, decls, body) in [
        ("variant", ENUM, format!("let s = S::B(\n 1, // S::B(1)\n 2,\n );\n return {ARMS};")),
        ("inner_commas", ENUM, format!("let s = S::B(two(1, 2), two(3, 4));\n return {ARMS};")),
        ("tuple_part", "enum T { V((i64, i64)), }\n", "let t = T::V((1, 2));\n return match t { T::V((a, b)) => a + b, };".to_string()),
        ("function_named_like_a_variant", "enum T { Y, Z, }\nfn Z(a: i64, b: i64) -> i64 { return a + b; }\n", "return Z(3, 4);".to_string()),
        ("no_name_in_a_pattern", ENUM, "let s = S::B(1, 2);\n let k = match s { S::B => 4, _ => 9, };\n return match s { S::B() => k, _ => 9, };".to_string()),
        ("value_named_like_an_enum", "struct P { v: i64, }\ntrait G { fn C(self) -> i64 }\nenum F { C(i64), D, }\nimpl G for P { fn C(self) -> i64 { return 70; } }\n", "let F = P { v: 7 };\n return F.C();".to_string()),
        ("closure_named_like_a_variant", ENUM, "let k: i64 = 1;\n let B = |k; x: i64| -> i64 { x + k };\n return B(3);".to_string()),
    ] {
        let src = format!(
            "{decls}fn two(a: i64, b: i64) -> i64 {{ return a + b; }}\nfn main() -> i64 {{\n {body}\n}}\n"
        );
        let (status, log) = check(&format!("pc_right_{stem}"), &src);
        assert_eq!(status, Some(0), "{stem}: a right program\n{log}");
    }
}

/// The function of a module wins over a variant of the same name.
#[test]
fn a_module_function_named_like_a_variant_passes() {
    let dir = common::scratch_dir("pc_module_function");
    std::fs::create_dir_all(dir.join("src")).expect("source folder");
    let put = |name: &str, text: &str| std::fs::write(dir.join(name), text).expect("write");
    put(
        "Mind.toml",
        "[package]\nname = \"p\"\nversion = \"1.0.0\"\nedition = \"2026\"\n",
    );
    put(
        "src/a.mind",
        "pub fn X(n: i64, k: i64) -> i64 { return n + k; }\n",
    );
    put(
        "src/main.mind",
        "import a;\nenum A { X, Y, }\nfn main() -> i64 { return a.X(7, 1) + X(3, 4); }\n",
    );
    let out = Command::new(common::require_mindc())
        .args(["check", "--no-fmt", "--no-lint", "."])
        .current_dir(&dir)
        .output()
        .expect("spawn mindc check");
    let log = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "{log}");
}

#[test]
fn every_engine_refuses_the_count() {
    let lib = "pub enum E { A, B(i64, i64), }";
    let few = "import lib_a;\nfn score() -> i64 { let e = E::B(1); return match e { E::A => 9, E::B(x, y) => x * 10 + y, }; }";
    assert_wrong_program("pc_engines_variant", few, &[("lib_a", lib)], "E2007");
    let full = "import lib_a;\nfn score() -> i64 { let e = lib_a.E::B(1); return match e { E::A => 9, E::B(x, y) => x * 10 + y, }; }";
    assert_wrong_program("pc_engines_full", full, &[("lib_a", lib)], "E2007");
    let bare = "import lib_a;\nfn score() -> i64 { let e: E = B(1); return match e { E::A => 9, E::B(x, y) => x * 10 + y, }; }";
    assert_wrong_program("pc_engines_bare", bare, &[("lib_a", lib)], "E2007");
    let arm = "import lib_a;\nfn score() -> i64 { let e = E::B(1, 2); return match e { E::A => 9, E::B(x) => x, }; }";
    assert_wrong_program("pc_engines_arm", arm, &[("lib_a", lib)], "E2001");
}

/// A value with the name of an enum is read, not the enum: the method of its record is called.
#[test]
fn a_method_of_a_record_named_like_an_enum_is_called() {
    let main = "struct P { v: i64, }\nfn p_C(self: P) -> i64 { return self.v * 10; }\nenum F { C(i64), D, }\nfn score() -> i64 {\n let F = P { v: 7 };\n return F.C();\n}\n";
    assert_both("pc_record_named_like_an_enum", main, &[], 70);
}

const P: &str = "struct P { v: i64, }\nenum F { C(i64), D, }\n";
const METHOD: &str = "fn p_C(self: P) -> i64 { return self.v * 10; }\n";

/// The same method, where the call or the record stands below the top of the file.
#[test]
fn the_method_of_a_record_is_called_below_the_top_of_a_file() {
    let call = "let F = P { v: 7 };\n return F.C();";
    let block = format!(
        "{P}{METHOD}module m {{\n fn g() -> i64 {{\n {call}\n }}\n}}\nfn score() -> i64 {{ return g(); }}\n"
    );
    assert_both("pc_record_in_a_block", &block, &[], 70);
    let of_impl = format!(
        "{P}{METHOD}trait G {{ fn run(self) -> i64 }}\nstruct Q {{ n: i64, }}\nimpl G for Q {{\n fn run(self) -> i64 {{\n {call}\n }}\n}}\nfn score() -> i64 {{\n let q = Q {{ n: 1 }};\n return q.run();\n}}\n"
    );
    // `mindc test` runs no `impl` and no closure.
    assert_build("pc_record_in_an_impl", &of_impl, &[], 70);
    let closure = format!(
        "{P}{METHOD}fn score() -> i64 {{\n let k: i64 = 1;\n let g = |k; x: i64| -> i64 {{\n let F = P {{ v: 7 }};\n F.C() + x + k\n }};\n return g(3);\n}}\n"
    );
    assert_build("pc_record_in_a_closure", &closure, &[], 74);
}

#[test]
fn a_written_type_and_a_generic_receiver_count() {
    let written = format!(
        "{P}{METHOD}struct H {{ items: array<P>, }}\nfn score() -> i64 {{\n let h = H {{ items: [P {{ v: 7 }}] }};\n let F: P = h.items[0];\n return F.C();\n}}\n"
    );
    assert_both("pc_record_with_a_written_type", &written, &[], 70);
    let generic = format!(
        "{P}fn p_C<T>(self: T) -> i64 {{ return 71; }}\nfn score() -> i64 {{\n let F = P {{ v: 7 }};\n return F.C();\n}}\n"
    );
    // Known limit, as in 0.10.6: the build makes no instance of a generic method and ends at the
    // linker. `mindc test` gives the value.
    let (ok, log) = eval_passes("pc_record_with_a_generic_receiver", &generic, &[], 71);
    assert!(ok, "{log}");
}

/// The record, the method or both stand in an import.
#[test]
fn a_method_of_a_record_of_an_import_is_called() {
    let lib: &[(&str, &str)] = &[(
        "leaf",
        "pub struct P { v: i64, }\npub fn p_C(self: P) -> i64 { return self.v * 10; }\n",
    )];
    for (stem, literal) in [("full", "leaf.P { v: 7 }"), ("bare", "P { v: 7 }")] {
        let main = format!(
            "import leaf;\nenum F {{ C(i64), D, }}\nfn score() -> i64 {{\n let F = {literal};\n return F.C();\n}}\n"
        );
        assert_both(&format!("pc_record_of_an_import_{stem}"), &main, lib, 70);
    }
    // No file declares the method: the program gives no value.
    if can_build() {
        let none: &[(&str, &str)] = &[("leaf", "pub struct P { v: i64, }\n")];
        let main = "import leaf;\nenum F { C(i64), D, }\nfn score() -> i64 {\n let F = leaf.P { v: 7 };\n return F.C();\n}\n";
        let built = build_outcome("pc_record_without_the_method", main, none);
        assert!(matches!(built, Outcome::Refused(_)), "no method, no value");
    }
}

#[test]
fn a_record_without_the_method_stays_e2007() {
    all_refused(
        P,
        "E2007",
        &[("no_method", "let F = P { v: 7 };\n return @F.C();")],
    );
}

/// What is refused of a pattern inside another one is named there, not at the arm.
#[test]
fn a_refusal_of_a_nested_pattern_stands_at_that_pattern() {
    let decls = "enum S { A, B(i64), }\nenum R { Rect { w: i64 }, E, }\n";
    for (code, cases) in [
        (
            "E2008",
            [
                (
                    "shape",
                    "let o = Some(S::B(1));\n return match o { Some(@S::Q(x)) => x, _ => 9, };",
                ),
                (
                    "field",
                    "let o = Some(R::E);\n return match o { Some(@R::Rect { z }) => 1, _ => 9, };",
                ),
            ],
        ),
        (
            "E2301",
            [
                (
                    "none",
                    "let o = Some(Some(1));\n return match o { Some(@None) => 1, _ => 9, };",
                ),
                (
                    "name",
                    "let o = Some(S::A);\n return match o { Some(@A) => 1, _ => 9, };",
                ),
            ],
        ),
    ] {
        all_refused(decls, code, &cases);
    }
}
