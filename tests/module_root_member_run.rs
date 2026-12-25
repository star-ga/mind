// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A call written `main.f()` after `import main;` reaches the function of the root file.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test
//!        module_root_member_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{
    Modules, assert_both, assert_build, assert_refused, check, eval_passes,
};
use common::{require_mindc, scratch_dir};
use std::process::Command;

const MAIN: &str =
    "import b;\npub fn helper() -> i64 { return 5; }\nfn score() -> i64 { return b.run(); }";
const CALL: &str = "import main;\npub fn run() -> i64 { return main.helper(); }\n";

fn accepted(stem: &str, main: &str, modules: Modules) {
    let (status, log) = check(stem, main, modules);
    assert_eq!(status, 0, "{stem}: check\n{log}");
}

fn runs(stem: &str, main: &str, modules: Modules, expected: i64) {
    accepted(stem, main, modules);
    assert_build(stem, main, modules, expected);
    // `mindc test` does not know the root file by the name `main`, as in 0.10.6: it says so.
    let (passed, log) = eval_passes(stem, main, modules, expected);
    assert!(!passed && log.contains("E2002"), "{stem}: {log}");
}

#[test]
fn a_function_of_the_root_file_is_called_with_main() {
    runs("root_member", MAIN, &[("b", CALL)], 5);
    let main = MAIN.replace("pub fn helper", "fn helper");
    runs("root_member_private", &main, &[("b", CALL)], 5);
    let renamed = "import main as m;\npub fn run() -> i64 { return m.helper(); }\n";
    assert_both("root_member_renamed", MAIN, &[("b", renamed)], 5);
}

// The root file has no `g`: the function of another module is not the one of `main`.
#[test]
fn a_function_that_another_module_has_is_not_called_with_main() {
    let main = "import b;\nimport c;\nfn score() -> i64 { return b.run(); }";
    let b = "import main;\npub fn run() -> i64 { return main.g(); }\n";
    let modules: Modules = &[("b", b), ("c", "pub fn g() -> i64 { return 3; }\n")];
    assert_refused("root_member_behind", main, modules, &["E2002", "`main.g`"]);
}

// Nothing later would check the function of `c`, its end or its marks.
#[test]
fn a_function_that_the_root_file_passes_on_is_not_called_with_main() {
    let main = "pub import c;\nimport b;\nfn score() -> i64 { return b.run(); }";
    let b = "import main;\npub fn run() -> i64 { return main.g(); }\n";
    let c = "pub fn g() -> i64 { let mut v: array<i64> = [1]; v.push(4) }\n";
    let modules: Modules = &[("b", b), ("c", c)];
    assert_refused(
        "root_member_passed_on",
        main,
        modules,
        &["E2002", "`main.g`"],
    );
}

// The value of a constant is lowered in its reader, whose own `f` would answer.
#[test]
fn the_value_of_a_constant_does_not_call_with_main() {
    let main = "import b;\nimport c;\npub fn f() -> i64 { return 5; }\n\
                fn score() -> i64 { return c.run(); }";
    let modules: Modules = &[
        (
            "b",
            "import main;\nimport d;\npub const K: i64 = main.f();\n",
        ),
        (
            "c",
            "import b;\nfn f() -> i64 { return 9; }\npub fn run() -> i64 { return b.K; }\n",
        ),
        (
            "d",
            "fn f() -> i64 { return 7; }\npub fn g() -> i64 { return f(); }\n",
        ),
    ];
    assert_refused(
        "root_member_in_constant",
        main,
        modules,
        &["E2002", "`main.f`"],
    );
    // One function further the call is right, and the constant that calls it is not: the `g` of
    // `e` has the same text, and another `f`.
    let main = "import b;\nimport c;\nimport e;\npub fn f() -> i64 { return 5; }\n\
                fn score() -> i64 { return c.run(); }";
    let modules: Modules = &[
        (
            "b",
            "import main;\nfn g() -> i64 { return main.f(); }\npub const K: i64 = g();\n",
        ),
        ("c", "import b;\npub fn run() -> i64 { return b.K; }\n"),
        (
            "e",
            "fn f() -> i64 { return 9; }\npub fn g() -> i64 { return f(); }\n",
        ),
    ];
    assert_refused(
        "root_member_in_called",
        main,
        modules,
        &["`g` is another function"],
    );
}

#[test]
fn a_function_of_the_reading_file_never_answers_for_main() {
    let main = "import b;\npub fn f() -> i64 { return 2; }\nfn score() -> i64 { return b.run(); }";
    let call = "pub fn run() -> i64 { return main.f(); }\n";
    let b = format!("import main;\n{call}");
    runs("root_member_no_own", main, &[("b", &b)], 2);
    let b = format!("import main;\nmodule inner {{\n    fn f() -> i64 {{ return 1; }}\n}}\n{call}");
    let (status, log) = check("root_member_own", main, &[("b", &b)]);
    assert_ne!(status, 0, "check accepts `main.f` beside an own `f`\n{log}");
    for needle in ["E2002", "`main.f`"] {
        assert!(log.contains(needle), "{needle:?} is absent\n{log}");
    }
}

// The build alone: std.posix has a function of the name too.
#[test]
fn a_name_that_std_has_too_still_means_the_root_file() {
    let main = "import b;\npub fn umask(x: i64) -> i64 { return x + 4; }\n\
                fn score() -> i64 { return b.run(); }";
    let b = "import std.posix;\nimport main;\npub fn run() -> i64 { return main.umask(1); }\n";
    accepted("root_member_std_name", main, &[("b", b)]);
    assert_build("root_member_std_name", main, &[("b", b)], 5);
}

// A declared list keys `src/main.mind` by its folder, so the table has no root file.
#[test]
fn a_call_with_main_stays_refused_where_the_table_has_no_root_file() {
    let dir = scratch_dir("module_root_member").join("no_root");
    std::fs::create_dir_all(dir.join("src")).expect("source folder");
    std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
    let put = |name: &str, text: &str| std::fs::write(dir.join(name), text).expect("write");
    put(
        "Mind.toml",
        "[package]\nname = \"p\"\nversion = \"0.1.0\"\n[build]\nentry = \"src/main.mind\"\n\
         [targets.cpu]\nbackend = \"cpu\"\nsources = [\"src/b.mind\", \"src/main.mind\"]\n",
    );
    put(
        "src/main.mind",
        "import b;\npub fn vec_len(n: i64) -> i64 { return n; }\n\
         fn main() -> i64 { return b.run(); }\n",
    );
    put(
        "src/b.mind",
        "import main;\npub fn run() -> i64 { return main.vec_len(5); }\n",
    );
    let out = Command::new(require_mindc())
        .args(["build", "--backend", "mlir", "--emit=binary", "--no-cache"])
        .arg(format!("--out={}", dir.join("p.bin").display()))
        .current_dir(&dir)
        .output()
        .expect("spawn mindc build");
    let log =
        String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "the build takes the call\n{log}");
    for needle in ["E2002", "`main.vec_len`"] {
        assert!(log.contains(needle), "{needle:?} is absent\n{log}");
    }
}

#[test]
fn a_call_with_main_keeps_the_refusals_of_a_call_of_a_module() {
    let main = "import b;\npub fn put(x: i64) -> i64 { let mut v: array<i64> = [1]; v.push(x) }\n\
                fn score() -> i64 { return b.run(); }";
    let b = "import main;\npub fn run() -> i64 { return main.put(4); }\n";
    assert_refused(
        "root_member_unread_end",
        main,
        &[("b", b)],
        &["E2002", "`main.put`"],
    );
    // The tail call hands the same end on, one function further.
    let b = "import main;\npub fn run() -> i64 { main.put(4) }\n";
    assert_refused(
        "root_member_end_handed_on",
        main,
        &[("b", b)],
        &["E2002", "`main.put`"],
    );
    let renamed = "import main as m;\npub fn run() -> i64 { return m.put(4); }\n";
    assert_refused(
        "root_member_renamed_end",
        main,
        &[("b", renamed)],
        &["E2002", "`m.put`"],
    );
    let main =
        "import b;\npub fn tick() -> i64 { return 1; }\nfn score() -> i64 { return b.run(); }";
    let b = "import main;\n#[deterministic]\npub fn run() -> i64 { return main.tick(); }\n";
    let needles = &["is `#[deterministic]` but calls non-deterministic `tick`"];
    assert_refused("root_member_unmarked", main, &[("b", b)], needles);
}
