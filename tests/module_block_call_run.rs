// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A call of an imported module beside a function of a `module` block with the same name: the
//! build refuses it where it sees another value, warns where it can not see, else says nothing.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test
//!        module_block_call_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{Modules, assert_both, assert_refused, check, eval_passes};
use common::{gate, require_mindc, scratch_dir};
use std::process::Command;

/// The build refuses at `line` of the file, `check` accepts and `mindc test`, which keeps the
/// two functions apart, gives `meant`.
fn refused_at(stem: &str, main: &str, modules: Modules, line: u32, meant: i64) {
    let place = format!("main.mind:{line}:");
    let needles = &["imported_local_fn_collision", "`f`", place.as_str()];
    assert_refused(stem, main, modules, needles);
    let (status, log) = check(stem, main, modules);
    assert_eq!(status, 0, "{stem}: check\n{log}");
    let (ok, log) = eval_passes(stem, main, modules, meant);
    assert!(ok, "{stem}: mindc test must give {meant}:\n{log}");
}

#[test]
fn one_name_is_compared_again_for_another_pair_of_modules() {
    let d = (
        "d",
        "fn g() -> i64 { return 5; }\npub fn h() -> i64 { return g(); }\n",
    );
    let a = (
        "a",
        "import d;\nfn g() -> i64 { return 1; }\npub fn f() -> i64 { return g() + d.h(); }\n",
    );
    let main = "import a;\nfn g() -> i64 { return 1; }\nfn h() -> i64 { return g(); }\n\
                module inner {\n    fn f() -> i64 { return g() + h(); }\n}\n\
                fn score() -> i64 { return a.f(); }";
    refused_at("seen_pair", main, &[a, d], 5, 6);
}

const F: (&str, &str) = ("a", "pub fn f() -> i64 { return 2; }\n");
const BLOCK: &str = "import a;\nmodule inner {\n    fn f() -> i64 { return 1; }\n}\n";

#[test]
fn a_call_in_the_body_of_a_method_is_reached_through_the_method_call() {
    let main = format!(
        "{BLOCK}struct P {{ x: i64 }}\nfn p_get(p: P) -> i64 {{ return a.f(); }}\n\
         fn score() -> i64 {{ let p: P = P {{ x: 0 }}; return p.get(); }}"
    );
    refused_at("method_body", &main, &[F], 3, 2);
}

#[test]
fn a_type_written_with_its_module_means_the_type_of_that_module() {
    let left = ("left/c", "pub type T = i64;\n");
    let right = ("right/c", "pub type T = u8;\n");
    let a = (
        "a",
        "import right.c;\npub fn f(x: i64) -> i64 { return (x as c.T) as i64; }\n",
    );
    let main = "import a;\nimport left.c;\nmodule inner {\n    \
                fn f(x: i64) -> i64 { return (x as c.T) as i64; }\n}\n\
                fn score() -> i64 { return a.f(300); }";
    refused_at("type_by_module", main, &[a, left, right], 4, 44);
}

#[test]
fn a_library_without_main_refuses_nothing_that_no_caller_reaches() {
    let b = (
        "b",
        "import a;\nmodule inner {\n    fn f() -> i64 { return 1; }\n}\n\
         fn old() -> i64 { return a.f(); }\npub fn run() -> i64 { return f(); }\n",
    );
    let main = "import b;\nfn score() -> i64 { return b.run(); }";
    let (status, log) = check("library_unreached", main, &[F, b]);
    assert_eq!(status, 0, "check\n{log}");
    assert_both("library_unreached", main, &[F, b], 1);
}

/// Release 0.10.6 builds both programs: the `pub` function never runs.
#[test]
fn a_pub_function_that_a_program_with_main_never_calls_stops_no_build() {
    let old = "pub fn old() -> i64 { return a.f(); }\n";
    let block = "import a;\nmodule inner {\n    fn f() -> i64 { return 1; }\n}\n";
    let main = format!("{block}{old}fn score() -> i64 {{ return f(); }}");
    agreed("pub_unreached", &main, &[F], 1);
    let b = format!("{block}{old}pub fn run() -> i64 {{ return f(); }}\n");
    let main = "import b;\nfn score() -> i64 { return b.run(); }";
    agreed("pub_unreached_in_a_part", main, &[F, ("b", &b)], 1);
}

#[test]
fn a_function_that_another_module_calls_is_reached() {
    let b = (
        "b",
        "import main;\npub fn run() -> i64 { return main.helper(); }\n",
    );
    let main = "import a;\nimport b;\nmodule inner {\n    fn f() -> i64 { return 1; }\n}\n\
                pub fn helper() -> i64 { return a.f(); }\n\
                fn score() -> i64 { return b.run(); }";
    let needles = &["imported_local_fn_collision", "`f`", "main.mind:4:"];
    assert_refused("called_back", main, &[F, b], needles);
}

/// `import a;`, the block function `f` with `block`, and `score` that calls `a.f` with `args`.
fn beside(top: &str, block: &str, args: &str) -> String {
    format!(
        "import a;\n{top}module inner {{\n    {block}\n}}\nfn score() -> i64 {{ return a.f({args}); }}"
    )
}

/// One program that both engines run to `expected`: a warning at the most.
fn builds_to(stem: &str, top: &str, lib: &str, block: &str, args: &str, expected: i64) {
    let lib = format!("{lib}\n");
    agreed(stem, &beside(top, block, args), &[("a", &lib)], expected);
}

fn agreed(stem: &str, main: &str, modules: Modules, expected: i64) {
    let (status, log) = check(stem, main, modules);
    assert_eq!(status, 0, "{stem}: check\n{log}");
    assert_both(stem, main, modules, expected);
}

/// Known limit, as in 0.10.6: beside an import, the build does not see a constant of the file in
/// a `module` block. It refuses the program.
fn constant_is_not_seen(stem: &str, top: &str, lib: &str, block: &str, args: &str) {
    let lib = format!("{lib}\n");
    let main = beside(top, block, args);
    assert_refused(stem, &main, &[("a", &lib)], &["E2002", "main.mind:"]);
}

#[test]
fn two_functions_that_the_gate_can_not_tell_apart_stop_no_build() {
    let lib = "const BASE: i64 = 10;\npub fn f(x: i64) -> i64 { return x + BASE; }";
    let block = "fn f(x: i64) -> i64 { return x + BASE; }";
    constant_is_not_seen("same_constant", "const BASE: i64 = 10;\n", lib, block, "1");
    let lib = "pub fn f(a: i64, b: i64) -> i64 { return a + b; }";
    let block = "fn f(x: i64, y: i64) -> i64 { return x + y; }";
    builds_to("renamed_parameters", "", lib, block, "2, 3", 5);
    let lib = "struct P { x: i64 }\npub fn f() -> i64 { let p: P = P { x: 4 }; return p.x; }";
    let top = "struct P { x: i64 }\n";
    let block = "fn f() -> i64 { let p: P = P { x: 4 }; return p.x; }";
    builds_to("field_read", top, lib, block, "", 4);
}

#[test]
fn one_text_with_a_constant_of_another_value_is_refused() {
    let top = "const N: i64 = 1;\nconst K: i64 = N * 10;\n";
    let lib = "const N: i64 = 2;\nconst K: i64 = N * 10;\npub fn f() -> i64 { return K; }";
    let block = "fn f() -> i64 { return K; }";
    constant_is_not_seen("constant_of_a_constant", top, lib, block, "");
}

/// What the build says where it makes the program. `None` without the MLIR tools.
fn build_log(stem: &str, main: &str, modules: Modules) -> Option<String> {
    // `check` writes the project that the build then reads.
    let (status, log) = check(stem, main, modules);
    assert_eq!(status, 0, "{stem}: check\n{log}");
    let dir = scratch_dir("project_parity").join(format!("{stem}-0"));
    let out = Command::new(require_mindc())
        .args(["build", "--backend", "mlir", "--emit=binary", "--no-cache"])
        .arg(format!("--out={}", dir.join("p.bin").display()))
        .current_dir(&dir)
        .output()
        .expect("spawn mindc build");
    gate::compiled(stem, &out).then(|| {
        let (stdout, stderr) = (&out.stdout, &out.stderr);
        String::from_utf8_lossy(stdout).into_owned() + &String::from_utf8_lossy(stderr)
    })
}

/// The build makes the program and warns about the call at `line`.
fn warned_at(stem: &str, main: &str, modules: Modules, line: u32) {
    let Some(log) = build_log(stem, main, modules) else {
        return;
    };
    let place = format!("main.mind:{line}:");
    for needle in ["warning", "imported_local_fn_collision", place.as_str()] {
        assert!(log.contains(needle), "{stem}: {needle:?} is absent\n{log}");
    }
}

#[test]
fn a_call_that_is_not_refused_but_may_differ_is_warned_with_its_place() {
    let dead =
        format!("{BLOCK}fn dead() -> i64 {{ return a.f(); }}\nfn score() -> i64 {{ return f(); }}");
    warned_at("warned_dead", &dead, &[F], 5);
    let lib = "struct P { x: i64 }\npub fn f() -> i64 { let p: P = P { x: 4 }; return p.x; }\n";
    let block = "fn f() -> i64 { let p: P = P { x: 4 }; return p.x; }";
    let main = beside("struct P { x: i64 }\n", block, "");
    warned_at("warned_field_read", &main, &[("a", lib)], 6);
}

// The `let` stands in the branch alone: the last read is the constant, of `N` of each module.
#[test]
fn a_bound_name_that_is_a_constant_too_is_refused() {
    let block = "fn f(c: i64) -> i64 { if c == 1 { let K: i64 = 5; return K; } return K; }";
    let lib = format!("const N: i64 = 2;\nconst K: i64 = N * 10;\npub {block}");
    let top = "const N: i64 = 1;\nconst K: i64 = N * 10;\n";
    constant_is_not_seen("bound_constant", top, &lib, block, "0");
}

#[test]
fn the_calls_of_the_two_functions_are_compared() {
    let block = "fn f() -> i64 { return g(); }";
    let lib = "fn g() -> i64 { return 7; }\npub fn f() -> i64 { return g(); }\n";
    let main = beside("fn g() -> i64 { return 7; }\n", block, "");
    agreed("calls_one_callee", &main, &[("a", lib)], 7);
    if let Some(log) = build_log("calls_one_callee_quiet", &main, &[("a", lib)]) {
        assert!(
            !log.contains("imported_local_fn_collision"),
            "no word\n{log}"
        );
    }
    let main = beside("fn g() -> i64 { return 1; }\n", block, "");
    refused_at("calls_other_callee", &main, &[("a", lib)], 4, 7);
    // Other names for the parameters do not hide the other callee.
    let lib = "fn g() -> i64 { return 7; }\npub fn f(a: i64) -> i64 { return g() + a; }\n";
    let block = "fn f(x: i64) -> i64 { return g() + x; }";
    let main = beside("fn g() -> i64 { return 1; }\n", block, "1");
    refused_at("calls_other_callee_renamed", &main, &[("a", lib)], 4, 8);
}

#[test]
fn a_function_that_one_side_can_not_see_into_stops_no_build() {
    let block = "fn f(n: i64) -> i64 { return vec_len(vec_push(vec_new(), n)); }";
    let lib = format!("pub {block}\n");
    let main = beside("use std.vec;\n", block, "3");
    agreed("one_side_imports_std", &main, &[("a", &lib)], 1);
}
