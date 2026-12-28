// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `main.K` after `import main;` reads a constant of the root file. Where the bare `K` could mean
//! another value of the reading file or of another module, it stays refused.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test
//!        root_constant_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{Modules, assert_build, check, eval_passes};

const MAIN: &str = "import b;\npub const K: i64 = 5;\nfn score() -> i64 { return b.run(); }\n";

fn reads(body: &str) -> String {
    format!("import main;\npub fn run() -> i64 {{ {body} }}\n")
}

fn runs(stem: &str, main: &str, modules: Modules, expected: i64) {
    let (status, log) = check(stem, main, modules);
    assert_eq!(status, 0, "{stem}: check\n{log}");
    assert_build(stem, main, modules, expected);
}

fn refused(stem: &str, main: &str, modules: Modules, code: &str) {
    let (status, log) = check(stem, main, modules);
    assert_eq!(status, 1, "{stem}: check takes it\n{log}");
    assert!(log.contains(code), "{stem}: {code} is absent\n{log}");
    assert!(
        !log.contains("E1001"),
        "{stem}: the program does not parse\n{log}"
    );
}

#[test]
fn a_constant_of_the_root_file_is_read_with_main() {
    for (stem, body, expected) in [
        ("root_constant", "return main.K;", 5),
        ("root_constant_bare_too", "return main.K + K;", 10),
        (
            "root_constant_guard",
            "let n: i64 = 5; return match n { x if x == main.K => 2, _ => 1 };",
            2,
        ),
        (
            "root_constant_index",
            "let v: array<i64> = [3, 7, 8, 9, 1, 6]; return v[main.K];",
            6,
        ),
    ] {
        runs(stem, MAIN, &[("b", &reads(body))], expected);
    }
    let private = MAIN.replace("pub const", "const");
    runs(
        "root_constant_private",
        &private,
        &[("b", &reads("return main.K;"))],
        5,
    );
    let renamed = "import main as m;\npub fn run() -> i64 { return m.K; }\n";
    runs("root_constant_renamed", MAIN, &[("b", renamed)], 5);
    let function =
        "import main;\nfn K() -> i64 { return 9; }\npub fn run() -> i64 { return main.K; }\n";
    runs("root_constant_beside_function", MAIN, &[("b", function)], 5);
}

#[test]
fn a_constant_of_the_root_file_keeps_its_type() {
    for (stem, constant, body, expected) in [
        (
            "root_constant_u8",
            "K: u8 = 200",
            "return (main.K + 100) as i64;",
            44,
        ),
        (
            "root_constant_float",
            "K: f64 = 2.5",
            "if main.K > 2.0 { return 1; } return 0;",
            1,
        ),
        (
            "root_constant_text",
            "K: string = \"abc\"",
            "if main.K == \"abc\" { return string_len(main.K); } return 0;",
            3,
        ),
    ] {
        let main = MAIN.replace("K: i64 = 5", constant);
        runs(stem, &main, &[("b", &reads(body))], expected);
    }
}

#[test]
fn two_files_read_the_constant_of_the_root_file() {
    let main = "import b;\nimport c;\npub const K: i64 = 5;\n\
                fn score() -> i64 { return b.run() * 10 + c.go() + K; }\n";
    let c = "import main;\npub fn go() -> i64 { return main.K + 1; }\n";
    runs(
        "root_constant_twice",
        main,
        &[("b", &reads("return main.K;")), ("c", c)],
        61,
    );
}

/// `main` gives the constant of `c` on, as every other module does with `pub import`.
#[test]
fn a_constant_that_the_root_file_gives_on_is_read_with_main() {
    let main = "import b;\npub import c;\nfn score() -> i64 { return b.run(); }\n";
    let b = reads("return main.K;");
    let c = "pub const K: i64 = 5;\npub fn z() -> i64 { return 0; }\n";
    runs("root_constant_given_on", main, &[("b", &b), ("c", c)], 5);
    let both = format!("import c;\n{b}");
    runs(
        "root_constant_given_on_twice",
        main,
        &[("b", &both), ("c", c)],
        5,
    );
    let kept = main.replace("pub import", "import");
    refused("root_constant_kept", &kept, &[("b", &b), ("c", c)], "E2002");
    let main = main.replace("import b;", "import b;\nimport d;");
    let d = "pub const K: i64 = 9;\npub fn y() -> i64 { return 0; }\n";
    refused(
        "root_constant_given_on_two",
        &main,
        &[("b", &b), ("c", c), ("d", d)],
        "E2002",
    );
}

/// Each binding would take the place of the constant in silence.
#[test]
fn a_name_that_the_reading_file_binds_does_not_answer_for_main() {
    for (stem, body) in [
        ("root_constant_let", "let K: i64 = 9; return main.K;"),
        (
            "root_constant_pair",
            "let (K, n) = (9, 1); return main.K + n;",
        ),
        (
            "root_constant_closure",
            "let f = |; K: i64| -> i64 { main.K }; return f(9);",
        ),
        (
            "root_constant_loop",
            "let mut s: i64 = 0; for K in 0..3 { s = main.K; } return s;",
        ),
        (
            "root_constant_pattern",
            "let o: Option<i64> = Some(9); return match o { Some(K) => main.K, None => 0 };",
        ),
    ] {
        refused(stem, MAIN, &[("b", &reads(body))], "E2002");
    }
    let main = MAIN.replace("b.run()", "b.run(9)");
    let parameter = "import main;\npub fn run(K: i64) -> i64 { return main.K; }\n";
    refused(
        "root_constant_parameter",
        &main,
        &[("b", parameter)],
        "E2002",
    );
    let own = "import main;\nconst K: i64 = 9;\npub fn run() -> i64 { return main.K; }\n";
    refused("root_constant_own", MAIN, &[("b", own)], "E6009");
}

/// A name of another function is not in reach of the read.
#[test]
fn a_name_of_another_function_does_not_stand_in_the_way() {
    let read = "pub fn run() -> i64 { return main.K; }\n";
    for (stem, other) in [
        ("parameter", "pub fn a(K: i64) -> i64 { return K + 1; }"),
        (
            "let",
            "pub fn a(n: i64) -> i64 { let K = 2; return K + n; }",
        ),
        (
            "method",
            "struct S { n: i64 }\ntrait T { fn a(self, K: i64) -> i64; }\n\
             impl T for S { fn a(self, K: i64) -> i64 { return self.n + K; } }",
        ),
    ] {
        for (place, file) in [
            ("before", format!("import main;\n{other}\n{read}")),
            ("behind", format!("import main;\n{read}{other}\n")),
        ] {
            let stem = format!("root_constant_far_{stem}_{place}");
            runs(&stem, MAIN, &[("b", &file)], 5);
        }
    }
}

#[test]
fn a_constant_of_another_module_does_not_answer_for_main() {
    let b = reads("return main.K;");
    let c = "pub const K: i64 = 9;\npub fn z() -> i64 { return K; }\n";
    let main = MAIN.replace("import b;", "import b;\nimport c;");
    refused("root_constant_two", &main, &[("b", &b), ("c", c)], "E2002");
    let both = format!("import c;\n{b}");
    refused(
        "root_constant_two_imported",
        MAIN,
        &[("b", &both), ("c", c)],
        "E2002",
    );
    // The root file does not have the name at all.
    let absent = "import c;\nimport main;\npub fn run() -> i64 { return main.J; }\n";
    refused(
        "root_constant_absent",
        MAIN,
        &[("b", absent), ("c", c)],
        "E2002",
    );
}

/// The value of a constant is lowered where it is read.
#[test]
fn the_value_of_another_constant_does_not_read_it() {
    let b = "import main;\nconst J: i64 = main.K + 1;\npub fn run() -> i64 { return J; }\n";
    refused("root_constant_in_a_value", MAIN, &[("b", b)], "E2002");
}

/// `mindc test` knows the root file by the name `main`, as the check and the build do
/// (tests/module_root_member_run.rs), and a name that the root file does not have stays refused.
#[test]
fn the_test_run_reads_a_constant_of_main() {
    let read = |body: &str| {
        let modules = [("b", &reads(body)[..])];
        eval_passes("root_constant_test", MAIN, &modules, 5)
    };
    let (passed, log) = read("return main.K;");
    assert!(passed && log.contains("1 passed"), "{log}");
    let (passed, log) = read("return main.J;");
    assert!(!passed && log.contains("E2002"), "{log}");
}
