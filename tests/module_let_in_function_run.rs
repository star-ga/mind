// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A function does not see the value of a `let` outside of it: `mindc check` and every build
//! refuse a read that can come before an assignment of the function. `mindc test` still runs
//! such a function, with a warning, because the value was right there.
//!
//! `area(2.0)` below gave 8 and not 16: the function took the value number of `g` as a number of
//! its own body, and that was `x`.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test module_let_in_function_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "common/legs.rs"]
mod legs;

use common::{gate, mindc_bin, scratch_dir};

use std::path::PathBuf;
use std::process::{Command, Output};

const T: &str = "module_let_in_function_run";
const REST: &str = "fn area(x: f64) -> f64 {\n    return g * x * x;\n}\n\
    fn main() -> i64 {\n    return area(2.0) as i64;\n}\n\
    #[test]\nfn t() -> bool {\n    return area(2.0) == 16.0;\n}\n";

#[test]
fn check_and_every_build_refuse_the_read_at_the_name() {
    let path = scratch_dir(T).join("reads_let.mind");
    std::fs::write(&path, format!("let g: f64 = 4.0;\n{REST}")).expect("write the source");
    let out = path.with_extension("out");
    let (file, out) = (
        path.to_str().expect("a path"),
        out.to_str().expect("a path"),
    );
    let to = format!("--out={out}");
    let routes: [&[&str]; 4] = [
        &["check", "--no-fmt", file],
        &[file, "--emit-ir"],
        &[
            "build",
            "--backend",
            "mlir",
            "--emit=binary",
            "--no-cache",
            &to,
            file,
        ],
        &["build", "--backend", "native", "--no-cache", &to, file],
    ];
    for route in routes {
        let _ = std::fs::remove_file(out);
        let run = Command::new(mindc_bin()).args(route).output();
        let run = run.expect("start mindc");
        let text = [run.stdout, run.stderr].concat();
        let text = String::from_utf8_lossy(&text);
        assert!(!run.status.success(), "{route:?} accepted the read: {text}");
        for part in [
            "E2002",
            "unknown identifier `g`",
            "write `const g`, or give",
        ] {
            assert!(text.contains(part), "{route:?}: no {part} in {text}");
        }
        let place = text.contains(":3:12") || text.contains("line 3 column 12");
        assert!(place, "{route:?} names another place: {text}");
        assert!(
            !std::path::Path::new(out).exists(),
            "{route:?} wrote a program"
        );
    }
}

/// Each row is a program that `mindc test` ran with this verdict before the builds refused it.
#[test]
fn mindc_test_still_reads_the_let_and_warns() {
    let area = format!("let g: f64 = 4.0;\n{REST}");
    let rows: [(&str, String, bool); 6] = [
        ("reads", area.clone(), true),
        (
            "a_wrong_value_fails",
            area.replace("== 16.0", "== 8.0"),
            false,
        ),
        (
            "a_let_of_a_let",
            "let FIRST: i64 = 40;\nlet BASE: i64 = FIRST + 1;\nfn get() -> i64 { return BASE; }\n\
             #[test]\nfn t() { assert get() == 41, \"get\"; }\n"
                .to_string(),
            true,
        ),
        (
            "a_module_loop",
            "let mut N: i64 = 0;\nfn count() -> i64 { return N; }\nwhile N < 2 { N = N + 1; }\n\
             #[test]\nfn t() { assert count() == 2, \"count\"; }\n"
                .to_string(),
            true,
        ),
        (
            "a_parameter_of_the_same_name",
            "let N: i64 = 9;\nfn id(N: i64) -> i64 { return N; }\nfn get() -> i64 { return N; }\n\
             #[test]\nfn t() { assert id(2) * 10 + get() == 29, \"both\"; }\n"
                .to_string(),
            true,
        ),
        (
            "an_assignment",
            "let mut N: i64 = 0;\nfn bump() -> i64 { N = N + 1; return N; }\n\
             #[test]\nfn t() { assert bump() == 1, \"bump\"; }\n"
                .to_string(),
            true,
        ),
    ];
    for (name, source, passes) in rows {
        let (status, text) = legs::eval_test(T, name, &source);
        assert_eq!(status == 0, passes, "{name}: {text}");
        for part in [
            "warning",
            "E2002",
            "write `const ",
            "a later release refuses it",
        ] {
            assert!(text.contains(part), "{name}: no {part} in {text}");
        }
    }
}

/// The warning is for a read that is right. A gradient by a name that nothing binds is refused.
#[test]
fn mindc_test_refuses_a_gradient_by_an_unknown_name_beside_the_let() {
    let source = "let x: Tensor[f32,(2,3)] = 1;\n\
                  fn f() -> i64 { let g = grad(tensor.sum(x), wrt=[y]); return 7; }\n\
                  #[test]\nfn t() { assert f() == 7, \"f\"; }\n";
    let (status, text) = legs::eval_test(T, "unknown_wrt", source);
    assert_ne!(status, 0, "{text}");
    assert!(text.contains("unknown tensor `y` in `wrt`"), "{text}");
    let (status, text) = legs::eval_test(T, "known_wrt", &source.replace("[y]", "[x]"));
    assert_eq!(status, 0, "{text}");
}

#[test]
fn a_constant_of_the_same_value_gives_the_right_area() {
    let source = format!("const g: f64 = 4.0;\n{REST}");
    if let Some(status) = legs::mlir_exit(T, "reads_const_mlir", &source) {
        assert_eq!(status, 16);
    }
    let (status, text) = legs::eval_test(T, "reads_const_test", &source);
    assert_eq!(status, 0, "{text}");
}

/// Case, declarations, the module `let`, the body of `f(k)`, the value of `f(1)`, and whether
/// the evaluator runs the form. It refuses a pattern with named fields, and it keeps 64 bits
/// for an `f32`, both also with a `let` of the function.
type Row = (
    &'static str,
    &'static str,
    &'static str,
    &'static str,
    i32,
    bool,
);

const G: &str = "let mut g = 4;";

const ENUM: &str = "enum E { A, T(i64), N { x: i64 } }\n";

#[rustfmt::skip]
const OWNED: [Row; 19] = [
    ("straight", "", G, "g = 5; return g;", 5, true),
    ("both", "", G, "if k == 0 { g = 5; } else { g = 6; } return g;", 6, true),
    ("value_if", "", G, "let x = if k == 0 { g = 5; 1 } else { g = 6; 2 }; return g + x;", 8, true),
    ("region", "", G, "region { if k == 0 { g = 5; } else { g = 6; } } return g;", 6, true),
    ("forever", "", G, "while true { g = 5; break; } return g;", 5, true),
    ("counted", "", G, "for i in 0..3 { g = i; } return g;", 2, true),
    ("matched", "", G, "match k { 0 => { g = 5; } _ => { g = 6; } } return g;", 6, true),
    ("booleans", "", G, "match k == 0 { true => { g = 5; } false => { g = 6; } } return g;", 6, true),
    ("option", "", G, "let o: Option<i64> = Some(7); match o { Some(v) => { g = v; } None => { g = 0; } } return g;", 7, true),
    ("variants", ENUM, G, "let c = E::N { x: 2 }; match c { E::A => { g = 5; } E::T(v) => { g = v; } E::N { x } => { g = x + 4; } } return g;", 6, false),
    ("only_assigns", "", G, "if k == 0 { g = 5; } return 1;", 1, true),
    ("i32", "", "let mut g: i32 = 4;", "if k == 0 { g = 5; } else { g = 6; } return g as i64;", 6, true),
    ("u32", "", "let mut g: u32 = 4;", "if k == 0 { g = 5; } else { g = 6; } return g as i64;", 6, true),
    // The written type of the outer `let` holds: `0.1` as an `f32` is not the `f64` `0.1`.
    ("f32", "", "let mut g: f32 = 4.0;", "g = 0.1; let d: f64 = g as f64; if d == 0.1 { return 6; } return 5;", 5, false),
    ("f64", "", "let mut g: f64 = 4.0;", "if k == 0 { g = 1.5; } else { g = 2.5; } return (g * 2.0) as i64;", 5, true),
    ("enum", "enum C { Red, Blue }\n", "let mut g = C::Red;", "match k { 0 => { g = C::Red; } _ => { g = C::Blue; } } return match g { C::Red => 1, C::Blue => 2, };", 2, true),
    ("array", "", "let mut g = [3, 4];", "g = [1, 2]; g[0] = 12; return g[0] + g[1];", 14, true),
    ("record", "struct S { a: i64 }\n", "let mut g = S { a: 4 };", "g = S { a: 1 }; g.a = 6; return g.a;", 6, true),
    ("called", "fn h() -> i64 { return 3; }\n", "let mut g = h();", "g = 5; return g;", 5, true),
];

fn program(decls: &str, head: &str, body: &str, value: i32, below: bool) -> String {
    let f = format!("fn f(k: i64) -> i64 {{ {body} }}\n");
    let (first, second) = if below { (&*f, head) } else { (head, &*f) };
    format!(
        "{decls}{first}\n{second}\nfn main() -> i64 {{ return f(1); }}\n\
         #[test]\nfn t() {{ assert f(1) == {value}, \"v\"; }}\n"
    )
}

/// A name that is assigned before each read is a local of the function, on each route that runs
/// it, also when the `let` stands `below` the function.
fn owned(below: bool) {
    for (case, decls, head, body, value, evaluated) in OWNED {
        let case = format!("first_{case}_{}", u8::from(below));
        let source = program(decls, head, body, value, below);
        let (status, text) = legs::check(T, &case, &source);
        assert_eq!(status, 0, "{case}: {text}");
        if let Some(status) = legs::mlir_exit(T, &case, &source) {
            assert_eq!(status, value, "{case}");
        }
        if evaluated {
            let (status, text) = legs::eval_test(T, &case, &source);
            assert_eq!(status, 0, "{case}: {text}");
        }
    }
}

#[test]
fn a_function_that_assigns_first_gives_its_own_value() {
    owned(false);
}

#[test]
fn a_function_in_front_of_the_let_gives_its_own_value() {
    owned(true);
}

#[test]
fn the_let_of_a_module_block_and_the_native_lane() {
    let block = "module m {\n    enum C { Red, Blue }\n    let mut g = 4;\n    \
        pub fn f() -> i64 { let c = C::Blue; match c { C::Red => { g = 5; } C::Blue => { g = 7; } } return g; }\n}\n\
        fn main() -> i64 { return f(); }\n";
    if let Some(status) = legs::mlir_exit(T, "first_block_enum", block) {
        assert_eq!(status, 7);
    }
    // The native back end has no lane for a module `let`. It reads no test function: the
    // attribute of one would give the refusal another reason.
    let source = program("", G, "g = 5; return g;", 5, false);
    let source = source
        .split("#[test]")
        .next()
        .expect("the program")
        .to_string();
    let refused = legs::Native::Refused("lane.source.top_level".to_string());
    assert_eq!(legs::native(T, "first_native", &source), refused);
}

/// Each of these can read `g` before the function has assigned it.
#[test]
fn a_read_that_can_come_first_is_refused() {
    let mixed = "enum P { A, B }\nenum Q { X, Y }\n";
    for (case, decls, body) in [
        ("other_path", "", "if k == 0 { g = 5; } return g;"),
        (
            "break_first",
            "",
            "for i in 0..3 { if k == 1 { break; } g = i; } return g;",
        ),
        ("empty_range", "", "for i in 3..3 { g = i; } return g;"),
        (
            "integers",
            "",
            "match k + 1 { 1 => { g = 5; } 0 => { g = 6; } } return g;",
        ),
        (
            "one_arm",
            "",
            "let o: Option<i64> = Some(3); match o { None => { g = 5; } } return g;",
        ),
        (
            "payload",
            "",
            "let o: Option<i64> = Some(3); match o { Some(0) => { g = 5; } None => { g = 6; } } return g;",
        ),
        (
            "named_left_out",
            ENUM,
            "let c = E::A; match c { E::N { x } => { g = x; } } return g;",
        ),
        (
            "two_enums",
            mixed,
            "let c = P::B; match c { P::A => { g = 5; } Q::X => { g = 6; } } return g;",
        ),
    ] {
        let source = program(decls, G, body, 0, false);
        let (status, text) = legs::check(T, case, &source);
        assert_ne!(status, 0, "{case}: {text}");
        // The parser refuses these matches itself, before the name pass.
        let parts: &[&str] = match case {
            "one_arm" | "named_left_out" => &["match::non_exhaustive"],
            "two_enums" => &["E2008"],
            _ => &["E2002", "give it as a parameter"],
        };
        for part in parts {
            assert!(text.contains(*part), "{case}: no {part} in {text}");
        }
        let native = legs::native(T, case, &source);
        assert!(
            !matches!(native, legs::Native::Ran(_)),
            "{case}: {native:?}"
        );
    }
}

/// The variants of an imported enum are counted, with both spellings.
#[test]
fn a_match_on_an_imported_enum_assigns() {
    for (case, red, blue) in [
        ("path", "C::Red", "C::Blue"),
        ("dotted", "lib_a.C.Red", "lib_a.C.Blue"),
    ] {
        let main = format!(
            "import lib_a;\n\nlet mut g = 4;\n\nfn f(c: C) -> i64 {{\n    \
             match c {{ {red} => {{ g = 5; }} {blue} => {{ g = 7; }} }}\n    return g;\n}}\n\n\
             fn main() -> i64 {{\n    return f({blue});\n}}\n"
        );
        let (build, out) = project(case, "pub enum C { Red, Blue }\n", &main);
        if gate::compiled(T, &build) {
            let run = Command::new(&out).status().expect("start the program");
            assert_eq!(run.code(), Some(7), "{case}");
        }
    }
}

/// Build a project of `main.mind` and `lib_a.mind`: what the build said, and the program.
fn project(case: &str, lib: &str, main: &str) -> (Output, PathBuf) {
    let dir = scratch_dir(T).join(case);
    std::fs::create_dir_all(dir.join("src")).expect("make the project");
    for (name, text) in [
        (
            "Mind.toml",
            "[package]\nname = \"p\"\nversion = \"0.1.0\"\n",
        ),
        ("src/lib_a.mind", lib),
        ("src/main.mind", main),
    ] {
        std::fs::write(dir.join(name), text).expect("write the project");
    }
    let out = dir.join("program");
    let _ = std::fs::remove_file(&out);
    let build = Command::new(mindc_bin())
        .args(["build", "--backend", "mlir", "--no-cache"])
        .arg(format!("--out={}", out.display()))
        .current_dir(&dir)
        .output()
        .expect("start mindc");
    (build, out)
}

/// `lib_a.g` names the constant of the module `lib_a`, also beside a `let g` of this file.
#[test]
fn a_name_behind_its_module_is_not_the_let() {
    let run = |case: &str, read: &str| {
        let main = format!(
            "import lib_a;\n\nlet g = 4;\n\nfn score() -> i64 {{\n    return {read} + 1;\n}}\n\n\
             fn main() -> i64 {{\n    return score();\n}}\n"
        );
        project(case, "pub const g: i64 = 7;\n", &main)
    };
    for (case, read) in [("bare", "g"), ("parens", "(g)")] {
        let (build, _) = run(case, read);
        assert!(!build.status.success(), "{case} was accepted");
        let text = [build.stdout, build.stderr].concat();
        let text = String::from_utf8_lossy(&text);
        assert!(text.contains("E2002"), "{case}: {text}");
    }
    let (build, out) = run("qualified", "lib_a.g");
    if gate::compiled(T, &build) {
        let run = Command::new(&out).status().expect("start the program");
        assert_eq!(run.code(), Some(8));
    }
}
