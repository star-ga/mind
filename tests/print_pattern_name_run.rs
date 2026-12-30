// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! `println` of a name that a pattern binds writes what `println` of a `let` of the same type
//! writes: in a built program, in a native one and in `mindc test`.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::path::Path;
use std::process::{Command, Output};

/// One form: the functions with a pattern, the same functions with a `let` of the same type, the
/// call of them, and the text of a built program and of `mindc test`.
struct Row {
    tag: &'static str,
    pattern: &'static str,
    witness: &'static str,
    calls: &'static str,
    built: &'static str,
    tested: &'static str,
}

const ROWS: [Row; 12] = [
    Row {
        tag: "result",
        pattern: "fn r(x: i64) -> Result<i64, String> { if x > 0 { return Ok(x); } return Err(\"no\"); }\n\
                  fn one(x: i64) -> i64 { match r(x) { Ok(v) => println(v), Err(e) => println(e), } return 0; }\n",
        witness: "fn one(x: i64) -> i64 {\n    if x > 0 { let v: i64 = x; println(v); } else { let e: String = \"no\"; println(e); }\n    return 0;\n}\n",
        calls: "one(4201) + one(0)",
        built: "4201\nno\n",
        tested: "4201\nno",
    },
    Row {
        tag: "guard",
        pattern: "fn show(o: Option<i64>) -> i64 {\n    match o { Some(v) if v > 100 => println(v), Some(w) => println(w), None => println(\"none\"), }\n    return 0;\n}\n",
        witness: "fn show(o: Option<i64>) -> i64 {\n    let v: i64 = match o { Some(n) => n, None => 0, };\n    if v == 0 { println(\"none\"); } else { println(v); }\n    return 0;\n}\n",
        calls: "show(Some(4301)) + show(Some(-7)) + show(None)",
        built: "4301\n-7\nnone\n",
        tested: "4301\n-7\nnone",
    },
    Row {
        tag: "variant",
        pattern: "enum P { Two(i64, String), Nil }\n\
                  fn show(p: P) -> i64 {\n    match p { P::Two(a, b) => { println(a); println(b); } P::Nil => println(\"nil\"), }\n    return 0;\n}\n",
        witness: "enum P { Two(i64, String), Nil }\n\
                  fn show(p: P) -> i64 {\n    let a: i64 = 4401; let b: String = \"two\"; println(a); println(b);\n    return 0;\n}\n",
        calls: "show(P::Two(4401, \"two\"))",
        built: "4401\ntwo\n",
        tested: "4401\ntwo",
    },
    Row {
        tag: "struct_variant",
        pattern: "enum S { Rect { w: i64, h: i64 }, Dot }\n\
                  fn show(s: S) -> i64 {\n    match s { S::Rect { w, h } => { println(w); println(h); } S::Dot => println(\"dot\"), }\n    return 0;\n}\n",
        witness: "enum S { Rect { w: i64, h: i64 }, Dot }\n\
                  fn show(s: S) -> i64 {\n    let w: i64 = 4501; let h: i64 = 4502; println(w); println(h);\n    return 0;\n}\n",
        calls: "show(S::Rect { w: 4501, h: 4502 })",
        built: "4501\n4502\n",
        tested: "4501\n4502\n",
    },
    Row {
        tag: "bare_name",
        pattern: "fn show(x: i64) -> i64 { match x { 0 => println(\"zero\"), n => println(n), } return 0; }\n",
        witness: "fn show(x: i64) -> i64 { if x == 0 { println(\"zero\"); } else { let n: i64 = x; println(n); } return 0; }\n",
        calls: "show(4601) + show(0)",
        built: "4601\nzero\n",
        tested: "4601\nzero",
    },
    Row {
        tag: "for_each",
        pattern: "fn show(xs: array<i64>) -> i64 { for x in xs { println(x); } return 0; }\n",
        witness: "fn show(xs: array<i64>) -> i64 { for i in 0..2 { let x: i64 = xs[i]; println(x); } return 0; }\n",
        calls: "show([4701, 4702])",
        built: "4701\n4702\n",
        tested: "4701\n4702\n",
    },
    Row {
        tag: "let_tuple",
        pattern: "fn both(x: i64) -> (i64, String) { return (x, \"t\"); }\n\
                  fn show(x: i64) -> i64 { let (a, b) = both(x); println(a); println(b); return 0; }\n",
        witness: "fn show(x: i64) -> i64 { let a: i64 = x; let b: String = \"t\"; println(a); println(b); return 0; }\n",
        calls: "show(4801)",
        built: "4801\nt\n",
        tested: "4801\nt",
    },
    Row {
        tag: "literal_payload",
        pattern: "fn show() -> i64 { let o = Some(4901); match o { Some(v) => println(v), None => println(\"n\"), } return 0; }\n",
        witness: "fn show() -> i64 { let v = 4901; println(v); return 0; }\n",
        calls: "show()",
        built: "4901\n",
        tested: "4901\n",
    },
    Row {
        tag: "block_shadow",
        pattern: "fn show(x: i64) -> i64 {\n    let v: i64 = x;\n    if x > 0 { let v: String = \"in\"; println(v); }\n    println(v);\n    return 0;\n}\n",
        witness: "fn show(x: i64) -> i64 {\n    let v: i64 = x;\n    if x > 0 { let w: String = \"in\"; println(w); }\n    println(v);\n    return 0;\n}\n",
        calls: "show(5001)",
        built: "in\n5001\n",
        tested: "in\n5001\n",
    },
    Row {
        tag: "range_variable",
        pattern: "fn show() -> i64 { let v: String = \"s\"; println(v); for v in 0..2 { println(v); } return 0; }\n",
        witness: "fn show() -> i64 { let v: String = \"s\"; println(v); for i in 0..2 { println(i); } return 0; }\n",
        calls: "show()",
        built: "s\n0\n1\n",
        tested: "s\n0\n1\n",
    },
    Row {
        tag: "const_then_let",
        pattern: "const v: i64 = 5201;\n\
                  fn show() -> i64 { println(v); let v: String = \"s\"; println(v); return 0; }\n",
        witness: "const c: i64 = 5201;\n\
                  fn show() -> i64 { println(c); let v: String = \"s\"; println(v); return 0; }\n",
        calls: "show()",
        built: "5201\ns\n",
        tested: "5201\ns",
    },
    Row {
        tag: "closure_parameter",
        pattern: "fn show(k: i64) -> i64 {\n    let v: i64 = 40;\n    let f = |k; v: i64| -> i64 { println(v); v + k };\n    let r: i64 = f(5301);\n    println(v);\n    return r - r;\n}\n",
        witness: "fn inner(v: i64, k: i64) -> i64 { println(v); return v + k; }\n\
                  fn show(k: i64) -> i64 {\n    let v: i64 = 40;\n    let r: i64 = inner(5301, k);\n    println(v);\n    return r - r;\n}\n",
        calls: "show(1)",
        built: "5301\n40\n",
        tested: "5301\n40\n",
    },
];

fn program(functions: &str, calls: &str) -> String {
    // Only a program with a text imports the module: the native front end takes less with it.
    let import = if functions.contains("String") {
        "use std.string;\n"
    } else {
        ""
    };
    format!("{import}{functions}fn go() -> i64 {{\n    return {calls};\n}}\n")
}

fn build(dir: &Path, backend: &str, src: &str) -> (Output, std::path::PathBuf) {
    let file = common::scratch_src_in(dir, "main.mind", src);
    let app = dir.join(format!("app-{backend}"));
    let _ = std::fs::remove_file(&app);
    let out = Command::new(common::require_mindc())
        .args(["build", "--backend", backend, "--no-cache", "--out"])
        .arg(&app)
        .arg(&file)
        .current_dir(dir)
        .output()
        .expect("spawn mindc build");
    (out, app)
}

fn stdout_of(app: &Path) -> String {
    let out = Command::new(app).output().expect("run the program");
    assert_eq!(out.status.code(), Some(0), "{app:?}");
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn a_built_program_writes_the_name_of_a_pattern_as_a_let_of_its_type() {
    let main = "fn main() -> i64 {\n    return go();\n}\n";
    for row in &ROWS {
        let dir = common::scratch_dir(&format!("print_pattern_{}", row.tag));
        for (kind, functions) in [("let", row.witness), ("pattern", row.pattern)] {
            let src = format!("{}{main}", program(functions, row.calls));
            let (out, app) = build(&dir, "mlir", &src);
            if !common::gate::compiled("print_pattern_name", &out) {
                return;
            }
            assert_eq!(stdout_of(&app), row.built, "{} {kind}", row.tag);
        }
    }
}

/// The keys under which the native front end refuses these forms. `lane.call.unknown` is the one
/// for the print itself; the others name a type or a statement of the form.
const NATIVE_KEYS: [&str; 7] = [
    "lane.call.unknown",
    "lane.source.binding_type",
    "lane.type.generic",
    "lane.type.named",
    "lane.type.tuple",
    "lane.source.match",
    "lane.source.closure",
];

/// The native front end refuses these forms by a key. Where it builds the `let`, it writes the
/// same text. Where it builds the pattern too, so does that.
#[test]
fn a_native_program_writes_the_same_text_or_is_refused_by_a_key() {
    let mut judged = 0;
    let main = "fn main() -> i64 {\n    return go();\n}\n";
    for row in &ROWS {
        let dir = common::scratch_dir(&format!("print_pattern_native_{}", row.tag));
        for (kind, functions) in [("let", row.witness), ("pattern", row.pattern)] {
            let src = format!("{}{main}", program(functions, row.calls));
            let (out, app) = build(&dir, "native", &src);
            if out.status.success() && app.exists() {
                assert_eq!(stdout_of(&app), row.built, "{} {kind}", row.tag);
                judged += 1;
            } else {
                let said = String::from_utf8_lossy(&out.stderr);
                let key = NATIVE_KEYS
                    .iter()
                    .find(|key| said.contains(&format!("({key})")));
                assert!(key.is_some() && !app.exists(), "{} {kind}: {said}", row.tag);
                judged += usize::from(key == Some(&"lane.call.unknown"));
            }
        }
    }
    assert!(judged > 0, "nothing was compared or refused for the print");
}

#[test]
fn a_test_run_writes_the_same_values() {
    let test = "\n#[test]\nfn runs() {\n    let r: i64 = go()\n    assert r == 0\n}\n";
    // `mindc test` runs no closure.
    for row in ROWS.iter().filter(|row| row.tag != "closure_parameter") {
        let dir = common::scratch_dir(&format!("print_pattern_test_{}", row.tag));
        for (kind, functions) in [("let", row.witness), ("pattern", row.pattern)] {
            let src = format!("{}{test}", program(functions, row.calls));
            let file = common::scratch_src_in(&dir, "main.mind", &src);
            let out = Command::new(common::require_mindc())
                .arg("test")
                .arg(&file)
                .current_dir(&dir)
                .output()
                .expect("spawn mindc test");
            let text = String::from_utf8_lossy(&out.stderr);
            assert!(out.status.success(), "{} {kind}: {text}", row.tag);
            assert!(text.contains(row.tested), "{} {kind}: {text}", row.tag);
        }
    }
}

/// A payload of a type that `println` does not write of a `let` stays refused, at its place.
#[test]
fn a_payload_that_no_let_writes_stays_refused() {
    for (tag, ty, arm) in [
        ("narrow", "Option<i32>", "Some(v)"),
        ("float", "Result<f64, String>", "Ok(v)"),
    ] {
        let line = format!("    match o {{ {arm} => println(v), _ => println(\"n\"), }}");
        let src = format!(
            "fn show(o: {ty}) -> i64 {{\n{line}\n    return 0;\n}}\nfn main() -> i64 {{ return 0; }}\n"
        );
        let dir = common::scratch_dir(&format!("print_pattern_refused_{tag}"));
        let (out, app) = build(&dir, "mlir", &src);
        let text = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && !app.exists(), "{tag}: {text}");
        assert!(text.contains("[lower.print_operand]"), "{tag}: {text}");
        let col = line.find("println(v)").expect("the call") + "println(".len() + 1;
        let place = format!("main.mind:2:{col}");
        assert!(
            text.lines().any(|l| l.trim_end().ends_with(&place)),
            "{tag}: {text}"
        );
    }
}

/// A float never goes to the integer writer: a computed one, and a closure parameter beside an
/// `i64` of the same name.
#[test]
fn a_float_is_not_written_as_an_integer() {
    for (tag, body) in [
        (
            "closure",
            "    let v: i64 = 7; let k: i64 = 1;\n    let f = |k; v: f64| -> i64 { println(v); k };\n    println(v);\n    return f(1.5);",
        ),
        (
            "computed",
            "    let x: f64 = 1.5;\n    print(x * 2.0);\n    return 0;",
        ),
        (
            "computed_name",
            "    let x: f64 = 1.5;\n    let y = x * 2.0;\n    print(y);\n    return 0;",
        ),
    ] {
        let dir = common::scratch_dir(&format!("print_pattern_float_{tag}"));
        let (out, app) = build(&dir, "mlir", &format!("fn main() -> i64 {{\n{body}\n}}\n"));
        let text = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && !app.exists(), "{tag}: {text}");
        assert!(text.contains("[lower.print_operand]"), "{tag}: {text}");
    }
}
