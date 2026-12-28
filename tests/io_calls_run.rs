// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The bytes and the stream of `print`, `println`, `eprint` and `eprintln` in a built program,
//! and the values that no backend writes yet: refused by name, with no artifact.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn build(tag: &str, backend: &str, src: &str) -> (Output, PathBuf) {
    let dir = common::scratch_dir(&format!("io_calls_run_{tag}"));
    let file = common::scratch_src_in(&dir, "main.mind", src);
    let app = dir.join("app");
    let _ = std::fs::remove_file(&app);
    let out = Command::new(common::require_mindc())
        .args(["build", "--backend", backend, "--no-cache", "--out", "app"])
        .arg(&file)
        .current_dir(&dir)
        .output()
        .expect("spawn mindc build");
    (out, app)
}

fn run(app: &Path) -> (Option<i32>, String, String) {
    let out = Command::new(app).output().expect("run");
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
    (out.status.code(), text(&out.stdout), text(&out.stderr))
}

#[test]
fn each_call_writes_its_stream_and_line_end() {
    for (tag, src, status, stdout, stderr) in [
        (
            "streams",
            "fn main() -> i64 {\n    print(\"a\");\n    println(\"b\");\n    eprint(\"c\");\n    eprintln(\"d\");\n    print(\"e\");\n    return 9;\n}\n",
            9,
            "ab\ne",
            "cd\n",
        ),
        (
            "unit_main",
            "fn main() {\n    println(\"ab\");\n    let x = 7;\n}\n",
            0,
            "ab\n",
            "",
        ),
        (
            "unit_tail",
            "fn main() {\n    println(\"a\");\n    eprintln(\"xyz\")\n}\n",
            0,
            "a\n",
            "xyz\n",
        ),
        (
            "values",
            "use std.string;\nfn name() -> String {\n    return \"bo\";\n}\nfn show(s: String) {\n    println(s);\n    eprint(s);\n}\nfn main() -> i64 {\n    let s = \"\";\n    println(s);\n    eprint(s);\n    eprintln(name());\n    show(name());\n    return 3;\n}\n",
            3,
            "\nbo\n",
            "bo\nbo",
        ),
        (
            "numbers",
            "fn twice(n: i64) -> i64 {\n    return n * 2;\n}\nfn main() -> i64 {\n    let mut i = 0;\n    while i < 2 {\n        println(i);\n        i = i + 1;\n    }\n    println(-7);\n    println(-9223372036854775808);\n    println(9223372036854775807);\n    println(twice(4) + i);\n    match i {\n        2 => print(i),\n        _ => print(\"no\"),\n    }\n    print(\"|\");\n    return 3;\n}\n",
            3,
            "0\n1\n-7\n-9223372036854775808\n9223372036854775807\n10\n2\n|",
            "",
        ),
        (
            "nested",
            "fn text(a: String) -> String {\n    println(\"in\");\n    return a;\n}\nfn main() -> i64 {\n    let c = \"x\" == \"x\";\n    for i in 0..2 {\n        if c { eprintln(text(\"q\")); } else { println(\"no\") }\n    }\n    return 3;\n}\n",
            3,
            "in\nin\n",
            "q\nq\n",
        ),
        (
            "own",
            "fn println(a: i64, b: i64) -> i64 {\n    return a + b;\n}\nfn main() -> i64 {\n    return println(2, 3);\n}\n",
            5,
            "",
            "",
        ),
    ] {
        let (out, app) = build(tag, "mlir", src);
        if !common::gate::compiled("io_calls_run", &out) {
            return;
        }
        let want = (Some(status), stdout.to_string(), stderr.to_string());
        assert_eq!(run(&app), want, "{tag}");
    }
}

/// A comparison beside a call keeps its answer: a text that was written is stored nowhere.
#[test]
fn a_written_text_does_not_change_a_later_comparison() {
    let src = "use std.vec;\nfn main() -> i64 {\n    let mut v = vec_new();\n    v = vec_push(v, 4);\n    println(\"a\");\n    eprintln(\"b\");\n    if vec_get(v, 0) == vec_len(v) + 3 { return 6; }\n    return 5;\n}\n";
    let (out, app) = build("compare", "mlir", src);
    if common::gate::compiled("io_calls_run", &out) {
        assert_eq!(run(&app).0, Some(6));
    }
}

#[test]
fn a_value_that_no_backend_writes_is_refused_by_name() {
    for (tag, line, col) in [
        ("bool", "println(1 == 1);", 13),
        ("float", "println(1.5);", 13),
        ("unsigned", "let n: u64 = 5; println(n);", 29),
        ("above_i64", "println(18446744073709551615);", 13),
        ("above_i64_min", "println(9223372036854775808);", 13),
        ("above_i64_hex", "println(0xFFFFFFFFFFFFFFFF);", 13),
        (
            "above_i64_name",
            "let n = 18446744073709551615; println(n);",
            43,
        ),
        ("retyped", "let mut n = 0; n = 5 as u64; println(n);", 42),
        (
            "retyped_in_an_arm",
            "let mut n = 0; n = 18446744073709551615 as u64; match 1 { 1 => println(n), _ => println(0), }",
            76,
        ),
        ("stderr", "eprint(5);", 12),
        ("array", "let a: [i64; 2] = [1, 2]; println(a);", 39),
    ] {
        let src = format!(
            "fn main() -> i64 {{\n    {line}\n    return 3;\n}}\nfn area(r: f64) -> f64 {{ return r; }}\n"
        );
        let (out, app) = build(tag, "mlir", &src);
        let text = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && !app.exists(), "{tag}: {text}");
        assert!(text.contains("[lower.print_operand]"), "{tag}: {text}");
        let place = format!("main.mind:2:{col}");
        assert!(
            text.lines().any(|l| l.trim_end().ends_with(&place)),
            "{tag}: {text}"
        );
    }
}

/// A float in a variable that began as an integer is refused where it is stored, before the
/// `println` that reads it.
#[test]
fn a_float_in_a_variable_of_integers_is_refused_at_its_store() {
    let line = "let mut v = 0; v = area(2.0); println(v);";
    let src = format!(
        "fn main() -> i64 {{\n    {line}\n    return 3;\n}}\nfn area(r: f64) -> f64 {{ return r; }}\n"
    );
    let (out, app) = build("retyped_by_a_float", "mlir", &src);
    let text = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success() && !app.exists(), "{text}");
    for part in ["E2001", "main.mind:2:24"] {
        assert!(text.contains(part), "{part}: {text}");
    }
}

/// `mindc test` joins the files of a project, and each keeps its own positions: a call that
/// stands at the place of a `println` of another file stays the call that it is.
#[test]
fn a_test_run_keeps_the_call_of_another_file_at_the_same_place() {
    let dir = common::scratch_dir("io_calls_run_place");
    std::fs::create_dir_all(dir.join("src")).expect("project folder");
    let toml = "[package]\nname = \"p\"\nversion = \"1.0.0\"\nedition = \"2026\"\n[build]\nentry = \"src/use.mind\"\n[targets.cpu]\nbackend = \"cpu\"\nsources = [\"src/lib1.mind\", \"src/use.mind\"]\n";
    common::scratch_src_in(&dir, "Mind.toml", toml);
    let lib = "pub fn compute(x: i64) -> i64 {\n    return x + 41;\n}\npub fn go() -> i64 {\n    return compute(1);\n}\n";
    common::scratch_src_in(&dir.join("src"), "lib1.mind", lib);
    let place = lib.find("compute(1)").expect("the call");
    let (top, line) = ("import lib1;\n// ", "\n#[test]\nfn t1() {\n    ");
    let top = format!("{top}{}{line}", "x".repeat(place - top.len() - line.len()));
    assert_eq!((top.len(), "println(1)".len()), (place, "compute(1)".len()));
    for (want, tally) in [(42, "1 passed; 0 failed"), (0, "0 passed; 1 failed")] {
        let user = format!(
            "{top}println(1);\n    let q: i64 = lib1.go();\n    assert q == {want}, \"go\";\n}}\n"
        );
        common::scratch_src_in(&dir.join("src"), "use.mind", &user);
        let out = Command::new(common::require_mindc())
            .args(["test", "--no-capture", "src/use.mind"])
            .current_dir(&dir)
            .output()
            .expect("spawn mindc test");
        let text = [out.stdout, out.stderr].concat();
        let text = String::from_utf8_lossy(&text);
        assert!(text.contains(tally), "{want}: {text}");
        assert_eq!(out.status.success(), want == 42, "{want}: {text}");
    }
}

/// A function without `pub` takes part in no lookup of another module, but it wins over the
/// three calls `println`, `eprint` and `eprintln` of this module; so does one with `pub`. A
/// call behind a module name is never one of the four.
#[test]
fn a_function_of_the_program_wins_over_the_three_calls() {
    let toml = "[package]\nname = \"p\"\nversion = \"0.1.0\"\n";
    let hidden = "fn println(x: String) -> i64 {\n    print(\"private:\");\n    print(x);\n    return 7;\n}\npub fn go() -> i64 { return println(\"own\"); }\n";
    let shown = "pub fn println(x: String) -> i64 {\n    print(\"shown:\");\n    print(x);\n    return 7;\n}\npub fn go() -> i64 { return 7; }\n";
    let errs = "fn eprintln(x: String) -> i64 {\n    print(\"E \");\n    print(x);\n    return 7;\n}\npub fn go() -> i64 { return 7; }\n";
    let value = "fn println(x: i64) -> i64 { return x + 1; }\npub fn go() -> i64 { return 7; }\n";
    let bare = "import a;\n\nfn main() -> i64 {\n    println(\"zz\");\n    return a.go() + 2;\n}\n";
    let loose = "fn main() -> i64 {\n    println(\"zz\");\n    return 9;\n}\n";
    let err = "import a;\n\nfn main() -> i64 {\n    eprintln(\"zz\");\n    return 9;\n}\n";
    let used = "import a;\n\nfn main() -> i64 {\n    let r: i64 = println(8);\n    return r;\n}\n";
    let named = "import a;\n\nfn main() -> i64 {\n    return a.println(\"q\") + 2;\n}\n";
    let project = |tag: &str, lib: &str, main: &str| {
        let dir = common::scratch_dir(&format!("io_calls_run_{tag}"));
        std::fs::create_dir_all(dir.join("src")).expect("project folder");
        common::scratch_src_in(&dir, "Mind.toml", toml);
        common::scratch_src_in(&dir.join("src"), "a.mind", lib);
        common::scratch_src_in(&dir.join("src"), "main.mind", main);
        let _ = std::fs::remove_file(dir.join("app"));
        dir
    };
    let mindc = |dir: &Path, args: &[&str]| {
        let mut command = Command::new(common::require_mindc());
        command.args(args).current_dir(dir);
        command.output().expect("spawn mindc")
    };
    let build = ["build", "--backend", "mlir", "--no-cache", "--out", "app"];
    for (tag, lib, main, stdout) in [
        ("hidden", hidden, bare, "private:zzprivate:own"),
        ("shown", shown, bare, "shown:zz"),
        ("unimported", hidden, loose, "private:zz"),
        ("stderr_name", errs, err, "E zz"),
        ("value_used", value, used, ""),
        ("named", hidden, named, "private:q"),
    ] {
        let dir = project(tag, lib, main);
        let out = mindc(&dir, &build);
        let text = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{tag}: {text}");
        let got = run(&dir.join("app"));
        assert_eq!(got, (Some(9), stdout.into(), String::new()), "{tag}");
    }
    // The module has no `println`: behind its name the call is unknown, not a write.
    let dir = project("absent", "pub fn go() -> i64 { return 7; }\n", named);
    let check = mindc(&dir, &["check", "--no-fmt", "--no-lint", "."]);
    let text = [check.stdout, check.stderr].concat();
    let text = String::from_utf8_lossy(&text);
    assert!(
        !check.status.success() && text.contains("::E2003]"),
        "{text}"
    );
    let out = mindc(&dir, &build);
    assert!(!out.status.success() && !dir.join("app").exists(), "absent");
}

/// The native lane has no `println`: it refuses the call at its place.
#[test]
fn the_native_lane_refuses_the_call() {
    let src = "fn main() -> i64 {\n    println(\"a\");\n    return 0;\n}\n";
    let (out, app) = build("native", "native", src);
    let text = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success() && !app.exists(), "{text}");
    assert!(
        text.contains("lane.call.unknown") && text.contains("line 2, column 5"),
        "{text}"
    );
}
