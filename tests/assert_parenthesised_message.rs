// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `assert(cond, "msg")` asserts `cond`.
//!
//! The parenthesised form parsed as `assert` of ONE tuple `(cond, "msg")`, and a
//! tuple is truthy, so a native build passed every such assert whatever `cond`
//! was (the test evaluator refused the tuple instead). The parser now splits the
//! pair into the condition and the message, as `assert cond, "msg"` spells them,
//! and refuses any other tuple condition, including `assert(cond, 9)`. The
//! formatter keeps printing the form as `assert (cond, "msg")`, as it always did.
//!
//! The form without parentheses has the same rule for its second operand: `"msg"` or `b"msg"`.

mod common;

use std::process::Command;

fn write(target: &str, name: &str, src: &str) -> std::path::PathBuf {
    let dir = common::scratch_dir(target);
    let path = dir.join(name);
    std::fs::write(&path, src).expect("write source");
    path
}

#[test]
fn a_non_string_second_operand_is_refused() {
    let path = write(
        "assert_paren_code",
        "main.mind",
        "fn main() -> i64 {\n    let x: i64 = 3;\n    assert(x == 2, 9);\n    return 5;\n}\n",
    );
    let out = Command::new(common::mindc_bin())
        .arg("check")
        .arg(&path)
        .output()
        .expect("run mindc check");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!out.status.success(), "must not pass: {text}");
    assert!(
        text.contains("second operand must be a string message"),
        "{text}"
    );
}

#[test]
fn a_tuple_condition_is_refused() {
    let path = write(
        "assert_paren_triple",
        "main.mind",
        "fn main() -> i64 {\n    let x: i64 = 3;\n    assert(x == 2, x == 3, x == 4);\n    return 5;\n}\n",
    );
    let out = Command::new(common::mindc_bin())
        .arg("check")
        .arg(&path)
        .output()
        .expect("run mindc check");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!out.status.success(), "must not pass: {text}");
    assert!(text.contains("not a tuple"), "{text}");
}

/// `assert x, b"k"` lost its message: the parser read `b"k"` as a statement of its own.
#[test]
fn a_byte_string_is_a_message_in_both_forms() {
    for (n, form) in [
        "assert x == 2, b\"x must be 2\";",
        "assert (x == 2, b\"x must be 2\");",
    ]
    .into_iter()
    .enumerate()
    {
        let in_function = format!(
            "fn g(x: i64) -> i64 {{\n    {form}\n    return x;\n}}\n\n#[test]\nfn t() {{\n    \
             let x: i64 = g(3);\n}}\n"
        );
        let in_test = format!("#[test]\nfn t() {{\n    let x: i64 = 3;\n    {form}\n}}\n");
        for (place, source) in [("function", in_function), ("test", in_test)] {
            let run = |name: &str, source: &str| {
                let path = write(&format!("assert_bytes_{place}_{n}"), name, source);
                let out = Command::new(common::mindc_bin())
                    .arg("test")
                    .arg(&path)
                    .output()
                    .expect("run mindc test");
                let text = [out.stdout, out.stderr].concat();
                let text = String::from_utf8_lossy(&text).into_owned();
                (out.status.code(), text)
            };
            let (code, text) = run("false.mind", &source);
            assert_eq!(code, Some(1), "{place}, {form}: {text}");
            assert!(text.contains("x must be 2"), "{place}, {form}: {text}");
            let (code, text) = run("true.mind", &source.replace('3', "2"));
            assert_eq!(code, Some(0), "{place}, {form}: {text}");

            let format = |text: &str| libmind::fmt::format_source(text, &Default::default());
            assert_eq!(format(&source).expect("formats"), source);
        }
    }
}

#[test]
fn a_second_operand_that_is_no_string_is_refused_at_its_place() {
    for operand in ["9", "x", "-1", "f(b\"k\")", "c\"k\"", "return x"] {
        for gap in [" ", "\n        "] {
            let source =
                format!("fn f(x: i64) -> i64 {{\n    assert x == 2,{gap}{operand};\n    x\n}}\n");
            let errors = libmind::parser::parse(&source).expect_err(&source);
            let text = errors[0].to_string();
            assert!(
                text.contains("second operand must be a string message"),
                "{source}: {text}"
            );
            let want = source.find(',').expect("comma") + 1 + gap.len();
            assert_eq!(errors[0].offset, want, "{source}");
        }
    }
    // A last comma has nothing behind it that could be lost.
    for end in [",;", ", }"] {
        let source = format!("fn f(x: i64) {{\n    assert x == 2{end}");
        let source = if end.ends_with('}') {
            source
        } else {
            source + "\n}"
        };
        assert!(libmind::parser::parse(&source).is_ok(), "{source}");
    }
}

#[test]
fn the_formatter_keeps_the_parenthesised_spelling() {
    // Canonical output for the form is unchanged: `assert (cond, "msg")`, so a
    // file the formatter accepted before still formats to the same bytes.
    let canonical = "fn main() -> i64 {\n    let x: i64 = 3;\n    assert (x == 3, \"x must be 3\");\n    assert x == 3, \"bare\";\n    assert (x == 3);\n    return 5;\n}\n";
    let path = write("assert_paren_fmt", "main.mind", canonical);
    let out = Command::new(common::mindc_bin())
        .args(["fmt", "--check"])
        .arg(&path)
        .output()
        .expect("run mindc fmt --check");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let tight = canonical.replace("assert (x == 3, ", "assert(x == 3, ");
    let path = write("assert_paren_fmt_tight", "main.mind", &tight);
    let out = Command::new(common::mindc_bin())
        .arg("fmt")
        .arg(&path)
        .output()
        .expect("run mindc fmt");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(std::fs::read_to_string(&path).expect("read"), canonical);
}

#[cfg(all(unix, feature = "mlir-build", feature = "std-surface"))]
#[test]
fn a_native_build_aborts_on_a_false_parenthesised_assert() {
    use std::os::unix::process::ExitStatusExt;
    for (target, cond, aborts) in [
        ("assert_paren_native_false", "x == 2", true),
        ("assert_paren_native_true", "x == 3", false),
    ] {
        let dir = common::scratch_dir(target);
        std::fs::write(
            dir.join("Mind.toml"),
            "[package]\nname = \"ap\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\noutput = \"ap\"\ntarget = \"cpu\"\n\n[targets.cpu]\nbackend = \"cpu\"\nsources = [\"main.mind\"]\n",
        )
        .expect("write Mind.toml");
        std::fs::write(
            dir.join("main.mind"),
            format!("fn main() -> i64 {{\n    let x: i64 = 3;\n    assert({cond}, \"x must be 2\");\n    return 5;\n}}\n"),
        )
        .expect("write main.mind");
        let out = Command::new(common::mindc_bin())
            .args(["build", "--backend", "mlir"])
            .current_dir(&dir)
            .output()
            .expect("run mindc build");
        if !common::gate::compiled(target, &out) {
            return;
        }
        let run = Command::new(dir.join("target").join("debug").join("ap"))
            .output()
            .expect("run the built executable");
        if aborts {
            assert!(
                run.status.signal() == Some(6) || run.status.code() == Some(134),
                "{target}: a false assert must abort, got {:?}",
                run.status
            );
        } else {
            assert_eq!(run.status.code(), Some(5), "{target}");
        }
    }
}

/// A failing native `assert` names its source span and message on stderr
/// before it aborts, so the failure is diagnosable without a debugger; a
/// passing assert prints nothing.
#[cfg(all(unix, feature = "mlir-build", feature = "std-surface"))]
#[test]
fn a_failing_native_assert_reports_its_span_and_message() {
    use std::os::unix::process::ExitStatusExt;
    let message_assert = "assert x == 2, \"x must be 2\";";
    let bare_assert = "assert x == 4;";
    for (target, body, expect) in [
        (
            "assert_diag_message",
            message_assert,
            Some(": x must be 2\n"),
        ),
        ("assert_diag_bare", bare_assert, Some("\n")),
        ("assert_diag_pass", "assert x == 3, \"x must be 3\";", None),
    ] {
        let dir = common::scratch_dir(target);
        std::fs::write(
            dir.join("Mind.toml"),
            "[package]\nname = \"ad\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\noutput = \"ad\"\ntarget = \"cpu\"\n\n[targets.cpu]\nbackend = \"cpu\"\nsources = [\"main.mind\"]\n",
        )
        .expect("write Mind.toml");
        let source =
            format!("fn main() -> i64 {{\n    let x: i64 = 3;\n    {body}\n    return 5;\n}}\n");
        std::fs::write(dir.join("main.mind"), &source).expect("write main.mind");
        let out = Command::new(common::mindc_bin())
            .args(["build", "--backend", "mlir"])
            .current_dir(&dir)
            .output()
            .expect("run mindc build");
        if !common::gate::compiled(target, &out) {
            return;
        }
        let run = Command::new(dir.join("target").join("debug").join("ad"))
            .output()
            .expect("run the built executable");
        let stderr = String::from_utf8_lossy(&run.stderr).into_owned();
        match expect {
            Some(tail) => {
                assert!(
                    run.status.signal() == Some(6) || run.status.code() == Some(134),
                    "{target}: a false assert must abort, got {:?}",
                    run.status
                );
                let start = source.find("assert").expect("assert offset");
                let head = format!("mind: assertion failed at source span {start}..");
                assert!(stderr.starts_with(&head), "{target}: stderr {stderr:?}");
                assert!(stderr.ends_with(tail), "{target}: stderr {stderr:?}");
                assert_eq!(stderr.lines().count(), 1, "{target}: stderr {stderr:?}");
            }
            None => {
                assert_eq!(run.status.code(), Some(5), "{target}");
                assert!(stderr.is_empty(), "{target}: stderr {stderr:?}");
            }
        }
    }
}
