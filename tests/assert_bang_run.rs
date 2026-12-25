// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `!` that touches the word `assert`. With a `(` behind it the form is refused, because it reads
//! as an assert of the condition and is the opposite. Without brackets, `assert!x` is `assert !x`,
//! and `mindc fmt` writes it so.

mod common;

use std::process::Command;

fn write(target: &str, name: &str, src: &str) -> std::path::PathBuf {
    let dir = common::scratch_dir(target);
    let path = dir.join(name);
    std::fs::write(&path, src).expect("write source");
    path
}

/// `assert!(c)` was read as `assert !(c)`: a test with a false condition passed with status 0.
#[test]
fn an_assert_with_a_bang_that_touches_the_word_is_refused() {
    let source = |form: &str| {
        format!("fn main() -> i64 {{\n    let x: i64 = 3;\n    {form};\n    return 0;\n}}\n")
    };
    for form in [
        "assert!(x == 2)",
        "assert! (x == 2)",
        "assert!(x == 3, \"m\")",
    ] {
        let text = source(form);
        let errors = libmind::parser::parse(&text).expect_err(form);
        assert_eq!(errors[0].cause_code, Some("E1105"), "{form}");
        assert_eq!(errors[0].offset, text.find('!').expect("bang"), "{form}");
        assert!(errors[0].to_string().contains("`assert !(cond)`"), "{form}");
        let path = write("assert_bang", "main.mind", &text);
        for args in [
            ["check"].as_slice(),
            &["fmt", "--check"],
            &["fmt"],
            &["test"],
        ] {
            let out = Command::new(common::mindc_bin())
                .args(args)
                .arg(&path)
                .output()
                .expect("run mindc");
            let said = [out.stdout, out.stderr].concat();
            let said = String::from_utf8_lossy(&said);
            assert!(!out.status.success(), "{args:?} {form}: {said}");
            assert!(said.contains("E1105"), "{args:?} {form}: {said}");
        }
        assert_eq!(std::fs::read_to_string(&path).expect("read"), text);
    }
    // The control: with a blank it is the opposite of the condition, and stays so.
    for form in ["assert !(x == 2)", "assert !x"] {
        assert!(libmind::parser::parse(&source(form)).is_ok(), "{form}");
    }
    let kept = source("assert !(x == 2)");
    let format = |text: &str| libmind::fmt::format_source(text, &Default::default());
    assert_eq!(format(&kept).expect("formats"), kept);
}

/// The value of a name without brackets: accepted, true for `false`, and formatted with a blank.
#[test]
fn a_bang_without_brackets_is_the_opposite_of_the_name() {
    let source = |form: &str, value: &str| {
        format!("#[test]\nfn t() {{\n    let x: bool = {value};\n    {form};\n}}\n")
    };
    let run = |args: &[&str], text: &str| {
        let path = write("assert_bang_name", "main.mind", text);
        let out = Command::new(common::mindc_bin())
            .args(args)
            .arg(&path)
            .output()
            .expect("run mindc");
        let said = [out.stdout, out.stderr].concat();
        let said = String::from_utf8_lossy(&said).into_owned();
        let after = std::fs::read_to_string(&path).expect("read");
        (out.status.success(), said, after)
    };
    for form in ["assert!x", "assert !x"] {
        let (right, said, _) = run(&["check", "--no-fmt"], &source(form, "false"));
        assert!(right, "{form}: {said}");
        for (value, passes) in [("false", true), ("true", false)] {
            let (right, said, _) = run(&["test"], &source(form, value));
            assert_eq!(right, passes, "{form}, {value}: {said}");
            assert!(said.contains("1 test"), "{form}, {value}: {said}");
        }
        let (right, said, after) = run(&["fmt"], &source(form, "false"));
        assert!(right, "{form}: {said}");
        assert_eq!(after, source("assert !x", "false"), "{form}");
    }
}
