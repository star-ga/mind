// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The help of a refused `print` or comparison names only forms that build.
//!
//! The help said `let n: i64 = ...` for a value of no known type, and that program was refused
//! again: the type is lost where the value comes from, not where it is read.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test refusal_help_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{can_build, printed_text};
use common::{require_mindc, scratch_dir};
use std::process::Command;

/// The key of a `print` that would write an address.
const PRINT: &str = "lower.print_operand";

/// The program with `body`; its `score()` is 1.
fn written(decls: &str, body: &str) -> String {
    format!("{decls}\nfn score() -> i64 {{\n{body}\nreturn 1;\n}}\n")
}

/// What the build of `main` says when it refuses it.
fn refusal(stem: &str, main: &str, key: &str) -> String {
    let dir = scratch_dir("refusal_help").join(stem);
    std::fs::create_dir_all(&dir).expect("folder");
    let source = format!("{main}\nfn main() -> i64 {{ return score(); }}\n");
    std::fs::write(dir.join("main.mind"), source).expect("source");
    let out = Command::new(require_mindc())
        .args(["build", "--backend", "mlir", "--emit=binary", "--no-cache"])
        .args(["--out=image", "main.mind"])
        .current_dir(&dir)
        .output()
        .expect("spawn mindc build");
    let log = String::from_utf8_lossy(&[out.stdout, out.stderr].concat()).into_owned();
    assert!(!out.status.success() && log.contains(key), "{stem}\n{log}");
    log
}

/// The forms that the help of the first refusal in `log` names, in backquotes.
fn proposed(log: &str, key: &str) -> Vec<String> {
    let mut lines = log.lines().skip_while(|line| !line.contains(key));
    let help = lines.find(|line| line.starts_with("help:"));
    let help = help.unwrap_or_else(|| panic!("no help\n{log}"));
    help.split('`')
        .skip(1)
        .step_by(2)
        .map(str::to_string)
        .collect()
}

/// A form that a help names, the declarations and the body of its program, and what that prints.
type Form<'a> = (&'a str, &'a str, &'a str, &'a str);

/// A list of numbers and a list of texts whose element is printed. A number gets a line end, a
/// text is written as it is.
const PRINTED_NUMBER: Form = (
    "let mut v: array<i64> = []",
    "",
    "let mut v: array<i64> = [];\nv.push(3);\nlet n: i64 = v[0];\nprint(n);",
    "3\n",
);
const PRINTED_TEXT: Form = (
    "let mut v: array<string> = []",
    "",
    "let mut v: array<string> = [];\nv.push(\"ab\");\nlet n: string = v[0];\nprint(n);",
    "ab",
);

/// What the help of a comparison with an operand of no known type names.
const KNOWN: &[Form] = &[
    (
        "let mut v: array<i64> = []",
        "",
        "let mut v: array<i64> = [];\nv.push(3);\nv.push(3);\nlet n: i64 = v[0];\n\
         if n == v[1] { print(7); }",
        "7\n",
    ),
    (
        "let mut v: array<string> = []",
        "",
        "let mut v: array<string> = [];\nv.push(\"ab\");\nv.push(\"ab\");\n\
         if v[0] == v[1] { print(7); }",
        "7\n",
    ),
    (
        "let a: Option<i64> = Some(1)",
        "",
        "let a: Option<i64> = Some(1);\nif a == Some(1) { print(7); }",
        "7\n",
    ),
    (
        "string_eq(a, b)",
        "fn same(a: string, b: string) -> bool { return string_eq(a, b) != 0; }",
        "if same(\"ab\", \"ab\") { print(7); }",
        "7\n",
    ),
];

/// Each form in the help of a refusal, written into the refused program, builds and prints the
/// right value. A form without a program here is a red test.
#[test]
fn each_form_that_the_help_names_prints_the_value() {
    if !can_build() {
        return;
    }
    // A refused program, its code, and each form that its help names.
    type Help<'a> = (&'a str, &'a str, &'a str, &'a str, &'a [Form<'a>]);
    let refused: [Help; 6] = [
        // The store is refused before the `print` is read: the list holds texts.
        (
            "stored",
            "E2001",
            "",
            "let mut v: array<i64> = [];\nv.push(\"ab\");\nlet n: i64 = v[0];\nprint(n);",
            &[PRINTED_TEXT],
        ),
        (
            "type_parameter",
            PRINT,
            "fn show<T>(x: T) -> i64 { print(x); return 0; }",
            "let n: i64 = show(3);",
            &[
                PRINTED_NUMBER,
                PRINTED_TEXT,
                (
                    "print(x as i64)",
                    "fn show<T>(x: T) -> i64 { print(x as i64); return 0; }",
                    "let n: i64 = show(3);",
                    "3\n",
                ),
            ],
        ),
        (
            "line",
            PRINT,
            "",
            "let x: i32 = 3;\nprintln(x);",
            &[(
                "println(x as i64)",
                "",
                "let x: i32 = 3;\nprintln(x as i64);",
                "3\n",
            )],
        ),
        (
            "two_operands",
            "E2038",
            "",
            "let mut v: array<i64> = [];\nv.push(\"ab\");\nv.push(\"ab\");\nlet n: i64 = v[0];\n\
             if n == v[1] { print(7); }",
            KNOWN,
        ),
        (
            "part",
            "E2005",
            "",
            "let mut v: array<i64> = [];\nv.push(\"ab\");\nlet n: i64 = v[0];\n\
             if (n, 1) == (3, 1) { print(7); }",
            KNOWN,
        ),
        (
            "two_types",
            "E2005",
            "",
            "let mut a = Some(1);\na = Ok(2);\nif a == Some(2) { print(7); }",
            KNOWN,
        ),
    ];
    for (name, key, decls, body, forms) in &refused {
        let names = proposed(&refusal(name, &written(decls, body), key), key);
        assert!(!names.is_empty(), "{name}: the help names a form");
        for form in &names {
            assert!(
                forms.iter().any(|known| known.0 == form),
                "{name}: no program holds `{form}`"
            );
        }
        for (at, (form, decls, body, want)) in forms.iter().enumerate() {
            assert!(
                names.iter().any(|n| n == form),
                "{name}: the help must name `{form}`"
            );
            let text = printed_text(&format!("refusal_help_{name}_{at}"), &written(decls, body));
            assert_eq!(text.as_deref(), Some(*want), "{name}: `{form}`");
        }
    }
}
