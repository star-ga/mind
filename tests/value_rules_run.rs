// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A value keeps its type: each rule has programs that both back ends refuse by name and programs
//! that both give the same right value for (or that the native one refuses by name).
//!
//! `fixtures/value_rules/programs.tsv` holds them, one program on a line: the rule, a name, what
//! is wanted (`refused CODE`, `runs OUTPUT`, or `warns OUTPUT` for a form that release 0.11 refuses) and the source, with `\n` for a line end.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test value_rules_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::{require_mindc, scratch_dir};

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const PROGRAMS: &str = include_str!("fixtures/value_rules/programs.tsv");

/// The status of a program that the native back end does not take yet: it names the form.
const NATIVE_REFUSES: i32 = 3;

/// What a stage of the tool chain says when the compiler gave it a program that it cannot take.
const RAW: [&str; 4] = [
    "mlir-opt failed",
    "mlir-translate failed",
    "undefined reference",
    "panicked at",
];

fn mindc(dir: &Path, args: &[&str]) -> (Option<i32>, String) {
    let out: Output = Command::new(require_mindc())
        .args(args)
        .current_dir(dir)
        .output()
        .expect("spawn mindc");
    let mut log = String::from_utf8_lossy(&out.stdout).into_owned();
    log.push_str(&String::from_utf8_lossy(&out.stderr));
    (out.status.code(), log)
}

/// Build the program of `dir` with `backend`: the log, and the artifact when there is one.
fn build(dir: &Path, backend: &str) -> (Option<i32>, String, Option<PathBuf>) {
    let artifact = dir.join(format!("{backend}.out"));
    let out = format!("--out={}", artifact.display());
    let target = match dir.join("Mind.toml").exists() {
        true => vec!["build", "--backend", backend, &out],
        false => vec!["build", "--backend", backend, &out, "main.mind"],
    };
    let (status, log) = mindc(dir, &target);
    (status, log, artifact.exists().then_some(artifact))
}

fn assert_refused(name: &str, dir: &Path, code: &str) {
    if code.starts_with('E') {
        let (status, log) = mindc(dir, &["check", "--no-fmt", "."]);
        assert_eq!(status, Some(1), "{name}: check accepts it\n{log}");
        assert!(log.contains(code), "{name}: {code} is absent\n{log}");
    }
    for backend in ["mlir", "native"] {
        let (status, log, artifact) = build(dir, backend);
        let refused = matches!(status, Some(1 | NATIVE_REFUSES));
        assert!(refused, "{name}: {backend} gives {status:?}\n{log}");
        assert!(artifact.is_none(), "{name}: {backend} left an artifact");
        for raw in RAW {
            assert!(!log.contains(raw), "{name}: {backend} says `{raw}`\n{log}");
        }
        if backend == "mlir" {
            assert!(log.contains(code), "{name}: {code} is absent\n{log}");
        }
    }
}

fn assert_runs(name: &str, dir: &Path, wanted: &str) {
    let (printed, status) = match wanted.split_once(" status ") {
        Some((printed, status)) => (printed, status.parse().expect("a status")),
        None => (wanted, 0),
    };
    for backend in ["mlir", "native"] {
        let (built, log, artifact) = build(dir, backend);
        if backend == "native" && built == Some(NATIVE_REFUSES) {
            continue;
        }
        let artifact = artifact.unwrap_or_else(|| panic!("{name}: {backend} refuses it\n{log}"));
        let out = Command::new(artifact).output().expect("run the artifact");
        let text = String::from_utf8_lossy(&out.stdout);
        let words: Vec<&str> = text.split_whitespace().collect();
        assert_eq!(words.join(" "), printed.trim(), "{name}: {backend}");
        assert_eq!(out.status.code(), Some(status), "{name}: {backend}");
    }
}

/// Judge each program of `rule`; `refused` and `runs` say how many there are at least.
fn judge(rule: &str, refused: usize, runs: usize) {
    let (mut seen_refused, mut seen_runs) = (0, 0);
    for line in PROGRAMS.lines() {
        let mut columns = line.splitn(4, '\t');
        let mut next = || columns.next().expect("four columns");
        let (of, name, wanted, source) = (next(), next(), next(), next());
        if of != rule {
            continue;
        }
        let dir = scratch_dir("value_rules").join(name);
        std::fs::create_dir_all(&dir).expect("a folder");
        let source = source.replace("\\n", "\n");
        std::fs::write(dir.join("main.mind"), source).expect("write the program");
        match wanted.split_once(' ') {
            Some(("refused", code)) => {
                seen_refused += 1;
                assert_refused(name, &dir, code);
            }
            Some(("warns", printed)) => {
                seen_runs += 1;
                let (status, log) = mindc(&dir, &["check", "--no-fmt", "."]);
                assert_eq!(status, Some(0), "{name}: check refuses it\n{log}");
                let words = "release 0.11 refuses it";
                assert!(log.contains(words), "{name}: no warning\n{log}");
                assert_runs(name, &dir, printed);
            }
            Some(("runs", printed)) => {
                seen_runs += 1;
                assert_runs(name, &dir, printed);
            }
            _ => panic!("{name}: `{wanted}` is no wanted result"),
        }
    }
    assert!(seen_refused >= refused, "{rule}: {seen_refused} refused");
    assert!(seen_runs >= runs, "{rule}: {seen_runs} run");
}

#[test]
fn a_function_without_a_declared_result_gives_no_value() {
    judge("undeclared", 9, 1);
}

#[test]
fn a_number_is_rounded_once_for_an_f32() {
    judge("one_rounding", 1, 8);
}

#[test]
fn a_place_of_an_enum_takes_no_other_enum() {
    judge("other_enum", 13, 1);
}

#[test]
fn a_tuple_has_the_parts_that_its_place_declares() {
    judge("tuple_size", 11, 1);
}

#[test]
fn a_bool_is_no_number_and_a_number_is_no_bool() {
    judge("truth", 34, 2);
}

#[test]
fn an_enum_and_a_record_are_no_numbers() {
    judge("enum_number", 7, 2);
}

#[test]
fn a_written_number_is_in_the_range_of_its_place() {
    judge("range", 30, 8);
}

#[test]
fn a_call_on_the_name_of_a_type_judges_its_arguments() {
    judge("type_call", 6, 1);
}

#[test]
fn only_a_let_mut_name_is_the_root_of_an_assignment() {
    judge("place_root", 5, 6);
}

#[test]
fn a_method_of_a_list_gets_its_number_of_arguments() {
    judge("arity", 1, 1);
}

#[test]
fn a_built_program_draws_no_random_tensor() {
    judge("random", 1, 1);
}

#[test]
fn an_index_is_an_integer() {
    judge("index", 2, 1);
}

/// The function of the other file gives no value, so the one that ends in its call has none.
#[test]
fn the_end_of_a_function_of_another_file_gives_no_value() {
    let dir = scratch_dir("value_rules").join("other_file");
    std::fs::create_dir_all(&dir).expect("a folder");
    let write = |name: &str, text: &str| std::fs::write(dir.join(name), text).expect("write");
    let manifest =
        "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n";
    write("Mind.toml", manifest);
    write("h.mind", "pub fn helper() { let z: i64 = 1; }\n");
    let main = |end: &str| {
        format!(
            "import h;\nfn f(x: i64) -> i64 {{ {end} }}\n\
             fn main() -> i64 {{ print(f(1) + 50); return 0; }}\n"
        )
    };
    write("main.mind", &main("h.helper();"));
    assert_refused("other_file", &dir, "E2001");
    write("main.mind", &main("h.helper(); return x;"));
    let (status, log) = mindc(&dir, &["check", "--no-fmt", "."]);
    assert_eq!(status, Some(0), "a function with a value\n{log}");
}

/// A text alone says how to repair the program: the form to write stands in the message.
#[test]
fn the_message_names_the_form_to_write() {
    let rows = [
        ("if n { return 1; }", "n != 0"),
        ("let k: i64 = n > 2; return k;", "as i64"),
        ("return -(n > 2);", "as i64"),
        ("A[0] = 5; return n;", "let mut a = A;"),
        ("let a: i8 = 200; return a as i64;", "(200) as i8"),
        ("let u = n as u8; return (-u) as i64;", "0 - x"),
        ("let v: array<i64> = [4]; return v[n > 2];", "a[i as i64]"),
        ("return g(n);", "fn g(..) -> i64"),
    ];
    for (at, (body, form)) in rows.iter().enumerate() {
        let dir = scratch_dir("value_rules").join(format!("text_{at}"));
        std::fs::create_dir_all(&dir).expect("a folder");
        let source = format!(
            "const A: [i64; 2] = [1, 2]; fn g(x: i64) {{ x }}\nfn f(n: i64) -> i64 {{ {body} return 0; }}\n"
        );
        std::fs::write(dir.join("main.mind"), source).expect("write the program");
        let (status, log) = mindc(&dir, &["check", "--no-fmt", "main.mind"]);
        assert_eq!(status, Some(1), "{body}: {log}");
        assert!(log.contains(form), "{body}: `{form}` is absent\n{log}");
        assert!(log.contains("main.mind:2:"), "{body}: the place\n{log}");
    }
}
