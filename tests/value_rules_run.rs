// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A value keeps its type: each rule has programs that both back ends refuse by name and programs
//! that both give the same right value for (or that the native one refuses by name).
//!
//! `fixtures/value_rules/programs.tsv` holds them, one program on a line: the rule, a name, what
//! is wanted (`refused CODE`, `runs OUTPUT`, or `warns OUTPUT` for a form that a later release
//! refuses) and the source, with `\n` for a line end.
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
                let words = [
                    "release 0.11 refuses it",
                    "a later release refuses it",
                    "from 0.11 on",
                ];
                let told = words.iter().any(|words| log.contains(words));
                assert!(told, "{name}: no warning\n{log}");
                assert_runs(name, &dir, printed);
            }
            Some(("runs", printed)) => {
                seen_runs += 1;
                let (_, log) = mindc(&dir, &["check", "--no-fmt", "."]);
                assert!(!log.contains("release 0.11"), "{name}: a warning\n{log}");
                assert_runs(name, &dir, printed);
            }
            _ => panic!("{name}: `{wanted}` is no wanted result"),
        }
    }
    assert!(seen_refused >= refused, "{rule}: {seen_refused} refused");
    assert!(seen_runs >= runs, "{rule}: {seen_runs} run");
}

#[test]
fn a_function_without_a_declared_result_gives_what_an_i64_holds() {
    judge("undeclared", 32, 26);
}

#[test]
fn a_number_is_rounded_once_for_an_f32() {
    judge("one_rounding", 1, 10);
}

#[test]
fn a_place_of_an_enum_takes_another_enum_only_by_its_number() {
    judge("other_enum", 16, 8);
}

#[test]
fn a_tuple_has_the_parts_that_its_place_declares() {
    judge("tuple_size", 11, 3);
}

#[test]
fn a_place_of_the_type_bool_takes_no_number_but_a_bit() {
    judge("truth", 12, 34);
}

#[test]
fn a_record_is_no_number_and_an_enum_only_with_a_warning() {
    judge("enum_number", 5, 7);
}

#[test]
fn a_written_number_is_in_the_range_of_its_place() {
    judge("range", 21, 22);
}

#[test]
fn a_call_on_the_name_of_a_type_judges_its_arguments() {
    judge("type_call", 5, 2);
}

#[test]
fn only_a_let_mut_name_is_the_root_of_an_assignment() {
    judge("place_root", 6, 7);
}

#[test]
fn a_method_of_a_list_gets_its_number_of_arguments() {
    judge("arity", 1, 1);
}

#[test]
fn a_built_program_draws_no_random_tensor() {
    judge("random", 3, 1);
}

#[test]
fn an_index_is_an_integer() {
    judge("index", 1, 2);
}

/// The function of the other file gives no value, so the one that ends in its call has none.
#[test]
fn the_end_of_a_function_of_another_file_gives_no_value() {
    let dir = scratch_dir("value_rules").join("other_file");
    let helper = "pub fn helper() { let z: i64 = 1; }\n";
    let main = |end: &str| {
        format!(
            "import h;\nfn f(x: i64) -> i64 {{ {end} }}\n\
             fn main() -> i64 {{ print(f(1) + 50); return 0; }}\n"
        )
    };
    write_project(
        &dir,
        &[("h.mind", helper), ("main.mind", &main("h.helper();"))],
    );
    assert_refused("other_file", &dir, "E2001");
    let main = main("h.helper(); return x;");
    write_project(&dir, &[("h.mind", helper), ("main.mind", &main)]);
    let (status, log) = mindc(&dir, &["check", "--no-fmt", "."]);
    assert_eq!(status, Some(0), "a function with a value\n{log}");
}

fn write_project(dir: &Path, files: &[(&str, &str)]) {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).expect("a folder");
    let manifest =
        "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n";
    for (name, text) in [("Mind.toml", manifest)].iter().chain(files) {
        std::fs::write(dir.join(name), text).expect("write");
    }
}

/// `(name, util.mind, body of main, wanted)` as in the table: the call reaches a function of another
/// file. What stands behind a `~` in the body are declarations beside main.
const OTHER_FILE: &[(&str, &str, &str, &str)] = &[
    (
        "seen",
        "pub fn size(v: array<i64>) { v.len() }\n",
        "let v: array<i64> = [1, 2, 3]; print(util.size(v));",
        "runs 3",
    ),
    (
        "changed",
        "pub fn raw(x: u64) { x }\n",
        "print(util.raw(18446744073709551615) / 2);",
        "refused E2001",
    ),
    (
        "unseen",
        "pub fn g(n: i64) { let m = {1: n}; m.get(1) }\n",
        "print(util.g(4));",
        "warns 4",
    ),
    (
        "name_of_a_predicate",
        "pub fn is_dir(n: i64) -> i64 { return n; }\n",
        "let b: bool = util.is_dir(1); if b { print(1); }",
        "warns 1",
    ),
    (
        "bare_name_of_a_predicate",
        "pub fn is_dir(n: i64) -> i64 { return n; }\n",
        "let b: bool = is_dir(1); if b { print(1); }",
        "warns 1",
    ),
    (
        "an_i64_beside_a_u8",
        "pub fn g(a: i64, b: u8) { a + b }\n",
        "let b: u8 = 200; print(util.g(100, b));",
        "runs 300",
    ),
    (
        "field_of_a_record",
        "pub struct Q { w: i64 }\npub fn make() -> Q { return Q { w: 700 }; }\n",
        "print(g()); print(h()); ~ struct P { w: u8 } fn g() { let q = util.make(); q.w } \
         fn h() { util.make().w }",
        "warns 700 700",
    ),
    (
        "method_of_a_record",
        "pub struct Q { w: i64 }\npub fn make() -> Q { return Q { w: 700 }; }\n\
         pub fn q_get(q: Q) -> i64 { return q.w; }\n",
        "print(g()); ~ struct P { w: u8 } fn p_get(p: P) -> u8 { return p.w; } \
         fn g() { let q = util.make(); q.get() }",
        "warns 700",
    ),
];

#[test]
fn a_function_of_another_file_is_judged_by_its_own_file() {
    for (name, util, body, wanted) in OTHER_FILE {
        let dir = scratch_dir("value_rules").join(format!("far_{name}"));
        let (body, beside) = body.split_once('~').unwrap_or((body, ""));
        let main = format!("import util;\n{beside}\nfn main() -> i64 {{ {body} return 0; }}\n");
        write_project(&dir, &[("util.mind", util), ("main.mind", &main)]);
        let (_, log) = mindc(&dir, &["check", "--no-fmt", "."]);
        let (kind, rest) = wanted.split_once(' ').expect("two words");
        assert_eq!(
            log.contains("release 0.11"),
            kind == "warns",
            "{name}\n{log}"
        );
        match kind {
            "refused" => assert_refused(name, &dir, rest),
            _ => assert_runs(name, &dir, rest),
        }
    }
}

/// The user of a module of std can not repair it.
#[test]
fn a_module_of_std_gives_its_importer_no_warning() {
    let dir = scratch_dir("value_rules").join("std_import");
    let main = "import std.https_record;\nimport std.tls13_client_hello;\n\
                fn main() -> i64 { let a = 1; a = 2; print(a); return 0; }\n";
    write_project(&dir, &[("main.mind", main)]);
    let (status, log, artifact) = build(&dir, "mlir");
    assert!(artifact.is_some(), "{status:?}\n{log}");
    assert_eq!(
        log.matches("[not_mutable]").count(),
        1,
        "only the own one\n{log}"
    );
    assert!(log.contains("main.mind:3:"), "the place\n{log}");
}

/// A closure that takes a variable from outside stores in the variable, not in a constant with its
/// name.
#[test]
fn the_name_that_a_closure_takes_hides_a_constant() {
    let dir = scratch_dir("value_rules").join("closure_name");
    let main = "struct P { x: i64 }\nconst p: i64 = 1;\n\
                fn main() -> i64 { let mut p = P { x: 1 }; \
                let f = |p; k: i64| -> i64 { p.x = k; p.x }; print(f(7)); return 0; }\n";
    write_project(&dir, &[("main.mind", main)]);
    // The native build reads the closure as it is written, the check reads the function made of it.
    let (_, log, _) = build(&dir, "native");
    assert!(
        log.contains("lane."),
        "it names the form that it does not take\n{log}"
    );
    assert!(!log.contains("E2402") && !log.contains("E2009"), "{log}");
}

/// The text of a report alone says how to repair the program: the form to write stands in it.
#[test]
fn the_message_names_the_form_to_write() {
    let refused = [
        ("let b: bool = 2; if b { return 1; }", "n != 0"),
        ("return (-true) as i64;", "as i64"),
        ("A[0] = 5; return n;", "`let mut`"),
        ("let a: i8 = 200; return a as i64;", "200 as i8"),
        ("let v: array<i64> = [4]; return v[1.5];", "a[i as i64]"),
        ("return g(n) as i64;", "fn g(..) -> u8"),
        ("return k(1.5) as i64;", "fn k(..) -> f32"),
    ];
    let warned = [
        ("let b: bool = n; if b { return 1; }", "n != 0"),
        ("let b = n > 2; return -b;", "(b as i64)"),
        ("let t: (i64, i64) = (n, n > 2); return t.0;", "b as i64"),
        ("return h(n);", "fn h(..) -> i64"),
        ("let e: E = F::Y; return e as i64;", "match"),
        ("let k = n; k += 1; return k;", "let mut k"),
    ];
    let rows = refused.iter().map(|row| (1, row));
    let rows = rows.chain(warned.iter().map(|row| (0, row)));
    for (at, (wanted, (body, form))) in rows.enumerate() {
        let dir = scratch_dir("value_rules").join(format!("text_{at}"));
        std::fs::create_dir_all(&dir).expect("a folder");
        let source = format!(
            "const A: [i64; 2] = [1, 2]; enum E {{ A, B }} enum F {{ X, Y }} \
             fn g(x: i64) {{ x as u8 }} fn k(x: f32) {{ 2.0 * x }} \
             fn h(n: i64) {{ let m = {{1: n}}; m.get(1) }}\n\
             fn f(n: i64) -> i64 {{ {body} return 0; }}\n"
        );
        std::fs::write(dir.join("main.mind"), source).expect("write the program");
        let (status, log) = mindc(&dir, &["check", "--no-fmt", "main.mind"]);
        assert_eq!(status, Some(wanted), "{body}: {log}");
        assert!(log.contains(form), "{body}: `{form}` is absent\n{log}");
        assert!(log.contains("main.mind:2:"), "{body}: the place\n{log}");
    }
}
