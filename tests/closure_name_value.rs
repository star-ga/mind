// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The name of a closure is no value: a program can call a closure and nothing
//! else. Each row of `fixtures/closure_name_value.tsv` with a code is refused by
//! `mindc check`, by the build and by the text output, with that code at that
//! position and with no second report. Each row with a value passes the check
//! and prints that value, in two runs.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::{gate, require_mindc, scratch_dir, scratch_src_in};

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const TARGET: &str = "closure_name_value";
const TABLE: &str = include_str!("fixtures/closure_name_value.tsv");
const CLOSURE: &str = "let n: i64 = 5;\nlet f = |n; x: i64| -> i64 { x + n };";
/// The rows of each kind. A table that lost its rows compares nothing.
const REFUSED_ROWS: usize = 114;
const RIGHT_ROWS: usize = 42;

struct Row {
    /// A code (`E2037`), or the printed text.
    want: &'static str,
    name: &'static str,
    source: String,
    /// `(line, column)` of each `$`.
    marks: Vec<(usize, usize)>,
}

fn rows(refused: bool) -> Vec<Row> {
    let rows: Vec<Row> = TABLE
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(row)
        .filter(|r| r.want.starts_with('E') == refused)
        .collect();
    let want = if refused { REFUSED_ROWS } else { RIGHT_ROWS };
    assert_eq!(rows.len(), want, "the table and the count differ");
    rows
}

fn row(line: &'static str) -> Row {
    let cells: Vec<&str> = line.split('\t').collect();
    let [want, name, items, body] = cells[..] else {
        panic!("a row has four columns: {line}");
    };
    let marked = format!("{items}\npub fn main() -> i64 {{\n{body}\n0\n}}\n")
        .replace("\\n", "\n")
        .replace("@F", CLOSURE);
    let mut source = String::new();
    let mut marks = Vec::new();
    let (mut line_no, mut column) = (1, 1);
    for c in marked.chars() {
        match c {
            '$' => {
                marks.push((line_no, column));
                continue;
            }
            '\n' => (line_no, column) = (line_no + 1, 1),
            _ => column += 1,
        }
        source.push(c);
    }
    Row {
        want,
        name,
        source,
        marks,
    }
}

fn mindc(args: &[&str]) -> Output {
    let mut cmd = Command::new(require_mindc());
    cmd.args(args).output().expect("start mindc")
}

fn text(out: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

/// The code and the position of each refusal of the type check, in source order. A warning at such
/// a place refuses nothing.
fn reports(file: &Path) -> Vec<(String, usize, usize)> {
    let path = file.to_str().unwrap();
    let out = text(&mindc(&["check", path]));
    let mut found: Vec<(String, usize, usize)> = out
        .lines()
        .filter(|l| l.contains(": error: "))
        .filter_map(|l| {
            let (_, code) = l.split_once("[type_check::")?;
            let mut place = l.strip_prefix(path)?.trim_start_matches(':').split(':');
            let line = place.next()?.parse().ok()?;
            let column = place.next()?.parse().ok()?;
            Some((code.trim_end_matches(']').to_string(), line, column))
        })
        .collect();
    found.sort_by_key(|r| (r.1, r.2));
    found
}

/// Judge every row with `judge`, four at a time, and name all rows that fail.
fn each(test: &str, rows: &[Row], judge: impl Fn(&Row, &Path) -> Result<(), String> + Sync) {
    let dir = scratch_dir(TARGET).join(test);
    std::fs::create_dir_all(&dir).expect("create the folder of the test");
    let mut failed: Vec<String> = Vec::new();
    std::thread::scope(|s| {
        let part = rows.len().div_ceil(4);
        let jobs: Vec<_> = rows
            .chunks(part)
            .map(|chunk| {
                let (dir, judge) = (&dir, &judge);
                s.spawn(move || {
                    let bad = |r: &Row| {
                        let file = scratch_src_in(dir, &format!("{}.mind", r.name), &r.source);
                        judge(r, &file).err().map(|e| format!("{}: {e}", r.name))
                    };
                    chunk.iter().filter_map(bad).collect::<Vec<_>>()
                })
            })
            .collect();
        for job in jobs {
            failed.extend(job.join().expect("a row stopped the test"));
        }
    });
    assert!(
        failed.is_empty(),
        "{} of {} rows failed:\n{}",
        failed.len(),
        rows.len(),
        failed.join("\n")
    );
}

/// `out` ends with status 1, names the code and the first position, and no panic.
fn refused(r: &Row, file: &Path, out: &Output) -> Result<(), String> {
    let said = text(out);
    let (line, column) = r.marks[0];
    let place = format!(
        "{}:{line}:{column}",
        file.file_name().unwrap().to_str().unwrap()
    );
    let right = out.status.code() == Some(1) && said.contains(r.want) && said.contains(&place);
    if !right || said.contains("panicked") {
        return Err(format!("want {} at {place}: {said}", r.want));
    }
    Ok(())
}

/// `mindc run` of a project with the program as its entry.
fn run_as_a_project(r: &Row, file: &Path) -> Result<(), String> {
    let dir = file.with_extension("project");
    std::fs::create_dir_all(dir.join("src")).expect("create the project");
    let manifest =
        "[package]\nname = \"row\"\nversion = \"0.1.0\"\n\n[build]\nbackend = \"mlir\"\n";
    scratch_src_in(&dir, "Mind.toml", manifest);
    let main = scratch_src_in(&dir, "src/main.mind", &r.source);
    let mut cmd = Command::new(require_mindc());
    let out = cmd.current_dir(&dir).arg("run").output();
    refused(r, &main, &out.expect("start mindc"))
}

/// Build with MLIR. `None`: this host has no MLIR tools (never under the gate).
fn build(file: &Path) -> Option<(Output, PathBuf)> {
    let image = file.with_extension("bin");
    let out = mindc(&[
        "build",
        file.to_str().unwrap(),
        "--backend",
        "mlir",
        "--out",
        image.to_str().unwrap(),
    ]);
    if gate::is_capability_gap(&text(&out)) {
        gate::skipped(TARGET, "no MLIR tools");
        return None;
    }
    Some((out, image))
}

#[test]
fn the_check_refuses_each_place_one_time() {
    each("check", &rows(true), |r, file| {
        let want: Vec<_> = r
            .marks
            .iter()
            .map(|(line, column)| (r.want.to_string(), *line, *column))
            .collect();
        let got = reports(file);
        if want.is_empty() || got != want {
            return Err(format!("want {want:?}, got {got:?}"));
        }
        Ok(())
    });
}

#[test]
fn no_build_makes_a_program_of_a_refused_row() {
    each("build", &rows(true), |r, file| {
        let emitted = mindc(&[file.to_str().unwrap(), "--emit-mlir"]);
        if emitted.status.success() || !text(&emitted).contains(r.want) {
            return Err(format!("--emit-mlir: {}", text(&emitted)));
        }
        let Some((out, image)) = build(file) else {
            return Ok(());
        };
        // A build does not stop early for E2003: it keeps the code, not the place.
        if r.want == "E2003" {
            if out.status.code() != Some(1) || !text(&out).contains(r.want) {
                return Err(text(&out));
            }
        } else {
            refused(r, file, &out)?;
        }
        if image.exists() {
            return Err("the build left an image".to_string());
        }
        if r.want == "E2012" {
            let path = file.to_str().unwrap();
            let mut args = ["build", path, "--backend", "mlir", "--out"].to_vec();
            args.extend([image.to_str().unwrap(), "--emit"]);
            for emit in ["binary", "object"] {
                refused(r, file, &mindc(&[&args[..], &[emit]].concat()))?;
            }
            run_as_a_project(r, file)?;
        }
        Ok(())
    });
}

/// The evaluator behind `mindc test` has no closures: it names that and runs no
/// test. When it learns them, the rows with a value need a test there.
#[test]
fn the_test_runner_prints_no_closure() {
    let mut wanted = rows(true);
    wanted.retain(|r| ["return", "argument", "left", "equal", "print"].contains(&r.name));
    assert_eq!(wanted.len(), 5);
    each("runner", &wanted, |r, file| {
        let tested = r.source.replace("pub fn main", "pub fn body")
            + "\n#[test]\nfn t() {\n    assert(body() == 0);\n}\n";
        std::fs::write(file, tested).expect("write the test program");
        let out = mindc(&["test", file.to_str().unwrap()]);
        let said = text(&out);
        if out.status.code() != Some(1) || !said.contains("closure") || said.contains("1 passed") {
            return Err(said);
        }
        Ok(())
    });
}

#[test]
fn a_call_and_a_variable_with_the_name_stay_right() {
    each("right", &rows(false), |r, file| {
        let got = reports(file);
        if !got.is_empty() {
            return Err(format!("the check refuses it: {got:?}"));
        }
        let Some((out, image)) = build(file) else {
            return Ok(());
        };
        if !out.status.success() {
            return Err(text(&out));
        }
        for _ in 0..2 {
            let run = Command::new(&image).output().expect("start the program");
            let printed = String::from_utf8_lossy(&run.stdout).trim().to_string();
            if run.status.code() != Some(0) || printed != r.want {
                return Err(format!("want {}, got {printed} ({})", r.want, run.status));
            }
        }
        Ok(())
    });
}

/// The name of a closure takes the second report away only from the comparison
/// that reads it, not from another one on the same line.
#[test]
fn a_comparison_beside_the_name_keeps_its_report() {
    let dir = scratch_dir(TARGET).join("one_line");
    std::fs::create_dir_all(&dir).expect("create the folder of the test");
    let source = format!(
        "pub fn main() -> i64 {{\n{CLOSURE}\nlet s: string = \"a\";\nlet k: i64 = 1;\n\
         print(f); if s == k {{ print(f); }}\n0\n}}\n"
    );
    let got = reports(&scratch_src_in(&dir, "line.mind", &source));
    let codes: Vec<&str> = got.iter().map(|r| r.0.as_str()).collect();
    assert_eq!(codes, ["E2037", "E2038", "E2037"], "{got:?}");
}

/// `mindc run` refuses the name of the closure. `limits.f` is the constant of the
/// module `limits` and stays right beside a closure `f`.
#[test]
fn a_project_tells_the_closure_from_a_name_with_its_module() {
    let dir = scratch_dir(TARGET).join("project");
    std::fs::create_dir_all(dir.join("src")).expect("create the project");
    let manifest =
        "[package]\nname = \"named\"\nversion = \"0.1.0\"\n\n[build]\nbackend = \"mlir\"\n";
    scratch_src_in(&dir, "Mind.toml", manifest);
    scratch_src_in(&dir, "src/limits.mind", "pub const f: i64 = 30;\n");
    let run = |value: &str| {
        let source = format!(
            "import limits;\n\npub fn main() -> i64 {{\n{CLOSURE}\nprint({value});\n0\n}}\n"
        );
        scratch_src_in(&dir, "src/main.mind", &source);
        let mut cmd = Command::new(require_mindc());
        let out = cmd.current_dir(&dir).arg("run").output();
        out.expect("start mindc")
    };
    for value in ["f", "f(1) + f", "limits.f + f"] {
        let refused = run(value);
        let said = text(&refused);
        assert_eq!(refused.status.code(), Some(1), "{value}: {said}");
        let want = "`f` is a closure, not a value: call it, `f(..)`, or write a function";
        assert!(
            said.contains(want) && said.contains("E2037"),
            "{value}: {said}"
        );
    }
    let ran = run("f(limits.f)");
    assert_eq!(reports(&dir.join("src/main.mind")), []);
    if gate::is_capability_gap(&text(&ran)) {
        return gate::skipped(TARGET, "no MLIR tools");
    }
    assert!(ran.status.success(), "{}", text(&ran));
    assert!(text(&ran).lines().any(|l| l == "35"), "{}", text(&ran));
}
