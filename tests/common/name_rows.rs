// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Rows of a table of programs: each one prints one text on both back ends, or `mindc check` and
//! both builds refuse it by name.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::Duration;

use super::run_limit::output_within;
use super::{gate, require_mindc, scratch_dir};

/// The other files of a program: the path without `.mind`, and the text.
pub type Files<'a> = &'a [(&'a str, &'a str)];

/// The time that an image has.
const LIMIT: Duration = Duration::from_secs(20);

const MANIFEST: &str =
    "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n";

fn text(out: &Output) -> String {
    let (said, errors) = (&out.stdout, &out.stderr);
    format!(
        "{}{}",
        String::from_utf8_lossy(said),
        String::from_utf8_lossy(errors)
    )
}

fn write(row: &str, main: &str, files: Files) -> PathBuf {
    let dir = scratch_dir("name_rows").join(row);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
    let put = |name: &str, text: &str| {
        let path = dir.join(name);
        std::fs::create_dir_all(path.parent().expect("a folder")).expect("module folder");
        std::fs::write(path, text).expect("write the program");
    };
    put("Mind.toml", MANIFEST);
    put("main.mind", main);
    for (name, text) in files {
        put(&format!("{name}.mind"), text);
    }
    dir
}

fn mindc(dir: &Path, args: &[&str]) -> Output {
    let mut command = Command::new(require_mindc());
    let command = command.args(args).current_dir(dir);
    command.output().expect("spawn mindc")
}

fn build(dir: &Path, backend: &str) -> (Output, PathBuf) {
    let exe = dir.join(format!("{backend}.bin"));
    let out = format!("--out={}", exe.display());
    let args = ["build", "--backend", backend, "--no-cache", &out];
    (mindc(dir, &args), exe)
}

/// What the image writes before it ends with `status`, its lines joined by one blank.
fn printed(row: &str, exe: &Path, status: i32) -> String {
    let ran = output_within(&mut Command::new(exe), LIMIT);
    let ran = ran.unwrap_or_else(|cut| panic!("{row}: no end in {LIMIT:?}\n{}", text(&cut)));
    assert_eq!(
        ran.status.code(),
        Some(status),
        "{row}: exit status\n{}",
        text(&ran)
    );
    let said = String::from_utf8(ran.stdout).expect("text output");
    said.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// [`ends`] with the status 0.
pub fn gives(row: &str, main: &str, files: Files, want: &str) {
    ends(row, main, files, 0, want);
}

/// `mindc check` accepts the program, the MLIR image prints `want` and ends with `status`, and the
/// native build gives the same or refuses the program by name.
pub fn ends(row: &str, main: &str, files: Files, status: i32, want: &str) {
    let dir = write(row, main, files);
    let check = mindc(&dir, &["check", "--no-fmt"]);
    assert!(check.status.success(), "{row}: check\n{}", text(&check));
    let (out, exe) = build(&dir, "mlir");
    if gate::compiled(&format!("name_rows::{row}"), &out) {
        assert_eq!(printed(row, &exe, status), want, "{row}: the MLIR image");
    }
    let (out, exe) = build(&dir, "native");
    let said = text(&out);
    match exe.exists() {
        true => assert_eq!(printed(row, &exe, status), want, "{row}: the native image"),
        false => assert!(
            said.contains("error[backend-native]"),
            "{row}: native\n{said}"
        ),
    }
}

/// [`gives`], and the native build makes an image.
pub fn both(row: &str, main: &str, files: Files, want: &str) {
    gives(row, main, files, want);
    let exe = scratch_dir("name_rows").join(row).join("native.bin");
    assert!(exe.exists(), "{row}: the native build refuses the program");
}

/// [`gives`], and the native build refuses the program with `key`: `prints 5 | lane.type.int_width`.
pub fn lacks(row: &str, main: &str, files: Files, want: &str, key: &str) {
    gives(row, main, files, want);
    let (out, exe) = build(&scratch_dir("name_rows").join(row), "native");
    let named = !exe.exists() && text(&out).contains(key);
    assert!(named, "{row}: native: {key}\n{}", text(&out));
}

/// `mindc check` and both builds refuse the program, with no image. The check and the MLIR build
/// give `code` and `said`.
pub fn refused(row: &str, main: &str, files: Files, code: &str, said: &str) {
    let dir = write(row, main, files);
    let check = mindc(&dir, &["check", "--no-fmt"]);
    let log = text(&check);
    assert_eq!(check.status.code(), Some(1), "{row}: check\n{log}");
    for part in [code, said] {
        assert!(log.contains(part), "{row}: check: {part:?}\n{log}");
    }
    for backend in ["mlir", "native"] {
        let (out, exe) = build(&dir, backend);
        let log = text(&out);
        assert!(!out.status.success(), "{row}: {backend}\n{log}");
        assert!(!log.contains("panicked"), "{row}: {backend}\n{log}");
        assert!(!exe.exists(), "{row}: {backend}: an image\n{log}");
        for part in [code, said] {
            let has = backend == "native" || log.contains(part);
            assert!(has, "{row}: {backend}: {part:?}\n{log}");
        }
    }
}

/// `mindc check` accepts the program, and both builds refuse it by name, with no image.
pub fn stops(row: &str, main: &str, files: Files, code: &str, said: &str) {
    let dir = write(row, main, files);
    let check = mindc(&dir, &["check", "--no-fmt"]);
    assert!(check.status.success(), "{row}: check\n{}", text(&check));
    for backend in ["mlir", "native"] {
        let (out, exe) = build(&dir, backend);
        let log = text(&out);
        let native = backend == "native" && log.contains("error[backend-native]");
        let named = native || [code, said].iter().all(|part| log.contains(part));
        assert!(named && !exe.exists(), "{row}: {backend}\n{log}");
        assert!(!out.status.success(), "{row}: {backend}\n{log}");
    }
}

/// `mindc check` accepts the program with the warning `code` that has `said`; with an empty `code`
/// it names no item without `pub` and no hidden call.
pub fn warned(row: &str, main: &str, files: Files, code: &str, said: &str) {
    let dir = write(row, main, files);
    let check = mindc(&dir, &["check", "--no-fmt"]);
    let log = text(&check);
    assert!(check.status.success(), "{row}: check\n{log}");
    if code.is_empty() {
        // With its brackets: the folder of the program can have a name with the word.
        let named = ["::private_item]", "::hidden_call]"].iter();
        assert!(
            !named.clone().any(|w| log.contains(w)),
            "{row}: a warning\n{log}"
        );
        return;
    }
    let at = log
        .lines()
        .any(|l| [code, said].iter().all(|part| l.contains(part)));
    assert!(at, "{row}: check: {code} {said:?}\n{log}");
}

/// [`warned`], and the check has no other message.
pub fn once(row: &str, main: &str, files: Files, code: &str, said: &str) {
    warned(row, main, files, code, said);
    let check = mindc(&write(row, main, files), &["check", "--no-fmt"]);
    let log = text(&check);
    let count = log.lines().filter(|l| l.contains("[type_check::")).count();
    assert_eq!(count, 1, "{row}: one message\n{log}");
}

/// `mindc check` accepts the program without the warning `code`.
pub fn silent(row: &str, main: &str, files: Files, code: &str) {
    let check = mindc(&write(row, main, files), &["check", "--no-fmt"]);
    let log = text(&check);
    assert!(check.status.success(), "{row}: check\n{log}");
    assert!(!log.contains(code), "{row}: {code}\n{log}");
}

/// What `mindc check` and both builds say of a program, each behind its name.
pub fn said(row: &str, main: &str, files: Files) -> [(&'static str, String); 3] {
    let dir = write(row, main, files);
    let check = mindc(&dir, &["check", "--no-fmt"]);
    let build = |backend| text(&build(&dir, backend).0);
    [
        ("check", text(&check)),
        ("mlir", build("mlir")),
        ("native", build("native")),
    ]
}

/// Each program of a table, as [`gives`], [`both`], [`ends`], [`refused`], [`warned`] and [`stops`]
/// judge it. A section `=== name | prints 1 2`, `=== name | ends STATUS | 1 2`, or `=== name | refused
/// CODE | text` with `warned` or `stops` in the place of `refused`, holds one program; `both` in the
/// place of `prints` is [`both`], `once` in the place of `warned` is [`once`], and `=== name | silent
/// CODE` is [`silent`]. A line `--- lib` in it starts the file `lib.mind`.
pub fn table(rule: &str, text: &str) {
    let sections: Vec<&str> = text.split("\n=== ").skip(1).collect();
    assert!(sections.len() > 5, "{rule} has {} programs", sections.len());
    let judge = |section: &str| {
        let (head, program) = section.split_once('\n').expect("a head and a program");
        let mut texts = program.split("\n--- ");
        let main = texts.next().unwrap_or_default();
        let files: Vec<_> = texts.filter_map(|text| text.split_once('\n')).collect();
        let mut parts = head.split(" | ");
        let row = format!("{rule}_{}", parts.next().unwrap_or_default());
        let want = parts.next().unwrap_or_default();
        match (want.split_once(' '), parts.next()) {
            (Some(("prints", numbers)), None) => gives(&row, main, &files, numbers),
            (Some(("prints", numbers)), Some(key)) => lacks(&row, main, &files, numbers, key),
            (Some(("both", numbers)), None) => both(&row, main, &files, numbers),
            (Some(("ends", status)), numbers) => {
                let status = status.parse().expect("an exit status");
                ends(&row, main, &files, status, numbers.unwrap_or_default());
            }
            (Some(("refused", code)), Some(said)) => refused(&row, main, &files, code, said),
            (Some(("warned", code)), Some(said)) => warned(&row, main, &files, code, said),
            (Some(("stops", code)), Some(said)) => stops(&row, main, &files, code, said),
            (Some(("once", code)), Some(said)) => once(&row, main, &files, code, said),
            (Some(("silent", code)), None) => silent(&row, main, &files, code),
            _ => panic!("{row}: no answer in {head:?}"),
        }
    };
    let judge = &judge;
    let faults: Vec<String> = std::thread::scope(|scope| {
        let runs = sections.chunks(sections.len().div_ceil(4)).map(|part| {
            scope.spawn(move || {
                let run = |section: &&str| {
                    let judged = std::panic::catch_unwind(|| judge(section));
                    let fault = judged.err()?;
                    Some(fault.downcast_ref::<String>().cloned().unwrap_or_default())
                };
                part.iter().filter_map(run).collect::<Vec<_>>()
            })
        });
        let runs: Vec<_> = runs.collect();
        runs.into_iter()
            .flat_map(|run| run.join().expect("rows"))
            .collect()
    });
    assert!(
        faults.is_empty(),
        "{} of {} programs of {rule}:\n{}",
        faults.len(),
        sections.len(),
        faults.join("\n")
    );
}

/// `mindc test` prints `want` where the `main` of the program is a test.
pub fn test_prints(row: &str, main: &str, want: &str) {
    let main = main.replace("fn main() -> i64 {", "#[test]\nfn t() -> i64 {");
    let dir = write(row, &main.replace("return 0; }", "return 1; }"), &[]);
    let out = mindc(&dir, &["test", "main.mind"]);
    let log = text(&out);
    assert!(out.status.success(), "{row}: mindc test\n{log}");
    let numbers = log.lines().filter(|line| line.parse::<i64>().is_ok());
    let numbers: Vec<_> = numbers.collect();
    assert_eq!(numbers.join(" "), want, "{row}: mindc test\n{log}");
}

/// `mindc test` runs each test function of the program, and none fails.
pub fn tested(row: &str, main: &str, files: Files, count: usize) {
    let out = mindc(&write(row, main, files), &["test", "main.mind"]);
    let log = text(&out);
    assert!(out.status.success(), "{row}: mindc test\n{log}");
    let all = format!("{count} passed; 0 failed");
    assert!(log.contains(&all), "{row}: {all}\n{log}");
}

/// `mindc test` refuses the program with `code`, and no test runs.
pub fn test_refused(row: &str, main: &str, files: Files, code: &str) {
    let out = mindc(&write(row, main, files), &["test", "main.mind"]);
    let log = text(&out);
    assert!(!out.status.success() && log.contains(code), "{row}\n{log}");
    assert!(!log.contains("1 passed"), "{row}\n{log}");
}
