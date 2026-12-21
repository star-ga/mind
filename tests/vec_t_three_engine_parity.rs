// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `Vec<T>`, `array<T>` and `vec_zeroed(n)`: one table of forms, three engines.
//!
//! `tests/fixtures/vec_t/table.tsv` holds one row per form: `mindc check`, the
//! evaluator (`mindc test`), the MLIR build and the native build. The
//! evaluator and the MLIR build must give the same value or the same trap
//! class; the native build gives the same value or a NAMED refusal (rc 3, no
//! artifact). A refusal row is a `mindc check` diagnostic, and no build of any
//! row may exit 101 (a lowering panic is never the final form of a refusal).
//! `mindc test` runs no type check, so the evaluator column of a refusal row is
//! `X`: any outcome but a panic; `F`: the leg must FAIL (a PASS would be an
//! integer view of the record). `L:225` is the known limit of row 225: `mindc
//! check` passes and `mindc build` stops at the lowering barrier (rc 101, "could
//! not be resolved", no artifact). With `MIND_BENCH_REQUIRE=1` a row whose native
//! name (`R:?`) or check code (`E:?:`) is not pinned is red.
//!
//! Each program has a `fn score() -> i64`. The evaluator leg runs it under
//! `mindc test` with the expected score AND with a wrong one (which must fail);
//! the compiled legs build it with `fn main() -> i64 { return score(); }` and
//! read the exit status. Each MLIR value row is built twice: the two artifacts
//! must have one SHA-256, and two runs one exit status and one stdout.
//!
//! The MLIR legs need the MLIR toolchain; without it they are a coded
//! capability skip ([`common::gate`]), which `MIND_BENCH_REQUIRE=1` turns into
//! a failure. A table that selects no row fails.
//!
//! Gate: `cargo test --release --no-default-features
//!        --features mlir-build,std-surface,cross-module-imports
//!        --test vec_t_three_engine_parity`

#![cfg(feature = "std-surface")]

mod common;

use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const TABLE: &str = "tests/fixtures/vec_t/table.tsv";

#[derive(Clone, Debug)]
struct Row {
    id: String,
    file: String,
    check: String,
    eval: String,
    mlir: String,
    native: String,
}

fn manifest() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn rows() -> Vec<Row> {
    let text = fs::read_to_string(manifest().join(TABLE)).expect("read the form table");
    let rows: Vec<Row> = text
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .map(|l| {
            let c: Vec<&str> = l.split('\t').collect();
            assert_eq!(c.len(), 6, "a table row has 6 columns: {l:?}");
            Row {
                id: c[0].into(),
                file: c[1].into(),
                check: c[2].into(),
                eval: c[3].into(),
                mlir: c[4].into(),
                native: c[5].into(),
            }
        })
        .collect();
    assert!(
        rows.len() >= 40,
        "the form table selects {} rows",
        rows.len()
    );
    rows
}

fn text(out: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

fn first_line(s: &str, needle: &[&str]) -> String {
    s.lines()
        .find(|l| needle.iter().any(|n| l.contains(n)))
        .or_else(|| s.lines().find(|l| !l.trim().is_empty()))
        .unwrap_or("")
        .trim()
        .chars()
        .take(160)
        .collect()
}

/// A fresh copy of the row's program in its own directory, with `tail`
/// appended to `main.mind`; returns the path of `main.mind`.
fn stage(row: &Row, leg: &str, tail: &str) -> PathBuf {
    let dir = common::scratch_dir("vec_t_three_engine_parity").join(format!("{}-{leg}", row.id));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create the leg dir");
    let src = manifest().join("tests/fixtures/vec_t").join(&row.file);
    let body = if src.is_dir() {
        for entry in fs::read_dir(&src).expect("read the row dir") {
            let p = entry.expect("dir entry").path();
            let name = p.file_name().expect("file name").to_owned();
            if name != "main.mind" {
                fs::copy(&p, dir.join(name)).expect("copy a module");
            }
        }
        fs::read_to_string(src.join("main.mind")).expect("read main.mind")
    } else {
        fs::read_to_string(&src).expect("read the row program")
    };
    let main = dir.join("main.mind");
    // The check leg keeps the row's own bytes: `mindc check` refuses a format drift.
    let text = match tail {
        "" => body,
        _ => format!("{body}\n{tail}"),
    };
    fs::write(&main, text).expect("write main.mind");
    main
}

fn mindc(args: &[&str], cwd: &Path) -> Output {
    Command::new(common::require_mindc())
        .args(args)
        .env("MINDC_STD_DIR", manifest().join("std"))
        .env_remove("MINDC_NATIVE_ELF")
        .env_remove("MINDC_SO")
        .current_dir(cwd)
        .output()
        .expect("spawn mindc")
}

fn parity_test(expected: i64) -> String {
    format!(
        "#[test]\nfn parity() {{\n    let got: i64 = score();\n    \
         assert got == {expected}, \"score\";\n}}\n"
    )
}

/// `mindc test` of the row with `assert score() == expected`.
fn eval_run(row: &Row, expected: i64) -> Output {
    let main = stage(row, &format!("eval{expected}"), &parity_test(expected));
    mindc(&["test", main.to_str().unwrap()], main.parent().unwrap())
}

/// The score `mindc test` sees, found by asserting each of 0..=255 (diagnostic only).
fn eval_value(row: &Row) -> Option<i64> {
    let probes: String = (0..256)
        .map(|k| format!("#[test]\nfn v{k}() {{\n    assert score() == {k}, \"v\";\n}}\n"))
        .collect();
    let main = stage(row, "evalscan", &probes);
    let out = text(&mindc(
        &["test", main.to_str().unwrap()],
        main.parent().unwrap(),
    ));
    (0..256).find(|k| out.contains(&format!("::v{k} ... ok")))
}

fn trap_class(want: &str) -> (&'static str, i32) {
    match want {
        "T:bounds" => ("bounds trap", 77),
        "T:alloc" => ("allocation trap", 70),
        other => panic!("unknown trap class {other}"),
    }
}

/// The evaluator leg against its expectation; `Err(observed)` on a mismatch.
fn judge_eval(row: &Row) -> Result<String, String> {
    let want = row.eval.as_str();
    if let Some(v) = want.strip_prefix("V:") {
        let v: i64 = v.parse().expect("V:<n>");
        let out = eval_run(row, v);
        let log = text(&out);
        if out.status.code() != Some(0) || !log.contains("::parity ... ok") {
            let seen = eval_value(row).map_or_else(
                || first_line(&log, &["rror", "FAILED"]),
                |k| format!("V:{k}"),
            );
            return Err(format!("rc={:?} {seen}", out.status.code()));
        }
        let wrong = eval_run(row, v + 1);
        if wrong.status.code() == Some(0) || !text(&wrong).contains("::parity ... FAILED") {
            return Err(format!("a wrong score {} passed", v + 1));
        }
        return Ok(want.into());
    }
    let out = eval_run(row, 0);
    let log = text(&out);
    let rc = out.status.code();
    // `X`: `mindc test` runs no type check, so a check refusal row may run
    // there; it must still never panic.
    if want == "X" && rc != Some(101) && !log.contains("panicked") {
        return Ok(format!("X(rc={rc:?})"));
    }
    if want == "F" && !matches!(rc, Some(0) | Some(101)) && !log.contains("panicked") {
        return Ok(format!("F(rc={rc:?})"));
    }
    if rc == Some(0) || rc == Some(101) || log.contains("panicked") {
        return Err(format!(
            "rc={rc:?} {}",
            first_line(&log, &["rror", "panicked"])
        ));
    }
    if want.starts_with("T:") && !log.contains(trap_class(want).0) {
        return Err(format!("rc={rc:?} {}", first_line(&log, &["trap", "rror"])));
    }
    Ok(want.into())
}

/// `mindc build` of the row on one backend; `(output, artifact path)`.
fn build(row: &Row, native: bool, tag: &str) -> (Output, PathBuf) {
    let leg = format!("{}{tag}", if native { "native" } else { "mlir" });
    let main = stage(row, &leg, "fn main() -> i64 {\n    return score();\n}\n");
    let dir = main.parent().unwrap().to_path_buf();
    let art = dir.join("program");
    let out = if native {
        mindc(
            &[
                "build",
                "main.mind",
                "--backend",
                "native",
                "--emit",
                "binary",
                "--out",
                art.to_str().unwrap(),
            ],
            &dir,
        )
    } else {
        let out_arg = format!("--out={}", art.display());
        mindc(
            &[
                "build",
                "main.mind",
                "--backend",
                "mlir",
                "--emit=binary",
                &out_arg,
            ],
            &dir,
        )
    };
    (out, art)
}

fn sha(path: &Path) -> String {
    let bytes = fs::read(path).expect("read the artifact");
    format!("{:x}", Sha256::digest(bytes))
}

fn refusal_name(log: &str) -> String {
    log.split('(')
        .skip(1)
        .filter_map(|s| s.split(')').next())
        .find(|s| {
            s.contains('.')
                && s.chars()
                    .all(|c| c.is_ascii_lowercase() || c == '.' || c == '_')
        })
        .unwrap_or("-")
        .to_string()
}

/// A compiled leg against its expectation; `Err(observed)` on a mismatch.
fn judge_build(row: &Row, native: bool) -> Result<String, String> {
    let host_refuses = native && !common::native_backend_host();
    let want = if native {
        row.native.as_str()
    } else {
        row.mlir.as_str()
    };
    let (out, art) = build(row, native, "");
    let rc = out.status.code();
    let log = text(&out);
    if want == "L:225" {
        let barrier = rc == Some(101) && log.contains("could not be resolved");
        return match (barrier, art.exists()) {
            (true, false) => Ok(want.into()),
            (_, made) => Err(format!(
                "build rc={rc:?} artifact={made} {}",
                first_line(&log, &["panicked", "error"])
            )),
        };
    }
    if rc == Some(101) || log.contains("panicked") {
        return Err(format!("build rc=101 {}", first_line(&log, &["panicked"])));
    }
    if host_refuses {
        return match (rc, log.contains("(backend.native_host)")) {
            (Some(3), true) if !art.exists() => Ok("R:backend.native_host".into()),
            _ => Err(format!("build rc={rc:?} {}", first_line(&log, &["error"]))),
        };
    }
    if rc != Some(0) {
        let seen = if rc == Some(3) {
            format!("R:{}", refusal_name(&log))
        } else {
            format!("build rc={rc:?} {}", first_line(&log, &["error"]))
        };
        if art.exists() {
            return Err(format!("{seen} but an artifact was written"));
        }
        return match want {
            "E" => Ok("E".into()),
            "R:?" if rc == Some(3) => Ok(seen),
            w if w.starts_with("R:") && seen == w => Ok(seen),
            _ => Err(seen),
        };
    }
    let ran = Command::new(&art).output().expect("run the artifact");
    let code = ran.status.code().unwrap_or(-1);
    let seen = match code {
        77 => "T:bounds".to_string(),
        70 => "T:alloc".to_string(),
        c => format!("V:{c}"),
    };
    let matches = match want.strip_prefix("V:") {
        Some(v) => v.parse::<i32>().ok() == Some(code),
        None => want == seen && want.starts_with("T:") && code == trap_class(want).1,
    };
    if !matches {
        return Err(seen);
    }
    if !native && want.starts_with("V:") {
        determinism(row, &art, &ran)?;
    }
    Ok(seen)
}

/// Rule 7: a second build has the same SHA-256, a second run the same result.
fn determinism(row: &Row, first: &Path, ran: &Output) -> Result<(), String> {
    let (out, again) = build(row, false, "-again");
    if out.status.code() != Some(0) {
        return Err(format!("second build rc={:?}", out.status.code()));
    }
    if sha(first) != sha(&again) {
        return Err("two builds differ in SHA-256".into());
    }
    let rerun = Command::new(&again)
        .output()
        .expect("run the second artifact");
    if rerun.status.code() != ran.status.code() || rerun.stdout != ran.stdout {
        return Err("two runs differ".into());
    }
    Ok(())
}

/// The `mindc check` leg against its expectation.
fn judge_check(row: &Row) -> Result<String, String> {
    let main = stage(row, "check", "");
    let out = mindc(&["check", "main.mind"], main.parent().unwrap());
    let rc = out.status.code();
    let log = text(&out);
    if rc == Some(101) || log.contains("panicked") {
        return Err(format!("check rc=101 {}", first_line(&log, &["panicked"])));
    }
    if row.check == "ok" {
        return if rc == Some(0) {
            Ok("ok".into())
        } else {
            Err(format!("rc={rc:?} {}", first_line(&log, &["error"])))
        };
    }
    let spec = row
        .check
        .strip_prefix("E:")
        .expect("check is ok or E:<code>:<hint>");
    let (code, hint) = spec.split_once(':').expect("E:<code>:<hint>");
    let has_code = code == "?" || log.contains(code);
    if rc != Some(0) && has_code && log.contains(hint) {
        Ok(row.check.clone())
    } else {
        Err(format!("rc={rc:?} {}", first_line(&log, &["error"])))
    }
}

/// One row on every leg; the report line and whether it matched.
fn run_row(row: &Row, mlir_live: bool) -> (String, bool) {
    let check = judge_check(row);
    let eval = judge_eval(row);
    let mlir = if mlir_live {
        judge_build(row, false)
    } else {
        Ok("skip".into())
    };
    let native = judge_build(row, true);
    let unpinned = row.native == "R:?" || row.check.starts_with("E:?:");
    let pinned = !(unpinned && common::gate::enforce_real_backend());
    let ok = pinned && check.is_ok() && eval.is_ok() && mlir.is_ok() && native.is_ok();
    let show = |r: &Result<String, String>| match r {
        Ok(s) => s.clone(),
        Err(s) => format!("MISMATCH[{s}]"),
    };
    let line = format!(
        "ROW {} check={} eval={} mlir={} native={}{}",
        row.id,
        show(&check),
        show(&eval),
        show(&mlir),
        show(&native),
        if pinned { "" } else { " UNPINNED" }
    );
    (line, ok)
}

/// `VEC_T_ROWS=F1,M1` runs only the named rows (a mutation run reads the rows
/// that its mutant must turn red); each named row must exist.
fn selected(rows: Vec<Row>) -> Vec<Row> {
    let Ok(only) = std::env::var("VEC_T_ROWS") else {
        return rows;
    };
    let ids: Vec<&str> = only.split(',').collect();
    let picked: Vec<Row> = rows
        .into_iter()
        .filter(|r| ids.contains(&r.id.as_str()))
        .collect();
    assert_eq!(
        picked.len(),
        ids.len(),
        "VEC_T_ROWS names an unknown row: {only}"
    );
    eprintln!("VEC_T_ROWS: {} of the rows run", picked.len());
    picked
}

#[test]
fn every_form_agrees_across_the_engines() {
    let rows = rows();
    let control = rows
        .iter()
        .find(|r| r.id == "C0")
        .expect("the native control row");
    let (probe, _) = build(control, false, "-probe");
    let mlir_live = common::gate::compiled("vec_t_three_engine_parity", &probe);
    let rows = selected(rows);
    let mut results: Vec<(String, bool)> = Vec::new();
    std::thread::scope(|s| {
        let handles: Vec<_> = rows
            .chunks(rows.len().div_ceil(6))
            .map(|chunk| {
                s.spawn(move || {
                    chunk
                        .iter()
                        .map(|r| run_row(r, mlir_live))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for h in handles {
            results.extend(h.join().expect("a row worker panicked"));
        }
    });
    let red: Vec<&str> = results
        .iter()
        .filter(|(_, ok)| !ok)
        .map(|(l, _)| l.split_whitespace().nth(1).unwrap_or("?"))
        .collect();
    let report: String = results.iter().map(|(l, _)| format!("{l}\n")).collect();
    eprintln!("{report}");
    assert_eq!(results.len(), rows.len(), "every row ran");
    assert!(
        red.is_empty(),
        "{} of {} rows are red: {red:?}\n{report}",
        red.len(),
        rows.len()
    );
}

/// One authority decides "dynamic array type": `src/eval/slice_abi.rs`
/// (`dyn_array_element`, `is_dyn_array_name`). No other source tests the type
/// head `"array"` by text, except the parser's `array<T>.new()` arm.
#[test]
fn only_the_alias_authority_tests_the_array_type_name() {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        for entry in fs::read_dir(dir).expect("read src dir") {
            let p = entry.expect("dir entry").path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().is_some_and(|e| e == "rs") {
                out.push(p);
            }
        }
    }
    let mut files = Vec::new();
    walk(&manifest().join("src"), &mut files);
    let allowed = ["src/eval/slice_abi.rs", "src/parser/mod.rs"];
    let mut found = Vec::new();
    let mut authority = 0;
    for f in &files {
        let rel = f
            .strip_prefix(manifest())
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        let text = fs::read_to_string(f).expect("read a source");
        for (n, line) in text.lines().enumerate() {
            let tests_name = ["== \"array\"", "\"array\" |", "| \"array\""]
                .iter()
                .any(|p| line.contains(p));
            if !tests_name {
                continue;
            }
            if allowed.contains(&rel.as_str()) {
                authority += 1;
            } else {
                found.push(format!("{rel}:{}: {}", n + 1, line.trim()));
            }
        }
    }
    assert!(files.len() > 100, "the scan read {} files", files.len());
    assert!(
        authority >= 2,
        "the authority and the parser arm hold the name"
    );
    assert!(
        found.is_empty(),
        "test the type through slice_abi:\n{}",
        found.join("\n")
    );
}

const RE_PIN: &str = "std/vec.mind or the shim changed: this is the std seed re-pin event \
    (row STD-VEC-TEXT). Move the m01 reference bodies into std/vec.mind and change this test \
    to: std text == m01 text.";

/// The text from `start` to the first `}` at the start of a line.
fn body<'a>(text: &'a str, start: &str) -> &'a str {
    let at = text
        .find(start)
        .unwrap_or_else(|| panic!("no `{start}`: {RE_PIN}"));
    let rest = &text[at..];
    &rest[..rest.find("\n}").map_or(rest.len(), |end| end + 2)]
}

/// Row STD-VEC-TEXT: until the std seed re-pin, `std/vec.mind` keeps the raw
/// `vec_zeroed` text, the runtime support holds the record forms, and the m01
/// fixture is the reference MIND text that the C bodies mirror.
#[test]
fn the_std_vec_text_and_the_shim_stay_split_until_the_re_pin() {
    let read = |rel: &str| fs::read_to_string(manifest().join(rel)).expect(rel);
    let std_vec = read("std/vec.mind");
    let raw = body(&std_vec, "pub fn vec_zeroed(n: i64) -> i64 {");
    let raw_body = raw.lines().nth(1).map(str::trim);
    assert_eq!(raw_body, Some("__mind_vec_zeroed(n)"), "{RE_PIN}");
    assert!(!std_vec.contains("fn vec_clone"), "{RE_PIN}");
    let seed_rows = read("examples/mindc_mind/testdata/stdlib_manifest.txt");
    assert!(
        seed_rows.lines().any(|l| l == "vec\tseed\tbundled"),
        "{RE_PIN}"
    );
    let shim = read("runtime-support/mind_intrinsics.c");
    let fixture = read("tests/fixtures/vec_t/m01_std_reference.mind");
    let mirrors = [
        (
            &shim,
            "MIND_EXPORT_WEAK int64_t vec_zeroed(",
            "mind_alloc_checked(24)",
        ),
        (
            &shim,
            "MIND_EXPORT_WEAK int64_t vec_clone(",
            "mind_alloc_checked(24)",
        ),
        (&fixture, "fn ref_zeroed(", "__mind_alloc(24)"),
        (&fixture, "fn ref_clone(", "__mind_alloc(24)"),
    ];
    for (text, start, record) in mirrors {
        let b = body(text, start);
        for field in ["(rec, ", "(rec + 8, ", "(rec + 16, ", record] {
            assert!(b.contains(field), "`{start}` names no `{field}`: {RE_PIN}");
        }
    }
}
