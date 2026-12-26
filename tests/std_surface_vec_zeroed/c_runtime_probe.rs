// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The runtime-support C probes: forged records, caller NULL checks and the
//! NULL-injection sweep (Unix, no feature needed).

use super::TRAP_INPUTS;
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

#[path = "harness_c.rs"]
mod harness_c;
#[path = "tables.rs"]
mod tables;
use harness_c::HARNESS_C;
use tables::{CHECKS, FORGED, INJECT, NO_MEMORY, NULL_CHECKS, REDUNDANT, ZERO_LEGS};

#[derive(Debug, PartialEq)]
pub(super) enum Ended {
    Code(i32),
    Signal(i32),
    Timeout,
}

/// Run `bin` with a 10 s deadline: a lost clamp hangs, it must not hang the suite.
pub(super) fn run(bin: &Path, args: &[&str]) -> Ended {
    let mut child = Command::new(bin)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn harness");
    let end = Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(st) = child.try_wait().expect("wait") {
            return match st.code() {
                Some(c) => Ended::Code(c),
                None => Ended::Signal(st.signal().unwrap_or(-1)),
            };
        }
        if Instant::now() >= end {
            let _ = child.kill();
            let _ = child.wait();
            return Ended::Timeout;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn runtime_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("runtime-support")
}

/// A private copy of `runtime-support/*.c|h` with `edit` applied to `file`.
fn runtime_copy(dir: &Path, name: &str, file: &str, edit: &dyn Fn(&str) -> String) -> PathBuf {
    let rt = dir.join(name);
    std::fs::create_dir_all(&rt).expect("mkdir");
    for e in std::fs::read_dir(runtime_dir()).expect("read runtime-support") {
        let p = e.expect("entry").path();
        if matches!(p.extension().and_then(|x| x.to_str()), Some("c" | "h")) {
            std::fs::copy(&p, rt.join(p.file_name().unwrap())).expect("copy");
        }
    }
    let path = rt.join(file);
    let text = std::fs::read_to_string(&path).expect("read runtime file");
    std::fs::write(&path, edit(&text)).expect("write mutant");
    rt
}

fn remove(file: &str, text: &str, repl: &str) -> impl Fn(&str) -> String {
    let (file, text, repl) = (file.to_string(), text.to_string(), repl.to_string());
    move |src: &str| {
        assert!(
            src.contains(&text),
            "{file} must contain the check `{text}`"
        );
        src.replacen(&text, &repl, 1)
    }
}

fn build(dir: &Path, rt: &Path, name: &str, inject: bool) -> PathBuf {
    let src = dir.join(format!("{name}.c"));
    std::fs::write(&src, HARNESS_C).expect("write harness");
    let bin = dir.join(name);
    let mut cmd = Command::new(which::which("clang").expect("clang required on unix"));
    cmd.args(["-O2", "-fno-builtin", "-I", rt.to_str().unwrap()]);
    cmd.arg(format!(
        "-DMIND_RT_C=\"{}\"",
        rt.join("mind_intrinsics.c").display()
    ));
    if inject {
        cmd.args([
            "-DNULLINJ",
            "-Wl,--wrap=malloc",
            "-Wl,--wrap=realloc",
            "-Wl,--wrap=calloc",
        ]);
    }
    let out = cmd
        .arg(&src)
        .arg("-o")
        .arg(&bin)
        .output()
        .expect("compile harness");
    assert!(
        out.status.success(),
        "clang failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    bin
}

/// `f(0..n)` on four threads, results in index order.
fn parallel<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let out = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    if i >= n {
                        break;
                    }
                    let v = f(i);
                    out.lock().unwrap().push((i, v));
                }
            });
        }
    });
    let mut v = out.into_inner().unwrap();
    v.sort_by_key(|p| p.0);
    v.into_iter().map(|p| p.1).collect()
}

/// The exit status of a leg: 77 for each leg of FORGED, else 70.
fn trap_of(leg: &str) -> Ended {
    Ended::Code(if FORGED.contains(&leg) { 77 } else { 70 })
}

#[test]
fn c_runtime_vec_zeroed_and_caller_guards_give_their_fixed_trap() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let rt = runtime_copy(tmp.path(), "rt", "mind_intrinsics.c", &|s| s.to_string());
    let bin = build(tmp.path(), &rt, "good", false);
    assert_eq!(run(&bin, &["edges"]), Ended::Code(0), "edges leg");
    for &(n, label) in TRAP_INPUTS {
        let got = run(&bin, &["vec_zeroed", &n.to_string()]);
        assert_eq!(got, Ended::Code(70), "__mind_vec_zeroed({label})");
    }
    for leg in FORGED.iter().chain(NO_MEMORY) {
        assert_eq!(run(&bin, &[leg]), trap_of(leg), "leg {leg}");
    }
}

#[test]
fn removed_forged_record_checks_turn_their_legs_red() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let got = parallel(CHECKS.len(), |i| {
        let (leg, file, text, repl) = CHECKS[i];
        let rt = runtime_copy(
            tmp.path(),
            &format!("m{i}"),
            file,
            &remove(file, text, repl),
        );
        let bin = build(tmp.path(), &rt, &format!("m{i}b"), false);
        (leg, text, run(&bin, leg))
    });
    for (leg, text, ended) in got {
        assert_ne!(
            ended,
            trap_of(leg[0]),
            "without `{text}` the leg {leg:?} must go red"
        );
    }
}

#[test]
fn redundant_guards_stay_fail_closed_without_them() {
    let tmp = tempfile::tempdir().expect("tempdir");
    for (i, &(leg, file, text)) in REDUNDANT.iter().enumerate() {
        let rt = runtime_copy(tmp.path(), &format!("r{i}"), file, &remove(file, text, ""));
        let bin = build(tmp.path(), &rt, &format!("r{i}b"), false);
        assert_eq!(
            run(&bin, &[leg]),
            Ended::Code(70),
            "leg {leg} without `{text}`"
        );
    }
}

/// The first broken expectation of the NULL-injection sweep, or None.
#[cfg(target_os = "linux")]
fn inject_break(bin: &Path) -> Option<String> {
    const MANIFEST: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
    for &(case, calls) in INJECT {
        for k in 0..=calls {
            let want = Ended::Code(if k < calls { 70 } else { 0 });
            let got = run(bin, &[case, &k.to_string(), MANIFEST]);
            if got != want {
                return Some(format!("{case} k={k}: want {want:?}, got {got:?}"));
            }
        }
    }
    // __mind_realloc never reaches realloc for a size <= 0 (a libc may differ).
    match run(bin, &["realloc_contract"]) {
        Ended::Code(0) => None,
        got => Some(format!("realloc_contract: {got:?}")),
    }
}

#[cfg(target_os = "linux")]
#[test]
fn null_injection_gives_fixed_trap_70() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let rt = runtime_copy(tmp.path(), "rt", "mind_intrinsics.c", &|s| s.to_string());
    let bin = build(tmp.path(), &rt, "inject", true);
    assert_eq!(inject_break(&bin), None);
}

/// Two places that `tests/cleared_memory_kat.mind` cannot reach: the block of a
/// generation handle, and the room after a large block when calloc leaves it
/// dirty (a later `__mind_realloc` takes that room as cleared).
#[cfg(target_os = "linux")]
#[test]
fn new_memory_is_zero_by_handle_and_after_a_large_block() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let rt = runtime_copy(tmp.path(), "rt", "mind_intrinsics.c", &|s| s.to_string());
    let bin = build(tmp.path(), &rt, "zero", true);
    for &(leg, file, text, repl) in ZERO_LEGS {
        assert_eq!(run(&bin, &[leg]), Ended::Code(0), "{leg}");
        let rt = runtime_copy(tmp.path(), leg, file, &remove(file, text, repl));
        let mutant = build(tmp.path(), &rt, &format!("{leg}_mutant"), true);
        assert_eq!(run(&mutant, &[leg]), Ended::Code(1), "mutant of {leg}");
    }
}

/// Byte offsets of the `mind_alloc_checked(` calls of `src`: not the
/// definition, not a comment line.
#[cfg(target_os = "linux")]
fn call_sites(src: &str) -> Vec<usize> {
    let mut at = Vec::new();
    let mut line_start = 0;
    for line in src.split_inclusive('\n') {
        if !line.trim_start().starts_with("//") {
            for (off, _) in line.match_indices("mind_alloc_checked(") {
                if !line[off + 19..].starts_with("int64_t") {
                    at.push(line_start + off);
                }
            }
        }
        line_start += line.len();
    }
    at
}

/// Mutant: every caller NULL check removed one by one (the call
/// goes back to the unchecked `__mind_alloc`), plus the checks of NULL_CHECKS.
#[cfg(target_os = "linux")]
#[test]
fn removed_caller_null_checks_turn_null_injection_red() {
    let tmp = tempfile::tempdir().expect("tempdir");
    type Mutant = (String, String, Box<dyn Fn(&str) -> String + Sync>);
    let mut mutants: Vec<Mutant> = Vec::new();
    for e in std::fs::read_dir(runtime_dir()).expect("read runtime-support") {
        let file = e.expect("entry").file_name().into_string().unwrap();
        if !file.starts_with("mind_") || !(file.ends_with(".c") || file.ends_with(".h")) {
            continue;
        }
        let src = std::fs::read_to_string(runtime_dir().join(&file)).expect("read");
        for n in 0..call_sites(&src).len() {
            let edit = move |s: &str| {
                let at = call_sites(s)[n];
                format!("{}__mind_alloc({}", &s[..at], &s[at + 19..])
            };
            mutants.push((file.clone(), format!("call site {n}"), Box::new(edit)));
        }
    }
    let sites = mutants.len();
    // A push onto a string changes the record in place, so it has no record to allocate. The
    // three sites of a map are in MIND (`mind_map.mind`): `tests/map_table_run.rs` ends them.
    assert!(
        sites >= 13,
        "found only {sites} mind_alloc_checked call sites"
    );
    for &(file, text) in NULL_CHECKS {
        mutants.push((
            file.to_string(),
            text.trim().to_string(),
            Box::new(remove(file, text, "")),
        ));
    }
    let live = parallel(mutants.len(), |i| {
        let (file, what, edit) = &mutants[i];
        let rt = runtime_copy(tmp.path(), &format!("n{i}"), file, edit.as_ref());
        let bin = build(tmp.path(), &rt, &format!("n{i}b"), true);
        inject_break(&bin)
            .is_none()
            .then(|| format!("{file}: {what}"))
    });
    let live: Vec<_> = live.into_iter().flatten().collect();
    assert!(
        live.is_empty(),
        "NULL-injection did not go red without: {live:?}"
    );
}
