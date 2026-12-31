// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! One project with a `fn score() -> i64`, run by `mindc test` and by the MLIR executable.
#![allow(dead_code)]

use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::OnceLock;

use super::{gate, require_mindc, scratch_dir};

/// The programs of one test: `main.mind` without its `main`, then `(module, source)`.
pub type Modules<'a> = &'a [(&'a str, &'a str)];

fn text(out: &Output) -> String {
    let (stdout, stderr) = (&out.stdout, &out.stderr);
    format!(
        "{}{}",
        String::from_utf8_lossy(stdout),
        String::from_utf8_lossy(stderr)
    )
}

/// The folder of the program. The tests of a binary run beside each other, so two programs of one
/// `stem` in two tests have two folders.
pub fn folder(stem: &str, expected: i64) -> PathBuf {
    let test = std::thread::current();
    let test = test.name().unwrap_or("").replace("::", "-");
    scratch_dir("project_parity")
        .join(test)
        .join(format!("{stem}-{expected}"))
}

fn write(stem: &str, main: &str, modules: Modules, expected: i64) -> PathBuf {
    let dir = folder(stem, expected);
    std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
    let put = |name: &str, text: &str| {
        let path = dir.join(name);
        std::fs::create_dir_all(path.parent().expect("a folder")).expect("module folder");
        std::fs::write(path, text).expect("write project")
    };
    put(
        "Mind.toml",
        "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n",
    );
    put(
        "main.mind",
        &format!(
            "{main}\nfn main() -> i64 {{\n    return score();\n}}\n#[test]\nfn parity() {{\n    \
             let got: i64 = score();\n    assert got == {expected}, \"score\";\n}}\n"
        ),
    );
    for (module, source) in modules {
        put(&format!("{module}.mind"), source);
    }
    dir
}

/// 40 names that nothing reads: they move the numbers of all values behind them.
pub fn unused_names() -> String {
    (0..40).map(|n| format!(" let k{n}: i64 = {n}\n")).collect()
}

/// `mindc test` of the project: does `score() == expected` hold there?
pub fn eval_passes(stem: &str, main: &str, modules: Modules, expected: i64) -> (bool, String) {
    let dir = write(stem, main, modules, expected);
    let out = Command::new(require_mindc())
        .args(["test", "main.mind"])
        .current_dir(&dir)
        .output()
        .expect("spawn mindc test");
    (out.status.success(), text(&out))
}

/// `mindc check` of the project: the exit status and the output.
pub fn check(stem: &str, main: &str, modules: Modules) -> (i32, String) {
    check_in(&write(stem, main, modules, 0))
}

/// [`check`] of the project with `[build] backend = "mlir"`.
pub fn check_for_mlir(stem: &str, main: &str, modules: Modules) -> (i32, String) {
    let dir = write(stem, main, modules, 0);
    let manifest = std::fs::read_to_string(dir.join("Mind.toml")).expect("the manifest");
    let manifest = format!("{manifest}backend = \"mlir\"\n");
    std::fs::write(dir.join("Mind.toml"), manifest).expect("write the manifest");
    check_in(&dir)
}

fn check_in(dir: &std::path::Path) -> (i32, String) {
    let out = Command::new(require_mindc())
        .args(["check", "--no-fmt"])
        .current_dir(dir)
        .output()
        .expect("spawn mindc check");
    (out.status.code().unwrap_or(-1), text(&out))
}

fn build(stem: &str, main: &str, modules: Modules, expected: i64) -> (Output, PathBuf) {
    build_with("mlir", write(stem, main, modules, expected))
}

fn build_with(backend: &str, dir: PathBuf) -> (Output, PathBuf) {
    let exe = dir.join("p.bin");
    let _ = std::fs::remove_file(&exe);
    let out = Command::new(require_mindc())
        .args(["build", "--backend", backend, "--emit=binary", "--no-cache"])
        .arg(format!("--out={}", exe.display()))
        .current_dir(&dir)
        .output()
        .expect("spawn mindc build");
    (out, exe)
}

/// `score()` is `expected` on both engines; a wrong score fails under `mindc test`.
pub fn assert_both(stem: &str, main: &str, modules: Modules, expected: i64) {
    let (ok, log) = eval_passes(stem, main, modules, expected);
    assert!(ok, "{stem}: mindc test must give {expected}:\n{log}");
    let (ok, log) = eval_passes(stem, main, modules, expected + 1);
    assert!(!ok, "{stem}: a wrong score must fail:\n{log}");
    assert_build(stem, main, modules, expected);
}

/// The executable exits with `expected`.
pub fn assert_build(stem: &str, main: &str, modules: Modules, expected: i64) {
    assert!(
        (0..=255).contains(&expected),
        "{stem}: an exit status holds 0 to 255, not {expected}; compare the score in the program"
    );
    let (out, exe) = build(stem, main, modules, expected);
    if !gate::compiled(&format!("project_parity::{stem}"), &out) {
        return;
    }
    let ran = Command::new(&exe).output().expect("run the executable");
    let code = i32::try_from(expected).expect("an exit status");
    assert_eq!(
        ran.status.code(),
        Some(code),
        "{stem}: exit status\n{}",
        text(&ran)
    );
}

/// The build refuses the program with every text of `needles`: status 1, no panic, no image.
pub fn assert_refused(stem: &str, main: &str, modules: Modules, needles: &[&str]) {
    let (out, exe) = build(stem, main, modules, 0);
    let log = text(&out);
    assert_eq!(out.status.code(), Some(1), "{stem}: a typed refusal\n{log}");
    assert!(!log.contains("panicked"), "{stem}: no panic\n{log}");
    assert!(!exe.exists(), "{stem}: a refusal writes no image");
    for needle in needles {
        assert!(log.contains(needle), "{stem}: {needle:?} is absent\n{log}");
    }
}

/// Both engines stop the program with `line`, and the executable has the exit status 77.
pub fn assert_stopped(stem: &str, main: &str, modules: Modules, line: &str) {
    let (ok, log) = eval_passes(stem, main, modules, 0);
    assert!(!ok, "{stem}: mindc test must stop\n{log}");
    assert!(log.contains(line), "{stem}: mindc test: {line:?}\n{log}");
    let (out, exe) = build(stem, main, modules, 0);
    if !gate::compiled(&format!("project_parity::{stem}"), &out) {
        return;
    }
    let ran = Command::new(&exe).output().expect("run the executable");
    let log = text(&ran);
    assert_eq!(ran.status.code(), Some(77), "{stem}: exit status\n{log}");
    assert!(log.contains(line), "{stem}: {line:?} is absent\n{log}");
}

/// The native back end refuses the program and names `key`: no image, no panic.
pub fn assert_native_refused(stem: &str, main: &str, key: &str) {
    let dir = write(stem, main, &[], 0);
    // The lane reads one program: a test function is not part of it.
    let source = format!("{main}\nfn main() -> i64 {{\n    return score();\n}}\n");
    std::fs::write(dir.join("main.mind"), source).expect("write project");
    let (out, exe) = build_with("native", dir);
    let log = text(&out);
    assert!(!out.status.success(), "{stem}: a refusal\n{log}");
    assert!(!log.contains("panicked"), "{stem}: no panic\n{log}");
    assert!(!exe.exists(), "{stem}: a refusal writes no image");
    assert!(log.contains(key), "{stem}: {key:?} is absent\n{log}");
}

/// `score()` is 1 on both engines. The control of the harness is `assert_both`: this short form
/// runs `mindc test` once.
pub fn assert_both_true(stem: &str, main: &str, modules: Modules) {
    let (ok, log) = eval_passes(stem, main, modules, 1);
    assert!(ok, "{stem}: mindc test must give 1:\n{main}\n{log}");
    assert_build(stem, main, modules, 1);
}

/// The native back end gives a program whose `score()` is 1, or refuses it and says why.
pub fn assert_native_equal_or_refused(stem: &str, main: &str, modules: Modules) {
    let dir = write(stem, main, modules, 1);
    let source = format!("{main}\nfn main() -> i64 {{\n    return score();\n}}\n");
    std::fs::write(dir.join("main.mind"), source).expect("write project");
    let (out, exe) = build_with("native", dir);
    let log = text(&out);
    if out.status.success() {
        let ran = Command::new(&exe).output().expect("run the executable");
        assert_eq!(ran.status.code(), Some(1), "{stem}: native value\n{main}");
    } else {
        assert!(!log.contains("panicked"), "{stem}: no panic\n{log}");
        assert!(
            log.contains("error[backend-native]"),
            "{stem}: a reason\n{log}"
        );
        assert!(!exe.exists(), "{stem}: a refusal writes no image");
    }
}

/// `mindc check` and the MLIR build refuse the program with `code`, `mindc test` and the native
/// build refuse it too: no panic, no image.
pub fn assert_wrong_program(stem: &str, main: &str, modules: Modules, code: &str) {
    assert_no_build(stem, main, modules, code);
    let (ok, log) = eval_passes(stem, main, modules, 0);
    assert!(!ok, "{stem}: mindc test must refuse\n{log}");
}

/// A line reads a moved field of a record: `mindc check` and both builds refuse the program.
/// `mindc test` reads a field by its name: it warns and gives `value`.
pub fn assert_wrong_layout(stem: &str, main: &str, modules: Modules, value: i64) {
    assert_no_build(stem, main, modules, "E2001");
    let (ok, log) = eval_passes(stem, main, modules, value);
    assert!(ok, "{stem}: mindc test must give {value}\n{log}");
    assert!(log.contains("refused from 0.11 on"), "{stem}:\n{log}");
}

fn assert_no_build(stem: &str, main: &str, modules: Modules, code: &str) {
    let dir = write(stem, main, modules, 0);
    let check = Command::new(require_mindc())
        .args(["check", "main.mind"])
        .current_dir(&dir)
        .output()
        .expect("spawn mindc check");
    let log = text(&check);
    assert!(log.contains(code), "{stem}: check must give {code}\n{log}");
    assert_no_image(stem, main, modules);
}

/// A line reads an element of which release 0.10.8 did not know the record, beside a record of
/// another layout: `mindc check` warns, and each build refuses the read. `mindc test` reads a field
/// by its name and gives `value`; `None` where it does not run the program.
pub fn assert_unread_element(stem: &str, main: &str, modules: Modules, value: Option<i64>) {
    assert_unread(stem, main, modules, value, true);
}

/// The same read with the record of its place: no warning, and each build refuses it too, because
/// release 0.10.8 did not know the record of that element.
pub fn assert_unread_own(stem: &str, main: &str, modules: Modules, value: Option<i64>) {
    assert_unread(stem, main, modules, value, false);
}

fn assert_unread(stem: &str, main: &str, modules: Modules, value: Option<i64>, warned: bool) {
    let later = "refused from 0.11 on";
    let (status, log) = check(&format!("{stem}_check"), main, modules);
    assert_eq!(status, 0, "{stem}: {log}");
    assert_eq!(log.contains(later), warned, "{stem}: {log}");
    assert_refused(stem, main, modules, &["E6009"]);
    assert_no_image(stem, main, modules);
    if let Some(value) = value {
        let (ok, log) = eval_passes(stem, main, modules, value);
        assert!(ok, "{stem}: mindc test must give {value}\n{log}");
        assert_eq!(log.contains(later), warned, "{stem}:\n{log}");
    }
}

fn assert_no_image(stem: &str, main: &str, modules: Modules) {
    for backend in ["mlir", "native"] {
        let (out, exe) = build_with(backend, write(stem, main, modules, 0));
        let log = text(&out);
        assert!(
            !out.status.success(),
            "{stem}: {backend} must refuse\n{log}"
        );
        assert!(
            !log.contains("panicked"),
            "{stem}: {backend}: no panic\n{log}"
        );
        assert!(
            !exe.exists(),
            "{stem}: {backend}: a refusal writes no image"
        );
    }
}

/// What an engine does with a program whose `score()` is 1 when its value is right.
pub enum Outcome {
    /// `score()`, or the exit status of the executable.
    Score(i32),
    /// An error with a name, and no image.
    Refused(String),
    Crash(String),
}

fn refusal(out: &Output, named: &str) -> Outcome {
    let log = text(out);
    let clean = out.status.code() == Some(1) && !log.contains("panicked");
    if clean && log.contains(named) {
        Outcome::Refused(log)
    } else {
        Outcome::Crash(log)
    }
}

/// Has this host the MLIR tools? A build that fails for another reason panics here.
/// Asked once: the tests of a binary run beside each other, and each build writes the same folder.
pub fn can_build() -> bool {
    static ANSWER: OnceLock<bool> = OnceLock::new();
    *ANSWER.get_or_init(|| {
        let (out, _) = build("can_build", "fn score() -> i64 { return 1; }", &[], 1);
        gate::compiled("project_parity::can_build", &out)
    })
}

/// The MLIR executable of the program.
pub fn build_outcome(stem: &str, main: &str, modules: Modules) -> Outcome {
    let (out, exe) = build(stem, main, modules, 1);
    if !out.status.success() {
        return refusal(&out, "error[");
    }
    let ran = Command::new(&exe).output().expect("run the executable");
    let status = ran.status.code();
    status.map_or_else(|| Outcome::Crash(text(&ran)), Outcome::Score)
}

/// `mindc test` of the program.
pub fn eval_outcome(stem: &str, main: &str, modules: Modules) -> Outcome {
    let run = |expected: i64| {
        let dir = write(stem, main, modules, expected);
        let test = Command::new(require_mindc())
            .args(["test", "main.mind"])
            .current_dir(&dir)
            .output();
        test.expect("spawn mindc test")
    };
    if run(1).status.success() {
        return Outcome::Score(1);
    }
    let zero = run(0);
    if zero.status.success() {
        return Outcome::Score(0);
    }
    refusal(&zero, "")
}

/// What the MLIR executable of the program writes, or `None` where the host has no MLIR tools.
pub fn printed_text(stem: &str, main: &str) -> Option<String> {
    printed_with(stem, main, &[])
}

/// [`printed_text`] of a program with more modules.
pub fn printed_with(stem: &str, main: &str, modules: Modules) -> Option<String> {
    let (out, exe) = build(stem, main, modules, 1);
    if !gate::compiled(&format!("project_parity::{stem}"), &out) {
        return None;
    }
    let ran = Command::new(&exe).output().expect("run the executable");
    Some(String::from_utf8(ran.stdout).expect("text output"))
}

/// A value of unit stands where a value is needed: `check`, `mindc test` and both builds refuse
/// the program with E2001, and the message says that there is no value.
pub fn assert_no_value(stem: &str, main: &str, modules: Modules) {
    assert_wrong_program(stem, main, modules, "E2001");
    assert_refused(stem, main, modules, &["[E2001]", "has no value"]);
}
