// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! `__mind_argv(i)` of the MLIR back end reads `argv[i]` for `0 <= i < argc` and
//! gives 0 for `i == argc`, the end of the C argument vector. Any other index is the bounds trap: status 77, the status of an array index
//! out of bounds, before the program writes a byte. The rule holds for every
//! way to the intrinsic: a direct call, a declaration in an `extern "C"` block,
//! a call in another module of the program, and a shared object.

#![cfg(all(
    feature = "std-surface",
    feature = "mlir-build",
    feature = "cross-module-imports",
    target_os = "linux"
))]

use std::path::{Path, PathBuf};
use std::process::Command;

const MINDC: &str = env!("CARGO_BIN_EXE_mindc");
const TRAP: i32 = 77;

/// The index that the digit `k` names. 2^61 and argc + 2^61 are 0 and argc
/// again when they are multiplied by 8 in 64 bits.
const PICK: &str = "fn pick(k: i64, argc: i64) -> i64 {
    if k == 0 { return 0; }
    if k == 1 { return argc - 1; }
    if k == 2 { return 0 - 1; }
    if k == 3 { return argc; }
    if k == 4 { return argc + 1; }
    if k == 5 { return 1152921504606846976; }
    if k == 6 { return 2305843009213693952; }
    if k == 7 { return argc + 2305843009213693952; }
    return 0 - argc;
}
";

/// Writes the three bytes of the argument that the digit in argv[1] picks; no byte for 0.
const MAIN: &str = "fn main() -> i64 {
    let argc: i64 = __mind_argc();
    let k: i64 = __mind_load_i8(__mind_argv(1)) - 48;
    let p: i64 = __mind_argv(pick(k, argc));
    if p == 0 { return 40; }
    __mind_write(1, p, 3, 0 - 1);
    return argc;
}
";

fn mindc(dir: &Path, args: &[&str]) {
    let out = Command::new(MINDC)
        .args(args)
        .current_dir(dir)
        .output()
        .expect("run mindc");
    let text = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "mindc {args:?} failed:\n{text}");
}

fn build(source: &str) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("main.mind"), source).expect("write source");
    let args = ["build", "--backend", "mlir", "main.mind", "--emit=binary"];
    mindc(dir.path(), &[&args[..], &["--out=program"]].concat());
    let program = dir.path().join("program");
    (dir, program)
}

/// Status and output of `program` with argv = ["abc", digit, "xyz"].
fn run(program: &Path, digit: &str) -> (Option<i32>, Vec<u8>) {
    use std::os::unix::process::CommandExt;
    let out = Command::new(program)
        .arg0("abc")
        .args([digit, "xyz"])
        .env_clear()
        .env("B3", "x")
        .output()
        .expect("run the program");
    assert!(out.stderr.is_empty(), "index {digit}: {out:?}");
    (out.status.code(), out.stdout)
}

/// The two ends of the range read their argument, argc gives 0, every index outside traps.
fn check(program: &Path) {
    assert_eq!(run(program, "0"), (Some(3), b"abc".to_vec()), "index 0");
    let last = (Some(3), b"xyz".to_vec());
    assert_eq!(run(program, "1"), last, "index argc - 1");
    assert_eq!(run(program, "3"), (Some(40), vec![]), "index argc");
    for digit in ["2", "4", "5", "6", "7", "8"] {
        assert_eq!(run(program, digit), (Some(TRAP), vec![]), "index {digit}");
    }
}

#[test]
fn a_direct_call_checks_the_index() {
    let (_dir, program) = build(&format!("{PICK}{MAIN}"));
    check(&program);
}

#[test]
fn a_call_through_an_extern_declaration_checks_the_index() {
    let declared = "extern \"C\" { fn __mind_argv(i: i64) -> i64; }\n";
    let (_dir, program) = build(&format!("{declared}{PICK}{MAIN}"));
    check(&program);
}

/// Only the object of the other module names the intrinsic.
#[test]
fn a_call_in_another_module_checks_the_index() {
    let dir = tempfile::tempdir().expect("tempdir");
    let manifest = "[package]\nname = \"sub\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\noutput = \"sub\"\ntarget = \"cpu\"\n\n[targets.cpu]\nbackend = \"cpu\"\nsources = [\"main.mind\", \"args.mind\"]\n";
    let main = format!(
        "import args;\n\n{PICK}{}",
        MAIN.replace("__mind_argv", "args.at")
    );
    let args = "pub fn at(i: i64) -> i64 {\n    return __mind_argv(i);\n}\n";
    for (name, text) in [
        ("Mind.toml", manifest),
        ("main.mind", &main),
        ("args.mind", args),
    ] {
        std::fs::write(dir.path().join(name), text).expect("write project file");
    }
    mindc(dir.path(), &["build", "--backend", "mlir"]);
    check(&dir.path().join("target/debug/sub"));
}

/// A shared object checks against the arguments of the process that loads it.
#[test]
fn a_shared_object_checks_the_index() {
    let dir = tempfile::tempdir().expect("tempdir");
    let source = "pub fn first(i: i64) -> i64 {\n    let p: i64 = __mind_argv(i);\n    if p == 0 { return 0 - 1; }\n    return __mind_load_i8(p);\n}\n";
    std::fs::write(dir.path().join("lib.mind"), source).expect("write source");
    mindc(dir.path(), &["lib.mind", "--emit-shared", "lib.so"]);
    let call = "import ctypes, sys\nf = ctypes.CDLL('./lib.so').first\nf.restype = ctypes.c_int64\nf.argtypes = [ctypes.c_int64]\nprint(f(int(sys.argv[1])), flush=True)\n";
    // argv = python3 -c <text> <index>: argc is 4, and argv[1] is "-c".
    for (index, want) in [
        ("1", (0, "45\n")),
        ("-1", (TRAP, "")),
        ("4", (0, "-1\n")),
        ("5", (TRAP, "")),
    ] {
        let out = Command::new("python3")
            .args(["-c", call, index])
            .current_dir(dir.path())
            .output()
            .expect("run python3");
        let got = (out.status.code(), String::from_utf8_lossy(&out.stdout));
        assert_eq!(got, (Some(want.0), want.1.into()), "index {index}: {out:?}");
    }
}
