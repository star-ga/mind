// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).
//! The Windows branch of the allocation trap in `runtime-support/mind_alloc_guard.h`.
//!
//! On MSVC fd 2 is in text mode by default, so `_write` would turn the newline of
//! the fixed line into CR LF (32 bytes). The trap therefore calls
//! `_setmode(2, _O_BINARY)` before its one write. No Windows run exists in this
//! repository (a later release adds one), so two tests guard the branch:
//!  - a source-order check: the call stands alone in a `_WIN32` block inside
//!    `__mind_alloc_trap`, before the write (4 mutants, each red);
//!  - a `-fsyntax-only` compile of the `_WIN32` branch against stub `<io.h>` and
//!    `<fcntl.h>`, with the runtime's own `MIND_WRITE` line (a misspelt flag is red).
//!
//! Gate: `cargo test --no-default-features --test alloc_trap_win`
#![cfg(unix)]
mod alloc_trap_support;
use alloc_trap_support::{first_hit_is_code, read_runtime};
use std::path::Path;
use std::process::Command;
const SETMODE: &str = "(void)_setmode(2, _O_BINARY);";
const WRITE_CALL: &str = "MIND_WRITE(2, mind_alloc_trap_line";
/// Why the header does not set binary mode on fd 2 before the write, or Ok.
fn check_setmode_order(src: &str) -> Result<(), String> {
    let set = first_hit_is_code(src, SETMODE)?;
    let write = first_hit_is_code(src, WRITE_CALL)?;
    if set >= write {
        return Err(format!(
            "setmode (line {set}) is not before the write (line {write})"
        ));
    }
    let lines: Vec<&str> = src.lines().map(str::trim).collect();
    let (open, close) = (lines[set - 2], lines[set]);
    if (open, close) != ("#if defined(_WIN32)", "#endif") {
        return Err(format!(
            "setmode is not alone in a _WIN32 block: `{open}` / `{close}`"
        ));
    }
    let trap = first_hit_is_code(src, "__mind_alloc_trap(void)\n")?;
    (trap < set)
        .then_some(())
        .ok_or("setmode is outside __mind_alloc_trap".to_string())
}
#[test]
fn the_windows_binary_mode_call_stands_before_the_write() {
    let header = read_runtime("mind_alloc_guard.h");
    assert_eq!(check_setmode_order(&header), Ok(()));
    let swap = |from: &str, to: &str| header.replacen(from, to, 1);
    let after_write = header.replacen(SETMODE, "", 1).replacen(
        "(void)w;",
        &format!("(void)w;\n    {SETMODE}"),
        1,
    );
    let mutants = [
        ("setmode removed", swap(SETMODE, "")),
        ("setmode after the write", after_write),
        (
            "guard removed",
            swap(
                "#if defined(_WIN32)\n    (void)_setmode",
                "    (void)_setmode",
            ),
        ),
        (
            "endif removed",
            swap(
                "#endif\n#if !defined(_WIN32)\n    while",
                "#if !defined(_WIN32)\n    while",
            ),
        ),
    ];
    for (what, text) in mutants {
        assert_ne!(text, header, "mutant `{what}` changed nothing");
        assert!(
            check_setmode_order(&text).is_err(),
            "mutant `{what}` survived"
        );
    }
}
/// The bounds trap stands in front of the header in the runtime, and its checks call it. The
/// frame rule of the regions stands behind it: the free and the move of a block call it.
const BOUNDS_TRAP: &str = "\n__attribute__((noreturn)) static void __mind_oob_trap(void) { _Exit(77); }\n\
     static void mind_region_retarget(int64_t a, int64_t b) { (void)a; (void)b; }";
const EXPORT_DEFINE: &str = "define MIND_EXPORT";
const GUARD_INCLUDE: &str = "#include \"mind_alloc_guard.h\"";
/// Why `MIND_EXPORT` is not defined before the header include, or Ok. The header is
/// "a part of mind_intrinsics.c, not a standalone header" and uses the macro.
fn check_export_before_include(src: &str) -> Result<(), String> {
    let def = first_hit_is_code(src, EXPORT_DEFINE)?;
    let inc = first_hit_is_code(src, GUARD_INCLUDE)?;
    (def < inc).then_some(()).ok_or(format!(
        "MIND_EXPORT is defined (line {def}) after the include (line {inc})"
    ))
}
#[test]
fn the_export_macro_is_defined_before_the_header_include() {
    let src = read_runtime("mind_intrinsics.c");
    assert_eq!(check_export_before_include(&src), Ok(()));
    // Control: the include moved above the define is red.
    let early = format!("{GUARD_INCLUDE}\n{src}");
    assert!(check_export_before_include(&early).is_err());
}
/// The `MIND_WRITE` line of the `_WIN32` branch with the count that it calls, read from the runtime source.
fn win_write_define() -> String {
    let src = read_runtime("mind_intrinsics.c");
    let line = src
        .lines()
        .find(|l| l.contains("define MIND_WRITE("))
        .expect("MIND_WRITE");
    assert!(
        line.contains("_write("),
        "the first MIND_WRITE is not the _WIN32 one: {line}"
    );
    // The line calls the byte count of the runtime: its text comes along.
    let count = src
        .find("static inline unsigned mind_io_count(")
        .expect("mind_io_count");
    let end = src[count..].find("\n}\n").expect("the end of the count") + 3;
    format!("{}{line}", &src[count..count + end])
}
/// Compile the `_WIN32` branch of the trap with clang `-fsyntax-only` against stub
/// `<io.h>`, `<fcntl.h>` and `<malloc.h>`; the `MIND_WRITE` line is the runtime's own.
fn compile_win_branch(dir: &Path, header: &str) -> Result<(), String> {
    let stubs = dir.join("stubs");
    std::fs::create_dir_all(&stubs).unwrap();
    let io = "int _setmode(int, int);\nint _write(int, const void *, unsigned);\n";
    std::fs::write(stubs.join("io.h"), io).unwrap();
    std::fs::write(stubs.join("malloc.h"), "size_t _msize(void *);\n").unwrap();
    std::fs::write(stubs.join("fcntl.h"), "#define _O_BINARY 0x8000\n").unwrap();
    std::fs::write(dir.join("mind_alloc_guard.h"), header).unwrap();
    // MIND_EXPORT is empty: the host clang has no dllexport for an ELF target, and the export attribute is not the branch under test.
    let tu = format!(
        "#include <stdint.h>\n#include <stdlib.h>\n#include <string.h>\n#include <io.h>\n#include <fcntl.h>\n{}\n\
         #define MIND_EXPORT\n#define MIND_LINK_ONLY\n\
         #include \"mind_alloc_guard.h\"\n",
        win_write_define() + BOUNDS_TRAP
    );
    let src = dir.join("win.c");
    std::fs::write(&src, tu).unwrap();
    let out = Command::new(which::which("clang").expect("clang required on unix"))
        .args([
            "-fsyntax-only",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-function",
        ])
        .args(["-D_WIN32", "-I"])
        .arg(&stubs)
        .arg(&src)
        .output()
        .expect("clang");
    let log = String::from_utf8_lossy(&out.stderr).to_string();
    out.status.success().then_some(()).ok_or(log)
}
#[test]
fn the_windows_branch_of_the_trap_compiles() {
    let header = read_runtime("mind_alloc_guard.h");
    let tmp = tempfile::tempdir().expect("tempdir");
    assert_eq!(compile_win_branch(&tmp.path().join("ok"), &header), Ok(()));
    // Control: a misspelt flag is an error, so the compile can go red.
    let typo = header.replacen(SETMODE, "(void)_setmode(2, _O_BINARX);", 1);
    assert_ne!(typo, header, "the control changed nothing");
    assert!(compile_win_branch(&tmp.path().join("typo"), &typo).is_err());
}
