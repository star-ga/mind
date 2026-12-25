// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The C code of a project (`native_sources`) beside its MIND code: a shared library and its host
//! program that link one C file share the state of that file, and a function of a MIND file that
//! only the C code calls is part of the program.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test project_c_code_run`

#![cfg(all(
    unix,
    target_os = "linux",
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use common::{gate, require_mindc, scratch_dir};

const HEAD: &str = "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n\
                    [build]\nentry = \"src/main.mind\"\n";

/// A new folder with `files` and a manifest that lists the C files `c`, and `run` when a file has it.
fn case(name: &str, c: &str, files: &[(&str, &str)]) -> PathBuf {
    let dir = scratch_dir("project_c_code").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
    let exports = match files.iter().any(|(_, text)| text.contains("fn run(")) {
        true => "\n[exports]\nc_abi = [\"run\"]\n",
        false => "",
    };
    let manifest =
        format!("{HEAD}\n[targets.cpu]\nbackend = \"cpu\"\nnative_sources = [{c}]\n{exports}");
    for (path, text) in files.iter().chain([&("Mind.toml", manifest.as_str())]) {
        let path = dir.join(path);
        std::fs::create_dir_all(path.parent().expect("a folder")).expect("folder");
        std::fs::write(path, text).expect("write");
    }
    dir
}

/// Build `emit` to `file`; `None` on a host without the tools.
fn build(dir: &Path, emit: &str, file: &str) -> Option<Output> {
    let out = Command::new(require_mindc())
        .args(["build", "--backend", "mlir", "--no-cache", emit])
        .arg(format!("--out={}", dir.join(file).display()))
        .current_dir(dir)
        .output()
        .expect("spawn mindc");
    gate::compiled("project_c_code_run", &out).then_some(out)
}

/// The output of `program` with `args`, which ends with status 0.
fn output(dir: &Path, program: &str, args: &[&str]) -> String {
    let out = Command::new(program)
        .args(args)
        .current_dir(dir)
        .output()
        .expect("spawn the program");
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let error = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{program}: {text}{error}");
    text
}

const LEVEL: &str = "static long level;\nlong level_twice(void);\n\
                     void level_set(long v) { level = v; }\n\
                     long level_get(void) { return level_twice() - level; }\n";
/// `level_get` needs this file, and no MIND source names it.
const TWICE: &str = "long level_twice(void) { return 82; }\n";
const RUN: &str = "extern \"C\" {\n    fn level_get() -> i64;\n}\n\
                   fn fmul(x: i64) -> i64 {\n    return x * 1;\n}\n\
                   pub fn run(x: i64) -> i64 {\n    return level_get() + fmul(x);\n}\n";
/// The host has a function `fmul` too: the one of the library stays its own.
const HOST: &str = "#include <stdio.h>\nlong run(long);\nvoid level_set(long);\n\
                    long fmul(long x) { return 1000; }\n\
                    int main(void) { level_set(41); printf(\"%ld\\n\", run(1)); return 0; }\n";

#[test]
fn a_library_and_its_host_share_the_state_of_a_c_file() {
    let dir = case(
        "one_state",
        "\"level.c\", \"twice.c\", \"host_only.c\"",
        &[
            ("src/main.mind", RUN),
            ("level.c", LEVEL),
            ("twice.c", TWICE),
            // No MIND source and no C file that one needs calls it, and it does not compile.
            ("host_only.c", "#include \"not_here.h\"\n"),
            ("host.c", HOST),
        ],
    );
    let Some(built) = build(&dir, "--emit=cdylib", "p.so") else {
        return;
    };
    let text = String::from_utf8_lossy(&built.stderr);
    assert!(text.contains("need them: host_only.c") || text.contains("needs them: host_only.c"));
    let here = format!("-Wl,-rpath,{}", dir.display());
    let with_c = [
        "host.c", "level.c", "twice.c", "./p.so", &here, "-o", "host",
    ];
    output(&dir, "cc", &with_c);
    // `level_twice() - 41 + 1` with the state of the host.
    assert_eq!(output(&dir, "./host", &[]).trim(), "42");
    // A host without the C files takes them from the library.
    output(&dir, "cc", &["host.c", "./p.so", &here, "-o", "alone"]);
    assert_eq!(output(&dir, "./alone", &[]).trim(), "42");
}

/// A shared library is made without a C file that does not compile or that defines a function of
/// the library: the host has it, as with every C file of a library that it links.
#[test]
fn a_c_file_that_a_library_cannot_hold_is_the_one_of_the_host() {
    let own = "long fmul(long x) { return x * 41; }\nlong level_get(void) { return fmul(1); }\n";
    let flag = "#include \"cfg.h\"\nlong level_get(void) { return LEVEL; }\n";
    let host = "#include <stdio.h>\nlong run(long);\n\
                int main(void) { printf(\"%ld\\n\", run(1)); return 0; }\n";
    for (name, level, why) in [
        ("own_name", own, "a function `fmul` too"),
        ("host_flag", flag, "compile failed"),
    ] {
        let files = [
            ("src/main.mind", RUN),
            ("level.c", level),
            ("include/cfg.h", "#define LEVEL 41\n"),
            ("host.c", host),
        ];
        let dir = case(name, "\"level.c\"", &files);
        let Some(built) = build(&dir, "--emit=cdylib", "p.so") else {
            return;
        };
        let text = String::from_utf8_lossy(&built.stderr);
        assert!(
            text.contains("is not compiled into") && text.contains(why),
            "{text}"
        );
        let here = format!("-Wl,-rpath,{}", dir.display());
        let with_c = [
            "-Iinclude",
            "host.c",
            "level.c",
            "./p.so",
            &here,
            "-o",
            "host",
        ];
        output(&dir, "cc", &with_c);
        assert_eq!(output(&dir, "./host", &[]).trim(), "42");
    }
}

/// A C file that calls into one that is left out is left out too: the function of MIND with that
/// name is another one.
#[test]
fn a_c_file_goes_with_the_one_that_it_calls() {
    let host = "#include <stdio.h>\nlong run(long);\n\
                int main(void) { printf(\"%ld\\n\", run(1)); return 0; }\n";
    let level = "long fmul(long x);\nlong level_get(void) { return fmul(1); }\n";
    let files = [
        ("src/main.mind", RUN),
        ("level.c", level),
        ("scale.c", "long fmul(long x) { return x * 41; }\n"),
        ("host.c", host),
    ];
    let dir = case("two_files", "\"level.c\", \"scale.c\"", &files);
    let Some(built) = build(&dir, "--emit=cdylib", "p.so") else {
        return;
    };
    let text = String::from_utf8_lossy(&built.stderr);
    assert!(
        text.contains("it needs `fmul` of a file that is left out"),
        "{text}"
    );
    let here = format!("-Wl,-rpath,{}", dir.display());
    let with_c = [
        "host.c", "level.c", "scale.c", "./p.so", &here, "-o", "host",
    ];
    output(&dir, "cc", &with_c);
    assert_eq!(output(&dir, "./host", &[]).trim(), "42");
}

/// The file with the function needs a header that only the build of the host has.
#[test]
fn a_c_file_goes_with_one_that_does_not_compile_here() {
    let files = [
        ("src/main.mind", RUN),
        (
            "level.c",
            "long fmul(long x);\nlong level_get(void) { return fmul(1); }\n",
        ),
        (
            "scale.c",
            "#include \"of_the_host.h\"\nlong fmul(long x) { return x * LEVEL; }\n",
        ),
    ];
    let dir = case("not_compiled", "\"level.c\", \"scale.c\"", &files);
    let Some(built) = build(&dir, "--emit=cdylib", "p.so") else {
        return;
    };
    let text = String::from_utf8_lossy(&built.stderr);
    assert!(
        text.contains("it needs `fmul` of a file that is left out"),
        "{text}"
    );
}

/// A variable of another file, and a call that a macro writes, need their file.
#[test]
fn a_library_holds_each_c_file_that_its_c_code_needs() {
    let level = "extern long scale;\nlong level_one(void);\n#define ONE() level_one()\n\
                 long level_get(void) { return scale + ONE(); }\n";
    let files = [
        ("src/main.mind", RUN),
        ("level.c", level),
        ("scale.c", "long scale = 40;\n"),
        ("one.c", "long level_one(void) { return 1; }\n"),
        ("host.c", HOST),
        ("set.c", "void level_set(long v) { (void)v; }\n"),
    ];
    let dir = case("needed", "\"level.c\", \"scale.c\", \"one.c\"", &files);
    if build(&dir, "--emit=cdylib", "p.so").is_none() {
        return;
    }
    let here = format!("-Wl,-rpath,{}", dir.display());
    output(
        &dir,
        "cc",
        &["host.c", "set.c", "./p.so", &here, "-o", "host"],
    );
    assert_eq!(output(&dir, "./host", &[]).trim(), "42");
}

const DRIVE: &str = "long host_entry(long);\nlong drive(long x) { return host_entry(x); }\n";
const MAIN: &str = "const SCALE: i64 = 3;\nextern \"C\" {\n    fn drive(x: i64) -> i64;\n}\n\
                    fn main() -> i64 {\n    return drive(4) * SCALE;\n}\n";
/// No import reaches this file, and it declares `SCALE` of the entry.
const HOOKS: &str = "const SCALE: i64 = 10;\npub fn host_entry(x: i64) -> i64 {\n    \
                     return x * SCALE;\n}\n";

#[test]
fn a_file_that_only_the_c_code_calls_is_part_of_the_program() {
    let files = [
        ("src/main.mind", MAIN),
        ("src/hooks.mind", HOOKS),
        ("drive.c", DRIVE),
    ];
    let dir = case("called_from_c", "\"drive.c\"", &files);
    if build(&dir, "--emit=binary", "t").is_none() {
        return;
    }
    let ran = Command::new(dir.join("t")).status().expect("run");
    assert_eq!(ran.code(), Some(120));
}

#[test]
fn an_object_keeps_each_function_for_its_host() {
    let main = "const SCALE: i64 = 3;\npub fn run(x: i64) -> i64 {\n    return x * SCALE;\n}\n";
    let files = [("src/main.mind", main), ("src/hooks.mind", HOOKS)];
    let dir = case("object", "", &files);
    if build(&dir, "--emit=object", "p.o").is_none() {
        return;
    }
    let names = output(&dir, "nm", &["-P", "-g", "p.o"]);
    for name in ["run T", "host_entry T"] {
        assert!(names.lines().any(|line| line.starts_with(name)), "{names}");
    }
}
