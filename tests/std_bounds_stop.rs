// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The stop of the range checks of std (`std_bounds_stop`): exit status 77 and no output. It
//! reads behind a table of one slot. LLVM 18 bufferizes no function of two returns together with its
//! boundaries, so each function beside such a table has one. The stop asks for no program argument: a native image
//! that reaches such a call keeps words in front of its first allocation. The evidence label of a
//! program that can reach the stop stays `deterministic`.

#![cfg(all(unix, feature = "std-surface", feature = "cross-module-imports"))]

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

const ROOT: &str = env!("CARGO_MANIFEST_DIR");
/// The modules with a fixed array. An MLIR build links those of `FROM_THE_RUNTIME` from the C
/// runtime and compiles the others from their text.
const WITH_AN_ARRAY: [&str; 7] = [
    "aes_gcm",
    "arena",
    "map",
    "sha512",
    "string",
    "vec",
    "x509_bignum",
];
/// The modules with a table of constants beside functions of two returns: no function takes or gives
/// an array there, so the build leaves the boundaries out for an LLVM before 20 (`staged_opt`).
const WITH_A_TABLE: [&str; 6] = [
    "detmath_arc",
    "detmath_circle",
    "detmath_exp",
    "detmath_power",
    "detmath_power_rows",
    "detmath_sine",
];
#[cfg(any(feature = "mlir-lowering", feature = "mlir-build"))]
const FROM_THE_RUNTIME: [&str; 3] = ["map", "string", "vec"];
/// The functions of std.sha512 with more returns give one constant at each, and LLVM 18 joins
/// such returns into one before it bufferizes.
#[cfg(any(feature = "mlir-lowering", feature = "mlir-build"))]
const JOINED_BY_LLVM: [&str; 2] = ["sha512_k", "sha512_hinit"];
/// The modules that ask for a program argument: std.cli for the arguments, the others for a slot
/// below 0, which ends the program. No image of the native compiler holds one of the four others.
const WITH_THE_ARGUMENTS: [&str; 5] = [
    "cli",
    "keccak",
    "string_edit",
    "string_f64_core",
    "string_text",
];

fn scratch(name: &str) -> PathBuf {
    let dir = common::scratch_dir("std_bounds_stop").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

fn mindc(dir: &Path, args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_mindc"))
        .args(args)
        .current_dir(dir)
        .output()
        .expect("run mindc");
    let text = [out.stdout, out.stderr].concat();
    (
        out.status.success(),
        String::from_utf8_lossy(&text).into_owned(),
    )
}

/// The modules of std with a line of code, without its comment, that `holds` takes.
fn modules_with(holds: impl Fn(&str) -> bool) -> Vec<String> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(Path::new(ROOT).join("std")).expect("std") {
        let path = entry.expect("an entry").path();
        if path.extension().is_none_or(|end| end != "mind") {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("a module");
        let mut lines = text.lines();
        if lines.any(|l| holds(l.split("//").next().unwrap_or_default())) {
            let stem = path.file_stem().expect("a name").to_string_lossy();
            found.push(stem.into_owned());
        }
    }
    found.sort();
    found
}

#[test]
fn no_other_module_has_a_fixed_array() {
    let found = modules_with(|code| {
        code.split(": [")
            .skip(1)
            .any(|ty| ty.split(']').next().is_some_and(|ty| ty.contains(';')))
    });
    let mut known = [&WITH_AN_ARRAY[..], &WITH_A_TABLE[..]].concat();
    known.sort_unstable();
    assert_eq!(found, known);
}

/// The compiler reaches std.io and std.arena, and its first allocation has a fixed place.
#[test]
fn no_other_module_asks_for_a_program_argument() {
    let found = modules_with(|code| code.contains("__mind_argc(") || code.contains("__mind_argv("));
    assert_eq!(found, WITH_THE_ARGUMENTS);
}

#[cfg(any(feature = "mlir-lowering", feature = "mlir-build"))]
fn mlir_text(module: &str) -> String {
    let std = Path::new(ROOT).join("std");
    let (ok, text) = mindc(&std, &[&format!("{module}.mind"), "--emit-mlir"]);
    assert!(
        ok && text.contains("func.func @"),
        "{module}: no text\n{text}"
    );
    text
}

/// The functions of an MLIR text that do not have exactly one return.
#[cfg(any(feature = "mlir-lowering", feature = "mlir-build"))]
fn without_one_return(text: &str) -> Vec<&str> {
    let bodies = text.split("func.func @").skip(1);
    bodies
        .filter(|body| body.matches("\n    return").count() != 1)
        .map(|body| body.split('(').next().unwrap_or_default())
        .collect()
}

#[test]
#[cfg(any(feature = "mlir-lowering", feature = "mlir-build"))]
fn each_function_beside_a_table_has_one_return() {
    for module in WITH_AN_ARRAY {
        let text = mlir_text(module);
        assert!(text.contains("tensor<"), "{module}: no table");
        let more = without_one_return(&text);
        match module {
            // The control: the count sees a function with two returns.
            _ if FROM_THE_RUNTIME.contains(&module) => assert!(!more.is_empty(), "{module}"),
            "sha512" => assert_eq!(more, JOINED_BY_LLVM),
            _ => assert!(more.is_empty(), "{module}: two returns in {more:?}"),
        }
    }
}

/// No function of these modules has an array in its signature, so its boundaries can stay out.
#[test]
#[cfg(any(feature = "mlir-lowering", feature = "mlir-build"))]
fn no_function_beside_a_table_of_constants_takes_or_gives_an_array() {
    for module in WITH_A_TABLE {
        let text = mlir_text(module);
        assert!(text.contains("tensor<"), "{module}: no table");
        // The text of a module without a `main` has one that gives each constant: no program has it.
        let heads = text.lines().filter(|line| line.contains("func.func @"));
        let heads = heads.filter(|line| !line.contains("@main("));
        let with = heads.filter(|line| line.contains("tensor<"));
        assert_eq!(with.count(), 0, "{module}: an array in a signature");
    }
}

#[test]
#[cfg(any(feature = "mlir-lowering", feature = "mlir-build"))]
fn the_mlir_text_of_each_stop() {
    let arena = mlir_text("arena");
    assert!(arena.contains("@__mind_oob_check("), "arena: no stop");
    assert!(!arena.contains("@__mind_argv("), "arena reads an argument");
    let keccak = mlir_text("keccak");
    assert!(keccak.contains("@__mind_argv("), "keccak: no stop");
    assert!(!keccak.contains("tensor<"), "keccak has a tensor");
}

/// The label that `mindc verify` reads in the evidence of `source`.
fn label(name: &str, source: &str) -> String {
    let dir = scratch(name);
    std::fs::write(dir.join("p.mind"), source).expect("write");
    let (ok, text) = mindc(&dir, &["p.mind", "--emit-evidence", "p.mic3"]);
    assert!(ok, "{name}: {text}");
    let (_, text) = mindc(&dir, &["verify", "p.mic3"]);
    let line = text.lines().find_map(|l| l.strip_prefix("determinism:"));
    line.unwrap_or_else(|| panic!("{name}: no label\n{text}"))
        .trim()
        .to_string()
}

/// Only a constant below 0 counts: the call ends the program before it reads. A value that is
/// passed or calculated can be the slot of an argument, and so can the constants 0 and 1.
#[test]
fn the_label_takes_a_constant_below_0_and_nothing_else() {
    let program = |body: &str| {
        format!(
            "fn f(n: i64) -> i64 {{\n    {body}\n    return n;\n}}\n\nfn main() -> i64 {{\n    return f(5);\n}}\n"
        )
    };
    for (name, body, want) in [
        ("minus_1", "let _ = __mind_argv(-1);", "deterministic"),
        ("slot_0", "let _ = __mind_argv(0);", "nondeterministic"),
        ("slot_1", "let _ = __mind_argv(1);", "nondeterministic"),
        ("passed", "let _ = __mind_argv(n);", "nondeterministic"),
        (
            "calculated",
            "let _ = __mind_argv(n - 6);",
            "nondeterministic",
        ),
        (
            "carried",
            "let mut i: i64 = -1;\n    while i < 3 { let _ = __mind_argv(i); i = i + 1; }",
            "nondeterministic",
        ),
    ] {
        assert_eq!(label(name, &program(body)), want, "{name}");
    }
}

/// A program that can reach the stop keeps its label.
#[test]
fn a_program_with_a_range_check_is_deterministic() {
    for (name, call) in [
        ("index", "std_bounds_index(2, 5)"),
        ("count", "std_bounds_count(2, 5)"),
    ] {
        let source = format!("import std.arena;\n\nfn main() -> i64 {{\n    return {call};\n}}\n");
        // A compiler from a changed tree does not follow std: then the producer says the word.
        let word = label(name, &source);
        assert!(word.ends_with("deterministic"), "{name}: {word}");
        assert!(!word.contains("nondeterministic"), "{name}: {word}");
    }
}

/// An index, a count and a length outside of the range: status 77, no output.
#[cfg(feature = "mlir-build")]
#[test]
fn a_value_outside_ends_with_77_and_no_output() {
    let buf = "let p: i64 = __mind_alloc(64); let q: i64 = __mind_alloc(128);";
    let native = cfg!(all(target_os = "linux", target_arch = "x86_64"));
    for (name, module, call, on_native) in [
        ("index_below", "arena", "std_bounds_index(0 - 1, 5)", true),
        ("index_at_end", "arena", "std_bounds_index(5, 5)", true),
        ("count_below", "arena", "std_bounds_count(0 - 1, 5)", true),
        ("count_above", "arena", "std_bounds_count(6, 5)", true),
        ("the_stop", "arena", "std_bounds_stop()", true),
        ("wipe_below", "arena", "std_wipe_free(p, 0 - 1)", true),
        // The one call of std.io: an MLIR build takes the function of the C runtime for it.
        ("print_below", "io", "print_bytes(p, 0 - 1)", true),
        ("eprint_below", "io", "eprint_bytes(p, 0 - 1)", true),
        (
            "sha3_length",
            "keccak",
            "keccak_sha3_256(p, 0 - 1, q)",
            false,
        ),
    ] {
        let source = format!(
            "import std.{module};\n\nfn main() -> i64 {{\n    {buf}\n    let r: i64 = {call};\n    return r & 1;\n}}\n"
        );
        for backend in ["mlir", "native"] {
            if backend == "native" && !(native && on_native) {
                continue;
            }
            let dir = scratch(&format!("{name}_{backend}"));
            std::fs::write(dir.join("p.mind"), &source).expect("write");
            let args = ["build", "--backend", backend, "--out=p.bin", "p.mind"];
            let (ok, text) = mindc(&dir, &args);
            assert!(ok, "{name} {backend}: {text}");
            let run = Command::new(dir.join("p.bin")).output().expect("run");
            let got = (run.status.code(), run.stdout, run.stderr);
            assert_eq!(got, (Some(77), vec![], vec![]), "{name} {backend}");
        }
    }
}
