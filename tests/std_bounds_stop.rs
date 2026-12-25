// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The stop of the range checks of std (`std_bounds_stop`): exit status 77, no output and no
//! tensor in the MLIR text: LLVM 18 takes no module with a tensor and a function with two
//! returns. The evidence label of a program that can reach the stop stays
//! `deterministic`.

#![cfg(all(unix, feature = "std-surface", feature = "cross-module-imports"))]

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

const ROOT: &str = env!("CARGO_MANIFEST_DIR");
/// The modules with the stop that an MLIR build compiles from their text.
#[cfg(any(feature = "mlir-lowering", feature = "mlir-build"))]
const WITH_THE_STOP: [&str; 2] = ["arena", "keccak"];
/// aes_gcm, sha512 and x509_bignum have a fixed array beside functions with one return, which
/// LLVM 18 takes. An MLIR build links map, string and vec from the C runtime.
const WITH_AN_ARRAY: [&str; 6] = ["aes_gcm", "map", "sha512", "string", "vec", "x509_bignum"];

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

/// The modules of std with a fixed array in their text.
fn with_an_array() -> Vec<String> {
    let has_array = |text: &str| {
        text.lines()
            .map(|line| line.split("//").next().unwrap_or_default())
            .any(|code| {
                code.split(": [")
                    .skip(1)
                    .any(|ty| ty.split(']').next().is_some_and(|ty| ty.contains(';')))
            })
    };
    let mut found = Vec::new();
    for entry in std::fs::read_dir(Path::new(ROOT).join("std")).expect("std") {
        let path = entry.expect("an entry").path();
        if path.extension().is_some_and(|end| end == "mind")
            && has_array(&std::fs::read_to_string(&path).expect("a module"))
        {
            let stem = path.file_stem().expect("a name").to_string_lossy();
            found.push(stem.into_owned());
        }
    }
    found.sort();
    found
}

#[test]
fn no_other_module_has_a_fixed_array() {
    assert_eq!(with_an_array(), WITH_AN_ARRAY);
}

#[test]
#[cfg(any(feature = "mlir-lowering", feature = "mlir-build"))]
fn the_mlir_text_of_a_range_check_has_no_tensor() {
    let std = Path::new(ROOT).join("std");
    for module in WITH_THE_STOP {
        let (ok, text) = mindc(&std, &[&format!("{module}.mind"), "--emit-mlir"]);
        assert!(
            ok && text.contains("func.func @"),
            "{module}: no text\n{text}"
        );
        assert!(!text.contains("tensor<"), "{module} has a tensor:\n{text}");
        assert!(text.contains("@__mind_argv("), "{module}: no stop");
    }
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
