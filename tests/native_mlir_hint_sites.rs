// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The nine native refusal texts that advise `--backend mlir`, through the real `mindc build
//! --backend native`: one test for each site, run in each build. The exact hint text of each
//! build is pinned in tests/native_mlir_hint.rs. These tests write a POSIX shell script, so
//! this file is unix-only at file scope (tests/harness_portability.rs).

#![cfg(all(unix, target_os = "linux", target_arch = "x86_64"))]
#![cfg(feature = "std-surface")]

use libmind::project::toolchain_pin::MLIR_SELECTION_HINT;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;

const MLIR: bool = cfg!(feature = "mlir-build");
const SEED: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/examples/mindc_mind/testdata/selfhost_loop/stage1.elf"
);
const MARK: &[u8] = b"\x48\xb8nblane02";

/// What `source` builds to with `compiler`: the exit code, stderr, and whether an artifact exists.
fn build(dir: &Path, source: &str, compiler: &str) -> (i32, String, bool) {
    let out = dir.join("out.elf");
    let _ = std::fs::remove_file(&out);
    std::fs::write(dir.join("main.mind"), source).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_mindc"))
        .args([
            "build",
            "main.mind",
            "--backend",
            "native",
            "--emit",
            "binary",
            "--out",
        ])
        .arg(&out)
        .current_dir(dir)
        .env("MINDC_NATIVE_ELF", compiler)
        .env("MINDC_STD_DIR", concat!(env!("CARGO_MANIFEST_DIR"), "/std"))
        .env("MIND_NATIVE_SEED", SEED)
        .env("MIND_NATIVE_CAPTURE", dir.join("image.bin"))
        .env_remove("MINDC_SO")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&run.stderr).into_owned();
    (run.status.code().unwrap_or(-1), stderr, out.exists())
}

/// A shell compiler carrying the lane mark. It runs the seed on its own input after it records
/// that image (`replay == false`), or on the image recorded by an earlier build (`replay`).
fn shim(dir: &Path, name: &str, replay: bool) -> String {
    let feed = if replay {
        "cat > /dev/null; exec \"$MIND_NATIVE_SEED\" < image.bin"
    } else {
        "cat > \"$MIND_NATIVE_CAPTURE\"; exec \"$MIND_NATIVE_SEED\" < \"$MIND_NATIVE_CAPTURE\""
    };
    let mut bytes = format!("#!/bin/sh\nset -eu\n{feed}\n# ").into_bytes();
    bytes.extend_from_slice(MARK);
    bytes.push(b'\n');
    let path = dir.join(name);
    std::fs::write(&path, bytes).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700)).unwrap();
    path.to_str().unwrap().to_string()
}

/// The refusal of `source`: exit 3, no artifact, `key` named, the hint of this build last, and
/// the text of this build around the advice (`mlir` with it, `plain` without it).
fn assert_site(source: &str, key: &str, mlir: &str, plain: &str, compiler: Option<&str>) {
    let dir = tempfile::tempdir().unwrap();
    let compiler = compiler.unwrap_or(SEED);
    let (code, stderr, artifact) = build(dir.path(), source, compiler);
    assert_eq!(code, 3, "{stderr}");
    assert!(!artifact, "a refusal wrote an artifact:\n{stderr}");
    assert!(stderr.contains(key), "{key} missing:\n{stderr}");
    assert!(
        stderr.ends_with(&format!("\n  {MLIR_SELECTION_HINT}\n")),
        "the hint of this build is not last:\n{stderr}"
    );
    let want = if MLIR { mlir } else { plain };
    assert!(stderr.contains(want), "want {want:?} in:\n{stderr}");
    assert!(
        MLIR || !stderr.contains("--backend"),
        "a binary without the MLIR back end advises it:\n{stderr}"
    );
}

const FOR_SHADOW: &str = "fn main() -> i64 {\n    let mut x: i64 = 5;\n    for i in 0..2 {\n        \
                          let mut x = 7;\n        x = 3;\n    }\n    return x;\n}\n";

/// native_bridge.rs, the entry `main(argc, argv)` that the seed does not bind. The seed is fed the
/// recorded image of a parameterless `main`, so its entry has no binding.
#[test]
fn the_seed_that_does_not_bind_main_parameters_refuses_with_the_build_advice() {
    let dir = tempfile::tempdir().unwrap();
    let record = shim(dir.path(), "record.sh", false);
    let (code, stderr, _) = build(dir.path(), "fn main() -> i64 { return 7; }\n", &record);
    assert_eq!(code, 0, "{stderr}");
    let replay = shim(dir.path(), "replay.sh", true);
    let (code, stderr, artifact) = build(
        dir.path(),
        "fn main(argc: i64, argv: i64) -> i64 { return 7; }\n",
        &replay,
    );
    assert_eq!(code, 3, "{stderr}");
    assert!(!artifact, "{stderr}");
    assert!(
        stderr.contains("(its entry lacks the argc/argv binding)"),
        "{stderr}"
    );
    let want = if MLIR {
        "declare `fn main()`, or rerun with `--backend mlir`. No artifact written. \
         (native.entry_main_has_params)\n"
    } else {
        "declare `fn main()`. No artifact written. (native.entry_main_has_params)\n"
    };
    assert!(stderr.contains(want), "want {want:?} in:\n{stderr}");
    assert!(MLIR || !stderr.contains("--backend"), "{stderr}");
}

/// admission.rs, an entry `main` with one parameter.
#[test]
fn an_entry_main_with_a_parameter_refuses_with_the_build_advice() {
    assert_site(
        "fn main(n: i64) -> i64 { return n; }\n",
        "(native.entry_main_has_params)",
        "`fn main(argc: i64, argv: i64)`, or rerun with `--backend mlir`. No artifact written. \
         (native.entry_main_has_params)\n",
        "`fn main(argc: i64, argv: i64)`. No artifact written. (native.entry_main_has_params)\n",
        None,
    );
}

/// admission.rs, the help line under the diagnostic of a shadowing binding.
#[test]
fn the_shadow_diagnostic_help_carries_the_build_advice() {
    assert_site(
        FOR_SHADOW,
        "(native.loop_body_shadow)",
        "help: give the let `x` another name, or rerun with `--backend mlir`\n",
        "help: give the let `x` another name\n",
        None,
    );
}

/// admission.rs, the closing sentence of the same refusal.
#[test]
fn the_shadow_refusal_sentence_carries_the_build_advice() {
    assert_site(
        FOR_SHADOW,
        "(native.loop_body_shadow)",
        "with the outer binding. Rerun with `--backend mlir`. No artifact written. \
         (native.loop_body_shadow)\n",
        "with the outer binding. No artifact written. (native.loop_body_shadow)\n",
        None,
    );
}

/// admission.rs, the help line of a symbolic dimension read as a value.
#[test]
fn the_symbolic_dimension_help_carries_the_build_advice() {
    assert_site(
        "fn f(a: tensor<f32[K]>, b: tensor<f32[C, K]>) -> tensor<f32[C]> {\n    \
         let d = matmul(b, reshape(a, [K, 1]));\n    return reshape(d, [C]);\n}\n",
        "(native.symbolic_dim_as_value)",
        "help: pass the extent as an `i64` parameter, or rerun with `--backend mlir`\n",
        "help: pass the extent as an `i64` parameter\n",
        None,
    );
}

/// native_bridge.rs, an import with no `;`.
#[test]
fn an_import_with_no_semicolon_refuses_with_the_build_advice() {
    assert_site(
        "import std.sha256\n\nfn main() -> i64 {\n    return 7;\n}\n",
        "(native.import_not_semicolon_terminated)",
        "(e.g. `import helper;`), or rerun with `--backend mlir`. No artifact written. \
         (native.import_not_semicolon_terminated)\n",
        "(e.g. `import helper;`). No artifact written. (native.import_not_semicolon_terminated)\n",
        None,
    );
}

/// std_parts.rs, a std module that declares a name of another one.
#[test]
fn a_std_name_of_two_modules_refuses_with_the_build_advice() {
    assert_site(
        "import std.posix;\n\nfn main() -> i64 {\n    return 7;\n}\n",
        "(scope.std_name_declared_twice)",
        "Leave the import of `std.posix` out, or rerun with `--backend mlir`. No artifact \
         written. (scope.std_name_declared_twice)\n",
        "Leave the import of `std.posix` out. No artifact written. \
         (scope.std_name_declared_twice)\n",
        None,
    );
}

/// native_scope.rs, the lane's own backstop for a std import outside the seed.
#[test]
fn the_lane_import_backstop_refuses_with_the_build_advice() {
    assert_site(
        "import std.math;\n\nfn main() -> i64 {\n    return 7;\n}\n",
        "(lane.import.not_seed)",
        "(a reseed event) or rerun with `--backend mlir`. No artifact written. \
         (lane.import.not_seed)\n",
        "(a reseed event). No artifact written. (lane.import.not_seed)\n",
        None,
    );
}

/// float_separator.rs, an `_` behind the point of a float.
#[test]
fn a_float_with_a_separator_behind_the_point_refuses_with_the_build_advice() {
    assert_site(
        "fn main() -> i64 { let a: f64 = 8.3_05; return a as i64; }\n",
        "(native.float_digit_separator)",
        "write `8.305`, or rerun with `--backend mlir`\n",
        "write `8.305`\n",
        None,
    );
}

/// inclusive_range.rs, `..=`. The MLIR build gives 6 for this program.
#[test]
fn an_inclusive_range_refuses_with_the_build_advice() {
    assert_site(
        "fn main() -> i64 { let mut s: i64 = 0; for x in 0..=3 { s = s + x; } return s; }\n",
        "(native.inclusive_range)",
        "`0..4`, or rerun with `--backend mlir`\n",
        "`0..4`\n",
        None,
    );
}
