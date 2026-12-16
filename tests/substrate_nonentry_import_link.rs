// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Substrate-object link when a NON-ENTRY module imports a substrate module.
//!
//! REGRESSION for the reported pure-MIND-from-source native-link failure where
//! `hash`/`sha256` were undefined at link time. `std.sha256` IS a substrate
//! module (its `.o` must be compiled + linked when imported), but the
//! substrate-object BFS was seeded from the ENTRY FILE ONLY. When the entry
//! does not `import std.sha256` and only a NON-entry sibling module does
//! (mirroring the reported `src/ir.mind` doing `import std.sha256;
//! sha256.hash(x)` while the entry imports nothing substrate), the parser
//! rewrites the module-qualified call to a bare `hash` symbol but
//! `__std_sha256.o` was never compiled — so `hash`/`sha256` stayed undefined at
//! native link and the executable failed to link.
//!
//! The fix widens the substrate-BFS SEED from the entry alone to the UNION of
//! every project source's substrate imports (`src/project/mod.rs`:
//! `compile_substrate_objects` on the executable path and the extra-objects scan
//! in `build_cdylib_from_entry`). The transitive substrate→substrate walk is
//! unchanged, and an empty seed set still leaves the link byte-identical to the
//! single-entry path (the keystone imports no substrate module in any source).
//!
//! This builds a two-source EXECUTABLE project where `src/hasher.mind` imports
//! `std.sha256` and the entry `src/main.mind` does NOT, links a real native
//! binary, runs it, and asserts the process exit code equals the first byte of
//! the known SHA-256("abc") digest (0xba = 186) — proving both that the
//! substrate object linked (pre-fix: undefined `hash` → link failure) and that
//! the pure-MIND SHA-256 path is genuinely exercised.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports"
//!                   --test substrate_nonentry_import_link`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::mindc_bin;

use std::process::Command;

// NON-entry module: the only source that imports the substrate module. Hashes
// b"abc" and returns byte `i` of the 32-byte digest. The parser rewrites
// `sha256.hash(b)` to a bare `hash` symbol whose `.o` must be linked.
const HASHER_MIND: &str = r#"import std.sha256

pub fn digest_byte(i: i64) -> i64 {
    let mut b: bytes = []
    b.push(97)
    b.push(98)
    b.push(99)
    let d = sha256.hash(b)
    return __mind_load_i8(d + i) & 255
}
"#;

// Entry module: imports the SIBLING user module (never `std.sha256`) and
// returns the first digest byte as the process exit code. SHA-256("abc")[0] =
// 0xba = 186.
const MAIN_MIND: &str = r#"import hasher

fn main() -> i64 {
    return digest_byte(0)
}
"#;

const MANIFEST: &str = r#"[package]
name = "xshalink"
version = "0.1.0"

[build]
entry = "src/main.mind"
output = "xshalink"

[targets.cpu]
backend = "cpu"
"#;

// mindc_bin() provided by tests/common (CARGO_BIN_EXE_mindc — staleness-free)

#[test]
fn non_entry_substrate_import_links_and_runs() {
    let mindc = mindc_bin();
    if !mindc.exists() {
        crate::common::gate::skipped(
            "substrate_nonentry_import_link",
            "substrate-nonentry-import-link: mindc not found; skipping",
        );
        return;
    }

    // Isolated project dir (unique per process to avoid cross-test races).
    let proj = common::scratch_dir("substrate_nonentry");
    let src = proj.join("src");
    let _ = std::fs::remove_dir_all(&proj);
    std::fs::create_dir_all(&src).expect("mkdir src");
    std::fs::write(proj.join("Mind.toml"), MANIFEST).expect("write Mind.toml");
    std::fs::write(src.join("hasher.mind"), HASHER_MIND).expect("write hasher.mind");
    std::fs::write(src.join("main.mind"), MAIN_MIND).expect("write main.mind");

    let out = Command::new(&mindc)
        .args(["build", "--backend", "mlir"])
        .current_dir(&proj)
        .output()
        .expect("run mindc build");
    // The exact failure this test guards against: `hash`/`sha256` undefined at
    // native link because the non-entry `import std.sha256` never seeded the
    // substrate-object BFS. That is a real link regression, not a capability
    // gap, so the shared classifier panics on it and quotes the stderr.
    if !crate::common::gate::compiled("substrate_nonentry_import_link", &out) {
        return;
    }

    // Locate the produced native executable under target/.
    let mut bin = None;
    for prof in ["debug", "release", "cpu"] {
        let cand = proj.join("target").join(prof).join("xshalink");
        if cand.exists() {
            bin = Some(cand);
            break;
        }
    }
    // Fall back to a recursive scan (profile dir naming can vary).
    if bin.is_none() {
        if let Ok(rd) = std::fs::read_dir(proj.join("target")) {
            for e in rd.flatten() {
                let cand = e.path().join("xshalink");
                if cand.exists() {
                    bin = Some(cand);
                    break;
                }
            }
        }
    }
    let bin = bin.expect("substrate-nonentry-import-link: no executable produced");

    let run = Command::new(&bin).output().expect("run linked executable");
    let code = run.status.code().expect("executable exited via signal");
    assert_eq!(
        code,
        186,
        "expected SHA-256(\"abc\")[0] = 0xba = 186 as exit code; got {code} \
         (stdout: {}, stderr: {})",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr),
    );

    let _ = std::fs::remove_dir_all(&proj);
}

/// Reproducer 05 of a downstream audit.
///
/// `helper = { path = "../lib" }` in `[dependencies]` must add the modules of
/// package `helper` to the build of `app`, so `import helper;` resolves. At the
/// base commit the build reports `Sources: 1 files` and E2003 at the first use.
/// The test is written against the fixed behaviour; the control below shows the
/// harness works (the same module copied into `app/src` builds and exits 0).
#[test]
fn a_path_dependency_module_is_part_of_the_build() {
    let root = common::scratch_dir("repro05");
    let write = |rel: &str, body: &str| {
        let path = root.join(rel);
        std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
        std::fs::write(path, body).expect("write fixture");
    };
    let manifest = |name: &str, deps: &str| {
        format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n\n{deps}[build]\nentry = \"src/main.mind\"\nbackend = \"mlir\"\n"
        )
    };
    let app_main = "import helper;\n\nfn main() -> i64 {\n    helper.add_one(1) - 2\n}\n";
    let helper = "pub fn add_one(x: i64) -> i64 {\n    x + 1\n}\n";
    write(
        "app/Mind.toml",
        &manifest("app", "[dependencies]\nhelper = { path = \"../lib\" }\n\n"),
    );
    write("app/src/main.mind", app_main);
    write("lib/Mind.toml", &manifest("helper", ""));
    write("lib/src/helper.mind", helper);
    write("lib/src/main.mind", "fn main() -> i64 {\n    0\n}\n");
    write("ctl/Mind.toml", &manifest("app", ""));
    write("ctl/src/main.mind", app_main);
    write("ctl/src/helper.mind", helper);
    let run = |dir: &str| {
        let cwd = root.join(dir);
        let lock = Command::new(mindc_bin())
            .arg("lock")
            .current_dir(&cwd)
            .output()
            .expect("lock");
        assert!(
            lock.status.success(),
            "{}",
            String::from_utf8_lossy(&lock.stderr)
        );
        let out = common::run_build_captured(&mindc_bin(), &cwd, &["--no-cache", "--out", "t"]);
        (
            out.status.code(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
            cwd.join("t"),
        )
    };
    let (code, stderr, exe) = run("ctl");
    assert_eq!(
        code,
        Some(0),
        "control (module copied into src/) must build: {stderr}"
    );
    let ran = Command::new(&exe).output().expect("run control");
    assert_eq!(ran.status.code(), Some(0), "control program must exit 0");
    let (code, stderr, exe) = run("app");
    assert_eq!(
        code,
        Some(0),
        "the path dependency module must be built: {stderr}"
    );
    let ran = Command::new(&exe).output().expect("run app");
    assert_eq!(ran.status.code(), Some(0), "app program must exit 0");
}
