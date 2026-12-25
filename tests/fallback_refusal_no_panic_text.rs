// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A fallback module that does not type-check must not print a Rust panic.
//!
//! `try_emit_mic` lowers the module of a runtime-JIT fallback for a best-effort
//! IR. Lowering records its refusals as a `panic!` when no sink is armed, and
//! `catch_unwind` swallowed the unwind but not the default hook text, so the
//! user saw `thread 'main' panicked at src/type_checker/lowering_refusals.rs`
//! above the real diagnostic. The refusal must be read as a refusal.
//!
//! A module that the compiler refuses is not lowered again, so it embeds no IR and no
//! lowering can panic on it. The other direction is pinned too: a module that passes the
//! check and takes the fallback for the host still embeds its MIC IR (`MIND_IR_main`).
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports"
//!                   --test fallback_refusal_no_panic_text`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::fs;
use std::process::Command;

/// `missing` does not exist, so both operands of `!=` have an unknown type and
/// lowering refuses with E2038 (`string_equality_operand`).
const MAIN: &str = "fn same(a: i64, b: i64) -> i64 {\n    \
    if missing(a) != missing(b) { return 0; }\n    1\n}\n\n\
    fn main() -> i64 {\n    same(1, 2)\n}\n";

const MANIFEST: &str = "[package]\nname = \"repro-e2038\"\nversion = \"0.1.0\"\n\n\
    [build]\nentry = \"src/main.mind\"\nbackend = \"mlir\"\n";

/// `missing` does not exist, so the module fails type-check (E2003) and takes
/// the embedded fallback, but lowering records NO refusal for it.
const MAIN_UNCHECKED: &str = "fn main() -> i64 {\n    return missing(1);\n}\n";

/// A refused module with a trait: its lowering, without the desugaring, has no arm for it.
const MAIN_UNCHECKED_TRAIT: &str = "struct U { f: i64 }\ntrait T { fn get(self) -> i64 }\n\
    impl T for U { fn get(self) -> i64 { return self.f; } }\n\
    fn main() -> i64 {\n    let u = U { f: 3 };\n    return u.get(1);\n}\n";

/// The check passes, the lowering of the compile refuses: a static call through a trait impl.
const MAIN_UNLOWERED: &str = "struct P { v: i64 }\ntrait N { fn new(v: i64) -> P }\n\
    impl N for P { fn new(v: i64) -> P { return P { v: v }; } }\n\
    fn main() -> i64 {\n    let p = P.new(4);\n    return p.v;\n}\n";

/// A module that passes the check.
const MAIN_CHECKED: &str = "fn main() -> i64 {\n    return 4;\n}\n";

/// Build `main` as a project; return the build result and the bytes of
/// `target/obj/main.o` (None when no object was written).
fn build_project(main: &str, env: &[(&str, &str)]) -> (std::process::Output, Option<Vec<u8>>) {
    let mindc = common::require_mindc();
    let temp = tempfile::tempdir().expect("scratch");
    let root = temp.path();
    fs::create_dir_all(root.join("src")).expect("src dir");
    fs::write(root.join("Mind.toml"), MANIFEST).expect("manifest");
    fs::write(root.join("src/main.mind"), main).expect("source");

    let out = Command::new(&mindc)
        .current_dir(root)
        .args(["build", "--no-cache", "--out", "t"])
        .envs(env.iter().copied())
        .output()
        .expect("run mindc build");
    let obj = fs::read(root.join("target/obj/main.o")).ok();
    (out, obj)
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn refused_fallback_module_prints_no_panic_text_and_names_the_file() {
    let (out, obj) = build_project(MAIN, &[]);
    let stderr = String::from_utf8_lossy(&out.stderr);

    // Positive controls first: the build really ran, refused (rc 1, not the 101
    // of an abort), and said why. Without them "no panic text" proves only that
    // nothing was printed.
    assert_eq!(
        out.status.code(),
        Some(1),
        "a refused fallback must exit 1, stderr:\n{stderr}"
    );
    assert!(
        stderr.contains("src/main.mind") && stderr.contains("not natively compiled"),
        "a diagnostic must name the refused file, stderr:\n{stderr}"
    );
    assert!(
        stderr.contains("E5005"),
        "the link refusal must still be reported, stderr:\n{stderr}"
    );

    // The defect: the caught panic text of lowering_refusals.rs.
    assert!(
        !stderr.contains("panicked at"),
        "a refused fallback module printed a Rust panic, stderr:\n{stderr}"
    );

    // A refusal keeps its IR out of the object: the object exists (so "absent"
    // means something) and holds the source-embedding path only.
    let obj = obj.expect("the fallback object must be written");
    assert!(
        !contains(&obj, b"MIND_IR_main"),
        "a refused module must not embed MIC IR"
    );
}

#[test]
fn a_refused_module_is_not_lowered() {
    for (main, code) in [
        (MAIN_UNCHECKED, "E2003"),
        (MAIN_UNCHECKED_TRAIT, "E2005"),
        (MAIN_UNLOWERED, "E6009"),
    ] {
        let (out, obj) = build_project(main, &[]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "stderr:\n{stderr}");
        assert!(
            stderr.contains("src/main.mind") && stderr.contains(code) && stderr.contains("E5005"),
            "the diagnostics of the refusal stay, stderr:\n{stderr}"
        );
        assert!(!stderr.contains("panicked at"), "stderr:\n{stderr}");
        let obj = obj.expect("the fallback object must be written");
        assert!(!contains(&obj, b"MIND_IR_main"), "{code}: no IR to embed");
    }
}

#[test]
fn a_checked_module_still_embeds_its_mic_ir_in_the_fallback() {
    // No `mlir-opt`: the module passes the check and takes the fallback for the host.
    let (out, obj) = build_project(MAIN_CHECKED, &[("MLIR_OPT", "/nonexistent/mlir-opt")]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "stderr:\n{stderr}");
    assert!(stderr.contains("E5004"), "stderr:\n{stderr}");
    let obj = obj.expect("the fallback object must be written");
    assert!(
        contains(&obj, b"MIND_IR_main"),
        "a module that passed the check must still embed its MIC IR"
    );
}
