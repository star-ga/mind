// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Slice arguments spelled as an explicit borrow: `lap1(&f, &mut out, n)`.
//!
//! Lowering reads `&x` and `&mut x` as `x` itself (`Node::Ref` lowers its inner
//! expression), so `&f` of an `array<T>` binding is the same Vec-layout handle
//! that the bare spelling `f` passes. The slice provenance check gives the
//! borrow the proof of the bare spelling, in one file and across modules alike,
//! whatever the element spelling (`i32`, an imported alias
//! `fixed_point.Q16_16`, or a `use`d alias `Q16_16`). The 0.10.6 check proved
//! only the bare spelling and refused every borrow with E2032.
//!
//! The bare-argument control shows that the cross-module alias proof holds:
//! the same programs with `f, out` pass. The borrows that break the proof stay
//! refused; `slice_borrow_refusal_run.rs` holds those cases.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
mod native_bridge_support;
mod slice_borrow_support;

use common::gate;
use native_bridge_support::Project;
use slice_borrow_support::{
    FIXED_POINT_SRC, check, combined, manifest, mindc, one_file, project, repro_main,
    stencil_module, write,
};
use std::process::{Command, Output};
use tempfile::TempDir;

const TARGET: &str = "slice_borrow_argument_run";

/// The result read back from `out`; every element has its own weight.
const SCORE: &str =
    "100 + (out[0] as i64) + 2 * (out[1] as i64) + 3 * (out[2] as i64) + 4 * (out[3] as i64)";

/// The input of the run cases and the score the stencil must give for it.
const RUN_INPUT: [i64; 4] = [2, 5, 1, 7];

fn reference_score(f: [i64; 4]) -> i64 {
    let at = |i: i64| f[i.clamp(0, 3) as usize];
    (0..4i64).fold(100, |acc, i| {
        acc + (i + 1) * (at(i - 1) + at(i + 1) - 2 * at(i))
    })
}

/// The two spellings of the element type: `array<fixed_point.Q16_16>`, and
/// `use fixed_point.Q16_16` with `array<Q16_16>`.
const SHAPES: [(&str, &str, &str); 2] = [
    ("qualified", "", "fixed_point.Q16_16"),
    ("used", "use fixed_point.Q16_16\n", "Q16_16"),
];

/// The entry of the run cases: literal buffers, so the build links.
fn run_main(args: &str) -> String {
    let [a, b, c, d] = RUN_INPUT;
    format!(
        "import fixed_point;\nimport stencil;\n\nfn main() -> i64 {{\n    let mut f: array<fixed_point.Q16_16> = [{a}, {b}, {c}, {d}];\n    let mut out: array<fixed_point.Q16_16> = [0, 0, 0, 0];\n    stencil.lap1({args}, 4);\n    return {SCORE};\n}}\n"
    )
}

/// Every `(label, output)` whose check did not pass, as one report.
fn refused(cases: Vec<(String, Output)>) -> Vec<String> {
    cases
        .into_iter()
        .filter(|(_, out)| !out.status.success())
        .map(|(label, out)| format!("{label}:\n{}", combined(&out)))
        .collect()
}

#[test]
fn explicit_borrows_of_imported_alias_arrays_pass_the_slice_check() {
    let mut cases = Vec::new();
    for (label, header, element) in SHAPES {
        let td = TempDir::new().expect("tempdir");
        project(td.path(), &repro_main(header, element, "&f, &mut out"));
        cases.push((label.to_string(), check(td.path(), "src/main.mind")));
    }
    let failures = refused(cases);
    assert!(
        failures.is_empty(),
        "valid borrows refused:\n{}",
        failures.join("\n")
    );
}

#[test]
fn bare_arguments_of_imported_alias_arrays_pass_the_slice_check() {
    let mut cases = Vec::new();
    for (label, header, element) in SHAPES {
        let td = TempDir::new().expect("tempdir");
        project(td.path(), &repro_main(header, element, "f, out"));
        cases.push((label.to_string(), check(td.path(), "src/main.mind")));
    }
    let failures = refused(cases);
    assert!(
        failures.is_empty(),
        "bare arguments refused:\n{}",
        failures.join("\n")
    );
}

/// The reproducer's layout: `fixed_point` and `stencil` come from a package
/// that the entry package names as a path dependency. The bare spelling runs
/// beside the borrow as the control of the same fixture.
#[test]
fn explicit_borrows_through_a_path_dependency_pass_the_slice_check() {
    let mut cases = Vec::new();
    for (label, header, element) in SHAPES {
        for args in ["f, out", "&f, &mut out"] {
            let td = TempDir::new().expect("tempdir");
            let (lib, app) = (td.path().join("lib"), td.path().join("app"));
            write(&lib, "Mind.toml", &manifest("fixedlib", ""));
            write(&lib, "src/main.mind", "fn main() -> i64 {\n    0\n}\n");
            write(&lib, "src/fixed_point.mind", FIXED_POINT_SRC);
            write(&lib, "src/stencil.mind", &stencil_module());
            let deps = "[dependencies]\nfixedlib = { path = \"../lib\" }\n\n";
            write(&app, "Mind.toml", &manifest("lpapp", deps));
            write(&app, "src/main.mind", &repro_main(header, element, args));
            let locked = mindc(&app, &["lock"]);
            assert!(locked.status.success(), "lock: {}", combined(&locked));
            cases.push((format!("{label} `{args}`"), check(&app, "src/main.mind")));
        }
    }
    let failures = refused(cases);
    assert!(
        failures.is_empty(),
        "valid borrows refused:\n{}",
        failures.join("\n")
    );
}

#[test]
fn explicit_borrows_in_one_file_pass_the_slice_check() {
    let td = TempDir::new().expect("tempdir");
    write(
        td.path(),
        "one.mind",
        &one_file("    f[1] = 65536;\n    lap1(&f, &mut out, 4);\n"),
    );
    let out = check(td.path(), "one.mind");
    assert!(
        out.status.success(),
        "valid borrows refused:\n{}",
        combined(&out)
    );
}

/// `&f` is `f`: both spellings build on MLIR and give the reference score.
#[test]
fn explicit_borrows_run_like_bare_arguments_on_mlir() {
    if !mlir_tools_present() {
        return;
    }
    let want = reference_score(RUN_INPUT);
    let mut report = Vec::new();
    for args in ["f, out", "&f, &mut out"] {
        let td = TempDir::new().expect("tempdir");
        project(td.path(), &run_main(args));
        let built = mindc(td.path(), &["build", "--no-cache", "--out", "t"]);
        let code = built
            .status
            .success()
            .then(|| {
                Command::new(td.path().join("t"))
                    .status()
                    .expect("run")
                    .code()
            })
            .flatten();
        if code != Some(want as i32) {
            report.push(format!(
                "`{args}`: exit {code:?}, want {want}\n{}",
                combined(&built)
            ));
        }
    }
    assert!(report.is_empty(), "{}", report.join("\n"));
}

/// The native backend meets `&f` exactly as it meets `f`: the same exit code
/// and the same refusal keys, or the same result when both build. Measured at
/// a5e56a2fe: `f` stops at the owner rule for the imported alias
/// (`scope.owner_sensitive_imported_body`), `&f` at the type check before it.
#[test]
fn explicit_borrows_meet_the_native_backend_like_bare_arguments() {
    let outcome = |args: &str| {
        let p = Project::new("borrownative");
        p.write("src/fixed_point.mind", FIXED_POINT_SRC);
        p.write("src/stencil.mind", &stencil_module());
        p.write("src/main.mind", &run_main(args));
        let (code, err, artifact) = p.build_native("src/main.mind");
        let ran = artifact
            .filter(|_| code == 0)
            .map(|b| native_bridge_support::run(&b));
        (code, refusal_keys(&err), ran, err)
    };
    let bare = outcome("f, out");
    let borrow = outcome("&f, &mut out");
    assert!(
        !borrow.3.contains("not a proven compatible")
            && (bare.0, &bare.1, bare.2) == (borrow.0, &borrow.1, borrow.2),
        "bare: code {} keys {:?} ran {:?}\n{}\nborrow: code {} keys {:?} ran {:?}\n{}",
        bare.0,
        bare.1,
        bare.2,
        bare.3,
        borrow.0,
        borrow.1,
        borrow.2,
        borrow.3
    );
}

/// The `lane.*`, `scope.*`, `closure.*` and `native.*` keys a refusal names.
fn refusal_keys(stderr: &str) -> Vec<String> {
    let mut keys: Vec<String> = stderr
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.'))
        .filter(|w| {
            ["lane.", "scope.", "closure.", "native."]
                .iter()
                .any(|p| w.starts_with(p) && w.len() > p.len())
        })
        .map(|w| w.trim_end_matches('.').to_string())
        .collect();
    keys.sort();
    keys.dedup();
    keys
}

fn mlir_tools_present() -> bool {
    let on_path = |tool: &str| {
        std::env::var_os("PATH")
            .is_some_and(|paths| std::env::split_paths(&paths).any(|dir| dir.join(tool).is_file()))
    };
    let ok = ["mlir-opt", "mlir-translate", "clang"]
        .iter()
        .all(|t| on_path(t));
    if !ok {
        gate::skipped(TARGET, "MLIR tools are not installed");
    }
    ok
}
