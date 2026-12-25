// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A path whose head is a local binding is never read as a member of the
//! module with that name: the binding is refused with `E2730`. A binding with
//! the name of an import stays accepted where no such path is read. A local with
//! the name of an enum or of an invariant wins at the dot.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "local_binding_named_as_import/enums.rs"]
mod enums;
#[path = "local_binding_named_as_import/kept.rs"]
mod kept;
#[path = "local_binding_named_as_import/members.rs"]
mod members;
#[path = "local_binding_named_as_import/refused.rs"]
mod refused;

use enums::{PAYLOAD_NAMED_AS_ENUM, VALUES};
use kept::KEPT;
use members::{KEPT_MEMBERS, REFUSED_MEMBERS};
use refused::REFUSED;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const DEFS: &str = "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n";
const MANIFEST: &str =
    "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n";

type Files = &'static [(&'static str, &'static str)];

fn project(tag: &str, files: Files) -> PathBuf {
    let dir = common::scratch_dir(&format!("local_name_{tag}"));
    std::fs::write(dir.join("Mind.toml"), MANIFEST).expect("write Mind.toml");
    for (name, text) in files {
        std::fs::write(dir.join(name), text).expect("write source");
    }
    dir
}

fn mindc(dir: &Path, args: &[&str]) -> (Output, String) {
    let out = Command::new(common::mindc_bin())
        .args(args)
        .current_dir(dir)
        .output()
        .expect("run mindc");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out, text)
}

const CHECK: [&str; 4] = ["check", "--no-fmt", "--no-lint", "."];

fn build(dir: &Path, backend: &str) -> (Output, String) {
    mindc(
        dir,
        &[
            "build",
            "--backend",
            backend,
            "--release",
            "--emit=binary",
            "--no-cache",
            "--out=x",
        ],
    )
}

#[test]
fn a_path_through_a_local_is_refused_at_the_binding() {
    for (tag, files, place) in REFUSED.iter().chain(REFUSED_MEMBERS) {
        let dir = project(tag, files);
        let (out, text) = mindc(&dir, &CHECK);
        assert!(!out.status.success(), "{tag} was accepted:\n{text}");
        assert!(text.contains("E2730"), "{tag}: other code:\n{text}");
        assert!(text.contains(place), "{tag}: not at {place}:\n{text}");
        for backend in ["mlir", "native"] {
            let (out, text) = build(&dir, backend);
            assert!(!out.status.success(), "{tag} was built on {backend}");
            // A native build of one file refuses the program in its own profile first.
            let named = backend == "mlir" || files.len() > 1;
            assert!(!named || text.contains("E2730"), "{tag} {backend}:\n{text}");
            assert!(!dir.join("x").exists(), "{tag} {backend} left an artifact");
        }
    }
}

#[test]
fn a_single_file_is_refused_by_both_back_ends() {
    let (_, files, _) = REFUSED.iter().find(|c| c.0 == "w29").expect("case w29");
    let dir = project("single", files);
    std::fs::remove_file(dir.join("Mind.toml")).expect("remove Mind.toml");
    for backend in ["mlir", "native"] {
        let (out, text) = mindc(
            &dir,
            &[
                "build",
                "main.mind",
                "--backend",
                backend,
                "--release",
                "--emit=binary",
                "--out=x",
            ],
        );
        assert!(!out.status.success(), "{backend} built it:\n{text}");
        assert!(
            backend == "native" || text.contains("E2730"),
            "{backend}:\n{text}"
        );
        assert!(!dir.join("x").exists(), "{backend} left an artifact");
    }
}

#[test]
fn the_test_runner_refuses_it_too() {
    let dir = project(
        "runner",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, }\nfn main() -> i64 {\n    return 0;\n}\n#[test]\nfn t() {\n    let defs = S2 { K: 7 };\n    assert defs.K == 7;\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
    );
    let (out, text) = mindc(&dir, &["test", "main.mind"]);
    assert!(!out.status.success() && text.contains("E2730"), "{text}");
}

/// Each program passes the check and ends with its status on the MLIR back end.
fn all_run(table: &[(&str, Files, i32)]) {
    let mut built = 0;
    for (tag, files, status) in table {
        let dir = project(tag, files);
        let (out, text) = mindc(&dir, &CHECK);
        assert!(out.status.success(), "{tag} was refused:\n{text}");
        let (out, _) = build(&dir, "mlir");
        if !common::gate::compiled(tag, &out) {
            continue;
        }
        let run = Command::new(dir.join("x")).output().expect("run");
        assert_eq!(run.status.code(), Some(*status), "{tag}");
        built += 1;
    }
    assert!(
        built == 0 || built == table.len(),
        "only {built} programs ran"
    );
}

#[test]
fn a_right_program_beside_such_a_name_keeps_its_value() {
    assert!(KEPT.len() >= 30, "the table lost rows");
    all_run(KEPT);
    all_run(KEPT_MEMBERS);
}

#[test]
fn a_local_wins_over_an_enum_and_an_invariant_at_the_dot() {
    assert!(VALUES.len() >= 22, "the table lost rows");
    all_run(VALUES);
}

#[test]
fn a_payload_named_as_an_enum_is_read_or_refused_by_name() {
    let dir = project("c03", &[("main.mind", PAYLOAD_NAMED_AS_ENUM)]);
    let (out, text) = mindc(&dir, &CHECK);
    assert!(out.status.success(), "{text}");
    let (out, text) = build(&dir, "mlir");
    assert!(!out.status.success() && text.contains("E6009"), "{text}");
    assert!(!dir.join("x").exists(), "the refusal left an artifact");
    let test = format!("{PAYLOAD_NAMED_AS_ENUM}#[test]\nfn t() {{\n    assert main() == 9;\n}}\n");
    std::fs::write(dir.join("main.mind"), test).expect("write the test");
    let (out, text) = mindc(&dir, &["test", "main.mind"]);
    assert!(out.status.success() && text.contains("1 passed"), "{text}");
}

#[test]
fn the_test_runner_reads_the_local_and_not_the_enum() {
    let dir = project(
        "runner_enum",
        &[(
            "main.mind",
            "struct S { A: i64, B: i64, }\nenum E { A, B, }\n#[test]\nfn t() {\n    let E = S { A: 7, B: 3 };\n    assert E.B == 3;\n}\n",
        )],
    );
    let (out, text) = mindc(&dir, &["test", "main.mind"]);
    assert!(out.status.success() && text.contains("1 passed"), "{text}");
}

#[test]
fn the_native_back_end_keeps_the_scalar_programs() {
    for tag in ["r01", "r02", "r03", "r04", "row-mods-036", "row-forms-133"] {
        let (_, files, status) = KEPT.iter().find(|c| c.0 == tag).expect("case");
        let dir = project(&format!("native_{tag}"), files);
        let (out, text) = build(&dir, "native");
        assert!(out.status.success(), "{tag}:\n{text}");
        let run = Command::new(dir.join("x")).output().expect("run");
        assert_eq!(run.status.code(), Some(*status), "{tag}");
    }
}
