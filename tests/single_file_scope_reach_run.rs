// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the project scope of one file reaches.
//!
//! A read of the machine is refused also from a method, from an instance of a generic function
//! and from a constant: the lowered code holds those under names that the source does not have.
//! A project source for a `std` module takes its place in `mindc test` as in the executable.
//! A `pub import` passes the names on. A function of the entry is not the function with the
//! same name in an imported module.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::assert_both;
use common::{gate, require_mindc, scratch_dir};

use std::path::{Path, PathBuf};
use std::process::Command;

const MANIFEST: &str =
    "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n";

fn project(name: &str, manifest: &str, files: &[(&str, &str)]) -> PathBuf {
    let dir = scratch_dir("single_file_scope_reach").join(name);
    std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
    std::fs::write(dir.join("Mind.toml"), manifest).expect("write manifest");
    for (file, text) in files {
        let path = dir.join(file);
        std::fs::create_dir_all(path.parent().expect("a folder")).expect("source folder");
        std::fs::write(path, text).expect("write source");
    }
    dir
}

fn mindc(dir: &Path, args: &[&str]) -> (bool, String) {
    let out = Command::new(require_mindc())
        .args(args)
        .current_dir(dir)
        .output()
        .expect("spawn mindc");
    let mut log = String::from_utf8_lossy(&out.stdout).into_owned();
    log.push_str(&String::from_utf8_lossy(&out.stderr));
    (out.status.success(), log)
}

const CALL_G: &str = "import w;\n\npub fn f(p: i64) -> i64 {\n    w.g(p)\n}\n";

/// `(name, main, w, the function that reads the machine)`.
const WORLD: &[(&str, &str, &str, &str)] = &[
    (
        "method",
        CALL_G,
        "trait Probe {\n    fn mask(self) -> i64\n}\n\nstruct Cpu {\n    base: i64,\n}\n\n\
         impl Probe for Cpu {\n    fn mask(self) -> i64 {\n        \
         cpu_affinity_mask() + self.base\n    }\n}\n\npub fn g(p: i64) -> i64 {\n    \
         let c: Cpu = Cpu { base: p };\n    c.mask()\n}\n",
        "cpu_affinity_mask",
    ),
    (
        "generic",
        CALL_G,
        "fn tag<T>(x: T) -> i64 {\n    cpu_affinity_mask()\n}\n\n\
         pub fn g(p: i64) -> i64 {\n    tag(p) + p\n}\n",
        "cpu_affinity_mask",
    ),
    (
        "constant",
        "import w;\n\npub fn f(p: i64) -> i64 {\n    w.CPUS + p\n}\n",
        "pub const CPUS: i64 = cpu_affinity_mask();\n",
        "cpu_affinity_mask",
    ),
];

#[test]
fn a_read_of_the_machine_under_a_lowered_name_is_refused() {
    for (name, main, w, offender) in WORLD {
        let files = [("main.mind", *main), ("w.mind", *w)];
        let dir = project(name, MANIFEST, &files);
        let (ok, log) = mindc(&dir, &["main.mind", "--emit-evidence", "x.ev"]);
        assert!(!ok, "{name}: must be refused\n{log}");
        assert!(log.contains("error[determinism]"), "{name}\n{log}");
        assert!(log.contains(offender), "{name}: names {offender}\n{log}");
        let allow = [
            "main.mind",
            "--allow-nondeterministic",
            "--emit-evidence",
            "y.ev",
        ];
        let (ok, log) = mindc(&dir, &allow);
        assert!(ok, "{name}: allowed\n{log}");
        let (ok, log) = mindc(&dir, &["verify", "--require-deterministic", "y.ev"]);
        assert!(!ok, "{name}: the label is nondeterministic\n{log}");
    }
}

/// The same shapes without the read are emitted, and so is a function of the entry named like a
/// function of an imported module that reads the clock. The method holds a struct in memory,
/// which has its own rule for the label, so its label is not asked.
#[test]
fn pure_code_under_a_lowered_name_stays_deterministic() {
    let pure = [
        (
            "pure-method",
            CALL_G,
            "trait Probe {\n    fn mask(self) -> i64\n}\n\nstruct Cpu {\n    base: i64,\n}\n\n\
             impl Probe for Cpu {\n    fn mask(self) -> i64 {\n        self.base + 1\n    }\n}\n\n\
             pub fn g(p: i64) -> i64 {\n    let c: Cpu = Cpu { base: p };\n    c.mask()\n}\n",
        ),
        (
            "pure-generic",
            CALL_G,
            "fn tag<T>(x: T) -> i64 {\n    7\n}\n\npub fn g(p: i64) -> i64 {\n    tag(p) + p\n}\n",
        ),
        (
            "own-tick",
            "import w;\n\nfn tick() -> i64 {\n    1\n}\n\npub fn f(p: i64) -> i64 {\n    \
             tick() + w.width() + p\n}\n",
            "import std.time;\n\npub fn tick() -> i64 {\n    time.now_ns()\n}\n\n\
             pub fn width() -> i64 {\n    8\n}\n",
        ),
    ];
    for (name, main, w) in pure {
        let dir = project(name, MANIFEST, &[("main.mind", main), ("w.mind", w)]);
        let (ok, log) = mindc(&dir, &["main.mind", "--emit-evidence", "x.ev"]);
        assert!(ok, "{name}: must be emitted\n{log}");
        if name != "pure-method" {
            let (ok, log) = mindc(&dir, &["verify", "--require-deterministic", "x.ev"]);
            assert!(ok, "{name}: the label is deterministic\n{log}");
        }
    }
}

/// A project source for a `std` module is the module that `mindc test` runs.
#[test]
fn a_project_source_takes_the_place_of_the_std_module() {
    let manifest = format!(
        "{MANIFEST}\n[targets.cpu]\nbackend = \"cpu\"\n\
         sources = [\"main.mind\", \"std/regex.mind\"]\n"
    );
    for (name, call) in [
        ("own-std-qualified", "regex.rx_kind_match()"),
        ("own-std-bare", "rx_kind_match()"),
    ] {
        let main = format!(
            "import std.regex;\n\nfn main() -> i64 {{\n    return {call};\n}}\n\n\
             #[test]\nfn own() {{\n    assert {call} == 7;\n}}\n"
        );
        let own = "pub fn rx_kind_match() -> i64 {\n    return 7;\n}\n";
        let files = [("main.mind", main.as_str()), ("std/regex.mind", own)];
        let dir = project(name, &manifest, &files);
        let (ok, log) = mindc(&dir, &["test", "main.mind"]);
        assert!(ok, "{name}: the test sees the project source\n{log}");
        let exe = dir.join("p.bin");
        let out = Command::new(require_mindc())
            .args(["build", "--backend", "mlir", "--emit=binary", "--no-cache"])
            .arg(format!("--out={}", exe.display()))
            .current_dir(&dir)
            .output()
            .expect("spawn mindc build");
        if gate::compiled(&format!("single_file_scope_reach::{name}"), &out) {
            let ran = Command::new(&exe).output().expect("run the executable");
            assert_eq!(ran.status.code(), Some(7), "{name}");
        }
    }
}

#[test]
fn a_public_import_passes_the_names_on() {
    assert_both(
        "public-import",
        "import facade;\n\nfn score() -> i64 {\n    return width() + one();\n}\n",
        &[
            (
                "facade",
                "pub import clock;\n\npub fn one() -> i64 {\n    return 1;\n}\n",
            ),
            ("clock", "pub fn width() -> i64 {\n    return 8;\n}\n"),
        ],
        9,
    );
}
