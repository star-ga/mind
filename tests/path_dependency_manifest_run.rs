// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The `Mind.toml` of a path dependency is read one time, in each form that TOML allows. A second
//! reader that did not take a form saw no `[dependencies]` there, and the build took a module of
//! the project in the place of the one that the dependency means.

#![cfg(all(unix, feature = "std-surface", feature = "cross-module-imports"))]

mod common;

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

const PACKAGE: &str = "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n";
const BUILD: &str = "[build]\nentry = \"src/main.mind\"\n";
/// TOML allows the key of `[x]` behind the deeper table `[x.a.b]`.
const MOVED: &str = "\n[x.a.b]\nk = 1\n\n[x]\na.c = 1\n";

fn project(base: &Path, form: &str, declared: bool) {
    let limits = if declared {
        "limits = { path = \"../limits\" }\n"
    } else {
        ""
    };
    let app = format!("{PACKAGE}[dependencies]\nlib = {{ path = \"../lib\" }}\n{limits}\n{BUILD}");
    let lib =
        format!("{PACKAGE}[dependencies]\nlimits = {{ path = \"../limits\" }}\n\n{BUILD}{form}");
    let cap = |n: i64| format!("pub fn cap() -> i64 {{\n    return {n};\n}}\n");
    let mut files = vec![
        ("app/Mind.toml", app),
        (
            "app/src/main.mind",
            "import helper;\n\nfn main() -> i64 {\n    return top();\n}\n".to_string(),
        ),
        ("lib/Mind.toml", lib),
        (
            "lib/src/main.mind",
            "pub fn lib_main() -> i64 {\n    return 0;\n}\n".to_string(),
        ),
        (
            "lib/src/helper.mind",
            "import limits;\n\npub fn top() -> i64 {\n    return cap();\n}\n".to_string(),
        ),
        ("limits/Mind.toml", format!("{PACKAGE}{BUILD}")),
        (
            "limits/src/main.mind",
            "pub fn low() -> i64 {\n    return 0;\n}\n".to_string(),
        ),
        ("limits/src/limits.mind", cap(6)),
    ];
    if !declared {
        files.push(("app/src/limits.mind", cap(77)));
    }
    for (rel, text) in files {
        let path = base.join(rel);
        fs::create_dir_all(path.parent().expect("a folder")).expect("folder");
        fs::write(path, text).expect("write");
    }
    fs::create_dir_all(base.join("home")).expect("home");
}

fn mindc(base: &Path, args: &[&str]) -> (Output, String) {
    let out = Command::new(common::mindc_bin())
        .args(args)
        .current_dir(base.join("app"))
        .env("HOME", base.join("home"))
        .env("XDG_CACHE_HOME", base.join("home/.cache"))
        .env_remove("MINDC_TRUST_DIR")
        .output()
        .expect("spawn mindc");
    let text = [out.stdout.as_slice(), out.stderr.as_slice()].concat();
    (out, String::from_utf8_lossy(&text).into_owned())
}

#[test]
fn a_dependency_in_an_allowed_form_keeps_its_own_dependencies() {
    for form in ["", MOVED] {
        let dir = tempfile::TempDir::new().expect("tempdir");
        project(dir.path(), form, false);
        let (locked, text) = mindc(dir.path(), &["lock"]);
        assert!(locked.status.success(), "{form:?}: {text}");
        for backend in ["mlir", "native"] {
            let args = ["build", "--backend", backend, "--no-cache", "--out", "t"];
            let (out, text) = mindc(dir.path(), &args);
            assert!(!out.status.success(), "{form:?}, {backend}: {text}");
            assert!(!dir.path().join("app/t").exists(), "{form:?}, {backend}");
            for word in ["`limits`", "Mind.toml", "`lib`"] {
                assert!(text.contains(word), "{form:?}, {backend}, {word}: {text}");
            }
        }
    }
}

/// The twin: the project declares the package too, and has no module of that name.
#[test]
#[cfg(feature = "mlir-build")]
fn a_dependency_in_an_allowed_form_builds() {
    let dir = tempfile::TempDir::new().expect("tempdir");
    project(dir.path(), MOVED, true);
    mindc(dir.path(), &["lock"]);
    let args = ["build", "--backend", "mlir", "--no-cache", "--out", "t"];
    let (out, text) = mindc(dir.path(), &args);
    if common::gate::compiled("path_dependency_manifest_run", &out) {
        let ran = Command::new(dir.path().join("app/t")).status();
        assert_eq!(ran.expect("run").code(), Some(6), "{text}");
    }
}
