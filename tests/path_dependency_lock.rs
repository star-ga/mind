// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `Mind.lock` guards the path dependencies of a build.
//!
//! A build that adds the modules of a path dependency checks `Mind.lock` before
//! it reads any of them, as the help of `mindc lock` says. The native route and the MLIR route resolve their sources
//! in two places, so each case runs on both (MLIR when its tools are installed).
//! Each guard has its own case:
//!
//! 1. no lock: refused with the `mindc lock` fix; locked: builds, exits 42;
//! 2. a dependency source edited after the lock: refused (also over a cached
//!    build); locked again: builds the new program;
//! 3. a dependency added after the lock: refused as stale;
//! 4. the folder rules of a dependency come before the lock check;
//! 5. a manifest with only a git dependency has no path source to lock;
//! 6. three dependencies give one set of bytes on every build;
//! 7. a dependency `Mind.toml` that does not parse is refused;
//! 8. a dependency module keeps its own module name: an enum read across the
//!    two packages in a build and in a single-file compile, and a dependency
//!    module that reads the world is seen by the determinism veto, by the
//!    module name it has in its package;
//! 9. an entry below a name that the lock hash leaves out gets a warning.

#![cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]

mod common;
use common::gate;

const TARGET: &str = "path_dependency_lock";

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use tempfile::TempDir;

fn write(root: &Path, rel: &str, text: &str) {
    let path = root.join(rel);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

fn manifest(name: &str, backend: &str, deps: &str) -> String {
    format!(
        "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n\n{deps}[build]\nentry = \"src/main.mind\"\nbackend = \"{backend}\"\n"
    )
}

const LIB_MAIN: &str = "fn main() -> i64 {\n    0\n}\n";
const HELPER: &str = "pub fn add_one(x: i64) -> i64 {\n    x + 1\n}\n";

/// The program of `app`: the native lane calls a module by bare name.
fn main_for(backend: &str) -> String {
    let call = if backend == "mlir" {
        "helper.add_one"
    } else {
        "add_one"
    };
    format!("import helper;\n\nfn main() -> i64 {{\n    {call}(41)\n}}\n")
}

/// A library package `name` whose one module `name` holds `body`.
fn library(base: &Path, dir: &str, name: &str, backend: &str, body: &str) {
    write(
        base,
        &format!("{dir}/Mind.toml"),
        &manifest(name, backend, ""),
    );
    write(base, &format!("{dir}/src/main.mind"), LIB_MAIN);
    write(base, &format!("{dir}/src/{name}.mind"), body);
}

/// `<base>/lib` (package `helper`) and `<base>/app` that depends on it.
fn two_packages(base: &Path, backend: &str) -> PathBuf {
    package_with_main(base, backend, &main_for(backend))
}

fn package_with_main(base: &Path, backend: &str, main: &str) -> PathBuf {
    library(base, "lib", "helper", backend, HELPER);
    let deps = "[dependencies]\nhelper = { path = \"../lib\" }\n\n";
    write(base, "app/Mind.toml", &manifest("app", backend, deps));
    write(base, "app/src/main.mind", main);
    base.join("app")
}

fn mindc(cwd: &Path, args: &[&str]) -> Output {
    let home = cwd.parent().unwrap().join("home");
    fs::create_dir_all(&home).unwrap();
    Command::new(env!("CARGO_BIN_EXE_mindc"))
        .args(args)
        .current_dir(cwd)
        .env("HOME", &home)
        .env("XDG_CACHE_HOME", home.join(".cache"))
        .env_remove("MINDC_TRUST_DIR")
        .output()
        .expect("spawn mindc")
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn lock(app: &Path) {
    let out = mindc(app, &["lock"]);
    assert!(out.status.success(), "mindc lock: {}", stderr(&out));
}

/// `mindc build` of `app` into `out`; the program's exit code when it built.
fn build(app: &Path, out: &str) -> (Output, Option<i32>) {
    let built = mindc(app, &["build", "--no-cache", "--out", out]);
    let code = built
        .status
        .success()
        .then(|| Command::new(app.join(out)).status().unwrap().code())
        .flatten();
    (built, code)
}

/// A refused build: a non-zero exit (1 on the MLIR route, 3 on the native
/// route), the diagnostic, and no artifact.
fn refused(app: &Path, out: &str) -> String {
    let _ = fs::remove_file(app.join(out));
    let (built, _) = build(app, out);
    let err = stderr(&built);
    assert!(matches!(built.status.code(), Some(1 | 3)), "{err}");
    assert!(!err.contains("panicked"), "{err}");
    assert!(!app.join(out).exists(), "an artifact was written: {err}");
    err
}

/// The routes this host can run: native always, MLIR when its tools exist.
fn backends() -> Vec<&'static str> {
    let mut found = vec!["native"];
    if mlir_tools_present() {
        found.push("mlir");
    }
    found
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

#[test]
fn a_build_with_no_lock_is_refused_and_a_locked_one_builds() {
    for backend in backends() {
        let td = TempDir::new().unwrap();
        let app = two_packages(td.path(), backend);
        let err = refused(&app, "t");
        assert!(err.contains("Mind.lock not found"), "{backend}: {err}");
        assert!(err.contains("mindc lock"), "{backend}: {err}");
        lock(&app);
        let (built, code) = build(&app, "t");
        assert!(built.status.success(), "{backend}: {}", stderr(&built));
        assert_eq!(code, Some(42), "{backend}");
    }
}

#[test]
fn a_dependency_edited_after_the_lock_is_refused_until_it_is_locked_again() {
    for backend in backends() {
        let td = TempDir::new().unwrap();
        let app = two_packages(td.path(), backend);
        lock(&app);
        // A cached build first: the refusal below is not a cache miss.
        let first = mindc(&app, &["build", "--out", "t"]);
        assert!(first.status.success(), "{backend}: {}", stderr(&first));
        let edited = HELPER.replace("x + 1", "x + 7");
        write(td.path(), "lib/src/helper.mind", &edited);
        let err = refused(&app, "t");
        assert!(err.contains("drifted from Mind.lock"), "{backend}: {err}");
        assert!(err.contains("tree_sha256 mismatch"), "{backend}: {err}");
        lock(&app);
        let (built, code) = build(&app, "t");
        assert!(built.status.success(), "{backend}: {}", stderr(&built));
        assert_eq!(code, Some(48), "{backend}");
    }
}

#[test]
fn a_dependency_added_after_the_lock_is_refused_as_stale() {
    for backend in backends() {
        let td = TempDir::new().unwrap();
        let app = two_packages(td.path(), backend);
        lock(&app);
        library(td.path(), "lib2", "extra", backend, HELPER);
        let deps =
            "[dependencies]\nhelper = { path = \"../lib\" }\nextra = { path = \"../lib2\" }\n\n";
        write(&app, "Mind.toml", &manifest("app", backend, deps));
        let err = refused(&app, "t");
        assert!(err.contains("Mind.lock is stale"), "{backend}: {err}");
        assert!(
            err.contains("Missing from Mind.lock: extra"),
            "{backend}: {err}"
        );
    }
}

#[test]
fn the_folder_rules_of_a_dependency_come_before_the_lock_check() {
    for backend in backends() {
        let td = TempDir::new().unwrap();
        let app = two_packages(td.path(), backend);
        // No lock exists. The tree hash reads the dependency, so the owner rule
        // must refuse the folder first.
        let lib = td.path().join("lib");
        fs::set_permissions(&lib, fs::Permissions::from_mode(0o777)).unwrap();
        let err = refused(&app, "t");
        assert!(err.contains("path dependency `helper`"), "{backend}: {err}");
        assert!(err.contains("writable by others"), "{backend}: {err}");
        assert!(!err.contains("Mind.lock"), "{backend}: {err}");
    }
}

#[test]
fn a_manifest_with_only_a_git_dependency_has_no_path_source_to_lock() {
    for backend in backends() {
        let td = TempDir::new().unwrap();
        let app = td.path().join("app");
        let git = "git = \"https://example.invalid/remote.git\", rev = \"0123456789abcdef\"";
        let deps = format!("[dependencies]\nremote = {{ {git} }}\n\n");
        write(&app, "Mind.toml", &manifest("app", backend, &deps));
        write(&app, "src/main.mind", "fn main() -> i64 {\n    7\n}\n");
        let (built, code) = build(&app, "t");
        assert!(built.status.success(), "{backend}: {}", stderr(&built));
        assert_eq!(code, Some(7), "{backend}");
    }
}

/// The tree hash leaves out two names at each depth. A module below one could change
/// after the lock with no drift, so an entry there gets a warning with the reason. The build
/// goes on in this release.
#[test]
fn an_entry_below_a_name_the_lock_hash_leaves_out_gets_a_warning() {
    for backend in backends() {
        for folder in [".mind_tree_sha256", "a/.git/x"] {
            let td = TempDir::new().unwrap();
            let app = two_packages(td.path(), backend);
            let lib = manifest("helper", backend, "")
                .replace("src/main.mind", &format!("{folder}/main.mind"));
            write(td.path(), "lib/Mind.toml", &lib);
            write(td.path(), &format!("lib/{folder}/main.mind"), LIB_MAIN);
            write(td.path(), &format!("lib/{folder}/helper.mind"), HELPER);
            lock(&app);
            let (built, code) = build(&app, "t");
            let err = stderr(&built);
            assert!(
                err.contains("deps.entry_not_hashed")
                    && err.contains("the hash of Mind.lock leaves out"),
                "{backend}: {err}"
            );
            assert_eq!(code, Some(42), "{backend}: {err}");
        }
        // Control: the same layout below a hidden name that the hash reads builds.
        let td = TempDir::new().unwrap();
        let app = two_packages(td.path(), backend);
        let lib = manifest("helper", backend, "").replace("src/main.mind", ".kept/main.mind");
        write(td.path(), "lib/Mind.toml", &lib);
        write(td.path(), "lib/.kept/main.mind", LIB_MAIN);
        write(td.path(), "lib/.kept/helper.mind", HELPER);
        lock(&app);
        let (built, code) = build(&app, "t");
        assert!(built.status.success(), "{backend}: {}", stderr(&built));
        assert!(!stderr(&built).contains("entry_not_hashed"), "{backend}");
        assert_eq!(code, Some(42), "{backend}");
    }
}

#[test]
fn three_path_dependencies_build_the_same_bytes_on_every_build() {
    for backend in ["native", "mlir"] {
        if backend == "mlir" && !mlir_tools_present() {
            continue;
        }
        let td = TempDir::new().unwrap();
        let call = |m: &str| match backend {
            "mlir" => format!("{m}.{m}_add"),
            _ => format!("{m}_add"),
        };
        let main = format!(
            "import aaa;\nimport helper;\nimport zeta;\n\nfn main() -> i64 {{\n    let x = {}(36);\n    let y = {}(x);\n    {}(y)\n}}\n",
            call("zeta"),
            call("aaa"),
            call("helper")
        );
        let app = td.path().join("app");
        let mut deps = String::from("[dependencies]\n");
        for (name, step) in [("aaa", 2), ("helper", 1), ("zeta", 3)] {
            let body = format!("pub fn {name}_add(x: i64) -> i64 {{\n    x + {step}\n}}\n");
            library(td.path(), name, name, backend, &body);
            deps.push_str(&format!("{name} = {{ path = \"../{name}\" }}\n"));
        }
        write(
            &app,
            "Mind.toml",
            &manifest("app", backend, &format!("{deps}\n")),
        );
        write(&app, "src/main.mind", &main);
        lock(&app);
        let mut bytes = Vec::new();
        for i in 0..4 {
            let (built, code) = build(&app, &format!("t{i}"));
            assert!(built.status.success(), "{backend}: {}", stderr(&built));
            assert_eq!(code, Some(42), "{backend}");
            bytes.push(fs::read(app.join(format!("t{i}"))).unwrap());
        }
        assert!(
            bytes.iter().all(|b| *b == bytes[0]),
            "{backend}: bytes differ"
        );
    }
}

#[test]
fn a_dependency_manifest_that_does_not_parse_is_refused() {
    for backend in backends() {
        let td = TempDir::new().unwrap();
        let app = two_packages(td.path(), backend);
        write(td.path(), "lib/Mind.toml", "this is = = not toml\n");
        lock(&app);
        let err = refused(&app, "t");
        assert!(err.contains("path dependency `helper`"), "{backend}: {err}");
        assert!(err.contains("lib/Mind.toml"), "{backend}: {err}");
        assert!(err.contains("parse error"), "{backend}: {err}");
    }
}

const KINDS: &str = "pub enum TokKind { Plus, Minus, Eof }\npub fn tag() -> i64 {\n    let t = TokKind.Minus\n    match t {\n        TokKind.Plus => 1,\n        TokKind.Minus => 2,\n        TokKind.Eof => 3,\n    }\n}\n";
const KINDS_MAIN: &str = "import kinds;\n\nfn main() -> i64 {\n    let t = TokKind.Eof\n    match t {\n        TokKind.Plus => 1,\n        TokKind.Minus => 2,\n        TokKind.Eof => 3 + kinds.tag() * 10,\n    }\n}\n";

/// An enum of a dependency module, read in the root package: the module name of
/// the dependency file is `kinds`, not a path below the root package.
fn enum_packages(base: &Path) -> PathBuf {
    let app = package_with_main(base, "mlir", KINDS_MAIN);
    library(base, "lib", "kinds", "mlir", KINDS);
    let _ = fs::remove_file(base.join("lib/src/helper.mind"));
    lock(&app);
    app
}

#[test]
fn an_enum_of_a_dependency_module_is_read_by_its_module_name_in_a_build() {
    if !mlir_tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    let app = enum_packages(td.path());
    let (built, code) = build(&app, "t");
    assert!(built.status.success(), "{}", stderr(&built));
    assert_eq!(code, Some(23));
}

#[test]
fn an_enum_of_a_dependency_module_is_read_by_its_module_name_in_a_single_file_compile() {
    let td = TempDir::new().unwrap();
    let app = enum_packages(td.path());
    let out = mindc(&app, &["src/main.mind", "--emit-mlir"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("func.func private @tag"), "{text}");
}

const WORLD: &str =
    "import std.entropy;\n\npub fn g(p: i64) -> i64 {\n    entropy.entropy_fill(p, 8)\n}\n";
const WORLD_MAIN: &str = "import w;\n\npub fn f(p: i64) -> i64 {\n    w.g(p)\n}\n";

/// `mindc src/main.mind --emit-shared`, with no `--allow-nondeterministic`.
fn emit_shared(app: &Path) -> (bool, String) {
    let out = app.parent().unwrap().join("world.so");
    let args = ["src/main.mind", "--emit-shared", out.to_str().unwrap()];
    let run = mindc(app, &args);
    (run.status.success(), stderr(&run))
}

#[test]
fn a_dependency_module_that_reads_the_world_is_vetoed_in_a_single_file_compile() {
    if !mlir_tools_present() {
        return;
    }
    // Control: the same module in the root package is refused by name.
    let control = TempDir::new().unwrap();
    let app = control.path().join("app");
    write(&app, "Mind.toml", &manifest("app", "mlir", ""));
    write(&app, "src/main.mind", WORLD_MAIN);
    write(&app, "src/w.mind", WORLD);
    let (ok, err) = emit_shared(&app);
    assert!(!ok && err.contains("entropy_fill"), "control: {err}");
    // The module sits in the dependency: the veto still sees it.
    let td = TempDir::new().unwrap();
    let app = package_with_main(td.path(), "mlir", WORLD_MAIN);
    library(td.path(), "lib", "w", "mlir", WORLD);
    lock(&app);
    let (ok, err) = emit_shared(&app);
    assert!(!ok, "a world-reading dependency module was admitted");
    assert!(err.contains("entropy_fill"), "{err}");
    // The module is named by its own module path, not by a path below the root.
    assert!(err.contains("called by `crate.w::g`"), "{err}");
}
