// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The path rules of `mindc_build_path_confinement`, on the MLIR route.
//!
//! A build never publishes through a link and never writes outside the project:
//! the output name, the target folders and the cache files of the MLIR route.
//! The cases need the MLIR tools and the `mlir-build` feature; the tools route
//! their absence through `common::gate` (fail-closed under `MIND_BENCH_REQUIRE=1`),
//! a counted `ran=0`, never a silent pass.

#![cfg(all(unix, feature = "mlir-build"))]

mod common;
use common::gate;

const TARGET: &str = "mindc_build_path_confinement_mlir";

use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use tempfile::TempDir;

const MAIN7: &str = "fn main() -> i64 { return 7; }\n";

fn mindc() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_mindc"))
}

fn manifest(name: &str, build_lines: &str) -> String {
    format!(
        "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\n{build_lines}\n"
    )
}

/// A project root `<scratch>/<dir>` with `src/main.mind` and the given manifest.
fn project(scratch: &Path, dir: &str, manifest_text: &str) -> PathBuf {
    let root = scratch.join(dir);
    fs::create_dir_all(root.join("src")).unwrap();
    fs::write(root.join("Mind.toml"), manifest_text).unwrap();
    fs::write(root.join("src/main.mind"), MAIN7).unwrap();
    root
}

fn run_in(cwd: &Path, home: &Path, args: &[&str], env: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(mindc());
    cmd.args(args)
        .current_dir(cwd)
        .env("HOME", home)
        .env("XDG_CACHE_HOME", home.join(".cache"))
        .env_remove("MINDC_TRUST_DIR");
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd.output().expect("spawn mindc")
}

fn build(root: &Path, home: &Path) -> Output {
    run_in(root, home, &["build"], &[])
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// (bytes, mode, size) of a file: what "the outside file is unchanged" means.
fn snapshot(path: &Path) -> (Vec<u8>, u32, u64) {
    let md = fs::metadata(path).unwrap();
    (fs::read(path).unwrap(), md.mode() & 0o7777, md.len())
}

fn foreign_file(scratch: &Path, rel: &str) -> PathBuf {
    let path = scratch.join(rel);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, "ORIGINAL CONTENT\n").unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    path
}

/// One refusal line that names the key, rc != 0, and nothing but that line.
fn assert_refused_naming(out: &Output, needle: &str) {
    let err = stderr(out);
    assert_ne!(out.status.code(), Some(0), "build must fail: {err}");
    assert!(
        err.contains(needle),
        "stderr must name `{needle}`; got:\n{err}"
    );
    let error_lines = err.lines().filter(|l| l.starts_with("error")).count();
    assert_eq!(error_lines, 1, "exactly one error line expected:\n{err}");
}

/// The MLIR route needs `mlir-opt`, `mlir-translate` and `clang`. Without them
/// the cache is never written and these cases bind to nothing: they skip
/// through `gate::skipped` (fail-closed under `MIND_BENCH_REQUIRE=1`).
fn mlir_tools_present() -> bool {
    let from_env = |var: &str| std::env::var_os(var).is_some_and(|p| Path::new(&p).is_file());
    let on_path = |tool: &str| {
        std::env::var_os("PATH")
            .is_some_and(|paths| std::env::split_paths(&paths).any(|dir| dir.join(tool).is_file()))
    };
    let ok = (from_env("MLIR_OPT") || on_path("mlir-opt"))
        && (from_env("MLIR_TRANSLATE") || on_path("mlir-translate"))
        && (from_env("CLANG") || on_path("clang"));
    if !ok {
        gate::skipped(TARGET, "MLIR tools are not installed");
    }
    ok
}

#[test]
fn mlir_build_output_outside_the_project_never_reaches_the_delete_site() {
    let td = TempDir::new().unwrap();
    let home = td.path().join("home");
    fs::create_dir_all(&home).unwrap();
    let v = foreign_file(td.path(), "outside/precious.txt");
    let before = snapshot(&v);
    let root = project(
        td.path(),
        "m",
        &manifest(
            "pm",
            &format!("backend = \"mlir\"\noutput = \"{}\"", v.display()),
        ),
    );
    let out = build(&root, &home);
    assert_refused_naming(&out, "[build] output");
    assert!(v.exists(), "the outside file was deleted");
    assert_eq!(snapshot(&v), before);
}

#[test]
fn mlir_target_folder_link_outside_the_project_is_refused() {
    let td = TempDir::new().unwrap();
    let home = td.path().join("home");
    fs::create_dir_all(&home).unwrap();
    let outside = td.path().join("outside/bin3");
    fs::create_dir_all(&outside).unwrap();
    let root = project(td.path(), "d", &manifest("git", "backend = \"mlir\""));
    fs::create_dir_all(root.join("target")).unwrap();
    symlink(&outside, root.join("target/debug")).unwrap();
    let out = build(&root, &home);
    assert_refused_naming(&out, "resolves outside the project");
    assert_eq!(
        fs::read_dir(&outside).unwrap().count(),
        0,
        "file written outside"
    );
}

#[test]
fn mlir_obj_folder_link_outside_the_project_is_refused() {
    // The chain row: `target/obj` linked at a user cache folder lets a project
    // module overwrite a shared runtime object.
    let td = TempDir::new().unwrap();
    let home = td.path().join("home");
    fs::create_dir_all(&home).unwrap();
    let cache = td.path().join("home/.cache/mind/runtime-obj");
    fs::create_dir_all(&cache).unwrap();
    let shared_obj = cache.join("0123abcd.o");
    fs::write(&shared_obj, b"GENUINE").unwrap();
    let root = project(td.path(), "h2", &manifest("h2", "backend = \"mlir\""));
    fs::create_dir_all(root.join("target")).unwrap();
    symlink(&cache, root.join("target/obj")).unwrap();
    let out = build(&root, &home);
    assert_refused_naming(&out, "resolves outside the project");
    assert_eq!(fs::read(&shared_obj).unwrap(), b"GENUINE");
    assert_eq!(fs::read_dir(&cache).unwrap().count(), 1);
}

#[test]
fn mlir_cache_manifest_tmp_link_is_not_followed() {
    if !mlir_tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    let home = td.path().join("home");
    fs::create_dir_all(&home).unwrap();
    let v = foreign_file(td.path(), "outside_b");
    let before = snapshot(&v);
    let root = project(td.path(), "pb", &manifest("pb", "backend = \"mlir\""));
    let cache = root.join("target/cpu/debug/.cache");
    fs::create_dir_all(&cache).unwrap();
    symlink(&v, cache.join("manifest.tmp")).unwrap();
    let out = build(&root, &home);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    assert!(
        cache.join("manifest.json").is_file(),
        "no cache was written"
    );
    assert_eq!(snapshot(&v), before, "manifest.tmp link was followed");
}

#[test]
fn mlir_cache_hit_restore_does_not_follow_a_tmp_link_at_the_artifact() {
    if !mlir_tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    let home = td.path().join("home");
    fs::create_dir_all(&home).unwrap();
    let v = foreign_file(td.path(), "outside_c");
    let before = snapshot(&v);
    let root = project(td.path(), "pc", &manifest("pc", "backend = \"mlir\""));
    let first = build(&root, &home);
    assert_eq!(first.status.code(), Some(0), "{}", stderr(&first));
    symlink(&v, root.join("target/debug/pc.tmp")).unwrap();
    let second = run_in(&root, &home, &["build", "--verbose"], &[]);
    assert_eq!(second.status.code(), Some(0), "{}", stderr(&second));
    assert!(
        stderr(&second).contains("[CACHE HIT]"),
        "the restore path was not taken: {}",
        stderr(&second)
    );
    assert_eq!(snapshot(&v), before, "artifact .tmp link was followed");
}

#[test]
fn mlir_cache_objects_folder_link_is_not_written_through() {
    if !mlir_tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    let home = td.path().join("home");
    fs::create_dir_all(&home).unwrap();
    let outside = td.path().join("outside/objects_target");
    fs::create_dir_all(&outside).unwrap();
    let root = project(td.path(), "pk", &manifest("pk", "backend = \"mlir\""));
    let cache = root.join("target/cpu/debug/.cache");
    fs::create_dir_all(&cache).unwrap();
    symlink(&outside, cache.join("objects")).unwrap();
    let out = build(&root, &home);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    assert_eq!(
        fs::read_dir(&outside).unwrap().count(),
        0,
        "the cache wrote through the folder link"
    );
}

#[test]
fn mlir_cache_folder_link_outside_the_project_is_refused() {
    if !mlir_tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    let home = td.path().join("home");
    fs::create_dir_all(&home).unwrap();
    let outside = td.path().join("outside/cache_target");
    fs::create_dir_all(&outside).unwrap();
    let root = project(td.path(), "pq", &manifest("pq", "backend = \"mlir\""));
    fs::create_dir_all(root.join("target/cpu/debug")).unwrap();
    symlink(&outside, root.join("target/cpu/debug/.cache")).unwrap();
    let out = build(&root, &home);
    assert_refused_naming(&out, "resolves outside the project");
    assert_eq!(
        fs::read_dir(&outside).unwrap().count(),
        0,
        "cache written outside"
    );
}
