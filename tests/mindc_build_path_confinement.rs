// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A build writes and deletes only inside the project it was asked to build.
//!
//! Three rules, each pinned end to end through the `mindc` binary:
//!
//! 1. The artifact name (`[build] output`, `[targets.<t>] output`, and on every
//!    route `[package] name`) is ONE normal path component, and the manifest
//!    `entry` stays inside the project root on the native route too.
//! 2. A governing `Mind.toml` or `.git` bound that another user owns, or that
//!    sits in a directory other users can write, is refused. A bare scan stops
//!    at the home directory and at a mount point.
//! 3. Artifact and cache files are published through a new exclusive temporary
//!    file plus a rename, never through a link, and a derived output folder that
//!    resolves outside the project root is refused.
//!
//! Every test asserts on bytes, mode and size of a file OUTSIDE the project, so
//! a test that never reaches the build cannot pass by accident. The cases that
//! need root (a foreign owner) or git route their absence
//! through `common::gate`: a counted `ran=0`, never a silent pass.

#![cfg(all(unix, feature = "std-surface"))]

mod common;
use common::gate;

const TARGET: &str = "mindc_build_path_confinement";

use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use tempfile::TempDir;

const MAIN7: &str = "fn main() -> i64 { return 7; }\n";
const ELF_MAGIC: &[u8] = b"\x7fELF";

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

fn euid() -> u32 {
    let out = Command::new("id").arg("-u").output().expect("id -u");
    String::from_utf8_lossy(&out.stdout).trim().parse().unwrap()
}

/// Give `path` to another uid. Only root can; anyone else gets `false`.
fn give_to_other_user(path: &Path) -> bool {
    if euid() != 0 {
        // OPTIONAL INPUT: a root run supplies the uid change (`chown`); a
        // non-root run has no way to make a foreign-owned file.
        gate::skipped_optional(TARGET, "a foreign-owner case needs root to chown");
        return false;
    }
    Command::new("chown")
        .arg("61001")
        .arg(path)
        .status()
        .expect("chown")
        .success()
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

// ---------------------------------------------------------------------------
// Rule 1: the output name is one normal path component
// ---------------------------------------------------------------------------

#[test]
fn native_build_output_absolute_does_not_overwrite_a_foreign_file() {
    let td = TempDir::new().unwrap();
    let home = td.path().join("home");
    fs::create_dir_all(&home).unwrap();
    let v = foreign_file(td.path(), "outside/bin/git");
    let before = snapshot(&v);
    let root = project(
        td.path(),
        "a",
        &manifest("pa", &format!("output = \"{}\"", v.display())),
    );
    let out = build(&root, &home);
    assert_refused_naming(&out, "[build] output");
    assert_eq!(snapshot(&v), before, "outside file changed");
    assert_ne!(&fs::read(&v).unwrap()[..4], ELF_MAGIC);
}

#[test]
fn native_build_output_dotdot_makes_nothing_outside_the_project() {
    let td = TempDir::new().unwrap();
    let home = td.path().join("home");
    fs::create_dir_all(&home).unwrap();
    let root = project(
        td.path(),
        "deep/proj",
        &manifest("pb", "output = \"../../../escaped_rel/out\""),
    );
    let out = build(&root, &home);
    assert_refused_naming(&out, "[build] output");
    assert!(!td.path().join("escaped_rel").exists(), "folder escaped");
    assert!(!td.path().join("escaped_rel/out").exists());
}

#[test]
fn native_build_targets_cpu_output_is_one_component_too() {
    let td = TempDir::new().unwrap();
    let home = td.path().join("home");
    fs::create_dir_all(&home).unwrap();
    let text = format!(
        "{}\n[targets.cpu]\nbackend = \"cpu\"\noutput = \"../../../OUTSIDE_TGT\"\n",
        manifest("pt", "")
    );
    let root = project(td.path(), "c/proj", &text);
    let out = build(&root, &home);
    assert_refused_naming(&out, "[targets.cpu] output");
    assert!(!td.path().join("OUTSIDE_TGT").exists());
}

#[test]
fn native_build_package_name_is_checked_on_the_native_route() {
    let td = TempDir::new().unwrap();
    let home = td.path().join("home");
    fs::create_dir_all(&home).unwrap();
    // relative form
    let rel = project(td.path(), "rel/proj", &manifest("../evil", ""));
    let out = build(&rel, &home);
    assert_refused_naming(&out, "name");
    assert!(!td.path().join("rel/proj/target/evil").exists());
    assert!(!td.path().join("rel/proj/target/debug/../evil").exists());
    // absolute form onto an existing file
    let v = foreign_file(td.path(), "outside/name_abs.txt");
    let before = snapshot(&v);
    let abs = project(
        td.path(),
        "abs/proj",
        &manifest(&v.display().to_string(), ""),
    );
    let out = build(&abs, &home);
    assert_refused_naming(&out, "name");
    assert_eq!(snapshot(&v), before, "outside file changed");
}

#[test]
fn native_build_entry_outside_the_project_is_refused() {
    let td = TempDir::new().unwrap();
    let home = td.path().join("home");
    fs::create_dir_all(&home).unwrap();
    fs::write(
        td.path().join("outside.mind"),
        "fn main() -> i64 { return 9; }\n",
    )
    .unwrap();
    let text =
        "[package]\nname = \"pe\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"../outside.mind\"\n";
    let root = project(td.path(), "e/proj", text);
    let out = build(&root, &home);
    assert_refused_naming(&out, "entry");
    assert!(
        !root.join("target/debug/pe").exists(),
        "the outside file was built"
    );
}

#[test]
fn native_build_output_into_git_metadata_is_refused() {
    let td = TempDir::new().unwrap();
    let home = td.path().join("home");
    fs::create_dir_all(&home).unwrap();
    let root = project(
        td.path(),
        "repo",
        &manifest("ph", "output = \"../../.git/hooks/pre-commit\""),
    );
    let init = Command::new("git")
        .args(["init", "-q"])
        .current_dir(&root)
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_SYSTEM", "/dev/null")
        .status();
    assert!(
        matches!(init, Ok(s) if s.success()),
        "git init must succeed: the project bound under test is the .git folder"
    );
    let out = build(&root, &home);
    assert_refused_naming(&out, "[build] output");
    assert!(
        !root.join(".git/hooks/pre-commit").exists(),
        "a file was written into the git metadata"
    );
}

#[test]
fn controls_a_benign_project_and_a_plain_output_name_still_build() {
    let td = TempDir::new().unwrap();
    let home = td.path().join("home");
    fs::create_dir_all(&home).unwrap();
    let benign = project(td.path(), "benign", &manifest("benign", ""));
    let out = build(&benign, &home);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    assert_eq!(
        &fs::read(benign.join("target/debug/benign")).unwrap()[..4],
        ELF_MAGIC
    );
    let named = project(
        td.path(),
        "named",
        &manifest("named", "output = \"myname\""),
    );
    let out = build(&named, &home);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    assert!(named.join("target/debug/myname").is_file());
}

// ---------------------------------------------------------------------------
// Rule 3: no write follows a link; a derived folder stays inside the project
// ---------------------------------------------------------------------------

#[test]
fn native_artifact_file_link_is_replaced_not_followed() {
    let td = TempDir::new().unwrap();
    let home = td.path().join("home");
    fs::create_dir_all(&home).unwrap();
    let v = foreign_file(td.path(), "outside/a.txt");
    let before = snapshot(&v);
    let root = project(td.path(), "clone", &manifest("pa", ""));
    fs::create_dir_all(root.join("target/debug")).unwrap();
    symlink(&v, root.join("target/debug/pa")).unwrap();
    let out = build(&root, &home);
    assert_eq!(
        snapshot(&v),
        before,
        "write followed the link: {}",
        stderr(&out)
    );
    // The build may refuse or replace the link; if it succeeded the artifact
    // is a regular file inside the project.
    if out.status.code() == Some(0) {
        let md = fs::symlink_metadata(root.join("target/debug/pa")).unwrap();
        assert!(md.file_type().is_file(), "artifact is still a link");
        assert_eq!(
            &fs::read(root.join("target/debug/pa")).unwrap()[..4],
            ELF_MAGIC
        );
    }
}

#[test]
fn native_target_folder_link_outside_the_project_is_refused() {
    let td = TempDir::new().unwrap();
    let home = td.path().join("home");
    fs::create_dir_all(&home).unwrap();
    let outside = td.path().join("outside/bin");
    fs::create_dir_all(&outside).unwrap();
    let root = project(td.path(), "p", &manifest("git", ""));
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
fn native_target_link_outside_the_project_is_refused() {
    let td = TempDir::new().unwrap();
    let home = td.path().join("home");
    fs::create_dir_all(&home).unwrap();
    let outside = td.path().join("outside/tgt");
    fs::create_dir_all(&outside).unwrap();
    let root = project(td.path(), "p", &manifest("pt", ""));
    symlink(&outside, root.join("target")).unwrap();
    let out = build(&root, &home);
    assert_refused_naming(&out, "resolves outside the project");
    assert_eq!(
        fs::read_dir(&outside).unwrap().count(),
        0,
        "file written outside"
    );
}

#[path = "mindc_build_path_confinement/rule2.rs"]
mod rule2;
