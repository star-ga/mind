// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Each file a build writes goes to the path that was checked, never to a link.
//!
//! 1. The object folder of a manifest-declared native C source passes the trust
//!    and confinement checks BEFORE the object is written: a `target/obj` link
//!    that leads outside the project leaves the outside file as it was.
//! 2. A manifest edit (a build of another entry) publishes at the canonical path
//!    of the manifest: a manifest that is a link is a link after the build, and
//!    its folder passes the trust rule before the first write.

#![cfg(all(unix, feature = "mlir-build"))]

mod common;
use common::gate;

const TARGET: &str = "mindc_build_writer_paths";

use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use tempfile::TempDir;

const MAIN7: &str = "fn main() -> i64 { return 7; }\n";
const MAIN9: &str = "fn main() -> i64 { return 9; }\n";

fn project(scratch: &Path, name: &str, backend: &str, extra: &str) -> PathBuf {
    let root = scratch.join(name);
    fs::create_dir_all(root.join("src")).unwrap();
    fs::write(
        root.join("Mind.toml"),
        format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\nbackend = \"{backend}\"\n{extra}"
        ),
    )
    .unwrap();
    fs::write(root.join("src/main.mind"), MAIN7).unwrap();
    // The manifest is not group-writable whatever the umask of the run.
    for path in [&root, &root.join("src"), &root.join("Mind.toml")] {
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    }
    root
}

fn run(cwd: &Path, args: &[&str]) -> Output {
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

fn chmod(path: &Path, mode: u32) {
    fs::create_dir_all(path).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
}

/// (bytes, mode, size) of a file.
fn stamp(path: &Path) -> (Vec<u8>, u32, u64) {
    let md = fs::metadata(path).unwrap();
    (fs::read(path).unwrap(), md.mode() & 0o7777, md.len())
}

fn ino(path: &Path) -> u64 {
    fs::metadata(path).unwrap().ino()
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

/// A project with one native C source; the C file defines a symbol the program
/// does not use, so its object is built and linked.
fn native_source_project(scratch: &Path) -> PathBuf {
    let extra = "\n[targets.cpu]\nbackend = \"cpu\"\nnative_sources = [\"shim.c\"]\n";
    let root = project(scratch, "ns", "mlir", extra);
    fs::write(root.join("shim.c"), "long shim_v(void) { return 1; }\n").unwrap();
    root
}

#[test]
fn a_native_source_object_folder_that_leads_outside_is_refused_before_it_writes() {
    if !mlir_tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    let root = native_source_project(td.path());
    let outside = td.path().join("outside");
    chmod(&outside, 0o755);
    let victim = outside.join("__native_shim.o");
    fs::write(&victim, "KEEP\n").unwrap();
    fs::set_permissions(&victim, fs::Permissions::from_mode(0o600)).unwrap();
    chmod(&root.join("target"), 0o755);
    symlink(&outside, root.join("target/obj")).unwrap();
    let before = stamp(&victim);
    let out = run(&root, &["build", "--backend", "mlir"]);
    let err = stderr(&out);
    assert_ne!(out.status.code(), Some(0), "{err}");
    assert!(err.contains("resolves outside the project root"), "{err}");
    assert_eq!(stamp(&victim), before, "written outside: {err}");
    // Positive control: with a plain object folder the same project builds
    // and its object is written there.
    let td = TempDir::new().unwrap();
    let root = native_source_project(td.path());
    let out = run(&root, &["build", "--backend", "mlir"]);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    assert!(root.join("target/obj/__native_shim.o").is_file());
}

/// A project whose `Mind.toml` is a link to `cfg/Mind.toml`; `cfg` has `mode`.
fn linked_manifest_project(scratch: &Path, name: &str, mode: u32) -> PathBuf {
    let root = project(scratch, name, "mlir", "");
    fs::write(root.join("src/second.mind"), MAIN9).unwrap();
    chmod(&root.join("cfg"), 0o755);
    fs::rename(root.join("Mind.toml"), root.join("cfg/Mind.toml")).unwrap();
    symlink("cfg/Mind.toml", root.join("Mind.toml")).unwrap();
    chmod(&root.join("cfg"), mode);
    root
}

#[test]
fn a_build_of_another_entry_keeps_a_linked_manifest_a_link() {
    if !mlir_tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    let root = linked_manifest_project(td.path(), "l", 0o755);
    let linked = root.join("cfg/Mind.toml");
    let (kept, inode) = (stamp(&linked), ino(&linked));
    // An open handle keeps the first inode allocated, so a file system that reuses
    // inode numbers cannot give it to the replacement.
    let _first = fs::File::open(&linked).unwrap();
    let out = run(&root, &["build", "src/second.mind"]);
    let err = stderr(&out);
    let md = fs::symlink_metadata(root.join("Mind.toml")).unwrap();
    assert!(md.file_type().is_symlink(), "the link was replaced: {err}");
    let to = fs::read_link(root.join("Mind.toml")).unwrap();
    assert_eq!(to, Path::new("cfg/Mind.toml"), "{err}");
    assert_eq!(stamp(&linked), kept, "{err}");
    // Positive control: the edit ran and published at the linked file.
    assert_ne!(inode, ino(&linked), "the manifest was not edited: {err}");
}

#[test]
fn a_linked_manifest_in_a_folder_others_can_write_is_not_edited() {
    if !mlir_tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    let root = linked_manifest_project(td.path(), "w", 0o777);
    let linked = root.join("cfg/Mind.toml");
    let kept = stamp(&linked);
    let out = run(&root, &["build", "src/second.mind"]);
    let err = stderr(&out);
    assert_ne!(out.status.code(), Some(0), "{err}");
    assert!(err.contains("refusing manifest folder"), "{err}");
    assert!(err.contains("writable by others"), "{err}");
    assert_eq!(stamp(&linked), kept, "{err}");
    let left: Vec<_> = fs::read_dir(root.join("cfg")).unwrap().flatten().collect();
    assert_eq!(left.len(), 1, "the edit left a file behind: {left:?}");
}
