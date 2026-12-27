// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The folders a build writes into belong to the user who builds.
//!
//! A build checks a folder, then every writer opens a path below it. So a
//! folder that another uid can write must not be used, and a folder the build
//! makes must not be writable by anyone else:
//!
//! 1. Each build folder below the project root passes the trust rule of the
//!    project boundary (owner, others, group) or the build stops before it
//!    writes.
//! 2. mindc makes build folders with mode 0755, whatever the umask.
//! 3. A build folder is made of plain folders: a link below the project root is
//!    refused, also one that stays inside the project.
//! 4. A tool output operand in any of its four spellings is cleared of a link.
//! 5. A manifest edit never writes through a link, hard or soft.
//!
//! The private-group rule has unit tests in `src/project/identity.rs`; the proof
//! scripts run its real passwd and group lookup under other uids.

// A test needs its back end: the exec tier pins each count (scripts/exec_semantics_gate.sh).
#![cfg(all(unix, any(feature = "std-surface", feature = "mlir-build")))]
#![allow(unused_imports, dead_code)]

mod common;
use common::gate;

const TARGET: &str = "mindc_build_folder_trust";

use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use tempfile::TempDir;

const MAIN7: &str = "fn main() -> i64 { return 7; }\n";

#[cfg(feature = "std-surface")]
const BACKENDS: &[&str] = &[
    "native",
    #[cfg(feature = "mlir-build")]
    "mlir",
];

fn project(scratch: &Path, name: &str, backend: &str) -> PathBuf {
    let root = scratch.join(name);
    fs::create_dir_all(root.join("src")).unwrap();
    fs::write(
        root.join("Mind.toml"),
        format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\nbackend = \"{backend}\"\n"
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

/// Run `mindc <args>` in `cwd` under `umask`.
fn run(cwd: &Path, umask: &str, args: &[&str]) -> Output {
    let home = cwd.parent().unwrap().join("home");
    fs::create_dir_all(&home).unwrap();
    Command::new("sh")
        .args(["-c", &format!("umask {umask}; exec \"$0\" \"$@\"")])
        .arg(env!("CARGO_BIN_EXE_mindc"))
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

#[cfg(feature = "mlir-build")]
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

/// Every folder at or below `dir`, with its mode.
fn folder_modes(dir: &Path, found: &mut Vec<(PathBuf, u32)>) {
    found.push((dir.to_path_buf(), fs::metadata(dir).unwrap().mode() & 0o777));
    for entry in fs::read_dir(dir).unwrap().flatten() {
        if entry.file_type().unwrap().is_dir() {
            folder_modes(&entry.path(), found);
        }
    }
}

// ---------------------------------------------------------------------------
// Rule 1: a build folder others can write is refused before the build writes
// ---------------------------------------------------------------------------

#[cfg(feature = "std-surface")]
#[test]
fn a_build_folder_others_can_write_is_refused_and_a_0755_one_builds() {
    for backend in BACKENDS {
        let td = TempDir::new().unwrap();
        let root = project(td.path(), "p", backend);
        chmod(&root.join("target"), 0o777);
        let out = run(&root, "022", &["build"]);
        let err = stderr(&out);
        assert_ne!(out.status.code(), Some(0), "{backend}: {err}");
        assert!(err.contains("refusing build folder"), "{backend}: {err}");
        assert!(err.contains("writable by others"), "{backend}: {err}");
        assert_eq!(fs::read_dir(root.join("target")).unwrap().count(), 0);
    }
    let td = TempDir::new().unwrap();
    let root = project(td.path(), "p", "native");
    chmod(&root.join("target"), 0o755);
    let out = run(&root, "022", &["build"]);
    assert!(!common::judge_native_build(&out) || root.join("target/debug/p").is_file());
}

#[cfg(feature = "std-surface")]
#[test]
fn a_lower_build_folder_others_can_write_is_refused_too() {
    for backend in BACKENDS {
        let td = TempDir::new().unwrap();
        let root = project(td.path(), "p", backend);
        chmod(&root.join("target"), 0o755);
        chmod(&root.join("target/debug"), 0o777);
        let out = run(&root, "022", &["build"]);
        let err = stderr(&out);
        assert_ne!(out.status.code(), Some(0), "{backend}: {err}");
        assert!(err.contains("refusing build folder"), "{backend}: {err}");
        assert!(err.contains("target/debug"), "{backend}: {err}");
        assert_eq!(fs::read_dir(root.join("target/debug")).unwrap().count(), 0);
    }
}

#[cfg(feature = "std-surface")]
#[test]
fn trust_dir_opt_in_trusts_the_project_folder_with_a_writable_build_folder() {
    let td = TempDir::new().unwrap();
    let root = project(td.path(), "p", "native");
    chmod(&root.join("target"), 0o777);
    let canonical = root.canonicalize().unwrap();
    let home = td.path().join("home");
    fs::create_dir_all(&home).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_mindc"))
        .arg("build")
        .current_dir(&root)
        .env("HOME", &home)
        .env("MINDC_TRUST_DIR", &canonical)
        .output()
        .unwrap();
    common::judge_native_build(&out);
}

// ---------------------------------------------------------------------------
// Rule 2: build folders are made 0755 whatever the umask
// ---------------------------------------------------------------------------

#[cfg(feature = "std-surface")]
#[test]
fn build_folders_are_made_0755_under_a_group_writable_umask() {
    let td = TempDir::new().unwrap();
    let root = project(td.path(), "n", "native");
    let out = run(&root, "002", &["build"]);
    // The folders are made before the back end starts, so they are checked on each host.
    common::judge_native_build(&out);
    let mut found = Vec::new();
    folder_modes(&root.join("target"), &mut found);
    assert!(found.len() >= 2, "no build folder was made: {found:?}");
    for (dir, mode) in found {
        assert_eq!(mode, 0o755, "{} is not 0755", dir.display());
    }
}

#[cfg(feature = "mlir-build")]
#[test]
fn mlir_build_folders_and_cache_are_made_0755_under_a_group_writable_umask() {
    if !mlir_tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    let root = project(td.path(), "m", "mlir");
    let out = run(&root, "002", &["build"]);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    let mut found = Vec::new();
    folder_modes(&root.join("target"), &mut found);
    let cache = found.iter().any(|(d, _)| d.ends_with(".cache/objects"));
    assert!(cache, "the build made no cache folder: {found:?}");
    for (dir, mode) in found {
        assert_eq!(mode, 0o755, "{} is not 0755", dir.display());
    }
}

// ---------------------------------------------------------------------------
// Rule 3: a build folder is made of plain folders below the project root
// ---------------------------------------------------------------------------

/// The folder the link names is inside the project, but the build did not make it.
#[cfg(feature = "std-surface")]
#[test]
fn a_build_folder_that_goes_through_a_link_is_refused_and_takes_no_file() {
    for backend in BACKENDS {
        for (link, to) in [("target", "kept"), ("target/debug", "../kept")] {
            let td = TempDir::new().unwrap();
            let root = project(td.path(), "c", backend);
            chmod(&root.join("kept"), 0o755);
            fs::write(root.join("kept/c"), "KEPT\n").unwrap();
            if link != "target" {
                chmod(&root.join("target"), 0o755);
            }
            symlink(to, root.join(link)).unwrap();
            let out = run(&root, "022", &["build"]);
            let err = stderr(&out);
            assert_ne!(out.status.code(), Some(0), "{backend} {link}: {err}");
            assert!(err.contains("goes through the link"), "{backend}: {err}");
            assert!(err.contains(&format!("/{link} (to ")), "{backend}: {err}");
            let kept: Vec<_> = fs::read_dir(root.join("kept")).unwrap().flatten().collect();
            assert_eq!(kept.len(), 1, "{backend} {link}: {kept:?}");
            assert_eq!(fs::read(root.join("kept/c")).unwrap(), b"KEPT\n");
            // Control: with a plain folder at the link the same project gets past it.
            fs::remove_file(root.join(link)).unwrap();
            let again = stderr(&run(&root, "022", &["build"]));
            assert!(!again.contains("goes through the link"), "{again}");
            assert!(root.join("target/debug").is_dir(), "{backend}: {again}");
        }
    }
}

#[cfg(feature = "mlir-build")]
#[test]
fn an_object_folder_that_is_a_link_is_refused_and_takes_no_file() {
    if !mlir_tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    let root = project(td.path(), "o", "mlir");
    chmod(&root.join("kept"), 0o755);
    chmod(&root.join("target"), 0o755);
    symlink("../kept", root.join("target/obj")).unwrap();
    let out = run(&root, "022", &["build"]);
    let err = stderr(&out);
    assert_ne!(out.status.code(), Some(0), "{err}");
    assert!(err.contains("goes through the link"), "{err}");
    assert_eq!(fs::read_dir(root.join("kept")).unwrap().count(), 0, "{err}");
}

// ---------------------------------------------------------------------------
// Rule 5: a manifest edit never writes through a link
// ---------------------------------------------------------------------------

#[cfg(feature = "mlir-build")]
#[test]
fn a_build_of_another_entry_does_not_write_through_a_hard_linked_manifest() {
    if !mlir_tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    let root = project(td.path(), "h", "mlir");
    fs::write(
        root.join("src/second.mind"),
        "fn main() -> i64 { return 9; }\n",
    )
    .unwrap();
    let outside = td.path().join("outside.toml");
    let manifest = fs::read(root.join("Mind.toml")).unwrap();
    fs::remove_file(root.join("Mind.toml")).unwrap();
    fs::write(&outside, &manifest).unwrap();
    fs::hard_link(&outside, root.join("Mind.toml")).unwrap();
    let stamp = |p: &Path| {
        let md = fs::metadata(p).unwrap();
        (md.ino(), md.mtime(), md.mtime_nsec(), fs::read(p).unwrap())
    };
    let before = stamp(&outside);
    let out = run(&root, "022", &["build", "src/second.mind"]);
    assert_eq!(
        stamp(&outside),
        before,
        "wrote through the hard link: {}",
        stderr(&out)
    );
    // Positive control: the edit ran and replaced the project's own manifest.
    let own = fs::metadata(root.join("Mind.toml")).unwrap().ino();
    assert_ne!(
        own,
        before.0,
        "the manifest edit did not run: {}",
        stderr(&out)
    );
}

/// A group of this process that is not its primary group, so it is never private
/// (root may use any gid). `None` when this process has no such group.
fn foreign_group() -> Option<u32> {
    // SAFETY: plain libc queries; the buffer has the size that `getgroups` reported.
    unsafe {
        let (primary, count) = (libc::getegid(), libc::getgroups(0, std::ptr::null_mut()));
        let mut groups = vec![0; usize::try_from(count).ok()?];
        let kept = libc::getgroups(count, groups.as_mut_ptr());
        groups.truncate(usize::try_from(kept).ok()?);
        let first = groups.into_iter().find(|g| *g != primary);
        first.or((libc::geteuid() == 0).then_some(65534))
    }
}

fn project_in_foreign_group(scratch: &Path, name: &str) -> Option<PathBuf> {
    let Some(group) = foreign_group() else {
        gate::skipped(TARGET, "this process has no group besides its primary one");
        return None;
    };
    let root = project(scratch, name, "native");
    std::os::unix::fs::chown(&root, None, Some(group)).unwrap();
    Some(root)
}

#[cfg(feature = "std-surface")]
#[test]
fn a_directory_a_shared_group_can_write_does_not_govern() {
    let td = TempDir::new().unwrap();
    let Some(root) = project_in_foreign_group(td.path(), "pg") else {
        return;
    };
    chmod(&root, 0o775);
    let out = run(&root, "022", &["build"]);
    let err = stderr(&out);
    assert_ne!(
        out.status.code(),
        Some(0),
        "built in a group-writable directory"
    );
    assert!(err.contains("writable by its group"), "{err}");
    assert!(err.contains("MINDC_TRUST_DIR"), "{err}");
    assert!(
        !root.join("target").exists(),
        "a build ran in the directory"
    );
    // Control: the one-path opt-in lets the same directory build.
    let canonical = root.canonicalize().unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_mindc"))
        .arg("build")
        .current_dir(&root)
        .env("HOME", td.path().join("home"))
        .env("MINDC_TRUST_DIR", &canonical)
        .output()
        .unwrap();
    common::judge_native_build(&out);
    // Control: dropping the group write makes it build with no opt-in.
    chmod(&root, 0o755);
    let out = run(&root, "022", &["build"]);
    common::judge_native_build(&out);
}

#[cfg(feature = "std-surface")]
#[test]
fn a_manifest_a_shared_group_can_write_does_not_govern() {
    let td = TempDir::new().unwrap();
    let Some(root) = project_in_foreign_group(td.path(), "ph") else {
        return;
    };
    let manifest = root.join("Mind.toml");
    std::os::unix::fs::chown(&manifest, None, foreign_group()).unwrap();
    fs::set_permissions(&manifest, fs::Permissions::from_mode(0o664)).unwrap();
    let out = run(&root, "022", &["build"]);
    let err = stderr(&out);
    assert_ne!(
        out.status.code(),
        Some(0),
        "built from a group-writable manifest"
    );
    assert!(err.contains("writable by its group"), "{err}");
    assert!(
        !root.join("target").exists(),
        "a build ran in the directory"
    );
}

/// The command the proof scripts use for the real passwd and group lookup is
/// not run here; this control proves the file under test exists and runs.
#[cfg(feature = "std-surface")]
#[test]
fn control_the_build_under_test_runs() {
    let td = TempDir::new().unwrap();
    let root = project(td.path(), "k", "native");
    let out = run(&root, "022", &["build"]);
    assert!(!common::judge_native_build(&out) || root.join("target/debug/k").is_file());
}
