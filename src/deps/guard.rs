// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Admission guards for dependencies: refuse a symlink in a fetched git tree, a git ref that
//! starts with `-` and a key that is path text. Also the tree hash of `Mind.lock` for a path
//! dependency: which part of its tree the lock leaves out (`tree_hash` does the walk). Smallest
//! Rust repair in the shipped host. MIND replacement: the RFC 0008 pure-MIND dependency
//! orchestrator (lock, fetch, copy); its test oracles are `tests/mindc_deps_symlink_refusal.rs`
//! and `tests/path_dependency_lock_output.rs`, and this file is deleted when that lands.

use std::fs;
use std::path::Path;

use anyhow::{Result, anyhow};

use super::tree_hash::{TreeFile, compute_tree_sha256, tree_files, tree_hash};
use crate::project::{ProjectManifest, path_deps::package_sources};

/// What a build writes at the root of its package whatever its flags are: the lock file of
/// `project::build_lock` and the output folder.
const BUILD_OUTPUT: [&str; 2] = [".mind-build.lock", "target"];
/// Refuse a git ref that `git` would parse as an option (`--detach`, `-n`).
pub(super) fn refuse_dash_ref(git_ref: &str) -> Result<()> {
    if git_ref.starts_with('-') {
        return Err(anyhow!("git ref must not start with '-': {git_ref:?}"));
    }
    Ok(())
}

/// [`check_key`] for each key, in one order: a hash map gives another one on each run.
pub(super) fn check_keys<'a>(keys: impl Iterator<Item = &'a String>) -> Result<()> {
    let mut keys: Vec<&String> = keys.collect();
    keys.sort();
    keys.into_iter().try_for_each(|key| check_key(key))
}

/// Refuse a dependency key that is path text: a slash, a backslash, a control character, `.` or
/// `..`. Another key that is no package name gets a warning.
fn check_key(key: &str) -> Result<()> {
    if matches!(key, "." | "..") || key.contains(|c: char| c == '/' || c == '\\' || c.is_control())
    {
        return Err(anyhow!(
            "invalid dependency name {key:?}: it is path text (a slash, a backslash, a control \
             character, \".\" or \"..\")"
        ));
    }
    if crate::build::validate_package_name(key).is_err() {
        crate::diagnostics::release_notice::warn(
            "deps",
            "deps.key_characters",
            &format!("dependency name {key:?} does not match [a-zA-Z][a-zA-Z0-9_-]*"),
        );
    }
    Ok(())
}

/// Copy `src` to `dst`, skipping `.git`. Refuse a symlink at any depth. The check runs BEFORE
/// the `.git` name skip, so no name (a link called `.mind_tree_sha256` too) can hide a link.
pub(super) fn copy_dir_all(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)?.flatten() {
        let src_path = entry.path();
        let ft = entry.file_type()?;
        if ft.is_symlink() {
            return Err(anyhow!(
                "refusing symlink in dependency tree: {}",
                src_path.display()
            ));
        }
        let name = entry.file_name();
        if name == ".git" {
            continue;
        }
        let dst_path = dst.join(&name);
        if ft.is_dir() {
            copy_dir_all(&src_path, &dst_path)?;
        } else {
            fs::copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

/// The names at the root of the path dependency at `dir` that the lock of `manifest` leaves out: a
/// build of the dependency writes them. The whole tree stays in the lock when a source can lie
/// there: for a project with `native_sources`, because a C source or a header can be any file, and
/// for a package that [`has_source_in_output`], or whose sources are not known.
fn build_output(manifest: &ProjectManifest, dir: &Path) -> &'static [&'static str] {
    let has_c = |target: &crate::project::TargetConfig| {
        target
            .native_sources
            .as_ref()
            .is_some_and(|c| !c.is_empty())
    };
    if manifest.targets.values().any(has_c) || has_source_in_output(dir).unwrap_or(true) {
        return &[];
    }
    &BUILD_OUTPUT
}

/// True when a source of the package at `dir` lies in a part of it that a lock can leave out, or
/// when the way to one goes through such a name: in the entry of the manifest, or as a link to a
/// file. A link on this way that moves to another source must change the lock.
fn has_source_in_output(dir: &Path) -> Result<bool> {
    let dir = dir.canonicalize()?;
    let (entry, sources) = package_sources(&dir)?;
    let has_source = |name: &&str| {
        let part = dir.join(name);
        Path::new(&entry).iter().any(|of_entry| of_entry == *name)
            || (part.is_symlink() && part.is_file())
            || sources.iter().any(|source| source.starts_with(&part))
    };
    Ok(BUILD_OUTPUT.iter().any(has_source))
}

/// The parts of the tree at `dir` that belong to the package at `project`, the one that is locked,
/// when it lies in that tree (an example beside its library). `Mind.lock` holds the hash, so it
/// can not be a part of it. With no source of the dependency in its folder, nothing of the folder
/// is one.
fn own_parts(dir: &Path, project: &Path) -> Vec<String> {
    let (Ok(dir), Ok(project)) = (dir.canonicalize(), project.canonicalize()) else {
        return Vec::new();
    };
    let Ok(below) = project.strip_prefix(&dir) else {
        return Vec::new();
    };
    let below: Vec<_> = below.iter().map(|part| part.to_string_lossy()).collect();
    if below.is_empty() {
        return Vec::new();
    }
    let below = below.join("/");
    let apart = package_sources(&dir)
        .is_ok_and(|(_, sources)| sources.iter().all(|source| !source.starts_with(&project)));
    if apart {
        return vec![below];
    }
    let written = ["Mind.lock"].into_iter().chain(BUILD_OUTPUT);
    written.map(|name| format!("{below}/{name}")).collect()
}

/// The files of the path dependency at `dir` that the lock of `manifest` covers, and their hash.
/// `locked` stays the hash while it is the one of the whole tree: an older compiler wrote that one,
/// build output included.
pub(super) fn path_dep_tree(
    manifest: &ProjectManifest,
    project: &Path,
    dir: &Path,
    locked: Option<&str>,
) -> Result<(Vec<TreeFile>, String)> {
    let output = build_output(manifest, dir)
        .iter()
        .map(|name| name.to_string());
    let left_out: Vec<String> = output.chain(own_parts(dir, project)).collect();
    let files = tree_files(dir, &left_out)?;
    let hash = tree_hash(&files);
    let is_whole = |old: &&str| *old != hash && compute_tree_sha256(dir).is_ok_and(|h| h == **old);
    let hash = locked.filter(is_whole).map_or(hash.clone(), str::to_string);
    Ok((files, hash))
}

/// The line of a drift error for a tree whose only change is one new file at its root: a build
/// with `--out NAME` in that folder leaves one.
pub(super) fn added_file_note(files: &[TreeFile], locked: &str) -> String {
    let is_added = |new: &&TreeFile| tree_hash(files.iter().filter(|f| f != new)) == locked;
    let mut at_root = files.iter().filter(|(rel, _)| !rel.contains('/'));
    at_root.find(is_added).map_or_else(String::new, |(rel, _)| {
        format!(
            "The only change is the added file '{rel}'. If a build wrote it, remove it and \
             build with --out outside of the package.\n"
        )
    })
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    fn tree_with_link(link_rel: &str) -> (tempfile::TempDir, std::path::PathBuf) {
        let tmp = tempfile::tempdir().unwrap();
        let outside = tmp.path().join("outside.txt");
        fs::write(&outside, "OUTSIDE-SECRET").unwrap();
        let src = tmp.path().join("src");
        fs::create_dir_all(src.join("sub")).unwrap();
        fs::write(src.join("ok.mind"), "fn main() -> i64 { 1 }\n").unwrap();
        symlink(&outside, src.join(link_rel)).unwrap();
        (tmp, src)
    }

    fn has_secret(dir: &Path) -> bool {
        fs::read_dir(dir).into_iter().flatten().flatten().any(|e| {
            let p = e.path();
            fs::read(&p)
                .map(|b| b.starts_with(b"OUTSIDE"))
                .unwrap_or(false)
                || has_secret(&p)
        })
    }

    #[test]
    fn copy_refuses_a_link_named_like_the_sentinel_at_any_depth() {
        for rel in [
            ".mind_tree_sha256",
            "sub/.mind_tree_sha256",
            "sub/plain.mind",
            "sub/.git",
        ] {
            let (tmp, src) = tree_with_link(rel);
            let dst = tmp.path().join("dst");
            let err = copy_dir_all(&src, &dst).unwrap_err().to_string();
            assert!(err.contains("refusing symlink"), "{rel}: {err}");
            assert!(!has_secret(&dst), "{rel}: outside bytes reached dst");
        }
    }

    #[test]
    fn copy_keeps_a_plain_tree_and_skips_dot_git() {
        let tmp = tempfile::tempdir().unwrap();
        let (src, dst) = (tmp.path().join("s"), tmp.path().join("d"));
        fs::create_dir_all(src.join(".git")).unwrap();
        fs::write(src.join(".git/HEAD"), "x").unwrap();
        fs::write(src.join("a.mind"), "a").unwrap();
        copy_dir_all(&src, &dst).unwrap();
        assert_eq!(fs::read(dst.join("a.mind")).unwrap(), b"a");
        assert!(!dst.join(".git").exists());
    }

    #[test]
    fn dash_refs_are_refused_and_plain_refs_pass() {
        for bad in ["-n", "--detach", "-", "--help"] {
            assert!(
                refuse_dash_ref(bad)
                    .unwrap_err()
                    .to_string()
                    .contains("must not start with '-'")
            );
        }
        assert!(refuse_dash_ref("main").is_ok() && refuse_dash_ref("v1.0").is_ok());
    }

    #[test]
    fn a_key_that_is_path_text_is_refused_and_another_one_passes() {
        for bad in ["a/b", "a\\b", ".", "..", "a\nb", "a\u{7f}"] {
            let err = check_key(bad).unwrap_err().to_string();
            assert!(err.contains("invalid dependency name"), "{bad:?}: {err}");
        }
        for ok in ["dep", "a.b", "a b", "1st", "...", "\u{e9}t\u{e9}", ""] {
            assert!(check_key(ok).is_ok(), "{ok:?}");
        }
    }
}
