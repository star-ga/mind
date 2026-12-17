// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Admission guards for fetched git dependencies: refuse a symlink in the fetched tree and a git
//! ref that starts with `-`. Smallest Rust repair in the shipped host. MIND replacement: the
//! RFC 0008 pure-MIND dependency orchestrator (lock, fetch, copy); its test oracle is
//! `tests/mindc_deps_symlink_refusal.rs`, and this file is deleted when that lands.

use std::fs;
use std::path::Path;

use anyhow::{Result, anyhow};

/// Refuse a git ref that `git` would parse as an option (`--detach`, `-n`).
pub(super) fn refuse_dash_ref(git_ref: &str) -> Result<()> {
    if git_ref.starts_with('-') {
        return Err(anyhow!("git ref must not start with '-': {git_ref:?}"));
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
}
