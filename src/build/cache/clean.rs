// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! `mindc clean --cache`: remove `.cache/` folders of the project build cache.
//!
//! A cloned or unpacked project can carry links under `target/`. The cleanup
//! removes only real folders inside the project: it never follows a link, so
//! a link cannot point the removal at a folder outside the project.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, anyhow};

use super::cache_root;
use crate::build::atomic_publish::confine_dir;
use crate::project::{BuildTarget, OptimizeLevel};

/// True for a real folder; false for a link, a file or a missing path.
fn plain_dir(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| m.is_dir())
}

/// Wipe the `.cache/` subdirectory for one target+optimize profile.
///
/// The sibling binary (e.g. `target/cpu/debug/myapp`) is NOT removed. A
/// `.cache` that is a link, or one that resolves outside the project, is refused.
pub fn clean_cache(
    project_root: &Path,
    target: BuildTarget,
    optimize: OptimizeLevel,
) -> Result<()> {
    let _lock = crate::project::build_lock::ProjectBuildLock::acquire(project_root)
        .context("lock project before cache cleanup")?;
    let root = cache_root(project_root, target, optimize);
    let Ok(md) = fs::symlink_metadata(&root) else {
        return Ok(());
    };
    if !md.is_dir() {
        return Err(anyhow!(
            "refusing to clean {}: not a folder",
            root.display()
        ));
    }
    // A linked `target/` or profile folder may lead outside: check it first.
    let real = confine_dir(project_root, &root, false)?;
    fs::remove_dir_all(&real).with_context(|| format!("remove {}", real.display()))?;
    Ok(())
}

/// Wipe ALL `.cache/` subdirectories under `target/` for every target+optimize
/// combination that exists on disk. A link at any level is skipped; a
/// `target/` that resolves outside the project is refused.
pub fn clean_all_caches(project_root: &Path) -> Result<()> {
    let _lock = crate::project::build_lock::ProjectBuildLock::acquire(project_root)
        .context("lock project before cache cleanup")?;
    let target_link = project_root.join("target");
    if fs::symlink_metadata(&target_link).is_err() {
        return Ok(());
    }
    // An inside link (`target -> build/target`) is allowed, as for a build.
    let target_dir = confine_dir(project_root, &target_link, false)?;
    for target_entry in fs::read_dir(&target_dir)?.flatten() {
        let target_path = target_entry.path();
        if !plain_dir(&target_path) {
            continue;
        }
        for opt_entry in fs::read_dir(&target_path)?.flatten() {
            let cache = opt_entry.path().join(".cache");
            if plain_dir(&opt_entry.path()) && plain_dir(&cache) {
                fs::remove_dir_all(&cache)
                    .with_context(|| format!("remove {}", cache.display()))?;
            }
        }
    }
    Ok(())
}
