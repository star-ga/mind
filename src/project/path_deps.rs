// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Path dependencies of `Mind.toml` as extra source roots of one build.
//!
//! `[dependencies] helper = { path = "../lib" }` names a second package. Its
//! source root is the directory of ITS `[build] entry`, the same rule that
//! gives the root package its own. Modules below that root join the build
//! under the names they have inside their package, so `lib/src/codec/wire.mind`
//! is `codec.wire` here too. The crate-root file of a dependency (`main`,
//! `lib`, `mod` at its root) is not a module of this build: two crate roots are
//! a later row (PATHDEP-ROOTS).
//!
//! A dependency is checked before one byte of it is read:
//! - the path must exist and be a directory (a diagnostic names the key);
//! - its folder passes the owner rule of a project boundary
//!   (`identity::require_trusted_project_dir`): a folder of another user, or one
//!   that others can write, does not supply sources;
//! - its `Mind.toml` must load and its entry must stay inside the folder;
//! - then `Mind.lock` must match the manifest and the tree of each dependency
//!   (`dep_roots_locked`), so a source that changed after `mindc lock` is not built.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow};

use super::DependencySpec;

/// One path dependency, resolved.
#[derive(Debug, Clone)]
pub(crate) struct DepRoot {
    /// The key in `[dependencies]`.
    pub(crate) name: String,
    /// Canonical source root: the directory of the dependency entry.
    pub(crate) root: PathBuf,
    /// Every `.mind` file below `root`, in byte order.
    pub(crate) files: Vec<PathBuf>,
    /// The bytes of the dependency `Mind.toml` (they place `root`).
    pub(crate) manifest: Vec<u8>,
}

/// The path dependencies of the project at `project_root`, ordered by name.
/// No `Mind.toml`, or none with a `path` dependency, gives an empty list.
pub(crate) fn dep_roots(project_root: &Path) -> Result<Vec<DepRoot>> {
    if !project_root.join("Mind.toml").is_file() {
        return Ok(Vec::new());
    }
    let (manifest, _) = parse(project_root)?;
    let mut declared: Vec<(&String, &String)> = manifest
        .dependencies
        .iter()
        .filter_map(|(name, spec)| match spec {
            DependencySpec::Path { path, .. } => Some((name, path)),
            _ => None,
        })
        .collect();
    declared.sort();
    let base = super::sources::canonical_project_root(project_root)?;
    declared
        .into_iter()
        .map(|(name, raw)| resolve_dep(&base, name, raw))
        .collect()
}

/// `dep_roots` for a caller that is about to READ the dependency sources. With
/// a path dependency declared, `Mind.lock` must be present, match `Mind.toml`,
/// and each tree must still have the hash it was locked with. The folder rules
/// of `dep_roots` come first, so a folder that fails them is not hashed.
pub(crate) fn dep_roots_locked(project_root: &Path) -> Result<Vec<DepRoot>> {
    let deps = dep_roots(project_root)?;
    if !deps.is_empty() {
        let (manifest, _) = parse(project_root)?;
        crate::deps::resolve_and_verify_deps(project_root, &manifest)?;
    }
    Ok(deps)
}

/// The manifest of `dir` with the bytes it was parsed from. The build already
/// loaded and reported the root manifest, so this read adds no second report.
fn parse(dir: &Path) -> Result<(super::ProjectManifest, Vec<u8>)> {
    let path = dir.join("Mind.toml");
    let bytes = fs::read(&path).map_err(|e| anyhow!("cannot read {}: {e}", path.display()))?;
    let text = std::str::from_utf8(&bytes).map_err(|e| anyhow!("{}: {e}", path.display()))?;
    let manifest = toml::from_str(text).map_err(|e| anyhow!("{}: {e}", path.display()))?;
    Ok((manifest, bytes))
}

fn resolve_dep(base: &Path, name: &str, raw: &str) -> Result<DepRoot> {
    let fail = |why: String| anyhow!("path dependency `{name}` (path = \"{raw}\"): {why}");
    let dir = base
        .join(raw)
        .canonicalize()
        .map_err(|e| fail(format!("the path cannot be resolved: {e}")))?;
    if !dir.is_dir() {
        return Err(fail(format!("{} is not a directory", dir.display())));
    }
    super::identity::require_trusted_project_dir(&dir, "Mind.toml")
        .map_err(|e| fail(e.to_string()))?;
    let (package, manifest) = parse(&dir).map_err(|e| fail(e.to_string()))?;
    let entry = &package.build.entry;
    let entry_path =
        super::sources::resolve_project_entry(&dir, entry).map_err(|e| fail(e.to_string()))?;
    let root = entry_path.parent().unwrap_or(&dir).to_path_buf();
    let files = super::sources::collect_sources(&dir, entry).map_err(|e| fail(e.to_string()))?;
    Ok(DepRoot {
        name: name.to_string(),
        root,
        files,
        manifest,
    })
}

/// The source roots of one build: the root package's and its dependencies'.
#[cfg(feature = "cross-module-imports")]
pub(crate) struct SourceRoots<'a> {
    primary: &'a Path,
    deps: &'a [DepRoot],
}

#[cfg(feature = "cross-module-imports")]
impl<'a> SourceRoots<'a> {
    pub(crate) fn new(primary: &'a Path, deps: &'a [DepRoot]) -> Self {
        Self { primary, deps }
    }

    /// The module key of `file`: relative to the dependency root that holds
    /// it, else to the root package's source root.
    pub(crate) fn key(&self, file: &Path) -> String {
        module_key(file, self.primary, self.deps)
    }
}

/// [`SourceRoots::key`] for a caller that holds the two parts apart.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn module_key(file: &Path, primary: &Path, deps: &[DepRoot]) -> String {
    let root = deps
        .iter()
        .find(|dep| file.starts_with(&dep.root))
        .map_or(primary, |dep| dep.root.as_path());
    super::sources::module_path_of(file, root)
}
