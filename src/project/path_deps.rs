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
//! - its `Mind.toml` must load, its `[mind]` pin must admit this compiler and its
//!   entry must stay inside the folder; one below a name that no tree hash reads gets a
//!   warning;
//! - then `Mind.lock` must match the manifest and the tree of each dependency
//!   (`dep_roots_locked`), so a source that changed after `mindc lock` is not built.

use std::borrow::Cow;
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow};

use super::{DependencySpec, ProjectManifest};

mod c_code;
mod native;
pub(crate) use native::{after_link, linked_c, uncompiled_c};
#[cfg(feature = "mlir-build")]
pub(crate) use native::{defined_in_text, mind_functions};

/// One path dependency, resolved.
#[derive(Debug, Clone)]
pub(crate) struct DepRoot {
    /// The key in `[dependencies]`.
    pub(crate) name: String,
    /// Canonical folder of the dependency: the one with its `Mind.toml`.
    pub(crate) dir: PathBuf,
    /// Canonical source root: the directory of the dependency entry.
    pub(crate) root: PathBuf,
    /// Every `.mind` file below `root`, in byte order.
    pub(crate) files: Vec<PathBuf>,
    /// The bytes of the dependency `Mind.toml` (they place `root`), for the key of the build.
    pub(crate) manifest: Vec<u8>,
    /// What these bytes say. They are read one time: a second reader could take another form.
    pub(crate) declares: ProjectManifest,
}

/// The path dependencies of the project at `project_root`, ordered by name.
/// No `Mind.toml`, or none with a `path` dependency, gives an empty list.
pub(crate) fn dep_roots(project_root: &Path) -> Result<Vec<DepRoot>> {
    if !project_root.join("Mind.toml").is_file() {
        return Ok(Vec::new());
    }
    let (manifest, _) = parse(project_root)?;
    let manifest = as_read(project_root, &manifest);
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

/// `manifest` as its dependencies are read. `git` beside `path` stays the `git` dependency, and an
/// absent folder or lock stops nothing, unless the folder is a package and the program imports a
/// module that only this folder gives: then it is the `path` dependency.
pub(crate) fn as_read<'a>(
    project_root: &Path,
    manifest: &'a ProjectManifest,
) -> Cow<'a, ProjectManifest> {
    let mut read = Cow::Borrowed(manifest);
    for (name, spec) in &manifest.dependencies {
        let beside_git = match spec {
            DependencySpec::Git { path, .. } => path.as_ref(),
            _ => None,
        };
        let needed = beside_git.filter(|path| only_path_gives(project_root, name, path));
        if let Some(path) = needed {
            let (path, features) = (path.clone(), Vec::new());
            let spec = DependencySpec::Path { path, features };
            read.to_mut().dependencies.insert(name.clone(), spec);
        }
    }
    read
}

fn only_path_gives(project_root: &Path, name: &str, raw: &str) -> bool {
    let Ok(base) = super::sources::canonical_project_root(project_root) else {
        return false;
    };
    // A project that does not load or resolve is reported by the build itself.
    let (Ok((manifest, _)), Ok(dep)) = (parse(&base), resolve_dep(&base, name, raw)) else {
        return false;
    };
    super::sources::imports_from(&base, &manifest.build.entry, &dep).unwrap_or(false)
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

/// Warn when the project at `project_root` has a dependency, none of them is a `path`, and
/// `Mind.lock` does not state what `manifest` asks for. No source of such a dependency joins a
/// build, so it is built as before; with a path dependency `dep_roots_locked` refuses. Each back
/// end calls this one time, with the manifest that it has read.
///
/// deferred: a refusal, a warning here because a patch release stops no project that builds today:
/// return the error in 0.11.
pub(crate) fn warn_stale_lock(project_root: &Path, manifest: &ProjectManifest) {
    if manifest.dependencies.is_empty() {
        return;
    }
    let manifest = as_read(project_root, manifest);
    let is_path = |spec: &DependencySpec| matches!(spec, DependencySpec::Path { .. });
    if manifest.dependencies.values().any(is_path) {
        return;
    }
    if let Some(why) = crate::deps::lock_disagreement(project_root, &manifest) {
        let message = format!(
            "{why}; run mindc lock in {}. The build goes on; release 0.11 refuses it.",
            project_root.display()
        );
        let message = crate::diagnostics::release_notice::one_line(&message);
        super::manifest_keys::warn(&project_root.join("Mind.toml"), message);
    }
}

/// The manifest of `dir` with the bytes it was parsed from. The build already
/// loaded and reported the root manifest, so this read adds no second report.
fn parse(dir: &Path) -> Result<(ProjectManifest, Vec<u8>)> {
    let path = dir.join("Mind.toml");
    let mut bytes = Vec::new();
    crate::fmt::replace::open_regular(&path)
        .and_then(|mut file| file.read_to_end(&mut bytes))
        .map_err(|e| anyhow!("cannot read {}: {e}", path.display()))?;
    let text = std::str::from_utf8(&bytes).map_err(|e| anyhow!("{}: {e}", path.display()))?;
    let manifest = toml::from_str(&super::manifest_keys::toml_forms::as_toml(text, &path))
        .map_err(|e| anyhow!("{}: {e}", path.display()))?;
    Ok((manifest, bytes))
}

/// The entry of the package at `dir` as its manifest writes it, and every `.mind` file that a user
/// of the package can import, as canonical paths.
pub(crate) fn package_sources(dir: &Path) -> Result<(String, Vec<PathBuf>)> {
    let entry = parse(dir)?.0.build.entry;
    let sources = super::sources::collect_sources(dir, &entry)?;
    Ok((entry, sources))
}

pub(crate) fn resolve_dep(base: &Path, name: &str, raw: &str) -> Result<DepRoot> {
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
    let running = super::toolchain_pin::RUNNING_TOOLCHAIN_VERSION;
    let file = dir.join("Mind.toml");
    if let Err(e) = super::toolchain_pin::enforce(&package.mind, running, &file) {
        // deferred: a refusal, as for the project itself. A dependency was built with its window
        // unread, and a patch release stops no such program: return the error in 0.11.
        let text = fail(e.to_string()).to_string();
        let said = text.split(" Build refused:").next().unwrap_or(&text);
        let message = format!("{said} The build goes on; release 0.11 refuses it.");
        super::manifest_keys::warn(&file, message);
    }
    let entry = &package.build.entry;
    let entry_path =
        super::sources::resolve_project_entry(&dir, entry).map_err(|e| fail(e.to_string()))?;
    let below = entry_path.strip_prefix(&dir).unwrap_or(&entry_path);
    if let Some(part) = below
        .iter()
        .filter_map(|part| part.to_str())
        .find(|part| crate::deps::NEVER_HASHED.contains(part))
    {
        // deferred: a refusal. Such a package was built, and a patch release stops no such program:
        // return the error in 0.11.
        let why = format!(
            "its entry \"{entry}\" is below `{part}`, a name that the hash of Mind.lock leaves out: \
             a change of its sources is not seen"
        );
        let text = fail(why).to_string();
        crate::diagnostics::release_notice::warn("deps", "deps.entry_not_hashed", &text);
    }
    let root = entry_path.parent().unwrap_or(&dir).to_path_buf();
    let files = super::sources::collect_sources(&dir, entry).map_err(|e| fail(e.to_string()))?;
    Ok(DepRoot {
        name: name.to_string(),
        dir,
        root,
        files,
        manifest,
        declares: package,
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
        let mut deps = self.deps.iter();
        let dep = deps.find(|dep| file.starts_with(&dep.root));
        super::sources::module_path_of(file, dep.map_or(self.primary, |dep| dep.root.as_path()))
    }
}

/// [`SourceRoots::key`] of a file of the program of `entry`. A second root file beside the entry has
/// a path of its own.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn module_key(file: &Path, entry: &Path, primary: &Path, deps: &[DepRoot]) -> String {
    let key = SourceRoots::new(primary, deps).key(file);
    super::sources::module_names::second_root(&key, entry, file).unwrap_or(key)
}
