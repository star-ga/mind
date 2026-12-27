// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Serializes a project's shared objects, manifest edits, cleanup, and cache
//! publication. Other projects remain independent. The persistent lock file
//! lives outside `target/`: cleanup removes that whole directory, and unlinking
//! a held lock lets a later process lock a different inode.

use crate::build::atomic_publish::publish_bytes;
use crate::fmt::replace::read_source;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};

mod lock_file;
pub(crate) use lock_file::{BRIEF_WAIT, try_lock_for};

pub(crate) struct ProjectBuildLock {
    _file: File,
    root: PathBuf,
}

impl ProjectBuildLock {
    pub(crate) fn acquire(root: &Path) -> io::Result<Self> {
        fs::create_dir_all(root)?;
        let file = lock_file::lock_project(&root.join(".mind-build.lock"))?;
        Ok(Self {
            _file: file,
            root: root.to_path_buf(),
        })
    }

    pub(crate) fn root(&self) -> &Path {
        &self.root
    }
}

/// First line of every temporary manifest, so a leftover of a killed build is
/// told apart from a real project manifest (which never carries it).
const TEMPORARY_MANIFEST_MARKER: &str =
    "# mindc: temporary manifest of a standalone build; removed when that build returns\n";

/// The temporary `Mind.toml` a standalone build writes for its duration.
pub fn temporary_manifest(pkg_name: &str, entry: &str) -> String {
    let (name, entry) = (toml_string(pkg_name), toml_string(entry));
    format!(
        "{TEMPORARY_MANIFEST_MARKER}[package]\nname = {name}\nversion = \"0.1.0\"\n\n\
         [build]\nentry = {entry}\n"
    )
}

/// `text` as one TOML string value, quotes and escapes included.
pub(crate) fn toml_string(text: &str) -> String {
    toml::Value::String(text.to_owned()).to_string()
}

pub(super) fn is_temporary_manifest(path: &Path) -> bool {
    read_source(path).is_ok_and(|text| text.starts_with(TEMPORARY_MANIFEST_MARKER))
}

/// Remove `path` when it is a leftover temporary manifest; true when it was.
///
/// Call only under the project lock of its directory: a temporary manifest's
/// writer removes it before releasing that lock, so one still present under
/// the lock belongs to a killed build.
pub(crate) fn remove_leftover(path: &Path) -> io::Result<bool> {
    if !is_temporary_manifest(path) {
        return Ok(false);
    }
    fs::remove_file(path).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!(
                "cannot remove leftover temporary manifest {}: {error}",
                path.display()
            ),
        )
    })?;
    Ok(true)
}

/// True when `root` holds no project manifest, so a caller searches again: a
/// temporary one, which is then gone (a leftover is removed under the lock, a
/// live build's is removed by its writer before the lock is granted), or none
/// at all (a live build removed it after the search saw it).
///
/// The lock is taken only for a manifest in doubt, so a real project pays one
/// read and no lock here. An empty file is in doubt: a live build's temporary
/// manifest is empty between its creation and its write.
pub(crate) fn clear_temporary_manifest(root: &Path) -> io::Result<bool> {
    let path = root.join("Mind.toml");
    match read_source(&path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(true),
        Ok(text) if text.is_empty() || text.starts_with(TEMPORARY_MANIFEST_MARKER) => {
            let _lock = ProjectBuildLock::acquire(root)?;
            Ok(remove_leftover(&path)? || !path.exists())
        }
        // A real manifest, or one whose read error `load_manifest` reports.
        _ => Ok(false),
    }
}

/// The root `probe` finds by the rule of `lock_cwd_project`, for a search made
/// before the build holds its lock: a root `clear_temporary_manifest` settles
/// as no project is searched past. Every pass removes a file or finds one
/// absent, so the search ends.
pub(crate) fn governing_root(
    mut probe: impl FnMut() -> anyhow::Result<Option<PathBuf>>,
) -> anyhow::Result<Option<PathBuf>> {
    loop {
        let Some(root) = probe()? else {
            return Ok(None);
        };
        if !clear_temporary_manifest(&root)? {
            return Ok(Some(root));
        }
    }
}

/// Lock the project the current directory is in, by the one rule every build
/// form follows: a temporary manifest is never a project. A leftover is removed
/// under the lock, and a manifest that vanished while we waited (a live
/// standalone build's) is absent too; either way the search runs again, so the
/// result is what a directory without that file gives. Every pass removes a
/// file or finds one absent, so the search ends.
pub(crate) fn lock_cwd_project() -> anyhow::Result<ProjectBuildLock> {
    lock_searched_project(super::find_project_root)
}

/// `lock_cwd_project` with its search given, so a test can play that search.
fn lock_searched_project(
    mut search: impl FnMut() -> anyhow::Result<PathBuf>,
) -> anyhow::Result<ProjectBuildLock> {
    loop {
        let root = search()?;
        let lock = ProjectBuildLock::acquire(&root)?;
        let manifest = root.join("Mind.toml");
        if remove_leftover(&manifest)? || !manifest.exists() {
            continue;
        }
        return Ok(lock);
    }
}

/// A manifest that is a link stays a link: the edit and its restore publish at the
/// canonical path, inside the folder of `path` (the project root) and in a folder that
/// passes the trust rule of the build folders. The project lock covers no other project.
fn edit_path(path: &Path) -> io::Result<PathBuf> {
    let Ok(real) = path.canonicalize() else {
        return std::path::absolute(path).and_then(trusted_edit);
    };
    let root = super::sources::canonical_project_root(path.parent().unwrap_or(path));
    let root = root.map_err(io::Error::other)?;
    if !real.starts_with(&root) {
        return Err(io::Error::other(format!(
            "refusing to edit {}: it is a link to {}, outside the project root {}. Put a plain \
             Mind.toml there, or name this entry in its `[build] entry`",
            path.display(),
            real.display(),
            root.display()
        )));
    }
    trusted_edit(real)
}

fn trusted_edit(real: PathBuf) -> io::Result<PathBuf> {
    #[cfg(unix)]
    if let Some(dir) = real.parent().filter(|d| !super::identity::trust_dir_is(d)) {
        if let Some(why) = super::identity::distrust(dir, &fs::symlink_metadata(dir)?) {
            let note = format!("refusing manifest folder {}: it {why}", dir.display());
            return Err(io::Error::other(note));
        }
    }
    Ok(real)
}

/// Restores an exact manifest snapshot on every normal or unwinding exit.
///
/// Callers still invoke [`restore`](Self::restore) explicitly so an I/O failure
/// is surfaced. `Drop` is the panic/error backstop; it deliberately retries a
/// failed explicit restore instead of leaving a temporary entry behind without
/// another attempt.
pub(crate) struct ManifestEdit {
    path: PathBuf,
    original: Option<Vec<u8>>,
    restore_on_drop: bool,
}

impl ManifestEdit {
    pub(crate) fn replace(
        path: &Path,
        original: Option<Vec<u8>>,
        replacement: &[u8],
    ) -> io::Result<Self> {
        if original.is_none() {
            crate::build::atomic_publish::clear_link(path)?;
        }
        let path = edit_path(path)?;
        let mut edit = Self {
            path: path.clone(),
            original,
            restore_on_drop: true,
        };
        let published = publish_bytes(&path, replacement, None, true);
        if let Err(write_error) = published.map_err(io::Error::other) {
            let restore_error = edit.restore_inner().err();
            if restore_error.is_none() {
                edit.restore_on_drop = false;
            }
            let detail = match restore_error {
                Some(error) => format!("; restoring the manifest also failed: {error}"),
                None => "; the original manifest was restored".to_string(),
            };
            return Err(io::Error::new(
                write_error.kind(),
                format!("cannot write temporary manifest: {write_error}{detail}"),
            ));
        }
        Ok(edit)
    }

    pub(crate) fn restore(mut self) -> io::Result<()> {
        let result = self.restore_inner();
        if result.is_ok() {
            self.restore_on_drop = false;
        }
        result
    }

    fn restore_inner(&self) -> io::Result<()> {
        match &self.original {
            Some(bytes) => publish_bytes(&self.path, bytes, None, true).map_err(io::Error::other),
            None => match fs::remove_file(&self.path) {
                Ok(()) => Ok(()),
                Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
                Err(error) => Err(error),
            },
        }
    }
}

impl Drop for ManifestEdit {
    fn drop(&mut self) {
        if self.restore_on_drop {
            let _ = self.restore_inner();
        }
    }
}

#[cfg(test)]
mod tests;

/// The route of a build is selected before that build takes its lock, so the
/// search for the governing manifest follows the rule on its own.
#[cfg(test)]
mod governing_tests {
    use super::{ProjectBuildLock, temporary_manifest};
    use crate::project::toolchain_pin::{Backend, governing_backend, governing_manifest};
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    const REAL: &str = "[package]\nname = \"real\"\nversion = \"0.1.0\"\n\n\
                        [build]\nentry = \"sub/beta.mind\"\nbackend = \"mlir\"\n";

    fn entry_in(dir: &Path) -> (PathBuf, String) {
        let root = dir.canonicalize().unwrap();
        fs::write(root.join("beta.mind"), "fn main() -> i64 { 0 }\n").unwrap();
        let entry = root.join("beta.mind").display().to_string();
        (root, entry)
    }

    /// A live standalone build's manifest, written or still empty (between its
    /// creation and its write), is no project. Its writer holds the lock and
    /// removes it before release, so the search waits and finds none. Only a
    /// search that skips the rule answers while the lock is held.
    #[test]
    fn route_selection_waits_out_a_live_temporary_manifest() {
        for text in [temporary_manifest("alpha", "alpha.mind"), String::new()] {
            let dir = tempfile::tempdir().unwrap();
            let (root, entry) = entry_in(dir.path());
            let manifest = root.join("Mind.toml");
            let lock = ProjectBuildLock::acquire(&root).unwrap();
            fs::write(&manifest, &text).unwrap();
            let (tx, rx) = mpsc::channel();
            let search = thread::spawn(move || {
                let found = governing_manifest(&[entry]).map(|f| f.map(|(_, m)| m.package.name));
                tx.send(found.map_err(|e| format!("{e:#}"))).unwrap();
            });
            let early = rx.recv_timeout(Duration::from_millis(300)).ok();
            fs::remove_file(&manifest).unwrap();
            drop(lock);
            let found = early.unwrap_or_else(|| rx.recv_timeout(Duration::from_secs(10)).unwrap());
            search.join().unwrap();
            assert_eq!(found, Ok(None), "manifest text {text:?}");
        }
    }

    /// A killed build's leftover in a sub-directory does not hide the real
    /// project above it: the route is that project's `[build] backend`.
    #[test]
    fn a_leftover_temporary_manifest_never_selects_the_route() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        fs::create_dir(root.join(".git")).unwrap();
        fs::create_dir(root.join("sub")).unwrap();
        fs::write(root.join("Mind.toml"), REAL).unwrap();
        let (sub, entry) = entry_in(&root.join("sub"));
        let leftover = sub.join("Mind.toml");
        fs::write(&leftover, temporary_manifest("killed", "beta.mind")).unwrap();
        assert_eq!(governing_backend(&[entry]).unwrap(), Some(Backend::Mlir));
        assert!(!leftover.exists(), "the leftover was not removed");
    }

    /// A real project pays one read and no lock: the search does not wait for
    /// a build that holds that project's lock.
    #[test]
    fn a_real_project_is_found_without_its_lock() {
        let dir = tempfile::tempdir().unwrap();
        let (root, entry) = entry_in(dir.path());
        fs::write(root.join("Mind.toml"), REAL).unwrap();
        let _held = ProjectBuildLock::acquire(&root).unwrap();
        let (tx, rx) = mpsc::channel();
        let _search =
            thread::spawn(move || tx.send(governing_backend(&[entry]).map_err(|e| e.to_string())));
        let found = rx
            .recv_timeout(Duration::from_secs(10))
            .expect("the search waited");
        assert_eq!(found, Ok(Some(Backend::Mlir)));
    }

    /// A manifest the search saw and that is gone at the check (a live
    /// standalone build removed it in between) is no project: the search runs
    /// again. Nothing is in doubt, so no lock is taken.
    #[test]
    fn a_manifest_gone_since_the_search_is_no_project() {
        let dir = tempfile::tempdir().unwrap();
        assert!(super::clear_temporary_manifest(dir.path()).unwrap());
        assert!(!dir.path().join(".mind-build.lock").exists());
        let mut probes = vec![None, Some(dir.path().to_path_buf())];
        assert_eq!(
            super::governing_root(|| Ok(probes.pop().flatten())).unwrap(),
            None
        );
        assert!(probes.is_empty(), "the search did not run again");
    }
}
