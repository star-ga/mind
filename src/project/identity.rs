// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Canonical directory identity and bounded explicit-file project discovery.

use std::path::{Path, PathBuf};

use anyhow::Result;

/// The one directory identity used at a build-transaction boundary.
pub(crate) fn canonical_dir(dir: &Path) -> Result<Option<PathBuf>> {
    let absolute = if dir.is_absolute() {
        dir.to_path_buf()
    } else {
        let Ok(cwd) = std::env::current_dir() else {
            return Ok(None);
        };
        cwd.join(dir)
    };
    Ok(Some(canonicalize_dir_with_missing_fallback(
        absolute,
        |path| path.canonicalize(),
    )?))
}

/// Preserve missing-parent discovery while propagating all other identity errors.
pub(crate) fn canonicalize_dir_with_missing_fallback<F>(
    absolute: PathBuf,
    canonicalize: F,
) -> Result<PathBuf>
where
    F: FnOnce(&Path) -> std::io::Result<PathBuf>,
{
    match canonicalize(&absolute) {
        Ok(canonical) => Ok(canonical),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(absolute),
        Err(error) => Err(anyhow::Error::new(error).context(format!(
            "cannot canonicalize directory {}",
            absolute.display()
        ))),
    }
}

#[cfg(unix)]
pub(crate) mod doubt;

/// Trusts ONE directory (container builds): an absolute canonical path, no
/// wildcard, no prefix, no list.
#[cfg(unix)]
pub(crate) const TRUST_DIR_VAR: &str = "MINDC_TRUST_DIR";

#[cfg(unix)]
pub(crate) fn effective_uid() -> u32 {
    unsafe extern "C" {
        safe fn geteuid() -> u32;
    }
    geteuid()
}

/// True when `MINDC_TRUST_DIR` names exactly this directory.
#[cfg(unix)]
pub(crate) fn trust_dir_is(canonical: &Path) -> bool {
    std::env::var_os(TRUST_DIR_VAR)
        .is_some_and(|t| Path::new(&t).is_absolute() && Path::new(&t) == canonical)
}

/// Why `md` is not trusted, or `None`: another owner than the effective uid,
/// writable by others, or writable by a group that is not private. A link
/// (always mode 0777) is judged by its owner only. A trusted `path` that another
/// account may still write by the rules of [`doubt`] gets a warning.
#[cfg(unix)]
pub(crate) fn distrust(path: &Path, md: &std::fs::Metadata) -> Option<String> {
    let why = distrust_as(md, effective_uid());
    if why.is_none() {
        doubt::warn(path, md);
    }
    why
}

/// [`distrust`] for the user `euid`, so a test can name a uid that is not the owner.
#[cfg(unix)]
pub(crate) fn distrust_as(md: &std::fs::Metadata, euid: u32) -> Option<String> {
    use std::os::unix::fs::MetadataExt;
    let mode = md.mode();
    if md.uid() != euid {
        return Some(format!("is owned by uid {}, not {euid}", md.uid()));
    }
    let writable_by = |bits, who: &str| {
        (!md.is_symlink() && mode & bits != 0).then(|| format!("is writable by {who}"))
    };
    writable_by(0o002, "others")
        .or_else(|| writable_by(0o020, "its group").filter(|_| !private_group(md.gid(), euid)))
}

/// A group is private only if it is the primary group of the user, names no
/// other member, and no other passwd entry that the host lists (`getpwent`) has
/// it. An account of a source the host does not enumerate is not seen: for that
/// [`doubt`] looks at the name of the group. `others` counts those entries and
/// the read errors.
// Linux has the one caller. The unit test of the rule runs on each host.
#[cfg(any(target_os = "linux", test))]
fn group_is_private(gid: u32, user: &str, primary: u32, members: &[String], others: u32) -> bool {
    gid == primary && others == 0 && members.iter().all(|m| m == user)
}

/// One lookup at a time: the account functions of libc share their buffers.
#[cfg(target_os = "linux")]
static ACCOUNTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The text of a string that libc owns.
///
/// # Safety
/// `p` points at a NUL-terminated string, and [`ACCOUNTS`] is held.
#[cfg(target_os = "linux")]
unsafe fn libc_text(p: *const libc::c_char) -> String {
    let text = unsafe { std::ffi::CStr::from_ptr(p) };
    text.to_string_lossy().into_owned()
}

/// [`group_is_private`] over libc lookups; a lookup that fails answers false, so
/// the caller refuses (as on a unix system other than Linux).
#[cfg(target_os = "linux")]
pub(crate) fn private_group(gid: u32, euid: u32) -> bool {
    let _one = ACCOUNTS.lock();
    unsafe {
        let (pw, gr) = (libc::getpwuid(euid), libc::getgrgid(gid));
        if pw.is_null() || gr.is_null() {
            return false;
        }
        let (user, primary, mut members, mut others) =
            (libc_text((*pw).pw_name), (*pw).pw_gid, Vec::new(), 0);
        while !(*(*gr).gr_mem.add(members.len())).is_null() {
            members.push(libc_text(*(*gr).gr_mem.add(members.len())));
        }
        libc::setpwent();
        loop {
            *libc::__errno_location() = 0;
            let entry = libc::getpwent();
            if entry.is_null() {
                others += u32::from(!matches!(*libc::__errno_location(), 0 | libc::ENOENT));
                break;
            }
            others += u32::from((*entry).pw_gid == gid && libc_text((*entry).pw_name) != user);
        }
        libc::endpwent();
        group_is_private(gid, &user, primary, &members, others)
    }
}

#[cfg(all(unix, not(target_os = "linux")))]
pub(crate) fn private_group(_gid: u32, _euid: u32) -> bool {
    false
}

/// Refuse a directory that supplies a project boundary (`marker` = `Mind.toml`
/// or `.git`) unless it is trusted: a manifest decides what a build writes and
/// compiles, so one owned by another user, or in a directory they can write,
/// must not govern a build (as `git` does with `safe.directory`).
///
/// Trusted: the marker (and what a link marker points at) and its directory
/// pass [`distrust`]. `MINDC_TRUST_DIR=<canonical directory>` trusts exactly
/// that directory.
pub(crate) fn require_trusted_project_dir(dir: &Path, marker: &str) -> Result<()> {
    #[cfg(not(unix))]
    return {
        let _ = (dir, marker);
        Ok(())
    };
    #[cfg(unix)]
    {
        let canonical = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
        if trust_dir_is(&canonical) {
            return Ok(());
        }
        let entry = dir.join(marker);
        let probes = [
            ("it", &entry, std::fs::symlink_metadata(&entry)),
            ("it", &entry, std::fs::metadata(&entry)),
            ("its directory", &dir.to_path_buf(), std::fs::metadata(dir)),
        ];
        for (what, path, probe) in probes {
            let why = match &probe {
                Ok(md) => distrust(path, md),
                Err(_) => Some("cannot be inspected".to_string()),
            };
            if let Some(why) = why {
                return Err(anyhow::anyhow!(
                    "refusing {}: {what} {why}. A project boundary must belong to you: take over \
                     the directory, or set {TRUST_DIR_VAR}={} to trust exactly that directory",
                    entry.display(),
                    canonical.display()
                ));
            }
        }
        Ok(())
    }
}

/// Whether the `Mind.toml` of `dir` governs a build: `false` for none, `true`
/// for a trusted one, an error for a refused one.
///
/// A standalone build removes its temporary manifest when it returns, so the
/// file can vanish between the two looks. A manifest that is gone after a
/// failed trust check is no project; anything still there, a dangling link
/// included, keeps the refusal.
fn manifest_governs(dir: &Path) -> Result<bool> {
    manifest_governs_with(dir, || {})
}

/// [`manifest_governs`] with a step between the two looks, so a test can play
/// the other build.
fn manifest_governs_with(dir: &Path, between: impl FnOnce()) -> Result<bool> {
    let manifest = dir.join("Mind.toml");
    if !manifest.exists() {
        return Ok(false);
    }
    between();
    let Err(refusal) = require_trusted_project_dir(dir, "Mind.toml") else {
        return Ok(true);
    };
    match std::fs::symlink_metadata(&manifest) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        _ => Err(refusal),
    }
}

/// True when `dir` is a mounted filesystem's root: its device differs from its
/// parent's.
pub(crate) fn is_mount_root(dir: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        matches!((std::fs::metadata(dir), std::fs::metadata(dir.join(".."))), (Ok(a), Ok(b)) if a.dev() != b.dev())
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        false
    }
}

/// The bare project scan: upward from the current directory to the first
/// `Mind.toml`, which must be trusted. It stops at the home directory and at a
/// mount point, so a manifest in a shared parent (`/tmp`) cannot govern a build
/// started below it.
pub(crate) fn scan_for_manifest() -> Result<PathBuf> {
    scan_for_manifest_from(std::env::current_dir()?, manifest_governs)
}

/// [`scan_for_manifest`] from `current`, with the manifest rule given.
fn scan_for_manifest_from(
    mut current: PathBuf,
    mut governs: impl FnMut(&Path) -> Result<bool>,
) -> Result<PathBuf> {
    let home = std::env::var_os("HOME").and_then(|h| Path::new(&h).canonicalize().ok());
    loop {
        if governs(&current)? {
            return Ok(current);
        }
        if home.as_deref() == Some(current.as_path()) || is_mount_root(&current) || !current.pop() {
            return Err(anyhow::Error::new(ManifestNotFound));
        }
    }
}

/// No `Mind.toml` found. A distinct error so a caller that reads "no project"
/// as `None` still propagates a REFUSED manifest, which is not the same fact.
#[derive(Debug)]
pub(crate) struct ManifestNotFound;

impl std::fmt::Display for ManifestNotFound {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Could not find Mind.toml in current directory or any parent")
    }
}

impl std::error::Error for ManifestNotFound {}

/// [`scan_for_manifest`] with "no manifest" as `None`; any other error stays.
pub(crate) fn find_project_root_if_any() -> Result<Option<PathBuf>> {
    match scan_for_manifest() {
        Ok(root) => Ok(Some(root)),
        Err(e) if e.downcast_ref::<ManifestNotFound>().is_some() => Ok(None),
        Err(e) => Err(e),
    }
}

/// `find_project_root` by the rule of the build lock (a temporary manifest is
/// never a project, `build_lock::governing_root`), for a command that reads the
/// project of the current directory without holding a build lock. Never call
/// it under a held lock: an in-doubt manifest takes that lock, and a build's
/// own temporary manifest is its project (the launcher fallback takes the locked root).
pub fn governing_project_root() -> Result<PathBuf> {
    // The search answers a root or an error, never `None`.
    let root = super::build_lock::governing_root(|| super::find_project_root().map(Some))?;
    root.ok_or_else(|| {
        anyhow::anyhow!("Could not find Mind.toml in current directory or any parent")
    })
}

/// Resolve the governing project root for an explicit source within a bounded
/// repository or a co-located scratch manifest.
pub fn find_project_root_for_file(entry_dir: &Path) -> Option<PathBuf> {
    find_project_root_for_file_checked(entry_dir).ok().flatten()
}

/// Fallible companion used by build and project-scope callers.
pub(crate) fn find_project_root_for_file_checked(entry_dir: &Path) -> Result<Option<PathBuf>> {
    let invocation_dir = std::env::current_dir().ok();
    find_project_root_for_file_checked_at(entry_dir, invocation_dir.as_deref())
}

/// Resolve an explicit entry against a caller-supplied invocation directory.
///
/// A source tree extracted from a git archive has no `.git` boundary. In that
/// one case, an invocation made from a directory containing `Mind.toml` may
/// still govern a nested entry, but only when the canonical entry directory
/// remains below that invocation directory. Passing `None` preserves the
/// historical standalone behavior and disables this archive-only fallback.
pub(crate) fn find_project_root_for_file_checked_at(
    entry_dir: &Path,
    invocation_dir: Option<&Path>,
) -> Result<Option<PathBuf>> {
    find_project_root_governed(entry_dir, invocation_dir, manifest_governs)
}

/// Say once that a `.git` which fails the trust rule bounds no project.
fn note_no_boundary(why: &anyhow::Error) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| eprintln!("note: no project boundary, the search goes on above it: {why}"));
}

/// [`find_project_root_for_file_checked_at`] with the manifest rule given. Any account can
/// put a `.git` into a shared folder above the entry, so one that fails the trust rule is
/// no boundary: it neither bounds the search nor stops the build. A manifest that would
/// govern keeps its refusal.
fn find_project_root_governed(
    entry_dir: &Path,
    invocation_dir: Option<&Path>,
    mut governs: impl FnMut(&Path) -> Result<bool>,
) -> Result<Option<PathBuf>> {
    let Some(entry_dir) = canonical_dir(entry_dir)? else {
        return Ok(None);
    };

    let invocation_dir = invocation_dir.map(canonical_dir).transpose()?.flatten();

    let mut git_root: Option<PathBuf> = None;
    let mut probe = entry_dir.clone();
    loop {
        if probe.join(".git").exists() {
            match require_trusted_project_dir(&probe, ".git") {
                Ok(()) => {
                    git_root = Some(probe.clone());
                    break;
                }
                Err(why) => note_no_boundary(&why),
            }
        }
        if !probe.pop() {
            break;
        }
    }

    match git_root {
        Some(root) => {
            let mut current = entry_dir.clone();
            loop {
                if governs(&current)? {
                    return Ok(Some(current));
                }
                if current == root {
                    return Ok(None);
                }
                if !current.pop() {
                    return Ok(None);
                }
            }
        }
        None => {
            if governs(&entry_dir)? {
                Ok(Some(entry_dir))
            } else if let Some(invocation_root) = invocation_dir {
                // The invocation root is the explicit trust boundary for an
                // archive checkout. Do not climb to an unrelated parent, and
                // canonicalise the manifest so a symlink cannot import a file
                // from outside that boundary.
                let manifest = invocation_root.join("Mind.toml");
                let manifest_inside = manifest
                    .canonicalize()
                    .map(|path| path.starts_with(&invocation_root))
                    .unwrap_or(false);
                if entry_dir.starts_with(&invocation_root)
                    && manifest_inside
                    && governs(&invocation_root)?
                {
                    Ok(Some(invocation_root))
                } else {
                    Ok(None)
                }
            } else {
                Ok(None)
            }
        }
    }
}

#[cfg(test)]
mod tests;
