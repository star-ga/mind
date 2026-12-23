// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Publish bytes to a path, then make that path safe to execute.
//!
//! A concurrent spawn can fork while the writer is open and inherit the
//! writable descriptor. On Linux the later exec fails with "Text file busy"
//! until that inherited descriptor closes. The exclusive lock taken on the
//! writer is held by the inherited descriptor. The read-only lock waits for it.
//!
//! A publish never writes through a link: the bytes go to a NEW file made with `O_EXCL` next
//! to the destination and a rename puts it in place, replacing any link there.
//! [`confine_dir`] keeps the folder a build writes into inside the project.

use std::fs::{self, OpenOptions};
use std::hash::{BuildHasher, RandomState};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use fs2::FileExt;

#[cfg(test)]
thread_local! {
    /// Flushes of a publish that asked for one, counted by the tests only.
    static SYNCS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Write `data` to `dest` through a new exclusive temporary file and a rename; `mode` (unix
/// permission bits) is applied when given. `sync` flushes first (the native artifact skips it).
pub(crate) fn publish_bytes(dest: &Path, data: &[u8], mode: Option<u32>, sync: bool) -> Result<()> {
    publish_if(dest, data, mode, sync, || Ok(()))
}

/// [`publish_bytes`] with a last step before the rename: when `check` fails, `dest` stays as it is.
pub(crate) fn publish_if(
    dest: &Path,
    data: &[u8],
    mode: Option<u32>,
    sync: bool,
    check: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let dir = dest.parent().filter(|p| !p.as_os_str().is_empty());
    let dir = dir.unwrap_or(Path::new("."));
    let mut refusal = None;
    let (mut file, tmp) = (0..128)
        .find_map(|_| {
            // The hash has a random key: nobody can put an entry at the name before.
            let key = RandomState::new().hash_one(dest);
            let tmp = dir.join(format!(".mind-publish.{key:016x}.tmp"));
            let mut options = OpenOptions::new();
            // `create_new` is O_CREAT | O_EXCL: it fails on a link at the name.
            options.write(true).create_new(true);
            #[cfg(unix)]
            std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NOFOLLOW);
            let opened = options.open(&tmp).map(|f| (f, tmp));
            opened.map_err(|e| refusal = Some(e)).ok()
        })
        .ok_or_else(|| {
            let why = refusal.map_or_else(String::new, |e| format!(": {e}"));
            anyhow!(
                "cannot create a temporary file next to {}{why}",
                dest.display()
            )
        })?;
    #[cfg(unix)] // a replaced file keeps its mode
    let mode = mode.or_else(|| {
        use std::os::unix::fs::PermissionsExt;
        let md = fs::metadata(dest).ok()?;
        md.is_file().then(|| md.permissions().mode() & 0o777)
    });
    let staged = (|| -> Result<()> {
        file.write_all(data)?;
        #[cfg(unix)]
        if let Some(bits) = mode {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(fs::Permissions::from_mode(bits))?;
        }
        #[cfg(not(unix))]
        let _ = mode;
        #[cfg(test)]
        SYNCS.with(|c| c.set(c.get() + u64::from(sync)));
        sync.then(|| file.sync_all()).transpose()?;
        file.lock_exclusive()?;
        Ok(())
    })()
    .with_context(|| format!("write tmp {}", tmp.display()))
    .and_then(|()| check())
    .and_then(|()| {
        fs::rename(&tmp, dest)
            .with_context(|| format!("rename {} -> {}", tmp.display(), dest.display()))
    });
    drop(file);
    if let Err(e) = staged {
        let _ = fs::remove_file(&tmp); // the one entry this call made
        return Err(e);
    }
    let reader = OpenOptions::new()
        .read(true)
        .open(dest)
        .with_context(|| format!("reopen {}", dest.display()))?;
    reader
        .lock_exclusive()
        .with_context(|| format!("lock {}", dest.display()))?;
    Ok(())
}

pub(crate) fn write_atomic(dest: &Path, data: &[u8]) -> Result<()> {
    publish_bytes(dest, data, None, true)
}

/// Make `dir` and its missing parents with mode 0755 (the umask only removes bits).
pub(crate) fn make_dirs(dir: &Path) -> std::io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o755);
    builder.create(dir)
}

/// Make `dir` (below `root`) and return it canonical; every writer uses that
/// path. The deepest existing folder must resolve inside `root`: a link that
/// leads outside is refused BEFORE anything is created behind it. Each folder
/// below `root` must pass `identity::distrust` (unless `MINDC_TRUST_DIR` names
/// `root`): a folder another uid can write lets it swap a lower one for a link.
/// `create = false` only checks.
pub(crate) fn confine_dir(root: &Path, dir: &Path, create: bool) -> Result<PathBuf> {
    let root = if root.as_os_str().is_empty() {
        Path::new(".")
    } else {
        root
    };
    let canonical_root = root
        .canonicalize()
        .with_context(|| format!("cannot resolve project root {}", root.display()))?;
    let inside = |path: &Path| -> Result<PathBuf> {
        let real = path
            .canonicalize()
            .with_context(|| format!("cannot resolve {}", path.display()))?;
        if real.starts_with(&canonical_root) {
            return Ok(real);
        }
        Err(anyhow!(
            "output folder {} resolves outside the project root {} (to {})",
            path.display(),
            canonical_root.display(),
            real.display()
        ))
    };
    let mut existing = dir;
    while fs::symlink_metadata(existing).is_err() {
        existing = existing
            .parent()
            .ok_or_else(|| anyhow!("{} has no existing parent", dir.display()))?;
    }
    let real = inside(existing)?;
    #[cfg(unix)]
    if !crate::project::identity::trust_dir_is(&canonical_root) {
        for folder in real.ancestors().take_while(|f| *f != canonical_root) {
            if let Some(why) = crate::project::identity::distrust(&fs::symlink_metadata(folder)?) {
                return Err(anyhow!(
                    "refusing build folder {}: it {why}. Own it with mode 0755, or set {}={}",
                    folder.display(),
                    crate::project::identity::TRUST_DIR_VAR,
                    canonical_root.display()
                ));
            }
        }
    }
    if create {
        make_dirs(dir).with_context(|| format!("create folder {}", dir.display()))?;
        return inside(dir);
    }
    Ok(real.join(dir.strip_prefix(existing).unwrap_or(Path::new(""))))
}

/// The build never makes a link: unlink one at `leaf`, so a writer that opens
/// its output in place makes a plain file there (it would follow the link, and
/// create the file a dangling link names). A file or folder at `leaf` stays.
pub(crate) fn clear_link(leaf: &Path) -> std::io::Result<()> {
    match fs::symlink_metadata(leaf) {
        Ok(md) if md.file_type().is_symlink() => fs::remove_file(leaf),
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// [`clear_link`] for the output operand: `-o <p>`, `-o<p>`, `--output <p>`, `--output=<p>`.
pub(crate) fn clear_output_links<S: AsRef<std::ffi::OsStr>>(
    args: impl IntoIterator<Item = S>,
) -> std::io::Result<()> {
    let args: Vec<S> = args.into_iter().collect();
    for (i, arg) in args.iter().map(AsRef::as_ref).enumerate() {
        let text = arg.to_str().unwrap_or_default();
        let operand = match text {
            "-o" | "--output" => args.get(i + 1).map(AsRef::as_ref),
            _ => ["--output=", "-o"]
                .iter()
                .find_map(|prefix| text.strip_prefix(prefix))
                .map(std::ffi::OsStr::new),
        };
        operand.map_or(Ok(()), |o| clear_link(Path::new(o)))?;
    }
    Ok(())
}

/// A cache folder is a plain folder: create it, then refuse a link at the leaf.
pub(crate) fn create_plain_dir(dir: &Path) -> Result<()> {
    make_dirs(dir).with_context(|| format!("create {}", dir.display()))?;
    if !fs::symlink_metadata(dir)?.is_dir() {
        return Err(anyhow!(
            "{} must be a plain folder, not a link",
            dir.display()
        ));
    }
    Ok(())
}

#[cfg(all(test, unix))]
mod tests;
