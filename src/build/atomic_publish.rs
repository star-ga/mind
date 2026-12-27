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

#[cfg(test)]
thread_local! {
    /// Flushes of a publish that asked for one, counted by the tests only.
    static SYNCS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Refuse an output that is a folder, a device, a pipe or a socket, also behind a link. A finished
/// file is renamed onto its name, which would take `/dev/null` from every program of the machine.
pub(crate) fn refuse_special(dest: &Path) -> Result<()> {
    if fs::metadata(dest).is_ok_and(|md| !md.is_file()) {
        return Err(anyhow!(
            "the output `{}` is no ordinary file, and the finished file would take its place: name \
             a file (`mindc check` builds nothing)",
            dest.display()
        ));
    }
    Ok(())
}

/// The output `dest` that the caller wrote, with its folder made; no device is one.
pub(crate) fn written_output(folder: &Path, dest: &Path) -> Result<PathBuf> {
    refuse_special(dest)?;
    fs::create_dir_all(folder)
        .with_context(|| format!("create output dir {}", folder.display()))?;
    Ok(dest.to_path_buf())
}

/// Write `data` to `dest` through a new exclusive temporary file and a rename.
/// A requested `mode` (unix permission bits) is the creation mode, so the
/// umask applies; with none, a replaced plain file gives it (`kept_mode`; a link gives none). `sync`
/// flushes first (the native artifact skips it).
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
    refuse_special(dest)?;
    let dir = dest.parent().filter(|p| !p.as_os_str().is_empty());
    let dir = dir.unwrap_or(Path::new("."));
    #[cfg(unix)] // with no `mode`, the file that is replaced gives it
    let old = mode.is_none().then(|| fs::symlink_metadata(dest).ok());
    #[cfg(unix)]
    let old = old.flatten().filter(fs::Metadata::is_file);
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
            #[cfg(unix)]
            if let Some(bits) = mode.or(old.is_some().then_some(0o600)) {
                std::os::unix::fs::OpenOptionsExt::mode(&mut options, bits);
            }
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
    let staged = (|| -> Result<()> {
        file.write_all(data)?;
        #[cfg(unix)]
        if let Some(old) = &old {
            use std::os::unix::fs::{MetadataExt, PermissionsExt};
            let new = file.metadata()?;
            let same = (old.uid() == new.uid(), old.gid() == new.gid());
            let bits = kept_mode(old.mode() & 0o777, same.0, same.1);
            file.set_permissions(fs::Permissions::from_mode(bits))?;
        }
        #[cfg(not(unix))]
        let _ = mode;
        #[cfg(test)]
        SYNCS.with(|c| c.set(c.get() + u64::from(sync)));
        sync.then(|| file.sync_all()).transpose()?;
        lock_briefly(&file)?;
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
    lock_briefly(&reader).with_context(|| format!("lock {}", dest.display()))?;
    Ok(())
}

/// The mode of the new file that replaces one with the mode `bits`. In another group, the
/// group and the others get only the rights that all three classes had. In the same group
/// they keep theirs; with another owner each has at most the rights of the old owner, who
/// is one of them now. So nobody gains a right.
/// MIND twin: `kept_rights` in tools/fmt/fmt_replace.mind.
#[cfg(unix)]
fn kept_mode(bits: u32, same_owner: bool, same_group: bool) -> u32 {
    let owner = bits >> 6;
    match (same_owner, same_group) {
        (true, true) => bits,
        (false, true) => bits & (owner * 0o111),
        (_, false) => (owner << 6) | ((bits & (bits >> 3) & owner) * 0o11),
    }
}

/// The publish locks only wait out a writer descriptor that a concurrent fork
/// inherited, which closes at that child's exec. Another account that holds a
/// lock on the readable file must not stall the build, so the wait stops at 2 s
/// and the publish goes on unlocked: the file is complete and in place, and the
/// one risk left is an exec of it that fails with ETXTBSY, an error and never a
/// wrong file.
pub(crate) fn lock_briefly(file: &fs::File) -> std::io::Result<()> {
    use crate::project::build_lock::{BRIEF_WAIT, try_lock_for};
    try_lock_for(file, BRIEF_WAIT).map(drop)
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
/// leads outside is refused BEFORE anything is created behind it. A link below
/// `root` that stays inside is refused too: it can name a folder that the project
/// does not track, so a derived path is made of plain names only. Each folder
/// below `root` must pass `identity::distrust` (unless `MINDC_TRUST_DIR` names
/// `root`): a folder another uid can write lets it swap a lower one for a link.
/// `create = false` only checks.
pub(crate) fn confine_dir(root: &Path, dir: &Path, create: bool) -> Result<PathBuf> {
    let given = root;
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
        if !real.starts_with(&canonical_root) {
            return Err(anyhow!(
                "output folder {} resolves outside the project root {} (to {})",
                path.display(),
                canonical_root.display(),
                real.display()
            ));
        }
        let mut below = path.ancestors().take_while(|part| *part != given);
        if let Some(link) = below.find(|part| part.is_symlink()) {
            return Err(anyhow!(
                "output folder {} goes through the link {} (to {}): put a plain folder there",
                path.display(),
                link.display(),
                real.display()
            ));
        }
        Ok(real)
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
            if let Some(why) =
                crate::project::identity::distrust(folder, &fs::symlink_metadata(folder)?)
            {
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
        if let Some(output) = operand.map(Path::new) {
            refuse_special(output).map_err(std::io::Error::other)?;
            clear_link(output)?;
        }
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
