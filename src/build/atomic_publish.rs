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
//! A publish never writes through a link: the bytes go to a NEW file made with
//! `O_EXCL` next to the destination and a rename puts it in place, replacing any
//! link there. [`confine_dir`] keeps the folder a build writes into inside the
//! project.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, anyhow};
use fs2::FileExt;

/// Write `data` to `dest` through a new exclusive temporary file and a rename;
/// `mode` (unix permission bits) is applied to the new file when given. The bytes
/// are flushed to disk before the rename, so a power loss never leaves a renamed
/// file without its data.
pub(crate) fn publish_bytes(dest: &Path, data: &[u8], mode: Option<u32>) -> Result<()> {
    publish_with(dest, data, mode, true)
}

/// Like [`publish_bytes`] without the flush to disk: the same exclusive temporary
/// file, rename and link replacement, so a process that dies leaves the old file or
/// the new one, never a partial one. A power loss may leave the new name with no
/// data. For a rebuildable build product that a compile writes once and a later
/// build replaces (the native artifact, as `std::fs::write` wrote it before); the
/// flush cost 3 ms of a 350 ms native build.
pub(crate) fn publish_bytes_unsynced(dest: &Path, data: &[u8], mode: Option<u32>) -> Result<()> {
    publish_with(dest, data, mode, false)
}

/// Flushes of a publish that asked for one, counted by the tests only.
#[cfg(test)]
thread_local! {
    static SYNCS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn publish_with(dest: &Path, data: &[u8], mode: Option<u32>, sync: bool) -> Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = dest.parent().filter(|p| !p.as_os_str().is_empty());
    let dir = dir.unwrap_or(Path::new("."));
    let (mut file, tmp) = (0..128)
        .find_map(|_| {
            let name = format!(
                ".mind-publish.{}.{}.tmp",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            );
            let tmp = dir.join(name);
            // `create_new` is O_CREAT | O_EXCL: it fails on a link at the name.
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp)
                .ok()
                .map(|f| (f, tmp))
        })
        .ok_or_else(|| anyhow!("cannot create a temporary file next to {}", dest.display()))?;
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
        if sync {
            #[cfg(test)]
            SYNCS.with(|c| c.set(c.get() + 1));
            file.sync_all()?;
        }
        file.lock_exclusive()?;
        Ok(())
    })()
    .with_context(|| format!("write tmp {}", tmp.display()))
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
    publish_bytes(dest, data, None)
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
mod tests {
    use super::*;
    use std::os::unix::fs::{PermissionsExt, symlink};
    use tempfile::TempDir;

    #[test]
    fn publish_replaces_a_file_link_and_leaves_its_target() {
        let td = TempDir::new().unwrap();
        let victim = td.path().join("victim");
        fs::write(&victim, "ORIGINAL").unwrap();
        let dest = td.path().join("artifact");
        symlink(&victim, &dest).unwrap();
        publish_bytes(&dest, b"NEW", Some(0o755)).unwrap();
        assert_eq!(fs::read(&victim).unwrap(), b"ORIGINAL");
        assert_eq!(fs::read(&dest).unwrap(), b"NEW");
        assert!(
            !fs::symlink_metadata(&dest)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(
            fs::metadata(&dest).unwrap().permissions().mode() & 0o777,
            0o755
        );
    }

    #[test]
    fn unsynced_publish_replaces_a_link_keeps_the_mode_and_skips_the_flush() {
        let td = TempDir::new().unwrap();
        let victim = td.path().join("victim");
        fs::write(&victim, "ORIGINAL").unwrap();
        let dest = td.path().join("artifact");
        symlink(&victim, &dest).unwrap();
        let syncs = || SYNCS.with(std::cell::Cell::get);
        let before = syncs();
        publish_bytes_unsynced(&dest, b"NEW", Some(0o755)).unwrap();
        assert_eq!(syncs(), before, "the unsynced publish flushed");
        publish_bytes(&dest, b"NEWER", Some(0o755)).unwrap();
        assert_eq!(syncs(), before + 1, "the synced publish did not flush");
        assert_eq!(fs::read(&victim).unwrap(), b"ORIGINAL");
        assert_eq!(fs::read(&dest).unwrap(), b"NEWER");
        assert_eq!(
            fs::metadata(&dest).unwrap().permissions().mode() & 0o777,
            0o755
        );
        let left: Vec<_> = fs::read_dir(td.path()).unwrap().flatten().collect();
        assert_eq!(left.len(), 2, "a temporary file was left behind");
    }

    #[test]
    fn publish_keeps_the_mode_of_the_file_it_replaces() {
        let td = TempDir::new().unwrap();
        let dest = td.path().join("manifest");
        fs::write(&dest, "OLD").unwrap();
        fs::set_permissions(&dest, fs::Permissions::from_mode(0o640)).unwrap();
        publish_bytes(&dest, b"NEW", None).unwrap();
        let mode = fs::metadata(&dest).unwrap().permissions().mode() & 0o777;
        assert_eq!((fs::read(&dest).unwrap(), mode), (b"NEW".to_vec(), 0o640));
    }

    #[test]
    fn write_atomic_does_not_follow_a_link_at_the_old_tmp_name() {
        let td = TempDir::new().unwrap();
        let victim = td.path().join("victim");
        fs::write(&victim, "ORIGINAL").unwrap();
        let dest = td.path().join("manifest.json");
        // The fixed sibling name the previous writer used.
        symlink(&victim, dest.with_extension("tmp")).unwrap();
        write_atomic(&dest, b"{}").unwrap();
        assert_eq!(fs::read(&victim).unwrap(), b"ORIGINAL");
        assert_eq!(fs::read(&dest).unwrap(), b"{}");
    }

    #[test]
    fn publish_leaves_no_temporary_file_when_the_rename_fails() {
        let td = TempDir::new().unwrap();
        let dest = td.path().join("dir_in_the_way");
        fs::create_dir(&dest).unwrap();
        assert!(publish_bytes(&dest, b"x", None).is_err());
        let left: Vec<_> = fs::read_dir(td.path()).unwrap().flatten().collect();
        assert_eq!(left.len(), 1, "a temporary file was left behind");
    }

    #[test]
    fn confine_dir_refuses_a_link_that_leads_outside_and_creates_nothing_behind_it() {
        let td = TempDir::new().unwrap();
        let root = td.path().join("proj");
        let outside = td.path().join("outside");
        fs::create_dir_all(&root).unwrap();
        fs::create_dir_all(&outside).unwrap();
        symlink(&outside, root.join("target")).unwrap();
        let err = confine_dir(&root, &root.join("target/debug"), true).unwrap_err();
        assert!(
            format!("{err:#}").contains("resolves outside the project root"),
            "{err:#}"
        );
        assert_eq!(fs::read_dir(&outside).unwrap().count(), 0);
    }

    #[test]
    fn confine_dir_allows_an_inside_link_and_a_linked_root() {
        let td = TempDir::new().unwrap();
        let root = td.path().join("proj");
        fs::create_dir_all(root.join("real_target")).unwrap();
        symlink(root.join("real_target"), root.join("target")).unwrap();
        let got = confine_dir(&root, &root.join("target/debug"), true).unwrap();
        assert!(got.is_dir());
        assert!(got.starts_with(root.canonicalize().unwrap()));
        let alias = td.path().join("alias");
        symlink(&root, &alias).unwrap();
        confine_dir(&alias, &alias.join("target/debug"), true).unwrap();
    }

    #[test]
    fn confine_dir_check_only_does_not_create() {
        let td = TempDir::new().unwrap();
        let root = td.path().join("proj");
        fs::create_dir_all(&root).unwrap();
        confine_dir(&root, &root.join("target/cpu/debug/.cache"), false).unwrap();
        assert!(!root.join("target").exists());
    }

    #[test]
    fn clear_output_links_clears_each_spelling_of_the_output_operand() {
        let td = TempDir::new().unwrap();
        let victim = td.path().join("victim");
        fs::write(&victim, "ORIGINAL").unwrap();
        let plant = |name: &str| {
            let leaf = td.path().join(name);
            symlink(&victim, &leaf).unwrap();
            leaf.display().to_string()
        };
        let (a, b, c, d, e) = (plant("a"), plant("b"), plant("c"), plant("d"), plant("e"));
        let spellings: [(&str, Vec<String>); 4] = [
            ("a", vec!["-o".into(), a.clone()]),
            ("b", vec![format!("-o{b}")]),
            ("c", vec!["--output".into(), c.clone()]),
            ("d", vec![format!("--output={d}")]),
        ];
        // Control: an operand that no output flag names is left alone.
        clear_output_links(["-c".to_string(), e.clone()]).unwrap();
        assert!(
            fs::symlink_metadata(&e).is_ok(),
            "cleared a link no flag named"
        );
        for (name, args) in spellings {
            clear_output_links(&args).unwrap();
            let gone = fs::symlink_metadata(td.path().join(name)).is_err();
            assert!(gone, "{args:?} left the link in place");
        }
        assert_eq!(fs::read(&victim).unwrap(), b"ORIGINAL");
    }

    #[test]
    fn confine_dir_returns_the_canonical_folder_and_refuses_one_others_can_write() {
        let td = TempDir::new().unwrap();
        let root = td.path().join("proj");
        fs::create_dir_all(root.join("real_target")).unwrap();
        symlink(root.join("real_target"), root.join("target")).unwrap();
        let got = confine_dir(&root, &root.join("target/debug"), true).unwrap();
        assert_eq!(got, root.canonicalize().unwrap().join("real_target/debug"));
        let mode = fs::metadata(&got).unwrap().permissions().mode() & 0o777;
        assert_eq!(
            mode & 0o022,
            0,
            "a folder the build made is group or world writable"
        );
        fs::set_permissions(&got, fs::Permissions::from_mode(0o777)).unwrap();
        let err = confine_dir(&root, &root.join("target/debug"), true).unwrap_err();
        assert!(format!("{err:#}").contains("writable by others"), "{err:#}");
    }

    #[test]
    fn create_plain_dir_refuses_a_link_leaf() {
        let td = TempDir::new().unwrap();
        let real = td.path().join("real");
        fs::create_dir_all(&real).unwrap();
        let link = td.path().join("objects");
        symlink(&real, &link).unwrap();
        assert!(create_plain_dir(&link).is_err());
        assert!(create_plain_dir(&td.path().join("fresh/objects")).is_ok());
    }
}
