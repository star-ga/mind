// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Entries of the runtime-support object cache.
//!
//! A cached object is linked into the user's binary, so an entry is used only
//! when its folder and file are the user's own and not writable by others, and
//! its bytes match the SHA-256 in the `<key>.o.sha256` sidecar. Anything else is
//! a miss: clang compiles the object again, and the output bytes do not change.
//! The folder is created with mode 0700.

use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use tempfile::NamedTempFile;

fn sidecar(obj: &Path) -> PathBuf {
    obj.with_extension("o.sha256")
}

fn digest(bytes: &[u8]) -> String {
    crate::build::cache::sha256_hex(bytes)
}

/// `user` is the effective uid when `None`; a test names another user.
#[cfg(unix)]
fn trusted(md: &std::fs::Metadata, user: Option<u32>) -> bool {
    use crate::project::identity::{distrust_as, doubt, effective_uid};
    let user = user.unwrap_or_else(effective_uid);
    // A miss costs one clang run, so a doubted group is a miss too.
    distrust_as(md, user).is_none() && !doubt::group_of_another_name(md, user)
}

// shortcut: no owner model off unix; the digest check still applies there.
#[cfg(not(unix))]
fn trusted(_md: &std::fs::Metadata, _user: Option<u32>) -> bool {
    true
}

/// A real folder that passes the owner check; a link is refused, its target is not judged.
fn trusted_dir(dir: &Path, user: Option<u32>) -> bool {
    std::fs::symlink_metadata(dir).is_ok_and(|md| md.is_dir() && trusted(&md, user))
}

/// Open `path` without following a final link, and accept only a regular file
/// that passes the owner check (judged on the open handle, not the path).
fn read_trusted_file(path: &Path, user: Option<u32>) -> Option<Vec<u8>> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    let mut file: File = opts.open(path).ok()?;
    let md = file.metadata().ok()?;
    if !md.is_file() || !trusted(&md, user) {
        return None;
    }
    let mut bytes = Vec::with_capacity(usize::try_from(md.len()).unwrap_or(0));
    file.read_to_end(&mut bytes).ok()?;
    Some(bytes)
}

/// The cached object at `path`, or `None` when the entry must not be used.
/// The entry must belong to `user`; `None` is the effective uid.
pub(super) fn read(path: &Path, user: Option<u32>) -> Option<Vec<u8>> {
    if !trusted_dir(path.parent()?, user) {
        return None;
    }
    let bytes = read_trusted_file(path, user)?;
    let want = read_trusted_file(&sidecar(path), user)?;
    (digest(&bytes).as_bytes() == want.trim_ascii()).then_some(bytes)
}

fn persist(dir: &Path, dest: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut tmp = NamedTempFile::new_in(dir)?;
    tmp.write_all(bytes)?;
    tmp.flush()?;
    // `persist` renames atomically on POSIX: a reader never sees a partial file.
    tmp.persist(dest).map_err(|e| e.error)?;
    Ok(())
}

/// Store `bytes` at `dest` and then its digest sidecar. A reader between the
/// two renames sees a digest mismatch, which is a miss.
pub(super) fn write(dest: &Path, bytes: &[u8]) -> io::Result<()> {
    let dir = dest
        .parent()
        .ok_or_else(|| io::Error::other("cache entry has no folder"))?;
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(dir)?;
    if !trusted_dir(dir, None) {
        return Err(io::Error::other("cache folder is a link or not private"));
    }
    persist(dir, dest, bytes)?;
    persist(dir, &sidecar(dest), digest(bytes).as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_entry_reads_back_only_with_its_digest() {
        let root = tempfile::tempdir().expect("tempdir");
        let obj = root.path().join("runtime-obj").join("k.o");
        write(&obj, b"object bytes").expect("write");
        assert_eq!(read(&obj, None).as_deref(), Some(&b"object bytes"[..]));
        std::fs::write(&obj, b"changed bytes").expect("change");
        assert_eq!(read(&obj, None), None, "a changed object is a miss");
        std::fs::remove_file(sidecar(&obj)).expect("drop sidecar");
        write(&obj, b"object bytes").expect("rewrite");
        std::fs::remove_file(sidecar(&obj)).expect("drop sidecar");
        assert_eq!(read(&obj, None), None, "an object with no digest is a miss");
    }

    #[cfg(unix)]
    #[test]
    fn a_folder_or_file_others_can_write_is_refused() {
        use std::os::unix::fs::PermissionsExt;
        let root = tempfile::tempdir().expect("tempdir");
        let dir = root.path().join("runtime-obj");
        let obj = dir.join("k.o");
        write(&obj, b"object bytes").expect("write");
        let mode = |p: &Path| std::fs::metadata(p).expect("metadata").permissions().mode();
        assert_eq!(mode(&dir) & 0o077, 0, "folder is created private");
        std::fs::set_permissions(&obj, std::fs::Permissions::from_mode(0o666)).expect("chmod");
        assert_eq!(read(&obj, None), None, "a file others can write is a miss");
        std::fs::set_permissions(&obj, std::fs::Permissions::from_mode(0o600)).expect("chmod");
        assert!(
            read(&obj, None).is_some(),
            "control: the same entry, private, is a hit"
        );
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o777)).expect("chmod");
        assert_eq!(
            read(&obj, None),
            None,
            "a folder others can write is a miss"
        );
        assert!(write(&obj, b"x").is_err(), "no write into such a folder");
    }

    #[cfg(unix)]
    #[test]
    fn an_entry_of_another_user_is_refused() {
        use std::os::unix::fs::MetadataExt;
        let root = tempfile::tempdir().expect("tempdir");
        let obj = root.path().join("runtime-obj").join("k.o");
        write(&obj, b"object bytes").expect("write");
        let owner = std::fs::metadata(&obj).expect("metadata").uid();
        let (owner, other) = (Some(owner), Some(owner.wrapping_add(1)));
        assert!(read(&obj, owner).is_some(), "control: the owner reads it");
        assert_eq!(read(&obj, other), None, "the folder of another user");
        assert!(
            read_trusted_file(&obj, owner).is_some(),
            "control: its file"
        );
        assert_eq!(
            read_trusted_file(&obj, other),
            None,
            "a file of another user"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_folder_reached_through_a_link_is_refused() {
        use std::os::unix::fs::PermissionsExt;
        let root = tempfile::tempdir().expect("tempdir");
        let real = root.path().join("shared");
        write(&real.join("k.o"), b"object bytes").expect("write");
        assert!(read(&real.join("k.o"), None).is_some(), "control: a hit");
        std::fs::set_permissions(&real, std::fs::Permissions::from_mode(0o777)).expect("chmod");
        let link = root.path().join("runtime-obj");
        std::os::unix::fs::symlink(&real, &link).expect("symlink");
        assert_eq!(
            read(&link.join("k.o"), None),
            None,
            "a linked folder is a miss"
        );
        assert!(
            write(&link.join("k.o"), b"x").is_err(),
            "no write through it"
        );
    }
}
