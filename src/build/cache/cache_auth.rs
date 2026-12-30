// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The per-user key that binds a build cache entry to the user who wrote it.
//!
//! The cache lives in the project (`target/<t>/<o>/.cache`), and a project
//! tree can arrive from anyone. Digests stored next to an object prove only
//! that the two files agree. Each sidecar therefore carries an HMAC-SHA-256
//! under a random key in a private file of the user cache folder
//! (`<cache dir>/mind/build-cache.key`, mode 0600), outside every project.
//! An entry that this user's compiler did not write fails the check and
//! reads as a miss. A key that is missing, a link, another user's file, or
//! readable by others turns the cache off (fail closed: a fresh compile).
//! The owner, the mode and the open that follows no link are tests of a Unix
//! host. On Windows the access list of the user's cache folder guards the key.

use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Result, anyhow};

use super::sha::{hex, hmac_sha256};

pub(super) const KEY_LEN: usize = 32;
const KEY_FILE: &str = "build-cache.key";
const MAC_DOMAIN: &[u8] = b"mindc-cache-sidecar-v2";

/// The key of this user, read once per process. `create` makes it when it is
/// absent: the name of an entry needs it, so each build with a cache does. The
/// check of a sidecar only reads.
pub(crate) fn user_key(create: bool) -> Option<[u8; KEY_LEN]> {
    static KEY: OnceLock<[u8; KEY_LEN]> = OnceLock::new();
    if let Some(key) = KEY.get() {
        return Some(*key);
    }
    let dir = key_dir()?;
    let key = if create {
        load_or_create(&dir)
    } else {
        load(&dir.join(KEY_FILE))
    };
    let key = key.ok()?;
    Some(*KEY.get_or_init(|| key))
}

#[cfg(not(test))]
pub(super) fn key_dir() -> Option<PathBuf> {
    dirs::cache_dir().map(|dir| dir.join("mind"))
}

/// Unit tests keep their key in a folder of their own: the gate host's user
/// cache folder may be read-only, and a test never writes there.
#[cfg(test)]
pub(super) fn key_dir() -> Option<PathBuf> {
    let name = format!("mindc-cache-key-test-{}", std::process::id());
    Some(std::env::temp_dir().join(name))
}

/// HMAC of the fields of a sidecar, or of a name with a word for its kind in front. Each field is
/// length-framed, so no two field lists share bytes.
pub(crate) fn sidecar_mac(key: &[u8; KEY_LEN], fields: &[&[u8]]) -> String {
    let mut data = MAC_DOMAIN.to_vec();
    for field in fields {
        data.extend_from_slice(&(field.len() as u64).to_le_bytes());
        data.extend_from_slice(field);
    }
    hex(&hmac_sha256(key, &data))
}

/// Equal in time that does not depend on where the first difference is.
pub(crate) fn same_mac(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes()
            .zip(b.bytes())
            .fold(0u8, |acc, (x, y)| acc | (x ^ y))
            == 0
}

/// Read the key file: a regular file (not a link) of this user that others cannot read.
pub(crate) fn load(path: &Path) -> Result<[u8; KEY_LEN]> {
    let md = fs::symlink_metadata(path)?;
    if !md.is_file() {
        return Err(anyhow!("{} is not a regular file", path.display()));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if md.uid() != crate::project::identity::effective_uid() || md.mode() & 0o077 != 0 {
            return Err(anyhow!(
                "{} is not a private file of this user",
                path.display()
            ));
        }
    }
    let mut bytes = Vec::with_capacity(KEY_LEN + 1);
    open_no_follow(path)?
        .take(KEY_LEN as u64 + 1)
        .read_to_end(&mut bytes)?;
    bytes
        .try_into()
        .map_err(|_| anyhow!("{} does not hold a {KEY_LEN}-byte key", path.display()))
}

pub(super) fn open_no_follow(path: &Path) -> std::io::Result<fs::File> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NOFOLLOW);
    options.open(path)
}

/// Read the key in `dir`, or make it: a new random key goes to a private
/// temporary file, and a hard link publishes it without replacing a key that
/// a concurrent build made first.
pub(crate) fn load_or_create(dir: &Path) -> Result<[u8; KEY_LEN]> {
    let path = dir.join(KEY_FILE);
    if fs::symlink_metadata(&path).is_ok() {
        return load(&path);
    }
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(dir)?;
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = dir.join(format!(".{KEY_FILE}.{}.{n}.tmp", std::process::id()));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let written = options.open(&tmp).and_then(|mut file| {
        file.write_all(&random_key()?)?;
        file.sync_all()
    });
    let linked = written.and_then(|()| fs::hard_link(&tmp, &path));
    let _ = fs::remove_file(&tmp); // the one entry this call made
    match linked {
        Err(e) if e.kind() != std::io::ErrorKind::AlreadyExists => Err(e.into()),
        _ => load(&path),
    }
}

#[cfg(unix)]
pub(crate) fn random_key() -> std::io::Result<[u8; KEY_LEN]> {
    let mut key = [0u8; KEY_LEN];
    fs::File::open("/dev/urandom")?.read_exact(&mut key)?;
    Ok(key)
}

// shortcut: std's RandomState keys come from the OS generator (128 bits per
// process); upgrade to a direct OS call when a non-unix host ships a cache.
#[cfg(not(unix))]
pub(crate) fn random_key() -> std::io::Result<[u8; KEY_LEN]> {
    use std::hash::{BuildHasher, Hasher};
    let mut key = [0u8; KEY_LEN];
    for (i, chunk) in key.chunks_mut(8).enumerate() {
        let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
        hasher.write_usize(i);
        chunk.copy_from_slice(&hasher.finish().to_le_bytes());
    }
    Ok(key)
}
