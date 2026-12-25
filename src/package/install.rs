// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Install a `.mindpkg`. Each member must be a regular file with a plain name
//! and a matching `checksums` row in `package.toml`. Files go to new exclusive
//! temporary files, and are renamed into place only after every check passed,
//! so a refused package leaves nothing behind and no write follows a link.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use flate2::read::GzDecoder;
use sha2::{Digest, Sha256};
use tar::Archive;

use super::{
    MANIFEST_NAME, MAX_MANIFEST_BYTES, MindManifest, default_install_dir, inspect_package,
    member_name, packages_root, parse_manifest, read_capped, validate_identity,
};
use crate::build::atomic_publish::{confine_dir, publish_bytes};

/// Most bytes one install unpacks (all members together).
const MAX_UNPACKED_BYTES: u64 = 1 << 30;

pub fn install_package(path: &str, target_dir: &str) -> Result<()> {
    install_with_cap(path, target_dir, MAX_UNPACKED_BYTES)
}

fn install_with_cap(path: &str, target_dir: &str, cap: u64) -> Result<()> {
    let manifest = inspect_package(path)?;
    validate_identity(&manifest)?;
    let expected = expected_members(&manifest)?;
    let root = install_root(&manifest, target_dir)?;

    let mut staged = Staged(Vec::new());
    let (manifest_bytes, seen) = stage_members(path, &root, cap, &expected, &mut staged)?;
    if parse_manifest(&manifest_bytes)? != manifest {
        return Err(anyhow!(
            "{MANIFEST_NAME} changed while the package was read"
        ));
    }
    if let Some(missing) = expected.keys().find(|name| !seen.contains(*name)) {
        return Err(anyhow!(
            "package file {missing} listed in checksums is missing"
        ));
    }
    // Iterate by reference: on a failed rename, Drop still removes the temps left.
    for (tmp, dest) in &staged.0 {
        fs::rename(tmp, dest)
            .with_context(|| format!("rename {} -> {}", tmp.display(), dest.display()))?;
    }
    staged.0.clear();
    publish_bytes(
        &root.join(MANIFEST_NAME),
        &manifest_bytes,
        Some(0o644),
        true,
    )
}

/// Member name -> sha256 hex. `build_package` stores each listed file under
/// its file name, so that is the name the archive member carries.
fn expected_members(manifest: &MindManifest) -> Result<BTreeMap<String, String>> {
    let checksums = manifest
        .checksums
        .as_ref()
        .ok_or_else(|| anyhow!("{MANIFEST_NAME} has no checksums"))?;
    let mut expected = BTreeMap::new();
    for (listed, sum) in checksums {
        let name = Path::new(listed)
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| anyhow!("checksum row {listed} has no file name"))?;
        if name == MANIFEST_NAME || expected.insert(name.to_owned(), sum.clone()).is_some() {
            return Err(anyhow!("checksum row {listed} names a file twice"));
        }
    }
    Ok(expected)
}

/// An explicit target is the caller's choice; the default folder must resolve
/// below `~/.mind/packages` (a link there that leads outside is refused).
fn install_root(manifest: &MindManifest, target_dir: &str) -> Result<PathBuf> {
    if !target_dir.is_empty() {
        fs::create_dir_all(target_dir)?;
        return Path::new(target_dir)
            .canonicalize()
            .with_context(|| format!("cannot resolve {target_dir}"));
    }
    let packages = packages_root()?;
    fs::create_dir_all(&packages)?;
    confine_dir(&packages, &default_install_dir(manifest)?, true)
}

/// Temporary files of this install; the ones not renamed are removed on drop.
struct Staged(Vec<(PathBuf, PathBuf)>);

impl Drop for Staged {
    fn drop(&mut self) {
        for (tmp, _) in &self.0 {
            let _ = fs::remove_file(tmp); // only our own temp file; the install error is already returned
        }
    }
}

/// Read every member: the manifest into memory, each file into a staged temp
/// with its hash checked. Returns the manifest bytes and the file names seen.
fn stage_members(
    path: &str,
    root: &Path,
    cap: u64,
    expected: &BTreeMap<String, String>,
    staged: &mut Staged,
) -> Result<(Vec<u8>, BTreeSet<String>)> {
    let file = File::open(path).with_context(|| format!("unable to open package {path}"))?;
    let mut archive = Archive::new(GzDecoder::new(file));
    let (mut budget, mut seen, mut manifest) = (cap, BTreeSet::new(), None);
    for entry in archive.entries()? {
        let mut entry = entry?;
        let raw = entry.path()?.into_owned();
        let kind = entry.header().entry_type();
        if kind.is_dir() && raw.components().all(|c| c == std::path::Component::CurDir) {
            continue; // the `./` entry some tar tools write
        }
        if !kind.is_file() {
            return Err(anyhow!(
                "package entry {} is not a regular file",
                raw.display()
            ));
        }
        let name = member_name(&raw)?;
        if !seen.insert(name.clone()) {
            return Err(anyhow!("package entry {name} appears twice"));
        }
        if name == MANIFEST_NAME {
            let bytes = read_capped(&mut entry, MAX_MANIFEST_BYTES.min(budget))?;
            budget -= bytes.len() as u64;
            manifest = Some(bytes);
            continue;
        }
        let want = expected
            .get(&name)
            .ok_or_else(|| anyhow!("package file {name} has no checksum row"))?;
        let mode = entry.header().mode().unwrap_or(0o644) & 0o755;
        budget -= stage_one(&mut entry, root, &name, want, budget, mode, staged)?;
    }
    seen.remove(MANIFEST_NAME);
    Ok((
        manifest.ok_or_else(|| anyhow!("{MANIFEST_NAME} not found"))?,
        seen,
    ))
}

/// Copy one member into a new exclusive temp file next to its destination,
/// hashing as it goes. Returns the byte count.
fn stage_one(
    reader: &mut impl Read,
    root: &Path,
    name: &str,
    want: &str,
    limit: u64,
    mode: u32,
    staged: &mut Staged,
) -> Result<u64> {
    let tmp = root.join(format!(
        ".mind-pkg.{}.{}.tmp",
        std::process::id(),
        staged.0.len()
    ));
    // `create_new` is O_CREAT | O_EXCL: it fails on a link at the name.
    let mut out = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .with_context(|| format!("create {}", tmp.display()))?;
    staged.0.push((tmp, root.join(name)));
    let (mut hasher, mut total, mut buf) = (Sha256::new(), 0u64, vec![0u8; 64 * 1024]);
    let mut capped = reader.take(limit.saturating_add(1));
    loop {
        let n = capped.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total += n as u64;
        if total > limit {
            return Err(anyhow!("package is larger than {limit} unpacked bytes"));
        }
        hasher.update(&buf[..n]);
        out.write_all(&buf[..n])?;
    }
    if format!("{:x}", hasher.finalize()) != want {
        return Err(anyhow!("package file {name} does not match its checksum"));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        out.set_permissions(fs::Permissions::from_mode(mode))?;
    }
    #[cfg(not(unix))]
    let _ = mode;
    out.sync_all()?;
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpacked_bytes_cap_refuses_and_leaves_nothing() {
        let work = tempfile::tempdir().unwrap();
        let model = work.path().join("model.bin");
        fs::write(&model, vec![7u8; 4096]).unwrap();
        let m: MindManifest = toml::from_str(
            "name = \"capt\"\nversion = \"1\"\nauthors = []\nfiles = [\"model.bin\"]\n",
        )
        .unwrap();
        let pkg = work.path().join("p.mindpkg");
        let pkg = pkg.to_str().unwrap();
        super::super::build_package(pkg, &[model.to_str().unwrap()], &m).unwrap();

        let small = work.path().join("small");
        assert!(install_with_cap(pkg, small.to_str().unwrap(), 1024).is_err());
        assert_eq!(
            fs::read_dir(&small).unwrap().count(),
            0,
            "left files behind"
        );

        let big = work.path().join("big");
        install_with_cap(pkg, big.to_str().unwrap(), 1 << 20).unwrap();
        assert_eq!(fs::read(big.join("model.bin")).unwrap().len(), 4096);
    }
}
