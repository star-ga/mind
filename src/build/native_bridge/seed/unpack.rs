// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An embedded image as a file that can start, in a folder that only this user can open.

use super::CompilerElf;
use std::path::Path;

#[cfg(unix)]
mod safe_folder;

/// Write the embedded image `bytes` to a new directory that only this user can open.
pub(in crate::build::native_bridge) fn unpacked(bytes: &[u8]) -> Result<CompilerElf, String> {
    let temp = std::env::temp_dir();
    #[cfg(unix)]
    let temp = safe_folder::real_and_safe(&temp)?;
    let mut builder = tempfile::Builder::new();
    #[cfg(unix)]
    builder.permissions(std::os::unix::fs::PermissionsExt::from_mode(0o700));
    let dir = builder
        .prefix("mindc-native-seed-")
        .tempdir_in(&temp)
        .map_err(|e| format!("cannot create a directory for the embedded image: {e}"))?;
    let path = dir.path().join("stage1.elf");
    write_executable(&path, bytes).map_err(|e| {
        format!(
            "cannot unpack the embedded image to '{}': {e}",
            path.display()
        )
    })?;
    Ok(CompilerElf {
        path,
        _unpacked: Some(dir),
    })
}

/// Write `bytes` to a new file and mark it owner-executable. The writer is
/// closed before returning, so no writable descriptor is open at `execve`.
/// Not synced: the file is run once and then removed; an `fsync` cost 10 ms a build.
fn write_executable(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    f.write_all(bytes)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        f.set_permissions(std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}
