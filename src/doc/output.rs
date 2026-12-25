// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Output folder and file writes of `mindc doc`.
//!
//! A write never goes through a link: each file is published with a new file
//! and a rename, and each page folder must resolve inside the output folder.
//! The default output folder must resolve inside the current folder.

use std::path::{Path, PathBuf};

use crate::build::atomic_publish::{confine_dir, make_dirs, publish_bytes};

/// The default `--out` folder, relative to the current folder.
pub(crate) const DEFAULT_OUT: &str = "target/doc";

/// Make the output folder and return it canonical.
pub(crate) fn prepare_out_dir(out: &Path) -> Result<PathBuf, String> {
    if out == Path::new(DEFAULT_OUT) {
        let cwd =
            std::env::current_dir().map_err(|e| format!("cannot read current directory: {e}"))?;
        return confine_dir(&cwd, &cwd.join(out), true).map_err(|e| format!("{e:#}"));
    }
    make_dirs(out).map_err(|e| format!("cannot create output dir {}: {e}", out.display()))?;
    out.canonicalize()
        .map_err(|e| format!("cannot resolve output dir {}: {e}", out.display()))
}

/// The path of page `rel` below the canonical `out_root`; its folder is made
/// and must resolve inside `out_root`.
pub(crate) fn page_path(out_root: &Path, rel: &str) -> Result<PathBuf, String> {
    let full = out_root.join(rel);
    let (Some(parent), Some(name)) = (full.parent(), full.file_name()) else {
        return Err(format!("bad page path {}", full.display()));
    };
    let real = confine_dir(out_root, parent, true).map_err(|e| format!("{e:#}"))?;
    Ok(real.join(name))
}

/// Write `data` to `path` with a new file and a rename.
pub(crate) fn write_file(path: &Path, data: &[u8]) -> Result<(), String> {
    publish_bytes(path, data, None, true)
        .map_err(|e| format!("cannot write {}: {e:#}", path.display()))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::symlink;
    use tempfile::TempDir;

    #[test]
    fn page_path_refuses_a_page_outside_the_output_folder() {
        let td = TempDir::new().unwrap();
        let out = td.path().join("out");
        fs::create_dir_all(&out).unwrap();
        let out = out.canonicalize().unwrap();
        assert!(page_path(&out, "../escape.html").is_err());
        assert!(page_path(&out, "/abs/escape.html").is_err());
        let ok = page_path(&out, "std/vec.html").unwrap();
        assert_eq!(ok, out.join("std/vec.html"));
    }

    #[test]
    fn write_file_replaces_a_link_and_leaves_its_target() {
        let td = TempDir::new().unwrap();
        let victim = td.path().join("victim");
        fs::write(&victim, "ORIGINAL").unwrap();
        let dest = td.path().join("index.html");
        symlink(&victim, &dest).unwrap();
        write_file(&dest, b"<html>").unwrap();
        assert_eq!(fs::read(&victim).unwrap(), b"ORIGINAL");
        assert_eq!(fs::read(&dest).unwrap(), b"<html>");
    }
}
