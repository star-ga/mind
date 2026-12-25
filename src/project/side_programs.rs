// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The programs beside the program of a project (one for each file of `tests/` and `bench/`),
//! and the status that `mindc run` gives for a program.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitStatus;

use anyhow::Result;

use super::build_refusals::defines_main;

/// The `.mind` files of `dir` whose name has `filter` in it, sorted. No folder, no files.
pub(super) fn find(dir: &Path, filter: Option<&str>) -> Result<Vec<PathBuf>> {
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut found: Vec<PathBuf> = fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "mind"))
        .filter(|p| {
            filter.is_none_or(|filter| {
                p.file_stem()
                    .is_some_and(|s| s.to_string_lossy().contains(filter))
            })
        })
        .collect();
    found.sort();
    Ok(found)
}

/// The entry of the build of `file`, which lies in the folder `dir` of the project root.
pub(super) fn entry_of(dir: &str, file: &Path) -> String {
    let name = file.file_name().unwrap_or_default();
    format!("{dir}/{}", name.to_string_lossy())
}

/// Where a build writes. A test or bench file gets a folder of its own below the profile folder,
/// so that its program never takes the place of the program of the project.
pub(super) fn placement(
    profile_dir: PathBuf,
    program_name: String,
    side_entry: Option<&str>,
) -> (PathBuf, String) {
    let Some(entry) = side_entry.map(Path::new) else {
        return (profile_dir, program_name);
    };
    let folder = entry.parent().and_then(Path::file_name).unwrap_or_default();
    let dir = profile_dir.join(format!(".{}-programs", folder.to_string_lossy()));
    let name = entry.file_stem().unwrap_or_default();
    (dir, name.to_string_lossy().into_owned())
}

/// The sources of a test or bench file: every other file with a `fn main` is a program of its own
/// and no part of this one.
pub(super) fn without_other_programs(sources: Vec<PathBuf>, entry: &Path) -> Vec<PathBuf> {
    let canonical = |path: &Path| path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let entry = canonical(entry);
    let mut kept = sources;
    // A file that cannot be read stays: the build reports it.
    kept.retain(|path| {
        canonical(path) == entry || !fs::read_to_string(path).is_ok_and(|text| defines_main(&text))
    });
    kept
}

/// The status of `mindc run`. A program that a signal stopped has no status of its own: name the
/// signal and give the status that a shell gives.
pub(super) fn exit_code(status: ExitStatus) -> i32 {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(signal) = status.signal() {
            eprintln!("error: the program was stopped by signal {signal}");
            return 128 + signal;
        }
    }
    status.code().unwrap_or(1)
}
