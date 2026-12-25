// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The environment of the programs mindc starts: a user program (`run`, `test`,
//! `bench`), the C compiler and linker, the MLIR tools and `git`. None of them
//! needs the evidence signing seeds, so no child process inherits them.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use crate::ir::compact::v3::{evidence, mldsa, slhdsa};

/// Every environment variable that carries an evidence signing seed.
pub(crate) const SIGNING_SEED_VARS: [&str; 4] = [
    mldsa::ENV_MLDSA87_SEED,
    slhdsa::ENV_SLHDSA_SEED,
    evidence::ENV_MLDSA_SEED,
    evidence::ENV_ED25519_SEED,
];

/// `Command::new(program)` without the signing seeds in the child environment.
pub(crate) fn command(program: impl AsRef<OsStr>) -> Command {
    let mut cmd = Command::new(program);
    scrub(&mut cmd);
    cmd
}

/// The output of `program --version`, started through [`command`].
pub(crate) fn version_output(program: impl AsRef<OsStr>) -> std::io::Result<Output> {
    command(program).arg("--version").output()
}

/// Remove the signing seeds from the environment `cmd` gives its child.
pub(crate) fn scrub(cmd: &mut Command) -> &mut Command {
    for name in SIGNING_SEED_VARS {
        cmd.env_remove(name);
    }
    cmd
}

/// `path` as a C compiler reads it. On Windows `canonicalize` puts `\\?\` in front of the drive,
/// and gcc does not find such a file.
pub(crate) fn tool_path(path: &Path) -> PathBuf {
    if cfg!(windows) {
        without_verbatim(path)
    } else {
        path.to_path_buf()
    }
}

fn without_verbatim(path: &Path) -> PathBuf {
    let rest = path.to_str().and_then(|p| p.strip_prefix(r"\\?\"));
    let drive = rest.filter(|p| p.as_bytes().get(1) == Some(&b':'));
    drive.map_or_else(|| path.to_path_buf(), PathBuf::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_prefix_in_front_of_a_drive_goes_away() {
        for (path, want) in [
            (r"\\?\C:\a\helper.c", r"C:\a\helper.c"),
            (r"\\?\UNC\host\a.c", r"\\?\UNC\host\a.c"),
            (r"C:\a.c", r"C:\a.c"),
            ("/tmp/a.c", "/tmp/a.c"),
        ] {
            assert_eq!(without_verbatim(Path::new(path)), Path::new(want));
        }
    }
}
