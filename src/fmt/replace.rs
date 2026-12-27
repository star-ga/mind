// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The one writer of the commands that change a source, `mindc fmt` and `mindc check --fix`, and
//! the reader of both, of `mindc check`, and of the project files beside the sources.

use std::fs;
use std::io::{self, Read as _};
use std::path::Path;

use anyhow::{Context, ensure};

use crate::build::atomic_publish::publish_if;

/// The text of a source, a manifest or an ignore file.
pub(crate) fn read_source(path: &Path) -> io::Result<String> {
    let mut text = String::new();
    open_regular(path)?.read_to_string(&mut text)?;
    Ok(text)
}

/// Open a file for a read. A pipe and a device can have no end, so only a regular file is right; a
/// folder gives the error of its read. In MIND: `read_in` of tools/fmt/fmt_sys.mind.
pub(crate) fn open_regular(path: &Path) -> io::Result<fs::File> {
    let mut options = fs::OpenOptions::new();
    options.read(true);
    // The open of a pipe with no writer comes back at once.
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NONBLOCK);
    let file = match options.open(path) {
        // Another program holds a lease on the file and ends it now. Only a file has a lease.
        Err(e) if e.kind() == io::ErrorKind::WouldBlock => fs::File::open(path)?,
        file => file?,
    };
    let kind = file.metadata()?.file_type();
    if !kind.is_file() && !kind.is_dir() {
        return Err(io::Error::other("it is no regular file"));
    }
    Ok(file)
}

/// Put `new` in the source file `path` in one step. A link stays a link, the file keeps its mode,
/// and no file of the user has the name of the temporary one.
///
/// `read` is the text that `new` was made from. The file is read again as the last step before
/// the rename. If another program saved it in the meantime, its text stays and the call fails.
///
/// shortcut: a save between that second read and the rename is still lost. The system has no
/// rename that compares the content, and an editor takes no lock that this call could ask for.
pub(crate) fn replace_source(path: &Path, read: &str, new: &str) -> Result<(), String> {
    let target = fs::canonicalize(path).map_err(|e| format!("cannot write: {e}"))?;
    let is_unchanged = || {
        #[cfg(test)]
        tests::before_the_second_read();
        let now = fs::read(&target).context("cannot read it again")?;
        ensure!(
            now == read.as_bytes(),
            "the file changed after it was read, so it stays as it is now"
        );
        Ok(())
    };
    publish_if(&target, new.as_bytes(), None, true, is_unchanged)
        .map_err(|e| format!("cannot write: {e:#}"))
}

#[cfg(test)]
mod tests;
