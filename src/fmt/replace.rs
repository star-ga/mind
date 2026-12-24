// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The one writer of the commands that change a source: `mindc fmt` and `mindc check --fix`.

use std::fs;
use std::path::Path;

use anyhow::{Context, ensure};

use crate::build::atomic_publish::publish_if;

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
