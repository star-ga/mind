// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Where the project build links an executable or an object.

use std::path::{Path, PathBuf};

use anyhow::Result;

use super::{BuildOptions, EmitKind};

/// The file that the link writes. An artifact asked for at another place than
/// `target/<profile>/<name>` is linked in a folder of its own there and moved from it, so the
/// program that stands at `<name>` is never written over, nor moved away. A `cdylib` is linked
/// at its requested path by its own route.
pub(super) fn of(
    project_root: &Path,
    target_dir: &Path,
    name: &str,
    opts: &BuildOptions,
) -> Result<PathBuf> {
    let derived = target_dir.join(name);
    let elsewhere = opts.out_path.as_ref().is_some_and(|out| *out != derived);
    if !elsewhere || opts.emit == EmitKind::Cdylib {
        return Ok(derived);
    }
    let folder = target_dir.join(".mind-out");
    Ok(crate::build::atomic_publish::confine_dir(project_root, &folder, true)?.join(name))
}
