// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Only the compile host is linked today. A `[targets.<name>] target` that names another system is
//! refused on each build route before a file is written.

use anyhow::{Result, anyhow};

use super::ProjectManifest;

/// Refuse the `triple` of the target block `block` when it does not name the host.
pub(crate) fn refuse(block: &str, triple: Option<&str>) -> Result<()> {
    let Some(triple) = triple else {
        return Ok(());
    };
    let requested = crate::target::Target::from_triple(triple)?;
    let host = crate::target::Target::host();
    if requested == host {
        return Ok(());
    }
    Err(anyhow!(
        "target `{block}` requests cross-compilation to `{triple}`, but only the host target \
         (`{}`) is wired today; cross-target native codegen is landing per {{arch}}×{{os}} \
         incrementally",
        host.llvm_triple()
    ))
}

/// [`refuse`] for the block of `manifest` that a build selects; `None` is the default block.
pub(crate) fn refuse_block(manifest: &ProjectManifest, selected: Option<&str>) -> Result<()> {
    let block = selected.unwrap_or(super::DEFAULT_TARGET_BLOCK);
    let triple = manifest.targets.get(block);
    refuse(block, triple.and_then(|cfg| cfg.target.as_deref()))
}
