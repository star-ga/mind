// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The C functions that a shared library holds. The host program may link the same C file, and the
//! state of that file is then in the copy of the host. So a reference of the library to a name of
//! its C code goes to the first definition of the process, as between two C libraries. The
//! functions of MIND stay bound to the library (`-Bsymbolic-functions`).
//
// Rust today; the MIND replacement is the link step of the self-hosted driver.

use std::collections::BTreeSet;
use std::io::Write;
use std::path::PathBuf;

use anyhow::{Context, Result, anyhow};

use super::UNIT;

/// Leave the names that the C `objects` define open in the shared link of the open unit. The file
/// is the list for the linker: keep it until the link is done.
pub(crate) fn keep_open(objects: &[PathBuf]) -> Result<Option<tempfile::NamedTempFile>> {
    let names = defined(objects).unwrap_or_else(|e| {
        eprintln!(
            "warning[build]: {e}: a host program that links a C file of this library too has a \
             state of its own for it"
        );
        BTreeSet::new()
    });
    if names.is_empty() {
        return Ok(None);
    }
    let mut list = tempfile::NamedTempFile::new().context("cannot create the list of C names")?;
    writeln!(list, "{{")?;
    for name in &names {
        writeln!(list, "  {name};")?;
    }
    writeln!(list, "}};")?;
    let path = list.path().to_path_buf();
    UNIT.with(|u| {
        if let Some(unit) = u.borrow_mut().as_mut() {
            unit.open_names = Some(path);
        }
    });
    Ok(Some(list))
}

/// The linker argument for the list of [`keep_open`]; none for a library without C code.
pub(super) fn args() -> Vec<String> {
    let list = UNIT.with(|u| u.borrow().as_ref().and_then(|unit| unit.open_names.clone()));
    let arg = |path: PathBuf| format!("-Wl,--dynamic-list={}", path.display());
    list.map(arg).into_iter().collect()
}

/// The global names that `objects` define.
pub(in crate::project) fn defined(objects: &[PathBuf]) -> Result<BTreeSet<String>> {
    if objects.is_empty() {
        return Ok(BTreeSet::new());
    }
    let out = crate::project::child_env::command("nm")
        .args(["-P", "-g"])
        .args(objects)
        .output()
        .context("cannot run nm on the C objects")?;
    if !out.status.success() {
        let text = String::from_utf8_lossy(&out.stderr);
        return Err(anyhow!("nm cannot read the C objects: {}", text.trim_end()));
    }
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let names = text.lines().filter_map(|line| {
        // `name T value size` per symbol; a listing of more objects has a `file.o:` head for each.
        let mut fields = line.split_whitespace();
        let (name, kind) = (fields.next()?, fields.next()?);
        (kind.len() == 1 && !matches!(kind, "U" | "w" | "v")).then(|| name.to_string())
    });
    Ok(names.collect())
}
