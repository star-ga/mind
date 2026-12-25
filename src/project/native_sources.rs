// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Manifest-declared native C-ABI runtime sources (`[targets.*].native_sources`).
//!
//! A project whose `.mind` modules call C-ABI runtime shims (registered in
//! `STD_SURFACE_INTRINSICS`, lowered to `func.call @__mind_nerve_*`) lists the C
//! files that define them; their objects join the executable link, so those
//! symbols are DEFINED at link time instead of failing the native link and
//! dropping to a launcher stub. An absent or empty list adds no object, which
//! keeps the link byte-identical to the historical one (keystone-safe).
//!
//! They are compiled before the `.mind` sources: the names the C code calls
//! feed the internal-linkage plan (`private_linkage`), so a fn C calls keeps
//! its global symbol.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow};

use super::build_input_snapshot::BuildInputSnapshot;
use super::link::c_names::defined;
use super::path_deps::{defined_in_text, linked_c, mind_functions};
use super::private_linkage::native_undefined;
use super::{EmitKind, TargetConfig};
use crate::eval::mlir_build;

/// Compile each declared native source to `target/obj/__native_<stem>.o`
/// (`object_names`) and
/// return the objects in declaration order. The sources come from the build's input
/// snapshot when one was captured, else from the target's manifest list (relative to
/// `project_root`).
pub(super) fn compile(
    project_root: &Path,
    supplied: Option<&BuildInputSnapshot>,
    target_config: Option<&TargetConfig>,
    emit: EmitKind,
    entry: &str,
) -> Result<Vec<PathBuf>> {
    let declared = target_config
        .and_then(|cfg| cfg.native_sources.as_deref())
        .unwrap_or_default();
    let sources: Vec<PathBuf> = match supplied {
        Some(inputs) => inputs
            .native_source_paths()
            .map(Path::to_path_buf)
            .collect(),
        None => {
            let kept = target_config.and_then(|cfg| cfg.sources.as_deref());
            linked_c(project_root, emit, entry, kept, declared)?
                .iter()
                .map(|rel| super::sources::native_source_path(project_root, rel))
                .collect::<Result<_>>()?
        }
    };
    let out = |rel: &&String| {
        super::sources::native_source_path(project_root, rel).is_ok_and(|c| !sources.contains(&c))
    };
    let out: Vec<&str> = declared.iter().filter(out).map(String::as_str).collect();
    if !out.is_empty() {
        eprintln!(
            "note[build]: not compiled into the shared library, no MIND source needs them: {}",
            out.join(", ")
        );
    }
    let mut objects: Vec<PathBuf> = Vec::new();
    if sources.is_empty() {
        return Ok(objects);
    }
    let tools = mlir_build::resolve_tools()
        .map_err(|e| anyhow!("native_sources: MLIR build tools unavailable: {e}"))?;
    // The folder passes the trust rule and the objects go to its canonical path.
    let obj_dir = project_root.join("target").join("obj");
    let obj_dir = crate::build::atomic_publish::confine_dir(project_root, &obj_dir, true)?;
    let mut names = super::object_names::ObjectNames::default();
    // The names that the link of a shared library has from another object.
    let taken = match emit {
        EmitKind::Cdylib => {
            let kept = target_config.and_then(|cfg| cfg.sources.as_deref());
            let mut taken = mind_functions(project_root, entry, kept)?;
            taken.extend(mlir_build::runtime_src::exported_names().map(String::from));
            taken
        }
        _ => BTreeSet::new(),
    };
    let left_out = |src: &Path, why: &str| {
        eprintln!(
            "warning[build]: {} is not compiled into the shared library, so the host program \
             gives its functions: {why}",
            src.display()
        );
    };
    // The names of the files that are left out.
    let mut of_host = BTreeSet::new();
    let mut kept = Vec::new();
    for src in sources {
        if !src.exists() {
            return Err(anyhow!(
                "native_sources: declared C source not found: {}",
                src.display()
            ));
        }
        let stem = src
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| anyhow!("native_sources: invalid path {}", src.display()))?;
        let obj = obj_dir.join(format!("__native_{}.o", names.claim(stem)));
        let compiled = mlir_build::compile_native_c_obj(&tools, &src, &obj, None)
            .map_err(|e| anyhow!("native_sources: compile failed for {}: {e}", src.display()));
        if emit == EmitKind::Cdylib {
            if let Err(e) = compiled {
                left_out(&src, &e.to_string());
                of_host.extend(defined_in_text(&src, &taken).into_iter().cloned());
                continue;
            }
            let own = defined(std::slice::from_ref(&obj)).unwrap_or_default();
            if let Some(name) = own.iter().find(|name| taken.contains(*name)) {
                left_out(&src, &format!("the library has a function `{name}` too"));
                of_host.extend(own);
                continue;
            }
        } else {
            compiled?;
        }
        kept.push(src);
        objects.push(obj);
    }
    if of_host.is_empty() {
        return Ok(objects);
    }
    // A file that calls into one of them would call the function of the library in its place.
    while let Some((at, name)) = objects.iter().enumerate().find_map(|(at, obj)| {
        let calls = native_undefined(std::slice::from_ref(obj))?;
        let name = calls.into_iter().find(|name| of_host.contains(name))?;
        Some((at, name))
    }) {
        let (src, obj) = (kept.remove(at), objects.remove(at));
        left_out(
            &src,
            &format!("it needs `{name}` of a file that is left out"),
        );
        of_host.extend(defined(&[obj]).unwrap_or_default());
    }
    Ok(objects)
}
