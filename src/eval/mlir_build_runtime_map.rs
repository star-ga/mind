// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The part of the runtime support that is written in MIND: the functions of a map and a set
//! (`runtime-support/mind_map.mind` and its two parts). mindc compiles them as one source and
//! links the object into each program that names one of them; another program keeps its bytes.

use std::collections::BTreeSet;
use std::path::PathBuf;

use tempfile::NamedTempFile;

use crate::eval::mlir_build as build;
use build::runtime_src::{MIND_RUNTIME_SUPPORT_MAP, map_names};
use build::{BuildError, BuildOptions, BuildTools, linked_object_names, obj_cache};

/// Does the MLIR `text` or a linked object name a function of a map?
fn named(text: &str, objects: &[PathBuf]) -> bool {
    map_names().any(|name| {
        text.contains(&format!("{name}(")) || objects.iter().any(|o| linked_object_names(o, name))
    })
}

/// The object with the functions of a map for a program of the MLIR `text` and the linked
/// `objects`, or `None` for one that names none of them.
pub(crate) fn object(
    tools: &BuildTools,
    target_triple: Option<&str>,
    text: &str,
    objects: &[PathBuf],
) -> Result<Option<NamedTempFile>, BuildError> {
    if !named(text, objects) {
        return Ok(None);
    }
    let mlir = mlir()?;
    let out = NamedTempFile::with_suffix(".o")?;
    let args = [
        "map".to_string(),
        build::tool_identity_string(&tools.mlir_opt),
        build::tool_identity_string(&tools.mlir_translate),
        target_triple.unwrap_or_default().to_string(),
        crate::build::cache::sha256_hex(mlir.as_bytes()),
        // The names that the program defines too, and the namespace of its functions.
        build::runtime_defines().join(" "),
        crate::mlir::nobuiltin::lower_for_native_build(&mlir, "core")
            .map(|text| crate::build::cache::sha256_hex(text.as_bytes()))
            .map_err(BuildError::Internal)?,
    ];
    let cached = build::runtime_obj_cache_path(tools, &args);
    if let Some(bytes) = cached.as_deref().and_then(|at| obj_cache::read(at, None)) {
        std::fs::write(out.path(), bytes)?;
        return Ok(Some(out));
    }
    let opts = BuildOptions {
        preset: build::preset_for_mlir(&mlir),
        emit_mlir_file: None,
        emit_llvm_file: None,
        emit_obj_file: Some(out.path()),
        emit_shared: None,
        opt_pipeline: None,
        target_triple,
    };
    build::build_all(&mlir, tools, &opts)?;
    if let Some(at) = cached {
        // A cache that cannot be written fails no build: the object is made already.
        let _ = obj_cache::write(&at, &std::fs::read(out.path())?);
    }
    Ok(Some(out))
}

/// The MLIR of the parts, with the linkage of each function.
fn mlir() -> Result<String, BuildError> {
    use crate::pipeline::{CompileOptions, compile_source_with_name, lower_to_mlir_with_entry};

    // The program's own names mean nothing here, as in each module of std.
    #[cfg(feature = "cross-module-imports")]
    let _std = crate::project::substrate_link::std_only_scope(&BTreeSet::new());
    #[cfg(feature = "cross-module-imports")]
    let _module = crate::qualified_enums::ModuleGuard::install("std.map".to_string());
    let failed = |why: String| BuildError::Internal(format!("runtime support of a map: {why}"));
    let source = MIND_RUNTIME_SUPPORT_MAP.join("\n");
    let opts = CompileOptions::default();
    let made = compile_source_with_name(&source, Some("mind_map.mind"), &opts)
        .map_err(|e| failed(format!("{e:?}")))?;
    #[cfg(feature = "autodiff")]
    let text = lower_to_mlir_with_entry(&made.ir, None, true);
    #[cfg(not(feature = "autodiff"))]
    let text = lower_to_mlir_with_entry(&made.ir, true);
    let text = linkage(&text.map_err(|e| failed(e.to_string()))?.primal_mlir);
    #[cfg(feature = "cross-module-imports")]
    let text = crate::project::link_names::std_objects_yield(text);
    Ok(text)
}

/// `mlir` with each function private to its object but the exported ones. Those are weak, as the
/// C parts of the runtime are: `std/map.mind` that is built as a library has its own.
fn linkage(mlir: &str) -> String {
    let exported: BTreeSet<&str> = map_names().collect();
    let mut out = String::with_capacity(mlir.len() + 4096);
    for line in mlir.split_inclusive('\n') {
        let name = line.trim_start().strip_prefix("func.func @");
        let name = name.and_then(|rest| Some(rest.split_once('(')?.0));
        match (name, line.trim_end().strip_suffix('{')) {
            (Some(name), Some(head)) => {
                let kind = if exported.contains(name) {
                    "weak"
                } else {
                    "internal"
                };
                let head = head.trim_end();
                out.push_str(&format!(
                    "{head} attributes {{llvm.linkage = #llvm.linkage<{kind}>}} {{\n"
                ));
            }
            _ => out.push_str(line),
        }
    }
    out
}
