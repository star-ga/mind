// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `build_all_with_objects`: the MLIR leg (lower, mlir-opt, mlir-translate,
//! object emit) with the runtime-support object compiled on an overlapping
//! scoped thread and joined before the shared link.

use super::{
    BuildError, BuildOptions, BuildProducts, BuildTools, combine_pipelines,
    compile_runtime_support_obj, run_clang_codegen, run_mlir_translate, write_text_file,
};

#[path = "mlir_build_runtime_map.rs"]
pub(crate) mod runtime_map;

#[cfg(feature = "cross-module-imports")]
pub(crate) use crate::project::link_names::runtime_defines;
#[cfg(not(feature = "cross-module-imports"))]
pub(crate) fn runtime_defines() -> Vec<String> {
    Vec::new()
}

/// Like [`super::build_all`], but links additional caller-provided object files into
/// the `emit_shared` output (after the runtime-support stub). Used for native
/// cross-module linking: a consumer cdylib that imports a self-contained `std`
/// substrate module passes that module's compiled `.o` here so its symbols
/// resolve natively. With an empty `extra_objects` slice this is identical to
/// [`super::build_all`].
pub fn build_all_with_objects(
    mlir_src: &str,
    tools: &BuildTools,
    opts: &BuildOptions<'_>,
    extra_objects: &[std::path::PathBuf],
) -> Result<BuildProducts, BuildError> {
    // The define check is local, so the runtime object still overlaps the
    // MLIR leg and is joined before the shared link.
    let parts = runtime_part_names(mlir_src, extra_objects);
    // Read on this thread: the names belong to the linked unit that is open here.
    let defines = runtime_defines();
    // A shared library links the MIND part of the runtime as an executable does.
    let map = match opts.emit_shared {
        Some(_) => runtime_map::object(tools, opts.target_triple, mlir_src, extra_objects)?,
        None => None,
    };
    std::thread::scope(|scope| {
        let runtime_job = opts.emit_shared.map(|_| {
            scope.spawn(|| compile_runtime_support_obj(tools, opts.target_triple, &parts, &defines))
        });

        let preset_name = opts.preset;
        let lowered = crate::mlir::nobuiltin::lower_for_native_build(mlir_src, preset_name)
            .map_err(BuildError::Internal)?;
        let lowered = crate::mlir::gemm_tuning::for_translator(lowered, &tools.mlir_translate);
        let combined_pipeline = combine_pipelines(preset_name, opts.opt_pipeline);
        // mlir-opt and mlir-translate run concurrently (see `pipe`): translate's
        // startup overlaps opt's run, and it still receives exactly the text that
        // becomes `optimized_mlir`. The `.mlir` file is written before translate's
        // outcome is surfaced, so a translate failure leaves it behind as before.
        let (optimized_mlir, llvm_ir) = if let Some(pipeline) = combined_pipeline {
            let piped = super::pipe::run_mlir_opt_into_translate(&lowered, &pipeline, tools)?;
            if let Some(path) = opts.emit_mlir_file {
                write_text_file(path, &piped.optimized_mlir)?;
            }
            let llvm_ir = piped.llvm_ir?;
            (piped.optimized_mlir, llvm_ir)
        } else {
            if let Some(path) = opts.emit_mlir_file {
                write_text_file(path, &lowered)?;
            }
            let llvm_ir = run_mlir_translate(&lowered, tools)?;
            (lowered, llvm_ir)
        };

        if let Some(path) = opts.emit_llvm_file {
            write_text_file(path, &llvm_ir)?;
        }

        if let Some(path) = opts.emit_obj_file {
            run_clang_codegen(&llvm_ir, tools, opts.target_triple, path, false, &[])?;
        }

        if let (Some(path), Some(job)) = (opts.emit_shared, runtime_job) {
            // Phase 6.5 Stage 1b: link the runtime-support stub into the
            // shared library so vec_new / vec_push / __mind_load_i64 etc. are
            // resolved without an external dependency. Join first: a clang
            // failure in the overlapped compile surfaces here as the same
            // `BuildError` the serial path returned.
            let runtime_obj = job.join().map_err(|_| {
                BuildError::Internal("runtime-support compile thread panicked".into())
            })??;
            let mut extra = vec![runtime_obj.path().to_path_buf()];
            extra.extend(map.iter().map(|object| object.path().to_path_buf()));
            extra.extend(extra_objects.iter().cloned());
            run_clang_codegen(&llvm_ir, tools, opts.target_triple, path, true, &extra)?;
        }

        Ok(BuildProducts {
            optimized_mlir,
            llvm_ir,
        })
    })
}

/// The parts of the runtime object that a program selects by a name, with their define: the raw
/// syscall twins. Any other program keeps its object bytes.
pub(super) const RUNTIME_PARTS: [(&str, &str); 2] = [
    ("__mind_sys_", "-DMIND_RAW_SYSCALLS=1"),
    // Compiled only when named, so no other library imports its libc calls.
    ("mind_fs_", "-DMIND_FS_STAT=1"),
];

/// The names of `RUNTIME_PARTS` that the MLIR `text` or a linked object holds.
pub fn runtime_part_names(text: &str, objects: &[std::path::PathBuf]) -> String {
    let held = |n: &&str| text.contains(*n) || objects.iter().any(|o| linked_object_names(o, n));
    let names = RUNTIME_PARTS.map(|p| p.0).into_iter();
    names.filter(held).collect()
}

/// True when the object at `path` holds `name`. An unreadable object counts as
/// named, so a failed read does not drop a part the module may need.
pub fn linked_object_names(path: impl AsRef<std::path::Path>, name: &str) -> bool {
    let (n, bytes) = (name.as_bytes(), std::fs::read(path));
    bytes.map_or(true, |b| b.windows(n.len()).any(|w| w == n))
}
