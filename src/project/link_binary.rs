// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The native executable link and its launcher-script fallback, moved from `link.rs`.

use super::BuildOptions;
use super::link::{LinkCtx, LinkDriver};
#[cfg_attr(not(feature = "mlir-build"), allow(unused_imports))]
use anyhow::{Result, anyhow};
use std::fs;
use std::path::{Path, PathBuf};

/// Link object files into a native executable binary
pub(super) fn link_binary(
    objects: &[PathBuf],
    output: &Path,
    project_root: &Path,
    backend: &str,
    opts: &BuildOptions,
    build_target: &crate::target::Target,
    compile_cause: Option<crate::diagnostics::capability::FallbackReason>,
) -> Result<()> {
    let runtime = super::runtime_link::resolve(backend)?;

    // Shim-only CPU executables can be linked only from genuinely native
    // objects. An embedded runtime-JIT wrapper has no installed runtime to
    // execute it, so refuse before the linker can mint an unusable ELF.
    if runtime.is_none() {
        if let Some(cause) = compile_cause {
            let _ = fs::remove_file(output);
            let message = crate::diagnostics::toolchain::fallback_link_refusal(cause);
            return Err(anyhow::Error::new(
                crate::diagnostics::refusal::CodedRefusal::new(cause, message),
            ));
        }
    }

    if opts.verbose {
        match &runtime {
            Some(runtime) => println!(
                "  Linking with runtime: {}",
                runtime.dir.join(runtime.file_name).display()
            ),
            None => println!("  Linking CPU binary with bundled runtime support"),
        }
    }

    let link_result = native_link(objects, output, runtime.as_ref(), opts, build_target);

    if link_result.is_ok() {
        return Ok(());
    }

    // The public CPU path has no installed runtime to launch. A failed native
    // link (including an unresolved symbol) is the final result, and must not
    // leave a shell script that could be mistaken for the requested binary.
    let Some(runtime) = runtime else {
        let _ = fs::remove_file(output);
        return link_result;
    };

    super::runtime_link::warn_launcher(output, link_result);
    write_launcher(output, backend, &runtime, project_root)
}

/// The launcher-script fallback of a failed native link. `project_root` is the root
/// whose build lock the caller holds: a search from the current directory could read
/// another standalone build's temporary manifest (`build_lock`).
pub(super) fn write_launcher(
    output: &Path,
    backend: &str,
    runtime: &super::runtime_link::RuntimeLink,
    project_root: &Path,
) -> Result<()> {
    let manifest = super::load_manifest(project_root)?;
    let entry_path = project_root.join(&manifest.build.entry);

    #[cfg(unix)]
    {
        let script = format!(
            r#"#!/bin/bash
# {name} v{version} - Built with MIND
# Backend: {backend}
# Runtime: {runtime}

MIND_ROOT="{project_root}"
MIND_ENTRY="{entry}"
MIND_BACKEND="{backend}"
MIND_LIB_DIR="{lib_dir}"

export LD_LIBRARY_PATH="$MIND_LIB_DIR:$LD_LIBRARY_PATH"
export MIND_SOURCE_ROOT="$MIND_ROOT/src"
export MIND_BACKEND="$MIND_BACKEND"

# Execute the runtime interpreter
if [ -f "$MIND_LIB_DIR/mind-runtime" ]; then
    exec "$MIND_LIB_DIR/mind-runtime" --backend "$MIND_BACKEND" --entry "$MIND_ENTRY" "$@"
elif [ -f "$MIND_LIB_DIR/{runtime}" ]; then
    # Direct library execution via ld.so
    exec /lib64/ld-linux-x86-64.so.2 --library-path "$MIND_LIB_DIR" "$MIND_LIB_DIR/{runtime}" --entry "$MIND_ENTRY" "$@" 2>/dev/null || \
    exec /lib/ld-linux-x86-64.so.2 --library-path "$MIND_LIB_DIR" "$MIND_LIB_DIR/{runtime}" --entry "$MIND_ENTRY" "$@" 2>/dev/null || \
    {{
        echo "Error: MIND runtime not executable"
        echo "See https://mindlang.dev/enterprise for licensing."
        exit 1
    }}
else
    echo "Error: MIND runtime not found at $MIND_LIB_DIR/{runtime}"
    echo "See https://mindlang.dev/enterprise for licensing."
    exit 1
fi
"#,
            name = manifest.package.name,
            version = manifest.package.version,
            backend = backend,
            runtime = runtime.file_name,
            project_root = project_root.display(),
            entry = entry_path.display(),
            lib_dir = runtime.dir.display(),
        );

        // New exclusive file plus rename: a link at `output` is replaced.
        crate::build::atomic_publish::publish_bytes(output, script.as_bytes(), Some(0o755), true)?;
    }

    #[cfg(not(unix))]
    {
        let script = format!(
            "@echo off\r\nrem {} v{} - Built with MIND\r\nset MIND_BACKEND={}\r\nset PATH=%PATH%;{}\r\n\"{}/mind-runtime.exe\" --backend {} --entry \"{}\" %*\r\n",
            manifest.package.name,
            manifest.package.version,
            backend,
            runtime.dir.display(),
            runtime.dir.display(),
            backend,
            entry_path.display(),
        );
        fs::write(output, script)?;
    }

    Ok(())
}

/// Attempt native linking with clang/gcc
fn native_link(
    objects: &[PathBuf],
    output: &Path,
    runtime: Option<&super::runtime_link::RuntimeLink>,
    opts: &BuildOptions,
    build_target: &crate::target::Target,
) -> Result<()> {
    // C compiler / linker driver. The host build uses `$CC` (or `cc`); a cross
    // target selects its own toolchain driver (`Target::cc_command`, e.g. the
    // mingw-w64 cross gcc for windows-gnu) so the emitted container + CRT match the
    // requested target, never the compile host.
    let cc = match build_target.cc_command() {
        Some(cross) => cross.to_string(),
        None => std::env::var("CC").unwrap_or_else(|_| "cc".to_string()),
    };

    // Link runtime-support/mind_intrinsics.c so printI64 and the other shim
    // exports resolve. Twins compile only when a linked object names one.
    // Fixed basename, prefix map, no debug info: RFC 0015.
    #[cfg(feature = "mlir-build")]
    let runtime_shim_obj = {
        use crate::eval::mlir_build;
        let tools = mlir_build::resolve_tools()
            .map_err(|e| anyhow!("runtime-support shim: MLIR build tools unavailable: {e}"))?;
        let shim_target_triple = if build_target.is_host() {
            None
        } else {
            Some(build_target.llvm_triple())
        };
        let sys_mlir = if objects.iter().any(mlir_build::linked_object_names_sys_twin) {
            "__mind_sys_"
        } else {
            ""
        };
        mlir_build::compile_runtime_support_obj(&tools, shim_target_triple, sys_mlir)
            .map_err(|e| anyhow!("runtime-support shim compile failed: {e}"))?
    };
    #[cfg(feature = "mlir-build")]
    let runtime_shim: Option<&Path> = Some(runtime_shim_obj.path());
    #[cfg(not(feature = "mlir-build"))]
    let runtime_shim: Option<&Path> = None;

    let ctx = LinkCtx {
        cc: &cc,
        objects,
        output,
        runtime,
        opts,
        runtime_shim,
    };

    // Dispatch on the requested target's object/link flavor: ELF for the Linux
    // host, PE/COFF for a windows-gnu cross target, Mach-O for darwin. The host
    // path (`LinkDriver::new(host)`) is the historical ELF link byte-for-byte
    // (proven by the keystone byte-identity gate), so threading the target here
    // does not perturb the host executable; it only routes a cross request to the
    // matching container instead of the historical fail-loud at `build_project`.
    LinkDriver::new(*build_target).link(&ctx)
}
