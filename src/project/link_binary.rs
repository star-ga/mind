// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The native executable link and its launcher-script fallback, moved from `link.rs`.

use super::BuildOptions;
use super::link::{LinkCtx, LinkDriver};
#[cfg_attr(not(feature = "mlir-build"), allow(unused_imports))]
use anyhow::{Result, anyhow};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

impl super::BuildResult {
    /// Whether every module was compiled, so the file at `output_path` is this build's program.
    pub(super) fn runnable(&self) -> bool {
        self.entry_native_compiled && self.fallback_sources.is_empty()
    }
}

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
    // A refused build writes nothing at its output. The caller refuses a build whose compile step
    // fell back (`compile_cause`), so the link goes to a folder of its own beside `output`, and
    // only an accepted result takes the place of the file that is there.
    let name = output.file_name();
    let name = name.ok_or_else(|| anyhow!("`{}` names no file", output.display()))?;
    let parent = output.parent().filter(|dir| !dir.as_os_str().is_empty());
    let stage = tempfile::Builder::new()
        .prefix(".mind-link-")
        .tempdir_in(parent.unwrap_or(Path::new(".")))?;
    let staged = stage.path().join(name);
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

    let link_result = native_link(objects, &staged, runtime.as_ref(), opts, build_target);

    if link_result.is_err() {
        // The public CPU path has no installed runtime to launch. A failed native
        // link (including an unresolved symbol) is the final result, and must not
        // leave a shell script that could be mistaken for the requested binary.
        let Some(runtime) = runtime else {
            let _ = fs::remove_file(output);
            return link_result;
        };
        // A launcher is no program: it never takes the place of one. `--out` is moved to later.
        let kept = [Some(output), opts.out_path.as_deref()];
        if let Some(path) = kept.into_iter().flatten().find(|path| holds_program(path)) {
            if compile_cause.is_none() {
                if let Err(error) = &link_result {
                    return Err(anyhow!(
                        "{error:#}; `{}` keeps its program: a launcher script does not replace it",
                        path.display()
                    ));
                }
            }
        }
        super::runtime_link::warn_launcher(output, link_result);
        write_launcher(&staged, backend, &runtime, project_root)?;
    }
    if compile_cause.is_none() {
        fs::rename(&staged, output)?;
    }
    Ok(())
}

/// Whether `path` holds a file that is no launcher script.
fn holds_program(path: &Path) -> bool {
    let mut head = [0u8; 2];
    let read = fs::File::open(path).and_then(|mut file| file.read_exact(&mut head));
    read.is_ok() && !matches!(&head, b"#!" | b"@e")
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
    let root_text = project_root.display().to_string();
    let entry_text = entry_path.display().to_string();
    let lib_text = runtime.dir.display().to_string();
    let values = [
        ("package name", manifest.package.name.as_str()),
        ("package version", manifest.package.version.as_str()),
        ("backend", backend),
        ("project root", root_text.as_str()),
        ("entry", entry_text.as_str()),
        ("runtime folder", lib_text.as_str()),
    ];
    // A line break would end a comment or an assignment of the script.
    if let Some((what, _)) = values.iter().find(|(_, v)| v.chars().any(char::is_control)) {
        anyhow::bail!("launcher script: the {what} has a control character");
    }
    #[cfg(not(unix))]
    refuse_batch_specials(&values)?;

    #[cfg(unix)]
    {
        let script = format!(
            r#"#!/bin/bash
# {name} v{version} - Built with MIND
# Backend: {backend}
# Runtime: {runtime}

MIND_ROOT={project_root}
MIND_ENTRY={entry}
MIND_BACKEND={backend_q}
MIND_LIB_DIR={lib_dir}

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
            backend_q = sh_quote(backend),
            runtime = runtime.file_name,
            project_root = sh_quote(&root_text),
            entry = sh_quote(&entry_text),
            lib_dir = sh_quote(&lib_text),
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

/// The batch launcher has no quoting that holds `%`, `"`, `&`, `|`, `<`, `>`,
/// `^` or `!`, so a value with one of them is refused, not written.
#[cfg(any(not(unix), test))]
pub(super) fn refuse_batch_specials(values: &[(&str, &str)]) -> Result<()> {
    const SPECIALS: &[char] = &['%', '"', '&', '|', '<', '>', '^', '!'];
    match values.iter().find(|(_, v)| v.contains(SPECIALS)) {
        Some((what, _)) => anyhow::bail!("launcher script: the {what} has a cmd special character"),
        None => Ok(()),
    }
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
    // exports resolve. A selected part compiles only when a linked object names it.
    // Fixed basename, prefix map, no debug info: RFC 0015.
    #[cfg(feature = "mlir-build")]
    let (runtime_shim_obj, runtime_map_obj) = {
        use crate::eval::mlir_build;
        let tools = mlir_build::resolve_tools()
            .map_err(|e| anyhow!("runtime-support shim: MLIR build tools unavailable: {e}"))?;
        let shim_target_triple = if build_target.is_host() {
            None
        } else {
            Some(build_target.llvm_triple())
        };
        let defines = mlir_build::runtime_defines();
        let parts = mlir_build::runtime_part_names("", objects);
        let shim =
            mlir_build::compile_runtime_support_obj(&tools, shim_target_triple, &parts, &defines)
                .map_err(|e| anyhow!("runtime-support shim compile failed: {e}"))?;
        let map = mlir_build::runtime_map::object(&tools, shim_target_triple, "", objects)
            .map_err(|e| anyhow!("runtime-support map compile failed: {e}"))?;
        (shim, map)
    };
    #[cfg(feature = "mlir-build")]
    let objects = &{
        let map = runtime_map_obj
            .iter()
            .map(|object| object.path().to_path_buf());
        map.chain(objects.iter().cloned()).collect::<Vec<_>>()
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

/// `text` as one single-quoted shell word: no expansion happens inside it.
#[cfg(unix)]
fn sh_quote(text: &str) -> String {
    format!("'{}'", text.replace('\'', "'\\''"))
}

/// MLIR of an executable's object in which a `main` with a float result ends with status 0 (a
/// float leaves the integer result unwritten). Its body moves to a name no program can write.
#[cfg(feature = "mlir-build")]
pub(super) fn status(mlir: &str) -> String {
    const MAIN: &str = "@main(";
    let header = |line: &str| {
        let rest = line.trim_start().strip_prefix("func.func ")?;
        let rest = rest.strip_prefix("private ").unwrap_or(rest);
        let (params, result) = rest.strip_prefix(MAIN)?.rsplit_once(") -> ")?;
        let ty = result.trim_end_matches(" {");
        matches!(ty, "f64" | "f32").then(|| (params.to_string(), ty.to_string(), ty != result))
    };
    let Some((params, ty, defined)) = mlir.lines().find_map(header) else {
        return mlir.to_string();
    };
    let mut out = String::with_capacity(mlir.len() + 256);
    for line in mlir.split_inclusive('\n') {
        // A header or a call: a text of the program stands in no line of these two forms.
        let code = line.trim_start();
        if code.starts_with("func.func ") || code.starts_with('%') && code.contains("= func.call @")
        {
            out.push_str(&line.replacen(MAIN, "@main$value(", 1));
        } else {
            out.push_str(line);
        }
    }
    if let Some(end) = out.rfind('}').filter(|_| defined) {
        let args = params.split(", ").filter_map(|p| p.split_once(": "));
        let (names, types): (Vec<_>, Vec<_>) = args.unzip();
        out.insert_str(
            end,
            &format!(
                "  func.func @main({params}) -> i64 {{\n    %status = arith.constant 0 : i64\n    \
                 %value = func.call @main$value({}) : ({}) -> {ty}\n    \
                 return %status : i64\n  }}\n",
                names.join(", "),
                types.join(", ")
            ),
        );
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_launcher_script_is_no_program_and_every_other_file_is() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("out");
        assert!(!super::holds_program(&path), "no file");
        for (bytes, program) in [
            (&b"\x7fELF..."[..], true),
            (&b"MZ\x90\x00"[..], true),
            (&b"#!/bin/bash\n"[..], false),
            (&b"@echo off\r\n"[..], false),
        ] {
            std::fs::write(&path, bytes).expect("write");
            assert_eq!(super::holds_program(&path), program, "{bytes:?}");
        }
    }
}
