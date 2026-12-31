// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Part of the MIND project (Machine Intelligence Native Design).

//! Per-target executable link driver — the single place the final native binary is produced,
//! dispatched on the target's `LinkFlavor`.
//!
//! The emitted `.o` *payload* is byte-identical across targets; only the *container* and its link
//! flags differ: `LinkDriver::link` matches on `Target::link_flavor`, one private linker call per
//! flavor, so a new OS is one new arm, never a `cfg!(target_os)` ladder at the call site.
//!
//! Today only the host ELF arm is wired; the others fail loud with "not yet wired" (as the
//! `[targets.*].target` seam in [`crate::project`] does), each behind its own byte-identity gate.

use super::runtime_link::RuntimeLink;
use super::{BuildOptions, EmitKind};
use crate::target::{LinkFlavor, Target};
use anyhow::{Result, anyhow};
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "link_bound.rs"]
mod bound;
#[cfg(feature = "mlir-build")]
#[path = "link_c_names.rs"]
pub(super) mod c_names;
#[path = "link_twice.rs"]
pub(super) mod twice;

/// The base set of the ELF (x86_64-linux-gnu) target, resolved by an extern block with no `bind`
/// clause, each with its link flag (`None`: the C driver links it). `bind` refuses a name in it
/// (spec "Extern bindings", rule B4).
pub(crate) const BASE_LIBRARIES: &[(&str, Option<&str>)] = &[
    ("libdl.so.2", Some("-ldl")),
    ("libpthread.so.0", Some("-lpthread")),
    ("libm.so.6", Some("-lm")),
    ("libc.so.6", None),
];

/// An extern binding the compiler refuses (spec "Extern bindings").
pub(crate) const EXTERN_BINDING_CODE: &str = "E2045";

/// The `bind` clauses of one linked unit (spec "Extern bindings"), gathered by the MLIR lowering:
/// the declared libraries, the called base-bound names (E6012) and the called library-bound ones.
#[derive(Default)]
struct LinkedUnit {
    libraries: std::collections::BTreeSet<String>,
    base_calls: std::collections::BTreeSet<String>,
    bound_calls: std::collections::BTreeSet<(String, String)>,
    /// The list of the C names that a shared library leaves open (`c_names`).
    #[cfg(feature = "mlir-build")]
    open_names: Option<PathBuf>,
    #[cfg(all(feature = "cross-module-imports", feature = "mlir-build"))]
    names: Option<std::rc::Rc<super::link_names::LinkNames>>,
    /// Finds `names` when the first question for them comes.
    #[cfg(all(feature = "cross-module-imports", feature = "mlir-build"))]
    late: Option<Box<dyn FnOnce()>>,
}

thread_local! {
    static UNIT: std::cell::RefCell<Option<LinkedUnit>> = const { std::cell::RefCell::new(None) };
}

/// Scope of one linked unit on this thread: it opens empty, the previous one comes back on drop,
/// and outside a scope nothing is recorded.
pub struct LinkedUnitScope(Option<LinkedUnit>);

impl LinkedUnitScope {
    /// Open an empty linked unit on this thread.
    pub fn open() -> Self {
        Self(UNIT.with(|u| u.replace(Some(LinkedUnit::default()))))
    }
}

impl Drop for LinkedUnitScope {
    fn drop(&mut self) {
        UNIT.with(|u| *u.borrow_mut() = self.0.take());
    }
}

/// Set the contested names of the open unit (`link_names`).
#[cfg(all(feature = "cross-module-imports", feature = "mlir-build"))]
pub(super) fn set_names(names: Option<std::rc::Rc<super::link_names::LinkNames>>) {
    UNIT.with(|u| {
        if let Some(unit) = u.borrow_mut().as_mut() {
            unit.names = names;
        }
    });
}

/// Let `find` set the contested names of the open unit when the first question for them comes.
#[cfg(all(feature = "cross-module-imports", feature = "mlir-build"))]
pub(super) fn find_names_late(find: Box<dyn FnOnce()>) {
    UNIT.with(|u| {
        if let Some(unit) = u.borrow_mut().as_mut() {
            unit.late = Some(find);
        }
    });
}

/// Are the names of the open unit not found yet, for nobody has asked?
#[cfg(all(test, feature = "cross-module-imports", feature = "mlir-build"))]
pub(super) fn names_wait() -> bool {
    UNIT.with(|u| u.borrow().as_ref().is_some_and(|unit| unit.late.is_some()))
}

/// The contested names of the open unit. A question that comes while they are found gets none.
#[cfg(all(feature = "cross-module-imports", feature = "mlir-build"))]
pub(super) fn names() -> Option<std::rc::Rc<super::link_names::LinkNames>> {
    let late = UNIT.with(|u| u.borrow_mut().as_mut()?.late.take());
    if let Some(find) = late {
        find();
    }
    UNIT.with(|u| u.borrow().as_ref().and_then(|unit| unit.names.clone()))
}

/// Record the binding of one extern declaration (`called`: one call to it).
#[cfg(all(
    feature = "std-surface",
    any(feature = "mlir-lowering", feature = "mlir-build")
))]
pub(crate) fn record_extern(name: &str, binding: &crate::ast::ExternBinding, called: bool) {
    UNIT.with(|u| {
        let mut unit = u.borrow_mut();
        let Some(unit) = unit.as_mut() else { return };
        match binding {
            crate::ast::ExternBinding::Library(lib) => {
                unit.libraries.insert(lib.clone());
                if called {
                    unit.bound_calls.insert((name.to_string(), lib.clone()));
                }
            }
            crate::ast::ExternBinding::Base if called => {
                unit.base_calls.insert(name.to_string());
            }
            _ => {}
        }
    });
}

/// The link arguments of the declared libraries, after the base flags (rules B6, B7): libc first,
/// so it stays the first DT_NEEDED entry, then each library by its loader name in byte order. A
/// unit with no library binding gets no argument.
pub(crate) fn declared_library_args() -> Vec<String> {
    let libraries: Vec<String> = UNIT.with(|u| {
        u.borrow()
            .iter()
            .flat_map(|unit| unit.libraries.iter().cloned())
            .collect()
    });
    if libraries.is_empty() {
        return Vec::new();
    }
    let mut args = vec![
        "-Wl,--push-state,--no-as-needed".to_string(),
        "-lc".to_string(),
    ];
    args.extend(libraries.iter().map(|lib| format!("-l:{lib}")));
    args.push("-Wl,--pop-state".to_string());
    args
}

/// Refuse a declared library on a target with no link row for it (rule B10): `mindc` never drops
/// the clause.
pub(crate) fn refuse_libraries_off_elf(target: &str) -> Result<()> {
    let libraries = declared_library_args();
    if libraries.is_empty() {
        return Ok(());
    }
    Err(anyhow!(
        "error[{}]: target `{target}` has no link row for a `bind(\"<soname>\")` library; \
         the clause is refused, never dropped",
        EXTERN_BINDING_CODE
    ))
}

/// The library arguments of a shared-object link for `target_triple` (host:
/// `None`), or the B10 refusal text for a target with no ELF link row.
#[cfg_attr(not(feature = "mlir-build"), allow(dead_code))]
pub(crate) fn shared_link_args(
    target_triple: Option<&str>,
) -> std::result::Result<Vec<String>, String> {
    match target_triple {
        Some(t) if !t.contains("linux") => refuse_libraries_off_elf(t)
            .map(|()| Vec::new())
            .map_err(|e| e.to_string()),
        _ => {
            bound::warn_shared(target_triple);
            #[cfg(feature = "mlir-build")]
            let open = c_names::args();
            #[cfg(not(feature = "mlir-build"))]
            let open = Vec::new();
            Ok([declared_library_args(), open].concat())
        }
    }
}

/// The error text of a failed clang run: the E6012 text for a failed shared
/// link of a unit that calls base-bound extern names, else the tool's stderr.
#[cfg_attr(not(feature = "mlir-build"), allow(dead_code))]
pub(crate) fn failure_text(shared: bool, stderr: &[u8]) -> String {
    let text = String::from_utf8_lossy(stderr).into_owned();
    shared.then(|| e6012(&text)).flatten().unwrap_or(text)
}

/// The E6012 text of a failed link, or `None` when the unit calls no extern
/// name with the base binding (the plain linker error is then the whole story).
pub(crate) fn e6012(linker_text: &str) -> Option<String> {
    let names: Vec<String> = UNIT.with(|u| {
        u.borrow()
            .iter()
            .flat_map(|unit| unit.base_calls.iter().cloned())
            .collect()
    });
    if names.is_empty() {
        return None;
    }
    Some(format!(
        "error[E6012]: the link failed. The unit calls these extern names with the base \
         binding: {}. A name from another library needs `extern \"C\" bind(\"<soname>\")` \
         on its block.\n{}",
        names.join(", "),
        linker_text.trim_end()
    ))
}

/// Everything the final link needs: the driver only assembles and runs the linker.
pub struct LinkCtx<'a> {
    /// C compiler / linker driver: `$CC` or `cc`, or the cross target's own.
    pub cc: &'a str,
    /// Objects, in declared order.
    pub objects: &'a [PathBuf],
    /// Output path: the executable, or the relocatable object for `--emit object`.
    pub output: &'a Path,
    /// Installed runtime for accelerator backends. Native CPU objects use the
    /// public runtime-support shim and carry no private runtime dependency.
    pub runtime: Option<&'a RuntimeLink>,
    /// `release` adds `-O3 -flto`, `verbose` prints the command, `emit` picks the output kind.
    pub opts: &'a BuildOptions,
    /// Pre-compiled runtime-support shim object (compiled by the caller through
    /// the MLIR toolchain, fixed basename + `-ffile-prefix-map`, no debug info),
    /// linked FIRST so the `MIND_EXPORT` intrinsics resolve statically. `None`
    /// when the shim is unavailable (e.g. a `--no-default-features` build without
    /// `mlir-build`) — byte-identical to the historical no-shim link.
    pub runtime_shim: Option<&'a Path>,
}

/// Produces the final native executable for one `Target`.
pub struct LinkDriver {
    target: Target,
}

impl LinkDriver {
    /// Driver for an explicit target; `Target::host()` gives the host link path, byte-identical
    /// to the pre-driver native link (keystone byte-identity gate).
    pub fn new(target: Target) -> Self {
        Self { target }
    }

    /// Link a relocatable object (`--emit object`) or the executable of the target's format.
    pub fn link(&self, ctx: &LinkCtx) -> Result<()> {
        // `--emit object` stops before the executable link: one relocatable object with the
        // compiled modules, their substrate archive members and the runtime-support shim.
        if ctx.opts.emit == EmitKind::Object {
            return link_relocatable(ctx);
        }
        match self.target.link_flavor() {
            LinkFlavor::Elf => self.link_elf(ctx),
            LinkFlavor::Coff => self.link_coff(ctx),
            LinkFlavor::MachO => self.link_macho(ctx),
        }
    }

    /// ELF (Linux) executable link.
    ///
    /// Runtime-backed targets preserve the historical order: shim → objects →
    /// `-o` → `-L`/`-l` → system libraries → hardening → rpath → optimization.
    /// The public CPU path omits only the installed-runtime and rpath arguments;
    /// its MIND intrinsics resolve from the shim linked first.
    fn link_elf(&self, ctx: &LinkCtx) -> Result<()> {
        bound::warn(ctx.cc);
        let mut cmd = super::child_env::command(ctx.cc);

        // Runtime-support shim first, so its MIND_EXPORT symbols resolve.
        if let Some(shim) = ctx.runtime_shim {
            cmd.arg(shim);
        }

        // Object files.
        for obj in ctx.objects {
            cmd.arg(obj);
        }

        // Output path.
        cmd.arg("-o").arg(ctx.output);

        if let Some(runtime) = ctx.runtime {
            cmd.arg(format!("-L{}", runtime.dir.display()));
            cmd.arg(format!("-l{}", runtime.link_name));
        }

        // The base set (one table), then the declared libraries.
        cmd.args(BASE_LIBRARIES.iter().filter_map(|(_, flag)| *flag));
        cmd.args(declared_library_args());

        // Emitted-artifact hardening — byte-neutral linker directives (SAME class
        // as the cdylib path's `-Wl,-Bsymbolic-functions` / `-Wl,-z,*`). These
        // change only ELF segment permissions and DT_FLAGS bits, not one emitted
        // instruction byte, and are applied uniformly on every substrate, so the
        // native-ELF artifact stays byte-identical across builds and substrates
        // (proven via `objdump -d` .text identity before/after):
        //   -z relro       : GOT/relocated sections read-only after startup.
        //   -z now         : eager relocation (BIND_NOW / DF_1_NOW) — Full RELRO.
        //   -z noexecstack : non-executable stack (GNU_STACK without X).
        cmd.arg("-Wl,-z,relro");
        cmd.arg("-Wl,-z,now");
        cmd.arg("-Wl,-z,noexecstack");
        // deferred: the BYTE-CHANGING hardening pass — `-fstack-protector-strong`
        // (canary prologue/epilogue machine code) and `-pie` (PC-relative codegen
        // + ELF type DYN) — perturbs emitted instruction bytes and requires a
        // keystone (7/7) + cross-substrate re-bless. Upgrade path: land under a
        // fresh reference_hashes.toml blessing ceremony owned by
        // mind-cross-substrate (Constitution §I.3), NOT in this byte-neutral path.

        if let Some(runtime) = ctx.runtime {
            // `-Xlinker` passes the folder as one argument: `-Wl,` splits at a comma.
            cmd.args(["-Xlinker", "-rpath", "-Xlinker"])
                .arg(&runtime.dir);
            cmd.arg("-Wl,-rpath,$ORIGIN/../lib");
        }

        // Optimization flags.
        if ctx.opts.release {
            cmd.arg("-O3");
            cmd.arg("-flto");
        }

        self.run(cmd, ctx)
    }

    /// PE/COFF (Windows, GNU/w64-mingw ABI) executable link.
    ///
    /// The windows-gnu link differs materially from ELF and this arm encodes the
    /// differences explicitly rather than reusing the ELF flag set:
    ///   * NO `-ldl` — `dlopen` is absent on Windows (mingw has no `libdl`).
    ///   * `-lpthread` resolves against **winpthreads** (mingw's pthread port).
    ///   * `-lm` is present (mingw ships `libm`).
    ///   * `-lbcrypt` — the runtime RNG uses the Windows CNG `BCryptGenRandom`;
    ///     mingw always ships the `bcrypt` import lib, so this is safe to pass.
    ///   * NONE of the `-Wl,-z,relro/now/noexecstack` directives — they are
    ///     ELF-only; DEP/ASLR are PE format defaults set in the optional header.
    ///   * NO rpath — PE has no runtime search path; the runtime lib must be
    ///     static or sit beside the `.exe`.
    ///   * `ctx.output` is written verbatim — the caller has already appended
    ///     `Target::exe_ext()` (`.exe`) to the path.
    ///
    /// The emitted `.text` payload is byte-identical to every other substrate
    /// (that is the wedge); only this container/link differs. The mingw cross
    /// driver (`Target::cc_command`) and the per-target runtime-support shim
    /// (compiled with `int64_t`, since Win64 is LLP64 and `long` is 32-bit) are
    /// selected by the caller (`native_link`) and arrive through `ctx`.
    fn link_coff(&self, ctx: &LinkCtx) -> Result<()> {
        refuse_libraries_off_elf(self.target.llvm_triple())?;
        let mut cmd = super::child_env::command(ctx.cc);

        // Runtime-support shim first, so its MIND_EXPORT symbols resolve.
        if let Some(shim) = ctx.runtime_shim {
            cmd.arg(shim);
        }

        // Object files.
        for obj in ctx.objects {
            cmd.arg(obj);
        }

        // Output path (caller has appended `.exe`).
        cmd.arg("-o").arg(ctx.output);

        if let Some(runtime) = ctx.runtime {
            cmd.arg(format!("-L{}", runtime.dir.display()));
            cmd.arg(format!("-l{}", runtime.link_name));
        }

        // Standard libraries — Windows/mingw set (NO -ldl; winpthreads + libm +
        // the CNG bcrypt import lib). No ELF `-Wl,-z,*` and no rpath (see above).
        cmd.arg("-lpthread");
        cmd.arg("-lm");
        cmd.arg("-lbcrypt");

        // Optimization flags (same as ELF).
        if ctx.opts.release {
            cmd.arg("-O3");
            cmd.arg("-flto");
        }

        self.run(cmd, ctx)
    }

    /// Mach-O (macOS) executable link.
    ///
    /// deferred: the darwin link uses ld64 (two-level namespace, no `-z` flags,
    /// `@executable_path`-relative rpath) and the Apple cross SDK. Upgrade path:
    /// the darwin slice, gated by the universal OS-keyed byte-identity gate.
    fn link_macho(&self, _ctx: &LinkCtx) -> Result<()> {
        refuse_libraries_off_elf(self.target.llvm_triple())?;
        Err(self.not_wired("Mach-O (apple-darwin)"))
    }

    /// Uniform fail-loud error for an un-wired flavor — never a silent no-op or a
    /// wrong-format link.
    fn not_wired(&self, flavor: &str) -> anyhow::Error {
        anyhow!(
            "native link for {flavor} target `{}` is not yet wired; only the host \
             ELF target links today (cross-target codegen lands per {{arch}}x{{os}} \
             incrementally)",
            self.target.llvm_triple()
        )
    }

    /// Run the assembled link command, surfacing a clear error on failure.
    fn run(&self, mut cmd: Command, ctx: &LinkCtx) -> Result<()> {
        if ctx.opts.verbose {
            println!("  Link command: {cmd:?}");
        }
        crate::build::atomic_publish::clear_output_links(cmd.get_args())?;
        let out = cmd
            .output()
            .map_err(|e| anyhow!("failed to run linker `{}`: {e}", ctx.cc))?;
        let text = String::from_utf8_lossy(&out.stderr);
        if !out.status.success() {
            let _ = std::fs::remove_file(ctx.output);
            let (code, said) = (out.status.code(), text.trim_end());
            let plain = || format!("linking failed with exit code: {code:?}\n{said}");
            let known = twice::text(&text).or_else(|| e6012(&text));
            return Err(anyhow!(known.unwrap_or_else(plain)));
        }
        eprint!("{text}");
        Ok(())
    }
}

/// Pack `ctx.objects` and the runtime-support shim into one relocatable object (`cc -r -nostdlib`).
/// No startup files and no libc: the host program's own link supplies those.
fn link_relocatable(ctx: &LinkCtx) -> Result<()> {
    let mut cmd = super::child_env::command(ctx.cc);
    cmd.args(["-r", "-nostdlib", "-o"])
        .arg(ctx.output)
        .args(ctx.objects);
    if let Some(shim) = ctx.runtime_shim {
        cmd.arg(shim);
    }
    if ctx.opts.verbose {
        println!("  Relocatable link: {cmd:?}");
    }
    crate::build::atomic_publish::clear_output_links(cmd.get_args())?;
    let out = cmd
        .output()
        .map_err(|e| anyhow!("spawn `{}` for the relocatable object link: {e}", ctx.cc))?;
    if !out.status.success() {
        let (cc, said) = (ctx.cc, String::from_utf8_lossy(&out.stderr));
        let plain = format!("relocatable object link failed ({cc} -r): {}", said.trim());
        return Err(anyhow!(twice::text(&said).unwrap_or(plain)));
    }
    Ok(())
}
