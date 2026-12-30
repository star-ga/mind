// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Builds native executables with the pure-MIND x86-64 compiler.
//!
//! The compiler runs only when its bytes carry the native-lane-v1 mark `nblane02`. A compiler with
//! another mark, or with none, is refused before admission. Project sources are captured in
//! resolver order and checked under their owning modules before composition. Admission examines the
//! complete user image; reachability does not exempt a retained body. The single-source wire layout
//! and pinned executable bytes are preserved.

use std::path::Path;
use std::process;

use crate::parser::one_parse::{self, Kept};
use crate::project::Backend;
#[cfg(feature = "std-surface")]
use crate::project::toolchain_pin::MLIR_OR;
use crate::project::toolchain_pin::{
    MLIR_SELECTION_HINT, backend_line, governing_backend, governing_manifest,
    native_request_refusal, select_backend,
};

#[cfg(feature = "std-surface")]
mod admission;
#[cfg(feature = "std-surface")]
mod alloc_guard;
#[cfg(feature = "std-surface")]
mod child;
#[cfg(all(feature = "std-surface", target_os = "linux"))]
mod early;
pub mod elf_note;
/// An early run needs the calls of Linux that end it with `mindc`.
#[cfg(all(feature = "std-surface", not(target_os = "linux")))]
mod early {
    pub(super) struct Early;

    impl Early {
        pub(super) fn take(self, _: &[u8]) -> Option<(super::child::ChildRun, String)> {
            None
        }
    }

    pub(super) fn start(_: impl FnOnce() -> Vec<u8>, _: bool) -> Option<Early> {
        None
    }
}
#[cfg(feature = "std-surface")]
mod entry;
#[cfg(feature = "std-surface")]
pub mod oracle_note;
#[cfg(feature = "std-surface")]
use entry::{check_entry_binds_main_params, check_entry_is_not_no_main_stub};
#[cfg(feature = "std-surface")]
mod float_separator;
#[cfg(feature = "std-surface")]
mod import_end;
#[cfg(feature = "std-surface")]
use import_end::{unterminated_import_refusal, unterminated_imports};
#[cfg(feature = "std-surface")]
mod inclusive_range;
#[cfg(feature = "std-surface")]
mod namespace;
#[cfg(feature = "std-surface")]
mod open_host;
#[cfg(feature = "std-surface")]
mod outcome;
#[cfg(feature = "std-surface")]
mod own_names;
#[cfg(feature = "std-surface")]
mod reach;
#[cfg(feature = "std-surface")]
mod reports;
#[cfg(feature = "std-surface")]
mod seed;
#[cfg(feature = "std-surface")]
mod shadow;
#[cfg(feature = "std-surface")]
mod std_other;
#[cfg(feature = "std-surface")]
mod std_parts;
#[cfg(feature = "std-surface")]
mod texts;
#[cfg(feature = "std-surface")]
pub mod tool;
#[cfg(feature = "std-surface")]
mod truth_places;
#[cfg(feature = "std-surface")]
mod unchanged;

#[cfg(feature = "std-surface")]
/// The `native_seed` column of the committed std manifest, in FILE ORDER.
///
/// enforced-by: STDLIB-MANIFEST
///
/// One source of truth, shared with the Python self-host smokes through
/// `examples/mindc_mind/_stdlib_manifest.py`, which parses the same file with the
/// same rules. `include_str!` bakes the manifest in at compile time, so the
/// shipping binary gains NO runtime file dependency (the bridge must keep working
/// from any cwd) and editing the manifest forces a rebuild of this reader.
///
/// The manifest is exhaustive over `std/*.mind` and its row order is the byte
/// order of the std blob the frozen `stage1.elf` was minted from; both properties
/// are gated by `examples/mindc_mind/stdlib_manifest_lint.py`.
pub(crate) fn frozen_std_seed_modules() -> Vec<&'static str> {
    const MANIFEST: &str = include_str!("../../examples/mindc_mind/testdata/stdlib_manifest.txt");
    MANIFEST
        .lines()
        .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
        .filter_map(|line| {
            let mut fields = line.split('\t');
            let module = fields.next()?;
            (fields.next()? == "seed").then_some(module)
        })
        .collect()
}

/// Print a native refusal (its key included), then `MLIR_SELECTION_HINT` (MLIR advice,
/// or that this binary has no MLIR back end); exit 3, no artifact, no fallback.
pub fn refuse_native(msg: &str) -> ! {
    eprintln!("error[backend-native]: {msg}\n  {MLIR_SELECTION_HINT}");
    process::exit(3);
}

/// Print a parse refusal and exit 1, with no MLIR hint: that backend parses it too.
fn refuse_parse(diags: &[crate::diagnostics::Diagnostic], text: &str) -> ! {
    use crate::diagnostics::{ColorChoice, DiagnosticEmitter, DiagnosticFormat};
    let emitter = DiagnosticEmitter::new(DiagnosticFormat::Human, ColorChoice::Never);
    for d in diags {
        eprintln!(
            "error[backend-native]: {}",
            emitter.render_human(d, Some(text))
        );
    }
    process::exit(1);
}

/// The backend of a `build` / `run` / `bench`, its `backend:` line printed first
/// on stderr. A flag/manifest disagreement or a bad manifest exits 2.
pub fn select_route(paths: &[String], flag: Option<&str>) -> Backend {
    let declared = governing_backend(paths).map_err(|e| format!("{e:#}"));
    match declared.and_then(|declared| select_backend(flag, declared)) {
        Ok((backend, source)) => {
            eprintln!("{}", backend_line(backend, source));
            backend
        }
        Err(msg) => {
            eprintln!("error[build]: {msg}");
            process::exit(2);
        }
    }
}

/// One `mindc build` on the native backend, as the command line gave it: `out`
/// (none: a governed build takes the MLIR path function), the `emit`, `target`,
/// `package` and `workspace_root` requests (refused by name unless binary, cpu,
/// absent, false), `optimize` (else `[build] optimize`: the output directory, and `release` selects the
/// full optimiser), `native_opt` (`off` or `full`, before that choice), `profile`, `verbose` (the report
/// of the level also when each function kept it) and `no_cache` (`unchanged`).
pub struct NativeRequest<'a> {
    pub paths: &'a [String],
    pub out: Option<&'a str>,
    pub emit: Option<&'a str>,
    pub target: Option<&'a str>,
    pub package: Option<&'a str>,
    pub workspace_root: bool,
    pub optimize: Option<crate::project::OptimizeLevel>,
    pub native_opt: Option<&'a str>,
    pub profile: &'a str,
    pub verbose: bool,
    pub no_cache: bool,
}

/// Refuse by name what the native backend cannot honor (exit 3; the host is
/// checked before the seed starts); then build. A manifest `[build] emit` /
/// `target` counts as the request when the flag is absent.
pub fn run_native_build(req: &NativeRequest<'_>) {
    let governed = governing_manifest(req.paths)
        .unwrap_or_else(|e| refuse_native(&format!("{e:#} (backend.native_manifest)")));
    let build = governed.as_ref().map(|(_, manifest)| &manifest.build);
    let emit = req.emit.or(build.map(|b| b.emit.as_str()));
    let target = req.target.or(build.map(|b| b.target.as_str()));
    if let Some(msg) = native_request_refusal(target, req.package, req.workspace_root, emit) {
        refuse_native(&msg);
    }
    if let Some((root, manifest)) = governed.as_ref() {
        crate::project::host_only::refuse_block(manifest, None)
            .unwrap_or_else(|e| refuse_native(&format!("{e:#} (backend.native_target)")));
        if let Err(refusal) =
            super::artifact::refuse_unconfined_manifest(root, manifest, req.paths.is_empty())
        {
            eprintln!("{}", refusal.render());
            process::exit(refusal.exit_code());
        }
    }
    let mut out = req.out.map_or_else(
        || super::artifact::native_artifact_path(governed.as_ref(), req.optimize),
        str::to_string,
    );
    // A derived artifact folder stays inside the project: a link in `target/` that leads
    // outside is refused before the compiler runs. An explicit `--out` is the caller's own path.
    if let (None, Some((root, _))) = (req.out, governed.as_ref()) {
        if let Some((parent, name)) = Path::new(&out).parent().zip(Path::new(&out).file_name()) {
            let real = super::atomic_publish::confine_dir(root, parent, true).unwrap_or_else(|e| {
                eprintln!("error[build]: {e:#}");
                process::exit(1)
            });
            out = real.join(name).display().to_string();
        }
    }
    // A bare build's entry is the one the governing manifest declares: the one
    // search the route and the artifact path came from, never a second one.
    let declared: Vec<String> = governed
        .iter()
        .map(|(root, m)| root.join(&m.build.entry).display().to_string())
        .collect();
    let paths = if req.paths.is_empty() {
        declared.as_slice()
    } else {
        req.paths
    };
    #[cfg(feature = "std-surface")]
    unchanged::remove_old(governed.as_ref(), paths);
    let _kept = Kept::open();
    refuse_unparsed(paths);
    build_natively(paths, &out, req, governed.as_ref());
}

/// The user region at the full level: the line that the compiler reads stands before the first file.
/// A source that has the line already stays as it is. Without `full` the source decides alone. The line moves
/// each `assert`, so `places`, those in the files as written, go behind the text again.
#[cfg(feature = "std-surface")]
fn at_full_level(mut sources: Vec<Vec<u8>>, full: bool, places: &texts::Places) -> Vec<Vec<u8>> {
    let line = crate::parser::directives::OPT_FULL.as_bytes();
    if let Some(first) = sources.first_mut().filter(|s| full && !s.starts_with(line)) {
        *first = [line, b"\n", first].concat();
        texts::note(&mut sources, places);
    }
    sources
}

/// The one place that refuses an unparsable source, before any native admission. In a build with
/// the resolver a source with the word `raw_memory` meets the mark step first, then admission.
fn refuse_unparsed(paths: &[String]) {
    let [path] = paths else { return };
    let Ok(text) = std::fs::read_to_string(path) else {
        return;
    };
    #[cfg(all(feature = "std-surface", feature = "cross-module-imports"))]
    if text.contains("raw_memory") {
        return;
    }
    if one_parse::parse(&text).is_some() {
        return;
    }
    if let Err(d) = crate::parser::parse_with_diagnostics_in_file(&text, Some(path)) {
        refuse_parse(&d, &text);
    }
}

/// The root and the manifest of the project that governs the build, if one does.
type Governed<'a> = Option<&'a (std::path::PathBuf, crate::project::ProjectManifest)>;

/// Refuse native requests when the build lacks the closure-admission surface.
#[cfg(not(feature = "std-surface"))]
fn build_natively(_: &[String], _: &str, _: &NativeRequest, _: Governed) {
    refuse_native(
        "the native backend is not available in this build (feature `std-surface` is \
         disabled), so closure admission cannot run. Refusing rather than emitting an \
         unadmitted artifact. (backend.native_unavailable)",
    );
}

/// The committed BOUNDED-profile compiler seed (see `NativeLayout::BOUNDED`).
pub const BOUNDED_SEED_PATH: &str = "examples/mindc_mind/testdata/selfhost_loop_bounded/stage1.elf";

/// Compose and validate the captured source image, then invoke the pure-MIND
/// native compiler. Its stdout is the executable artifact without wrapper bytes.
/// `MINDC_NATIVE_ELF` overrides the committed seed; unsupported programs refuse.
///
/// `profile` selects the memory layout of the emitted image (`--native-profile`):
/// `default` sends the v1 header (historical layout, byte-identical images);
/// `bounded` sends `NativeLayout::BOUNDED` in a v2 header, runs the committed
/// bounded seed unless `MINDC_NATIVE_ELF` overrides it, and refuses an artifact
/// whose arena/stack segments do not match the requested layout.
#[cfg(feature = "std-surface")]
fn build_natively(paths: &[String], out_path: &str, req: &NativeRequest, governed: Governed) {
    let profile = req.profile;
    let declared = governed.map(|(_, manifest)| manifest.build.optimize);
    let release = req.optimize.or(declared) == Some(crate::project::OptimizeLevel::Release);
    let full = req.native_opt.map_or(release, |level| level == "full");
    let record = unchanged::Record::open(req, governed, out_path);
    let layout = match crate::build::native_image::NativeLayout::from_profile(profile) {
        Ok(l) => l,
        Err(msg) => {
            eprintln!("error[backend-native]: {msg}");
            process::exit(2);
        }
    };
    if let Some(l) = &layout {
        if let Err(msg) = l.validate() {
            eprintln!("error[backend-native]: invalid native layout: {msg}");
            process::exit(2);
        }
    }

    // EXECUTABLE TARGETS ONLY: `run_native_build` refused `--emit cdylib|object`.
    // EXACTLY ONE argv path, the ENTRY: the image's module order decides which program runs, so
    // siblings come from the project resolver, never from argv. No path means no project.
    let resolved_entry: String = if paths.is_empty() {
        eprintln!(
            "error[backend-native]: no source given and no project entry could be \
             resolved: Could not find Mind.toml in current directory or any parent"
        );
        process::exit(2);
    } else if paths.len() == 1 {
        paths[0].clone()
    } else {
        eprintln!(
            "error[backend-native]: the native backend bridge takes at most one entry \
             source (got {}). Sibling modules are discovered through the project \
             resolver, not passed on the command line -- argv order is not a contract \
             and the image's order is.",
            paths.len()
        );
        process::exit(2);
    };
    let paths: &[String] = std::slice::from_ref(&resolved_entry);
    let entry_path = std::path::Path::new(&resolved_entry);
    let entry_src = match std::fs::read(entry_path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!(
                "error[backend-native]: cannot read source '{}': {e}",
                paths[0]
            );
            process::exit(2);
        }
    };

    let (source_set, resolved_scope) =
        match crate::build::native_scope::resolve_native_sources(entry_path, &entry_src, "cpu") {
            Ok(pair) => pair,
            Err(refusal) => {
                refuse_native(&format!(
                    "{} ({})\n  \
                     This is a refusal, not a fallback: the native backend never compiles \
                     a program whose source set it could not resolve.",
                    refusal.detail, refusal.kind
                ));
            }
        };
    let entry = (entry_path, &entry_src[..]);
    let record = record.and_then(|record| record.with_sources(entry, &resolved_scope));
    // Asked before anything of the compiler starts, also beside the checks (`early`).
    let kept = |record: &unchanged::Record| record.is_kept(req.verbose);
    if !req.no_cache && record.as_ref().is_some_and(kept) {
        return;
    }
    let user_sources: Vec<Vec<u8>> = source_set.ordered().iter().map(|s| s.to_vec()).collect();
    source_set.warn_inactive_directives();
    if let crate::build::native_scope::NativeSourceSet::Project { sources, .. } = &source_set {
        eprintln!(
            "native: {} linked module(s), entry `{}`",
            sources.len(),
            source_set.entry_module().unwrap_or("?")
        );
        crate::parser::lost::of_joined_files();
        Kept::end(); // The names of a project can decide how a text is read.
    }

    // The seed std modules in the manifest's fixed order, '\n'-joined with a trailing '\n'.
    // enforced-by: STDLIB-MANIFEST (examples/mindc_mind/stdlib_manifest_lint.py).
    let mut std_modules = frozen_std_seed_modules();
    // The stage1.elf was minted from exactly these: a changed seed set is a RESEED event.
    const FROZEN_STD_SEED_COUNT: usize = 29;
    if std_modules.len() != FROZEN_STD_SEED_COUNT {
        eprintln!(
            "error[backend-native]: std manifest declares {} seed modules, but the frozen \
             stage1.elf was minted from {FROZEN_STD_SEED_COUNT}.\n  \
             Changing the seed set is a whole-corpus reseed event: re-mint stage1.elf and \
             update FROZEN_STD_SEED_COUNT in the same change. Refusing rather than \
             emitting bytes against a std blob the frozen compiler was not built on.",
            std_modules.len()
        );
        process::exit(2);
    }
    // `MINDC_STD_DIR` when set, else the embedded copy, verified against its SEED_BLOB_SHA256 pin.
    let mut std_sources = seed::std_seed_sources(&std_modules).unwrap_or_else(|e| {
        eprintln!("error[backend-native]: {e}");
        process::exit(2);
    });
    // A module outside of the seed joins only the build that imports it (`std_parts`).
    let in_seed = std_modules.len();
    let parts = std_parts::of(&source_set, &std_modules, &std_sources);
    let parts = parts.unwrap_or_else(|e| refuse_native(&e));
    for part in parts.iter().filter(|part| !part.own) {
        std_modules.push(part.module);
        std_sources.push(part.source.clone());
    }
    let own = parts.iter().filter(|part| part.own);
    let supplied: Vec<&str> = own.map(|part| part.module).collect();
    // A std text that is not the shipped one is read as the text of a program.
    let compiler_scopes = || seed::compiler_scopes_nested_bindings(layout.is_some());
    let std_asserts = texts::StdAsserts::of(&std_sources, in_seed);
    let others = std_other::route(&std_modules, &mut std_sources, &compiler_scopes);
    let others = others.unwrap_or_else(|e| refuse_native(&e));
    std_parts::shared_name(&std_modules, &std_sources, in_seed, &others)
        .unwrap_or_else(|e| refuse_native(&e));
    let std_blob = crate::build::native_image::compose_std_blob(&std_sources);
    // Layout and feature admission are independent: a memory limit is not a
    // compiler capability. The compiler runs only when it carries `nblane02`.
    let lane_v1 = seed::compiler_supports_native_lane_v1(layout.is_some());
    // A missing override keeps the resolver's own error. Every other compiler
    // without `nblane02` is refused here, before any profile judges the program.
    if !lane_v1 {
        if let Err(e) = seed::compiler_elf(layout.is_some()) {
            eprintln!("error[backend-native]: {e}");
            process::exit(2);
        }
        refuse_native(
            "the selected native compiler does not carry the native-lane-v1 mark \
             `nblane02`. A compiler with another mark, or with none, is refused. \
             No artifact written. (native.compiler_mark)",
        );
    }
    let extern_fixed = seed::compiler_supports_extern_fixed(layout.is_some());
    let print = seed::compiler_supports_native_print(layout.is_some());
    // Admission and the image see a number at the place of a `bool`, number calls and dynamic
    // alloc sizes as the MLIR build does.
    let written = shadow::origins(&source_set, &paths[0], &user_sources);
    let places = texts::Places::of(&user_sources, &std_asserts, &std_sources);
    let (user_sources, number_in_bool) = texts::of(user_sources, &written, lane_v1, &places);

    // Admission and emission use the same captured, composed user region. The lane check walks
    // every retained user body, including uncalled functions, and each reached seed body
    // (`LaneSeed`). A function with a name of the seed is refused only where `own_names::refused`
    // says so. The compiler's own refusal is a second fence, with no backend fallback.
    let fence_source = crate::build::native_image::compose_user_region(&user_sources);
    // MARK FIRST: the compiler judges a source with the word `raw_memory` before each check below.
    if fence_source.windows(10).any(|w| w == b"raw_memory") {
        let marked = crate::build::native_image::compose_image_with_layout(
            &std_blob,
            &user_sources,
            layout.as_ref(),
        );
        outcome::mark_verdict(outcome::run_compiler(&marked.bytes, layout.is_some()).0);
    }

    // ADMISSION over the merged program. The fence must reason about the same text the ELF
    // receives, so everything below parses THIS composition once -- never each file separately, and
    // never a splice of independently lowered IR modules (IRModule::default starts next_id at 0, so
    // that would alias ValueIds and corrupt value_types).
    //
    // Reserved names come from the std blob TEXT rather than by parsing std: the backend must keep
    // working on a build whose feature set the Rust parser would reject, and the scan
    // over-approximates, which is the safe direction for a set whose only use is to refuse.
    let reserved = crate::ir::native_closure::reserved_names_from_text(&String::from_utf8_lossy(
        std_blob.as_bytes(),
    ));
    // ONE parse, ONE lower: the fence gets the admitted module and derives none of its own.
    // The merged image is lowered under the CAPTURE'S OWN table. Without it, lowering cannot
    // resolve a receiver that a sibling module declares -- a cross-module enum variant reaches
    // `lower.rs`'s "refusing to emit const 0" guard and aborts the process instead of producing
    // a diagnostic. Measured: `Color.Red` declared in `src/a/helper.mind` and used from the entry
    // panicked here, while the same construct in ONE file refused cleanly.
    //
    // `None` for a single translation unit: nothing is installed for the pinned artifact corpus.
    #[cfg(feature = "cross-module-imports")]
    let _scope_guard = resolved_scope.as_ref().map(|s| s.install());
    #[cfg(not(feature = "cross-module-imports"))]
    let _scope_guard = resolved_scope;
    // Refuse BEFORE lowering a body under an owner that is not its own. One merged image means one
    // ambient owner for the whole lowering, and this bridge does not splice per-body SSA fragments,
    // so an owner-sensitive declaration in an imported body cannot be lowered correctly here.
    //
    // Gated with the resolver: without `cross-module-imports` there is no
    // project resolution, `Project` is never constructed, and no imported body
    // can reach the merged image in the first place.
    #[cfg(feature = "cross-module-imports")]
    if let crate::build::native_scope::NativeSourceSet::Project { sources, .. } = &source_set {
        let offenders = crate::build::native_scope::owner_sensitive_imported_bodies(sources);
        if !offenders.is_empty() {
            refuse_native(&format!(
                "imported module(s) {offenders:?} carry an owner-bearing declaration, whose \
                 meaning depends on which module declares it. The merged image is lowered under a \
                 single owner, so an imported body would be lowered under an owner that is not its \
                 own. Refusing rather than binding it to the wrong owner. \
                 (scope.owner_sensitive_imported_body)"
            ));
        }
    }
    // The text for the compiler. It alone has the line of the level, so the places of a check stay right.
    let leveled_sources = at_full_level(user_sources.clone(), full, &places);
    let leveled = crate::build::native_image::compose_user_region(&leveled_sources);
    let own = std::env::var_os(seed::OVERRIDE).is_none();
    let compose = |std: &[Vec<u8>]| {
        let std = crate::build::native_image::compose_std_blob(std);
        let (user, layout) = (&leveled_sources, layout.as_ref());
        crate::build::native_image::compose_image_with_layout(&std, user, layout).bytes
    };
    let whole_std = !own || oracle_note::never_has_trace_hash(&leveled);
    let reach = reach::Reach::of(&std_modules, &std_sources, &others, &leveled);
    let early = whole_std
        .then(|| early::start(|| compose(reach.texts()), layout.is_some()))
        .flatten();
    let early = std::cell::Cell::new(early);
    let seed = crate::ir::native_lane_profile::LaneSeed::new(&std_modules, &std_sources)
        .binding_seed_externs(seed::compiler_binds_seed_externs(layout.is_some()))
        .with_print(print)
        .with_own_names(seed::compiler_keeps_own_names(layout.is_some()))
        .with_records(seed::compiler_lowers_records(layout.is_some()))
        .with_sums(seed::compiler_lowers_sums(layout.is_some()))
        .with_others(&others, &supplied);
    let (merged_ast, omit_seed) = match admit_merged_program(
        &paths[0],
        &fence_source,
        &reserved,
        &seed,
        extern_fixed,
        layout.is_some(),
    ) {
        Ok(lowered) => lowered,
        Err(msg) => {
            refuse_native(&msg);
        }
    };
    if let Some(refusal) = number_in_bool {
        refuse_native(&refusal);
    }
    // DIALECT FENCE: an import the frozen compiler would read as a DIFFERENT extent than the
    // admission parser did. Admission above reasoned about the Rust parse; the ELF is built from
    // the frozen parse of the same bytes, so where the two disagree on where an item ends they
    // compile different programs. Refused before the frozen compiler ever sees the image.
    let unterminated = unterminated_imports(&merged_ast, &fence_source);
    if !unterminated.is_empty() {
        refuse_native(&unterminated_import_refusal(&paths[0], &unterminated));
    }
    // An entry `main` with parameters would run with them all 0 unless the
    // compiler binds them to argc/argv: refuse every shape but
    // `main(argc: i64, argv: i64)`, whose binding is verified on the artifact.
    let main_params = match admission::refuse_entry_main_with_params(&merged_ast, &paths[0]) {
        Ok(m) => m,
        Err(msg) => {
            refuse_native(&msg);
        }
    };
    // A nested binding that re-declares an enclosing name would be merged into
    // the outer binding by the frozen compiler: refuse, never miscompile.
    let fence_text = String::from_utf8_lossy(&fence_source);
    let origins = shadow::origins(&source_set, &paths[0], &user_sources);
    // A compiler carrying the scoped-nested-bindings mark gives each nested
    // `let` its own storage; the proven shadow shapes are then admitted.
    if let Err(msg) =
        admission::refuse_shadowing(&merged_ast, &fence_text, &origins, &compiler_scopes)
    {
        refuse_native(&msg);
    }
    if let Err(msg) = float_separator::refuse(&merged_ast, &fence_text, &origins) {
        refuse_native(&msg);
    }
    if let Err(msg) = inclusive_range::refuse(&merged_ast, &fence_text, &origins) {
        refuse_native(&msg);
    }
    // Compose only after namespace and type admission. A closed private-helper
    // collision omits the WHOLE unused seed, never renames a user symbol or
    // drops a user body. The ordinary path keeps the exact historical bytes.
    let selected_std = if omit_seed {
        crate::build::native_image::compose_std_blob(&[])
    } else {
        std_blob
    };
    let run = |std: &[Vec<u8>]| {
        let image = compose(std);
        let ran = early.take().and_then(|early| early.take(&image));
        ran.unwrap_or_else(|| outcome::run_compiler(&image, layout.is_some()))
    };
    let compile = |std: &[Vec<u8>]| reach.compile(std, run);
    let std_texts: &[Vec<u8>] = if omit_seed { &[] } else { &std_sources };
    let program = (&leveled[..], &merged_ast);
    let ((run, elf), early) = oracle_note::beside(std_texts, program, own, compile, outcome::note);
    // Each line that a build says behind its file stands here, so that a kept build says it too.
    let said = run.stderr.as_ref();
    let std_note = (!parts.is_empty() && !omit_seed)
        .then(|| std_parts::evidence(&parts, &source_set.ordered().join(&b'\n')));
    let reports = reports::Reports::of(&[
        &|_| std_note.as_deref().map(std_parts::report),
        &|verbose| outcome::level_report(said, verbose),
        &|verbose| outcome::dropped_report(said, verbose),
        &|verbose| reach.report(verbose),
    ]);
    let form = || crate::ir::native_lane_profile::refused_form(&merged_ast, &seed, extern_fixed);
    let program = outcome::Program {
        path: &paths[0],
        text: &fence_text,
        ast: &merged_ast,
        added: u64::from(leveled_sources.first() != user_sources.first()),
        form: &form,
    };
    let mut elf_bytes = outcome::finish_compiler_run(run, Some(program))
        .unwrap_or_else(|code| reach.leave(code, req.verbose));
    // A real static ELF (magic + ET_EXEC), never an empty/garbage artifact.
    if elf_bytes.len() < 256 || &elf_bytes[0..4] != b"\x7fELF" {
        eprintln!(
            "error[backend-native]: compiler produced a non-ELF/short artifact ({} bytes); \
             refusing to write.",
            elf_bytes.len()
        );
        process::exit(1);
    }
    // BACKSTOP: admission already proved the program defines `main` (a missing
    // root is refused as closure.missing_entry_root), so an artifact whose entry
    // is the frozen compiler's no-`main` library stub means the compiler did not
    // see the `main` that was admitted. Whatever the cause, that artifact is a
    // silent `exit(0)` and never a correct build of this program.
    if let Err(why) = check_entry_is_not_no_main_stub(&elf_bytes, layout.as_ref()) {
        refuse_native(&format!(
            "`{}`: {why}; the source declares `main`, so this \
             artifact would not run the admitted program. No artifact written. \
             (native.entry_is_no_main_stub)",
            paths[0]
        ));
    }
    // W4b: `main(argc: i64, argv: i64)` was admitted on condition that the
    // compiler binds both parameters; a seed without the binding is refused here.
    if main_params == admission::MainParams::ArgcArgv {
        if let Err(why) = check_entry_binds_main_params(&elf_bytes, layout.as_ref()) {
            refuse_native(&format!(
                "`{}`: the entry `fn main` declares parameter(s) [\"argc\", \"argv\"], but {why} (a \
                 silent miscompile). Use a compiler seed that binds `main(argc, argv)`, declare \
                 `fn main()`{MLIR_OR}. No artifact written. (native.entry_main_has_params)",
                paths[0]
            ));
        }
    }

    // The artifact must carry exactly the requested layout. A seed that predates
    // v2 headers (or ignores them) would otherwise hand back a default-layout
    // image for a bounded request -- one that cannot load under the cap.
    if let Some(l) = &layout {
        let want = l.expected_bss_segments().to_vec();
        match crate::build::native_image::rw_load_segments(&elf_bytes) {
            Some(got) if got == want => {}
            got => {
                eprintln!(
                    "error[backend-native]: compiler '{elf}' produced an image whose \
                     arena/stack segments {got:?} do not match the requested `{profile}` \
                     layout {want:?} (vaddr, memsz); refusing to write. Use a seed built \
                     for explicit layouts."
                );
                process::exit(1);
            }
        }
    }

    // ORACLE-NOTE: the provenance note must equal its oracle; admission's lowering scope ends first.
    #[cfg(feature = "cross-module-imports")]
    drop(_scope_guard);
    let source = (selected_std.as_bytes(), &leveled[..]);
    let texts = (std_texts, early);
    if let Err(msg) =
        oracle_note::check_trace_note(&elf_bytes, texts, source, &merged_ast, &paths[0])
    {
        refuse_native(&msg);
    }
    if let Some(text) = &std_note {
        elf_bytes = std_parts::with_note(elf_bytes, text)
            .unwrap_or_else(|| refuse_native("the image has no note (native.trace_note_absent)"));
    }
    unchanged::publish(out_path, &elf_bytes, record.as_ref(), &reports);
    reports.say(req.verbose);
}

#[cfg(feature = "std-surface")]
/// Admit the merged program under the lane check: ambiguity first, then the entry-rooted closure.
///
/// Order is load-bearing. Reachability walks the FIRST definition of a duplicated name while the
/// compiler executes the LAST, so ambiguity has to be refused before reachability is computed.
fn admit_merged_program(
    path: &str,
    merged: &[u8],
    reserved: &std::collections::BTreeSet<String>,
    seed: &crate::ir::native_lane_profile::LaneSeed,
    extern_fixed: bool,
    bounded: bool,
) -> Result<(crate::ast::Module, bool), String> {
    let (std_modules, std_sources) = (seed.modules(), seed.sources());
    let text = std::str::from_utf8(merged)
        .map_err(|e| format!("`{path}`: source is not valid UTF-8: {e}"))?;
    let ast = match one_parse::take(text) {
        Some(ast) => ast,
        None => {
            // The diagnostic of the parser has the code, the line and the caret of the source.
            let diagnostics = crate::parser::parse_with_diagnostics_in_file(text, Some(path))
                .err()
                .unwrap_or_default();
            if let Some(twice) = admission::declared_twice(&diagnostics, path) {
                return Err(twice);
            }
            refuse_parse(&diagnostics, text);
        }
    };
    let class = admission::refuse_check_time_lowering(&ast, text, path)?;
    // A lowering refusal propagates as an explicit refusal. It is never
    // unwrapped and never becomes an empty successful module.
    //
    // `lower_to_ir` is fallible: it reports a `MaterializationRefusal` where it
    // once aborted the process. That refusal is carried into THIS path's own
    // refusal channel with a stable kind, so a lowering failure reads as a
    // native-backend diagnostic like every other refusal here rather than as a
    // panic or an empty module. `InvalidLoweringReceiver` in particular is the
    // structured form of the old "refusing to emit const 0" abort.
    // The name checks the MLIR path runs before lowering, plus symbolic
    // dimensions read as values: each used to reach a lowering `panic!` (exit
    // 101). Lowering then runs behind a panic boundary for anything else.
    let mut types = admission::refuse_checked(&ast, text, path)?;
    let new: Vec<_> = class.into_iter().filter(|d| !types.contains(d)).collect();
    types.extend(new);
    admission::refuse_symbolic_dims_read_as_values(&ast, text, path)?;
    // A struct pattern is read as field reads, as in the MLIR route, and a tuple `let` as one `let` for
    // each name: the lowering then knows each name, and the lane fence names what it does not take.
    #[cfg(feature = "std-surface")]
    let ast = {
        let mut ast = ast;
        crate::eval::struct_patterns::desugar(&mut ast);
        admission::tuple_lets::write_out(&mut ast);
        if seed::compiler_closes_ends(bounded) {
            admission::open_ends::write_out(&mut ast);
        }
        ast
    };
    let lane_error = |r: crate::ir::native_lane_profile::LaneProfileRejection| {
        let seed_text = r.seed_module.as_deref().and_then(|m| seed.text(m));
        admission::lane_refusal(&r, path, &ast, text, seed_text)
    };
    let refused = own_names::refused(seed, reserved);
    // Specific guards own their pinned kinds: a whole-array binop, for one. The lane fence follows.
    let lowering =
        admission::lane_guards_before_fence(path, &ast, text, merged, std_sources, &refused)?;
    let known = [std_modules, seed.supplied()].concat();
    crate::build::native_scope::refuse_non_seed_std_imports(&ast, text, path, &known)?;
    admission::refuse_lists(&ast, seed::compiler_lowers_lists(bounded)).map_err(lane_error)?;
    admission::refuse_second_names(&ast, text, seed::compiler_lowers_records(bounded))
        .map_err(lane_error)?;
    // enforced-by: RI-D1-PROFILE
    crate::ir::native_lane_profile::profile_lane_admits_source_seeded(&ast, seed, extern_fixed)
        .map_err(lane_error)?;
    let ir = match lowering {
        admission::LaneLowering::Ready(ir) => *ir,
        admission::LaneLowering::FenceMayOwn(lower_error) => return Err(lower_error),
    };
    let edges =
        crate::ir::native_lane_profile::profile_lane_admits_seeded(&ast, &ir, seed, extern_fixed)
            .map_err(lane_error)?;
    // A dynamic image's file-backed RW load counts against
    // `rw_load_segments`; refuse the bounded profile until that check
    // filters BSS loads (report concern 6).
    if bounded && !(edges.externs.is_empty() && edges.seed_externs.is_empty()) {
        return Err(format!(
            "`{path}`: a user `extern \"C\"` block cannot be combined with the \
             bounded native profile (scope.bounded_extern). No artifact written."
        ));
    }
    // Extern names are terminal edges of the closure, exactly like
    // intrinsics: they have no body in this image and must not be read as
    // a missing user definition.
    let mut bindings = namespace::intrinsic_bindings(&ir);
    bindings.extend(edges.externs);
    bindings.extend(edges.print);
    // Omission sees the intrinsic and extern bindings only: a seed call keeps the seed.
    let omit_seed = own_names::omit_seed(&ast, seed, [reserved, &refused], &bindings)
        .map_err(|r| admission::closure_refusal(&r, &ast, text, path))?;
    let empty = std::collections::BTreeSet::new();
    // Admitted seed functions are terminal edges, like intrinsics.
    let terminal: std::collections::BTreeMap<_, _> =
        bindings.into_iter().chain(edges.seed).collect();
    crate::ir::native_closure::admit_native_lane_closure(
        &ast,
        &ir,
        "main",
        if omit_seed { &empty } else { &refused },
        &terminal,
    )
    .map_err(|r| {
        // A program without `main` is told of its type errors too.
        let closure = admission::closure_refusal(&r, &ast, text, path);
        let types = admission::type_errors(&types, &ast, text, path);
        let types = types.filter(|_| r.kind == "closure.missing_entry_root");
        [Some(closure), types]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join("\n")
    })?;
    admission::refuse_types(types, &ast, text, path)?;
    // The last one: a program with another refusal keeps that one.
    admission::refuse_unsigned_reads(&ast).map_err(|r| lane_error(r) + admission::UNSIGNED_READ)?;
    Ok((ast, omit_seed))
}
