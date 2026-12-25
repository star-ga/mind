// Copyright 2025 STARGA Inc.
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

//! RFC 0007 (Mindcraft) Phase 5 — `mindc check` project-walker driver.
//!
//! Combines format-check + lint + type-check into a single fast pass over a
//! set of `.mind` files. Emits aggregated diagnostics with `file:line:col`
//! positions.
//!
//! Public entry point: [`run_check`].

mod early_failure;
mod fmt_pass;
pub mod gitignore;
#[cfg(feature = "cross-module-imports")]
mod own_scope;
pub mod reporter;

use std::fs;
use std::path::{Path, PathBuf};

use crate::fmt::replace::replace_source;
use crate::lint::rules::register_defaults;
use crate::lint::{check_source as lint_source, mind_twin::agree, rule::RuleRegistry};
use crate::project::{
    MindcraftConfig, ProjectManifest, RuleSeverity, governing_project_root, load_manifest,
};
use crate::type_checker::check_module_types_in_file;
#[cfg(feature = "std-surface")]
use crate::type_checker::const_values::cycles;

use gitignore::{
    build_gitignore_filter_from, collect_mind_files, find_git_root, find_git_root_from, project_set,
};

// ---------------------------------------------------------------------------
// Public diagnostic schema
// ---------------------------------------------------------------------------

/// The source pass that produced a [`CheckDiagnostic`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckPhase {
    Fmt,
    Lint,
    TypeCheck,
}

/// Severity of a [`CheckDiagnostic`].
///
/// Mirrors [`RuleSeverity`] but without the `Off` variant (off rules produce
/// no diagnostics) and adds parity with the compiler's `Severity::Error`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckSeverity {
    Info,
    Warn,
    Error,
}

impl CheckSeverity {
    fn as_str(self) -> &'static str {
        match self {
            CheckSeverity::Info => "info",
            CheckSeverity::Warn => "warn",
            CheckSeverity::Error => "error",
        }
    }

    fn is_error(self) -> bool {
        self == CheckSeverity::Error
    }
}

impl From<RuleSeverity> for CheckSeverity {
    fn from(s: RuleSeverity) -> Self {
        match s {
            RuleSeverity::Off | RuleSeverity::Info => CheckSeverity::Info,
            RuleSeverity::Warn => CheckSeverity::Warn,
            RuleSeverity::Error => CheckSeverity::Error,
        }
    }
}

/// A single diagnostic produced by the `mindc check` pass.
///
/// The schema is the stable contract for `--reporter json` (RFC 0007 §6).
#[derive(Debug, Clone, serde::Serialize)]
pub struct CheckDiagnostic {
    /// Source file.
    pub file: PathBuf,
    /// 1-based line number.
    pub line: usize,
    /// 1-based column number.
    pub col: usize,
    /// Severity.
    pub severity: CheckSeverity,
    /// Human-readable message.
    pub message: String,
    /// Stable rule / phase identifier, e.g. `"lint::trailing_whitespace"` or
    /// `"fmt::drift"` or `"type_check::E001"`.
    pub rule_id: String,
    /// Which toolchain pass produced this diagnostic.
    pub phase: CheckPhase,
    /// Optional human-readable fix hint.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub help: Option<String>,
    /// Byte-range replacement sourced from lint auto-fix (not serialised).
    ///
    /// Present only on diagnostics that have a machine-applicable fix.
    /// Used internally by `--fix`; not emitted in JSON/LSP reporters.
    #[serde(skip)]
    pub auto_fix: Option<crate::lint::rule::Fix>,
}

impl CheckDiagnostic {
    /// Return the human-reporter line:
    /// `<path>:<line>:<col>: <severity>: <message> [<rule_id>]`
    pub fn human_line(&self) -> String {
        format!(
            "{}:{}:{}: {}: {} [{}]",
            self.file.display(),
            self.line,
            self.col,
            self.severity.as_str(),
            self.message,
            self.rule_id,
        )
    }
}

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

/// Which passes to run. All default to `true`.
#[derive(Debug, Clone)]
pub struct CheckOptions {
    pub run_fmt: bool,
    pub run_lint: bool,
    pub run_typecheck: bool,
    pub reporter: ReporterKind,
    pub paths: Vec<String>,
    /// When `true`, apply machine-applicable fixes and rewrite files.
    pub fix: bool,
}

impl Default for CheckOptions {
    fn default() -> Self {
        Self {
            run_fmt: true,
            run_lint: true,
            run_typecheck: true,
            reporter: ReporterKind::Human,
            paths: Vec::new(),
            fix: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReporterKind {
    Human,
    Json,
    /// Emit LSP-compatible Diagnostic JSON (RFC 0007 Phase 6).
    ///
    /// Each diagnostic is serialised as an LSP `Diagnostic` object:
    /// `{ uri, range: { start: { line, character }, end: { line, character } },
    ///   severity, message, source, code }`.
    Lsp,
}

// ---------------------------------------------------------------------------
// Top-level driver
// ---------------------------------------------------------------------------

/// Run `mindc check` and return the exit code (0 = clean, 1 = errors).
///
/// When `opts.fix` is `true`, machine-applicable fixes are applied iteratively
/// (up to 5 rounds) and the summary is printed to stdout. The function itself
/// does not call `process::exit`.
pub fn run_check(opts: &CheckOptions) -> i32 {
    if opts.fix {
        return run_check_fix(opts);
    }

    let project = load_check_project();
    let config = project
        .as_ref()
        .map(|(_, m)| m.mindcraft.clone())
        .unwrap_or_default();
    let mut registry = RuleRegistry::new();
    register_defaults(&mut registry);

    let files = match resolve_paths(&opts.paths, &config, project) {
        Ok(f) => f,
        Err(e) => {
            let first = opts.paths.first().map(Path::new);
            return early_failure::report(opts.reporter, first, &format!("error[check]: {e}"));
        }
    };

    if files.is_empty() {
        match opts.reporter {
            ReporterKind::Json | ReporterKind::Lsp => println!("[]"),
            ReporterKind::Human => {}
        }
        return 0;
    }

    let captured = match capture_sources(&files).and_then(|s| agree(&s, opts.run_lint).map(|()| s))
    {
        Ok(captured) => captured,
        Err(err) => {
            let first = files.first().map(PathBuf::as_path);
            return early_failure::report(opts.reporter, first, &format!("error[check]: {err}"));
        }
    };

    #[cfg(feature = "cross-module-imports")]
    let shared = match crate::project::single_file_scope::install_for_check(&captured) {
        Ok(guard) => guard,
        Err(err) => {
            let first = captured.first().map(|(path, _)| path.as_path());
            return early_failure::report(opts.reporter, first, &err.to_string());
        }
    };

    let found = check_files(&captured, &config, &registry, opts);
    #[cfg(feature = "cross-module-imports")]
    let found = own_scope::check_again(shared, &captured, found, &config, &registry, opts);
    let mut all_diags: Vec<CheckDiagnostic> = found.into_iter().flatten().collect();

    // Sort globally by (file, line, col) for deterministic multi-file output.
    all_diags.sort_by(|a, b| {
        a.file
            .cmp(&b.file)
            .then_with(|| a.line.cmp(&b.line))
            .then_with(|| a.col.cmp(&b.col))
    });

    let has_errors = all_diags.iter().any(|d| d.severity.is_error());

    match opts.reporter {
        ReporterKind::Human => {
            for d in &all_diags {
                println!("{}", d.human_line());
            }
        }
        ReporterKind::Json => match serde_json::to_string_pretty(&all_diags) {
            Ok(json) => println!("{json}"),
            Err(e) => {
                eprintln!("error[check]: JSON serialisation failed: {e}");
                return 1;
            }
        },
        ReporterKind::Lsp => match reporter::emit_lsp_diagnostics(&all_diags) {
            Ok(json) => println!("{json}"),
            Err(e) => {
                eprintln!("error[check]: LSP serialisation failed: {e}");
                return 1;
            }
        },
    }

    if has_errors { 1 } else { 0 }
}

// ---------------------------------------------------------------------------
// --fix driver
// ---------------------------------------------------------------------------

/// Maximum number of fix-recheck iterations before giving up.
const MAX_FIX_ITERATIONS: usize = 5;

/// Run `mindc check --fix`: apply machine-applicable fixes iteratively.
///
/// For every `fmt::drift` diagnostic, write the formatted version.
/// For every lint diagnostic with an `auto_fix`, apply the byte-range edit.
/// Re-check until no fixable diagnostics remain or `MAX_FIX_ITERATIONS` is
/// reached.  Prints a summary line and returns the exit code.
fn run_check_fix(opts: &CheckOptions) -> i32 {
    let project = load_check_project();
    let config = project
        .as_ref()
        .map(|(_, m)| m.mindcraft.clone())
        .unwrap_or_default();
    let mut registry = RuleRegistry::new();
    register_defaults(&mut registry);

    let files = match resolve_paths(&opts.paths, &config, project) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("error[check]: {e}");
            return 1;
        }
    };

    if files.is_empty() {
        println!("Fixed 0 files, 0 unfixable diagnostics remaining.");
        return 0;
    }

    #[cfg(feature = "cross-module-imports")]
    let captured = match capture_sources(&files) {
        Ok(captured) => captured,
        Err(err) => {
            eprintln!("error[check]: {err}");
            return 1;
        }
    };

    #[cfg(feature = "cross-module-imports")]
    let shared = match crate::project::single_file_scope::install_for_check(&captured) {
        Ok(guard) => guard,
        Err(err) => {
            eprintln!("{err}");
            return 1;
        }
    };

    let (mut total_fixed_files, mut failed, mut converged) = (0usize, false, true);

    for path in &files {
        let fixed = fix_file_iteratively(path, &config, &registry, opts);
        match fixed {
            Ok(FixResult::Fixed) => total_fixed_files += 1,
            Ok(FixResult::Clean) => {}
            Ok(FixResult::DidNotConverge) => {
                converged = false;
                eprintln!(
                    "warning[check]: --fix did not converge after {MAX_FIX_ITERATIONS} \
                     iterations for {}",
                    path.display()
                );
            }
            Err(e) => {
                eprintln!("error[check]: {}: {e}", path.display());
                failed = true;
            }
        }
    }

    // Final pass: collect remaining unfixable diagnostics.
    let read = |path: &PathBuf| Some((path.clone(), fs::read_to_string(path).ok()?));
    let written: Vec<(PathBuf, String)> = files.iter().filter_map(read).collect();
    let found = check_files(&written, &config, &registry, opts);
    #[cfg(feature = "cross-module-imports")]
    let found = own_scope::check_again(shared, &written, found, &config, &registry, opts);
    let remaining = found
        .iter()
        .flatten()
        .filter(|d| d.auto_fix.is_none() && d.phase != CheckPhase::Fmt)
        // A `// mind:` line with no effect is no fault of the program: no exit status.
        .filter(|d| d.rule_id != "type_check::inactive_directive")
        .count();

    println!(
        "Fixed {total_fixed_files} file{}, {remaining} unfixable diagnostic{} remaining.",
        if total_fixed_files == 1 { "" } else { "s" },
        if remaining == 1 { "" } else { "s" },
    );

    if !converged {
        eprintln!("warning[check]: some files did not converge in {MAX_FIX_ITERATIONS} iterations");
    }

    i32::from(failed || remaining > 0)
}

fn capture_sources(files: &[PathBuf]) -> Result<Vec<(PathBuf, String)>, String> {
    files
        .iter()
        .map(|path| {
            fs::read_to_string(path)
                .map(|source| (path.clone(), source))
                .map_err(|err| format!("{}: {err}", path.display()))
        })
        .collect()
}

#[derive(Debug)]
enum FixResult {
    Clean,
    Fixed,
    DidNotConverge,
}

/// Apply fixes to a single file, re-checking up to `MAX_FIX_ITERATIONS` times.
fn fix_file_iteratively(
    path: &Path,
    config: &crate::project::MindcraftConfig,
    registry: &RuleRegistry,
    opts: &CheckOptions,
) -> Result<FixResult, String> {
    let mut any_written = false;

    for _iter in 0..MAX_FIX_ITERATIONS {
        let source = fs::read_to_string(path).map_err(|e| format!("cannot read: {e}"))?;
        agree(&[(path, &source)], opts.run_lint)?;

        let diags = check_file(path, &source, config, registry, opts);

        // Separate fixable from unfixable.
        let fixable: Vec<&CheckDiagnostic> = diags
            .iter()
            .filter(|d| d.auto_fix.is_some() || d.phase == CheckPhase::Fmt)
            .collect();

        if fixable.is_empty() {
            return Ok(if any_written {
                FixResult::Fixed
            } else {
                FixResult::Clean
            });
        }

        // Prioritise fmt::drift: if the file is not formatted, write the
        // formatted version and re-check in the next iteration.  Do NOT also
        // apply lint byte-range edits in the same pass — those offsets are for
        // the original source and would be invalid after reformatting.
        let has_fmt_drift = fixable.iter().any(|d| d.phase == CheckPhase::Fmt);
        if has_fmt_drift {
            let formatted = crate::fmt::format_source(&source, &config.format)
                .map_err(|e| format!("format error: {e}"))?;
            if formatted != source {
                replace_source(path, &source, &formatted)?;
                any_written = true;
                continue; // re-check from scratch with the formatted source
            }
            // If fmt produced the same source (shouldn't happen if fmt::drift
            // was reported), fall through to lint fixes below.
        }

        // No fmt drift is left: apply the lint auto-fixes to the current source.
        let mut edits: Vec<crate::lint::rule::Fix> =
            fixable.iter().filter_map(|d| d.auto_fix.clone()).collect();

        if edits.is_empty() {
            return Ok(if any_written {
                FixResult::Fixed
            } else {
                FixResult::Clean
            });
        }

        edits.sort_by_key(|e| e.range.start);
        // Remove overlapping edits: keep the first (lowest offset).
        edits.dedup_by(|a, b| {
            // `a` comes after `b` in sorted order.
            // Drop `a` if it overlaps with `b`.
            a.range.start < b.range.end
        });

        let fixed_source = apply_edits(&source, &edits)?;

        if fixed_source == source {
            return Ok(if any_written {
                FixResult::Fixed
            } else {
                FixResult::Clean
            });
        }

        // A fix of a rule keeps the program, as the formatter does. If not, nothing is written.
        crate::fmt::keeps_program(&source, &fixed_source).map_err(|e| e.to_string())?;
        replace_source(path, &source, &fixed_source)?;
        any_written = true;
    }

    Ok(FixResult::DidNotConverge)
}

/// Apply a sorted (reverse-offset) list of non-overlapping byte-range edits.
fn apply_edits(source: &str, edits: &[crate::lint::rule::Fix]) -> Result<String, String> {
    let src_bytes = source.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(src_bytes.len());
    let mut cursor = 0usize;

    // Edits must be sorted in reverse order (largest start first) so we
    // process them back-to-front and rebuild the string front-to-back by
    // reversing the list here.
    let mut ordered: Vec<_> = edits.iter().collect();
    ordered.sort_by_key(|e| e.range.start);

    for edit in &ordered {
        if edit.range.start > src_bytes.len() || edit.range.end > src_bytes.len() {
            return Err(format!(
                "fix range {}..{} out of bounds (source len {})",
                edit.range.start,
                edit.range.end,
                src_bytes.len()
            ));
        }
        if edit.range.start < cursor {
            // Overlapping edit — skip.
            continue;
        }
        out.extend_from_slice(&src_bytes[cursor..edit.range.start]);
        out.extend_from_slice(edit.replacement.as_bytes());
        cursor = edit.range.end;
    }
    out.extend_from_slice(&src_bytes[cursor..]);

    String::from_utf8(out).map_err(|e| format!("fix produced invalid UTF-8: {e}"))
}

// ---------------------------------------------------------------------------
// Project and config loading
// ---------------------------------------------------------------------------

/// The project that governs the current directory (the root `mindc build`
/// takes there) and its manifest, read once for the config and the file set.
fn load_check_project() -> Option<(PathBuf, ProjectManifest)> {
    let root = governing_project_root().ok()?;
    let manifest = load_manifest(&root).ok()?;
    Some((root, manifest))
}

// ---------------------------------------------------------------------------
// Path resolution with VCS filtering
// ---------------------------------------------------------------------------

/// The files `paths` name, sorted. A named file is itself, also when the
/// ignore file matches it. A directory is the `*.mind` files below it that
/// the ignore filter keeps, in a project's source set or not. With no path, a
/// project's check takes every file of the source set its build compiles
/// (`gitignore::project_set`) and reports how many walked files that leaves
/// out; outside a project it walks the current directory.
fn resolve_paths(
    paths: &[String],
    config: &MindcraftConfig,
    project: Option<(PathBuf, ProjectManifest)>,
) -> Result<Vec<PathBuf>, String> {
    crate::lint::mind_twin::compare_mode()?; // an unknown mode is an error before any file
    let roots: Vec<PathBuf> = if paths.is_empty() {
        vec![std::env::current_dir().map_err(|e| format!("cannot read current directory: {e}"))?]
    } else {
        paths.iter().map(PathBuf::from).collect()
    };

    // Determine repo root: prefer a git root found relative to the first
    // input path/directory, falling back to CWD-relative discovery.
    // This allows tests that create synthetic git repos in tmpdirs to work
    // correctly even when the test binary's CWD is a different repo.
    let repo_root = {
        let candidate_start = roots.first().map(|p| {
            if p.is_file() {
                p.parent()
                    .map(|d| d.to_path_buf())
                    .unwrap_or_else(|| p.clone())
            } else {
                p.clone()
            }
        });
        candidate_start
            .and_then(|start| find_git_root_from(&start))
            .or_else(find_git_root)
    };

    // Build gitignore filter if VCS integration is enabled.
    let filter = if config.vcs.use_ignore_file {
        Some(build_gitignore_filter_from(repo_root.as_deref()))
    } else {
        None
    };

    if let Some(project) = project.filter(|_| paths.is_empty()) {
        if let Some(set) = project_set(project, filter.as_ref(), repo_root.as_deref())? {
            return Ok(set);
        }
    }

    let mut out: Vec<PathBuf> = Vec::new();
    for root in roots {
        if root.is_file() {
            // A named file is checked, also when the ignore file matches it.
            out.push(root);
        } else if root.is_dir() {
            collect_mind_files(&root, &mut out, filter.as_ref(), repo_root.as_deref())
                .map_err(|e| format!("{}: {e}", root.display()))?;
        } else {
            return Err(format!("'{}' does not exist", root.display()));
        }
    }

    out.sort(); // deterministic ordering
    Ok(out)
}

// ---------------------------------------------------------------------------
// Per-file check
// ---------------------------------------------------------------------------

/// The findings of each of `files`. Of several files each one has its name in their shared table,
/// as in a check of it alone: a rule that asks what the file imports finds its imports by that name.
fn check_files(
    files: &[(PathBuf, String)],
    config: &MindcraftConfig,
    registry: &RuleRegistry,
    opts: &CheckOptions,
) -> Vec<Vec<CheckDiagnostic>> {
    #[cfg(feature = "cross-module-imports")]
    let names = crate::project::single_file_scope::shared_names(files);
    let check = |(path, source): &(PathBuf, String)| {
        #[cfg(feature = "cross-module-imports")]
        let _name = names(path);
        check_file(path, source, config, registry, opts)
    };
    files.iter().map(check).collect()
}

fn check_file(
    path: &Path,
    source: &str,
    config: &MindcraftConfig,
    registry: &RuleRegistry,
    opts: &CheckOptions,
) -> Vec<CheckDiagnostic> {
    let mut out: Vec<CheckDiagnostic> = Vec::new();

    // ── Format-check pass ───────────────────────────────────────────────────
    if opts.run_fmt {
        fmt_pass::check_fmt(path, source, config, &mut out);
    }

    // ── Lint pass ───────────────────────────────────────────────────────────
    if opts.run_lint {
        check_lint(path, source, config, registry, &mut out);
    }

    // ── Type-check pass ─────────────────────────────────────────────────────
    if opts.run_typecheck {
        check_types(path, source, &mut out);
    }

    out
}

/// Lint pass: run all registered rules via `check_source`.
fn check_lint(
    path: &Path,
    source: &str,
    config: &MindcraftConfig,
    registry: &RuleRegistry,
    out: &mut Vec<CheckDiagnostic>,
) {
    let lint_diags = lint_source(source, path, config, registry);
    for d in lint_diags {
        let (line, col) = offset_to_line_col(source, d.span.start);
        out.push(CheckDiagnostic {
            file: path.to_path_buf(),
            line,
            col,
            severity: CheckSeverity::from(d.severity),
            message: d.message,
            rule_id: d.rule_id,
            phase: CheckPhase::Lint,
            help: d.help,
            auto_fix: d.auto_fix,
        });
    }
}

/// Type-check pass: parse + type-check; emit any type errors.
fn check_types(path: &Path, source: &str, out: &mut Vec<CheckDiagnostic>) {
    // Parse through the pretty-diagnostic adapter (not `parse` / not
    // `parse_with_trivia`) so the `#[bimap]` derive runs on the check path — the
    // single expansion chokepoint — AND each parse/expansion diagnostic keeps its
    // real span + E-code. The raw `parse` adapter folds every diagnostic to
    // `offset 0`, so E2017-E2022 would point at file start (1:1) instead of the
    // offending variant. `check_types` discards trivia anyway; fmt/doc/lint keep
    // `parse_with_trivia` and never see the synthesised fns.
    let file_name = path.to_str();
    let directives = crate::diagnostics::inactive_directives(source, file_name);
    push_compiler_diags(path, directives, out);
    let mut module = match crate::parser::parse_with_diagnostics_in_file(source, file_name) {
        Ok(m) => m,
        Err(diags) => {
            for d in diags {
                let (line, col) = match &d.span {
                    Some(s) => (s.line, s.column),
                    None => offset_to_line_col(source, 0),
                };
                out.push(CheckDiagnostic {
                    file: path.to_path_buf(),
                    line,
                    col,
                    severity: CheckSeverity::Error,
                    message: d.message.clone(),
                    rule_id: format!("type_check::{}", d.code),
                    phase: CheckPhase::TypeCheck,
                    help: None,
                    auto_fix: None,
                });
            }
            return;
        }
    };

    // A path that a local wins reads the local, as on the build path.
    if let Some(read) = crate::type_checker::local_qualifier::unfold(&module) {
        module = read;
    }

    // Salov loop-collapse S1: run the `#[collapse]` rewrite on the check path
    // too, so an annotated-but-unprovable affine loop surfaces its `E2201`
    // during `mindc check` (not only at build time).
    // `mindc check` only surfaces reject diagnostics; the collapse receipts (S4)
    // are consumed by the `--emit-evidence` build path, not the check path.
    let (collapse_diags, _collapse_receipts) =
        crate::opt::collapse::collapse_module(&mut module, source, file_name);
    push_compiler_diags(path, collapse_diags, out);

    // Run the SAME desugars the build path runs before type-checking
    // (`pipeline::compile_source_with_name`). Without them `mindc check` sees
    // `Node::ImplBlock` / `Node::Closure` where the build sees the top-level fns
    // they lower to, so every check that walks function bodies — the #237
    // collection-mutation gate included — silently skipped an impl method or a
    // closure body that the build then refused: a check/build disagreement of
    // exactly the kind #237 is about, fixed in the shared frontend rather than
    // worked around per-rule. Their own diagnostics now reach `check` too.
    let traits = crate::eval::desugar_traits(&mut module, source, file_name);
    let closures = crate::eval::desugar_closures(&mut module, source, file_name);
    push_compiler_diags(path, traits, out);

    let env = crate::type_checker::TypeEnv::default();
    let types = check_module_types_in_file(&module, source, file_name, &env);
    #[cfg(feature = "std-surface")]
    let types = cycles::with_unread(types, &module, source, file_name);
    let types = crate::eval::closures::one_report(closures, types);
    push_compiler_diags(path, types, out);
}

/// Re-emit compiler `Diagnostic`s as `check`-schema diagnostics.
///
/// Preserve severity and source locations for collapse, trait/closure
/// desugaring, and type-checking diagnostics through the same conversion.
fn push_compiler_diags(
    path: &Path,
    diags: Vec<crate::diagnostics::Diagnostic>,
    out: &mut Vec<CheckDiagnostic>,
) {
    for d in diags {
        let (line, col) = match &d.span {
            Some(span) => (span.line, span.column),
            None => (1, 1),
        };
        out.push(CheckDiagnostic {
            file: path.to_path_buf(),
            line,
            col,
            severity: match d.severity {
                crate::diagnostics::Severity::Error => CheckSeverity::Error,
                crate::diagnostics::Severity::Warning => CheckSeverity::Warn,
            },
            message: d.message,
            rule_id: format!("type_check::{}", d.code),
            phase: CheckPhase::TypeCheck,
            help: d.help,
            auto_fix: None,
        });
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Convert a byte offset into 1-based (line, col).
pub fn offset_to_line_col(source: &str, offset: usize) -> (usize, usize) {
    let mut line = 1usize;
    let mut col = 1usize;
    let mut count = 0usize;
    for ch in source.chars() {
        if count >= offset {
            break;
        }
        if ch == '\n' {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
        count += ch.len_utf8();
    }
    (line, col)
}
