// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Refusals the project build makes BEFORE it lowers or links a module: the raw linker error for a
//! second `main` (06) and the keys of `[build]` (09). The part also prints every diagnostic of a
//! module that takes the fallback with a refused construct (reproducer 04). MIND rows REPRO-REFUSE-MIND, REPRO-SRCSET-MIND, REPRO-MANIFEST-MIND: the MIND
//! side has no project driver or manifest loader here; each row removes its part.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{Result, anyhow};

#[cfg(feature = "cross-module-imports")]
use crate::ast::Module;
use crate::ast::Node;
use crate::diagnostics::{Diagnostic, Span};
use crate::pipeline::CompileError;

/// Codes of the lowering-refusal gate (`type_checker::lowering_refusals`). The fallback embed keeps
/// no IR of a module with one of them, and the build prints its diagnostics first.
#[cfg(feature = "std-surface")]
const GATE_CODES: [&str; 7] = {
    use crate::type_checker::lowering_refusals as lr;
    [
        lr::E_STRING_EQUALITY_OPERAND,
        lr::E_COLLECTION_MUTATION_IN_EXPR,
        lr::E_NON_FINAL_VARIANT_BINDING,
        lr::E_GUARD_ASSIGNS_BINDING,
        lr::E_LOCAL_ENUM,
        lr::E_STRING_MEMBER,
        lr::E_PRINT_OPERAND,
    ]
};
#[cfg(not(feature = "std-surface"))]
const GATE_CODES: [&str; 0] = [];

/// Does one of `diags` name an error that lowering cannot survive? An undefined identifier
/// (`E2002`), a constant that its written module does not give (`E6009`), a call of a value (`E2012`), a literal over the limit of its place (`E2408`) or a function or closure name used as a value. A construct the lowering-refusal gate owns is not
/// listed: `try_emit_mic` probes the gate and embeds no IR for that module.
/// Unsupported-but-valid constructs (`E2024`, parse-only forms) are not listed: they still embed.
pub(super) fn cannot_survive_lowering(diags: &[Diagnostic]) -> bool {
    diags.iter().any(|d| {
        matches!(d.code, "E2002" | "E2012" | "E2408")
            || d.code == crate::type_checker::FN_AS_VALUE_CODE
            || crate::type_checker::qualified_imports::not_exported(d)
    })
}

/// Does one of `diags` name a construct the lowering-refusal gate owns?
pub(super) fn refused_by_lowering_gate(diags: &[Diagnostic]) -> bool {
    diags.iter().any(|d| GATE_CODES.contains(&d.code))
}

/// Whether the compiler refused the program (the check, or a lowering it runs): the module is
/// not lowered again and the fallback embeds no IR. `E2024` alone is a valid call that only
/// native code cannot make, and such a module keeps it.
pub(super) fn program_refused(error: &CompileError) -> bool {
    use crate::type_checker::resolve::SELF_HOST_ONLY_CALL_CODE as NATIVE_ONLY;
    match error {
        CompileError::TypeError(diags) => diags.iter().any(|d| d.code != NATIVE_ONLY),
        CompileError::Materialization(_) => true,
        _ => false,
    }
}

/// Print every diagnostic of `diags` in the human form (file, line and source text).
pub(super) fn print_all(diags: &[Diagnostic], source_code: &str) {
    use crate::diagnostics::{ColorChoice, DiagnosticEmitter, DiagnosticFormat};
    DiagnosticEmitter::new(DiagnosticFormat::Human, ColorChoice::Auto)
        .emit_all(diags, Some(source_code));
}

/// A module with a gate code takes the fallback, and the fallback warning names only its first
/// error: print every diagnostic of the module first (reproducer 04).
pub(super) fn print_gate_refusals(diags: &[Diagnostic], source_code: &str) {
    if refused_by_lowering_gate(diags) {
        print_all(diags, source_code);
    }
}

/// Why a source set is refused that has a non-entry file named `lib`, `main` or `mod` at its source
/// root: that file is the crate root itself, so `use lib;` cannot reach it. A `mod.mind` in a
/// folder is the module of that folder. `entry` is canonical. Beside an entry that is a root file too
/// such a file stays: an import of the folder is refused before (`module_names::one_file_each`).
#[cfg(feature = "cross-module-imports")]
pub(crate) fn reserved_root_name<'a>(
    sources: impl IntoIterator<Item = &'a Path>,
    entry: &Path,
    source_root: &Path,
) -> Option<String> {
    use crate::project::module_table::{is_reserved_root_stem, module_path_of};
    use crate::project::sources::module_names::second_root;
    sources.into_iter().find_map(|source| {
        let stem = source.file_stem()?.to_str()?;
        let real = source.canonicalize();
        let is_entry = real.as_deref().unwrap_or(source) == entry;
        let at_root = is_reserved_root_stem(stem) && module_path_of(source, source_root) == "crate";
        let second = second_root("crate", entry, source).is_some();
        (at_root && !is_entry && !second).then(|| {
            format!(
                "module file `{}` uses the reserved crate-root name `{stem}`: it collapses to the \
                 crate root, which is `{}`, and cannot be imported as a module (`use {stem};` will \
                 not resolve). \
                 To import it, rename it to a descriptive module name (e.g. `{stem}_impl.mind`), \
                 or make it the crate entry in Mind.toml.",
                source.display(),
                entry.display()
            )
        })
    })
}

/// The diagnostics behind a fallback, unless `print_gate_refusals` already printed them.
pub(super) fn print_cause(diags: &[Diagnostic], source_code: &str) {
    if !refused_by_lowering_gate(diags) {
        print_all(diags, source_code);
    }
}

/// The diagnostics of a compile error of `file`. A lowering refusal carries the byte span of the
/// refused construct only in its text; its diagnostic gets the line and column here.
pub(super) fn diagnostics_of(error: CompileError, source: &str, file: &str) -> Vec<Diagnostic> {
    use crate::eval::materialization::MaterializationRefusal as M;
    let span = match &error {
        CompileError::Materialization(
            M::UnsupportedLoweringOperation { start, end, .. }
            | M::InvalidLoweringReceiver { start, end, .. }
            | M::UnresolvedMethodReceiver { start, end, .. }
            | M::EnumWanted { start, end }
            | M::FloatBesidePayload { start, end }
            | M::OtherNumberOfValues { start, end }
            | M::TextOrOwnType { start, end }
            | M::SecondListName { start, end }
            | M::NonConstantElement { start, end, .. }
            | M::Q16ConstantOutOfRange { start, end, .. }
            | M::Q16Unsupported { start, end, .. }
            | M::DenseLeafCount { start, end, .. }
            | M::RaggedNest { start, end, .. }
            | M::InexactIntegerFill { start, end, .. },
        ) => Some((*start, *end)),
        _ => None,
    };
    let mut diags = error.into_diagnostics(Some(file));
    if let (Some((start, end)), Some(first)) = (span, diags.first_mut()) {
        first.span = Some(Span::from_offsets(source, start, end, Some(file)));
    }
    diags
}

/// What a "does not parse" refusal adds: the line, column, code and text of the first parse
/// error of `source`, on one line. Empty when `source` parses.
#[cfg(feature = "cross-module-imports")]
pub(super) fn parse_cause(source: &str) -> String {
    let errors = crate::parser::parse_with_diagnostics(source).err();
    let Some(d) = errors.and_then(|all| all.into_iter().next()) else {
        return String::new();
    };
    let at = d
        .span
        .map(|s| format!("line {}, column {}: ", s.line, s.column));
    let at = at.unwrap_or_default();
    format!(" ({at}error[{}][{}]: {})", d.phase, d.code, d.message)
}

/// The parse of an entry and its imports, or the refusal that names its first error.
#[cfg(feature = "cross-module-imports")]
pub(super) fn parse_entry(entry: &Path, source: &str) -> Result<(Module, Vec<String>)> {
    crate::parser::parse_with_imports(source).map_err(|_| {
        let cause = parse_cause(source);
        anyhow!("entry {} does not parse{cause}", entry.display())
    })
}

/// Does `text` define a top-level `fn main`? A file that does not parse defines none here: its own
/// compile reports the parse error.
pub(super) fn defines_main(text: &str) -> bool {
    text.contains("fn main")
        && crate::parser::parse(text).is_ok_and(|m| m.items.iter().any(declares_main))
}

/// A `module` block (a `Node::Block`) gives its fns their bare names, so its
/// `main` is a program entry too.
fn declares_main(item: &Node) -> bool {
    match item {
        Node::FnDef(f, _) => f.name == "main" && !f.is_test,
        Node::Block { stmts, .. } => stmts.iter().any(declares_main),
        _ => false,
    }
}

/// The keys `BuildConfig` reads; a unit test compares this list with the struct.
const BUILD_KEYS: &str = "entry, output, optimization, target, emit, optimize, backend";

/// An unknown `[build]` key is ignored with one warning each, sorted, once per manifest and run.
/// The two spellings of the memory profile are refused: only the flag selects it (reproducer 09).
pub(super) fn check_build_keys(text: &str, manifest: &Path) -> Result<()> {
    #[derive(serde::Deserialize)]
    struct Root {
        build: Option<HashMap<String, serde::de::IgnoredAny>>,
    }
    let Ok(Root { build: Some(table) }) = toml::from_str(text) else {
        return Ok(());
    };
    let mut keys: Vec<String> = table.into_keys().collect();
    keys.retain(|k| !BUILD_KEYS.split(", ").any(|v| v == k.as_str()));
    keys.sort(); // a hash map hands the keys back in a different order on each run
    if let Some(k) = keys
        .iter()
        .find(|k| ["native-profile", "native_profile"].contains(&k.as_str()))
    {
        return Err(anyhow!(
            "`{k}` is not a [build] key: only the flag `--native-profile bounded` selects the \
             native profile (valid keys: {BUILD_KEYS})"
        ));
    }
    static SEEN: Mutex<BTreeSet<(PathBuf, String)>> = Mutex::new(BTreeSet::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    for k in keys {
        if seen.insert((manifest.to_path_buf(), k.clone())) {
            crate::diagnostics::build_warnings::note();
            eprintln!(
                "warning[build]: unknown key `{k}` in [build] of Mind.toml is ignored (valid keys: {BUILD_KEYS})"
            );
        }
    }
    Ok(())
}

/// A package has ONE program entry: every source of the build links into one executable, so a
/// second `fn main` fails at the link. Name every file that defines one, and the rule, instead.
pub(super) fn reject_second_program_entry<'a>(
    sources: impl Iterator<Item = (&'a Path, &'a str)>,
    entry: &Path,
) -> Result<()> {
    let mut mains: Vec<String> = sources
        .filter(|(_, text)| defines_main(text))
        .map(|(path, _)| format!("`{}`", path.display()))
        .collect();
    if mains.len() < 2 {
        return Ok(());
    }
    mains.sort();
    Err(anyhow!(
        "a package has one program entry (`{}`) but {} source files define `fn main`: {}. Every \
         source file of the build links into one executable, so a second `fn main` collides at \
         the link. Keep `fn main` in the entry, rename the others, or build each executable as \
         its own package of a workspace.",
        entry.display(),
        mains.len(),
        mains.join(", ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diag(code: &'static str) -> Diagnostic {
        Diagnostic::error("type-check", code, "x")
    }

    #[test]
    fn a_main_is_found_only_as_a_top_level_function() {
        assert!(defines_main("fn main() -> i64 { 0 }\n"));
        assert!(defines_main("pub fn main() -> i64 { 0 }\n"));
        assert!(!defines_main("fn helper() -> i64 { 0 }\n"));
        assert!(!defines_main("fn main_loop() -> i64 { 0 }\n"));
        assert!(!defines_main("fn broken( -> {\n"));
        assert!(!defines_main("#[test]\nfn main() -> i64 { 0 }\n"));
    }

    #[test]
    fn one_entry_passes_and_two_are_named_with_the_rule() {
        let main = "fn main() -> i64 { 0 }\n";
        let help = "// fn main\nfn main_loop() -> i64 { 1 }\n";
        let a = Path::new("src/a.mind");
        let b = Path::new("src/b.mind");
        let c = Path::new("src/c.mind");
        assert!(reject_second_program_entry([(a, main), (c, help)].into_iter(), a).is_ok());
        let err = reject_second_program_entry([(b, main), (a, main), (c, help)].into_iter(), a)
            .unwrap_err()
            .to_string();
        assert!(err.contains("`src/a.mind`, `src/b.mind`"), "{err}");
        assert!(err.contains("one program entry"), "{err}");
        assert!(!err.contains("src/c.mind"), "{err}");
    }

    #[test]
    fn the_unlowerable_errors_are_refused_and_the_embeddable_ones_are_not() {
        assert!(cannot_survive_lowering(&[diag("E2002")]));
        assert!(cannot_survive_lowering(&[diag("E2012")]));
        assert!(!cannot_survive_lowering(&[diag("E2024")]));
        assert!(!cannot_survive_lowering(&[]));
        // A gate code takes the fallback: the embed probes the gate and keeps no IR.
        assert!(!cannot_survive_lowering(&[diag("E2038")]));
    }

    /// Every code of the gate is listed: one assertion for each, and the list is read back from the
    /// constants of the gate module, so a code added there without a line here fails this test.
    #[cfg(feature = "std-surface")]
    #[test]
    fn every_code_of_the_lowering_refusal_gate_is_listed() {
        for code in [
            "E2038",
            "E2300",
            "E2301",
            "E2320",
            "E2330",
            "E6009",
            "lower.print_operand",
        ] {
            assert!(
                refused_by_lowering_gate(&[diag(code)]),
                "{code} must be printed"
            );
        }
        for code in ["E2002", "E2003", "E2024"] {
            assert!(
                !refused_by_lowering_gate(&[diag(code)]),
                "{code} is no gate code"
            );
        }
        assert!(!refused_by_lowering_gate(&[]));
        let gate = include_str!("../type_checker/lowering_refusals.rs");
        let declared: Vec<&str> = gate
            .lines()
            .filter(|l| l.starts_with("pub(crate) const E_") && l.contains(": &str = \""))
            .filter_map(|l| l.split('"').nth(1))
            .collect();
        assert_eq!(declared.len(), GATE_CODES.len(), "gate codes: {declared:?}");
        for code in declared {
            assert!(GATE_CODES.contains(&code), "{code} is not in GATE_CODES");
        }
    }

    /// `BUILD_KEYS` is the field list of `BuildConfig`, read back from `mod.rs`: a field added
    /// there without a key here (or the reverse) fails this test.
    #[test]
    fn the_valid_build_keys_are_the_fields_of_build_config() {
        let src = include_str!("mod.rs");
        let body = src
            .split("pub struct BuildConfig {")
            .nth(1)
            .expect("BuildConfig");
        let fields: Vec<&str> = body
            .split("\n}\n")
            .next()
            .expect("body")
            .lines()
            .filter_map(|l| l.trim().strip_prefix("pub "))
            .filter_map(|l| l.split(':').next())
            .collect();
        assert_eq!(fields.join(", "), BUILD_KEYS);
    }
}
