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

use crate::ast::Node;
use crate::diagnostics::Diagnostic;

/// Codes of the lowering-refusal gate (`type_checker::lowering_refusals`). The fallback embed keeps
/// no IR of a module with one of them, and the build prints its diagnostics first.
#[cfg(feature = "std-surface")]
const GATE_CODES: [&str; 5] = {
    use crate::type_checker::lowering_refusals as lr;
    [
        lr::E_STRING_EQUALITY_OPERAND,
        lr::E_COLLECTION_MUTATION_IN_EXPR,
        lr::E_NON_FINAL_VARIANT_BINDING,
        lr::E_STRING_MEMBER,
        lr::E_PRINT_OPERAND,
    ]
};
#[cfg(not(feature = "std-surface"))]
const GATE_CODES: [&str; 0] = [];

/// Does one of `diags` name an error that lowering cannot survive? An undefined identifier
/// (`E2002`), a dynamic array form (`E2046`, `E2047`) or a function name used as a value. A construct the lowering-refusal gate owns is not
/// listed: `try_emit_mic` probes the gate and embeds no IR for that module.
/// Unsupported-but-valid constructs (`E2024`, parse-only forms) are not listed: they still embed.
pub(super) fn cannot_survive_lowering(diags: &[Diagnostic]) -> bool {
    diags.iter().any(|d| {
        matches!(d.code, "E2002" | "E2046" | "E2047")
            || d.code == crate::type_checker::FN_AS_VALUE_CODE
    })
}

/// Does one of `diags` name a construct the lowering-refusal gate owns?
pub(super) fn refused_by_lowering_gate(diags: &[Diagnostic]) -> bool {
    diags.iter().any(|d| GATE_CODES.contains(&d.code))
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

/// Does `text` define a top-level `fn main`? A file that does not parse defines none here: its own
/// compile reports the parse error.
fn defines_main(text: &str) -> bool {
    text.contains("fn main")
        && crate::parser::parse(text).is_ok_and(|m| {
            m.items
                .iter()
                .any(|n| matches!(n, Node::FnDef(f, _) if f.name == "main" && !f.is_test))
        })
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
        for code in ["E2038", "E2300", "E2301", "E6009", "lower.print_operand"] {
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
