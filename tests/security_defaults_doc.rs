// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The "Secure Defaults" table of docs/security.md states what the compiler
//! gives. Its integer overflow row must agree with the normative overflow rule
//! of docs/determinism.md, and its "defined behavior" reason must hold in the
//! compiler source: no `nsw`/`nuw` flag (each makes overflow undefined) is emitted.

use std::fs;
use std::path::Path;

fn read(rel: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// The cells of the Secure Defaults row whose first cell is `feature`.
fn secure_defaults_row(doc: &str, feature: &str) -> Vec<String> {
    let section = doc
        .split("\n## Secure Defaults\n")
        .nth(1)
        .expect("docs/security.md has a Secure Defaults section");
    let section = section.split("\n## ").next().unwrap_or(section);
    section
        .lines()
        .map(|line| line.trim())
        .filter(|line| line.starts_with('|'))
        .map(|line| {
            line.trim_matches('|')
                .split('|')
                .map(|cell| cell.trim().to_string())
                .collect::<Vec<_>>()
        })
        .find(|cells| cells.first().map(String::as_str) == Some(feature))
        .unwrap_or_else(|| panic!("Secure Defaults has no `{feature}` row"))
}

/// Code lines (comments removed) of a Rust source that name an LLVM/MLIR
/// no-wrap overflow flag. Each such flag turns a defined wrap into UB.
fn no_wrap_flag_lines(src: &str) -> Vec<String> {
    src.lines()
        .map(|line| line.split("//").next().unwrap_or(""))
        .filter(|code| {
            ["nsw", "nuw", "overflow<"].iter().any(|flag| {
                code.match_indices(flag).any(|(at, _)| {
                    let before = code[..at].chars().next_back();
                    let after = code[at + flag.len()..].chars().next();
                    let word = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
                    !word(before) && (flag.ends_with('<') || !word(after))
                })
            })
        })
        .map(str::to_string)
        .collect()
}

#[test]
fn overflow_row_matches_the_normative_wrap_rule() {
    let determinism = read("docs/determinism.md");
    assert!(
        determinism.contains("The normative overflow rule (defined two's-complement wraparound)"),
        "docs/determinism.md no longer states the normative wrap rule; re-check this row"
    );
    let row = secure_defaults_row(&read("docs/security.md"), "Integer overflow");
    let default = row
        .get(1)
        .map(|c| c.to_ascii_lowercase())
        .unwrap_or_default();
    assert!(
        !default.contains("checked"),
        "security.md says integer overflow is checked by default, but the normative rule \
         is defined two's-complement wraparound and no checked-overflow mode exists: {row:?}"
    );
    assert!(
        default.contains("two's-complement") && default.contains("wrap"),
        "the overflow row must name the default the code gives (two's-complement wrap): {row:?}"
    );
    let reason = row
        .get(2)
        .map(|c| c.to_ascii_lowercase())
        .unwrap_or_default();
    assert!(
        reason.contains("defined behavior"),
        "the overflow row keeps its reason: {row:?}"
    );
}

fn rust_sources(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    for entry in fs::read_dir(dir).unwrap_or_else(|e| panic!("read {}: {e}", dir.display())) {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            rust_sources(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

#[test]
fn lowering_emits_no_no_wrap_flag() {
    let mut files = Vec::new();
    rust_sources(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        &mut files,
    );
    assert!(
        files.iter().any(|p| p.ends_with("src/mlir/lowering.rs")),
        "src/mlir/lowering.rs is scanned"
    );
    let hits: Vec<String> = files
        .iter()
        .flat_map(|path| {
            let src = fs::read_to_string(path).expect("read source");
            no_wrap_flag_lines(&src)
                .into_iter()
                .map(move |l| format!("{}: {l}", path.display()))
        })
        .collect();
    assert!(
        hits.is_empty(),
        "a no-wrap overflow flag makes overflow undefined: {hits:#?}"
    );
}

#[test]
fn no_wrap_scan_finds_a_planted_flag() {
    // Positive control: the scan above must be able to go red.
    assert_eq!(
        no_wrap_flag_lines("let s = \"arith.addi %a, %b overflow<nsw>\";").len(),
        1
    );
    assert_eq!(no_wrap_flag_lines("emit(\"add nuw i64\");").len(), 1);
    assert!(no_wrap_flag_lines("// never emit nsw").is_empty());
    assert!(no_wrap_flag_lines("let answer = unswept;").is_empty());
}
