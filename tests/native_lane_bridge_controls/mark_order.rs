// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The order of the parse refusal and the mark step. In a build with the resolver, a source with
//! the word `raw_memory` meets the mark step first, and admission then refuses a source that does
//! not parse (exit 1, no image). Each other source is refused by the parse first, with no compiler
//! run.

use std::path::Path;
use std::process::{Command, Output};

use super::{Case, MINDC};

const WORD: &str = "// raw_memory is only a word in this comment\n";
const SYNTAX_ERROR: &str = "fn main( -> i64 { return 7; }\n";

/// Exit 1, the parse code, no hint to the MLIR back end, no E2502 line and no image.
fn assert_parse_refusal(build: &Output, binary: &Path, code: &str, what: &str) {
    let stderr = String::from_utf8_lossy(&build.stderr);
    assert_eq!(build.status.code(), Some(1), "{what}: {stderr}");
    assert!(stderr.contains(code), "{what}: {stderr}");
    assert!(!stderr.contains("--backend"), "{what}: {stderr}");
    assert!(!stderr.contains("E2502"), "{what}: {stderr}");
    assert!(
        !binary.exists(),
        "{what}: a refusal must not emit an artifact"
    );
}

/// The word and a syntax error: the mark step runs the compiler once, its judge prints no E2502
/// line, and admission refuses the parse with E1001.
#[cfg(feature = "cross-module-imports")]
#[test]
fn a_source_with_the_word_meets_the_mark_step_before_the_parse_refusal() {
    let case = Case::new(true);
    let (build, binary) = case.build_within(&format!("{WORD}{SYNTAX_ERROR}"), Some("120"));
    assert_parse_refusal(&build, &binary, "E1001", "the word and a syntax error");
    assert_eq!(
        case.compiler_runs(),
        1,
        "the mark step runs the compiler once"
    );
}

/// Control: a syntax error with no word is refused by the parse before the bridge. No compiler
/// runs, also with a compiler that the bridge would refuse (no `nblane02` mark, exit 3).
#[test]
fn a_source_without_the_word_is_refused_by_the_parse_before_the_bridge() {
    for marked in [true, false] {
        let case = Case::new(marked);
        let (build, binary) = case.build_within(SYNTAX_ERROR, Some("120"));
        let what = format!("no word, marked compiler {marked}");
        assert_parse_refusal(&build, &binary, "E1001", &what);
        assert_eq!(case.compiler_runs(), 0, "{what}");
    }
}

/// The word and 100,000 nested parentheses, on the committed seed of each profile: the nesting
/// refusal E1108 with exit 1 and no image, inside the time limit.
#[test]
fn the_word_and_a_nesting_bomb_end_in_the_nesting_refusal() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("main.mind");
    let (open, close) = ("(".repeat(100_000), ")".repeat(100_000));
    let body = format!("{WORD}fn main() -> i64 {{ return {open}7{close}; }}\n");
    std::fs::write(&source, body).unwrap();
    for profile in ["default", "bounded"] {
        let binary = dir.path().join(format!("program-{profile}"));
        let build = Command::new("timeout")
            .args(["-k", "5", "120", MINDC, "build"])
            .arg(&source)
            .args(["--backend", "native", "--native-profile", profile])
            .args(["--emit", "binary", "--out"])
            .arg(&binary)
            .env_remove("MINDC_NATIVE_ELF")
            .env_remove("MINDC_STD_DIR")
            .env_remove("MINDC_SO")
            .current_dir(dir.path())
            .output()
            .unwrap();
        assert_parse_refusal(&build, &binary, "E1108", profile);
    }
}
