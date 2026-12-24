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

//! RFC 0007 Phase 4 — `lint::unused_import` rule tests.
//!
//! Fixtures under `tests/mindcraft/lint/unused_import/`:
//! - `positive.mind` — `use std.vec` with no `vec` reference → fires.
//! - `negative.mind` — `use std.vec` with `vec_new()` call → does NOT fire.

use std::path::Path;

use libmind::lint::rule::LintCtx;
use libmind::lint::rule::LintRule;
use libmind::lint::rules::UnusedImport;
use libmind::parser::parse_with_trivia;
use libmind::project::MindcraftConfig;

fn fixture(name: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/mindcraft/lint/unused_import")
        .join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("could not read fixture {name}: {e}"))
}

fn run(src: &str, file: &str) -> Vec<libmind::lint::Diagnostic> {
    let (module, trivia) =
        parse_with_trivia(src).unwrap_or_else(|e| panic!("parse failed for {file}: {e:?}"));
    let config = MindcraftConfig::default();
    let path = Path::new(file);
    let ctx = LintCtx {
        module: &module,
        trivia: &trivia,
        source: src,
        file: path,
        config: &config,
    };
    UnusedImport.check(&ctx)
}

// ---------------------------------------------------------------------------
// Positive: `use std.vec` with no usage → fires
// ---------------------------------------------------------------------------

#[test]
fn unused_import_fires_when_not_referenced() {
    let src = fixture("positive.mind");
    let diags = run(&src, "positive.mind");
    assert!(
        !diags.is_empty(),
        "expected lint::unused_import diagnostic on positive fixture, got none"
    );
    for d in &diags {
        assert_eq!(d.rule_id, "lint::unused_import");
    }
}

// ---------------------------------------------------------------------------
// Negative: `use std.vec` with `vec_new()` call → silent
// ---------------------------------------------------------------------------

#[test]
fn unused_import_silent_when_referenced() {
    let src = fixture("negative.mind");
    let diags = run(&src, "negative.mind");
    assert!(
        diags.is_empty(),
        "expected no lint::unused_import diagnostic on negative fixture, got: {diags:?}"
    );
}

// ---------------------------------------------------------------------------
// `pub import` is a facade re-export: silent. A plain unused import beside it
// still fires, so the skip cannot widen to every import in the file.
// ---------------------------------------------------------------------------

#[test]
fn pub_import_silent_plain_unused_still_fires() {
    let src = "pub import std.vec;\nimport std.map;\n\npub fn f() -> i64 {\n    1\n}\n";
    let diags = run(src, "facade.mind");
    assert_eq!(
        diags.len(),
        1,
        "expected only the plain import to fire, got: {diags:?}"
    );
    assert_eq!(diags[0].message, "unused import `std.map`", "{diags:?}");
}

// ---------------------------------------------------------------------------
// What is a comment is decided by the scan that the parser uses
// ---------------------------------------------------------------------------

/// A module named only in a comment is unused; a quote in a character literal hides no use.
#[test]
fn a_use_is_read_where_the_parser_reads_code() {
    let unused = |src: &str| run(src, "inline.mind").len();
    assert_eq!(unused("use std.vec\nlet q = '\"'; // vec \"\n"), 1);
    assert_eq!(
        unused("use std.vec\nlet q = '\"'; let v = vec_new(); // \"\n"),
        0
    );
    assert_eq!(
        unused("use std.vec\nlet s = \"a\n// b\"; let v = vec_new();\n"),
        0
    );
    #[cfg(feature = "std-surface")]
    assert_eq!(unused("use std.vec\ninvariant i { /* vec */ }\n"), 1);
}
