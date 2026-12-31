// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Structural gate: a source file that is already over the size ceiling may not
//! grow, and no new file may cross the ceiling.
//!
//! # Why this file exists
//!
//! The house rule — "200-400 lines typical, 800 max; do not grow an over-limit
//! file, add a new focused module" — was carried only as PROSE. Prose does not
//! fail a build, and three separate landings in one wave added logic to
//! `src/build/mod.rs`, `src/bin/mindc.rs` and `src/project/mod.rs`, each of
//! which was already well past the ceiling. Nothing noticed, because nothing
//! could.
//!
//! # Why the scan is not `src/` only
//!
//! It was, and that hole cost exactly what a half-scoped gate always costs. A
//! later wave pushed `scripts/exec_semantics_gate.sh` from 729 to 843 lines —
//! ACROSS the ceiling, in the file whose entire subject is a check that
//! asserted nothing — and grew two already-over-limit test files, while this
//! gate reported clean. It was looking somewhere else. A scan scope that stops
//! where one wave happened to work is the same drift as a lint whose glob and
//! whose reference detection disagree: it reports on the tree it can see and is
//! silent about the tree it cannot.
//!
//! So the scope is now every TRACKED source file under [`SCANNED_ROOTS`] with
//! an extension in [`SCANNED_EXTENSIONS`] — Rust and the harness alike, because
//! the ceiling is a rule about files a human has to read, not about which
//! toolchain compiles them.
//!
//! The scope is read off `git ls-files`, i.e. off the INDEX, for two reasons a
//! working-tree walk gets wrong: an untracked scratch file would make the
//! verdict depend on what happens to be lying around, and a generated artifact
//! under a scanned root would be judged as source. `scripts/check_gate_wiring.py`
//! reads its harness ratchet the same way, for the same reason.
//!
//! # The two directions, both mechanical
//!
//! * **No file exceeds its budget.** A file not in the table below must be at
//!   or under [`CEILING`]. A file in the table is a pre-existing over-limit
//!   file and must be at or under its PINNED line count — so the only way to
//!   add code to one is to raise its number deliberately, in the diff, where a
//!   reviewer sees it.
//! * **No budget outlives its file.** Every pinned entry must still name a file
//!   that is over the ceiling. An entry whose file was split (or deleted) is a
//!   stale second list, and a stale list is how a gate quietly stops guarding.
//!
//! The budget is a MAXIMUM, not an equality: shrinking an over-limit file is
//! the point of the rule and must never turn the gate red. Re-pinning a budget
//! DOWN after an extraction is what converts a one-time cleanup into a ratchet,
//! and is expected in the same commit as the extraction.
//!
//! This gate deliberately says nothing about whether a file SHOULD be split —
//! only that the over-limit set may not get worse by accident.

use std::path::{Path, PathBuf};
use std::process::Command;

/// The house ceiling. A file at or under this needs no entry below.
const CEILING: usize = 800;

/// The source roots the ceiling governs.
///
/// Kept as roots rather than as a file list: the file set is read off
/// `git ls-files` under these, so adding a source file cannot silently escape
/// the ceiling by not being mentioned here. A root that matches NOTHING fails
/// the gate (see `every_scanned_root_contributes_files`) — a renamed or
/// mistyped root would otherwise shrink the scan in total silence, which is the
/// `ran=0` shape this repository keeps paying for.
///
/// `runtime-support` is the C shim every native build links. It was outside the
/// scan, so its one file could grow past 2,400 lines with this gate green.
const SCANNED_ROOTS: &[&str] = &[
    "benches",
    "examples",
    "runtime-support",
    "scripts",
    "src",
    "tests",
    "tools",
];

/// The source extensions the ceiling governs: the product (Rust), the harness
/// (Python, shell) and C (the runtime shim and its headers, and C fixtures).
/// `.mind` is deliberately absent — its files are conformance fixtures and
/// corpora, sized by what they must cover.
const SCANNED_EXTENSIONS: &[&str] = &["c", "h", "py", "rs", "sh"];

/// Pre-existing over-limit files, pinned at the line count they may not
/// exceed. Sorted by path; one entry per file.
///
/// Adding a row is admitting a NEW over-limit file and should be rejected in
/// review in favour of a focused module. Raising a row is admitting growth of
/// one that already exists, and needs the same justification the prose rule
/// always asked for — the difference is that now it cannot happen silently.
///
/// The `examples/` and `tests/` rows entered with the scope widening above.
/// They are the state the widened scan FOUND, pinned so it cannot get worse;
/// pinning them is not a licence to have grown them. Three of them
/// (`tests/mindc_cache_phase_f.rs`, `tests/verify_ssa.rs`,
/// `tests/std_surface_net_fs_process.rs`) grew in the very wave that could not
/// see them, and were carried into shared helpers rather than re-pinned at the
/// grown count — the first of the three left this table altogether, which is
/// what a ratchet is FOR.
const LEGACY_BUDGETS: &[(&str, usize)] = &[
    ("examples/mindc_mind/_selfhost_alloc_rows.py", 810), // 2026-12-30: the rows and lists of 0.10.9; to be split behind it
    ("examples/mindc_mind/_selfhost_identity.py", 809), // 2026-12-30: the rows and lists of 0.10.9; to be split behind it
    ("examples/mindc_mind/_selfhost_sources.py", 843), // 2026-12-30: the rows and lists of 0.10.9; to be split behind it
    ("examples/mindc_mind/intrinsic_id_table_lint.py", 876), // 2026-12-30: the rows and lists of 0.10.9; to be split behind it
    ("examples/mindc_mind/mic3_primitives_smoke.py", 1672), // 2026-12-30: the rows and lists of 0.10.9; to be split behind it
    ("examples/mindc_mind/mindfuzz_self_host.py", 1021),
    (
        "examples/mindc_mind/self_host_native_div_trap_smoke.py",
        807,
    ), // 2026-12-30: the rows and lists of 0.10.9; to be split behind it
    ("examples/mindc_mind/self_host_native_elf_smoke.py", 869),
    (
        "examples/mindc_mind/self_host_tc_fn_value_call_smoke.py",
        913,
    ),
    (
        "examples/mindc_mind/self_host_tc_undeclared_assign_smoke.py",
        820,
    ),
    (
        "examples/mindc_mind/self_host_tc_unknown_call_smoke.py",
        1074,
    ),
    (
        "examples/mindc_mind/self_host_tc_unknown_ident_smoke.py",
        1392,
    ),
    ("examples/mindc_mind/tc_differential_fuzz.py", 1202),
    // The C rows entered when `.c` / `.h` joined the scan, at the size found.
    (
        "examples/mindc_mind/testdata/native_c_variadic_emit/capture.c",
        919,
    ),
    ("runtime-support/mind_intrinsics.c", 2102),
    // Feature-boundary declarations grow existing AST visitors. The parser also
    // retains fail-closed escapes and adjacent-macro refusal; lowering retains
    // annotated-string environments, and the test runner retains root-cause
    // diagnostics. Pin only this reviewed growth; the 800-line ceiling stays.
    // `ast/mod.rs` also carries `Import::alias` / `Export::category`, which must be
    // node fields (see `ast::SourceSpelling`); the side table lives in `ast/spelling.rs`.
    ("src/ast/mod.rs", 1006), // 2026-12-23: -159, the source positions moved to src/ast/span.rs and the extern declarations to src/ast/extern_decl.rs
    ("src/bin/mind-ai.rs", 1099),
    ("src/bin/mindc.rs", 2801), // 2026-12-20: -1, row 235 blocker check; 2026-12-05: -15, the compile thread with a fixed stack; -56, the signing profile moved to mindc/signed_profile.rs; 2026-12-07: -20, the --version change
    ("src/build/mod.rs", 824),
    ("src/deps/mod.rs", 965),
    ("src/doc/mod.rs", 879),
    ("src/eval/autodiff.rs", 1555),
    ("src/eval/lower.rs", 11634), // 2026-12-24: +5, the key type of a map and of a set is asked in one function; 2026-12-24: -70, the f64 values of a branch are found in src/eval/block_value.rs; 2026-12-23: -2, the variable of a store in a fixed array is read in src/eval/operand_order.rs; -73, the read and the store of a `bytes[N]` buffer moved to src/eval/byte_index.rs and the arms of a match in order to src/eval/match_fallback.rs; 2026-12-23: -21, a function takes no value id of the module; 2026-12-22: the scan of the loop targets moved to src/eval/operand_order/assigned.rs and the tuple index to src/eval/tuple_index.rs; the loop-carry rule moved to src/eval/block_value.rs; the type of a field and the refusal of an unknown receiver are read in src/eval/sum_types.rs; 2026-12-21: -27, the imported and bundled fn signature registration moved to src/eval/type_aliases.rs (row 209 adds its 2-line record call); 2026-12-20: join of rows 192 (-31) and 209 (+6 call site; its desugar fn moved to src/eval/sum_methods.rs)
    ("src/eval/mlir_build.rs", 896),
    ("src/eval/mlir_export.rs", 1390),
    ("src/eval/mod.rs", 3465), // 2026-12-24: +6, the record of a text that a call lends, and the one that `print` reads; 2026-12-23: -15, the index of an element store is read in src/eval/record_store.rs; -12, the bindings of the tensor names moved to src/eval/grad_env.rs; 2026-12-22: the statement arms of a region moved to one call; 2026-12-20: join of rows 215 (-10) and 209 (+5; its array push moved to src/eval/zeroed_array.rs)
    ("src/eval/stdlib/tensor.rs", 1097),
    ("src/ir/compact/parse.rs", 967),
    ("src/ir/compact/v2/binary.rs", 960),
    ("src/ir/compact/v2/map_tests.rs", 917),
    ("src/ir/compact/v3/emit.rs", 1255),
    ("src/ir/compact/v3/evidence.rs", 3907),
    ("src/ir/compact/v3/mod.rs", 1892),
    ("src/ir/compact/v3/parse.rs", 1164),
    ("src/ir/evidence.rs", 1129), // 2026-12-24: +25, a function of the file with the name of a write is judged by its body
    ("src/ir/fp_mode.rs", 1207),
    ("src/ir/mod.rs", 1281),
    ("src/ir/verify.rs", 1812),
    ("src/mlir/lowering.rs", 11347), // 2026-12-24: +5, each text literal in a changed place has a record of its own
    ("src/opt/collapse.rs", 1196),
    ("src/opt/native_opt.rs", 1126),
    ("src/opt/scev.rs", 867),
    ("src/parser/expand_bimap.rs", 1836),
    ("src/parser/mod.rs", 4423), // 2026-12-23: -123, the compound assignment moved to src/parser/compound.rs; -931, the tensor calls, the tuple and struct literals, the sparse types, the export block and the method parameters moved to files of their own; 2026-12-23: -279, the invariant block moved to src/parser/invariant.rs, and the comment scan (src/parser/source_scan.rs) is the one reader of comments; 2026-12-19: -46, the brace literal parser moved to src/parser/block_expr.rs; 2026-12-06: -30 on the base 5896, the E1108 limits live in src/parser/limits.rs
    ("src/project/mod.rs", 2922),
    ("src/type_checker/mod.rs", 5447), // 2026-12-24: -72, the check of a method call moved to src/type_checker/receiver_types.rs; 2026-12-24: +11, the function that each call means, the enum of a bare pattern, and one report for a variant before the braces of a pattern; 2026-12-23: -946, the axis arithmetic, the region checks and the determinism checks moved to files of their own
    ("src/type_checker/resolve.rs", 891), // 2026-12-23: -267, the codes, the module names and the shape names moved to src/type_checker/resolve/
    ("tests/cross_substrate_identity.rs", 3287),
    ("tests/g2_differential_mlir.rs", 920), // 2026-12-30: -83, the report of the comparison moved to tests/support/g2_report.rs
    ("tests/mindc_deps_phase_de.rs", 848),
    ("tests/mindfuzz_cross_substrate.rs", 1222),
    ("tests/return_cond_type_reject.rs", 947),
];

fn manifest_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Every TRACKED source file under [`SCANNED_ROOTS`] whose extension is in
/// [`SCANNED_EXTENSIONS`], as `(repo-relative path, line count)`, sorted.
///
/// `git ls-files` emits paths with `/` separators on every host and relative to
/// the directory it runs in, which is the manifest root — so the strings here
/// match [`LEGACY_BUDGETS`] verbatim without any per-host normalisation.
fn tracked_source_sizes() -> Vec<(String, usize)> {
    let root = manifest_root();
    let out = Command::new("git")
        .current_dir(&root)
        .args(["ls-files", "-z", "--"])
        .args(SCANNED_ROOTS)
        .output()
        .expect(
            "`git ls-files` must run: this gate reads the INDEX, so that an untracked \
             scratch file cannot red it and a generated artifact cannot be judged as \
             source. Run it from a checkout.",
        );
    assert!(
        out.status.success(),
        "`git ls-files` failed ({}). A gate that cannot enumerate its scope has not \
         found a clean tree; it has found nothing.\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let listing = String::from_utf8(out.stdout).expect("git emits utf-8 paths");
    let mut sizes: Vec<(String, usize)> = listing
        .split('\0')
        .filter(|p| !p.is_empty())
        .filter(|p| {
            let ext = Path::new(p)
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("");
            SCANNED_EXTENSIONS.contains(&ext)
        })
        .filter_map(|p| {
            // A path in the index with no file on disk is a staged deletion and
            // has no line count. Anything else that fails to read is a real
            // problem, but it cannot be distinguished here without guessing, so
            // the emptiness asserts below are what keep a silent miss visible.
            std::fs::read_to_string(root.join(p))
                .ok()
                .map(|text| (p.to_string(), text.lines().count()))
        })
        .collect();
    sizes.sort();
    sizes
}

/// The budget `path` may not exceed: its pinned entry, else the ceiling.
fn budget_for(path: &str) -> usize {
    LEGACY_BUDGETS
        .iter()
        .find(|(p, _)| *p == path)
        .map_or(CEILING, |(_, n)| *n)
}

/// The over-budget files of `sizes`, as reviewer-readable lines.
fn over_budget(sizes: &[(String, usize)]) -> Vec<String> {
    sizes
        .iter()
        .filter(|(p, n)| *n > budget_for(p))
        .map(|(p, n)| format!("{p}: {n} lines (budget {})", budget_for(p)))
        .collect()
}

#[test]
fn no_source_file_exceeds_its_budget() {
    let sizes = tracked_source_sizes();
    assert!(
        !sizes.is_empty(),
        "the scan found no tracked source file at all, so this gate proves nothing"
    );
    let bad = over_budget(&sizes);
    assert!(
        bad.is_empty(),
        "these files are over the {CEILING}-line ceiling (or over the line count \
         pinned for an already-over-limit file). Carry the new logic into a \
         focused module instead of growing one that is already too large; if the \
         growth is genuinely unavoidable, raise the number in `LEGACY_BUDGETS` in \
         the same commit so the decision is visible.\n  {}",
        bad.join("\n  ")
    );
}

#[test]
fn every_scanned_root_contributes_files() {
    // The scope assert. `0 <= ceiling` is the shape of a vacuous pass, and a
    // root that has been renamed, moved or mistyped shrinks the scan to exactly
    // that shape without any other symptom. Per ROOT and per EXTENSION, because
    // either one alone can be silently emptied.
    let sizes = tracked_source_sizes();
    for root in SCANNED_ROOTS {
        let prefix = format!("{root}/");
        let n = sizes.iter().filter(|(p, _)| p.starts_with(&prefix)).count();
        assert!(
            n > 0,
            "`{root}` contributed no tracked {SCANNED_EXTENSIONS:?} file to the scan. \
             Either the directory moved and `SCANNED_ROOTS` was not updated, or the \
             pathspec is wrong — both leave the ceiling unenforced there while this \
             gate keeps reporting clean."
        );
    }
    for ext in SCANNED_EXTENSIONS {
        let suffix = format!(".{ext}");
        let n = sizes.iter().filter(|(p, _)| p.ends_with(&suffix)).count();
        assert!(
            n > 0,
            "no `.{ext}` file reached the scan, so that whole source class is \
             unguarded. Drop the extension from `SCANNED_EXTENSIONS` if it is \
             genuinely gone, rather than leaving a rule with nothing to apply to."
        );
    }
}

#[test]
fn no_budget_outlives_its_file() {
    // The other direction. A pinned row for a file that was split, renamed or
    // deleted is a stale second list: it guards nothing, and it hides the fact
    // that the over-limit set changed. Re-pin it or drop it.
    let sizes = tracked_source_sizes();
    for (path, budget) in LEGACY_BUDGETS {
        let actual = sizes.iter().find(|(p, _)| p == path).map(|(_, n)| *n);
        let Some(actual) = actual else {
            panic!(
                "`LEGACY_BUDGETS` pins {path} at {budget} lines, but no such tracked \
                 source file exists under `SCANNED_ROOTS`. Drop the row — a budget \
                 for a file that is gone is a stale list, not a gate."
            );
        };
        assert!(
            actual > CEILING,
            "`LEGACY_BUDGETS` pins {path} at {budget}, but it is now {actual} lines \
             — at or under the {CEILING}-line ceiling. Drop the row so the ceiling \
             itself guards it; leaving the row would license growing it back."
        );
    }
}

#[test]
fn the_budget_table_is_sorted_and_has_no_duplicates() {
    let mut seen: Vec<&str> = Vec::new();
    for (path, _) in LEGACY_BUDGETS {
        assert!(
            !seen.contains(path),
            "{path} is pinned twice; the second row would be dead and the first \
             would silently win"
        );
        seen.push(path);
    }
    let mut sorted = seen.clone();
    sorted.sort_unstable();
    assert_eq!(
        seen, sorted,
        "keep `LEGACY_BUDGETS` sorted by path so a row is found by reading, and \
         two commits adding a row do not collide on the same line"
    );
}

#[test]
fn the_c_runtime_shim_is_in_scope_and_cannot_grow() {
    // Scope control: the shim is read off the index like every other source
    // file, so the scan genuinely covers it (not only the synthetic set below).
    let shim = "runtime-support/mind_intrinsics.c";
    let sizes = tracked_source_sizes();
    let Some((_, lines)) = sizes.iter().find(|(p, _)| p == shim) else {
        panic!("{shim} is not in the scan; the C runtime is unguarded again");
    };
    let grown = vec![(shim.to_string(), budget_for(shim) + 1)];
    assert_eq!(
        over_budget(&grown).len(),
        1,
        "{shim} growing by one line past its pin must be seen (now {lines} lines)"
    );
    let header = vec![("runtime-support/new_part.h".to_string(), CEILING + 1)];
    assert_eq!(
        over_budget(&header).len(),
        1,
        "a new runtime header over the ceiling must be seen"
    );
}

#[test]
fn the_ratchet_can_still_see_growth() {
    // Positive control: the check is only evidence if it fails on the shape it
    // forbids. Both defect shapes, against a synthetic set.
    let pinned = LEGACY_BUDGETS[0];
    let grown = vec![(pinned.0.to_string(), pinned.1 + 1)];
    assert_eq!(
        over_budget(&grown).len(),
        1,
        "an over-limit file growing by one line must be seen"
    );
    let fresh = vec![("src/brand/new.rs".to_string(), CEILING + 1)];
    assert_eq!(
        over_budget(&fresh).len(),
        1,
        "a NEW file over the ceiling must be seen even though it is unpinned"
    );
    // The shapes the widened scope exists to catch: a shell gate and a test
    // harness crossing the ceiling were both invisible while the scan was
    // `src/`-only, so they are pinned here as cases, not just as scope.
    let harness = vec![
        ("scripts/exec_semantics_gate.sh".to_string(), CEILING + 43),
        ("tests/some_gate.rs".to_string(), CEILING + 1),
        ("examples/mindc_mind/some_smoke.py".to_string(), CEILING + 1),
    ];
    assert_eq!(
        over_budget(&harness).len(),
        3,
        "a shell gate, a test harness and a smoke script over the ceiling must \
         each be seen — the scan being `src/`-only is what let the first one \
         cross it unnoticed"
    );
    // ... and does not cry wolf on the compliant shapes.
    let at_budget = vec![
        (pinned.0.to_string(), pinned.1),
        ("src/brand/new.rs".to_string(), CEILING),
    ];
    assert!(over_budget(&at_budget).is_empty());
    let shrunk = vec![(pinned.0.to_string(), pinned.1 - 1)];
    assert!(
        over_budget(&shrunk).is_empty(),
        "shrinking an over-limit file is the point of the rule and must not \
         turn the gate red"
    );
}
