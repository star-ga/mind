// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Regression: mic@3 emit must intern the `live` variable names carried by
//! `Instr::Break` / `Instr::Continue`.
//!
//! ## The bug (silent miscompile)
//!
//! `emit_instr` serializes `Break { live }` / `Continue { live }` via
//! `encode_named_vids`, which writes a **string-table index** for each `live`
//! variable name (`st.get(name)`). The pre-pass `collect_instr_strings` that
//! builds that table, however, had no arm for `Break` / `Continue` — those
//! variants fell into `_ => {}` and their names were never interned.
//!
//! Consequence for a name that appears ONLY inside a `Break`/`Continue` live
//! snapshot (e.g. a variable that is in scope at the break point but is not a
//! loop-carried `live_var` of the enclosing `while`):
//!   * debug build  → `StringTable::get`'s `debug_assert!` panics;
//!   * release build → `st.get` returns the fallback index **0**, so emit
//!     writes index 0 and `parse_mic3` decodes the name back as `strings[0]`
//!     — a DIFFERENT, WRONG string. The artifact round-trips to a corrupted
//!     program (wrong loop-control live binding) with no error.
//!
//! This test reconstructs that exact shape directly at the IR layer and proves
//! emit→parse no longer corrupts the name.

#![cfg(feature = "std-surface")]

use libmind::ir::compact::{emit_mic3, parse_mic3};
use libmind::ir::{IRModule, Instr};

/// Build a module whose only occurrence of the name `"brk_only"` is inside a
/// `Break`'s `live` snapshot. `strings[0]` is forced to be a different name
/// (`"sentinel0"`) so the index-0 fallback is observable as a wrong value, not
/// an accidental match.
fn module_with_break_only_name() -> IRModule {
    let mut m = IRModule::new();
    let p = m.fresh();
    let brk_val = m.fresh();

    // An exported function. Its name + a param establish other string-table
    // entries, and (critically) make `strings[0]` deterministically a name that
    // is NOT "brk_only", so the fallback-to-0 corruption is detectable.
    m.exports.insert("sentinel0".to_string());
    m.instrs.push(Instr::FnDef {
        name: "sentinel0".to_string(),
        params: vec![("p".to_string(), p)],
        ret_id: Some(brk_val),
        body: vec![
            Instr::Param {
                dst: p,
                name: "p".to_string(),
                index: 0,
            },
            Instr::ConstI64(brk_val, 7),
            // The `break` carries a live binding for a variable whose name
            // appears NOWHERE else in the module.
            Instr::Break {
                live: vec![("brk_only".to_string(), brk_val)],
            },
            Instr::Return {
                value: Some(brk_val),
            },
        ],
        reap_threshold: None,
        semantic_types: None,
        #[cfg(feature = "std-surface")]
        value_types: std::collections::BTreeMap::new(),
    });
    m
}

/// Extract the `live` name of the first `Break` found anywhere in the module.
fn first_break_live_name(m: &IRModule) -> Option<String> {
    fn walk(instrs: &[Instr]) -> Option<String> {
        for i in instrs {
            match i {
                Instr::Break { live } | Instr::Continue { live } => {
                    return live.first().map(|(n, _)| n.clone());
                }
                Instr::FnDef { body, .. } => {
                    if let Some(n) = walk(body) {
                        return Some(n);
                    }
                }
                _ => {}
            }
        }
        None
    }
    walk(&m.instrs)
}

#[test]
fn break_live_name_survives_mic3_round_trip() {
    let m = module_with_break_only_name();
    assert_eq!(
        first_break_live_name(&m).as_deref(),
        Some("brk_only"),
        "fixture sanity: the original module's break live name is 'brk_only'"
    );

    // emit → parse. Pre-fix this either panics (debug) or silently writes the
    // wrong string index (release); post-fix the name is interned and survives.
    let bytes = emit_mic3(&m);
    let parsed = parse_mic3(&bytes).expect("mic@3 must re-parse");

    let decoded = first_break_live_name(&parsed);
    assert_eq!(
        decoded.as_deref(),
        Some("brk_only"),
        "Break live var name was corrupted by emit→parse (got {:?}); \
         collect_strings must intern Break/Continue live names",
        decoded
    );
}

#[test]
fn break_continue_module_is_mic3_fixed_point() {
    // The full fixed-point invariant `emit(parse(emit(m))) == emit(m)` must hold
    // for a module containing a break-only live name. Pre-fix the first emit
    // already encodes index 0, so even the fixed point is over a corrupted body.
    let m = module_with_break_only_name();
    let once = emit_mic3(&m);
    let twice = emit_mic3(&parse_mic3(&once).expect("re-parse"));
    assert_eq!(
        once, twice,
        "mic@3 must be a fixed point under emit→parse→emit"
    );

    // And the round-tripped module must be byte-identical to a fresh build of
    // the same logical module — i.e. the name actually present, not strings[0].
    assert_ne!(
        emit_mic3(&{
            // A control module identical except the break carries strings[0]
            // ("sentinel0") instead of "brk_only". If the bug were present, the
            // buggy emission of `module_with_break_only_name` would equal THIS
            // control (both encode index 0). Post-fix they must differ.
            let mut c = IRModule::new();
            let p = c.fresh();
            let v = c.fresh();
            c.exports.insert("sentinel0".to_string());
            c.instrs.push(Instr::FnDef {
                name: "sentinel0".to_string(),
                params: vec![("p".to_string(), p)],
                ret_id: Some(v),
                body: vec![
                    Instr::Param {
                        dst: p,
                        name: "p".to_string(),
                        index: 0,
                    },
                    Instr::ConstI64(v, 7),
                    Instr::Break {
                        live: vec![("sentinel0".to_string(), v)],
                    },
                    Instr::Return { value: Some(v) },
                ],
                reap_threshold: None,
                semantic_types: None,
                #[cfg(feature = "std-surface")]
                value_types: std::collections::BTreeMap::new(),
            });
            c
        }),
        once,
        "a break live name 'brk_only' must NOT serialize identically to one \
         carrying strings[0] ('sentinel0') — that is the index-0 corruption"
    );
}

// ─── STRLIT-RODATA proof 1 — the committed mic@3 corpus decodes unchanged ─────
//
// Baselines are DATA committed BEFORE the String literal change (built at
// 0105): `tests/fixtures/mic3_corpus_baseline.tsv` (every committed `*.mic3`)
// and `tests/fixtures/mic3_literal_corpus_0105/` (literal-bearing modules,
// the bytes themselves). Neither is pinned to HEAD: a baseline that follows HEAD
// would measure itself.

fn repo_path(rel: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

fn sha_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn collect_mic3(rel_dir: &str, out: &mut Vec<String>) {
    let mut names: Vec<_> = std::fs::read_dir(repo_path(rel_dir))
        .unwrap_or_else(|e| panic!("read_dir {rel_dir}: {e}"))
        .map(|e| {
            e.expect("dir entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    for name in names {
        let rel = format!("{rel_dir}/{name}");
        if repo_path(&rel).is_dir() {
            collect_mic3(&rel, out);
        } else if name.ends_with(".mic3") {
            out.push(rel);
        }
    }
}

/// One TSV row: path, file sha256, version byte, verdict, detail, signature verdict.
/// `detail` is the sha256 of `emit(parse(bytes))` for an accepted file, else the
/// parser error text.
fn corpus_row(rel: &str) -> String {
    let bytes = std::fs::read(repo_path(rel)).expect("read corpus file");
    let ver = bytes
        .get(4)
        .map_or_else(|| "--".to_string(), |v| format!("{v:02x}"));
    let (verdict, detail) = match libmind::ir::compact::parse_mic3(&bytes) {
        Ok(m) => match libmind::ir::compact::emit_mic3_checked(&m) {
            Ok(re) => ("ok", sha_hex(&re)),
            Err(e) => ("ok", format!("reemit-err:{e}")),
        },
        Err(e) => ("err", e.message.replace(['\t', '\n'], " ")),
    };
    let sig = if rel.starts_with("tests/fixtures/evidence/") {
        format!("{:?}", libmind::ir::compact::mic3_signature_status(&bytes))
    } else {
        "-".to_string()
    };
    format!(
        "{rel}\t{}\t{ver}\t{verdict}\t{detail}\t{sig}",
        sha_hex(&bytes)
    )
}

#[test]
fn mic3_committed_corpus_decodes_unchanged() {
    let mut files = Vec::new();
    collect_mic3("examples/mind_mirror_v04/testdata", &mut files);
    collect_mic3("tests/fixtures/evidence", &mut files);
    // A hostile-depth artifact recurses deeply in a debug build: give the walk a
    // large stack so the verdict is the parser's, not a test-thread overflow.
    let rows: Vec<String> = std::thread::Builder::new()
        .stack_size(512 << 20)
        .spawn(move || files.iter().map(|f| corpus_row(f)).collect())
        .expect("spawn")
        .join()
        .expect("corpus walk");
    if let Ok(dst) = std::env::var("MIC3_CORPUS_BLESS") {
        std::fs::write(dst, rows.join("\n") + "\n").expect("write baseline");
    } else {
        let want = std::fs::read_to_string(repo_path("tests/fixtures/mic3_corpus_baseline.tsv"))
            .expect("baseline TSV");
        let want: Vec<&str> = want.lines().collect();
        // Controls: the corpus is not empty and holds both verdicts, so an empty
        // directory walk or an all-error parser cannot pass.
        assert!(rows.iter().any(|r| r.contains("\tok\t")), "no accepted row");
        assert!(rows.iter().any(|r| r.contains("\terr\t")), "no refused row");
        assert_eq!(
            rows.len(),
            want.len(),
            "committed *.mic3 file count differs from the baseline row count"
        );
        for (got, want) in rows.iter().zip(&want) {
            assert_eq!(got, want, "mic@3 corpus verdict moved");
        }
    }
}

#[test]
fn mic3_literal_corpus_roundtrips_unchanged() {
    let dir = "tests/fixtures/mic3_literal_corpus_0105";
    let tsv = std::fs::read_to_string(repo_path(&format!("{dir}/corpus.tsv"))).expect("corpus TSV");
    let rows: Vec<Vec<&str>> = tsv.lines().map(|l| l.split('\t').collect()).collect();
    let mut files = Vec::new();
    collect_mic3(dir, &mut files);
    // Controls: at least 20 files, equal to the TSV rows, all 7 classes x 3.
    assert!(
        files.len() >= 20,
        "literal corpus has {} files",
        files.len()
    );
    assert_eq!(files.len(), rows.len(), "file count != TSV row count");
    for class in ["print", "let", "eq", "match", "loop", "empty", "esc"] {
        let n = rows
            .iter()
            .filter(|r| r[0].starts_with(&format!("{class}_")))
            .count();
        assert!(n >= 3, "class {class} has {n} modules");
    }
    for row in &rows {
        let rel = format!("{dir}/{}.mic3", row[0]);
        assert!(
            repo_path(&format!("{dir}/{}.mind", row[0])).is_file(),
            "{rel}: source missing"
        );
        let bytes = std::fs::read(repo_path(&rel)).expect("read");
        assert_eq!(sha_hex(&bytes), row[1], "{rel}: file changed");
        assert_eq!(&bytes[..4], b"MIC3", "{rel}: not a MIC3 artifact");
        assert!(
            matches!(bytes[4], 0x02 | 0x03),
            "{rel}: version {:#04x}",
            bytes[4]
        );
        assert_eq!(format!("{:02x}", bytes[4]), row[2], "{rel}: version column");
        let m = libmind::ir::compact::parse_mic3(&bytes).unwrap_or_else(|e| panic!("{rel}: {e}"));
        let dump = format!("{:?}", m.instrs);
        // The module IS literal-bearing (an old alloc/store sequence) and the
        // parser never rewrites that sequence to a ConstStr.
        assert!(dump.contains("\"__mind_alloc\""), "{rel}: no alloc call");
        assert!(
            !dump.contains("ConstStr"),
            "{rel}: old sequence became ConstStr"
        );
        assert_eq!(emit_mic3(&m), bytes, "{rel}: emit(parse(x)) != x");
    }
}
