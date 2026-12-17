// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Evidence vocabulary tests: unannotated emit paths and the remove/attach guards.

use super::*;

// -----------------------------------------------------------------------
// Default emit path unchanged: unannotated graph emits byte-identically
// -----------------------------------------------------------------------

#[test]
fn unannotated_graph_text_unchanged() {
    let g = base_graph();
    let text = emit_mic2(&g);
    // Must not contain evidence_chain keys.
    assert!(
        !text.contains("evidence_chain"),
        "unannotated graph must not contain evidence_chain in text output"
    );
    // Must end with canonical output line, no MAP block.
    assert!(
        text.ends_with("O 6"),
        "canonical residual block must end with 'O 6'"
    );
}

#[test]
fn unannotated_graph_binary_unchanged() {
    let g = base_graph();
    let mut bin: Vec<u8> = Vec::new();
    emit_micb(&g, &mut bin).expect("emit_micb failed");
    // Binary must not contain MAP marker 0x4D after position 4 in a
    // way that signals a MAP section.  We verify by re-parsing: it must
    // have an empty map.
    let parsed = parse_micb(&mut Cursor::new(&bin)).expect("parse_micb failed");
    assert!(
        parsed.map.is_empty(),
        "unannotated graph binary must parse as empty MAP"
    );
}

// -----------------------------------------------------------------------
// Graph structural equality includes MAP (regression guard)
// -----------------------------------------------------------------------

#[test]
fn graph_eq_distinguishes_evidence_presence() {
    let g_bare = base_graph();
    let mut g_with = base_graph();
    attach(&mut g_with, "x86_avx2", None, Determinism::Deterministic);

    assert!(
        !g_bare.eq(&g_with),
        "graph with evidence must not equal graph without evidence"
    );
}

// -----------------------------------------------------------------------
// Remove helper clears evidence keys
// -----------------------------------------------------------------------

#[test]
fn remove_evidence_chain_clears_all_ec_keys() {
    let mut g = base_graph();
    attach(&mut g, "x86_avx2", None, Determinism::Deterministic);

    remove_evidence_chain(&mut g);

    let has_ec = g.map.iter().any(|(k, _)| k.starts_with("evidence_chain."));
    assert!(
        !has_ec,
        "remove_evidence_chain must clear all evidence_chain.* keys"
    );
    assert!(
        g.map.is_empty(),
        "map must be empty after removing only evidence keys"
    );
}

/// Double-attach without an intervening `remove_evidence_chain` must trip
/// the guard (the §3.2 self-reference would otherwise hash a graph that
/// already carries a stale `trace_hash` from the prior attach).
#[test]
#[should_panic(expected = "already present")]
fn double_attach_without_remove_panics() {
    let mut g = base_graph();
    attach(&mut g, "x86_avx2", None, Determinism::Deterministic);
    // Second attach on the same graph — must panic, not silently re-hash.
    attach(&mut g, "x86_avx2", None, Determinism::Deterministic);
}
