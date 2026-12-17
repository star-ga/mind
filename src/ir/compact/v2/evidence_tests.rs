// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Unit tests of the v2 evidence vocabulary and the mic@2.1 MAP verifier.

use super::*;
use crate::ir::compact::v2::binary::{emit_micb, parse_micb};
use crate::ir::compact::v2::emit::emit_mic2;
use crate::ir::compact::v2::parse::parse_mic2;
use crate::ir::compact::v2::types::GraphEq;
use std::io::Cursor;

fn base_graph() -> Graph {
    Graph::residual_block()
}

fn attach(g: &mut Graph, substrate: &str, parent: Option<[u8; 32]>, det: Determinism) {
    attach_evidence_chain(g, substrate, parent, det, "0.7.0");
}

// -----------------------------------------------------------------------
// (a) Self-reference correctness: independently recompute trace_hash
// -----------------------------------------------------------------------

#[test]
fn self_reference_hash_matches_independent_recomputation() {
    let mut g = base_graph();
    attach(&mut g, "x86_avx2", None, Determinism::Deterministic);

    // Extract the stored trace_hash.
    let stored = g
        .map
        .iter()
        .find(|(k, _)| *k == "evidence_chain.trace_hash")
        .map(|(_, v)| match v {
            MapValue::Bytes(b) => b.clone(),
            other => panic!("expected Bytes, got {:?}", other),
        })
        .expect("trace_hash missing");

    // Independently recompute by the §3.2 algorithm.
    let recomputed = compute_trace_hash(&g);

    assert_eq!(
        stored,
        recomputed.to_vec(),
        "stored trace_hash must equal §3.2 recomputation"
    );
    assert_eq!(stored.len(), 32, "trace_hash must be 32 bytes");
}

// -----------------------------------------------------------------------
// (b) Determinism: same graph + same params → identical trace_hash
// -----------------------------------------------------------------------

#[test]
fn same_graph_same_params_identical_trace_hash() {
    let mut g1 = base_graph();
    let mut g2 = base_graph();

    attach(&mut g1, "x86_avx2", None, Determinism::Deterministic);
    attach(&mut g2, "x86_avx2", None, Determinism::Deterministic);

    let h1 = g1
        .map
        .iter()
        .find(|(k, _)| *k == "evidence_chain.trace_hash")
        .map(|(_, v)| match v {
            MapValue::Bytes(b) => b.clone(),
            _ => panic!(),
        })
        .unwrap();
    let h2 = g2
        .map
        .iter()
        .find(|(k, _)| *k == "evidence_chain.trace_hash")
        .map(|(_, v)| match v {
            MapValue::Bytes(b) => b.clone(),
            _ => panic!(),
        })
        .unwrap();

    assert_eq!(h1, h2, "identical inputs must yield identical trace_hash");
}

// -----------------------------------------------------------------------
// (c) Text and binary round-trip byte-identity
// -----------------------------------------------------------------------

#[test]
fn evidence_text_roundtrip_byte_identical() {
    let mut g = base_graph();
    attach(&mut g, "arm_neon", None, Determinism::Deterministic);

    let text1 = emit_mic2(&g);
    let parsed = parse_mic2(&text1).expect("parse failed");
    let text2 = emit_mic2(&parsed);

    assert_eq!(
        text1, text2,
        "emit(parse(emit(G))) must equal emit(G) for text"
    );
}

#[test]
fn evidence_binary_roundtrip_byte_identical() {
    let mut g = base_graph();
    attach(&mut g, "arm_neon", None, Determinism::Deterministic);

    let mut bin1: Vec<u8> = Vec::new();
    emit_micb(&g, &mut bin1).expect("emit_micb failed");

    let parsed = parse_micb(&mut Cursor::new(&bin1)).expect("parse_micb failed");

    let mut bin2: Vec<u8> = Vec::new();
    emit_micb(&parsed, &mut bin2).expect("emit_micb failed");

    assert_eq!(
        bin1, bin2,
        "emit_micb(parse_micb(emit_micb(G))) must equal emit_micb(G)"
    );
}

// -----------------------------------------------------------------------
// (d) Two artifacts, same graph, different substrate → different trace_hash
// -----------------------------------------------------------------------

#[test]
fn different_substrate_different_trace_hash() {
    let mut g_avx2 = base_graph();
    let mut g_neon = base_graph();

    attach(&mut g_avx2, "x86_avx2", None, Determinism::Deterministic);
    attach(&mut g_neon, "arm_neon", None, Determinism::Deterministic);

    // Substrate field differs.
    let sub_avx2 = g_avx2
        .map
        .iter()
        .find(|(k, _)| *k == "evidence_chain.substrate")
        .map(|(_, v)| v.clone())
        .unwrap();
    let sub_neon = g_neon
        .map
        .iter()
        .find(|(k, _)| *k == "evidence_chain.substrate")
        .map(|(_, v)| v.clone())
        .unwrap();
    assert_ne!(sub_avx2, sub_neon, "substrate must differ");

    // trace_hash must differ (substrate is included in the hashed bytes).
    let hash_avx2 = g_avx2
        .map
        .iter()
        .find(|(k, _)| *k == "evidence_chain.trace_hash")
        .map(|(_, v)| v.clone())
        .unwrap();
    let hash_neon = g_neon
        .map
        .iter()
        .find(|(k, _)| *k == "evidence_chain.trace_hash")
        .map(|(_, v)| v.clone())
        .unwrap();
    assert_ne!(
        hash_avx2, hash_neon,
        "different substrate must yield different trace_hash (substrate is hashed, §3.2)"
    );
}

// -----------------------------------------------------------------------
// (e) Nondeterministic: all required keys present, value is "nondeterministic"
// -----------------------------------------------------------------------

#[test]
fn nondeterministic_graph_emits_correct_marker() {
    let mut g = base_graph();
    attach(&mut g, "x86_avx2", None, Determinism::Nondeterministic);

    let det = g
        .map
        .iter()
        .find(|(k, _)| *k == "evidence_chain.determinism")
        .map(|(_, v)| v.clone())
        .expect("determinism key must be present");

    assert_eq!(
        det,
        MapValue::String("nondeterministic".to_owned()),
        "nondeterministic graph must emit determinism = \"nondeterministic\""
    );

    // All other required keys must also be present.
    let keys: Vec<&str> = g
        .map
        .iter()
        .filter(|(k, _)| k.starts_with("evidence_chain."))
        .map(|(k, _)| k)
        .collect();
    assert!(keys.contains(&"evidence_chain.substrate"));
    assert!(keys.contains(&"evidence_chain.toolchain"));
    assert!(keys.contains(&"evidence_chain.trace_hash"));
}

// -----------------------------------------------------------------------
// (f) Parent present vs absent
// -----------------------------------------------------------------------

#[test]
fn parent_absent_omits_parent_key() {
    let mut g = base_graph();
    attach(&mut g, "x86_avx2", None, Determinism::Deterministic);

    let has_parent = g.map.iter().any(|(k, _)| k == "evidence_chain.parent");
    assert!(
        !has_parent,
        "absent parent must not produce evidence_chain.parent key"
    );
}

#[test]
fn parent_present_includes_parent_key_with_correct_bytes() {
    let parent_hash: [u8; 32] = [
        0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
        0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e,
        0x1f, 0x20,
    ];

    let mut g = base_graph();
    attach(
        &mut g,
        "x86_avx2",
        Some(parent_hash),
        Determinism::Deterministic,
    );

    let stored = g
        .map
        .iter()
        .find(|(k, _)| *k == "evidence_chain.parent")
        .map(|(_, v)| match v {
            MapValue::Bytes(b) => b.clone(),
            other => panic!("expected Bytes, got {:?}", other),
        })
        .expect("evidence_chain.parent must be present when parent supplied");

    assert_eq!(
        stored,
        parent_hash.to_vec(),
        "stored parent must match supplied hash"
    );
    assert_eq!(stored.len(), 32);
}

#[test]
fn parent_present_differs_from_parent_absent_in_trace_hash() {
    let parent_hash = [0xabu8; 32];

    let mut g_no_parent = base_graph();
    let mut g_with_parent = base_graph();

    attach(
        &mut g_no_parent,
        "x86_avx2",
        None,
        Determinism::Deterministic,
    );
    attach(
        &mut g_with_parent,
        "x86_avx2",
        Some(parent_hash),
        Determinism::Deterministic,
    );

    let h_no = g_no_parent
        .map
        .iter()
        .find(|(k, _)| *k == "evidence_chain.trace_hash")
        .map(|(_, v)| v.clone())
        .unwrap();
    let h_with = g_with_parent
        .map
        .iter()
        .find(|(k, _)| *k == "evidence_chain.trace_hash")
        .map(|(_, v)| v.clone())
        .unwrap();

    assert_ne!(h_no, h_with, "presence of parent must change trace_hash");
}

/// Helper: read the stored `trace_hash` from a graph's evidence block.
fn stored_trace_hash(g: &Graph) -> [u8; 32] {
    let v = g
        .map
        .iter()
        .find(|(k, _)| *k == "evidence_chain.trace_hash")
        .map(|(_, v)| v.clone())
        .expect("trace_hash missing");
    match v {
        MapValue::Bytes(b) => b.try_into().expect("trace_hash must be 32 bytes"),
        other => panic!("expected Bytes, got {other:?}"),
    }
}

#[path = "evidence_tests/chain_verify.rs"]
mod chain_verify;
#[path = "evidence_tests/shape.rs"]
mod shape;
