// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Hostile-input bounds of the mic@1 text loader, the mic@3 decoder, the MAP
//! epilogue reader and the evidence decoder. Each hostile input must give an
//! error value: no panic, no unbounded loop, no silent acceptance.

#![cfg(feature = "std-surface")]

use std::panic::{AssertUnwindSafe, catch_unwind};

use libmind::ir::compact::{
    EvidenceError, emit_mic3, mic3_app_metadata, mic3_evidence_report, parse_mic3,
    validate_app_entries,
};
use libmind::ir::{IRModule, Instr, ValueId, check_ssa_well_formed, verify_module};

fn uleb(mut n: u64, out: &mut Vec<u8>) {
    loop {
        let byte = (n & 0x7f) as u8;
        n >>= 7;
        if n == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

/// Ok(is_ok) when `f` returns, Err(()) when it panics.
fn no_panic<T, E>(f: impl FnOnce() -> Result<T, E>) -> Result<bool, ()> {
    catch_unwind(AssertUnwindSafe(|| f().is_ok())).map_err(|_| ())
}

// ── wire-5: mic@1 text loader ────────────────────────────────────────────────

#[test]
fn mic1_malformed_lists_and_strings_are_errors_not_panics() {
    let cases = [
        "mic@1\nS0 \"\n",
        "mic@1\nN0 const.i64 1 T0\nN1 conv2d N0 N0 s=[\n",
        "mic@1\nN0 const.i64 1 T0\nN1 conv2d.grad.input N0 N0 is=[\n",
        "mic@1\nN0 const.i64 1 T0\nN1 conv2d.grad.input N0 N0 s=[\n",
        "mic@1\nN0 const.i64 1 T0\nN1 conv2d.grad.filter N0 N0 fs=[\n",
        "mic@1\nN0 const.i64 1 T0\nN1 conv2d.grad.filter N0 N0 s=[\n",
        "mic@1\nN0 const.i64 1 T0\nN1 conv2d N0 N0 s=[1,1\n",
    ];
    for text in cases {
        let outcome = no_panic(|| libmind::ir::load(text.as_bytes()));
        assert_eq!(outcome, Ok(false), "input {text:?} must be an error value");
    }
}

#[test]
fn mic1_node_id_is_bounded_before_any_id_allocation() {
    // 2^32 first: it ends (slowly) on a loader that walks the id, so this test is
    // red there in finite time and never reaches the 2^64 - 1 case.
    for id in [1u64 << 32, u64::MAX] {
        let text = format!("mic@1\nN{id} const.i64 1 T0\n");
        let start = std::time::Instant::now();
        let outcome = no_panic(|| libmind::ir::load(text.as_bytes()));
        let took = start.elapsed();
        assert!(took.as_secs() < 2, "node id {id} took {took:?}");
        assert_eq!(outcome, Ok(false), "node id {id} must be refused");
    }
    let mut m = IRModule::new();
    m.instrs.push(Instr::ConstI64(ValueId(0), 7));
    m.instrs.push(Instr::Output(ValueId(0)));
    m.next_id = 1;
    let text = libmind::ir::compact::emit_mic(&m);
    assert!(
        libmind::ir::load(text.as_bytes()).is_ok(),
        "control: {text}"
    );
}

// ── wire-6: mic@3 ValueId bound ──────────────────────────────────────────────

/// A mic@3 v2 body with one `ConstI64` whose destination id is `vid`.
fn const_blob(vid: u64) -> Vec<u8> {
    let mut b = b"MIC3".to_vec();
    b.extend_from_slice(&[2, 0, 0, 0, 1, 0x01]);
    uleb(vid, &mut b);
    b.extend_from_slice(&[0, 0, 0, 0]);
    b
}

#[test]
fn mic3_value_ids_are_bounded() {
    let ok = parse_mic3(&const_blob(5)).expect("control vid 5 parses");
    assert_eq!(ok.next_id, 6);
    assert!(check_ssa_well_formed(&ok).is_ok());
    for vid in [1u64 << 40, u64::MAX] {
        let outcome = no_panic(|| parse_mic3(&const_blob(vid)));
        assert_eq!(outcome, Ok(false), "vid {vid} must be refused");
    }
}

#[test]
fn a_placeholder_merge_operand_does_not_raise_the_id_bound() {
    // `if` whose then-branch returns: its merge slot holds the usize::MAX placeholder.
    let mut m = IRModule::new();
    m.instrs.push(Instr::ConstI64(ValueId(0), 1));
    m.instrs.push(Instr::If {
        cond_id: ValueId(0),
        cond_instrs: vec![],
        then_instrs: vec![Instr::Return { value: None }],
        then_result: ValueId(0),
        else_instrs: vec![Instr::ConstI64(ValueId(1), 2)],
        else_result: ValueId(1),
        dst: ValueId(2),
        branch_bindings: vec![],
        merges: vec![(ValueId(3), ValueId(usize::MAX), ValueId(1))],
    });
    m.instrs.push(Instr::Output(ValueId(3)));
    m.next_id = 4;
    let outcome = no_panic(|| verify_module(&m));
    assert_eq!(outcome, Ok(true), "a lowered placeholder must still verify");
}

// ── wire-8 (b): per-instruction decode budget ────────────────────────────────

#[test]
fn a_flood_of_two_byte_records_is_refused_by_the_decode_budget() {
    let n: u64 = 2_000_000;
    let mut b = b"MIC3".to_vec();
    b.extend_from_slice(&[2, 0, 0, 0]);
    uleb(n, &mut b);
    for _ in 0..n {
        b.extend_from_slice(&[0x17, 0x00]); // Return(None)
    }
    b.extend_from_slice(&[0, 0, 0]);
    println!("size_of::<Instr>() = {}", std::mem::size_of::<Instr>());
    assert!(
        parse_mic3(&b).is_err(),
        "{} bytes decoded to {n} records",
        b.len()
    );

    let mut m = IRModule::new();
    for i in 0..10_000 {
        m.instrs.push(Instr::ConstI64(ValueId(i), i as i64));
    }
    m.instrs.push(Instr::Output(ValueId(0)));
    m.next_id = 10_000;
    let body = emit_mic3(&m);
    assert_eq!(
        parse_mic3(&body).expect("control parses").instrs.len(),
        10_001
    );
}

// ── wire-3: MAP epilogue key order and caps ──────────────────────────────────

fn small_body() -> Vec<u8> {
    let mut m = IRModule::new();
    m.instrs.push(Instr::ConstI64(ValueId(0), 1));
    m.instrs.push(Instr::Output(ValueId(0)));
    m.next_id = 1;
    emit_mic3(&m)
}

fn with_map(entries: &[(String, String)]) -> Vec<u8> {
    let mut b = small_body();
    b.push(0x4D);
    uleb(entries.len() as u64, &mut b);
    for (k, v) in entries {
        uleb(k.len() as u64, &mut b);
        b.extend_from_slice(k.as_bytes());
        b.push(0x00);
        uleb(v.len() as u64, &mut b);
        b.extend_from_slice(v.as_bytes());
    }
    b
}

fn keys(n: usize) -> Vec<(String, String)> {
    (0..n)
        .map(|i| (format!("org.k{i:06}"), "v".to_string()))
        .collect()
}

fn pair(k: &str) -> (String, String) {
    (k.to_string(), "v".to_string())
}

/// The caps of `src/ir/compact/v3/evidence/map_limits.rs`.
const ENTRIES: usize = 1 << 18;
const KEY_BYTES: usize = 1 << 17;

#[test]
fn map_keys_must_ascend_and_respect_the_caps() {
    let sorted = vec![pair("org.a"), pair("org.b"), pair("org.c")];
    assert_eq!(
        mic3_app_metadata(&with_map(&sorted)).map(|v| v.len()),
        Ok(3)
    );
    let unsorted = vec![pair("org.b"), pair("org.a")];
    assert!(
        mic3_app_metadata(&with_map(&unsorted)).is_err(),
        "unsorted MAP"
    );
    let duplicate = vec![pair("org.a"), pair("org.a")];
    assert!(
        mic3_app_metadata(&with_map(&duplicate)).is_err(),
        "duplicate key"
    );

    assert_eq!(
        mic3_app_metadata(&with_map(&keys(ENTRIES))).map(|v| v.len()),
        Ok(ENTRIES)
    );
    assert!(
        mic3_app_metadata(&with_map(&keys(ENTRIES + 1))).is_err(),
        "one entry too many"
    );

    let long = |n: usize| format!("org.{}", "k".repeat(n - 4));
    assert!(mic3_app_metadata(&with_map(&[pair(&long(KEY_BYTES))])).is_ok());
    assert!(
        mic3_app_metadata(&with_map(&[pair(&long(KEY_BYTES + 1))])).is_err(),
        "one byte too many"
    );

    // The compiler's own keys share the cap, so the room for an app set is less.
    assert!(validate_app_entries(&keys(ENTRIES - 100)).is_ok());
    assert!(
        validate_app_entries(&keys(ENTRIES)).is_err(),
        "emit must leave room for its own keys"
    );
    assert!(
        validate_app_entries(&[pair(&long(KEY_BYTES + 1))]).is_err(),
        "emit: one byte too many"
    );
}

// ── evidence-8: signature keys without an evidence chain ─────────────────────

#[test]
fn a_signature_layer_without_an_evidence_chain_is_malformed() {
    let sig_only = with_map(&[("signature.scheme".to_string(), "ed25519".to_string())]);
    let report = mic3_evidence_report(&sig_only);
    assert!(
        matches!(report, Err(EvidenceError::Malformed(_))),
        "got {report:?}"
    );
    let app_only = with_map(&[pair("org.example.k")]);
    assert_eq!(mic3_evidence_report(&app_only), Err(EvidenceError::Missing));
}
