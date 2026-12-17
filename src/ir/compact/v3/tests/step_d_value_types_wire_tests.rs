//! Step D (S2b) structurally-scoped aggregate `value_types` wire tests. Moved verbatim out of
//! `v3/mod.rs` (nested module `tests::step_d_value_types_wire`): a pure move.

use super::*;
use crate::ir::compact::v2::uleb128_write;
use crate::ir::{ArraySize, ArrayType, ValueId};
use crate::types::DType;
use std::collections::BTreeMap;

fn tbl(entries: &[(usize, DType, ArraySize)]) -> BTreeMap<ValueId, ArrayType> {
    let mut t = BTreeMap::new();
    for (id, dt, sz) in entries {
        t.insert(
            ValueId(*id),
            ArrayType {
                elem_dtype: dt.clone(),
                size: sz.clone(),
            },
        );
    }
    t
}

fn fndef(name: &str, body: Vec<Instr>, vt: BTreeMap<ValueId, ArrayType>) -> Instr {
    Instr::FnDef {
        name: name.to_string(),
        params: vec![],
        ret_id: None,
        body,
        reap_threshold: None,
        semantic_types: None,
        value_types: vt,
    }
}

// ---- invariant: populated tables round-trip byte-identically at v0x03 -

/// A non-empty MODULE table forces v0x03 and survives emit→parse→emit
/// byte-identically with the table reconstructed exactly.
#[test]
fn module_table_roundtrip_v3() {
    let mut m = IRModule::new();
    let v = m.fresh();
    m.instrs.push(Instr::ConstI64(v, 7));
    m.value_types = tbl(&[(0, DType::F64, ArraySize::Fixed(4))]);
    let bytes = emit_mic3(&m);
    assert_eq!(bytes[4], MIC3_VERSION, "populated table ⇒ v0x03");
    let parsed = parse_mic3(&bytes).expect("v0x03 parse");
    assert_eq!(
        parsed.value_types, m.value_types,
        "module table reconstructs"
    );
    assert_eq!(emit_mic3(&parsed), bytes, "v0x03 module-table fixed point");
}

/// A top-level FnDef with a non-empty per-function table forces v0x03 and
/// round-trips byte-identically with the FnDef table reconstructed.
#[test]
fn fndef_table_roundtrip_v3() {
    let mut m = IRModule::new();
    m.instrs.push(fndef(
        "f",
        vec![],
        tbl(&[(3, DType::F32, ArraySize::Dynamic)]),
    ));
    let bytes = emit_mic3(&m);
    assert_eq!(bytes[4], MIC3_VERSION, "FnDef table ⇒ v0x03");
    let parsed = parse_mic3(&bytes).expect("v0x03 parse");
    match &parsed.instrs[0] {
        Instr::FnDef { value_types, .. } => {
            assert_eq!(*value_types, tbl(&[(3, DType::F32, ArraySize::Dynamic)]));
        }
        other => panic!("expected FnDef, got {other:?}"),
    }
    assert_eq!(emit_mic3(&parsed), bytes, "v0x03 FnDef fixed point");
}

/// nesting-position matrix — a table buried inside a `FnDef` nested in
/// another `FnDef`'s body, in an `If` then-branch, and in a `While`/
/// `Region` body all force v0x03 (the predicate crosses `FnDef`
/// boundaries) and round-trip byte-identically.
#[test]
fn nested_position_matrix_forces_v3() {
    let deep = || fndef("g", vec![], tbl(&[(1, DType::I64, ArraySize::Fixed(2))]));

    // (a) FnDef inside a FnDef body.
    let mut a = IRModule::new();
    a.instrs.push(fndef("f", vec![deep()], BTreeMap::new()));

    // (b) FnDef inside an If then-branch.
    let mut b = IRModule::new();
    b.instrs.push(Instr::If {
        cond_id: ValueId(0),
        cond_instrs: vec![Instr::ConstI64(ValueId(0), 1)],
        then_instrs: vec![deep()],
        then_result: ValueId(0),
        else_instrs: vec![],
        else_result: ValueId(0),
        dst: ValueId(0),
        branch_bindings: vec![],
        merges: vec![],
    });

    // (c) FnDef inside a While body.
    let mut c = IRModule::new();
    c.instrs.push(Instr::While {
        cond_id: ValueId(0),
        cond_instrs: vec![Instr::ConstI64(ValueId(0), 1)],
        body: vec![deep()],
        live_vars: vec![],
        init_ids: vec![],
        exit_ids: vec![],
    });

    // (d) FnDef inside a Region body.
    let mut d = IRModule::new();
    d.instrs.push(Instr::Region {
        body: vec![deep()],
        result: ValueId(0),
        enter_id: ValueId(1),
        exit_id: ValueId(2),
        alloc_ids: vec![],
    });

    for (label, m) in [("fndef", a), ("if", b), ("while", c), ("region", d)] {
        let bytes = emit_mic3(&m);
        assert_eq!(bytes[4], MIC3_VERSION, "{label}: buried table ⇒ v0x03");
        // Fixed point on the CANONICAL (parsed) form. The hand-built
        // modules understate `next_id` (they reference ValueId(0..) but
        // start at 0), and the parser reconciles `next_id` upward — a
        // pre-existing round-trip property unrelated to Step D. Anchoring
        // on the parsed module removes that confound while still proving
        // the v0x03 value_types bytes are a stable fixed point.
        let canon = emit_mic3(&parse_mic3(&bytes).unwrap_or_else(|e| panic!("{label}: {e}")));
        assert_eq!(canon[4], MIC3_VERSION, "{label}: canonical stays v0x03");
        let reparsed = emit_mic3(&parse_mic3(&canon).unwrap_or_else(|e| panic!("{label}: {e}")));
        assert_eq!(reparsed, canon, "{label}: v0x03 fixed point");
    }
}

/// entry-shape coverage — Fixed(0), a large Fixed extent, Dynamic, and a
/// mix of dtypes across ascending keys all round-trip.
#[test]
fn entry_shapes_roundtrip() {
    let mut m = IRModule::new();
    m.value_types = tbl(&[
        (0, DType::I32, ArraySize::Fixed(0)),
        (1, DType::F64, ArraySize::Fixed(1_000_000)),
        (2, DType::Q16, ArraySize::Dynamic),
        (5, DType::BF16, ArraySize::Fixed(7)),
    ]);
    let bytes = emit_mic3(&m);
    let parsed = parse_mic3(&bytes).expect("parse");
    assert_eq!(parsed.value_types, m.value_types);
    assert_eq!(emit_mic3(&parsed), bytes, "mixed-shape fixed point");
}

// ---- invariant: empty tables keep the byte-for-byte v0x02 base --------

/// A module whose tables are all empty emits the v0x02 base layout — the
/// pre-Step-D bytes — so every real program is unchanged.
#[test]
fn empty_tables_stay_v2() {
    let mut m = IRModule::new();
    let v = m.fresh();
    m.instrs.push(Instr::ConstI64(v, 1));
    m.instrs.push(fndef("f", vec![], BTreeMap::new()));
    let bytes = emit_mic3(&m);
    assert_eq!(bytes[4], MIC3_VERSION_BASE, "empty tables ⇒ v0x02");
    // A byte-identical fixed point with no v0x03 sections anywhere.
    let parsed = parse_mic3(&bytes).expect("parse");
    assert_eq!(emit_mic3(&parsed), bytes);
}

// ---- helpers for hand-crafted v0x03 module-tail streams ---------------

/// Minimal v0x03 stream: empty header/instrs/registries, then a
/// caller-supplied MODULE `value_types` section (the bytes under test).
fn v3_module_tail(table_bytes: &[u8]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&MIC3_MAGIC);
    b.push(MIC3_VERSION); // 0x03
    uleb128_write(&mut b, 0).unwrap(); // n_strings
    uleb128_write(&mut b, 0).unwrap(); // next_id
    uleb128_write(&mut b, 0).unwrap(); // n_exports
    uleb128_write(&mut b, 0).unwrap(); // n_instrs
    uleb128_write(&mut b, 0).unwrap(); // struct_defs
    uleb128_write(&mut b, 0).unwrap(); // const_array_defs
    uleb128_write(&mut b, 0).unwrap(); // repr_c_structs
    b.extend_from_slice(table_bytes); // module value_types (under test)
    b
}

fn entry(vid: u64, dtype: u8, size_kind: u8, n: Option<u64>) -> Vec<u8> {
    let mut e = Vec::new();
    uleb128_write(&mut e, vid).unwrap();
    e.push(dtype);
    e.push(size_kind);
    if let Some(n) = n {
        uleb128_write(&mut e, n).unwrap();
    }
    e
}

// ---- non-canonical acceptance -----------------------------------------

/// WIRE_NON_CANONICAL_VERSION_NORMALIZES — an all-empty v0x03 stream is
/// ACCEPTED (not rejected) and normalizes back to v0x02 on re-emit, since
/// the content predicate then selects the base layout.
#[test]
fn empty_v3_normalizes_to_v2() {
    let mut count0 = Vec::new();
    uleb128_write(&mut count0, 0).unwrap(); // module table: 0 entries
    let bytes = v3_module_tail(&count0);
    let parsed = parse_mic3(&bytes).expect("empty v0x03 must be accepted");
    assert!(parsed.value_types.is_empty());
    let re = emit_mic3(&parsed);
    assert_eq!(re[4], MIC3_VERSION_BASE, "empty v0x03 re-emits as v0x02");
}

// ---- hostile controls (each a HARD parse error) -----------------------

#[test]
fn non_ascending_keys_rejected() {
    let mut t = Vec::new();
    uleb128_write(&mut t, 2).unwrap(); // 2 entries
    t.extend(entry(5, 0x03, 0x00, Some(4))); // vid 5
    t.extend(entry(3, 0x03, 0x00, Some(4))); // vid 3 < 5 → reject
    let err = parse_mic3(&v3_module_tail(&t)).expect_err("descending keys rejected");
    assert!(
        err.message.contains("strictly ascending"),
        "got: {}",
        err.message
    );
}

#[test]
fn duplicate_keys_rejected() {
    let mut t = Vec::new();
    uleb128_write(&mut t, 2).unwrap();
    t.extend(entry(5, 0x03, 0x00, Some(4)));
    t.extend(entry(5, 0x03, 0x00, Some(4))); // vid == prev → reject
    let err = parse_mic3(&v3_module_tail(&t)).expect_err("duplicate keys rejected");
    assert!(
        err.message.contains("strictly ascending"),
        "got: {}",
        err.message
    );
}

#[test]
fn unknown_dtype_rejected() {
    let mut t = Vec::new();
    uleb128_write(&mut t, 1).unwrap();
    t.extend(entry(0, 0x7F, 0x00, Some(1))); // dtype 0x7F is not a DType
    let err = parse_mic3(&v3_module_tail(&t)).expect_err("unknown dtype rejected");
    assert!(
        err.message.contains("unknown dtype"),
        "got: {}",
        err.message
    );
}

#[test]
fn unknown_size_kind_rejected() {
    let mut t = Vec::new();
    uleb128_write(&mut t, 1).unwrap();
    t.extend(entry(0, 0x03, 0x05, None)); // size_kind 0x05 is neither Fixed nor Dynamic
    let err = parse_mic3(&v3_module_tail(&t)).expect_err("unknown size_kind rejected");
    assert!(
        err.message.contains("unknown size_kind"),
        "got: {}",
        err.message
    );
}

#[test]
fn truncated_entry_rejected() {
    let mut t = Vec::new();
    uleb128_write(&mut t, 1).unwrap();
    uleb128_write(&mut t, 0).unwrap(); // vid
    t.push(0x03); // dtype, then EOF (no size_kind byte)
    let err = parse_mic3(&v3_module_tail(&t)).expect_err("truncated entry rejected");
    assert!(!err.message.is_empty(), "clean error, not a panic");
}

#[test]
fn count_bomb_rejected() {
    let mut t = Vec::new();
    uleb128_write(&mut t, u64::MAX).unwrap(); // absurd entry count
    let err = parse_mic3(&v3_module_tail(&t)).expect_err("count bomb rejected");
    assert!(
        !err.message.is_empty(),
        "clean truncation error, not an OOM abort"
    );
}
